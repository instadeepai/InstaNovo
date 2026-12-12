from __future__ import annotations

from collections.abc import Sequence

import torch
from jaxtyping import Bool, Float

from instanovo.constants import CARBON_MASS_DELTA, H2O_MASS, MASS_SCALE, PrecursorDimension
from instanovo.inference.interfaces import Decodable, Decoder
from instanovo.types import PrecursorFeatures
from instanovo.types.sequences import Token


def _isotope_masses(max_isotope: int, like: torch.Tensor) -> torch.Tensor:
    """The masses of 0 to `max_isotope` 13C isotope spacings, with the dtype and device of `like`."""
    return CARBON_MASS_DELTA * torch.arange(max_isotope + 1, dtype=like.dtype, device=like.device)


class MassConstrainedDecoder(Decoder):
    """Shared parts of the decoders that build a peptide token by token within the precursor mass.

    Greedy, beam and knapsack beam search decode from the C-terminus and keep a remaining mass
    budget, which starts at the precursor mass minus water. A residue is allowed only while the
    remaining mass can still reach the precursor, and a sequence matches the precursor once its
    remaining mass is within tolerance, allowing for isotopes.

    Args:
        model: The model to decode from.
        suppressed_residues: Residues the model must never emit.
        mass_scale: The mass scale of the decoder's integer masses.
        float_dtype: The floating point dtype of the mass arithmetic.
        use_kv_cache: Whether to decode incrementally from the model's key/value cache, when it has one.
    """

    def __init__(
        self,
        model: Decodable,
        suppressed_residues: Sequence[Token] | None = None,
        mass_scale: int = MASS_SCALE,
        float_dtype: torch.dtype = torch.float64,
        use_kv_cache: bool = False,
    ):
        super().__init__(model=model)
        self.use_kv_cache = use_kv_cache
        self.mass_scale = mass_scale
        self.float_dtype = float_dtype

        if not hasattr(model, "residue_set"):
            raise AttributeError("The model is missing the required attribute: residue_set")

        # Float masses straight from the residue set. Its scaled integer masses round each residue to 0.1 mDa,
        # which adds up to about 1.5 ppm over a 30-residue peptide. One mass per token, special tokens weigh 0.
        self.residue_masses = torch.zeros((len(self.model.residue_set),), dtype=self.float_dtype)

        # residue_target_offsets supports negative masses (overshoot the remaining mass)
        # This fixes a bug where the residue prior to a negative mass residue is always invalid.
        residue_target_offsets: list[float] = [0.0]

        for i, residue in enumerate(model.residue_set.vocab):
            if residue in self.model.residue_set.special_tokens:
                continue
            self.residue_masses[i] = self.model.residue_set.get_mass(residue)
            if self.residue_masses[i] < 0:
                residue_target_offsets.append(float(self.residue_masses[i]))

        self.suppressed_residue_indices, self.terminal_residue_indices = self._resolve_suppression_indices(suppressed_residues)
        self.residue_target_offsets = torch.tensor(residue_target_offsets, dtype=self.float_dtype)

        self.vocab_size = len(self.model.residue_set)

    def _precursor_mass_targets(
        self, precursors: Float[PrecursorFeatures, " batch"], precursor_tolerance_ppm: float
    ) -> tuple[Float[torch.Tensor, " batch"], Float[torch.Tensor, " batch"]]:
        """The mass tolerance and the starting remaining mass for each precursor.

        Args:
            precursors: The precursor mass, charge and mass-to-charge ratio.
            precursor_tolerance_ppm: The largest relative error, in parts per million, at which a
                sequence's mass still matches the precursor mass.

        Returns:
            The tolerance in Da, `precursor_tolerance_ppm` of the precursor mass, and the remaining
            mass budget, the precursor mass minus water.
        """
        precursor_mass = precursors[:, PrecursorDimension.PRECURSOR_MASS.value]
        tolerance_da = precursor_tolerance_ppm * precursor_mass.to(self.float_dtype) * 1e-6
        remaining_mass = precursor_mass.to(self.float_dtype) - H2O_MASS
        return tolerance_da, remaining_mass

    @staticmethod
    def _meets_precursor(
        remaining_mass: Float[torch.Tensor, " batch"],
        tolerance_da: Float[torch.Tensor, " batch"],
        max_isotope: int,
    ) -> Bool[torch.Tensor, " batch"]:
        """Which sequences match the precursor mass, allowing for up to `max_isotope` isotopes.

        Where a sequence matches an isotope, the isotope's mass is subtracted from `remaining_mass`
        in place.

        Args:
            remaining_mass: The remaining mass budget of each sequence.
            tolerance_da: The mass tolerance of each sequence, in Daltons.
            max_isotope: The largest number of additional neutrons to allow for.

        Returns:
            Whether each sequence's remaining mass is within tolerance.
        """
        isotopes = _isotope_masses(max_isotope, remaining_mass)
        shifted = remaining_mass[:, None] - isotopes
        window_da = tolerance_da[:, None]
        within = (shifted < window_da) & (shifted > -window_da)
        remaining_meets_precursor = within.any(dim=1)
        # A precursor picked on its j-th 13C peak leaves j isotope spacings of its mass unspent, so the matched
        # isotope is subtracted. At tolerances under half an isotope spacing at most one isotope matches.
        if max_isotope > 0:
            remaining_mass.sub_((within[:, 1:] * isotopes[1:]).sum(dim=1))
        return remaining_meets_precursor

    def _valid_mass(
        self,
        remaining_mass: Float[torch.Tensor, " batch"],
        tolerance_da: Float[torch.Tensor, " batch"],
        max_isotope: int,
    ) -> Bool[torch.Tensor, "batch residue"]:
        """Which residues keep each sequence able to reach its precursor mass.

        Args:
            remaining_mass: The remaining mass budget of each sequence.
            tolerance_da: The mass tolerance of each sequence, in Daltons.
            max_isotope: The largest number of additional neutrons to allow for.

        Returns:
            Whether each residue may be appended to each sequence.
        """
        batch_size = remaining_mass.shape[0]
        residue_mass_delta = self.residue_masses.expand(batch_size, self.residue_masses.shape[0])
        remaining_mass_expanded = remaining_mass[:, None].expand(batch_size, self.vocab_size)
        tolerance_da_expanded = tolerance_da[:, None].expand(batch_size, self.vocab_size)

        left_after = remaining_mass_expanded - residue_mass_delta
        valid_mass = left_after > -tolerance_da_expanded
        # A residue is also valid when the mass left after it is within tolerance of an isotope shift plus a
        # target offset, over every (offset, isotope) pair at once. The bounds depend only on the sequence.
        isotopes = _isotope_masses(max_isotope, remaining_mass)
        offsets = self.residue_target_offsets.to(device=remaining_mass.device, dtype=remaining_mass.dtype)
        isotope_shift = isotopes.repeat(offsets.shape[0])
        offset_shift = offsets.repeat_interleave(isotopes.shape[0])
        upper = (tolerance_da[:, None] + isotope_shift) + offset_shift
        lower = (-tolerance_da[:, None] + isotope_shift) + offset_shift
        left_after = left_after[:, :, None]
        valid_mass = valid_mass | ((left_after < upper[:, None, :]) & (left_after > lower[:, None, :])).any(dim=-1)

        feasible = self._feasible_residues(remaining_mass, tolerance_da, tolerance_da_expanded)
        if feasible is not None:
            valid_mass = valid_mass & feasible
        return valid_mass

    def _feasible_residues(
        self,
        remaining_mass: Float[torch.Tensor, " batch"],
        tolerance_da: Float[torch.Tensor, " batch"],
        tolerance_da_expanded: Float[torch.Tensor, "batch residue"],
    ) -> Bool[torch.Tensor, "batch residue"] | None:
        """A further constraint on the residues `_valid_mass` allows, None for no constraint.

        Args:
            remaining_mass: The remaining mass budget of each sequence.
            tolerance_da: The mass tolerance of each sequence, in Daltons.
            tolerance_da_expanded: `tolerance_da` expanded across the vocabulary.

        Returns:
            None: the base decoders apply no further constraint.
        """
        return None

    def _n_terminal_allowed(
        self,
        remaining_mass: Float[torch.Tensor, " batch"],
        tolerance_da: Float[torch.Tensor, " batch"],
        max_isotope: int,
    ) -> Bool[torch.Tensor, "batch residue"]:
        """Which tokens may be appended, as far as the N-terminal rule goes.

        An N-terminal modification must be the N-terminus. Decoding runs from the C-terminus, so
        the N-terminus is the last token: one is allowed only when it completes the precursor mass.
        Every other token is allowed.

        Args:
            remaining_mass: The remaining mass budget of each sequence.
            tolerance_da: The mass tolerance of each sequence, in Daltons.
            max_isotope: The largest number of additional neutrons to allow for.

        Returns:
            False for each N-terminal modification that would not complete the sequence.
        """
        batch_size = remaining_mass.shape[0]
        device = remaining_mass.device
        remaining_mass_isotope = remaining_mass[:, None].expand(batch_size, max_isotope + 1) - CARBON_MASS_DELTA * (
            torch.arange(max_isotope + 1, device=device)
        )
        remaining_mass_isotope_delta = (
            remaining_mass_isotope[:, :, None].expand(batch_size, max_isotope + 1, self.terminal_residue_indices.shape[0])
            - self.residue_masses[self.terminal_residue_indices]
        )
        allow_terminal = (remaining_mass_isotope_delta.abs() < tolerance_da[:, None, None]).any(dim=1)
        allow_terminal_full = torch.ones((batch_size, self.vocab_size), device=device, dtype=torch.bool)
        allow_terminal_full[:, self.terminal_residue_indices] = allow_terminal
        return allow_terminal_full

    def _filter_next_tokens(
        self,
        next_token_log_probabilities: Float[torch.Tensor, "batch residue"],
        remaining_mass: Float[torch.Tensor, " batch"],
        tolerance_da: Float[torch.Tensor, " batch"],
        max_isotope: int,
    ) -> Float[torch.Tensor, "batch residue"]:
        """The next-token log-probabilities with every forbidden token set to -inf.

        Forbidden: residues that would leave the precursor mass out of reach, EOS and SOS (a
        decoder allows EOS itself once a sequence is complete), PAD, suppressed residues, and
        N-terminal modifications anywhere but the N-terminus.

        Args:
            next_token_log_probabilities: The model's scores for the next token.
            remaining_mass: The remaining mass budget of each sequence.
            tolerance_da: The mass tolerance of each sequence, in Daltons.
            max_isotope: The largest number of additional neutrons to allow for.

        Returns:
            A filtered copy of `next_token_log_probabilities`.
        """
        filtered = next_token_log_probabilities.clone()
        filtered[~self._valid_mass(remaining_mass, tolerance_da, max_isotope)] = -float("inf")
        filtered[:, self.model.residue_set.EOS_INDEX] = -float("inf")
        filtered[:, self.model.residue_set.SOS_INDEX] = -float("inf")
        filtered[:, self.model.residue_set.PAD_INDEX] = -float("inf")
        filtered[:, self.suppressed_residue_indices] = -float("inf")
        filtered[~self._n_terminal_allowed(remaining_mass, tolerance_da, max_isotope)] = -float("inf")
        return filtered

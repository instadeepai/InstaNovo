from __future__ import annotations

from typing import Any

import torch

from instanovo.__init__ import console
from instanovo.constants import CARBON_MASS_DELTA
from instanovo.inference.beam_search_fast import BeamSearchDecoderFast
from instanovo.inference.interfaces import Decodable
from instanovo.inference.knapsack import Knapsack
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger


class KnapsackBeamSearchDecoderFast(BeamSearchDecoderFast):
    """Fast beam search decoder with knapsack-based mass filtering.

    This decoder inherits the GPU-only history tracking and active-beam
    skipping from :class:`BeamSearchDecoderFast` and additionally filters
    candidate residues with a pre-computed knapsack chart.
    """

    def __init__(
        self,
        model: Decodable,
        knapsack: Knapsack,
        suppressed_residues: list[str] | None = None,
        disable_terminal_residues_anywhere: bool = True,
        keep_invalid_mass_sequences: bool = True,
        float_dtype: torch.dtype = torch.float64,
        compact_forward: bool = True,
    ):
        super().__init__(
            model=model,
            suppressed_residues=suppressed_residues,
            mass_scale=knapsack.mass_scale,
            disable_terminal_residues_anywhere=disable_terminal_residues_anywhere,
            keep_invalid_mass_sequences=keep_invalid_mass_sequences,
            float_dtype=float_dtype,
            compact_forward=compact_forward,
        )
        self.knapsack = knapsack
        self.chart = torch.tensor(self.knapsack.chart)
        # Per-decode bound on the chart span width (see ``_filter_knapsack``). Computing
        # it once per decode instead of once per step removes a GPU->CPU sync from the hot loop.
        self._max_span: int | None = None

    @classmethod
    def from_file(cls, model: Decodable, path: str, float_dtype: torch.dtype = torch.float64, **kwargs: Any) -> KnapsackBeamSearchDecoderFast:
        """Initialize a decoder by loading a saved knapsack.

        Args:
            model (Decodable): The model to be decoded from.
            path (str): The path to the directory where the knapsack
                        was saved to.
            float_dtype (torch.dtype): The floating point dtype to use.
            **kwargs: Additional decoder options.

        Returns:
            KnapsackBeamSearchDecoderFast: The decoder.
        """
        knapsack = Knapsack.from_file(path=path)
        return cls(model=model, knapsack=knapsack, float_dtype=float_dtype, **kwargs)

    def _filter_knapsack(
        self,
        remaining_mass: torch.Tensor,
        mass_target_delta: torch.Tensor,
        mass_target_expanded: torch.Tensor,
    ) -> torch.Tensor:
        """Return a bool mask of residues that can still reach a valid precursor mass."""
        if self.chart.device != remaining_mass.device:
            self.chart = self.chart.to(remaining_mass.device)
        vocab_size = self.chart.shape[1]

        lower_bound = (remaining_mass - mass_target_delta).unsqueeze(1)
        upper_bound = (remaining_mass + mass_target_delta).unsqueeze(1)

        lower_bound = (lower_bound * self.mass_scale).round().long()
        upper_bound = (upper_bound * self.mass_scale).round().long()

        lower_bound = lower_bound.clamp(min=0)
        upper_bound = upper_bound.clamp(min=0, max=self.chart.shape[0] - 1)

        # The original decoder read ``max_span`` columns per step, the widest interval of that
        # step, which costs a GPU->CPU sync per step. The interval of a row is at most
        # ``2 * mass_target_delta * mass_scale`` wide, whatever its remaining mass, so the
        # number of columns is bounded once per decode and the width of the current step is
        # applied on the GPU: the chart is read over the same masses as in the original.
        max_span = self._max_span
        if max_span is None:
            max_span = int(torch.ceil(2 * mass_target_delta.max() * self.mass_scale).item()) + 2
            self._max_span = max_span
        step_span = (upper_bound - lower_bound + 1).max()

        span_indices = torch.arange(max_span, device=remaining_mass.device).view(1, 1, -1)
        mass_indices = lower_bound.unsqueeze(-1) + span_indices

        mass_indices = mass_indices.clamp(0, self.chart.shape[0] - 1)

        span_lengths = (upper_bound - lower_bound + 1).unsqueeze(-1)
        span_mask = (span_indices - lower_bound.unsqueeze(-1) < span_lengths) & (span_indices < step_span)

        # ``self.chart[mass_indices, residue_indices]`` gives the same values, but its indexing
        # kernel stopped with "index out of bounds" on one GPU although every index was in range.
        n_rows, _, width = mass_indices.shape
        chart_vals = torch.index_select(self.chart, 0, mass_indices.reshape(-1)).reshape(n_rows, width, vocab_size)
        chart_vals = chart_vals.permute(0, 2, 1)  # [rows, residue, span]

        chart_vals = chart_vals & span_mask

        return chart_vals.any(dim=-1)

    def _filter_next_token_probabilities(
        self,
        next_token_probabilities: torch.Tensor,
        remaining_mass: torch.Tensor,
        mass_target_delta: torch.Tensor,
        residue_mass_delta: torch.Tensor,
        max_isotope: int,
        eos_index: int,
        pad_index: int,
        sos_index: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply precursor-mass, token and knapsack constraints."""
        effective_batch_size = next_token_probabilities.shape[0]

        remaining_meets_precursor = torch.zeros(effective_batch_size, device=device, dtype=bool)
        for j in range(0, max_isotope + 1, 1):
            isotope = torch.tensor(CARBON_MASS_DELTA * j, dtype=self.float_dtype, device=device)
            remaining_lesser_isotope = remaining_mass - isotope < mass_target_delta
            remaining_greater_isotope = remaining_mass - isotope > -mass_target_delta
            remaining_within_range = remaining_lesser_isotope & remaining_greater_isotope
            remaining_meets_precursor = remaining_meets_precursor | remaining_within_range
            if j > 0:
                remaining_mass[remaining_within_range] = remaining_mass[remaining_within_range] - isotope

        remaining_mass_expanded = remaining_mass[:, None].expand(effective_batch_size, self.vocab_size)
        mass_target_expanded = mass_target_delta[:, None].expand(effective_batch_size, self.vocab_size)

        valid_mass = remaining_mass_expanded - residue_mass_delta > -mass_target_expanded
        for mass_offset in self.residue_target_offsets:
            for j in range(0, max_isotope + 1, 1):
                isotope = torch.tensor(CARBON_MASS_DELTA * j, dtype=self.float_dtype, device=device)
                mass_lesser_isotope = remaining_mass_expanded - residue_mass_delta < mass_target_expanded + isotope + mass_offset
                mass_greater_isotope = remaining_mass_expanded - residue_mass_delta > -mass_target_expanded + isotope + mass_offset
                valid_mass = valid_mass | (mass_lesser_isotope & mass_greater_isotope)

        knapsack_valid_mass = self._filter_knapsack(
            remaining_mass=remaining_mass,
            mass_target_delta=mass_target_delta,
            mass_target_expanded=mass_target_expanded,
        )
        valid_mass = valid_mass & knapsack_valid_mass

        next_token_probabilities_filtered = next_token_probabilities.clone()
        next_token_probabilities_filtered[~valid_mass] = -float("inf")
        next_token_probabilities_filtered[:, eos_index] = -float("inf")
        next_token_probabilities_filtered[:, pad_index] = -float("inf")
        next_token_probabilities_filtered[:, sos_index] = -float("inf")
        next_token_probabilities_filtered[:, self.suppressed_residue_indices] = -float("inf")

        if self.disable_terminal_residues_anywhere:
            remaining_mass_isotope = remaining_mass[:, None].expand(effective_batch_size, max_isotope + 1) - torch.tensor(
                CARBON_MASS_DELTA, dtype=self.float_dtype, device=device
            ) * torch.arange(max_isotope + 1, device=device, dtype=self.float_dtype)
            remaining_mass_isotope_delta = (
                remaining_mass_isotope[:, :, None].expand(
                    effective_batch_size,
                    max_isotope + 1,
                    self.terminal_residue_indices.shape[0],
                )
                - self.residue_masses[self.terminal_residue_indices]
            )
            allow_terminal = (remaining_mass_isotope_delta.abs() < mass_target_delta[:, None, None]).any(dim=1)
            allow_terminal_full = torch.ones(
                (effective_batch_size, self.vocab_size),
                device=device,
                dtype=bool,
            )
            allow_terminal_full[:, self.terminal_residue_indices] = allow_terminal
            next_token_probabilities_filtered[~allow_terminal_full] = -float("inf")

        return remaining_meets_precursor, next_token_probabilities_filtered

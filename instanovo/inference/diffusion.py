from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, cast

import torch
from jaxtyping import Bool, Float, Integer
from torch.distributions import Categorical

from instanovo.constants import (
    CARBON_MASS_DELTA,
    DIFFUSION_EVAL_STEPS,
    DIFFUSION_SCHEDULE_STEPS,
    DIFFUSION_START_STEP,
    H2O_MASS,
    PrecursorDimension,
)
from instanovo.diffusion.multinomial_diffusion import DiffusionLoss, InstaNovoPlus
from instanovo.inference.interfaces import Decoder
from instanovo.types import Peptide, PrecursorFeatures, Spectrum, SpectrumMask
from instanovo.types.sequences import Token


class DiffusionDecoder(Decoder):
    """Class for decoding from a diffusion model by forward sampling.

    Args:
        model: The diffusion model to decode from.
        suppressed_residues: Residues the model must never emit. Their
            log-probability is set to `-inf` at every denoising step.
    """

    def __init__(
        self,
        model: InstaNovoPlus,
        suppressed_residues: Sequence[Token] | None = None,
    ) -> None:
        # InstaNovoPlus is not a Decodable, so the model is stored here rather than through Decoder.__init__.
        self.model: InstaNovoPlus = model

        self.time_steps = self.model.time_steps
        self.residue_set = self.model.residue_set
        self.loss_function = DiffusionLoss(model=self.model)

        (
            self.suppressed_residue_indices,
            self.terminal_residue_indices,
        ) = self._resolve_suppression_indices(suppressed_residues, residue_set=self.residue_set)

    def _scale_step(self, step: int) -> int:
        """A step of the 20-step refinement schedule, moved to the same share of this model's time steps."""
        return min(self.time_steps - 1, round(step * self.time_steps / DIFFUSION_SCHEDULE_STEPS))

    @property
    def default_start_step(self) -> int:
        """The step at which refinement inserts the initial sequence: 15 of 20, 150 of 200."""
        return self._scale_step(DIFFUSION_START_STEP)

    @property
    def default_eval_steps(self) -> tuple[int, ...]:
        """The steps whose losses score a sequence: (3, 8, 13, 18) of 20, (30, 80, 130, 180) of 200."""
        return tuple(self._scale_step(step) for step in DIFFUSION_EVAL_STEPS)

    def decode(
        self,
        spectra: Float[Spectrum, " batch"],
        precursors: Float[PrecursorFeatures, " batch"],
        spectra_padding_mask: Bool[SpectrumMask, " batch"],
        initial_sequence: Integer[Peptide, " batch"] | None = None,
        start_step: int | None = None,
        eval_steps: tuple[int, ...] | None = None,
        beam_size: int = 1,
        precursor_tolerance_ppm: float = 50.0,
        max_isotope: int = 1,
        return_encoder_output: bool = False,
        encoder_output_reduction: Literal["mean", "max", "sum"] = "mean",
        return_beam: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Decoding predictions from a diffusion model by forward sampling.

        Args:
            spectra:
                A batch of spectra to be decoded.

            precursors:
                Precursor mass, charge and m/z for a batch of spectra.

            spectra_padding_mask:
                Padding mask for a batch of variable length spectra.

            initial_sequence:
                An initial sequence for the model to refine. If no initial sequence is
                provided (the value is None), will sample a random sequence from a uniform unigram
                model. Defaults to None.

            start_step:
                The step at which to insert the initial sequence and start refinement. Defaults to
                `default_start_step`. Without an initial sequence, decoding starts at `time_steps - 1`
                and this is ignored.

            eval_steps:
                The steps at which to evaluate the loss and compute the log-probabilities. Defaults to
                `default_eval_steps`.

            beam_size:
                The number of sequences to sample per spectrum.

            precursor_tolerance_ppm:
                The largest relative error, in parts per million, at which a
                sequence's mass still matches the precursor mass.

            max_isotope:
                The maximum number of 13C isotope spacings by which the precursor mass may
                be off when matching.

            return_encoder_output:
                Whether to return the encoder output.

            encoder_output_reduction:
                The reduction to apply to the encoder output.
                Valid values are "mean", "max" and "sum".
                Defaults to "mean".

            return_beam:
                Also return every sampled sequence, not only the best one.

            **kwargs:
                Ignored, accepted so that all decoders can be called alike.

        Returns:
            The best sample for each spectrum, preferring samples that match the precursor mass:
                - "predictions": list[list[Token]], the residues of each prediction
                - "meets_precursor": list[bool]
                - "prediction_log_probability": list[float]
                - "encoder_output": the reduced encoder output of each spectrum, with `return_encoder_output`
            With `return_beam`, also for each sample `i`:
                - "predictions_beam_{i}": list[list[Token]]
                - "predictions_log_probability_beam_{i}": list[float]
            The model scores whole sequences only, so there are no per-token log-probabilities.
        """
        device = spectra.device
        sequence_length = self.model.config.max_length
        batch_size, num_classes = spectra.size(0), len(self.residue_set)
        effective_batch_size = batch_size * beam_size

        spectra_expanded = spectra.repeat_interleave(beam_size, dim=0)
        spectra_padding_mask_expanded = spectra_padding_mask.repeat_interleave(beam_size, dim=0)
        precursors_expanded = precursors.repeat_interleave(beam_size, dim=0)

        if initial_sequence is None:
            # Sample uniformly
            initial_distribution = Categorical(torch.ones(effective_batch_size, sequence_length, num_classes) / num_classes)
            sample = initial_distribution.sample().to(device)
            start_step = self.time_steps - 1
        else:
            start_step = self.default_start_step if start_step is None else start_step
            sample = initial_sequence.repeat_interleave(beam_size, dim=0)
        eval_steps = self.default_eval_steps if eval_steps is None else eval_steps
        for name, steps in (("start_step", (start_step,)), ("eval_steps", eval_steps)):
            if not all(0 <= step < self.time_steps for step in steps):
                raise ValueError(f"{name} {steps} must lie in [0, {self.time_steps}), the model's diffusion time steps.")

        peptide_mask = torch.zeros(effective_batch_size, sequence_length).bool().to(device)

        log_probs = torch.zeros((effective_batch_size, sequence_length)).to(device)
        x_0_mask = self._x_0_mask(sequence_length, num_classes)
        # Sample through reverse process
        for t in range(start_step, -1, -1):
            times = (t * torch.ones((effective_batch_size,))).long().to(spectra.device)
            distribution = Categorical(
                logits=self.model.reverse_distribution(
                    x_t=sample,
                    time=times,
                    x_0_mask=x_0_mask,
                    spectra=spectra_expanded,
                    spectra_padding_mask=spectra_padding_mask_expanded,
                    precursors=precursors_expanded,
                    x_padding_mask=peptide_mask,
                )
            )
            sample = distribution.sample()

        # Calculate log-probabilities as average loss across `eval_steps`
        losses = []
        for t in eval_steps:
            times = (t * torch.ones((effective_batch_size,))).long().to(spectra.device)
            losses.append(
                self.loss_function._compute_loss(
                    x_0=sample,
                    t=times,
                    spectra=spectra_expanded,
                    spectra_padding_mask=spectra_padding_mask_expanded,
                    precursors=precursors_expanded,
                    x_padding_mask=peptide_mask,
                )
            )
        # Each loss is a KL divergence (or an Negative Log-Likelihood at t=0), so it is non-negative. Clamp the
        # float32 rounding noise below 0 so that no log-probability exceeds 0.
        log_probs = (-torch.stack(losses).clamp(min=0).mean(dim=0).cpu()).tolist()
        sequences = self._extract_predictions(sample)

        # convert to batch_size, beam_size format
        completed_beams: list[list[dict[str, Any]]] = [[] for _ in range(batch_size)]

        for idx in range(effective_batch_size):
            batch_idx = idx // beam_size

            sequence = sequences[idx]
            sequence_mass = sum([self.model.residue_set.get_mass(residue) for residue in sequence])
            # Check precursor matching
            precursor_mass = precursors[batch_idx, PrecursorDimension.PRECURSOR_MASS.value]
            remaining_mass = precursor_mass - sequence_mass - H2O_MASS
            tolerance_da = precursor_tolerance_ppm * precursor_mass * 1e-6

            # Check if mass within range, including isotopes
            remaining_meets_precursor = False
            for j in range(0, max_isotope + 1, 1):
                isotope = CARBON_MASS_DELTA * j
                remaining_lesser_isotope = remaining_mass - isotope < tolerance_da
                remaining_greater_isotope = remaining_mass - isotope > -tolerance_da
                remaining_meets_precursor = remaining_meets_precursor | (remaining_lesser_isotope & remaining_greater_isotope)

            completed_beams[batch_idx].append(
                {
                    "predictions": sequences[idx],
                    "meets_precursor": remaining_meets_precursor,
                    "prediction_log_probability": log_probs[idx],
                }
            )

        # Sort beams by meets_precursor and prediction_log_probability
        # Index 0 is the best beam
        for batch_idx in range(batch_size):
            completed_beams[batch_idx].sort(key=lambda x: (x["meets_precursor"], x["prediction_log_probability"]), reverse=True)

        result: dict[str, Any] = {
            "predictions": [],
            "meets_precursor": [],
            "prediction_log_probability": [],
        }
        if return_beam:
            for i in range(beam_size):
                result[f"predictions_beam_{i}"] = []
                result[f"predictions_log_probability_beam_{i}"] = []

        for batch_idx in range(batch_size):
            if return_beam:
                for beam_idx in range(beam_size):
                    result[f"predictions_beam_{beam_idx}"].append(completed_beams[batch_idx][beam_idx]["predictions"])
                    result[f"predictions_log_probability_beam_{beam_idx}"].append(completed_beams[batch_idx][beam_idx]["prediction_log_probability"])

            result["predictions"].append(completed_beams[batch_idx][0]["predictions"])
            result["meets_precursor"].append(completed_beams[batch_idx][0]["meets_precursor"])
            result["prediction_log_probability"].append(completed_beams[batch_idx][0]["prediction_log_probability"])

        if return_encoder_output:
            # Extract encoder output from cache
            encoder_output = cast(torch.Tensor | None, self.model.transition_model.cache_cond_emb)
            encoder_mask = cast(torch.Tensor | None, self.model.transition_model.cache_cond_padding_mask)

            if encoder_output is None or encoder_mask is None:
                raise ValueError("Could not extract encoder output from model to return as encoder output.")

            # The cache holds the beam-expanded batch, whose `beam_size` copies of a spectrum are identical.
            result["encoder_output"] = self._reduce_encoder_output(encoder_output[::beam_size], encoder_mask[::beam_size], encoder_output_reduction)

        return result

    def _x_0_mask(self, sequence_length: int, num_classes: int) -> Float[torch.Tensor, "token residue"] | None:
        """The residues the clean sequence may hold at each position: 0 if allowed, -inf if not.

        Suppressed residues are forbidden everywhere. Unlike the transformer decoders, which build
        sequences in reverse and so decide this from the remaining precursor mass, diffusion samples
        every position jointly and in sequence order: position 0 is the N-terminus, so an N-terminal
        modification is allowed there and nowhere else.

        The mask applies to the model's prediction of the clean sequence, not to each step's sample,
        so the intermediate noise stays as in training while the final sample stays clean. See
        `InstaNovoPlus.reverse_distribution`.

        Args:
            sequence_length: The number of positions.
            num_classes: The size of the residue vocabulary.

        Returns:
            The mask, or None when nothing is forbidden.
        """
        suppress = self.suppressed_residue_indices.numel() > 0
        terminal = self.terminal_residue_indices.numel() > 0
        if not (suppress or terminal):
            return None
        mask = torch.zeros(sequence_length, num_classes)
        if suppress:
            mask[:, self.suppressed_residue_indices] = -float("inf")
        if terminal:
            mask[1:, self.terminal_residue_indices] = -float("inf")
        return mask

    def _extract_predictions(self, sample: Integer[Peptide, " batch"]) -> list[list[Token]]:
        output = []
        for sequence in sample:
            tokens = sequence.tolist()
            if self.residue_set.EOS_INDEX in sequence:
                peptide = tokens[: tokens.index(self.residue_set.EOS_INDEX)]
            else:
                peptide = tokens
            output.append(self.residue_set.decode(peptide, reverse=False))  # we do not reverse peptide for diffusion
        return output

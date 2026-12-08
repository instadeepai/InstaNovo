from __future__ import annotations

from typing import Any, Literal

import torch
from jaxtyping import Float

from instanovo.__init__ import console
from instanovo.constants import CARBON_MASS_DELTA, H2O_MASS, MASS_SCALE, PrecursorDimension
from instanovo.inference.interfaces import Decodable, Decoder
from instanovo.types import PrecursorFeatures, Spectrum
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger


class BeamSearchDecoderFast(Decoder):
    """Faster beam search decoder that avoids per-step CPU-GPU synchronization.

    The decoding logic is kept equivalent to ``BeamSearchDecoder`` but:
    - completed beams are recorded into pre-allocated GPU tensors instead of
      Python lists;
    - token log probabilities are accumulated into a GPU tensor instead of a
      Python dict keyed by strings;
    - sequence decoding (index -> residue string) happens once at the end;
    - beams without a legal continuation are terminated instead of being
      restarted with a PAD;
    - by default only the beams that can still change the result are scored
      (``compact_forward``). Scoring fewer rows changes the shape of the
      model's forward pass, so under mixed precision the score of a row can
      differ from the one it gets in the full decoder at rounding level, and
      close candidates can change places. With ``compact_forward=False`` every
      row is scored at every step, as in ``BeamSearchDecoder``: the beams of a
      spectrum that never restarts a beam then come out identical, log
      probabilities included, for a smaller speed-up.

    Subclasses can override :meth:`_filter_next_token_probabilities` to add
    additional constraints (e.g. the knapsack filter).
    """

    def __init__(
        self,
        model: Decodable,
        suppressed_residues: list[str] | None = None,
        mass_scale: int = MASS_SCALE,
        disable_terminal_residues_anywhere: bool = True,
        keep_invalid_mass_sequences: bool = True,
        float_dtype: torch.dtype = torch.float64,
        compact_forward: bool = True,
    ):
        super().__init__(model=model)
        self.mass_scale = mass_scale
        self.disable_terminal_residues_anywhere = disable_terminal_residues_anywhere
        self.keep_invalid_mass_sequences = keep_invalid_mass_sequences
        self.float_dtype = float_dtype
        self.compact_forward = compact_forward

        suppressed_residues = suppressed_residues or []

        if not hasattr(model, "residue_set"):
            raise AttributeError("The model is missing the required attribute: residue_set")

        self.residue_masses = torch.zeros((len(self.model.residue_set),), dtype=self.float_dtype)
        terminal_residues_idx: list[int] = []
        suppressed_residues_idx: list[int] = []
        residue_target_offsets: list[float] = [0.0]

        for i, residue in enumerate(model.residue_set.vocab):
            if residue in self.model.residue_set.special_tokens:
                continue
            self.residue_masses[i] = self.model.residue_set.get_mass(residue)
            if not residue[0].isalpha():
                terminal_residues_idx.append(i)
            if self.residue_masses[i] < 0:
                residue_target_offsets.append(self.residue_masses[i])

            if residue in suppressed_residues:
                suppressed_residues_idx.append(i)
                suppressed_residues.remove(residue)

        if len(suppressed_residues) > 0:
            logger.warning(f"Some suppressed residues not found in vocabulary: {suppressed_residues}")

        self.terminal_residue_indices = torch.tensor(terminal_residues_idx, dtype=torch.long)
        self.suppressed_residue_indices = torch.tensor(suppressed_residues_idx, dtype=torch.long)
        self.residue_target_offsets = torch.tensor(residue_target_offsets, dtype=self.float_dtype)

        self.vocab_size = len(self.model.residue_set)

    def decode(  # type:ignore
        self,
        spectra: Float[Spectrum, " batch"],
        precursors: Float[PrecursorFeatures, " batch"],
        beam_size: int,
        max_length: int,
        mass_tolerance: float = 5e-5,
        max_isotope: int = 1,
        min_log_prob: float = -float("inf"),
        return_encoder_output: bool = False,
        encoder_output_reduction: Literal["mean", "max", "sum", "full"] = "mean",
        return_beam: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        """Decode predicted residue sequence for a batch of spectra using beam search."""
        batch_size = spectra.shape[0]
        effective_batch_size = batch_size * beam_size
        device = spectra.device

        self.residue_masses = self.residue_masses.to(device)

        delta_ppm_tol = mass_tolerance * 10**6
        residue_mass_delta = self.residue_masses.expand(effective_batch_size, self.residue_masses.shape[0])

        with torch.no_grad():
            (spectrum_encoding, spectrum_mask), _ = self.model.init(spectra, precursors)

            spectrum_encoding_expanded = spectrum_encoding.repeat_interleave(beam_size, dim=0)
            spectrum_mask_expanded = spectrum_mask.repeat_interleave(beam_size, dim=0)

            pad_index = self.model.residue_set.PAD_INDEX
            eos_index = self.model.residue_set.EOS_INDEX
            sos_index = self.model.residue_set.SOS_INDEX

            tokens = torch.full(
                (effective_batch_size, max_length + 1),
                fill_value=pad_index,
                dtype=torch.long,
                device=device,
            )
            scores = torch.full(
                (effective_batch_size, max_length + 1, self.vocab_size),
                fill_value=-float("inf"),
                dtype=torch.float32,
                device=device,
            )

            log_probabilities = torch.zeros((effective_batch_size, 1), device=device, dtype=torch.float32)
            complete_beams = torch.zeros(effective_batch_size, device=device, dtype=bool)
            # A row selected through the PAD "restart" fallback (topk_is_inf) has no
            # legal continuation. The original loop kept it and appended a PAD, which
            # costs nothing: the row stayed in the beam, its completions were copies of
            # sequences already in the pool or records with a PAD in their token
            # history, and the loop ran on to max_length. Such rows are terminated
            # here: never parents, never written to the history pool.
            dead_beams = torch.zeros(effective_batch_size, device=device, dtype=bool)
            is_first_complete = torch.zeros(effective_batch_size, device=device, dtype=bool)

            precursors_expanded = precursors.repeat_interleave(beam_size, dim=0)
            precursor_mass = precursors_expanded[:, PrecursorDimension.PRECURSOR_MASS.value]
            mass_target_delta = delta_ppm_tol * precursor_mass.to(self.float_dtype) * 1e-6
            remaining_mass = precursor_mass.to(self.float_dtype) - H2O_MASS

            # Reset the knapsack subclass's per-decode bound on the chart span width (it only
            # depends on the precursor masses, so it can be computed once per decode instead of
            # once per step).
            if hasattr(self, "_max_span"):
                self._max_span = None

            constant_beam_indices = torch.arange(beam_size, device=device)[None, :].repeat_interleave(batch_size, dim=0)

            history_tokens = torch.full(
                (batch_size, beam_size, max_length + 1, max_length + 1),
                fill_value=pad_index,
                dtype=torch.long,
                device=device,
            )
            history_scores = torch.full(
                (batch_size, beam_size, max_length + 1, max_length + 1),
                fill_value=0.0,
                dtype=torch.float32,
                device=device,
            )
            history_mask = torch.zeros(
                (batch_size, beam_size, max_length + 1),
                dtype=torch.bool,
                device=device,
            )
            history_fits = torch.zeros(
                (batch_size, beam_size, max_length + 1),
                dtype=torch.bool,
                device=device,
            )
            history_log_probs = torch.full(
                (batch_size, beam_size, max_length + 1),
                fill_value=-float("inf"),
                dtype=torch.float32,
                device=device,
            )
            history_mass_errors = torch.full(
                (batch_size, beam_size, max_length + 1),
                fill_value=-float("inf"),
                dtype=self.float_dtype,
                device=device,
            )

            history_written = torch.zeros(effective_batch_size, dtype=torch.bool, device=device)
            last_processed_step = -1

            for i in range(max_length):
                if (complete_beams | dead_beams).all():
                    break

                # Only the rows that can still matter are scored; every other
                # row would get an all--inf filtered probability row anyway, so
                # leaving it at -inf changes nothing:
                # - live rows;
                # - rows that completed in the previous step: their filter
                #   output (mass fit / error) feeds the deferred history write
                #   below;
                # - dead (PAD-restarted) rows while their spectrum still has a
                #   live row: the EOS probability restored on such a row can
                #   take a top-k rank, so dropping the row could displace live
                #   candidates. The child of such a pick is dead and complete:
                #   never written, never a parent.
                if self.compact_forward:
                    live_rows = ~(complete_beams | dead_beams)
                    group_has_live = live_rows.view(batch_size, beam_size).any(dim=-1).repeat_interleave(beam_size)
                    fwd_mask = live_rows | is_first_complete | (dead_beams & group_has_live)
                else:
                    fwd_mask = torch.ones(effective_batch_size, dtype=torch.bool, device=device)
                fwd_idx = fwd_mask.nonzero(as_tuple=True)[0]

                sequences_input = tokens.index_select(0, fwd_idx)[:, :i]
                batch = (
                    sequences_input,
                    precursors_expanded.index_select(0, fwd_idx),
                    spectrum_encoding_expanded.index_select(0, fwd_idx),
                    spectrum_mask_expanded.index_select(0, fwd_idx),
                )
                next_token_probabilities = torch.full(
                    (effective_batch_size, self.vocab_size),
                    fill_value=-float("inf"),
                    dtype=torch.float32,
                    device=device,
                )
                next_token_probabilities[fwd_idx] = self.model.score_candidates(*batch)

                # Filtering is delegated to a helper so subclasses can extend it.
                remaining_meets_precursor, next_token_probabilities_filtered = self._filter_next_token_probabilities(
                    next_token_probabilities=next_token_probabilities,
                    remaining_mass=remaining_mass,
                    mass_target_delta=mass_target_delta,
                    residue_mass_delta=residue_mass_delta,
                    max_isotope=max_isotope,
                    eos_index=eos_index,
                    pad_index=pad_index,
                    sos_index=sos_index,
                    device=device,
                )

                next_beam_no_predictions = next_token_probabilities_filtered.isinf().all(-1)

                # Completed beams must not be expanded or "restarted".  Forcing
                # their probabilities to -inf prevents them from being selected as
                # parents, which in turn removes duplicate completed sequences and
                # makes explicit de-duplication unnecessary.
                next_token_probabilities_filtered[complete_beams] = -float("inf")
                next_token_probabilities_filtered[dead_beams] = -float("inf")

                # Write beams that completed in the previous step.
                # The previous step selected the token at position i-1, so the
                # completed sequence has length i and belongs at history step i-1.
                if is_first_complete.any():
                    self._write_history(
                        tokens=tokens,
                        scores=scores,
                        step=i - 1,
                        write_mask=is_first_complete & ~history_written & ~dead_beams,
                        mass_fit=remaining_meets_precursor,
                        mass_error=remaining_mass,
                        log_probs=log_probabilities[:, 0],
                        history_tokens=history_tokens,
                        history_scores=history_scores,
                        history_mask=history_mask,
                        history_fits=history_fits,
                        history_log_probs=history_log_probs,
                        history_mass_errors=history_mass_errors,
                        batch_size=batch_size,
                        beam_size=beam_size,
                    )
                    history_written = history_written | (is_first_complete & ~history_written)

                # Force EOS where appropriate.
                next_token_probabilities_filtered[remaining_meets_precursor, :] = -float("inf")
                if self.keep_invalid_mass_sequences:
                    allow_eos = (remaining_meets_precursor | next_beam_no_predictions) & ~complete_beams
                else:
                    allow_eos = remaining_meets_precursor & ~complete_beams
                next_eos_probs = next_token_probabilities[allow_eos, eos_index]
                next_token_probabilities_filtered[allow_eos, eos_index] = next_eos_probs

                # Select top-k beams.
                log_probabilities_expanded = log_probabilities.repeat_interleave(self.vocab_size, dim=1)
                log_probabilities_expanded = log_probabilities_expanded + next_token_probabilities_filtered

                log_probabilities_beams = log_probabilities_expanded.view(-1, beam_size, self.vocab_size)
                if i == 0 and beam_size > 1:
                    log_probabilities_beams[:, 1:] = -float("inf")

                log_probabilities_beams = log_probabilities_beams.view(-1, beam_size * self.vocab_size)

                topk_values, topk_indices = log_probabilities_beams.topk(beam_size, dim=-1)
                topk_is_inf = topk_values.isinf()

                beam_indices = topk_indices // self.vocab_size
                beam_indices[topk_is_inf] = constant_beam_indices[topk_is_inf]
                beam_indices_full = (beam_indices + torch.arange(batch_size, device=device)[:, None] * beam_size).view(-1)

                next_token = topk_indices % self.vocab_size
                next_token[topk_is_inf] = pad_index
                next_token = next_token.view(-1)

                # Reorder state according to selected beams.
                tokens = tokens[beam_indices_full]
                scores = scores[beam_indices_full]
                log_probabilities = log_probabilities[beam_indices_full]
                next_token_probabilities = next_token_probabilities[beam_indices_full]
                remaining_mass = remaining_mass[beam_indices_full]
                complete_beams = complete_beams[beam_indices_full]
                dead_beams = dead_beams[beam_indices_full]
                history_written = history_written[beam_indices_full]
                # Terminate beams created by the PAD "restart" fallback.
                dead_beams |= topk_is_inf.view(-1)

                # Record selected token and its raw score.
                tokens[:, i] = next_token
                scores[torch.arange(effective_batch_size, device=device), i, next_token] = next_token_probabilities[
                    torch.arange(effective_batch_size, device=device), next_token
                ]

                next_masses = self.residue_masses[next_token]
                remaining_mass = remaining_mass - next_masses

                next_token_probabilities[:, pad_index] = 0
                next_probabilities = torch.gather(next_token_probabilities, 1, next_token[:, None])
                next_probabilities[complete_beams] = 0
                next_probabilities[dead_beams] = 0
                log_probabilities = log_probabilities + next_probabilities

                # Termination.
                beam_confidence_filter = log_probabilities[:, 0] < min_log_prob
                next_token_is_eos = next_token == eos_index
                next_token_is_pad = next_token == pad_index
                next_is_complete = next_token_is_eos | beam_confidence_filter

                complete_beams = complete_beams | next_is_complete
                is_first_complete = next_is_complete

                last_processed_step = i

                if next_token_is_pad.all():
                    break

            # Write any beams completed at the final step.
            # last_processed_step is the index of the last token we actually
            # selected, so the current sequence length is last_processed_step+1.
            # NOTE: ``remaining_meets_precursor`` still refers to the row order
            # before the last top-k reordering, so recompute the mass-fit flags
            # from the current (reordered) ``remaining_mass`` to keep the fits
            # flags aligned with the write mask.
            final_meets_precursor = self._meets_precursor(
                remaining_mass=remaining_mass,
                mass_target_delta=mass_target_delta,
                max_isotope=max_isotope,
                device=device,
            )
            if is_first_complete.any():
                self._write_history(
                    tokens=tokens,
                    scores=scores,
                    step=last_processed_step,
                    write_mask=is_first_complete & ~history_written & ~dead_beams,
                    mass_fit=final_meets_precursor,
                    mass_error=remaining_mass,
                    log_probs=log_probabilities[:, 0],
                    history_tokens=history_tokens,
                    history_scores=history_scores,
                    history_mask=history_mask,
                    history_fits=history_fits,
                    history_log_probs=history_log_probs,
                    history_mass_errors=history_mass_errors,
                    batch_size=batch_size,
                    beam_size=beam_size,
                )
                history_written = history_written | (is_first_complete & ~history_written)

            # If keeping invalid mass sequences, also record current beams.
            if self.keep_invalid_mass_sequences:
                self._write_history(
                    tokens=tokens,
                    scores=scores,
                    step=last_processed_step,
                    write_mask=~history_written & ~dead_beams,
                    mass_fit=final_meets_precursor,
                    mass_error=remaining_mass,
                    log_probs=log_probabilities[:, 0],
                    history_tokens=history_tokens,
                    history_scores=history_scores,
                    history_mask=history_mask,
                    history_fits=history_fits,
                    history_log_probs=history_log_probs,
                    history_mass_errors=history_mass_errors,
                    batch_size=batch_size,
                    beam_size=beam_size,
                )

            top_completed_beams = self._get_top_n_beams(
                history_tokens=history_tokens,
                history_scores=history_scores,
                history_mask=history_mask,
                history_fits=history_fits,
                history_log_probs=history_log_probs,
                history_mass_errors=history_mass_errors,
                beam_size=beam_size,
                precursor_mass=precursor_mass,
                precursors=precursors,
            )

            result: dict[str, Any] = {
                "predictions": [],
                "prediction_log_probability": [],
                "prediction_token_log_probabilities": [],
            }
            if return_beam:
                for i in range(beam_size):
                    result[f"predictions_beam_{i}"] = []
                    result[f"predictions_log_probability_beam_{i}"] = []
                    result[f"predictions_token_log_probabilities_beam_{i}"] = []

            for batch_idx in range(batch_size):
                if return_beam:
                    for beam_idx in range(beam_size):
                        result[f"predictions_beam_{beam_idx}"].append("".join(top_completed_beams[batch_idx][beam_idx]["predictions"]))
                        result[f"predictions_log_probability_beam_{beam_idx}"].append(
                            top_completed_beams[batch_idx][beam_idx]["prediction_log_probability"]
                        )
                        result[f"predictions_token_log_probabilities_beam_{beam_idx}"].append(
                            top_completed_beams[batch_idx][beam_idx]["prediction_token_log_probabilities"]
                        )

                result["predictions"].append(top_completed_beams[batch_idx][0]["predictions"])
                result["prediction_log_probability"].append(top_completed_beams[batch_idx][0]["prediction_log_probability"])
                result["prediction_token_log_probabilities"].append(top_completed_beams[batch_idx][0]["prediction_token_log_probabilities"])

            if return_encoder_output:
                encoder_output = spectrum_encoding.float().cpu()
                encoder_mask = (1 - spectrum_mask.float()).cpu()
                encoder_output = encoder_output * encoder_mask.unsqueeze(-1)
                if encoder_output_reduction == "mean":
                    count = encoder_mask.sum(dim=1).unsqueeze(-1).clamp(min=1)
                    encoder_output = encoder_output.sum(dim=1) / count
                elif encoder_output_reduction == "max":
                    encoder_output[encoder_output == 0] = -float("inf")
                    encoder_output = encoder_output.max(dim=1)[0]
                elif encoder_output_reduction == "sum":
                    encoder_output = encoder_output.sum(dim=1)
                elif encoder_output_reduction == "full":
                    raise NotImplementedError("Full encoder output reduction is not yet implemented")
                else:
                    raise ValueError(f"Invalid encoder output reduction: {encoder_output_reduction}")
                result["encoder_output"] = list(encoder_output.numpy())

            return result

    def _meets_precursor(
        self,
        remaining_mass: torch.Tensor,
        mass_target_delta: torch.Tensor,
        max_isotope: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Check whether remaining mass is within tolerance of a valid precursor.

        Unlike the isotope loop inside ``_filter_next_token_probabilities`` this
        does not mutate ``remaining_mass``.
        """
        meets = torch.zeros(remaining_mass.shape[0], device=device, dtype=bool)
        for j in range(0, max_isotope + 1, 1):
            isotope = CARBON_MASS_DELTA * j
            within_range = (remaining_mass - isotope).abs() < mass_target_delta
            meets = meets | within_range
        return meets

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
        """Apply precursor-mass constraints and token masks.

        Returns:
            remaining_meets_precursor: bool tensor (effective_batch_size,)
            filtered_next_token_probabilities: float tensor
                (effective_batch_size, vocab_size)
        """
        effective_batch_size = next_token_probabilities.shape[0]

        remaining_meets_precursor = torch.zeros(effective_batch_size, device=device, dtype=bool)
        for j in range(0, max_isotope + 1, 1):
            isotope = CARBON_MASS_DELTA * j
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
                isotope = CARBON_MASS_DELTA * j
                mass_lesser_isotope = remaining_mass_expanded - residue_mass_delta < mass_target_expanded + isotope + mass_offset
                mass_greater_isotope = remaining_mass_expanded - residue_mass_delta > -mass_target_expanded + isotope + mass_offset
                valid_mass = valid_mass | (mass_lesser_isotope & mass_greater_isotope)

        next_token_probabilities_filtered = next_token_probabilities.clone()
        next_token_probabilities_filtered[~valid_mass] = -float("inf")
        next_token_probabilities_filtered[:, eos_index] = -float("inf")
        next_token_probabilities_filtered[:, pad_index] = -float("inf")
        next_token_probabilities_filtered[:, sos_index] = -float("inf")
        next_token_probabilities_filtered[:, self.suppressed_residue_indices] = -float("inf")

        if self.disable_terminal_residues_anywhere:
            remaining_mass_isotope = remaining_mass[:, None].expand(effective_batch_size, max_isotope + 1) - CARBON_MASS_DELTA * (
                torch.arange(max_isotope + 1, device=device)
            )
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

    def _write_history(
        self,
        tokens: torch.Tensor,
        scores: torch.Tensor,
        step: int,
        write_mask: torch.Tensor,
        mass_fit: torch.Tensor,
        mass_error: torch.Tensor,
        log_probs: torch.Tensor,
        history_tokens: torch.Tensor,
        history_scores: torch.Tensor,
        history_mask: torch.Tensor,
        history_fits: torch.Tensor,
        history_log_probs: torch.Tensor,
        history_mass_errors: torch.Tensor,
        batch_size: int,
        beam_size: int,
    ) -> None:
        """Cache beams selected by ``write_mask`` into history tensors."""
        if not write_mask.any():
            return

        effective_batch_size = batch_size * beam_size

        flat_tokens = tokens.view(batch_size, beam_size, -1)
        seq_len = step + 1
        selected_scores = scores[:, :seq_len, :].gather(2, flat_tokens.view(effective_batch_size, -1)[:, :seq_len].unsqueeze(-1)).squeeze(-1)

        selected_scores = selected_scores.view(batch_size, beam_size, -1)

        write_mask_b = write_mask.view(batch_size, beam_size)
        write_mask_step = write_mask_b.unsqueeze(-1)

        history_tokens[:, :, step, :seq_len] = torch.where(
            write_mask_step,
            flat_tokens[:, :, :seq_len],
            history_tokens[:, :, step, :seq_len],
        )
        history_scores[:, :, step, :seq_len] = torch.where(
            write_mask_step,
            selected_scores,
            history_scores[:, :, step, :seq_len],
        )
        history_mask[:, :, step] = torch.where(
            write_mask_b,
            torch.ones_like(history_mask[:, :, step]),
            history_mask[:, :, step],
        )
        history_fits[:, :, step] = torch.where(
            write_mask_b,
            mass_fit.view(batch_size, beam_size),
            history_fits[:, :, step],
        )
        history_log_probs[:, :, step] = torch.where(
            write_mask_b,
            log_probs.view(batch_size, beam_size),
            history_log_probs[:, :, step],
        )
        history_mass_errors[:, :, step] = torch.where(
            write_mask_b,
            mass_error.view(batch_size, beam_size),
            history_mass_errors[:, :, step],
        )

    def _get_top_n_beams(
        self,
        history_tokens: torch.Tensor,
        history_scores: torch.Tensor,
        history_mask: torch.Tensor,
        history_fits: torch.Tensor,
        history_log_probs: torch.Tensor,
        history_mass_errors: torch.Tensor,
        beam_size: int,
        precursor_mass: torch.Tensor,
        precursors: torch.Tensor | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Select top-n beams from the cached history, then decode once on CPU.

        Completed beams are masked during decoding so they cannot be restarted.
        The final selection is fully vectorized across the batch: all history
        entries are flattened and scored with the original lexicographic
        ``(meets_precursor, log_probability)`` ranking key.
        """
        # Move history to CPU once so decoding does not synchronise the GPU.
        history_tokens = history_tokens.cpu()
        history_scores = history_scores.cpu()
        history_mask = history_mask.cpu()
        history_fits = history_fits.cpu()
        history_log_probs = history_log_probs.cpu()
        history_mass_errors = history_mass_errors.cpu()
        # Neutral precursor mass per spectrum (constant across beams).
        precursor_mass = precursor_mass.view(-1, beam_size)[:, 0].cpu().to(torch.float64)

        batch_size, beam_count, max_steps, max_len = history_tokens.shape
        flat_len = beam_count * max_steps

        default_beam = {
            "predictions": [],
            "mass_error": -float("inf"),
            "prediction_log_probability": -float("inf"),
            "prediction_token_log_probabilities": [],
        }

        # Flatten beam and step dimensions.
        flat_tokens = history_tokens.view(batch_size, flat_len, max_len)
        flat_scores = history_scores.view(batch_size, flat_len, max_len)
        flat_mask = history_mask.view(batch_size, flat_len)
        flat_fits = history_fits.view(batch_size, flat_len)
        flat_log_probs = history_log_probs.view(batch_size, flat_len)
        flat_mass_errors = history_mass_errors.view(batch_size, flat_len)

        # Step index for each flat entry: flatten order is beam-major, step-minor.
        flat_step = (
            torch.arange(max_steps, dtype=torch.long, device=history_tokens.device)
            .view(1, 1, max_steps)
            .expand(batch_size, beam_count, max_steps)
            .reshape(batch_size, flat_len)
        )

        # Score by (meets_precursor, log_probability); mask invalid entries to -inf.
        sort_key = flat_fits.to(torch.float64) * 1e6 + flat_log_probs.to(torch.float64)
        sort_key = sort_key.masked_fill(~flat_mask, -float("inf"))

        # Top-k across the flattened history dimension.
        _, top_indices = sort_key.topk(beam_size, dim=-1)  # (batch_size, beam_size)

        # Gather selected entries.
        gather_idx = top_indices.unsqueeze(-1).expand(-1, -1, max_len)
        selected_tokens = flat_tokens.gather(1, gather_idx)
        selected_scores = flat_scores.gather(1, gather_idx)
        selected_steps = flat_step.gather(1, top_indices)
        selected_fits = flat_fits.gather(1, top_indices)
        selected_log_probs = flat_log_probs.gather(1, top_indices)
        selected_mass_errors = flat_mass_errors.gather(1, top_indices)
        selected_mask = flat_mask.gather(1, top_indices)

        top_beams_per_row: list[list[dict[str, Any]]] = []
        eos_index = self.model.residue_set.EOS_INDEX
        for batch_idx in range(batch_size):
            beams: list[dict[str, Any]] = []
            for rank in range(beam_size):
                if not selected_mask[batch_idx, rank].item():
                    beams.append(default_beam.copy())
                    continue

                step = selected_steps[batch_idx, rank].item()
                seq_len = step + 1
                seq_tokens = selected_tokens[batch_idx, rank]
                seq_scores = selected_scores[batch_idx, rank]
                # Match the original decoder: the per-token list contains only
                # residues, so drop a trailing EOS token if the beam ended with one.
                if seq_tokens[seq_len - 1].item() == eos_index:
                    seq_len = seq_len - 1
                token_log_probs = seq_scores[:seq_len].tolist()
                token_log_probs = token_log_probs[::-1]

                beams.append(
                    {
                        "predictions": self.model.decode(seq_tokens),
                        "mass_error": selected_mass_errors[batch_idx, rank].item(),
                        "meets_precursor": selected_fits[batch_idx, rank].item(),
                        "prediction_log_probability": selected_log_probs[batch_idx, rank].item(),
                        "prediction_token_log_probabilities": token_log_probs,
                    }
                )

            top_beams_per_row.append(beams)

        return top_beams_per_row

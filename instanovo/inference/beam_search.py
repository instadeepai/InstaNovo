from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import torch
from jaxtyping import Float

from instanovo.__init__ import console
from instanovo.constants import MASS_SCALE
from instanovo.inference.interfaces import Decodable, meets_precursor_mass
from instanovo.inference.mass_constrained import MassConstrainedDecoder
from instanovo.types import PrecursorFeatures, Spectrum
from instanovo.types.sequences import Token
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger


class BeamSearchDecoder(MassConstrainedDecoder):
    """A class for decoding from de novo sequence models using beam search.

    This class conforms to the `Decoder` interface and decodes from
    models that conform to the `Decodable` interface.
    """

    def __init__(
        self,
        model: Decodable,
        suppressed_residues: Sequence[Token] | None = None,
        mass_scale: int = MASS_SCALE,
        keep_invalid_mass_sequences: bool = True,
        float_dtype: torch.dtype = torch.float64,
        use_kv_cache: bool = False,
    ):
        super().__init__(
            model,
            suppressed_residues=suppressed_residues,
            mass_scale=mass_scale,
            float_dtype=float_dtype,
            use_kv_cache=use_kv_cache,
        )
        self.keep_invalid_mass_sequences = keep_invalid_mass_sequences

    def decode(
        self,
        spectra: Float[Spectrum, " batch"],
        precursors: Float[PrecursorFeatures, " batch"],
        beam_size: int,
        max_length: int,
        precursor_tolerance_ppm: float = 50.0,
        max_isotope: int = 1,
        min_log_prob: float = -float("inf"),
        return_encoder_output: bool = False,
        encoder_output_reduction: Literal["mean", "max", "sum"] = "mean",
        return_beam: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Decode predicted residue sequence for a batch of spectra using beam search.

        Args:
            spectra:
                The spectra to be sequenced.

            precursors:
                The precursor mass, charge and mass-to-charge ratio.

            beam_size:
                The maximum size of the beam.
                Ignored in beam search.

            max_length:
                The maximum length of a residue sequence.

            precursor_tolerance_ppm:
                The largest relative error, in parts per million, at which a
                sequence's mass still matches the precursor mass.

            max_isotope:
                The maximum number of additional neutrons for isotopes
                whose mass a predicted sequence's mass is considered
                when comparing to the precursor mass.

                All additional nucleon numbers from 1 to `max_isotope` inclusive
                are considered.

            min_log_prob:
                Minimum log probability to stop decoding early. If a sequence
                probability is less than this value it is marked as complete.
                Defaults to -inf.

            return_encoder_output:
                Whether to return the encoder output.

            encoder_output_reduction:
                The reduction to apply to the encoder output.
                Valid values are "mean", "max" and "sum".
                Defaults to "mean".

            return_beam:
                Also return every beam, not only the best one.

            **kwargs:
                Ignored, accepted so that all decoders can be called alike.

        Returns:
            The best beam for each spectrum:
                - "predictions": list[list[Token]], the residues of each prediction
                - "prediction_log_probability": list[float]
                - "prediction_token_log_probabilities": list[list[float]]
                - "encoder_output": the reduced encoder output of each spectrum, with `return_encoder_output`
            With `return_beam`, also for each beam `i`:
                - "predictions_beam_{i}": list[list[Token]]
                - "predictions_log_probability_beam_{i}": list[float]
                - "predictions_token_log_probabilities_beam_{i}": list[list[float]]
            A spectrum without a finished beam gets an empty prediction with log-probability -inf.
        """
        # Beam search with precursor mass termination condition
        batch_size = spectra.shape[0]
        effective_batch_size = batch_size * beam_size
        device = spectra.device

        # Masses of all residues in vocabulary, 0 for special tokens
        self.residue_masses = self.residue_masses.to(spectra.device)

        completed_beams: list[list[dict[str, Any]]] = [[] for _ in range(batch_size)]

        with torch.no_grad():
            # 1. Compute spectrum encoding and masks
            #    Encoder is only run once.
            (spectrum_encoding, spectrum_mask), _ = self.model.init(spectra, precursors)

            # EXPAND FOR BEAM SIZE
            # The decoder cache holds each spectrum's encoding once for all its beams.
            cache = self.model.init_decoder_cache(spectrum_encoding, spectrum_mask, group_size=beam_size) if self.use_kv_cache else None
            # Without the cache, every beam carries its own copy of the encoding.
            spectrum_encoding_expanded: torch.Tensor | None = None
            spectrum_mask_expanded: torch.Tensor | None = None
            if cache is None:
                spectrum_encoding_expanded = spectrum_encoding.repeat_interleave(beam_size, dim=0)
                spectrum_mask_expanded = spectrum_mask.repeat_interleave(beam_size, dim=0)

            # The model scores only the spectra that still have a running beam, every beam of each.
            # A spectrum leaves this set once all its beams have ended or been dropped.
            scored_spectra = torch.arange(batch_size, device=device)
            scored_rows = torch.arange(effective_batch_size, device=device)
            group_offsets = torch.arange(beam_size, device=device)

            # 2. Initialise beams and other variables
            # The sequences decoded so far, grows on index 1 for every decoding pass.
            # sequence_length is variable!
            sequences = torch.zeros((effective_batch_size, 0), device=device, dtype=torch.long)

            # Log probabilities of the sequences decoded so far,
            # token probabilities are added at each step.
            log_probabilities = torch.zeros((effective_batch_size, 1), device=device, dtype=torch.float32)

            # Keeps track of which beams are completed, this allows the model to skip these
            complete_beams = torch.zeros((effective_batch_size), device=device, dtype=torch.bool)
            is_first_complete = torch.zeros((effective_batch_size), device=device, dtype=torch.bool)

            # Extract precursor mass from `precursors`
            precursors_expanded = precursors.repeat_interleave(beam_size, dim=0)
            precursors_scored = precursors_expanded

            tolerance_da, remaining_mass = self._precursor_mass_targets(precursors_expanded, precursor_tolerance_ppm)

            # The slot numbers 0 to beam_size - 1, for every spectrum. After each step, a slot copies its row
            # from the slot whose beam it extends. A slot that gets no candidate extends no beam, so it copies
            # from itself and its row stays as it was.
            own_slots = torch.arange(beam_size, device=device)[None, :].repeat_interleave(batch_size, dim=0)

            # The log probability of every token of each beam, in decoding order
            token_log_probabilities = torch.zeros((effective_batch_size, 0), device=device, dtype=torch.float32)

            # Start decoding
            for i in range(max_length):
                running_spectra = (~complete_beams.view(batch_size, beam_size).all(dim=1)).nonzero().squeeze(-1)
                # If all beams are complete, we can stop early.
                if running_spectra.numel() == 0:
                    break

                if running_spectra.numel() < scored_spectra.numel():
                    if cache is not None:
                        cache.select(torch.searchsorted(scored_spectra, running_spectra))
                    else:
                        spectrum_encoding_expanded = spectrum_encoding[running_spectra].repeat_interleave(beam_size, dim=0)
                        spectrum_mask_expanded = spectrum_mask[running_spectra].repeat_interleave(beam_size, dim=0)
                    scored_spectra = running_spectra
                    scored_rows = (running_spectra[:, None] * beam_size + group_offsets).view(-1)
                    precursors_scored = precursors_expanded[scored_rows]

                # Step 3: score the next tokens
                # NOTE: SOS token is appended automatically in `score_candidates`.
                # We do not have to add it.
                scored_sequences = sequences if scored_rows.numel() == effective_batch_size else sequences[scored_rows]
                if cache is not None:
                    scores = self.model.score_next(scored_sequences, cache)
                else:
                    assert spectrum_encoding_expanded is not None and spectrum_mask_expanded is not None
                    batch = (scored_sequences, precursors_scored, spectrum_encoding_expanded, spectrum_mask_expanded)
                    scores = self.model.score_candidates(*batch)
                if scored_rows.numel() == effective_batch_size:
                    next_token_probabilities = scores
                else:
                    # The rows of spectra that are done take no token, so their scores are never used.
                    next_token_probabilities = scores.new_zeros((effective_batch_size, scores.shape[1]))
                    next_token_probabilities[scored_rows] = scores

                # Step 4: Filter probabilities
                # If remaining mass is within tolerance, we force an EOS token.
                # All tokens that would set the remaining mass below the minimum
                # cutoff `-tolerance_da` including isotopes is set to -inf

                # Step 4.1: Check if remaining mass is within tolerance:
                # To keep it efficient we compute some of the indexed variables first:
                remaining_meets_precursor = self._meets_precursor(remaining_mass, tolerance_da, max_isotope)

                # Step 4.2: Forbid residues that leave the precursor out of reach, EOS, PAD, SOS,
                # suppressed residues and misplaced N-terminal modifications
                next_token_probabilities_filtered = self._filter_next_tokens(
                    next_token_probabilities, remaining_mass, tolerance_da, max_isotope
                )  # (effective_batch_size, vocab_size)
                next_token_probabilities_filtered[:, self.model.residue_set.PAD_INDEX] = -float("inf")

                # Beams with no residue left that fits the mass, with keep_invalid_mass_sequences they may end
                next_beam_no_predictions = next_token_probabilities_filtered.isinf().all(-1)

                if is_first_complete.any():
                    for beam_idx in is_first_complete.nonzero().squeeze(-1):
                        self._add_completed_beam(
                            completed_beams,
                            beam_idx,
                            beam_size,
                            sequences,
                            remaining_meets_precursor,
                            log_probabilities[beam_idx].item(),
                            token_log_probabilities,
                        )

                # A beam that meets the precursor must end: forbid everything but EOS
                next_token_probabilities_filtered[remaining_meets_precursor, :] = -float("inf")
                if self.keep_invalid_mass_sequences:
                    # Allow EOS on beams that dont fit precursor
                    allow_eos = (remaining_meets_precursor | next_beam_no_predictions) & ~complete_beams
                else:
                    allow_eos = (remaining_meets_precursor) & ~complete_beams
                next_eos_probs = next_token_probabilities[allow_eos, self.model.residue_set.EOS_INDEX]
                next_token_probabilities_filtered[allow_eos, self.model.residue_set.EOS_INDEX] = next_eos_probs
                # A beam that has ended or been dropped takes no further token, its slot goes to another candidate
                next_token_probabilities_filtered[complete_beams, :] = -float("inf")

                # Step 5: Select next token:
                log_probabilities_expanded = log_probabilities.repeat_interleave(self.vocab_size, dim=1)
                log_probabilities_expanded = log_probabilities_expanded + next_token_probabilities_filtered

                log_probabilities_beams = log_probabilities_expanded.view(-1, beam_size, self.vocab_size)
                if i == 0 and beam_size > 1:
                    # Nullify all beams except the first one
                    log_probabilities_beams[:, 1:] = -float("inf")

                log_probabilities_beams = log_probabilities_beams.view(-1, beam_size * self.vocab_size)

                topk_values, topk_indices = log_probabilities_beams.topk(beam_size, dim=-1)
                # A spectrum with fewer candidates than slots leaves the remaining slots empty.
                # Such a slot is dropped: it takes no further token, no beam extends it, and it is never reported.
                dropped = topk_values.isinf()

                beam_indices = topk_indices // self.vocab_size
                beam_indices[dropped] = own_slots[dropped]
                beam_indices_full = (beam_indices + torch.arange(batch_size, device=beam_indices.device)[:, None] * beam_size).view(-1)

                next_token = topk_indices % self.vocab_size
                next_token[dropped] = self.model.residue_set.PAD_INDEX
                next_token = next_token.view(-1, 1)  # (effective_batch_size, 1)
                dropped = dropped.view(-1)

                # Update beams by indices
                sequences = sequences[beam_indices_full]
                if cache is not None:
                    # Each scored spectrum's rows follow their parents, counted within the cache
                    scored_parents = beam_indices[scored_spectra] + torch.arange(scored_spectra.numel(), device=device)[:, None] * beam_size
                    cache.reorder(scored_parents.view(-1))
                log_probabilities = log_probabilities[beam_indices_full]
                next_token_probabilities = next_token_probabilities[beam_indices_full]
                remaining_mass = remaining_mass[beam_indices_full]
                complete_beams = complete_beams[beam_indices_full]
                token_log_probabilities = token_log_probabilities[beam_indices_full]

                sequences = torch.concat([sequences, next_token], dim=1)

                # Expand and update masses
                next_masses = self.residue_masses[next_token].squeeze()  # (effective_batch_size,)
                remaining_mass = remaining_mass - next_masses

                # Expand and update probabilities
                next_token_probabilities[:, self.model.residue_set.PAD_INDEX] = 0
                next_probabilities = torch.gather(next_token_probabilities, 1, next_token)
                log_probabilities = log_probabilities + next_probabilities
                token_log_probabilities = torch.cat([token_log_probabilities, next_probabilities.float()], dim=1)

                # Step 6: Terminate complete beams

                # Check if complete:
                # Early stopping if beam log probability below threshold
                beam_confidence_filter = log_probabilities[:, 0] < min_log_prob
                # Stop if beam is forced to output an EOS
                next_token_is_eos = next_token[:, 0] == self.model.residue_set.EOS_INDEX
                next_is_complete = (next_token_is_eos | beam_confidence_filter) & ~dropped

                complete_beams = complete_beams | next_is_complete | dropped
                is_first_complete = next_is_complete

                # Repeat from step 3.

        # `remaining_meets_precursor` was computed at the top of the last
        # iteration, before that iteration's residue was subtracted, so it is
        # one residue behind `remaining_mass`. Recompute it from the mass as it
        # now stands. For a beam
        # that completed this is a no-op, because a beam completes by emitting
        # EOS and a special token has no mass, for a beam that never completed
        # it is the difference between fitting the precursor and being filed
        # as missing it.
        remaining_meets_precursor = meets_precursor_mass(remaining_mass, tolerance_da, max_isotope)

        # Check if any beams are complete at the end of the loop
        if is_first_complete.any():
            for beam_idx in is_first_complete.nonzero().squeeze(-1):
                self._add_completed_beam(
                    completed_beams,
                    beam_idx,
                    beam_size,
                    sequences,
                    remaining_meets_precursor,
                    log_probabilities[beam_idx].item(),
                    token_log_probabilities,
                )

        # Beams still running at `max_length` are added as they stand
        if self.keep_invalid_mass_sequences:
            for batch_idx in (~complete_beams).nonzero().squeeze(-1):
                self._add_completed_beam(
                    completed_beams,
                    batch_idx,
                    beam_size,
                    sequences,
                    remaining_meets_precursor,
                    log_probabilities[batch_idx, 0].item(),
                    token_log_probabilities,
                )

        # Get top n beams per batch
        # Filtered on meets_precursor and log_probability
        top_completed_beams = self._get_top_n_beams(completed_beams, beam_size)

        # Prepare result dictionary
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
                    result[f"predictions_beam_{beam_idx}"].append(top_completed_beams[batch_idx][beam_idx]["predictions"])
                    result[f"predictions_log_probability_beam_{beam_idx}"].append(
                        top_completed_beams[batch_idx][beam_idx]["prediction_log_probability"]
                    )
                    result[f"predictions_token_log_probabilities_beam_{beam_idx}"].append(
                        top_completed_beams[batch_idx][beam_idx]["prediction_token_log_probabilities"]
                    )

            # Save best beam as main result
            result["predictions"].append(top_completed_beams[batch_idx][0]["predictions"])
            result["prediction_log_probability"].append(top_completed_beams[batch_idx][0]["prediction_log_probability"])
            result["prediction_token_log_probabilities"].append(top_completed_beams[batch_idx][0]["prediction_token_log_probabilities"])

        if return_encoder_output:
            result["encoder_output"] = self._reduce_encoder_output(spectrum_encoding, spectrum_mask, encoder_output_reduction)

        return result

    def _add_completed_beam(
        self,
        completed_beams: list[list[dict[str, Any]]],
        beam_index: int | torch.Tensor,
        beam_size: int,
        sequences: torch.Tensor,
        remaining_meets_precursor: torch.Tensor,
        log_probability: float,
        token_log_probabilities: torch.Tensor,
    ) -> None:
        """Add a finished beam to its spectrum's completed beams.

        Args:
            completed_beams: The completed beams of each spectrum, appended to in place.
            beam_index: The beam's row in the expanded batch.
            beam_size: The number of beams per spectrum.
            sequences: The token sequences of every beam, from the C-terminus.
            remaining_meets_precursor: Whether every beam matches its precursor.
            log_probability: The beam's log-probability.
            token_log_probabilities: The log probability of every token of every beam, in decoding order.
        """
        spectrum_index = int(beam_index) // beam_size
        sequence = self.model.decode(sequences[beam_index])
        completed_beams[spectrum_index].append(
            {
                "predictions": sequence,
                "meets_precursor": remaining_meets_precursor[beam_index].item(),
                "prediction_log_probability": log_probability,
                "prediction_token_log_probabilities": token_log_probabilities[beam_index, : len(sequence)].flip(0).tolist(),
            }
        )

    def _get_top_n_beams(self, completed_beams: list[list[dict[str, Any]]], beam_size: int) -> list[list[dict[str, Any]]]:
        """Get the top n beams from the completed beams.

        Args:
            completed_beams: The completed beams to get the top n beams from.
                Each beam is a dictionary with the following keys:
                - predictions: The predictions of the beam.
                - meets_precursor: Whether the beam meets the precursor mass.
                - prediction_log_probability: The log probability of the beam.
                - prediction_token_log_probabilities: The log probabilities of the tokens in the beam.
            beam_size: The number of beams to keep per batch.

        Returns:
            A list of lists, each containing the top n beams for a batch.
        """
        default_beam = {
            "predictions": [],
            # Padding happens after the sort below, so this is never a sort key
            # today. It is here so that it would be a valid one.
            "meets_precursor": False,
            "prediction_log_probability": -float("inf"),
            "prediction_token_log_probabilities": [],
        }

        top_beams_per_row = []
        for beams in completed_beams:
            # Sort first by error within tolerance, then by log_prob descending
            beams.sort(key=lambda x: (x["meets_precursor"], x["prediction_log_probability"]), reverse=True)

            # Keep top N beams
            top_beams = beams[:beam_size]

            # Pad with default beam if fewer than N
            while len(top_beams) < beam_size:
                top_beams.append(default_beam.copy())

            top_beams_per_row.append(top_beams)

        return top_beams_per_row

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import torch
from jaxtyping import Float

from instanovo.__init__ import console
from instanovo.constants import MASS_SCALE
from instanovo.inference.interfaces import Decodable
from instanovo.inference.mass_constrained import MassConstrainedDecoder
from instanovo.types import PrecursorFeatures, Spectrum
from instanovo.types.sequences import Token
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger


class GreedyDecoder(MassConstrainedDecoder):
    """A class for decoding from de novo sequence models using greedy search.

    This class conforms to the `Decoder` interface and decodes from
    models that conform to the `Decodable` interface.
    """

    def __init__(
        self,
        model: Decodable,
        suppressed_residues: Sequence[Token] | None = None,
        mass_scale: int = MASS_SCALE,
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

    def decode(
        self,
        spectra: Float[Spectrum, " batch"],
        precursors: Float[PrecursorFeatures, " batch"],
        max_length: int,
        precursor_tolerance_ppm: float = 50.0,
        max_isotope: int = 1,
        min_log_prob: float = -float("inf"),
        return_encoder_output: bool = False,
        encoder_output_reduction: Literal["mean", "max", "sum"] = "mean",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Decode predicted residue sequence for a batch of spectra using greedy search.

        Args:
            spectra:
                The spectra to be sequenced.

            precursors:
                The precursor mass, charge and mass-to-charge ratio.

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

            **kwargs:
                Ignored, accepted so that all decoders can be called alike.

        Returns:
            For each spectrum:
                - "predictions": list[list[Token]], the residues of each prediction
                - "prediction_log_probability": list[float]
                - "prediction_token_log_probabilities": list[list[float]]
                - "encoder_output": the reduced encoder output of each spectrum, with `return_encoder_output`
        """
        # Greedy search with precursor mass termination condition
        batch_size = spectra.shape[0]
        device = spectra.device

        # Masses of all residues in vocabulary, 0 for special tokens
        self.residue_masses = self.residue_masses.to(spectra.device)

        with torch.no_grad():
            # 1. Compute spectrum encoding and masks
            #    Encoder is only run once.
            (spectrum_encoding, spectrum_mask), _ = self.model.init(spectra, precursors)
            cache = self.model.init_decoder_cache(spectrum_encoding, spectrum_mask) if self.use_kv_cache else None

            # 2. Initialise beams and other variables
            # The sequences decoded so far, grows on index 1 for every decoding pass.
            # sequence_length is variable!
            sequences = torch.zeros((batch_size, 0), device=device, dtype=torch.long)

            # Log probabilities of the sequences decoded so far,
            # token probabilities are added at each step.
            log_probabilities = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)

            # Keeps track of which beams are completed, this allows the model to skip these
            complete_beams = torch.zeros((batch_size), device=device, dtype=torch.bool)

            tolerance_da, remaining_mass = self._precursor_mass_targets(precursors, precursor_tolerance_ppm)

            # The log probability of each spectrum's token, one (batch_size,) tensor per decoding step
            token_log_probabilities = []

            # The rows the cache holds: it drops a row once that row is complete
            cached_rows = torch.arange(batch_size, device=device)

            # Start decoding
            for _ in range(max_length):
                # If all beams are complete, we can stop early.
                if complete_beams.all():
                    break

                # We only run the model on incomplete beams, note: we have to expand to
                # the full batch size afterwards. sub_batch_size below is the number of incomplete beams.
                # Step 3: score the next tokens
                if cache is not None:
                    running_rows = (~complete_beams).nonzero().squeeze(-1)
                    if running_rows.numel() < cached_rows.numel():
                        cache.select(torch.searchsorted(cached_rows, running_rows))
                        cached_rows = running_rows
                    next_token_probabilities = self.model.score_next(sequences[cached_rows], cache)
                else:
                    minibatch = (x[~complete_beams] for x in (sequences, precursors, spectrum_encoding, spectrum_mask))
                    # NOTE: SOS token is appended automatically in `score_candidates`.
                    # We do not have to add it.
                    next_token_probabilities = self.model.score_candidates(*minibatch)

                # Step 4: Filter probabilities
                # If remaining mass is within tolerance, we force an EOS token.
                # All tokens that would set the remaining mass below the minimum
                # cutoff `-tolerance_da` including isotopes is set to -inf

                # Step 4.1: Check if remaining mass is within tolerance:
                # To keep it efficient we compute some of the indexed variables first:
                remaining_mass_incomplete = remaining_mass[~complete_beams]  # (sub_batch_size,)
                tolerance_da_incomplete = tolerance_da[~complete_beams]  # (sub_batch_size,)

                remaining_meets_precursor = self._meets_precursor(remaining_mass_incomplete, tolerance_da_incomplete, max_isotope)

                # Step 4.2: Forbid residues that leave the precursor out of reach, EOS, SOS, suppressed
                # residues and misplaced N-terminal modifications
                next_token_probabilities_filtered = self._filter_next_tokens(
                    next_token_probabilities, remaining_mass_incomplete, tolerance_da_incomplete, max_isotope
                )  # (sub_batch_size, vocab_size)

                # Step 5: Select next token:
                next_token = next_token_probabilities_filtered.argmax(-1).unsqueeze(1)  # (sub_batch_size, 1)
                # A sequence with no residue left that fits the mass ends here, with what it has so far.
                # argmax over a row of -inf would otherwise pick index 0, PAD, and add PAD's score.
                no_token_left = next_token_probabilities_filtered.isinf().all(-1)
                next_token[no_token_left] = self.model.residue_set.EOS_INDEX
                next_token[remaining_meets_precursor] = self.model.residue_set.EOS_INDEX

                # Update sequences
                next_token_full = torch.full(
                    (batch_size, 1),
                    fill_value=self.model.residue_set.PAD_INDEX,
                    device=spectra.device,
                    dtype=sequences.dtype,
                )
                next_token_full[~complete_beams] = next_token
                sequences = torch.concat([sequences, next_token_full], dim=1)

                # Expand and update masses
                next_masses = self.residue_masses[next_token].squeeze()  # (sub_batch_size,)
                next_masses_full = torch.zeros((batch_size), device=spectra.device, dtype=remaining_mass.dtype)
                next_masses_full[~complete_beams] = next_masses
                remaining_mass = remaining_mass - next_masses_full

                # Expand and update probabilities
                next_probabilities = torch.gather(next_token_probabilities, 1, next_token)
                next_probabilities_full = torch.zeros(
                    (batch_size, 1),
                    device=spectra.device,
                    dtype=log_probabilities.dtype,
                )
                next_probabilities_full[~complete_beams] = next_probabilities
                log_probabilities = log_probabilities + next_probabilities_full
                token_log_probabilities.append(next_probabilities_full[:, 0])

                # Step 6: Terminate complete beams

                # Check if complete:
                # Early stopping if beam log probability below threshold
                beam_confidence_filter = log_probabilities[~complete_beams, 0] < min_log_prob
                # Stop if beam is forced to output an EOS
                next_token_is_eos = next_token[:, 0] == self.model.residue_set.EOS_INDEX
                next_is_complete = next_token_is_eos | beam_confidence_filter

                # Expand and update complete beams
                next_is_complete_full = torch.zeros((batch_size,), device=spectra.device, dtype=complete_beams.dtype)
                next_is_complete_full[~complete_beams] = next_is_complete
                complete_beams = complete_beams | next_is_complete_full

                # Repeat from step 3.

        all_log_probabilities = torch.stack(token_log_probabilities, dim=1)

        result: dict[str, Any] = {
            "predictions": [],
            "prediction_log_probability": [],
            "prediction_token_log_probabilities": [],
        }

        for i in range(batch_size):
            sequence = self.model.decode(sequences[i])
            result["predictions"].append(sequence)
            result["prediction_log_probability"].append(log_probabilities[i, 0].item())
            result["prediction_token_log_probabilities"].append([x.cpu().item() for x in all_log_probabilities[i, : len(sequence)]][::-1])

        if return_encoder_output:
            result["encoder_output"] = self._reduce_encoder_output(spectrum_encoding, spectrum_mask, encoder_output_reduction)

        return result

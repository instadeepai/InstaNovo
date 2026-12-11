from __future__ import annotations

import logging
from abc import ABCMeta, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, assert_never

import torch
from jaxtyping import Bool, Float, Integer

from instanovo.constants import CARBON_MASS_DELTA
from instanovo.types import (
    DiscretizedMass,
    EncodedSpectrum,
    EncodedSpectrumMask,
    Peptide,
    PrecursorFeatures,
    ResidueLogProbabilities,
    Spectrum,
)
from instanovo.types.sequences import Token
from instanovo.utils.residues import ResidueSet

logger = logging.getLogger("instanovo")


def meets_precursor_mass(
    remaining_mass: torch.Tensor,
    tolerance_da: torch.Tensor,
    max_isotope: int,
) -> torch.Tensor:
    """Whether each sequence's unconsumed mass is zero within tolerance.

    Decoding starts a beam's budget at the precursor mass less a water and
    subtracts each residue it emits, so a sequence that fits the precursor has
    nothing left over. Any isotope from 0 to `max_isotope` inclusive counts.

    Args:
        remaining_mass: The unconsumed mass of each sequence.
        tolerance_da: The tolerance of each sequence, in Daltons.
        max_isotope: The largest number of additional neutrons allowed for.

    Returns:
        One boolean per sequence.
    """
    meets = torch.zeros_like(remaining_mass, dtype=torch.bool)
    for isotope_count in range(max_isotope + 1):
        isotope = CARBON_MASS_DELTA * isotope_count
        meets |= (remaining_mass - isotope).abs() < tolerance_da
    return meets


@dataclass
class ScoredSequence:
    """This class holds a residue sequence and its log probability."""

    sequence: list[Token]
    mass_error: float
    sequence_log_probability: float
    token_log_probabilities: list[float]


class Decodable(metaclass=ABCMeta):
    """An interface for models that can be decoded.

    Algorithms should conform to the search interface.
    """

    @property
    @abstractmethod
    def residue_set(self) -> ResidueSet:
        """Every model must have a `residue_set` attribute."""
        pass

    @abstractmethod
    def init(
        self,
        spectra: Float[Spectrum, " batch"],
        precursors: Float[PrecursorFeatures, " batch"],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Initialize the search state.

        Args:
            spectra:
                The spectra to be sequenced.

            precursors:
                The precursor mass, charge and mass-to-charge ratio.

            *args:
                Model-specific arguments, such as a spectrum padding mask.

            **kwargs:
                Model-specific keyword arguments.

        Returns:
            The search state the model's `score_candidates` takes, and the
            log-probabilities of the first residue.
        """
        pass

    @abstractmethod
    def score_candidates(
        self,
        sequences: Integer[Peptide, "..."],
        precursor_mass_charge: Float[PrecursorFeatures, "..."],
        *args: Any,
        **kwargs: Any,
    ) -> Float[ResidueLogProbabilities, "..."]:
        """Generate and score the next set of candidates.

        Args:
            sequences:
                Partial residue sequences in generated
                the course of decoding.

            precursor_mass_charge:
                The precursor mass, charge and mass-to-charge ratio.

            *args:
                The search state from `init`.

            **kwargs:
                Model-specific keyword arguments.

        Returns:
            The log-probabilities of the next residue for each sequence.
        """
        pass

    def init_decoder_cache(
        self,
        spectra_encoding: Float[EncodedSpectrum, " batch"],
        spectra_mask: Bool[EncodedSpectrumMask, " batch"],
        group_size: int = 1,
    ) -> Any | None:
        """Start an incremental-decoding cache for encoded spectra, or return None if the model has none.

        Args:
            spectra_encoding: The spectrum encodings from `init`, one per spectrum.
            spectra_mask: Their padding mask, True for padded positions.
            group_size: Number of sequence rows that decode each spectrum, e.g. the beam size.

        Returns:
            The model's decoding cache, or None if it has none.
        """
        return None

    def score_next(
        self,
        sequences: Integer[Peptide, "..."],
        cache: Any,
    ) -> Float[ResidueLogProbabilities, "..."]:
        """Score the next token of every sequence, using and extending a cache from `init_decoder_cache`.

        Returns the same log probabilities as `score_candidates` for the same sequences.
        """
        raise NotImplementedError(f"{type(self).__name__} has no incremental decoding cache.")

    @abstractmethod
    def get_residue_masses(self, mass_scale: int) -> Integer[DiscretizedMass, " residue"]:
        """Get residue masses for the model's residue vocabulary.

        Args:
            mass_scale:
                The scale in Daltons at which masses are
                calculated and rounded off. For example,
                a scale of 10000 would represent masses
                at a scale of 1e4 Da.

        Returns:
            The mass of each residue in the vocabulary, multiplied by `mass_scale` and rounded.
        """
        pass

    @abstractmethod
    def decode(self, sequence: Integer[Peptide, "..."]) -> list[Token]:
        """Map sequences of indices to residues using the model's residue vocabulary.

        Args:
            sequence:
                The sequence of residue indices to be mapped
                to the corresponding residue strings.

        Returns:
            The residues.
        """
        pass

    @abstractmethod
    def get_eos_index(self) -> int:
        """Get the end of sequence token's index in the model's residue vocabulary."""
        pass

    @abstractmethod
    def get_empty_index(self) -> int:
        """Get the empty token's index in the model's residue vocabulary."""
        pass


class Decoder(metaclass=ABCMeta):
    """A class that implements some search algorithm for decoding.

    Model should conform to the `Decodable` interface.

    Args:
        model:
            The model to predict residue sequences
            from using the implemented search
            algorithm.
    """

    def __init__(self, model: Decodable):
        self.model = model

    def _resolve_suppression_indices(
        self,
        suppressed_residues: Sequence[Token] | None,
        residue_set: ResidueSet | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve residue names to vocabulary indices for logit masking.

        Names are resolved against `residue_set` rather than shared between decoders, because a
        combined transformer-plus-diffusion run has one residue set per model and the same residue
        can sit at a different index in each.

        Args:
            suppressed_residues: Residue names to forbid. Names not present in
                the vocabulary are reported in a single warning and otherwise ignored, since a
                suppression list is written against one checkpoint's vocabulary and is routinely
                applied to others.
            residue_set: The vocabulary to resolve against. Defaults to the
                model's own.

        Returns:
            Indices of the suppressed residues, and indices of the N-terminal modification
            residues (those whose name does not start with an amino acid). Both are
            `dtype=torch.long` and may be empty.
        """
        if residue_set is None:
            residue_set = self.model.residue_set

        # Make a copy because the loop below removes each entry it finds in the vocabulary, leaving
        # only the unmatched names to report. Removing them from the caller's list instead would
        # leave a list read from the config holding only the unmatched entries, so a second
        # decoder created from that list would miss the residues it should suppress.
        unmatched = list(suppressed_residues or [])

        suppressed_idx: list[int] = []
        terminal_idx: list[int] = []
        for index, residue in enumerate(residue_set.vocab):
            if residue in residue_set.special_tokens:
                continue
            if ResidueSet.is_standalone_modification(residue):
                terminal_idx.append(index)
            if residue in unmatched:
                suppressed_idx.append(index)
                unmatched.remove(residue)

        if unmatched:
            logger.warning(f"Some suppressed residues not found in vocabulary: {unmatched}")

        return (
            torch.tensor(suppressed_idx, dtype=torch.long),
            torch.tensor(terminal_idx, dtype=torch.long),
        )

    @abstractmethod
    def decode(
        self,
        spectra: Float[Spectrum, "..."],
        precursors: Float[PrecursorFeatures, "..."],
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate the predicted residue sequence using the decoder's search algorithm.

        Args:
            spectra:
                The spectra to be sequenced.

            precursors:
                The precursor mass, charge and mass-to-charge ratio.

            *args:
                Decoder-specific arguments.

            **kwargs:
                Decoder-specific keyword arguments.

        Returns:
            For each spectrum, at least:
                - "predictions": list[list[Token]], the residues of each prediction
                - "prediction_log_probability": list[float]
            Decoders add further keys, such as token log-probabilities, the encoder
            output or the other beams.
        """
        pass

    @staticmethod
    def _reduce_encoder_output(
        spectrum_encoding: Float[EncodedSpectrum, " batch"],
        spectrum_mask: Bool[EncodedSpectrumMask, " batch"],
        encoder_output_reduction: Literal["mean", "max", "sum"],
    ) -> list[Any]:
        """Reduce the encoder output over the peaks of each spectrum, ignoring padding.

        Args:
            spectrum_encoding: The encoder output.
            spectrum_mask: True for padding peaks.
            encoder_output_reduction: "mean", "max" or "sum".

        Returns:
            One reduced vector per spectrum, as numpy arrays.

        """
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
        else:
            assert_never(encoder_output_reduction)
        return list(encoder_output.numpy())

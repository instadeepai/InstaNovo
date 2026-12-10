"""The batches that `DataProcessor.collate_fn` builds and the dataloaders yield.

A batch holds the padded spectra, the precursors and, for annotated data, the peptides. A processor's
metadata columns come with it, one list entry per spectrum. The ones the trainers and predictors read are
declared here. Any others a processor is given are in the batch too, read them with `batch.get(name)`.
"""

from __future__ import annotations

from typing import NotRequired, TypedDict

import torch
from jaxtyping import Bool, Float, Integer

from instanovo.types.tensors import Peptide, PeptideMask, PrecursorFeatures, Spectrum, SpectrumMask


class Batch(TypedDict):
    """A batch of spectra, their precursors and encoded peptides, and the metadata columns the trainers and predictors read."""

    spectra: Float[Spectrum, " batch"]
    # Precursor mass, charge and m/z of each spectrum.
    precursors: Float[PrecursorFeatures, " batch"]
    # True at the padding peaks.
    spectra_mask: Bool[SpectrumMask, " batch"]

    # One entry per spectrum. A spectrum without a group has None.
    prediction_id: NotRequired[list[torch.Tensor]]
    group: NotRequired[list[str | None]]
    validation_group: NotRequired[list[str]]
    # The predictions InstaNovo+ refines, encoded and padded, and their log probabilities.
    input_predictions: NotRequired[Integer[Peptide, " batch"]]
    input_log_probabilities: NotRequired[torch.Tensor | list[torch.Tensor]]

    # Annotated data only. Each peptide is encoded as residue indices and padded.
    peptides: NotRequired[Integer[Peptide, " batch"]]
    # True at the padding positions.
    peptides_mask: NotRequired[Bool[PeptideMask, " batch"]]

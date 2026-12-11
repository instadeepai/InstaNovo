"""Type definitions for InstaNovo.

This package contains type definitions used throughout the codebase:

- `tensors`: Jaxtyping type aliases for PyTorch/NumPy tensor shapes
- `polars`: Polars extension types for mass spectrometry data columns
- `sequences`: aliases for collections of peptides and their confidences (import from the module)
- `batch`: the typed dicts the data processors collate batches into (import from the module)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

# Re-export polars extension types for convenience
from instanovo.types.polars import (
    MS_TYPES,
    REQUIRED_COLUMNS,
    IntensityArray,
    MzArray,
    PrecursorCharge,
    PrecursorMass,
    PrecursorMz,
    RetentionTime,
)

_TENSOR_TYPES = frozenset(
    {
        "DiffusionSchedule",
        "DiscretizedMass",
        "EncodedSpectrum",
        "EncodedSpectrumMask",
        "KnapsackChart",
        "Mass",
        "MassArray",
        "PeakIntensity",
        "PeakMz",
        "Peptide",
        "PeptideEmbedding",
        "PeptideMask",
        "PrecursorFeatures",
        "ResidueLogits",
        "ResidueLogProbabilities",
        "Spectrum",
        "SpectrumEmbedding",
        "SpectrumMask",
        "TimeEmbedding",
        "TimeStep",
    }
)

if TYPE_CHECKING:
    from instanovo.types.tensors import (
        DiffusionSchedule,
        DiscretizedMass,
        EncodedSpectrum,
        EncodedSpectrumMask,
        KnapsackChart,
        Mass,
        MassArray,
        PeakIntensity,
        PeakMz,
        Peptide,
        PeptideEmbedding,
        PeptideMask,
        PrecursorFeatures,
        ResidueLogits,
        ResidueLogProbabilities,
        Spectrum,
        SpectrumEmbedding,
        SpectrumMask,
        TimeEmbedding,
        TimeStep,
    )


def __getattr__(name: str) -> Any:
    """Load the tensor type aliases on first use: they import torch, which ``import instanovo`` should not."""
    if name in _TENSOR_TYPES:
        from instanovo.types import tensors

        return getattr(tensors, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Tensor types
    "DiffusionSchedule",
    "DiscretizedMass",
    "EncodedSpectrum",
    "EncodedSpectrumMask",
    "KnapsackChart",
    "Mass",
    "MassArray",
    "PeakIntensity",
    "PeakMz",
    "Peptide",
    "PeptideEmbedding",
    "PeptideMask",
    "PrecursorFeatures",
    "ResidueLogits",
    "ResidueLogProbabilities",
    "Spectrum",
    "SpectrumEmbedding",
    "SpectrumMask",
    "TimeEmbedding",
    "TimeStep",
    # Polars extension types
    "IntensityArray",
    "MS_TYPES",
    "MzArray",
    "PrecursorCharge",
    "PrecursorMass",
    "PrecursorMz",
    "REQUIRED_COLUMNS",
    "RetentionTime",
]

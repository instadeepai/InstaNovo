"""Jaxtyping type aliases for tensor shapes.

This module defines type aliases using jaxtyping that provide shape annotations for PyTorch and NumPy tensors
used in model code. The test suite checks them at runtime (see tests/conftest.py).

The aliases describe one sample. A batch dimension is added where they are used, e.g.
`Float[Spectrum, " batch"]` is a batch of spectra, shaped (batch, peak, 2).

Dimension names are shared across all aliases, so within one call each name stands for one size:
- `peak`: peaks of a spectrum,
- `position`: positions of an encoded spectrum, which are more than its peaks, e.g. a latent and a
  precursor position,
- `token`: residues of a peptide,
- `embedding`: the model width,
- `residue`: entries of the residue vocabulary,
- `time`: diffusion steps.

A single-dimension shape is written with a leading space, `" peak"`, so linters do not read it as a name.

See: https://github.com/google/jaxtyping
"""

from __future__ import annotations

import numpy as np
import torch
from jaxtyping import Bool, Float, Integer

ResidueLogits = Float[torch.Tensor, " residue"]
ResidueLogProbabilities = Float[torch.Tensor, " residue"]
PrecursorFeatures = Float[torch.Tensor, "3"]

Peptide = Integer[torch.Tensor, " token"]
PeptideMask = Bool[torch.Tensor, " token"]
PeptideEmbedding = Float[torch.Tensor, "token embedding"]

Spectrum = Float[torch.Tensor, "peak 2"]
SpectrumMask = Bool[torch.Tensor, " peak"]
PeakMz = Float[torch.Tensor, " peak"]
PeakIntensity = Float[torch.Tensor, " peak"]
# One embedding per peak, from the peak embedder.
SpectrumEmbedding = Float[torch.Tensor, "peak embedding"]
# The encoder's output and its padding mask.
EncodedSpectrum = Float[torch.Tensor, "position embedding"]
EncodedSpectrumMask = Bool[torch.Tensor, " position"]

KnapsackChart = Bool[np.ndarray, "mass residue"]

# A mass in Daltons. DiscretizedMass is a mass scaled by the knapsack's mass scale and rounded.
Mass = Float[torch.Tensor, ""]
DiscretizedMass = Integer[torch.Tensor, ""]
MassArray = Integer[np.ndarray, " mass_item"]

TimeStep = Integer[torch.Tensor, ""]
TimeEmbedding = Float[torch.Tensor, " embedding"]
DiffusionSchedule = Float[torch.Tensor, " time"]

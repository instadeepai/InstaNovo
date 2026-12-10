"""How much of a peptide its spectrum determines, and recall up to what the spectrum can tell apart.

A spectrum fixes a peptide's sequence only where it holds fragment ions. Between two cleavage sites
with no b or y ion, any reordering of the residues, or any recomposition of the same mass (GG for N,
a swapped pair), explains the observed fragments equally well. So part of what peptide recall counts
as a model error is a choice the spectrum does not make: a label and a prediction that differ only
inside such stretches are indistinguishable from the fragments.

This module reports, for spectra with a label:

- `cleavage_coverage`: the mean share of a label's cleavage sites with a b or y fragment observed,
- `fully_determined_rate`: the share of spectra whose every cleavage site has one. Only these
  pin the whole sequence down from fragments alone, a model can still get the others right from
  what it has learned, so this is not a hard ceiling on peptide recall,
- `pep_recall_up_to_ambiguity`: the share of spectra whose prediction no observed fragment tells
  apart from the label: it agrees with the label's prefix mass at every supported cleavage site, and
  with its total mass. This is peptide recall with the spectrum's own ambiguity forgiven, and its
  gap to `pep_recall` is the part of the error the spectrum could not have settled.

Fragments are b and y ions, singly charged, and doubly charged when the precursor is 3+ or more,
matched within `tolerance_ppm` (20 ppm by default). Neutral losses, a ions and internal fragments
are not counted, so coverage is a lower bound. Everything is measured against the label, which is a
database-search identification and can itself be wrong.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from instanovo.constants import H2O_MASS, PROTON_MASS_AMU
from instanovo.utils.residues import ResidueSet

DEFAULT_TOLERANCE_PPM = 20.0
# Two prefix masses closer than this are the same cleavage, it separates K from Q (36 mDa).
PREFIX_TOLERANCE_DA = 0.02


def residue_masses(tokens: Sequence[str], residue_set: ResidueSet) -> list[float]:
    """The mass of each residue, with N-terminal modification tokens folded into the first residue.

    Args:
        tokens: A peptide's tokens, N-terminus first.
        residue_set: Gives each token's mass.

    Returns:
        One mass per residue, empty without a residue.
    """
    masses: list[float] = []
    pending = 0.0  # N-terminal modification mass not yet added to a residue
    for token in tokens:
        mass = residue_set.get_mass(token)
        if token and not token[0].isalpha():  # an N-terminal modification on its own
            pending += mass
            continue
        masses.append(mass + pending)
        pending = 0.0
    return masses


def supported_cleavages(masses: Sequence[float], mz: np.ndarray, precursor_charge: int, tolerance_ppm: float = DEFAULT_TOLERANCE_PPM) -> np.ndarray:
    """Which cleavage sites of a peptide have a b or y fragment in the spectrum.

    Args:
        masses: The peptide's residue masses (see `residue_masses`).
        mz: The spectrum's peak m/z values.
        precursor_charge: The precursor's charge, fragments up to 2+ are looked for when it is 3+.
        tolerance_ppm: How far a peak may be from a fragment's m/z.

    Returns:
        One flag per site between consecutive residues (length - 1 of them).
    """
    n = len(masses)
    if n < 2:
        return np.zeros(0, dtype=bool)
    peaks = np.sort(np.asarray(mz, dtype=float))
    prefix = np.cumsum(masses)[:-1]  # b ion neutral masses, sites 1..n-1
    suffix = (np.sum(masses) - prefix) + H2O_MASS  # the y ion on the other side of each site
    charges = range(1, max(1, min(int(precursor_charge) - 1, 2)) + 1)
    supported: np.ndarray = np.zeros(n - 1, dtype=bool)
    if len(peaks) == 0:
        return supported
    for neutral in (prefix, suffix):
        for z in charges:
            target = (neutral + z * PROTON_MASS_AMU) / z
            index = np.clip(np.searchsorted(peaks, target), 1, len(peaks) - 1)
            nearest = np.minimum(np.abs(peaks[index] - target), np.abs(peaks[index - 1] - target))
            supported |= nearest <= target * tolerance_ppm * 1e-6
    return supported


def indistinguishable(target_masses: Sequence[float], predicted_masses: Sequence[float], supported: np.ndarray) -> bool:
    """Whether no observed fragment tells a prediction apart from its label.

    The prediction must have the label's total mass, and a cleavage at the label's prefix mass at
    every site the spectrum supports. Inside unsupported stretches it may differ in any way that
    keeps the mass: order, or a different composition of the same mass.

    Args:
        target_masses: The label's residue masses.
        predicted_masses: The prediction's residue masses.
        supported: The label's supported cleavage sites (see `supported_cleavages`).

    Returns:
        True when the prediction explains the observed fragments as well as the label does.
    """
    if not predicted_masses or not target_masses:
        return False
    if abs(sum(predicted_masses) - sum(target_masses)) > PREFIX_TOLERANCE_DA:
        return False
    predicted_prefixes = np.cumsum(predicted_masses)[:-1]
    required = np.cumsum(target_masses)[:-1][supported]
    if len(required) == 0:
        return True
    if len(predicted_prefixes) == 0:
        return False
    return bool(np.all(np.min(np.abs(required[:, None] - predicted_prefixes[None, :]), axis=1) <= PREFIX_TOLERANCE_DA))


def ambiguity_metrics(
    targets: Sequence[Sequence[str]],
    predictions: Sequence[Sequence[str]],
    spectra_mz: Sequence[np.ndarray],
    precursor_charges: Sequence[int],
    residue_set: ResidueSet,
    tolerance_ppm: float = DEFAULT_TOLERANCE_PPM,
) -> dict[str, float]:
    """Cleavage coverage, fully determined spectra, and peptide recall up to the spectrum's ambiguity.

    Args:
        targets: The labels, as token lists, an empty one has no label and is skipped.
        predictions: The predictions, as token lists, empty for no prediction.
        spectra_mz: Each spectrum's peak m/z values.
        precursor_charges: Each spectrum's precursor charge.
        residue_set: Gives each token's mass.
        tolerance_ppm: How far a peak may be from a fragment's m/z.

    Returns:
        `cleavage_coverage`, `fully_determined_rate` and `pep_recall_up_to_ambiguity`, over the
        labelled spectra, empty when there are none.
    """
    coverage, determined, recalled = [], [], []
    for target, prediction, mz, charge in zip(targets, predictions, spectra_mz, precursor_charges, strict=True):
        target_masses = residue_masses(target, residue_set)
        if len(target_masses) < 2:
            continue
        supported = supported_cleavages(target_masses, mz, charge, tolerance_ppm)
        coverage.append(float(supported.mean()))
        determined.append(bool(supported.all()))
        recalled.append(indistinguishable(target_masses, residue_masses(prediction, residue_set), supported))
    if not coverage:
        return {}
    return {
        "cleavage_coverage": float(np.mean(coverage)),
        "fully_determined_rate": float(np.mean(determined)),
        "pep_recall_up_to_ambiguity": float(np.mean(recalled)),
    }

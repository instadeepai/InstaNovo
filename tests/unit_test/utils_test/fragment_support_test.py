from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import polars as pl
import pytest

from instanovo.common.predictor import AccelerateDeNovoPredictor
from instanovo.constants import H2O_MASS, PROTON_MASS_AMU
from instanovo.utils.fragment_support import ambiguity_metrics, indistinguishable, residue_masses, supported_cleavages
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet
from tests.residue_masses import residue_masses as config_masses

RESIDUES = ResidueSet(residue_masses=config_masses("G", "A", "P", "T", "I", "L", "N", "D", "Q", "K", "E", "[UNIMOD:1]"))


def _spectrum(peptide: str, missing_sites: frozenset[int] | set[int] = frozenset()) -> np.ndarray:
    """Singly charged b and y ions of a peptide, leaving out both ions of the given (1-based) sites."""
    masses = residue_masses(list(peptide), RESIDUES)
    peaks = []
    for site in range(1, len(masses)):
        if site in missing_sites:
            continue
        b = sum(masses[:site])
        peaks += [b + PROTON_MASS_AMU, sum(masses) - b + H2O_MASS + PROTON_MASS_AMU]
    spectrum: np.ndarray = np.array(sorted(peaks))
    return spectrum


def test_every_site_with_a_fragment_is_supported() -> None:
    """A spectrum with all b and y ions supports every site, one without site 1's ions does not support site 1."""
    masses = residue_masses(list("PEPTIDEK"), RESIDUES)
    assert supported_cleavages(masses, _spectrum("PEPTIDEK"), 2).all()
    assert supported_cleavages(masses, _spectrum("PEPTIDEK", {1}), 2).tolist() == [False] + [True] * 6


def test_the_tolerance_is_relative() -> None:
    """A fragment 30 ppm off is supported at 50 ppm, not at 20 ppm."""
    masses = residue_masses(list("PEK"), RESIDUES)
    shifted = _spectrum("PEK") * (1 + 30e-6)
    assert supported_cleavages(masses, shifted, 2, tolerance_ppm=50).all()
    assert not supported_cleavages(masses, shifted, 2, tolerance_ppm=20).any()


def test_n_terminal_modification_is_part_of_the_first_residue() -> None:
    """An N-terminal modification token adds its mass to the first residue, not a cleavage site."""
    assert residue_masses(["[UNIMOD:1]", "P", "E"], RESIDUES) == pytest.approx([97.052764 + 42.010565, 129.042593])


@pytest.mark.parametrize(
    ("prediction", "missing_sites", "expected"),
    [
        ("PEPTIDEK", set(), True),
        ("EPPTIDEK", {1}, True),  # P and E swapped where no fragment separates them
        ("EPPTIDEK", set(), False),  # the b1/y7 pair says P comes first
        ("PEPTIDEK", {1, 2}, True),
        ("PEPTIDEQ", {7}, False),  # K and Q differ by 36 mDa in total mass
        ("PEPTLDEK", set(), True),  # I and L weigh the same
    ],
)
def test_indistinguishable(prediction: str, missing_sites: set[int], expected: bool) -> None:
    """A prediction is forgiven only where the spectrum has no fragment to tell it from the label."""
    target = residue_masses(list("PEPTIDEK"), RESIDUES)
    supported = supported_cleavages(target, _spectrum("PEPTIDEK", missing_sites), 2)
    assert indistinguishable(target, residue_masses(list(prediction), RESIDUES), supported) is expected


def test_gg_for_n_is_forgiven_only_without_the_fragment_between_them() -> None:
    """GG and N weigh the same, only a fragment between the two Gs tells them apart."""
    target = residue_masses(list("PEGGK"), RESIDUES)
    prediction = residue_masses(list("PENK"), RESIDUES)
    assert not indistinguishable(target, prediction, supported_cleavages(target, _spectrum("PEGGK"), 2))
    assert indistinguishable(target, prediction, supported_cleavages(target, _spectrum("PEGGK", {3}), 2))


def test_ambiguity_metrics() -> None:
    """Coverage and determination are about the spectra, the recall is about the predictions."""
    targets = [list("PEPTIDEK"), list("PEPTIDEK")]
    predictions = [list("EPPTIDEK"), []]
    spectra = [_spectrum("PEPTIDEK", {1}), _spectrum("PEPTIDEK")]

    result = ambiguity_metrics(targets, predictions, spectra, [2, 2], RESIDUES)

    assert result["cleavage_coverage"] == pytest.approx((6 / 7 + 1) / 2)
    assert result["fully_determined_rate"] == 0.5
    assert result["pep_recall_up_to_ambiguity"] == 0.5  # the swap is forgiven, no prediction is not


def test_prediction_runs_report_it_overall_and_per_group() -> None:
    """The predictor reads the peaks row for row from its test dataset and logs under predict/fragment.<metric>."""
    rows = [{"mz_array": _spectrum("PEPTIDEK", {1}), "precursor_charge": 2}, {"mz_array": _spectrum("PEPTIDEK"), "precursor_charge": 2}]
    dataset = MagicMock()
    dataset.column_names = ["mz_array", "precursor_charge", "sequence"]
    dataset.__len__.return_value = 2
    dataset.select_columns.return_value = rows
    predictor: Any = SimpleNamespace(
        config={"fragment_tolerance_ppm": 20},
        test_dataset=dataset,
        metrics=Metrics(RESIDUES),
        residue_set=RESIDUES,
        using_groups=True,
        tracker=MagicMock(),
    )
    fragment_ambiguity = AccelerateDeNovoPredictor._fragment_ambiguity
    pred_df = pl.DataFrame({"group": ["g1", "g2"]})
    results = fragment_ambiguity(predictor, pred_df, ["PEPTIDEK", "PEPTIDEK"], ["EPPTIDEK", "PEPTIDEK"])

    assert results["fragment_pep_recall_up_to_ambiguity"] == 1.0
    assert results["g1_fragment_fully_determined_rate"] == 0.0 and results["g2_fragment_fully_determined_rate"] == 1.0
    tags = {call.args[0] for call in predictor.tracker.log_scalar.call_args_list}
    assert "predict/fragment.cleavage_coverage" in tags and "predict_g1/fragment.cleavage_coverage" in tags

    predictor.config = {"fragment_tolerance_ppm": None}
    assert fragment_ambiguity(predictor, pred_df, ["PEPTIDEK"] * 2, ["PEPTIDEK"] * 2) == {}

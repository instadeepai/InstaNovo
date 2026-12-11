from __future__ import annotations

from unittest.mock import MagicMock

import polars as pl
import pytest

from instanovo.common.tracking import MLFlowTracker
from instanovo.utils.evaluation_tables import (
    calibration,
    evaluation_scalars,
    evaluation_tables,
    expected_calibration_error,
    length_bin_labels,
    plot_calibration,
    recall_by_charge,
    recall_by_length,
    refinement_flips,
    spectrum_outcomes,
)
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet
from tests.residue_masses import residue_masses

_RESIDUES = residue_masses("P", "E", "T", "I", "D", "K", "G")


@pytest.fixture
def metrics() -> Metrics:
    """Metrics over a small residue set."""
    return Metrics(ResidueSet(residue_masses=_RESIDUES))


# Five spectra: two correct, one with a single wrong residue, one wrong, and one without a prediction.
TARGETS = ["PEPTIDEK", "PEPTIDE", "PEPTIDEKPEPTIDEK", "PETK", "GGK"]
PREDICTIONS = ["PEPTIDEK", "PEPTIDE", "GEPTIDEKPEPTIDEK", "GGG", ""]
CONFIDENCE = [0.95, 0.85, 0.8, 0.15, 0.0]
GROUPS = ["a", "a", "b", "b", "b"]
CHARGES = [2, 2, 3, 2, 1]


def test_length_bin_labels() -> None:
    """Bins are inclusive at the top, with one open bin for the longest peptides."""
    assert length_bin_labels() == ["1-8", "9-10", "11-12", "13-15", "16-20", "21-25", "26-30", "31+"]
    assert length_bin_labels((7, 8)) == ["1-7", "8", "9+"]


def test_spectrum_outcomes(extended_residue_set: ResidueSet) -> None:
    """Lengths count residues only, not N-terminal modifications."""
    outcomes = spectrum_outcomes(Metrics(extended_residue_set), [*TARGETS, "[UNIMOD:1]PEPK"], [*PREDICTIONS, "[UNIMOD:1]PEPK"])

    assert outcomes["length"].to_list() == [8, 7, 16, 4, 3, 4]
    assert outcomes["target_tokens"].to_list() == [8, 7, 16, 4, 3, 5]
    assert outcomes["matched"].to_list() == [8, 7, 15, 0, 0, 5]
    assert outcomes["has_prediction"].to_list() == [True, True, True, True, False, True]
    assert outcomes["correct"].to_list() == [True, True, False, False, False, True]


def test_recall_by_length(metrics: Metrics) -> None:
    """Recall per length bin, overall and per group, shortest bin first."""
    table = recall_by_length(spectrum_outcomes(metrics, TARGETS, PREDICTIONS), GROUPS)

    assert table.columns == ["group", "length_bin", "n", "pep_recall", "aa_recall"]
    assert table.select("group", "length_bin", "n").rows() == [
        ("all", "1-8", 4),
        ("all", "16-20", 1),
        ("a", "1-8", 2),
        ("b", "1-8", 2),
        ("b", "16-20", 1),
    ]
    # Lengths 8, 7, 4 and 3: two of four peptides, and 15 of 22 residues, are right.
    assert table.row(0, named=True)["pep_recall"] == pytest.approx(2 / 4)
    assert table.row(0, named=True)["aa_recall"] == pytest.approx(15 / 22)
    assert table.row(1, named=True)["pep_recall"] == 0.0
    assert table.row(1, named=True)["aa_recall"] == pytest.approx(15 / 16)


def test_recall_by_charge(metrics: Metrics) -> None:
    """Recall per precursor charge, lowest charge first."""
    table = recall_by_charge(spectrum_outcomes(metrics, TARGETS, PREDICTIONS), CHARGES)

    assert table.columns == ["group", "charge", "n", "pep_recall", "aa_recall"]
    assert table.select("group", "charge", "n").rows() == [("all", 1, 1), ("all", 2, 3), ("all", 3, 1)]
    assert table["pep_recall"].to_list() == pytest.approx([0, 2 / 3, 0])
    assert table["aa_recall"].to_list() == pytest.approx([0, 15 / 19, 15 / 16])


def test_calibration_and_ece_by_hand(metrics: Metrics) -> None:
    """Calibration bins skip the spectrum without a prediction, ECE weighs each bin by its predictions."""
    table = calibration(spectrum_outcomes(metrics, TARGETS, PREDICTIONS), CONFIDENCE)

    assert table.columns == ["group", "bin_lower", "bin_upper", "n", "mean_confidence", "pep_precision"]
    assert table["bin_lower"].to_list() == pytest.approx([0.1, 0.8, 0.9])
    assert table["n"].to_list() == [1, 2, 1]
    assert table["mean_confidence"].to_list() == pytest.approx([0.15, 0.825, 0.95])
    assert table["pep_precision"].to_list() == pytest.approx([0, 0.5, 1])
    # (1 * |0 - 0.15| + 2 * |0.5 - 0.825| + 1 * |1 - 0.95|) / 4
    assert expected_calibration_error(table) == {"all": pytest.approx(0.85 / 4)}


def test_a_confidence_of_one_falls_in_the_last_bin(metrics: Metrics) -> None:
    """The last bin is closed at 1, and a perfectly calibrated set has an ECE of 0."""
    table = calibration(spectrum_outcomes(metrics, ["PEP", "PEP"], ["PEP", "PEP"]), [1.0, 1.0])

    assert table.select("bin_lower", "bin_upper", "n").rows() == [(0.9, 1.0, 2)]
    assert expected_calibration_error(table)["all"] == 0.0


def test_ece_is_left_out_without_predictions(metrics: Metrics) -> None:
    """A group with no predictions has no calibration rows and no ECE."""
    table = calibration(spectrum_outcomes(metrics, ["PEP", "GGK"], ["PEP", ""]), [0.5, 0.0], groups=["a", "b"])

    assert set(table["group"]) == {"all", "a"}
    assert set(expected_calibration_error(table)) == {"all", "a"}


def test_refinement_flips(metrics: Metrics) -> None:
    """Each spectrum is counted by whether its prediction is right before and after refinement."""
    unrefined = ["GEPTIDEK", "PEPTIDE", "PEPTIDEKPEPTIDEK", "PETK", ""]

    table = refinement_flips(metrics, TARGETS, unrefined, PREDICTIONS, GROUPS)

    counts = table.select("group", "n", "wrong_to_right", "right_to_wrong", "right_to_right", "wrong_to_wrong").rows()
    assert counts == [("all", 5, 1, 2, 1, 1), ("a", 2, 1, 0, 1, 0), ("b", 3, 0, 2, 0, 1)]
    assert table["wrong_to_right_rate"].to_list() == pytest.approx([1 / 2, 1, 0])
    assert table["right_to_wrong_rate"].to_list() == pytest.approx([2 / 3, 0, 1])


def test_a_flip_rate_without_a_denominator_is_null(metrics: Metrics) -> None:
    """With no wrong prediction before refinement, the wrong-to-right rate is null, not NaN."""
    table = refinement_flips(metrics, ["PEP"], ["PEP"], ["PEP"])

    assert table.row(0, named=True)["wrong_to_right_rate"] is None
    assert table.row(0, named=True)["right_to_wrong_rate"] == 0.0


def test_evaluation_scalars_leave_out_undefined_summaries(metrics: Metrics) -> None:
    """ECE overall and per group, and the flip rates, a null rate never reaches the tracker."""
    tables = evaluation_tables(metrics, ["PEP", "PEK"], ["PEP", "PEP"], [0.9, 0.5], groups=["a", "b"])
    tables["refinement_flips"] = refinement_flips(metrics, ["PEP"], ["PEP"], ["PEP"])

    scalars = evaluation_scalars(tables, prefix="eval")

    assert scalars == {
        "eval/ece": pytest.approx((0.1 + 0.5) / 2),
        "eval_a/ece": pytest.approx(0.1),
        "eval_b/ece": pytest.approx(0.5),
        "eval/refinement_right_to_wrong_rate": 0.0,
    }


def test_tracker_logs_tables_to_fixed_paths(metrics: Metrics) -> None:
    """Each table is overwritten at `evaluation/<prefix>_<name>.csv`, the scalars are logged at the step."""
    tracker = object.__new__(MLFlowTracker)
    tracker._mlflow = MagicMock()
    tables = evaluation_tables(metrics, ["PEP"], ["PEP"], [0.9], charges=[2])

    tracker.log_evaluation_tables(tables, prefix="eval", step=7)
    tracker.log_evaluation_tables(tables, prefix="eval", step=8)

    paths = [call.kwargs["artifact_file"] for call in tracker._mlflow.log_text.call_args_list]
    assert paths == ["evaluation/eval_recall_by_length.csv", "evaluation/eval_recall_by_charge.csv", "evaluation/eval_calibration.csv"] * 2
    logged = [(call.kwargs["key"], call.kwargs["value"], call.kwargs["step"]) for call in tracker._mlflow.log_metric.call_args_list]
    assert logged == [("eval/ece", pytest.approx(0.1), 7), ("eval/ece", pytest.approx(0.1), 8)]
    tracker._mlflow.log_figure.assert_not_called()


def test_tracker_logs_one_calibration_plot(metrics: Metrics) -> None:
    """The plot goes to `figures/<prefix>_calibration.png`, no table, or an empty one, logs nothing."""
    tracker = object.__new__(MLFlowTracker)
    tracker._mlflow = MagicMock()

    tracker.log_calibration_plot(calibration(spectrum_outcomes(metrics, TARGETS, PREDICTIONS), CONFIDENCE), prefix="predict")
    tracker.log_calibration_plot(None, prefix="predict")
    tracker.log_calibration_plot(calibration(spectrum_outcomes(metrics, ["PEP"], [""]), [0.0]), prefix="predict")

    tracker._mlflow.log_figure.assert_called_once()
    assert tracker._mlflow.log_figure.call_args.args[1] == "figures/predict_calibration.png"


def test_evaluation_tables_without_charges(metrics: Metrics) -> None:
    """Without precursor charges there is no charge table."""
    tables = evaluation_tables(metrics, TARGETS, PREDICTIONS, CONFIDENCE, groups=GROUPS)

    assert list(tables) == ["recall_by_length", "calibration"]


def test_plot_calibration(metrics: Metrics) -> None:
    """One line per group, plus the diagonal."""
    import matplotlib.pyplot as plt

    table = calibration(spectrum_outcomes(metrics, TARGETS, PREDICTIONS), CONFIDENCE, GROUPS)

    fig = plot_calibration(table)

    assert len(fig.axes[0].lines) == 1 + table["group"].n_unique()
    plt.close(fig)


def test_tables_read_back_from_csv(metrics: Metrics) -> None:
    """The tables survive a round trip through CSV, as they are saved and logged."""
    for table in evaluation_tables(metrics, TARGETS, PREDICTIONS, CONFIDENCE, GROUPS, CHARGES).values():
        assert pl.read_csv(table.write_csv().encode()).shape == table.shape

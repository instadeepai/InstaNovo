from __future__ import annotations

import os
from typing import Any

import numpy as np
import polars as pl
import pytest
from omegaconf import DictConfig

from instanovo.constants import CARBON_MASS_DELTA
from instanovo.utils.metrics import (
    OVERALL_GROUP,
    Metrics,
    confusion_rates,
    downsample_curve,
    fdr_levels,
    fit_recall_trend,
    isotope_error_bounds,
    metrics_from_config,
    no_prediction_rate,
    precision_at_coverage,
    precision_coverage_auc,
    precision_coverage_curve,
    precursor_match_rate,
    recall_against_training,
    recall_training_summary,
    residue_precision_recall,
    residue_training_counts,
    substitution_table_path,
)
from instanovo.utils.residues import ResidueSet
from tests.residue_masses import residue_masses


@pytest.mark.parametrize(
    ("isotope_error_range", "expected"),
    [(None, [0, 1]), (2, [0, 2]), ([0, 1], [0, 1]), ((-1, 2), [-1, 2])],
)
def test_isotope_error_bounds(isotope_error_range: Any, expected: list[int]) -> None:
    """None, a single integer and a range all give a [low, high] list."""
    assert isotope_error_bounds(isotope_error_range) == expected
    assert max(isotope_error_bounds(isotope_error_range)) == expected[1]


def test_init_metrics(residue_set: Any, instanovo_config: DictConfig) -> None:
    """Test peptide metric class initialisation."""
    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    assert metric.residue_set == residue_set
    assert metric.isotope_error_range == instanovo_config.model["isotope_error_range"]
    assert metric.ind_mass_threshold == 20.0
    assert metric.ind_mass_units == "ppm"
    assert metric.cum_mass_threshold == 0.5
    assert metric.cum_mass_units == "da"


def test_precursor_match(residue_set: Any, instanovo_config: DictConfig, dir_paths: tuple[str, str]) -> None:
    """Test function that checks if a sequence matches the precursor mass within some tolerance."""
    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    _, data_dir = dir_paths
    test_df = pl.read_parquet(os.path.join(data_dir, "dataset-ms-test-0000-0001.parquet"))

    status, delta_mass_ppm = metric.matches_precursor(
        seq=test_df[0]["sequence"][0],
        prec_mz=test_df[0]["precursor_mass"][0],
        prec_charge=test_df[0]["precursor_charge"][0],
    )

    assert status is True
    assert np.allclose(delta_mass_ppm, [0.0, 8941.88568367516], rtol=1e-2)

    status, delta_mass_ppm = metric.matches_precursor(seq="A", prec_mz=5500.0, prec_charge=1)

    assert status is False
    assert np.allclose(delta_mass_ppm, [-994633.1134545455, -994450.6861818183], rtol=1e-2)


def test_compute_aa_er(residue_set: Any, instanovo_config: DictConfig, instanovo_output: pl.DataFrame) -> None:
    """Tests calculation of amino-acid level error-rate."""
    target = instanovo_output["targets"][0]
    pred = instanovo_output["preds"][0]

    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    aa_er = metric.compute_aa_er([target], [pred])

    assert aa_er == pytest.approx(0.8333333333333334, rel=1e-2)


@pytest.mark.parametrize(
    ("target", "pred", "expected"),
    [
        ("PEPTIDE", "PEPTLDE", 0.0),  # I and L are the same residue
        ("PEPM[UNIMOD:35]TIDE", "PEPMTIDE", 1 / 8),  # a missing modification is a substitution
        ("PEPS[UNIMOD:21]TIDE", "PEPST[UNIMOD:21]IDE", 2 / 8),  # a modification on the neighbouring residue
        ("[UNIMOD:1]-PEPTIDE", "PEPTIDE", 1 / 8),  # an N-terminal modification is a token of the target
        ("[UNIMOD:5][UNIMOD:385]-PEPTIDE", "[UNIMOD:5]-PEPTIDE", 1 / 8),  # the composite is one token
        ("PEPKTIDE", "PEPQTIDE", 1 / 8),  # equal mass within tolerance is still an error
        ("PEPNTIDE", "PEPGGTIDE", 2 / 8),  # so is an equal-mass block of another length
        ("PEPTIDE", "", 1.0),  # no prediction deletes every token
    ],
)
def test_compute_aa_er_counts_token_edits(extended_residue_set: Any, target: str, pred: str, expected: float) -> None:
    """Every token must match exactly, apart from I and L, so modifications count but masses do not."""
    assert Metrics(extended_residue_set).compute_aa_er([target], [pred]) == pytest.approx(expected)


def test_a_remapped_label_scores_as_its_vocabulary_token(extended_residue_set: ResidueSet) -> None:
    """A label spelled M(+15.99) matches a predicted M[UNIMOD:35], in the error rate as in the mass-based metrics."""
    residue_set = ResidueSet(residue_masses=extended_residue_set.residue_masses, residue_remapping={"M(+15.99)": "M[UNIMOD:35]"})
    metric = Metrics(residue_set)
    targets, predictions = ["PEM(+15.99)K"], ["PEM[UNIMOD:35]K"]
    assert metric.compute_aa_er(targets, predictions) == 0
    assert metric.compute_precision_recall(targets, predictions) == pytest.approx((1.0, 1.0, 1.0, 1.0))


def test_a_remapped_n_terminal_label_scores_as_its_vocabulary_token(extended_residue_set: ResidueSet) -> None:
    """A label's N-terminal (+43.01) matches a predicted [UNIMOD:5], which tokenize alone leaves apart."""
    residue_set = ResidueSet(residue_masses=extended_residue_set.residue_masses, residue_remapping={"(+43.01)": "[UNIMOD:5]"})
    metric = Metrics(residue_set)
    targets, predictions = ["(+43.01)PEPK"], ["[UNIMOD:5]-PEPK"]
    assert residue_set.tokenize(targets[0])[0] == "(+43.01)"
    assert metric.compute_aa_er(targets, predictions) == 0
    assert metric.compute_precision_recall(targets, predictions) == pytest.approx((1.0, 1.0, 1.0, 1.0))


def test_compute_aa_er_missing_prediction_is_empty(extended_residue_set: Any) -> None:
    """A missing prediction (a null in a results column) deletes every target token."""
    metric = Metrics(extended_residue_set)
    assert metric.compute_aa_er(["PEPTIDE", "PEPTIDE"], [None, "PEPTIDE"]) == pytest.approx(0.5)


def test_compute_aa_er_accepts_token_lists(extended_residue_set: Any) -> None:
    """Token lists and strings give the same rate."""
    metric = Metrics(extended_residue_set)
    tokens = ["[UNIMOD:1]", "P", "E", "M[UNIMOD:35]", "I"]
    assert metric.compute_aa_er([tokens], ["[UNIMOD:1]-PEM[UNIMOD:35]L"]) == 0.0
    assert metric.compute_aa_er([tokens], [["P", "E", "M", "L"]]) == pytest.approx(2 / 5)


def test_compute_aa_er_treats_modified_i_as_l() -> None:
    """A modified I matches the same modification on L, as an unmodified I matches L."""
    residue_set = ResidueSet({**residue_masses("I", "L", "P"), "I[UNIMOD:34]": 127.099714, "L[UNIMOD:34]": 127.099714})
    metric = Metrics(residue_set)
    assert metric.compute_aa_er([["P", "I[UNIMOD:34]", "I"]], [["P", "L[UNIMOD:34]", "L"]]) == 0.0
    assert metric.compute_aa_er([["P", "I[UNIMOD:34]"]], [["P", "L"]]) == pytest.approx(1 / 2)


def test_compute_aa_er_pools_over_the_set(extended_residue_set: Any) -> None:
    """The rate is total edits over total target tokens, so longer peptides weigh more than a per-peptide mean."""
    metric = Metrics(extended_residue_set)
    targets = ["PEPTIDE", "A" * 40]
    predictions = ["PEPTIDEK", "A" * 40]
    assert metric.compute_aa_er(targets, predictions) == pytest.approx(1 / 47)


def test_compute_aa_er_without_target_tokens(extended_residue_set: Any) -> None:
    """Without target tokens the rate is 0.0 when nothing is predicted either, and undefined otherwise."""
    metric = Metrics(extended_residue_set)
    assert metric.compute_aa_er([], []) == 0.0
    assert metric.compute_aa_er([""], [""]) == 0.0
    assert np.isnan(metric.compute_aa_er([""], ["PEP"]))


def test_compute_aa_er_needs_one_prediction_per_target(extended_residue_set: Any) -> None:
    """A length mismatch is an error, not a silently shortened comparison."""
    with pytest.raises(ValueError, match="shorter|longer"):
        Metrics(extended_residue_set).compute_aa_er(["PEPTIDE", "PEPTIDE"], ["PEPTIDE"])


def test_compute_precision_recall(
    residue_set: Any,
    instanovo_config: DictConfig,
) -> None:
    """Tests calculation of precision and recall at peptide- and AA-level."""
    target = "ABCDE"
    pred = "ACCDE"

    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    aa_prec, aa_recall, pep_recall, pep_precision = metric.compute_precision_recall([target], [pred])

    # One substitution: the residues on both sides of it still match.
    assert aa_prec == pytest.approx(0.8, rel=1e-2)
    assert aa_recall == pytest.approx(0.8, rel=1e-2)
    assert pep_recall == pytest.approx(0.0, rel=1e-2)
    assert pep_precision == pytest.approx(0.0, rel=1e-2)

    target = "ABCDE"
    pred = "ABCDE"

    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    aa_prec, aa_recall, pep_recall, pep_precision = metric.compute_precision_recall([target], [pred])

    assert aa_prec == pytest.approx(1.0, rel=1e-2)
    assert aa_recall == pytest.approx(1.0, rel=1e-2)
    assert pep_recall == pytest.approx(1.0, rel=1e-2)
    assert pep_precision == pytest.approx(1.0, rel=1e-2)


def test_calc_auc(residue_set: Any, instanovo_config: DictConfig, instanovo_output: pl.DataFrame) -> None:
    """Tests calculation of peptide-level AUC."""
    targets = instanovo_output["targets"][:100].to_list()
    preds = instanovo_output["preds"][:100].to_list()
    log_probs = instanovo_output["log_probs"][:100].to_numpy()

    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    auc = metric.calc_pep_precision_recall_auc(targets, preds, np.exp(log_probs))
    assert auc == pytest.approx(0.0002371794871794872, rel=1e-4)
    # The former name still works.
    assert metric.calc_auc(targets, preds, np.exp(log_probs)) == auc


_PEPTIDE_RESIDUES = residue_masses("P", "E", "T", "I", "D", "K", "G")


def _proteobench_auc(scores: np.ndarray, is_correct: np.ndarray, n_spectra: float) -> float:
    """Restate ProteoBench's `get_prc_curve` and `calculate_auc`."""
    order = np.argsort(-scores)
    sorted_scores = scores[order]
    rank = np.arange(1, len(scores) + 1)
    precision = np.cumsum(is_correct[order]) / rank
    coverage = rank / n_spectra
    is_last_in_group = np.append(sorted_scores[:-1] != sorted_scores[1:], True)
    curve = pl.DataFrame({"precision": precision[is_last_in_group], "coverage": coverage[is_last_in_group]})
    if curve.height < 2:
        return float("nan")
    curve = curve.sort("coverage")
    return float(np.trapezoid(curve["precision"].to_numpy(), curve["coverage"].to_numpy()))


def test_precision_coverage_auc_by_hand() -> None:
    """A small example worked by hand, with a tie and a spectrum without a prediction."""
    metrics = Metrics(ResidueSet(residue_masses=_PEPTIDE_RESIDUES))
    targets = ["PEPTIDEK", "PEPTIDE", "PEPTIDEK", "PETK", "GGK"]
    predictions = ["PEPTIDEK", "PEPTIDE", "GEPTIDEK", "GGG", ""]
    confidence = [0.9, 0.8, 0.8, 0.5, 0.95]

    curves = metrics.precision_coverage_curves(targets, predictions, confidence)

    # Peptides, of 5 spectra: after 0.9 one kept, correct, after the tie at 0.8 three kept, two correct,
    # after 0.5 four kept, two correct. The spectrum without a prediction is never kept.
    assert curves["pep"]["threshold"].to_list() == [0.9, 0.8, 0.5]
    assert curves["pep"]["coverage"].to_list() == pytest.approx([1 / 5, 3 / 5, 4 / 5])
    assert curves["pep"]["precision"].to_list() == pytest.approx([1, 2 / 3, 1 / 2])
    assert curves["pep"]["recall"].to_list() == pytest.approx([1 / 5, 2 / 5, 2 / 5])
    # Residues, of 30 target residues: 8 of 8, then 22 of 23 (GEPTIDEK matches 7), then 22 of 26.
    assert curves["aa"]["coverage"].to_list() == pytest.approx([8 / 30, 23 / 30, 26 / 30])
    assert curves["aa"]["precision"].to_list() == pytest.approx([1, 22 / 23, 22 / 26])

    aucs = metrics.calc_precision_coverage_auc(targets, predictions, confidence)
    assert aucs["pep_precision_coverage_auc"] == pytest.approx(0.4 * (1 + 2 / 3) / 2 + 0.2 * (2 / 3 + 1 / 2) / 2)
    assert aucs["pep_precision_coverage_auc"] == pytest.approx(0.45)
    assert aucs["aa_precision_coverage_auc"] == pytest.approx(0.5 * (15 / 30) * (1 + 22 / 23) + 0.5 * (3 / 30) * (22 / 23 + 22 / 26))


def test_precision_coverage_auc_of_perfect_predictions() -> None:
    """All correct and ranked apart: precision is 1 throughout, so the AUC is 1 over the covered span.

    Like ProteoBench, the area starts at the first point, coverage 1/n, not at 0.
    """
    n = 1000
    curve = precision_coverage_curve(np.linspace(1, 0, n), np.ones(n), np.ones(n), n)

    assert curve["precision"].to_list() == [1.0] * n
    assert precision_coverage_auc(curve) == pytest.approx(1 - 1 / n)


def test_precision_coverage_auc_is_highest_for_a_perfect_ranking() -> None:
    """Ranking every correct prediction above every wrong one maximises the AUC."""
    rng = np.random.default_rng(0)
    correct = rng.random(200) < 0.6
    perfect = precision_coverage_auc(precision_coverage_curve(correct + rng.random(200) * 0.5, np.ones(200), correct, 200))

    for _ in range(20):
        assert precision_coverage_auc(precision_coverage_curve(rng.random(200), np.ones(200), correct, 200)) < perfect


def test_precision_coverage_auc_agrees_with_proteobench() -> None:
    """Peptide and residue level agree with ProteoBench's formula on random data with many ties."""
    rng = np.random.default_rng(42)
    for _ in range(20):
        n_spectra = int(rng.integers(50, 500))
        n_pred = int(rng.integers(2, n_spectra))
        scores = rng.integers(0, 30, n_pred) / 30
        is_correct = rng.random(n_pred) < 0.7
        peptide = precision_coverage_curve(scores, np.ones(n_pred), is_correct, n_spectra)
        assert precision_coverage_auc(peptide) == pytest.approx(_proteobench_auc(scores, is_correct.astype(float), n_spectra))

        # Residue level: ProteoBench ranks residues, each with its peptide's score.
        n_residues = rng.integers(5, 30, n_pred)
        n_matched = rng.binomial(n_residues, 0.8)
        residue_correct = np.concatenate([np.arange(int(n)) < m for n, m in zip(n_residues, n_matched, strict=True)]).astype(float)
        n_target_residues = int(n_residues.sum() * 1.2)
        residue = precision_coverage_curve(scores, n_residues, n_matched, n_target_residues)
        expected = _proteobench_auc(np.repeat(scores, n_residues), residue_correct, n_target_residues)
        assert precision_coverage_auc(residue) == pytest.approx(expected)


def test_precision_coverage_curve_does_not_depend_on_the_order_of_ties() -> None:
    """A threshold keeps tied predictions together, so their order does not move the curve."""
    scores = np.array([0.9, 0.5, 0.5, 0.5, 0.1])
    correct = np.array([1, 0, 1, 1, 0])
    reordered = [0, 3, 1, 2, 4]

    curve = precision_coverage_curve(scores, np.ones(5), correct, 5)

    assert curve.equals(precision_coverage_curve(scores[reordered], np.ones(5), correct[reordered], 5))
    assert curve["threshold"].to_list() == [0.9, 0.5, 0.1]


def test_precision_coverage_auc_is_nan_without_two_distinct_confidences() -> None:
    """One distinct confidence gives a single point and no area."""
    assert np.isnan(precision_coverage_auc(precision_coverage_curve([0.5, 0.5], [1, 1], [1, 0], 2)))
    assert np.isnan(precision_coverage_auc(precision_coverage_curve([], [], [], 2)))


def test_residue_precision_coverage_matches_compute_precision_recall(residue_set: Any, instanovo_output: pl.DataFrame) -> None:
    """Each residue-level point is `compute_precision_recall` at that point's threshold."""
    metrics = Metrics(residue_set)
    targets = instanovo_output["targets"][:100].to_list()
    preds = instanovo_output["preds"][:100].to_list()
    confidence = np.exp(instanovo_output["log_probs"][:100].to_numpy())

    curves = metrics.precision_coverage_curves(targets, preds, confidence)

    for row in curves["aa"].gather_every(10).iter_rows(named=True):
        aa_prec, aa_recall, pep_recall, pep_prec = metrics.compute_precision_recall(targets, preds, confidence, row["threshold"])
        assert row["precision"] == pytest.approx(aa_prec)
        assert row["recall"] == pytest.approx(aa_recall)
    for row in curves["pep"].gather_every(10).iter_rows(named=True):
        _, _, pep_recall, pep_prec = metrics.compute_precision_recall(targets, preds, confidence, row["threshold"])
        assert row["precision"] == pytest.approx(pep_prec)
        assert row["recall"] == pytest.approx(pep_recall)


def test_get_pr_curve_matches_compute_precision_recall() -> None:
    """Each point of the `pep_precision_recall_auc` curve is `compute_precision_recall` at its threshold, with ties and missing predictions."""
    metrics = Metrics(ResidueSet(residue_masses=_PEPTIDE_RESIDUES))
    rng = np.random.default_rng(3)
    peptides = ["PEPTIDE", "PEPTIDEK", "GEPTIDE", "TIDE", "PEDE"]
    targets = list(rng.choice(peptides, 300))
    preds = [str(rng.choice(peptides)) if rng.random() < 0.9 else "" for _ in targets]
    confidence = rng.integers(0, 20, 300) / 20
    confidence[rng.random(300) < 0.05] = np.nan

    x, y = metrics._get_pr_curve(targets, preds, confidence)

    thresholds = np.sort(confidence[~np.isnan(confidence)])
    thresholds = np.append(thresholds[(len(thresholds) * np.arange(20) / 20).astype(int)], thresholds[-1])
    for recall, precision, threshold in zip(x, y, thresholds, strict=True):
        _, _, pep_recall, pep_prec = metrics.compute_precision_recall(targets, preds, confidence, threshold)
        assert recall == pytest.approx(pep_recall)
        assert precision == pytest.approx(pep_prec)


def test_calc_auc_is_nan_without_confidences() -> None:
    """With no confidence to threshold on there is no curve, and no area."""
    metrics = Metrics(ResidueSet(residue_masses=_PEPTIDE_RESIDUES))
    assert np.isnan(metrics.calc_auc(["PEPTIDE"], ["PEPTIDE"], np.array([np.nan])))


def test_no_prediction_rate() -> None:
    """Empty token lists, empty strings and missing values count as no prediction."""
    assert no_prediction_rate([["P", "E"], [], "PEPTIDE", "", None, float("nan"), [""], " "]) == pytest.approx(6 / 8)
    assert no_prediction_rate([["P"], "P, E"]) == 0.0
    assert np.isnan(no_prediction_rate([]))


def test_precursor_match_rate_counts_predictions_only() -> None:
    """Spectra without a prediction (NaN) are left out, and the tolerance is strict."""
    assert precursor_match_rate([1.0, -10.0, 49.9, 50.0, -80.0, np.nan], 50) == pytest.approx(3 / 5)
    assert np.isnan(precursor_match_rate([np.nan, np.nan], 50))
    assert np.isnan(precursor_match_rate([], 50))


def test_precursor_delta_ppm() -> None:
    """The error is the smallest over the allowed isotopes, no prediction has none."""
    metrics = Metrics(ResidueSet(residue_masses=_PEPTIDE_RESIDUES), isotope_error_range=[0, 1])
    mz = metrics._mass("PEPTIDE", charge=2)

    assert metrics.precursor_delta_ppm("PEPTIDE", mz, 2) == pytest.approx(0.0, abs=1e-6)
    assert metrics.precursor_delta_ppm(["P", "E", "P", "T", "I", "D", "E"], mz * (1 + 20e-6), 2) == pytest.approx(20.0, rel=1e-3)
    # One 13C isotope heavier: matched at isotope 1.
    assert metrics.precursor_delta_ppm("PEPTIDE", mz + CARBON_MASS_DELTA / 2, 2) == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(metrics.precursor_delta_ppm([], mz, 2))
    assert np.isnan(metrics.precursor_delta_ppm("", mz, 2))


def test_recall_at_k() -> None:
    """A spectrum counts at k once any of its first k beams matches its target."""
    metrics = Metrics(ResidueSet(residue_masses=_PEPTIDE_RESIDUES))
    targets = ["PEPTIDE", "TIDE", "PEDE", "GEPTIDE"]
    beams = [
        ["PEPTIDE", "TIED", "", "GEPTIDE"],
        ["PEPTIDE", "TIDE", "", "PEPTIDE"],
        ["TIDE", "TIDE", "", "GEPTIDE"],
        ["TIDE", "TIDE", "PEDE", "GEPTIDE"],
    ]

    assert metrics.recall_at_k(targets, beams) == {"pep_recall_top_1": 0.5, "pep_recall_top_3": 0.75}
    assert metrics.recall_at_k(targets, beams, ks=(1, 4)) == {"pep_recall_top_1": 0.5, "pep_recall_top_4": 1.0}
    # Beam 0 is the prediction, so recall at 1 is the peptide recall.
    assert metrics.recall_at_k(targets, beams[:1], ks=(1,))["pep_recall_top_1"] == metrics.compute_precision_recall(targets, beams[0])[2]


def test_downsample_curve_keeps_the_ends() -> None:
    """A downsampled curve keeps its first and last points and at most the points asked for."""
    n = 5000
    curve = precision_coverage_curve(np.linspace(1, 0, n), np.ones(n), np.arange(n) % 2, n)

    downsampled = downsample_curve(curve, max_points=100)

    assert downsampled.height <= 100
    assert downsampled.row(0) == curve.row(0)
    assert downsampled.row(-1) == curve.row(-1)
    assert downsample_curve(downsampled, max_points=100).equals(downsampled)


def test_find_recall_at_fdr(residue_set: Any, instanovo_config: DictConfig, instanovo_output: pl.DataFrame) -> None:
    """Tests recall calculation at specified FDR."""
    targets = instanovo_output["targets"][:100].to_list()
    preds = instanovo_output["preds"][:100].to_list()
    log_probs = instanovo_output["log_probs"][:100].to_numpy()

    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    recall, threshold = metric.find_recall_at_fdr(targets, preds, np.exp(log_probs))
    assert recall == pytest.approx(0.01, rel=1e-4)
    assert threshold == pytest.approx(0.19803493795417956, rel=1e-2)

    aa_prec, aa_recall, pep_recall, pep_precision = metric.compute_precision_recall(targets, preds, np.exp(log_probs), threshold)
    assert aa_prec == pytest.approx(1.0, rel=1e-2)
    assert aa_recall == pytest.approx(0.010380622837370242, rel=1e-4)
    assert pep_recall == pytest.approx(0.01, rel=1e-2)
    assert pep_precision == pytest.approx(1.0, rel=1e-2)


def _ranked(outcomes: list[int]) -> tuple[list[str], list[str], np.ndarray]:
    """Targets, predictions and descending confidences for a ranked list of correct (1) and wrong (0) calls."""
    targets = ["ABAD"] * len(outcomes)
    preds = ["ABAD" if ok else "DDDD" for ok in outcomes]
    return targets, preds, np.linspace(1.0, 0.001, len(outcomes))


def test_find_recall_at_fdr_takes_the_deepest_passing_threshold(residue_set: Any) -> None:
    """Running precision dips below the target and recovers: the deeper crossing must be found."""
    # Precision falls to 20/23 = 0.87 after the first wrong calls and recovers to 60/63 = 0.952.
    outcomes = [1] * 20 + [0] * 3 + [1] * 40 + [0] * 200
    targets, preds, conf = _ranked(outcomes)
    metric = Metrics(residue_set)

    recall, threshold = metric.find_recall_at_fdr(targets, preds, conf, fdr=0.05)

    assert recall == pytest.approx(60 / len(outcomes))
    assert threshold == pytest.approx(conf[62])
    _, _, pep_recall, pep_precision = metric.compute_precision_recall(targets, preds, conf, threshold)
    assert pep_precision >= 0.95
    assert pep_recall == pytest.approx(recall)


def test_find_recall_at_fdr_does_not_split_tied_scores(residue_set: Any) -> None:
    """A threshold keeps every tied prediction, so the cut-off must fall between tie groups."""
    # Ten correct calls with distinct scores, then a group of ten tied at 0.5 holding three wrong calls.
    # Part of the tied group can reach 95% precision, but a threshold of 0.5 keeps all of it (17/20).
    targets = ["ABAD"] * 20
    preds = ["ABAD"] * 17 + ["DDDD"] * 3
    conf = np.array(list(np.linspace(1.0, 0.91, 10)) + [0.5] * 10)
    metric = Metrics(residue_set)

    recall, threshold = metric.find_recall_at_fdr(targets, preds, conf, fdr=0.05)

    assert threshold == pytest.approx(0.91)
    assert recall == pytest.approx(10 / 20)
    _, _, pep_recall, pep_precision = metric.compute_precision_recall(targets, preds, conf, threshold)
    assert pep_precision >= 0.95
    assert pep_recall == pytest.approx(recall)


def test_find_recall_at_fdr_threshold_meets_the_target_when_applied(residue_set: Any) -> None:
    """The returned threshold, applied with compute_precision_recall, must give at least 1 - fdr precision."""
    outcomes = [0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1]
    conf = np.array([0.6, 0.6, 0.7, 0.6, 0.6, 0.9, 0.9, 0.6, 0.9, 0.6, 0.6, 0.6])
    targets = ["ABAD"] * len(outcomes)
    preds = ["ABAD" if ok else "DDDD" for ok in outcomes]
    metric = Metrics(residue_set)

    recall, threshold = metric.find_recall_at_fdr(targets, preds, conf, fdr=0.05)

    # The top tie group (0.9) is two of three correct, and every deeper cut-off is worse, so nothing passes.
    assert recall == 0.0
    # The reported recall is only honest if applying the threshold really keeps nothing.
    assert (conf >= threshold).sum() == 0


def test_find_recall_at_fdr_when_no_threshold_passes(residue_set: Any) -> None:
    """With precision below the target everywhere, recall is 0 and the threshold keeps nothing."""
    targets, preds, conf = _ranked([0, 1, 0, 1, 0])
    metric = Metrics(residue_set)

    recall, threshold = metric.find_recall_at_fdr(targets, preds, conf, fdr=0.05)
    assert recall == 0.0
    assert (np.asarray(conf) >= threshold).sum() == 0
    assert metric.find_recall_at_fdr([], [], [], fdr=0.05) == (0.0, 1.0)


def test_find_recall_at_fdr_excludes_a_confidence_of_one_when_nothing_passes(residue_set: Any) -> None:
    """A threshold of 1.0 would still admit a prediction scored exactly 1.

    `compute_precision_recall` keeps a prediction when `conf >= threshold`, so reporting
    recall 0 at threshold 1 beside a confident wrong prediction describes a filter that
    does not exist.
    """
    conf = np.array([1.0, 1.0, 0.4])
    targets = ["ABAD"] * 3
    preds = ["DDDD", "DDDD", "DDDD"]
    metric = Metrics(residue_set)

    recall, threshold = metric.find_recall_at_fdr(targets, preds, conf, fdr=0.05)

    assert recall == 0.0
    assert (conf >= threshold).sum() == 0


def test_precision_without_predictions_is_undefined(residue_set: Any) -> None:
    """With nothing predicted, or nothing above the threshold, precision is NaN, not 1.0, recall is 0."""
    metric = Metrics(residue_set)
    targets = ["ABAD", "ABAD"]

    aa_prec, aa_recall, pep_recall, pep_prec = metric.compute_precision_recall(targets, ["", ""])
    assert np.isnan(aa_prec) and np.isnan(pep_prec)
    assert aa_recall == 0.0 and pep_recall == 0.0

    conf = np.array([0.2, 0.3])
    aa_prec, aa_recall, pep_recall, pep_prec = metric.compute_precision_recall(targets, targets, conf, threshold=0.9)
    assert np.isnan(aa_prec) and np.isnan(pep_prec)
    assert pep_recall == 0.0


def test_pr_curve_has_no_point_where_nothing_is_kept(residue_set: Any) -> None:
    """A threshold that keeps only empty predictions gives no precision, so it adds no point to the curve."""
    metric = Metrics(residue_set)
    targets = ["ABAD"] * 4
    preds = ["", "ABAD", "ABAD", "DDDD"]
    conf = np.array([0.9, 0.8, 0.7, 0.1])

    recall, precision = metric._get_pr_curve(targets, preds, conf)

    assert not np.isnan(precision).any()
    assert not np.isnan(metric.calc_auc(targets, preds, conf))


@pytest.mark.parametrize("as_type", [list, np.array])
def test_calc_auc_accepts_any_sequence_of_confidences(residue_set: Any, as_type: Any) -> None:
    """A list and an array give the same curve: thresholds are taken by position."""
    targets = ["ABAD"] * 4
    preds = ["ABAD", "ABAD", "DDDD", "ABAD"]
    values = [0.9, 0.5, 0.1, np.nan]
    metric = Metrics(residue_set)

    expected = metric._get_pr_curve(targets, preds, values)
    assert metric._get_pr_curve(targets, preds, as_type(values)) == expected
    assert metric.calc_auc(targets, preds, as_type(values)) == pytest.approx(metric.calc_auc(targets, preds, values))


def test_calc_auc_without_any_confidence(residue_set: Any) -> None:
    """With every confidence NaN there is no curve and no area."""
    metric = Metrics(residue_set)
    assert np.isnan(metric.calc_auc(["ABAD"] * 2, ["ABAD", "ABAD"], np.array([np.nan, np.nan])))


def test_find_recall_at_fdr_ignores_spectra_without_a_confidence(residue_set: Any) -> None:
    """A NaN confidence is a spectrum with no prediction: in the recall denominator, out of the ranking.

    NumPy sorts NaN last, so ranking by a reversed argsort would put these rows first and report
    recall 0 at a NaN threshold, which keeps nothing.
    """
    targets = ["ABAD"] * 110
    preds = ["ABAD"] * 95 + ["DDDD"] * 5 + [""] * 10
    conf = np.array([0.9] * 95 + [0.1] * 5 + [np.nan] * 10)
    metric = Metrics(residue_set)

    recall, threshold = metric.find_recall_at_fdr(targets, preds, conf, fdr=0.05)

    assert recall == pytest.approx(95 / 110)
    assert threshold == pytest.approx(0.1)
    _, _, pep_recall, pep_precision = metric.compute_precision_recall(targets, preds, conf, threshold)
    assert pep_recall == pytest.approx(recall)
    assert pep_precision >= 0.95


def test_find_recall_at_fdr_without_any_confidence(residue_set: Any) -> None:
    """With no confidence at all, recall is 0 and the threshold is a number that keeps nothing."""
    targets = ["ABAD"] * 3
    preds = ["ABAD", "ABAD", ""]
    conf = np.array([np.nan] * 3)
    metric = Metrics(residue_set)

    recall, threshold = metric.find_recall_at_fdr(targets, preds, conf, fdr=0.05)

    assert recall == 0.0
    assert not np.isnan(threshold)
    assert (conf >= threshold).sum() == 0


def test_split_sequences(residue_set: Any, instanovo_config: DictConfig) -> None:
    """Tests splitting of sequence."""
    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    seq = metric._split_sequences(seq=["ABABAD"])
    assert seq == [["A", "B", "A", "B", "A", "D"]]


def test_split_peptide(residue_set: Any, instanovo_config: DictConfig) -> None:
    """Tests splitting of peptide."""
    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    peptide = metric._split_peptide(peptide="ABAB")
    assert peptide == ["A", "B", "A", "B"]


def test_get_pr_curve(residue_set: Any, instanovo_config: DictConfig, instanovo_output: pl.DataFrame) -> None:
    """Tests precision-recall curve calculations."""
    targets = instanovo_output["targets"][:100].to_list()
    preds = instanovo_output["preds"][:100].to_list()
    log_probs = instanovo_output["log_probs"][:100].to_numpy()

    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    x, y = metric._get_pr_curve(targets, preds, np.exp(log_probs))

    assert np.allclose(
        x,
        [
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
        ],
        rtol=1e-2,
    )
    assert np.allclose(
        y,
        [
            0.02,
            0.021052631578947368,
            0.022222222222222223,
            0.023529411764705882,
            0.025,
            0.02666666666666667,
            0.02857142857142857,
            0.03076923076923077,
            0.016666666666666666,
            0.01818181818181818,
            0.02,
            0.022222222222222223,
            0.025,
            0.02857142857142857,
            0.03333333333333333,
            0.04,
            0.05,
            0.06666666666666667,
            0.1,
            0.2,
            1.0,
        ],
        rtol=1e-2,
    )


def test_mass(residue_set: Any, instanovo_config: DictConfig) -> None:
    """Tests amino acid mass sum."""
    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    mass = metric._mass(seq=["A", "B", "A", "B"], charge=1)
    assert mass == pytest.approx(81.517876, rel=1e-2)


def test_mass_error_ppm(residue_set: Any, instanovo_config: DictConfig) -> None:
    """Tests mass error calculation."""
    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    mass_error_ppm = metric._mass_error_ppm(mz_theoretical=120.0, mz_measured=109.0, charge=3)
    assert mass_error_ppm == pytest.approx(100917.43119266056, rel=1e-1)


def test_novor_match(residue_set: Any, instanovo_config: DictConfig) -> None:
    """Tests novor amino acid match algorithm."""
    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    novor_match = metric._novor_match(["A", "B", "A", "B"], ["A", "B", "E", "B"])
    assert novor_match == 3


def test_get_peptide_matches(residue_set: Any, instanovo_config: DictConfig, instanovo_output: pl.DataFrame) -> None:
    """Tests peptide matches calculation."""
    targets = instanovo_output["targets"][:10].to_list()
    preds = instanovo_output["preds"][:10].to_list()

    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])

    peptide_matches = metric._get_peptide_matches(targets, preds)
    assert peptide_matches == [
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]


# The same peptide, written as a label would be and as v1.3.0 / older models emit it.
_PROFORMA_LABEL = "[UNIMOD:5][UNIMOD:385]-PEPTIDEK"
_FUSED_PREDICTION = "[UNIMOD:5][UNIMOD:385], P, E, P, T, I, D, E, K"
_SPLIT_PREDICTION = "[UNIMOD:5], [UNIMOD:385], P, E, P, T, I, D, E, K"
_FUSED_TOKENS = ["[UNIMOD:5][UNIMOD:385]", "P", "E", "P", "T", "I", "D", "E", "K"]
_SPLIT_TOKENS = ["[UNIMOD:5]", "[UNIMOD:385]", "P", "E", "P", "T", "I", "D", "E", "K"]
_N_TERMINAL_SPELLINGS: list[Any] = [
    _PROFORMA_LABEL,
    _FUSED_PREDICTION,
    _SPLIT_PREDICTION,
    _FUSED_TOKENS,
    _SPLIT_TOKENS,
    "[+43.005814][-17.026549]-PEPTIDEK",
]
# The tags of one ProForma group are unordered, so the reversed order is the same peptide.
_N_TERMINAL_REVERSED_SPELLINGS: list[Any] = [
    "[UNIMOD:385][UNIMOD:5]-PEPTIDEK",
    "[UNIMOD:385], [UNIMOD:5], P, E, P, T, I, D, E, K",
    ["[UNIMOD:385]", "[UNIMOD:5]", "P", "E", "P", "T", "I", "D", "E", "K"],
]
# One-tag mass spellings resolve only where a single token has that mass.
_N_TERMINAL_MASS_SPELLINGS: list[Any] = ["[Formula:H-2C1O1]-PEPTIDEK", "[+25.979265]-PEPTIDEK"]


@pytest.mark.parametrize("target", _N_TERMINAL_SPELLINGS + _N_TERMINAL_REVERSED_SPELLINGS + _N_TERMINAL_MASS_SPELLINGS)
@pytest.mark.parametrize("pred", _N_TERMINAL_SPELLINGS + _N_TERMINAL_REVERSED_SPELLINGS + _N_TERMINAL_MASS_SPELLINGS)
def test_n_terminal_spellings_match(extended_residue_set: Any, target: Any, pred: Any) -> None:
    """Fused and split spellings of one N-terminal modification are the same peptide."""
    metric = Metrics(extended_residue_set)

    assert metric.compute_precision_recall([target], [pred]) == pytest.approx((1.0, 1.0, 1.0, 1.0))
    assert metric.compute_aa_er([target], [pred]) == 0.0
    assert metric._get_peptide_matches([target], [pred]) == [True]


@pytest.mark.parametrize("target", _N_TERMINAL_SPELLINGS)
@pytest.mark.parametrize("pred", _N_TERMINAL_SPELLINGS)
def test_n_terminal_spellings_match_without_composite_token(default_residue_set: Any, target: Any, pred: Any) -> None:
    """A vocabulary without the composite token still matches every spelling, split."""
    metric = Metrics(default_residue_set)

    assert metric.compute_precision_recall([target], [pred]) == pytest.approx((1.0, 1.0, 1.0, 1.0))
    assert metric._get_peptide_matches([target], [pred]) == [True]


def test_n_terminal_modification_mismatch_is_not_a_match(extended_residue_set: Any) -> None:
    """A different N-terminal modification, or none, is still a different peptide."""
    metric = Metrics(extended_residue_set)
    targets = [_PROFORMA_LABEL] * 4
    preds = ["[UNIMOD:1]-PEPTIDEK", "[UNIMOD:5]-PEPTIDEK", "[UNIMOD:1][UNIMOD:385]-PEPTIDEK", "PEPTIDEK"]
    assert metric._get_peptide_matches(targets, preds) == [False, False, False, False]
    aa_prec, aa_recall, pep_recall, pep_precision = metric.compute_precision_recall(targets, preds)
    assert pep_recall == 0.0
    assert pep_precision == 0.0
    # Every residue after the N-terminal group still matches: 8 of 9 target tokens per peptide.
    assert aa_recall == pytest.approx(8 / 9)
    assert aa_prec == pytest.approx(32 / 36)


def test_n_terminal_precursor_match(extended_residue_set: Any) -> None:
    """Every spelling of an N-terminal modification has the same precursor m/z."""
    metric = Metrics(extended_residue_set)
    prec_mz = extended_residue_set.get_sequence_mass(_FUSED_TOKENS, charge=2)

    for seq in _N_TERMINAL_SPELLINGS + _N_TERMINAL_REVERSED_SPELLINGS + _N_TERMINAL_MASS_SPELLINGS:
        status, delta_mass_ppm = metric.matches_precursor(seq, prec_mz=prec_mz, prec_charge=2)
        assert status is True
        assert delta_mass_ppm[0] == pytest.approx(0.0, abs=1e-6)

    status, _ = metric.matches_precursor("PEPTIDEK", prec_mz=prec_mz, prec_charge=2)
    assert status is False


def test_split_n_terminal_sequences(extended_residue_set: Any) -> None:
    """Splitting yields the vocabulary's composite token for every spelling."""
    metric = Metrics(extended_residue_set)

    spellings = _N_TERMINAL_SPELLINGS + _N_TERMINAL_MASS_SPELLINGS
    assert metric._split_sequences(spellings) == [_FUSED_TOKENS] * len(spellings)
    assert metric._split_peptide("[UNIMOD:1]-PEK") == ["[UNIMOD:1]", "P", "E", "K"]
    assert metric._split_peptide("PEK-[UNIMOD:1]") == ["P", "E", "K", "[UNIMOD:1]"]


def test_mass_with_n_terminal_modifications(extended_residue_set: Any) -> None:
    """Sequence mass accounts for N-terminal tokens, negative ones included."""
    metric = Metrics(extended_residue_set)

    base = metric._mass("PEPTIDEK")
    assert metric._mass("[UNIMOD:1]-PEPTIDEK") - base == pytest.approx(42.010565, abs=1e-6)
    assert metric._mass("[UNIMOD:385]-PEPTIDEK") - base == pytest.approx(-17.026549, abs=1e-6)
    for seq in _N_TERMINAL_SPELLINGS + _N_TERMINAL_MASS_SPELLINGS:
        assert metric._mass(seq) - base == pytest.approx(25.979265, abs=1e-6)


def test_novor_match_n_terminal(extended_residue_set: Any) -> None:
    """Novor matching counts the composite token as one matched residue."""
    metric = Metrics(extended_residue_set)

    assert metric._novor_match(_FUSED_TOKENS, _FUSED_TOKENS) == len(_FUSED_TOKENS)
    assert metric._novor_match(["[UNIMOD:1]", "P", "E", "K"], ["[UNIMOD:1]", "P", "E", "K"]) == 4
    # A different N-terminal mass voids only the N-terminal token.
    assert metric._novor_match(_FUSED_TOKENS, ["[UNIMOD:1]", *_FUSED_TOKENS[1:]]) == len(_FUSED_TOKENS) - 1
    assert metric._novor_match(_FUSED_TOKENS, _FUSED_TOKENS[1:]) == len(_FUSED_TOKENS) - 1


def test_mid_sequence_terminal_modifications_are_scored_by_mass(extended_residue_set: Any) -> None:
    """Misplaced N-terminal tokens in a prediction tokenize and score without raising."""
    metric = Metrics(extended_residue_set)
    target = "[UNIMOD:1][UNIMOD:385]-GGK"
    pred = "G, [UNIMOD:1], [UNIMOD:385], G, K"

    assert metric._get_peptide_matches([target], [pred]) == [False]
    aa_prec, aa_recall, pep_recall, pep_precision = metric.compute_precision_recall([target], [pred])
    assert pep_recall == 0.0
    assert 0.0 <= aa_recall <= 1.0
    assert 0.0 <= aa_prec <= 1.0
    status, _ = metric.matches_precursor(pred, prec_mz=extended_residue_set.get_sequence_mass(target, charge=2), prec_charge=2)
    assert status is True


@pytest.mark.parametrize(
    ("target", "pred", "expected"),
    [
        # Identical.
        ("PEPTIDEK", "PEPTIDEK", 8),
        # One substitution, at either end or in the middle.
        ("PEPTIDEK", "GEPTIDEK", 7),
        ("PEPTIDEK", "PEPTIDEG", 7),
        ("PEPTIDEK", "PEPWIDEK", 7),
        # A missing or extra residue.
        ("PEPTIDEK", "PEPTDEK", 7),
        ("PEPTIDEK", "PEPTIIDEK", 8),
        # Mass-equivalent spellings: I/L, GG vs N, and the N-terminal composite.
        ("PEPTIDEK", "PEPTLDEK", 8),
        ("PEPNK", "PEPGGK", 4),
        ("[UNIMOD:5][UNIMOD:385]-PEPK", "[UNIMOD:5], [UNIMOD:385], P, E, P, K", 5),
        ("[UNIMOD:5][UNIMOD:385]-PEPK", "[UNIMOD:385][UNIMOD:5]-PEPK", 5),
        # Two errors of different mass: the residues between them align from neither end.
        ("PEPTIDEK", "GEPTIDEG", 0),
        ("PEPTIDEK", "PEPTIDEKR", 8),
        # Nothing in common.
        ("PEPK", "WWW", 0),
        ("PEPK", "", 0),
    ],
)
def test_novor_match_prefix_and_suffix(extended_residue_set: Any, target: str, pred: str, expected: int) -> None:
    """Residues match from both termini, so one error costs only the residues it touches."""
    metric = Metrics(extended_residue_set)
    a, b = metric._split_peptide(target), metric._split_peptide(pred)
    assert metric._novor_match(a, b) == expected
    assert metric._novor_match(b, a) == expected


def test_novor_match_bounds(extended_residue_set: Any) -> None:
    """Matches never exceed either length, and only identical peptides match in full."""
    rng = np.random.default_rng(0)
    alphabet = ["G", "A", "S", "P", "V", "T", "L", "N", "D", "Q", "K", "E", "M", "H", "F", "R", "Y", "W", "[UNIMOD:1]"]
    metric = Metrics(extended_residue_set)
    for _ in range(500):
        a = list(rng.choice(alphabet, size=rng.integers(1, 12)))
        b = list(a)
        for _ in range(rng.integers(0, 3)):
            b[rng.integers(len(b))] = str(rng.choice(alphabet))
        n = metric._novor_match(a, b)
        assert 0 <= n <= min(len(a), len(b))
        assert n == metric._novor_match(b, a)
        masses_equal = all(
            metric._within(
                extended_residue_set.get_mass(x) - extended_residue_set.get_mass(y),
                extended_residue_set.get_mass(y),
                metric.ind_mass_threshold,
                metric.ind_mass_units,
            )
            for x, y in zip(a, b, strict=True)
        )
        assert (n == len(a)) == masses_equal


def test_peptide_matches_unchanged_by_suffix_matching(residue_set: Any, instanovo_config: DictConfig, instanovo_output: pl.DataFrame) -> None:
    """Suffix matching adds residue credit but never turns a peptide miss into a match."""
    metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"])
    prefix_metric = Metrics(residue_set, instanovo_config.model["isotope_error_range"], prefix_only=True)
    # Rows without a prediction (NaN) have nothing to match.
    pairs = [(t, p) for t, p in zip(instanovo_output["targets"], instanovo_output["preds"], strict=True) if isinstance(t, str) and isinstance(p, str)]
    assert pairs
    for targ, pred in zip(metric._split_sequences([t for t, _ in pairs]), metric._split_sequences([p for _, p in pairs]), strict=True):
        prefix_only = prefix_metric._novor_match(targ, pred)
        n = metric._novor_match(targ, pred)
        assert n >= prefix_only
        assert (len(pred) == len(targ) == n) == (len(pred) == len(targ) == prefix_only)


def _v1_2_novor_match(metric: Metrics, a: list[str], b: list[str]) -> int:
    """The N-terminal-only matching of v1.2.0 and before, kept as the reference `prefix_only` must reproduce."""
    mass_a = [metric.residue_set.get_mass(x) for x in a]
    mass_b = [metric.residue_set.get_mass(x) for x in b]
    n, i, j = 0, 0, 0
    cum_a, cum_b = np.cumsum(mass_a), np.cumsum(mass_b)
    while i < len(mass_a) and j < len(mass_b):
        if abs(cum_a[i] - cum_b[j]) < metric.cum_mass_threshold:
            n += int(abs(mass_a[i] - mass_b[j]) < metric.ind_mass_threshold)
            i, j = i + 1, j + 1
        elif cum_b[j] > cum_a[i]:
            i += 1
        else:
            j += 1
    return n


_ALPHABET = ["G", "A", "S", "P", "V", "T", "L", "N", "D", "Q", "K", "E", "M", "H", "F", "R", "Y", "W"]


@pytest.mark.parametrize(
    ("target", "pred", "expected"),
    [
        ("PEPTIDEK", "KPEPTIDEK", 8),  # an extra residue at the N-terminus
        ("ATYNDK", "WTYNDK", 5),  # a substitution at the N-terminus
    ],
)
def test_novor_match_scans_back_to_the_first_mismatch(extended_residue_set: Any, target: str, pred: str, expected: int) -> None:
    """The C-terminal pass reaches back to the first mismatch, not just past the last alignment."""
    metric = Metrics(extended_residue_set)
    assert metric._novor_match(list(target), list(pred)) == expected
    assert metric._novor_match(list(pred), list(target)) == expected


def test_a_single_substitution_costs_exactly_one_residue(extended_residue_set: Any) -> None:
    """Substituting one residue for one of a different mass leaves every other residue matched."""
    rng = np.random.default_rng(1)
    metric = Metrics(extended_residue_set)
    for _ in range(2000):
        peptide = list(rng.choice(_ALPHABET, size=rng.integers(2, 25)))
        mutated = list(peptide)
        position = int(rng.integers(len(peptide)))
        mass = extended_residue_set.get_mass(peptide[position])
        mutated[position] = str(rng.choice([x for x in _ALPHABET if abs(extended_residue_set.get_mass(x) - mass) > metric.ind_mass_threshold]))
        assert metric._novor_match(peptide, mutated) == len(peptide) - 1, (peptide, mutated)


def test_prefix_only_reproduces_v1_2(extended_residue_set: Any) -> None:
    """`prefix_only=True` with v1.2.0's 0.1 Da threshold gives the residue counts of v1.2.0 and before."""
    rng = np.random.default_rng(2)
    metric = _absolute_metrics(extended_residue_set)
    metric.prefix_only = True
    for _ in range(1000):
        a = list(rng.choice(_ALPHABET, size=rng.integers(1, 20)))
        b = list(a)
        for _ in range(rng.integers(0, 4)):
            edit = rng.integers(3)
            position = int(rng.integers(len(b) + 1))
            if edit == 0 and b:
                b[min(position, len(b) - 1)] = str(rng.choice(_ALPHABET))
            elif edit == 1:
                b.insert(position, str(rng.choice(_ALPHABET)))
            elif len(b) > 1:
                del b[min(position, len(b) - 1)]
        assert metric._novor_match(a, b) == _v1_2_novor_match(metric, a, b), (a, b)


@pytest.mark.parametrize(
    ("target", "pred", "expected"),
    [
        # A substitution by a residue of a different mass.
        ("PEPTIDEK", "PEPWIDEK", {("P", "P"): 2, ("E", "E"): 2, ("T", "W"): 1, ("I", "I"): 1, ("D", "D"): 1, ("K", "K"): 1}),
        # I and L are counted under their own names.
        ("PEPTIDEK", "PEPTLDEK", {("P", "P"): 2, ("E", "E"): 2, ("T", "T"): 1, ("I", "L"): 1, ("D", "D"): 1, ("K", "K"): 1}),
        # Swaps of the same mass are counted by name too.
        ("PEPKA", "PEPQA", {("P", "P"): 2, ("E", "E"): 1, ("K", "Q"): 1, ("A", "A"): 1}),
        ("PEPFK", "PEPM[UNIMOD:35]K", {("P", "P"): 2, ("E", "E"): 1, ("F", "M[UNIMOD:35]"): 1, ("K", "K"): 1}),
        # An insertion and a deletion.
        ("PEPTIDEK", "PEPTWIDEK", {("P", "P"): 2, ("E", "E"): 2, ("T", "T"): 1, ("-", "W"): 1, ("I", "I"): 1, ("D", "D"): 1, ("K", "K"): 1}),
        ("PEPTIDEK", "PEPTDEK", {("P", "P"): 2, ("E", "E"): 2, ("T", "T"): 1, ("I", "-"): 1, ("D", "D"): 1, ("K", "K"): 1}),
        # N-terminal modifications swapped for one another, of a different mass and of the same mass.
        ("[UNIMOD:1]-PEPK", "[UNIMOD:5]-PEPK", {("[UNIMOD:1]", "[UNIMOD:5]"): 1, ("P", "P"): 2, ("E", "E"): 1, ("K", "K"): 1}),
        (
            "[UNIMOD:5][UNIMOD:385]-PEPK",
            "[UNIMOD:254]-PEPK",
            {("[UNIMOD:5][UNIMOD:385]", "[UNIMOD:254]"): 1, ("P", "P"): 2, ("E", "E"): 1, ("K", "K"): 1},
        ),
        # A missing N-terminal modification is a deletion.
        ("[UNIMOD:1]-PEPK", "PEPK", {("[UNIMOD:1]", "-"): 1, ("P", "P"): 2, ("E", "E"): 1, ("K", "K"): 1}),
        # Nothing predicted.
        ("PEPK", "", {("P", "-"): 2, ("E", "-"): 1, ("K", "-"): 1}),
    ],
)
def test_residue_substitutions(extended_residue_set: Any, target: str, pred: str, expected: dict[tuple[str, str], int]) -> None:
    """Aligned residues are counted by name, unpaired ones as insertions and deletions."""
    metric = Metrics(extended_residue_set)
    assert dict(metric.residue_substitutions([target], [pred])) == expected


def test_residue_substitutions_without_a_prediction(extended_residue_set: Any) -> None:
    """A missing prediction counts as an empty one, and the counts add up over peptides."""
    metric = Metrics(extended_residue_set)
    counts = metric.residue_substitutions(["PEK", "PEK"], [None, ["P", "E", "K"]])
    assert dict(counts) == {("P", "-"): 1, ("E", "-"): 1, ("K", "-"): 1, ("P", "P"): 1, ("E", "E"): 1, ("K", "K"): 1}


def _matches(metric: Metrics, residue_set: ResidueSet, target: str, predicted: str) -> bool:
    """Whether two residues match under the metric's per-residue tolerance."""
    mass = residue_set.get_mass(predicted)
    return metric._within(residue_set.get_mass(target) - mass, mass, metric.ind_mass_threshold, metric.ind_mass_units)


@pytest.mark.parametrize(
    ("target", "pred", "expected"),
    [
        # N has the mass of GG: the block is one pair and an insertion, not N counted twice.
        ("AN", "AGG", {("A", "A"): 1, ("N", "G"): 1, ("-", "G"): 1}),
        ("PENTNDE", "PEGGTGGDE", {("P", "P"): 1, ("E", "E"): 2, ("N", "G"): 2, ("-", "G"): 2, ("T", "T"): 1, ("D", "D"): 1}),
        ("AGG", "AN", {("A", "A"): 1, ("G", "N"): 1, ("G", "-"): 1}),
    ],
)
def test_residue_substitutions_count_each_residue_once_in_unequal_blocks(
    extended_residue_set: Any, target: str, pred: str, expected: dict[tuple[str, str], int]
) -> None:
    """Both alignment walks can close a block on the same residue, the table still counts it once."""
    assert dict(Metrics(extended_residue_set).residue_substitutions([target], [pred])) == expected


def test_residue_substitutions_agree_with_the_match_count(extended_residue_set: Any) -> None:
    """The pairs of matching residues are exactly the matches `_novor_match` counts, each residue once."""
    rng = np.random.default_rng(3)
    alphabet = [*_ALPHABET, "I", "M[UNIMOD:35]", "[UNIMOD:1]", "[UNIMOD:5]"]
    for metric in (Metrics(extended_residue_set), Metrics(extended_residue_set, prefix_only=True)):
        targets, predictions = [], []
        for _ in range(1000):
            a = list(rng.choice(alphabet, size=rng.integers(1, 20)))
            b = list(a)
            for _ in range(rng.integers(0, 4)):
                edit = rng.integers(4)
                position = int(rng.integers(len(b) + 1))
                if edit == 0 and b:
                    b[min(position, len(b) - 1)] = str(rng.choice(alphabet))
                elif edit == 1:
                    b.insert(position, str(rng.choice(alphabet)))
                elif edit == 2 and b:
                    # A repeated residue, which both walks can reach.
                    b.insert(position, b[min(position, len(b) - 1)])
                elif len(b) > 1:
                    del b[min(position, len(b) - 1)]
            targets.append(a)
            predictions.append(b)
            counts = metric.residue_substitutions([a], [b])
            matching = sum(n for (t, p), n in counts.items() if "-" not in (t, p) and _matches(metric, extended_residue_set, t, p))
            assert matching == metric._novor_match(a, b), (a, b)
            # Every target and every predicted residue is counted exactly once.
            assert sum(n for (t, _), n in counts.items() if t != "-") == len(a), (a, b)
            assert sum(n for (_, p), n in counts.items() if p != "-") == len(b), (a, b)
            assert metric._novor_match(a, b) <= min(len(a), len(b)), (a, b)

        counts = metric.residue_substitutions(targets, predictions)
        matching = sum(n for (t, p), n in counts.items() if "-" not in (t, p) and _matches(metric, extended_residue_set, t, p))
        _, aa_recall, _, _ = metric.compute_precision_recall(targets, predictions)
        assert matching == round(aa_recall * sum(len(t) for t in targets))


def test_a_residue_both_walks_reach_matches_once() -> None:
    """A repeated residue next to an error: both walks match the target C, which counts once."""
    metric = Metrics(ResidueSet(residue_masses("S", "N", "G", "M", "T", "C", "F")))
    target, prediction = list("SNMTCF"), list("SGGMTCCF")
    matched = [pair for pair in metric._align(target, prediction) if pair[2]]

    # The walks match the target C (index 4) twice, with predicted C at 5 and at 6.
    assert [(i, j) for i, j, _ in matched if i == 4] == [(4, 5), (4, 6)]
    assert metric._novor_match(target, prediction) == 5
    counts = metric.residue_substitutions([target], [prediction])
    assert counts[("C", "C")] == 1
    assert counts[("-", "C")] == 1


_TABLE_TARGETS = ["PEPTIDEK", "PEPTIDEK", "PEPKA", "PEK"]
_TABLE_PREDICTIONS = ["PEPTLDEK", "PEPTDEK", "PEPQA", "PEK"]
_TABLE_GROUPS = ["human", "human", "yeast", "no_group"]


def _group_counts(table: pl.DataFrame, group: str) -> dict[tuple[str, str], int]:
    return {(t, p): c for g, t, p, c in table.iter_rows() if g == group}


def test_substitution_table_per_group_and_overall(extended_residue_set: ResidueSet) -> None:
    """Each named group gets its own counts, and `all` counts every prediction, `no_group` included."""
    table = Metrics(extended_residue_set).substitution_table(_TABLE_TARGETS, _TABLE_PREDICTIONS, _TABLE_GROUPS)

    assert table.columns == ["group", "target", "predicted", "count"]
    assert set(table["group"]) == {"all", "human", "yeast"}
    assert _group_counts(table, "human") == {("P", "P"): 4, ("E", "E"): 4, ("T", "T"): 2, ("I", "L"): 1, ("I", "-"): 1, ("D", "D"): 2, ("K", "K"): 2}
    assert _group_counts(table, "yeast") == {("P", "P"): 2, ("E", "E"): 1, ("K", "Q"): 1, ("A", "A"): 1}
    assert _group_counts(table, "all") == {
        ("P", "P"): 7,
        ("E", "E"): 6,
        ("T", "T"): 2,
        ("I", "L"): 1,
        ("I", "-"): 1,
        ("D", "D"): 2,
        ("K", "K"): 3,
        ("K", "Q"): 1,
        ("A", "A"): 1,
    }


def test_substitution_table_without_groups_or_peptides(extended_residue_set: ResidueSet) -> None:
    """Without groups there is only `all`, with no peptides the table is empty but typed."""
    metrics = Metrics(extended_residue_set)
    assert set(metrics.substitution_table(_TABLE_TARGETS, _TABLE_PREDICTIONS)["group"]) == {"all"}
    empty = metrics.substitution_table([], [])
    assert empty.is_empty()
    assert empty.schema == pl.Schema({"group": pl.String, "target": pl.String, "predicted": pl.String, "count": pl.Int64})
    assert residue_precision_recall(empty).is_empty()
    assert confusion_rates(empty) == {}


def test_residue_precision_recall(extended_residue_set: ResidueSet) -> None:
    """Precision and recall per residue count only identical tokens as correct."""
    table = Metrics(extended_residue_set).substitution_table(_TABLE_TARGETS, _TABLE_PREDICTIONS, _TABLE_GROUPS)
    scores = {row["residue"]: row for row in residue_precision_recall(table).filter(pl.col("group") == "all").iter_rows(named=True)}

    # Two target I: one predicted as L, one missed. No I predicted.
    assert scores["I"] == {"group": "all", "residue": "I", "n_target": 2, "n_predicted": 0, "n_correct": 0, "precision": None, "recall": 0.0}
    # One L predicted, none in a target.
    assert (scores["L"]["n_predicted"], scores["L"]["precision"], scores["L"]["recall"]) == (1, 0.0, None)
    assert scores["K"]["recall"] == pytest.approx(3 / 4)
    assert scores["K"]["precision"] == 1.0
    assert scores["Q"]["precision"] == 0.0


def test_confusion_rates(extended_residue_set: ResidueSet) -> None:
    """The tracked rates are fractions of the target residue, reported only where it occurs."""
    table = Metrics(extended_residue_set).substitution_table(_TABLE_TARGETS, _TABLE_PREDICTIONS, _TABLE_GROUPS)
    # No target L or Q, so no L-to-I or Q-to-K rate.
    assert confusion_rates(table) == {"i_to_l": 0.5, "k_to_q": 0.25}
    assert confusion_rates(table, "yeast") == {"k_to_q": 1.0}


@pytest.mark.parametrize(
    ("result_file_path", "expected"),
    [("results.csv", "results_residue_substitutions.csv"), ("s3://bucket/run/results.csv", "s3://bucket/run/results_residue_substitutions.csv")],
)
def test_substitution_table_path(result_file_path: str, expected: str) -> None:
    """The table sits beside the results file."""
    assert substitution_table_path(result_file_path) == expected


class TestRecallAgainstTraining:
    """Training residue counts, and each residue's recall against them."""

    def test_training_counts(self, extended_residue_set: ResidueSet) -> None:
        """Spectra and peptides per residue: a repeat counts once, remapped tokens count, unknown ones don't."""
        residue_set = ResidueSet(residue_masses=extended_residue_set.residue_masses, residue_remapping={"M(+15.99)": "M[UNIMOD:35]"})
        sequence_counts = pl.DataFrame({"sequence": ["PEPPK", "M(+15.99)PEK", "AXK"], "count": [3, 2, 5]})
        counts = {row[0]: row[1:] for row in residue_training_counts(sequence_counts, residue_set).iter_rows()}
        assert counts["P"] == (5, 2)
        assert counts["K"] == (10, 3)
        assert counts["M[UNIMOD:35]"] == (2, 1)
        assert "M(+15.99)" not in counts
        assert "X" not in counts

    def test_fit_recovers_a_logistic_trend(self) -> None:
        """Exact proportions from a known curve give its coefficients back."""
        log_spectra = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        trials = np.full(6, 10_000.0)
        successes = trials / (1 + np.exp(-(-2.0 + 0.5 * log_spectra)))
        fit = fit_recall_trend(log_spectra, successes, trials)
        assert fit is not None
        assert fit[0] == pytest.approx(-2.0, abs=1e-6)
        assert fit[1] == pytest.approx(0.5, abs=1e-6)
        assert fit_recall_trend(np.array([3.0, 3.0]), np.array([1.0, 2.0]), np.array([4.0, 4.0])) is None

    @staticmethod
    def _tables() -> tuple[pl.DataFrame, pl.DataFrame]:
        residues = ["A", "B", "C", "D", "E", "F", "G"]
        spectra = [10**3, 10**4, 10**5, 10**6, 10**7, 10**5, 10**6]
        sites = [1000, 1000, 1000, 1000, 1000, 1000, 5]
        recall = [0.5, 0.6, 0.7, 0.8, 0.9, 0.2, 0.0]
        precision_recall = pl.DataFrame(
            {
                "group": [OVERALL_GROUP] * 7,
                "residue": residues,
                "n_target": sites,
                "n_correct": [round(s * r) for s, r in zip(sites, recall, strict=True)],
                "recall": recall,
            }
        )
        counts = pl.DataFrame({"residue": residues, "spectra": spectra, "peptides": [s // 10 for s in spectra]})
        return precision_recall, counts

    def test_positions_against_the_trend(self) -> None:
        """A residue far below the trend is `below`, one with too few sites has no position."""
        table = recall_against_training(*self._tables())
        position = dict(table.select("residue", "position").iter_rows())
        assert position["F"] == "below"
        assert position["G"] is None
        assert table.filter(pl.col("residue") == "F")["trend"].item() > 0.6

    def test_summary(self) -> None:
        """The summary counts residues with enough sites and gives their rank correlation."""
        summary = recall_training_summary(recall_against_training(*self._tables()))
        assert summary["residues"] == 6
        assert summary["below_trend"] >= 1
        assert 0 < summary["spearman"] < 1

    def test_summary_without_enough_residues_has_no_spearman(self) -> None:
        """With fewer than three residues there is no correlation to report."""
        precision_recall, counts = self._tables()
        summary = recall_training_summary(recall_against_training(precision_recall.head(2), counts))
        assert "spearman" not in summary
        assert summary["residues"] == 2


def test_settings_name_the_matching_rule(residue_set: Any) -> None:
    """The settings say how residues were matched, so a number can be compared with one scored the same way."""
    assert Metrics(residue_set).settings() == {
        "metrics.matching": "mass, both ends",
        "metrics.ind_mass_threshold": 20.0,
        "metrics.ind_mass_units": "ppm",
        "metrics.cum_mass_threshold": 0.5,
        "metrics.cum_mass_units": "da",
        "metrics.prefix_only": False,
        "metrics.il_equal": True,
    }
    assert Metrics(residue_set, prefix_only=True).settings()["metrics.matching"] == "mass, N-terminus only"


@pytest.mark.parametrize(("value", "expected"), [(None, []), (0, []), (0.05, [0.05]), ([0.01, 0.05], [0.01, 0.05])])
def test_fdr_levels(value: Any, expected: list[float]) -> None:
    """`filter_fdr_threshold` can be unset, one FDR or a list."""
    assert fdr_levels(value) == expected


def test_precision_at_coverage() -> None:
    """The first threshold that keeps at least the coverage, NaN when the curve never gets there."""
    # Four spectra, three predicted: right (0.9), right (0.8), wrong (0.7).
    curve = precision_coverage_curve([0.9, 0.8, 0.7], [1, 1, 1], [1, 1, 0], 4)

    result = precision_at_coverage(curve, [0.25, 0.5, 0.75, 0.9])

    assert result["pep_prec_at_0.25_coverage"] == 1.0
    assert result["pep_prec_at_0.50_coverage"] == 1.0
    assert result["pep_prec_at_0.75_coverage"] == pytest.approx(2 / 3)
    assert np.isnan(result["pep_prec_at_0.90_coverage"])


# Copied from instanovo/configs/residues/default.yaml. `N[UNIMOD:7]` and `D` are the same
# number there, and `M[UNIMOD:35]` is 224 ppm from `F`, `K` 284 ppm from `Q`.
SWAPS = {
    "S": 87.032028,
    "I": 113.084064,
    "T": 101.04767,
    "D": 115.026943,
    "Y": 163.063329,
    "G": 57.021464,
    "P": 97.052764,
    "E": 129.042593,
    "F": 147.068414,
    "L": 113.084064,
    "Q": 128.058578,
    "V": 99.068414,
    "K": 128.094963,
    "N[UNIMOD:7]": 115.026943,
    "M[UNIMOD:35]": 147.035400,
    "M(ox)": 147.035400,
}


@pytest.fixture
def swap_residues() -> ResidueSet:
    """A residue set holding both halves of each near-isobaric pair."""
    return ResidueSet(SWAPS)


@pytest.mark.parametrize(("target", "prediction", "ppm_apart"), [("K", "Q", 284), ("F", "M(ox)", 224)])
def test_a_near_isobaric_swap_is_wrong_by_default(swap_residues: ResidueSet, target: str, prediction: str, ppm_apart: int) -> None:
    """K for Q and F for oxidised M are hundreds of ppm apart, so they are not matches.

    Both pairs fall inside a 0.1 Da window, which is why the default is relative: no
    instrument confuses two residues that far apart.
    """
    metric = Metrics(swap_residues)

    assert metric._novor_match([target], [prediction]) == 0
    measured = abs(SWAPS[target] - SWAPS[prediction]) / SWAPS[prediction] * 1e6
    assert measured == pytest.approx(ppm_apart, abs=1)


@pytest.mark.parametrize(("target", "prediction"), [("K", "Q"), ("F", "M(ox)")])
def test_the_absolute_setting_counts_the_swap_as_correct(swap_residues: ResidueSet, target: str, prediction: str) -> None:
    """The v1.2.0 setting, 0.1 Da per residue, is still reachable, for numbers comparable with v1.2.0."""
    metric = _absolute_metrics(swap_residues)

    assert metric._novor_match([target], [prediction]) == 1


def test_an_exact_residue_matches_under_either_setting(swap_residues: ResidueSet) -> None:
    """The control: tightening the window must not stop a correct residue counting."""
    assert Metrics(swap_residues)._novor_match(["K", "G"], ["K", "G"]) == 2
    assert _absolute_metrics(swap_residues)._novor_match(["K", "G"], ["K", "G"]) == 2
    assert _relative_metrics(swap_residues)._novor_match(["K", "G"], ["K", "G"]) == 2


def test_metrics_from_config_reads_the_matching_keys(swap_residues: ResidueSet) -> None:
    """The config section drives the thresholds, so a run can be switched from the CLI."""
    metric = metrics_from_config(
        swap_residues,
        {"residue_ind_mass_units": "da", "residue_ind_mass_threshold": 0.1, "residue_cum_mass_threshold": 0.5},
    )

    assert (metric.ind_mass_units, metric.ind_mass_threshold, metric.cum_mass_threshold) == ("da", 0.1, 0.5)
    assert metric._novor_match(["K"], ["Q"]) == 1


def test_metrics_from_config_falls_back_to_the_defaults(swap_residues: ResidueSet) -> None:
    """A config that declares none of the keys gets the defaults."""
    metric = metrics_from_config(swap_residues, {})

    assert (metric.ind_mass_units, metric.ind_mass_threshold) == ("ppm", 20.0)
    assert (metric.cum_mass_units, metric.cum_mass_threshold) == ("da", 0.5)


def test_an_unknown_unit_is_refused(swap_residues: ResidueSet) -> None:
    """A typo in the units must not silently fall back to one of them."""
    with pytest.raises(ValueError, match="ind_mass_units"):
        Metrics(swap_residues, ind_mass_units="ppmm")
    with pytest.raises(ValueError, match="cum_mass_units"):
        Metrics(swap_residues, cum_mass_units="daltons")


# The two predictions below are InstaNovo v1.2.2's on ProteoBench's de novo DDA-HCD benchmark
# (nine-species balanced). Its ground truth gives spectrum 752 as FVELTK/2 (Methanosarcina
# mazei), predicted with greedy search, and spectrum 105258 as SITDYGSPEEFLSQVN[UNIMOD:7]YLLGK/3
# (Vigna mungo), predicted with greedy search and refined with InstaNovo+.
def _absolute_metrics(residues: ResidueSet) -> Metrics:
    """Both thresholds absolute: 0.1 Da per residue, 0.5 Da cumulative, the setting of v1.2.0 and before."""
    return Metrics(residues, ind_mass_threshold=0.1, ind_mass_units="da", cum_mass_threshold=0.5, cum_mass_units="da")


def _relative_metrics(residues: ResidueSet) -> Metrics:
    """Both thresholds relative: 20 ppm per residue, 50 ppm cumulative."""
    return Metrics(residues, ind_mass_threshold=20.0, ind_mass_units="ppm", cum_mass_threshold=50.0, cum_mass_units="ppm")


def test_an_oxidised_methionine_read_as_phenylalanine_is_not_a_peptide_match(swap_residues: ResidueSet) -> None:
    """`FVELTK` read as `M[UNIMOD:35]VELTK`.

    The first residue is wrong by 224 ppm. At 0.1 Da every residue counts and the peptide is
    scored a perfect match. The default rejects that one residue and keeps the other five.

    Making the cumulative window relative as well costs four more when matching from the
    N-terminus only: the 0.033 Da the first residue is out by is 224 ppm of the running mass at
    that point, outside a 50 ppm window, so the walk does not treat the sequences as aligned again
    until the running mass has grown enough for the same absolute offset to fall back inside it,
    which on a six-residue peptide is the last residue. Those four residues are not wrong, they are
    never compared. Matching back from the C-terminus, the default, recovers them.
    """
    truth, prediction = ["F", "V", "E", "L", "T", "K"], ["M[UNIMOD:35]", "V", "E", "L", "T", "K"]

    assert Metrics(swap_residues)._novor_match(truth, prediction) == 5
    assert _absolute_metrics(swap_residues)._novor_match(truth, prediction) == 6
    relative = _relative_metrics(swap_residues)
    assert relative._novor_match(truth, prediction) == 5
    relative.prefix_only = True
    assert relative._novor_match(truth, prediction) == 1


def test_a_lysine_read_for_a_glutamine_costs_one_residue_and_the_peptide(swap_residues: ResidueSet) -> None:
    """`SITDYGSPEEFLSQVN[UNIMOD:7]YLLGK` read as `SITDYGSPEEFLSKVDYLLGK`.

    Two substitutions, and the default has to treat them differently. K for Q is 284 ppm
    and is wrong. D for N[UNIMOD:7] is a deamidated asparagine, which has exactly the mass
    of an aspartate in `default.yaml`, so no tolerance can separate them and it must still
    count.

    The alignment survives the swap, so only the one residue is lost. At 0.1 Da both
    substitutions count and the peptide is scored a perfect match.
    """
    truth = ["S", "I", "T", "D", "Y", "G", "S", "P", "E", "E", "F", "L", "S", "Q", "V", "N[UNIMOD:7]", "Y", "L", "L", "G", "K"]
    prediction = ["S", "I", "T", "D", "Y", "G", "S", "P", "E", "E", "F", "L", "S", "K", "V", "D", "Y", "L", "L", "G", "K"]

    assert len(truth) == len(prediction) == 21
    assert Metrics(swap_residues)._novor_match(truth, prediction) == 20
    assert _absolute_metrics(swap_residues)._novor_match(truth, prediction) == 21


def test_a_deamidated_asparagine_and_an_aspartate_are_one_mass(swap_residues: ResidueSet) -> None:
    """The control for the test above: that substitution is not a tolerance question.

    If this ever stops holding, the test above is measuring something else.
    """
    assert swap_residues.get_mass("N[UNIMOD:7]") == swap_residues.get_mass("D")
    assert Metrics(swap_residues)._novor_match(["N[UNIMOD:7]"], ["D"]) == 1

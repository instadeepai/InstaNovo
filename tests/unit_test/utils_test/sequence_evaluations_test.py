from __future__ import annotations

import math

import pytest

from instanovo.utils.extra_evaluations import registered_evaluations
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet
from instanovo.utils.sequence_evaluations import canonical_token, identity_evaluation, identity_metrics, per_peptide_evaluation, ptm_evaluation


def _tokens(metric: Metrics, peptides: list[str]) -> list[list[str]]:
    return [metric._split_peptide(p) if p else [] for p in peptides]


@pytest.mark.parametrize(
    ("token", "il_equal", "deamidation_equal", "expected"),
    [
        ("I", True, False, "L"),
        ("I", False, False, "I"),
        ("N[UNIMOD:7]", False, True, "D"),
        ("Q[UNIMOD:7]", True, True, "E"),
        ("M[UNIMOD:35]", True, True, "M[UNIMOD:35]"),
    ],
)
def test_canonical_token(token: str, il_equal: bool, deamidation_equal: bool, expected: str) -> None:
    """I/L and deamidation are only merged when asked."""
    assert canonical_token(token, il_equal, deamidation_equal) == expected


@pytest.mark.parametrize(
    ("target", "prediction", "strict", "il"),
    [
        ("PEPTIDEK", "PEPTIDEK", 1.0, 1.0),
        ("PEPTIDEK", "PEPTLDEK", 0.0, 1.0),  # I for L: a mass match, an identity mismatch unless I = L
        ("PEPTIDEK", "PEPTIDEQ", 0.0, 0.0),  # K for Q: 0.036 Da apart, never the same residue
    ],
)
def test_peptide_identity(extended_residue_set: ResidueSet, target: str, prediction: str, strict: float, il: float) -> None:
    """A peptide matches only when every residue is the target's, with I = L in the `il` variant."""
    metric = Metrics(extended_residue_set)
    targets, predictions = _tokens(metric, [target]), _tokens(metric, [prediction])

    assert identity_metrics(targets, predictions, extended_residue_set, il_equal=False)["pep_recall"] == strict
    assert identity_metrics(targets, predictions, extended_residue_set, il_equal=True)["pep_recall"] == il


def test_identical_masses_match_by_mass_at_any_tolerance(extended_residue_set: ResidueSet) -> None:
    """I/L and deamidated N/D have identical masses, so no mass tolerance tells them apart, identity does."""
    metric = Metrics(extended_residue_set)
    targets = _tokens(metric, ["PEPTIDEK", "PEPN[UNIMOD:7]K"])
    predictions = _tokens(metric, ["PEPTLDEK", "PEPDK"])

    assert metric.compute_precision_recall(targets, predictions)[2] == 1.0
    assert identity_metrics(targets, predictions, extended_residue_set, il_equal=False)["pep_recall"] == 0.0


def test_deamidation_switch(extended_residue_set: ResidueSet) -> None:
    """Deamidated N against D is the same mass, it only counts as the same residue with the switch."""
    metric = Metrics(extended_residue_set)
    targets, predictions = _tokens(metric, ["PEPN[UNIMOD:7]K"]), _tokens(metric, ["PEPDK"])

    assert identity_metrics(targets, predictions, extended_residue_set, il_equal=True)["pep_recall"] == 0.0
    assert identity_metrics(targets, predictions, extended_residue_set, il_equal=True, deamidation_equal=True)["pep_recall"] == 1.0


def test_residues_align_from_both_ends(extended_residue_set: ResidueSet) -> None:
    """An inserted residue costs only itself, as in the mass-based alignment."""
    metric = Metrics(extended_residue_set)
    targets, predictions = _tokens(metric, ["PEPTIDEK"]), _tokens(metric, ["PEPGTIDEK"])

    result = identity_metrics(targets, predictions, extended_residue_set, il_equal=False)

    assert result["aa_recall"] == pytest.approx(8 / 8)
    assert result["aa_prec"] == pytest.approx(8 / 9)
    assert result["pep_recall"] == 0.0


def test_denominators_and_no_prediction(extended_residue_set: ResidueSet) -> None:
    """Recall counts every spectrum, precision only those with a prediction, and is NaN without one."""
    metric = Metrics(extended_residue_set)
    targets = _tokens(metric, ["PEPTIDEK", "PEPTIDEK"])

    result = identity_metrics(targets, _tokens(metric, ["PEPTIDEK", ""]), extended_residue_set, il_equal=True)
    assert result["pep_recall"] == 0.5
    assert result["pep_prec"] == 1.0

    result = identity_metrics(targets, [[], []], extended_residue_set, il_equal=True)
    assert result["pep_recall"] == 0.0
    assert math.isnan(result["pep_prec"])


def test_identity_evaluation_scalars(extended_residue_set: ResidueSet) -> None:
    """The evaluation reports the strict and I = L variants, and leaves out an undefined precision."""
    metric = Metrics(extended_residue_set)
    targets = _tokens(metric, ["PEPTIDEK"])

    scalars = identity_evaluation(targets, _tokens(metric, ["PEPTLDEK"]), extended_residue_set, validation=False).scalars
    assert scalars["pep_recall_strict"] == 0.0
    assert scalars["pep_recall_il"] == 1.0
    assert {"pep_prec_il", "aa_recall_strict", "aa_prec_il"} <= set(scalars)
    result = identity_evaluation(targets, _tokens(metric, ["PEPTLDEK"]), extended_residue_set, validation=False)
    # MLflow gets the two peptide recalls as metrics, the table holds every value.
    assert result.logged == frozenset({"pep_recall_strict", "pep_recall_il"})
    assert result.table is not None and set(result.table.columns) == set(result.scalars)

    scalars = identity_evaluation(targets, [[]], extended_residue_set, validation=False).scalars
    assert "pep_prec_il" not in scalars and scalars["pep_recall_il"] == 0.0


def test_identity_evaluation_is_registered() -> None:
    """It runs in every prediction run and validation, as `identity`."""
    assert registered_evaluations()["identity"] is identity_evaluation


def test_per_peptide_recall_counts_each_peptide_once(extended_residue_set: ResidueSet) -> None:
    """Nine spectra of one peptide, all right, and one spectrum of another, wrong.

    `pep_recall` is 9/10, per peptide it is (1 + 0) / 2, and one peptide holds 90% of the spectra.
    """
    metric = Metrics(extended_residue_set)
    targets = _tokens(metric, ["PEPTIDEK"] * 9 + ["ACDEFK"])
    predictions = _tokens(metric, ["PEPTIDEK"] * 9 + ["ACDEFR"])

    scalars = per_peptide_evaluation(targets, predictions, extended_residue_set, validation=False).scalars

    assert metric.compute_precision_recall(targets, predictions)[2] == pytest.approx(0.9)
    assert scalars["pep_recall_per_peptide"] == pytest.approx(0.5)
    assert scalars["n_peptides"] == 2
    assert scalars["top_peptide_share"] == pytest.approx(0.9)
    assert per_peptide_evaluation(targets, predictions, extended_residue_set, validation=False).logged == frozenset({"pep_recall_per_peptide"})


def test_per_peptide_recall_treats_i_and_l_as_one_peptide(extended_residue_set: ResidueSet) -> None:
    """Labels that differ only by I/L are the same peptide by mass, so they are grouped together."""
    metric = Metrics(extended_residue_set)
    targets = _tokens(metric, ["PEPTIDEK", "PEPTLDEK"])

    scalars = per_peptide_evaluation(targets, targets, extended_residue_set, validation=False).scalars

    assert scalars["n_peptides"] == 1
    assert scalars["pep_recall_per_peptide"] == 1.0


def test_per_peptide_evaluation_is_registered() -> None:
    """It runs in every prediction run and validation, as `per_peptide`."""
    assert registered_evaluations()["per_peptide"] is per_peptide_evaluation


def test_ptm_precision_and_recall(extended_residue_set: ResidueSet) -> None:
    """A modified residue counts when paired with the same residue and modification.

    Target 1 has one oxidation and one phosphorylation, the prediction gets the oxidation and puts
    the phosphate on T instead of S. Target 2's oxidation is missed (plain M predicted). The fixed
    carbamidomethylation of C is not counted.
    """
    metric = Metrics(extended_residue_set)
    targets = _tokens(metric, ["PEM[UNIMOD:35]S[UNIMOD:21]TK", "PEM[UNIMOD:35]C[UNIMOD:4]K"])
    predictions = _tokens(metric, ["PEM[UNIMOD:35]ST[UNIMOD:21]K", "PEMC[UNIMOD:4]K"])

    result = ptm_evaluation(targets, predictions, extended_residue_set, validation=False)

    assert result.scalars["ptm_recall"] == pytest.approx(1 / 3)
    assert result.scalars["ptm_prec"] == pytest.approx(1 / 2)
    assert result.table is not None
    rows = {row["token"]: row for row in result.table.to_dicts()}
    assert rows["M[UNIMOD:35]"]["n_target"] == 2 and rows["M[UNIMOD:35]"]["n_matched"] == 1
    assert rows["S[UNIMOD:21]"]["n_target"] == 1 and rows["S[UNIMOD:21]"]["n_matched"] == 0
    assert rows["T[UNIMOD:21]"]["n_target"] == 0 and rows["T[UNIMOD:21]"]["n_predicted"] == 1
    assert rows["S[UNIMOD:21]"]["modification"] == rows["T[UNIMOD:21]"]["modification"] == "UNIMOD:21"
    assert "C[UNIMOD:4]" not in rows


def test_ptm_table_keeps_one_modification_on_different_residues_apart(extended_residue_set: ResidueSet) -> None:
    """Oxidised M and hydroxyproline share UNIMOD:35 but get a row each, with the modification to pool them."""
    metric = Metrics(extended_residue_set)
    targets = _tokens(metric, ["PEM[UNIMOD:35]K", "P[UNIMOD:35]EGK"])
    predictions = _tokens(metric, ["PEM[UNIMOD:35]K", "PEGK"])

    result = ptm_evaluation(targets, predictions, extended_residue_set, validation=False)

    assert result.table is not None
    rows = {row["token"]: row for row in result.table.to_dicts()}
    assert rows["M[UNIMOD:35]"]["recall"] == 1.0
    assert rows["P[UNIMOD:35]"]["recall"] == 0.0
    assert {row["modification"] for row in rows.values()} == {"UNIMOD:35"}


def test_ptm_mass_equivalent_residue_is_not_a_ptm_match(extended_residue_set: ResidueSet) -> None:
    """F is 0.033 Da from oxidised M, within a 0.1 Da residue tolerance, the PTM metric never accepts it."""
    metric = Metrics(extended_residue_set)
    targets, predictions = _tokens(metric, ["PEM[UNIMOD:35]K"]), _tokens(metric, ["PEFK"])

    result = ptm_evaluation(targets, predictions, extended_residue_set, validation=False)
    assert result.scalars["ptm_recall"] == 0.0
    assert "ptm_prec" not in result.scalars


def test_remapped_labels_match_vocabulary_tokens(extended_residue_set: ResidueSet) -> None:
    """Labels tokenized in their own spelling, M(+15.99), match predictions of the vocabulary token, M[UNIMOD:35]."""
    residue_set = ResidueSet(residue_masses=extended_residue_set.residue_masses, residue_remapping={"M(+15.99)": "M[UNIMOD:35]"})
    targets = [residue_set.tokenize("PEM(+15.99)K"), residue_set.tokenize("PEM[UNIMOD:35]K")]
    predictions = [residue_set.tokenize("PEM[UNIMOD:35]K")] * 2
    assert targets[0] != predictions[0], "tokenize keeps the label's spelling"

    assert identity_metrics(targets, predictions, residue_set, il_equal=False)["pep_recall"] == 1
    ptm = ptm_evaluation(targets, predictions, residue_set, validation=False).scalars
    assert ptm["ptm_recall"] == ptm["ptm_prec"] == 1
    per_peptide = per_peptide_evaluation(targets, predictions, residue_set, validation=False).scalars
    assert per_peptide["n_peptides"] == 1
    assert per_peptide["pep_recall_per_peptide"] == 1


def test_remapped_labels_match_with_i_equal_to_l(extended_residue_set: ResidueSet) -> None:
    """Remapping and I = L combine: a label PEIM(+15.99)K matches a prediction PELM[UNIMOD:35]K only with il_equal."""
    residue_set = ResidueSet(residue_masses=extended_residue_set.residue_masses, residue_remapping={"M(+15.99)": "M[UNIMOD:35]"})
    targets = [residue_set.tokenize("PEIM(+15.99)K")]
    predictions = [residue_set.tokenize("PELM[UNIMOD:35]K")]
    assert identity_metrics(targets, predictions, residue_set, il_equal=True)["pep_recall"] == 1
    assert identity_metrics(targets, predictions, residue_set, il_equal=False)["pep_recall"] == 0


def test_ptm_evaluation_is_registered() -> None:
    """It runs in every prediction run and validation, as `ptm`."""
    assert registered_evaluations()["ptm"] is ptm_evaluation

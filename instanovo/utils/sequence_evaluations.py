"""Built-in extra evaluations: sequence identity, recall per distinct peptide, and modified residues.

`Metrics` matches residues by mass: a predicted residue matches when its mass is within the per-residue
tolerance of the target's. However tight the tolerance, residues of identical mass always match: I and
L, and deamidated N and Q against D and E. A loose tolerance (0.1 Da) also accepts K for Q (284 ppm)
and F for oxidised M (224 ppm), the default 20 ppm does not. Either way the mass rule answers "is the mass
right", not "is the residue right". The evaluations here use the same alignment
on cumulative mass, from both ends, but count a pair as matched only when the two tokens are the same
residue with the same modification. `per_peptide_evaluation` reports peptide recall with each
distinct target peptide counted once, and `ptm_evaluation` the precision and recall of modified
residues. Each is registered with `register_evaluation`, so prediction
runs and training validation log it overall and per group, like any extra evaluation.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

import polars as pl

from instanovo.utils.extra_evaluations import EvaluationResult, register_evaluation
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet

# ProteoBench's "exact" modes have the same two switches: I/L, and deamidation against D/E.
DEAMIDATED = {"N[UNIMOD:7]": "D", "Q[UNIMOD:7]": "E"}

# The identity scalars logged to MLflow as metrics: peptide recall, strict and with I = L. The residue
# values and the precisions are in the results and the evaluation's table.
IDENTITY_LOGGED = frozenset({"pep_recall_strict", "pep_recall_il"})

# The same tolerances `Metrics` uses to align two peptides on cumulative mass.
CUM_MASS_THRESHOLD_DA = 0.5


def canonical_token(token: str, il_equal: bool, deamidation_equal: bool) -> str:
    """A token as it is compared: I written as L, deamidated N and Q written as D and E, if asked.

    Args:
        token: A residue with its modification, such as `M[UNIMOD:35]`, or an N-terminal
            modification on its own.
        il_equal: Whether I and L are the same residue.
        deamidation_equal: Whether deamidated N and Q are the same residue as D and E.

    Returns:
        The token to compare.
    """
    if deamidation_equal and token in DEAMIDATED:
        token = DEAMIDATED[token]
    if il_equal and token.startswith("I"):
        token = "L" + token[1:]
    return token


def aligned_pairs(
    target: list[str], prediction: list[str], masses: list[float], predicted_masses: list[float], same: Callable[[str, str], bool]
) -> dict[int, tuple[int, int, bool]]:
    """Pair the residues of a target and a prediction on cumulative mass, as `Metrics` does.

    Residues are paired where the two cumulative masses agree within 0.5 Da, walking from the
    N-terminus and then, from the C-terminus, back to the first position the first walk did not
    match. A pair is matched when `same` says the two tokens are the same residue.

    Args:
        target: The target's tokens.
        prediction: The prediction's tokens.
        masses: The mass of each target token.
        predicted_masses: The mass of each predicted token.
        same: Whether two tokens are the same residue.

    Returns:
        For each paired position (the larger of the two indices, as in `Metrics`), the target index,
        the prediction index, and whether the pair is matched.
    """
    pairs: dict[int, tuple[int, int, bool]] = {}
    if not target or not prediction:
        return pairs

    def walk(i: int, j: int, step: int, stop: int) -> None:
        cum_t = cum_p = 0.0
        while stop <= i < len(target) and stop <= j < len(prediction):
            next_t, next_p = cum_t + masses[i], cum_p + predicted_masses[j]
            if abs(next_t - next_p) < CUM_MASS_THRESHOLD_DA:
                pairs[max(i, j)] = (i, j, same(target[i], prediction[j]))
                cum_t, cum_p, i, j = next_t, next_p, i + step, j + step
            elif next_p > next_t:
                cum_t, i = next_t, i + step
            else:
                cum_p, j = next_p, j + step

    walk(0, 0, 1, 0)
    length = max(len(target), len(prediction))
    first_unmatched = next((k for k in range(length) if not pairs.get(k, (0, 0, False))[2]), None)
    if first_unmatched is not None:
        walk(len(target) - 1, len(prediction) - 1, -1, first_unmatched)
    return pairs


def identity_matches(
    target: list[str], prediction: list[str], masses: list[float], predicted_masses: list[float], same: Callable[[str, str], bool]
) -> int:
    """Count the residues of a prediction that are the target's residues, aligned as in `aligned_pairs`.

    Args:
        target: The target's tokens.
        prediction: The prediction's tokens.
        masses: The mass of each target token.
        predicted_masses: The mass of each predicted token.
        same: Whether two tokens are the same residue.

    Returns:
        The number of matched residues.
    """
    return sum(matched for _, _, matched in aligned_pairs(target, prediction, masses, predicted_masses, same).values())


def _remapped(peptides: list[list[str]], residue_set: ResidueSet) -> list[list[str]]:
    """The peptides' tokens spelled as the vocabulary spells them, so a label's `M(+15.99)` matches a predicted `M[UNIMOD:35]`."""
    return [residue_set.remap(peptide) for peptide in peptides]


def identity_metrics(
    targets: list[list[str]],
    predictions: list[list[str]],
    residue_set: ResidueSet,
    il_equal: bool,
    deamidation_equal: bool = False,
) -> dict[str, float]:
    """Peptide and residue precision and recall when a residue must be the right residue.

    A peptide matches when it has as many tokens as its target and every one is the same residue.
    Recall divides by all spectra (or all target residues), precision by the spectra with a
    prediction (or all predicted residues), precision is NaN when nothing is predicted.

    Args:
        targets: The target peptides, as token lists.
        predictions: The predicted peptides, as token lists, empty for no prediction.
        residue_set: Gives each token's mass for the alignment.
        il_equal: Whether I and L count as the same residue.
        deamidation_equal: Whether deamidated N and Q count as D and E.

    Returns:
        `pep_recall`, `pep_prec`, `aa_recall` and `aa_prec`.
    """

    def same(a: str, b: str) -> bool:
        return canonical_token(a, il_equal, deamidation_equal) == canonical_token(b, il_equal, deamidation_equal)

    n_target_aa = n_predicted_aa = n_matched_aa = n_predicted = n_matched = 0
    for target, prediction in zip(_remapped(targets, residue_set), _remapped(predictions, residue_set), strict=True):
        n_target_aa += len(target)
        if not prediction:
            continue
        n_predicted += 1
        n_predicted_aa += len(prediction)
        n_match = identity_matches(
            target,
            prediction,
            [residue_set.get_mass(t) for t in target],
            [residue_set.get_mass(p) for p in prediction],
            same,
        )
        n_matched_aa += n_match
        n_matched += int(len(prediction) == len(target) == n_match)

    nan = float("nan")
    return {
        "pep_recall": n_matched / len(targets) if targets else nan,
        "pep_prec": n_matched / n_predicted if n_predicted else nan,
        "aa_recall": n_matched_aa / n_target_aa if n_target_aa else nan,
        "aa_prec": n_matched_aa / n_predicted_aa if n_predicted_aa else nan,
    }


def identity_evaluation(
    targets: list[list[str]],
    predictions: list[list[str]],
    residue_set: ResidueSet,
    *,
    validation: bool,
) -> EvaluationResult:
    """Sequence-identity precision and recall, strict and with I and L as one residue.

    Args:
        targets: The target peptides, as token lists.
        predictions: The predicted peptides, as token lists, empty for no prediction.
        residue_set: The residue set of the model that made the predictions.
        validation: Unused, the evaluation is as cheap as the mass-based metrics.

    Returns:
        `<metric>_strict` and `<metric>_il` for `pep_recall`, `pep_prec`, `aa_recall` and `aa_prec`,
        a precision is left out when nothing is predicted.
    """
    scalars: dict[str, float] = {}
    for suffix, il_equal in (("strict", False), ("il", True)):
        for name, value in identity_metrics(targets, predictions, residue_set, il_equal=il_equal).items():
            # An undefined value (precision with no prediction) is left out rather than logged as NaN.
            if not math.isnan(value):
                scalars[f"{name}_{suffix}"] = value
    # Two time series per group in MLflow, all eight values are in the results and in the table.
    return EvaluationResult(scalars=scalars, table=pl.DataFrame([scalars]), logged=IDENTITY_LOGGED)


def per_peptide_evaluation(
    targets: list[list[str]],
    predictions: list[list[str]],
    residue_set: ResidueSet,
    *,
    validation: bool,
) -> EvaluationResult:
    """Peptide recall with each distinct target peptide counted once.

    `pep_recall` counts spectra, so a peptide measured a thousand times weighs a thousand times more
    than one measured once, and a set dominated by a few repeated peptides moves with them. Here
    each distinct target gets the share of its spectra predicted correctly, by the same mass-based
    rule as `pep_recall`, and those shares are averaged.

    Args:
        targets: The target peptides, as token lists.
        predictions: The predicted peptides, as token lists, empty for no prediction.
        residue_set: The residue set of the model that made the predictions.
        validation: Unused, the evaluation is as cheap as the mass-based metrics.

    Returns:
        `pep_recall_per_peptide`, `n_peptides`, and `top_peptide_share`, the share of spectra held by
        the most frequent target peptide.
    """
    if not targets:
        return EvaluationResult(scalars={})
    matches = Metrics(residue_set)._get_peptide_matches(targets, predictions)
    by_peptide: dict[tuple[str, ...], list[bool]] = {}
    for target, matched in zip(_remapped(targets, residue_set), matches, strict=True):
        by_peptide.setdefault(tuple(canonical_token(t, il_equal=True, deamidation_equal=False) for t in target), []).append(matched)
    shares = [sum(hits) / len(hits) for hits in by_peptide.values()]
    scalars = {
        "pep_recall_per_peptide": sum(shares) / len(shares),
        "n_peptides": float(len(by_peptide)),
        "top_peptide_share": max(len(hits) for hits in by_peptide.values()) / len(targets),
    }
    # n_peptides and top_peptide_share describe the data, not the model, so they don't change during
    # training: they go into the results and the table, and only the recall is an MLflow metric.
    return EvaluationResult(scalars=scalars, table=pl.DataFrame([scalars]), logged=frozenset({"pep_recall_per_peptide"}))


# Fixed modifications are on every such residue, so counting them would inflate PTM metrics with
# residues the model gets for free.
FIXED_MODIFICATIONS = frozenset({"C[UNIMOD:4]"})
_UNIMOD = re.compile(r"UNIMOD:\d+")


def modification_of(token: str) -> str | None:
    """The modification a token carries (`UNIMOD:21`), or None for an unmodified or fixed one."""
    if token in FIXED_MODIFICATIONS:
        return None
    found = _UNIMOD.search(token)
    return found.group(0) if found else None


def ptm_evaluation(
    targets: list[list[str]],
    predictions: list[list[str]],
    residue_set: ResidueSet,
    *,
    validation: bool,
) -> EvaluationResult:
    """Precision and recall of modified residues, overall and per modified residue.

    Residues are aligned as in `identity_evaluation`, with I and L the same residue. A modified
    target residue is recovered when it is paired with the same residue carrying the same
    modification. Recall divides by the modified residues of the targets, precision by those of the
    predictions, N-terminal modifications count, the fixed carbamidomethylation of C does not.

    Args:
        targets: The target peptides, as token lists.
        predictions: The predicted peptides, as token lists, empty for no prediction.
        residue_set: The residue set of the model that made the predictions.
        validation: Unused, the evaluation is as cheap as the mass-based metrics.

    Returns:
        `ptm_recall` and `ptm_prec` (left out when there is nothing to divide by), and a table with
        one row per modified residue, the token: `token`, `modification`, `n_target`, `n_predicted`,
        `n_matched`, `recall` and `precision`. A modification on different residues (oxidised M and
        hydroxyproline) gets a row each, sum the rows of a `modification` to pool them.
    """

    def same(a: str, b: str) -> bool:
        return canonical_token(a, il_equal=True, deamidation_equal=False) == canonical_token(b, il_equal=True, deamidation_equal=False)

    n_target: dict[str, int] = {}
    n_predicted: dict[str, int] = {}
    n_matched: dict[str, int] = {}
    for target, prediction in zip(_remapped(targets, residue_set), _remapped(predictions, residue_set), strict=True):
        for token in target:
            if modification_of(token) is not None:
                n_target[token] = n_target.get(token, 0) + 1
        for token in prediction:
            if modification_of(token) is not None:
                n_predicted[token] = n_predicted.get(token, 0) + 1
        if not prediction:
            continue
        pairs = aligned_pairs(
            target,
            prediction,
            [residue_set.get_mass(t) for t in target],
            [residue_set.get_mass(p) for p in prediction],
            same,
        )
        for i, _, matched in pairs.values():
            if matched and modification_of(target[i]) is not None:
                n_matched[target[i]] = n_matched.get(target[i], 0) + 1

    matched_total = sum(n_matched.values())
    scalars: dict[str, float] = {}
    if n_target:
        scalars["ptm_recall"] = matched_total / sum(n_target.values())
    if n_predicted:
        scalars["ptm_prec"] = matched_total / sum(n_predicted.values())
    rows = [
        {
            "token": token,
            "modification": modification_of(token),
            "n_target": n_target.get(token, 0),
            "n_predicted": n_predicted.get(token, 0),
            "n_matched": n_matched.get(token, 0),
            "recall": n_matched.get(token, 0) / n_target[token] if n_target.get(token) else None,
            "precision": n_matched.get(token, 0) / n_predicted[token] if n_predicted.get(token) else None,
        }
        for token in sorted(set(n_target) | set(n_predicted))
    ]
    table = pl.DataFrame(
        rows,
        schema={
            "token": pl.String,
            "modification": pl.String,
            "n_target": pl.Int64,
            "n_predicted": pl.Int64,
            "n_matched": pl.Int64,
            "recall": pl.Float64,
            "precision": pl.Float64,
        },
    )
    return EvaluationResult(scalars=scalars, table=table if rows else None)


register_evaluation("identity", identity_evaluation)
register_evaluation("per_peptide", per_peptide_evaluation)
register_evaluation("ptm", ptm_evaluation)

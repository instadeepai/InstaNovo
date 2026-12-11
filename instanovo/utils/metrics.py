from __future__ import annotations

import itertools
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from rapidfuzz.distance import Levenshtein

from instanovo.constants import CARBON_MASS_DELTA
from instanovo.types.sequences import Confidences, PeptideSequences, Token
from instanovo.utils.residues import ResidueSet

# Stands for the missing side of an insertion or deletion in a residue substitution table.
SUBSTITUTION_GAP = "-"
# The group of a substitution table that counts every prediction.
OVERALL_GROUP = "all"
# Confusions reported as rates, by metric name: (target, predicted).
TRACKED_CONFUSIONS: dict[str, tuple[str, str]] = {
    "i_to_l": ("I", "L"),
    "l_to_i": ("L", "I"),
    "k_to_q": ("K", "Q"),
    "q_to_k": ("Q", "K"),
    "f_to_m_ox": ("F", "M[UNIMOD:35]"),
    "m_ox_to_f": ("M[UNIMOD:35]", "F"),
}
_SUBSTITUTION_SCHEMA = {"group": pl.String, "target": pl.String, "predicted": pl.String, "count": pl.Int64}

if TYPE_CHECKING:
    from matplotlib.figure import Figure

# Most points a stored or plotted precision-coverage curve keeps. The AUC is always computed on the
# full curve.
PRECISION_COVERAGE_CURVE_MAX_POINTS = 500

PRECISION_COVERAGE_LEVELS = ("pep", "aa")

# Beam counts at which prediction runs report peptide recall over the top beams.
RECALL_AT_K = (1, 3, 5)

# Operating points on the peptide precision-coverage curve reported by default: recall at these FDRs,
# and precision at these coverages.
OPERATING_FDRS = (0.01, 0.05)
OPERATING_COVERAGES = (0.5, 0.9)


def isotope_error_bounds(isotope_error_range: Sequence[int] | int | None) -> list[int]:
    """Return ``isotope_error_range`` as a ``[low, high]`` list.

    ``None`` means ``[0, 1]`` and a single integer ``n`` means ``[0, n]``.
    """
    if isotope_error_range is None:
        return [0, 1]
    if isinstance(isotope_error_range, int):
        return [0, isotope_error_range]
    return list(isotope_error_range)


def fdr_levels(value: float | Sequence[float] | None) -> list[float]:
    """The FDRs to report recall at, from a config value that is one FDR, a list of them, or unset.

    Args:
        value: `filter_fdr_threshold` as configured.

    Returns:
        The FDRs, in the order given, empty when unset or 0.
    """
    if value is None:
        return []
    values = [value] if isinstance(value, (int, float)) else list(value)
    return [float(v) for v in values if v]


def precision_at_coverage(curve: pl.DataFrame, coverages: Sequence[float]) -> dict[str, float]:
    """Precision on a precision-coverage curve at given coverages.

    The point taken for a coverage is the first threshold that keeps at least that fraction, so tied
    predictions are kept together, as everywhere on the curve.

    Args:
        curve: A curve from `precision_coverage_curve`.
        coverages: The coverages, as fractions.

    Returns:
        `pep_prec_at_<coverage>_coverage` for each, NaN when the curve never reaches that coverage
        (too few predictions).
    """
    out: dict[str, float] = {}
    for coverage in coverages:
        reached = curve.filter(pl.col("coverage") >= coverage - 1e-12)
        out[f"pep_prec_at_{coverage:.2f}_coverage"] = float(reached["precision"][0]) if len(reached) else float("nan")
    return out


MASS_THRESHOLD_UNITS = ("ppm", "da")

# The two thresholds do different jobs, so they use different units.
#
# The individual threshold decides if a residue is correct. A 0.1 Da window accepts residues
# that have different masses: K for Q is 284 ppm apart, F for oxidised M is 224 ppm. A 20 ppm
# window rejects both, and still accepts residues with the same mass, such as I and L.
#
# The cumulative threshold keeps the two sequences aligned while they are compared. It does not
# decide if a residue is correct, so it stays absolute. In ppm it would be very strict near the
# start of a peptide, where the running mass is small. One early swap would then break the
# alignment, and the correct residues after it would not be compared.
#
# On InstaNovo v1.2.2's predictions (beam search, 10 beams) for the 779,879 spectra of the
# ProteoBench de novo benchmark, these defaults reject the 1,016 residues that fail 20 ppm and
# nothing else. A 50 ppm cumulative threshold also loses 13,145
# correct residues, because they are never compared.
DEFAULT_IND_MASS_THRESHOLD = 20.0
DEFAULT_IND_MASS_UNITS = "ppm"
DEFAULT_CUM_MASS_THRESHOLD = 0.5
DEFAULT_CUM_MASS_UNITS = "da"


def precision_coverage_curve(
    confidence: Sequence[float] | np.ndarray,
    kept: Sequence[float] | np.ndarray,
    correct: Sequence[float] | np.ndarray,
    total: float,
) -> pl.DataFrame:
    """Precision against coverage at every confidence threshold, as ProteoBench computes it.

    Predictions are ranked by confidence, highest first. A threshold keeps every prediction scored
    at or above it, so tied predictions are kept together: the curve has one point per distinct
    confidence, taken after the last prediction with that confidence. A prediction without a
    confidence (NaN) ranks last.

    Args:
        confidence: The confidence of each prediction.
        kept: What each prediction adds to the count kept: 1 per peptide, or its number of residues.
        correct: How much of that is correct: 1 for a matching peptide, or its matched residues.
        total: What coverage and recall are fractions of: all spectra, or all target residues,
            including those without a prediction.

    Returns:
        Columns `threshold`, `coverage`, `precision` and `recall`, one row per distinct confidence,
        in order of increasing coverage. `recall` is `precision * coverage`.
    """
    scores = np.asarray(confidence, dtype=float)
    kept_arr = np.asarray(kept, dtype=float)
    correct_arr = np.asarray(correct, dtype=float)
    if len(scores) == 0 or total <= 0:
        return pl.DataFrame(schema=dict.fromkeys(("threshold", "coverage", "precision", "recall"), pl.Float64))

    ranked = np.where(np.isnan(scores), -np.inf, scores)
    order = np.argsort(-ranked, kind="stable")
    ranked = ranked[order]
    cum_kept = np.cumsum(kept_arr[order])
    cum_correct = np.cumsum(correct_arr[order])
    is_last_of_tie = np.append(ranked[:-1] != ranked[1:], True)

    cum_kept, cum_correct = cum_kept[is_last_of_tie], cum_correct[is_last_of_tie]
    return pl.DataFrame(
        {
            "threshold": scores[order][is_last_of_tie],
            "coverage": cum_kept / total,
            "precision": cum_correct / cum_kept,
            "recall": cum_correct / total,
        }
    )


def precision_coverage_auc(curve: pl.DataFrame) -> float:
    """Area under a precision-coverage curve, by the trapezoidal rule, as ProteoBench computes it.

    The area runs from the curve's first point to its last, the curve is not extended to coverage 0.
    So a set of predictions that are all correct, with distinct confidences, scores `1 - 1/n` for
    `n` spectra, and a curve that ends at a coverage below 1 bounds the area by that coverage.

    Args:
        curve: A curve from `precision_coverage_curve`, at full resolution.

    Returns:
        The area, or NaN when the curve has fewer than two points (e.g. every confidence is equal).
    """
    if curve.height < 2:
        return float("nan")
    curve = curve.sort("coverage")
    return float(np.trapezoid(curve["precision"].to_numpy(), curve["coverage"].to_numpy()))


def precision_coverage_aucs(curves: Mapping[str, pl.DataFrame]) -> dict[str, float]:
    """The area under each curve from `Metrics.precision_coverage_curves`, keyed by metric name.

    Args:
        curves: The curves, keyed by level (`pep`, `aa`).

    Returns:
        `{level}_precision_coverage_auc` for each level.
    """
    return {f"{level}_precision_coverage_auc": precision_coverage_auc(curve) for level, curve in curves.items()}


def precision_coverage_table(curves: Mapping[str, pl.DataFrame], group: str) -> pl.DataFrame:
    """The curves of one group as one table, each downsampled for storing and plotting.

    Args:
        curves: The curve at each level, from `Metrics.precision_coverage_curves`.
        group: The group the curves are for, or `all`.

    Returns:
        Columns `group`, `level`, `threshold`, `coverage`, `precision` and `recall`.
    """
    return pl.concat(
        [downsample_curve(curve).select(pl.lit(group).alias("group"), pl.lit(level).alias("level"), pl.all()) for level, curve in curves.items()]
    )


def no_prediction_rate(predictions: Sequence[str | Sequence[str] | float | None]) -> float:
    """The fraction of spectra without a prediction.

    A prediction is missing when it is empty (no tokens, or an empty string) or not a sequence at all
    (e.g. NaN where a merge found no prediction).

    Args:
        predictions: The predicted peptides, as token lists or strings.

    Returns:
        The fraction, or NaN when there are no spectra.
    """
    if len(predictions) == 0:
        return float("nan")
    missing = sum(not _has_tokens(prediction) for prediction in predictions)
    return missing / len(predictions)


def _has_tokens(prediction: str | Sequence[str] | float | None) -> bool:
    if isinstance(prediction, str):
        return prediction.strip() != ""
    if isinstance(prediction, Sequence):
        return len(prediction) > 0 and prediction[0] != ""
    return False


def precursor_match_rate(delta_mass_ppm: Sequence[float] | np.ndarray, tolerance_ppm: float) -> float:
    """The fraction of predictions whose mass is within `tolerance_ppm` of the precursor.

    Spectra without a prediction have no mass error (NaN) and are left out, so this is a fraction of
    the predictions, not of all spectra, see `no_prediction_rate` for the rest.

    Args:
        delta_mass_ppm: Each prediction's mass error against its precursor in ppm, at the closest
            allowed isotope, NaN for no prediction.
        tolerance_ppm: The tolerance, strict as the decoders apply it.

    Returns:
        The fraction, or NaN when no spectrum has a prediction.
    """
    delta_ppm = np.abs(np.asarray(delta_mass_ppm, dtype=float))
    delta_ppm = delta_ppm[~np.isnan(delta_ppm)]
    if len(delta_ppm) == 0:
        return float("nan")
    return float(np.mean(delta_ppm < tolerance_ppm))


def downsample_curve(curve: pl.DataFrame, max_points: int = PRECISION_COVERAGE_CURVE_MAX_POINTS) -> pl.DataFrame:
    """Keep at most `max_points` points of a curve, evenly spaced in coverage, for storing or plotting.

    Each kept point is the last one at or below an evenly spaced coverage, the first and last points
    are always kept.

    Args:
        curve: A curve from `precision_coverage_curve`.
        max_points: The most points to keep.

    Returns:
        The kept points, in order of increasing coverage.
    """
    if curve.height <= max_points:
        return curve
    coverage = curve["coverage"].to_numpy()
    targets = np.linspace(coverage[0], coverage[-1], max_points)
    idx = np.unique(np.clip(np.searchsorted(coverage, targets, side="right") - 1, 0, curve.height - 1))
    return curve[idx]


def plot_precision_coverage(curves: pl.DataFrame) -> Figure:
    """Plot precision against coverage, one panel per level and one line per group.

    Args:
        curves: Columns `group`, `level`, `coverage` and `precision`.

    Returns:
        The figure.
    """
    from matplotlib.figure import Figure

    titles = {"pep": "Peptide", "aa": "Residue"}
    fig = Figure(figsize=(12, 5))
    axes = fig.subplots(1, len(PRECISION_COVERAGE_LEVELS), sharey=True)
    for ax, level in zip(axes, PRECISION_COVERAGE_LEVELS, strict=True):
        level_curves = curves.filter(pl.col("level") == level)
        for group in level_curves["group"].unique(maintain_order=True):
            group_curve = level_curves.filter(pl.col("group") == group)
            ax.plot(group_curve["coverage"].to_numpy(), group_curve["precision"].to_numpy(), label=str(group), linewidth=1)
        ax.set_title(f"{titles[level]} precision against coverage")
        ax.set_xlabel("coverage")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("precision")
    axes[-1].legend(fontsize="small")
    fig.tight_layout()
    return fig


class Metrics:
    """Peptide metrics class."""

    def __init__(
        self,
        residue_set: ResidueSet,
        isotope_error_range: Sequence[int] | int | None = None,
        cum_mass_threshold: float = DEFAULT_CUM_MASS_THRESHOLD,
        ind_mass_threshold: float = DEFAULT_IND_MASS_THRESHOLD,
        prefix_only: bool = False,
        ind_mass_units: str = DEFAULT_IND_MASS_UNITS,
        cum_mass_units: str = DEFAULT_CUM_MASS_UNITS,
    ) -> None:
        self.residue_set = residue_set
        self.isotope_error_range = isotope_error_bounds(isotope_error_range)
        self.cum_mass_threshold = cum_mass_threshold
        self.ind_mass_threshold = ind_mass_threshold
        # Match residues from the N-terminus only, as v1.2.0 and before did, for residue-level
        # numbers comparable with those versions.
        self.prefix_only = prefix_only
        for name, units in (("ind_mass_units", ind_mass_units), ("cum_mass_units", cum_mass_units)):
            if units not in MASS_THRESHOLD_UNITS:
                raise ValueError(f"{name} must be one of {MASS_THRESHOLD_UNITS}, got {units!r}")
        self.ind_mass_units = ind_mass_units
        self.cum_mass_units = cum_mass_units

    def settings(self) -> dict[str, str | float | bool]:
        """How residues are matched, to record next to every number these metrics produce.

        Residue-level numbers depend on the matching rule (v1.3.0 matches from both ends, v1.2.0 and
        before from the N-terminus only), so a number without its rule cannot be compared.

        Returns:
            Setting name to value, under `metrics.`.
        """
        return {
            "metrics.matching": "mass, N-terminus only" if self.prefix_only else "mass, both ends",
            "metrics.ind_mass_threshold": self.ind_mass_threshold,
            "metrics.ind_mass_units": self.ind_mass_units,
            "metrics.cum_mass_threshold": self.cum_mass_threshold,
            "metrics.cum_mass_units": self.cum_mass_units,
            "metrics.prefix_only": self.prefix_only,
            "metrics.il_equal": True,
        }

    def matches_precursor(
        self,
        seq: str | list[Token] | None,
        prec_mz: float,
        prec_charge: int,
        precursor_tolerance_ppm: float = 50,
    ) -> tuple[bool, list[float]]:
        """Check if a sequence matches the precursor mass within `precursor_tolerance_ppm`."""
        if seq is None:
            return False, []
        seq_mz = self._mass(seq, charge=prec_charge)
        delta_mass_ppm = [
            self._mass_error_ppm(seq_mz, prec_mz, prec_charge, isotope)
            for isotope in range(
                self.isotope_error_range[0],
                self.isotope_error_range[1] + 1,
            )
        ]
        return any(abs(d) < precursor_tolerance_ppm for d in delta_mass_ppm), delta_mass_ppm

    def precursor_delta_ppm(self, seq: str | Sequence[str] | float | None, prec_mz: float, prec_charge: int) -> float:
        """A prediction's mass error against its precursor in ppm, at the closest allowed isotope.

        Args:
            seq: The predicted peptide.
            prec_mz: The precursor m/z.
            prec_charge: The precursor charge.

        Returns:
            The smallest absolute error over `isotope_error_range`, or NaN for no prediction.
        """
        if not _has_tokens(seq) or not isinstance(seq, str | Sequence):
            return float("nan")
        _, delta_mass_ppm = self.matches_precursor(seq if isinstance(seq, str) else list(seq), prec_mz, prec_charge)
        return float(np.min(np.abs(delta_mass_ppm)))

    def compute_aa_er(
        self,
        peptides_truth: PeptideSequences,
        peptides_predicted: PeptideSequences | Sequence[str | None],
    ) -> float:
        """Compute the residue error rate over a set of predictions.

        Each sequence is split into tokens: a residue with its modification, or an N-terminal
        modification on its own. The rate is the number of token edits (substitutions, insertions
        and deletions) that turn every prediction into its target, summed over the set and divided
        by the total number of target tokens. Tokens must match exactly, except that I and L are
        the same residue. A missing prediction counts as an empty one.

        Args:
            peptides_truth: The target sequences.
            peptides_predicted: The predicted sequences, in the same order.

        Returns:
            The pooled error rate. It is 0.0 when there are no target tokens and nothing to edit,
            and NaN when there are no target tokens but the predictions have some.
        """
        targets = [self._error_rate_tokens(peptide) for peptide in peptides_truth]
        predictions = [self._error_rate_tokens(peptide) for peptide in peptides_predicted]
        edits = sum(int(Levenshtein.distance(target, prediction)) for target, prediction in zip(targets, predictions, strict=True))
        target_tokens = sum(len(target) for target in targets)
        if target_tokens == 0:
            return 0.0 if edits == 0 else float("nan")
        return edits / target_tokens

    def residue_substitutions(
        self,
        targets: Sequence[Any],
        predictions: Sequence[Any],
    ) -> Counter[tuple[str, str]]:
        """Count which residue is predicted for which, over a set of predictions.

        Residues are paired by the cumulative-mass alignment that `aa_prec` and `aa_recall` count
        matches on (`_align`), and each pair is counted by token identity, so I against L and every
        other pair of matching residues are counted under their own names. Every target residue and
        every predicted residue is counted exactly once: where the alignment pairs one residue
        twice, as it can inside a block of unequal length (`N` against `GG`), the first pair by
        position is kept (`N -> G`) and the other residue is left unpaired. A residue of a
        different mass breaks the cumulative mass, so the alignment leaves it unpaired, when the
        only unpaired residues between two pairs, or between a pair and a terminus, are one target
        residue and one predicted residue that don't match, they are paired as a substitution. Any
        other target residue left unpaired is a deletion, `(target, SUBSTITUTION_GAP)`, and any
        other unpaired predicted residue an insertion, `(SUBSTITUTION_GAP, predicted)`. A missing
        prediction counts as an empty one, so all of its target residues are deletions.

        The pairs of matching residues are exactly the matches `aa_prec` and `aa_recall` count.

        Args:
            targets: The target peptides, as strings or token lists.
            predictions: The predicted peptides, in the same order, anything but a string or a
                token list counts as no prediction.

        Returns:
            `(target token, predicted token)` to count.
        """
        counts: Counter[tuple[str, str]] = Counter()
        for target, prediction in zip(targets, predictions, strict=True):
            targ = self._split_peptide(target) if isinstance(target, (str, list)) else []
            pred = self._split_peptide(prediction) if isinstance(prediction, (str, list)) else []
            if pred and pred[0] == "":
                pred = []
            pairs = self._one_to_one(self._align(targ, pred))
            pairs += self._lone_substitutions(targ, pred, pairs)
            counts.update((targ[i], pred[j]) for i, j in pairs)
            paired_targ = {i for i, _ in pairs}
            paired_pred = {j for _, j in pairs}
            counts.update((token, SUBSTITUTION_GAP) for i, token in enumerate(targ) if i not in paired_targ)
            counts.update((SUBSTITUTION_GAP, token) for j, token in enumerate(pred) if j not in paired_pred)
        return counts

    def substitution_table(
        self,
        targets: Sequence[Any],
        predictions: Sequence[Any],
        groups: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """Count which residue is predicted for which, per group and overall.

        Args:
            targets: The target peptides, as strings or token lists.
            predictions: The predicted peptides, as strings or token lists, anything else counts as
                no prediction.
            groups: The group of each prediction, or None. Predictions in `no_group` count only
                overall.

        Returns:
            The counts of `residue_substitutions`, with columns `group`, `target`, `predicted` and
            `count`. The group `all` counts every prediction.
        """
        indices: dict[str, list[int]] = {}
        for index, group in enumerate(groups if groups is not None else ["no_group"] * len(targets)):
            indices.setdefault(str(group), []).append(index)

        per_group = {group: self.residue_substitutions([targets[i] for i in rows], [predictions[i] for i in rows]) for group, rows in indices.items()}
        overall: Counter[tuple[str, str]] = sum(per_group.values(), Counter())
        named = {group: counts for group, counts in per_group.items() if group not in ("no_group", OVERALL_GROUP)}
        rows = [
            (group, target, predicted, count)
            for group, counts in {OVERALL_GROUP: overall, **named}.items()
            for (target, predicted), count in counts.items()
        ]
        return pl.DataFrame(rows, schema=_SUBSTITUTION_SCHEMA, orient="row").sort(
            ["group", "count", "target", "predicted"], descending=[False, True, False, False]
        )

    @staticmethod
    def _one_to_one(aligned: list[tuple[int, int, bool]]) -> list[tuple[int, int]]:
        """The aligned pairs that use each residue once and keep both peptides in order.

        Matching pairs come first, so every match `_novor_match` counts is kept, then the others by
        position. A pair is dropped when one of its residues is already paired, or when it would
        cross a kept pair.

        Args:
            aligned: `(index in a, index in b, matched)` triples from `_align`.

        Returns:
            The kept `(index in a, index in b)` pairs, in order.
        """
        kept: list[tuple[int, int]] = []
        for i, j, _ in sorted(aligned, key=lambda pair: not pair[2]):
            if all((i - k) * (j - m) > 0 for k, m in kept):
                kept.append((i, j))
        return sorted(kept)

    def _lone_substitutions(self, a: list[str], b: list[str], pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Pair the residues of `a` and `b` that are each the only unpaired one between two pairs.

        A gap between consecutive pairs, or between a pair and a terminus, that holds exactly one
        unpaired residue on each side is a substitution, provided the two don't match, residues that
        match stay unpaired, so they never add a match the alignment did not count.

        Args:
            a: The tokens of one peptide.
            b: The tokens of the other.
            pairs: The aligned `(index in a, index in b)` pairs.

        Returns:
            The extra pairs.
        """
        anchors = [(-1, -1), *sorted(pairs), (len(a), len(b))]
        lone = []
        for (i0, j0), (i1, j1) in itertools.pairwise(anchors):
            if i1 - i0 == 2 and j1 - j0 == 2:
                i, j = i0 + 1, j0 + 1
                mass_b_da = self.residue_set.get_mass(b[j])
                if not self._within(self.residue_set.get_mass(a[i]) - mass_b_da, mass_b_da, self.ind_mass_threshold, self.ind_mass_units):
                    lone.append((i, j))
        return lone

    def _error_rate_tokens(self, peptide: str | list[Token] | float | None) -> list[Token]:
        """Tokenize a sequence for the error rate, with I written as L, modified or not."""
        if not isinstance(peptide, (str, list)):
            return []
        return ["L" + token[1:] if token.startswith("I") else token for token in self._split_peptide(peptide)]

    # Adapted from Casanovo's aa_match_batch and aa_match_metrics:
    # https://github.com/Noble-Lab/casanovo/blob/c60e7ec64a00feeedca08b32960109b62ced7135/casanovo/denovo/evaluate.py#L190-L291
    # It differs in what it counts, besides how residues match (see `_novor_match`):
    # - An optional confidence threshold. The precisions count only the predictions it keeps, and are NaN when it
    #   keeps none, where Casanovo divides by the count plus 1e-8.
    # - Peptide precision is over the kept predictions and peptide recall over every target. Casanovo's
    #   `pep_precision` divides by every spectrum, so it is the peptide recall here.
    # - A peptide string is tokenized with `ResidueSet.tokenize`, which reads ProForma and N-terminal modifications.
    #   Casanovo splits a string before each capital letter.
    def compute_precision_recall(
        self,
        targets: PeptideSequences,
        predictions: PeptideSequences,
        confidence: Confidences | None = None,
        threshold: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Calculate precision and recall at peptide- and AA-level.

        Residues match as `_novor_match` aligns them, on cumulative mass. A peptide matches when it
        has as many tokens as its target and every target residue matches. A prediction is kept when
        it isn't empty and, if both `confidence` and `threshold` are given, its confidence is at
        least `threshold`. Peptide strings are tokenized with the residue set.

        Args:
            targets: Target peptides, as strings or token lists, one per spectrum.
            predictions: Predicted peptides, in the same order as `targets`.
            confidence: Optional confidence of each prediction.
            threshold: Optional confidence threshold. It applies only when `confidence` is given too.

        Returns:
            Amino-acid precision, amino-acid recall, peptide recall and peptide precision. The
            recalls divide by every target residue or peptide, so a prediction that isn't kept counts
            as a miss. The precisions divide by the residues or peptides of the kept predictions, and
            are NaN when no prediction is kept, since a share of no predictions is undefined.
        """
        targets = self._split_sequences(targets)
        predictions = self._split_sequences(predictions)

        n_targ_aa, n_pred_aa, n_match_aa = 0, 0, 0
        n_pred_pep, n_match_pep = 0, 0

        if confidence is None or threshold is None:
            threshold = 0
            confidence = np.ones(len(predictions))

        for i in range(len(targets)):
            targ = self._split_peptide(targets[i])
            pred = self._split_peptide(predictions[i])
            conf = confidence[i]

            # Legacy for old regex, may be removed
            if len(pred) > 0 and pred[0] == "":
                pred = []

            n_targ_aa += len(targ)
            if conf >= threshold and len(pred) > 0:
                n_pred_aa += len(pred)
                n_pred_pep += 1

                n_match = self._novor_match(targ, pred)
                n_match_aa += n_match

                if len(pred) == len(targ) and len(targ) == n_match:
                    n_match_pep += 1

        pep_recall = n_match_pep / len(targets)
        aa_recall = n_match_aa / n_targ_aa

        if n_pred_pep == 0:
            pep_precision = float("nan")
            aa_prec = float("nan")
        else:
            pep_precision = n_match_pep / n_pred_pep
            aa_prec = n_match_aa / n_pred_aa

        return aa_prec, aa_recall, pep_recall, pep_precision

    def calc_pep_precision_recall_auc(
        self,
        targs: PeptideSequences,
        preds: PeptideSequences,
        conf: Confidences,
    ) -> float:
        """Area under peptide precision against peptide recall, sampled at 21 confidence quantiles.

        Logged as `pep_precision_recall_auc` (`auc` before v1.3.0). Its x-axis is recall, so the area is at most
        the peptide recall without a threshold, not 1. For the precision-coverage AUC as ProteoBench computes it,
        close to Casanovo's, see `calc_precision_coverage_auc`. NaN when no prediction has a confidence.
        """
        x, y = self._get_pr_curve(targs, preds, conf)
        if not x:
            return float("nan")
        recall, precision = np.array(x)[::-1], np.array(y)[::-1]

        width = recall[1:] - recall[:-1]
        height = np.minimum(precision[1:], precision[:-1])
        top = np.maximum(precision[1:], precision[:-1])
        side = top - height
        return (width * height).sum() + 0.5 * (side * width).sum()

    def calc_auc(
        self,
        targs: PeptideSequences,
        preds: PeptideSequences,
        conf: Confidences,
    ) -> float:
        """Former name of `calc_pep_precision_recall_auc`, kept so existing code and notebooks still run."""
        return self.calc_pep_precision_recall_auc(targs, preds, conf)

    def precision_coverage_curves(
        self,
        targets: PeptideSequences,
        predictions: PeptideSequences,
        confidence: Confidences,
    ) -> dict[str, pl.DataFrame]:
        """Precision against coverage at every confidence threshold, at peptide and residue level.

        Coverage is the fraction kept: of all spectra at peptide level, and of all target residues
        at residue level. A spectrum without a prediction is never kept but counts in the total.
        Each residue takes its peptide's confidence, so the residue-level point at a threshold
        matches `compute_precision_recall` at that threshold. See `precision_coverage_curve`.

        Args:
            targets: The target peptides.
            predictions: The predicted peptides, in the same order.
            confidence: The confidence of each prediction.

        Returns:
            The curve at each level, keyed `pep` and `aa`.
        """
        n_targ, n_pred, n_match, pep_match = self._match_counts(targets, predictions)
        conf = np.asarray(confidence, dtype=float)
        if len(conf) != len(n_pred):
            raise ValueError(f"Expected one confidence per prediction, got {len(conf)} for {len(n_pred)} predictions.")
        has_pred = n_pred > 0
        return {
            "pep": precision_coverage_curve(conf[has_pred], np.ones(int(has_pred.sum())), pep_match[has_pred], len(n_pred)),
            "aa": precision_coverage_curve(conf[has_pred], n_pred[has_pred], n_match[has_pred], int(n_targ.sum())),
        }

    def calc_precision_coverage_auc(
        self,
        targets: PeptideSequences,
        predictions: PeptideSequences,
        confidence: Confidences,
    ) -> dict[str, float]:
        """Area under precision against coverage, at peptide and residue level, as ProteoBench reports it.

        Args:
            targets: The target peptides.
            predictions: The predicted peptides, in the same order.
            confidence: The confidence of each prediction.

        Returns:
            `pep_precision_coverage_auc` and `aa_precision_coverage_auc`. See `precision_coverage_auc`.
        """
        return precision_coverage_aucs(self.precision_coverage_curves(targets, predictions, confidence))

    def recall_at_k(
        self,
        targets: PeptideSequences,
        beams: Sequence[PeptideSequences],
        ks: Sequence[int] = RECALL_AT_K,
    ) -> dict[str, float]:
        """Peptide recall over the top beams: the fraction of spectra whose target is among the first k.

        Args:
            targets: The target peptides.
            beams: The predictions of each beam, best beam first, each in the order of `targets`.
            ks: The beam counts to report. Those above the number of beams are left out.

        Returns:
            `pep_recall_top_{k}` for each k, NaN when there are no spectra.
        """
        found: np.ndarray = np.zeros(len(targets), dtype=bool)
        recalls: dict[str, float] = {}
        for k, beam in enumerate(beams[: max(ks, default=0)], start=1):
            found |= self._match_counts(targets, beam)[3].astype(bool)
            if k in ks:
                recalls[f"pep_recall_top_{k}"] = float(found.mean()) if len(found) else float("nan")
        return recalls

    def _match_counts(
        self,
        targets: PeptideSequences,
        predictions: PeptideSequences,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per spectrum: target residues, predicted residues, matched residues, and whether the peptide matches."""
        n_targ, n_pred, n_match, pep_match = [], [], [], []
        for targ, pred in zip(self._split_sequences(targets), self._split_sequences(predictions), strict=True):
            targ = targ if isinstance(targ, list) else []
            pred = pred if isinstance(pred, list) and not (len(pred) > 0 and pred[0] == "") else []
            matched = self._novor_match(targ, pred)
            n_targ.append(len(targ))
            n_pred.append(len(pred))
            n_match.append(matched)
            pep_match.append(len(pred) > 0 and len(pred) == len(targ) == matched)
        return np.array(n_targ), np.array(n_pred), np.array(n_match), np.array(pep_match, dtype=float)

    def find_recall_at_fdr(
        self,
        targs: PeptideSequences,
        preds: PeptideSequences,
        conf: Confidences,
        fdr: float = 0.05,
    ) -> tuple[float, float]:
        """Get model recall and threshold for specified FDR.

        A spectrum without a confidence (NaN, e.g. a row the predictions did not cover) has no
        prediction a threshold could keep, as in `compute_precision_recall`. It counts in the recall
        denominator and is left out of the ranking.
        """
        conf = np.asarray(conf, dtype=float)
        matches = np.array(self._get_peptide_matches(targs, preds), dtype=bool)
        n_spectra = len(matches)
        if n_spectra == 0:
            return 0.0, 1.0

        ranked = ~np.isnan(conf)
        matches, conf = matches[ranked], conf[ranked]
        if len(conf) == 0:
            # Nothing has a confidence, so no threshold keeps anything.
            return 0.0, float("inf")

        order = conf.argsort()[::-1]
        matches = matches[order]
        conf = conf[order]

        csum = np.cumsum(matches)
        precision = csum / (np.arange(len(matches)) + 1)
        recall = csum / n_spectra

        # A threshold keeps every prediction scored at or above it, so only the last prediction of a
        # group of tied scores can be a cut-off.
        is_cutoff = np.append(conf[1:] < conf[:-1], True)
        # Running precision is not monotonic: it can dip below the target and recover further down.
        # Take the deepest cut-off that still meets the target, not the first crossing.
        passing = np.flatnonzero(is_cutoff & (precision >= 1 - fdr))
        if len(passing) == 0:
            # No cut-off reaches the target precision, so the threshold has to keep nothing.
            # A threshold keeps a prediction scored exactly at it, so 1.0 would still admit a
            # prediction of confidence 1 and report a recall of 0 beside a threshold that does
            # not deliver one. `conf` is sorted descending, so step just past its first entry.
            return 0.0, float(np.nextafter(conf[0], np.inf))

        idx = passing[-1]
        return float(recall[idx]), float(conf[idx])

    def _split_sequences(self, seq: PeptideSequences) -> list[list[Token]]:
        return [self._split_peptide(x) for x in seq]

    def _split_peptide(self, peptide: str | list[Token]) -> list[Token]:
        # Token lists are canonicalized too, so fused and split N-terminal spellings compare equal.
        # Remapped spellings, such as a label's M(+15.99), become the vocabulary's tokens, so the
        # metrics that compare tokens by name agree with those that compare masses.
        if isinstance(peptide, (str, list)):
            return self.residue_set.remap(self.residue_set.tokenize(peptide))
        return peptide

    def _get_pr_curve(
        self,
        targs: PeptideSequences,
        preds: PeptideSequences,
        conf: Confidences,
        N: int = 20,  # noqa: N803
    ) -> tuple[list[float], list[float]]:
        """Peptide recall and precision at `N + 1` confidence quantiles, as `compute_precision_recall` gives them."""
        conf_arr = np.asarray(conf, dtype=float)
        _, n_pred, _, pep_match = self._match_counts(targs, preds)
        t_idx = np.argsort(conf_arr)
        t_idx = t_idx[~np.isnan(conf_arr[t_idx])]
        if len(t_idx) == 0:
            return [], []
        t_idx = np.append(t_idx[(t_idx.shape[0] * np.arange(N) / N).astype(int)], t_idx[-1])
        has_pred = n_pred > 0
        x, y = [], []
        for t in conf_arr[t_idx]:
            kept = has_pred & (conf_arr >= t)
            n_kept, n_correct = int(kept.sum()), float(pep_match[kept].sum())
            if not n_kept:
                # The threshold keeps no prediction, so there is no point on the curve.
                continue
            x.append(n_correct / len(conf_arr))
            y.append(n_correct / n_kept)
        return x, y

    def _mass(self, seq: str | list[Token], charge: int | None = None) -> float:
        """Calculate a peptide's mass or m/z."""
        seq = self._split_peptide(seq)
        return self.residue_set.get_sequence_mass(seq, charge)

    def _mass_error_ppm(self, mz_theoretical: float, mz_measured: float, charge: int, isotope: int = 0) -> float:
        """Calculate the mass error between theoretical and actual mz in ppm."""
        return float((mz_theoretical - (mz_measured - isotope * CARBON_MASS_DELTA / charge)) / mz_measured * 10**6)

    @staticmethod
    def _within(difference_da: float, predicted_da: float, threshold: float, units: str) -> bool:
        """Whether a mass difference is strictly below the threshold, in the given units.

        In ppm the difference is taken relative to the predicted mass: |difference_da| / |predicted_da|
        × 10⁶. With a predicted mass of 0, only a difference of exactly 0 is within.

        Args:
            difference_da: The mass difference, in Daltons.
            predicted_da: The predicted mass the difference is relative to, in Daltons.
            threshold: The tolerance, in `units`.
            units: "ppm" or "da".

        Returns:
            Whether the absolute difference is below the threshold.
        """
        if units == "da":
            return abs(difference_da) < threshold
        if predicted_da == 0:
            # Only special tokens are massless, and nothing is relatively close to zero.
            return difference_da == 0
        return abs(difference_da) / abs(predicted_da) * 1e6 < threshold

    # Adapted from Casanovo's aa_match_prefix_suffix, or aa_match_prefix with `prefix_only`:
    # https://github.com/Noble-Lab/casanovo/blob/c60e7ec64a00feeedca08b32960109b62ced7135/casanovo/denovo/evaluate.py#L10-L126
    # The two walks are the same, and so is where the C-terminal walk overwrites the N-terminal one. It differs in:
    # - The per-residue tolerance: 20 ppm of the predicted residue's mass by default, where Casanovo uses 0.1 Da.
    #   Both tolerances here take units (`ind_mass_units`, `cum_mass_units`). Casanovo's are in Daltons.
    # - What it counts. Casanovo counts matched positions, `max(i, j)`. When the two walks match one target residue
    #   with two different predicted residues, it fills two positions and counts twice: SNMTCF against SGGMTCCF
    #   matches the target C with the prediction's first C from the N-terminus and its second from the C-terminus.
    #   Here each residue matches at most once (`_one_to_one`). This happens only when the prediction's mass differs
    #   from the target's, and whether a whole peptide matches comes out the same.
    # - Masses come from `ResidueSet.get_mass`, which applies the residue remapping and raises on a token that isn't
    #   in the residue set. Casanovo weighs a token missing from its mass table as 0.
    # docs/reference/metrics.md ("Comparing with Casanovo") says how to score as Casanovo does.
    def _novor_match(
        self,
        a: list[Token],
        b: list[Token],
    ) -> int:
        """Number of residues of `a` and `b` that match, aligned on cumulative mass.

        Residues are aligned from the N-terminus. Unless `prefix_only` is set, the residues from the
        C-terminus back to the first mismatch are then aligned from that end, so a single mass error
        (e.g. a wrong N-terminal modification) does not void every residue on the far side of it.
        Two residues are aligned when the cumulative masses up to them agree within
        `cum_mass_threshold`, and match when their own masses agree within `ind_mass_threshold`,
        each in its units, relative to the prediction in ppm. Each residue of `a` and of `b` matches
        at most once: where both walks match the same residue, as they can when the prediction
        repeats a residue next to an error, it counts once.

        For example, `PEPTIDEK` against `GEPTIDEK` matches 7 residues. The N-terminal walk pairs
        nothing, since every cumulative mass after P against G is 40 Da apart, and the C-terminal walk
        matches the seven residues after it.

        Args:
            a: The tokens of the target peptide.
            b: The tokens of the predicted peptide.

        Returns:
            The number of matched residues.

        Raises:
            KeyError: If a token, after remapping, isn't in the residue set.
        """
        return len(self._one_to_one([pair for pair in self._align(a, b) if pair[2]]))

    def _align(self, a: list[str], b: list[str]) -> list[tuple[int, int, bool]]:
        """Align two peptides on cumulative mass, as `_novor_match` counts them.

        Each walk pairs the residues of `a` and `b` that close a block of equal cumulative mass, and
        stores the pair under position `max(i, j)`. The C-terminal walk, run unless `prefix_only` is
        set, replaces the pairs the N-terminal walk stored at the positions it reaches. Inside a block
        of several residues on one side, only the residue that closes it is paired, so the same
        residue can close blocks in both walks and appear in two pairs.

        Args:
            a: The tokens of the target peptide.
            b: The tokens of the predicted peptide.

        Returns:
            One `(index in a, index in b, matched)` triple per position that holds a pair, in order of
            position. Positions without a pair are left out. `matched` is True where the two residues'
            masses agree within the per-residue tolerance. Empty when either peptide is.

        Raises:
            KeyError: If a token, after remapping, isn't in the residue set.
        """
        mass_a_da: list[float] = [self.residue_set.get_mass(x) for x in a]
        mass_b_da: list[float] = [self.residue_set.get_mass(x) for x in b]
        if not mass_a_da or not mass_b_da:
            return []

        pairs: dict[int, tuple[int, int, bool]] = {}
        self._align_from_start(mass_a_da, mass_b_da, pairs)
        if not self.prefix_only:
            length = max(len(mass_a_da), len(mass_b_da))
            first_mismatch = next((k for k in range(length) if k not in pairs or not pairs[k][2]), length)
            if first_mismatch < length:
                self._align_from_end(mass_a_da, mass_b_da, pairs, first_mismatch)
        return [pairs[k] for k in sorted(pairs)]

    def _align_from_start(self, mass_a_da: list[float], mass_b_da: list[float], pairs: dict[int, tuple[int, int, bool]]) -> None:
        """Align two peptides from the N-terminus on cumulative mass.

        When the cumulative masses up to residue `i` of `a` and residue `j` of `b` agree within the
        cumulative tolerance, the two are paired under position `max(i, j)` and both indices move on.
        Otherwise the peptide with the lower cumulative mass takes its next residue.

        Args:
            mass_a_da: The residue masses of the target, in Daltons.
            mass_b_da: The residue masses of the prediction, in Daltons.
            pairs: Position to `(i, j, matched)`, filled in place.
        """
        cumulative_a_da, cumulative_b_da, i, j = 0.0, 0.0, 0, 0
        while i < len(mass_a_da) and j < len(mass_b_da):
            # `b` is the prediction: a relative tolerance is taken against its mass.
            if self._within(
                (cumulative_a_da + mass_a_da[i]) - (cumulative_b_da + mass_b_da[j]),
                cumulative_b_da + mass_b_da[j],
                self.cum_mass_threshold,
                self.cum_mass_units,
            ):
                pairs[max(i, j)] = (i, j, self._within(mass_a_da[i] - mass_b_da[j], mass_b_da[j], self.ind_mass_threshold, self.ind_mass_units))
                cumulative_a_da, cumulative_b_da, i, j = cumulative_a_da + mass_a_da[i], cumulative_b_da + mass_b_da[j], i + 1, j + 1
            elif cumulative_b_da + mass_b_da[j] > cumulative_a_da + mass_a_da[i]:
                cumulative_a_da, i = cumulative_a_da + mass_a_da[i], i + 1
            else:
                cumulative_b_da, j = cumulative_b_da + mass_b_da[j], j + 1

    def _align_from_end(self, mass_a_da: list[float], mass_b_da: list[float], pairs: dict[int, tuple[int, int, bool]], stop: int) -> None:
        """Align two peptides from the C-terminus on cumulative mass, back to position `stop`.

        The walk is `_align_from_start` run from the last residues. A pair it makes replaces the one
        already stored at the same position.

        Args:
            mass_a_da: The residue masses of the target, in Daltons.
            mass_b_da: The residue masses of the prediction, in Daltons.
            pairs: The pairs from `_align_from_start`, updated in place.
            stop: The first position the N-terminal walk did not match. Neither index goes below it.
        """
        cumulative_a_da, cumulative_b_da, i, j = 0.0, 0.0, len(mass_a_da) - 1, len(mass_b_da) - 1
        while i >= stop and j >= stop:
            # `b` is the prediction: a relative tolerance is taken against its mass.
            if self._within(
                (cumulative_a_da + mass_a_da[i]) - (cumulative_b_da + mass_b_da[j]),
                cumulative_b_da + mass_b_da[j],
                self.cum_mass_threshold,
                self.cum_mass_units,
            ):
                pairs[max(i, j)] = (i, j, self._within(mass_a_da[i] - mass_b_da[j], mass_b_da[j], self.ind_mass_threshold, self.ind_mass_units))
                cumulative_a_da, cumulative_b_da, i, j = cumulative_a_da + mass_a_da[i], cumulative_b_da + mass_b_da[j], i - 1, j - 1
            elif cumulative_b_da + mass_b_da[j] > cumulative_a_da + mass_a_da[i]:
                cumulative_a_da, i = cumulative_a_da + mass_a_da[i], i - 1
            else:
                cumulative_b_da, j = cumulative_b_da + mass_b_da[j], j - 1

    def _get_peptide_matches(
        self,
        targets: PeptideSequences,
        predictions: PeptideSequences,
    ) -> list[bool]:
        """Whether each prediction matches its target, by the peptide rule of `compute_precision_recall`.

        A prediction matches when it has as many tokens as its target and every target residue
        matches, as `_novor_match` aligns them. An empty prediction never matches a peptide.

        Args:
            targets: Target peptides, as strings or token lists, one per spectrum.
            predictions: Predicted peptides, in the same order as `targets`.

        Returns:
            One bool per target.
        """
        matches: list[bool] = []
        for i in range(len(targets)):
            targ = self._split_peptide(targets[i])
            pred = self._split_peptide(predictions[i])
            if len(pred) > 0 and pred[0] == "":
                pred = []
            n_match = self._novor_match(targ, pred)
            matches.append(len(pred) == len(targ) and len(targ) == n_match)
        return matches


def residue_precision_recall(table: pl.DataFrame) -> pl.DataFrame:
    """Per-residue precision and recall, by token identity, from a substitution table.

    A residue's recall is the fraction of its target occurrences predicted as that same token, and
    its precision the fraction of its predicted occurrences that are that token in the target. I
    predicted as L counts against both, unlike in `aa_prec` and `aa_recall`, which match on mass.

    Args:
        table: A table from `Metrics.substitution_table`.

    Returns:
        Columns `group`, `residue`, `n_target`, `n_predicted`, `n_correct`, `precision` and
        `recall`. Precision is null for a residue never predicted, recall for one in no target.
    """
    target, predicted = pl.col("target"), pl.col("predicted")
    n_target = table.filter(target != SUBSTITUTION_GAP).group_by("group", target.alias("residue")).agg(n_target=pl.col("count").sum())
    n_predicted = table.filter(predicted != SUBSTITUTION_GAP).group_by("group", predicted.alias("residue")).agg(n_predicted=pl.col("count").sum())
    n_correct = table.filter(target == predicted).select("group", target.alias("residue"), pl.col("count").alias("n_correct"))
    return (
        n_target.join(n_predicted, on=["group", "residue"], how="full", coalesce=True)
        .join(n_correct, on=["group", "residue"], how="left")
        .with_columns(pl.col("n_target", "n_predicted", "n_correct").fill_null(0))
        .with_columns(
            precision=pl.when(pl.col("n_predicted") > 0).then(pl.col("n_correct") / pl.col("n_predicted")),
            recall=pl.when(pl.col("n_target") > 0).then(pl.col("n_correct") / pl.col("n_target")),
        )
        .select("group", "residue", "n_target", "n_predicted", "n_correct", "precision", "recall")
        .sort("group", "residue")
    )


def confusion_rates(table: pl.DataFrame, group: str = OVERALL_GROUP) -> dict[str, float]:
    """The rates of the `TRACKED_CONFUSIONS` in one group of a substitution table.

    A rate is the count of its pair over the count of every row with that target residue,
    deletions included.

    Args:
        table: A table from `Metrics.substitution_table`.
        group: The group to read.

    Returns:
        Metric name to rate, for each tracked confusion whose target residue occurs in the group.
    """
    rows = table.filter(pl.col("group") == group).select("target", "predicted", "count").iter_rows()
    counts = {(target, predicted): count for target, predicted, count in rows}
    totals: Counter[str] = Counter()
    for (target, _), count in counts.items():
        totals[target] += count
    return {
        name: counts.get((target, predicted), 0) / totals[target] for name, (target, predicted) in TRACKED_CONFUSIONS.items() if totals[target] > 0
    }


def substitution_table_path(result_file_path: str) -> str:
    """The path of the substitution table written beside a results file.

    Args:
        result_file_path: The results file, e.g. `results.csv`.

    Returns:
        The same path with `_residue_substitutions.csv` in place of its extension.
    """
    return f"{os.path.splitext(result_file_path)[0]}_residue_substitutions.csv"


# Residues with fewer target sites than this are drawn and counted, but left out of the
# recall-against-training summary: their recall is too noisy to place against a trend.
RECALL_TREND_MIN_SITES = 20
_RESIDUE_COUNT_SCHEMA = {"residue": pl.String, "spectra": pl.Int64, "peptides": pl.Int64}


def residue_training_counts(sequence_counts: pl.DataFrame, residue_set: ResidueSet) -> pl.DataFrame:
    """How many training spectra and distinct peptides carry each residue of the vocabulary.

    Only the distinct labels are tokenized, each label's tokens are remapped to the vocabulary as
    training reads them, and a token outside the vocabulary is not counted.

    Args:
        sequence_counts: Columns `sequence` (a training label) and `count` (its spectra), as from
            `SpectrumDataFrame.get_sequence_counts`.
        residue_set: The residue set of the model being trained.

    Returns:
        Columns `residue`, `spectra` and `peptides`, one row per residue that occurs, most spectra
        first. A spectrum or peptide with a residue twice counts once for it.
    """
    spectra: Counter[str] = Counter()
    peptides: Counter[str] = Counter()
    for sequence, count in sequence_counts.select("sequence", "count").iter_rows():
        tokens = set(residue_set.remap(residue_set.tokenize(sequence)))
        for token in tokens & residue_set.residue_masses.keys():
            spectra[token] += count
            peptides[token] += 1
    rows = [(residue, spectra[residue], peptides[residue]) for residue in spectra]
    return pl.DataFrame(rows, schema=_RESIDUE_COUNT_SCHEMA, orient="row").sort(["spectra", "residue"], descending=[True, False])


def _wilson_interval(successes: np.ndarray, trials: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """The Wilson score interval of each proportion `successes / trials` (trials > 0)."""
    p = successes / trials
    denominator = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denominator
    half = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    return np.clip(centre - half, 0, 1), np.clip(centre + half, 0, 1)


def fit_recall_trend(log_spectra: np.ndarray, successes: np.ndarray, trials: np.ndarray, iterations: int = 50) -> tuple[float, float] | None:
    """Fit recall = 1 / (1 + exp(-(a + b * log_spectra))), weighting each residue by its sites.

    A binomial logistic regression of each residue's correct sites on its log training spectra,
    by Newton's method.

    Args:
        log_spectra: log10 of each residue's training spectra (plus one).
        successes: Each residue's correctly predicted target sites.
        trials: Each residue's target sites.
        iterations: Newton steps at most.

    Returns:
        `(a, b)`, or None with fewer than two residues, no spread in `log_spectra`, or no
        convergence.
    """
    if len(log_spectra) < 2 or np.ptp(log_spectra) == 0:
        return None
    design = np.column_stack([np.ones_like(log_spectra), log_spectra])
    beta = np.zeros(2)
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-(design @ beta)))
        gradient = design.T @ (successes - trials * p)
        hessian = design.T @ (design * (trials * p * (1 - p))[:, None])
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return None
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            return float(beta[0]), float(beta[1])
    return None


def recall_against_training(precision_recall: pl.DataFrame, counts: pl.DataFrame, group: str = OVERALL_GROUP) -> pl.DataFrame:
    """Each residue's recall next to its training data, with the trend and where it sits against it.

    The trend is `fit_recall_trend` over the residues with at least `RECALL_TREND_MIN_SITES` target
    sites. A residue is `above` or `below` it when its 95% Wilson interval lies entirely on that
    side, `on` otherwise, and null when it has too few sites or there is no trend.

    Args:
        precision_recall: A table from `residue_precision_recall`.
        counts: A table from `residue_training_counts`.
        group: The group of `precision_recall` to read.

    Returns:
        Columns `residue`, `n_target`, `n_correct`, `recall`, `recall_low`, `recall_high`,
        `spectra`, `peptides`, `trend` and `position`, for every residue with a target site. A
        residue absent from training has 0 spectra.
    """
    table = (
        precision_recall.filter((pl.col("group") == group) & (pl.col("n_target") > 0))
        .select("residue", "n_target", "n_correct", "recall")
        .join(counts, on="residue", how="left")
        .with_columns(pl.col("spectra", "peptides").fill_null(0))
        .sort("residue")
    )
    successes = table["n_correct"].to_numpy().astype(float)
    trials = table["n_target"].to_numpy().astype(float)
    log_spectra = np.log10(table["spectra"].to_numpy().astype(float) + 1)
    low, high = _wilson_interval(successes, trials)
    enough = trials >= RECALL_TREND_MIN_SITES
    fit = fit_recall_trend(log_spectra[enough], successes[enough], trials[enough])
    trend = 1 / (1 + np.exp(-(fit[0] + fit[1] * log_spectra))) if fit is not None else np.full(len(table), np.nan)
    position = np.where(high < trend, "below", np.where(low > trend, "above", "on")).astype(object)
    position[~enough | np.isnan(trend)] = None
    return table.with_columns(
        pl.Series("recall_low", low),
        pl.Series("recall_high", high),
        pl.Series("trend", trend).fill_nan(None),
        pl.Series("position", position, dtype=pl.String),
    ).select("residue", "n_target", "n_correct", "recall", "recall_low", "recall_high", "spectra", "peptides", "trend", "position")


def recall_training_summary(table: pl.DataFrame) -> dict[str, float]:
    """Scalars of a `recall_against_training` table, over residues with enough target sites.

    Args:
        table: A table from `recall_against_training`.

    Returns:
        `spearman` (log training spectra against recall, missing with fewer than three residues or
        no spread), `residues`, `above_trend` and `below_trend`.
    """
    placed = table.filter(pl.col("n_target") >= RECALL_TREND_MIN_SITES)
    summary: dict[str, float] = {
        "residues": float(placed.height),
        "above_trend": float((placed["position"] == "above").sum()),
        "below_trend": float((placed["position"] == "below").sum()),
    }
    if placed.height >= 3 and placed["spectra"].n_unique() > 1 and placed["recall"].n_unique() > 1:
        summary["spearman"] = float(placed.select(pl.corr("spectra", "recall", method="spearman")).item())
    return summary


def metrics_from_config(residue_set: ResidueSet, config: Mapping[str, Any]) -> Metrics:
    """Build `Metrics` from the config section that declares the matching keys.

    The trainer declares them under `model`, inference at the top level, so each caller
    passes the section rather than the whole config.
    """
    return Metrics(
        residue_set,
        config.get("isotope_error_range", None),
        cum_mass_threshold=config.get("residue_cum_mass_threshold", DEFAULT_CUM_MASS_THRESHOLD),
        ind_mass_threshold=config.get("residue_ind_mass_threshold", DEFAULT_IND_MASS_THRESHOLD),
        ind_mass_units=config.get("residue_ind_mass_units", DEFAULT_IND_MASS_UNITS),
        cum_mass_units=config.get("residue_cum_mass_units", DEFAULT_CUM_MASS_UNITS),
    )

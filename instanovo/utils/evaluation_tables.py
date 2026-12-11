"""Evaluation results that are tables rather than single numbers.

Each table has a `group` column: `all` for the whole evaluation set, then one block per
validation group. `MLFlowTracker.log_evaluation_tables` logs them to fixed artifact paths, so logging
again (at each validation during training) overwrites the previous table.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from instanovo.types.sequences import Confidences, PeptideSequences
from instanovo.utils.metric_keys import metric_key
from instanovo.utils.metrics import Metrics

if TYPE_CHECKING:
    from matplotlib.figure import Figure

ALL_GROUPS = "all"

# Upper edges (inclusive) of the peptide length bins, in residues, longer peptides share one last bin.
LENGTH_BIN_EDGES = (8, 10, 12, 15, 20, 25, 30)

CALIBRATION_BINS = 10


def length_bin_labels(edges: Sequence[int] = LENGTH_BIN_EDGES) -> list[str]:
    """Labels of the peptide length bins, shortest first: `1-8`, `9-10`, ..., `31+` for the defaults."""
    lowers = [1, *(edge + 1 for edge in edges)]
    return [f"{low}-{high}" if low != high else str(low) for low, high in zip(lowers, edges, strict=False)] + [f"{edges[-1] + 1}+"]


def spectrum_outcomes(metrics: Metrics, targets: PeptideSequences, predictions: PeptideSequences) -> pl.DataFrame:
    """How each prediction scores against its target, one row per spectrum.

    Args:
        metrics: Matches residues, as for `aa_recall` and `pep_recall`.
        targets: The target peptides.
        predictions: The predicted peptides, in the same order, empty for no prediction.

    Returns:
        Columns `length` (target residues, not counting N-terminal modifications), `target_tokens`,
        `matched` (matched residues), `has_prediction` and `correct` (the peptide matches).
    """
    n_targ, n_pred, n_match, pep_match = metrics._match_counts(targets, predictions)
    lengths = [sum(1 for token in tokens if token[:1].isalpha()) if isinstance(tokens, list) else 0 for tokens in metrics._split_sequences(targets)]
    return pl.DataFrame(
        {
            "length": np.asarray(lengths, dtype=np.int64),
            "target_tokens": np.asarray(n_targ, dtype=np.int64),
            "matched": np.asarray(n_match, dtype=np.int64),
            "has_prediction": np.asarray(n_pred) > 0,
            "correct": np.asarray(pep_match, dtype=bool),
        }
    )


def _by_group(frame: pl.DataFrame, groups: Sequence[str] | None, table: Callable[[pl.DataFrame], pl.DataFrame]) -> pl.DataFrame:
    """Apply `table` to the whole frame (group `all`) and then to each group, and stack the results."""
    parts = [table(frame).select(pl.lit(ALL_GROUPS).alias("group"), pl.all())]
    if groups is not None:
        group_series = pl.Series("group", [str(group) for group in groups])
        for group in group_series.unique(maintain_order=True):
            parts.append(table(frame.filter(group_series == group)).select(pl.lit(group).alias("group"), pl.all()))
    return pl.concat(parts)


def _recall(frame: pl.DataFrame, key: str) -> pl.DataFrame:
    return (
        frame.group_by(key)
        .agg(
            pl.len().alias("n"),
            (pl.col("correct").sum() / pl.len()).alias("pep_recall"),
            (pl.col("matched").sum() / pl.col("target_tokens").sum()).alias("aa_recall"),
        )
        .with_columns(pl.col("n").cast(pl.Int64))
        .sort(key)
    )


def recall_by_length(outcomes: pl.DataFrame, groups: Sequence[str] | None = None, edges: Sequence[int] = LENGTH_BIN_EDGES) -> pl.DataFrame:
    """Peptide and residue recall in each target length bin.

    Args:
        outcomes: From `spectrum_outcomes`.
        groups: The validation group of each spectrum, or None for the whole set only.
        edges: Upper edges (inclusive) of the length bins, in residues.

    Returns:
        Columns `group`, `length_bin`, `n` (spectra), `pep_recall` and `aa_recall`, only bins with
        spectra appear, shortest first.
    """
    labels = length_bin_labels(edges)
    binned = outcomes.with_columns(pl.Series("bin_index", np.searchsorted(np.asarray(edges), outcomes["length"].to_numpy(), side="left")))

    def table(frame: pl.DataFrame) -> pl.DataFrame:
        recall = _recall(frame, "bin_index")
        return recall.select(
            pl.col("bin_index").replace_strict(dict(enumerate(labels)), return_dtype=pl.String).alias("length_bin"), "n", "pep_recall", "aa_recall"
        )

    return _by_group(binned, groups, table)


def recall_by_charge(outcomes: pl.DataFrame, charges: Sequence[int] | np.ndarray, groups: Sequence[str] | None = None) -> pl.DataFrame:
    """Peptide and residue recall at each precursor charge.

    Args:
        outcomes: From `spectrum_outcomes`.
        charges: The precursor charge of each spectrum.
        groups: The validation group of each spectrum, or None for the whole set only.

    Returns:
        Columns `group`, `charge`, `n` (spectra), `pep_recall` and `aa_recall`, lowest charge first.
    """
    charged = outcomes.with_columns(pl.Series("charge", np.asarray(charges)).cast(pl.Int64, strict=False))
    return _by_group(charged, groups, lambda frame: _recall(frame, "charge").select("charge", "n", "pep_recall", "aa_recall"))


def calibration(outcomes: pl.DataFrame, confidence: Confidences, groups: Sequence[str] | None = None, n_bins: int = CALIBRATION_BINS) -> pl.DataFrame:
    """Observed peptide precision against confidence, in equal-width confidence bins.

    Only spectra with a prediction and a confidence count. Bin `b` holds confidences in
    `[b / n_bins, (b + 1) / n_bins)`, the last bin also holds a confidence of 1.

    Args:
        outcomes: From `spectrum_outcomes`.
        confidence: The confidence of each prediction, between 0 and 1.
        groups: The validation group of each spectrum, or None for the whole set only.
        n_bins: The number of bins.

    Returns:
        Columns `group`, `bin_lower`, `bin_upper`, `n` (predictions), `mean_confidence` and
        `pep_precision`, only bins with predictions appear, lowest first.
    """
    conf = np.asarray(confidence, dtype=float)
    scored = outcomes.with_columns(
        pl.Series("confidence", conf),
        pl.Series("bin_index", np.clip(np.floor(np.nan_to_num(conf) * n_bins), 0, n_bins - 1).astype(np.int64)),
        pl.Series("scored", outcomes["has_prediction"].to_numpy() & ~np.isnan(conf)),
    )

    def table(frame: pl.DataFrame) -> pl.DataFrame:
        return (
            frame.filter(pl.col("scored"))
            .group_by("bin_index")
            .agg(
                pl.len().cast(pl.Int64).alias("n"),
                pl.col("confidence").mean().alias("mean_confidence"),
                pl.col("correct").mean().alias("pep_precision"),
            )
            .sort("bin_index")
            .select(
                (pl.col("bin_index") / n_bins).alias("bin_lower"),
                ((pl.col("bin_index") + 1) / n_bins).alias("bin_upper"),
                "n",
                "mean_confidence",
                "pep_precision",
            )
        )

    return _by_group(scored, groups, table)


def expected_calibration_error(calibration_table: pl.DataFrame) -> dict[str, float]:
    """Expected calibration error (ECE) of each group in a calibration table.

    `ECE = sum over bins of (n_b / N) * |pep_precision_b - mean_confidence_b|`, where `n_b` is the
    number of predictions in bin `b` and `N` the number in all bins.

    Args:
        calibration_table: From `calibration`.

    Returns:
        The ECE of each group with predictions, keyed by group.
    """
    errors = (
        calibration_table.group_by("group", maintain_order=True)
        .agg((((pl.col("pep_precision") - pl.col("mean_confidence")).abs() * pl.col("n")).sum() / pl.col("n").sum()).alias("ece"))
        .filter(pl.col("ece").is_finite())
    )
    return dict(zip(errors["group"].to_list(), errors["ece"].to_list(), strict=True))


def refinement_flips(
    metrics: Metrics,
    targets: PeptideSequences,
    unrefined: PeptideSequences,
    refined: PeptideSequences,
    groups: Sequence[str] | None = None,
) -> pl.DataFrame:
    """How refinement changes whether each prediction is correct.

    Args:
        metrics: Matches peptides, as for `pep_recall`.
        targets: The target peptides.
        unrefined: The predictions before refinement, in the same order.
        refined: The predictions after refinement.
        groups: The validation group of each spectrum, or None for the whole set only.

    Returns:
        Columns `group`, `n`, the counts `wrong_to_right`, `right_to_wrong`, `right_to_right` and
        `wrong_to_wrong`, and the rates `wrong_to_right_rate` (of the predictions wrong before
        refinement, the fraction refinement makes right) and `right_to_wrong_rate` (of those right
        before, the fraction it makes wrong). A rate is null when its denominator is 0.
    """
    before = spectrum_outcomes(metrics, targets, unrefined)["correct"]
    after = spectrum_outcomes(metrics, targets, refined)["correct"]
    flips = pl.DataFrame({"before": before, "after": after})

    def table(frame: pl.DataFrame) -> pl.DataFrame:
        counts = frame.select(
            pl.len().cast(pl.Int64).alias("n"),
            (~pl.col("before") & pl.col("after")).sum().cast(pl.Int64).alias("wrong_to_right"),
            (pl.col("before") & ~pl.col("after")).sum().cast(pl.Int64).alias("right_to_wrong"),
            (pl.col("before") & pl.col("after")).sum().cast(pl.Int64).alias("right_to_right"),
            (~pl.col("before") & ~pl.col("after")).sum().cast(pl.Int64).alias("wrong_to_wrong"),
        )
        wrong_before = pl.col("wrong_to_right") + pl.col("wrong_to_wrong")
        right_before = pl.col("right_to_wrong") + pl.col("right_to_right")
        return counts.with_columns(
            pl.when(wrong_before > 0).then(pl.col("wrong_to_right") / wrong_before).otherwise(None).alias("wrong_to_right_rate"),
            pl.when(right_before > 0).then(pl.col("right_to_wrong") / right_before).otherwise(None).alias("right_to_wrong_rate"),
        )

    return _by_group(flips, groups, table)


def evaluation_tables(
    metrics: Metrics,
    targets: PeptideSequences,
    predictions: PeptideSequences,
    confidence: Confidences,
    groups: Sequence[str] | None = None,
    charges: Sequence[int] | np.ndarray | None = None,
) -> dict[str, pl.DataFrame]:
    """Recall by length and by charge, and calibration, keyed by table name.

    Args:
        metrics: Matches residues and peptides.
        targets: The target peptides.
        predictions: The predicted peptides, in the same order.
        confidence: The confidence of each prediction.
        groups: The validation group of each spectrum, or None for the whole set only.
        charges: The precursor charge of each spectrum, without it there is no `recall_by_charge`.

    Returns:
        `recall_by_length`, `recall_by_charge` (when charges are given) and `calibration`.
    """
    outcomes = spectrum_outcomes(metrics, targets, predictions)
    tables = {"recall_by_length": recall_by_length(outcomes, groups)}
    if charges is not None:
        tables["recall_by_charge"] = recall_by_charge(outcomes, charges, groups)
    tables["calibration"] = calibration(outcomes, confidence, groups)
    return tables


def evaluation_scalars(tables: Mapping[str, pl.DataFrame], prefix: str) -> dict[str, float]:
    """The scalar summaries of evaluation tables, leaving out any that is undefined.

    Args:
        tables: The tables, keyed by name, as from `evaluation_tables` and `refinement_flips`.
        prefix: The metric prefix, e.g. `eval` or `predict`.

    Returns:
        `<prefix>/ece` and `<prefix>/<group>_ece` from a `calibration` table, and
        `<prefix>/refinement_wrong_to_right_rate` and `<prefix>/refinement_right_to_wrong_rate`
        from a `refinement_flips` table, keyed by metric name. None is NaN or null.
    """
    scalars: dict[str, float | None] = {}
    if "calibration" in tables:
        for group, ece in expected_calibration_error(tables["calibration"]).items():
            scalars[metric_key(prefix, "ece", None if group == ALL_GROUPS else group)] = ece
    if "refinement_flips" in tables:
        overall = tables["refinement_flips"].filter(pl.col("group") == ALL_GROUPS).row(0, named=True)
        scalars[metric_key(prefix, "refinement_wrong_to_right_rate")] = overall["wrong_to_right_rate"]
        scalars[metric_key(prefix, "refinement_right_to_wrong_rate")] = overall["right_to_wrong_rate"]
    return {tag: float(value) for tag, value in scalars.items() if value is not None and np.isfinite(value)}


def plot_calibration(calibration_table: pl.DataFrame) -> Figure:
    """Plot observed peptide precision against mean confidence, one line per group.

    Args:
        calibration_table: From `calibration`.

    Returns:
        The figure.
    """
    from matplotlib.figure import Figure

    errors = expected_calibration_error(calibration_table)
    fig = Figure(figsize=(6, 6))
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="perfectly calibrated")
    for group in calibration_table["group"].unique(maintain_order=True):
        group_table = calibration_table.filter(pl.col("group") == group)
        label = f"{group} (ECE {errors[group]:.3f})" if group in errors else str(group)
        ax.plot(group_table["mean_confidence"].to_numpy(), group_table["pep_precision"].to_numpy(), marker="o", linewidth=1, label=label)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("peptide precision")
    ax.set_title("Calibration")
    ax.grid(alpha=0.3)
    ax.legend(fontsize="small")
    fig.tight_layout()
    return fig

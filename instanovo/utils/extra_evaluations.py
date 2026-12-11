"""Extra evaluations that a distribution of InstaNovo can add to prediction and validation runs.

An evaluation is a callable registered under a name with `register_evaluation`. It receives the
target and predicted peptides as token lists, and the residue set of the model, and returns scalar
metrics and, optionally, a table. `run_extra_evaluations` runs every registered evaluation over all
predictions and per group, logs the scalars to MLflow, and writes each table to one artifact path
that is overwritten on every call, so repeated validations never pile up files.

Evaluations can also come from an optional `instanovo._evaluation_plugins` module, which registers
them when imported. Not every distribution of this package ships one.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import polars as pl

from instanovo.__init__ import console
from instanovo.types.sequences import Token
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.metric_keys import metric_key

if TYPE_CHECKING:
    from instanovo.common.tracking import MLFlowTracker
    from instanovo.utils.metrics import Metrics
    from instanovo.utils.residues import ResidueSet

logger = ColorLog(console, __name__).logger

_PLUGIN_MODULE = "instanovo._evaluation_plugins"


@dataclass(frozen=True)
class EvaluationResult:
    """What an extra evaluation reports.

    Args:
        scalars: Metric name to value. Each is added to the results.
        table: An optional table, logged to MLflow as a CSV artifact.
        logged: The scalars to log to MLflow as metrics, overall and per group, None logs every one.
            An evaluation with many scalars can keep MLflow to its headline numbers this way and put
            the rest in its table, where they are still logged, once per call.
        params: Values that describe the evaluation rather than the model, such as how many
            predictions it graded. Added to the results, and logged to MLflow once as run
            parameters instead of as a flat metric at every step.
    """

    scalars: dict[str, float]
    table: pl.DataFrame | None = None
    logged: frozenset[str] | None = None
    params: dict[str, float] = field(default_factory=dict)


@runtime_checkable
class Evaluation(Protocol):
    """An extra evaluation of predicted peptides against their targets."""

    def __call__(
        self,
        targets: list[list[Token]],
        predictions: list[list[Token]],
        residue_set: ResidueSet,
        *,
        validation: bool,
    ) -> EvaluationResult:
        """Evaluate predictions against targets.

        Args:
            targets: The target peptides, as token lists.
            predictions: The predicted peptides, as token lists, empty for no prediction.
            residue_set: The residue set of the model that made the predictions.
            validation: True during training validation, where an evaluation may subsample to
                stay cheap, False in prediction runs.

        Returns:
            The scalars and optional table to log.
        """
        ...


_EVALUATIONS: dict[str, Evaluation] = {}
_plugins_loaded = False


def register_evaluation(name: str, evaluation: Evaluation) -> None:
    """Register an extra evaluation under `name`, which prefixes its metric names.

    Args:
        name: A short name, e.g. `similarity`, it must be unique.
        evaluation: The evaluation to run.

    Raises:
        ValueError: If an evaluation is already registered under `name`.
    """
    if name in _EVALUATIONS:
        raise ValueError(f"An evaluation is already registered as '{name}'.")
    _EVALUATIONS[name] = evaluation


def registered_evaluations() -> dict[str, Evaluation]:
    """The registered evaluations, after loading the optional plugin module once.

    Returns:
        Name to evaluation.

    Raises:
        ModuleNotFoundError: If the plugin module exists but one of its own imports is missing.
    """
    global _plugins_loaded
    if not _plugins_loaded:
        _plugins_loaded = True
        # The built-in evaluations register themselves when imported.
        import instanovo.utils.sequence_evaluations  # noqa: F401

        try:
            importlib.import_module(_PLUGIN_MODULE)
        except ModuleNotFoundError as error:
            # Only the plugin module itself may be absent, a missing import inside it is a bug.
            if error.name != _PLUGIN_MODULE:
                raise
    return dict(_EVALUATIONS)


def _log_params_once(tracker: MLFlowTracker, params: dict[str, float]) -> None:
    """Log run parameters the first time they are seen: MLflow refuses to change a logged parameter."""
    seen: set[str] = tracker.__dict__.setdefault("_extra_evaluation_params", set())
    new = {key: value for key, value in params.items() if key not in seen}
    if new:
        tracker.log_params(new)
        seen.update(new)


def run_extra_evaluations(
    metrics: Metrics,
    targets: Sequence[Any],
    predictions: Sequence[Any],
    groups: Sequence[str] | None,
    tracker: MLFlowTracker | None,
    prefix: str,
    step: int | None = None,
    validation: bool = False,
) -> dict[str, float]:
    """Run every registered evaluation over all predictions and per group, and log the results.

    Args:
        metrics: The run's metrics, whose residue set tokenizes the peptides.
        targets: The target peptides, as strings or token lists.
        predictions: The predicted peptides, as strings or token lists, anything else counts as
            no prediction.
        groups: The group of each prediction, or None.
        tracker: Where to log, or None to only return the scalars.
        prefix: The metric prefix, e.g. `predict` or `eval`.
        step: The step to log scalars at.
        validation: Whether this is a training validation.

    Returns:
        The scalars, named `<name>_<metric>` overall and `<group>_<name>_<metric>` per group.
    """
    evaluations = registered_evaluations()
    if not evaluations:
        return {}

    def tokens(peptide: Any) -> list[Token]:
        return list(metrics._split_peptide(peptide)) if isinstance(peptide, (str, list)) else []

    target_tokens = [tokens(t) for t in targets]
    prediction_tokens = [tokens(p) for p in predictions]
    subsets: dict[str | None, list[int]] = {None: list(range(len(target_tokens)))}
    if groups is not None:
        for index, group in enumerate(groups):
            if group != "no_group":
                subsets.setdefault(str(group), []).append(index)

    results: dict[str, float] = {}
    for name, evaluation in evaluations.items():
        tables = []
        for group, indices in subsets.items():
            if not indices:
                continue
            result = evaluation(
                [target_tokens[i] for i in indices],
                [prediction_tokens[i] for i in indices],
                metrics.residue_set,
                validation=validation,
            )
            for key, value in result.scalars.items():
                results[f"{name}_{key}" if group is None else f"{group}_{name}_{key}"] = value
                if tracker is not None and (result.logged is None or key in result.logged):
                    tracker.log_scalar(metric_key(prefix, key, group, evaluation=name), value, step)
            for key, value in result.params.items():
                results[f"{name}_{key}" if group is None else f"{group}_{name}_{key}"] = value
            if tracker is not None and result.params:
                _log_params_once(
                    tracker,
                    {metric_key(prefix, key, group, evaluation=name): value for key, value in result.params.items()},
                )
            if result.table is not None:
                tables.append(result.table.with_columns(pl.lit(group or "all").alias("group")))
        if tables and tracker is not None:
            # One path per evaluation, overwritten every time: the latest table, never a pile of them.
            tracker.log_text(f"evaluation/{prefix}_{name}.csv", pl.concat(tables, how="diagonal_relaxed").write_csv())
    return results

"""MLflow metric names: one section for the whole evaluation set and one per validation or prediction group.

MLflow's chart view groups metrics into sections by the part of the name before the first `/`. So the scope goes
there, and the metric after it:

| What | Name | Section |
|---|---|---|
| Whole set, core metric | `eval/pep_recall` | `eval` |
| Whole set, extra evaluation | `eval/identity.pep_recall_il` | `eval` |
| One group, core metric | `eval_acpt/pep_recall` | `eval_acpt` |
| One group, extra evaluation | `eval_acpt/identity.pep_recall_il` | `eval_acpt` |

Prediction runs use `predict` and `predict_<group>` the same way. A group's metrics carry the same names as the whole
set's, so `eval/pep_recall` and `eval_acpt/pep_recall` sit at the same place in their sections.
"""

from __future__ import annotations


def metric_key(prefix: str, metric: str, group: str | None = None, evaluation: str | None = None) -> str:
    """The MLflow name of a metric.

    Args:
        prefix: `eval` for validation during training, `predict` for prediction runs.
        metric: The metric, e.g. `pep_recall`.
        group: The validation or prediction group, None for the whole set.
        evaluation: The extra evaluation that computed it, e.g. `identity`, None for a core metric.

    Returns:
        `<prefix>[_<group>]/[<evaluation>.]<metric>`.
    """
    section = prefix if group is None else f"{prefix}_{group}"
    name = metric if evaluation is None else f"{evaluation}.{metric}"
    return f"{section}/{name}"

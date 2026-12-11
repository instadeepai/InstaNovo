"""MLflow metric names: the scope before the first `/`, the metric after it."""

from __future__ import annotations

import pytest

from instanovo.utils.metric_keys import metric_key


@pytest.mark.parametrize(
    ("group", "evaluation", "expected"),
    [
        (None, None, "eval/pep_recall"),
        (None, "identity", "eval/identity.pep_recall"),
        ("acpt", None, "eval_acpt/pep_recall"),
        ("acpt", "identity", "eval_acpt/identity.pep_recall"),
    ],
)
def test_the_scope_is_the_section(group: str | None, evaluation: str | None, expected: str) -> None:
    """The whole set and each group are one section each, and a group's metric keeps the whole set's name."""
    key = metric_key("eval", "pep_recall", group, evaluation)
    assert key == expected
    assert key.count("/") == 1
    assert key.split("/")[1] == metric_key("eval", "pep_recall", None, evaluation).split("/")[1]

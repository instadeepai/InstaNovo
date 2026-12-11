"""Extra evaluations: registration, the optional plugin module, and what gets logged."""

from __future__ import annotations

import sys
from typing import Any
from unittest.mock import MagicMock

import polars as pl
import pytest

import instanovo.utils.extra_evaluations as extra
from instanovo.common.tracking import MLFlowTracker
from instanovo.utils.extra_evaluations import EvaluationResult, register_evaluation, registered_evaluations, run_extra_evaluations
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet
from tests.residue_masses import residue_masses

RESIDUES = ResidueSet(residue_masses("A", "P", "E", "K"))


@pytest.fixture()
def no_evaluations(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """An empty registry with the plugin module treated as already loaded."""
    registry: dict[str, Any] = {}
    monkeypatch.setattr(extra, "_EVALUATIONS", registry)
    monkeypatch.setattr(extra, "_plugins_loaded", True)
    return registry


def _count_identical(targets: list[list[str]], predictions: list[list[str]], residue_set: ResidueSet, *, validation: bool) -> EvaluationResult:
    same = sum(t == p for t, p in zip(targets, predictions, strict=True))
    return EvaluationResult(
        scalars={"identical": same / len(targets), "validation": float(validation)},
        table=pl.DataFrame({"identical": [same], "total": [len(targets)]}),
    )


def test_nothing_registered_logs_nothing(no_evaluations: dict[str, Any]) -> None:
    """Without evaluations the hook is a no-op."""
    tracker = MagicMock(spec=MLFlowTracker)
    assert run_extra_evaluations(Metrics(RESIDUES), ["PEK"], ["PEK"], None, tracker, prefix="predict") == {}
    tracker.log_scalar.assert_not_called()


def test_a_name_registers_once(no_evaluations: dict[str, Any]) -> None:
    """Two evaluations can't share a name, which prefixes their metrics."""
    register_evaluation("same", _count_identical)
    with pytest.raises(ValueError, match="already registered"):
        register_evaluation("same", _count_identical)


def test_scalars_are_logged_overall_and_per_group_and_the_table_once(no_evaluations: dict[str, Any]) -> None:
    """Scalars go to MLflow and the results, the table goes to one artifact path per evaluation."""
    register_evaluation("same", _count_identical)
    tracker = MagicMock(spec=MLFlowTracker)
    results = run_extra_evaluations(
        Metrics(RESIDUES),
        ["PEK", "PEK", "AAK", "PEK"],
        ["PEK", "PAK", "AAK", float("nan")],
        ["g1", "g1", "g2", "no_group"],
        tracker,
        prefix="eval",
        step=7,
        validation=True,
    )
    assert results["same_identical"] == pytest.approx(2 / 4)
    assert results["g1_same_identical"] == pytest.approx(1 / 2)
    assert results["g2_same_identical"] == pytest.approx(1.0)
    assert "no_group_same_identical" not in results
    assert results["same_validation"] == 1.0
    logged = {call.args[0]: call.args[1:] for call in tracker.log_scalar.call_args_list}
    assert logged["eval/same.identical"] == (0.5, 7)
    assert logged["eval_g1/same.identical"] == (0.5, 7)
    tracker.log_text.assert_called_once()
    path, text = tracker.log_text.call_args.args
    assert path == "evaluation/eval_same.csv"
    assert pl.read_csv(text.encode())["group"].to_list() == ["all", "g1", "g2"]


def test_a_missing_plugin_module_is_fine(monkeypatch: pytest.MonkeyPatch, no_evaluations: dict[str, Any]) -> None:
    """A distribution without the plugin module just has no extra evaluations."""
    monkeypatch.setattr(extra, "_plugins_loaded", False)
    monkeypatch.setitem(sys.modules, "instanovo._evaluation_plugins", None)
    assert registered_evaluations() == {}


def test_a_broken_plugin_module_is_not_hidden(monkeypatch: pytest.MonkeyPatch, no_evaluations: dict[str, Any]) -> None:
    """A plugin module that exists but can't import its own dependencies raises, rather than silently doing nothing."""
    monkeypatch.setattr(extra, "_plugins_loaded", False)

    def broken(name: str) -> None:
        raise ModuleNotFoundError("No module named 'some_dependency'", name="some_dependency")

    monkeypatch.setattr(extra.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="some_dependency"):
        registered_evaluations()


def test_only_the_named_scalars_are_logged(no_evaluations: dict[str, Any]) -> None:
    """`logged` keeps MLflow to the headline scalars, every scalar still reaches the results."""

    def two(targets: list[list[str]], predictions: list[list[str]], residue_set: Any, *, validation: bool) -> EvaluationResult:
        return EvaluationResult(scalars={"headline": 1.0, "detail": 2.0}, logged=frozenset({"headline"}))

    register_evaluation("two", two)
    tracker = MagicMock(spec=MLFlowTracker)
    results = run_extra_evaluations(Metrics(RESIDUES), ["PEK", "PEK"], ["PEK", "PEK"], ["g1", "g2"], tracker, prefix="eval")

    assert results["two_detail"] == 2.0 and results["g1_two_detail"] == 2.0
    tags = {call.args[0] for call in tracker.log_scalar.call_args_list}
    assert tags == {"eval/two.headline", "eval_g1/two.headline", "eval_g2/two.headline"}


def test_params_are_logged_once_and_added_to_the_results(no_evaluations: dict[str, Any]) -> None:
    """A run parameter goes to MLflow the first time only, overall and per group, and into the results every time."""

    def counted(targets: list[list[str]], predictions: list[list[str]], residue_set: Any, *, validation: bool) -> EvaluationResult:
        return EvaluationResult(scalars={"x": 1.0}, params={"graded": float(len(targets))})

    register_evaluation("counted", counted)
    tracker = MagicMock(spec=MLFlowTracker)
    for _ in range(2):
        results = run_extra_evaluations(Metrics(RESIDUES), ["PEK"] * 3, ["PEK"] * 3, ["g1", "g1", "g2"], tracker, prefix="eval")

    assert results["counted_graded"] == 3.0 and results["g1_counted_graded"] == 2.0
    logged: dict[str, float] = {}
    for call in tracker.log_params.call_args_list:
        assert not logged.keys() & call.args[0].keys(), "a parameter was logged twice"
        logged |= call.args[0]
    assert logged == {"eval/counted.graded": 3.0, "eval_g1/counted.graded": 2.0, "eval_g2/counted.graded": 1.0}
    assert not any("graded" in call.args[0] for call in tracker.log_scalar.call_args_list)

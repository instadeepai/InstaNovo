"""`scripts/derive_suppressed_residues.py` rebuilds the suppression list from per-residue recall."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from instanovo.utils.residues import ResidueSet

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "derive_suppressed_residues.py"
RESIDUES = ROOT / "instanovo" / "configs" / "residues" / "v1.3.0.yaml"
LOW_RECALL = ROOT / "instanovo" / "configs" / "inference" / "suppression" / "low_recall.yaml"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    """The script, loaded from its path."""
    spec = importlib.util.spec_from_file_location("derive_suppressed_residues", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run(
    script: ModuleType,
    tmp_path: Path,
    rows: list[tuple[str, str]],
    current: list[str],
    monkeypatch: pytest.MonkeyPatch,
    residues: Path = RESIDUES,
) -> list[str]:
    predictions = tmp_path / "eval.csv"
    with predictions.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["targets", "predictions"])
        writer.writerows(rows)
    current_path = tmp_path / "current.yaml"
    current_path.write_text(yaml.safe_dump({"suppressed_residues": current}))
    output = tmp_path / "out.yaml"
    argv = [
        "derive",
        "--predictions",
        str(predictions),
        "--checkpoint",
        "x.ckpt",
        "--residues",
        str(residues),
        "--current",
        str(current_path),
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    text = output.read_text()
    assert text.startswith("# @package _global_\n")
    return list(yaml.safe_load(text)["suppressed_residues"])


def test_recall_decides_with_enough_occurrences(script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Low recall suppresses, high recall frees, too few occurrences keeps the current setting."""
    rows = (
        [("PEPM[UNIMOD:35]K", "PEPM[UNIMOD:35]K")] * 30  # recalled
        + [("PEPQ[UNIMOD:7]K", "PEPEK")] * 25  # never recalled
        + [("PEPC[UNIMOD:4]K", "PEPC[UNIMOD:4]K")] * 25  # recalled, currently suppressed
        + [("PEPN[UNIMOD:7]K", "PEPDK")] * 3  # too rare to judge, currently suppressed
    )
    suppressed = _run(script, tmp_path, rows, ["(+25.98)", "C[UNIMOD:4]", "N[UNIMOD:7]"], monkeypatch)

    assert suppressed[0] == "(+25.98)"
    assert "Q[UNIMOD:7]" in suppressed
    assert "N[UNIMOD:7]" in suppressed
    assert "C[UNIMOD:4]" not in suppressed
    assert "M[UNIMOD:35]" not in suppressed


def test_unmodified_amino_acids_are_never_suppressed(script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An amino acid with low recall, such as I written as L, stays allowed."""
    suppressed = _run(script, tmp_path, [("PEPIK", "PEPWK")] * 30, ["(+25.98)"], monkeypatch)

    assert "I" not in suppressed


def test_the_written_option_sets_the_shipped_options_keys(script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The predictor reads `suppress_only_known_residues` without a fallback, so a rewritten option must set it."""
    _run(script, tmp_path, [("PEPTIDEK", "PEPTIDEK")], ["(+25.98)"], monkeypatch)
    written = yaml.safe_load((tmp_path / "out.yaml").read_text())
    shipped = yaml.safe_load(LOW_RECALL.read_text())

    assert written.keys() == shipped.keys()
    assert written["suppress_only_known_residues"] is True


def test_selenocysteine_is_judged_like_a_modified_residue(script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """U isn't one of the 20 standard amino acids: missing it suppresses it, and too little evidence keeps it suppressed."""
    rare = _run(script, tmp_path, [("PEPUK", "PEPCK")] * 3, ["(+25.98)", "U"], monkeypatch)
    missed = _run(script, tmp_path, [("PEPUK", "PEPCK")] * 25, ["(+25.98)"], monkeypatch)

    assert "U" in rare
    assert "U" in missed


def test_a_rare_residue_predicted_correctly_is_allowed(script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A few occurrences, all recalled and never predicted wrongly, are enough to allow a residue."""
    suppressed = _run(script, tmp_path, [("PEPUK", "PEPUK")] * 3, ["(+25.98)", "U"], monkeypatch)

    assert "U" not in suppressed


def test_a_residue_predicted_mostly_wrongly_is_suppressed(script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Recalling its few targets doesn't save a residue that is mostly predicted where it isn't."""
    rows = [("PEPM[UNIMOD:35]K", "PEPM[UNIMOD:35]K")] * 2 + [("PEPMK", "PEPM[UNIMOD:35]K")] * 100
    suppressed = _run(script, tmp_path, rows, ["(+25.98)"], monkeypatch)

    assert "M[UNIMOD:35]" in suppressed


def test_selenocysteine_with_enough_data_and_recall_is_allowed(script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Once a checkpoint predicts U well over enough occurrences, U comes off the list it is on today."""
    suppressed = _run(script, tmp_path, [("PEPUK", "PEPUK")] * 25, ["(+25.98)", "U"], monkeypatch)

    assert "U" not in suppressed


def test_amino_acids_beyond_the_standard_twenty_are_judged_on_recall(script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A vocabulary with more amino acids, here pyrrolysine (O), works, O is judged like a modified residue."""
    residues = tmp_path / "residues.yaml"
    masses = yaml.safe_load(RESIDUES.read_text())["residues"]
    residues.write_text(yaml.safe_dump({"residues": {**masses, "O": 237.147727}}))

    missed = _run(script, tmp_path, [("PEPOK", "PEPWK")] * 25, ["(+25.98)"], monkeypatch, residues=residues)
    learned = _run(script, tmp_path, [("PEPOK", "PEPOK")] * 25, ["(+25.98)", "O"], monkeypatch, residues=residues)

    assert "O" in missed
    assert "O" not in learned


def test_isoleucine_and_leucine_are_distinct(script: ModuleType) -> None:
    """A target I predicted as L is not recalled: the model calls I and L better than chance."""
    residue_set = ResidueSet(residue_masses=yaml.safe_load(RESIDUES.read_text())["residues"])
    in_targets, recalled, _ = script.count_recall([["P", "I", "K"]], [["P", "L", "K"]], residue_set)

    assert in_targets["I"] == 1
    assert recalled["I"] == 0


def test_wilson_interval_widens_with_less_evidence(script: ModuleType) -> None:
    """Zero hits in 25 trials is conclusive at the default confidence, zero in 3 is not."""
    assert script.wilson_interval(0, 25)[1] < 0.10
    assert script.wilson_interval(0, 3)[1] > 0.10
    assert script.wilson_interval(0, 0) == (0.0, 1.0)

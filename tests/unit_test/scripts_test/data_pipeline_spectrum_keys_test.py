"""The spectrum-keys step on a synthetic corpus: every way a row gets its USI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pytest

from scripts.data_pipeline import spectrum_keys


def fake_splashes(mz_col: pa.ChunkedArray, it_col: pa.ChunkedArray) -> list[str | None]:
    """A stand-in for SPLASH: the peaks as text, so equal peak lists get equal codes."""
    return [f"splash-{mz}" for mz in mz_col.to_pylist()]


@pytest.fixture
def corpus(tmp_path: Path) -> dict[str, Any]:
    """One training file with a row per source, and the provenance tables the keys come from."""
    rows: list[dict[str, Any]] = [
        # LCFM carries its USI, with an interpretation to strip.
        {"experiment_name": "runA", "usi": "mzspec:PXD1:runA:scan:5:PEPTIDEK/2", "scan": "5", "mz": [100.0]},
        # MassIVE-KB names run and scan, the raw-file list maps the run to the project hosting it.
        {"experiment_name": "MSV000001__RAW__runB", "usi": None, "scan": "controllerType=0 scan=7", "mz": [200.0]},
        # CompOmics PRIDE: from the matched USI table.
        {"experiment_name": "PXD000666_train", "usi": None, "scan": None, "mz": [300.0]},
        # AC-PT: named by pool family, traced through MaxQuant on scan, charge and retention time.
        {"experiment_name": "TUM_first_pool", "usi": None, "scan": "9", "mz": [400.0]},
        # Phospho: from the provenance table.
        {"experiment_name": "phospho_run", "usi": None, "scan": None, "mz": [500.0]},
        # No key of its own, but byte-identical to the LCFM row.
        {"experiment_name": "copy_run", "usi": None, "scan": None, "mz": [100.0]},
    ]
    train = tmp_path / "train"
    train.mkdir()
    frame = pl.DataFrame(
        {
            "experiment_name": [r["experiment_name"] for r in rows],
            "usi": [r["usi"] for r in rows],
            "scan": [r["scan"] for r in rows],
            "retention_time": [1.0, 2.0, 3.0, 10.0, 4.0, 1.0],
            "precursor_charge": [2] * len(rows),
            "precursor_mz": [500.0, 600.0, 700.0, 800.0, 900.0, 500.0],
            "sequence": ["PEPTIDEK", "SAMPLER", "LIGHTK", "PROCALK", "S[UNIMOD:21]AMPK", "PEPTIDEK"],
            "mz_array": [r["mz"] for r in rows],
            "intensity_array": [[1.0]] * len(rows),
        }
    )
    path = train / "train_0.parquet"
    frame.write_parquet(path)

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    pl.DataFrame({"corpus_file": [str(path)], "row": [2], "usi": ["mzspec:PXD000666:file3:scan:42"], "status": ["matched"]}).write_parquet(
        inputs / "compomics_usi.parquet"
    )
    pl.DataFrame({"dataset": ["massivekb"], "project": ["MSV000001"], "run": ["runB.raw"], "file_project": ["PXD9"]}).write_parquet(
        inputs / "runs.parquet"
    )
    pl.DataFrame({"source_file": [str(path)], "row": [4], "project": ["PXD5"], "file": ["phos1"], "scan": [11], "candidates": [1]}).write_parquet(
        inputs / "phospho.parquet"
    )
    pl.DataFrame(
        {
            "project": ["PXD004732"],
            "raw_file": ["01625b_GA1-TUM_first_pool_1_01_01-DDA-1h-R1"],
            "scan": [9],
            "rt": [10.001],
            "charge": [2],
            "identified": [True],
        }
    ).write_parquet(inputs / "maxquant.parquet")
    return {"train": train, "inputs": inputs, "out": tmp_path / "out", "work": tmp_path / "work"}


def test_every_source_gets_its_usi(corpus: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Each row's USI comes from its source's route, and an unkeyed copy takes the USI of the identical row."""
    monkeypatch.setattr(spectrum_keys, "splashes", fake_splashes)
    monkeypatch.setattr(spectrum_keys, "ensure_splash", lambda *_: None)
    inputs = corpus["inputs"]
    spectrum_keys.main(
        [
            "--set",
            f"train={corpus['train']}/train_*.parquet",
            "--compomics-usi",
            str(inputs / "compomics_usi.parquet"),
            "--runs",
            str(inputs / "runs.parquet"),
            "--phospho",
            str(inputs / "phospho.parquet"),
            "--maxquant",
            str(inputs / "maxquant.parquet"),
            "--workers",
            "1",
            "--output",
            str(corpus["out"]),
            "--work-dir",
            str(corpus["work"]),
        ]
    )
    keys = pl.read_parquet(corpus["out"] / "keys/train/0000.parquet").sort("row")
    assert keys.select("usi", "key_status").rows() == [
        ("mzspec:PXD1:runA:scan:5", "lcfm_usi"),
        ("mzspec:PXD9:runB:scan:7", "massivekb_named"),
        ("mzspec:PXD000666:file3:scan:42", "compomics_matched"),
        ("mzspec:PXD004732:01625b_GA1-TUM_first_pool_1_01_01-DDA-1h-R1:scan:9", "acpt_maxquant_trace"),
        ("mzspec:PXD5:phos1:scan:11", "phospho_provenance"),
        ("mzspec:PXD1:runA:scan:5", "via_splash"),
    ]
    assert keys["source"].to_list() == ["lcfm", "massivekb", "pride", "acpt", "other", "other"]
    assert keys["label_key"].to_list() == ["PEPTLDEK", "SAMPLER", "LLGHTK", "PROCALK", "SAMPK", "PEPTLDEK"]
    summary = json.loads((corpus["out"] / "summary.json").read_text())
    assert summary["via_splash"]["matched_one_usi"] == 1
    assert summary["acpt_trace"]["traced"] == 1


def test_the_splash_wheel_is_checked_before_it_is_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A wheel whose hash differs from the pin is refused, and nothing is installed without one."""
    monkeypatch.setattr(spectrum_keys.importlib.util, "find_spec", lambda _: None)
    wheel = tmp_path / "mass_spectrometry-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"not a wheel")
    with pytest.raises(ValueError, match="sha256"):
        spectrum_keys.ensure_splash(str(wheel), "0" * 64)
    with pytest.raises(ModuleNotFoundError):
        spectrum_keys.ensure_splash(None, None)

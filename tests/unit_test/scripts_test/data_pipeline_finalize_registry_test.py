"""The release registry: splits stay, and the release is added to the training releases of the kept peptides."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from scripts.data_pipeline import finalize_registry


def write_inputs(tmp: Path, registry: pl.DataFrame) -> tuple[Path, Path, Path]:
    """One training file, a list leaving out its row 2, and a registry."""
    train = tmp / "train"
    train.mkdir(parents=True)
    pl.DataFrame({"sequence": ["PEPTIDEK", "M[UNIMOD:35]PEPK", "GONEK"]}).write_parquet(train / "train_0.parquet")
    pl.DataFrame({"corpus_file": ["/elsewhere/train_0.parquet"], "row": [2]}).write_parquet(tmp / "exclude.parquet")
    registry.write_parquet(tmp / "registry.parquet")
    return train, tmp / "exclude.parquet", tmp / "registry.parquet"


def run(tmp: Path, registry: pl.DataFrame, release: str = "1.4.0") -> Path:
    """Run the step on the inputs."""
    train, exclude, path = write_inputs(tmp, registry)
    finalize_registry.main(
        ["--registry", str(path), "--release", release, "--train", str(train / "*.parquet"), "--exclude", str(exclude), "--output", str(tmp / "out")]
    )
    return tmp / "out"


def splits(**split: str) -> pl.DataFrame:
    """A registry with only ``peptide`` and ``split``."""
    return pl.DataFrame({"peptide": list(split), "split": list(split.values())})


def test_kept_peptides_list_the_release(tmp_path: Path) -> None:
    """A train peptide whose only row is left out, or with no row at all, stays train without the release."""
    out = run(tmp_path, splits(PEPTLDEK="train", MPEPK="train", GONEK="train", NEVERK="train", VALK="validation", TESTK="test"))
    final = {peptide: (split, releases) for peptide, split, releases in pl.read_parquet(out / "peptide_registry.parquet").iter_rows()}
    assert final == {
        "PEPTLDEK": ("train", ["1.4.0"]),
        "MPEPK": ("train", ["1.4.0"]),
        "GONEK": ("train", []),
        "NEVERK": ("train", []),
        "VALK": ("validation", []),
        "TESTK": ("test", []),
    }
    summary = json.loads((out / "summary.json").read_text())
    assert (summary["kept_training_rows"], summary["kept_training_peptides"], summary["train_not_trained_on"]) == (2, 2, 2)
    assert not (out / "reserved.parquet").exists()


def test_earlier_releases_are_kept(tmp_path: Path) -> None:
    """The registry's training releases carry over, and the release is added last."""
    registry = pl.DataFrame(
        {
            "peptide": ["PEPTLDEK", "MPEPK", "GONEK", "VALK"],
            "split": ["train", "train", "train", "validation"],
            "training_releases": [["1.2.0", "1.3.0"], [], ["1.3.0"], ["1.2.0"]],
        }
    )
    out = run(tmp_path, registry)
    final = {peptide: releases for peptide, _, releases in pl.read_parquet(out / "peptide_registry.parquet").iter_rows()}
    assert final == {"PEPTLDEK": ["1.2.0", "1.3.0", "1.4.0"], "MPEPK": ["1.4.0"], "GONEK": ["1.3.0"], "VALK": ["1.2.0"]}


def test_a_kept_peptide_held_out_or_unregistered_stops_the_step(tmp_path: Path) -> None:
    """A kept training row of a validation peptide means a list missed a moved backbone."""
    with pytest.raises(ValueError, match="held out"):
        run(tmp_path, splits(PEPTLDEK="validation", MPEPK="train"))
    with pytest.raises(ValueError, match="unregistered"):
        run(tmp_path / "b", splits(PEPTLDEK="train"))


def test_an_unknown_split_or_a_listed_release_stops_the_step(tmp_path: Path) -> None:
    """A registry with another split, or that already lists the release, is not a build's registry for it."""
    with pytest.raises(ValueError, match="splits other than"):
        run(tmp_path, splits(PEPTLDEK="train", MPEPK="reserved"))
    listed = pl.DataFrame({"peptide": ["PEPTLDEK", "MPEPK"], "split": ["train", "train"], "training_releases": [["1.4.0"], []]})
    with pytest.raises(ValueError, match="already lists"):
        run(tmp_path / "b", listed)

"""The root registry: each peptide's split, and the releases whose training files hold it."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from scripts.data_pipeline.registry_training_releases import benchmark_peptides, build, training_peptides


def _registry(**splits: str) -> pl.DataFrame:
    return pl.DataFrame({"peptide": list(splits), "split": list(splits.values())})


def _as_dict(final: pl.DataFrame) -> dict[str, tuple[str, list[str]]]:
    return {peptide: (split, releases) for peptide, split, releases in final.iter_rows()}


def test_each_peptide_lists_the_releases_that_trained_on_it() -> None:
    """The release's train peptides list it, earlier releases add theirs, oldest first, and reserved becomes train."""
    registry = _registry(PEPK="train", NEWK="train", VALK="validation", TESTK="test", OLDK="reserved", UNUSEDK="reserved")
    earlier = {"1.2.0": pl.Series(["PEPK", "OLDK", "GONEK"]), "1.0.0": pl.Series(["PEPK", "TESTK"])}
    final, summary = build(registry, "1.3.0", earlier)
    assert _as_dict(final) == {
        "PEPK": ("train", ["1.0.0", "1.2.0", "1.3.0"]),
        "NEWK": ("train", ["1.3.0"]),
        "OLDK": ("train", ["1.2.0"]),
        "UNUSEDK": ("train", []),
        "GONEK": ("train", ["1.2.0"]),
        "VALK": ("validation", []),
        "TESTK": ("test", ["1.0.0"]),
    }
    assert summary["added_from_earlier_releases"] == 1
    assert summary["train_no_release_trained_on"] == 1


def test_benchmark_peptides_the_registry_lacks_are_added_as_test() -> None:
    """A test set's peptide that no release trained on and the registry lacks becomes test, the others keep their split."""
    registry = _registry(PEPK="train", TESTK="test")
    final, summary = build(registry, "1.3.0", {"1.2.0": pl.Series(["OLDK"])}, {"bio_gluc": pl.Series(["PEPK", "OLDK", "NEWK", "NEWK"])})
    assert _as_dict(final) == {"PEPK": ("train", ["1.3.0"]), "OLDK": ("train", ["1.2.0"]), "NEWK": ("test", []), "TESTK": ("test", [])}
    assert summary["added_as_test_per_benchmark"] == {"bio_gluc": 1}


@pytest.mark.parametrize(
    ("registry", "release", "earlier", "message"),
    [
        (_registry(PEPK="train", ODDK="holdout"), "1.3.0", {}, "splits other than"),
        (pl.DataFrame({"peptide": ["PEPK", "PEPK"], "split": ["train", "test"]}), "1.3.0", {}, "holds a peptide twice"),
        (_registry(PEPK="train"), "1.2.0", {"1.3.0": pl.Series(["PEPK"])}, "must be the newest release"),
    ],
)
def test_a_registry_that_breaks_the_rules_is_refused(registry: pl.DataFrame, release: str, earlier: dict[str, pl.Series], message: str) -> None:
    """An unknown split, a peptide registered twice or an older --release stops the build."""
    with pytest.raises(ValueError, match=message):
        build(registry, release, earlier)


def test_training_files_with_different_columns_are_read_one_by_one(tmp_path: Path) -> None:
    """One release's files may have different columns, the sequences of all of them are read, and their rows counted."""
    pl.DataFrame({"sequence": ["PEPTIDEK", "AAAK"], "x": [1, 2]}).write_parquet(tmp_path / "a-train-0.parquet")
    pl.DataFrame({"sequence": ["PEPTLDEK", "M[UNIMOD:35]K"], "split": ["train", "train"]}).write_parquet(tmp_path / "b-train-0.parquet")
    pl.DataFrame({"sequence": pl.Series(["GGGK"], dtype=pl.Categorical)}).write_parquet(tmp_path / "c-train-0.parquet")
    pattern = f"{tmp_path}/a-*.parquet,{tmp_path}/b-*.parquet,{tmp_path}/c-*.parquet"
    assert sorted(training_peptides(pattern, 5)) == ["AAAK", "GGGK", "MK", "PEPTLDEK"]
    assert sorted(benchmark_peptides(f"{tmp_path}/*.parquet")) == ["AAAK", "GGGK", "MK", "PEPTLDEK"]
    with pytest.raises(ValueError, match="hold 5 rows, expected 6"):
        training_peptides(pattern, 6)
    with pytest.raises(FileNotFoundError, match="no training files"):
        training_peptides(f"{tmp_path}/none-*.parquet", 1)

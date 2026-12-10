import json
from pathlib import Path

import fsspec
import polars as pl
import pytest
from typer.testing import CliRunner

from scripts.splitting.check_registry_agreement import app, find_files, parse_set

REGISTRY = {"PEPLK": "train", "TESTK": "test", "VALK": "validation", "TRAMR": "train"}


def write(path: Path, sequences: list[str]) -> str:
    """One Parquet file with a sequence column."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"sequence": sequences}).write_parquet(path)
    return str(path)


def run(tmp_path: Path, sets: list[str]) -> tuple[int, dict]:
    """Run the check against a local registry, return the exit code and the JSON summary."""
    registry = tmp_path / "peptide_registry.parquet"
    pl.DataFrame({"peptide": list(REGISTRY), "split": list(REGISTRY.values())}).write_parquet(registry)
    args = ["--registry", str(registry), "--output-dir", str(tmp_path / "out")]
    for s in sets:
        args += ["--set", s]
    result = CliRunner().invoke(app, args)
    return result.exit_code, json.loads((tmp_path / "out" / "registry_agreement.json").read_text())


def test_agreeing_splits_pass(tmp_path: Path) -> None:
    """Train, validation and test that match the registry pass with exit code 0."""
    train = write(tmp_path / "train" / "a.parquet", ["PEPIK", "TRAMR"])
    test = write(tmp_path / "test" / "a.parquet", ["TESTK"])
    valid = write(tmp_path / "valid" / "a.parquet", ["VALK"])
    code, summary = run(tmp_path, [f"v_train=train={train}", f"v_test=test={test}", f"v_valid=validation={valid}"])
    assert code == 0
    assert summary["agree"]


def test_test_split_with_a_training_peptide_fails(tmp_path: Path) -> None:
    """A test split holding a peptide the registry puts in train fails, though training's own peptides all agree."""
    train = write(tmp_path / "train" / "a.parquet", ["PEPIK"])
    test = write(tmp_path / "test" / "a.parquet", ["TESTK", "PEPLK"])
    code, summary = run(tmp_path, [f"v_train=train={train}", f"v_test=test={test}"])
    assert code == 1
    report = next(r for r in summary["sets"] if r["name"] == "v_test")
    assert report["disagreeing"] == 1
    assert report["train_overlaps"] == {"v:train": 1}
    assert report["train_overlap_examples"] == ["PEPLK"]


def test_overlap_with_training_fails_even_where_the_registry_agrees(tmp_path: Path) -> None:
    """A peptide in both a train and a test set fails the check even if the registry labels it test."""
    train = write(tmp_path / "train" / "a.parquet", ["PEPIK", "TESTK"])
    test = write(tmp_path / "test" / "a.parquet", ["TESTK"])
    code, summary = run(tmp_path, [f"v_train=train={train}", f"v_test=test={test}"])
    assert code == 1
    report = next(r for r in summary["sets"] if r["name"] == "v_test")
    assert report["disagreeing"] == 0
    assert report["train_overlaps"] == {"v:train": 1}


def test_a_set_without_files_fails(tmp_path: Path) -> None:
    """A set whose glob matches nothing fails rather than passing silently."""
    train = write(tmp_path / "train" / "a.parquet", ["PEPIK"])
    code, summary = run(tmp_path, [f"v_train=train={train}", f"v_test=test={tmp_path}/missing/*.parquet"])
    assert code == 1
    assert summary["missing_sets"] == ["v_test"]


def test_report_labels_peptides_and_counts_disagreements(tmp_path: Path) -> None:
    """Peptides are labelled through modifications and I/L, disagreements, missing sets and overlaps are reported."""
    registry = tmp_path / "peptide_registry.parquet"
    pl.DataFrame({"peptide": ["AAAK", "PEPTLDEK", "CCCK", "DDDK"], "split": ["train", "train", "validation", "test"]}).write_parquet(registry)
    write(tmp_path / "train" / "train_0.parquet", ["AAAK", "PEPTIDEK", "M[UNIMOD:35]K"])
    write(tmp_path / "valid" / "acpt_valid.parquet", ["CCCK"])
    (tmp_path / "bench").mkdir()
    pl.DataFrame({"modified_sequence": ["DDDK", "AAAK", "WWWK"]}).write_parquet(tmp_path / "bench" / "dataset-x-0.parquet")
    output = tmp_path / "out"
    args = ["--registry", str(registry), "--output-dir", str(output)]
    for s in [
        f"v13_train=train={tmp_path}/train/train_*.parquet",
        f"v13_valid=validation={tmp_path}/none/*.parquet|{tmp_path}/valid/acpt_valid.parquet",
        f"bio_x=benchmark={tmp_path}/bench/*.parquet",
        f"gone=test={tmp_path}/missing/*.parquet",
    ]:
        args += ["--set", s]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1, result.output

    summary = json.loads((output / "registry_agreement.json").read_text())
    sets = {s["name"]: s for s in summary["sets"]}
    assert sets["v13_train"]["labels"] == {"train": 2, "validation": 0, "test": 0, "unregistered": 1}
    assert sets["v13_train"]["examples"] == {"unregistered": ["MK"]}
    assert sets["v13_valid"]["disagreeing"] == 0
    assert sets["bio_x"]["disagreeing"] == 1 and sets["bio_x"]["examples"] == {"train": ["AAAK"]}
    assert summary["missing_sets"] == ["gone"]
    assert summary["block_overlaps"]["benchmark&v13:train"] == 1
    assert summary["agree"] is False
    assert sets["bio_x"]["train_overlaps"] == {"v13:train": 1}
    table = pl.read_csv(output / "registry_agreement.csv")
    assert table.filter(pl.col("name") == "bio_x")["shared_with_v13:train"].item() == 1


def test_unknown_expectation_is_rejected() -> None:
    """A misspelt split is an error, not a set that silently never disagrees."""
    with pytest.raises(Exception, match="expected one of"):
        parse_set("x=valid=/data/*.parquet")


def test_excluded_rows_leave_the_set(tmp_path: Path) -> None:
    """A training file holding a test peptide passes once its list leaves that row out, matched by file name."""
    train = write(tmp_path / "train" / "train_0.parquet", ["PEPIK", "TESTK", "TRAMR"])
    pl.DataFrame({"corpus_file": ["/elsewhere/train_0.parquet"], "row": [1]}).write_parquet(tmp_path / "exclude.parquet")

    code, _ = run(tmp_path, [f"v_train=train={train}"])
    assert code == 1

    registry = tmp_path / "peptide_registry.parquet"
    result = CliRunner().invoke(
        app,
        [
            "--registry",
            str(registry),
            "--output-dir",
            str(tmp_path / "out"),
            "--set",
            f"v_train=train={train}",
            "--exclude",
            f"v_train={tmp_path / 'exclude.parquet'}",
        ],
    )
    summary = json.loads((tmp_path / "out" / "registry_agreement.json").read_text())
    assert result.exit_code == 0
    assert summary["sets"][0]["peptides"] == 2


def test_an_exclusion_must_name_a_set(tmp_path: Path) -> None:
    """--exclude for a set that isn't given is refused."""
    registry = tmp_path / "peptide_registry.parquet"
    pl.DataFrame({"peptide": list(REGISTRY), "split": list(REGISTRY.values())}).write_parquet(registry)
    train = write(tmp_path / "train" / "a.parquet", ["PEPIK"])

    result = CliRunner().invoke(app, ["--registry", str(registry), "--set", f"v_train=train={train}", "--exclude", "other=x.parquet"])

    assert result.exit_code != 0
    assert "no set is named" in result.output


def test_a_registry_with_another_split_is_refused(tmp_path: Path) -> None:
    """A registry whose splits aren't train, validation and test is refused."""
    registry = tmp_path / "peptide_registry.parquet"
    pl.DataFrame({"peptide": ["PEPLK", "OLDK"], "split": ["train", "reserved"]}).write_parquet(registry)
    train = write(tmp_path / "train" / "a.parquet", ["PEPIK"])

    result = CliRunner().invoke(app, ["--registry", str(registry), "--output-dir", str(tmp_path / "out"), "--set", f"v_train=train={train}"])

    assert result.exit_code != 0
    assert "splits other than" in result.output


def test_a_url_pattern_is_globbed_on_its_filesystem() -> None:
    """A URL pattern matches files on its own filesystem and keeps its scheme."""
    memory = fsspec.filesystem("memory")
    for name in ("part-001.parquet", "part-000.parquet", "notes.txt"):
        memory.pipe(f"/release/train/{name}", b"")

    pattern, files = find_files(["memory://release/none/*.parquet", "memory://release/train/part-*.parquet"])

    assert pattern == "memory://release/train/part-*.parquet"
    assert files == ["memory:///release/train/part-000.parquet", "memory:///release/train/part-001.parquet"]

"""The registry step and the moved-rows step of the corpus build, on a small synthetic corpus."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from instanovo.utils.training_files import describe_files, recorded_files
from scripts.data_pipeline import build_moved_rows, build_registry

# Ten backbones carry oxidised M in training, none in validation or test. One more carries it in validation.
OXIDISED = [f"PEPM[UNIMOD:35]{'A' * i}K" for i in range(1, 11)]
PLAIN = ["SAMPLER", "PEPTIDEK"]


def registry_key(sequence: str) -> str:
    """The registry's key: modifications removed, I as L."""
    import re

    return re.sub(r"\[[^\]]*\]|\([^)]*\)", "", sequence).replace("I", "L")


def write_corpus(tmp: Path) -> dict[str, Path]:
    """Two training files (row groups of two rows), a validation file, a registry and a calibration list."""
    train = tmp / "train"
    train.mkdir()
    sequences = [*OXIDISED, *PLAIN, *OXIDISED[:3]]
    halves = [sequences[: len(sequences) // 2], sequences[len(sequences) // 2 :]]
    for index, part in enumerate(halves):
        frame = pl.DataFrame({"sequence": part, "precursor_charge": [2] * len(part), "mz_array": [[100.0 + i] for i in range(len(part))]})
        pq.write_table(frame.to_arrow(), train / f"train_{index}.parquet", row_group_size=2)
    valid = tmp / "valid"
    valid.mkdir()
    pl.DataFrame({"sequence": ["GGM[UNIMOD:35]K", "VALIDK"], "precursor_charge": [2, 2]}).write_parquet(valid / "dataset-x-valid-0.parquet")

    peptides = [registry_key(s) for s in [*OXIDISED, *PLAIN]]
    registry = pl.DataFrame(
        {
            "peptide": [*peptides, "GGMK", "VALLDK", "LGGTLPGNLK"],
            "split": ["train"] * len(peptides) + ["validation", "validation", "train"],
        }
    )
    registry.write_parquet(tmp / "peptide_registry.parquet")
    (tmp / "calibration.txt").write_text("LGGTLPGNLK # PROCAL\nNEWSTANDARDK # not registered yet\n")
    return {"train": train, "valid": valid, "registry": tmp / "peptide_registry.parquet", "calibration": tmp / "calibration.txt"}


def run_registry(tmp: Path, corpus: dict[str, Path], share: float = 0.3) -> Path:
    """Run the registry step with a large share, so a few backbones move."""
    out = tmp / "registry"
    build_registry.main(
        [
            "--registry",
            str(corpus["registry"]),
            "--calibration-peptides",
            str(corpus["calibration"]),
            "--files",
            str(corpus["train"] / "train_*.parquet"),
            str(corpus["valid"] / "*-valid-*.parquet"),
            "--valid-share",
            str(share),
            "--test-share",
            str(share),
            "--min-backbones",
            "5",
            "--output",
            str(out),
        ]
    )
    return out


def test_calibration_standards_go_to_test_and_backbones_move_by_modification(tmp_path: Path) -> None:
    """The standards are test, oxidised M gets its share in validation and test, and only training backbones move."""
    corpus = write_corpus(tmp_path)
    out = run_registry(tmp_path, corpus)
    registry = pl.read_parquet(out / "peptide_registry.parquet")
    split = dict(registry.iter_rows())
    assert split["LGGTLPGNLK"] == "test"
    assert split["NEWSTANDARDK"] == "test"
    assert set(registry["split"]) == {"train", "validation", "test"}

    moved = pl.read_parquet(out / "moved_backbones.parquet")
    # 11 backbones carry the token, so each split needs ceil(0.3 × 11) = 4. Validation holds 1 and gets 3, test gets 4.
    assert moved.group_by("split").len().sort("split").rows() == [("test", 4), ("valid", 3)]
    assert set(moved["backbone"]) <= {registry_key(s) for s in OXIDISED}
    assert all(split[b] in {"validation", "test"} for b in moved["backbone"])
    assert split["GGMK"] == "validation"

    summary = json.loads((out / "summary.json").read_text())
    assert summary["after_calibration"]["test"] == summary["before"]["test"] + 2
    assert summary["after_stratify"]["train"] == summary["after_calibration"]["train"] - 7
    changes = pl.read_parquet(out / "calibration_changes.parquet")
    assert sorted(changes["peptide"]) == ["LGGTLPGNLK", "NEWSTANDARDK"]


def test_the_moved_rows_leave_training_and_keep_every_column(tmp_path: Path) -> None:
    """Every training row of a moved backbone is listed, with its columns, under the split it moved to."""
    corpus = write_corpus(tmp_path)
    registry_out = run_registry(tmp_path, corpus)
    out = tmp_path / "moved"
    build_moved_rows.main(
        ["--train", str(corpus["train"] / "train_*.parquet"), "--moved", str(registry_out / "moved_backbones.parquet"), "--output", str(out)]
    )

    moved = pl.read_parquet(registry_out / "moved_backbones.parquet")
    destination = {b: ("validation" if s == "valid" else s) for b, s in moved.select("backbone", "split").iter_rows()}
    files = sorted(str(p) for p in corpus["train"].glob("train_*.parquet"))
    expected = {
        (f, r): destination[registry_key(seq)]
        for f in files
        for r, seq in enumerate(pl.read_parquet(f)["sequence"])
        if registry_key(seq) in destination
    }
    exclude = pl.read_parquet(out / "exclude_train_rows.parquet")
    assert {(f, r): s[0].removeprefix("moved_to_") for f, r, s in exclude.iter_rows()} == expected
    assert recorded_files(str(out / "exclude_train_rows.parquet")) == describe_files(files)

    for split in ("validation", "test"):
        rows = pl.read_parquet(out / f"moved_rows_{split}.parquet")
        assert {(f, r) for f, r in rows.select("corpus_file", "row").iter_rows()} == {k for k, v in expected.items() if v == split}
        for f, r, seq, mz in rows.select("corpus_file", "row", "sequence", "mz_array").iter_rows():
            source = pl.read_parquet(f)
            assert source["sequence"][r] == seq
            assert source["mz_array"][r].to_list() == list(mz)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["moved_rows"] == len(expected)


def test_spellings_are_read_as_the_model_reads_them() -> None:
    """A mass-delta spelling joins its UNIMOD token, a trailing N-terminal dash goes, unknown tokens are left out."""
    spellings = pl.DataFrame(
        {
            "token": ["S(+79.966331)", "S[UNIMOD:21]", "[UNIMOD:1]-", "C(+86.000394)"],
            "backbone": ["PEPSK", "SAMPLESK", "ACETYLK", "ODDCK"],
        }
    )
    tokens = build_registry.model_tokens(spellings, {"S[UNIMOD:21]", "[UNIMOD:1]"}, {"S(+79.966331)": "S[UNIMOD:21]"})
    assert tokens.rows() == [("S[UNIMOD:21]", "PEPSK"), ("S[UNIMOD:21]", "SAMPLESK"), ("[UNIMOD:1]", "ACETYLK")]


def test_a_backbone_moved_twice_is_listed_once_under_its_final_split() -> None:
    """Moved to validation by its token, then to test with a linked partner: one row, test."""
    moved = pl.DataFrame(
        {"backbone": ["AAK", "AAK", "BBK"], "token": ["N[UNIMOD:7]", "(linked)", "M[UNIMOD:35]"], "split": ["valid", "test", "valid"]}
    )
    final = build_registry.final_moves(moved, {"train": set(), "valid": {"BBK"}, "test": {"AAK"}})
    assert final.rows() == [("AAK", "N[UNIMOD:7]", "test"), ("BBK", "M[UNIMOD:35]", "valid")]


def test_only_residue_set_tokens_move_backbones(tmp_path: Path) -> None:
    """With the residue set given, a token outside it moves nothing."""
    corpus = write_corpus(tmp_path)
    residues = tmp_path / "residues.yaml"
    residues.write_text("residues:\n  K: 128.09\n  M[UNIMOD:35]: 147.04\n")
    out = tmp_path / "registry_restricted"
    build_registry.main(
        [
            "--registry", str(corpus["registry"]), "--calibration-peptides", str(corpus["calibration"]),
            "--files", str(corpus["train"] / "train_*.parquet"), str(corpus["valid"] / "*-valid-*.parquet"),
            "--valid-share", "0.3", "--test-share", "0.3", "--min-backbones", "5", "--residues", str(residues), "--output", str(out),
        ]
    )  # fmt: skip
    assert pl.read_parquet(out / "moved_backbones.parquet").height == 7
    residues.write_text("residues:\n  K: 128.09\n")
    out_none = tmp_path / "registry_none"
    build_registry.main(
        [
            "--registry", str(corpus["registry"]), "--calibration-peptides", str(corpus["calibration"]),
            "--files", str(corpus["train"] / "train_*.parquet"), str(corpus["valid"] / "*-valid-*.parquet"),
            "--valid-share", "0.3", "--test-share", "0.3", "--min-backbones", "5", "--residues", str(residues), "--output", str(out_none),
        ]
    )  # fmt: skip
    assert pl.read_parquet(out_none / "moved_backbones.parquet").height == 0

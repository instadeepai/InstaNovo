"""The evaluation-set step on a synthetic group: drop, refill, the modifications group and the test lists."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from instanovo.constants import PROTON_MASS_AMU
from instanovo.utils.peptide_registry import registry_key
from scripts.data_pipeline import build_eval_sets, eval_flags

REPO = Path(__file__).resolve().parents[3]
RESIDUES = str(REPO / "instanovo/configs/residues/v1.3.0.yaml")
REMAPPING = str(REPO / "instanovo/configs/inference/residue_remapping/v1.3.0.yaml")


def frame(sequences: list[str], scans: list[str], run: str = "run") -> pl.DataFrame:
    """Rows with the columns a spectrum file has."""
    return pl.DataFrame(
        {
            "experiment_name": [run] * len(sequences),
            "scan": scans,
            "precursor_mz": [500.0 + i for i in range(len(sequences))],
            "precursor_charge": [2] * len(sequences),
            "sequence": sequences,
            "mz_array": [[100.0 + i] for i in range(len(sequences))],
            "intensity_array": [[1.0]] * len(sequences),
        }
    )


def build(tmp: Path) -> dict[str, Any]:
    """A subset, its full split, flags, registry, moved rows and test inputs."""
    subset = tmp / "acpt_valid.parquet"
    frame(["CLEANK", "WRONGK", "LGGTLPGNLK", "PRIDEK"], ["1", "2", "3", "4"]).write_parquet(subset)
    full = tmp / "full"
    full.mkdir()
    # Rows 0-3 are the subset's own rows. Row 4 is flagged, 5 and 6 are clean, 7 is a test peptide now.
    full_frame = pl.concat(
        [
            frame(["CLEANK", "WRONGK", "LGGTLPGNLK", "PRIDEK"], ["1", "2", "3", "4"]),
            frame(["BADK", "NEWAK", "NEWBK", "TESTK"], ["5", "6", "7", "8"]),
        ]
    ).with_columns(pl.Series("precursor_mz", [500.0, 501.0, 502.0, 503.0, 600.0, 601.0, 602.0, 603.0]))
    full_path = full / "dataset-acpt-valid-0.parquet"
    full_frame.write_parquet(full_path)
    s, f = str(subset), str(full_path)
    pl.DataFrame(
        {
            "corpus_file": [s, s, s, s, f],
            "row": [0, 1, 2, 3, 4],
            "set": ["valid_subsets"] * 4 + ["valid_acpt"],
            "source": ["acpt"] * 5,
            "flags": [[], ["outside_pool"], ["procal"], ["precursor_mass_pride"], ["spike_in"]],
        }
    ).write_parquet(tmp / "flags.parquet")
    pl.DataFrame(
        {
            "peptide": ["CLEANK", "WRONGK", "PRLDEK", "BADK", "NEWAK", "NEWBK", "LGGTLPGNLK", "TESTK", "MODAK", "MODBK", "MODTK"],
            "split": ["validation"] * 6 + ["test", "test", "validation", "validation", "test"],
        }
    ).write_parquet(tmp / "registry.parquet")

    moved = frame(["M[UNIMOD:35]ODAK"] * 4 + ["MODBK[UNIMOD:1]"] * 2, [str(i) for i in range(6)], run="train")
    moved = moved.with_columns(
        pl.lit("train_0.parquet").alias("corpus_file"),
        pl.Series("row", list(range(6)), dtype=pl.UInt32),
        pl.lit("validation").alias("moved_to"),
        pl.Series("moved_token", ["M[UNIMOD:35]"] * 4 + ["K[UNIMOD:1]"] * 2),
        pl.Series("sequence", [f"M[UNIMOD:35]ODA{'K' * (i + 1)}" for i in range(4)] + ["MODBK[UNIMOD:1]", "MODBKK[UNIMOD:1]"]),
    )
    moved.write_parquet(tmp / "moved_validation.parquet")
    moved_test = frame(["MODTK"], ["9"], run="train").with_columns(
        pl.lit("train_0.parquet").alias("corpus_file"),
        pl.lit(9, dtype=pl.UInt32).alias("row"),
        pl.lit("test").alias("moved_to"),
        pl.lit("M[UNIMOD:35]").alias("moved_token"),
    )
    moved_test.write_parquet(tmp / "moved_test.parquet")
    # The training lists leave out moved row 0.
    pl.DataFrame({"corpus_file": ["train_0.parquet"], "row": [0]}).write_parquet(tmp / "exclude.parquet")
    frame(["LGGTLPGNLK"], ["1"]).write_parquet(tmp / "calibration_test.parquet")
    pl.DataFrame(
        {
            "corpus_file": ["t.parquet"] * 3,
            "row": [0, 1, 2],
            "group": ["t"] * 3,
            "source": ["lcfm"] * 3,
            "flags": [[], ["label_conflict"], ["in_training"]],
        }
    ).write_parquet(tmp / "test_flags.parquet")
    return {"subset": s, "full": f"{full}/*-valid-*.parquet"}


def test_groups_are_cleaned_refilled_and_sampled(tmp_path: Path) -> None:
    """Dropped flags leave, PRIDE's precursor rows stay, the refill skips the subset's rows, flagged and test peptides."""
    c = build(tmp_path)
    out = tmp_path / "out"
    build_eval_sets.main(
        [
            "--subsets",
            str(tmp_path / "*_valid.parquet"),
            "--full",
            f"acpt={c['full']}",
            "--flags",
            str(tmp_path / "flags.parquet"),
            "--registry",
            str(tmp_path / "registry.parquet"),
            "--moved-validation",
            str(tmp_path / "moved_validation.parquet"),
            "--moved-test",
            str(tmp_path / "moved_test.parquet"),
            "--exclude",
            str(tmp_path / "exclude.parquet"),
            "--test",
            f"test_lcfm={tmp_path / 'test_flags.parquet'}",
            "--calibration-test",
            str(tmp_path / "calibration_test.parquet"),
            "--size",
            "4",
            "--output",
            str(out),
        ]
    )
    acpt = pl.read_parquet(out / "validation/acpt_valid.parquet")
    assert sorted(acpt["sequence"].to_list()) == ["CLEANK", "NEWAK", "NEWBK", "PRIDEK"]
    assert "corpus_file" not in acpt.columns

    # Without a residue set there are no modifications groups.
    assert not (out / "validation/modifications_valid.parquet").exists()

    assert pl.read_parquet(out / "test/test_lcfm/exclude_rows.parquet")["row"].to_list() == [1]
    assert pl.read_parquet(out / "test/moved_test.parquet").height == 1
    assert not (out / "test/modifications_test.parquet").exists()
    assert pl.read_parquet(out / "test/test_calibration.parquet").height == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["validation"]["acpt"] == {
        "subset_rows": 4,
        "dropped": 2,
        "no_longer_validation": 0,
        "over_peptide_share": 0,
        "candidates": 2,
        "refilled": 2,
        "rows": 4,
    }
    provenance = pl.read_parquet(out / "validation/provenance.parquet")
    assert provenance.group_by("group", "origin").len().sort("group", "origin").rows() == [
        ("acpt", "refill", 2),
        ("acpt", "subset", 2),
    ]


def test_written_files_get_their_sources_keys(tmp_path: Path) -> None:
    """Row i of a written file carries the spectrum key of the source row it came from."""
    c = build(tmp_path)
    keys = tmp_path / "keys_out" / "keys"
    full = sorted((tmp_path / "full").glob("*.parquet"))[0]
    sources = [
        ("valid_subsets", c["subset"], 4, "sub"),
        ("valid_acpt", str(full), 8, "full"),
        ("v13_train", "/mnt/train/train_0.parquet", 10, "train"),
    ]
    for name, file, rows, tag in sources:
        (keys / name).mkdir(parents=True)
        pl.DataFrame(
            {
                "corpus_file": [file] * rows,
                "row": list(range(rows)),
                "usi": [f"{tag}-{i}" for i in range(rows)],
                "label_key": ["X"] * rows,
                "precursor_charge": [2] * rows,
            }
        ).write_parquet(keys / name / "0000.parquet")
    # The cosine spectrum key of the training row moved to test.
    pl.DataFrame({"corpus_file": ["/mnt/train/train_0.parquet"], "row": [9], "spectrum": ["usi#0"]}).write_parquet(tmp_path / "spectra.parquet")
    out = tmp_path / "out"
    build_eval_sets.main(
        [
            "--subsets", str(tmp_path / "*_valid.parquet"), "--full", f"acpt={c['full']}",
            "--flags", str(tmp_path / "flags.parquet"), "--registry", str(tmp_path / "registry.parquet"),
            "--moved-validation", str(tmp_path / "moved_validation.parquet"), "--moved-test", str(tmp_path / "moved_test.parquet"),
            "--exclude", str(tmp_path / "exclude.parquet"), "--calibration-test", str(tmp_path / "calibration_test.parquet"),
            "--size", "4", "--keys", str(tmp_path / "keys_out"), "--identity", str(tmp_path / "spectra.parquet"), "--output", str(out),
        ]
    )  # fmt: skip
    provenance = pl.read_parquet(out / "validation/provenance.parquet")
    written = pl.read_parquet(out / "keys" / "valid_acpt" / "0000.parquet").sort("row")
    tags = {"subset": "sub", "refill": "full"}
    expected = [f"{tags[o]}-{r}" for o, r in provenance.filter(pl.col("group") == "acpt").select("origin", "row").iter_rows()]
    assert written["usi"].to_list() == expected
    assert written["corpus_file"].unique().to_list() == [str(out / "validation" / "acpt_valid.parquet")]
    assert pl.read_parquet(out / "keys" / "test_moved" / "0000.parquet")["usi"].to_list() == ["train-9"]
    assert json.loads((out / "summary.json").read_text())["rows_without_key"] == {"valid_acpt": 0, "test_moved": 0}
    identity = pl.read_parquet(out / "identity.parquet")
    assert identity.rows() == [(str(out / "test" / "moved_test.parquet"), 0, "usi#0")]


def test_test_sets_get_the_current_token_rules_and_a_balanced_modifications_group(tmp_path: Path) -> None:
    """Test sets get the S5 rule for every spelling, and a balanced group with each row under its rarest token.

    Two spellings of one peptidoform share the cap of one row per precursor.
    """
    c = build(tmp_path)
    residues = eval_flags.load_residue_set(RESIDUES, REMAPPING)
    labels = [
        "PEPK(+42.010565)",  # 0: K[UNIMOD:1], spelled as a mass delta
        "PEPK[UNIMOD:1]",  # 1: the same peptidoform as row 0
        "PEPS(+42.010565)K",  # 2: S[UNIMOD:1], an S5 token here
        "PEPM[UNIMOD:35]K",  # 3: M[UNIMOD:35]
        "PLAINK",  # 4: flagged in the pinned test flags
        "PEPM[UNIMOD:35]C[UNIMOD:4]K",  # 5: C[UNIMOD:4] is the rarer of its two tokens
    ]
    masses = [eval_flags.label_mass(residues, label) for label in labels]
    test_dir = tmp_path / "test_lcfm"
    test_dir.mkdir()
    test_file = test_dir / "test_0.parquet"
    frame(labels, [str(i) for i in range(len(labels))]).with_columns(
        pl.Series("precursor_mz", [(m or 0.0) / 2 + PROTON_MASS_AMU for m in masses])
    ).write_parquet(test_file)
    pl.DataFrame({"corpus_file": [str(test_file)] * 6, "row": list(range(6)), "flags": [[], [], [], [], ["label_conflict"], []]}).write_parquet(
        tmp_path / "test_lcfm_flags.parquet"
    )
    pl.DataFrame({"token": ["S[UNIMOD:1]"]}).write_parquet(tmp_path / "s5.parquet")
    pl.DataFrame({"token": ["W[UNIMOD:35]"]}).write_parquet(tmp_path / "s10.parquet")
    out = tmp_path / "out"
    build_eval_sets.main(
        [
            "--subsets", str(tmp_path / "*_valid.parquet"), "--full", f"acpt={c['full']}",
            "--flags", str(tmp_path / "flags.parquet"), "--registry", str(tmp_path / "registry.parquet"),
            "--moved-validation", str(tmp_path / "moved_validation.parquet"), "--moved-test", str(tmp_path / "moved_test.parquet"),
            "--exclude", str(tmp_path / "exclude.parquet"), "--calibration-test", str(tmp_path / "calibration_test.parquet"),
            "--test", f"test_lcfm={tmp_path / 'test_lcfm_flags.parquet'}", "--test-files", f"test_lcfm={test_dir}/*.parquet",
            "--residues", RESIDUES, "--remapping", REMAPPING, "--isobaric", str(tmp_path / "s5.parquet"),
            "--compomics-only", str(tmp_path / "s10.parquet"), "--cap", "1", "--size", "10", "--output", str(out),
        ]
    )  # fmt: skip
    assert pl.read_parquet(out / "test/test_lcfm/exclude_rows.parquet")["row"].to_list() == [2, 4]
    summary = json.loads((out / "summary.json").read_text())["test"]
    assert summary["test_lcfm"] == {"rows": 6, "unfit": 0, "isobaric": 1, "compomics_only": 0, "repeated_spectra": 0, "excluded": 2}

    balanced = summary["test_modifications"]
    assert balanced["candidates_per_token"] == {"C[UNIMOD:4]": 1, "K[UNIMOD:1]": 2, "M[UNIMOD:35]": 1}
    assert balanced["rows_per_token"] == {"C[UNIMOD:4]": 1, "K[UNIMOD:1]": 1, "M[UNIMOD:35]": 1}
    assert "[UNIMOD:1]" in balanced["tokens_without_test_rows"]
    provenance = pl.read_parquet(out / "test/provenance.parquet")
    assert dict(provenance.select("row", "token").iter_rows())[5] == "C[UNIMOD:4]"
    written = pl.read_parquet(out / "test/modifications_test.parquet")
    assert written.height == 3 and "corpus_file" not in written.columns
    assert set(written["sequence"]) - {"PEPK(+42.010565)", "PEPK[UNIMOD:1]"} == {"PEPM[UNIMOD:35]K", "PEPM[UNIMOD:35]C[UNIMOD:4]K"}


def test_the_validation_modifications_group_samples_every_validation_row_by_its_rarest_token(tmp_path: Path) -> None:
    """Moved rows and the full splits' kept rows form the pool, each under its rarest token, one row per precursor."""
    residues = eval_flags.load_residue_set(RESIDUES, REMAPPING)

    def fitting_frame(labels: list[str], run: str = "run") -> pl.DataFrame:
        masses = [eval_flags.label_mass(residues, label) for label in labels]
        mz = pl.Series("precursor_mz", [(m or 0.0) / 2 + PROTON_MASS_AMU for m in masses])
        return frame(labels, [str(i) for i in range(len(labels))], run=run).with_columns(mz)

    full = tmp_path / "full"
    full.mkdir()
    # Row 1 is flagged, row 4 is unmodified, rows 2 and 3 are one peptidoform in two spellings.
    full_frame = fitting_frame(["PEPM[UNIMOD:35]K", "PEPM[UNIMOD:35]K", "PEPK(+42.010565)", "PEPK[UNIMOD:1]", "PEPTIDEK"])
    full_frame.write_parquet(full / "dataset-acpt-valid-0.parquet")
    f = str(full / "dataset-acpt-valid-0.parquet")
    # A full subset of ten other peptides, so the source group takes none of the full split's rows.
    subset_labels: list[str] = ["A" * n + "K" for n in range(1, 11)]
    frame(subset_labels, [f"s{i}" for i in range(10)]).write_parquet(tmp_path / "acpt_valid.parquet")
    pl.DataFrame({"corpus_file": [f], "row": [1], "flags": [["label_conflict"]]}).write_parquet(tmp_path / "flags.parquet")
    pl.DataFrame({"peptide": ["PEPMK", "PEPK", "PEPTLDEK", *subset_labels], "split": ["validation"] * 13}).write_parquet(
        tmp_path / "registry.parquet"
    )
    # Moved row 1 is on a training exclusion list.
    moved = fitting_frame(["PEPC[UNIMOD:4]K", "PEPC[UNIMOD:4]K"], run="train").with_columns(
        pl.lit("train_0.parquet").alias("corpus_file"),
        pl.Series("row", [0, 1], dtype=pl.UInt32),
        pl.lit("validation").alias("moved_to"),
        pl.lit("C[UNIMOD:4]").alias("moved_token"),
    )
    moved.write_parquet(tmp_path / "moved_validation.parquet")
    moved.head(0).write_parquet(tmp_path / "moved_test.parquet")
    pl.DataFrame({"corpus_file": ["train_0.parquet"], "row": [1]}).write_parquet(tmp_path / "exclude.parquet")
    frame(["LGGTLPGNLK"], ["1"]).write_parquet(tmp_path / "calibration_test.parquet")
    out = tmp_path / "out"

    build_eval_sets.main(
        [
            "--subsets", str(tmp_path / "*_valid.parquet"), "--full", f"acpt={full}/*-valid-*.parquet",
            "--flags", str(tmp_path / "flags.parquet"), "--registry", str(tmp_path / "registry.parquet"),
            "--moved-validation", str(tmp_path / "moved_validation.parquet"), "--moved-test", str(tmp_path / "moved_test.parquet"),
            "--exclude", str(tmp_path / "exclude.parquet"), "--calibration-test", str(tmp_path / "calibration_test.parquet"),
            "--residues", RESIDUES, "--remapping", REMAPPING, "--cap", "1", "--size", "10", "--output", str(out),
        ]
    )  # fmt: skip

    group = json.loads((out / "summary.json").read_text())["validation"]["modifications"]
    assert group["candidates_per_token"] == {"C[UNIMOD:4]": 1, "K[UNIMOD:1]": 2, "M[UNIMOD:35]": 1}
    assert group["rows_per_token"] == {"C[UNIMOD:4]": 1, "K[UNIMOD:1]": 1, "M[UNIMOD:35]": 1}
    assert group["rows_per_origin"] == {"full": 2, "moved": 1}
    assert "[UNIMOD:1]" in group["tokens_without_validation_rows"]
    written = pl.read_parquet(out / "validation/modifications_valid.parquet")
    assert not set(build_eval_sets.ADDED) & set(written.columns)
    assert set(written["sequence"]) - {"PEPK(+42.010565)", "PEPK[UNIMOD:1]"} == {"PEPC[UNIMOD:4]K", "PEPM[UNIMOD:35]K"}
    provenance = pl.read_parquet(out / "validation/provenance.parquet").filter(pl.col("group") == "modifications")
    sources = dict(provenance.select("token", "corpus_file").iter_rows())
    assert sources["C[UNIMOD:4]"] == "train_0.parquet" and sources["M[UNIMOD:35]"] == f
    assert written["mz_array"].to_list() == [[100.0 + r] for r in provenance["row"].to_list()]


def test_the_cap_reads_spellings_with_the_remapping() -> None:
    """Two spellings of one peptidoform at one charge are one precursor, another charge is another."""
    residues = eval_flags.load_residue_set(RESIDUES, REMAPPING)
    rows = pl.DataFrame(
        {
            "corpus_file": ["f"] * 3,
            "row": pl.Series([0, 1, 2], dtype=pl.UInt32),
            "sequence": ["PEPK(+42.010565)", "PEPK[UNIMOD:1]", "PEPK[UNIMOD:1]"],
            "precursor_charge": [2, 2, 3],
        }
    )
    kept = build_eval_sets.capped(rows, 1, 42, residues)
    assert kept.height == 2 and sorted(kept["precursor_charge"].to_list()) == [2, 3]
    assert build_eval_sets.capped(rows, 1, 42).height == 3


def test_take_rows_reads_the_rows_across_row_groups(tmp_path: Path) -> None:
    """The given rows come back with every column and their row number, whichever row groups hold them."""
    from scripts.data_pipeline import storage

    path = tmp_path / "groups.parquet"
    pl.DataFrame({"sequence": [f"PEP{i}K" for i in range(7)]}).write_parquet(path, row_group_size=2)
    taken = storage.take_rows(str(path), [5, 0, 3])
    assert taken.select("row", "sequence").rows() == [(0, "PEP0K"), (3, "PEP3K"), (5, "PEP5K")]
    in_batches = storage.take_rows(str(path), [5, 0, 3, 6], batch_rows=1)
    assert in_batches.select("row", "sequence").rows() == [(0, "PEP0K"), (3, "PEP3K"), (5, "PEP5K"), (6, "PEP6K")]
    assert storage.take_rows(str(path), []).columns == ["sequence", "row"]


def test_no_peptide_takes_more_than_its_share() -> None:
    """Over the share, a peptide's last rows in a seeded order leave, until the share holds for the rows left."""
    rows = pl.DataFrame(
        {
            "corpus_file": ["f"] * 10,
            "row": list(range(10)),
            # Six rows of one backbone, written with and without a modification, and four others.
            "sequence": ["PEPK", "PEPK", "P[UNIMOD:35]EPK", "PEPK", "PEPK", "PEPK", "AK", "CK", "DK", "EK"],
        },
        schema_overrides={"row": pl.UInt32},
    )
    kept = build_eval_sets.within_share(rows, 0.25, seed=42)
    largest = kept.group_by(registry_key(pl.col("sequence"))).len()["len"].max()
    assert isinstance(largest, int)
    assert largest / kept.height <= 0.25
    assert kept.columns == rows.columns
    assert kept["row"].is_sorted()
    assert kept.filter(pl.col("sequence").is_in(["AK", "CK", "DK", "EK"])).height == 4

    limited = build_eval_sets.peptide_limited(rows, 2, seed=42)
    assert limited.group_by("peptide").len().sort("peptide").rows() == [("AK", 1), ("CK", 1), ("DK", 1), ("EK", 1), ("PEPK", 2)]


def test_a_drop_list_may_name_its_files_as_file(tmp_path: Path) -> None:
    """The standards table names its rows `file, row`, the flag lists `corpus_file, row`, both read alike."""
    pl.DataFrame({"set": ["test_acpt"], "file": ["/a/test.parquet"], "row": [3], "label": ["PEPK"]}).write_parquet(tmp_path / "standards.parquet")
    pl.DataFrame({"corpus_file": ["/a/test.parquet"], "row": [4]}).write_parquet(tmp_path / "s12.parquet")
    rows = pl.concat([build_eval_sets.read_rows(str(tmp_path / name)) for name in ("standards.parquet", "s12.parquet")])
    assert rows.schema == pl.Schema({"corpus_file": pl.String, "row": pl.UInt32})
    assert rows.rows() == [("/a/test.parquet", 3), ("/a/test.parquet", 4)]


def test_a_spectrum_is_in_one_evaluation_set_once(tmp_path: Path) -> None:
    """A spectrum two test sets share stays in the first, and a spectrum with two labels leaves.

    A copy within a set keeps its first row. Rows without a charge never count as copies.
    """
    c = build(tmp_path)
    keys = tmp_path / "keys_out" / "keys"
    files = {}
    for name in ("test_acpt", "test_lcfm"):
        directory = tmp_path / name
        directory.mkdir()
        files[name] = directory / "test_0.parquet"
        frame(["AAK", "CCK", "DDK", "EEK"], ["0", "1", "2", "3"]).write_parquet(files[name])
        pl.DataFrame(
            {"corpus_file": [str(files[name])] * 4, "row": list(range(4)), "flags": [[]] * 4}, schema_overrides={"flags": pl.List(pl.String)}
        ).write_parquet(tmp_path / f"{name}_flags.parquet")
    spectra = {
        # USI, label and charge per row.
        "test_acpt": [("u1", "AAK", 2), ("u2", "CCK", 2), ("u2", "CCK", 2), ("u3", "DDK", None)],
        "test_lcfm": [("u1", "AAK", 2), ("u4", "CCK", 2), ("u4", "EEK", 2), ("u3", "DDK", None)],
    }
    for name, rows in spectra.items():
        (keys / name).mkdir(parents=True)
        pl.DataFrame(
            {
                "corpus_file": [str(files[name])] * 4,
                "row": list(range(4)),
                "usi": [u for u, _, _ in rows],
                "label_key": [label for _, label, _ in rows],
                "precursor_charge": [charge for _, _, charge in rows],
            },
            schema_overrides={"row": pl.UInt32, "precursor_charge": pl.Int64},
        ).write_parquet(keys / name / "0000.parquet")
    for name in ("valid_subsets", "valid_acpt"):
        (keys / name).mkdir(parents=True)
    out = tmp_path / "out"
    build_eval_sets.main(
        [
            "--subsets", str(tmp_path / "*_valid.parquet"), "--full", f"acpt={c['full']}",
            "--flags", str(tmp_path / "flags.parquet"), "--registry", str(tmp_path / "registry.parquet"),
            "--moved-validation", str(tmp_path / "moved_validation.parquet"), "--moved-test", str(tmp_path / "moved_test.parquet"),
            "--exclude", str(tmp_path / "exclude.parquet"), "--calibration-test", str(tmp_path / "calibration_test.parquet"),
            "--test", f"test_acpt={tmp_path / 'test_acpt_flags.parquet'}", "--test", f"test_lcfm={tmp_path / 'test_lcfm_flags.parquet'}",
            "--size", "4", "--keys", str(tmp_path / "keys_out"), "--output", str(out),
        ]
    )  # fmt: skip
    # test_acpt keeps u1 and the first copy of u2, test_lcfm loses u1 to test_acpt and both rows of u4 (two labels).
    assert pl.read_parquet(out / "test/test_acpt/exclude_rows.parquet")["row"].to_list() == [2]
    assert pl.read_parquet(out / "test/test_lcfm/exclude_rows.parquet")["row"].to_list() == [0, 1, 2]
    summary = json.loads((out / "summary.json").read_text())["test"]
    assert summary["test_acpt"]["repeated_spectra"] == 1
    assert summary["test_lcfm"]["repeated_spectra"] == 3

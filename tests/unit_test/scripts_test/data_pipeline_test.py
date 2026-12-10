"""The corpus build end to end on a small synthetic corpus: removal list, cap, pins, skipping and the run record."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from instanovo.utils.training_files import describe_files, mismatches, recorded_files
from scripts.data_pipeline import storage
from scripts.data_pipeline.build_removal_list import build
from scripts.data_pipeline.cap_per_precursor import match_files
from scripts.data_pipeline.run import PipelineError, code_files, run

REPO = Path(__file__).resolve().parents[3]
RESIDUES = "instanovo/configs/residues/v1.3.0.yaml"
REMAPPING = "instanovo/configs/inference/residue_remapping/v1.3.0.yaml"


def sha(path: Path) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def corpus(tmp_path: Path) -> dict[str, Any]:
    """Two training files, flag files pointing into them, a similarity table and a standards list."""
    train = tmp_path / "corpus"
    train.mkdir()
    first = ["PEPTIDEK"] * 6 + ["ALFSSITDSEK"] * 2 + ["LYSYYSSTESK"]
    second = ["PEPTIDEK"] * 4 + ["SAMPLER"] * 3
    for name, sequences in (("train_0.parquet", first), ("train_1.parquet", second)):
        pl.DataFrame(
            {"sequence": sequences, "precursor_charge": [2] * len(sequences), "experiment_name": [f"run{i % 2}" for i in range(len(sequences))]}
        ).write_parquet(train / name)
    f0, f1 = str(train / "train_0.parquet"), str(train / "train_1.parquet")

    flags = tmp_path / "flags"
    (flags / "label_flags").mkdir(parents=True)
    (flags / "similarity").mkdir()
    pl.DataFrame({"corpus_file": [f0], "row": [0], "action": ["candidate"]}).write_parquet(flags / "label_flags/S1.parquet")
    pl.DataFrame({"corpus_file": [f0, f0, f1], "row": [1, 2, 0], "source": ["acpt", "pride", "pride"], "score": [30.0, 5000.0, 50.0]}).write_parquet(
        flags / "label_flags/S4.parquet"
    )
    # Rows 6 and 7 are PROCAL, row 8 has PROCAL's design, file 1 row 4 is an ordinary peptide, row 5 scores too low.
    pl.DataFrame(
        {
            "corpus_file": [f0, f0, f0, f1, f0],
            "row": [6, 7, 8, 4, 5],
            "best_score": [0.99, 0.97, 0.96, 0.95, 0.94],
            "label": ["ALFSSITDSEK", "ALFSSLTDSEK", "LYSYYSSTESK", "SAMPLER", "PEPTIDEK"],
        }
    ).write_parquet(flags / "similarity/purge.parquet")
    standards = tmp_path / "standards.txt"
    standards.write_text("# PROCAL\nALFSSITDSEK # PROCAL\n")
    # Deduplication drops two extra copies of PEPTIDEK, one in each file.
    (flags / "dedup").mkdir()
    pl.DataFrame({"corpus_file": [f0, f1], "row": [3, 1], "source": ["acpt", "acpt"]}).write_parquet(flags / "dedup/drop.parquet")
    return {"train": train, "flags": flags, "standards": standards, "f0": f0, "f1": f1, "tmp": tmp_path}


def write_config(corpus: dict[str, Any], cap: int = 2, dedup: bool = False) -> Path:
    """A build config over the synthetic corpus, pinned to its current files.

    With ``dedup``, the removal list records the training files and the cap's base adds the deduplication list.
    """
    flags, standards = corpus["flags"], corpus["standards"]
    config: dict[str, Any] = {
        "name": "synthetic",
        "roots": {"corpus": "training files", "flags": "flag files", "extra": "standards"},
        "inputs": {
            "train": {"root": "corpus", "glob": "train_*.parquet", "pin": {"files": 2, "rows": 16}},
            "s1": {"root": "flags", "path": "label_flags/S1.parquet", "sha256": sha(flags / "label_flags/S1.parquet")},
            "s4": {"root": "flags", "path": "label_flags/S4.parquet", "sha256": sha(flags / "label_flags/S4.parquet")},
            "purge": {"root": "flags", "path": "similarity/purge.parquet", "sha256": sha(flags / "similarity/purge.parquet")},
            "procal": {"root": "extra", "path": standards.name, "sha256": sha(standards)},
            "residues": {"root": "repo", "path": RESIDUES, "sha256": sha(REPO / RESIDUES)},
            "remapping": {"root": "repo", "path": REMAPPING, "sha256": sha(REPO / REMAPPING)},
        },
        "steps": [
            {
                "name": "removal_list",
                "module": "scripts.data_pipeline.build_removal_list",
                "args": ["--spec", "${spec}", "--output", "${output}"],
                "outputs": ["exclude_train_rows.parquet", "summary.json"],
                "spec": {
                    "signals": [
                        {"name": "S1", "path": "${inputs.s1}"},
                        {"name": "S4", "path": "${inputs.s4}", "where": "source != 'pride'"},
                        {"name": "S4_pride_gt1000", "path": "${inputs.s4}", "where": "source = 'pride' AND score > 1000"},
                        {
                            "name": "P",
                            "path": "${inputs.purge}",
                            "where": "best_score >= 0.95",
                            "exclude_labels": {"column": "label", "lists": ["${inputs.procal}"], "patterns": ["^[ADEFGHLSTVY]{10}K$"]},
                        },
                    ]
                },
            },
            {
                "name": "cap",
                "module": "scripts.data_pipeline.cap_per_precursor",
                "args": [
                    "--train",
                    "${inputs.train}",
                    "--base",
                    "${steps.removal_list}/exclude_train_rows.parquet",
                    "--cap",
                    str(cap),
                    "--stratify",
                    "experiment_name",
                    "--residues",
                    "${inputs.residues}",
                    "--remapping",
                    "${inputs.remapping}",
                    "--output",
                    "${output}",
                ],
                "outputs": [f"cap{cap}/exclude_train_rows.parquet", f"cap{cap}/summary.json", "summary.json"],
            },
        ],
    }
    if dedup:
        config["inputs"]["dedup"] = {"root": "flags", "path": "dedup/drop.parquet", "sha256": sha(flags / "dedup/drop.parquet")}
        steps: list[dict[str, Any]] = config["steps"]
        steps[0]["args"] = ["--spec", "${spec}", "--train", "${inputs.train}", "--output", "${output}"]
        base = steps[1]["args"].index("--base")
        steps[1]["args"].insert(base + 2, "${inputs.dedup}")
    path: Path = corpus["tmp"] / "build.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def argv(corpus: dict[str, Any], config: Path, *extra: str) -> list[str]:
    """Command-line arguments binding the synthetic roots."""
    roots = ["--root", f"corpus={corpus['train']}", "--root", f"flags={corpus['flags']}", "--root", f"extra={corpus['tmp']}"]
    return [str(config), *roots, "--run-dir", str(corpus["tmp"] / "build"), *extra]


def test_build_writes_the_removal_list_and_the_cap(corpus: dict[str, Any]) -> None:
    """Each signal lists its rows, standards and low scores stay out of the purge, the cap applies to what is left."""
    record = run(argv(corpus, write_config(corpus)))
    f0, f1 = corpus["f0"], corpus["f1"]
    removal = pl.read_parquet(corpus["tmp"] / "build/removal_list/exclude_train_rows.parquet")
    assert removal.rows() == [(f0, 0, ["S1"]), (f0, 1, ["S4"]), (f0, 2, ["S4_pride_gt1000"]), (f1, 4, ["P"])]
    summary = json.loads((corpus["tmp"] / "build/removal_list/summary.json").read_text())
    assert [s["new_rows"] for s in summary["signals"]] == [1, 1, 1, 1]

    capped = pl.read_parquet(corpus["tmp"] / "build/cap/cap2/exclude_train_rows.parquet")
    kept = {f0: set(range(9)), f1: set(range(7))}
    for file, row in capped.iter_rows():
        kept[file].discard(row)
    sequences = {f: pl.read_parquet(f)["sequence"].to_list() for f in (f0, f1)}
    kept_sequences = [sequences[f][r] for f, rows in kept.items() for r in rows]
    assert kept_sequences.count("PEPTIDEK") == 2
    assert kept_sequences.count("SAMPLER") == 2
    assert set(removal.select("corpus_file", "row").rows()) <= set(capped.rows())

    assert [s["status"] for s in record["steps"]] == ["ran", "ran"]
    outputs = {o["location"].rsplit("/", 1)[-1]: o for s in record["steps"] for o in s["outputs"]}
    assert outputs["exclude_train_rows.parquet"]["rows"] in {removal.height, capped.height}
    assert record["inputs"]["train"]["rows"] == 16
    saved = json.loads((corpus["tmp"] / "build/pipeline_run.json").read_text())
    assert saved["config"]["sha256"] == hashlib.sha256((corpus["tmp"] / "build.yaml").read_bytes()).hexdigest()


def test_lists_record_their_training_files_and_the_cap_takes_several_bases(corpus: dict[str, Any]) -> None:
    """Both lists name the training files they fit, and the deduplication list joins the removal list under the cap."""
    run(argv(corpus, write_config(corpus, dedup=True)))
    f0, f1 = corpus["f0"], corpus["f1"]
    removal_path = corpus["tmp"] / "build/removal_list/exclude_train_rows.parquet"
    cap_path = corpus["tmp"] / "build/cap/cap2/exclude_train_rows.parquet"
    current = describe_files([f0, f1])
    for path in (removal_path, cap_path):
        assert recorded_files(str(path)) == current
        names = {Path(f).name for f in pl.read_parquet(path)["corpus_file"]}
        assert mismatches(current, current, names) == []

    capped = set(pl.read_parquet(cap_path).rows())
    assert {(f0, 3), (f1, 1)} <= capped
    kept = [s for f in (f0, f1) for r, s in enumerate(pl.read_parquet(f)["sequence"]) if (f, r) not in capped]
    assert kept.count("PEPTIDEK") == 2
    summary = json.loads((corpus["tmp"] / "build/cap/summary.json").read_text())
    assert len(summary["base"]) == 2
    removal_summary = json.loads((corpus["tmp"] / "build/removal_list/summary.json").read_text())
    assert removal_summary["training_rows"] == 16
    assert removal_summary["training_files"] == summary["training_files"]


def test_a_list_naming_a_file_outside_the_training_files_is_refused(corpus: dict[str, Any]) -> None:
    """With the training files given, every file the removal list names must be one of them."""
    pl.DataFrame({"corpus_file": ["/elsewhere/train_9.parquet"], "row": [0], "action": ["candidate"]}).write_parquet(
        corpus["flags"] / "label_flags/S1.parquet"
    )
    with pytest.raises(PipelineError):
        run(argv(corpus, write_config(corpus, dedup=True)))


def test_unchanged_steps_are_skipped_and_a_changed_one_reruns(corpus: dict[str, Any]) -> None:
    """A rerun with the same inputs runs nothing, a changed step parameter reruns that step only."""
    config = write_config(corpus)
    run(argv(corpus, config))
    assert [s["status"] for s in run(argv(corpus, config))["steps"]] == ["current", "current"]
    assert [s["status"] for s in run(argv(corpus, write_config(corpus, cap=3)))["steps"]] == ["current", "ran"]
    # Forcing a step whose inputs are unchanged reruns it alone, back at cap 2, the cap differs from the last cap run.
    assert [s["status"] for s in run(argv(corpus, config, "--force", "removal_list"))["steps"]] == ["ran", "current"]
    config = write_config(corpus, cap=2)
    assert [s["status"] for s in run(argv(corpus, config))["steps"]] == ["current", "ran"]


def test_a_changed_or_missing_output_reruns_its_step(corpus: dict[str, Any]) -> None:
    """A step whose recorded output was replaced or deleted is not current, though its fingerprint is."""
    config = write_config(corpus)
    run(argv(corpus, config))
    summary = corpus["tmp"] / "build/removal_list/summary.json"
    summary.write_text(summary.read_text() + " ")
    assert [s["status"] for s in run(argv(corpus, config))["steps"]] == ["ran", "current"]
    (corpus["tmp"] / "build/cap/cap2/exclude_train_rows.parquet").unlink()
    assert [s["status"] for s in run(argv(corpus, config))["steps"]] == ["current", "ran"]


def test_a_step_fingerprints_the_code_it_imports() -> None:
    """The registry step's fingerprint covers the splitting helpers and the registry key it imports."""
    files = {str(f.relative_to(REPO)) for f in code_files("scripts.data_pipeline.build_registry")}
    assert {
        "scripts/data_pipeline/build_registry.py",
        "scripts/splitting/split_labelled_data.py",
        "scripts/splitting/calibration_list.py",
        "instanovo/utils/peptide_registry.py",
    } <= files
    assert not any(f.startswith(("polars", "torch")) for f in files)


def test_require_pins_stops_on_an_input_without_a_pin(corpus: dict[str, Any]) -> None:
    """With --require-pins, an unpinned input stops the build, even when changed inputs are allowed."""
    config = write_config(corpus)
    loaded = yaml.safe_load(config.read_text())
    del loaded["inputs"]["s1"]["sha256"]
    config.write_text(yaml.safe_dump(loaded, sort_keys=False))
    with pytest.raises(PipelineError, match="inputs without a pin: \\['s1'\\]"):
        run(argv(corpus, config, "--require-pins", "--allow-changed-inputs"))
    assert [s["status"] for s in run(argv(corpus, config))["steps"]] == ["ran", "ran"]


def test_an_input_that_differs_from_its_pin_stops_the_build(corpus: dict[str, Any]) -> None:
    """A flag file edited after pinning stops the build before any step, unless explicitly allowed."""
    config = write_config(corpus)
    pl.DataFrame({"corpus_file": [corpus["f0"]], "row": [3], "action": ["candidate"]}).write_parquet(corpus["flags"] / "label_flags/S1.parquet")
    with pytest.raises(PipelineError, match="input s1: sha256"):
        run(argv(corpus, config))
    assert not (corpus["tmp"] / "build/removal_list").exists()
    record = run(argv(corpus, config, "--allow-changed-inputs"))
    assert record["input_problems"]


def test_unbound_root_and_unknown_step_are_errors(corpus: dict[str, Any]) -> None:
    """Every root the config names must be bound, and steps are named as the config names them."""
    config = write_config(corpus)
    with pytest.raises(PipelineError, match="missing \\['flags'\\]"):
        run([str(config), "--root", f"corpus={corpus['train']}", "--root", f"extra={corpus['tmp']}", "--run-dir", str(corpus["tmp"])])
    with pytest.raises(PipelineError, match="unknown steps"):
        run(argv(corpus, config, "--only", "nonexistent"))


def test_only_checks_the_inputs_of_the_selected_steps(corpus: dict[str, Any]) -> None:
    """Running one step needs only that step's inputs: the corpus root may point anywhere."""
    config = write_config(corpus)
    roots = ["--root", "corpus=/nowhere", "--root", f"flags={corpus['flags']}", "--root", f"extra={corpus['tmp']}"]
    record = run([str(config), *roots, "--run-dir", str(corpus["tmp"] / "build"), "--only", "removal_list"])
    assert [s["status"] for s in record["steps"]] == ["ran", "not selected"]
    assert "train" not in record["inputs"]


def test_dry_run_runs_nothing(corpus: dict[str, Any]) -> None:
    """A dry run checks the inputs and plans the steps without writing anything."""
    record = run(argv(corpus, write_config(corpus), "--dry-run"))
    assert [s["status"] for s in record["steps"]] == ["would run", "would run"]
    assert not (corpus["tmp"] / "build").exists()


def test_signal_filters(tmp_path: Path) -> None:
    """``where`` filters with SQL, ``exclude_labels`` compares backbones (I as L, modifications removed)."""
    tmp = tmp_path
    pl.DataFrame(
        {"corpus_file": ["a"] * 4, "row": [0, 1, 2, 3], "score": [1.0, 2.0, 3.0, 4.0], "label": ["PEPIK", "PEPLK", "M[UNIMOD:35]AK", "GGK"]}
    ).write_parquet(tmp / "f.parquet")
    (tmp / "list.txt").write_text("PEPLK\nMAK # with a comment\n")
    signals = [{"name": "x", "path": str(tmp / "f.parquet"), "where": "score > 1.5", "exclude_labels": {"lists": [str(tmp / "list.txt")]}}]
    exclude, counts = build(signals)
    assert exclude.select("corpus_file", "row").rows() == [("a", 3)]
    assert counts == [{"signal": "x", "rows": 1, "new_rows": 1, "total_after": 1, "only_this_signal": 1}]


def test_lists_match_training_files_by_name_at_another_location() -> None:
    """A list built on the corpus at one location applies to a copy at another, matched by file name."""
    file_ids = pl.DataFrame({"file_id": pl.Series([0, 1], dtype=pl.UInt16), "corpus_file": ["/copy/train_0.parquet", "/copy/train_1.parquet"]})
    listed = pl.DataFrame({"corpus_file": ["/original/train_1.parquet", "/copy/train_0.parquet"], "row": [5, 6]})
    matched = match_files(listed, file_ids).sort("row")
    assert matched["file_id"].to_list() == [1, 0]
    with pytest.raises(ValueError, match="not among the training files"):
        match_files(pl.DataFrame({"corpus_file": ["/original/train_9.parquet"], "row": [0]}), file_ids)


def test_storage_round_trip(tmp_path: Path) -> None:
    """Files written through the storage helper read back, with their hash, size, rows and glob."""
    frame = pl.DataFrame({"a": [1, 2, 3]})
    storage.write_parquet(frame, str(tmp_path / "x/y.parquet"))
    storage.write_json({"k": 1}, str(tmp_path / "x/z.json"))
    assert storage.read_parquet(str(tmp_path / "x/y.parquet")).equals(frame)
    assert storage.read_parquet(str(tmp_path / "x") + "/").equals(frame)
    assert storage.parquet_rows(str(tmp_path / "x/y.parquet")) == 3
    assert storage.sha256(str(tmp_path / "x/z.json")) == sha(tmp_path / "x/z.json")
    assert storage.glob(str(tmp_path / "x/*.json")) == [str(tmp_path / "x/z.json")]
    assert storage.join("s3://bucket/a/", "b", "/c") == "s3://bucket/a/b/c"


V1_3_0_BUILD = REPO / "scripts/data_pipeline/v1.3.0.yaml"


@pytest.mark.skipif(not V1_3_0_BUILD.exists(), reason="the v1.3.0 build config is not published")
def test_the_v1_3_0_build_pins_the_repository_files_as_they_are() -> None:
    """Every input the v1.3.0 build reads from this repository matches its pin, so an edit to one fails here, not on AIchor."""
    config = yaml.safe_load(V1_3_0_BUILD.read_text())
    pinned = {name: spec for name, spec in config["inputs"].items() if spec.get("root") == "repo"}
    assert pinned
    for name, spec in pinned.items():
        assert sha(REPO / spec["path"]) == spec["sha256"], f"{name}: {spec['path']} differs from its pin, update the pin"

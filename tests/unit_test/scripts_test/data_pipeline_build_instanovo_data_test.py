"""A dry run of the InstaNovo-data build on a synthetic corpus, its lists, evaluation sets and registry."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from scripts.data_pipeline import build_instanovo_data as build

ROOT = Path(__file__).resolve().parents[3]
CARD = ROOT / "scripts" / "data_pipeline" / "instanovo_data_card_v1.3.0.md"

S, INT, D = pa.large_string(), pa.int64(), pa.float64()
ARRAY = pa.large_list(pa.field("element", D))
CORPUS_SCHEMA = pa.schema(
    [("usi", S), ("index", INT), ("scan", S), ("header", S), ("retention_time", D), ("frag_type", S), ("acquisition", S)]
    + [("collision_energy", S), ("isolation_target", D), ("precursor_mz", D), ("precursor_charge", INT), ("precursor_intensity", D)]
    + [("lower_offset", D), ("upper_offset", D), ("mz_array", ARRAY), ("intensity_array", ARRAY), ("scale_factor", pa.float32())]
    + [("peptide_observed_mz", D), ("peptide_calc_mz", D), ("delta_mass", D), ("retention", D), ("expectation", D), ("hyperscore", D)]
    + [("nextscore", D), ("probability", D), ("auc_intensity", D), ("protein", S), ("experiment_name", S), ("unmodified_peptide", S)]
    + [("sequence", S)]
)
PEPTIDES = ["PEPTIDEK", "ACDEFGHIK", "LLLLIIR", "M[UNIMOD:35]AGICK", "QWERTYK", "ASDFGHK", "ZXCVK", "NNNNR"]
SIZES = {"train_0.parquet": 50, "train_1.parquet": 40, "train_10.parquet": 30}
KINDS = ["lcfm", "acpt", "phospho"]
SOURCE_FILES = [
    "splits/lcfm/lcfm-train-00000-of-00293.parquet",
    "sources/acpt/v1/acpt-00000-of-00053.parquet",
    "sources/phospho/v1/phospho-00000-of-00053.parquet",
]
# (corpus file, row, signals) of each list. train_0.parquet row 3 is on two lists, train_1.parquet row 5 too.
REMOVAL = [("train_0.parquet", 0, ["S1"]), ("train_0.parquet", 3, ["S1", "calibration"]), ("train_1.parquet", 5, ["S12_deamidation_spelling"])]
MOVED = [("train_10.parquet", row, ["moved_to_test"]) for row in range(4)] + [("train_1.parquet", 7, ["moved_to_validation"])]
SIMILAR = [("train_0.parquet", 3, ["P_similar_to_eval_ge095_standards"])]
REPEATED = [("train_1.parquet", 9, "repeated")]
DEDUP = [("train_0.parquet", 10), ("train_1.parquet", 5)]
CAP = [("train_0.parquet", 20), ("train_10.parquet", 29)]


def _row(kind: str, number: int, rng: random.Random) -> dict[str, Any]:
    sequence = rng.choice(PEPTIDES)
    row: dict[str, Any] = dict.fromkeys(CORPUS_SCHEMA.names)
    row |= {
        "precursor_mz": 400.0 + number,
        "precursor_charge": 2,
        "mz_array": [100.0 + number, 200.0],
        "intensity_array": [1.0, 2.0],
        "sequence": sequence,
        "unmodified_peptide": sequence.replace("[UNIMOD:35]", ""),
    }
    if kind == "lcfm":
        row |= {"usi": f"mzspec:PXD1:run:scan:{number}", "scan": f"controllerType=0 controllerNumber=1 scan={1000 + number}", "index": number}
        row |= {"experiment_name": "PXD000001_run", "collision_energy": "35.0"}
    elif kind == "acpt":
        row |= {"scan": str(2000 + number), "experiment_name": "TUM_first_pool_1", "retention_time": 12.5}
    else:
        row |= {"experiment_name": "phospho_run"}
    return row


def _list(path: Path, corpus: Path, entries: list[tuple], column: str | None = None) -> None:
    data: dict[str, Any] = {"corpus_file": [str(corpus / e[0]) for e in entries], "row": pa.array([e[1] for e in entries], pa.uint32())}
    if column == "signals":
        data["signals"] = pa.array([e[2] for e in entries], pa.large_list(S))
    elif column == "reason":
        data["reason"] = [e[2] for e in entries]
    pq.write_table(pa.table(data), path)


def _inputs(root: Path) -> tuple[Path, dict[str, pa.Table]]:
    """Write the synthetic inputs under ``root`` and return the config and the corpus tables."""
    rng = random.Random(0)
    corpus, lists, evaluation = root / "corpus", root / "lists", root / "eval"
    for folder in (corpus, lists, evaluation, root / "bio", root / "ns2", root / "registry"):
        folder.mkdir(parents=True)
    tables, row_list = {}, []
    for number, (name, size) in enumerate(SIZES.items()):
        kinds = [rng.choice([0, 1, 2]) for _ in range(size)]
        tables[name] = pa.Table.from_pylist([_row(KINDS[k], number * 100 + i, rng) for i, k in enumerate(kinds)], schema=CORPUS_SCHEMA)
        pq.write_table(tables[name], corpus / name, row_group_size=25)
        row_list += [(number, i, k, i) for i, k in enumerate(kinds)]
    pq.write_table(
        pa.table(
            {
                "file": pa.array([r[0] for r in row_list], pa.uint16()),
                "row": pa.array([r[1] for r in row_list], pa.uint32()),
                "source": pa.array([r[2] for r in row_list], pa.uint16()),
                "source_row": pa.array([r[3] for r in row_list], pa.uint32()),
            }
        ),
        lists / "train_rows.parquet",
    )
    manifest = {
        "files": [{"id": i, "name": name, "rows": size} for i, (name, size) in enumerate(SIZES.items())],
        "sources": [{"id": i, "path": path} for i, path in enumerate(SOURCE_FILES)],
    }
    (lists / "train_manifest.json").write_text(json.dumps(manifest))
    _list(lists / "removal.parquet", corpus, REMOVAL, "signals")
    _list(lists / "moved.parquet", corpus, MOVED, "signals")
    _list(lists / "similar.parquet", corpus, SIMILAR, "signals")
    _list(lists / "repeated.parquet", corpus, REPEATED, "reason")
    _list(lists / "dedup.parquet", corpus, DEDUP)
    final = sorted({(e[0], e[1]) for e in REMOVAL + MOVED + SIMILAR + REPEATED + DEDUP + CAP})
    _list(lists / "final.parquet", corpus, final)

    # Validation: acpt as the search engine writes it, modifications with one corpus row and one LCFM row.
    acpt_valid = pl.DataFrame(
        {
            "Result file index": [1, 2],
            "Scan number": [501, 502],
            "sequence": ["PEPTIDEK", "QWERTYK"],
            "theoretical_mz": [450.1, 460.2],
            "precursor_mz": [450.2, 460.3],
            "precursor_charge": [2, 2],
            "Mass error": [0.1, 0.2],
            "Retention time": [10.0, 11.0],
            "Exp": ["TUM_a", "TUM_b"],
            "mz_array": [[1.0], [2.0]],
            "intensity_array": [[1.0], [2.0]],
            "collision_energy": [30.0, 28.0],
            "PIF": [0.9, 0.8],
        }
    )
    acpt_valid.write_parquet(evaluation / "acpt_valid.parquet")
    last = pl.DataFrame(tables["train_10.parquet"])
    lcfm_row = {
        "sequence": ["NNNNR"],
        "precursor_mz": [500.0],
        "precursor_charge": [3],
        "mz_array": [[5.0]],
        "intensity_array": [[5.0]],
        "usi": ["mzspec:x"],
        "scan": ["controllerType=0 controllerNumber=1 scan=77"],
    }
    pl.concat([last.slice(4, 1), pl.DataFrame(lcfm_row)], how="diagonal_relaxed").write_parquet(evaluation / "modifications_valid.parquet")
    pl.DataFrame(
        {
            "corpus_file": [
                "/mnt/x/identity_splits_parquet/validation_subsets_splits/acpt_valid.parquet",
                "/mnt/x/identity_splits_parquet/acpt/dataset-acpt-valid-0000.parquet",
                str(corpus / "train_10.parquet"),
                "/mnt/fm/lcfm_splits/valid_0.parquet",
            ],
            "row": pa.array([0, 7, 4, 3], pa.uint32()),
            "group": ["acpt", "acpt", "modifications", "modifications"],
        }
    ).write_parquet(evaluation / "validation_provenance.parquet")

    # Test: acpt from one source, moved rows found by content in the list they were copied from, calibration.
    pl.DataFrame(
        {
            "corpus_file": ["/mnt/x/identity_splits_parquet/acpt/dataset-acpt-test-0000.parquet"] * 2,
            "row": pa.array([3, 4], pa.uint32()),
            "Result file index": [5, 6],
            "Scan number": [801, 802],
            "sequence": ["ZXCVK", "ASDFGHK"],
            "theoretical_mz": [1.0, 2.0],
            "precursor_mz": [300.0, 301.0],
            "precursor_charge": [2, 3],
            "Score": [1.0, 1.0],
            "Exp": ["TUM_c", "TUM_d"],
            "mz_array": [[1.0], [2.0]],
            "intensity_array": [[1.0], [1.0]],
        }
    ).write_parquet(evaluation / "acpt_test.parquet")
    moved_list = last.slice(0, 4).with_columns(
        pl.Series("row", [0, 1, 2, 3], pl.UInt32), pl.lit("test").alias("moved_to"), pl.lit(str(corpus / "train_10.parquet")).alias("corpus_file")
    )
    moved_list.write_parquet(evaluation / "moved_rows_test.parquet")
    last.slice(0, 4).reverse().head(3).write_parquet(evaluation / "moved_test.parquet")
    shutil.copy(evaluation / "moved_test.parquet", evaluation / "moved_sample.parquet")
    first = pl.DataFrame(tables["train_0.parquet"])
    calibration = pl.concat([first.slice(3, 1), acpt_valid.slice(0, 1)], how="diagonal_relaxed")
    calibration.write_parquet(evaluation / "calibration_test.parquet")
    calibration.write_parquet(evaluation / "calibration_sample.parquet", compression="snappy")
    pl.DataFrame(
        {
            "corpus_file": [str(corpus / "train_0.parquet"), "/mnt/x/identity_splits_parquet/acpt/dataset-acpt-test-0001.parquet"],
            "row": pa.array([3, 11], pa.uint32()),
        }
    ).write_parquet(evaluation / "calibration_rows.parquet")

    pl.DataFrame(
        {
            "scan_number": [26995, 26999],
            "sequence": ["SGYGK", "NEWPEPTIDE"],
            "precursor_mz": [618.9, 710.3],
            "precursor_charge": [3, 3],
            "precursor_mass": [1854.9, 2128.9],
            "retention_time": [40.3, 40.4],
            "mz_array": [[1.0], [2.0]],
            "intensity_array": [[1.0], [2.0]],
            "experiment_name": ["run1", "run1"],
        }
    ).write_parquet(root / "bio" / "dataset-gluc-annotated-0000-0001.parquet")
    pl.DataFrame(
        {
            "scan_number": [398488],
            "sequence": ["[UNIMOD:1]LVHVEEPHTETVR"],
            "precursor_mz": [515.9],
            "precursor_charge": [3],
            "mz_array": [[1.0]],
            "intensity_array": [[1.0]],
            "experiment_name": ["human"],
        }
    ).write_parquet(root / "ns2" / "dataset-human-test-0000-0001.parquet")
    pl.DataFrame(
        {
            "peptide": ["PEPTLDEK", "ACDEFGHLK", "LLLLLLR", "MAGLCK", "QWERTYK", "ASDFGHK", "ZXCVK", "NNNNR", "OLDONE"],
            "split": ["train", "train", "train", "train", "validation", "test", "test", "reserved", "reserved"],
        }
    ).write_parquet(root / "registry" / "registry.parquet")
    pl.DataFrame({"sequence": ["OLDONE", "OLDTWO", "PEPTIDEK"]}).write_parquet(root / "registry" / "old_train.parquet")

    excluded = len(final)
    config = {
        "release": "1.3.0",
        "repo": "InstaDeepAI/InstaNovo-data",
        "revision": "main",
        "card": str(CARD),
        "retention_time_minutes": ["acpt", "biological"],
        "corpus": str(corpus),
        "row_list": str(lists / "train_rows.parquet"),
        "row_list_manifest": str(lists / "train_manifest.json"),
        "removal_lists": [str(lists / name) for name in ("removal.parquet", "moved.parquet", "similar.parquet", "repeated.parquet")],
        "signal_lists": {"dedup": str(lists / "dedup.parquet")},
        "final_list": {"signal": "cap100", "path": str(lists / "final.parquet")},
        "validation": {
            "provenance": str(evaluation / "validation_provenance.parquet"),
            "sets": {"acpt": str(evaluation / "acpt_valid.parquet"), "modifications": str(evaluation / "modifications_valid.parquet")},
        },
        "test": {
            "sets": {
                "acpt": {"path": str(evaluation / "acpt_test.parquet"), "single_source": True},
                "moved": {
                    "path": str(evaluation / "moved_sample.parquet"),
                    "same_as": str(evaluation / "moved_test.parquet"),
                    "matched_in": str(evaluation / "moved_rows_test.parquet"),
                },
                "calibration": {
                    "path": str(evaluation / "calibration_sample.parquet"),
                    "same_as": str(evaluation / "calibration_test.parquet"),
                    "provenance": str(evaluation / "calibration_rows.parquet"),
                },
            },
            "biological": {"gluc": str(root / "bio" / "dataset-gluc-*.parquet")},
            "ninespecies_v2": {"human": str(root / "ns2" / "dataset-human-test-*.parquet")},
        },
        "registry": {
            "path": str(root / "registry" / "registry.parquet"),
            "training_releases": {"1.2.0": {"rows": 3, "files": str(root / "registry" / "old_train.parquet")}},
        },
        "expected_rows": {
            "train": sum(SIZES.values()) - excluded,
            "excluded": excluded,
            "validation": {"acpt": 2, "modifications": 2},
            "test": {"acpt": 2, "moved": 3, "calibration": 2, "bio_gluc": 2, "9spv2_human": 1},
        },
    }
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path, tables


@pytest.fixture(scope="module")
def dry_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The synthetic inputs, and the folder the dry run wrote."""
    root = tmp_path_factory.mktemp("instanovo_data")
    config, tables = _inputs(root / "inputs")
    staging = root / "staging"
    build.main(["--config", str(config), "--staging", str(staging), "--workers", "2", "--chunk", "2", "--dry-run"])
    parts = {kind: sorted(staging.glob(f"parts/chunk-*/{kind}/*.parquet")) for kind in ("train", "excluded")}
    return {"config": config, "tables": tables, "staging": staging, "parts": parts}


def _read(paths: list[Path]) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(path) for path in paths])


def test_every_file_has_one_schema_with_the_six_extra_columns(dry_run: dict[str, Any]) -> None:
    """Parts and evaluation sets share one schema: the corpus's columns, then the six the build adds."""
    paths = [*dry_run["parts"]["train"], *dry_run["parts"]["excluded"], *sorted(dry_run["staging"].glob("evaluation/*/*.parquet"))]
    schemas = {str(pq.read_schema(path).remove_metadata()) for path in paths}
    assert len(schemas) == 1
    names = pq.read_schema(paths[0]).names
    assert names[: len(CORPUS_SCHEMA)] == CORPUS_SCHEMA.names
    assert names[len(CORPUS_SCHEMA) :] == ["scan_number", "source", "set", "removed_by", "corpus_file", "row"]


def test_parts_are_named_by_corpus_file_number(dry_run: dict[str, Any]) -> None:
    """train_10.parquet becomes part-010.parquet, and every corpus file has a train and an excluded part."""
    for kind in ("train", "excluded"):
        assert [path.name for path in dry_run["parts"][kind]] == ["part-000.parquet", "part-001.parquet", "part-010.parquet"]


def test_every_corpus_row_is_kept_or_excluded_once_and_unchanged(dry_run: dict[str, Any]) -> None:
    """train/ and excluded/ together are the corpus, each row once, with its values and in its order."""
    train, excluded = _read(dry_run["parts"]["train"]), _read(dry_run["parts"]["excluded"])
    both = pl.concat([train, excluded])
    assert both.select("corpus_file", "row").is_duplicated().sum() == 0
    for name, table in dry_run["tables"].items():
        corpus = pl.DataFrame(table)
        mine = both.filter(pl.col("corpus_file") == name).sort("row")
        assert mine["row"].to_list() == list(range(corpus.height))
        others = [column for column in corpus.columns if column != "retention_time"]
        assert mine.select(others).equals(corpus.select(others))
        minutes = mine["source"] == "acpt"
        assert mine.filter(minutes)["retention_time"].to_list() == (corpus.filter(minutes)["retention_time"] * 60).to_list()
        assert mine.filter(~minutes)["retention_time"].equals(corpus.filter(~minutes)["retention_time"])
        kept = train.filter(pl.col("corpus_file") == name)["row"].to_list()
        assert kept == sorted(kept)


def test_removed_by_names_every_rule_that_removed_a_row(dry_run: dict[str, Any]) -> None:
    """A row on several lists lists every rule, the cap's own rows list only the cap, train rows list none."""
    train, excluded = _read(dry_run["parts"]["train"]), _read(dry_run["parts"]["excluded"])
    assert (train["removed_by"].list.len() == 0).all()
    removed = {(name, row): rules for name, row, rules in excluded.select("corpus_file", "row", "removed_by").iter_rows()}
    assert removed[("train_0.parquet", 3)] == ["spike_in_other_label", "calibration_standard", "similar_to_eval"]
    assert removed[("train_1.parquet", 5)] == ["deamidation_spelling", "duplicate"]
    assert removed[("train_10.parquet", 2)] == ["moved_to_eval"]
    assert removed[("train_1.parquet", 9)] == ["repeated_spectrum"]
    assert removed[("train_0.parquet", 20)] == removed[("train_10.parquet", 29)] == ["cap_100"]
    assert len(removed) == len({(e[0], e[1]) for e in REMOVAL + MOVED + SIMILAR + REPEATED + DEDUP + CAP})


def test_source_comes_from_the_row_list_and_scan_number_from_scan(dry_run: dict[str, Any]) -> None:
    """Each corpus row gets its source file's source, and the scan as an integer where scan holds one."""
    rows = pl.read_parquet(Path(yaml.safe_load(dry_run["config"].read_text())["row_list"]))
    names = list(SIZES)
    expected = {(names[f], r): KINDS[s] for f, r, s, _ in rows.iter_rows()}
    both = pl.concat([_read(dry_run["parts"]["train"]), _read(dry_run["parts"]["excluded"])])
    for name, row, source, scan, number in both.select("corpus_file", "row", "source", "scan", "scan_number").iter_rows():
        assert source == expected[(name, row)]
        assert number == (None if scan is None else int(scan.rsplit("=", 1)[-1]))


def test_evaluation_sets_are_normalised_and_traced_to_their_source(dry_run: dict[str, Any]) -> None:
    """Search-engine columns are renamed or dropped, and source, corpus_file and row come from each set's provenance."""
    evaluation = dry_run["staging"] / "evaluation"
    acpt = pl.read_parquet(evaluation / "validation" / "acpt.parquet")
    assert acpt.select("set", "source", "scan", "scan_number", "index", "experiment_name", "delta_mass").rows() == [
        ("acpt", "acpt", "501", 501, 1, "TUM_a", 0.1),
        ("acpt", "acpt", "502", 502, 2, "TUM_b", 0.2),
    ]
    assert acpt["collision_energy"].to_list() == ["30.0", "28.0"]
    modifications = pl.read_parquet(evaluation / "validation" / "modifications.parquet")
    assert modifications.select("source", "corpus_file", "row").rows()[1] == ("lcfm", None, None)
    assert modifications["corpus_file"][0] == "train_10.parquet"
    moved = pl.read_parquet(evaluation / "test" / "moved.parquet")
    assert moved.select("corpus_file", "row").rows() == [("train_10.parquet", 3), ("train_10.parquet", 2), ("train_10.parquet", 1)]
    calibration = pl.read_parquet(evaluation / "test" / "calibration.parquet")
    assert calibration.select("source", "corpus_file", "row").rows() == [("acpt", "train_0.parquet", 3), ("acpt", None, None)]
    assert pl.read_parquet(evaluation / "test" / "bio_gluc.parquet")["source"].unique().to_list() == ["biological"]
    assert pl.read_parquet(evaluation / "test" / "9spv2_human.parquet")["set"].to_list() == ["9spv2_human"]


def test_the_registry_lists_training_releases_and_the_benchmarks(dry_run: dict[str, Any]) -> None:
    """A reserved peptide becomes train, each peptide lists the releases that trained on it, and benchmark peptides are test."""
    rows = pl.read_parquet(dry_run["staging"] / "evaluation" / "peptide_registry.parquet").rows()
    registry = {peptide: (split, releases) for peptide, split, releases in rows}
    assert registry["PEPTLDEK"] == ("train", ["1.2.0", "1.3.0"])
    assert registry["MAGLCK"] == ("train", ["1.3.0"])
    assert registry["NNNNR"] == ("train", [])
    assert registry["OLDONE"] == registry["OLDTWO"] == ("train", ["1.2.0"])
    assert registry["QWERTYK"] == ("validation", [])
    assert registry["SGYGK"] == registry["NEWPEPTLDE"] == registry["LVHVEEPHTETVR"] == ("test", [])


@pytest.fixture(scope="module")
def repo(dry_run: dict[str, Any]) -> Path:
    """The dry run's files laid out as the repository holds them."""
    staging = dry_run["staging"]
    repo = staging / "repo"
    shutil.copytree(staging / "evaluation", repo)
    for kind, paths in dry_run["parts"].items():
        (repo / kind).mkdir()
        for path in paths:
            shutil.copy(path, repo / kind / path.name)
    shutil.copy(staging / "card" / "README.md", repo / "README.md")
    return repo


def test_the_card_is_filled_in_and_each_config_loads(dry_run: dict[str, Any], repo: Path) -> None:
    """No placeholder is left, each config loads, and the default config refuses the test split."""
    datasets = pytest.importorskip("datasets")
    assert "$" not in (repo / "README.md").read_text()
    cache = str(dry_run["staging"] / "cache")
    splits = {"default": "train", "validation": "validation", "test": "test", "uncleaned": "train", "peptide_registry": "train"}
    rows = {"default": 108, "validation": 4, "test": 10, "uncleaned": sum(SIZES.values()), "peptide_registry": 13}
    for config, split in splits.items():
        assert datasets.load_dataset(str(repo), config, split=split, cache_dir=cache).num_rows == rows[config], config
    with pytest.raises(ValueError, match="test"):
        datasets.load_dataset(str(repo), split="test", cache_dir=cache)


def _verify(monkeypatch: pytest.MonkeyPatch, repo: Path, tampered: str | None = None, extra_train_rows: int = 0) -> dict[str, Any]:
    """Run verify on ``repo`` as if it were on the Hub, with one excluded part uploaded by an earlier run."""
    datasets = pytest.importorskip("datasets")
    import huggingface_hub
    from huggingface_hub.hf_api import RepoFile, RepoFolder

    files = sorted(repo.rglob("*.parquet"))
    written = {str(p.relative_to(repo)): {"rows": pq.ParquetFile(p).metadata.num_rows, "sha256": build.file_sha256(p)} for p in files}
    written["excluded/part-000.parquet"] = {"rows": None, "sha256": None}
    entries: list[RepoFile | RepoFolder] = [RepoFolder(path="train", oid="0")]
    for path in files:
        name = str(path.relative_to(repo))
        sha = "0" * 64 if name == tampered else build.file_sha256(path)
        # The listing gives no hash for test/acpt.parquet, so its footer is read instead.
        lfs = None if name == "test/acpt.parquet" else {"size": path.stat().st_size, "oid": sha, "pointerSize": 130}
        entries.append(RepoFile(path=name, size=path.stat().st_size, oid="0", lfs=lfs))

    class FileSystem:
        def open(self, location: str, mode: str) -> Any:
            return (repo / location.split("@abc123/", 1)[1]).open(mode)

    real = datasets.load_dataset
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", FileSystem)
    monkeypatch.setattr(datasets, "load_dataset", lambda _, *args, revision=None, streaming=False, **kwargs: real(str(repo), *args, **kwargs))
    hub = build.Hub("InstaDeepAI/InstaNovo-data", "main", dry_run=True)
    api = SimpleNamespace(repo_info=lambda *_, **__: SimpleNamespace(sha="abc123"), list_repo_tree=lambda *_, **__: entries)
    monkeypatch.setattr(hub, "api", api)
    totals = {folder: sum(pq.ParquetFile(p).metadata.num_rows for p in repo.glob(f"{folder}*.parquet")) for folder in ("train/", "excluded/")}
    totals["train/"] += extra_train_rows
    schema = pq.read_schema(repo / "test" / "acpt.parquet").remove_metadata()
    configs = [("default", "train"), ("validation", "validation"), ("test", "test"), ("uncleaned", "train"), ("peptide_registry", "train")]
    return build.verify(hub, written, totals, schema, configs)


def test_verify_passes_on_the_files_written(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """Known hashes are compared, the other files' footers read, and the default config refuses the test split."""
    summary = _verify(monkeypatch, repo)
    assert summary["files_checked"] == len(list(repo.rglob("*.parquet")))
    assert summary["rows_per_folder"]["train/"] == 108
    assert summary["default_config_test_split"].startswith("refused")


def test_verify_catches_a_changed_file_and_a_wrong_total(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """A hash on the Hub that isn't the one written, or a folder off its expected rows, stops the check."""
    with pytest.raises(ValueError, match="content differs"):
        _verify(monkeypatch, repo, tampered="validation/acpt.parquet")
    with pytest.raises(ValueError, match="rows differ"):
        _verify(monkeypatch, repo, extra_train_rows=1)


def test_a_wrong_expected_count_stops_the_build(tmp_path: Path) -> None:
    """The build stops before writing any part when an evaluation set's row count isn't the expected one."""
    config, _ = _inputs(tmp_path / "inputs")
    data = yaml.safe_load(config.read_text())
    data["expected_rows"]["test"]["moved"] = 4
    config.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(ValueError, match="test/moved has 3 rows, expected 4"):
        build.main(["--config", str(config), "--staging", str(tmp_path / "staging"), "--dry-run"])
    assert not list((tmp_path / "staging").glob("parts/*"))


def test_retention_times_in_minutes_become_seconds(dry_run: dict[str, Any]) -> None:
    """The sources the config lists in minutes are multiplied by 60, in the parts and in the evaluation sets."""
    train = _read(dry_run["parts"]["train"])
    assert set(train.filter(pl.col("source") == "acpt")["retention_time"].to_list()) == {750.0}
    assert train.filter(pl.col("source") != "acpt")["retention_time"].null_count() == train.filter(pl.col("source") != "acpt").height
    gluc = pl.read_parquet(dry_run["staging"] / "evaluation" / "test" / "bio_gluc.parquet")
    assert gluc["retention_time"].to_list() == pytest.approx([2418.0, 2424.0])


def test_a_listed_source_over_a_day_in_minutes_stops_the_build() -> None:
    """A value no minute-based source can hold means the source is listed by mistake."""
    frame = pl.DataFrame({"retention_time": [30.0, 5000.0], "source": ["acpt", "lcfm"]})
    assert build.retention_time_in_seconds(frame, ["acpt"])["retention_time"].to_list() == [1800.0, 5000.0]
    with pytest.raises(ValueError, match="over 1440 minutes"):
        build.retention_time_in_seconds(frame, ["acpt", "lcfm"])


def test_promote_copies_stored_files_and_commits_small_ones(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Stored files are copied from the staging commit, the card is committed, and the copy is checked."""
    import huggingface_hub
    from huggingface_hub import CommitOperationAdd, CommitOperationCopy
    from huggingface_hub.hf_api import RepoFile

    card = tmp_path / "README.md"
    card.write_text("card")
    staged = [
        RepoFile(path="train/part-000.parquet", size=10, oid="a", lfs={"size": 10, "oid": "1" * 64, "pointerSize": 130}),
        RepoFile(path="README.md", size=4, oid="b"),
        RepoFile(path="benchmarks/old.parquet", size=10, oid="c", lfs={"size": 10, "oid": "2" * 64, "pointerSize": 130}),
    ]
    commits: list[dict[str, Any]] = []

    def create_commit(repo: str, **kwargs: Any) -> Any:
        commits.append(kwargs)
        return SimpleNamespace(oid="promoted")

    api = SimpleNamespace(
        repo_info=lambda repo, repo_type, revision: SimpleNamespace(sha={"staging": "staged", "main": "parent"}[revision]),
        list_repo_tree=lambda repo, repo_type, revision, recursive: staged,
        create_commit=create_commit,
    )
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *_, **__: str(card))
    hub = build.Hub("InstaDeepAI/InstaNovo-data", "staging", dry_run=True)
    monkeypatch.setattr(hub, "api", api)

    summary = build.promote(hub, "main", ["train/part-000.parquet", "README.md"])

    assert summary == {"from": "staged", "target": "main", "commit": "promoted", "files": 2}
    (commit,) = commits
    assert commit["revision"] == "main" and commit["parent_commit"] == "parent"
    copy, add = sorted(commit["operations"], key=lambda operation: type(operation).__name__, reverse=True)
    assert isinstance(copy, CommitOperationCopy) and copy.src_revision == "staged" and copy.path_in_repo == "train/part-000.parquet"
    assert isinstance(add, CommitOperationAdd) and add.path_in_repo == "README.md"
    with pytest.raises(ValueError, match="missing from staging"):
        build.promote(hub, "main", ["train/part-001.parquet"])


def test_promote_needs_another_branch(tmp_path: Path) -> None:
    """Promoting in a dry run, or to the branch the job uploads to, is refused before anything is read."""
    config, _ = _inputs(tmp_path / "inputs")
    with pytest.raises(ValueError, match="--promote needs"):
        build.main(["--config", str(config), "--staging", str(tmp_path / "staging"), "--dry-run", "--promote", "main"])

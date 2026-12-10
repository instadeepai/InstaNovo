r"""Build one release of ``InstaDeepAI/InstaNovo-data`` and upload it to the Hugging Face Hub.

The repository holds:

- ``train/part-NNN.parquet``: the rows of training corpus file ``train_N.parquet`` that the release trained on, in the
  corpus's order. ``NNN`` is ``N`` with three digits.
- ``excluded/part-NNN.parquet``: the rows of that file that the cleaning removed.
- ``validation/<set>.parquet`` and ``test/<set>.parquet``: the evaluation sets, one file per set.
- ``peptide_registry.parquet``: the peptide registry, with the column ``training_releases``.
- ``README.md``: the card, with one config per split.

Every data file has the corpus's columns, with the same names and types, and six more. ``retention_time`` is in
seconds: the sources the config lists under ``retention_time_minutes`` record minutes, and the build multiplies their
values by 60.

The six more columns:

- ``scan_number``: the scan as an integer. It is read from ``scan`` with the rule ``SpectrumDataFrame`` uses: a bare
  number, else the number after ``scan=``.
- ``source``: where the row's data comes from, for example ``lcfm``.
- ``set``: the evaluation set, for example ``bio_helaqc``. It is empty in ``train/`` and ``excluded/``.
- ``removed_by``: the rules that removed the row. It is empty outside ``excluded/``.
- ``corpus_file`` and ``row``: the training corpus file the row came from, by name, and the row's 0-based position in
  that file. They are empty for rows that didn't come from the corpus.

A config file names every input, see ``instanovo_data_v1.3.0.yaml``. The job runs these steps:

1. It reads the corpus files' footers and the corpus row list, which gives each row's source.
2. It reads the cleaning's lists. Their union must be exactly the final exclusion list.
3. It writes the validation and test sets and the registry, then uploads them in one commit.
4. It writes each corpus file's train and excluded parts, a chunk of files at a time, and uploads each chunk in one
   commit. A part already in the repository is skipped, so a job that stopped can run again.
5. It uploads the card, then reads every file's footer back from the Hub and loads each config.
6. With ``--promote``, it copies every file it wrote from ``--revision`` to the promoted branch in one commit, on the
   Hub's side, and checks that each file there has the content it wrote.

``--revision`` names the branch the job uploads to, created from ``main`` if it doesn't exist. With a staging branch
and ``--promote main``, ``main`` changes once, after the whole release is checked. ``--rebuild`` writes and uploads every
part again, even one the branch holds already.

``--dry-run`` writes everything under ``--staging`` and uploads nothing::

    python -m scripts.data_pipeline.build_instanovo_data --config scripts/data_pipeline/instanovo_data_v1.3.0.yaml \
        --staging /tmp/instanovo_data --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing
import os
import re
import shutil
import string
import time
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from glob import glob
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import yaml

from instanovo.utils.peptide_registry import fetch_registry, registry_key
from scripts.data_pipeline.registry_training_releases import build as build_registry
from scripts.data_pipeline.registry_training_releases import training_peptides

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("build_instanovo_data")

# Each build signal and the rule name `removed_by` shows for it. A row lists its rules in this order.
RULES = {
    "S1": "spike_in_other_label",
    "S2": "outside_synthetic_pool",
    "S2b": "maxquant_other_peptide",
    "S3": "several_labels",
    "S4": "precursor_mass",
    "S4_compomics_gt1000ppm": "compomics_precursor_over_1000ppm",
    "S4_compomics_le1000ppm": "compomics_precursor_mass",
    "S5": "isobaric_artefact",
    "S10": "single_search_token",
    "S12_deamidation_spelling": "deamidation_spelling",
    "calibration": "calibration_standard",
    "P_similar_to_eval_ge095": "similar_to_eval",
    "P_similar_to_new_eval_ge095": "similar_to_eval",
    "P_similar_to_eval_ge095_standards": "similar_to_eval",
    "moved_to_validation": "moved_to_eval",
    "moved_to_test": "moved_to_eval",
    "repeated": "repeated_spectrum",
    "dedup": "duplicate",
    "cap100": "cap_100",
}
RULE_NAMES = list(dict.fromkeys(RULES.values()))
RULE_CODE = {name: code for code, name in enumerate(RULE_NAMES)}

EXTRA_FIELDS = [
    pa.field("scan_number", pa.int64()),
    pa.field("source", pa.large_string()),
    pa.field("set", pa.large_string()),
    pa.field("removed_by", pa.large_list(pa.field("element", pa.large_string()))),
    pa.field("corpus_file", pa.large_string()),
    pa.field("row", pa.int64()),
]
EXTRA = [field.name for field in EXTRA_FIELDS]
ROW_GROUP_ROWS = 10_000
# A retention time above a day in minutes is not in minutes: the source would be listed by mistake.
MAX_MINUTES = 24 * 60
PART = "part-{number:03d}.parquet"
CORPUS_NAME = re.compile(r"train_(\d+)\.parquet")
SOURCE_PATH = re.compile(r"^(?:splits|sources)/([a-z0-9]+)/")

# Evaluation files keep the columns of the search that labelled them. Each of these moves to a training column.
MOVED = {"Result file index", "Scan number", "scan_number", "Retention time", "theoretical_mz", "Mass error", "Exp"}
# Columns the training files don't have, which are left out. Each is a search score or something a kept column holds.
DROPPED = {
    "precursor_mass", "PIF", "Score", "PEP", "Number of matches", "Mass (theoretical)", "Qvalue", "TD", "PXD_identifier",
    "modification_string", "localisation_options", "spectrum_id", "split", "corpus_file", "row", "local_index",
    "global_index", "fileno", "mz_theo",
}  # fmt: skip
# A modification in brackets or parentheses, or any character that isn't a residue.
NOT_A_RESIDUE = r"\[[^\]]*\]|\([^)]*\)|[^A-Z]"


class Store:
    """Reads local paths and ``s3://`` locations. Each bucket is read with the keys the config names for it."""

    def __init__(self, keys: dict[str, str]) -> None:
        self.keys = keys
        self._filesystems: dict[str, pafs.FileSystem] = {}

    def resolve(self, location: str) -> tuple[pafs.FileSystem, str]:
        """The filesystem holding ``location``, and the path within it."""
        if not location.startswith("s3://"):
            return pafs.LocalFileSystem(), location
        bucket = location.removeprefix("s3://").split("/", 1)[0]
        if bucket not in self._filesystems:
            prefix = self.keys.get(bucket, "AWS_")
            # pyarrow.fs defines S3FileSystem only when pyarrow is built with S3, as the PyPI wheels are.
            self._filesystems[bucket] = pafs.S3FileSystem(  # ty: ignore[possibly-missing-attribute]
                access_key=os.environ.get(f"{prefix}ACCESS_KEY_ID"),
                secret_key=os.environ.get(f"{prefix}SECRET_ACCESS_KEY"),
                endpoint_override=os.environ.get("AWS_ENDPOINT_URL"),
                region=os.environ.get("AWS_REGION", "us-east-1"),
            )
        return self._filesystems[bucket], location.removeprefix("s3://")

    def table(self, location: str, columns: list[str] | None = None, dictionary: list[str] | None = None) -> pa.Table:
        """A Parquet file's columns, every column by default."""
        fs, path = self.resolve(location)
        return pq.read_table(path, filesystem=fs, columns=columns, read_dictionary=dictionary)

    def frame(self, location: str, columns: list[str] | None = None) -> pl.DataFrame:
        """A Parquet file as a Polars frame."""
        return pl.DataFrame(self.table(location, columns))

    def schema(self, location: str) -> pa.Schema:
        """A Parquet file's Arrow schema."""
        fs, path = self.resolve(location)
        with fs.open_input_file(path) as handle:
            return pq.read_schema(handle)

    def json(self, location: str) -> Any:
        """A JSON file's content."""
        fs, path = self.resolve(location)
        with fs.open_input_stream(path) as handle:
            return json.loads(handle.read())

    def sha256(self, location: str) -> str:
        """The SHA-256 of a file."""
        fs, path = self.resolve(location)
        digest = hashlib.sha256()
        with fs.open_input_stream(path) as handle:
            while chunk := handle.read(1 << 22):
                digest.update(chunk)
        return digest.hexdigest()

    def write_json(self, value: Any, location: str) -> None:
        """Write ``value`` as indented JSON."""
        fs, path = self.resolve(location)
        if isinstance(fs, pafs.LocalFileSystem):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        with fs.open_output_stream(path) as handle:
            handle.write(json.dumps(value, indent=2, default=str).encode())


def file_sha256(path: Path) -> str:
    """The SHA-256 of a local file, the hash the Hub records for it."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def scan_number(scan: pl.Expr) -> pl.Expr:
    """The scan number in a native ID: the ID itself if it is a bare number, else the number after ``scan=``."""
    text = scan.cast(pl.String).str.strip_chars()
    bare = text.cast(pl.Int64, strict=False)
    return pl.when(text.str.contains(r"^\d+$")).then(bare).otherwise(text.str.extract(r"\bscan=(\d+)", 1).cast(pl.Int64, strict=False))


def corpus_number(name: str) -> int:
    """The number of a corpus file, 123 for ``train_123.parquet``."""
    match = CORPUS_NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"{name} is not a corpus file name")
    return int(match.group(1))


def output_schema(reference: pa.Schema) -> pa.Schema:
    """The corpus's columns followed by the six columns every published file adds."""
    return pa.schema([*reference.remove_metadata(), *EXTRA_FIELDS])


def write_parquet(table: pa.Table, path: Path, schema: pa.Schema) -> None:
    """Write ``table`` with ``schema``, in row groups of ``ROW_GROUP_ROWS`` rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with parquet_writer(path, schema) as writer:
        writer.write_table(table.cast(schema), row_group_size=ROW_GROUP_ROWS)


def parquet_writer(path: Path, schema: pa.Schema) -> pq.ParquetWriter:
    """A Zstandard writer whose pages follow the content, so the Hub's Xet storage can deduplicate a changed file."""
    return pq.ParquetWriter(path, schema, compression="zstd", compression_level=3, use_content_defined_chunking=True)


# ----------------------------------------------------------------------------------------------------------------------
# The corpus, its row list and the cleaning's lists
# ----------------------------------------------------------------------------------------------------------------------


def read_corpus(config: dict[str, Any], store: Store) -> tuple[list[dict[str, Any]], pa.Schema, list[str]]:
    """The corpus files in the row list's order, the corpus's schema, and the row list's source of each source file.

    Each file is ``{"id", "name", "number", "path", "rows"}``. Every corpus file must be in the row list's manifest with
    its row count, and have the first file's schema.
    """
    manifest = store.json(config["row_list_manifest"])
    directory = config["corpus"]
    on_disk = {Path(path).name for path in glob(f"{directory}/train_*.parquet")}
    named = {entry["name"] for entry in manifest["files"]}
    if on_disk != named:
        raise ValueError(f"the corpus and the row list's manifest differ: {sorted(on_disk ^ named)[:10]}")
    files: list[dict[str, Any]] = []
    reference: pa.Schema | None = None
    for position, entry in enumerate(manifest["files"]):
        if entry["id"] != position:
            raise ValueError(f"the manifest's file {position} has id {entry['id']}")
        path = f"{directory}/{entry['name']}"
        footer = pq.ParquetFile(path)
        schema = footer.schema_arrow.remove_metadata()
        reference = reference or schema
        if not schema.equals(reference):
            raise ValueError(f"{entry['name']} has columns {schema}, the first corpus file has {reference}")
        if footer.metadata.num_rows != entry["rows"]:
            raise ValueError(f"{entry['name']} has {footer.metadata.num_rows:,} rows, the manifest says {entry['rows']:,}")
        files.append({"id": position, "name": entry["name"], "number": corpus_number(entry["name"]), "path": path, "rows": entry["rows"]})
    sources = []
    for position, entry in enumerate(manifest["sources"]):
        match = SOURCE_PATH.match(entry["path"])
        if entry["id"] != position or match is None:
            raise ValueError(f"can't read the source of the manifest's source file {entry}")
        sources.append(match.group(1))
    logger.info(f"corpus: {len(files)} files, {sum(f['rows'] for f in files):,} rows, sources {sorted(set(sources))}")
    if reference is None:
        raise ValueError("the row list's manifest names no corpus file")
    return files, reference, sources


def write_row_sources(config: dict[str, Any], store: Store, files: list[dict[str, Any]], sources: list[str], meta: Path) -> dict[str, int]:
    """Write each corpus file's source per row, as source codes in ``meta/sources/<id>.npy``. Returns rows per source.

    Codes index ``sorted(set(sources))``. Every corpus row must be in the row list exactly once.
    """
    names = sorted(set(sources))
    lookup = np.array([names.index(source) for source in sources], dtype=np.uint8)
    rows = pl.DataFrame(store.table(config["row_list"], columns=["file", "row", "source"])).sort("file", "row")
    counts = rows.group_by("file").len().sort("file")
    expected = pl.DataFrame({"file": [f["id"] for f in files], "len": [f["rows"] for f in files]}).cast(counts.schema)
    if not counts.equals(expected):
        raise ValueError("the row list doesn't hold each corpus file's rows")
    gaps = rows.filter(pl.col("row") != pl.int_range(pl.len()).over("file")).height
    if gaps:
        raise ValueError(f"the row list's rows aren't 0 to n-1 in every file: {gaps:,} out of place")
    (meta / "sources").mkdir(parents=True, exist_ok=True)
    for (file_id,), part in rows.partition_by("file", as_dict=True).items():
        np.save(meta / "sources" / f"{file_id}.npy", lookup[part["source"].to_numpy()])
    per_source = rows.group_by("source").len()
    totals: Counter[str] = Counter()
    for source_id, count in per_source.iter_rows():
        totals[sources[source_id]] += count
    logger.info(f"row list: {rows.height:,} rows, per source {dict(totals)}")
    return dict(totals)


def corpus_ids(column: pa.ChunkedArray, ids: dict[str, int], directory: str) -> np.ndarray:
    """The corpus file id of each path in a ``corpus_file`` column. A path outside the corpus stops the job."""
    parts = []
    for chunk in column.chunks:
        if chunk.null_count:
            raise ValueError("a list has rows without a corpus_file")
        if not pa.types.is_dictionary(chunk.type):
            chunk = chunk.dictionary_encode()
        lookup = []
        for path in chunk.dictionary.to_pylist():
            if str(Path(path).parent) != directory.rstrip("/") or Path(path).name not in ids:
                raise ValueError(f"a list names {path}, which isn't a corpus file under {directory}")
            lookup.append(ids[Path(path).name])
        parts.append(np.asarray(lookup, dtype=np.int32)[chunk.indices.to_numpy(zero_copy_only=False)])
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int32)


def read_list(store: Store, location: str, ids: dict[str, int], directory: str, signal: str | None = None) -> pl.DataFrame:
    """A list of corpus rows as ``file``, ``row`` and ``code``, the code of each rule that removed the row.

    The list's rules come from its ``signals`` column, or its ``reason`` column, else they are ``signal`` for every row.
    A signal ``RULES`` doesn't know stops the job.
    """
    columns = store.schema(location).names
    signal_column = next((c for c in ("signals", "reason") if c in columns), None)
    wanted = ["corpus_file", "row"] + ([signal_column] if signal_column else [])
    table = store.table(location, columns=wanted, dictionary=["corpus_file"])
    frame = pl.DataFrame({"file": corpus_ids(table["corpus_file"], ids, directory), "row": table["row"].to_numpy().astype(np.int64)})
    if signal_column is None:
        if signal is None:
            raise ValueError(f"{location} has no signals and the config gives it none")
        frame = frame.with_columns(pl.lit(signal).alias("signal"))
    else:
        frame = frame.with_columns(pl.Series("signal", table[signal_column]))
        if signal_column == "signals":
            frame = frame.explode("signal")
    unknown = set(frame["signal"].unique().to_list()) - set(RULES)
    if unknown:
        raise ValueError(f"{location} has signals with no rule name: {sorted(map(str, unknown))}")
    logger.info(f"{location}: {table.num_rows:,} rows, {dict(frame['signal'].value_counts().iter_rows())}")
    return frame.select("file", "row", pl.col("signal").replace_strict(RULES).replace_strict(RULE_CODE, return_dtype=pl.UInt8).alias("code"))


def write_removed_by(config: dict[str, Any], store: Store, files: list[dict[str, Any]], meta: Path) -> dict[str, Any]:
    """Write each corpus file's removed rows and their rule codes to ``meta/removed/<id>.parquet``.

    The lists in ``removal_lists`` and ``signal_lists`` are the base. ``final_list`` is the exclusion list training
    read. Every base row must be in it, and its rows outside the base get the final list's own rule (the cap).
    """
    ids = {f["name"]: f["id"] for f in files}
    directory = config["corpus"]
    parts = [read_list(store, location, ids, directory) for location in config["removal_lists"]]
    parts += [read_list(store, location, ids, directory, signal) for signal, location in config["signal_lists"].items()]
    base = pl.concat(parts).unique()
    final_spec = config["final_list"]
    if "sha256" in final_spec and store.sha256(final_spec["path"]) != final_spec["sha256"]:
        raise ValueError(f"{final_spec['path']} isn't the exclusion list the config names")
    final = read_list(store, final_spec["path"], ids, directory, final_spec["signal"]).select("file", "row")
    if final.is_duplicated().any():
        raise ValueError("the final exclusion list holds a row twice")
    base_rows = base.select("file", "row").unique()
    outside = base_rows.join(final, on=["file", "row"], how="anti").height
    if outside:
        raise ValueError(f"{outside:,} rows of the base lists aren't in the final exclusion list")
    capped = final.join(base_rows, on=["file", "row"], how="anti").with_columns(
        pl.lit(RULE_CODE[RULES[final_spec["signal"]]], dtype=pl.UInt8).alias("code")
    )
    removed = pl.concat([base, capped]).sort("file", "row", "code").group_by("file", "row", maintain_order=True).agg("code")
    if removed.height != final.height:
        raise ValueError(f"{removed.height:,} removed rows, the final exclusion list has {final.height:,}")
    sizes = pl.DataFrame({"file": [f["id"] for f in files], "rows": [f["rows"] for f in files]}).cast({"file": removed.schema["file"]})
    beyond = removed.join(sizes, on="file").filter(pl.col("row") >= pl.col("rows")).height
    if beyond:
        raise ValueError(f"{beyond:,} listed rows are past the end of their corpus file")
    (meta / "removed").mkdir(parents=True, exist_ok=True)
    for (file_id,), part in removed.partition_by("file", as_dict=True).items():
        part.select("row", "code").write_parquet(meta / "removed" / f"{file_id}.parquet")
    per_rule = removed.explode("code").group_by("code").len().sort("code")
    summary = {
        "base_rows": base_rows.height,
        "final_rows": final.height,
        "cap_only_rows": capped.height,
        "rows_per_rule": {RULE_NAMES[code]: count for code, count in per_rule.iter_rows()},
    }
    logger.info(f"removed_by: {summary}")
    return summary


def row_source(meta: Path, file_id: int, rows: np.ndarray, names: list[str]) -> list[str]:
    """The source of the given rows of one corpus file, from the row list."""
    codes = np.load(meta / "sources" / f"{file_id}.npy")
    if len(rows) and int(rows.max()) >= len(codes):
        raise ValueError(f"row {int(rows.max())} is past the end of corpus file {file_id}")
    return [names[code] for code in codes[rows]]


# ----------------------------------------------------------------------------------------------------------------------
# The train and excluded parts of one corpus file
# ----------------------------------------------------------------------------------------------------------------------


def retention_time_in_seconds(frame: pl.DataFrame, minutes: list[str]) -> pl.DataFrame:
    """``frame`` with the retention times of the rows whose ``source`` is in ``minutes`` multiplied by 60.

    For example a ProteomeTools row at 35.1 minutes gets 2106.0 seconds. A listed source's value above a day in
    minutes stops the job, because that source doesn't record minutes.
    """
    listed = pl.col("source").is_in(minutes)
    over = frame.filter(listed & (pl.col("retention_time") > MAX_MINUTES))
    if over.height:
        raise ValueError(f"{over.height:,} rows of {sorted(set(over['source']))} have a retention time over {MAX_MINUTES} minutes")
    dtype = frame.schema["retention_time"]
    return frame.with_columns(pl.when(listed).then(pl.col("retention_time") * 60).otherwise(pl.col("retention_time")).cast(dtype))


def retention_time_range(frame: pl.DataFrame) -> dict[str, list[float | None]]:
    """Each source's lowest and highest retention time, in seconds."""
    ranges = frame.group_by("source").agg(pl.col("retention_time").min().alias("low"), pl.col("retention_time").max().alias("high"))
    return {source: [low, high] for source, low, high in ranges.sort("source").iter_rows()}


def merge_ranges(ranges: list[dict[str, list[float | None]]]) -> dict[str, list[float | None]]:
    """The union of several per-source ranges."""
    merged: dict[str, list[float | None]] = {}
    for part in ranges:
        for source, (low, high) in part.items():
            old_low, old_high = merged.get(source, [None, None])
            merged[source] = [
                min((v for v in (old_low, low) if v is not None), default=None),
                max((v for v in (old_high, high) if v is not None), default=None),
            ]
    return dict(sorted(merged.items()))


def build_part(job: dict[str, Any]) -> dict[str, Any]:
    """Write one corpus file's train and excluded parts, and count what they hold.

    Runs in a worker process. ``job`` holds the file, the folder to write to, the meta folder and the source names.
    """
    corpus = pq.ParquetFile(job["path"])
    rows = corpus.metadata.num_rows
    if rows != job["rows"]:
        raise ValueError(f"{job['name']} has {rows:,} rows, expected {job['rows']:,}")
    schema = pa.schema(job["schema"])
    if not corpus.schema_arrow.remove_metadata().equals(pa.schema(list(schema)[: -len(EXTRA)])):
        raise ValueError(f"{job['name']} doesn't have the corpus's columns")
    meta = Path(job["meta"])
    sources = np.load(meta / "sources" / f"{job['id']}.npy")
    if len(sources) != rows:
        raise ValueError(f"the row list has {len(sources):,} rows for {job['name']}, the file has {rows:,}")
    removed_path = meta / "removed" / f"{job['id']}.parquet"
    removed = (
        pl.read_parquet(removed_path).with_columns(
            pl.col("row").cast(pl.Int64), pl.col("code").list.eval(pl.element().replace_strict(dict(enumerate(RULE_NAMES)), return_dtype=pl.String))
        )
        if removed_path.exists()
        else pl.DataFrame(schema={"row": pl.Int64, "code": pl.List(pl.String)})
    ).rename({"code": "removed_by"})
    source_names = dict(enumerate(job["source_names"]))
    folder = Path(job["folder"])
    part = PART.format(number=job["number"])
    counts: dict[str, Any] = {"name": job["name"], "rows": rows, "train": 0, "excluded": 0}
    per_source: Counter[str] = Counter()
    per_rule: Counter[str] = Counter()
    no_scan_number: Counter[str] = Counter()
    ranges = []
    time_index = schema.get_field_index("retention_time")
    offset = 0
    (folder / "train").mkdir(parents=True, exist_ok=True)
    (folder / "excluded").mkdir(parents=True, exist_ok=True)
    with parquet_writer(folder / "train" / part, schema) as train, parquet_writer(folder / "excluded" / part, schema) as excluded:
        for group in range(corpus.num_row_groups):
            table = corpus.read_row_group(group)
            size = table.num_rows
            extras = (
                pl.DataFrame(
                    {
                        "row": pl.Series(np.arange(offset, offset + size), dtype=pl.Int64),
                        "scan": pl.Series(table["scan"]),
                        "source": pl.Series(sources[offset : offset + size]).replace_strict(source_names, return_dtype=pl.String),
                    }
                )
                .join(removed.filter(pl.col("row").is_between(offset, offset + size - 1)), on="row", how="left", maintain_order="left")
                .select(
                    scan_number(pl.col("scan")).alias("scan_number"),
                    "source",
                    pl.lit(None, dtype=pl.String).alias("set"),
                    pl.col("removed_by").fill_null(pl.lit([], dtype=pl.List(pl.String))),
                    pl.lit(job["name"]).alias("corpus_file"),
                    "row",
                )
            )
            if not (extras["row"] == pl.Series(np.arange(offset, offset + size))).all():
                raise ValueError(f"{job['name']}: rows out of order after the join")
            times = retention_time_in_seconds(
                pl.DataFrame({"retention_time": pl.Series(table["retention_time"]), "source": extras["source"]}), job["minutes"]
            )
            table = table.set_column(
                time_index, table.schema.field(time_index), times["retention_time"].to_arrow().cast(table.schema.field(time_index).type)
            )
            ranges.append(retention_time_range(times))
            full = pa.Table.from_arrays([*table.columns, *extras.to_arrow().columns], schema=None, names=[*table.column_names, *EXTRA]).cast(schema)
            kept = extras["removed_by"].list.len() == 0
            train.write_table(full.filter(pa.array(kept.to_numpy())), row_group_size=ROW_GROUP_ROWS)
            excluded.write_table(full.filter(pa.array((~kept).to_numpy())), row_group_size=ROW_GROUP_ROWS)
            counts["train"] += int(kept.sum())
            counts["excluded"] += size - int(kept.sum())
            per_source.update(dict(extras["source"].value_counts().iter_rows()))
            per_rule.update(dict(extras["removed_by"].explode().drop_nulls().value_counts().iter_rows()))
            no_scan_number.update(dict(extras.filter(pl.col("scan_number").is_null())["source"].value_counts().iter_rows()))
            offset += size
    if offset != rows:
        raise ValueError(f"{job['name']}: wrote {offset:,} rows of {rows:,}")
    if counts["excluded"] != removed.height:
        raise ValueError(f"{job['name']}: {counts['excluded']:,} excluded rows, the lists have {removed.height:,}")
    written = {f"{kind}/{part}": {"rows": counts[kind], "sha256": file_sha256(folder / kind / part)} for kind in ("train", "excluded")}
    return counts | {
        "per_source": dict(per_source),
        "per_rule": dict(per_rule),
        "no_scan_number": dict(no_scan_number),
        "retention_time": merge_ranges(ranges),
        "files": written,
    }


# ----------------------------------------------------------------------------------------------------------------------
# The evaluation sets
# ----------------------------------------------------------------------------------------------------------------------


def column(frame: pl.DataFrame, name: str) -> pl.Expr:
    """The column ``name``, or nulls where the frame lacks it."""
    return pl.col(name) if name in frame.columns else pl.lit(None)


def normalise(frame: pl.DataFrame, reference: pa.Schema) -> pl.DataFrame:
    """The corpus's columns, filled from the search's own columns where a row has them, plus ``scan_number``.

    ``scan`` keeps a native ID where the file has one. Otherwise it holds the scan number as text, as the training files
    do for ProteomeTools, PRIDE and Massive-KB rows. A column this function can't place stops the job.
    """
    unknown = sorted(set(frame.columns) - set(reference.names) - MOVED - DROPPED)
    if unknown:
        raise ValueError(f"columns with no place in the published files: {unknown}")
    c = partial(column, frame)
    numbers = [c("scan_number"), c("Scan number")] + ([pl.col("scan")] if "scan" in frame.columns and frame.schema["scan"].is_integer() else [])
    scan_text = pl.coalesce(c("scan").cast(pl.String), *[number.cast(pl.String) for number in numbers])
    filled = {
        "index": pl.coalesce(c("index"), c("Result file index")),
        "scan": scan_text,
        "retention_time": pl.coalesce(c("retention_time"), pl.when(c("Exp").is_not_null()).then(c("Retention time"))),
        "peptide_observed_mz": pl.coalesce(c("peptide_observed_mz"), c("theoretical_mz")),
        "delta_mass": pl.coalesce(c("delta_mass"), c("Mass error")),
        "experiment_name": pl.coalesce(c("experiment_name"), c("Exp")),
        "unmodified_peptide": pl.coalesce(c("unmodified_peptide"), pl.col("sequence").str.replace_all(NOT_A_RESIDUE, "")),
    }
    polars_schema = pl.DataFrame(reference.empty_table()).schema
    out = frame.select(
        *[filled.get(name, c(name)).cast(dtype).alias(name) for name, dtype in polars_schema.items()],
        pl.coalesce(*[number.cast(pl.Int64) for number in numbers], scan_number(scan_text)).alias("scan_number"),
    )
    disagree = out.filter(scan_number(pl.col("scan")).is_not_null() & (scan_number(pl.col("scan")) != pl.col("scan_number"))).height
    if disagree:
        raise ValueError(f"{disagree:,} rows have a scan number that disagrees with their scan")
    return out


def provenance_source(path: str, corpus: str, ids: dict[str, int]) -> tuple[str | None, int | None]:
    """For a file an evaluation row came from: its source, or for a corpus file None and the file's id."""
    parent, name = str(Path(path).parent), Path(path).name
    if parent == corpus.rstrip("/"):
        if name not in ids:
            raise ValueError(f"{path} is in the corpus folder but isn't a corpus file")
        return None, ids[name]
    if parent.endswith("/lcfm_splits"):
        return "lcfm", None
    match = re.search(r"/identity_splits_parquet/(acpt|phospho|pride|massivekb)$", parent)
    if match:
        return match.group(1), None
    match = re.fullmatch(r"(acpt|phospho|pride|massivekb|lcfm)_valid\.parquet", name)
    if parent.endswith("/validation_subsets_splits") and match:
        return match.group(1), None
    raise ValueError(f"can't tell the source of {path}")


def with_provenance(
    rows: pl.DataFrame, origins: pl.DataFrame, corpus: str, files: list[dict[str, Any]], meta: Path, names: list[str]
) -> pl.DataFrame:
    """``rows`` with ``source``, ``corpus_file`` and ``row`` from ``origins``, the file and row each one came from."""
    if origins.height != rows.height:
        raise ValueError(f"{origins.height:,} provenance rows for {rows.height:,} rows")
    ids = {f["name"]: f["id"] for f in files}
    by_id = {f["id"]: f["name"] for f in files}
    paths = origins["corpus_file"].unique().to_list()
    resolved = {path: provenance_source(path, corpus, ids) for path in paths}
    source = [resolved[path][0] for path in origins["corpus_file"]]
    file_id = [resolved[path][1] for path in origins["corpus_file"]]
    frame = pl.DataFrame(
        {"source": source, "file_id": file_id, "origin_row": origins["row"].cast(pl.Int64)},
        schema_overrides={"source": pl.String, "file_id": pl.Int64},
    )
    frame = frame.with_row_index("i")
    from_corpus = frame.filter(pl.col("file_id").is_not_null())
    filled = []
    for (fid,), group in from_corpus.partition_by("file_id", as_dict=True).items():
        filled.append(group.with_columns(pl.Series("source", row_source(meta, int(fid), group["origin_row"].to_numpy(), names), dtype=pl.String)))
    frame = pl.concat([frame.filter(pl.col("file_id").is_null()), *filled]).sort("i")
    origin = frame.select(
        "source",
        pl.col("file_id").replace_strict(by_id, default=None, return_dtype=pl.String).alias("corpus_file"),
        pl.when(pl.col("file_id").is_not_null()).then(pl.col("origin_row")).alias("row"),
    )
    return pl.concat([rows.drop(["source", "corpus_file", "row"], strict=False), origin], how="horizontal")


def same_rows(store: Store, first: str, second: str) -> None:
    """Stop unless two Parquet files hold the same rows: the same bytes, or the same table."""
    if store.sha256(first) == store.sha256(second):
        return
    a, b = store.frame(first), store.frame(second)
    if sorted(a.columns) != sorted(b.columns) or not a.select(sorted(a.columns)).equals(b.select(sorted(a.columns)), null_equal=True):
        raise ValueError(f"{first} and {second} don't hold the same rows")


def matched_in(rows: pl.DataFrame, location: str, store: Store) -> pl.DataFrame:
    """The ``corpus_file`` and ``row`` of each row, from the file it was copied from. Each row must match exactly one."""
    source = store.frame(location)
    columns = rows.columns
    missing = set(columns) - set(source.columns)
    if missing:
        raise ValueError(f"{location} lacks columns {sorted(missing)}")
    left = rows.select(rows.hash_rows(seed=0).alias("hash")).with_row_index("i")
    right = source.select(source.select(columns).cast(rows.schema).hash_rows(seed=0).alias("hash"), "corpus_file", "row")
    joined = left.join(right, on="hash", how="left")
    matches = joined.group_by("i").agg(pl.col("row").count().alias("n"))
    if matches["n"].min() != 1 or matches["n"].max() != 1 or matches.height != rows.height:
        raise ValueError(f"not every row matches exactly one row of {location}: {matches['n'].value_counts().rows()}")
    return joined.sort("i").select("corpus_file", "row")


def write_set(frame: pl.DataFrame, name: str, split: str, reference: pa.Schema, staging: Path, minutes: list[str]) -> dict[str, Any]:
    """Write one evaluation set as ``<split>/<name>.parquet``, with retention times in seconds, and count its rows per source."""
    if frame["source"].null_count():
        raise ValueError(f"{split}/{name}: {frame['source'].null_count():,} rows without a source")
    frame = retention_time_in_seconds(frame, minutes)
    out = frame.with_columns(pl.lit(name).alias("set"), pl.lit([], dtype=pl.List(pl.String)).alias("removed_by")).select(*reference.names, *EXTRA)
    path = staging / split / f"{name}.parquet"
    write_parquet(out.to_arrow(), path, output_schema(reference))
    summary = {
        "rows": out.height,
        "sha256": file_sha256(path),
        "per_source": dict(out["source"].value_counts().sort("source").iter_rows()),
        "from_corpus": out.height - out["corpus_file"].null_count(),
        "no_scan_number": out["scan_number"].null_count(),
        "retention_time": retention_time_range(out),
    }
    logger.info(f"{split}/{name}: {summary}")
    return summary


def build_evaluation(
    config: dict[str, Any], store: Store, files: list[dict[str, Any]], reference: pa.Schema, meta: Path, names: list[str], staging: Path
) -> dict[str, Any]:
    """Write every validation and test set under ``staging``, and count them."""
    corpus = config["corpus"]
    minutes = config["retention_time_minutes"]
    provenance = partial(with_provenance, corpus=corpus, files=files, meta=meta, names=names)
    summary: dict[str, Any] = {"validation": {}, "test": {}}

    validation = config["validation"]
    origins = store.frame(validation["provenance"])
    for name, location in validation["sets"].items():
        raw = store.frame(location)
        rows = provenance(normalise(raw, reference), origins.filter(pl.col("group") == name))
        if name != "modifications" and set(rows["source"].unique().to_list()) != {name}:
            raise ValueError(f"validation {name} has rows of sources {rows['source'].unique().to_list()}")
        summary["validation"][name] = write_set(rows, name, "validation", reference, staging, minutes)

    for name, spec in config["test"]["sets"].items():
        raw = store.frame(spec["path"])
        if "same_as" in spec:
            same_rows(store, spec["path"], spec["same_as"])
        if "provenance" in spec:
            origins = store.frame(spec["provenance"], columns=["corpus_file", "row"])
        elif "matched_in" in spec:
            origins = matched_in(raw, spec["matched_in"], store)
        else:
            origins = raw.select("corpus_file", "row")
        rows = provenance(normalise(raw, reference), origins)
        if spec.get("single_source") and set(rows["source"].unique().to_list()) != {name}:
            raise ValueError(f"test {name} has rows of sources {rows['source'].unique().to_list()}")
        summary["test"][name] = write_set(rows, name, "test", reference, staging, minutes)

    for group, sets in (("biological", config["test"]["biological"]), ("ninespecies_v2", config["test"]["ninespecies_v2"])):
        prefix = "bio_" if group == "biological" else "9spv2_"
        for name, pattern in sets.items():
            paths = sorted(glob(pattern))
            if not paths:
                raise FileNotFoundError(f"no files match {pattern}")
            raw = pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed")
            rows = normalise(raw, reference).with_columns(
                pl.lit(group).alias("source"), pl.lit(None, dtype=pl.String).alias("corpus_file"), pl.lit(None, dtype=pl.Int64).alias("row")
            )
            summary["test"][f"{prefix}{name}"] = write_set(rows, f"{prefix}{name}", "test", reference, staging, minutes)
    return summary


def build_peptide_registry(config: dict[str, Any], staging: Path) -> dict[str, Any]:
    """Write the registry with ``training_releases``, and the test sets' missing peptides added as ``test``."""
    spec = config["registry"]
    source = fetch_registry(spec["path"])
    registry = pl.read_parquet(source.path, columns=["peptide", "split"])
    read: dict[tuple[str, int], pl.Series] = {}
    earlier = {}
    for version, release in spec["training_releases"].items():
        key = (release["files"], int(release["rows"]))
        if key not in read:
            read[key] = training_peptides(release["files"], int(release["rows"]))
        earlier[str(version)] = read[key]
    benchmarks = {
        path.stem: pl.read_parquet(path, columns=["sequence"]).select(registry_key(pl.col("sequence")).alias("peptide"))["peptide"]
        for path in sorted((staging / "test").glob("*.parquet"))
    }
    final, summary = build_registry(registry, str(config["release"]), earlier, benchmarks)
    final.write_parquet(staging / "peptide_registry.parquet")
    summary |= {"registry": spec["path"], "registry_sha256": source.sha256}
    logger.info(f"registry: {summary}")
    return summary


# ----------------------------------------------------------------------------------------------------------------------
# Hub
# ----------------------------------------------------------------------------------------------------------------------


class Hub:
    """Uploads to the dataset repository, retrying errors that may pass. ``dry_run`` uploads nothing."""

    def __init__(self, repo: str, revision: str, dry_run: bool) -> None:
        self.repo, self.revision, self.dry_run = repo, revision, dry_run
        self.api = None
        if not dry_run:
            from huggingface_hub import HfApi

            self.api = HfApi()
            logger.info(f"Hugging Face account: {self.api.whoami()['name']}")
            if revision != "main":
                self.api.create_branch(repo, repo_type="dataset", branch=revision, revision="main", exist_ok=True)

    def files(self) -> set[str]:
        """The files in the repository at the revision."""
        if self.api is None:
            return set()
        return set(self.api.list_repo_files(self.repo, repo_type="dataset", revision=self.revision))

    def upload(self, folder: Path, message: str) -> str | None:
        """Upload a folder's files to the repository's root in one commit, and return the commit."""
        if self.api is None:
            logger.info(f"dry run, not uploaded: {message}")
            return None
        for attempt in range(5):
            try:
                info = self.api.upload_folder(
                    repo_id=self.repo, repo_type="dataset", revision=self.revision, folder_path=folder, commit_message=message
                )
                logger.info(f"uploaded {message}: {info.oid}")
                return info.oid
            except Exception as error:  # noqa: BLE001
                status = getattr(getattr(error, "response", None), "status_code", None)
                if status is not None and status < 500 and status != 429:
                    raise
                wait = 60 * 2**attempt
                logger.warning(f"upload of {message} failed ({error}), retrying in {wait} s")
                time.sleep(wait)
        raise RuntimeError(f"upload of {message} failed five times")


def upload_and_clear(hub: Hub, folder: Path, message: str, keep: bool) -> str | None:
    """Upload a chunk folder, then delete it unless ``keep``."""
    commit = hub.upload(folder, message)
    if not keep:
        shutil.rmtree(folder)
    return commit


def build_parts(
    files: list[dict[str, Any]], schema: pa.Schema, sources: list[str], meta: Path, staging: Path, hub: Hub, args: argparse.Namespace
) -> list[dict[str, Any]]:
    """Write and upload every corpus file's train and excluded parts, ``args.chunk`` files per commit.

    A chunk is written while the previous one uploads, so at most two chunks are on disk.
    """
    present = set() if args.rebuild else hub.files()
    todo = [
        f
        for f in sorted(files, key=lambda f: f["number"])
        if not {f"train/{PART.format(number=f['number'])}", f"excluded/{PART.format(number=f['number'])}"} <= present
    ]
    logger.info(f"parts: {len(files) - len(todo)} corpus files already uploaded, {len(todo)} to go")
    chunks = [todo[i : i + args.chunk] for i in range(0, len(todo), args.chunk)]
    results: list[dict[str, Any]] = []
    fields = [(field.name, field.type) for field in schema]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool, ThreadPoolExecutor(max_workers=1) as uploader:
        pending: Future | None = None
        for index, chunk in enumerate(chunks):
            folder = staging / "parts" / f"chunk-{index:03d}"
            jobs = [
                {**f, "schema": fields, "meta": str(meta), "source_names": sorted(set(sources)), "folder": str(folder), "minutes": args.minutes}
                for f in chunk
            ]
            chunk_results = list(pool.map(build_part, jobs))
            results += chunk_results
            done = sum(r["rows"] for r in results)
            logger.info(f"chunk {index + 1}/{len(chunks)} written, {done:,} corpus rows so far")
            if pending is not None:
                pending.result()
            numbers = [f["number"] for f in chunk]
            message = f"Add the train and excluded parts of corpus files {min(numbers)} to {max(numbers)}"
            pending = uploader.submit(upload_and_clear, hub, folder, message, args.dry_run)
        if pending is not None:
            pending.result()
    return results


def footer(fs: Any, location: str) -> tuple[int, pa.Schema]:
    """A Parquet file's rows and columns on the Hub, read from its footer. Retries errors that may pass."""
    for attempt in range(4):
        try:
            with fs.open(location, "rb") as handle:
                metadata = pq.ParquetFile(handle)
                return metadata.metadata.num_rows, metadata.schema_arrow.remove_metadata()
        except Exception as error:  # noqa: BLE001
            if attempt == 3:
                raise
            logger.warning(f"reading the footer of {location} failed ({error}), retrying")
            time.sleep(30 * (attempt + 1))
    raise AssertionError("unreachable")


def verify(hub: Hub, written: dict[str, dict[str, Any]], totals: dict[str, int], schema: pa.Schema, configs: list[tuple[str, str]]) -> dict[str, Any]:
    """Check the repository against what this job wrote, then load the first row of each config.

    ``written`` maps each file to its rows and SHA-256, either of which may be None for a part an earlier run
    uploaded. A file whose hash is known must have it on the Hub. The others, and one file per folder, have their footer
    read for their rows and columns. ``totals`` maps a folder such as ``train/`` to the rows its files must hold.
    """
    from datasets import load_dataset
    from huggingface_hub import HfFileSystem
    from huggingface_hub.hf_api import RepoFile

    assert hub.api is not None
    commit = hub.api.repo_info(hub.repo, repo_type="dataset", revision=hub.revision).sha
    tree = {
        entry.path: entry
        for entry in hub.api.list_repo_tree(hub.repo, repo_type="dataset", revision=commit, recursive=True)
        if isinstance(entry, RepoFile)
    }
    missing = sorted(set(written) - set(tree))
    if missing:
        raise ValueError(f"files missing from the repository: {missing[:20]}")
    on_hub = {path: entry.lfs.sha256 for path, entry in tree.items() if entry.lfs is not None}
    hashed = {path for path, info in written.items() if info.get("sha256") and path in on_hub}
    wrong = [path for path in hashed if on_hub[path] != written[path]["sha256"]]
    if wrong:
        raise ValueError(f"files whose content differs on the Hub: {wrong[:20]}")
    sample = {next(path for path in sorted(written) if path.startswith(folder)) for folder in ("train/", "excluded/", "validation/", "test/")}
    unchecked = {path for path, info in written.items() if path not in hashed or info.get("rows") is None}
    to_read = sorted(unchecked | sample)
    fs = HfFileSystem()
    with ThreadPoolExecutor(max_workers=8) as pool:
        footers = dict(zip(to_read, pool.map(lambda path: footer(fs, f"datasets/{hub.repo}@{commit}/{path}"), to_read), strict=True))
    differ = [path for path, (_, columns) in footers.items() if path != "peptide_registry.parquet" and not columns.equals(schema)]
    if differ:
        raise ValueError(f"files whose columns differ on the Hub: {differ}")
    rows = {path: int(info["rows"]) if info.get("rows") is not None else footers[path][0] for path, info in written.items()}
    folder_rows: Counter[str] = Counter()
    for path, count in rows.items():
        folder_rows[path.split("/")[0] + "/"] += count
    off = {folder: (folder_rows[folder], expected) for folder, expected in totals.items() if folder_rows[folder] != expected}
    if off:
        raise ValueError(f"folders whose rows differ from the expected: {off}")
    loaded = {}
    for config, split in configs:
        first = next(iter(load_dataset(hub.repo, config, split=split, revision=commit, streaming=True)))
        loaded[config] = sorted(first)
    try:
        load_dataset(hub.repo, split="test", revision=commit, streaming=True)
        default_test = "loaded"
    except Exception as error:  # noqa: BLE001
        default_test = f"refused, {type(error).__name__}: {str(error)[:200]}"
    summary = {
        "commit": commit,
        "files_checked": len(written),
        "hashes_matched": len(hashed),
        "footers_read": len(footers),
        "rows_per_folder": dict(folder_rows),
        "columns_per_config": loaded,
        "default_config_test_split": default_test,
    }
    logger.info(f"verified: {summary}")
    return summary


def promote(hub: Hub, target: str, paths: list[str]) -> dict[str, Any]:
    """Copy ``paths`` from the job's revision to the branch ``target`` in one commit, and check what ``target`` holds.

    Stored (LFS) files are copied on the Hub's side, so nothing uploads again. Small files, such as the card, are read
    from the revision and committed. Each copied file must then have the same SHA-256 on ``target`` as on the revision.
    """
    from huggingface_hub import CommitOperationAdd, CommitOperationCopy, hf_hub_download
    from huggingface_hub.hf_api import RepoFile

    assert hub.api is not None
    staged = hub.api.repo_info(hub.repo, repo_type="dataset", revision=hub.revision).sha
    if staged is None:
        raise ValueError(f"{hub.revision} has no commit")
    tree = {
        entry.path: entry
        for entry in hub.api.list_repo_tree(hub.repo, repo_type="dataset", revision=staged, recursive=True)
        if isinstance(entry, RepoFile)
    }
    missing = sorted(set(paths) - set(tree))
    if missing:
        raise ValueError(f"files missing from {hub.revision}: {missing[:20]}")
    operations: list[CommitOperationAdd | CommitOperationCopy] = []
    for path in sorted(paths):
        if tree[path].lfs is not None:
            operations.append(CommitOperationCopy(src_path_in_repo=path, path_in_repo=path, src_revision=staged))
        else:
            local = hf_hub_download(hub.repo, path, repo_type="dataset", revision=staged)
            operations.append(CommitOperationAdd(path_in_repo=path, path_or_fileobj=Path(local).read_bytes()))
    parent = hub.api.repo_info(hub.repo, repo_type="dataset", revision=target).sha
    message = f"Promote {len(paths)} files from {hub.revision} ({staged[:8]})"
    commit = hub.api.create_commit(
        hub.repo, repo_type="dataset", revision=target, operations=operations, commit_message=message, parent_commit=parent
    ).oid
    promoted = {
        entry.path: entry
        for entry in hub.api.list_repo_tree(hub.repo, repo_type="dataset", revision=commit, recursive=True)
        if isinstance(entry, RepoFile)
    }

    def content(entry: RepoFile) -> str:
        return entry.lfs.sha256 if entry.lfs is not None else entry.blob_id

    differ = [path for path in paths if path not in promoted or content(promoted[path]) != content(tree[path])]
    if differ:
        raise ValueError(f"files that differ on {target} after the copy: {differ[:20]}")
    summary = {"from": staged, "target": target, "commit": commit, "files": len(paths)}
    logger.info(f"promoted: {summary}")
    return summary


def card(template: Path, values: dict[str, Any]) -> str:
    """The card, with each ``$name`` in the template filled in. Numbers get thousands separators."""
    text = string.Template(template.read_text())
    return text.substitute({key: f"{value:,}" if isinstance(value, int) else value for key, value in values.items()})


def main(argv: list[str] | None = None) -> None:
    """Build the release, upload it and check what the Hub holds."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--staging", required=True, type=Path, help="local folder for the files before they upload")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk", type=int, default=12, help="corpus files per commit")
    parser.add_argument("--summary", help="where to write summary.json, local or s3://")
    parser.add_argument("--dry-run", action="store_true", help="write everything under --staging and upload nothing")
    parser.add_argument("--revision", help="the branch to upload to, created from main if missing. Default: the config's revision")
    parser.add_argument("--rebuild", action="store_true", help="write and upload every part, even one the branch holds")
    parser.add_argument("--promote", metavar="BRANCH", help="after the checks, copy every file written to BRANCH in one commit")
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text())
    store = Store(config.get("s3_keys", {}))
    revision = args.revision or config.get("revision", "main")
    if args.promote and (args.promote == revision or args.dry_run):
        raise ValueError("--promote needs an upload to another branch than the one it promotes to")
    args.minutes = list(config["retention_time_minutes"])
    hub = Hub(config["repo"], revision, args.dry_run)
    meta = args.staging / "meta"
    summary: dict[str, Any] = {"config": str(args.config), "repo": config["repo"], "revision": hub.revision}

    files, reference, sources = read_corpus(config, store)
    summary["row_list_per_source"] = write_row_sources(config, store, files, sources, meta)
    summary["removed_by"] = write_removed_by(config, store, files, meta)
    expected_rows = config["expected_rows"]
    if summary["removed_by"]["final_rows"] != expected_rows["excluded"]:
        raise ValueError(f"{summary['removed_by']['final_rows']:,} excluded rows, expected {expected_rows['excluded']:,}")

    evaluation = args.staging / "evaluation"
    summary["evaluation"] = build_evaluation(config, store, files, reference, meta, sorted(set(sources)), evaluation)
    for split in ("validation", "test"):
        for name, rows in expected_rows[split].items():
            if summary["evaluation"][split].get(name, {}).get("rows") != rows:
                raise ValueError(f"{split}/{name} has {summary['evaluation'][split].get(name, {}).get('rows')} rows, expected {rows:,}")
        extra = set(summary["evaluation"][split]) - set(expected_rows[split])
        if extra:
            raise ValueError(f"{split} sets without an expected row count: {sorted(extra)}")
    summary["registry"] = build_peptide_registry(config, evaluation)
    written: dict[str, dict[str, Any]] = {
        f"{split}/{name}.parquet": {"rows": counts["rows"], "sha256": counts["sha256"]}
        for split in ("validation", "test")
        for name, counts in summary["evaluation"][split].items()
    }
    written["peptide_registry.parquet"] = {"rows": summary["registry"]["peptides"], "sha256": file_sha256(evaluation / "peptide_registry.parquet")}
    message = f"Add the validation and test sets and the peptide registry of InstaNovo v{config['release']}"
    summary["evaluation_commit"] = upload_and_clear(hub, evaluation, message, args.dry_run)

    schema = output_schema(reference)
    parts = build_parts(files, schema, sources, meta, args.staging, hub, args)
    summary["parts_built"] = len(parts)
    if len(parts) == len(files):
        train = sum(p["train"] for p in parts)
        if train != expected_rows["train"] or sum(p["excluded"] for p in parts) != expected_rows["excluded"]:
            raise ValueError(f"{train:,} train rows, expected {expected_rows['train']:,}")
        summary["parts"] = {
            "train": train,
            "excluded": sum(p["excluded"] for p in parts),
            "per_source": dict(sum((Counter(p["per_source"]) for p in parts), Counter())),
            "per_rule": dict(sum((Counter(p["per_rule"]) for p in parts), Counter())),
            "no_scan_number": dict(sum((Counter(p["no_scan_number"]) for p in parts), Counter())),
            "retention_time": merge_ranges([p["retention_time"] for p in parts]),
        }

    registry = summary["registry"]["split"]
    values = {
        "release": str(config["release"]),
        "train_rows": expected_rows["train"],
        "excluded_rows": expected_rows["excluded"],
        "corpus_rows": expected_rows["train"] + expected_rows["excluded"],
        "validation_rows": sum(expected_rows["validation"].values()),
        "test_rows": sum(expected_rows["test"].values()),
        "registry_peptides": summary["registry"]["peptides"],
        "registry_train": registry.get("train", 0),
        "registry_validation": registry.get("validation", 0),
        "registry_test": registry.get("test", 0),
    }
    readme = args.staging / "card"
    readme.mkdir(parents=True, exist_ok=True)
    (readme / "README.md").write_text(card(Path(config["card"]), values))
    summary["card_commit"] = hub.upload(readme, f"Add the card of InstaNovo v{config['release']}")
    if args.summary:
        store.write_json(summary, args.summary)

    if not args.dry_run:
        for f in files:
            for kind in ("train", "excluded"):
                written.setdefault(f"{kind}/{PART.format(number=f['number'])}", {"rows": None, "sha256": None})
        for part in parts:
            written |= part["files"]
        summary["verify"] = verify(
            hub,
            written,
            {"train/": expected_rows["train"], "excluded/": expected_rows["excluded"]},
            schema,
            [("default", "train"), ("validation", "validation"), ("test", "test"), ("uncleaned", "train"), ("peptide_registry", "train")],
        )
        if args.promote:
            summary["promote"] = promote(hub, args.promote, [*written, "README.md"])
    if args.summary:
        store.write_json(summary, args.summary)
    logger.info(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()

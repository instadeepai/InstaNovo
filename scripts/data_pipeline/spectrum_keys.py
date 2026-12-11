r"""One spectrum key per row: the USI (no interpretation), plus SPLASH, for training, validation and test.

For every row of every ``--set NAME=GLOB``, by source:
- **LCFM** carries ``usi``; the interpretation (``…:scan:N:PEPTIDE/2``) is stripped.
- **CompOmics PRIDE** rows take their USI from ``--compomics-usi`` (raw file and scan matched against the raw
  files' headers).
- **MassIVE-KB** rows name their run (``MSV…__RAW__<run>``) and scan. The collection is the project that hosts the
  raw file (``--runs``, the corpus raw-file list), so MassIVE's reanalysis of a PRIDE dataset maps to the original.
- **Phospho** rows take project, raw file and scan from ``--phospho`` (unambiguous provenance matches only).
- **AC-PT** rows are named by pool family. They take the USI of a byte-identical LCFM row (same SPLASH, charge and
  precursor m/z), else are traced through ProteomeTools' MaxQuant scans (``trace``).
- Any row still without a USI takes that of a byte-identical keyed row, if exactly one USI has its SPLASH.

Each row also gets its SPLASH (mass-spectrometry-traits), ``acquisition`` and charge.

``--splash-wheel`` installs the SPLASH implementation when it isn't installed yet, after checking the wheel against
``--splash-wheel-sha256``.

Writes, to ``--output`` (a local directory or any fsspec URL): ``keys/<set>/<n>.parquet`` (``corpus_file, row, usi,
key_status, splash, source, acquisition, precursor_charge, label_key``) and ``summary.json``: keyed share per set,
source and status; DIA rows with and without a charge; USIs carrying more than one label; USIs and SPLASH codes shared
between sets.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.data_pipeline import storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("spectrum_keys")
LIGHT = ("experiment_name", "usi", "scan", "retention_time", "precursor_charge", "precursor_mz", "acquisition", "sequence")
USI_CORE = r"^(mzspec:[^:]+:[^:]+:scan:\d+)"
# A ProteomeTools pool family, as AC-PT names its rows (``TUM_first_pool``, ``Thermo_SRM_Pool``).
FAMILY = r"((?:TUM_[A-Za-z0-9]+(?:_[A-Za-z]+)*?|Thermo_SRM_Pool))(?:_\d|$)"


def read_any(path: str, columns: list[str] | None = None) -> pl.DataFrame:
    """Read a Parquet file, local or at any fsspec URL."""
    return storage.read_parquet(path, columns=columns)


def run_name(column: str) -> pl.Expr:
    """A run's raw-file name without the MassIVE-KB prefix or a file extension."""
    return pl.col(column).str.replace(r"^.*__RAW__", "").str.replace(r"\.(mzML|raw|RAW|mgf)$", "")


def scan_number(column: str) -> pl.Expr:
    """The scan number at the end of a scan field (an integer, or a string such as ``... scan=1234``)."""
    return pl.col(column).cast(pl.String).str.extract(r"(\d+)\s*$", 1).cast(pl.Int64)


def trace(rows: pl.DataFrame, mq: pl.DataFrame, rt_tolerance: float) -> pl.DataFrame:
    """Give AC-PT rows the raw file of their MaxQuant scan, when exactly one matches.

    A row's candidates are the identified MaxQuant scans of its pool family with the same scan number and charge and a
    retention time within ``rt_tolerance`` minutes. Retention times are bucketed by twice the tolerance, looking in a
    row's own and both neighbouring buckets finds every candidate once, without joining every scan of the family.
    """
    width = 2 * rt_tolerance
    candidates = (
        rows.select("row_id", "family", "scan", "charge", "retention_time")
        .with_columns(bucket=pl.concat_list([(pl.col("retention_time") / width).floor().cast(pl.Int64) + o for o in (-1, 0, 1)]))
        .explode("bucket")
        .join(
            mq.select("family", "scan", "charge", "rt", pl.col("run").alias("traced_run")).with_columns(
                bucket=(pl.col("rt") / width).floor().cast(pl.Int64)
            ),
            on=["family", "scan", "charge", "bucket"],
        )
        .filter((pl.col("retention_time") - pl.col("rt")).abs() <= rt_tolerance)
        .group_by("row_id")
        .agg(pl.len().alias("candidates"), pl.col("traced_run").first())
    )
    unique = candidates.filter(pl.col("candidates") == 1).select("row_id", pl.col("traced_run").alias("run"))
    return rows.drop("run").join(unique, on="row_id", how="left")


def ensure_splash(wheel: str | None, sha256: str | None) -> None:
    """Install the SPLASH implementation from ``wheel`` unless it is already importable, checking the wheel's hash."""
    if importlib.util.find_spec("mass_spectrometry") is not None:
        return
    if not wheel or not sha256:
        raise ModuleNotFoundError("mass_spectrometry (SPLASH) is not installed, pass --splash-wheel and --splash-wheel-sha256")
    data = storage.read_bytes(wheel)
    found = hashlib.sha256(data).hexdigest()
    if found != sha256:
        raise ValueError(f"{wheel}: sha256 {found}, expected {sha256}")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / storage.file_name(wheel)
        local.write_bytes(data)
        subprocess.run(["uv", "pip", "install", "--python", sys.executable, str(local)], check=True)


def splashes(mz_col: pa.ChunkedArray, it_col: pa.ChunkedArray) -> list[str | None]:
    """Return the SPLASH of every spectrum in two list columns, None where SPLASH rejects it."""
    import mass_spectrometry  # ty: ignore[import-not-found]

    out: list[str | None] = []
    for mz_chunk, it_chunk in zip(mz_col.chunks, it_col.chunks, strict=True):
        offsets = mz_chunk.offsets.to_numpy()
        mz = mz_chunk.values.to_numpy(zero_copy_only=False).astype(np.float64)
        it = it_chunk.values.to_numpy(zero_copy_only=False).astype(np.float64)
        for i in range(len(offsets) - 1):
            a, b = offsets[i], offsets[i + 1]
            m, n = mz[a:b], it[a:b]
            ok = np.isfinite(m) & np.isfinite(n) & (n > 0)
            try:
                out.append(mass_spectrometry.splash(list(zip(m[ok].tolist(), n[ok].tolist(), strict=True))) if ok.any() else None)
            except ValueError:
                out.append(None)
    return out


def scan_file(task: tuple[int, str, str]) -> str:
    """Write the light columns, source and SPLASH of every row of one file to a shard; return the shard path."""
    file_id, path, shard_dir = task
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    cols = [c for c in LIGHT if c in names]
    parts = []
    offset = 0
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=[*cols, "mz_array", "intensity_array"])
        df = cast(pl.DataFrame, pl.from_arrow(t.select(cols))).with_columns(
            pl.int_range(offset, offset + t.num_rows, dtype=pl.UInt32).alias("row"),
            pl.Series("splash", splashes(t.column("mz_array"), t.column("intensity_array")), dtype=pl.String),
        )
        offset += t.num_rows
        parts.append(df)
    df = pl.concat(parts, how="diagonal_relaxed")
    for c in LIGHT:
        if c not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.String).alias(c))
    exp = pl.col("experiment_name").cast(pl.String)
    usi = pl.col("usi").cast(pl.String)
    df = df.with_columns(
        source=pl.when(usi.is_not_null())
        .then(pl.lit("lcfm"))
        .when(exp.str.contains(r"^MSV\d+__"))
        .then(pl.lit("massivekb"))
        .when(exp.str.contains(r"^PXD\d+_[A-Za-z]+$"))
        .then(pl.lit("pride"))
        .when(exp.str.contains(r"TUM_|Thermo_SRM_Pool"))
        .then(pl.lit("acpt"))
        .otherwise(pl.lit("other")),
        usi_core=usi.str.extract(USI_CORE, 1),
        usi_has_interpretation=usi.str.contains(r":scan:\d+:.+"),
        usi_scan=usi.str.extract(r":scan:(\d+)", 1).cast(pl.Int64),
        run=run_name("experiment_name"),
        family=exp.str.extract(FAMILY, 1),
        scan_n=scan_number("scan"),
        msv=exp.str.extract(r"^(MSV\d+)__", 1),
        precursor_charge=pl.col("precursor_charge").cast(pl.Int64),
        precursor_mz=pl.col("precursor_mz").cast(pl.Float64),
        acquisition=pl.col("acquisition").cast(pl.String),
        label_key=pl.col("sequence")
        .cast(pl.String)
        .str.replace_all(r"\[[^\]]*\]|\([^)]*\)", "")
        .str.replace_all(r"[^A-Z]", "")
        .str.replace_all("I", "L"),
        retention_time=pl.col("retention_time").cast(pl.Float64),
        file_id=pl.lit(file_id, dtype=pl.UInt32),
    ).with_columns(by_family=(exp == pl.col("family")).fill_null(False))
    out = f"{shard_dir}/{file_id:06d}.parquet"
    df.drop("usi", "sequence", "scan").write_parquet(out)
    return out


def main(argv: list[str] | None = None) -> None:
    """Build the keys and the summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", action="append", required=True, help="NAME=GLOB")
    parser.add_argument("--compomics-usi", required=True)
    parser.add_argument("--runs", required=True, help="raw-file list runs.parquet (dataset, project, run, file_project)")
    parser.add_argument("--phospho", required=True, help="phospho provenance.parquet")
    parser.add_argument("--maxquant", required=True)
    parser.add_argument("--rt-tolerance", type=float, default=0.005)
    parser.add_argument("--mz-tolerance", type=float, default=1e-4, help="Da, for SPLASH matches")
    parser.add_argument("--workers", type=int, default=30)
    parser.add_argument("--splash-wheel", default=None, help="wheel of the SPLASH implementation, installed if missing")
    parser.add_argument("--splash-wheel-sha256", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--work-dir", default="/tmp/spectrum_keys_work")
    args = parser.parse_args(argv)
    ensure_splash(args.splash_wheel, args.splash_wheel_sha256)
    work = Path(args.work_dir)
    shard_dir = work / "shards"
    # Shards are named by file number, so a shard left by an earlier run would be read as one of this run's.
    shutil.rmtree(shard_dir, ignore_errors=True)
    shard_dir.mkdir(parents=True)

    listed = [(name, f) for raw in args.set for name, pattern in [raw.split("=", 1)] for f in storage.glob(pattern)]
    files = pl.DataFrame(
        {"file_id": list(range(len(listed))), "set": [n for n, _ in listed], "corpus_file": [f for _, f in listed]},
        schema={"file_id": pl.UInt32, "set": pl.String, "corpus_file": pl.String},
    )
    tasks = [(i, f, str(shard_dir)) for i, (_, f) in enumerate(listed)]
    logger.info(f"{len(tasks)} files")

    def by_path(frame: pl.DataFrame, column: str = "corpus_file") -> pl.DataFrame:
        """Replace a path column by file_id (rows whose path isn't one of ours are dropped)."""
        return frame.join(files.select(pl.col("corpus_file").alias(column), "file_id"), on=column).drop(column)

    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            for i, _ in enumerate(pool.map(scan_file, tasks), 1):
                if i % 50 == 0 or i == len(tasks):
                    logger.info(f"read and hashed {i}/{len(tasks)} files")
    else:
        for task in tasks:
            scan_file(task)
    shards = pl.scan_parquet(f"{shard_dir}/*.parquet")
    set_of = files.select("file_id", "set")
    # Narrow base table; SPLASH and USI are joined as 64-bit hashes, and their strings only read back when writing.
    base = (
        shards.select(
            "file_id",
            "row",
            "source",
            pl.col("splash").hash(seed=0).alias("splash_h"),
            pl.col("splash").is_not_null().alias("has_splash"),
            "precursor_charge",
            "precursor_mz",
            "acquisition",
            pl.col("label_key").hash(seed=0).alias("label_h"),
        )
        .collect()
        .join(set_of, on="file_id")
    )
    logger.info(f"{base.height:,} rows")
    summary: dict[str, Any] = {"rows_by_set_source": base.group_by("set", "source").len().sort("set", "source").to_dicts()}

    # LCFM: strip the interpretation; check the scan field against the row's own scan column.
    lcfm = shards.filter(pl.col("source") == "lcfm").select("file_id", "row", "usi_core", "usi_has_interpretation", "usi_scan", "scan_n").collect()
    summary["lcfm_usi"] = {
        "rows": lcfm.height,
        "with_interpretation": int(lcfm["usi_has_interpretation"].sum()),
        "usi_scan_equals_scan_column": int((lcfm["usi_scan"] == lcfm["scan_n"]).sum()),
        "scan_column_null": int(lcfm["scan_n"].is_null().sum()),
    }
    keyed = [lcfm.select("file_id", "row", pl.col("usi_core").alias("usi"), pl.lit("lcfm_usi").alias("key_status"))]
    del lcfm

    # CompOmics.
    comp = by_path(read_any(args.compomics_usi, columns=["corpus_file", "row", "usi", "status"]))
    keyed.append(
        comp.filter(pl.col("usi").is_not_null()).select(
            "file_id", pl.col("row").cast(pl.UInt32), "usi", pl.concat_str(pl.lit("compomics_"), pl.col("status")).alias("key_status")
        )
    )
    del comp

    # MassIVE-KB: collection = the project hosting the raw file.
    runs = read_any(args.runs, columns=["dataset", "project", "run", "file_project"]).filter(pl.col("dataset") == "massivekb")
    runs = runs.with_columns(pl.col("run").str.replace(r"\.(mzML|raw|RAW|mgf|mzXML)$", "")).unique(["project", "run"])
    mkb = (
        shards.filter(pl.col("source") == "massivekb")
        .select("file_id", "row", "msv", "run", "scan_n")
        .collect()
        .join(runs.select(pl.col("project").alias("msv"), "run", "file_project"), on=["msv", "run"], how="left")
    )
    summary["massivekb"] = {
        "rows": mkb.height,
        "run_in_raw_file_list": int(mkb["file_project"].is_not_null().sum()),
        "collection_is_pxd": int(mkb["file_project"].str.starts_with("PXD").sum()),
    }
    keyed.append(
        mkb.filter(pl.col("scan_n").is_not_null()).select(
            "file_id",
            "row",
            pl.format("mzspec:{}:{}:scan:{}", pl.coalesce("file_project", "msv"), "run", "scan_n").alias("usi"),
            pl.when(pl.col("file_project").is_not_null())
            .then(pl.lit("massivekb_named"))
            .otherwise(pl.lit("massivekb_named_msv"))
            .alias("key_status"),
        )
    )
    del mkb

    # Phospho provenance (source_file, row).
    ph = read_any(args.phospho, columns=["source_file", "row", "project", "file", "scan", "candidates"]).filter(pl.col("candidates") == 1)
    ph = by_path(ph.select("source_file", pl.col("row").cast(pl.UInt32), "project", "file", "scan"), "source_file")
    summary["phospho_provenance_rows_matched_by_path"] = ph.height
    keyed.append(
        ph.select(
            "file_id",
            "row",
            pl.format("mzspec:{}:{}:scan:{}", "project", "file", "scan").alias("usi"),
            pl.lit("phospho_provenance").alias("key_status"),
        )
    )
    del ph

    k = pl.concat(keyed).unique(["file_id", "row"], keep="first").with_columns(pl.col("usi").hash(seed=0).alias("usi_h"))
    del keyed
    logger.info(f"keyed before AC-PT: {k.height:,}")

    # Unkeyed rows: a byte-identical keyed row (same SPLASH, charge, precursor m/z within tolerance).
    cols = ["file_id", "row", "splash_h", "precursor_charge", "precursor_mz"]
    have = base.filter(pl.col("has_splash")).select(cols)
    ref = (
        have.join(k.select("file_id", "row", "usi_h"), on=["file_id", "row"]).drop("file_id", "row").unique(["splash_h", "precursor_charge", "usi_h"])
    )
    open_rows = have.join(k.select("file_id", "row"), on=["file_id", "row"], how="anti")
    del have
    m = (
        open_rows.join(ref, on=["splash_h", "precursor_charge"], suffix="_ref")
        .filter((pl.col("precursor_mz") - pl.col("precursor_mz_ref")).abs() <= args.mz_tolerance)
        .group_by("file_id", "row")
        .agg(pl.col("usi_h").n_unique().alias("n"), pl.col("usi_h").first())
    )
    del open_rows, ref
    usi_by_hash = k.select("usi_h", "usi").unique("usi_h")
    via = m.filter(pl.col("n") == 1).join(usi_by_hash, on="usi_h").select("file_id", "row", "usi", pl.lit("via_splash").alias("key_status"), "usi_h")
    summary["via_splash"] = {"matched_one_usi": via.height, "matched_several_usis": int((m["n"] > 1).sum())}
    k = pl.concat([k, via]).unique(["file_id", "row"], keep="first")
    del m, via, usi_by_hash

    # Remaining AC-PT rows: the MaxQuant trace.
    left = (
        shards.filter((pl.col("source") == "acpt") & pl.col("by_family"))
        .select("file_id", "row", "family", pl.col("scan_n").alias("scan"), pl.col("precursor_charge").alias("charge"), "retention_time", "run")
        .collect()
        .join(k.select("file_id", "row"), on=["file_id", "row"], how="anti")
        .with_row_index("row_id")
    )
    mq = (
        read_any(args.maxquant, columns=["project", "raw_file", "scan", "rt", "charge", "identified"])
        .filter(pl.col("identified"))
        .with_columns(run=run_name("raw_file"), family=pl.col("raw_file").str.extract(FAMILY, 1), charge=pl.col("charge").cast(pl.Int64))
    )
    run_project = mq.select("run", "project").unique("run")
    mq = mq.select("run", "family", "scan", "charge", "rt").join(
        left.select("family", "scan", "charge").unique(), on=["family", "scan", "charge"], how="semi"
    )
    traced = trace(left, mq, args.rt_tolerance).filter(pl.col("run").is_not_null()).join(run_project, on="run", how="left")
    summary["acpt_trace"] = {"rows_tried": left.height, "traced": traced.height}
    tr = traced.select(
        "file_id",
        "row",
        pl.format("mzspec:{}:{}:scan:{}", pl.coalesce("project", pl.lit("PXD004732")), "run", "scan").alias("usi"),
        pl.lit("acpt_maxquant_trace").alias("key_status"),
    ).with_columns(pl.col("usi").hash(seed=0).alias("usi_h"))
    k = pl.concat([k, tr]).unique(["file_id", "row"], keep="first")
    del left, mq, traced, tr

    # Summary on narrow columns.
    final = (
        base.select("file_id", "row", "set", "source", "acquisition", "precursor_charge", "label_h")
        .join(k.select("file_id", "row", "usi_h", "key_status"), on=["file_id", "row"], how="left")
        .with_columns(pl.col("key_status").fill_null("no_key"))
    )
    summary["keyed"] = final.group_by("set", "source", "key_status").len().sort("set", "source", "key_status").to_dicts()
    summary["acquisition"] = (
        final.group_by(
            "set", "source", pl.col("acquisition").fill_null("null"), (pl.col("precursor_charge") > 0).fill_null(False).alias("has_charge")
        )
        .len()
        .sort("set", "source", "acquisition", "has_charge")
        .to_dicts()
    )
    dia = pl.col("acquisition").str.to_lowercase().str.contains("dia")
    summary["dia_rows_with_charge"] = (
        final.filter(dia & (pl.col("precursor_charge") > 0)).group_by("set", "source").len().sort("set", "source").to_dicts()
    )
    u = final.filter(pl.col("usi_h").is_not_null())
    per_usi = u.group_by("usi_h").agg(
        pl.len().alias("rows"), pl.col("label_h").n_unique().alias("labels"), pl.col("set").unique().sort().str.join("+").alias("sets")
    )
    summary["usis"] = {
        "distinct": per_usi.height,
        "with_more_than_one_row": int((per_usi["rows"] > 1).sum()),
        "with_more_than_one_label": int((per_usi["labels"] > 1).sum()),
        "in_more_than_one_set": per_usi.filter(pl.col("sets").str.contains(r"\+"))
        .group_by("sets")
        .len()
        .sort("len", descending=True)
        .head(40)
        .to_dicts(),
    }
    multi = u.join(per_usi.filter(pl.col("labels") > 1).select("usi_h"), on="usi_h", how="semi")
    summary["usis_with_more_than_one_label_by_source_acquisition"] = (
        multi.group_by("source", pl.col("acquisition").fill_null("null"))
        .agg(pl.col("usi_h").n_unique().alias("usis"), pl.len().alias("rows"))
        .sort("rows", descending=True)
        .to_dicts()
    )
    del u, per_usi, multi
    sp = base.filter(pl.col("has_splash")).group_by("splash_h").agg(pl.col("set").unique().sort().str.join("+").alias("sets"))
    summary["splash_in_more_than_one_set"] = (
        sp.filter(pl.col("sets").str.contains(r"\+")).group_by("sets").len().sort("len", descending=True).head(40).to_dicts()
    )
    del sp
    logger.info(json.dumps({k_: v for k_, v in summary.items() if k_ != "acquisition"}, indent=1, default=str)[:20000])

    # Write per set, in parts of about 5M rows, with the SPLASH string read back from the shards.
    keys_out = k.select("file_id", "row", "usi", "key_status")
    del k, base
    for name in files["set"].unique().sort().to_list():
        ids = files.filter(pl.col("set") == name).select("file_id", "corpus_file")
        g = (
            shards.join(ids.lazy(), on="file_id")
            .select("file_id", "corpus_file", "row", "source", "splash", "acquisition", "precursor_charge", "label_key")
            .collect()
            .join(keys_out, on=["file_id", "row"], how="left")
            .with_columns(pl.col("key_status").fill_null("no_key"))
            .sort("file_id", "row")
            .drop("file_id")
        )
        for i in range(0, g.height, 5_000_000):
            storage.write_parquet(g.slice(i, 5_000_000), storage.join(args.output, "keys", name, f"{i // 5_000_000:04d}.parquet"))
        logger.info(f"{name}: {g.height:,} rows written")
        del g
    storage.write_json(summary, storage.join(args.output, "summary.json"))
    logger.info(f"wrote {args.output}")


if __name__ == "__main__":
    main()

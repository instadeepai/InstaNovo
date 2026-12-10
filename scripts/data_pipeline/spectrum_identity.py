r"""One physical spectrum = same USI and the same peaks by cosine, then S3 and S11 on that key.

A USI names a raw file and scan. On Thermo runs that is one spectrum; on timsTOF runs the scan is a PASEF frame that
holds many precursors, so rows sharing a USI can be different spectra. SPLASH separates those, but it also separates
copies of one scan that another pipeline exported with a few peaks fewer (MassIVE-KB). Here, rows sharing a USI are
the same spectrum when their peaks agree: the cosine of square-root intensities, peaks matched within
``--fragment-ppm``, is at least ``--min-cosine``. Within each USI, rows are joined into spectra by those links
(connected components). Copies of one scan score a median 0.997; different precursors of one frame 0.05-0.14.

Only rows with a charge are used (the trainer drops the others), and only USIs where the key decides something:
those carrying more than one label among training rows (S3), or holding training and evaluation rows (S11).

Reads the keys of ``spectrum_keys.py`` (``--keys``: ``keys/<set>/*.parquet``) and the peaks from the corpus files
they name. Writes to ``--output``:
- ``spectra.parquet``: ``set, corpus_file, row, usi, spectrum, label_key, source`` for those rows (``spectrum`` is
  the USI plus the component number);
- ``S3_label_conflict.parquet``: training rows whose spectrum carries more than one label in training;
- ``S11_cross_split_scan.parquet``: training rows whose spectrum is also in an evaluation set;
- ``summary.json``: counts, and how the cosine key compares with SPLASH per source pair.
"""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any

import fsspec
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from scripts.data_pipeline import storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("spectrum_identity")
COLUMNS = ["corpus_file", "row", "source", "precursor_charge", "label_key", "usi", "splash"]


def parts(prefix: str, name: str) -> list[str]:
    """The key files of one set."""
    return storage.glob(storage.join(prefix, "keys", name, "*.parquet"))


def read_part(path: str, columns: list[str]) -> pl.DataFrame:
    """One key file: rows with a USI and a charge, with the USI's hash ``h``."""
    frame = storage.read_parquet(path, columns=columns)
    frame = frame.filter(pl.col("usi").is_not_null() & (pl.col("precursor_charge").fill_null(0) > 0))
    return frame.with_columns(pl.col("usi").hash(seed=0).alias("h"))


def list_sets(prefix: str) -> list[str]:
    """Names of the sets under ``keys/``."""
    return sorted({p.rstrip("/").rsplit("/", 2)[-2] for p in storage.glob(storage.join(prefix, "keys", "*", "*.parquet"))})


def put(frame: pl.DataFrame | str, dest: str) -> None:
    """Write a frame as Parquet, or a string as text."""
    if isinstance(frame, str):
        storage.write_text(frame, dest)
    else:
        storage.write_parquet(frame, dest)


def read_peaks(task: tuple[str, list[int]]) -> pl.DataFrame:
    """The peaks of the given rows of one corpus file, reading only their row groups."""
    path, rows = task
    with fsspec.open(path, "rb") as handle:
        pf = pq.ParquetFile(handle)
        starts = np.cumsum([0, *[pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)]])
        need = sorted({int(np.searchsorted(starts, r, side="right") - 1) for r in rows})
        table = pl.DataFrame(pl.from_arrow(pf.read_row_groups(need, columns=["mz_array", "intensity_array"])))
    index = np.concatenate([np.arange(starts[g], starts[g + 1]) for g in need])
    table = table.with_columns(pl.Series("row", index, dtype=pl.UInt32), pl.lit(path).alias("corpus_file"))
    return table.filter(pl.col("row").is_in(rows))


def cosine(a: np.ndarray, ia: np.ndarray, b: np.ndarray, ib: np.ndarray, ppm: float) -> float:
    """Cosine of square-root intensities, each peak of the sparser spectrum matched to its nearest peak within ``ppm``."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    if len(a) > len(b):
        a, ia, b, ib = b, ib, a, ia
    order = np.argsort(b)
    b, ib = b[order], ib[order]
    if len(b) == 1:
        near: np.ndarray = np.zeros(len(a), dtype=int)
    else:
        idx = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
        near = np.where(np.abs(b[idx - 1] - a) <= np.abs(b[idx] - a), idx - 1, idx)
    hit = np.abs(b[near] - a) <= a * ppm * 1e-6
    wa, wb = np.sqrt(np.clip(ia, 0, None)), np.sqrt(np.clip(ib, 0, None))
    norm = float(np.linalg.norm(wa) * np.linalg.norm(wb))
    return float((wa[hit] * wb[near[hit]]).sum()) / norm if norm > 0 else 0.0


def find(parent: list[int], x: int) -> int:
    """Root of ``x`` in a union-find forest, halving the path on the way."""
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def components(task: tuple[pl.DataFrame, float, float]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Spectrum numbers within each USI (connected components of cosine links), and every scored pair."""
    frame, min_cosine, ppm = task
    out_i: list[int] = []
    out_c: list[int] = []
    pair_rows: list[tuple[int, int, float]] = []
    for group in frame.partition_by("h", maintain_order=True):
        ids = group["i"].to_list()
        mz = [np.asarray(x if x is not None else [], dtype=np.float64) for x in group["mz_array"].to_list()]
        it = [np.asarray(x if x is not None else [], dtype=np.float64) for x in group["intensity_array"].to_list()]
        parent = list(range(len(ids)))
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                c = cosine(mz[a], it[a], mz[b], it[b], ppm)
                pair_rows.append((ids[a], ids[b], c))
                if c >= min_cosine:
                    parent[find(parent, a)] = find(parent, b)
        roots: dict[int, int] = {}
        for k, i in enumerate(ids):
            out_i.append(i)
            out_c.append(roots.setdefault(find(parent, k), len(roots)))
    comp = pl.DataFrame({"i": out_i, "component": out_c}, schema={"i": pl.UInt64, "component": pl.UInt32})
    pairs = pl.DataFrame(pair_rows, schema={"a": pl.UInt64, "b": pl.UInt64, "cosine": pl.Float32}, orient="row")
    return comp, pairs


def main(argv: list[str] | None = None) -> None:
    """Build the spectrum key, S3 and S11."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keys", required=True, help="the spectrum_keys step's output (holding keys/<set>/)")
    parser.add_argument("--set", dest="sets", action="append", default=None, help="the sets under keys/ to read, all when not given")
    parser.add_argument("--train-set", default="v13_train")
    parser.add_argument("--min-cosine", type=float, default=0.9)
    parser.add_argument("--fragment-ppm", type=float, default=20.0)
    parser.add_argument("--max-group", type=int, default=400, help="larger USI groups are left out (pairs grow as n^2)")
    parser.add_argument("--workers", type=int, default=30)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    sets = args.sets or list_sets(args.keys)
    logger.info(f"sets: {sets}")

    # Pass 1: which USIs matter. Per row only the USI hash, the label hash and whether the row is training.
    slim = []
    for name in sets:
        for p in parts(args.keys, name):
            part = read_part(p, ["usi", "precursor_charge", "label_key"])
            slim.append(part.select("h", pl.col("label_key").hash(seed=0).alias("lk"), pl.lit(name == args.train_set).alias("train")))
    slim_all = pl.concat(slim)
    del slim
    stats = slim_all.group_by("h").agg(
        pl.len().alias("n"),
        pl.col("lk").filter(pl.col("train")).n_unique().alias("train_labels"),
        pl.col("train").any().alias("has_train"),
        (~pl.col("train")).any().alias("has_eval"),
    )
    keep = stats.filter((pl.col("n") > 1) & ((pl.col("train_labels") > 1) | (pl.col("has_train") & pl.col("has_eval"))))
    summary: dict[str, Any] = {
        "rows_charged_with_usi": slim_all.height,
        "usis": stats.height,
        "usis_needed": keep.height,
        "usis_too_large": keep.filter(pl.col("n") > args.max_group).height,
    }
    del slim_all, stats
    keep = keep.filter(pl.col("n") <= args.max_group).select("h")
    logger.info(json.dumps(summary))

    # Pass 2: the rows of those USIs.
    rows = []
    for name in sets:
        for p in parts(args.keys, name):
            rows.append(read_part(p, COLUMNS).join(keep, on="h", how="semi").with_columns(pl.lit(name).alias("set")))
    found = pl.concat(rows, how="diagonal_relaxed").with_columns(pl.col("row").cast(pl.UInt32)).with_row_index("i")
    found = found.with_columns(pl.col("i").cast(pl.UInt64))
    summary["rows_needed"] = found.height
    logger.info(f"rows in those USIs: {found.height:,}")

    # Pass 3: their peaks.
    tasks = [(f, sorted(g["row"].to_list())) for (f,), g in found.group_by("corpus_file")]
    peaks = []
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            peaks = list(pool.map(read_peaks, tasks))
    else:
        peaks = [read_peaks(t) for t in tasks]
    logger.info(f"peaks read from {len(tasks)} files")
    peak_frame = pl.concat(peaks, how="diagonal_relaxed").unique(["corpus_file", "row"])
    with_peaks = found.select("i", "h", "corpus_file", "row").join(peak_frame, on=["corpus_file", "row"], how="left").sort("h")
    summary["rows_without_peaks"] = with_peaks.filter(pl.col("mz_array").is_null()).height
    del peaks, peak_frame

    # Pass 4: spectra within each USI.
    # Chunks of whole USIs: the frame is sorted by h, so each chunk is a slice cut at a change of h.
    with_peaks = with_peaks.select("i", "h", "mz_array", "intensity_array")
    hs = with_peaks["h"].unique().sort()
    n_chunks = min(args.workers * 4, max(hs.len(), 1))
    edges = [
        0,
        *with_peaks["h"].search_sorted(pl.Series([hs[hs.len() * k // n_chunks] for k in range(1, n_chunks)], dtype=hs.dtype), side="left").to_list(),
        with_peaks.height,
    ]
    chunks = [(with_peaks.slice(lo, hi - lo), args.min_cosine, args.fragment_ppm) for lo, hi in zip(edges[:-1], edges[1:], strict=True) if hi > lo]
    del with_peaks
    comps, pairs = [], []
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(components, chunks))
    else:
        results = [components(c) for c in chunks]
    for c, pr in results:
        comps.append(c)
        pairs.append(pr)
    logger.info(f"components: {len(chunks)} chunks")
    found = found.join(pl.concat(comps), on="i", how="left")
    found = found.with_columns(pl.concat_str([pl.col("usi"), pl.col("component").cast(pl.String)], separator="#").alias("spectrum"))
    out = args.output.rstrip("/")
    put(
        found.select("set", "corpus_file", "row", "usi", "spectrum", "label_key", "source", "splash").sort("set", "corpus_file", "row"),
        f"{out}/spectra.parquet",
    )

    # How the cosine key compares with SPLASH, per source pair.
    side = found.select("i", "source", "splash", "set")
    pair_frame = (
        pl.concat(pairs)
        .join(side.rename({c: f"{c}_a" for c in side.columns if c != "i"}), left_on="a", right_on="i")
        .join(side.rename({c: f"{c}_b" for c in side.columns if c != "i"}), left_on="b", right_on="i")
        .with_columns(
            pl.concat_str([pl.min_horizontal("source_a", "source_b"), pl.max_horizontal("source_a", "source_b")], separator="+").alias("sources"),
            (pl.col("splash_a") == pl.col("splash_b")).fill_null(False).alias("same_splash"),
            (pl.col("cosine") >= args.min_cosine).alias("same_peaks"),
        )
    )
    summary["pairs"] = (
        pair_frame.group_by("sources", "same_splash", "same_peaks")
        .agg(pl.len().alias("pairs"), pl.col("cosine").median().alias("cosine_median"))
        .sort("sources", "pairs", descending=[False, True])
        .to_dicts()
    )
    del pair_frame, pairs

    # S3: spectra carrying more than one label in training.
    train = found.filter(pl.col("set") == args.train_set)
    conflicted = train.group_by("spectrum").agg(pl.col("label_key").n_unique().alias("labels")).filter(pl.col("labels") > 1)
    s3_rows = (
        train.join(conflicted, on="spectrum")
        .select(
            "corpus_file",
            "row",
            "usi",
            "spectrum",
            "source",
            "label_key",
            "labels",
            pl.lit("S3").alias("signal"),
            pl.lit("candidate").alias("action"),
        )
        .sort("corpus_file", "row")
    )
    put(s3_rows, f"{out}/S3_label_conflict.parquet")
    summary["S3"] = {"spectra": conflicted.height, "rows": s3_rows.height, "by_source": s3_rows.group_by("source").len().sort("source").to_dicts()}

    # S11: training rows whose spectrum is also in an evaluation set.
    evals = found.filter(pl.col("set") != args.train_set).select("spectrum", pl.col("set").alias("eval_set"), pl.col("label_key").alias("eval_label"))
    shared = train.join(evals, on="spectrum")
    s11 = (
        shared.group_by("corpus_file", "row", "usi", "spectrum", "source")
        .agg(
            pl.col("eval_set").unique().sort().str.join(",").alias("eval_sets"),
            (pl.col("label_key") == pl.col("eval_label")).all().alias("same_label"),
        )
        .with_columns(pl.lit("S11").alias("signal"), pl.lit("candidate").alias("action"))
        .sort("corpus_file", "row")
    )
    put(s11, f"{out}/S11_cross_split_scan.parquet")
    summary["S11"] = {
        "rows": s11.height,
        "by_eval_sets": s11.group_by("eval_sets", "same_label").len().sort("len", descending=True).to_dicts(),
        "by_source": s11.group_by("source", "same_label").len().sort("len", descending=True).to_dicts(),
    }
    put(json.dumps(summary, indent=1, default=str), f"{out}/summary.json")
    logger.info(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()

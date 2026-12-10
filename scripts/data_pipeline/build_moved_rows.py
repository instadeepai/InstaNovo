r"""The training rows whose backbone the registry moved to validation or test, as an exclusion list and as rows.

The training files stay as they are: a backbone that moved out of training leaves it through one more list of
``corpus_file, row``, which training reads with the other exclusion lists. The same rows, with every column, go to the
evaluation sets of their new split.

A row's backbone is its registry key: the sequence without modifications, I written as L.

Writes to ``--output``:

- ``exclude_train_rows.parquet``: ``corpus_file, row, signals`` (``moved_to_validation`` or ``moved_to_test``),
  recording the training files it was built on, as training checks,
- ``moved_rows_<split>.parquet``: the moved rows with every column of the training files, plus ``corpus_file``,
  ``row``, ``moved_to`` and ``moved_token``, the token that moved their backbone (``(linked)`` for a linked partner),
- ``summary.json``: rows and backbones per destination, and rows per token.

Example:
    uv run python -m scripts.data_pipeline.build_moved_rows --train '/data/train/train_*.parquet' \
        --moved registry/moved_backbones.parquet --output moved/
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import polars as pl

from instanovo.utils.peptide_registry import registry_key
from instanovo.utils.training_files import describe_files, fingerprint
from scripts.data_pipeline import storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("build_moved_rows")

# The registry's split names, as the evaluation sets are named.
DESTINATIONS = {"valid": "validation", "validation": "validation", "test": "test"}


def moved_rows(path: str, moved: pl.DataFrame) -> pl.DataFrame:
    """The rows of one training file whose backbone moved, every column plus ``corpus_file``, ``row``, ``moved_to``, ``moved_token``.

    The sequences are read first. Only the row groups that hold a moved row are then read with every column.
    """
    sequences = storage.read_parquet(path, columns=["sequence"]).with_row_index("row").with_columns(pl.col("row").cast(pl.UInt32))
    hits = sequences.with_columns(registry_key(pl.col("sequence")).alias("backbone")).join(moved, on="backbone", how="inner")
    if not hits.height:
        return pl.DataFrame()
    frame = storage.take_rows(path, hits["row"].to_list())
    selected = frame.join(hits.select("row", "moved_to", "moved_token"), on="row", how="inner")
    return selected.with_columns(pl.lit(path).alias("corpus_file"))


def main(argv: list[str] | None = None) -> None:
    """Find the moved rows file by file and write the list, the rows and the summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="glob of the training Parquet files")
    parser.add_argument("--moved", required=True, help="moved_backbones.parquet from build_registry")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    files = storage.glob(args.train)
    if not files:
        raise FileNotFoundError(f"no training files match {args.train}")
    moved = storage.read_parquet(args.moved).select(
        "backbone", pl.col("split").replace_strict(DESTINATIONS).alias("moved_to"), pl.col("token").alias("moved_token")
    )
    # A backbone moves to one split. Keep one token per backbone so each row is listed once.
    if moved.group_by("backbone").agg(pl.col("moved_to").n_unique()).filter(pl.col("moved_to") > 1).height:
        raise ValueError("a backbone moved to more than one split")
    moved = moved.sort("moved_token").unique("backbone", keep="first")

    parts = []
    for index, path in enumerate(files):
        part = moved_rows(path, moved)
        if part.height:
            parts.append(part)
        if index % 50 == 0:
            logger.info(f"{index + 1}/{len(files)} files, {sum(p.height for p in parts):,} moved rows so far")
    rows = pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame(schema={"corpus_file": pl.String, "row": pl.UInt32})

    described = describe_files(files)
    signals = pl.concat_list(pl.lit("moved_to_") + pl.col("moved_to")).alias("signals")
    exclude = rows.select("corpus_file", "row", signals).sort("corpus_file", "row") if rows.height else rows
    storage.write_list(exclude, storage.join(args.output, "exclude_train_rows.parquet"), described)

    summary: dict[str, Any] = {"training_files": fingerprint(described), "moved_rows": rows.height, "destinations": {}}
    for split in ("validation", "test"):
        part = rows.filter(pl.col("moved_to") == split) if rows.height else rows
        storage.write_parquet(part, storage.join(args.output, f"moved_rows_{split}.parquet"))
        summary["destinations"][split] = {
            "rows": part.height,
            "backbones": part.select(registry_key(pl.col("sequence"))).n_unique() if part.height else 0,
            "rows_per_token": dict(part.group_by("moved_token").len().sort("moved_token").iter_rows()) if part.height else {},
        }
    storage.write_json(summary, storage.join(args.output, "summary.json"))
    logger.info({k: v for k, v in summary.items() if k != "destinations"} | {s: d["rows"] for s, d in summary["destinations"].items()})


if __name__ == "__main__":
    main()

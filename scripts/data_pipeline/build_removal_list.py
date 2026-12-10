r"""Build a removal list, the training rows to leave out, as the union of signals read from flag files.

The spec (``--spec``, YAML) lists the signals in order, for example:

    signals:
      - name: S4                                  # the name written into the list's ``signals`` column
        path: label_flags/S4_run_aware.parquet    # a Parquet file with ``corpus_file`` and ``row``
        where: "source != 'pride'"                # optional: SQL condition on the file's columns
      - name: P_similar_to_eval_ge095
        path: similarity/purge_train_rows.parquet
        where: "best_score >= 0.95"
        exclude_labels:                           # optional: leave out rows whose label is one of these peptides
          column: label
          lists: [standards/spike_in_peptides.txt]      # one peptide per line, '#' starts a comment
          patterns: ["^[ADEFGHLSTVY]{10}K$"]            # regular expressions on the same key

``exclude_labels`` compares the label's backbone (modifications removed, I read as L) with the backbones of the
listed peptides and with the patterns.

Writes to ``--output``:

- ``exclude_train_rows.parquet``: ``corpus_file``, ``row`` and ``signals`` (every signal that lists the row, sorted),
  sorted by file and row,
- ``summary.json``: per signal, the rows it lists, the rows it adds to the signals before it, and the rows only it
  lists, the total, and the share of the training rows when they are known.

With ``--train`` (a glob of the training files), the list records the training files it was built on in its Parquet
metadata, as training checks before it leaves rows out, and every file the list names must be one of them.

Example:
    uv run python -m scripts.data_pipeline.build_removal_list --spec spec.yaml --output removal_list/
"""

from __future__ import annotations

import argparse
import logging
import re
from typing import Any

import polars as pl
import yaml

from instanovo.utils.training_files import describe_files, fingerprint
from scripts.data_pipeline import storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("build_removal_list")

KEY = ["corpus_file", "row"]


def backbone(column: pl.Expr) -> pl.Expr:
    """A peptide's backbone: modifications in brackets or parentheses removed, letters only, I read as L."""
    return column.str.replace_all(r"\[[^\]]*\]|\([^)]*\)", "").str.replace_all(r"[^A-Z]", "").str.replace_all("I", "L")


def read_peptide_list(location: str) -> list[str]:
    """The backbones of a peptide list: one peptide per line, text after ``#`` ignored."""
    peptides = {line.split("#", 1)[0].strip() for line in storage.read_text(location).splitlines()}
    return sorted(pl.Series([p for p in peptides if p]).to_frame("p").select(backbone(pl.col("p")))["p"].unique())


def signal_rows(signal: dict[str, Any]) -> pl.DataFrame:
    """The ``corpus_file, row`` pairs one signal lists."""
    frame = storage.read_parquet(signal["path"])
    missing = [c for c in KEY if c not in frame.columns]
    if missing:
        raise ValueError(f"{signal['name']}: {signal['path']} has no column {missing}")
    if signal.get("where"):
        frame = frame.sql(f"SELECT * FROM self WHERE {signal['where']}")
    rules = signal.get("exclude_labels")
    if rules:
        column = rules.get("column", "label")
        listed = [p for location in rules.get("lists", []) for p in read_peptide_list(location)]
        key = backbone(pl.col(column).cast(pl.String))
        standard = key.is_in(listed)
        for pattern in rules.get("patterns", []):
            re.compile(pattern)
            standard = standard | key.str.contains(pattern)
        frame = frame.filter(~standard.fill_null(False))
    return frame.select(pl.col("corpus_file").cast(pl.String), pl.col("row").cast(pl.UInt32)).unique()


def build(signals: list[dict[str, Any]]) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    """The removal list and, per signal in order, its row counts."""
    names = [s["name"] for s in signals]
    if len(set(names)) != len(names):
        raise ValueError(f"signal names must be unique: {names}")
    seen = pl.DataFrame(schema={"corpus_file": pl.String, "row": pl.UInt32})
    tagged, counts = [], []
    for signal in signals:
        rows = signal_rows(signal)
        added = rows.join(seen, on=KEY, how="anti").height
        seen = pl.concat([seen, rows]).unique()
        counts.append({"signal": signal["name"], "rows": rows.height, "new_rows": added, "total_after": seen.height})
        tagged.append(rows.with_columns(pl.lit(signal["name"]).alias("signal")))
        logger.info(f"{signal['name']}: {rows.height:,} rows, {added:,} new, {seen.height:,} in total")
    exclude = (
        pl.concat(tagged).group_by(KEY).agg(pl.col("signal").unique().sort().alias("signals")).sort(KEY)
        if tagged
        else pl.DataFrame(schema={"corpus_file": pl.String, "row": pl.UInt32, "signals": pl.List(pl.String)})
    )
    only = exclude.filter(pl.col("signals").list.len() == 1).group_by(pl.col("signals").list.first().alias("signal")).len()
    only_counts = dict(only.iter_rows())
    for count in counts:
        count["only_this_signal"] = int(only_counts.get(count["signal"], 0))
    return exclude, counts


def main(argv: list[str] | None = None) -> None:
    """Read the spec, build the list and write it with its summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", required=True, help="YAML spec listing the signals")
    parser.add_argument("--output", required=True, help="directory or URL prefix for the list and its summary")
    parser.add_argument("--train", default=None, help="glob of the training files the list applies to, recorded in the list")
    parser.add_argument("--training-rows", type=int, default=0, help="rows in the training corpus, for the excluded share")
    args = parser.parse_args(argv)

    spec = yaml.safe_load(storage.read_text(args.spec))
    exclude, counts = build(spec["signals"])
    summary: dict[str, Any] = {"signals": counts, "excluded_rows": exclude.height, "files": exclude["corpus_file"].n_unique()}
    training_rows = args.training_rows
    location = storage.join(args.output, "exclude_train_rows.parquet")
    if args.train:
        files = storage.glob(args.train)
        if not files:
            raise FileNotFoundError(f"no training files match {args.train}")
        described = describe_files(files)
        unknown = sorted({storage.file_name(f) for f in exclude["corpus_file"].unique()} - described.keys())
        if unknown:
            raise ValueError(f"{len(unknown)} files of the list are not among the training files, e.g. {unknown[0]}")
        summary["training_files"] = fingerprint(described)
        training_rows = training_rows or sum(rows for rows, _ in described.values())
        storage.write_list(exclude, location, described)
    else:
        storage.write_parquet(exclude, location)
    if training_rows:
        summary["training_rows"] = training_rows
        summary["excluded_share"] = round(exclude.height / training_rows, 5)
        summary["remaining"] = training_rows - exclude.height
    storage.write_json(summary, storage.join(args.output, "summary.json"))
    logger.info(f"{exclude.height:,} rows on the removal list")


if __name__ == "__main__":
    main()

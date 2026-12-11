r"""The release registry: every peptide's split, and the releases that trained on it.

Starts from the build's registry (``--registry``, after the calibration label and the stratification) and the training
rows the build keeps: the training files (``--train``) without the rows of ``--exclude``, the list that names every
row the build leaves out. A peptide is its registry key: the sequence without modifications, I read as L.

- ``split`` is the build's registry's split. A ``train`` peptide with no kept training row stays ``train``: an earlier
  release may have trained on it, so it never goes to validation or test.
- ``training_releases`` lists the releases whose training data holds the peptide, oldest first. It is the build's
  registry's list, or empty when the registry has no such column, with ``--release`` added for every kept training
  peptide.
- A kept training peptide that the registry doesn't hold, or holds as ``validation`` or ``test``, stops the step: the
  splits would leak, or the exclusion lists missed a moved backbone.

Writes to ``--output``: ``peptide_registry.parquet`` (``peptide, split, training_releases``) and ``summary.json``
(peptides per split before and after, kept training rows and peptides, and the ``train`` peptides ``--release``
doesn't train on).
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import polars as pl

from instanovo.utils.peptide_registry import registry_key
from scripts.data_pipeline import storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("finalize_registry")

SPLITS = ("train", "validation", "test")
HELD_OUT = ("validation", "test")
RELEASES = pl.List(pl.String)


def kept_peptides(files: list[str], exclude: pl.DataFrame) -> tuple[pl.Series, int]:
    """The registry keys of the training rows the exclusion list keeps, and how many rows that is."""
    keys, rows = [], 0
    by_name = exclude.partition_by("name", as_dict=True)
    for path in files:
        name = storage.file_name(path)
        frame = storage.read_parquet(path, columns=["sequence"]).with_row_index("row").with_columns(pl.col("row").cast(pl.UInt32))
        left_out = by_name.get((name,))
        if left_out is not None:
            frame = frame.join(left_out.select("row"), on="row", how="anti")
        rows += frame.height
        keys.append(frame.select(registry_key(pl.col("sequence").cast(pl.String)).alias("peptide")).unique())
    return pl.concat(keys).unique()["peptide"], rows


def finalize(registry: pl.DataFrame, kept: pl.Series, release: str) -> tuple[pl.DataFrame, dict[str, Any]]:
    """The registry with ``release`` added to the training releases of the kept peptides, and counts."""
    unknown = set(registry["split"].unique().to_list()) - set(SPLITS)
    if unknown:
        raise ValueError(f"the registry has splits other than {SPLITS}: {sorted(unknown)}")
    trained = pl.DataFrame({"peptide": kept})
    labelled = trained.join(registry, on="peptide", how="left")
    unregistered = labelled.filter(pl.col("split").is_null())
    leaking = labelled.filter(pl.col("split").is_in(HELD_OUT))
    if unregistered.height or leaking.height:
        examples = pl.concat([unregistered, leaking]).head(5).select("peptide", "split").to_dicts()
        raise ValueError(f"{unregistered.height:,} kept training peptides are unregistered, {leaking.height:,} are held out: {examples}")
    if "training_releases" not in registry.columns:
        registry = registry.with_columns(pl.lit([], dtype=RELEASES).alias("training_releases"))
    if registry.filter(pl.col("training_releases").list.contains(release)).height:
        raise ValueError(f"the registry already lists {release} in training_releases")
    is_kept = pl.col("peptide").is_in(kept.implode())
    final = registry.with_columns(
        pl.when(is_kept).then(pl.col("training_releases").list.concat(pl.lit([release], dtype=RELEASES))).otherwise(pl.col("training_releases"))
    ).sort("split", "peptide")
    summary = {
        "release": release,
        "before": dict(registry.group_by("split").len().sort("split").iter_rows()),
        "after": dict(final.group_by("split").len().sort("split").iter_rows()),
        "kept_training_peptides": kept.len(),
        "train_not_trained_on": registry.filter((pl.col("split") == "train") & ~is_kept).height,
    }
    return final, summary


def main(argv: list[str] | None = None) -> None:
    """Read the registry and the kept training rows, and write the release registry."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", required=True, help="the build's registry")
    parser.add_argument("--release", required=True, help="the release these training files are, for example 1.4.0")
    parser.add_argument("--train", required=True, help="glob of the training files")
    parser.add_argument("--exclude", required=True, help="the list of every training row the build leaves out")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    files = storage.glob(args.train)
    if not files:
        raise FileNotFoundError(f"no training files match {args.train}")
    exclude = storage.read_parquet(args.exclude, columns=["corpus_file", "row"]).select(
        pl.col("corpus_file").str.split("/").list.last().alias("name"), pl.col("row").cast(pl.UInt32)
    )
    kept, rows = kept_peptides(files, exclude)
    registry = storage.read_parquet(args.registry)
    columns = [column for column in ("peptide", "split", "training_releases") if column in registry.columns]
    final, summary = finalize(registry.select(columns), kept, args.release)
    summary |= {"kept_training_rows": rows, "registry": args.registry, "exclude": args.exclude}
    storage.write_parquet(final, storage.join(args.output, "peptide_registry.parquet"))
    storage.write_json(summary, storage.join(args.output, "summary.json"))
    logger.info(summary)


if __name__ == "__main__":
    main()

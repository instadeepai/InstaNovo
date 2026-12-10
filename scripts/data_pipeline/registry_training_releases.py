r"""The peptide registry for the repository root: each peptide's split, and the InstaNovo releases that trained on it.

Starts from a release registry (``--registry``, columns ``peptide`` and ``split``) whose ``train`` peptides are
exactly the ones ``--release`` trained on, as ``finalize_registry.py`` wrote it for v1.3.0. Each ``--training-release VERSION=ROWS=GLOB``
names the training files of an earlier release, with the number of rows they must hold. GLOB may be several
patterns separated by commas.

The output has three columns:
- ``peptide``: the registry key, the sequence without modifications and with I read as L.
- ``split``: ``train``, ``validation`` or ``test``. A ``reserved`` peptide, v1.3.0's label for a ``train`` peptide it
  didn't train on, becomes ``train``: no release holds it out, and ``training_releases`` now says whether
  ``--release`` trained on it.
- ``training_releases``: the releases whose training files hold the peptide, oldest first. It is empty when no release
  trained on the peptide.

A peptide that only an earlier release's training files hold is added as ``train``, so a later release never holds
it out. A peptide an earlier release trained on keeps its split, even when that split is ``validation`` or ``test``.

Each ``--benchmark NAME=GLOB`` names a test set. Its peptides that the registry and the earlier releases lack are
added as ``test``, so no later release trains on them.

Writes ``peptide_registry.parquet`` and ``summary.json`` to ``--output``.

    uv run python -m scripts.data_pipeline.registry_training_releases \
        --registry final_registry/peptide_registry.parquet \
        --release 1.3.0 --training-release '1.2.0=59343421=/data/shuffled/extended_massivekb_combined/*.parquet' \
        --output /tmp/registry
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import polars as pl

from instanovo.utils.peptide_registry import fetch_registry, registry_key
from scripts.data_pipeline import storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("registry_training_releases")

SPLITS = ("train", "validation", "test")
RESERVED = "reserved"


def version_key(version: str) -> tuple[int, ...]:
    """Sort key for a release number such as ``1.3.0``."""
    return tuple(int(part) for part in version.split("."))


def parse_training_release(value: str) -> tuple[str, int, str]:
    """Split ``VERSION=ROWS=GLOB`` into its parts."""
    version, rows, pattern = value.split("=", 2)
    version_key(version)
    return version, int(rows), pattern


def sequences(pattern: str, kind: str) -> tuple[list[str], pl.LazyFrame]:
    """The files ``pattern`` matches, and their ``sequence`` column.

    Each file is scanned on its own, because the files of one release don't all have the same columns.
    """
    files = sorted({path for part in pattern.split(",") for path in storage.glob(part)})
    if not files:
        raise FileNotFoundError(f"no {kind} files match {pattern}")
    return files, pl.concat([pl.scan_parquet(path).select(pl.col("sequence").cast(pl.String)) for path in files])


def training_peptides(pattern: str, expected_rows: int) -> pl.Series:
    """The registry keys of the peptides in the training files ``pattern`` matches, which must hold ``expected_rows``."""
    files, scan = sequences(pattern, "training")
    rows = scan.select(pl.len()).collect().item()
    if rows != expected_rows:
        raise ValueError(f"{pattern}: {len(files)} files hold {rows:,} rows, expected {expected_rows:,}")
    peptides = scan.select(registry_key(pl.col("sequence")).alias("peptide")).unique().collect()["peptide"]
    logger.info(f"{pattern}: {len(files)} files, {rows:,} rows, {peptides.len():,} peptides")
    return peptides


def benchmark_peptides(pattern: str) -> pl.Series:
    """The registry keys of the peptides in the test files ``pattern`` matches."""
    _, scan = sequences(pattern, "test")
    return scan.select(registry_key(pl.col("sequence")).alias("peptide")).unique().collect()["peptide"]


def build(
    registry: pl.DataFrame, release: str, earlier: dict[str, pl.Series], benchmarks: dict[str, pl.Series] | None = None
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """The root registry, and counts that describe it.

    ``benchmarks`` maps a test set's name to its peptides. Those that neither the registry nor ``earlier`` hold are
    added as ``test``.
    """
    unknown = set(registry["split"].unique().to_list()) - {*SPLITS, RESERVED}
    if unknown:
        raise ValueError(f"the registry has splits other than {(*SPLITS, RESERVED)}: {sorted(unknown)}")
    if registry["peptide"].n_unique() != registry.height:
        raise ValueError("the registry holds a peptide twice")

    trained = {release: registry.filter(pl.col("split") == "train")["peptide"], **earlier}
    versions = sorted(trained, key=version_key)
    if versions[-1] != release:
        raise ValueError(f"--release {release} must be the newest release, not {versions[-1]}")

    added = pl.concat(list(earlier.values())).unique() if earlier else pl.Series("peptide", [], pl.String)
    added = added.filter(~added.is_in(registry["peptide"].implode()))
    combined = pl.concat(
        [
            registry.with_columns(pl.col("split").replace(RESERVED, "train")),
            pl.DataFrame({"peptide": added, "split": "train"}),
        ]
    )
    added_as_test: dict[str, int] = {}
    for name, peptides in (benchmarks or {}).items():
        unique = peptides.unique()
        missing = unique.filter(~unique.is_in(combined["peptide"].implode()))
        added_as_test[name] = missing.len()
        combined = pl.concat([combined, pl.DataFrame({"peptide": missing, "split": "test"})])
    memberships = pl.concat([pl.DataFrame({"peptide": trained[version], "version": version}) for version in versions])
    order = {version: index for index, version in enumerate(versions)}
    lists = (
        memberships.with_columns(pl.col("version").replace_strict(order, return_dtype=pl.UInt8).alias("order"))
        .sort("order")
        .group_by("peptide", maintain_order=True)
        .agg(pl.col("version").alias("training_releases"))
    )
    final = (
        combined.join(lists, on="peptide", how="left")
        .with_columns(pl.col("training_releases").fill_null(pl.lit([], dtype=pl.List(pl.String))))
        .sort("split", "peptide")
    )

    if final["peptide"].n_unique() != final.height:
        raise ValueError("the root registry holds a peptide twice")
    for name, peptides in (benchmarks or {}).items():
        if not peptides.is_in(final["peptide"].implode()).all():
            raise ValueError(f"the root registry lacks peptides of the test set {name}")
    held_out = final.filter(pl.col("split") != "train")
    if held_out.filter(pl.col("training_releases").list.contains(release)).height:
        raise ValueError(f"a validation or test peptide is one {release} trained on")
    if final.filter(pl.col("training_releases").list.contains(release)).height != trained[release].len():
        raise ValueError(f"training_releases names {release} for a peptide its registry doesn't put in train")

    summary: dict[str, Any] = {
        "release": release,
        "registry_before": dict(registry.group_by("split").len().sort("split").iter_rows()),
        "peptides": final.height,
        "split": dict(final.group_by("split").len().sort("split").iter_rows()),
        "added_from_earlier_releases": added.len(),
        "added_as_test_per_benchmark": added_as_test,
        "train_no_release_trained_on": final.filter((pl.col("split") == "train") & (pl.col("training_releases").list.len() == 0)).height,
        "per_release": {},
    }
    for version in versions:
        rows = final.filter(pl.col("training_releases").list.contains(version))
        summary["per_release"][version] = {
            "peptides": rows.height,
            "split": dict(rows.group_by("split").len().sort("split").iter_rows()),
        }
    combinations = final.group_by("training_releases").len().sort("len", descending=True)
    summary["training_releases_combinations"] = {",".join(combination) or "none": count for combination, count in combinations.iter_rows()}
    return final, summary


def main(argv: list[str] | None = None) -> None:
    """Read the release registry and earlier releases' training files, and write the root registry."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", required=True, help="the release registry: hf://, s3:// or a local path")
    parser.add_argument("--release", required=True, help="the release whose training peptides are the registry's train")
    parser.add_argument("--training-release", action="append", default=[], type=parse_training_release, metavar="VERSION=ROWS=GLOB")
    parser.add_argument("--benchmark", action="append", default=[], metavar="NAME=GLOB", help="a test set whose missing peptides become test")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    source = fetch_registry(args.registry)
    registry = pl.read_parquet(source.path, columns=["peptide", "split"])
    read: dict[tuple[str, int], pl.Series] = {}
    earlier = {}
    for version, rows, pattern in args.training_release:
        if (pattern, rows) not in read:
            read[pattern, rows] = training_peptides(pattern, rows)
        earlier[version] = read[pattern, rows]
    benchmarks = {name: benchmark_peptides(pattern) for name, _, pattern in (value.partition("=") for value in args.benchmark)}
    final, summary = build(registry, args.release, earlier, benchmarks)
    summary |= {"registry": args.registry, "registry_sha256": source.sha256, "training_release_files": {v: p for v, _, p in args.training_release}}

    storage.write_parquet(final, storage.join(args.output, "peptide_registry.parquet"))
    storage.write_json(summary, storage.join(args.output, "summary.json"))
    logger.info(summary)


if __name__ == "__main__":
    main()

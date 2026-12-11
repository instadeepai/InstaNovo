r"""Build the retrain's peptide registry from a pinned one: calibration standards to test, then stratify by modification.

Two changes, in this order:

1. **Calibration standards.** Every peptide of ``--calibration-peptides`` (``scripts/splitting/calibration_peptides.txt``)
   is labelled ``test``, whatever it was, and added when the registry doesn't have it. Their spectra are evaluated as
   a test group of their own, and the removal list's ``calibration`` signal takes their training rows out.
2. **Stratification by modification.** For every modification token with at least ``--min-backbones`` registered
   backbones, validation and test each have a target of ``ceil(share × backbones)`` of them, at most
   ``--max-target``. Where a split holds fewer, training backbones carrying the token move there, in the order of a
   seeded hash. Backbones a label links (a deamidated N or Q and its D or E form, the pyro-glu forms) share a split, so
   a moved backbone takes its partners along. The cap keeps the common tokens' spectra in training: an evaluation
   split needs a hundred backbones of a token to measure it, not 5% of a hundred thousand.

``--files`` are the labelled files whose sequences define each token's backbones and the links: the training files and
every validation and test split file, so a token's backbones already in validation and test count.

A token is a modification as the model reads it: each spelling in the labels (``S(+79.966331)``, ``[UNIMOD:1]-``) is
read with the dataset's remapping (``--remapping``), and only tokens of the residue set (``--residues``) are
stratified. Other spellings, and modifications the model doesn't predict, move no backbone: moving one would take
every form of it out of training for nothing the model could be evaluated on.

A backbone that one token moves to validation and a linked partner then takes to test is listed once, under the split
it ends up in.

Nothing is uploaded. Writes to ``--output``:

- ``peptide_registry.parquet``: ``peptide, split`` (``train``, ``validation``, ``test``), as published,
- ``moved_backbones.parquet``: ``backbone, token, split``, the backbones that left training and the token that moved
  them, ``(linked)`` for a backbone moved with a linked partner,
- ``calibration_changes.parquet``: ``peptide, before, after``, the calibration peptides whose label changed,
- ``stratify_report.csv``: per token, its backbones in each split before and after,
- ``summary.json``: peptides per split before and after each change, and the moves per destination.

Example:
    uv run python -m scripts.data_pipeline.build_registry \
        --registry 'hf://datasets/InstaDeepAI/InstaNovo-data@<commit>/peptide_registry.parquet' \
        --calibration-peptides scripts/splitting/calibration_peptides.txt \
        --files '/data/train/train_*.parquet' '/data/splits/*/dataset-*-valid-*.parquet' --output registry/
"""

from __future__ import annotations

import argparse
import io
import logging
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from scripts.data_pipeline import storage
from scripts.splitting.calibration_list import read_list, relabel
from scripts.splitting.split_labelled_data import STRATIFY_SHARES, collect_links, modification_backbones, stratify_by_modification

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("build_registry")

# The registry file names validation "validation", the splitting code "valid".
PUBLISHED = {"valid": "validation"}


def splits_of(registry: pl.DataFrame) -> dict[str, set[str]]:
    """``{train, valid, test: peptides}`` of a registry as published."""
    named = registry.with_columns(pl.col("split").replace({v: k for k, v in PUBLISHED.items()}))
    splits: dict[str, set[str]] = {"train": set(), "valid": set(), "test": set()}
    for (split,), group in named.group_by("split"):
        if split not in splits:
            raise ValueError(f"unknown registry split {split!r}")
        splits[str(split)] = set(group["peptide"].to_list())
    return splits


def as_registry(splits: dict[str, set[str]]) -> pl.DataFrame:
    """The registry as published: ``peptide, split``, sorted by split and peptide."""
    frames = [pl.DataFrame({"peptide": sorted(peptides), "split": PUBLISHED.get(split, split)}) for split, peptides in splits.items()]
    return pl.concat(frames).sort("split", "peptide")


def counts(splits: dict[str, set[str]]) -> dict[str, int]:
    """Peptides per split."""
    return {PUBLISHED.get(split, split): len(peptides) for split, peptides in splits.items()}


def model_tokens(token_backbones: pl.DataFrame, residues: set[str] | None, remapping: dict[str, str]) -> pl.DataFrame:
    """Each label spelling as the model reads it, keeping only tokens of the residue set (all when it isn't given)."""
    read = pl.col("token").str.strip_suffix("-").replace(remapping)
    mapped = token_backbones.with_columns(read.alias("token"))
    if residues is not None:
        mapped = mapped.filter(pl.col("token").is_in(sorted(residues)))
    return mapped.unique().sort("token", "backbone")


def final_moves(moved: pl.DataFrame, splits: dict[str, set[str]]) -> pl.DataFrame:
    """Each moved backbone once, under the split it ends up in, with the first token that moved it."""
    final = {peptide: split for split, peptides in splits.items() for peptide in peptides}
    return (
        moved.with_columns(pl.col("backbone").replace_strict(final, default=None).alias("split"))
        .unique("backbone", keep="first", maintain_order=True)
        .sort("split", "backbone")
    )


def build(
    registry: pl.DataFrame,
    calibration: list[str],
    files: list[str],
    shares: dict[str, float],
    min_backbones: int,
    seed: int,
    residues: set[str] | None = None,
    remapping: dict[str, str] | None = None,
    max_target: int | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """The new registry, the moved backbones, the calibration changes, the stratification report and a summary."""
    relabelled, changes = relabel(registry.select("peptide", "split"), calibration)
    splits = splits_of(relabelled)
    summary: dict[str, Any] = {"before": counts(splits_of(registry)), "after_calibration": counts(splits)}
    summary["calibration_changes"] = changes.group_by(pl.col("before").fill_null("not registered")).len().sort("before").to_dicts()

    spellings = modification_backbones(files)
    token_backbones = model_tokens(spellings, residues, remapping or {})
    summary["spellings"] = spellings["token"].n_unique()
    summary["tokens"] = token_backbones["token"].n_unique()
    links = collect_links(files)
    logger.info(f"{token_backbones['token'].n_unique():,} tokens on {token_backbones['backbone'].n_unique():,} backbones, {len(links):,} links")
    splits, moved, report = stratify_by_modification(
        token_backbones, splits, shares, min_backbones=min_backbones, seed=seed, links=links, max_target=max_target
    )
    summary["moved_twice"] = moved.height - moved["backbone"].n_unique()
    moved = final_moves(moved, splits)
    summary["after_stratify"] = counts(splits)
    summary["moved_backbones"] = moved.group_by("split").len().sort("split").to_dicts()
    summary["tokens_with_moves"] = moved.filter(pl.col("token") != "(linked)")["token"].n_unique()
    summary["links"] = len(links)
    summary["files"] = len(files)
    return as_registry(splits), moved, changes, report, summary


def main(argv: list[str] | None = None) -> None:
    """Read the inputs, build the registry and write it with its reports."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", required=True, help="the registry to start from (local, s3:// or hf://)")
    parser.add_argument("--calibration-peptides", required=True, help="the calibration standards, one per line")
    parser.add_argument("--files", required=True, nargs="+", action="extend", help="globs of the labelled Parquet files")
    parser.add_argument("--valid-share", type=float, default=STRATIFY_SHARES["valid"])
    parser.add_argument("--test-share", type=float, default=STRATIFY_SHARES["test"])
    parser.add_argument("--min-backbones", type=int, default=20)
    parser.add_argument("--max-target", type=int, default=None, help="at most this many backbones of a token per evaluation split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--residues", default=None, help="the residue set: only its tokens are stratified")
    parser.add_argument("--remapping", default=None, help="the dataset's remapping, a file or a config with residue_remapping")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    files = sorted({f for pattern in args.files for f in storage.glob(pattern)})
    if not files:
        raise FileNotFoundError(f"no files match {args.files}")
    registry = storage.read_parquet(args.registry, columns=["peptide", "split"])
    calibration = read_list(Path(args.calibration_peptides))["peptide"].to_list()
    shares = {"valid": args.valid_share, "test": args.test_share}
    residues = set(yaml.safe_load(storage.read_text(args.residues))["residues"]) if args.residues else None
    remapping: dict[str, str] = {}
    if args.remapping:
        loaded = yaml.safe_load(storage.read_text(args.remapping)) or {}
        remapping = loaded.get("residue_remapping", loaded) if isinstance(loaded, dict) else {}
    new, moved, changes, report, summary = build(
        registry, calibration, files, shares, args.min_backbones, args.seed, residues, remapping, args.max_target
    )
    summary |= {
        "registry": args.registry,
        "shares": shares,
        "min_backbones": args.min_backbones,
        "max_target": args.max_target,
        "seed": args.seed,
    }

    out = args.output
    storage.write_parquet(new, storage.join(out, "peptide_registry.parquet"))
    storage.write_parquet(moved, storage.join(out, "moved_backbones.parquet"))
    storage.write_parquet(changes, storage.join(out, "calibration_changes.parquet"))
    buffer = io.StringIO()
    report.write_csv(buffer)
    storage.write_text(buffer.getvalue(), storage.join(out, "stratify_report.csv"))
    storage.write_json(summary, storage.join(out, "summary.json"))
    logger.info(summary)


if __name__ == "__main__":
    main()

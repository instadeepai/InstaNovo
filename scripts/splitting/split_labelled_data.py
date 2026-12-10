r"""Split labelled MS/MS spectra into train/test/valid sets.

Partitions labelled mass spectrometry data while ensuring no peptide leakage.
Peptides are normalised with ``registry_key``, the same key that training checks against.
It strips modifications and maps I to L. Each peptide is then looked up in the peptide
registry, which is loaded from Hugging Face or a local directory. Peptides already in the
registry keep their split. New peptides are assigned one.

Backbones that a label shows to be one molecule share a split: a deamidated N or Q links
its backbone to the one with D or E there, and an N-terminal pyro-glu links the backbones
starting with Q and with E (``linked_keys``). Where linked backbones sit in different
splits, the evaluation side wins: test, else validation (``apply_links``).

Commands: ``split`` and ``batch`` assign and write splits, ``stratify`` moves training backbones to validation and
test so each holds a fixed share of every modification's backbones (see ``stratify_by_modification``).

Modes:
    both (default) — update registry + split files
    update-splits  — update and save registry only
    split-only     — split files using existing registry

If *unmodified_peptide* is missing from an input file, it is filled from *sequence*
by removing bracketed segments (e.g. ``[UNIMOD:123]``) and all hyphen (``-``)
characters.

Usage:
    python scripts/splitting/split_labelled_data.py split --input-dir lcfm --output-dir splits
    python scripts/splitting/split_labelled_data.py split -i lcfm -o splits --mode split-only
    python scripts/splitting/split_labelled_data.py split -i data -o splits \\
        --column-remap '{"legacy_peptide":"unmodified_peptide"}'
    python scripts/splitting/split_labelled_data.py batch dir1 dir2 --output-dir splits/

After ``--upload-registry-to-hf`` the script prints the new registry commit, point
``dataset.peptide_registry`` in the dataset config at it.
"""

from __future__ import annotations

import glob
import hashlib
import json
import logging
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from pathlib import Path

import polars as pl
import typer
from huggingface_hub import HfApi, hf_hub_download

from instanovo.utils.peptide_registry import registry_key

app = typer.Typer()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ── Quality filter config ────────────────────────────────────────────────────


@dataclass(frozen=True)
class QualityFilterConfig:
    """Quality filter configuration.

    Args:
        max_retention_time: Maximum retention time in seconds.
        max_lower_offset: Maximum lower offset in seconds.
        min_precursor_charge: Minimum precursor charge.
        max_precursor_charge: Maximum precursor charge.
        max_precursor_mz: Maximum precursor m/z.
    """

    max_retention_time: float = 10800.0
    max_lower_offset: float = 300.0
    min_precursor_charge: int = 0
    max_precursor_charge: int = 7
    max_precursor_mz: float = 2000.0


QUALITY_FILTERS = QualityFilterConfig()

# ── Constants ────────────────────────────────────────────────────────────────

SEED = 42
HF_REPO_ID = "InstaDeepAI/InstaNovo-data"
REGISTRY_FILENAME = "peptide_registry.parquet"
REGISTRY_ENV_TOKEN = "INSTANOVO_HF_TOKEN"
_SPLITS = ("train", "test", "valid")
DESIRED_SPLIT_PROPORTIONS: dict[str, float] = {
    "train": 0.8,
    "test": 0.1,
    "valid": 0.1,
}

Schema = dict[str, pl.DataType | type[pl.DataType]]

REFERENCE_SCHEMA: Schema = {
    "usi": pl.String,
    "index": pl.Int64,
    "scan": pl.String,
    "header": pl.String,
    "retention_time": pl.Float64,
    "frag_type": pl.String,
    "acquisition": pl.String,
    "collision_energy": pl.Float64,
    "isolation_target": pl.Float64,
    "precursor_mz": pl.Float64,
    "precursor_charge": pl.Int64,
    "precursor_intensity": pl.Float64,
    "lower_offset": pl.Float64,
    "upper_offset": pl.Float64,
    "mz_array": pl.List(pl.Float64),
    "intensity_array": pl.List(pl.Float32),
    "scale_factor": pl.Float32,
    "peptide_observed_mz": pl.Float64,
    "peptide_calc_mz": pl.Float64,
    "delta_mass": pl.Float64,
    "retention": pl.Float64,
    "expectation": pl.Float64,
    "hyperscore": pl.Float64,
    "nextscore": pl.Float64,
    "probability": pl.Float64,
    "auc_intensity": pl.Float64,
    "protein": pl.String,
    "experiment_name": pl.String,
    "unmodified_peptide": pl.String,
    "sequence": pl.String,
    "normalised_peptide": pl.String,
}

# Input parquet columns may differ from REFERENCE_SCHEMA names (source → canonical), for example
# legacy_peptide to unmodified_peptide, or rt to retention_time.
REFERENCE_SCHEMA_COLUMN_REMAP: dict[str, str] = {}

# ── CLI options ──────────────────────────────────────────────────────────────


class Mode(StrEnum):
    """Mode of operation.

    Args:
        UPDATE_SPLITS: Update the splits and save the registry.
        SPLIT_ONLY: Split the data but do not update the registry.
        BOTH: Update the splits and save the registry.
    """

    UPDATE_SPLITS = "update-splits"
    SPLIT_ONLY = "split-only"
    BOTH = "both"


INPUT_DIR_OPTION = typer.Option("lcfm", "--input-dir", "-i")
OUTPUT_DIR_OPTION = typer.Option("lcfm_splits", "--output-dir", "-o")
ROWS_PER_FILE_OPTION = typer.Option(400_000, "--rows-per-file", "-r")
REGISTRY_DIR_OPTION = typer.Option(None, "--registry-dir")
REGISTRY_REVISION_OPTION = typer.Option(
    None,
    "--registry-revision",
    help="Hugging Face revision (commit, tag or branch) of the registry to start from. Defaults to main.",
)
MODE_OPTION = typer.Option(Mode.BOTH, "--mode", "-m")
UPLOAD_REGISTRY_OPTION = typer.Option(False, "--upload-registry-to-hf")
VERBOSE_OPTION = typer.Option(False, "--verbose", "-v")
INPUT_DIRS_ARG = typer.Argument(..., help="Input directories to process")
COLUMN_REMAP_OPTION = typer.Option(
    None,
    "--column-remap",
    help=(
        "JSON object of source→canonical column names, e.g. "
        '\'{"legacy_peptide":"unmodified_peptide"}\'. '
        "Merged on top of REFERENCE_SCHEMA_COLUMN_REMAP (CLI wins on duplicate keys)."
    ),
)

# ── Helpers ──────────────────────────────────────────────────────────────────


def parse_column_remap_json(raw: str | None) -> dict[str, str]:
    """Parse *raw* as a JSON object of str→str, empty/whitespace → {}."""
    if raw is None or not str(raw).strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON for --column-remap: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("--column-remap must be a JSON object (mapping strings to strings)")
    out: dict[str, str] = {}
    for k, v in data.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError("--column-remap requires string keys and string values only")
        out[k] = v
    return out


def effective_column_rename(cli_json: str | None) -> dict[str, str]:
    """Module defaults merged with CLI remap (CLI overrides duplicate keys)."""
    cli_part = parse_column_remap_json(cli_json)
    return {**REFERENCE_SCHEMA_COLUMN_REMAP, **cli_part}


def _fmt(seconds: float) -> str:
    return str(timedelta(seconds=int(seconds)))


def _resolved_column_rename(
    column_rename: dict[str, str] | None,
) -> dict[str, str]:
    return column_rename if column_rename is not None else REFERENCE_SCHEMA_COLUMN_REMAP


def _build_peptide_to_split(split_lookup: dict[str, set[str]]) -> dict[str, str]:
    peptide_to_split: dict[str, str] = {}
    for split_name, peptides in split_lookup.items():
        for peptide in peptides:
            peptide_to_split[peptide] = split_name
    return peptide_to_split


def _empty_split_buffer_state() -> tuple[
    dict[str, list[pl.DataFrame]],
    dict[str, int],
    dict[str, int],
]:
    split_buffers: dict[str, list[pl.DataFrame]] = {split_name: [] for split_name in _SPLITS}
    file_counters: dict[str, int] = dict.fromkeys(_SPLITS, 0)
    buffer_sizes: dict[str, int] = dict.fromkeys(_SPLITS, 0)
    return split_buffers, file_counters, buffer_sizes


def _log_splitting_progress_if_due(file_index: int, total_files: int, start_time: float) -> None:
    if file_index % 100 != 0:
        return
    elapsed = time.time() - start_time
    rate = (file_index + 1) / elapsed if elapsed > 0 else 0
    eta = (total_files - file_index - 1) / rate if rate > 0 else 0
    logger.info(f"Splitting: {file_index + 1}/{total_files} ({(file_index + 1) / total_files:.1%}) elapsed={_fmt(elapsed)} eta={_fmt(eta)}")


def find_parquet_files(input_dirs: list[str]) -> list[str]:
    """Find all parquet files recursively, sorted for reproducibility."""
    files: list[str] = []
    for d in input_dirs:
        for root, _, names in os.walk(d):
            for name in names:
                if name.endswith(".parquet"):
                    files.append(os.path.join(root, name))
    files.sort()
    return files


def _sequence_has_glyco_mods() -> pl.Expr:
    return pl.col("sequence").cast(pl.Utf8, strict=False).fill_null("").str.contains(r"\[[Ii][Nn]:\d+\]")


def _unmodified_peptide_from_sequence_expr() -> pl.Expr:
    """Strip bracketed modifications (square and round) and hyphens from *sequence*."""
    return (
        pl.col("sequence")
        .cast(pl.Utf8, strict=False)
        .fill_null("")
        .str.replace_all(r"\([^\)]*\)", "")
        .str.replace_all(r"\[[^\]]*\]", "")
        .str.replace_all("-", "")
    )


def _ensure_unmodified_peptide(df: pl.DataFrame) -> pl.DataFrame:
    """If *unmodified_peptide* is missing, create it from *sequence* (mods and hyphens stripped)."""
    if "unmodified_peptide" in df.columns:
        return df
    if "sequence" not in df.columns:
        raise ValueError("Cannot derive unmodified_peptide: column absent and 'sequence' not found")
    logger.debug("Deriving unmodified_peptide from sequence (stripping bracketed modifications and hyphens)")
    return df.with_columns(_unmodified_peptide_from_sequence_expr().alias("unmodified_peptide"))


def _ensure_unmodified_peptide_lazy(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Lazy counterpart to `_ensure_unmodified_peptide`."""
    names = set(lf.collect_schema().names())
    if "unmodified_peptide" in names:
        return lf
    if "sequence" not in names:
        raise ValueError("Cannot derive unmodified_peptide: column absent and 'sequence' not found")
    return lf.with_columns(_unmodified_peptide_from_sequence_expr().alias("unmodified_peptide"))


def _apply_schema_column_rename(df: pl.DataFrame, column_rename: dict[str, str]) -> pl.DataFrame:
    """Rename columns toward canonical schema names.

    For each ``source -> target`` pair, renames *source* to *target* only when
    *source* is present and *target* is not (the existing target column wins).
    """
    if not column_rename:
        return df
    names = set(df.columns)
    for src, dst in column_rename.items():
        if src in names and dst not in names:
            df = df.rename({src: dst})
            names.remove(src)
            names.add(dst)
    return df


def _apply_schema_column_rename_lazy(lf: pl.LazyFrame, column_rename: dict[str, str]) -> pl.LazyFrame:
    """Lazy counterpart to `_apply_schema_column_rename`."""
    if not column_rename:
        return lf
    names = set(lf.collect_schema().names())
    for src, dst in column_rename.items():
        if src in names and dst not in names:
            lf = lf.rename({src: dst})
            names.remove(src)
            names.add(dst)
    return lf


def _nullable_filter(col: str, op: str, threshold: float) -> pl.Expr:
    """Build a filter expression that passes null values through unchanged.

    When a column was not present in the source data it is filled with nulls by
    schema normalisation.  Filtering on an all-null column should keep every row
    rather than dropping them all.
    """
    if op == "<=":
        cond = pl.col(col) <= threshold
    elif op == ">=":
        cond = pl.col(col) >= threshold
    else:
        raise ValueError(f"Unsupported operator: {op}")
    return pl.col(col).is_null() | cond


def filter_spectra(df: pl.DataFrame) -> pl.DataFrame:
    """Apply quality-filter criteria to spectra.

    Null values in any filter column are treated as passing (not filtered out).
    This avoids dropping all rows when a column is absent from the source data
    and was filled with nulls during schema normalisation.
    """
    return df.filter(
        _nullable_filter("retention_time", "<=", QUALITY_FILTERS.max_retention_time)
        & _nullable_filter("lower_offset", "<=", QUALITY_FILTERS.max_lower_offset)
        & _nullable_filter("precursor_charge", ">=", QUALITY_FILTERS.min_precursor_charge)
        & _nullable_filter("precursor_charge", "<=", QUALITY_FILTERS.max_precursor_charge)
        & _nullable_filter("precursor_mz", "<=", QUALITY_FILTERS.max_precursor_mz)
        & ~_sequence_has_glyco_mods()
    )


def _add_missing_schema_columns(df: pl.DataFrame, schema: Schema) -> pl.DataFrame:
    """Add keys from *schema* missing on *df* as null columns with the given dtypes."""
    missing = [pl.lit(None).cast(dtype).alias(name) for name, dtype in schema.items() if name not in df.columns]
    if missing:
        df = df.with_columns(missing)
    return df


def _add_missing_schema_columns_lazy(lf: pl.LazyFrame, schema: Schema) -> pl.LazyFrame:
    """Lazy counterpart to `_add_missing_schema_columns`."""
    names = set(lf.collect_schema().names())
    missing = [pl.lit(None).cast(dtype).alias(name) for name, dtype in schema.items() if name not in names]
    if missing:
        lf = lf.with_columns(missing)
    return lf


def normalise_dataframe_schema(
    df: pl.DataFrame,
    schema: Schema,
    *,
    column_rename: dict[str, str] | None = None,
) -> pl.DataFrame:
    """Ensure *df* matches *schema* (optional rename, add missing cols, reorder).

    *column_rename* maps input column names to canonical *schema* names. If
    omitted, no renaming is performed (see `REFERENCE_SCHEMA_COLUMN_REMAP`
    for the default map used by the split pipeline).

    When the caller has already applied renaming (and e.g. derived
    *unmodified_peptide*), pass ``column_rename=None`` so this step only fills
    missing columns and reorders.
    """
    rename_map = column_rename if column_rename is not None else {}
    df = _apply_schema_column_rename(df, rename_map)
    df = _add_missing_schema_columns(df, schema)
    return df.select(list(schema.keys()))


def normalise_lazyframe_schema(
    lf: pl.LazyFrame,
    schema: Schema,
    *,
    column_rename: dict[str, str] | None = None,
) -> pl.LazyFrame:
    """Lazy counterpart to `normalise_dataframe_schema`."""
    rename_map = column_rename if column_rename is not None else {}
    lf = _apply_schema_column_rename_lazy(lf, rename_map)
    lf = _add_missing_schema_columns_lazy(lf, schema)
    return lf.select(list(schema.keys()))


# ── Registry ─────────────────────────────────────────────────────────────────


def load_peptide_registry(
    registry_dir: str | None = None,
    revision: str | None = None,
) -> tuple[pl.DataFrame, dict[str, set[str]]]:
    """Load peptide registry from HF, at *revision* (default main), or a local dir.

    Returns (raw DataFrame, {train/test/valid: set of peptides}).
    """
    if registry_dir is not None:
        registry_path = Path(registry_dir) / REGISTRY_FILENAME
        if not registry_path.exists():
            raise FileNotFoundError(f"Registry not found at {registry_path}. Provide a valid --registry-dir or omit to download from HF.")
        logger.info(f"Loading registry from {registry_path}")
    else:
        logger.info(f"Downloading {REGISTRY_FILENAME} from HuggingFace: {HF_REPO_ID}@{revision or 'main'}")
        # hf_hub_download fetches exactly this file. snapshot_download would fetch the
        # whole repo, ~1 TB with the corpus, to read ~60 MB.
        registry_path = Path(
            hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=REGISTRY_FILENAME,
                repo_type="dataset",
                revision=revision,
                token=os.getenv(REGISTRY_ENV_TOKEN),
            )
        )
        # The Hugging Face cache keeps each download under snapshots/<commit>/.
        if "snapshots" in registry_path.parts:
            commit = registry_path.parts[registry_path.parts.index("snapshots") + 1]
            logger.info(f"Registry commit: {commit}")

    registry_df = pl.read_parquet(registry_path)
    logger.info(f"Loaded registry with {len(registry_df):,} peptides")

    mapped = registry_df.with_columns(pl.when(pl.col("split") == "validation").then(pl.lit("valid")).otherwise(pl.col("split")).alias("split"))

    existing_splits: dict[str, set[str]] = {split_name: set() for split_name in _SPLITS}
    for (split_name,), group in mapped.group_by("split"):
        if split_name in existing_splits:
            existing_splits[split_name] = set(group["peptide"].to_list())

    for split_name in _SPLITS:
        logger.info(f"  {split_name}: {len(existing_splits[split_name]):,} peptides")

    return registry_df, existing_splits


def save_registry(
    existing_splits: dict[str, set[str]],
    output_path: Path,
    upload_to_hf: bool = False,
    registry_changed: bool = True,
    previous: pl.DataFrame | None = None,
) -> None:
    """Save registry to parquet (uses 'validation' for HF schema compat).

    When *previous*, the registry the splits were loaded from, has a ``training_releases`` column, each peptide keeps
    its list, and a new peptide gets an empty one.

    When *upload_to_hf* is true, the remote dataset is updated only if
    *registry_changed* is true (e.g. new peptides were assigned). If the
    registry matches what was already on Hugging Face, upload is skipped.
    """
    all_peptides: list[str] = []
    all_split_labels: list[str] = []
    for split_name, peptides in existing_splits.items():
        hf_split = "validation" if split_name == "valid" else split_name
        sorted_peptides = sorted(peptides)
        all_peptides.extend(sorted_peptides)
        all_split_labels.extend([hf_split] * len(sorted_peptides))

    registry_df = pl.DataFrame({"peptide": all_peptides, "split": all_split_labels})
    if previous is not None and "training_releases" in previous.columns:
        registry_df = registry_df.join(previous.select("peptide", "training_releases"), on="peptide", how="left").with_columns(
            pl.col("training_releases").fill_null(pl.lit([], dtype=pl.List(pl.String)))
        )
    registry_df.write_parquet(output_path)
    logger.info(f"Saved registry ({len(registry_df):,} peptides) to {output_path}")

    if upload_to_hf and not registry_changed:
        logger.info("Skipping HuggingFace registry upload (no new peptides, remote already in sync)")
        return

    if upload_to_hf:
        logger.info(f"Uploading registry to {HF_REPO_ID}")
        try:
            commit = HfApi().upload_file(
                path_or_fileobj=str(output_path),
                path_in_repo=REGISTRY_FILENAME,
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                token=os.getenv(REGISTRY_ENV_TOKEN),
                commit_message=f"Update {REGISTRY_FILENAME}: {len(registry_df):,} peptides",
            )
            logger.info(f"Upload successful: commit {commit.oid}")
            logger.info(
                "Check training against it with, in the dataset config:\n"
                f"peptide_registry: hf://datasets/{HF_REPO_ID}@{commit.oid}/{REGISTRY_FILENAME}"
            )
        except Exception as e:
            logger.error(f"Upload failed: {e}")
            logger.info(f"Local file preserved at {output_path}")
            raise RuntimeError(f"Uploading {REGISTRY_FILENAME} to {HF_REPO_ID} failed") from e


# ── Peptide collection ───────────────────────────────────────────────────────


_MOD = r"(?:\[[^\]]*\]|\([^)]*\))"
_TOKEN = re.compile(rf"([A-Z])({_MOD}*)")
_DEAMIDATION = re.compile(r"^(?:\[UNIMOD:7\]|[\[(]\+0?\.98\d*[\])])$")
_PYRO_GLU = re.compile(r"^(?:\[UNIMOD:2[78]\]|[\[(]-1[78]\.0\d*[\])])$")
# Labels that can link backbones: a deamidation or a pyro-glu, in UNIMOD or mass-delta notation.
_MAY_LINK = r"\[UNIMOD:(?:7|27|28)\]|[\[(][+-]?(?:0?\.98|1[78]\.0)"
# When linked backbones sit in different splits, the one latest here wins: evaluation wins.
_LINK_PRECEDENCE = ("train", "valid", "test")
# Token recorded for a backbone stratify moved because a label links it to one that moved.
LINKED = "(linked)"


def linked_keys(sequence: str) -> list[str]:
    """Registry keys of the backbones a label shows to be the same molecule as its own backbone.

    - A deamidated N or Q has exactly D's or E's mass and fragments: the label links its backbone to the backbone
      with those residues written as D or E.
    - Pyro-glu from an N-terminal Q and from an N-terminal E is one residue: the label links the backbones starting
      with Q and with E.

    Unmodified N and Q link nothing, so homologues that differ only by N/D or Q/E stay apart.
    """
    body = re.sub(rf"^(?:{_MOD}+-)", "", sequence)
    tokens = _TOKEN.findall(body)
    letters = ["L" if residue == "I" else residue for residue, _ in tokens]
    key = "".join(letters)
    linked: list[str] = []
    deamidated = [i for i, (residue, mods) in enumerate(tokens) if residue in "NQ" and any(_DEAMIDATION.match(m) for m in re.findall(_MOD, mods))]
    if deamidated:
        swapped = list(letters)
        for i in deamidated:
            swapped[i] = "D" if letters[i] == "N" else "E"
        linked.append("".join(swapped))
    if tokens and tokens[0][0] in "QE" and any(_PYRO_GLU.match(m) for m in re.findall(_MOD, tokens[0][1])):
        linked.append(("E" if letters[0] == "Q" else "Q") + key[1:])
    return [other for other in linked if other != key]


def link_components(links: list[tuple[str, str]]) -> list[set[str]]:
    """Groups of keys joined by links, directly or through other keys (union-find)."""
    parent: dict[str, str] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        root = item
        while parent[root] != root:
            root = parent[root]
        while parent[item] != root:
            parent[item], item = root, parent[item]
        return root

    for a, b in links:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)
    groups: dict[str, set[str]] = {}
    for item in parent:
        groups.setdefault(find(item), set()).add(item)
    return [group for group in groups.values() if len(group) > 1]


def apply_links(existing_splits: dict[str, set[str]], links: list[tuple[str, str]]) -> dict[tuple[str, str], int]:
    """Put linked backbones the registry already holds in one split, the latest in ``_LINK_PRECEDENCE``.

    Modifies *existing_splits* in place. Returns the number of peptides moved, by (from, to) split.
    """
    split_of = _build_peptide_to_split(existing_splits)
    moved: Counter = Counter()
    for group in link_components(links):
        known = [key for key in group if key in split_of]
        if len(known) < 2:
            continue
        target = max((split_of[key] for key in known), key=_LINK_PRECEDENCE.index)
        for key in known:
            if split_of[key] != target:
                existing_splits[split_of[key]].discard(key)
                existing_splits[target].add(key)
                moved[(split_of[key], target)] += 1
    return dict(moved)


def assign_linked_new_peptides(
    dataset_peptides: set[str],
    existing_splits: dict[str, set[str]],
    links: list[tuple[str, str]],
) -> set[str]:
    """Give new peptides linked to a registered backbone that backbone's split, in place.

    Returns the new peptides linked only to other new peptides: ``assign_new_peptides`` assigns those, then
    ``unify_new_groups`` puts each group in one split.
    """
    split_of = _build_peptide_to_split(existing_splits)
    pending: set[str] = set()
    for group in link_components(links):
        new = {key for key in group if key in dataset_peptides and key not in split_of}
        if not new:
            continue
        known = [split_of[key] for key in group if key in split_of]
        if known:
            existing_splits[max(known, key=_LINK_PRECEDENCE.index)].update(new)
        else:
            pending.update(new)
    return pending


def unify_new_groups(existing_splits: dict[str, set[str]], links: list[tuple[str, str]], pending: set[str]) -> int:
    """Move each group of newly assigned linked peptides to its latest split in ``_LINK_PRECEDENCE``, in place.

    Returns the number of peptides moved.
    """
    split_of = _build_peptide_to_split(existing_splits)
    moved = 0
    for group in link_components(links):
        members = [key for key in group if key in pending and key in split_of]
        if len(members) < 2:
            continue
        target = max((split_of[key] for key in members), key=_LINK_PRECEDENCE.index)
        for key in members:
            if split_of[key] != target:
                existing_splits[split_of[key]].discard(key)
                existing_splits[target].add(key)
                moved += 1
    return moved


def collect_links(
    parquet_files: list[str],
    *,
    column_rename: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Pairs of registry keys that a label in the files links (``linked_keys``), after the quality filter."""
    rename_map = REFERENCE_SCHEMA_COLUMN_REMAP if column_rename is None else column_rename
    labels: set[str] = set()
    for file_path in parquet_files:
        lf = pl.scan_parquet(file_path)
        lf = _apply_schema_column_rename_lazy(lf, rename_map)
        lf = _ensure_unmodified_peptide_lazy(lf)
        lf = normalise_lazyframe_schema(lf, REFERENCE_SCHEMA, column_rename=None)
        labels.update(
            lf.filter(
                _nullable_filter("retention_time", "<=", QUALITY_FILTERS.max_retention_time)
                & _nullable_filter("lower_offset", "<=", QUALITY_FILTERS.max_lower_offset)
                & _nullable_filter("precursor_charge", ">=", QUALITY_FILTERS.min_precursor_charge)
                & _nullable_filter("precursor_charge", "<=", QUALITY_FILTERS.max_precursor_charge)
                & _nullable_filter("precursor_mz", "<=", QUALITY_FILTERS.max_precursor_mz)
                & ~_sequence_has_glyco_mods()
                & pl.col("sequence").str.contains(_MAY_LINK)
            )
            .select(pl.col("sequence").unique())
            .collect()
            .to_series()
            .drop_nulls()
            .to_list()
        )
    ordered = sorted(labels)
    keys = pl.Series("sequence", ordered, dtype=pl.String).to_frame().select(registry_key(pl.col("sequence")))["sequence"].to_list()
    links = {(key, other) for label, key in zip(ordered, keys, strict=True) for other in linked_keys(label)}
    return sorted(links)


def collect_unique_peptides(
    parquet_files: list[str],
    *,
    column_rename: dict[str, str] | None = None,
) -> set[str]:
    """Collect unique peptides, by registry key, from files after quality filter."""
    all_peptides: set[str] = set()
    start_time = time.time()
    total_parquet_files = len(parquet_files)
    rename_map = REFERENCE_SCHEMA_COLUMN_REMAP if column_rename is None else column_rename
    select_cols = [
        "unmodified_peptide",
        "sequence",
        "retention_time",
        "lower_offset",
        "precursor_charge",
        "precursor_mz",
    ]

    for file_index, file_path in enumerate(parquet_files):
        if file_index % 100 == 0:
            elapsed = time.time() - start_time
            rate = (file_index + 1) / elapsed if elapsed > 0 else 0
            eta = (total_parquet_files - file_index - 1) / rate if rate > 0 else 0
            logger.info(
                f"Collecting peptides: {file_index + 1}/{total_parquet_files} "
                f"({(file_index + 1) / total_parquet_files:.1%}) "
                f"elapsed={_fmt(elapsed)} eta={_fmt(eta)}"
            )

        lf = pl.scan_parquet(file_path)
        lf = _apply_schema_column_rename_lazy(lf, rename_map)
        lf = _ensure_unmodified_peptide_lazy(lf)
        lf = normalise_lazyframe_schema(lf, REFERENCE_SCHEMA, column_rename=None)
        peptides = (
            lf.select(select_cols)
            .filter(
                _nullable_filter("retention_time", "<=", QUALITY_FILTERS.max_retention_time)
                & _nullable_filter("lower_offset", "<=", QUALITY_FILTERS.max_lower_offset)
                & _nullable_filter("precursor_charge", ">=", QUALITY_FILTERS.min_precursor_charge)
                & _nullable_filter("precursor_charge", "<=", QUALITY_FILTERS.max_precursor_charge)
                & _nullable_filter("precursor_mz", "<=", QUALITY_FILTERS.max_precursor_mz)
                & ~_sequence_has_glyco_mods()
            )
            .select(registry_key(pl.col("unmodified_peptide")).alias("normalised_peptide"))
            .unique()
            .collect()
            .to_series()
            .to_list()
        )
        all_peptides.update(peptides)

    return all_peptides


# ── Split assignment ─────────────────────────────────────────────────────────


def assign_new_peptides(
    dataset_peptides: set[str],
    existing_splits: dict[str, set[str]],
) -> tuple[dict[str, set[str]], dict[str, int]]:
    """Assign peptides via deficit-proportional allocation with saturation.

    For each split, the target count is
    ``desired_proportion * len(dataset_peptides)``.  Splits already at or
    above their target are *saturated*, remaining new peptides are distributed
    proportionally to each unsaturated split's deficit.
    """
    total_dataset = len(dataset_peptides)
    if total_dataset == 0:
        return existing_splits, dict.fromkeys(_SPLITS, 0)

    # Take the intersection of this dataset's peptides and the current registry peptides for each split
    existing_counts: dict[str, int] = {split_name: len(dataset_peptides & existing_splits[split_name]) for split_name in _SPLITS}

    saturated: set[str] = set()
    deficits: dict[str, float] = {}
    for split_name in _SPLITS:
        target = DESIRED_SPLIT_PROPORTIONS[split_name] * total_dataset
        if existing_counts[split_name] >= target:
            saturated.add(split_name)
            logger.warning(
                f"Split '{split_name}' is saturated: "
                f"{existing_counts[split_name]:,} existing >= "
                f"{target:,.0f} target "
                f"({DESIRED_SPLIT_PROPORTIONS[split_name]:.0%} "
                f"of {total_dataset:,})"
            )
        else:
            deficits[split_name] = target - existing_counts[split_name]

    all_known = set().union(*existing_splits.values())
    new_peptides = dataset_peptides - all_known
    if not new_peptides:
        return existing_splits, dict.fromkeys(_SPLITS, 0)

    shuffled = sorted(new_peptides)
    rng = random.Random(SEED)
    rng.shuffle(shuffled)

    added: dict[str, int] = dict.fromkeys(_SPLITS, 0)
    total_deficit = sum(deficits.values())

    if total_deficit > 0:
        # Slice shuffled new peptides into contiguous chunks sized by each split's deficit
        offset = 0
        unsaturated = [s for s in _SPLITS if s not in saturated]
        for idx, split_name in enumerate(unsaturated):
            # Last split absorbs the remainder to avoid rounding drift
            if idx == len(unsaturated) - 1:
                count = len(shuffled) - offset
            else:
                count = round(len(shuffled) * deficits[split_name] / total_deficit)
            existing_splits[split_name].update(shuffled[offset : offset + count])
            added[split_name] = count
            offset += count
    else:
        # All splits saturated — fall back to train as a catch-all (this should never happen)
        existing_splits["train"].update(shuffled)
        added["train"] = len(shuffled)

    _log_dataset_peptide_proportions(dataset_peptides, existing_splits, total_dataset)
    return existing_splits, added


def _log_dataset_peptide_proportions(
    dataset_peptides: set[str],
    existing_splits: dict[str, set[str]],
    total_dataset: int,
) -> None:
    """Log per-split peptide proportions relative to this dataset."""
    logger.info(f"Split proportions for this dataset ({total_dataset:,} unique peptides):")
    for split_name in _SPLITS:
        count = len(dataset_peptides & existing_splits[split_name])
        pct = count / total_dataset * 100 if total_dataset else 0
        target_pct = DESIRED_SPLIT_PROPORTIONS[split_name] * 100
        logger.info(f"  {split_name}: {count:,} ({pct:.1f}%)  [target: {target_pct:.1f}%]")


# ── Split file writing ───────────────────────────────────────────────────────


def write_buffer(
    split: str,
    split_buffers: dict[str, list[pl.DataFrame]],
    file_counters: dict[str, int],
    buffer_sizes: dict[str, int],
    output_dir: str,
) -> None:
    """Flush a split buffer to a shuffled parquet file."""
    if not split_buffers[split]:
        return
    df = pl.concat(split_buffers[split], how="vertical_relaxed")
    df = df.sample(fraction=1.0, seed=SEED, shuffle=True)
    df = df.drop("normalised_peptide")
    out = os.path.join(output_dir, f"{split}_{file_counters[split]}.parquet")
    df.write_parquet(out)
    logger.info(f"Wrote {len(df):,} rows to {out}")
    split_buffers[split] = []
    buffer_sizes[split] = 0
    file_counters[split] += 1


def _flush_nonempty_split_buffers(
    split_buffers: dict[str, list[pl.DataFrame]],
    file_counters: dict[str, int],
    buffer_sizes: dict[str, int],
    output_dir: str,
) -> None:
    for split_name in _SPLITS:
        if not split_buffers[split_name]:
            continue
        write_buffer(split_name, split_buffers, file_counters, buffer_sizes, output_dir)


def process_single_file(
    file_path: str,
    peptide_to_split: dict[str, str],
    split_buffers: dict[str, list[pl.DataFrame]],
    buffer_sizes: dict[str, int],
    rows_per_file: int,
    output_dir: str,
    file_counters: dict[str, int],
    column_rename: dict[str, str] | None = None,
) -> tuple[int, int]:
    """Read, filter, normalise, and distribute rows to split buffers.

    All peptides must already be verified via ``verify_no_unseen_peptides``
    before calling this function.

    Returns (output_row_count, row_count_before_filter).
    """
    rename_map = _resolved_column_rename(column_rename)
    df = pl.read_parquet(file_path)
    df = _apply_schema_column_rename(df, rename_map)
    df = _ensure_unmodified_peptide(df)
    df = normalise_dataframe_schema(df, REFERENCE_SCHEMA, column_rename=None)
    row_count_before_filter = len(df)

    df = filter_spectra(df)
    if len(df) == 0:
        return 0, row_count_before_filter

    df = df.with_columns(registry_key(pl.col("unmodified_peptide")).alias("normalised_peptide"))

    labels = [peptide_to_split[p] for p in df["normalised_peptide"].to_list()]
    df = df.with_columns(pl.Series("_split", labels))

    output_row_count = 0
    for (split_name,), group in df.group_by("_split"):
        group = group.drop("_split")
        split_buffers[split_name].append(group)
        buffer_sizes[split_name] += len(group)
        output_row_count += len(group)
        if buffer_sizes[split_name] >= rows_per_file:
            write_buffer(split_name, split_buffers, file_counters, buffer_sizes, output_dir)

    return output_row_count, row_count_before_filter


def process_and_write_files(
    parquet_files: list[str],
    split_lookup: dict[str, set[str]],
    output_dir: str,
    rows_per_file: int,
    column_rename: dict[str, str] | None = None,
) -> tuple[int, int]:
    """Process all files and write split outputs.

    Returns (total_output_spectra, total_input_spectra).
    """
    rename_map = _resolved_column_rename(column_rename)
    peptide_to_split = _build_peptide_to_split(split_lookup)
    split_buffers, file_counters, buffer_sizes = _empty_split_buffer_state()

    start_time = time.time()
    total_files = len(parquet_files)
    total_output = 0
    total_input = 0

    for file_index, file_path in enumerate(parquet_files):
        _log_splitting_progress_if_due(file_index, total_files, start_time)

        output_row_count, input_row_count = process_single_file(
            file_path,
            peptide_to_split,
            split_buffers,
            buffer_sizes,
            rows_per_file,
            output_dir,
            file_counters,
            column_rename=rename_map,
        )
        total_output += output_row_count
        total_input += input_row_count

    _flush_nonempty_split_buffers(split_buffers, file_counters, buffer_sizes, output_dir)

    return total_output, total_input


# ── Verification ─────────────────────────────────────────────────────────────


def verify_no_unseen_peptides(
    parquet_files: list[str],
    split_lookup: dict[str, set[str]],
    dataset_peptides: set[str] | None = None,
    column_rename: dict[str, str] | None = None,
) -> None:
    """Verify every dataset peptide is in the registry before writing splits.

    Raises ``ValueError`` if any peptides are missing from the registry.
    """
    if dataset_peptides is None:
        dataset_peptides = collect_unique_peptides(parquet_files, column_rename=column_rename)

    all_known = set().union(*split_lookup.values())
    unseen = dataset_peptides - all_known

    if unseen:
        sample = sorted(unseen)[:10]
        raise ValueError(f"{len(unseen):,} peptide(s) not in registry. Sample: {sample}{'...' if len(unseen) > 10 else ''}")
    logger.info("Pre-split verification passed: all peptides are in the registry")


def verify_and_log(
    output_dir: str,
    total_input: int,
    split_lookup: dict[str, set[str]],
) -> None:
    """Report peptide and spectral distributions, verify row counts."""
    total_peptides = sum(len(peptides) for peptides in split_lookup.values())
    if total_peptides:
        logger.info("Final peptide distribution:")
        for split_name in _SPLITS:
            count = len(split_lookup[split_name])
            pct = count / total_peptides * 100
            target_pct = DESIRED_SPLIT_PROPORTIONS[split_name] * 100
            logger.info(f"  {split_name}: {count:,} ({pct:.1f}%)  [target: {target_pct:.1f}%]")

    counts: dict[str, int] = {}
    for split_name in _SPLITS:
        files = sorted(glob.glob(os.path.join(output_dir, f"{split_name}_*.parquet")))
        counts[split_name] = sum(pl.scan_parquet(f).select(pl.len()).collect().item() for f in files)

    total_out = sum(counts.values())
    logger.info("Final spectral distribution:")
    for split_name in _SPLITS:
        pct = counts[split_name] / total_out * 100 if total_out else 0
        logger.info(f"  {split_name}: {counts[split_name]:,} ({pct:.1f}%)")

    logger.info(f"Total input (pre-filter): {total_input:,}")
    logger.info(f"Total output:             {total_out:,}")
    logger.info(f"Filtered:                 {total_input - total_out:,}")

    if total_input >= total_out:
        logger.info("Verification passed")
    else:
        logger.warning(f"Output ({total_out:,}) exceeds input ({total_input:,}) — unexpected")


# ── Orchestration ────────────────────────────────────────────────────────────


def existing_split_files(output_dir: str) -> list[str]:
    """Split files a previous run left in *output_dir*."""
    return sorted(path for split_name in _SPLITS for path in glob.glob(os.path.join(output_dir, f"{split_name}_*.parquet")))


def run_update_splits(
    parquet_files: list[str],
    existing_splits: dict[str, set[str]],
    output_dir: str,
    upload_to_hf: bool,
    column_rename: dict[str, str] | None = None,
    previous: pl.DataFrame | None = None,
) -> tuple[dict[str, set[str]], set[str]]:
    """Update the splits and save the registry, keeping *previous*'s training releases.

    Returns (updated_splits, dataset_peptides).
    """
    logger.info("=== UPDATE-SPLITS ===")

    dataset_peptides = collect_unique_peptides(parquet_files, column_rename=column_rename)
    logger.info(f"Found {len(dataset_peptides):,} unique peptides")
    links = collect_links(parquet_files, column_rename=column_rename)
    logger.info(f"Labels link {len(links):,} pairs of backbones (deamidation, pyro-glu)")

    moved = apply_links(existing_splits, links)
    registry_changed = bool(moved)
    for (source, target), count in sorted(moved.items()):
        logger.info(f"Linked backbones moved {source} -> {target}: {count:,}")

    all_known = set().union(*existing_splits.values())
    new_peptides = dataset_peptides - all_known
    logger.info(f"New peptides: {len(new_peptides):,}")

    if new_peptides:
        registry_changed = True
        pending = assign_linked_new_peptides(dataset_peptides, existing_splits, links)
        existing_splits, added = assign_new_peptides(dataset_peptides, existing_splits)
        added_per_split = ", ".join(f"{k}={v:,}" for k, v in added.items())
        logger.info(f"Added {sum(added.values()):,}: {added_per_split}")
        unified = unify_new_groups(existing_splits, links, pending)
        if unified:
            logger.info(f"New linked peptides moved to their group's evaluation split: {unified:,}")
    else:
        logger.info("No new peptides to add")

    os.makedirs(output_dir, exist_ok=True)
    save_registry(
        existing_splits,
        Path(output_dir) / REGISTRY_FILENAME,
        upload_to_hf,
        registry_changed=registry_changed,
        previous=previous,
    )
    return existing_splits, dataset_peptides


def run_split_only(
    parquet_files: list[str],
    existing_splits: dict[str, set[str]],
    output_dir: str,
    rows_per_file: int,
    dataset_peptides: set[str] | None = None,
    column_rename: dict[str, str] | None = None,
) -> None:
    """Split data using the existing registry.

    If *dataset_peptides* is provided (e.g. from a preceding ``update-splits``
    pass), the pre-split verification reuses it instead of re-scanning.
    """
    logger.info("=== SPLIT-ONLY ===")
    verify_no_unseen_peptides(parquet_files, existing_splits, dataset_peptides, column_rename=column_rename)

    os.makedirs(output_dir, exist_ok=True)
    total_output, total_input = process_and_write_files(
        parquet_files,
        existing_splits,
        output_dir,
        rows_per_file,
        column_rename=column_rename,
    )

    verify_and_log(output_dir, total_input, existing_splits)


def process_directories(
    input_dirs: list[str],
    output_dir: str,
    rows_per_file: int,
    registry_dir: str | None,
    mode: Mode,
    upload_to_hf: bool,
    column_remap_json: str | None = None,
    registry_revision: str | None = None,
) -> None:
    """Process the directories."""
    parquet_files = find_parquet_files(input_dirs)
    logger.info(f"Found {len(parquet_files):,} parquet files across {len(input_dirs)} dir(s)")
    if not parquet_files:
        logger.warning("No parquet files found")
        return

    # Split files are numbered from 0 on every run, so files from an earlier run that
    # this run does not overwrite would end up mixed into the new splits.
    if mode in (Mode.SPLIT_ONLY, Mode.BOTH) and (stale := existing_split_files(output_dir)):
        raise FileExistsError(
            f"{output_dir} already holds {len(stale)} split file(s) from an earlier run, e.g. {stale[0]}. Remove them or choose another --output-dir."
        )

    column_rename = effective_column_rename(column_remap_json)

    registry_df, existing_splits = load_peptide_registry(registry_dir, registry_revision)

    dataset_peptides: set[str] | None = None

    if mode in (Mode.UPDATE_SPLITS, Mode.BOTH):
        existing_splits, dataset_peptides = run_update_splits(
            parquet_files,
            existing_splits,
            output_dir,
            upload_to_hf,
            column_rename=column_rename,
            previous=registry_df,
        )

    if mode in (Mode.SPLIT_ONLY, Mode.BOTH):
        run_split_only(
            parquet_files,
            existing_splits,
            output_dir,
            rows_per_file,
            dataset_peptides=dataset_peptides,
            column_rename=column_rename,
        )

    logger.info("Processing complete")


# ── Stratification by modification ───────────────────────────────────────────

# A modification token: an N-terminal modification (``[UNIMOD:1]-``) or a residue with its bracketed or parenthesised
# modification (``K[UNIMOD:737]``, ``C(+57.02)``).
MOD_TOKEN = r"(?:\[[^\]]*\]-)|(?:[A-Z]?(?:\[[^\]]*\]|\([^)]*\)))"
STRATIFY_SHARES: dict[str, float] = {"valid": 0.05, "test": 0.05}


def modification_backbones(parquet_files: list[str]) -> pl.DataFrame:
    """Distinct (token, backbone) pairs: every modification token and the registry keys of the peptides carrying it."""
    parts = []
    for path in parquet_files:
        sequences = pl.scan_parquet(path).select("sequence").unique().collect()
        parts.append(
            sequences.select(
                pl.col("sequence").str.extract_all(MOD_TOKEN).alias("token"),
                registry_key(pl.col("sequence")).alias("backbone"),
            )
            .explode("token")
            .drop_nulls("token")
            .unique()
        )
    if not parts:
        return pl.DataFrame(schema={"token": pl.String, "backbone": pl.String})
    return pl.concat(parts).unique().sort("token", "backbone")


def split_target(share: float, backbones: int, max_target: int | None = None) -> int:
    """The backbones an evaluation split should hold of a token: ``ceil(share × backbones)``, at most *max_target*."""
    target = math.ceil(share * backbones)
    return target if max_target is None else min(target, max_target)


def _stable_rank(backbone: str, seed: int) -> str:
    """A reproducible pseudo-random order of backbones that doesn't depend on input order."""
    return hashlib.blake2b(f"{seed}:{backbone}".encode(), digest_size=8).hexdigest()


def stratify_by_modification(
    token_backbones: pl.DataFrame,
    existing_splits: dict[str, set[str]],
    shares: dict[str, float] | None = None,
    min_backbones: int = 20,
    seed: int = SEED,
    links: list[tuple[str, str]] | None = None,
    max_target: int | None = None,
) -> tuple[dict[str, set[str]], pl.DataFrame, pl.DataFrame]:
    """Move training backbones to validation and test until each holds its target of every modification's backbones.

    Tokens are taken from the rarest (fewest registered backbones) to the most common, so a backbone moved for a rare
    token counts towards the common tokens it also carries. For a token with at least *min_backbones* registered
    backbones, each split in *shares* has a target of ``ceil(share × backbones)`` of them, at most *max_target*. Where
    a split holds fewer, training backbones carrying the token move there, in the order of a seeded hash. Backbones
    never leave validation or test, and backbones not in the registry are ignored (the split command assigns them).

    With *links* (``collect_links``), backbones a label links then share a split as ``apply_links`` places them, so a
    moved backbone takes its linked partners along. They are listed among the moved backbones with token ``LINKED``.

    Returns the updated splits, the moved backbones (``backbone``, ``token``, ``split``), and per token the backbones
    in each split before and after (``token``, ``backbones``, ``<split>_before``, ``<split>_after``).
    """
    shares = dict(STRATIFY_SHARES if shares is None else shares)
    unknown = set(shares) - set(_SPLITS) | ({"train"} & set(shares))
    if unknown:
        raise ValueError(f"Shares are for evaluation splits only, got {sorted(unknown)}")
    split_of = _build_peptide_to_split(existing_splits)
    registered = token_backbones.filter(pl.col("backbone").is_in(list(split_of)))
    groups = dict(registered.group_by("token").agg(pl.col("backbone").unique().sort()).iter_rows())
    order = sorted(groups, key=lambda token: (len(groups[token]), token))

    moves: list[tuple[str, str, str]] = []
    report: list[dict[str, object]] = []
    for token in order:
        backbones = groups[token]
        row: dict[str, object] = {"token": token, "backbones": len(backbones)}
        for name in _SPLITS:
            row[f"{name}_before"] = sum(1 for b in backbones if split_of[b] == name)
        if len(backbones) >= min_backbones:
            for name, share in shares.items():
                deficit = split_target(share, len(backbones), max_target) - sum(1 for b in backbones if split_of[b] == name)
                if deficit <= 0:
                    continue
                candidates = sorted((b for b in backbones if split_of[b] == "train"), key=lambda b: _stable_rank(b, seed))
                for backbone in candidates[:deficit]:
                    existing_splits["train"].discard(backbone)
                    existing_splits[name].add(backbone)
                    split_of[backbone] = name
                    moves.append((backbone, token, name))
        report.append(row)

    if links:
        apply_links(existing_splits, links)
        linked_split = _build_peptide_to_split(existing_splits)
        for backbone, target in sorted(linked_split.items()):
            if split_of.get(backbone) != target:
                split_of[backbone] = target
                moves.append((backbone, LINKED, target))

    for row in report:
        backbones = groups[str(row["token"])]
        for name in _SPLITS:
            row[f"{name}_after"] = sum(1 for b in backbones if split_of[b] == name)

    moved = pl.DataFrame(moves, schema={"backbone": pl.String, "token": pl.String, "split": pl.String}, orient="row")
    logger.info(f"Stratified {len(order):,} tokens: moved {moved.height:,} backbones out of train ({moved.group_by('split').len().rows()})")
    return existing_splits, moved, pl.DataFrame(report)


# ── CLI ──────────────────────────────────────────────────────────────────────


@app.command()
def split(
    input_dir: str = INPUT_DIR_OPTION,
    output_dir: str = OUTPUT_DIR_OPTION,
    rows_per_file: int = ROWS_PER_FILE_OPTION,
    registry_dir: str | None = REGISTRY_DIR_OPTION,
    registry_revision: str | None = REGISTRY_REVISION_OPTION,
    mode: Mode = MODE_OPTION,
    upload_registry_to_hf: bool = UPLOAD_REGISTRY_OPTION,
    verbose: bool = VERBOSE_OPTION,
    column_remap: str | None = COLUMN_REMAP_OPTION,
) -> None:
    """Split parquet files into train/test/valid sets."""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    if not os.path.exists(input_dir):
        typer.echo(f"Error: directory does not exist: {input_dir}")
        raise typer.Exit(1)

    try:
        parse_column_remap_json(column_remap)
    except ValueError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from e

    typer.echo(f"Mode: {mode.value} | Input: {input_dir} | Output: {output_dir}")

    process_directories(
        input_dirs=[input_dir],
        output_dir=output_dir,
        rows_per_file=rows_per_file,
        registry_dir=registry_dir,
        mode=mode,
        upload_to_hf=upload_registry_to_hf,
        column_remap_json=column_remap,
        registry_revision=registry_revision,
    )


@app.command()
def batch(
    input_dirs: list[str] = INPUT_DIRS_ARG,
    output_dir: str = OUTPUT_DIR_OPTION,
    rows_per_file: int = ROWS_PER_FILE_OPTION,
    registry_dir: str | None = REGISTRY_DIR_OPTION,
    registry_revision: str | None = REGISTRY_REVISION_OPTION,
    mode: Mode = MODE_OPTION,
    upload_registry_to_hf: bool = UPLOAD_REGISTRY_OPTION,
    verbose: bool = VERBOSE_OPTION,
    column_remap: str | None = COLUMN_REMAP_OPTION,
) -> None:
    """Process multiple input directories in a single combined pass."""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    valid_dirs = [d for d in input_dirs if os.path.exists(d)]
    skipped = set(input_dirs) - set(valid_dirs)
    for d in skipped:
        typer.echo(f"Warning: skipping non-existent directory: {d}")

    if not valid_dirs:
        typer.echo("Error: no valid input directories")
        raise typer.Exit(1)

    try:
        parse_column_remap_json(column_remap)
    except ValueError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from e

    typer.echo(f"Mode: {mode.value} | Dirs: {valid_dirs} | Output: {output_dir}")

    process_directories(
        input_dirs=valid_dirs,
        output_dir=output_dir,
        rows_per_file=rows_per_file,
        registry_dir=registry_dir,
        mode=mode,
        upload_to_hf=upload_registry_to_hf,
        column_remap_json=column_remap,
        registry_revision=registry_revision,
    )


@app.command()
def stratify(
    input_files: list[str] = typer.Argument(..., help="Parquet files (or globs) whose sequences define each modification's backbones"),
    output_dir: str = OUTPUT_DIR_OPTION,
    registry_dir: str | None = REGISTRY_DIR_OPTION,
    registry_revision: str | None = REGISTRY_REVISION_OPTION,
    valid_share: float = typer.Option(STRATIFY_SHARES["valid"], "--valid-share", help="Share of each modification's backbones in validation"),
    test_share: float = typer.Option(STRATIFY_SHARES["test"], "--test-share", help="Share of each modification's backbones in test"),
    min_backbones: int = typer.Option(20, "--min-backbones", help="Leave tokens with fewer registered backbones alone"),
    upload_registry_to_hf: bool = UPLOAD_REGISTRY_OPTION,
) -> None:
    """Move training backbones to validation and test so each holds a fixed share of every modification.

    Writes to OUTPUT_DIR the new registry, ``moved_backbones.parquet`` (backbone, token that moved it, destination)
    and ``stratify_report.csv`` (backbones per split and token, before and after). Training rows whose backbone moved
    must then leave training, and their spectra join the evaluation split files.
    """
    files = sorted({f for pattern in input_files for f in (glob.glob(pattern) or [pattern]) if f.endswith(".parquet")})
    if not files:
        typer.echo("Error: no Parquet input files", err=True)
        raise typer.Exit(1)
    registry_df, existing_splits = load_peptide_registry(registry_dir, registry_revision)
    token_backbones = modification_backbones(files)
    logger.info(
        f"{token_backbones['token'].n_unique():,} modification tokens on {token_backbones['backbone'].n_unique():,} backbones in {len(files):,} files"
    )
    links = collect_links(files)
    logger.info(f"Labels link {len(links):,} pairs of backbones (deamidation, pyro-glu)")
    existing_splits, moved, report = stratify_by_modification(
        token_backbones, existing_splits, {"valid": valid_share, "test": test_share}, min_backbones=min_backbones, links=links
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    moved.write_parquet(out / "moved_backbones.parquet")
    report.write_csv(out / "stratify_report.csv")
    save_registry(
        existing_splits, out / REGISTRY_FILENAME, upload_to_hf=upload_registry_to_hf, registry_changed=moved.height > 0, previous=registry_df
    )


if __name__ == "__main__":
    app()

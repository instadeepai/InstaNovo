r"""Check that a corpus's train, validation and test data agree with the peptide registry, before training on it.

Each ``--set`` is ``NAME=EXPECTED=GLOB``. ``EXPECTED`` is the registry split its peptides should have:
``train``, ``validation`` or ``test``, or ``benchmark`` for held-out evaluation sets, whose peptides may be
in a held-out split or missing from the registry but must not be in ``train``. ``GLOB`` may list
alternatives separated by ``|``, the first that matches files is read. ``--exclude NAME=LIST`` leaves out a set's
rows that an exclusion list names (``corpus_file`` by path or file name, and ``row``, its position in the file), as
training and evaluation do: a cleaned training corpus is its files minus its list.

Peptides are compared by the registry key (``instanovo.utils.peptide_registry.registry_key``). The report
gives, per set, how many of its unique peptides the registry labels ``train``, ``validation`` or ``test``
or doesn't know, how many disagree with ``EXPECTED`` (with examples), and, for the sets that aren't
``train``, how many peptides they share with each block of ``train`` sets. It also gives the peptide
overlap between blocks: the sets whose names share the prefix before the first ``_`` and the same
``EXPECTED`` form one block (``v13:train``), and all ``benchmark`` sets form one. It is written as JSON and
CSV to ``--output-dir`` and, on AIchor, to the experiment's output path.

The check fails, with exit code 1, when a set disagrees with the registry, when a set matches no files, or when a
held-out set (``validation``, ``test`` or ``benchmark``) shares a peptide with a ``train`` set. The last catches a
split built without the registry even where the registry itself is right: training checks only its own peptides,
so a test set that holds training peptides passes that check.

Usage:
    python scripts/splitting/check_registry_agreement.py \
        --registry hf://datasets/InstaDeepAI/InstaNovo-data@<commit>/peptide_registry.parquet \
        --set 'corpus=train=/data/corpus/train_*.parquet' \
        --set 'acpt_valid=validation=/data/valid/acpt_valid.parquet' \
        --set 'helaqc=benchmark=/data/biological/dataset-helaqc-*.parquet'
"""

from __future__ import annotations

import glob
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

import fsspec
import polars as pl
import typer

from instanovo.utils.peptide_registry import fetch_registry, registry_key
from instanovo.utils.s3 import S3FileHandler

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = typer.Typer()

SPLITS = ("train", "validation", "test")
LABELS = (*SPLITS, "unregistered")
EXPECTATIONS = ("train", "validation", "test", "benchmark")
SEQUENCE_COLUMNS = ("sequence", "modified_sequence", "unmodified_peptide")
NUM_EXAMPLES = 5


@dataclass
class SetReport:
    """How one set's peptides are labelled in the registry."""

    name: str
    expected: str
    files: int = 0
    pattern: str | None = None
    peptides: int = 0
    labels: dict[str, int] = field(default_factory=dict)
    disagreeing: int = 0
    examples: dict[str, list[str]] = field(default_factory=dict)
    seconds: float = 0.0
    train_overlaps: dict[str, int] = field(default_factory=dict)
    """For non-train sets: peptides shared with each ``train`` block."""
    train_overlap_examples: list[str] = field(default_factory=list)


def parse_set(raw: str) -> tuple[str, str, list[str]]:
    """Split ``NAME=EXPECTED=GLOB[|GLOB...]``."""
    name, expected, patterns = raw.split("=", 2)
    if expected not in EXPECTATIONS:
        raise typer.BadParameter(f"{raw!r}: expected one of {', '.join(EXPECTATIONS)}, not {expected!r}")
    return name, expected, patterns.split("|")


def find_files(patterns: list[str]) -> tuple[str | None, list[str]]:
    """The first pattern that matches files, and its files.

    A pattern may be a URL, for example ``hf://datasets/InstaDeepAI/InstaNovo-data@<revision>/train/part-*.parquet``.
    """
    for pattern in patterns:
        if "://" in pattern:
            protocol = pattern.split("://", 1)[0]
            filesystem, path = fsspec.core.url_to_fs(pattern)
            files = sorted(f"{protocol}://{match}" for match in filesystem.glob(path))
        else:
            files = sorted(glob.glob(pattern))
        if files:
            return pattern, files
    return None, []


def unique_keys(files: list[str], excluded: pl.DataFrame | None = None) -> pl.DataFrame:
    """The unique registry keys of the peptides in ``files``, without the rows ``excluded`` lists.

    Args:
        files: The set's Parquet files.
        excluded: Rows to leave out, ``corpus_file`` (a file name or path) and ``row`` (its position in that file).

    Returns:
        pl.DataFrame: One column, ``peptide``, unique and non-empty.

    Raises:
        ValueError: If a file has no sequence column.
    """
    schema = pl.scan_parquet(files[0]).collect_schema().names()
    column = next((c for c in SEQUENCE_COLUMNS if c in schema), None)
    if column is None:
        raise ValueError(f"{files[0]} has none of the columns {SEQUENCE_COLUMNS}")
    by_name = None
    if excluded is not None:
        by_name = excluded.select(
            pl.col("corpus_file").map_elements(os.path.basename, return_dtype=pl.String).alias("name"), pl.col("row").cast(pl.UInt32)
        )
    per_file = []
    for f in files:
        rows = pl.scan_parquet(f).select(pl.col(column).cast(pl.String).alias("sequence"))
        if by_name is not None:
            dropped = by_name.filter(pl.col("name") == os.path.basename(f)).select("row").lazy()
            rows = rows.with_row_index("row").join(dropped, on="row", how="anti").select("sequence")
        per_file.append(rows.unique())
    sequences = pl.concat(per_file).unique().collect()
    return sequences.select(registry_key(pl.col("sequence")).alias("peptide")).unique().filter(pl.col("peptide") != "")


def parse_exclusions(raw: list[str], names: set[str]) -> dict[str, pl.DataFrame]:
    """Read ``NAME=LIST[|LIST...]`` into each set's excluded rows.

    Args:
        raw: The ``--exclude`` values.
        names: The sets' names.

    Returns:
        dict[str, pl.DataFrame]: Per set, the ``corpus_file`` and ``row`` of the rows to leave out.

    Raises:
        typer.BadParameter: If an exclusion names no set.
    """
    exclusions: dict[str, pl.DataFrame] = {}
    for entry in raw:
        name, lists = entry.split("=", 1)
        if name not in names:
            raise typer.BadParameter(f"--exclude {entry!r}: no set is named {name!r}")
        frames = [read_list(location) for location in lists.split("|")]
        exclusions[name] = pl.concat(frames).unique()
        logger.info(f"{name}: {exclusions[name].height:,d} rows left out, from {lists}")
    return exclusions


def read_list(location: str) -> pl.DataFrame:
    """An exclusion list's ``corpus_file`` and ``row``, local or remote."""
    with fsspec.open(location, "rb") as handle:
        return pl.read_parquet(handle, columns=["corpus_file", "row"])


def disagrees(expected: str) -> pl.Expr:
    """Whether a peptide's registry label disagrees with what its set expects."""
    if expected == "benchmark":
        return pl.col("label") == "train"
    return pl.col("label") != expected


@app.command()
def check(
    registry: str = typer.Option(..., "--registry", help="hf://datasets/<repo>@<revision>/<file>, s3:// or local path."),
    sets: list[str] = typer.Option(..., "--set", help="NAME=EXPECTED=GLOB[|GLOB...], may be repeated."),
    output_dir: str = typer.Option("registry_agreement", "--output-dir", help="Where to write the report."),
    exclude: list[str] = typer.Option(
        [], "--exclude", help="NAME=LIST[|LIST...]: rows of set NAME to leave out, lists of corpus_file and row. May be repeated."
    ),
) -> None:
    """Report how the sets' peptides are labelled in the registry."""
    parsed = [parse_set(raw) for raw in sets]
    exclusions = parse_exclusions(exclude, {name for name, _, _ in parsed})
    registry_file = fetch_registry(registry, S3FileHandler(verbose=False))
    logger.info(f"Registry {registry}: revision {registry_file.revision}, sha256 {registry_file.sha256}")
    labels = pl.read_parquet(registry_file.path, columns=["peptide", "split"]).rename({"split": "label"})
    logger.info(f"Registry labels: {dict(labels.group_by('label').len().iter_rows())}")
    unknown = set(labels["label"].unique().to_list()) - set(SPLITS)
    if unknown:
        raise typer.BadParameter(f"the registry has splits other than {SPLITS}: {sorted(unknown)}", param_hint="--registry")

    reports: list[SetReport] = []
    keys_by_block: dict[str, set[str]] = {}
    keys_by_set: dict[str, set[str]] = {}
    for name, expected, patterns in parsed:
        start = time.perf_counter()
        report = SetReport(name=name, expected=expected)
        pattern, files = find_files(patterns)
        report.pattern, report.files = pattern, len(files)
        if not files:
            logger.warning(f"{name}: no files match {patterns}")
            reports.append(report)
            continue

        keys = unique_keys(files, exclusions.get(name))
        labelled = keys.join(labels, on="peptide", how="left").with_columns(pl.col("label").fill_null("unregistered"))
        report.peptides = len(keys)
        report.labels = {label: labelled.filter(pl.col("label") == label).height for label in LABELS}
        wrong = labelled.filter(disagrees(expected))
        report.disagreeing = wrong.height
        report.examples = {str(label): sorted(group["peptide"].to_list())[:NUM_EXAMPLES] for (label,), group in wrong.group_by("label")}
        report.seconds = round(time.perf_counter() - start, 1)
        block = "benchmark" if expected == "benchmark" else f"{name.split('_')[0]}:{expected}"
        keys_by_block.setdefault(block, set()).update(keys["peptide"].to_list())
        if expected != "train":
            keys_by_set[name] = set(keys["peptide"].to_list())
        logger.info(
            f"{name} ({expected}, {len(files)} files via {pattern}): {report.peptides:,d} peptides, labels {report.labels}, "
            f"{report.disagreeing:,d} disagree, e.g. {report.examples} ({report.seconds}s)"
        )
        reports.append(report)

    train_blocks = sorted(block for block in keys_by_block if block.endswith(":train"))
    for report in reports:
        if report.name in keys_by_set:
            shared = {block: keys_by_set[report.name] & keys_by_block[block] for block in train_blocks}
            report.train_overlaps = {block: len(keys) for block, keys in shared.items()}
            report.train_overlap_examples = sorted(set().union(*shared.values()))[:NUM_EXAMPLES] if shared else []
            logger.info(f"{report.name}: shared with {report.train_overlaps}")
    blocks = {block: len(keys) for block, keys in keys_by_block.items()}
    overlaps = {f"{a}&{b}": len(keys_by_block[a] & keys_by_block[b]) for a, b in combinations(sorted(keys_by_block), 2)}
    missing = [report.name for report in reports if report.files == 0]
    summary = {
        "registry": registry,
        "registry_revision": registry_file.revision,
        "registry_sha256": registry_file.sha256,
        "agree": all(report.disagreeing == 0 and not any(report.train_overlaps.values()) for report in reports) and not missing,
        "missing_sets": missing,
        "block_peptides": blocks,
        "block_overlaps": overlaps,
        "sets": [asdict(report) for report in reports],
    }

    os.makedirs(output_dir, exist_ok=True)
    json_path = Path(output_dir) / "registry_agreement.json"
    csv_path = Path(output_dir) / "registry_agreement.csv"
    json_path.write_text(json.dumps(summary, indent=2))
    pl.DataFrame(
        [
            {
                "name": r.name,
                "expected": r.expected,
                "files": r.files,
                "peptides": r.peptides,
                **{label: r.labels.get(label, 0) for label in LABELS},
                "disagreeing": r.disagreeing,
                **{f"shared_with_{block}": r.train_overlaps.get(block) for block in train_blocks},
            }
            for r in reports
        ]
    ).write_csv(csv_path)

    s3 = S3FileHandler(verbose=False)
    for path in (json_path, csv_path):
        destination = S3FileHandler.convert_to_s3_output(str(path))
        if destination != str(path):
            s3.upload(str(path), destination)
            logger.info(f"Uploaded {path} to {destination}")

    logger.info(f"Block peptides: {blocks}")
    logger.info(f"Block overlaps: {overlaps}")
    logger.info(f"Missing sets: {missing}")
    overview = json.dumps({k: v for k, v in summary.items() if k != "sets"})
    logger.info(f"SUMMARY {overview}")
    for report in reports:
        logger.info(f"SET {json.dumps(asdict(report))}")
    logger.info("AGREE" if summary["agree"] else "DISAGREE")
    if not summary["agree"]:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()

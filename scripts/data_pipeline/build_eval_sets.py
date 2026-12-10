r"""The retrain's evaluation sets: cleaned validation groups refilled to a fixed size, and the new test groups.

**Validation**, one file per group, ``validation/<group>_valid.parquet``, the files ``dataset.valid_path`` names:

- **A source group** (a file ``<group>_valid.parquet`` of ``--subsets``, the validation subsets so far, with
  ``--full GROUP=GLOB``, that source's full validation split) keeps its subset rows without a dropped flag whose peptide the registry still
  labels validation, then is refilled to ``--size`` with
  rows of the full split that the subset doesn't hold, have no dropped flag, and are validation peptides in the
  registry, in a seeded order.
- **modifications**, ``--size`` rows sampled evenly across the modification tokens of the residue set, from the
  spectra the stratification moved to validation (``--moved-validation``, without the rows the training exclusion
  lists ``--exclude`` leave out) and every kept row of the full validation splits. A row counts for the rarest token
  its label carries, at most ``--cap`` rows per precursor, and a rare token keeps all its rows. The full splits' rows
  stay in their source groups' candidates too. Needs ``--residues``.

A precursor is the label as the model reads it, each spelling read with the remapping, plus the charge, so two
spellings of one peptidoform share the cap.

With ``--keys``, each spectrum is in one evaluation set at most, and once in it. A spectrum is the cosine spectrum
key of ``--identity`` where it has one, else the USI, among rows with a precursor charge (the trainer and the predictor
drop the others). A spectrum with several labels leaves every set. One with one label stays in the first set that
holds it, at its first row: the validation source groups in order, then ``modifications``, and the test sets in the
order ``--test`` names them, so name the largest last. The validation ``modifications`` group never samples a row a
source group took.

No peptide (the registry key: modifications stripped, I read as L) takes more than ``--max-peptide-share`` of a
written group: a source group's subset rows over that share leave first, and the refill and the samples stop taking a
peptide at it. A group smaller than ``--size`` is then trimmed until the share holds for the rows it has.

The dropped flags (``eval_flags``) are the label errors, the calibration standards, copies of a spectrum within the
set, spectra a training row shares with the same label (``in_training_v3``), and labels that don't fit their
precursor at 20 ppm at isotopes 0 to 2 (``precursor_unfit``). With ``--residues``, that last rule also applies to
the moved rows and, given ``--test-files``, to each test set's rows, whose pinned flags predate it. ``--drop`` (a list of
``corpus_file, row``, or ``file, row``) removes more rows, such as the S12 evaluation rows and the spiked-in standards
found under another label.

**Test**, under ``test/``:

- each test set ``--test NAME=FLAGS`` (its flag file) gets ``test/<name>/exclude_rows.parquet``: the rows with a
  dropped flag, plus its rows in ``--drop``. The test files themselves stay as they are. With its files
  (``--test-files NAME=GLOB``) and ``--residues``, the rows whose label doesn't fit the precursor are added, and with
  ``--isobaric`` and ``--compomics-only`` the rows whose label carries an S5 or S10 token, its spellings read with the
  remapping: the pinned test flags predate both rules,
- ``moved_test.parquet``: the spectra the stratification moved to test, without the excluded rows, at most ``--cap``
  per precursor. They are in no test file, so this file is a test set of its own,
- ``modifications_test.parquet``, the test counterpart of the validation group: ``--size`` rows sampled evenly across
  the modification tokens of the residue set, from every test set's kept rows and ``moved_test``. A row counts for
  the rarest token its label carries, at most ``--cap`` rows per precursor, and a rare token keeps all its rows. Its
  rows stay in their own test sets too, it is a view for per-modification results. ``test/provenance.parquet``
  names each row's source (``corpus_file, row``) and token. Needs ``--residues``,
- ``test_calibration.parquet``: the calibration standards' own test group (``--calibration-test``), as it is.

Also writes ``validation/provenance.parquet`` (each validation row's group, origin and source ``corpus_file, row``)
and ``summary.json``. With ``--keys`` (the ``spectrum_keys`` step's output), each written file gets the spectrum keys
of its rows' sources under ``keys/<set>/``, keyed by the file and its own row numbers, as the checks read them
(``valid_<group>``, ``test_moved`` and ``test_modifications``). With ``--identity`` (the ``spectrum_identity`` step's
``spectra.parquet``), the written rows whose source has a cosine spectrum key get it in ``identity.parquet``.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa

from instanovo.utils.peptide_registry import registry_key
from instanovo.utils.residues import ResidueSet
from scripts.data_pipeline import storage
from scripts.data_pipeline.eval_flags import load_residue_set, token_flag, unfit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("build_eval_sets")

LABEL_FLAGS = ["spike_in", "outside_pool", "maxquant_other", "label_conflict", "precursor_mass", "isobaric", "compomics_only"]
DROPPED = [*LABEL_FLAGS, "procal", "valid_copy", "in_training_v3", "precursor_unfit"]
SIGNATURE = ["experiment_name", "scan", "precursor_mz", "precursor_charge", "sequence"]
MODIFICATIONS = "modifications"
# A label that spells a modification: a UNIMOD name in brackets, or a mass delta in parentheses.
MODIFIED = r"[\[(]"
TEST_COLUMNS = ["sequence", "precursor_mz", "precursor_charge"]
ADDED = ["corpus_file", "row", "moved_to", "moved_token"]


def signature(frame: pl.DataFrame) -> pl.Expr:
    """A hash of the columns that name one spectrum and its label, to find a subset row in its full split."""
    present = [pl.col(c).cast(pl.String) for c in SIGNATURE if c in frame.columns]
    return pl.concat_str(present, separator="|", ignore_nulls=True).hash(seed=0)


def seeded_order(seed: int) -> pl.Expr:
    """A reproducible order of rows that doesn't depend on how they were read."""
    return pl.struct("corpus_file", "row").hash(seed=seed)


def first_per_peptide(limit: int) -> pl.Expr:
    """True for the first ``limit`` rows of each ``peptide``, in the frame's order."""
    return pl.int_range(pl.len()).over("peptide") < limit


def peptide_limited(rows: pl.DataFrame, limit: int, seed: int) -> pl.DataFrame:
    """At most ``limit`` rows per peptide (the registry key of ``sequence``), the first in a seeded order."""
    if rows.is_empty():
        return rows
    with_peptide = rows if "peptide" in rows.columns else rows.with_columns(registry_key(pl.col("sequence").cast(pl.String)).alias("peptide"))
    ordered = with_peptide.sort(seeded_order(seed))
    return ordered.filter(first_per_peptide(limit))


def within_share(rows: pl.DataFrame, share: float, seed: int) -> pl.DataFrame:
    """The rows, with no peptide above ``share`` of them: the last rows of a peptide in a seeded order leave.

    Taking rows out lowers the total and with it the limit, so it repeats until the share holds. The rows keep their
    order.
    """
    if rows.is_empty():
        return rows
    added = "peptide" not in rows.columns
    frame = rows.with_row_index("position")
    if added:
        frame = frame.with_columns(registry_key(pl.col("sequence").cast(pl.String)).alias("peptide"))
    frame = frame.sort(seeded_order(seed))
    while True:
        kept = frame.filter(first_per_peptide(max(int(share * frame.height), 1)))
        if kept.height == frame.height:
            break
        frame = kept
    frame = frame.sort("position").drop("position")
    return frame.drop("peptide") if added else frame


def read_rows(location: str) -> pl.DataFrame:
    """A list of rows, ``corpus_file, row``, from a file that names them so or as ``file, row``."""
    column = "corpus_file" if "corpus_file" in storage.read_parquet_schema(location) else "file"
    return storage.read_parquet(location, columns=[column, "row"]).select(pl.col(column).alias("corpus_file"), pl.col("row").cast(pl.UInt32))


def dropped(flags: pl.DataFrame) -> pl.DataFrame:
    """The ``corpus_file, row`` of the flagged rows that leave an evaluation set."""
    hit = pl.col("flags").list.set_intersection(DROPPED).list.len() > 0
    return flags.filter(hit).select("corpus_file", pl.col("row").cast(pl.UInt32))


def read_light(paths: list[str]) -> pl.DataFrame:
    """Every row of the files: ``corpus_file``, ``row``, the signature, the label and its registry key."""
    parts = []
    for path in paths:
        columns = [c for c in SIGNATURE if c in storage.read_parquet_schema(path)]
        frame = storage.read_parquet(path, columns=columns).with_row_index("row").with_columns(pl.col("row").cast(pl.UInt32))
        parts.append(
            frame.select(
                pl.lit(path).alias("corpus_file"),
                "row",
                signature(frame).alias("signature"),
                pl.col("sequence").cast(pl.String),
                registry_key(pl.col("sequence").cast(pl.String)).alias("peptide"),
                pl.col("precursor_charge").cast(pl.Int64).alias("charge"),
            )
        )
    return pl.concat(parts)


def memory() -> str:
    """This process's resident memory and Arrow's allocations, for the log."""
    status = Path("/proc/self/status")
    rss = (
        next((line.split(":", 1)[1].strip() for line in status.read_text().splitlines() if line.startswith("VmRSS")), "?") if status.exists() else "?"
    )
    return f"rss {rss}, arrow {pa.total_allocated_bytes() / 2**30:.1f} GiB"


def take_file(job: tuple[str, list[int]]) -> pl.DataFrame:
    """The given rows of one file with every column, plus ``corpus_file`` and ``row``."""
    path, rows = job
    return storage.take_rows(path, rows).with_columns(pl.lit(path).alias("corpus_file"))


def take(selected: pl.DataFrame, workers: int = 4) -> pl.DataFrame:
    """The selected ``corpus_file, row`` with every column of their files.

    Each file is read in a process of its own, which hands its memory back when it ends: reading a sample spread over
    a hundred large files in one process ran out of memory.
    """
    if selected.is_empty():
        return selected.select("corpus_file", "row")
    jobs = [(str(path), group["row"].to_list()) for (path,), group in selected.group_by("corpus_file", maintain_order=True)]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=context, max_tasks_per_child=1) as pool:
        parts = list(pool.map(take_file, jobs))
    frame = pl.concat(parts, how="diagonal_relaxed")
    return selected.select("corpus_file", "row").join(frame, on=["corpus_file", "row"], how="left")


def read_labels(sequences: pl.Series, residues: ResidueSet | None) -> pl.DataFrame:
    """Per distinct label: ``peptidoform``, its tokens as the model reads them, and ``tokens``, its modification tokens.

    Each spelling is read with the remapping, as training reads it. Without a residue set, the label as written is the
    peptidoform and it has no tokens.
    """
    distinct = sequences.cast(pl.String).unique().drop_nulls().sort()
    if residues is None:
        return pl.DataFrame({"sequence": distinct, "peptidoform": distinct.str.strip_chars(), "tokens": [[] for _ in range(len(distinct))]})
    remap, known = residues.residue_remapping, set(residues.residue_masses)
    forms, tokens = [], []
    for label in distinct.to_list():
        read = [remap.get(t, t) for t in residues.tokenize(label)]
        forms.append("|".join(read))
        tokens.append(sorted({t for t in read if "[" in t and t in known}))
    return pl.DataFrame(
        {"sequence": distinct, "peptidoform": forms, "tokens": tokens},
        schema={"sequence": pl.String, "peptidoform": pl.String, "tokens": pl.List(pl.String)},
    )


def capped(rows: pl.DataFrame, cap: int, seed: int, residues: ResidueSet | None = None) -> pl.DataFrame:
    """At most ``cap`` rows per precursor (the label as the model reads it, and the charge), the first in a seeded order."""
    if rows.is_empty():
        return rows
    labels = read_labels(rows["sequence"], residues).select("sequence", "peptidoform")
    keyed = rows.with_columns(pl.col("sequence").cast(pl.String)).join(labels, on="sequence", how="left", maintain_order="left")
    order = seeded_order(seed).rank("ordinal").over("peptidoform", "precursor_charge")
    return keyed.filter(order <= cap).drop("peptidoform")


def per_token_sample(rows: pl.DataFrame, size: int, seed: int, token: str = "moved_token") -> pl.DataFrame:
    """``size`` rows spread evenly across ``token``: round by round, one more row of every token that has one."""
    ranked = rows.with_columns(seeded_order(seed).rank("ordinal").over(token).alias("turn"), seeded_order(seed + 1).alias("tie"))
    return ranked.sort("turn", "tie").head(size).drop("turn", "tie")


def rarest_token(rows: pl.DataFrame, residues: ResidueSet) -> pl.DataFrame:
    """The rows whose label carries a modification token, each with the rarest one (fewest rows here) as ``token``.

    Works per distinct label, so the rows themselves are only filtered and joined.
    """
    modified = rows.filter(pl.col("sequence").str.contains(MODIFIED))
    per_label = modified.group_by("sequence").len("label_rows")
    tokens = read_labels(per_label["sequence"], residues).select("sequence", "tokens")
    carried = per_label.join(tokens, on="sequence").explode("tokens").drop_nulls("tokens")
    token_rows = carried.group_by("tokens").agg(pl.col("label_rows").sum().alias("token_rows"))
    rarest = (
        carried.join(token_rows, on="tokens")
        .sort("token_rows", "tokens", "sequence")
        .unique("sequence", keep="first", maintain_order=True)
        .select("sequence", pl.col("tokens").alias("token"))
    )
    return modified.join(rarest, on="sequence", how="inner")


def spectrum_key(keys: pl.DataFrame, identity: pl.DataFrame | None) -> pl.DataFrame:
    """``name, row, key, label``: each row's spectrum as hashes, null for a row without a charge or a key.

    ``keys`` holds ``name, row, usi, label_key, precursor_charge``, ``identity`` ``name, row, spectrum``.
    """
    passed = [c for c in ("corpus_file", "set") if c in keys.columns]
    frame = keys.select(*passed, "name", pl.col("row").cast(pl.UInt32), "usi", "label_key", "precursor_charge")
    frame = (
        frame.join(identity, on=["name", "row"], how="left")
        if identity is not None
        else frame.with_columns(pl.lit(None, pl.String).alias("spectrum"))
    )
    spectrum = pl.when(pl.col("precursor_charge").fill_null(0) > 0).then(pl.coalesce("spectrum", "usi"))
    return frame.select(
        *passed,
        "name",
        "row",
        pl.when(spectrum.is_not_null()).then(spectrum.hash(seed=0)).alias("key"),
        pl.col("label_key").hash(seed=0).alias("label"),
    )


def repeated_spectra(rows: pl.DataFrame) -> pl.DataFrame:
    """The rows that repeat a spectrum, from ``rows`` in priority order with ``key`` and ``label``.

    Every row of a spectrum with several labels, and of one with one label every row but the first.
    """
    frame = rows.with_row_index("order").filter(pl.col("key").is_not_null())
    several = pl.col("label").n_unique().over("key") > 1
    first = pl.col("order") == pl.col("order").min().over("key")
    return frame.filter(several | ~first).drop("order")


def without_repeats(
    groups: list[tuple[str, pl.DataFrame, dict[str, Any]]], keys_root: str | None, identity: pl.DataFrame | None
) -> list[tuple[str, pl.DataFrame, dict[str, Any]]]:
    """The validation groups without the rows that repeat a spectrum of an earlier row, the groups in order.

    Each group's counts get ``repeated_spectra``. Without the spectrum keys the groups stay as they are.
    """
    if not keys_root or not groups:
        return groups
    ordered = pl.concat(
        [selection.select("corpus_file", pl.col("row").cast(pl.UInt32), pl.lit(group).alias("set")) for group, selection, _ in groups]
    )
    ordered = ordered.with_columns(pl.col("corpus_file").str.split("/").list.last().alias("name"))
    keyed = spectrum_key(source_keys(keys_root, ordered).drop("corpus_file", strict=False), identity)
    repeats = repeated_spectra(ordered.join(keyed, on=["name", "row"], how="left", maintain_order="left"))
    kept = []
    for group, selection, counts in groups:
        gone = repeats.filter(pl.col("set") == group).select("corpus_file", "row")
        remaining = selection.join(gone, on=["corpus_file", "row"], how="anti", maintain_order="left")
        updated = {**counts, "repeated_spectra": gone.height}
        if "rows" in counts:
            updated["rows"] = remaining.height
        kept.append((group, remaining, updated))
    return kept


def source_group(group: str, subset: str, full: list[str], flags: pl.DataFrame, drop: pl.DataFrame, validation: set[str], args: Any) -> tuple:
    """One source group's rows: the subset's kept rows and the refill, with counts, and the full split's kept rows."""
    subset_rows = read_light([subset])
    leave = pl.concat([dropped(flags), drop]).unique()
    kept = subset_rows.join(leave, on=["corpus_file", "row"], how="anti")
    not_validation = kept.filter(~pl.col("peptide").is_in(sorted(validation))).height
    kept = kept.filter(pl.col("peptide").is_in(sorted(validation)))
    eligible = read_light(full).join(leave, on=["corpus_file", "row"], how="anti").filter(pl.col("peptide").is_in(sorted(validation)))
    candidates = eligible.join(subset_rows.select("signature"), on="signature", how="anti")
    # The subset's rows first, in their order, then the candidates in a seeded order, each peptide up to its limit.
    limit = max(int(args.max_peptide_share * args.size), 1)
    ordered = pl.concat(
        [kept.with_columns(pl.lit("subset").alias("origin")), candidates.sort(seeded_order(args.seed)).with_columns(pl.lit("refill").alias("origin"))]
    )
    allowed = ordered.filter(first_per_peptide(limit))
    kept_allowed = allowed.filter(pl.col("origin") == "subset")
    need = max(args.size - kept_allowed.height, 0)
    refill = allowed.filter(pl.col("origin") == "refill").head(need)
    selection = within_share(pl.concat([kept_allowed, refill]), args.max_peptide_share, args.seed)
    counts = {
        "subset_rows": subset_rows.height,
        "dropped": subset_rows.height - kept.height - not_validation,
        "no_longer_validation": not_validation,
        "over_peptide_share": kept.height - kept_allowed.height,
        "candidates": candidates.height,
        "refilled": refill.height,
        "rows": selection.height,
    }
    if refill.height < need:
        logger.warning(f"{group}: only {refill.height:,} refill rows for {need:,} needed")
    modified = eligible.filter(pl.col("sequence").str.contains(MODIFIED))
    return (
        selection.select("corpus_file", "row", "origin"),
        counts,
        modified.select("corpus_file", "row", "sequence", pl.col("charge").alias("precursor_charge")),
    )


def source_keys(keys_root: str, sources: pl.DataFrame) -> pl.DataFrame:
    """The spectrum keys of the given source rows, from every set under ``keys/``, matched by file name and row."""
    wanted = sources.select(pl.col("corpus_file").str.split("/").list.last().alias("name"), pl.col("row").cast(pl.UInt32)).unique()
    parts = []
    for part in storage.glob(storage.join(keys_root, "keys", "*", "*.parquet")):
        frame = storage.read_parquet(part).with_columns(pl.col("corpus_file").str.split("/").list.last().alias("name"), pl.col("row").cast(pl.UInt32))
        parts.append(frame.join(wanted, on=["name", "row"], how="semi"))
    return pl.concat(parts, how="diagonal_relaxed").unique(["name", "row"]) if parts else pl.DataFrame()


def write_keys(keys: pl.DataFrame, sources: pl.DataFrame, written: str, location: str) -> int:
    """Keys for a written file: its row ``i`` takes the key of source row ``i``. Returns the rows without a key."""
    order = sources.select(pl.col("corpus_file").str.split("/").list.last().alias("name"), pl.col("row").cast(pl.UInt32)).with_row_index("new_row")
    joined = order.join(keys.drop("corpus_file"), on=["name", "row"], how="left") if keys.height else order
    out = joined.drop("name", "row").rename({"new_row": "row"}).with_columns(pl.lit(written).alias("corpus_file"), pl.col("row").cast(pl.UInt32))
    storage.write_parquet(out.select("corpus_file", "row", pl.exclude("corpus_file", "row")), storage.join(location, "0000.parquet"))
    return int(out["usi"].null_count()) if "usi" in out.columns else out.height


def read_test(pattern: str | None) -> pl.DataFrame:
    """A test set's rows: ``corpus_file, row`` and the label and precursor columns (none without files)."""
    schema = {"corpus_file": pl.String, "row": pl.UInt32, "sequence": pl.String, "precursor_mz": pl.Float64, "precursor_charge": pl.Int64}
    parts = [pl.DataFrame(schema=schema)]
    for path in storage.glob(pattern) if pattern else []:
        frame = storage.read_parquet(path, columns=TEST_COLUMNS).with_row_index("row")
        parts.append(
            frame.select(pl.lit(path).alias("corpus_file"), pl.col("row").cast(pl.UInt32), *[pl.col(c).cast(schema[c]) for c in TEST_COLUMNS])
        )
    return pl.concat(parts)


def by_name(frame: pl.DataFrame) -> pl.DataFrame:
    """``corpus_file, row`` as file name and row, so lists that spell one file's path differently match."""
    return frame.select(pl.col("corpus_file").str.split("/").list.last().alias("name"), pl.col("row").cast(pl.UInt32))


def main(argv: list[str] | None = None) -> None:
    """Write the validation groups, the test exclusion lists and the new test groups."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subsets", required=True, help="glob of the validation subsets, <group>_valid.parquet")
    parser.add_argument("--full", action="append", required=True, help="GROUP=GLOB of the group's full validation split")
    parser.add_argument("--flags", required=True, help="eval_flags.parquet of the validation subsets and full splits")
    parser.add_argument("--registry", required=True, help="the build's registry")
    parser.add_argument("--moved-validation", required=True)
    parser.add_argument("--moved-test", required=True)
    parser.add_argument("--exclude", action="append", required=True, help="training exclusion lists the moved rows obey")
    parser.add_argument("--drop", action="append", default=[], help="more evaluation rows to leave out (corpus_file, row)")
    parser.add_argument("--test", action="append", default=[], help="NAME=FLAGS of a test set and its flag file")
    parser.add_argument("--test-files", action="append", default=[], help="NAME=GLOB of a test set's files, for the precursor fit")
    parser.add_argument("--residues", default=None, help="the residue set labels are read with, for the precursor fit")
    parser.add_argument("--remapping", default=None)
    parser.add_argument("--isobaric", default=None, help="the S5 flag file, whose tokens leave the test sets")
    parser.add_argument("--compomics-only", default=None, help="the S10 flag file, whose tokens leave the test sets")
    parser.add_argument("--calibration-test", required=True)
    parser.add_argument("--size", type=int, default=20_000)
    parser.add_argument("--cap", type=int, default=100)
    parser.add_argument("--max-peptide-share", type=float, default=0.01, help="the largest share of a group one peptide may take")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keys", default=None, help="the spectrum_keys step's output, to key the written files")
    parser.add_argument("--identity", default=None, help="spectra.parquet of the spectrum_identity step")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    written: list[tuple[str, str, pl.DataFrame]] = []

    flags = storage.read_parquet(args.flags).with_columns(pl.col("row").cast(pl.UInt32))
    drop = pl.concat([read_rows(d) for d in args.drop]) if args.drop else pl.DataFrame(schema={"corpus_file": pl.String, "row": pl.UInt32})
    registry = storage.read_parquet(args.registry, columns=["peptide", "split"])
    validation = set(registry.filter(pl.col("split") == "validation")["peptide"].to_list())
    full = {g: storage.glob(p) for g, p in (raw.split("=", 1) for raw in args.full)}
    summary: dict[str, Any] = {
        "size": args.size,
        "cap": args.cap,
        "max_peptide_share": args.max_peptide_share,
        "seed": args.seed,
        "dropped_flags": DROPPED,
        "validation": {},
        "test": {},
    }
    limit = max(int(args.max_peptide_share * args.size), 1)
    identity = (
        storage.read_parquet(args.identity, columns=["corpus_file", "row", "spectrum"])
        .select(pl.col("corpus_file").str.split("/").list.last().alias("name"), pl.col("row").cast(pl.UInt32), "spectrum")
        .unique(["name", "row"])
        if args.identity
        else None
    )
    provenance = []
    pool = []
    groups: list[tuple[str, pl.DataFrame, dict[str, Any]]] = []

    for subset in storage.glob(args.subsets):
        group = storage.file_name(subset).removesuffix("_valid.parquet")
        if group not in full:
            raise ValueError(f"{subset}: no --full split for group {group}")
        selection, counts, modified = source_group(group, subset, full[group], flags, drop, validation, args)
        pool.append(modified.with_columns(pl.lit("full").alias("origin")))
        groups.append((group, selection, counts))

    excluded = pl.concat(
        [storage.read_parquet(e, columns=["corpus_file", "row"]).with_columns(pl.col("row").cast(pl.UInt32)) for e in args.exclude]
    ).unique()
    residues = load_residue_set(args.residues, args.remapping) if args.residues else None

    def fitting(frame: pl.DataFrame) -> pl.DataFrame:
        """The rows whose label fits the precursor, all rows without a residue set."""
        return frame.filter(~unfit(frame, residues)) if residues is not None and frame.height else frame

    moved = storage.read_parquet(args.moved_validation).join(excluded, on=["corpus_file", "row"], how="anti")
    moved_fitting = fitting(moved)
    available: dict[str, int] = {}
    if residues is None:
        logger.warning("no --residues: the validation modifications group needs the residue set, it is not written")
    else:
        moved_pool = moved_fitting.select(
            "corpus_file", "row", pl.col("sequence").cast(pl.String), pl.col("precursor_charge").cast(pl.Int64), pl.lit("moved").alias("origin")
        )
        taken = pl.concat([selection.select("corpus_file", "row") for _, selection, _ in groups])
        candidates = rarest_token(pl.concat([moved_pool, *pool]), residues).join(taken, on=["corpus_file", "row"], how="anti")
        del pool
        available = dict(candidates.group_by("token").len().sort("token").iter_rows())
        pool_rows = peptide_limited(capped(candidates, args.cap, args.seed, residues), limit, args.seed)
        sample = within_share(per_token_sample(pool_rows, args.size, args.seed, token="token"), args.max_peptide_share, args.seed)
        groups.append((MODIFICATIONS, sample, {}))
    groups = without_repeats(groups, args.keys, identity)
    for group, selection, counts in groups:
        if group == MODIFICATIONS:
            continue
        rows = take(selection)
        location = storage.join(args.output, "validation", f"{group}_valid.parquet")
        storage.write_parquet(rows.drop(["corpus_file", "row"]), location)
        written.append((f"valid_{group}", location, selection.select("corpus_file", "row")))
        provenance.append(selection.with_columns(pl.lit(group).alias("group")))
        summary["validation"][group] = counts
        logger.info(f"{group}: {counts} ({memory()})")
    if residues is not None:
        sample, repeats = next((selection, counts.get("repeated_spectra", 0)) for group, selection, counts in groups if group == MODIFICATIONS)
        keys = ["corpus_file", "row"]
        from_moved = moved_fitting.join(sample.filter(pl.col("origin") == "moved").select(keys), on=keys, how="semi")
        from_full = take(sample.filter(pl.col("origin") == "full").select(keys))
        found = pl.concat([from_moved.drop([c for c in ADDED if c not in keys]), from_full], how="diagonal_relaxed")
        rows = sample.select(keys).join(found, on=keys, how="left", maintain_order="left")
        location = storage.join(args.output, "validation", f"{MODIFICATIONS}_valid.parquet")
        storage.write_parquet(rows.drop(keys), location)
        written.append((f"valid_{MODIFICATIONS}", location, sample.select(keys)))
        provenance.append(sample.select(*keys, "origin", "token", pl.lit(MODIFICATIONS).alias("group")))
        model_tokens = sorted(t for t in residues.residue_masses if "[" in t)
        summary["validation"][MODIFICATIONS] = {
            "rows": sample.height,
            "repeated_spectra": repeats,
            "moved_unfit_left_out": moved.height - moved_fitting.height,
            "tokens": sample["token"].n_unique(),
            "rows_per_token": dict(sample.group_by("token").len().sort("token").iter_rows()),
            "rows_per_origin": dict(sample.group_by("origin").len().sort("origin").iter_rows()),
            "candidates_per_token": available,
            "tokens_without_validation_rows": [t for t in model_tokens if t not in available],
        }
        logger.info(f"{MODIFICATIONS}: {sample.height:,} rows over {sample['token'].n_unique()} tokens ({memory()})")
    storage.write_parquet(pl.concat(provenance, how="diagonal_relaxed"), storage.join(args.output, "validation", "provenance.parquet"))

    moved_test = storage.read_parquet(args.moved_test).join(excluded, on=["corpus_file", "row"], how="anti")
    moved_test_fitting = fitting(moved_test)
    unfit_moved_test = moved_test.height - moved_test_fitting.height
    moved_test = within_share(capped(moved_test_fitting, args.cap, args.seed, residues), args.max_peptide_share, args.seed)
    location = storage.join(args.output, "test", "moved_test.parquet")
    storage.write_parquet(moved_test.drop([c for c in ADDED if c in moved_test.columns]), location)
    written.append(("test_moved", location, moved_test.select("corpus_file", "row")))
    summary["test"]["test_moved"] = {
        "rows": moved_test.height,
        "unfit_left_out": unfit_moved_test,
        "tokens": moved_test["moved_token"].n_unique(),
    }
    calibration = storage.read_parquet(args.calibration_test)
    storage.write_parquet(calibration, storage.join(args.output, "test", "test_calibration.parquet"))
    summary["test"]["test_calibration"] = {"rows": calibration.height}

    test_files = dict(raw.split("=", 1) for raw in args.test_files)
    remapping = dict(residues.residue_remapping) if residues is not None else {}
    token_files = {"isobaric": args.isobaric, "compomics_only": args.compomics_only}
    pool = [moved_test.select("corpus_file", "row", pl.col("sequence").cast(pl.String), pl.col("precursor_charge").cast(pl.Int64))]
    test_pool: list[pl.DataFrame] = []
    test_lists: list[tuple[str, pl.DataFrame, dict[str, int]]] = []
    test_keys: list[pl.DataFrame] = []
    for raw in args.test:
        name, flag_file = raw.split("=", 1)
        test_flags = storage.read_parquet(flag_file).with_columns(pl.col("row").cast(pl.UInt32))
        files = test_flags["corpus_file"].unique()
        rows = read_test(test_files.get(name))
        set_counts: dict[str, int] = {"rows": test_flags.height}
        parts = [dropped(test_flags), drop.filter(pl.col("corpus_file").is_in(files.implode()))]
        if residues is not None and rows.height:
            unfit_rows = rows.filter(unfit(rows, residues)).select("corpus_file", "row")
            parts.append(unfit_rows)
            set_counts["unfit"] = unfit_rows.height
        for flag, token_file in token_files.items():
            if token_file and rows.height:
                flagged = token_flag(rows, token_file, remapping).select("corpus_file", "row")
                parts.append(flagged)
                set_counts[flag] = flagged.height
        leave = pl.concat(parts).unique()
        test_lists.append((name, leave, set_counts))
        if rows.height:
            modified = rows.filter(pl.col("sequence").str.contains(MODIFIED))
            kept = modified.with_columns(by_name(modified)).join(by_name(leave), on=["name", "row"], how="anti").drop("name")
            test_pool.append(kept.select("corpus_file", "row", "sequence", "precursor_charge"))
        if args.keys:
            keys = storage.read_parquet(
                storage.join(args.keys, "keys", name) + "/", columns=["corpus_file", "row", "usi", "label_key", "precursor_charge"]
            )
            keys = keys.with_columns(
                pl.col("corpus_file").str.split("/").list.last().alias("name"), pl.col("row").cast(pl.UInt32), pl.lit(name).alias("set")
            )
            test_keys.append(spectrum_key(keys.join(by_name(leave), on=["name", "row"], how="anti"), identity))
        del rows, test_flags, leave, parts

    # Each spectrum in one test set, once: the sets in the order --test names them.
    repeats = (
        repeated_spectra(pl.concat(test_keys))
        if test_keys
        else pl.DataFrame(schema={"set": pl.String, "corpus_file": pl.String, "name": pl.String, "row": pl.UInt32})
    )
    del test_keys
    for name, leave, set_counts in test_lists:
        repeated = repeats.filter(pl.col("set") == name).select("corpus_file", "row")
        leave = pl.concat([leave, repeated]).unique().sort("corpus_file", "row")
        storage.write_parquet(leave, storage.join(args.output, "test", name, "exclude_rows.parquet"))
        set_counts["repeated_spectra"] = repeated.height
        set_counts["excluded"] = leave.height
        summary["test"][name] = set_counts
        logger.info(f"{name}: {set_counts} ({memory()})")
    if test_pool:
        modified_rows = pl.concat(test_pool)
        pool.append(
            modified_rows.with_columns(by_name(modified_rows)).join(repeats.select("name", "row"), on=["name", "row"], how="anti").drop("name")
        )
    del test_pool, test_lists, repeats

    del flags, drop, excluded, registry, validation
    if residues is None:
        logger.warning("no --residues: the test modifications group needs the residue set, it is not written")
    else:
        candidates = rarest_token(pl.concat(pool), residues)
        del pool
        available = dict(candidates.group_by("token").len().sort("token").iter_rows())
        pool_rows = peptide_limited(capped(candidates, args.cap, args.seed, residues), limit, args.seed)
        balanced = within_share(per_token_sample(pool_rows, args.size, args.seed, token="token"), args.max_peptide_share, args.seed)
        del candidates
        logger.info(f"test {MODIFICATIONS}: {balanced.height:,} rows from {balanced['corpus_file'].n_unique():,} files ({memory()})")
        rows = take(balanced.select("corpus_file", "row"))
        location = storage.join(args.output, "test", f"{MODIFICATIONS}_test.parquet")
        storage.write_parquet(rows.drop(["corpus_file", "row"]), location)
        written.append((f"test_{MODIFICATIONS}", location, balanced.select("corpus_file", "row")))
        storage.write_parquet(balanced.select("corpus_file", "row", "token"), storage.join(args.output, "test", "provenance.parquet"))
        model_tokens = sorted(t for t in residues.residue_masses if "[" in t)
        summary["test"][f"test_{MODIFICATIONS}"] = {
            "rows": balanced.height,
            "tokens": balanced["token"].n_unique(),
            "rows_per_token": dict(balanced.group_by("token").len().sort("token").iter_rows()),
            "candidates_per_token": available,
            "tokens_without_test_rows": [t for t in model_tokens if t not in available],
        }
    if args.keys:
        keys = source_keys(args.keys, pl.concat([sources for _, _, sources in written]))
        summary["rows_without_key"] = {
            name: write_keys(keys, sources, location, storage.join(args.output, "keys", name)) for name, location, sources in written
        }
    if identity is not None:
        mapped = []
        for _, location, sources in written:
            order = sources.select(pl.col("corpus_file").str.split("/").list.last().alias("name"), pl.col("row").cast(pl.UInt32))
            order = order.with_row_index("new_row").join(identity, on=["name", "row"], how="inner")
            mapped.append(order.select(pl.lit(location).alias("corpus_file"), pl.col("new_row").cast(pl.UInt32).alias("row"), "spectrum"))
        identity_rows = pl.concat(mapped) if mapped else pl.DataFrame(schema={"corpus_file": pl.String, "row": pl.UInt32, "spectrum": pl.String})
        storage.write_parquet(identity_rows, storage.join(args.output, "identity.parquet"))
        summary["rows_with_spectrum_identity"] = identity_rows.height
    storage.write_json(summary, storage.join(args.output, "summary.json"))
    logger.info(summary)


if __name__ == "__main__":
    main()

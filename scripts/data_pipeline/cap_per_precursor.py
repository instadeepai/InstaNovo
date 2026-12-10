r"""Cap the training spectra per precursor (peptidoform and charge), on top of a base removal list.

Rows left after ``--base`` (one or more lists of ``corpus_file, row``, for example the removal list and the
deduplication list) are grouped by precursor, and the first ``N`` rows of each group in a seeded order are kept.

A precursor is the peptidoform as the model reads it plus the precursor charge: each sequence is tokenized with the
residue set (``--residues``) and the dataset's remapping (``--remapping``), as training does, so spellings of one
peptidoform (``[UNIMOD:1]-PEPK`` and ``[UNIMOD:1]PEPK``, or a remapped mass delta and its UNIMOD name) fall in one group.

Every spectrum of a precursor carries the same label, so a precursor's spectra differ only in how they were acquired.
``--stratify`` spreads the kept rows across the values of the given columns (for example the run, the instrument or the
fragmentation), coarsest column first:

- the first pick comes from one value of the first column, the next from another, and so on round the values, in a
  seeded random order of the values, a value with fewer rows drops out of the round once its rows are used,
- within a value, the picks spread across the values of the next column in the same way,
- within the finest value, rows are in seeded random order.

So a value with only a few rows in a precursor keeps all of them before a common value gets its second turn. A missing
value (a null, or a file without the column) is a value of its own. Without ``--stratify`` the order is a seeded random
order within each precursor.

Every precursor is capped, whatever modifications it carries. A cap removes repeated spectra, never a peptidoform: a
precursor with fewer rows than the cap keeps them all.

Every cap keeps a prefix of one order, so the rows of a smaller cap are a subset of those of a larger one.

For every ``--cap N``, writes ``<output>/cap<N>/exclude_train_rows.parquet`` (the base lists plus the rows over the
cap, with columns ``corpus_file, row``, recording the training files it was built on in its Parquet metadata, as
training checks) and ``<output>/cap<N>/summary.json``. ``<output>/summary.json`` counts precursors,
peptidoforms and backbones (modifications stripped, I as L), spectra per precursor, the values of each stratification
column.

Example:
    uv run python -m scripts.data_pipeline.cap_per_precursor --train '/data/train_*.parquet' --base s3://bucket/exclude.parquet \
        --cap 100 10 1 --stratify experiment_name --output s3://bucket/cap
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, cast

import polars as pl
import yaml

from instanovo.utils.residues import ResidueSet
from instanovo.utils.training_files import describe_files, fingerprint
from scripts.data_pipeline import storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("cap_per_precursor")

PRECURSOR = ["pep", "z"]
MISSING = "\x00missing"
REPO = Path(__file__).resolve().parents[2]


def load_residue_set(residues: str, remapping: str | None) -> ResidueSet:
    """The residue set training uses: masses from a residues config, remapping from a config.

    ``remapping`` is a config with a ``residue_remapping`` key (a dataset config) or a file that is the mapping itself.
    """
    masses = yaml.safe_load(storage.read_text(residues))["residues"]
    remap: dict[str, str] = {}
    if remapping:
        loaded = yaml.safe_load(storage.read_text(remapping)) or {}
        remap = loaded["residue_remapping"] if "residue_remapping" in loaded else loaded
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in remap.items()):
            raise ValueError(f"{remapping} has no residue_remapping key and isn't a mapping of spellings to tokens")
    return ResidueSet(residue_masses=masses, residue_remapping=remap)


def stratum_key(column: pl.Expr) -> pl.Expr:
    """A stratification value as a hash, with a missing value as a value of its own."""
    return column.cast(pl.String).fill_null(MISSING).hash(seed=0)


def read_rows(files: list[str], strata: list[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """One row per training row (file id, row, sequence hash, backbone hash, charge, strata) and the distinct sequences."""
    parts, sequences = [], []
    for file_id, path in enumerate(files):
        present = [c for c in strata if c in storage.read_parquet_schema(path)]
        for c in strata:
            if c not in present:
                logger.warning(f"{path} has no column {c}; its rows count as missing")
        frame = storage.read_parquet(path, columns=["sequence", "precursor_charge", *present])
        seq = pl.col("sequence").cast(pl.String).str.strip_chars()
        backbone = seq.str.replace_all(r"\[[^\]]*\]|\([^)]*\)", "").str.replace_all(r"[^A-Z]", "").str.replace_all("I", "L")
        parts.append(
            frame.select(
                pl.lit(file_id, dtype=pl.UInt16).alias("file_id"),
                pl.int_range(0, pl.len(), dtype=pl.UInt32).alias("row"),
                seq.hash(seed=0).alias("seq"),
                backbone.hash(seed=0).alias("bb"),
                pl.col("precursor_charge").cast(pl.Int16).fill_null(0).alias("z"),
                *[stratum_key(pl.col(c) if c in present else pl.lit(None)).alias(c) for c in strata],
            )
        )
        sequences.append(frame.select(seq.alias("sequence")).unique())
        if file_id % 50 == 0:
            logger.info(f"{file_id + 1}/{len(files)} files read")
    distinct = pl.concat(sequences).unique().with_columns(pl.col("sequence").hash(seed=0).alias("seq"))
    return pl.concat(parts), distinct


def peptidoforms(sequences: pl.DataFrame, residue_set: ResidueSet) -> pl.DataFrame:
    """Per distinct sequence (``seq``): the hash of its tokens as the model reads them (``pep``)."""
    remap = residue_set.residue_remapping
    # Training remaps each token when it encodes the sequence.
    peps = ["|".join(remap.get(t, t) for t in residue_set.tokenize(sequence)) for sequence in sequences["sequence"]]
    return pl.DataFrame({"seq": sequences["seq"], "pep": pl.Series(peps, dtype=pl.String).hash(seed=0)})


def rank_rows(rows: pl.DataFrame, strata: list[str], seed: int) -> pl.DataFrame:
    """Add ``rank``, the order in which each precursor's rows are kept (1 first), round robin over the strata."""
    order = pl.struct("file_id", "row").hash(seed=seed)
    finest = PRECURSOR + strata
    ranked = rows.with_columns(order.rank("ordinal").over(finest).cast(pl.UInt64).alias("rank"))
    for level in range(len(strata), 0, -1):
        group, parent = PRECURSOR + strata[:level], PRECURSOR + strata[: level - 1]
        # The values of this level take turns within the parent, in a seeded random order.
        turn = pl.struct(group).hash(seed=seed + level).rank("dense").over(parent).cast(pl.UInt64)
        ranked = ranked.with_columns((pl.col("rank") * (1 << 32) + turn).rank("ordinal").over(parent).cast(pl.UInt64).alias("rank"))
    return ranked.with_columns(pl.col("rank").cast(pl.UInt32))


def match_files(listed: pl.DataFrame, file_ids: pl.DataFrame) -> pl.DataFrame:
    """Attach ``file_id`` to a list of ``corpus_file, row``, matching each listed file to a training file.

    A listed file matches a training file with the same path, or else the training file with the same file name,
    which must then be unique: a list built on the corpus at one location applies to a copy at another.
    """
    names = file_ids.with_columns(pl.col("corpus_file").map_elements(storage.file_name, return_dtype=pl.String).alias("name"))
    if names["name"].n_unique() != names.height:
        by_name = pl.DataFrame(schema={"name": pl.String, "file_id": pl.UInt16})
    else:
        by_name = names.select("name", "file_id")
    listed_files = listed.select("corpus_file").unique()
    exact = listed_files.join(file_ids, on="corpus_file", how="inner")
    rest = listed_files.join(exact, on="corpus_file", how="anti").with_columns(
        pl.col("corpus_file").map_elements(storage.file_name, return_dtype=pl.String).alias("name")
    )
    named = rest.join(by_name, on="name", how="inner").select("corpus_file", "file_id")
    unknown = rest.join(named, on="corpus_file", how="anti")
    if unknown.height:
        raise ValueError(f"{unknown.height} files of the list are not among the training files, e.g. {unknown['corpus_file'][0]}")
    return listed.join(pl.concat([exact, named]), on="corpus_file")


def main(argv: list[str] | None = None) -> None:
    """Rank the rows within each precursor and write one exclusion list per cap."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="glob of the training Parquet files (local or a URL)")
    parser.add_argument("--base", required=True, nargs="+", action="extend", help="lists (corpus_file, row) applied before capping")
    parser.add_argument("--cap", type=int, nargs="+", required=True)
    parser.add_argument("--stratify", nargs="*", default=[], help="columns to spread each precursor's kept rows across, coarsest first")
    parser.add_argument("--residues", default=str(REPO / "instanovo/configs/residues/v1.3.0.yaml"), help="residues config")
    parser.add_argument(
        "--remapping",
        default=str(REPO / "instanovo/configs/inference/residue_remapping/v1.3.0.yaml"),
        help="remapping config, or config with residue_remapping",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    files = storage.glob(args.train)
    if not files:
        raise FileNotFoundError(f"no training files match {args.train}")
    file_ids = pl.DataFrame({"file_id": pl.Series(range(len(files)), dtype=pl.UInt16), "corpus_file": files})
    rows, sequences = read_rows(files, args.stratify)
    forms = peptidoforms(sequences, load_residue_set(args.residues, args.remapping))
    rows = rows.join(forms.select("seq", "pep"), on="seq").drop("seq")
    logger.info(f"{sequences.height:,} distinct sequences, {forms['pep'].n_unique():,} peptidoforms once tokenized")
    total = rows.height
    listed = pl.concat([storage.read_parquet(b, columns=["corpus_file", "row"]).with_columns(pl.col("row").cast(pl.UInt32)) for b in args.base])
    base = match_files(listed.unique(), file_ids)
    base = base.select("file_id", pl.col("row").cast(pl.UInt32))
    rows = rows.join(base, on=["file_id", "row"], how="anti")
    logger.info(f"{total:,} training rows; {base.height:,} on the base list; {rows.height:,} left to cap")

    described = describe_files(files)
    rows = rank_rows(rows, args.stratify, args.seed)
    per_precursor = rows.group_by(PRECURSOR).len()
    quantiles = {str(q): float(cast(float, per_precursor["len"].quantile(q))) for q in (0.5, 0.9, 0.99, 0.999, 1.0)}
    summary: dict[str, Any] = {
        "training_rows": total,
        "base": args.base,
        "base_rows": base.height,
        "rows_after_base": rows.height,
        "training_files": fingerprint(described),
        "precursors": per_precursor.height,
        "peptidoforms": rows["pep"].n_unique(),
        "backbones": rows["bb"].n_unique(),
        "spectra_per_precursor_quantiles": quantiles,
        "precursors_over_100": per_precursor.filter(pl.col("len") > 100).height,
        "stratify": {c: {"values": rows[c].n_unique()} for c in args.stratify},
        "residues": args.residues,
        "seed": args.seed,
        "caps": {},
    }
    out = args.output.rstrip("/")
    base_named = base.join(file_ids, on="file_id").select("corpus_file", "row")
    for cap in args.cap:
        over_cap = pl.col("rank") > cap
        over = rows.filter(over_cap).join(file_ids, on="file_id").select("corpus_file", "row")
        exclude = pl.concat([base_named, over]).unique().sort("corpus_file", "row")
        remaining = total - exclude.height
        capped: dict[str, Any] = {
            "cap": cap,
            "rows_over_cap": over.height,
            "excluded_rows": exclude.height,
            "excluded_share": round(exclude.height / total, 5),
            "remaining": remaining,
            "remaining_share_of_rows_after_base": round(remaining / rows.height, 5),
        }
        kept = rows.filter(~over_cap)
        for c in args.stratify:
            capped[f"{c}_values_kept"] = kept[c].n_unique()
        storage.write_list(exclude, f"{out}/cap{cap}/exclude_train_rows.parquet", described)
        storage.write_json(capped, f"{out}/cap{cap}/summary.json")
        summary["caps"][str(cap)] = capped
        logger.info(f"cap {cap}: {over.height:,} rows over the cap; {remaining:,} training rows remain")
    storage.write_json(summary, f"{out}/summary.json")
    logger.info(summary)


if __name__ == "__main__":
    main()

r"""Label flags for evaluation rows, with the checks the training removal list uses.

Flags every row of each ``--set NAME=GLOB`` (validation or test files), keyed by ``corpus_file, row``:

- **spike_in** (S1): a spiked-in standard under another label, the ``mislabelled`` rows of the spike-in scan
  (``--spike-in``, from ``scan_spike_ins``).
- **outside_pool** (S2) and **maxquant_other** (S2b): ProteomeTools rows named by raw file (LCFM, MassIVE-KB) whose
  label is outside the run's synthetic pool, or in it while ProteomeTools' MaxQuant identified another pool peptide
  on that scan.
- **label_conflict** (S3): the physical spectrum carries more than one label backbone, across the set and training.
- **precursor_mass** (S4, run-aware): |ppm| above the run's training cut (``--s4-thresholds``, ``--s4-ppm`` for runs
  not in training). ``precursor_mass_pride`` keeps PRIDE's rows apart, as the removal list does.
- **precursor_unfit**: the label's mass is not within ``--fit-ppm`` (20) of the observed neutral mass at any of the
  isotope offsets 0, 1 and 2, the decoding default. Any source. Evaluation sets drop these rows.
- **isobaric** (S5) and **compomics_only** (S10): the label carries one of the tokens of the pinned S5 or S10 flag
  files (``--isobaric``, ``--compomics-only``), its spellings read with the remapping.

And three subsets that are not label errors:

- **procal**: the label is one of the calibration standards (``--calibration``).
- **in_training**: the same physical spectrum is also a training row with the same label, ``in_training_v3`` when a
  training copy survives the removal list (``--removal``).
- **valid_copy**: another row of the same set is the same physical spectrum (all but one per spectrum, LCFM first).

One physical spectrum: the same USI and SPLASH, plus a MassIVE-KB row joining the only other spectrum under its USI
(MassIVE-KB stores its copies with a few peaks fewer). The keys come from the ``spectrum_keys`` step (``--keys``,
holding ``keys/<set>/`` and ``keys/<train set>/``).

Writes to ``--output``: ``eval_flags.parquet`` (``corpus_file, row, set, source, flags``) and ``summary.json``
(rows, label errors and each flag's count per set).
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import polars as pl
import pyarrow.parquet as pq
import yaml

from instanovo.constants import H2O_MASS, PROTON_MASS_AMU
from instanovo.utils.residues import ResidueSet
from scripts.data_pipeline import storage
from scripts.data_pipeline.spectrum_keys import run_name, scan_number

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("eval_flags")

LABEL_FLAGS = ["spike_in", "outside_pool", "maxquant_other", "label_conflict", "precursor_mass", "isobaric", "compomics_only"]
PRECEDENCE = ["lcfm", "acpt", "massivekb", "pride", "other"]
# A ProteomeTools pool packet in a run name (``TUM_first_pool_12`` in ``01625b_GA1-TUM_first_pool_12_01_01-…``).
PACKET = r"((?:TUM_[A-Za-z0-9]+(?:_[A-Za-z]+)*?|Thermo_SRM_Pool)_\d+)_\d+_\d+"
C13 = 1.0033548
# One modification as a label spells it: an N-terminal ``[...]-``, or an optional residue with ``[...]`` or ``(...)``.
MOD_TOKEN = r"(?:\[[^\]]*\]-)|(?:[A-Z]?(?:\[[^\]]*\]|\([^)]*\)))"
REQUIRED = ("precursor_mz", "precursor_charge", "sequence")
# An evaluation label fits its spectrum when its mass is within FIT_PPM of the observed neutral mass at one of these
# isotope offsets, the decoding default. Evaluation rows that don't fit are dropped.
FIT_PPM = 20.0
FIT_ISOTOPES = (0, 1, 2)


def normalise(column: pl.Expr) -> pl.Expr:
    """Peptide letters only (modifications and termini removed), I read as L."""
    return (
        column.str.replace_all(r"\[[^\]]*\]|\([^)]*\)|\{[^}]*\}", "").str.replace_all(r"[^A-Za-z]", "").str.to_uppercase().str.replace_all("I", "L")
    )


def load_residue_set(residues: str, remapping: str | None) -> ResidueSet:
    """The residue set training reads labels with: the residues, and the remapping from a file or a dataset config."""
    masses = yaml.safe_load(storage.read_text(residues))["residues"]
    mapping: dict[str, str] = {}
    if remapping:
        loaded = yaml.safe_load(storage.read_text(remapping)) or {}
        mapping = loaded.get("residue_remapping", loaded) if isinstance(loaded, dict) else {}
    return ResidueSet(residue_masses=masses, residue_remapping=mapping)


def label_mass(residues: ResidueSet, sequence: str) -> float | None:
    """Neutral monoisotopic mass of a label, or None if the residue set can't read it."""
    try:
        tokens = [residues.residue_remapping.get(t, t) for t in residues.tokenize(sequence)]
        return float(sum(residues.get_mass(t) for t in tokens) + H2O_MASS)
    except (KeyError, ValueError):
        return None


def read_rows(path: str, residues: ResidueSet) -> pl.DataFrame:
    """Every row of one file: source, S4 precursor error, run, ProteomeTools packet, scan, label and label key."""
    names = pq.read_schema(path).names
    columns = [c for c in ("experiment_name", "usi", "scan", *REQUIRED) if c in names]
    missing = [c for c in REQUIRED if c not in names]
    if missing:
        raise ValueError(f"{path} has no column {missing}")
    frame = storage.read_parquet(path, columns=columns).with_row_index("row")
    # Files without a run name, a USI or a scan column get them as nulls: those rows have no run cut, pool or scan.
    for column in ("experiment_name", "usi", "scan"):
        if column not in frame.columns:
            frame = frame.with_columns(pl.lit(None, dtype=pl.String).alias(column))
    frame = frame.with_columns(pl.col("experiment_name").cast(pl.String), pl.col("sequence").cast(pl.String))
    masses = {s: label_mass(residues, s) for s in frame["sequence"].unique().drop_nulls().to_list()}
    mass = pl.DataFrame({"sequence": list(masses), "label_mass": list(masses.values())}, schema={"sequence": pl.String, "label_mass": pl.Float64})
    frame = frame.join(mass, on="sequence", how="left")
    z = pl.col("precursor_charge").cast(pl.Float64)
    observed = (pl.col("precursor_mz").cast(pl.Float64) - PROTON_MASS_AMU) * z
    ppm = pl.min_horizontal([((observed - pl.col("label_mass") - k * C13) / pl.col("label_mass") * 1e6).abs() for k in (-1, 0, 1, 2, 3)])
    fit = pl.min_horizontal([((observed - pl.col("label_mass") - k * C13) / pl.col("label_mass") * 1e6).abs() for k in FIT_ISOTOPES])
    exp = pl.col("experiment_name")
    return frame.select(
        pl.lit(path).alias("corpus_file"),
        pl.col("row").cast(pl.UInt32),
        pl.when(pl.col("usi").is_not_null())
        .then(pl.lit("lcfm"))
        .when(exp.str.contains(r"^MSV\d+__"))
        .then(pl.lit("massivekb"))
        .when(exp.str.contains(r"^PXD\d+_[A-Za-z]+$"))
        .then(pl.lit("pride"))
        .when(exp.str.contains(r"TUM_|Thermo_SRM_Pool"))
        .then(pl.lit("acpt"))
        .otherwise(pl.lit("other"))
        .alias("source"),
        pl.when(pl.col("label_mass").is_null())
        .then(pl.lit("unknown_token"))
        .when(z <= 0)
        .then(pl.lit("no_charge"))
        .otherwise(pl.lit("scored"))
        .alias("s4_status"),
        pl.when(z > 0).then(ppm).alias("s4_ppm"),
        pl.when(z > 0).then(fit).alias("fit_ppm"),
        run_name("experiment_name").alias("run"),
        run_name("experiment_name").str.extract(PACKET, 1).alias("packet"),
        scan_number("scan").alias("scan"),
        "sequence",
        normalise(pl.col("sequence")).alias("label_key"),
    )


def unfit(frame: pl.DataFrame, residues: ResidueSet, ppm: float = FIT_PPM) -> pl.Series:
    """Whether each row's label misses its precursor by more than ``ppm`` at every isotope offset of ``FIT_ISOTOPES``.

    The frame holds ``sequence``, ``precursor_mz`` and ``precursor_charge``. Rows that can't be scored (no charge, a
    residue the set can't read) are not counted as unfit.
    """
    sequences = frame["sequence"].cast(pl.String)
    masses = {s: label_mass(residues, s) for s in sequences.unique().drop_nulls().to_list()}
    lookup = pl.DataFrame({"sequence": list(masses), "label_mass": list(masses.values())}, schema={"sequence": pl.String, "label_mass": pl.Float64})
    rows = frame.select(sequences.alias("sequence"), "precursor_mz", "precursor_charge").with_row_index("_i")
    rows = rows.join(lookup, on="sequence", how="left").sort("_i")
    z = pl.col("precursor_charge").cast(pl.Float64)
    observed = (pl.col("precursor_mz").cast(pl.Float64) - PROTON_MASS_AMU) * z
    fit = pl.min_horizontal([((observed - pl.col("label_mass") - k * C13) / pl.col("label_mass") * 1e6).abs() for k in FIT_ISOTOPES])
    return rows.select(((z > 0) & (fit > ppm)).fill_null(False).alias("unfit"))["unfit"]


def read_keys(location: str, files: list[str] | None = None, usis: pl.Series | None = None) -> pl.DataFrame:
    """Key rows with a USI and a charge, as hashes. With ``files``, only those files' rows, with ``usis``, only those USIs.

    Each key file is reduced as it is read, so reading the training set's keys for a few USIs holds those rows only,
    not all of training.
    """
    columns = ["corpus_file", "row", "source", "precursor_charge", "label_key", "usi", "splash"]
    wanted = usis.unique().implode() if usis is not None else None
    parts = []
    for part in storage.glob(storage.join(location, "*.parquet")):
        frame = storage.read_parquet(part, columns=columns)
        frame = frame.filter(pl.col("usi").is_not_null() & (pl.col("precursor_charge").fill_null(0) > 0))
        if files is not None:
            frame = frame.filter(pl.col("corpus_file").is_in(files))
        frame = frame.select(
            "corpus_file",
            pl.col("row").cast(pl.UInt32),
            pl.col("source").cast(pl.String),
            pl.col("usi").hash(seed=0).alias("h"),
            pl.col("splash").fill_null("").hash(seed=0).alias("sp"),
            pl.col("label_key").fill_null("").alias("label_key"),
        )
        parts.append(frame.filter(pl.col("h").is_in(wanted)) if wanted is not None else frame)
    if not parts:
        raise FileNotFoundError(f"no key files under {location}")
    return pl.concat(parts)


def physical_spectra(rows: pl.DataFrame, mkb: str = "massivekb") -> pl.DataFrame:
    """Add ``spectrum_sp``: rows of one USI with the same SPLASH, plus MassIVE-KB rows joining the only other spectrum."""
    rows = rows.with_columns((pl.col("source").cast(pl.String) == mkb).alias("is_mkb"))
    others = rows.filter(~pl.col("is_mkb")).group_by("h").agg(pl.col("sp").unique().alias("other_sp"))
    others = others.filter(pl.col("other_sp").list.len() == 1).with_columns(pl.col("other_sp").list.first().alias("join_sp")).select("h", "join_sp")
    rows = rows.join(others, on="h", how="left").with_columns(
        pl.when(pl.col("is_mkb") & pl.col("join_sp").is_not_null()).then(pl.col("join_sp")).otherwise(pl.col("sp")).alias("spectrum_sp")
    )
    return rows.drop("join_sp")


def token_flag(rows: pl.DataFrame, flag_file: str, remapping: dict[str, str]) -> pl.DataFrame:
    """The rows whose label carries one of the tokens a pinned S5 or S10 flag file lists.

    Labels spell modifications as mass deltas (``A(+42.04695)``) or UNIMOD names, the flag files name UNIMOD tokens. Each
    spelling in a label is read with the remapping, a trailing N-terminal dash removed, before it is compared.
    """
    tokens = storage.read_parquet(flag_file, columns=["token"])["token"].unique().drop_nulls().to_list()
    if not tokens:
        return rows.head(0)
    spellings = rows.select("corpus_file", "row", pl.col("sequence").str.extract_all(MOD_TOKEN).alias("spelling")).explode("spelling")
    read = pl.col("spelling").str.strip_suffix("-").replace(remapping)
    hits = spellings.filter(read.is_in(tokens)).select("corpus_file", "row").unique()
    return rows.join(hits, on=["corpus_file", "row"], how="semi")


def flag_set(name: str, rows: pl.DataFrame, args: argparse.Namespace, train_keys_location: str, remapping: dict[str, str]) -> pl.DataFrame:
    """Every flag of one set's rows, as ``corpus_file, row, flag``."""
    flags: list[pl.DataFrame] = []

    def add(frame: pl.DataFrame, flag: str) -> None:
        frame = frame.select("corpus_file", pl.col("row").cast(pl.UInt32)).unique().with_columns(pl.lit(flag).alias("flag"))
        logger.info(f"{name} {flag}: {frame.height:,}")
        flags.append(frame)

    # S4 run-aware, with the training runs' cuts.
    cuts = storage.read_parquet(args.s4_thresholds, columns=["run", "threshold"])
    s4 = rows.filter(pl.col("s4_status") == "scored").join(cuts, on="run", how="left").with_columns(pl.col("threshold").fill_null(args.s4_ppm))
    s4 = s4.filter(pl.col("s4_ppm") > pl.col("threshold"))
    add(s4.filter(pl.col("source") != "pride"), "precursor_mass")
    add(s4.filter(pl.col("source") == "pride"), "precursor_mass_pride")
    add(rows.filter((pl.col("s4_status") == "scored") & (pl.col("fit_ppm") > args.fit_ppm)), "precursor_unfit")

    # S2 and S2b.
    mq = storage.read_parquet(args.maxquant, columns=["raw_file", "scan", "identified", "mq_sequence"])
    mq = mq.filter(pl.col("identified") & pl.col("mq_sequence").is_not_null()).select(
        run_name("raw_file").alias("run"), pl.col("scan").cast(pl.Int64), normalise(pl.col("mq_sequence")).alias("mq_key")
    )
    mq = mq.with_columns(packet=pl.col("run").str.extract(PACKET, 1))
    by_packet: dict[str, set[str]] = {}
    for packet, key in mq.select("packet", "mq_key").unique().drop_nulls().iter_rows():
        by_packet.setdefault(packet, set()).add(key)
    fasta = storage.read_parquet(args.pool_fastas)
    calibrants = "".join(fasta.filter(pl.col("fasta") == "RT_QC")["sequence"].to_list())
    fasta_by_packet = {r["packet"]: r["sequence"] for r in fasta.filter(pl.col("packet").is_not_null()).iter_rows(named=True)}
    joined = {p: "|" + "|".join(sorted(v)) + "|" for p, v in by_packet.items()}

    def outside(packet: str, label: str) -> bool:
        if label in by_packet.get(packet, ()) or (packet in fasta_by_packet and label in fasta_by_packet[packet]):
            return False
        return label not in joined.get(packet, "") and label not in calibrants

    named = rows.filter(pl.col("source").is_in(["lcfm", "massivekb"]) & pl.col("packet").is_not_null() & pl.col("label_key").is_not_null())
    named = named.with_columns(pl.Series("outside", [outside(p, k) for p, k in named.select("packet", "label_key").iter_rows()], dtype=pl.Boolean))
    add(named.filter(pl.col("outside")), "outside_pool")
    pool_peptides = mq.select("packet", pl.col("mq_key").alias("label_key")).unique().drop_nulls()
    in_pool = named.join(pool_peptides, on=["packet", "label_key"], how="semi")
    in_pool = in_pool.join(mq.select("run", "scan", "mq_key").unique(["run", "scan"]), on=["run", "scan"], how="inner")
    add(in_pool.filter(pl.col("mq_key") != pl.col("label_key")), "maxquant_other")

    # S1, S5, S10.
    files = rows["corpus_file"].unique().to_list()
    s1 = storage.read_parquet(args.spike_in, columns=["source_file", "file_row", "mislabelled"])
    s1 = s1.filter(pl.col("mislabelled") & pl.col("source_file").is_in(files))
    add(s1.select(pl.col("source_file").alias("corpus_file"), pl.col("file_row").alias("row")), "spike_in")
    add(token_flag(rows, args.isobaric, remapping), "isobaric")
    add(token_flag(rows, args.compomics_only, remapping), "compomics_only")

    # Calibration standards.
    standards = {
        line.split("#")[0].strip().upper().replace("I", "L")
        for line in storage.read_text(args.calibration).splitlines()
        if line.split("#")[0].strip()
    }
    add(rows.filter(pl.col("label_key").is_in(sorted(standards))), "procal")

    # Physical spectra across the set and training: S3, in_training, valid_copy.
    set_keys = read_keys(storage.join(args.keys, "keys", name), files)
    train_keys = read_keys(train_keys_location, usis=set_keys["h"].unique())
    both = pl.concat([set_keys.with_columns(pl.lit(True).alias("in_set")), train_keys.with_columns(pl.lit(False).alias("in_set"))])
    both = physical_spectra(both)
    spectra = both.group_by("h", "spectrum_sp").agg(pl.col("label_key").n_unique().alias("labels"))
    both = both.join(spectra, on=["h", "spectrum_sp"])
    add(both.filter(pl.col("in_set") & (pl.col("labels") > 1)), "label_conflict")
    removal = storage.read_parquet(args.removal, columns=["corpus_file", "row"]).with_columns(pl.col("row").cast(pl.UInt32))
    train_copies = both.filter(~pl.col("in_set") & (pl.col("labels") == 1))
    surviving = train_copies.join(removal, on=["corpus_file", "row"], how="anti")
    agree = both.filter(pl.col("in_set") & (pl.col("labels") == 1))
    add(agree.join(train_copies.select("h", "spectrum_sp").unique(), on=["h", "spectrum_sp"], how="semi"), "in_training")
    add(agree.join(surviving.select("h", "spectrum_sp").unique(), on=["h", "spectrum_sp"], how="semi"), "in_training_v3")
    rank = {s: i for i, s in enumerate(PRECEDENCE)}
    in_set = both.filter(pl.col("in_set")).with_columns(pl.col("source").replace_strict(rank, default=len(rank), return_dtype=pl.Int32).alias("rank"))
    in_set = in_set.sort("h", "spectrum_sp", "rank", "corpus_file", "row").with_columns(pl.int_range(pl.len()).over("h", "spectrum_sp").alias("k"))
    add(in_set.filter(pl.col("k") > 0), "valid_copy")
    return pl.concat(flags)


def main(argv: list[str] | None = None) -> None:
    """Flag every row of every set and write the flags with their summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", dest="sets", action="append", required=True, help="NAME=GLOB of evaluation files")
    parser.add_argument("--keys", required=True, help="the spectrum_keys step's output, holding keys/<set>/")
    parser.add_argument("--train-set", default="v13_train", help="the training set's name under keys/")
    parser.add_argument("--s4-thresholds", required=True, help="S4_run_thresholds.parquet: each training run's ppm cut")
    parser.add_argument("--isobaric", required=True, help="the S5 flag file, for its tokens")
    parser.add_argument("--compomics-only", required=True, help="the S10 flag file, for its tokens")
    parser.add_argument("--spike-in", required=True, help="spike_in_matches.parquet of scan_spike_ins")
    parser.add_argument("--maxquant", required=True, help="ProteomeTools' MaxQuant scans")
    parser.add_argument("--pool-fastas", required=True, help="ProteomeTools' pool FASTAs")
    parser.add_argument("--removal", required=True, help="the training removal list")
    parser.add_argument("--calibration", required=True, help="the calibration standards, one per line")
    parser.add_argument("--residues", required=True)
    parser.add_argument("--remapping", default=None)
    parser.add_argument("--s4-ppm", type=float, default=20.0, help="the cut for runs not in training")
    parser.add_argument("--fit-ppm", type=float, default=FIT_PPM, help="a label that fits no isotope 0-2 within this is precursor_unfit")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    residues = load_residue_set(args.residues, args.remapping)
    train_keys = storage.join(args.keys, "keys", args.train_set)
    outputs: list[pl.DataFrame] = []
    summary: dict[str, Any] = {"label_flags": LABEL_FLAGS, "sets": {}}
    for raw in args.sets:
        name, pattern = raw.split("=", 1)
        files = storage.glob(pattern)
        if not files:
            raise FileNotFoundError(f"{name}: no files match {pattern}")
        rows = pl.concat([read_rows(f, residues) for f in files])
        logger.info(f"{name}: {rows.height:,} rows in {len(files)} files")
        flags = flag_set(name, rows, args, train_keys, dict(residues.residue_remapping))
        flagged = flags.group_by("corpus_file", "row").agg(pl.col("flag").unique().sort().alias("flags"))
        out = rows.select("corpus_file", "row", pl.lit(name).alias("set"), "source").join(flagged, on=["corpus_file", "row"], how="left")
        out = out.with_columns(pl.col("flags").fill_null(pl.lit([], dtype=pl.List(pl.String)))).sort("corpus_file", "row")
        wrong = pl.col("flags").list.set_intersection(LABEL_FLAGS).list.len() > 0
        per_flag = out.explode("flags").drop_nulls("flags").group_by("flags").len().sort("flags")
        set_summary: dict[str, Any] = {"rows": out.height, "label_errors": out.filter(wrong).height, "flags": dict(per_flag.iter_rows())}
        summary["sets"][name] = set_summary
        outputs.append(out)
    storage.write_parquet(pl.concat(outputs), storage.join(args.output, "eval_flags.parquet"))
    storage.write_json(summary, storage.join(args.output, "summary.json"))
    logger.info(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

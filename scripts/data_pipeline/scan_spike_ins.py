r"""Find spectra of spiked-in standards that carry another peptide's label.

A standard spiked into a run whose search database lacked its sequence gets matched to some other peptide of the
same precursor mass, so its spectra enter the data under that label. Labelling the standards in the peptide
registry removes only the spectra labelled as the standard; this finds the others.

For each ``--set NAME=GLOB``, every spectrum is checked in two steps:

1. precursor: its neutral mass, at isotope offsets 0 to ``--max-isotope``, is within ``--precursor-ppm`` of a
   standard listed in ``--peptides`` (one sequence per line, ``#`` then its group), and its label is not that
   standard (registry key: no modifications, I as L);
2. fragments: the b and y ions (1+, and 2+ for precursors of charge 2 or more) of the label and of the standard
   are matched at ``--fragment-ppm`` and, for low-resolution spectra, at ``--fragment-da``. Each candidate scores
   the share of intensity explained by its distinct ions, those the other candidate lacks at that tolerance.

A spectrum is called mislabelled when the standard's distinct ions explain at least ``--min-share`` of the
intensity and at least ``--min-ratio`` times as much as the label's: at ``--fragment-ppm``, or at
``--fragment-da`` when neither candidate explains ``--min-share`` at ``--fragment-ppm``.

Writes ``<output>/spike_in_matches.parquet`` (one row per precursor match, with the file and its row number) and
``<output>/spike_in_summary.json``. Spectra labelled as another listed standard are counted apart, as
``mislabelled_as_standard``: labelling the standards in the registry removes them anyway. The summary counts each
spectrum once, under the standard it fits best.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import yaml

from instanovo.constants import PROTON_MASS_AMU
from instanovo.utils.peptide_registry import registry_key
from instanovo.utils.residues import ResidueSet
from scripts.data_pipeline import storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("scan_spike_ins")

SEQUENCE_COLUMNS = ("sequence", "modified_sequence", "unmodified_peptide")
H2O = 18.010565
ISOTOPE = 1.0033548
RESIDUES = str(Path(__file__).resolve().parents[2] / "instanovo" / "configs" / "residues" / "v1.3.0.yaml")


def _residues(location: str = RESIDUES) -> ResidueSet:
    return ResidueSet(residue_masses=yaml.safe_load(storage.read_text(location))["residues"])


def residue_masses(residues: ResidueSet, sequence: str) -> list[float] | None:
    """Residue masses of ``sequence``, an N-terminal modification folded into the first residue; None if unparsable."""
    try:
        tokens = residues.tokenize(sequence)
        masses = [residues.get_mass(t) for t in tokens]
    except (KeyError, ValueError):
        return None
    if tokens and tokens[0].startswith("[") and len(masses) > 1:
        masses = [masses[0] + masses[1], *masses[2:]]
    return masses or None


def fragment_ions(masses: list[float], max_charge: int) -> np.ndarray:
    """Sorted m/z of the b and y ions at charges 1 to ``max_charge``."""
    prefix = np.cumsum(masses)[:-1]
    total = float(np.sum(masses))
    singly = np.concatenate([prefix + PROTON_MASS_AMU, total - prefix + H2O + PROTON_MASS_AMU])
    ions = [(singly + (z - 1) * PROTON_MASS_AMU) / z for z in range(1, max_charge + 1)]
    sorted_ions: np.ndarray = np.sort(np.concatenate(ions))
    return sorted_ions


def distinct(own: np.ndarray, other: np.ndarray, tolerance: np.ndarray) -> np.ndarray:
    """The ions of ``own`` farther than ``tolerance`` from every ion of ``other`` (sorted)."""
    if other.size == 0:
        return own
    i = np.searchsorted(other, own)
    left, right = other[np.clip(i - 1, 0, other.size - 1)], other[np.clip(i, 0, other.size - 1)]
    apart: np.ndarray = own[np.minimum(np.abs(own - left), np.abs(own - right)) > tolerance]
    return apart


def explained(mz: np.ndarray, intensity: np.ndarray, ions: np.ndarray, tolerance: np.ndarray) -> float:
    """Share of the spectrum's intensity at ``ions``: the most intense peak within tolerance of each ion."""
    if ions.size == 0 or intensity.sum() <= 0:
        return 0.0
    lo = np.asarray(np.searchsorted(mz, ions - tolerance))
    hi = np.asarray(np.searchsorted(mz, ions + tolerance, side="right"))
    hit = sum(float(intensity[a:b].max()) for a, b in zip(lo, hi, strict=True) if b > a)
    return hit / float(intensity.sum())


def score(mz: np.ndarray, intensity: np.ndarray, label: np.ndarray, spike: np.ndarray, ppm: float, da: float) -> dict[str, float]:
    """Intensity explained by each candidate's ions and by its distinct ions, at ``ppm`` and at ``da``."""
    order = np.argsort(mz)
    mz, intensity = mz[order], intensity[order]
    out = {}
    for unit in ("ppm", "da"):

        def tolerance(ions: np.ndarray, unit: str = unit) -> np.ndarray:
            return ions * ppm * 1e-6 if unit == "ppm" else np.full(ions.size, da)

        for name, own, other in (("label", label, spike), ("spike", spike, label)):
            only = distinct(own, other, tolerance(own))
            out[f"{name}_all_{unit}"] = explained(mz, intensity, own, tolerance(own))
            out[f"{name}_distinct_{unit}"] = explained(mz, intensity, only, tolerance(only))
    return out


def scan_file(
    path: str, spikes: list[dict], precursor_ppm: float, max_isotope: int, fragment_ppm: float, fragment_da: float, residues_path: str = RESIDUES
) -> pl.DataFrame:
    """Precursor matches to the standards in one file, with their fragment scores."""
    residues = _residues(residues_path)
    spike_mass = np.array([s["mass"] for s in spikes])
    spike_key = [s["key"] for s in spikes]
    standards = set(spike_key)
    parquet = pq.ParquetFile(path)
    names = parquet.schema_arrow.names
    column = next(c for c in SEQUENCE_COLUMNS if c in names)
    extra = [c for c in ("experiment_name",) if c in names]
    label_ions: dict[tuple[str, int], np.ndarray | None] = {}
    rows: list[dict] = []
    offset = 0
    for group in range(parquet.num_row_groups):
        meta = cast(pl.DataFrame, pl.from_arrow(parquet.read_row_group(group, columns=[column, "precursor_mz", "precursor_charge", *extra])))
        n_rows = meta.height
        charge = meta["precursor_charge"].cast(pl.Int64).fill_null(0).to_numpy()
        neutral = (meta["precursor_mz"].cast(pl.Float64).fill_null(0.0).to_numpy() - PROTON_MASS_AMU) * charge
        hits: list[tuple[int, int, int]] = []
        for isotope in range(max_isotope + 1):
            mass = neutral - isotope * ISOTOPE
            lo = np.asarray(np.searchsorted(spike_mass, mass * (1 - precursor_ppm * 1e-6)))
            hi = np.asarray(np.searchsorted(spike_mass, mass * (1 + precursor_ppm * 1e-6), side="right"))
            for row in np.flatnonzero((hi > lo) & (charge > 0)):
                hits.extend((int(row), int(s), isotope) for s in range(lo[row], hi[row]))
        if hits:
            labels = meta[column].cast(pl.String).to_list()
            keys = pl.Series(labels).to_frame("s").select(registry_key(pl.col("s")))["s"].to_list()
            hits = [h for h in hits if keys[h[0]] != spike_key[h[1]]]
            if hits:
                picks = sorted({h[0] for h in hits})
                arrays = parquet.read_row_group(group, columns=["mz_array", "intensity_array"]).take(picks)
                mz_col, intensity_col = arrays.column("mz_array").to_pylist(), arrays.column("intensity_array").to_pylist()
                where = {row: i for i, row in enumerate(picks)}
                for row, s, isotope in hits:
                    spike = spikes[s]
                    z = int(charge[row])
                    max_charge = 2 if z >= 2 else 1
                    if (labels[row], max_charge) not in label_ions:
                        masses = residue_masses(residues, labels[row])
                        label_ions[(labels[row], max_charge)] = None if masses is None else fragment_ions(masses, max_charge)
                    label = label_ions[(labels[row], max_charge)]
                    spike_ions = spike["ions1"] if max_charge == 1 else spike["ions2"]
                    mz = np.asarray(mz_col[where[row]], float)
                    intensity = np.asarray(intensity_col[where[row]], float)
                    scores = score(mz, intensity, label if label is not None else np.empty(0), spike_ions, fragment_ppm, fragment_da)
                    rows.append(
                        {
                            "source_file": path,
                            "file_row": offset + row,
                            "experiment_name": meta["experiment_name"][row] if extra else None,
                            "label": labels[row],
                            "label_parsed": label is not None,
                            "label_is_standard": keys[row] in standards,
                            "spike_in": spike["sequence"],
                            "spike_group": spike["group"],
                            "charge": z,
                            "isotope": isotope,
                            "precursor_ppm": (neutral[row] - isotope * ISOTOPE - spike["mass"]) / spike["mass"] * 1e6,
                            "peaks": int(mz.size),
                            **scores,
                        }
                    )
        offset += n_rows
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def call_mislabelled(matches: pl.DataFrame, min_share: float, min_ratio: float) -> pl.DataFrame:
    """Add ``mislabelled``: the standard's distinct ions explain the spectrum better than the label's."""

    def wins(unit: str) -> pl.Expr:
        spike, label = pl.col(f"spike_distinct_{unit}"), pl.col(f"label_distinct_{unit}")
        return (spike >= min_share) & (spike >= min_ratio * label)

    low_res = (pl.col("spike_all_ppm") < min_share) & (pl.col("label_all_ppm") < min_share)
    return matches.with_columns(
        resolution=pl.when(low_res).then(pl.lit("low")).otherwise(pl.lit("high")),
        mislabelled=pl.when(low_res).then(wins("da")).otherwise(wins("ppm")),
    )


def read_spikes(path: str, residues_path: str = RESIDUES) -> list[dict]:
    """The standards, each with its key, neutral mass and fragment ions, sorted by mass."""
    residues = _residues(residues_path)
    spikes = []
    for line in storage.read_text(path).splitlines():
        sequence, _, group = line.partition("#")
        sequence = sequence.strip()
        if not sequence:
            continue
        masses = residue_masses(residues, sequence)
        if masses is None:
            raise ValueError(f"Cannot parse standard {sequence}")
        spikes.append(
            {
                "sequence": sequence,
                "group": group.strip(),
                "key": sequence.replace("I", "L"),
                "mass": float(np.sum(masses)) + H2O,
                "ions1": fragment_ions(masses, 1),
                "ions2": fragment_ions(masses, 2),
            }
        )
    return sorted(spikes, key=lambda s: s["mass"])


def main(argv: list[str] | None = None) -> None:
    """Find spectra of the standards labelled as other peptides."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", dest="sets", action="append", required=True, help="NAME=GLOB")
    parser.add_argument("--peptides", required=True, help="the standards, one per line, '#' then the group")
    parser.add_argument("--residues", default=RESIDUES, help="the residue set the labels are read with")
    parser.add_argument("--precursor-ppm", type=float, default=10.0)
    parser.add_argument("--max-isotope", type=int, default=1, help="highest precursor isotope offset tried")
    parser.add_argument("--fragment-ppm", type=float, default=20.0, help="fragment tolerance for high-resolution spectra")
    parser.add_argument("--fragment-da", type=float, default=0.5, help="fragment tolerance for low-resolution spectra")
    parser.add_argument("--min-share", type=float, default=0.05, help="least intensity share the standard's distinct ions explain")
    parser.add_argument("--min-ratio", type=float, default=2.0, help="how many times the label's distinct share the standard's must be")
    parser.add_argument("--workers", type=int, default=8, help="files scanned in parallel")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    sets, peptides, workers = args.sets, args.peptides, args.workers
    precursor_ppm, max_isotope, fragment_ppm, fragment_da = args.precursor_ppm, args.max_isotope, args.fragment_ppm, args.fragment_da
    min_share, min_ratio = args.min_share, args.min_ratio
    spikes = read_spikes(peptides, args.residues)
    logger.info(f"{len(spikes)} standards, {spikes[0]['mass']:.2f} to {spikes[-1]['mass']:.2f} Da")
    scan = partial(
        scan_file,
        spikes=spikes,
        precursor_ppm=precursor_ppm,
        max_isotope=max_isotope,
        fragment_ppm=fragment_ppm,
        fragment_da=fragment_da,
        residues_path=args.residues,
    )
    frames, summary = [], {}
    for raw in sets:
        name, patterns = raw.split("=", 1)
        files = storage.glob(patterns)
        if not files:
            logger.warning(f"{name}: no files match {patterns}")
            continue
        start, parts = time.time(), []
        # Spawned, not forked: Polars can deadlock in a forked child.
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                results = list(pool.map(scan, files))
        else:
            results = [scan(f) for f in files]
        for part in results:
            if part.height:
                parts.append(part)
        logger.info(f"{name}: {len(files)} files, {sum(p.height for p in parts):,} matches ({time.time() - start:.0f} s)")
        spectra = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
        if not parts:
            summary[name] = {"files": len(files), "spectra": spectra, "matches": 0, "mislabelled": 0, "mislabelled_as_standard": 0}
            continue
        matches = call_mislabelled(pl.concat(parts, how="diagonal_relaxed"), min_share, min_ratio).with_columns(pl.lit(name).alias("set"))
        frames.append(matches)
        best = matches.sort("spike_distinct_ppm", descending=True).unique(["source_file", "file_row"], keep="first")
        bad = best.filter(pl.col("mislabelled") & ~pl.col("label_is_standard"))
        summary[name] = {
            "files": len(files),
            "spectra": spectra,
            "matches": best.height,
            "mislabelled": bad.height,
            "mislabelled_as_standard": best.filter(pl.col("mislabelled") & pl.col("label_is_standard")).height,
            "by_group": bad.group_by("spike_group").len().sort("len", descending=True).to_dicts(),
            "by_spike_in": bad.group_by("spike_in", "spike_group").len().sort("len", descending=True).to_dicts(),
            "by_label": bad.group_by("label", "spike_in").len().sort("len", descending=True).head(200).to_dicts(),
            "by_experiment": bad.group_by("experiment_name").len().sort("len", descending=True).head(200).to_dicts(),
            "by_resolution": bad.group_by("resolution").len().to_dicts(),
        }
        logger.info(
            f"SET {name}: {spectra:,} spectra, {best.height:,} precursor matches, {bad.height:,} mislabelled, "
            f"{summary[name]['mislabelled_as_standard']:,} more labelled as another standard"
        )
        for row in summary[name]["by_spike_in"][:20]:
            logger.info(f"  SPIKE {name} {row['spike_in']} ({row['spike_group']}) {row['len']}")
        for row in summary[name]["by_label"][:20]:
            logger.info(f"  LABEL {name} {row['label']} <- {row['spike_in']} {row['len']}")
        for row in summary[name]["by_experiment"][:20]:
            logger.info(f"  EXPERIMENT {name} {row['experiment_name']} {row['len']}")

    matches = pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()
    storage.write_parquet(matches, storage.join(args.output, "spike_in_matches.parquet"))
    storage.write_json(summary, storage.join(args.output, "spike_in_summary.json"))


if __name__ == "__main__":
    main()

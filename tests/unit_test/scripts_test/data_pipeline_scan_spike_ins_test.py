"""The spike-in scan on synthetic spectra: a standard's spectrum under another label of the same mass."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from instanovo.constants import PROTON_MASS_AMU
from scripts.data_pipeline import scan_spike_ins

STANDARD = "LGGNEQVTR"
# The same residues in another order: the same precursor mass, other fragment ions.
OTHER = "GGLNEQVTR"


def spectrum(sequence: str) -> list[float]:
    """The b and y ions of a peptide at charge 1."""
    residues = scan_spike_ins._residues()
    masses = scan_spike_ins.residue_masses(residues, sequence)
    assert masses is not None
    return [float(x) for x in scan_spike_ins.fragment_ions(masses, 1)]


def test_a_standard_under_another_label_is_called_mislabelled(tmp_path: Path) -> None:
    """The standard's ions explain the spectrum, the label's don't, so the row is flagged. Its own label isn't."""
    residues = scan_spike_ins._residues()
    masses = scan_spike_ins.residue_masses(residues, STANDARD)
    assert masses is not None
    precursor = (sum(masses) + scan_spike_ins.H2O + 2 * PROTON_MASS_AMU) / 2
    peaks = [spectrum(STANDARD), spectrum(OTHER)]
    data = tmp_path / "data"
    data.mkdir()
    pl.DataFrame(
        {
            "sequence": [OTHER, OTHER],
            "precursor_mz": [precursor, precursor],
            "precursor_charge": [2, 2],
            "experiment_name": ["run", "run"],
            "mz_array": peaks,
            "intensity_array": [[1.0] * len(p) for p in peaks],
        }
    ).write_parquet(data / "valid_0.parquet")
    (tmp_path / "standards.txt").write_text(f"{STANDARD} # iRT\n")

    scan_spike_ins.main(
        ["--set", f"valid={data}/valid_*.parquet", "--peptides", str(tmp_path / "standards.txt"), "--workers", "1", "--output", str(tmp_path / "out")]
    )
    matches = pl.read_parquet(tmp_path / "out/spike_in_matches.parquet").sort("file_row")
    assert matches.select("file_row", "spike_in", "mislabelled").rows() == [(0, STANDARD, True), (1, STANDARD, False)]
    summary = json.loads((tmp_path / "out/spike_in_summary.json").read_text())
    assert summary["valid"]["mislabelled"] == 1

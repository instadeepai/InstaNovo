"""The cosine spectrum identity on synthetic rows: copies of one scan join, precursors of one frame stay apart."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from scripts.data_pipeline import spectrum_identity

PEAKS_A = [100.0, 200.0, 300.0, 400.0]
PEAKS_B = [150.0, 250.0, 350.0, 450.0]


def test_copies_join_and_frames_split(tmp_path: Path) -> None:
    """Rows of one USI with the same peaks are one spectrum. Different peaks under one USI are two spectra."""
    data = tmp_path / "data"
    data.mkdir()
    train, valid = str(data / "train_0.parquet"), str(data / "valid_0.parquet")
    # Training rows 0 and 1 share USI u1 and peaks, with two labels: one spectrum with a label conflict (S3).
    # Training row 2 and validation row 0 share USI u2 but not peaks: two precursors of one frame, no S11.
    # Training row 3 and validation row 1 share USI u3 and peaks: the same spectrum in both sets (S11).
    pl.DataFrame({"mz_array": [PEAKS_A, PEAKS_A, PEAKS_A, PEAKS_B], "intensity_array": [[1.0] * 4] * 4}).write_parquet(train)
    pl.DataFrame({"mz_array": [PEAKS_B, PEAKS_B], "intensity_array": [[1.0] * 4] * 2}).write_parquet(valid)
    keys = tmp_path / "keys_out" / "keys"
    for name, file, usis, labels in (
        ("v13_train", train, ["u1", "u1", "u2", "u3"], ["PEPK", "SAMK", "LLLK", "AAAK"]),
        ("valid_acpt", valid, ["u2", "u3"], ["GGGK", "AAAK"]),
    ):
        (keys / name).mkdir(parents=True)
        pl.DataFrame(
            {
                "corpus_file": [file] * len(usis),
                "row": list(range(len(usis))),
                "source": ["lcfm"] * len(usis),
                "precursor_charge": [2] * len(usis),
                "label_key": labels,
                "usi": usis,
                "splash": [f"s{i}" for i in range(len(usis))],
            }
        ).write_parquet(keys / name / "0000.parquet")

    out = tmp_path / "out"
    spectrum_identity.main(["--keys", str(tmp_path / "keys_out"), "--workers", "1", "--output", str(out)])

    spectra = pl.read_parquet(out / "spectra.parquet")
    spectrum = {(s, Path(f).name, r): sp for s, f, r, sp in spectra.select("set", "corpus_file", "row", "spectrum").iter_rows()}
    assert spectrum[("v13_train", "train_0.parquet", 0)] == spectrum[("v13_train", "train_0.parquet", 1)]
    assert spectrum[("v13_train", "train_0.parquet", 2)] != spectrum[("valid_acpt", "valid_0.parquet", 0)]
    assert spectrum[("v13_train", "train_0.parquet", 3)] == spectrum[("valid_acpt", "valid_0.parquet", 1)]
    assert sorted(pl.read_parquet(out / "S3_label_conflict.parquet")["row"].to_list()) == [0, 1]
    s11 = pl.read_parquet(out / "S11_cross_split_scan.parquet")
    assert s11.select("row", "eval_sets", "same_label").rows() == [(3, "valid_acpt", True)]
    assert json.loads((out / "summary.json").read_text())["S3"]["rows"] == 2

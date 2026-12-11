"""`scripts/splitting/calibration_list.py` reads the calibration standards and labels them test in a registry."""

from __future__ import annotations

import polars as pl

from scripts.splitting.calibration_list import DEFAULT_LIST, read_list, relabel


def test_the_calibration_list_is_well_formed() -> None:
    """Every listed line is a plain peptide with the standard it belongs to, and no peptide is listed twice."""
    listed = read_list(DEFAULT_LIST)
    assert listed.height > 0
    assert listed["sequence"].str.contains(r"^[ACDEFGHIKLMNPQRSTVWY]+$").all()
    assert (listed["standard"].str.len_chars() > 0).all()
    assert listed["peptide"].is_unique().all()


def test_relabel_moves_listed_peptides_to_test_and_adds_missing_ones() -> None:
    """A train peptide becomes test and keeps its releases, and a peptide the registry lacks is added as test."""
    registry = pl.DataFrame(
        {"peptide": ["PEPTIDE", "STANDARDK", "OTHERK"], "split": ["train", "train", "validation"], "training_releases": [["1.3.0"], ["1.2.0"], []]},
        schema={"peptide": pl.String, "split": pl.String, "training_releases": pl.List(pl.String)},
    )
    relabelled, changes = relabel(registry, ["STANDARDK", "NEWK"])
    rows = {peptide: (split, releases) for peptide, split, releases in relabelled.iter_rows()}
    assert rows == {
        "PEPTIDE": ("train", ["1.3.0"]),
        "OTHERK": ("validation", []),
        "STANDARDK": ("test", ["1.2.0"]),
        "NEWK": ("test", []),
    }
    assert changes.sort("peptide").rows() == [("NEWK", None, "test"), ("STANDARDK", "train", "test")]

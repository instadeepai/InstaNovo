"""The calibration standards spiked into runs, and labelling them ``test`` in a peptide registry.

``calibration_peptides.txt`` lists synthetic, non-natural standards such as the PROCAL retention-time peptides, one
sequence per line with the standard it belongs to after a ``#``. For example, ``ALFSSITDSEK # PROCAL``. The registry
build labels every listed peptide ``test``, so their spectra are held out of training and validation.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from instanovo.utils.peptide_registry import registry_key

DEFAULT_LIST = Path(__file__).with_name("calibration_peptides.txt")
TEST_SPLIT = "test"


def read_list(path: Path) -> pl.DataFrame:
    """The listed peptides: each sequence, the standard after its ``#``, and its registry key."""
    rows = []
    for line in path.read_text().splitlines():
        sequence, _, standard = line.partition("#")
        if sequence.strip():
            rows.append({"sequence": sequence.strip(), "standard": standard.strip()})
    listed = pl.DataFrame(rows, schema={"sequence": pl.String, "standard": pl.String})
    return listed.with_columns(registry_key(pl.col("sequence")).alias("peptide"))


def relabel(registry: pl.DataFrame, peptides: list[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The registry with `peptides` labelled test, and the changes as ``peptide, before, after``.

    A relabelled peptide keeps its other columns, such as ``training_releases``. An added one gets an empty list there.
    """
    wanted = pl.DataFrame({"peptide": sorted(set(peptides))})
    changes = (
        wanted.join(registry.select("peptide", "split"), on="peptide", how="left")
        .rename({"split": "before"})
        .with_columns(pl.lit(TEST_SPLIT).alias("after"))
        .filter(pl.col("before").is_null() | (pl.col("before") != TEST_SPLIT))
    )
    moved = wanted.join(registry.drop("split"), on="peptide", how="left").with_columns(pl.lit(TEST_SPLIT).alias("split"))
    if "training_releases" in registry.columns:
        moved = moved.with_columns(pl.col("training_releases").fill_null(pl.lit([], dtype=pl.List(pl.String))))
    relabelled = pl.concat([registry.filter(~pl.col("peptide").is_in(wanted["peptide"].implode())), moved.select(registry.columns)]).sort(
        "split", "peptide"
    )
    return relabelled, changes

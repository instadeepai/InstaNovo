"""`SpectrumDataFrame.sample_subset` on parquet-backed (native) data."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from instanovo.utils.data_handler import SpectrumDataFrame

ROWS_PER_FILE = 200


def _native_sdf(directory: Path) -> SpectrumDataFrame:
    """A native frame over two parquet files with the same number of rows."""
    paths = []
    for partition in ("first", "second"):
        df = pl.DataFrame(
            {
                "mz_array": [[100.0, 200.0]] * ROWS_PER_FILE,
                "intensity_array": [[1.0, 1.0]] * ROWS_PER_FILE,
                "precursor_mz": [500.0] * ROWS_PER_FILE,
                "precursor_charge": [2] * ROWS_PER_FILE,
                "sequence": ["PEPTIDE"] * ROWS_PER_FILE,
            }
        )
        SpectrumDataFrame(df, is_annotated=True).save(directory, partition=partition)
        paths.append(str(directory / f"dataset-ms-{partition}-0000-0001.parquet"))
    return SpectrumDataFrame(file_paths=paths, is_annotated=True, is_lazy=True)


def _selection(sdf: SpectrumDataFrame) -> list[list[bool]]:
    return [sdf._filter_series_per_file[fp].to_list() for fp in sdf._file_paths]


def test_files_of_equal_size_get_different_selections(tmp_path: Path) -> None:
    """Each file gets its own draw, not the same pattern repeated."""
    sdf = _native_sdf(tmp_path)
    assert sdf._is_native
    sdf.sample_subset(fraction=0.5, seed=42)
    first, second = _selection(sdf)
    assert first != second


@pytest.mark.parametrize("seed", [0, 42])
def test_a_seed_makes_the_selection_reproducible(tmp_path: Path, seed: int) -> None:
    """The same seed selects the same rows, including `seed=0`."""
    selections = []
    for run in ("a", "b"):
        directory = tmp_path / run
        directory.mkdir()
        sdf = _native_sdf(directory)
        sdf.sample_subset(fraction=0.5, seed=seed)
        selections.append(_selection(sdf))
    assert selections[0] == selections[1]


def test_different_seeds_select_different_rows(tmp_path: Path) -> None:
    """Changing the seed changes the selection."""
    selections = []
    for seed in (0, 1):
        directory = tmp_path / str(seed)
        directory.mkdir()
        sdf = _native_sdf(directory)
        sdf.sample_subset(fraction=0.5, seed=seed)
        selections.append(_selection(sdf))
    assert selections[0] != selections[1]


def test_the_fraction_is_respected(tmp_path: Path) -> None:
    """About `fraction` of the rows are kept, and `len` agrees with the filters."""
    sdf = _native_sdf(tmp_path)
    sdf.sample_subset(fraction=0.25, seed=0)
    kept = sum(sum(selection) for selection in _selection(sdf))
    assert 0.15 * 2 * ROWS_PER_FILE < kept < 0.35 * 2 * ROWS_PER_FILE
    assert len(sdf) == kept

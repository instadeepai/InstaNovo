"""SpectrumDataFrame over parquet shards: indexing, shuffling, filtering, saving and streaming."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from datasets import IterableDataset

from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet

PEPTIDES = ["PEPTIDE", "PEPTIDEK", "ACDEK", "GGGGR", "LLLLK", "MMMR", "SSSSK", "TTTTR", "WWK", "YYYR"]


def _frame(start: int, count: int, residue_set: ResidueSet | None = None) -> pl.DataFrame:
    """`count` annotated spectra, numbered from `start`, with a precursor m/z that fits the peptide."""
    peptides = [PEPTIDES[i % len(PEPTIDES)] for i in range(start, start + count)]
    if residue_set is None:
        precursor_mz = [500.0 + i for i in range(start, start + count)]
    else:
        precursor_mz = [residue_set.get_sequence_mass(p, 2) for p in peptides]
    return pl.DataFrame(
        {
            "scan_number": list(range(start, start + count)),
            "mz_array": [[100.0 + i, 200.0 + i] for i in range(start, start + count)],
            "intensity_array": [[1.0, 2.0] for _ in range(count)],
            "precursor_mz": precursor_mz,
            "precursor_charge": [2] * count,
            "sequence": peptides,
        }
    )


def _shards(tmp_path: Path, sizes: list[int], residue_set: ResidueSet | None = None) -> str:
    """Write consecutive shards of the given sizes, return a glob matching them."""
    start = 0
    for i, size in enumerate(sizes):
        _frame(start, size, residue_set).write_parquet(tmp_path / f"shard-{i}.parquet")
        start += size
    return str(tmp_path / "shard-*.parquet")


def _scans(rows: list[dict[str, Any]]) -> list[int]:
    return [row["scan_number"] for row in rows]


def test_indexing_reads_every_row_across_shards_of_different_sizes(tmp_path: Path) -> None:
    """Without shuffling, index i is row i, in shard order, whatever the shard sizes."""
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [2, 5, 3]), is_lazy=True, is_annotated=True)

    assert sdf._is_native
    assert len(sdf) == 10
    assert _scans([sdf[i] for i in range(len(sdf))]) == list(range(10))


def test_indexing_past_the_end_raises(tmp_path: Path) -> None:
    """An index past the last row raises IndexError."""
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [2]), is_lazy=True)

    with pytest.raises(IndexError):
        sdf[2]


def test_indexing_an_empty_dataset_raises(tmp_path: Path) -> None:
    """Indexing a dataset whose rows were all filtered out raises IndexError."""
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [2]), is_lazy=True)
    sdf.filter_rows(lambda row: False)

    with pytest.raises(IndexError, match="empty"):
        sdf[0]


@pytest.mark.parametrize("preshuffle", [False, True])
def test_shuffled_shards_yield_every_row_once_per_pass(tmp_path: Path, preshuffle: bool) -> None:
    """A shuffled pass over parquet shards returns every row exactly once, in a shuffled order."""
    np.random.seed(0)
    sdf = SpectrumDataFrame(
        file_paths=_shards(tmp_path, [3, 4, 5]),
        is_lazy=True,
        shuffle=True,
        preshuffle_across_shards=preshuffle,
        is_annotated=True,
    )

    first = _scans([sdf[i] for i in range(len(sdf))])
    second = _scans([sdf[i] for i in range(len(sdf))])

    assert sorted(first) == list(range(12))
    assert sorted(second) == list(range(12))
    assert first != list(range(12))


def test_preshuffle_mixes_rows_across_shards(tmp_path: Path) -> None:
    """Preshuffling rewrites the shards with rows from every input shard, keeping their sizes."""
    np.random.seed(0)
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [6, 6]), is_lazy=True, shuffle=True, preshuffle_across_shards=True)

    assert sdf._temp_directory is not None
    assert all(fp.startswith(sdf._temp_directory) for fp in sdf._file_paths)
    per_shard = [set(pl.read_parquet(fp)["scan_number"]) for fp in sdf._file_paths]
    assert sorted(len(s) for s in per_shard) == [6, 6]
    assert set().union(*per_shard) == set(range(12))
    assert per_shard[0] not in ({0, 1, 2, 3, 4, 5}, {6, 7, 8, 9, 10, 11})


def test_preshuffle_accepts_a_relative_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Shards named relative to the working directory preshuffle like absolute ones.

    The shards are rewritten into an absolute tempfile.mkdtemp(), and the cleanup that
    follows asks whether each original lies inside it. Comparing a relative original
    with that absolute directory used to raise ValueError, after every shuffled shard
    had already been written.
    """
    np.random.seed(0)
    _shards(tmp_path, [6, 6])
    monkeypatch.chdir(tmp_path)

    sdf = SpectrumDataFrame(file_paths="shard-*.parquet", is_lazy=True, shuffle=True, preshuffle_across_shards=True)

    assert sorted(_scans([sdf[i] for i in range(len(sdf))])) == list(range(12))
    # The originals lie outside the temp directory, so preshuffling leaves them alone.
    assert sorted(p.name for p in tmp_path.glob("shard-*.parquet")) == ["shard-0.parquet", "shard-1.parquet"]


def test_shuffled_in_memory_data_reshuffles_after_each_pass() -> None:
    """Shuffled in-memory data returns every row once per pass, and starts a new pass after the last row."""
    np.random.seed(0)
    sdf = SpectrumDataFrame(_frame(0, 6), shuffle=True)

    first = _scans([sdf[i] for i in range(6)])
    second = _scans([sdf[i] for i in range(6)])

    assert sorted(first) == sorted(second) == list(range(6))


@pytest.mark.parametrize("lazy", [False, True])
def test_filter_rows(tmp_path: Path, lazy: bool) -> None:
    """Filtered-out rows are neither counted nor returned."""
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [3, 4]), is_lazy=lazy, is_annotated=True)

    sdf.filter_rows(lambda row: row["scan_number"] % 2 == 0)

    assert len(sdf) == 4
    assert sorted(_scans([sdf[i] for i in range(len(sdf))])) == [0, 2, 4, 6]


def test_reset_filter_restores_the_filtered_rows(tmp_path: Path) -> None:
    """Resetting the filter brings back every row of the shards."""
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [3, 4]), is_lazy=True)
    sdf.filter_rows(lambda row: row["scan_number"] < 2)
    assert len(sdf) == 2

    sdf.reset_filter()

    assert len(sdf) == 7
    assert _scans([sdf[i] for i in range(7)]) == list(range(7))


def test_reset_filter_needs_parquet_shards() -> None:
    """In-memory data drops filtered rows, so there is no filter to reset."""
    sdf = SpectrumDataFrame(_frame(0, 2))

    with pytest.raises(NotImplementedError):
        sdf.reset_filter()


def test_sample_subset_of_shards_keeps_a_filtered_subset(tmp_path: Path) -> None:
    """Sampling parquet shards keeps a subset of the rows that passed the filter, in order."""
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [50, 50]), is_lazy=True)
    sdf.filter_rows(lambda row: row["scan_number"] >= 10)

    sdf.sample_subset(0.5, seed=0)

    scans = _scans([sdf[i] for i in range(len(sdf))])
    assert 0 < len(scans) < 90
    assert min(scans) >= 10
    assert scans == sorted(scans)


@pytest.mark.parametrize("lazy", [False, True])
def test_to_polars_drops_filtered_rows_and_names_the_experiment(tmp_path: Path, lazy: bool) -> None:
    """The collected frame leaves out filtered rows and names each row's experiment after its file."""
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [2, 3]), is_lazy=lazy)
    sdf.filter_rows(lambda row: row["scan_number"] != 1)

    df = sdf.to_polars(return_lazy=False)

    assert isinstance(df, pl.DataFrame)
    assert sorted(df["scan_number"].to_list()) == [0, 2, 3, 4]
    assert set(df["experiment_name"].to_list()) == {"shard-0", "shard-1"}


def test_to_polars_returns_a_lazy_frame_for_shards(tmp_path: Path) -> None:
    """Parquet shards read lazily convert to a LazyFrame."""
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [2, 3]), is_lazy=True)

    lf = sdf.to_polars()

    assert isinstance(lf, pl.LazyFrame)
    assert lf.collect().height == 5


@pytest.mark.parametrize("lazy", [False, True])
def test_save_writes_shards_that_load_back(tmp_path: Path, lazy: bool) -> None:
    """`save` splits the data into numbered shards of at most `max_shard_size` rows that `load` reads back."""
    source = tmp_path / "source"
    source.mkdir()
    sdf = SpectrumDataFrame(file_paths=_shards(source, [3, 4]), is_lazy=lazy, is_annotated=True)
    target = tmp_path / "saved"

    sdf.save(target, partition="train", name="demo", max_shard_size=3)

    files = sorted(p.name for p in target.iterdir())
    assert files == [f"dataset-demo-train-{i:04d}-0003.parquet" for i in range(3)]
    assert [pl.read_parquet(target / f).height for f in files] == [3, 3, 1]

    loaded = SpectrumDataFrame.load(str(target), name="demo", partition="train", is_annotated=True, lazy=False)
    assert sorted(loaded.to_polars(return_lazy=False)["scan_number"].to_list()) == list(range(7))


def test_save_of_lazy_shards_combines_small_files(tmp_path: Path) -> None:
    """Small input shards are combined into output shards of `max_shard_size` rows."""
    source = tmp_path / "source"
    source.mkdir()
    sdf = SpectrumDataFrame(file_paths=_shards(source, [2, 2, 2, 2]), is_lazy=True)
    target = tmp_path / "saved"

    sdf.save(target, max_shard_size=5)

    heights = [pl.read_parquet(p).height for p in sorted(target.iterdir())]
    assert heights == [5, 3]


def test_load_reads_a_directory_lazily(tmp_path: Path) -> None:
    """`load` of a directory reads only the shards named after the dataset and partition."""
    _frame(0, 3).write_parquet(tmp_path / "dataset-ms-default-0000-0001.parquet")
    _frame(3, 3).write_parquet(tmp_path / "other.parquet")

    sdf = SpectrumDataFrame.load(str(tmp_path))

    assert sdf.is_lazy
    assert len(sdf) == 3


@pytest.mark.parametrize("force_unified_schema", [False, True])
def test_to_dataset_streams_parquet_shards(tmp_path: Path, force_unified_schema: bool) -> None:
    """Parquet shards read lazily become a streaming dataset with every row."""
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [2, 3]), is_lazy=True)

    ds = sdf.to_dataset(force_unified_schema=force_unified_schema)

    assert isinstance(ds, IterableDataset)
    rows = list(ds)
    assert sorted(row["scan_number"] for row in rows) == list(range(5))
    assert rows[0]["mz_array"] == pytest.approx([100.0, 200.0])


def test_to_dataset_in_memory_from_shards(tmp_path: Path) -> None:
    """With `in_memory`, parquet shards become an in-memory dataset."""
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [2, 3]), is_lazy=True)

    ds = sdf.to_dataset(in_memory=True)

    assert sorted(ds["scan_number"]) == list(range(5))


def test_unified_schema_maps_polars_types(tmp_path: Path) -> None:
    """Each supported polars type maps to a datasets feature, the first file to name a column sets its type."""
    pl.DataFrame(
        {
            "text": ["a"],
            "int64": pl.Series([1], dtype=pl.Int64),
            "int32": pl.Series([1], dtype=pl.Int32),
            "float64": pl.Series([1.0], dtype=pl.Float64),
            "float32": pl.Series([1.0], dtype=pl.Float32),
            "list_f64": pl.Series([[1.0]], dtype=pl.List(pl.Float64)),
            "list_f32": pl.Series([[1.0]], dtype=pl.List(pl.Float32)),
            "list_i64": pl.Series([[1]], dtype=pl.List(pl.Int64)),
            "list_str": pl.Series([["a"]], dtype=pl.List(pl.Utf8)),
            "array_f64": pl.Series([[1.0]], dtype=pl.Array(pl.Float64, 1)),
            "array_f32": pl.Series([[1.0]], dtype=pl.Array(pl.Float32, 1)),
            "array_i64": pl.Series([[1]], dtype=pl.Array(pl.Int64, 1)),
            "unsupported": pl.Series([True]),
            "list_unsupported": pl.Series([[True]]),
            "array_unsupported": pl.Series([[True]], dtype=pl.Array(pl.Boolean, 1)),
        }
    ).write_parquet(tmp_path / "a.parquet")
    pl.DataFrame({"text": [1], "extra": ["b"]}).write_parquet(tmp_path / "b.parquet")

    schema = SpectrumDataFrame._get_unified_schema([str(tmp_path / "a.parquet"), str(tmp_path / "b.parquet")])

    assert {name: str(feature) for name, feature in schema.items()} == {
        "text": "Value('string')",
        "int64": "Value('int64')",
        "int32": "Value('int32')",
        "float64": "Value('float64')",
        "float32": "Value('float32')",
        "list_f64": "List(Value('float64'))",
        "list_f32": "List(Value('float32'))",
        "list_i64": "List(Value('int64'))",
        "list_str": "List(Value('string'))",
        "array_f64": "List(Value('float64'))",
        "array_f32": "List(Value('float32'))",
        "array_i64": "List(Value('int64'))",
        "extra": "Value('string')",
    }


@pytest.mark.parametrize("lazy", [False, True])
def test_check_values(tmp_path: Path, lazy: bool) -> None:
    """`check_values` is False when any value is out of range, a zero bound means no bound."""
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [2, 3]), is_lazy=lazy)

    assert sdf.check_values(400.0, 600.0, "precursor_mz")
    assert not sdf.check_values(400.0, 502.0, "precursor_mz")
    assert not sdf.check_values(501.0, 600.0, "precursor_mz")
    assert sdf.check_values(0, 0, "scan_number")


@pytest.mark.parametrize("lazy", [False, True])
def test_unique_sequences_and_vocabulary(tmp_path: Path, lazy: bool) -> None:
    """Unique sequences and their residues are read from every shard."""
    sdf = SpectrumDataFrame(file_paths=_shards(tmp_path, [2, 3]), is_lazy=lazy, is_annotated=True)

    assert sdf.get_unique_sequences() == {"PEPTIDE", "PEPTIDEK", "ACDEK", "GGGGR", "LLLLK"}
    assert sdf.get_vocabulary(list) == set("PEPTIDKACGRL")


def test_unannotated_data_has_no_sequences() -> None:
    """Sequence-based checks refuse unannotated data."""
    sdf = SpectrumDataFrame(_frame(0, 2))

    with pytest.raises(ValueError, match="Only annotated"):
        sdf.get_unique_sequences()
    with pytest.raises(ValueError, match="Only annotated"):
        sdf.get_vocabulary(list)
    with pytest.raises(ValueError, match="without annotations"):
        sdf.validate_precursor_mass(Metrics(ResidueSet({"A": 71.03711})))


@pytest.mark.parametrize("lazy", [False, True])
def test_validate_precursor_mass_counts_matches(tmp_path: Path, lazy: bool, default_residue_set: ResidueSet, caplog: Any) -> None:
    """The labels whose mass fits the precursor m/z are counted."""
    glob = _shards(tmp_path, [2, 3], default_residue_set)
    shard = pl.read_parquet(tmp_path / "shard-1.parquet")
    shard.with_columns(pl.when(pl.col("scan_number") == 4).then(1000.0).otherwise(pl.col("precursor_mz")).alias("precursor_mz")).write_parquet(
        tmp_path / "shard-1.parquet"
    )
    sdf = SpectrumDataFrame(file_paths=glob, is_lazy=lazy, is_annotated=True)

    assert sdf.validate_precursor_mass(Metrics(default_residue_set)) == 4


def test_validate_precursor_mass_raises_when_nothing_matches(default_residue_set: ResidueSet) -> None:
    """A dataset in which no label fits its precursor is rejected."""
    sdf = SpectrumDataFrame(_frame(0, 3), is_annotated=True)

    with pytest.raises(ValueError, match="None of the sequence labels"):
        sdf.validate_precursor_mass(Metrics(default_residue_set))


def test_repr_lists_the_attributes(tmp_path: Path) -> None:
    """`repr` lists every attribute, indenting frames and series under their name."""
    in_memory = SpectrumDataFrame(_frame(0, 3))
    lazy = SpectrumDataFrame(file_paths=_shards(tmp_path, [2, 3]), is_lazy=True)

    assert repr(in_memory).startswith("SpectrumDataFrame(\n\t_is_annotated =\n\t\tFalse")
    assert "\tdf =\n\t\tshape: (3, 6)" in repr(in_memory)
    assert "_filter_series_per_file =" in repr(lazy)


def test_preview_helpers() -> None:
    """Long lists in a preview are cut to their ends, and a lazy preview drops the shape of its first shard."""
    assert SpectrumDataFrame._truncate_list_repr("[1, 2, 3, 4, 5, 6, 7, 8] and [1, 2]") == "[1, 2, 3, ..., 6, 7, 8] and [1, 2]"
    sdf = SpectrumDataFrame(_frame(0, 1))
    assert sdf._strip_shape_info("Rows: 2\nColumns: 8\n$ a") == "Shape: unknown in lazy loading mode.\n$ a"

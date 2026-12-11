import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from datasets import Dataset
from numpy import array, nan
from psims.validation import validate

from instanovo.utils import data_handler
from instanovo.utils.data_handler import SpectrumDataFrame
from tests.conftest import reset_seed


def test_init() -> None:
    """Test spectrum data frame basic initialisation."""
    data = {
        "mz_array": [[7.84, 18.215, 20.8, 28.64, 66.6, 38.55, 29.81, 49.965, 51.25, 27.25]],
        "intensity_array": [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        "precursor_mz": [35.83],
        "precursor_charge": [2],
        "sequence": "ABCDEAAABC",
    }
    df = pl.DataFrame(data)
    sdf = SpectrumDataFrame(df)

    assert not sdf._is_annotated
    assert not sdf._has_predictions
    assert not sdf._is_lazy
    assert not sdf._shuffle
    assert sdf._max_shard_size == 100000
    assert sdf.executor is None
    assert sdf._temp_directory is None

    assert not sdf._is_native

    assert sdf.df is not None
    assert df.equals(sdf.df)

    assert sdf._current_index_in_file == (0)
    assert sdf._next_file_index == 0
    assert sdf._current_file is None
    assert sdf._current_file_len == 0
    assert sdf._current_file_position == 0


def test_properties() -> None:
    """Test spectrum data frame properties."""
    data = {
        "mz_array": [[7.84, 18.215, 20.8, 28.64, 66.6, 38.55, 29.81, 49.965, 51.25, 27.25]],
        "intensity_array": [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        "precursor_mz": [35.83],
        "precursor_charge": [2],
        "sequence": "ABCDEAAABC",
    }
    df = pl.DataFrame(data)
    sdf = SpectrumDataFrame(df)

    assert not sdf.is_annotated
    assert not sdf.has_predictions
    assert not sdf.is_lazy


def test_errors(tmp_path: Any, dir_paths: tuple[str, str]) -> None:
    """Test data handler error catching."""
    with pytest.raises(ValueError, match="Must specify either df or file_paths, both are None."):
        _ = SpectrumDataFrame()

    data = {
        "mz_array": [[7.84, 18.215, 20.8, 28.64, 66.6, 38.55, 29.81, 49.965, 51.25, 27.25]],
        "intensity_array": [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        "precursor_mz": [35.83],
        "precursor_charge": [2],
        "sequence": "ABCDEAAABC",
    }
    df = pl.DataFrame(data)

    with pytest.raises(ValueError, match="Must specify either df or file_paths, not both."):
        _ = SpectrumDataFrame(df=df, file_paths=str(tmp_path))

    _, data_dir = dir_paths
    with pytest.raises(
        ValueError,
        match=re.escape("Input must be a string (filepath or glob) or a list of file paths. Found directory."),
    ):
        _ = SpectrumDataFrame(file_paths=data_dir)


def test_spec_init(dir_paths: tuple[str, str]) -> None:
    """Test spectrum data frame specified initialisation."""
    _, data_dir = dir_paths

    sdf = SpectrumDataFrame(file_paths=data_dir + "/valid.ipc", is_annotated=True)

    assert not sdf._is_native
    assert sdf._file_paths == []


def test_lazy(dir_paths: tuple[str, str]) -> None:
    """Test spectrum data frame lazy loading."""
    _, data_dir = dir_paths

    sdf = SpectrumDataFrame(file_paths=data_dir + "/valid.ipc", is_annotated=True, is_lazy=True)

    assert sdf._is_native
    assert sdf._temp_directory is not None
    assert sdf._file_paths is not None

    sdf = SpectrumDataFrame(file_paths=data_dir + "/val*.ipc", is_annotated=True, is_lazy=True)

    assert sdf._is_native
    assert sdf._temp_directory is not None
    assert sdf._file_paths is not None

    assert isinstance(sdf.executor, ThreadPoolExecutor)
    assert sdf.loop is not None


def test_spec_init_parquet(dir_paths: tuple[str, str]) -> None:
    """A native Parquet file read eagerly is held in memory, with the same spectra as its `.ipc` copy."""
    _, data_dir = dir_paths

    sdf = SpectrumDataFrame(file_paths=data_dir + "/dataset-ms-valid-0000-0001.parquet", is_annotated=True)

    assert not sdf._is_native
    assert sdf._file_paths == []
    assert len(sdf) == 1937
    ipc = SpectrumDataFrame(file_paths=data_dir + "/valid.ipc", is_annotated=True)
    assert sdf.to_polars(return_lazy=False).equals(ipc.to_polars(return_lazy=False))


def test_lazy_parquet(dir_paths: tuple[str, str]) -> None:
    """A native Parquet file read lazily is used in place, without a converted temporary copy."""
    _, data_dir = dir_paths
    parquet_path = data_dir + "/dataset-ms-valid-0000-0001.parquet"

    for file_paths in (parquet_path, data_dir + "/dataset-ms-valid-*.parquet"):
        sdf = SpectrumDataFrame(file_paths=file_paths, is_annotated=True, is_lazy=True)

        assert sdf._is_native
        assert sdf._temp_directory is None
        assert [os.path.normpath(path) for path in sdf._file_paths] == [os.path.normpath(parquet_path)]
        assert len(sdf) == 1937

    assert isinstance(sdf.executor, ThreadPoolExecutor)
    assert sdf.loop is not None


def test_sanitise_peptides() -> None:
    """Test sanitise peptide sequence."""
    assert SpectrumDataFrame._sanitise_peptide("_ABC_") == "ABC"
    assert SpectrumDataFrame._sanitise_peptide(".ABC.") == "ABC"


def test_length() -> None:
    """Test get length."""
    data = {
        "mz_array": [[7.84, 18.215, 20.8, 28.64, 66.6, 38.55, 29.81, 49.965, 51.25, 27.25]],
        "intensity_array": [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        "precursor_mz": [35.83],
        "precursor_charge": [2],
        "sequence": "ABCDEAAABC",
    }
    df = pl.DataFrame(data)
    sdf = SpectrumDataFrame(df)

    assert len(sdf) == 1


def test_get_item() -> None:
    """Test fetching item at specified index."""
    data = {
        "mz_array": [
            [7.84, 18.215, 20.8, 28.64, 66.6, 38.55, 29.81, 49.965, 51.25, 27.25],
            [8.84, 19.215, 21.8, 29.64, 67.6, 39.55, 30.81, 50.965, 52.25, 28.25],
            [9.84, 20.215, 22.8, 30.64, 68.6, 40.55, 31.81, 51.965, 53.25, 29.25],
        ],
        "intensity_array": [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
            [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
        ],
        "precursor_mz": [35.83, 36.83, 37.83],
        "precursor_charge": [2, 3, 4],
        "sequence": ["ABCDEAAABC", "XYZVWXYZVW", "_MNOPQRSMNO_"],
    }
    df = pl.DataFrame(data)
    sdf = SpectrumDataFrame(df, is_annotated=True)

    assert sdf[2] == {
        "mz_array": [
            9.84,
            20.215,
            22.8,
            30.64,
            68.6,
            40.55,
            31.81,
            51.965,
            53.25,
            29.25,
        ],
        "intensity_array": [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
        "precursor_mz": 37.83,
        "precursor_charge": 4,
        "sequence": "MNOPQRSMNO",
    }

    reset_seed()
    sdf = SpectrumDataFrame(df, is_annotated=True, shuffle=True)
    assert sdf._current_index_in_file == 0
    assert sdf[1] == {
        "mz_array": [
            7.84,
            18.215,
            20.8,
            28.64,
            66.6,
            38.55,
            29.81,
            49.965,
            51.25,
            27.25,
        ],
        "intensity_array": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "precursor_mz": 35.83,
        "precursor_charge": 2,
        "sequence": "ABCDEAAABC",
    }


def test_check_type_spec() -> None:
    """Test data checker."""
    data: dict = {}
    df = pl.DataFrame(data)

    with pytest.raises(
        ValueError,
        match=("Columns missing! Missing columns: mz_array, intensity_array, precursor_mz, precursor_charge"),
    ):
        _ = SpectrumDataFrame(df)

    with pytest.raises(
        ValueError,
        match=("Columns missing! Missing columns: mz_array, intensity_array, precursor_mz, precursor_charge, sequence"),
    ):
        _ = SpectrumDataFrame(df, is_annotated=True)

    data = {
        "mz_array": [[7.84, 18.215, 20.8, 28.64, 66.6, 38.55, 29.81, 49.965, 51.25, 27.25]],
        "intensity_array": [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        "precursor_mz": [35.83],
        "precursor_charge": [2],
        "sequence": [""],
    }
    df = pl.DataFrame(data)

    with pytest.raises(
        ValueError,
        match=("Attempting to load annotated dataset, but some or all sequence annotations are missing."),
    ):
        _ = SpectrumDataFrame(df=df, is_annotated=True)


def test_parquet_init(dir_paths: tuple[str, str], tmp_path: Any) -> None:
    """Test spectrum data frame parquet creation and initialisation."""
    _, data_dir = dir_paths
    sdf = SpectrumDataFrame(
        file_paths=[data_dir + "/example.mgf"],
        is_annotated=True,
        is_lazy=False,
        shuffle=False,
        add_spectrum_id=True,
    )

    assert not sdf._is_native
    sdf.save(tmp_path, partition="example_mgf")

    expected_df = pd.DataFrame(
        {
            "scan_number": [1, 2, 3],
            "spectrum_index": [0, 1, 2],
            "sequence": ["FHHTIGGSR", "GPAGPQGPR", "TTVINM[15.99]PR"],
            "precursor_mass": [1010.501317140626, 1253.140739138673, 946.491246339844],
            "precursor_mz": [506.257934570313, 418.720855712891, 474.252899169922],
            "precursor_charge": [2, 3, 2],
            "retention_time": [100.0, 200.0, 300.0],
            "mz_array": [
                array([10.0, 20.0, 30.0, 40.0]),
                array([10.0, 20.0, 30.0, 40.0]),
                array([10.0, 20.0, 30.0, 40.0]),
            ],
            "intensity_array": [
                array([1.0, 1.5, 1.0, 1.5]),
                array([1.0, 1.5, 1.0, 1.5]),
                array([1.0, 1.5, 1.0, 1.5]),
            ],
            "experiment_name": ["example", "example", "example"],
            "spectrum_id": ["example:1", "example:2", "example:3"],
        }
    )

    path = tmp_path / "dataset-ms-example_mgf-0000-0001.parquet"
    df = pl.read_parquet(path).to_pandas()

    assert df.equals(expected_df)

    sdf = SpectrumDataFrame(
        file_paths=[str(path)],
        is_annotated=True,
        shuffle=True,
        is_lazy=True,
    )

    assert sdf._is_native

    sdf = SpectrumDataFrame(
        file_paths=[str(path)],
        is_annotated=True,
        shuffle=True,
        is_lazy=False,
    )

    assert not sdf._is_native


def test_mgf_to_parquet(dir_paths: tuple[str, str], tmp_path: Any) -> None:
    """Test mgf to parquet conversion with lazy loading."""
    _, data_dir = dir_paths
    sdf = SpectrumDataFrame(
        file_paths=[data_dir + "/example.mgf"],
        is_annotated=True,
        is_lazy=True,
        shuffle=False,
        add_spectrum_id=True,
    )

    sdf.save(tmp_path, partition="example_lazy_mgf")

    expected_df = pd.DataFrame(
        {
            "scan_number": [1, 2, 3],
            "spectrum_index": [0, 1, 2],
            "sequence": ["FHHTIGGSR", "GPAGPQGPR", "TTVINM[15.99]PR"],
            "precursor_mass": [1010.501317140626, 1253.140739138673, 946.491246339844],
            "precursor_mz": [506.257934570313, 418.720855712891, 474.252899169922],
            "precursor_charge": [2, 3, 2],
            "retention_time": [100.0, 200.0, 300.0],
            "mz_array": [
                array([10.0, 20.0, 30.0, 40.0]),
                array([10.0, 20.0, 30.0, 40.0]),
                array([10.0, 20.0, 30.0, 40.0]),
            ],
            "intensity_array": [
                array([1.0, 1.5, 1.0, 1.5]),
                array([1.0, 1.5, 1.0, 1.5]),
                array([1.0, 1.5, 1.0, 1.5]),
            ],
            "experiment_name": ["example", "example", "example"],
            "spectrum_id": ["example:1", "example:2", "example:3"],
        }
    )

    path = tmp_path / "dataset-ms-example_lazy_mgf-0000-0001.parquet"
    df = pl.read_parquet(path).to_pandas()

    assert df.equals(expected_df)


def test_mzml_to_parquet(dir_paths: tuple[str, str], tmp_path: Any) -> None:
    """Test mzml to parquet conversion."""
    _, data_dir = dir_paths
    sdf = SpectrumDataFrame(
        file_paths=[data_dir + "/example.mzML"],
        is_annotated=False,
        is_lazy=False,
        shuffle=False,
        add_spectrum_id=True,
    )
    sdf.save(tmp_path, partition="example_mzml")

    expected_df = pd.DataFrame(
        {
            "scan_number": [1],
            "spectrum_index": [0],
            "sequence": [""],
            "precursor_mass": [1010.501317140626],
            "precursor_mz": [506.257934570313],
            "precursor_charge": [2],
            "retention_time": [nan],
            "mz_array": [array([10.0, 20.0, 30.0, 40.0])],
            "intensity_array": [array([1.0, 1.5, 1.0, 1.5])],
            "experiment_name": ["example"],
            "spectrum_id": ["example:1"],
        }
    )

    df = pl.read_parquet(tmp_path / "dataset-ms-example_mzml-0000-0001.parquet").to_pandas()
    assert df.equals(expected_df)

    sdf = SpectrumDataFrame(
        file_paths=[data_dir + "/example.mzML"],
        is_annotated=False,
        is_lazy=True,
        shuffle=False,
        add_spectrum_id=True,
    )
    sdf.save(tmp_path, partition="example_lazy_mzml")

    df = pl.read_parquet(tmp_path / "dataset-ms-example_lazy_mzml-0000-0001.parquet").to_pandas()
    assert df.equals(expected_df)


def test_mgf_to_parquet_no_scan_number(dir_paths: tuple[str, str], tmp_path: Any) -> None:
    """Test mgf to parquet conversion where no scan number column is present."""
    _, data_dir = dir_paths
    sdf = SpectrumDataFrame(
        file_paths=[data_dir + "/test_sample.mgf"],
        is_annotated=False,
        is_lazy=False,
        shuffle=False,
        add_spectrum_id=True,
    )

    sdf.save(tmp_path, partition="example_mgf")
    df = pl.read_parquet(tmp_path / "dataset-ms-example_mgf-0000-0001.parquet")
    df = df.drop(["scan_number"]).write_parquet(tmp_path / "dataset-ms-example_mgf_no_scan_number-0000-0001.parquet")

    sdf = SpectrumDataFrame(
        file_paths=[str(tmp_path) + "/dataset-ms-example_mgf_no_scan_number-0000-0001.parquet"],
        is_annotated=False,
        is_lazy=False,
        shuffle=False,
        add_spectrum_id=True,
    )
    sdf.save(tmp_path, partition="example_mgf_no_scan_number")

    expected_df = pd.DataFrame(
        {
            "spectrum_index": [0],
            "sequence": ["DDCA"],
            "precursor_mass": [80.6906],
            "precursor_mz": [27.90414266666667],
            "precursor_charge": [3],
            "retention_time": [1.0],
            "mz_array": [
                array([0.0, 0.0, 0.0, 0.0, 15.262576, 15.737476000000001, 19.177476, 27.90414266666667, 32.227576, 36.102576, 37.267875999999994])
            ],
            "intensity_array": [array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0])],
            "experiment_name": ["test_sample"],
            "spectrum_id": ["test_sample:0"],
        }
    )

    df = pl.read_parquet(tmp_path / "dataset-ms-example_mgf_no_scan_number-0000-0001.parquet").to_pandas()
    assert df.equals(expected_df)


def test_mzxml_to_parquet(dir_paths: tuple[str, str], tmp_path: Any) -> None:
    """Test mzxml to parquet conversion."""
    _, data_dir = dir_paths
    sdf = SpectrumDataFrame(
        file_paths=[data_dir + "/example.mzxml"],
        is_annotated=False,
        is_lazy=False,
        shuffle=False,
        add_spectrum_id=True,
    )
    sdf.save(tmp_path, partition="example_mzxml")

    expected_df = pd.DataFrame(
        {
            "scan_number": [1],
            "spectrum_index": [0],
            "sequence": [""],
            "precursor_mass": [1010.501317140626],
            "precursor_mz": [506.257934570313],
            "precursor_charge": [2],
            "retention_time": [nan],
            "mz_array": [array([10.0, 30.0])],
            "intensity_array": [array([20.0, 40.0])],
            "experiment_name": ["example"],
            "spectrum_id": ["example:1"],
        }
    )

    df = pl.read_parquet(tmp_path / "dataset-ms-example_mzxml-0000-0001.parquet").to_pandas()
    assert df.equals(expected_df)

    sdf = SpectrumDataFrame(
        file_paths=[data_dir + "/example.mzxml"],
        is_annotated=False,
        is_lazy=True,
        shuffle=False,
        add_spectrum_id=True,
    )
    sdf.save(tmp_path, partition="example_lazy_mzxml")

    df = pl.read_parquet(tmp_path / "dataset-ms-example_lazy_mzxml-0000-0001.parquet").to_pandas()
    assert df.equals(expected_df)


@pytest.mark.parametrize("lazy", [False, True])
def test_out_of_range_counts(tmp_path: Any, lazy: bool) -> None:
    """Rows outside the range are counted per value, a missing value included. In-range rows are not."""
    df = pl.DataFrame(
        {
            "mz_array": [[100.0]] * 7,
            "intensity_array": [[1.0]] * 7,
            "precursor_mz": [500.0] * 7,
            "precursor_charge": [0, 0, 2, 3, 11, None, 2],
            "sequence": ["PEPK"] * 7,
        },
        schema_overrides={"precursor_charge": pl.Int64},
    )
    path = tmp_path / "data.parquet"
    df.write_parquet(path)
    sdf = SpectrumDataFrame.load(str(path), is_annotated=True, lazy=lazy)

    assert sdf.out_of_range_counts(1, 10, "precursor_charge") == {0: 2, 11: 1, None: 1}
    assert not sdf.check_values(1, 10, "precursor_charge")
    assert sdf.out_of_range_counts(0, 11, "precursor_charge") == {None: 1}


def _small_sdf() -> SpectrumDataFrame:
    """Build a three-row in-memory SpectrumDataFrame."""
    df = pl.DataFrame(
        {
            "mz_array": [[10.0, 20.0, 30.0], [11.0, 21.0], [12.0, 22.0, 32.0, 42.0]],
            "intensity_array": [[1.0, 2.0, 3.0], [1.0, 2.0], [1.0, 2.0, 3.0, 4.0]],
            "precursor_mz": [500.0, 600.0, 700.0],
            "precursor_charge": [2, 3, 4],
            "sequence": ["PEPTIDE", "PEPTIDEK", "PEPTIDER"],
        }
    )
    return SpectrumDataFrame(df)


def test_to_dataset_in_memory() -> None:
    """With in_memory=True the dataset has no backing files."""
    ds = _small_sdf().to_dataset(in_memory=True)

    assert ds.cache_files == []
    assert ds["sequence"] == ["PEPTIDE", "PEPTIDEK", "PEPTIDER"]


def test_to_dataset_disk_backed(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """With in_memory=False in-memory data is memory-mapped from a temp directory."""
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    cleanups: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        "instanovo.utils.data_handler.atexit.register",
        lambda fn, *args, **kwargs: cleanups.append((fn, args, kwargs)),
    )

    sdf = _small_sdf()
    expected = sdf.to_dataset(in_memory=True)

    # The disk-backed path goes from polars to Arrow without pandas.
    def no_pandas() -> None:
        raise AssertionError("to_pandas should not be called")

    monkeypatch.setattr(sdf, "to_pandas", no_pandas)
    ds = sdf.to_dataset(in_memory=False)
    assert isinstance(ds, Dataset)

    cleanups = [c for c in cleanups if c[0] is shutil.rmtree]
    assert len(cleanups) == 1
    cache_dirs = list(tmp_path.glob("instanovo_dataset_*"))
    assert len(cache_dirs) == 1
    cache_dir = cache_dirs[0]

    assert ds.cache_files
    assert all(f["filename"].startswith(str(cache_dir)) for f in ds.cache_files)
    assert ds.features == expected.features
    assert ds.to_dict() == expected.to_dict()

    # Derived datasets write their caches next to the source, not to RAM.
    filtered = ds.filter(lambda row: row["precursor_charge"] > 2)
    assert filtered["sequence"] == ["PEPTIDEK", "PEPTIDER"]
    assert filtered.cache_files
    assert all(f["filename"].startswith(str(cache_dir)) for f in filtered.cache_files)

    fn, args, kwargs = cleanups[0]
    fn(*args, **kwargs)
    assert not cache_dir.exists()


def test_to_dataset_disk_backed_batches_and_types() -> None:
    """Disk-backed data is written in batches and gets plain list and string types."""
    df = pl.DataFrame(
        {
            "mz_array": [[10.0, 20.0], [11.0], [12.0, 22.0, 32.0]],
            "fixed": pl.Series([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=pl.Array(pl.Float64, 2)),
            "scan_number": [1, None, 3],
            "sequence": ["PEPTIDE", "PEPTIDEK", "PEPTIDER"],
        }
    )

    ds = SpectrumDataFrame._to_disk_backed(df, batch_size=2)

    assert ds.data.schema == pa.schema(
        [
            pa.field("mz_array", pa.list_(pa.float64())),
            pa.field("fixed", pa.list_(pa.float64())),
            pa.field("scan_number", pa.int64()),
            pa.field("sequence", pa.string()),
        ]
    )
    assert ds.to_dict() == {
        "mz_array": [[10.0, 20.0], [11.0], [12.0, 22.0, 32.0]],
        "fixed": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        "scan_number": [1, None, 3],
        "sequence": ["PEPTIDE", "PEPTIDEK", "PEPTIDER"],
    }


def test_to_dataset_disk_backed_rejects_kwargs() -> None:
    """Disk-backed in-memory data has no `Dataset.from_pandas` call to pass kwargs to."""
    with pytest.raises(TypeError, match="preserve_index"):
        _small_sdf().to_dataset(in_memory=False, preserve_index=False)


def _spectra(scan_numbers: list[int] | None = None, retention_times: list[float | None] | None = None) -> pl.DataFrame:
    """Two annotated spectra, with scan numbers and retention times."""
    return pl.DataFrame(
        {
            "scan_number": scan_numbers if scan_numbers is not None else [3, 12],
            "sequence": ["PEPT[UNIMOD:21]IDE", "[UNIMOD:1]-ACDEK"],
            "precursor_mz": [500.25, 413.7023],
            "precursor_charge": [2, 3],
            "retention_time": retention_times if retention_times is not None else [90.5, 1234.125],
            "mz_array": [[100.0, 200.5, 300.25], [150.125, 250.0]],
            "intensity_array": [[10.0, 20.0, 30.5], [5.0, 0.0]],
        },
        schema_overrides={"retention_time": pl.Float64},
    )


def _read_back(path: str, is_annotated: bool = True) -> pl.DataFrame:
    sdf = SpectrumDataFrame(file_paths=[path], is_annotated=is_annotated, is_lazy=False, shuffle=False)
    return sdf.to_polars(return_lazy=False)


def _assert_round_trip(written: pl.DataFrame, read: pl.DataFrame, scan_numbers: list[int]) -> None:
    assert read["scan_number"].to_list() == scan_numbers
    assert read["sequence"].to_list() == written["sequence"].to_list()
    assert read["precursor_mz"].to_list() == pytest.approx(written["precursor_mz"].to_list())
    assert read["precursor_charge"].to_list() == written["precursor_charge"].to_list()
    assert read["retention_time"].to_list() == pytest.approx(written["retention_time"].to_list())
    for column in ("mz_array", "intensity_array"):
        for got, expected in zip(read[column].to_list(), written[column].to_list(), strict=True):
            assert got == pytest.approx(expected)


@pytest.mark.parametrize("extension", ["mzml", "mzxml"])
def test_write_round_trip(tmp_path: Any, extension: str) -> None:
    """A dataset written to mzML or mzXML loads back with the same spectra, sequences and scan numbers."""
    df = _spectra()
    path = str(tmp_path / f"spectra.{extension}")
    getattr(SpectrumDataFrame(df, is_annotated=True), f"write_{extension}")(path)
    _assert_round_trip(df, _read_back(path), scan_numbers=[3, 12])


@pytest.mark.parametrize("extension", ["mzml", "mzxml"])
def test_write_keeps_full_precision(tmp_path: Any, extension: str) -> None:
    """Peaks are written as 64-bit floats, so values that need double precision come back exactly."""
    df = _spectra().with_columns(
        pl.Series("mz_array", [[100.000000123456, 200.5, 300.25], [150.125, 250.0]]),
        pl.Series("intensity_array", [[1234567.891011, 20.0, 30.5], [5.0, 0.0]]),
    )
    path = str(tmp_path / f"spectra.{extension}")
    getattr(SpectrumDataFrame(df, is_annotated=True), f"write_{extension}")(path)
    read = _read_back(path)
    assert read["mz_array"].to_list()[0][0] == 100.000000123456
    assert read["intensity_array"].to_list()[0][0] == 1234567.891011


def test_write_mzml_is_schema_valid(tmp_path: Any) -> None:
    """A written mzML file validates against the indexed mzML schema."""
    path = str(tmp_path / "spectra.mzml")
    SpectrumDataFrame(_spectra(), is_annotated=True).write_mzml(path)
    valid, validator = validate(path)
    assert valid, list(validator.error_log)


@pytest.mark.parametrize(
    ("extension", "scan_numbers", "expected"),
    [
        ("mzml", [12, 3], [12, 3]),
        # Repeats are written as `index=<row>` ids, which state no scan number.
        ("mzml", [5, 5], [None, None]),
        ("mzxml", [5, 5], [1, 2]),
        ("mzxml", [0, 3], [1, 2]),
        ("mzxml", [12, 3], [1, 2]),
    ],
)
def test_write_scan_numbers(tmp_path: Any, extension: str, scan_numbers: list[int], expected: list[int]) -> None:
    """Scan numbers are kept when the format can hold them in row order, and replaced by positions otherwise.

    Repeats would give duplicate ids, mzXML numbers scans from 1, and mzXML readers sort scans by number.
    In mzML a repeat is written as an `index=<row>` id, which reads back with no scan number.
    """
    df = _spectra(scan_numbers=scan_numbers)
    path = str(tmp_path / f"spectra.{extension}")
    getattr(SpectrumDataFrame(df, is_annotated=True), f"write_{extension}")(path)
    _assert_round_trip(df, _read_back(path), scan_numbers=expected)


@pytest.mark.parametrize("extension", ["mzml", "mzxml"])
def test_write_unannotated_without_retention_time(tmp_path: Any, extension: str) -> None:
    """An unannotated dataset is written without sequences, and a missing retention time is left out."""
    df = _spectra(retention_times=[None, 60.0])
    path = str(tmp_path / f"spectra.{extension}")
    getattr(SpectrumDataFrame(df, is_annotated=False), f"write_{extension}")(path)
    read = _read_back(path, is_annotated=False)
    assert read["sequence"].to_list() == ["", ""]
    assert read["retention_time"].to_list()[1] == pytest.approx(60.0)
    assert read["retention_time"].to_list()[0] is None or read["retention_time"].is_nan().to_list()[0]


def test_validate_data_accepts_well_formed_spectra() -> None:
    """Well-formed annotated spectra pass every check."""
    assert SpectrumDataFrame(_spectra(), is_annotated=True).validate_data()


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("mz_array", [], "a missing or empty peak list"),
        ("mz_array", [100.0, 200.0], "m/z and intensity arrays of different lengths"),
        ("mz_array", [100.0, -1.0, 300.0], "an m/z that is not positive and finite"),
        ("mz_array", [100.0, float("nan"), 300.0], "an m/z that is not positive and finite"),
        ("intensity_array", [10.0, -0.5, 30.0], "an intensity that is negative or not finite"),
        ("intensity_array", [10.0, float("inf"), 30.0], "an intensity that is negative or not finite"),
        ("precursor_mz", 0.0, "a precursor m/z that is not positive and finite"),
        ("precursor_mz", None, "a precursor m/z that is not positive and finite"),
        ("precursor_charge", 0, "no precursor charge"),
        ("precursor_charge", None, "no precursor charge"),
        ("precursor_charge", -2, "a negative precursor charge"),
    ],
)
def test_validate_data_rejects(column: str, value: Any, message: str) -> None:
    """A spectrum failing one check makes the dataset invalid, and the log names the check and the count."""
    df = _spectra()
    values = df[column].to_list()
    values[0] = value
    df = df.with_columns(pl.Series(column, values, dtype=df.schema[column]))
    sdf = SpectrumDataFrame(df, is_annotated=True)
    with patch.object(data_handler.logger, "warning") as warning:
        assert not sdf.validate_data()
    logged = [call.args[0] for call in warning.call_args_list]
    assert f"1 of 2 spectra have {message}." in logged


def test_validate_data_reads_native_parquet(tmp_path: Any) -> None:
    """Validation runs on a dataset backed by Parquet files without loading it into memory first."""
    df = _spectra()
    df.write_parquet(tmp_path / "spectra.parquet")
    sdf = SpectrumDataFrame(file_paths=[str(tmp_path / "spectra.parquet")], is_annotated=True, is_lazy=True, shuffle=False)
    assert sdf.validate_data()


def _annotated_df(sequences: list[str | None]) -> pl.DataFrame:
    n = len(sequences)
    return pl.DataFrame(
        {
            "mz_array": [[100.0, 200.0]] * n,
            "intensity_array": [[1.0, 2.0]] * n,
            "precursor_mz": [500.0] * n,
            "precursor_charge": [2] * n,
            "sequence": pl.Series(sequences, dtype=pl.Utf8),
        }
    )


@pytest.mark.parametrize(
    ("sequences", "num_missing"),
    [
        (["PEPTIDEK", "None", "nan", "LESLIEK"], 2),
        (["PEPTIDEK", ""], 1),
        (["PEPTIDEK", "   "], 1),
        (["PEPTIDEK", "NaN", "<NA>", "null"], 3),
        (["PEPTIDEK", "__", ".."], 2),
        (["PEPTIDEK", None], 1),
    ],
)
@pytest.mark.parametrize("lazy", [False, True])
def test_annotated_load_rejects_missing_labels(sequences: list[str | None], num_missing: int, lazy: bool, tmp_path: Any) -> None:
    """Text placeholders for missing values and empty sequences are rejected as missing annotations, with a row count."""
    df = _annotated_df(sequences)
    expected = re.escape(f"{num_missing:,d} of {len(sequences):,d} rows")

    if lazy:
        path = tmp_path / "dataset-labels-test-0000-0001.parquet"
        df.write_parquet(path)
        with pytest.raises(ValueError, match=expected) as error:
            _ = SpectrumDataFrame(file_paths=[str(path)], is_annotated=True, is_lazy=True)
    else:
        with pytest.raises(ValueError, match=expected) as error:
            _ = SpectrumDataFrame(df=df, is_annotated=True, is_lazy=False)

    assert str(error.value).startswith("Attempting to load annotated dataset, but some or all sequence annotations are missing.")


def test_annotated_load_accepts_peptides_that_look_like_placeholders() -> None:
    """Only exact placeholders count as missing, peptides such as NAN are labels."""
    sdf = SpectrumDataFrame(df=_annotated_df(["NAN", "NONE", "_PEPTIDEK_"]), is_annotated=True, is_lazy=False)

    assert [sdf[i]["sequence"] for i in range(len(sdf))] == ["NAN", "NONE", "PEPTIDEK"]


@pytest.mark.parametrize("peptide", ["", "_", "."])
def test_sanitise_peptide_short_strings(peptide: str) -> None:
    """Strings too short to carry a wrapper are returned unchanged."""
    assert SpectrumDataFrame._sanitise_peptide(peptide) == peptide


def _write_mgf(path: Any, headers: list[list[str]]) -> str:
    blocks = []
    for header in headers:
        blocks.append("\n".join(["BEGIN IONS", *header, "PEPMASS=506.25", "CHARGE=2+", "100.0 1.0", "200.0 2.0", "END IONS"]))
    path.write_text("\n\n".join(blocks) + "\n")
    return str(path)


def test_mgf_scan_numbers_come_from_the_mgf(tmp_path: Any) -> None:
    """MGF scan numbers are read from SCANS or the TITLE, never from the spectrum's position."""
    source = _write_mgf(
        tmp_path / "run.mgf",
        [
            ["TITLE=SF_200217_U2OS_TiO2_HCD_OT_rep1.1501.1501.2"],
            ["TITLE=SF_200217_U2OS_TiO2_HCD_OT_rep1.1727.1727.4.dta"],
            ['TITLE=run.2001.2001.2 File:"run.raw", NativeID:"controllerType=0 controllerNumber=1 scan=2001"'],
            ["TITLE=anything", "SCANS=3105"],
            ["TITLE=run.10.10.2", "SCANS=3200-3202"],
            ["SCANS=3300, 3305"],
            ['TITLE=Spectrum 6 NativeID:"index=17"'],
            [],
            # A spectrum name in SCANS, as in some ProteomeTools-derived files: no scan number.
            ["TITLE=01296_A03_P013201_S00_N16_R1_2111", "SCANS=01296_A03_P013201_S00_N16_R1_2111"],
        ],
    )

    df = SpectrumDataFrame._df_from_mgf(source)

    assert df["scan_number"].to_list() == [1501, 1727, 2001, 3105, 3200, 3300, None, None, None]
    assert df["spectrum_index"].to_list() == list(range(9))


def test_spectrum_names_in_scans_do_not_collide(tmp_path: Any) -> None:
    """Spectrum names in SCANS sharing their leading digits are identified by position, not as one scan."""
    names = ["01296_A03_P013201_S00_N16_R1_2111", "01296_A03_P013201_S00_N16_R1_2141"]
    source = _write_mgf(tmp_path / "run.mgf", [[f"TITLE={name}", f"SCANS={name}"] for name in names])

    sdf = SpectrumDataFrame(file_paths=[source], is_lazy=False, add_spectrum_id=True)
    df = sdf.df
    assert df is not None

    assert df["scan_number"].to_list() == [None, None]
    assert df["spectrum_id"].to_list() == ["run:0", "run:1"]


def test_mgf_spectrum_id_uses_scan_or_index(tmp_path: Any) -> None:
    """The spectrum_id names the scan when there is one, and the position in the file otherwise."""
    source = _write_mgf(tmp_path / "run.mgf", [["SCANS=1501"], ["TITLE=no scan here"]])

    sdf = SpectrumDataFrame(file_paths=[source], is_lazy=False, add_spectrum_id=True)
    df = sdf.df
    assert df is not None

    assert df["scan_number"].to_list() == [1501, None]
    assert df["spectrum_index"].to_list() == [0, 1]
    assert df["spectrum_id"].to_list() == ["run:1501", "run:1"]


@pytest.mark.parametrize(
    ("native_id", "expected"),
    [
        ("1501", 1501),
        ("controllerType=0 controllerNumber=1 scan=1501", 1501),
        ("sample=1 period=1 cycle=812 experiment=3", None),
        ("merged=102 frame=5 scanStart=1 scanEnd=10", None),
        ("index=17", None),
        ("", None),
    ],
)
def test_parse_scan_number(native_id: str, expected: int | None) -> None:
    """Only a native ID that states a scan gives a scan number."""
    assert SpectrumDataFrame._parse_scan_number(native_id) == expected


def test_spectrum_id_is_unique_when_a_scan_number_repeats(tmp_path: Any) -> None:
    """A file may give two spectra the same SCANS, and the ids must still tell them apart.

    Refinement builds one prediction per `spectrum_id`, so spectra sharing an id would all
    take whichever prediction was read last and the rest would be lost without a word.
    """
    source = _write_mgf(tmp_path / "run.mgf", [["SCANS=1501"], ["SCANS=1501"], ["SCANS=1501"]])

    sdf = SpectrumDataFrame(file_paths=[source], is_lazy=False, add_spectrum_id=True)
    df = sdf.df
    assert df is not None

    assert df["scan_number"].to_list() == [1501, 1501, 1501]
    assert df["spectrum_id"].to_list() == ["run:1501", "run:1501#2", "run:1501#3"]


def test_spectrum_id_is_unique_when_a_position_meets_a_scan_number(tmp_path: Any) -> None:
    """A spectrum with no scan number falls back to a position another spectrum may own.

    The second spectrum here has no scan number and sits at position 1, the first spectrum's
    scan number is 1. Both would be `run:1` were repeats not suffixed.
    """
    source = _write_mgf(tmp_path / "run.mgf", [["SCANS=1"], ["TITLE=no scan here"]])

    sdf = SpectrumDataFrame(file_paths=[source], is_lazy=False, add_spectrum_id=True)
    df = sdf.df
    assert df is not None

    assert df["scan_number"].to_list() == [1, None]
    assert df["spectrum_id"].to_list() == ["run:1", "run:1#2"]


def test_csv_round_trip(tmp_path: Any) -> None:
    """`write_csv` output loads back with `load_csv`, peak lists included, to full precision."""
    df = _spectra().with_columns(pl.Series("mz_array", [[100.000000123456, 200.5, 300.25], [150.125, 250.0]]))
    path = str(tmp_path / "spectra.csv")
    SpectrumDataFrame(df, is_annotated=True).write_csv(path)

    read = SpectrumDataFrame.load_csv(path, annotated=True).to_polars(return_lazy=False)
    assert isinstance(read, pl.DataFrame)
    for column in ("mz_array", "intensity_array"):
        assert read[column].to_list() == df[column].to_list()
    assert read["sequence"].to_list() == df["sequence"].to_list()
    assert read["precursor_mz"].to_list() == df["precursor_mz"].to_list()


def test_csv_round_trip_through_file_paths(tmp_path: Any) -> None:
    """A CSV that `write_csv` wrote also loads as input files, lazily or not."""
    df = _spectra()
    path = str(tmp_path / "spectra.csv")
    SpectrumDataFrame(df, is_annotated=True).write_csv(path)

    for is_lazy in (False, True):
        read = SpectrumDataFrame(file_paths=path, is_annotated=True, is_lazy=is_lazy).to_polars(return_lazy=False)
        assert isinstance(read, pl.DataFrame)
        assert read["mz_array"].to_list() == df["mz_array"].to_list()


def test_csv_writes_peak_lists_as_json_arrays(tmp_path: Any) -> None:
    """Peak lists are list literals in the CSV, which JSON reads, and a missing list is an empty cell."""
    df = pl.DataFrame(
        {"mz_array": [[100.5, 200.25], None], "intensity_array": [[1.0, 2.0], None], "precursor_mz": [500.0, 600.0], "precursor_charge": [2, 3]}
    )
    path = tmp_path / "spectra.csv"
    SpectrumDataFrame(df).write_csv(str(path))

    written = pl.read_csv(path)
    assert written["mz_array"].to_list() == ["[100.5, 200.25]", None]


def test_str_of_a_frame_built_from_a_dataframe() -> None:
    """`str()` previews an in-memory frame, which has no input files."""
    text = str(_small_sdf())

    assert text.startswith("<SpectrumDataFrame | Lazy Loaded: No>")
    assert "Rows: 3" in text
    assert "precursor_mz" in text


@pytest.mark.parametrize("is_lazy", [False, True], ids=["eager", "lazy"])
def test_str_of_a_frame_read_from_files(dir_paths: tuple[str, str], is_lazy: bool) -> None:
    """`str()` previews a frame read from files, eagerly or lazily, on the installed polars."""
    _, data_dir = dir_paths
    sdf = SpectrumDataFrame(file_paths=data_dir + "/valid.ipc", is_annotated=True, is_lazy=is_lazy)

    text = str(sdf)

    assert text.startswith(f"<SpectrumDataFrame | Lazy Loaded: {'Yes' if is_lazy else 'No'}>")
    assert "mz_array" in text
    # A lazy frame previews only its first file, so it leaves out a row count that would mislead.
    assert ("Rows:" in text) != is_lazy


def test_hf_globs_expand_on_the_hub_and_keep_their_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """An ``hf://`` glob is matched in the Hugging Face repository, and Polars gets ``hf://`` paths to read in place."""
    import huggingface_hub

    asked: list[str] = []

    class FakeHfFileSystem:
        def glob(self, path: str) -> list[str]:
            asked.append(path)
            return [f"datasets/org/name@rev/train/train_{i}.parquet" for i in (2, 0, 1)]

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", FakeHfFileSystem)

    paths = SpectrumDataFrame._convert_file_paths("hf://datasets/org/name@rev/train/train_*.parquet")

    assert asked == ["datasets/org/name@rev/train/train_*.parquet"]
    assert paths == [f"hf://datasets/org/name@rev/train/train_{i}.parquet" for i in (0, 1, 2)]
    assert SpectrumDataFrame._convert_file_paths(["hf://datasets/org/name@rev/valid.parquet"]) == ["hf://datasets/org/name@rev/valid.parquet"]


def test_resetting_the_filter_counts_rows_from_file_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """reset_filter sizes each file's filter without reading its rows, which matters for files read over the network."""
    path = tmp_path / "data.parquet"
    pl.DataFrame(
        {
            "sequence": ["PEPTIDEK"] * 5,
            "mz_array": [[100.0, 200.0]] * 5,
            "intensity_array": [[1.0, 2.0]] * 5,
            "precursor_mz": [450.0] * 5,
            "precursor_charge": [2] * 5,
        }
    ).write_parquet(path)
    sdf = SpectrumDataFrame(file_paths=str(path), is_lazy=True)
    collected: list[int] = []
    original = pl.LazyFrame.collect

    def counting_collect(self: pl.LazyFrame, *args: Any, **kwargs: Any) -> pl.DataFrame:
        frame = original(self, *args, **kwargs)
        collected.append(frame.width)
        return frame

    monkeypatch.setattr(pl.LazyFrame, "collect", counting_collect)
    sdf.reset_filter()

    assert len(sdf._filter_series_per_file[str(path)]) == 5
    assert collected == [1]


def _labelled_spectra(sequences: list[str]) -> pl.DataFrame:
    """Annotated spectra with the given labels and minimal peaks."""
    n = len(sequences)
    return pl.DataFrame(
        {
            "sequence": sequences,
            "mz_array": [[100.0, 200.0]] * n,
            "intensity_array": [[1.0, 2.0]] * n,
            "precursor_mz": [500.0] * n,
            "precursor_charge": [2] * n,
        }
    )


def test_get_sequence_counts_in_memory() -> None:
    """Each distinct label with its number of spectra."""
    sdf = SpectrumDataFrame(_labelled_spectra(["PEPTIDEK", "PEPTIDEK", "ACDK"]), is_annotated=True)
    counts = dict(sdf.get_sequence_counts().iter_rows())
    assert counts == {"PEPTIDEK": 2, "ACDK": 1}


def test_get_sequence_counts_native_sums_files_and_honours_filters(tmp_path: Path) -> None:
    """Counts add up across files, and rows dropped by a filter aren't counted."""
    _labelled_spectra(["PEPTIDEK", "ACDK", "ACDK"]).write_parquet(tmp_path / "a.parquet")
    _labelled_spectra(["PEPTIDEK", "MMK"]).write_parquet(tmp_path / "b.parquet")
    sdf = SpectrumDataFrame(file_paths=str(tmp_path / "*.parquet"), is_annotated=True)
    assert dict(sdf.get_sequence_counts().iter_rows()) == {"PEPTIDEK": 2, "ACDK": 2, "MMK": 1}

    sdf.filter_rows(lambda row: row["sequence"] != "ACDK")
    assert dict(sdf.get_sequence_counts().iter_rows()) == {"PEPTIDEK": 2, "MMK": 1}


def test_eager_to_polars_keeps_the_source_file_of_converted_input(dir_paths: tuple[str, str]) -> None:
    """A lazily read MGF is converted to temporary parquet, collecting it eagerly still names the MGF."""
    _, data_dir = dir_paths
    mgf_path = data_dir + "/example.mgf"
    sdf = SpectrumDataFrame(file_paths=[mgf_path], is_lazy=True, add_source_file_column=True)

    lazy_sources = cast(pl.LazyFrame, sdf.to_polars(return_lazy=True)).collect()["source_file"].unique().to_list()
    eager_sources = sdf.to_polars(return_lazy=False)["source_file"].unique().to_list()

    assert eager_sources == lazy_sources
    assert len(eager_sources) == 1
    assert eager_sources[0].endswith("example.mgf")


def test_eager_to_polars_names_parquet_input_without_a_source_file(dir_paths: tuple[str, str], tmp_path: Any) -> None:
    """Parquet input without a source_file column gets its own path."""
    _, data_dir = dir_paths
    parquet_path = str(tmp_path / "spectra.parquet")
    pl.read_ipc(data_dir + "/valid.ipc").drop("source_file", strict=False).write_parquet(parquet_path)
    sdf = SpectrumDataFrame(file_paths=[parquet_path], is_annotated=True, is_lazy=True, add_source_file_column=True)

    assert sdf.to_polars(return_lazy=False)["source_file"].unique().to_list() == [parquet_path]

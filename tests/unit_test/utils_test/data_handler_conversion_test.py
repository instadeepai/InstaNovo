"""HuggingFace and CSV conversions of SpectrumDataFrame give the same data as the pandas conversions.

`to_pandas` and `from_pandas` stay part of the public API, so each test compares against the
dataset or frame built through them in the same run.
"""

from __future__ import annotations

import ast
import atexit
import functools
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from datasets import Dataset, Features, IterableDataset, Value
from polars.testing import assert_frame_equal

from instanovo.utils.data_handler import SpectrumDataFrame

EXAMPLE_DATA = Path("tests/instanovo_test_resources/example_data")


def _with_missing_values() -> pl.DataFrame:
    """Three spectra plus a column of every kind the conversions treat specially."""
    spectra = pl.concat(
        [pl.read_ipc(EXAMPLE_DATA / "test_sample_2.ipc"), pl.read_ipc(EXAMPLE_DATA / "test_sample.ipc")],
        how="vertical",
    )
    return spectra.with_columns(
        pl.Series("int_with_null", [1, None, 3]),
        pl.Series("int32_with_null", [1, None, 3], dtype=pl.Int32),
        pl.Series("uint8", [1, 2, 3], dtype=pl.UInt8),
        pl.Series("float_with_nan", [1.5, float("nan"), None]),
        pl.Series("float32_with_null", [1.5, None, 2.5], dtype=pl.Float32),
        pl.Series("string_with_null", ["a", None, ""]),
        pl.Series("bool_with_null", [True, None, False]),
        pl.Series("list_float_with_nan", [[1.0, float("nan")], None, []]),
        pl.Series("list_int_with_null", [[1, None], [2], []]),
        pl.Series("list_int", [[1], [2, 3], []]),
        pl.Series("list_string", [["a"], ["b", None], []]),
        pl.Series("array", [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=pl.Array(pl.Float64, 2)),
        pl.Series("categorical", ["x", "y", "x"], dtype=pl.Categorical),
        pl.Series("all_null", [None, None, None]),
    )


@functools.cache
def _native_parquet() -> str:
    """A parquet shard this test writes for itself, so loading it needs no conversion.

    Written to a temporary directory rather than read out of the shared resource
    directory. A shard left there by `transformer_test/predict_test.py` made this case
    depend on test order: it passed wherever that test had already run, and failed on a
    clean checkout, which is what CI gets.
    """
    directory = Path(tempfile.mkdtemp(prefix="instanovo-conversion-"))
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    _load(str(EXAMPLE_DATA / "test_sample_2.ipc"), lazy=False).save(directory, partition="conversion")
    shards = sorted(directory.glob("*.parquet"))
    assert shards, "SpectrumDataFrame.save wrote no parquet shard"
    return str(shards[0])


def _load(source: str | list[str], lazy: bool) -> SpectrumDataFrame:
    return SpectrumDataFrame.load(source, lazy=lazy, is_annotated=False, add_spectrum_id=True, add_source_file_column=True)


# `lazy=True` converts the input to parquet shards and reads them natively.
SPECTRUM_DATA_FRAMES: dict[str, Callable[[], SpectrumDataFrame]] = {
    "ipc": lambda: _load(str(EXAMPLE_DATA / "test_sample_2.ipc"), lazy=False),
    "mgf": lambda: _load(str(EXAMPLE_DATA / "example.mgf"), lazy=False),
    "mzml": lambda: _load(str(EXAMPLE_DATA / "example.mzML"), lazy=False),
    # The mgf file has no evidence_index, so the combined column holds nulls.
    "ipc_and_mgf": lambda: _load([str(EXAMPLE_DATA / "test_sample_2.ipc"), str(EXAMPLE_DATA / "test_sample.mgf")], lazy=False),
    "missing_values": lambda: SpectrumDataFrame.from_polars(_with_missing_values()),
    "native_ipc_and_mgf": lambda: _load([str(EXAMPLE_DATA / "test_sample_2.ipc"), str(EXAMPLE_DATA / "test_sample.mgf")], lazy=True),
    "native_parquet": lambda: _load(_native_parquet(), lazy=True),
}


def _plain_strings(arrow_type: pa.DataType) -> pa.DataType:
    if pa.types.is_large_string(arrow_type):
        return pa.string()
    if pa.types.is_list(arrow_type):
        return pa.list_(_plain_strings(arrow_type.value_type))
    return arrow_type


def _with_plain_strings(features: Features) -> Features:
    """`features` with `large_string` read as `string`.

    pandas 3 stores strings as `large_string` and pandas 2 as `string`, `to_dataset` gives `string` with either.
    """
    return Features.from_arrow_schema(pa.schema([pa.field(field.name, _plain_strings(field.type)) for field in features.arrow_schema]))


def _in_memory(dataset: Dataset | IterableDataset) -> Dataset:
    assert isinstance(dataset, Dataset)
    return dataset


def _to_pandas(dataset: Dataset) -> pd.DataFrame:
    df = dataset.to_pandas()
    assert isinstance(df, pd.DataFrame)
    return df


def _assert_datasets_equal(actual: Dataset, expected: Dataset) -> None:
    assert actual.column_names == expected.column_names
    assert actual.features == _with_plain_strings(expected.features)
    assert actual.to_dict() == expected.to_dict()


@pytest.mark.parametrize("name", list(SPECTRUM_DATA_FRAMES))
@pytest.mark.parametrize("in_memory", [False, True])
def test_to_dataset_matches_from_pandas(name: str, in_memory: bool) -> None:
    """Same rows, columns, order and features as `Dataset.from_pandas(sdf.to_pandas())`."""
    sdf = SPECTRUM_DATA_FRAMES[name]()
    if sdf.is_lazy and not in_memory:
        pytest.skip("lazy frames stream their parquet shards through `load_dataset`")

    _assert_datasets_equal(_in_memory(sdf.to_dataset(in_memory=in_memory)), Dataset.from_pandas(sdf.to_pandas()))


def test_to_dataset_keeps_requested_features() -> None:
    """Features passed by the caller win over the inferred ones."""
    sdf = _load(str(EXAMPLE_DATA / "test_sample_2.ipc"), lazy=False)
    expected = Dataset.from_pandas(sdf.to_pandas())
    features = expected.features.copy()
    features["precursor_charge"] = Value("int32")

    dataset = sdf.to_dataset(in_memory=True, features=features)

    assert dataset.features == features
    assert dataset["precursor_charge"] == expected["precursor_charge"]


DATASETS: dict[str, Callable[[], Dataset]] = {
    "from_pandas": lambda: Dataset.from_pandas(_with_missing_values().to_pandas()),
    # Large string and list types, nulls in integer columns, NaN and fixed-size lists.
    "from_polars": lambda: Dataset.from_polars(_with_missing_values().drop("categorical")),
    "to_dataset": lambda: SpectrumDataFrame.from_polars(_with_missing_values()).to_dataset(in_memory=True),
    "mgf": lambda: _load(str(EXAMPLE_DATA / "example.mgf"), lazy=False).to_dataset(in_memory=True),
}


@pytest.mark.parametrize("name", list(DATASETS))
def test_from_huggingface_matches_from_pandas(name: str) -> None:
    """Same rows, columns, order and dtypes as `SpectrumDataFrame.from_pandas(dataset.to_pandas())`."""
    dataset = DATASETS[name]()

    actual = SpectrumDataFrame.from_huggingface(dataset).to_polars(return_lazy=False)
    expected = SpectrumDataFrame.from_pandas(_to_pandas(dataset)).to_polars(return_lazy=False)

    assert isinstance(actual, pl.DataFrame)
    assert isinstance(expected, pl.DataFrame)
    assert_frame_equal(actual, expected)


@pytest.mark.parametrize("name", list(SPECTRUM_DATA_FRAMES))
def test_round_trip_through_huggingface(name: str) -> None:
    """`to_dataset` then `from_huggingface` gives the frame the pandas round trip gives."""
    sdf = SPECTRUM_DATA_FRAMES[name]()

    actual = SpectrumDataFrame.from_huggingface(sdf.to_dataset(in_memory=True)).to_polars(return_lazy=False)
    expected = SpectrumDataFrame.from_pandas(_to_pandas(Dataset.from_pandas(sdf.to_pandas()))).to_polars(return_lazy=False)

    assert isinstance(actual, pl.DataFrame)
    assert isinstance(expected, pl.DataFrame)
    assert_frame_equal(actual, expected)


def test_write_csv(tmp_path: Path) -> None:
    """Scalar columns hold the values `to_pandas().to_csv` writes, list columns are Python literals."""
    sdf = SpectrumDataFrame.from_polars(_with_missing_values())
    sdf.write_csv(str(tmp_path / "spectra.csv"))

    written = pl.read_csv(tmp_path / "spectra.csv")
    assert sdf.df is not None
    df = SpectrumDataFrame._strip_extension_types(sdf.df)
    list_columns = [name for name, dtype in df.schema.items() if dtype.is_nested()]
    scalars = [name for name in df.columns if name not in list_columns]

    sdf.to_pandas()[scalars].to_csv(tmp_path / "scalars.csv", index=False)
    assert written.columns == df.columns
    assert_frame_equal(written.select(scalars), pl.read_csv(tmp_path / "scalars.csv"))

    for name in list_columns:
        values = df[name].to_list()
        parsed = [None if cell is None else ast.literal_eval(cell.replace("nan", "None")) for cell in written[name]]
        expected = [None if value is None else [None if v != v else v for v in value] for value in values]
        assert parsed == expected, name

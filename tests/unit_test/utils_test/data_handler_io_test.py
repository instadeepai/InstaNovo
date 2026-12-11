"""SpectrumDataFrame readers and writers for each input format."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
import pytest
from datasets import Dataset

from instanovo.utils.data_handler import SpectrumDataFrame

DATA_DIR = Path("tests/instanovo_test_resources/example_data")
EXAMPLE_SEQUENCES = ["FHHTIGGSR", "GPAGPQGPR", "TTVINM[15.99]PR"]


def _spectra() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "sequence": ["PEPTIDE", "ACDEK"],
            "precursor_mz": [400.5, 300.25],
            "precursor_charge": [2, 3],
            "retention_time": [10.0, 20.0],
            "mz_array": [[100.0, 200.0], [150.0, 250.0, 350.0]],
            "intensity_array": [[1.0, 2.0], [3.0, 4.0, 5.0]],
        }
    )


def _as_plain(df: pl.DataFrame) -> pl.DataFrame:
    return SpectrumDataFrame._strip_extension_types(df)


def test_load_mgf() -> None:
    """`load_mgf` reads every spectrum with its scan number, charge and precursor m/z."""
    sdf = SpectrumDataFrame.load_mgf(str(DATA_DIR / "example.mgf"))

    df = sdf.to_polars(return_lazy=False)
    assert len(sdf) == 3
    assert df["scan_number"].to_list() == [1, 2, 3]
    assert _as_plain(df)["precursor_charge"].to_list() == [2, 3, 2]
    assert _as_plain(df)["precursor_mz"].to_list() == pytest.approx([506.257934570313, 418.720855712891, 474.252899169922])


@pytest.mark.parametrize("filename", ["example.mzML", "example.mzxml"])
def test_load_mzml_and_mzxml(filename: str) -> None:
    """`load_mzml` and `load_mzxml` read every spectrum with its charge and peaks."""
    load = SpectrumDataFrame.load_mzml if filename.endswith("mzML") else SpectrumDataFrame.load_mzxml

    sdf = load(str(DATA_DIR / filename))

    df = _as_plain(sdf.to_polars(return_lazy=False))
    assert len(sdf) == 1
    assert df["precursor_charge"].to_list() == [2]
    assert df["precursor_mz"].to_list() == pytest.approx([506.257934570313])
    assert len(df["mz_array"].to_list()[0]) == len(df["intensity_array"].to_list()[0]) > 0


def test_load_ipc_renames_modified_sequence(tmp_path: Path) -> None:
    """`load_ipc` reads a `modified_sequence` column as the sequence."""
    path = tmp_path / "spectra.ipc"
    _spectra().rename({"sequence": "modified_sequence"}).write_ipc(path)

    sdf = SpectrumDataFrame.load_ipc(str(path), is_annotated=True)

    assert sdf.is_annotated
    assert [sdf[i]["sequence"] for i in range(2)] == ["PEPTIDE", "ACDEK"]


def test_load_csv_maps_columns_before_checking_them(tmp_path: Path) -> None:
    """`load_csv` renames columns with the given mapping, and requires the peak lists, which CSV cannot hold."""
    path = tmp_path / "spectra.csv"
    pl.DataFrame({"peptide": ["PEPTIDE"], "mz": [400.5], "z": [2]}).write_csv(path)

    with pytest.raises(ValueError, match="Missing columns: mz_array, intensity_array$"):
        SpectrumDataFrame.load_csv(str(path), column_mapping={"peptide": "sequence", "mz": "precursor_mz", "z": "precursor_charge"}, annotated=True)


def test_load_parquet_maps_a_column_onto_an_existing_one(tmp_path: Path) -> None:
    """A mapped column whose new name a file already has fills that column's nulls, as prediction loads files."""
    path = tmp_path / "spectra.parquet"
    _spectra().with_columns(pl.Series("scan_number", [None, 7]), pl.Series("Scan number", [5, None])).write_parquet(path)

    sdf = SpectrumDataFrame.load(
        str(path),
        lazy=False,
        is_annotated=True,
        column_mapping={"Scan number": "scan_number"},
        shuffle=False,
        add_spectrum_id=True,
        add_source_file_column=True,
    )

    df = sdf.to_polars(return_lazy=False)
    assert "Scan number" not in df.columns
    assert df["scan_number"].to_list() == [5, 7]
    assert df["spectrum_id"].to_list() == ["spectra:5", "spectra:7"]


def test_map_columns_onto_an_existing_column() -> None:
    """Where both columns hold a value the existing one is kept, and values that can't be cast are an error."""
    df = pl.DataFrame({"scan_number": [1, None, 3], "Scan number": [9, 2, None]})

    mapped = SpectrumDataFrame._map_columns(df, {"Scan number": "scan_number"})

    assert mapped.columns == ["scan_number"]
    assert mapped["scan_number"].to_list() == [1, 2, 3]
    with pytest.raises(ValueError, match="can't be cast to Int64"):
        SpectrumDataFrame._map_columns(pl.DataFrame({"scan_number": [1], "Scan number": ["F1:3"]}), {"Scan number": "scan_number"})


def test_map_columns_two_names_onto_one() -> None:
    """Two input names mapped onto one column both fill it, the first mapped first."""
    df = pl.DataFrame({"Mass values": [[100.0], None], "Mass spectrum": [None, [200.0]]})

    mapped = SpectrumDataFrame._map_columns(df, {"Mass values": "mz_array", "Mass spectrum": "mz_array"})

    assert mapped.columns == ["mz_array"]
    assert mapped["mz_array"].to_list() == [[100.0], [200.0]]


def test_write_csv(tmp_path: Path) -> None:
    """`write_csv` writes one row per spectrum."""
    path = tmp_path / "out.csv"

    SpectrumDataFrame(_spectra(), is_annotated=True).write_csv(str(path))

    written = pl.read_csv(path)
    assert written["sequence"].to_list() == ["PEPTIDE", "ACDEK"]
    assert written["precursor_charge"].to_list() == [2, 3]


@pytest.mark.parametrize("lazy", [False, True])
def test_write_ipc_round_trip(tmp_path: Path, lazy: bool) -> None:
    """`write_ipc` writes data that `load_ipc` reads back, from memory or from parquet shards."""
    source = tmp_path / "source.parquet"
    _spectra().write_parquet(source)
    sdf = SpectrumDataFrame(file_paths=str(source), is_lazy=lazy, is_annotated=True)
    path = tmp_path / "out.ipc"

    sdf.write_ipc(str(path))

    loaded = SpectrumDataFrame.load_ipc(str(path), is_annotated=True)
    assert [loaded[i]["sequence"] for i in range(2)] == ["PEPTIDE", "ACDEK"]


def test_write_mgf_round_trip_replaces_an_existing_file(tmp_path: Path) -> None:
    """`write_mgf` replaces an existing file with spectra that `load_mgf` reads back."""
    path = tmp_path / "out.mgf"
    path.write_text("stale")

    SpectrumDataFrame(_spectra(), is_annotated=True).write_mgf(str(path))

    loaded = _as_plain(SpectrumDataFrame.load_mgf(str(path)).to_polars(return_lazy=False))
    assert "stale" not in path.read_text()
    assert loaded["sequence"].to_list() == ["PEPTIDE", "ACDEK"]
    assert loaded["precursor_mz"].to_list() == pytest.approx([400.5, 300.25])
    assert loaded["precursor_charge"].to_list() == [2, 3]
    assert loaded["mz_array"].to_list()[1] == pytest.approx([150.0, 250.0, 350.0])


def test_matchms_round_trip() -> None:
    """Spectra converted to matchms and back keep their sequences and peaks."""
    spectra = SpectrumDataFrame(_spectra()).to_matchms()

    df = _as_plain(SpectrumDataFrame.from_matchms(spectra).to_polars(return_lazy=False))

    assert df["sequence"].to_list() == ["PEPTIDE", "ACDEK"]
    assert df["intensity_array"].to_list()[0] == pytest.approx([1.0, 2.0])
    assert df["spectrum_index"].to_list() == [0, 1]


def test_from_pandas_and_huggingface() -> None:
    """Data from pandas and from a HuggingFace dataset load alike."""
    pandas_df = _spectra().to_pandas()

    from_pandas = SpectrumDataFrame.from_pandas(pandas_df, is_annotated=True)
    from_dataset = SpectrumDataFrame.from_huggingface(Dataset.from_pandas(pandas_df), is_annotated=True)

    for sdf in (from_pandas, from_dataset):
        assert sdf.is_annotated
        assert [sdf[i]["sequence"] for i in range(2)] == ["PEPTIDE", "ACDEK"]


def test_concatenate() -> None:
    """`concatenate` keeps every row of every input."""
    first = SpectrumDataFrame(_spectra())
    second = SpectrumDataFrame(_spectra()[:1])

    combined = SpectrumDataFrame.concatenate([first, second])

    assert len(combined) == 3


@pytest.mark.parametrize("lazy", [False, True])
def test_mixed_formats_load_together(tmp_path: Path, lazy: bool) -> None:
    """IPC, parquet and MGF files load into one dataset, each row naming its file."""
    ipc = tmp_path / "a.ipc"
    _spectra().rename({"sequence": "modified_sequence"}).write_ipc(ipc)
    parquet = tmp_path / "b.parquet"
    _spectra().write_parquet(parquet)
    mgf = str(DATA_DIR / "example.mgf")

    sdf = SpectrumDataFrame(file_paths=[str(ipc), str(parquet), mgf], is_lazy=lazy, add_source_file_column=True)

    df = sdf.to_polars(return_lazy=False)
    assert len(sdf) == 7
    assert sorted(set(df["experiment_name"].to_list())) == ["a", "b", "example"]
    if not lazy:
        assert set(df["source_file"].to_list()) == {str(ipc), str(parquet), mgf}


def test_unknown_formats_are_skipped(tmp_path: Path, caplog: Any) -> None:
    """A file of an unknown format is skipped and the others are loaded."""
    unknown = tmp_path / "spectra.txt"
    unknown.write_text("nothing")

    sdf = SpectrumDataFrame(file_paths=[str(unknown), str(DATA_DIR / "example.mgf")])

    assert len(sdf) == 3


def test_custom_load_fn_and_force_convert(tmp_path: Path) -> None:
    """`custom_load_fn` reads every file, parquet included when `force_convert_to_native` is set."""
    parquet = tmp_path / "a.parquet"
    _spectra().write_parquet(parquet)
    seen: list[str] = []

    def custom_load(file_path: str) -> pl.DataFrame:
        seen.append(file_path)
        return _spectra().with_columns(pl.col("sequence").str.to_lowercase())

    sdf = SpectrumDataFrame(file_paths=str(parquet), custom_load_fn=custom_load, force_convert_to_native=True, is_lazy=True)

    assert seen == [str(parquet)]
    assert sdf._file_paths != [str(parquet)]
    assert [sdf[i]["sequence"] for i in range(2)] == ["peptide", "acdek"]


def test_custom_load_fn_returning_none_skips_the_file(tmp_path: Path) -> None:
    """A file for which `custom_load_fn` returns None is skipped."""
    sdf = SpectrumDataFrame(
        file_paths=[str(tmp_path / "skipped.bin"), str(DATA_DIR / "example.mgf")],
        custom_load_fn=lambda fp: None if fp.endswith(".bin") else SpectrumDataFrame._df_from_mgf(fp),
    )

    assert len(sdf) == 3


@pytest.mark.parametrize("max_shard_size", [1, 2, 5])
def test_get_data_shards_never_exceeds_the_shard_size(max_shard_size: int) -> None:
    """Shards hold at most `max_shard_size` rows and together every row of every file."""
    files = [str(DATA_DIR / "example.mgf"), str(DATA_DIR / "example.mzML")]

    shards = list(SpectrumDataFrame.get_data_shards(files, max_shard_size=max_shard_size, verbose=True))

    assert all(len(shard) <= max_shard_size for shard in shards)
    assert sum(len(shard) for shard in shards) == 4


def test_preprocess_fn_runs_on_load(tmp_path: Path) -> None:
    """`preprocess_fn` is applied to in-memory data and to each shard read lazily."""
    parquet = tmp_path / "a.parquet"
    _spectra().write_parquet(parquet)

    def preprocess(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(pl.col("sequence").str.to_lowercase())

    eager = SpectrumDataFrame(file_paths=str(parquet), preprocess_fn=preprocess)
    lazy = SpectrumDataFrame(file_paths=str(parquet), preprocess_fn=preprocess, is_lazy=True)

    assert [eager[i]["sequence"] for i in range(2)] == ["peptide", "acdek"]
    assert [lazy[i]["sequence"] for i in range(2)] == ["peptide", "acdek"]


def test_file_path_lists_expand_globs(tmp_path: Path) -> None:
    """Globs in a list of paths are expanded and other paths are kept."""
    for name in ("a", "b"):
        _spectra().write_parquet(tmp_path / f"{name}.parquet")

    paths = SpectrumDataFrame._convert_file_paths([str(tmp_path / "*.parquet"), str(DATA_DIR / "example.mgf")])

    assert sorted(paths) == sorted([str(tmp_path / "a.parquet"), str(tmp_path / "b.parquet"), str(DATA_DIR / "example.mgf")])


def test_no_matching_files_raises(tmp_path: Path) -> None:
    """A glob that matches no file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        SpectrumDataFrame(file_paths=str(tmp_path / "*.parquet"))


def test_missing_columns_are_named() -> None:
    """Missing required columns are named in the error."""
    with pytest.raises(ValueError, match="Columns missing! Missing columns: precursor_mz, precursor_charge"):
        SpectrumDataFrame(_spectra().drop("precursor_mz", "precursor_charge"))


def test_missing_columns_in_parquet_are_named(tmp_path: Path) -> None:
    """A missing required column in a parquet shard is named in the error."""
    _spectra().drop("precursor_charge").write_parquet(tmp_path / "a.parquet")

    with pytest.raises(ValueError, match="Column missing! Missing column: precursor_charge"):
        SpectrumDataFrame(file_paths=str(tmp_path / "a.parquet"), is_lazy=True)


@pytest.mark.parametrize("charge", [0, None])
def test_spectra_without_any_charge_warn(caplog: Any, charge: int | None) -> None:
    """Spectra that all lack a charge, as in DIA data, are warned about, whether it reads as 0 or missing."""
    SpectrumDataFrame(_spectra().with_columns(pl.lit(charge, dtype=pl.Int64).alias("precursor_charge")))

    assert "No spectrum has a precursor charge" in caplog.text
    assert "DIA" in caplog.text


def test_spectra_with_some_charges_do_not_warn(caplog: Any) -> None:
    """One spectrum without a charge is not mistaken for DIA data."""
    SpectrumDataFrame(_spectra().with_columns(pl.Series("precursor_charge", [None, 2], dtype=pl.Int64)))

    assert "No spectrum has a precursor charge" not in caplog.text


def test_concat_dataframes_fills_missing_columns() -> None:
    """Frames with different columns concatenate with nulls for the columns each lacks."""
    first = pl.DataFrame({"a": [1], "b": ["x"]})
    second = pl.DataFrame({"c": [2.0], "a": [2]})

    combined = SpectrumDataFrame._concat_dataframes(first, second)

    assert combined.columns == ["a", "b", "c"]
    assert combined.to_dicts() == [{"a": 1, "b": "x", "c": None}, {"a": 2, "b": None, "c": 2.0}]


MGF_WITHOUT_CHARGE = """BEGIN IONS
TITLE=run.1.1.
PEPMASS=400.5
{charge_line}RTINSECONDS=10.0
SCANS=1
100.0 1.0
200.0 2.0
END IONS
BEGIN IONS
TITLE=run.2.2.3
PEPMASS=300.25
CHARGE=3+
RTINSECONDS=20.0
SCANS=2
150.0 3.0
250.0 4.0
END IONS
"""


@pytest.mark.parametrize("charge", [None, 0])
@pytest.mark.parametrize("suffix", ["mgf", "mzML", "mzXML"])
def test_a_spectrum_without_a_charge_reads_as_missing(tmp_path: Path, suffix: str, charge: int | None) -> None:
    """A charge left out or written as 0 reads as missing, with no precursor mass, and the other spectra read normally."""
    path = tmp_path / f"run.{suffix}"
    if suffix == "mgf":
        path.write_text(MGF_WITHOUT_CHARGE.format(charge_line="" if charge is None else f"CHARGE={charge}\n"))
    else:
        frame = _spectra().with_columns(pl.Series("precursor_charge", [charge, 3], dtype=pl.Int64))
        writer = SpectrumDataFrame(frame, is_annotated=True)
        writer.write_mzml(str(path)) if suffix == "mzML" else writer.write_mzxml(str(path))

    loaded = SpectrumDataFrame.load(str(path), is_annotated=False, lazy=False).to_polars()
    assert isinstance(loaded, pl.DataFrame)
    charges = loaded["precursor_charge"].ext.storage() if hasattr(loaded.schema["precursor_charge"], "ext_storage") else loaded["precursor_charge"]
    masses = loaded["precursor_mass"].ext.storage() if hasattr(loaded.schema["precursor_mass"], "ext_storage") else loaded["precursor_mass"]

    assert charges.to_list() == [None, 3]
    assert masses[0] is None
    assert masses[1] == pytest.approx(300.25 * 3 - 3 * 1.007276, abs=1e-3)

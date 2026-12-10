"""Tests for the mass-spectrum readers."""

import contextlib
import os
import re
from collections import Counter
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pyteomics import mzml
from pyteomics.auxiliary import cvquery

from instanovo.utils import msreader
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.msreader import iter_mzml, read_mzml, read_mzxml


def test_read_mzml_precursor_is_selected_ion(dir_paths: tuple[str, str]) -> None:
    """``precursor_mz`` must be the selected-ion m/z (MS:1000744), not the isolation-window centre."""
    _, data_dir = dir_paths
    mzml_path = os.path.join(data_dir, "example.mzML")
    if not os.path.exists(mzml_path):
        pytest.skip("example.mzML test resource not available")

    data = read_mzml(mzml_path)

    selected_ions = []
    with mzml.read(mzml_path) as reader:
        for spectrum in reader:
            cv = cvquery(spectrum)
            if cv.get("MS:1000511") == 2:
                selected_ions.append(cv.get("MS:1000744"))

    assert len(data["precursor_mz"]) == len(selected_ions)
    for stored, selected in zip(data["precursor_mz"], selected_ions, strict=True):
        if selected is not None:
            assert stored == pytest.approx(float(selected))


def _record_parser_arrays(module: Any, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Wrap a pyteomics reader so every peak array it hands out is recorded, unchanged."""
    produced: list[Any] = []
    real_read = module.read

    @contextlib.contextmanager
    def read(*args: Any, **kwargs: Any) -> Generator[Iterator[Any], None, None]:
        with real_read(*args, **kwargs) as reader:

            def spectra() -> Iterator[Any]:
                for spectrum in reader:
                    produced.extend([spectrum.get("m/z array"), spectrum.get("intensity array")])
                    yield spectrum

            yield spectra()

    monkeypatch.setattr(module, "read", read)
    return produced


@pytest.mark.parametrize(
    ("read", "module", "file_name"),
    [(read_mzml, msreader.mzml, "example.mzML"), (read_mzxml, msreader.mzxml, "example.mzxml")],
)
def test_readers_keep_the_arrays_the_parser_produced(
    dir_paths: tuple[str, str], monkeypatch: pytest.MonkeyPatch, read: Any, module: Any, file_name: str
) -> None:
    """Every stored peak array is the very object pyteomics decoded, not a list or a copy of it.

    pyteomics decodes the binary arrays into numpy, wrapping one in ``list()``
    rebuilds it as a Python list of float objects, which costs about three times
    the memory and is held for every spectrum until the whole file has been read.
    A copy (``np.array(...)``, ``.copy()``) would cost the memory again, so the
    check is identity, not type.
    """
    _, data_dir = dir_paths
    produced = _record_parser_arrays(module, monkeypatch)
    data = read(f"{data_dir}/{file_name}")
    produced_ids = {id(array) for array in produced}
    for column in ("mz_array", "intensity_array"):
        assert data[column], f"{read.__name__} read no {column}"
        for peaks in data[column]:
            assert id(peaks) in produced_ids, f"{read.__name__} stored a {type(peaks).__name__} that is not the parser's own array"


def _mzml_with_many_spectra(source: str, target: Path, n: int) -> str:
    """Write a valid mzML holding ``n`` copies of the fixture's one spectrum.

    The fixture has a single MS2 scan, which cannot show whether batching keeps
    the spectra in order or splits them where it says it does. Repeating the
    spectrum element with fresh indices and scan numbers gives a real file that
    pyteomics parses, rather than a mock of one.
    """
    text = Path(source).read_text()
    block = re.search(r'<spectrum index="0".*?</spectrum>', text, re.S)
    assert block is not None, "the fixture no longer has a spectrum element to repeat"
    copies = [block.group(0).replace('index="0"', f'index="{i}"', 1).replace("scan=1", f"scan={i + 1}", 1) for i in range(n)]
    written = target / "many.mzML"
    written.write_text(text.replace('spectrumList count="1"', f'spectrumList count="{n}"').replace(block.group(0), "".join(copies)))
    return str(written)


def test_batches_cover_the_file_in_order(dir_paths: tuple[str, str], tmp_path: Path) -> None:
    """Batching splits a file where it says it does and changes nothing else."""
    _, data_dir = dir_paths
    path = _mzml_with_many_spectra(f"{data_dir}/example.mzML", tmp_path, 7)

    whole = read_mzml(path)
    assert len(whole["scan_number"]) == 7

    for batch_size, expected in ((3, [3, 3, 1]), (7, [7]), (100, [7])):
        batches = list(iter_mzml(path, batch_size=batch_size))
        assert [len(b["scan_number"]) for b in batches] == expected
        assert [s for b in batches for s in b["scan_number"]] == whole["scan_number"]


def test_an_unbatched_read_is_one_batch(dir_paths: tuple[str, str], tmp_path: Path) -> None:
    """read_mzml asks for no batching, so it pays nothing for the ability to."""
    _, data_dir = dir_paths
    path = _mzml_with_many_spectra(f"{data_dir}/example.mzML", tmp_path, 7)
    assert len(list(iter_mzml(path, batch_size=0))) == 1


def test_reader_frames_do_not_depend_on_the_batch_size(dir_paths: tuple[str, str], tmp_path: Path) -> None:
    """The frames the reader hands back carry the same rows whatever the batch size.

    This is the property the change has to keep: batching is an implementation
    detail of reading, and the rows read must not know about it.
    """
    _, data_dir = dir_paths
    path = _mzml_with_many_spectra(f"{data_dir}/example.mzML", tmp_path, 7)

    def rows(batch_size: int) -> pl.DataFrame:
        frames = SpectrumDataFrame._iter_from_any(path, batch_size=batch_size)
        assert frames is not None
        return pl.concat(list(frames))

    one_frame = rows(0)
    assert one_frame.height == 7
    for batch_size in (1, 3, 7, 100):
        assert rows(batch_size).equals(one_frame), f"batch_size={batch_size} changed the rows"


def test_shards_do_not_depend_on_the_batch_size(dir_paths: tuple[str, str], tmp_path: Path) -> None:
    """What reaches the shards is the same however the reader chose to batch.

    `get_data_shards` hands `max_shard_size` to the reader as its batch size and then
    reassembles those batches into shards of that size, carrying a part-filled shard
    from one batch -- and from one file -- to the next. The rows it finally yields must
    not depend on where those boundaries fell. The file is listed twice so that the
    carry-over between files is exercised, not just the one between batches.
    """
    _, data_dir = dir_paths
    path = _mzml_with_many_spectra(f"{data_dir}/example.mzML", tmp_path, 7)

    def shards(max_shard_size: int) -> list[pl.DataFrame]:
        return list(SpectrumDataFrame.get_data_shards([path, path], max_shard_size=max_shard_size, add_spectrum_id_column=True))

    whole = pl.concat(shards(100))
    assert whole.height == 14

    for max_shard_size in (1, 3, 7, 14, 100):
        parts = shards(max_shard_size)
        assert pl.concat(parts).equals(whole), f"max_shard_size={max_shard_size} changed the rows"
        assert sum(part.height for part in parts) == 14
        # Only the last shard may be short, a carry-over that closed a shard early would
        # keep the rows intact and still be wrong.
        assert all(part.height == max_shard_size for part in parts[:-1]), (
            f"max_shard_size={max_shard_size} gave shard sizes {[part.height for part in parts]}"
        )


def test_row_numbered_spectrum_ids_do_not_restart_each_batch() -> None:
    """The fallback spectrum id is a row number, so it needs to know the offset.

    mzML and mzXML both carry a scan number and never reach this branch, but a
    reader that did would give every batch the ids of the first one.
    """
    frame = pl.DataFrame({"experiment_name": ["run", "run"]})
    first = SpectrumDataFrame._ensure_experiment_name(frame, file_path="run.xyz", add_spectrum_id=True, row_offset=0)
    second = SpectrumDataFrame._ensure_experiment_name(frame, file_path="run.xyz", add_spectrum_id=True, row_offset=2)
    assert list(first["spectrum_id"]) == ["run:0", "run:1"]
    assert list(second["spectrum_id"]) == ["run:2", "run:3"]


def test_a_scan_number_repeated_across_batches_is_suffixed() -> None:
    """A repeat in a later batch of the same file gets its `#<occurrence>` suffix, as one in the same batch does."""
    seen: Counter[str] = Counter()
    batches = [
        pl.DataFrame({"experiment_name": ["run"] * 2, "scan_number": [7, 8]}),
        pl.DataFrame({"experiment_name": ["run"] * 2, "scan_number": [7, 7]}),
    ]
    ids = []
    for offset, batch in zip((0, 2), batches, strict=True):
        ids += SpectrumDataFrame._with_spectrum_id(batch, row_offset=offset, seen=seen)["spectrum_id"].to_list()
    assert ids == ["run:7", "run:8", "run:7#2", "run:7#3"]


@pytest.mark.parametrize(("fixture", "renamed", "holds"), [("example.mzML", "renamed.mzXML", "mzml"), ("example.mzxml", "renamed.mzML", "mzxml")])
def test_a_renamed_file_is_read_by_its_content(
    dir_paths: tuple[str, str], tmp_path: Path, caplog: pytest.LogCaptureFixture, fixture: str, renamed: str, holds: str
) -> None:
    """An mzML file named .mzXML is read as mzML, and the other way round, with a warning naming the mismatch."""
    _, data_dir = dir_paths
    original = os.path.join(data_dir, fixture)
    path = str(tmp_path / renamed)
    Path(path).write_bytes(Path(original).read_bytes())

    expected = SpectrumDataFrame._df_from_any(original)
    with caplog.at_level("WARNING"):
        whole = SpectrumDataFrame._df_from_any(path)
        frames = SpectrumDataFrame._iter_from_any(path, batch_size=1)
        assert frames is not None
        streamed = pl.concat(list(frames))

    assert expected is not None and whole is not None
    assert whole.equals(expected)
    assert streamed.equals(expected)
    assert f"holds {holds}" in caplog.text


@pytest.mark.parametrize(
    ("head", "declared", "expected"),
    [
        ('<?xml version="1.0"?>\n<indexedmzML xmlns="http://psi.hupo.org/ms/mzml">', "mzxml", "mzml"),
        ('<?xml version="1.0"?>\n<mzML>', "mzml", "mzml"),
        ('<?xml version="1.0"?>\n<!-- written from an <mzXML> file -->\n<mzML>', "mzxml", "mzml"),
        ('<?xml version="1.0"?>\n<!DOCTYPE x>\n<mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2">', "mzml", "mzxml"),
        ('<?xml version="1.0"?>\n<ms:mzXML xmlns:ms="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2">', "mzml", "mzxml"),
        ('<?xml version="1.0"?>\n<html>', "mzml", "mzml"),
        ("", "mzxml", "mzxml"),
    ],
)
def test_the_root_element_names_the_format(tmp_path: Path, head: str, declared: str, expected: str) -> None:
    """The root element decides, past the declaration, a doctype, comments and a namespace prefix. An unknown root keeps the declared format."""
    path = tmp_path / "spectra.xml"
    path.write_text(head)
    assert msreader.xml_spectra_format(str(path), declared) == expected

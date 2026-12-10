from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import polars as pl
import pytest

from instanovo.common.trainer import read_excluded_rows
from instanovo.utils.s3 import S3FileHandler
from instanovo.utils.training_files import describe_files, fingerprint, mismatches, recorded_files, write_list


def _write(path: Path, sequences: list[str]) -> None:
    pl.DataFrame(
        {
            "sequence": sequences,
            "precursor_mz": [500.0] * len(sequences),
            "precursor_charge": [2] * len(sequences),
            "mz_array": [[100.0, 200.0]] * len(sequences),
            "intensity_array": [[1.0, 2.0]] * len(sequences),
        }
    ).write_parquet(path)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """Two training files: three rows and two rows."""
    folder = tmp_path / "corpus"
    folder.mkdir()
    _write(folder / "train_0.parquet", ["AAAK", "CCCK", "DDDK"])
    _write(folder / "train_1.parquet", ["EEEK", "FFFK"])
    return folder


def _files(corpus: Path) -> list[str]:
    return sorted(str(path) for path in corpus.glob("train_*.parquet"))


def _list(tmp_path: Path, corpus: Path | None, rows: dict[str, list[int]]) -> Path:
    """A list of rows to leave out, recording the files of *corpus* when given."""
    path = tmp_path / "removal.parquet"
    frame = pl.DataFrame(
        {"corpus_file": [f for f, positions in rows.items() for _ in positions], "row": [r for positions in rows.values() for r in positions]}
    )
    if corpus is None:
        frame.write_parquet(path)
    else:
        write_list(frame, str(path), describe_files(_files(corpus)))
    return path


def test_the_fingerprint_is_the_data_pipelines_pin() -> None:
    """One line per file, name, rows and bytes, sorted by name: the pin the data pipeline checks its inputs against."""
    files = {"train_1.parquet": (2, 900), "train_0.parquet": (3, 1000)}

    expected = hashlib.sha256(b"train_0.parquet\t3\t1000\ntrain_1.parquet\t2\t900\n").hexdigest()

    assert fingerprint(files) == expected


def test_a_list_keeps_the_files_it_was_built_on(tmp_path: Path, corpus: Path) -> None:
    """The training files written with a list are read back from its metadata, and a plain list records none."""
    recorded = recorded_files(str(_list(tmp_path, corpus, {"train_0.parquet": [1]})))

    assert recorded == describe_files(_files(corpus))
    assert set(recorded) == {"train_0.parquet", "train_1.parquet"}
    assert recorded["train_0.parquet"][0] == 3
    assert recorded_files(str(_list(tmp_path, None, {"train_0.parquet": [1]}))) is None


def test_files_with_the_same_name_are_refused(tmp_path: Path, corpus: Path) -> None:
    """Rows are matched to files by name, so two training files can't share one."""
    other = tmp_path / "other"
    other.mkdir()
    _write(other / "train_0.parquet", ["GGGK"])

    with pytest.raises(ValueError, match="Two training files are named train_0.parquet"):
        describe_files([*_files(corpus), str(other / "train_0.parquet")])


def test_mismatches_name_each_file_that_changed() -> None:
    """A file with other rows or bytes, one the list doesn't record, and one not in use are each reported."""
    recorded = {"a": (3, 100), "b": (2, 50)}
    current = {"a": (3, 120), "c": (1, 10)}

    problems = mismatches(recorded, current, ["a", "b", "c"])

    assert problems == [
        "a: built on 3 rows and 100 bytes, now 3 rows and 120 bytes",
        "b: not among the training files in use",
        "c: the list gives rows for it but doesn't record it",
    ]
    assert mismatches(recorded, {"a": (3, 100)}, ["a"]) == []


def test_a_list_built_on_the_training_files_in_use_is_read(tmp_path: Path, corpus: Path) -> None:
    """Its rows are returned, and the fingerprint of the files it was built on is recorded with the run."""
    listed = _list(tmp_path, corpus, {"train_0.parquet": [1], "train_1.parquet": [0]})

    rows, params = read_excluded_rows([str(listed)], S3FileHandler(verbose=False), training_files=_files(corpus))

    assert rows == {"train_0.parquet": [1], "train_1.parquet": [0]}
    assert params["dataset.exclude_rows.0.training_files"] == fingerprint(describe_files(_files(corpus)))


def test_a_list_built_on_a_rebuilt_corpus_stops_training(tmp_path: Path, corpus: Path) -> None:
    """Rows moved between files change their row counts, so the list's positions would point at other spectra."""
    listed = _list(tmp_path, corpus, {"train_0.parquet": [1]})
    _write(corpus / "train_0.parquet", ["EEEK", "AAAK"])
    _write(corpus / "train_1.parquet", ["FFFK", "CCCK", "DDDK"])

    with pytest.raises(ValueError, match="other training files than the ones in use"):
        read_excluded_rows([str(listed)], S3FileHandler(verbose=False), training_files=_files(corpus))


def test_allowing_other_files_warns_instead(tmp_path: Path, corpus: Path, caplog: pytest.LogCaptureFixture) -> None:
    """With exclude_rows_allow_other_files, a list that doesn't fit is used, with a warning."""
    listed = _list(tmp_path, corpus, {"train_0.parquet": [1]})
    _write(corpus / "train_0.parquet", ["EEEK", "AAAK"])

    with caplog.at_level(logging.WARNING):
        rows, _ = read_excluded_rows([str(listed)], S3FileHandler(verbose=False), training_files=_files(corpus), allow_other_files=True)

    assert rows == {"train_0.parquet": [1]}
    assert "other training files than the ones in use" in caplog.text


def test_a_list_that_records_no_files_is_used_with_a_warning(tmp_path: Path, corpus: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Lists written before this check still work, and the run says they weren't checked."""
    listed = _list(tmp_path, None, {"train_0.parquet": [1]})

    with caplog.at_level(logging.WARNING):
        rows, params = read_excluded_rows([str(listed)], S3FileHandler(verbose=False), training_files=_files(corpus))

    assert rows == {"train_0.parquet": [1]}
    assert params["dataset.exclude_rows.0.training_files"] == "not recorded"
    assert "doesn't record the training files" in caplog.text

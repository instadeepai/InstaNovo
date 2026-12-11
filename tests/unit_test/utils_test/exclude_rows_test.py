"""Training rows left out by their position in the corpus files: `SpectrumDataFrame.exclude_rows` and the trainer."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any, cast

import polars as pl
import pytest

from instanovo.common.trainer import read_excluded_rows
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.s3 import S3FileHandler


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


def _one_row(row: Any) -> Any:
    """The data loader's collate function for unbatched rows, at module level so worker processes can pickle it."""
    return row


def _sequences(sdf: SpectrumDataFrame) -> list[str]:
    return sorted(sdf.to_polars(return_lazy=False)["sequence"].to_list())


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """Two training files: three rows and two rows."""
    _write(tmp_path / "train_0.parquet", ["AAAK", "CCCK", "DDDK"])
    _write(tmp_path / "train_1.parquet", ["EEEK", "FFFK"])
    return tmp_path


def test_exclude_rows_drops_given_positions(corpus: Path) -> None:
    """Rows are dropped by position in their file, matched by path or by file name, other rows stay."""
    sdf = SpectrumDataFrame.load(str(corpus / "train_*.parquet"), lazy=True, is_annotated=True, shuffle=False)
    assert len(sdf) == 5
    dropped = sdf.exclude_rows({str(corpus / "train_0.parquet"): [1], "/elsewhere/train_1.parquet": [0]})
    assert dropped == 2
    assert len(sdf) == 3
    assert _sequences(sdf) == ["AAAK", "DDDK", "FFFK"]


def test_exclude_rows_counts_only_newly_dropped_rows(corpus: Path) -> None:
    """Excluding a row twice drops it once."""
    sdf = SpectrumDataFrame.load(str(corpus / "train_*.parquet"), lazy=True, is_annotated=True, shuffle=False)
    assert sdf.exclude_rows({"train_0.parquet": [0, 1]}) == 2
    assert sdf.exclude_rows({"train_0.parquet": [1, 2]}) == 1
    assert _sequences(sdf) == ["EEEK", "FFFK"]


def test_exclude_rows_rejects_unknown_files_and_bad_positions(corpus: Path) -> None:
    """A key that matches no loaded file, or a position past the end, raises."""
    sdf = SpectrumDataFrame.load(str(corpus / "train_*.parquet"), lazy=True, is_annotated=True, shuffle=False)
    with pytest.raises(ValueError, match="matches 0 loaded files"):
        sdf.exclude_rows({"/x/other.parquet": [0]})
    with pytest.raises(ValueError, match="out of range"):
        sdf.exclude_rows({str(corpus / "train_0.parquet"): [3]})


def test_exclude_rows_needs_lazy_parquet(corpus: Path) -> None:
    """Positions are only meaningful for files read as stored, so eagerly loaded data refuses an exclusion."""
    with pytest.raises(ValueError, match="lazy"):
        SpectrumDataFrame.load(str(corpus / "train_*.parquet"), lazy=False, is_annotated=True, exclude_rows={"train_0.parquet": [0]})


@pytest.mark.parametrize("shuffle", [False, True])
def test_exclusions_apply_before_the_shuffle_across_shards(corpus: Path, shuffle: bool) -> None:
    """Load-time exclusions refer to the files as stored, also when shards are reshuffled into new files."""
    sdf = SpectrumDataFrame.load(
        str(corpus / "train_*.parquet"),
        lazy=True,
        is_annotated=True,
        shuffle=shuffle,
        preshuffle_across_shards=True,
        exclude_rows={"train_0.parquet": [0, 2], "train_1.parquet": [1]},
    )
    assert sdf.excluded_rows == 3
    assert len(sdf) == 2
    assert _sequences(sdf) == ["CCCK", "EEEK"]


def test_preshuffle_keeps_earlier_filters(corpus: Path) -> None:
    """Rows filtered out before a shuffle across shards stay out of the new shards."""
    sdf = SpectrumDataFrame.load(str(corpus / "train_*.parquet"), lazy=True, is_annotated=True, shuffle=True)
    sdf.exclude_rows({"train_0.parquet": [1]})
    sdf._preshuffle_files()
    assert len(sdf) == 4
    assert _sequences(sdf) == ["AAAK", "DDDK", "EEEK", "FFFK"]


def test_read_excluded_rows_merges_lists_and_records_them(tmp_path: Path) -> None:
    """Several lists merge into sorted unique rows per file, each list's path, hash and length are recorded."""
    first, second = tmp_path / "removal.parquet", tmp_path / "cap.parquet"
    pl.DataFrame({"corpus_file": ["a", "a", "b"], "row": [3, 1, 0]}).write_parquet(first)
    pl.DataFrame({"corpus_file": ["a", "c"], "row": [3, 7]}).write_parquet(second)

    rows, params = read_excluded_rows([str(first), str(second)], S3FileHandler(verbose=False))

    assert rows == {"a": [1, 3], "b": [0], "c": [7]}
    assert params["dataset.exclude_rows.0.path"] == str(first)
    assert params["dataset.exclude_rows.0.sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert params["dataset.exclude_rows.0.rows"] == 3
    assert params["dataset.exclude_rows.1.rows"] == 2
    assert params["dataset.exclude_rows.unique_rows"] == 4


def test_a_missing_list_names_the_setting_that_clears_it(tmp_path: Path) -> None:
    """A list that isn't there stops training with a message that says how to train without it."""
    with pytest.raises(FileNotFoundError, match=r"dataset\.exclude_rows_path=null"):
        read_excluded_rows([str(tmp_path / "exclusions" / "exclude_train_rows.parquet")], S3FileHandler(verbose=False))


def test_read_excluded_rows_downloads_a_hugging_face_list_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A list on the Hugging Face Hub is fetched as that one file, at the revision the path names."""
    published = tmp_path / "exclude_train_rows.parquet"
    pl.DataFrame({"corpus_file": ["train_0.parquet"], "row": [2]}).write_parquet(published)
    calls = []

    def fake_download(**kwargs: str) -> str:
        calls.append(kwargs)
        return str(published)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    path = "hf://datasets/InstaDeepAI/InstaNovo@abc123/instanovo_v1.3.0/exclusions/exclude_train_rows.parquet"

    rows, params = read_excluded_rows([path], S3FileHandler(verbose=False))

    assert rows == {"train_0.parquet": [2]}
    assert calls == [
        {
            "repo_id": "InstaDeepAI/InstaNovo",
            "filename": "instanovo_v1.3.0/exclusions/exclude_train_rows.parquet",
            "repo_type": "dataset",
            "revision": "abc123",
        }
    ]
    assert params["dataset.exclude_rows.0.path"] == path
    assert params["dataset.exclude_rows.0.sha256"] == hashlib.sha256(published.read_bytes()).hexdigest()


@pytest.mark.parametrize("shuffle", [False, True])
def test_streamed_dataset_leaves_out_the_excluded_rows(corpus: Path, shuffle: bool) -> None:
    """The streaming dataset training reads yields only the kept rows, with the columns of the unfiltered stream."""
    sdf = SpectrumDataFrame.load(str(corpus / "train_*.parquet"), lazy=True, is_annotated=True, shuffle=shuffle)
    unfiltered = next(iter(sdf.to_dataset(force_unified_schema=True)))
    sdf.exclude_rows({"train_0.parquet": [1], "train_1.parquet": [0]})

    rows = list(sdf.to_dataset(force_unified_schema=True))

    assert sorted(row["sequence"] for row in rows) == ["AAAK", "DDDK", "FFFK"]
    assert set(rows[0]) == set(unfiltered)


def test_streamed_dataset_leaves_out_the_excluded_rows_through_shuffle_and_workers(corpus: Path) -> None:
    """Shuffled with a buffer and read by several data loader workers, as in training, every kept row comes once."""
    from torch.utils.data import DataLoader, IterableDataset

    sdf = SpectrumDataFrame.load(str(corpus / "train_*.parquet"), lazy=True, is_annotated=True, shuffle=True)
    sdf.exclude_rows({"train_0.parquet": [0, 2]})
    stream = sdf.to_dataset(force_unified_schema=True).shuffle(seed=0, buffer_size=2, max_buffer_input_shards=2)

    # forkserver, the default from Python 3.14, pickles what each worker runs: the stream and the collate function.
    # Windows has only spawn, which pickles them too.
    context = "spawn" if sys.platform == "win32" else "forkserver"
    loader = DataLoader(cast(IterableDataset, stream), batch_size=None, num_workers=2, collate_fn=_one_row, multiprocessing_context=context)

    assert sorted(row["sequence"] for row in loader) == ["CCCK", "EEEK", "FFFK"]

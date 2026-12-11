"""The download of a release's data: which files, and whether they fit on the disk."""

from __future__ import annotations

from pathlib import Path

from scripts import download_training_data as download


def test_the_include_patterns_pick_the_files() -> None:
    """The default patterns pick train/ and validation/, and leave excluded/, test/ and the card."""
    files = {
        "train/part-000.parquet": 1,
        "excluded/part-000.parquet": 2,
        "validation/acpt.parquet": 3,
        "test/acpt.parquet": 4,
        "peptide_registry.parquet": 5,
        "README.md": 6,
    }
    assert download.select(files, list(download.INCLUDE)) == {"train/part-000.parquet": 1, "validation/acpt.parquet": 3}
    assert download.select(files, ["test/*", "peptide_registry.parquet"]) == {"test/acpt.parquet": 4, "peptide_registry.parquet": 5}


def test_files_already_downloaded_do_not_count(tmp_path: Path) -> None:
    """Only missing or incomplete files count towards the space needed."""
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "part-000.parquet").write_bytes(b"x" * 10)
    (tmp_path / "train" / "part-001.parquet").write_bytes(b"x" * 3)
    files = {"train/part-000.parquet": 10, "train/part-001.parquet": 10, "train/part-002.parquet": 10}
    assert download.bytes_needed(files, tmp_path) == 20


def test_the_download_stops_when_it_does_not_fit() -> None:
    """The reserve counts against the free space, and the message gives both sizes."""
    assert download.check_space(needed=50, free=100, reserve=50) is None
    problem = download.check_space(needed=900 * 10**9, free=500 * 10**9, reserve=20 * 10**9)
    assert problem is not None
    assert "900.0 GB" in problem
    assert "500.0 GB" in problem


def test_free_space_is_read_from_the_nearest_existing_folder(tmp_path: Path) -> None:
    """A target folder that doesn't exist yet is measured on the disk it will be created on."""
    assert download.free_bytes(tmp_path / "not" / "yet" / "there") > 0

"""Record which training files a list of training rows was built on, and check that a list fits the files in use.

A list of rows to leave out names each row by its position in a training file as stored (`dataset.exclude_rows_path`).
Positions only fit the files the list was built on. If those files are rebuilt or shuffled again, the same positions
point at other spectra. So a list can record, in its Parquet metadata, each training file it was built on: its name,
its row count and its size in bytes. Before the list is used, these are compared with the files in use.

Row counts come from the Parquet footer and sizes from the file system, so the check doesn't read any rows. It catches
a rebuilt or reshuffled corpus, whose files change in row count or size. A reorder of rows inside a file that keeps
the file's size exactly would pass.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

# The Parquet metadata key that holds the training files a list was built on, as JSON: {file name: [rows, bytes]}.
FILES_METADATA_KEY = "instanovo.training_files"


def _open_size_and_rows(path: str) -> tuple[int, int]:
    if "://" in path:
        import fsspec

        fs, location = fsspec.core.url_to_fs(path)
        with fs.open(location, "rb") as handle:
            return int(fs.size(location)), pq.ParquetFile(handle).metadata.num_rows
    return os.path.getsize(path), pq.ParquetFile(path).metadata.num_rows


def describe_files(paths: Iterable[str]) -> dict[str, tuple[int, int]]:
    """Each file's row count and size in bytes, by file name.

    Args:
        paths: Parquet files, local or any URL fsspec reads.

    Returns:
        ``{file name: (rows, bytes)}``.

    Raises:
        ValueError: If two files have the same name.
    """
    described: dict[str, tuple[int, int]] = {}
    for path in paths:
        name = os.path.basename(path.rstrip("/"))
        if name in described:
            raise ValueError(f"Two training files are named {name}, so rows can't be matched to them by name.")
        size, rows = _open_size_and_rows(path)
        described[name] = (rows, size)
    return described


def fingerprint(files: Mapping[str, tuple[int, int]]) -> str:
    """One sha256 for a set of files: a line per file, ``name<TAB>rows<TAB>bytes``, sorted by name.

    For files named relative to their folder, this is the same value the data pipeline pins its training files with.

    Args:
        files: ``{file name: (rows, bytes)}``, as `describe_files` returns.

    Returns:
        The hex sha256.
    """
    listing = "".join(f"{name}\t{rows}\t{size}\n" for name, (rows, size) in sorted(files.items()))
    return hashlib.sha256(listing.encode()).hexdigest()


def with_training_files(frame: pl.DataFrame, training_files: Mapping[str, tuple[int, int]]) -> pa.Table:
    """A list of training rows as an Arrow table that records the training files it was built on in its metadata.

    Args:
        frame: The list, with the columns ``corpus_file`` and ``row``.
        training_files: ``{file name: (rows, bytes)}`` of the files the positions refer to.

    Returns:
        The table, ready to write as Parquet.
    """
    table = frame.to_arrow()
    metadata = dict(table.schema.metadata or {})
    metadata[FILES_METADATA_KEY.encode()] = json.dumps({name: list(facts) for name, facts in sorted(training_files.items())}).encode()
    return table.replace_schema_metadata(metadata)


def write_list(frame: pl.DataFrame, path: str, training_files: Mapping[str, tuple[int, int]]) -> None:
    """Write a list of training rows with the training files it was built on in its metadata.

    Args:
        frame: The list, with the columns ``corpus_file`` and ``row``.
        path: Where to write it.
        training_files: ``{file name: (rows, bytes)}`` of the files the positions refer to.
    """
    pq.write_table(with_training_files(frame, training_files), path)


def recorded_files(path: str) -> dict[str, tuple[int, int]] | None:
    """The training files a list records, or None if it records none.

    Args:
        path: A local list.

    Returns:
        ``{file name: (rows, bytes)}``, or None.
    """
    metadata = pq.read_schema(path).metadata or {}
    raw = metadata.get(FILES_METADATA_KEY.encode())
    if raw is None:
        return None
    return {name: (int(rows), int(size)) for name, (rows, size) in json.loads(raw).items()}


def mismatches(recorded: Mapping[str, tuple[int, int]], current: Mapping[str, tuple[int, int]], names: Iterable[str]) -> list[str]:
    """How the files a list names differ from the files it was built on.

    Args:
        recorded: The files the list was built on.
        current: The files in use, by name.
        names: The file names the list gives rows for.

    Returns:
        One message per file that is missing from either side or differs in rows or size, empty if all fit.
    """
    problems = []
    for name in sorted(set(names)):
        if name not in recorded:
            problems.append(f"{name}: the list gives rows for it but doesn't record it")
        elif name not in current:
            problems.append(f"{name}: not among the training files in use")
        elif recorded[name] != current[name]:
            (rows_then, size_then), (rows_now, size_now) = recorded[name], current[name]
            problems.append(f"{name}: built on {rows_then:,} rows and {size_then:,} bytes, now {rows_now:,} rows and {size_now:,} bytes")
    return problems

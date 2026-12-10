"""Reading and writing the pipeline's files on a local disk or any fsspec location (``s3://``, ``gs://``, ...).

Locations are plain strings: a local path or a URL. Nothing here names a bucket or a mount. Remote access uses
fsspec's own configuration, so S3 credentials and the endpoint come from the standard variables
(``AWS_ACCESS_KEY_ID``, ``AWS_SECRET_ACCESS_KEY``, ``AWS_PROFILE``, ``AWS_ENDPOINT_URL``) or an AWS profile.
"""

from __future__ import annotations

import bisect
import hashlib
import io
import json
from collections.abc import Mapping
from typing import Any, cast

import fsspec
import polars as pl
import pyarrow.parquet as pq
from fsspec.core import url_to_fs

from instanovo.utils.training_files import with_training_files

CHUNK = 1 << 22


def _fs(location: str) -> tuple[Any, str]:
    """The filesystem holding ``location`` and the path within it."""
    fs, path = url_to_fs(location)
    return fs, str(path)


def _with_protocol(fs: Any, path: str, like: str) -> str:
    """``path`` as returned by ``fs``, written in the same form as ``like`` (a URL keeps its scheme)."""
    if "://" in like:
        protocol = like.split("://", 1)[0]
        return f"{protocol}://{path.lstrip('/')}" if not path.startswith(f"{protocol}://") else path
    return path


def is_remote(location: str) -> bool:
    """Whether ``location`` is a URL rather than a local path."""
    return "://" in location and not location.startswith("file://")


def join(base: str, *parts: str) -> str:
    """``base`` and ``parts`` joined with ``/``."""
    out = base.rstrip("/")
    for part in parts:
        out = f"{out}/{part.strip('/')}"
    return out


def exists(location: str) -> bool:
    """Whether a file exists at ``location``."""
    fs, path = _fs(location)
    return bool(fs.exists(path))


def glob(pattern: str) -> list[str]:
    """The files matching ``pattern``, sorted, in the same form as the pattern."""
    fs, path = _fs(pattern)
    return sorted(_with_protocol(fs, p, pattern) for p in fs.glob(path))


def size(location: str) -> int:
    """The size of a file in bytes."""
    fs, path = _fs(location)
    return int(fs.size(path))


def read_bytes(location: str) -> bytes:
    """The content of a file."""
    with fsspec.open(location, "rb") as f:
        data: bytes = f.read()
    return data


def read_text(location: str) -> str:
    """The content of a text file."""
    return read_bytes(location).decode()


def write_bytes(data: bytes, location: str) -> None:
    """Write ``data`` to ``location``, creating local directories as needed."""
    fs, path = _fs(location)
    if not is_remote(location):
        parent = path.rsplit("/", 1)[0] if "/" in path else ""
        if parent:
            fs.makedirs(parent, exist_ok=True)
    with fs.open(path, "wb") as f:
        f.write(data)


def write_text(text: str, location: str) -> None:
    """Write a text file."""
    write_bytes(text.encode(), location)


def write_json(value: Any, location: str) -> None:
    """Write ``value`` as indented JSON."""
    write_text(json.dumps(value, indent=1, default=str) + "\n", location)


def read_parquet(location: str, columns: list[str] | None = None) -> pl.DataFrame:
    """Read a Parquet file, or every ``*.parquet`` under a location ending in ``/``."""
    files = glob(join(location, "*.parquet")) if location.endswith("/") else [location]
    if not files:
        raise FileNotFoundError(f"no Parquet files under {location}")
    frames: list[pl.DataFrame] = []
    for file in files:
        if is_remote(file):
            with fsspec.open(file, "rb") as f:
                frames.append(cast(pl.DataFrame, pl.from_arrow(pq.read_table(f, columns=columns))))
        else:
            frames.append(pl.read_parquet(file, columns=columns))
    return pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]


def read_parquet_schema(location: str) -> dict[str, Any]:
    """The column names and types of a Parquet file."""
    if is_remote(location):
        with fsspec.open(location, "rb") as f:
            return dict(pl.read_parquet_schema(f))
    return dict(pl.read_parquet_schema(location))


def parquet_rows(location: str) -> int:
    """The number of rows of a Parquet file, from its footer."""
    with fsspec.open(location, "rb") as f:
        return int(pq.ParquetFile(f).metadata.num_rows)


def take_rows(location: str, rows: list[int], batch_rows: int = 4096) -> pl.DataFrame:
    """The given rows of a Parquet file with every column, plus ``row``, reading only the row groups that hold them.

    A row group is decoded ``batch_rows`` rows at a time: a row group of a large file holds gigabytes of peaks, and the
    rows of a sample are spread over most of them.
    """
    wanted_rows = sorted(set(rows))
    with fsspec.open(location, "rb") as handle:
        parquet = pq.ParquetFile(handle)
        starts = [0]
        for index in range(parquet.num_row_groups):
            starts.append(starts[-1] + parquet.metadata.row_group(index).num_rows)
        wanted = sorted({bisect.bisect_right(starts, row) - 1 for row in wanted_rows})
        selected = pl.Series(wanted_rows, dtype=pl.UInt32).implode()
        parts = []
        for group in wanted:
            offset = starts[group]
            for batch in parquet.iter_batches(batch_size=batch_rows, row_groups=[group]):
                end = offset + batch.num_rows
                first = bisect.bisect_left(wanted_rows, offset)
                if first < len(wanted_rows) and wanted_rows[first] < end:
                    numbers = pl.int_range(offset, end, dtype=pl.UInt32, eager=True)
                    frame = pl.DataFrame(pl.from_arrow(batch)).with_columns(numbers.alias("row"))
                    parts.append(frame.filter(pl.col("row").is_in(selected)))
                offset = end
    if not parts:
        schema = pl.DataFrame(pl.from_arrow(parquet.schema_arrow.empty_table())).schema
        return pl.DataFrame(schema={**schema, "row": pl.UInt32})
    return pl.concat(parts, how="diagonal_relaxed")


def write_parquet(frame: pl.DataFrame, location: str) -> None:
    """Write ``frame`` as a Parquet file."""
    buffer = io.BytesIO()
    frame.write_parquet(buffer)
    write_bytes(buffer.getvalue(), location)


def write_list(frame: pl.DataFrame, location: str, training_files: Mapping[str, tuple[int, int]]) -> None:
    """Write a list of training rows that records the training files it was built on, as training checks it.

    ``training_files`` is ``{file name: (rows, bytes)}``, from ``instanovo.utils.training_files.describe_files``.
    """
    buffer = io.BytesIO()
    pq.write_table(with_training_files(frame, training_files), buffer)
    write_bytes(buffer.getvalue(), location)


def sha256(location: str) -> str:
    """The SHA-256 of a file's content, read in chunks."""
    digest = hashlib.sha256()
    with fsspec.open(location, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def file_name(location: str) -> str:
    """The last component of a path or URL."""
    return location.rstrip("/").rsplit("/", 1)[-1]

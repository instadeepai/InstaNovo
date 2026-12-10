"""Download ProteoBench's nine-species v2 MGF, after checking there is room for it.

The de novo (DDA-HCD) benchmark set: 779,879 annotated spectra in one public gzipped MGF,
2.6 GB to download and 6.4 GB unpacked, with the ground truth in its ``SEQ=`` lines. It is
unpacked as it arrives, so only the MGF is written, and ``inference/nine_species_v2.yaml``
reads it from the path this writes.

    python -m instanovo.scripts.download_nine_species_v2

The download is not resumable: a failure removes the partial file and the command is run
again. Nothing is written until the target disk has room for the unpacked MGF and the
reserve on top of it.
"""

from __future__ import annotations

import gzip
import io
import os
import shutil
from pathlib import Path
from typing import Protocol, runtime_checkable

import requests
import typer
from requests.adapters import HTTPAdapter
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TaskID, TimeRemainingColumn, TransferSpeedColumn
from urllib3.util.retry import Retry

URL = "https://proteobench.cubimed.rub.de/raws/DeNovo-HCD/nine_species_balanced_De_Novo.mgf.gz"
# Where the MGF lands under the data directory. inference/nine_species_v2.yaml reads the same path.
RELATIVE_PATH = Path("nine_species_v2") / "nine_species_balanced_De_Novo.mgf"
# The unpacked MGF, rounded up from 6.4 GB, and the space left free on top of it.
UNPACKED_BYTES = 7_000_000_000
RESERVE_BYTES = 5_000_000_000

HEADERS = {"User-Agent": "instanovo (github.com/instadeepai/InstaNovo)"}
RETRY_STATUSES = (429, 500, 502, 503, 504)
MAX_RETRIES = 3
BACKOFF_FACTOR = 2.0
# (connect, read) -- without a timeout a hung server never fails over to a retry.
TIMEOUTS = (10, 60)
CHUNK_BYTES = 1 << 20

# Each spectrum opens with BEGIN IONS on its own line. Counting the newline with it keeps the
# match off a line that merely ends in those words.
SPECTRUM_MARKER = b"\nBEGIN IONS"


def data_dir(override: Path | None = None) -> Path:
    """The directory to download into: ``--data-dir``, else ``$INSTANOVO_DATA_DIR``, else ``./data``."""
    return override or Path(os.environ.get("INSTANOVO_DATA_DIR", "data"))


def destination(directory: Path) -> Path:
    """The MGF's path under ``directory``."""
    return directory / RELATIVE_PATH


def free_bytes(path: Path) -> int:
    """Free space on the disk that holds ``path``, or its nearest existing parent."""
    probe = path
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free


def check_space(free: int, needed: int = UNPACKED_BYTES, reserve: int = RESERVE_BYTES) -> str | None:
    """A message saying why the MGF cannot fit, or None when it can."""
    if needed + reserve <= free:
        return None
    return (
        f"Not enough disk space: the MGF needs {needed / 1e9:,.0f} GB and {reserve / 1e9:,.0f} GB is kept free, "
        f"but only {free / 1e9:,.1f} GB is available. Free up space or choose another --data-dir (INSTANOVO_DATA_DIR)."
    )


def session_with_retries(max_retries: int = MAX_RETRIES, backoff_factor: float = BACKOFF_FACTOR) -> requests.Session:
    """A session that retries a request failing before the response body starts.

    A connection dropped mid-body is not retried: urllib3 cannot rewind a streamed download.
    Such a failure removes the partial file and the command is run again.
    """
    retry = Retry(
        total=max_retries,
        connect=max_retries,
        read=max_retries,
        status=max_retries,
        status_forcelist=RETRY_STATUSES,
        allowed_methods=frozenset({"GET"}),
        backoff_factor=backoff_factor,
        respect_retry_after_header=True,
    )
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


@runtime_checkable
class _ByteSource(Protocol):
    """Anything bytes can be read from, such as the raw stream of an HTTP response."""

    def read(self, n: int = -1, /) -> bytes:
        """Read up to ``n`` bytes, or everything that is left."""
        ...


class _Monitored:
    """A byte stream that advances a progress bar as the gzip reader pulls compressed bytes from it."""

    def __init__(self, stream: _ByteSource, progress: Progress, task: TaskID) -> None:
        self._stream = stream
        self._progress = progress
        self._task = task

    def read(self, n: int = -1, /) -> bytes:
        """Read from the wrapped stream, counting what came out."""
        chunk = self._stream.read(n)
        self._progress.update(self._task, advance=len(chunk))
        return chunk

    def seek(self, n: int, /) -> int:
        """Refuse to seek: the bytes arrive over the network and are read once."""
        raise io.UnsupportedOperation("the download is a one-pass stream")

    def seekable(self) -> bool:
        """Report the stream as unseekable, so nothing tries to rewind it."""
        return False


def unpack(source: io.BufferedIOBase, target: io.BufferedIOBase) -> int:
    """Copy ``source`` to ``target``, returning the number of spectra written."""
    spectra = 0
    # A leading newline so a spectrum starting at byte 0 is counted. The carry is shorter than
    # the marker, so no match can fall entirely inside it and be counted twice.
    carry = b"\n"
    while chunk := source.read(CHUNK_BYTES):
        target.write(chunk)
        window = carry + chunk
        spectra += window.count(SPECTRUM_MARKER)
        carry = window[-(len(SPECTRUM_MARKER) - 1) :]
    return spectra


def download(url: str, target: Path, session: requests.Session | None = None) -> int:
    """Stream the gzipped MGF to ``target``, unpacking as it arrives, and return the spectra written.

    The bytes go to a ``.part`` sibling that is renamed once the download completes, so an
    interrupted run never leaves a truncated file that looks like the finished MGF.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    http = session or session_with_retries()
    progress = Progress(
        DownloadColumn(),
        BarColumn(),
        "[progress.percentage]{task.percentage:>3.1f}%",
        "•",
        TransferSpeedColumn(),
        "•",
        TimeRemainingColumn(),
        console=Console(),
    )
    try:
        with http.get(url, stream=True, headers=HEADERS, timeout=TIMEOUTS) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            with progress:
                task = progress.add_task("download", total=total or None)
                compressed = _Monitored(response.raw, progress, task)
                with gzip.GzipFile(fileobj=compressed) as unpacked, partial.open("wb") as out:
                    spectra = unpack(unpacked, out)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(target)
    return spectra


app = typer.Typer()


@app.command()
def main(
    directory: Path = typer.Option(None, "--data-dir", help="Directory to download into, defaults to $INSTANOVO_DATA_DIR, or ./data"),
    url: str = typer.Option(URL, help="The gzipped MGF to download"),
    reserve_gb: float = typer.Option(RESERVE_BYTES / 1e9, help="Space left free on the target disk, in GB"),
) -> None:
    """Download ProteoBench's nine-species v2 MGF for `instanovo predict --config-name nine_species_v2`."""
    target = destination(data_dir(directory))
    if target.exists():
        typer.echo(f"{target} already exists.")
        raise typer.Exit()

    problem = check_space(free_bytes(target.parent), reserve=int(reserve_gb * 1e9))
    if problem:
        typer.echo(problem, err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Downloading {url} to {target}")
    spectra = download(url, target)
    typer.echo(f"Saved {spectra:,} spectra to {target}")


if __name__ == "__main__":
    app()

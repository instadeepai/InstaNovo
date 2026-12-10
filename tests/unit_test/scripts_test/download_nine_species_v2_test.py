"""instanovo.scripts.download_nine_species_v2 unpacks the public MGF and checks there is room first.

The download runs over a local HTTP server, so these tests need no network and no 2.6 GB.
"""

from __future__ import annotations

import gzip
import io
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import requests

from instanovo.scripts import download_nine_species_v2 as downloader

SPECTRUM = b"BEGIN IONS\nTITLE=%s\nSEQ=PEPTIDEK\n118.0 1.0\nEND IONS\n"
MGF = SPECTRUM % b"one" + SPECTRUM % b"two"


@pytest.fixture
def serve() -> Iterator[Callable[..., str]]:
    """Start local HTTP servers that answer any GET with a fixed body, and shut them down after."""
    servers = []

    def start(body: bytes, status: int = 200) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                """Keep the request log out of the test output."""

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/nine_species_balanced_De_Novo.mgf.gz"

    yield start
    for server in servers:
        server.shutdown()


def test_the_data_directory_follows_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """--data-dir wins, then $INSTANOVO_DATA_DIR, then ./data."""
    monkeypatch.delenv("INSTANOVO_DATA_DIR", raising=False)
    assert downloader.data_dir() == Path("data")

    monkeypatch.setenv("INSTANOVO_DATA_DIR", "/mnt/public")
    assert downloader.data_dir() == Path("/mnt/public")
    assert downloader.data_dir(Path("elsewhere")) == Path("elsewhere")


def test_counts_every_spectrum_and_writes_the_bytes_through() -> None:
    """The first spectrum starts at byte 0, with no newline in front of it."""
    written = io.BytesIO()
    assert downloader.unpack(io.BytesIO(MGF), written) == 2
    assert written.getvalue() == MGF


def test_counts_spectra_that_straddle_two_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """A marker split across chunk boundaries is counted once, not zero or twice."""
    monkeypatch.setattr(downloader, "CHUNK_BYTES", 3)
    written = io.BytesIO()
    assert downloader.unpack(io.BytesIO(MGF), written) == 2
    assert written.getvalue() == MGF


def test_does_not_count_begin_ions_inside_a_line() -> None:
    """Only a line that opens with BEGIN IONS starts a spectrum."""
    assert downloader.unpack(io.BytesIO(b"BEGIN IONS\nTITLE=see BEGIN IONS below\nEND IONS\n"), io.BytesIO()) == 1


def test_check_space_passes_when_the_mgf_and_the_reserve_fit() -> None:
    """Exactly enough room is enough."""
    assert downloader.check_space(free=downloader.UNPACKED_BYTES + downloader.RESERVE_BYTES) is None


def test_check_space_reports_the_shortfall() -> None:
    """One byte short is reported, with the numbers in it."""
    message = downloader.check_space(free=downloader.UNPACKED_BYTES + downloader.RESERVE_BYTES - 1)
    assert message is not None
    assert "Not enough disk space" in message
    assert "INSTANOVO_DATA_DIR" in message


def test_downloads_and_unpacks_into_place(serve: Callable[..., str], tmp_path: Path) -> None:
    """The MGF arrives unpacked at the target, with no leftover partial file."""
    url = serve(gzip.compress(MGF))
    target = downloader.destination(tmp_path)

    assert downloader.download(url, target, session=requests.Session()) == 2
    assert target.read_bytes() == MGF
    assert list(target.parent.iterdir()) == [target]


def test_a_truncated_download_leaves_nothing_behind(serve: Callable[..., str], tmp_path: Path) -> None:
    """A stream that ends mid-gzip removes the partial file rather than leaving a short MGF."""
    url = serve(gzip.compress(MGF)[:-10])
    target = downloader.destination(tmp_path)

    with pytest.raises(EOFError):
        downloader.download(url, target, session=requests.Session())

    assert not target.exists()
    assert list(target.parent.iterdir()) == []


def test_a_failed_request_leaves_nothing_behind(serve: Callable[..., str], tmp_path: Path) -> None:
    """A 404 raises and writes nothing."""
    url = serve(b"nope", status=404)
    target = downloader.destination(tmp_path)

    with pytest.raises(requests.HTTPError):
        downloader.download(url, target, session=requests.Session())

    assert not target.exists()
    assert list(target.parent.iterdir()) == []

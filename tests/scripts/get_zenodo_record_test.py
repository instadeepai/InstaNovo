import os
import threading
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest
import requests
from rich.progress import Progress, TaskID
from typer.testing import CliRunner

from instanovo.scripts.get_zenodo_record import (
    RECORD_ID,
    RETRY_STATUSES,
    _session_with_retries,
    app,
    get_zenodo,
    main,
    unzip_zenodo,
)


@pytest.fixture
def mock_response() -> Mock:
    """Create a mock response for requests.get."""
    mock = Mock()
    mock.status_code = 200  # Mock successful status code
    mock.headers.get.return_value = "1024"  # Mock content length
    # Create sample data to simulate chunks
    mock.iter_content.return_value = [b"test data" * 100]
    return mock


@pytest.fixture
def mock_zipfile() -> MagicMock:
    """Create a mock zipfile."""
    mock = MagicMock(spec=zipfile.ZipFile)
    return mock


@pytest.fixture
def runner() -> CliRunner:
    """Create a Typer CLI test runner."""
    return CliRunner()


class TestZenodoDownload:
    """Test cases for zenodo download functions."""

    def test_get_zenodo_success(self, mock_response: Mock, tmp_path: Any) -> None:
        """Test successful download of a Zenodo record."""
        # Setup
        zenodo_url: str = f"https://zenodo.org/records/{RECORD_ID}/files/test.zip"
        zip_path: str = str(tmp_path / "test.zip")
        progress: MagicMock = MagicMock(spec=Progress)
        task_id = TaskID(1)

        # Mock the session's get -- the download now goes through a retrying session, not requests.get
        with patch("requests.Session.get", return_value=mock_response):
            # Execute
            get_zenodo(zenodo_url, zip_path, progress, task_id)

            # Assert
            assert os.path.exists(zip_path)
            # Check progress was updated with total size
            progress.update.assert_any_call(task_id, total=1024)
            # Check progress was updated for each chunk
            progress.update.assert_any_call(task_id, advance=len(b"test data" * 100))

    def test_get_zenodo_request_exception(self) -> None:
        """Test handling of request exception during download."""
        # Setup
        zenodo_url: str = f"https://zenodo.org/records/{RECORD_ID}/files/test.zip"
        zip_path: str = "test.zip"
        progress: MagicMock = MagicMock(spec=Progress)
        task_id = TaskID(1)

        # Mock the session's get to raise an exception
        with patch("requests.Session.get", side_effect=requests.RequestException("Network error")):
            # Execute and assert
            with pytest.raises(requests.RequestException):
                get_zenodo(zenodo_url, zip_path, progress, task_id)

    def test_unzip_zenodo_success(self, tmp_path: Any) -> None:
        """Test successful extraction of a zip file."""
        # Setup
        zip_path: str = str(tmp_path / "test.zip")
        extract_path: str = str(tmp_path / "extracted")

        # Create a real test zip file
        with zipfile.ZipFile(zip_path, "w") as zipf:
            zipf.writestr("test.txt", "This is test content")

        # Execute
        unzip_zenodo(zip_path, extract_path)

        # Assert
        assert os.path.exists(extract_path)
        assert os.path.exists(os.path.join(extract_path, "test.txt"))

    def test_unzip_zenodo_bad_zipfile(self, tmp_path: Any) -> None:
        """Test handling of a bad zip file."""
        # Setup
        zip_path: str = str(tmp_path / "bad.zip")
        extract_path: str = str(tmp_path / "extracted")

        # Create an invalid zip file
        with open(zip_path, "w") as f:
            f.write("This is not a valid zip file")

        # Execute and assert
        with pytest.raises(zipfile.BadZipFile):
            unzip_zenodo(zip_path, extract_path)


class _FlakyZenodoHandler(BaseHTTPRequestHandler):
    """Answers `failures` requests with a 504, then serves the payload.

    A real socket, not a mock: the retry lives inside urllib3, below `Session.get`.
    """

    failures = 0
    attempts = 0
    payload = b"zip-bytes" * 32

    def do_GET(self) -> None:  # noqa: N802 -- name fixed by BaseHTTPRequestHandler
        """Fail for the first `failures` attempts, then return the payload."""
        type(self).attempts += 1
        if type(self).attempts <= type(self).failures:
            self.send_error(504, "Gateway Timeout")
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(type(self).payload)))
        self.end_headers()
        self.wfile.write(type(self).payload)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 -- name fixed by BaseHTTPRequestHandler
        """Silence the default stderr request log so it does not pollute pytest output."""


@pytest.fixture
def flaky_server() -> Iterator[tuple[str, type[_FlakyZenodoHandler]]]:
    """Serve `_FlakyZenodoHandler` on a loopback port, yielding its URL and the handler class.

    The handler's counters are class-level, so reset them here to avoid leaking between tests.
    """
    _FlakyZenodoHandler.attempts = 0
    _FlakyZenodoHandler.failures = 0

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FlakyZenodoHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # server_address[0] is typed as possibly bytes, so the URL uses the literal host.
    port = int(server.server_address[1])
    try:
        yield f"http://127.0.0.1:{port}/instanovo_test_resources.zip", _FlakyZenodoHandler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class TestZenodoDownloadRetries:
    """The download must survive Zenodo's transient 5xx responses."""

    def test_transient_gateway_errors_are_retried_until_the_download_succeeds(
        self, flaky_server: tuple[str, type[_FlakyZenodoHandler]], tmp_path: Any
    ) -> None:
        """Two 504s then a 200: the record still lands, intact, without the caller noticing."""
        url, handler = flaky_server
        handler.failures = 2
        zip_path = str(tmp_path / "record.zip")

        # backoff_factor=0: same retry path, no sleeps.
        get_zenodo(url, zip_path, MagicMock(spec=Progress), TaskID(1), session=_session_with_retries(backoff_factor=0))

        assert handler.attempts == 3, "expected the two 504s to be retried, then the 200 served"
        assert Path(zip_path).read_bytes() == handler.payload, "retried download must still be byte-exact"

    def test_exhausted_budget_still_reports_the_final_status_code(self, flaky_server: tuple[str, type[_FlakyZenodoHandler]], tmp_path: Any) -> None:
        """A server that never recovers fails naming 504, not a urllib3 MaxRetryError."""
        url, handler = flaky_server
        handler.failures = 1_000

        with pytest.raises(requests.RequestException, match="504"):
            get_zenodo(
                url, str(tmp_path / "record.zip"), MagicMock(spec=Progress), TaskID(1), session=_session_with_retries(max_retries=2, backoff_factor=0)
            )

        assert handler.attempts == 3, "expected the initial attempt plus max_retries=2"

    def test_the_status_codes_worth_retrying_are_covered(self) -> None:
        """504 is the one observed in CI, the rest are the other transient gateway answers."""
        assert set(RETRY_STATUSES) >= {429, 500, 502, 503, 504}

    def test_a_timeout_is_always_passed(self, mock_response: Mock, tmp_path: Any) -> None:
        """Without a timeout a hung gateway blocks the build forever instead of failing over."""
        with patch("requests.Session.get", return_value=mock_response) as mock_get:
            get_zenodo("https://zenodo.example/record.zip", str(tmp_path / "record.zip"), MagicMock(spec=Progress), TaskID(1))

        assert mock_get.call_args.kwargs.get("timeout") is not None


class TestMainCommand:
    """Test cases for the main Typer command."""

    def test_cli_successful_execution(self, runner: CliRunner, tmp_path: Any) -> None:
        """Test successful execution of the CLI command."""
        # Setup
        zip_path: str = str(tmp_path / "test.zip")
        extract_path: str = str(tmp_path / "extracted")

        # Mock the functions to avoid actual network/file operations
        with patch("instanovo.scripts.get_zenodo_record.get_zenodo") as mock_get:
            with patch("instanovo.scripts.get_zenodo_record.unzip_zenodo") as mock_unzip:
                with patch("os.path.exists", return_value=False):
                    with patch("os.listdir", return_value=[]):
                        with patch("builtins.open", create=True) as mock_open:
                            # Execute CLI command
                            result = runner.invoke(
                                app,
                                [
                                    "--zenodo-url",
                                    f"https://zenodo.org/records/{RECORD_ID}/files/test.zip",
                                    "--zip-path",
                                    zip_path,
                                    "--extract-path",
                                    extract_path,
                                ],
                            )

        # Assert
        assert result.exit_code == 0
        mock_get.assert_called_once()
        mock_unzip.assert_called_once()
        mock_open.assert_called_with(f"{extract_path}/record_id.txt", "w")

    def test_cli_skips_when_directory_exists(self, runner: CliRunner, tmp_path: Any) -> None:
        """Test CLI skips download when target directory exists with matching record ID."""
        # Setup - create directory with a file and the record_id.txt file
        extract_path: str = str(tmp_path / "extracted")
        os.makedirs(extract_path, exist_ok=True)
        with open(os.path.join(extract_path, "dummy.txt"), "w") as f:
            f.write("test")
        with open(os.path.join(extract_path, "record_id.txt"), "w") as f:
            f.write(RECORD_ID)

        # Execute CLI command
        result = runner.invoke(
            app,
            [
                "--zenodo-url",
                f"https://zenodo.org/records/{RECORD_ID}/files/test.zip",
                "--zip-path",
                "test.zip",
                "--extract-path",
                extract_path,
            ],
        )

        # Assert
        assert result.exit_code == 0
        assert "Record is up to date" in result.stdout or "skipping download" in result.stdout

    def test_main_with_parameters(self) -> None:
        """Test main function with different parameters."""
        with patch("instanovo.scripts.get_zenodo_record.get_zenodo") as mock_get:
            with patch("instanovo.scripts.get_zenodo_record.unzip_zenodo") as mock_unzip:
                with patch("os.path.exists", return_value=False):
                    with patch("os.listdir", return_value=[]):
                        with patch("builtins.open", create=True) as mock_open:
                            # We need to patch the Progress creation and usage
                            with patch("rich.progress.Progress"):
                                # Test parameters
                                zenodo_url: str = "https://zenodo.org/records/12345/files/test.zip"
                                zip_path: str = "custom.zip"
                                extract_path: str = "./custom"

                                main(zenodo_url=zenodo_url, zip_path=zip_path, extract_path=extract_path)

        # Verify that the functions were called with correct parameters
        mock_get.assert_called_once()
        assert mock_get.call_args[0][0] == zenodo_url
        assert mock_get.call_args[0][1] == zip_path

        mock_unzip.assert_called_once()
        assert mock_unzip.call_args[0][0] == zip_path
        assert mock_unzip.call_args[0][1] == extract_path

        mock_open.assert_called_with(f"{extract_path}/record_id.txt", "w")


@pytest.mark.parametrize(
    "zenodo_url,zip_path,extract_path",
    [
        (f"https://zenodo.org/records/{RECORD_ID}/files/custom.zip", "custom.zip", "./custom"),
        ("https://zenodo.org/records/12345/files/test.zip", "other.zip", "./other"),
    ],
)
def test_cli_with_different_parameters(runner: CliRunner, zenodo_url: str, zip_path: str, extract_path: str) -> None:
    """Test CLI with different parameters."""
    with patch("instanovo.scripts.get_zenodo_record.get_zenodo") as mock_get:
        with patch("instanovo.scripts.get_zenodo_record.unzip_zenodo") as mock_unzip:
            with patch("os.path.exists", return_value=False):
                with patch("os.listdir", return_value=[]):
                    with patch("builtins.open", create=True) as mock_open:
                        # Execute CLI command with different parameters
                        result = runner.invoke(
                            app,
                            [
                                "--zenodo-url",
                                zenodo_url,
                                "--zip-path",
                                zip_path,
                                "--extract-path",
                                extract_path,
                            ],
                        )

    # Assert
    assert result.exit_code == 0
    mock_get.assert_called_once()
    mock_unzip.assert_called_once()
    mock_open.assert_called_with(f"{extract_path}/record_id.txt", "w")

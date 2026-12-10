import io
import json
import logging
from importlib import resources
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import requests

from instanovo.utils.file_downloader import MAX_RETRIES, download_file, log_model_note, remote_size

URL = "https://example.com/model.ckpt"
CHECKPOINT_BYTES = b"PK\x03\x04" + b"\x00" * 2044


def make_response(status_code: int, body: bytes, content_type: str, content_length: int | None = None) -> requests.Response:
    """Build a requests.Response with the given status, body and headers."""
    response = requests.Response()
    response.status_code = status_code
    response.reason = "OK" if status_code == 200 else "Error"
    response.raw = io.BytesIO(body)
    response.headers["content-type"] = content_type
    response.headers["content-length"] = str(len(body) if content_length is None else content_length)
    return response


def download(tmp_path: Path, *responses: requests.Response | Exception) -> Path:
    """Run download_file against mocked responses, one per attempt, and return the target path.

    A single response answers every attempt. Backoff sleeps are skipped.
    """
    path = tmp_path / "model.ckpt"
    answers: dict[str, Any] = {"return_value": responses[0]} if len(responses) == 1 else {"side_effect": list(responses)}
    with patch("instanovo.utils.file_downloader.requests.get", **answers), patch("instanovo.utils.file_downloader.time.sleep"):
        download_file(URL, path, "model-v1", "model.ckpt")
    return path


def test_downloads_the_checkpoint(tmp_path: Path) -> None:
    """A complete binary response is saved at the target path."""
    path = download(tmp_path, make_response(200, CHECKPOINT_BYTES, "application/octet-stream"))

    assert path.read_bytes() == CHECKPOINT_BYTES
    assert list(tmp_path.iterdir()) == [path]


def test_not_found_raises(tmp_path: Path) -> None:
    """A 404 names the missing model."""
    with pytest.raises(ValueError, match="not found"):
        download(tmp_path, make_response(404, b"Not Found", "text/plain"))

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("status_code", [403, 429, 500, 503])
def test_error_status_raises(tmp_path: Path, status_code: int) -> None:
    """Any other error status raises and leaves nothing in the cache."""
    with pytest.raises(ValueError, match=f"Status code: {status_code}"):
        download(tmp_path, make_response(status_code, CHECKPOINT_BYTES, "application/octet-stream"))

    assert list(tmp_path.iterdir()) == []


def test_html_page_raises(tmp_path: Path) -> None:
    """A web page served with status 200 is not saved as the checkpoint."""
    page = b"<!DOCTYPE html><html><body>Access denied</body></html>"

    with pytest.raises(ValueError, match="text/html page instead of the checkpoint.*Access denied"):
        download(tmp_path, make_response(200, page, "text/html; charset=utf-8"))

    assert list(tmp_path.iterdir()) == []


def test_incomplete_download_raises(tmp_path: Path) -> None:
    """A body shorter than content-length raises and leaves nothing in the cache."""
    response = make_response(200, CHECKPOINT_BYTES, "application/octet-stream", content_length=len(CHECKPOINT_BYTES) + 1)

    with pytest.raises(ValueError, match="incomplete"):
        download(tmp_path, response)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("status_code", [429, 502, 503, 504])
def test_transient_errors_are_retried(tmp_path: Path, status_code: int) -> None:
    """Rate limiting and server errors are retried, and a later success is saved."""
    path = download(
        tmp_path,
        make_response(status_code, b"<html>busy</html>", "text/html"),
        make_response(status_code, b"<html>busy</html>", "text/html"),
        make_response(200, CHECKPOINT_BYTES, "application/octet-stream"),
    )

    assert path.read_bytes() == CHECKPOINT_BYTES


def test_dropped_connections_are_retried(tmp_path: Path) -> None:
    """Timeouts and dropped connections are retried too."""
    path = download(
        tmp_path,
        requests.ConnectionError("reset by peer"),
        requests.Timeout("read timed out"),
        make_response(200, CHECKPOINT_BYTES, "application/octet-stream"),
    )

    assert path.read_bytes() == CHECKPOINT_BYTES


def test_retries_give_up(tmp_path: Path) -> None:
    """After the last retry the error is raised, and nothing is cached."""
    failures = [requests.ConnectionError("reset by peer")] * (MAX_RETRIES + 1)

    with pytest.raises(ValueError, match=f"after {MAX_RETRIES + 1} attempts"):
        download(tmp_path, *failures)
    assert list(tmp_path.iterdir()) == []


def test_client_errors_are_not_retried(tmp_path: Path) -> None:
    """A 403 is not transient, so it fails on the first attempt."""
    with (
        patch("instanovo.utils.file_downloader.requests.get", return_value=make_response(403, b"Forbidden", "text/plain")) as get,
        patch("instanovo.utils.file_downloader.time.sleep"),
        pytest.raises(ValueError, match="Status code: 403"),
    ):
        download_file(URL, tmp_path / "model.ckpt", "model-v1", "model.ckpt")
    assert get.call_count == 1


def test_remote_size_reads_the_content_length() -> None:
    """The size comes from the response's headers."""
    response = make_response(200, CHECKPOINT_BYTES, "application/octet-stream", content_length=379_222_924)
    with patch("instanovo.utils.file_downloader.requests.get", return_value=response):
        assert remote_size(URL) == 379_222_924


@pytest.mark.parametrize(
    "answer",
    [
        make_response(404, b"Not Found", "text/plain"),
        make_response(200, CHECKPOINT_BYTES, "application/octet-stream", content_length=-1),
        requests.ConnectionError("no network"),
    ],
    ids=["error status", "no usable length", "offline"],
)
def test_remote_size_is_none_when_the_server_gives_none(answer: requests.Response | Exception) -> None:
    """An error status, a missing or unusable length and a failed connection all give no size."""
    with patch("instanovo.utils.file_downloader.requests.get", side_effect=[answer]):
        assert remote_size(URL) is None


def test_a_model_note_is_warned_about(caplog: pytest.LogCaptureFixture) -> None:
    """A caveat in models.json reaches whoever loads the checkpoint, not only the docs."""
    with caplog.at_level(logging.WARNING):
        log_model_note("instanovo-v1.0.0", {"remote": "https://example/x.ckpt", "note": "its cysteines are unreliable"})

    assert "instanovo-v1.0.0" in caplog.text
    assert "its cysteines are unreliable" in caplog.text


def test_an_entry_without_a_note_says_nothing(caplog: pytest.LogCaptureFixture) -> None:
    """Most checkpoints have no caveat, and loading them must stay quiet."""
    with caplog.at_level(logging.WARNING):
        log_model_note("instanovo-v1.2.0", {"remote": "https://example/x.ckpt"})

    assert caplog.text == ""


def test_an_empty_note_says_nothing(caplog: pytest.LogCaptureFixture) -> None:
    """An entry left with an empty note must not warn with no message."""
    with caplog.at_level(logging.WARNING):
        log_model_note("instanovo-v1.2.0", {"remote": "https://example/x.ckpt", "note": ""})

    assert caplog.text == ""


def test_the_shipped_notes_are_usable_sentences() -> None:
    """Every note in the shipped models.json is prose a user can act on.

    The warning reads `<model id>: <note>`, so a note that is a bare word or that repeats
    the model id would produce a line that tells nobody anything.
    """
    with resources.files("instanovo").joinpath("models.json").open(encoding="utf-8") as handle:
        models = json.load(handle)

    notes = {model_id: entry["note"] for family in models.values() for model_id, entry in family.items() if entry.get("note")}
    assert notes, "no shipped checkpoint carries a note, this test is checking nothing"
    for model_id, note in notes.items():
        assert len(note.split()) >= 5, f"{model_id}'s note is too terse to act on: {note!r}"
        assert model_id not in note, f"{model_id}'s note repeats the model id, which the warning already prints"

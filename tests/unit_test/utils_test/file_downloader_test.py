import io
import json
import logging
from collections.abc import Iterator
from importlib import resources
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import requests
from urllib3.exceptions import ProtocolError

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


class DroppingBody(io.BytesIO):
    """A response body whose connection is reset after its bytes are read.

    It streams like urllib3's response, so requests turns the reset into a ChunkedEncodingError.
    """

    def stream(self, amt: int, decode_content: bool | None = None) -> Iterator[bytes]:
        """Yield the body in chunks of ``amt`` bytes, then fail as a reset connection does."""
        while chunk := self.read(amt):
            yield chunk
        raise ProtocolError("Connection broken", ConnectionResetError(104, "Connection reset by peer"))


def dropping_response(body: bytes, sent: int, content_length: int | None = None) -> requests.Response:
    """A 200 response for ``body`` whose connection drops after ``sent`` bytes."""
    response = make_response(200, b"", "application/octet-stream", len(body) if content_length is None else content_length)
    response.raw = DroppingBody(body[:sent])
    return response


def range_response(body: bytes, start: int, sent: int | None = None, total: int | None = None) -> requests.Response:
    """A 206 response for ``body`` from byte ``start`` on, whose connection drops after ``sent`` bytes when given."""
    rest = body[start:]
    response = make_response(206, rest, "application/octet-stream")
    response.headers["content-range"] = f"bytes {start}-{len(body) - 1}/{len(body) if total is None else total}"
    if sent is not None:
        response.raw = DroppingBody(rest[:sent])
    return response


def download_with_requests(tmp_path: Path, *responses: requests.Response | Exception) -> tuple[Path, list[dict[str, str] | None]]:
    """Run download_file against mocked responses, and return the target path and each request's headers."""
    path = tmp_path / "model.ckpt"
    with (
        patch("instanovo.utils.file_downloader.requests.get", side_effect=list(responses)) as get,
        patch("instanovo.utils.file_downloader.time.sleep"),
    ):
        try:
            download_file(URL, path, "model-v1", "model.ckpt")
        finally:
            headers = [call.kwargs.get("headers") for call in get.call_args_list]
    return path, headers


def test_a_dropped_download_resumes_where_it_stopped(tmp_path: Path) -> None:
    """A connection reset partway through the body asks for the rest of the file, and the result is the whole file."""
    path, headers = download_with_requests(tmp_path, dropping_response(CHECKPOINT_BYTES, 1000), range_response(CHECKPOINT_BYTES, 1000))

    assert path.read_bytes() == CHECKPOINT_BYTES
    assert headers == [None, {"Range": "bytes=1000-"}]
    assert list(tmp_path.iterdir()) == [path]


def test_a_download_that_drops_repeatedly_resumes_each_time(tmp_path: Path) -> None:
    """Drops that each follow new bytes don't use up the retry budget, so more of them than MAX_RETRIES still finish."""
    step = 100
    responses = [dropping_response(CHECKPOINT_BYTES, step)]
    responses += [range_response(CHECKPOINT_BYTES, start, sent=step) for start in range(step, (MAX_RETRIES + 3) * step, step)]
    responses.append(range_response(CHECKPOINT_BYTES, (MAX_RETRIES + 3) * step))

    path, headers = download_with_requests(tmp_path, *responses)

    assert path.read_bytes() == CHECKPOINT_BYTES
    assert headers[1:] == [{"Range": f"bytes={start}-"} for start in range(step, (MAX_RETRIES + 4) * step, step)]


def test_a_server_without_range_support_restarts_the_download(tmp_path: Path) -> None:
    """A 200 answer to a Range request carries the whole file, which replaces the bytes written so far."""
    path, headers = download_with_requests(
        tmp_path, dropping_response(CHECKPOINT_BYTES, 1000), make_response(200, CHECKPOINT_BYTES, "application/octet-stream")
    )

    assert path.read_bytes() == CHECKPOINT_BYTES
    assert headers == [None, {"Range": "bytes=1000-"}]


def test_resuming_gives_up_after_drops_without_progress(tmp_path: Path) -> None:
    """Drops that bring no new bytes use up the retry budget, and then nothing is left in the cache."""
    responses = [dropping_response(CHECKPOINT_BYTES, 1000)] + [range_response(CHECKPOINT_BYTES, 1000, sent=0) for _ in range(MAX_RETRIES)]

    with pytest.raises(ValueError, match=f"dropped {MAX_RETRIES + 1} times in a row at byte 1000"):
        download_with_requests(tmp_path, *responses)
    assert list(tmp_path.iterdir()) == []


def test_a_changed_size_on_resume_raises(tmp_path: Path) -> None:
    """A Content-Range size that differs from the first response's means the file changed, so the download fails."""
    responses = [dropping_response(CHECKPOINT_BYTES, 1000), range_response(CHECKPOINT_BYTES, 1000, total=len(CHECKPOINT_BYTES) + 1)]

    with pytest.raises(ValueError, match="file changed on the server"):
        download_with_requests(tmp_path, *responses)
    assert list(tmp_path.iterdir()) == []


def test_a_range_from_the_wrong_byte_raises(tmp_path: Path) -> None:
    """A 206 that doesn't start where the download stopped can't be appended."""
    responses = [dropping_response(CHECKPOINT_BYTES, 1000), range_response(CHECKPOINT_BYTES, 500)]

    with pytest.raises(ValueError, match="at byte 1000: the server sent the range 'bytes 500-"):
        download_with_requests(tmp_path, *responses)
    assert list(tmp_path.iterdir()) == []


def test_an_error_on_resume_raises(tmp_path: Path) -> None:
    """An error status in answer to the Range request fails the download and leaves nothing in the cache."""
    responses = [dropping_response(CHECKPOINT_BYTES, 1000), make_response(403, b"Forbidden", "text/plain")]

    with pytest.raises(ValueError, match="Status code: 403"):
        download_with_requests(tmp_path, *responses)
    assert list(tmp_path.iterdir()) == []


def test_a_drop_after_the_last_byte_keeps_the_file(tmp_path: Path) -> None:
    """A connection that drops once every byte has arrived needs no second request."""
    path, headers = download_with_requests(tmp_path, dropping_response(CHECKPOINT_BYTES, len(CHECKPOINT_BYTES)))

    assert path.read_bytes() == CHECKPOINT_BYTES
    assert headers == [None]


def test_a_range_of_unknown_size_resumes(tmp_path: Path) -> None:
    """A Content-Range whose size is "*" gives no size to compare, so the rest of the file is appended."""
    resumed = range_response(CHECKPOINT_BYTES, 1000)
    resumed.headers["content-range"] = f"bytes 1000-{len(CHECKPOINT_BYTES) - 1}/*"

    path, headers = download_with_requests(tmp_path, dropping_response(CHECKPOINT_BYTES, 1000), resumed)

    assert path.read_bytes() == CHECKPOINT_BYTES
    assert headers == [None, {"Range": "bytes=1000-"}]


def test_a_download_without_a_size_resumes_until_the_body_ends(tmp_path: Path) -> None:
    """Without a Content-Length a drop is always resumed, and the file is saved without a size check."""
    first = dropping_response(CHECKPOINT_BYTES, 1000)
    del first.headers["content-length"]

    path, headers = download_with_requests(tmp_path, first, range_response(CHECKPOINT_BYTES, 1000))

    assert path.read_bytes() == CHECKPOINT_BYTES
    assert headers == [None, {"Range": "bytes=1000-"}]


@pytest.mark.parametrize("content_range", ["", "bytes */2048", "bytes=1000-2047/2048"])
def test_a_206_without_a_readable_range_raises(tmp_path: Path, content_range: str) -> None:
    """A 206 whose Content-Range is missing or malformed can't be placed in the file."""
    resumed = range_response(CHECKPOINT_BYTES, 1000)
    resumed.headers["content-range"] = content_range

    with pytest.raises(ValueError, match="at byte 1000: the server sent the range"):
        download_with_requests(tmp_path, dropping_response(CHECKPOINT_BYTES, 1000), resumed)
    assert list(tmp_path.iterdir()) == []


def test_a_restart_that_also_drops_resumes_from_its_own_bytes(tmp_path: Path) -> None:
    """A whole-file 200 after a Range request restarts the count, so the next Range starts at its bytes."""
    path, headers = download_with_requests(
        tmp_path,
        dropping_response(CHECKPOINT_BYTES, 1000),
        dropping_response(CHECKPOINT_BYTES, 300),
        range_response(CHECKPOINT_BYTES, 300),
    )

    assert path.read_bytes() == CHECKPOINT_BYTES
    assert headers == [None, {"Range": "bytes=1000-"}, {"Range": "bytes=300-"}]


def test_a_download_without_a_content_length_is_saved(tmp_path: Path) -> None:
    """A server that gives no size still delivers the file, there is just no size to check it against."""
    response = make_response(200, CHECKPOINT_BYTES, "application/octet-stream")
    del response.headers["content-length"]

    path = download(tmp_path, response)

    assert path.read_bytes() == CHECKPOINT_BYTES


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

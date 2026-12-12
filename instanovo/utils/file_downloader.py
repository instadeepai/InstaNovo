import os
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from instanovo.__init__ import console
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_RETRIES = 5
BACKOFF_SECONDS = 2.0
# Seconds to connect, and to wait for each chunk once connected.
TIMEOUT = (10, 60)
CHUNK_SIZE = 1024 * 1024
# What iter_content raises when the connection drops partway through the body. requests wraps
# urllib3's ProtocolError and ReadTimeoutError in these.
STREAM_ERRORS = (requests.exceptions.ChunkedEncodingError, requests.ConnectionError, requests.Timeout)
# A 206 response's Content-Range, such as "bytes 1000-2047/2048". The size is "*" when unknown.
CONTENT_RANGE = re.compile(r"bytes (\d+)-\d+/(\d+|\*)")


def log_model_note(model_id: str, model_info: Mapping[str, Any]) -> None:
    """Warn about a checkpoint whose `models.json` entry carries a note.

    A caveat that lives only in the documentation reaches whoever reads the documentation.
    `instanovo-v1.0.0` represents most cysteines as unmodified, and until this existed the
    only warning was a line in `docs/reference/models.md`: loading it told you nothing.

    Args:
        model_id: The key the caller asked for, as it appears in `models.json`.
        model_info: That key's entry. A note is optional, entries without one say nothing.
    """
    note = model_info.get("note")
    if note:
        logger.warning(f"{model_id}: {note}")


def download_file(url: str, path: Path, model_id: str, file_name: str) -> None:
    """Download a file with a progress bar.

    The file is written to a temporary ``.part`` file next to ``path`` and only moved
    into place once the download is complete, so a failed download never leaves a file
    at ``path`` for later calls to load from the cache.

    Args:
        url:
            The URL to download the file from.
        path:
            The path to save the file to.
        model_id:
            The model ID.
        file_name:
            The name of the file to download.

    Rate limiting (429), server errors (5xx), timeouts and dropped connections are retried
    with exponential backoff before giving up.

    A connection that drops partway through the file is picked up where it stopped. The
    bytes already written are kept and the rest is requested with a ``Range`` header. A
    server that answers with the whole file instead is read again from the start. The
    retry budget counts drops in a row without a new byte, so a slow connection that
    drops every few minutes still finishes.

    Raises:
        ValueError: If the server answers with an error status, sends a text or HTML
            page instead of the file, changes the file's size between requests, or the
            download is incomplete.
    """
    path = Path(path)
    logger.info(f"Downloading model {model_id} from {url}")
    response = _get_with_retries(url, model_id)
    _check_response(response, url, model_id)

    total_size = _content_length(response)
    part_path = path.with_name(path.name + ".part")
    written = 0
    drops = 0
    try:
        with (
            open(part_path, "wb") as file,
            tqdm(
                desc=file_name,
                total=total_size,
                unit="iB",
                unit_scale=True,
                unit_divisor=1024,
            ) as progress_bar,
        ):
            while True:
                try:
                    for data in response.iter_content(chunk_size=CHUNK_SIZE):
                        written += file.write(data)
                        progress_bar.update(len(data))
                        drops = 0
                    break
                except STREAM_ERRORS as e:
                    response.close()
                    if written == total_size:
                        break
                    if drops == MAX_RETRIES:
                        raise ValueError(
                            f"Could not download model {model_id} from {url}: the connection dropped {MAX_RETRIES + 1} times in a row "
                            f"at byte {written} without sending more: {e}"
                        ) from e
                    delay = BACKOFF_SECONDS * 2**drops
                    drops += 1
                    logger.warning(f"Downloading model {model_id} stopped at byte {written} ({e}); resuming in {delay:.0f}s")
                    time.sleep(delay)
                    response, start = _resume(url, model_id, written, total_size)
                    if start == 0:
                        file.seek(0)
                        file.truncate()
                        written = 0
                        progress_bar.reset()
        downloaded_size = os.path.getsize(part_path)
        if total_size is not None and downloaded_size != total_size:
            raise ValueError(
                f"Downloaded file is incomplete. Expected size of {total_size} bytes does not match downloaded size of {downloaded_size} bytes."
            )
        part_path.replace(path)
    finally:
        part_path.unlink(missing_ok=True)

    logger.info(f"Cached model {model_id} at {path}")


def remote_size(url: str) -> int | None:
    """The size in bytes the server gives for ``url``, or None when it can't be read.

    Only the response's headers are read, the body is not downloaded.
    """
    try:
        response = requests.get(url, stream=True, timeout=TIMEOUT)
    except requests.RequestException:
        return None
    with response:
        return _content_length(response) if response.ok else None


def _get_with_retries(url: str, model_id: str, headers: Mapping[str, str] | None = None) -> requests.Response:
    """GET ``url`` as a stream, retrying transient failures with exponential backoff."""
    for attempt in range(MAX_RETRIES + 1):
        delay = BACKOFF_SECONDS * 2**attempt
        try:
            response = requests.get(url, stream=True, timeout=TIMEOUT, headers=headers)
        except (requests.ConnectionError, requests.Timeout) as e:
            if attempt == MAX_RETRIES:
                raise ValueError(f"Could not download model {model_id} from {url} after {MAX_RETRIES + 1} attempts: {e}") from e
            logger.warning(f"Downloading model {model_id} failed ({e}); retrying in {delay:.0f}s")
        else:
            if response.status_code not in RETRY_STATUSES or attempt == MAX_RETRIES:
                return response
            response.close()
            logger.warning(f"Downloading model {model_id} got {response.status_code} {response.reason}; retrying in {delay:.0f}s")
        time.sleep(delay)
    raise AssertionError("unreachable")


def _check_response(response: requests.Response, url: str, model_id: str) -> None:
    """Raise unless ``response`` is a success that carries the file."""
    if response.status_code == 404:
        raise ValueError(f"Model {model_id} not found at {url}. Status code: {response.status_code}")
    if not response.ok:
        raise ValueError(f"Could not download model {model_id} from {url}. Status code: {response.status_code} {response.reason}")

    # A proxy, login wall or rate limiter can answer 200 with a web page instead of the file.
    content_type = response.headers.get("content-type", "").split(";")[0].strip()
    if content_type.startswith("text/"):
        raise ValueError(
            f"Could not download model {model_id} from {url}: the server sent a {content_type} page instead of the checkpoint. "
            f"The page starts with: {response.text.lstrip()[:200]!r}"
        )


def _content_length(response: requests.Response) -> int | None:
    """The size in bytes of ``response``'s body, or None when the server doesn't give it."""
    length = response.headers.get("content-length", "")
    return int(length) if length.isdigit() else None


def _resume(url: str, model_id: str, offset: int, total_size: int | None) -> tuple[requests.Response, int]:
    """Request ``url`` from byte ``offset`` on, and return the response with the byte its body starts at.

    A server that supports ranges answers 206 with the rest of the file, which starts at ``offset``.
    One that doesn't answers 200 with the whole file, which starts at 0.

    Args:
        url: The file to request.
        model_id: The model the file belongs to, for messages.
        offset: The number of bytes already written, the first byte to request.
        total_size: The size the first response gave, or None if it gave none.

    Returns:
        The open response, and the byte of the file its body starts at: ``offset`` or 0.

    Raises:
        ValueError: If the server answers with an error, sends a range that doesn't start at
            ``offset``, or gives a size that differs from ``total_size``.
    """
    response = _get_with_retries(url, model_id, headers={"Range": f"bytes={offset}-"})
    _check_response(response, url, model_id)
    if response.status_code == 206:
        content_range = response.headers.get("content-range", "")
        match = CONTENT_RANGE.fullmatch(content_range)
        if match is None or int(match[1]) != offset:
            response.close()
            raise ValueError(f"Could not resume model {model_id} from {url} at byte {offset}: the server sent the range {content_range!r}.")
        start, size = offset, None if match[2] == "*" else int(match[2])
    else:
        start, size = 0, _content_length(response)
    if total_size is not None and size is not None and size != total_size:
        response.close()
        raise ValueError(
            f"Could not resume model {model_id} from {url}: the server gives its size as {size} bytes, not the {total_size} it gave "
            "when the download started. The file changed on the server, download it again from the start."
        )
    return response, start

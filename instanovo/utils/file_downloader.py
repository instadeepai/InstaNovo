import os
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

    Raises:
        ValueError: If the server answers with an error status, sends a text or HTML
            page instead of the file, or the download is incomplete.
    """
    path = Path(path)
    logger.info(f"Downloading model {model_id} from {url}")
    response = _get_with_retries(url, model_id)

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

    total_size = int(response.headers.get("content-length", 0))
    part_path = path.with_name(path.name + ".part")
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
            for data in response.iter_content(chunk_size=1024):
                size = file.write(data)
                progress_bar.update(size)
        downloaded_size = os.path.getsize(part_path)
        if downloaded_size != total_size:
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
        length = response.headers.get("content-length", "") if response.ok else ""
    return int(length) if length.isdigit() else None


def _get_with_retries(url: str, model_id: str) -> requests.Response:
    """GET ``url`` as a stream, retrying transient failures with exponential backoff."""
    for attempt in range(MAX_RETRIES + 1):
        delay = BACKOFF_SECONDS * 2**attempt
        try:
            response = requests.get(url, stream=True, timeout=TIMEOUT)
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

# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "requests",
#     "typer",
#     "rich",
#     "urllib3",
# ]
# ///

from __future__ import annotations

import logging
import os
import zipfile

import requests
import typer
from requests.adapters import HTTPAdapter
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskID,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from urllib3.util.retry import Retry

logger = logging.getLogger()
logger.setLevel(logging.INFO)


RECORD_ID = "25012920"

# Zenodo's gateway intermittently answers 5xx, retry rather than fail the caller.
RETRY_STATUSES = (429, 500, 502, 503, 504)
MAX_RETRIES = 5
# Sleeps 0 + 2 + 4 + 8 + 16 = ~30s across the five attempts.
BACKOFF_FACTOR = 2.0
# (connect, read) -- without a timeout a hung gateway never fails over to a retry.
TIMEOUTS = (10, 60)


def _session_with_retries(max_retries: int = MAX_RETRIES, backoff_factor: float = BACKOFF_FACTOR) -> requests.Session:
    """Build a requests session that retries transient upstream failures.

    `raise_on_status=False` leaves the status check to the caller, so an exhausted budget still
    reports the final status code. Only failures up to the response headers are retried -- a
    connection dropped mid-body is not, since urllib3 cannot rewind a streamed download.

    Args:
        max_retries: Attempts to make after the initial request, per failure class.
        backoff_factor: Multiplier for the exponential sleep between attempts. Pass 0 to disable.

    Returns:
        A session with the retry policy mounted for both http and https.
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
        raise_on_status=False,
    )
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def get_zenodo(
    zenodo_url: str,
    zip_path: str,
    progress: Progress,
    task_id: TaskID,
    session: requests.Session | None = None,
) -> None:
    """Fetches specified zenodo record.

    Args:
        zenodo_url: URL of the record archive to download.
        zip_path: Path the archive is written to.
        progress: Rich progress instance driving the download bar.
        task_id: Progress task to update.
        session: Session to download with. Defaults to one that retries transient failures,
            pass your own to control the retry policy.
    """
    try:
        headers = {"User-Agent": "instanovo (github.com/instadeepai/InstaNovo)"}
        http = session or _session_with_retries()
        response = http.get(zenodo_url, stream=True, headers=headers, timeout=TIMEOUTS)
        if response.status_code != 200:
            raise requests.RequestException(f"Failed to download the Zenodo record: {response.status_code}")
        total_size = int(response.headers.get("content-length", 0))
        progress.update(task_id, total=total_size)

        with open(zip_path, "wb") as file:
            for data in response.iter_content(chunk_size=8192):
                file.write(data)
                progress.update(task_id, advance=len(data))

        logger.info(f"Zip file at url {zenodo_url} downloaded to {zip_path}.")

    except requests.RequestException as e:
        logger.error(f"Failed to download the Zenodo record: {e}")
        raise


def unzip_zenodo(zip_path: str, extract_path: str) -> None:
    """Extracts zip file to specified location."""
    try:
        os.makedirs(extract_path, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_path)

        logger.info(f"Zip files extracted to {extract_path}")

    except zipfile.BadZipFile as e:
        logger.error(f"Failed to unzip the file: {e}")
        raise


app = typer.Typer()


@app.command()
def main(
    zenodo_url: str = typer.Option(
        f"https://zenodo.org/records/{RECORD_ID}/files/instanovo_test_resources.zip",
        help="URL of the Zenodo record to download",
    ),
    zip_path: str = typer.Option(
        "./tests/instanovo_test_resources.zip",
        help="Path where the downloaded zip file will be saved",
    ),
    extract_path: str = typer.Option("./tests/instanovo_test_resources", help="Path where the zip file contents will be extracted"),
) -> None:
    """Downloads and extracts the zenodo record used for unit and integration tests."""
    if os.path.exists(f"{extract_path}") and os.listdir(f"{extract_path}"):
        if os.path.exists(f"{extract_path}/record_id.txt"):
            with open(f"{extract_path}/record_id.txt") as f:
                record_id = f.read().strip()
            if record_id == RECORD_ID:
                typer.echo(f"Record is up to date, skipping download and extraction. Path '{extract_path}' already exists and is non-empty.")
                raise typer.Exit()
            else:
                typer.echo("Record is outdated, downloading new record.")
        else:
            typer.echo("Record ID is not documented, downloading new record.")

    console = Console()  # Create a Console instance for Rich
    progress = Progress(
        DownloadColumn(),
        BarColumn(),
        "[progress.percentage]{task.percentage:>3.1f}%",
        "•",
        TransferSpeedColumn(),
        "•",
        TimeRemainingColumn(),
        console=console,  # Pass the console instance to Progress
    )

    task_id = progress.add_task("download", filename=zip_path, start=False)

    with progress:
        progress.start_task(task_id)
        get_zenodo(zenodo_url, zip_path, progress, task_id)

    unzip_zenodo(zip_path, extract_path)

    with open(f"{extract_path}/record_id.txt", "w") as f:
        f.write(RECORD_ID)


if __name__ == "__main__":
    app()

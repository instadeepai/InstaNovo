"""Pretrained models: the ids `models.json` lists, and a remote checkpoint resolved to a local file and loaded.

`InstaNovo.from_pretrained` and `InstaNovoPlus.from_pretrained` share these. Each model keeps its own `load`, since
their checkpoint formats differ.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from importlib import resources
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlsplit

from instanovo.__init__ import console
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.file_downloader import download_file, log_model_note, remote_size

logger = ColorLog(console, __name__).logger

T = TypeVar("T")

CACHE_DIR = Path.home() / ".cache" / "instanovo"


def pretrained_models(model_type: str) -> dict[str, dict[str, Any]]:
    """The entries `models.json` lists for one model type (`transformer`, `diffusion`), by model id."""
    with resources.files("instanovo").joinpath("models.json").open("r", encoding="utf-8") as f:
        models_config = json.load(f)
    return dict(models_config.get(model_type, {}))


def get_pretrained(model_type: str) -> list[str]:
    """The pretrained model ids of one model type."""
    return list(pretrained_models(model_type))


def model_entry(model_type: str, model_id: str) -> dict[str, Any]:
    """The `models.json` entry of a model id, after warning about a note it carries.

    Args:
        model_type: `transformer` or `diffusion`.
        model_id: The model id.

    Returns:
        The entry.

    Raises:
        ValueError: If the id isn't listed, naming the ids that are.
    """
    models = pretrained_models(model_type)
    if model_id not in models:
        raise ValueError(f"Model {model_id} not found in models.json, options are [{', '.join(models)}]")
    entry = models[model_id]
    log_model_note(model_id, entry)
    return entry


def load_remote(
    model_id: str,
    model_info: Mapping[str, Any],
    load: Callable[[str], T],
    not_corrupt: tuple[type[BaseException], ...] = (),
    cache_dir: Path | None = None,
) -> T:
    """Load the checkpoint of a `remote` entry from the cache, downloading it first if it isn't there.

    A cached file that fails to load is downloaded again and loaded once more only when its size differs from the
    server's, since only an incomplete download changes with a new one. A complete file that fails to load, or one
    whose size the server doesn't give, is kept and the error raised. So is an error of a type in `not_corrupt`, such
    as a checkpoint whose keys don't match the model.

    Args:
        model_id: The model id, for messages.
        model_info: Its `models.json` entry, with a `remote` URL.
        load: Loads a checkpoint from a local path.
        not_corrupt: Errors from `load` that a new download wouldn't fix.
        cache_dir: Where downloads are kept, `~/.cache/instanovo` by default.

    Returns:
        What `load` returns.
    """
    url = model_info["remote"]
    directory = CACHE_DIR if cache_dir is None else cache_dir
    directory.mkdir(parents=True, exist_ok=True)
    file_name = urlsplit(url).path.split("/")[-1]
    cached_file = directory / file_name

    if cached_file.exists():
        logger.info(f"Model {model_id} already cached at {cached_file}")
    else:
        download_file(url, cached_file, model_id, file_name)

    try:
        logger.info(f"Loading model {model_id} (remote)")
        return load(str(cached_file))
    except not_corrupt:
        raise
    except Exception as e:
        expected, cached = remote_size(url), cached_file.stat().st_size
        if expected is None or expected == cached:
            reason = (
                f"It has the {cached} bytes the server gives, so a new download would fail the same way."
                if expected is not None
                else "The server gives no size to show that it is incomplete."
            )
            logger.error(f"Failed to load cached model {model_id} from {cached_file}. {reason} It is kept, delete it to download it again.")
            raise
        logger.warning(f"Failed to load cached model {model_id}: it has {cached} of the server's {expected} bytes. Downloading it again. Error: {e}")
        cached_file.unlink()
        download_file(url, cached_file, model_id, file_name)
        logger.info(f"Loading newly downloaded model {model_id}")
        return load(str(cached_file))

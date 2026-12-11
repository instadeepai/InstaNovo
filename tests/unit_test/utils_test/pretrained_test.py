"""Pretrained model ids and the remote checkpoint cache, shared by InstaNovo and InstaNovo+."""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus
from instanovo.transformer.model import IncompleteCheckpointError, InstaNovo
from instanovo.utils import pretrained

ENTRY = {"remote": "https://example.org/files/model-v9.ckpt"}


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record every download instead of fetching, and write a file in its place.

    The server gives the size of that file, 10 bytes.
    """
    fetched: list[Path] = []

    def fake_download(url: str, path: Path, model_id: str, file_name: str) -> None:
        fetched.append(path)
        Path(path).write_text("checkpoint")

    monkeypatch.setattr(pretrained, "download_file", fake_download)
    monkeypatch.setattr(pretrained, "remote_size", lambda url: len("checkpoint"))
    return fetched


def unloadable(path: str) -> str:
    """A load that fails as torch's weights-only unpickler does on a type it doesn't allow."""
    raise pickle.UnpicklingError("Weights only load failed.")


def test_a_cached_checkpoint_is_loaded_without_downloading(tmp_path: Path, downloads: list[Path]) -> None:
    """The first load downloads into the cache, the second reads the cached file."""
    assert pretrained.load_remote("model-v9", ENTRY, lambda path: path, cache_dir=tmp_path) == str(tmp_path / "model-v9.ckpt")
    pretrained.load_remote("model-v9", ENTRY, lambda path: path, cache_dir=tmp_path)
    assert downloads == [tmp_path / "model-v9.ckpt"]


def test_an_incomplete_cache_is_downloaded_again(tmp_path: Path, downloads: list[Path]) -> None:
    """A cached file that fails to load and is smaller than the server's is replaced by a new download, then loaded."""
    (tmp_path / "model-v9.ckpt").write_text("truncated")
    attempts: list[str] = []

    def load(path: str) -> str:
        attempts.append(Path(path).read_text())
        if attempts[-1] == "truncated":
            raise RuntimeError("unexpected end of file")
        return path

    pretrained.load_remote("model-v9", ENTRY, load, cache_dir=tmp_path)
    assert attempts == ["truncated", "checkpoint"]
    assert len(downloads) == 1


def test_a_complete_cache_that_fails_to_load_is_kept(tmp_path: Path, downloads: list[Path]) -> None:
    """A cached file with the server's size is a complete download: a new one would fail the same way."""
    cached = tmp_path / "model-v9.ckpt"
    cached.write_text("checkpoint")

    with pytest.raises(pickle.UnpicklingError):
        pretrained.load_remote("model-v9", ENTRY, unloadable, cache_dir=tmp_path)
    assert downloads == []
    assert cached.read_text() == "checkpoint"


def test_a_cache_the_server_gives_no_size_for_is_kept(tmp_path: Path, downloads: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the server's size, offline for instance, a cached file that fails to load can't be shown incomplete."""
    monkeypatch.setattr(pretrained, "remote_size", lambda url: None)
    cached = tmp_path / "model-v9.ckpt"
    cached.write_text("truncated")

    with pytest.raises(pickle.UnpicklingError):
        pretrained.load_remote("model-v9", ENTRY, unloadable, cache_dir=tmp_path)
    assert downloads == []
    assert cached.exists()


def test_a_checkpoint_that_does_not_fit_the_model_is_not_downloaded_again(tmp_path: Path, downloads: list[Path]) -> None:
    """An error a new download wouldn't fix is raised as it is."""

    def load(path: str) -> str:
        raise IncompleteCheckpointError("missing keys")

    with pytest.raises(IncompleteCheckpointError):
        pretrained.load_remote("model-v9", ENTRY, load, not_corrupt=(IncompleteCheckpointError,), cache_dir=tmp_path)
    assert len(downloads) == 1


def test_an_unknown_model_id_names_the_options() -> None:
    """The error lists the ids models.json has for that model type."""
    with pytest.raises(ValueError, match="options are"):
        pretrained.model_entry("transformer", "no-such-model")


def test_both_models_list_their_models_json_ids() -> None:
    """Each model reads its own section of models.json."""
    assert InstaNovo.get_pretrained() == list(pretrained.pretrained_models("transformer"))
    assert InstaNovoPlus.get_pretrained() == list(pretrained.pretrained_models("diffusion"))
    assert "instanovo-v1.2.0" in InstaNovo.get_pretrained()

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import git
import pytest

from instanovo.utils.git_utils import get_current_git_branch, get_dataset_name_from_path, get_user

VCS_VARIABLES = ["VCS_REF_NAME_SLUG", "VCS_AUTHOR_NAME", "VCS_AUTHOR_EMAIL", "USER", "USERNAME"]


@pytest.fixture(autouse=True)
def _clear_vcs_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in VCS_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def _fake_repo(monkeypatch: pytest.MonkeyPatch, repo: Any = None, error: Exception | None = None) -> None:
    def make_repo(*args: Any, **kwargs: Any) -> Any:
        if error is not None:
            raise error
        return repo

    monkeypatch.setattr(git, "Repo", make_repo)


def _repo_on_branch(name: str, detached: bool = False) -> Any:
    return SimpleNamespace(head=SimpleNamespace(is_detached=detached), active_branch=SimpleNamespace(name=name))


def _repo_with_config(name: str, email: str) -> Any:
    reader = MagicMock()
    reader.get_value.side_effect = lambda section, key, default="": {"name": name, "email": email}[key]
    return SimpleNamespace(config_reader=lambda: reader)


class TestGetCurrentGitBranch:
    """The branch name used as the default MLflow experiment name."""

    def test_slashes_become_dashes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Slashes in the branch name become dashes."""
        _fake_repo(monkeypatch, _repo_on_branch("feat/some-thing"))

        assert get_current_git_branch() == "feat-some-thing"

    def test_detached_head_has_no_branch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A detached HEAD has no branch name."""
        _fake_repo(monkeypatch, _repo_on_branch("main", detached=True))

        assert get_current_git_branch() is None

    def test_empty_branch_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An empty branch name counts as none."""
        _fake_repo(monkeypatch, _repo_on_branch(""))

        assert get_current_git_branch() is None

    def test_outside_a_repository(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Outside a Git repository there is no branch name."""
        _fake_repo(monkeypatch, error=git.InvalidGitRepositoryError("no repo"))

        assert get_current_git_branch() is None

    def test_blank_environment_variable_is_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A blank VCS_REF_NAME_SLUG falls back to Git."""
        monkeypatch.setenv("VCS_REF_NAME_SLUG", "  ")
        _fake_repo(monkeypatch, _repo_on_branch("main"))

        assert get_current_git_branch() == "main"


class TestGetUser:
    """The user recorded as starting a run."""

    def test_aichor_author_name_comes_first(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """On AIchor, the commit author's name wins over everything else."""
        monkeypatch.setenv("VCS_AUTHOR_NAME", "Ada")
        monkeypatch.setenv("VCS_AUTHOR_EMAIL", "ada@example.com")

        assert get_user() == "Ada"

    def test_aichor_author_email(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without an author name, AIchor's author email is used."""
        monkeypatch.setenv("VCS_AUTHOR_EMAIL", "ada@example.com")

        assert get_user() == "ada@example.com"

    @pytest.mark.parametrize(
        ("name", "email", "expected"),
        [
            ("Ada", "ada@example.com", "Ada <ada@example.com>"),
            ("Ada", "", "Ada"),
            ("", "ada@example.com", "ada@example.com"),
        ],
    )
    def test_git_config(self, monkeypatch: pytest.MonkeyPatch, name: str, email: str, expected: str) -> None:
        """Locally, the Git user name and email are used, whichever are set."""
        _fake_repo(monkeypatch, _repo_with_config(name, email))

        assert get_user() == expected

    def test_os_user_without_git_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without Git user settings, the OS user is used."""
        _fake_repo(monkeypatch, _repo_with_config("", ""))
        monkeypatch.setenv("USERNAME", "ada")

        assert get_user() == "ada"

    def test_unknown_outside_a_repository(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without any source the user is unknown."""
        _fake_repo(monkeypatch, error=git.InvalidGitRepositoryError("no repo"))

        assert get_user() == "unknown"


@pytest.mark.parametrize(
    ("path", "prefix", "expected"),
    [
        ("data/mouse/dataset-mus-musculus-train-0000-0001.parquet", "train", "train_mus-musculus"),
        ("data/nine-species/train.parquet", "train", "train_nine-species"),
        ("s3://bucket/phospho/data.parquet", "valid", "valid_phospho"),
        ("project/train/part-0001.parquet", "", "project"),
        ("train/valid.parquet", "", "valid"),
        ("data/yeast/test.ipc", "test", "test_yeast"),
        ("data/sample-0001.mgf", "", "sample"),
        ("data/dataset-.parquet", "", "dataset"),
    ],
)
def test_get_dataset_name_from_path(path: Any, prefix: str, expected: str) -> None:
    """Dataset names come from the file name, or from a folder when the file name is generic."""
    assert get_dataset_name_from_path(path, prefix=prefix) == expected

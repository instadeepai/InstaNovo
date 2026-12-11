from __future__ import annotations

import glob
import shutil
import tomllib
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "instanovo"
CONFIGS = PACKAGE / "configs"


def _package_data() -> set[Path]:
    """Files the wheel ships as package data, globbed the way setuptools does."""
    with open(ROOT / "pyproject.toml", "rb") as f:
        patterns = tomllib.load(f)["tool"]["setuptools"]["package-data"]["instanovo"]
    return {Path(match) for pattern in patterns for match in glob.glob(str(PACKAGE / pattern), recursive=True) if Path(match).is_file()}


def _composable(config_dir: Path, config_name: str) -> bool:
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            compose(config_name=config_name)
        return True
    except Exception:  # noqa: BLE001 - any compose failure means "not composable here"
        return False
    finally:
        GlobalHydra.instance().clear()


def test_package_data_ships_every_config_and_data_file() -> None:
    """Every config group, plus models.json and py.typed, is matched by package-data."""
    shipped = _package_data()
    expected = set(CONFIGS.rglob("*.yaml")) | {PACKAGE / "models.json", PACKAGE / "py.typed"}
    missing = sorted(str(path.relative_to(ROOT)) for path in expected - shipped)
    assert not missing, f"not shipped in the wheel: {missing}"


# The directories the CLI composes from: DEFAULT_TRAIN_CONFIG_PATH and DEFAULT_INFERENCE_CONFIG_PATH.
_ENTRY_CONFIGS = [("", path.stem) for path in sorted(CONFIGS.glob("*.yaml"))] + [
    ("inference", path.stem) for path in sorted((CONFIGS / "inference").glob("*.yaml"))
]


@pytest.mark.parametrize(("subdir", "config_name"), _ENTRY_CONFIGS, ids=[f"{d or '.'}/{n}" for d, n in _ENTRY_CONFIGS])
def test_entry_configs_compose(subdir: str, config_name: str) -> None:
    """Every config the CLI can be pointed at composes from the source tree."""
    assert _composable(CONFIGS / subdir, config_name)


# Config groups a training config selects one option of, e.g. `dataset=acpt`.
_GROUP_OPTIONS = [(group, path.stem) for group in ("dataset", "model", "residues") for path in sorted((CONFIGS / group).glob("*.yaml"))]


@pytest.mark.parametrize(("group", "option"), _GROUP_OPTIONS, ids=[f"{g}/{o}" for g, o in _GROUP_OPTIONS])
def test_every_group_option_composes(group: str, option: str) -> None:
    """Every dataset, model and residues config composes when a training config selects it."""
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
            compose(config_name="instanovo", overrides=[f"{group}={option}"])
    finally:
        GlobalHydra.instance().clear()


@pytest.mark.parametrize(("subdir", "config_name"), _ENTRY_CONFIGS, ids=[f"{d or '.'}/{n}" for d, n in _ENTRY_CONFIGS])
def test_shipped_configs_compose(tmp_path: Path, subdir: str, config_name: str) -> None:
    """A config that composes from the source tree also composes from the files a wheel ships."""
    if not _composable(CONFIGS / subdir, config_name):
        pytest.skip("does not compose from the source tree either")
    for path in _package_data():
        destination = tmp_path / path.relative_to(PACKAGE)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    assert _composable(tmp_path / "configs" / subdir, config_name)

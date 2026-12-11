"""No config restates a value it already inherits from its defaults list.

A restated value hides what a config changes, and keeps the old value when the config it inherits
from changes. Each config whose defaults list names another config is composed as written and with
only its defaults list, a key with the same value, of the same type, both ways restates its inherited
value.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[3] / "instanovo" / "configs"


def _inheriting(config_dir: Path) -> list[str]:
    """Configs, relative to `config_dir`, whose defaults list names another config."""
    names = []
    for path in sorted(config_dir.rglob("*.yaml")):
        defaults = (yaml.safe_load(path.read_text()) or {}).get("defaults", [])
        if any(entry != "_self_" for entry in defaults):
            names.append(str(path.relative_to(config_dir)))
    return names


def _compose(config_dir: Path, relative: str) -> Any:
    """The config at `relative`, composed from the root it belongs to, unresolved."""
    parts = Path(relative).with_suffix("").parts
    root = "inference" if parts[0] == "inference" else ""
    name = "/".join(parts[1:] if root else parts)
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(config_dir / root), version_base=None):
            return OmegaConf.to_container(compose(config_name=name), resolve=False)
    finally:
        GlobalHydra.instance().clear()


def _package(relative: str, text: str) -> tuple[str, ...]:
    """The keys a config's body is placed under once composed."""
    parts = Path(relative).parts
    group = parts[1:-1] if parts[0] == "inference" else parts[:-1]
    return () if text.lstrip().startswith("# @package _global_") else tuple(group)


def _leaves(node: Any, prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    if isinstance(node, dict) and node:
        return [leaf for key, value in node.items() if prefix or key != "defaults" for leaf in _leaves(value, (*prefix, str(key)))]
    return [prefix]


def _get(node: Any, keys: tuple[str, ...]) -> tuple[bool, Any]:
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return False, None
        node = node[key]
    return True, node


def _same(a: Any, b: Any) -> bool:
    """Equal and of the same types, so 1 and 1.0 or 0 and False differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and a == b


def restated(config_dir: Path, relative: str, scratch: Path) -> list[str]:
    """The keys of the config at `relative` that restate the value its defaults list gives them."""
    copy = scratch / "configs"
    if not copy.exists():
        shutil.copytree(config_dir, copy)
    path = copy / relative
    text = path.read_text()
    raw = yaml.safe_load(text)
    try:
        full = _compose(copy, relative)
    except Exception as error:  # noqa: BLE001 - only configs that compose can be checked
        pytest.skip(f"{relative} does not compose: {type(error).__name__}")
    header = "# @package _global_\n" if text.lstrip().startswith("# @package _global_") else ""
    path.write_text(header + yaml.safe_dump({"defaults": raw["defaults"]}, sort_keys=False))
    try:
        inherited = _compose(copy, relative)
    finally:
        path.write_text(text)

    package = _package(relative, text)
    found = []
    for keys in _leaves(raw):
        has, value = _get(inherited, (*package, *keys))
        if has and _same(value, _get(full, (*package, *keys))[1]):
            found.append(f"{'.'.join(keys)}: {value!r}")
    return found


@pytest.mark.parametrize("relative", _inheriting(CONFIG_DIR))
def test_no_config_restates_an_inherited_value(relative: str, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Delete these keys: the config already inherits these values."""
    found = restated(CONFIG_DIR, relative, tmp_path_factory.getbasetemp() / "inherited_values")
    assert not found, f"{relative} restates inherited values:\n  " + "\n  ".join(found)


def test_the_check_finds_a_restated_value(tmp_path: Path) -> None:
    """Guard against the check passing vacuously: a restated value in a copy of the configs is found."""
    copy = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, copy)
    path = copy / "instanovo_unit_test.yaml"
    seed = OmegaConf.load(copy / "train_base.yaml").seed
    path.write_text(path.read_text() + f"seed: {seed}\n")
    assert restated(copy, "instanovo_unit_test.yaml", tmp_path / "scratch") == [f"seed: {seed}"]

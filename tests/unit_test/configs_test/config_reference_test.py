"""Every config setting is described in the configuration reference.

The reference page is generated from the configs by `docs/gen_config_ref.py`, each key described by the
comment on it in the config that declares it first. These tests fail on a setting with no comment there,
and on a setting declared in a config the reference doesn't read.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "instanovo" / "configs"

# Config groups that are read by another library, not by InstaNovo.
UNDOCUMENTED_GROUPS = {"accelerate"}

# Keys declared outside the configs the reference reads, with the reason they are not documented.
UNDOCUMENTED_KEYS = {
    "temperature": "contrastive training, which is not released",
    "contrastive_weight": "contrastive training, which is not released",
}


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_config_ref", ROOT / "docs" / "gen_config_ref.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GENERATOR = _generator()


def _documented() -> dict[str, list[Any]]:
    return {section.title: GENERATOR.section_keys(section) for section in GENERATOR.SECTIONS}


@pytest.mark.parametrize("section", GENERATOR.SECTIONS, ids=lambda section: section.title)
def test_every_setting_has_a_description(section: Any) -> None:
    """A key with no comment in the config that declares it has an empty row in the reference."""
    keys = GENERATOR.section_keys(section)
    assert keys, f"{section.title}: found no keys; are its files still there?"
    missing = sorted(f"{key.path} ({key.file})" for key in keys if not key.description)
    assert not missing, "Settings with no comment, describe each in the config that declares it:\n  " + "\n  ".join(missing)


@pytest.mark.parametrize("section", GENERATOR.SECTIONS, ids=lambda section: section.title)
def test_every_key_a_command_reads_is_documented(section: Any) -> None:
    """A key in a composed config comes from a file the reference reads, so it has a row."""
    documented = {key.path for key in GENERATOR.section_keys(section)}
    undocumented: set[str] = set()
    for entry in section.entries:
        config = GENERATOR.compose(entry)
        node = GENERATOR._lookup(config, section.prefix.split("."))[1] if section.prefix else config
        prefix = f"{section.prefix}." if section.prefix else ""
        # Without a prefix, the config groups composed into the config have sections of their own.
        groups = set() if section.prefix else set(GENERATOR.GROUPS)
        for path in _settings(node, skip=groups):
            if prefix + path not in documented:
                undocumented.add(f"{prefix}{path} ({entry.label})")
    assert not undocumented, (
        f"{section.title}: keys with no row in the reference. Declare and describe each in one of {section.files}:\n  "
        + "\n  ".join(sorted(undocumented))
    )


def _settings(node: object, prefix: str = "", skip: set[str] | frozenset[str] = frozenset()) -> list[str]:
    """The settings in a composed config: its keys, without the children of mappings of data.

    Mappings under a key in `skip` are left out.
    """
    paths = []
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}{key}"
            if isinstance(value, dict) and key in skip:
                continue
            if isinstance(value, dict) and key not in GENERATOR.DATA_KEYS:
                paths += _settings(value, f"{path}.")
            else:
                paths.append(path)
    return paths


def test_every_declared_key_is_documented() -> None:
    """A key declared in any config, such as a new model config, is described somewhere in the reference."""
    documented = {key.path.rsplit(".", 1)[-1] for keys in _documented().values() for key in keys}
    undocumented: dict[str, set[str]] = {}
    for path in sorted(CONFIG_DIR.rglob("*.yaml")):
        relative = path.relative_to(CONFIG_DIR)
        if relative.parts[0] in UNDOCUMENTED_GROUPS or "unit_test" in relative.stem:
            continue
        for key in GENERATOR.comments(str(relative)):
            name = key.path.rsplit(".", 1)[-1]
            if name not in documented and name not in UNDOCUMENTED_KEYS:
                undocumented.setdefault(name, set()).add(str(relative))
    assert not undocumented, (
        "Keys the configuration reference doesn't describe, add the config to a section of docs/gen_config_ref.py:\n"
        + "\n".join(f"  {key}: {', '.join(sorted(files))}" for key, files in sorted(undocumented.items()))
    )


def test_a_comment_describes_the_key_below_it() -> None:
    """The comment block directly above a key and the comment on its line describe it, a blank line ends a block."""
    keys = {key.path: key.description for key in GENERATOR.comments("train_base.yaml")}
    assert keys["seed"].startswith("Seeds Python"), "a section heading followed by a blank line is not a description"
    assert keys["validation_interval"] == (
        "Model updates between validations, a float is a fraction of an epoch. Training also validates at its last step."
    )


def test_the_page_lists_every_documented_key() -> None:
    """Each section of the page has a row for each of its keys."""
    page = GENERATOR.render()
    for title, keys in _documented().items():
        assert f"## {title}" in page
        for key in keys:
            assert f"| `{key.path}` |" in page, key.path


def test_a_unit_in_brackets_goes_in_its_own_column() -> None:
    """A trailing `[unit]`, or a unit the key is named after, fills the unit column, a bracketed range does not."""
    key = GENERATOR.Key("model.min_mz", "", "Peaks below this m/z are removed. [m/z]")
    assert GENERATOR._split_unit(key) == ("Peaks below this m/z are removed.", "m/z")
    tolerance = GENERATOR.Key("precursor_tolerance_ppm", "", "Tolerance of the precursor match.")
    assert GENERATOR._split_unit(tolerance) == ("Tolerance of the precursor match.", "ppm")
    bounds = GENERATOR.Key("isotope_error_range", "", "A single integer n means [0, n].")
    assert GENERATOR._split_unit(bounds)[1] == ""

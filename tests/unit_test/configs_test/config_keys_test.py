"""Every config key is read by the code, and every key the code reads from a config is declared in one.

Both checks match on key names. A key counts as read where the package sources, or those of `transfusion`,
which reads the InstaNovo+ model config, look it up by name: ``x.get("key")``, ``x["key"]``,
``x.pop("key")``, ``getattr(x, "key")`` or ``config.key``, or where a config interpolates it as ``${key}``.
The name merely appearing is not enough: ``mixed_precision="fp16"`` is not a read of ``fp16``.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parents[3] / "instanovo"
CONFIG_DIR = PACKAGE_DIR / "configs"

# Config groups whose files are data or are read by another library, not by InstaNovo.
DATA_GROUPS = {"residues", "residue_remapping", "accelerate"}

# Keys whose children are names chosen by the user rather than settings.
DATA_KEYS = {"valid_path", "tags", "residue_remapping", "column_map", "column_remapping", "index_columns"}

# Modules whose config is built by their callers rather than composed from `instanovo/configs`.
UNCONFIGURED_MODULES = {"search"}

# Keys the code reads that no config declares, with the reason.
UNDECLARED_READS = {
    "n_layers": "fallback for `encoder_layers`/`decoder_layers` in the configs of older checkpoints",
    "fp16": "read only to reject configs that still set the flag `precision` replaced",
    "conv_peak_encoder": "read only to reject checkpoint configs that enable the removed convolutional peak encoder",
    "vocab_size": "InstaNovo+ computes it from the residue set, read only to reject a config that sets a different one",
}

CONFIG_READ = re.compile(r"""\b\w*(?:config|cfg)\w*(?:\.\w+)*\s*(?:\.get\(\s*|\[\s*)["']([A-Za-z_]\w*)["']""", re.IGNORECASE)
INTERPOLATION = re.compile(r"\$\{([A-Za-z_][\w.]*)\}")


def _sources() -> dict[Path, str]:
    return {path: path.read_text(encoding="utf-8") for path in PACKAGE_DIR.rglob("*.py")}


def _sources_reading_configs() -> str:
    """The package sources, and those of the libraries that read InstaNovo's configs."""
    spec = importlib.util.find_spec("transfusion")
    assert spec is not None and spec.submodule_search_locations, "transfusion is a dependency of InstaNovo+"
    library = [path.read_text(encoding="utf-8") for location in spec.submodule_search_locations for path in Path(location).rglob("*.py")]
    return "\n".join([*_sources().values(), *library])


def _config_files() -> list[Path]:
    return [path for path in CONFIG_DIR.rglob("*.yaml") if not set(path.relative_to(CONFIG_DIR).parts[:-1]) & DATA_GROUPS]


def _keys(node: Any, depth: int = 0) -> set[str]:
    keys: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if not isinstance(key, str) or (depth == 0 and key == "defaults"):
                continue
            keys.add(key)
            if key not in DATA_KEYS:
                keys |= _keys(value, depth + 1)
    elif isinstance(node, list):
        for item in node:
            keys |= _keys(item, depth + 1)
    return keys


def _declared_keys() -> dict[str, set[str]]:
    """Map each config key to the config files that declare it."""
    declared: dict[str, set[str]] = {}
    for path in _config_files():
        for key in _keys(yaml.safe_load(path.read_text(encoding="utf-8")) or {}):
            declared.setdefault(key, set()).add(str(path.relative_to(CONFIG_DIR)))
    return declared


def _read_by_name(key: str) -> re.Pattern[str]:
    """Code that looks ``key`` up by name, as opposed to merely spelling it."""
    name = re.escape(key)
    return re.compile(
        rf"""(?:\.(?:get|pop|setdefault)\(\s*|(?<=[\w\])])\[\s*|getattr\(\s*[\w.]+\s*,\s*)["']{name}["']"""
        rf"""|\b\w*(?:config|cfg)\w*(?:\.\w+)*\.{name}\b""",
        re.IGNORECASE,
    )


def _unread_keys() -> dict[str, set[str]]:
    source = _sources_reading_configs()
    interpolated = {match.split(".")[0] for path in _config_files() for match in INTERPOLATION.findall(path.read_text(encoding="utf-8"))}
    return {key: files for key, files in _declared_keys().items() if key not in interpolated and not _read_by_name(key).search(source)}


def test_every_config_key_is_read() -> None:
    """A key nothing reads does nothing, however it is set."""
    unread = _unread_keys()

    assert not unread, "Config keys that nothing reads, delete them or read them:\n" + "\n".join(
        f"  {key}: {', '.join(sorted(files))}" for key, files in sorted(unread.items())
    )


def test_a_key_spelt_as_a_value_is_not_a_read() -> None:
    """The rule tells a lookup of a key from the same word used as a value or an attribute of something else."""
    assert _read_by_name("fp16").search('config.get("fp16", True)')
    assert _read_by_name("fp16").search('self.config["fp16"]')
    assert _read_by_name("fp16").search("self.config.fp16")
    assert not _read_by_name("fp16").search('Accelerator(mixed_precision="fp16")')
    assert not _read_by_name("device").search("x.to(tensor.device)")
    assert not _read_by_name("seed").search("np.random.seed(seed)")
    assert not _read_by_name("fp16").search("parser.add_argument('--dtype', choices=['fp16', 'fp32'])")


def test_every_key_read_is_declared() -> None:
    """A key the code reads belongs in a config, so it can be found and overridden without `+`."""
    declared = set(_declared_keys())
    groups = {path.name for path in CONFIG_DIR.rglob("*") if path.is_dir()}

    undeclared: dict[str, set[str]] = {}
    for path, text in _sources().items():
        relative = path.relative_to(PACKAGE_DIR)
        if relative.parts[0] in UNCONFIGURED_MODULES:
            continue
        for key in CONFIG_READ.findall(text):
            if key not in declared and key not in groups and key not in UNDECLARED_READS:
                undeclared.setdefault(key, set()).add(str(relative))

    assert not undeclared, "Keys the code reads that no config declares, add them to the config with their default:\n" + "\n".join(
        f"  {key}: {', '.join(sorted(files))}" for key, files in sorted(undeclared.items())
    )


def test_undeclared_reads_are_still_read() -> None:
    """Drop entries from `UNDECLARED_READS` once the code no longer reads them."""
    source = "\n".join(_sources().values())
    stale = sorted(key for key in UNDECLARED_READS if not re.search(rf"""["']{re.escape(key)}["']""", source))
    assert not stale, f"No longer read: {stale}"

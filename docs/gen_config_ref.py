"""Generate the configuration reference page from the comments in the base configs.

The mkdocs-gen-files plugin runs this script while the site builds, so the page is written from the
configs being built and cannot fall behind them. Each key's description is the comment on its line in
the config that declares it first, together with the comment block directly above it. A description
may end in a unit in square brackets, such as ``[ppm]``, which goes in the page's unit column.
Defaults come from composing the configs the commands run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "instanovo" / "configs"
PAGE = "reference/configuration.md"

# Keys whose children are names chosen by the user rather than settings: the key is documented, its
# children are not.
DATA_KEYS = {"valid_path", "tags", "residue_remapping", "column_map", "column_remapping", "index_columns", "residues", "unfreeze_schedule"}

# Config groups composed into the training configs, each documented in its own section.
GROUPS = ("model", "dataset", "residues", "finetune")

# Lists and mappings longer than this are shown by their length.
MAX_INLINE_ITEMS = 6
MAX_INLINE_WIDTH = 60

# A unit at the end of a description, such as "[ppm]".
UNIT = re.compile(r"\s*\[([A-Za-z/%]+)\]\.?$")

# Units implied by a key's name.
UNIT_SUFFIXES = {"_ppm": "ppm", "_da": "Da"}

KEY_LINE = re.compile(r"^(?P<indent>\s*)(?P<key>[A-Za-z_][\w.-]*)\s*:(?:\s|$)(?P<rest>.*)$")


@dataclass
class Entry:
    """A config a command runs, and the label its defaults are shown under."""

    label: str
    config: str
    overrides: list[str] = field(default_factory=list)


@dataclass
class Section:
    """One table of the reference: the keys under `prefix` declared in `files`."""

    title: str
    intro: str
    prefix: str
    files: list[str]
    entries: list[Entry]


INFERENCE = "inference/"

SECTIONS = [
    Section(
        title="Inference",
        intro=(
            "`instanovo predict`, `instanovo transformer predict` and `instanovo diffusion predict` read "
            "`inference/v1.3.0.yaml` unless `--config-name` names another inference config. `inference/v1.3.0.yaml` "
            "predicts with the v1.3.0 checkpoints and takes everything else from `inference/v1.2.0.yaml`. The other "
            "inference configs share the settings in `inference/base.yaml` with them."
        ),
        prefix="",
        files=[
            "inference/base.yaml",
            "inference/suppression/low_recall.yaml",
            "inference/v1.2.0.yaml",
            "inference/v1.3.0.yaml",
            "inference/instanovoplus.yaml",
            "inference/instanovo_with_refinement.yaml",
            "inference/pipeline.yaml",
            "inference/instanovoplus_pipeline.yaml",
        ],
        entries=[
            Entry("v1.2.0", "inference/v1.2.0"),
            Entry("v1.3.0", "inference/v1.3.0"),
            Entry("instanovoplus", "inference/instanovoplus"),
            Entry("instanovo_with_refinement", "inference/instanovo_with_refinement"),
            Entry("instanovo-p", "inference/instanovo-p"),
            Entry("pipeline", "inference/pipeline"),
            Entry("instanovoplus_pipeline", "inference/instanovoplus_pipeline"),
        ],
    ),
    Section(
        title="Training",
        intro=(
            "`instanovo transformer train` reads `instanovo.yaml` and `instanovo diffusion train` reads "
            "`instanovoplus.yaml`, `instanovoplus_distill.yaml` is the second InstaNovo+ training stage. "
            "All three take their shared settings from `train_base.yaml`. The model, dataset, residues and "
            "fine-tuning settings are in the sections below."
        ),
        prefix="",
        files=["train_base.yaml", "instanovo.yaml", "instanovoplus.yaml", "instanovoplus_distill.yaml"],
        entries=[
            Entry("instanovo", "instanovo"),
            Entry("instanovoplus", "instanovoplus"),
            Entry("instanovoplus_distill", "instanovoplus_distill"),
        ],
    ),
    Section(
        title="Transformer model",
        intro=(
            "The InstaNovo transformer, selected with `model=`. `model/instanovo_base.yaml` holds what every "
            "release shares, each release's `model/instanovo_base_v<version>.yaml` inherits it and sets "
            "`min_intensity`. `v1.3.0` is the default. The data parameters come from `model/data_parameters.yaml`, "
            "which InstaNovo+ shares."
        ),
        prefix="model",
        files=[
            "model/instanovo_base.yaml",
            "model/data_parameters.yaml",
            "model/instanovo_base_v1.2.0.yaml",
            "model/instanovo_base_v1.3.0.yaml",
        ],
        entries=[
            Entry("instanovo_base_v1.3.0", "instanovo"),
            Entry("instanovo_base_v1.2.0", "instanovo_v1.2.0"),
        ],
    ),
    Section(
        title="InstaNovo+ model",
        intro=(
            "The InstaNovo+ diffusion model, selected with `model=`. `model/instanovoplus_base.yaml` holds what "
            "every release shares, each release's `model/instanovoplus_base_v<version>.yaml` inherits it and "
            "sets `min_intensity`. `v1.3.0` is the default, `instanovoplus_distill.yaml` sets `model.time_steps`. "
            "The data parameters come from `model/data_parameters.yaml`, which the transformer shares."
        ),
        prefix="model",
        files=[
            "model/instanovoplus_base.yaml",
            "model/data_parameters.yaml",
            "model/instanovoplus_base_v1.2.0.yaml",
            "model/instanovoplus_base_v1.3.0.yaml",
        ],
        entries=[
            Entry("instanovoplus_base_v1.3.0", "instanovoplus"),
            Entry("instanovoplus_distill", "instanovoplus_distill"),
            Entry("instanovoplus_base_v1.2.0", "instanovoplus_v1.2.0"),
        ],
    ),
    Section(
        title="Dataset",
        intro=(
            "The training and validation data, selected with `dataset=`. `dataset/v1.3.0.yaml` is the default. "
            "Both versions take their shared settings from `dataset/base.yaml`."
        ),
        prefix="dataset",
        files=["dataset/v1.3.0.yaml", "dataset/base.yaml", "dataset/v1.2.0.yaml"],
        entries=[
            Entry("v1.3.0", "instanovo"),
            Entry("v1.2.0", "instanovo_v1.2.0"),
        ],
    ),
    Section(
        title="Residues",
        intro=(
            "The residue vocabulary, selected with `residues=`. `residues/v1.3.0.yaml` is the default. "
            "[Supported Modifications](modifications.md) lists the residues of each version."
        ),
        prefix="residues",
        files=["residues/v1.3.0.yaml", "residues/v1.2.0.yaml"],
        entries=[
            Entry("v1.3.0", "instanovo"),
            Entry("v1.2.0", "instanovo_v1.2.0"),
        ],
    ),
    Section(
        title="Fine-tuning schedule",
        intro=(
            "Freezes parameters and unfreezes them in phases, selected with `+finetune=default`. "
            "Without it, every parameter trains from the first step. See [Fine-tuning](../how-to/fine_tuning.md)."
        ),
        prefix="finetune",
        files=["finetune/default.yaml"],
        entries=[Entry("default", "instanovo", ["+finetune=default"])],
    ),
]

ALIASES = """\
## Settings in a model config and in the inference configs

`model.max_length`, `model.max_charge` and `model.isotope_error_range` are the values a model is trained
with, and are stored in its checkpoint. At prediction time the inference `isotope_error_range` applies,
the transformer decodes up to the inference `max_length`, and spectra above the inference `max_charge`
are skipped, capped at the model's. InstaNovo+ predicts peptides of its model's `max_length`.
"""

HEADER = """\
# Reference: Configuration

InstaNovo is configured with [Hydra](https://hydra.cc/) YAML files in `instanovo/configs/`. Set any key
below on the command line without a `--` prefix, for example `num_beams=1` or `model.dropout=0.2`, or
write your own config that lists one of these in its `defaults`.

This page is generated from the comments in the configs. A **Default** that differs between configs
is listed per config, a key that some configs lack is listed only for those that have it.

N-terminal modifications such as `[UNIMOD:1]` are predicted only as the first token of a peptide. This
is fixed behaviour rather than a setting, see [Supported Modifications](modifications.md).
"""


@dataclass
class Key:
    """A documented key: its path relative to its section, where it is declared and what it does."""

    path: str
    file: str
    description: str


def _strip_inline_comment(text: str) -> tuple[str, str]:
    """Split the rest of a YAML line into its value and its comment, ignoring `#` inside quotes."""
    quote = ""
    for index, char in enumerate(text):
        if quote:
            if char == quote:
                quote = ""
        elif char in "\"'":
            quote = char
        elif char == "#" and (index == 0 or text[index - 1].isspace()):
            return text[:index].strip(), text[index + 1 :].strip()
    return text.strip(), ""


def _lookup(config: Any, keys: list[str]) -> tuple[bool, Any]:
    """Whether `keys` is a path of nested mappings in `config`, and the value there."""
    node = config
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return False, None
        node = node[key]
    return True, node


def comments(relative: str) -> list[Key]:
    """Every settings key declared in a config file, in file order, with its comment.

    A key's comment is the block of comment lines directly above it plus the comment on its own line.
    Keys under one of `DATA_KEYS`, keys inside lists and the `defaults` list are not settings, and a key
    holding a mapping of settings is documented by its children.
    """
    text = (CONFIG_DIR / relative).read_text()
    data = yaml.safe_load(text) or {}
    keys: list[Key] = []
    stack: list[tuple[int, str]] = []
    block: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            block = []
            continue
        if stripped.startswith("#"):
            block.append(stripped.lstrip("#").strip())
            continue
        match = KEY_LINE.match(line)
        if not match:
            block = []
            continue
        indent = len(match["indent"].expandtabs())
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = [key for _, key in stack] + [match["key"]]
        stack.append((indent, match["key"]))
        above, block = block, []
        found, value = _lookup(data, path)
        if not found or path[0] == "defaults" or any(key in DATA_KEYS for key in path[:-1]):
            continue
        if isinstance(value, dict) and path[-1] not in DATA_KEYS:
            continue
        _, inline = _strip_inline_comment(match["rest"])
        description = " ".join(part for part in [*above, inline] if part)
        keys.append(Key(".".join(path), relative, description))
    return keys


def section_keys(section: Section) -> list[Key]:
    """The keys a section documents: each declared in the first of its files that has it."""
    seen: dict[str, Key] = {}
    for relative in section.files:
        if not (CONFIG_DIR / relative).is_file():
            continue
        group_prefix = _file_package(relative)
        for key in comments(relative):
            path = ".".join([*group_prefix, key.path]) if group_prefix else key.path
            if section.prefix and not path.startswith(f"{section.prefix}."):
                continue
            if not section.prefix and "." in path and path.split(".")[0] in GROUPS:
                continue
            key.path = path
            seen.setdefault(path, key)
    return list(seen.values())


def _file_package(relative: str) -> list[str]:
    """The keys a config file's body sits under once composed."""
    parts = Path(relative).parts
    if (CONFIG_DIR / relative).read_text().lstrip().startswith("# @package _global_"):
        return []
    group = list(parts[1:-1]) if parts[0] == "inference" else list(parts[:-1])
    return group


def compose(entry: Entry) -> dict[str, Any]:
    """An entry config composed as its command composes it, unresolved."""
    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    root, _, name = entry.config.rpartition("/")
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(CONFIG_DIR / root), version_base=None):
            config = hydra_compose(config_name=name, overrides=entry.overrides)
            container = OmegaConf.to_container(config, resolve=False, throw_on_missing=False)
    finally:
        GlobalHydra.instance().clear()
    assert isinstance(container, dict)
    return cast(dict[str, Any], container)


def _scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value if value else '""'
    return repr(value)


def format_value(value: Any) -> str:
    """A default as it would be written in YAML, or its size when it is long or nested."""
    if isinstance(value, str) and value.startswith("???"):
        return "required"
    if isinstance(value, (dict, list)):
        items = list(value.values()) if isinstance(value, dict) else value
        if not items:
            return "`{}`" if isinstance(value, dict) else "`[]`"
        if all(not isinstance(item, (dict, list)) for item in items):
            if isinstance(value, dict):
                shown = "{" + ", ".join(f"{key}: {_scalar(item)}" for key, item in value.items()) + "}"
            else:
                shown = "[" + ", ".join(_scalar(item) for item in value) + "]"
            if len(items) <= MAX_INLINE_ITEMS and len(shown) <= MAX_INLINE_WIDTH:
                return f"`{shown}`"
        return f"{len(items)} {'entry' if len(items) == 1 else 'entries'}"
    return f"`{_scalar(value)}`"


def _defaults_cell(path: str, entries: list[Entry], configs: list[dict[str, Any]]) -> str:
    """The default of `path` in each entry config, listed per config when they differ."""
    values: list[tuple[Any, list[str]]] = []
    present = 0
    for entry, config in zip(entries, configs, strict=True):
        found, value = _lookup(config, path.split("."))
        if not found:
            continue
        present += 1
        for existing, labels in values:
            # 0 and 0.0 are the same default, True and 1 are not. Long lists of the same length read the same.
            same = existing == value and isinstance(existing, bool) == isinstance(value, bool)
            if same or (isinstance(value, (dict, list)) and format_value(existing) == format_value(value)):
                labels.append(entry.label)
                break
        else:
            values.append((value, [entry.label]))
    if len(values) == 1 and present == len(entries):
        return format_value(values[0][0])
    return "<br>".join(f"{format_value(value)} ({', '.join(f'`{label}`' for label in labels)})" for value, labels in values)


def _split_unit(key: Key) -> tuple[str, str]:
    match = UNIT.search(key.description)
    if match:
        return key.description[: match.start()].rstrip(), match[1]
    leaf = key.path.rsplit(".", 1)[-1]
    unit = next((unit for suffix, unit in UNIT_SUFFIXES.items() if leaf.endswith(suffix)), "")
    return key.description, unit


def _escape(text: str) -> str:
    return text.replace("|", "\\|")


def render_section(section: Section) -> str:
    """A section of the page: its introduction and a table of its keys."""
    configs = [compose(entry) for entry in section.entries]
    rows = [f"## {section.title}", "", section.intro, "", "| Key | Default | Unit | Description |", "|---|---|---|---|"]
    for key in section_keys(section):
        description, unit = _split_unit(key)
        default = _defaults_cell(key.path, section.entries, configs)
        rows.append(f"| `{key.path}` | {default} | {_escape(unit)} | {_escape(description)} |")
    return "\n".join(rows) + "\n"


def render() -> str:
    """The configuration reference page."""
    return "\n".join([HEADER, *(render_section(section) for section in SECTIONS), ALIASES])


def main() -> None:
    """Write the page into the site being built."""
    import mkdocs_gen_files

    with mkdocs_gen_files.open(PAGE, "w") as page:
        page.write(render())
    mkdocs_gen_files.set_edit_path(PAGE, "gen_config_ref.py")


if __name__ in {"__main__", "<run_path>"}:
    main()

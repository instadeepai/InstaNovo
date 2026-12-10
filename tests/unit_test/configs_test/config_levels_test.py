"""The code reads every config key at the level where the configs declare it, without a fallback.

A key read from the wrong level silently falls back to the code's default: reading
``self.config.get("perform_data_checks")`` when the key lives in the dataset config means
``dataset.perform_data_checks=False`` has no effect. A fallback on a declared key hides a config that
lacks it, and is a second default that can disagree with the config's.

The trainers', predictors' and fine-tuning scheduler's sources are parsed, and every key read from
``self.config``, from a ``config`` argument, from the ``model``, ``dataset`` and ``residues``
sub-configs, or from a local variable bound to one of them, is checked against the keys the configs
declare at that level. Keys no config declares at any level are `config_keys_test.py`'s concern.
"""

from __future__ import annotations

import ast
from pathlib import Path

import yaml

PACKAGE_DIR = Path(__file__).resolve().parents[3] / "instanovo"
CONFIG_DIR = PACKAGE_DIR / "configs"

# Config groups a training config selects, their keys sit under a key of the same name.
GROUPS = ("model", "dataset", "residues")
TRAINING_MODULES = ["common/trainer.py", *(str(path.relative_to(PACKAGE_DIR)) for path in sorted(PACKAGE_DIR.glob("*/train.py")))]
INFERENCE_MODULES = ["common/predictor.py", *(str(path.relative_to(PACKAGE_DIR)) for path in sorted(PACKAGE_DIR.glob("*/predict.py")))]
# The fine-tuning scheduler's config is the `finetune` node of a training config.
FINETUNE_MODULES = ["common/scheduler.py"]
MODULES = [
    *((module, "train") for module in TRAINING_MODULES),
    *((module, "inference") for module in INFERENCE_MODULES),
    *((module, "finetune") for module in FINETUNE_MODULES),
]
# Attribute names on a config object that are methods, not keys.
CONFIG_METHODS = {"get", "items", "keys", "values", "pop", "copy", "setdefault"}

_DATASET_OPTIONAL = "dataset configs describe one corpus each, set only what it needs, and have no base config"
# Declared keys the code reads with `.get` and a fallback, with the reason the key is optional.
FALLBACK_READS: dict[tuple[str, str], str] = {
    ("inference", "run_name"): "only the pipeline configs name a run, to build their output paths",
    **{
        ("dataset", key): _DATASET_OPTIONAL
        for key in (
            "column_remapping",
            "exclude_rows_allow_other_files",
            "exclude_rows_path",
            "lazy_loading",
            "max_shard_size",
            "misplaced_n_terminal_modifications",
            "peptide_registry",
            "peptide_registry_unregistered",
            "perform_data_checks",
            "preshuffle_shards",
            "source_type",
            "train_partition",
            "valid_partition",
            "validate_precursor_mass",
            "verbose_loading",
        )
    },
}


def _is_global(path: Path) -> bool:
    return path.read_text().lstrip().startswith("# @package _global_")


def _add(levels: dict[str, set[str]], level: str, node: object, root_groups: bool) -> None:
    if not isinstance(node, dict):
        return
    for key, value in node.items():
        if key == "defaults":
            continue
        if root_groups and key in GROUPS:
            _add(levels, key, value, root_groups=False)
        levels[level].add(key)


def _declared() -> dict[str, set[str]]:
    """The keys each level declares: `train` and `inference` are the top levels of those configs."""
    levels: dict[str, set[str]] = {level: set() for level in ("train", "inference", "finetune", *GROUPS)}
    for path in CONFIG_DIR.glob("*.yaml"):
        _add(levels, "train", yaml.safe_load(path.read_text()), root_groups=True)
    for path in (CONFIG_DIR / "inference").rglob("*.yaml"):
        if path.parent == CONFIG_DIR / "inference" or _is_global(path):
            _add(levels, "inference", yaml.safe_load(path.read_text()), root_groups=False)
    for group in (*GROUPS, "finetune"):
        for path in (CONFIG_DIR / group).glob("*.yaml"):
            _add(levels, group, yaml.safe_load(path.read_text()), root_groups=False)
    return levels


def _key_and_base(node: ast.AST) -> tuple[str, ast.AST] | None:
    """The key a `.get("k")`, `["k"]` or `.k` reads, and the expression it reads it from."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
        if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            return node.args[0].value, node.func.value
    elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
        return node.slice.value, node.value
    elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and node.attr not in CONFIG_METHODS:
        return node.attr, node.value
    return None


def _level(node: ast.AST, aliases: dict[str, str], top: str) -> str | None:
    """The config level an expression evaluates to, or None if it isn't a config."""
    if isinstance(node, ast.Attribute) and node.attr == "config" and isinstance(node.value, ast.Name) and node.value.id == "self":
        return top
    if isinstance(node, ast.Name):
        return aliases.get(node.id)
    read = _key_and_base(node)
    if read is not None and read[0] in GROUPS and _level(read[1], aliases, top) == top:
        return read[0]
    return None


def _reads(path: Path, top: str) -> list[tuple[str, str, int, bool]]:
    """(level, key, line, whether it has a fallback) for every config key the module reads.

    A read has a fallback when it is a `.get`, which returns a default for a missing key.
    """
    reads = []
    tree = ast.parse(path.read_text())
    for function in (node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
        # A `config` argument is the config the class is built from.
        aliases: dict[str, str] = {argument.arg: top for argument in function.args.args if argument.arg == "config"}
        for node in ast.walk(function):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                level = _level(node.value, aliases, top)
                if level is not None:
                    aliases[node.targets[0].id] = level
        for node in ast.walk(function):
            read = _key_and_base(node)
            if read is None or read[0] in GROUPS:
                continue
            level = _level(read[1], aliases, top)
            if level is not None:
                reads.append((level, read[0], getattr(node, "lineno", 0), isinstance(node, ast.Call)))
    return reads


def test_keys_are_read_at_the_level_that_declares_them() -> None:
    """A key declared in one config is not read from another."""
    declared = _declared()
    wrong = set()
    for module, top in MODULES:
        for level, key, line, _ in _reads(PACKAGE_DIR / module, top):
            elsewhere = sorted(other for other, keys in declared.items() if key in keys and other != level)
            if key not in declared[level] and elsewhere:
                wrong.add(f"  {module}:{line} reads {key!r} from the {level} config, but it is declared in: {', '.join(elsewhere)}")

    assert not wrong, "Config keys read from a level that doesn't declare them:\n" + "\n".join(sorted(wrong))


def test_declared_keys_are_read_without_a_fallback() -> None:
    """Read a declared key as `config["key"]`, a config that lacks it then fails instead of using the code's default.

    A key that is genuinely optional goes in `FALLBACK_READS` with the reason.
    """
    declared = _declared()
    found = set()
    for module, top in MODULES:
        for level, key, line, fallback in _reads(PACKAGE_DIR / module, top):
            if fallback and key in declared[level] and (level, key) not in FALLBACK_READS:
                found.add(f"  {module}:{line} reads {key!r} from the {level} config with a fallback")

    assert not found, "Declared config keys read with `.get`, read them with `[...]`, adding the key to the base config that lacks it:\n" + "\n".join(
        sorted(found)
    )


def test_fallback_reads_are_still_read_with_a_fallback() -> None:
    """Drop entries from `FALLBACK_READS` once the code reads the key without a fallback."""
    fallbacks = {(level, key) for module, top in MODULES for level, key, _, fallback in _reads(PACKAGE_DIR / module, top) if fallback}
    assert not set(FALLBACK_READS) - fallbacks, f"No longer read with a fallback: {sorted(set(FALLBACK_READS) - fallbacks)}"


def test_the_check_sees_the_reads_it_is_meant_to() -> None:
    """Guard against the parser silently finding nothing: known reads at each level are found."""
    trainer = {(level, key) for level, key, _, _ in _reads(PACKAGE_DIR / "common/trainer.py", "train")}
    assert ("train", "learning_rate") in trainer or ("train", "train_batch_size") in trainer
    assert ("dataset", "train_path") in trainer
    assert ("model", "max_charge") in trainer
    scheduler = {(level, key) for level, key, _, _ in _reads(PACKAGE_DIR / "common/scheduler.py", "finetune")}
    assert ("finetune", "unfreeze_schedule") in scheduler
    predictor = {(level, key) for level, key, _, _ in _reads(PACKAGE_DIR / "diffusion/predict.py", "inference")}
    assert ("inference", "refine_threshold") in predictor, "a read from the `config` argument is found"

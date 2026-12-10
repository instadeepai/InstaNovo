"""The versioned training recipes compose to the settings of the models they reproduce."""

import re
from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

CONFIG_DIR = Path(__file__).parents[3] / "instanovo" / "configs"
MAKEFILE = Path(__file__).parents[3] / "Makefile"

# Settings of each recipe that a change to a shared config must not alter silently.
RECIPES: dict[str, dict[str, Any]] = {
    "instanovo_v1.2.0": {
        "residues": 30,
        "model.min_intensity": 0.01,
        "learning_rate": 5e-5,
        "train_batch_size": 128,
        "warmup_iters": 100_000,
        "training_steps": 2_500_000,
    },
    "instanovo_v1.3.0": {
        "residues": 100,
        "model.min_intensity": 1e-6,
        "learning_rate": 5e-5,
        "train_batch_size": 128,
        "warmup_iters": 100_000,
        "training_steps": 2_500_000,
    },
    "instanovoplus_v1.2.0": {
        "residues": 30,
        "model.min_intensity": 0.01,
        "model.time_steps": 200,
        "learning_rate": 5e-5,
        "train_batch_size": 128,
        "warmup_iters": 50_000,
        "training_steps": 14_500_000,
    },
    "instanovoplus_v1.3.0": {
        "residues": 100,
        "model.min_intensity": 1e-6,
        "model.time_steps": 200,
        "learning_rate": 5e-5,
        "train_batch_size": 128,
        "warmup_iters": 50_000,
        "training_steps": 2_500_000,
    },
    "instanovoplus_distill_v1.2.0": {
        "residues": 30,
        "model.min_intensity": 0.01,
        "model.time_steps": 20,
        "learning_rate": 5e-5,
        "train_batch_size": 128,
        "warmup_iters": 10_000,
        "training_steps": 2_400_000,
    },
    "instanovoplus_distill_v1.3.0": {
        "residues": 100,
        "model.min_intensity": 1e-6,
        "model.time_steps": 20,
        "learning_rate": 5e-5,
        "train_batch_size": 128,
        "warmup_iters": 10_000,
        "training_steps": 2_400_000,
    },
}


def _compose(name: str, overrides: list[str] | None = None) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name=name, overrides=overrides or [])


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_recipe_settings(name: str) -> None:
    """Each recipe composes to its pinned settings."""
    config = _compose(name)
    for key, expected in RECIPES[name].items():
        actual = len(config.residues.residues) if key == "residues" else OmegaConf.select(config, key)
        assert actual == expected, f"{name}: {key} is {actual}, expected {expected}"


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_recipe_selects_one_version(name: str) -> None:
    """A recipe's model, dataset and residues all belong to the version in its name."""
    version = re.search(r"v\d+\.\d+\.\d+", name)
    assert version is not None
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name=name, return_hydra_config=True)
    choices = config.hydra.runtime.choices
    assert choices["model"].endswith(f"_{version.group()}")
    assert choices["dataset"] == version.group()
    assert choices["residues"] == version.group()


@pytest.mark.parametrize("name", [*sorted(RECIPES), "instanovoplus", "instanovoplus_distill"])
def test_no_recipe_sets_vocab_size(name: str) -> None:
    """InstaNovo+ computes model.vocab_size from the residue set, so no config sets it."""
    assert "vocab_size" not in _compose(name).model


@pytest.mark.parametrize("name", ["instanovoplus", "instanovoplus_v1.2.0", "instanovoplus_v1.3.0"])
def test_stage_one_keeps_a_best_checkpoint(name: str) -> None:
    """Distillation starts from model_best.ckpt, which is only written when a checkpoint metric is set."""
    assert _compose(name).checkpoint_metric == "valid_loss"


@pytest.mark.parametrize("name", ["instanovoplus_distill", "instanovoplus_distill_v1.2.0", "instanovoplus_distill_v1.3.0"])
def test_distillation_requires_a_stage_one_checkpoint(name: str) -> None:
    """Distilling without resume_checkpoint_path would train a 20-step model from random weights."""
    config = _compose(name)
    assert OmegaConf.is_missing(config, "resume_checkpoint_path")
    assert _compose(name, ["resume_checkpoint_path=stage1.ckpt"]).resume_checkpoint_path == "stage1.ckpt"


def test_makefile_train_targets_use_existing_recipes() -> None:
    """Every config the Makefile trains with composes."""
    makefile = "\n".join(line for line in MAKEFILE.read_text().splitlines() if not line.lstrip().startswith("#"))
    names = set(re.findall(r"--config-name (\S+)", makefile))
    for template in [n for n in names if "$(1)" in n]:
        names.discard(template)
        for version in re.findall(r"\$\(call train_instanovoplus_version,(v[\d.]+)\)", makefile):
            names.add(template.replace("$(1)", version))
    assert {"instanovoplus_v1.3.0", "instanovoplus_distill_v1.3.0", "instanovo_v1.2.0"} <= names
    for name in sorted(names):
        _compose(name)


def _makefile_variable(name: str) -> str:
    match = re.search(rf"^{name} \?= *(.*)$", MAKEFILE.read_text(), re.MULTILINE)
    assert match is not None, f"the Makefile sets no {name}"
    return match.group(1).strip()


def test_v130_runs_differ_in_their_seed() -> None:
    """The v1.3.0 ensemble members are runs with different seeds, and the default model is one of them."""
    seeds = _makefile_variable("SEEDS").split()
    assert len(seeds) >= 2
    assert len(set(seeds)) == len(seeds)
    assert _makefile_variable("V130_DEFAULT_SEED") in seeds


def test_v130_seed_reaches_the_trainer() -> None:
    """The seed override exists in the recipe, so each run is seeded as its name says."""
    config = _compose("instanovo_v1.3.0", ["seed=102", "run_name=instanovo_v1.3.0_seed102"])
    assert config.seed == 102
    assert config.run_name == "instanovo_v1.3.0_seed102"

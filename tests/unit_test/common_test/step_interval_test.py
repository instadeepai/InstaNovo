"""Validation and checkpoint intervals are whole numbers of training steps."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from instanovo.common.trainer import step_interval

CONFIG_DIR = Path(__file__).resolve().parents[3] / "instanovo" / "configs"
TRAINING_CONFIGS = sorted(path.stem for path in CONFIG_DIR.glob("instanovo*.yaml") if "unit_test" not in path.stem and "contrastive" not in path.stem)


@pytest.mark.parametrize("value", [1, 25_000, 100_000])
def test_a_positive_whole_number_is_kept(value: int) -> None:
    """A positive whole number of steps is the interval."""
    assert step_interval(value, "validation_interval") == value


@pytest.mark.parametrize("value", [0.25, 1e5, 0, -1, True])
def test_anything_else_is_refused(value: object) -> None:
    """A fraction, a float, zero, a negative number or a boolean stops training at start-up, naming the setting."""
    with pytest.raises(ValueError, match="checkpoint_interval"):
        step_interval(value, "checkpoint_interval")


@pytest.mark.parametrize("name", TRAINING_CONFIGS)
def test_every_training_config_gives_whole_step_intervals(name: str) -> None:
    """Every training recipe composes to intervals the trainer accepts, the distillation stage included."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name=name)
    for key in ("validation_interval", "checkpoint_interval"):
        assert step_interval(config[key], key) > 0

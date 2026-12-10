"""Unfreeze schedules given in epochs start their phases at the step the epoch begins."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from instanovo.common.scheduler import FinetuneScheduler
from instanovo.common.trainer import estimate_steps_per_epoch

CONFIG_DIR = Path(__file__).resolve().parents[3] / "instanovo" / "configs"


def _parameters() -> dict[str, torch.nn.Parameter]:
    names = ("head.weight", "head.bias", "aa_embed.weight", "decoder.layer.weight", "encoder.layer.weight")
    return {name: torch.nn.Parameter(torch.zeros(2)) for name in names}


@pytest.mark.parametrize(
    ("train_size", "batch_size", "num_processes", "expected"),
    [(831, 16, 1, 51), (1000, 10, 4, 25), (10, 16, 1, 1), (0, 16, 1, 1)],
)
def test_steps_per_epoch_counts_one_batch_per_process_per_step(train_size: int, batch_size: int, num_processes: int, expected: int) -> None:
    """Each step takes a batch on every process, and an epoch is at least one step."""
    assert estimate_steps_per_epoch(train_size, batch_size, num_processes) == expected


def test_the_default_schedule_composes_and_starts_phases_at_epoch_boundaries() -> None:
    """`+finetune=default` loads, and its epochs 0, 3 and 10 become steps 0, 3 and 10 times the epoch length."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name="instanovo", overrides=["+finetune=default"])
    assert config.finetune.unfreeze_format == "start_epoch"

    parameters = _parameters()
    scheduler = FinetuneScheduler(parameters, config.finetune, steps_per_epoch=7)

    assert parameters["head.weight"].requires_grad
    assert not parameters["decoder.layer.weight"].requires_grad
    scheduler.step(20)
    assert not parameters["decoder.layer.weight"].requires_grad
    scheduler.step(21)
    assert parameters["decoder.layer.weight"].requires_grad
    assert not parameters["encoder.layer.weight"].requires_grad
    scheduler.step(70)
    assert parameters["encoder.layer.weight"].requires_grad


def test_duration_epochs_chain_phases() -> None:
    """With `duration_epochs`, each phase starts when the one before has run its epochs."""
    config = OmegaConf.create(
        {
            "unfreeze_format": "duration_epochs",
            "verbose": False,
            "unfreeze_schedule": [{"duration_epochs": 2, "params": ["head.*"]}, {"duration_epochs": 1, "params": ["*"]}],
        }
    )
    scheduler = FinetuneScheduler(_parameters(), config, steps_per_epoch=5)
    assert scheduler.next_phase is not None
    assert scheduler.next_phase["global_step"] == 10


def test_an_epoch_schedule_without_an_epoch_length_is_refused() -> None:
    """Without steps per epoch, an epoch-based schedule cannot be placed in steps."""
    config = OmegaConf.create({"unfreeze_format": "start_epoch", "verbose": False, "unfreeze_schedule": [{"start_epoch": 0, "params": ["*"]}]})
    with pytest.raises(ValueError, match="steps_per_epoch"):
        FinetuneScheduler(_parameters(), config)

"""The validations before the first training step run in evaluation mode."""

from __future__ import annotations

from typing import cast
from unittest.mock import MagicMock

import torch.nn as nn
from omegaconf import DictConfig

from instanovo.transformer.train import TransformerTrainer


def test_validations_before_training_run_without_dropout() -> None:
    """The sanity validation and the pre-validation see the model in evaluation mode, as validation during training does."""
    trainer = object.__new__(TransformerTrainer)
    trainer.model = nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.5))
    trainer.config = cast(DictConfig, {"num_sanity_val_steps": 2, "validate_before_training": True})
    trainer.accelerator = MagicMock(is_main_process=False)
    trainer.tracker = None
    trainer._training_state = MagicMock(global_step=0)
    trainer.total_steps = 0
    modes: list[bool] = []

    def validate_epoch(num_sanity_steps: int | None = None, calculate_metrics: bool = True) -> None:
        modes.append(trainer.model.training)

    trainer.validate_epoch = validate_epoch

    trainer.train()

    assert modes == [False, False]

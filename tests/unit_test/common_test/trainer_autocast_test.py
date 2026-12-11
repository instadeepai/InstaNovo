"""The training step's loss runs under the mixed-precision autocast."""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import MagicMock

import torch

from instanovo.diffusion.multinomial_diffusion import DiffusionLoss
from instanovo.diffusion.train import DiffusionTrainer
from instanovo.types.batch import Batch


def test_instanovoplus_training_loss_runs_under_autocast() -> None:
    """InstaNovo+'s loss calls the model's methods, not its forward, so the training step must open the autocast itself."""
    trainer = object.__new__(DiffusionTrainer)
    trainer.accelerator = MagicMock()
    trainer.accelerator.autocast.side_effect = lambda: torch.autocast("cpu", dtype=torch.bfloat16)
    seen: dict[str, Any] = {}

    def loss_fn(peptides: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        seen["autocast"] = torch.is_autocast_enabled("cpu")
        seen["dtype"] = (torch.ones(2, 2) @ torch.ones(2, 2)).dtype
        return torch.tensor(1.0)

    trainer.loss_fn = cast(DiffusionLoss, loss_fn)
    batch: Batch = {
        "peptides": torch.zeros(1),
        "spectra": torch.zeros(1),
        "spectra_mask": torch.zeros(1),
        "precursors": torch.zeros(1),
        "peptides_mask": torch.zeros(1),
    }

    loss, components = trainer.training_loss(batch)

    assert seen == {"autocast": True, "dtype": torch.bfloat16}
    assert loss.item() == 1.0 and set(components) == {"loss"}
    trainer.accelerator.autocast.assert_called_once_with()

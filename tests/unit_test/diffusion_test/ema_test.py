"""The moving average of InstaNovo+'s weights, whose positional encoder uses ``torch.nn.utils.weight_norm``."""

from __future__ import annotations

import copy
from typing import cast

import pytest
import torch
from torch import nn

from instanovo.common.trainer import averaged_model
from instanovo.diffusion.train import DiffusionTrainer
from tests.unit_test.diffusion_test.small_model import small_instanovoplus


def _pos_conv(model: nn.Module) -> nn.Conv1d:
    """The positional encoder's convolution, the one `weight_norm` reparametrises."""
    return cast(nn.Conv1d, model.get_submodule("transition_model.pos_embedding.pos_conv.0"))


def test_instanovoplus_cannot_be_copied_as_it_is() -> None:
    """Why the average needs `averaged_model`: the weights `weight_norm` derives are not graph leaves."""
    with pytest.raises(RuntimeError, match="graph leaves"):
        copy.deepcopy(small_instanovoplus())


@pytest.mark.parametrize("compiled", [False, True])
def test_the_average_copies_instanovoplus(compiled: bool) -> None:
    """The copy has the model's state dict, follows its updates, and leaves the model's own weights in place."""
    model = small_instanovoplus()
    if compiled:
        DiffusionTrainer.compiled(model, None)
    pos_conv = _pos_conv(model)
    derived_weight = pos_conv.weight

    ema = averaged_model(model, decay=0.5)

    assert pos_conv.weight is derived_weight
    assert list(ema.module.state_dict()) == list(model.state_dict())
    torch.testing.assert_close(_pos_conv(ema.module).weight, derived_weight)
    ema.update_parameters(model)  # the first update copies the weights
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)
    ema.update_parameters(model)  # then half of the old average and half of the new weights
    weight_g = dict(ema.module.named_parameters())["transition_model.pos_embedding.pos_conv.0.weight_g"]
    torch.testing.assert_close(weight_g, dict(model.named_parameters())["transition_model.pos_embedding.pos_conv.0.weight_g"] - 0.5)

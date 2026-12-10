"""InstaNovo+ under `compile_model`: the transition model, which the loss and the decoder call, runs compiled."""

from __future__ import annotations

import functools
from typing import cast

import pytest
import torch
from torch import nn

from instanovo.common.trainer import AccelerateDeNovoTrainer
from instanovo.diffusion.multinomial_diffusion import DiffusionLoss, InstaNovoPlus
from instanovo.diffusion.train import DiffusionTrainer
from tests.unit_test.diffusion_test.small_model import small_instanovoplus


@pytest.fixture(autouse=True)
def _compile_without_a_cxx_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    """``torch.compile`` with the ``aot_eager`` backend: the same graph capture, with no C++ compiler, which CI lacks."""
    monkeypatch.setattr(torch, "compile", functools.partial(torch.compile, backend="aot_eager"))


def _loss(model: InstaNovoPlus, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    batch, n_peaks, length = 4, 20, model.config.max_length
    peptides = torch.randint(3, len(model.residue_set), (batch, length), generator=generator)
    peptides_mask = torch.zeros(batch, length, dtype=torch.bool)
    peptides_mask[:, 8:] = True
    peptides[peptides_mask] = model.residue_set.PAD_INDEX
    spectra = torch.rand(batch, n_peaks, 2, generator=generator) * torch.tensor([1500.0, 1.0])
    torch.manual_seed(seed)  # the time steps the loss samples
    return DiffusionLoss(model=model)(
        peptides,
        spectra=spectra,
        spectra_padding_mask=torch.zeros(batch, n_peaks, dtype=torch.bool),
        precursors=torch.tensor([[1200.0, 2.0, 601.0]] * batch),
        x_padding_mask=peptides_mask,
    )


def _head(model: InstaNovoPlus) -> nn.Module:
    return cast(nn.Module, model.transition_model.head)


def test_compiling_keeps_the_parameter_names() -> None:
    """The transition model is compiled in place, so the state dict, and with it every checkpoint, is unchanged."""
    model = small_instanovoplus()
    names = list(model.state_dict())

    assert DiffusionTrainer.compiled(model, None) is model
    assert list(model.state_dict()) == names


def test_the_loss_runs_the_transition_model_compiled() -> None:
    """The loss reaches the transition model through `reverse_distribution`, and gets the uncompiled loss and gradients."""
    eager = small_instanovoplus().eval()  # no dropout, so both models compute the same function
    compiled = cast(InstaNovoPlus, DiffusionTrainer.compiled(small_instanovoplus().eval(), None))  # the same seeded weights
    torch._dynamo.reset()

    losses, under_compiler = [], {}
    for name, model in (("eager", eager), ("compiled", compiled)):
        calls: list[bool] = []
        _head(model).register_forward_hook(lambda *_, calls=calls: calls.append(torch.compiler.is_compiling()))
        loss = _loss(model, seed=1)
        loss.backward()
        losses.append(loss)
        under_compiler[name] = calls

    assert under_compiler == {"eager": [False], "compiled": [True]}
    torch.testing.assert_close(losses[1], losses[0], rtol=1e-4, atol=1e-4)
    for (name, expected), actual in zip(eager.named_parameters(), compiled.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-3, atol=1e-5, msg=name)


def test_a_compiled_wrapper_leaves_the_transition_model_uncompiled() -> None:
    """Why InstaNovo+ compiles in place: around `InstaNovoPlus`, `torch.compile` misses the loss's transition model call."""
    model = small_instanovoplus().eval()
    calls: list[bool] = []
    _head(model).register_forward_hook(lambda *_: calls.append(torch.compiler.is_compiling()))
    torch._dynamo.reset()

    _loss(cast(InstaNovoPlus, AccelerateDeNovoTrainer.compiled(model, None)), seed=1)

    assert calls == [False]

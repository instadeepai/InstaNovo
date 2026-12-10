from __future__ import annotations

from typing import Any

import pytest
import torch
from omegaconf import DictConfig

from instanovo.diffusion.multinomial_diffusion import DiffusionLoss, InstaNovoPlus
from instanovo.inference.diffusion import DiffusionDecoder


def _batch(device: torch.device, batch_size: int) -> dict[str, torch.Tensor]:
    spectra = torch.tensor([[104.2779, 1.0], [0.0, 0.0], [0.0, 0.0]], device=device).repeat(batch_size, 1, 1)
    return {
        "spectra": spectra,
        "precursors": torch.tensor([[121.5206, 2.0, 61.7676]], device=device).repeat(batch_size, 1),
        "spectra_padding_mask": torch.tensor([[False, True, True]], device=device).repeat(batch_size, 1),
    }


def test_kl_divergence_rounds_below_zero_for_near_identical_distributions() -> None:
    """The float32 KL estimate of two near-identical distributions can be slightly negative."""
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(64, 40, 136, generator=generator) * 8
    logits[..., 5] += 30
    log_p = torch.log_softmax(logits, -1)
    log_q = torch.log_softmax(logits + 1e-6 * torch.randn(logits.shape, generator=generator), -1)

    assert (DiffusionLoss.kl_divergence(log_p, log_q) < 0).any()


@pytest.mark.usefixtures("_reset_seed")
def test_decode_log_probabilities_are_never_positive(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rounding noise in the per-step losses must not produce a log-probability above 0."""
    diffusion_model, _, decoder = instanovoplus_model
    device = next(diffusion_model.parameters()).device

    # Per-step losses: the first spectrum's prediction is (numerically) certain, so its
    # KL estimates are rounding noise around 0, the second's are clearly positive.
    step_losses = torch.tensor([[-3e-8, 0.4], [-1e-8, 0.6], [2e-9, 0.4], [-5e-9, 0.6]], device=device)
    calls = iter(step_losses)

    def fake_compute_loss(**kwargs: Any) -> torch.Tensor:
        return next(calls)

    monkeypatch.setattr(decoder.loss_function, "_compute_loss", fake_compute_loss)

    batch = _batch(device, batch_size=2)
    result = decoder.decode(
        spectra=batch["spectra"],
        precursors=batch["precursors"],
        spectra_padding_mask=batch["spectra_padding_mask"],
        eval_steps=(3, 8, 13, 18),
    )

    log_probs = result["prediction_log_probability"]
    assert all(log_prob <= 0 for log_prob in log_probs)
    assert log_probs[0] == pytest.approx(0.0, abs=1e-8)
    assert log_probs[1] == pytest.approx(-0.5)


@pytest.mark.parametrize(
    ("time_steps", "start_step", "eval_steps"),
    [(20, 15, (3, 8, 13, 18)), (200, 150, (30, 80, 130, 180)), (10, 8, (2, 4, 6, 9))],
)
def test_default_refinement_steps_follow_the_model_time_steps(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
    time_steps: int,
    start_step: int,
    eval_steps: tuple[int, ...],
) -> None:
    """Refinement starts, and sequences are scored, at the same share of the noise schedule for any step count."""
    decoder = DiffusionDecoder(model=instanovoplus_model[0])
    decoder.time_steps = time_steps

    assert decoder.default_start_step == start_step
    assert decoder.default_eval_steps == eval_steps


@pytest.mark.usefixtures("_reset_seed")
def test_refinement_uses_the_default_steps_when_none_are_given(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without start_step or eval_steps, refinement samples from default_start_step down and scores at default_eval_steps."""
    model, _, decoder = instanovoplus_model
    device = next(model.parameters()).device
    sampled: list[int] = []
    scored: list[int] = []
    reverse_distribution = model.reverse_distribution

    def record_sampled(*args: Any, **kwargs: Any) -> torch.Tensor:
        sampled.append(int(kwargs["time"][0]))
        return reverse_distribution(*args, **kwargs)

    def record_scored(**kwargs: Any) -> torch.Tensor:
        scored.append(int(kwargs["t"][0]))
        return torch.zeros(kwargs["x_0"].size(0), device=device)

    monkeypatch.setattr(model, "reverse_distribution", record_sampled)
    monkeypatch.setattr(decoder.loss_function, "_compute_loss", record_scored)

    batch = _batch(device, batch_size=2)
    decoder.decode(
        spectra=batch["spectra"],
        precursors=batch["precursors"],
        spectra_padding_mask=batch["spectra_padding_mask"],
        initial_sequence=torch.zeros(2, model.config.max_length, dtype=torch.long, device=device),
    )

    assert sampled == list(range(decoder.default_start_step, -1, -1))
    assert tuple(scored) == decoder.default_eval_steps


@pytest.mark.parametrize("steps", [{"start_step": 20}, {"start_step": -1}, {"eval_steps": (3, 20)}])
def test_decode_refuses_steps_outside_the_schedule(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
    steps: dict[str, Any],
) -> None:
    """A step the model's schedule doesn't have stops decoding instead of indexing past the schedule."""
    model, _, _ = instanovoplus_model
    decoder = DiffusionDecoder(model=model)
    decoder.time_steps = 20
    device = next(model.parameters()).device
    batch = _batch(device, batch_size=1)

    with pytest.raises(ValueError, match="must lie in"):
        decoder.decode(
            spectra=batch["spectra"],
            precursors=batch["precursors"],
            spectra_padding_mask=batch["spectra_padding_mask"],
            initial_sequence=torch.zeros(1, model.config.max_length, dtype=torch.long, device=device),
            **steps,
        )

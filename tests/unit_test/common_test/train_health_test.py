import copy
import math
from collections.abc import Callable
from typing import Any, cast
from unittest.mock import patch

import matplotlib.pyplot as plt
import pytest
import torch
from matplotlib.figure import Figure
from omegaconf import DictConfig, open_dict

from instanovo.common.tracking import MLFlowTracker
from instanovo.common.trainer import AccelerateDeNovoTrainer
from instanovo.common.utils import Timer, TrainHealthWindow, console_rates
from instanovo.diffusion.train import DiffusionTrainer
from instanovo.transformer.train import TransformerTrainer
from instanovo.utils.device_handler import check_device

HEALTH_METRICS = {
    "optim/grad_norm",
    "optim/grad_clipped_frac",
    "optim/grad_nonfinite_frac",
    "train/spectra_per_s",
    "train/s_per_step",
    "train/data_wait_frac",
}


class RecordingTracker:
    """Stand-in tracker that keeps every logged scalar."""

    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int | None]] = []

    def log_scalar(self, tag: str, value: float, step: int | None = None) -> None:
        """Keep the scalar."""
        self.scalars.append((tag, value, step))

    def log_substitution_heatmap(self, *args: object, **kwargs: object) -> None:
        """Do nothing."""

    def log_recall_vs_training_figure(self, *args: object, **kwargs: object) -> None:
        """Do nothing."""

    def log_figure(self, tag: str, figure: Figure, step: int | None = None, close: bool = True) -> None:
        """Close the figure, as the real tracker does once it has logged it."""
        if close:
            plt.close(figure)

    def close(self, status: str = "FINISHED") -> None:
        """Do nothing."""

    def __getattr__(self, name: str) -> Callable[..., None]:
        """Every other tracker call (tables, figures, text) does nothing."""
        return lambda *args, **kwargs: None


def test_window_reports_rates_and_gradient_fractions() -> None:
    """Rates divide by window time, and gradient fractions by optimizer steps with a recorded norm."""
    window = TrainHealthWindow()
    window.record_step(step_seconds=2.0, data_wait_seconds=0.5, spectra=8, optimizer_step=False)
    window.record_step(step_seconds=2.0, data_wait_seconds=0.5, spectra=8, optimizer_step=True)
    window.record_grad_norm(torch.tensor(4.0), max_norm=10.0)
    window.record_grad_norm(torch.tensor(20.0), max_norm=10.0)
    window.record_grad_norm(torch.tensor(float("inf")), max_norm=10.0)
    window.record_grad_norm(None, max_norm=10.0)

    metrics = window.metrics(total_spectra=32)

    assert metrics["train/spectra_per_s"] == pytest.approx(8.0)
    assert metrics["train/data_wait_frac"] == pytest.approx(0.25)
    assert metrics["train/s_per_step"] == pytest.approx(4.0)
    assert metrics["optim/grad_norm"] == pytest.approx(12.0)
    assert metrics["optim/grad_clipped_frac"] == pytest.approx(1 / 3)
    assert metrics["optim/grad_nonfinite_frac"] == pytest.approx(1 / 3)


def test_window_leaves_out_undefined_metrics() -> None:
    """An empty window, or one with no finite norm, reports no value it cannot compute."""
    window = TrainHealthWindow()
    assert window.metrics(total_spectra=0) == {}

    window.record_grad_norm(torch.tensor(float("nan")), max_norm=10.0)
    metrics = window.metrics(total_spectra=0)
    assert "optim/grad_norm" not in metrics
    assert metrics["optim/grad_nonfinite_frac"] == 1.0

    window.reset()
    assert window.metrics(total_spectra=0) == {}


def _tiny_run(config: DictConfig, grad_accumulation: int) -> DictConfig:
    config = copy.deepcopy(config)
    with open_dict(config):
        config["training_steps"] = 4
        config["metrics_logging_steps"] = 2
        config["console_logging_steps"] = 2
        config["num_sanity_val_steps"] = 0
        config["validation_interval"] = 1000
        config["checkpoint_interval"] = 1000
        config["num_workers"] = 0
        config["grad_accumulation"] = grad_accumulation
    check_device(config=config)
    return config


@pytest.mark.parametrize(
    ("trainer_class", "config_fixture", "grad_accumulation"),
    [
        (TransformerTrainer, "instanovo_config", 1),
        (TransformerTrainer, "instanovo_config", 2),
        (DiffusionTrainer, "instanovoplus_config", 1),
    ],
)
def test_training_logs_finite_health_metrics(
    trainer_class: type[AccelerateDeNovoTrainer], config_fixture: str, grad_accumulation: int, request: Any
) -> None:
    """A tiny CPU run logs every health metric at each metrics logging step, with finite values."""
    trainer = trainer_class(_tiny_run(request.getfixturevalue(config_fixture), grad_accumulation))
    if trainer.tracker is not None:
        trainer.tracker.close()
    tracker = RecordingTracker()
    trainer.tracker = cast(MLFlowTracker, tracker)

    trainer.train()

    health = [(tag, value, step) for tag, value, step in tracker.scalars if tag in HEALTH_METRICS]
    assert {(tag, step) for tag, _value, step in health} == {(tag, step) for tag in HEALTH_METRICS for step in (2, 4)}
    assert all(math.isfinite(value) for _tag, value, _step in health)
    assert all(0.0 <= value <= 1.0 for tag, value, _step in health if tag.endswith("_frac"))
    # Peak GPU memory is logged when training runs on a GPU, and only then.
    logged = any(tag == "train/peak_gpu_memory_gib" for tag, _value, _step in tracker.scalars)
    assert logged == torch.cuda.is_available()


def test_epoch_train_loss_is_the_mean_over_its_batches(instanovo_config: DictConfig) -> None:
    """`eval/train_loss` divides the epoch's summed loss by the number of batches it trained on."""
    config = _tiny_run(instanovo_config, grad_accumulation=1)
    with open_dict(config):
        config["metrics_logging_steps"] = 1
    trainer = TransformerTrainer(config)
    if trainer.tracker is not None:
        trainer.tracker.close()
    tracker = RecordingTracker()
    trainer.tracker = cast(MLFlowTracker, tracker)

    trainer.train()

    step_losses = [value for tag, value, _step in tracker.scalars if tag == "train/loss_raw"]
    epoch_losses = [value for tag, value, _step in tracker.scalars if tag == "eval/train_loss"]
    assert len(step_losses) == 4
    assert epoch_losses == [pytest.approx(sum(step_losses) / len(step_losses), rel=1e-5)]


def test_console_rates_cover_the_window() -> None:
    """Seconds per step, spectra per second over all processes, and the data-wait share, for the window only."""
    window = TrainHealthWindow()
    window.record_step(step_seconds=3.0, data_wait_seconds=0.3, spectra=8, optimizer_step=True)
    window.record_step(step_seconds=1.0, data_wait_seconds=0.1, spectra=8, optimizer_step=True)

    assert console_rates(window, num_processes=2) == "2.00 s/step, 8 spectra/s, data wait 10%, over the last 2 steps"

    window.reset()
    assert console_rates(window, num_processes=2) == "no steps in window"


def test_timer_eta_uses_the_rate_since_the_window_started() -> None:
    """A slow start doesn't hold the estimate back, and the estimate counts only the steps still to run."""
    clock = iter([0.0, 100.0, 101.0, 102.0])
    with patch("instanovo.common.utils.time.time", lambda: next(clock)):
        timer = Timer(total_steps=1000)  # starts at 0 s
        timer.step()  # a 100 s first step, e.g. compilation
        timer.start_window()
        timer.step()
        timer.step()  # then 1 s per step

    assert timer.get_window_eta(remaining_steps=10) == pytest.approx(10.0)
    assert timer.get_window_eta_str(remaining_steps=3600) == "01:00:00"
    # A resumed run has fewer steps left than the timer has counted down from.
    assert timer.get_window_eta(remaining_steps=0) == 0.0


def test_timer_eta_before_any_step_in_the_window_is_zero() -> None:
    """Right after the window starts there is no rate yet."""
    timer = Timer(total_steps=10)
    timer.step()
    timer.start_window()
    assert timer.get_window_eta(remaining_steps=5) == 0.0


def test_console_line_reports_the_window(instanovo_config: DictConfig) -> None:
    """Each [TRAIN] line gives the rates over the steps since the previous line, not since the start."""
    trainer = TransformerTrainer(_tiny_run(instanovo_config, grad_accumulation=1))
    if trainer.tracker is not None:
        trainer.tracker.close()
    trainer.tracker = None

    lines: list[str] = []
    with patch("instanovo.common.trainer.logger.info", side_effect=lambda message, *args, **kwargs: lines.append(str(message))):
        trainer.train()

    train_lines = [line for line in lines if line.startswith("[TRAIN]") and "[Step" in line]
    assert len(train_lines) == 2
    assert all("s/step" in line and "spectra/s" in line and "over the last 2 steps" in line for line in train_lines)

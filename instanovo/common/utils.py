import os
import sys
import time
from collections.abc import Mapping
from typing import Any

import torch
from accelerate.utils import set_seed

from instanovo.__init__ import console
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.data_handler import SpectrumDataFrame

logger = ColorLog(console, __name__).logger


# Used to record additional training state parameters
# This is only used for accelerate.save_state and
# accelerate.load_state. (resuming runs)
class TrainingState:
    """Training state for tracking training progress.

    This class is used by Accelerate to save and load training state during
    checkpointing and resuming training runs. It tracks the current epoch
    and global step of training.
    """

    def __init__(self) -> None:
        """Initialize training state with zeroed counters."""
        self._global_step: int = 0
        self._epoch: int = 0

    @property
    def global_step(self) -> int:
        """Get the current global step."""
        return self._global_step

    @property
    def epoch(self) -> int:
        """Get the current epoch."""
        return self._epoch

    def state_dict(self) -> dict[str, Any]:
        """Get the state dictionary for saving.

        Returns:
            Dictionary containing the current training state.
        """
        return {
            "global_step": self.global_step,
            "epoch": self.epoch,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load state from a dictionary.

        Args:
            state_dict: Dictionary containing the training state to load.
        """
        self._global_step = state_dict["global_step"]
        self._epoch = state_dict["epoch"]

    def step(self) -> None:
        """Step the global step."""
        self._global_step += 1

    def step_epoch(self) -> None:
        """Step the epoch."""
        self._epoch += 1


class Timer:
    """Timer for training and validation."""

    def __init__(self, total_steps: int | None = None):
        self.start_time = time.time()
        self.total_steps = total_steps
        self.current_step = 0
        self.start_window()

    def start(self) -> None:
        """Restart the timer."""
        self.start_time = time.time()
        self.current_step = 0
        self.start_window()

    def start_window(self) -> None:
        """Start the window `get_window_eta` measures its rate over at the current step."""
        self._window_start_time = getattr(self, "last_time", self.start_time)
        self._window_start_step = self.current_step

    def get_window_eta(self, remaining_steps: int) -> float:
        """Time left for `remaining_steps`, at the wall-clock rate since `start_window`.

        The rate includes validation and checkpointing, which also take up the time left.
        """
        steps = self.current_step - self._window_start_step
        if steps <= 0:
            return 0.0
        return (self.last_time - self._window_start_time) / steps * max(remaining_steps, 0)

    def get_window_eta_str(self, remaining_steps: int) -> str:
        """`get_window_eta` as hh:mm:ss."""
        return Timer._format_time(self.get_window_eta(remaining_steps))

    def step(self) -> None:
        """Step the timer."""
        self.current_step += 1
        self.last_time = time.time()

    def get_delta(self) -> float:
        """Get the time delta since the timer was started."""
        return self.last_time - self.start_time

    def get_eta(self, current_step: int | None = None) -> float:
        """Get the estimated time to completion."""
        if self.total_steps is None:
            raise ValueError("Total steps is not set.")
        current_step = current_step or self.current_step
        if current_step == 0:
            return 0
        return self.get_delta() / current_step * max(self.total_steps - current_step, 0)

    def get_total_time(self) -> float:
        """Get the total time expected to complete all steps."""
        if self.total_steps is None:
            raise ValueError("Total steps is not set.")
        return self.get_delta() / self.current_step * self.total_steps

    def get_rate(self, current_step: int | None = None) -> float:
        """Get the rate of steps per second."""
        current_step = current_step or self.current_step
        return current_step / self.get_delta()

    def get_step_time(self, current_step: int | None = None) -> float:
        """Get the time per step."""
        current_step = current_step or self.current_step
        return self.get_delta() / current_step

    def get_time_str(self) -> str:
        """Get the time delta since the timer was started."""
        return Timer._format_time(self.get_delta())

    def get_eta_str(self, current_step: int | None = None) -> str:
        """Get the estimated time to completion."""
        current_step = current_step or self.current_step
        return Timer._format_time(self.get_eta(current_step))

    def get_total_time_str(self) -> str:
        """Get the total time expected to complete all steps."""
        return Timer._format_time(self.get_total_time())

    def get_step_time_rate_str(self, current_step: int | None = None) -> str:
        """Get the time per step."""
        current_step = current_step or self.current_step
        return f"{self.get_step_time(current_step):.2f} s/step"

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Format time in seconds to HH:MM:SS."""
        seconds = int(seconds)
        return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


class TrainHealthWindow:
    """Training-health statistics for one process over one metrics logging window.

    Gradient-norm statistics stay on the norm's device, so recording them adds no host synchronisation.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Start a new window."""
        self.step_seconds = 0.0
        self.data_wait_seconds = 0.0
        self.spectra = 0
        self.batches = 0
        self.optimizer_steps = 0
        self.grad_norm_steps = 0
        # Sum of finite norms, count of finite norms, count of clipped finite norms.
        self._grad_stats: torch.Tensor | None = None

    def record_step(self, step_seconds: float, data_wait_seconds: float, spectra: int, optimizer_step: bool) -> None:
        """Record one batch: its wall time including the data wait, the data wait, and its size."""
        self.step_seconds += step_seconds
        self.data_wait_seconds += data_wait_seconds
        self.spectra += spectra
        self.batches += 1
        self.optimizer_steps += int(optimizer_step)

    def record_grad_norm(self, grad_norm: torch.Tensor | float | None, max_norm: float) -> None:
        """Record the total gradient norm before clipping. A norm above `max_norm` counts as clipped."""
        if grad_norm is None:
            return
        norm = torch.as_tensor(grad_norm).detach().float()
        finite = torch.isfinite(norm)
        stats = torch.stack([torch.where(finite, norm, torch.zeros_like(norm)), finite.float(), (finite & (norm > max_norm)).float()])
        self._grad_stats = stats if self._grad_stats is None else self._grad_stats + stats
        self.grad_norm_steps += 1

    def metrics(self, total_spectra: int) -> dict[str, float]:
        """Return the window's metrics, given the spectra seen by all processes. Undefined metrics are left out."""
        metrics: dict[str, float] = {}
        if self.step_seconds > 0:
            metrics["train/spectra_per_s"] = total_spectra / self.step_seconds
            metrics["train/data_wait_frac"] = self.data_wait_seconds / self.step_seconds
        if self.optimizer_steps > 0:
            metrics["train/s_per_step"] = self.step_seconds / self.optimizer_steps
        if self._grad_stats is not None:
            norm_sum, finite, clipped = self._grad_stats.tolist()
            if finite > 0:
                metrics["optim/grad_norm"] = norm_sum / finite
            metrics["optim/grad_clipped_frac"] = clipped / self.grad_norm_steps
            metrics["optim/grad_nonfinite_frac"] = 1.0 - finite / self.grad_norm_steps
        return metrics


def console_rates(window: TrainHealthWindow, num_processes: int) -> str:
    """The training rates for the console line, over `window`: seconds per step, spectra per second and data wait.

    Every process trains on batches of the same size, so this process's spectra times `num_processes`
    is the spectra all processes trained on.
    """
    if window.batches == 0 or window.step_seconds <= 0:
        return "no steps in window"
    return (
        f"{window.step_seconds / window.batches:.2f} s/step, "
        f"{window.spectra * num_processes / window.step_seconds:.0f} spectra/s, "
        f"data wait {window.data_wait_seconds / window.step_seconds:.0%}, "
        f"over the last {window.batches} steps"
    )


def _get_filepath_mapping(file_groups: dict[str, str]) -> dict[str, str]:
    """Get filepath mapping for validation groups."""
    group_mapping = {}
    for group, path in file_groups.items():
        for fp in SpectrumDataFrame._convert_file_paths(path):
            group_mapping[fp] = group
    return group_mapping


def _flatten_dict_using_keypath(obj: dict[str, Any], base_keypath: str = "", sep: str = "/") -> dict[str, Any]:
    """Recursively flatten a nested mapping into a single-level dict with joined keys (usually called keypaths).

    Args:
        obj: The nested mapping.
        base_keypath: The keypath of `obj` itself, prefixed to its keys.
        sep: The separator between the keys of a keypath.

    Returns:
        The flattened dict.

    Example:
        _flatten_dict_using_keypath({"a": {"b": 1}, "c": 2}) -> {"a/b": 1, "c": 2}
    """
    flatten: dict[str, Any] = {}

    for key, value in obj.items():
        key_str = str(key)
        new_key = f"{base_keypath}{sep}{key_str}" if base_keypath else key_str

        if isinstance(value, dict):
            deeper = _flatten_dict_using_keypath(value, base_keypath=new_key, sep=sep)
            flatten.update(deeper)
        else:
            flatten[new_key] = value

    return flatten


def dataloader_start_method(config: Mapping[str, Any], num_workers: int) -> str | None:
    """Start method for DataLoader workers, from ``dataloader_start_method`` in the config.

    When it is unset, workers start with ``fork`` on Linux, because Python 3.14's default there,
    ``forkserver``, makes training slower, other platforms keep Python's default.
    There is no start method without worker processes.
    """
    if num_workers == 0:
        return None
    method: str | None = config.get("dataloader_start_method")
    if method is None and sys.platform == "linux":
        method = "fork"
    return method


def available_cpus() -> int:
    """The number of CPUs this process may run on, as PyTorch's DataLoader counts them.

    That is the process's CPU affinity where the platform reports one (Linux), else every CPU.
    """
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def prediction_workers(config: Mapping[str, Any]) -> int:
    """The number of DataLoader workers for prediction: ``num_workers`` from the config, at most one per available CPU.

    More workers than CPUs only compete for them. Where workers are spawned (Windows, macOS), each one also
    imports PyTorch anew, so each one costs memory. Prediction draws no random numbers in the workers, so the
    number of workers doesn't change the predictions.
    """
    requested = int(config["num_workers"])
    workers = min(requested, available_cpus())
    if workers < requested:
        logger.info(f"Loading data with {workers} workers, one per available CPU, rather than num_workers={requested}.")
    return workers


def seed_everything(config: Mapping[str, Any], process_index: int = 0) -> int | None:
    """Seed Python, NumPy and torch from ``seed`` in the config, if it is set.

    Each process is seeded with ``seed + process_index``, so data-parallel processes draw
    different noise. DataLoader workers derive their seeds from their process's seed.

    Args:
        config: The config holding ``seed``.
        process_index: The index of this process among the data-parallel processes.

    Returns:
        The seed this process used, or None if the config sets no seed.
    """
    seed = config.get("seed")
    if seed is None:
        return None
    process_seed = int(seed) + process_index
    set_seed(process_seed)
    return process_seed

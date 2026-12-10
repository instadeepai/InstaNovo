import copy
import os
import random
import sys

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, open_dict

from instanovo.common import utils
from instanovo.common.utils import available_cpus, dataloader_start_method, prediction_workers, seed_everything


def test_workers_fork_by_default_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    """Python 3.14 defaults to forkserver on Linux, which is slower, fork stays the default."""
    monkeypatch.setattr(sys, "platform", "linux")
    assert dataloader_start_method({}, num_workers=8) == "fork"


def test_other_platforms_keep_python_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Other platforms keep Python's default (spawn on macOS and Windows), since fork is unsafe there."""
    monkeypatch.setattr(sys, "platform", "darwin")
    assert dataloader_start_method({}, num_workers=8) is None


@pytest.mark.parametrize("configured", ["fork", "forkserver", "spawn"])
def test_config_sets_the_start_method(configured: str) -> None:
    """``dataloader_start_method`` overrides the default."""
    assert dataloader_start_method({"dataloader_start_method": configured}, num_workers=8) == configured


def test_unset_config_value_keeps_the_platform_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """The configs declare the key without a value, which keeps fork on Linux."""
    monkeypatch.setattr(sys, "platform", "linux")
    assert dataloader_start_method({"dataloader_start_method": None}, num_workers=8) == "fork"


@pytest.mark.parametrize(
    ("config_path", "config_name"),
    [
        ("../../../instanovo/configs", "instanovo"),
        ("../../../instanovo/configs", "instanovoplus"),
        ("../../../instanovo/configs/inference", "v1.2.0"),
        ("../../../instanovo/configs/inference", "v1.3.0"),
        ("../../../instanovo/configs/inference", "instanovoplus"),
        ("../../../instanovo/configs/inference", "instanovo_with_refinement"),
        ("../../../instanovo/configs/inference", "pipeline"),
        ("../../../instanovo/configs/inference", "instanovoplus_pipeline"),
    ],
)
def test_configs_accept_a_start_method_override(config_path: str, config_name: str) -> None:
    """The configs declare ``dataloader_start_method``, so it can be overridden without ``+``."""
    from hydra import compose, initialize

    with initialize(version_base=None, config_path=config_path):
        config = compose(config_name=config_name, overrides=["dataloader_start_method=spawn"])
    assert config["dataloader_start_method"] == "spawn"


def test_available_cpus_follows_the_affinity_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """Where the platform reports which CPUs the process may use, only those count."""
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2}, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    assert available_cpus() == 3


def test_available_cpus_counts_every_cpu_without_an_affinity_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows and macOS report no affinity mask, so every CPU counts."""
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    assert available_cpus() == 12


@pytest.mark.parametrize(("requested", "expected"), [(16, 12), (12, 12), (4, 4), (0, 0)])
def test_prediction_uses_at_most_one_worker_per_cpu(monkeypatch: pytest.MonkeyPatch, requested: int, expected: int) -> None:
    """On 12 CPUs, num_workers above 12 is cut to 12, and lower values are kept."""
    monkeypatch.setattr(utils, "available_cpus", lambda: 12)
    assert prediction_workers({"num_workers": requested}) == expected


def test_no_start_method_without_workers() -> None:
    """A start method is rejected by DataLoader when it starts no worker processes."""
    assert dataloader_start_method({"dataloader_start_method": "fork"}, num_workers=0) is None


@pytest.mark.skipif(sys.platform != "linux", reason="fork is the default only on Linux")
def test_trainer_dataloaders_fork_their_workers(instanovo_config: DictConfig) -> None:
    """The setting survives `accelerator.prepare`, which rebuilds the DataLoaders."""
    from instanovo.transformer.train import TransformerTrainer

    config = copy.deepcopy(instanovo_config)
    with open_dict(config):
        config["mlflow_enabled"] = False  # Only train() closes the MLflow run.
    trainer = TransformerTrainer(config)

    for dataloader in (trainer.train_dataloader, trainer.valid_dataloader):
        assert dataloader.multiprocessing_context.get_start_method() == "fork"


def _draws() -> tuple[float, float, float]:
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_seed_everything_makes_draws_reproducible() -> None:
    """The same seed gives the same Python, NumPy and torch draws."""
    assert seed_everything({"seed": 7}) == 7
    first = _draws()
    seed_everything({"seed": 7})
    assert _draws() == first


def test_seed_everything_offsets_each_process() -> None:
    """Each data-parallel process gets its own seed, and so its own draws."""
    assert seed_everything({"seed": 7}, process_index=1) == 8
    second_process = _draws()
    seed_everything({"seed": 7}, process_index=0)
    assert _draws() != second_process


def test_seed_everything_without_a_seed_seeds_nothing() -> None:
    """Without a seed nothing is seeded, so draws carry on from the current state."""
    random.seed(3)
    expected = random.Random(3).random()
    assert seed_everything({"seed": None}) is None
    assert seed_everything({}) is None
    assert random.random() == expected

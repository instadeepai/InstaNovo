"""The trainer hooks that let a subclass train extra modules alongside `self.model`, and the CLI plugin opt-out."""

import copy
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

from omegaconf import DictConfig, open_dict

from instanovo.transformer.train import TransformerTrainer


def _config(config: DictConfig, tmp_path: Path, **overrides: Any) -> DictConfig:
    """A config for tests that never call train(), only train() closes the MLflow run, so MLflow is off."""
    config = copy.deepcopy(config)
    with open_dict(config):
        config.update({"mlflow_enabled": False, "compile_model": False, "model_save_folder_path": str(tmp_path), **overrides})
    return config


def test_by_default_the_hooks_cover_only_the_model(instanovo_config: DictConfig, tmp_path: Path) -> None:
    """Without overrides, clipping covers the model's parameters and the mode switch the model alone."""
    trainer = TransformerTrainer(_config(instanovo_config, tmp_path))

    assert [id(parameter) for parameter in trainer.trainable_parameters()] == [id(parameter) for parameter in trainer.model.parameters()]
    trainer.set_train_mode(False)
    assert not trainer.model.training
    trainer.set_train_mode(True)
    assert trainer.model.training


class _RecordingTrainer(TransformerTrainer):
    """Records when the base trainer calls the hooks."""

    calls: list[str] = []

    def prepare_extra_modules(self) -> None:
        self.calls.append("prepare_extra_modules")

    def load_accelerator_state(self) -> None:
        self.calls.append("load_accelerator_state")

    def load_checkpoint_state(self, checkpoint: dict[str, Any]) -> None:
        self.calls.append(f"load_checkpoint_state:{sorted(checkpoint)}")


@patch("instanovo.transformer.train.S3FileHandler._aichor_enabled", return_value=False)
def test_the_hooks_run_when_resuming(_: object, instanovo_config: DictConfig, tmp_path: Path) -> None:
    """Extra modules are prepared before the accelerator state loads, and see the checkpoint being resumed."""
    TransformerTrainer(_config(instanovo_config, tmp_path)).save_model()
    _RecordingTrainer.calls = []

    _RecordingTrainer(
        _config(
            instanovo_config,
            tmp_path,
            resume_checkpoint_path=str(tmp_path / "model_latest.ckpt"),
            resume_accelerator_state=str(tmp_path),
        )
    )

    assert _RecordingTrainer.calls[0].startswith("load_checkpoint_state:")
    assert "state_dict" in _RecordingTrainer.calls[0]
    assert _RecordingTrainer.calls[1:] == ["prepare_extra_modules", "load_accelerator_state"]


def _cli_commands(**env: str) -> list[str]:
    script = (
        "from instanovo.cli import combined_cli; "
        "print(*sorted(group.name for group in combined_cli.registered_groups if isinstance(group.name, str)))"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, env={**os.environ, **env})
    return result.stdout.split()


def test_disabling_cli_plugins_keeps_only_the_built_in_commands() -> None:
    """INSTANOVO_DISABLE_CLI_PLUGINS=1 leaves out the commands that optional extensions register."""
    with_plugins = _cli_commands(INSTANOVO_DISABLE_CLI_PLUGINS="0")
    without_plugins = _cli_commands(INSTANOVO_DISABLE_CLI_PLUGINS="1")

    assert {"transformer", "diffusion"} <= set(without_plugins)
    assert set(without_plugins) <= set(with_plugins)
    if importlib.util.find_spec("instanovo._cli_plugins") is not None:
        assert set(with_plugins) - set(without_plugins)

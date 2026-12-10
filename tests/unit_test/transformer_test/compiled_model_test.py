import copy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
from omegaconf import DictConfig, open_dict

from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus
from instanovo.transformer.model import InstaNovo
from instanovo.transformer.train import TransformerTrainer

# The trainer compiles the model only when a GPU is available, so on a CPU both cases are the same.
COMPILE_MODEL = [
    pytest.param(False, id="eager"),
    pytest.param(True, id="compiled", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="the trainer compiles only on a GPU")),
]


def _build_trainer(config: DictConfig, tmp_path: Path, compile_model: bool, **overrides: Any) -> TransformerTrainer:
    """Build a trainer for tests that never call train(), only train() closes the MLflow run, so MLflow is off."""
    config = copy.deepcopy(config)
    with open_dict(config):
        config["mlflow_enabled"] = False
        config["compile_model"] = compile_model
        config["model_save_folder_path"] = str(tmp_path)
        config.update(overrides)
    return TransformerTrainer(config)


@pytest.mark.parametrize("compile_model", COMPILE_MODEL)
@patch("instanovo.common.trainer.S3FileHandler._aichor_enabled", return_value=False)
def test_saved_checkpoint_loads_for_inference_and_resume(_: object, instanovo_config: DictConfig, tmp_path: Path, compile_model: bool) -> None:
    """`save_model` writes the plain model's keys, so `InstaNovo.load` and a resumed trainer both get the weights."""
    trainer = _build_trainer(instanovo_config, tmp_path, compile_model)
    assert isinstance(trainer.model, torch._dynamo.eval_frame.OptimizedModule) == compile_model
    with torch.no_grad():
        trainer.unwrapped_model.head.weight.fill_(1.2345)
    trainer.save_model()
    checkpoint_path = tmp_path / "model_latest.ckpt"

    saved_keys = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"].keys()
    assert not any(key.startswith("_orig_mod.") for key in saved_keys)

    model, _ = InstaNovo.load(str(checkpoint_path))
    assert torch.all(model.head.weight == 1.2345)

    resumed = _build_trainer(instanovo_config, tmp_path, compile_model, resume_checkpoint_path=str(checkpoint_path))
    assert torch.all(resumed.unwrapped_model.head.weight == 1.2345)


@pytest.mark.parametrize("compile_model", COMPILE_MODEL)
@patch("instanovo.common.trainer.S3FileHandler._aichor_enabled", return_value=False)
def test_checkpoint_with_compiled_keys_loads_for_inference_and_resume(
    _: object, instanovo_config: DictConfig, tmp_path: Path, compile_model: bool
) -> None:
    """Checkpoints already saved from a compiled model, with `_orig_mod.` keys, still load."""
    trainer = _build_trainer(instanovo_config, tmp_path, compile_model=False)
    with torch.no_grad():
        trainer.unwrapped_model.head.weight.fill_(1.2345)
    trainer.save_model()
    checkpoint = torch.load(tmp_path / "model_latest.ckpt", map_location="cpu", weights_only=False)
    checkpoint["state_dict"] = {f"_orig_mod.{key}": value for key, value in checkpoint["state_dict"].items()}
    checkpoint_path = tmp_path / "compiled_keys.ckpt"
    torch.save(checkpoint, checkpoint_path)

    model, _ = InstaNovo.load(str(checkpoint_path))
    assert torch.all(model.head.weight == 1.2345)

    resumed = _build_trainer(instanovo_config, tmp_path, compile_model, resume_checkpoint_path=str(checkpoint_path))
    assert torch.all(resumed.unwrapped_model.head.weight == 1.2345)


def test_diffusion_checkpoint_with_compiled_keys_loads(instanovoplus_checkpoint: str, tmp_path: Path) -> None:
    """InstaNovo+ checkpoints saved from a compiled model, with `_orig_mod.` keys, still load."""
    checkpoint = torch.load(instanovoplus_checkpoint, map_location="cpu", weights_only=False)
    checkpoint["state_dict"] = {f"_orig_mod.{key}": value for key, value in checkpoint["state_dict"].items()}
    checkpoint_path = tmp_path / "compiled_keys.ckpt"
    torch.save(checkpoint, checkpoint_path)
    expected, _ = InstaNovoPlus.load(instanovoplus_checkpoint)

    model, _ = InstaNovoPlus.load(str(checkpoint_path))

    for (name, value), (_, expected_value) in zip(model.state_dict().items(), expected.state_dict().items(), strict=True):
        assert torch.equal(value, expected_value), name


@pytest.mark.parametrize("compile_model", COMPILE_MODEL)
def test_finetune_schedule_matches_parameter_names(instanovo_config: DictConfig, tmp_path: Path, compile_model: bool) -> None:
    """The unfreeze schedule's patterns name the plain model's parameters, so they must match with or without compile."""
    finetune = {
        "unfreeze_format": "start_step",
        "verbose": False,
        "unfreeze_schedule": [
            {"start_step": 0, "params": ["head.weight", "head.bias"]},
            {"start_step": 1000, "params": ["*"]},
        ],
    }
    trainer = _build_trainer(instanovo_config, tmp_path, compile_model, finetune=finetune)

    trainable = {name for name, param in trainer.unwrapped_model.named_parameters() if param.requires_grad}

    assert trainable == {"head.weight", "head.bias"}

import builtins
import copy
import pickle
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from omegaconf import DictConfig, open_dict

from instanovo.transformer.train import TransformerTrainer

# The trainer compiles the model only when a GPU is available, so on a CPU both cases are the same.
COMPILE_MODEL = [
    pytest.param(False, id="eager"),
    pytest.param(True, id="compiled", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="the trainer compiles only on a GPU")),
]


def _build_trainer(config: DictConfig, tmp_path: Path, compile_model: bool, resume_from: Path | None = None) -> TransformerTrainer:
    """Build a trainer for tests that never call train(), only train() closes the MLflow run, so MLflow is off."""
    config = copy.deepcopy(config)
    with open_dict(config):
        config["mlflow_enabled"] = False
        config["compile_model"] = compile_model
        config["model_save_folder_path"] = str(tmp_path)
        config["resume_checkpoint_path"] = None if resume_from is None else str(resume_from)
    return TransformerTrainer(config)


class _RunsCodeWhenUnpickled:
    """Unpickling this calls `exec`, as a malicious checkpoint would."""

    def __reduce__(self) -> tuple:
        return (exec, ("import builtins; builtins.RESUME_PAYLOAD_RAN = True",))


@pytest.mark.parametrize("compile_model", COMPILE_MODEL)
@patch("instanovo.common.trainer.S3FileHandler._aichor_enabled", return_value=False)
def test_load_model_state_resumes_from_a_saved_checkpoint(_: object, instanovo_config: DictConfig, tmp_path: Path, compile_model: bool) -> None:
    """A checkpoint written by `save_model` loads back with the weights-only unpickler."""
    trainer = _build_trainer(instanovo_config, tmp_path, compile_model)
    with torch.no_grad():
        trainer.unwrapped_model.head.weight.fill_(1.2345)
    trainer.save_model()

    resumed = _build_trainer(instanovo_config, tmp_path, compile_model, resume_from=tmp_path / "model_latest.ckpt")

    assert torch.all(resumed.unwrapped_model.head.weight == 1.2345)


@pytest.mark.parametrize("compile_model", COMPILE_MODEL)
def test_load_model_state_does_not_run_code_from_the_checkpoint(instanovo_config: DictConfig, tmp_path: Path, compile_model: bool) -> None:
    """A checkpoint that would run code when unpickled is rejected before the code runs."""
    checkpoint_path = tmp_path / "malicious.ckpt"
    torch.save({"state_dict": {}, "payload": _RunsCodeWhenUnpickled()}, checkpoint_path)

    with pytest.raises(pickle.UnpicklingError):
        _build_trainer(instanovo_config, tmp_path, compile_model, resume_from=checkpoint_path)

    assert not getattr(builtins, "RESUME_PAYLOAD_RAN", False)

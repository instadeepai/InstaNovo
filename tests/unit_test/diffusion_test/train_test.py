import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import yaml
from omegaconf import DictConfig, open_dict
from torch import nn

from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus
from instanovo.diffusion.train import DiffusionTrainer
from instanovo.utils.device_handler import check_device
from instanovo.utils.residues import ResidueSet
from instanovo.utils.s3 import S3FileHandler

CONFIG_DIR = Path(__file__).parents[3] / "instanovo" / "configs"


@patch("instanovo.diffusion.train.DiffusionTrainer.train", autospec=True)
def test_main(mock_train: Any, instanovoplus_config: DictConfig) -> None:
    """Test the main function call of train."""
    temp_config = copy.deepcopy(instanovoplus_config)
    check_device(config=temp_config)
    trainer = DiffusionTrainer(temp_config)
    try:
        trainer.train()
    finally:
        # train() is mocked, so its own tracker.close() never runs.
        if trainer.tracker is not None:
            trainer.tracker.close()
    mock_train.assert_called_once()


def test_trainer_and_model_save_the_same_checkpoint(instanovoplus_config: DictConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The trainer's checkpoint and `InstaNovoPlus.save` hold the same model, and `load` reads both."""
    monkeypatch.setattr(S3FileHandler, "_aichor_enabled", staticmethod(lambda: False))
    config = copy.deepcopy(instanovoplus_config)
    config["model_save_folder_path"] = str(tmp_path / "trainer")
    config["compile_model"] = False
    check_device(config=config)
    trainer = DiffusionTrainer(config)
    try:
        trainer.save_model()
    finally:
        if trainer.tracker is not None:
            trainer.tracker.close()
    trainer.unwrapped_model.save(str(tmp_path), "model.ckpt")

    from_trainer = torch.load(tmp_path / "trainer" / "model_latest.ckpt", map_location="cpu", weights_only=False)
    from_model = torch.load(tmp_path / "model.ckpt", map_location="cpu", weights_only=False)
    # The trainer also stores what only training knows: its position and the training data's residue counts.
    assert from_trainer.keys() - {"epoch", "global_step", "train_residue_counts"} == from_model.keys()
    for key in ("diffusion_schedule", "config", "residues"):
        assert from_trainer[key] == from_model[key], key
    for name, value in from_model["state_dict"].items():
        assert torch.equal(from_trainer["state_dict"][name], value), name
    InstaNovoPlus.load(str(tmp_path / "trainer" / "model_latest.ckpt"))
    InstaNovoPlus.load(str(tmp_path / "model.ckpt"))


@pytest.mark.parametrize("residues", ["v1.2.0", "v1.3.0"])
def test_vocab_size_is_computed_from_the_residue_set(instanovoplus_config: DictConfig, residues: str) -> None:
    """The residue embedding and output head get one row per token of the residue set, special tokens included."""
    config = copy.deepcopy(instanovoplus_config)
    masses = yaml.safe_load((CONFIG_DIR / "residues" / f"{residues}.yaml").read_text())["residues"]
    trainer = SimpleNamespace(config=config, residue_set=ResidueSet(residue_masses=masses))
    model = DiffusionTrainer.setup_model(cast(DiffusionTrainer, trainer))
    tokens = len(masses) + 3
    assert config.model.vocab_size == tokens
    assert cast(nn.Embedding, model.get_submodule("transition_model.char_embedding")).num_embeddings == tokens
    assert cast(nn.Linear, cast(nn.Sequential, model.get_submodule("transition_model.head"))[-1]).out_features == tokens


def test_a_vocab_size_that_disagrees_with_the_residue_set_stops_training(instanovoplus_config: DictConfig) -> None:
    """A model.vocab_size set by hand that differs from the residue set stops training before the model is built."""
    temp_config = copy.deepcopy(instanovoplus_config)
    check_device(config=temp_config)
    with open_dict(temp_config.model):
        temp_config.model.vocab_size = len(temp_config.residues.residues)  # missing the 3 special tokens
    with pytest.raises(ValueError, match="computed from the residue set"):
        DiffusionTrainer(temp_config)

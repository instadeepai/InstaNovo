from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import cast

import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus
from instanovo.inference.diffusion import DiffusionDecoder
from instanovo.transformer.model import IncompleteCheckpointError
from instanovo.utils.s3 import S3FileHandler

S3_ENV = ("AICHOR_EXPERIMENT_ID", "AICHOR_OUTPUT_PATH", "AWS_ENDPOINT_URL", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")


@pytest.fixture
def no_s3(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run outside AIchor, with no S3 endpoint."""
    for name in S3_ENV:
        monkeypatch.delenv(name, raising=False)


def assert_same_model(loaded: InstaNovoPlus, config: DictConfig, model: InstaNovoPlus) -> None:
    """Check that `loaded` has the weights, residues and config of `model`."""
    expected = model.state_dict()
    actual = loaded.state_dict()
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert torch.equal(actual[key].cpu(), value.cpu()), key
    assert dict(loaded.residue_set.residue_masses) == dict(model.residue_set.residue_masses)
    assert OmegaConf.to_container(config) == OmegaConf.to_container(model.config)


def test_load_rejects_the_removed_conv_peak_encoder(instanovoplus_checkpoint: str) -> None:
    """A checkpoint config that enables the convolutional peak encoder fails to load instead of loading without it."""
    with pytest.raises(ValueError, match="convolutional peak encoder"):
        InstaNovoPlus.load(instanovoplus_checkpoint, override_config={"conv_peak_encoder": True})


@pytest.mark.usefixtures("no_s3")
@pytest.mark.parametrize("use_temp_dir", [False, True])
def test_save_round_trips_through_load(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder], tmp_path: Path, use_temp_dir: bool
) -> None:
    """A saved model loads back with the same weights, residues and config, with or without a temporary directory."""
    model, _, _ = instanovoplus_model
    temp_dir = tmp_path / "temp" if use_temp_dir else None

    model.save(str(tmp_path / "out"), "instanovoplus.ckpt", temp_dir=str(temp_dir) if temp_dir else None)

    destination = tmp_path / "out" / "instanovoplus.ckpt"
    assert destination.is_file()
    if temp_dir is not None:
        assert not any(temp_dir.iterdir())
    loaded, config = InstaNovoPlus.load(str(destination))
    assert_same_model(loaded, config, model)


@pytest.mark.usefixtures("no_s3")
def test_save_refuses_to_overwrite_unless_asked(instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder], tmp_path: Path) -> None:
    """An existing destination is kept unless `overwrite` is set."""
    model, _, _ = instanovoplus_model
    destination = tmp_path / "instanovoplus.ckpt"
    destination.write_text("existing")

    with pytest.raises(FileExistsError):
        model.save(str(tmp_path), destination.name, temp_dir=str(tmp_path / "temp"))
    assert destination.read_text() == "existing"

    model.save(str(tmp_path), destination.name, overwrite=True)
    loaded, config = InstaNovoPlus.load(str(destination))
    assert_same_model(loaded, config, model)


@pytest.mark.skipif(sys.platform == "win32", reason="AIchor runs on Linux, and the S3 keys are built with the local path separator")
def test_save_uploads_under_aichor(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under AIchor with a temporary directory, the checkpoint is uploaded to the output bucket and not kept locally."""
    model, _, _ = instanovoplus_model
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AICHOR_EXPERIMENT_ID", "experiment")
    monkeypatch.setenv("AICHOR_OUTPUT_PATH", "s3://bucket/output")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://localhost")
    monkeypatch.setattr(S3FileHandler, "_create_s3fs", staticmethod(lambda *args, **kwargs: None))
    uploads: dict[str, Path] = {}

    def fake_upload(self: S3FileHandler, local_path: str, s3_path: str) -> None:
        uploads[s3_path] = tmp_path / "uploaded.ckpt"
        shutil.copy(local_path, uploads[s3_path])

    monkeypatch.setattr(S3FileHandler, "upload", fake_upload)

    model.save("checkpoints", "instanovoplus.ckpt", temp_dir=str(tmp_path / "temp"))

    assert list(uploads) == ["s3://bucket/output/checkpoints/instanovoplus.ckpt"]
    assert not Path("checkpoints/instanovoplus.ckpt").exists()
    loaded, config = InstaNovoPlus.load(str(uploads["s3://bucket/output/checkpoints/instanovoplus.ckpt"]))
    assert_same_model(loaded, config, model)


def test_a_complete_checkpoint_loads_without_dropped_keys(instanovoplus_checkpoint: str) -> None:
    """The test checkpoint supplies every parameter and buffer, and nothing else."""
    model, _ = InstaNovoPlus.load(instanovoplus_checkpoint)

    assert model.missing_state_keys == set()
    assert model.unexpected_state_keys == set()


def test_a_checkpoint_without_its_head_is_refused_unless_not_strict(instanovoplus_checkpoint: str, tmp_path: Path) -> None:
    """A dropped head key fails the load, naming it, with `strict=False` the model loads and records it."""
    checkpoint = torch.load(instanovoplus_checkpoint, map_location="cpu", weights_only=False)
    del checkpoint["state_dict"]["transition_model.head.1.bias"]
    path = tmp_path / "no_head_bias.ckpt"
    torch.save(checkpoint, path)

    with pytest.raises(IncompleteCheckpointError, match="transition_model.head.1.bias"):
        InstaNovoPlus.load(str(path))

    model, _ = InstaNovoPlus.load(str(path), strict=False)
    assert model.missing_state_keys == {"transition_model.head.1.bias"}
    assert model.unexpected_state_keys == set()


def test_load_reads_legacy_tolerance_keys_under_their_current_names(instanovoplus_checkpoint: str) -> None:
    """The test checkpoint stores `precursor_mass_tol` and `remove_precursor_tol`; loading renames them."""
    _, config = InstaNovoPlus.load(instanovoplus_checkpoint)
    assert config["precursor_tolerance_ppm"] == 50
    assert config["remove_precursor_tol_da"] == 2.0
    assert "precursor_mass_tol" not in config
    assert "remove_precursor_tol" not in config


def test_load_reads_legacy_size_keys_under_the_transformer_names(instanovoplus_checkpoint: str) -> None:
    """The test checkpoint stores `dim`, `nheads` and `layers`, loading names them as the transformer does.

    It has no `encoder_layers`, so `layers` sets both depths, and the model it builds keeps their sizes.
    """
    model, config = InstaNovoPlus.load(instanovoplus_checkpoint)
    assert (config["dim_model"], config["n_head"], config["decoder_layers"], config["encoder_layers"]) == (320, 20, 6, 6)
    for legacy_key in ("dim", "nheads", "layers"):
        assert legacy_key not in config
    assert len(cast(nn.ModuleList, model.get_submodule("transition_model.layers"))) == 6
    assert cast(nn.Embedding, model.get_submodule("transition_model.charge_encoder")).embedding_dim == 320

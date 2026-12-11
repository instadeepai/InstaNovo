"""Resuming a trainer from its accelerator state, and choosing the best checkpoint."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from omegaconf import DictConfig

from instanovo.transformer.train import TransformerTrainer
from instanovo.utils.s3 import S3FileHandler


def _trainer(**config: Any) -> Any:
    """A trainer with only the config, a mock accelerator and a mock S3 handler."""
    trainer = object.__new__(TransformerTrainer)
    trainer.config = DictConfig(config)
    trainer.accelerator = MagicMock()
    trainer.accelerator.is_main_process = True
    trainer._s3 = MagicMock(spec=S3FileHandler)
    trainer._s3.temp_dir = MagicMock()
    trainer.best_checkpoint_metric = None
    return trainer


@pytest.mark.parametrize(
    ("mode", "metrics", "expected"),
    [
        ("min", [0.5, 0.6, 0.4, 0.4], [True, False, True, True]),
        ("max", [0.5, 0.4, 0.6, 0.6], [True, False, True, True]),
    ],
)
def test_check_if_best_checkpoint(mode: str, metrics: list[float], expected: list[bool]) -> None:
    """A metric at least as good as the best so far marks the best checkpoint, in either mode."""
    trainer = _trainer(checkpoint_metric="valid/loss", checkpoint_metric_mode=mode)

    found = []
    for metric in metrics:
        trainer.last_validation_metric = metric
        found.append(trainer.check_if_best_checkpoint())

    assert found == expected
    assert trainer.best_checkpoint_metric == metrics[-1]


def test_no_checkpoint_metric_means_no_best_checkpoint() -> None:
    """Without a checkpoint metric no checkpoint is the best."""
    trainer = _trainer(checkpoint_metric=None)
    trainer.last_validation_metric = 0.1

    assert not trainer.check_if_best_checkpoint()


def test_an_unknown_checkpoint_metric_mode_is_rejected() -> None:
    """A checkpoint metric mode other than min or max is rejected."""
    trainer = _trainer(checkpoint_metric="valid/loss", checkpoint_metric_mode="median")
    trainer.best_checkpoint_metric = 0.5
    trainer.last_validation_metric = 0.4

    with pytest.raises(ValueError, match="Unknown checkpoint metric mode: median"):
        trainer.check_if_best_checkpoint()


def test_no_accelerator_state_to_resume() -> None:
    """Without `resume_accelerator_state`, nothing is loaded."""
    trainer = _trainer(resume_accelerator_state=None)

    trainer.load_accelerator_state()

    trainer.accelerator.load_state.assert_not_called()


def test_accelerator_state_must_be_a_directory(tmp_path: Path) -> None:
    """A local accelerator state must be a directory."""
    state = tmp_path / "model.ckpt"
    state.write_text("not a directory")
    trainer = _trainer(resume_accelerator_state=str(state))

    with pytest.raises(ValueError, match="should be a directory"):
        trainer.load_accelerator_state()


@patch("instanovo.common.trainer.S3FileHandler._aichor_enabled", return_value=False)
def test_accelerator_state_resumes_from_a_local_directory(mock_aichor_enabled: Any, tmp_path: Path) -> None:
    """A local accelerator state directory is loaded as it is."""
    trainer = _trainer(resume_accelerator_state=str(tmp_path))

    trainer.load_accelerator_state()

    trainer.accelerator.load_state.assert_called_once_with(str(tmp_path))


@patch("instanovo.common.trainer.broadcast_object_list", side_effect=lambda objects: objects)
@patch("instanovo.common.trainer.S3FileHandler._aichor_enabled", return_value=True)
def test_accelerator_state_resumes_from_s3_on_aichor(mock_aichor_enabled: Any, mock_broadcast: Any, tmp_path: Path) -> None:
    """On AIchor, the state's files are downloaded from S3, skipping folders, and loaded."""
    trainer = _trainer(resume_accelerator_state="s3://bucket/run/accelerator_state/latest")
    trainer._s3.temp_dir.name = str(tmp_path)
    trainer._s3.listdir.return_value = [
        "bucket/run/accelerator_state/latest/model.safetensors",
        "bucket/run/accelerator_state/latest/optimizer.bin",
        "bucket/run/accelerator_state/latest/sub/",
    ]

    trainer.load_accelerator_state()

    local_path = os.path.join(str(tmp_path), "accelerator_state")
    assert os.path.isdir(local_path)
    trainer._s3.listdir.assert_called_once_with("s3://bucket/run/accelerator_state/latest")
    assert [c.args for c in trainer._s3.download.call_args_list] == [
        ("s3://bucket/run/accelerator_state/latest/model.safetensors", os.path.join(local_path, "model.safetensors")),
        ("s3://bucket/run/accelerator_state/latest/optimizer.bin", os.path.join(local_path, "optimizer.bin")),
    ]
    trainer.accelerator.load_state.assert_called_once_with(local_path)


@patch("instanovo.common.trainer.S3FileHandler._aichor_enabled", return_value=False)
def test_saving_every_interval_keeps_each_accelerator_state(mock_aichor_enabled: Any, tmp_path: Path) -> None:
    """With `keep_accelerator_every_interval`, each state is saved under its epoch and step."""
    trainer = _trainer(model_save_folder_path=str(tmp_path), keep_accelerator_every_interval=True, mlflow_log_checkpoints=False)
    trainer._training_state = MagicMock(epoch=1, global_step=9)
    trainer.tracker = None

    trainer.save_accelerator_state()

    expected = os.path.join(str(tmp_path), "accelerator_state", "epoch_1_step_10")
    assert os.path.isdir(expected)
    trainer.accelerator.save_state.assert_called_once_with(expected)


@patch("instanovo.common.trainer.S3FileHandler.convert_to_s3_output", side_effect=lambda path: f"s3://bucket/{path}")
@patch("instanovo.common.trainer.S3FileHandler._aichor_enabled", return_value=True)
def test_accelerator_state_is_uploaded_on_aichor(mock_aichor_enabled: Any, mock_convert: Any, tmp_path: Path) -> None:
    """On AIchor, the latest and best accelerator states are uploaded to S3."""
    trainer = _trainer(model_save_folder_path=str(tmp_path), mlflow_log_checkpoints=False, keep_accelerator_every_interval=False)
    trainer._training_state = MagicMock(epoch=0, global_step=0)
    trainer.tracker = None

    def save_state(checkpoint_path: str) -> None:
        Path(checkpoint_path, "optimizer.bin").write_text("state")

    trainer.accelerator.save_state.side_effect = save_state

    trainer.save_accelerator_state(is_best_checkpoint=True)

    latest = os.path.join(str(tmp_path), "accelerator_state", "latest", "optimizer.bin")
    best = os.path.join(str(tmp_path), "accelerator_state", "best", "optimizer.bin")
    assert Path(best).read_text() == "state"
    assert [c.args for c in trainer._s3.upload.call_args_list] == [(latest, f"s3://bucket/{latest}"), (latest, f"s3://bucket/{best}")]


def _saving_trainer(folder: Path, keep: bool) -> Any:
    """A trainer whose mock accelerator writes one file per saved state, with a working S3 connection."""
    trainer = _trainer(model_save_folder_path=str(folder), keep_accelerator_every_interval=keep, mlflow_log_checkpoints=False)
    trainer.accelerator.save_state.side_effect = lambda path: Path(path, "model.safetensors").write_text("weights")
    trainer._s3.s3 = MagicMock()
    trainer.tracker = None
    trainer._training_state = MagicMock(epoch=0, global_step=99)
    return trainer


@pytest.mark.parametrize(("keep", "aichor", "left"), [(True, True, False), (True, False, True), (False, True, True)])
def test_an_uploaded_interval_state_leaves_local_disk(tmp_path: Path, keep: bool, aichor: bool, left: bool) -> None:
    """On AIchor a state saved under its step's name is uploaded, then deleted locally. The `latest` state stays."""
    trainer = _saving_trainer(tmp_path, keep)

    with (
        patch.object(S3FileHandler, "_aichor_enabled", return_value=aichor),
        patch.object(S3FileHandler, "convert_to_s3_output", side_effect=lambda path: f"s3://bucket/{path}"),
    ):
        trainer.save_accelerator_state()

    folder = tmp_path / "accelerator_state" / ("epoch_0_step_100" if keep else "latest")
    assert folder.is_dir() == left
    assert trainer._s3.upload.called == aichor
    trainer.accelerator.wait_for_everyone.assert_called_once()


def test_nothing_is_deleted_without_an_s3_connection(tmp_path: Path) -> None:
    """Without an S3 connection nothing was uploaded, so the local checkpoint stays."""
    checkpoint = tmp_path / "model_epoch_00_step_100.ckpt"
    checkpoint.write_text("weights")
    trainer = _trainer()
    trainer._s3.s3 = None

    with patch.object(S3FileHandler, "_aichor_enabled", return_value=True):
        trainer.remove_uploaded_copy(str(checkpoint))

    assert checkpoint.is_file()


def test_an_uploaded_checkpoint_file_is_deleted(tmp_path: Path) -> None:
    """On AIchor with an S3 connection, an uploaded checkpoint file is deleted, and a missing one is ignored."""
    checkpoint = tmp_path / "model_epoch_00_step_100.ckpt"
    checkpoint.write_text("weights")
    trainer = _trainer()
    trainer._s3.s3 = MagicMock()

    with patch.object(S3FileHandler, "_aichor_enabled", return_value=True):
        trainer.remove_uploaded_copy(str(checkpoint))
        trainer.remove_uploaded_copy(str(tmp_path / "model_epoch_00_step_100_ema.ckpt"))

    assert not checkpoint.exists()

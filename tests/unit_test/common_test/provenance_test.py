from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import polars as pl
import pytest
import torch
from omegaconf import DictConfig, OmegaConf, open_dict

import instanovo.common.provenance as provenance
import instanovo.utils.git_utils as git_utils
from instanovo.common.provenance import (
    PARAM_VALUE_MAX_LENGTH,
    DataCheckCounts,
    checkpoint_params,
    code_params,
    file_sha256,
    log_provenance,
)
from instanovo.common.tracking import MLFlowTracker
from instanovo.constants import ANNOTATED_COLUMN
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.device_handler import check_device
from instanovo.utils.residues import ResidueSet, residue_set_fingerprint
from tests.residue_masses import residue_masses

ENVIRONMENT = {"env.gpu_type", "env.gpu_count", "env.torch_version", "env.cuda_version", "env.num_processes", "env.mixed_precision"}
MODEL = {"model.num_parameters", "model.vocab_size", "model.residue_set_sha256"}
CHECKS = {"c_terminal_modification", "ambiguous_residue", "unsupported_residue", "charge_out_of_range"}


def _logged(tracker: MagicMock) -> dict[str, str]:
    """Every parameter the stand-in tracker was given through `log_params`, failing on a key given twice."""
    params: dict[str, str] = {}
    for call in tracker.log_params.call_args_list:
        for key, value in call.args[0].items():
            assert key not in params, f"{key} was logged twice"
            params[key] = value
    return params


def test_file_sha256_streams_and_hashes_each_file_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The digest is the file's SHA-256, read in chunks smaller than the file, and a second call reads nothing."""
    path = tmp_path / "model.ckpt"
    content = bytes(range(256)) * 100
    path.write_bytes(content)
    monkeypatch.setattr(provenance, "HASH_CHUNK_SIZE", 1000)
    provenance._sha256.cache_clear()

    assert file_sha256(path) == hashlib.sha256(content).hexdigest()
    with patch("builtins.open", side_effect=AssertionError("the file was read again")):
        assert file_sha256(str(path)) == hashlib.sha256(content).hexdigest()


def test_file_sha256_of_a_directory_covers_each_file(tmp_path: Path) -> None:
    """A checkpoint directory's digest changes when any file in it does."""
    (tmp_path / "config.yaml").write_text("a: 1\n")
    (tmp_path / "transition_model.ckpt").write_bytes(b"weights")
    before = file_sha256(tmp_path)

    (tmp_path / "transition_model.ckpt").write_bytes(b"other weights")

    assert file_sha256(tmp_path) != before


def test_checkpoint_params(tmp_path: Path) -> None:
    """A checkpoint is identified by its SHA-256, its residue set's fingerprint and, when loaded by ID, its model ID."""
    path = tmp_path / "model.ckpt"
    path.write_bytes(b"weights")
    residues = residue_masses("G", "A")

    params = checkpoint_params("transformer", path, residues, "instanovo-v1.2.0")

    assert params == {
        "checkpoint.transformer.sha256": hashlib.sha256(b"weights").hexdigest(),
        "checkpoint.transformer.residue_set_sha256": residue_set_fingerprint(residues),
        "checkpoint.transformer.model_id": "instanovo-v1.2.0",
    }
    assert "checkpoint.transformer.model_id" not in checkpoint_params("transformer", path, residues)


@pytest.mark.parametrize(("dirty", "expected"), [(True, {"git.dirty": "true"}), (False, {"git.dirty": "false"}), (None, {})])
def test_code_params(dirty: bool | None, expected: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """The dirty flag is logged only when the code runs from a Git checkout."""
    monkeypatch.setattr(provenance, "is_git_tree_dirty", lambda: dirty)

    assert code_params() == expected


def test_installed_package_has_no_dirty_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """An installed package lies in a repository that isn't InstaNovo's, if any, so it reports none."""
    monkeypatch.setattr(git_utils, "__file__", "/project/.venv/lib/python3.13/site-packages/instanovo/utils/git_utils.py")

    assert git_utils.is_git_tree_dirty() is None


def test_log_provenance_logs_each_key_once() -> None:
    """A key logged again is skipped, and one logged again with another value keeps its first value."""
    tracker = MagicMock(spec=MLFlowTracker)

    log_provenance(tracker, {"model.vocab_size": 30, "env.gpu_count": "1"})
    log_provenance(tracker, {"model.vocab_size": "30", "env.gpu_count": "2", "git.dirty": "false"})

    assert _logged(tracker) == {"model.vocab_size": "30", "env.gpu_count": "1", "git.dirty": "false"}


def test_log_provenance_truncates_long_values() -> None:
    """A value longer than every MLflow server accepts is cut to the limit."""
    tracker = MagicMock(spec=MLFlowTracker)

    log_provenance(tracker, {"env.gpu_type": "x" * (PARAM_VALUE_MAX_LENGTH + 10)})

    assert len(_logged(tracker)["env.gpu_type"]) == PARAM_VALUE_MAX_LENGTH


def test_data_check_counts_names() -> None:
    """Rows read and dropped are named by split and check."""
    checks = DataCheckCounts()
    checks.read("training", 10)
    checks.dropped("training", "charge_out_of_range", 2)
    checks.mismatched_precursor_mass("training", 1)

    assert checks.params() == {
        "data.training.rows_read": "10",
        "data.training.dropped.charge_out_of_range": "2",
        "data.training.precursor_mass_mismatches": "1",
    }


@pytest.mark.parametrize("lazy", [False, True])
def test_count_rows(tmp_path: Path, lazy: bool) -> None:
    """Rows are counted on the extension-typed columns, in memory and file by file."""
    df = pl.DataFrame(
        {
            "mz_array": [[100.0, 200.0]] * 4,
            "intensity_array": [[1.0, 2.0]] * 4,
            "precursor_mz": [500.0] * 4,
            "precursor_charge": [2, 0, 7, 2],
            ANNOTATED_COLUMN: ["PEPTIDE", "PEPTIDE", "PEPTIDEK", "ACDE"],
        }
    )
    df.head(2).write_parquet(tmp_path / "a.parquet")
    df.tail(2).write_parquet(tmp_path / "b.parquet")
    sdf = SpectrumDataFrame.load(str(tmp_path / "*.parquet"), lazy=lazy, is_annotated=True, shuffle=False)

    assert sdf.count_rows(pl.col(ANNOTATED_COLUMN).is_in(["PEPTIDE", "ACDE"])) == 3
    assert sdf.count_rows((pl.col("precursor_charge") <= 0) | (pl.col("precursor_charge") > 5)) == 2


def _with_stand_in_tracker(module: str) -> tuple[Any, MagicMock]:
    tracker = MagicMock(spec=MLFlowTracker)
    return patch(f"instanovo.common.{module}.create_tracker", return_value=tracker), tracker


def test_trainer_logs_provenance(instanovo_config: DictConfig, tmp_path: Path) -> None:
    """A training run logs the environment, model, resumed checkpoint, code and data-check parameters once each."""
    from instanovo.transformer.train import TransformerTrainer

    config = copy.deepcopy(instanovo_config)
    check_device(config=config)
    with open_dict(config):
        config["mlflow_enabled"] = False
        config["compile_model"] = False
    trainer = TransformerTrainer(config)
    checkpoint = tmp_path / "model.ckpt"
    residues = dict(trainer.residue_set.residue_masses)
    torch.save(
        {"state_dict": trainer.model.state_dict(), "config": OmegaConf.to_container(config.model, resolve=True), "residues": residues},
        checkpoint,
    )

    with open_dict(config):
        config["mlflow_enabled"] = True
        config["resume_checkpoint_path"] = str(checkpoint)
    # One label is marked as having a C-terminal modification, so that check drops rows.
    mark_c_terminal = patch.object(ResidueSet, "has_c_terminal_modification", staticmethod(lambda tokens: "".join(tokens) == "AAAAAA"))
    patch_tracker, tracker = _with_stand_in_tracker("trainer")
    with patch_tracker, mark_c_terminal:
        TransformerTrainer(config)

    params = _logged(tracker)
    assert ENVIRONMENT | MODEL <= params.keys()
    assert {"git.dirty"} <= params.keys() or provenance.is_git_tree_dirty() is None
    assert params["checkpoint.resume.sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert params["checkpoint.resume.residue_set_sha256"] == residue_set_fingerprint(residues)
    for split in ("training", "validation"):
        assert f"data.{split}.rows_read" in params
        for check in CHECKS | {"misplaced_n_terminal_modification"}:
            assert f"data.{split}.dropped.{check}" in params
    assert int(params["data.training.dropped.c_terminal_modification"]) > 0


def test_predictor_logs_provenance(instanovo_inference_config: DictConfig) -> None:
    """An evaluation run logs the environment, model, checkpoint, code and data-check parameters once each."""
    from instanovo.transformer.predict import TransformerPredictor

    config = copy.deepcopy(instanovo_inference_config)
    check_device(config=config)
    patch_tracker, tracker = _with_stand_in_tracker("predictor")
    with patch_tracker:
        predictor = TransformerPredictor(config)

    params = _logged(tracker)
    assert ENVIRONMENT | MODEL <= params.keys()
    assert params["checkpoint.transformer.sha256"] == hashlib.sha256(Path(config["instanovo_model"]).read_bytes()).hexdigest()
    model_residue_set = cast(ResidueSet, predictor.model.residue_set)
    assert params["checkpoint.transformer.residue_set_sha256"] == residue_set_fingerprint(model_residue_set.residue_masses)
    assert "checkpoint.transformer.model_id" not in params
    assert params["model.vocab_size"] == str(len(model_residue_set))
    assert "data.evaluation.rows_read" in params
    assert {f"data.evaluation.dropped.{check}" for check in CHECKS} <= params.keys()

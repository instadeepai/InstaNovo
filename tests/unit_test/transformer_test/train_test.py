import contextlib
import copy
import os
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, call, patch

import numpy as np
import polars as pl
import pytest
import torch
from omegaconf import DictConfig, OmegaConf, open_dict

import instanovo.common.trainer as trainer_module
from instanovo.common.predictor import AccelerateDeNovoPredictor
from instanovo.common.scheduler import WarmupScheduler
from instanovo.common.trainer import Predictions
from instanovo.common.utils import TrainingState
from instanovo.constants import ANNOTATED_COLUMN
from instanovo.transformer.train import TransformerTrainer
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.device_handler import check_device
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet
from tests.residue_masses import residue_masses


def _train_and_close(trainer: TransformerTrainer) -> None:
    """Call train() and close the tracker: train() is mocked, so its own tracker.close() never runs."""
    try:
        trainer.train()
    finally:
        if trainer.tracker is not None:
            trainer.tracker.close()


@patch("instanovo.transformer.train.TransformerTrainer.train", autospec=True)
def test_train(
    mock_train: Any,
    instanovo_config: DictConfig,
    dir_paths: tuple[str, str],
) -> None:
    """Test the transformer training function with different run configurations."""
    root_dir, _ = dir_paths
    temp_config = copy.deepcopy(instanovo_config)

    # Check training when valid_path = None
    temp_config.dataset["valid_path"] = None
    check_device(config=temp_config)
    _train_and_close(TransformerTrainer(temp_config))
    assert mock_train.call_count == 1

    # Check training when instanovo_model is given
    temp_config["resume_checkpoint_path"] = os.path.join(root_dir, "model.ckpt")
    _train_and_close(TransformerTrainer(temp_config))
    assert mock_train.call_count == 2


def test_warmup_scheduler() -> None:
    """Test linear warmup scheduler."""
    param = torch.nn.Parameter(torch.randn(1, requires_grad=True))
    mock_optimiser = torch.optim.Optimizer(params=[param], defaults={"lr": 0.1})

    ws = WarmupScheduler(optimizer=mock_optimiser, warmup=5)
    assert ws.warmup == 5
    assert ws.get_lr() == [0.0]
    assert ws.get_lr_factor(epoch=1) == 0.2


def _make_training_state(epoch: int, global_step: int) -> TrainingState:
    state = TrainingState()
    state._epoch = epoch
    state._global_step = global_step
    return state


def _make_trainer(tmp_path: Path, mlflow_log_checkpoints: bool = True) -> TransformerTrainer:
    trainer = object.__new__(TransformerTrainer)
    trainer.config = DictConfig(
        {
            "model": {"dim_model": 4},
            "model_save_folder_path": str(tmp_path),
            "keep_model_every_interval": False,
            "keep_accelerator_every_interval": False,
            "mlflow_log_checkpoints": mlflow_log_checkpoints,
            "mlflow_register_model": False,
            "run_name": "test_run",
            "num_sanity_val_steps": 0,
            "validate_before_training": False,
            "mlflow_eval_log_artifacts": True,
        }
    )
    trainer.accelerator = MagicMock()
    trainer.accelerator.is_main_process = True
    trainer.accelerator.unwrap_model.side_effect = lambda model, **kwargs: model
    trainer.model = torch.nn.Linear(2, 2)
    trainer.residue_set = MagicMock()
    trainer.residue_set.residue_masses = {"A": 71.03711}
    trainer._training_state = _make_training_state(epoch=2, global_step=4)
    trainer.tracker = MagicMock()
    trainer._s3 = MagicMock()
    trainer.last_calibration = trainer.best_calibration = None
    trainer.last_precision_coverage = trainer.best_precision_coverage = None
    trainer.substitutions = trainer.best_substitutions = None
    trainer.recall_vs_training = trainer.best_recall_vs_training = None
    return trainer


@patch("instanovo.transformer.train.S3FileHandler._aichor_enabled", return_value=False)
def test_save_model_logs_mlflow_checkpoint_artifacts(mock_aichor_enabled: Any, tmp_path: Path) -> None:
    """Checkpoint files are logged to MLflow when enabled."""
    trainer = _make_trainer(tmp_path, mlflow_log_checkpoints=True)

    trainer.save_model(is_best_checkpoint=True)

    latest_model_path = os.path.join(str(tmp_path), "model_latest.ckpt")
    best_model_path = os.path.join(str(tmp_path), "model_best.ckpt")
    assert os.path.exists(latest_model_path)
    assert os.path.exists(best_model_path)
    tracker = cast(MagicMock, trainer.tracker)
    tracker.log_artifact.assert_has_calls(
        [
            call(latest_model_path, artifact_path="checkpoints"),
            call(best_model_path, artifact_path="checkpoints"),
        ]
    )


@patch("instanovo.transformer.train.S3FileHandler._aichor_enabled", return_value=False)
def test_save_model_skips_mlflow_checkpoint_artifacts_when_disabled(mock_aichor_enabled: Any, tmp_path: Path) -> None:
    """Checkpoint artifact logging is skipped when the MLflow flag is disabled."""
    trainer = _make_trainer(tmp_path, mlflow_log_checkpoints=False)

    trainer.save_model(is_best_checkpoint=True)

    tracker = cast(MagicMock, trainer.tracker)
    tracker.log_artifact.assert_not_called()


def _make_log_datasets_trainer(tmp_path: Path) -> TransformerTrainer:
    trainer = _make_trainer(tmp_path)
    trainer.config = DictConfig(
        {
            "dataset": {
                "train_path": "s3://bucket/train.parquet",
                "valid_path": "s3://bucket/valid.parquet",
            },
            "run_name": "test_run",
        }
    )
    trainer.train_dataset = MagicMock()
    trainer.valid_dataset = MagicMock()
    return trainer


def test_log_datasets_to_tracker_uses_post_filter_counts(tmp_path: Path) -> None:
    """Tracker payload uses len(self.train_dataset) / len(self.valid_dataset).

    Residue/charge filters in ``load_datasets`` operate on the HF
    datasets, not the SDFs. The tracker payload must reflect that.
    """
    trainer = _make_log_datasets_trainer(tmp_path)
    # SDFs (passed as args) hold pre-filter counts, HF datasets are
    # post-filter / post-subset.
    cast(MagicMock, trainer.train_dataset).__len__.return_value = 80_000
    cast(MagicMock, trainer.valid_dataset).__len__.return_value = 1_000

    trainer._log_datasets_to_tracker(train_size=100_000, valid_size=5_000)

    tracker = cast(MagicMock, trainer.tracker)
    # 80_000 (post-filter HF), NOT 100_000 (pre-filter SDF).
    assert tracker.log_dataset.call_args.kwargs["num_samples"] == 80_000
    # 1_000 (post-filter + post-subset HF), NOT 5_000 (pre-filter SDF).
    assert tracker.log_hf_dataset.call_args.kwargs["num_samples"] == 1_000


def test_log_datasets_to_tracker_falls_back_to_train_size_for_iterable(tmp_path: Path) -> None:
    """Lazy training IterableDataset has no __len__ → fall back to train_size."""
    trainer = _make_log_datasets_trainer(tmp_path)
    cast(MagicMock, trainer.train_dataset).__len__.side_effect = TypeError("IterableDataset has no length")
    cast(MagicMock, trainer.valid_dataset).__len__.return_value = 1_000

    trainer._log_datasets_to_tracker(train_size=100_000, valid_size=5_000)

    tracker = cast(MagicMock, trainer.tracker)
    assert tracker.log_dataset.call_args.kwargs["num_samples"] == 100_000
    assert tracker.log_hf_dataset.call_args.kwargs["num_samples"] == 1_000


def test_log_datasets_to_tracker_falls_back_when_valid_dataset_has_no_len(tmp_path: Path) -> None:
    """A TypeError from valid_dataset.__len__ falls back to valid_size."""
    trainer = _make_log_datasets_trainer(tmp_path)
    cast(MagicMock, trainer.train_dataset).__len__.return_value = 80_000
    cast(MagicMock, trainer.valid_dataset).__len__.side_effect = TypeError("IterableDataset has no length")

    trainer._log_datasets_to_tracker(train_size=100_000, valid_size=5_000)

    tracker = cast(MagicMock, trainer.tracker)
    assert tracker.log_hf_dataset.call_args.kwargs["num_samples"] == 5_000


@patch("instanovo.common.trainer.S3FileHandler._aichor_enabled", return_value=False)
def test_save_accelerator_state_logs_mlflow_checkpoint_artifacts(mock_aichor_enabled: Any, tmp_path: Path) -> None:
    """Accelerator checkpoints are logged to MLflow when enabled."""
    trainer = _make_trainer(tmp_path, mlflow_log_checkpoints=True)

    def _save_state(checkpoint_path: str) -> None:
        os.makedirs(checkpoint_path, exist_ok=True)
        Path(checkpoint_path, "optimizer.bin").write_text("state", encoding="utf-8")

    cast(MagicMock, trainer.accelerator).save_state.side_effect = _save_state

    trainer.save_accelerator_state(is_best_checkpoint=True)

    latest_state_path = os.path.join(str(tmp_path), "accelerator_state", "latest")
    best_state_path = os.path.join(str(tmp_path), "accelerator_state", "best")
    assert os.path.isdir(latest_state_path)
    assert os.path.isdir(best_state_path)
    tracker = cast(MagicMock, trainer.tracker)
    tracker.log_artifact.assert_has_calls(
        [
            call(latest_state_path, artifact_path="checkpoints/accelerator_state/latest"),
            call(best_state_path, artifact_path="checkpoints/accelerator_state/best"),
        ]
    )


@pytest.mark.parametrize("has_best", [True, False])
def test_train_plots_calibration_once_at_the_end(tmp_path: Path, has_best: bool) -> None:
    """The calibration plot is drawn once, from the best checkpoint's validation, or the last one without a best."""
    trainer = _make_trainer(tmp_path)
    trainer.total_steps = trainer.global_step
    last, best = MagicMock(name="last"), MagicMock(name="best")
    trainer.last_calibration = last
    trainer.best_calibration = best if has_best else None

    trainer.train()

    tracker = cast(MagicMock, trainer.tracker)
    tracker.log_calibration_plot.assert_called_once_with(best if has_best else last, prefix="eval")


def _curves(group: str) -> pl.DataFrame:
    """A one-point precision-coverage table for one group."""
    return pl.DataFrame({"group": [group], "level": ["pep"], "threshold": [0.5], "coverage": [1.0], "precision": [0.5], "recall": [0.5]})


@pytest.mark.parametrize("has_best", [True, False])
def test_train_logs_the_precision_coverage_curves_once_at_the_end(tmp_path: Path, has_best: bool) -> None:
    """The curves and their plot are logged once, from the best checkpoint's validation, or the last one without a best."""
    trainer = _make_trainer(tmp_path)
    trainer.total_steps = trainer.global_step
    last, best = _curves("last"), _curves("best")
    trainer.last_precision_coverage = last
    trainer.best_precision_coverage = best if has_best else None

    with patch.object(trainer_module, "plot_precision_coverage") as plot:
        trainer.train()

    tracker = cast(MagicMock, trainer.tracker)
    expected = best if has_best else last
    tracker.log_text.assert_called_once_with(trainer_module.EVAL_PRECISION_COVERAGE_ARTIFACT, expected.write_csv())
    plot.assert_called_once()
    assert plot.call_args.args[0].equals(expected)
    tracker.log_figure.assert_called_once_with("eval_precision_coverage", plot.return_value)


def test_train_leaves_out_the_precision_coverage_curves_without_mlflow_eval_log_artifacts(tmp_path: Path) -> None:
    """`mlflow_eval_log_artifacts: False` leaves out the curve table and plot, as it does the other diagnostics."""
    trainer = _make_trainer(tmp_path)
    trainer.config["mlflow_eval_log_artifacts"] = False
    trainer.total_steps = trainer.global_step
    trainer.last_precision_coverage, trainer.best_precision_coverage = _curves("last"), None

    trainer.train()

    tracker = cast(MagicMock, trainer.tracker)
    tracker.log_text.assert_not_called()
    tracker.log_figure.assert_not_called()


def test_out_of_range_charges_are_counted_in_the_warning(instanovo_config: DictConfig) -> None:
    """The warning says which charges are out of range and on how many rows."""
    config = copy.deepcopy(instanovo_config)
    check_device(config=config)
    counts = {0: 5, 11: 2}

    with (
        patch.object(SpectrumDataFrame, "out_of_range_counts", return_value=counts),
        patch.object(trainer_module.logger, "warning") as warning,
    ):
        trainer = TransformerTrainer(config)
    if trainer.tracker is not None:
        trainer.tracker.close()
    messages = [str(c.args[0]) for c in warning.call_args_list]
    max_charge = config.model["max_charge"]
    assert f"7 training rows have a charge outside 1..{max_charge}: charge 0 on 5, charge 11 on 2. These rows will be dropped." in messages
    assert f"7 validation rows have a charge outside 1..{max_charge}: charge 0 on 5, charge 11 on 2. These rows will be dropped." in messages


# The unit-test data has no misplaced N-terminal modifications, so one real label is marked as having one.
MISPLACED = "AAAAAA"
_mark_misplaced = patch.object(ResidueSet, "has_misplaced_n_terminal_modification", staticmethod(lambda tokens: "".join(tokens) == MISPLACED))


def _with_misplaced_action(instanovo_config: DictConfig, action: str) -> DictConfig:
    config = copy.deepcopy(instanovo_config)
    with open_dict(config):
        config.dataset["misplaced_n_terminal_modifications"] = action
    check_device(config=config)
    return config


def test_labels_with_a_misplaced_n_terminal_modification_are_dropped(instanovo_config: DictConfig) -> None:
    """By default the rows of such labels are dropped, and every other label is kept."""
    with _mark_misplaced:
        trainer = TransformerTrainer(_with_misplaced_action(instanovo_config, "drop"))
        train_ds = trainer.load_datasets().train
    if trainer.tracker is not None:
        trainer.tracker.close()
    sequences = {row[ANNOTATED_COLUMN] for row in train_ds}
    assert MISPLACED not in sequences
    assert "AAAAA" in sequences


def test_labels_with_a_c_terminal_modification_are_dropped(instanovo_config: DictConfig) -> None:
    """Rows whose label ends in a C-terminal modification are dropped, and every other label is kept."""
    mark_c_terminal = patch.object(ResidueSet, "has_c_terminal_modification", staticmethod(lambda tokens: "".join(tokens) == MISPLACED))
    config = copy.deepcopy(instanovo_config)
    check_device(config=config)
    with mark_c_terminal, patch.object(trainer_module.logger, "warning") as warning:
        trainer = TransformerTrainer(config)
        train_ds = trainer.load_datasets().train
    if trainer.tracker is not None:
        trainer.tracker.close()
    sequences = {row[ANNOTATED_COLUMN] for row in train_ds}
    assert MISPLACED not in sequences
    assert "AAAAA" in sequences
    assert any("C-terminal modification" in str(c.args[0]) for c in warning.call_args_list)


def test_labels_with_a_misplaced_n_terminal_modification_can_raise(instanovo_config: DictConfig) -> None:
    """With raise, training refuses to start and names the label."""
    with _mark_misplaced, pytest.raises(ValueError, match=f"N-terminal modification after the first residue, e.g. {MISPLACED}"):
        TransformerTrainer(_with_misplaced_action(instanovo_config, "raise"))


@pytest.mark.parametrize(("first_seed", "second_seed", "same"), [(7, 7, True), (7, 8, False)])
def test_the_config_seed_sets_the_initial_weights(instanovo_config: DictConfig, first_seed: int, second_seed: int, same: bool) -> None:
    """Two trainers with the same seed start from the same weights, different seeds don't."""
    weights = []
    for seed in (first_seed, second_seed):
        config = copy.deepcopy(instanovo_config)
        config["seed"] = seed
        check_device(config=config)
        trainer = TransformerTrainer(config)
        weights.append([parameter.detach().clone() for parameter in trainer.model.parameters()])
        if trainer.tracker is not None:
            trainer.tracker.close()
    assert all(torch.equal(a, b) for a, b in zip(*weights, strict=True)) == same


@pytest.mark.parametrize("perform_data_checks", [True, False])
def test_dataset_perform_data_checks_switches_the_checks(instanovo_config: DictConfig, perform_data_checks: bool) -> None:
    """dataset.perform_data_checks turns the training data checks on and off."""
    config = copy.deepcopy(instanovo_config)
    with open_dict(config):
        config.dataset["perform_data_checks"] = perform_data_checks
    check_device(config=config)

    with patch.object(
        SpectrumDataFrame, "get_unique_sequences", autospec=True, side_effect=SpectrumDataFrame.get_unique_sequences
    ) as get_unique_sequences:
        trainer = TransformerTrainer(config)
    if trainer.tracker is not None:
        trainer.tracker.close()
    assert get_unique_sequences.called == perform_data_checks


@pytest.mark.parametrize(("save_model", "step", "expected"), [(True, 9, True), (True, 8, False), (False, 9, False)])
def test_checkpoint_due_honours_save_model(tmp_path: Path, save_model: bool, step: int, expected: bool) -> None:
    """Checkpoints are written every `steps_per_checkpoint` steps, and never when `save_model` is off."""
    trainer = _make_trainer(tmp_path)
    trainer.config["save_model"] = save_model
    trainer.steps_per_checkpoint = 10
    trainer.total_steps = 100
    trainer._training_state = _make_training_state(epoch=0, global_step=step)
    assert trainer.checkpoint_due() is expected


@pytest.mark.parametrize(("step", "expected"), [(9, True), (13, False), (19, True), (24, True)])
def test_the_last_step_validates_and_checkpoints(tmp_path: Path, step: int, expected: bool) -> None:
    """A run of 25 steps with intervals of 10 validates and saves at steps 10 and 20, and at its last step, 25."""
    trainer = _make_trainer(tmp_path)
    trainer.config["save_model"] = True
    trainer.steps_per_validation = trainer.steps_per_checkpoint = 10
    trainer.total_steps = 25
    trainer._training_state = _make_training_state(epoch=0, global_step=step)
    assert trainer.validation_due() is expected
    assert trainer.checkpoint_due() is expected


def test_ambiguous_residue_codes_in_labels_are_named(instanovo_config: DictConfig) -> None:
    """A label with J is dropped like any unsupported residue, and the warning says what J stands for."""
    config = copy.deepcopy(instanovo_config)
    check_device(config=config)
    real = SpectrumDataFrame.get_unique_sequences

    def with_xle(self: SpectrumDataFrame) -> set[str]:
        return set(real(self)) | {"PEPJ"}

    with patch.object(SpectrumDataFrame, "get_unique_sequences", with_xle), patch.object(trainer_module.logger, "warning") as warning:
        trainer = TransformerTrainer(config)
    if trainer.tracker is not None:
        trainer.tracker.close()
    messages = [str(c.args[0]) for c in warning.call_args_list]
    assert any("ambiguous amino acid code J (Xle: leucine or isoleucine)" in message for message in messages)


@pytest.mark.parametrize("has_best", [True, False])
def test_train_logs_one_substitution_heatmap_at_the_end(tmp_path: Path, has_best: bool) -> None:
    """The heatmap is drawn once, from the best checkpoint's validation, or the last one without a best."""
    trainer = _make_trainer(tmp_path)
    trainer.total_steps = trainer.global_step
    last, best = MagicMock(name="last"), MagicMock(name="best")
    trainer.substitutions = last
    trainer.best_substitutions = best if has_best else None

    trainer.train()

    tracker = cast(MagicMock, trainer.tracker)
    tracker.log_substitution_heatmap.assert_called_once_with(best if has_best else last, prefix="eval")
    tracker.close.assert_called_once()


@patch("instanovo.transformer.train.S3FileHandler._aichor_enabled", return_value=False)
def test_checkpoint_keeps_the_training_residue_counts(mock_aichor_enabled: Any, tmp_path: Path) -> None:
    """The training residue counts are saved in the checkpoint and read back by prediction runs."""
    trainer = _make_trainer(tmp_path, mlflow_log_checkpoints=False)
    trainer.train_residue_counts = pl.DataFrame({"residue": ["A", "M[UNIMOD:35]"], "spectra": [100, 7], "peptides": [40, 3]})

    trainer.save_model()

    counts = AccelerateDeNovoPredictor.load_train_residue_counts(str(tmp_path / "model_latest.ckpt"))
    assert counts is not None
    assert counts.equals(trainer.train_residue_counts)


@patch("instanovo.transformer.train.S3FileHandler._aichor_enabled", return_value=False)
def test_checkpoint_without_counts(mock_aichor_enabled: Any, tmp_path: Path) -> None:
    """Without counts (`count_training_residues: false`) the checkpoint has none, and prediction runs get None."""
    trainer = _make_trainer(tmp_path, mlflow_log_checkpoints=False)

    trainer.save_model()

    assert AccelerateDeNovoPredictor.load_train_residue_counts(str(tmp_path / "model_latest.ckpt")) is None


@pytest.mark.parametrize("has_best", [True, False])
def test_train_logs_one_recall_vs_training_plot_at_the_end(tmp_path: Path, has_best: bool) -> None:
    """The recall-against-training plot is drawn once, from the best checkpoint's validation, or the last one."""
    trainer = _make_trainer(tmp_path)
    trainer.total_steps = trainer.global_step
    trainer.substitutions = trainer.best_substitutions = None
    last, best = MagicMock(name="last"), MagicMock(name="best")
    trainer.recall_vs_training = last
    trainer.best_recall_vs_training = best if has_best else None

    trainer.train()

    tracker = cast(MagicMock, trainer.tracker)
    tracker.log_recall_vs_training_figure.assert_called_once_with(best if has_best else last, prefix="eval")


_VALIDATION_RESIDUES = residue_masses("P", "E", "T", "I", "D", "K", "G")


def _validation_set(n: int = 23) -> dict[str, list[Any]]:
    """Spectra with right, wrong and missing predictions, tied confidences and precursors in and out of tolerance."""
    residue_set = ResidueSet(residue_masses=_VALIDATION_RESIDUES)
    rng = np.random.default_rng(5)
    peptides = ["PEPTIDE", "PEPTIDEK", "GEPTIDE", "TIDE", "PEDE"]
    targets = [list(peptide) for peptide in rng.choice(peptides, n)]
    predictions = [list(rng.choice(peptides)) if rng.random() < 0.85 else [] for _ in range(n)]
    charges = rng.integers(1, 4, n)
    mzs = [
        residue_set.get_sequence_mass(target, int(charge)) * (1 + rng.choice([0, 30e-6, 200e-6]))
        for target, charge in zip(targets, charges, strict=True)
    ]
    return {
        "targets": targets,
        "predictions": predictions,
        "log_probabilities": list(np.log(rng.integers(1, 10, n) / 10)),
        "precursors": [[0.0, float(charge), mz] for charge, mz in zip(charges, mzs, strict=True)],
        "validation_group": list(rng.choice(["human", "yeast"], n)),
    }


def _validation_batches(data: dict[str, list[Any]], sizes: list[int]) -> list[dict[str, Any]]:
    batches, start = [], 0
    for size in sizes:
        rows = slice(start, start + size)
        batches.append(
            {
                "targets": data["targets"][rows],
                "predictions": data["predictions"][rows],
                "log_probabilities": data["log_probabilities"][rows],
                "precursors": torch.tensor(data["precursors"][rows], dtype=torch.float64),
                "validation_group": data["validation_group"][rows],
                "prediction_id": torch.arange(start, start + size),
                # The loss is per batch, so it differs with the batching, the metrics do not.
                "loss": float(size),
            }
        )
        start += size
    return batches


def _run_validation(batches: list[dict[str, Any]], groups: bool = True) -> tuple[dict[str, float], float]:
    """Run `validate_epoch` over the batches and return what it logged and its checkpoint metric."""
    trainer = object.__new__(TransformerTrainer)
    trainer.config = DictConfig(
        {
            "model": {"precursor_tolerance_ppm": 50},
            "checkpoint_metric": "pep_recall",
            "mlflow_log_evaluations": False,
            "console_logging_steps": 2000,
        }
    )
    trainer.accelerator = MagicMock()
    trainer.accelerator.is_main_process = True
    trainer.accelerator.num_processes = 1
    trainer.accelerator.autocast.side_effect = contextlib.nullcontext
    trainer.accelerator.gather_for_metrics.side_effect = lambda values, **kwargs: values
    trainer.valid_dataloader = batches
    trainer.metrics = Metrics(ResidueSet(residue_masses=_VALIDATION_RESIDUES), isotope_error_range=[0, 1])
    tracker = MagicMock()
    trainer.tracker = tracker
    trainer.using_validation_groups = groups
    trainer.enable_verbose_logging = False
    trainer.running_loss = None
    trainer._training_state = _make_training_state(epoch=0, global_step=9)

    # The fake batches carry the loss and the predictions instead of spectra.
    def forward(batch: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return torch.tensor(batch["loss"]), {}

    def get_predictions(batch: Any) -> Predictions:
        return Predictions(predictions=batch["predictions"], targets=batch["targets"], log_probabilities=batch["log_probabilities"])

    trainer.forward = forward
    trainer.get_predictions = get_predictions

    with patch.object(trainer_module, "run_extra_evaluations"):
        trainer.validate_epoch()

    for logged_call in tracker.log_scalar.call_args_list:
        assert logged_call.args[2] == 10
    assert trainer.last_validation_metric is not None
    return {logged_call.args[0]: logged_call.args[1] for logged_call in tracker.log_scalar.call_args_list}, trainer.last_validation_metric


def test_validation_metrics_are_pooled_over_the_set() -> None:
    """Uneven batches give the metrics of one batch holding the whole set, overall and per group."""
    data = _validation_set()

    pooled, pooled_checkpoint_metric = _run_validation(_validation_batches(data, [10, 10, 3]))
    single, single_checkpoint_metric = _run_validation(_validation_batches(data, [23]))

    assert pooled.pop("eval/valid_loss") == pytest.approx(23 / 3)
    assert single.pop("eval/valid_loss") == pytest.approx(23)
    assert pooled.keys() == single.keys()
    for tag, value in single.items():
        assert pooled[tag] == pytest.approx(value), tag
    assert pooled_checkpoint_metric == pytest.approx(single_checkpoint_metric)

    metrics = Metrics(ResidueSet(residue_masses=_VALIDATION_RESIDUES))
    _, _, pep_recall, pep_prec = metrics.compute_precision_recall(data["targets"], data["predictions"])
    assert pooled["eval/pep_recall"] == pytest.approx(pep_recall)
    assert pooled["eval/pep_prec"] == pytest.approx(pep_prec)
    assert pooled_checkpoint_metric == pytest.approx(pep_recall)


def test_validation_logs_every_metric_per_group() -> None:
    """Each group gets the overall metrics but the loss, nothing logged is NaN."""
    logged, _ = _run_validation(_validation_batches(_validation_set(), [10, 10, 3]))

    names = [tag.removeprefix("eval/") for tag in logged if tag.startswith("eval/") and tag != "eval/valid_loss"]
    assert {
        "aa_er",
        "aa_prec",
        "aa_recall",
        "pep_recall",
        "pep_prec",
        "pep_precision_recall_auc",
        "pep_precision_coverage_auc",
        "aa_precision_coverage_auc",
        "pep_recall_at_0.010_fdr",
        "pep_recall_at_0.050_fdr",
        "pep_prec_at_0.50_coverage",
        "no_prediction_rate",
        "precursor_match_rate",
        "pep_recall_group_mean",
    } == set(names)
    for group in ("human", "yeast"):
        assert {f"eval_{group}/{name}" for name in names if name != "pep_recall_group_mean"} <= logged.keys()
    assert not any(np.isnan(value) for value in logged.values())
    assert 0 < logged["eval/no_prediction_rate"] < 1
    assert 0 < logged["eval/precursor_match_rate"] < 1


def test_group_mean_recall_weights_each_group_equally() -> None:
    """pep_recall_group_mean is the plain mean of the per-group peptide recalls, whatever the group sizes."""
    logged, _ = _run_validation(_validation_batches(_validation_set(), [10, 10, 3]))

    expected = (logged["eval_human/pep_recall"] + logged["eval_yeast/pep_recall"]) / 2
    assert logged["eval/pep_recall_group_mean"] == pytest.approx(expected)


def test_group_mean_recall_without_groups_is_the_pooled_recall() -> None:
    """Without validation groups the whole set is one group, so the default checkpoint metric always exists."""
    logged, _ = _run_validation(_validation_batches(_validation_set(), [10, 10, 3]), groups=False)

    assert logged["eval/pep_recall_group_mean"] == pytest.approx(logged["eval/pep_recall"])


@pytest.mark.parametrize(
    ("mode", "values", "best"),
    [
        ("max", [0.5, 0.6, 0.55], [True, True, False]),
        ("min", [0.5, 0.6, 0.4], [True, False, True]),
        ("max", [float("nan"), 0.5, float("nan"), 0.4], [False, True, False, False]),
    ],
)
def test_best_checkpoint_follows_the_metric_and_skips_missing_values(mode: str, values: list[float], best: list[bool]) -> None:
    """A validation with no value for the checkpoint metric (NaN) is never the best and does not reset it."""
    trainer = object.__new__(TransformerTrainer)
    trainer.config = DictConfig({"checkpoint_metric": "pep_recall_group_mean", "checkpoint_metric_mode": mode})
    trainer.best_checkpoint_metric = None

    outcomes = []
    for value in values:
        trainer.last_validation_metric = value
        outcomes.append(trainer.check_if_best_checkpoint())

    assert outcomes == best


def test_v1_3_0_selects_the_best_checkpoint_on_group_mean_recall() -> None:
    """The training config selects on equal-weight peptide recall, higher is better."""
    config = OmegaConf.load(Path(trainer_module.__file__).resolve().parents[1] / "configs" / "instanovo.yaml")

    assert config.checkpoint_metric == "pep_recall_group_mean"
    assert config.checkpoint_metric_mode == "max"


def _make_ema_trainer(tmp_path: Path, decay: float | None) -> TransformerTrainer:
    trainer = _make_trainer(tmp_path)
    with open_dict(trainer.config):
        trainer.config["ema_decay"] = decay
        trainer.config["ema_update_interval"] = 1
    trainer.ema = trainer.setup_ema()
    return trainer


def _ema(trainer: TransformerTrainer) -> torch.optim.swa_utils.AveragedModel:
    assert trainer.ema is not None
    return trainer.ema


def test_ema_is_off_unless_a_decay_is_set(tmp_path: Path) -> None:
    """Without ema_decay no average is kept and no averaged checkpoint is written."""
    trainer = _make_ema_trainer(tmp_path, None)
    assert trainer.ema is None
    with patch("instanovo.transformer.train.S3FileHandler._aichor_enabled", return_value=False):
        trainer.save_model()
    assert not (tmp_path / "model_latest_ema.ckpt").exists()


@pytest.mark.parametrize("decay", [0.0, 1.0, -0.5])
def test_ema_decay_outside_zero_and_one_is_refused(tmp_path: Path, decay: float) -> None:
    """A decay of 0, 1 or outside that range is a configuration error."""
    with pytest.raises(ValueError, match="ema_decay"):
        _make_ema_trainer(tmp_path, decay)


def test_ema_follows_the_weights_without_changing_them(tmp_path: Path) -> None:
    """The first update copies the weights, later ones move the average by (1 - decay) towards them."""
    trainer = _make_ema_trainer(tmp_path, 0.75)
    model = cast(torch.nn.Linear, trainer.model)
    first = model.weight.detach().clone()
    trainer.update_ema()
    with torch.no_grad():
        model.weight.add_(1.0)
    trainer.update_ema()
    averaged = cast(torch.nn.Linear, _ema(trainer).module).weight
    torch.testing.assert_close(averaged, 0.75 * first + 0.25 * (first + 1.0))
    torch.testing.assert_close(model.weight, first + 1.0)


def test_ema_updates_only_every_interval(tmp_path: Path) -> None:
    """With ema_update_interval 2, only every second step updates the average."""
    trainer = _make_ema_trainer(tmp_path, 0.5)
    with open_dict(trainer.config):
        trainer.config["ema_update_interval"] = 2
    trainer._training_state = _make_training_state(epoch=0, global_step=0)
    trainer.update_ema()
    assert int(_ema(trainer).n_averaged.item()) == 0
    trainer._training_state = _make_training_state(epoch=0, global_step=1)
    trainer.update_ema()
    assert int(_ema(trainer).n_averaged.item()) == 1


@patch("instanovo.transformer.train.S3FileHandler._aichor_enabled", return_value=False)
@patch("instanovo.common.trainer.S3FileHandler._aichor_enabled", return_value=False)
def test_save_model_writes_the_averaged_copy(mock_common: Any, mock_transformer: Any, tmp_path: Path) -> None:
    """Each model checkpoint gets an _ema copy with the averaged weights and the same metadata, best stays raw."""
    trainer = _make_ema_trainer(tmp_path, 0.5)
    trainer.update_ema()
    with torch.no_grad():
        cast(torch.nn.Linear, trainer.model).weight.add_(2.0)
    trainer.update_ema()
    trainer.save_model(is_best_checkpoint=True)

    raw = torch.load(tmp_path / "model_latest.ckpt", weights_only=False)
    ema = torch.load(tmp_path / "model_latest_ema.ckpt", weights_only=False)
    assert set(ema) == set(raw) | {"ema_decay", "ema_updates"}
    assert ema["state_dict"].keys() == raw["state_dict"].keys()
    torch.testing.assert_close(ema["state_dict"]["weight"], raw["state_dict"]["weight"] - 1.0)
    assert ema["ema_decay"] == 0.5 and ema["ema_updates"] == 2
    assert not (tmp_path / "model_best_ema.ckpt").exists()


@patch("instanovo.common.trainer.S3FileHandler._aichor_enabled", return_value=False)
def test_ema_survives_a_resume(mock_aichor_enabled: Any, tmp_path: Path) -> None:
    """The accelerator state stores the average, and resuming restores it, a state without one restarts it."""
    trainer = _make_ema_trainer(tmp_path, 0.5)
    trainer.update_ema()
    with torch.no_grad():
        cast(torch.nn.Linear, trainer.model).weight.add_(4.0)
    trainer.update_ema()
    with open_dict(trainer.config):
        trainer.config["keep_accelerator_every_interval"] = False
    trainer.save_accelerator_state()
    state_dir = tmp_path / "accelerator_state" / "latest"
    assert (state_dir / trainer_module.EMA_STATE_FILE).exists()
    saved = _ema(trainer).module.state_dict()["weight"].clone()

    resumed = _make_ema_trainer(tmp_path, 0.5)
    cast(MagicMock, resumed.accelerator).device = torch.device("cpu")
    with open_dict(resumed.config):
        resumed.config["resume_accelerator_state"] = str(state_dir)
    resumed.load_accelerator_state()
    torch.testing.assert_close(_ema(resumed).module.state_dict()["weight"], saved)
    assert int(_ema(resumed).n_averaged.item()) == 2

    (state_dir / trainer_module.EMA_STATE_FILE).unlink()
    fresh = _make_ema_trainer(tmp_path, 0.5)
    cast(MagicMock, fresh.accelerator).device = torch.device("cpu")
    with open_dict(fresh.config):
        fresh.config["resume_accelerator_state"] = str(state_dir)
    fresh.load_accelerator_state()
    assert int(_ema(fresh).n_averaged.item()) == 0

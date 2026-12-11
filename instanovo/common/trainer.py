from __future__ import annotations

import datetime
import hashlib
import logging
import math
import os
import shutil
import sys
import time
import traceback
from abc import ABCMeta, abstractmethod
from collections import Counter
from collections.abc import Generator, Iterable, Mapping, Sequence, Sized
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Generic, TypeVar, cast

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration, DistributedDataParallelKwargs, InitProcessGroupKwargs, broadcast_object_list
from datasets import Dataset, IterableDataset, Value
from datasets.utils.logging import disable_progress_bar
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf
from sklearn.model_selection import train_test_split
from torch.nn.utils.weight_norm import WeightNorm
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from instanovo.__init__ import console, set_rank
from instanovo.common.dataset import ChargeRangeFilter, DataProcessor, ExcludedSequencesFilter
from instanovo.common.provenance import (
    AMBIGUOUS_RESIDUE,
    C_TERMINAL_MODIFICATION,
    CHARGE_OUT_OF_RANGE,
    MISPLACED_N_TERMINAL_MODIFICATION,
    UNSUPPORTED_RESIDUE,
    DataCheckCounts,
    checkpoint_params,
    code_params,
    environment_params,
    log_provenance,
    model_params,
)
from instanovo.common.scheduler import CosineWarmupScheduler, FinetuneScheduler, WarmupScheduler
from instanovo.common.tracking import MLFlowTracker, create_tracker, log_started_manifest, raise_on_sigterm, run_status
from instanovo.common.utils import (
    Timer,
    TrainHealthWindow,
    TrainingState,
    _get_filepath_mapping,
    console_rates,
    dataloader_start_method,
    seed_everything,
)
from instanovo.constants import ANNOTATED_COLUMN, ANNOTATION_ERROR, PrecursorDimension
from instanovo.inference import Decoder
from instanovo.types import PrecursorCharge
from instanovo.types.batch import Batch
from instanovo.types.sequences import Token
from instanovo.utils.checkpoint import load_checkpoint, read_model_checkpoint
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.device_handler import cuda_usable, mixed_precision, validate_and_configure_device
from instanovo.utils.evaluation_tables import evaluation_tables
from instanovo.utils.extra_evaluations import run_extra_evaluations
from instanovo.utils.git_utils import get_dataset_name_from_path, get_user
from instanovo.utils.metric_keys import metric_key
from instanovo.utils.metrics import (
    OPERATING_COVERAGES,
    OPERATING_FDRS,
    Metrics,
    metrics_from_config,
    no_prediction_rate,
    plot_precision_coverage,
    precision_at_coverage,
    precision_coverage_aucs,
    precision_coverage_table,
    precursor_match_rate,
    residue_precision_recall,
    residue_training_counts,
)
from instanovo.utils.peptide_registry import HF_DATASET_PATH, NUM_EXAMPLES, UNREGISTERED_ACTIONS, fetch_registry, find_held_out_peptides
from instanovo.utils.residues import ResidueSet, ambiguous_residue_codes
from instanovo.utils.s3 import S3FileHandler
from instanovo.utils.training_files import describe_files, fingerprint, mismatches, recorded_files

load_dotenv()

# Automatic rank logger
logger = ColorLog(console, __name__).logger

# File in an accelerator state folder that holds the moving average of the weights
EMA_STATE_FILE = "ema_state.pt"


@contextmanager
def _without_weight_norm_weights(model: nn.Module) -> Generator[None]:
    """Hide the weights ``torch.nn.utils.weight_norm`` derives from its parameters while ``model`` is copied.

    ``copy.deepcopy`` refuses those tensors, which are not graph leaves. They are restored afterwards, and the
    copy derives its own on its next forward.

    Args:
        model: The model about to be copied.

    Yields:
        Nothing, the derived weights are hidden until the block ends.
    """
    hidden = []
    for module in model.modules():
        for hook in module._forward_pre_hooks.values():
            if isinstance(hook, WeightNorm):
                hidden.append((module, hook.name, getattr(module, hook.name)))
                delattr(module, hook.name)
    try:
        yield
    finally:
        for module, name, weight in hidden:
            setattr(module, name, weight)


def step_interval(value: Any, key: str) -> int:
    """`value`, the interval in optimizer steps that config key `key` sets, checked to be a positive whole number.

    Args:
        value: The configured interval.
        key: Its config key, for the message.

    Returns:
        The interval.

    Raises:
        ValueError: If the value is not a positive whole number, such as a fraction of an epoch.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} is a number of training steps and must be a positive whole number, got {value!r}")
    return value


def estimate_steps_per_epoch(train_size: int, batch_size: int, num_processes: int) -> int:
    """The training steps one epoch takes, estimated from the unfiltered training set size.

    Every process takes one batch per step, so an epoch is `train_size` divided by the batch size times the
    number of processes. Spectra the data loader filters out, such as peptides that are too long, make the real
    epoch shorter.

    Args:
        train_size: Training spectra before filtering.
        batch_size: Spectra per batch on each process (`train_batch_size`).
        num_processes: Processes training together.

    Returns:
        The estimated steps per epoch, at least 1.
    """
    return max(1, train_size // (batch_size * num_processes))


def averaged_model(model: nn.Module, decay: float) -> AveragedModel:
    """An exponential moving average of ``model``'s weights, in a copy of it.

    Args:
        model: The model whose weights are averaged.
        decay: The weight of the previous average in each update.

    Returns:
        The copy that holds the average.
    """
    with _without_weight_norm_weights(model):
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True)
    with torch.no_grad():
        for module in ema.module.modules():
            for hook in module._forward_pre_hooks.values():
                if isinstance(hook, WeightNorm):
                    setattr(module, hook.name, hook.compute_weight(module))
    return ema


def read_excluded_rows(
    paths: list[str],
    s3: S3FileHandler,
    training_files: Sequence[str] | None = None,
    allow_other_files: bool = False,
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Read lists of training rows to leave out and merge them.

    Each list is a Parquet file with the columns ``corpus_file`` and ``row``: a row's 0-based position in that
    training file as stored. A row may be on several lists.

    A list can record the training files it was built on (`instanovo.utils.training_files`). Given the training files
    in use, each file a list names must have the row count and size the list recorded, or the positions would point at
    other spectra.

    Args:
        paths: Local or ``s3://`` paths, or files of a Hugging Face dataset, ``hf://datasets/<repo_id>[@<revision>]/<file>``.
        s3: Reads remote paths.
        training_files: The training files in use, to check the lists against. None skips the check.
        allow_other_files: Warn instead of stopping when a list doesn't fit the training files in use.

    Returns:
        The rows to leave out, sorted and unique per file, and the MLflow parameters that identify the lists.

    Raises:
        FileNotFoundError: If a local list does not exist.
        ValueError: If a list doesn't fit the training files in use and *allow_other_files* is False.
    """
    frames = []
    params: dict[str, Any] = {}
    by_name = {os.path.basename(path): path for path in training_files or []}
    for i, path in enumerate(paths):
        local = _local_list(path, s3)
        if not os.path.exists(local):
            raise FileNotFoundError(
                f"The list of training rows to leave out, {path} (dataset.exclude_rows_path), does not exist. Its rows are "
                "positions in the training files it was built on and fit only those: to train on other data, set "
                "dataset.exclude_rows_path=null."
            )
        frame = pl.read_parquet(local, columns=["corpus_file", "row"])
        frames.append(frame)
        params[f"dataset.exclude_rows.{i}.path"] = path
        params[f"dataset.exclude_rows.{i}.sha256"] = _file_sha256(local)
        params[f"dataset.exclude_rows.{i}.rows"] = frame.height
        recorded = recorded_files(local)
        if recorded is None:
            params[f"dataset.exclude_rows.{i}.training_files"] = "not recorded"
            logger.warning(f"{path} doesn't record the training files it was built on, so it can't be checked against them.")
            continue
        params[f"dataset.exclude_rows.{i}.training_files"] = fingerprint(recorded)
        if training_files is None:
            continue
        names = {os.path.basename(str(name)) for name in frame["corpus_file"].unique()}
        current = describe_files(by_name[name] for name in sorted(names) if name in by_name)
        problems = mismatches(recorded, current, names)
        if problems:
            message = (
                f"{path} was built on other training files than the ones in use, so its positions would point at other "
                f"spectra ({len(problems):,} files differ): " + "; ".join(problems[:5])
            )
            if not allow_other_files:
                raise ValueError(message + ". Set dataset.exclude_rows_allow_other_files=true to use it anyway.")
            logger.warning(message)
    merged = pl.concat(frames).unique().group_by("corpus_file").agg(pl.col("row").sort())
    rows_by_file = {str(file): [int(row) for row in rows] for file, rows in merged.iter_rows()}
    params["dataset.exclude_rows.unique_rows"] = sum(len(rows) for rows in rows_by_file.values())
    return rows_by_file, params


def _training_file_paths(dataset_config: Mapping[str, Any]) -> list[str]:
    """The training files `SpectrumDataFrame.load` reads for a dataset config."""
    source = dataset_config["train_path"]
    if isinstance(source, str) and os.path.isdir(source) and dataset_config.get("source_type", "default") == "default":
        source = os.path.join(source, f"dataset-ms-{dataset_config.get('train_partition', None) or 'default'}-*-*.parquet")
    return SpectrumDataFrame._convert_file_paths(source if isinstance(source, str) else [str(path) for path in source])


def _local_list(path: str, s3: S3FileHandler) -> str:
    """A local copy of a list of rows: a Hugging Face dataset file is downloaded alone, not its whole repository."""
    match = HF_DATASET_PATH.match(path)
    if match is None:
        local = s3.get_local_path(path)
        assert local is not None
        return local
    from huggingface_hub import hf_hub_download

    downloaded: str = hf_hub_download(repo_id=match["repo_id"], filename=match["filename"], repo_type="dataset", revision=match["revision"])
    return downloaded


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# How load_model_state fits a checkpoint's vocabulary-sized layers to a different configured vocabulary.
RESIDUE_CONFLICT_RESOLUTIONS = ("name", "random", "delete")
# A residue whose mass differs from the checkpoint's by more than this, in Daltons, is treated as a
# different residue under the same label, and gets fresh rows.
RESIDUE_MASS_CHANGE_TOLERANCE_DA = 0.1
# The false discovery rate at which validation reports peptide recall.
VALIDATION_FDRS = OPERATING_FDRS


def describe_vocab_change(checkpoint_vocab: list[Token], current_vocab: list[Token]) -> str:
    """Summarise how the configured vocabulary differs from a checkpoint's."""
    checkpoint_index = {token: index for index, token in enumerate(checkpoint_vocab)}
    current_tokens = set(current_vocab)
    only_checkpoint = [token for token in checkpoint_vocab if token not in current_tokens]
    only_current = [token for token in current_vocab if token not in checkpoint_index]
    moved = [token for index, token in enumerate(current_vocab) if checkpoint_index.get(token, index) != index]
    parts = []
    if only_checkpoint:
        parts.append(f"{len(only_checkpoint)} only in the checkpoint {only_checkpoint}")
    if only_current:
        parts.append(f"{len(only_current)} only in the config {only_current}")
    if moved:
        parts.append(f"{len(moved)} at a different index {moved}")
    return "; ".join(parts)


def remap_rows_by_name(rows: torch.Tensor, fresh: torch.Tensor, source_vocab: list[Token], target_vocab: list[Token]) -> torch.Tensor:
    """Move each token's row from `rows` (indexed by `source_vocab`) to its index in `target_vocab`.

    Tokens missing from `source_vocab` keep their row from `fresh`, which has the target shape.
    """
    source_index = {token: index for index, token in enumerate(source_vocab)}
    pairs = [(target, source_index[token]) for target, token in enumerate(target_vocab) if token in source_index]
    remapped = fresh.clone()
    if pairs:
        target_rows, source_rows = zip(*pairs, strict=True)
        remapped[list(target_rows)] = rows[list(source_rows)].to(remapped.dtype)
    return remapped


def _describe_charges(out_of_range: dict[Any, int], max_charge: int, split: str) -> str:
    """Describe out-of-range charges, e.g. "3 training rows have a charge outside 1..10: charge 0 on 3"."""
    per_charge = ", ".join(
        f"{'no charge' if charge is None else f'charge {charge}'} on {n:,}"
        for charge, n in sorted(out_of_range.items(), key=lambda item: (item[0] is None, item[0] or 0))
    )
    total = sum(out_of_range.values())
    rows = f"{total:,} {split} row has" if total == 1 else f"{total:,} {split} rows have"
    return f"{rows} a charge outside 1..{max_charge}: {per_charge}."


# The curves behind the precision-coverage plot logged at the end of training.
EVAL_PRECISION_COVERAGE_ARTIFACT = "precision_coverage/eval_precision_coverage_curves.csv"


def split_by_group(targets: list[Any], predictions: list[Any], groups: list[str]) -> dict[str, tuple[list[Any], list[Any]]]:
    """Split targets and predictions by group, in order of first appearance.

    Each sequence is kept as given, a string or a list of residues, which is what the metrics read.
    """
    split: dict[str, tuple[list[Any], list[Any]]] = {}
    for target, prediction, group in zip(targets, predictions, groups, strict=True):
        group_targets, group_predictions = split.setdefault(group, ([], []))
        group_targets.append(target)
        group_predictions.append(prediction)
    return split


def peptide_frame(targets: Sequence[Any], predictions: Sequence[Any]) -> pl.DataFrame:
    """Return targets and predictions as the frame `MLFlowTracker.log_mlflow_evaluation` takes.

    A sequence is a string or a list of residues, and one column can hold both. The columns
    hold Python objects, so each value is kept as given. `log_mlflow_evaluation` joins each
    into a string.
    """
    return pl.DataFrame(
        {"target": list(targets), "prediction": list(predictions)},
        schema={"target": pl.Object, "prediction": pl.Object},
    )


T = TypeVar("T")
ModelT = TypeVar("ModelT", bound=nn.Module)


@dataclass(frozen=True, kw_only=True)
class TrainValid(Generic[T]):
    """One object for training and one for validation, named so the two can't be swapped."""

    train: T
    valid: T


@dataclass(frozen=True, kw_only=True)
class LoadedDatasets:
    """The training and validation datasets, and the number of rows each was loaded with."""

    train: Dataset | IterableDataset
    valid: Dataset
    train_rows: int
    valid_rows: int


@dataclass(frozen=True, kw_only=True)
class Predictions:
    """A batch's decoded predictions, its targets and the predictions' log probabilities, row for row."""

    predictions: list[str] | list[list[str]]
    targets: list[str] | list[list[str]]
    log_probabilities: list[float]


class AccelerateDeNovoTrainer(Generic[ModelT], metaclass=ABCMeta):
    """Trainer class that uses the Accelerate library.

    Each subclass names the class of the model it trains, for example
    `TransformerTrainer(AccelerateDeNovoTrainer[InstaNovo])`, and `setup_model` returns that class.

    The model is reached in two ways:
    - `model` is the module training runs. `torch.compile` and `accelerator.prepare` can wrap the model in
      other modules, which do not have its methods, so it is typed as a plain `nn.Module`.
    - `unwrapped_model` is the model inside those wrappers, with its own class, so ty checks calls to its methods.
    """

    # Training spectra and peptides per residue (`load_datasets`), and recall against them, of the last
    # validation and of the best checkpoint's. None until set.
    train_residue_counts: pl.DataFrame | None = None
    recall_vs_training: pl.DataFrame | None = None
    best_recall_vs_training: pl.DataFrame | None = None

    # Whether DistributedDataParallel looks for parameters the forward pass leaves unused. The search follows the
    # graph from the wrapped model's forward outputs, so a trainer that runs parameters outside that forward turns it off.
    ddp_find_unused_parameters: bool = True

    @property
    def unwrapped_model(self) -> ModelT:
        """The model inside the `torch.compile` and `accelerator.prepare` wrappers: the object `setup_model` returned."""
        return cast(ModelT, self.accelerator.unwrap_model(self.model, keep_torch_compile=False))

    @property
    def run_id(self) -> str:
        """Get the run ID.

        Returns:
            The run ID
        """
        return str(self._run_id)

    @property
    def s3(self) -> S3FileHandler:
        """Get the S3 file handler.

        Returns:
            The S3 file handler
        """
        return self._s3

    @property
    def global_step(self) -> int:
        """Get the current global training step.

        This represents the total number of training steps across all epochs.

        Returns:
            The current global step number
        """
        return int(self._training_state.global_step)

    @property
    def epoch(self) -> int:
        """Get the current training epoch.

        This represents the current epoch number in the training process.

        Returns:
            The current epoch number
        """
        return int(self._training_state.epoch)

    @property
    def training_state(self) -> TrainingState:
        """Get the training state."""
        return self._training_state

    def __init__(
        self,
        config: DictConfig,
    ) -> None:
        self.config = config
        self.enable_verbose_logging = self.config["enable_verbose_logging"]
        if not self.config["enable_verbose_accelerate"]:
            logging.getLogger("accelerate").setLevel(logging.WARNING)

        # Hide progress bar from HF datasets
        disable_progress_bar()

        # Training state
        # Keeps track of the global step and epoch
        # Used for accelerate training state checkpointing
        self._training_state = TrainingState()

        self._run_id = self.config["run_name"] + datetime.datetime.now().strftime("_%y_%m_%d_%H_%M")

        self.accelerator = self.setup_accelerator()
        if (seed := seed_everything(self.config, self.accelerator.process_index)) is not None:
            logger.info(f"Seeded with {seed}")

        self.log_if_verbose("Verbose logging enabled")

        if self.accelerator.is_main_process:
            logger.info(f"Config:\n{OmegaConf.to_yaml(self.config)}")

        self.residue_set = ResidueSet(
            residue_masses=self.config.residues["residues"],
            residue_remapping=self.config.dataset["residue_remapping"],
        )
        logger.info(f"Vocab: {self.residue_set.index_to_residue}")

        self.residue_conflict_resolution = self.config["residue_conflict_resolution"]
        if self.residue_conflict_resolution not in RESIDUE_CONFLICT_RESOLUTIONS:
            raise ValueError(
                f"residue_conflict_resolution must be one of {', '.join(RESIDUE_CONFLICT_RESOLUTIONS)}, not {self.residue_conflict_resolution!r}."
            )

        # Initialise S3 file handler
        self._s3: S3FileHandler = S3FileHandler(verbose=self.config["enable_verbose_s3"])

        # Provenance gathered before the tracker starts, and logged when it does.
        self._provenance: dict[str, str] = {}

        self._peptide_registry_params: dict[str, Any] = {}
        self._exclude_rows_params: dict[str, Any] = {}
        datasets = self.load_datasets()
        self.train_dataset, self.valid_dataset = datasets.train, datasets.valid
        train_size, valid_size = datasets.train_rows, datasets.valid_rows

        logger.info(f"Data loaded from {train_size:,} training samples and {valid_size:,} validation samples (unfiltered values)")

        # Store dataset sizes for later logging (after tracker is initialized)
        self._train_size = train_size
        self._valid_size = valid_size

        dataloaders = self.build_dataloaders(self.train_dataset, self.valid_dataset)
        self.train_dataloader, self.valid_dataloader = dataloaders.train, dataloaders.valid
        logger.info("Data loaders built")

        # Print sample batch
        self.print_sample_batch()

        logger.info("Setting up model...")
        self.model: nn.Module = self.setup_model()

        if self.accelerator.is_main_process:
            logger.info(f"Model has {sum(p.numel() for p in self.model.parameters()):,d} parameters")

        self.optimizer = self.setup_optimizer()
        self.lr_scheduler = self.setup_scheduler()

        self.decoder = self.setup_decoder()
        self.metrics = self.setup_metrics()

        # What `load_model_state` could not take from the checkpoint. Missing keys keep the model's
        # initialisation, reinitialised keys hold fresh rows for a vocabulary change, and unexpected
        # keys are checkpoint entries the model has no parameter for.
        self.missing_state_keys: set[str] = set()
        self.unexpected_state_keys: set[str] = set()
        self.reinitialised_state_keys: set[str] = set()

        # Optionally load a model state for fine-tuning
        # Note: will be overwritten by the accelerator state if resuming
        if self.config["resume_checkpoint_path"] is not None:
            self.load_model_state()

        # Compile before accelerate wraps the model, done here so every trainer subclass gets it.
        # Requires a C compiler in the image.
        if self.config["compile_model"] and cuda_usable():
            compile_mode = self.config["compile_mode"]
            # Inductor's loop reordering after fusion fails to compile these models on some GPUs.
            if "TORCHINDUCTOR_LOOP_ORDERING_AFTER_FUSION" not in os.environ:
                from torch._inductor import config as inductor_config

                inductor_config.loop_ordering_after_fusion = False
            logger.info(f"Compiling model with torch.compile (mode={compile_mode})")
            self.model = self.compiled(self.model, compile_mode)

        # Prepare for accelerated training
        (
            self.model,
            self.optimizer,
            self.lr_scheduler,
            self.train_dataloader,
            self.valid_dataloader,
        ) = self.accelerator.prepare(
            self.model,
            self.optimizer,
            self.lr_scheduler,
            self.train_dataloader,
            self.valid_dataloader,
        )
        # Before the accelerator state loads, so that it restores these modules too.
        self.prepare_extra_modules()
        # Make sure the training state is checkpointed
        self.accelerator.register_for_checkpointing(self._training_state)

        # Optional moving average of the weights, training never reads it
        self.ema = self.setup_ema()

        # Optionally load states if resuming a training run
        if self.config["resume_accelerator_state"]:
            # Resuming from an existing run
            self.load_accelerator_state()
            # The accelerator state restores every parameter.
            self.missing_state_keys, self.unexpected_state_keys, self.reinitialised_state_keys = set(), set(), set()

        # Setup experiment tracking
        self.setup_tracking()
        self._log_training_data_to_tracker()

        if self.tracker is not None and self.train_residue_counts is not None:
            self.tracker.log_train_residue_counts(self.train_residue_counts)

        # Log datasets to experiment tracker if enabled (after tracker is initialized)
        if self.config["mlflow_log_datasets"]:
            self._log_datasets_to_tracker(self._train_size, self._valid_size)

        # Training control variables
        self.running_loss = None

        self.total_steps = self.config["training_steps"]

        unwrapped_model = self.unwrapped_model

        steps_per_epoch = estimate_steps_per_epoch(train_size, self.config["train_batch_size"], self.accelerator.num_processes)

        # Setup finetuning scheduler
        if self.config["finetune"]:
            self.finetune_scheduler: FinetuneScheduler | None = FinetuneScheduler(
                dict(unwrapped_model.named_parameters()),
                self.config["finetune"],
                steps_per_epoch=steps_per_epoch,
            )
        else:
            self.finetune_scheduler = None

        self.steps_per_validation = step_interval(self.config["validation_interval"], "validation_interval")
        self.steps_per_checkpoint = step_interval(self.config["checkpoint_interval"], "checkpoint_interval")

        # Print training control variables
        if self.accelerator.is_main_process:
            logger.info("Training setup complete.")
            logger.info(f" - Steps per validation: {self.steps_per_validation:,d} ")
            logger.info(f" - Steps per checkpoint: {self.steps_per_checkpoint:,d} ")
            logger.info(f" - Total training steps: {self.total_steps:,d}")
            logger.info("Estimating steps per epoch based on unfiltered training set size:")
            logger.info(f" - Estimated steps per epoch: {steps_per_epoch:,d}")
            logger.info(f" - Estimated total epochs: {self.total_steps / steps_per_epoch:.1f}")

            if self.total_steps < steps_per_epoch:
                logger.warning("Total steps is less than estimated steps per epoch, this may result in less than one epoch during training")

        if self.global_step > 0:
            logger.info(f"Training will resume from epoch {self.epoch}, global_step {self.global_step}")

        # The calibration table and precision-coverage curves of the last validation, and of the validation the best
        # checkpoint follows.
        self.last_calibration: pl.DataFrame | None = None
        self.best_calibration: pl.DataFrame | None = None
        self.last_precision_coverage: pl.DataFrame | None = None
        self.best_precision_coverage: pl.DataFrame | None = None
        self.last_validation_metric: float | None = None
        self.best_checkpoint_metric: float | None = None
        # Residue substitution tables of the last validation and of the best checkpoint's.
        self.substitutions: pl.DataFrame | None = None
        self.best_substitutions: pl.DataFrame | None = None
        self.recall_vs_training = None
        self.best_recall_vs_training = None

        # Final sync after setup
        self.accelerator.wait_for_everyone()

    @abstractmethod
    def setup_model(self) -> ModelT:
        """Setup the model."""
        ...

    @abstractmethod
    def setup_optimizer(self) -> torch.optim.Optimizer:
        """Setup the optimizer."""
        ...

    @abstractmethod
    def setup_decoder(self) -> Decoder:
        """Setup the decoder."""
        ...

    @abstractmethod
    def setup_data_processors(self) -> TrainValid[DataProcessor]:
        """Setup the training and validation data processors."""
        ...

    @abstractmethod
    def save_model(self, is_best_checkpoint: bool = False) -> None:
        """Save the model."""
        ...

    def residue_count_state(self) -> dict[str, Any]:
        """The training residue counts to store in a checkpoint, under `train_residue_counts`.

        Stored as `{residue: [spectra, peptides]}`, so a prediction run can plot recall against the
        model's training data without reading it (`load_train_residue_counts`). Empty when the
        counts weren't taken (`count_training_residues: false`).
        """
        if self.train_residue_counts is None:
            return {}
        return {"train_residue_counts": {residue: [spectra, peptides] for residue, spectra, peptides in self.train_residue_counts.iter_rows()}}

    @staticmethod
    def compiled(model: nn.Module, mode: str | None) -> nn.Module:
        """The model with ``torch.compile`` applied to what training and decoding run.

        Args:
            model: The model to compile.
            mode: The ``torch.compile`` mode, None for torch's default.

        Returns:
            The compiled model.
        """
        return cast(nn.Module, torch.compile(model, mode=mode) if mode else torch.compile(model))

    def setup_ema(self) -> AveragedModel | None:
        """An exponential moving average of the model's weights when ``ema_decay`` is set, otherwise None."""
        decay = self.config["ema_decay"]
        if decay is None:
            return None
        decay = float(decay)
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ema_decay must be between 0 and 1, got {decay}")
        self._ema_source = self.unwrapped_model
        ema = averaged_model(self._ema_source, decay)
        logger.info(f"Keeping a moving average of the weights (decay {decay}, every {self.config['ema_update_interval']} steps)")
        return ema

    def update_ema(self) -> None:
        """Fold the current weights into the moving average every ``ema_update_interval`` steps."""
        ema: AveragedModel | None = getattr(self, "ema", None)
        if ema is None:
            return
        if (self.global_step + 1) % int(self.config["ema_update_interval"]) == 0:
            ema.update_parameters(self._ema_source)

    def save_ema_copy(self, model_path: str, checkpoint_state: dict[str, Any]) -> None:
        """Write the averaged weights next to a model checkpoint as ``<name>_ema.ckpt``, with the same metadata."""
        ema: AveragedModel | None = getattr(self, "ema", None)
        if ema is None:
            return
        ema_path = str(Path(model_path).with_name(f"{Path(model_path).stem}_ema.ckpt"))
        ema_state = {
            **checkpoint_state,
            "state_dict": ema.module.state_dict(),
            "ema_decay": float(self.config["ema_decay"]),
            "ema_updates": int(ema.n_averaged.item()),
        }
        if Path(ema_path).is_file():
            Path(ema_path).unlink()
        torch.save(ema_state, ema_path)
        logger.info(f"Saved the averaged weights to {ema_path}")
        if S3FileHandler._aichor_enabled():
            self.s3.upload(ema_path, S3FileHandler.convert_to_s3_output(ema_path))
        self._log_checkpoint_artifact(ema_path, artifact_path="checkpoints")

    def prepare_extra_modules(self) -> None:
        """Prepare modules trained alongside `self.model` with the accelerator."""
        return None

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        """The parameters to clip the gradients of."""
        parameters: Iterable[nn.Parameter] = self.model.parameters()
        return parameters

    def set_train_mode(self, training: bool) -> None:
        """Switch the model between training and evaluation mode."""
        self.model.train(training)

    def load_checkpoint_state(self, checkpoint: dict[str, Any]) -> None:
        """Restore state that `save_model` added to the checkpoint besides the model's."""
        return None

    @abstractmethod
    def forward(self, batch: Batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass for the model to calculate loss."""
        ...

    def training_loss(self, batch: Batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The training step's loss, under the mixed-precision autocast.

        Accelerate applies autocast only inside the prepared model's ``forward``. A loss that calls the model's other
        methods, as InstaNovo+'s diffusion loss does, would otherwise run in float32 whatever ``mixed_precision`` says.
        """
        with self.accelerator.autocast():
            return self.forward(batch)

    @abstractmethod
    def get_predictions(self, batch: Batch) -> Predictions:
        """Decode a batch, and return the predictions with the batch's targets and the predictions' log probabilities."""
        ...

    def log_if_verbose(self, message: str, level: str = "info") -> None:
        """Log a message if verbose logging is enabled."""
        if self.enable_verbose_logging:
            if level == "info":
                logger.info(message)
            elif level == "warning":
                logger.warning(message)
            elif level == "error":
                logger.error(message)
            elif level == "debug":
                logger.debug(message)
            else:
                raise ValueError(f"Invalid level: {level}")

    def setup_metrics(self) -> Metrics:
        """Setup the metrics."""
        return metrics_from_config(self.residue_set, self.config["model"])

    def setup_accelerator(self) -> Accelerator:
        """Setup the accelerator."""
        timeout = timedelta(seconds=self.config["timeout"])
        validate_and_configure_device(self.config)
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=self.ddp_find_unused_parameters)

        accelerator = Accelerator(
            cpu=self.config["force_cpu"],
            mixed_precision=mixed_precision(self.config),
            gradient_accumulation_steps=self.config["grad_accumulation"],
            dataloader_config=DataLoaderConfiguration(split_batches=True),
            kwargs_handlers=[InitProcessGroupKwargs(timeout=timeout), ddp_kwargs],
        )

        device = accelerator.device  # Important, this forces ranks to choose a device.

        if accelerator.num_processes > 1:
            set_rank(accelerator.local_process_index)

        if accelerator.is_main_process:
            logger.info(f"Python version: {sys.version}")
            logger.info(f"Torch version: {torch.__version__}")
            logger.info(f"CUDA version: {torch.version.cuda}")
            logger.info(f"Training with {accelerator.num_processes} devices")
            logger.info(f"Per-device batch size: {self.config['train_batch_size']}")
            logger.info(f"Gradient accumulation steps: {self.config['grad_accumulation']}")
            effective_batch_size = self.config["train_batch_size"] * accelerator.num_processes * self.config["grad_accumulation"]
            logger.info(f"Effective batch size: {effective_batch_size}")

        logger.info(f"Using device: {device}")

        return accelerator

    def build_dataloaders(self, train_dataset: Dataset | IterableDataset, valid_dataset: Dataset) -> TrainValid[torch.utils.data.DataLoader]:
        """Setup the dataloaders."""
        processors = self.setup_data_processors()
        train_processor, valid_processor = processors.train, processors.valid

        valid_processor.add_metadata_columns(["prediction_id"])
        if self.using_validation_groups:
            valid_processor.add_metadata_columns(["validation_group"])

        if self.config["use_shuffle_buffer"]:
            buffer_size = self.config["shuffle_buffer_size"]
            # Every shard feeding the buffer keeps a decoded Parquet batch in memory in each worker.
            train_dataset = train_dataset.shuffle(
                buffer_size=buffer_size,
                # The same on every process, as datasets needs for a shuffled, node-split dataset.
                seed=42 if self.config["seed"] is None else int(self.config["seed"]),
                max_buffer_input_shards=self.config["shuffle_buffer_input_shards"],
            )

        train_dataset = train_dataset.map(
            train_processor.process_row,
        )
        valid_dataset = valid_processor.process_dataset(valid_dataset)

        pin_memory = self.config["pin_memory"]
        if self.accelerator.device == torch.device("cpu") or self.config["mps"]:
            pin_memory = False
        num_workers = self.config["num_workers"]
        start_method = dataloader_start_method(self.config, num_workers)
        # Scale batch size by number of processes when using split_batches
        train_dataloader = torch.utils.data.DataLoader(
            cast(torch.utils.data.Dataset, train_dataset),
            batch_size=self.config["train_batch_size"] * self.accelerator.num_processes,
            collate_fn=train_processor.collate_fn,
            num_workers=num_workers,
            multiprocessing_context=start_method,
            pin_memory=pin_memory,
            prefetch_factor=self.config["prefetch_factor"],
            drop_last=True,
        )
        valid_dataloader = torch.utils.data.DataLoader(
            cast(torch.utils.data.Dataset, valid_dataset),
            batch_size=self.config["predict_batch_size"] * self.accelerator.num_processes,
            collate_fn=valid_processor.collate_fn,
            num_workers=num_workers,
            multiprocessing_context=start_method,
            pin_memory=pin_memory,
            prefetch_factor=self.config["prefetch_factor"],
            drop_last=False,
        )
        return TrainValid(train=train_dataloader, valid=valid_dataloader)

    def setup_scheduler(self) -> torch.optim.lr_scheduler.LRScheduler:
        """Setup the learning rate scheduler.

        Returns:
            The learning rate scheduler
        """
        # Note: if split_batches is False, the scheduler will be called num_processes times
        # in each optimizer step. Therefore, we need to scale the scheduler steps by num_processes.
        # Default is split_batches is True
        if self.config["lr_scheduler"] == "warmup":
            warmup_steps = self.config["warmup_iters"]  # * num_processes
            return WarmupScheduler(self.optimizer, warmup_steps)
        elif self.config["lr_scheduler"] == "cosine":
            # Scale max_iters based on accumulation
            # train_dataloader is already scaled by num_processes
            max_iters = self.config["training_steps"]  # * num_processes
            warmup_steps = self.config["warmup_iters"]  # * num_processes
            return CosineWarmupScheduler(self.optimizer, warmup_steps, max_iters)
        else:
            raise ValueError(f"Unknown lr_scheduler type '{self.config['lr_scheduler']}'")

    def setup_tracking(self) -> None:
        """Setup MLFlow experiment tracking and log run metadata."""
        if not self.accelerator.is_main_process or not self.config["mlflow_enabled"]:
            self.tracker: MLFlowTracker | None = None
            return

        self.tracker = create_tracker(
            config=self.config,
            run_name=self.run_id,
        )

        self.tracker.log_hparams({str(k): v for k, v in self.config.items() if isinstance(v, (int, float, str))}, {})
        self.tracker.log_param("started_by", get_user())
        if self.metrics is not None:
            self.tracker.log_params(self.metrics.settings())
        self.tracker.log_text("configs/hydra_config_resolved.yaml", OmegaConf.to_yaml(self.config, resolve=True))

        log_started_manifest(self.tracker)
        log_provenance(
            self.tracker,
            environment_params(self.accelerator) | code_params() | model_params(self.model, self.residue_set) | self._provenance,
        )

        if S3FileHandler._aichor_enabled():
            self._log_aichor_metadata()

    def _log_aichor_metadata(self, commit_id_length: int = 7) -> None:
        """Log AIchor-specific metadata to the tracker.

        Called when AICHOR_EXPERIMENT_ID is set, other VCS/AIchor env vars are
        treated as best-effort and missing fields are skipped rather than
        crashing the run.
        """
        assert self.tracker is not None

        commit_msg = os.environ.get("VCS_COMMIT_MESSAGE")
        commit_sha = os.environ.get("VCS_SHA")
        if commit_msg is not None and commit_sha:
            git_commit_msg = commit_msg.removeprefix("exp:").removeprefix(" ")
            commit_short_hash = commit_sha[:commit_id_length]
            self.tracker.log_param("git.commit_message", f"{git_commit_msg} ({commit_short_hash})")
        else:
            logger.debug("Skipping git.commit_message: VCS_COMMIT_MESSAGE or VCS_SHA not set")

        project_id = os.environ.get("AICHOR_PROJECT_ID")
        if project_id:
            experiment_id = os.environ["AICHOR_EXPERIMENT_ID"]
            url = f"https://web.aichor.ai/projects/{project_id}/experiments/{experiment_id}?view=logs"
            self.tracker.log_param("aichor.experiment_url", url)
        else:
            logger.debug("Skipping aichor.experiment_url: AICHOR_PROJECT_ID not set")

    def _get_dataset_config_name(self) -> str | None:
        """Get the dataset config name from Hydra's config composition.

        When using `dataset=massivekb`, this returns "massivekb".

        Tries multiple methods:
        1. Explicit "name" field in dataset config
        2. Hydra's runtime config (if available)
        3. Returns None to fall back to path-based naming

        Returns:
            The dataset config name or None if not available
        """
        try:
            dataset_config = self.config["dataset"]

            # Method 1: Check for explicit name field in dataset config
            if isinstance(dataset_config, DictConfig):
                for key in ["name", "_name"]:
                    if key in dataset_config:
                        name = dataset_config[key]
                        if isinstance(name, str) and name:
                            return name

            # Method 2: Try HydraConfig singleton (available during Hydra run)
            try:
                from hydra.core.hydra_config import HydraConfig

                if HydraConfig.initialized():
                    choices = HydraConfig.get().runtime.choices
                    if "dataset" in choices:
                        return str(choices["dataset"])
            except Exception:
                pass

        except Exception:
            pass

        return None

    def _log_datasets_to_tracker(self, train_size: int, valid_size: int) -> None:
        """Log dataset metadata to the experiment tracker.

        Training datasets (typically streaming IterableDataset) are
        logged as metadata only. Validation datasets (in-memory
        HuggingFace Dataset) are logged via
        ``mlflow.data.from_huggingface`` for full schema/digest
        tracking.

        Sample counts:

        - **Training**: prefer ``len(self.train_dataset)`` so any
          residue/charge filter applied to the HF dataset by
          ``load_datasets`` is reflected. With ``lazy_loading=True``
          (default) ``self.train_dataset`` is an ``IterableDataset``
          with no ``__len__`` — fall back to the supplied ``train_size``
          (= ``len(train_sdf)`` pre-filter) and label the log line
          accordingly.
        - **Validation**: prefer ``len(self.valid_dataset)`` — the
          in-memory HF dataset reflects ``valid_subset`` and the
          residue/charge filter. Falls back to ``valid_size`` if
          ``__len__`` raises.
        """
        if not self.accelerator.is_main_process or self.tracker is None:
            return

        dataset_config = self.config["dataset"]
        dataset_config_name = self._get_dataset_config_name()

        try:
            train_path = dataset_config["train_path"]
            train_name = f"train_{dataset_config_name}" if dataset_config_name else get_dataset_name_from_path(train_path, prefix="train")

            # ``self.train_dataset`` is the HF dataset after residue/charge
            # filtering. With lazy_loading=True it's an IterableDataset
            # with no ``__len__`` — fall back to the pre-filter SDF count.
            try:
                actual_train_size = len(cast(Sized, self.train_dataset))
                train_size_is_filtered = True
            except TypeError:
                actual_train_size = train_size
                train_size_is_filtered = False

            self.tracker.log_dataset(
                context="training",
                name=train_name,
                source=str(train_path),
                num_samples=actual_train_size,
            )
            train_label = "samples" if train_size_is_filtered else "pre-filter samples"
            logger.info(f"Logged training dataset '{train_name}' to tracker ({actual_train_size:,} {train_label})")

            valid_path = dataset_config["valid_path"]
            if isinstance(valid_path, (dict, DictConfig)):
                valid_name = "valid_grouped"
                valid_source = "grouped"
            else:
                valid_name = f"valid_{dataset_config_name}" if dataset_config_name else get_dataset_name_from_path(valid_path, prefix="valid")
                valid_source = str(valid_path)

            # ``self.valid_dataset`` is the in-memory HF dataset *after*
            # valid_subset reduction and residue/charge filtering — its
            # length matches what the validation loop actually iterates.
            try:
                actual_valid_size = len(self.valid_dataset)
            except TypeError:
                actual_valid_size = valid_size

            self.tracker.log_hf_dataset(
                data=self.valid_dataset,
                context="validation",
                name=valid_name,
                source=valid_source,
                num_samples=actual_valid_size,
            )
            logger.info(f"Logged validation dataset '{valid_name}' to tracker ({actual_valid_size:,} samples)")

            if isinstance(valid_path, (dict, DictConfig)):
                valid_group_params = {f"dataset.validation.group.{group_name}": str(group_path) for group_name, group_path in valid_path.items()}
                self.tracker.log_params(valid_group_params)
                logger.info(f"Logged {len(valid_path)} validation dataset group paths to tracker")

        except Exception as e:
            logger.warning(f"Failed to log datasets to tracker: {e}")

    def load_datasets(self) -> LoadedDatasets:
        """Load the training and validation datasets.

        Returns:
            The training and validation datasets (streaming when the data is read lazily), and the
            number of rows each was loaded with
        """
        validation_group_mapping = None
        dataset_config = self.config["dataset"]
        exclude_paths = dataset_config.get("exclude_rows_path", None)
        excluded_rows = None
        if exclude_paths:
            exclude_paths = [exclude_paths] if isinstance(exclude_paths, str) else [str(path) for path in exclude_paths]
            excluded_rows, self._exclude_rows_params = read_excluded_rows(
                exclude_paths,
                self.s3,
                training_files=_training_file_paths(dataset_config),
                allow_other_files=dataset_config.get("exclude_rows_allow_other_files", False),
            )
            logger.info(
                f"Leaving out {self._exclude_rows_params['dataset.exclude_rows.unique_rows']:,d} training rows listed in {', '.join(exclude_paths)}."
            )
        try:
            logger.info("Loading training dataset...")
            train_sdf = SpectrumDataFrame.load(
                source=dataset_config["train_path"],
                source_type=dataset_config.get("source_type", "default"),
                lazy=dataset_config.get("lazy_loading", True),
                is_annotated=True,
                shuffle=True,
                partition=dataset_config.get("train_partition", None),
                column_mapping=dataset_config.get("column_remapping", None),
                max_shard_size=dataset_config.get("max_shard_size", 100_000),
                preshuffle_across_shards=dataset_config.get("preshuffle_shards", False),
                verbose=dataset_config.get("verbose_loading", True),
                exclude_rows=excluded_rows,
            )
            if excluded_rows is not None:
                self._exclude_rows_params["dataset.exclude_rows.dropped"] = train_sdf.excluded_rows
                logger.info(f"Left out {train_sdf.excluded_rows:,d} training rows; {len(train_sdf):,d} remain.")

            valid_path = dataset_config["valid_path"]
            if valid_path is not None:
                if OmegaConf.is_dict(valid_path):
                    logger.info("Found grouped validation datasets.")
                    validation_group_mapping = _get_filepath_mapping(valid_path)
                    _valid_path = list(valid_path.values())
                else:
                    _valid_path = valid_path
            else:
                _valid_path = dataset_config["train_path"]

            logger.info("Loading validation dataset...")
            valid_sdf = SpectrumDataFrame.load(
                _valid_path,
                lazy=dataset_config.get("lazy_loading", True),
                is_annotated=True,
                shuffle=False,
                partition=dataset_config.get("valid_partition", None),
                column_mapping=dataset_config.get("column_remapping", None),
                max_shard_size=dataset_config.get("max_shard_size", 100_000),
                add_source_file_column=True,  # used to track validation groups
                verbose=dataset_config.get("verbose_loading", True),
            )
        except ValueError as e:
            # More descriptive error message in predict mode.
            if str(e).startswith(ANNOTATION_ERROR):
                raise ValueError("The sequence column is missing annotations, are you trying to run de novo prediction? Add the --denovo flag") from e
            else:
                raise

        # Split data if needed
        if dataset_config["valid_path"] is None:
            logger.info("Validation path not specified, generating from training set.")
            sequences = list(train_sdf.get_unique_sequences())
            sequences = sorted({DataProcessor.remove_modifications(x) for x in sequences})
            train_unique, valid_unique = train_test_split(
                sequences,
                test_size=dataset_config["valid_subset_of_train"],
                random_state=42,
            )
            train_unique = set(train_unique)
            valid_unique = set(valid_unique)

            train_sdf.filter_rows(lambda row: DataProcessor.remove_modifications(row[ANNOTATED_COLUMN]) in train_unique)
            valid_sdf.filter_rows(lambda row: DataProcessor.remove_modifications(row[ANNOTATED_COLUMN]) in valid_unique)

            # Save splits
            if self.accelerator.is_main_process:
                split_path = os.path.join(self.config["model_save_folder_path"], "splits.csv")
                os.makedirs(os.path.dirname(split_path), exist_ok=True)
                splits_df = pl.DataFrame(
                    {
                        ANNOTATED_COLUMN: list(train_unique) + list(valid_unique),
                        "split": ["train"] * len(train_unique) + ["valid"] * len(valid_unique),
                    }
                )
                self.s3.upload_to_s3_wrapper(splits_df.write_csv, split_path)
                logger.info(f"Data splits saved to {split_path}")

        # Training spectra and peptides per residue, for plotting recall against training data and
        # for the checkpoint, so prediction runs can plot it too. One pass over the training labels.
        self.train_residue_counts = None
        if self.config["count_training_residues"] and self.accelerator.is_main_process:
            self.train_residue_counts = residue_training_counts(train_sdf.get_sequence_counts(), self.residue_set)
            logger.info(f"Counted training spectra for {self.train_residue_counts.height:,d} residues.")
        registry_source = dataset_config.get("peptide_registry", None)
        if registry_source:
            self.check_peptide_registry(train_sdf, registry_source, dataset_config.get("peptide_registry_unregistered", "warn"))

        train_ds = train_sdf.to_dataset(force_unified_schema=True)
        valid_ds = valid_sdf.to_dataset(in_memory=True)

        # Sample subsets if needed. Under lazy loading the training set is an IterableDataset, which has
        # no train_test_split, so take a prefix of the requested size instead.
        train_subset = self.config["train_subset"]
        if train_subset < 1.0:
            logger.info(f"Subsampling training set to {train_subset:.1%}")
            if isinstance(train_ds, Dataset):
                train_ds = train_ds.train_test_split(test_size=train_subset, seed=42)["test"]
            else:
                train_ds = train_ds.take(max(1, int(len(train_sdf) * train_subset)))

        valid_subset = self.config["valid_subset"]
        if valid_subset < 1.0:
            valid_ds = valid_ds.train_test_split(test_size=valid_subset, seed=42)["test"]

        # The rows each data check drops are counted for the tracker, on the process that logs them.
        checks = DataCheckCounts()
        count_checks = self.accelerator.is_main_process and self.config["mlflow_enabled"]
        splits = {"training": train_sdf, "validation": valid_sdf}
        for split, sdf in splits.items():
            checks.read(split, len(sdf))
        # Labels dropped by an earlier check, so each dropped row is counted under one check only.
        dropped_labels: set[str] = set()

        def count_dropped(check: str, labels: set[str]) -> None:
            """Count, in each split, the rows a check drops for their label."""
            labels = labels - dropped_labels
            dropped_labels.update(labels)
            if not count_checks:
                return
            for split, sdf in splits.items():
                rows = sdf.count_rows(pl.col(ANNOTATED_COLUMN).is_in(sorted(labels))) if labels else 0
                checks.dropped(split, check, rows)

        def count_charge_dropped(split: str, sdf: SpectrumDataFrame, max_charge: int) -> None:
            """Count the rows of a split the charge check drops, among those no earlier check dropped."""
            if count_checks:
                charge = pl.col(PrecursorCharge.COLUMN_NAME)
                out_of_range = charge.is_null() | (charge <= 0) | (charge > max_charge)
                not_dropped = ~pl.col(ANNOTATED_COLUMN).is_in(sorted(dropped_labels))
                checks.dropped(split, CHARGE_OUT_OF_RANGE, sdf.count_rows(not_dropped & out_of_range))

        # Check residues
        if dataset_config.get("perform_data_checks", True):
            logger.info(f"Checking for unknown residues in {len(train_sdf) + len(valid_sdf):,d} rows.")
            supported_residues = set(self.residue_set.vocab)
            supported_residues.update(self.residue_set.encodable_remapping_keys)
            # Each distinct label is tokenized once, for every check below.
            tokenized = {
                sequence: self.residue_set.tokenize(sequence) for sequence in train_sdf.get_unique_sequences() | valid_sdf.get_unique_sequences()
            }
            # No vocabulary has C-terminal tokens, so these labels can't be learned. Drop them first, so
            # their modifications are not reported again as unsupported residues below.
            c_terminal = {sequence for sequence, tokens in tokenized.items() if ResidueSet.has_c_terminal_modification(tokens)}
            if c_terminal:
                examples = ", ".join(sorted(c_terminal)[:5])
                logger.warning(
                    f"{len(c_terminal):,d} peptides have a C-terminal modification, e.g. {examples}, "
                    "which no vocabulary can express. Their rows will be dropped."
                )
                c_terminal_filter = ExcludedSequencesFilter(c_terminal)
                train_ds = train_ds.filter(c_terminal_filter)
                valid_ds = valid_ds.filter(c_terminal_filter)
                tokenized = {sequence: tokens for sequence, tokens in tokenized.items() if sequence not in c_terminal}
            count_dropped(C_TERMINAL_MODIFICATION, c_terminal)
            data_residues = {residue for tokens in tokenized.values() for residue in tokens}
            unsupported = {sequence: residues for sequence, tokens in tokenized.items() if (residues := set(tokens) - supported_residues)}
            if unsupported:
                for residue, meaning in sorted(ambiguous_residue_codes(data_residues - supported_residues).items()):
                    logger.warning(f"Labels use the ambiguous amino acid code {residue} ({meaning}). These rows will be dropped.")
                logger.warning(f"Found {len(data_residues - supported_residues):,d} unsupported residues! These rows will be dropped.")
                self.log_if_verbose(f"New residues found: \n{data_residues - supported_residues}")
                self.log_if_verbose(f"Residues supported: \n{supported_residues}")

                train_ds = train_ds.filter(ExcludedSequencesFilter(set(unsupported)))
                valid_ds = valid_ds.filter(ExcludedSequencesFilter(set(unsupported)))
            count_dropped(AMBIGUOUS_RESIDUE, {sequence for sequence, residues in unsupported.items() if ambiguous_residue_codes(residues)})
            count_dropped(UNSUPPORTED_RESIDUE, set(unsupported))

            misplaced = {sequence for sequence, tokens in tokenized.items() if ResidueSet.has_misplaced_n_terminal_modification(tokens)}
            if misplaced:
                action = dataset_config.get("misplaced_n_terminal_modifications", "drop")
                examples = ", ".join(sorted(misplaced)[:5])
                message = f"{len(misplaced):,d} peptides have an N-terminal modification after the first residue, e.g. {examples}."
                if action == "raise":
                    raise ValueError(f"{message} Fix these labels, or set dataset.misplaced_n_terminal_modifications=drop to skip them.")
                if action != "drop":
                    raise ValueError(f"dataset.misplaced_n_terminal_modifications must be 'drop' or 'raise', not {action!r}.")
                # Inference never places an N-terminal modification there, so these labels can't be learned.
                logger.warning(f"{message} Their rows will be dropped.")
                train_ds = train_ds.filter(ExcludedSequencesFilter(misplaced))
                valid_ds = valid_ds.filter(ExcludedSequencesFilter(misplaced))
            count_dropped(MISPLACED_N_TERMINAL_MODIFICATION, misplaced)

            logger.info("Checking charge values...")
            # Charges the model has embeddings for: 1 to model.max_charge.
            max_charge = self.config.model["max_charge"]
            charge_filter = ChargeRangeFilter(max_charge)
            if out_of_range := train_sdf.out_of_range_counts(1, max_charge, PrecursorCharge.COLUMN_NAME):
                logger.warning(f"{_describe_charges(out_of_range, max_charge, 'training')} These rows will be dropped.")
                train_ds = train_ds.filter(charge_filter)
                count_charge_dropped("training", train_sdf, max_charge)
            else:
                checks.dropped("training", CHARGE_OUT_OF_RANGE, 0)

            if out_of_range := valid_sdf.out_of_range_counts(1, max_charge, PrecursorCharge.COLUMN_NAME):
                logger.warning(f"{_describe_charges(out_of_range, max_charge, 'validation')} These rows will be dropped.")
                valid_ds = valid_ds.filter(charge_filter)
                count_charge_dropped("validation", valid_sdf, max_charge)
            else:
                checks.dropped("validation", CHARGE_OUT_OF_RANGE, 0)

            # Check that annotations agree with the precursor m/z, within `model.precursor_tolerance_ppm`.
            if dataset_config.get("validate_precursor_mass", False):
                tolerance_ppm = self.config["model"]["precursor_tolerance_ppm"]
                logger.info(f"Validating precursor mass against annotations (tolerance {tolerance_ppm} ppm)...")
                metrics = metrics_from_config(self.residue_set, self.config["model"])
                num_matches = train_sdf.validate_precursor_mass(metrics, tolerance_ppm=tolerance_ppm)
                logger.info(f" - {num_matches:,d} of {len(train_sdf):,d} training rows match their precursor mass")
                checks.mismatched_precursor_mass("training", len(train_sdf) - num_matches)

        self._provenance.update(checks.params())

        # Create validation groups
        # Initialize validation groups if needed
        if validation_group_mapping is not None:
            logger.info("Computing validation groups.")
            validation_groups = [validation_group_mapping.get(row.get("source_file"), "no_group") for row in valid_ds]
            valid_ds = valid_ds.add_column("validation_group", validation_groups)

            logger.info("Sequences per validation group:")
            group_counts = Counter(validation_groups)
            for group, count in group_counts.items():
                logger.info(f" - {group}: {count:,d}")

            self.using_validation_groups = True
        else:
            self.using_validation_groups = False

        # Force add a unique prediction_id column
        # This will be used to order predictions and remove duplicates
        valid_ds = valid_ds.add_column("prediction_id", np.arange(len(valid_ds)), feature=Value("int32"))

        # Keep track of the train_sdf directory so it isn't garbage collected
        self._train_sdf = train_sdf

        return LoadedDatasets(train=train_ds, valid=valid_ds, train_rows=len(train_sdf), valid_rows=len(valid_sdf))

    def check_peptide_registry(self, train_sdf: SpectrumDataFrame, registry_source: str, unregistered: str = "warn") -> None:
        """Check the training peptides against the peptide registry.

        Raises a ValueError if the registry holds out a training peptide for validation or test. Training peptides
        missing from the registry mean the registry predates the training data: ``unregistered`` is ``warn`` to log
        them, or ``error`` to raise. Peptides are compared without modifications and with I as L. The main process
        runs the check and the others wait for its result.
        """
        if unregistered not in UNREGISTERED_ACTIONS:
            raise ValueError(f"`dataset.peptide_registry_unregistered` is {unregistered!r}; use one of {', '.join(UNREGISTERED_ACTIONS)}.")

        outcome: list[Any] = [None]
        if self.accelerator.is_main_process:
            try:
                logger.info(f"Checking the training peptides against the peptide registry {registry_source}...")
                start = time.perf_counter()
                registry = fetch_registry(registry_source, self.s3)
                overlap = find_held_out_peptides(train_sdf.get_unique_sequences_series(), registry.path)
                logger.info(
                    f"Peptide registry revision {registry.revision or 'n/a'} (sha256 {registry.sha256[:12]}): "
                    f"{overlap.num_registered:,d} of {overlap.num_peptides:,d} training peptides are in it, "
                    f"{len(overlap.held_out):,d} of them in a validation or test split ({time.perf_counter() - start:.1f}s)."
                )
                self._peptide_registry_params = {
                    "dataset.peptide_registry.source": registry_source,
                    "dataset.peptide_registry.revision": registry.revision or "",
                    "dataset.peptide_registry.sha256": registry.sha256,
                    "dataset.peptide_registry.training_peptides": overlap.num_peptides,
                    "dataset.peptide_registry.unregistered": overlap.num_unregistered,
                }

                if overlap.held_out:
                    outcome = [
                        ValueError(
                            f"{len(overlap.held_out):,d} training peptides are validation or test peptides in the peptide registry "
                            f"{registry_source}, e.g. {', '.join(overlap.held_out[:NUM_EXAMPLES])}. Remove them from the training set. "
                            "To train on data outside InstaNovo's corpus, set `dataset.peptide_registry` to null."
                        )
                    ]
                elif overlap.num_unregistered:
                    message = (
                        f"{overlap.num_unregistered:,d} of {overlap.num_peptides:,d} training peptides are not in the peptide registry "
                        f"{registry_source}, e.g. {', '.join(overlap.unregistered_examples)}, so the registry predates this training data. "
                        "Assign them a split with scripts/splitting/split_labelled_data.py, publish the registry, and point "
                        "`dataset.peptide_registry` at the new revision."
                    )
                    if unregistered == "error":
                        outcome = [ValueError(message)]
                    else:
                        logger.warning(message)
                        if overlap.num_unregistered > overlap.num_peptides / 2:
                            logger.warning("Most training peptides are not in the registry, so the check says little about this data.")
            except Exception as error:
                outcome = [error]

        outcome = broadcast_object_list(outcome, from_process=0)
        if outcome[0] is not None:
            raise outcome[0]

    def _log_training_data_to_tracker(self) -> None:
        """Record the peptide registry the training peptides were checked against and the row lists left out."""
        params = {**self._peptide_registry_params, **self._exclude_rows_params}
        if self.accelerator.is_main_process and self.tracker is not None and params:
            try:
                self.tracker.log_params(params)
            except Exception as e:
                logger.warning(f"Failed to log the training data parameters to the tracker: {e}")

    def print_sample_batch(self) -> None:
        """Print a sample batch of the training data."""
        if self.accelerator.is_main_process:
            sample_batch = next(iter(self.train_dataloader))
            logger.info("Sample batch:")
            for key, value in sample_batch.items():
                if isinstance(value, torch.Tensor):
                    value_shape = value.shape
                    value_type = value.dtype
                else:
                    value_shape = len(value)
                    value_type = type(value)

                logger.info(f" - {key}: {value_type}, {value_shape}")

    def get_model_input_example(self) -> np.ndarray | None:
        """Get a sample input example for model signature inference.

        Returns a numpy array (spectra tensor) from the validation dataloader
        that can be used as an input_example for MLFlow model logging. This
        enables automatic model signature inference.

        Note: Only returns the primary 'spectra' input as a numpy array since
        MLFlow's PyTorch flavor works best with simple numpy array inputs.

        See: https://www.mlflow.org/docs/latest/ml/model/signatures/

        Returns:
            Numpy array of spectra, or None if unavailable
        """
        try:
            # Get a batch from validation dataloader
            sample_batch = next(iter(self.valid_dataloader))

            # Return spectra as numpy array (primary input tensor)
            if "spectra" in sample_batch:
                spectra = sample_batch["spectra"]
                if isinstance(spectra, torch.Tensor):
                    # Take first sample only, move to CPU, convert to numpy
                    sample: np.ndarray = spectra[:1].cpu().numpy()
                    return sample
                elif isinstance(spectra, np.ndarray):
                    return spectra[:1]

            return None
        except Exception as e:
            logger.debug(f"Could not get model input example: {e}")
            return None

    def _log_checkpoint_artifact(self, local_path: str, artifact_path: str) -> None:
        """Log a checkpoint file or directory to MLflow when enabled."""
        if self.tracker is None or not self.config["mlflow_log_checkpoints"]:
            return
        self.tracker.log_artifact(local_path, artifact_path=artifact_path)

    def validation_due(self) -> bool:
        """Whether this step validates: every `steps_per_validation` steps, and at the last step."""
        step = self.global_step + 1
        return bool(step % self.steps_per_validation == 0 or step == self.total_steps)

    def checkpoint_due(self) -> bool:
        """Whether this step writes a checkpoint: every `steps_per_checkpoint` steps and at the last step, unless `save_model` is off."""
        step = self.global_step + 1
        return bool(self.config["save_model"]) and (step % self.steps_per_checkpoint == 0 or step == self.total_steps)

    def save_accelerator_state(self, is_best_checkpoint: bool = False) -> None:
        """Save the accelerator state."""
        checkpoint_dir = self.config["model_save_folder_path"]

        if self.config["keep_accelerator_every_interval"]:
            checkpoint_path = os.path.join(
                checkpoint_dir,
                "accelerator_state",
                f"epoch_{self.epoch}_step_{self.global_step + 1}",
            )
        else:
            checkpoint_path = os.path.join(checkpoint_dir, "accelerator_state", "latest")
            if self.accelerator.is_main_process and Path(checkpoint_path).exists() and Path(checkpoint_path).is_dir():
                shutil.rmtree(checkpoint_path)

        if self.accelerator.is_main_process:
            os.makedirs(checkpoint_path, exist_ok=True)

        self.accelerator.save_state(checkpoint_path)
        ema: AveragedModel | None = getattr(self, "ema", None)
        if ema is not None and self.accelerator.is_main_process:
            torch.save(ema.state_dict(), os.path.join(checkpoint_path, EMA_STATE_FILE))

        logger.info(f"Saved accelerator state to {checkpoint_path}")
        # Every process writes its random state into the folder, so all must finish before it is uploaded or removed.
        self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process and S3FileHandler._aichor_enabled():
            for file in os.listdir(checkpoint_path):
                self.s3.upload(
                    os.path.join(checkpoint_path, file),
                    S3FileHandler.convert_to_s3_output(os.path.join(checkpoint_path, file)),
                )

        self._log_checkpoint_artifact(checkpoint_path, artifact_path=f"checkpoints/accelerator_state/{os.path.basename(checkpoint_path)}")

        # Save best checkpoint and upload to S3
        if is_best_checkpoint and self.accelerator.is_main_process:
            best_checkpoint_path = os.path.join(checkpoint_dir, "accelerator_state", "best")
            if Path(best_checkpoint_path).exists() and Path(best_checkpoint_path).is_dir():
                shutil.rmtree(best_checkpoint_path)

            os.makedirs(best_checkpoint_path, exist_ok=True)

            for file in os.listdir(checkpoint_path):
                full_file = os.path.join(checkpoint_path, file)
                best_file = os.path.join(best_checkpoint_path, file)
                shutil.copy(full_file, best_file)
                if S3FileHandler._aichor_enabled():
                    self.s3.upload(
                        full_file,
                        S3FileHandler.convert_to_s3_output(best_file),
                    )

            self._log_checkpoint_artifact(best_checkpoint_path, artifact_path="checkpoints/accelerator_state/best")

        if self.config["keep_accelerator_every_interval"]:
            self.remove_uploaded_copy(checkpoint_path)

    def remove_uploaded_copy(self, path: str) -> None:
        """Delete a checkpoint file or folder from local disk once it is uploaded to the bucket."""
        if not (self.accelerator.is_main_process and S3FileHandler._aichor_enabled() and self.s3.s3 is not None):
            return
        local = Path(path)
        if local.is_dir():
            shutil.rmtree(local)
        elif local.is_file():
            local.unlink()
        else:
            return
        logger.info(f"Removed the local copy of {path}, the bucket keeps it")

    def check_if_best_checkpoint(self) -> bool:
        """Check if the last validation metric is the best metric."""
        if self.config["checkpoint_metric"] is None:
            return False

        if self.last_validation_metric is None or np.isnan(self.last_validation_metric):
            # A validation without a value for the metric can't be compared, so it is never the best.
            return False

        if self.best_checkpoint_metric is None:
            self.best_checkpoint_metric = self.last_validation_metric
            return True

        if self.config["checkpoint_metric_mode"] == "min":
            is_best = self.last_validation_metric <= self.best_checkpoint_metric
        elif self.config["checkpoint_metric_mode"] == "max":
            is_best = self.last_validation_metric >= self.best_checkpoint_metric
        else:
            raise ValueError(f"Unknown checkpoint metric mode: {self.config['checkpoint_metric_mode']}")

        if is_best:
            self.best_checkpoint_metric = self.last_validation_metric

        return is_best

    def load_accelerator_state(self) -> None:
        """Load the accelerator state."""
        checkpoint_path = self.config["resume_accelerator_state"]
        if checkpoint_path is None:
            return

        if not os.path.isdir(checkpoint_path) and not checkpoint_path.startswith("s3://"):
            raise ValueError(f"Accelerator state should be a directory of state files, got {checkpoint_path}")

        if S3FileHandler._aichor_enabled() and checkpoint_path.startswith("s3://"):
            if self.accelerator.is_main_process:
                local_path = os.path.join(self.s3.temp_dir.name, "accelerator_state")
                os.makedirs(local_path, exist_ok=True)
                logger.info(f"Downloading checkpoint files from {checkpoint_path} to {local_path}")

                # Download all files from the checkpoint folder
                checkpoint_files = self.s3.listdir(checkpoint_path)
                logger.info(f"Found {len(checkpoint_files)} files")
                for file in checkpoint_files:
                    if file.endswith("/"):  # Skip subdirectories
                        continue
                    local_file = os.path.join(local_path, os.path.basename(file))
                    self.s3.download(f"s3://{file}", local_file)
            else:
                local_path = None

            checkpoint_path = broadcast_object_list([local_path])[0]
            logger.info(f"Received checkpoint path: {checkpoint_path}")

            assert checkpoint_path is not None, "Failed to broadcast accelerator state across ranks"

        # accelerate loads every state file with weights_only=True. The random states hold numpy scalars as well,
        # allowed only for this load rather than for the whole process.
        from numpy._core.multiarray import scalar

        with torch.serialization.safe_globals([scalar, np.dtypes.Float64DType]):
            self.accelerator.load_state(checkpoint_path)
        logger.info(f"Loaded accelerator state from {checkpoint_path}")

        ema: AveragedModel | None = getattr(self, "ema", None)
        if ema is not None:
            ema_file = os.path.join(checkpoint_path, EMA_STATE_FILE)
            if os.path.isfile(ema_file):
                ema.load_state_dict(torch.load(ema_file, map_location=self.accelerator.device, weights_only=True))
                logger.info(f"Loaded the moving average of the weights from {ema_file}")
            else:
                logger.warning(f"No {EMA_STATE_FILE} in {checkpoint_path}: the moving average restarts from the resumed weights")

    def load_model_state(self) -> None:
        """Load the model state from `resume_checkpoint_path`.

        The load is not strict, so that a checkpoint can be fine-tuned onto a different vocabulary or
        architecture. What it could not take from the checkpoint is recorded in `missing_state_keys`,
        `unexpected_state_keys` and `reinitialised_state_keys`, for a caller that needs every
        parameter trained.
        """
        checkpoint_path = self.config["resume_checkpoint_path"]
        if checkpoint_path is None:
            return
        self.reinitialised_state_keys = set()

        if os.path.isdir(checkpoint_path) and not checkpoint_path.startswith("s3://"):
            raise ValueError(f"Checkpoint path should be a file, got {checkpoint_path}")

        if self.accelerator.is_main_process:
            logger.info(f"Resuming model state from {checkpoint_path}")
            local_path = self.s3.get_local_path(checkpoint_path)
        else:
            local_path = None

        local_path = broadcast_object_list([local_path])[0]

        assert local_path is not None, "Failed to broadcast model state across ranks"

        # Loaded with weights_only=True: only tensors, containers and the OmegaConf types InstaNovo saves unpickle.
        model_data = load_checkpoint(local_path)
        model_state, model_residues, model_config = read_model_checkpoint(model_data)
        if self.accelerator.is_main_process and self.config["mlflow_enabled"]:
            self._provenance.update(checkpoint_params("resume", local_path, model_residues))

        # A residue's index in the vocabulary is its row in the vocabulary-sized layers, so the
        # vocabularies must match in order, not just as sets.
        checkpoint_vocab = ResidueSet(residue_masses=model_residues).vocab
        current_masses = self.residue_set.residue_masses
        mass_changes = {
            residue: (float(mass), float(current_masses[residue]))
            for residue, mass in model_residues.items()
            if residue in current_masses and float(mass) != float(current_masses[residue])
        }
        relabelled = {residue for residue, (old, new) in mass_changes.items() if abs(old - new) > RESIDUE_MASS_CHANGE_TOLERANCE_DA}
        if relabelled:
            logger.warning(
                f"Residues whose mass changed by more than {RESIDUE_MASS_CHANGE_TOLERANCE_DA} Da are treated as new residues "
                f"(checkpoint, config): { {residue: mass_changes[residue] for residue in sorted(relabelled)} }"
            )
            # Renamed so that no configured token matches them, and their rows aren't carried over.
            checkpoint_vocab = [f"{token} (checkpoint)" if token in relabelled else token for token in checkpoint_vocab]
        small_changes = {residue: change for residue, change in mass_changes.items() if residue not in relabelled}
        if small_changes:
            logger.warning(f"Checkpoint residue masses differ slightly from the configured ones (checkpoint, config): {small_changes}")

        if checkpoint_vocab != self.residue_set.vocab:
            logger.warning(
                f"Checkpoint vocabulary differs from the configured one: {describe_vocab_change(checkpoint_vocab, self.residue_set.vocab)}"
            )
            logger.warning("Updating model state to match the configured vocabulary.")
            model_state = self.update_vocab(model_state, checkpoint_vocab)

        model_state = self.update_model_state(model_state, model_config)

        result = self.model.load_state_dict(model_state, strict=False)
        self.missing_state_keys = set(result.missing_keys)
        self.unexpected_state_keys = set(result.unexpected_keys)
        if self.missing_state_keys:
            logger.warning(f"The checkpoint does not supply these parameters, which keep their initialisation: {sorted(self.missing_state_keys)}")
        if self.unexpected_state_keys:
            logger.warning(f"The model has no parameters for these checkpoint entries, which are ignored: {sorted(self.unexpected_state_keys)}")
        self.load_checkpoint_state(model_data)
        logger.info(f"Loaded model state from {local_path}")

    def update_model_state(self, model_state: dict[str, torch.Tensor], model_config: DictConfig | Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Update the model state."""
        return model_state

    def update_vocab(self, model_state: dict[str, torch.Tensor], checkpoint_vocab: list[Token]) -> dict[str, torch.Tensor]:
        """Update the vocabulary of the model."""
        # This should call `self._update_vocab` based on model implementation.
        raise NotImplementedError("Updating vocabulary is not implemented for the base trainer.")

    def _update_vocab(
        self,
        model_state: dict[str, torch.Tensor],
        target_layers: list[str],
        checkpoint_vocab: list[Token],
    ) -> dict[str, torch.Tensor]:
        """Fit the vocabulary-sized layers of a checkpoint to the configured vocabulary.

        Args:
            model_state: The checkpoint's state dict, updated in place.
            target_layers: The layers with one row per vocabulary entry.
            checkpoint_vocab: The checkpoint's vocabulary, in index order.

        `residue_conflict_resolution` in the config chooses how the rows are fitted:

        - `name`: each token in both vocabularies keeps its trained row, moved to its index in the
          configured vocabulary. Tokens new to the configured vocabulary get fresh rows: random
          weights, and a bias equal to the mean of the checkpoint's residue biases.
        - `random`: initialise every row fresh.
        - `delete`: drop the layers, which then keep the model's initialisation.

        Returns:
            The state dict, with the vocabulary-sized layers fitted to the configured vocabulary.

        Raises:
            ValueError: If a layer's row count doesn't match the checkpoint's vocabulary.
        """
        resolution = self.residue_conflict_resolution
        current_model_state = self.model.state_dict()
        hidden_size = self.config.model["dim_model"]

        fresh_tokens: list[str] = []
        if resolution == "name":
            checkpoint_tokens = set(checkpoint_vocab)
            fresh_tokens = [token for token in self.residue_set.vocab if token not in checkpoint_tokens]
            if fresh_tokens:
                logger.warning(f"Initialising rows for {len(fresh_tokens)} residues the checkpoint does not have: {fresh_tokens}")

        for layer in target_layers:
            if layer not in current_model_state:
                logger.warning(f"Layer {layer} not found in current model state.")
                continue
            tmp = torch.normal(
                mean=0,
                std=1.0 / np.sqrt(hidden_size),
                size=current_model_state[layer].shape,
                dtype=current_model_state[layer].dtype,
            )
            if "bias" in layer:
                tmp = torch.zeros_like(tmp)

            if resolution == "name" and layer in model_state:
                rows = model_state[layer]
                if rows.shape[0] != len(checkpoint_vocab):
                    raise ValueError(
                        f"{layer} has {rows.shape[0]} rows, but the checkpoint's residues and special tokens make "
                        f"{len(checkpoint_vocab)}, so its rows can't be matched to residues. Set "
                        "residue_conflict_resolution to random or delete to train these layers from scratch."
                    )
                if "bias" in layer:
                    special = set(self.residue_set.special_tokens)
                    residue_rows = [index for index, token in enumerate(checkpoint_vocab) if token not in special]
                    if residue_rows:
                        tmp = torch.full_like(tmp, float(rows[residue_rows].float().mean()))
                model_state[layer] = remap_rows_by_name(rows, tmp, checkpoint_vocab, self.residue_set.vocab)
                if fresh_tokens:
                    self.reinitialised_state_keys.add(layer)
            elif resolution == "delete":
                model_state.pop(layer, None)
            else:
                model_state[layer] = tmp
                self.reinitialised_state_keys.add(layer)
        return model_state

    def train(self) -> None:
        """Train the model.

        The MLflow run ends FINISHED when training completes, KILLED when SIGTERM or Ctrl-C stops it, and FAILED on
        any other exception.
        """
        error: BaseException | None = None
        with raise_on_sigterm() if self.tracker is not None else nullcontext():
            try:
                self._train()
            except BaseException as caught:
                error = caught
                raise
            finally:
                if self.accelerator.is_main_process and self.tracker is not None:
                    self.tracker.close(run_status(error))

    def _train(self) -> None:
        """Run the validations before training and the training loop, then log the end-of-training figures."""
        # The validations before training run in evaluation mode, as those during training do: no dropout.
        self.set_train_mode(False)
        num_sanity_steps = self.config["num_sanity_val_steps"]
        if num_sanity_steps > 0:
            logger.info(f"Running sanity validation for {num_sanity_steps} steps...")
            self.validate_epoch(num_sanity_steps=num_sanity_steps, calculate_metrics=False)
            logger.info("Sanity validation complete.")

        if self.config["validate_before_training"]:
            logger.info("Running pre-validation...")
            self.validate_epoch()
            logger.info("Pre-validation complete.")

        self.train_timer = Timer(self.total_steps)
        self.train_health = TrainHealthWindow()
        # The console line reports over its own window, since it logs at a different interval.
        self.console_window = TrainHealthWindow()
        is_first_epoch = True
        logger.info("Starting training...")
        while self.global_step < self.total_steps:
            self.train_epoch()
            self.training_state.step_epoch()
            if self.accelerator.is_main_process and is_first_epoch:
                is_first_epoch = False
                logger.info("First epoch complete:")
                logger.info(f"- Actual steps per epoch: {self.global_step}")
                logger.info(f"- Actual total epochs: {self.total_steps / self.global_step:.1f}")

        if self.accelerator.is_main_process and self.tracker is not None:
            # From the best checkpoint's validation, or the last one without a checkpoint metric.
            calibration = self.best_calibration if self.best_calibration is not None else self.last_calibration
            self.tracker.log_calibration_plot(calibration, prefix="eval")
            curves = self.best_precision_coverage if self.best_precision_coverage is not None else self.last_precision_coverage
            if curves is not None and self.config["mlflow_eval_log_artifacts"]:
                self.tracker.log_text(EVAL_PRECISION_COVERAGE_ARTIFACT, curves.write_csv())
                self.tracker.log_figure("eval_precision_coverage", plot_precision_coverage(curves))
        logger.info("Training complete.")
        if self.accelerator.is_main_process and self.tracker is not None:
            best = self.best_substitutions if self.best_substitutions is not None else self.substitutions
            self.tracker.log_substitution_heatmap(best, prefix="eval")
            best_recall = self.best_recall_vs_training if self.best_recall_vs_training is not None else self.recall_vs_training
            self.tracker.log_recall_vs_training_figure(best_recall, prefix="eval")

    def train_epoch(self) -> None:
        """Train the model for one epoch."""
        total_loss = 0
        num_batches = 0

        self.set_train_mode(True)
        self.optimizer.zero_grad()
        self.running_loss = None

        epoch_timer = Timer()

        print_batch_size = True
        fetch_start = time.perf_counter()
        for batch_count, batch in enumerate(self.train_dataloader):
            batch_start = time.perf_counter()
            if print_batch_size:
                # Confirm batch size during debugging
                self.log_if_verbose(f"Batch {batch_count} shape: {batch['spectra'].shape[0]}")
                print_batch_size = False

            with self.accelerator.accumulate(self.model):
                # Forward pass
                loss, loss_components = self.training_loss(batch)

                # Check for NaN/Inf in loss immediately after forward pass
                loss_value = loss.item()
                if math.isnan(loss_value) or math.isinf(loss_value):
                    error_msg = (
                        f"Invalid loss value detected: {loss_value} (NaN: {math.isnan(loss_value)}, Inf: {math.isinf(loss_value)}). "
                        f"This occurred at step {self.global_step + 1}, epoch {self.epoch}, batch {batch_count}. "
                        f"This indicates a serious training problem (e.g., exploding gradients, division by zero, numerical instability). "
                        f"Stopping training to prevent further issues.\n\n"
                        f"Loss components: {[f'{k}={v.item()}' for k, v in loss_components.items()]}\n\n"
                        f"Traceback showing where the loss was computed:\n"
                    )
                    stack_trace = traceback.format_stack()
                    # Show frames from the forward pass
                    relevant_frames = stack_trace[:-3][-8:]  # Show more frames to see the forward pass
                    error_msg += "".join(relevant_frames)
                    raise ValueError(error_msg)

                # Backward pass
                self.accelerator.backward(loss)

                # Update weights
                optimizer_step = self.accelerator.sync_gradients
                if optimizer_step:
                    max_grad_norm = self.config["gradient_clip_val"]
                    grad_norm = self.accelerator.clip_grad_norm_(self.trainable_parameters(), max_grad_norm)
                    self.train_health.record_grad_norm(grad_norm, max_grad_norm)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()
                if self.accelerator.sync_gradients:
                    self.update_ema()

            # Update timer
            self.train_timer.step()

            # Update running loss
            # Exponentially weighted moving average to smooth noisy batch losses
            if self.running_loss is None:
                self.running_loss = loss.item()
            else:
                self.running_loss = 0.99 * self.running_loss + 0.01 * loss.item()

            total_loss += loss.item()
            num_batches += 1

            step_end = time.perf_counter()
            for window in (self.train_health, self.console_window):
                window.record_step(
                    step_seconds=step_end - fetch_start,
                    data_wait_seconds=batch_start - fetch_start,
                    spectra=batch["spectra"].shape[0],
                    optimizer_step=optimizer_step,
                )

            # Log progress
            if (self.global_step + 1) % int(self.config["console_logging_steps"]) == 0:
                lr = self.lr_scheduler.get_last_lr()[0]

                logger.info(
                    f"[TRAIN] "
                    f"[Epoch {self.epoch:02d}] "
                    f"[Step {self.global_step + 1:06d}/{self.total_steps:06d}] "
                    f"[{self.train_timer.get_time_str()}/"
                    f"{self.train_timer.get_window_eta_str(self.total_steps - self.global_step - 1)}, "
                    f"{console_rates(self.console_window, self.accelerator.num_processes)}]: "
                    f"train_loss_raw={loss.item():.4f}, "
                    f"running_loss={self.running_loss:.4f}, LR={lr:.6f}"
                )
                self.console_window.reset()
                self.train_timer.start_window()

            # Log to experiment tracker
            if (
                self.accelerator.is_main_process
                and self.tracker is not None
                and (self.global_step + 1) % int(self.config["metrics_logging_steps"]) == 0
            ):
                lr = self.lr_scheduler.get_last_lr()[0]
                self.tracker.log_scalar("train/loss_raw", loss.item(), self.global_step + 1)
                if self.running_loss is not None:
                    self.tracker.log_scalar("train/loss_smooth", self.running_loss, self.global_step + 1)
                for k, v in loss_components.items():
                    if k == "loss":
                        continue
                    self.tracker.log_scalar(f"train/{k}", v.item(), self.global_step + 1)
                self.tracker.log_scalar("optim/lr", float(lr), self.global_step + 1)
                self.tracker.log_scalar("optim/epoch", self.epoch, self.global_step + 1)
                samples_seen = (self.global_step + 1) * self.config["train_batch_size"] * self.accelerator.num_processes
                self.tracker.log_scalar("train/samples_seen", samples_seen, self.global_step + 1)

            # Every process takes part: peak memory and spectra counts are gathered across processes.
            if (self.global_step + 1) % int(self.config["metrics_logging_steps"]) == 0 and self.config["mlflow_enabled"]:
                self.log_train_health(self.global_step + 1)

            if self.validation_due():
                self.set_train_mode(False)
                self.validate_epoch()
                logger.info("Validation complete, resuming training...")
                self.set_train_mode(True)

            if self.checkpoint_due():
                is_best_checkpoint = self.check_if_best_checkpoint()
                if is_best_checkpoint:
                    self.best_substitutions = self.substitutions
                    self.best_recall_vs_training = self.recall_vs_training
                self.save_model(is_best_checkpoint)
                if self.config["save_accelerator_state"]:
                    self.save_accelerator_state(is_best_checkpoint)
                if is_best_checkpoint:
                    self.best_calibration = self.last_calibration
                    self.best_precision_coverage = self.last_precision_coverage

            self.training_state.step()

            # Update finetuning scheduler
            if self.finetune_scheduler is not None:
                self.finetune_scheduler.step(self.global_step)

            # Logging, validation and checkpointing fall outside the throughput window.
            fetch_start = time.perf_counter()

            if self.global_step >= self.total_steps:
                break

        # Epoch complete
        self.accelerator.wait_for_everyone()

        epoch_timer.step()

        # Gather losses from all devices
        gathered_losses = self.accelerator.gather_for_metrics(torch.tensor(total_loss, device=self.accelerator.device))
        gathered_num_batches = self.accelerator.gather_for_metrics(torch.tensor(num_batches, device=self.accelerator.device))

        if self.accelerator.is_main_process and self.tracker is not None:
            # Sum the losses and batch counts from all devices
            total_loss_all_devices = gathered_losses.sum().item()
            total_batches_all_devices = gathered_num_batches.sum().item()
            if total_batches_all_devices > 0:
                self.tracker.log_scalar("eval/train_loss", total_loss_all_devices / total_batches_all_devices, self.epoch)

            logger.info(f"[TRAIN] [Epoch {self.epoch:02d}] Epoch complete, total time {epoch_timer.get_time_str()}")

    def _validation_scalars(
        self,
        targets: list[list[str] | str],
        predictions: list[list[str] | str],
        log_probabilities: list[float],
        delta_mass_ppm: list[float],
    ) -> dict[str, float]:
        """The validation metrics of a set of predictions, each computed over the whole set.

        Args:
            targets: The target peptides.
            predictions: The predicted peptides, in the same order.
            log_probabilities: The log probability of each prediction.
            delta_mass_ppm: Each prediction's mass error against its precursor in ppm, NaN for no prediction.

        Returns:
            Metric name to value. A value can be NaN, e.g. an AUC over fewer than two distinct confidences.
        """
        confidence = np.exp(np.asarray(log_probabilities, dtype=float))
        aa_prec, aa_recall, pep_recall, pep_prec = self.metrics.compute_precision_recall(targets, predictions)
        curves = self.metrics.precision_coverage_curves(targets, predictions, confidence)
        recall_at_fdr = {
            f"pep_recall_at_{fdr:.3f}_fdr": self.metrics.find_recall_at_fdr(targets, predictions, confidence, fdr=fdr)[0] for fdr in VALIDATION_FDRS
        }
        return {
            "aa_er": self.metrics.compute_aa_er(targets, predictions),
            "aa_prec": aa_prec,
            "aa_recall": aa_recall,
            "pep_recall": pep_recall,
            "pep_prec": pep_prec,
            "pep_precision_recall_auc": self.metrics.calc_pep_precision_recall_auc(targets, predictions, confidence),
            **precision_coverage_aucs(curves),
            **precision_at_coverage(curves["pep"], OPERATING_COVERAGES),
            **recall_at_fdr,
            "no_prediction_rate": no_prediction_rate(predictions),
            "precursor_match_rate": precursor_match_rate(delta_mass_ppm, self.config["model"]["precursor_tolerance_ppm"]),
        }

    def _group_mean_recall(self, targets: list[list[str] | str], predictions: list[list[str] | str], groups: list[str]) -> float:
        """Peptide recall averaged over validation groups, each group counting the same whatever its size.

        Args:
            targets: The target peptides.
            predictions: The predicted peptides, in the same order.
            groups: The validation group of each prediction.

        Returns:
            The unweighted mean of the per-group peptide recalls, NaN without a group to average.
        """
        labels = np.asarray(groups)
        recalls = []
        for group in np.unique(labels):
            if group == "no_group":
                continue
            idx = np.flatnonzero(labels == group)
            recalls.append(self.metrics.compute_precision_recall([targets[i] for i in idx], [predictions[i] for i in idx])[2])
        return float(np.mean(recalls)) if recalls else float("nan")

    def _log_finite_scalars(self, scalars: Mapping[str, float], prefix: str, step: int, group: str | None = None) -> None:
        """Log each scalar in `prefix`'s section, or `group`'s, leaving out NaN, which the tracker rejects."""
        if self.tracker is None:
            return
        for name, value in scalars.items():
            if not np.isnan(value):
                self.tracker.log_scalar(metric_key(prefix, name, group), value, step)

    def log_train_health(self, step: int) -> None:
        """Log gradient, throughput and peak-memory metrics for the current window, then start a new window.

        Every process must call this: the spectra count is summed and the peak GPU memory maximised across processes.
        Only the main process logs.
        """
        device = self.accelerator.device
        on_cuda = device.type == "cuda"
        peak_memory = torch.cuda.max_memory_allocated(device) if on_cuda else 0
        local = torch.tensor([self.train_health.spectra, peak_memory], dtype=torch.long, device=device)
        gathered = self.accelerator.gather(local).view(-1, 2)
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(device)

        metrics = self.train_health.metrics(total_spectra=int(gathered[:, 0].sum().item()))
        if on_cuda:
            metrics["train/peak_gpu_memory_gib"] = gathered[:, 1].max().item() / 2**30
        self.train_health.reset()

        if self.accelerator.is_main_process and self.tracker is not None:
            for name, value in metrics.items():
                self.tracker.log_scalar(name, value, step)

    def validate_epoch(self, num_sanity_steps: int | None = None, calculate_metrics: bool = True) -> None:
        """Validate for one epoch."""
        if self.valid_dataloader is None:
            return

        if self.accelerator.is_main_process:
            logger.info(f"[VALIDATION] [Epoch {self.epoch:02d}] Starting validation.")

        valid_epoch_step = 0
        valid_predictions: list[list[str] | str] = []
        valid_targets: list[list[str] | str] = []
        valid_groups: list[str] = []
        valid_prediction_ids: list[int] = []
        valid_log_probabilities: list[float] = []
        valid_charges: list[int] = []
        valid_delta_mass_ppm: list[float] = []
        valid_losses: list[float] = []

        num_batches = len(self.valid_dataloader)

        valid_timer = Timer(num_batches)

        for batch_idx, batch in enumerate(self.valid_dataloader):
            if num_sanity_steps is not None and batch_idx >= num_sanity_steps:
                break

            with torch.no_grad(), self.accelerator.autocast():
                # Loss calculation
                loss, _ = self.forward(batch)
                # Get actual predictions
                decoded = self.get_predictions(batch)
                y, targets, log_probabilities = decoded.predictions, decoded.targets, decoded.log_probabilities

            valid_predictions.extend(y)
            valid_targets.extend(targets)
            valid_prediction_ids.extend([x.item() for x in batch["prediction_id"]])
            valid_log_probabilities.extend(log_probabilities)
            valid_charges.extend(batch["precursors"][:, 1].round().int().tolist())
            precursors = batch["precursors"].cpu()
            valid_delta_mass_ppm.extend(
                self.metrics.precursor_delta_ppm(
                    prediction,
                    precursor[PrecursorDimension.PRECURSOR_MZ.value].item(),
                    int(precursor[PrecursorDimension.PRECURSOR_CHARGE.value].item()),
                )
                for prediction, precursor in zip(y, precursors, strict=True)
            )
            valid_losses.append(loss.item())

            # Store validation groups if available
            if self.using_validation_groups:
                valid_groups.extend(batch["validation_group"])

            valid_epoch_step += 1

            valid_timer.step()

            # Log progress
            if (valid_epoch_step + 1) % int(self.config["console_logging_steps"]) == 0:
                epoch_step = valid_epoch_step % num_batches

                logger.info(
                    f"[VALIDATION] "
                    f"[Epoch {self.epoch:02d}] "
                    f"[Step {self.global_step + 1:06d}] "
                    f"[Batch {epoch_step:05d}/{num_batches:05d}] "
                    f"[{valid_timer.get_time_str()}/{valid_timer.get_total_time_str()}, "
                    f"{valid_timer.get_step_time_rate_str()}]"
                )

        # Synchronize all processes at the end of validation
        # This ensures all ranks wait for the slowest rank to finish
        self.accelerator.wait_for_everyone()

        if not calculate_metrics:
            return

        # Gather predictions from all devices
        if valid_predictions:
            self.log_if_verbose("Gathering predictions from all devices")
            # Use use_gather_object=True for Python lists to ensure proper gathering
            valid_predictions = self.accelerator.gather_for_metrics(valid_predictions, use_gather_object=True)
            valid_targets = self.accelerator.gather_for_metrics(valid_targets, use_gather_object=True)
            valid_prediction_ids = self.accelerator.gather_for_metrics(valid_prediction_ids, use_gather_object=True)
            valid_log_probabilities = self.accelerator.gather_for_metrics(valid_log_probabilities, use_gather_object=True)
            valid_charges = self.accelerator.gather_for_metrics(valid_charges, use_gather_object=True)
            valid_delta_mass_ppm = self.accelerator.gather_for_metrics(valid_delta_mass_ppm, use_gather_object=True)

            # Flatten nested lists if gather_for_metrics returned nested structure (one per device)
            # gather_for_metrics with use_gather_object=True returns a list of lists when num_processes > 1
            # Structure: [[pred1, pred2, ...], [pred3, pred4, ...], ...] where each inner list is from one device
            # We detect this by checking if we have num_processes or fewer top-level lists, and all are lists
            if self.accelerator.num_processes > 1 and valid_predictions:
                # If the length matches num_processes (or less, if some processes had no data)
                # and all elements are lists, it's likely the nested structure from gathering
                if len(valid_predictions) <= self.accelerator.num_processes and all(isinstance(item, list) for item in valid_predictions):
                    # Flatten the nested structure
                    valid_predictions = [item for sublist in valid_predictions for item in sublist]
                    valid_targets = [item for sublist in valid_targets for item in sublist]
                    valid_prediction_ids = [item for sublist in valid_prediction_ids for item in sublist]
                    valid_log_probabilities = [item for sublist in valid_log_probabilities for item in sublist]
                    valid_charges = [item for sublist in valid_charges for item in sublist]
                    valid_delta_mass_ppm = [item for sublist in valid_delta_mass_ppm for item in sublist]

            # Validate that all gathered lists have matching lengths after flattening
            if (
                not len(valid_predictions)
                == len(valid_targets)
                == len(valid_prediction_ids)
                == len(valid_log_probabilities)
                == len(valid_delta_mass_ppm)
                == len(valid_charges)
            ):
                raise ValueError(
                    f"Length mismatch after gathering predictions from all devices. "
                    f"valid_predictions: {len(valid_predictions)}, "
                    f"valid_targets: {len(valid_targets)}, "
                    f"valid_prediction_ids: {len(valid_prediction_ids)}, "
                    f"valid_log_probabilities: {len(valid_log_probabilities)}, "
                    f"valid_delta_mass_ppm: {len(valid_delta_mass_ppm)}, "
                    f"valid_charges: {len(valid_charges)}. "
                    f"num_processes: {self.accelerator.num_processes}"
                )

            # Convert to numpy array for np.unique
            valid_prediction_ids_array = np.array(valid_prediction_ids)

            # Use valid_prediction_ids to remove duplicates
            # Find the indices of the first occurrence of each unique prediction_id
            _, idx = np.unique(valid_prediction_ids_array, return_index=True)

            # Store original length before deduplication for validation
            original_length = len(valid_predictions)

            # Validate indices are within bounds - this should never happen if lengths match
            max_idx = len(valid_predictions) - 1
            if len(idx) > 0 and np.max(idx) > max_idx:
                raise IndexError(
                    f"IndexError: max index {np.max(idx)} exceeds valid_predictions length {len(valid_predictions)}. "
                    f"valid_prediction_ids length: {len(valid_prediction_ids)}, "
                    f"unique prediction_ids: {len(idx)}, "
                    f"num_processes: {self.accelerator.num_processes}. "
                )

            valid_predictions = [valid_predictions[i] for i in idx]
            valid_targets = [valid_targets[i] for i in idx]
            valid_log_probabilities = [valid_log_probabilities[i] for i in idx]
            valid_charges = [valid_charges[i] for i in idx]
            valid_delta_mass_ppm = [valid_delta_mass_ppm[i] for i in idx]

            self.log_if_verbose(f"Gathered {len(valid_predictions)} predictions")

            # Gather validation groups if available
            if self.using_validation_groups:
                valid_groups = self.accelerator.gather_for_metrics(valid_groups, use_gather_object=True)
                # Flatten nested structure if needed (same logic as above)
                if self.accelerator.num_processes > 1 and valid_groups:
                    if len(valid_groups) <= self.accelerator.num_processes and all(isinstance(item, list) for item in valid_groups):
                        valid_groups = [item for sublist in valid_groups for item in sublist]

                # Validate length matches the original length before deduplication
                if len(valid_groups) != original_length:
                    raise ValueError(
                        f"Length mismatch for valid_groups. "
                        f"valid_groups length: {len(valid_groups)}, "
                        f"expected length (before dedup): {original_length}, "
                        f"deduplicated predictions length: {len(idx)}. "
                    )
                valid_groups = [valid_groups[i] for i in idx]

            valid_losses = self.accelerator.gather_for_metrics(valid_losses)

        # Every metric but the loss is computed once over the whole validation set, on every process,
        # so any of them can be the checkpoint metric.
        valid_scalars: dict[str, float] = {"valid_loss": float(np.mean(valid_losses))}
        if valid_predictions:
            valid_scalars |= self._validation_scalars(valid_targets, valid_predictions, valid_log_probabilities, valid_delta_mass_ppm)
            # Without groups the whole set is the one group, so the mean is the pooled recall and the
            # default checkpoint metric exists for every run.
            valid_scalars["pep_recall_group_mean"] = (
                self._group_mean_recall(valid_targets, valid_predictions, valid_groups)
                if self.using_validation_groups and valid_groups
                else valid_scalars["pep_recall"]
            )

        # Keep validation metrics for checkpointing
        checkpoint_metric = self.config["checkpoint_metric"]
        if checkpoint_metric is not None:
            # Absent (nothing predicted) or NaN means no comparable value this validation.
            self.last_validation_metric = valid_scalars.get(checkpoint_metric, float("nan"))

        # Log validation metrics
        if self.accelerator.is_main_process:
            # Validation metrics are logged by epoch
            validation_step = self.global_step + 1

            # The precision-coverage curves of the whole validation set, overall and per group, as a table.
            confidence = np.exp(valid_log_probabilities)
            curves = self.metrics.precision_coverage_curves(valid_targets, valid_predictions, confidence)
            curve_tables = [precision_coverage_table(curves, "all")]
            if self.using_validation_groups and valid_groups:
                for group in dict.fromkeys(valid_groups):
                    rows = [i for i, g in enumerate(valid_groups) if g == group]
                    group_curves = self.metrics.precision_coverage_curves(
                        [valid_targets[i] for i in rows], [valid_predictions[i] for i in rows], np.asarray(confidence)[rows]
                    )
                    curve_tables.append(precision_coverage_table(group_curves, str(group)))
            self.last_precision_coverage = pl.concat(curve_tables)

            if self.tracker is not None:
                self._log_finite_scalars(valid_scalars, "eval", validation_step)

            logger.info(
                f"[VALIDATION] [Epoch {self.epoch:02d}] "
                f"[Step {self.global_step + 1:06d}] "
                f"train_loss={self.running_loss if self.running_loss else 0:.5f}, "
                f"valid_loss={valid_scalars['valid_loss']:.5f}"
            )
            logger.info(f"[VALIDATION] [Epoch {self.epoch:02d}] [Step {self.global_step + 1:06d}] Metrics:")
            for name, value in valid_scalars.items():
                if name != "valid_loss":
                    logger.info(f"[VALIDATION] [Epoch {self.epoch:02d}] [Step {self.global_step + 1:06d}] - {name:28s}{value:.3f}")

            if self.tracker is not None and self.config["mlflow_log_evaluations"]:
                overall_eval_df = peptide_frame(valid_targets, valid_predictions)
                self.tracker.log_mlflow_evaluation(
                    data=overall_eval_df,
                    targets_col="target",
                    predictions_col="prediction",
                    dataset_name=f"validation_step_{validation_step}",
                    context="train_validation",
                    step=validation_step,
                    peptide_metrics=self.metrics,
                    log_artifacts=self.config["mlflow_eval_log_artifacts"],
                )

            # Tables overwrite the same artifacts at each validation, the calibration plot waits for the end of training.
            tables = evaluation_tables(
                self.metrics,
                valid_targets,
                valid_predictions,
                np.exp(valid_log_probabilities),
                groups=valid_groups if self.using_validation_groups and valid_groups else None,
                charges=valid_charges,
            )
            self.last_calibration = tables["calibration"]
            if self.tracker is not None:
                self.tracker.log_evaluation_tables(tables, prefix="eval", step=validation_step)

            # Validation group logging
            if self.using_validation_groups and valid_groups and self.tracker is not None:
                groups = np.asarray(valid_groups)
                assert len(groups) == len(valid_predictions) == len(valid_targets)

                for group in np.unique(groups):
                    idx = np.flatnonzero(groups == group)
                    logger.info(f"Computing group {group} with {len(idx)} samples")
                    group_preds = [valid_predictions[i] for i in idx]
                    group_targs = [valid_targets[i] for i in idx]
                    group_scalars = self._validation_scalars(
                        group_targs,
                        group_preds,
                        [valid_log_probabilities[i] for i in idx],
                        [valid_delta_mass_ppm[i] for i in idx],
                    )
                    self._log_finite_scalars(group_scalars, "eval", validation_step, group=group)

                    if self.config["mlflow_log_evaluations"]:
                        eval_df = peptide_frame(group_targs, group_preds)
                        self.tracker.log_mlflow_evaluation(
                            data=eval_df,
                            targets_col="target",
                            predictions_col="prediction",
                            dataset_name=f"validation_{group}_step_{validation_step}",
                            context=f"train_validation_{group}",
                            step=validation_step,
                            peptide_metrics=self.metrics,
                            log_artifacts=self.config["mlflow_eval_log_artifacts"],
                        )

            # Evaluations a distribution adds on top of the metrics above, see `extra_evaluations`.
            run_extra_evaluations(
                self.metrics,
                valid_targets,
                valid_predictions,
                valid_groups if self.using_validation_groups and valid_groups else None,
                self.tracker,
                prefix="eval",
                step=validation_step,
                validation=True,
            )

            self.substitutions = self.metrics.substitution_table(
                valid_targets, valid_predictions, valid_groups if self.using_validation_groups and valid_groups else None
            )
            if self.tracker is not None:
                self.tracker.log_substitutions(self.substitutions, prefix="eval", step=validation_step)
                if self.train_residue_counts is not None:
                    self.recall_vs_training = self.tracker.log_recall_vs_training(
                        residue_precision_recall(self.substitutions), self.train_residue_counts, prefix="eval", step=validation_step
                    )

        self.accelerator.wait_for_everyone()

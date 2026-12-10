from __future__ import annotations

import math
import os
import re
import sys
from abc import ABCMeta, abstractmethod
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timedelta
from typing import Any, Generic, TypeVar, cast

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration, InitProcessGroupKwargs
from datasets import Dataset, Value
from datasets.utils.logging import disable_progress_bar
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

from instanovo.__init__ import console, set_rank
from instanovo.common.dataset import ChargeRangeFilter, DataProcessor, ExcludedSequencesFilter
from instanovo.common.provenance import (
    AMBIGUOUS_RESIDUE,
    C_TERMINAL_MODIFICATION,
    CHARGE_OUT_OF_RANGE,
    UNSUPPORTED_RESIDUE,
    DataCheckCounts,
    checkpoint_params,
    code_params,
    environment_params,
    log_provenance,
    model_params,
)
from instanovo.common.tracking import MLFlowTracker, create_tracker, log_started_manifest, raise_on_sigterm, run_status
from instanovo.common.utils import Timer, dataloader_start_method, prediction_workers, seed_everything
from instanovo.constants import ANNOTATION_ERROR, PREDICTION_COLUMNS
from instanovo.inference import Decoder
from instanovo.types import MzArray, PrecursorCharge
from instanovo.types.batch import Batch
from instanovo.types.sequences import Token
from instanovo.utils.checkpoint import SAFE_GLOBALS
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.csv_writer import write_csv
from instanovo.utils.data_handler import NO_CHARGE_ADVICE, SpectrumDataFrame
from instanovo.utils.device_handler import mixed_precision, validate_and_configure_device
from instanovo.utils.evaluation_tables import ALL_GROUPS, evaluation_tables, expected_calibration_error, refinement_flips
from instanovo.utils.extra_evaluations import run_extra_evaluations
from instanovo.utils.fragment_support import ambiguity_metrics
from instanovo.utils.git_utils import get_user
from instanovo.utils.metric_keys import metric_key
from instanovo.utils.metrics import (
    Metrics,
    fdr_levels,
    metrics_from_config,
    no_prediction_rate,
    plot_precision_coverage,
    precision_at_coverage,
    precision_coverage_aucs,
    precision_coverage_table,
    precursor_match_rate,
    residue_precision_recall,
    substitution_table_path,
)
from instanovo.utils.residues import ResidueSet, ambiguous_residue_codes
from instanovo.utils.s3 import S3FileHandler

load_dotenv()

# Automatic rank logger
logger = ColorLog(console, __name__).logger

# Prediction columns holding a token sequence, e.g. predictions_beam_0, instanovo_predictions.
_SEQUENCE_COLUMN = re.compile(r"(?P<prefix>(?:\w+_)?)predictions(?P<suffix>(?:_beam_\d+)?)")
# The token column of each beam, e.g. predictions_tokenised_beam_0.
_BEAM_TOKENS_COLUMN = re.compile(r"predictions_tokenised_beam_(?P<beam>\d+)")
# The score columns that go with a prediction column `<prefix>predictions<suffix>`. Beam search,
# the diffusion decoder and a combined run name them differently, a row has at most one of each.
_SEQUENCE_SCORE_COLUMNS = (
    "{prefix}prediction_log_probability{suffix}",
    "{prefix}predictions_log_probability{suffix}",
    "{prefix}log_probabilities{suffix}",
)
_TOKEN_SCORE_COLUMNS = (
    "{prefix}prediction_token_log_probabilities{suffix}",
    "{prefix}predictions_token_log_probabilities{suffix}",
    "{prefix}token_log_probabilities{suffix}",
)
# MLflow artifact holding the precision-coverage curve of every group and level.
PRECISION_COVERAGE_ARTIFACT = "precision_coverage/precision_coverage_curves.csv"


ENCODER_OUTPUT_REDUCTIONS = ("mean", "max", "sum")


def describe_charge_drops(no_charge: int, out_of_range: int, total: int, max_charge: int) -> list[str]:
    """Explain why spectra are skipped for their precursor charge: none at all, or one the model doesn't handle.

    Args:
        no_charge: Spectra without a precursor charge.
        out_of_range: Spectra with a charge below 1 or above `max_charge`.
        total: Spectra read.
        max_charge: The highest charge the model handles.

    Returns:
        One message per reason that applies.
    """
    messages = []
    if total and no_charge == total:
        messages.append(f"None of the {total:,d} spectra has a precursor charge, so none can be predicted. {NO_CHARGE_ADVICE}")
    elif no_charge:
        messages.append(f"{no_charge:,d} of {total:,d} spectra have no precursor charge and will be skipped. {NO_CHARGE_ADVICE}")
    if out_of_range:
        messages.append(f"{out_of_range:,d} of {total:,d} spectra have a precursor charge outside 1 to {max_charge} and will be skipped.")
    return messages


def check_encoder_output_settings(save_encoder_outputs: bool, encoder_output_path: str | None, encoder_output_reduction: str) -> None:
    """Reject encoder-output settings the decoders can't honour, before any spectrum is decoded.

    Args:
        save_encoder_outputs: Whether the run saves the encoder outputs.
        encoder_output_path: Where they are saved.
        encoder_output_reduction: How each spectrum's encoder output is reduced over its peaks.

    Raises:
        ValueError: When saving encoder outputs without a path, or with a reduction other than
            those in `ENCODER_OUTPUT_REDUCTIONS`.
    """
    if not save_encoder_outputs:
        return
    if encoder_output_path is None:
        raise ValueError(
            "Expected 'encoder_output_path' but found None. "
            "Please specify it in the config file or with the cli flag encoder-output-path=path/to/encoder_outputs.parquet",
        )
    if encoder_output_reduction not in ENCODER_OUTPUT_REDUCTIONS:
        raise ValueError(f"Invalid encoder output reduction: {encoder_output_reduction!r}. Choose from 'mean', 'max' or 'sum'.")


ModelT = TypeVar("ModelT", bound=nn.Module)


class AccelerateDeNovoPredictor(Generic[ModelT], metaclass=ABCMeta):
    """Predictor class that uses the Accelerate library.

    Each subclass names the class of the model it predicts with, for example
    `TransformerPredictor(AccelerateDeNovoPredictor[InstaNovo])`, and `load_model` returns that class.

    The model is held in two attributes:
    - `unwrapped_model` is the loaded model with its own class, so ty checks calls to its methods.
    - `model` is what `accelerator.prepare` returned. On several GPUs that is a `DistributedDataParallel`
      wrapper, which does not have the model's methods, so it is typed as a plain `nn.Module`.
    """

    # Training spectra and peptides per residue, from the checkpoint (`load_model`), None without them.
    train_residue_counts: pl.DataFrame | None = None

    @property
    def s3(self) -> S3FileHandler:
        """Get the S3 file handler.

        Returns:
            The S3 file handler
        """
        return self._s3

    def __init__(
        self,
        config: DictConfig,
    ) -> None:
        self.config = config
        self._run_id = self.config.get("run_name", "instanovo_predict") + datetime.now().strftime("_%y_%m_%d_%H_%M")

        # Hide progress bar from HF datasets
        disable_progress_bar()

        self.targets: list | None = None
        # Further prediction outputs written even without save_all_predictions
        self.kept_prediction_columns: set[str] = set()
        self.output_path = self.config["output_path"]
        self.pred_df: pl.DataFrame | None = None
        self.results_dict: dict | None = None
        self.precision_coverage_curves: pl.DataFrame | None = None
        # Recall by length and charge, calibration and refinement flips, from `calculate_metrics`.
        self.evaluation_tables: dict[str, pl.DataFrame] = {}

        self.prediction_tokenised_col = self.config["prediction_tokenised_col"]
        self.prediction_col = self.config["prediction_col"]
        self.log_probs_col = self.config["log_probs_col"]
        self.token_log_probs_col = self.config["token_log_probs_col"]

        # Encoder output config
        self.save_encoder_outputs = config["save_encoder_outputs"]
        self.encoder_output_path = config["encoder_output_path"]
        self.encoder_output_reduction = config["encoder_output_reduction"]
        check_encoder_output_settings(self.save_encoder_outputs, self.encoder_output_path, self.encoder_output_reduction)

        self.accelerator = self.setup_accelerator()
        if (seed := seed_everything(self.config, self.accelerator.process_index)) is not None:
            logger.info(f"Seeded with {seed}")

        if self.accelerator.is_main_process:
            logger.info(f"Config:\n{OmegaConf.to_yaml(self.config)}")

        # Whether to check metrics
        self.denovo = self.config["denovo"]
        self._group_output: dict[str, str] | None = None
        self._group_mapping: dict[str, str] | None = None
        self.tracker: MLFlowTracker | None = None
        # Which residue is predicted for which, from `calculate_metrics`.
        self.substitutions: pl.DataFrame | None = None

        self._s3: S3FileHandler = S3FileHandler()
        self.setup_tracking()
        try:
            with raise_on_sigterm() if self.tracker is not None else nullcontext():
                self._setup()
        except BaseException as error:
            # End the MLflow run the tracker started, so a failed setup leaves no run open.
            if self.tracker is not None:
                self.tracker.close(run_status(error))
            raise

    def _setup(self) -> None:
        """Load the model and the data, and build the dataloader, decoder and metrics."""
        logger.info("Loading model...")
        model, self.model_config = self.load_model()
        self.unwrapped_model: ModelT = model.to(self.accelerator.device).eval()
        self.model: nn.Module = self.unwrapped_model
        logger.info("Model loaded.")

        self.residue_set = cast(ResidueSet, self.unwrapped_model.residue_set)
        self.residue_set.update_remapping(self.config["residue_remapping"])
        logger.info(f"Vocab: {self.residue_set.index_to_residue}")
        if self.tracker is not None:
            log_provenance(self.tracker, model_params(self.model, self.residue_set))

        logger.info("Loading dataset...")
        self.test_dataset = self.load_dataset()

        logger.info(f"Data loaded: {len(self.test_dataset):,} test samples.")
        if self.tracker is not None:
            self.tracker.log_dataset(
                context="evaluation",
                name=str(self.config.get("run_name", "predict_evaluation")),
                source=str(self.config["data_path"]),
                num_samples=len(self.test_dataset),
            )

        self.test_dataloader = self.build_dataloader(self.test_dataset)
        logger.info("Data loader built.")

        # Print sample batch
        self.print_sample_batch()

        logger.info("Initializing decoder.")
        self.decoder = self.setup_decoder()

        logger.info("Initializing metrics.")
        self.metrics = self.setup_metrics()

        # Prepare accelerator
        self.model, self.test_dataloader = self.accelerator.prepare(self.model, self.test_dataloader)

        self.running_loss = None
        self.steps_per_inference = len(self.test_dataloader)

        logger.info(f"Total batches: {self.steps_per_inference:,d}")

        # Final sync after setup
        self.accelerator.wait_for_everyone()

    def setup_tracking(self) -> None:
        """Setup MLFlow tracking for evaluation-mode prediction runs."""
        if not self.accelerator.is_main_process or self.denovo or not self.config["mlflow_enabled"]:
            self.tracker = None
            return

        self.tracker = create_tracker(
            config=self.config,
            run_name=self._run_id,
        )
        self.tracker.log_hparams({str(k): v for k, v in self.config.items() if isinstance(v, (int, float, str, bool))}, {})
        self.tracker.log_param("started_by", get_user())
        self.tracker.log_param("predict.mode", "evaluation")
        self.tracker.log_param("predict.run_name", str(self.config.get("run_name", "")))
        self.tracker.log_text("configs/hydra_config_resolved.yaml", OmegaConf.to_yaml(self.config, resolve=True))

        log_started_manifest(self.tracker)
        log_provenance(self.tracker, environment_params(self.accelerator) | code_params())

    def results_metadata(self) -> dict[str, Any]:
        """The columns that name the run in a grouped results row: the run name here, the models and decoding settings in subclasses."""
        return {"run_name": self.config.get("run_name")}

    @abstractmethod
    def load_model(self) -> tuple[ModelT, DictConfig]:
        """Load the model."""
        ...

    @staticmethod
    def load_train_residue_counts(checkpoint_path: str) -> pl.DataFrame | None:
        """The training residue counts stored in a checkpoint (`train_residue_counts`), if any.

        The checkpoint is memory-mapped, so its weights aren't read a second time.

        Args:
            checkpoint_path: A local checkpoint file.

        Returns:
            Columns `residue`, `spectra` and `peptides`, or None for a checkpoint without counts.
        """
        with torch.serialization.safe_globals(SAFE_GLOBALS):
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        counts = checkpoint.get("train_residue_counts")
        if not counts:
            return None
        rows = [(residue, int(spectra), int(peptides)) for residue, (spectra, peptides) in counts.items()]
        return pl.DataFrame(rows, schema={"residue": pl.String, "spectra": pl.Int64, "peptides": pl.Int64}, orient="row")

    def log_checkpoint(self, role: str, path: str | None, residue_set: ResidueSet, model_id: str | None = None) -> None:
        """Log the identity of a checkpoint `load_model` loaded.

        Args:
            role: What the checkpoint is for, such as ``transformer``, it names the parameters.
            path: The local checkpoint the model was read from.
            residue_set: The residue set the checkpoint embeds.
            model_id: The checkpoint's ID in ``models.json``, when it was loaded by ID.
        """
        if self.tracker is None or path is None:
            return
        log_provenance(self.tracker, checkpoint_params(role, path, residue_set.residue_masses, model_id))

    def suppressed_residues_for(self, residue_set: ResidueSet) -> list[Token]:
        """The configured `suppressed_residues`, as the decoders of a model with `residue_set` get them.

        A shipped list (`suppress_only_known_residues`, e.g. `low_recall`) is written for one vocabulary
        and applied to every checkpoint, so residues the model doesn't have are dropped without a
        warning. A list set by hand is passed on whole, so the decoder warns about names it doesn't
        know, which catches typos.

        Args:
            residue_set: The residue set of the model the decoder runs.

        Returns:
            The residues to suppress.
        """
        residues = list(self.config["suppressed_residues"])
        if self.config["suppress_only_known_residues"]:
            residues = [residue for residue in residues if residue in residue_set]
        return residues

    @abstractmethod
    def setup_decoder(self) -> Decoder:
        """Setup the decoder."""
        ...

    @abstractmethod
    def setup_data_processor(self) -> DataProcessor:
        """Setup the data processor."""
        ...

    @abstractmethod
    def get_predictions(self, batch: Batch) -> dict[str, Any]:
        """Get the predictions for a batch."""
        ...

    def postprocess_dataset(self, dataset: Dataset) -> Dataset:
        """Postprocess the dataset."""
        return dataset

    def load_dataset(self) -> Dataset:
        """Load the test dataset.

        Returns:
            The test dataset
        """
        data_path = self.config["data_path"]
        if OmegaConf.is_list(data_path):
            # If validation data is a list, we assume the data is grouped
            # Each list item should include a result_name, input_path, and output_path

            _new_data_paths = []
            self._group_mapping = {}  # map file paths to group name
            self._group_output = {}  # map group name to output path (for saving predictions)

            for group in data_path:
                path = group.get("input_path")
                name = group.get("result_name")
                for fp in SpectrumDataFrame._convert_file_paths(path):  # e.g. expands list of globs
                    self._group_mapping[fp] = name
                _new_data_paths.append(path)
                self._group_output[name] = group.get("output_path")
            data_path = _new_data_paths

        logger.info(f"Loading data from {data_path}")
        try:
            sdf = SpectrumDataFrame.load(
                data_path,
                lazy=False,
                is_annotated=not self.denovo,
                column_mapping=self.config["column_map"],
                shuffle=False,
                add_spectrum_id=True,
                add_source_file_column=True,
            )
        except ValueError as e:
            # More descriptive error message in predict mode.
            if str(e).startswith(ANNOTATION_ERROR):
                raise ValueError(
                    "The sequence column is missing annotations, are you trying to run de novo prediction? Add the `denovo=True` flag"
                ) from e
            else:
                raise

        # A SpectrumDataFrame loaded with lazy=False holds its rows in memory, so this is a map-style Dataset.
        dataset = cast(Dataset, sdf.to_dataset(in_memory=False))

        subset = self.config["subset"]
        if not 0 < subset <= 1:
            raise ValueError(
                f"Invalid subset value: {subset}. Must be a float greater than 0 and less than or equal to 1."  # noqa: E501
            )

        original_size = len(dataset)
        max_charge = self.config["max_charge"]
        model_max_charge = self.model_config.get("max_charge", 10)
        if max_charge > model_max_charge:
            logger.warning(f"Inference has been configured with max_charge={max_charge}, but model has max_charge={model_max_charge}.")
            logger.warning(f"Overwriting max_charge config to model value: {model_max_charge}.")
            max_charge = model_max_charge

        checks = DataCheckCounts()
        checks.read("evaluation", original_size)

        charge = pl.col(PrecursorCharge.COLUMN_NAME)
        no_charge = sdf.count_rows(charge.is_null() | (charge == 0))
        dataset = dataset.filter(ChargeRangeFilter(max_charge))
        charge_dropped = original_size - len(dataset)
        checks.dropped("evaluation", CHARGE_OUT_OF_RANGE, charge_dropped)

        # Filter invalid sequences
        if not self.denovo:
            supported_residues = set(self.residue_set.vocab)
            supported_residues.update(self.residue_set.encodable_remapping_keys)
            tokenized = {sequence: self.residue_set.tokenize(sequence) for sequence in sdf.get_unique_sequences()}
            # No checkpoint can predict a C-terminal modification, so these targets can't be scored: drop them.
            c_terminal = sorted(sequence for sequence, tokens in tokenized.items() if ResidueSet.has_c_terminal_modification(tokens))
            before = len(dataset)
            if c_terminal:
                logger.warning(
                    f"{len(c_terminal):,d} target peptides have a C-terminal modification, which no vocabulary can "
                    f"express: {', '.join(c_terminal[:5])}{', ...' if len(c_terminal) > 5 else ''}. "
                    "Their rows will be dropped in evaluation mode."
                )
                dropped = set(c_terminal)
                dataset = dataset.filter(ExcludedSequencesFilter(dropped))
                tokenized = {sequence: tokens for sequence, tokens in tokenized.items() if sequence not in dropped}
            checks.dropped("evaluation", C_TERMINAL_MODIFICATION, before - len(dataset))
            data_residues = {residue for tokens in tokenized.values() for residue in tokens}
            # ProForma can't express these labels, and the output never misstates one, so stop before predicting.
            unwritable = sorted(
                sequence
                for sequence, tokens in tokenized.items()
                if ResidueSet.has_misplaced_n_terminal_modification(tokens)
                or (tokens and all(ResidueSet.is_standalone_modification(t) for t in tokens))
            )
            if unwritable:
                raise ValueError(
                    f"{len(unwritable):,d} target peptides have an N-terminal modification after the first residue, or no residue, "
                    f"so they can't be written as ProForma: {', '.join(unwritable[:5])}{', ...' if len(unwritable) > 5 else ''}. "
                    "Fix or remove these labels before evaluating."
                )
            if len(data_residues - supported_residues) > 0:
                for residue, meaning in sorted(ambiguous_residue_codes(data_residues - supported_residues).items()):
                    logger.warning(f"Targets use the ambiguous amino acid code {residue} ({meaning}). These rows will be dropped in evaluation mode.")
                logger.warning(
                    f"Found {len(data_residues - supported_residues):,d} unsupported residues! "
                    "These rows will be dropped in evaluation mode. Please adjust the metrics "
                    "calculations accordingly."
                )
                logger.warning(f"New residues found: \n{data_residues - supported_residues}")
                logger.warning(f"Residues supported: \n{supported_residues}")
                logger.warning("Please check residue remapping if a different convention has been used.")
            # Labels with an ambiguous code are dropped first, so each row is counted under one check.
            unsupported = {sequence: residues for sequence, tokens in tokenized.items() if (residues := set(tokens) - supported_residues)}
            ambiguous = {sequence for sequence, residues in unsupported.items() if ambiguous_residue_codes(residues)}
            other_unsupported = unsupported.keys() - ambiguous
            before = len(dataset)
            if ambiguous:
                dataset = dataset.filter(ExcludedSequencesFilter(ambiguous))
            checks.dropped("evaluation", AMBIGUOUS_RESIDUE, before - len(dataset))
            before = len(dataset)
            if other_unsupported:
                dataset = dataset.filter(ExcludedSequencesFilter(other_unsupported))
            checks.dropped("evaluation", UNSUPPORTED_RESIDUE, before - len(dataset))

        for message in describe_charge_drops(no_charge, charge_dropped - no_charge, original_size, max_charge):
            logger.warning(message)
        if self.tracker is not None:
            log_provenance(self.tracker, checks.params())

        if subset < 1.0:
            dataset = dataset.train_test_split(test_size=subset, seed=42)["test"]

        if len(dataset) == 0:
            logger.warning("No data found, exiting.")
            sys.exit()

        # Optional dataset postprocessing
        dataset = self.postprocess_dataset(dataset)

        # Used to group validation outputs
        if self._group_mapping is not None:
            logger.info("Computing groups.")
            groups = [self._group_mapping.get(row.get("source_file"), "no_group") for row in dataset]
            dataset = dataset.add_column("group", groups, feature=Value("string"))

            if self.accelerator.is_main_process:
                logger.info("Sequences per group:")
                group_counts = Counter(groups)
                for group, count in group_counts.items():
                    logger.info(f" - {group}: {count:,d}")

                self.using_groups = True
        else:
            dataset = dataset.add_column("group", ["no_group"] * len(dataset), feature=Value("string"))
            self.using_groups = False

        # Force add a unique prediction_id column
        # This will be used to order predictions
        dataset = dataset.add_column("prediction_id", np.arange(len(dataset)), feature=Value("int32"))

        return dataset

    def print_sample_batch(self) -> None:
        """Print a sample batch of the training data."""
        if self.accelerator.is_main_process:
            sample_batch = next(iter(self.test_dataloader))
            logger.info("Sample batch:")
            for key, value in sample_batch.items():
                if isinstance(value, torch.Tensor):
                    value_shape = value.shape
                    value_type = value.dtype
                else:
                    value_shape = len(value)
                    value_type = type(value)

                logger.info(f" - {key}: {value_type}, {value_shape}")

    def setup_metrics(self) -> Metrics:
        """Setup the metrics."""
        return metrics_from_config(self.residue_set, self.config)

    def setup_accelerator(self) -> Accelerator:
        """Setup the accelerator."""
        # Accelerate picks the device. `force_cpu` restricts it to the CPU, and
        # `validate_and_configure_device` sets that when CUDA is unavailable.
        timeout = timedelta(seconds=self.config["timeout"])
        validate_and_configure_device(self.config)
        accelerator = Accelerator(
            cpu=self.config["force_cpu"],
            mixed_precision=mixed_precision(self.config),
            dataloader_config=DataLoaderConfiguration(split_batches=False),
            kwargs_handlers=[InitProcessGroupKwargs(timeout=timeout)],
        )

        device = accelerator.device  # Important, this forces ranks to choose a device.

        if accelerator.num_processes > 1:
            set_rank(accelerator.local_process_index)

        if accelerator.is_main_process:
            logger.info(f"Python version: {sys.version}")
            logger.info(f"Torch version: {torch.__version__}")
            logger.info(f"CUDA version: {torch.version.cuda}")
            logger.info(f"Predicting with {accelerator.num_processes} devices")
            logger.info(f"Per-device batch size: {self.config['batch_size']}")

        logger.info(f"Using device: {device}")

        return accelerator

    def build_dataloader(self, test_dataset: Dataset) -> torch.utils.data.DataLoader:
        """Setup the dataloaders."""
        test_processor = self.setup_data_processor()
        test_processor.add_metadata_columns(["prediction_id", "group"])

        test_dataset = test_processor.process_dataset(test_dataset)

        pin_memory = self.config["pin_memory"]
        if self.accelerator.device == torch.device("cpu") or self.config["mps"]:
            pin_memory = False

        num_workers = prediction_workers(self.config)
        test_dataloader = torch.utils.data.DataLoader(
            cast(torch.utils.data.Dataset, test_dataset),
            batch_size=self.config["batch_size"],
            collate_fn=test_processor.collate_fn,
            num_workers=num_workers,
            multiprocessing_context=dataloader_start_method(self.config, num_workers),
            pin_memory=pin_memory,
            prefetch_factor=self.config["prefetch_factor"],
            drop_last=False,
        )
        return test_dataloader

    def predict(self) -> pl.DataFrame | None:
        """Predict the test dataset.

        The MLflow run ends FINISHED when prediction completes, KILLED when SIGTERM or Ctrl-C stops it, and FAILED on
        any other exception.
        """
        error: BaseException | None = None
        with raise_on_sigterm() if self.tracker is not None else nullcontext():
            try:
                return self._predict()
            except BaseException as caught:
                error = caught
                raise
            finally:
                if self.accelerator.is_main_process and self.tracker is not None:
                    self.tracker.close(run_status(error))

    def _predict(self) -> pl.DataFrame | None:
        """Predict every batch, then compute the metrics and save the predictions."""
        all_predictions: dict[str, list] = defaultdict(list)
        all_encoder_outputs: list[np.ndarray] = []
        test_step = 0

        logger.info("Predicting...")
        inference_timer = Timer(self.steps_per_inference)
        print_batch_size = True
        for i, batch in enumerate(self.test_dataloader):
            if print_batch_size:
                logger.info(f"Batch {i} shape: {batch['spectra'].shape[0]}")
                print_batch_size = False

            # Implementation specific
            with torch.no_grad(), self.accelerator.autocast():
                batch_predictions = self.get_predictions(batch)

            # Pass through prediction_id and group columns
            # prediction_id is automatically cast to tensor
            batch_predictions["prediction_id"] = [x.item() for x in batch["prediction_id"]]
            batch_predictions["group"] = batch["group"]

            # Some outputs are required from get_predictions
            for k in PREDICTION_COLUMNS:
                if k not in batch_predictions:
                    raise ValueError(f"Prediction column {k} not found in batch predictions.")
                all_predictions[k].extend(batch_predictions[k])

            if "encoder_output" in batch_predictions:
                # Always ensure it is removed with pop even if we do not save it.
                encoder_output = batch_predictions.pop("encoder_output")
                if self.save_encoder_outputs:
                    all_encoder_outputs.extend(encoder_output)

            # Additional prediction info
            for k, v in batch_predictions.items():
                if k in PREDICTION_COLUMNS:
                    continue
                if self.config["save_all_predictions"] or k in self.kept_prediction_columns:
                    all_predictions[k].extend(v)

            test_step += 1
            inference_timer.step()

            if (i + 1) % self.config["log_interval"] == 0 or (i + 1) == self.steps_per_inference:
                logger.info(
                    f"[Batch {i + 1:05d}/{self.steps_per_inference:05d}] "
                    f"[{inference_timer.get_time_str()}/{inference_timer.get_eta_str()}] "  # noqa: E501
                    f"{inference_timer.get_step_time_rate_str()}: "
                )

        logger.info(f"Time taken for {self.config['data_path']} is {inference_timer.get_delta():.1f} seconds")

        logger.info("Prediction complete.")
        self.accelerator.wait_for_everyone()

        if self.accelerator.num_processes > 1:
            logger.info("Gathering predictions from all processes...")

        # Broadcast all predictions to all processes
        for key, value in all_predictions.items():
            all_predictions[key] = self.accelerator.gather_for_metrics(value, use_gather_object=True)

        if self.save_encoder_outputs:
            all_encoder_outputs = self.accelerator.gather_for_metrics(all_encoder_outputs, use_gather_object=True)

        if self.accelerator.is_main_process:
            pred_df = self.predictions_to_df(all_predictions)
            pred_df = self.postprocess_predictions(pred_df)

            results_dict = None
            if not self.denovo:
                logger.info("Calculating metrics...")

                results_dict = self.calculate_metrics(pred_df)

            self.save_predictions(pred_df, results_dict)

            if self.save_encoder_outputs:
                self.save_encoder_outputs_to_parquet(pred_df["spectrum_id"].to_list(), all_encoder_outputs)
        else:
            pred_df = None

        return pred_df

    def _tokens_to_proforma(self, tokens: list[Token] | None) -> str:
        """Convert a list of tokens to a ProForma compliant string.

        Leading non-amino-acid tokens are N-terminal modifications. They form a single
        ProForma N-terminal group, written as one run of tags closed by one hyphen, so
        ``["[UNIMOD:5]", "[UNIMOD:385]", "P", "E", "P"]`` becomes ``"[UNIMOD:5][UNIMOD:385]-PEP"``.
        ProForma allows any number of tags in that group but only one group: the hyphen must be
        followed by a sequence starting with an amino acid, so ``[UNIMOD:5]-[UNIMOD:385]-PEP``
        is invalid.

        A vocabulary may also carry a composite modification as one token (e.g.
        ``[UNIMOD:5][UNIMOD:385]`` in the v1.3.0 set), in which case a single token
        already spells the whole group.

        Tokens that ProForma can't express raise instead of producing a string that misstates the
        peptide: an N-terminal modification after the first residue (it would read as a
        modification of the residue before it), or N-terminal modifications with no residue at all.
        Predictions never contain the first since every decoder keeps N-terminal modifications at
        the N-terminus, and `_blank_residueless` turns the second into an empty prediction.

        Args:
            tokens: The tokens of a peptide, N-terminus first.

        Returns:
            The ProForma string, empty for no tokens.

        Raises:
            ValueError: If the tokens have an N-terminal modification after the first residue, or
                no residue.
        """
        if tokens is None:
            return ""

        n_terminal: list[Token] = []
        index = 0
        while index < len(tokens) and ResidueSet.is_standalone_modification(tokens[index]):
            n_terminal.append(tokens[index])
            index += 1

        if n_terminal and index == len(tokens):
            raise ValueError(f"{''.join(tokens)} has N-terminal modification tokens but no residue, so it is not a peptide and has no ProForma form.")

        misplaced = [token for token in tokens[index + 1 :] if ResidueSet.is_standalone_modification(token)]
        if misplaced:
            raise ValueError(
                f"{''.join(tokens)} has N-terminal modification tokens after the first residue ({', '.join(misplaced)}); "
                "ProForma would read each as a modification of the residue before it."
            )

        prefix = f"{''.join(n_terminal)}-" if n_terminal else ""
        return prefix + "".join(tokens[index:])

    @staticmethod
    def _is_residueless(tokens: list[Token]) -> bool:
        """Whether a prediction has N-terminal modification tokens but no residue, so it isn't a peptide.

        Args:
            tokens: The tokens of a prediction.

        Returns:
            True if there are tokens and none of them is a residue.
        """
        return bool(tokens) and all(not token or not token[0].isalpha() for token in tokens)

    def _blank_residueless(
        self, pred_df: pl.DataFrame, tokens: list[list[str]], prefix: str = "", suffix: str = ""
    ) -> tuple[pl.DataFrame, list[list[str]]]:
        """Report residueless predictions as no prediction, with the scores of no prediction.

        A decoder that finishes no sequence returns an empty prediction with log-probability
        -inf. A prediction of N-terminal modifications alone becomes the same, so its sequence
        score (and so its confidence) and token scores don't describe a sequence that isn't
        written.

        Args:
            pred_df: The predictions.
            tokens: The token lists of the prediction column `<prefix>predictions<suffix>`.
            prefix: The prediction column's prefix, e.g. `instanovo_`.
            suffix: The prediction column's suffix, e.g. `_beam_0`.

        Returns:
            `pred_df` with this column's scores blanked where the prediction is residueless, and
            `tokens` with residueless predictions replaced by empty lists.
        """
        residueless = [self._is_residueless(x) for x in tokens]
        if not any(residueless):
            return pred_df, tokens
        for sequence, blank in zip(tokens, residueless, strict=True):
            if blank:
                logger.warning(f"Prediction {''.join(sequence)} has N-terminal modification tokens but no residue; reporting it as no prediction.")
        updates = []
        for template in _SEQUENCE_SCORE_COLUMNS:
            column = template.format(prefix=prefix, suffix=suffix)
            if column in pred_df.columns:
                values = [-float("inf") if blank else value for blank, value in zip(residueless, pred_df[column].to_list(), strict=True)]
                updates.append(pl.Series(column, values, dtype=pred_df.schema[column]))
        for template in _TOKEN_SCORE_COLUMNS:
            column = template.format(prefix=prefix, suffix=suffix)
            if column in pred_df.columns:
                values = [[] if blank else value for blank, value in zip(residueless, pred_df[column].to_list(), strict=True)]
                updates.append(pl.Series(column, values, dtype=pred_df.schema[column]))
        if updates:
            pred_df = pred_df.with_columns(updates)
        return pred_df, [[] if blank else value for blank, value in zip(residueless, tokens, strict=True)]

    def _as_tokens(self, sequence: list[Token] | str | float | None) -> list[Token]:
        """Return a prediction as a token list, tokenizing it if a decoder returned a string.

        Args:
            sequence: A cell of a prediction column: a token list, a string, or a missing value
                (NaN or None) where the merge onto the dataset's rows found no prediction.

        Returns:
            The tokens, empty for a missing value.
        """
        tokens: list[Token] = []
        if isinstance(sequence, list):
            tokens = sequence
        elif isinstance(sequence, str):
            tokens = self.residue_set.tokenize(sequence)
        return tokens

    def _format_sequence_columns(self, pred_df: pl.DataFrame) -> pl.DataFrame:
        """Format every secondary prediction column like the main `predictions` column.

        Beam columns (``predictions_beam_<k>``) and the per-model columns written by a combined
        run (``instanovo_predictions``, ``instanovoplus_predictions_beam_<k>``, ...) become
        ProForma strings, each with a comma-separated ``..._tokenised...`` companion column.
        """
        for column in list(pred_df.columns):
            match = _SEQUENCE_COLUMN.fullmatch(column)
            if match is None or column == "predictions":
                continue
            pred_df, tokens = self._blank_residueless(
                pred_df, [self._as_tokens(x) for x in pred_df[column].to_list()], match["prefix"], match["suffix"]
            )
            tokenised_column = f"{match['prefix']}predictions_tokenised{match['suffix']}"
            pred_df = pred_df.with_columns(
                pl.Series(tokenised_column, [", ".join(x) for x in tokens], dtype=pl.String),
                pl.Series(column, [self._tokens_to_proforma(x) for x in tokens], dtype=pl.String),
            )
        return pred_df

    def predictions_to_df(self, predictions: dict[str, list]) -> pl.DataFrame:
        """Convert the predictions to a polars DataFrame.

        Args:
            predictions: The predictions dictionary

        Returns:
            The predictions dataframe, one row per test spectrum in dataset order
        """
        index_cols = self.config["index_columns"]
        index_cols = [x for x in index_cols if x in self.test_dataset.column_names]
        index_cols.append("prediction_id")
        index_df = cast(pl.DataFrame, self.test_dataset.select_columns(index_cols).to_polars()).select(index_cols)

        pred_df = pl.DataFrame(predictions, strict=False)
        pred_df = pred_df.with_columns(pl.col("prediction_id").cast(index_df.schema["prediction_id"]))
        # Drop duplicates caused by padding multiple processes
        pred_df = pred_df.unique(subset=["prediction_id"], keep="first", maintain_order=True)

        pred_df = index_df.with_row_index("_row").join(pred_df, on="prediction_id", how="left").sort("_row").drop("_row")

        # Some column processing
        pred_df, tokens = self._blank_residueless(pred_df, [self._as_tokens(x) for x in pred_df["predictions"].to_list()])
        pred_df = pred_df.with_columns(
            pl.Series("predictions_tokenised", [", ".join(x) for x in tokens], dtype=pl.String),
            pl.Series("predictions", [self._tokens_to_proforma(x) for x in tokens], dtype=pl.String),
            pl.Series("confidence", np.exp(pred_df["prediction_log_probability"].to_numpy()), dtype=pl.Float64),
            pl.Series("targets", [self._tokens_to_proforma(self._as_tokens(x)) for x in pred_df["targets"].to_list()], dtype=pl.String),
        )
        pred_df = self._format_sequence_columns(pred_df)
        # No prediction has no mass to compare with the precursor.
        delta_mass_ppm = [
            float(np.min(np.abs(self.metrics.matches_precursor(seq, mz, charge)[1]))) if seq else float("nan")
            for seq, mz, charge in zip(
                pred_df["predictions_tokenised"].to_list(), pred_df["precursor_mz"].to_list(), pred_df["precursor_charge"].to_list(), strict=True
            )
        ]
        pred_df = pred_df.with_columns(pl.Series("delta_mass_ppm", delta_mass_ppm, dtype=pl.Float64))

        renames = {
            "predictions": self.prediction_col,
            "predictions_tokenised": self.prediction_tokenised_col,
            "prediction_log_probability": self.log_probs_col,
            "prediction_token_log_probabilities": self.token_log_probs_col,
        }
        pred_df = pred_df.rename({old: new for old, new in renames.items() if old in pred_df.columns})

        if self.denovo:
            pred_df = pred_df.drop("targets")

        return pred_df

    def _fragment_ambiguity(self, pred_df: pl.DataFrame, targets: list[str], predictions: list[str]) -> dict[str, float]:
        """Cleavage coverage, fully determined spectra and recall up to the spectra's own ambiguity.

        Computed from the peaks of the evaluated spectra (see `instanovo.utils.fragment_support`),
        overall and per group, and logged under `predict/fragment/`. Skipped when
        `fragment_tolerance_ppm` is unset or the spectra are not available row for row.

        Args:
            pred_df: The predictions, one row per spectrum of the test dataset, in its order.
            targets: The labels.
            predictions: The tokenised predictions.

        Returns:
            `fragment_<metric>` overall and `<group>_fragment_<metric>` per group.
        """
        tolerance_ppm = self.config["fragment_tolerance_ppm"]
        dataset = getattr(self, "test_dataset", None)
        columns = (MzArray.COLUMN_NAME, PrecursorCharge.COLUMN_NAME)
        if not tolerance_ppm or dataset is None or not set(columns) <= set(dataset.column_names) or len(dataset) != len(pred_df):
            return {}
        spectra = dataset.select_columns(list(columns))
        mz = [np.asarray(row[MzArray.COLUMN_NAME], dtype=float) for row in spectra]
        charges = [int(row[PrecursorCharge.COLUMN_NAME]) for row in spectra]

        def tokens(peptide: Any) -> list[str]:
            return list(self.metrics._split_peptide(peptide)) if isinstance(peptide, (str, list)) and len(peptide) else []

        target_tokens = [tokens(t) for t in targets]
        prediction_tokens = [tokens(p) for p in predictions]
        subsets: dict[str | None, list[int]] = {None: list(range(len(pred_df)))}
        if self.using_groups and "group" in pred_df.columns:
            for index, group in enumerate(pred_df["group"]):
                if group != "no_group":
                    subsets.setdefault(str(group), []).append(index)

        results: dict[str, float] = {}
        for group, rows in subsets.items():
            scalars = ambiguity_metrics(
                [target_tokens[i] for i in rows],
                [prediction_tokens[i] for i in rows],
                [mz[i] for i in rows],
                [charges[i] for i in rows],
                self.residue_set,
                float(tolerance_ppm),
            )
            for name, value in scalars.items():
                results[f"fragment_{name}" if group is None else f"{group}_fragment_{name}"] = value
                if self.tracker is not None:
                    self.tracker.log_scalar(metric_key("predict", name, group, evaluation="fragment"), value)
            if group is None and scalars:
                logger.info("What the spectra can tell apart:")
                for name, value in scalars.items():
                    logger.info(f"  {name:28s}{value:.5f}")
        return results

    def postprocess_predictions(self, pred_df: pl.DataFrame) -> pl.DataFrame:
        """Postprocess the predictions.

        Optionally, this can be used to modify the predictions, eg. ensembling.
        By default, this does nothing.

        Args:
            pred_df: The predictions dataframe

        Returns:
            The postprocessed predictions dataframe
        """
        return pred_df

    def calculate_metrics(
        self,
        pred_df: pl.DataFrame,
    ) -> dict[str, Any] | None:
        """Calculate the metrics.

        The optional filter sections below log an additional view of the run. They must not
        disturb `predictions`, which the per-group results at the end are computed from.

        Args:
            pred_df: The predictions dataframe

        Returns:
            The results dictionary containing the metrics
        """
        predictions: list[str] = pred_df[self.prediction_tokenised_col].to_list()
        targets: list[str] = pred_df["targets"].to_list()
        log_probs = pred_df[self.log_probs_col].to_numpy()
        delta_mass_ppm = pred_df["delta_mass_ppm"].to_numpy()

        aa_prec, aa_recall, pep_recall, pep_prec = self.metrics.compute_precision_recall(targets, predictions)
        aa_er = self.metrics.compute_aa_er(targets, predictions)
        pep_precision_recall_auc = self.metrics.calc_pep_precision_recall_auc(
            targets,
            predictions,
            np.exp(log_probs),
        )
        curves = self.metrics.precision_coverage_curves(targets, predictions, np.exp(log_probs))
        coverage_aucs = precision_coverage_aucs(curves) | precision_at_coverage(curves["pep"], self._operating_coverages())
        curve_frames = [self._curve_frame(curves, "all")]
        beams = self._beam_predictions(pred_df)
        run_scalars = self._run_scalars(targets, predictions, delta_mass_ppm, beams)

        # Evaluations a distribution adds on top of the metrics above, see `extra_evaluations`.
        extra_results = run_extra_evaluations(
            self.metrics,
            list(targets),
            list(predictions),
            list(pred_df["group"]) if self.using_groups and "group" in pred_df else None,
            self.tracker,
            prefix="predict",
        )
        # What the spectra themselves can tell apart: cleavage coverage and recall up to that ambiguity.
        extra_results |= self._fragment_ambiguity(pred_df, targets, predictions)

        self.substitutions = self.metrics.substitution_table(
            list(targets), list(predictions), list(pred_df["group"]) if self.using_groups and "group" in pred_df else None
        )
        if self.tracker is not None:
            self.tracker.log_substitutions(self.substitutions, prefix="predict")
            self.tracker.log_substitution_heatmap(self.substitutions, prefix="predict")
            if self.train_residue_counts is not None:
                recall_vs_training = self.tracker.log_recall_vs_training(
                    residue_precision_recall(self.substitutions), self.train_residue_counts, prefix="predict"
                )
                self.tracker.log_recall_vs_training_figure(
                    recall_vs_training, prefix="predict", suppressed=self.suppressed_residues_for(self.residue_set)
                )

        logger.info("Performance:")
        logger.info(f"  aa_er       {aa_er:.5f}")
        logger.info(f"  aa_prec     {aa_prec:.5f}")
        logger.info(f"  aa_recall   {aa_recall:.5f}")
        logger.info(f"  pep_prec    {pep_prec:.5f}")
        logger.info(f"  pep_recall  {pep_recall:.5f}")
        logger.info(f"  pep_precision_recall_auc  {pep_precision_recall_auc:.5f}")
        for name, value in (coverage_aucs | run_scalars).items():
            logger.info(f"  {name}  {value:.5f}")

        if self.tracker is not None:
            self.tracker.log_params(self.metrics.settings())
            self.tracker.log_scalar("predict/aa_er", aa_er)
            self.tracker.log_scalar("predict/aa_prec", aa_prec)
            self.tracker.log_scalar("predict/aa_recall", aa_recall)
            self.tracker.log_scalar("predict/pep_prec", pep_prec)
            self.tracker.log_scalar("predict/pep_recall", pep_recall)
            self.tracker.log_scalar("predict/pep_precision_recall_auc", pep_precision_recall_auc)
            self._log_finite_scalars(coverage_aucs | run_scalars, "predict")

            if self.config["mlflow_log_evaluations"]:
                # MLflow evaluation logging takes pandas.
                eval_df = pl.DataFrame(
                    {
                        "target": targets,
                        "prediction": predictions,
                        "confidence": np.exp(log_probs),
                        "delta_mass_ppm": delta_mass_ppm,
                    }
                )
                self.tracker.log_mlflow_evaluation(
                    data=eval_df.to_pandas(),
                    dataset_name=str(self.config.get("run_name", "predict_evaluation")),
                    context="predict_evaluation",
                    targets_col="target",
                    predictions_col="prediction",
                    confidence_col="confidence",
                    delta_mass_col="delta_mass_ppm",
                    peptide_metrics=self.metrics,
                    log_artifacts=self.config["mlflow_eval_log_artifacts"],
                )

        for fdr in fdr_levels(self.config["filter_fdr_threshold"]):
            _, threshold = self.metrics.find_recall_at_fdr(
                targets,
                predictions,
                np.exp(log_probs),
                fdr=fdr,
            )
            aa_prec, aa_recall, pep_recall, pep_prec = self.metrics.compute_precision_recall(
                targets,
                predictions,
                np.exp(log_probs),
                threshold=threshold,
            )
            logger.info(f"Performance at {fdr * 100:.1f}% FDR:")
            logger.info(f"  aa_prec     {aa_prec:.5f}")
            logger.info(f"  aa_recall   {aa_recall:.5f}")
            logger.info(f"  pep_prec    {pep_prec:.5f}")
            logger.info(f"  pep_recall  {pep_recall:.5f}")
            logger.info(f"  confidence  {threshold:.5f}")
            if self.tracker is not None:
                self.tracker.log_scalar(f"predict/pep_recall_at_{fdr:.3f}_fdr", pep_recall)

        filter_precursor_ppm = self.config["filter_precursor_ppm"]
        if filter_precursor_ppm and delta_mass_ppm is not None:
            idx = delta_mass_ppm < filter_precursor_ppm
            logger.info(f"Performance with filtering at {filter_precursor_ppm} ppm delta mass:")
            if np.sum(idx) > 0:
                filtered_preds = _blank_unless(predictions, idx)
                aa_prec, aa_recall, pep_recall, pep_prec = self.metrics.compute_precision_recall(targets, filtered_preds)
                logger.info(f"  aa_prec     {aa_prec:.5f}")
                logger.info(f"  aa_recall   {aa_recall:.5f}")
                logger.info(f"  pep_prec    {pep_prec:.5f}")
                logger.info(f"  pep_recall  {pep_recall:.5f}")
                logger.info(f"Rows filtered: {len(predictions) - np.sum(idx)} ({(len(predictions) - np.sum(idx)) / len(predictions) * 100:.2f}%)")
                if np.sum(idx) < 1000:
                    logger.info(f"Metrics calculated on a small number of samples ({np.sum(idx)}), interpret with care!")
            else:
                logger.info("No predictions met criteria, skipping metrics.")

        model_confidence_no_pred = self.config["filter_confidence"]
        if model_confidence_no_pred:
            idx = np.exp(log_probs) > model_confidence_no_pred
            logger.info(f"Performance with filtering confidence < {model_confidence_no_pred}")
            if np.sum(idx) > 0:
                filtered_preds = _blank_unless(predictions, idx)
                aa_prec, aa_recall, pep_recall, pep_prec = self.metrics.compute_precision_recall(targets, filtered_preds)
                logger.info(f"  aa_prec     {aa_prec:.5f}")
                logger.info(f"  aa_recall   {aa_recall:.5f}")
                logger.info(f"  pep_prec    {pep_prec:.5f}")
                logger.info(f"  pep_recall  {pep_recall:.5f}")
                logger.info(f"Rows filtered: {len(predictions) - np.sum(idx)} ({(len(predictions) - np.sum(idx)) / len(predictions) * 100:.2f}%)")
                if np.sum(idx) < 1000:
                    logger.info(f"Metrics calculated on a small number of samples ({np.sum(idx)}), interpret with care!")
            else:
                logger.info("No predictions met criteria, skipping metrics.")

        # Evaluate individual result files
        results_dict: dict[str, Any] | None = None
        if self.using_groups and not self.denovo:
            logger.info("Evaluating individual result files.")
            # Which run and which models produced the row, as each predictor describes itself.
            results_dict = dict(self.results_metadata())
            # The matching rule, so a results file can be compared only with one scored the same way.
            results_dict.update({key: [value] for key, value in self.metrics.settings().items()})
            results_dict.update({key: [value] for key, value in extra_results.items()})
            groups = pred_df["group"]
            for group in groups.unique(maintain_order=True).to_list():
                if group == "no_group":
                    continue
                idx = (groups == group).to_numpy()
                _group_preds = [p for p, keep in zip(predictions, idx, strict=True) if keep]
                _group_targs = [t for t, keep in zip(targets, idx, strict=True) if keep]
                _group_probs = log_probs[idx]
                aa_prec, aa_recall, pep_recall, pep_prec = self.metrics.compute_precision_recall(_group_targs, _group_preds)
                aa_er = self.metrics.compute_aa_er(_group_targs, _group_preds)
                pep_precision_recall_auc = self.metrics.calc_pep_precision_recall_auc(_group_targs, _group_preds, _group_probs)
                group_curves = self.metrics.precision_coverage_curves(_group_targs, _group_preds, np.exp(_group_probs))
                curve_frames.append(self._curve_frame(group_curves, str(group)))
                group_scalars = {
                    "aa_prec": aa_prec,
                    "aa_recall": aa_recall,
                    "pep_recall": pep_recall,
                    "pep_prec": pep_prec,
                    "aa_er": aa_er,
                    "pep_precision_recall_auc": pep_precision_recall_auc,
                    **precision_coverage_aucs(group_curves),
                    **precision_at_coverage(group_curves["pep"], self._operating_coverages()),
                }

                for fdr in fdr_levels(self.config["filter_fdr_threshold"]):
                    _, threshold = self.metrics.find_recall_at_fdr(_group_targs, _group_preds, np.exp(_group_probs), fdr=fdr)
                    _, _, pep_recall_at_fdr, _ = self.metrics.compute_precision_recall(
                        _group_targs,
                        _group_preds,
                        np.exp(_group_probs),
                        threshold=threshold,
                    )
                    group_scalars[f"pep_recall_at_{fdr:.3f}_fdr"] = pep_recall_at_fdr

                group_scalars |= self._run_scalars(
                    _group_targs,
                    _group_preds,
                    delta_mass_ppm[idx],
                    [[prediction for prediction, keep in zip(beam, idx, strict=True) if keep] for beam in beams],
                )
                results_dict.update({f"{group}_{name}": [value] for name, value in group_scalars.items()})
                self._log_finite_scalars(group_scalars, "predict", group=group)

                if self.tracker is not None and self.config["mlflow_log_evaluations"]:
                    group_eval_df = pl.DataFrame(
                        {
                            "target": _group_targs,
                            "prediction": _group_preds,
                            "confidence": np.exp(_group_probs),
                        }
                    )
                    self.tracker.log_mlflow_evaluation(
                        data=group_eval_df.to_pandas(),
                        dataset_name=f"{group}_predict_evaluation",
                        context=f"predict_evaluation_{group}",
                        targets_col="target",
                        predictions_col="prediction",
                        confidence_col="confidence",
                        peptide_metrics=self.metrics,
                        log_artifacts=self.config["mlflow_eval_log_artifacts"],
                    )

        self.precision_coverage_curves = pl.concat(curve_frames)
        if self.tracker is not None and self.config["mlflow_eval_log_artifacts"]:
            self.tracker.log_text(PRECISION_COVERAGE_ARTIFACT, self.precision_coverage_curves.write_csv())
            self.tracker.log_figure("precision_coverage", plot_precision_coverage(self.precision_coverage_curves))

        self.evaluation_tables = self._evaluation_tables(pred_df, targets, predictions, np.exp(log_probs))
        calibration_errors = expected_calibration_error(self.evaluation_tables["calibration"])
        if ALL_GROUPS in calibration_errors:
            logger.info(f"  ece         {calibration_errors[ALL_GROUPS]:.5f}")
        if results_dict is not None:
            results_dict.update({f"{group}_ece": [ece] for group, ece in calibration_errors.items() if group != ALL_GROUPS})
        if self.tracker is not None:
            self.tracker.log_evaluation_tables(self.evaluation_tables, prefix="predict")
            self.tracker.log_calibration_plot(self.evaluation_tables["calibration"], prefix="predict")
        return results_dict

    @property
    def unrefined_prediction_column(self) -> str | None:
        """The column holding each prediction before refinement, in a run that refines, None otherwise."""
        return None

    def _evaluation_tables(
        self,
        pred_df: pl.DataFrame,
        targets: list[str],
        predictions: list[str],
        confidence: np.ndarray,
    ) -> dict[str, pl.DataFrame]:
        """Recall by length and by charge, calibration, and in a refinement run, refinement flips.

        Args:
            pred_df: The predictions dataframe.
            targets: The target peptides.
            predictions: The predicted peptides, tokenised.
            confidence: The confidence of each prediction.

        Returns:
            The tables, keyed by name, see `instanovo.utils.evaluation_tables`.
        """
        groups = pred_df["group"].cast(pl.String).to_list() if self.using_groups and "group" in pred_df.columns else None
        charges = pred_df["precursor_charge"].to_numpy() if "precursor_charge" in pred_df.columns else None
        tables = evaluation_tables(self.metrics, targets, predictions, confidence, groups=groups, charges=charges)

        column = self.unrefined_prediction_column
        if column is not None:
            if column in pred_df.columns:
                tables["refinement_flips"] = refinement_flips(self.metrics, targets, pred_df[column].to_list(), predictions, groups=groups)
            else:
                logger.warning(f"Refinement flips need the predictions before refinement, in `{column}`; set `save_all_predictions` to keep them.")
        return tables

    def _operating_coverages(self) -> list[float]:
        """The coverages to report peptide precision at (`report_precision_at_coverage`)."""
        return [float(c) for c in self.config["report_precision_at_coverage"] or []]

    @staticmethod
    def _beam_predictions(pred_df: pl.DataFrame) -> list[list[str]]:
        """The token column of each beam, best beam first, empty without beams."""
        beams = {int(match["beam"]): column for column in pred_df.columns if (match := _BEAM_TOKENS_COLUMN.fullmatch(column))}
        return [pred_df[beams[beam]].to_list() for beam in sorted(beams)]

    def _run_scalars(
        self,
        targets: list[str],
        predictions: list[str],
        delta_mass_ppm: np.ndarray,
        beams: list[list[str]],
    ) -> dict[str, float]:
        """The no-prediction rate, the precursor-match rate, and with beams, peptide recall over the top beams.

        Args:
            targets: The target peptides.
            predictions: The predicted peptides.
            delta_mass_ppm: Each prediction's mass error against its precursor in ppm, NaN for no prediction.
            beams: The predictions of each beam, best beam first.

        Returns:
            Metric name to value, a value is NaN when it has nothing to count.
        """
        scalars = {"no_prediction_rate": no_prediction_rate(list(predictions))}
        tolerance_ppm = self.config["precursor_tolerance_ppm"]
        if tolerance_ppm is not None:
            scalars["precursor_match_rate"] = precursor_match_rate(np.asarray(delta_mass_ppm, dtype=float), tolerance_ppm)
        if beams:
            scalars |= self.metrics.recall_at_k(list(targets), beams)
        return scalars

    def _log_finite_scalars(self, scalars: dict[str, float], prefix: str, group: str | None = None) -> None:
        """Log each scalar in `prefix`'s section, or `group`'s, leaving out NaN, which the tracker rejects."""
        if self.tracker is None:
            return
        for name, value in scalars.items():
            if not np.isnan(value):
                self.tracker.log_scalar(metric_key(prefix, name, group), value)

    @staticmethod
    def _curve_frame(curves: dict[str, pl.DataFrame], group: str) -> pl.DataFrame:
        """Stack the curve of each level into one table, downsampled for storing and plotting.

        Args:
            curves: The curve at each level, from `Metrics.precision_coverage_curves`.
            group: The group the curves are for, or `all`.

        Returns:
            Columns `group`, `level`, `threshold`, `coverage`, `precision` and `recall`.
        """
        return precision_coverage_table(curves, group)

    def _precision_coverage_curve_path(self) -> str | None:
        """Where the curve table is saved: beside the results file, or else beside the predictions."""
        base = self.config["result_file_path"] if self.using_groups else None
        base = base or self.output_path
        if base is None:
            return None
        root, _ = os.path.splitext(base)
        return f"{root}_precision_coverage.csv"

    def save_predictions(self, pred_df: pl.DataFrame | None, results_dict: dict[str, Any] | None = None) -> None:
        """Save the predictions to a file.

        Args:
            pred_df: The predictions dataframe
            results_dict: The results dictionary containing the metrics
        """
        # Save metrics to a file
        if self.using_groups and not self.denovo and results_dict is not None:
            result_path = self.config["result_file_path"]
            logger.info(f"Saving metrics to {result_path}.")
            local_path = self.s3.get_local_path(result_path, missing_ok=True)
            results_df = _results_as_text(results_dict)
            if local_path is not None and os.path.exists(local_path):
                # Earlier rows are kept as written, new metric columns are added at the end.
                previous_df = pl.read_csv(local_path, infer_schema=False)
                results_df = pl.concat([previous_df, results_df], how="diagonal")

            self.s3.upload_to_s3_wrapper(lambda target: write_csv(results_df, target), result_path)
            for name, table in self.evaluation_tables.items():
                self._save_evaluation_table(table, f"{os.path.splitext(result_path)[0]}_{name}.csv")
            if self.substitutions is not None:
                self._save_evaluation_table(self.substitutions, substitution_table_path(result_path))

        # Save the precision-coverage curves
        curve_path = self._precision_coverage_curve_path()
        if self.precision_coverage_curves is not None and curve_path is not None:
            logger.info(f"Saving precision-coverage curves to {curve_path}.")
            self.s3.upload_to_s3_wrapper(self.precision_coverage_curves.write_csv, curve_path)

        # Save individual result files per group
        if self.using_groups and self._group_output is not None and pred_df is not None:
            logger.info("Saving individual result files per group.")
            for group in pred_df["group"].unique(maintain_order=True).to_list():
                if self._group_output.get(group) is not None:
                    group_df = pred_df.filter(pl.col("group") == group)
                    self.s3.upload_to_s3_wrapper(lambda target, df=group_df: write_csv(df, target), self._group_output[group])

        # Save output
        if self.output_path is not None and pred_df is not None:
            logger.info(f"Saving predictions to {self.output_path}.")
            self.s3.upload_to_s3_wrapper(lambda target: write_csv(pred_df, target), self.output_path)
            logger.info(f"Predictions saved to {self.output_path}")

            # Upload to Aichor
            if S3FileHandler._aichor_enabled() and not self.output_path.startswith("s3://"):
                self.s3.upload(self.output_path, S3FileHandler.convert_to_s3_output(self.output_path))

    def _save_evaluation_table(self, table: pl.DataFrame, table_path: str) -> None:
        """Append a table to `table_path`, keyed by `run_name` as the results file is.

        Args:
            table: A table from `instanovo.utils.evaluation_tables` or `Metrics.substitution_table`.
            table_path: Where the table goes, beside the results file.
        """
        table = table.select(pl.lit(self.config.get("run_name"), dtype=pl.String).alias("run_name"), pl.all())
        local_path = self.s3.get_local_path(table_path, missing_ok=True)
        if local_path is not None and os.path.exists(local_path):
            table = pl.concat([pl.read_csv(local_path, schema=table.schema), table])
        logger.info(f"Saving {os.path.basename(table_path)} to {table_path}.")
        self.s3.upload_to_s3_wrapper(table.write_csv, table_path)

    def save_encoder_outputs_to_parquet(self, spectrum_ids: list[str], encoder_outputs: list[np.ndarray]) -> None:
        """Save the encoder outputs to a file.

        Args:
            spectrum_ids: The spectrum ids
            encoder_outputs: The encoder outputs
        """
        if len(encoder_outputs) == 0:
            logger.warning(f"No encoder outputs were returned by the decoder {type(self.decoder)}.")
            logger.warning("Skipping encoder output saving.")
            return

        if self.encoder_output_path is not None:
            encoder_outputs_fp32 = np.stack(encoder_outputs).astype(np.float32)
            encoder_output_df = pl.DataFrame(
                {"spectrum_id": spectrum_ids, **{f"spectrum_encoding_{i}": encoder_outputs_fp32[:, i] for i in range(encoder_outputs_fp32.shape[1])}}
            )

            logger.info(f"Saving encoder outputs to {self.encoder_output_path}.")
            self.s3.upload_to_s3_wrapper(encoder_output_df.write_parquet, self.encoder_output_path)


def _blank_unless(predictions: list[str], keep: np.ndarray) -> list[str]:
    """Return a new list of `predictions` with every prediction not kept replaced by ""."""
    return [prediction if kept else "" for prediction, kept in zip(predictions, keep, strict=True)]


def _results_as_text(results_dict: dict[str, Any]) -> pl.DataFrame:
    """One row of metrics as text columns, in the form the results file stores them.

    Values are written with `str`, so floats keep their shortest round-trip form and booleans
    read `True`/`False`. None and NaN are missing values.
    """
    row = {name: value[0] if isinstance(value, list) else value for name, value in results_dict.items()}
    text = {name: None if value is None or (isinstance(value, float) and math.isnan(value)) else str(value) for name, value in row.items()}
    return pl.DataFrame({name: [value] for name, value in text.items()}, schema=dict.fromkeys(text, pl.String))

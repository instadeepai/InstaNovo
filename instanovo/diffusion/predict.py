from collections.abc import MutableMapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from accelerate.utils import broadcast_object_list
from datasets import Dataset
from jaxtyping import Integer
from omegaconf import DictConfig, OmegaConf

from instanovo.__init__ import console
from instanovo.common import AccelerateDeNovoPredictor, DataProcessor
from instanovo.common.predictor import ModelT
from instanovo.constants import (
    REFINEMENT_COLUMN,
    REFINEMENT_PROBABILITY_COLUMN,
    SpecialTokens,
)
from instanovo.diffusion.data import DiffusionDataProcessor
from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus
from instanovo.inference.diffusion import DiffusionDecoder
from instanovo.inference.interfaces import Decoder
from instanovo.transformer.model import InstaNovo
from instanovo.transformer.predict import TransformerPredictor
from instanovo.types import Peptide
from instanovo.types.batch import Batch
from instanovo.types.sequences import Token
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.metrics import isotope_error_bounds

logger = ColorLog(console, __name__).logger

CONFIG_PATH = Path(__file__).parent.parent / "configs"


def refinement_metadata(config: DictConfig) -> dict[str, Any]:
    """The InstaNovo+ model of a run and how it refined, for the grouped results row."""
    return {
        "instanovo_plus_model": config["instanovo_plus_model"],
        "refine": config["refine"],
        "refine_all": config["refine_all"],
    }


class DiffusionPredictionMixin(AccelerateDeNovoPredictor[ModelT]):
    """Loading InstaNovo+ and predicting with it, for the predictors that run it.

    The type parameter is the class of the predictor's main model:
    - `DiffusionPredictor` predicts with InstaNovo+ alone, so it is `InstaNovoPlus`.
    - `CombinedPredictor` predicts with the transformer, so it is `InstaNovo`. InstaNovo+ is a second model
      there, held in `diffusion_model`, that refines the transformer's predictions.
    """

    refine: bool
    refine_all: bool
    refine_threshold: float
    precursor_tolerance_ppm: float

    def diffusion_load_model(self) -> tuple[InstaNovoPlus, DictConfig]:
        """Load the InstaNovo+ model."""
        model_path = self.config["instanovo_plus_model"]

        logger.info(f"Loading InstaNovo+ model {model_path}")
        model_id = None
        if model_path in InstaNovoPlus.get_pretrained():
            # Using a pretrained model from models.json
            model_id = model_path
            model, model_config = InstaNovoPlus.from_pretrained(
                model_path, override_config={"peak_embedding_dtype": "float32"} if self.config["mps"] else None
            )
        else:
            model_path = self.s3.get_local_path(model_path)
            assert model_path is not None
            model, model_config = InstaNovoPlus.load(model_path, override_config={"peak_embedding_dtype": "float32"} if self.config["mps"] else None)
            self.train_residue_counts = self.load_train_residue_counts(model_path)

        self.log_checkpoint("instanovoplus", model.loaded_from, model.residue_set, model_id)
        return model, model_config

    def diffusion_get_predictions(self, batch: Batch) -> dict[str, Any]:
        """InstaNovo+ predictions for a batch, decoded with `self.decoder`."""
        num_beams = self.config["num_beams"]
        batch_size = batch["spectra"].size(0)

        batch_results: dict[str, Any] = self.decoder.decode(
            initial_sequence=batch[REFINEMENT_COLUMN] if self.refine else None,
            spectra=batch["spectra"],
            precursors=batch["precursors"],
            spectra_padding_mask=batch["spectra_mask"],
            beam_size=num_beams,
            precursor_tolerance_ppm=self.config["precursor_tolerance_ppm"],
            max_isotope=max(isotope_error_bounds(self.config["isotope_error_range"])),
            return_encoder_output=self.save_encoder_outputs,
            encoder_output_reduction=self.encoder_output_reduction,
        )

        if "peptides" in batch:
            targets = [self.residue_set.decode(seq, reverse=False) for seq in batch["peptides"]]
        else:
            targets = [None] * batch_size

        batch_results["targets"] = targets
        # The output has a token log-probability column, but InstaNovo+ scores whole sequences only.
        batch_results["prediction_token_log_probabilities"] = [None] * batch_size

        if self.refine:
            unrefined_preds = [self.residue_set.decode(seq, reverse=False) for seq in batch[REFINEMENT_COLUMN]]
            batch_results["unrefined_predictions"] = unrefined_preds

            if not self.refine_all:
                unrefined_matches = []
                for i in range(batch_size):
                    matches, _ = self.metrics.matches_precursor(
                        unrefined_preds[i],
                        batch["precursors"][i][2].item(),
                        int(batch["precursors"][i][1].item()),
                        precursor_tolerance_ppm=self.precursor_tolerance_ppm,
                    )
                    unrefined_matches.append(matches)

                for i in range(batch_size):
                    refine_prob = batch[REFINEMENT_PROBABILITY_COLUMN][i].item()
                    if self.refine_threshold is not None:
                        if (
                            refine_prob < self.refine_threshold
                            and unrefined_matches[i] > batch_results["meets_precursor"][i]
                            and refine_prob > batch_results["prediction_log_probability"][i]
                        ):
                            batch_results["meets_precursor"][i] = unrefined_matches[i]
                            batch_results["predictions"][i] = unrefined_preds[i]
                            batch_results["prediction_log_probability"][i] = refine_prob
                    else:
                        # Ensemble based on ppm match
                        if unrefined_matches[i] > batch_results["meets_precursor"][i]:
                            batch_results["meets_precursor"][i] = unrefined_matches[i]
                            batch_results["predictions"][i] = unrefined_preds[i]
                            batch_results["prediction_log_probability"][i] = refine_prob

        batch_results.pop("meets_precursor", None)

        return batch_results


class DiffusionPredictor(DiffusionPredictionMixin[InstaNovoPlus]):
    """Predictor for the InstaNovo+ model."""

    def __init__(
        self,
        config: DictConfig,
    ):
        if config["refine"] is None:
            # Unset, InstaNovo+ refines the predictions in refinement_path, as `instanovo diffusion predict` does.
            config.refine = True
        self.refine = config["refine"]
        self.refine_all = config["refine_all"]
        self.refine_threshold = np.log(config["refine_threshold"])
        self.precursor_tolerance_ppm = config["filter_precursor_ppm"]
        super().__init__(config)

    @property
    def unrefined_prediction_column(self) -> str | None:
        """The predictions read from `refinement_path`, when refining."""
        return "unrefined_predictions_tokenised" if self.refine else None

    # Possibly merge with transformer load_model
    def results_metadata(self) -> dict[str, Any]:
        """The run name, the InstaNovo+ model and whether it refined."""
        return {**super().results_metadata(), **refinement_metadata(self.config)}

    def load_model(self) -> tuple[InstaNovoPlus, DictConfig]:
        """Setup the model."""
        return self.diffusion_load_model()

    def postprocess_dataset(self, dataset: Dataset) -> Dataset:
        """Load previous predictions for refinement."""
        if not self.refine:
            return dataset

        data_path = self.config["data_path"]
        prediction_paths = []
        if self.accelerator.is_main_process:
            if OmegaConf.is_list(data_path):
                # Grouped refinement
                for group in data_path:
                    path = group.get("refinement_path")
                    if path is None:
                        raise ValueError("refinement_path must be specified per group when `refine` is True in pipeline mode.")
                    path = self.s3.get_local_path(path)
                    prediction_paths.append(path)
            else:
                path = self.config["refinement_path"]
                if path is None:
                    raise ValueError("refinement_path must be specified when `refine` is True.")
                path = self.s3.get_local_path(path)
                prediction_paths.append(path)

            if self.accelerator.num_processes > 1:
                logger.info(f"Broadcasting {len(prediction_paths)} refinement paths")

        prediction_paths = broadcast_object_list([prediction_paths], from_process=0)[0]
        if self.accelerator.num_processes > 1:
            logger.info(f"Received {len(prediction_paths)} paths for refinement")

        predictions_id_col = self.config["refinement_id_col"]
        dataset_id_col = self.config["dataset_id_col"]
        predictions_refine_col = self.config["prediction_refine_col"]
        prediction_confidence_col = self.config["prediction_confidence_col"]

        for path in prediction_paths:
            columns = set(pl.scan_csv(path).collect_schema().keys())
            if predictions_id_col not in columns:
                raise ValueError(f"Column '{predictions_id_col}' does not exist in {path}.")
            if predictions_refine_col not in columns:
                raise ValueError(f"Column '{predictions_refine_col}' does not exist in {path}.")
            if prediction_confidence_col not in columns and prediction_confidence_col is not None:
                raise ValueError(f"Column '{prediction_confidence_col}' does not exist in {path}.")

        if dataset_id_col not in dataset.column_names:
            raise ValueError(f"Column '{dataset_id_col}' does not exist in dataset.")

        target_schema = {predictions_id_col: pl.String, predictions_refine_col: pl.String}

        if prediction_confidence_col is not None:
            target_schema.update({prediction_confidence_col: pl.Float64})

        logger.info(f"Reading {len(prediction_paths)} refinement file(s)")
        predictions_df = pl.concat(
            [pl.read_csv(path, columns=list(target_schema.keys()), schema_overrides=target_schema) for path in prediction_paths],
            how="vertical",
        )

        id_to_predictions = dict(
            zip(
                predictions_df[predictions_id_col],
                predictions_df[predictions_refine_col],
                strict=False,
            )
        )
        if prediction_confidence_col is not None:
            id_to_confidence = dict(
                zip(
                    predictions_df[predictions_id_col],
                    predictions_df[prediction_confidence_col],
                    strict=False,
                )
            )
        else:
            logger.warning("'prediction_confidence_col' not set. Setting all input confidence scores to 0.")

        def add_predictions_column(row: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
            prediction = id_to_predictions.get(row[dataset_id_col], None)
            row[REFINEMENT_COLUMN] = self._clean_predictions(prediction)
            if prediction_confidence_col is not None:
                row[REFINEMENT_PROBABILITY_COLUMN] = id_to_confidence.get(row[dataset_id_col], None)
            else:
                row[REFINEMENT_PROBABILITY_COLUMN] = 0
            return row

        logger.info("Adding refinement columns to dataset")
        dataset = dataset.map(add_predictions_column)

        num_none_refine = sum(1 for x in dataset[REFINEMENT_COLUMN] if x is None)
        if num_none_refine > 0:
            logger.info(f"Refinement is missing for {num_none_refine} / {len(dataset)} spectra ({((num_none_refine / len(dataset)) * 100):.2f}%)")

        return dataset

    def _clean_predictions(self, predictions: str | None) -> str:
        if predictions is None:
            return ""
        residue_set = self.residue_set
        # Replace invalid tokens with PAD token
        tokens = residue_set.tokenize(predictions)
        tokens = [token if token in residue_set.vocab else SpecialTokens.PAD_TOKEN.value for token in tokens]
        return ", ".join(tokens)

    def setup_data_processor(self) -> DataProcessor:
        """Setup the data processor."""
        processor = DiffusionDataProcessor(
            self.residue_set,
            n_peaks=self.model_config.get("n_peaks", 200),
            min_mz=self.model_config.get("min_mz", 50.0),
            max_mz=self.model_config.get("max_mz", 2500.0),
            min_intensity=self.model_config.get("min_intensity", 0.01),
            remove_precursor_tol_da=self.model_config.get("remove_precursor_tol_da", 2.0),
            reverse_peptide=False,
            add_eos=False,
            peptide_pad_length=self.model_config.get("max_length", 40),
            peptide_pad_value=self.residue_set.PAD_INDEX,
            use_spectrum_utils=False,
            annotated=not self.denovo,
            metadata_columns=["group"],
            centroid_profile_spectra=self.config["centroid_profile_spectra"],
        )

        if self.refine:
            processor.add_metadata_columns([REFINEMENT_COLUMN, REFINEMENT_PROBABILITY_COLUMN])

        return processor

    def setup_decoder(self) -> Decoder:
        """Setup the decoder."""
        model = self.unwrapped_model
        return DiffusionDecoder(
            model=model,
            suppressed_residues=self.suppressed_residues_for(model.residue_set),
        )

    def get_predictions(self, batch: Batch) -> dict[str, Any]:
        """Get the predictions for a batch."""
        return self.diffusion_get_predictions(batch)


class CombinedPredictor(TransformerPredictor, DiffusionPredictionMixin[InstaNovo]):
    """Predictor for the combined InstaNovo+ model."""

    def __init__(self, config: DictConfig):
        if config["refine"] is None:
            # Unset, the transformer's predictions aren't refined, as with `instanovo predict`.
            config.refine = False
        self.refine = config["refine"]
        self.refine_all = config["refine_all"]
        self.refine_threshold = np.log(config["refine_threshold"])
        self.precursor_tolerance_ppm = config["filter_precursor_ppm"]
        super().__init__(config)

        # Manually prepare the diffusion model since it is not prepared in the parent class
        if self.refine:
            logger.info("Running in refinement mode.")
            self.prepared_diffusion_model: nn.Module = self.accelerator.prepare(self.diffusion_model)

    @property
    def unrefined_prediction_column(self) -> str | None:
        """The transformer's predictions, when refining."""
        return "instanovo_predictions_tokenised" if self.refine else None

    def results_metadata(self) -> dict[str, Any]:
        """The transformer's columns, then the InstaNovo+ model and whether it refined."""
        return {**super().results_metadata(), **refinement_metadata(self.config)}

    def load_model(self) -> tuple[InstaNovo, DictConfig]:
        """Setup the model."""
        self.transformer_model, transformer_model_config = super().load_model()

        if not self.refine:
            return self.transformer_model, transformer_model_config

        self.diffusion_model, diffusion_model_config = self.diffusion_load_model()
        # Refinement is inference, so dropout is off.
        self.diffusion_model.eval()

        self.diffusion_residue_set = self.diffusion_model.residue_set

        # Compare residue sets
        transformer_residue_set = self.transformer_model.residue_set.index_to_residue
        diffusion_residue_set = self.diffusion_residue_set.index_to_residue
        if transformer_residue_set != diffusion_residue_set:
            raise ValueError("Transformer and diffusion residue sets do not match")

        # Compare max length
        self.transformer_max_length = transformer_model_config.get("max_length", 40)
        self.diffusion_max_length = diffusion_model_config.get("max_length", 40)
        if self.transformer_max_length != self.diffusion_max_length:
            logger.warning(
                f"Transformer and diffusion max length do not match. "
                f"Transformer: {self.transformer_max_length}, "
                f"Diffusion: {self.diffusion_max_length}"
            )

        return self.transformer_model, transformer_model_config

    def setup_decoder(self) -> Decoder:
        """Setup the decoder."""
        # Diffusion decoder. It must be given the same suppression config as the transformer decoder
        # below, otherwise refinement can reintroduce a residue the transformer stage was forbidden
        # from emitting. Names are resolved against the diffusion model's own residue set, which is
        # not necessarily the transformer's.
        self.diffusion_decoder: DiffusionDecoder | None = None
        if self.refine:
            diffusion_model = self.diffusion_model
            self.diffusion_decoder = DiffusionDecoder(
                model=diffusion_model,
                suppressed_residues=self.suppressed_residues_for(diffusion_model.residue_set),
            )

        # Transformer decoder
        transformer_decoder: Decoder = super().setup_decoder()
        self.transformer_decoder = transformer_decoder
        return transformer_decoder

    def _tokenize_and_pad(self, refinement: Sequence[str | list[Token]]) -> Integer[Peptide, " batch"]:
        """Tokenize and pad the transformer predictions."""
        encodings = []
        for refine in refinement:
            refine_tokenized = self.diffusion_residue_set.tokenize(refine)

            refine_encoding = self.diffusion_residue_set.encode(refine_tokenized, add_eos=False, return_tensor="pt")

            refine_encoding = refine_encoding[: self.diffusion_max_length]

            # Diffusion always padded to fixed length
            refine_padded = torch.full(
                (max(self.diffusion_max_length, refine_encoding.shape[0]),),
                fill_value=self.diffusion_residue_set.PAD_INDEX,
                dtype=refine_encoding.dtype,
                device=refine_encoding.device,
            )
            refine_padded[: refine_encoding.shape[0]] = refine_encoding

            encodings.append(refine_padded)

        encodings, _ = DiffusionDataProcessor._pad_and_mask(encodings)
        return encodings

    def transformer_log_probabilities(self, sequences: Sequence[str | list[Token] | None], batch: Batch) -> list[float]:
        """The transformer's log probability of each sequence on its own spectrum, ``-inf`` for no prediction.

        Teacher-forced, so one forward pass scores the whole batch, the same sum of token log probabilities beam
        search ranks by.

        Args:
            sequences: The predicted sequences, as strings or token lists, one per spectrum of the batch.
            batch: The batch, with ``spectra``, ``precursors`` and ``spectra_mask``.

        Returns:
            One log probability per sequence.
        """
        texts = ["".join(s) if isinstance(s, list) else (s or "") for s in sequences]
        scored = [i for i, text in enumerate(texts) if text]
        out = [float("-inf")] * len(texts)
        if scored:
            model = self.transformer_model
            index = torch.tensor(scored, device=batch["spectra"].device)
            scores = model.score_sequences(
                [texts[i] for i in scored],
                spectra=batch["spectra"].index_select(0, index),
                precursors=batch["precursors"].index_select(0, index),
                spectra_mask=batch["spectra_mask"].index_select(0, index),
            )
            for i, score in zip(scored, scores.tolist(), strict=True):
                out[i] = float(score)
        return out

    def get_predictions(self, batch: Batch) -> dict[str, Any]:
        """Get the predictions for a batch."""
        # set self.model to use the correct model
        self.decoder = self.transformer_decoder
        transformer_predictions = super().get_predictions(batch)

        if not self.refine:
            return transformer_predictions

        batch[REFINEMENT_COLUMN] = self._tokenize_and_pad(transformer_predictions["predictions"]).to(self.accelerator.device)
        batch[REFINEMENT_PROBABILITY_COLUMN] = torch.tensor(transformer_predictions["prediction_log_probability"]).to(self.accelerator.device)

        assert self.diffusion_decoder is not None
        self.decoder = self.diffusion_decoder
        diffusion_predictions = self.diffusion_get_predictions(batch)

        # InstaNovo+ gives a high probability to many wrong predictions too, so its probability ranks them poorly. The
        # transformer scores the sequence each row reports, refined or kept, so every row's confidence is on its scale.
        predictions = {
            "predictions": diffusion_predictions["predictions"],
            "prediction_log_probability": self.transformer_log_probabilities(diffusion_predictions["predictions"], batch),
            "prediction_token_log_probabilities": diffusion_predictions["prediction_token_log_probabilities"],
            "targets": transformer_predictions["targets"],
        }

        # Don't need to keep these
        transformer_predictions.pop("targets")
        diffusion_predictions.pop("targets")

        predictions.update({f"instanovo_{k}": v for k, v in transformer_predictions.items()})
        predictions.update({f"instanovoplus_{k}": v for k, v in diffusion_predictions.items()})

        return predictions

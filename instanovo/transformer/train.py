from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

from instanovo.__init__ import console
from instanovo.common import AccelerateDeNovoTrainer, DataProcessor, Predictions, TrainValid
from instanovo.inference import Decoder, GreedyDecoder
from instanovo.transformer.data import TransformerDataProcessor
from instanovo.transformer.model import InstaNovo
from instanovo.types.batch import Batch
from instanovo.types.sequences import Token
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.metrics import isotope_error_bounds
from instanovo.utils.s3 import S3FileHandler

logger = ColorLog(console, __name__).logger

CONFIG_PATH = Path(__file__).parent.parent / "configs"


class TransformerTrainer(AccelerateDeNovoTrainer[InstaNovo]):
    """Trainer for the InstaNovo model."""

    def __init__(self, config: DictConfig) -> None:
        super().__init__(config)

        self.loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    def setup_model(self) -> InstaNovo:
        """Setup the model."""
        config = self.config["model"]
        model = InstaNovo(
            residue_set=self.residue_set,
            dim_model=config["dim_model"],
            n_head=config["n_head"],
            dim_feedforward=config["dim_feedforward"],
            encoder_layers=config["encoder_layers"],
            decoder_layers=config["decoder_layers"],
            dropout=config["dropout"],
            max_charge=config["max_charge"],
            use_flash_attention=config["use_flash_attention"],
            peak_embedding_dtype="float32" if self.config["mps"] else "float64",
        )
        return model

    def update_vocab(self, model_state: dict[str, torch.Tensor], checkpoint_vocab: list[Token]) -> dict[str, torch.Tensor]:
        """Update the vocabulary of the model."""
        return self._update_vocab(
            model_state,
            target_layers=["head.weight", "head.bias", "aa_embed.weight"],
            checkpoint_vocab=checkpoint_vocab,
        )

    def setup_optimizer(self) -> torch.optim.Optimizer:
        """Setup the optimizer."""
        return torch.optim.Adam(
            self.model.parameters(),
            lr=float(self.config["learning_rate"]),
            weight_decay=float(self.config["weight_decay"]),
        )

    def setup_decoder(self) -> Decoder:
        """Setup the decoder."""
        return GreedyDecoder(model=self.unwrapped_model, float_dtype=torch.float32 if self.config["mps"] else torch.float64)

    def setup_data_processors(self) -> TrainValid[DataProcessor]:
        """Setup the datasets."""
        train_processor = TransformerDataProcessor(
            self.residue_set,
            n_peaks=self.config.model["n_peaks"],
            min_mz=self.config.model["min_mz"],
            max_mz=self.config.model["max_mz"],
            min_intensity=self.config.model["min_intensity"],
            remove_precursor_tol_da=self.config.model["remove_precursor_tol_da"],
            use_spectrum_utils=False,
        )

        valid_processor = TransformerDataProcessor(
            self.residue_set,
            n_peaks=self.config.model["n_peaks"],
            min_mz=self.config.model["min_mz"],
            max_mz=self.config.model["max_mz"],
            min_intensity=self.config.model["min_intensity"],
            remove_precursor_tol_da=self.config.model["remove_precursor_tol_da"],
            use_spectrum_utils=False,
        )

        return TrainValid(train=train_processor, valid=valid_processor)

    def add_checkpoint_state(self) -> dict[str, Any]:
        """Add checkpoint state."""
        return {}

    def save_model(self, is_best_checkpoint: bool = False) -> None:
        """Save the model."""
        if not self.accelerator.is_main_process:
            return

        checkpoint_dir = self.config["model_save_folder_path"]
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Save model
        if self.config["keep_model_every_interval"]:
            model_path = os.path.join(checkpoint_dir, f"model_epoch_{self.epoch:02d}_step_{self.global_step + 1}.ckpt")
        else:
            model_path = os.path.join(checkpoint_dir, "model_latest.ckpt")
            if Path(model_path).exists() and Path(model_path).is_file():
                Path(model_path).unlink()

        unwrapped_model = self.unwrapped_model

        checkpoint_state = {
            "state_dict": unwrapped_model.state_dict(),
            "config": OmegaConf.to_container(self.config.model),
            "residues": self.residue_set.residue_masses,
            "epoch": self.epoch,
            "global_step": self.global_step + 1,
        }
        checkpoint_state.update(self.add_checkpoint_state())
        checkpoint_state.update(self.residue_count_state())

        torch.save(checkpoint_state, model_path)
        logger.info(f"Saved model to {model_path}")
        self.save_ema_copy(model_path, checkpoint_state)

        if S3FileHandler._aichor_enabled():
            self.s3.upload(model_path, S3FileHandler.convert_to_s3_output(model_path))

        self._log_checkpoint_artifact(model_path, artifact_path="checkpoints")

        if is_best_checkpoint and self.accelerator.is_main_process:
            best_model_path = os.path.join(checkpoint_dir, "model_best.ckpt")
            if Path(best_model_path).exists() and Path(best_model_path).is_file():
                Path(best_model_path).unlink()

            shutil.copy(model_path, best_model_path)

            if S3FileHandler._aichor_enabled():
                self.s3.upload(best_model_path, S3FileHandler.convert_to_s3_output(best_model_path))

            self._log_checkpoint_artifact(best_model_path, artifact_path="checkpoints")

            # Register best model with MLFlow Model Registry if configured
            mlflow_register_model = self.config["mlflow_register_model"]
            if mlflow_register_model and self.tracker is not None:
                # Use config value as model name, or default to run_name
                model_name = mlflow_register_model if isinstance(mlflow_register_model, str) else self.config["run_name"]
                # Get input example for model signature inference
                input_example = self.get_model_input_example()
                self.tracker.log_model(
                    model=unwrapped_model,
                    artifact_path="model",
                    registered_model_name=model_name,
                    input_example=input_example,
                )

        logger.info(f"Saved checkpoint to {model_path}")
        if self.config["keep_model_every_interval"]:
            self.remove_uploaded_copy(model_path)
            self.remove_uploaded_copy(str(Path(model_path).with_name(f"{Path(model_path).stem}_ema.ckpt")))

    def forward(self, batch: Batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass for the model to calculate loss."""
        preds = self.model(
            x=batch["spectra"],
            p=batch["precursors"],
            y=batch["peptides"],
            x_mask=batch["spectra_mask"],
            y_mask=batch["peptides_mask"],
        )

        preds = preds[:, :-1].reshape(-1, preds.shape[-1])

        loss = self.loss_fn(preds, batch["peptides"].flatten())

        return loss, {"loss": loss}

    def get_predictions(self, batch: Batch) -> Predictions:
        """Decode a batch, and return the predictions with the batch's targets and the predictions' log probabilities."""
        # Greedy decoding
        batch_predictions = self.decoder.decode(
            spectra=batch["spectra"],
            precursors=batch["precursors"],
            beam_size=self.config["n_beams"],
            max_length=self.config.model["max_length"],
            precursor_tolerance_ppm=self.config["model"]["precursor_tolerance_ppm"],
            max_isotope=max(isotope_error_bounds(self.config["model"]["isotope_error_range"])),
        )

        targets = [self.residue_set.decode(i, reverse=True) for i in batch["peptides"]]

        return Predictions(
            predictions=batch_predictions["predictions"],
            targets=targets,
            log_probabilities=batch_predictions["prediction_log_probability"],
        )


@hydra.main(config_path=str(CONFIG_PATH), version_base=None, config_name="instanovo")
def main(config: DictConfig) -> None:
    """Train the model."""
    logger.info("Initializing training.")
    trainer = TransformerTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()

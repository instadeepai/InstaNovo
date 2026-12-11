from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig, open_dict

from instanovo.__init__ import console
from instanovo.common import AccelerateDeNovoTrainer, DataProcessor, Predictions, TrainValid
from instanovo.diffusion.data import DiffusionDataProcessor
from instanovo.diffusion.multinomial_diffusion import (
    DiffusionLoss,
    InstaNovoPlus,
    MassSpectrumTransFusion,
    cosine_beta_schedule,
)
from instanovo.inference import Decoder
from instanovo.inference.diffusion import DiffusionDecoder
from instanovo.types.batch import Batch
from instanovo.types.sequences import Token
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.metrics import isotope_error_bounds
from instanovo.utils.s3 import S3FileHandler

logger = ColorLog(console, __name__).logger

CONFIG_PATH = Path(__file__).parent.parent / "configs"


class DiffusionTrainer(AccelerateDeNovoTrainer[InstaNovoPlus]):
    """Trainer for the InstaNovo model."""

    # DiffusionLoss runs the transition model through the unwrapped model, and the wrapped forward computes only the
    # parameter-free posterior. A search for unused parameters would mark every parameter ready after that forward,
    # and again when backward reaches it. Every parameter gets a gradient each step, so no search is needed.
    ddp_find_unused_parameters = False

    def __init__(self, config: DictConfig) -> None:
        super().__init__(config)

        self.loss_fn = DiffusionLoss(model=self.model)

    @staticmethod
    def compiled(model: nn.Module, mode: str | None) -> nn.Module:
        """The model with its transition model compiled in place.

        The loss and the decoder call the transition model through `InstaNovoPlus` methods, not through its forward, so
        a compiled wrapper around `InstaNovoPlus` would leave the transition model uncompiled. Compiling the transition
        model in place reaches every call and keeps the parameter names, so checkpoints are unchanged.

        Args:
            model: The `InstaNovoPlus` model.
            mode: The ``torch.compile`` mode, None for torch's default.

        Returns:
            The same model, its transition model compiled.
        """
        cast(InstaNovoPlus, model).transition_model.compile(**({"mode": mode} if mode else {}))
        return model

    def setup_model(self) -> InstaNovoPlus:
        """Setup the model."""
        config = self.config.model
        # TransFusion sizes the residue embedding and the output head from model.vocab_size: every token of
        # the residue set, special tokens included. It is written into the config, so checkpoints record it.
        vocab_size = len(self.residue_set)
        if config.get("vocab_size", vocab_size) != vocab_size:
            raise ValueError(
                f"model.vocab_size is {config.vocab_size}, but the residue set has {vocab_size} tokens, special "
                "tokens included. Remove model.vocab_size: it is computed from the residue set."
            )
        with open_dict(config):
            config.vocab_size = vocab_size
        transition_model = MassSpectrumTransFusion(
            cfg=config,
            max_transcript_len=config["max_length"],
        )
        diffusion_schedule = cosine_beta_schedule(timesteps=config["time_steps"])
        model = InstaNovoPlus(
            config=config,
            transition_model=transition_model,
            diffusion_schedule=diffusion_schedule,
            residue_set=self.residue_set,
        )
        return model

    def setup_optimizer(self) -> torch.optim.Optimizer:
        """Setup the optimizer."""
        return torch.optim.Adam(
            self.model.parameters(),
            lr=float(self.config["learning_rate"]),
            weight_decay=float(self.config["weight_decay"]),
        )

    def setup_decoder(self) -> Decoder:
        """Setup the decoder."""
        return DiffusionDecoder(model=self.unwrapped_model)

    def setup_data_processors(self) -> TrainValid[DataProcessor]:
        """Setup the datasets."""
        train_processor = DiffusionDataProcessor(
            self.residue_set,
            n_peaks=self.config.model["n_peaks"],
            min_mz=self.config.model["min_mz"],
            max_mz=self.config.model["max_mz"],
            min_intensity=self.config.model["min_intensity"],
            remove_precursor_tol_da=self.config.model["remove_precursor_tol_da"],
            reverse_peptide=False,
            add_eos=False,
            use_spectrum_utils=False,
            peptide_pad_length=self.config.model["max_length"],
            peptide_pad_value=self.residue_set.PAD_INDEX,
        )

        valid_processor = DiffusionDataProcessor(
            self.residue_set,
            n_peaks=self.config.model["n_peaks"],
            min_mz=self.config.model["min_mz"],
            max_mz=self.config.model["max_mz"],
            min_intensity=self.config.model["min_intensity"],
            remove_precursor_tol_da=self.config.model["remove_precursor_tol_da"],
            reverse_peptide=False,
            add_eos=False,
            use_spectrum_utils=False,
            peptide_pad_length=self.config.model["max_length"],
            peptide_pad_value=self.residue_set.PAD_INDEX,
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
            **unwrapped_model.checkpoint_state(),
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

        if is_best_checkpoint and self.accelerator.is_main_process:
            best_model_path = os.path.join(checkpoint_dir, "model_best.ckpt")
            if Path(best_model_path).exists() and Path(best_model_path).is_file():
                Path(best_model_path).unlink()

            shutil.copy(model_path, best_model_path)

            if S3FileHandler._aichor_enabled():
                self.s3.upload(best_model_path, S3FileHandler.convert_to_s3_output(best_model_path))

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

    def update_vocab(self, model_state: dict[str, torch.Tensor], checkpoint_vocab: list[Token]) -> dict[str, torch.Tensor]:
        """Update the vocabulary of the model."""
        return self._update_vocab(
            model_state,
            target_layers=[
                "transition_model.head.1.weight",
                "transition_model.head.1.bias",
                "transition_model.char_embedding.weight",
            ],
            checkpoint_vocab=checkpoint_vocab,
        )

    def update_model_state(self, model_state: dict[str, torch.Tensor], model_config: DictConfig | Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Update the model state."""
        if model_config.get("time_steps", 200) != self.config.model["time_steps"]:
            logger.warning("Time steps do not match. Updating model state.")
            for param in [
                "diffusion_schedule",
                "diffusion_schedule_complement",
                "cumulative_schedule",
                "cumulative_schedule_complement",
            ]:
                if param in model_state:
                    del model_state[param]

        return model_state

    def forward(self, batch: Batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass for the model to calculate loss."""
        loss = self.loss_fn(
            batch["peptides"],
            spectra=batch["spectra"],
            spectra_padding_mask=batch["spectra_mask"],
            precursors=batch["precursors"],
            x_padding_mask=batch["peptides_mask"],
        )

        return loss, {"loss": loss}

    def get_predictions(self, batch: Batch) -> Predictions:
        """Decode a batch, and return the predictions with the batch's targets and the predictions' log probabilities."""
        # Greedy decoding
        batch_predictions = self.decoder.decode(
            spectra=batch["spectra"],
            spectra_padding_mask=batch["spectra_mask"],
            precursors=batch["precursors"],
            precursor_tolerance_ppm=self.config["model"]["precursor_tolerance_ppm"],
            max_isotope=max(isotope_error_bounds(self.config["model"]["isotope_error_range"])),
        )

        targets = [self.residue_set.decode(seq, reverse=False) for seq in batch["peptides"]]

        return Predictions(
            predictions=batch_predictions["predictions"],
            targets=targets,
            log_probabilities=batch_predictions["prediction_log_probability"],
        )


@hydra.main(config_path=str(CONFIG_PATH), version_base=None, config_name="instanovo")
def main(config: DictConfig) -> None:
    """Train the model."""
    logger.info("Initializing training.")
    trainer = DiffusionTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()

import os
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig

from instanovo.__init__ import console
from instanovo.common import AccelerateDeNovoPredictor, DataProcessor
from instanovo.constants import MASS_SCALE, MAX_MASS
from instanovo.inference import (
    BeamSearchDecoder,
    Decoder,
    GreedyDecoder,
    Knapsack,
    KnapsackBeamSearchDecoder,
)
from instanovo.inference.ensemble import choose_members, select_rows
from instanovo.transformer.data import TransformerDataProcessor
from instanovo.transformer.model import InstaNovo
from instanovo.types.batch import Batch
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.metrics import isotope_error_bounds

logger = ColorLog(console, __name__).logger

CONFIG_PATH = Path(__file__).parent.parent / "configs"

# Model settings that decide how a spectrum is processed, which every member of an ensemble must share with the
# first model, with the defaults setup_data_processor uses.
_PROCESSING_SETTINGS = {
    "n_peaks": 200,
    "min_mz": 50.0,
    "max_mz": 2500.0,
    "min_intensity": 0.01,
    "remove_precursor_tol_da": 2.0,
}


class TransformerPredictor(AccelerateDeNovoPredictor[InstaNovo]):
    """Predictor for the InstaNovo model."""

    def __init__(
        self,
        config: DictConfig,
    ) -> None:
        self.num_beams = config["num_beams"]
        # Further checkpoints that vote with instanovo_model, see instanovo.inference.ensemble
        self.ensemble_models: list[str] = list(config["ensemble_models"])
        self.member_decoders: list[Decoder] = []
        super().__init__(config)
        if self.ensemble_models:
            self.kept_prediction_columns |= {"ensemble_agreement", "instanovo_ensemble_agreement"}

    def results_metadata(self) -> dict[str, Any]:
        """The run name, the transformer model and how it decoded."""
        return {
            **super().results_metadata(),
            "instanovo_model": self.config["instanovo_model"],
            "num_beams": self.config["num_beams"],
            "use_knapsack": self.config["use_knapsack"],
        }

    def load_model(self) -> tuple[InstaNovo, DictConfig]:
        """Setup the model."""
        return self._load_instanovo(self.config["instanovo_model"])

    def _load_instanovo(self, model_path: str, role: str = "transformer") -> tuple[InstaNovo, DictConfig]:
        """Load a transformer checkpoint from a model id or a path.

        Args:
            model_path: A model id from `models.json` or a path to a checkpoint.
            role: What the checkpoint is for, it names the logged checkpoint parameters. The training residue counts
                are read only for `transformer`, the model the run reports on.

        Returns:
            The model and its config.
        """
        logger.info(f"Loading InstaNovo model {model_path}")
        model_id = None
        if model_path in InstaNovo.get_pretrained():
            # Using a pretrained model from models.json
            model_id = model_path
            model, model_config = InstaNovo.from_pretrained(
                model_path, override_config={"peak_embedding_dtype": "float32"} if self.config["mps"] else None
            )
        else:
            local_path = self.s3.get_local_path(model_path)
            assert local_path is not None
            model, model_config = InstaNovo.load(local_path, override_config={"peak_embedding_dtype": "float32"} if self.config["mps"] else None)
            if role == "transformer":
                self.train_residue_counts = self.load_train_residue_counts(local_path)

        self.log_checkpoint(role, model.loaded_from, model.residue_set, model_id)
        return model, model_config

    def setup_data_processor(self) -> DataProcessor:
        """Setup the data processor."""
        processor = TransformerDataProcessor(
            self.residue_set,
            n_peaks=self.model_config.get("n_peaks", 200),
            min_mz=self.model_config.get("min_mz", 50.0),
            max_mz=self.model_config.get("max_mz", 2500.0),
            min_intensity=self.model_config.get("min_intensity", 0.01),
            remove_precursor_tol_da=self.model_config.get("remove_precursor_tol_da", 2.0),
            use_spectrum_utils=False,
            annotated=not self.denovo,
            metadata_columns=["group"],
            centroid_profile_spectra=self.config["centroid_profile_spectra"],
        )

        return processor

    def setup_decoder(self) -> Decoder:
        """Setup the decoder, and one for every further member of an ensemble."""
        decoder = self._build_decoder(self.unwrapped_model)
        self.member_decoders = [decoder]
        for index, model_path in enumerate(self.ensemble_models, start=1):
            member, member_config = self._load_instanovo(model_path, role=f"ensemble_member_{index}")
            self._check_member(member, member_config, model_path)
            member.residue_set.update_remapping(self.config["residue_remapping"])
            member = member.to(self.accelerator.device).eval()
            self.member_decoders.append(self._build_decoder(member))
        if self.ensemble_models:
            logger.info(f"Ensemble of {len(self.member_decoders)} models, the answer most of them give wins.")
        return decoder

    def _check_member(self, member: InstaNovo, member_config: DictConfig, model_path: str) -> None:
        """Refuse an ensemble member that predicts other residues or processes spectra differently."""
        if member.residue_set.index_to_residue != self.unwrapped_model.residue_set.index_to_residue:
            raise ValueError(f"Ensemble member {model_path} has other residues than {self.config['instanovo_model']}.")
        for key, default in _PROCESSING_SETTINGS.items():
            ours, theirs = self.model_config.get(key, default), member_config.get(key, default)
            if ours != theirs:
                raise ValueError(f"Ensemble member {model_path} sets {key} to {theirs}, {self.config['instanovo_model']} to {ours}.")

    def _build_decoder(self, model: InstaNovo) -> Decoder:
        """The decoder the config asks for, for one model."""
        float_dtype = torch.float32 if self.config["force_fp32"] else torch.float64
        suppressed_residues = self.suppressed_residues_for(model.residue_set)
        use_kv_cache = self.config["use_kv_cache"]
        if self.config["use_knapsack"]:
            logger.info(f"Using Knapsack Beam Search with {self.num_beams} beam(s)")
            knapsack_path = self.config["knapsack_path"]
            if knapsack_path is None or not os.path.exists(knapsack_path):
                logger.info("Knapsack path missing or not specified, generating...")
                knapsack = _setup_knapsack(model, max(isotope_error_bounds(self.config["isotope_error_range"])))
                decoder: Decoder = KnapsackBeamSearchDecoder(
                    model,
                    knapsack,
                    suppressed_residues=suppressed_residues,
                    float_dtype=float_dtype,
                    use_kv_cache=use_kv_cache,
                )
                if knapsack_path is not None:
                    logger.info(f"Saving knapsack to {knapsack_path}")
                    knapsack.save(knapsack_path)
            else:
                logger.info("Knapsack path found. Loading...")
                decoder = KnapsackBeamSearchDecoder.from_file(
                    model,
                    knapsack_path,
                    suppressed_residues=suppressed_residues,
                    float_dtype=float_dtype,
                    use_kv_cache=use_kv_cache,
                )
        elif self.num_beams > 1:
            logger.info(f"Using Beam Search with {self.num_beams} beam(s)")
            decoder = BeamSearchDecoder(
                model,
                suppressed_residues=suppressed_residues,
                float_dtype=float_dtype,
                use_kv_cache=use_kv_cache,
            )
        else:
            logger.info(f"Using Greedy Search with {self.num_beams} beam(s)")
            decoder = GreedyDecoder(
                model=model,
                suppressed_residues=suppressed_residues,
                float_dtype=float_dtype,
                use_kv_cache=use_kv_cache,
            )
        return decoder

    def get_predictions(self, batch: Batch) -> dict[str, Any]:
        """Get the predictions for a batch."""
        batch_size = batch["spectra"].size(0)

        if len(self.member_decoders) > 1:
            batch_predictions = self._ensemble_predictions(batch)
        else:
            batch_predictions = self._decode(self.decoder, batch)

        if "peptides" in batch:
            targets = [self.residue_set.decode(seq, reverse=True) for seq in batch["peptides"]]
        else:
            targets = [None] * batch_size

        batch_predictions["targets"] = targets

        return batch_predictions

    def _ensemble_predictions(self, batch: Batch) -> dict[str, Any]:
        """Decode the batch with every member and keep, per spectrum, the answer most of them give."""
        outputs = [self._decode(decoder, batch) for decoder in self.member_decoders]
        charges = [int(charge) for charge in batch["precursors"][:, 1].tolist()]
        mzs = batch["precursors"][:, 2].tolist()
        tolerance_ppm = self.config["precursor_tolerance_ppm"]
        fits = [
            [
                bool(tokens) and self.metrics.matches_precursor(tokens, mz, charge, tolerance_ppm)[0]
                for tokens, mz, charge in zip(output["predictions"], mzs, charges, strict=True)
            ]
            for output in outputs
        ]
        chosen, agreement = choose_members(
            [output["predictions"] for output in outputs],
            [[float(log_probability) for log_probability in output["prediction_log_probability"]] for output in outputs],
            fits,
        )
        combined = select_rows(outputs, chosen)
        combined["ensemble_agreement"] = agreement
        return combined

    def _decode(self, decoder: Decoder, batch: Batch) -> dict[str, Any]:
        """One model's predictions for a batch."""
        return decoder.decode(
            spectra=batch["spectra"],
            precursors=batch["precursors"],
            beam_size=self.num_beams,
            max_length=self.config["max_length"],
            precursor_tolerance_ppm=self.config["precursor_tolerance_ppm"],
            max_isotope=max(isotope_error_bounds(self.config["isotope_error_range"])),
            return_beam=self.num_beams > 1,
            return_encoder_output=self.save_encoder_outputs,
            encoder_output_reduction=self.encoder_output_reduction,
        )


def _setup_knapsack(model: InstaNovo, max_isotope: int = 2) -> Knapsack:
    residue_masses = dict(model.residue_set.residue_masses)
    for special_residue in list(model.residue_set.residue_to_index.keys())[:3]:
        residue_masses[special_residue] = 0
    residue_indices = model.residue_set.residue_to_index
    return Knapsack.construct_knapsack(
        residue_masses=residue_masses,
        residue_indices=residue_indices,
        max_mass=MAX_MASS,
        mass_scale=MASS_SCALE,
        max_isotope=max_isotope,
    )

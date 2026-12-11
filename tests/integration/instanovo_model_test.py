from __future__ import annotations

import copy
import logging
import math

import polars as pl
import pytest
import torch
from omegaconf import DictConfig

from instanovo.transformer.data import TransformerDataProcessor
from instanovo.transformer.model import InstaNovo
from instanovo.transformer.predict import TransformerPredictor
from instanovo.utils.device_handler import check_device
from tests.integration.helpers import assert_config_matches_checkpoint, assert_first_item, first_batch, load_test_dataset

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def test_transformer_model(
    instanovo_model: tuple[InstaNovo, DictConfig],
    instanovo_config: DictConfig,
    dir_paths: tuple[str, str],
) -> None:
    """Test loading an InstaNovo model and doing inference end-to-end."""
    temp_config = copy.deepcopy(instanovo_config)
    device = check_device(temp_config)
    model, config = instanovo_model

    assert_config_matches_checkpoint(model.residue_set, temp_config, config, ["n_peaks", "min_mz", "max_mz", "max_length"])
    assert model.vocab_size == 8

    _, data_dir = dir_paths
    processor = TransformerDataProcessor(
        model.residue_set,
        n_peaks=config.get("n_peaks", 200),
        min_mz=config.get("min_mz", 50.0),
        max_mz=config.get("max_mz", 2500.0),
        min_intensity=config.get("min_intensity", 0.01),
        remove_precursor_tol_da=config.get("remove_precursor_tol_da", 2.0),
        use_spectrum_utils=True,
    )
    ds = load_test_dataset(data_dir, processor)
    assert_first_item(ds, peptide=[6, 7, 5, 5, 3, 4, 2])
    batch = first_batch(ds, processor, peptides=[[6, 7, 5, 5, 3, 4, 2], [4, 3, 7, 4, 5, 7, 2]])

    with torch.no_grad():
        output = model(
            x=batch["spectra"].to(device),
            p=batch["precursors"].to(device),
            y=batch["peptides"].to(device),
            x_mask=batch["spectra_mask"].to(device),
            y_mask=batch["peptides_mask"].to(device),
        )

    predictions = output.argmax(dim=-1).cpu()
    log_probs = torch.log_softmax(output, dim=-1).cpu()
    gathered_log_probs = log_probs.gather(-1, predictions.unsqueeze(-1)).squeeze(-1)
    sequence_log_probs = gathered_log_probs.sum(dim=-1)

    if device == "mps":
        # The MPS backend can select a different token when logits are nearly
        # equal. Check the inference contract without enforcing CPU logits.
        assert predictions.shape == (2, 8)
        assert torch.all((predictions >= 0) & (predictions < model.vocab_size))
        assert torch.isfinite(sequence_log_probs).all()
        return

    assert torch.allclose(predictions, torch.tensor([[3, 5, 5, 4, 4, 4, 2, 2], [7, 7, 7, 7, 5, 7, 2, 2]]))

    pred_str = "".join(model.residue_set.decode(predictions[0], reverse=True))
    target_str = "".join(model.residue_set.decode(batch["peptides"][0], reverse=True))

    assert pred_str == "BBBCCA"
    assert target_str == "BACCED"
    assert sequence_log_probs[0] == pytest.approx(-3.94, rel=1e-1)


def test_transformer_model_inference(
    instanovo_inference_config: DictConfig,
) -> None:
    """Test transformer model inference."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    device = check_device(temp_config)

    predictor = TransformerPredictor(temp_config)
    predictor.predict()

    pred_df = pl.read_csv(temp_config["output_path"])

    assert temp_config["subset"] == 1
    assert pred_df["targets"][0] == "DDCA"
    assert pred_df[temp_config["prediction_col"]][0] == "CADD"
    if device == "mps":
        # MPS computes in float32 and gets another score, as in test_transformer_model.
        assert math.isfinite(pred_df[temp_config["log_probs_col"]][0])
    else:
        assert pred_df[temp_config["log_probs_col"]][0] == pytest.approx(-2.01, rel=1e-1)

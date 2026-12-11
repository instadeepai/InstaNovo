from __future__ import annotations

import copy
import logging
from pathlib import Path

import polars as pl
import pytest
import torch
from omegaconf import DictConfig

from instanovo.diffusion.data import DiffusionDataProcessor
from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus
from instanovo.diffusion.predict import DiffusionPredictor
from instanovo.inference.diffusion import DiffusionDecoder
from instanovo.utils.device_handler import check_device
from tests.conftest import reset_seed
from tests.integration.helpers import assert_config_matches_checkpoint, assert_first_item, first_batch, load_test_dataset

logger = logging.getLogger()
logger.setLevel(logging.INFO)


@pytest.mark.usefixtures("_reset_seed")
def test_model(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
    instanovoplus_config: DictConfig,
    dir_paths: tuple[str, str],
) -> None:
    """Test loading an InstaNovo+ model and doing inference end-to-end."""
    temp_config = copy.deepcopy(instanovoplus_config)
    device = check_device(config=temp_config)

    diffusion_model, config, diffusion_decoder = instanovoplus_model

    assert_config_matches_checkpoint(
        diffusion_model.residue_set,
        temp_config,
        config,
        ["n_peaks", "min_mz", "max_mz", "min_intensity", "remove_precursor_tol_da", "max_length"],
    )
    assert diffusion_model.config["vocab_size"] == 8

    _, data_dir = dir_paths
    processor = DiffusionDataProcessor(
        diffusion_model.residue_set,
        n_peaks=config.get("n_peaks", 200),
        min_mz=config.get("min_mz", 50.0),
        max_mz=config.get("max_mz", 2500.0),
        min_intensity=config.get("min_intensity", 0.01),
        remove_precursor_tol_da=config.get("remove_precursor_tol_da", 2.0),
        reverse_peptide=False,
        peptide_pad_length=config.get("max_length", 40),
        peptide_pad_value=diffusion_model.residue_set.PAD_INDEX,
        add_eos=False,
        use_spectrum_utils=True,
    )
    ds = load_test_dataset(data_dir, processor)
    assert_first_item(ds, peptide=[4, 3, 5, 5, 7, 6])
    batch = first_batch(ds, processor, peptides=[[4, 3, 5, 5, 7, 6], [7, 5, 4, 7, 3, 4]], num_workers=0)

    reset_seed()
    with torch.no_grad():
        output = diffusion_decoder.decode(
            spectra=batch["spectra"].to(device),
            spectra_padding_mask=batch["spectra_mask"].to(device),
            precursors=batch["precursors"].to(device),
        )

    target_str = "".join(diffusion_model.residue_set.decode(batch["peptides"][0], reverse=False))
    assert target_str == "BACCED"

    if device != "cpu":
        # Only the CPU samples the same tokens on every machine, a GPU or MPS can pick another of near-equal
        # probability, so check only the output's shape there.
        assert len(output["predictions"]) == 2
        return

    assert "".join(output["predictions"][0]) == "EBDEAC"
    assert output["prediction_log_probability"][0] == pytest.approx(-0.0674, rel=1e-1)


def test_diffusion_model_inference(
    instanovoplus_inference_config: DictConfig,
) -> None:
    """Test diffusion model inference."""
    temp_config = copy.deepcopy(instanovoplus_inference_config)
    device = check_device(config=temp_config)

    reset_seed()
    predictor = DiffusionPredictor(temp_config)
    predictor.predict()

    pred_df = pl.read_csv(temp_config["output_path"])

    assert temp_config["subset"] == 1
    assert pred_df["targets"][0] == "DDCA"
    if device != "cpu":
        # As in test_model: only the CPU's samples are the same on every machine.
        return
    assert pred_df[temp_config["prediction_col"]][0] == "ADBB"
    assert pred_df[temp_config["log_probs_col"]][0] == pytest.approx(-0.0443, rel=1e-1)


def test_diffusion_predictions_repeat_with_the_default_config(instanovoplus_inference_config: DictConfig, tmp_path: Path) -> None:
    """InstaNovo+ samples at every step, so prediction is seeded by default and a second run repeats the first."""
    assert instanovoplus_inference_config["seed"] is not None
    outputs = []
    for run in range(2):
        temp_config = copy.deepcopy(instanovoplus_inference_config)
        temp_config["output_path"] = str(tmp_path / f"run_{run}.csv")
        check_device(config=temp_config)
        # A different global random state for each run: the predictor must seed itself.
        torch.manual_seed(run)
        DiffusionPredictor(temp_config).predict()
        outputs.append(pl.read_csv(temp_config["output_path"]))

    columns = [instanovoplus_inference_config["prediction_col"], instanovoplus_inference_config["log_probs_col"]]
    assert outputs[0].select(columns).equals(outputs[1].select(columns))


def test_diffusion_model_inference_refinement(dir_paths: tuple[str, str], instanovoplus_inference_config: DictConfig) -> None:
    """Test diffusion model inference."""
    root_dir, _ = dir_paths
    temp_config = copy.deepcopy(instanovoplus_inference_config)
    device = check_device(config=temp_config)

    # Test refinement mode
    temp_config["refine"] = True
    temp_config["refinement_path"] = root_dir + "/instanovoplus/sample_predictions.csv"

    reset_seed()
    predictor = DiffusionPredictor(temp_config)
    predictor.predict()

    pred_df = pl.read_csv(temp_config["output_path"])

    assert pred_df["targets"][0] == "DDCA"
    if device != "cpu":
        # As in test_model: only the CPU's samples are the same on every machine.
        return
    assert pred_df[temp_config["prediction_col"]][0] == "BBEBE"
    assert pred_df[temp_config["log_probs_col"]][0] == pytest.approx(-0.0779, rel=1e-1)

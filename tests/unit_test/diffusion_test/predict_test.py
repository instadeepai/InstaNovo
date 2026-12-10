from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
import torch
from accelerate import Accelerator
from omegaconf import DictConfig

from instanovo.constants import REFINEMENT_COLUMN
from instanovo.diffusion.predict import CombinedPredictor, DiffusionPredictor
from instanovo.types.batch import Batch
from instanovo.utils.residues import ResidueSet


def _diffusion_predictor(residue_set: ResidueSet) -> DiffusionPredictor:
    predictor = object.__new__(DiffusionPredictor)
    predictor.residue_set = residue_set
    return predictor


@pytest.mark.parametrize(
    "predictions",
    [
        "[UNIMOD:5][UNIMOD:385], P, E, P, K",
        "[UNIMOD:5], [UNIMOD:385], P, E, P, K",
        "[UNIMOD:5][UNIMOD:385]-PEPK",
    ],
)
def test_clean_predictions_n_terminal(extended_residue_set: ResidueSet, default_residue_set: ResidueSet, predictions: str) -> None:
    """Refinement inputs use the diffusion vocabulary's spelling of an N-terminal modification."""
    assert _diffusion_predictor(extended_residue_set)._clean_predictions(predictions) == "[UNIMOD:5][UNIMOD:385], P, E, P, K"
    # A diffusion model without the composite token gets its components, not a padding token.
    assert _diffusion_predictor(default_residue_set)._clean_predictions(predictions) == "[UNIMOD:5], [UNIMOD:385], P, E, P, K"


def test_clean_predictions_unknown_n_terminal_token_is_padded(default_residue_set: ResidueSet) -> None:
    """An N-terminal token the diffusion vocabulary lacks becomes padding."""
    assert _diffusion_predictor(default_residue_set)._clean_predictions("[UNIMOD:1372], P, K") == "[PAD], P, K"
    assert _diffusion_predictor(default_residue_set)._clean_predictions(None) == ""


def test_tokenize_and_pad_n_terminal(extended_residue_set: ResidueSet, default_residue_set: ResidueSet) -> None:
    """Transformer predictions are re-spelled for the diffusion vocabulary before refinement."""
    predictor = object.__new__(CombinedPredictor)
    predictor.diffusion_max_length = 8

    predictor.diffusion_residue_set = default_residue_set
    padded = predictor._tokenize_and_pad([["[UNIMOD:5][UNIMOD:385]", "P", "K"]])
    assert default_residue_set.decode(padded[0]) == ["[UNIMOD:5]", "[UNIMOD:385]", "P", "K"]

    predictor.diffusion_residue_set = extended_residue_set
    padded = predictor._tokenize_and_pad([["[UNIMOD:5]", "[UNIMOD:385]", "P", "K"]])
    assert extended_residue_set.decode(padded[0]) == ["[UNIMOD:5][UNIMOD:385]", "P", "K"]


def test_refinement_keeps_the_predictions_it_refined(default_residue_set: ResidueSet) -> None:
    """With `refine_all`, the refined predictions are still output, for the refinement flips."""
    predictor = _diffusion_predictor(default_residue_set)
    predictor.config = DictConfig({"num_beams": 1, "precursor_tolerance_ppm": 50, "isotope_error_range": [0, 1]})
    predictor.refine, predictor.refine_all = True, True
    predictor.residue_set = default_residue_set
    predictor.save_encoder_outputs, predictor.encoder_output_reduction = False, "mean"
    predictor.decoder = MagicMock()
    predictor.decoder.decode.return_value = {"predictions": [["P", "K"]], "prediction_log_probability": [-0.1], "meets_precursor": [True]}
    batch: Batch = {
        "spectra": torch.zeros(1, 2, 2),
        "precursors": torch.zeros(1, 3),
        "spectra_mask": torch.zeros(1, 2, dtype=torch.bool),
        REFINEMENT_COLUMN: default_residue_set.encode(["P", "E", "K"], return_tensor="pt").unsqueeze(0),
    }

    results = predictor.get_predictions(batch)

    assert results["unrefined_predictions"] == [["P", "E", "K"]]
    assert predictor.unrefined_prediction_column == "unrefined_predictions_tokenised"


def test_the_combined_refinement_flips_compare_with_the_transformer() -> None:
    """A combined run compares the refined predictions with the transformer's, without refinement there are none."""
    predictor = object.__new__(CombinedPredictor)
    predictor.refine = True
    assert predictor.unrefined_prediction_column == "instanovo_predictions_tokenised"
    predictor.refine = False
    assert predictor.unrefined_prediction_column is None


def test_results_rows_name_the_models_that_ran() -> None:
    """A grouped results row names the run's models: InstaNovo+ for refinement, both in a combined run."""
    from instanovo.transformer.predict import TransformerPredictor

    config = DictConfig(
        {
            "run_name": "run",
            "instanovo_model": "instanovo-v1.3.0",
            "instanovo_plus_model": "instanovoplus-v1.3.0-alpha",
            "num_beams": 5,
            "use_knapsack": False,
            "refine": True,
            "refine_all": False,
        }
    )
    transformer, diffusion, combined = (object.__new__(cls) for cls in (TransformerPredictor, DiffusionPredictor, CombinedPredictor))
    for predictor in (transformer, diffusion, combined):
        predictor.config = config

    assert transformer.results_metadata() == {"run_name": "run", "instanovo_model": "instanovo-v1.3.0", "num_beams": 5, "use_knapsack": False}
    assert diffusion.results_metadata() == {
        "run_name": "run",
        "instanovo_plus_model": "instanovoplus-v1.3.0-alpha",
        "refine": True,
        "refine_all": False,
    }
    assert list(combined.results_metadata()) == [
        "run_name",
        "instanovo_model",
        "num_beams",
        "use_knapsack",
        "instanovo_plus_model",
        "refine",
        "refine_all",
    ]


def test_refined_confidence_is_the_transformers_score_of_the_reported_sequence() -> None:
    """Refined rows are ranked by the transformer's score of the sequence they report, not by InstaNovo+'s ~1."""
    predictor = object.__new__(CombinedPredictor)
    predictor.refine = True
    predictor.transformer_decoder, predictor.diffusion_decoder = MagicMock(), MagicMock()
    predictor.accelerator = cast(Accelerator, SimpleNamespace(device=torch.device("cpu")))
    predictor.transformer_model = MagicMock(spec=["score_sequences"])
    predictor.transformer_model.score_sequences.return_value = torch.tensor([-2.5, -0.3])
    transformer = {"predictions": [["P", "E", "K"], ["G", "K"], []], "prediction_log_probability": [-0.4, -0.2, float("-inf")], "targets": [None] * 3}
    refined = {
        "predictions": [["P", "E", "P", "K"], ["G", "K"], []],
        "prediction_log_probability": [-0.0001, -0.0002, float("-inf")],
        "prediction_token_log_probabilities": [None] * 3,
        "targets": [None] * 3,
    }
    batch: Batch = {"spectra": torch.zeros(3, 2, 2), "precursors": torch.zeros(3, 3), "spectra_mask": torch.zeros(3, 2, dtype=torch.bool)}

    with (
        patch("instanovo.transformer.predict.TransformerPredictor.get_predictions", return_value=transformer),
        patch.object(CombinedPredictor, "_tokenize_and_pad", return_value=torch.zeros(3, 2, dtype=torch.long)),
        patch.object(CombinedPredictor, "diffusion_get_predictions", return_value=refined),
    ):
        results = predictor.get_predictions(batch)

    assert results["prediction_log_probability"] == pytest.approx([-2.5, -0.3, float("-inf")])
    assert results["instanovoplus_prediction_log_probability"] == [-0.0001, -0.0002, float("-inf")]
    scored = predictor.transformer_model.score_sequences.call_args
    assert scored.args[0] == ["PEPK", "GK"]
    assert scored.kwargs["spectra"].shape[0] == 2


def test_refinement_runs_instanovoplus_in_eval_mode(instanovo_inference_config: DictConfig, instanovoplus_checkpoint: str) -> None:
    """Refinement runs InstaNovo+ in eval mode, with dropout off."""
    config = copy.deepcopy(instanovo_inference_config)
    config.refine = True
    config.instanovo_plus_model = instanovoplus_checkpoint
    # Nothing here calls predict(), which is what closes the MLflow run, so do not start one.
    config.mlflow_enabled = False

    predictor = CombinedPredictor(config)

    assert [name for name, module in predictor.diffusion_model.named_modules() if module.training] == []

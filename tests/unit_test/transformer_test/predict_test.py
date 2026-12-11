import copy
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest
import torch
from omegaconf import DictConfig

import instanovo.common.predictor as predictor_module
from instanovo.inference.beam_search import BeamSearchDecoder
from instanovo.inference.greedy_search import GreedyDecoder
from instanovo.inference.knapsack_beam_search import KnapsackBeamSearchDecoder
from instanovo.transformer.model import IncompleteCheckpointError
from instanovo.transformer.predict import TransformerPredictor
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.device_handler import check_device
from instanovo.utils.residues import ResidueSet


def _assert_log_probability(log_probability: float) -> None:
    """The test model's score of its prediction. MPS computes it in float32 and gets another value, so there it need only be finite."""
    if check_device() == "mps":
        assert torch.isfinite(torch.tensor(log_probability))
    else:
        assert log_probability == pytest.approx(-2.01, rel=1e-1)


def test_preds_with_beam(
    instanovo_inference_config: DictConfig,
) -> None:
    """Test transformer inference with beam search."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)

    # Test beam search
    temp_config["save_all_predictions"] = True

    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])

    assert temp_config["subset"] == 1
    assert pred_df["targets"][0] == "DDCA"
    assert pred_df["predictions"][0] == "CADD"
    assert pred_df[f"predictions_beam_{0}"][0] == "CADD"
    _assert_log_probability(pred_df["log_probs"][0])
    _assert_log_probability(pred_df[f"predictions_log_probability_beam_{0}"][0])


def test_preds_with_knapsack(
    instanovo_inference_config: DictConfig,
) -> None:
    """Test transformer inference with knapsack beam search."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)

    # Test knapsack beam search
    temp_config["save_all_predictions"] = False
    temp_config["use_knapsack"] = True

    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])

    assert temp_config["subset"] == 1
    assert pred_df["targets"][0] == "DDCA"
    assert pred_df["predictions"][0] == "CADD"
    _assert_log_probability(pred_df["log_probs"][0])


def test_preds_with_greedy(
    instanovo_inference_config: DictConfig,
) -> None:
    """Test transformer inference with greedy search."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)

    # Test greedy search
    temp_config["use_knapsack"] = False
    temp_config["num_beams"] = 1

    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])

    assert temp_config["subset"] == 1
    assert pred_df["targets"][0] == "DDCA"
    assert pred_df["predictions"][0] == "CADD"
    _assert_log_probability(pred_df["log_probs"][0])


def test_row_drop(
    instanovo_inference_config: DictConfig,
    dir_paths: tuple[str, str],
) -> None:
    """Test transformer inference when dropping a row."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)

    _, data_dir = dir_paths

    # Test dropping rows
    temp_config["data_path"] = (
        data_dir + "/dataset-ms-test_sample_2-0000-0001.parquet"  # contains an invalid sequence
    )
    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])
    assert len(pred_df) == 1


def test_parquet_preds(
    instanovo_inference_config: DictConfig,
    dir_paths: tuple[str, str],
    tmp_path: Path,
) -> None:
    """Test transformer inference for parquet input."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)

    _, data_dir = dir_paths

    sdf = SpectrumDataFrame(file_paths=data_dir + "/test_sample.mgf")
    sdf.save(tmp_path, partition="example_parquet")

    # Test prediction on parquet file
    temp_config["data_path"] = str(tmp_path / "dataset-ms-example_parquet-0000-0001.parquet")
    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])
    assert pred_df["targets"][0] == "DDCA"


def test_mzml_preds(
    instanovo_inference_config: DictConfig,
    dir_paths: tuple[str, str],
) -> None:
    """Test transformer inference for mzML input."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)

    _, data_dir = dir_paths

    # Test prediction on mzml file
    temp_config["data_path"] = data_dir + "/example.mzML"
    temp_config["denovo"] = True

    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])
    assert len(pred_df) == 1


def test_mzxml_preds(
    instanovo_inference_config: DictConfig,
    dir_paths: tuple[str, str],
) -> None:
    """Test transformer inference for mzxml input."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)

    _, data_dir = dir_paths

    # Test prediction on mzxml file
    temp_config["data_path"] = data_dir + "/example.mzxml"
    temp_config["denovo"] = True

    TransformerPredictor(temp_config).predict()
    pred_df = pl.read_csv(temp_config["output_path"])
    assert len(pred_df) == 1


@pytest.mark.parametrize(
    ("use_knapsack", "num_beams", "expected_decoder"),
    [
        (False, 1, "GreedyDecoder"),
        (False, 5, "BeamSearchDecoder"),
        (True, 5, "KnapsackBeamSearchDecoder"),
    ],
)
def test_setup_decoder_passes_suppressed_residues(
    instanovo_inference_config: DictConfig,
    use_knapsack: bool,
    num_beams: int,
    expected_decoder: str,
) -> None:
    """Every decoder must receive `suppressed_residues`, not just the greedy one.

    `setup_decoder` used to pass this only in the greedy branch, so a populated suppression list was
    silently ignored under beam and knapsack-beam search -- which is almost every real run, since
    num_beams > 1 is the norm. The failure was invisible: the decoders all implement suppression
    correctly, they simply never received the list. This asserts the wiring rather than the masking.
    """
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)
    temp_config["use_knapsack"] = use_knapsack
    temp_config["num_beams"] = num_beams
    # Nothing here calls predict(), which is what closes the MLflow run, so do not start one.
    temp_config["mlflow_enabled"] = False

    predictor = TransformerPredictor(temp_config)
    # Pick a residue that is genuinely in this model's vocabulary, so a non-empty index tensor is
    # the only correct outcome and the test cannot pass by resolving nothing.
    residue_set = predictor.unwrapped_model.residue_set
    residue = next(r for r in residue_set.vocab if r not in residue_set.special_tokens)
    temp_config["suppressed_residues"] = [residue]
    predictor = TransformerPredictor(temp_config)
    decoder = predictor.setup_decoder()

    assert type(decoder).__name__ == expected_decoder
    # Narrow for the type checker: `setup_decoder` is annotated as returning the `Decoder` base,
    # which does not declare the suppression indices.
    assert isinstance(decoder, (GreedyDecoder, BeamSearchDecoder, KnapsackBeamSearchDecoder))
    assert decoder.suppressed_residue_indices.numel() == 1, f"{expected_decoder} did not receive suppressed_residues"
    assert decoder.suppressed_residue_indices.tolist() == [predictor.unwrapped_model.residue_set.vocab.index(residue)]


def test_suppressed_residues_list_is_not_consumed(
    instanovo_inference_config: DictConfig,
) -> None:
    """Building a decoder must not empty the caller's `suppressed_residues` list.

    The constructors `.remove()` matched names while reporting the unmatched ones. Passing a list
    read straight from config meant the config's own object was left holding only the unmatched
    entries, so a second decoder built from it in the same process would suppress nothing.
    """
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)
    temp_config["use_knapsack"] = False
    temp_config["num_beams"] = 5
    # Nothing here calls predict(), which is what closes the MLflow run, so do not start one.
    temp_config["mlflow_enabled"] = False

    predictor = TransformerPredictor(temp_config)
    residue_set = predictor.unwrapped_model.residue_set
    residue = next(r for r in residue_set.vocab if r not in residue_set.special_tokens)
    suppressed = [residue, "not-a-real-residue"]
    temp_config["suppressed_residues"] = suppressed

    predictor = TransformerPredictor(temp_config)
    first = predictor.setup_decoder()
    second = predictor.setup_decoder()

    assert list(suppressed) == [residue, "not-a-real-residue"], "the caller's list was mutated"
    assert isinstance(first, BeamSearchDecoder) and isinstance(second, BeamSearchDecoder)
    assert first.suppressed_residue_indices.numel() == 1
    assert second.suppressed_residue_indices.numel() == 1, "the second decoder suppressed nothing"


def test_targets_with_a_misplaced_n_terminal_modification_stop_evaluation(instanovo_inference_config: DictConfig) -> None:
    """Evaluation refuses a label ProForma can't express, naming it, before predicting anything."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)
    mark_misplaced = patch.object(ResidueSet, "has_misplaced_n_terminal_modification", staticmethod(lambda tokens: "".join(tokens) == "DDCA"))

    with (
        mark_misplaced,
        patch.object(TransformerPredictor, "setup_decoder") as setup_decoder,
        pytest.raises(ValueError, match="can't be written as ProForma: DDCA"),
    ):
        TransformerPredictor(temp_config).predict()
    setup_decoder.assert_not_called()


def test_targets_with_a_c_terminal_modification_are_named_and_dropped(instanovo_inference_config: DictConfig) -> None:
    """A target with a C-terminal modification is dropped with a warning naming it, the rest is predicted."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)
    real = SpectrumDataFrame.get_unique_sequences

    def with_c_terminal(self: SpectrumDataFrame) -> set[str]:
        return set(real(self)) | {"PEPTIDEK-(+21.981943)"}

    with patch.object(SpectrumDataFrame, "get_unique_sequences", with_c_terminal), patch.object(predictor_module.logger, "warning") as warning:
        TransformerPredictor(temp_config).predict()
    messages = [str(c.args[0]) for c in warning.call_args_list]
    assert any("C-terminal modification" in m and "PEPTIDEK-(+21.981943)" in m for m in messages), messages
    # Its tag is not reported again as an unsupported residue, and the real target is still predicted.
    assert not any("(+21.981943)" in m for m in messages if "C-terminal" not in m), messages
    assert pl.read_csv(temp_config["output_path"]).height == 1


def test_ambiguous_residue_codes_in_targets_are_named(instanovo_inference_config: DictConfig) -> None:
    """In evaluation, a target with Z is reported by name before its row is dropped."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)
    real = SpectrumDataFrame.get_unique_sequences

    def with_glx(self: SpectrumDataFrame) -> set[str]:
        return set(real(self)) | {"PEPZ"}

    with patch.object(SpectrumDataFrame, "get_unique_sequences", with_glx), patch.object(predictor_module.logger, "warning") as warning:
        TransformerPredictor(temp_config).predict()
    messages = [str(c.args[0]) for c in warning.call_args_list]
    assert any("ambiguous amino acid code Z (Glx: glutamine or glutamic acid)" in message for message in messages)


@pytest.mark.parametrize("num_beams", [1, 3])
def test_an_ensemble_of_one_checkpoint_predicts_as_the_checkpoint(instanovo_inference_config: DictConfig, num_beams: int) -> None:
    """The same checkpoint twice agrees with itself, so the ensemble returns the single model's predictions."""
    single_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=single_config)
    single_config["num_beams"] = num_beams
    single_config["mlflow_enabled"] = False
    ensemble_config = copy.deepcopy(single_config)
    ensemble_config["output_path"] = str(Path(single_config["output_path"]).with_name("ensemble_preds.csv"))
    ensemble_config["ensemble_models"] = [single_config["instanovo_model"]]

    TransformerPredictor(single_config).predict()
    predictor = TransformerPredictor(ensemble_config)
    assert len(predictor.member_decoders) == 2
    predictor.predict()

    single = pl.read_csv(single_config["output_path"])
    ensemble = pl.read_csv(ensemble_config["output_path"])
    assert "ensemble_agreement" not in single.columns
    assert ensemble["predictions"].to_list() == single["predictions"].to_list()
    assert ensemble["log_probs"].to_list() == pytest.approx(single["log_probs"].to_list())
    answered = ensemble.filter(pl.col("predictions").is_not_null())
    assert answered.height > 0
    assert set(answered["ensemble_agreement"].to_list()) == {2}


def test_an_ensemble_member_must_process_spectra_alike(instanovo_inference_config: DictConfig) -> None:
    """A member that keeps another number of peaks is refused before any prediction."""
    config = copy.deepcopy(instanovo_inference_config)
    check_device(config=config)
    config["mlflow_enabled"] = False
    config["ensemble_models"] = [config["instanovo_model"]]
    load = TransformerPredictor._load_instanovo

    def other_peaks(self: TransformerPredictor, model_path: str, role: str = "transformer") -> tuple:
        model, model_config = load(self, model_path, role)
        if self.member_decoders:
            model_config = copy.deepcopy(model_config)
            model_config["n_peaks"] = model_config.get("n_peaks", 200) + 1
        return model, model_config

    with patch.object(TransformerPredictor, "_load_instanovo", other_peaks), pytest.raises(ValueError, match="n_peaks"):
        TransformerPredictor(config)


def test_prediction_refuses_a_checkpoint_without_its_head(
    instanovo_inference_config: DictConfig, small_instanovo_checkpoint: Callable[..., str]
) -> None:
    """Prediction stops on a checkpoint that lacks a parameter, naming it, before reading any data."""
    temp_config = copy.deepcopy(instanovo_inference_config)
    check_device(config=temp_config)
    temp_config["instanovo_model"] = small_instanovo_checkpoint(drop=("head.weight",))

    with (
        patch.object(TransformerPredictor, "load_dataset") as load_dataset,
        pytest.raises(IncompleteCheckpointError, match=r"missing: \['head.weight'\]"),
    ):
        TransformerPredictor(temp_config)
    load_dataset.assert_not_called()


def test_an_ensemble_logs_each_checkpoint_under_its_own_role(instanovo_inference_config: DictConfig) -> None:
    """The model and each member get their own role, so their checkpoint parameters don't overwrite each other."""
    config = copy.deepcopy(instanovo_inference_config)
    check_device(config=config)
    config["mlflow_enabled"] = False
    config["ensemble_models"] = [config["instanovo_model"], config["instanovo_model"]]

    with patch.object(TransformerPredictor, "log_checkpoint") as log_checkpoint:
        TransformerPredictor(config)

    assert [call.args[0] for call in log_checkpoint.call_args_list] == ["transformer", "ensemble_member_1", "ensemble_member_2"]

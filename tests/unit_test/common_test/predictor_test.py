from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import polars as pl
import pytest
from datasets import Dataset
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf, open_dict
from pyteomics import proforma

import instanovo.utils.extra_evaluations as extra_evaluations
from instanovo.common.predictor import AccelerateDeNovoPredictor, check_encoder_output_settings, describe_charge_drops
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet
from instanovo.utils.s3 import S3FileHandler
from tests.residue_masses import residue_masses


@pytest.fixture(autouse=True)
def _no_extra_evaluations(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests check the predictor's own metrics on stand-in Metrics, so extra evaluations stay out."""
    monkeypatch.setattr(extra_evaluations, "_EVALUATIONS", {})
    monkeypatch.setattr(extra_evaluations, "_plugins_loaded", True)


class DummyPredictor(AccelerateDeNovoPredictor):
    """Minimal predictor stub for metric-calculation unit tests."""

    def load_model(self) -> tuple[Any, DictConfig]:
        """Stubbed model loader."""
        raise NotImplementedError

    def setup_decoder(self) -> Any:
        """Stubbed decoder setup."""
        raise NotImplementedError

    def setup_data_processor(self) -> Any:
        """Stubbed data-processor setup."""
        raise NotImplementedError

    def get_predictions(self, batch: Any) -> dict[str, Any]:
        """Stubbed prediction method."""
        raise NotImplementedError


INFERENCE_CONFIG_DIR = Path(__file__).resolve().parents[3] / "instanovo" / "configs" / "inference"


_PEPTIDE_RESIDUES = ResidueSet(residue_masses=residue_masses("P", "E", "T", "I", "L", "D", "R", "K"))


def _make_predictor(config: dict[str, Any], tracker: MagicMock | None = None) -> DummyPredictor:
    """Build a predictor instance without running the full constructor, on the unit-test inference config with `config` merged in."""
    with initialize_config_dir(config_dir=str(INFERENCE_CONFIG_DIR), version_base=None):
        base = compose(config_name="unit_test")
    predictor = object.__new__(DummyPredictor)
    predictor.config = cast(DictConfig, OmegaConf.merge(base, config))
    predictor.prediction_tokenised_col = "predictions"
    predictor.log_probs_col = "log_probs"
    predictor.metrics = MagicMock(spec=Metrics)
    predictor.metrics.compute_precision_recall.side_effect = lambda *args, threshold=None, **kwargs: (
        (0.11, 0.22, 0.33, 0.44) if threshold is not None else (0.55, 0.66, 0.77, 0.88)
    )
    predictor.metrics.compute_aa_er.return_value = 0.12
    predictor.metrics.calc_pep_precision_recall_auc.return_value = 0.34
    predictor.metrics.find_recall_at_fdr.return_value = (0.77, 0.91)
    real_metrics = Metrics(_PEPTIDE_RESIDUES)
    predictor.metrics.precision_coverage_curves.side_effect = real_metrics.precision_coverage_curves
    predictor.metrics._match_counts.side_effect = real_metrics._match_counts
    predictor.metrics._split_sequences.side_effect = real_metrics._split_sequences
    predictor.metrics.substitution_table.side_effect = real_metrics.substitution_table
    predictor.tracker = tracker
    predictor.using_groups = True
    predictor.denovo = False
    return predictor


def _make_grouped_predictions() -> pl.DataFrame:
    """Create a minimal grouped prediction dataframe."""
    return pl.DataFrame(
        {
            "predictions": ["PEPTIDE", "PEPTIDER"],
            "targets": ["PEPTIDE", "PEPTIDER"],
            "log_probs": [-0.1, -0.2],
            "delta_mass_ppm": [0.0, 0.0],
            "group": ["human", "human"],
        }
    )


def test_grouped_metrics_do_not_crash_without_fdr_or_mlflow_evaluations() -> None:
    """Grouped metrics still compute when FDR and MLflow evaluation logging are off."""
    predictor = _make_predictor({"mlflow_log_evaluations": False, "filter_fdr_threshold": None})

    results = predictor.calculate_metrics(_make_grouped_predictions())

    assert results is not None
    assert results["human_pep_recall"] == [0.77]
    assert "human_pep_recall_at_0.050_fdr" not in results


def test_grouped_fdr_metrics_are_saved_without_mlflow_evaluations() -> None:
    """Grouped FDR recall columns are emitted even when MLflow evaluation logging is disabled."""
    predictor = _make_predictor({"mlflow_log_evaluations": False, "filter_fdr_threshold": 0.05})

    results = predictor.calculate_metrics(_make_grouped_predictions())

    assert results is not None
    assert results["human_pep_recall_at_0.050_fdr"] == [0.33]


def test_mlflow_evaluations_get_polars_frames() -> None:
    """The overall and per-group evaluation tables reach `log_mlflow_evaluation` as polars frames."""
    tracker = MagicMock()
    predictor = _make_predictor({"mlflow_log_evaluations": True, "filter_fdr_threshold": None}, tracker=tracker)

    predictor.calculate_metrics(_make_grouped_predictions())

    calls = tracker.log_mlflow_evaluation.call_args_list
    assert [call.kwargs["context"] for call in calls] == ["predict_evaluation", "predict_evaluation_human"]
    for call in calls:
        data = call.kwargs["data"]
        assert isinstance(data, pl.DataFrame)
        assert data["target"].to_list() == ["PEPTIDE", "PEPTIDER"]
        assert data["confidence"].to_list() == pytest.approx(np.exp([-0.1, -0.2]).tolist())


def test_precision_coverage_auc_is_logged_overall_and_per_group() -> None:
    """The precision-coverage AUC goes to the tracker and results, the curves become one table and one plot."""
    tracker = MagicMock()
    predictor = _make_predictor({"mlflow_log_evaluations": False, "filter_fdr_threshold": None}, tracker=tracker)

    results = predictor.calculate_metrics(_make_grouped_predictions())

    # Two correct predictions with distinct confidences: points at coverage 0.5 and 1, precision 1.
    assert results is not None
    assert results["human_pep_precision_coverage_auc"] == [pytest.approx(0.5)]
    assert results["human_aa_precision_coverage_auc"] == [pytest.approx(1 - 7 / 15)]
    logged = {call.args[0]: call.args[1] for call in tracker.log_scalar.call_args_list}
    assert logged["predict/pep_precision_coverage_auc"] == pytest.approx(0.5)
    assert logged["predict_human/pep_precision_coverage_auc"] == pytest.approx(0.5)
    assert "predict/aa_precision_coverage_auc" in logged

    curves = predictor.precision_coverage_curves
    assert curves is not None
    assert curves.columns == ["group", "level", "threshold", "coverage", "precision", "recall"]
    assert set(curves.select("group", "level").unique().iter_rows()) == {("all", "pep"), ("all", "aa"), ("human", "pep"), ("human", "aa")}
    assert "precision_coverage/precision_coverage_curves.csv" in [call.args[0] for call in tracker.log_text.call_args_list]
    assert "precision_coverage" in [call.args[0] for call in tracker.log_figure.call_args_list]


def test_precision_coverage_table_and_plot_follow_mlflow_eval_log_artifacts() -> None:
    """With `mlflow_eval_log_artifacts: False` the AUCs are still logged, the curve table and plot are not."""
    tracker = MagicMock()
    config = {"mlflow_log_evaluations": False, "filter_fdr_threshold": None, "mlflow_eval_log_artifacts": False}
    predictor = _make_predictor(config, tracker=tracker)

    predictor.calculate_metrics(_make_grouped_predictions())

    logged = {call.args[0] for call in tracker.log_scalar.call_args_list}
    assert "predict/pep_precision_coverage_auc" in logged
    tracker.log_text.assert_not_called()
    tracker.log_figure.assert_not_called()


def test_an_undefined_precision_coverage_auc_is_not_logged() -> None:
    """With one prediction the AUC is NaN, which the tracker would reject, so it is left out."""
    tracker = MagicMock()
    predictor = _make_predictor({"mlflow_log_evaluations": False, "filter_fdr_threshold": None}, tracker=tracker)

    results = predictor.calculate_metrics(_make_grouped_predictions().head(1))

    assert results is not None
    assert np.isnan(results["human_pep_precision_coverage_auc"][0])
    logged = [call.args[0] for call in tracker.log_scalar.call_args_list]
    assert not any("precision_coverage_auc" in tag for tag in logged)


def test_evaluation_tables_are_logged_once_and_saved_beside_the_results_file(tmp_path: Any) -> None:
    """Recall by length and charge and calibration are logged once, and appended beside the results file."""
    tracker = MagicMock()
    result_file = tmp_path / "results.csv"
    predictor = _make_predictor(
        {"mlflow_log_evaluations": False, "filter_fdr_threshold": None, "result_file_path": str(result_file)},
        tracker=tracker,
    )
    # Only the pipeline configs name a run, the unit-test config doesn't declare run_name.
    with open_dict(predictor.config):
        predictor.config.run_name = "run"
    predictor.output_path = None
    predictor._group_output = None
    predictor._s3 = MagicMock(spec=S3FileHandler)
    predictor._s3.get_local_path.side_effect = lambda path, **kwargs: path
    predictor._s3.upload_to_s3_wrapper.side_effect = lambda write, path, **kwargs: write(path, **kwargs)
    pred_df = _make_grouped_predictions().with_columns(precursor_charge=pl.Series([2, 3]))

    for _ in range(2):
        results = predictor.calculate_metrics(pred_df)
        predictor.save_predictions(pred_df, results)

    tracker.log_evaluation_tables.assert_called_with(predictor.evaluation_tables, prefix="predict")
    assert list(tracker.log_evaluation_tables.call_args.args[0]) == ["recall_by_length", "recall_by_charge", "calibration"]
    tracker.log_calibration_plot.assert_called_with(predictor.evaluation_tables["calibration"], prefix="predict")
    assert tracker.log_evaluation_tables.call_count == tracker.log_calibration_plot.call_count == 2
    # Both predictions are correct, so the ECE is 1 minus the mean confidence.
    assert results is not None
    assert results["human_ece"] == [pytest.approx(1 - (np.exp(-0.1) + np.exp(-0.2)) / 2)]

    by_charge = pl.read_csv(tmp_path / "results_recall_by_charge.csv")
    assert by_charge.columns == ["run_name", "group", "charge", "n", "pep_recall", "aa_recall"]
    assert by_charge.filter(pl.col("group") == "all")["charge"].to_list() == [2, 3, 2, 3]
    assert pl.read_csv(tmp_path / "results_recall_by_length.csv")["length_bin"].to_list() == ["1-8"] * 4
    # Two confidence bins, overall and for `human`, from each of the two runs.
    assert pl.read_csv(tmp_path / "results_calibration.csv").height == 8


def test_refinement_flips_are_logged_in_a_refinement_run() -> None:
    """A refinement run counts flips against the predictions before refinement, and logs them."""
    tracker = MagicMock()
    predictor = _make_predictor({"mlflow_log_evaluations": False, "filter_fdr_threshold": None}, tracker=tracker)
    pred_df = _make_grouped_predictions().with_columns(unrefined=pl.Series(["PEPTIDE", "PEPTIDEK"]))

    with patch.object(DummyPredictor, "unrefined_prediction_column", "unrefined"):
        predictor.calculate_metrics(pred_df)

    flips = predictor.evaluation_tables["refinement_flips"].filter(pl.col("group") == "all")
    assert flips.select("wrong_to_right", "right_to_wrong", "right_to_right", "wrong_to_wrong").row(0) == (1, 0, 1, 0)
    assert "refinement_flips" in tracker.log_evaluation_tables.call_args.args[0]


def test_refinement_flips_without_the_unrefined_predictions_warn(caplog: pytest.LogCaptureFixture) -> None:
    """Without the column of predictions before refinement there is no flips table, only a warning."""
    tracker = MagicMock()
    predictor = _make_predictor({"mlflow_log_evaluations": False, "filter_fdr_threshold": None}, tracker=tracker)

    with patch.object(DummyPredictor, "unrefined_prediction_column", "unrefined"), caplog.at_level(logging.WARNING):
        predictor.calculate_metrics(_make_grouped_predictions())

    assert "refinement_flips" not in predictor.evaluation_tables
    assert "save_all_predictions" in caplog.text


def _make_beam_predictions() -> pl.DataFrame:
    """Two groups with three beams, every prediction in `mouse` is missing."""
    return pl.DataFrame(
        {
            "predictions": ["PEPTIDE", "TIDE", "", ""],
            "targets": ["PEPTIDE", "PEPTIDER", "PEPTIDEK", "TIDE"],
            "log_probs": [-0.1, -0.2, -np.inf, -np.inf],
            "delta_mass_ppm": [1.0, 80.0, np.nan, np.nan],
            "group": ["human", "human", "mouse", "mouse"],
            "predictions_tokenised_beam_0": ["PEPTIDE", "TIDE", "", ""],
            "predictions_tokenised_beam_1": ["PEPTIDEK", "PEPTIDER", "", ""],
            "predictions_tokenised_beam_2": ["TIDE", "TIDE", "", "TIDE"],
        }
    )


def test_run_scalars_are_logged_overall_and_per_group() -> None:
    """The no-prediction and precursor-match rates, recall over the top beams and the per-group metrics reach the tracker."""
    tracker = MagicMock()
    predictor = _make_predictor({"mlflow_log_evaluations": False, "filter_fdr_threshold": 0.05, "precursor_tolerance_ppm": 50}, tracker=tracker)
    cast(MagicMock, predictor.metrics).recall_at_k.side_effect = Metrics(_PEPTIDE_RESIDUES).recall_at_k

    results = predictor.calculate_metrics(_make_beam_predictions())

    logged = {call.args[0]: call.args[1] for call in tracker.log_scalar.call_args_list}
    assert logged["predict/no_prediction_rate"] == pytest.approx(0.5)
    assert logged["predict/precursor_match_rate"] == pytest.approx(0.5)
    assert logged["predict/pep_recall_top_1"] == pytest.approx(0.25)
    assert logged["predict/pep_recall_top_3"] == pytest.approx(0.75)
    assert "predict/pep_recall_top_5" not in logged
    assert logged["predict/pep_recall_at_0.050_fdr"] == pytest.approx(0.33)

    assert logged["predict_human/pep_recall_top_3"] == pytest.approx(1.0)
    assert logged["predict_mouse/pep_recall_top_3"] == pytest.approx(0.5)
    assert logged["predict_mouse/no_prediction_rate"] == pytest.approx(1.0)
    for name in ("pep_prec", "pep_precision_recall_auc", "pep_recall_at_0.050_fdr", "aa_er", "pep_recall"):
        assert f"predict_human/{name}" in logged
        assert results is not None and results[f"human_{name}"] == [logged[f"predict_human/{name}"]]

    # `mouse` has no prediction, so its precursor-match rate is NaN: kept in the results, not logged.
    assert results is not None
    assert np.isnan(results["mouse_precursor_match_rate"][0])
    assert "predict_mouse/precursor_match_rate" not in logged
    assert all(not np.isnan(value) for value in logged.values())


def test_run_scalars_without_beams_or_tolerance() -> None:
    """Without beam columns there is no recall over beams, and with the tolerance unset no precursor-match rate."""
    tracker = MagicMock()
    predictor = _make_predictor({"mlflow_log_evaluations": False, "filter_fdr_threshold": None, "precursor_tolerance_ppm": None}, tracker=tracker)

    results = predictor.calculate_metrics(_make_grouped_predictions())

    logged = [call.args[0] for call in tracker.log_scalar.call_args_list]
    assert "predict/no_prediction_rate" in logged
    assert not any("pep_recall_top" in tag or "precursor_match_rate" in tag for tag in logged)
    assert results is not None and results["human_no_prediction_rate"] == [0.0]


def _make_filtering_predictions() -> pl.DataFrame:
    """Grouped predictions where the ppm and confidence filters each exclude one row."""
    return pl.DataFrame(
        {
            "predictions": ["PEPTIDE", "PEPTIDER", "PEPTIDEK"],
            "targets": ["PEPTIDE", "PEPTIDER", "PEPTIDEK"],
            # exp(-5.0) is far below the 0.5 confidence floor, the other two clear it.
            "log_probs": [-0.1, -0.2, -5.0],
            # The middle row is outside the 20 ppm precursor window.
            "delta_mass_ppm": [0.0, 50.0, 0.0],
            "group": ["human", "human", "human"],
        }
    )


def test_filter_sections_do_not_mutate_predictions_for_the_grouped_results() -> None:
    """The ppm/confidence log sections must not blank rows in the per-group results.

    If a filtered view shared storage with `predictions`, the per-group results computed
    afterwards would be filtered numbers reported as unfiltered.
    """
    predictor = _make_predictor(
        {
            "mlflow_log_evaluations": False,
            "filter_fdr_threshold": None,
            "filter_precursor_ppm": 20,
            "filter_confidence": 0.5,
        }
    )

    seen_predictions: list[list[str]] = []

    def _record(targets: Any, predictions: Any, *args: Any, **kwargs: Any) -> tuple[float, ...]:
        seen_predictions.append(list(predictions))
        return (0.55, 0.66, 0.77, 0.88)

    # `predictor.metrics` is typed as the real `Metrics`, it is a MagicMock here.
    metrics_mock = cast(MagicMock, predictor.metrics)
    metrics_mock.compute_precision_recall.side_effect = _record

    pred_df = _make_filtering_predictions()
    original = list(pred_df["predictions"])

    predictor.calculate_metrics(pred_df)

    # The two filter sections should each see a blanked row...
    assert seen_predictions[1] == ["PEPTIDE", "", "PEPTIDEK"], "ppm section should blank the out-of-window row"
    assert seen_predictions[2] == ["PEPTIDE", "PEPTIDER", ""], "confidence section should blank the low-confidence row"

    # ...while the first (overall) and last (per-group) calls see every prediction.
    assert seen_predictions[0] == original
    assert seen_predictions[-1] == original, "per-group results must be computed on unfiltered predictions"

    # And the source frame is never modified.
    assert list(pred_df["predictions"]) == original


def test_residue_substitutions_are_logged_once_and_saved_beside_the_results(tmp_path: Any, extended_residue_set: ResidueSet) -> None:
    """A prediction run logs the substitution table and one heatmap, and appends the table beside the results file."""
    result_path = str(tmp_path / "results.csv")
    tracker = MagicMock()
    predictor = _make_predictor({"mlflow_log_evaluations": False, "filter_fdr_threshold": None, "result_file_path": result_path}, tracker)
    with open_dict(predictor.config):
        predictor.config.run_name = "run"
    predictor._s3 = S3FileHandler()
    predictor._group_output = None
    predictor.output_path = None
    cast(MagicMock, predictor.metrics).substitution_table.side_effect = Metrics(extended_residue_set).substitution_table
    cast(MagicMock, predictor.metrics).precision_coverage_curves.side_effect = Metrics(extended_residue_set).precision_coverage_curves
    pred_df = pl.DataFrame(
        {
            "predictions": ["PEPTLDEK", "PEK"],
            "targets": ["PEPTIDEK", "PEK"],
            "log_probs": [-0.1, -0.2],
            "delta_mass_ppm": [0.0, 0.0],
            "group": ["human", "yeast"],
        }
    )

    for _ in range(2):
        predictor.save_predictions(pred_df, predictor.calculate_metrics(pred_df))

    # Once per run: each of the two runs logs one table and one heatmap.
    assert tracker.log_substitutions.call_count == 2
    assert tracker.log_substitution_heatmap.call_count == 2
    assert tracker.log_substitution_heatmap.call_args.kwargs == {"prefix": "predict"}
    table = pl.read_csv(tmp_path / "results_residue_substitutions.csv")
    assert table.columns == ["run_name", "group", "target", "predicted", "count"]
    assert table.filter((pl.col("group") == "all") & (pl.col("target") == "I"))["predicted"].to_list() == ["L", "L"]
    assert set(table["group"]) == {"all", "human", "yeast"}


def test_load_dataset_suggests_denovo_when_annotations_are_missing(tmp_path: Any) -> None:
    """A dataset with missing labels loaded for evaluation points the user at de novo mode."""
    path = tmp_path / "unlabelled.parquet"
    pl.DataFrame(
        {
            "mz_array": [[100.0, 200.0]] * 2,
            "intensity_array": [[1.0, 2.0]] * 2,
            "precursor_mz": [500.0] * 2,
            "precursor_charge": [2] * 2,
            "sequence": ["PEPTIDEK", "None"],
        }
    ).write_parquet(path)
    predictor = _make_predictor({"data_path": str(path)})

    with pytest.raises(ValueError, match="are you trying to run de novo prediction"):
        predictor.load_dataset()


def test_load_dataset_skips_spectra_without_a_usable_charge_and_says_why(tmp_path: Any, caplog: pytest.LogCaptureFixture) -> None:
    """Spectra with no charge (missing or 0) and with one above max_charge are skipped, each reason reported on its own."""
    path = tmp_path / "spectra.parquet"
    pl.DataFrame(
        {
            "mz_array": [[100.0, 200.0]] * 4,
            "intensity_array": [[1.0, 2.0]] * 4,
            "precursor_mz": [500.0] * 4,
            "precursor_charge": pl.Series([None, 0, 2, 12], dtype=pl.Int64),
        }
    ).write_parquet(path)
    predictor = _make_predictor({"data_path": str(path), "denovo": True, "max_charge": 10})
    predictor.denovo = True
    predictor._group_mapping = None
    predictor.model_config = OmegaConf.create({"max_charge": 10})

    with caplog.at_level(logging.WARNING):
        dataset = predictor.load_dataset()

    assert len(dataset) == 1
    assert "2 of 4 spectra have no precursor charge and will be skipped." in caplog.text
    assert "1 of 4 spectra have a precursor charge outside 1 to 10 and will be skipped." in caplog.text


def test_charge_drops_name_each_reason() -> None:
    """Missing charges point at DDA and DIA, out-of-range ones name the allowed range."""
    no_charge, out_of_range = describe_charge_drops(3, 2, 100, 10)

    assert no_charge.startswith("3 of 100 spectra have no precursor charge")
    assert "DIA" in no_charge
    assert out_of_range == "2 of 100 spectra have a precursor charge outside 1 to 10 and will be skipped."


def test_charge_drops_say_when_no_spectrum_has_a_charge() -> None:
    """A file without any charge, such as DIA data, is called out as such."""
    (message,) = describe_charge_drops(50, 0, 50, 10)

    assert message.startswith("None of the 50 spectra has a precursor charge, so none can be predicted.")


def test_charge_drops_are_silent_when_every_charge_is_usable() -> None:
    """Nothing is reported when no spectrum is skipped, or when there are none."""
    assert describe_charge_drops(0, 0, 50, 10) == []
    assert describe_charge_drops(0, 0, 0, 10) == []


def _tokens_to_proforma(tokens: list[str] | None) -> str:
    """Call the conversion on a bare predictor stub."""
    return _make_predictor({})._tokens_to_proforma(tokens)


def test_multiple_n_terminal_tokens_form_a_single_proforma_group() -> None:
    """Two N-terminal modifications share one group closed by a single hyphen.

    ProForma requires the hyphen to be followed by a sequence starting with an amino acid,
    so both tags belong before it: "[UNIMOD:5][UNIMOD:385]-PEP".
    """
    assert _tokens_to_proforma(["[UNIMOD:5]", "[UNIMOD:385]", "P", "E", "P"]) == "[UNIMOD:5][UNIMOD:385]-PEP"
    assert _tokens_to_proforma(["[UNIMOD:1]", "[UNIMOD:1]", "A", "M", "G"]) == "[UNIMOD:1][UNIMOD:1]-AMG"
    # With a modified residue after the N-terminal group.
    assert _tokens_to_proforma(["[UNIMOD:5]", "[UNIMOD:385]", "Q", "C[UNIMOD:4]", "K"]) == "[UNIMOD:5][UNIMOD:385]-QC[UNIMOD:4]K"


def test_single_and_composite_n_terminal_tokens_are_unchanged() -> None:
    """A single N-terminal token, composite or not, yields one group and one hyphen."""
    assert _tokens_to_proforma(["[UNIMOD:5]", "P", "E", "P"]) == "[UNIMOD:5]-PEP"
    # The v1.3.0 set carries carbamylation+NH3-loss as one token, it already worked.
    assert _tokens_to_proforma(["[UNIMOD:5][UNIMOD:385]", "P", "E", "P"]) == "[UNIMOD:5][UNIMOD:385]-PEP"
    assert _tokens_to_proforma(["P", "E", "P"]) == "PEP"
    assert _tokens_to_proforma(["P", "C[UNIMOD:4]", "K"]) == "PC[UNIMOD:4]K"


def test_tokens_to_proforma_edge_cases() -> None:
    """Empty inputs give an empty string, nothing is silently dropped."""
    assert _tokens_to_proforma(None) == ""
    assert _tokens_to_proforma([]) == ""
    # An empty token is skipped rather than indexed into.
    assert _tokens_to_proforma(["", "P", "E"]) == "PE"


def test_n_terminal_tokens_without_a_residue_have_no_proforma_form() -> None:
    """Modifications with no residue are not a peptide, so the conversion refuses them and names them all."""
    tokens = ["[UNIMOD:1]", "[UNIMOD:385]", "[UNIMOD:5]", "[UNIMOD:214]"]
    with pytest.raises(ValueError, match=re.escape("".join(tokens))):
        _tokens_to_proforma(tokens)
    with pytest.raises(ValueError, match="no residue"):
        _tokens_to_proforma(["[UNIMOD:5]"])


def test_residueless_means_n_terminal_tokens_and_no_residue() -> None:
    """Only a non-empty list of N-terminal tokens is residueless, an empty prediction already is no prediction."""
    assert AccelerateDeNovoPredictor._is_residueless(["[UNIMOD:1]", "[UNIMOD:385]"])
    assert not AccelerateDeNovoPredictor._is_residueless(["[UNIMOD:1]", "P", "E", "K"])
    assert not AccelerateDeNovoPredictor._is_residueless([])


def test_more_than_two_n_terminal_tokens_form_one_group() -> None:
    """Three N-terminal tags still form one group, silently: ProForma sets no limit on them."""
    with patch("instanovo.common.predictor.logger") as logger:
        result = _tokens_to_proforma(["[UNIMOD:5]", "[UNIMOD:385]", "[UNIMOD:1]", "P", "E", "P"])
    assert result == "[UNIMOD:5][UNIMOD:385][UNIMOD:1]-PEP"
    logger.warning.assert_not_called()


_PROFORMA_CASES = (
    ["[UNIMOD:5]", "[UNIMOD:385]", "Q", "L", "E", "E", "K"],
    ["[UNIMOD:1]", "[UNIMOD:1]", "A", "M", "G", "K"],
    ["[UNIMOD:5]", "[UNIMOD:1]", "Q", "C[UNIMOD:4]", "K"],
    ["[UNIMOD:5][UNIMOD:385]", "Q", "L", "E", "E", "K"],
    ["[UNIMOD:5][UNIMOD:385]", "Q", "M[UNIMOD:35]", "K"],
    ["[UNIMOD:5]", "P", "E", "P"],
    ["[UNIMOD:1]", "P", "E", "P", "T", "I", "D", "E", "K"],
    ["[UNIMOD:385]", "Q", "K"],
    ["[UNIMOD:1]", "[UNIMOD:385]", "Q", "K"],
    ["[UNIMOD:5]", "[UNIMOD:385]", "[UNIMOD:1]", "P", "E", "P"],
    ["[UNIMOD:1]", "[UNIMOD:5][UNIMOD:385]", "P", "E", "P"],
    ["P", "E", "P"],
)


def test_n_terminal_output_satisfies_the_proforma_grammar() -> None:
    """Assert the grammar structurally, so this runs on any pyteomics version.

    ``pyteomics<5`` cannot parse a multi-tag N-terminal group, so a parser-based assertion
    would skip on the pinned 4.7.5. These checks encode the same requirement directly: any
    number of N-terminal tags sit in one group before a single hyphen, and the sequence after
    it starts with an amino acid. ``]-[`` means a hyphen split the group.
    """
    for tokens in _PROFORMA_CASES:
        sequence = _tokens_to_proforma(tokens)
        assert "]-[" not in sequence, f"N-terminal group split by a hyphen: {sequence}"
        assert sequence.count("-") <= 1, f"more than one terminal hyphen: {sequence}"
        if "-" in sequence:
            prefix, _, rest = sequence.partition("-")
            assert re.fullmatch(r"(\[[^\]]+\])+", prefix), f"N-terminal group malformed: {sequence}"
            assert rest[:1].isalpha() and rest[:1].isupper(), f"sequence must follow the hyphen: {sequence}"
        else:
            assert sequence[:1].isalpha(), f"unmodified sequence must start with a residue: {sequence}"


def test_reversed_composite_label_is_written_in_vocabulary_order(extended_residue_set: ResidueSet) -> None:
    """A label with the composite's tags in another order is written the way the vocabulary spells it."""
    tokens = extended_residue_set.tokenize("[UNIMOD:385][UNIMOD:5]-PEPTIDEK")
    assert _tokens_to_proforma(tokens) == "[UNIMOD:5][UNIMOD:385]-PEPTIDEK"


def test_n_terminal_output_is_parseable_proforma() -> None:
    """Every output parses as ProForma, multi-tag N-terminal groups included (pyteomics>=5.0)."""
    for tokens in _PROFORMA_CASES:
        proforma.parse(_tokens_to_proforma(tokens))  # raises ProFormaError if invalid


def test_composite_token_and_another_form_one_group() -> None:
    """A composite token plus another N-terminal token is one group of three tags, not a warning."""
    with patch("instanovo.common.predictor.logger") as logger:
        assert _tokens_to_proforma(["[UNIMOD:5][UNIMOD:385]", "P", "E", "P"]) == "[UNIMOD:5][UNIMOD:385]-PEP"
        assert _tokens_to_proforma(["[UNIMOD:1]", "[UNIMOD:5][UNIMOD:385]", "P", "E", "P"]) == "[UNIMOD:1][UNIMOD:5][UNIMOD:385]-PEP"
    logger.warning.assert_not_called()


@pytest.mark.parametrize(
    ("tokens", "misplaced"),
    [
        (["G", "[UNIMOD:385]", "[UNIMOD:385]", "G"], "[UNIMOD:385], [UNIMOD:385]"),
        (["[UNIMOD:1]", "[UNIMOD:385]", "[UNIMOD:385]", "[UNIMOD:5]", "[UNIMOD:385]", "G", "[UNIMOD:1]", "K"], "[UNIMOD:1]"),
        (["P", "E", "K", "[UNIMOD:1]"], "[UNIMOD:1]"),
        (["[UNIMOD:5][UNIMOD:385]", "P", "[UNIMOD:5][UNIMOD:385]", "K"], "[UNIMOD:5][UNIMOD:385]"),
    ],
)
def test_misplaced_n_terminal_tokens_have_no_proforma_form(tokens: list[str], misplaced: str) -> None:
    """An N-terminal modification after the first residue would read as a residue modification, so it raises."""
    with pytest.raises(ValueError, match=re.escape(f"after the first residue ({misplaced})")):
        _tokens_to_proforma(tokens)


def test_leading_n_terminal_tokens_do_not_warn_as_misplaced() -> None:
    """A correctly placed N-terminal group is not reported as misplaced."""
    with patch("instanovo.common.predictor.logger") as logger:
        for tokens in _PROFORMA_CASES:
            _tokens_to_proforma(tokens)
    assert not any("after the first residue" in call.args[0] for call in logger.warning.call_args_list)


def _make_formatting_predictor(residue_set: ResidueSet) -> DummyPredictor:
    predictor = _make_predictor({})
    predictor.residue_set = residue_set
    predictor.metrics = Metrics(residue_set)
    predictor.prediction_col = "predictions"
    predictor.prediction_tokenised_col = "predictions_tokenised"
    predictor.token_log_probs_col = "token_log_probs"
    return predictor


def test_format_sequence_columns_formats_every_beam(extended_residue_set: ResidueSet) -> None:
    """Beam and per-model prediction columns get ProForma N-terminal groups and tokenised twins."""
    predictor = _make_formatting_predictor(extended_residue_set)
    pred_df = pl.DataFrame(
        {
            "predictions_beam_0": [["[UNIMOD:5][UNIMOD:385]", "P", "E", "K"], ["P", "E", "K"]],
            "predictions_beam_1": [["[UNIMOD:5]", "[UNIMOD:385]", "P", "E", "K"], ["[UNIMOD:1]", "P", "E", "K"]],
            # Older decoders returned a joined string, it must not lose the N-terminal group.
            "predictions_beam_2": ["[UNIMOD:1]PEK", "[UNIMOD:5][UNIMOD:385]PEK"],
            "instanovo_predictions": [["[UNIMOD:1]", "P", "E", "K"], None],
            "instanovoplus_predictions_beam_0": [["[UNIMOD:385]", "Q", "K"], []],
            # A residueless prediction is no prediction.
            "unrefined_predictions": [["[UNIMOD:385]"], ["P"]],
            "predictions_log_probability_beam_0": [-0.1, -0.2],
            "targets": ["unchanged", "unchanged"],
        }
    )

    pred_df = predictor._format_sequence_columns(pred_df)

    assert pred_df["predictions_beam_0"].to_list() == ["[UNIMOD:5][UNIMOD:385]-PEK", "PEK"]
    assert pred_df["predictions_tokenised_beam_0"].to_list() == ["[UNIMOD:5][UNIMOD:385], P, E, K", "P, E, K"]
    # Tokens are reported as the decoder emitted them, only the string form is grouped.
    assert pred_df["predictions_beam_1"].to_list() == ["[UNIMOD:5][UNIMOD:385]-PEK", "[UNIMOD:1]-PEK"]
    assert pred_df["predictions_tokenised_beam_1"].to_list() == ["[UNIMOD:5], [UNIMOD:385], P, E, K", "[UNIMOD:1], P, E, K"]
    assert pred_df["predictions_beam_2"].to_list() == ["[UNIMOD:1]-PEK", "[UNIMOD:5][UNIMOD:385]-PEK"]
    assert pred_df["predictions_tokenised_beam_2"].to_list() == ["[UNIMOD:1], P, E, K", "[UNIMOD:5][UNIMOD:385], P, E, K"]
    assert pred_df["instanovo_predictions"].to_list() == ["[UNIMOD:1]-PEK", ""]
    assert pred_df["instanovo_predictions_tokenised"].to_list() == ["[UNIMOD:1], P, E, K", ""]
    assert pred_df["instanovoplus_predictions_beam_0"].to_list() == ["[UNIMOD:385]-QK", ""]
    assert pred_df["instanovoplus_predictions_tokenised_beam_0"].to_list() == ["[UNIMOD:385], Q, K", ""]
    assert pred_df["unrefined_predictions"].to_list() == ["", "P"]
    assert pred_df["unrefined_predictions_tokenised"].to_list() == ["", "P"]
    assert pred_df["predictions_log_probability_beam_0"].to_list() == [-0.1, -0.2]
    assert pred_df["targets"].to_list() == ["unchanged", "unchanged"]


def test_predictions_to_df_n_terminal_beams(extended_residue_set: ResidueSet) -> None:
    """End to end: top prediction, beams and targets agree on N-terminal formatting."""
    predictor = _make_formatting_predictor(extended_residue_set)
    target = ["[UNIMOD:5][UNIMOD:385]", "P", "E", "P", "T", "I", "D", "E", "K"]
    precursor_mz = extended_residue_set.get_sequence_mass(target, charge=2)
    predictor.test_dataset = Dataset.from_dict({"precursor_mz": [precursor_mz] * 2, "precursor_charge": [2, 2], "prediction_id": [0, 1]})

    split = ["[UNIMOD:5]", "[UNIMOD:385]", *target[1:]]
    pred_df = predictor.predictions_to_df(
        {
            "prediction_id": [0, 1],
            "predictions": [target, split],
            "targets": [target, target],
            "prediction_log_probability": [-0.1, -0.2],
            "prediction_token_log_probabilities": [[-0.01] * len(target), [-0.02] * len(split)],
            "group": ["no_group", "no_group"],
            "predictions_beam_0": [target, split],
            "predictions_beam_1": [["[UNIMOD:1]", *target[1:]], ["P", "E", "P", "T", "I", "D", "E", "K"]],
        }
    )

    assert pred_df["predictions"].to_list() == ["[UNIMOD:5][UNIMOD:385]-PEPTIDEK"] * 2
    assert pred_df["targets"].to_list() == ["[UNIMOD:5][UNIMOD:385]-PEPTIDEK"] * 2
    assert pred_df["predictions_beam_0"].to_list() == ["[UNIMOD:5][UNIMOD:385]-PEPTIDEK"] * 2
    assert pred_df["predictions_beam_1"].to_list() == ["[UNIMOD:1]-PEPTIDEK", "PEPTIDEK"]
    assert pred_df["predictions_tokenised_beam_1"].to_list() == ["[UNIMOD:1], P, E, P, T, I, D, E, K", "P, E, P, T, I, D, E, K"]
    # Fused and split predictions both meet the precursor of the fused target exactly.
    assert pred_df["delta_mass_ppm"].to_list() == pytest.approx([0.0, 0.0], abs=1e-6)
    # The token column stays aligned with the per-token log probabilities.
    assert [len(x.split(", ")) for x in pred_df["predictions_tokenised"]] == [len(x) for x in pred_df["token_log_probs"]]
    # Metrics treat the split prediction as the same peptide as the fused target.
    assert predictor.metrics._get_peptide_matches(pred_df["targets"].to_list(), pred_df["predictions_tokenised"].to_list()) == [True, True]


def test_a_missing_prediction_cell_has_no_tokens(extended_residue_set: ResidueSet) -> None:
    """A row the merge found no prediction for holds null, it gives no tokens and an empty sequence."""
    predictor = _make_formatting_predictor(extended_residue_set)
    assert predictor._as_tokens(float("nan")) == []
    assert predictor._as_tokens(None) == []
    pred_df = predictor._format_sequence_columns(pl.DataFrame({"predictions_beam_0": [["P", "E", "K"], None]}))
    assert pred_df["predictions_beam_0"].to_list() == ["PEK", ""]
    assert pred_df["predictions_tokenised_beam_0"].to_list() == ["P, E, K", ""]


def _predict_one(predictor: DummyPredictor, prediction: list[str], target: list[str]) -> pl.DataFrame:
    residue_set = predictor.residue_set
    precursor_mz = residue_set.get_sequence_mass([x for x in target if x[0].isalpha()] or ["P"], charge=2)
    predictor.test_dataset = Dataset.from_dict({"precursor_mz": [precursor_mz], "precursor_charge": [2], "prediction_id": [0]})
    return predictor.predictions_to_df(
        {
            "prediction_id": [0],
            "predictions": [prediction],
            "targets": [target],
            "prediction_log_probability": [-0.1],
            "prediction_token_log_probabilities": [[-0.01] * len(prediction)],
            "group": ["no_group"],
        }
    )


def test_predictions_to_df_reports_a_residueless_prediction_as_none(extended_residue_set: ResidueSet, caplog: pytest.LogCaptureFixture) -> None:
    """End to end: a prediction of N-terminal tokens only is written as no prediction, with no prediction's scores."""
    with caplog.at_level(logging.WARNING):
        pred_df = _predict_one(_make_formatting_predictor(extended_residue_set), ["[UNIMOD:1]"], ["P", "E", "K"])
    assert "[UNIMOD:1] has N-terminal modification tokens but no residue" in caplog.text
    assert pred_df["predictions"].to_list() == [""]
    assert pred_df["predictions_tokenised"].to_list() == [""]
    assert pred_df["log_probs"].to_list() == [-float("inf")]
    assert pred_df["confidence"].to_list() == [0.0]
    assert pred_df["token_log_probs"].to_list() == [[]]
    assert np.isnan(pred_df["delta_mass_ppm"][0]), "no prediction has no precursor mass error"


def test_blanked_beams_lose_their_scores(extended_residue_set: ResidueSet) -> None:
    """A residueless beam or per-model prediction gets no prediction's scores, under every column naming."""
    predictor = _make_formatting_predictor(extended_residue_set)
    pred_df = pl.DataFrame(
        {
            "predictions_beam_0": [["[UNIMOD:1]"], ["P", "E", "K"]],
            "predictions_log_probability_beam_0": [-0.1, -0.2],
            "predictions_token_log_probabilities_beam_0": [[-0.1], [-0.1, -0.05, -0.05]],
            "prediction_log_probability_beam_1": [-0.3, -0.4],
            "predictions_beam_1": [["P"], ["[UNIMOD:5][UNIMOD:385]"]],
            "instanovo_predictions_beam_0": [["[UNIMOD:1]"], ["P"]],
            "instanovo_log_probabilities_beam_0": [-0.5, -0.6],
            "instanovo_token_log_probabilities_beam_0": [[-0.5], [-0.6]],
        }
    )
    pred_df = predictor._format_sequence_columns(pred_df)
    assert pred_df["predictions_beam_0"].to_list() == ["", "PEK"]
    assert pred_df["predictions_log_probability_beam_0"].to_list() == [-float("inf"), -0.2]
    assert pred_df["predictions_token_log_probabilities_beam_0"].to_list() == [[], [-0.1, -0.05, -0.05]]
    assert pred_df["predictions_beam_1"].to_list() == ["P", ""]
    assert pred_df["prediction_log_probability_beam_1"].to_list() == [-0.3, -float("inf")]
    assert pred_df["instanovo_predictions_beam_0"].to_list() == ["", "P"]
    assert pred_df["instanovo_log_probabilities_beam_0"].to_list() == [-float("inf"), -0.6]
    assert pred_df["instanovo_token_log_probabilities_beam_0"].to_list() == [[], [-0.6]]


def test_an_empty_prediction_has_no_precursor_mass_error(extended_residue_set: ResidueSet) -> None:
    """A decoder's own empty prediction (no finished beam) also gets a missing mass error, not water's."""
    pred_df = _predict_one(_make_formatting_predictor(extended_residue_set), [], ["P", "E", "K"])
    assert pred_df["predictions"].to_list() == [""]
    assert np.isnan(pred_df["delta_mass_ppm"][0])


def test_predictions_to_df_refuses_a_target_with_a_misplaced_n_terminal_modification(extended_residue_set: ResidueSet) -> None:
    """A label ProForma can't express stops the run, naming the label, instead of being written wrongly."""
    with pytest.raises(ValueError, match=re.escape("PE[UNIMOD:1]K")):
        _predict_one(_make_formatting_predictor(extended_residue_set), ["P", "E", "K"], ["P", "E", "[UNIMOD:1]", "K"])


@pytest.mark.parametrize("reduction", ["mean", "max", "sum"])
def test_encoder_output_settings_accept_the_reductions_the_decoders_implement(reduction: str) -> None:
    """Each reduction the decoders implement passes the check."""
    check_encoder_output_settings(True, "encoder_outputs.parquet", reduction)


@pytest.mark.parametrize("reduction", ["full", "median", ""])
def test_encoder_output_settings_reject_other_reductions(reduction: str) -> None:
    """Any other reduction, "full" included, is rejected before decoding starts."""
    with pytest.raises(ValueError, match="Invalid encoder output reduction"):
        check_encoder_output_settings(True, "encoder_outputs.parquet", reduction)


def test_encoder_output_settings_need_a_path() -> None:
    """Saving encoder outputs needs somewhere to write them."""
    with pytest.raises(ValueError, match="encoder_output_path"):
        check_encoder_output_settings(True, None, "mean")


def test_encoder_output_settings_are_not_checked_when_nothing_is_saved() -> None:
    """Without saving, the reduction and path are unused, so they aren't checked."""
    check_encoder_output_settings(False, None, "full")


def test_recall_vs_training_is_logged_once_with_the_checkpoint_counts(tmp_path: Any, extended_residue_set: ResidueSet) -> None:
    """With training counts from the checkpoint, a prediction run logs the table and one plot, with its suppressed residues."""
    tracker = MagicMock()
    predictor = _make_predictor(
        {
            "mlflow_log_evaluations": False,
            "filter_fdr_threshold": None,
            "result_file_path": str(tmp_path / "results.csv"),
            "suppressed_residues": ["M[UNIMOD:35]"],
            "suppress_only_known_residues": True,
        },
        tracker,
    )
    with open_dict(predictor.config):
        predictor.config.run_name = "run"
    predictor.residue_set = extended_residue_set
    predictor.train_residue_counts = pl.DataFrame({"residue": ["P", "E", "K"], "spectra": [10, 20, 30], "peptides": [1, 2, 3]})
    cast(MagicMock, predictor.metrics).substitution_table.side_effect = Metrics(extended_residue_set).substitution_table
    cast(MagicMock, predictor.metrics).precision_coverage_curves.side_effect = Metrics(extended_residue_set).precision_coverage_curves
    pred_df = pl.DataFrame(
        {
            "predictions": ["PEPTLDEK", "PEK"],
            "targets": ["PEPTIDEK", "PEK"],
            "log_probs": [-0.1, -0.2],
            "delta_mass_ppm": [0.0, 0.0],
            "group": ["human", "yeast"],
        }
    )

    predictor.calculate_metrics(pred_df)

    tracker.log_recall_vs_training.assert_called_once()
    assert tracker.log_recall_vs_training.call_args.kwargs == {"prefix": "predict"}
    tracker.log_recall_vs_training_figure.assert_called_once()
    assert tracker.log_recall_vs_training_figure.call_args.kwargs == {"prefix": "predict", "suppressed": ["M[UNIMOD:35]"]}


def test_recall_vs_training_needs_checkpoint_counts(extended_residue_set: ResidueSet) -> None:
    """A checkpoint without training counts logs no recall-against-training table or plot."""
    tracker = MagicMock()
    predictor = _make_predictor({"mlflow_log_evaluations": False, "filter_fdr_threshold": None}, tracker)
    cast(MagicMock, predictor.metrics).substitution_table.side_effect = Metrics(extended_residue_set).substitution_table
    cast(MagicMock, predictor.metrics).precision_coverage_curves.side_effect = Metrics(extended_residue_set).precision_coverage_curves

    predictor.calculate_metrics(_make_grouped_predictions())

    tracker.log_recall_vs_training.assert_not_called()
    tracker.log_recall_vs_training_figure.assert_not_called()


def test_matching_settings_are_recorded_with_the_results() -> None:
    """The results file and the MLflow run both say how residues were matched."""
    tracker = MagicMock()
    predictor = _make_predictor({"mlflow_log_evaluations": False, "filter_fdr_threshold": None}, tracker=tracker)
    settings = {"metrics.matching": "mass, both ends", "metrics.prefix_only": False}
    cast(MagicMock, predictor.metrics).settings.return_value = settings

    results = predictor.calculate_metrics(_make_grouped_predictions())

    assert results is not None
    assert results["metrics.matching"] == ["mass, both ends"]
    tracker.log_params.assert_any_call(settings)


def test_recall_at_several_fdrs_and_precision_at_coverage() -> None:
    """A list of FDRs gives one recall each, and each configured coverage a precision, overall and per group."""
    tracker = MagicMock()
    predictor = _make_predictor(
        {"mlflow_log_evaluations": False, "filter_fdr_threshold": [0.01, 0.05], "report_precision_at_coverage": [0.5]},
        tracker=tracker,
    )

    results = predictor.calculate_metrics(_make_grouped_predictions())

    logged = {call.args[0]: call.args[1] for call in tracker.log_scalar.call_args_list}
    assert results is not None
    for fdr in ("0.010", "0.050"):
        assert f"predict/pep_recall_at_{fdr}_fdr" in logged
        assert f"human_pep_recall_at_{fdr}_fdr" in results
    assert "predict/pep_prec_at_0.50_coverage" in logged
    assert "human_pep_prec_at_0.50_coverage" in results

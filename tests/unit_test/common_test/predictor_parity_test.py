"""The files a prediction run writes match frozen reference outputs.

`predictor_parity/` holds the predictions and results CSVs of real runs on the test resources,
together with the decoder outputs of those runs. The tests replay the decoder outputs and run
everything else for real: loading the data, building the dataloader, assembling the predictions,
computing the metrics and writing the files. Replaying the decoder keeps the comparison exact on
any device, since GPU and CPU decoding differ in the last bits of the log probabilities.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import polars as pl
import pytest
from omegaconf import DictConfig, OmegaConf
from polars.testing import assert_frame_equal

import instanovo.utils.extra_evaluations as extra_evaluations
import instanovo.utils.sequence_evaluations as sequence_evaluations
from instanovo.common.predictor import AccelerateDeNovoPredictor
from instanovo.diffusion.predict import DiffusionPredictor
from instanovo.transformer.predict import TransformerPredictor
from instanovo.utils.metrics import Metrics


@pytest.fixture(autouse=True)
def _built_in_evaluations_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fixtures hold the columns of the built-in evaluations. An evaluation plugin, where one is installed, would add its own."""
    built_in = {
        name: evaluation
        for name, evaluation in extra_evaluations.registered_evaluations().items()
        if evaluation.__module__ == sequence_evaluations.__name__
    }
    monkeypatch.setattr(extra_evaluations, "_EVALUATIONS", built_in)
    monkeypatch.setattr(extra_evaluations, "_plugins_loaded", True)


FIXTURES = Path(__file__).parent / "predictor_parity"
EXAMPLE_DATA = Path("tests/instanovo_test_resources/example_data")

# Batches must match the ones the decoder outputs were recorded with.
BATCH_SIZE = 8

# The ppm window drops the one prediction with a non-zero mass error and the confidence floor
# drops about half of them, including the only exact match. Both filters only add log lines,
# the results file must still hold the metrics of the unfiltered predictions.
FILTER_PRECURSOR_PPM = 1e-11
FILTER_CONFIDENCE = 0.03


def _valid_head(directory: Path) -> Path:
    """Write the first 24 validation spectra to `directory` and return the file."""
    target = directory / "valid_head.ipc"
    pl.read_ipc(EXAMPLE_DATA / "valid.ipc").head(24).write_ipc(target)
    return target


def _config(base: DictConfig, **overrides: Any) -> DictConfig:
    config = copy.deepcopy(base)
    OmegaConf.set_struct(config, False)
    config.update(
        {
            "batch_size": BATCH_SIZE,
            "num_workers": 0,
            "prefetch_factor": None,
            "force_cpu": True,
            **overrides,
        }
    )
    return config


def grouped_transformer_config(base: DictConfig, directory: Path) -> DictConfig:
    """Beam search over three groups, with every metric filter and all beams saved."""
    groups = [
        {"result_name": "valid_head", "input_path": str(_valid_head(directory)), "output_path": str(directory / "valid_head_predictions.csv")},
        {"result_name": "sample2", "input_path": str(EXAMPLE_DATA / "test_sample_2.ipc"), "output_path": str(directory / "sample2_predictions.csv")},
        {"result_name": "sample", "input_path": str(EXAMPLE_DATA / "test_sample.mgf"), "output_path": None},
    ]
    return _config(
        base,
        data_path=groups,
        output_path=str(directory / "predictions.csv"),
        result_file_path=str(directory / "results.csv"),
        num_beams=2,
        save_all_predictions=True,
        filter_fdr_threshold=0.05,
        filter_precursor_ppm=FILTER_PRECURSOR_PPM,
        filter_confidence=FILTER_CONFIDENCE,
    )


def denovo_transformer_config(base: DictConfig, directory: Path) -> DictConfig:
    """Greedy de novo prediction without targets."""
    return _config(
        base,
        data_path=str(_valid_head(directory)),
        output_path=str(directory / "predictions.csv"),
        num_beams=1,
        denovo=True,
    )


def diffusion_config(base: DictConfig, directory: Path) -> DictConfig:
    """InstaNovo+ prediction."""
    return _config(
        base,
        data_path=str(EXAMPLE_DATA / "test_sample_2.ipc"),
        output_path=str(directory / "predictions.csv"),
    )


@contextmanager
def replay_decoder(predictor_cls: type[AccelerateDeNovoPredictor], name: str) -> Generator[None, None, None]:
    """Make `get_predictions` return the recorded decoder outputs, one batch per call."""
    batches = iter(json.loads((FIXTURES / f"{name}_decoder_outputs.json").read_text()))

    def get_predictions(self: AccelerateDeNovoPredictor, batch: dict[str, Any]) -> dict[str, Any]:
        outputs: dict[str, Any] = next(batches)
        assert len(outputs["predictions"]) == batch["spectra"].shape[0], "recorded batch does not match the dataloader"
        return outputs

    with patch.object(predictor_cls, "get_predictions", get_predictions):
        yield
    assert next(batches, None) is None, "not every recorded batch was used"


def assert_csv_matches(actual: Path, expected: Path, rel_tol: float = 1e-9, abs_tol: float = 1e-9) -> None:
    """Same columns in the same order, same rows, and the same value in every cell.

    Cells are compared as text. Two cells with different text must both parse to floats
    that are equal, or close: a number can be written as `1e-05` or `0.00001`, which are
    the same value.

    The tolerances are not cosmetic. These fixtures are recorded on one machine and
    compared on another, and the last bits of a float do not survive a change of
    architecture or library build: CI has seen `0.02560484376538035` against
    `0.025604843765380355`. `abs_tol` carries the cases `rel_tol` cannot, where one side
    is exactly zero and the other is the rounding error around it, such as a
    `delta_mass_ppm` of 1.2e-10. Both are many orders of magnitude below any difference a
    real change in behaviour would produce.
    """
    actual_df = pl.read_csv(actual, infer_schema=False)
    expected_df = pl.read_csv(expected, infer_schema=False)

    assert actual_df.columns == expected_df.columns
    assert actual_df.height == expected_df.height

    for column in expected_df.columns:
        for row, (got, want) in enumerate(zip(actual_df[column], expected_df[column], strict=True)):
            if got == want:
                continue
            message = f"{actual.name} {column}[{row}]: {got!r} != {want!r}"
            assert got is not None and want is not None, message
            assert math.isclose(float(got), float(want), rel_tol=rel_tol, abs_tol=abs_tol), message


def test_grouped_beam_search_outputs_match_reference(instanovo_inference_config: DictConfig, residue_set: Any, tmp_path: Path) -> None:
    """Predictions, per-group predictions and the results file appended over two runs."""
    config = grouped_transformer_config(instanovo_inference_config, tmp_path)

    for _ in range(2):
        with replay_decoder(TransformerPredictor, "grouped"):
            TransformerPredictor(config).predict()

    assert_csv_matches(tmp_path / "predictions.csv", FIXTURES / "grouped_predictions.csv")
    assert_csv_matches(tmp_path / "valid_head_predictions.csv", FIXTURES / "grouped_valid_head_predictions.csv")
    assert_csv_matches(tmp_path / "sample2_predictions.csv", FIXTURES / "grouped_sample2_predictions.csv")

    # Before the second run rewrote the reference, its first row was read back with pandas'
    # default float parser, which is not round-trip exact: that row is off by up to 6.4e-14
    # relative to the values the first run wrote. Its last row was never read back and must
    # match exactly, as must every row the polars append writes.
    assert_csv_matches(tmp_path / "results.csv", FIXTURES / "grouped_results.csv")
    results = pl.read_csv(tmp_path / "results.csv", infer_schema=False)
    reference_last_row = pl.read_csv(FIXTURES / "grouped_results.csv", infer_schema=False).tail(1)
    assert results.row(0) == results.row(1), "an appended run must not rewrite earlier rows"
    assert_frame_equal(results.tail(1), reference_last_row)

    _assert_results_hold_unfiltered_metrics(tmp_path / "predictions.csv", tmp_path / "results.csv", Metrics(residue_set, [0, 1]))


def _assert_results_hold_unfiltered_metrics(predictions_path: Path, results_path: Path, metrics: Metrics) -> None:
    """The results file holds the metrics of the unfiltered predictions, not the filtered ones."""
    predictions = pl.read_csv(predictions_path).filter(pl.col("group") == "valid_head")
    targets = predictions["targets"].to_list()
    unfiltered = predictions["predictions_tokenised"].to_list()
    keep = (predictions["confidence"] > FILTER_CONFIDENCE).to_list()
    filtered = [prediction if kept else "" for prediction, kept in zip(unfiltered, keep, strict=True)]

    aa_prec, aa_recall, pep_recall, pep_prec = metrics.compute_precision_recall(targets, unfiltered)
    aa_er = metrics.compute_aa_er(targets, unfiltered)
    for row in pl.read_csv(results_path).iter_rows(named=True):
        assert row["valid_head_aa_prec"] == aa_prec
        assert row["valid_head_aa_recall"] == aa_recall
        assert row["valid_head_pep_recall"] == pep_recall
        assert row["valid_head_pep_prec"] == pep_prec
        assert row["valid_head_aa_er"] == aa_er

    # The confidence filter changes every one of these numbers, so a filtered view leaking into
    # the results would show.
    filtered_metrics = metrics.compute_precision_recall(targets, filtered)
    assert all(a != b for a, b in zip(filtered_metrics, (aa_prec, aa_recall, pep_recall, pep_prec), strict=True))
    assert metrics.compute_aa_er(targets, filtered) != aa_er


def test_denovo_greedy_outputs_match_reference(instanovo_inference_config: DictConfig, tmp_path: Path) -> None:
    """De novo predictions have no targets column and no results file."""
    config = denovo_transformer_config(instanovo_inference_config, tmp_path)

    with replay_decoder(TransformerPredictor, "denovo"):
        TransformerPredictor(config).predict()

    assert_csv_matches(tmp_path / "predictions.csv", FIXTURES / "denovo_predictions.csv")


def test_diffusion_outputs_match_reference(instanovoplus_inference_config: DictConfig, tmp_path: Path) -> None:
    """InstaNovo+ predictions."""
    config = diffusion_config(instanovoplus_inference_config, tmp_path)

    with replay_decoder(DiffusionPredictor, "diffusion"):
        DiffusionPredictor(config).predict()

    assert_csv_matches(tmp_path / "predictions.csv", FIXTURES / "diffusion_predictions.csv")

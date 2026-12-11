from unittest.mock import patch

import polars as pl
import pytest

from instanovo.common.tracking import MLFlowTracker
from instanovo.common.trainer import peptide_frame, split_by_group
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet


def test_split_by_group_keeps_order_and_sequences() -> None:
    """Each group gets its own targets and predictions, in order, as the objects passed in."""
    targets = [["P", "E", "P"], ["P", "E", "M"], ["L", "E"]]
    predictions = [["P", "E", "P"], ["P", "E", "L"], ["L", "E"]]
    split = split_by_group(targets, predictions, ["a", "b", "a"])
    assert list(split) == ["a", "b"]
    assert split["a"] == ([["P", "E", "P"], ["L", "E"]], [["P", "E", "P"], ["L", "E"]])
    assert split["b"] == ([["P", "E", "M"]], [["P", "E", "L"]])
    assert all(isinstance(sequence, list) for sequences in split["a"] for sequence in sequences)


def test_split_by_group_needs_one_group_per_sequence() -> None:
    """Groups that do not line up with the sequences are an error, not a silent truncation."""
    with pytest.raises(ValueError):
        split_by_group([["P"]], [["P"]], ["a", "b"])


def test_group_residue_error_rate_counts_edits(extended_residue_set: ResidueSet) -> None:
    """The per-group residue error rate sees the residues: one substitution in three is 1/3, not 0."""
    split = split_by_group([["P", "E", "P"], ["P", "E", "M"]], [["P", "E", "P"], ["P", "E", "L"]], ["a", "b"])
    metrics = Metrics(extended_residue_set)
    assert metrics.compute_aa_er(*split["a"]) == 0.0
    assert metrics.compute_aa_er(*split["b"]) == pytest.approx(1 / 3)


def test_peptide_frame_keeps_strings_and_token_lists() -> None:
    """Strings and token lists can mix in one column, each value is kept as given."""
    frame = peptide_frame([["P", "E", "P"], "PEM"], ["PEP", ["P", "E", "L"]])

    assert frame.columns == ["target", "prediction"]
    assert frame["target"].to_list() == [["P", "E", "P"], "PEM"]
    assert frame["prediction"].to_list() == ["PEP", ["P", "E", "L"]]


def test_peptide_frame_reaches_mlflow_as_peptide_strings() -> None:
    """`log_mlflow_evaluation` joins each value of a `peptide_frame` into one string."""
    tracker = MLFlowTracker.__new__(MLFlowTracker)
    frame = peptide_frame([["P", "E", "P"], "PEM"], ["PEP", ["P", "E", "L"]])

    with patch.object(MLFlowTracker, "log_evaluation_dataset") as log_dataset:
        tracker.log_mlflow_evaluation(frame, dataset_name="valid", context="train_validation", log_artifacts=False)

    logged = log_dataset.call_args.kwargs["data"]
    assert isinstance(logged, pl.DataFrame)
    assert logged["target"].to_list() == ["P,E,P", "PEM"]
    assert logged["prediction"].to_list() == ["PEP", "P,E,L"]

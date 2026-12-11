import pytest

from instanovo.common.trainer import split_by_group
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

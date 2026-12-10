"""The order of the sets in the peptide-overlap figure."""

from __future__ import annotations

import numpy as np

from scripts.plot_data_split_overlap import (
    block_unions,
    figure_rows,
    interior_gaps,
    leave_out,
    matrix_counts,
    matrix_frame,
    order_within_blocks,
    reorder,
)


def test_sparse_sets_move_to_the_edge_of_their_block() -> None:
    """A set that shares peptides with only one other ends up beside it at an edge, so no row has an empty cell between filled ones."""
    labels = ["a:test", "b:test", "c:test", "d:test", "e:test", "f:test"]
    counts = np.array(
        [
            [90, 40, 30, 20, 0, 0],
            [40, 80, 30, 20, 5, 0],
            [30, 30, 70, 20, 0, 0],
            [20, 20, 20, 60, 0, 0],
            [0, 5, 0, 0, 10, 0],
            [0, 0, 0, 0, 0, 7],
        ]
    )
    matrix = matrix_frame(labels, counts)
    order = order_within_blocks(matrix)

    assert sorted(order) == labels
    assert order[-1] == "f:test", "a set sharing nothing goes last"
    reordered = reorder(matrix, order).select(order).to_numpy()
    assert interior_gaps(reordered > 0) == 0
    assert abs(order.index("e:test") - order.index("b:test")) == 1


def test_role_blocks_stay_contiguous() -> None:
    """Train rows come before test rows whatever their overlaps."""
    labels = ["x:test", "y:train", "z:test", "w:train"]
    counts = np.array([[5, 0, 1, 0], [0, 9, 0, 3], [1, 0, 4, 0], [0, 3, 0, 8]])
    order = order_within_blocks(matrix_frame(labels, counts))
    assert [label.rsplit(":", 1)[1] for label in order] == ["train", "train", "test", "test"]


def test_nine_species_shows_in_the_test_block_only() -> None:
    """The figure drops the nine-species training and validation rows, and keeps every other row and its counts."""
    labels = ["lcfm:train", "9sp_human:train", "lcfm:valid", "9sp_human:valid", "lcfm:test", "9sp_human:test"]
    counts = np.diag([10, 2, 5, 1, 8, 3])
    counts[4, 5] = counts[5, 4] = 3

    shown_labels, shown_counts = matrix_counts(figure_rows(matrix_frame(labels, counts)))

    assert shown_labels == ["lcfm:train", "lcfm:valid", "lcfm:test", "9sp_human:test"]
    assert shown_counts[2, 3] == 3


def test_left_out_sets_leave_the_totals_too() -> None:
    """Leaving out 9spv2_ drops nine-species v2 from the tables and the test total, and keeps nine-species v1."""
    tables = {"lcfm:train": {"PEPTIDE", "LCFMK"}, "lcfm:test": {"TESTK"}, "9sp_yeast:test": {"YEASTK"}, "9spv2_yeast:test": {"PEPTIDE", "NEWK"}}

    kept = leave_out(tables, ["9spv2_"])

    assert list(kept) == ["lcfm:train", "lcfm:test", "9sp_yeast:test"]
    assert block_unions(kept) == {"train": 2, "test": 2}

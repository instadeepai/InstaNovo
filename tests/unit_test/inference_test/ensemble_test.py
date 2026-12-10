"""The vote that combines the predictions of several checkpoints."""

import math

import pytest
import torch

from instanovo.inference.ensemble import choose_members, select_rows, vote_key


def test_vote_key_counts_i_and_l_as_one() -> None:
    """Answers that differ only in I and L count as the same answer."""
    assert vote_key(["P", "E", "I", "K"]) == vote_key(["P", "E", "L", "K"])
    assert vote_key(["P", "E", "I", "K"]) != vote_key(["P", "E", "K", "I", "K"])


def test_the_answer_most_members_give_wins() -> None:
    """Two of three members agree, so their answer wins over the more confident third."""
    chosen, agreement = choose_members(
        predictions=[[["P", "E", "P"]], [["A", "B"]], [["P", "E", "P"]]],
        log_probabilities=[[-2.0], [-0.1], [-1.0]],
        fits_precursor=[[True], [True], [True]],
    )
    # Of the two agreeing members, the more confident one gives the row.
    assert chosen == [2]
    assert agreement == [2]


def test_a_tie_goes_to_the_answer_that_fits_the_precursor() -> None:
    """With one vote each, an answer that fits the precursor beats a more confident one that doesn't."""
    chosen, agreement = choose_members(
        predictions=[[["A"]], [["B"]]],
        log_probabilities=[[-0.1], [-3.0]],
        fits_precursor=[[False], [True]],
    )
    assert chosen == [1]
    assert agreement == [1]


def test_then_to_the_highest_summed_log_probability() -> None:
    """Between two answers of two votes that both fit, the summed log probability decides."""
    chosen, agreement = choose_members(
        predictions=[[["A"]], [["B"]], [["A"]], [["B"]]],
        log_probabilities=[[-1.0], [-0.5], [-1.0], [-0.6]],
        fits_precursor=[[True], [True], [True], [True]],
    )
    assert chosen == [1]
    assert agreement == [2]


def test_i_and_l_answers_vote_together() -> None:
    """PEIK and PELK together outvote a third answer, and the more confident spelling is returned."""
    chosen, agreement = choose_members(
        predictions=[[["P", "E", "I", "K"]], [["P", "E", "L", "K"]], [["K", "E", "P"]]],
        log_probabilities=[[-1.5], [-1.0], [-0.1]],
        fits_precursor=[[True], [True], [True]],
    )
    assert chosen == [1]
    assert agreement == [2]


def test_members_without_an_answer_do_not_vote() -> None:
    """An empty prediction or an infinite log probability is no vote, and no answer at all gives member 0."""
    chosen, agreement = choose_members(
        predictions=[[[], []], [["A"], []], [["B"], ["C"]]],
        log_probabilities=[[-math.inf, -math.inf], [-1.0, -math.inf], [-math.inf, -2.0]],
        fits_precursor=[[False, False], [True, False], [True, False]],
    )
    assert chosen == [1, 2]
    assert agreement == [1, 1]
    assert choose_members([[[]]], [[-math.inf]], [[False]]) == ([0], [0])


def test_members_must_predict_every_spectrum() -> None:
    """Outputs of different lengths are refused."""
    with pytest.raises(ValueError, match="every spectrum"):
        choose_members([[["A"]], []], [[-1.0], []], [[True], []])
    with pytest.raises(ValueError, match="at least one member"):
        choose_members([], [], [])


def test_select_rows_takes_each_spectrum_from_its_member() -> None:
    """Lists and per-spectrum tensors come from the chosen member, the encoder output from the first."""
    first = {
        "predictions": [["A"], ["B"]],
        "prediction_log_probability": [-1.0, -2.0],
        "scores": torch.tensor([[1.0], [2.0]]),
        "encoder_output": torch.zeros(2, 3),
        "note": "first",
    }
    second = {
        "predictions": [["C"], ["D"]],
        "prediction_log_probability": [-0.5, -0.7],
        "scores": torch.tensor([[3.0], [4.0]]),
        "encoder_output": torch.ones(2, 3),
        "note": "second",
    }
    combined = select_rows([first, second], [1, 0])
    assert combined["predictions"] == [["C"], ["B"]]
    assert combined["prediction_log_probability"] == [-0.5, -2.0]
    assert combined["scores"].tolist() == [[3.0], [2.0]]
    assert torch.equal(combined["encoder_output"], torch.zeros(2, 3))
    assert combined["note"] == "first"

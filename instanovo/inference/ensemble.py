"""Combine the predictions of several transformer checkpoints of one recipe by a vote.

Each member decodes every spectrum as a single model would. Per spectrum, the answer most members give as their
top prediction wins. Ties go first to an answer that fits the precursor, then to the highest summed log
probability. I and L count as one residue in the vote, since a model tells them apart poorly, and the ensemble
returns the whole prediction row of the member that gave the winning answer with the highest log probability.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from instanovo.types.sequences import Token

# Per-spectrum outputs that only mean something next to the member's other spectra, so they come from the first member.
FIRST_MEMBER_KEYS = frozenset({"encoder_output"})


def vote_key(tokens: Sequence[Token]) -> tuple[Token, ...]:
    """The tokens an answer is counted under: I written as L."""
    return tuple("L" + token[1:] if token.startswith("I") else token for token in tokens)


def choose_members(
    predictions: Sequence[Sequence[Sequence[Token]]],
    log_probabilities: Sequence[Sequence[float]],
    fits_precursor: Sequence[Sequence[bool]],
) -> tuple[list[int], list[int]]:
    """Per spectrum, the member whose prediction the ensemble returns, and how many members gave that answer.

    Every argument is indexed by member, then by spectrum. A member without an answer for a spectrum, an empty
    prediction or a log probability that is not finite, does not vote on it. A spectrum no member answers gets
    the first member's prediction and an agreement of 0.

    Args:
        predictions: Each member's top prediction, as tokens.
        log_probabilities: The log probability of each of those predictions.
        fits_precursor: Whether each prediction fits the precursor mass.

    Returns:
        The chosen member and the number of members that agree with it, one of each per spectrum.
    """
    if not predictions:
        raise ValueError("An ensemble needs at least one member.")
    n_spectra = len(predictions[0])
    if any(len(member) != n_spectra for member in (*predictions, *log_probabilities, *fits_precursor)):
        raise ValueError("Every member must predict every spectrum.")

    chosen: list[int] = []
    agreement: list[int] = []
    for i in range(n_spectra):
        votes: dict[tuple[Token, ...], list[int]] = {}
        for member, member_predictions in enumerate(predictions):
            tokens = member_predictions[i]
            if tokens and math.isfinite(log_probabilities[member][i]):
                votes.setdefault(vote_key(tokens), []).append(member)
        if not votes:
            chosen.append(0)
            agreement.append(0)
            continue
        # max keeps the first of equal answers, so ties that remain go to the earlier member's answer.
        winners = max(
            votes.values(),
            key=lambda members: (
                len(members),
                any(fits_precursor[m][i] for m in members),
                sum(log_probabilities[m][i] for m in members),
            ),
        )
        chosen.append(max(winners, key=lambda m: log_probabilities[m][i]))
        agreement.append(len(winners))
    return chosen, agreement


def select_rows(member_outputs: Sequence[dict[str, Any]], chosen: Sequence[int]) -> dict[str, Any]:
    """Each spectrum's outputs from the member chosen for it.

    Args:
        member_outputs: Each member's decoder output for the same batch. Per-spectrum values are lists or tensors
            whose first dimension is the spectrum.
        chosen: The member to take each spectrum's outputs from.

    Returns:
        One decoder output with the same keys.
    """
    first = member_outputs[0]
    combined: dict[str, Any] = {}
    for key, value in first.items():
        if key in FIRST_MEMBER_KEYS:
            combined[key] = value
        elif isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == len(chosen):
            combined[key] = torch.stack([member_outputs[m][key][i] for i, m in enumerate(chosen)])
        elif isinstance(value, list) and len(value) == len(chosen):
            combined[key] = [member_outputs[m][key][i] for i, m in enumerate(chosen)]
        else:
            combined[key] = value
    return combined

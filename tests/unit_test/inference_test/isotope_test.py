"""The decoders match a precursor measured on a heavier 13C isotope peak, and only a heavier one.

A precursor picked on its `j`-th 13C isotope peak weighs `j * CARBON_MASS_DELTA` more than the
peptide, so a correct sequence leaves that much of the remaining mass unspent. The decoders
subtract `j * CARBON_MASS_DELTA` from the remaining mass before comparing it with the tolerance.
These cases are worked out by hand on a two-residue vocabulary.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from instanovo.constants import CARBON_MASS_DELTA, H2O_MASS, MASS_SCALE, PROTON_MASS_AMU
from instanovo.inference.beam_search import BeamSearchDecoder
from instanovo.inference.greedy_search import GreedyDecoder
from instanovo.inference.interfaces import Decodable
from instanovo.inference.knapsack import Knapsack
from instanovo.inference.knapsack_beam_search import KnapsackBeamSearchDecoder
from instanovo.utils.residues import ResidueSet

GLYCINE = 57.021464
ALANINE = 71.037114
LENGTH = 3

LOG_OPEN = {"G": math.log(0.6), "A": math.log(0.4)}
LOG_REPEAT = math.log(0.9)
LOG_SWITCH = math.log(0.001)
LOG_EOS = math.log(0.1)


class StickyModel(Decodable):
    """A model that prefers to open on G and then repeats whichever residue it opened with.

    Two beams therefore hold `GGG` and `AAA`, `GGG` the more probable of the two.
    """

    def __init__(self) -> None:
        self._residue_set = ResidueSet({"G": GLYCINE, "A": ALANINE})

    @property
    def residue_set(self) -> ResidueSet:
        """The two-residue vocabulary this model decodes into."""
        return self._residue_set

    def init(self, spectra: torch.Tensor, precursors: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        """A placeholder encoding, this model does not look at the spectrum."""
        batch_size = spectra.shape[0]
        return (torch.zeros((batch_size, 1, 1)), torch.zeros((batch_size, 1), dtype=torch.bool)), None

    def score_candidates(self, sequences: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Score every continuation of each partial sequence."""
        scores = torch.full((sequences.shape[0], len(self._residue_set)), -float("inf"))
        # The decoders allow EOS only once the mass matches, so any finite score will do.
        scores[:, self._residue_set.EOS_INDEX] = LOG_EOS
        for row in range(sequences.shape[0]):
            for residue, index in self._residue_set.residue_to_index.items():
                if residue in self._residue_set.special_tokens:
                    continue
                if sequences.shape[1] == 0:
                    scores[row, index] = LOG_OPEN[residue]
                else:
                    opened_with = self._residue_set.index_to_residue[int(sequences[row, 0])]
                    scores[row, index] = LOG_REPEAT if residue == opened_with else LOG_SWITCH
        return scores

    def get_residue_masses(self, mass_scale: int) -> torch.Tensor:
        """Scaled integer masses, in vocabulary order."""
        return torch.tensor([round(self._residue_set.get_mass(residue) * mass_scale) for residue in self._residue_set.vocab])

    def decode(self, sequence: torch.Tensor) -> list[str]:
        """Map indices back to residues."""
        return list(self._residue_set.decode(sequence))

    def get_eos_index(self) -> int:
        """The end-of-sequence index."""
        return int(self._residue_set.EOS_INDEX)

    def get_empty_index(self) -> int:
        """The padding index."""
        return int(self._residue_set.PAD_INDEX)


def _knapsack_decoder(model: StickyModel) -> KnapsackBeamSearchDecoder:
    residue_masses = dict(model.residue_set.residue_masses)
    for special_residue in model.residue_set.special_tokens:
        residue_masses[special_residue] = 0
    knapsack = Knapsack.construct_knapsack(
        residue_masses=residue_masses,
        residue_indices=model.residue_set.residue_to_index,
        max_mass=300.0,
        mass_scale=MASS_SCALE,
        max_isotope=2,
    )
    return KnapsackBeamSearchDecoder(model, knapsack, keep_invalid_mass_sequences=False)


DECODERS = {
    "beam": lambda model: BeamSearchDecoder(model=model, keep_invalid_mass_sequences=False),
    "knapsack": _knapsack_decoder,
}


def _precursors(neutral_mass: float) -> torch.Tensor:
    return torch.tensor([[neutral_mass, 1.0, neutral_mass + PROTON_MASS_AMU]])


@pytest.mark.parametrize("decoder_name", sorted(DECODERS))
@pytest.mark.parametrize(
    ("isotope", "max_isotope", "matches"),
    [
        (0, 0, True),
        (1, 1, True),
        (2, 2, True),
        # One neutron heavier than `AAA`, but isotopes are not allowed for.
        (1, 0, False),
        # Two neutrons heavier, but only one is allowed for.
        (2, 1, False),
        # One neutron lighter: a precursor is never lighter than its monoisotopic peptide.
        (-1, 1, False),
    ],
)
def test_beam_matches_heavier_isotopes_up_to_max_isotope(decoder_name: str, isotope: int, max_isotope: int, matches: bool) -> None:
    """`AAA` matches a precursor `isotope` neutrons heavier than it when `0 <= isotope <= max_isotope`.

    Beams that miss the precursor are dropped, so `AAA` is predicted only if it matches.
    """
    precursor_mass = LENGTH * ALANINE + H2O_MASS + isotope * CARBON_MASS_DELTA

    result = DECODERS[decoder_name](StickyModel()).decode(
        spectra=torch.zeros((1, 1, 2)),
        precursors=_precursors(precursor_mass),
        beam_size=2,
        max_length=LENGTH + 1,
        max_isotope=max_isotope,
    )

    assert (result["predictions"] == [["A"] * LENGTH]) is matches


@pytest.mark.parametrize(("isotope", "expected_length"), [(1, LENGTH), (-1, LENGTH - 1)])
def test_greedy_fills_a_heavier_isotope_precursor(isotope: int, expected_length: int) -> None:
    """Greedy decodes all of `GGG` against its M+1 peak, but stops short of overshooting its M-1 mass."""
    precursor_mass = LENGTH * GLYCINE + H2O_MASS + isotope * CARBON_MASS_DELTA

    result = GreedyDecoder(StickyModel()).decode(
        spectra=torch.zeros((1, 1, 2)),
        precursors=_precursors(precursor_mass),
        max_length=LENGTH + 2,
        max_isotope=1,
    )

    assert result["predictions"] == [["G"] * expected_length]

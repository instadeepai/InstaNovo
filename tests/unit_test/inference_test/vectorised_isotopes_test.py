"""The isotope checks of the mass-constrained decoders give the same bits as a loop over each isotope and offset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from instanovo.constants import CARBON_MASS_DELTA
from instanovo.inference.beam_search import BeamSearchDecoder
from instanovo.inference.interfaces import Decodable
from instanovo.utils.residues import ResidueSet

RESIDUES = Path(__file__).resolve().parents[3] / "instanovo/configs/residues/v1.3.0.yaml"


class VocabularyModel(Decodable):
    """A model that only carries the v1.3.0 vocabulary, for the decoders' mass arithmetic."""

    def __init__(self) -> None:
        self._residue_set = ResidueSet(yaml.safe_load(RESIDUES.read_text())["residues"])

    @property
    def residue_set(self) -> ResidueSet:
        """The v1.3.0 residues, N-terminal modifications with a negative mass among them."""
        return self._residue_set

    def init(self, spectra: torch.Tensor, precursors: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        """Unused."""
        raise NotImplementedError

    def score_candidates(self, sequences: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Unused."""
        raise NotImplementedError

    def get_residue_masses(self, mass_scale: int) -> torch.Tensor:
        """Unused."""
        raise NotImplementedError

    def decode(self, sequence: torch.Tensor) -> list[str]:
        """Unused."""
        raise NotImplementedError

    def get_eos_index(self) -> int:
        """The end-of-sequence index."""
        return int(self._residue_set.EOS_INDEX)

    def get_empty_index(self) -> int:
        """The padding index."""
        return int(self._residue_set.PAD_INDEX)


def loop_meets_precursor(remaining_mass: torch.Tensor, tolerance_da: torch.Tensor, max_isotope: int) -> torch.Tensor:
    """The precursor check as one comparison per isotope, subtracting a matched isotope in place."""
    meets = torch.zeros(remaining_mass.shape, dtype=torch.bool)
    for j in range(max_isotope + 1):
        isotope = CARBON_MASS_DELTA * j
        within = (remaining_mass - isotope < tolerance_da) & (remaining_mass - isotope > -tolerance_da)
        meets = meets | within
        if within.any() and j > 0:
            remaining_mass[within] = remaining_mass[within] - isotope
    return meets


def loop_valid_mass(decoder: BeamSearchDecoder, remaining_mass: torch.Tensor, tolerance_da: torch.Tensor, max_isotope: int) -> torch.Tensor:
    """The valid-residue mask as one comparison per target offset and isotope."""
    batch_size = remaining_mass.shape[0]
    residue_mass_delta = decoder.residue_masses.expand(batch_size, decoder.residue_masses.shape[0])
    remaining = remaining_mass[:, None].expand(batch_size, decoder.vocab_size)
    target = tolerance_da[:, None].expand(batch_size, decoder.vocab_size)
    valid = remaining - residue_mass_delta > -target
    for mass_offset in decoder.residue_target_offsets:
        for j in range(max_isotope + 1):
            isotope = CARBON_MASS_DELTA * j
            lesser = remaining - residue_mass_delta < target + isotope + mass_offset
            greater = remaining - residue_mass_delta > -target + isotope + mass_offset
            valid = valid | (lesser & greater)
    return valid


@pytest.fixture(scope="module")
def decoder() -> BeamSearchDecoder:
    """A beam search decoder over the v1.3.0 vocabulary."""
    return BeamSearchDecoder(model=VocabularyModel())


def masses(decoder: BeamSearchDecoder, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Remaining masses with their tolerances: random ones, ones near each isotope and each residue, and edges."""
    generator = torch.Generator().manual_seed(seed)
    precursor = torch.rand(400, generator=generator, dtype=torch.float64) * 3000 + 300
    tolerance = precursor * 20e-6
    near_isotope = torch.tensor([CARBON_MASS_DELTA * j for j in range(4)], dtype=torch.float64).repeat(100)
    nudge = (torch.rand(near_isotope.shape[0], generator=generator, dtype=torch.float64) * 2.4 - 1.2) * tolerance[: near_isotope.shape[0]]
    residues = decoder.residue_masses[decoder.residue_masses != 0]
    near_residue = residues.repeat(3) + CARBON_MASS_DELTA * torch.randint(0, 3, (residues.shape[0] * 3,), generator=generator)
    edges = torch.tensor([CARBON_MASS_DELTA, 2 * CARBON_MASS_DELTA, 0.0], dtype=torch.float64)
    random_remaining = precursor * torch.rand(400, generator=generator, dtype=torch.float64)
    remaining = torch.cat([random_remaining, near_isotope + nudge, near_residue, edges + 0.04, edges - 0.04])
    edge_tolerance = torch.full((6,), 0.04, dtype=torch.float64)
    tolerances = torch.cat([tolerance, tolerance[: near_isotope.shape[0]], tolerance[: near_residue.shape[0]], edge_tolerance])
    return remaining, tolerances


@pytest.mark.parametrize("max_isotope", [0, 1, 2, 3])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_meets_precursor_is_bit_identical(decoder: BeamSearchDecoder, max_isotope: int, seed: int) -> None:
    """Which sequences match, and the remaining mass after the isotope correction, are unchanged to the bit."""
    remaining, tolerance = masses(decoder, seed)
    looped, vectorised = remaining.clone(), remaining.clone()
    expected = loop_meets_precursor(looped, tolerance, max_isotope)
    assert torch.equal(decoder._meets_precursor(vectorised, tolerance, max_isotope), expected)
    assert torch.equal(vectorised, looped)
    assert expected.any() and not expected.all()


@pytest.mark.parametrize("max_isotope", [0, 1, 2, 3])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_valid_mass_is_bit_identical(decoder: BeamSearchDecoder, max_isotope: int, seed: int) -> None:
    """Which residues each sequence may take next is unchanged, with the negative-mass target offsets included."""
    assert decoder.residue_target_offsets.shape[0] > 1
    remaining, tolerance = masses(decoder, seed)
    expected = loop_valid_mass(decoder, remaining, tolerance, max_isotope)
    assert torch.equal(decoder._valid_mass(remaining, tolerance, max_isotope), expected)
    assert expected.any() and not expected.all()

"""N-terminal modification tokens are only ever predicted at the start of the peptide.

Every decoder is driven by a stub model that strongly prefers `[UNIMOD:1]` (acetylation) at
the third position, where it can only be wrong.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from instanovo.constants import H2O_MASS, PROTON_MASS_AMU
from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus
from instanovo.inference.beam_search import BeamSearchDecoder
from instanovo.inference.diffusion import DiffusionDecoder
from instanovo.inference.greedy_search import GreedyDecoder
from instanovo.inference.interfaces import Decodable, Decoder
from instanovo.inference.knapsack import Knapsack
from instanovo.inference.knapsack_beam_search import KnapsackBeamSearchDecoder
from instanovo.utils.residues import ResidueSet
from tests.residue_masses import residue_masses

RESIDUES = residue_masses("G", "A", "S", "V", "[UNIMOD:1]", "[UNIMOD:385]")
TERMINAL = ["[UNIMOD:1]", "[UNIMOD:385]"]
RESIDUE_SET = ResidueSet(RESIDUES)
ACETYL = RESIDUE_SET.residue_to_index["[UNIMOD:1]"]
GLYCINE = RESIDUE_SET.residue_to_index["G"]
# The precursor mass is that of this peptide, written from the N-terminus.
PEPTIDE = ["[UNIMOD:1]", "G", "G", "G", "G", "G"]
WRONG_POSITION = 2


def _precursors() -> torch.Tensor:
    mass = sum(RESIDUES[residue] for residue in PEPTIDE) + H2O_MASS
    charge = 2.0
    return torch.tensor([[mass, charge, mass / charge + PROTON_MASS_AMU]])


def _misplaced(peptide: str) -> list[str]:
    """The N-terminal tokens in a peptide string that are not at its start."""
    return [token for token in TERMINAL if token in peptide[1:]]


class _AutoregressiveStub:
    """Scores the next token, preferring glycine and, at the third step, acetylation.

    The transformer decodes from the C-terminus, so the third step is the third residue
    from the C-terminal end: never the N-terminus of a six-residue peptide.
    """

    residue_set = RESIDUE_SET

    def init(self, spectra: torch.Tensor, precursors: torch.Tensor) -> tuple[tuple[torch.Tensor, torch.Tensor], None]:
        batch_size = spectra.shape[0]
        return (torch.zeros((batch_size, 1, 4)), torch.zeros((batch_size, 1), dtype=torch.bool)), None

    def score_candidates(self, sequences: torch.Tensor, *_: Any) -> torch.Tensor:
        logits = torch.full((sequences.shape[0], len(RESIDUE_SET)), -5.0)
        logits[:, GLYCINE] = 0.0
        logits[:, ACETYL] = 10.0 if sequences.shape[1] == WRONG_POSITION else -2.0
        logits[:, RESIDUE_SET.EOS_INDEX] = -1.0
        return torch.log_softmax(logits, dim=-1)

    def decode(self, sequence: torch.Tensor) -> list[str]:
        return list(RESIDUE_SET.decode(sequence, reverse=True))


# The decoders' hints ask for a Decodable, the runtime type checks accept a registered stub.
Decodable.register(_AutoregressiveStub)


class _DiffusionStub(InstaNovoPlus):
    """Predicts a clean sequence of six glycines with acetylation at the third position.

    It subclasses InstaNovoPlus only to satisfy the decoder's type hint, and skips its constructor.
    Its `reverse_distribution` returns the clean-sequence prediction itself, which is what the
    last reverse step samples from, and applies `x_0_mask` to it as `InstaNovoPlus` does.
    `diffusion_test.py` tests that `InstaNovoPlus.reverse_distribution` applies the mask, this
    file tests that every decoder asks for the right one.
    """

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)

    residue_set = RESIDUE_SET
    time_steps = 5
    config = SimpleNamespace(max_length=8)

    def reverse_distribution(self, x_t: torch.Tensor, time: torch.Tensor, x_0_mask: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        logits = torch.full((x_t.shape[0], self.config.max_length, len(RESIDUE_SET)), -30.0)
        logits[:, :6, GLYCINE] = 0.0
        logits[:, WRONG_POSITION, ACETYL] = 10.0
        logits[:, 6:, RESIDUE_SET.EOS_INDEX] = 10.0
        log_x_0 = torch.log_softmax(logits, dim=-1)
        if x_0_mask is not None:
            log_x_0 = torch.log_softmax(log_x_0 + x_0_mask, dim=-1)
        return log_x_0


def _knapsack_decoder(model: Decodable) -> KnapsackBeamSearchDecoder:
    masses = dict.fromkeys(RESIDUE_SET.special_tokens, 0.0) | RESIDUES
    knapsack = Knapsack.construct_knapsack(
        residue_masses=masses,
        residue_indices=RESIDUE_SET.residue_to_index,
        max_mass=500.0,
        mass_scale=10_000,
        max_isotope=1,
    )
    return KnapsackBeamSearchDecoder(model, knapsack)


@pytest.fixture(autouse=True)
def _no_diffusion_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """Score diffusion samples with a zero loss, so the stub needs no transition model."""
    monkeypatch.setattr(
        "instanovo.inference.diffusion.DiffusionLoss",
        lambda model: SimpleNamespace(_compute_loss=lambda x_0, **_: torch.zeros(x_0.shape[0])),
    )


def _autoregressive() -> Decodable:
    """The stub as a `Decodable`, it implements only what these decoders reach."""
    return cast(Decodable, _AutoregressiveStub())


def _diffusion() -> InstaNovoPlus:
    """The diffusion stub as an `InstaNovoPlus`, for the same reason."""
    return cast(InstaNovoPlus, _DiffusionStub())


# How to build each decoder, and its decode arguments.
DECODERS: dict[str, tuple[Callable[[], Decoder], dict[str, Any]]] = {
    "greedy": (lambda: GreedyDecoder(_autoregressive()), {"beam_size": 1}),
    "beam": (lambda: BeamSearchDecoder(_autoregressive()), {"beam_size": 3, "return_beam": True}),
    "knapsack_beam": (lambda: _knapsack_decoder(_autoregressive()), {"beam_size": 3, "return_beam": True}),
    "diffusion": (
        lambda: DiffusionDecoder(_diffusion()),
        {"beam_size": 3, "return_beam": True, "spectra_padding_mask": torch.zeros((1, 4), dtype=torch.bool)},
    ),
}

# The autoregressive decoders end on acetylation to match the precursor, diffusion has no
# precursor constraint and samples glycine in place of the masked acetylation.
EXPECTED = {"greedy": "[UNIMOD:1]GGGGG", "beam": "[UNIMOD:1]GGGGG", "knapsack_beam": "[UNIMOD:1]GGGGG", "diffusion": "GGGGGG"}


def _decode(name: str) -> list[str]:
    """Every peptide the decoder returns, the best prediction and each beam, as strings."""
    build, decode_kwargs = DECODERS[name]
    torch.manual_seed(0)
    result = build().decode(spectra=torch.zeros((1, 4, 2)), precursors=_precursors(), max_length=10, **decode_kwargs)
    peptides = ["".join(prediction) for prediction in result["predictions"]]
    for key, beams in result.items():
        if key.startswith("predictions_beam_"):
            peptides += ["".join(beam) for beam in beams]
    return peptides


@pytest.mark.parametrize("name", DECODERS)
def test_n_terminal_tokens_stay_at_the_start(name: str) -> None:
    """No decoder places `[UNIMOD:1]` after the first position, however much the model wants it."""
    peptides = _decode(name)

    assert peptides[0] == EXPECTED[name]
    assert {peptide: _misplaced(peptide) for peptide in peptides if _misplaced(peptide)} == {}


def test_the_stubs_prefer_the_misplaced_token() -> None:
    """Unconstrained, both stubs rank `[UNIMOD:1]` first at the wrong position, so the test above can fail."""
    sequences = torch.zeros((1, WRONG_POSITION), dtype=torch.long)
    assert int(_AutoregressiveStub().score_candidates(sequences).argmax(-1)) == ACETYL

    log_x_0 = _DiffusionStub().reverse_distribution(torch.zeros((1, 8), dtype=torch.long), torch.zeros(1, dtype=torch.long))
    assert int(log_x_0[0, WRONG_POSITION].argmax()) == ACETYL

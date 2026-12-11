"""Beam search ranks precursor-matching beams first, including the last residue, and keeps N-terminal tokens at the start."""

from __future__ import annotations

import math
from typing import Any, Literal

import pytest
import torch

from instanovo.constants import CARBON_MASS_DELTA, H2O_MASS, PROTON_MASS_AMU
from instanovo.inference.beam_search import BeamSearchDecoder
from instanovo.inference.interfaces import Decodable, meets_precursor_mass
from instanovo.utils.residues import ResidueSet

GLYCINE = 57.021464
ALANINE = 71.037114

# Enough that the two beams never cross, and far enough apart that neither is a
# near tie: whichever residue a beam opened with, it keeps.
LOG_OPEN = {"G": math.log(0.6), "A": math.log(0.4)}
LOG_REPEAT = math.log(0.9)
LOG_SWITCH = math.log(0.001)


class StickyModel(Decodable):
    """A model that opens on G and then repeats whichever residue it opened with.

    With two beams this yields exactly two candidates, `GGG` and `AAA`, and `GGG`
    is always the more probable of the two. Which one fits the precursor mass is
    then decided by the precursor the test chooses.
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
        encoding = torch.zeros((batch_size, 1, 1))
        mask = torch.zeros((batch_size, 1), dtype=torch.bool)
        return (encoding, mask), None

    def score_candidates(self, sequences: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Score every continuation of each partial sequence."""
        scores = torch.full((sequences.shape[0], len(self._residue_set)), -float("inf"))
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


def _decode_three(precursor_mass: float) -> dict[str, Any]:
    """Decode two beams of exactly three residues against the given precursor."""
    model = StickyModel()
    decoder = BeamSearchDecoder(model=model)
    precursors = torch.tensor([[precursor_mass, 1.0, precursor_mass + PROTON_MASS_AMU]])
    return decoder.decode(
        spectra=torch.zeros((1, 1, 2)),
        precursors=precursors,
        beam_size=2,
        max_length=3,
        return_beam=True,
    )


def test_a_beam_fitting_the_precursor_on_its_last_residue_ranks_first() -> None:
    """The less probable beam wins when it is the one that fits the precursor mass.

    `AAA` reaches the precursor mass on its third and final residue, so it never
    emits EOS and is added by the `keep_invalid_mass_sequences` block at the end
    of decoding. That block must judge it on the mass as it finally stands, not
    on the mass one residue earlier, or it is filed as missing the precursor and
    ranked below `GGG`, which genuinely misses it and merely scores higher.
    """
    result = _decode_three(3 * ALANINE + H2O_MASS)

    assert result["predictions_beam_0"] == [["A", "A", "A"]], "the beam that fits the precursor mass did not rank first"
    assert result["predictions_beam_1"] == [["G", "G", "G"]]
    assert result["predictions"] == [["A", "A", "A"]]
    # The ranking is not simply the score order: the beam placed first is the
    # less probable of the two, which is the whole point of the first sort key.
    assert result["predictions_log_probability_beam_0"][0] < result["predictions_log_probability_beam_1"][0]


def test_the_more_probable_beam_wins_when_neither_fits() -> None:
    """With no beam fitting the precursor, the log probability decides alone.

    The control for the test above: without it, ranking `AAA` first would be
    consistent with the decoder simply preferring `AAA` for some other reason.
    """
    result = _decode_three(3 * ALANINE + H2O_MASS + 50.0)

    assert result["predictions_beam_0"] == [["G", "G", "G"]]
    assert result["predictions_beam_1"] == [["A", "A", "A"]]
    assert result["predictions_log_probability_beam_0"][0] > result["predictions_log_probability_beam_1"][0]


def test_default_beam_carries_the_sort_key() -> None:
    """Padding a short list must not produce an entry the sort key cannot read."""
    decoder = BeamSearchDecoder(model=StickyModel())
    one_beam = [
        {
            "predictions": ["A"],
            "mass_error": 0.0,
            "meets_precursor": True,
            "prediction_log_probability": -1.0,
            "prediction_token_log_probabilities": [-1.0],
        }
    ]

    padded = decoder._get_top_n_beams([one_beam], beam_size=3)[0]

    assert len(padded) == 3
    assert all("meets_precursor" in beam for beam in padded)
    # The padded entries are valid sort inputs, so re-sorting cannot raise.
    padded.sort(key=lambda beam: (beam["meets_precursor"], beam["prediction_log_probability"]), reverse=True)
    assert padded[0]["predictions"] == ["A"]


@pytest.mark.parametrize(
    ("remaining", "expected"),
    [
        (0.0, True),
        (0.004, True),
        (0.02, False),
        # One neutron short is an isotope the decoder allows for.
        (CARBON_MASS_DELTA, True),
        (2.0067, False),
        (-0.004, True),
        (-CARBON_MASS_DELTA, False),
    ],
)
def test_meets_precursor_mass(remaining: float, expected: bool) -> None:
    """A remainder counts as zero within the window, or within one isotope of it."""
    meets = meets_precursor_mass(
        remaining_mass=torch.tensor([remaining], dtype=torch.float64),
        tolerance_da=torch.tensor([0.01], dtype=torch.float64),
        max_isotope=1,
    )

    assert bool(meets[0]) is expected


_N_TERMINAL_TARGET = ["[UNIMOD:5][UNIMOD:385]", "G", "G", "G", "G", "G"]


def _n_terminal_inputs(residue_set: ResidueSet) -> tuple[torch.Tensor, torch.Tensor]:
    """A dummy spectrum whose precursor is carbamylation + NH3 loss on GGGGG."""
    mass = residue_set.get_sequence_mass(_N_TERMINAL_TARGET, charge=None)
    mz = residue_set.get_sequence_mass(_N_TERMINAL_TARGET, charge=2)
    spectra = torch.tensor([[[100.0, 1.0], [200.0, 0.5], [0.0, 0.0]]])
    precursors = torch.tensor([[mass, 2.0, mz]])
    return spectra, precursors


def _n_terminal_tokens_lead(tokens: list[str]) -> bool:
    """Whether every N-terminal modification token precedes the first residue."""
    first_residue = next((i for i, token in enumerate(tokens) if not ResidueSet.is_standalone_modification(token)), len(tokens))
    return not any(ResidueSet.is_standalone_modification(token) for token in tokens[first_residue:])


def test_beam_decode_n_terminal_beams(n_terminal_biased_model: Any) -> None:
    """Every beam is a token list with N-terminal tokens only at the start."""
    residue_set = n_terminal_biased_model.residue_set
    spectra, precursors = _n_terminal_inputs(residue_set)
    decoder = BeamSearchDecoder(n_terminal_biased_model)

    result = decoder.decode(spectra, precursors, beam_size=3, max_length=10, return_beam=True)

    assert result["predictions"][0] == _N_TERMINAL_TARGET
    assert result["predictions_beam_0"][0] == _N_TERMINAL_TARGET
    for beam in range(3):
        tokens = result[f"predictions_beam_{beam}"][0]
        # A token list, not a joined string that would lose the token boundaries.
        assert isinstance(tokens, list)
        assert all(token in residue_set for token in tokens)
        assert _n_terminal_tokens_lead(tokens), tokens
        assert len(result[f"predictions_token_log_probabilities_beam_{beam}"][0]) == len(tokens)


def test_beams_that_never_finish_are_dropped_without_keep_invalid_mass_sequences() -> None:
    """No beam fits the precursor, so none emits EOS, and none is kept: the prediction is empty."""
    decoder = BeamSearchDecoder(model=StickyModel(), keep_invalid_mass_sequences=False)
    precursor_mass = 3 * ALANINE + H2O_MASS + 50.0

    result = decoder.decode(
        spectra=torch.zeros((2, 1, 2)),
        precursors=torch.tensor([[precursor_mass, 1.0, precursor_mass + PROTON_MASS_AMU]] * 2),
        beam_size=2,
        max_length=3,
        return_beam=True,
    )

    assert result["predictions"] == [[], []]
    assert result["prediction_log_probability"] == [-float("inf"), -float("inf")]
    assert result["predictions_beam_1"] == [[], []]


class EndingModel(StickyModel):
    """A `StickyModel` that may also end a sequence, with a low probability."""

    def score_candidates(self, sequences: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Score the residues as `StickyModel` does, and EOS at a probability of 0.01."""
        scores = super().score_candidates(sequences, *args, **kwargs)
        scores[:, self.get_eos_index()] = math.log(0.01)
        return scores


def test_a_finished_beam_is_kept_without_keep_invalid_mass_sequences() -> None:
    """A beam that fits the precursor ends with EOS, so it is kept either way."""
    decoder = BeamSearchDecoder(model=EndingModel(), keep_invalid_mass_sequences=False)
    precursor_mass = 2 * GLYCINE + H2O_MASS

    result = decoder.decode(
        spectra=torch.zeros((1, 1, 2)),
        precursors=torch.tensor([[precursor_mass, 1.0, precursor_mass + PROTON_MASS_AMU]]),
        beam_size=2,
        max_length=4,
    )

    assert result["predictions"] == [["G", "G"]]
    assert not any(key.startswith("predictions_beam_") for key in result)


@pytest.mark.parametrize("reduction", ["mean", "max", "sum"])
def test_encoder_output_is_reduced_per_spectrum(reduction: Literal["mean", "max", "sum"]) -> None:
    """Each reduction gives one encoder vector per spectrum."""
    decoder = BeamSearchDecoder(model=StickyModel())
    precursor_mass = 2 * GLYCINE + H2O_MASS

    result = decoder.decode(
        spectra=torch.zeros((3, 1, 2)),
        precursors=torch.tensor([[precursor_mass, 1.0, precursor_mass + PROTON_MASS_AMU]] * 3),
        beam_size=1,
        max_length=3,
        return_encoder_output=True,
        encoder_output_reduction=reduction,
    )

    assert len(result["encoder_output"]) == 3
    assert all(output.shape == (1,) for output in result["encoder_output"])


class CountingEndingModel(EndingModel):
    """An `EndingModel` that counts the decoding steps it is asked to score."""

    def __init__(self) -> None:
        super().__init__()
        self.steps = 0

    def score_candidates(self, sequences: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Count the call, then score as `EndingModel` does."""
        self.steps += 1
        return super().score_candidates(sequences, *args, **kwargs)


def _decode_gg_with_four_beams(model: Decodable, max_length: int = 10) -> dict[str, Any]:
    """Decode four beams against a GG precursor, where at most two beams ever have a legal continuation.

    Step 1 offers G and A, so the third and fourth beams have nothing to continue. After A, no residue fits the
    remaining mass and that beam can only end. After GG the precursor is met and that beam can only end.
    """
    precursor_mass = 2 * GLYCINE + H2O_MASS
    decoder = BeamSearchDecoder(model=model)
    return decoder.decode(
        spectra=torch.zeros((1, 1, 2)),
        precursors=torch.tensor([[precursor_mass, 1.0, precursor_mass + PROTON_MASS_AMU]]),
        beam_size=4,
        max_length=max_length,
        return_beam=True,
    )


def test_a_beam_without_a_legal_continuation_is_not_reported() -> None:
    """The third and fourth beams never have a candidate of their own, so only GG and A are reported.

    A beam whose slot gets no candidate is dropped. It is not kept alive with a PAD, where it would
    hold the slot to the end and be reported although it never finished.
    """
    result = _decode_gg_with_four_beams(EndingModel())

    assert result["predictions_beam_0"] == [["G", "G"]]
    assert result["predictions_beam_1"] == [["A"]]
    assert result["predictions_beam_2"] == [[]]
    assert result["predictions_beam_3"] == [[]]
    assert result["predictions_log_probability_beam_2"] == [-float("inf")]


def test_decoding_stops_once_every_beam_has_ended() -> None:
    """GG ends on the third step, so the model is not asked to score a fourth."""
    model = CountingEndingModel()

    _decode_gg_with_four_beams(model, max_length=10)

    assert model.steps == 3


def test_token_log_probabilities_match_the_reported_peptide() -> None:
    """Each beam has one token log probability per residue, and its score is their sum plus the EOS step.

    Against a GA precursor, GA and AG fit and GG doesn't. Only three of the four beams ever have a
    candidate, and none of the three may carry the score or the token list of a dropped beam.
    """
    precursor_mass = GLYCINE + ALANINE + H2O_MASS
    decoder = BeamSearchDecoder(model=EndingModel())

    result = decoder.decode(
        spectra=torch.zeros((1, 1, 2)),
        precursors=torch.tensor([[precursor_mass, 1.0, precursor_mass + PROTON_MASS_AMU]]),
        beam_size=4,
        max_length=10,
        return_beam=True,
    )

    assert [result[f"predictions_beam_{i}"][0] for i in range(4)] == [["G", "A"], ["A", "G"], ["G", "G"], []]
    for i in range(3):
        tokens = result[f"predictions_token_log_probabilities_beam_{i}"][0]
        assert len(tokens) == 2
        assert result[f"predictions_log_probability_beam_{i}"][0] == pytest.approx(sum(tokens) + math.log(0.01))


class RowCountingEndingModel(EndingModel):
    """An `EndingModel` that records how many rows each decoding step scores."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[int] = []

    def score_candidates(self, sequences: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Record the number of rows, then score as `EndingModel` does."""
        self.rows.append(sequences.shape[0])
        return super().score_candidates(sequences, *args, **kwargs)


def test_a_spectrum_whose_beams_have_all_ended_is_no_longer_scored() -> None:
    """Once GG has ended, only the GGGG spectrum's two beams are scored, and both spectra decode as they do alone."""
    masses = [2 * GLYCINE + H2O_MASS, 4 * GLYCINE + H2O_MASS]
    precursors = torch.tensor([[mass, 1.0, mass + PROTON_MASS_AMU] for mass in masses])
    model = RowCountingEndingModel()

    together = BeamSearchDecoder(model=model).decode(
        spectra=torch.zeros((2, 1, 2)), precursors=precursors, beam_size=2, max_length=10, return_beam=True
    )

    assert model.rows == [4, 4, 4, 2, 2]
    for spectrum, mass in enumerate(masses):
        alone = BeamSearchDecoder(model=EndingModel()).decode(
            spectra=torch.zeros((1, 1, 2)),
            precursors=precursors[spectrum : spectrum + 1],
            beam_size=2,
            max_length=10,
            return_beam=True,
        )
        for key, values in alone.items():
            assert together[key][spectrum] == values[0], (mass, key)

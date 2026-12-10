from typing import Any

import torch

from instanovo.inference.knapsack import Knapsack
from instanovo.inference.knapsack_beam_search import KnapsackBeamSearchDecoder
from instanovo.transformer.predict import _setup_knapsack
from instanovo.utils.residues import ResidueSet


def test_init(instanovo_model: tuple[Any, Any]) -> None:
    """Test knapsack beam search decoder initialisation."""
    model, _ = instanovo_model
    knapsack = _setup_knapsack(model)
    knapsack_decoder = KnapsackBeamSearchDecoder(model, knapsack)

    assert knapsack_decoder.model == model
    assert knapsack_decoder.knapsack is not None
    assert torch.equal(knapsack_decoder.chart, torch.tensor(knapsack_decoder.knapsack.chart))


def test_from_file(
    knapsack_dir: str,
    instanovo_model: tuple[Any, Any],
) -> None:
    """Test knapsack beam search decoder loader."""
    model, _ = instanovo_model
    knapsack_decoder = KnapsackBeamSearchDecoder.from_file(model, knapsack_dir)

    assert knapsack_decoder.model == model
    assert knapsack_decoder.knapsack is not None
    assert torch.equal(knapsack_decoder.chart, torch.tensor(knapsack_decoder.knapsack.chart))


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


def _small_knapsack(residue_set: ResidueSet) -> Knapsack:
    residue_masses = dict(residue_set.residue_masses)
    for special_residue in residue_set.special_tokens:
        residue_masses[special_residue] = 0
    return Knapsack.construct_knapsack(
        residue_masses=residue_masses,
        residue_indices=residue_set.residue_to_index,
        max_mass=500.0,
        mass_scale=100,
        max_isotope=1,
    )


def test_knapsack_decode_n_terminal_beams(n_terminal_biased_model: Any) -> None:
    """Every knapsack beam is a token list with N-terminal tokens only at the start."""
    residue_set = n_terminal_biased_model.residue_set
    spectra, precursors = _n_terminal_inputs(residue_set)
    decoder = KnapsackBeamSearchDecoder(n_terminal_biased_model, _small_knapsack(residue_set))

    result = decoder.decode(spectra, precursors, beam_size=3, max_length=10, return_beam=True)

    assert result["predictions"][0] == _N_TERMINAL_TARGET
    assert result["predictions_beam_0"][0] == _N_TERMINAL_TARGET
    for beam in range(3):
        tokens = result[f"predictions_beam_{beam}"][0]
        assert isinstance(tokens, list)
        assert all(token in residue_set for token in tokens)
        assert _n_terminal_tokens_lead(tokens), tokens


def _allowed(decoder: KnapsackBeamSearchDecoder, remaining_masses: list[float]) -> torch.Tensor:
    """Which residues the knapsack filter allows for each remaining mass, at 20 ppm."""
    remaining_mass = torch.tensor(remaining_masses, dtype=torch.float64)
    tolerance_da = 20e-6 * remaining_mass
    return decoder._filter_knapsack(
        remaining_mass=remaining_mass,
        tolerance_da=tolerance_da,
        tolerance_da_expanded=tolerance_da[:, None].expand(len(remaining_masses), decoder.vocab_size),
    )


def test_filter_knapsack_constrains(setup_knapsack_decoder: KnapsackBeamSearchDecoder) -> None:
    """The filter rules out residues: a 20 ppm window is far narrower than the whole vocabulary."""
    allowed = _allowed(setup_knapsack_decoder, [1000.0])

    assert allowed.shape == (1, setup_knapsack_decoder.chart.shape[1])
    assert not allowed.all(), "the knapsack allowed every residue, so it constrained nothing"


def test_filter_knapsack_is_independent_of_the_batch(setup_knapsack_decoder: KnapsackBeamSearchDecoder) -> None:
    """Filtering a batch gives each row what filtering that row alone gives.

    The window is `20 ppm * remaining_mass` wide, so a heavy row widens the batch's widest window
    and every row is read over that many chart entries. Each must still be masked back to its own.
    The two lightest masses are where this shows on the test knapsack: higher up, its eight
    residues reach almost every mass anyway, and a wider window adds nothing.
    """
    masses = [202.7379, 213.658, 1000.0, 3900.0]
    together = _allowed(setup_knapsack_decoder, masses)

    for i, mass in enumerate(masses):
        assert torch.equal(_allowed(setup_knapsack_decoder, [mass])[0], together[i]), f"remaining mass {mass} was filtered differently in a batch"


def test_filter_knapsack_beyond_the_chart(setup_knapsack_decoder: KnapsackBeamSearchDecoder) -> None:
    """A remaining mass above the chart's ceiling is unconstrained, and does not raise.

    The knapsack is built to `max_mass` Da and holds no row above it, so there is nothing to
    filter against. A batch of nothing but such masses used to make the span negative.
    """
    beyond = setup_knapsack_decoder.knapsack.max_mass + 1000.0

    assert _allowed(setup_knapsack_decoder, [1000.0, beyond])[1].all()
    assert _allowed(setup_knapsack_decoder, [beyond, beyond + 2000.0]).all()


def _allowed_by_scanning_the_chart(decoder: KnapsackBeamSearchDecoder, remaining_mass: torch.Tensor, tolerance_da: torch.Tensor) -> torch.Tensor:
    """Which residues have their chart column set anywhere in each window, read row by row."""
    chart = torch.from_numpy(decoder.knapsack.chart)
    top_row = chart.shape[0] - 1
    allowed = torch.zeros((remaining_mass.shape[0], chart.shape[1]), dtype=torch.bool)
    for i, (mass, delta) in enumerate(zip(remaining_mass.tolist(), tolerance_da.tolist(), strict=True)):
        lower = round((mass - delta) * decoder.mass_scale)
        upper = round((mass + delta) * decoder.mass_scale)
        if lower > top_row:
            allowed[i] = True
            continue
        allowed[i] = chart[min(max(lower, 0), top_row) : min(max(upper, 0), top_row) + 1].any(dim=0)
    return allowed


def test_filter_knapsack_matches_a_scan_of_the_chart(setup_knapsack_decoder: KnapsackBeamSearchDecoder) -> None:
    """The filter allows exactly the residues whose column is set somewhere in the window.

    The windows run from one chart row to several thousand, so the gap table is read once for
    some and many times for others. The masses include ones below zero and above the chart.
    """
    generator = torch.Generator().manual_seed(0)
    max_mass = setup_knapsack_decoder.knapsack.max_mass
    remaining_mass = torch.cat(
        [
            torch.rand(300, generator=generator, dtype=torch.float64) * (max_mass + 200.0) - 100.0,
            torch.tensor([0.0, -0.5, max_mass, max_mass + 0.01, 57.02146, 1000.0], dtype=torch.float64),
        ]
    )
    for ppm in (0.0, 5.0, 20.0, 100.0, 1000.0):
        tolerance_da = ppm * 1e-6 * remaining_mass.abs() + 1e-6
        allowed = setup_knapsack_decoder._filter_knapsack(
            remaining_mass=remaining_mass,
            tolerance_da=tolerance_da,
            tolerance_da_expanded=tolerance_da[:, None].expand(-1, setup_knapsack_decoder.vocab_size),
        )

        assert torch.equal(allowed, _allowed_by_scanning_the_chart(setup_knapsack_decoder, remaining_mass, tolerance_da)), f"{ppm} ppm"

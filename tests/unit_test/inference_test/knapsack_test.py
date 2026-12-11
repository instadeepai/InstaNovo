from unittest.mock import patch

import numpy as np
import pytest
import torch

from instanovo.constants import CARBON_MASS_DELTA
from instanovo.inference.knapsack import Knapsack
from tests.residue_masses import residue_masses

MASS_SCALE = 10000


def depth_first_chart(
    residue_masses: dict[str, float], residue_indices: dict[str, int], max_mass: float, mass_scale: int, max_isotope: int
) -> tuple[np.ndarray, np.ndarray]:
    """A depth-first search over the realisable masses, one mass at a time, as the slow reference.

    The seeds are each positive residue mass shifted by every negative residue mass (and 0) and by
    0 to `max_isotope` 13C spacings, kept when they lie in `[0, max_mass]`.
    """
    scaled_max_mass = round(max_mass * mass_scale)
    scaled = {r: round(m * mass_scale) for r, m in residue_masses.items() if abs(m) > 0}
    negative = [0.0] + [m for m in residue_masses.values() if m < 0]
    chart = np.full((scaled_max_mass + 1, max(residue_indices.values()) + 1), False)
    agenda, visited = [], set()
    for residue, mass in scaled.items():
        if mass < 0:
            chart[:, residue_indices[residue]] = True
            continue
        for negative_mass in negative:
            for isotope in range(max_isotope + 1):
                seed = mass + round((CARBON_MASS_DELTA * isotope + negative_mass) * mass_scale)
                if 0 <= seed <= scaled_max_mass:
                    agenda.append(seed)
                    chart[seed, residue_indices[residue]] = True
    while agenda:
        current = agenda.pop()
        if current in visited:
            continue
        for residue, mass in scaled.items():
            if mass < 0:
                continue
            if current + mass <= scaled_max_mass:
                agenda.append(current + mass)
                chart[current + mass, residue_indices[residue]] = True
        visited.add(current)
    return chart, np.array(sorted(visited), dtype=np.int64)


SPECIAL = {"[PAD]": 0.0, "[SOS]": 0.0, "[EOS]": 0.0}
VOCABULARIES = {
    "residues only": {**SPECIAL, **residue_masses("G", "A", "S", "P", "K")},
    # `[UNIMOD:1009]` is lighter than either negative N-terminal modification, so shifting it by
    # one gives a seed below zero.
    "negative masses and a negative seed": {
        **SPECIAL,
        **residue_masses("G", "A", "N", "[UNIMOD:1]", "[UNIMOD:1009]", "[UNIMOD:385]", "[UNIMOD:403]"),
    },
    # A residue 0.53 Da lighter than the negative mass: its seed is below zero without an isotope
    # shift and above it with one.
    "seeds either side of zero": {**SPECIAL, **residue_masses("G", "A", "[UNIMOD:385]"), "[+16.5]": 16.5},
}
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def build(residue_masses: dict[str, float], max_mass: float = 400.0, max_isotope: int = 1, device: str = "cpu") -> Knapsack:
    """Build the knapsack of a vocabulary whose chart columns follow its order."""
    return Knapsack.construct_knapsack(
        residue_masses=residue_masses,
        residue_indices={residue: index for index, residue in enumerate(residue_masses)},
        max_mass=max_mass,
        mass_scale=MASS_SCALE,
        max_isotope=max_isotope,
        device=device,
    )


def test_default_device_skips_a_gpu_without_kernels() -> None:
    """Without a device, the chart is built on the CPU when CUDA is available but the build can't run on the GPU."""
    residue_masses = VOCABULARIES["residues only"]
    with patch("torch.cuda.is_available", return_value=True), patch("instanovo.inference.knapsack.cuda_usable", return_value=False):
        knapsack = Knapsack.construct_knapsack(
            residue_masses=residue_masses,
            residue_indices={residue: index for index, residue in enumerate(residue_masses)},
            max_mass=400.0,
            mass_scale=MASS_SCALE,
            max_isotope=1,
        )
    assert np.array_equal(knapsack.chart, build(residue_masses).chart)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("max_isotope", [0, 1, 2])
@pytest.mark.parametrize("vocabulary", list(VOCABULARIES))
def test_construct_knapsack_matches_depth_first_search(vocabulary: str, max_isotope: int, device: str) -> None:
    """The closure builds the chart and the realisable masses the depth-first search builds."""
    residue_masses = VOCABULARIES[vocabulary]
    residue_indices = {residue: index for index, residue in enumerate(residue_masses)}
    expected_chart, expected_masses = depth_first_chart(residue_masses, residue_indices, 400.0, MASS_SCALE, max_isotope)

    knapsack = build(residue_masses, max_isotope=max_isotope, device=device)

    assert isinstance(knapsack.chart, np.ndarray)
    assert knapsack.chart.shape == expected_chart.shape
    assert np.array_equal(knapsack.chart, expected_chart)
    assert np.array_equal(knapsack.masses, expected_masses)
    assert knapsack.residues == [""] + list(residue_masses)


def test_construct_knapsack_matches_depth_first_search_below_the_heaviest_residue() -> None:
    """A residue heavier than `max_mass` adds no seed and no chart entry."""
    residue_masses = VOCABULARIES["residues only"]
    residue_indices = {residue: index for index, residue in enumerate(residue_masses)}
    expected_chart, expected_masses = depth_first_chart(residue_masses, residue_indices, 100.0, MASS_SCALE, 1)

    knapsack = build(residue_masses, max_mass=100.0)

    assert np.array_equal(knapsack.chart, expected_chart)
    assert np.array_equal(knapsack.masses, expected_masses)
    assert not knapsack.chart[:, residue_indices["K"]].any()


@pytest.mark.parametrize("max_isotope", [0, 1, 2])
def test_construct_knapsack_does_not_wrap_negative_seeds_to_the_top_of_the_chart(max_isotope: int) -> None:
    """A seed below zero marks nothing near `max_mass` and adds no negative realisable mass.

    `[UNIMOD:1009]` (12.0 Da) shifted by `[UNIMOD:385]` (-17.027 Da) is -5.0265 Da. Indexed from the
    end of the chart, that is the row for `max_mass - 5.0265` Da, where `[UNIMOD:1009]` would
    become a feasible first residue although `max_mass - 17.0265` Da is not realisable.
    """
    residue_masses = VOCABULARIES["negative masses and a negative seed"]
    residue_indices = {residue: index for index, residue in enumerate(residue_masses)}
    column = residue_indices["[UNIMOD:1009]"]
    negative_seeds = [
        round(12.0 * MASS_SCALE) + round((CARBON_MASS_DELTA * isotope + negative_mass) * MASS_SCALE)
        for negative_mass in (-17.026549, -15.010899)
        for isotope in range(max_isotope + 1)
    ]
    assert all(seed < 0 for seed in negative_seeds)
    expected_chart, _ = depth_first_chart(residue_masses, residue_indices, 400.0, MASS_SCALE, max_isotope)
    wrapped_rows = [len(expected_chart) + seed for seed in negative_seeds]
    assert not expected_chart[wrapped_rows, column].any(), "these rows are realisable without the wrap-around"

    knapsack = build(residue_masses, max_isotope=max_isotope)

    assert not knapsack.chart[wrapped_rows, column].any()
    assert knapsack.masses.min() >= 0
    assert knapsack.masses.max() <= 400 * MASS_SCALE


@pytest.mark.parametrize("isotope", [0, 1])
@pytest.mark.parametrize(
    "tokens",
    [
        ["N", "A", "G", "[UNIMOD:385]"],
        ["A", "A", "[UNIMOD:403]"],
        ["G", "[UNIMOD:385]"],
        ["N", "G", "[UNIMOD:1]"],
        ["A", "[UNIMOD:1009]"],
    ],
)
def test_construct_knapsack_keeps_paths_through_a_negative_mass(tokens: list[str], isotope: int) -> None:
    """Every step of a sequence ending in an N-terminal modification is allowed by the chart.

    The tokens are in decoding order. Before each token, the remaining mass is the mass of that
    token and every one after it, plus the isotope shift, the chart must allow that token there.
    A remaining mass below zero is read from row 0, as the decoder clamps it.
    """
    residue_masses = VOCABULARIES["negative masses and a negative seed"]
    residue_indices = {residue: index for index, residue in enumerate(residue_masses)}
    knapsack = build(residue_masses, max_isotope=1)

    *positive_tokens, last = tokens
    negative_mass = residue_masses[last] if residue_masses[last] < 0 else 0.0
    if negative_mass == 0.0:
        positive_tokens.append(last)
    # The scaled remaining mass, with the same rounding as the chart's seeds.
    remaining = sum(round(residue_masses[token] * MASS_SCALE) for token in positive_tokens) + round(
        (CARBON_MASS_DELTA * isotope + negative_mass) * MASS_SCALE
    )
    assert remaining in knapsack.masses
    for token in tokens:
        assert knapsack.chart[max(remaining, 0), residue_indices[token]], f"{token} not allowed at {remaining / MASS_SCALE} Da"
        if residue_masses[token] > 0:
            remaining -= round(residue_masses[token] * MASS_SCALE)

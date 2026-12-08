"""Regression tests for the fast beam-search decoders.

The fixture holds the first 24 spectra of ``debug_pad_eos_cases.mgf`` (nine-species
test spectra on which the beam-search fallback fired), decoded with a small
random-weight model. On this input the original decoders restart live beams with a
PAD and keep decoding them; the fast decoders must terminate them instead, return
the same result keys, and agree with the original decoders wherever the original
decoders did not restart a live beam.
"""

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from omegaconf import DictConfig

import instanovo
from instanovo.constants import CARBON_MASS_DELTA
from instanovo.inference import (
    BeamSearchDecoder,
    BeamSearchDecoderFast,
    Decoder,
    GreedyDecoder,
    Knapsack,
    KnapsackBeamSearchDecoder,
    KnapsackBeamSearchDecoderFast,
)
from instanovo.inference.interfaces import Decodable
from instanovo.transformer.data import TransformerDataProcessor
from instanovo.transformer.model import InstaNovo
from instanovo.transformer.predict import TransformerPredictor
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.residues import ResidueSet

BEAM_SIZE, MAX_LENGTH = 5, 40
# A short limit: with random weights no beam completes, so every record is written after the loop.
SHORT_MAX_LENGTH = 6
MASS_TOLERANCE = 5e-5  # the default of decode()
DECODER_KINDS = ["plain", "knapsack"]
# Seeds of the random-weight model. With ``SEED_RESTARTS`` the original decoders
# keep decoding after a PAD on part of the fixture spectra, with ``SEED_FEW_RESTARTS``
# on at most a few of them.
SEED_RESTARTS, SEED_FEW_RESTARTS = 3, 0
FIXTURE_MGF = Path(__file__).parent / "fixtures" / "pad_eos_cases_first24.mgf"


class TokenHistorySpy:
    """Records the token histories a decoder hands to the model.

    A row holding a token other than PAD after a PAD is a beam that was restarted
    with a PAD and then kept decoding; ``rows`` counts every row handed to the
    model, ``continued_rows`` these rows and ``residue_rows`` the ones among them
    that go on with a residue (not with an EOS). ``spectra`` holds the spectra with
    a continued row and is only meaningful for a decoder that scores every row of
    every spectrum.
    """

    def __init__(self, model: Decodable, pad_index: int, beam_size: int) -> None:
        self.model, self.pad_index, self.beam_size = model, pad_index, beam_size
        self.rows = 0
        self.continued_rows = 0
        self.residue_rows = 0
        self.spectra: set[int] = set()
        self.score_candidates = model.score_candidates
        model.score_candidates = self

    def stop(self) -> None:
        """Give the model its own ``score_candidates`` back."""
        self.model.score_candidates = self.score_candidates

    def __call__(self, sequences: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Count the rows handed to the model, then score them as the model does."""
        self.rows += sequences.shape[0]
        if sequences.shape[1] > 0:
            is_pad = sequences == self.pad_index
            first_pad = is_pad.to(torch.int64).argmax(dim=1, keepdim=True)
            after_pad = torch.arange(sequences.shape[1])[None, :] > first_pad
            not_pad = after_pad & ~is_pad
            continued = is_pad.any(dim=1) & not_pad.any(dim=1)
            with_residue = is_pad.any(dim=1) & (not_pad & (sequences != self.model.residue_set.EOS_INDEX)).any(dim=1)
            self.continued_rows += int(continued.sum())
            self.residue_rows += int(with_residue.sum())
            self.spectra.update((continued.nonzero().squeeze(-1) // self.beam_size).tolist())
        return self.score_candidates(sequences, *args, **kwargs)


def _build_model(residue_set: ResidueSet, seed: int) -> InstaNovo:
    torch.manual_seed(seed)
    return InstaNovo(
        residue_set,
        dim_model=32,
        n_head=4,
        dim_feedforward=64,
        encoder_layers=1,
        decoder_layers=1,
        dropout=0.0,
        max_charge=5,
        peak_embedding_dtype=torch.float32,
    ).eval()


def _all_true_knapsack(residue_set: ResidueSet) -> Knapsack:
    """A knapsack whose chart is all True, so that it never removes a residue."""
    n_masses, mass_scale = 40_001, 10
    return Knapsack(
        max_mass=4000.0,
        mass_scale=mass_scale,
        max_isotope=1,
        residues=list(residue_set.residue_to_index),
        residue_indices=residue_set.residue_to_index,
        masses=np.arange(n_masses, dtype=np.int64),
        chart=np.ones((n_masses, len(residue_set.residue_to_index)), dtype=bool),
    )


def _sparse_knapsack(residue_set: ResidueSet, seed: int) -> Knapsack:
    """A chart of 1,000,001 masses (100 Da at the default scale) with 1% of its cells set."""
    n_masses = 1_000_001
    generator = torch.Generator().manual_seed(seed)
    return Knapsack(
        max_mass=100.0,
        mass_scale=10_000,
        max_isotope=1,
        residues=list(residue_set.residue_to_index),
        residue_indices=residue_set.residue_to_index,
        masses=np.arange(n_masses, dtype=np.int64),
        chart=(torch.rand(n_masses, len(residue_set.residue_to_index), generator=generator) < 0.01).numpy(),
    )


def _make_decoders(kind: str, model: Decodable, residue_set: ResidueSet, compact_forward: bool = True) -> tuple[Decoder, Decoder]:
    """The original and the fast decoder of a kind, ``plain`` or ``knapsack``."""
    if kind == "knapsack":
        knapsack = _all_true_knapsack(residue_set)
        return KnapsackBeamSearchDecoder(model, knapsack, float_dtype=torch.float64), KnapsackBeamSearchDecoderFast(
            model, knapsack, float_dtype=torch.float64, compact_forward=compact_forward
        )
    return BeamSearchDecoder(model, float_dtype=torch.float64), BeamSearchDecoderFast(
        model, float_dtype=torch.float64, compact_forward=compact_forward
    )


def _decode(decoder: Decoder, batch: dict[str, torch.Tensor], return_beam: bool = True, max_length: int = MAX_LENGTH) -> dict[str, Any]:
    with torch.no_grad():
        result: dict[str, Any] = decoder.decode(
            spectra=batch["spectra"], precursors=batch["precursors"], beam_size=BEAM_SIZE, max_length=max_length, return_beam=return_beam
        )
    return result


def _beam_pool(result: dict[str, Any], spectrum: int) -> list[tuple[Any, Any, Any]]:
    return [
        (
            result[f"predictions_beam_{k}"][spectrum],
            result[f"predictions_log_probability_beam_{k}"][spectrum],
            result[f"predictions_token_log_probabilities_beam_{k}"][spectrum],
        )
        for k in range(BEAM_SIZE)
    ]


def _spectra_kept_decoding_after_pad(decoder: Decoder, model: Decodable, residue_set: ResidueSet, batch: dict[str, torch.Tensor]) -> set[int]:
    """Spectra on which a decoder that scores every row hands the model a row that goes on after a PAD."""
    spy = TokenHistorySpy(model, residue_set.PAD_INDEX, BEAM_SIZE)
    try:
        _decode(decoder, batch)
    finally:
        spy.stop()
    return spy.spectra


def _captured_history(
    decoder: BeamSearchDecoderFast, batch: dict[str, torch.Tensor], max_length: int = MAX_LENGTH
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """Decode once and return the history tensors the fast decoder selected its beams from, with the selected beams."""
    captured: dict[str, Any] = {}
    select = decoder._get_top_n_beams

    def selecting(**kwargs: Any) -> list[list[dict[str, Any]]]:
        beams: list[list[dict[str, Any]]] = select(**kwargs)
        captured.update(kwargs, beams=beams)
        return beams

    decoder._get_top_n_beams = selecting  # type: ignore[method-assign]
    _decode(decoder, batch, max_length=max_length)
    return captured, captured.pop("beams")


@pytest.fixture(scope="module")
def default_residue_set() -> ResidueSet:
    """The residue set of the default configuration."""
    residues_path = Path(instanovo.__file__).parent / "configs" / "residues" / "default.yaml"
    return ResidueSet(yaml.safe_load(residues_path.open())["residues"])


@pytest.fixture(scope="module")
def pad_eos_batch(default_residue_set: ResidueSet) -> dict[str, torch.Tensor]:
    """The spectra of the fixture, processed and collated into one batch."""
    processor = TransformerDataProcessor(
        default_residue_set,
        n_peaks=200,
        min_mz=50.0,
        max_mz=2500.0,
        min_intensity=0.01,
        remove_precursor_tol=2.0,
        return_str=False,
        use_spectrum_utils=False,
        annotated=False,
    )
    sdf = SpectrumDataFrame.load(str(FIXTURE_MGF), lazy=False, is_annotated=False, shuffle=False)
    dataset = processor.process_dataset(sdf.to_dataset(in_memory=True))
    batch: dict[str, torch.Tensor] = processor.collate_fn([dataset[i] for i in range(len(dataset))])
    return batch


@pytest.mark.parametrize("kind", DECODER_KINDS)
@pytest.mark.parametrize("return_beam", [False, True])
def test_fast_decoder_keeps_signature_and_result_keys(
    kind: str, return_beam: bool, pad_eos_batch: dict[str, torch.Tensor], default_residue_set: ResidueSet
) -> None:
    """decode() keeps its signature and its result keys."""
    model = _build_model(default_residue_set, SEED_RESTARTS)
    original, fast = _make_decoders(kind, model, default_residue_set)

    assert inspect.signature(fast.decode) == inspect.signature(original.decode)
    assert set(_decode(fast, pad_eos_batch, return_beam)) == set(_decode(original, pad_eos_batch, return_beam))


@pytest.mark.parametrize("seed", [SEED_RESTARTS, SEED_FEW_RESTARTS])
@pytest.mark.parametrize("kind", DECODER_KINDS)
def test_fast_decoder_terminates_beams_without_continuation(
    seed: int, kind: str, pad_eos_batch: dict[str, torch.Tensor], default_residue_set: ResidueSet
) -> None:
    """A beam with no legal continuation is terminated, not restarted with a PAD.

    The row itself is still scored while its spectrum goes on, because the EOS it is
    offered can take a beam slot; the row it produces is dead too and is never
    written (the next test). No row is ever extended with a residue after a PAD.
    """
    model = _build_model(default_residue_set, seed)
    original, fast = _make_decoders(kind, model, default_residue_set)

    # The fixture has to exercise the fallback, otherwise this test proves nothing.
    assert _spectra_kept_decoding_after_pad(original, model, default_residue_set, pad_eos_batch)

    spy = TokenHistorySpy(model, default_residue_set.PAD_INDEX, BEAM_SIZE)
    try:
        _decode(fast, pad_eos_batch)
    finally:
        spy.stop()
    assert spy.residue_rows == 0


@pytest.mark.parametrize("seed", [SEED_RESTARTS, SEED_FEW_RESTARTS])
@pytest.mark.parametrize("kind", DECODER_KINDS)
def test_fast_decoder_writes_consistent_records(
    seed: int, kind: str, pad_eos_batch: dict[str, torch.Tensor], default_residue_set: ResidueSet
) -> None:
    """No record has a PAD in its token history, a mass-fit flag that contradicts its mass error, or a duplicate in a beam pool."""
    model = _build_model(default_residue_set, seed)
    _, fast = _make_decoders(kind, model, default_residue_set)
    history, beams = _captured_history(fast, pad_eos_batch, max_length=SHORT_MAX_LENGTH)

    tokens, mask = history["history_tokens"], history["history_mask"]
    _, _, max_steps, max_length = tokens.shape
    is_written_position = torch.arange(max_length)[None, None, None, :] <= torch.arange(max_steps)[None, None, :, None]
    pad_in_history = ((tokens == default_residue_set.PAD_INDEX) & is_written_position).any(dim=-1) & mask
    assert not pad_in_history.any()

    # The short length limit has to leave beams unfinished, so that the records are
    # written after the decoding loop and not only by the deferred write inside it.
    assert mask[:, :, SHORT_MAX_LENGTH - 1].any()

    # The mass-fit flag of every record agrees with the mass error of that record, up to one
    # C13 isotope. The original decoder takes the flag of whichever row occupied the slot
    # before the last top-k reordering for the records it writes after the loop.
    delta = MASS_TOLERANCE * pad_eos_batch["precursors"][:, 0][:, None, None]
    mass_error = history["history_mass_errors"]

    def within_tolerance(error: torch.Tensor) -> torch.Tensor:
        return (error.abs() < delta) | ((error - CARBON_MASS_DELTA).abs() < delta)

    assert torch.equal(within_tolerance(mass_error) & mask, history["history_fits"] & mask)

    for spectrum, spectrum_beams in enumerate(beams):
        sequences = ["".join(beam["predictions"]) for beam in spectrum_beams if beam["predictions"]]
        assert len(set(sequences)) == len(sequences)
        delta = MASS_TOLERANCE * pad_eos_batch["precursors"][spectrum, 0]
        for beam in spectrum_beams:
            if beam["predictions"]:
                error = beam["mass_error"]
                is_within = abs(error) < delta or abs(error - CARBON_MASS_DELTA) < delta
                assert bool(beam["meets_precursor"]) == is_within, beam


@pytest.mark.parametrize("seed", [SEED_RESTARTS, SEED_FEW_RESTARTS])
@pytest.mark.parametrize("kind", DECODER_KINDS)
def test_fast_decoder_matches_original_where_no_beam_was_restarted(
    seed: int, kind: str, pad_eos_batch: dict[str, torch.Tensor], default_residue_set: ResidueSet
) -> None:
    """The beam pools of both decoders agree on every spectrum where the original one restarted no live beam."""
    model = _build_model(default_residue_set, seed)
    original, fast = _make_decoders(kind, model, default_residue_set)

    restarted = _spectra_kept_decoding_after_pad(original, model, default_residue_set, pad_eos_batch)
    result_original, result_fast = _decode(original, pad_eos_batch), _decode(fast, pad_eos_batch)
    compared = [s for s in range(len(result_original["predictions"])) if s not in restarted]
    assert compared

    for spectrum in compared:
        pool_original, pool_fast = _beam_pool(result_original, spectrum), _beam_pool(result_fast, spectrum)
        assert [x[0] for x in pool_fast] == [x[0] for x in pool_original]
        for (_, log_prob_original, _), (_, log_prob_fast, _) in zip(pool_original, pool_fast, strict=False):
            assert log_prob_fast == pytest.approx(log_prob_original, abs=1e-5)


@pytest.mark.parametrize("seed", [SEED_RESTARTS, SEED_FEW_RESTARTS])
@pytest.mark.parametrize("kind", DECODER_KINDS)
def test_fast_decoder_full_width_matches_original_exactly_where_no_beam_was_restarted(
    seed: int, kind: str, pad_eos_batch: dict[str, torch.Tensor], default_residue_set: ResidueSet
) -> None:
    """With ``compact_forward=False`` the forward pass sees the same rows as the original at every step.

    So the beams of a spectrum on which the original restarted no live beam are the original ones,
    log probabilities included.
    """
    model = _build_model(default_residue_set, seed)
    original, fast = _make_decoders(kind, model, default_residue_set, compact_forward=False)

    restarted = _spectra_kept_decoding_after_pad(original, model, default_residue_set, pad_eos_batch)
    result_original, result_fast = _decode(original, pad_eos_batch), _decode(fast, pad_eos_batch)
    compared = [s for s in range(len(result_original["predictions"])) if s not in restarted]
    assert compared

    for spectrum in compared:
        assert _beam_pool(result_fast, spectrum) == _beam_pool(result_original, spectrum)


@pytest.mark.parametrize("kind", DECODER_KINDS)
def test_fast_decoder_is_deterministic(kind: str, pad_eos_batch: dict[str, torch.Tensor], default_residue_set: ResidueSet) -> None:
    """Two decode calls give the same result."""
    model = _build_model(default_residue_set, SEED_RESTARTS)
    _, fast = _make_decoders(kind, model, default_residue_set)

    assert _decode(fast, pad_eos_batch) == _decode(fast, pad_eos_batch)


@pytest.mark.parametrize("kind", DECODER_KINDS)
def test_fast_decoder_scores_fewer_rows(kind: str, pad_eos_batch: dict[str, torch.Tensor], default_residue_set: ResidueSet) -> None:
    """Completed and dead beams are not scored at every step any more."""
    model = _build_model(default_residue_set, SEED_RESTARTS)
    original, fast = _make_decoders(kind, model, default_residue_set)

    spy_original = TokenHistorySpy(model, default_residue_set.PAD_INDEX, BEAM_SIZE)
    try:
        _decode(original, pad_eos_batch)
    finally:
        spy_original.stop()
    spy_fast = TokenHistorySpy(model, default_residue_set.PAD_INDEX, BEAM_SIZE)
    try:
        _decode(fast, pad_eos_batch)
    finally:
        spy_fast.stop()
    assert spy_fast.rows < spy_original.rows


@pytest.mark.parametrize("seed", [0, 1])
def test_knapsack_filter_reads_the_same_masses_as_the_original(seed: int, default_residue_set: ResidueSet) -> None:
    """Call after call, the fast knapsack filter reads the same chart masses as the original one.

    The original decoder reads, for every row, as many chart masses as the widest interval of the
    step; the fast decoder bounds the number of columns once per decode. The intervals widen
    after the first step when the batch holds precursors beyond the largest mass of the chart,
    so the scenario needs such precursors.
    """
    knapsack = _sparse_knapsack(default_residue_set, seed)
    model = _build_model(default_residue_set, SEED_FEW_RESTARTS)
    original = KnapsackBeamSearchDecoder(model, knapsack, float_dtype=torch.float64)
    fast = KnapsackBeamSearchDecoderFast(model, knapsack, float_dtype=torch.float64)
    fast._max_span = None

    # Light rows stay below the largest mass of the chart; heavy rows start beyond it and come back.
    generator = torch.Generator().manual_seed(seed)
    light_masses = torch.rand(12, generator=generator, dtype=torch.float64) * 80 + 10
    heavy_masses = torch.rand(4, generator=generator, dtype=torch.float64) * 5 + 100.5
    mass_target_delta = torch.cat([torch.full((12,), 5e-4, dtype=torch.float64), torch.full((4,), 9e-4, dtype=torch.float64)])
    mass_target_expanded = mass_target_delta[:, None].expand(16, len(default_residue_set))
    widths = []
    for heavy_offset in (0.0, 6.0):
        remaining_mass = torch.cat([light_masses, heavy_masses - heavy_offset])
        lower = ((remaining_mass - mass_target_delta) * knapsack.mass_scale).round().long().clamp(min=0)
        upper = ((remaining_mass + mass_target_delta) * knapsack.mass_scale).round().long().clamp(min=0, max=1_000_000)
        widths.append(int((upper - lower + 1).max()))
        expected = original._filter_knapsack(remaining_mass, mass_target_delta, mass_target_expanded)
        assert torch.equal(fast._filter_knapsack(remaining_mass, mass_target_delta, mass_target_expanded), expected)

    # The intervals have to widen after the first step, otherwise the bound was never exercised.
    assert widths[0] < widths[-1] <= fast._max_span
    assert expected.any() and not expected.all()


@pytest.mark.parametrize("use_fast", [False, True])
def test_setup_decoder_selects_the_fast_decoders(use_fast: bool, tmp_path: Path, default_residue_set: ResidueSet) -> None:
    """``setup_decoder`` builds the fast decoders only when the key is set."""
    model = _build_model(default_residue_set, SEED_RESTARTS)
    knapsack_dir = tmp_path / "knapsack"
    _all_true_knapsack(default_residue_set).save(str(knapsack_dir))

    def setup_decoder(**config: Any) -> Decoder:
        predictor = TransformerPredictor.__new__(TransformerPredictor)
        predictor.model = model
        predictor.num_beams = config.get("num_beams", 1)
        predictor.config = DictConfig(config)
        return predictor.setup_decoder()

    knapsack_decoder = KnapsackBeamSearchDecoderFast if use_fast else KnapsackBeamSearchDecoder
    beam_decoder = BeamSearchDecoderFast if use_fast else BeamSearchDecoder
    knapsack_case = {"num_beams": BEAM_SIZE, "use_knapsack": True, "knapsack_path": str(knapsack_dir), "use_fast_beam_search": use_fast}
    assert isinstance(setup_decoder(**knapsack_case), knapsack_decoder)
    assert isinstance(setup_decoder(num_beams=BEAM_SIZE, use_fast_beam_search=use_fast), beam_decoder)
    assert isinstance(setup_decoder(num_beams=1, use_fast_beam_search=use_fast), GreedyDecoder)

    # The fast decoders score every row at every step on request, through the loaded knapsack and
    # through the plain beam search. (Building the knapsack in-process is the same call with the
    # same options; it is left out because it builds the full chart.)
    if use_fast:
        full_width = {"fast_beam_search_compact_forward": False}
        assert setup_decoder(**knapsack_case).compact_forward
        assert not setup_decoder(**knapsack_case, **full_width).compact_forward
        assert not setup_decoder(num_beams=BEAM_SIZE, use_fast_beam_search=use_fast, **full_width).compact_forward


def test_knapsack_fast_decoder_from_file(tmp_path: Path, default_residue_set: ResidueSet) -> None:
    """``from_file`` loads a saved knapsack."""
    model = _build_model(default_residue_set, SEED_RESTARTS)
    knapsack_dir = tmp_path / "knapsack"
    _all_true_knapsack(default_residue_set).save(str(knapsack_dir))

    decoder = KnapsackBeamSearchDecoderFast.from_file(model, str(knapsack_dir), float_dtype=torch.float64)

    assert decoder.mass_scale == 10
    assert torch.equal(decoder.chart, torch.ones_like(decoder.chart))

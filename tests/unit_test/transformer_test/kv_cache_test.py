from __future__ import annotations

import copy
from typing import Any

import pytest
import torch

from instanovo.constants import H2O_MASS, PROTON_MASS_AMU
from instanovo.inference.beam_search import BeamSearchDecoder
from instanovo.inference.greedy_search import GreedyDecoder
from instanovo.inference.knapsack_beam_search import KnapsackBeamSearchDecoder
from instanovo.transformer.kv_cache import DecoderCache
from instanovo.transformer.model import InstaNovo
from instanovo.utils.residues import ResidueSet
from tests.residue_masses import residue_masses

RESIDUES = residue_masses("G", "A", "S", "P", "V", "T", "L", "N")


def _model(norm_first: bool = False) -> InstaNovo:
    torch.manual_seed(0)
    model = InstaNovo(
        residue_set=ResidueSet(RESIDUES),
        dim_model=32,
        n_head=4,
        dim_feedforward=64,
        encoder_layers=2,
        decoder_layers=3,
        dropout=0.0,
        max_charge=3,
        peak_embedding_dtype=torch.float32,
    )
    for layer in model.decoder.layers:
        layer.norm_first = norm_first
    model.eval()
    return model


def _spectra(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``n`` spectra of 3 to 6 peaks, zero-padded to 6, and their precursors."""
    generator = torch.Generator().manual_seed(1)
    spectra = torch.zeros(n, 6, 2)
    for i in range(n):
        peaks = 3 + i % 4
        spectra[i, :peaks, 0] = torch.sort(torch.rand(peaks, generator=generator) * 900 + 100).values
        spectra[i, :peaks, 1] = torch.rand(peaks, generator=generator)
    precursors = torch.tensor([[500.0 + 37 * i, 2.0, 251.0 + 18.5 * i] for i in range(n)])
    return spectra, precursors


@pytest.mark.parametrize("norm_first", [False, True])
def test_score_next_matches_score_candidates_at_every_step(norm_first: bool) -> None:
    """Scoring from the cache gives the full decoder's log probabilities, padding tokens included."""
    model = _model(norm_first)
    spectra, precursors = _spectra(3)
    group_size = 2
    pad = model.residue_set.PAD_INDEX
    sequences = torch.tensor(
        [
            [3, 4, 5, 6, 7, 2],
            [5, 5, 3, pad, pad, pad],
            [7, 6, 2, pad, pad, pad],
            [4, 3, 8, 9, 10, 3],
            [10, 2, pad, pad, pad, pad],
            [6, 7, 8, 9, 3, 4],
        ]
    )

    with torch.no_grad():
        (encoding, mask), _ = model.init(spectra, precursors)
        cache = model.init_decoder_cache(encoding, mask, group_size=group_size)
        assert cache is not None
        expanded = (precursors.repeat_interleave(group_size, 0), encoding.repeat_interleave(group_size, 0), mask.repeat_interleave(group_size, 0))
        for step in range(sequences.shape[1] + 1):
            prefix = sequences[:, :step]
            expected = model.score_candidates(prefix, *expanded)
            assert torch.allclose(model.score_next(prefix, cache), expected, atol=1e-5), f"step {step}"


def test_reordered_cache_follows_its_beams() -> None:
    """After a beam selection, each row continues the cached tokens of the beam it copied."""
    model = _model()
    spectra, precursors = _spectra(2)
    sequences = torch.tensor([[3, 4, 5, 6], [5, 5, 3, 7], [7, 6, 2, 0], [4, 3, 8, 9]])
    # Row 0 copies row 1, row 1 keeps itself, and the second spectrum's rows swap.
    reorder = torch.tensor([1, 1, 3, 2])

    with torch.no_grad():
        (encoding, mask), _ = model.init(spectra, precursors)
        cache = model.init_decoder_cache(encoding, mask, group_size=2)
        assert cache is not None
        for step in range(3):
            model.score_next(sequences[:, :step], cache)
        cache.reorder(reorder)
        sequences = sequences[reorder]

        expanded = (precursors.repeat_interleave(2, 0), encoding.repeat_interleave(2, 0), mask.repeat_interleave(2, 0))
        expected = model.score_candidates(sequences[:, :3], *expanded)
        assert torch.allclose(model.score_next(sequences[:, :3], cache), expected, atol=1e-5)


def test_selected_cache_scores_the_kept_spectra() -> None:
    """After `select`, the cache scores the kept spectra's rows as a cache of only those spectra would."""
    model = _model()
    spectra, precursors = _spectra(3)
    sequences = torch.tensor([[3, 4, 5], [5, 5, 3], [7, 6, 2], [4, 3, 8], [6, 7, 8], [9, 3, 4]])
    kept = torch.tensor([0, 2])
    kept_rows = torch.tensor([0, 1, 4, 5])

    with torch.no_grad():
        (encoding, mask), _ = model.init(spectra, precursors)
        cache = model.init_decoder_cache(encoding, mask, group_size=2)
        assert cache is not None
        for step in range(2):
            model.score_next(sequences[:, :step], cache)
        cache.select(kept)
        # The second spectrum kept is now spectrum 1 of the cache, so its rows can still swap.
        cache.reorder(torch.tensor([0, 1, 3, 2]))
        kept_sequences = sequences[kept_rows][torch.tensor([0, 1, 3, 2])]

        expanded = (
            precursors[kept].repeat_interleave(2, 0),
            encoding[kept].repeat_interleave(2, 0),
            mask[kept].repeat_interleave(2, 0),
        )
        expected = model.score_candidates(kept_sequences[:, :2], *expanded)
        assert torch.allclose(model.score_next(kept_sequences[:, :2], cache), expected, atol=1e-5)


def test_cache_refuses_to_move_a_row_to_another_spectrum() -> None:
    """Cross-attention keys belong to one spectrum, so a row can't take another spectrum's tokens."""
    model = _model()
    spectra, precursors = _spectra(2)
    with torch.no_grad():
        (encoding, mask), _ = model.init(spectra, precursors)
        cache = model.init_decoder_cache(encoding, mask, group_size=2)
    assert cache is not None
    with pytest.raises(ValueError, match="same spectrum"):
        cache.reorder(torch.tensor([2, 1, 0, 3]))


def test_score_next_checks_the_cache_length() -> None:
    """Sequences that don't line up with the cache are refused, rather than scored at the wrong position."""
    model = _model()
    spectra, precursors = _spectra(1)
    with torch.no_grad():
        (encoding, mask), _ = model.init(spectra, precursors)
        cache = model.init_decoder_cache(encoding, mask)
        assert cache is not None
        with pytest.raises(ValueError, match="holds 0 tokens"):
            model.score_next(torch.tensor([[3, 4]]), cache)


def test_flash_attention_models_have_no_cache() -> None:
    """The flash-attention decoder takes no masks, so it gets no cache and decoders fall back to full scoring."""
    model = _model()
    model.use_flash_attention = True
    assert model.init_decoder_cache(torch.zeros(1, 4, 32), torch.zeros(1, 4, dtype=torch.bool)) is None


def _decode_both(decoder_class: Any, model: Any, *args: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    spectra, precursors = kwargs.pop("inputs")
    results = []
    for use_kv_cache in (False, True):
        decoder = decoder_class(model, *args, use_kv_cache=use_kv_cache)
        results.append(decoder.decode(spectra=spectra, precursors=precursors, **kwargs))
    return results[0], results[1]


def _assert_same_results(full: dict[str, Any], cached: dict[str, Any]) -> None:
    assert full.keys() == cached.keys()
    for key in full:
        if "log_probabilit" in key:
            for a, b in zip(full[key], cached[key], strict=True):
                assert a == pytest.approx(b, abs=1e-4), key
        else:
            assert full[key] == cached[key], key


def _test_inputs(model: Any) -> tuple[torch.Tensor, torch.Tensor]:
    device = next(model.parameters()).device
    spectra = torch.tensor(
        [
            [[104.2779, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            [[31.2, 0.6], [52.1, 1.0], [70.0, 0.3], [0.0, 0.0], [0.0, 0.0]],
            [[20.75, 1.0], [36.43, 0.8], [57.18, 0.5], [75.43, 0.4], [90.0, 0.2]],
        ],
        device=device,
    )
    precursors = torch.tensor([[121.5206, 2.0, 61.7676], [80.0, 1.0, 81.0073], [101.0, 2.0, 51.5073]], device=device)
    return spectra, precursors


def _on_the_cpu(model: InstaNovo) -> InstaNovo:
    """A copy of the model on the CPU.

    On MPS, decoding with and without the cache gives different predictions, which is not yet explained.
    On the CPU and CUDA the two agree, so these tests check the cache on the CPU.
    """
    return copy.deepcopy(model).cpu()


def test_greedy_decoding_is_unchanged_by_the_cache(instanovo_model: tuple[Any, Any]) -> None:
    """Greedy search predicts the same peptides, with the same scores, from the cache."""
    model = _on_the_cpu(instanovo_model[0])
    full, cached = _decode_both(GreedyDecoder, model, inputs=_test_inputs(model), beam_size=1, max_length=6)
    _assert_same_results(full, cached)


def test_beam_decoding_is_unchanged_by_the_cache(instanovo_model: tuple[Any, Any]) -> None:
    """Beam search returns the same beams, with the same scores, from the cache."""
    model = _on_the_cpu(instanovo_model[0])
    full, cached = _decode_both(BeamSearchDecoder, model, inputs=_test_inputs(model), beam_size=4, max_length=6, return_beam=True)
    _assert_same_results(full, cached)


def test_knapsack_beam_decoding_is_unchanged_by_the_cache(
    instanovo_model: tuple[Any, Any],
    setup_knapsack_decoder: KnapsackBeamSearchDecoder,
) -> None:
    """Knapsack beam search returns the same beams, with the same scores, from the cache."""
    model = _on_the_cpu(instanovo_model[0])
    knapsack = setup_knapsack_decoder.knapsack
    full, cached = _decode_both(KnapsackBeamSearchDecoder, model, knapsack, inputs=_test_inputs(model), beam_size=4, max_length=6, return_beam=True)
    _assert_same_results(full, cached)


@pytest.mark.parametrize("decoder_class", [GreedyDecoder, BeamSearchDecoder])
def test_decoding_drops_finished_spectra_from_the_cache(decoder_class: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Spectra that finish early leave the cache, and the predictions stay those of full scoring."""
    model = _model()
    spectra, precursors = _spectra(6)
    # Only a single G fits the first spectrum's precursor, so it ends on the second step.
    glycine_peptide = RESIDUES["G"] + H2O_MASS
    precursors[0] = torch.tensor([glycine_peptide, 1.0, glycine_peptide + PROTON_MASS_AMU])
    selected: list[int] = []
    select = DecoderCache.select

    def counting_select(self: DecoderCache, kept: torch.Tensor) -> None:
        selected.append(kept.numel())
        select(self, kept)

    monkeypatch.setattr(DecoderCache, "select", counting_select)
    full, cached = _decode_both(decoder_class, model, inputs=(spectra, precursors), beam_size=3, max_length=12, return_beam=True)

    assert selected, "no spectrum finished before the others, so the test does not exercise `select`"
    _assert_same_results(full, cached)

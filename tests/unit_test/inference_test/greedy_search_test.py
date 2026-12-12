from __future__ import annotations

from typing import Any

import pytest
import torch

from instanovo.constants import H2O_MASS, MASS_SCALE, PROTON_MASS_AMU
from instanovo.inference.greedy_search import GreedyDecoder
from instanovo.utils.device_handler import check_device
from instanovo.utils.residues import ResidueSet


def test_greedy_decoder(instanovo_model: tuple[Any, Any]) -> None:
    """Test greedy decoder initialisation."""
    model, _ = instanovo_model
    gd = GreedyDecoder(model, mass_scale=MASS_SCALE)

    assert gd.mass_scale == MASS_SCALE
    assert gd.vocab_size == 8
    assert torch.allclose(
        gd.residue_masses,
        torch.tensor(
            [0.0000, 0.0000, 0.0000, 10.5000, 20.7500, 15.6800, 18.2500, 12.3300],
            dtype=torch.float64,
        ),
    )


def test_decode(instanovo_model: tuple[Any, Any]) -> None:
    """Test greedy decoder decode function."""
    device = check_device()
    model, _ = instanovo_model
    model = model.to(device)
    gd = GreedyDecoder(model, mass_scale=MASS_SCALE, float_dtype=torch.float32 if device == "mps" else torch.float64)

    spectra = torch.tensor(
        [
            [
                [104.2779, 1.0000],
                [0.0000, 0.0000],
                [0.0000, 0.0000],
                [0.0000, 0.0000],
                [0.0000, 0.0000],
            ],
        ],
        device=device,
    )
    precursors = torch.tensor(
        [
            [121.5206, 2.0000, 61.7676],
        ],
        device=device,
    )

    result: dict[str, Any] = gd.decode(spectra, precursors, beam_size=5, max_length=6)

    if device == "mps":
        # MPS can change the ordering of near-equal logits, so test the decoder
        # contract without pinning an accelerator-specific beam ordering.
        assert len(result["predictions"][0]) == 6
        assert set(result["predictions"][0]).issubset({"A", "B", "C", "D", "E"})
        assert result["prediction_log_probability"][0] < 0
        assert len(result["prediction_token_log_probabilities"][0]) == 6
        return

    assert result["predictions"][0] == ["C", "B", "E", "D", "D", "D"]
    assert result["prediction_log_probability"][0] == pytest.approx(-4.22208309173584, rel=1e-1)
    assert result["prediction_token_log_probabilities"][0] == pytest.approx(
        [
            -0.006113164126873016,
            -0.6898691058158875,
            -1.1169137954711914,
            -0.9948660135269165,
            -0.7691261768341064,
            -0.645194947719574,
        ],
        rel=1e-1,
    )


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


def test_greedy_decoder_terminal_residues(n_terminal_biased_model: Any) -> None:
    """Every vocabulary token without an amino acid, the composite included, is N-terminal."""
    residue_set = n_terminal_biased_model.residue_set
    gd = GreedyDecoder(n_terminal_biased_model)

    terminal = {residue_set.index_to_residue[int(i)] for i in gd.terminal_residue_indices}
    assert {"[UNIMOD:1]", "[UNIMOD:5]", "[UNIMOD:385]", "[UNIMOD:5][UNIMOD:385]"} <= terminal
    assert terminal == {r for r in residue_set.residue_masses if ResidueSet.is_standalone_modification(r)}
    assert "K[UNIMOD:5]" not in terminal


def test_greedy_decode_n_terminal_composite(n_terminal_biased_model: Any) -> None:
    """The composite token is decoded once, at the N-terminus, and only where it closes the mass."""
    spectra, precursors = _n_terminal_inputs(n_terminal_biased_model.residue_set)
    gd = GreedyDecoder(n_terminal_biased_model)

    result = gd.decode(spectra, precursors, beam_size=1, max_length=10)

    assert result["predictions"][0] == _N_TERMINAL_TARGET
    assert len(result["prediction_token_log_probabilities"][0]) == len(_N_TERMINAL_TARGET)


def test_greedy_decode_keeps_n_terminal_tokens_at_the_n_terminus(n_terminal_biased_model: Any) -> None:
    """The stub scores an N-terminal token highest at every step, yet it is decoded only at the N-terminus."""
    residue_set = n_terminal_biased_model.residue_set
    spectra, precursors = _n_terminal_inputs(residue_set)

    # The head's weights are zero, so its bias is the logits at every step.
    top = residue_set.vocab[int(n_terminal_biased_model.head.bias.argmax())]
    assert ResidueSet.is_standalone_modification(top), top

    tokens = GreedyDecoder(n_terminal_biased_model).decode(spectra, precursors, beam_size=1, max_length=10)["predictions"][0]
    assert _n_terminal_tokens_lead(tokens), tokens


def _pad_biased_model() -> Any:
    """A tiny InstaNovo with A as its only residue, whose fixed logits prefer PAD over A."""
    from instanovo.transformer.model import InstaNovo

    residue_set = ResidueSet({"A": 71.037114})
    torch.manual_seed(0)
    model = InstaNovo(
        residue_set=residue_set,
        dim_model=16,
        n_head=2,
        dim_feedforward=16,
        encoder_layers=1,
        decoder_layers=1,
        dropout=0.0,
        peak_embedding_dtype=torch.float32,
    )
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
        model.head.bias[residue_set.PAD_INDEX] = 10.0
        model.head.bias[residue_set.residue_to_index["A"]] = 5.0
    model.eval()
    return model


def _precursor(mass: float) -> torch.Tensor:
    """One singly charged precursor of `mass`, as [mass, charge, m/z]."""
    return torch.tensor([[mass, 1.0, mass + PROTON_MASS_AMU]])


def test_greedy_decode_never_picks_padding() -> None:
    """PAD scores highest, but the residue that fits the precursor is chosen and scored."""
    model = _pad_biased_model()
    out = GreedyDecoder(model).decode(
        spectra=torch.ones((1, 3, 2)),
        precursors=_precursor(71.037114 + H2O_MASS),
        max_length=3,
        max_isotope=0,
        precursor_tolerance_ppm=20,
    )
    assert out["predictions"] == [["A"]]
    assert out["prediction_log_probability"][0] > -float("inf")
    assert len(out["prediction_token_log_probabilities"][0]) == 1


def test_greedy_decode_ends_where_no_residue_fits() -> None:
    """Where no residue fits the precursor any more, the sequence ends with EOS, not a run of PAD.

    Here no residue fits from the start, so the prediction is empty and its score is EOS's alone.
    """
    model = _pad_biased_model()
    out = GreedyDecoder(model).decode(
        spectra=torch.ones((1, 3, 2)),
        precursors=_precursor(30.0 + H2O_MASS),
        max_length=3,
        max_isotope=0,
        precursor_tolerance_ppm=20,
    )
    assert out["predictions"] == [[]]
    log_probabilities = torch.log_softmax(model.head.bias.detach(), dim=-1)
    assert out["prediction_log_probability"][0] == pytest.approx(log_probabilities[model.residue_set.EOS_INDEX].item(), abs=1e-4)

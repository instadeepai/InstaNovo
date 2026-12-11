from __future__ import annotations

import copy
from typing import Any, Literal

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf, open_dict

from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus
from instanovo.diffusion.predict import CombinedPredictor, DiffusionPredictor
from instanovo.inference.beam_search import BeamSearchDecoder
from instanovo.inference.diffusion import DiffusionDecoder
from instanovo.utils.device_handler import check_device


def _first_real_residue(model: InstaNovoPlus) -> str:
    """Pick a residue genuinely in the vocabulary, so suppressing it must resolve to an index."""
    return str(next(r for r in model.residue_set.vocab if r not in model.residue_set.special_tokens))


def test_diffusion_decoder_resolves_suppressed_residues(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
) -> None:
    """`DiffusionDecoder` must accept a suppression list and resolve it against its own vocabulary."""
    model, _, _ = instanovoplus_model
    residue = _first_real_residue(model)

    decoder = DiffusionDecoder(model=model, suppressed_residues=[residue])

    assert decoder.suppressed_residue_indices.tolist() == [model.residue_set.vocab.index(residue)]


def test_diffusion_decoder_defaults_to_no_suppression(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
) -> None:
    """Omitting the argument must suppress nothing, so existing behaviour is unchanged."""
    model, _, _ = instanovoplus_model

    decoder = DiffusionDecoder(model=model)

    assert decoder.suppressed_residue_indices.numel() == 0


def test_diffusion_decoder_does_not_consume_the_caller_list(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
) -> None:
    """Resolution must not empty the caller's list, so a second decoder still suppresses."""
    model, _, _ = instanovoplus_model
    residue = _first_real_residue(model)
    suppressed = [residue, "not-a-real-residue"]

    first = DiffusionDecoder(model=model, suppressed_residues=suppressed)
    second = DiffusionDecoder(model=model, suppressed_residues=suppressed)

    assert suppressed == [residue, "not-a-real-residue"], "the caller's list was mutated"
    assert first.suppressed_residue_indices.numel() == 1
    assert second.suppressed_residue_indices.numel() == 1, "the second decoder suppressed nothing"


def test_x_0_mask_suppresses_residue_at_every_position(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
) -> None:
    """A suppressed residue must be impossible at every position, not only the first."""
    model, _, _ = instanovoplus_model
    residue = _first_real_residue(model)
    index = model.residue_set.vocab.index(residue)
    decoder = DiffusionDecoder(model=model, suppressed_residues=[residue])

    mask = decoder._x_0_mask(4, len(model.residue_set))

    assert mask is not None
    assert torch.isinf(mask[:, index]).all() and (mask[:, index] < 0).all()
    others = [i for i in range(len(model.residue_set)) if i != index]
    assert (mask[:, others] == 0).all(), "unsuppressed residues were masked"


def test_x_0_mask_allows_terminal_residues_only_at_position_zero(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
) -> None:
    """N-terminal modifications belong at position 0 only, since diffusion does not reverse.

    The unit-test vocabulary contains no N-terminal modification tokens, so the indices are injected
    directly to exercise the masking rule itself.
    """
    model, _, _ = instanovoplus_model
    decoder = DiffusionDecoder(model=model)
    terminal_index = 3
    decoder.terminal_residue_indices = torch.tensor([terminal_index], dtype=torch.long)

    mask = decoder._x_0_mask(4, len(model.residue_set))

    assert mask is not None
    assert mask[0, terminal_index] == 0, "position 0 must stay allowed"
    assert torch.isinf(mask[1:, terminal_index]).all()


def test_decode_never_emits_a_suppressed_residue(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: masking must hold through the sampling loop, not just in isolation.

    The model's prediction of the clean sequence is forced to put all of its mass on the suppressed
    residue, so an unmasked loop would return that residue at every position. Anything else proves
    the mask is applied where sampling actually happens.
    """
    model, _, _ = instanovoplus_model
    residue = _first_real_residue(model)
    index = model.residue_set.vocab.index(residue)
    decoder = DiffusionDecoder(model=model, suppressed_residues=[residue])

    def all_mass_on_suppressed(x_t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        logits = torch.full((*x_t.shape, len(model.residue_set)), -1e9, device=x_t.device)
        logits[..., index] = 0.0
        return logits

    monkeypatch.setattr(model.transition_model, "forward", all_mass_on_suppressed)
    monkeypatch.setattr(
        decoder.loss_function,
        "_compute_loss",
        lambda **kwargs: torch.zeros(kwargs["x_0"].size(0)),
    )

    batch_size, num_peaks = 2, 5
    device = check_device()
    result = decoder.decode(
        spectra=torch.zeros(batch_size, num_peaks, 2, device=device),
        precursors=torch.zeros(batch_size, 3, device=device),
        spectra_padding_mask=torch.zeros(batch_size, num_peaks, dtype=torch.bool, device=device),
        start_step=1,
        eval_steps=(0,),
    )

    assert len(result["predictions"]) == batch_size
    for prediction in result["predictions"]:
        assert residue not in prediction, f"suppressed residue {residue} was emitted"


def test_decode_return_beam_uses_the_beam_search_keys(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
) -> None:
    """The per-beam keys match the beam search decoders', and no token log-probabilities are returned."""
    model, _, decoder = instanovoplus_model
    batch_size, beam_size, num_peaks = 2, 3, 5
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(0)
    spectra = torch.stack([torch.rand(batch_size, num_peaks, generator=generator) * 100, torch.rand(batch_size, num_peaks, generator=generator)], -1)

    with torch.no_grad():
        result = decoder.decode(
            spectra=spectra.to(device),
            precursors=torch.tensor([[500.0, 2.0, 251.0]] * batch_size, device=device),
            spectra_padding_mask=torch.zeros(batch_size, num_peaks, dtype=torch.bool, device=device),
            beam_size=beam_size,
            return_beam=True,
        )

    beam_keys = {f"{name}_beam_{i}" for name in ("predictions", "predictions_log_probability") for i in range(beam_size)}
    assert set(result) == {"predictions", "meets_precursor", "prediction_log_probability"} | beam_keys
    for i in range(beam_size):
        predictions = result[f"predictions_beam_{i}"]
        log_probabilities = result[f"predictions_log_probability_beam_{i}"]
        assert isinstance(predictions, list) and len(predictions) == batch_size
        assert all(isinstance(prediction, list) and all(isinstance(token, str) for token in prediction) for prediction in predictions)
        assert isinstance(log_probabilities, list) and len(log_probabilities) == batch_size
        assert all(isinstance(log_probability, float) for log_probability in log_probabilities)
    assert result["predictions"] == result["predictions_beam_0"]
    assert result["prediction_log_probability"] == result["predictions_log_probability_beam_0"]


def test_diffusion_predictor_passes_suppressed_residues(
    instanovoplus_inference_config: DictConfig,
) -> None:
    """`DiffusionPredictor` must forward the config keys, previously it read neither."""
    temp_config = copy.deepcopy(instanovoplus_inference_config)
    check_device(config=temp_config)
    # Nothing here calls predict(), which is what closes the MLflow run, so do not start one.
    with open_dict(temp_config):
        temp_config["mlflow_enabled"] = False
    predictor = DiffusionPredictor(temp_config)
    residue = _first_real_residue(predictor.unwrapped_model)

    # The diffusion inference configs do not declare the key, which is why `.get` with a default is
    # used in `setup_decoder`, the first construction above exercises that absent-key path.
    OmegaConf.set_struct(temp_config, False)
    temp_config["suppressed_residues"] = [residue]
    predictor = DiffusionPredictor(temp_config)
    decoder = predictor.setup_decoder()

    assert isinstance(decoder, DiffusionDecoder)
    assert decoder.suppressed_residue_indices.tolist() == [predictor.unwrapped_model.residue_set.vocab.index(residue)]


def test_combined_predictor_passes_suppression_to_the_diffusion_decoder(
    instanovo_model: tuple[Any, Any],
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
) -> None:
    """Refinement must not be able to reintroduce a residue the transformer stage was denied.

    `CombinedPredictor.setup_decoder` builds the transformer decoder via `super()` and the diffusion
    decoder separately. Only the former honoured suppression, so a refined prediction could contain a
    suppressed residue. Constructed attribute-wise to avoid loading a second pair of models.
    """
    transformer_model, _ = instanovo_model
    diffusion_model, _, _ = instanovoplus_model
    residue = _first_real_residue(diffusion_model)

    predictor = object.__new__(CombinedPredictor)
    predictor.config = OmegaConf.create(
        {
            "suppressed_residues": [residue],
            "suppress_only_known_residues": False,
            "num_beams": 5,
            "force_fp32": False,
            "use_knapsack": False,
            "use_kv_cache": True,
        }
    )
    predictor.unwrapped_model = transformer_model
    predictor.num_beams = 5
    predictor.ensemble_models = []
    predictor.refine = True
    predictor.diffusion_model = diffusion_model

    transformer_decoder = predictor.setup_decoder()

    assert isinstance(transformer_decoder, BeamSearchDecoder)
    assert predictor.diffusion_decoder is not None
    assert predictor.diffusion_decoder.suppressed_residue_indices.numel() == 1, "the diffusion decoder suppressed nothing"
    assert predictor.diffusion_decoder.suppressed_residue_indices.tolist() == [diffusion_model.residue_set.vocab.index(residue)]
    assert transformer_decoder.suppressed_residue_indices.numel() == 1, "the transformer decoder suppressed nothing"


@pytest.mark.parametrize("reduction", ["mean", "max", "sum"])
def test_decode_returns_one_encoder_output_per_spectrum(
    instanovoplus_model: tuple[InstaNovoPlus, DictConfig, DiffusionDecoder],
    reduction: Literal["mean", "max", "sum"],
) -> None:
    """With several beams, each spectrum still gets one encoder output, equal to the single-beam one."""
    model, _, _ = instanovoplus_model
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(3)
    spectra = torch.stack([torch.stack([torch.rand(20, generator=generator) * 100, torch.rand(20, generator=generator)], 1) for _ in range(4)])
    spectra_padding_mask = torch.zeros(4, 20, dtype=torch.bool)
    spectra_padding_mask[:, 15:] = True
    precursors = torch.tensor([[110.0 + i, 1.0, 111.0 + i] for i in range(4)])

    def encoder_outputs(beam_size: int) -> list[np.ndarray]:
        with torch.no_grad():
            result = DiffusionDecoder(model).decode(
                spectra=spectra.to(device),
                spectra_padding_mask=spectra_padding_mask.to(device),
                precursors=precursors.to(device),
                beam_size=beam_size,
                return_encoder_output=True,
                encoder_output_reduction=reduction,
            )
        return list(result["encoder_output"])

    single, several = encoder_outputs(1), encoder_outputs(3)
    assert len(several) == len(spectra), f"{len(several)} encoder outputs for {len(spectra)} spectra"
    # The encoder runs on a batch of 4 in one case and 12 in the other, so allow for float rounding.
    for one, many in zip(single, several, strict=True):
        np.testing.assert_allclose(one, many, rtol=1e-4, atol=1e-5)

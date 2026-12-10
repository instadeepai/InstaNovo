"""Flash attention and `torch.compile` on a CUDA GPU.

Both paths only run on a GPU: the flash-attention kernel needs CUDA and half precision, and the
trainer compiles the model only when CUDA is available. These tests are skipped elsewhere and run
in CI's `linux_test_gpu` job.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from omegaconf import DictConfig, open_dict

from instanovo.inference.beam_search import BeamSearchDecoder
from instanovo.transformer.model import InstaNovo
from instanovo.transformer.train import TransformerTrainer
from instanovo.utils.device_handler import check_device
from instanovo.utils.residues import ResidueSet
from tests.residue_masses import residue_masses

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

# PyTorch's flash-attention kernel needs compute capability 8.0 (Ampere) or newer.
needs_flash_attention = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="flash attention needs an Ampere or newer GPU",
)

RESIDUES = residue_masses("G", "A", "S", "P", "V", "T", "L")


def _model(use_flash_attention: bool) -> InstaNovo:
    return InstaNovo(
        residue_set=ResidueSet(residue_masses=RESIDUES),
        dim_model=64,
        n_head=4,
        dim_feedforward=128,
        encoder_layers=2,
        decoder_layers=2,
        dropout=0.0,
        max_charge=3,
        use_flash_attention=use_flash_attention,
    )


def _paired_models() -> tuple[InstaNovo, InstaNovo]:
    """A flash-attention model and a masked-attention model with the same weights, on the GPU."""
    torch.manual_seed(0)
    flash = _model(use_flash_attention=True)
    masked = _model(use_flash_attention=False)
    # Only the flash path has a padding embedding, which replaces the padded peaks it can't mask.
    missing, unexpected = masked.load_state_dict(flash.state_dict(), strict=False)
    assert (missing, unexpected) == ([], ["pad_spectrum"])
    return flash.cuda().eval(), masked.cuda().eval()


def _batch(batch_size: int = 4, n_peaks: int = 12, length: int = 5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Spectra without padding, their precursors, and peptides without padding, on the GPU."""
    generator = torch.Generator().manual_seed(1)
    mz = torch.rand(batch_size, n_peaks, generator=generator) * 900 + 100
    intensity = torch.rand(batch_size, n_peaks, generator=generator) + 0.01
    spectra = torch.stack([mz, intensity], dim=-1)
    precursors = torch.tensor([[500.0 + 10 * i, 2.0, 251.0 + 5 * i] for i in range(batch_size)])
    peptides = torch.randint(3, 3 + len(RESIDUES), (batch_size, length), generator=generator)
    return spectra.cuda(), precursors.cuda(), peptides.cuda()


@needs_flash_attention
def test_flash_attention_matches_masked_attention_without_padding() -> None:
    """With nothing to mask, the flash-attention path computes what the masked path does, in fp16."""
    flash, masked = _paired_models()
    spectra, precursors, peptides = _batch()

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        flash_logits, flash_encoding = flash(spectra, precursors, peptides, return_encoder_output=True)
        masked_logits, masked_encoding = masked(spectra, precursors, peptides, return_encoder_output=True)

    torch.testing.assert_close(flash_encoding.float(), masked_encoding.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(flash_logits.float(), masked_logits.float(), rtol=1e-2, atol=1e-2)


@needs_flash_attention
def test_flash_attention_model_decodes_with_beam_search() -> None:
    """Beam search runs a flash-attention model, which has no key/value cache, by rescoring every step."""
    flash, _ = _paired_models()
    spectra, precursors, _ = _batch()

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        result = BeamSearchDecoder(flash, use_kv_cache=True).decode(spectra=spectra, precursors=precursors, beam_size=3, max_length=6)

    assert len(result["predictions"]) == len(spectra)
    assert all(math.isfinite(score) or score == -math.inf for score in result["prediction_log_probability"])


def test_compiled_model_matches_eager() -> None:
    """`torch.compile` changes how the forward pass runs, not what it computes."""
    torch.manual_seed(0)
    model = _model(use_flash_attention=False).cuda().eval()
    compiled = torch.compile(model)
    spectra, precursors, peptides = _batch()

    with torch.no_grad():
        eager_logits = model(spectra, precursors, peptides)
        compiled_logits = compiled(spectra, precursors, peptides)

    torch.testing.assert_close(compiled_logits, eager_logits, rtol=1e-4, atol=1e-4)


def _tiny_run(config: DictConfig, tmp_path: Path, use_flash_attention: bool, compile_model: bool) -> DictConfig:
    config = copy.deepcopy(config)
    with open_dict(config):
        config["training_steps"] = 4
        config["console_logging_steps"] = 2
        config["num_sanity_val_steps"] = 0
        config["validation_interval"] = 1000
        config["checkpoint_interval"] = 1000
        config["num_workers"] = 0
        config["mlflow_enabled"] = False
        config["model_save_folder_path"] = str(tmp_path)
        config["use_flash_attention"] = use_flash_attention
        config["compile_model"] = compile_model
    check_device(config=config)
    return config


@pytest.mark.parametrize(
    ("use_flash_attention", "compile_model"),
    [
        pytest.param(False, True, id="compiled"),
        pytest.param(True, False, id="flash", marks=needs_flash_attention),
        pytest.param(True, True, id="flash-compiled", marks=needs_flash_attention),
    ],
)
@patch("instanovo.common.trainer.S3FileHandler._aichor_enabled", return_value=False)
def test_training_steps_on_the_gpu(_: object, instanovo_config: DictConfig, tmp_path: Path, use_flash_attention: bool, compile_model: bool) -> None:
    """A few mixed-precision training steps run, with a finite loss, on each GPU-only path."""
    trainer = TransformerTrainer(_tiny_run(instanovo_config, tmp_path, use_flash_attention, compile_model))
    assert isinstance(trainer.model, torch._dynamo.eval_frame.OptimizedModule) == compile_model
    assert trainer.accelerator.mixed_precision == "fp16"

    trainer.train()

    assert trainer.global_step >= 4
    assert trainer.running_loss is not None and math.isfinite(trainer.running_loss)

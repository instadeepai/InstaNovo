from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn as nn
from datasets import Dataset
from omegaconf import DictConfig, OmegaConf

from instanovo.constants import MASS_SCALE
from instanovo.transformer.data import TransformerDataProcessor
from instanovo.transformer.layers import MultiScalePeakEmbedding, PositionalEncoding
from instanovo.transformer.model import IncompleteCheckpointError, InstaNovo, rename_legacy_config_keys
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.residues import ResidueSet
from tests.residue_masses import residue_masses


def _in_memory(sdf: SpectrumDataFrame) -> Dataset:
    dataset = sdf.to_dataset(in_memory=True)
    assert isinstance(dataset, Dataset)
    return dataset


def test_model_init(instanovo_config: DictConfig, dir_paths: tuple[Any, Any]) -> None:
    """Test InstaNovo model initialisation and methods."""
    residue_set = ResidueSet(
        residue_masses=instanovo_config.residues["residues"],
        residue_remapping=instanovo_config.residues.get("residue_remapping", {}),
    )

    model = InstaNovo(
        residue_set=residue_set,
        dim_model=instanovo_config.model["dim_model"],
        n_head=instanovo_config.model["n_head"],
        dim_feedforward=instanovo_config.model["dim_feedforward"],
        encoder_layers=instanovo_config.model["encoder_layers"],
        decoder_layers=instanovo_config.model["decoder_layers"],
        dropout=instanovo_config.model["dropout"],
        max_charge=instanovo_config.model["max_charge"],
    )

    assert model.residue_set.residue_masses == instanovo_config.residues["residues"]
    assert model.residue_set.residue_remapping == instanovo_config.residues.get("residue_remapping", {})
    assert model.vocab_size == 8

    assert isinstance(model.latent_spectrum, nn.Parameter)
    assert isinstance(model.peak_encoder, MultiScalePeakEmbedding)
    assert isinstance(model.encoder, nn.TransformerEncoder)
    assert isinstance(model.aa_embed, nn.Embedding)
    assert isinstance(model.aa_pos_embed, PositionalEncoding)
    assert isinstance(model.decoder, nn.TransformerDecoder)
    assert isinstance(model.head, nn.Linear)
    assert isinstance(model.charge_encoder, nn.Embedding)

    assert model._get_causal_mask(seq_len=instanovo_config.model["max_length"]).shape == torch.Size([6, 6])

    _, data_dir = dir_paths
    sdf = SpectrumDataFrame(file_paths=os.path.join(data_dir, "dataset-ms-test-0000-0001.parquet"), is_annotated=True)
    ds = _in_memory(sdf)
    processor = TransformerDataProcessor(
        residue_set=residue_set,
        n_peaks=instanovo_config.model["n_peaks"],
        min_mz=instanovo_config.model["min_mz"],
        max_mz=instanovo_config.model["max_mz"],
    )
    ds = ds.map(processor.process_row)
    ds.set_format(type="torch", columns=processor.get_expected_columns())

    batch = [ds[i] for i in range(3)]
    batch = processor.collate_fn(batch)

    assert batch["spectra"].shape == torch.Size([3, 10, 2])
    assert batch["precursors"].shape == torch.Size([3, 3])
    assert batch["spectra_mask"].shape == torch.Size([3, 10])

    assert batch["peptides"].shape == torch.Size([3, 7])
    assert batch["peptides_mask"].shape == torch.Size([3, 7])

    assert model.forward(x=batch["spectra"], p=batch["precursors"], y=batch["peptides"], add_bos=True).shape == torch.Size([3, 8, 8])

    (x, x_mask), probs = model.init(spectra=batch["spectra"], precursors=batch["precursors"], spectra_mask=batch["spectra_mask"])

    assert x.shape == torch.Size([3, 12, 320])
    assert x_mask.shape == torch.Size([3, 12])
    assert probs.shape == torch.Size([3, 8])

    assert model.score_candidates(
        sequences=batch["peptides"],
        precursor_mass_charge=batch["precursors"],
        spectra=x,
        spectra_mask=x_mask,
    ).shape == torch.Size([3, 8])

    assert torch.allclose(
        model.get_residue_masses(MASS_SCALE),
        torch.tensor([0, 0, 0, 105000, 207500, 156800, 182500, 123300]),
    )

    assert model.get_eos_index() == 2
    assert model.get_empty_index() == 0


def test_model_configs_set_the_layer_counts_the_trainer_reads() -> None:
    """The trainer reads ``encoder_layers``/``decoder_layers`` before ``n_layers``, so ``n_layers`` must agree.

    A model config that sets only ``n_layers`` still inherits 9 layers from ``instanovo_base``.
    """
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    config_dir = Path(__file__).parents[3] / "instanovo" / "configs"
    names = sorted(path.stem for path in (config_dir / "model").glob("instanovo_*.yaml"))
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        for name in names:
            model = compose(config_name="instanovo", overrides=[f"model={name}"]).model
            if "n_layers" in model:
                assert model.get("encoder_layers", model.n_layers) == model.n_layers, name
                assert model.get("decoder_layers", model.n_layers) == model.n_layers, name
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        unit_test_model = compose(config_name="instanovo_unit_test").model
    assert (unit_test_model.encoder_layers, unit_test_model.decoder_layers) == (6, 6)


def test_load_rejects_the_removed_conv_peak_encoder(instanovo_checkpoint: str) -> None:
    """A checkpoint config that enables the convolutional peak encoder fails to load instead of loading without it."""
    with pytest.raises(ValueError, match="convolutional peak encoder"):
        InstaNovo.load(instanovo_checkpoint, override_config={"conv_peak_encoder": True})


def test_a_complete_checkpoint_loads_without_dropped_keys(instanovo_checkpoint: str) -> None:
    """The test checkpoint supplies every parameter and buffer, and nothing else."""
    model, _ = InstaNovo.load(instanovo_checkpoint)

    assert model.missing_state_keys == set()
    assert model.unexpected_state_keys == set()


def test_load_refuses_a_checkpoint_without_its_head(small_instanovo_checkpoint: Callable[..., str]) -> None:
    """A checkpoint that lacks a parameter fails to load, naming it, rather than leaving it random."""
    with pytest.raises(IncompleteCheckpointError, match=r"missing: \['head.bias'\]"):
        InstaNovo.load(small_instanovo_checkpoint(drop=("head.bias",)))


def test_load_refuses_a_checkpoint_with_unknown_keys(small_instanovo_checkpoint: Callable[..., str]) -> None:
    """A checkpoint entry the model has no parameter for fails the load, naming it."""
    with pytest.raises(IncompleteCheckpointError, match=r"unexpected: \['old_head.weight'\]"):
        InstaNovo.from_pretrained(small_instanovo_checkpoint(extra=("old_head.weight",)))


def test_a_non_strict_load_records_the_dropped_keys(small_instanovo_checkpoint: Callable[..., str]) -> None:
    """With `strict=False` the model loads, and records which keys the checkpoint did not match."""
    model, _ = InstaNovo.from_pretrained(small_instanovo_checkpoint(drop=("head.bias", "aa_embed.weight"), extra=("old_head.weight",)), strict=False)

    assert model.missing_state_keys == {"head.bias", "aa_embed.weight"}
    assert model.unexpected_state_keys == {"old_head.weight"}


def test_load_reads_legacy_tolerance_keys_under_their_current_names(instanovo_checkpoint: str) -> None:
    """The test checkpoint stores `precursor_mass_tol` and `remove_precursor_tol`; loading renames them."""
    _, config = InstaNovo.load(instanovo_checkpoint)
    assert config["precursor_tolerance_ppm"] == 50
    assert config["remove_precursor_tol_da"] == 2.0
    assert "precursor_mass_tol" not in config
    assert "remove_precursor_tol" not in config


@pytest.mark.parametrize("make_config", [dict, OmegaConf.create])
def test_rename_legacy_config_keys(make_config: Any) -> None:
    """Legacy keys move to their current names, and a key set under both names keeps the current one."""
    config = make_config({"precursor_mass_tol": 20, "remove_precursor_tol": 1.0, "remove_precursor_tol_da": 3.0, "n_peaks": 200})
    rename_legacy_config_keys(config)
    assert dict(config) == {"precursor_tolerance_ppm": 20, "remove_precursor_tol_da": 3.0, "n_peaks": 200}


@pytest.mark.parametrize(
    ("legacy", "current"),
    [
        ({"dim": 768, "nheads": 8, "layers": 12}, {"dim_model": 768, "n_head": 8, "decoder_layers": 12, "encoder_layers": 12}),
        ({"layers": 1, "encoder_layers": 9}, {"decoder_layers": 1, "encoder_layers": 9}),
    ],
)
def test_rename_legacy_instanovoplus_size_keys(legacy: dict[str, int], current: dict[str, int]) -> None:
    """InstaNovo+'s `layers` sets both depths unless the checkpoint gives `encoder_layers`, which then stays."""
    config = OmegaConf.create(legacy)
    rename_legacy_config_keys(config)
    assert dict(config) == current


@pytest.mark.parametrize("use_flash_attention", [False, True])
def test_forward_can_return_the_encoder_output(use_flash_attention: bool) -> None:
    """With `return_encoder_output`, forward returns the logits and the encoder output, on either attention path."""
    residue_set = ResidueSet(residue_masses=residue_masses("G", "A", "S"))
    model = InstaNovo(
        residue_set=residue_set,
        dim_model=16,
        n_head=2,
        dim_feedforward=32,
        encoder_layers=1,
        decoder_layers=1,
        dropout=0.0,
        max_charge=3,
        use_flash_attention=use_flash_attention,
    ).eval()
    spectra = torch.rand(2, 5, 2) * 100
    precursors = torch.tensor([[500.0, 2.0, 251.0], [600.0, 3.0, 201.0]])
    peptides = torch.randint(3, len(residue_set), (2, 4))

    with torch.no_grad():
        logits = model(spectra, precursors, peptides)
        logits_again, encoder_output = model(spectra, precursors, peptides, return_encoder_output=True)

    assert logits.shape == (2, 5, len(residue_set))
    torch.testing.assert_close(logits_again, logits)
    assert encoder_output.shape[0] == 2 and encoder_output.shape[-1] == 16


def test_score_sequences_returns_one_log_probability_per_peptide() -> None:
    """Each peptide gets the sum of its tokens' log-probabilities, end-of-sequence included."""
    torch.manual_seed(0)
    residue_set = ResidueSet(residue_masses=residue_masses("G", "A", "S"))
    model = InstaNovo(
        residue_set=residue_set,
        dim_model=16,
        n_head=2,
        dim_feedforward=32,
        encoder_layers=1,
        decoder_layers=1,
        dropout=0.0,
        max_charge=3,
    ).eval()
    spectra = torch.rand(2, 5, 2) * 100
    precursors = torch.tensor([[500.0, 2.0, 251.0], [600.0, 3.0, 201.0]])

    scores = model.score_sequences(["GAS", "AG"], spectra=spectra, precursors=precursors)

    assert scores.shape == (2,)
    for index, peptide in enumerate(["GAS", "AG"]):
        target = residue_set.encode(residue_set.tokenize(peptide)[::-1], add_eos=True, return_tensor="pt")
        with torch.no_grad():
            logits = model(spectra[[index]], precursors[[index]], target[None])
        expected = torch.log_softmax(logits[0, :-1], -1).gather(-1, target[:, None]).sum()
        torch.testing.assert_close(scores[index], expected, atol=1e-5, rtol=1e-5)


def test_flash_attention_init_encodes_as_forward_does() -> None:
    """A flash-attention model's `init` runs the flash encoder and decoder, as training's forward pass does.

    The flash encoder replaces padded peaks with a learned padding embedding instead of masking them,
    so decoding must encode the same way for its predictions to match what the model was trained on.
    """
    residue_set = ResidueSet(residue_masses=residue_masses("G", "A", "S"))
    torch.manual_seed(0)
    model = InstaNovo(
        residue_set=residue_set,
        dim_model=16,
        n_head=2,
        dim_feedforward=32,
        encoder_layers=1,
        decoder_layers=1,
        dropout=0.0,
        max_charge=3,
        use_flash_attention=True,
    ).eval()
    spectra = torch.rand(2, 5, 2) * 100 + 1
    spectra[0, 3:] = 0.0  # padded peaks
    precursors = torch.tensor([[500.0, 2.0, 251.0], [600.0, 3.0, 201.0]])

    with torch.no_grad():
        (encoding, mask), first_log_probs = model.init(spectra, precursors)
        logits, forward_encoding = model(spectra, precursors, torch.zeros(2, 0, dtype=torch.long), return_encoder_output=True)

    torch.testing.assert_close(encoding, forward_encoding)
    assert not mask.any()
    torch.testing.assert_close(first_log_probs, torch.log_softmax(logits[:, -1, :], -1))


@pytest.mark.parametrize("override_config", [None, {"max_length": 30}], ids=["as saved", "overridden"])
def test_load_returns_a_dictconfig_for_a_plain_dict_config(tmp_path: Any, override_config: dict | None) -> None:
    """Released checkpoints store their config as a plain dict, and `load` returns it as a DictConfig, as it does for newer ones."""
    residues = residue_masses("G", "A", "S")
    config = {
        "dim_model": 16,
        "n_head": 2,
        "dim_feedforward": 32,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "dropout": 0.0,
        "max_charge": 3,
        "max_length": 40,
    }
    model = InstaNovo(
        residue_set=ResidueSet(residue_masses=residues),
        dim_model=16,
        n_head=2,
        dim_feedforward=32,
        encoder_layers=1,
        decoder_layers=1,
        dropout=0.0,
        max_charge=3,
    )
    path = tmp_path / "released.ckpt"
    torch.save({"state_dict": model.state_dict(), "config": config, "residues": residues}, path)

    _, loaded = InstaNovo.load(str(path), override_config=override_config)

    assert isinstance(loaded, DictConfig)
    assert loaded.max_length == (30 if override_config else 40)

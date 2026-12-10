"""InstaNovo checkpoint formats, and scoring given sequences."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from instanovo.transformer.model import InstaNovo
from instanovo.utils.residues import ResidueSet
from tests.residue_masses import residue_masses

RESIDUES = {**residue_masses("G", "A", "P"), "M(ox)": 147.0354}
CONFIG = {"dim_model": 16, "n_head": 2, "dim_feedforward": 32, "n_layers": 1, "dropout": 0.0, "max_charge": 5}


@pytest.fixture(scope="module")
def model() -> InstaNovo:
    """A small untrained InstaNovo whose vocabulary has a legacy residue name."""
    torch.manual_seed(0)
    model = InstaNovo(ResidueSet(RESIDUES), dim_model=16, n_head=2, dim_feedforward=32, encoder_layers=1, decoder_layers=1, dropout=0.0, max_charge=5)
    model.eval()
    return model


def _save(path: Path, checkpoint: dict[str, Any]) -> str:
    torch.save(checkpoint, path)
    return str(path)


def _assert_same_weights(loaded: InstaNovo, model: InstaNovo) -> None:
    expected = model.state_dict()
    actual = loaded.state_dict()
    assert actual.keys() == expected.keys()
    assert all(torch.equal(actual[k], expected[k]) for k in expected)


def test_load_the_current_format(model: InstaNovo, tmp_path: Path) -> None:
    """A checkpoint with its residues stored alongside loads the same weights, with UNIMOD residue names."""
    path = _save(tmp_path / "model.ckpt", {"config": CONFIG, "state_dict": model.state_dict(), "residues": RESIDUES})

    loaded, config = InstaNovo.load(path)

    _assert_same_weights(loaded, model)
    assert config["dim_model"] == 16
    assert "M[UNIMOD:35]" in loaded.residue_set.vocab
    assert "M(ox)" not in loaded.residue_set.vocab


def test_load_keeps_legacy_residue_names_on_request(model: InstaNovo, tmp_path: Path) -> None:
    """Legacy residue names are kept when `update_residues_to_unimod` is False."""
    path = _save(tmp_path / "model.ckpt", {"config": CONFIG, "state_dict": model.state_dict(), "residues": RESIDUES})

    loaded, _ = InstaNovo.load(path, update_residues_to_unimod=False)

    assert "M(ox)" in loaded.residue_set.vocab


def test_load_the_legacy_format_with_residues_in_the_config(model: InstaNovo, tmp_path: Path) -> None:
    """A legacy checkpoint, with its weights under `model` and its residues in the config, loads."""
    path = _save(tmp_path / "model.ckpt", {"config": {**CONFIG, "residues": RESIDUES}, "model": model.state_dict()})

    loaded, _ = InstaNovo.load(path)

    _assert_same_weights(loaded, model)
    assert loaded.residue_set.residue_masses["M[UNIMOD:35]"] == pytest.approx(147.0354)


@pytest.mark.parametrize("prefix", ["model.", "_orig_mod."])
def test_load_strips_lightning_and_compile_prefixes(model: InstaNovo, tmp_path: Path, prefix: str) -> None:
    """Lightning's `model.` and torch.compile's `_orig_mod.` key prefixes are removed."""
    state_dict = {f"{prefix}{key}": value for key, value in model.state_dict().items()}
    path = _save(tmp_path / "model.ckpt", {"config": CONFIG, "state_dict": state_dict, "residues": RESIDUES})

    loaded, _ = InstaNovo.load(path)

    _assert_same_weights(loaded, model)


def test_load_applies_the_override_config(model: InstaNovo, tmp_path: Path) -> None:
    """`override_config` adds to the checkpoint's config."""
    path = _save(tmp_path / "model.ckpt", {"config": CONFIG, "state_dict": model.state_dict(), "residues": RESIDUES})

    _, config = InstaNovo.load(path, override_config={"n_beams": 3})

    assert config["n_beams"] == 3
    assert config["dim_model"] == 16


def test_from_pretrained_loads_a_local_file(model: InstaNovo, tmp_path: Path) -> None:
    """A path given to `from_pretrained` is loaded directly."""
    path = _save(tmp_path / "model.ckpt", {"config": CONFIG, "state_dict": model.state_dict(), "residues": RESIDUES})

    loaded, _ = InstaNovo.from_pretrained(path)

    _assert_same_weights(loaded, model)


def test_from_pretrained_rejects_a_missing_file(tmp_path: Path) -> None:
    """A path that does not exist is rejected."""
    with pytest.raises(FileNotFoundError, match="No file found"):
        InstaNovo.from_pretrained(str(tmp_path / "missing.ckpt"))


def test_from_pretrained_rejects_an_unknown_model_id() -> None:
    """A model id not in models.json is rejected."""
    with pytest.raises(ValueError, match="not found in models.json"):
        InstaNovo.from_pretrained("no-such-model")


def test_get_pretrained_lists_model_ids() -> None:
    """The released model ids are listed."""
    pretrained = InstaNovo.get_pretrained()

    assert pretrained
    assert all(isinstance(model_id, str) for model_id in pretrained)


def _inputs(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    spectra = torch.cat([torch.rand(batch_size, 6, 1) * 500 + 100, torch.rand(batch_size, 6, 1)], dim=-1)
    precursors = torch.tensor([[400.0, 2.0, 201.007]] * batch_size)
    return spectra, precursors


def test_score_sequences_from_peptide_strings(model: InstaNovo) -> None:
    """Peptide strings are scored as a batch the same as one at a time."""
    peptides = ["GAP", "PAG", "GGGGA"]
    spectra, precursors = _inputs(3)

    scores = model.score_sequences(peptides, spectra=spectra, precursors=precursors)

    assert scores.shape == (3,)
    assert (scores < 0).all()
    one_by_one = torch.cat([model.score_sequences([p], spectra=spectra[i : i + 1], precursors=precursors[i : i + 1]) for i, p in enumerate(peptides)])
    assert torch.allclose(scores, one_by_one, atol=1e-5)


def test_score_sequences_splits_large_batches(model: InstaNovo) -> None:
    """Batches larger than `max_batch_size` are scored in parts with the same result."""
    peptides = ["GAP", "PAG", "GGGGA", "AAP", "GPA"]
    spectra, precursors = _inputs(5)

    whole = model.score_sequences(peptides, spectra=spectra, precursors=precursors)
    batched = model.score_sequences(peptides, spectra=spectra, precursors=precursors, max_batch_size=2)

    assert torch.allclose(whole, batched, atol=1e-5)


def test_score_sequences_reuses_an_encoded_spectrum(model: InstaNovo) -> None:
    """Scoring against an encoded spectrum gives the same scores as encoding it again."""
    peptides = ["GAP", "PAG"]
    spectra, precursors = _inputs(2)
    with torch.no_grad():
        embedding, mask = model._encoder(spectra, precursors, None)

    from_spectra = model.score_sequences(peptides, spectra=spectra, precursors=precursors)
    from_embedding = model.score_sequences(peptides, spectra_embedding=embedding, spectra_mask=mask)

    assert torch.allclose(from_spectra, from_embedding, atol=1e-5)


def test_score_sequences_needs_a_spectrum(model: InstaNovo) -> None:
    """Scoring needs either spectra and precursors or their encoding."""
    with pytest.raises(ValueError, match="Either spectra and precursors or spectra_embedding"):
        model.score_sequences(["GAP"])

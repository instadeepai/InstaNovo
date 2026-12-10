import pickle
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from instanovo.utils.checkpoint import load_checkpoint


def test_load_checkpoint_restores_omegaconf_config(tmp_path: Path) -> None:
    """An OmegaConf config loads with its values and its defaultdict resolver cache."""
    config = OmegaConf.create({"run_name": "test", "model": {"n_layers": 9}, "isotope_error_range": [0, 1]})
    OmegaConf.get_cache(config)["now"][("%Y-%m-%d",)] = "2026-11-03"
    path = tmp_path / "model.ckpt"
    torch.save({"config": config, "model": {"weight": torch.ones(2)}}, path)

    checkpoint = load_checkpoint(path)

    assert checkpoint["config"] == config
    assert torch.equal(checkpoint["model"]["weight"], torch.ones(2))
    cache = OmegaConf.get_cache(checkpoint["config"])
    assert isinstance(cache, defaultdict)
    assert cache["now"] == {("%Y-%m-%d",): "2026-11-03"}
    assert cache["resolver_not_called_yet"] == {}
    assert isinstance(OmegaConf.get_cache(checkpoint["config"].model), defaultdict)


def test_load_checkpoint_rejects_other_globals(tmp_path: Path) -> None:
    """Objects outside the allowlist are refused rather than unpickled."""
    path = tmp_path / "model.ckpt"
    torch.save({"config": Fraction(1, 2)}, path)

    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(path)


@pytest.mark.parametrize(
    ("checkpoint", "expected_keys"),
    [
        # Lightning (v1.0.0, v1.1.0): `model.` on every key, residues in the config, the config a plain dict.
        ({"state_dict": {"model.a": torch.tensor(1.0), "model.b": torch.tensor(2.0)}, "config": {"residues": {"G": 57.02}}}, ["a", "b"]),
        # Pre-release Accelerate trainer: the weights under `model`.
        ({"model": {"a": torch.tensor(1.0)}, "config": {"residues": {"G": 57.02}}}, ["a"]),
        # torch.compile: `_orig_mod.` on every key, residues at the top level.
        ({"state_dict": {"_orig_mod.a": torch.tensor(1.0)}, "residues": {"G": 57.02}, "config": OmegaConf.create({})}, ["a"]),
        # Current: plain keys, residues at the top level. A key that only starts with `model` keeps its name.
        ({"state_dict": {"model_head.a": torch.tensor(1.0), "b": torch.tensor(2.0)}, "residues": {"G": 57.02}, "config": {}}, ["model_head.a", "b"]),
    ],
)
def test_read_model_checkpoint_handles_every_format(checkpoint: dict, expected_keys: list[str]) -> None:
    """Loading and resuming read one format the same way: weights, residues and a DictConfig."""
    from omegaconf import DictConfig

    from instanovo.utils.checkpoint import read_model_checkpoint

    state, residues, config = read_model_checkpoint(checkpoint)
    assert list(state) == expected_keys
    assert residues == {"G": 57.02}
    assert isinstance(config, DictConfig)

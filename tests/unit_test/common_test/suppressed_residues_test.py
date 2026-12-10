"""The suppression list a predictor passes to its decoders, for checkpoints with different vocabularies."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

from instanovo.common.predictor import AccelerateDeNovoPredictor
from instanovo.utils.residues import ResidueSet
from tests.residue_masses import residue_masses

CONFIGS = Path(__file__).resolve().parents[3] / "instanovo" / "configs"
RESIDUES = ResidueSet(residue_masses("A", "M", "M[UNIMOD:35]"))


def _suppressed(**config: object) -> list[str]:
    predictor = SimpleNamespace(config=OmegaConf.create(config))
    return AccelerateDeNovoPredictor.suppressed_residues_for(cast(AccelerateDeNovoPredictor, predictor), RESIDUES)


def test_a_shipped_list_keeps_only_residues_the_model_has() -> None:
    """A list written for another vocabulary suppresses what this model has, and drops the rest."""
    assert _suppressed(suppressed_residues=["M[UNIMOD:35]", "S[UNIMOD:447]"], suppress_only_known_residues=True) == ["M[UNIMOD:35]"]


def test_a_list_set_by_hand_is_passed_on_whole() -> None:
    """Unknown names reach the decoder, which warns about them, so a typo isn't silently ignored."""
    assert _suppressed(suppressed_residues=["M[UNIMOD:35]", "M[UNIMOD35]"], suppress_only_known_residues=False) == [
        "M[UNIMOD:35]",
        "M[UNIMOD35]",
    ]


def test_an_empty_list_suppresses_nothing() -> None:
    """`suppression=none` sets an empty list."""
    assert _suppressed(suppressed_residues=[], suppress_only_known_residues=False) == []


def test_a_config_without_the_suppression_keys_fails() -> None:
    """The keys come from the `suppression` group, a config that lacks them fails rather than suppressing nothing."""
    with pytest.raises(ConfigKeyError):
        _suppressed()


@pytest.mark.parametrize("version", ["v1.3.0", "v1.2.0"])
def test_inference_configs_apply_the_low_recall_list_for_the_model_s_vocabulary(version: str) -> None:
    """Both versions apply `low_recall`, written for v1.3.0, it skips residues a checkpoint lacks, every one for v1.2.0."""
    with initialize_config_dir(config_dir=str(CONFIGS / "inference"), version_base=None):
        config = compose(config_name=version)
    assert config.suppress_only_known_residues is True
    shipped = OmegaConf.load(CONFIGS / "inference" / "suppression" / "low_recall.yaml")
    assert "(+25.98)" in config.suppressed_residues and list(config.suppressed_residues) == list(shipped.suppressed_residues)

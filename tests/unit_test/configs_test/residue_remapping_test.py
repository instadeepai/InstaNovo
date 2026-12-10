"""The residue remappings: one file for v1.3.0, read by the training config, and every target in its vocabulary.

inference/residue_remapping/v1.3.0.yaml holds the v1.3.0 remapping, which dataset/v1.3.0.yaml selects. A remapping
whose target is not in the vocabulary is silently useless: the label is rewritten to a token the residue set does not
know, and the row is dropped as an unsupported residue exactly as it would have been without the mapping. The v1.3.0
residue set leaves some tokens out on purpose, and the remapping (shared with v2) still maps onto them so training
drops those rows; `released_residue_sets_test.DROPPED_FROM_V1_3_0` lists them. The pairing
comes from each recipe's Hydra `defaults`, so a recipe that changes its residues group is checked against the group it
actually uses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from hydra import compose, initialize_config_dir

from tests.unit_test.utils_test.released_residue_sets_test import DROPPED_FROM_V1_3_0

CONFIGS = Path(__file__).resolve().parents[3] / "instanovo" / "configs"


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text()) or {}


def _group_choice(recipe: dict[str, Any], group: str) -> str | None:
    """The config a recipe selects from a group, whether it overrides it or not."""
    for entry in recipe.get("defaults") or []:
        if isinstance(entry, dict):
            for key, value in entry.items():
                if key.removeprefix("override ").strip() == group:
                    return str(value)
    return None


def _recipes() -> list[tuple[str, str, str]]:
    """Every (recipe, dataset, residues) triple the top-level configs compose."""
    triples = []
    for path in sorted(CONFIGS.glob("*.yaml")):
        recipe = _load(path)
        dataset, residues = _group_choice(recipe, "dataset"), _group_choice(recipe, "residues")
        if dataset and residues:
            triples.append((path.stem, dataset, residues))
    return triples


RECIPES = _recipes()


def test_some_recipes_were_found() -> None:
    """The parametrised test below passes vacuously if the defaults stop being readable."""
    assert RECIPES, "no recipe selects both a dataset and a residues config"


@pytest.mark.parametrize(("recipe", "dataset", "residues"), RECIPES, ids=[r[0] for r in RECIPES])
def test_every_remapping_target_is_in_the_vocabulary(recipe: str, dataset: str, residues: str) -> None:
    """A mapping onto a token the vocabulary lacks drops the row it was meant to rescue."""
    remapping = _composed_remapping(recipe)
    vocabulary = _load(CONFIGS / "residues" / f"{residues}.yaml")
    vocabulary = vocabulary.get("residues", vocabulary)

    dropped_on_purpose = DROPPED_FROM_V1_3_0 if residues == "v1.3.0" else frozenset()
    missing = sorted(f"{label} -> {token}" for label, token in remapping.items() if token not in vocabulary and token not in dropped_on_purpose)

    assert not missing, f"{recipe} remaps onto residues absent from residues/{residues}.yaml: {missing}"


@pytest.mark.parametrize(
    ("label", "token"),
    [
        ("N(+203.079373)", "N[UNIMOD:43]"),
        ("C(+119.004099)", "C[UNIMOD:312]"),
        ("K(+56.026215)", "K[UNIMOD:58]"),
        ("K(+226.077598)", "K[UNIMOD:3]"),
        ("Y(+79.966331)", "Y[UNIMOD:21]"),
    ],
)
def test_the_legacy_mass_labels_are_remapped(label: str, token: str) -> None:
    """Labels written in the legacy mass notation for modifications the vocabulary holds.

    Without the mapping these rows are dropped as an unsupported residue even though the
    token exists.
    """
    remapping = _composed_remapping("instanovo_v1.3.0")

    assert remapping.get(label) == token


def _composed_remapping(recipe: str) -> dict[str, str]:
    """The dataset remapping a recipe composes, wherever its dataset config takes it from."""
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        config = compose(config_name=recipe)
    return dict(config.dataset.get("residue_remapping") or {})


def test_v1_3_0_training_config_uses_the_remapping_file() -> None:
    """Composing the v1.3.0 training config gives exactly the entries of inference/residue_remapping/v1.3.0.yaml."""
    remapping = yaml.safe_load((CONFIGS / "inference" / "residue_remapping" / "v1.3.0.yaml").read_text())
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        config = compose(config_name="instanovo_v1.3.0")
    assert dict(config.dataset.residue_remapping) == remapping
    assert len(remapping) > 0


def test_dataset_config_holds_no_copy_of_the_remapping() -> None:
    """dataset/v1.3.0.yaml selects the remapping instead of listing its entries, so there is one copy to keep."""
    dataset = yaml.safe_load((CONFIGS / "dataset" / "v1.3.0.yaml").read_text())
    assert "residue_remapping" not in dataset
    entries = [entry if isinstance(entry, str) else f"{next(iter(entry))}: {next(iter(entry.values()))}" for entry in dataset["defaults"]]
    assert "/inference/residue_remapping@residue_remapping: v1.3.0" in entries


@pytest.mark.parametrize("name", ["v1.2.0", "v1.3.0", "instanovo_with_refinement", "instanovoplus", "instanovoplus_pipeline", "pipeline"])
def test_inference_configs_normalise_labels_as_training_did(name: str) -> None:
    """Every inference config has the v1.3.0 training remapping, plus its own spellings unchanged."""
    remapping = yaml.safe_load((CONFIGS / "inference" / "residue_remapping" / "v1.3.0.yaml").read_text())
    own = yaml.safe_load((CONFIGS / "inference" / f"{name}.yaml").read_text()).get("residue_remapping") or {}
    # The inference CLI composes with inference/ as the config root.
    with initialize_config_dir(config_dir=str(CONFIGS / "inference"), version_base=None):
        config = compose(config_name=name)
    composed = dict(config.residue_remapping)
    assert remapping.items() <= composed.items()
    assert own.items() <= composed.items()

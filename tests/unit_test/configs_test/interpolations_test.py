"""Every `${...}` interpolation in an entry config resolves.

`packaging_test.py` checks that each entry config composes. Hydra does not resolve interpolations when it composes,
so one pointing at a renamed or deleted key only fails when the code reads it, which may be hours into a run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

CONFIGS = Path(__file__).resolve().parents[3] / "instanovo" / "configs"

# The directories the CLI composes from: DEFAULT_TRAIN_CONFIG_PATH and DEFAULT_INFERENCE_CONFIG_PATH.
ENTRY_CONFIGS = [("", path.stem) for path in sorted(CONFIGS.glob("*.yaml"))] + [
    ("inference", path.stem) for path in sorted((CONFIGS / "inference").glob("*.yaml"))
]


@pytest.mark.parametrize(("subdir", "config_name"), ENTRY_CONFIGS, ids=[f"{d or '.'}/{n}" for d, n in ENTRY_CONFIGS])
def test_entry_config_interpolations_resolve(subdir: str, config_name: str) -> None:
    """Compose the config as the CLI does, then resolve every interpolation in it."""
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(CONFIGS / subdir), version_base=None):
            config = compose(config_name=config_name)
    finally:
        GlobalHydra.instance().clear()
    OmegaConf.to_container(config, resolve=True, throw_on_missing=False)

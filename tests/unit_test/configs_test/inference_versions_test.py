"""The inference configs are named after the release whose checkpoints they predict with."""

from __future__ import annotations

import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from instanovo.constants import DEFAULT_INFERENCE_CONFIG_NAME

INFERENCE = Path(__file__).resolve().parents[3] / "instanovo" / "configs" / "inference"
MODELS = Path(__file__).resolve().parents[3] / "instanovo" / "models.json"


def composed(name: str) -> dict:
    """An inference config, composed as `instanovo predict` composes it."""
    with initialize_config_dir(config_dir=str(INFERENCE), version_base=None):
        config = OmegaConf.to_container(compose(config_name=name), resolve=False)
    assert isinstance(config, dict)
    return config


def test_v1_3_0_changes_only_the_models() -> None:
    """v1.3.0 inherits every v1.2.0 setting and names its own checkpoints."""
    old, new = composed("v1.2.0"), composed("v1.3.0")
    changed = {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
    assert changed == {"instanovo_model", "instanovo_plus_model"}
    assert (new["instanovo_model"], new["instanovo_plus_model"]) == ("instanovo-v1.3.0", "instanovoplus-v1.3.0-alpha")


def test_the_cli_default_predicts_with_a_published_checkpoint() -> None:
    """`instanovo predict` without `--config-name` uses a version whose transformer and InstaNovo+ `models.json` lists."""
    assert (INFERENCE / f"{DEFAULT_INFERENCE_CONFIG_NAME}.yaml").is_file()
    published = json.loads(MODELS.read_text())
    config = composed(DEFAULT_INFERENCE_CONFIG_NAME)
    assert config["instanovo_model"] in published["transformer"]
    assert config["instanovo_plus_model"] in published["diffusion"]


def test_every_release_config_names_published_checkpoints() -> None:
    """Every release's config names a transformer and an InstaNovo+ that `models.json` lists."""
    published = json.loads(MODELS.read_text())
    for path in sorted(INFERENCE.glob("v*.yaml")):
        config = composed(path.stem)
        assert config["instanovo_model"] in published["transformer"], path.name
        assert config["instanovo_plus_model"] in published["diffusion"], path.name


def test_there_is_no_unversioned_default() -> None:
    """Every release has its own config, nothing is called `default`."""
    assert not (INFERENCE / "default.yaml").exists()


def test_the_unit_test_configs_predict_with_the_upcoming_release_and_test_checkpoints() -> None:
    """The unit-test configs inherit the newest version's config and load only the test checkpoints."""
    for name in ("unit_test", "pipeline_unit_test"):
        config = composed(name)
        assert config["instanovo_model"].startswith("tests/instanovo_test_resources/")
        assert config["instanovo_plus_model"].startswith("tests/instanovo_test_resources/")
    assert "  - v1.3.0" in (INFERENCE / "unit_test.yaml").read_text()
    assert "  - v1.3.0" in (INFERENCE / "pipeline_unit_test.yaml").read_text()

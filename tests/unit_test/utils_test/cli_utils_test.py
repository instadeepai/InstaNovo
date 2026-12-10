"""The option handling the three predict commands share."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra.errors import MissingConfigException
from omegaconf import OmegaConf

from instanovo.constants import DEFAULT_INFERENCE_CONFIG_PATH, DEFAULT_TRAIN_CONFIG_PATH
from instanovo.utils.cli_utils import apply_data_path, apply_output_path, compose_config, compose_inference_config, resolve_config_dir


def test_an_output_path_from_the_config_gets_its_directory(tmp_path: Path) -> None:
    """A config-file `output_path` into a missing directory has it created, as `--output-path` does."""
    config = OmegaConf.create({"output_path": str(tmp_path / "new" / "predictions.csv"), "denovo": True})
    apply_output_path(config, None)
    assert (tmp_path / "new").is_dir()


def test_the_flag_overrides_the_config(tmp_path: Path) -> None:
    """`--output-path` replaces the config's value, and its directory is created."""
    config = OmegaConf.create({"output_path": "elsewhere.csv", "denovo": True})
    apply_output_path(config, tmp_path / "out" / "predictions.csv")
    assert config.output_path == str(tmp_path / "out" / "predictions.csv")
    assert (tmp_path / "out").is_dir()


def test_de_novo_mode_needs_an_output_path() -> None:
    """De novo predictions have nowhere to go without an output path."""
    with pytest.raises(ValueError, match="Expected 'output_path' but found None in denovo mode"):
        apply_output_path(OmegaConf.create({"output_path": None, "denovo": True}), None)


def test_evaluation_mode_needs_no_output_path() -> None:
    """Outside de novo mode the predictions are only scored, so no output path is fine."""
    apply_output_path(OmegaConf.create({"output_path": None, "denovo": False}), None)


def test_a_glob_must_match_something(tmp_path: Path) -> None:
    """A `--data-path` glob that matches no file is rejected before any loading."""
    with pytest.raises(ValueError, match="doesn't correspond to any file"):
        apply_data_path(OmegaConf.create({"data_path": None}), str(tmp_path / "*.mgf"))


def test_a_data_path_is_required() -> None:
    """Neither the flag nor the config giving a data path is an error."""
    with pytest.raises(ValueError, match="Expected 'data_path' but found None"):
        apply_data_path(OmegaConf.create({"data_path": None}), None)


_OWN_CONFIG = """\
defaults:
  - instanovo
  - _self_

hydra:
  searchpath:
    - pkg://instanovo.configs

learning_rate: 1.0e-6
"""


def _own_configs(root: Path) -> Path:
    """A project config directory holding one config that starts from the packaged `instanovo` config."""
    configs = root / "my_configs"
    configs.mkdir()
    (configs / "my_finetune.yaml").write_text(_OWN_CONFIG)
    return configs


def test_an_absolute_config_path_is_read(tmp_path: Path) -> None:
    """An absolute `--config-path` is that directory, and its config can build on the packaged ones."""
    configs = _own_configs(tmp_path)
    config = compose_config(config_path=str(configs), config_name="my_finetune", overrides=["+finetune=default"])
    assert config.learning_rate == 1.0e-6
    assert config.finetune.unfreeze_format == "start_epoch"
    assert "dataset" in config


def test_a_relative_config_path_is_read_from_the_current_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative `--config-path` is read from where the command runs."""
    _own_configs(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert resolve_config_dir("my_configs") == (tmp_path / "my_configs").resolve()
    assert compose_config(config_path="my_configs", config_name="my_finetune").learning_rate == 1.0e-6


def test_the_packaged_configs_do_not_depend_on_the_current_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A `configs` directory next to the current one doesn't replace the packaged configs."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    assert compose_config(config_path=DEFAULT_TRAIN_CONFIG_PATH, config_name="instanovo").run_name == "instanovo"
    assert compose_inference_config().instanovo_model


def test_a_path_relative_to_the_cli_module_still_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`../configs` and `../configs/inference`, once the only way to name the packaged configs, still name them."""
    monkeypatch.chdir(tmp_path)
    assert resolve_config_dir("../configs") == Path(DEFAULT_TRAIN_CONFIG_PATH)
    assert resolve_config_dir("../configs/inference") == Path(DEFAULT_INFERENCE_CONFIG_PATH)


def test_a_missing_config_directory_names_where_it_looked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A directory found nowhere stops with the places it was looked for."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(MissingConfigException, match="nowhere"):
        resolve_config_dir("nowhere")
    with pytest.raises(MissingConfigException, match="Primary config directory not found"):
        resolve_config_dir(str(tmp_path / "absent"))

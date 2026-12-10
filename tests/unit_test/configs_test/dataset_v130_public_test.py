"""dataset=v1.3.0_public reads the files `make download_v1.3.0_data` downloads, and is otherwise dataset/v1.3.0.yaml."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

ROOT = Path(__file__).resolve().parents[3]


def _datasets(monkeypatch: pytest.MonkeyPatch) -> tuple[DictConfig, DictConfig]:
    monkeypatch.setenv("INSTANOVO_DATA_DIR", "/data/hf")
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "instanovo" / "configs")):
        internal = compose(config_name="instanovo_v1.3.0").dataset
        public = compose(config_name="instanovo_v1.3.0", overrides=["dataset=v1.3.0_public"]).dataset
    return internal, public


def test_public_dataset_config_differs_from_v130_only_in_its_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """The public config reads train/ and one validation file per set, and keeps every other v1.3.0 setting."""
    internal, public = _datasets(monkeypatch)
    assert public.train_path == "/data/hf/instanovo_v1.3.0/train/part-*.parquet"
    assert set(public.valid_path) == set(internal.valid_path)
    for name, path in public.valid_path.items():
        assert path == f"/data/hf/instanovo_v1.3.0/validation/{name}.parquet"
    other = set(internal) - {"train_path", "valid_path", "exclude_rows_path"}
    assert {key: public[key] for key in other} == {key: internal[key] for key in other}


def test_public_dataset_config_leaves_out_no_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """train/ holds only the rows v1.3.0 trained on, so the public config has no exclusion list."""
    internal, public = _datasets(monkeypatch)
    assert internal.exclude_rows_path
    assert public.exclude_rows_path is None


def test_the_registry_and_the_download_read_one_commit() -> None:
    """The registry pin in dataset/v1.3.0.yaml and V130_DATA_COMMIT in the Makefile name the same commit."""
    config = (ROOT / "instanovo" / "configs" / "dataset" / "v1.3.0.yaml").read_text()
    registry = re.search(r"^peptide_registry: hf://datasets/InstaDeepAI/InstaNovo-data@([0-9a-f]{40})/peptide_registry\.parquet$", config, re.M)
    makefile = re.search(r"^V130_DATA_COMMIT \?= ([0-9a-f]{40})$", (ROOT / "Makefile").read_text(), re.M)
    assert registry is not None
    assert makefile is not None
    assert registry.group(1) == makefile.group(1)

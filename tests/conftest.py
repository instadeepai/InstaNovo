from __future__ import annotations

import os
import random
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
import yaml
from accelerate.state import AcceleratorState
from hydra import compose, initialize
from jaxtyping import install_import_hook
from omegaconf import DictConfig

# Check every jaxtyping shape annotation in instanovo at call time, in tests only. The hook applies to modules
# imported after it, so it has to come before the instanovo imports below.
import tests.typecheck  # noqa: E402, F401  (jaxtyping finds the checker by attribute lookup on the package)

install_import_hook("instanovo", "tests.typecheck.typecheck")

from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus  # noqa: E402
from instanovo.inference.diffusion import DiffusionDecoder  # noqa: E402
from instanovo.inference.knapsack_beam_search import KnapsackBeamSearchDecoder  # noqa: E402
from instanovo.transformer.model import InstaNovo  # noqa: E402
from instanovo.transformer.predict import _setup_knapsack  # noqa: E402
from instanovo.utils.device_handler import check_device  # noqa: E402
from instanovo.utils.residues import ResidueSet  # noqa: E402
from tests.residue_masses import residue_masses  # noqa: E402

# Add the root directory to the PYTHONPATH
# This allows pytest to find the modules for testing
root_dir = os.path.dirname(os.path.dirname(__file__))
sys.path.append(root_dir)

TEST_RESOURCES = Path(__file__).parent / "instanovo_test_resources"


def pytest_sessionstart(session: pytest.Session) -> None:
    """Fail the GPU CI run when CUDA is missing, instead of skipping every GPU-only test."""
    if os.environ.get("INSTANOVO_REQUIRE_CUDA") == "1" and not torch.cuda.is_available():
        raise pytest.UsageError("INSTANOVO_REQUIRE_CUDA=1, but torch.cuda.is_available() is False.")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip the data pipeline's tests on Windows.

    The pipeline runs on Linux against S3, so it builds and compares paths as POSIX strings, such as
    ``f"{directory}/train_0.parquet"``. On Windows those strings do not match the paths the tests write.
    """
    if sys.platform != "win32":
        return
    skip = pytest.mark.skip(reason="the data pipeline runs on Linux and treats paths as POSIX strings")
    for item in items:
        if item.path.name.startswith("data_pipeline_"):
            item.add_marker(skip)


def reset_seed(seed: int = 42) -> None:
    """Function to reset seeds."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


@pytest.fixture()
def _reset_seed() -> None:
    """A pytest fixture to reset the seeds at the start of relevant tests."""
    reset_seed()


@pytest.fixture(autouse=True)
def _end_active_mlflow_runs() -> Any:
    """End any MLflow run a test leaves active, so it can't log into or be ended by later tests."""
    yield
    from mlflow.tracking.fluent import active_run, end_run

    while active_run() is not None:
        end_run()


@pytest.fixture(autouse=True)
def _fresh_accelerator_state() -> Iterator[None]:
    """Each test starts without accelerate's process-wide state.

    An Accelerator keeps its device choice for the whole process. On Apple silicon one test can
    train on MPS and the next ask for the CPU, which accelerate refuses while the old state is set.
    """
    AcceleratorState._reset_state(reset_partial_state=True)
    yield
    AcceleratorState._reset_state(reset_partial_state=True)


@pytest.fixture(scope="session")
def checkpoints_dir() -> str:
    """A pytest fixture to create and provide the absolute path of a 'checkpoints' directory.

    Ensures the directory exists for storing checkpoint files during the test session.
    """
    checkpoints_dir = "checkpoints"
    os.makedirs(checkpoints_dir, exist_ok=True)
    return os.path.abspath(checkpoints_dir)


def _compose(config_path: str, config_name: str) -> DictConfig:
    with initialize(version_base=None, config_path=config_path):
        return compose(config_name=config_name)


@pytest.fixture()
def instanovo_config(tmp_path: Path) -> DictConfig:
    """The Hydra config for training InstaNovo, saving into the test's temporary directory."""
    cfg = _compose("../instanovo/configs", "instanovo_unit_test")
    cfg.model_save_folder_path = str(tmp_path / "train_test")
    return cfg


@pytest.fixture()
def instanovo_inference_config(tmp_path: Path, knapsack_dir: str) -> DictConfig:
    """The Hydra config for InstaNovo inference, writing predictions into the test's temporary directory."""
    cfg = _compose("../instanovo/configs/inference", "unit_test")
    cfg.output_path = str(tmp_path / "test_sample_preds.csv")
    cfg.knapsack_path = knapsack_dir
    return cfg


@pytest.fixture()
def instanovoplus_config(tmp_path: Path) -> DictConfig:
    """The Hydra config for training InstaNovo+, saving into the test's temporary directory."""
    cfg = _compose("../instanovo/configs", "instanovoplus_unit_test")
    cfg.model_save_folder_path = str(tmp_path / "diffusion_train_test")
    return cfg


@pytest.fixture()
def instanovoplus_inference_config(tmp_path: Path) -> DictConfig:
    """The Hydra config for InstaNovo+ inference, writing predictions into the test's temporary directory."""
    cfg = _compose("../instanovo/configs/inference", "instanovoplus_unit_test")
    cfg.output_path = str(tmp_path / "instanovoplus_test_sample_preds.csv")
    return cfg


def _snapshot(directory: Path) -> dict[str, tuple[int, int]]:
    """Map every path under `directory` to its size and modification time."""
    snapshot = {}
    for parent, dirnames, filenames in os.walk(directory):
        for name in dirnames + filenames:
            entry = Path(parent) / name
            stat = entry.lstat()
            snapshot[str(entry.relative_to(directory))] = (stat.st_size, stat.st_mtime_ns)
    return snapshot


@pytest.fixture(scope="session", autouse=True)
def _test_resources_stay_unchanged() -> Iterator[None]:
    """Fail the session if any test added, removed or modified a file in the downloaded test resources.

    Tests read those resources and write their outputs into temporary directories. Names, sizes and
    modification times are compared rather than file contents, which would mean hashing the whole bundle.
    """
    if not TEST_RESOURCES.is_dir():
        yield
        return
    before = _snapshot(TEST_RESOURCES)
    yield
    after = _snapshot(TEST_RESOURCES)
    added = sorted(after.keys() - before.keys())
    removed = sorted(before.keys() - after.keys())
    modified = sorted(name for name in before.keys() & after.keys() if before[name] != after[name])
    if added or removed or modified:
        pytest.fail(
            f"Tests changed {TEST_RESOURCES}, which must stay read-only; write outputs to tmp_path instead. "
            f"Added: {added}. Removed: {removed}. Modified: {modified}.",
            pytrace=False,
        )


@pytest.fixture(scope="session")
def dir_paths() -> tuple[str, str]:
    """A pytest fixture that returns the root and data directories."""
    root_dir = "tests/instanovo_test_resources"
    data_dir = os.path.join(root_dir, "example_data")
    return root_dir, data_dir


@pytest.fixture(scope="session")
def instanovo_checkpoint(dir_paths: tuple[str, str]) -> str:
    """A pytest fixture that returns the InstaNovo model checkpoint used."""
    root_dir, _ = dir_paths
    return os.path.join(root_dir, "model.ckpt")


@pytest.fixture(scope="session")
def instanovoplus_checkpoint(dir_paths: tuple[str, str]) -> str:
    """A pytest fixture that returns the InstaNovo+ model checkpoint used."""
    root_dir, _ = dir_paths
    return os.path.join(root_dir, "instanovoplus/model_latest.ckpt")


@pytest.fixture(scope="session")
def instanovo_model(
    instanovo_checkpoint: str,
) -> tuple[Any, Any]:
    """A pytest fixture that returns the InstaNovo model and config used."""
    model, config = InstaNovo.load(
        path=instanovo_checkpoint, override_config={"peak_embedding_dtype": "float32"} if torch.backends.mps.is_available() else None
    )
    device = check_device()
    model = model.to(device).eval()
    return model, config


@pytest.fixture(scope="session")
def instanovoplus_model(
    instanovoplus_checkpoint: str,
) -> tuple[InstaNovoPlus, DictConfig, DiffusionDecoder]:
    """A pytest fixture to load an InstaNovo+ model from a specified checkpoint."""
    diffusion_model, config = InstaNovoPlus.load(
        instanovoplus_checkpoint, override_config={"peak_embedding_dtype": "float32"} if torch.backends.mps.is_available() else None
    )
    device = check_device()
    diffusion_model = diffusion_model.to(device).eval()
    diffusion_decoder = DiffusionDecoder(model=diffusion_model)
    return diffusion_model, config, diffusion_decoder


@pytest.fixture(scope="session")
def residue_set(instanovo_model: tuple[Any, Any]) -> Any:
    """A pytest fixture to return the model's residue set used."""
    model, _ = instanovo_model
    return model.residue_set


def _load_residue_config(name: str) -> dict[str, float]:
    with open(os.path.join(root_dir, "instanovo", "configs", "residues", f"{name}.yaml")) as f:
        residues: dict[str, float] = yaml.safe_load(f)["residues"]
    return residues


@pytest.fixture(scope="session")
def extended_residue_set() -> ResidueSet:
    """The v1.3.0 vocabulary, which has the composite token [UNIMOD:5][UNIMOD:385]."""
    return ResidueSet(residue_masses=_load_residue_config("v1.3.0"))


@pytest.fixture(scope="session")
def default_residue_set() -> ResidueSet:
    """The v1.2.0 vocabulary, which spells carbamylation + NH3 loss as two tokens."""
    return ResidueSet(residue_masses=_load_residue_config("v1.2.0"))


@pytest.fixture(scope="session")
def instanovo_output_path(dir_paths: tuple[str, str]) -> str:
    """A pytest fixture to load the pre-computed InstaNovo model predictions."""
    root_dir, _ = dir_paths
    return root_dir + "/predictions.csv"


@pytest.fixture(scope="session")
def instanovo_output(dir_paths: tuple[str, str]) -> pl.DataFrame:
    """A pytest fixture to load the pre-computed InstaNovo model predictions."""
    root_dir, _ = dir_paths
    return pl.read_csv(os.path.join(root_dir, "predictions.csv"))


@pytest.fixture(scope="session")
def knapsack_dir(dir_paths: tuple[str, str], request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> str:
    """The absolute path of the knapsack shipped with the test resources.

    If the resources lack it, a knapsack is built into a directory of its own and that path is returned.
    """
    root_dir, _ = dir_paths
    shipped = os.path.abspath(os.path.join(root_dir, "example_knapsack"))
    if os.path.exists(shipped):
        return shipped
    model, _ = request.getfixturevalue("instanovo_model")
    built = str(tmp_path_factory.mktemp("knapsack") / "example_knapsack")
    _setup_knapsack(model).save(path=built)
    return built


@pytest.fixture(scope="session")
def setup_knapsack_decoder(instanovo_model: tuple[Any, Any], knapsack_dir: str) -> KnapsackBeamSearchDecoder:
    """A pytest fixture to create a Knapsack object."""
    model, _ = instanovo_model
    return KnapsackBeamSearchDecoder.from_file(model=model, path=knapsack_dir)


@pytest.fixture(scope="session")
def n_terminal_biased_model(extended_residue_set: ResidueSet) -> InstaNovo:
    """A tiny InstaNovo on the v1.3.0 vocabulary that ignores its input.

    Its logits are a fixed bias that prefers N-terminal tokens over G over everything else, so a
    decoder returns them wherever its constraints allow.
    """
    torch.manual_seed(0)
    model = InstaNovo(
        residue_set=extended_residue_set,
        dim_model=16,
        n_head=2,
        dim_feedforward=16,
        encoder_layers=1,
        decoder_layers=1,
        dropout=0.0,
        peak_embedding_dtype=torch.float32,
    )
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
        model.head.bias[extended_residue_set.residue_to_index["[UNIMOD:5][UNIMOD:385]"]] = 10.0
        model.head.bias[extended_residue_set.residue_to_index["[UNIMOD:385]"]] = 9.0
        model.head.bias[extended_residue_set.residue_to_index["G"]] = 5.0
    model.eval()
    return model


@pytest.fixture
def small_instanovo_checkpoint(tmp_path: Path) -> Callable[..., str]:
    """Save a tiny InstaNovo checkpoint, with some keys dropped or added, and return its path."""

    def save(drop: tuple[str, ...] = (), extra: tuple[str, ...] = ()) -> str:
        residues = residue_masses("G", "A", "S")
        config: dict[str, Any] = {
            "dim_model": 16,
            "n_head": 2,
            "dim_feedforward": 32,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "dropout": 0.0,
            "max_charge": 3,
        }
        state = {key: value for key, value in InstaNovo(ResidueSet(residues), **config).state_dict().items() if key not in drop}
        state.update({key: torch.zeros(1) for key in extra})
        checkpoint = tmp_path / f"instanovo_{len(drop)}_{len(extra)}.ckpt"
        torch.save({"config": config, "residues": residues, "state_dict": state}, checkpoint)
        return str(checkpoint)

    return save

import ast
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
import pytest
from omegaconf import OmegaConf

from instanovo.common.dataset import DataProcessor
from instanovo.common.trainer import AccelerateDeNovoTrainer
from instanovo.utils import peptide_registry
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.peptide_registry import HF_DATASET_PATH, REGISTRY_FILENAME, fetch_registry, find_held_out_peptides, registry_key
from instanovo.utils.s3 import S3FileHandler

SEQUENCES = [
    "PEPTIDEK",
    "M[UNIMOD:35]PEPTIDEK",
    "[UNIMOD:1]-AC[UNIMOD:4]DEFGHIK",
    "S(+79.97)AAK",
    "IILK",
    "(+25.98)LLLK",
]


@pytest.fixture
def registry(tmp_path: Path) -> str:
    """A registry with one peptide per split, keyed like the published one."""
    path = tmp_path / REGISTRY_FILENAME
    pl.DataFrame({"peptide": ["AAAAK", "PEPTLDEK", "ACDEFGHLK"], "split": ["train", "validation", "test"]}).write_parquet(path)
    return str(path)


def _keys(sequences: list[str]) -> list[str]:
    keys: list[str] = pl.Series(sequences).to_frame("sequence").select(registry_key(pl.col("sequence")))["sequence"].to_list()
    return keys


def test_registry_key_matches_remove_modifications() -> None:
    """For UNIMOD and mass-delta notation, the key is the one used everywhere else."""
    assert _keys(SEQUENCES) == [DataProcessor.remove_modifications(sequence) for sequence in SEQUENCES]


def test_registry_key_drops_named_modifications() -> None:
    """Letters inside a bracketed modification are not residues."""
    assert _keys(["[Acetyl]-PEPTIDEK", "M(Oxidation)AK", "pepTIDEK"]) == ["PEPTLDEK", "MAK", "TLDEK"]


def test_held_out_peptides_ignore_modifications_and_isoleucine(registry: str) -> None:
    """A training peptide matches its registry entry with modifications removed and I read as L."""
    overlap = find_held_out_peptides(pl.Series(["AAAAK", "M[UNIMOD:35]AAAK", "PEPTIDEK", "AC[UNIMOD:4]DEFGHIK"]), registry)
    assert overlap.held_out == ["ACDEFGHLK", "PEPTLDEK"]
    assert overlap.num_peptides == 4
    assert overlap.num_registered == 3
    assert overlap.num_unregistered == 1
    assert overlap.unregistered_examples == ["MAAAK"]


def test_no_held_out_peptides(registry: str) -> None:
    """Training peptides in the train split, or not in the registry, are fine."""
    overlap = find_held_out_peptides(pl.Series(["AAAAK", "KKKK"]), registry)
    assert overlap.held_out == []
    assert overlap.num_registered == 1


def test_fetch_registry_downloads_only_the_registry_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An hf:// path downloads that one file from the dataset repo, at the pinned revision, and records the commit."""
    cached = tmp_path / "snapshots" / "0b8c031d" / REGISTRY_FILENAME
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"registry")
    calls: list[dict[str, Any]] = []

    def fake_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(cached)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    registry = fetch_registry("hf://datasets/InstaDeepAI/InstaNovo@0b8c031d/peptide_registry.parquet")

    assert calls == [{"repo_id": "InstaDeepAI/InstaNovo", "filename": REGISTRY_FILENAME, "repo_type": "dataset", "revision": "0b8c031d"}]
    assert registry.path == str(cached)
    assert registry.revision == "0b8c031d"
    assert registry.sha256 == hashlib.sha256(b"registry").hexdigest()


def test_registry_module_never_downloads_the_whole_repo() -> None:
    """The dataset repo also holds the spectra (about a terabyte), so nothing may fetch all of it."""
    tree = ast.parse(inspect.getsource(peptide_registry))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert not names & {"snapshot_download", "HfFileSystem", "load_dataset"}


def test_fetch_registry_failure_says_how_to_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without network the error says how to use a local copy or skip the check."""

    def offline(**kwargs: Any) -> str:
        raise OSError("no network")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", offline)
    with pytest.raises(RuntimeError, match="peptide_registry` to a local copy, or to null"):
        fetch_registry("hf://datasets/InstaDeepAI/InstaNovo/peptide_registry.parquet")


def test_local_registry_is_used_as_is(registry: str) -> None:
    """A local path needs no download, and is identified by the hash of its contents."""
    local = fetch_registry(registry, S3FileHandler(verbose=False))
    assert local.path == registry
    assert local.revision is None
    assert local.sha256 == hashlib.sha256(Path(registry).read_bytes()).hexdigest()


def test_default_dataset_config_pins_the_registry_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    """The v1.3.0 training data is checked against a fixed registry commit.

    ``INSTANOVO_PEPTIDE_REGISTRY_UNREGISTERED=error`` turns training peptides missing from the registry into an error.
    """
    datasets = Path(__file__).resolve().parents[3] / "instanovo" / "configs" / "dataset"
    config = OmegaConf.merge(OmegaConf.load(datasets / "base.yaml"), OmegaConf.load(datasets / "v1.3.0.yaml"))
    match = HF_DATASET_PATH.match(config.peptide_registry)
    assert match is not None and match["revision"] is not None and len(match["revision"]) == 40

    monkeypatch.delenv("INSTANOVO_PEPTIDE_REGISTRY_UNREGISTERED", raising=False)
    assert config.peptide_registry_unregistered == "warn"
    monkeypatch.setenv("INSTANOVO_PEPTIDE_REGISTRY_UNREGISTERED", "error")
    assert config.peptide_registry_unregistered == "error"


def _train_sdf(sequences: list[str]) -> SpectrumDataFrame:
    n = len(sequences)
    return SpectrumDataFrame(
        pl.DataFrame(
            {
                "mz_array": [[100.0, 200.0]] * n,
                "intensity_array": [[1.0, 1.0]] * n,
                "precursor_mz": [500.0] * n,
                "precursor_charge": [2] * n,
                "sequence": sequences,
            }
        ),
        is_annotated=True,
    )


def _check(sequences: list[str], registry_source: str, unregistered: str = "warn") -> SimpleNamespace:
    trainer = SimpleNamespace(accelerator=SimpleNamespace(is_main_process=True), s3=S3FileHandler(verbose=False))
    AccelerateDeNovoTrainer.check_peptide_registry(cast(AccelerateDeNovoTrainer, trainer), _train_sdf(sequences), registry_source, unregistered)
    return trainer


def test_trainer_stops_on_held_out_training_peptides(registry: str) -> None:
    """Training stops when a training peptide is a validation or test peptide."""
    with pytest.raises(ValueError, match="1 training peptides are validation or test peptides.*PEPTLDEK"):
        _check(["AAAAK", "PEPTIDEK"], registry)


def test_trainer_continues_without_held_out_training_peptides(registry: str) -> None:
    """Training continues when no training peptide is held out, and records the registry it checked against."""
    trainer = _check(["AAAAK", "KKKK"], registry)
    params = trainer._peptide_registry_params
    assert params["dataset.peptide_registry.source"] == registry
    assert len(params["dataset.peptide_registry.sha256"]) == 64
    assert params["dataset.peptide_registry.training_peptides"] == 2
    assert params["dataset.peptide_registry.unregistered"] == 1


def test_unregistered_training_peptides_can_stop_training(registry: str) -> None:
    """Training peptides missing from the registry are a warning, or an error when asked."""
    _check(["AAAAK", "KKKK"], registry, unregistered="warn")
    with pytest.raises(ValueError, match="1 of 2 training peptides are not in the peptide registry.*KKKK.*predates"):
        _check(["AAAAK", "KKKK"], registry, unregistered="error")
    _check(["AAAAK"], registry, unregistered="error")


def test_unknown_unregistered_action_is_rejected(registry: str) -> None:
    """A misspelt action fails rather than silently warning."""
    with pytest.raises(ValueError, match="peptide_registry_unregistered"):
        _check(["AAAAK"], registry, unregistered="raise")


def test_trainer_reports_a_missing_registry(tmp_path: Path) -> None:
    """A registry that cannot be read stops training rather than skipping the check."""
    with pytest.raises(FileNotFoundError):
        _check(["AAAAK"], str(tmp_path / "missing.parquet"))


def test_unique_sequences_series_matches_the_set(tmp_path: Path) -> None:
    """The polars Series holds the same sequences as `get_unique_sequences`, in lazy and in-memory mode."""
    _train_sdf(["AAAK", "PEPTIDEK", "AAAK"]).to_polars(return_lazy=False).write_parquet(tmp_path / "train-0000.parquet")
    _train_sdf(["PEPTIDEK", "M[UNIMOD:35]AAK"]).to_polars(return_lazy=False).write_parquet(tmp_path / "train-0001.parquet")
    for lazy in (True, False):
        sdf = SpectrumDataFrame.load(str(tmp_path / "train-*.parquet"), lazy=lazy, is_annotated=True)
        series = sdf.get_unique_sequences_series()
        assert sorted(series.to_list()) == ["AAAK", "M[UNIMOD:35]AAK", "PEPTIDEK"]
        assert set(series.to_list()) == sdf.get_unique_sequences()

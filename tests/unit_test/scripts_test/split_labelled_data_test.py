"""`scripts/splitting/split_labelled_data.py` keeps the peptide registry in step with the training check."""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import polars as pl
import pytest

from instanovo.utils.peptide_registry import REGISTRY_FILENAME, find_held_out_peptides, registry_key

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "splitting" / "split_labelled_data.py"


@pytest.fixture(scope="module")
def splitting() -> ModuleType:
    """The script, loaded from its path."""
    spec = importlib.util.spec_from_file_location("split_labelled_data", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _spectra(sequences: list[str]) -> pl.DataFrame:
    n = len(sequences)
    return pl.DataFrame(
        {
            "sequence": sequences,
            "precursor_mz": [500.0] * n,
            "precursor_charge": [2] * n,
            "retention_time": [100.0] * n,
            "lower_offset": [1.0] * n,
            "mz_array": [[100.0, 200.0]] * n,
            "intensity_array": [[1.0, 0.5]] * n,
        },
        schema_overrides={"intensity_array": pl.List(pl.Float32)},
    )


def _registry(splitting: ModuleType, directory: Path, splits: dict[str, set[str]]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    splitting.save_registry({name: set(peptides) for name, peptides in splits.items()}, directory / REGISTRY_FILENAME)
    return directory


def test_script_uses_the_training_key(splitting: ModuleType, tmp_path: Path) -> None:
    """The script keys peptides exactly as the training check does, I written as L included."""
    sequences = ["PEPTIDEK", "M[UNIMOD:35]PEPTIDEK", "[UNIMOD:1]-AC[UNIMOD:4]DEFGHIK", "(+25.98)IILK"]
    path = tmp_path / "data.parquet"
    _spectra(sequences).write_parquet(path)

    collected = splitting.collect_unique_peptides([str(path)])

    expected = set(pl.Series(sequences).to_frame("sequence").select(registry_key(pl.col("sequence")))["sequence"])
    assert collected == expected
    assert not any("I" in peptide for peptide in collected)


def test_new_peptides_get_a_split_and_existing_ones_keep_theirs(splitting: ModuleType) -> None:
    """Assigning new peptides never moves a registered peptide to another split."""
    existing = {"train": {"AAAK"}, "test": {"CCCK"}, "valid": {"DDDK"}}
    new = {"".join(residues) + "K" for residues in itertools.product("EFGHW", repeat=3)}
    updated, added = splitting.assign_new_peptides(new | {"AAAK", "CCCK", "DDDK"}, {k: set(v) for k, v in existing.items()})

    for split, peptides in existing.items():
        assert peptides <= updated[split]
    assert set().union(*updated.values()) == new | {"AAAK", "CCCK", "DDDK"}
    assert sum(added.values()) == len(new)
    assert not (updated["train"] & updated["test"]) and not (updated["train"] & updated["valid"])


def test_registry_round_trips_in_the_published_schema(splitting: ModuleType, tmp_path: Path) -> None:
    """The saved registry has the `peptide`/`split` schema the training check reads, with `validation`."""
    registry_dir = _registry(splitting, tmp_path / "registry", {"train": {"AAAK"}, "test": {"CCCK"}, "valid": {"DDDK"}})

    saved = pl.read_parquet(registry_dir / REGISTRY_FILENAME)
    assert saved.columns == ["peptide", "split"]
    assert set(saved["split"]) == {"train", "test", "validation"}

    _, loaded = splitting.load_peptide_registry(str(registry_dir))
    assert loaded == {"train": {"AAAK"}, "test": {"CCCK"}, "valid": {"DDDK"}}


def test_split_output_passes_the_training_check(splitting: ModuleType, tmp_path: Path) -> None:
    """After the script adds new data, its training split has no held-out or unregistered peptides."""
    registry_dir = _registry(splitting, tmp_path / "registry", {"train": {"AAAK"}, "test": {"CCCK"}, "valid": {"DDDK"}})
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    new_peptides = ["".join(residues) + "K" for residues in itertools.product("GSTVW", repeat=3)]
    sequences = ["AAAK", "CCCK", "DDDK", "M[UNIMOD:35]EEIK", *new_peptides]
    _spectra(sequences).write_parquet(input_dir / "data.parquet")
    output_dir = tmp_path / "output"

    splitting.process_directories(
        input_dirs=[str(input_dir)],
        output_dir=str(output_dir),
        rows_per_file=1_000,
        registry_dir=str(registry_dir),
        mode=splitting.Mode.BOTH,
        upload_to_hf=False,
    )

    registry = str(output_dir / REGISTRY_FILENAME)
    train = pl.concat([pl.read_parquet(path) for path in output_dir.glob("train_*.parquet")])
    overlap = find_held_out_peptides(train["sequence"], registry)
    assert overlap.held_out == []
    assert overlap.num_unregistered == 0
    assert "AAAK" in set(train["sequence"])
    assert not set(train["sequence"]) & {"CCCK", "DDDK"}


def test_upload_reports_the_commit_to_pin(splitting: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: Any) -> None:
    """After an upload the script prints the `dataset.peptide_registry` line for the new commit."""

    class FakeApi:
        def upload_file(self, **kwargs: Any) -> Any:
            assert kwargs["path_in_repo"] == REGISTRY_FILENAME
            assert kwargs["repo_type"] == "dataset"
            return type("Commit", (), {"oid": "abc123"})()

    monkeypatch.setattr(splitting, "HfApi", FakeApi)
    with caplog.at_level("INFO"):
        splitting.save_registry({"train": {"AAAK"}, "test": set(), "valid": set()}, tmp_path / REGISTRY_FILENAME, upload_to_hf=True)
    assert "peptide_registry: hf://datasets/InstaDeepAI/InstaNovo-data@abc123/peptide_registry.parquet" in caplog.text


def test_saving_keeps_the_training_releases(splitting: ModuleType, tmp_path: Path) -> None:
    """Each peptide keeps the releases that trained on it, and a new peptide gets an empty list."""
    previous = pl.DataFrame({"peptide": ["AAAK", "CCCK"], "split": ["train", "train"], "training_releases": [["1.2.0", "1.3.0"], ["1.3.0"]]})
    path = tmp_path / REGISTRY_FILENAME
    splitting.save_registry({"train": {"AAAK", "NEWK"}, "test": {"CCCK"}, "valid": set()}, path, previous=previous)
    saved = {peptide: (split, releases) for peptide, split, releases in pl.read_parquet(path).iter_rows()}
    assert saved == {"AAAK": ("train", ["1.2.0", "1.3.0"]), "NEWK": ("train", []), "CCCK": ("test", ["1.3.0"])}


def test_output_dir_with_earlier_split_files_is_refused(splitting: ModuleType, tmp_path: Path) -> None:
    """Splitting into a directory that already holds split files fails before writing anything."""
    registry_dir = _registry(splitting, tmp_path / "registry", {"train": {"AAAK"}, "test": set(), "valid": set()})
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _spectra(["AAAK"]).write_parquet(input_dir / "data.parquet")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "valid_3.parquet").write_bytes(b"from an earlier run")

    with pytest.raises(FileExistsError, match="valid_3.parquet"):
        splitting.process_directories(
            input_dirs=[str(input_dir)],
            output_dir=str(output_dir),
            rows_per_file=1_000,
            registry_dir=str(registry_dir),
            mode=splitting.Mode.BOTH,
            upload_to_hf=False,
        )
    assert sorted(path.name for path in output_dir.iterdir()) == ["valid_3.parquet"]


def test_failed_upload_raises(splitting: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed registry upload fails the run instead of only logging the error."""

    class FailingApi:
        def upload_file(self, **kwargs: Any) -> Any:
            raise ConnectionError("network down")

    monkeypatch.setattr(splitting, "HfApi", FailingApi)
    with pytest.raises(RuntimeError, match="failed") as excinfo:
        splitting.save_registry({"train": {"AAAK"}, "test": set(), "valid": set()}, tmp_path / REGISTRY_FILENAME, upload_to_hf=True)
    assert isinstance(excinfo.value.__cause__, ConnectionError)
    assert (tmp_path / REGISTRY_FILENAME).exists()


@pytest.mark.parametrize(
    ("label", "linked"),
    [
        ("VN[UNIMOD:7]GTLLDGTQVLK", ["VDGTLLDGTQVLK"]),
        ("SYELPDGQ[UNIMOD:7]VLTLGNER", ["SYELPDGEVLTLGNER"]),
        ("AN[UNIMOD:7]QN(+.98)K", ["ADQDK"]),
        ("Q[UNIMOD:28]LLK", ["ELLK"]),
        ("E[UNIMOD:27]ILK", ["QLLK"]),
        ("[UNIMOD:1]-Q[UNIMOD:28]N[UNIMOD:7]K", ["QDK", "ENK"]),
        ("VNGTLLDGTQVLK", []),
        ("M[UNIMOD:35]PEPTIDEK", []),
        ("PEPQ[UNIMOD:28]K", []),
    ],
)
def test_linked_keys(splitting: ModuleType, label: str, linked: list[str]) -> None:
    """A deamidation or an N-terminal pyro-glu links the backbones that are one molecule, unmodified N and Q link nothing."""
    assert sorted(splitting.linked_keys(label)) == sorted(linked)


def test_registered_linked_backbones_move_to_the_evaluation_side(splitting: ModuleType) -> None:
    """Linked backbones in different splits end up in one: test if any is in test, else validation."""
    splits = {"train": {"VDGK", "ELLK", "AAAK", "CCDK"}, "valid": {"CCNK"}, "test": {"VNGK", "WWWK"}}
    links = [("VNGK", "VDGK"), ("QLLK", "ELLK"), ("CCNK", "CCDK")]

    moved = splitting.apply_links(splits, links)

    assert splits == {"train": {"ELLK", "AAAK"}, "valid": {"CCNK", "CCDK"}, "test": {"VNGK", "VDGK", "WWWK"}}
    assert moved == {("train", "test"): 1, ("train", "valid"): 1}


def test_homologues_without_a_linking_label_stay_apart(splitting: ModuleType, tmp_path: Path) -> None:
    """An N and a D backbone in different splits stay there unless a label links them."""
    registry_dir = _registry(splitting, tmp_path / "registry", {"train": {"SVDYGKK"}, "test": {"SVNYGKK"}, "valid": set()})
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _spectra(["SVDYGKK", "SVNYGKK"]).write_parquet(input_dir / "data.parquet")
    output_dir = tmp_path / "output"

    splitting.process_directories(
        input_dirs=[str(input_dir)],
        output_dir=str(output_dir),
        rows_per_file=1_000,
        registry_dir=str(registry_dir),
        mode=splitting.Mode.BOTH,
        upload_to_hf=False,
    )

    registry = dict(pl.read_parquet(output_dir / REGISTRY_FILENAME).iter_rows())
    assert registry["SVDYGKK"] == "train" and registry["SVNYGKK"] == "test"


def test_linking_labels_move_the_registry_and_new_peptides_follow(splitting: ModuleType, tmp_path: Path) -> None:
    """A deamidated label moves its D form to its own split, new peptides linked to a registered one take its split."""
    registry_dir = _registry(splitting, tmp_path / "registry", {"train": {"SVDYGKK", "AAAK"}, "test": {"SVNYGKK"}, "valid": set()})
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    new_peptides = ["".join(residues) + "K" for residues in itertools.product("GSTVW", repeat=3)]
    _spectra(["SVN[UNIMOD:7]YGKK", "SVDYGKK", "AAAK", "Q[UNIMOD:28]WWGK", "EWWGK", *new_peptides]).write_parquet(input_dir / "data.parquet")
    output_dir = tmp_path / "output"

    splitting.process_directories(
        input_dirs=[str(input_dir)],
        output_dir=str(output_dir),
        rows_per_file=1_000,
        registry_dir=str(registry_dir),
        mode=splitting.Mode.BOTH,
        upload_to_hf=False,
    )

    registry = dict(pl.read_parquet(output_dir / REGISTRY_FILENAME).iter_rows())
    assert registry["SVDYGKK"] == "test"
    assert registry["QWWGK"] == registry["EWWGK"]
    train = pl.concat([pl.read_parquet(path) for path in output_dir.glob("train_*.parquet")])
    assert "SVDYGKK" not in set(train["sequence"])
    overlap = find_held_out_peptides(train["sequence"], str(output_dir / REGISTRY_FILENAME))
    assert overlap.held_out == [] and overlap.num_unregistered == 0


def _backbones(prefix: str, n: int) -> list[str]:
    """Distinct backbones made of letters only (no I, which the key rewrites)."""
    letters = "ACDEFGHKLMNPQRSTVWY"
    return [prefix + "".join(letters[(i // len(letters) ** k) % len(letters)] for k in range(3)) for i in range(n)]


def _pairs(token: str, backbones: list[str]) -> pl.DataFrame:
    return pl.DataFrame({"token": [token] * len(backbones), "backbone": backbones})


def test_stratify_gives_a_rare_modification_its_share(splitting: ModuleType) -> None:
    """A modification whose 40 backbones are all in train gets ceil(5%) = 2 in validation and 2 in test."""
    rare = _backbones("PEPK", 40)
    others = _backbones("AAAK", 10)
    splits = {"train": set(rare) | set(others), "valid": set(), "test": set()}

    splits, moved, report = splitting.stratify_by_modification(_pairs("K[UNIMOD:747]", rare), splits, {"valid": 0.05, "test": 0.05}, min_backbones=20)

    assert moved.height == 4
    assert sorted(moved["split"].to_list()) == ["test", "test", "valid", "valid"]
    assert set(moved["backbone"]) <= set(rare)
    assert set(others) <= splits["train"]
    assert not (splits["train"] & splits["valid"]) and not (splits["train"] & splits["test"]) and not (splits["valid"] & splits["test"])
    row = report.row(0, named=True)
    assert (row["train_before"], row["valid_after"], row["test_after"], row["train_after"]) == (40, 2, 2, 36)


def test_stratify_moves_label_linked_backbones_together(splitting: ModuleType) -> None:
    """A backbone moved for a deamidation token takes the D backbone its label links it to into the same split."""
    deamidated = _backbones("VN", 20)
    partners = {backbone: "VD" + backbone[2:] for backbone in deamidated}
    splits = {"train": set(deamidated) | set(partners.values()), "valid": set(), "test": set()}

    splits, moved, _ = splitting.stratify_by_modification(
        _pairs("N[UNIMOD:7]", deamidated), splits, {"valid": 0.05, "test": 0.05}, min_backbones=20, links=sorted(partners.items())
    )

    by_token = moved.filter(pl.col("token") == "N[UNIMOD:7]")
    followed = moved.filter(pl.col("token") == splitting.LINKED)
    assert by_token.height == 2
    assert dict(followed.select("backbone", "split").iter_rows()) == {partners[b]: s for b, s in by_token.select("backbone", "split").iter_rows()}
    for backbone, partner in partners.items():
        assert any({backbone, partner} <= members for members in splits.values())


def test_stratify_never_takes_backbones_out_of_evaluation(splitting: ModuleType) -> None:
    """A token already over its share moves nothing, evaluation backbones stay where they are, small tokens are left alone."""
    common = _backbones("CCCK", 40)
    small = _backbones("SSSK", 5)
    splits = {"train": set(common[8:]) | set(small), "valid": set(common[:4]), "test": set(common[4:8])}
    before = {name: set(peptides) for name, peptides in splits.items()}

    pairs = pl.concat([_pairs("C[UNIMOD:4]", common), _pairs("S[UNIMOD:5]", small)])
    splits, moved, _ = splitting.stratify_by_modification(pairs, splits, {"valid": 0.05, "test": 0.05}, min_backbones=20)

    assert moved.height == 0
    assert splits == before


def test_stratify_counts_a_moved_backbone_for_every_token_it_carries(splitting: ModuleType) -> None:
    """Rarest first: backbones moved for the rare token also fill the common token's share, so it needs fewer moves."""
    shared = _backbones("MMMK", 20)
    common_only = _backbones("NNNK", 20)
    splits = {"train": set(shared) | set(common_only), "valid": set(), "test": set()}
    pairs = pl.concat([_pairs("K[UNIMOD:1]", shared), _pairs("M[UNIMOD:35]", shared + common_only)])

    splits, moved, report = splitting.stratify_by_modification(pairs, splits, {"valid": 0.05, "test": 0.05}, min_backbones=20)

    # K[UNIMOD:1] (20 backbones) moves 1 + 1, M[UNIMOD:35] (40) needs 2 + 2 and already has 1 + 1 of them.
    assert moved.group_by("token").len().sort("token").rows() == [("K[UNIMOD:1]", 2), ("M[UNIMOD:35]", 2)]
    oxidation = report.filter(pl.col("token") == "M[UNIMOD:35]").row(0, named=True)
    assert (oxidation["valid_after"], oxidation["test_after"]) == (2, 2)


def test_stratify_is_reproducible_whatever_the_input_order(splitting: ModuleType) -> None:
    """The moved backbones depend on the seed, not on the order of the input rows."""
    rare = _backbones("PEPK", 60)
    pairs = _pairs("R[UNIMOD:36]", rare)
    runs = []
    for frame in (pairs, pairs.reverse(), pairs.sample(fraction=1.0, shuffle=True, seed=3)):
        _, moved, _ = splitting.stratify_by_modification(frame, {"train": set(rare), "valid": set(), "test": set()}, min_backbones=20)
        runs.append(sorted(moved.rows()))
    assert runs[0] == runs[1] == runs[2]
    _, other_seed, _ = splitting.stratify_by_modification(pairs, {"train": set(rare), "valid": set(), "test": set()}, min_backbones=20, seed=7)
    assert sorted(other_seed.rows()) != runs[0]


def test_stratify_caps_the_target_of_a_common_token(splitting: ModuleType) -> None:
    """With max_target, a split that holds that many backbones of a token takes no more, though 5% would be more."""
    common = _backbones("CCCK", 400)
    splits = {"train": set(common[3:]), "valid": set(common[:3]), "test": set()}

    splits, moved, report = splitting.stratify_by_modification(
        _pairs("C[UNIMOD:4]", common), splits, {"valid": 0.05, "test": 0.05}, min_backbones=20, max_target=5
    )

    assert sorted(moved["split"].to_list()) == ["test"] * 5 + ["valid"] * 2
    row = report.row(0, named=True)
    assert (row["valid_after"], row["test_after"]) == (5, 5)


def test_stratify_rejects_a_share_for_train(splitting: ModuleType) -> None:
    """Shares name evaluation splits, training is what is left."""
    with pytest.raises(ValueError, match="train"):
        splitting.stratify_by_modification(_pairs("K[UNIMOD:1]", ["AAAK"]), {"train": {"AAAK"}, "valid": set(), "test": set()}, {"train": 0.5})


def test_modification_backbones_reads_tokens_and_registry_keys(splitting: ModuleType, tmp_path: Path) -> None:
    """Tokens include N-terminal and mass-delta spellings, backbones use the registry key (I as L)."""
    path = tmp_path / "data.parquet"
    _spectra(["[UNIMOD:737]-PEPK[UNIMOD:737]", "PEPK[UNIMOD:737]", "PEPTIDEC(+57.02)", "PLAIN"]).write_parquet(path)

    pairs = splitting.modification_backbones([str(path)])

    assert pairs.rows() == [("C(+57.02)", "PEPTLDEC"), ("K[UNIMOD:737]", "PEPK"), ("[UNIMOD:737]-", "PEPK")]


def test_stratify_command_writes_registry_moves_and_report(splitting: ModuleType, tmp_path: Path) -> None:
    """End to end: the command reads the files, moves backbones in the registry and writes what it moved."""
    from typer.testing import CliRunner

    stems = _backbones("PEP", 40)
    rare = [f"{stem}K" for stem in stems]
    registry_dir = _registry(splitting, tmp_path / "registry", {"train": set(rare), "test": set(), "valid": set()})
    data = tmp_path / "data"
    data.mkdir()
    _spectra([f"{stem}K[UNIMOD:747]" for stem in stems]).write_parquet(data / "train_0.parquet")

    result = CliRunner().invoke(
        splitting.app, ["stratify", str(data / "*.parquet"), "--output-dir", str(tmp_path / "out"), "--registry-dir", str(registry_dir)]
    )

    assert result.exit_code == 0, result.output
    moved = pl.read_parquet(tmp_path / "out" / "moved_backbones.parquet")
    _, splits = splitting.load_peptide_registry(str(tmp_path / "out"))
    assert moved.height == 4
    assert set(moved.filter(pl.col("split") == "test")["backbone"]) <= splits["test"]
    assert set(moved.filter(pl.col("split") == "valid")["backbone"]) <= splits["valid"]
    assert len(splits["train"]) == 36
    assert pl.read_csv(tmp_path / "out" / "stratify_report.csv")["train_after"].to_list() == [36]

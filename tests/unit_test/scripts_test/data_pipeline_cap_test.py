import json
import sys
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from scripts.data_pipeline.cap_per_precursor import load_residue_set, main, peptidoforms, rank_rows, read_rows, stratum_key

REPO = Path(__file__).resolve().parents[3]
RESIDUES = str(REPO / "instanovo/configs/residues/v1.3.0.yaml")
REMAPPING = str(REPO / "instanovo/configs/inference/residue_remapping/v1.3.0.yaml")


def make_rows(groups: Sequence[tuple[int, str | None, str | None, int]]) -> pl.DataFrame:
    """Rows of (precursor, run, fragmentation) given as counts, every row has a distinct (file_id, row)."""
    records = []
    for precursor, run, frag, count in groups:
        for _ in range(count):
            records.append({"pep": precursor, "run": run, "frag": frag})
    frame = pl.DataFrame(records, schema={"pep": pl.UInt64, "run": pl.String, "frag": pl.String})
    return frame.select(
        pl.lit(0, dtype=pl.UInt16).alias("file_id"),
        pl.int_range(0, pl.len(), dtype=pl.UInt32).alias("row"),
        "pep",
        pl.lit(2, dtype=pl.Int16).alias("z"),
        stratum_key(pl.col("run")).alias("run"),
        stratum_key(pl.col("frag")).alias("frag"),
        pl.col("run").alias("run_name"),
        pl.col("frag").alias("frag_name"),
    )


def kept(ranked: pl.DataFrame, cap: int) -> pl.DataFrame:
    """The rows a cap keeps."""
    return ranked.filter(pl.col("rank") <= cap)


def test_without_strata_ranks_in_seeded_random_order() -> None:
    """Without strata the order is the seeded hash order within each precursor, as the unstratified cap has always been."""
    rows = make_rows([(1, "a", None, 30), (2, "a", None, 5)])
    ranked = rank_rows(rows, [], seed=0)
    expected = rows.with_columns(pl.struct("file_id", "row").hash(seed=0).rank("ordinal").over("pep", "z").cast(pl.UInt32).alias("rank"))
    assert ranked["rank"].to_list() == expected["rank"].to_list()
    assert kept(ranked, 10).group_by("pep").len().sort("pep")["len"].to_list() == [10, 5]


def test_rare_run_is_kept_whole() -> None:
    """A run with few spectra of a precursor keeps all of them under a cap a common run would fill alone."""
    rows = make_rows([(1, "common", None, 500), (1, "rare", None, 3)])
    picked = kept(rank_rows(rows, ["run"], seed=0), 10)
    counts = dict(picked.group_by("run_name").len().iter_rows())
    assert counts == {"common": 7, "rare": 3}


def test_runs_take_turns() -> None:
    """The first picks cover every run before any run gets a second one."""
    rows = make_rows([(1, f"run{i}", None, 50) for i in range(5)])
    picked = kept(rank_rows(rows, ["run"], seed=0), 5)
    assert picked["run_name"].n_unique() == 5


def test_coarse_column_first() -> None:
    """With two columns the coarser one is covered first: one cap-2 pick per fragmentation, however many runs each has."""
    rows = make_rows([(1, f"hcd{i}", "HCD", 40) for i in range(6)] + [(1, "cid0", "CID", 2)])
    picked = kept(rank_rows(rows, ["frag", "run"], seed=0), 2)
    assert sorted(picked["frag_name"].to_list()) == ["CID", "HCD"]


def test_missing_value_is_a_stratum() -> None:
    """Rows with no value for the column are spread over like any other value."""
    rows = make_rows([(1, "a", None, 100), (1, None, None, 2)])
    picked = kept(rank_rows(rows, ["run"], seed=0), 4)
    assert picked["run_name"].null_count() == 2


def test_caps_are_nested() -> None:
    """Each cap keeps a prefix of one order, so a smaller cap's rows are a subset of a larger cap's."""
    rows = make_rows([(1, "a", "HCD", 120), (1, "b", "CID", 7), (2, "a", "HCD", 3), (2, "c", None, 60)])
    ranked = rank_rows(rows, ["frag", "run"], seed=3)
    for small, large in ((1, 10), (10, 100)):
        small_rows = set(kept(ranked, small)["row"].to_list())
        assert small_rows <= set(kept(ranked, large)["row"].to_list())
    per_precursor = ranked.group_by("pep").agg(pl.col("rank").sort())
    for ranks, n in zip(per_precursor.sort("pep")["rank"].to_list(), (127, 63), strict=True):
        assert ranks == list(range(1, n + 1))


def test_seed_changes_the_pick() -> None:
    """Another seed picks other rows, the same seed picks the same ones."""
    rows = make_rows([(1, "a", None, 200), (1, "b", None, 200)])
    first = set(kept(rank_rows(rows, ["run"], seed=0), 10)["row"].to_list())
    assert first == set(kept(rank_rows(rows, ["run"], seed=0), 10)["row"].to_list())
    assert first != set(kept(rank_rows(rows, ["run"], seed=1), 10)["row"].to_list())


def test_file_without_a_stratum_column(tmp_path: Path) -> None:
    """A file without a stratification column reads as missing values, whatever order the columns come in."""
    pl.DataFrame({"sequence": ["PEPK", "PEPK"], "precursor_charge": [2, 2], "run": ["a", "b"]}).write_parquet(tmp_path / "a.parquet")
    pl.DataFrame({"frag": ["HCD"], "sequence": ["PEPK"], "precursor_charge": [2]}).write_parquet(tmp_path / "b.parquet")
    rows, sequences = read_rows([str(tmp_path / "a.parquet"), str(tmp_path / "b.parquet")], ["frag", "run"])
    missing = pl.select(stratum_key(pl.lit(None))).item()
    assert rows.columns[-2:] == ["frag", "run"]
    assert rows["frag"].to_list()[:2] == [missing, missing]
    assert rows["run"].to_list()[2] == missing
    assert rows["seq"].n_unique() == 1
    assert sequences["sequence"].to_list() == ["PEPK"]


def forms_of(sequences: list[str]) -> dict[str, int]:
    """Peptidoform hash per sequence, with the v1.3.0 residues and the default remapping."""
    frame = pl.DataFrame({"sequence": sequences}).with_columns(pl.col("sequence").hash(seed=0).alias("seq"))
    forms = peptidoforms(frame, load_residue_set(RESIDUES, REMAPPING)).join(frame, on="seq")
    return dict(forms.select("sequence", "pep").iter_rows())


def test_spellings_of_one_peptidoform_are_one_precursor() -> None:
    """An N-terminal modification with or without its dash, or a remapped mass delta, is the peptidoform the model reads."""
    forms = forms_of(["[UNIMOD:1]-PEPK", "[UNIMOD:1]PEPK", "PEPK", "P(+15.994915)EK", "P[UNIMOD:35]EK"])
    assert forms["[UNIMOD:1]-PEPK"] == forms["[UNIMOD:1]PEPK"] != forms["PEPK"]
    assert forms["P(+15.994915)EK"] == forms["P[UNIMOD:35]EK"]


def test_main_caps_every_precursor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end: every precursor is capped, a rarely modified one too, and spellings of one peptidoform merge."""
    sequences = ["PEPTIDEK"] * 30 + ["[UNIMOD:1]-PEPTIDEK"] * 10 + ["[UNIMOD:1]PEPTIDEK"] * 10 + ["PEPK[UNIMOD:58]"] * 8
    pl.DataFrame({"sequence": sequences, "precursor_charge": [2] * len(sequences)}).write_parquet(tmp_path / "train_0.parquet")
    pl.DataFrame({"corpus_file": [str(tmp_path / "train_0.parquet")], "row": [0]}).write_parquet(tmp_path / "base.parquet")
    argv = ["cap_per_precursor.py", "--train", str(tmp_path / "train_*.parquet"), "--base", str(tmp_path / "base.parquet")]
    argv += ["--cap", "5", "--residues", RESIDUES, "--remapping", REMAPPING, "--output", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    excluded = set(pl.read_parquet(tmp_path / "out/cap5/exclude_train_rows.parquet")["row"].to_list())
    kept = [s for i, s in enumerate(sequences) if i not in excluded]
    assert kept.count("PEPTIDEK") == 5
    assert kept.count("[UNIMOD:1]-PEPTIDEK") + kept.count("[UNIMOD:1]PEPTIDEK") == 5
    assert kept.count("PEPK[UNIMOD:58]") == 5
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["peptidoforms"] == 3


def test_remapping_is_read_from_a_config_or_a_bare_mapping(tmp_path: Path) -> None:
    """A dataset config's residue_remapping and a file holding only the mapping give the same residue set."""
    bare = tmp_path / "remapping.yaml"
    bare.write_text('"P(+15.994915)": "P[UNIMOD:35]"\n')
    keyed = tmp_path / "dataset.yaml"
    keyed.write_text('residue_remapping:\n  "P(+15.994915)": "P[UNIMOD:35]"\n')
    for path in (bare, keyed):
        assert load_residue_set(RESIDUES, str(path)).residue_remapping == {"P(+15.994915)": "P[UNIMOD:35]"}
    broken = tmp_path / "broken.yaml"
    broken.write_text("n_peaks: 200\n")
    with pytest.raises(ValueError, match="residue_remapping"):
        load_residue_set(RESIDUES, str(broken))

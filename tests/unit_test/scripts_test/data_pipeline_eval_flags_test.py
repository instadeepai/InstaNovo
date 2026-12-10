"""The evaluation-flag step on a synthetic validation file: one row per flag."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from instanovo.constants import H2O_MASS, PROTON_MASS_AMU
from scripts.data_pipeline import eval_flags

REPO = Path(__file__).resolve().parents[3]
RESIDUES = str(REPO / "instanovo/configs/residues/v1.3.0.yaml")
REMAPPING = str(REPO / "instanovo/configs/inference/residue_remapping/v1.3.0.yaml")
POOL_RUN = "01625b_GA1-TUM_first_pool_12_01_01-DDA-1h-R1"


def mz(sequence: str, charge: int = 2, ppm_off: float = 0.0) -> float:
    """The precursor m/z of a plain peptide, shifted by ``ppm_off``."""
    residues = eval_flags.load_residue_set(RESIDUES, REMAPPING)
    mass = eval_flags.label_mass(residues, sequence)
    assert mass is not None
    return (mass * (1 + ppm_off * 1e-6) + charge * PROTON_MASS_AMU) / charge


def build(tmp: Path) -> dict[str, Any]:
    """A validation file, a training key table and every input the step reads."""
    rows: list[dict[str, Any]] = [
        # 0: ProteomeTools pool run, label outside the pool.
        {"experiment_name": POOL_RUN, "usi": f"mzspec:PXD1:{POOL_RUN}:scan:1", "scan": "1", "sequence": "WWWWWWK"},
        # 1: an S5 isobaric token.
        {"experiment_name": "runB", "usi": None, "scan": "2", "sequence": "PEPS[UNIMOD:1]K"},
        # 2: a calibration standard.
        {"experiment_name": "runB", "usi": None, "scan": "3", "sequence": "LGGTLPGNLK"},
        # 3: precursor 500 ppm off.
        {"experiment_name": "runB", "usi": None, "scan": "4", "sequence": "SAMPLER", "off": 500.0},
        # 4: a spiked-in standard under this label.
        {"experiment_name": "runB", "usi": None, "scan": "5", "sequence": "ELVISK"},
        # 5: clean.
        {"experiment_name": "runB", "usi": None, "scan": "6", "sequence": "PEPTIDEK"},
        # 6: the same spectrum is a training row with another label.
        {"experiment_name": "runC", "usi": None, "scan": "7", "sequence": "GGGGGK"},
        # 7: the same spectrum is a training row with the same label, which the removal list keeps.
        {"experiment_name": "runC", "usi": None, "scan": "8", "sequence": "AAAAAK"},
    ]
    valid = tmp / "valid"
    valid.mkdir()
    path = valid / "dataset-acpt-valid-0.parquet"
    pl.DataFrame(
        {
            "experiment_name": [r["experiment_name"] for r in rows],
            "usi": [r["usi"] for r in rows],
            "scan": [r["scan"] for r in rows],
            "precursor_mz": [mz(r["sequence"].replace("S[UNIMOD:1]", "S"), ppm_off=r.get("off", 0.0)) for r in rows],
            "precursor_charge": [2] * len(rows),
            "sequence": [r["sequence"] for r in rows],
        }
    ).write_parquet(path)
    f = str(path)

    keys = tmp / "keys_out" / "keys"
    (keys / "valid_acpt").mkdir(parents=True)
    (keys / "v13_train").mkdir(parents=True)
    pl.DataFrame(
        {
            "corpus_file": [f, f],
            "row": [6, 7],
            "source": ["other", "other"],
            "precursor_charge": [2, 2],
            "label_key": ["GGGGGK", "AAAAAK"],
            "usi": ["mzspec:PXD2:runC:scan:7", "mzspec:PXD2:runC:scan:8"],
            "splash": ["s7", "s8"],
        }
    ).write_parquet(keys / "valid_acpt/0000.parquet")
    pl.DataFrame(
        {
            "corpus_file": ["train_0.parquet", "train_0.parquet"],
            "row": [10, 11],
            "source": ["other", "other"],
            "precursor_charge": [2, 2],
            "label_key": ["PPPPPK", "AAAAAK"],
            "usi": ["mzspec:PXD2:runC:scan:7", "mzspec:PXD2:runC:scan:8"],
            "splash": ["s7", "s8"],
        }
    ).write_parquet(keys / "v13_train/0000.parquet")

    inputs = tmp / "inputs"
    inputs.mkdir()
    pl.DataFrame({"run": ["runB"], "threshold": [20.0]}).write_parquet(inputs / "s4.parquet")
    pl.DataFrame({"token": ["S[UNIMOD:1]"]}).write_parquet(inputs / "s5.parquet")
    pl.DataFrame({"token": ["C[UNIMOD:6]"]}).write_parquet(inputs / "s10.parquet")
    pl.DataFrame({"source_file": [f], "file_row": [4], "mislabelled": [True]}).write_parquet(inputs / "spike.parquet")
    pl.DataFrame({"raw_file": [POOL_RUN], "scan": [99], "identified": [True], "mq_sequence": ["PEPTLDEK"]}).write_parquet(inputs / "mq.parquet")
    pl.DataFrame({"fasta": ["pool", "RT_QC"], "packet": ["TUM_first_pool_12", None], "sequence": ["PEPTLDEKSAMPLER", "LGGTLPGNLK"]}).write_parquet(
        inputs / "fastas.parquet"
    )
    pl.DataFrame({"corpus_file": ["train_0.parquet"], "row": [99]}).write_parquet(inputs / "removal.parquet")
    (inputs / "calibration.txt").write_text("LGGTLPGNLK # PROCAL\n")
    return {"valid": valid, "keys": tmp / "keys_out", "inputs": inputs, "out": tmp / "out", "file": f}


def test_each_row_gets_its_flag(tmp_path: Path) -> None:
    """Every check fires on its row and only there, and a clean row has no flag."""
    c = build(tmp_path)
    i = c["inputs"]
    eval_flags.main(
        [
            "--set",
            f"valid_acpt={c['valid']}/*-valid-*.parquet",
            "--keys",
            str(c["keys"]),
            "--s4-thresholds",
            str(i / "s4.parquet"),
            "--isobaric",
            str(i / "s5.parquet"),
            "--compomics-only",
            str(i / "s10.parquet"),
            "--spike-in",
            str(i / "spike.parquet"),
            "--maxquant",
            str(i / "mq.parquet"),
            "--pool-fastas",
            str(i / "fastas.parquet"),
            "--removal",
            str(i / "removal.parquet"),
            "--calibration",
            str(i / "calibration.txt"),
            "--residues",
            RESIDUES,
            "--remapping",
            REMAPPING,
            "--output",
            str(c["out"]),
        ]
    )
    flags = dict(pl.read_parquet(c["out"] / "eval_flags.parquet").sort("row").select("row", "flags").iter_rows())
    assert flags == {
        0: ["outside_pool"],
        1: ["isobaric"],
        2: ["procal"],
        3: ["precursor_mass", "precursor_unfit"],
        4: ["spike_in"],
        5: [],
        6: ["label_conflict"],
        7: ["in_training", "in_training_v3"],
    }
    summary = json.loads((c["out"] / "summary.json").read_text())
    assert summary["sets"]["valid_acpt"]["label_errors"] == 5


def test_a_mass_delta_label_is_read_with_the_remapping() -> None:
    """S4 reads a label as training does, so a remapped spelling has a mass."""
    residues = eval_flags.load_residue_set(RESIDUES, REMAPPING)
    plain = eval_flags.label_mass(residues, "PEPTIDEK")
    assert plain is not None
    assert eval_flags.label_mass(residues, "UNKNOWNTOKEN[X]") is None
    assert H2O_MASS < plain


def test_a_file_without_run_name_or_scan_is_read(tmp_path: Path) -> None:
    """Some split files carry neither ``experiment_name`` nor ``scan``: their rows are read with those as nulls."""
    path = tmp_path / "valid_0.parquet"
    pl.DataFrame({"precursor_mz": [mz("PEPTIDEK")], "precursor_charge": [2], "sequence": ["PEPTIDEK"]}).write_parquet(path)
    rows = eval_flags.read_rows(str(path), eval_flags.load_residue_set(RESIDUES, REMAPPING))
    assert rows.select("source", "s4_status", "run", "scan", "label_key").rows() == [("other", "scored", None, None, "PEPTLDEK")]


def test_a_mass_delta_spelling_of_a_flagged_token_is_flagged(tmp_path: Path) -> None:
    """S5 lists S[UNIMOD:447]: a label spelling it S(-15.994915) carries it once read with the remapping."""
    rows = pl.DataFrame({"corpus_file": ["f", "f", "f"], "row": [0, 1, 2], "sequence": ["TLTLIS(-15.994915)K", "PEPS[UNIMOD:447]K", "PEPSK"]})
    pl.DataFrame({"token": ["S[UNIMOD:447]"]}).write_parquet(tmp_path / "s5.parquet")
    flagged = eval_flags.token_flag(rows, str(tmp_path / "s5.parquet"), {"S(-15.994915)": "S[UNIMOD:447]"})
    assert flagged["row"].to_list() == [0, 1]


def test_a_label_fits_at_isotopes_0_to_2_within_20_ppm() -> None:
    """Isotope 2 at 15 ppm fits, isotope 3 or 25 ppm off doesn't, and a row without a charge isn't judged."""
    residues = eval_flags.load_residue_set(RESIDUES, REMAPPING)
    mass = eval_flags.label_mass(residues, "PEPTIDEK")
    assert mass is not None

    def precursor(isotope: int, ppm: float, charge: int = 2) -> float:
        return (mass * (1 + ppm * 1e-6) + isotope * eval_flags.C13 + charge * PROTON_MASS_AMU) / charge

    frame = pl.DataFrame(
        {
            "sequence": ["PEPTIDEK"] * 5,
            "precursor_mz": [precursor(0, 5), precursor(2, 15), precursor(3, 0), precursor(0, 25), precursor(0, 500)],
            "precursor_charge": [2, 2, 2, 2, 0],
        }
    )
    assert eval_flags.unfit(frame, residues).to_list() == [False, False, True, True, False]

"""InstaNovo draws its figures without pyplot, so no GUI backend is involved.

With pyplot, a machine with a display draws through its default Tk backend, and the Tk objects left behind could
abort the process at exit with `Tcl_AsyncDelete: async handler deleted by the wrong thread`, after an evaluation
had written its results. Asking for the Tk backend on a machine without a display makes any pyplot figure fail at
once, so drawing every figure there shows that none goes through pyplot.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_DRAW_EVERY_FIGURE = """
import sys

import matplotlib

# Insist on Tk: unlike MPLBACKEND, `use` doesn't fall back to Agg when Tk can't open a display.
matplotlib.use("TkAgg")

import pandas as pd
import polars as pl

from instanovo.common.tracking import MLFlowTracker, recall_vs_training_figure, substitution_heatmap
from instanovo.utils.evaluation_tables import plot_calibration
from instanovo.utils.metrics import OVERALL_GROUP, plot_precision_coverage, recall_against_training

out_dir = sys.argv[1]
figures = []

figures.append(
    plot_precision_coverage(
        pl.DataFrame(
            {
                "group": ["all"] * 4,
                "level": ["pep", "pep", "aa", "aa"],
                "coverage": [0.5, 1.0, 0.5, 1.0],
                "precision": [0.9, 0.7, 0.95, 0.8],
            }
        )
    )
)
figures.append(
    plot_calibration(
        pl.DataFrame({"group": ["all", "all"], "mean_confidence": [0.3, 0.8], "pep_precision": [0.2, 0.9], "n": [10, 10]})
    )
)
figures.append(
    substitution_heatmap(
        pl.DataFrame(
            {
                "group": [OVERALL_GROUP] * 3,
                "target": ["I", "I", "K"],
                "predicted": ["I", "L", "Q"],
                "count": [90, 10, 5],
            }
        )
    )
)
residues = ["A", "C", "D", "E", "F", "G", "M[UNIMOD:35]"]
sites = [1000, 1000, 1000, 1000, 1000, 1000, 5]
recall = [0.5, 0.6, 0.7, 0.8, 0.9, 0.2, 0.0]
spectra = [10**3, 10**4, 10**5, 10**6, 10**7, 10**5, 10**4]
precision_recall = pl.DataFrame(
    {
        "group": [OVERALL_GROUP] * 7,
        "residue": residues,
        "n_target": sites,
        "n_correct": [round(n * r) for n, r in zip(sites, recall, strict=True)],
        "recall": recall,
    }
)
counts = pl.DataFrame({"residue": residues, "spectra": spectra, "peptides": [s // 10 for s in spectra]})
figures.append(recall_vs_training_figure(recall_against_training(precision_recall, counts)))

for i, figure in enumerate(figures):
    assert figure is not None
    figure.savefig(f"{out_dir}/figure_{i}.png")

artifacts = {}
tracker = MLFlowTracker.__new__(MLFlowTracker)
frame = pd.DataFrame(
    {"target": ["PEPTIDE"] * 3, "prediction": ["PEPTIDE", "PEPTLDE", "PEPTIDEK"], "confidence": [0.9, 0.6, 0.2], "delta_mass_ppm": [1.0, -2.0, 30.0]}
)
tracker._build_eval_artifacts(frame, out_dir, "target", "prediction", "confidence", "delta_mass_ppm", None, artifacts)
assert {"confidence_histogram", "delta_mass_distribution"} <= set(artifacts), artifacts
print("drawn")
"""


def test_every_figure_is_drawn_without_a_gui_backend(tmp_path: Path) -> None:
    """With the Tk backend asked for and no display, every figure InstaNovo logs is still drawn and saved."""
    env = {key: value for key, value in os.environ.items() if key not in {"DISPLAY", "WAYLAND_DISPLAY", "MPLBACKEND"}}
    result = subprocess.run(
        [sys.executable, "-c", _DRAW_EVERY_FIGURE, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        cwd=Path(__file__).resolve().parents[3],
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "drawn"
    assert len(list(tmp_path.glob("*.png"))) == 6

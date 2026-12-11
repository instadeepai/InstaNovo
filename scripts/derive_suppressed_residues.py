r"""Derive a checkpoint's suppressed residues from its per-residue recall and precision on held-out spectra.

Reads the predictions of `instanovo predict` (or `instanovo diffusion predict`) run in evaluation mode with
nothing suppressed, aligns each prediction to its target by cumulative mass, and counts a target residue
as recalled when the residue aligned to it is the same token. I and L are distinct here: the model calls
them better than chance, so a residue's recall should reflect it.

Each modified residue, N-terminal group or non-standard amino acid (such as selenocysteine, U) is judged on
Wilson intervals of its recall and precision, so the amount of evidence decides rather than a fixed count.
--confidence is two-sided, 0.80 by default, so each bound below is a one-sided 90% test:

- suppressed when its predictions are mostly wrong: the upper bound of its precision is below
  --precision-threshold,
- otherwise suppressed when it is mostly missed: the upper bound of its recall is below --threshold,
- allowed when the lower bound of its recall is at least --threshold,
- otherwise, with too little evidence either way, it keeps its setting in --current.

The 20 standard amino acids are never suppressed, and --always entries always are. The result is written as
a `suppression` config group option to --output, with a per-residue report next to the predictions.

Usage:
    python scripts/derive_suppressed_residues.py --predictions eval.csv --checkpoint model_best.ckpt \\
        --residues instanovo/configs/residues/v1.3.0.yaml \\
        --current instanovo/configs/inference/suppression/low_recall.yaml \\
        --output instanovo/configs/inference/suppression/low_recall.yaml
"""

from __future__ import annotations

import argparse
import datetime
import logging
import math
import re
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import numpy as np
import polars as pl
import yaml

from instanovo.utils.residues import ResidueSet

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("derive_suppressed_residues")

# Never suppressed, whatever their recall. Selenocysteine (U) and any other amino acid are not among them,
# and are judged like modified residues.
STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")

# Metrics' defaults for aligning two peptides by cumulative mass.
CUMULATIVE_MASS_THRESHOLD = 0.5


def wilson_interval(successes: int, trials: int, confidence: float = 0.80) -> tuple[float, float]:
    """Wilson score interval for a proportion, (0, 1) when there are no trials."""
    if trials == 0:
        return 0.0, 1.0
    z = float(NormalDist().inv_cdf(0.5 + confidence / 2))
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def count_recall(targets: list[list[str]], predictions: list[list[str]], residue_set: ResidueSet) -> tuple[Counter[str], Counter[str], Counter[str]]:
    """Per-token target occurrences, recalled occurrences and predicted occurrences."""
    in_targets: Counter[str] = Counter()
    recalled: Counter[str] = Counter()
    predicted: Counter[str] = Counter()
    for target, prediction in zip(targets, predictions, strict=True):
        in_targets.update(target)
        predicted.update(prediction)
        if not target or not prediction:
            continue
        cum_target = np.cumsum([residue_set.get_mass(token) for token in target])
        cum_prediction = np.cumsum([residue_set.get_mass(token) for token in prediction])
        i = j = 0
        while i < len(target) and j < len(prediction):
            if abs(cum_target[i] - cum_prediction[j]) < CUMULATIVE_MASS_THRESHOLD:
                if target[i] == prediction[j]:
                    recalled[target[i]] += 1
                i += 1
                j += 1
            elif cum_prediction[j] > cum_target[i]:
                i += 1
            else:
                j += 1
    return in_targets, recalled, predicted


def _tokens(sequence: str | None, residue_set: ResidueSet) -> list[str] | None:
    """The sequence's tokens, or None if it has a token the vocabulary lacks."""
    if not sequence:
        return []
    tokens = [residue_set.residue_remapping.get(token, token) for token in residue_set.tokenize(sequence)]
    return tokens if all(token in residue_set.residue_masses for token in tokens) else None


def _descriptions(residues_path: Path) -> dict[str, str]:
    """The comment after each residue in the residue config, e.g. 'Oxidation'."""
    described = {}
    for line in residues_path.read_text().splitlines():
        match = re.match(r'\s*"([^"]+)":\s*[-\d.]+\s*#\s*(.+)$', line)
        if match:
            described[match.group(1)] = match.group(2).strip()
    return described


def main() -> None:
    """Derive and write the suppression list."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", required=True, type=Path, help="CSV with `targets` and `predictions` columns")
    parser.add_argument("--checkpoint", required=True, help="the checkpoint the predictions came from, recorded in the output")
    parser.add_argument("--residues", required=True, type=Path, help="the checkpoint's residue config")
    parser.add_argument("--dataset-config", type=Path, help="dataset config whose residue_remapping the targets need")
    parser.add_argument("--current", type=Path, help="the suppression option in use, residues with too little evidence keep its setting")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.10, help="recall below which a residue is suppressed")
    parser.add_argument("--precision-threshold", type=float, default=0.10, help="precision below which a residue is suppressed")
    parser.add_argument("--confidence", type=float, default=0.80, help="two-sided confidence level of the recall and precision intervals")
    parser.add_argument("--always", nargs="*", default=["(+25.98)"], help="entries suppressed regardless of recall")
    parser.add_argument("--target-column", default="targets")
    parser.add_argument("--prediction-column", default="predictions")
    args = parser.parse_args()

    residues = yaml.safe_load(args.residues.read_text())["residues"]
    remapping = (yaml.safe_load(args.dataset_config.read_text()) or {}).get("residue_remapping") if args.dataset_config else None
    residue_set = ResidueSet(residue_masses=residues, residue_remapping=remapping or {})
    current: set[str] = set()
    if args.current and args.current.exists():
        current = set((yaml.safe_load(args.current.read_text()) or {}).get("suppressed_residues") or [])

    frame = pl.read_csv(args.predictions, columns=[args.target_column, args.prediction_column], infer_schema_length=0)
    targets, predictions, skipped = [], [], 0
    for target, prediction in frame.iter_rows():
        target_tokens = _tokens(target, residue_set)
        if not target_tokens:
            skipped += 1
            continue
        targets.append(target_tokens)
        predictions.append(_tokens(prediction, residue_set) or [])
    in_targets, recalled, predicted = count_recall(targets, predictions, residue_set)

    report, suppressed = [], set(args.always)
    for residue in residues:
        n, hits, calls = in_targets[residue], recalled[residue], predicted[residue]
        recall_low, recall_high = wilson_interval(hits, n, args.confidence)
        _, precision_high = wilson_interval(hits, calls, args.confidence)
        if residue in STANDARD_AMINO_ACIDS:
            decision = "standard amino acid, never suppressed"
        elif residue in args.always:
            decision = "always suppressed"
        elif calls and precision_high < args.precision_threshold:
            decision = "suppressed: predictions mostly wrong"
            suppressed.add(residue)
        elif n and recall_high < args.threshold:
            decision = "suppressed: mostly missed"
            suppressed.add(residue)
        elif n and recall_low >= args.threshold:
            decision = "allowed"
        else:
            decision = "too little evidence, kept as before"
            if residue in current:
                suppressed.add(residue)
        report.append(
            {
                "residue": residue,
                "occurrences": n,
                "recalled": hits,
                "recall": hits / n if n else None,
                "recall_interval": f"{recall_low:.3f}-{recall_high:.3f}",
                "predicted": calls,
                "precision": hits / calls if calls else None,
                "decision": decision,
            }
        )
    decisions = {row["residue"]: row["decision"] for row in report}

    report_path = args.predictions.with_name(args.predictions.stem + "_per_residue.csv")
    pl.DataFrame(report).sort("recall", nulls_last=True).write_csv(report_path)

    described = _descriptions(args.residues)
    ordered = list(args.always) + sorted(suppressed - set(args.always), key=lambda r: (in_targets[r] and recalled[r] / in_targets[r], r))
    lines = [
        "# @package _global_",
        f"# {', '.join(args.always) + ', and ' if args.always else ''}the residues {args.checkpoint} mostly gets wrong:",
        f"# precision below {args.precision_threshold:g} or recall below {args.threshold:g}, at {args.confidence:.0%} confidence. Residues with too",
        f"# little evidence keep their previous setting. Derived on {datetime.date.today().isoformat()} by scripts/derive_suppressed_residues.py.",
        f"# Written for the {args.residues.name} vocabulary: residues a checkpoint doesn't have are skipped, without a warning.",
        "suppress_only_known_residues: true",
        "suppressed_residues:",
    ]
    for residue in ordered:
        note = described.get(residue)
        if residue in args.always:
            lines.append(f'  - "{residue}"')
        else:
            n, calls = in_targets[residue], predicted[residue]
            stats = f"recall {recalled[residue]}/{n}, precision {recalled[residue]}/{calls}"
            if decisions[residue].startswith("too little"):
                stats += ", kept"
            lines.append(f'  - "{residue}" # {note + ", " if note else ""}{stats}')
    args.output.write_text("\n".join(lines) + "\n")

    logger.info(f"{len(targets):,} targets scored, {skipped:,} skipped for tokens outside the vocabulary")
    logger.info(f"{len(suppressed)} entries suppressed, written to {args.output}; per-residue report: {report_path}")
    if current:
        logger.info(f"newly suppressed: {sorted(suppressed - current) or 'none'}")
        logger.info(f"no longer suppressed: {sorted(current - suppressed) or 'none'}")


if __name__ == "__main__":
    main()

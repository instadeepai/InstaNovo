"""Residue masses for tests, read from the residue set training uses, so no test carries its own copy."""

from __future__ import annotations

from pathlib import Path

import yaml

RESIDUES_CONFIG = Path(__file__).resolve().parents[1] / "instanovo" / "configs" / "residues" / "v1.3.0.yaml"
RESIDUE_MASSES: dict[str, float] = yaml.safe_load(RESIDUES_CONFIG.read_text())["residues"]


def residue_masses(*tokens: str) -> dict[str, float]:
    """The masses of `tokens` in the v1.3.0 residue set, in the order given.

    Args:
        *tokens: Residue tokens, e.g. "G" or "M[UNIMOD:35]".

    Returns:
        Token to mass.
    """
    return {token: RESIDUE_MASSES[token] for token in tokens}

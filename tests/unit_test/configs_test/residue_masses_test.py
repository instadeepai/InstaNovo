"""Every residue mass in a shipped vocabulary agrees with UNIMOD.

A modified residue's mass is its base residue plus the modification's delta. Getting one
wrong is invisible: the token still decodes, the peptide still scores, and the error is a
systematic bias of a few hundred microdaltons on every spectrum carrying that residue.
That is what happened to phosphorylation, which was built from a delta of 79.966 rather
than UNIMOD's 79.966331, 331 uDa light on all five of its tokens, and to formylation,
which carried two different masses in one table.

`DELTAS` is UNIMOD's own `delta_mono_mass`, read from
https://www.unimod.org/obo/unimod.obo (format-version 1.4, dated 17:02:2026, md5
4d76451525e5aa88d7eed408b9c61fbf) and vendored so the test needs no network. Add an entry
when a config starts using a modification that is not here, the test fails loudly rather
than skipping one it does not know.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / "instanovo" / "configs" / "residues"

# A mass is written to six decimal places, so anything beyond half a microdalton is a
# difference in the number rather than in its rounding.
TOLERANCE = 6e-7

# The v1.2.0 vocabulary is deliberately not checked. It carries the phosphorylation error
# and is left exactly as the v1.2.x checkpoints were trained with it: correcting it would
# change what those released checkpoints mean. See the issue this test comes from.
UNCHECKED = {"v1.2.0"}

DELTAS: dict[str, float] = {
    "1": 42.010565,  # Acetyl
    "3": 226.077598,  # Biotin
    "4": 57.021464,  # Carbamidomethyl
    "5": 43.005814,  # Carbamyl
    "6": 58.005479,  # Carboxymethyl
    "7": 0.984016,  # Deamidated
    "21": 79.966331,  # Phospho
    "23": -18.010565,  # Dehydrated
    "26": 39.994915,  # Pyro-carbamidomethyl
    "27": -18.010565,  # Glu->pyro-Glu
    "28": -17.026549,  # Gln->pyro-Glu
    "30": 21.981943,  # Cation:Na
    "34": 14.01565,  # Methyl
    "35": 15.994915,  # Oxidation
    "36": 28.0313,  # Dimethyl
    "37": 42.04695,  # Trimethyl
    "43": 203.079373,  # HexNAc
    "55": 305.068156,  # Glutathione
    "58": 56.026215,  # Propionyl
    "59": 59.036279,  # Propionyl:13C(3)
    "64": 100.016044,  # Succinyl
    "121": 114.042927,  # GG
    "122": 27.994915,  # Formyl
    "141": 41.026549,  # Amidine
    "170": 2.988261,  # Delta:H(-1)N(-1)18O(1)
    "188": 6.020129,  # Label:13C(6)
    "214": 144.102063,  # iTRAQ4plex
    "254": 26.01565,  # Delta:H(2)C(2)
    "256": 40.0313,  # Delta:H(4)C(3)
    "259": 8.014199,  # Label:13C(6)15N(2)
    "267": 10.008269,  # Label:13C(6)15N(4)
    "275": 28.990164,  # Nitrosyl
    "299": 43.989829,  # Carboxy
    "303": 75.998285,  # DeStreak
    "312": 119.004099,  # Cysteinyl
    "327": 44.008456,  # Delta:H(4)C(2)O(-1)S(1)
    "351": 3.994915,  # Trp->Kynurenin
    "354": 44.985078,  # Nitro
    "368": -33.987721,  # Cys->Dha
    "382": -33.003705,  # Cys->PyruvicAcid
    "385": -17.026549,  # Ammonia-loss
    "403": -15.010899,  # Ser->LacticAcid
    "425": 31.989829,  # Dioxidation
    "447": -15.994915,  # Deoxy
    "472": 59.019355,  # AEC-MAEC
    "481": 4.025107,  # Label:2H(4)
    "737": 229.162932,  # TMT6plex
    "747": 86.000394,  # Malonyl
    "766": -89.02992,  # Met-loss+Acetyl
    "893": 209.018035,  # CarbamidomethylDTT
    "894": 210.00205,  # CarboxymethylDTT
    "952": 53.919289,  # Cation:Fe[II]
    "1009": 12.0,  # Thiazolidine
    "1289": 70.041865,  # Butyryl
    "1312": 58.041865,  # Delta:H(6)C(3)O(1)
    "1363": 68.026215,  # Crotonyl
    "1372": 44.017274,  # Acetyl:13C(2)
    "1385": 15.010899,  # Hydroxamic_acid
    "1827": -0.979006,  # Glu->pyro-Glu+Methyl:2H(2)13C(1)
    "1870": 52.911464,  # Cation:Fe[III]
    "1910": 23.958063,  # Cation:Al[III]
    "1922": 18.010565,  # Pro->HAVA
    "2016": 304.207146,  # TMTpro
}


def _residues(name: str) -> dict[str, float]:
    table = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())
    return {str(token): float(mass) for token, mass in table.get("residues", table).items()}


def _configs() -> list[str]:
    return sorted(path.stem for path in CONFIG_DIR.glob("*.yaml") if path.stem not in UNCHECKED)


CONFIGS = _configs()


def test_some_configs_are_checked() -> None:
    """The parametrised tests below pass vacuously if the configs stop being found."""
    assert CONFIGS, f"no residues config to check in {CONFIG_DIR}"


@pytest.mark.parametrize("config", CONFIGS)
def test_modified_residues_match_unimod(config: str) -> None:
    """A modified residue weighs its base residue plus the modification's UNIMOD delta."""
    residues = _residues(config)
    wrong = []
    for token, mass in residues.items():
        modifications = re.findall(r"\[UNIMOD:(\d+)\]", token)
        if not modifications:
            continue
        base = token.split("[")[0]
        if base and base not in residues:
            wrong.append(f"{token}: base residue {base!r} is not in the vocabulary")
            continue
        unknown = [uid for uid in modifications if uid not in DELTAS]
        if unknown:
            wrong.append(f"{token}: no vendored UNIMOD delta for {', '.join(unknown)}; add it to DELTAS")
            continue
        expected = (residues[base] if base else 0.0) + sum(DELTAS[uid] for uid in modifications)
        if abs(mass - expected) > TOLERANCE:
            wrong.append(f"{token}: {mass}, expected {expected:.6f} ({(mass - expected) * 1e6:+.1f} uDa)")

    assert not wrong, f"residues/{config}.yaml disagrees with UNIMOD:\n  " + "\n  ".join(wrong)


@pytest.mark.parametrize("config", CONFIGS)
def test_a_modification_has_one_mass(config: str) -> None:
    """The same modification on different residues implies the same delta.

    Independent of UNIMOD: a table can be internally inconsistent without any external
    reference, which is how formylation came to be 27.99491 on serine and 27.994915 on
    lysine.
    """
    residues = _residues(config)
    implied: dict[str, dict[str, float]] = {}
    for token, mass in residues.items():
        modifications = re.findall(r"\[UNIMOD:(\d+)\]", token)
        base = token.split("[")[0]
        if len(modifications) == 1 and base and base in residues:
            implied.setdefault(modifications[0], {})[base] = round(mass - residues[base], 9)

    inconsistent = {uid: per_base for uid, per_base in implied.items() if len(set(per_base.values())) > 1}

    assert not inconsistent, f"residues/{config}.yaml gives one modification several masses: {inconsistent}"

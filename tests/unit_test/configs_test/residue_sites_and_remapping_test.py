"""Every modification in a vocabulary sits on a site UNIMOD allows, and every mass label agrees with its remapping.

Two checks that `residue_masses_test.py` and `residue_remapping_test.py` do not cover:

- **Sites.** `X[UNIMOD:n]` claims modification n on residue X, UNIMOD lists where n occurs. A token
  on a site UNIMOD does not list is a typo in the residue or the id, which no mass check catches when
  the masses were built from the same wrong pair.
- **Remapped mass labels.** A dataset config rewrites a legacy label such as `K(+14.01565)` to a
  vocabulary token. The label states a mass, the token has one. If they disagree beyond the label's
  own precision, the mapping points at the wrong modification, and the spectrum is trained on, or
  scored against, a peptide of the wrong mass.

`SITES` is read from UNIMOD's `spec_<n>_site` and `spec_<n>_position` entries in
https://www.unimod.org/obo/unimod.obo (format-version 1.4, dated 17:02:2026, md5
4d76451525e5aa88d7eed408b9c61fbf, the file `residue_masses_test.py` vendors `DELTAS` from), vendored so the test needs
no network. `N-term` stands for any site UNIMOD allows at a peptide or protein N-terminus. Add an
entry when a config starts using a modification that is not here, the test fails loudly rather than
skipping one it does not know.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / "instanovo" / "configs"

# Where each modification the vocabularies use may occur, by UNIMOD id.
SITES: dict[str, list[str]] = {
    "1": ["C", "H", "K", "N-term", "R", "S", "T", "Y"],  # Acetyl
    "3": ["K", "N-term"],  # Biotin
    "4": ["C", "D", "E", "H", "K", "M", "N-term", "S", "T", "U", "Y"],  # Carbamidomethyl
    "5": ["C", "K", "M", "N-term", "R", "S", "T", "Y"],  # Carbamyl
    "6": ["C", "K", "N-term", "U", "W"],  # Carboxymethyl
    "7": ["F", "N", "N-term", "Q", "R"],  # Deamidated
    "21": ["C", "D", "E", "H", "K", "R", "S", "T", "Y"],  # Phospho
    "23": ["C", "D", "N", "N-term", "Q", "S", "T", "Y"],  # Dehydrated
    "26": ["C", "N-term"],  # Pyro-carbamidomethyl
    "27": ["E", "N-term"],  # Glu->pyro-Glu
    "28": ["N-term", "Q"],  # Gln->pyro-Glu
    "30": ["C-term", "D", "E"],  # Cation:Na
    "34": ["C", "C-term", "D", "E", "H", "I", "K", "L", "N", "N-term", "Q", "R", "S", "T"],  # Methyl
    "35": ["C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V", "W", "Y"],  # Oxidation
    "36": ["K", "N", "N-term", "P", "R"],  # Dimethyl
    "37": ["A", "K", "N-term", "R"],  # Trimethyl
    "43": ["C", "N", "S", "T"],  # HexNAc
    "55": ["C"],  # Glutathione
    "58": ["K", "N-term", "S", "T"],  # Propionyl
    "59": ["K", "N-term"],  # Propionyl:13C(3)
    "64": ["K", "N-term"],  # Succinyl
    "121": ["C", "K", "N-term", "S", "T"],  # GG
    "122": ["K", "N-term", "S", "T"],  # Formyl
    "141": ["K", "N-term"],  # Amidine
    "170": ["N"],  # Delta:H(-1)N(-1)18O(1)
    "188": ["I", "K", "L", "R"],  # Label:13C(6)
    "214": ["C", "H", "K", "N-term", "S", "T", "Y"],  # iTRAQ4plex
    "254": ["H", "K", "N-term"],  # Delta:H(2)C(2)
    "256": ["H", "K", "N-term"],  # Delta:H(4)C(3)
    "259": ["K"],  # Label:13C(6)15N(2)
    "267": ["R"],  # Label:13C(6)15N(4)
    "275": ["C", "Y"],  # Nitrosyl
    "299": ["D", "E", "K", "M", "N-term", "W"],  # Carboxy
    "303": ["C"],  # DeStreak
    "312": ["C"],  # Cysteinyl
    "327": ["S"],  # Delta:H(4)C(2)O(-1)S(1)
    "351": ["W"],  # Trp->Kynurenin
    "354": ["F", "W", "Y"],  # Nitro
    "368": ["C"],  # Cys->Dha
    "382": ["C", "N-term"],  # Cys->PyruvicAcid
    "385": ["C", "N", "N-term", "S", "T"],  # Ammonia-loss
    "403": ["N-term", "S"],  # Ser->LacticAcid
    "425": ["C", "E", "F", "I", "K", "L", "M", "P", "R", "U", "V", "W", "Y"],  # Dioxidation
    "447": ["D", "S", "T"],  # Deoxy
    "472": ["S", "T"],  # AEC-MAEC
    "481": ["A", "F", "K", "U", "Y"],  # Label:2H(4)
    "737": ["H", "K", "N-term", "S", "T", "Y"],  # TMT6plex
    "747": ["C", "K", "S"],  # Malonyl
    "766": ["M", "N-term"],  # Met-loss+Acetyl
    "893": ["C"],  # CarbamidomethylDTT
    "894": ["C"],  # CarboxymethylDTT
    "952": ["C-term", "D", "E"],  # Cation:Fe[II]
    "1009": ["C", "F", "H", "K", "N-term", "R", "W", "Y"],  # Thiazolidine
    "1289": ["K"],  # Butyryl
    "1312": ["C", "H", "K", "N-term"],  # Delta:H(6)C(3)O(1)
    "1363": ["K"],  # Crotonyl
    "1372": ["K", "N-term"],  # Acetyl:13C(2)
    "1385": ["D", "E"],  # Hydroxamic_acid
    "1827": ["E", "N-term"],  # Glu->pyro-Glu+Methyl:2H(2)13C(1)
    "1870": ["C-term", "D", "E"],  # Cation:Fe[III]
    "1910": ["C-term", "D", "E"],  # Cation:Al[III]
    "1922": ["P"],  # Pro->HAVA
    "2016": ["H", "K", "N-term", "S", "T", "Y"],  # TMTpro
}

# A mass label such as "K(+14.01565)", "[+42.011]-" or "(+42.01)": an optional residue, a signed delta.
MASS_LABEL = re.compile(r"^([A-Z]?)[\(\[]([+-]\d*\.?\d+)[\)\]]-?$")


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text()) or {}


def _vocabulary(name: str) -> dict[str, float]:
    table = _load(CONFIG_DIR / "residues" / f"{name}.yaml")
    return {str(token): float(mass) for token, mass in table.get("residues", table).items()}


def _group_choice(recipe: dict[str, Any], group: str) -> str | None:
    """The config a recipe selects from a group, whether it overrides it or not."""
    for entry in recipe.get("defaults") or []:
        if isinstance(entry, dict):
            for key, value in entry.items():
                if key.removeprefix("override ").strip() == group:
                    return str(value)
    return None


VOCABULARIES = sorted(path.stem for path in (CONFIG_DIR / "residues").glob("*.yaml"))
PAIRS = sorted(
    {
        (dataset, residues)
        for path in CONFIG_DIR.glob("*.yaml")
        if (dataset := _group_choice(_load(path), "dataset")) and (residues := _group_choice(_load(path), "residues"))
    }
)


def test_some_configs_are_checked() -> None:
    """The parametrised tests below pass vacuously if the configs stop being found."""
    assert VOCABULARIES, "no residues config found"
    assert PAIRS, "no recipe selects both a dataset and a residues config"


def _off_site(tokens: list[str]) -> list[str]:
    """The tokens that put a modification on a site UNIMOD does not list, or one SITES lacks."""
    wrong = []
    for token in tokens:
        base = token.split("[")[0]
        for uid in re.findall(r"\[UNIMOD:(\d+)\]", token):
            if uid not in SITES:
                wrong.append(f"{token}: no vendored UNIMOD sites for {uid}; add it to SITES")
            elif (base or "N-term") not in SITES[uid]:
                wrong.append(f"{token}: UNIMOD:{uid} is not listed on {base or 'the N-terminus'} (allowed: {', '.join(SITES[uid])})")
    return wrong


def _wrong_mass_labels(remapping: dict[str, str], vocabulary: dict[str, float]) -> list[str]:
    """The mass labels whose stated mass the token they are remapped to does not have."""
    wrong = []
    for label, token in remapping.items():
        found = MASS_LABEL.match(str(label))
        if found is None or token not in vocabulary:
            continue  # a named label such as "M(ox)", or a target residue_remapping_test.py reports
        base, delta = found.groups()
        decimals = len(delta.split(".")[1]) if "." in delta else 0
        tolerance = 0.5 * 10**-decimals + 6e-7  # half the label's last digit, plus the table's rounding
        expected = (vocabulary[base] if base else 0.0) + float(delta)
        if abs(vocabulary[token] - expected) > tolerance:
            wrong.append(f"{label} -> {token}: label implies {expected:.6f}, token weighs {vocabulary[token]:.6f}")
    return wrong


@pytest.mark.parametrize("vocabulary", VOCABULARIES)
def test_modifications_sit_on_sites_unimod_allows(vocabulary: str) -> None:
    """`X[UNIMOD:n]` needs X among n's sites, a standalone `[UNIMOD:n]` needs n allowed at the N-terminus."""
    wrong = _off_site(list(_vocabulary(vocabulary)))
    assert not wrong, f"residues/{vocabulary}.yaml puts modifications where UNIMOD does not:\n  " + "\n  ".join(wrong)


@pytest.mark.parametrize(("dataset", "residues"), PAIRS, ids=[f"{d}-{r}" for d, r in PAIRS])
def test_mass_labels_agree_with_their_remapping_target(dataset: str, residues: str) -> None:
    """A remapped label's stated mass matches the token it is remapped to, to the label's own precision."""
    remapping = _load(CONFIG_DIR / "dataset" / f"{dataset}.yaml").get("residue_remapping") or {}
    wrong = _wrong_mass_labels(remapping, _vocabulary(residues))
    assert not wrong, f"dataset/{dataset}.yaml remaps mass labels onto tokens of another mass:\n  " + "\n  ".join(wrong)


def test_a_wrong_site_or_mass_label_is_caught() -> None:
    """The checks bite: phosphorylation on W, an unknown id, and a methyl label mapped onto acetyl."""
    assert _off_site(["W[UNIMOD:21]"]) and _off_site(["K[UNIMOD:99999]"])
    assert not _off_site(["S[UNIMOD:21]", "[UNIMOD:1]"])
    vocabulary = _vocabulary("v1.3.0")
    assert _wrong_mass_labels({"K(+14.01565)": "K[UNIMOD:1]"}, vocabulary)
    assert not _wrong_mass_labels({"K(+42.01)": "K[UNIMOD:1]", "M(ox)": "M[UNIMOD:35]"}, vocabulary)

from pathlib import Path

import pytest
import yaml

from instanovo.utils.residues import residue_set_fingerprint

RESIDUES_DIR = Path(__file__).parents[3] / "instanovo" / "configs" / "residues"
REMAPPING_V130 = Path(__file__).parents[3] / "instanovo" / "configs" / "inference" / "residue_remapping" / "v1.3.0.yaml"

# The fingerprint of each released checkpoint's own residue set, in checkpoint order. The order
# fixes each residue's row in the embedding and output head, so a file that reorders, adds or
# removes a residue no longer matches the checkpoint it is named after.
RELEASED = [
    # instanovo-v1.2.0.ckpt (GitHub release 1.2.0)
    ("v1.2.0", 30, "0b6befd5c29b105a3fe243c24e2e319da655e7b25114781428e2ad393215d383"),
]

# v1.3.0.yaml before any v1.3.0 checkpoint has shipped: the residue set the next checkpoint will be
# trained from. Move it into RELEASED, fingerprinted from the checkpoint that ships.
V1_3_0_PINNED = (100, "a50dd86ae8aaa9fa97a66f6f21cf2c44a655cf7509bd8ed6c009e6718b724cfc")


def _residues(name: str) -> dict[str, float]:
    residues: dict[str, float] = yaml.safe_load((RESIDUES_DIR / f"{name}.yaml").read_text())["residues"]
    return residues


@pytest.mark.parametrize(("name", "count", "expected"), RELEASED, ids=[name for name, _, _ in RELEASED])
def test_released_residue_set_matches_its_checkpoint(name: str, count: int, expected: str) -> None:
    """Each released residue set lists its checkpoint's residues, with the same masses, in the same order."""
    residues = _residues(name)

    assert len(residues) == count
    assert residue_set_fingerprint(residues) == expected, f"{name}.yaml no longer matches its checkpoint: {list(residues)}"


def test_v1_3_0_residue_set_is_pinned_until_its_checkpoint_ships() -> None:
    """v1.3.0.yaml has not changed since it was pinned, this says nothing about any checkpoint.

    No v1.3.0 checkpoint has shipped with these masses yet. Whether a shipped checkpoint and this file
    agree is checked when it ships, by moving this entry into RELEASED with that checkpoint's fingerprint.
    """
    count, expected = V1_3_0_PINNED
    residues = _residues("v1.3.0")

    assert len(residues) == count
    assert residue_set_fingerprint(residues) == expected, f"v1.3.0.yaml changed since it was pinned: {list(residues)}"


# Tokens the v1.3.0 residue set leaves out: the cleaning leaves no rows for them,
# or their labels don't fit the fragments (phospho-D/H). The dataset remapping is shared with v2, so it still maps
# spellings onto them, training drops those rows.
DROPPED_FROM_V1_3_0 = frozenset(
    {
        "A[UNIMOD:37]",
        "C[UNIMOD:1312]",
        "C[UNIMOD:6]",
        "C[UNIMOD:894]",
        "D[UNIMOD:1910]",
        "D[UNIMOD:21]",
        "D[UNIMOD:299]",
        "D[UNIMOD:447]",
        "D[UNIMOD:4]",
        "D[UNIMOD:952]",
        "E[UNIMOD:1385]",
        "E[UNIMOD:1827]",
        "E[UNIMOD:1910]",
        "E[UNIMOD:30]",
        "E[UNIMOD:952]",
        "F[UNIMOD:35]",
        "H[UNIMOD:1312]",
        "H[UNIMOD:21]",
        "K[UNIMOD:299]",
        "L[UNIMOD:425]",
        "P[UNIMOD:1922]",
        "P[UNIMOD:425]",
        "S[UNIMOD:1]",
        "S[UNIMOD:327]",
        "S[UNIMOD:403]",
        "S[UNIMOD:447]",
        "S[UNIMOD:472]",
        "T[UNIMOD:447]",
        "T[UNIMOD:472]",
        "Y[UNIMOD:354]",
        "[UNIMOD:1312]",
        "[UNIMOD:1372]",
        "[UNIMOD:59]",
    }
)


def test_v1_3_0_dataset_remapping_targets_are_v1_3_0_residues() -> None:
    """Every spelling training remaps lands on a v1.3.0 residue, or on a token the set leaves out on purpose."""
    remapping = yaml.safe_load(REMAPPING_V130.read_text())
    residues = yaml.safe_load((RESIDUES_DIR / "v1.3.0.yaml").read_text())["residues"]

    assert set(remapping.values()) - set(residues) <= DROPPED_FROM_V1_3_0
    assert not DROPPED_FROM_V1_3_0 & set(residues)


def test_new_in_v1_3_0_lists_the_added_residues_in_the_residue_set_order() -> None:
    """`suppression=new_in_v1_3_0` suppresses every residue v1.3.0 adds to v1.2.0, in the order residues/v1.3.0.yaml lists them."""
    v1_2_0 = yaml.safe_load((RESIDUES_DIR / "v1.2.0.yaml").read_text())["residues"]
    v1_3_0 = yaml.safe_load((RESIDUES_DIR / "v1.3.0.yaml").read_text())["residues"]
    suppression = RESIDUES_DIR.parent / "inference" / "suppression" / "new_in_v1_3_0.yaml"
    suppressed = yaml.safe_load(suppression.read_text())["suppressed_residues"]

    assert suppressed == ["(+25.98)", *(residue for residue in v1_3_0 if residue not in v1_2_0)]

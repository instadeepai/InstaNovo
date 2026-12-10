import itertools
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from instanovo.utils.residues import MODIFICATION_MASS_TOLERANCE_DA, ResidueSet, ambiguous_residue_codes
from tests.residue_masses import residue_masses


def test_init(residue_set: Any) -> None:
    """Test residue set initialisation."""
    rs = ResidueSet(residue_masses=residue_set.residue_masses, residue_remapping={"E": "F"})

    assert rs.residue_masses == {
        "A": 10.5,
        "B": 20.75,
        "C": 15.68,
        "D": 18.25,
        "E": 12.33,
    }
    assert rs.residue_remapping == {"E": "F"}
    assert rs.special_tokens == ["[PAD]", "[SOS]", "[EOS]"]
    assert rs.vocab == ["[PAD]", "[SOS]", "[EOS]", "A", "B", "C", "D", "E"]
    assert rs.residue_to_index == {
        "[PAD]": 0,
        "[SOS]": 1,
        "[EOS]": 2,
        "A": 3,
        "B": 4,
        "C": 5,
        "D": 6,
        "E": 7,
    }
    assert rs.index_to_residue == {
        0: "[PAD]",
        1: "[SOS]",
        2: "[EOS]",
        3: "A",
        4: "B",
        5: "C",
        6: "D",
        7: "E",
    }
    assert rs.tokenizer_regex == (
        r"(\[(?:[^\[\]]|\[[^\[\]]*\])+\]"
        r"|\([^)]+\)"
        r"|[+-]?\d+(?:\.\d+)?"
        r"|[+-]?\.\d+"
        r")|"
        r"([A-Z]"
        r"(?:\[(?:[^\[\]]|\[[^\[\]]*\])+\]"
        r"|\([^)]+\)"
        r"|[+-]?\d+(?:\.\d+)?"
        r"|[+-]?\.\d+)?"
        r")"
    )
    assert rs.PAD_INDEX == 0
    assert rs.SOS_INDEX == 1
    assert rs.EOS_INDEX == 2


def test_update_remapping(residue_set: Any) -> None:
    """Test residue set remapping update."""
    rs = ResidueSet(residue_masses=residue_set.residue_masses)

    rs.update_remapping(mapping={"A": "A(+0.57)"})

    assert rs.residue_remapping == {"A": "A(+0.57)"}


def test_remap(extended_residue_set: ResidueSet) -> None:
    """Remapped spellings become vocabulary tokens, the tokens `encode` gives them. Other tokens stay as they are."""
    rs = ResidueSet(
        residue_masses=extended_residue_set.residue_masses,
        residue_remapping={"M(+15.99)": "M[UNIMOD:35]", "(+43.01)": "[UNIMOD:5]"},
    )
    tokens = ["(+43.01)", "P", "M(+15.99)", "M[UNIMOD:35]", "X", "K"]
    assert rs.remap(tokens) == ["[UNIMOD:5]", "P", "M[UNIMOD:35]", "M[UNIMOD:35]", "X", "K"]
    encodable = [token for token in tokens if token != "X"]
    assert [rs.residue_to_index[token] for token in rs.remap(encodable)] == rs.encode(encodable)
    assert rs.remap([]) == []


def test_remap_looks_each_token_up_once(extended_residue_set: ResidueSet) -> None:
    """A remapping value that is itself a key is not followed, as `encode` doesn't follow it."""
    rs = ResidueSet(
        residue_masses=extended_residue_set.residue_masses,
        residue_remapping={"M(ox)": "M(+15.99)", "M(+15.99)": "M[UNIMOD:35]"},
    )
    assert rs.remap(["M(ox)", "M(+15.99)"]) == ["M(+15.99)", "M[UNIMOD:35]"]


def test_get_mass(residue_set: Any) -> None:
    """Test residue mass."""
    rs = ResidueSet(residue_masses=residue_set.residue_masses)

    assert np.isclose(rs.get_mass("A"), 10.5)

    rs.update_remapping(mapping={"A(+0.57)": "A"})
    assert np.isclose(rs.get_mass("A(+0.57)"), 10.5)

    with pytest.raises(KeyError):
        rs.get_mass("K")


def test_get_sequence_mass(residue_set: Any) -> None:
    """Test residue sequence mass."""
    rs = ResidueSet(residue_masses=residue_set.residue_masses)

    assert np.isclose(rs.get_sequence_mass("BACDA", charge=None), 93.6906, rtol=1e-2)
    assert np.isclose(rs.get_sequence_mass("BACDA", charge=1), 94.697876, rtol=1e-2)
    assert np.isclose(rs.get_sequence_mass("BACDA", charge=2), 47.852576, rtol=1e-2)

    with pytest.raises(KeyError):
        rs.get_sequence_mass("ABCK", charge=None)


def test_tokenize(residue_set: Any) -> None:
    """Test peptide tokenizer."""
    rs = ResidueSet(residue_masses=residue_set.residue_masses)

    tokens = rs.tokenize("BACDE")
    assert tokens == ["B", "A", "C", "D", "E"]

    tokens = rs.tokenize("BAC[+57.02]DE")
    assert tokens == ["B", "A", "C[+57.02]", "D", "E"]

    tokens = rs.tokenize("BAC[57.02]DE")
    assert tokens == ["B", "A", "C[57.02]", "D", "E"]

    tokens = rs.tokenize("BAC[UNIMOD:4]DE")
    assert tokens == ["B", "A", "C[UNIMOD:4]", "D", "E"]

    tokens = rs.tokenize("BAC[IN:123]DE")
    assert tokens == ["B", "A", "C[IN:123]", "D", "E"]

    tokens = rs.tokenize("BAC[123]DE")
    assert tokens == ["B", "A", "C[123]", "D", "E"]

    tokens = rs.tokenize("BAQ(+0.98)DE")
    assert tokens == ["B", "A", "Q(+0.98)", "D", "E"]

    tokens = rs.tokenize("BAQ(+.98)DE")
    assert tokens == ["B", "A", "Q(+.98)", "D", "E"]

    tokens = rs.tokenize("BAQ(.98)DE")
    assert tokens == ["B", "A", "Q(.98)", "D", "E"]

    tokens = rs.tokenize("BAQ[+0.98]DE")
    assert tokens == ["B", "A", "Q[+0.98]", "D", "E"]

    tokens = rs.tokenize("BAQ[+.98]DE")
    assert tokens == ["B", "A", "Q[+.98]", "D", "E"]

    tokens = rs.tokenize("BAQ[.98]DE")
    assert tokens == ["B", "A", "Q[.98]", "D", "E"]

    tokens = rs.tokenize("BAQ+.98DE")
    assert tokens == ["B", "A", "Q+.98", "D", "E"]

    tokens = rs.tokenize("BAQ.98DE")
    assert tokens == ["B", "A", "Q.98", "D", "E"]

    tokens = rs.tokenize("BAM(ox)DE")
    assert tokens == ["B", "A", "M(ox)", "D", "E"]

    tokens = rs.tokenize("BAM[ox]DE")
    assert tokens == ["B", "A", "M[ox]", "D", "E"]

    tokens = rs.tokenize("(-17.03)BACDE")
    assert tokens == ["(-17.03)", "B", "A", "C", "D", "E"]

    tokens = rs.tokenize("[-17.03]BACDE")
    assert tokens == ["[-17.03]", "B", "A", "C", "D", "E"]

    tokens = rs.tokenize("-17.03BACDE")
    assert tokens == ["-17.03", "B", "A", "C", "D", "E"]

    tokens = rs.tokenize("(+43.01)BACDE")
    assert tokens == ["(+43.01)", "B", "A", "C", "D", "E"]

    tokens = rs.tokenize("[+43.01]BACDE")
    assert tokens == ["[+43.01]", "B", "A", "C", "D", "E"]

    tokens = rs.tokenize("[UNIMOD:5]BACDE")
    assert tokens == ["[UNIMOD:5]", "B", "A", "C", "D", "E"]

    tokens = rs.tokenize("[123]BACDE")
    assert tokens == ["[123]", "B", "A", "C", "D", "E"]

    tokens = rs.tokenize("+43.01BACDE")
    assert tokens == ["+43.01", "B", "A", "C", "D", "E"]

    tokens = rs.tokenize("ABCDEM[UNIMOD:35]")
    assert tokens == ["A", "B", "C", "D", "E", "M[UNIMOD:35]"]

    tokens = rs.tokenize("[UNIMOD:385][UNIMOD:5]BACDE")
    assert tokens == ["[UNIMOD:385]", "[UNIMOD:5]", "B", "A", "C", "D", "E"]

    # ProForma N-terminal groups: the hyphen is a separator, never a token.
    tokens = rs.tokenize("[UNIMOD:1]-BACDE")
    assert tokens == ["[UNIMOD:1]", "B", "A", "C", "D", "E"]

    tokens = rs.tokenize("[UNIMOD:5][UNIMOD:385]-BACDE")
    assert tokens == ["[UNIMOD:5]", "[UNIMOD:385]", "B", "A", "C", "D", "E"]

    tokens = rs.tokenize("BACDE-[UNIMOD:1]")
    assert tokens == ["B", "A", "C", "D", "E", "[UNIMOD:1]"]

    # Comma-separated, as written to the predictions_tokenised column.
    tokens = rs.tokenize("[UNIMOD:5], [UNIMOD:385], B, A, C")
    assert tokens == ["[UNIMOD:5]", "[UNIMOD:385]", "B", "A", "C"]


def test_detokenize(residue_set: Any) -> None:
    """Test residue detokenizer."""
    rs = ResidueSet(residue_masses=residue_set.residue_masses)

    peptide = rs.detokenize(["B", "A", "C", "D", "E"])
    assert peptide == "BACDE"

    peptide = rs.detokenize(["B", "A(+57.02)", "C", "D", "E"])
    assert peptide == "BA(+57.02)CDE"

    peptide = rs.detokenize(["K", "A(+57.02)", "C", "D", "E"])
    assert peptide == "KA(+57.02)CDE"

    peptide = rs.detokenize(["[UNIMOD:5][UNIMOD:385]", "B", "A", "C"])
    assert peptide == "[UNIMOD:5][UNIMOD:385]BAC"


def test_encoder(residue_set: Any) -> None:
    """Test residue encoder."""
    rs = ResidueSet(residue_masses=residue_set.residue_masses)

    tokens = rs.encode(["B", "A", "C", "D", "E"])
    assert tokens == [4, 3, 5, 6, 7]

    tokens = rs.encode(["B", "A", "C", "D", "E"], add_eos=True)
    assert tokens == [4, 3, 5, 6, 7, 2]

    tokens = rs.encode(["B", "A", "C", "D", "E"], add_eos=True, pad_length=7)
    assert tokens == [4, 3, 5, 6, 7, 2, 0]

    tokens = rs.encode(["B", "A", "C", "D", "E"], add_eos=True, pad_length=7, return_tensor="np")
    assert np.array_equal(tokens, np.array([4, 3, 5, 6, 7, 2, 0]))

    tokens = rs.encode(["B", "A", "C", "D", "E"], add_eos=True, pad_length=7, return_tensor="pt")
    assert torch.equal(tokens, torch.tensor([4, 3, 5, 6, 7, 2, 0]))


def test_decoder(residue_set: Any) -> None:
    """Test residue decoder."""
    rs = ResidueSet(residue_masses=residue_set.residue_masses)

    tokens = rs.decode([4, 3, 5, 6, 7])
    assert tokens == ["B", "A", "C", "D", "E"]

    tokens = rs.decode([4, 3, 5, 6, 7], reverse=True)
    assert tokens == ["E", "D", "C", "A", "B"]

    tokens = rs.decode([4, 3, 5, 6, 7, 2, 0])
    assert tokens == ["B", "A", "C", "D", "E"]


def test_length(residue_set: Any) -> None:
    """Test residue sequence length."""
    rs = ResidueSet(residue_masses=residue_set.residue_masses)

    assert len(rs) == 8


# Spellings of carbamylation + NH3 loss followed by PEPTIDE, all name the same peptide.
_CARBAMYL_NH3_LOSS_SPELLINGS: list[Any] = [
    "[UNIMOD:5][UNIMOD:385]-PEPTIDE",
    "[UNIMOD:5][UNIMOD:385]PEPTIDE",
    "[UNIMOD:5]-[UNIMOD:385]PEPTIDE",
    "[UNIMOD:5], [UNIMOD:385], P, E, P, T, I, D, E",
    "[UNIMOD:5][UNIMOD:385], P, E, P, T, I, D, E",
    ["[UNIMOD:5]", "[UNIMOD:385]", "P", "E", "P", "T", "I", "D", "E"],
    ["[UNIMOD:5][UNIMOD:385]", "P", "E", "P", "T", "I", "D", "E"],
    # Each tag spelled by mass resolves to a token on its own.
    "[+43.005814][-17.026549]-PEPTIDE",
]
# The tags of a ProForma group are unordered, so these name the same peptide too. A vocabulary
# without the composite token keeps them in the order given.
_CARBAMYL_NH3_LOSS_REVERSED_SPELLINGS: list[Any] = [
    "[UNIMOD:385][UNIMOD:5]-PEPTIDE",
    "[UNIMOD:385][UNIMOD:5]PEPTIDE",
    "[UNIMOD:385], [UNIMOD:5], P, E, P, T, I, D, E",
    ["[UNIMOD:385]", "[UNIMOD:5]", "P", "E", "P", "T", "I", "D", "E"],
    ["[UNIMOD:385][UNIMOD:5]", "P", "E", "P", "T", "I", "D", "E"],
    "[-17.026549][+43.005814]-PEPTIDE",
]
# Equivalent ProForma spellings of the same +25.979265 Da as one tag. They resolve only in a
# vocabulary with a single token of that mass.
_CARBAMYL_NH3_LOSS_MASS_SPELLINGS: list[Any] = [
    "[Formula:H-2C1O1]-PEPTIDE",
    "[+25.979265]-PEPTIDE",
    "[U:+25.979]-PEPTIDE",
    "(+25.98)PEPTIDE",
    "+25.98PEPTIDE",
    # The value Casanovo once used, 1 mDa heavy: within the 2 mDa floor.
    "[+25.980265]-PEPTIDE",
]


@pytest.mark.parametrize("sequence", _CARBAMYL_NH3_LOSS_SPELLINGS + _CARBAMYL_NH3_LOSS_REVERSED_SPELLINGS + _CARBAMYL_NH3_LOSS_MASS_SPELLINGS)
def test_tokenize_uses_the_composite_n_terminal_token(extended_residue_set: ResidueSet, sequence: Any) -> None:
    """A vocabulary with the composite token always tokenizes to it, from any spelling."""
    assert extended_residue_set.tokenize(sequence) == ["[UNIMOD:5][UNIMOD:385]", "P", "E", "P", "T", "I", "D", "E"]


@pytest.mark.parametrize("sequence", _CARBAMYL_NH3_LOSS_SPELLINGS)
def test_tokenize_splits_the_composite_without_a_vocabulary_token(default_residue_set: ResidueSet, sequence: Any) -> None:
    """A vocabulary without the composite token always tokenizes to its two components."""
    assert default_residue_set.tokenize(sequence) == ["[UNIMOD:5]", "[UNIMOD:385]", "P", "E", "P", "T", "I", "D", "E"]


@pytest.mark.parametrize("sequence", _CARBAMYL_NH3_LOSS_MASS_SPELLINGS)
def test_tokenize_leaves_a_mass_without_a_token_unresolved(default_residue_set: ResidueSet, sequence: str) -> None:
    """Without a token of that mass, a one-tag mass spelling is not guessed into two tokens."""
    tokens = default_residue_set.tokenize(sequence)
    assert tokens[1:] == ["P", "E", "P", "T", "I", "D", "E"]
    assert tokens[0] not in default_residue_set


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        # Single N-terminal modifications, with and without the ProForma hyphen.
        ("[UNIMOD:1]-PEPTIDEK", ["[UNIMOD:1]", "P", "E", "P", "T", "I", "D", "E", "K"]),
        ("[UNIMOD:1]PEPTIDEK", ["[UNIMOD:1]", "P", "E", "P", "T", "I", "D", "E", "K"]),
        ("[UNIMOD:5]-QC[UNIMOD:4]K", ["[UNIMOD:5]", "Q", "C[UNIMOD:4]", "K"]),
        ("[UNIMOD:385]-QK", ["[UNIMOD:385]", "Q", "K"]),
        # The composite next to a modified residue.
        ("[UNIMOD:5][UNIMOD:385]-QM[UNIMOD:35]K", ["[UNIMOD:5][UNIMOD:385]", "Q", "M[UNIMOD:35]", "K"]),
        # Components in the other order are the composite, spelled in the vocabulary's order.
        ("[UNIMOD:385][UNIMOD:5]-PEP", ["[UNIMOD:5][UNIMOD:385]", "P", "E", "P"]),
        ("[UNIMOD:385][UNIMOD:5][UNIMOD:1]-G", ["[UNIMOD:5][UNIMOD:385]", "[UNIMOD:1]", "G"]),
        # Components that are not adjacent stay split.
        ("[UNIMOD:385][UNIMOD:1][UNIMOD:5]-G", ["[UNIMOD:385]", "[UNIMOD:1]", "[UNIMOD:5]", "G"]),
        # Combinations with no composite token stay split.
        ("[UNIMOD:1][UNIMOD:385]-PEP", ["[UNIMOD:1]", "[UNIMOD:385]", "P", "E", "P"]),
        ("[UNIMOD:5][UNIMOD:1]-PEP", ["[UNIMOD:5]", "[UNIMOD:1]", "P", "E", "P"]),
        # The composite is found inside a longer run.
        ("[UNIMOD:1][UNIMOD:5][UNIMOD:385]-G", ["[UNIMOD:1]", "[UNIMOD:5][UNIMOD:385]", "G"]),
        # A C-terminal group: the hyphen is dropped and the tag is kept, not glued to K.
        ("PEK-[UNIMOD:1]", ["P", "E", "K", "[UNIMOD:1]"]),
        # Terminal modifications mid-sequence, as seen in real predictions.
        ("G, [UNIMOD:385], [UNIMOD:385], G", ["G", "[UNIMOD:385]", "[UNIMOD:385]", "G"]),
        ("G, [UNIMOD:5], [UNIMOD:385], G", ["G", "[UNIMOD:5][UNIMOD:385]", "G"]),
        (
            "[UNIMOD:1], [UNIMOD:385], [UNIMOD:385], [UNIMOD:5], [UNIMOD:385], G",
            ["[UNIMOD:1]", "[UNIMOD:385]", "[UNIMOD:385]", "[UNIMOD:5][UNIMOD:385]", "G"],
        ),
        # Lysine carbamylation is a residue token, not an N-terminal one.
        ("[UNIMOD:5]-PEK[UNIMOD:5]", ["[UNIMOD:5]", "P", "E", "K[UNIMOD:5]"]),
        # Modifications only.
        ("[UNIMOD:5][UNIMOD:385]", ["[UNIMOD:5][UNIMOD:385]"]),
        ("", []),
    ],
)
def test_tokenize_n_terminal_edge_cases(extended_residue_set: ResidueSet, sequence: str, expected: list[str]) -> None:
    """N-terminal modifications tokenize to vocabulary tokens wherever they appear."""
    tokens = extended_residue_set.tokenize(sequence)
    assert tokens == expected
    assert all(token in extended_residue_set for token in tokens)


def test_tokenize_applies_remapping_before_merging(extended_residue_set: ResidueSet) -> None:
    """Remapped components merge into the composite token they name."""
    rs = ResidueSet(
        residue_masses=extended_residue_set.residue_masses,
        residue_remapping={"(+43.01)": "[UNIMOD:5]", "(-17.03)": "[UNIMOD:385]"},
    )
    assert rs.tokenize("(+43.01)(-17.03)PEP") == ["[UNIMOD:5][UNIMOD:385]", "P", "E", "P"]
    assert rs.tokenize("(+43.01)PEP") == ["(+43.01)", "P", "E", "P"]
    assert rs.tokenize("(-17.03)(+43.01)PEP") == ["[UNIMOD:5][UNIMOD:385]", "P", "E", "P"]


def test_tokenize_matches_composites_in_any_order() -> None:
    """Adjacent tags in any order merge into the vocabulary's composite token, whatever it is."""
    rs = ResidueSet(
        residue_masses={**residue_masses("P", "E", "[UNIMOD:1]", "[UNIMOD:5]", "[UNIMOD:385]"), "[UNIMOD:1][UNIMOD:5][UNIMOD:385]": 67.989830}
    )
    for order in itertools.permutations(["[UNIMOD:1]", "[UNIMOD:5]", "[UNIMOD:385]"]):
        assert rs.tokenize(f"{''.join(order)}-PEP") == ["[UNIMOD:1][UNIMOD:5][UNIMOD:385]", "P", "E", "P"]
    # Repeating a component makes a different multiset, which is not the composite.
    assert rs.tokenize("[UNIMOD:5][UNIMOD:5][UNIMOD:385]-P") == ["[UNIMOD:5]", "[UNIMOD:5]", "[UNIMOD:385]", "P"]


@pytest.mark.parametrize("sequence", _CARBAMYL_NH3_LOSS_REVERSED_SPELLINGS)
def test_reversed_composite_encodes_as_the_composite(extended_residue_set: ResidueSet, sequence: Any) -> None:
    """Both tag orders encode to the same indices and have the same mass."""
    expected = extended_residue_set.tokenize("[UNIMOD:5][UNIMOD:385]-PEPTIDE")
    tokens = extended_residue_set.tokenize(sequence)
    assert extended_residue_set.encode(tokens) == extended_residue_set.encode(expected)
    assert np.isclose(extended_residue_set.get_sequence_mass(tokens, charge=2), extended_residue_set.get_sequence_mass(expected, charge=2))


def test_canonicalize_tokens_is_idempotent(extended_residue_set: ResidueSet, default_residue_set: ResidueSet) -> None:
    """Canonical tokens are a fixed point, and canonicalizing never changes the mass."""
    for rs, spellings in (
        (extended_residue_set, _CARBAMYL_NH3_LOSS_SPELLINGS + _CARBAMYL_NH3_LOSS_REVERSED_SPELLINGS + _CARBAMYL_NH3_LOSS_MASS_SPELLINGS),
        (default_residue_set, _CARBAMYL_NH3_LOSS_SPELLINGS + _CARBAMYL_NH3_LOSS_REVERSED_SPELLINGS),
    ):
        for sequence in spellings:
            tokens = rs.tokenize(sequence)
            assert rs.canonicalize_tokens(tokens) == tokens
            assert rs.tokenize(rs.detokenize(tokens)) == tokens
            assert np.isclose(rs.get_sequence_mass(tokens, charge=2), rs.get_sequence_mass("[UNIMOD:5][UNIMOD:385]PEPTIDE", charge=2))


def test_canonicalize_tokens_leaves_special_and_unknown_tokens(extended_residue_set: ResidueSet) -> None:
    """Special tokens and unknown modifications are passed through untouched."""
    tokens = ["[PAD]", "[UNIMOD:5]", "[UNIMOD:385]", "[PAD]", "[UNIMOD:99999]", "P"]
    assert extended_residue_set.canonicalize_tokens(tokens) == ["[PAD]", "[UNIMOD:5][UNIMOD:385]", "[PAD]", "[UNIMOD:99999]", "P"]


def test_is_standalone_modification() -> None:
    """Tokens without an amino acid are N-terminal modifications."""
    assert ResidueSet.is_standalone_modification("[UNIMOD:1]")
    assert ResidueSet.is_standalone_modification("[UNIMOD:5][UNIMOD:385]")
    assert ResidueSet.is_standalone_modification("(+42.01)")
    assert ResidueSet.is_standalone_modification("-17.03")
    assert not ResidueSet.is_standalone_modification("K[UNIMOD:1]")
    assert not ResidueSet.is_standalone_modification("P")
    assert not ResidueSet.is_standalone_modification("")


def test_n_terminal_composite_mass(extended_residue_set: ResidueSet, default_residue_set: ResidueSet) -> None:
    """The composite token weighs exactly its two components."""
    composite = extended_residue_set.get_mass("[UNIMOD:5][UNIMOD:385]")
    components = default_residue_set.get_mass("[UNIMOD:5]") + default_residue_set.get_mass("[UNIMOD:385]")
    assert composite == pytest.approx(25.979265, abs=1e-6)
    assert composite == pytest.approx(components, abs=1e-6)
    assert extended_residue_set.get_sequence_mass("[UNIMOD:5][UNIMOD:385]-PEP", charge=None) == pytest.approx(
        default_residue_set.get_sequence_mass("[UNIMOD:5][UNIMOD:385]-PEP", charge=None), abs=1e-6
    )


def test_encode_decode_n_terminal_round_trip(extended_residue_set: ResidueSet) -> None:
    """N-terminal tokens survive encoding and the reversed decoding the transformer uses."""
    rs = extended_residue_set
    for sequence in ("[UNIMOD:5][UNIMOD:385]-PEPK", "[UNIMOD:1]-PEPK", "[UNIMOD:5], [UNIMOD:385], P, E, P, K"):
        tokens = rs.tokenize(sequence)
        encoded = rs.encode(tokens[::-1], add_eos=True, return_tensor="pt")
        assert encoded[-1] == rs.EOS_INDEX
        assert rs.decode(encoded, reverse=True) == tokens

    composite_index = rs.residue_to_index["[UNIMOD:5][UNIMOD:385]"]
    assert rs.encode(rs.tokenize("[UNIMOD:5][UNIMOD:385]-P"))[0] == composite_index
    assert rs.encode(rs.tokenize("[UNIMOD:5]-[UNIMOD:385]P"))[0] == composite_index


@pytest.mark.parametrize(
    ("tag", "mass"),
    [
        ("[+25.979265]", 25.979265),
        ("[-17.026549]", -17.026549),
        ("(+42.01)", 42.01),
        ("+42.01", 42.01),
        ("-.98", -0.98),
        ("[U:+15.995]", 15.995),
        ("[Obs:-17.03]", -17.03),
        ("[Formula:H-2C1O1]", 25.979265),
        ("[Formula:C2H2O]", 42.010565),
        ("[Formula:H-3N-1]", -17.026549),
        ("[Formula:H-2 C1 O1]", 25.979265),
        # Isotope groups: TMT6plex, iTRAQ4plex, TMTpro and 13C2-acetyl.
        ("[Formula:H20C8[13C4]N[15N]O2]", 229.162932),
        ("[Formula:H12C4[13C3]N[15N]O]", 144.102063),
        ("[Formula:H25C8[13C7]N[15N2]O3]", 304.207146),
        ("[Formula:[13C2][12C-2]H2C2O]", 44.017274),
        # Not mass spellings.
        ("[UNIMOD:5]", None),
        ("[Acetyl]", None),
        ("[42.01]", None),
        ("[+42.01", None),
        ("+42.01]", None),
        ("[+42.01)", None),
        ("(+42.01]", None),
        ("[Formula:C2Zz2]", None),
        ("[Formula:C2H2O)]", None),
        ("[Formula:[99C]]", None),
        ("[Formula:[13Zz]]", None),
    ],
)
def test_spelled_mass(tag: str, mass: float | None) -> None:
    """Mass-delta and formula tags spell out a mass, named tags do not."""
    spelled = ResidueSet._spelled_mass(tag)
    if mass is None:
        assert spelled is None
    else:
        assert spelled is not None
        assert spelled[0] == pytest.approx(mass, abs=1e-5)


@pytest.mark.parametrize(
    ("tag", "tolerance"),
    [
        ("[+25.979265]", MODIFICATION_MASS_TOLERANCE_DA),
        ("[+42.011]", MODIFICATION_MASS_TOLERANCE_DA),
        ("(+42.01)", 0.005),
        ("+42.0", 0.05),
        ("[+42]", 0.5),
        ("[Formula:C2H2O]", MODIFICATION_MASS_TOLERANCE_DA),
    ],
)
def test_spelled_mass_tolerance_follows_written_precision(tag: str, tolerance: float) -> None:
    """A mass is matched within half its last written decimal place, never tighter than the floor."""
    spelled = ResidueSet._spelled_mass(tag)
    assert spelled is not None
    assert spelled[1] == pytest.approx(tolerance)


@pytest.mark.parametrize(
    ("sequence", "extended", "default"),
    [
        ("[+42.0106]-PEPK", ["[UNIMOD:1]", "P", "E", "P", "K"], ["[UNIMOD:1]", "P", "E", "P", "K"]),
        ("[Formula:C2H2O]-PEPK", ["[UNIMOD:1]", "P", "E", "P", "K"], ["[UNIMOD:1]", "P", "E", "P", "K"]),
        ("(-17.03)QK", ["[UNIMOD:385]", "Q", "K"], ["[UNIMOD:385]", "Q", "K"]),
        # A mass with no matching token, single or paired, is left as written.
        ("[+99.9]-PEPK", ["[+99.9]", "P", "E", "P", "K"], ["[+99.9]", "P", "E", "P", "K"]),
        # Unparsable notation is left as written rather than guessed.
        ("[Acetyl]-PEPK", ["[Acetyl]", "P", "E", "P", "K"], ["[Acetyl]", "P", "E", "P", "K"]),
        # A mass tag mixed with a named tag in one run.
        (
            "[UNIMOD:1][+25.98]-PEPK",
            ["[UNIMOD:1]", "[UNIMOD:5][UNIMOD:385]", "P", "E", "P", "K"],
            ["[UNIMOD:1]", "[+25.98]", "P", "E", "P", "K"],
        ),
        # Real corpus labels whose mass equals a SUM of tokens: a different modification with the
        # same formula (succinyl = acetyl + carboxymethyl) must not be relabelled as that pair.
        ("(+100.016044)PEPK", ["(+100.016044)", "P", "E", "P", "K"], ["(+100.016044)", "P", "E", "P", "K"]),
        ("(+71.037114)PEPK", ["(+71.037114)", "P", "E", "P", "K"], ["(+71.037114)", "P", "E", "P", "K"]),
        ("(+56.026215)PEPK", ["(+56.026215)", "P", "E", "P", "K"], ["(+56.026215)", "P", "E", "P", "K"]),
        # Guanidination is 11 mDa from acetylation, written to 6 decimals it is not acetylation.
        ("(+42.021798)PEPK", ["(+42.021798)", "P", "E", "P", "K"], ["(+42.021798)", "P", "E", "P", "K"]),
        # Written to 2 decimals, a mass between two tokens resolves to neither.
        ("[+26.00]-PEPK", ["[+26.00]", "P", "E", "P", "K"], ["[+26.00]", "P", "E", "P", "K"]),
    ],
)
def test_tokenize_resolves_standalone_modifications_by_mass(
    extended_residue_set: ResidueSet, default_residue_set: ResidueSet, sequence: str, extended: list[str], default: list[str]
) -> None:
    """Mass-spelled N-terminal modifications resolve to the vocabulary's tokens, or stay as written."""
    assert extended_residue_set.tokenize(sequence) == extended
    assert default_residue_set.tokenize(sequence) == default


def test_mass_resolution_is_unambiguous(extended_residue_set: ResidueSet, default_residue_set: ResidueSet) -> None:
    """Every standalone token's own mass resolves back to that token, within the tolerance."""
    for rs in (extended_residue_set, default_residue_set):
        for token, mass in rs._standalone_masses.items():
            for offset in (0.0, 0.9 * MODIFICATION_MASS_TOLERANCE_DA, -0.9 * MODIFICATION_MASS_TOLERANCE_DA):
                assert rs._resolve_standalone(f"[{mass + offset:+.6f}]") == [token]


def test_mass_resolution_rejects_ambiguous_matches() -> None:
    """Two tokens within the tolerance of one mass resolve to neither."""
    rs = ResidueSet(residue_masses={**residue_masses("P"), "[X:1]": 42.010565, "[X:2]": 42.0125})
    assert rs.tokenize("[+42.0115]-P") == ["[+42.0115]", "P"]
    assert rs.tokenize("(+42.01)P") == ["(+42.01)", "P"]
    # Far enough from one of them, at the precision written.
    assert rs.tokenize("[+42.0090]-P") == ["[X:1]", "P"]


@pytest.mark.parametrize("config", ["v1.3.0", "v1.2.0"])
def test_every_vocabulary_token_round_trips(config: str) -> None:
    """Every token tokenizes back to itself, alone and inside a peptide."""
    with open(f"instanovo/configs/residues/{config}.yaml") as f:
        rs = ResidueSet(residue_masses=yaml.safe_load(f)["residues"])
    for token in rs.residue_masses:
        assert rs.tokenize(rs.detokenize([token])) == [token]
        if rs.is_standalone_modification(token):
            assert rs.tokenize(f"{token}-PEK") == [token, "P", "E", "K"]
        else:
            assert rs.tokenize(f"PE{token}K") == ["P", "E", token, "K"]


def test_tokenize_bare_mass_deltas(extended_residue_set: ResidueSet) -> None:
    """Labels written as bare deltas (ProteoBench's +43.006-17.027...) resolve to the composite."""
    assert extended_residue_set.tokenize("+43.006-17.027PEPK") == ["[UNIMOD:5][UNIMOD:385]", "P", "E", "P", "K"]


@pytest.mark.parametrize(
    ("sequence", "token"),
    [
        ("[Formula:H20C8[13C4]N[15N]O2]-PEPK", "[UNIMOD:737]"),
        ("[Formula:H12C4[13C3]N[15N]O]-PEPK", "[UNIMOD:214]"),
        ("[Formula:H25C8[13C7]N[15N2]O3]-PEPK", "[UNIMOD:2016]"),
        ("[Formula:[13C2]H2O]-PEPK", "[UNIMOD:1372]"),
        ("[Formula:H4[13C3]O]-PEPK", "[UNIMOD:59]"),
    ],
)
def test_isotope_labelled_formulas_tokenize_to_their_token(extended_residue_set: ResidueSet, sequence: str, token: str) -> None:
    """A formula with isotope groups stays one tag and resolves to the isotope-labelled token."""
    # Two of these heavy N-terminal labels aren't in the v1.3.0 set, add them so every formula shape is covered.
    residue_set = ResidueSet(residue_masses={**extended_residue_set.residue_masses, "[UNIMOD:1372]": 44.017274, "[UNIMOD:59]": 59.036279})
    assert residue_set.tokenize(sequence) == [token, "P", "E", "P", "K"]


@pytest.mark.parametrize(
    ("sequence", "misplaced"),
    [
        ("[UNIMOD:1]-PEPTIDE", False),
        ("[UNIMOD:5][UNIMOD:385]-PEPTIDE", False),
        ("[UNIMOD:385][UNIMOD:5]-PEPTIDE", False),
        ("(+42.01)PEPTIDE", False),
        ("PEPC[UNIMOD:4]TIDE", False),
        ("PEPTIDE", False),
        # A bracketed tag after a residue modifies that residue, so it is a residue token, not misplaced.
        ("PEP[UNIMOD:1]TIDE", False),
        # A mid-sequence hyphen, or a second tag on one residue, leaves a standalone tag between residues.
        ("PEP-[UNIMOD:1]TIDE", True),
        ("PEP[UNIMOD:1][UNIMOD:385]TIDE", True),
        (["P", "[UNIMOD:1]", "E"], True),
        # A tag after the last residue is C-terminal, not a misplaced N-terminal one.
        ("PEPTIDE-[UNIMOD:1]", False),
        ("DLVPDLSNFYAQYK-(+21.981943)", False),
    ],
)
def test_misplaced_n_terminal_modification(extended_residue_set: ResidueSet, sequence: str | list[str], misplaced: bool) -> None:
    """Only a standalone modification after a residue is misplaced, one or more at the start are not."""
    assert ResidueSet.has_misplaced_n_terminal_modification(extended_residue_set.tokenize(sequence)) == misplaced


@pytest.mark.parametrize(
    ("residues", "expected"),
    [
        ({"B"}, {"B": "Asx: asparagine or aspartic acid"}),
        ({"Z", "J", "X"}, {"Z": "Glx: glutamine or glutamic acid", "J": "Xle: leucine or isoleucine", "X": "Xaa: an unknown amino acid"}),
        ({"X[UNIMOD:35]"}, {"X[UNIMOD:35]": "Xaa: an unknown amino acid"}),
        # Real amino acids, standard or not, and modifications are not ambiguous.
        ({"U", "O", "L", "M[UNIMOD:35]", "[UNIMOD:1]"}, {}),
    ],
)
def test_ambiguous_residue_codes(residues: set[str], expected: dict[str, str]) -> None:
    """B, Z, J and X are named. Every other token, U and O included, is not."""
    assert ambiguous_residue_codes(residues) == expected


@pytest.mark.parametrize(
    ("sequence", "c_terminal"),
    [
        ("DLVPDLSNFYAQYK-(+21.981943)", True),
        ("PEPTIDEK-[UNIMOD:30]", True),
        ("PEPTIDEK-[+21.981943]", True),
        ("PEPTIDE-[UNIMOD:1]", True),
        # A legacy label whose C-terminal mass is remapped to an N-terminal token is still C-terminal.
        ("PEPTIDE-(+42.010565)", True),
        (["P", "E", "K", "[UNIMOD:30]"], True),
        ("[UNIMOD:1]-PEPTIDE", False),
        ("PEPTIDE", False),
        ("PEPTIDEK[UNIMOD:30]", False),
        ("PEP-[UNIMOD:1]TIDE", False),
        # No residue at all is residueless, not C-terminal.
        (["[UNIMOD:1]"], False),
        ([], False),
    ],
)
def test_c_terminal_modification(extended_residue_set: ResidueSet, sequence: str | list[str], c_terminal: bool) -> None:
    """A modification with no amino acid after the last residue is C-terminal, whatever its spelling."""
    assert ResidueSet.has_c_terminal_modification(extended_residue_set.tokenize(sequence)) == c_terminal


def test_encodable_remapping_keys_need_their_target_in_the_set() -> None:
    """A remapping key counts only when its target is a residue of this set, so a label using it can be encoded."""
    residue_set = ResidueSet(
        residue_masses=residue_masses("S", "S[UNIMOD:21]"),
        residue_remapping={"S(+79.97)": "S[UNIMOD:21]", "D(+79.966331)": "D[UNIMOD:21]"},
    )

    assert residue_set.encodable_remapping_keys == {"S(+79.97)"}

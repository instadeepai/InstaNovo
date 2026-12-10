from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping
from functools import cached_property
from typing import Literal, overload

import numpy as np
import torch

from instanovo.constants import H2O_MASS, PROTON_MASS_AMU, SpecialTokens
from instanovo.types import Peptide
from instanovo.types.sequences import Token

# Monoisotopic element masses for ProForma `Formula:` tags.
_ELEMENT_MASSES = {
    "H": 1.00782503207,
    "C": 12.0,
    "N": 14.0030740048,
    "O": 15.99491461956,
    "P": 30.97376163,
    "S": 31.97207100,
    "Na": 22.9897692809,
    "K": 38.96370668,
    "Se": 79.9165213,
}
# A signed mass delta, optionally with a ProForma mass prefix: +25.98, [-17.027], (U:+42.011).
_MASS_DELTA = re.compile(r"[\[(]?(?:(?:U|M|R|X|G|Obs):)?([+-](?:\d+(?:\.\d*)?|\.\d+))[\])]?")
_CLOSING_BRACKET = {"[": "]", "(": ")"}
# Monoisotopic masses of the isotopes a ProForma formula can name, as in [13C4] or [12C-2].
_ISOTOPE_MASSES = {
    ("H", 1): 1.00782503207,
    ("H", 2): 2.01410177812,
    ("C", 12): 12.0,
    ("C", 13): 13.00335483507,
    ("N", 14): 14.0030740048,
    ("N", 15): 15.0001088989,
    ("O", 16): 15.99491461956,
    ("O", 17): 16.99913175650,
    ("O", 18): 17.99915961286,
    ("S", 32): 31.97207100,
    ("S", 34): 33.967867004,
}
# A formula may contain bracketed isotope groups, so its own closing bracket is the last one.
_FORMULA = re.compile(r"\[Formula:((?:[^\[\]]|\[[^\[\]]*\])+)\]")
# An element with an optional count (C2, H-3), or an isotope group with its count inside ([13C4]).
_FORMULA_ELEMENT = re.compile(r"\s*(?:\[(\d+)([A-Z][a-z]?)(-?\d+)?\]|([A-Z][a-z]?)(-?\d+)?)")
# Smallest tolerance, in Daltons, for matching a spelled-out mass to a vocabulary token. A mass
# written with fewer decimals is matched within half its last decimal place instead.
MODIFICATION_MASS_TOLERANCE_DA = 0.002

# One-letter codes that stand for more than one amino acid, or an unknown one. A label using one doesn't say
# which residue the spectrum holds, so it can't be trained or scored on.
AMBIGUOUS_RESIDUE_CODES = {
    "B": "Asx: asparagine or aspartic acid",
    "Z": "Glx: glutamine or glutamic acid",
    "J": "Xle: leucine or isoleucine",
    "X": "Xaa: an unknown amino acid",
}


def ambiguous_residue_codes(residues: Iterable[Token]) -> dict[Token, str]:
    """The tokens among `residues` built on an ambiguous one-letter code, with what each code stands for."""
    return {residue: AMBIGUOUS_RESIDUE_CODES[residue[0]] for residue in residues if residue and residue[0] in AMBIGUOUS_RESIDUE_CODES}


def residue_set_fingerprint(residue_masses: Mapping[str, float]) -> str:
    """SHA-256 of the residue names and masses, in order.

    The order fixes each residue's row in a model's embedding and output head, so two residue sets
    share a fingerprint only when a checkpoint built on one fits the other row for row.
    """
    text = "\n".join(f"{name} {float(mass)!r}" for name, mass in residue_masses.items())
    return hashlib.sha256(text.encode()).hexdigest()


class ResidueSet:
    """A class for managing sets of residues.

    Args:
        residue_masses:
            Dictionary of residues mapping to corresponding mass values.
        residue_remapping:
            Dictionary of residues mapping to keys in `residue_masses`.
            This is used for dataset specific residue naming conventions.
            Residue remapping may be many-to-one.
    """

    def __init__(
        self,
        residue_masses: Mapping[str, float],
        residue_remapping: Mapping[str, str] | None = None,
    ) -> None:
        self.residue_masses = residue_masses
        self.residue_remapping = dict(residue_remapping) if residue_remapping else {}

        # Special tokens come first
        self.special_tokens = [
            SpecialTokens.PAD_TOKEN.value,
            SpecialTokens.SOS_TOKEN.value,
            SpecialTokens.EOS_TOKEN.value,
        ]

        self.vocab = self.special_tokens + list(self.residue_masses.keys())

        # Create mappings
        self.residue_to_index = {residue: index for index, residue in enumerate(self.vocab)}
        self.index_to_residue = dict(enumerate(self.vocab))
        # Split on amino acids allowing for modifications eg. AM(ox)Z -> [A, M(ox), Z]
        # Supports brackets or unimod notation
        self.tokenizer_regex = (
            # First capture group: matches standalone modifications
            # These would represent n-terminal modifications:
            # - Anything in square brackets, like [UNIMOD:35], [GLY:123456], [+.98]
            # - Anything in parentheses, e.g. (ox), (-17.02), (+.98), (p)
            # - Raw numeric modifications with optional sign, like +15.99, -17.02, 0.98, .98
            # Square-bracketed mod, e.g. [UNIMOD:123], which may hold bracketed isotope groups,
            # e.g. [Formula:H20C8[13C4]N[15N]O2]
            r"(\[(?:[^\[\]]|\[[^\[\]]*\])+\]"
            r"|\([^)]+\)"  # Parentheses mod, e.g. (+15.99)
            r"|[+-]?\d+(?:\.\d+)?"  # Number with optional +/-, e.g. +15.99, -17.02, 42.02
            r"|[+-]?\.\d+"  # Decimal without leading digit, e.g. .98
            r")|"
            # Second capture group: matches amino acids with optional attached modifications
            # - Starts with a capital letter A-Z (standard amino acid codes)
            # - Optionally followed by any of the above modification formats
            r"([A-Z]"  # Amino acid residue, e.g. A, R, C
            r"(?:\[(?:[^\[\]]|\[[^\[\]]*\])+\]"  # Optional square-bracketed mod
            r"|\([^)]+\)"  # Optional parentheses mod
            r"|[+-]?\d+(?:\.\d+)?"  # Optional numeric mod
            r"|[+-]?\.\d+)?"
            r")"
        )

        self.PAD_INDEX: int = self.residue_to_index[SpecialTokens.PAD_TOKEN.value]
        self.SOS_INDEX: int = self.residue_to_index[SpecialTokens.SOS_TOKEN.value]
        self.EOS_INDEX: int = self.residue_to_index[SpecialTokens.EOS_TOKEN.value]

        # The N-terminal-only tokens are the standalone modifications, see `is_standalone_modification`.

    def update_remapping(self, mapping: Mapping[str, str] | None) -> None:
        """Update the residue remapping for specific datasets.

        Args:
            mapping:
                The mapping from residues specific to a dataset
                to residues in the original `residue_masses`. None adds nothing.
        """
        if mapping:
            self.residue_remapping.update(mapping)

    def remap(self, tokens: list[Token]) -> list[Token]:
        """Replace each token the residue remapping names with the vocabulary token it maps to.

        For example, with the remapping `{"M(+15.99)": "M[UNIMOD:35]"}`, the tokens `["M(+15.99)", "K"]`
        become `["M[UNIMOD:35]", "K"]`. `tokenize` keeps a label's own spelling, so use this before
        comparing a label's tokens with predicted ones by name.

        Args:
            tokens: The residue tokens.

        Returns:
            The tokens, spelled as the vocabulary spells them where the remapping says how.
        """
        return [self.residue_remapping.get(token, token) for token in tokens]

    @property
    def encodable_remapping_keys(self) -> set[str]:
        """The remapping keys whose target is a residue of this set, so a label using them can be encoded.

        A dataset's remapping is shared across residue sets, so some targets may be missing from a smaller one.
        """
        return {key for key, target in self.residue_remapping.items() if target in self.residue_masses}

    def get_mass(self, residue: str) -> float:
        """Get the mass of a residue.

        Args:
            residue:
                The residue whose mass to fetch. This residue
                must be in the residue set or this will raise
                a `KeyError`.

        Returns:
            The mass of the residue in Daltons.
        """
        if self.residue_remapping and residue in self.residue_remapping:
            residue = self.residue_remapping[residue]
        return self.residue_masses[residue]

    def get_sequence_mass(self, sequence: str | list[Token], charge: int | None) -> float:
        """Get the mass of a residue sequence.

        Args:
            sequence:
                The residue sequence whose mass to calculate. A string
                is tokenized first. All residues must be in the residue
                set or this will raise a `KeyError`.
            charge:
                Charge of the sequence, to calculate its m/z instead of its mass.

        Returns:
            The mass of the sequence in Daltons, or its m/z if a charge is given.
        """
        if isinstance(sequence, str):
            sequence = self.tokenize(sequence)
        mass = sum([self.get_mass(residue) for residue in sequence]) + H2O_MASS
        if charge:
            mass = (mass / charge) + PROTON_MASS_AMU
        return float(mass)

    def tokenize(self, sequence: str | list[Token] | None) -> list[Token]:
        """Split a peptide represented as a string into a list of residues.

        The result is canonical for this residue set: a modification that can be spelled either as
        one composite token or as its components (e.g. ``[UNIMOD:5][UNIMOD:385]``) always comes out
        the same way, see `canonicalize_tokens`. Pre-split lists are canonicalized too, so a
        tokenized prediction and a string label compare equal.

        Args:
            sequence: The peptide to be split.

        Returns:
            The sequence of residues forming the peptide.
        """
        if sequence is None:
            return []
        if isinstance(sequence, list):
            return self.canonicalize_tokens(sequence)
        return self.canonicalize_tokens(self._split(sequence))

    def _split(self, sequence: str) -> list[Token]:
        """Split a string on the tokenizer regex, without consulting the vocabulary."""
        return [item for sublist in re.findall(self.tokenizer_regex, sequence) for item in sublist if item]

    @staticmethod
    def is_standalone_modification(residue: Token) -> bool:
        """Whether a token is a modification with no amino acid attached.

        Before the first residue it is N-terminal, after the last residue, C-terminal.
        """
        return bool(residue) and not residue[0].isalpha()

    @classmethod
    def has_misplaced_n_terminal_modification(cls, tokens: list[Token]) -> bool:
        """Whether a modification with no amino acid sits between two residues.

        Such a token can only be an N-terminal modification in the wrong place. One after the last
        residue is a C-terminal modification instead, see `has_c_terminal_modification`.
        """
        seen_residue = False
        modification_after_residue = False
        for token in tokens:
            if cls.is_standalone_modification(token):
                modification_after_residue = seen_residue
            elif token:
                if modification_after_residue:
                    return True
                seen_residue = True
        return False

    @classmethod
    def has_c_terminal_modification(cls, tokens: list[Token]) -> bool:
        """Whether the peptide ends in a modification with no amino acid, i.e. a C-terminal one.

        For example `PEPTIDEK-(+21.981943)` or `PEPTIDEK-[UNIMOD:30]`. Tokenizing drops the hyphen,
        so the token's place after the last residue is what marks it. No vocabulary has C-terminal
        tokens, so such a label can be neither learned nor predicted.
        """
        residues = [i for i, token in enumerate(tokens) if token and not cls.is_standalone_modification(token)]
        return bool(residues) and any(cls.is_standalone_modification(token) for token in tokens[residues[-1] + 1 :])

    def _is_known(self, residue: str) -> bool:
        return residue in self.residue_masses or residue in self.residue_remapping

    @cached_property
    def _standalone_masses(self) -> dict[str, float]:
        return {residue: mass for residue, mass in self.residue_masses.items() if self.is_standalone_modification(residue)}

    @cached_property
    def _composites_by_components(self) -> dict[tuple[str, ...], str]:
        """The vocabulary's composite standalone tokens, keyed by their sorted component tags."""
        composites: dict[tuple[str, ...], str] = {}
        for residue in self._standalone_masses:
            components = self._split(residue)
            if len(components) > 1:
                composites.setdefault(tuple(sorted(components)), residue)
        return composites

    def _ordered_composite(self, tags: list[Token]) -> Token | None:
        """The vocabulary token that spells these tags in this order, if any."""
        composite = "".join(self.residue_remapping.get(tag, tag) for tag in tags)
        return composite if composite in self.residue_masses else None

    def _unordered_composite(self, tags: list[Token]) -> Token | None:
        """The vocabulary token made of these tags in any order, if any."""
        components = [component for tag in tags for component in self._split(self.residue_remapping.get(tag, tag))]
        return self._composites_by_components.get(tuple(sorted(components)))

    @staticmethod
    def _merge_composites(tokens: list[Token], composite_of: Callable[[list[Token]], Token | None]) -> list[Token]:
        """Greedily merge each run of adjacent standalone modifications into the longest composites `composite_of` finds."""
        merged: list[Token] = []
        i = 0
        while i < len(tokens):
            run_end = i
            while run_end < len(tokens) and ResidueSet.is_standalone_modification(tokens[run_end]):
                run_end += 1
            for j in range(run_end, i + 1, -1):
                composite = composite_of(tokens[i:j])
                if composite is not None:
                    merged.append(composite)
                    i = j
                    break
            else:
                merged.append(tokens[i])
                i += 1
        return merged

    @staticmethod
    def _spelled_mass(tag: str) -> tuple[float, float] | None:
        """The mass a mass-delta or formula tag spells out, and the tolerance its precision allows.

        Returns None for any other tag.
        """
        formula = _FORMULA.fullmatch(tag)
        if formula is not None:
            mass, end = 0.0, 0
            for element in _FORMULA_ELEMENT.finditer(formula[1]):
                if element.start() != end:
                    return None
                if element[1] is not None:
                    element_mass = _ISOTOPE_MASSES.get((element[2], int(element[1])))
                    count = element[3]
                else:
                    element_mass = _ELEMENT_MASSES.get(element[4])
                    count = element[5]
                if element_mass is None:
                    return None
                mass += element_mass * int(count or 1)
                end = element.end()
            return (mass, MODIFICATION_MASS_TOLERANCE_DA) if end == len(formula[1].rstrip()) else None
        delta = _MASS_DELTA.fullmatch(tag)
        opening = tag[0] if tag[0] in "[(" else ""
        closing = tag[-1] if tag[-1] in "])" else ""
        if delta is None or _CLOSING_BRACKET.get(opening, "") != closing:
            return None
        decimals = len(delta[1].partition(".")[2])
        return float(delta[1]), max(MODIFICATION_MASS_TOLERANCE_DA, 0.5 * 10**-decimals)

    def _resolve_standalone(self, tag: str) -> list[Token] | None:
        """Resolve one standalone modification tag to vocabulary tokens.

        A known tag resolves to itself. A mass-delta or formula tag resolves to the one standalone
        token of that mass, within the tolerance from `_spelled_mass`. It is never split into
        several tokens: different modifications can share a formula (acetyl + carboxymethyl is
        succinyl), so a sum of masses does not identify them. Returns None when unresolved or
        ambiguous.
        """
        if self._is_known(tag):
            return [tag]
        spelled = self._spelled_mass(tag)
        if spelled is None:
            return None
        mass, tolerance_da = spelled
        matches = [token for token, token_mass in self._standalone_masses.items() if abs(token_mass - mass) < tolerance_da]
        return matches if len(matches) == 1 else None

    def canonicalize_tokens(self, tokens: list[Token]) -> list[Token]:
        """Spell runs of standalone modifications the way this residue set does.

        A composite such as ``[UNIMOD:5][UNIMOD:385]`` (carbamylation + NH3 loss) may be one
        vocabulary token or two, depending on the residue set, and ProForma can also spell it by
        mass (``[+25.979265]``) or formula (``[Formula:H-2C1O1]``). Unknown standalone
        modifications are first resolved to known tokens: a composite name to its known
        components, and a mass or formula to the one token of that mass (see
        `_resolve_standalone`). Any run of adjacent standalone modifications is then greedily
        merged into the longest composite present in the vocabulary. The tags of a ProForma group
        are unordered, so components left over after merging in the vocabulary's order are merged
        in any order, and come out spelled in the vocabulary's order. Residue remapping is applied
        to components before the lookup. Other tokens are returned unchanged.

        Args:
            tokens: The residue tokens.

        Returns:
            The canonical tokens.
        """
        expanded: list[Token] = []
        for token in tokens:
            if self.is_standalone_modification(token) and not self._is_known(token):
                resolved = [self._resolve_standalone(part) for part in self._split(token)]
                if resolved and all(part is not None for part in resolved):
                    expanded.extend(part for parts in resolved for part in parts or [])
                    continue
            expanded.append(token)

        ordered = self._merge_composites(expanded, self._ordered_composite)
        return self._merge_composites(ordered, self._unordered_composite)

    def detokenize(self, sequence: list[Token]) -> str:
        """Joining a list of residues into a string representing the peptide.

        Args:
            sequence:
                The sequence of residues.

        Returns:
            The string representing the peptide.
        """
        return "".join(sequence)

    @overload
    def encode(self, sequence: list[Token], add_eos: bool = ..., *, return_tensor: Literal["pt"], pad_length: int | None = ...) -> Peptide: ...

    @overload
    def encode(self, sequence: list[Token], add_eos: bool = ..., *, return_tensor: Literal["np"], pad_length: int | None = ...) -> np.ndarray: ...

    @overload
    def encode(self, sequence: list[Token], add_eos: bool = ..., return_tensor: None = ..., pad_length: int | None = ...) -> list[int]: ...

    def encode(
        self,
        sequence: list[Token],
        add_eos: bool = False,
        return_tensor: Literal["pt", "np"] | None = None,
        pad_length: int | None = None,
    ) -> list[int] | Peptide | np.ndarray:
        """Map a sequence of residues to their indices and optionally pad them to a fixed length.

        Args:
            sequence:
                The sequence of residues.
            add_eos:
                Add an EOS token when encoding.
                Defaults to `False`.
            return_tensor:
                Return a torch tensor ("pt") or a NumPy array ("np"). Returns a list
                of integers if None.
            pad_length:
                An optional fixed length to pad the encoded sequence to.
                If this is `None`, no padding is done.

        Returns:
            The indices of the residues, as `return_tensor` asks.
        """
        encoded_list = [
            self.residue_to_index[
                # remap the residue if possible
                self.residue_remapping[residue] if residue in self.residue_remapping else residue
            ]
            for residue in sequence
        ]

        if add_eos:
            encoded_list.extend([self.EOS_INDEX])

        if pad_length:
            encoded_list.extend((pad_length - len(encoded_list)) * [self.PAD_INDEX])

        if return_tensor == "pt":
            return torch.tensor(encoded_list, dtype=torch.long)
        elif return_tensor == "np":
            return np.array(encoded_list, dtype=np.int32)
        else:
            return encoded_list

    def decode(self, sequence: Peptide | list[int], reverse: bool = False) -> list[Token]:
        """Map a sequence of indices to the corresponding sequence of residues.

        Args:
            sequence:
                The sequence of residue indices.
            reverse:
                Optionally reverse the decoded sequence.

        Returns:
            The corresponding sequence of residue strings.
        """
        if isinstance(sequence, torch.Tensor):
            sequence = sequence.cpu().numpy()

        residue_sequence = []
        for index in sequence:
            if index == self.EOS_INDEX:
                break
            if index == self.SOS_INDEX or index == self.PAD_INDEX:
                continue
            residue_sequence.append(index)

        if reverse:
            residue_sequence = residue_sequence[::-1]

        return [self.index_to_residue[index] for index in residue_sequence]

    def __len__(self) -> int:
        return len(self.index_to_residue)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ResidueSet):
            return NotImplemented
        return self.vocab == other.vocab

    def __contains__(self, residue: str) -> bool:
        """Check if a residue is in the residue set.

        Args:
            residue: The residue to check.

        Returns:
            True if the residue is in the residue set, False otherwise.
        """
        return residue in self.residue_masses

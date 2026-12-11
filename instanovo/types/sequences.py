"""Type aliases for vocabulary tokens, and for collections of peptides and of their scores.

The metrics accept peptides as sequences of strings or of token lists, and confidences as sequences of floats or NumPy
arrays. These aliases name those unions.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np

# One vocabulary entry: a residue with or without its modification (`M[UNIMOD:35]`), or an
# N-terminal modification on its own (`[UNIMOD:1]`, `[UNIMOD:5][UNIMOD:385]`).
Token: TypeAlias = str

# Peptides as strings or as lists of tokens, one or the other or both in one sequence.
PeptideSequences = Sequence[str | list[Token]]
# Confidence scores, one per peptide.
Confidences = Sequence[float] | np.ndarray

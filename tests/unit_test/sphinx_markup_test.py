"""Docstrings and docs use Markdown, not reStructuredText markup.

The API reference is built by mkdocstrings, which reads docstrings as Markdown. A Sphinx role such
as a `func` or `class` role, or a directive such as a `note` block, is printed literally rather than
turned into a link or a box. Write a plain code span instead, e.g. `read_mzml`.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCANNED = ["instanovo", "tests", "docs", "scripts"]
SUFFIXES = {".py", ".md"}
# Internal working notes, never published.
EXCLUDED = [ROOT / "docs" / "internal"]
# A role (a name such as func or py:class between colons, then a backquote), or a directive line
# (two dots, a name and two colons, e.g. a note block).
MARKUP = re.compile(
    r":(?:py:)?(?:func|class|meth|mod|attr|obj|data|exc|const|ref|doc|term|any):`|^\s*\.\. [a-z][a-z-]*::",
)


def _files() -> list[Path]:
    files = sorted(ROOT.glob("*.md"))
    for directory in SCANNED:
        files += [path for path in sorted((ROOT / directory).rglob("*")) if path.suffix in SUFFIXES and path.is_file()]
    return [path for path in files if not any(path.is_relative_to(excluded) for excluded in EXCLUDED)]


@pytest.mark.parametrize("path", _files(), ids=lambda path: str(path.relative_to(ROOT)))
def test_no_sphinx_markup(path: Path) -> None:
    """No line uses a Sphinx role or directive."""
    hits = [f"{number}: {line.strip()}" for number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1) if MARKUP.search(line)]
    assert not hits, "uses reStructuredText markup, which the Markdown docs print literally, use a code span:\n" + "\n".join(hits)

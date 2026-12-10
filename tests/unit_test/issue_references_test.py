"""The code and docs cite no issue or pull request numbers.

The numbers belong to this repository's tracker. Once the code is published to the public
repository they point at unrelated issues or nowhere, so the reason goes in the text itself.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# .github is scanned too: the publish workflow and the install smoke test are published files.
SCANNED = ["instanovo", "tests", "docs", "scripts", ".github"]
SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".sh", ".cfg", ".txt"}
# Internal working notes and agent instructions, never published.
EXCLUDED = [ROOT / "docs" / "internal", ROOT / "CLAUDE.md"]
# Up to five digits: this tracker's numbers. Other projects' references are written as links.
# A bare number needs three digits, because a two-digit one is as likely to be a commented-out
# setting as a reference, with a word like "see" or "fixes" in front, one digit is enough.
REFERENCE = re.compile(
    r"\(#\d{2,5}\)|(?<![0-9A-Za-z_])#\d{3,5}\b|\b(?:see|issue|issues|PR|PRs|pull request|closes|fixes)\s+#\d{1,5}\b",
    re.IGNORECASE,
)


def _files() -> list[Path]:
    files = [ROOT / name for name in ("pyproject.toml", "Makefile") if (ROOT / name).is_file()]
    files += sorted(ROOT.glob("Dockerfile*"))
    # Root-level prose, CHANGELOG.md above all: an entry naming the pull request it came
    # from is the most natural thing to write and the least useful thing to publish.
    files += sorted(ROOT.glob("*.md"))
    for directory in SCANNED:
        files += [path for path in sorted((ROOT / directory).rglob("*")) if path.suffix in SUFFIXES and path.is_file()]
    return [path for path in files if not any(path.is_relative_to(excluded) for excluded in EXCLUDED)]


@pytest.mark.parametrize("path", _files(), ids=lambda path: str(path.relative_to(ROOT)))
def test_no_issue_or_pull_request_numbers(path: Path) -> None:
    """No line cites an issue or pull request by number."""
    hits = [f"{number}: {line.strip()}" for number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1) if REFERENCE.search(line)]
    assert not hits, "cites an issue or pull request by number, say what it explains instead:\n" + "\n".join(hits)

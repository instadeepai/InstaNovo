"""The documentation's code examples that download data are skipped in the tests.

conftest.py runs every ```python block under docs/ as a test, in CI on every platform. A block that downloads a
dataset fills the runner's disk: `load_dataset("InstaDeepAI/InstaNovo-data", split="train")` fetches the whole
training set. Such a block needs a skip comment just before it, as conftest.py describes:

    <!-- skip: next "downloads the training set from Hugging Face" -->
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
# conftest.py leaves out the generated API reference.
EXCLUDED = DOCS / "API"
DOWNLOAD = re.compile(r"\b(?:load_dataset|hf_hub_download|snapshot_download|urlretrieve)\(|\bhf://")
SKIP = re.compile(r"<!--\s*skip:\s*next\b")
BLOCK = re.compile(r"^```python\s*$\n(.*?)^```\s*$", re.MULTILINE | re.DOTALL)


def unskipped_downloads(text: str) -> list[int]:
    """The line numbers of the ```python blocks that download and run in the tests."""
    found = []
    for block in BLOCK.finditer(text):
        before = [line for line in text[: block.start()].splitlines() if line.strip()]
        skipped = bool(before) and SKIP.search(before[-1]) is not None
        if DOWNLOAD.search(block.group(1)) and not skipped:
            found.append(text.count("\n", 0, block.start()) + 1)
    return found


def _pages() -> list[Path]:
    return [path for path in sorted(DOCS.rglob("*.md")) if not path.is_relative_to(EXCLUDED)]


@pytest.mark.parametrize("path", _pages(), ids=lambda path: str(path.relative_to(ROOT)))
def test_documentation_downloads_are_skipped(path: Path) -> None:
    """Every code block that downloads data is skipped."""
    lines = unskipped_downloads(path.read_text())
    assert not lines, f"code blocks starting at lines {lines} download data, put a skip comment before each"


def test_a_download_is_caught_unless_skipped() -> None:
    """A skip comment just before the block exempts it, a block without one is reported."""
    text = (
        "Intro\n\n"
        "```python\nfrom datasets import load_dataset\nload_dataset('a')\n```\n\n"
        '<!-- skip: next "downloads" -->\n```python\nhf_hub_download("a", "b")\n```\n\n'
        "```python\nprint(1)\n```\n"
    )
    assert unskipped_downloads(text) == [3]

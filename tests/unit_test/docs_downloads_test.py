"""The code examples that download data are skipped in the tests, and none downloads the training split.

conftest.py runs every ```python block under docs/ as a test, in CI on every platform. A block that downloads data
needs a skip comment just before it, as conftest.py describes:

    <!-- skip: next "reads from Hugging Face" -->

The training split of `InstaDeepAI/InstaNovo-data` is about 280 GB. An example that a reader copies, or a notebook
they run, must not start that download by accident, so every `load_dataset` of it that would read the training
split passes `streaming=True`.
"""

from __future__ import annotations

import json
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
    lines = unskipped_downloads(path.read_text(encoding="utf-8"))
    assert not lines, f"code blocks starting at lines {lines} download data, put a skip comment before each"


# Where readers copy code from: the documentation, the notebooks, the README and the Hugging Face dataset card.
EXAMPLES = ["docs/**/*.md", "notebooks/*.ipynb", "README.md", "scripts/data_pipeline/instanovo_data_card_*.md"]
# A load of InstaNovo-data, by name or through the dataset card's REPO variable.
LOAD = re.compile(r"\bload_dataset\(\s*(?:REPO\b|[\"']InstaDeepAI/InstaNovo-data[\"'])")
# A config other than the training split's: validation, test or peptide_registry.
SMALL_CONFIG = re.compile(r"""^\s*(?:REPO|[\"']InstaDeepAI/InstaNovo-data[\"'])\s*,\s*[\"'](?:validation|test|peptide_registry)[\"']""")


def _call(text: str, start: int) -> str:
    """The text of the call whose opening parenthesis is at ``start``, up to its closing parenthesis."""
    depth = 0
    for end in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[end], 0)
        if depth == 0:
            return text[start + 1 : end]
    return text[start + 1 :]


def training_split_downloads(text: str) -> list[str]:
    """The ``load_dataset`` calls of InstaNovo-data that would download the training split."""
    found = []
    for match in LOAD.finditer(text):
        arguments = _call(text, match.end() - len(match.group(0)) + len("load_dataset"))
        if SMALL_CONFIG.match(arguments) or re.search(r"\bstreaming\s*=\s*True\b", arguments):
            continue
        found.append(" ".join(f"load_dataset({arguments})".split()))
    return found


def _example_code(path: Path) -> str:
    """The code a reader can copy: a notebook's code cells, or a Markdown page's ```python blocks."""
    if path.suffix == ".ipynb":
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        return "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    return "\n".join(block.group(1) for block in BLOCK.finditer(path.read_text(encoding="utf-8")))


def _examples() -> list[Path]:
    return sorted({path for pattern in EXAMPLES for path in ROOT.glob(pattern) if not path.is_relative_to(EXCLUDED)})


@pytest.mark.parametrize("path", _examples(), ids=lambda path: str(path.relative_to(ROOT)))
def test_the_training_split_is_streamed(path: Path) -> None:
    """No example downloads the 280 GB training split, it reads it with ``streaming=True``."""
    calls = training_split_downloads(_example_code(path))
    assert not calls, "these download the whole training split, pass streaming=True: " + "; ".join(calls)


def test_a_training_split_load_is_caught_unless_streamed() -> None:
    """A load of the training split without streaming is reported, a streamed one and the small configs are not."""
    text = (
        'load_dataset("InstaDeepAI/InstaNovo-data", split="train", revision="v")\n'
        'load_dataset("InstaDeepAI/InstaNovo-data", split="train", streaming=True)\n'
        'load_dataset(REPO, "test", split="test")\n'
        "load_dataset(REPO, 'uncleaned',\n    split='train')\n"
        'load_dataset("parquet", data_files="a.parquet")\n'
    )
    assert training_split_downloads(text) == [
        'load_dataset("InstaDeepAI/InstaNovo-data", split="train", revision="v")',
        "load_dataset(REPO, 'uncleaned', split='train')",
    ]


def test_a_download_is_caught_unless_skipped() -> None:
    """A skip comment just before the block exempts it, a block without one is reported."""
    text = (
        "Intro\n\n"
        "```python\nfrom datasets import load_dataset\nload_dataset('a')\n```\n\n"
        '<!-- skip: next "downloads" -->\n```python\nhf_hub_download("a", "b")\n```\n\n'
        "```python\nprint(1)\n```\n"
    )
    assert unskipped_downloads(text) == [3]

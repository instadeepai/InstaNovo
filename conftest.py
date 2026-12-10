"""Run the Python code examples in the documentation as tests.

Each Markdown page under docs/ is collected as a test module. Its ```python blocks run in order and share
their variables, as they would for a reader working through the page. A page runs in a fresh temporary
directory holding the example files the pages refer to: `data.mgf` and `experiment/run_1.mzml`.

A block that cannot run here, such as one that shows an error or needs a model download, is excluded with
an HTML comment just before it. The rendered page does not show the comment:

    <!-- skip: next "the reason" -->

This module must not import instanovo: tests/conftest.py installs the runtime type checks, which only apply
to modules imported after it.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sybil import Sybil
from sybil.parsers.markdown import PythonCodeBlockParser, SkipParser

EXAMPLE_DATA = Path(__file__).parent / "tests" / "instanovo_test_resources" / "example_data"


@pytest.fixture(scope="module")
def docs_workdir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Run a documentation page in a temporary directory holding the example files it refers to."""
    workdir = tmp_path_factory.mktemp("docs")
    shutil.copy(EXAMPLE_DATA / "test_sample.mgf", workdir / "data.mgf")
    (workdir / "experiment").mkdir()
    shutil.copy(EXAMPLE_DATA / "example.mzML", workdir / "experiment" / "run_1.mzml")
    previous = Path.cwd()
    os.chdir(workdir)
    try:
        yield workdir
    finally:
        os.chdir(previous)


_collect_page = Sybil(
    parsers=[PythonCodeBlockParser(), SkipParser()],
    path="docs",
    patterns=["*.md"],
    excludes=["API/*"],
    fixtures=["docs_workdir"],
).pytest()


def pytest_collect_file(file_path: Path, parent: Any) -> Any:
    """Collect a documentation page, keeping its blocks in order under --random-order."""
    page = _collect_page(file_path, parent)
    if page is not None:
        page.add_marker(pytest.mark.random_order(disabled=True))
    return page

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet

from instanovo import __version__

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
# The tutorials install InstaNovo with the PyTorch build they detect, e.g. "instanovo[{build}]>=1.3.0".
INSTANOVO = re.compile(r'"instanovo\[\{build\}\]>=([^"]+)"')
TORCH = re.compile(r'"torch([<>=!~][^"]*)"')
# The install cells stop on a Python outside these bounds, and name the bounds in their error.
PYTHON_CHECK = re.compile(r"\(3, (\d+)\) <= sys\.version_info\[:2\] <= \(3, (\d+)\)")
PYTHON_MESSAGE = re.compile(r"needs Python 3\.(\d+) to 3\.(\d+)")
# The install cells skip the install for an InstaNovo at least this release.
SKIP_FROM = re.compile(r'Version\(version\("instanovo"\)\) < Version\("([^"]+)"\)')
# A line that installs packages: a shell `pip install`, or a call of the tutorials' `pip_install` helper.
INSTALLS = re.compile(r"pip install|pip_install\(")


def _install_cells(path: Path) -> list[str]:
    """The sources of a notebook's code cells that install packages."""
    notebook = json.loads(path.read_text())
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    return [source for source in sources if INSTALLS.search(source)]


def _install_lines(path: Path) -> list[str]:
    """The lines of a notebook's code cells that install packages."""
    return [line for source in _install_cells(path) for line in source.splitlines() if INSTALLS.search(line)]


def _torch_range() -> str:
    """The PyTorch range of the build extras, which all declare the same one."""
    with open(ROOT / "pyproject.toml", "rb") as f:
        extras = tomllib.load(f)["project"]["optional-dependencies"]
    ranges = {spec.removeprefix("torch") for extra in ("cpu", "cu126", "cu130") for spec in extras[extra] if spec.startswith("torch")}
    assert len(ranges) == 1, f"the build extras declare different torch ranges: {ranges}"
    return ranges.pop()


def _python_bounds() -> tuple[str, str]:
    """The oldest and newest Python 3 minor versions that requires-python in pyproject.toml allows."""
    with open(ROOT / "pyproject.toml", "rb") as f:
        specifier = SpecifierSet(tomllib.load(f)["project"]["requires-python"])
    minors = [str(minor) for minor in range(100) if f"3.{minor}" in specifier]
    return minors[0], minors[-1]


# The release announcement installs plotting packages but not InstaNovo, so it isn't one of these.
INSTALLING = [path for path in NOTEBOOKS if any("instanovo" in line for line in _install_lines(path))]


def test_the_tutorials_install_instanovo() -> None:
    """The notebooks found to install InstaNovo include the two tutorials, so the checks below run on them."""
    assert {path.name for path in INSTALLING} >= {"getting_started_with_instanovo.ipynb", "introducing_instanovo-p.ipynb"}


@pytest.mark.parametrize("path", INSTALLING, ids=[path.stem for path in INSTALLING])
def test_notebook_installs_this_release(path: Path) -> None:
    """Every install of InstaNovo asks for at least the release this source tree is."""
    lines = [line for line in _install_lines(path) if "instanovo" in line]
    for line in lines:
        match = INSTANOVO.search(line)
        assert match, f"{path.name}: no {INSTANOVO.pattern} in {line.strip()!r}"
        assert match.group(1) == __version__, f"{path.name} installs instanovo>={match.group(1)}, this release is {__version__}"


@pytest.mark.parametrize("path", INSTALLING, ids=[path.stem for path in INSTALLING])
def test_notebook_installs_the_declared_torch(path: Path) -> None:
    """Every install of PyTorch asks for the range the build extras in pyproject.toml declare."""
    expected = _torch_range()
    found = [spec for line in _install_lines(path) for spec in TORCH.findall(line)]
    assert found, f"{path.name} installs no torch"
    for spec in found:
        assert spec == expected, f"{path.name} installs torch{spec}, pyproject.toml declares torch{expected}"


@pytest.mark.parametrize("path", INSTALLING, ids=[path.stem for path in INSTALLING])
def test_notebook_stops_on_unsupported_python(path: Path) -> None:
    """Every install cell stops on the Python versions requires-python excludes, and its error names the supported ones."""
    expected = _python_bounds()
    for source in _install_cells(path):
        for pattern in (PYTHON_CHECK, PYTHON_MESSAGE):
            match = pattern.search(source)
            assert match, f"{path.name}: an install cell has no {pattern.pattern}"
            found = match.groups()
            assert found == expected, f"{path.name} allows Python 3.{found[0]} to 3.{found[1]}, pyproject.toml 3.{expected[0]} to 3.{expected[1]}"


@pytest.mark.parametrize("path", INSTALLING, ids=[path.stem for path in INSTALLING])
def test_notebook_skips_install_only_for_this_release(path: Path) -> None:
    """Every install cell installs unless the kernel has at least the release this source tree is."""
    for source in _install_cells(path):
        match = SKIP_FROM.search(source)
        assert match, f"{path.name}: an install cell has no {SKIP_FROM.pattern}"
        assert match.group(1) == __version__, f"{path.name} skips the install from instanovo {match.group(1)}, this release is {__version__}"

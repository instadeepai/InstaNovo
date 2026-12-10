import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from dependency_pyproject import dependency_sections  # noqa: E402


def test_keeps_what_decides_the_install_and_drops_tool_settings() -> None:
    """The real pyproject keeps project, groups, build and uv/setuptools tables, and loses the rest."""
    full = tomllib.loads((ROOT / "pyproject.toml").read_text())
    stripped = tomllib.loads(dependency_sections((ROOT / "pyproject.toml").read_text()))

    for key in ("project", "dependency-groups", "build-system"):
        assert stripped.get(key) == full.get(key), key
    assert stripped["tool"]["uv"] == full["tool"]["uv"]
    assert stripped["tool"].get("setuptools") == full["tool"].get("setuptools")
    assert set(stripped["tool"]) <= {"uv", "setuptools"}


def test_editing_a_tool_setting_leaves_the_output_unchanged() -> None:
    """A changed linter setting gives the same output, so the dependency layer stays cached."""
    text = (ROOT / "pyproject.toml").read_text()
    edited = text.replace("[tool.codespell]\n", "[tool.codespell]\nextra-key = 1\n", 1)
    assert edited != text
    assert dependency_sections(edited) == dependency_sections(text)


def test_similar_tool_names_are_dropped() -> None:
    """Only uv and setuptools tables survive, not tables whose names merely start the same way."""
    text = "[project]\nname='x'\n[tool.uvicorn]\na=1\n[tool.uv]\nb=2\n[[tool.uv.index]]\nc=3\n[tool.setuptools-scm]\nd=4\n"
    assert tomllib.loads(dependency_sections(text)) == {"project": {"name": "x"}, "tool": {"uv": {"b": 2, "index": [{"c": 3}]}}}

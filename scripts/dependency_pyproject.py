"""Write pyproject.toml without the sections that do not decide what gets installed.

`Dockerfile.ci` installs the dependencies in a layer keyed on `uv.lock` and the output of this
script, so editing linter, type-checker, test or coverage settings does not rebuild that layer.
Everything outside `[tool.*]`, and the `[tool.uv*]` and `[tool.setuptools*]` sections, is kept.

Usage: python scripts/dependency_pyproject.py <pyproject.toml> <output>
"""

import re
import sys

# A `[tool.x]` or `[[tool.x]]` table header for a tool other than uv or setuptools.
_DROPPED_TABLE = re.compile(r"^\[\[?tool\.(?!(?:uv|setuptools)(?:[.\]]))")


def dependency_sections(text: str) -> str:
    """Return `text` without the tool tables that do not affect installation.

    Args:
        text: The contents of a pyproject.toml.

    Returns:
        The same contents, with each dropped table removed up to the next table header.
    """
    kept: list[str] = []
    keep = True
    for line in text.splitlines(keepends=True):
        if line.startswith("["):
            keep = not _DROPPED_TABLE.match(line)
        if keep:
            kept.append(line)
    return "".join(kept)


if __name__ == "__main__":
    source, target = sys.argv[1], sys.argv[2]
    with open(source) as f:
        stripped = dependency_sections(f.read())
    with open(target, "w") as f:
        f.write(stripped)

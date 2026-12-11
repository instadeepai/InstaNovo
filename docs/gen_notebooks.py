"""Add the tutorial notebooks in `notebooks/` to the documentation site.

The mkdocs-gen-files plugin runs this script while the site builds. The notebooks are kept only in
`notebooks/`, where CI runs them and the Colab links point. The site renders them from there, so the
tutorials on the site are always the ones CI tested.

A renamed notebook keeps its old address, see `gen_redirects.py`.
"""

from __future__ import annotations

from pathlib import Path

import mkdocs_gen_files

NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"

for notebook in sorted(NOTEBOOK_DIR.glob("*.ipynb")):
    page = f"notebooks/{notebook.name}"
    with mkdocs_gen_files.open(page, "wb") as file:
        file.write(notebook.read_bytes())
    mkdocs_gen_files.set_edit_path(page, Path("..") / "notebooks" / notebook.name)

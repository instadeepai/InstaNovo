"""Guard: fetching the peptide registry must not download the whole dataset repo.

``load_peptide_registry`` in ``scripts/splitting/split_labelled_data.py`` reads one
file, ``peptide_registry.parquet``, from the Hugging Face dataset repo, which also holds
the ~1 TB corpus. ``snapshot_download`` would fetch all of it.

These tests are static: they parse the source rather than importing it, so they need no
network, no token and no Hugging Face state.
"""

from __future__ import annotations

import ast
from pathlib import Path

MODULE = Path(__file__).resolve().parents[3] / "scripts" / "splitting" / "split_labelled_data.py"


def _tree() -> ast.Module:
    return ast.parse(MODULE.read_text())


def _called_names(tree: ast.Module) -> set[str]:
    """Every function name called anywhere in the module."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                names.add(fn.id)
            elif isinstance(fn, ast.Attribute):
                names.add(fn.attr)
    return names


def test_module_exists() -> None:
    """Fail loudly if the module moves, rather than silently passing."""
    assert MODULE.is_file(), f"expected {MODULE} to exist"


def test_snapshot_download_is_not_imported() -> None:
    """The whole-repo downloader should not even be in scope."""
    imported: set[str] = set()
    for node in ast.walk(_tree()):
        if isinstance(node, ast.ImportFrom):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    assert "snapshot_download" not in imported, (
        "snapshot_download downloads the entire dataset repo. Use hf_hub_download with filename=REGISTRY_FILENAME to fetch only the registry."
    )


def test_snapshot_download_is_not_called() -> None:
    """Also catches a call through the module, such as huggingface_hub.snapshot_download()."""
    assert "snapshot_download" not in _called_names(_tree())


def test_registry_is_fetched_with_hf_hub_download() -> None:
    """The single-file downloader is used, and told which single file."""
    tree = _tree()
    assert "hf_hub_download" in _called_names(tree)

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "hf_hub_download":
            kwargs = {kw.arg for kw in node.keywords}
            assert "filename" in kwargs, "hf_hub_download without filename= does not restrict what is fetched"
            filename = next(kw.value for kw in node.keywords if kw.arg == "filename")
            # Must be the module constant, not a literal that can drift from it.
            assert isinstance(filename, ast.Name), "filename= should be the REGISTRY_FILENAME constant, not an expression"
            assert filename.id == "REGISTRY_FILENAME", "pass filename=REGISTRY_FILENAME so the constant stays the single source"
            return
    raise AssertionError("no direct hf_hub_download(...) call found")

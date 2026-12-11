"""Importing instanovo registers its Polars extension types, without importing torch.

Registration is process-wide, so each check runs in a fresh interpreter.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

WRITE = """
import sys
import polars as pl
from instanovo.types import RetentionTime
pl.DataFrame({"retention_time": [1.5]}).with_columns(pl.col("retention_time").ext.to(RetentionTime())).write_parquet(sys.argv[1])
"""

READ = """
import sys
import warnings
warnings.simplefilter("error")
import instanovo  # noqa: F401
import polars as pl
print(pl.read_parquet(sys.argv[1]).schema["retention_time"])
"""


def _run(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, check=False)


@pytest.fixture
def written(tmp_path: Path) -> Path:
    """A Parquet file whose retention_time column carries the instanovo.retention_time extension type."""
    path = tmp_path / "with_extension_type.parquet"
    result = _run(WRITE, str(path))
    assert result.returncode == 0, result.stderr
    return path


def test_import_instanovo_registers_extension_types(written: Path) -> None:
    """After `import instanovo`, the column reads back as its extension type, with no unregistered-type warning."""
    result = _run(READ, str(written))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "RetentionTime"


def test_import_instanovo_does_not_import_torch() -> None:
    """Registering the types must not pull in the tensor type aliases, which import torch."""
    result = _run("import sys, instanovo; print('torch' in sys.modules)")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_tensor_type_aliases_still_import() -> None:
    """The tensor aliases load on first use from instanovo.types."""
    result = _run("from instanovo.types import Peptide, Spectrum; print(Spectrum is not None and Peptide is not None)")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True"

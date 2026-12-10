"""Provenance parameters, logged once per run so a result can be traced to what produced it.

The parameters cover the checkpoints a run loads, the model, the environment, the rows the data
checks drop, and the state of the code. ``docs/how-to/experiment_tracking.md`` lists them.
"""

from __future__ import annotations

import hashlib
import os
import weakref
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from instanovo.__init__ import console
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.git_utils import is_git_tree_dirty
from instanovo.utils.residues import ResidueSet, residue_set_fingerprint

if TYPE_CHECKING:
    from accelerate import Accelerator

    from instanovo.common.tracking import MLFlowTracker

logger = ColorLog(console, __name__).logger

# The longest parameter value every supported MLflow server accepts.
PARAM_VALUE_MAX_LENGTH = 500
# Bytes read at a time when hashing a file.
HASH_CHUNK_SIZE = 8 * 1024 * 1024

# The data checks that drop rows, in the order they run.
C_TERMINAL_MODIFICATION = "c_terminal_modification"
AMBIGUOUS_RESIDUE = "ambiguous_residue"
UNSUPPORTED_RESIDUE = "unsupported_residue"
MISPLACED_N_TERMINAL_MODIFICATION = "misplaced_n_terminal_modification"
CHARGE_OUT_OF_RANGE = "charge_out_of_range"

# The provenance parameters each tracker has been given, so none is logged twice.
_logged: weakref.WeakKeyDictionary[Any, dict[str, str]] = weakref.WeakKeyDictionary()


def log_provenance(tracker: MLFlowTracker, params: Mapping[str, Any]) -> None:
    """Log provenance parameters, skipping any this tracker already has.

    MLflow parameters are immutable, so a key already logged with another value keeps its first
    value, and the new one is reported as a warning instead of failing the run.
    """
    logged = _logged.setdefault(tracker, {})
    new: dict[str, str] = {}
    for key, value in params.items():
        text = str(value)[:PARAM_VALUE_MAX_LENGTH]
        if key in logged:
            if logged[key] != text:
                logger.warning(f"MLflow parameter {key} is already {logged[key]!r}, so {text!r} is not logged.")
            continue
        new[key] = text
    if new:
        tracker.log_params(new)
        logged.update(new)


@cache
def _sha256(path: str, size: int, modified_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    """SHA-256 of a file, read in chunks, each file is hashed once per process.

    A directory, such as a legacy InstaNovo+ checkpoint, is hashed as the SHA-256 of a line per
    file, holding its path relative to the directory and its SHA-256, in path order.
    """
    resolved = Path(path).resolve()
    if resolved.is_dir():
        files = sorted(p for p in resolved.rglob("*") if p.is_file())
        lines = "".join(f"{p.relative_to(resolved).as_posix()} {file_sha256(p)}\n" for p in files)
        return hashlib.sha256(lines.encode()).hexdigest()
    stat = resolved.stat()
    return _sha256(str(resolved), stat.st_size, stat.st_mtime_ns)


def checkpoint_params(role: str, path: str | os.PathLike[str], residue_masses: Mapping[str, float], model_id: str | None = None) -> dict[str, str]:
    """Parameters identifying a loaded checkpoint.

    Args:
        role: What the checkpoint is for, such as ``transformer``, it names the parameters.
        path: The local checkpoint file.
        residue_masses: The residue set the checkpoint embeds, in checkpoint order.
        model_id: The checkpoint's ID in ``models.json``, when it was loaded by ID.

    Returns:
        The parameters, named ``checkpoint.<role>.<field>``.
    """
    params = {
        f"checkpoint.{role}.sha256": file_sha256(path),
        f"checkpoint.{role}.residue_set_sha256": residue_set_fingerprint(residue_masses),
    }
    if model_id is not None:
        params[f"checkpoint.{role}.model_id"] = model_id
    return params


def model_params(model: nn.Module, residue_set: ResidueSet) -> dict[str, str]:
    """Parameter count, vocabulary size and residue-set fingerprint of the model a run uses."""
    return {
        "model.num_parameters": str(sum(p.numel() for p in model.parameters())),
        "model.vocab_size": str(len(residue_set)),
        "model.residue_set_sha256": residue_set_fingerprint(residue_set.residue_masses),
    }


def environment_params(accelerator: Accelerator) -> dict[str, str]:
    """GPUs, library versions, process count and mixed-precision mode."""
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_types = sorted({torch.cuda.get_device_name(i) for i in range(gpu_count)})
    return {
        "env.gpu_type": ", ".join(gpu_types) if gpu_types else "none",
        "env.gpu_count": str(gpu_count),
        "env.torch_version": torch.__version__,
        "env.cuda_version": torch.version.cuda or "none",
        "env.num_processes": str(accelerator.num_processes),
        "env.mixed_precision": str(accelerator.mixed_precision),
    }


def code_params() -> dict[str, str]:
    """Whether the working tree has uncommitted changes, when the code runs from a Git checkout."""
    dirty = is_git_tree_dirty()
    return {} if dirty is None else {"git.dirty": str(dirty).lower()}


class DataCheckCounts:
    """The rows read for each split, and the rows each data check drops from it."""

    def __init__(self) -> None:
        self._params: dict[str, str] = {}

    def read(self, split: str, rows: int) -> None:
        """Record the rows read for `split`."""
        self._params[f"data.{split}.rows_read"] = str(rows)

    def dropped(self, split: str, check: str, rows: int) -> None:
        """Record the rows `check` drops from `split`."""
        self._params[f"data.{split}.dropped.{check}"] = str(rows)

    def mismatched_precursor_mass(self, split: str, rows: int) -> None:
        """Record the rows of `split` whose label does not match the precursor mass."""
        self._params[f"data.{split}.precursor_mass_mismatches"] = str(rows)

    def params(self) -> dict[str, str]:
        """The counts as MLflow parameters."""
        return dict(self._params)

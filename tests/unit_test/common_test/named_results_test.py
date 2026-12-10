"""Results with several values of one kind are named: they can't be unpacked, built or changed by position."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from datasets import Dataset

from instanovo.common import LoadedDatasets, Predictions, TrainValid
from instanovo.utils.data_handler import AnnotationCounts
from instanovo.utils.peptide_registry import RegistryFile, RegistryOverlap

NAMED = [
    TrainValid(train="t", valid="v"),
    LoadedDatasets(train=Dataset.from_dict({"x": [1, 2]}), valid=Dataset.from_dict({"x": [3]}), train_rows=2, valid_rows=1),
    Predictions(predictions=["PEPK"], targets=["PEPR"], log_probabilities=[-0.1]),
    AnnotationCounts(missing=0, rows=3),
]


@pytest.mark.parametrize("result", NAMED, ids=lambda r: type(r).__name__)
def test_results_cannot_be_unpacked(result: Any) -> None:
    """Unpacking by position fails, so callers read the fields by name."""
    with pytest.raises(TypeError):
        _first, *_rest = result


@pytest.mark.parametrize("result", NAMED, ids=lambda r: type(r).__name__)
def test_results_are_keyword_only_and_frozen(result: Any) -> None:
    """Fields are given by name and can't be reassigned."""
    values = [getattr(result, f.name) for f in dataclasses.fields(result)]
    with pytest.raises(TypeError):
        type(result)(*values)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(result, dataclasses.fields(result)[0].name, None)


def test_registry_results_are_frozen() -> None:
    """The registry's results are values: nothing changes them after they are made."""
    registry = RegistryFile(path="registry.parquet", sha256="0" * 64)
    overlap = RegistryOverlap(num_peptides=2, num_registered=1, held_out=[], unregistered_examples=["PEPK"])
    with pytest.raises(dataclasses.FrozenInstanceError):
        registry.path = "other.parquet"  # ty: ignore[invalid-assignment]
    with pytest.raises(dataclasses.FrozenInstanceError):
        overlap.num_registered = 2  # ty: ignore[invalid-assignment]

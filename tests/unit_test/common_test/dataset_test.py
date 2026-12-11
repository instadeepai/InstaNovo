"""Tests for the picklable dataset row filters, which DataLoader workers started with forkserver need."""

from __future__ import annotations

import pickle

import pytest
from datasets import Dataset

from instanovo.common.dataset import ChargeRangeFilter, ExcludedSequencesFilter, SupportedResiduesFilter
from instanovo.constants import ANNOTATED_COLUMN
from instanovo.types import PrecursorCharge
from instanovo.utils.residues import ResidueSet
from tests.residue_masses import residue_masses


@pytest.fixture
def residue_set() -> ResidueSet:
    """A minimal residue set covering only the residues A and G."""
    return ResidueSet(residue_masses=residue_masses("A", "G"))


def test_charge_range_filter_keeps_valid_and_drops_invalid() -> None:
    """Keep charges in (0, max_charge] and drop zero, negative and above-max ones."""
    keep = ChargeRangeFilter(max_charge=3)
    assert keep({PrecursorCharge.COLUMN_NAME: 1})
    assert keep({PrecursorCharge.COLUMN_NAME: 3})  # boundary kept
    assert not keep({PrecursorCharge.COLUMN_NAME: 0})
    assert not keep({PrecursorCharge.COLUMN_NAME: -2})
    assert not keep({PrecursorCharge.COLUMN_NAME: 4})  # above max dropped


def test_supported_residues_filter_keeps_supported_and_drops_unsupported(residue_set: ResidueSet) -> None:
    """Keep rows whose residues are all in the residue set, drop the rest."""
    keep = SupportedResiduesFilter(residue_set, supported_residues=set(residue_set.vocab))
    assert keep({ANNOTATED_COLUMN: "AGA"})
    assert not keep({ANNOTATED_COLUMN: "AGC"})  # 'C' is unsupported -> drop


def test_excluded_sequences_filter_drops_only_the_excluded() -> None:
    """Keep rows whose sequence is not excluded."""
    keep = ExcludedSequencesFilter({"PEPK-(+21.981943)"})
    assert keep({ANNOTATED_COLUMN: "PEPK"})
    assert not keep({ANNOTATED_COLUMN: "PEPK-(+21.981943)"})


def test_filters_are_picklable_and_behave_identically(residue_set: ResidueSet) -> None:
    """Every filter survives a pickle round-trip and keeps its behavior."""
    charge = pickle.loads(pickle.dumps(ChargeRangeFilter(max_charge=2)))
    assert charge({PrecursorCharge.COLUMN_NAME: 2})
    assert not charge({PrecursorCharge.COLUMN_NAME: 3})

    residues = pickle.loads(pickle.dumps(SupportedResiduesFilter(residue_set, set(residue_set.vocab))))
    assert residues({ANNOTATED_COLUMN: "A"})
    assert not residues({ANNOTATED_COLUMN: "C"})

    excluded = pickle.loads(pickle.dumps(ExcludedSequencesFilter({"C"})))
    assert excluded({ANNOTATED_COLUMN: "A"})
    assert not excluded({ANNOTATED_COLUMN: "C"})


def test_filtered_iterable_dataset_is_picklable(residue_set: ResidueSet) -> None:
    """A filtered IterableDataset pickles, as forkserver DataLoader workers require."""

    def gen() -> object:
        yield {ANNOTATED_COLUMN: "AGA", PrecursorCharge.COLUMN_NAME: 2}

    dataset = Dataset.from_generator(gen).to_iterable_dataset()
    dataset = dataset.filter(SupportedResiduesFilter(residue_set, set(residue_set.vocab)))
    dataset = dataset.filter(ChargeRangeFilter(max_charge=10))

    restored = pickle.loads(pickle.dumps(dataset))
    assert list(restored) == [{ANNOTATED_COLUMN: "AGA", PrecursorCharge.COLUMN_NAME: 2}]

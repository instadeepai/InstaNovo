from __future__ import annotations

import re
from abc import ABCMeta, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import torch
from datasets import Dataset
from torch import nn

from instanovo.constants import ANNOTATED_COLUMN
from instanovo.types import PrecursorCharge
from instanovo.types.batch import Batch

if TYPE_CHECKING:
    from instanovo.utils.residues import ResidueSet


class SupportedResiduesFilter:
    """Keep rows whose residues are all supported.

    A class rather than a lambda, so that a filtered dataset can be pickled to DataLoader workers
    started with `forkserver`, the default on Linux from Python 3.14.
    """

    def __init__(self, residue_set: ResidueSet, supported_residues: set[str]) -> None:
        self.residue_set = residue_set
        self.supported_residues = supported_residues

    def __call__(self, row: dict[str, Any]) -> bool:
        """Return True if every residue in the row's sequence is supported."""
        return all(residue in self.supported_residues for residue in set(self.residue_set.tokenize(row[ANNOTATED_COLUMN])))


class ExcludedSequencesFilter:
    """Keep rows whose sequence is not in `excluded`. Picklable, like `SupportedResiduesFilter`."""

    def __init__(self, excluded: set[str]) -> None:
        self.excluded = excluded

    def __call__(self, row: dict[str, Any]) -> bool:
        """Return True if the row's sequence is not excluded."""
        return row[ANNOTATED_COLUMN] not in self.excluded


class ChargeRangeFilter:
    """Keep rows with a precursor charge in `(0, max_charge]`. Picklable, like `SupportedResiduesFilter`."""

    def __init__(self, max_charge: int) -> None:
        self.max_charge = max_charge

    def __call__(self, row: dict[str, Any]) -> bool:
        """Return True if the row has a precursor charge in (0, max_charge]."""
        charge = row[PrecursorCharge.COLUMN_NAME]
        return charge is not None and 0 < charge <= self.max_charge


class DataProcessor(metaclass=ABCMeta):
    """Data processor abstract class.

    This class is used to process the data before it is used in the model.
    It is designed to be used with the `Dataset` class from the HuggingFace `datasets` library.

    It includes two main methods:
    - `process_row`: Processes a row of data.
    - `collate_fn`: Collates a batch of data. To be passed to the `DataLoader` class.

    Additionally, it includes a way to pass metadata columns that will be kept after processing a dataset.
    These metadata columns will also bypass the `collate_fn`.
    """

    @property
    def metadata_columns(self) -> set[str]:
        """Get the metadata columns.

        These columns are kept after processing a dataset.

        Returns:
            The metadata columns.
        """
        return self._metadata_columns

    def __init__(self, metadata_columns: list[str] | set[str] | None = None):
        """Initialize the data processor.

        Args:
            metadata_columns: The metadata columns to add to the expected columns.
        """
        self._metadata_columns: set[str] = set(metadata_columns or [])

    @abstractmethod
    def _get_expected_columns(self) -> list[str]:
        """Get the expected columns.

        These are the columns that will be returned by the `process_row` method.

        Returns:
            The expected columns.
        """
        ...

    @abstractmethod
    def process_row(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """Process a single row of data.

        Args:
            row: The row of data to process.

        Returns:
            The processed row with resulting columns.
        """
        ...

    @abstractmethod
    def _collate_batch(self, batch: list[dict[str, Any]]) -> Batch:
        """Logic for collating a batch.

        Args:
            batch: The batch to collate.

        Returns:
            The collated batch.
        """
        ...

    def process_dataset(self, dataset: Dataset, return_format: str | None = "torch") -> Dataset:
        """Process a dataset by mapping the `process_row` method.

        The resulting dataset has the columns expected by the `collate_fn` method.

        Args:
            dataset: The dataset to process.
            return_format: The format to return the dataset in.
                Default is "torch".

        Returns:
            The processed dataset.
        """
        dataset = dataset.map(self.process_row)
        dataset.set_format(type=return_format, columns=self.get_expected_columns())
        return dataset

    def collate_fn(self, batch: list[dict[str, Any]]) -> Batch:
        """Collate a batch.

        Metadata columns are added after collation.

        Args:
            batch: The batch to collate.

        Returns:
            The collated batch with metadata.
        """
        return_batch = self._collate_batch(batch)

        # Add metadata. Its columns are named at runtime, so the batch is written as a plain dict.
        columns = cast(dict[str, Any], return_batch)
        for col in self.metadata_columns:
            if col in columns:
                continue
            columns[col] = [row[col] if col in row else None for row in batch]

        return return_batch

    def get_expected_columns(self) -> list[str]:
        """Get the expected columns to be kept in the dataset after processing.

        These columns are expected by the `collate_fn` method and include
        both data and metadata columns.

        Returns:
            The expected columns.
        """
        return self._get_expected_columns() + list(self.metadata_columns)

    def add_metadata_columns(self, columns: list[str] | set[str]) -> None:
        """Add expected metadata columns.

        Args:
            columns: The columns to add.
        """
        self._metadata_columns.update(set(columns))

    @staticmethod
    def _pad_and_mask(
        tensor_list: list[torch.Tensor] | tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad and mask a list of tensors.

        Args:
            tensor_list: The list of tensors to pad and mask.

        Returns:
            The padded and masked tensors.
        """
        ll = torch.tensor([y.shape[0] for y in tensor_list], dtype=torch.long)
        padded_tensor = nn.utils.rnn.pad_sequence(list(tensor_list), batch_first=True)
        attention_mask = torch.arange(padded_tensor.shape[1], dtype=torch.long)[None, :] >= ll[:, None]
        return padded_tensor, attention_mask

    @staticmethod
    def remove_modifications(peptide: str, replace_isoleucine_with_leucine: bool = True) -> str:
        """Remove modifications and optionally replace Isoleucine with Leucine.

        Args:
            peptide: The peptide to remove modifications from.
            replace_isoleucine_with_leucine: Whether to replace Isoleucine with Leucine.

        Returns:
            The peptide with modifications removed.
        """
        # Drop bracketed modifications first: names such as [Acetyl] or [GLY:123] contain capitals.
        peptide = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", peptide)
        residues: list[str] = re.findall(r"[A-Z]", peptide)
        if replace_isoleucine_with_leucine:
            residues = ["L" if aa == "I" else aa for aa in residues]
        return "".join(residues)

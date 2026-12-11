"""What the InstaNovo and InstaNovo+ integration tests check alike: the config, the test data and its first batch."""

from __future__ import annotations

import os
from typing import Any, cast

import torch
from datasets import Dataset
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from instanovo.common.dataset import DataProcessor
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.residues import ResidueSet

TEST_PARQUET = "dataset-ms-test-0000-0001.parquet"

# The first two spectra of the test split after preprocessing, as (m/z, intensity) peaks.
FIRST_SPECTRUM = [
    [13.0941, 0.2582],
    [13.9275, 0.3651],
    [17.4275, 0.3651],
    [22.4308, 0.2582],
    [22.6541, 0.3651],
    [27.6575, 0.2582],
    [41.3176, 0.3651],
    [49.5979, 0.2582],
    [91.4579, 0.2582],
    [93.9579, 0.3651],
]
SECOND_SPECTRUM = [
    [20.3876, 0.2582],
    [24.0176, 0.3651],
    [25.6376, 0.2582],
    [31.3479, 0.3651],
    [40.5576, 0.3651],
    [42.1776, 0.2582],
    [50.0176, 0.2582],
    [62.5979, 0.2582],
    [67.7779, 0.3651],
    [90.6079, 0.3651],
]


def assert_config_matches_checkpoint(
    residue_set: ResidueSet,
    train_config: DictConfig,
    checkpoint_config: DictConfig | dict[str, Any],
    model_keys: list[str],
) -> None:
    """The training config's residues and `model_keys` agree with the loaded checkpoint's.

    Args:
        residue_set: The loaded model's residue set.
        train_config: The training config the test model was built from.
        checkpoint_config: The config stored in the checkpoint.
        model_keys: The `model` settings that must agree.
    """
    assert residue_set.residue_masses == train_config.residues["residues"]
    assert residue_set.residue_remapping == train_config.residues.get("residue_remapping", {})
    for key in model_keys:
        assert train_config.model[key] == checkpoint_config[key], key


def load_test_dataset(data_dir: str, processor: DataProcessor) -> Dataset:
    """The test split, read from Parquet and processed for a model, in memory and as torch tensors.

    Args:
        data_dir: The test data directory.
        processor: The model's data processor.

    Returns:
        The processed dataset.
    """
    sdf = SpectrumDataFrame(file_paths=os.path.join(data_dir, TEST_PARQUET), is_lazy=False)
    ds = sdf.to_dataset(in_memory=True)
    ds = ds.map(processor.process_row)
    ds.set_format(type="torch", columns=processor.get_expected_columns())
    assert len(ds) == 1938
    return ds


def assert_first_item(ds: Dataset, peptide: list[int]) -> None:
    """The first processed spectrum, its precursor, and its encoded peptide.

    Args:
        ds: The processed test dataset.
        peptide: The expected token indices of its peptide, in the model's order.
    """
    item = ds[0]
    assert torch.allclose(item["spectra"], torch.Tensor(FIRST_SPECTRUM), rtol=1.5e-04)
    assert item["precursor_mz"] == 112.207876
    assert item["precursor_charge"] == 1.0
    assert torch.allclose(item["peptide"], torch.tensor(peptide), rtol=1e-04)


def first_batch(ds: Dataset, processor: DataProcessor, peptides: list[list[int]], **loader_kwargs: Any) -> dict[str, Any]:
    """The first collated batch of two, checked against the expected spectra, precursors and peptides.

    Args:
        ds: The processed test dataset.
        processor: The model's data processor, whose `collate_fn` builds the batch.
        peptides: The expected padded token indices of both peptides.
        **loader_kwargs: Further `DataLoader` arguments.

    Returns:
        The batch.
    """
    batch: dict[str, Any] = next(
        iter(DataLoader(cast("torch.utils.data.Dataset[Any]", ds), batch_size=2, shuffle=False, collate_fn=processor.collate_fn, **loader_kwargs))
    )
    assert torch.allclose(batch["spectra"], torch.tensor([FIRST_SPECTRUM, SECOND_SPECTRUM]), rtol=1.5e-04)
    assert torch.allclose(batch["precursors"], torch.tensor([[111.2006, 1.0000, 112.2079], [110.3506, 1.0000, 111.3579]]))
    assert torch.equal(batch["spectra_mask"], torch.zeros((2, 10), dtype=torch.bool))
    assert torch.allclose(batch["peptides"], torch.tensor(peptides))
    return batch

from __future__ import annotations

import logging
from typing import Any

import polars as pl
import pytest
import torch
from datasets import Dataset

from instanovo.common.dataset import DataProcessor
from instanovo.diffusion.data import DiffusionDataProcessor
from instanovo.transformer.data import TransformerDataProcessor
from instanovo.utils.data_handler import SpectrumDataFrame
from instanovo.utils.residues import ResidueSet

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def _in_memory(sdf: SpectrumDataFrame) -> Dataset:
    dataset = sdf.to_dataset(in_memory=True)
    assert isinstance(dataset, Dataset)
    return dataset


def test_dataset_default_init(residue_set: Any) -> None:
    """Test spectrum dataset default initialisation."""
    data = {
        "mz_array": [[7.84, 18.215, 20.8, 28.64, 66.6, 38.55, 29.81, 49.965, 51.25, 27.25]],
        "intensity_array": [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        "precursor_mz": [35.83],
        "precursor_charge": [2],
        "sequence": "ABCDEAAABC",
    }
    df = pl.DataFrame(data)

    sdf = SpectrumDataFrame(df)
    ds = _in_memory(sdf)

    processor = TransformerDataProcessor(residue_set)

    assert processor.n_peaks == 200
    assert processor.min_mz == 50
    assert processor.max_mz == 2500
    assert processor.min_intensity == 0.01
    assert processor.remove_precursor_tol_da == 2.0
    assert processor.reverse_peptide
    assert processor.annotated

    ds = processor.process_dataset(ds)
    assert len(ds) == 1

    batch = ds[0]

    assert torch.allclose(
        batch["spectra"],
        torch.Tensor([[51.2500, 0.7071], [66.6000, 0.7071]]),
        rtol=1e-04,
    )
    assert batch["precursor_mz"] == 35.83
    assert batch["precursor_charge"] == 2
    assert torch.allclose(batch["peptide"], torch.tensor([5, 4, 3, 3, 3, 7, 6, 5, 4, 3, 2]))


def test_dataset_spec_init(residue_set: Any) -> None:
    """Test spectrum dataset specified initialisation."""
    data = {
        "mz_array": [[7.84, 18.215, 20.8, 28.64, 66.6, 38.55, 29.81, 49.965, 51.25, 27.25]],
        "intensity_array": [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        "precursor_mz": [35.83],
        "precursor_charge": [2],
        "sequence": "ABCDEAAABC",
    }
    df = pl.DataFrame(data)

    sdf = SpectrumDataFrame(df)
    ds = _in_memory(sdf)

    processor = TransformerDataProcessor(
        residue_set=residue_set,
        n_peaks=100,
        min_mz=25,
        max_mz=1000,
        min_intensity=0.01,
        remove_precursor_tol_da=1.0,
        reverse_peptide=False,
        annotated=False,
    )

    assert processor.n_peaks == 100
    assert processor.min_mz == 25
    assert processor.max_mz == 1000
    assert processor.min_intensity == 0.01
    assert processor.remove_precursor_tol_da == 1.0
    assert not processor.reverse_peptide
    assert not processor.annotated

    ds = ds.map(processor.process_row)
    ds.set_format(type="torch", columns=processor.get_expected_columns())
    assert len(ds) == 1

    batch = ds[0]

    # No peptide when annotated is False
    assert "peptide" not in batch


def test_process_peaks(residue_set: Any) -> None:
    """Test spectrum preprocessing."""
    data = {
        "mz_array": [[7.84, 18.215, 20.8, 28.64, 66.6, 38.55, 29.81, 49.965, 51.25, 27.25]],
        "intensity_array": [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        "precursor_mz": [35.83],
        "precursor_charge": [2],
        "sequence": "ABCDEAAABC",
    }
    df = pl.DataFrame(data)

    sdf = SpectrumDataFrame(df)
    ds = _in_memory(sdf)

    processor = TransformerDataProcessor(residue_set=residue_set, n_peaks=10, min_mz=25, use_spectrum_utils=True)

    assert len(ds) == 1

    # With spectrum utils
    proc_spectrum = processor._process_spectrum(
        mz_array=torch.Tensor(df["mz_array"][0]),
        int_array=torch.Tensor(df["intensity_array"][0]),
        precursor_mz=df["precursor_mz"][0],
        precursor_charge=df["precursor_charge"][0],
    )

    assert torch.allclose(
        proc_spectrum,
        torch.Tensor(
            [
                [27.2500, 0.3780],
                [28.6400, 0.3780],
                [29.8100, 0.3780],
                [38.5500, 0.3780],
                [49.9650, 0.3780],
                [51.2500, 0.3780],
                [66.6000, 0.3780],
            ]
        ),
        rtol=1e-04,
    )

    # Without spectrum utils
    processor.use_spectrum_utils = False
    proc_spectrum = processor._process_spectrum(
        mz_array=torch.Tensor(df["mz_array"][0]),
        int_array=torch.Tensor(df["intensity_array"][0]),
        precursor_mz=df["precursor_mz"][0],
        precursor_charge=df["precursor_charge"][0],
    )

    assert torch.allclose(
        proc_spectrum,
        torch.Tensor(
            [
                [28.6400, 0.3780],
                [66.6000, 0.3780],
                [38.5500, 0.3780],
                [29.8100, 0.3780],
                [49.9650, 0.3780],
                [51.2500, 0.3780],
                [27.2500, 0.3780],
            ]
        ),
        rtol=1e-04,
    )

    ds = ds.map(processor.process_row)
    ds.set_format(type="torch", columns=processor.get_expected_columns())

    batch = ds[0]

    assert torch.allclose(
        batch["spectra"],
        proc_spectrum,
        rtol=1e-04,
    )
    assert batch["precursor_mz"] == 35.83
    assert batch["precursor_charge"] == 2
    assert torch.allclose(batch["peptide"], torch.tensor([5, 4, 3, 3, 3, 7, 6, 5, 4, 3, 2]))


def test_spectrum_errors(residue_set: Any) -> None:
    """Test spectrum dataset error catching."""
    data = {
        "mz_array": [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
        "intensity_array": [[0.67, 1.0], [1.0, 0.5], [0.5, 0.2]],
        "precursor_mz": [150, 250, 350],
        "precursor_charge": [1, 2, 3],
    }
    df = pl.DataFrame(data)
    sdf = SpectrumDataFrame(df)

    processor = TransformerDataProcessor(residue_set=residue_set, annotated=True, use_spectrum_utils=False)
    ds = _in_memory(sdf)

    with pytest.raises(KeyError, match="sequence"):
        ds = ds.map(processor.process_row)


def test_dataset_collate() -> None:
    """Test spectrum dataset collate function."""
    spectra = [torch.randn(10, 2), torch.randn(8, 2), torch.randn(15, 2)]
    precursor_mzs = [100.0, 200.0, 150.0]
    precursor_charges = [1, 2, 1]
    peptides = [
        torch.tensor([1, 5, 2, 1]),
        torch.tensor([3, 5, 9, 8, 7]),
        torch.tensor([9, 7, 3]),
    ]

    processor = TransformerDataProcessor(ResidueSet({"A": 71.03711}))

    batch = [
        {
            "spectra": spectra[i],
            "precursor_mz": precursor_mzs[i],
            "precursor_charge": precursor_charges[i],
            "peptide": peptides[i],
        }
        for i in range(len(spectra))
    ]

    batch = processor.collate_fn(batch)
    assert batch["spectra"].shape == torch.Size([3, 15, 2])
    assert batch["spectra_mask"].shape == torch.Size([3, 15])
    assert batch["peptides"].shape == torch.Size([3, 5])
    assert batch["peptides_mask"].shape == torch.Size([3, 5])
    assert batch["precursors"].shape == torch.Size([3, 3])


def test_dataset_collate_diffusion(residue_set: Any) -> None:
    """Test batch collation for diffusion."""
    data = {
        "mz_array": [[7.84, 18.215, 20.8, 28.64, 66.6, 38.55, 29.81, 49.965, 51.25, 27.25]],
        "intensity_array": [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        "precursor_mz": [35.83],
        "precursor_charge": [2],
        "sequence": "ABCD",
    }
    ds = _in_memory(SpectrumDataFrame(pl.DataFrame(data)))
    processor = DiffusionDataProcessor(residue_set, n_peaks=10, min_mz=25, peptide_pad_length=6, add_eos=False)

    batch = processor.collate_fn([processor.process_dataset(ds)[0]])

    expected_spectra = torch.tensor(
        [[[27.25, 0.3780], [28.64, 0.3780], [29.81, 0.3780], [38.55, 0.3780], [49.965, 0.3780], [51.25, 0.3780], [66.6, 0.3780]]]
    )
    assert torch.allclose(batch["spectra"], expected_spectra, atol=1e-3), "Spectra mismatch"
    assert torch.allclose(batch["precursors"], torch.tensor([[69.6455, 2.0, 35.83]]), atol=1e-4), "Precursors mismatch"
    assert torch.equal(batch["spectra_mask"], torch.zeros((1, 7), dtype=torch.bool)), "Spectra mask mismatch"
    assert torch.equal(batch["peptides"], torch.tensor([[6, 5, 4, 3, 0, 0]])), "Peptides mismatch"
    assert torch.equal(batch["peptides_mask"], torch.zeros((1, 6), dtype=torch.bool)), "Peptides mask mismatch"


_N_TERMINAL_LABELS = [
    "[UNIMOD:5][UNIMOD:385]-PEPK",
    "[UNIMOD:5][UNIMOD:385]PEPK",
    "[UNIMOD:5]-[UNIMOD:385]PEPK",
    "[UNIMOD:5], [UNIMOD:385], P, E, P, K",
    "[+43.005814][-17.026549]-PEPK",
]


def _n_terminal_dataset(sequence: str) -> Dataset:
    data = {
        "mz_array": [[100.0, 200.0, 300.0]],
        "intensity_array": [[1.0, 1.0, 1.0]],
        "precursor_mz": [250.0],
        "precursor_charge": [2],
        "sequence": [sequence],
    }
    return _in_memory(SpectrumDataFrame(pl.DataFrame(data)))


@pytest.mark.parametrize("sequence", [*_N_TERMINAL_LABELS, "[Formula:H-2C1O1]-PEPK", "[+25.979265]-PEPK"])
def test_transformer_processor_n_terminal_labels(extended_residue_set: ResidueSet, sequence: str) -> None:
    """Every spelling of an N-terminal label trains on the same, reversed, composite token."""
    processor = TransformerDataProcessor(extended_residue_set)

    batch = processor.process_dataset(_n_terminal_dataset(sequence))[0]

    expected = extended_residue_set.encode(["K", "P", "E", "P", "[UNIMOD:5][UNIMOD:385]"], add_eos=True, return_tensor="pt")
    assert torch.equal(batch["peptide"], expected)
    assert extended_residue_set.decode(batch["peptide"], reverse=True) == ["[UNIMOD:5][UNIMOD:385]", "P", "E", "P", "K"]


@pytest.mark.parametrize("sequence", _N_TERMINAL_LABELS)
def test_transformer_processor_n_terminal_labels_without_composite(default_residue_set: ResidueSet, sequence: str) -> None:
    """A vocabulary without the composite token trains on its two components."""
    processor = TransformerDataProcessor(default_residue_set)

    batch = processor.process_dataset(_n_terminal_dataset(sequence))[0]

    assert default_residue_set.decode(batch["peptide"], reverse=True) == ["[UNIMOD:5]", "[UNIMOD:385]", "P", "E", "P", "K"]


@pytest.mark.parametrize("sequence", _N_TERMINAL_LABELS)
def test_diffusion_processor_n_terminal_labels(extended_residue_set: ResidueSet, sequence: str) -> None:
    """Diffusion labels are not reversed, so the composite token sits at position 0."""
    processor = DiffusionDataProcessor(extended_residue_set, reverse_peptide=False, add_eos=False, peptide_pad_length=8)

    batch = processor.process_dataset(_n_terminal_dataset(sequence))[0]

    tokens = extended_residue_set.encode(["[UNIMOD:5][UNIMOD:385]", "P", "E", "P", "K"])
    assert batch["peptide"].tolist() == tokens + [extended_residue_set.PAD_INDEX] * (8 - len(tokens))


@pytest.mark.parametrize(
    ("peptide", "expected"),
    [
        ("PEPTIDEK", "PEPTLDEK"),
        ("[UNIMOD:1]-PEPTIDEK", "PEPTLDEK"),
        ("[UNIMOD:5][UNIMOD:385]-PEPTIDEK", "PEPTLDEK"),
        ("[UNIMOD:5], [UNIMOD:385], P, E, P, T, I, D, E, K", "PEPTLDEK"),
        ("PEK-[UNIMOD:1]", "PEK"),
        ("G[UNIMOD:385][UNIMOD:385]G", "GG"),
        ("PEM[UNIMOD:35]K", "PEMK"),
        # Named and other bracketed modifications must not leak capitals.
        ("[Acetyl]-PEPTIDEK", "PEPTLDEK"),
        ("[Carbamyl][Ammonia-loss]-PEPTIDEK", "PEPTLDEK"),
        ("[GLY:123]PEPK", "PEPK"),
        ("(+42.01)PEPM(ox)K", "PEPMK"),
        ("+43.006-17.027PEPK", "PEPK"),
    ],
)
def test_remove_modifications_n_terminal(peptide: str, expected: str) -> None:
    """Stripping modifications leaves exactly the residue letters, with I mapped to L."""
    assert DataProcessor.remove_modifications(peptide) == expected
    assert DataProcessor.remove_modifications(peptide, replace_isoleucine_with_leucine=False) == expected.replace("PEPTLDEK", "PEPTIDEK")

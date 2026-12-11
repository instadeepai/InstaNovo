from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from instanovo.__init__ import console
from instanovo.constants import ANNOTATED_COLUMN, REFINEMENT_COLUMN
from instanovo.transformer.data import TransformerDataProcessor
from instanovo.types import IntensityArray, MzArray, PrecursorCharge, PrecursorMz
from instanovo.types.batch import Batch
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.residues import ResidueSet

logger = ColorLog(console, __name__).logger


class DiffusionDataProcessor(TransformerDataProcessor):
    """Diffusion implementation of the DataProcessor class.

    Includes methods to process spectra and peptides for diffusion de novo peptide sequencing.
    """

    def __init__(
        self,
        residue_set: ResidueSet,
        n_peaks: int = 200,
        min_mz: float = 50.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol_da: float = 2.0,
        reverse_peptide: bool = True,
        annotated: bool = True,
        add_eos: bool = True,
        use_spectrum_utils: bool = True,
        peptide_pad_length: int = 40,
        peptide_pad_value: int = 0,
        truncate_max_length: int | None = 40,
        metadata_columns: list[str] | None = None,
        centroid_profile_spectra: bool = True,
    ) -> None:
        """Initialize the data processor.

        Args:
            residue_set: The residue set to use.
            n_peaks: The number of peaks to keep in the spectrum.
            min_mz: The minimum m/z to keep in the spectrum.
            max_mz: The maximum m/z to keep in the spectrum.
            min_intensity: The minimum intensity to keep in the spectrum.
            remove_precursor_tol_da: The tolerance to remove the precursor peak in Da.
            reverse_peptide: Whether to reverse the peptide.
            annotated: Whether the dataset is annotated.
            add_eos: Whether to add the end of sequence token.
            use_spectrum_utils: Whether to use the spectrum_utils library to process the spectra.
            peptide_pad_length: The length to pad the peptide to.
            peptide_pad_value: The value to pad the peptide with.
            truncate_max_length: The maximum length to truncate the peptide to.
            metadata_columns: The metadata columns to add to the dataset.
            centroid_profile_spectra: Whether to centroid spectra that look like profile-mode data.
        """
        self.peptide_pad_length = peptide_pad_length
        self.peptide_pad_value = peptide_pad_value
        self.truncate_max_length = truncate_max_length
        super().__init__(
            residue_set=residue_set,
            n_peaks=n_peaks,
            min_mz=min_mz,
            max_mz=max_mz,
            min_intensity=min_intensity,
            remove_precursor_tol_da=remove_precursor_tol_da,
            reverse_peptide=reverse_peptide,
            annotated=annotated,
            add_eos=add_eos,
            use_spectrum_utils=use_spectrum_utils,
            metadata_columns=metadata_columns,
            centroid_profile_spectra=centroid_profile_spectra,
        )

    def process_row(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """Process a single row of data for diffusion de novo peptide sequencing.

        Args:
            row: The row of data to process.

        Returns:
            The processed row with resulting columns.
        """
        processed = {}

        # Spectra processing
        spectra = self._process_spectrum(
            torch.tensor(row[MzArray.COLUMN_NAME]),
            torch.tensor(row[IntensityArray.COLUMN_NAME]),
            row[PrecursorMz.COLUMN_NAME],
            row[PrecursorCharge.COLUMN_NAME],
        )

        processed["spectra"] = spectra

        # Peptide processing
        if self.annotated:
            peptide_tokenized = self.residue_set.tokenize(row[ANNOTATED_COLUMN])

            if self.reverse_peptide:
                peptide_tokenized = peptide_tokenized[::-1]

            peptide_encoding = self.residue_set.encode(peptide_tokenized, add_eos=self.add_eos, return_tensor="pt")

            if self.truncate_max_length:
                peptide_encoding = peptide_encoding[: self.truncate_max_length]

            # Diffusion always padded to fixed length
            peptide_padded = torch.full(
                (max(self.peptide_pad_length, peptide_encoding.shape[0]),),
                fill_value=self.peptide_pad_value,
                dtype=peptide_encoding.dtype,
                device=peptide_encoding.device,
            )
            peptide_padded[: peptide_encoding.shape[0]] = peptide_encoding

            processed["peptide"] = peptide_padded

        if REFINEMENT_COLUMN in row:
            refine = row[REFINEMENT_COLUMN]

            refine_tokenized = self.residue_set.tokenize(refine)
            if self.reverse_peptide:
                refine_tokenized = refine_tokenized[::-1]

            refine_encoding = self.residue_set.encode(refine_tokenized, add_eos=self.add_eos, return_tensor="pt")

            if self.truncate_max_length:
                refine_encoding = refine_encoding[: self.truncate_max_length]

            # Diffusion always padded to fixed length
            refine_padded = torch.full(
                (max(self.peptide_pad_length, refine_encoding.shape[0]),),
                fill_value=self.peptide_pad_value,
                dtype=refine_encoding.dtype,
                device=refine_encoding.device,
            )
            refine_padded[: refine_encoding.shape[0]] = refine_encoding

            processed[REFINEMENT_COLUMN] = refine_padded

        return processed

    def _collate_batch(self, batch: list[dict[str, Any]]) -> Batch:
        """Logic for collating a batch.

        Args:
            batch: The batch to collate.

        Returns:
            The collated batch.
        """
        return_batch = super()._collate_batch(batch)

        if REFINEMENT_COLUMN not in batch[0]:
            return return_batch

        refinement_peptide = [row[REFINEMENT_COLUMN] for row in batch]

        refinement_peptide, _ = self._pad_and_mask(refinement_peptide)
        return_batch[REFINEMENT_COLUMN] = refinement_peptide
        return return_batch

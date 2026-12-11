from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import spectrum_utils.spectrum as sus
import torch
from jaxtyping import Float
from torch import Tensor

from instanovo.__init__ import console
from instanovo.common import DataProcessor
from instanovo.constants import ANNOTATED_COLUMN, PROTON_MASS_AMU
from instanovo.types import IntensityArray, MzArray, PeakIntensity, PeakMz, PrecursorCharge, PrecursorMz
from instanovo.types.batch import Batch
from instanovo.utils.centroid import PROFILE_GAP_DA, PROFILE_SHARE, centroid_if_profile
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.residues import ResidueSet

logger = ColorLog(console, __name__).logger


class TransformerDataProcessor(DataProcessor):
    """Transformer implementation of theDataProcessor class.

    Includes methods to process spectra and peptides for auto-regressive
    de novo peptide sequencing.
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
            metadata_columns: The metadata columns to add to the dataset.
            centroid_profile_spectra: Whether to centroid spectra that look like profile-mode data
                before filtering them, see `instanovo.utils.centroid`. Centroided spectra are unchanged.
        """
        super().__init__(metadata_columns=metadata_columns)
        self.residue_set = residue_set
        self.n_peaks = n_peaks
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.min_intensity = min_intensity
        self.remove_precursor_tol_da = remove_precursor_tol_da
        self.reverse_peptide = reverse_peptide
        self.annotated = annotated
        self.add_eos = add_eos
        self.use_spectrum_utils = use_spectrum_utils
        self.centroid_profile_spectra = centroid_profile_spectra
        self._warned_profile = False

    def _centroid_if_profile(self, mz_array: Tensor, int_array: Tensor) -> tuple[Tensor, Tensor]:
        """Centroid a profile-mode spectrum, warning the first time one is seen."""
        mz, intensity, centroided = centroid_if_profile(mz_array.numpy(), int_array.numpy())
        if not centroided:
            return mz_array, int_array
        if not self._warned_profile:
            self._warned_profile = True
            logger.warning(
                f"Found profile-mode MS2 spectra (over {PROFILE_SHARE:.0%} of points within {PROFILE_GAP_DA} Da of the previous one); "
                "centroiding them. "
                "Centroiding at conversion (e.g. msconvert --filter 'peakPicking vendor') may work better."
            )
        return torch.from_numpy(mz).to(mz_array.dtype), torch.from_numpy(intensity).to(int_array.dtype)

    def _process_spectrum(
        self,
        mz_array: PeakMz,
        int_array: PeakIntensity,
        precursor_mz: float,
        precursor_charge: int,
    ) -> Float[Tensor, "_peak 2"]:  # Filtering can leave fewer peaks than the input has.
        """Process a single spectrum.

        Args:
            mz_array: The m/z array of the spectrum.
            int_array: The intensity array of the spectrum.
            precursor_mz: The precursor m/z.
            precursor_charge: The precursor charge.

        Returns:
            The processed spectrum.
        """
        if self.centroid_profile_spectra:
            mz_array, int_array = self._centroid_if_profile(mz_array, int_array)

        if self.use_spectrum_utils:
            spectrum = sus.MsmsSpectrum(
                "",
                precursor_mz,
                precursor_charge,
                np.asarray(mz_array).astype(np.float32),
                np.asarray(int_array).astype(np.float32),
            )
            try:
                spectrum.set_mz_range(self.min_mz, self.max_mz)
                if len(spectrum.mz) == 0:
                    raise ValueError
                spectrum.remove_precursor_peak(self.remove_precursor_tol_da, "Da")
                if len(spectrum.mz) == 0:
                    raise ValueError
                spectrum.filter_intensity(self.min_intensity, self.n_peaks)
                if len(spectrum.mz) == 0:
                    raise ValueError
                spectrum.scale_intensity("root", 1)
                intensities = spectrum.intensity / np.linalg.norm(spectrum.intensity)
                return torch.tensor(np.asarray([spectrum.mz, intensities])).T.float()
            except ValueError:
                # Replace invalid spectra by a dummy spectrum.
                return torch.tensor([[0, 1]]).float()

        # Fallback implementation that matches spectrum_utils functionality
        try:
            # 1. Set m/z range
            mask = (mz_array >= self.min_mz) & (mz_array <= self.max_mz)
            mz_array = mz_array[mask]
            int_array = int_array[mask]

            if len(mz_array) == 0:
                raise ValueError

            # 2. Remove precursor peak
            precursor_mask = torch.abs(mz_array - precursor_mz) > self.remove_precursor_tol_da
            mz_array = mz_array[precursor_mask]
            int_array = int_array[precursor_mask]

            if len(mz_array) == 0:
                raise ValueError

            # 3. Filter by intensity and keep top n_peaks
            intensity_mask = int_array >= self.min_intensity
            mz_array = mz_array[intensity_mask]
            int_array = int_array[intensity_mask]

            if len(mz_array) == 0:
                raise ValueError

            # Get top n_peaks by intensity
            if len(mz_array) > self.n_peaks:
                _, indices = torch.topk(int_array, self.n_peaks)
                mz_array = mz_array[indices]
                int_array = int_array[indices]

            # 4. Scale intensity (root scaling)
            int_array = torch.sqrt(int_array)

            # 5. Normalize intensities
            int_array = int_array / torch.linalg.norm(int_array)

            return torch.stack([mz_array, int_array], dim=1).float()

        except ValueError:
            # Replace invalid spectra by a dummy spectrum
            return torch.tensor([[0.0, 1.0]], dtype=torch.float32)

    def process_row(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """Process a single row of data for auto-regressive de novo peptide sequencing.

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
            if ANNOTATED_COLUMN not in row:
                raise KeyError(f"Annotated column {ANNOTATED_COLUMN} not found in dataset.")
            peptide_tokenized = self.residue_set.tokenize(row[ANNOTATED_COLUMN])

            if self.reverse_peptide:
                peptide_tokenized = peptide_tokenized[::-1]

            processed["peptide"] = self.residue_set.encode(peptide_tokenized, add_eos=self.add_eos, return_tensor="pt")

        return processed

    def _get_expected_columns(self) -> list[str]:
        """Get the expected columns.

        These are the columns that will be returned by the `process_row` method.

        Returns:
            The expected columns.
        """
        expected_columns = ["spectra", "precursor_mz", "precursor_charge"]
        if self.annotated:
            expected_columns.append("peptide")
        return expected_columns

    def _collate_batch(self, batch: list[dict[str, Any]]) -> Batch:
        """Logic for collating a batch.

        Args:
            batch: The batch to collate.

        Returns:
            The collated batch.
        """
        data_batch = [
            (
                row["spectra"],
                row["precursor_mz"],
                row["precursor_charge"],
            )
            for row in batch
        ]

        spectra, precursor_mzs, precursor_charges = zip(*data_batch, strict=True)

        # Pad spectra
        spectra, spectra_mask = DataProcessor._pad_and_mask(spectra)

        precursor_mzs = torch.tensor(precursor_mzs)
        precursor_charges = torch.tensor(precursor_charges)
        precursor_masses = (precursor_mzs - PROTON_MASS_AMU) * precursor_charges
        precursors = torch.vstack([precursor_masses, precursor_charges, precursor_mzs]).T.float()

        # Force all input data to be contiguous
        precursors = precursors.contiguous()
        spectra = spectra.contiguous()

        return_batch: Batch = {
            "spectra": spectra,
            "precursors": precursors,
            "spectra_mask": spectra_mask,
        }
        if not self.annotated:
            return return_batch

        peptides, peptides_mask = self._pad_and_mask([row["peptide"] for row in batch])
        return_batch["peptides"] = peptides.contiguous()
        return_batch["peptides_mask"] = peptides_mask
        return return_batch

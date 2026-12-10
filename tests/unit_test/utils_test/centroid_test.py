import numpy as np
import torch

from instanovo.constants import CARBON_MASS_DELTA
from instanovo.transformer.data import TransformerDataProcessor
from instanovo.utils.centroid import MIN_PROFILE_POINTS, centroid, centroid_if_profile, is_profile
from instanovo.utils.residues import ResidueSet


def _profile_spectrum(centres: list[float], apexes: list[float], points: int = 9, step: float = 0.004) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian-shaped runs of points around each peak centre, as a profile-mode spectrum lists them."""
    offsets = (np.arange(points) - points // 2) * step
    mz = np.concatenate([centre + offsets for centre in centres])
    intensity = np.concatenate([apex * np.exp(-0.5 * (offsets / (2 * step)) ** 2) for apex in apexes])
    return mz, intensity


def test_centroid_collapses_each_run_into_one_peak() -> None:
    """Every sampled peak becomes one point at its centre with its apex intensity."""
    centres, apexes = [200.1, 350.2, 501.3], [1e5, 4e5, 2e5]
    mz, intensity = _profile_spectrum(centres, apexes)

    peaks_mz, peaks_intensity = centroid(mz, intensity)

    np.testing.assert_allclose(peaks_mz, centres, atol=1e-6)
    np.testing.assert_allclose(peaks_intensity, apexes)


def test_centroid_splits_overlapping_peaks_at_a_deep_valley() -> None:
    """Two peaks whose points touch stay two peaks when a valley separates them."""
    mz = 300.0 + np.arange(9) * 0.01
    intensity = np.array([1, 5, 10, 5, 1, 5, 8, 4, 1], dtype=float)

    peaks_mz, peaks_intensity = centroid(mz, intensity)

    assert len(peaks_mz) == 2
    assert peaks_intensity.tolist() == [10.0, 8.0]


def test_profile_spectra_are_recognised_and_centroided_spectra_are_not() -> None:
    """A profile spectrum is flagged, the centroided version of the same spectrum is not."""
    mz, intensity = _profile_spectrum([200.1 + 7.3 * i for i in range(30)], [1e5] * 30)
    peaks_mz, _ = centroid(mz, intensity)

    assert is_profile(mz)
    assert not is_profile(peaks_mz)


def test_isotope_envelopes_of_centroided_spectra_are_not_profile() -> None:
    """Isotope peaks of a highly charged fragment (1.003/z Da apart) do not look like profile data."""
    mz = np.sort(np.concatenate([base + np.arange(4) * CARBON_MASS_DELTA / 10 for base in np.linspace(200, 1500, 10)]))

    assert not is_profile(mz)


def test_spectra_that_are_not_profile_come_back_unchanged() -> None:
    """Centroided and very short spectra are returned as the same arrays, in their original order."""
    mz = np.array([500.0, 100.0, 300.0] * MIN_PROFILE_POINTS) + np.repeat(np.arange(MIN_PROFILE_POINTS), 3)
    intensity: np.ndarray = np.arange(len(mz), dtype=float) + 1

    out_mz, out_intensity, centroided = centroid_if_profile(mz, intensity)

    assert not centroided
    assert out_mz is mz and out_intensity is intensity


def test_processor_centroids_profile_spectra_and_leaves_centroided_ones_alone() -> None:
    """The processor centroids a profile spectrum before keeping peaks, and is unchanged otherwise."""
    residue_set = ResidueSet({"A": 71.037114})
    mz, intensity = _profile_spectrum([200.1 + 7.3 * i for i in range(30)], [1e5 + i for i in range(30)])
    peaks_mz, peaks_intensity = centroid(mz, intensity)
    on = TransformerDataProcessor(residue_set, n_peaks=200, use_spectrum_utils=False)
    off = TransformerDataProcessor(residue_set, n_peaks=200, use_spectrum_utils=False, centroid_profile_spectra=False)

    from_profile = on._process_spectrum(torch.tensor(mz), torch.tensor(intensity), 1500.0, 2)
    from_centroided = on._process_spectrum(torch.tensor(peaks_mz), torch.tensor(peaks_intensity), 1500.0, 2)

    assert len(from_profile) == 30
    torch.testing.assert_close(from_profile, from_centroided)
    torch.testing.assert_close(from_centroided, off._process_spectrum(torch.tensor(peaks_mz), torch.tensor(peaks_intensity), 1500.0, 2))
    assert len(off._process_spectrum(torch.tensor(mz), torch.tensor(intensity), 1500.0, 2)) == 200

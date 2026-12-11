"""Detect profile-mode MS2 spectra and centroid them.

A centroided spectrum lists one point per fragment peak. A profile-mode spectrum lists the
sampled signal instead: every peak appears as a run of points a few millidaltons apart, so a
spectrum holds hundreds of points for a few dozen peaks. Models trained on centroided spectra
lose recall on such input, and keeping the most intense points keeps several samples of the
same few peaks.

Profile mode is recognised from the spectrum alone, so it works for every input format: in a
profile spectrum most points lie within `PROFILE_GAP_DA` of the previous point (about 90% on
the profile-mode data we have seen), while in centroided spectra only isotope and noise peaks
do (2-10%).
"""

from __future__ import annotations

import numpy as np

# Points closer than this are samples of the same peak.
PROFILE_GAP_DA = 0.05
# A spectrum is profile mode when more than this share of its points lie within PROFILE_GAP_DA
# of the previous point.
PROFILE_SHARE = 0.5
# Spectra with fewer points are left as they are: too few points to tell the modes apart.
MIN_PROFILE_POINTS = 20


def profile_share(mz: np.ndarray) -> float:
    """Share of points lying within `PROFILE_GAP_DA` of the previous point.

    Args:
        mz: Point m/z values, sorted.

    Returns:
        The share, 0 for fewer than two points.
    """
    if len(mz) < 2:
        return 0.0
    return float((np.diff(mz) < PROFILE_GAP_DA).sum() / (len(mz) - 1))


def is_profile(mz: np.ndarray) -> bool:
    """Whether a spectrum looks like profile-mode data.

    Args:
        mz: Point m/z values, sorted.

    Returns:
        True when it has at least `MIN_PROFILE_POINTS` points and more than `PROFILE_SHARE` of
        them lie within `PROFILE_GAP_DA` of the previous point.
    """
    return len(mz) >= MIN_PROFILE_POINTS and profile_share(mz) > PROFILE_SHARE


def centroid(mz: np.ndarray, intensity: np.ndarray, max_gap_da: float = PROFILE_GAP_DA, valley: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Collapse the sampled points of a profile spectrum into peaks.

    Points closer than `max_gap_da` form a run. A run is split at a local minimum lower than `valley`
    times the smaller apex on either side of it, so two overlapping peaks stay apart. Each peak is
    placed at the intensity-weighted m/z of its points and given its apex intensity.

    Args:
        mz: Point m/z values, sorted.
        intensity: Point intensities.
        max_gap_da: Largest gap between points of one peak, in Daltons.
        valley: Depth, as a fraction of the smaller neighbouring apex, at which a run is split.

    Returns:
        Peak m/z values and intensities, sorted by m/z. Points of zero intensity are dropped.
    """
    keep = intensity > 0
    mz, intensity = mz[keep], intensity[keep]
    if len(mz) == 0:
        return mz, intensity
    starts = np.flatnonzero(np.diff(mz) > max_gap_da) + 1
    peaks_mz: list[float] = []
    peaks_intensity: list[float] = []
    for run in np.split(np.arange(len(mz)), starts):
        values = intensity[run]
        cuts = [0]
        for i in range(1, len(run) - 1):
            if values[i] <= values[i - 1] and values[i] < values[i + 1]:
                left, right = values[cuts[-1] : i + 1].max(), values[i:].max()
                if values[i] < valley * min(left, right):
                    cuts.append(i)
        cuts.append(len(run))
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            segment = run[lo:hi]
            weights = intensity[segment]
            peaks_mz.append(float((mz[segment] * weights).sum() / weights.sum()))
            peaks_intensity.append(float(weights.max()))
    return np.asarray(peaks_mz, dtype=mz.dtype), np.asarray(peaks_intensity, dtype=intensity.dtype)


def centroid_if_profile(mz: np.ndarray, intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Centroid a spectrum if it is profile mode, and return it unchanged otherwise.

    Args:
        mz: Point m/z values, in any order.
        intensity: Point intensities.

    Returns:
        The m/z values, the intensities, and whether the spectrum was centroided. A spectrum that
        is not centroided is returned as the same arrays, in their original order.
    """
    if len(mz) < MIN_PROFILE_POINTS:
        return mz, intensity, False
    sorted_mz, sorted_intensity = mz, intensity
    if np.any(np.diff(mz) < 0):
        order = np.argsort(mz, kind="stable")
        sorted_mz, sorted_intensity = mz[order], intensity[order]
    if not is_profile(sorted_mz):
        return mz, intensity, False
    peaks_mz, peaks_intensity = centroid(sorted_mz, sorted_intensity)
    return peaks_mz, peaks_intensity, True

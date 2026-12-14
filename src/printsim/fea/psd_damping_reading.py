"""What Klipper's resonance PSD makes of a peak: its Welch window, the end of the test, the reader.

A damping ratio printed by Shake&Tune, or read off a SHAPER_CALIBRATE CSV, is a reading of Klipper's
PSD, not the damping ratio of the resonance. Three things sit between them:

- **Klipper's PSD window.** ``shaper_calibrate.calc_freq_response`` takes a Welch PSD with a Kaiser
  window (beta 6) over ``M = 2^ceil(log2(0.5 fs))`` samples: 2048 samples, 0.64 s and 1.5625 Hz bins
  at the ADXL345's 3200 Hz. The measured peak is the resonance convolved with the window's power
  kernel, which widens a low-frequency peak: a true 0.05 at 40 Hz reads 0.061 at half power.
- **The end of the test.** The pulse test stops at ``[resonance_tester] max_freq`` (135 Hz; 10000/75 =
  133.3 Hz in Klipper before 16b4b6b3 of 2024-12-06; Shake&Tune's FREQ_END defaults to it), so the
  upper half of a peak near it is not excited and the peak reads narrow.
- **The reader.** Shake&Tune's ``compute_mechanical_parameters`` (``klipper_shaper.
  estimate_shaketune_damping_ratio``) takes the width at ``P_max / sqrt(2)``, which on an ideal peak
  is ``sqrt(sqrt(2) - 1) = 0.644`` of the damping ratio. PrintSim's ``estimate_psd_damping_ratio``
  (a CSV graph's ``damping_ratio``) reads the half-power width.

``klipper_measured_psd`` turns any predicted PSD (the synthesized graph PSD, which stands for Klipper's
``psd_xyz`` divided by frequency) into what Klipper would record: excitation cut at the end of the test,
convolved with the window's power kernel, sampled on the bins. ``read_psd_damping_ratio`` reads it the
way a row was read, averaged over where the peak falls on the bin grid. ``klipper_resonance_psd`` is
the one-mode case (``f |T(f)|^2`` of a base-excited mode: the test's acceleration grows with frequency
and the PSD is divided by it), and ``damping_ratio_from_reading`` inverts a reading through it.
Checked against a time-domain run of the pulse test through Klipper's ``_psd`` in
``tests/test_psd_damping_reading.py``.

Pure NumPy: no SciPy, nothing optional.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Literal

import numpy as np

from printsim.schema.printdb_bridge import get_reference_constant

_KLIPPER_REF = "references/dynamics/klipper-resonance-measurement-shaper-autotune"
KLIPPER_WELCH_WINDOW_S: float = get_reference_constant(_KLIPPER_REF, "welch_window_s", 0.5)
KLIPPER_KAISER_BETA: float = get_reference_constant(_KLIPPER_REF, "welch_kaiser_beta", 6.0)
KLIPPER_PSD_MAX_FREQ_HZ: float = get_reference_constant(_KLIPPER_REF, "psd_max_freq_hz", 200.0)
KLIPPER_PSD_MIN_FREQ_HZ: float = get_reference_constant(_KLIPPER_REF, "psd_min_freq_hz", 5.0)
# Klipper's [resonance_tester] max_freq default since 16b4b6b3 (2024-12-06; v0.13.0), Kalico main's too.
KLIPPER_TEST_MAX_FREQ_HZ: float = 135.0
# Before 16b4b6b3: "Defaults are such that max_freq * accel_per_hz == 10000 (max_accel)", 10000 / 75.
KLIPPER_LEGACY_TEST_MAX_FREQ_HZ: float = 10000.0 / 75.0
# ADXL345 output data rate Klipper uses (the LIS2DW's 1600 Hz gives the same window length and bins).
ACCELEROMETER_RATE_HZ: float = 3200.0
# On an ideal peak 1 / (1 + x^2) the level 1 / sqrt(2) lies at x = sqrt(sqrt(2) - 1).
SHAKETUNE_WIDTH_RATIO: float = math.sqrt(math.sqrt(2.0) - 1.0)

DampingReader = Literal["shaketune", "half_power"]
DAMPING_READERS: tuple[str, ...] = ("shaketune", "half_power")

_FINE_STEP_HZ = 0.02
_KERNEL_HALF_WIDTH_HZ = 12.0
_BIN_OFFSETS = 4  # the peak's place on the bin grid is unknown, so readings are averaged over it


def klipper_window_samples(sample_rate_hz: float = ACCELEROMETER_RATE_HZ) -> int:
    """Welch segment length Klipper uses: ``1 << int(fs * 0.5 - 1).bit_length()``."""
    return 1 << int(float(sample_rate_hz) * KLIPPER_WELCH_WINDOW_S - 1).bit_length()


def klipper_bin_hz(sample_rate_hz: float = ACCELEROMETER_RATE_HZ) -> float:
    return float(sample_rate_hz) / klipper_window_samples(sample_rate_hz)


@lru_cache(maxsize=4)
def _window_power_kernel(sample_rate_hz: float) -> np.ndarray:
    """``|W(df)|^2`` of Klipper's Kaiser window on a ``_FINE_STEP_HZ`` grid of offsets, summing to 1."""
    n = klipper_window_samples(sample_rate_hz)
    w = np.kaiser(n, KLIPPER_KAISER_BETA)
    half = int(round(_KERNEL_HALF_WIDTH_HZ / _FINE_STEP_HZ))
    df = np.arange(-half, half + 1) * _FINE_STEP_HZ
    # A raw log can have a much higher sample rate than an ADXL345. Bound the
    # temporary phase matrix to the size used for a standard 2048-sample window.
    indices = np.arange(n)
    rows = max(1, df.size * 2048 // n)
    k = np.empty_like(df)
    for start in range(0, df.size, rows):
        band = slice(start, start + rows)
        phase = np.exp(-2j * np.pi * np.outer(df[band], indices) / float(sample_rate_hz))
        k[band] = np.abs(phase @ w) ** 2
    return k / k.sum()


def fine_psd_grid_hz() -> np.ndarray:
    """The frequency grid ``klipper_measured_psd`` convolves on (draw a predicted PSD on it to skip
    the interpolation)."""
    return np.arange(1.0, KLIPPER_PSD_MAX_FREQ_HZ + 2.0 * _KERNEL_HALF_WIDTH_HZ, _FINE_STEP_HZ)


def _convolve_on_fine_grid(true_psd: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    kernel = _window_power_kernel(float(sample_rate_hz))
    n_out = true_psd.size + kernel.size - 1
    n_fft = 1 << (n_out - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(true_psd, n_fft) * np.fft.rfft(kernel, n_fft), n_fft)[:n_out]
    half = (kernel.size - 1) // 2  # the kernel is symmetric: no flip needed
    return conv[half : half + true_psd.size]


def _windowed_on_fine_grid(
    freqs_hz: np.ndarray, psd: np.ndarray, test_max_freq_hz: float, sample_rate_hz: float
) -> np.ndarray:
    """The predicted PSD on ``fine_psd_grid_hz()``, zero above the end of the test, through the window."""
    fine = fine_psd_grid_hz()
    f = np.asarray(freqs_hz, dtype=float)
    p = np.asarray(psd, dtype=float)
    if f.size == fine.size and np.allclose(f, fine):
        true_psd = p.copy()
    else:
        true_psd = np.interp(fine, f, p, left=0.0, right=0.0)
    true_psd[fine > float(test_max_freq_hz)] = 0.0
    return _convolve_on_fine_grid(true_psd, sample_rate_hz)


def _bins(bin_offset_hz: float, sample_rate_hz: float) -> np.ndarray:
    bin_hz = klipper_bin_hz(sample_rate_hz)
    k0 = math.ceil((KLIPPER_PSD_MIN_FREQ_HZ - bin_offset_hz) / bin_hz)
    k1 = math.floor((KLIPPER_PSD_MAX_FREQ_HZ - bin_offset_hz) / bin_hz)
    return np.arange(k0, k1 + 1) * bin_hz + float(bin_offset_hz)


def klipper_measured_psd(
    freqs_hz: np.ndarray,
    psd: np.ndarray,
    *,
    test_max_freq_hz: float = KLIPPER_TEST_MAX_FREQ_HZ,
    bin_offset_hz: float = 0.0,
    sample_rate_hz: float = ACCELEROMETER_RATE_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """``(bins_hz, psd)``: what Klipper records of a predicted (already 1/f-normalised) PSD.

    The predicted PSD is taken as zero outside the given grid and above the end of the test, convolved
    with the Welch window's power kernel, and sampled on the PSD bins (shifted by ``bin_offset_hz``)
    between Klipper's ``MIN_FREQ`` and ``MAX_FREQ``. Peak height is arbitrary.
    """
    measured = _windowed_on_fine_grid(freqs_hz, psd, test_max_freq_hz, sample_rate_hz)
    bins = _bins(bin_offset_hz, sample_rate_hz)
    return bins, np.interp(bins, fine_psd_grid_hz(), measured)


def klipper_resonance_psd(
    freq_hz: float,
    damping_ratio: float,
    *,
    test_max_freq_hz: float = KLIPPER_TEST_MAX_FREQ_HZ,
    bin_offset_hz: float = 0.0,
    sample_rate_hz: float = ACCELEROMETER_RATE_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """What Klipper records for one base-excited resonance: ``f |T(f)|^2`` through ``klipper_measured_psd``."""
    f0 = max(float(freq_hz), 1.0)
    z = max(float(damping_ratio), 1e-4)
    fine = fine_psd_grid_hz()
    r = fine / f0
    t2 = (1.0 + (2.0 * z * r) ** 2) / ((1.0 - r * r) ** 2 + (2.0 * z * r) ** 2)
    return klipper_measured_psd(
        fine, t2 * fine, test_max_freq_hz=test_max_freq_hz, bin_offset_hz=bin_offset_hz, sample_rate_hz=sample_rate_hz
    )


def read_damping_off_psd(reader: str, freqs_hz: np.ndarray, psd: np.ndarray) -> float | None:
    """Apply ``reader`` (``shaketune`` or ``half_power``) to a PSD as given."""
    from printsim.fea.klipper_shaper import estimate_psd_damping_ratio, estimate_shaketune_damping_ratio

    if reader == "shaketune":
        return estimate_shaketune_damping_ratio(freqs_hz, psd)
    if reader == "half_power":
        return float(estimate_psd_damping_ratio(freqs_hz, psd))
    raise ValueError(f"unknown damping reader {reader!r}; expected one of {DAMPING_READERS}")


def read_psd_damping_ratio(
    freqs_hz: np.ndarray,
    psd: np.ndarray,
    reader: DampingReader = "shaketune",
    *,
    test_max_freq_hz: float = KLIPPER_TEST_MAX_FREQ_HZ,
    sample_rate_hz: float = ACCELEROMETER_RATE_HZ,
) -> float | None:
    """The damping ratio ``reader`` reads off Klipper's record of a predicted PSD (``klipper_measured_psd``),
    averaged over where the peak falls on the bin grid (``_BIN_OFFSETS`` places one bin apart)."""
    fine = fine_psd_grid_hz()
    measured = _windowed_on_fine_grid(freqs_hz, psd, test_max_freq_hz, sample_rate_hz)
    bin_hz = klipper_bin_hz(sample_rate_hz)
    vals = []
    for j in range(_BIN_OFFSETS):
        bins = _bins(j * bin_hz / _BIN_OFFSETS, sample_rate_hz)
        v = read_damping_off_psd(reader, bins, np.interp(bins, fine, measured))
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)) if vals else None


def read_damping_ratio(
    freq_hz: float,
    damping_ratio: float,
    reader: DampingReader = "shaketune",
    *,
    test_max_freq_hz: float = KLIPPER_TEST_MAX_FREQ_HZ,
    sample_rate_hz: float = ACCELEROMETER_RATE_HZ,
) -> float | None:
    """The damping ratio ``reader`` reads off Klipper's PSD of one resonance of ``damping_ratio``."""
    fine = fine_psd_grid_hz()
    r = fine / max(float(freq_hz), 1.0)
    z = max(float(damping_ratio), 1e-4)
    t2 = (1.0 + (2.0 * z * r) ** 2) / ((1.0 - r * r) ** 2 + (2.0 * z * r) ** 2)
    return read_psd_damping_ratio(
        fine, t2 * fine, reader, test_max_freq_hz=test_max_freq_hz, sample_rate_hz=sample_rate_hz
    )


def damping_ratio_from_reading(
    reading: float,
    freq_hz: float,
    reader: DampingReader = "shaketune",
    *,
    test_max_freq_hz: float = KLIPPER_TEST_MAX_FREQ_HZ,
    sample_rate_hz: float = ACCELEROMETER_RATE_HZ,
    bounds: tuple[float, float] = (0.01, 0.22),
) -> float | None:
    """The resonance damping ratio whose Klipper PSD ``reader`` reads as ``reading`` (inverse of
    ``read_damping_ratio``). None when the reading lies outside what ``bounds`` can produce.

    The search starts where the peak's half-power width is one PSD bin (``bin / (2 f)``, 0.026 at
    30 Hz) or ``bounds[0]``, whichever is larger: a narrower peak reads as the window, and PrintSim's
    sub-bin half-power interpolation is not monotonic there. Inside, every reading rises with the
    damping ratio; the half-power one is flat at its estimator's 0.02 floor and nears its 0.25 clamp
    above about 0.22, so readings at those limits give None.
    """
    target = float(reading)
    lo_z = max(float(bounds[0]), klipper_bin_hz(sample_rate_hz) / (2.0 * max(float(freq_hz), 1.0)))

    def g(z: float) -> float:
        v = read_damping_ratio(freq_hz, z, reader, test_max_freq_hz=test_max_freq_hz, sample_rate_hz=sample_rate_hz)
        return (math.inf if v is None else v) - target

    lo, hi = math.log(lo_z), math.log(float(bounds[1]))
    if g(math.exp(lo)) > 0.0 or g(math.exp(hi)) < 0.0:
        return None
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        if g(math.exp(mid)) > 0.0:
            hi = mid
        else:
            lo = mid
    return float(math.exp(0.5 * (lo + hi)))


__all__ = [
    "ACCELEROMETER_RATE_HZ",
    "DAMPING_READERS",
    "KLIPPER_LEGACY_TEST_MAX_FREQ_HZ",
    "KLIPPER_TEST_MAX_FREQ_HZ",
    "SHAKETUNE_WIDTH_RATIO",
    "damping_ratio_from_reading",
    "fine_psd_grid_hz",
    "klipper_bin_hz",
    "klipper_measured_psd",
    "klipper_resonance_psd",
    "klipper_window_samples",
    "read_damping_off_psd",
    "read_damping_ratio",
    "read_psd_damping_ratio",
]

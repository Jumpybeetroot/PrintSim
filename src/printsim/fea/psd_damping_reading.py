"""What a damping ratio read off Klipper's resonance PSD says about the resonance, and its inverse.

A damping ratio printed by Shake&Tune, or read off a SHAPER_CALIBRATE CSV, is not the damping ratio
of the resonance. Three things sit between them:

- **Klipper's PSD window.** ``shaper_calibrate.calc_freq_response`` takes a Welch PSD with a Kaiser
  window (beta 6) over ``M = 2^ceil(log2(0.5 fs))`` samples: 2048 samples, 0.64 s and 1.5625 Hz bins
  at the ADXL345's 3200 Hz. The measured peak is the resonance convolved with the window's power
  kernel, which widens a low-frequency peak: a true 0.05 at 40 Hz reads 0.061 at half power.
- **The end of the test.** The pulse test stops at ``[resonance_tester] max_freq`` (135 Hz; 10000/75 =
  133.3 Hz in Klipper before 16b4b6b3 of 2024-12-06; Shake&Tune's FREQ_END defaults to it), so the
  upper half of a peak near it is not excited and the peak reads narrow.
- **The reader.** Shake&Tune's ``compute_mechanical_parameters`` takes the width at ``P_max / sqrt(2)``
  and turns it into a damping ratio as if it were the half-power width, so on an ideal peak it reads
  ``sqrt(sqrt(2) - 1) = 0.644`` of the damping ratio. PrintSim's ``estimate_psd_damping_ratio`` (the
  ``damping_ratio`` of a graph built from a CSV) reads the half-power width.

``klipper_resonance_psd`` builds the PSD Klipper would record for one base-excited resonance (the
pulse test's acceleration is proportional to frequency and the PSD is divided by frequency, so the
recorded shape is ``f |T(f)|^2`` with ``T`` the base-motion transmissibility), and
``damping_ratio_from_reading`` inverts a reading through it. Checked against a time-domain run of the
pulse test through Klipper's ``_psd`` in ``tests/test_psd_damping_reading.py``.

Pure NumPy: no SciPy, nothing optional (reachable from the benchmark runner and the CLI).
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
# Shake&Tune reads the peak width at P_max / sqrt(2); on an ideal peak that is this fraction of the
# half-power width (1 / (1 + x^2) = 1 / sqrt(2) at x = sqrt(sqrt(2) - 1)).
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
def _window_power_kernel(sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """``|W(df)|^2`` of Klipper's Kaiser window on a ``_FINE_STEP_HZ`` grid of offsets, summing to 1."""
    n = klipper_window_samples(sample_rate_hz)
    w = np.kaiser(n, KLIPPER_KAISER_BETA)
    half = int(round(_KERNEL_HALF_WIDTH_HZ / _FINE_STEP_HZ))
    df = np.arange(-half, half + 1) * _FINE_STEP_HZ
    phase = np.exp(-2j * np.pi * np.outer(df, np.arange(n)) / float(sample_rate_hz))
    k = np.abs(phase @ w) ** 2
    return df, k / k.sum()


def klipper_resonance_psd(
    freq_hz: float,
    damping_ratio: float,
    *,
    test_max_freq_hz: float = KLIPPER_TEST_MAX_FREQ_HZ,
    bin_offset_hz: float = 0.0,
    sample_rate_hz: float = ACCELEROMETER_RATE_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """``(freqs_hz, psd)`` Klipper records for one base-excited resonance, after its 1/f normalisation.

    The recorded shape is ``f |T(f)|^2`` up to the end of the test, convolved with the Welch window's
    power kernel and sampled on the PSD bins (shifted by ``bin_offset_hz``) between Klipper's
    ``MIN_FREQ`` and ``MAX_FREQ``. Peak height is arbitrary.
    """
    f0 = max(float(freq_hz), 1.0)
    z = max(float(damping_ratio), 1e-4)
    df, kernel = _window_power_kernel(float(sample_rate_hz))
    lo = 1.0
    hi = KLIPPER_PSD_MAX_FREQ_HZ + 2.0 * _KERNEL_HALF_WIDTH_HZ
    fine = np.arange(lo, hi, _FINE_STEP_HZ)
    r = fine / f0
    t2 = (1.0 + (2.0 * z * r) ** 2) / ((1.0 - r * r) ** 2 + (2.0 * z * r) ** 2)
    true_psd = t2 * fine * (fine <= float(test_max_freq_hz))
    # linear convolution through the FFT (the kernel is symmetric, so no flip is needed)
    n_out = fine.size + kernel.size - 1
    n_fft = 1 << (n_out - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(true_psd, n_fft) * np.fft.rfft(kernel, n_fft), n_fft)[:n_out]
    half = (kernel.size - 1) // 2
    measured = conv[half : half + fine.size]
    bin_hz = klipper_bin_hz(sample_rate_hz)
    k0 = math.ceil((KLIPPER_PSD_MIN_FREQ_HZ - bin_offset_hz) / bin_hz)
    k1 = math.floor((KLIPPER_PSD_MAX_FREQ_HZ - bin_offset_hz) / bin_hz)
    bins = np.arange(k0, k1 + 1) * bin_hz + float(bin_offset_hz)
    return bins, np.interp(bins, fine, measured)


def shaketune_damping_ratio(freqs_hz: np.ndarray, psd: np.ndarray) -> float | None:
    """Shake&Tune ``compute_mechanical_parameters`` (helpers/common_func.py, main): width at
    ``P_max / sqrt(2)`` with linear interpolation between bins, then
    ``zeta = sqrt(0.5 - sqrt(1 / (4 + 4 b^2 - b^4)))`` with ``b = width / f_peak``. None where it gives none.
    """
    f = np.asarray(freqs_hz, dtype=float)
    p = np.asarray(psd, dtype=float)
    i = int(np.argmax(p))
    fr = float(f[i])
    half = float(p[i]) / math.sqrt(2.0)
    below = np.flatnonzero(p[:i] <= half)
    above = np.flatnonzero(p[i:] <= half)
    if below.size == 0 or above.size == 0 or fr <= 0.0:
        return None
    ib = int(below[-1])
    ia = int(above[0]) + i
    f_lo = f[ib] + (half - p[ib]) * (f[ib + 1] - f[ib]) / (p[ib + 1] - p[ib])
    f_hi = f[ia - 1] + (half - p[ia - 1]) * (f[ia] - f[ia - 1]) / (p[ia] - p[ia - 1])
    b = (f_hi - f_lo) / fr
    arg = 4.0 + 4.0 * b * b - b**4
    if arg <= 0.0:
        return None
    inner = 0.5 - math.sqrt(1.0 / arg)
    return math.sqrt(inner) if inner >= 0.0 else None


def _read(reader: str, freqs: np.ndarray, psd: np.ndarray) -> float | None:
    if reader == "shaketune":
        return shaketune_damping_ratio(freqs, psd)
    if reader == "half_power":
        from printsim.fea.klipper_shaper import estimate_psd_damping_ratio

        return float(estimate_psd_damping_ratio(freqs, psd))
    raise ValueError(f"unknown damping reader {reader!r}; expected one of {DAMPING_READERS}")


def read_damping_ratio(
    freq_hz: float,
    damping_ratio: float,
    reader: DampingReader = "shaketune",
    *,
    test_max_freq_hz: float = KLIPPER_TEST_MAX_FREQ_HZ,
    sample_rate_hz: float = ACCELEROMETER_RATE_HZ,
) -> float | None:
    """The damping ratio ``reader`` reads off Klipper's PSD of a resonance of ``damping_ratio``.

    Averaged over where the peak falls on the bin grid (``_BIN_OFFSETS`` places one bin apart).
    """
    bin_hz = klipper_bin_hz(sample_rate_hz)
    vals = []
    for j in range(_BIN_OFFSETS):
        freqs, psd = klipper_resonance_psd(
            freq_hz,
            damping_ratio,
            test_max_freq_hz=test_max_freq_hz,
            bin_offset_hz=j * bin_hz / _BIN_OFFSETS,
            sample_rate_hz=sample_rate_hz,
        )
        v = _read(reader, freqs, psd)
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)) if vals else None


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
    bounds = (max(float(bounds[0]), klipper_bin_hz(sample_rate_hz) / (2.0 * max(float(freq_hz), 1.0))), bounds[1])

    def g(z: float) -> float:
        v = read_damping_ratio(
            freq_hz, z, reader, test_max_freq_hz=test_max_freq_hz, sample_rate_hz=sample_rate_hz
        )
        return (math.inf if v is None else v) - target

    lo, hi = math.log(bounds[0]), math.log(bounds[1])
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
    "klipper_bin_hz",
    "klipper_resonance_psd",
    "klipper_window_samples",
    "read_damping_ratio",
    "shaketune_damping_ratio",
]

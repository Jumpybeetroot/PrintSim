"""Usable acceleration of Kalico's belt-stretch compensation, scored on what the toolhead does.

PrintSim's own implementation of the toolhead-side rule in Kalico's ``klippy/extras/usable_accel.py``
(``recommend()``, branch ``feat/awd-equalizer-and-flatness``; ``README_AWD.md``, "Usable acceleration
on the toolhead side" and "Belt-frequency map"). Kalico is not imported at runtime;
``tests/test_kalico_usable_accel.py`` cross-checks this module against a Kalico checkout when one is
present.

The stock recommendation scores every kernel on what is sent to the motor, and PrintSim keeps it.
A belt changes what reaches the toolhead in two ways that score ignores:

* **Rounding.** The belt stretches under acceleration and throws the toolhead long, which takes
  ``2 / w^2`` off the second moment of whatever kernel the motor received (``w`` = belt resonance,
  rad/s). A kernel that already contains that stretch (``smooth_flatness``) is charged for it on the
  motor side although the toolhead never sees it.
* **Ringing.** A resonance the kernel does not quite cancel rings at ``residual * a / w^2``, which
  grows with acceleration whatever the rounding.

Both are tied to one anchor: ``smooth_mzv``, at the frequency Kalico's calibrator fits it to on the
axis PSD, at PrintSim's stock recommended acceleration for the axis, on a bed whose belt frequency is
not mapped. A kernel's usable acceleration is the highest one at which it rounds a corner no more
than the anchor does and rings no more (in microns) than the anchor does, each at its worst over the
belt-frequency error that applies to it and +/-0.02 of damping ratio. The anchor scores exactly the
stock figure; everything else is relative to it.

Simulated, not hardware-verified: one belt mode per axis, a linear belt, a drive that follows its
command.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from printsim.fea.kalico_features import (
    BELT_FREQ_MAP_RESIDUAL_SPREAD_PCT,
    FOC_INTERNAL_FF_GAIN,
    FOC_INTERNAL_FF_GAIN_RANGE,
    SECOND_MODE_AMPLITUDE_SHARE,
    SECOND_MODE_NEAR_FRACTION,
    WHOLE_CHAIN_GAIN_SHARE,
)
from printsim.fea.klipper_shaper import INVERSE_MODEL_FREQ_SPREAD, INVERSE_MODEL_SHAPER_NAMES

if TYPE_CHECKING:  # pragma: no cover
    from printsim.fea.mechatronics import WorkspaceFRFMap
    from printsim.fea.modal import ModalResult
    from printsim.schema import PrinterSpec

# Label carried by every figure this module reports.
VERIFICATION_LABEL = "simulated, not hardware-verified"

# Belt-frequency error of an unmapped bed, +/-5% (Kalico `usable_accel.DEFAULT_BED_SPREAD` and
# `shaper_defs.DEFAULT_INVERSE_MODEL_FREQ_SPREAD`, +/-12.3% before 2026-11-30; see
# `klipper_shaper.INVERSE_MODEL_FREQ_SPREAD`).
DEFAULT_BED_SPREAD: float = INVERSE_MODEL_FREQ_SPREAD
# The anchor is granted at least the residual stock shapers are designed for.
RESIDUAL_FLOOR: float = 0.05
# Uncertainty of the belt damping ratio (absolute), applied to every kernel.
DAMPING_SPREAD: float = 0.02
# Largest motor acceleration, as a multiple of the toolhead's, a window may ask for.
DEFAULT_MAX_MOTOR_ACCEL_FACTOR: float = 2.0
SPREAD_POINTS: int = 9
# smooth_flatness windows scanned, in belt periods: 0.35 .. 1.30 in 0.05 steps.
WINDOWS: tuple[float, ...] = tuple(round(0.35 + 0.05 * i, 2) for i in range(20))
# Range Kalico accepts for a fixed `smoother_window_x/_y`.
WINDOW_MIN: float = 0.30
WINDOW_MAX: float = 1.50

# Kalico `shaper_defs.get_mzv_smoother`: descending powers of tau = t / t_sm on [-1/2, 1/2].
SMOOTH_MZV_COEFFS: tuple[float, ...] = (
    -1906.717580206364,
    125.8892756660212,
    698.0200035767849,
    -37.75923018121473,
    -62.18762409216703,
    1.57172781617736,
    1.713117990217123,
)
SMOOTH_MZV_WINDOW: float = 0.95625  # t_sm * f

# Kalico's calibrator, as it fits `smooth_mzv` (`shaper_calibrate.fit_shaper`).
FIT_TEST_DAMPING_RATIOS: tuple[float, ...] = (0.075, 0.1, 0.15)
FIT_MIN_FREQ_HZ: float = 20.0  # smooth_mzv min_freq
FIT_MAX_FREQ_HZ: float = 150.0  # MAX_SHAPER_FREQ
FIT_FREQ_STEP_HZ: float = 0.2
FIT_MAX_PSD_FREQ_HZ: float = 200.0  # MAX_FREQ
FIT_SCV_MM_S: float = 5.0
FIT_SMOOTHING_ACCEL_MM_S2: float = 5000.0
_VIBR_THRESHOLD_MIN_FREQ_HZ = 5.0
_VIBR_THRESHOLD_DIVISOR = 33.3
_ESTIMATE_POINTS = 1000

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

# A smoother kernel: polynomial coefficients in descending powers of tau = t / t_sm on [-1/2, 1/2],
# and the window t_sm in seconds. The kernel is w(t) = P(t / t_sm) / t_sm.
Kernel = tuple[tuple[float, ...], float]


def smooth_mzv_kernel(freq_hz: float) -> Kernel:
    """Kalico ``smooth_mzv`` tuned to ``freq_hz``."""
    return SMOOTH_MZV_COEFFS, SMOOTH_MZV_WINDOW / float(freq_hz)


def smooth_flatness_kernel(freq_hz: float, damping_ratio: float, window: float) -> Kernel:
    """Kalico ``smooth_flatness`` with its smoothing window ``window`` (belt periods).

    The belt's inverse ``1 + (2 zeta / w) D + D^2 / w^2`` applied to the sextic bell
    ``(35/16)(1 - 4 tau^2)^3``; in tau units ``w t_sm = 2 pi window``.
    """
    alpha = float(window)
    scale = 35.0 / 16.0
    inv_w2 = 1.0 / ((2.0 * math.pi * alpha) ** 2)
    damp_c = float(damping_ratio) / (math.pi * alpha)
    coeffs = (
        scale * -64.0,
        scale * (-384.0 * damp_c),
        scale * (48.0 - 1920.0 * inv_w2),
        scale * (192.0 * damp_c),
        scale * (-12.0 + 576.0 * inv_w2),
        scale * (-24.0 * damp_c),
        scale * (1.0 - 24.0 * inv_w2),
    )
    return coeffs, alpha / float(freq_hz)


def _kernel_at(kernel: Kernel, t: np.ndarray) -> np.ndarray:
    coeffs, t_sm = kernel
    return np.polyval(coeffs, t / t_sm) / t_sm


def kernel_moments(kernel: Kernel, points: int = 2001) -> tuple[float, float]:
    """(second central moment in s^2, L1 norm) of a kernel normalised to unit area.

    The L1 norm is the worst-case motor acceleration as a multiple of the toolhead's, reached on
    back-to-back short moves.
    """
    _, t_sm = kernel
    t = np.linspace(-0.5 * t_sm, 0.5 * t_sm, points)
    dt = float(t[1] - t[0])
    w = _kernel_at(kernel, t)
    w = w / float(_trapz(w, dx=dt))
    mean = float(_trapz(t * w, dx=dt))
    second = float(_trapz((t - mean) ** 2 * w, dx=dt))
    return second, float(_trapz(np.abs(w), dx=dt))


def _min_step_velocity(damping_ratio: float) -> float:
    """Magnitude of the most negative velocity (per unit omega) of an underdamped unit step response.

    The velocity is ``exp(-d x) sin(x) / sqrt(1 - zeta^2)`` with ``x = omega_d t`` and
    ``d = zeta / sqrt(1 - zeta^2)``; its first minimum is at ``x = pi + acos(zeta)``, where it is
    ``-exp(-d (pi + acos(zeta)))``.
    """
    zeta = float(damping_ratio)
    d = zeta / math.sqrt(1.0 - zeta * zeta)
    return math.exp(-d * (math.pi + math.acos(zeta)))


def _step_response(t: np.ndarray, omega: np.ndarray, damping_ratio: float) -> np.ndarray:
    """Underdamped unit step response, one row per natural frequency ``omega`` (rad/s)."""
    t = np.maximum(t, 0.0)
    omega = np.asarray(omega, dtype=float)[:, None]
    phase = math.acos(damping_ratio)
    omega_d = omega * math.sqrt(1.0 - damping_ratio**2)
    return 1.0 - np.exp(-damping_ratio * omega * t) * np.sin(omega_d * t + phase) / math.sin(phase)


def residual_vibration_many(
    kernels: Sequence[Kernel], damping_ratio: float, freqs_hz: Sequence[float] | np.ndarray
) -> np.ndarray:
    """`residual_vibration_dampings` at one damping ratio (shape kernels x freqs)."""
    return residual_vibration_dampings(kernels, (damping_ratio,), freqs_hz)[0]


def residual_vibration_dampings(
    kernels: Sequence[Kernel], damping_ratios: Sequence[float], freqs_hz: Sequence[float] | np.ndarray
) -> np.ndarray:
    """Residual vibration of each kernel on resonances at ``freqs_hz`` (shape dampings x kernels x freqs).

    The step response of each resonance is smoothed by the kernel, and its largest backswing velocity
    is compared with that of the unshaped step: Kalico's ``shaper_calibrate.estimate_smoother``. Each
    kernel at each damping ratio is one Kalico call: the time grid (1000 points from ``-t_sm`` to
    ``t_sm / 2 + max(1.5 / f, 2 t_sm)`` per frequency, its ``span / 1000`` step, and the kernel samples
    that call shares across its frequencies) is the same, so the two agree to rounding. The grid and
    the kernel taps do not depend on the damping ratio and are built once; the convolutions of all
    kernels run as one FFT batch. A frequency of 0 or below scores 1.
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    n_k = len(kernels)
    out = np.ones((len(damping_ratios), n_k, freqs.size), dtype=float)
    positive = freqs > 0.0
    f = freqs[positive]
    if f.size == 0 or n_k == 0:
        return out
    n_t = _ESTIMATE_POINTS
    t_sm = np.array([float(k[1]) for k in kernels])[:, None]  # (K, 1)
    hst = 0.5 * t_sm
    t_start = -t_sm
    t_end = hst + np.maximum(1.5 / f[None, :], 2.0 * t_sm)  # (K, F)
    time = (t_end[..., None] - t_start[..., None]) * np.linspace(0.0, 1.0, n_t) + t_start[..., None]
    dt = (time[..., -1] - time[..., 0]) / n_t  # (K, F)
    inside = (time >= -hst[..., None]) & (time <= hst[..., None])
    w = np.zeros_like(time)
    for i, kernel in enumerate(kernels):
        w[i] = np.where(inside[i], _kernel_at(kernel, np.where(inside[i], time[i], 0.0)), 0.0)
    norms = np.sum(w * dt[..., None], axis=-1)
    # Kernel samples each Kalico call shares across its frequencies
    lo = np.count_nonzero(time < -hst[..., None], axis=-1).min(axis=-1)  # (K,)
    hi = np.count_nonzero(time <= hst[..., None], axis=-1).max(axis=-1)
    width = hi - lo
    l_max = int(width.max())
    taps = np.zeros((n_k, f.size, l_max), dtype=float)
    for i in range(n_k):
        taps[i, :, : width[i]] = w[i, :, lo[i] : hi[i]] * (dt[i] / norms[i])[:, None]
    omega = 2.0 * math.pi * f
    n_fft = 1 << int(math.ceil(math.log2(n_t + l_max - 1)))
    taps_fft = np.fft.rfft(taps, n_fft)
    # Valid convolution samples start at index width - 1 (Kalico's sliding window)
    valid = np.arange(n_t - 1)[None, None, :] >= (width - 1)[:, None, None]
    t_pos = np.maximum(time, 0.0)
    omega_t = omega[None, :, None] * t_pos  # (K, F, N)
    scale = (omega[None, :] * dt)[..., None]
    for j, zeta in enumerate(damping_ratios):
        zeta = float(zeta)
        phase = math.acos(zeta)
        # Underdamped unit step response (as `_step_response`), all kernels at once
        step = 1.0 - np.exp(-zeta * omega_t) * np.sin(math.sqrt(1.0 - zeta * zeta) * omega_t + phase) / math.sin(phase)
        full = np.fft.irfft(np.fft.rfft(step, n_fft) * taps_fft, n_fft)[..., :n_t]
        velocity = np.where(valid, np.diff(full, axis=-1) / scale, np.inf)
        out[j][:, positive] = -velocity.min(axis=-1) / _min_step_velocity(zeta)
    return out


def residual_vibration(kernel: Kernel, damping_ratio: float, freqs_hz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Residual vibration a kernel leaves on resonances at ``freqs_hz`` (``residual_vibration_many``)."""
    return residual_vibration_many([kernel], damping_ratio, freqs_hz)[0]


def spread_shifts(spread: float) -> list[float]:
    """Symmetric fractional frequency shifts covering +/-spread (``SPREAD_POINTS`` of them)."""
    spread = abs(float(spread))
    if spread <= 0.0:
        return [0.0]
    half = SPREAD_POINTS // 2
    return [spread * (i - half) / half for i in range(SPREAD_POINTS)]


def toolhead_rounding(second_moment_s2: float, plant_freq_hz: float, spread: float) -> float:
    """Worst toolhead-side second moment (s^2) over the belt-frequency error.

    The belt takes ``2 / w^2`` off the motor-side second moment; a kernel whose own stretch term is
    off leaves the difference, in either direction.
    """
    worst = 0.0
    for shift in spread_shifts(spread):
        omega = 2.0 * math.pi * plant_freq_hz * (1.0 + shift)
        worst = max(worst, abs(second_moment_s2 - 2.0 / (omega * omega)))
    return worst


def worst_residuals(
    kernels: Sequence[Kernel],
    plant_freq_hz: float,
    damping_ratio: float,
    spread: float,
    damping_spread: float = DAMPING_SPREAD,
) -> np.ndarray:
    """Worst residual of each kernel over the frequency error and the damping error (one batch)."""
    freqs = np.array([plant_freq_hz * (1.0 + s) for s in spread_shifts(spread)])
    dampings = sorted({max(0.005, damping_ratio - damping_spread), damping_ratio, damping_ratio + damping_spread})
    return residual_vibration_dampings(kernels, dampings, freqs).max(axis=-1).max(axis=0)


def worst_residual(
    kernel: Kernel,
    plant_freq_hz: float,
    damping_ratio: float,
    spread: float,
    damping_spread: float = DAMPING_SPREAD,
) -> float:
    """Worst residual vibration (fraction of the belt stretch) over the frequency and damping errors."""
    return float(worst_residuals([kernel], plant_freq_hz, damping_ratio, spread, damping_spread)[0])


def score_kernels(
    kernels: Sequence[Kernel],
    plant_freq_hz: float,
    damping_ratio: float,
    spread: float,
    damping_spread: float = DAMPING_SPREAD,
) -> list[dict[str, float]]:
    """Toolhead-side figures of each kernel against a belt at ``plant_freq_hz``."""
    residuals = worst_residuals(kernels, plant_freq_hz, damping_ratio, spread, damping_spread)
    out = []
    for kernel, residual in zip(kernels, residuals):
        second, l1 = kernel_moments(kernel)
        out.append(
            {
                "rounding": toolhead_rounding(second, plant_freq_hz, spread),
                "residual": float(residual),
                "motor_accel_factor": max(1.0, l1),
                "spread": float(spread),
            }
        )
    return out


def score_kernel(
    kernel: Kernel,
    plant_freq_hz: float,
    damping_ratio: float,
    spread: float,
    damping_spread: float = DAMPING_SPREAD,
) -> dict[str, float]:
    """Toolhead-side figures of one kernel against a belt at ``plant_freq_hz``."""
    return score_kernels([kernel], plant_freq_hz, damping_ratio, spread, damping_spread)[0]


def usable_vs_anchor(anchor: dict[str, float], anchor_accel: float, candidate: dict[str, float]) -> dict[str, Any]:
    """Usable acceleration of ``candidate`` relative to the anchor (both ``score_kernel`` results)."""
    allowance = max(anchor["residual"], RESIDUAL_FLOOR)
    rounding_accel = anchor_accel * anchor["rounding"] / max(candidate["rounding"], 1e-12)
    ring_accel = anchor_accel * allowance / max(candidate["residual"], 1e-4)
    accel = min(rounding_accel, ring_accel)
    return {
        "accel": accel,
        "rounding_accel": rounding_accel,
        "ring_accel": ring_accel,
        "limit": "rounding" if rounding_accel <= ring_accel else "ringing",
        "gain": accel / anchor_accel if anchor_accel > 0.0 else 0.0,
    }


@lru_cache(maxsize=64)
def window_scores(
    plant_freq_hz: float,
    damping_ratio: float,
    spread: float,
    windows: tuple[float, ...] = WINDOWS,
    damping_spread: float = DAMPING_SPREAD,
) -> tuple[dict[str, float], ...]:
    """``score_kernels`` of ``smooth_flatness`` at each window (cached: they do not depend on the anchor)."""
    kernels = [smooth_flatness_kernel(plant_freq_hz, damping_ratio, w) for w in windows]
    return tuple(score_kernels(kernels, plant_freq_hz, damping_ratio, spread, damping_spread))


def stretch_comp_recommendation(
    plant_freq_hz: float,
    damping_ratio: float,
    anchor_kernel: Kernel,
    anchor_accel: float,
    *,
    bed_spread: float = DEFAULT_BED_SPREAD,
    mapped_spread: float | None = None,
    damping_spread: float = DAMPING_SPREAD,
    max_motor_accel_factor: float = DEFAULT_MAX_MOTOR_ACCEL_FACTOR,
    windows: Sequence[float] = WINDOWS,
    anchor_score: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Usable acceleration of the best ``smooth_flatness`` window against the anchor.

    The anchor, a fixed kernel, sees the whole bed spread; the stretch-compensating kernel sees
    ``mapped_spread`` (what a belt-frequency map leaves), or the whole bed when that is ``None``.
    ``best`` is the window with the highest usable acceleration whose motor acceleration factor is
    within ``max_motor_accel_factor`` and which beats the anchor, or ``None``.
    """
    if plant_freq_hz <= 0.0 or anchor_accel <= 0.0:
        raise ValueError("plant frequency and anchor acceleration must be positive")
    comp_spread = bed_spread if mapped_spread is None else mapped_spread
    ref = anchor_score or score_kernel(anchor_kernel, plant_freq_hz, damping_ratio, bed_spread, damping_spread)
    result: dict[str, Any] = {
        "plant_freq_hz": plant_freq_hz,
        "damping_ratio": damping_ratio,
        "bed_spread": bed_spread,
        "mapped_spread": mapped_spread,
        "anchor_accel": anchor_accel,
        "anchor": ref,
        # Ringing the anchor allows, in microns at the anchor acceleration (mm/s^2 / (rad/s)^2 = mm)
        "ring_allowance_um": max(ref["residual"], RESIDUAL_FLOOR)
        * anchor_accel
        / (2.0 * math.pi * plant_freq_hz) ** 2
        * 1e3,
        "windows": [],
        "best": None,
    }
    scores = window_scores(plant_freq_hz, damping_ratio, comp_spread, tuple(windows), damping_spread)
    for window, cand in zip(windows, scores):
        row: dict[str, Any] = dict(cand, window=float(window))
        row.update(usable_vs_anchor(ref, anchor_accel, cand))
        row["within_motor_limit"] = cand["motor_accel_factor"] <= max_motor_accel_factor + 1e-9
        result["windows"].append(row)
        if (
            row["within_motor_limit"]
            and row["gain"] > 1.0
            and (result["best"] is None or row["accel"] > result["best"]["accel"])
        ):
            result["best"] = row
    return result


# ---------------------------------------------------------------------------------------------
# The anchor's frequency: smooth_mzv as Kalico's calibrator fits it to the axis PSD
# ---------------------------------------------------------------------------------------------


def compute_smooth_mzv_unit_response() -> tuple[np.ndarray, np.ndarray]:
    """Worst residual of ``smooth_mzv`` tuned to 1 Hz over 0-10 Hz, across the fit damping ratios.

    Time scales with the tuning, so the fit reads every tuning off this one curve. About 70 ms; the
    result is stored in `_smooth_mzv_unit_table` (`scripts/gen_smooth_mzv_unit_table.py`).
    """
    bins = np.arange(0.0, 10.0, 0.01)
    kernel = smooth_mzv_kernel(1.0)
    vals = np.zeros_like(bins)
    for zeta in FIT_TEST_DAMPING_RATIOS:
        vals = np.maximum(vals, residual_vibration(kernel, zeta, bins))
    return bins, vals


@lru_cache(maxsize=1)
def _smooth_mzv_unit_response() -> tuple[np.ndarray, np.ndarray]:
    """`compute_smooth_mzv_unit_response`, read from its stored table."""
    from printsim.fea._smooth_mzv_unit_table import SMOOTH_MZV_UNIT_RESIDUAL

    return np.arange(0.0, 10.0, 0.01), np.array(SMOOTH_MZV_UNIT_RESIDUAL, dtype=float)


def _smoothing_integrals(kernel: Kernel) -> tuple[float, float, float, float, float]:
    """Kalico ``_calc_smoother_integrals``: (int t^2 w, int_{t>=0} t w, int_{t>=0} t^2 w, int_{t<0} t w, int_{t<0} t^2 w)."""
    _, t_sm = kernel
    t = np.linspace(-0.5 * t_sm, 0.5 * t_sm, 100)
    dt = float(t[1] - t[0])
    w = _kernel_at(kernel, -t)
    w = w / float(_trapz(w, dx=dt))
    t = t - float(_trapz(t * w, dx=dt))
    tw = t * w
    t2w = t * tw
    pos = t >= 0
    neg = t < 0
    return (
        float(_trapz(t2w, dx=dt)),
        float(_trapz(tw[pos], dx=dt)),
        float(_trapz(t2w[pos], dx=dt)),
        float(_trapz(tw[neg], dx=dt)),
        float(_trapz(t2w[neg], dx=dt)),
    )


def _smoothing_from_integrals(
    integrals: tuple[float, float, float, float, float], accel_mm_s2: float, scv_mm_s: float
) -> float:
    i_180, jp1, jp2, jn1, jn2 = integrals
    half_accel = 0.5 * float(accel_mm_s2)
    offset_90_x = scv_mm_s * jp1 + half_accel * jp2
    offset_90_y = scv_mm_s * jn1 - half_accel * jn2
    return max(math.hypot(offset_90_x, offset_90_y), abs(half_accel * i_180))


def kernel_smoothing_mm(kernel: Kernel, accel_mm_s2: float = FIT_SMOOTHING_ACCEL_MM_S2, scv_mm_s: float = FIT_SCV_MM_S) -> float:
    """Corner smoothing (mm) Kalico's calibrator scores a kernel by (``_get_smoother_smoothing``)."""
    return _smoothing_from_integrals(_smoothing_integrals(kernel), accel_mm_s2, scv_mm_s)


@lru_cache(maxsize=1)
def _smooth_mzv_unit_integrals() -> tuple[float, float, float, float, float]:
    """`_smoothing_integrals` of ``smooth_mzv`` tuned to 1 Hz. Tuning to ``f`` only rescales time, so the
    t-weighted integrals scale as ``1 / f`` and the t^2-weighted ones as ``1 / f^2``."""
    return _smoothing_integrals(smooth_mzv_kernel(1.0))


def _smooth_mzv_smoothing_mm(freq_hz: float) -> float:
    i_180, jp1, jp2, jn1, jn2 = _smooth_mzv_unit_integrals()
    s1, s2 = 1.0 / freq_hz, 1.0 / (freq_hz * freq_hz)
    return _smoothing_from_integrals(
        (i_180 * s2, jp1 * s1, jp2 * s2, jn1 * s1, jn2 * s2), FIT_SMOOTHING_ACCEL_MM_S2, FIT_SCV_MM_S
    )


def fit_smooth_mzv_freq_hz(freqs_hz: Sequence[float] | np.ndarray, psd: Sequence[float] | np.ndarray) -> float:
    """Frequency Kalico's calibrator would tune ``smooth_mzv`` to on this PSD.

    Test frequencies 20-150 Hz in 0.2 Hz steps; remaining vibrations above Kalico's rising threshold,
    ``f^2``-weighted; the lowest-score frequency within 1.2x (or +0.0075) of the least vibration.
    """
    f = np.asarray(freqs_hz, dtype=float)
    p = np.asarray(psd, dtype=float)
    keep = f <= FIT_MAX_PSD_FREQ_HZ
    f, p = f[keep], p[keep]
    bins, unit_vals = _smooth_mzv_unit_response()
    nz = f > 0.0
    threshold = float(np.max(p[nz] / f[nz])) * (f + _VIBR_THRESHOLD_MIN_FREQ_HZ) / _VIBR_THRESHOLD_DIVISOR
    f2 = f * f
    all_vibrations = float(np.sum(p * f2))
    test_freqs = np.arange(FIT_MIN_FREQ_HZ, FIT_MAX_FREQ_HZ, FIT_FREQ_STEP_HZ)
    rows: list[tuple[float, float, float]] = []  # (freq, vibrations, score), high to low frequency
    best: tuple[float, float, float] | None = None
    for test_freq in test_freqs[::-1]:
        vals = np.interp(f, bins * test_freq, unit_vals)
        vibr = float(np.sum(np.maximum(vals * p - threshold, 0.0) * f2)) / all_vibrations
        smoothing = _smooth_mzv_smoothing_mm(float(test_freq))
        score = smoothing * (2.0 * vibr**1.5 + 0.2 * vibr + 0.001 + 0.002 * smoothing)
        row = (float(test_freq), vibr, score)
        rows.append(row)
        if best is None or best[1] > vibr:
            best = row
    assert best is not None
    selected = best
    for row in rows[::-1]:
        if row[2] < selected[2] and (row[1] < best[1] * 1.2 or row[1] < best[1] + 0.0075):
            selected = row
    return selected[0]


def estimate_resonance(
    freqs_hz: Sequence[float] | np.ndarray,
    psd: Sequence[float] | np.ndarray,
    min_freq_hz: float = 5.0,
    max_freq_hz: float = 200.0,
) -> tuple[float | None, float | None]:
    """(frequency, damping ratio) of the strongest PSD peak, as Kalico's calibrator reads them.

    Parabolic interpolation of the peak bin, and the half-power (-3 dB) width for the damping ratio.
    ``(None, None)`` without a usable peak; the damping alone is ``None`` when a half-power point
    falls outside the data.
    """
    f = np.asarray(freqs_hz, dtype=float)
    p = np.asarray(psd, dtype=float)
    band = np.nonzero((f >= min_freq_hz) & (f <= max_freq_hz))[0]
    if band.size < 3:
        return None, None
    k = int(band[int(np.argmax(p[band]))])
    peak = float(p[k])
    if peak <= 0.0:
        return None, None
    freq = float(f[k])
    if 0 < k < p.size - 1:
        y0, y1, y2 = float(p[k - 1]), peak, float(p[k + 1])
        curvature = y0 - 2.0 * y1 + y2
        if curvature < 0.0:
            offset = 0.5 * (y0 - y2) / curvature
            freq += offset * float(f[k + 1] - f[k])
            peak = y1 - 0.25 * (y0 - y2) * offset
    half = 0.5 * peak

    def half_power_point(step: int) -> float | None:
        i = k
        while 0 <= i + step < p.size and min_freq_hz <= f[i + step] <= max_freq_hz:
            if p[i + step] <= half:
                f0, f1, p0, p1 = float(f[i]), float(f[i + step]), float(p[i]), float(p[i + step])
                return f0 + (f1 - f0) * (p0 - half) / (p0 - p1) if p0 != p1 else f1
            i += step
        return None

    lo, hi = half_power_point(-1), half_power_point(1)
    if lo is None or hi is None or freq <= 0.0:
        return freq, None
    return freq, max(0.0, (hi - lo) / (2.0 * freq))


def recommend_from_psd(
    freqs_hz: Sequence[float] | np.ndarray,
    psd: Sequence[float] | np.ndarray,
    anchor_accel: float,
    *,
    mapped_spread: float | None = None,
    bed_spread: float = DEFAULT_BED_SPREAD,
    max_motor_accel_factor: float = DEFAULT_MAX_MOTOR_ACCEL_FACTOR,
) -> dict[str, Any]:
    """The rule on a measured PSD, the way Kalico's ``SHAPER_CALIBRATE USABLE_ACCEL=1`` runs it.

    The anchor is ``smooth_mzv`` fitted to the PSD at ``anchor_accel``; the belt frequency and
    damping ratio are read off the PSD peak (damping clamped to 0.01-0.3, 0.05 when unreadable).
    """
    plant, zeta = estimate_resonance(freqs_hz, psd)
    if plant is None:
        raise ValueError("no resonance peak in the PSD")
    zeta = min(0.3, max(0.01, 0.05 if zeta is None else zeta))
    anchor_freq = fit_smooth_mzv_freq_hz(freqs_hz, psd)
    result = stretch_comp_recommendation(
        plant,
        zeta,
        smooth_mzv_kernel(anchor_freq),
        anchor_accel,
        bed_spread=bed_spread,
        mapped_spread=mapped_spread,
        max_motor_accel_factor=max_motor_accel_factor,
    )
    result["anchor_freq_hz"] = anchor_freq
    return result


# ---------------------------------------------------------------------------------------------
# A machine spec
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class UsableAccelSettings:
    """Inputs of the usable-acceleration figures, resolved from ``spec.kinematics`` and gantry/toolhead sensors."""

    belt_freq_map: bool = False
    map_residual_spread: float = BELT_FREQ_MAP_RESIDUAL_SPREAD_PCT / 100.0
    bed_spread_source: str = "workspace"
    bed_spread: float = DEFAULT_BED_SPREAD
    window: float | None = None  # None = scan for the best window
    max_motor_accel_factor: float = DEFAULT_MAX_MOTOR_ACCEL_FACTOR
    drive_type: str = "open_loop_stepper"
    ff_source: str = "internal"
    architecture: str = "corexy"
    smart_idler_encoder: bool = False
    awd_diff_encoder_telemetry: bool = False
    load_cell_tensioner: bool = False
    linear_axis_encoders: bool = False
    tmd_mass_g: float = 0.0
    tmd_target: str = "belt_mode"

    @classmethod
    def from_spec(cls, spec: PrinterSpec) -> UsableAccelSettings:
        from printsim.fea.kalico_features import (
            LINEAR_ENCODER_CARTESIAN_FOC_MAP_RESIDUAL_CAP_PCT,
            LINEAR_ENCODER_COREXY_MAP_RESIDUAL_CAP_PCT,
            LOAD_CELL_TENSIONER_MAP_RESIDUAL_CAP_PCT,
            SMART_IDLER_MAP_RESIDUAL_CAP_PCT,
        )

        kin = spec.kinematics
        g = spec.gantry
        th = spec.toolhead
        window = kin.smoother_window_belt_periods
        res_pct = float(kin.belt_freq_map_residual_spread_pct)
        is_foc = str(kin.drive_type) in ("foc_servo", "closed_loop_stepper")
        is_awd_foc = str(getattr(g, "drive_mode", "2wd")) == "awd" and is_foc
        # Smart Idler pods apply to 2WD/open-loop builds; 4-motor AWD FOC uses awd_diff_encoder_telemetry
        # (which receives 0% unmeasured map-residual credit until hardware measurements replace the assumption).
        smart_idler = bool(getattr(g, "smart_idler_encoder", False)) and not is_awd_foc
        awd_diff_telem = bool(getattr(g, "awd_diff_encoder_telemetry", False)) and is_awd_foc
        load_cell = bool(getattr(g, "load_cell_tensioner", False))
        linear_enc = bool(getattr(g, "linear_axis_encoders", False))
        is_decoupled = str(spec.architecture) in ("box_cartesian", "cartesian_bedslinger")

        if bool(kin.belt_freq_map):
            if load_cell:
                res_pct = min(res_pct, LOAD_CELL_TENSIONER_MAP_RESIDUAL_CAP_PCT)
            if smart_idler:
                res_pct = min(res_pct, SMART_IDLER_MAP_RESIDUAL_CAP_PCT)
            if linear_enc:
                lin_cap = (
                    LINEAR_ENCODER_CARTESIAN_FOC_MAP_RESIDUAL_CAP_PCT
                    if (is_decoupled and is_foc)
                    else LINEAR_ENCODER_COREXY_MAP_RESIDUAL_CAP_PCT
                )
                res_pct = min(res_pct, lin_cap)

        return cls(
            belt_freq_map=bool(kin.belt_freq_map),
            map_residual_spread=res_pct / 100.0,
            bed_spread_source=str(kin.belt_freq_bed_spread),
            bed_spread=float(kin.belt_freq_bed_spread_pct) / 100.0,
            window=None if window == "auto" else float(window),
            max_motor_accel_factor=float(kin.smoother_max_motor_accel_factor),
            drive_type=str(kin.drive_type),
            ff_source=str(kin.foc_ff_source),
            architecture=str(spec.architecture),
            smart_idler_encoder=smart_idler,
            awd_diff_encoder_telemetry=awd_diff_telem,
            load_cell_tensioner=load_cell,
            linear_axis_encoders=linear_enc,
            tmd_mass_g=max(0.0, float(getattr(th, "tmd_mass_g", 0.0) or 0.0)),
            tmd_target=str(getattr(th, "tmd_target", "belt_mode")),
        )

    @property
    def is_foc(self) -> bool:
        return self.drive_type in ("foc_servo", "closed_loop_stepper")

    @property
    def drive_follows_command(self) -> bool:
        """Whether the drive follows a stretch-compensating motor command (README_AWD.md, feedforward)."""
        if not self.is_foc:
            return True
        return self.ff_source == "host_table" and self.architecture in ("corexy", "box_cartesian", "cartesian_bedslinger")


def workspace_spread(workspace_frf: WorkspaceFRFMap | None, axis: str) -> float | None:
    """+/- spread of PrintSim's workspace frequency grid for ``axis``, Kalico's way: (max - min) / (max + min)."""
    if workspace_frf is None:
        return None
    grid = workspace_frf.freq_x_grid_hz if axis.upper() == "X" else workspace_frf.freq_y_grid_hz
    vals = [float(v) for row in grid for v in row if float(v) > 0.0]
    if not vals:
        return None
    return (max(vals) - min(vals)) / (max(vals) + min(vals))


def belt_span_spread(assembly: Any, axis: str, grid_n: int = 11) -> float | None:
    """+/- spread of drive stiffness frequency f ~ sqrt(k_drive) over a (grid_n x grid_n) bed grid.

    Evaluates ``compute_drive_stiffness_details_n_per_m`` across 5-95% bed coordinates, giving the
    quasi-static belt-span frequency spread ``(f_max - f_min) / (f_max + f_min)`` independently of
    the structural heuristic in ``compute_workspace_frf_map``. Default ``grid_n=11`` captures off-corner
    stiffness peaks (e.g. ``u ~ 0.23, v ~ 0.95``) to within ~0.02 pp of a 21x21 sweep.
    """
    if assembly is None or getattr(assembly.spec, "architecture", None) not in (
        "corexy",
        "box_cartesian",
        "cartesian_bedslinger",
    ):
        return None
    from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m

    coords = np.linspace(0.05, 0.95, max(2, int(grid_n)), dtype=float)
    freqs: list[float] = []
    ax = axis.upper()
    for u in coords:
        for v in coords:
            k_drv = float(
                compute_drive_stiffness_details_n_per_m(assembly, ax, u_rel=float(u), v_rel=float(v))[
                    "k_drive_n_m"
                ]
            )
            if k_drv > 0.0:
                freqs.append(math.sqrt(k_drv))
    if len(freqs) < 2:
        return None
    f_min, f_max = min(freqs), max(freqs)
    if f_max + f_min <= 0.0:
        return None
    return (f_max - f_min) / (f_max + f_min)


def resolve_bed_spread(
    settings: UsableAccelSettings,
    workspace: float | None,
    belt_span: float | None = None,
) -> float:
    """Belt-frequency error an unmapped bed leaves, per ``belt_freq_bed_spread``."""
    if settings.bed_spread_source == "belt_span" and belt_span is not None:
        return belt_span
    if settings.bed_spread_source == "workspace" and workspace is not None:
        return workspace
    if settings.bed_spread_source == "larger" and workspace is not None:
        return max(workspace, settings.bed_spread)
    return settings.bed_spread


# ---------------------------------------------------------------------------------------------
# Belt stiffness at large deflection
# ---------------------------------------------------------------------------------------------

# Klipper's resonance test drives the axis at 75 mm/s^2 per Hz (resonance_tester accel_per_hz):
# the tension swing a calibration measures the belt frequency at.
KLIPPER_TEST_ACCEL_PER_HZ_MM_S2: float = 75.0


def large_deflection_shift(
    assembly: Any,
    axis: str,
    rec: Any,
    accel_mm_s2: float,
    _cache: dict[float, float] | None = None,
) -> dict[str, Any] | None:
    """Axis-frequency shift between the resonance test and a move at ``accel_mm_s2``.

    The belt's stiffness depends on its tension (cord crimp, pulley-wrap bending, catenary sag:
    `kinematics.solvers.compute_drive_stiffness_details_n_per_m` with the belt at another
    pretension). Under acceleration ``a`` the branches pulling the toolhead gain and the others lose
    ``m a / n`` of tension (``m`` the axis' moving mass, ``n`` its belt branches: 4 on CoreXY, 2 on
    a Cartesian belt). Half the branches then sit at each tension, the belt's share of the axis
    compliance scales with the mean of their small-signal stiffnesses, and the axis mode moves with
    the square root. The reference is the tension swing of Klipper's own test, 75 mm/s^2 per Hz.
    A branch whose tension reaches zero goes slack and carries nothing. Negative = softer. ``None``
    on a delta or without an assembly.
    """
    if assembly is None or rec is None:
        return None
    spec = assembly.spec
    if spec.architecture not in ("corexy", "box_cartesian", "cartesian_bedslinger"):
        return None
    if spec.architecture in ("box_cartesian", "cartesian_bedslinger") and (
        (axis.upper() == "X" and getattr(spec.gantry, "x_drive_kind", "belt") == "linear_motor")
        or (axis.upper() == "Y" and getattr(spec.gantry, "y_drive_kind", "belt") == "linear_motor")
    ):
        return None
    from printsim.fea.components import belt_operating_pretension_n, operating_belt
    from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m

    cache = {} if _cache is None else _cache
    t0 = max(float(belt_operating_pretension_n(spec)), 0.25)
    n_branch = 4.0 if spec.architecture == "corexy" else 2.0
    mass = max(float(rec.moving_mass_kg), 1e-3)
    share = min(1.0, max(0.0, float((rec.compliance_share_pct or {}).get("belt", 0.0)) / 100.0))

    def k_at(tension: float) -> float:
        if tension <= 0.25:
            return 0.0  # slack
        key = round(tension / t0, 4)
        if key not in cache:
            belt = operating_belt(spec, key)
            cache[key] = float(
                compute_drive_stiffness_details_n_per_m(assembly, axis.upper(), belt_override=belt)["k_belt_subsystem_n_m"]
            )
        return cache[key]

    k0 = max(k_at(t0), 1e-9)

    def rel_compliance(accel: float) -> tuple[float, float, bool]:
        d_t = mass * accel * 1e-3 / n_branch
        k_tight, k_slack = k_at(t0 + d_t), k_at(t0 - d_t)
        k_mean = 0.5 * (k_tight + k_slack)
        return (1.0 - share) + share * k0 / max(k_mean, 1e-9), d_t, k_slack <= 0.0

    a_test = KLIPPER_TEST_ACCEL_PER_HZ_MM_S2 * float(rec.effective_freq_hz)
    c_test, dt_test, _ = rel_compliance(a_test)
    c_move, dt_move, slack = rel_compliance(max(float(accel_mm_s2), 0.0))
    shift = math.sqrt(c_test / c_move) - 1.0
    return {
        "shift": shift,
        "pretension_n": round(t0, 2),
        "test_accel_mm_s2": round(a_test, 0),
        "test_tension_swing_n": round(dt_test, 2),
        "accel_mm_s2": round(float(accel_mm_s2), 0),
        "tension_swing_n": round(dt_move, 2),
        "belt_compliance_share_pct": round(100.0 * share, 1),
        "branch_goes_slack": bool(slack),
    }


# A belt tensioned on a cold frame, then run hot (Kalico session's heat question).
HEAT_SET_TEMP_C: float = 22.0
HEAT_CHECK_TEMPS_C: tuple[float, ...] = (60.0, 85.0)
# Community pluck measurement on one machine: 198 Hz cold, 237 Hz at 65 C, 259 Hz at 85 C
# (Monolith Discord, https://discord.com/channels/1227971059764953230/1227971061023506485/1571263058003628093).
# Not a controlled test; belt, span and frame unknown. Tension goes as the pluck frequency squared.
PLUCK_REFERENCE_HZ: tuple[tuple[float, float], ...] = ((HEAT_SET_TEMP_C, 198.0), (65.0, 237.0), (85.0, 259.0))
HEAT_LOW_TENSION_RATIOS: tuple[float, ...] = (0.25, 0.5, 0.75, 1.5)


def _pluck_tension_ratio(temp_c: float) -> float:
    """Tension relative to cold from the pluck reference, linear in temperature between its points."""
    temps = [t for t, _ in PLUCK_REFERENCE_HZ]
    ratios = [(f / PLUCK_REFERENCE_HZ[0][1]) ** 2 for _, f in PLUCK_REFERENCE_HZ]
    return float(np.interp(temp_c, temps, ratios))


def belt_heat_check(
    spec: PrinterSpec,
    assembly: Any,
    rec: Any,
    axis: str,
    map_residual: float,
    _cache: dict[float, float] | None = None,
) -> dict[str, Any] | None:
    """Axis-frequency shift of a belt tensioned cold (22 C) and run at 60 C and 85 C.

    Two tension estimates: PrintSim's thermal model (`components.belt_thermal_tension_delta_n`,
    frame CTE against cord CTE) and the community pluck reference's tension ratios applied to this
    belt. The axis frequency follows the belt's tension-dependent stiffness through the belt's share
    of the axis compliance: ``shift = sqrt(1 / ((1 - s) + s k(T_cold) / k(T))) - 1``. Also the shift
    at low tension, and whether a map taken cold stays within its residual error when hot. The drive
    stiffness model does not soften the belt teeth with temperature, so only tension moves it.
    """
    if assembly is None or rec is None or spec.architecture not in ("corexy", "box_cartesian", "cartesian_bedslinger"):
        return None
    from printsim.fea.components import belt_thermal_tension_delta_n
    from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m

    belt = spec.gantry.belt
    t_cold = max(float(belt.pretension_n), 0.25)
    share = min(1.0, max(0.0, float((rec.compliance_share_pct or {}).get("belt", 0.0)) / 100.0))
    cache = {} if _cache is None else _cache

    def k_at(tension: float) -> float:
        if tension <= 0.25:
            return 0.0
        key = round(tension, 3)
        if key not in cache:
            cache[key] = float(
                compute_drive_stiffness_details_n_per_m(
                    assembly, axis.upper(), belt_override=belt.model_copy(update={"pretension_n": key})
                )["k_belt_subsystem_n_m"]
            )
        return cache[key]

    k0 = max(k_at(t_cold), 1e-9)

    def shift_pct(tension: float) -> float | None:
        k = k_at(tension)
        if k <= 0.0:
            return None
        return 100.0 * (math.sqrt(1.0 / ((1.0 - share) + share * k0 / k)) - 1.0)

    def model_tension(temp_c: float) -> float:
        hot = spec.model_copy(
            update={
                "frame": spec.frame.model_copy(update={"chamber_temp_c": temp_c}),
                "gantry": spec.gantry.model_copy(
                    update={"belt": belt.model_copy(update={"pretension_set_temp_c": HEAT_SET_TEMP_C, "pretension_n": t_cold})}
                ),
            }
        )
        return min(400.0, max(0.25, t_cold + float(belt_thermal_tension_delta_n(hot))))

    rows = []
    for temp in HEAT_CHECK_TEMPS_C:
        t_model = model_tension(temp)
        t_meas = t_cold * _pluck_tension_ratio(temp)
        rows.append(
            {
                "temp_c": temp,
                "model": {
                    "tension_n": round(t_model, 2),
                    "tension_ratio": round(t_model / t_cold, 3),
                    "freq_shift_pct": round(shift_pct(t_model) or 0.0, 3),
                },
                "pluck_reference": {
                    "tension_n": round(t_meas, 2),
                    "tension_ratio": round(t_meas / t_cold, 3),
                    "freq_shift_pct": round(shift_pct(t_meas) or 0.0, 3),
                },
            }
        )
    low = []
    for ratio in HEAT_LOW_TENSION_RATIOS:
        sh = shift_pct(t_cold * ratio)
        low.append(
            {
                "tension_ratio": ratio,
                "tension_n": round(t_cold * ratio, 2),
                "freq_shift_pct": None if sh is None else round(sh, 3),
            }
        )
    # d ln f / d ln T around the cold tension, between 0.75x and 1.5x of it
    dn, up = (next(r["freq_shift_pct"] for r in low if r["tension_ratio"] == q) for q in (0.75, 1.5))
    slope = None
    if up is not None and dn is not None:
        slope = (math.log1p(up / 100.0) - math.log1p(dn / 100.0)) / (math.log(1.5) - math.log(0.75))
    m_model = [65.0, 85.0]
    model_at = {t: model_tension(t) / t_cold for t in m_model}
    worst = max(max(abs(r["model"]["freq_shift_pct"]), abs(r["pluck_reference"]["freq_shift_pct"])) for r in rows)
    return {
        "verification": VERIFICATION_LABEL,
        "set_temp_c": HEAT_SET_TEMP_C,
        "cold_tension_n": round(t_cold, 2),
        "belt_compliance_share_pct": round(100.0 * share, 1),
        "rows": rows,
        "low_tension": low,
        "freq_per_tension_exponent": None if slope is None else round(slope, 4),
        "pluck_reference": {
            "pluck_hz": [list(pt) for pt in PLUCK_REFERENCE_HZ],
            "tension_ratios": [round(_pluck_tension_ratio(t), 3) for t, _ in PLUCK_REFERENCE_HZ],
            "model_tension_ratios_this_belt": {f"{t:.0f}": round(v, 3) for t, v in model_at.items()},
            "source": "community pluck measurement on one machine (Monolith Discord); belt, span and frame unknown",
        },
        "map_residual_pct": round(100.0 * map_residual, 2),
        "cold_map_within_residual_hot": {
            "model": all(abs(r["model"]["freq_shift_pct"]) <= 100.0 * map_residual for r in rows),
            "pluck_reference": all(abs(r["pluck_reference"]["freq_shift_pct"]) <= 100.0 * map_residual for r in rows),
        },
        "worst_shift_pct": round(worst, 3),
        "note": (
            "Tension from PrintSim's thermal model (frame CTE against cord CTE, belt tensioned at 22 C) and, beside "
            "it, from a community pluck measurement's tension ratios applied to this belt. The axis frequency "
            "follows the belt's tension-dependent stiffness through its share of the axis compliance; the belt "
            "teeth do not soften with temperature in this model. Simulated, not hardware-verified."
        ),
    }


# ---------------------------------------------------------------------------------------------
# One axis
# ---------------------------------------------------------------------------------------------


def _best_row(result: dict[str, Any], fixed_window: float | None) -> dict[str, Any] | None:
    if fixed_window is None:
        return result["best"]
    return result["windows"][0] if result["windows"] else None


def _expected_gain(gain: float) -> float:
    return 1.0 + WHOLE_CHAIN_GAIN_SHARE * (gain - 1.0) if gain > 1.0 else gain


# A second mode carrying at least this share of the nozzle's motion is flagged (Kalico: 0.15 costs little).
SECOND_MODE_SHARE_FLAG: float = 0.15
# Frequency ratio assumed for a second mode when none is found (Kalico's tables use 1.4x).
TABLE_SECOND_RATIO_DEFAULT: float = 1.4


def finalize_expected(block: dict[str, Any], stock: float, ax: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fill a block's fine-detail and expected figures: expected = min(whole chain, fine detail).

    ``block`` holds ``gain_whole_chain``, ``limiting_factor`` and ``fine_detail`` (``gain``). A drive
    that does not follow the compensating kernel (``limiting_factor == "drive"``) caps fine detail
    at the same penalty. Below 1.0 the kernel does worse than smooth_mzv at the stock figure, which
    stays the better choice.
    """
    _ = ax
    whole = float(block["gain_whole_chain"])
    fd = float(block["fine_detail"]["gain"])
    drive = block.get("limiting_factor") == "drive"
    if drive:
        fd = min(fd, FOC_INTERNAL_FF_GAIN)
    expected = min(whole, fd)
    if drive and expected >= FOC_INTERNAL_FF_GAIN - 1e-9:
        set_by = "drive"
    else:
        set_by = "fine_detail" if fd < whole else "whole_chain"
    block.update(
        usable_accel_whole_chain_mm_s2=round(stock * whole, 0),
        gain_fine_detail=round(fd, 3),
        usable_accel_fine_detail_mm_s2=round(stock * fd, 0),
        gain_expected=round(expected, 3),
        usable_accel_expected_mm_s2=round(stock * expected, 0),
        expected_set_by=set_by,
    )
    if ax is not None and block is ax and isinstance(block.get("gain_ladder"), list):
        exp_accel = float(block["usable_accel_expected_mm_s2"])
        exp_gain = float(block["gain_expected"])
        stock_r = round(float(stock), 0)
        for rung in block["gain_ladder"]:
            if rung.get("id") == "current_config":
                rung["accel_mm_s2"] = exp_accel
                rung["gain"] = exp_gain
                rung["delta_vs_stock_mm_s2"] = round(exp_accel - stock_r, 0)
                rung["delta_vs_stock_pct"] = round((exp_gain - 1.0) * 100.0, 1)
                rung["expected_set_by"] = set_by
                break
        if block.get("potential_unlocked"):
            block["potential_accel_mm_s2"] = exp_accel
            block["potential_gain"] = exp_gain
        elif "potential_accel_mm_s2" in block:
            block["potential_accel_mm_s2"] = max(float(block["potential_accel_mm_s2"]), exp_accel)
            block["potential_gain"] = max(float(block.get("potential_gain", exp_gain)), exp_gain)
    return block


def fine_detail_second_mode(nozzle_second: dict[str, Any] | None) -> dict[str, Any] | None:
    """The second mode that sets the fine-detail figure: the largest share over the bed positions.

    Per position the nearest axis-excited mode above the belt mode (its share read from the two
    peak heights), or a stronger one further up within 2.2x when there is one.
    """
    best: dict[str, Any] | None = None
    for position, res in (nozzle_second or {}).items():
        if not res or not res.get("found"):
            continue
        options = [
            {
                "freq_hz": res["freq_hz"],
                "freq_ratio": res["freq_ratio"],
                "share": res["share"],
                "damping_ratio": res["damping_ratio"],
                "label": res["label"],
                "basis": "nearest",
            }
        ]
        if res.get("strongest"):
            st = res["strongest"]
            options.append(
                {
                    "freq_hz": st["freq_hz"],
                    "freq_ratio": st["freq_ratio"],
                    "share": st["share"],
                    "damping_ratio": st["damping_ratio"],
                    "label": st["label"],
                    "basis": "strongest",
                }
            )
        for opt in options:
            if best is None or abs(float(opt["share"])) > abs(float(best["share"])):
                best = dict(opt, position=position)
    return best


def _summary(result: dict[str, Any], fixed_window: float | None) -> dict[str, Any]:
    row = _best_row(result, fixed_window)
    if row is None:
        return {"gain": 1.0, "window_belt_periods": None, "limiting_factor": "anchor", "motor_accel_factor": 1.0}
    return {
        "gain": float(row["gain"]),
        "window_belt_periods": float(row["window"]),
        "limiting_factor": str(row["limit"]),
        "motor_accel_factor": float(row["motor_accel_factor"]),
        "within_motor_limit": bool(row["within_motor_limit"]),
    }


def second_mode_check(
    axis: str,
    modal_fea: Any = None,
    position_modes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The second-mode test per bed position (`gantry_racking.scan_axis_modes_by_position`).

    Without a position scan, the main modal result's modes at the toolhead position it was built at.
    The test uses each mode's peak toolhead acceleration in the axis direction relative to the axis
    mode's, not its compliance share.
    """
    from printsim.fea.gantry_racking import second_mode_verdict

    by_position: dict[str, Any] = {}
    if position_modes:
        for p in position_modes.get("positions", []):
            ax = p.get(axis)
            if ax:
                by_position[p["position"]] = ax["verdict"]
    elif modal_fea is not None and modal_fea.axis_mode_amplitudes:
        rec = modal_fea.shaper_x if axis == "x" else modal_fea.shaper_y
        f_axis = float(rec.effective_freq_hz) if rec else 1.0
        rows = [dict(m, freq_ratio=m["freq_hz"] / f_axis) for m in modal_fea.axis_mode_amplitudes.get(axis, [])]
        by_position["toolhead_position"] = second_mode_verdict(rows)
    failing = [name for name, v in by_position.items() if not v["passes"]]
    worst = None
    for name, v in by_position.items():
        m = v.get("worst_mode")
        if m and (worst is None or m["toolhead_share"] > worst["toolhead_share"]):
            worst = dict(m, position=name)
    return {
        "passes": not failing,
        "failing_positions": failing,
        "worst_mode": worst,
        "by_position": {
            name: {"passes": v["passes"], "worst_mode": v.get("worst_mode")} for name, v in by_position.items()
        },
        "rule": (
            f"another mode within {100 * SECOND_MODE_NEAR_FRACTION:.0f}% of the axis mode, ringing above "
            f"{100 * SECOND_MODE_AMPLITUDE_SHARE:.0f}% of its peak toolhead acceleration, fails it"
        ),
    }


def _resolve_stock_baseline(rec: Any, graph: Any, anchor_freq: float) -> tuple[str, float]:
    """Return ``(stock_shaper, stock_max_accel_mm_s2)`` for the true stock auto baseline.

    Belt-stretch compensation is anchored to the stock auto baseline (e.g. ``MZV`` under Klipper or
    ``KALICO_SMOOTH_MZV`` under Kalico), never to a manually selected inverse-model smoother
    (``SMOOTH_FLATNESS*``) or ``NONE``. Otherwise selecting ``smooth_flatness`` or
    ``smooth_flatness_zvd`` shrinks or double-penalizes the usable-acceleration figures.
    """
    selected_shaper = str(getattr(rec, "recommended_shaper", "") or "")
    selected_accel = float(getattr(rec, "max_accel_mm_s2", 0.0) or 0.0)
    fit_inputs = getattr(graph, "fit_inputs", None)
    if isinstance(fit_inputs, dict):
        choice = str(fit_inputs.get("shaper_choice") or "auto").strip().upper()
        if choice == "AUTO" and selected_shaper.upper() not in INVERSE_MODEL_SHAPER_NAMES:
            return selected_shaper, selected_accel
        from printsim.fea.klipper_shaper import refit_axis_shapers

        firmware = str(getattr(graph, "shaper_firmware", None) or fit_inputs.get("shaper_firmware") or "klipper")
        auto_graph = refit_axis_shapers(graph, firmware, shaper_choice="auto")
        return str(auto_graph.recommended_shaper), float(auto_graph.recommended_max_accel_mm_s2)
    if selected_shaper.upper() in INVERSE_MODEL_SHAPER_NAMES or selected_shaper.upper() == "NONE":
        from printsim.fea.klipper_shaper import kalico_smoother_max_accel

        return "KALICO_SMOOTH_MZV", float(kalico_smoother_max_accel("KALICO_SMOOTH_MZV", anchor_freq))
    return selected_shaper, selected_accel


def axis_usable_accel(
    axis: str,
    rec: Any,
    graph: Any,
    settings: UsableAccelSettings,
    workspace: float | None = None,
    *,
    second_mode: dict[str, Any] | None = None,
    assembly: Any = None,
    nozzle_second: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Usable-acceleration figures for one axis, or ``None`` without a belt mode or stock figure.

    ``second_mode`` is a `second_mode_check` result (Kalico's earlier amplitude rule, reported
    only); ``nozzle_second`` maps bed positions to `kalico_second_mode.nozzle_second_mode` results,
    whose share lowers the fine-detail figure; ``assembly`` enables the large-deflection shift,
    which is added to the map's residual error.
    """
    if rec is None or graph is None:
        return None
    plant = float(rec.effective_freq_hz)
    if plant <= 0.0:
        return None
    zeta = float(min(0.3, max(0.01, float(getattr(graph, "damping_ratio", 0.05) or 0.05))))
    anchor_freq = fit_smooth_mzv_freq_hz(graph.freqs_hz, graph.raw_psd)
    selected_shaper = str(rec.recommended_shaper)
    selected_accel = float(rec.max_accel_mm_s2)
    stock_shaper, stock = _resolve_stock_baseline(rec, graph, anchor_freq)
    if stock <= 0.0:
        return None
    anchor_kernel = smooth_mzv_kernel(anchor_freq)
    windows = WINDOWS if settings.window is None else (settings.window,)
    k_cache: dict[float, float] = {}

    def scenario(bed_spread: float, *, compute_potential: bool = False) -> dict[str, Any]:
        anchor = score_kernel(anchor_kernel, plant, zeta, bed_spread)
        common = dict(
            bed_spread=bed_spread,
            max_motor_accel_factor=settings.max_motor_accel_factor,
            windows=windows,
            anchor_score=anchor,
        )
        no_map = stretch_comp_recommendation(plant, zeta, anchor_kernel, stock, mapped_spread=None, **common)
        out = {"bed_spread": bed_spread, "no_map": _summary(no_map, settings.window), "ring_um": no_map["ring_allowance_um"]}
        if not settings.belt_freq_map and not compute_potential:
            out.update(mapped=out["no_map"], error=bed_spread, shift=None)
            return out
        # The map leaves its residual, and a move at the usable acceleration adds the large-deflection
        # shift, which depends on that acceleration: iterate to a consistent pair. A map whose error is
        # larger than the bed's own spread would not be used, so the kernel never sees more than that.
        # (Kalico's calibrator instead raises the bed spread to the map's residual, because there the
        # bed spread is the map's own measurement; here it is modelled.)
        error, shift = min(settings.map_residual_spread, bed_spread), None
        mapped_s = None
        for _ in range(5):
            mapped = stretch_comp_recommendation(plant, zeta, anchor_kernel, stock, mapped_spread=error, **common)
            mapped_s = _summary(mapped, settings.window)
            shift = large_deflection_shift(assembly, axis, rec, stock * mapped_s["gain"], k_cache)
            shift_mag = abs(shift["shift"]) if shift else 0.0
            if settings.smart_idler_encoder:
                from printsim.fea.kalico_features import SMART_IDLER_LARGE_DEFLECTION_SCALE

                shift_mag *= SMART_IDLER_LARGE_DEFLECTION_SCALE
            new_error = min(settings.map_residual_spread + shift_mag, bed_spread)
            if abs(new_error - error) < 2e-4:
                break
            error = new_error
        if settings.belt_freq_map:
            out.update(mapped=mapped_s, error=error, shift=shift, potential_mapped=mapped_s, potential_error=error)
        else:
            out.update(mapped=out["no_map"], error=bed_spread, shift=None, potential_mapped=mapped_s, potential_error=error)
        return out

    span_spread = (
        belt_span_spread(assembly, axis) if settings.bed_spread_source == "belt_span" else None
    )
    bed_spread = resolve_bed_spread(settings, workspace, span_spread)
    main = scenario(bed_spread, compute_potential=True)
    kalico = main if abs(bed_spread - DEFAULT_BED_SPREAD) < 1e-9 else scenario(DEFAULT_BED_SPREAD)
    second = second_mode or {"passes": True, "failing_positions": [], "worst_mode": None, "by_position": {}}

    fd_second = fine_detail_second_mode(nozzle_second)
    tmd_second_mode_attenuation = 1.0
    if (
        fd_second
        and settings.tmd_mass_g > 0.0
        and settings.tmd_target == "second_mode"
        and assembly is not None
    ):
        from printsim.fea.kalico_features import tmd_den_hartog_delta_zeta

        host_kg = (
            float(assembly.x_moving_mass_kg)
            if axis.upper() == "X"
            else float(assembly.y_moving_mass_kg)
        )
        dz_tmd = tmd_den_hartog_delta_zeta(settings.tmd_mass_g, host_kg)
        z2 = max(0.015, float(fd_second.get("damping_ratio", 0.03) or 0.03))
        tmd_second_mode_attenuation = 1.0 / (1.0 + dz_tmd / z2)
        fd_second = dict(fd_second)
        fd_second["raw_share"] = float(fd_second["share"])
        fd_second["share"] = round(float(fd_second["share"]) * tmd_second_mode_attenuation, 4)
        fd_second["tmd_attenuation"] = round(tmd_second_mode_attenuation, 3)
    share = float(fd_second["share"]) if fd_second else 0.0
    share_ratio = float(fd_second["freq_ratio"]) if fd_second else TABLE_SECOND_RATIO_DEFAULT

    def figures(
        row: dict[str, Any],
        bed: float,
        error: float | None,
        *,
        drive_follows: bool | None = None,
    ) -> dict[str, Any]:
        """Corner, whole-chain, fine-detail and expected figures of one kernel choice."""
        from printsim.fea.kalico_fine_detail import interpolate_fine_detail_gain, interpolation_note

        follows = settings.drive_follows_command if drive_follows is None else drive_follows
        if follows:
            corner, limiting = row["gain"], row["limiting_factor"]
        else:
            corner, limiting = FOC_INTERNAL_FF_GAIN, "drive"
        fd = interpolate_fine_detail_gain(bed, error, share, share_ratio)
        fd["note"] = (
            "Interpolated from Kalico's published fine-detail tables (sim_awd_corexy.py --paths) by bed "
            "spread, map error and second-mode share, not run on this machine"
            + (f"; {interpolation_note(fd['held'])}" if fd["held"] else "")
            + ". `printsim evaluate --fine-detail` runs the check. Simulated, not hardware-verified."
        )
        out = {
            "usable_accel_predicted_mm_s2": round(stock * corner, 0),
            "gain_predicted": round(corner, 3),
            "gain_whole_chain": round(_expected_gain(corner), 3),
            "best_window_belt_periods": row["window_belt_periods"],
            "limiting_factor": limiting,
            "fine_detail": fd,
        }
        finalize_expected(out, stock)
        return out

    def finish(sc: dict[str, Any], flags: list[dict[str, Any]] | None) -> dict[str, Any]:
        no_map_s, mapped_s = sc["no_map"], sc["mapped"]
        bed = sc["bed_spread"]
        main_fig = figures(mapped_s, bed, sc["error"] if settings.belt_freq_map else None)
        nm_fig = figures(no_map_s, bed, None)
        out = {
            "bed_spread_pct": round(100.0 * bed, 2),
            "freq_error_pct": round(100.0 * sc["error"], 2),
            "large_deflection_shift_pct": None if not sc["shift"] else round(100.0 * sc["shift"]["shift"], 3),
            **main_fig,
            "motor_accel_factor": round(mapped_s["motor_accel_factor"], 3),
            "no_map": nm_fig,
        }
        if flags is not None and settings.window is not None and not mapped_s.get("within_motor_limit", True):
            flags.append(
                {
                    "id": "motor_accel_limit",
                    "text": (
                        f"The fixed window of {settings.window:.2f} belt periods asks the motors for "
                        f"{mapped_s['motor_accel_factor']:.2f}x the commanded acceleration, above the "
                        f"{settings.max_motor_accel_factor:.2f}x limit."
                    ),
                }
            )
        return out

    flags: list[dict[str, Any]] = []
    if fd_second and abs(share) >= SECOND_MODE_SHARE_FLAG:
        flags.append(
            {
                "id": "second_mode_share",
                "freq_hz": fd_second["freq_hz"],
                "label": fd_second["label"],
                "share": round(share, 3),
                "position": fd_second["position"],
                "text": (
                    f"{fd_second['label']} at {fd_second['freq_hz']:.0f} Hz ({fd_second['freq_ratio']:.2f}x the "
                    f"axis mode) carries {100.0 * abs(share):.0f}% of the nozzle's motion ({fd_second['position']}). "
                    "One stretch term cancels one mode: in Kalico's fine-detail check a 15% share costs little, "
                    "30% caps the gain at about 1.5-1.9x whatever the map, and 50% holds no more than 1.1x."
                ),
            }
        )
    main_out = finish(main, flags)
    kalico_out = finish(kalico, None)

    shift = main["shift"]
    if shift and shift["branch_goes_slack"]:
        flags.append(
            {
                "id": "belt_slack",
                "text": (
                    f"At {shift['accel_mm_s2']:.0f} mm/s^2 the slack-side belt branches lose {shift['tension_swing_n']:.1f} N "
                    f"of their {shift['pretension_n']:.1f} N pretension and go slack."
                ),
            }
        )
    if settings.smart_idler_encoder:
        flags.append(
            {
                "id": "smart_idler_encoder",
                "text": (
                    "Smart Idler magnetic encoder pod active (exploratory, unmeasured): opposite-end belt-stretch "
                    "telemetry tightens belt-frequency map residual to <=1.5% and halves large-deflection map error."
                ),
            }
        )
    if settings.awd_diff_encoder_telemetry:
        flags.append(
            {
                "id": "awd_diff_encoder_telemetry",
                "text": (
                    "AWD Differential Encoder / Torque-Current Telemetry active (software only, $0 extra hardware): "
                    "monitors inter-motor span & front/rear Iq torque share for imbalance, creep, and skip "
                    "(0% assumed map-residual credit until hardware logs establish a measured residual)."
                ),
            }
        )
    if settings.load_cell_tensioner:
        flags.append(
            {
                "id": "load_cell_tensioner",
                "text": (
                    "Load-Cell belt tensioner active: equalizes A/B tension to <=1.0% (preventing split double-peaks) "
                    "and compensates thermal/creep tension drift (map residual <=2.0%)."
                ),
            }
        )
    if settings.linear_axis_encoders:
        if settings.architecture in ("box_cartesian", "cartesian_bedslinger") and settings.is_foc:
            flags.append(
                {
                    "id": "linear_axis_encoders",
                    "text": (
                        "1-5 um Linear Axis Encoders active (decoupled Cartesian FOC dual-loop): tightens map residual "
                        "to <=1.2% and removes belt pitch/eccentricity error (+20 g readhead mass per axis)."
                    ),
                }
            )
        else:
            flags.append(
                {
                    "id": "linear_axis_encoders",
                    "text": (
                        "1-5 um Linear Axis Encoders active (CoreXY / open-loop calibration mode): tightens map residual "
                        "to <=2.0% (+20 g readhead mass per axis); real-time CoreXY dual-loop servoing requires a custom kHz MIMO loop."
                    ),
                }
            )
    if settings.tmd_mass_g > 0.0:
        if settings.tmd_target == "second_mode" and tmd_second_mode_attenuation < 0.99:
            flags.append(
                {
                    "id": "tmd_second_mode",
                    "text": (
                        f"Bolt-on {settings.tmd_mass_g:.0f} g Den Hartog TMD tuned to 2nd mode: attenuates 2nd-mode nozzle "
                        f"share by {100.0 * (1.0 - tmd_second_mode_attenuation):.0f}% (includes +{settings.tmd_mass_g:.0f} g moving mass)."
                    ),
                }
            )
        elif settings.tmd_target == "belt_mode":
            flags.append(
                {
                    "id": "tmd_belt_mode",
                    "text": (
                        f"Bolt-on {settings.tmd_mass_g:.0f} g Den Hartog TMD tuned to primary belt mode: increases "
                        f"effective belt damping (includes +{settings.tmd_mass_g:.0f} g moving mass)."
                    ),
                }
            )

    if settings.drive_follows_command:
        if settings.is_foc:
            flags.append(
                {
                    "id": "foc_host_table",
                    "text": (
                        "FOC with the host feedforward table (ff_source: host_table): Kalico's simulator "
                        "follows the compensating kernel, but the table has never run on a board."
                    ),
                }
            )
    else:
        lo, hi = FOC_INTERNAL_FF_GAIN_RANGE
        reason = (
            "the host feedforward table supports CoreXY and Cartesian only"
            if settings.ff_source == "host_table"
            else "the feedforward built into the MCU (ff_source: internal)"
        )
        flags.append(
            {
                "id": "foc_internal_ff",
                "text": (
                    f"FOC with {reason} does not follow the sharper motor command: in Kalico's simulator the "
                    f"compensating kernels came out at {lo:.1f}-{hi:.1f}x of smooth_mzv. Counted as a "
                    f"{FOC_INTERNAL_FF_GAIN:.1f}x penalty; set foc_ff_source: host_table for the drive to follow."
                ),
            }
        )

    # Scenario ladder & plain-English bottleneck / next-unlock guidance (same bed spread, apples-to-apples).
    from printsim.fea.kalico_fine_detail import interpolate_fine_detail_gain

    stock_r = round(stock, 0)
    map_pct = round(100.0 * settings.map_residual_spread, 1)
    can_drive_follow = (not settings.is_foc) or settings.architecture in ("corexy", "box_cartesian", "cartesian_bedslinger")

    def _rung(
        rung_id: str,
        label: str,
        accel: float,
        gain: float,
        *,
        is_current: bool = False,
        requires: list[str] | None = None,
        expected_set_by: str | None = None,
        limiting_factor: str | None = None,
        window: float | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        accel_r = round(float(accel), 0)
        gain_r = round(float(gain), 3)
        entry: dict[str, Any] = {
            "id": rung_id,
            "label": label,
            "accel_mm_s2": accel_r,
            "gain": gain_r,
            "delta_vs_stock_mm_s2": round(accel_r - stock_r, 0),
            "delta_vs_stock_pct": round((gain_r - 1.0) * 100.0, 1),
            "is_current": is_current,
            "requires": list(requires or []),
            "verification": VERIFICATION_LABEL,
        }
        if expected_set_by is not None:
            entry["expected_set_by"] = expected_set_by
        if limiting_factor is not None:
            entry["limiting_factor"] = limiting_factor
        if window is not None:
            entry["best_window_belt_periods"] = window
        if note:
            entry["note"] = note
        return entry

    if not settings.drive_follows_command:
        current_label = (
            "Current config (FOC internal FF)"
            if settings.ff_source != "host_table"
            else "Current config (FOC, no host table on this arch)"
        )
    elif settings.is_foc:
        current_label = (
            f"Current config (Host Table + +/-{map_pct:g}% Map)"
            if settings.belt_freq_map
            else "Current config (Host Table, no map)"
        )
    else:
        current_label = f"Current config (+/-{map_pct:g}% Map)" if settings.belt_freq_map else "Current config (no map)"

    gain_ladder: list[dict[str, Any]] = [
        _rung(
            "stock_baseline",
            f"Stock baseline ({stock_shaper})",
            stock_r,
            1.0,
            limiting_factor="anchor",
            note=f"Auto stock recommendation ({stock_shaper}), anchored to smooth_mzv.",
        ),
        _rung(
            "current_config",
            current_label,
            main_out["usable_accel_expected_mm_s2"],
            main_out["gain_expected"],
            is_current=True,
            expected_set_by=main_out["expected_set_by"],
            limiting_factor=main_out["limiting_factor"],
            window=main_out["best_window_belt_periods"],
        ),
    ]

    host_only_fig: dict[str, Any] | None = None
    pot_req: list[str] = []
    if can_drive_follow:
        if not settings.drive_follows_command and not settings.belt_freq_map:
            host_only_fig = figures(main["no_map"], bed_spread, None, drive_follows=True)
            gain_ladder.append(
                _rung(
                    "with_host_table",
                    "With FOC Host Table (no map)",
                    host_only_fig["usable_accel_expected_mm_s2"],
                    host_only_fig["gain_expected"],
                    requires=["foc_ff_source=host_table"],
                    expected_set_by=host_only_fig["expected_set_by"],
                    limiting_factor=host_only_fig["limiting_factor"],
                    window=host_only_fig["best_window_belt_periods"],
                )
            )
        pot_fig = figures(main["potential_mapped"], bed_spread, main["potential_error"], drive_follows=True)
        if not settings.drive_follows_command and settings.belt_freq_map:
            pot_id = "with_host_table"
            pot_label = f"Potential with FOC Host Table (+/-{map_pct:g}% Map)"
            pot_req = ["foc_ff_source=host_table"]
        elif not settings.drive_follows_command and not settings.belt_freq_map:
            pot_id = "with_host_table_and_map"
            pot_label = f"Potential with Host Table + +/-{map_pct:g}% Map"
            pot_req = ["foc_ff_source=host_table", "belt_freq_map"]
        elif not settings.belt_freq_map:
            pot_id = "with_belt_freq_map"
            pot_label = f"Potential with Belt-Frequency Map (+/-{map_pct:g}%)"
            pot_req = ["belt_freq_map"]
        else:
            pot_id = ""
            pot_label = ""
            pot_req = []
        if pot_req:
            pot_note = None
            if (
                settings.drive_follows_command
                and float(pot_fig["usable_accel_expected_mm_s2"]) <= float(main_out["usable_accel_expected_mm_s2"]) + 50.0
                and bed_spread <= main["potential_error"] + 1e-4
            ):
                pot_note = (
                    f"Modelled bed spread (+/-{100.0 * bed_spread:.1f}%) is already within the +/-{map_pct:g}% "
                    "map residual; larger real bed spread gains more (see kalico_default_spread)."
                )
            gain_ladder.append(
                _rung(
                    pot_id,
                    pot_label,
                    pot_fig["usable_accel_expected_mm_s2"],
                    pot_fig["gain_expected"],
                    requires=pot_req,
                    expected_set_by=pot_fig["expected_set_by"],
                    limiting_factor=pot_fig["limiting_factor"],
                    window=pot_fig["best_window_belt_periods"],
                    note=pot_note,
                )
            )
    else:
        pot_fig = main_out

    current_exp = float(main_out["usable_accel_expected_mm_s2"])
    potential_accel = max(current_exp, float(pot_fig["usable_accel_expected_mm_s2"]))
    potential_gain = max(float(main_out["gain_expected"]), float(pot_fig["gain_expected"]))
    gain_threshold = max(200.0, 0.02 * stock)
    potential_unlocked = (not pot_req) or (potential_accel <= current_exp + gain_threshold)

    mapped_s = main["mapped"]
    next_unlock: str | None = None
    if not settings.drive_follows_command:
        if not can_drive_follow:
            limiting_reason = (
                "FOC host feedforward table supports CoreXY and Cartesian only; MCU internal feedforward "
                f"does not follow stretch-compensating kernels ({FOC_INTERNAL_FF_GAIN:.2f}x of {stock_shaper} stock)"
            )
            next_unlock = None
        else:
            limiting_reason = (
                "FOC internal MCU feedforward does not follow stretch-compensating kernels "
                f"({FOC_INTERNAL_FF_GAIN:.2f}x of {stock_shaper} stock)"
            )
            if (
                not settings.belt_freq_map
                and host_only_fig is not None
                and float(pot_fig["usable_accel_expected_mm_s2"])
                > float(host_only_fig["usable_accel_expected_mm_s2"]) + gain_threshold
            ):
                next_unlock = (
                    f"Switch FOC feedforward to Host Table and enable Belt-Frequency Map "
                    f"(to {pot_fig['usable_accel_expected_mm_s2']:,.0f} mm/s^2, {pot_fig['gain_expected']:.2f}x)"
                )
            else:
                next_unlock = (
                    f"Switch FOC feedforward to Host Table "
                    f"(to {pot_fig['usable_accel_expected_mm_s2']:,.0f} mm/s^2, {pot_fig['gain_expected']:.2f}x)"
                )
    else:
        fd_clean = interpolate_fine_detail_gain(
            bed_spread, main["error"] if settings.belt_freq_map else None, 0.0, TABLE_SECOND_RATIO_DEFAULT
        )
        second_mode_caps = bool(
            fd_second
            and abs(share) >= SECOND_MODE_SHARE_FLAG
            and main_out["expected_set_by"] == "fine_detail"
            and float(main_out["gain_fine_detail"]) < float(fd_clean["gain"]) - 0.05
        )
        map_gain = float(pot_fig["usable_accel_expected_mm_s2"]) - current_exp
        map_helps = (not settings.belt_freq_map) and (map_gain > gain_threshold)
        if second_mode_caps and fd_second is not None:
            limiting_reason = (
                f"Capped by 2nd mode ({fd_second['label']}) at {fd_second['freq_hz']:.0f} Hz "
                f"({100.0 * abs(share):.0f}% nozzle share)"
            )
            if map_helps:
                next_unlock = (
                    f"Enable Belt-Frequency Map (+{map_gain:,.0f} mm/s^2), then stiffen "
                    f"{fd_second['label'].lower()} at {fd_second['freq_hz']:.0f} Hz"
                )
            else:
                next_unlock = (
                    f"Stiffen {fd_second['label'].lower()} at {fd_second['freq_hz']:.0f} Hz "
                    f"to reduce its {100.0 * abs(share):.0f}% nozzle share"
                )
        elif settings.window is not None and not mapped_s.get("within_motor_limit", True):
            limiting_reason = (
                f"Fixed {settings.window:.2f}-period window asks for {mapped_s['motor_accel_factor']:.2f}x motor accel "
                f"(above {settings.max_motor_accel_factor:.2f}x limit)"
            )
            next_unlock = "Set smoother_window_belt_periods to auto or widen the window"
        elif map_helps:
            lim_part = (
                "fine-detail paths"
                if main_out["expected_set_by"] == "fine_detail"
                else f"{main_out['limiting_factor']}-limited"
            )
            limiting_reason = f"Unmapped +/-{100.0 * bed_spread:.1f}% bed frequency spread ({lim_part})"
            next_unlock = (
                f"Enable Belt-Frequency Map (+/-{map_pct:g}% residual -> "
                f"{pot_fig['usable_accel_expected_mm_s2']:,.0f} mm/s^2, {pot_fig['gain_expected']:.2f}x)"
            )
        elif main_out["expected_set_by"] == "fine_detail":
            limiting_reason = f"Limited by fine-detail paths at +/-{100.0 * main['error']:.1f}% frequency error"
            next_unlock = "Tighter belt-frequency map (< +/-2% residual)" if main["error"] > 0.021 else None
        elif main_out["limiting_factor"] == "anchor":
            limiting_reason = (
                f"No smooth_flatness window beats {stock_shaper} at +/-{100.0 * main['error']:.1f}% frequency error"
            )
            next_unlock = "Enable Belt-Frequency Map" if not settings.belt_freq_map else "Tighter belt-frequency map residual"
        elif main_out["limiting_factor"] == "rounding":
            if mapped_s["motor_accel_factor"] >= settings.max_motor_accel_factor - 0.15:
                limiting_reason = (
                    f"Corner rounding limited (window {mapped_s['window_belt_periods']:.2f} held by "
                    f"{settings.max_motor_accel_factor:.1f}x motor accel limit)"
                )
                next_unlock = "Raise motor accel headroom (smoother_max_motor_accel_factor) or stiffen belts/frame"
            else:
                limiting_reason = f"Corner rounding limited at +/-{100.0 * main['error']:.1f}% frequency error"
                next_unlock = "Tighter belt-frequency map residual or higher belt frequency"
        else:
            if not settings.belt_freq_map and bed_spread <= main["potential_error"] + 1e-4:
                limiting_reason = (
                    f"Ringing limited at modelled +/-{100.0 * bed_spread:.1f}% workspace spread "
                    f"(already within +/-{map_pct:g}% map residual)"
                )
                next_unlock = (
                    "Tighter belt-frequency map (< +/-2% residual) if real bed spread exceeds modelled spread"
                )
            else:
                limiting_reason = f"Ringing limited at +/-{100.0 * main['error']:.1f}% frequency error"
                next_unlock = "Tighter belt-frequency map residual" if settings.belt_freq_map else "Enable Belt-Frequency Map"

    single_mode = {
        "usable_accel_predicted_mm_s2": round(stock * mapped_s["gain"], 0),
        "usable_accel_whole_chain_mm_s2": round(stock * _expected_gain(mapped_s["gain"]), 0),
        "gain_predicted": round(mapped_s["gain"], 3),
        "gain_whole_chain": round(_expected_gain(mapped_s["gain"]), 3),
        "best_window_belt_periods": mapped_s["window_belt_periods"],
        "limiting_factor": mapped_s["limiting_factor"],
        "motor_accel_factor": round(mapped_s["motor_accel_factor"], 3),
    }
    return {
        "axis": axis.upper(),
        "verification": VERIFICATION_LABEL,
        "belt_freq_hz": round(plant, 2),
        "damping_ratio": round(zeta, 4),
        "stock_shaper": stock_shaper,
        "stock_max_accel_mm_s2": stock_r,
        "selected_shaper": selected_shaper,
        "selected_max_accel_mm_s2": round(selected_accel, 0),
        "anchor": {
            "kernel": "smooth_mzv",
            "kernel_freq_hz": round(anchor_freq, 2),
            "stock_shaper": stock_shaper,
            "accel_mm_s2": stock_r,
            "ring_allowance_um": round(float(main["ring_um"]), 2),
        },
        "bed_spread_source": settings.bed_spread_source,
        "workspace_spread_pct": None if workspace is None else round(100.0 * workspace, 2),
        "belt_span_spread_pct": None if span_spread is None else round(100.0 * span_spread, 2),
        "belt_freq_map": settings.belt_freq_map,
        "map_residual_spread_pct": round(100.0 * settings.map_residual_spread, 2) if settings.belt_freq_map else None,
        "large_deflection": (
            None
            if shift is None
            else dict({k: v for k, v in shift.items() if k != "shift"}, shift_pct=round(100.0 * shift["shift"], 3))
        ),
        **main_out,
        "potential_accel_mm_s2": round(potential_accel, 0),
        "potential_gain": round(potential_gain, 3),
        "potential_unlocked": potential_unlocked,
        "limiting_reason": limiting_reason,
        "next_unlock": next_unlock,
        "gain_ladder": gain_ladder,
        "window_mode": "auto" if settings.window is None else "fixed",
        "kalico_default_spread": kalico_out,
        "second_mode": second,
        "second_mode_fine_detail": fd_second,
        "single_mode_drive_follows": single_mode,
        "flags": flags,
    }


SUMMARY_KEYS: tuple[str, ...] = (
    "stock_shaper",
    "stock_max_accel_mm_s2",
    "selected_shaper",
    "selected_max_accel_mm_s2",
    "usable_accel_predicted_mm_s2",
    "usable_accel_whole_chain_mm_s2",
    "usable_accel_fine_detail_mm_s2",
    "usable_accel_expected_mm_s2",
    "expected_set_by",
    "gain_predicted",
    "gain_whole_chain",
    "gain_fine_detail",
    "gain_expected",
    "potential_accel_mm_s2",
    "potential_gain",
    "potential_unlocked",
    "limiting_reason",
    "next_unlock",
    "best_window_belt_periods",
    "limiting_factor",
    "motor_accel_factor",
    "bed_spread_pct",
    "freq_error_pct",
)


def usable_accel_summary(usable: dict[str, Any] | None) -> dict[str, Any] | None:
    """Compact per-axis view of a ``compute_kalico_usable_accel`` result, for diagnose / compare / MCP."""
    if not usable:
        return None
    out: dict[str, Any] = {"verification": VERIFICATION_LABEL}
    for key in ("x", "y"):
        ax = usable.get(key)
        if not ax:
            out[key] = None
            continue
        row = {k: ax.get(k) for k in SUMMARY_KEYS}
        kd = ax.get("kalico_default_spread") or {}
        row["kalico_default_spread_expected_mm_s2"] = kd.get("usable_accel_expected_mm_s2")
        row["second_mode_passes"] = (ax.get("second_mode") or {}).get("passes")
        row["fine_detail_method"] = (ax.get("fine_detail") or {}).get("method")
        sm = ax.get("second_mode_fine_detail") or {}
        row["second_mode_share"] = sm.get("share")
        row["second_mode_freq_hz"] = sm.get("freq_hz")
        row["flags"] = [f["id"] for f in ax.get("flags") or []]
        row["gain_ladder"] = ax.get("gain_ladder") or []
        out[key] = row
    return out


def compute_kalico_usable_accel(
    spec: PrinterSpec,
    modal_fea: ModalResult,
    workspace_frf: WorkspaceFRFMap | None = None,
    *,
    assembly: Any = None,
    position_modes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Per-axis usable acceleration Kalico's belt-stretch compensation could reach on this machine.

    ``position_modes`` (`gantry_racking.scan_axis_modes_by_position`) decides the second-mode test;
    ``assembly`` enables the large-deflection belt-stiffness shift.
    """
    settings = UsableAccelSettings.from_spec(spec)
    axes: dict[str, Any] = {}
    for axis, rec, graph in (
        ("x", modal_fea.shaper_x, modal_fea.shaper_graph_x),
        ("y", modal_fea.shaper_y, modal_fea.shaper_graph_y),
    ):
        axes[axis] = axis_usable_accel(
            axis,
            rec,
            graph,
            settings,
            workspace_spread(workspace_frf, axis),
            second_mode=second_mode_check(axis, modal_fea, position_modes),
            assembly=assembly,
            nozzle_second={
                p["position"]: p[axis].get("second_mode_nozzle")
                for p in (position_modes or {}).get("positions", [])
                if p.get(axis)
            },
        )
        if axes[axis] is not None:
            axes[axis]["belt_heat"] = belt_heat_check(spec, assembly, rec, axis, settings.map_residual_spread)
    return {
        "verification": VERIFICATION_LABEL,
        "note": (
            "Toolhead-side usable acceleration of Kalico's belt-stretch compensation (smooth_flatness with a "
            "chosen window), anchored to smooth_mzv at PrintSim's stock recommendation for each axis. "
            "'predicted' is Kalico's corner rule (usable_accel.py) for a drive that follows its command, an "
            f"upper estimate; 'whole_chain' keeps {WHOLE_CHAIN_GAIN_SHARE:.2f} of its gain, as Kalico's "
            "whole-chain corner simulation held about 75-100%; 'fine_detail' is Kalico's fine-detail path check "
            "(sim_awd_corexy.py --paths: short segments, notches, staircases, small circles), interpolated from "
            "Kalico's tables by bed spread, map error and the second mode's share of the nozzle's motion unless "
            "the check was run on this machine ('fine_detail.method'); 'expected' is the smaller of whole chain "
            "and fine detail ('expected_set_by'). The second mode's share at the nozzle comes from PrintSim's own "
            "modal result at bed centre and both X edges (Kalico's two-mode form, read from the two peak heights). "
            "The unmapped bed spread is PrintSim's own workspace map unless set otherwise; "
            "'kalico_default_spread' repeats the figures at Kalico's default +/-5%. With a map, the large-deflection "
            "belt-stiffness shift is added to the map's error. 'second_mode' is Kalico's earlier amplitude rule, "
            "reported only. Linear belt otherwise. Simulated, not hardware-verified. The stock recommendation is "
            "unchanged."
        ),
        "basis": "corner, whole chain and fine detail",
        "fine_detail_method": "interpolated",
        "inputs": {
            "belt_freq_map": settings.belt_freq_map,
            "belt_freq_map_residual_spread_pct": round(100.0 * settings.map_residual_spread, 2),
            "belt_freq_bed_spread": settings.bed_spread_source,
            "belt_freq_bed_spread_pct": round(100.0 * settings.bed_spread, 2),
            "smoother_window_belt_periods": "auto" if settings.window is None else settings.window,
            "smoother_max_motor_accel_factor": settings.max_motor_accel_factor,
            "drive_type": settings.drive_type,
            "foc_ff_source": settings.ff_source,
            "smart_idler_encoder": settings.smart_idler_encoder,
            "awd_diff_encoder_telemetry": settings.awd_diff_encoder_telemetry,
            "load_cell_tensioner": settings.load_cell_tensioner,
            "linear_axis_encoders": settings.linear_axis_encoders,
            "tmd_mass_g": settings.tmd_mass_g,
            "tmd_target": settings.tmd_target,
        },
        "drive_follows_command": settings.drive_follows_command,
        "whole_chain_gain_share": WHOLE_CHAIN_GAIN_SHARE,
        "x": axes["x"],
        "y": axes["y"],
    }



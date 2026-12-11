"""Klipper-exact input-shaper physics, synthetic ADXL345 PSD synthesis, and calibration.

References & Prior Art:
- Klipper firmware `klippy/extras/shaper_defs.py` (`ZV`, `MZV`, `EI`, `2HUMP_EI`,
  `3HUMP_EI` impulse amplitudes/timings and `SHAPER_VIBRATION_REDUCTION = 20.0`).
- Klipper firmware `klippy/extras/shaper_calibrate.py` (`_estimate_shaper`,
  `_get_shaper_smoothing`, `find_shaper_max_accel`, and Klipper's composite
  smoothing/vibration scoring function).
- Klipper commit c339bb0c ("shaper_calibrate: Reworked best shaper recommendations", on master 2025-11-21)
  and Kalico ``main`` ``klippy/extras/shaper_calibrate.py``: the three automatic-selection rules
  reproduced by ``SHAPER_FIRMWARE_RULES``.
- Kalico ``main`` (b24155fd) ``klippy/extras/shaper_defs.py`` (``INPUT_SMOOTHERS``, ``init_smoother``)
  and ``shaper_calibrate.py`` (``estimate_smoother``, ``_get_smoother_smoothing``): the polynomial
  input smoothers ``KALICO_SMOOTHER_NAMES`` and how Kalico scores them.
- Monolith / Kalico community input-shaper benchmarks (`docs/monolith_discord_benchmarks.md`):
  frequency grid extended from Klipper's stock 150 Hz limit up to 220 Hz so high-stiffness
  AWD CoreXY builds (160–190+ Hz resonances) calibrate cleanly without clipping.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from printsim.schema.printdb_bridge import get_reference_constant as _get_printdb_const

SHAPER_NAMES: tuple[str, ...] = ("ZV", "MZV", "EI", "2HUMP_EI", "3HUMP_EI")
# Kalico's polynomial input smoothers, in Kalico's order (``shaper_defs.INPUT_SMOOTHERS``). In Kalico's
# config they are ``smooth_zv`` ... ``smooth_si`` (``kalico_config_shaper_name``). The ``KALICO_``
# prefix keeps them apart from PrintSim's own ``SMOOTH_ZV`` / ``SMOOTH_EI``, which are sin^2-convolved
# approximations and not Kalico's kernels.
KALICO_SMOOTHER_NAMES: tuple[str, ...] = (
    "KALICO_SMOOTH_ZV",
    "KALICO_SMOOTH_MZV",
    "KALICO_SMOOTH_EI",
    "KALICO_SMOOTH_2HUMP_EI",
    "KALICO_SMOOTH_ZVD_EI",
    "KALICO_SMOOTH_SI",
)
ADVANCED_SHAPER_NAMES: tuple[str, ...] = (
    "ZVD",
    "ZVDD",
    "SMOOTH_ZV",
    "SMOOTH_EI",
    "SMOOTH_FLATNESS",
    "SMOOTH_FLATNESS_ZVD",
    "SMOOTH_FLATNESS_EI",
) + KALICO_SMOOTHER_NAMES
# Kalico's inverse-model ("differential flatness") smoothers: the kernel sent to the motor is the
# belt's inverse operator L(D) applied to a smooth bell, so it places exact zeros on the belt
# resonance. Reference: Kalico ``klippy/extras/shaper_defs.py`` (``get_flatness_smoother``,
# ``get_flatness_zvd_smoother``, ``get_flatness_ei_smoother``, ``INVERSE_MODEL_SMOOTHERS``).
INVERSE_MODEL_SHAPER_NAMES: tuple[str, ...] = (
    "SMOOTH_FLATNESS",
    "SMOOTH_FLATNESS_ZVD",
    "SMOOTH_FLATNESS_EI",
)
# Belt-frequency spread across the bed (+/- fraction of the tuned frequency) the inverse-model
# smoothers are scored over, Kalico's ``DEFAULT_INVERSE_MODEL_FREQ_SPREAD``. An exact zero is only as
# good as the frequency it sits at, so these kernels are scored on their worst case over the spread
# instead of at the measured peak alone (Kalico ``shaper_calibrate.py``). 5% is a round figure above
# what PrintSim's belt-branch model gives for a 300 mm CoreXY with the motors and the frame in series
# (about +/-3.5% AWD on open-loop steppers, +/-4.4% AWD with the rotor held by FOC, +/-2% 2WD, +/-5.5%
# if the belt were the only compliance). It was +/-12.3% until 2026-12-02 (Kalico until 710e9bb6,
# 2026-11-30), from a belt-only estimate with shorter fixed runs. No measured bed map backs either
# figure. Keep it equal to `kalico_usable_accel.DEFAULT_BED_SPREAD` and the schema default
# `belt_freq_bed_spread_pct` (tests/test_kalico_usable_accel.py).
INVERSE_MODEL_FREQ_SPREAD: float = 0.05
# Motor acceleration relative to commanded toolhead acceleration (the kernel's L1 norm; the negative
# lobes are the belt-stretch pre-lead). 1.0 for every non-negative kernel.
INVERSE_MODEL_L1_ACCEL_FACTOR: dict[str, float] = {
    "SMOOTH_FLATNESS": 1.169,
    "SMOOTH_FLATNESS_ZVD": 1.127,
    "SMOOTH_FLATNESS_EI": 1.087,
}
FLATNESS_WINDOW_ALPHA: float = 0.70  # single zero pair: t_sm = 0.70 / f
FLATNESS_ZVD_WINDOW_ALPHA: float = 1.18  # double / split zero pairs: t_sm = 1.18 / f
FLATNESS_EI_SPLIT_RATIO: float = 1.16  # split zeros at f / 1.16 and f * 1.16
DEFAULT_SHAPER_DAMPING_RATIO: float = _get_printdb_const(
    "references/dynamics/input-shaping-zv-mzv-ei", "default_damping_ratio", 0.1
)
TEST_DAMPING_RATIOS: tuple[float, ...] = (0.075, 0.1, 0.15)
DEFAULT_TARGET_SMOOTHING: float = 0.12
SHAPER_VIBRATION_REDUCTION: float = 20.0  # Klipper shaper_defs.SHAPER_VIBRATION_REDUCTION
EI_SHAPER_VIB_TOL: float = _get_printdb_const(
    "references/dynamics/input-shaping-zv-mzv-ei", "ei_tolerable_vibration", 0.05
)
_WOBBLESCOPE_REF: str = "references/dynamics/wobblescope-resonance-belt-vibration-methods"
# Minimum climb (fraction of peak height) after a local minimum above half-power for the dip to
# count as the valley before a second peak rather than ripple on the main peak's skirt.
DAMPING_VALLEY_RISE_FRACTION: float = _get_printdb_const(
    _WOBBLESCOPE_REF, "damping_valley_rise_fraction", 0.1
)
# Polynomial EI-family damping-ratio validity caps (wobblescope crates/core/src/shaper.rs):
# polynomial expansion formulas break down at or above these damping ratios.
SHAPER_MAX_DAMPING_RATIO: dict[str, float] = {
    "EI": _get_printdb_const(_WOBBLESCOPE_REF, "shaper_max_damping_ei_ratio", 0.4),
    "2HUMP_EI": _get_printdb_const(_WOBBLESCOPE_REF, "shaper_max_damping_2hump_ei_ratio", 0.3),
    "3HUMP_EI": _get_printdb_const(_WOBBLESCOPE_REF, "shaper_max_damping_3hump_ei_ratio", 0.2),
}
# Firmware whose SHAPER_CALIBRATE automatic pick is reproduced (``KinematicsSpec.shaper_firmware``):
#   "klipper"        Klipper since c339bb0c (master 2025-11-21). Adds two steps to the walk below: a frequency
#                    of the shaper being fitted replaces the leader when it has both less vibration and
#                    less smoothing, and a ZV leader gives way to the first other shaper that leaves
#                    10 % less vibration. On a clean single peak ZV leaves ~0.5 % and MZV 0 %, so this
#                    rule almost never recommends ZV.
#   "klipper_legacy" Klipper before that commit: a later shaper replaces the leader only when its score
#                    is 20 % lower, or 5 % lower with 10 % less smoothing.
#   "kalico"         Kalico main: frequency-weighted vibration estimate from the step response, its own
#                    score and smoothing, thresholds 20 % / (3 % and 1 %), and its own automatic list:
#                    the six polynomial smoothers first, then MZV, EI and 2HUMP_EI (no plain ZV). On a
#                    clean peak it recommends smooth_mzv.
SHAPER_FIRMWARE_RULES: tuple[str, ...] = ("klipper", "klipper_legacy", "kalico")
DEFAULT_SHAPER_FIRMWARE: str = "klipper"
# Which definitions of EI, 2HUMP_EI and 3HUMP_EI a fit uses (``KinematicsSpec.shaper_ei_defs``). The
# firmware changed them separately from its selection rule:
#   "closed_form"   the original closed forms: Klipper before 5da026a337 (2025-09-22), Kalico before
#                   1bf4608f (2026-11-02).
#   "polynomial_missing_comma"
#                   amplitudes and times fitted as polynomials in the damping ratio, with 3HUMP_EI's table
#                   missing a comma: its first amplitude row reads ``3.29160 -1.44380`` as one number, so
#                   ``_get_shaper_from_expansion_coeffs`` takes the row length as 3 and every 3HUMP_EI
#                   pulse loses its cubic term. Klipper 5da026a337 .. 0d1445a723 (2026-03-31), Kalico
#                   1bf4608f .. 9c85e6ec (2026-11-18).
#   "polynomial"    the same with the comma: Klipper since 0d1445a723, Kalico since 9c85e6ec.
# ``auto`` (or None) is the definition each rule's firmware runs now (``DEFAULT_SHAPER_EI_DEFS``): the
# klipper_legacy rule's is the closed form, which Klipper v0.13.0 and every release before it ship.
SHAPER_EI_DEFS: tuple[str, ...] = ("closed_form", "polynomial", "polynomial_missing_comma")
DEFAULT_SHAPER_EI_DEFS: dict[str, str] = {
    "klipper": "polynomial",
    "klipper_legacy": "closed_form",
    "kalico": "polynomial",
}
EI_FAMILY_SHAPER_NAMES: tuple[str, ...] = ("EI", "2HUMP_EI", "3HUMP_EI")
# Kalico ``shaper_calibrate.AUTOTUNE_SHAPERS``, walked in this order by ``find_best_shaper``.
KALICO_AUTOTUNE_SHAPERS: tuple[str, ...] = KALICO_SMOOTHER_NAMES + ("MZV", "EI", "2HUMP_EI")
# What the kalico rule fits when no shaper list is given: its automatic list plus the shapers it reports
# without considering (ZV, 3HUMP_EI), smoothers first as Kalico walks them.
KALICO_FIT_SHAPERS: tuple[str, ...] = KALICO_SMOOTHER_NAMES + SHAPER_NAMES
# Highest test frequency of every firmware-grid fit (Klipper's and Kalico's MAX_SHAPER_FREQ is 150 Hz;
# PrintSim's grid goes to 215 Hz for stiff AWD machines, as the coarse grid does) and the firmware's
# frequency step. Kalico smoothers are always fitted on this grid; every shaper is when a
# ``max_smoothing`` limit is set (``firmware_test_freqs``).
MAX_TEST_FREQ_HZ: float = 215.0
KALICO_MAX_TEST_FREQ_HZ: float = MAX_TEST_FREQ_HZ
KALICO_TEST_FREQ_STEP_HZ: float = 0.2
# ``[resonance_tester] max_smoothing`` / ``SHAPER_CALIBRATE MAX_SMOOTHING=`` (mm), Klipper and Kalico:
# ``minval=0.05``, default None (no limit). ``fit_shaper`` walks its test frequencies from the top down
# and, at the first one whose smoothing exceeds the limit, returns the least-vibration frequency seen
# so far instead of its score-based choice (``calibrate_axis_shapers(max_smoothing_mm=...)``).
MAX_SMOOTHING_MIN_MM: float = 0.05
KLIPPER_ZV_DEMOTION_RATIO: float = 1.1  # c339bb0c: other.vibrs * 1.1 < zv.vibrs replaces ZV
# (score ratio, score ratio with smoothing, smoothing ratio) a challenger must beat to replace the leader
_SELECTION_THRESHOLDS: dict[str, tuple[float, float, float]] = {
    "klipper": (1.2, 1.05, 1.1),
    "klipper_legacy": (1.2, 1.05, 1.1),
    "kalico": (1.2, 1.03, 1.01),
}
KALICO_VIBRATION_THRESHOLD_DIVISOR: float = 33.3  # Kalico _estimate_remaining_vibrations
NONE_SHAPER_ALLOWABLE_RINGING_MM: float = 0.0228  # ~22.8 um allowable unshaped ringing (0.9 / (2*pi)^2)
MIN_FREQ_HZ: float = 5.0
MAX_FREQ_HZ: float = 220.0
# 1.0 Hz bins over [5, 220] Hz. The grid was 108 bins (2.01 Hz) until 2026-11-28: a primary peak a
# few bins wide then sampled differently as it moved between bins, which put a ripple of about
# +/-3 % on the ZV/MZV score ratio. Machines near Klipper's 1.2 switching ratio flipped shaper type
# back and forth for 0.5 % changes in moving mass (26 flips on five examples; 6 at 1.0 Hz, and 6
# again at 0.5 Hz, so the remaining ones are real crossings). Klipper's own PSD is 1.56 Hz.
NUM_FREQ_BINS: int = 216


@dataclass
class ShaperCandidate:
    """Fitted candidate Klipper input shaper evaluated against an axis PSD."""

    name: str
    freq_hz: float
    vibrations_pct: float
    smoothing: float
    max_accel_mm_s2: float
    score: float
    attenuation_curve: np.ndarray
    # Every frequency tried for this shaper, ascending: (freq_hz, vibration ratio, smoothing, score,
    # attenuation, pulses). Current Klipper's selection walk looks through them; not serialized.
    fit_rows: list = field(default_factory=list, repr=False, compare=False)
    # Set when current Klipper's walk moved this shaper off its own best frequency (see
    # ``_walk_shaper_selection``): the candidate ``fit_shaper`` itself chose. Not serialized.
    own_fit: ShaperCandidate | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "freq_hz": round(float(self.freq_hz), 2),
            "vibrations_pct": round(float(self.vibrations_pct), 2),
            "smoothing": round(float(self.smoothing), 5),
            "max_accel_mm_s2": round(float(self.max_accel_mm_s2), 0),
            "score": round(float(self.score), 6),
            "attenuation_curve": [round(float(v), 4) for v in self.attenuation_curve],
        }


@dataclass
class AxisShaperGraph:
    """Full ADXL345-style PSD and Klipper input-shaper calibration report for one axis."""

    axis: str
    freqs_hz: np.ndarray
    raw_psd: np.ndarray
    shaped_psd: np.ndarray
    peak_freq_hz: float
    damping_ratio: float
    recommended_shaper: str
    recommended_freq_hz: float
    recommended_max_accel_mm_s2: float
    candidates: list[ShaperCandidate]
    step_response: dict | None = None
    # Set when the automatic choice was near one of Klipper's thresholds: see
    # ``klipper_selection_close_call``. None when it was clear, or a shaper was chosen by hand.
    close_call: dict | None = None
    # Firmware whose automatic pick ``recommended_shaper`` reproduces (``SHAPER_FIRMWARE_RULES``).
    shaper_firmware: str = DEFAULT_SHAPER_FIRMWARE
    # Definition of EI, 2HUMP_EI and 3HUMP_EI the candidates were fitted with (``SHAPER_EI_DEFS``).
    shaper_ei_defs: str = DEFAULT_SHAPER_EI_DEFS[DEFAULT_SHAPER_FIRMWARE]
    # What stands between this graph and ZV: see ``printsim.fea.shaper_readiness.zv_readiness``.
    zv_readiness: dict | None = None
    # The ``calibrate_axis_shapers`` arguments that produced this graph, so ``refit_axis_shapers``
    # can replay the same fit under another firmware's rule. Not serialized.
    fit_inputs: dict | None = field(default=None, repr=False, compare=False)
    # The firmware's ``max_smoothing`` the fits were limited to (mm); None when there was no limit.
    max_smoothing_mm: float | None = None

    # Damping used to construct the filter pulses, independently of the plant bandwidth.
    shaper_damping_ratio: float = DEFAULT_SHAPER_DAMPING_RATIO

    def to_dict(self) -> dict:
        data = {
            "axis": self.axis,
            "freqs_hz": [round(float(v), 2) for v in self.freqs_hz],
            "raw_psd": [round(float(v), 3) for v in self.raw_psd],
            "shaped_psd": [round(float(v), 3) for v in self.shaped_psd],
            "peak_freq_hz": round(float(self.peak_freq_hz), 2),
            "damping_ratio": round(float(self.damping_ratio), 4),
            "recommended_shaper": self.recommended_shaper,
            "recommended_freq_hz": round(float(self.recommended_freq_hz), 2),
            "recommended_max_accel_mm_s2": round(float(self.recommended_max_accel_mm_s2), 0),
            "candidates": [c.to_dict() for c in self.candidates],
            "close_call": self.close_call,
            "shaper_firmware": self.shaper_firmware,
            "shaper_ei_defs": self.shaper_ei_defs,
            "zv_readiness": self.zv_readiness,
        }
        if self.step_response is not None:
            data["step_response"] = self.step_response
        if self.max_smoothing_mm is not None:
            data["max_smoothing_mm"] = round(float(self.max_smoothing_mm), 4)
        if (self.fit_inputs or {}).get("shaketune_test_max_freq_hz") is not None:
            data["shaper_damping_ratio"] = round(float(self.shaper_damping_ratio), 4)
        return data


def get_zvd_shaper(
    shaper_freq_hz: float,
    damping_ratio: float = DEFAULT_SHAPER_DAMPING_RATIO,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact Klipper ZVD `(A, T)` impulse amplitudes and times (s) from `shaper_defs.py`."""
    if shaper_freq_hz <= 0.0:
        raise ValueError(f"shaper_freq_hz must be positive, got {shaper_freq_hz}")
    if not (0.0 <= damping_ratio < 1.0):
        raise ValueError(f"damping_ratio must be in [0, 1), got {damping_ratio}")

    df = math.sqrt(1.0 - damping_ratio * damping_ratio)
    k = math.exp(-damping_ratio * math.pi / df)
    t_d = 1.0 / (shaper_freq_hz * df)
    amps = np.array([1.0, 2.0 * k, k * k], dtype=float)
    times = np.array([0.0, 0.5 * t_d, t_d], dtype=float)
    return amps, times


def get_shaper_pulses(
    name: str,
    shaper_freq_hz: float,
    damping_ratio: float = DEFAULT_SHAPER_DAMPING_RATIO,
    ei_defs: str = "closed_form",
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact Klipper `(A, T)` impulse amplitudes and times (s) from `shaper_defs.py`.

    ``ei_defs`` (``SHAPER_EI_DEFS``) picks which definition of EI, 2HUMP_EI and 3HUMP_EI to build; the
    other shapers have one definition. The default is the closed form, Klipper's before 2025-09-22.
    The shaper fits pass the definition their firmware used (``resolve_shaper_ei_defs``).
    """
    if shaper_freq_hz <= 0.0:
        raise ValueError(f"shaper_freq_hz must be positive, got {shaper_freq_hz}")
    if not (0.0 <= damping_ratio < 1.0):
        raise ValueError(f"damping_ratio must be in [0, 1), got {damping_ratio}")

    key = name.strip().upper()
    if key == "NONE":
        return np.array([1.0], dtype=float), np.array([0.0], dtype=float)

    if key in EI_FAMILY_SHAPER_NAMES and ei_defs != "closed_form":
        if ei_defs not in SHAPER_EI_DEFS:
            raise ValueError(f"Unknown ei_defs {ei_defs!r}; expected one of {SHAPER_EI_DEFS}.")
        return _polynomial_ei_family_shaper(key, float(shaper_freq_hz), float(damping_ratio), ei_defs)

    if key == "ZVD":
        return get_zvd_shaper(shaper_freq_hz, damping_ratio=damping_ratio)

    df = math.sqrt(1.0 - damping_ratio * damping_ratio)
    t_d = 1.0 / (shaper_freq_hz * df)

    if key == "ZV":
        k = math.exp(-damping_ratio * math.pi / df)
        amps = np.array([1.0, k], dtype=float)
        times = np.array([0.0, 0.5 * t_d], dtype=float)
        return amps, times

    if key == "MZV":
        k = math.exp(-0.75 * damping_ratio * math.pi / df)
        a1 = 1.0 - 1.0 / math.sqrt(2.0)
        a2 = (math.sqrt(2.0) - 1.0) * k
        a3 = a1 * k * k
        amps = np.array([a1, a2, a3], dtype=float)
        times = np.array([0.0, 0.375 * t_d, 0.75 * t_d], dtype=float)
        return amps, times

    v_tol = EI_SHAPER_VIB_TOL
    k = math.exp(-damping_ratio * math.pi / df)

    if key == "EI":
        a1 = 0.25 * (1.0 + v_tol)
        a2 = 0.5 * (1.0 - v_tol) * k
        a3 = a1 * k * k
        amps = np.array([a1, a2, a3], dtype=float)
        times = np.array([0.0, 0.5 * t_d, t_d], dtype=float)
        return amps, times

    if key == "2HUMP_EI":
        v2 = v_tol * v_tol
        x = pow(v2 * (math.sqrt(1.0 - v2) + 1.0), 1.0 / 3.0)
        a1 = (3.0 * x * x + 2.0 * x + 3.0 * v2) / (16.0 * x)
        a2 = (0.5 - a1) * k
        a3 = a2 * k
        a4 = a1 * k * k * k
        amps = np.array([a1, a2, a3, a4], dtype=float)
        times = np.array([0.0, 0.5 * t_d, t_d, 1.5 * t_d], dtype=float)
        return amps, times

    if key == "3HUMP_EI":
        k2 = k * k
        a1 = 0.0625 * (1.0 + 3.0 * v_tol + 2.0 * math.sqrt(2.0 * (v_tol + 1.0) * v_tol))
        a2 = 0.25 * (1.0 - v_tol) * k
        a3 = (0.5 * (1.0 + v_tol) - 2.0 * a1) * k2
        a4 = a2 * k2
        a5 = a1 * k2 * k2
        amps = np.array([a1, a2, a3, a4, a5], dtype=float)
        times = np.array([0.0, 0.5 * t_d, t_d, 1.5 * t_d, 2.0 * t_d], dtype=float)
        return amps, times

    if key == "ZVDD":
        # Singhose (1994) 4-impulse Zero-Vibration Double-Derivative shaper
        denom = (1.0 + k) ** 3
        amps = np.array([1.0, 3.0 * k, 3.0 * k * k, k * k * k], dtype=float) / denom
        times = np.array([0.0, 0.5 * t_d, t_d, 1.5 * t_d], dtype=float)
        return amps, times

    if key in ("SMOOTH_ZV", "SMOOTH_EI"):
        base_name = "ZV" if key == "SMOOTH_ZV" else "EI"
        return _build_smooth_shaper(base_name, shaper_freq_hz, damping_ratio)

    if key == "SMOOTH_FLATNESS":
        return _build_smooth_flatness_shaper(shaper_freq_hz, damping_ratio)

    if key == "SMOOTH_FLATNESS_ZVD":
        return _build_flatness_dual_shaper(shaper_freq_hz, shaper_freq_hz, damping_ratio)

    if key == "SMOOTH_FLATNESS_EI":
        return _build_flatness_dual_shaper(
            shaper_freq_hz / FLATNESS_EI_SPLIT_RATIO,
            shaper_freq_hz * FLATNESS_EI_SPLIT_RATIO,
            damping_ratio,
        )

    if key in _KALICO_SMOOTHERS:
        return kalico_smoother_pulses(key, shaper_freq_hz)

    valid = SHAPER_NAMES + ADVANCED_SHAPER_NAMES
    raise ValueError(f"Unknown Klipper shaper name '{name}'. Expected one of {valid}.")


SHAPER_REGISTRY: dict[str, dict[str, object]] = {
    "NONE": {"min_freq_hz": 5.0, "hi_mult": 1.0, "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO: get_shaper_pulses("NONE", f, d)},
    "ZV": {"min_freq_hz": 21.0, "hi_mult": 1.35, "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO: get_shaper_pulses("ZV", f, d)},
    "MZV": {"min_freq_hz": 23.0, "hi_mult": 1.35, "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO: get_shaper_pulses("MZV", f, d)},
    "ZVD": {"min_freq_hz": 29.0, "hi_mult": 1.50, "builder": get_zvd_shaper},
    "EI": {"min_freq_hz": 29.0, "hi_mult": 1.50, "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO: get_shaper_pulses("EI", f, d)},
    "2HUMP_EI": {"min_freq_hz": 39.0, "hi_mult": 2.00, "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO: get_shaper_pulses("2HUMP_EI", f, d)},
    "3HUMP_EI": {"min_freq_hz": 48.0, "hi_mult": 2.00, "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO: get_shaper_pulses("3HUMP_EI", f, d)},
    "ZVDD": {"min_freq_hz": 29.0, "hi_mult": 1.50, "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO: get_shaper_pulses("ZVDD", f, d)},
    "SMOOTH_ZV": {"min_freq_hz": 21.0, "hi_mult": 1.35, "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO: get_shaper_pulses("SMOOTH_ZV", f, d)},
    "SMOOTH_EI": {"min_freq_hz": 29.0, "hi_mult": 1.50, "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO: get_shaper_pulses("SMOOTH_EI", f, d)},
    "SMOOTH_FLATNESS": {"min_freq_hz": 21.0, "hi_mult": 1.50, "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO: get_shaper_pulses("SMOOTH_FLATNESS", f, d)},
    "SMOOTH_FLATNESS_ZVD": {"min_freq_hz": 21.5, "hi_mult": 1.50, "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO: get_shaper_pulses("SMOOTH_FLATNESS_ZVD", f, d)},
    "SMOOTH_FLATNESS_EI": {"min_freq_hz": 21.5, "hi_mult": 1.50, "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO: get_shaper_pulses("SMOOTH_FLATNESS_EI", f, d)},
}


# Kalico main ``shaper_defs.INPUT_SMOOTHERS`` (b24155fd): name -> (polynomial coefficients, highest
# power first, exactly as in ``get_*_smoother``; ``t_sm * f``; ``min_freq`` in Hz). Each is a kernel
# ``w(tau) >= 0`` on ``[-t_sm/2, t_sm/2]`` with unit area and ``w = 0`` at both ends, optimised by
# Kalico so the residual vibration stays under 5 % over a band of frequencies. ``damping_ratio`` does
# not enter. ``min_freq`` puts Kalico's projected max accel near 1000 mm/s^2.
_KALICO_SMOOTHERS: dict[str, tuple[tuple[float, ...], float, float]] = {
    "KALICO_SMOOTH_ZV": (
        (-118.4265334338076, 5.861885495127615, 29.52796003014231, -1.465471373781904, 0.01966833207740377),
        0.8025,
        18.0,
    ),
    "KALICO_SMOOTH_MZV": (
        (
            -1906.717580206364, 125.8892756660212, 698.0200035767849, -37.75923018121473,
            -62.18762409216703, 1.57172781617736, 1.713117990217123,
        ),
        0.95625,
        20.0,
    ),
    "KALICO_SMOOTH_EI": (
        (
            -1797.048868963208, 120.5310596109878, 669.6653197989012, -35.71975707450795,
            -62.49388325512682, 1.396748042940248, 1.848276903900512,
        ),
        1.06625,
        21.0,
    ),
    "KALICO_SMOOTH_2HUMP_EI": (
        (
            -22525.88434486782, 2524.826047114184, 10554.22832043971, -1051.778387878068,
            -1475.914693073253, 121.2177946817349, 57.95603221424528, -4.018706414213658,
            0.8375784787864095,
        ),
        1.14875,
        21.5,
    ),
    "KALICO_SMOOTH_ZVD_EI": (
        (
            -18835.07746719777, 1914.349309746547, 8786.608981369287, -807.3061869131075,
            -1209.429748155012, 96.48879052981883, 43.1595785340444, -3.577268915175282,
            1.083220648523371,
        ),
        1.475,
        26.0,
    ),
    "KALICO_SMOOTH_SI": (
        (
            -6186.76006449789, 1206.747198930197, 2579.985143622855, -476.8554763069169,
            -295.546608490564, 52.69679971161049, 4.234582468800491, -2.226157642004671,
            1.267781046297883,
        ),
        1.245,
        21.5,
    ),
}
for _name, (_coeffs, _t_sm_factor, _min_freq) in _KALICO_SMOOTHERS.items():
    SHAPER_REGISTRY[_name] = {
        "min_freq_hz": _min_freq,
        "hi_mult": 1.50,
        "builder": lambda f, d=DEFAULT_SHAPER_DAMPING_RATIO, _n=_name: get_shaper_pulses(_n, f, d),
    }
del _name, _coeffs, _t_sm_factor, _min_freq


# Klipper ``shaper_defs.py`` since 5da026a337 (2025-09-22; the same tables in Kalico since 1bf4608f):
# 2HUMP_EI and 3HUMP_EI pulse times (in units of 1 / shaper_freq) and amplitudes as cubics in the damping
# ratio, constant term first (``_get_shaper_from_expansion_coeffs``).
_2HUMP_EI_T: tuple[tuple[float, ...], ...] = (
    (0.0, 0.0, 0.0, 0.0),
    (0.49890, 0.16270, -0.54262, 6.16180),
    (0.99748, 0.18382, -1.58270, 8.17120),
    (1.49920, -0.09297, -0.28338, 1.85710),
)
_2HUMP_EI_A: tuple[tuple[float, ...], ...] = (
    (0.16054, 0.76699, 2.26560, -1.22750),
    (0.33911, 0.45081, -2.58080, 1.73650),
    (0.34089, -0.61533, -0.68765, 0.42261),
    (0.15997, -0.60246, 1.00280, -0.93145),
)
_3HUMP_EI_T: tuple[tuple[float, ...], ...] = (
    (0.0, 0.0, 0.0, 0.0),
    (0.49974, 0.23834, 0.44559, 12.4720),
    (0.99849, 0.29808, -2.36460, 23.3990),
    (1.49870, 0.10306, -2.01390, 17.0320),
    (1.99960, -0.28231, 0.61536, 5.40450),
)
_3HUMP_EI_A: tuple[tuple[float, ...], ...] = (
    (0.11275, 0.76632, 3.29160, -1.44380),
    (0.23698, 0.61164, -2.57850, 4.85220),
    (0.30008, -0.19062, -2.14560, 0.13744),
    (0.23775, -0.73297, 0.46885, -2.08650),
    (0.11244, -0.45439, 0.96382, -1.46000),
)
# The same table as Klipper 5da026a337 .. 0d1445a723 and Kalico 1bf4608f .. 9c85e6ec wrote it: the missing
# comma in ``[0.11275, 0.76632, 3.29160 -1.44380]`` leaves a 3-entry first row.
_3HUMP_EI_A_MISSING_COMMA: tuple[tuple[float, ...], ...] = (
    (0.11275, 0.76632, 3.29160 - 1.44380),
) + _3HUMP_EI_A[1:]


def _shaper_from_expansion_coeffs(
    shaper_freq_hz: float,
    damping_ratio: float,
    t: tuple[tuple[float, ...], ...],
    a: tuple[tuple[float, ...], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Klipper ``_get_shaper_from_expansion_coeffs``: each pulse's time and amplitude by Horner's rule.

    The polynomial order is the length of the first amplitude row, for every pulse, as in Klipper. That
    is what makes the missing comma drop the cubic term of all five 3HUMP_EI pulses.
    """
    tau = 1.0 / shaper_freq_hz
    k = len(a[0])
    times, amps = [], []
    for t_i, a_i in zip(t, a):
        u, v = t_i[k - 1], a_i[k - 1]
        for j in range(k - 1):
            u = u * damping_ratio + t_i[k - j - 2]
            v = v * damping_ratio + a_i[k - j - 2]
        times.append(u * tau)
        amps.append(v)
    return np.asarray(amps, dtype=float), np.asarray(times, dtype=float)


def _polynomial_ei_shaper(shaper_freq_hz: float, damping_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Klipper ``get_ei_shaper`` since 5da026a337 (Kalico since 1bf4608f): the outer amplitudes and the
    middle time fitted as polynomials in damping (the closed form has ``a1 = (1 + v) / 4``, ``t2 = t_d / 2``)."""
    v_tol = 1.0 / SHAPER_VIBRATION_REDUCTION
    df = math.sqrt(1.0 - damping_ratio**2)
    t_d = 1.0 / (shaper_freq_hz * df)
    dr = damping_ratio
    a1 = (0.24968 + 0.24961 * v_tol) + ((0.80008 + 1.23328 * v_tol) + (0.49599 + 3.17316 * v_tol) * dr) * dr
    a3 = (0.25149 + 0.21474 * v_tol) + ((-0.83249 + 1.41498 * v_tol) + (0.85181 - 4.90094 * v_tol) * dr) * dr
    a2 = 1.0 - a1 - a3
    t2 = 0.4999 + (
        ((0.46159 + 8.57843 * v_tol) * v_tol)
        + (((4.26169 - 108.644 * v_tol) * v_tol) + ((1.75601 + 336.989 * v_tol) * v_tol) * dr) * dr
    ) * dr
    return np.array([a1, a2, a3], dtype=float), np.array([0.0, t2 * t_d, t_d], dtype=float)


def _polynomial_ei_family_shaper(
    key: str, shaper_freq_hz: float, damping_ratio: float, ei_defs: str
) -> tuple[np.ndarray, np.ndarray]:
    """EI / 2HUMP_EI / 3HUMP_EI under ``ei_defs`` ``polynomial`` or ``polynomial_missing_comma``."""
    max_dr = SHAPER_MAX_DAMPING_RATIO.get(key)
    if max_dr is not None and damping_ratio > max_dr:
        raise ValueError(
            f"{key} polynomial shaper requires damping_ratio <= {max_dr}, got {damping_ratio}"
        )
    if key == "EI":
        return _polynomial_ei_shaper(shaper_freq_hz, damping_ratio)
    if key == "2HUMP_EI":
        return _shaper_from_expansion_coeffs(shaper_freq_hz, damping_ratio, _2HUMP_EI_T, _2HUMP_EI_A)
    a = _3HUMP_EI_A_MISSING_COMMA if ei_defs == "polynomial_missing_comma" else _3HUMP_EI_A
    return _shaper_from_expansion_coeffs(shaper_freq_hz, damping_ratio, _3HUMP_EI_T, a)


def kalico_shaper_pulses(
    name: str,
    shaper_freq_hz: float,
    damping_ratio: float = DEFAULT_SHAPER_DAMPING_RATIO,
    ei_defs: str = DEFAULT_SHAPER_EI_DEFS["kalico"],
) -> tuple[np.ndarray, np.ndarray]:
    """A shaper as Kalico defines it, for the kalico rule.

    EI, 2HUMP_EI and 3HUMP_EI are the damping-polynomial fits (``ei_defs``, by default current Kalico's,
    with 3HUMP_EI's comma fixed on 2026-11-18); ZV, MZV, ZVD and the rest are the same as Klipper's
    (``get_shaper_pulses``).
    """
    return get_shaper_pulses(str(name).strip().upper(), shaper_freq_hz, damping_ratio=damping_ratio, ei_defs=ei_defs)


def kalico_config_shaper_name(name: str) -> str:
    """The ``shaper_type`` to write in Kalico's / Klipper's config for a PrintSim shaper name.

    ``KALICO_SMOOTH_MZV`` -> ``smooth_mzv``; every other name is just lower-cased (``MZV`` -> ``mzv``).
    """
    key = str(name).strip().upper()
    if key in _KALICO_SMOOTHERS:
        key = key.removeprefix("KALICO_")
    return key.lower()


def kalico_smoother(name: str, shaper_freq_hz: float) -> tuple[np.ndarray, float]:
    """Kalico ``init_smoother(coeffs, t_sm, normalize_coeffs=True)``: ``(C, t_sm)`` for ``name`` at ``f``.

    ``w(tau) = sum_k C[k] * tau^k`` for ``tau`` in ``[-t_sm/2, t_sm/2]`` (s), ``t_sm = factor / f``.
    The trajectory Kalico sends to the motors is ``x_sm(T) = integral(x(T - tau) * w(tau) dtau)``.
    """
    key = str(name).strip().upper()
    if key not in _KALICO_SMOOTHERS:
        raise ValueError(f"Unknown Kalico smoother '{name}'. Expected one of {KALICO_SMOOTHER_NAMES}.")
    if shaper_freq_hz <= 0.0:
        raise ValueError(f"shaper_freq_hz must be positive, got {shaper_freq_hz}")
    coeffs, t_sm_factor, _ = _KALICO_SMOOTHERS[key]
    t_sm = t_sm_factor / float(shaper_freq_hz)
    inv_t_sm = inv_t_sm_n = 1.0 / t_sm
    n = len(coeffs)
    c = [0.0] * n
    for i in range(n - 1, -1, -1):
        c[n - i - 1] = coeffs[i] * inv_t_sm_n
        inv_t_sm_n *= inv_t_sm
    return np.asarray(c, dtype=float), t_sm


def _poly_eval(coeffs_ascending: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Horner evaluation of ``sum_k c[k] * t^k`` in Kalico's order (bit-identical to its loops)."""
    w = np.zeros(np.shape(t), dtype=float)
    for c in coeffs_ascending[::-1]:
        w = w * t + c
    return w


def kalico_smoother_pulses(name: str, shaper_freq_hz: float, n_taps: int = 65) -> tuple[np.ndarray, np.ndarray]:
    """A Kalico smoother as a dense ``(A, T)`` pulse train, for code that works on pulse trains.

    The kernel is sampled on ``n_taps`` Simpson nodes over ``[0, t_sm]`` (the window delayed by
    ``t_sm/2`` to make it causal), so the pulse at delay ``tau + t_sm/2`` weighs ``w(tau)``. 65 taps
    keep the Klipper residual within 4e-4 of the continuous kernel up to 12x the smoother frequency.
    The kalico rule never scores this form: it scores the polynomial itself, as Kalico does
    (``kalico_estimate_smoother``, ``kalico_smoother_smoothing``).
    """
    key = str(name).strip().upper()
    _, t_sm = kalico_smoother(key, shaper_freq_hz)  # validates name and frequency
    amps, unit_times = _kalico_smoother_unit_pulses(key, int(n_taps))
    return amps.copy(), unit_times * t_sm


@lru_cache(maxsize=32)
def _kalico_smoother_unit_pulses(name: str, n_taps: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalised pulse amplitudes and times / ``t_sm``: tuning only rescales the time axis."""
    coeffs, t_sm = kalico_smoother(name, 1.0)
    tau, weights = _flatness_quadrature(n_taps)
    w = np.maximum(_poly_eval(coeffs, tau * t_sm), 0.0)  # ends are 0 to ~1e-14 either side
    amps = w * weights
    amps /= float(np.sum(amps))
    unit_times = tau + 0.5
    amps.setflags(write=False)
    unit_times.setflags(write=False)
    return amps, unit_times


def _flatness_quadrature(n_taps: int = 65) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric quadrature nodes on `[-1/2, 1/2]` and composite Simpson/trapezoidal weights."""
    if n_taps < 3:
        raise ValueError(f"n_taps must be >= 3, got {n_taps}")
    tau = np.linspace(-0.5, 0.5, n_taps, dtype=float)
    weights = np.ones(n_taps, dtype=float)
    if n_taps % 2 == 1:
        weights[1:-1:2] = 4.0
        weights[2:-2:2] = 2.0
    else:
        weights[1:-1] = 2.0
    return tau, weights


def get_flatness_toolhead_bell(
    shaper_freq_hz: float,
    n_taps: int = 65,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the sextic bell `w0(tau) = (35/16)(1 - 4*tau^2)^3` the nozzle follows.

    This is single-zero `SMOOTH_FLATNESS` after the belt plant, if the belt model holds. It is the
    kernel to synchronise the extruder to. Do NOT score smoothing or max accel on it: the belt
    narrows what the toolhead does for every kernel by the same `2 / omega_b^2` of second moment,
    conventional shapers included, so the kernels sent to the motor are the like-for-like comparison
    (Kalico `shaper_defs.INVERSE_MODEL_SMOOTHERS`). Scoring only this smoother on its toolhead side
    was worth a 3.8x higher recommended acceleration until 2026-11-30.
    """
    if shaper_freq_hz <= 0.0:
        raise ValueError(f"shaper_freq_hz must be positive, got {shaper_freq_hz}")
    alpha = FLATNESS_WINDOW_ALPHA
    t_sm = alpha / float(shaper_freq_hz)
    tau, weights = _flatness_quadrature(n_taps)
    w0 = (35.0 / 16.0) * ((1.0 - 4.0 * tau * tau) ** 3)
    amps = w0 * weights
    amps /= float(np.sum(amps))
    times = (tau + 0.5) * t_sm
    return amps, times


def _build_smooth_flatness_shaper(
    shaper_freq_hz: float,
    damping_ratio: float,
    n_taps: int = 65,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Kalico `SMOOTH_FLATNESS` inverse-plant kernel over `t_sm = 0.70 / f_n`."""
    alpha = FLATNESS_WINDOW_ALPHA
    t_sm = alpha / float(shaper_freq_hz)
    c = 1.0 / ((2.0 * math.pi * alpha) ** 2)
    d = float(damping_ratio) / (math.pi * alpha)
    tau, weights = _flatness_quadrature(n_taps)
    w_flat = (35.0 / 16.0) * (
        -64.0 * (tau**6)
        - 384.0 * d * (tau**5)
        + (48.0 - 1920.0 * c) * (tau**4)
        + 192.0 * d * (tau**3)
        + (-12.0 + 576.0 * c) * (tau**2)
        - 24.0 * d * tau
        + (1.0 - 24.0 * c)
    )
    amps = w_flat * weights
    amps /= float(np.sum(amps))
    times = (tau + 0.5) * t_sm
    return amps, times


def _build_flatness_dual_shaper(
    freq1_hz: float,
    freq2_hz: float,
    damping_ratio: float,
    n_taps: int = 65,
    window_alpha: float = FLATNESS_ZVD_WINDOW_ALPHA,
) -> tuple[np.ndarray, np.ndarray]:
    """Kalico degree-10 inverse-model kernel `L1(D) * L2(D) * w0(tau)` with two zero pairs.

    `w0(tau) = (693/256) * (1 - 4*tau^2)^5` over `t_sm = window_alpha / sqrt(f1 * f2)`; each
    `L_i(D) = 1 + (2*zeta/omega_i) D + D^2 / omega_i^2` is the inverse of one belt mode, so the
    kernel has an exact zero pair at each of `freq1_hz` and `freq2_hz`. `f1 == f2` with
    `window_alpha=1.18` is `smooth_flatness_zvd`; `f / 1.16` and `f * 1.16` is
    `smooth_flatness_ei`; distinct `(f1, f2)` with `window_alpha=1.35` is Kalico's
    `smooth_dual_flatness` (strictly nonnegative, `L1 = 1.000`). Mirrors Kalico
    `shaper_defs.get_flatness_dual_smoother`.
    """
    f1 = float(freq1_hz)
    f2 = float(freq2_hz)
    if f1 <= 0.0 or f2 <= 0.0:
        raise ValueError(f"zero frequencies must be positive, got {freq1_hz}, {freq2_hz}")
    zeta = float(damping_ratio)
    t_sm = float(window_alpha) / math.sqrt(f1 * f2)
    w1 = 2.0 * math.pi * f1 * t_sm
    w2 = 2.0 * math.pi * f2 * t_sm
    a1, a2 = 2.0 * zeta / w1, 1.0 / (w1 * w1)
    b1, b2 = 2.0 * zeta / w2, 1.0 / (w2 * w2)
    # Derivatives are taken in the delay variable, so H(s) = L1(s) * L2(s) * W0(s).
    bell = np.polynomial.Polynomial(
        (693.0 / 256.0) * np.array([1.0, 0.0, -20.0, 0.0, 160.0, 0.0, -640.0, 0.0, 1280.0, 0.0, -1024.0])
    )
    tau, weights = _flatness_quadrature(n_taps)
    kernel = np.zeros_like(tau)
    for coeff, order in (
        (1.0, 0),
        (a1 + b1, 1),
        (a2 + b2 + a1 * b1, 2),
        (a1 * b2 + a2 * b1, 3),
        (a2 * b2, 4),
    ):
        kernel += coeff * (bell.deriv(order)(tau) if order else bell(tau))
    amps = kernel * weights
    amps /= float(np.sum(amps))
    times = (tau + 0.5) * t_sm
    return amps, times


def build_smooth_dual_flatness_shaper(
    freq1_hz: float,
    freq2_hz: float,
    damping_ratio: float = 0.05,
    *,
    window_alpha: float = 1.35,
    n_taps: int = 65,
) -> tuple[np.ndarray, np.ndarray]:
    """Kalico `smooth_dual_flatness` dual-mode degree-10 inverse smoother at `(freq1_hz, freq2_hz)`."""
    return _build_flatness_dual_shaper(
        freq1_hz,
        freq2_hz,
        damping_ratio,
        n_taps=n_taps,
        window_alpha=window_alpha,
    )


def build_dual_zv_shaper(
    freq1_hz: float,
    freq2_hz: float,
    damping_ratio: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Kalico `dual_zv` 4-impulse convolved shaper `ZV(freq1_hz) * ZV(freq2_hz)`."""
    a1, t1 = get_shaper_pulses("ZV", float(freq1_hz), damping_ratio=float(damping_ratio))
    a2, t2 = get_shaper_pulses("ZV", float(freq2_hz), damping_ratio=float(damping_ratio))
    pairs: list[tuple[float, float]] = []
    for ai, ti in zip(a1, t1, strict=True):
        for aj, tj in zip(a2, t2, strict=True):
            pairs.append((float(ti + tj), float(ai * aj)))
    pairs.sort(key=lambda item: item[0])
    times = np.array([p[0] for p in pairs], dtype=float)
    amps = np.array([p[1] for p in pairs], dtype=float)
    amps /= float(np.sum(amps))
    return amps, times


def _build_smooth_shaper(
    base_name: str,
    shaper_freq_hz: float,
    damping_ratio: float,
    tau_cycles: float = 0.75,
    steps_per_quarter_cycle: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Kalico-style C1/C2 smooth kernel shaper over `[0, T_s]` eliminating jerk jumps & high harmonics."""
    amps_base, times_base = get_shaper_pulses(base_name, shaper_freq_hz, damping_ratio=damping_ratio)
    df = math.sqrt(1.0 - damping_ratio * damping_ratio)
    t_d = 1.0 / (shaper_freq_hz * df)
    dt = (0.25 * t_d) / float(steps_per_quarter_cycle)

    n_win = int(round(tau_cycles * t_d / dt)) + 1
    u = np.linspace(0.0, 1.0, n_win)
    kernel = np.sin(math.pi * u) ** 2
    if n_win > 2 and kernel[0] <= 1e-12 and kernel[-1] <= 1e-12:
        kernel = kernel[1:-1]
    kernel /= float(np.sum(kernel))

    m = len(kernel)
    t_last_base = float(times_base[-1])
    n_total = int(round((t_last_base + (m - 1) * dt) / dt)) + 1
    amps = np.zeros(n_total, dtype=float)
    for a_b, t_b in zip(amps_base, times_base):
        idx0 = int(round(float(t_b) / dt))
        amps[idx0 : idx0 + m] += float(a_b) * kernel

    times = np.arange(n_total, dtype=float) * dt
    amps /= float(np.sum(amps))
    return amps, times


def convolve_shapers(
    shaper_a: tuple[np.ndarray | Sequence[float], np.ndarray | Sequence[float]],
    shaper_b: tuple[np.ndarray | Sequence[float], np.ndarray | Sequence[float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Convolve two discrete input shapers for multi-mode vibration cancellation."""
    amps_a = np.asarray(shaper_a[0], dtype=float)
    times_a = np.asarray(shaper_a[1], dtype=float)
    amps_b = np.asarray(shaper_b[0], dtype=float)
    times_b = np.asarray(shaper_b[1], dtype=float)
    if (
        amps_a.size == 0
        or amps_b.size == 0
        or amps_a.size != times_a.size
        or amps_b.size != times_b.size
    ):
        raise ValueError("Both shapers must contain matching non-empty amplitude and time arrays.")

    raw_amps = (amps_a[:, None] * amps_b[None, :]).ravel()
    raw_times = (times_a[:, None] + times_b[None, :]).ravel()
    order = np.argsort(raw_times, kind="mergesort")
    sorted_t = raw_times[order]
    sorted_a = raw_amps[order]

    merged_t: list[float] = []
    merged_a: list[float] = []
    for t_val, a_val in zip(sorted_t, sorted_a):
        if merged_t and abs(float(t_val) - merged_t[-1]) <= 1e-12:
            merged_a[-1] += float(a_val)
        else:
            merged_t.append(float(t_val))
            merged_a.append(float(a_val))

    amps_out = np.asarray(merged_a, dtype=float)
    times_out = np.asarray(merged_t, dtype=float)
    times_out -= times_out[0]
    total_a = float(np.sum(amps_out))
    if total_a > 0.0:
        amps_out /= total_a
    return amps_out, times_out


def apply_shaper_to_trajectory(
    t_s: np.ndarray | Sequence[float],
    pos_m: np.ndarray | Sequence[float],
    shaper: tuple[np.ndarray | Sequence[float], np.ndarray | Sequence[float]],
) -> np.ndarray:
    """Convolve trajectory `pos_m(t_s)` with shaper impulses via continuous linear interpolation."""
    t_arr = np.asarray(t_s, dtype=float)
    p_arr = np.asarray(pos_m, dtype=float)
    amps = np.asarray(shaper[0], dtype=float)
    times = np.asarray(shaper[1], dtype=float)
    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError("t_s must be a non-empty 1D time array.")
    if p_arr.shape[0] != t_arr.size:
        raise ValueError("pos_m first dimension must match len(t_s).")
    amps_sum = float(np.sum(amps))
    if amps_sum <= 0.0:
        raise ValueError("Shaper impulse amplitudes must sum to a positive value.")
    weights = amps / amps_sum

    if p_arr.ndim == 1:
        out = np.zeros_like(p_arr, dtype=float)
        for w_i, tau_i in zip(weights, times):
            out += w_i * np.interp(t_arr - tau_i, t_arr, p_arr, left=p_arr[0], right=p_arr[-1])
        return out

    flat = p_arr.reshape(t_arr.size, -1)
    out_flat = np.zeros_like(flat, dtype=float)
    for col in range(flat.shape[1]):
        p_col = flat[:, col]
        acc = np.zeros(t_arr.size, dtype=float)
        for w_i, tau_i in zip(weights, times):
            acc += w_i * np.interp(t_arr - tau_i, t_arr, p_col, left=p_col[0], right=p_col[-1])
        out_flat[:, col] = acc
    return out_flat.reshape(p_arr.shape)


def apply_biquad_notch(
    freqs_hz: np.ndarray | Sequence[float] | float,
    f_notch_hz: float,
    zeta_zero: float = 0.03,
    zeta_pole: float = 0.35,
) -> np.ndarray:
    """Return 2nd-order biquad notch magnitude `|H_notch(jw)|` over `freqs_hz`."""
    if f_notch_hz <= 0.0:
        raise ValueError(f"f_notch_hz must be positive, got {f_notch_hz}")
    freqs = np.asarray(freqs_hz, dtype=float)
    r = freqs / float(f_notch_hz)
    one_m_r2 = 1.0 - r * r
    num = one_m_r2 * one_m_r2 + (2.0 * float(zeta_zero) * r) ** 2
    den = one_m_r2 * one_m_r2 + (2.0 * float(zeta_pole) * r) ** 2
    return np.sqrt(num / np.maximum(den, 1e-18))


def biquad_notch_params_from_db_q(depth_db: float, q: float) -> tuple[float, float, float]:
    """Return `(zeta_zero, zeta_pole, max_phase_lag_deg)` for depth-limited TMC4671 `BIQUAD_T` notch."""
    if q <= 0.0:
        raise ValueError(f"q must be positive, got {q}")
    if depth_db < 0.0:
        raise ValueError(f"depth_db must be non-negative, got {depth_db}")
    zeta_pole = 1.0 / (2.0 * float(q))
    zeta_zero = zeta_pole * (10.0 ** (-float(depth_db) / 20.0))
    if zeta_zero >= zeta_pole:
        return zeta_zero, zeta_pole, 0.0
    # Exact peak lag over r in (0, 1) occurs at 2r/(1-r^2) = 1 / sqrt(zeta_zero * zeta_pole)
    ratio = zeta_pole / max(zeta_zero, 1e-15)
    max_phase_lag_deg = math.degrees(math.atan(math.sqrt(ratio)) - math.atan(1.0 / math.sqrt(ratio)))
    return zeta_zero, zeta_pole, max_phase_lag_deg


def estimate_shaper(
    shaper: tuple[np.ndarray, np.ndarray],
    test_freqs: np.ndarray | Sequence[float] | float,
    test_damping_ratio: float = DEFAULT_SHAPER_DAMPING_RATIO,
) -> np.ndarray:
    """Compute Klipper exact residual vibration ratio `V(f)` in `[0, 1]` over `test_freqs`."""
    amps, times = shaper
    amps_arr = np.asarray(amps, dtype=float)
    times_arr = np.asarray(times, dtype=float)
    freqs = np.atleast_1d(np.asarray(test_freqs, dtype=float))

    omega = 2.0 * math.pi * freqs
    damping = test_damping_ratio * omega
    omega_d = omega * math.sqrt(1.0 - test_damping_ratio * test_damping_ratio)
    inv_d = 1.0 / float(np.sum(amps_arr))
    t_last = float(times_arr[-1])

    dt_tail = t_last - times_arr[None, :]
    decay = amps_arr[None, :] * np.exp(-damping[:, None] * dt_tail)
    phase = omega_d[:, None] * times_arr[None, :]
    s_sum = np.sum(decay * np.sin(phase), axis=1)
    c_sum = np.sum(decay * np.cos(phase), axis=1)
    return inv_d * np.sqrt(s_sum * s_sum + c_sum * c_sum)


def get_shaper_smoothing(
    shaper: tuple[np.ndarray, np.ndarray],
    accel: float = 5000.0,
    scv: float = 5.0,
) -> float:
    """Compute Klipper trajectory smoothing (mm) for 90-deg and 180-deg corners."""
    return prepare_shaper_smoothing(shaper)(accel, scv)


def prepare_shaper_smoothing(
    shaper: tuple[np.ndarray, np.ndarray],
) -> Callable[[float, float], float]:
    """Return ``smoothing_mm(accel, scv)`` for one shaper with accel-independent terms hoisted.

    Bisection solvers and per-corner G-code checks evaluate the same shaper at many
    accelerations; the pulse centroid, post-centroid mask, and 180-deg second moment do not depend
    on ``accel``/``scv``, so they are computed once here. Results are bit-identical to evaluating
    the full Klipper expression each call.
    """
    amps, times = shaper
    amps_arr = np.asarray(amps, dtype=float)
    times_arr = np.asarray(times, dtype=float)

    inv_d = 1.0 / float(np.sum(amps_arr))
    ts = float(np.sum(amps_arr * times_arr)) * inv_d

    mask = times_arr >= ts
    dt_pos = times_arr[mask] - ts
    amps_pos = amps_arr[mask]
    second_moment = float(np.sum(amps_arr * ((times_arr - ts) ** 2)))
    sqrt2 = math.sqrt(2.0)

    def _smoothing(accel: float = 5000.0, scv: float = 5.0) -> float:
        offset_90 = sqrt2 * inv_d * float(np.sum(amps_pos * (scv + 0.5 * accel * dt_pos) * dt_pos))
        offset_180 = 0.5 * accel * inv_d * second_moment
        return max(offset_90, offset_180)

    return _smoothing


def find_shaper_max_accel(
    shaper: tuple[np.ndarray, np.ndarray],
    scv: float = 5.0,
    target_smoothing: float = DEFAULT_TARGET_SMOOTHING,
) -> float:
    """Bisection solver matching Klipper `find_shaper_max_accel`, rounded to nearest 100 mm/s^2."""
    _, times = shaper
    times_arr = np.asarray(times, dtype=float)
    if times_arr.size <= 1 or np.allclose(times_arr, times_arr[0]):
        return 0.0

    smoothing = prepare_shaper_smoothing(shaper)
    if smoothing(100.0, scv) > target_smoothing:
        return 0.0

    lo = 100.0
    hi = 10000.0
    while smoothing(hi, scv) <= target_smoothing and hi < 1e7:
        hi *= 2.0

    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if smoothing(mid, scv) <= target_smoothing:
            lo = mid
        else:
            hi = mid

    return float(round(lo / 100.0) * 100.0)


def normalize_shaper_firmware(firmware: str | None) -> str:
    """Canonical name of a firmware selection rule; ``None`` means ``DEFAULT_SHAPER_FIRMWARE``."""
    if firmware is None:
        return DEFAULT_SHAPER_FIRMWARE
    key = str(firmware).strip().lower()
    if key not in SHAPER_FIRMWARE_RULES:
        raise ValueError(f"Unknown shaper_firmware {firmware!r}; expected one of {SHAPER_FIRMWARE_RULES}.")
    return key


def resolve_shaper_ei_defs(ei_defs: str | None, firmware: str | None) -> str:
    """The EI / 2HUMP_EI / 3HUMP_EI definition (``SHAPER_EI_DEFS``) a fit under ``firmware`` uses.

    ``None`` or ``auto`` is the rule's own (``DEFAULT_SHAPER_EI_DEFS``); anything else must be one of
    ``SHAPER_EI_DEFS`` and is used as given, under any rule.
    """
    key = "auto" if ei_defs is None else str(ei_defs).strip().lower()
    if key == "auto":
        return DEFAULT_SHAPER_EI_DEFS[normalize_shaper_firmware(firmware)]
    if key not in SHAPER_EI_DEFS:
        raise ValueError(f"Unknown shaper_ei_defs {ei_defs!r}; expected 'auto' or one of {SHAPER_EI_DEFS}.")
    return key


def _kalico_step_response(t: np.ndarray, omega: np.ndarray, damping_ratio: float) -> np.ndarray:
    """Unit-step response of a damped oscillator (Kalico ``shaper_calibrate.step_response``)."""
    t = np.maximum(t, 0.0)
    omega_col = omega[:, None]
    damping = damping_ratio * omega_col
    omega_d = omega_col * math.sqrt(1.0 - damping_ratio * damping_ratio)
    phase = math.acos(damping_ratio)
    return 1.0 - np.exp(-damping * t) * np.sin(omega_d * t + phase) * (1.0 / math.sin(phase))


def _kalico_step_response_min_velocity(damping_ratio: float) -> float:
    """Minimum normalized velocity of the unshaped step response (Kalico, closed form)."""
    d2 = damping_ratio * damping_ratio
    d_r = damping_ratio / math.sqrt(1.0 - d2)
    t = 0.5 * math.atan2(2.0 * d2, (2.0 * d2 - 1.0) * d_r) + math.pi
    phase = math.acos(damping_ratio)
    return math.exp(-d_r * t) * (d_r * math.sin(t + phase) - math.cos(t + phase))


def kalico_estimate_shaper(
    shaper: tuple[np.ndarray, np.ndarray], test_damping_ratio: float, test_freqs: np.ndarray
) -> np.ndarray:
    """Kalico's residual-vibration estimate: worst backward velocity of the shaped step response.

    Port of Kalico ``shaper_calibrate.estimate_shaper``: the step response of each test frequency is
    sampled over the shaper plus two periods (1000 points), and the largest negative velocity is
    divided by the unshaped one. 1.0 at and below 0 Hz.
    """
    amps = np.asarray(shaper[0], dtype=float)
    times = np.asarray(shaper[1], dtype=float)
    inv_d = 1.0 / float(np.sum(amps))
    t_s = float(times[-1] - times[0])
    freqs = np.asarray(test_freqs, dtype=float)
    pos = freqs > 0.0
    f_pos = freqs[pos]
    t_start = float(times[0])
    t_end = float(times[-1]) + 2.0 * np.maximum(1.0 / f_pos, t_s)
    n_t = 1000
    unity = np.linspace(0.0, 1.0, n_t)
    time = (t_end[:, None] - t_start) * unity + t_start
    dt = (time[:, -1] - time[:, 0]) / n_t
    min_v = -_kalico_step_response_min_velocity(test_damping_ratio)
    omega = 2.0 * math.pi * f_pos
    response = np.zeros((omega.shape[0], n_t))
    for a_i, t_i in zip(amps, times):
        response += a_i * _kalico_step_response(time - t_i, omega, test_damping_ratio)
    response *= inv_d
    velocity = (response[:, 1:] - response[:, :-1]) / (omega * dt)[:, None]
    res = np.ones(freqs.shape)
    res[pos] = -velocity.min(axis=-1) / min_v
    return res


@lru_cache(maxsize=64)
def _kalico_ratio_response(
    name: str,
    damping_ratio: float,
    test_damping_ratios: tuple[float, ...],
    ei_defs: str = DEFAULT_SHAPER_EI_DEFS["kalico"],
) -> tuple[np.ndarray, np.ndarray]:
    """Kalico ``fit_shaper`` precomputation: the response of a 1 Hz shaper over f/f_shaper in [0, 10).

    Pessimised over ``test_damping_ratios`` and interpolated per tried frequency, exactly as Kalico
    does. Depends only on the ratio, so one call serves every frequency, axis and design. A Kalico
    smoother is scored as the polynomial itself (``kalico_estimate_smoother``); it ignores
    ``damping_ratio``.
    """
    ratios = np.arange(0.0, 10.0, 0.01)
    vals = np.zeros_like(ratios)
    if name in _KALICO_SMOOTHERS:
        smoother = kalico_smoother(name, 1.0)
        for dr in test_damping_ratios:
            vals = np.maximum(vals, kalico_estimate_smoother(smoother, float(dr), ratios))
        ratios.setflags(write=False)
        vals.setflags(write=False)
        return ratios, vals
    shaper = kalico_shaper_pulses(name, 1.0, damping_ratio=damping_ratio, ei_defs=ei_defs)
    for dr in test_damping_ratios:
        vals = np.maximum(vals, kalico_estimate_shaper(shaper, float(dr), ratios))
    ratios.setflags(write=False)
    vals.setflags(write=False)
    return ratios, vals


def kalico_shaper_smoothing(
    shaper: tuple[np.ndarray, np.ndarray], accel: float = 5000.0, scv: float = 5.0
) -> float:
    """Kalico ``_get_shaper_smoothing``: the 90-degree offset combines both sides of the centroid."""
    amps = np.asarray(shaper[0], dtype=float)
    times = np.asarray(shaper[1], dtype=float)
    inv_d = 1.0 / float(np.sum(amps))
    ts = float(np.sum(amps * times)) * inv_d
    half = 0.5 * accel
    dt = times - ts
    after = times >= ts
    off_90_x = float(np.sum(amps[after] * (scv + half * dt[after]) * dt[after]))
    off_90_y = float(np.sum(amps[~after] * (scv - half * dt[~after]) * dt[~after]))
    off_180 = inv_d * float(np.sum(amps * half * dt * dt))
    return max(inv_d * math.sqrt(off_90_x * off_90_x + off_90_y * off_90_y), abs(off_180))


def _kalico_bisect_max_accel(smoothing: Callable[[float], float], target_smoothing: float) -> float:
    """Largest accel whose ``smoothing(accel)`` stays at ``target_smoothing``, to the nearest 100 mm/s^2."""
    if smoothing(100.0) > target_smoothing:
        return 0.0
    lo, hi = 100.0, 10000.0
    while smoothing(hi) <= target_smoothing and hi < 1e7:
        hi *= 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if smoothing(mid) <= target_smoothing:
            lo = mid
        else:
            hi = mid
    return float(round(lo / 100.0) * 100.0)


def kalico_shaper_max_accel(
    shaper: tuple[np.ndarray, np.ndarray],
    scv: float = 5.0,
    target_smoothing: float = DEFAULT_TARGET_SMOOTHING,
) -> float:
    """Kalico ``find_max_accel`` on its own smoothing, rounded to the nearest 100 mm/s^2."""
    times = np.asarray(shaper[1], dtype=float)
    if times.size <= 1 or np.allclose(times, times[0]):
        return 0.0
    return _kalico_bisect_max_accel(lambda accel: kalico_shaper_smoothing(shaper, accel, scv), target_smoothing)


def shaper_max_accel_for_firmware(shaper: tuple[np.ndarray, np.ndarray], scv: float, firmware: str) -> float:
    """Recommended max accel the given firmware prints for a fitted shaper (its own smoothing)."""
    if firmware == "kalico":
        return kalico_shaper_max_accel(shaper, scv=scv)
    return find_shaper_max_accel(shaper, scv=scv, target_smoothing=DEFAULT_TARGET_SMOOTHING)


# ``np.trapz`` was renamed ``np.trapezoid`` in NumPy 2.0 (and later removed); same function.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def kalico_estimate_smoother(
    smoother: tuple[np.ndarray, float], test_damping_ratio: float, test_freqs: np.ndarray
) -> np.ndarray:
    """Kalico's residual-vibration estimate for a polynomial smoother (``estimate_smoother``).

    As ``kalico_estimate_shaper``: the step response of each test frequency, smoothed by ``w``, is
    sampled at 1000 points from ``-t_sm`` to ``t_sm/2 + max(1.5 / f, 2 t_sm)``, and its largest
    backward velocity is divided by the unshaped one. Kalico sums the smoothing integral over strided
    windows; here the same sums are one FFT convolution per row, which agrees with Kalico's own
    function to 3e-13 and is about 7x faster. 1.0 at and below 0 Hz.
    """
    coeffs = np.asarray(smoother[0], dtype=float)
    t_sm = float(smoother[1])
    hst = 0.5 * t_sm
    freqs = np.asarray(test_freqs, dtype=float)
    pos = freqs > 0.0
    f_pos = freqs[pos]
    t_start = -t_sm
    t_end = hst + np.maximum(1.5 / f_pos, 2.0 * t_sm)
    n_t = 1000
    unity = np.linspace(0.0, 1.0, n_t)
    time = (t_end[:, None] - t_start) * unity + t_start
    dt = (time[:, -1] - time[:, 0]) / n_t  # Kalico divides by n_t, not by the n_t - 1 intervals
    inside = (time >= -hst) & (time <= hst)
    w = _poly_eval(coeffs, np.where(inside, time, 0.0))
    w[~inside] = 0.0
    norms = (w * dt[:, None]).sum(axis=-1)
    min_v = -_kalico_step_response_min_velocity(test_damping_ratio)
    omega = 2.0 * math.pi * f_pos
    # The window every row's kernel fits in (Kalico's ``wm:wp``)
    wm = int(np.count_nonzero(time < -hst, axis=-1).min())
    wp = int(np.count_nonzero(time <= hst, axis=-1).max())
    w_dt = w[:, wm:wp] * (dt / norms)[:, None]
    wl = wp - wm
    s_r = _kalico_step_response(time, omega, test_damping_ratio)
    # Kalico: response[j] = sum_k s_r[j + k] * w_dt[wl - 1 - k], the 'valid' part of s_r * w_dt
    n_fft = 1 << (n_t + wl - 2).bit_length()
    full = np.fft.irfft(np.fft.rfft(s_r, n_fft, axis=1) * np.fft.rfft(w_dt, n_fft, axis=1), n_fft, axis=1)
    response = full[:, wl - 1 : n_t]
    velocity = (response[:, 1:] - response[:, :-1]) / (omega * dt)[:, None]
    res = np.ones(freqs.shape)
    res[pos] = -velocity.min(axis=-1) / min_v
    return res


def _kalico_smoother_moments(smoother: tuple[np.ndarray, float]) -> tuple[float, float, float, float, float]:
    """The accel- and scv-independent integrals of Kalico's ``_get_smoother_smoothing``.

    Kalico samples ``w(-t)`` at 100 points over ``[-t_sm/2, t_sm/2]``, normalises it, centres ``t`` on
    its centroid and integrates with the trapezoid rule. Returns ``(m2, x1, x2, y1, y2)``: the second
    moment, and the first and second moments over ``t >= 0`` and over ``t < 0``.
    """
    coeffs = np.asarray(smoother[0], dtype=float)
    hst = 0.5 * float(smoother[1])
    t, dt = np.linspace(-hst, hst, 100, retstep=True)
    w = _poly_eval(coeffs, -t)
    w *= 1.0 / _trapezoid(w, dx=dt)
    t -= _trapezoid(t * w, dx=dt)
    after = t >= 0
    before = t < 0
    tw = t * w
    ttw = t * tw
    return (
        float(_trapezoid(ttw, dx=dt)),
        float(_trapezoid(tw[after], dx=dt)),
        float(_trapezoid(ttw[after], dx=dt)),
        float(_trapezoid(tw[before], dx=dt)),
        float(_trapezoid(ttw[before], dx=dt)),
    )


def _smoothing_from_moments(
    moments: tuple[float, ...], accel: float | np.ndarray, scv: float
) -> float | np.ndarray:
    m2, x1, x2, y1, y2 = moments
    half = 0.5 * np.asarray(accel, dtype=float)
    off_90_x = scv * x1 + half * x2
    off_90_y = scv * y1 - half * y2
    return np.maximum(np.sqrt(off_90_x * off_90_x + off_90_y * off_90_y), np.abs(half * m2))


def kalico_smoother_smoothing(
    smoother: tuple[np.ndarray, float], accel: float = 5000.0, scv: float = 5.0
) -> float:
    """Kalico ``_get_smoother_smoothing`` (mm): its 90- and 180-degree corner offsets for ``(C, t_sm)``."""
    return float(_smoothing_from_moments(_kalico_smoother_moments(smoother), accel, scv))


@lru_cache(maxsize=16)
def _kalico_smoother_unit_moments(name: str) -> tuple[float, float, float, float, float]:
    return _kalico_smoother_moments(kalico_smoother(name, 1.0))


def kalico_smoother_smoothing_at(
    name: str, shaper_freqs_hz: np.ndarray | float, accel: float = 5000.0, scv: float = 5.0
) -> np.ndarray:
    """``kalico_smoother_smoothing`` of smoother ``name`` at each frequency, without rebuilding it.

    Tuning to ``f`` scales the kernel's time axis by ``1 / f`` exactly (``t_sm = factor / f``), so the
    first moments scale by ``1 / f`` and the second by ``1 / f^2``; matches the direct evaluation to
    1e-15 relative.
    """
    m2, x1, x2, y1, y2 = _kalico_smoother_unit_moments(str(name).strip().upper())
    inv_f = 1.0 / np.asarray(shaper_freqs_hz, dtype=float)
    inv_f2 = inv_f * inv_f
    return np.asarray(
        _smoothing_from_moments((m2 * inv_f2, x1 * inv_f, x2 * inv_f2, y1 * inv_f, y2 * inv_f2), accel, scv),
        dtype=float,
    )


def kalico_smoother_max_accel(
    name: str, shaper_freq_hz: float, scv: float = 5.0, target_smoothing: float = DEFAULT_TARGET_SMOOTHING
) -> float:
    """Kalico ``find_max_accel`` for a smoother, rounded to the nearest 100 mm/s^2."""
    moments = _kalico_smoother_moments(kalico_smoother(name, shaper_freq_hz))
    return _kalico_bisect_max_accel(lambda accel: float(_smoothing_from_moments(moments, accel, scv)), target_smoothing)


def _mobility_psd(freqs_hz: np.ndarray, f_mode_hz: float, zeta: float) -> np.ndarray:
    """Normalized 2nd-order velocity-mobility resonance PSD peaking at 1.0 at `f_mode_hz`."""
    r = freqs_hz / max(f_mode_hz, 1.0)
    r2 = r * r
    denom = (1.0 - r2) ** 2 + (2.0 * zeta * r) ** 2
    return (r2 / np.maximum(denom, 1e-12)) * ((2.0 * zeta) ** 2)


# Gates on secondary PSD modes. Each is a ramp rather than a cut, so a mode fades in or out as a
# design parameter moves it across a limit instead of switching the recommended shaper. Values at
# and beyond the old hard limits (participation > 0.15, 10-215 Hz) are unchanged.
SECONDARY_MERGE_HZ = 3.0  # closer than this to a reference peak: the same peak
SECONDARY_PARTICIPATION_FADE = (0.10, 0.15)  # fades in between these; full from 0.15 up
SECONDARY_BAND_FADE_IN_HZ = (8.0, 10.0)  # fades in between these; full from 10 Hz up
SECONDARY_BAND_FADE_OUT_HZ = (215.0, 220.0)  # full up to 215 Hz; gone at the 220 Hz grid edge
# PrintDB record holding the measured evidence for the next three constants (its section 4).
_SHAPER_BENCHMARKS_REF = "references/dynamics/empirical-printer-shaper-benchmarks"
# Tallest a secondary FE mode is drawn, as a fraction of the main peak. Calibrated 2026-11-30 (was 0.85) on
# the measured Shake&Tune legends: on the two Voron X axes with a strong FE mode at 1.55-1.67x, the 0.85
# cap left ZV 12-13 % where the graphs show 4.1 and 7.5 %; inverting richardjm's X legend puts that
# content at 25-35 % of the main peak.
SECONDARY_PEAK_CAP: float = _get_printdb_const(_SHAPER_BENCHMARKS_REF, "fe_secondary_peak_cap_ratio", 0.25)
# Content above the main resonance that the structural FE does not resolve (calibrated 2026-11-30).
# Most toolhead-accelerometer graphs in the benchmark's evidence carry a peak or shoulder above the
# main belt resonance: the toolhead pitching on its carriage (Achilles Trident Y, in psd_z at 1.37x,
# 75 % above a clean peak), the other CoreXY axis, or a heavy upper skirt (Annex K3 X, +14 % at 1.07x;
# Achilles X, +6 % at 1.6x). richardjm's Shake&Tune Y legend (ZV 5.9 %, MZV 0.7 %, EI 0 %) needs
# 18-35 % at 1.30-1.35x on a peak of its own width (Shake&Tune's damping ratio / 0.644: it reads the
# width at P_max / sqrt(2)). The FE resolves such modes only where the structure is soft enough. A machine
# graph (`calibrate_axis_shapers(upper_mode_height=...)` from the modal solver) draws one mode at
# UNRESOLVED_UPPER_MODE_RATIO times the main frequency, UNRESOLVED_UPPER_MODE_HEIGHT as tall, at the
# main peak's damping. ZV passes it (|V_ZV(1.4 f)| ~ 0.6), MZV and EI damp it, as on the real graphs.
UNRESOLVED_UPPER_MODE_RATIO: float = _get_printdb_const(_SHAPER_BENCHMARKS_REF, "unresolved_upper_mode_freq_ratio", 1.4)
UNRESOLVED_UPPER_MODE_HEIGHT: float = _get_printdb_const(_SHAPER_BENCHMARKS_REF, "unresolved_upper_mode_height_ratio", 0.15)
# Frequency-ratio band [lo, hi] around UNRESOLVED_UPPER_MODE_RATIO (1.4x) in which resolved FE
# secondary modes already supply upper-band content, so the unresolved stand-in acts as a quadrature
# (RMS) floor instead of double-counting on top of resolved FE upper modes. Audited 2026-12-03:
# cuts Shake&Tune legend RMS 2.15 -> 1.07 pp without altering bare-peak behavior or regressing MAPE.
UNRESOLVED_UPPER_MODE_DEDUCT_BAND: tuple[float, float] = (1.15, 1.85)


def _secondary_mode_psd_weight(
    mode_freq_hz: float, participation: float, primary_hz: float, damping_primary: float
) -> float:
    """Normalized PSD height of one FE secondary mode relative to the unit primary peak."""
    part_eff = secondary_mode_amplitude(mode_freq_hz, participation, primary_hz, damping_primary)
    if part_eff <= 0.0:
        return 0.0
    freq_ratio = float(mode_freq_hz) / primary_hz
    drive_isolation = 1.0 / (1.0 + (freq_ratio / 1.75) ** 8)
    return float(min(SECONDARY_PEAK_CAP, (part_eff**2) * 0.45 * freq_ratio * drive_isolation))


def _unpack_secondary_mode(
    entry: tuple[float, float] | tuple[float, float, float],
    default_zeta: float,
) -> tuple[float, float, float]:
    """Unpack ``(freq_hz, participation)`` or ``(freq_hz, participation, damping_ratio)``."""
    if len(entry) >= 3 and entry[2] is not None and float(entry[2]) > 0.0:
        return float(entry[0]), float(entry[1]), float(entry[2])
    return float(entry[0]), float(entry[1]), float(default_zeta)


def effective_unresolved_upper_mode_height(
    primary_freq_hz: float,
    secondary_modes: Sequence[tuple[float, float] | tuple[float, float, float]],
    damping_primary: float,
    upper_mode_height: float,
) -> float:
    """Remaining unresolved upper-mode height after deducting resolved FE modes in quadrature.

    Treats ``upper_mode_height`` as an RMS upper-band floor over ``UNRESOLVED_UPPER_MODE_DEDUCT_BAND``
    (``1.15..1.85x`` ``primary_freq_hz``): when the structural FE resolves no modes in that band, the
    full ``upper_mode_height`` is returned unchanged; when FE already resolves a strong mode there
    (e.g. a 0.25 X-axis gantry/toolhead mode at 1.55-1.68x), no phantom stand-in is stacked beside it.
    """
    h = max(0.0, float(upper_mode_height))
    if h <= 0.0 or not secondary_modes:
        return h
    f_primary = max(float(primary_freq_hz), 1.0)
    lo_r, hi_r = UNRESOLVED_UPPER_MODE_DEDUCT_BAND
    resolved_sq = 0.0
    for entry in secondary_modes:
        mode_freq_hz, participation, _ = _unpack_secondary_mode(entry, damping_primary)
        freq_ratio = float(mode_freq_hz) / f_primary
        if lo_r <= freq_ratio <= hi_r:
            w = _secondary_mode_psd_weight(mode_freq_hz, participation, f_primary, damping_primary)
            resolved_sq += w * w
    if resolved_sq <= 0.0:
        return h
    rem_sq = h * h - resolved_sq
    return math.sqrt(rem_sq) if rem_sq > 0.0 else 0.0


def _ramp(x: float, lo: float, hi: float) -> float:
    """Linear 0..1 ramp of ``x`` between ``lo`` and ``hi``."""
    if x <= lo:
        return 0.0
    if x >= hi:
        return 1.0
    return (x - lo) / (hi - lo)


def resolved_peak_fraction(sep_hz: float, reference_hz: float, damping_ratio: float | None) -> float:
    """Fraction (0..1) of a mode's PSD amplitude that shows as a peak separate from a reference peak.

    Two resonances closer than the reference one's half-power bandwidth ``2 * zeta * f`` overlap into
    a single peak or a shoulder, so a neighbour is merged inside ``SECONDARY_MERGE_HZ`` and counts
    fully only once it is a whole bandwidth away, ramping linearly in between. Without the ramp a
    neighbour with a large residue switched from absent to full strength as its separation crossed the
    merge window (e.g. 2.99 -> 3.00 Hz for a few grams of moving mass), flipping the recommended shaper.
    ``damping_ratio=None`` keeps the plain merge-window cut.
    """
    sep = abs(float(sep_hz))
    if sep < SECONDARY_MERGE_HZ:
        return 0.0
    if damping_ratio is None:
        return 1.0
    bandwidth_hz = 2.0 * float(damping_ratio) * float(reference_hz)
    if bandwidth_hz <= SECONDARY_MERGE_HZ:
        return 1.0
    return _ramp(sep, SECONDARY_MERGE_HZ, bandwidth_hz)


def secondary_mode_amplitude(
    freq_hz: float, participation: float, primary_hz: float, damping_primary: float | None
) -> float:
    """Participation of a secondary mode in the synthesized PSD after the three continuous gates.

    The mode must lie in the sensor band, carry enough participation, and resolve from the primary
    peak (``resolved_peak_fraction``). Each gate is a ramp, so the result is continuous in the
    mode's frequency and participation.
    """
    f = float(freq_hz)
    part = float(participation)
    band = _ramp(f, *SECONDARY_BAND_FADE_IN_HZ) * (1.0 - _ramp(f, *SECONDARY_BAND_FADE_OUT_HZ))
    if band <= 0.0 or part <= 0.0:
        return 0.0
    return (
        part
        * band
        * _ramp(part, *SECONDARY_PARTICIPATION_FADE)
        * resolved_peak_fraction(f - float(primary_hz), primary_hz, damping_primary)
    )


def synthesize_axis_psd(
    axis: str,
    primary_freq_hz: float,
    secondary_modes: Sequence[tuple[float, float] | tuple[float, float, float]] = (),
    damping_primary: float = 0.055,
    damping_secondary: float = 0.055,
    freqs_hz: np.ndarray | None = None,
    upper_mode_height: float = 0.0,
    sensor_local_modes: Sequence[tuple[float, float, float]] = (),
    noise_floor_delta: float = 0.0,
    shaketune_test_max_freq_hz: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a multi-mode ADXL345-style receptance/mobility PSD normalized to max=100.0.

    Returns `(freqs_hz, raw_psd)` over `[5, 220] Hz` (`NUM_FREQ_BINS` = 216 bins, 1 Hz, by default).
    ``upper_mode_height`` > 0 adds the unresolved upper mode (``UNRESOLVED_UPPER_MODE_RATIO`` times
    the primary frequency, this tall relative to the primary peak, at ``damping_primary``). The
    default 0 keeps a clean single peak a clean single peak.

    ``sensor_local_modes`` is an optional sequence of ``(freq_hz, relative_height, damping_ratio)``
    for local sensor-side / PCB / Tap substructure modes directly excited at the accelerometer
    (not attenuated by belt/gantry drive isolation). ``noise_floor_delta`` raises the broadband
    floor (e.g. from umbilical rubbing stick-slip noise). Both default to empty/0.0 so legacy
    results are bit-identical.
    """
    _ = axis  # reserved for future axis-specific sensor noise profiles
    if shaketune_test_max_freq_hz is not None:
        from printsim.fea.psd_damping_reading import fine_psd_grid_hz, klipper_measured_psd

        freqs_hz = fine_psd_grid_hz()
    freqs = (
        np.linspace(MIN_FREQ_HZ, MAX_FREQ_HZ, NUM_FREQ_BINS, dtype=float)
        if freqs_hz is None
        else np.asarray(freqs_hz, dtype=float).copy()
    )

    psd = np.full_like(freqs, 0.008 + max(0.0, float(noise_floor_delta)), dtype=float)
    f_primary = max(float(primary_freq_hz), 1.0)
    psd += _mobility_psd(freqs, f_primary, damping_primary)
    eff_upper_height = effective_unresolved_upper_mode_height(
        f_primary, secondary_modes, damping_primary, upper_mode_height
    )
    if eff_upper_height > 0.0:
        psd += eff_upper_height * _mobility_psd(
            freqs, UNRESOLVED_UPPER_MODE_RATIO * f_primary, damping_primary
        )

    for entry in secondary_modes:
        mode_freq_hz, participation, mode_zeta = _unpack_secondary_mode(entry, damping_secondary)
        weight = _secondary_mode_psd_weight(mode_freq_hz, participation, f_primary, damping_primary)
        if weight > 0.0:
            psd += weight * _mobility_psd(freqs, float(mode_freq_hz), max(float(mode_zeta), 1e-3))

    for loc_freq_hz, loc_height, loc_zeta in sensor_local_modes:
        if loc_height > 0.0 and MIN_FREQ_HZ <= loc_freq_hz <= MAX_FREQ_HZ:
            psd += float(loc_height) * _mobility_psd(
                freqs, float(loc_freq_hz), max(float(loc_zeta), 0.01)
            )

    if shaketune_test_max_freq_hz is not None:
        freqs, psd = klipper_measured_psd(freqs, psd, test_max_freq_hz=shaketune_test_max_freq_hz)
    peak = float(np.max(psd))
    if peak > 0.0:
        psd *= 100.0 / peak
    return freqs, psd


def _is_valley_before_half_power(
    raw_psd: np.ndarray,
    at: int,
    ahead: range,
    half_power: float,
    pk_val: float,
) -> bool:
    """Return True if ``at`` is a valley before another peak rather than skirt ripple."""
    top = float(raw_psd[at])
    for j in ahead:
        val = float(raw_psd[j])
        if val <= half_power:
            break
        if val > top:
            top = val
    return (top - float(raw_psd[at])) >= DAMPING_VALLEY_RISE_FRACTION * pk_val


def estimate_psd_damping_ratio(
    freqs_hz: np.ndarray,
    raw_psd: np.ndarray,
    *,
    stop_at_valleys: bool = True,
) -> float:
    """Estimate primary peak damping ratio via -3 dB (half-power = peak / 2) bandwidth.

    Uses 3-point inverse-PSD (Lorentzian) sub-bin peak interpolation so narrow low-frequency
    peaks sitting between discrete frequency bins do not overestimate bandwidth. When
    ``stop_at_valleys`` is True (default), walking outward stops at a local minimum above
    half-power if the PSD subsequently climbs by at least ``DAMPING_VALLEY_RISE_FRACTION``
    of the peak height, preventing closely spaced split/double peaks from inflating damping.
    """
    pk_idx = int(np.argmax(raw_psd))
    pk_val = float(raw_psd[pk_idx])
    pk_freq = float(freqs_hz[pk_idx])
    if 0 < pk_idx < len(freqs_hz) - 1:
        f0, f1, f2 = float(freqs_hz[pk_idx - 1]), pk_freq, float(freqs_hz[pk_idx + 1])
        y0 = 1.0 / max(float(raw_psd[pk_idx - 1]), 1e-9)
        y1 = 1.0 / max(pk_val, 1e-9)
        y2 = 1.0 / max(float(raw_psd[pk_idx + 1]), 1e-9)
        d0, d2 = f0 - f1, f2 - f1
        if abs(d0) > 1e-9 and abs(d2) > 1e-9 and abs(d2 - d0) > 1e-9:
            a = ((y2 - y1) / d2 - (y0 - y1) / d0) / (d2 - d0)
            b = (y2 - y1) / d2 - a * d2
            if a > 1e-12:
                d_min = -b / (2.0 * a)
                y_min = y1 + b * d_min + a * d_min * d_min
                if 0.0 < y_min <= y1 and abs(d_min) < max(abs(d0), abs(d2)):
                    pk_freq = f1 + d_min
                    pk_val = 1.0 / y_min

    half_power = 0.5 * pk_val
    y_min_val = 1.0 / max(pk_val, 1e-12)
    s_target = math.sqrt(y_min_val)

    def _interp_half_power(f_a: float, p_a: float, f_b: float, p_b: float) -> float:
        # For a Lorentzian resonance peak, s(f) = sqrt(1/P(f) - 1/P_max) is linear in |f - f_peak|,
        # eliminating discrete 2 Hz bin-grid bias when the peak lands halfway between frequency bins.
        s_a = math.sqrt(max(1.0 / max(p_a, 1e-12) - y_min_val, 0.0))
        s_b = math.sqrt(max(1.0 / max(p_b, 1e-12) - y_min_val, 0.0))
        denom = s_a - s_b
        if abs(denom) > 1e-12:
            alpha = (s_target - s_b) / denom
            if 0.0 <= alpha <= 1.0:
                return float(f_b + alpha * (f_a - f_b))
        span = max(abs(p_b - p_a), 1e-12)
        alpha = (half_power - p_a) / (p_b - p_a) if abs(p_b - p_a) > 1e-12 else 0.5
        return float(f_a + max(0.0, min(1.0, alpha)) * (f_b - f_a))

    f_lo = float(freqs_hz[0])
    for idx in range(pk_idx, 0, -1):
        if raw_psd[idx - 1] <= half_power <= raw_psd[idx]:
            f_lo = _interp_half_power(
                float(freqs_hz[idx - 1]),
                float(raw_psd[idx - 1]),
                float(freqs_hz[idx]),
                float(raw_psd[idx]),
            )
            break
        if (
            stop_at_valleys
            and idx < pk_idx
            and raw_psd[idx - 1] > raw_psd[idx]
            and _is_valley_before_half_power(raw_psd, idx, range(idx - 1, -1, -1), half_power, pk_val)
        ):
            f_lo = float(freqs_hz[idx])
            break

    f_hi = float(freqs_hz[-1])
    n_bins = len(freqs_hz)
    for idx in range(pk_idx, n_bins - 1):
        if raw_psd[idx + 1] <= half_power <= raw_psd[idx]:
            f_hi = _interp_half_power(
                float(freqs_hz[idx + 1]),
                float(raw_psd[idx + 1]),
                float(freqs_hz[idx]),
                float(raw_psd[idx]),
            )
            break
        if (
            stop_at_valleys
            and idx > pk_idx
            and raw_psd[idx + 1] > raw_psd[idx]
            and _is_valley_before_half_power(raw_psd, idx, range(idx + 1, n_bins), half_power, pk_val)
        ):
            f_hi = float(freqs_hz[idx])
            break

    zeta_est = (f_hi - f_lo) / (2.0 * max(pk_freq, 1.0))
    return float(max(0.02, min(0.25, zeta_est)))


# Shake&Tune reads its band at this fraction of the PSD peak (``compute_mechanical_parameters``).
SHAKETUNE_DAMPING_LEVEL: float = 1.0 / math.sqrt(2.0)


def estimate_shaketune_damping_ratio(freqs_hz: np.ndarray, psd: np.ndarray) -> float | None:
    """The damping ratio Shake&Tune prints next to ``w0``, read off ``psd`` the way it reads it.

    Port of ``compute_mechanical_parameters`` (Frix-x/klippain-shaketune ``helpers/common_func.py``,
    the same from v3.0.0 to v6.0.0), which runs on Klipper's ``psd_sum`` after
    ``normalize_to_frequencies``: the band where the PSD stays above ``peak / sqrt(2)``, found by
    linear interpolation, converted with ``zeta = sqrt(1/2 - sqrt(1 / (4 + 4 b^2 - b^4)))`` where
    ``b`` is the band over the peak frequency. That formula is for the half-power band, which on a
    power spectrum lies at ``peak / 2``; the ``peak / sqrt(2)`` band is narrower, so for one lightly
    damped peak Shake&Tune prints ``sqrt(sqrt(2) - 1) = 0.644`` times the half-power damping ratio
    (``estimate_psd_damping_ratio``). Compare a Shake&Tune value with this, not the half-power one.
    ``None`` where Shake&Tune prints none (band edge not found, or no real root).
    """
    f = np.asarray(freqs_hz, dtype=float)
    p = np.asarray(psd, dtype=float)
    if f.size < 3 or f.size != p.size:
        return None
    i_pk = int(np.argmax(p))
    fr = float(f[i_pk])
    level = float(p[i_pk]) * SHAKETUNE_DAMPING_LEVEL
    below = np.where(p[:i_pk] <= level)[0]
    above = np.where(p[i_pk:] <= level)[0]
    if below.size == 0 or above.size == 0 or fr <= 0.0:
        return None
    i_lo = int(below[-1])
    i_hi = int(above[0]) + i_pk
    f_lo = f[i_lo] + (level - p[i_lo]) * (f[i_lo + 1] - f[i_lo]) / (p[i_lo + 1] - p[i_lo])
    f_hi = f[i_hi - 1] + (level - p[i_hi - 1]) * (f[i_hi] - f[i_hi - 1]) / (p[i_hi] - p[i_hi - 1])
    b = (float(f_hi) - float(f_lo)) / fr
    inner = 4.0 + 4.0 * b * b - b**4
    if inner <= 0.0:
        return None
    arg = 0.5 - math.sqrt(1.0 / inner)
    return float(math.sqrt(arg)) if arg >= 0.0 else None


def freq_spread_shifts(freq_spread: float) -> tuple[float, ...]:
    """Relative resonance shifts to pessimise remaining vibrations over, for a +/- `freq_spread`.

    Five points, because a split-zero kernel has its worst case between the band edges and the
    centre rather than at either (Kalico `shaper_calibrate.get_freq_spread_shifts`).
    """
    spread = float(freq_spread)
    if spread <= 0.0:
        return (0.0,)
    return (-spread, -0.5 * spread, 0.0, 0.5 * spread, spread)


_SHAPER_HI_MULT: dict[str, float] = {
    "ZV": 1.35,
    "MZV": 1.35,
    "ZVD": 1.50,
    "EI": 1.50,
    "2HUMP_EI": 2.00,
    "3HUMP_EI": 2.00,
    "ZVDD": 1.50,
    "SMOOTH_ZV": 1.35,
    "SMOOTH_EI": 1.50,
    "SMOOTH_FLATNESS": 1.50,
    "SMOOTH_FLATNESS_ZVD": 1.50,
    "SMOOTH_FLATNESS_EI": 1.50,
}
# The damping-polynomial 3HUMP_EI fits at 2.0-2.1x the peak on clean PSDs (Klipper's own fit_shaper,
# 0d1445a723 and the missing-comma table), past the closed form's 1.8-1.9x and its 2.0x window.
_POLYNOMIAL_EI_HI_MULT: dict[str, float] = {"3HUMP_EI": 2.40}


def _shaper_candidate_freqs(
    name: str,
    center_f: float,
    step_hz: float = 1.25,
    ei_defs: str = "closed_form",
    max_test_freq_hz: float = MAX_TEST_FREQ_HZ,
) -> np.ndarray:
    """Build Stage 1 coarse frequency grid sized proportionally to each shaper's search span.

    The span's top is ``center_f`` times the shaper's multiple (``_SHAPER_HI_MULT``; for the polynomial
    EI-family definitions, ``_POLYNOMIAL_EI_HI_MULT`` where it differs), at most ``max_test_freq_hz``.
    """
    key = name.strip().upper()
    hi_cap = max(float(max_test_freq_hz), 215.0)
    lo_f = min(max(12.0, center_f * 0.7), hi_cap - 5.0)
    hi_mult = _SHAPER_HI_MULT.get(key, 1.50)
    if ei_defs != "closed_form":
        hi_mult = _POLYNOMIAL_EI_HI_MULT.get(key, hi_mult)
    hi_f = min(hi_cap, max(lo_f + 4.0, center_f * hi_mult))
    min_pts = 18 if step_hz >= 2.0 else 35
    n_coarse = max(min_pts, int(math.ceil((hi_f - lo_f) / step_hz)) + 1)
    return np.linspace(lo_f, hi_f, n_coarse, dtype=float)


def firmware_test_freqs(
    name: str,
    step_hz: float = KALICO_TEST_FREQ_STEP_HZ,
    max_test_freq_hz: float = MAX_TEST_FREQ_HZ,
) -> np.ndarray:
    """``fit_shaper``'s test frequencies (Klipper and Kalico): ``min_freq`` up to ``max_test_freq_hz``.

    ``np.arange(min_freq, max_test_freq_hz, step_hz)``, ascending, as the firmware builds them; the
    firmware walks them from the top down.
    """
    min_freq = float(SHAPER_REGISTRY[str(name).strip().upper()]["min_freq_hz"])  # type: ignore[arg-type]
    return np.arange(min_freq, max(float(max_test_freq_hz), MAX_TEST_FREQ_HZ), float(step_hz), dtype=float)


def kalico_test_freqs(
    name: str,
    step_hz: float = KALICO_TEST_FREQ_STEP_HZ,
    max_test_freq_hz: float = MAX_TEST_FREQ_HZ,
) -> np.ndarray:
    """Kalico ``fit_shaper``'s test frequencies (``firmware_test_freqs``), used for its smoothers.

    A smoother is a low-pass filter, so a low frequency that filters the whole resonance away can
    leave the least vibration. The grid around the peak that the other shapers use would miss that,
    so smoothers get Kalico's whole grid. This is not a fault: Kalico's own ``fit_shaper`` puts
    smooth_zv at 20.2 / 20.8 / 27.0 Hz on clean 120 / 125 / 178 Hz peaks (zeta 0.05), and at a high
    ``square_corner_velocity`` its max accel there is 0 (``KALICO_REFERENCE``). On a clean zeta 0.05
    peak smooth_zv's fit stays on the peak up to about 92 Hz and drops to the grid floor from about
    96 Hz. Kalico's ``max_smoothing`` (``max_smoothing_mm``) stops the sweep before it gets there.
    """
    return firmware_test_freqs(name, step_hz, max_test_freq_hz=max_test_freq_hz)


def _fit_freq_grid(
    name: str,
    center_f: float,
    step_hz: float,
    firmware: str,
    fast: bool,
    ei_defs: str = "closed_form",
    max_test_freq_hz: float = MAX_TEST_FREQ_HZ,
) -> tuple[np.ndarray, bool]:
    """``(candidate frequencies, skip fine refinement)`` for fitting ``name`` under ``firmware``."""
    if firmware == "kalico" and str(name).strip().upper() in _KALICO_SMOOTHERS:
        return (
            kalico_test_freqs(
                name,
                1.0 if fast else KALICO_TEST_FREQ_STEP_HZ,
                max_test_freq_hz=max_test_freq_hz,
            ),
            True,
        )
    return (
        _shaper_candidate_freqs(
            name,
            center_f,
            step_hz=step_hz,
            ei_defs=ei_defs,
            max_test_freq_hz=max_test_freq_hz,
        ),
        fast,
    )


def _select_klipper_best_shaper(candidates: Sequence[ShaperCandidate]) -> ShaperCandidate:
    """Klipper's ``find_best_shaper`` before c339bb0c (``klipper_legacy``).

    A later shaper replaces the leader when its score is 20 % lower, or 5 % lower with 10 % less
    smoothing. ``select_best_shaper`` covers every rule in ``SHAPER_FIRMWARE_RULES``.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty.")
    best = candidates[0]
    for shaper in candidates[1:]:
        if (
            shaper.score * 1.2 < best.score
            or (
                shaper.score * 1.05 < best.score
                and shaper.smoothing * 1.1 < best.smoothing
            )
        ):
            best = shaper
    return best


# A choice counts as a close call when the deciding comparison was within this fraction of Klipper's
# threshold. The thresholds are step functions, so inside this band a small change in the machine
# (a stiffer part, a few grams) can swap the recommended shaper and with it the acceleration limit.
CLOSE_CALL_MARGIN = 0.15


def _challenge_strength(
    best: ShaperCandidate,
    challenger: ShaperCandidate,
    thresholds: tuple[float, float, float] = _SELECTION_THRESHOLDS["klipper_legacy"],
) -> float:
    """How strongly ``challenger`` beats ``best`` under the score rule; it replaces ``best`` above 1.

    The rule replaces ``best`` when the challenger's score is ``thresholds[0]`` times lower, or
    ``thresholds[1]`` times lower with ``thresholds[2]`` times less smoothing (Klipper 1.2 / 1.05 /
    1.1, Kalico 1.2 / 1.03 / 1.01). Each condition is written as a ratio that crosses 1 at its
    threshold; the second needs both of its ratios above 1, so it counts as their minimum.
    """
    score_t, score_sm_t, sm_t = thresholds
    if challenger.score <= 0.0:
        return float("inf")
    by_score = best.score / (challenger.score * score_t)
    by_score_and_smoothing = min(
        best.score / (challenger.score * score_sm_t),
        best.smoothing / (challenger.smoothing * sm_t) if challenger.smoothing > 0.0 else float("inf"),
    )
    return max(by_score, by_score_and_smoothing)


def _zv_demotion_strength(zv: ShaperCandidate, other: ShaperCandidate) -> float:
    """Above 1 when current Klipper hands the recommendation from ZV to ``other``.

    c339bb0c: ``other.vibrs * 1.1 < zv.vibrs``. Written as ``zv / (1.1 * other)`` so it crosses 1 at
    the threshold, like ``_challenge_strength``.
    """
    if other.vibrations_pct <= 0.0:
        return float("inf") if zv.vibrations_pct > 0.0 else 0.0
    return zv.vibrations_pct / (other.vibrations_pct * KLIPPER_ZV_DEMOTION_RATIO)


def _candidate_from_row(name: str, row: tuple, scv: float, firmware: str, rows: list) -> ShaperCandidate:
    freq, vib_ratio, smoothing, score, attenuation, pulses = row
    return ShaperCandidate(
        name=name,
        freq_hz=float(freq),
        vibrations_pct=float(vib_ratio) * 100.0,
        smoothing=float(smoothing),
        max_accel_mm_s2=shaper_max_accel_for_firmware(pulses, scv, firmware),
        score=float(score),
        attenuation_curve=attenuation,
        fit_rows=rows,
    )


KLIPPER_TEST_FREQ_STEP_HZ: float = 0.2  # fit_shaper's default frequency step
_MAX_SMOOTHING_WALK_CHUNK: int = 64  # firmware-grid frequencies evaluated at a time by the max_smoothing walk


def _row_beats(row: tuple, leader: ShaperCandidate) -> bool:
    """A fitted frequency with both less vibration and less smoothing than ``leader`` (c339bb0c)."""
    return row[1] * 100.0 < leader.vibrations_pct and row[2] < leader.smoothing


def _walk_shaper_selection(
    candidates: Sequence[ShaperCandidate],
    firmware: str,
    scv: float = 5.0,
    refine: Callable[[str, float, float], list] | None = None,
    kalico_pool: Sequence[str] | None = None,
) -> tuple[ShaperCandidate, list[tuple], list[ShaperCandidate]]:
    """Replay ``firmware``'s ``find_best_shaper`` over ``candidates`` (in ZV, MZV, EI, ... order).

    Returns the pick, every threshold comparison as ``(winner, loser, closeness, relation, test)``,
    and the candidates as the firmware reports them (current Klipper can move a shaper to another of
    its frequencies). Kalico only considers its list (``kalico_pool``, default
    ``KALICO_AUTOTUNE_SHAPERS``; Kalico's ``SHAPERS=`` parameter), smoothers first; the others pass
    through.

    ``refine(name, f_lo, f_hi)`` returns that shaper's rows on Klipper's 0.2 Hz step over
    ``(f_lo, f_hi]``. Current Klipper hands the lead to the first frequency that beats the leader on
    both vibration and smoothing; the fitted rows are 1.25 Hz apart away from the shaper's own optimum,
    so without it the hand-over point (and the recommended acceleration) jumps between rows.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty.")
    firmware = normalize_shaper_firmware(firmware)
    thresholds = _SELECTION_THRESHOLDS[firmware]
    pool = tuple(kalico_pool or KALICO_AUTOTUNE_SHAPERS) if firmware == "kalico" else None
    if pool is not None and not any(c.name in pool for c in candidates):
        pool = None  # a restricted fit without Kalico's shapers: compare what is there
    if firmware == "kalico":
        # Kalico walks its smoothers first (in INPUT_SMOOTHERS order), then the classic shapers
        candidates = sorted(
            candidates,
            key=lambda c: KALICO_SMOOTHER_NAMES.index(c.name) if c.name in _KALICO_SMOOTHERS else len(_KALICO_SMOOTHERS),
        )
    best: ShaperCandidate | None = None
    decisions: list[tuple] = []
    reported: list[ShaperCandidate] = []
    for cand in candidates:
        if pool is not None and cand.name not in pool:
            reported.append(cand)
            continue
        shaper = cand
        if best is None:
            best = shaper
        else:
            strength = _challenge_strength(best, shaper, thresholds)
            if strength > 1.0:
                decisions.append((shaper, best, strength - 1.0, "displaced", "score"))
                best = shaper
            else:
                decisions.append((best, shaper, 1.0 - strength, "held_off", "score"))
        if firmware == "klipper":
            # c339bb0c: any frequency of this shaper with less vibration and less smoothing than the
            # leader takes over (Klipper walks them from low to high frequency).
            rows = cand.fit_rows
            for idx, row in enumerate(rows):
                if not _row_beats(row, best):
                    continue
                chain = [row]
                if refine is not None and idx > 0:
                    chain = list(refine(cand.name, float(rows[idx - 1][0]), float(row[0]))) + [row]
                for r in chain:
                    if _row_beats(r, best):
                        best = shaper = _candidate_from_row(cand.name, r, scv, firmware, cand.fit_rows)
                        shaper.own_fit = cand
        reported.append(shaper)
    assert best is not None
    if firmware == "klipper" and best.name == "ZV":
        for other in reported:
            if other.name == "ZV" or (pool is not None and other.name not in pool):
                continue
            strength = _zv_demotion_strength(best, other)
            if strength > 1.0:
                decisions.append((other, best, strength - 1.0, "displaced", "zv_vibration"))
                best = other
                break
            decisions.append((best, other, 1.0 - strength, "held_off", "zv_vibration"))
    return best, decisions, reported


def select_best_shaper(
    candidates: Sequence[ShaperCandidate], firmware: str | None = None, scv: float = 5.0
) -> ShaperCandidate:
    """The shaper ``firmware``'s SHAPER_CALIBRATE recommends from ``candidates``."""
    return _walk_shaper_selection(candidates, normalize_shaper_firmware(firmware), scv=scv)[0]


def _close_call_from_decisions(
    best: ShaperCandidate, decisions: Sequence[tuple], margin: float = CLOSE_CALL_MARGIN
) -> dict | None:
    involving = [d for d in decisions if d[0] is best]
    if not involving:
        return None
    _, other, closeness, relation, test = min(involving, key=lambda d: d[2])
    if closeness > margin:
        return None
    return {
        "selected_shaper": best.name,
        "selected_max_accel_mm_s2": round(float(best.max_accel_mm_s2), 0),
        "other_shaper": other.name,
        "other_freq_hz": round(float(other.freq_hz), 2),
        "other_max_accel_mm_s2": round(float(other.max_accel_mm_s2), 0),
        "other_vibrations_pct": round(float(other.vibrations_pct), 2),
        "relation": relation,
        "margin_pct": round(100.0 * float(closeness), 1),
        "test": test,
    }


def klipper_selection_close_call(
    candidates: Sequence[ShaperCandidate],
    margin: float = CLOSE_CALL_MARGIN,
    firmware: str = "klipper_legacy",
    scv: float = 5.0,
) -> dict | None:
    """The comparison that came closest to changing the firmware's choice, if within ``margin``.

    The firmware walks the shapers in order (ZV, MZV, EI, ...) and lets each one replace the current
    best only past a fixed threshold. This replays that walk (``_walk_shaper_selection``) and looks at
    every comparison the final choice took part in: the shaper it displaced, and the later ones that
    failed to displace it. The closest of those is returned when it was within ``margin`` of its
    threshold:

    * ``relation`` ``"displaced"``: the other shaper was leading and lost by ``margin_pct``;
    * ``relation`` ``"held_off"``: the other shaper fell ``margin_pct`` short of taking over.

    ``test`` says which threshold: ``"score"`` (the score / smoothing rule) or ``"zv_vibration"``
    (current Klipper's ZV hand-over). ``other_*`` describe that other shaper, so a reader can see
    what the recommendation would have been on the other side of the threshold. A replacement by
    another frequency of the same shaper (current Klipper) has no threshold and is not a close call.
    """
    if len(candidates) < 2:
        return None
    best, decisions, _ = _walk_shaper_selection(candidates, firmware, scv=scv)
    if firmware == "klipper_legacy":
        assert best is _select_klipper_best_shaper(candidates)
    return _close_call_from_decisions(best, decisions, margin)


def _pick_row_within_shaper(rows: list, shaper_firmware: str) -> tuple:
    """``fit_shaper``'s frequency choice among ``rows`` (ascending): the lowest score near the least vibration.

    The firmware sweeps from the top frequency down and keeps the first least-vibration row, then
    takes the lowest-score row within ``1.1x`` of it (current Klipper adds ``+0.0005``; Kalico allows
    ``1.2x`` or ``+0.0075``).
    """
    best_vib_row = min(rows, key=lambda r: (r[1], -r[0]))
    best_v = best_vib_row[1]
    selected = best_vib_row
    for res in reversed(rows):
        if shaper_firmware == "kalico":
            near_best = res[1] < best_v * 1.2 or res[1] < best_v + 0.0075
        elif shaper_firmware == "klipper":
            near_best = res[1] < best_v * 1.1 + 0.0005
        else:
            near_best = res[1] < best_v * 1.1
        if near_best and res[3] < selected[3]:
            selected = res
    return selected


def _fit_single_shaper(
    name: str,
    freqs_hz: np.ndarray,
    raw_psd: np.ndarray,
    candidate_freqs: np.ndarray,
    vibr_threshold: float,
    all_vibrations: float,
    scv: float,
    damping_ratio: float,
    soft_tiebreak_weight: float = 0.0,
    test_damping_ratios: Sequence[float] = TEST_DAMPING_RATIOS,
    skip_fine: bool = False,
    freq_spread: float | None = None,
    shaper_firmware: str = "klipper",
    ref_psd: np.ndarray | None = None,
    shaper_ei_defs: str | None = None,
    max_smoothing_mm: float | None = None,
    walk_step_hz: float = KLIPPER_TEST_FREQ_STEP_HZ,
) -> ShaperCandidate:
    """Fit one shaper's frequency the way ``shaper_firmware``'s ``fit_shaper`` does.

    ``max_smoothing_mm`` (``[resonance_tester] max_smoothing``, every rule): the fit walks the
    firmware's own grid (``firmware_test_freqs`` at ``walk_step_hz``) from the top down, and at the
    first frequency whose smoothing exceeds the limit returns the least-vibration frequency walked so
    far (``fit_rows`` then holds only those, as Klipper's ``results`` do). A limit that never binds
    leaves the fit as it is without one, on PrintSim's usual grid.

    EI, 2HUMP_EI and 3HUMP_EI are built as ``shaper_ei_defs`` defines them (``resolve_shaper_ei_defs``:
    ``None`` is the rule's own, the damping polynomials for klipper and kalico, the closed forms for
    klipper_legacy).

    Klipper (both rules): vibrations pessimised over the test damping ratios against the flat
    ``vibr_threshold``, score ``s * (v^1.5 + 0.2 v + 0.01)``; the chosen frequency is the lowest-score
    one within ``1.1x`` of the least vibration (current Klipper also allows ``+0.0005``). Kalico: the
    step-response estimate, a threshold rising with
    frequency (``max(P/f) * (f + 5) / 33.3``) and ``f^2``-weighted sums (``ref_psd`` sets the reference when the PSD is not normalised), score
    ``s * (2 v^1.5 + 0.2 v + 0.001 + 0.002 s)``, chosen within ``1.2x`` or ``+0.0075``.

    Smoothing and max accel are scored on the kernel sent to the motor for every shaper. The
    inverse-model smoothers used to be scored on the narrower kernel the toolhead follows; that is
    not like-for-like, because the belt takes the same `2 / omega_b^2` off the second moment of
    what the toolhead does for a conventional kernel too (Kalico `shaper_calibrate.fit_shaper`).

    `freq_spread` is the +/- fraction the resonance moves across the bed. Remaining vibrations are
    then the worst case over that spread. `None` means `INVERSE_MODEL_FREQ_SPREAD` for the
    inverse-model smoothers, whose exact zeros are only as good as the frequency they sit at, and
    0 for every other shaper, which keeps stock Klipper results unchanged.

    A Kalico smoother (``KALICO_SMOOTHER_NAMES``) is scored as its polynomial, with Kalico's smoother
    estimate, smoothing and max accel. Under the Klipper rules it is scored like any pulse train
    (``kalico_smoother_pulses``).
    """
    name_key = name.strip().upper()
    if freq_spread is None:
        freq_spread = INVERSE_MODEL_FREQ_SPREAD if name_key in INVERSE_MODEL_SHAPER_NAMES else 0.0
    spread_shifts = freq_spread_shifts(freq_spread)
    is_kalico = shaper_firmware == "kalico"
    is_kalico_smoother = is_kalico and name_key in _KALICO_SMOOTHERS
    ei_defs = resolve_shaper_ei_defs(shaper_ei_defs, shaper_firmware)
    test_drs = np.asarray(
        tuple(float(dr) for dr in test_damping_ratios) if test_damping_ratios else TEST_DAMPING_RATIOS,
        dtype=float,
    )
    omega = 2.0 * math.pi * freqs_hz
    damping_mat = test_drs[:, None] * omega[None, :]  # (N_dr, F)
    omega_d_mat = np.sqrt(1.0 - test_drs[:, None] ** 2) * omega[None, :]  # (N_dr, F)
    if is_kalico:
        kal_ref = np.asarray(raw_psd if ref_psd is None else ref_psd, dtype=float)
        f_pos = freqs_hz > 0.0
        kal_slope = float(np.max(kal_ref[f_pos] / freqs_hz[f_pos])) if np.any(f_pos) else 0.0
        kal_thr = kal_slope * (freqs_hz + MIN_FREQ_HZ) * (1.0 / KALICO_VIBRATION_THRESHOLD_DIVISOR)
        kal_f2 = freqs_hz * freqs_hz
        kal_all = max(float(np.sum(kal_ref * kal_f2)), 1e-12)
        kal_ratios, kal_resp = _kalico_ratio_response(
            name.strip().upper(), float(damping_ratio), tuple(float(dr) for dr in test_drs), ei_defs
        )
    evaluated: dict[
        float, tuple[float, float, float, float, np.ndarray, tuple[np.ndarray, np.ndarray]]
    ] = {}

    def _kalico_vibs(vals: np.ndarray) -> np.ndarray:
        rem = np.sum(np.maximum(vals * raw_psd[None, :] - kal_thr[None, :], 0.0) * kal_f2, axis=1)
        return rem / kal_all

    def _eval_grid(grid: np.ndarray, into: dict = evaluated) -> None:
        new_fcs: list[float] = []
        shapers: list[tuple[np.ndarray, np.ndarray]] = []
        seen_fcs: set[float] = set()
        for fc in grid:
            fc_f = round(float(fc), 6)
            if fc_f in into or fc_f in seen_fcs:
                continue
            seen_fcs.add(fc_f)
            new_fcs.append(fc_f)
            shapers.append(get_shaper_pulses(name, fc_f, damping_ratio=damping_ratio, ei_defs=ei_defs))
        if not new_fcs:
            return

        amps_batch = np.asarray([s[0] for s in shapers], dtype=float)  # (M, P)
        times_batch = np.asarray([s[1] for s in shapers], dtype=float)  # (M, P)
        inv_d = 1.0 / np.sum(amps_batch, axis=1, keepdims=True)
        w_batch = amps_batch * inv_d  # (M, P)

        if is_kalico:
            shaper_vals_all = np.asarray(
                [np.interp(freqs_hz, kal_ratios * fc_f, kal_resp) for fc_f in new_fcs], dtype=float
            )  # (M, F)
            max_vib_ratios = _kalico_vibs(shaper_vals_all)
            for shift in spread_shifts:
                if shift == 0.0:
                    continue
                # Kalico: a resonance moved to f * (1 + shift) meets the response at the shifted frequency
                vals_shift = np.asarray(
                    [np.interp(freqs_hz * (1.0 + shift), kal_ratios * fc_f, kal_resp) for fc_f in new_fcs],
                    dtype=float,
                )
                max_vib_ratios = np.maximum(max_vib_ratios, _kalico_vibs(vals_shift))
            if is_kalico_smoother:
                smoothings = kalico_smoother_smoothing_at(name_key, np.asarray(new_fcs, dtype=float), scv=scv)
            else:
                smoothings = np.asarray([kalico_shaper_smoothing(sh, scv=scv) for sh in shapers], dtype=float)
        else:
            dt_tail = times_batch[:, -1:] - times_batch  # (M, P)
            n_pulses = times_batch.shape[1]
            is_uniform_spaced = False
            dt_step = np.empty(0, dtype=float)
            if n_pulses >= 2 and np.all(np.abs(times_batch[:, 0]) <= 1e-12):
                dt_diffs = np.diff(times_batch, axis=1)
                dt_step = dt_diffs[:, 0]
                if n_pulses == 2 or np.allclose(dt_diffs, dt_step[:, None], rtol=1e-9, atol=1e-12):
                    is_uniform_spaced = True

            def _eval_pulse_response(d_mat: np.ndarray, wd_mat: np.ndarray) -> np.ndarray:
                if is_uniform_spaced:
                    # Exact Horner evaluation in u = exp(-d*dt) * (cos(wd*dt) - i*sin(wd*dt)):
                    # computes 1x exp/sin/cos per (M, N_dr, F) instead of P times with zero 4D allocations.
                    dt3 = dt_step[:, None, None]  # (M, 1, 1)
                    a = np.exp(-d_mat[None, :, :] * dt3)
                    ang = wd_mat[None, :, :] * dt3
                    u_re = a * np.cos(ang)
                    u_im = -a * np.sin(ang)
                    re = np.broadcast_to(w_batch[:, 0:1, None], u_re.shape).copy()
                    im = np.zeros_like(u_re)
                    for p in range(1, n_pulses):
                        re_next = re * u_re - im * u_im + w_batch[:, p : p + 1, None]
                        im = re * u_im + im * u_re
                        re = re_next
                    return np.hypot(re, im)
                decay = w_batch[:, None, None, :] * np.exp(
                    -d_mat[None, :, :, None] * dt_tail[:, None, None, :]
                )
                phase = wd_mat[None, :, :, None] * times_batch[:, None, None, :]
                s_sum = np.sum(decay * np.sin(phase), axis=3)
                c_sum = np.sum(decay * np.cos(phase), axis=3)
                return np.sqrt(s_sum * s_sum + c_sum * c_sum)

            vals_all = _eval_pulse_response(damping_mat, omega_d_mat)  # (M, N_dr, F)

            rem_vibs = np.sum(np.maximum(vals_all * raw_psd[None, None, :] - vibr_threshold, 0.0), axis=2)
            max_vib_ratios = np.max(rem_vibs / all_vibrations, axis=1)  # (M,)
            shaper_vals_all = np.max(vals_all, axis=1)  # (M, F)

            # A resonance that moves from f to f * (1 + shift) meets the shaper response at the shifted
            # frequency; keep the worst case over the spread (the displayed curve stays unshifted).
            for shift in spread_shifts:
                if shift == 0.0:
                    continue
                scale = 1.0 + shift
                vals_shift = _eval_pulse_response(scale * damping_mat, scale * omega_d_mat)
                rem_shift = np.sum(
                    np.maximum(vals_shift * raw_psd[None, None, :] - vibr_threshold, 0.0), axis=2
                )
                max_vib_ratios = np.maximum(max_vib_ratios, np.max(rem_shift / all_vibrations, axis=1))

            sm_w = w_batch
            sm_times = times_batch
            ts = np.sum(sm_w * sm_times, axis=1, keepdims=True)  # (M, 1)
            dt_pos = np.maximum(sm_times - ts, 0.0)
            offset_90 = math.sqrt(2.0) * np.sum(sm_w * (scv + 2500.0 * dt_pos) * dt_pos, axis=1)
            offset_180 = 2500.0 * np.sum(sm_w * ((sm_times - ts) ** 2), axis=1)
            smoothings = np.maximum(offset_90, offset_180)

        vr_eff = max_vib_ratios.copy()
        if soft_tiebreak_weight > 0.0:
            vr_eff += soft_tiebreak_weight * np.sum(shaper_vals_all * raw_psd[None, :], axis=1) / all_vibrations
        if is_kalico:
            scores = smoothings * (2.0 * vr_eff**1.5 + vr_eff * 0.2 + 0.001 + smoothings * 0.002)
        else:
            scores = smoothings * (vr_eff ** 1.5 + vr_eff * 0.2 + 0.01)

        for idx, fc_f in enumerate(new_fcs):
            into[fc_f] = (
                fc_f,
                float(max_vib_ratios[idx]),
                float(smoothings[idx]),
                float(scores[idx]),
                shaper_vals_all[idx],
                shapers[idx],
            )

    def _pick_within_shaper(
        rows: list[tuple[float, float, float, float, np.ndarray, tuple[np.ndarray, np.ndarray]]],
    ) -> tuple[float, float, float, float, np.ndarray, tuple[np.ndarray, np.ndarray]]:
        return _pick_row_within_shaper(rows, shaper_firmware)

    def _candidate(row: tuple, rows: list) -> ShaperCandidate:
        freq, vib_ratio, smoothing, score, attenuation, pulses = row
        if is_kalico_smoother:
            max_accel = kalico_smoother_max_accel(name_key, freq, scv=scv)
        else:
            max_accel = shaper_max_accel_for_firmware(pulses, scv, shaper_firmware)
        return ShaperCandidate(
            name=name,
            freq_hz=freq,
            vibrations_pct=vib_ratio * 100.0,
            smoothing=smoothing,
            max_accel_mm_s2=max_accel,
            score=score,
            attenuation_curve=attenuation,
            fit_rows=rows,
        )

    if max_smoothing_mm:
        # fit_shaper (Klipper and Kalico): `for test_freq in test_freqs[::-1]: ... if max_smoothing and
        # shaper_smoothing > max_smoothing and best_res: return best_res`. Walk the firmware's own grid in
        # its order, a chunk at a time so a limit that binds near the top costs only the rows above it.
        walk_rows: dict = {}
        walk = firmware_test_freqs(name_key, walk_step_hz)[::-1]
        walked: list = []
        best_res: tuple | None = None
        for start in range(0, len(walk), _MAX_SMOOTHING_WALK_CHUNK):
            chunk = walk[start : start + _MAX_SMOOTHING_WALK_CHUNK]
            _eval_grid(chunk, walk_rows)
            for fc in chunk:
                row = walk_rows[round(float(fc), 6)]
                if best_res is not None and row[2] > max_smoothing_mm:
                    return _candidate(best_res, sorted(walked, key=lambda r: r[0]))
                walked.append(row)
                if best_res is None or best_res[1] > row[1]:
                    best_res = row
        # The limit never bound: fit_shaper's usual choice, on PrintSim's usual grid below

    # Stage 1: coarse sweep across [lo_f, hi_f]
    _eval_grid(candidate_freqs)

    # Stage 2: 0.25 Hz fine local refinement around min-vibration and min-score basins (not for a
    # Kalico smoother: it is fitted on Kalico's own grid, ``kalico_test_freqs``)
    if not skip_fine and not is_kalico_smoother and len(candidate_freqs) >= 2:
        coarse_rows = sorted(evaluated.values(), key=lambda r: r[0])
        best_vib_coarse = min(coarse_rows, key=lambda r: r[1])
        sel_coarse = _pick_within_shaper(coarse_rows)
        min_score_coarse = min(coarse_rows, key=lambda r: r[3])
        step_coarse = float(candidate_freqs[1] - candidate_freqs[0])
        lo_bound = float(candidate_freqs[0])
        hi_bound = float(candidate_freqs[-1])
        for anchor_f in {best_vib_coarse[0], sel_coarse[0], min_score_coarse[0]}:
            fine_lo = max(lo_bound, anchor_f - step_coarse)
            fine_hi = min(hi_bound, anchor_f + step_coarse)
            if fine_hi > fine_lo + 0.1:
                fine_grid = np.arange(fine_lo, fine_hi + 0.125, 0.25, dtype=float)
                _eval_grid(fine_grid)

    all_rows = sorted(evaluated.values(), key=lambda r: r[0])
    return _candidate(_pick_within_shaper(all_rows), all_rows)


def compute_step_response(
    freq_hz: float,
    damping_ratio: float,
    shaper_name: str,
    shaper_freq_hz: float,
    shaper_damping_ratio: float = DEFAULT_SHAPER_DAMPING_RATIO,
    t_max_s: float = 0.16,
    n_pts: int = 161,
    shaper_ei_defs: str = "closed_form",
) -> dict:
    """Compute exact analytical 2nd-order underdamped step response with input-shaper convolution.

    ``shaper_ei_defs`` is the EI / 2HUMP_EI / 3HUMP_EI definition (``get_shaper_pulses``).

    Uses the closed-form unit step response
        y(t) = 1 - exp(-zeta * w_n * t) * (cos(w_d * t) + (zeta / sqrt(1 - zeta^2)) * sin(w_d * t))
    for t >= 0, convolved with normalized shaper impulses (A_i / sum(A), T_i).
    """
    f_n = float(freq_hz)
    if f_n <= 0.0:
        raise ValueError(f"freq_hz must be positive, got {freq_hz}")
    zeta = float(damping_ratio)
    if not (0.0 <= zeta < 1.0):
        raise ValueError(f"damping_ratio must be in [0, 1), got {damping_ratio}")
    if t_max_s <= 0.0 or n_pts < 2:
        raise ValueError("t_max_s must be positive and n_pts >= 2.")

    omega_n = 2.0 * math.pi * f_n
    df = math.sqrt(1.0 - zeta * zeta)
    omega_d = omega_n * df
    zeta_over_df = zeta / df

    def _step_2nd_order(tau: np.ndarray) -> np.ndarray:
        out = np.zeros_like(tau, dtype=float)
        pos = tau >= 0.0
        if np.any(pos):
            tp = tau[pos]
            out[pos] = 1.0 - np.exp(-zeta * omega_n * tp) * (
                np.cos(omega_d * tp) + zeta_over_df * np.sin(omega_d * tp)
            )
        return out

    t_s = np.linspace(0.0, float(t_max_s), int(n_pts), dtype=float)
    t_ms = t_s * 1e3
    unshaped = _step_2nd_order(t_s)

    key = shaper_name.strip().upper()
    if key == "NONE":
        amps = np.array([1.0], dtype=float)
        times = np.array([0.0], dtype=float)
    else:
        amps, times = get_shaper_pulses(
            key,
            float(shaper_freq_hz),
            damping_ratio=float(shaper_damping_ratio),
            ei_defs=shaper_ei_defs,
        )
    weights = amps / float(np.sum(amps))

    if key == "NONE":
        shaped = unshaped.copy()
    else:
        shaped = np.zeros_like(t_s, dtype=float)
        for w_i, tau_i in zip(weights, times):
            shaped += float(w_i) * _step_2nd_order(t_s - float(tau_i))

    overshoot_unshaped_pct = max(0.0, (float(np.max(unshaped)) - 1.0) * 100.0)
    overshoot_shaped_pct = max(0.0, (float(np.max(shaped)) - 1.0) * 100.0)

    def _settling_time_ms(y: np.ndarray, band: float = 0.02) -> float:
        err = np.abs(y - 1.0)
        outside = np.flatnonzero(err > band)
        if outside.size == 0:
            return 0.0
        last_out = int(outside[-1])
        if last_out >= len(t_ms) - 1:
            return float(t_ms[-1])
        e0 = float(err[last_out])
        e1 = float(err[last_out + 1])
        if e0 > e1 + 1e-12:
            alpha = (e0 - band) / (e0 - e1)
            alpha = max(0.0, min(1.0, alpha))
            return float(t_ms[last_out] + alpha * (t_ms[last_out + 1] - t_ms[last_out]))
        return float(t_ms[last_out + 1])

    settle_unshaped_ms = _settling_time_ms(unshaped, 0.02)
    settle_shaped_ms = _settling_time_ms(shaped, 0.02)

    return {
        "time_ms": [round(float(v), 3) for v in t_ms],
        "unshaped": [round(float(v), 5) for v in unshaped],
        "shaped": [round(float(v), 5) for v in shaped],
        "overshoot_unshaped_pct": round(float(overshoot_unshaped_pct), 2),
        "overshoot_shaped_pct": round(float(overshoot_shaped_pct), 2),
        "settle_time_unshaped_ms": round(float(settle_unshaped_ms), 2),
        "settle_time_shaped_ms": round(float(settle_shaped_ms), 2),
    }


def compute_vfa_forcing_harmonics(
    speed_mm_s: float,
    pulley_teeth: int = 20,
    belt_pitch_mm: float = 2.0,
    steps_per_rev: int = 200,
) -> dict:
    """Compute speed-dependent VFA belt-mesh and stepper electrical forcing harmonics.

    Diagnostic only: kept strictly separate from standstill Klipper input-shaper scoring.
    """
    if pulley_teeth <= 0:
        raise ValueError(f"pulley_teeth must be positive, got {pulley_teeth}")
    if belt_pitch_mm <= 0.0:
        raise ValueError(f"belt_pitch_mm must be positive, got {belt_pitch_mm}")
    if steps_per_rev <= 0:
        raise ValueError(f"steps_per_rev must be positive, got {steps_per_rev}")

    speed = max(0.0, float(speed_mm_s))
    pulley_circ_mm = float(pulley_teeth) * float(belt_pitch_mm)
    rotor_teeth = float(steps_per_rev) / 4.0

    belt_mesh_hz = speed / float(belt_pitch_mm)
    motor_rps_hz = speed / pulley_circ_mm
    motor_elec_hz = motor_rps_hz * rotor_teeth
    motor_elec_2x_hz = 2.0 * motor_elec_hz
    vfa_step_hz = 4.0 * motor_elec_hz
    motor_elec_8x_hz = 8.0 * motor_elec_hz

    belt_mesh_wavelength_mm = float(belt_pitch_mm)
    motor_full_step_wavelength_mm = pulley_circ_mm / float(steps_per_rev)
    motor_elec_wavelength_mm = pulley_circ_mm / rotor_teeth
    motor_elec_2x_wavelength_mm = motor_elec_wavelength_mm / 2.0

    return {
        "speed_mm_s": round(speed, 2),
        "pulley_teeth": int(pulley_teeth),
        "belt_pitch_mm": round(float(belt_pitch_mm), 4),
        "steps_per_rev": int(steps_per_rev),
        "rotor_teeth": round(rotor_teeth, 2),
        "belt_mesh_hz": round(belt_mesh_hz, 3),
        "motor_rps_hz": round(motor_rps_hz, 4),
        "motor_elec_hz": round(motor_elec_hz, 3),
        "motor_elec_2x_hz": round(motor_elec_2x_hz, 3),
        "vfa_step_hz": round(vfa_step_hz, 3),
        "motor_elec_8x_hz": round(motor_elec_8x_hz, 3),
        "belt_mesh_wavelength_mm": round(belt_mesh_wavelength_mm, 4),
        "motor_full_step_wavelength_mm": round(motor_full_step_wavelength_mm, 4),
        "motor_elec_wavelength_mm": round(motor_elec_wavelength_mm, 4),
        "motor_elec_2x_wavelength_mm": round(motor_elec_2x_wavelength_mm, 4),
    }


def calibrate_axis_shapers(
    axis: str,
    primary_freq_hz: float,
    secondary_modes: Sequence[tuple[float, float] | tuple[float, float, float]] = (),
    scv: float = 5.0,
    shaper_choice: str = "auto",
    damping_ratio: float = DEFAULT_SHAPER_DAMPING_RATIO,
    freqs_hz: np.ndarray | None = None,
    raw_psd: np.ndarray | None = None,
    psd_damping_ratio: float | None = None,
    psd_damping_secondary: float | None = None,
    normalize_psd: bool = True,
    ref_peak: float = 100.0,
    ref_all_vibrations: float | None = None,
    measured_damping_override: float | None = None,
    test_damping_ratios: Sequence[float] = TEST_DAMPING_RATIOS,
    shaper_names: Sequence[str] | None = None,
    include_step_response: bool = True,
    fast_diagnostic: bool = False,
    inverse_model_freq_spread: float | None = None,
    shaper_firmware: str | None = None,
    ref_raw_psd: np.ndarray | None = None,
    include_zv_readiness: bool = True,
    shaper_ei_defs: str | None = None,
    upper_mode_height: float = 0.0,
    max_smoothing_mm: float | None = None,
    sensor_local_modes: Sequence[tuple[float, float, float]] = (),
    noise_floor_delta: float = 0.0,
    shaketune_test_max_freq_hz: float | None = None,
    shaketune_fix_damping_bugs: bool = False,
) -> AxisShaperGraph:
    """Run full Klipper `shaper_calibrate` optimization over `[5, 220] Hz` for one axis.

    ``upper_mode_height`` (synthesized PSD only) adds the unresolved upper mode of
    ``synthesize_axis_psd``; the modal solver passes ``UNRESOLVED_UPPER_MODE_HEIGHT``.

    ``max_smoothing_mm`` is the firmware's ``[resonance_tester] max_smoothing`` (``SHAPER_CALIBRATE
    MAX_SMOOTHING=``; at least ``MAX_SMOOTHING_MIN_MM``, None for no limit), applied to every shaper's
    fit under every rule (see ``_fit_single_shaper``). ZV readiness ignores it: it judges the graph.

    `inverse_model_freq_spread` overrides the +/- belt-frequency spread the inverse-model smoothers
    (`INVERSE_MODEL_SHAPER_NAMES`) are scored over; `None` uses `INVERSE_MODEL_FREQ_SPREAD`.
    ``shaper_firmware`` (``SHAPER_FIRMWARE_RULES``, default ``DEFAULT_SHAPER_FIRMWARE``) picks whose
    fitting and automatic selection to reproduce. ``ref_raw_psd`` is the reference PSD for Kalico's
    frequency-weighted threshold when ``normalize_psd`` is False. ``include_zv_readiness`` attaches
    ``zv_readiness`` (skipped with ``fast_diagnostic``). ``shaper_ei_defs`` (``auto`` / None, or one of
    ``SHAPER_EI_DEFS``) is which definition of EI, 2HUMP_EI and 3HUMP_EI is fitted; ``auto`` is the
    rule's own (``resolve_shaper_ei_defs``). The graph records the one used.

    ``shaper_names`` defaults to ``SHAPER_NAMES``, or under ``kalico`` to ``KALICO_FIT_SHAPERS``
    (Kalico's automatic list, smoothers first, plus ZV and 3HUMP_EI reported alongside). Under
    ``kalico`` an explicit list is also Kalico's whole pool, like ``SHAPER_CALIBRATE SHAPERS=...``.
    """
    call_args = dict(locals())  # the arguments only: kept on the graph for refit_axis_shapers
    if shaketune_test_max_freq_hz is not None and not 5.0 < shaketune_test_max_freq_hz <= 200.0:
        raise ValueError("Shake&Tune synthetic acquisition supports excitation ends above 5 Hz and up to 200 Hz.")
    firmware = normalize_shaper_firmware(shaper_firmware)
    ei_defs = resolve_shaper_ei_defs(shaper_ei_defs, firmware)
    if max_smoothing_mm is not None:
        max_smoothing_mm = float(max_smoothing_mm)
        if not max_smoothing_mm >= MAX_SMOOTHING_MIN_MM:
            raise ValueError(
                f"max_smoothing_mm must be at least {MAX_SMOOTHING_MIN_MM} mm (the firmware's minval), "
                f"got {max_smoothing_mm}."
            )
    psd_zeta = 0.055 if psd_damping_ratio is None else float(psd_damping_ratio)
    psd_zeta_sec = psd_zeta if psd_damping_secondary is None else float(psd_damping_secondary)
    if shaketune_test_max_freq_hz is not None and raw_psd is None:
        freqs_hz, raw_psd = synthesize_axis_psd(
            axis, primary_freq_hz, secondary_modes, psd_zeta, psd_zeta_sec,
            upper_mode_height=upper_mode_height, sensor_local_modes=sensor_local_modes,
            noise_floor_delta=noise_floor_delta, shaketune_test_max_freq_hz=shaketune_test_max_freq_hz,
        )
    eff_max_freq = MAX_FREQ_HZ
    eff_max_test_freq = MAX_TEST_FREQ_HZ
    if raw_psd is None:
        synth_freqs_in = freqs_hz
        if synth_freqs_in is None and float(primary_freq_hz) > (MAX_FREQ_HZ - 25.0):
            # When subsystem isolation (or an ultra-stiff machine) pushes the primary resonance
            # above the standard 220 Hz ADXL band, expand the synthetic PSD and shaper search
            # ceiling so the real peak stays in-band instead of clipping the rising skirt at 220 Hz.
            eff_max_freq = min(1500.0, math.ceil((float(primary_freq_hz) * 1.35) / 20.0) * 20.0)
            eff_max_test_freq = eff_max_freq - 5.0
            n_exp_bins = max(NUM_FREQ_BINS, min(600, int(round((eff_max_freq - MIN_FREQ_HZ) / 1.5)) + 1))
            synth_freqs_in = np.linspace(MIN_FREQ_HZ, eff_max_freq, n_exp_bins, dtype=float)
        freqs, psd = synthesize_axis_psd(
            axis=axis,
            primary_freq_hz=primary_freq_hz,
            secondary_modes=secondary_modes,
            damping_primary=psd_zeta,
            damping_secondary=psd_zeta_sec,
            freqs_hz=synth_freqs_in,
            upper_mode_height=upper_mode_height,
            sensor_local_modes=sensor_local_modes,
            noise_floor_delta=noise_floor_delta,
        )
        if len(freqs) > 0:
            eff_max_freq = max(eff_max_freq, float(freqs[-1]))
            eff_max_test_freq = max(eff_max_test_freq, eff_max_freq - 5.0)
    else:
        freqs = (
            np.linspace(MIN_FREQ_HZ, MAX_FREQ_HZ, len(raw_psd), dtype=float)
            if freqs_hz is None
            else np.asarray(freqs_hz, dtype=float).copy()
        )
        psd = np.asarray(raw_psd, dtype=float).copy()
        if len(freqs) != len(psd):
            raise ValueError("freqs_hz and raw_psd must have identical lengths.")
        if normalize_psd:
            peak = float(np.max(psd))
            if peak > 0.0:
                psd *= 100.0 / peak

    if shaketune_test_max_freq_hz is not None:
        if shaketune_fix_damping_bugs:
            # Corrected Shake&Tune path:
            # 1) Measure true -3 dB half-power width at peak/2 (fixing klippain-shaketune#147's peak/sqrt(2)).
            # 2) Shift Klipper's robustness test damping band (-0.025, 0, +0.05) onto the measured damping
            #    so real thermal/tension drift is still checked without the unphysical 0.03 -> 0.15 gap.
            reading = estimate_psd_damping_ratio(freqs, psd)
            damping_ratio = DEFAULT_SHAPER_DAMPING_RATIO if reading is None else reading
            test_damping_ratios = tuple(
                max(0.005, min(0.5, float(damping_ratio) + (float(tr) - DEFAULT_SHAPER_DAMPING_RATIO)))
                for tr in test_damping_ratios
            )
        else:
            # Shake&Tune crafts pulses from the width of the recorded PSD. Klipper still
            # scores those pulses over its firmware-defined range of test damping ratios.
            reading = estimate_shaketune_damping_ratio(freqs, psd)
            damping_ratio = DEFAULT_SHAPER_DAMPING_RATIO if reading is None else reading
    peak_freq = float(freqs[int(np.argmax(psd))]) if float(np.max(psd)) > 0.0 else float(primary_freq_hz)
    if measured_damping_override is not None:
        measured_zeta = float(max(0.02, min(0.25, measured_damping_override)))
    elif raw_psd is None:
        # Measure half-power bandwidth on a fine 0.15 Hz local grid around primary_freq_hz
        # so narrow low-frequency peaks (~15-35 Hz, FWHM ~2-4 Hz) never alias on the display grid.
        f_p = max(float(primary_freq_hz), 5.0)
        fine_lo = max(2.0, min(f_p * 0.5, eff_max_freq - 10.0))
        fine_hi = min(eff_max_freq, max(f_p * 1.6, f_p + 12.0))
        fine_step = 0.15 if (fine_hi - fine_lo) <= 250.0 else max(0.25, (fine_hi - fine_lo) / 1000.0)
        fine_freqs = np.arange(fine_lo, fine_hi + 0.05, fine_step, dtype=float)
        _, fine_psd = synthesize_axis_psd(
            axis=axis,
            primary_freq_hz=primary_freq_hz,
            secondary_modes=secondary_modes,
            damping_primary=psd_zeta,
            damping_secondary=psd_zeta_sec,
            freqs_hz=fine_freqs,
            upper_mode_height=upper_mode_height,
            sensor_local_modes=sensor_local_modes,
            noise_floor_delta=noise_floor_delta,
        )
        measured_zeta = estimate_psd_damping_ratio(fine_freqs, fine_psd)
    else:
        measured_zeta = estimate_psd_damping_ratio(freqs, psd)

    if normalize_psd:
        vibr_threshold = float(np.max(psd)) / SHAPER_VIBRATION_REDUCTION
        all_vibrations = max(float(np.sum(np.maximum(psd - vibr_threshold, 0.0))), 1e-12)
        tie_w = 0.0
    else:
        vibr_threshold = float(ref_peak) / SHAPER_VIBRATION_REDUCTION
        all_vibrations = (
            max(float(ref_all_vibrations), 1e-12)
            if ref_all_vibrations is not None
            else max(float(np.sum(np.maximum(psd - vibr_threshold, 0.0))), 1e-12)
        )
        tie_w = 0.02

    center_f = float(primary_freq_hz) if not normalize_psd else peak_freq
    if shaper_names is not None:
        eval_names = tuple(shaper_names)
    else:
        eval_names = KALICO_FIT_SHAPERS if firmware == "kalico" else SHAPER_NAMES
    choice_norm = shaper_choice.strip().upper()
    if ei_defs != "closed_form":
        # Exclude polynomial EI-family shapers whose damping-ratio validity cap is exceeded
        # during automatic selection, while letting an explicit choice of that shaper raise.
        eval_names = tuple(
            n
            for n in eval_names
            if n.strip().upper() == choice_norm
            or damping_ratio <= SHAPER_MAX_DAMPING_RATIO.get(n.strip().upper(), 1.0)
        )
    cand_step = 2.5 if fast_diagnostic else 1.25
    eff_test_drs = (float(damping_ratio),) if fast_diagnostic else test_damping_ratios

    def _fit(name: str, freq_spread: float | None = None) -> ShaperCandidate:
        grid, skip_fine = _fit_freq_grid(
            name,
            center_f,
            cand_step,
            firmware,
            fast_diagnostic,
            ei_defs,
            max_test_freq_hz=eff_max_test_freq,
        )
        return _fit_single_shaper(
            name=name,
            freqs_hz=freqs,
            raw_psd=psd,
            candidate_freqs=grid,
            vibr_threshold=vibr_threshold,
            all_vibrations=all_vibrations,
            scv=scv,
            damping_ratio=damping_ratio,
            soft_tiebreak_weight=tie_w,
            test_damping_ratios=eff_test_drs,
            skip_fine=skip_fine,
            freq_spread=freq_spread,
            shaper_firmware=firmware,
            ref_psd=ref_raw_psd,
            shaper_ei_defs=ei_defs,
            max_smoothing_mm=max_smoothing_mm,
            walk_step_hz=1.0 if fast_diagnostic else KLIPPER_TEST_FREQ_STEP_HZ,
        )

    fitted = [_fit(name) for name in eval_names]
    candidates = list(fitted)

    choice_norm = shaper_choice.strip().upper()
    close_call: dict | None = None
    if choice_norm == "AUTO":
        def _refine(name: str, f_lo: float, f_hi: float) -> list:
            grid = np.arange(f_lo + KLIPPER_TEST_FREQ_STEP_HZ, f_hi, KLIPPER_TEST_FREQ_STEP_HZ)
            if grid.size == 0:
                return []
            return _fit_single_shaper(
                name=name,
                freqs_hz=freqs,
                raw_psd=psd,
                candidate_freqs=grid,
                vibr_threshold=vibr_threshold,
                all_vibrations=all_vibrations,
                scv=scv,
                damping_ratio=damping_ratio,
                soft_tiebreak_weight=tie_w,
                test_damping_ratios=eff_test_drs,
                skip_fine=True,
                shaper_firmware=firmware,
                ref_psd=ref_raw_psd,
                shaper_ei_defs=ei_defs,
            ).fit_rows

        selected, decisions, candidates = _walk_shaper_selection(
            candidates,
            firmware,
            scv=scv,
            refine=None if fast_diagnostic else _refine,
            # An explicit list is the whole of Kalico's pool, as SHAPER_CALIBRATE SHAPERS=... is
            kalico_pool=eval_names if shaper_names is not None else None,
        )
        close_call = _close_call_from_decisions(selected, decisions)
        shaped_psd = psd * selected.attenuation_curve
        rec_name = selected.name
        rec_freq = selected.freq_hz
        rec_accel = selected.max_accel_mm_s2
    elif choice_norm == "NONE":
        shaped_psd = psd.copy()
        rec_name = "NONE"
        rec_freq = center_f
        omega_none = 2.0 * math.pi * max(float(primary_freq_hz), 5.0)
        rec_accel = NONE_SHAPER_ALLOWABLE_RINGING_MM * (omega_none * omega_none)
    else:
        matched = next((c for c in candidates if c.name == choice_norm), None)
        if matched is None and (choice_norm in ADVANCED_SHAPER_NAMES or choice_norm in SHAPER_NAMES):
            matched = _fit(
                choice_norm,
                freq_spread=(inverse_model_freq_spread if choice_norm in INVERSE_MODEL_SHAPER_NAMES else None),
            )
        if matched is None:
            raise ValueError(f"Unsupported shaper_choice '{shaper_choice}'.")
        shaped_psd = psd * matched.attenuation_curve
        rec_name = matched.name
        rec_freq = matched.freq_hz
        rec_accel = matched.max_accel_mm_s2

    step_response = (
        compute_step_response(
            freq_hz=peak_freq,
            damping_ratio=measured_zeta,
            shaper_name=rec_name,
            shaper_freq_hz=rec_freq,
            shaper_damping_ratio=damping_ratio,
            shaper_ei_defs=ei_defs,
        )
        if (include_step_response and not fast_diagnostic)
        else None
    )

    graph = AxisShaperGraph(
        axis=axis.upper(),
        freqs_hz=freqs,
        raw_psd=psd,
        shaped_psd=shaped_psd,
        peak_freq_hz=peak_freq,
        damping_ratio=measured_zeta,
        recommended_shaper=rec_name,
        recommended_freq_hz=rec_freq,
        recommended_max_accel_mm_s2=rec_accel,
        candidates=candidates,
        step_response=step_response,
        close_call=close_call,
        shaper_firmware=firmware,
        shaper_ei_defs=ei_defs,
        fit_inputs=call_args,
        max_smoothing_mm=max_smoothing_mm,
        shaper_damping_ratio=damping_ratio,
    )
    if include_zv_readiness and not fast_diagnostic:
        from printsim.fea.shaper_readiness import zv_readiness

        graph.zv_readiness = zv_readiness(
            freqs,
            psd,
            firmware=firmware,
            scv=scv,
            damping_ratio=damping_ratio,
            main_damping_ratio=measured_zeta,
            axis=axis,
            firmware_pick=next((c for c in candidates if c.name == rec_name), None) if choice_norm == "AUTO" else None,
            # a max_smoothing fit stops early, so its rows are not the whole fit readiness re-picks
            klipper_fits=(
                fitted if (normalize_psd and firmware != "kalico" and not tie_w and max_smoothing_mm is None) else None
            ),
            ei_defs=ei_defs,
            test_damping_ratios=eff_test_drs,
            stand_in_freq_hz=(
                UNRESOLVED_UPPER_MODE_RATIO * float(primary_freq_hz)
                if (
                    raw_psd is None
                    and effective_unresolved_upper_mode_height(
                        primary_freq_hz, secondary_modes, psd_zeta, upper_mode_height
                    )
                    > 0.0
                )
                else None
            ),
        )
    return graph


_KEEP_MAX_SMOOTHING: Any = object()  # refit_axis_shapers: keep the graph's own max_smoothing


def refit_axis_shapers(
    graph: AxisShaperGraph,
    shaper_firmware: str,
    shaper_choice: str = "auto",
    max_smoothing_mm: float | None = _KEEP_MAX_SMOOTHING,
) -> AxisShaperGraph:
    """Replay the fit that produced ``graph`` under another firmware's rule.

    Same PSD, damping, square corner velocity, candidate grid and ``max_smoothing_mm``; only
    ``shaper_firmware`` (and ``shaper_choice``, ``auto`` by default) change. The step response and ZV
    readiness are skipped. ``recommended_shaper`` is then what that firmware's ``SHAPER_CALIBRATE``
    would pick for the same machine, as if ``kinematics.shaper_firmware`` had been set to it.
    Passing ``max_smoothing_mm`` (a limit in mm, or None for none) replays it with that limit instead.
    The EI-family definition is the one the original fit asked for: an explicit one is kept, ``auto``
    becomes the new rule's own.
    """
    if graph.fit_inputs is None:
        raise ValueError("This graph was not made by calibrate_axis_shapers, so it cannot be refitted.")
    kwargs = dict(graph.fit_inputs)
    kwargs.update(
        shaper_firmware=normalize_shaper_firmware(shaper_firmware),
        shaper_choice=shaper_choice,
        include_step_response=False,
        include_zv_readiness=False,
    )
    if max_smoothing_mm is not _KEEP_MAX_SMOOTHING:
        kwargs["max_smoothing_mm"] = max_smoothing_mm
    return calibrate_axis_shapers(**kwargs)

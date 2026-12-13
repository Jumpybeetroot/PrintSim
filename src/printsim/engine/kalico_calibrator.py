"""PrintSim Digital Twin Calibrator from real Kalico telemetry.

Closes the loop between real Kalico machine measurements and PrintSim YAML specs:
  1. Ingests ``TEST_RESONANCES`` / ``SHAPER_CALIBRATE`` CSVs (auto-detecting
     ``psd_power=1`` vs ``psd_power=2`` headers), extracting primary belt/locked-rotor
     resonance (``f_x``, ``f_y``), half-power damping (``zeta_x``, ``zeta_y``), and
     secondary rocking mode ``(f_2, share)``.
  2. Ingests ``CORNER_RING_TEST`` / ``BELT_STRETCH_CALIBRATE`` JSON or console log
     output (bed-grid frequencies, bed spread, and nulling stretch ratio).
  3. Ingests ``tmc4671_iq_logger`` CSV traces (velocity, acceleration, ``I_q`` current)
     to identify Coulomb friction, viscous damping, and effective rotor inertia.
  4. Compares measured telemetry against a PrintSim ``evaluate_printer`` baseline and
     fits calibrated spec overrides (belt stiffness/tension scaling, modal damping,
     rail drag/friction, rotor inertia, and bed frequency map spread), emitting:
       - Updated calibrated PrintSim YAML,
       - Structured JSON + Markdown fit report with explicit unit suffixes,
       - Ready-to-paste Kalico config snippet (``[input_shaper]``,
         ``[belt_frequency_map]``, ``[tmc4671_sync]``).

All internal physics calculations use strict SI units (m, kg, s, N, N*m, rad/s, A).
All exported fields carry explicit unit suffixes (``_hz``, ``_um``, ``_ma``, ``_n_m``,
``_n``, ``_kg_m2``, ``_pct``, ``_ratio``, ``_mm``, ``_mm_s2``).
No top-level ``scipy`` imports are used so this module remains Pyodide WASM safe.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from printsim.engine.evaluator import evaluate_printer
from printsim.fea.modal import solve_modal_fea
from printsim.geometry.builder import build_assembly
from printsim.schema.overrides import (
    gantry_bracket_catalog_damping_delta,
    resolve_belt,
    resolve_corner_joint,
)
from printsim.schema.printer import PrinterSpec

_TWO_PI = 2.0 * math.pi
_SQRT2 = math.sqrt(2.0)

_FREQ_COL_NAMES = frozenset({"freq", "frequency", "freq_hz", "frequency_hz", "hz"})
_TIME_COL_NAMES = frozenset({"time", "t", "t_s", "time_s", "timestamp"})

_NUM = r"[0-9]+(?:\.[0-9]+)?"
_SIGNED_NUM = r"[+-]?[0-9]+(?:\.[0-9]+)?"

_STRETCH_LINE_RE = re.compile(
    rf"(?i)\b([XY])\s+axis(?:\s+at\s+X({_SIGNED_NUM})\s+Y({_SIGNED_NUM}))?:\s+"
    rf"belt\s+frequency\s+({_NUM})\s*Hz\s*\(was\s+({_NUM})\),\s*"
    rf"damping\s+ratio\s+({_NUM}).*?"
    rf"ringing\s+({_NUM})\s*um\s+before,\s*({_NUM})\s*um\s+left"
)
_CORNER_HEADER_RE = re.compile(
    rf"(?i)corner\s+ring\s+test\s+on\s+([XY]).*?belt\s+frequency\s+about\s+({_NUM})\s*Hz"
)
_CORNER_RING_RE = re.compile(
    rf"(?i)accel\s+({_NUM}),\s*speed\s+({_NUM}):\s*ringing\s+({_NUM})\s*um\s+at\s+"
    rf"({_NUM})\s*Hz,\s*damping\s+ratio\s+({_NUM})"
)
_CORNER_NORING_RE = re.compile(
    rf"(?i)accel\s+({_NUM}),\s*speed\s+({_NUM}):\s*no\s+ringing\s+found\s*"
    rf"\(below\s+about\s+({_NUM})\s*um"
)


# ---------------------------------------------------------------------------
# Exported Data Models (Explicit Unit Suffixes)
# ---------------------------------------------------------------------------


@dataclass
class SecondaryModeReading:
    """Secondary rocking/racking mode extracted from a resonance PSD."""

    found: bool = False
    freq_hz: float | None = None
    damping_ratio: float | None = None
    share_ratio: float | None = None
    peak_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "found": bool(self.found),
            "freq_hz": round(self.freq_hz, 2) if self.freq_hz is not None else None,
            "damping_ratio": (
                round(self.damping_ratio, 4) if self.damping_ratio is not None else None
            ),
            "share_ratio": (
                round(self.share_ratio, 4) if self.share_ratio is not None else None
            ),
            "peak_ratio": (
                round(self.peak_ratio, 4) if self.peak_ratio is not None else None
            ),
        }


@dataclass
class ResonanceAxisReading:
    """System-ID parameters extracted from a Kalico resonance CSV for one axis."""

    axis: str
    source_format: str
    psd_power: float
    selected_column: str
    sample_count: int
    peak_freq_hz: float
    damping_ratio: float
    secondary_mode: SecondaryModeReading = field(default_factory=SecondaryModeReading)

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "source_format": self.source_format,
            "psd_power": float(self.psd_power),
            "selected_column": self.selected_column,
            "sample_count": int(self.sample_count),
            "peak_freq_hz": round(float(self.peak_freq_hz), 2),
            "damping_ratio": round(float(self.damping_ratio), 4),
            "secondary_mode": self.secondary_mode.to_dict(),
        }


@dataclass
class RingTestReading:
    """Parsed CORNER_RING_TEST / BELT_STRETCH_CALIBRATE telemetry."""

    source_format: str
    x_points_mm: list[float] = field(default_factory=list)
    y_points_mm: list[float] = field(default_factory=list)
    freq_x_grid_hz: list[list[float]] = field(default_factory=list)
    freq_y_grid_hz: list[list[float]] = field(default_factory=list)
    center_freq_x_hz: float | None = None
    center_freq_y_hz: float | None = None
    bed_spread_x_pct: float | None = None
    bed_spread_y_pct: float | None = None
    nulling_stretch_ratio_x: float | None = None
    nulling_stretch_ratio_y: float | None = None
    damping_x_ratio: float | None = None
    damping_y_ratio: float | None = None
    ringing_before_x_um: float | None = None
    ringing_after_x_um: float | None = None
    ringing_before_y_um: float | None = None
    ringing_after_y_um: float | None = None
    sample_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_format": self.source_format,
            "x_points_mm": [round(float(v), 2) for v in self.x_points_mm],
            "y_points_mm": [round(float(v), 2) for v in self.y_points_mm],
            "freq_x_grid_hz": [
                [round(float(v), 2) for v in row] for row in self.freq_x_grid_hz
            ],
            "freq_y_grid_hz": [
                [round(float(v), 2) for v in row] for row in self.freq_y_grid_hz
            ],
            "center_freq_x_hz": (
                round(self.center_freq_x_hz, 2)
                if self.center_freq_x_hz is not None
                else None
            ),
            "center_freq_y_hz": (
                round(self.center_freq_y_hz, 2)
                if self.center_freq_y_hz is not None
                else None
            ),
            "bed_spread_x_pct": (
                round(self.bed_spread_x_pct, 2)
                if self.bed_spread_x_pct is not None
                else None
            ),
            "bed_spread_y_pct": (
                round(self.bed_spread_y_pct, 2)
                if self.bed_spread_y_pct is not None
                else None
            ),
            "nulling_stretch_ratio_x": (
                round(self.nulling_stretch_ratio_x, 4)
                if self.nulling_stretch_ratio_x is not None
                else None
            ),
            "nulling_stretch_ratio_y": (
                round(self.nulling_stretch_ratio_y, 4)
                if self.nulling_stretch_ratio_y is not None
                else None
            ),
            "damping_x_ratio": (
                round(self.damping_x_ratio, 4)
                if self.damping_x_ratio is not None
                else None
            ),
            "damping_y_ratio": (
                round(self.damping_y_ratio, 4)
                if self.damping_y_ratio is not None
                else None
            ),
            "ringing_before_x_um": (
                round(self.ringing_before_x_um, 2)
                if self.ringing_before_x_um is not None
                else None
            ),
            "ringing_after_x_um": (
                round(self.ringing_after_x_um, 2)
                if self.ringing_after_x_um is not None
                else None
            ),
            "ringing_before_y_um": (
                round(self.ringing_before_y_um, 2)
                if self.ringing_before_y_um is not None
                else None
            ),
            "ringing_after_y_um": (
                round(self.ringing_after_y_um, 2)
                if self.ringing_after_y_um is not None
                else None
            ),
            "sample_count": int(self.sample_count),
        }


@dataclass
class IqAxisFit:
    """Per-axis Coulomb friction, viscous damping, and inertia fit from Iq logs."""

    axis: str
    sample_count: int
    coulomb_current_ma: float | None
    coulomb_torque_n_m: float | None
    coulomb_friction_n: float | None
    viscous_torque_n_m_s_per_rad: float | None
    viscous_damping_n_s_per_m: float | None
    effective_axis_mass_kg: float | None
    effective_rotor_inertia_kg_m2: float | None
    ff_accel_ma_per_m_s2: float | None
    r_squared_ratio: float
    insufficient_evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "sample_count": self.sample_count,
            "insufficient_evidence": list(self.insufficient_evidence),
            "coulomb_current_ma": _rounded_estimate(self.coulomb_current_ma, 2),
            "coulomb_torque_n_m": _rounded_estimate(self.coulomb_torque_n_m, 5),
            "coulomb_friction_n": _rounded_estimate(self.coulomb_friction_n, 3),
            "viscous_torque_n_m_s_per_rad": _rounded_estimate(self.viscous_torque_n_m_s_per_rad, 6),
            "viscous_damping_n_s_per_m": _rounded_estimate(self.viscous_damping_n_s_per_m, 4),
            "effective_axis_mass_kg": _rounded_estimate(self.effective_axis_mass_kg, 4),
            "effective_rotor_inertia_kg_m2": self.effective_rotor_inertia_kg_m2,
            "ff_accel_ma_per_m_s2": _rounded_estimate(self.ff_accel_ma_per_m_s2, 3),
            "r_squared_ratio": round(self.r_squared_ratio, 4),
        }


def _rounded_estimate(value: float | None, digits: int) -> float | None:
    return round(value, digits) if value is not None else None



@dataclass
class IqTraceReading:
    """Aggregated TMC4671 Iq trace friction and inertia identification."""

    sample_count: int
    motor_ids: list[str]
    kt_n_m_per_a: float
    pulley_radius_mm: float
    motors_per_axis: int
    axes: dict[str, IqAxisFit] = field(default_factory=dict)
    mean_coulomb_friction_n: float | None = None
    mean_coulomb_torque_n_m: float | None = None
    mean_coulomb_current_ma: float | None = None
    mean_viscous_damping_n_s_per_m: float | None = None
    effective_rotor_inertia_kg_m2: float | None = None
    recommended_ff_accel_ma_per_m_s2: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": int(self.sample_count),
            "motor_ids": list(self.motor_ids),
            "kt_n_m_per_a": round(float(self.kt_n_m_per_a), 5),
            "pulley_radius_mm": round(float(self.pulley_radius_mm), 4),
            "motors_per_axis": int(self.motors_per_axis),
            "axes": {k: v.to_dict() for k, v in self.axes.items()},
            "mean_coulomb_friction_n": _rounded_estimate(self.mean_coulomb_friction_n, 3),
            "mean_coulomb_torque_n_m": _rounded_estimate(self.mean_coulomb_torque_n_m, 5),
            "mean_coulomb_current_ma": _rounded_estimate(self.mean_coulomb_current_ma, 2),
            "mean_viscous_damping_n_s_per_m": _rounded_estimate(self.mean_viscous_damping_n_s_per_m, 4),
            "effective_rotor_inertia_kg_m2": (
                float(f"{self.effective_rotor_inertia_kg_m2:.4e}")
                if self.effective_rotor_inertia_kg_m2 is not None
                else None
            ),
            "recommended_ff_accel_ma_per_m_s2": (
                round(float(self.recommended_ff_accel_ma_per_m_s2), 3)
                if self.recommended_ff_accel_ma_per_m_s2 is not None
                else None
            ),
        }


@dataclass
class SpecOverrideChange:
    """Single calibrated parameter change applied to a PrintSim PrinterSpec."""

    field: str
    label: str
    before_value: float | str | bool | None
    after_value: float | str | bool | None
    unit: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "label": self.label,
            "before_value": self.before_value,
            "after_value": self.after_value,
            "unit": self.unit,
            "reason": self.reason,
        }


@dataclass
class AxisFitComparison:
    """Before-vs-after modal frequency and damping comparison for one axis."""

    axis: str
    measured_freq_hz: float | None
    baseline_sim_freq_hz: float
    calibrated_sim_freq_hz: float
    baseline_error_pct: float | None
    calibrated_error_pct: float | None
    measured_damping_ratio: float | None
    baseline_sim_damping_ratio: float
    calibrated_sim_damping_ratio: float
    secondary_mode_freq_hz: float | None = None
    secondary_mode_share_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "measured_freq_hz": (
                round(self.measured_freq_hz, 2)
                if self.measured_freq_hz is not None
                else None
            ),
            "baseline_sim_freq_hz": round(float(self.baseline_sim_freq_hz), 2),
            "calibrated_sim_freq_hz": round(float(self.calibrated_sim_freq_hz), 2),
            "baseline_error_pct": (
                round(self.baseline_error_pct, 2)
                if self.baseline_error_pct is not None
                else None
            ),
            "calibrated_error_pct": (
                round(self.calibrated_error_pct, 2)
                if self.calibrated_error_pct is not None
                else None
            ),
            "measured_damping_ratio": (
                round(self.measured_damping_ratio, 4)
                if self.measured_damping_ratio is not None
                else None
            ),
            "baseline_sim_damping_ratio": round(
                float(self.baseline_sim_damping_ratio), 4
            ),
            "calibrated_sim_damping_ratio": round(
                float(self.calibrated_sim_damping_ratio), 4
            ),
            "secondary_mode_freq_hz": (
                round(self.secondary_mode_freq_hz, 2)
                if self.secondary_mode_freq_hz is not None
                else None
            ),
            "secondary_mode_share_ratio": (
                round(self.secondary_mode_share_ratio, 4)
                if self.secondary_mode_share_ratio is not None
                else None
            ),
        }


@dataclass
class KalicoCalibrationReport:
    """Complete Digital Twin calibration report from Kalico telemetry."""

    printer_name: str
    architecture: str
    resonance_x: ResonanceAxisReading | None
    resonance_y: ResonanceAxisReading | None
    ring_test: RingTestReading | None
    iq_trace: IqTraceReading | None
    axis_comparisons: dict[str, AxisFitComparison]
    changes: list[SpecOverrideChange]
    compliance_notes: list[str]
    baseline_fundamental_freq_hz: float
    calibrated_fundamental_freq_hz: float
    baseline_mean_abs_freq_error_pct: float | None
    calibrated_mean_abs_freq_error_pct: float | None
    calibrated_spec: PrinterSpec
    calibrated_yaml: str
    kalico_cfg_snippet: str
    markdown_report: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "architecture": self.architecture,
            "resonance_x": (
                self.resonance_x.to_dict() if self.resonance_x is not None else None
            ),
            "resonance_y": (
                self.resonance_y.to_dict() if self.resonance_y is not None else None
            ),
            "ring_test": (
                self.ring_test.to_dict() if self.ring_test is not None else None
            ),
            "iq_trace": (
                self.iq_trace.to_dict() if self.iq_trace is not None else None
            ),
            "axis_comparisons": {
                k: v.to_dict() for k, v in self.axis_comparisons.items()
            },
            "changes": [c.to_dict() for c in self.changes],
            "compliance_notes": list(self.compliance_notes),
            "baseline_fundamental_freq_hz": round(
                float(self.baseline_fundamental_freq_hz), 2
            ),
            "calibrated_fundamental_freq_hz": round(
                float(self.calibrated_fundamental_freq_hz), 2
            ),
            "baseline_mean_abs_freq_error_pct": (
                round(self.baseline_mean_abs_freq_error_pct, 2)
                if self.baseline_mean_abs_freq_error_pct is not None
                else None
            ),
            "calibrated_mean_abs_freq_error_pct": (
                round(self.calibrated_mean_abs_freq_error_pct, 2)
                if self.calibrated_mean_abs_freq_error_pct is not None
                else None
            ),
            "kalico_cfg_snippet": self.kalico_cfg_snippet,
        }


# ---------------------------------------------------------------------------
# 1. Resonance CSV Ingestion (TEST_RESONANCES / SHAPER_CALIBRATE / Raw ADXL)
# ---------------------------------------------------------------------------


def detect_resonance_csv_psd_power(csv_text: str) -> float:
    """Auto-detect ``psd_power`` (1.0 for SHAPER_CALIBRATE, 2.0 for TEST_RESONANCES).

    Kalico/Klipper ``SHAPER_CALIBRATE`` divides the PSD by frequency before writing
    and appends fitted shaper columns like ``mzv(52.4)`` (header contains ``(``).
    ``TEST_RESONANCES OUTPUT=resonances`` and raw accelerometer traces do not divide
    by frequency (``psd_power = 2.0``).
    """
    reader = csv.reader(io.StringIO(csv_text))
    for row in reader:
        if not row or not row[0].strip() or row[0].strip().startswith("#"):
            continue
        return 1.0 if any("(" in cell for cell in row) else 2.0
    return 2.0


def _sdof_gain(freq_hz: float, f0_hz: float, zeta: float) -> complex:
    r = freq_hz / max(f0_hz, 1e-6)
    return 1.0 / complex(1.0 - r * r, 2.0 * zeta * r)


def _two_mode_gain_mag(
    freq_hz: float,
    f1_hz: float,
    zeta1: float,
    f2_hz: float,
    zeta2: float,
    share: float,
) -> float:
    h1 = _sdof_gain(freq_hz, f1_hz, zeta1)
    h2 = _sdof_gain(freq_hz, f2_hz, zeta2)
    return abs((1.0 - share) * h1 + share * h2)


def _welch_psd_numpy(
    times_s: np.ndarray,
    accel: np.ndarray,
    min_freq_hz: float,
    max_freq_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Welch one-sided PSD from raw accelerometer time series (pure NumPy)."""
    n = int(times_s.size)
    if n < 64:
        raise ValueError("Raw accelerometer time series requires at least 64 samples.")
    dt_s = float(times_s[-1] - times_s[0]) / float(n - 1)
    if dt_s <= 0.0:
        raise ValueError("Accelerometer timestamps must be strictly increasing.")
    fs_hz = 1.0 / dt_s
    nfft = 64
    target = int(fs_hz * 0.5)
    while (nfft << 1) <= n and nfft < target:
        nfft <<= 1
    step = max(1, nfft // 2)
    window = np.hanning(nfft)
    win_norm = float(np.sum(window * window))
    acc_psd = np.zeros(nfft // 2 + 1, dtype=float)
    n_seg = 0
    for start in range(0, n - nfft + 1, step):
        seg = accel[start : start + nfft]
        seg = (seg - float(np.mean(seg))) * window
        spec = np.fft.rfft(seg)
        acc_psd += (spec.real * spec.real + spec.imag * spec.imag) / (fs_hz * win_norm)
        n_seg += 1
    if n_seg == 0:
        raise ValueError("Insufficient samples for Welch PSD segmentation.")
    acc_psd /= float(n_seg)
    freqs_hz = np.fft.rfftfreq(nfft, d=dt_s)
    mask = (freqs_hz >= min_freq_hz) & (freqs_hz <= max_freq_hz)
    return freqs_hz[mask], acc_psd[mask]


def _parabolic_peak(freqs_hz: np.ndarray, values: np.ndarray, idx: int) -> float:
    """Sub-bin parabolic peak interpolation around index ``idx``."""
    if 0 < idx < values.size - 1:
        y0 = float(values[idx - 1])
        y1 = float(values[idx])
        y2 = float(values[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-18:
            delta = 0.5 * (y0 - y2) / denom
            delta = max(-0.5, min(0.5, delta))
            df = 0.5 * float(freqs_hz[idx + 1] - freqs_hz[idx - 1])
            return float(freqs_hz[idx]) + delta * df
    return float(freqs_hz[idx])


def _half_power_damping(
    freqs_hz: np.ndarray,
    response_sq: np.ndarray,
    peak_idx: int,
    peak_freq_hz: float,
) -> float:
    """Estimate viscous damping ratio zeta = df / (2 * f_peak) from -3 dB width."""
    half = 0.5 * float(response_sq[peak_idx])
    if half <= 0.0:
        return 0.05

    f_lo = float(freqs_hz[0])
    for i in range(peak_idx, 0, -1):
        if response_sq[i - 1] <= half <= response_sq[i]:
            dv = float(response_sq[i] - response_sq[i - 1])
            frac = (half - float(response_sq[i - 1])) / dv if dv > 1e-18 else 0.5
            f_lo = float(freqs_hz[i - 1]) + frac * float(freqs_hz[i] - freqs_hz[i - 1])
            break

    f_hi = float(freqs_hz[-1])
    for i in range(peak_idx, response_sq.size - 1):
        if response_sq[i + 1] <= half <= response_sq[i]:
            dv = float(response_sq[i] - response_sq[i + 1])
            frac = (float(response_sq[i]) - half) / dv if dv > 1e-18 else 0.5
            f_hi = float(freqs_hz[i]) + frac * float(freqs_hz[i + 1] - freqs_hz[i])
            break

    fwhm_obs = max(0.0, f_hi - f_lo)
    # Apply Olivero-Longbothum Voigt deconvolution for Welch Hanning PSD bins
    # (1.4406 * df power FWHM) on real Klipper/Kalico calibration CSVs (df >= 1.0 Hz).
    if freqs_hz.size >= 2:
        df = float(np.median(np.diff(freqs_hz)))
        if df >= 1.0:
            w_win = 1.4406 * df
            if fwhm_obs > w_win:
                a_v = 0.5346 * 0.5346 - 0.2166
                b_v = -2.0 * 0.5346 * fwhm_obs
                c_v = fwhm_obs * fwhm_obs - w_win * w_win
                disc = max(0.0, b_v * b_v - 4.0 * a_v * c_v)
                fwhm_obs = max(0.0, (-b_v - math.sqrt(disc)) / (2.0 * a_v))
    zeta = fwhm_obs / (2.0 * max(peak_freq_hz, 1.0))
    return float(max(0.005, min(0.35, zeta)))


def _detect_secondary_mode(
    freqs_hz: np.ndarray,
    psds: np.ndarray,
    f1_hz: float,
    zeta1: float,
    psd_power: float,
) -> SecondaryModeReading:
    """Detect a secondary rocking mode in [1.12 * f1, 2.2 * f1] and estimate its share."""
    p1 = float(np.max(psds))
    if p1 <= 0.0 or freqs_hz.size < 5:
        return SecondaryModeReading(found=False)

    g1_peak = abs(_sdof_gain(f1_hz, f1_hz, zeta1))
    best_idx: int | None = None
    for i in range(2, int(psds.size) - 2):
        f = float(freqs_hz[i])
        if not (1.12 * f1_hz <= f <= 2.2 * f1_hz):
            continue
        if psds[i] > psds[i - 1] and psds[i] >= psds[i + 1]:
            g_ratio = abs(_sdof_gain(f, f1_hz, zeta1)) / max(g1_peak, 1e-9)
            tail = p1 * ((f / f1_hz) ** psd_power) * (g_ratio * g_ratio)
            if psds[i] >= 1.5 * tail and psds[i] >= 0.01 * p1:
                if best_idx is None or psds[i] > psds[best_idx]:
                    best_idx = i

    if best_idx is None:
        return SecondaryModeReading(found=False)

    f2_hz = _parabolic_peak(freqs_hz, psds, best_idx)
    peak_ratio = float(psds[best_idx]) / p1

    # Estimate local half-power damping around the secondary peak on de-weighted PSD
    resp_sq = psds / np.maximum(freqs_hz, 1.0) ** psd_power
    zeta2 = _half_power_damping(freqs_hz, resp_sq, best_idx, f2_hz)
    zeta2 = float(max(0.015, min(0.25, zeta2)))

    # Solve for modal participation share s in (0, 0.90) matching observed peak_ratio
    def _model_ratio(share: float) -> float:
        g_at_1 = _two_mode_gain_mag(f1_hz, f1_hz, zeta1, f2_hz, zeta2, share)
        g_at_2 = _two_mode_gain_mag(f2_hz, f1_hz, zeta1, f2_hz, zeta2, share)
        num = (f2_hz**psd_power) * (g_at_2 * g_at_2)
        den = max((f1_hz**psd_power) * (g_at_1 * g_at_1), 1e-18)
        return num / den

    lo, hi = 0.005, 0.90
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if _model_ratio(mid) < peak_ratio:
            lo = mid
        else:
            hi = mid
    share = 0.5 * (lo + hi)

    return SecondaryModeReading(
        found=True,
        freq_hz=f2_hz,
        damping_ratio=zeta2,
        share_ratio=share,
        peak_ratio=peak_ratio,
    )


def parse_kalico_resonance_csv(
    csv_text: str,
    axis: str,
    *,
    min_freq_hz: float = 15.0,
    max_freq_hz: float = 250.0,
) -> ResonanceAxisReading:
    """Parse a Kalico ``TEST_RESONANCES`` / ``SHAPER_CALIBRATE`` or raw ADXL CSV."""
    ax = axis.strip().upper()
    if ax not in ("X", "Y"):
        raise ValueError(f"Axis must be 'X' or 'Y', got {axis!r}")

    rows = [
        r
        for r in csv.reader(io.StringIO(csv_text))
        if r and r[0].strip() and not r[0].strip().startswith("#")
    ]
    if len(rows) < 2:
        raise ValueError(f"Resonance CSV for axis {ax} has insufficient rows.")

    header = [c.strip() for c in rows[0]]
    lower_header = [c.lower() for c in header]

    freq_idx = next(
        (i for i, name in enumerate(lower_header) if name in _FREQ_COL_NAMES),
        None,
    )
    time_idx = next(
        (i for i, name in enumerate(lower_header) if name in _TIME_COL_NAMES),
        None,
    )

    if freq_idx is not None:
        psd_power = detect_resonance_csv_psd_power(csv_text)
        source_format = (
            "shaper_calibrate_csv" if psd_power == 1.0 else "test_resonances_csv"
        )
        preferred_cols = (
            f"psd_{ax.lower()}",
            "psd_xyz",
            "psd",
            f"accel_{ax.lower()}",
        )
        psd_idx = None
        selected_col = ""
        for col_name in preferred_cols:
            if col_name in lower_header:
                idx = lower_header.index(col_name)
                vals = []
                for r in rows[1:]:
                    if idx < len(r):
                        try:
                            vals.append(float(r[idx]))
                        except ValueError:
                            pass
                if vals and max(vals) > 0.0:
                    psd_idx = idx
                    selected_col = header[idx]
                    break
        if psd_idx is None:
            raise ValueError(
                f"No non-zero PSD column found for axis {ax} in CSV header {header}."
            )

        freqs_list: list[float] = []
        psds_list: list[float] = []
        for r in rows[1:]:
            if freq_idx < len(r) and psd_idx < len(r):
                try:
                    f_val = float(r[freq_idx])
                    p_val = float(r[psd_idx])
                except ValueError:
                    continue
                if min_freq_hz <= f_val <= max_freq_hz and math.isfinite(p_val):
                    freqs_list.append(f_val)
                    psds_list.append(max(0.0, p_val))
        if len(freqs_list) < 5:
            raise ValueError(
                f"Resonance CSV for axis {ax} has fewer than 5 frequency bins in "
                f"[{min_freq_hz}, {max_freq_hz}] Hz."
            )
        freqs_hz = np.asarray(freqs_list, dtype=float)
        psds = np.asarray(psds_list, dtype=float)
        order = np.argsort(freqs_hz)
        freqs_hz = freqs_hz[order]
        psds = psds[order]
        sample_count = int(freqs_hz.size)
    elif time_idx is not None:
        psd_power = 2.0
        source_format = "raw_accel_csv"
        accel_candidates = (f"accel_{ax.lower()}", ax.lower(), f"a_{ax.lower()}")
        acc_idx = next(
            (lower_header.index(c) for c in accel_candidates if c in lower_header),
            None,
        )
        if acc_idx is None:
            raise ValueError(
                f"No acceleration column for axis {ax} in raw CSV header {header}."
            )
        selected_col = header[acc_idx]
        t_vals: list[float] = []
        a_vals: list[float] = []
        for r in rows[1:]:
            if time_idx < len(r) and acc_idx < len(r):
                try:
                    t_vals.append(float(r[time_idx]))
                    a_vals.append(float(r[acc_idx]))
                except ValueError:
                    continue
        sample_count = len(t_vals)
        freqs_hz, psds = _welch_psd_numpy(
            np.asarray(t_vals, dtype=float),
            np.asarray(a_vals, dtype=float),
            min_freq_hz,
            max_freq_hz,
        )
    else:
        raise ValueError(
            f"Unrecognized resonance CSV header {header}: expected 'freq' or 'time' column."
        )

    # Convert PSD = f^psd_power * |G(f)|^2 to |G(f)|^2 for psd_power-invariant f0 & zeta
    resp_sq = psds / np.maximum(freqs_hz, 1.0) ** psd_power
    peak_idx = int(np.argmax(resp_sq))
    peak_freq_hz = _parabolic_peak(freqs_hz, resp_sq, peak_idx)
    damping_ratio = _half_power_damping(freqs_hz, resp_sq, peak_idx, peak_freq_hz)
    secondary = _detect_secondary_mode(
        freqs_hz, psds, peak_freq_hz, damping_ratio, psd_power
    )

    return ResonanceAxisReading(
        axis=ax,
        source_format=source_format,
        psd_power=psd_power,
        selected_column=selected_col,
        sample_count=sample_count,
        peak_freq_hz=peak_freq_hz,
        damping_ratio=damping_ratio,
        secondary_mode=secondary,
    )


# ---------------------------------------------------------------------------
# 2. CORNER_RING_TEST / BELT_STRETCH_CALIBRATE Log & JSON Ingestion
# ---------------------------------------------------------------------------


def _grid_stats(grid: list[list[float]]) -> tuple[float | None, float | None]:
    """Return (center_freq_hz, half_spread_pct) for a 2D bed frequency grid."""
    flat = [v for row in grid for v in row if v > 0.0]
    if not flat:
        return None, None
    ny = len(grid)
    nx = len(grid[0]) if ny else 0
    center = float(grid[ny // 2][nx // 2]) if (ny and nx) else float(np.mean(flat))
    mean_v = float(np.mean(flat))
    spread_pct = (
        100.0 * (max(flat) - min(flat)) / (2.0 * mean_v) if mean_v > 0.0 else 0.0
    )
    return center, spread_pct


def _reshape_grid(
    values: list[float] | list[list[float]],
    nx: int,
    ny: int,
) -> list[list[float]]:
    if not values:
        return []
    if isinstance(values[0], list):
        return [[float(v) for v in row] for row in values]  # type: ignore[union-attr]
    flat = [float(v) for v in values]  # type: ignore[arg-type]
    if nx > 0 and ny > 0 and len(flat) == nx * ny:
        return [flat[r * nx : (r + 1) * nx] for r in range(ny)]
    return [flat]


def _parse_belt_map_ini_block(text: str) -> dict[str, list[float]]:
    """Extract x_points, y_points, freq_x, freq_y from a [belt_frequency_map] snippet."""
    out: dict[str, list[float]] = {}
    in_section = False
    current_key: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_section = line[1:-1].strip().lower() == "belt_frequency_map"
            current_key = None
            continue
        if not in_section:
            continue
        if ":" in line or "=" in line:
            sep = ":" if ":" in line else "="
            key, rest = line.split(sep, 1)
            key = key.strip().lower()
            if key in ("x_points", "y_points", "freq_x", "freq_y"):
                current_key = key
                nums = [
                    float(tok)
                    for tok in rest.replace(",", " ").split()
                    if tok.strip()
                ]
                out.setdefault(key, []).extend(nums)
            else:
                current_key = None
        elif current_key is not None:
            nums = [
                float(tok) for tok in line.replace(",", " ").split() if tok.strip()
            ]
            out.setdefault(current_key, []).extend(nums)
    return out


def parse_kalico_ring_log(text: str) -> RingTestReading:
    """Parse ``CORNER_RING_TEST`` / ``BELT_STRETCH_CALIBRATE`` JSON or console output."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Ring / belt-stretch log input is empty.")

    # Attempt structured JSON first
    if stripped[0] in ("{", "["):
        try:
            payload = json.loads(stripped)
            return _parse_ring_json(payload)
        except json.JSONDecodeError:
            pass

    return _parse_ring_console_log(text)


def _parse_ring_json(payload: Any) -> RingTestReading:
    reading = RingTestReading(source_format="json")
    if isinstance(payload, list):
        records = payload
        meta: dict[str, Any] = {}
    elif isinstance(payload, dict):
        meta = payload
        records = payload.get("results") or payload.get("calibrations") or []
    else:
        raise ValueError("Unsupported JSON payload for ring/stretch log.")

    xs = [float(v) for v in (meta.get("x_points_mm") or meta.get("x_points") or [])]
    ys = [float(v) for v in (meta.get("y_points_mm") or meta.get("y_points") or [])]
    reading.x_points_mm = xs
    reading.y_points_mm = ys

    fx_raw = meta.get("freq_x_grid_hz") or meta.get("freq_x_hz") or meta.get("freq_x")
    fy_raw = meta.get("freq_y_grid_hz") or meta.get("freq_y_hz") or meta.get("freq_y")
    if fx_raw:
        reading.freq_x_grid_hz = _reshape_grid(fx_raw, len(xs), len(ys))
        reading.center_freq_x_hz, reading.bed_spread_x_pct = _grid_stats(
            reading.freq_x_grid_hz
        )
        reading.sample_count += sum(len(r) for r in reading.freq_x_grid_hz)
    if fy_raw:
        reading.freq_y_grid_hz = _reshape_grid(fy_raw, len(xs), len(ys))
        reading.center_freq_y_hz, reading.bed_spread_y_pct = _grid_stats(
            reading.freq_y_grid_hz
        )
        reading.sample_count += sum(len(r) for r in reading.freq_y_grid_hz)

    if meta.get("nulling_stretch_ratio_x") is not None:
        reading.nulling_stretch_ratio_x = float(meta["nulling_stretch_ratio_x"])
    elif meta.get("stretch_ratio_x") is not None:
        reading.nulling_stretch_ratio_x = float(meta["stretch_ratio_x"])
    if meta.get("nulling_stretch_ratio_y") is not None:
        reading.nulling_stretch_ratio_y = float(meta["nulling_stretch_ratio_y"])
    elif meta.get("stretch_ratio_y") is not None:
        reading.nulling_stretch_ratio_y = float(meta["stretch_ratio_y"])

    if meta.get("damping_x_ratio") is not None:
        reading.damping_x_ratio = float(meta["damping_x_ratio"])
    if meta.get("damping_y_ratio") is not None:
        reading.damping_y_ratio = float(meta["damping_y_ratio"])

    if isinstance(records, list) and records:
        _ingest_ring_records(reading, records)

    if reading.sample_count == 0 and (
        reading.center_freq_x_hz is None and reading.center_freq_y_hz is None
    ):
        raise ValueError("No valid ring test or belt stretch entries found in JSON.")
    return reading


def _ingest_ring_records(
    reading: RingTestReading,
    records: list[dict[str, Any]],
) -> None:
    pts_by_axis: dict[str, dict[tuple[float, float], float]] = {"X": {}, "Y": {}}
    freqs_by_axis: dict[str, list[float]] = {"X": [], "Y": []}
    zetas_by_axis: dict[str, list[float]] = {"X": [], "Y": []}
    stretch_by_axis: dict[str, list[float]] = {"X": [], "Y": []}
    before_by_axis: dict[str, list[float]] = {"X": [], "Y": []}
    after_by_axis: dict[str, list[float]] = {"X": [], "Y": []}

    for rec in records:
        if not isinstance(rec, dict):
            continue
        ax = str(rec.get("axis", "X")).strip().upper()
        if ax not in ("X", "Y"):
            continue
        freq = rec.get("freq") or rec.get("freq_hz")
        if freq is not None:
            f_val = float(freq)
            freqs_by_axis[ax].append(f_val)
            reading.sample_count += 1
            pt = rec.get("point")
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                pts_by_axis[ax][(float(pt[0]), float(pt[1]))] = f_val
            start_f = rec.get("start_freq") or rec.get("start_freq_hz")
            if start_f is not None and float(start_f) > 0.0 and f_val > 0.0:
                stretch_by_axis[ax].append((float(start_f) / f_val) ** 2)
        zeta = rec.get("zeta") or rec.get("damping_ratio")
        if zeta is not None:
            zetas_by_axis[ax].append(float(zeta))
        if rec.get("start_um") is not None:
            before_by_axis[ax].append(float(rec["start_um"]))
        if rec.get("final_main_um") is not None:
            after_by_axis[ax].append(float(rec["final_main_um"]))
        elif rec.get("ring_um") is not None:
            after_by_axis[ax].append(float(rec["ring_um"]))

    # Reconstruct 2D bed grids from per-point records if not already populated
    all_xs = sorted({pt[0] for m in pts_by_axis.values() for pt in m})
    all_ys = sorted({pt[1] for m in pts_by_axis.values() for pt in m})
    if all_xs and all_ys and not reading.x_points_mm:
        reading.x_points_mm = all_xs
        reading.y_points_mm = all_ys

    for ax in ("X", "Y"):
        grid_attr = "freq_x_grid_hz" if ax == "X" else "freq_y_grid_hz"
        center_attr = "center_freq_x_hz" if ax == "X" else "center_freq_y_hz"
        spread_attr = "bed_spread_x_pct" if ax == "X" else "bed_spread_y_pct"
        stretch_attr = (
            "nulling_stretch_ratio_x" if ax == "X" else "nulling_stretch_ratio_y"
        )
        damp_attr = "damping_x_ratio" if ax == "X" else "damping_y_ratio"
        before_attr = "ringing_before_x_um" if ax == "X" else "ringing_before_y_um"
        after_attr = "ringing_after_x_um" if ax == "X" else "ringing_after_y_um"

        if pts_by_axis[ax] and all_xs and all_ys and not getattr(reading, grid_attr):
            grid = [
                [pts_by_axis[ax].get((x, y), 0.0) for x in all_xs] for y in all_ys
            ]
            setattr(reading, grid_attr, grid)
            c_hz, sp_pct = _grid_stats(grid)
            if getattr(reading, center_attr) is None:
                setattr(reading, center_attr, c_hz)
            if getattr(reading, spread_attr) is None:
                setattr(reading, spread_attr, sp_pct)
        elif freqs_by_axis[ax] and getattr(reading, center_attr) is None:
            vals = freqs_by_axis[ax]
            mean_f = float(np.mean(vals))
            setattr(reading, center_attr, mean_f)
            if len(vals) >= 2 and getattr(reading, spread_attr) is None:
                setattr(
                    reading,
                    spread_attr,
                    100.0 * (max(vals) - min(vals)) / (2.0 * mean_f),
                )

        if stretch_by_axis[ax] and getattr(reading, stretch_attr) is None:
            setattr(reading, stretch_attr, float(np.mean(stretch_by_axis[ax])))
        if zetas_by_axis[ax] and getattr(reading, damp_attr) is None:
            setattr(reading, damp_attr, float(np.mean(zetas_by_axis[ax])))
        if before_by_axis[ax] and getattr(reading, before_attr) is None:
            setattr(reading, before_attr, float(np.mean(before_by_axis[ax])))
        if after_by_axis[ax] and getattr(reading, after_attr) is None:
            setattr(reading, after_attr, float(np.mean(after_by_axis[ax])))


def _parse_ring_console_log(text: str) -> RingTestReading:
    reading = RingTestReading(source_format="console_log")
    ini_map = _parse_belt_map_ini_block(text)
    if ini_map:
        xs = ini_map.get("x_points", [])
        ys = ini_map.get("y_points", [])
        reading.x_points_mm = xs
        reading.y_points_mm = ys
        if "freq_x" in ini_map:
            reading.freq_x_grid_hz = _reshape_grid(ini_map["freq_x"], len(xs), len(ys))
            reading.center_freq_x_hz, reading.bed_spread_x_pct = _grid_stats(
                reading.freq_x_grid_hz
            )
            reading.sample_count += len(ini_map["freq_x"])
        if "freq_y" in ini_map:
            reading.freq_y_grid_hz = _reshape_grid(ini_map["freq_y"], len(xs), len(ys))
            reading.center_freq_y_hz, reading.bed_spread_y_pct = _grid_stats(
                reading.freq_y_grid_hz
            )
            reading.sample_count += len(ini_map["freq_y"])

    records: list[dict[str, Any]] = []
    active_corner_axis: str | None = None
    for line in text.splitlines():
        m_stretch = _STRETCH_LINE_RE.search(line)
        if m_stretch:
            rec: dict[str, Any] = {
                "axis": m_stretch.group(1).upper(),
                "freq": float(m_stretch.group(4)),
                "start_freq": float(m_stretch.group(5)),
                "zeta": float(m_stretch.group(6)),
                "start_um": float(m_stretch.group(7)),
                "final_main_um": float(m_stretch.group(8)),
            }
            if m_stretch.group(2) is not None and m_stretch.group(3) is not None:
                rec["point"] = [float(m_stretch.group(2)), float(m_stretch.group(3))]
            records.append(rec)
            continue

        m_hdr = _CORNER_HEADER_RE.search(line)
        if m_hdr:
            active_corner_axis = m_hdr.group(1).upper()
            continue

        m_ring = _CORNER_RING_RE.search(line)
        if m_ring and active_corner_axis is not None:
            records.append(
                {
                    "axis": active_corner_axis,
                    "ring_um": float(m_ring.group(3)),
                    "freq": float(m_ring.group(4)),
                    "zeta": float(m_ring.group(5)),
                }
            )
            continue

        m_noring = _CORNER_NORING_RE.search(line)
        if m_noring and active_corner_axis is not None:
            records.append(
                {
                    "axis": active_corner_axis,
                    "ring_um": float(m_noring.group(3)),
                }
            )

    if records:
        _ingest_ring_records(reading, records)

    if reading.sample_count == 0 and (
        reading.center_freq_x_hz is None and reading.center_freq_y_hz is None
    ):
        raise ValueError(
            "No CORNER_RING_TEST, BELT_STRETCH_CALIBRATE, or [belt_frequency_map] "
            "entries found in ring log."
        )
    return reading


# ---------------------------------------------------------------------------
# 3. TMC4671 Iq Logger CSV System-ID (Coulomb/Viscous Friction & Inertia)
# ---------------------------------------------------------------------------


def _derive_spec_kt_n_m_per_a(spec: PrinterSpec) -> float:
    """Derive peak FOC torque constant K_t (N*m / A_peak) from PrinterSpec."""
    stepper = spec.kinematics.xy_stepper
    return float(stepper.holding_torque_nm) / (float(stepper.rated_current_a) * _SQRT2)


def _motors_per_axis_for_spec(spec: PrinterSpec) -> int:
    if spec.architecture == "corexy":
        return 4 if spec.gantry.drive_mode == "awd" else 2
    return 1


def _estimate_moving_mass_kg(spec: PrinterSpec, axis: str) -> float:
    """Approximate linear moving mass (kg) along X or Y for rotor inertia separation."""
    toolhead_kg = float(spec.toolhead.total_mass_g) * 1e-3
    carriage_kg = float(spec.gantry.carriage_mass_g) * 1e-3
    if axis == "X":
        return toolhead_kg + 0.5 * carriage_kg
    # Y axis moves toolhead + X-beam + carriage assembly
    return toolhead_kg + carriage_kg + 0.35


def parse_tmc4671_iq_csv(
    csv_text: str,
    spec: PrinterSpec,
    *,
    kt_n_m_per_a: float | None = None,
) -> IqTraceReading:
    """Identify Coulomb friction, viscous damping, and effective rotor inertia from Iq CSV.

    Matches Kalico ``[tmc4671_iq_logger]`` CSV schema:
    ``t,x,y,vx,vy,iq_meas_ma,iq_ff_ma,iq_resid_ma,motor_id`` (optional ``ax,ay``).
    Internal regression runs in pure SI:
      ``tau_m(t) = bias + tau_c * sign(omega_m) + b_v * omega_m + J_tot * alpha_m``
    """
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        raise ValueError("TMC4671 Iq CSV has no header row.")

    by_motor: dict[str, list[dict[str, float]]] = {}
    total_rows = 0
    for row in reader:
        if not row or not row.get("t"):
            continue
        try:
            t_s = float(row["t"])
            vx_m_s = float(row["vx"]) * 1e-3
            vy_m_s = float(row["vy"]) * 1e-3
            iq_meas_a = float(row["iq_meas_ma"]) * 1e-3
            ax_m_s2 = float(row["ax"]) * 1e-3 if row.get("ax") not in (None, "") else math.nan
            ay_m_s2 = float(row["ay"]) * 1e-3 if row.get("ay") not in (None, "") else math.nan
        except (KeyError, TypeError, ValueError):
            continue
        if (not all(math.isfinite(x) for x in (t_s, vx_m_s, vy_m_s, iq_meas_a))
                or math.isinf(ax_m_s2) or math.isinf(ay_m_s2)):
            continue
        mid = str(row.get("motor_id") or "motor_0").strip()
        by_motor.setdefault(mid, []).append(
            {
                "t_s": t_s,
                "vx_m_s": vx_m_s,
                "vy_m_s": vy_m_s,
                "ax_m_s2": ax_m_s2,
                "ay_m_s2": ay_m_s2,
                "iq_a": iq_meas_a,
            }
        )
        total_rows += 1

    if total_rows < 8:
        raise ValueError("TMC4671 Iq CSV requires at least 8 valid telemetry rows.")

    belt = spec.gantry.belt
    rot_dist_m = float(belt.pulley_teeth) * float(belt.pitch_mm) * 1e-3
    r_pulley_m = rot_dist_m / _TWO_PI
    kt = float(kt_n_m_per_a) if kt_n_m_per_a is not None else _derive_spec_kt_n_m_per_a(spec)
    motors_per_axis = _motors_per_axis_for_spec(spec)
    if not math.isfinite(kt) or kt <= 0.0:
        raise ValueError("Motor torque constant must be finite and positive.")

    # Sort each motor trace and compute central-difference acceleration if not provided
    for mid, samples in by_motor.items():
        samples.sort(key=lambda s: s["t_s"])
        n = len(samples)
        for i in range(n):
            if math.isnan(samples[i]["ax_m_s2"]) or math.isnan(samples[i]["ay_m_s2"]):
                if i == 0 and n > 1:
                    dt = samples[1]["t_s"] - samples[0]["t_s"]
                    if dt > 1e-6:
                        samples[i]["ax_m_s2"] = (samples[1]["vx_m_s"] - samples[0]["vx_m_s"]) / dt
                        samples[i]["ay_m_s2"] = (samples[1]["vy_m_s"] - samples[0]["vy_m_s"]) / dt
                    else:
                        samples[i]["ax_m_s2"] = 0.0
                        samples[i]["ay_m_s2"] = 0.0
                elif i == n - 1 and n > 1:
                    dt = samples[i]["t_s"] - samples[i - 1]["t_s"]
                    if dt > 1e-6:
                        samples[i]["ax_m_s2"] = (samples[i]["vx_m_s"] - samples[i - 1]["vx_m_s"]) / dt
                        samples[i]["ay_m_s2"] = (samples[i]["vy_m_s"] - samples[i - 1]["vy_m_s"]) / dt
                    else:
                        samples[i]["ax_m_s2"] = 0.0
                        samples[i]["ay_m_s2"] = 0.0
                elif 0 < i < n - 1:
                    dt = samples[i + 1]["t_s"] - samples[i - 1]["t_s"]
                    if dt > 1e-6:
                        samples[i]["ax_m_s2"] = (samples[i + 1]["vx_m_s"] - samples[i - 1]["vx_m_s"]) / dt
                        samples[i]["ay_m_s2"] = (samples[i + 1]["vy_m_s"] - samples[i - 1]["vy_m_s"]) / dt
                    else:
                        samples[i]["ax_m_s2"] = 0.0
                        samples[i]["ay_m_s2"] = 0.0

    def mean_or_none(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    axes_out: dict[str, IqAxisFit] = {}
    for axis in ("X", "Y"):
        tau_c_list: list[float] = []
        bv_list: list[float] = []
        j_tot_list: list[float] = []
        rotor_list: list[float] = []
        issues: list[str] = []
        moving_mass_kg = _estimate_moving_mass_kg(spec, axis)
        reflected_load_j = moving_mass_kg * r_pulley_m**2 / motors_per_axis
        r2_list: list[float] = []
        ax_samples = 0

        for mid, samples in by_motor.items():
            design_rows: list[list[float]] = []
            tau_vals: list[float] = []
            for s in samples:
                v_main = s["vx_m_s"] if axis == "X" else s["vy_m_s"]
                v_cross = s["vy_m_s"] if axis == "X" else s["vx_m_s"]
                a_main = s["ax_m_s2"] if axis == "X" else s["ay_m_s2"]
                a_cross = s["ay_m_s2"] if axis == "X" else s["ax_m_s2"]

                if abs(v_main) < 0.01 and abs(a_main) < 0.25:
                    continue
                if abs(v_cross) > 0.20 * max(abs(v_main), 0.02):
                    continue
                if abs(a_cross) > 0.25 * max(abs(a_main), 1.0):
                    continue

                omega = v_main / r_pulley_m
                alpha = a_main / r_pulley_m
                sgn = 1.0 if omega > 1e-3 else (-1.0 if omega < -1e-3 else 0.0)
                design_rows.append([1.0, sgn, omega, alpha])
                tau_vals.append(kt * s["iq_a"])

            if not design_rows:
                continue
            ax_samples += len(design_rows)
            design = np.asarray(design_rows, dtype=float)
            torque = np.asarray(tau_vals, dtype=float)
            speed = design[:, 2] * r_pulley_m
            accel = design[:, 3] * r_pulley_m
            # Both directions separate bias from Coulomb friction. Speed
            # variation separates viscous drag, and acceleration isolates J.
            if min(np.sum(speed > 0.01), np.sum(speed < -0.01)) < 3:
                issues.append(f"{mid}: need both travel directions")
                continue
            if np.ptp(abs(speed)) < 0.01 or np.ptp(accel) < 0.25:
                issues.append(f"{mid}: insufficient speed or acceleration variation")
                continue
            # Normalize the columns before testing conditioning. The units of
            # alpha and omega must not set the rank tolerance.
            scales = np.linalg.norm(design, axis=0)
            normalized = design / scales
            coeff, _, rank, singular = np.linalg.lstsq(normalized, torque, rcond=None)
            if rank != 4 or singular[0] > 1000.0 * singular[-1]:
                issues.append(f"{mid}: rank deficient or ill-conditioned excitation")
                continue
            residual = torque - normalized @ coeff
            ss_res = float(residual @ residual)
            ss_tot = float(np.sum((torque - np.mean(torque)) ** 2))
            r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 0.0
            r2_list.append(r2)
            if r2 < 0.80:
                issues.append(f"{mid}: weak fit (R²={r2:.3f})")
                continue
            # Guard each inferred term separately. Require its magnitude to
            # exceed three OLS standard errors, including after subtracting
            # the reflected moving mass. CoreXY B reverses all signs on Y.
            covariance = np.linalg.inv(normalized.T @ normalized) * (ss_res / (len(torque) - rank))
            margin = 3.0 * np.sqrt(np.maximum(0.0, np.diag(covariance))) / scales
            beta = coeff / scales
            direction = 1.0 if beta[3] >= 0 else -1.0
            for index, target, label in (
                (1, tau_c_list, "Coulomb friction"),
                (2, bv_list, "viscous drag"),
                (3, j_tot_list, "total inertia"),
            ):
                value = float(direction * beta[index])
                if value > margin[index]:
                    target.append(value)
                else:
                    issues.append(f"{mid}: unresolved {label}")
            rotor = abs(float(beta[3])) - reflected_load_j
            if rotor > margin[3]:
                rotor_list.append(rotor)
            else:
                issues.append(f"{mid}: unresolved rotor inertia after load subtraction")

        if not ax_samples:
            continue

        tau_c = mean_or_none(tau_c_list)
        bv = mean_or_none(bv_list)
        j_tot = mean_or_none(j_tot_list)
        force_per_torque = motors_per_axis / r_pulley_m
        mass_per_inertia = force_per_torque / r_pulley_m
        axes_out[axis] = IqAxisFit(
            axis=axis,
            sample_count=ax_samples,
            coulomb_current_ma=tau_c / kt * 1e3 if tau_c is not None else None,
            coulomb_torque_n_m=tau_c,
            coulomb_friction_n=tau_c * force_per_torque if tau_c is not None else None,
            viscous_torque_n_m_s_per_rad=bv,
            viscous_damping_n_s_per_m=bv * mass_per_inertia if bv is not None else None,
            effective_axis_mass_kg=j_tot * mass_per_inertia if j_tot is not None else None,
            effective_rotor_inertia_kg_m2=mean_or_none(rotor_list),
            ff_accel_ma_per_m_s2=j_tot * 1e3 / (r_pulley_m * kt) if j_tot is not None else None,
            r_squared_ratio=mean_or_none(r2_list) or 0.0,
            insufficient_evidence=issues,
        )

    if not axes_out:
        raise ValueError(
            "TMC4671 Iq CSV had no isolated X or Y motion segments suitable for fitting."
        )

    def axis_mean(key: str) -> float | None:
        return mean_or_none([value for a in axes_out.values() if (value := getattr(a, key)) is not None])

    return IqTraceReading(
        sample_count=total_rows,
        motor_ids=sorted(by_motor.keys()),
        kt_n_m_per_a=kt,
        pulley_radius_mm=r_pulley_m * 1e3,
        motors_per_axis=motors_per_axis,
        axes=axes_out,
        mean_coulomb_friction_n=axis_mean("coulomb_friction_n"),
        mean_coulomb_torque_n_m=axis_mean("coulomb_torque_n_m"),
        mean_coulomb_current_ma=axis_mean("coulomb_current_ma"),
        mean_viscous_damping_n_s_per_m=axis_mean("viscous_damping_n_s_per_m"),
        effective_rotor_inertia_kg_m2=axis_mean("effective_rotor_inertia_kg_m2"),
        recommended_ff_accel_ma_per_m_s2=axis_mean("ff_accel_ma_per_m_s2"),
    )


# ---------------------------------------------------------------------------
# 4. PrintSim Spec Calibration & Kalico Config / Report Generation
# ---------------------------------------------------------------------------


def _sim_axis_metrics(report: Any) -> dict[str, tuple[float, float]]:
    """Extract (peak_freq_hz, damping_ratio) for X and Y from a SimulationReport."""
    modal = report.modal_fea
    fx = (
        float(modal.shaper_graph_x.peak_freq_hz)
        if modal.shaper_graph_x is not None
        else float(modal.fundamental_freq_hz)
    )
    fy = (
        float(modal.shaper_graph_y.peak_freq_hz)
        if modal.shaper_graph_y is not None
        else float(modal.fundamental_freq_hz)
    )
    zx = (
        float(modal.structural_damping_x_ratio)
        if modal.structural_damping_x_ratio > 0.0
        else float(modal.frame_damping_ratio)
    )
    zy = (
        float(modal.structural_damping_y_ratio)
        if modal.structural_damping_y_ratio > 0.0
        else float(modal.frame_damping_ratio)
    )
    return {"X": (fx, zx), "Y": (fy, zy)}


def _modal_peak_freqs_fast(spec: PrinterSpec) -> dict[str, float]:
    """Fast modal solve returning X and Y peak frequencies (Hz) for 1D parameter fitting."""
    asm = build_assembly(spec, panel_mesh_n=2)
    modal = solve_modal_fea(asm, include_adxl_diagnostic=False, part_fields=False)
    fx = (
        float(modal.shaper_graph_x.peak_freq_hz)
        if modal.shaper_graph_x is not None
        else float(modal.fundamental_freq_hz)
    )
    fy = (
        float(modal.shaper_graph_y.peak_freq_hz)
        if modal.shaper_graph_y is not None
        else float(modal.fundamental_freq_hz)
    )
    return {"X": fx, "Y": fy}


def _update_spec_belt_ea(spec: PrinterSpec, ea_n: float) -> PrinterSpec:
    belt_ov = spec.model_overrides.belt.model_copy(update={"stiffness_ea_n": float(ea_n)})
    ov = spec.model_overrides.model_copy(update={"belt": belt_ov})
    return spec.model_copy(update={"model_overrides": ov})


def _update_spec_pretension(spec: PrinterSpec, tension_n: float) -> PrinterSpec:
    belt = spec.gantry.belt.model_copy(update={"pretension_n": float(tension_n)})
    gantry = spec.gantry.model_copy(update={"belt": belt})
    return spec.model_copy(update={"gantry": gantry})


def _freq_loss(sim_freqs: dict[str, float], target_freqs: dict[str, float]) -> float:
    errs = [
        ((sim_freqs[ax] - f_t) / max(f_t, 1.0)) ** 2
        for ax, f_t in target_freqs.items()
    ]
    return float(np.mean(errs))


def _fit_belt_stiffness_and_tension(
    spec: PrinterSpec,
    baseline_freqs: dict[str, float],
    target_freqs: dict[str, float],
    changes: list[SpecOverrideChange],
) -> PrinterSpec:
    """Fit ``model_overrides.belt.stiffness_ea_n`` (and pretension if needed) to target freqs."""
    if not target_freqs:
        return spec

    ratios = [
        target_freqs[ax] / max(baseline_freqs[ax], 1.0) for ax in target_freqs
    ]
    geom_ratio = float(math.exp(sum(math.log(max(r, 0.1)) for r in ratios) / len(ratios)))
    if abs(geom_ratio - 1.0) < 0.005:
        return spec

    belt_info = resolve_belt(spec, "X")
    base_ea_n = float(belt_info["stiffness_ea_n"])
    ea_lo = max(1000.0, 0.25 * base_ea_n)
    ea_hi = min(2.0e6, 3.5 * base_ea_n)

    # Golden-section search on log(EA) (6 iterations -> ~5% bracket width, fast)
    best_ea = max(ea_lo, min(ea_hi, base_ea_n * (geom_ratio**2)))
    best_spec = _update_spec_belt_ea(spec, best_ea)
    best_loss = _freq_loss(_modal_peak_freqs_fast(best_spec), target_freqs)
    base_loss = _freq_loss(baseline_freqs, target_freqs)

    log_lo = math.log(max(ea_lo, best_ea * 0.55))
    log_hi = math.log(min(ea_hi, best_ea * 1.80))
    if log_hi > log_lo + 1e-4:
        phi = 0.6180339887498949
        a, b = log_lo, log_hi
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc = _freq_loss(_modal_peak_freqs_fast(_update_spec_belt_ea(spec, math.exp(c))), target_freqs)
        fd = _freq_loss(_modal_peak_freqs_fast(_update_spec_belt_ea(spec, math.exp(d))), target_freqs)
        for _ in range(4):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = _freq_loss(_modal_peak_freqs_fast(_update_spec_belt_ea(spec, math.exp(c))), target_freqs)
            else:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = _freq_loss(_modal_peak_freqs_fast(_update_spec_belt_ea(spec, math.exp(d))), target_freqs)
        cand_ea = math.exp(0.5 * (a + b))
        cand_spec = _update_spec_belt_ea(spec, cand_ea)
        cand_loss = _freq_loss(_modal_peak_freqs_fast(cand_spec), target_freqs)
        if cand_loss < best_loss:
            best_ea, best_spec, best_loss = cand_ea, cand_spec, cand_loss

    working_spec = spec
    if best_loss < base_loss * 0.95:
        working_spec = best_spec
        changes.append(
            SpecOverrideChange(
                field="model_overrides.belt.stiffness_ea_n",
                label="Belt Axial Stiffness (EA)",
                before_value=round(base_ea_n, 1),
                after_value=round(best_ea, 1),
                unit="N",
                reason=(
                    f"Scaled belt EA ({best_ea / base_ea_n:.2f}x) to align simulated "
                    f"primary resonance with measured Kalico peak frequency"
                ),
            )
        )

    # If residual frequency error still exceeds 6%, also nudge belt pretension_n
    if math.sqrt(best_loss) > 0.06:
        orig_t = float(working_spec.gantry.belt.pretension_n)
        max_t = min(float(working_spec.gantry.belt.max_working_tension_n) * 0.92, 200.0)
        cur_freqs = _modal_peak_freqs_fast(working_spec)
        rem_ratio = float(
            np.mean([target_freqs[ax] / max(cur_freqs[ax], 1.0) for ax in target_freqs])
        )
        cand_t = max(8.0, min(max_t, orig_t * (rem_ratio**1.5)))
        if abs(cand_t - orig_t) >= 1.0:
            cand_spec = _update_spec_pretension(working_spec, cand_t)
            cand_loss = _freq_loss(_modal_peak_freqs_fast(cand_spec), target_freqs)
            if cand_loss < best_loss * 0.95:
                working_spec = cand_spec
                changes.append(
                    SpecOverrideChange(
                        field="gantry.belt.pretension_n",
                        label="Belt Pretension",
                        before_value=round(orig_t, 1),
                        after_value=round(cand_t, 1),
                        unit="N",
                        reason="Adjusted belt pretension to reduce residual resonance frequency error",
                    )
                )

    return working_spec


def _has_uncompensated_foc(spec: PrinterSpec) -> bool:
    # Kalico's example-awd-ouroboros.cfg excludes flatness and arc
    # pre-expansion on zero-I FOC unless host-table FF is active.
    kin = spec.kinematics
    return (kin.drive_type == "foc_servo" and not kin.servo_vel_integrator
            and kin.foc_ff_source != "host_table")


def _build_kalico_cfg_snippet(
    spec: PrinterSpec,
    *,
    fx_hz: float | None,
    fy_hz: float | None,
    zx: float | None,
    zy: float | None,
    sec_x: SecondaryModeReading | None,
    sec_y: SecondaryModeReading | None,
    ring_test: RingTestReading | None,
    iq_trace: IqTraceReading | None,
) -> str:
    """Render ready-to-paste Kalico [input_shaper], [belt_frequency_map], [tmc4671_sync] snippet."""
    lines: list[str] = [
        f"# PrintSim -> Kalico calibrated override snippet for {' '.join(spec.name.splitlines())}",
        "# Review values before saving to printer.cfg.",
        "",
    ]

    # Choose smoother per axis based on bed spread and secondary rocking mode
    def _pick_shaper(spread_pct: float | None, sec: SecondaryModeReading | None, has_map: bool) -> str:
        if _has_uncompensated_foc(spec):
            return "smooth_mzv"
        if sec is not None and sec.found and (sec.share_ratio or 0.0) >= 0.15:
            return "smooth_flatness_ei"
        if has_map:
            return "smooth_flatness"
        if spread_pct is not None and spread_pct > 12.0:
            return "smooth_flatness_ei"
        if spread_pct is not None and spread_pct > 5.0:
            return "smooth_flatness_zvd"
        return "smooth_flatness"

    has_map = bool(
        ring_test is not None
        and ring_test.x_points_mm
        and ring_test.y_points_mm
        and (ring_test.freq_x_grid_hz or ring_test.freq_y_grid_hz)
    )
    shaper_x = _pick_shaper(
        ring_test.bed_spread_x_pct if ring_test else None, sec_x, has_map
    )
    shaper_y = _pick_shaper(
        ring_test.bed_spread_y_pct if ring_test else None, sec_y, has_map
    )

    lines.append("[input_shaper]")
    if fx_hz is not None:
        lines.append(f"shaper_type_x: {shaper_x}")
        lines.append(f"smoother_freq_x: {fx_hz:.2f}")
        lines.append(f"damping_ratio_x: {(zx if zx is not None else 0.05):.4f}")
    if fy_hz is not None:
        lines.append(f"shaper_type_y: {shaper_y}")
        lines.append(f"smoother_freq_y: {fy_hz:.2f}")
        lines.append(f"damping_ratio_y: {(zy if zy is not None else 0.05):.4f}")
    lines.append("")

    # [belt_frequency_map]
    if has_map and ring_test is not None:
        lines.append("[belt_frequency_map]")
        lines.append(
            "x_points: " + ", ".join(f"{v:.1f}" for v in ring_test.x_points_mm)
        )
        lines.append(
            "y_points: " + ", ".join(f"{v:.1f}" for v in ring_test.y_points_mm)
        )
        if ring_test.freq_x_grid_hz:
            rows_txt = [
                ", ".join(f"{v:.1f}" for v in row)
                for row in ring_test.freq_x_grid_hz
            ]
            lines.append("freq_x: " + ",\n        ".join(rows_txt))
        if ring_test.freq_y_grid_hz:
            rows_txt = [
                ", ".join(f"{v:.1f}" for v in row)
                for row in ring_test.freq_y_grid_hz
            ]
            lines.append("freq_y: " + ",\n        ".join(rows_txt))
        lines.append(
            f"residual_spread: {spec.kinematics.belt_freq_map_residual_spread_pct / 100.0:.3f}"
        )
        lines.append("")
    else:
        lines.append("# [belt_frequency_map]  # Run BELT_STRETCH_CALIBRATE MAP=1 to populate grid")
        lines.append(f"# x_points: 30.0, {spec.kinematics.build_volume_mm[0] * 0.5:.1f}, {spec.kinematics.build_volume_mm[0] - 30.0:.1f}")
        lines.append(f"# y_points: 30.0, {spec.kinematics.build_volume_mm[1] * 0.5:.1f}, {spec.kinematics.build_volume_mm[1] - 30.0:.1f}")
        lines.append("")

    # [tmc4671_sync] recommendations
    sync_mode = (
        spec.kinematics.awd_sync_mode
        if spec.kinematics.awd_sync_mode != "none"
        else ("position_equalizer" if spec.gantry.drive_mode == "awd" else "feedforward")
    )
    lines.append("[tmc4671_sync stepper_x]")
    lines.append(f"sync_mode: {sync_mode}")
    lines.append("ff_velocity_gain: 0.90")
    if iq_trace is not None and iq_trace.recommended_ff_accel_ma_per_m_s2 is not None:
        lines.append(
            f"ff_accel_ma_per_m_s2: {iq_trace.recommended_ff_accel_ma_per_m_s2:.2f}"
        )
    else:
        lines.append("# Insufficient evidence for acceleration feedforward. Supply an excited Iq trace.")
    if iq_trace is not None and iq_trace.mean_coulomb_friction_n is not None:
        lines.append(
            f"# Measured Coulomb rail friction: {iq_trace.mean_coulomb_friction_n:.2f} N "
            f"({iq_trace.mean_coulomb_current_ma:.1f} mA/motor)"
        )
        lines.append(f"# rail_friction_ff_n: {iq_trace.mean_coulomb_friction_n:.2f}")
    if fx_hz is not None:
        lines.append(f"ff_pin_rotor_freq_hz: {fx_hz:.2f}")
        lines.append(f"ff_pin_rotor_damping_ratio: {(zx if zx is not None else 0.05):.4f}")
    if fy_hz is not None:
        lines.append("")
        lines.append("[tmc4671_sync stepper_y]")
        lines.append(f"sync_mode: {sync_mode}")
        lines.append("ff_velocity_gain: 0.90")
        if iq_trace is not None and iq_trace.recommended_ff_accel_ma_per_m_s2 is not None:
            lines.append(
                f"ff_accel_ma_per_m_s2: {iq_trace.recommended_ff_accel_ma_per_m_s2:.2f}"
            )
        lines.append(f"ff_pin_rotor_freq_hz: {fy_hz:.2f}")
        lines.append(f"ff_pin_rotor_damping_ratio: {(zy if zy is not None else 0.05):.4f}")

    return "\n".join(lines).strip() + "\n"


def _build_markdown_report(
    printer_name: str,
    architecture: str,
    axis_comparisons: dict[str, AxisFitComparison],
    changes: list[SpecOverrideChange],
    compliance_notes: list[str],
    ring_test: RingTestReading | None,
    iq_trace: IqTraceReading | None,
    baseline_err: float | None,
    calibrated_err: float | None,
    kalico_cfg_snippet: str,
) -> str:
    lines: list[str] = [
        f"# PrintSim Digital Twin Calibration Report — {printer_name}",
        "",
        f"- **Architecture:** `{architecture}`",
    ]
    if baseline_err is not None and calibrated_err is not None:
        lines.append(
            f"- **Mean |Frequency Error|:** `{baseline_err:.2f}%` -> **`{calibrated_err:.2f}%`**"
        )
    lines.append("")

    lines.append("## 1. Axis Resonance & Damping Fit")
    lines.append("")
    lines.append(
        "| Axis | Measured (`_hz`) | Baseline Sim (`_hz`) | Calibrated Sim (`_hz`) | "
        "Before Err (`_pct`) | After Err (`_pct`) | Meas Damping | Cal Sim Damping | Secondary Mode (`_hz`, share) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    for ax, cmp in axis_comparisons.items():
        m_f = f"{cmp.measured_freq_hz:.2f}" if cmp.measured_freq_hz is not None else "—"
        b_e = f"{cmp.baseline_error_pct:+.2f}%" if cmp.baseline_error_pct is not None else "—"
        a_e = f"{cmp.calibrated_error_pct:+.2f}%" if cmp.calibrated_error_pct is not None else "—"
        m_z = (
            f"{cmp.measured_damping_ratio:.4f}"
            if cmp.measured_damping_ratio is not None
            else "—"
        )
        sec_str = (
            f"{cmp.secondary_mode_freq_hz:.1f} Hz ({cmp.secondary_mode_share_ratio:.2f})"
            if cmp.secondary_mode_freq_hz is not None
            and cmp.secondary_mode_share_ratio is not None
            else "None"
        )
        lines.append(
            f"| {ax} | {m_f} | {cmp.baseline_sim_freq_hz:.2f} | "
            f"{cmp.calibrated_sim_freq_hz:.2f} | {b_e} | {a_e} | {m_z} | "
            f"{cmp.calibrated_sim_damping_ratio:.4f} | {sec_str} |"
        )
    lines.append("")

    if ring_test is not None:
        lines.append("## 2. Bed Grid & Belt Stretch Telemetry (`CORNER_RING_TEST` / `BELT_STRETCH_CALIBRATE`)")
        lines.append("")
        if ring_test.center_freq_x_hz is not None:
            lines.append(f"- **X Center Frequency:** `{ring_test.center_freq_x_hz:.2f}` Hz (`bed_spread_x_pct`: `{ring_test.bed_spread_x_pct or 0.0:.2f}%`)")
        if ring_test.center_freq_y_hz is not None:
            lines.append(f"- **Y Center Frequency:** `{ring_test.center_freq_y_hz:.2f}` Hz (`bed_spread_y_pct`: `{ring_test.bed_spread_y_pct or 0.0:.2f}%`)")
        if ring_test.nulling_stretch_ratio_x is not None:
            lines.append(f"- **X Nulling Stretch Ratio:** `{ring_test.nulling_stretch_ratio_x:.4f}`")
        if ring_test.nulling_stretch_ratio_y is not None:
            lines.append(f"- **Y Nulling Stretch Ratio:** `{ring_test.nulling_stretch_ratio_y:.4f}`")
        if ring_test.ringing_before_x_um is not None or ring_test.ringing_after_x_um is not None:
            lines.append(
                f"- **X Ringing (`_um`):** `{ring_test.ringing_before_x_um or 0.0:.1f} um` -> `{ring_test.ringing_after_x_um or 0.0:.1f} um`"
            )
        if ring_test.ringing_before_y_um is not None or ring_test.ringing_after_y_um is not None:
            lines.append(
                f"- **Y Ringing (`_um`):** `{ring_test.ringing_before_y_um or 0.0:.1f} um` -> `{ring_test.ringing_after_y_um or 0.0:.1f} um`"
            )
        lines.append("")

    if iq_trace is not None:
        lines.append("## 3. Motor Friction & Rotor Inertia System-ID (`tmc4671_iq_logger`)")
        lines.append("")
        lines.append(
            "| Axis | Coulomb (`_ma`) | Coulomb Torque (`_n_m`) | Coulomb Force (`_n`) | "
            "Viscous (`_n_s_per_m`) | Eff. Rotor Inertia (`_kg_m2`) | FF Accel (`_ma_per_m_s2`) | R² |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for ax, fit in iq_trace.axes.items():
            fields = [
                (fit.coulomb_current_ma, ".2f"), (fit.coulomb_torque_n_m, ".5f"),
                (fit.coulomb_friction_n, ".3f"), (fit.viscous_damping_n_s_per_m, ".4f"),
                (fit.effective_rotor_inertia_kg_m2, ".3e"), (fit.ff_accel_ma_per_m_s2, ".2f"),
                (fit.r_squared_ratio, ".3f"),
            ]
            cells = [format(v, fmt) if v is not None else "—" for v, fmt in fields]
            lines.append(f"| {ax} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## 4. Calibrated PrintSim Spec Overrides")
    lines.append("")
    if changes:
        lines.append("| Field | Parameter | Before | After | Unit | Reason |")
        lines.append("| :--- | :--- | ---: | ---: | :--- | :--- |")
        for chg in changes:
            lines.append(
                f"| `{chg.field}` | {chg.label} | `{chg.before_value}` | "
                f"`{chg.after_value}` | {chg.unit} | {chg.reason} |"
            )
    else:
        lines.append("No spec overrides were required (baseline matched measured telemetry).")
    lines.append("")

    if compliance_notes:
        lines.append("## 5. Gantry & Toolhead Mount Compliance Notes")
        lines.append("")
        for note in compliance_notes:
            lines.append(f"- {note}")
        lines.append("")

    lines.append("## 6. Ready-to-Paste Kalico Override Snippet")
    lines.append("")
    lines.append("```ini")
    lines.append(kalico_cfg_snippet.rstrip())
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def calibrate_printer_from_kalico(
    spec: PrinterSpec,
    *,
    res_x_csv: str | None = None,
    res_y_csv: str | None = None,
    ring_log_text: str | None = None,
    iq_csv_text: str | None = None,
    kt_n_m_per_a: float | None = None,
) -> KalicoCalibrationReport:
    """Calibrate a PrintSim ``PrinterSpec`` against real Kalico telemetry outputs."""
    if not any((res_x_csv, res_y_csv, ring_log_text, iq_csv_text)):
        raise ValueError(
            "Provide at least one Kalico telemetry source "
            "(res_x_csv, res_y_csv, ring_log_text, or iq_csv_text)."
        )

    res_x = parse_kalico_resonance_csv(res_x_csv, "X") if res_x_csv else None
    res_y = parse_kalico_resonance_csv(res_y_csv, "Y") if res_y_csv else None
    ring_test = parse_kalico_ring_log(ring_log_text) if ring_log_text else None
    iq_trace = (
        parse_tmc4671_iq_csv(iq_csv_text, spec, kt_n_m_per_a=kt_n_m_per_a)
        if iq_csv_text
        else None
    )

    baseline_report = evaluate_printer(
        spec, include_advanced_analysis=False, part_fields=False
    )
    baseline_metrics = _sim_axis_metrics(baseline_report)
    baseline_freqs = {ax: baseline_metrics[ax][0] for ax in ("X", "Y")}
    baseline_damping = {ax: baseline_metrics[ax][1] for ax in ("X", "Y")}

    # Resolve target frequencies & damping (prefer resonance CSV, fall back to ring log)
    target_freqs: dict[str, float] = {}
    target_damping: dict[str, float] = {}
    if res_x is not None:
        target_freqs["X"] = res_x.peak_freq_hz
        target_damping["X"] = res_x.damping_ratio
    elif ring_test is not None and ring_test.center_freq_x_hz is not None:
        target_freqs["X"] = ring_test.center_freq_x_hz
        if ring_test.damping_x_ratio is not None:
            target_damping["X"] = ring_test.damping_x_ratio

    if res_y is not None:
        target_freqs["Y"] = res_y.peak_freq_hz
        target_damping["Y"] = res_y.damping_ratio
    elif ring_test is not None and ring_test.center_freq_y_hz is not None:
        target_freqs["Y"] = ring_test.center_freq_y_hz
        if ring_test.damping_y_ratio is not None:
            target_damping["Y"] = ring_test.damping_y_ratio

    changes: list[SpecOverrideChange] = []
    compliance_notes: list[str] = []
    cal_spec = spec.model_copy(deep=True)

    # 1. Fit belt stiffness / tension scaling
    cal_spec = _fit_belt_stiffness_and_tension(
        cal_spec, baseline_freqs, target_freqs, changes
    )

    # 2. Fit modal damping delta via gantry_bracket (and corner_joint overflow)
    if target_damping:
        meas_zeta = float(np.mean(list(target_damping.values())))
        sim_zeta = float(
            np.mean([baseline_damping[ax] for ax in target_damping])
        )
        delta_zeta = meas_zeta - sim_zeta
        if abs(delta_zeta) >= 0.002:
            cat_bkt = float(gantry_bracket_catalog_damping_delta(cal_spec))
            prev_bkt = (
                cal_spec.model_overrides.gantry_bracket.damping_delta
                if cal_spec.model_overrides.gantry_bracket.damping_delta is not None
                else cat_bkt
            )
            new_bkt = max(-0.03, min(0.05, prev_bkt + delta_zeta))
            applied = new_bkt - prev_bkt
            if abs(applied) >= 0.001:
                bkt_ov = cal_spec.model_overrides.gantry_bracket.model_copy(
                    update={"damping_delta": round(new_bkt, 4)}
                )
                ov = cal_spec.model_overrides.model_copy(
                    update={"gantry_bracket": bkt_ov}
                )
                cal_spec = cal_spec.model_copy(update={"model_overrides": ov})
                changes.append(
                    SpecOverrideChange(
                        field="model_overrides.gantry_bracket.damping_delta",
                        label="Modal Damping Delta (Gantry Bracket)",
                        before_value=round(prev_bkt, 4),
                        after_value=round(new_bkt, 4),
                        unit="ratio",
                        reason=(
                            f"Matched measured half-power damping ({meas_zeta:.4f}) "
                            f"vs baseline ({sim_zeta:.4f})"
                        ),
                    )
                )
            rem = delta_zeta - applied
            if rem > 0.002:
                base_cj = float(resolve_corner_joint(cal_spec).get("damping_delta", 0.0))
                new_cj = max(0.0, min(0.05, base_cj + rem))
                if abs(new_cj - base_cj) >= 0.001:
                    cj_ov = cal_spec.model_overrides.corner_joint.model_copy(
                        update={"damping_delta": round(new_cj, 4)}
                    )
                    ov = cal_spec.model_overrides.model_copy(
                        update={"corner_joint": cj_ov}
                    )
                    cal_spec = cal_spec.model_copy(update={"model_overrides": ov})
                    changes.append(
                        SpecOverrideChange(
                            field="model_overrides.corner_joint.damping_delta",
                            label="Modal Damping Delta (Corner Joint)",
                            before_value=round(base_cj, 4),
                            after_value=round(new_cj, 4),
                            unit="ratio",
                            reason="Applied remaining positive damping delta beyond gantry bracket bound",
                        )
                    )

    # 3. Apply bed-grid belt frequency map spread from ring log
    if ring_test is not None:
        spreads = [
            s
            for s in (ring_test.bed_spread_x_pct, ring_test.bed_spread_y_pct)
            if s is not None
        ]
        if spreads:
            max_spread = max(0.5, min(50.0, float(max(spreads))))
            prev_spread = float(cal_spec.kinematics.belt_freq_bed_spread_pct)
            prev_map = bool(cal_spec.kinematics.belt_freq_map)
            kin_upd: dict[str, Any] = {"belt_freq_bed_spread_pct": round(max_spread, 2)}
            if ring_test.freq_x_grid_hz or ring_test.freq_y_grid_hz:
                kin_upd["belt_freq_map"] = True
            cal_spec = cal_spec.model_copy(
                update={"kinematics": cal_spec.kinematics.model_copy(update=kin_upd)}
            )
            if abs(max_spread - prev_spread) >= 0.2:
                changes.append(
                    SpecOverrideChange(
                        field="kinematics.belt_freq_bed_spread_pct",
                        label="Unmapped Bed Belt-Frequency Spread",
                        before_value=round(prev_spread, 2),
                        after_value=round(max_spread, 2),
                        unit="%",
                        reason="Measured from Kalico bed-grid belt frequency map",
                    )
                )
            if kin_upd.get("belt_freq_map") and not prev_map:
                changes.append(
                    SpecOverrideChange(
                        field="kinematics.belt_freq_map",
                        label="Kalico Belt Frequency Map Active",
                        before_value=False,
                        after_value=True,
                        unit="bool",
                        reason="Enabled because bed-grid frequencies were measured",
                    )
                )

    # 4. Apply motor/rail friction and effective rotor inertia from Iq log
    if iq_trace is not None:
        for axis, fit in iq_trace.axes.items():
            if fit.insufficient_evidence:
                compliance_notes.append(
                    f"{axis} Iq has insufficient evidence for some parameters. "
                    + ". ".join(fit.insufficient_evidence)
                )
    if iq_trace is not None and iq_trace.mean_coulomb_friction_n is not None:
        nominal_rail_drag_n = 1.5
        new_drag_mult = max(0.1, min(5.0, iq_trace.mean_coulomb_friction_n / nominal_rail_drag_n))
        prev_drag = cal_spec.model_overrides.rail_quality.drag_mult
        if prev_drag is None or abs(new_drag_mult - prev_drag) >= 0.05:
            rq_ov = cal_spec.model_overrides.rail_quality.model_copy(
                update={"drag_mult": round(new_drag_mult, 3)}
            )
            ov = cal_spec.model_overrides.model_copy(update={"rail_quality": rq_ov})
            cal_spec = cal_spec.model_copy(update={"model_overrides": ov})
            changes.append(
                SpecOverrideChange(
                    field="model_overrides.rail_quality.drag_mult",
                    label="Linear Rail Drag Multiplier",
                    before_value=round(prev_drag, 3) if prev_drag is not None else 1.0,
                    after_value=round(new_drag_mult, 3),
                    unit="x",
                    reason=(
                        f"Scaled from measured Coulomb friction "
                        f"({iq_trace.mean_coulomb_friction_n:.2f} N vs {nominal_rail_drag_n:.1f} N nominal)"
                    ),
                )
            )
        if iq_trace.mean_coulomb_friction_n > 6.0:
            bind_n = min(25.0, round(iq_trace.mean_coulomb_friction_n - 3.0, 2))
            prev_bind = float(cal_spec.issues.binding_rail_n)
            cal_spec = cal_spec.model_copy(
                update={"issues": cal_spec.issues.model_copy(update={"binding_rail_n": bind_n})}
            )
            changes.append(
                SpecOverrideChange(
                    field="issues.binding_rail_n",
                    label="Binding Rail Excess Drag",
                    before_value=round(prev_bind, 2),
                    after_value=bind_n,
                    unit="N",
                    reason="High Coulomb drag (> 6 N) detected in TMC4671 Iq trace",
                )
            )
            compliance_notes.append(
                f"Elevated rail Coulomb friction ({iq_trace.mean_coulomb_friction_n:.2f} N) "
                "detected in Iq trace; inspect rail parallelism, carriage preload, and lubrication."
            )

    if iq_trace is not None:
        if iq_trace.effective_rotor_inertia_kg_m2 is not None:
            orig_j = float(cal_spec.kinematics.xy_stepper.rotor_inertia_kg_m2)
            meas_j = float(iq_trace.effective_rotor_inertia_kg_m2)
            if 0.25 * orig_j <= meas_j <= 4.0 * orig_j and abs(meas_j - orig_j) / orig_j >= 0.08:
                new_stepper = cal_spec.kinematics.xy_stepper.model_copy(
                    update={"rotor_inertia_kg_m2": float(f"{meas_j:.4e}")}
                )
                cal_spec = cal_spec.model_copy(
                    update={
                        "kinematics": cal_spec.kinematics.model_copy(
                            update={"xy_stepper": new_stepper}
                        )
                    }
                )
                changes.append(
                    SpecOverrideChange(
                        field="kinematics.xy_stepper.rotor_inertia_kg_m2",
                        label="Effective XY Motor Rotor Inertia",
                        before_value=float(f"{orig_j:.4e}"),
                        after_value=float(f"{meas_j:.4e}"),
                        unit="kg*m^2",
                        reason="Identified from TMC4671 Iq acceleration slope",
                    )
                )

    # 5. Re-evaluate calibrated spec
    calibrated_report = evaluate_printer(
        cal_spec, include_advanced_analysis=False, part_fields=False
    )
    cal_metrics = _sim_axis_metrics(calibrated_report)

    # 6. Build axis comparisons & gantry/toolhead mount compliance notes
    axis_comparisons: dict[str, AxisFitComparison] = {}
    before_errs: list[float] = []
    after_errs: list[float] = []
    nozzle_tilt_hz = float(calibrated_report.modal_fea.nozzle_pitch_twist_freq_hz)

    for ax, res_obj in (("X", res_x), ("Y", res_y)):
        meas_f = target_freqs.get(ax)
        meas_z = target_damping.get(ax)
        b_f, b_z = baseline_metrics[ax]
        c_f, c_z = cal_metrics[ax]
        b_err = (100.0 * (b_f - meas_f) / meas_f) if meas_f is not None else None
        c_err = (100.0 * (c_f - meas_f) / meas_f) if meas_f is not None else None
        if b_err is not None:
            before_errs.append(abs(b_err))
        if c_err is not None:
            after_errs.append(abs(c_err))

        sec = res_obj.secondary_mode if res_obj is not None else None
        if sec is not None and sec.found and sec.freq_hz is not None and sec.share_ratio is not None:
            if sec.share_ratio >= 0.08:
                tilt_note = (
                    f" (PrintSim toolhead pitch/twist mode is {nozzle_tilt_hz:.1f} Hz)"
                    if nozzle_tilt_hz > 0.0
                    else ""
                )
                compliance_notes.append(
                    f"{ax}-axis secondary rocking mode detected at {sec.freq_hz:.1f} Hz "
                    f"(modal share {sec.share_ratio:.2f}){tilt_note}: inspect gantry bracket, "
                    "XY-joint, and toolhead mount compliance."
                )

        axis_comparisons[ax] = AxisFitComparison(
            axis=ax,
            measured_freq_hz=meas_f,
            baseline_sim_freq_hz=b_f,
            calibrated_sim_freq_hz=c_f,
            baseline_error_pct=b_err,
            calibrated_error_pct=c_err,
            measured_damping_ratio=meas_z,
            baseline_sim_damping_ratio=b_z,
            calibrated_sim_damping_ratio=c_z,
            secondary_mode_freq_hz=sec.freq_hz if (sec and sec.found) else None,
            secondary_mode_share_ratio=sec.share_ratio if (sec and sec.found) else None,
        )

    if (
        axis_comparisons["X"].calibrated_error_pct is not None
        and axis_comparisons["Y"].calibrated_error_pct is not None
    ):
        asym = abs(
            axis_comparisons["X"].calibrated_error_pct
            - axis_comparisons["Y"].calibrated_error_pct
        )
        if asym > 5.0:
            compliance_notes.append(
                f"X/Y residual frequency asymmetry of {asym:.1f}% persists after uniform "
                "belt scaling; check X-beam/XY-joint bracket compliance or toolhead carriage mount."
            )

    baseline_mean_err = float(np.mean(before_errs)) if before_errs else None
    calibrated_mean_err = float(np.mean(after_errs)) if after_errs else None
    calibrated_yaml = cal_spec.to_yaml()
    kalico_cfg_snippet = _build_kalico_cfg_snippet(
        cal_spec,
        fx_hz=target_freqs.get("X"),
        fy_hz=target_freqs.get("Y"),
        zx=target_damping.get("X"),
        zy=target_damping.get("Y"),
        sec_x=res_x.secondary_mode if res_x else None,
        sec_y=res_y.secondary_mode if res_y else None,
        ring_test=ring_test,
        iq_trace=iq_trace,
    )
    markdown_report = _build_markdown_report(
        printer_name=cal_spec.name,
        architecture=cal_spec.architecture,
        axis_comparisons=axis_comparisons,
        changes=changes,
        compliance_notes=compliance_notes,
        ring_test=ring_test,
        iq_trace=iq_trace,
        baseline_err=baseline_mean_err,
        calibrated_err=calibrated_mean_err,
        kalico_cfg_snippet=kalico_cfg_snippet,
    )

    return KalicoCalibrationReport(
        printer_name=cal_spec.name,
        architecture=cal_spec.architecture,
        resonance_x=res_x,
        resonance_y=res_y,
        ring_test=ring_test,
        iq_trace=iq_trace,
        axis_comparisons=axis_comparisons,
        changes=changes,
        compliance_notes=compliance_notes,
        baseline_fundamental_freq_hz=float(baseline_report.modal_fea.fundamental_freq_hz),
        calibrated_fundamental_freq_hz=float(calibrated_report.modal_fea.fundamental_freq_hz),
        baseline_mean_abs_freq_error_pct=baseline_mean_err,
        calibrated_mean_abs_freq_error_pct=calibrated_mean_err,
        calibrated_spec=cal_spec,
        calibrated_yaml=calibrated_yaml,
        kalico_cfg_snippet=kalico_cfg_snippet,
        markdown_report=markdown_report,
    )


def calibrate_printer_files_from_kalico(
    spec_path: Path,
    *,
    res_x_path: Path | None = None,
    res_y_path: Path | None = None,
    ring_log_path: Path | None = None,
    iq_log_path: Path | None = None,
    out_spec_path: Path | None = None,
    out_kalico_cfg_path: Path | None = None,
    report_path: Path | None = None,
    kt_n_m_per_a: float | None = None,
) -> KalicoCalibrationReport:
    """File-based wrapper around ``calibrate_printer_from_kalico`` for CLI and scripts."""
    spec = PrinterSpec.from_yaml(spec_path)
    report = calibrate_printer_from_kalico(
        spec,
        res_x_csv=(
            res_x_path.read_text(encoding="utf-8", errors="replace")
            if res_x_path is not None
            else None
        ),
        res_y_csv=(
            res_y_path.read_text(encoding="utf-8", errors="replace")
            if res_y_path is not None
            else None
        ),
        ring_log_text=(
            ring_log_path.read_text(encoding="utf-8", errors="replace")
            if ring_log_path is not None
            else None
        ),
        iq_csv_text=(
            iq_log_path.read_text(encoding="utf-8", errors="replace")
            if iq_log_path is not None
            else None
        ),
        kt_n_m_per_a=kt_n_m_per_a,
    )

    if out_spec_path is not None:
        out_spec_path.parent.mkdir(parents=True, exist_ok=True)
        out_spec_path.write_text(report.calibrated_yaml, encoding="utf-8")
    if out_kalico_cfg_path is not None:
        out_kalico_cfg_path.parent.mkdir(parents=True, exist_ok=True)
        out_kalico_cfg_path.write_text(report.kalico_cfg_snippet, encoding="utf-8")
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if report_path.suffix.lower() == ".json":
            report_path.write_text(
                json.dumps(report.to_dict(), indent=2), encoding="utf-8"
            )
        else:
            report_path.write_text(report.markdown_report, encoding="utf-8")

    return report


@dataclass
class KalicoStateShapeExport:
    """PrintSim 3D FEA -> Kalico state- & shape-aware shaping config export."""

    printer_name: str
    architecture: str
    shaper_type_x: str
    shaper_type_y: str
    freq_x_hz: float
    freq_y_hz: float
    damping_ratio_x: float
    damping_ratio_y: float
    x_points_mm: list[float]
    y_points_mm: list[float]
    freq_x_grid_hz: list[list[float]]
    freq_y_grid_hz: list[list[float]]
    z_points_mm: list[float] | None
    z_freq_scale_x: list[float] | None
    z_freq_scale_y: list[float] | None
    spatial_spread_pct: float
    corexy_cross_coupling_gain: float
    bed_mass_y_g: float | None
    secondary_mode_freq_x_hz: float | None
    secondary_mode_freq_y_hz: float | None
    config_text: str
    planner_profile: str = "c2_spline"
    corner_spline_tolerance_mm: float = 0.015
    max_jerk_mm_s3: float = 0.0
    sizing_accel_mm_s2: float = 0.0
    sizing_accel_source: str = "configured"

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "architecture": self.architecture,
            "shaper_type_x": self.shaper_type_x,
            "shaper_type_y": self.shaper_type_y,
            "freq_x_hz": round(float(self.freq_x_hz), 2),
            "freq_y_hz": round(float(self.freq_y_hz), 2),
            "damping_ratio_x": round(float(self.damping_ratio_x), 4),
            "damping_ratio_y": round(float(self.damping_ratio_y), 4),
            "x_points_mm": [round(float(x), 1) for x in self.x_points_mm],
            "y_points_mm": [round(float(y), 1) for y in self.y_points_mm],
            "freq_x_grid_hz": [
                [round(float(v), 2) for v in row] for row in self.freq_x_grid_hz
            ],
            "freq_y_grid_hz": [
                [round(float(v), 2) for v in row] for row in self.freq_y_grid_hz
            ],
            "z_points_mm": (
                [round(float(z), 1) for z in self.z_points_mm]
                if self.z_points_mm is not None
                else None
            ),
            "z_freq_scale_x": (
                [round(float(s), 4) for s in self.z_freq_scale_x]
                if self.z_freq_scale_x is not None
                else None
            ),
            "z_freq_scale_y": (
                [round(float(s), 4) for s in self.z_freq_scale_y]
                if self.z_freq_scale_y is not None
                else None
            ),
            "spatial_spread_pct": round(float(self.spatial_spread_pct), 2),
            "corexy_cross_coupling_gain": round(
                float(self.corexy_cross_coupling_gain), 3
            ),
            "bed_mass_y_g": (
                round(float(self.bed_mass_y_g), 1)
                if self.bed_mass_y_g is not None
                else None
            ),
            "secondary_mode_freq_x_hz": (
                round(float(self.secondary_mode_freq_x_hz), 2)
                if self.secondary_mode_freq_x_hz is not None
                else None
            ),
            "secondary_mode_freq_y_hz": (
                round(float(self.secondary_mode_freq_y_hz), 2)
                if self.secondary_mode_freq_y_hz is not None
                else None
            ),
            "planner_profile": self.planner_profile,
            "corner_spline_tolerance_mm": round(float(self.corner_spline_tolerance_mm), 4),
            "max_jerk_mm_s3": round(float(self.max_jerk_mm_s3), 1),
            "sizing_accel_mm_s2": self.sizing_accel_mm_s2,
            "sizing_accel_source": self.sizing_accel_source,
            "config_text": self.config_text,
        }


def _extract_secondary_mode_from_report(
    report: Any, axis: str, ref_freq_hz: float
) -> float | None:
    """Extract strongest FEA secondary mode within [0.35*f1, 2.5*f1] with share >= 0.15."""
    amp = getattr(report, "axis_modes_by_position", None)
    if not isinstance(amp, dict):
        return None
    best_share = 0.0
    best_freq = None
    for pos_entry in amp.get("positions", ()):
        ax_info = pos_entry.get(axis) if isinstance(pos_entry, dict) else None
        if not isinstance(ax_info, dict):
            continue
        for mode in ax_info.get("modes", ()):
            f_m = float(mode.get("freq_hz", 0.0) or 0.0)
            sh = float(
                mode.get("toolhead_share", mode.get("nozzle_share", 0.0)) or 0.0
            )
            if (
                f_m > 0.0
                and abs(f_m - ref_freq_hz) / max(ref_freq_hz, 1.0) >= 0.12
                and 0.35 * ref_freq_hz <= f_m <= 2.5 * ref_freq_hz
                and sh >= 0.15
                and sh > best_share
            ):
                best_share = sh
                best_freq = f_m
    return best_freq


def export_kalico_state_shape_config(
    spec_or_report: Any,
    *,
    shaper_profile: str = "auto",
    include_z_sweep: bool = False,
    blend_time_s: float = 0.020,
    planner_profile: str = "c2_spline",
    include_printer_section: bool = False,
) -> KalicoStateShapeExport:
    """Export a ready-to-paste Kalico ``printer.cfg`` block from PrintSim's 3D FEA.

    Emits ``[input_shaper]``, ``[belt_frequency_map]`` (with ``time_scale_shapers``,
    spatial XY grid, optional Z stiffness profile, CoreXY off-diagonal
    ``corexy_cross_coupling_gain``, and bedslinger ``bed_mass_y_g``),
    ``[shape_aware_shaping]`` (G1 curve pre-expansion, 35-165 deg corner flare,
    short-flank apex boost, 2.5D Z-ramp lookahead, ``smooth_dual_flatness``
    tall-Z/multi-mode guard, and bedslinger mass/tall-Z accel tapers), and
    simulation-proven ``[printer]`` C^2 corner-spline / short-jerk Global C^2
    recommendations (``planner_profile``: ``"c2_spline"``, ``"global_c2"``, or
    ``"trapezoidal"``).
    """
    from printsim.engine.evaluator import SimulationReport, evaluate_printer

    if isinstance(spec_or_report, SimulationReport):
        report = spec_or_report
        spec = report.spec
        if report.workspace_frf is None:
            report = evaluate_printer(
                spec, include_advanced_analysis=True, part_fields=False
            )
    else:
        spec = spec_or_report
        report = evaluate_printer(
            spec, include_advanced_analysis=True, part_fields=False
        )

    arch = str(spec.architecture).lower()
    is_corexy = "corexy" in arch
    is_bedslinger = "bedslinger" in arch
    bx_mm, by_mm, bz_mm = (float(v) for v in spec.kinematics.build_volume_mm)

    sx = report.modal_fea.shaper_x
    sy = report.modal_fea.shaper_y
    fx_hz = float(sx.effective_freq_hz or 100.0)
    fy_hz = float(sy.effective_freq_hz or 80.0)
    zx = max(0.01, min(0.25, float(sx.damping_ratio or 0.05)))
    zy = max(0.01, min(0.25, float(sy.damping_ratio or 0.05)))

    wfrf = report.workspace_frf
    if wfrf is not None and wfrf.u_coords and wfrf.v_coords:
        x_pts = [round(float(u) * bx_mm, 1) for u in wfrf.u_coords]
        y_pts = [round(float(v) * by_mm, 1) for v in wfrf.v_coords]
        raw_fx = [[float(val) for val in row] for row in wfrf.freq_x_grid_hz]
        raw_fy = [[float(val) for val in row] for row in wfrf.freq_y_grid_hz]
        # Anchor the workspace spatial ratio grid to modal_fea.shaper_x/y at bed
        # center so time_scale_shapers yields s == 1.000 at the reference pose
        # while preserving PrintSim's exact relative spatial compliance profile.
        ic_y = len(raw_fx) // 2
        ic_x = len(raw_fx[0]) // 2 if raw_fx else 0
        c_fx = raw_fx[ic_y][ic_x] if (raw_fx and raw_fx[ic_y][ic_x] > 1e-6) else fx_hz
        c_fy = raw_fy[ic_y][ic_x] if (raw_fy and raw_fy[ic_y][ic_x] > 1e-6) else fy_hz
        fx_grid = [[val * (fx_hz / c_fx) for val in row] for row in raw_fx]
        fy_grid = [[val * (fy_hz / c_fy) for val in row] for row in raw_fy]
        spread_pct = float(wfrf.is_spatial_spread_pct or 0.0)
        raw_cross = float(wfrf.max_cross_coupling_pct or 0.0) / 100.0
        cross_gain = (
            round(min(0.35, raw_cross), 3)
            if (is_corexy and raw_cross >= 0.04)
            else 0.0
        )
    else:
        x_pts = [round(0.10 * bx_mm, 1), round(0.50 * bx_mm, 1), round(0.90 * bx_mm, 1)]
        y_pts = [round(0.10 * by_mm, 1), round(0.50 * by_mm, 1), round(0.90 * by_mm, 1)]
        fx_grid = [[fx_hz] * 3 for _ in range(3)]
        fy_grid = [[fy_hz] * 3 for _ in range(3)]
        spread_pct = 0.0
        cross_gain = 0.0

    # Optional 3-point Z-height FEA sweep (bottom / mid / top)
    z_pts: list[float] | None = None
    z_sx: list[float] | None = None
    z_sy: list[float] | None = None
    if include_z_sweep and bz_mm >= 80.0:
        from printsim.fea.modal import solve_modal_fea
        from printsim.geometry.builder import build_assembly

        z_rels = (0.10, 0.50, 0.90)
        z_fx_vals: list[float] = []
        z_fy_vals: list[float] = []
        for zr in z_rels:
            asm_z = build_assembly(spec, toolhead_rel_pos=(0.5, 0.5, zr), panel_mesh_n=2)
            mf_z = solve_modal_fea(asm_z, include_adxl_diagnostic=False)
            z_fx_vals.append(float(mf_z.shaper_x.effective_freq_hz or fx_hz))
            z_fy_vals.append(float(mf_z.shaper_y.effective_freq_hz or fy_hz))
        base_fx = max(z_fx_vals[0], 1e-6)
        base_fy = max(z_fy_vals[0], 1e-6)
        z_pts = [round(zr * bz_mm, 1) for zr in z_rels]
        z_sx = [round(max(0.50, min(1.20, v / base_fx)), 4) for v in z_fx_vals]
        z_sy = [round(max(0.50, min(1.20, v / base_fy)), 4) for v in z_fy_vals]

    # Choose shaper profile
    prof = str(shaper_profile or "auto").strip().lower()
    ctrl_mode = spec.kinematics.drive_type
    uncompensated = _has_uncompensated_foc(spec)
    if prof == "smooth_flatness" and uncompensated:
        raise ValueError("Zero-I FOC requires active host_table feedforward for smooth_flatness.")
    if prof == "auto":
        if is_corexy and not uncompensated and (
            spec.gantry.drive_mode == "awd" or ctrl_mode in ("closed_loop_stepper", "foc_servo")
        ):
            shaper_x = shaper_y = "smooth_flatness"
        else:
            shaper_x = shaper_y = "smooth_mzv"
    elif prof in ("smooth_flatness", "smooth_mzv", "smooth_zv", "smooth_ei", "mzv", "zv", "ei"):
        shaper_x = shaper_y = prof
    else:
        raise ValueError(
            f"Unsupported shaper_profile '{shaper_profile}'; expected auto, "
            "smooth_flatness, smooth_mzv, smooth_zv, smooth_ei, mzv, zv, or ei."
        )

    sec_fx = _extract_secondary_mode_from_report(report, "x", fx_hz)
    sec_fy = _extract_secondary_mode_from_report(report, "y", fy_hz)
    bed_mass_y_g = (
        round(float(sy.moving_mass_kg) * 1000.0, 1)
        if (is_bedslinger and sy.moving_mass_kg and sy.moving_mass_kg > 0.0)
        else None
    )

    # Size Kalico C^2 corner-spline & optional short-jerk S-curve planner parameters
    p_prof = str(planner_profile or "c2_spline").strip().lower()
    if p_prof not in ("c2_spline", "global_c2", "trapezoidal"):
        raise ValueError(
            f"Unsupported planner_profile '{planner_profile}'; expected c2_spline, global_c2, or trapezoidal."
        )
    limits = {"configured": float(spec.kinematics.max_accel_mm_s2)}
    for name, axis in (("shaper_x", sx), ("shaper_y", sy)):
        value = float(axis.max_accel_mm_s2 or 0.0)
        if math.isfinite(value) and value > 0.0:
            limits[name] = value
    limit_source = min(limits, key=limits.__getitem__)
    rec_accel = limits[limit_source]
    short_jerk = float(round(rec_accel / 0.0006))
    if p_prof == "trapezoidal":
        spline_tol_mm = 0.0
        max_jerk_val = 0.0
    elif p_prof == "global_c2":
        spline_tol_mm = 0.015
        # Short-jerk ramp T_j ~= 0.6 ms at recommended accel (proven GO in 25 kHz SIL;
        # avoids slow T_j >= 2-5 ms ramps that excite sub-shaper frame modes)
        max_jerk_val = short_jerk
    else:  # "c2_spline"
        spline_tol_mm = 0.015
        max_jerk_val = 0.0

    # Render ready-to-paste Kalico printer.cfg sections
    freq_key_x = "smoother_freq_x" if shaper_x.startswith("smooth_") else "shaper_freq_x"
    freq_key_y = "smoother_freq_y" if shaper_y.startswith("smooth_") else "shaper_freq_y"
    lines: list[str] = [
        f"# ===========================================================================",
        f"# PrintSim 3D FEA -> Kalico State- & Shape-Aware Shaping + C^2 Planner Config",
        f"# Printer: {' '.join(spec.name.splitlines())} ({arch}, {bx_mm:.0f}x{by_mm:.0f}x{bz_mm:.0f} mm)",
        f"# FEA Spatial Spread: +/-{spread_pct:.1f}% | Cross-Coupling: {cross_gain*100:.1f}%",
        f"# Planner Profile: {p_prof} (corner_spline_tolerance={spline_tol_mm:.3f} mm, max_jerk={max_jerk_val:.0f} mm/s^3)",
        f"# Acceleration used for sizing is {rec_accel:.1f} mm/s^2 from {limit_source}.",
        "# Merge any sections that already exist in printer.cfg.",
        "# Run BELT_STATE_CALIBRATE APPLY=1 SAVE=1",
        f"# on hardware to replace the FEA-predicted grid with measured ADXL values.",
        f"# ===========================================================================",
    ]
    if uncompensated:
        lines.append("# Zero-I FOC requires active host_table feedforward for flatness and arc pre-expansion.")
    elif ctrl_mode == "foc_servo" and spec.kinematics.foc_ff_source == "host_table":
        lines.append("# Confirm host_table feedforward is active before enabling these settings.")
    if spline_tol_mm > 0.0 or max_jerk_val > 0.0:
        if include_printer_section:
            lines.append("")
            lines.append("[printer]")
            if spline_tol_mm > 0.0:
                lines.append(f"corner_spline_tolerance: {spline_tol_mm:.4f}")
            if max_jerk_val > 0.0:
                lines.append(f"max_jerk: {max_jerk_val:.0f}")
                lines.append("scurve_enabled: True")
        else:
            lines.append("# Add to your existing [printer] section for C^2 corner blending")
            lines.append("# ([shape_aware_shaping] automatically yields sharp corner_flare while keeping G1 curve pre-expand):")
            if spline_tol_mm > 0.0:
                lines.append(f"#   corner_spline_tolerance: {spline_tol_mm:.4f}")
            if max_jerk_val > 0.0:
                lines.append(f"#   max_jerk: {max_jerk_val:.0f}")
                lines.append("#   scurve_enabled: True")
            else:
                # Also show optional short-jerk Global C^2 value as a comment hint
                opt_jerk = short_jerk
                lines.append(f"#   # Optional Global C^2 (cuts short-smooth-time PA bead error): max_jerk: {opt_jerk:.0f}")
    pa_st_rec = max(0.005, min(0.025, round(0.75 * 200.0 / max(rec_accel, 1000.0), 3)))
    lines.append(
        f"# Recommended [extruder] pressure_advance_smooth_time: {pa_st_rec:.3f}  "
        f"# sized to ~0.75 * 200 mm/s / {rec_accel:.0f} mm/s^2 so PA tracks sharp corners"
    )
    lines.extend([
        "",
        "[input_shaper]",
        f"shaper_type_x: {shaper_x}",
        f"{freq_key_x}: {fx_hz:.2f}",
        f"damping_ratio_x: {zx:.4f}",
        f"shaper_type_y: {shaper_y}",
        f"{freq_key_y}: {fy_hz:.2f}",
        f"damping_ratio_y: {zy:.4f}",
        "enabled_extruders: extruder",
        f"blend_time: {float(blend_time_s):.3f}",
        "",
        "[belt_frequency_map]",
        "x_points: " + ", ".join(f"{x:.1f}" for x in x_pts),
        "y_points: " + ", ".join(f"{y:.1f}" for y in y_pts),
        "freq_x: " + ",\n        ".join(
            ", ".join(f"{v:.2f}" for v in row) for row in fx_grid
        ),
        "freq_y: " + ",\n        ".join(
            ", ".join(f"{v:.2f}" for v in row) for row in fy_grid
        ),
    ])
    if z_pts is not None and z_sx is not None and z_sy is not None:
        lines.append("z_points: " + ", ".join(f"{z:.1f}" for z in z_pts))
        lines.append("z_freq_scale_x: " + ", ".join(f"{s:.4f}" for s in z_sx))
        lines.append("z_freq_scale_y: " + ", ".join(f"{s:.4f}" for s in z_sy))
    if cross_gain > 0.0:
        lines.append(f"corexy_cross_coupling_gain: {cross_gain:.3f}")
    if bed_mass_y_g is not None:
        lines.append(f"bed_mass_y_g: {bed_mass_y_g:.1f}")
        lines.append("filament_diameter: 1.75")
        lines.append("filament_density_g_cm3: 1.24")
        lines.append("min_mass_update_g: 25.0")
    lines.append("time_scale_shapers: True")
    lines.append("")
    lines.append("[belt_frequency_check]")
    lines.append("")

    def _pick_robust_shaper(base_shaper: str, sec_f: float | None) -> str:
        if uncompensated:
            return "smooth_ei" if base_shaper.startswith("smooth_") else "2hump_ei"
        if sec_f is not None or is_bedslinger:
            return "smooth_dual_flatness"
        if base_shaper.startswith("smooth_flatness"):
            return "smooth_flatness_ei"
        if base_shaper.startswith("smooth_"):
            return "smooth_ei"
        return "2hump_ei"

    robust_x = _pick_robust_shaper(shaper_x, sec_fx)
    robust_y = _pick_robust_shaper(shaper_y, sec_fy)

    lines.extend([
        "[shape_aware_shaping]",
        "enabled: True",
        "curve_pre_expand_gain: 1.0",
        "corner_flare_gain: 0.55",
        "corner_flare_lead_mm: 1.5",
        "corner_flare_auto_lead: True",
        "corner_flare_min_angle_deg: 35.0",
        "corner_flare_max_angle_deg: 165.0",
        "short_tip_boost_gain: 0.75",
        "max_z_ramp_slope: 0.15",
        f"robust_shaper_type_x: {robust_x}",
        f"robust_shaper_type_y: {robust_y}",
        "multi_mode_guard_enabled: True",
    ])
    if sec_fx is not None:
        lines.append(f"secondary_mode_freq_x: {sec_fx:.2f}")
    if sec_fy is not None:
        lines.append(f"secondary_mode_freq_y: {sec_fy:.2f}")
    if is_bedslinger:
        lines.extend([
            f"tall_z_threshold_mm: {max(60.0, round(0.45 * bz_mm, 1)):.1f}",
            "tall_z_corner_flare_scale: 0.85",
            "tall_z_accel_min_ratio: 0.40",
            f"tall_z_accel_end_mm: {round(0.90 * bz_mm, 1):.1f}",
            "mass_accel_scaling: True",
            "mass_accel_min_ratio: 0.35",
        ])
    else:
        if bz_mm >= 180.0:
            lines.append(f"tall_z_threshold_mm: {round(0.60 * bz_mm, 1):.1f}")
            lines.append("tall_z_corner_flare_scale: 1.0")
        lines.append("mass_accel_scaling: False")
    lines.extend([
        "zigzag_guard_enabled: True",
        f"blend_time: {float(blend_time_s):.3f}",
        "",
        "[gcode_arcs]",
        "resolution: 0.25",
        f"shaper_pre_expand: {not uncompensated}",
        "",
    ])

    cfg_text = "\n".join(lines)
    return KalicoStateShapeExport(
        printer_name=spec.name,
        architecture=arch,
        shaper_type_x=shaper_x,
        shaper_type_y=shaper_y,
        freq_x_hz=fx_hz,
        freq_y_hz=fy_hz,
        damping_ratio_x=zx,
        damping_ratio_y=zy,
        x_points_mm=x_pts,
        y_points_mm=y_pts,
        freq_x_grid_hz=fx_grid,
        freq_y_grid_hz=fy_grid,
        z_points_mm=z_pts,
        z_freq_scale_x=z_sx,
        z_freq_scale_y=z_sy,
        spatial_spread_pct=spread_pct,
        corexy_cross_coupling_gain=cross_gain,
        bed_mass_y_g=bed_mass_y_g,
        secondary_mode_freq_x_hz=sec_fx,
        secondary_mode_freq_y_hz=sec_fy,
        config_text=cfg_text,
        planner_profile=p_prof,
        corner_spline_tolerance_mm=spline_tol_mm,
        max_jerk_mm_s3=max_jerk_val,
        sizing_accel_mm_s2=rec_accel,
        sizing_accel_source=limit_source,
    )

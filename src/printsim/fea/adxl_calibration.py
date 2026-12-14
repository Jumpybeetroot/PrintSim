"""Klipper ADXL345 / Shake&Tune CSV import and measured-vs-simulated PSD calibration."""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

# NOTE: ``scipy.signal`` / ``scipy.optimize`` are imported inside the functions that use them.
# This module is reachable from ``wasm_dispatch`` and those two packages add ~1 s (and ~350
# modules, incl. ``scipy.stats``) to the in-browser Pyodide engine boot, while only ADXL CSV
# import / fit requests ever need them.
from printsim.fea.klipper_shaper import (
    MIN_FREQ_HZ,
    AxisShaperGraph,
    calibrate_axis_shapers,
)
from printsim.fea.modal import ModalResult, solve_modal_fea
from printsim.geometry.builder import build_assembly
from printsim.schema import PrinterSpec
from printsim.schema.printer import CornerJointType, RailPreloadType, RailQualityType

SourceFormat = Literal["klipper_psd_csv", "raw_accel_csv"]

_FREQ_COL_NAMES = frozenset({"freq", "frequency", "freq_hz", "frequency_hz", "hz"})
_TIME_COL_NAMES = frozenset({"time", "t", "t_s", "time_s", "timestamp", "time_ms", "t_ms"})
_TIME_MS_COL_NAMES = frozenset({"time_ms", "t_ms"})

_AXIS_ACCEL_CANDIDATES: dict[str, tuple[str, ...]] = {
    "X": ("accel_x", "x", "ax", "a_x"),
    "Y": ("accel_y", "y", "ay", "a_y"),
}
_ALL_ACCEL_COL_NAMES = frozenset(
    {
        "accel_x",
        "accel_y",
        "accel_z",
        "x",
        "y",
        "z",
        "ax",
        "ay",
        "az",
        "a_x",
        "a_y",
        "a_z",
        "accel",
        "acc",
        "a",
        "signal",
    }
)
# ':' because Klipper's SHAPER_CALIBRATE output (``save_calibration_data`` with shapers) puts a
# ``shapers:`` column between ``psd_xyz`` and the shaper columns.
_HEADER_TOKEN_RE = re.compile(r"^[a-z0-9_().%/:-]+$")

# Klipper ``shaper_calibrate.MAX_FREQ``: ``fit_shaper`` keeps bins with ``freq <= max_freq`` and
# ``calibrate_shaper.py`` defaults to it.
KLIPPER_FIT_MAX_FREQ_HZ: float = 200.0


@dataclass
class ParsedAdxlData:
    """Parsed frequency-domain PSD extracted from a Klipper PSD or raw ADXL345 CSV."""

    axis: str
    source_format: SourceFormat
    freqs_hz: np.ndarray
    psd: np.ndarray
    sample_count: int
    selected_column: str
    sample_rate_hz: float | None = None


@dataclass
class AxisCalibrationResult:
    """Measured-vs-simulated resonance and input-shaper comparison for one axis."""

    axis: str
    source_format: SourceFormat
    freqs_hz: list[float]
    measured_psd_norm: list[float]
    simulated_psd_norm: list[float]
    measured_peak_hz: float
    simulated_peak_hz: float
    peak_delta_hz: float
    peak_error_pct: float
    measured_damping_ratio: float
    simulated_damping_ratio: float
    measured_shaper: str
    measured_shaper_freq_hz: float
    measured_max_accel_mm_s2: float
    simulated_shaper: str
    simulated_shaper_freq_hz: float
    simulated_max_accel_mm_s2: float
    spectral_correlation: float
    sample_count: int
    diagnostics: list[str]
    # What stands between the measured graph and ZV (``printsim.fea.shaper_readiness``).
    zv_readiness: dict | None = None
    # How the measured PSD was read (``load_shaper_fit_psd``): the column SHAPER_CALIBRATE fits, and
    # whether it was divided by frequency here (False: the CSV already was).
    measured_psd_column: str = ""
    measured_psd_divided_by_frequency: bool = False
    # De-windowed (true underlying resonance) damping ratios inverted through Klipper's Welch window
    # and test_max_freq_hz cutoff (``psd_damping_reading.damping_ratio_from_reading``); None if the
    # raw half-power reading lies outside the invertible range.
    measured_damping_ratio_true: float | None = None
    simulated_damping_ratio_true: float | None = None
    # Frequency Response Assurance Criterion (FRAC in [0, 1]) over the active resonance band
    # evaluated on amplitude spectra sqrt(PSD), plus normalized RMS amplitude error in that band.
    spectral_frac: float = 0.0
    spectral_band_nrmse: float = 0.0
    frac_band_hz: tuple[float, float] = (25.0, 120.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "source_format": self.source_format,
            "freqs_hz": [round(float(v), 2) for v in self.freqs_hz],
            "measured_psd_norm": [round(float(v), 4) for v in self.measured_psd_norm],
            "simulated_psd_norm": [round(float(v), 4) for v in self.simulated_psd_norm],
            "measured_peak_hz": round(float(self.measured_peak_hz), 2),
            "simulated_peak_hz": round(float(self.simulated_peak_hz), 2),
            "peak_delta_hz": round(float(self.peak_delta_hz), 2),
            "peak_error_pct": round(float(self.peak_error_pct), 2),
            "measured_damping_ratio": round(float(self.measured_damping_ratio), 4),
            "simulated_damping_ratio": round(float(self.simulated_damping_ratio), 4),
            "measured_damping_ratio_true": (
                round(float(self.measured_damping_ratio_true), 4)
                if self.measured_damping_ratio_true is not None
                else None
            ),
            "simulated_damping_ratio_true": (
                round(float(self.simulated_damping_ratio_true), 4)
                if self.simulated_damping_ratio_true is not None
                else None
            ),
            "measured_shaper": self.measured_shaper,
            "measured_shaper_freq_hz": round(float(self.measured_shaper_freq_hz), 2),
            "measured_max_accel_mm_s2": round(float(self.measured_max_accel_mm_s2), 0),
            "simulated_shaper": self.simulated_shaper,
            "simulated_shaper_freq_hz": round(float(self.simulated_shaper_freq_hz), 2),
            "simulated_max_accel_mm_s2": round(float(self.simulated_max_accel_mm_s2), 0),
            "spectral_correlation": round(float(self.spectral_correlation), 4),
            "spectral_frac": round(float(self.spectral_frac), 4),
            "spectral_band_nrmse": round(float(self.spectral_band_nrmse), 4),
            "frac_band_hz": [round(float(self.frac_band_hz[0]), 1), round(float(self.frac_band_hz[1]), 1)],
            "sample_count": int(self.sample_count),
            "diagnostics": list(self.diagnostics),
            "zv_readiness": self.zv_readiness,
            "measured_psd_column": self.measured_psd_column,
            "measured_psd_divided_by_frequency": bool(self.measured_psd_divided_by_frequency),
        }


@dataclass
class AdxlCalibrationReport:
    """Full printer measured-vs-simulated ADXL345 calibration report."""

    printer_name: str
    axes: dict[str, AxisCalibrationResult]
    overall_summary: str
    recommended_adjustments: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "axes": {k: v.to_dict() for k, v in self.axes.items()},
            "overall_summary": self.overall_summary,
            "recommended_adjustments": list(self.recommended_adjustments),
        }


@dataclass
class AdxlFitChange:
    """Single fitted hardware or belt-tension parameter delta."""

    field: str
    label: str
    before: float | str
    after: float | str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "label": self.label,
            "before": (
                round(float(self.before), 2)
                if isinstance(self.before, (int, float))
                else str(self.before)
            ),
            "after": (
                round(float(self.after), 2)
                if isinstance(self.after, (int, float))
                else str(self.after)
            ),
            "reason": self.reason,
        }


@dataclass
class AdxlMeasurementCondition:
    """An independent ADXL or static-stiffness condition used alongside the primary capture.

    Supplying a second workspace position (e.g. corner vs. center), a known added toolhead mass,
    or a static deflection/stiffness check breaks single-position parameter confounding between
    belt tension, rail preload/quality, and frame corner joints.
    """

    label: str = ""
    axis_x_csv: str | None = None
    axis_y_csv: str | None = None
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5)
    toolhead_mass_delta_g: float = 0.0
    static_stiffness_x_n_per_mm: float | None = None
    static_stiffness_y_n_per_mm: float | None = None


@dataclass
class ParameterProfileResult:
    """Profile-likelihood identifiability summary for a single fitted hardware parameter."""

    parameter: str
    label: str
    status: Literal["identifiable", "weakly_identifiable", "non_identifiable", "fixed"]
    best_value: float | str
    plausible_values: list[float | str]
    plausible_range: tuple[float, float] | None = None
    normalized_span: float = 0.0
    local_sensitivity_pct_per_step: float = 0.0
    profile_losses: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter": self.parameter,
            "label": self.label,
            "status": self.status,
            "best_value": (
                round(float(self.best_value), 2)
                if isinstance(self.best_value, (int, float))
                else str(self.best_value)
            ),
            "plausible_values": [
                round(float(v), 2) if isinstance(v, (int, float)) else str(v)
                for v in self.plausible_values
            ],
            "plausible_range": (
                [round(float(self.plausible_range[0]), 2), round(float(self.plausible_range[1]), 2)]
                if self.plausible_range is not None
                else None
            ),
            "normalized_span": round(float(self.normalized_span), 4),
            "local_sensitivity_pct_per_step": round(float(self.local_sensitivity_pct_per_step), 3),
            "profile_losses": list(self.profile_losses),
        }


@dataclass
class ConfoundedParameterPair:
    """Detected trade-off (collinearity / profile ridge) between two fitted parameters."""

    param_a: str
    param_b: str
    correlation: float
    tradeoff_direction: Literal["compensating", "co_varying", "ambiguous"]
    explanation: str
    max_cross_span: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "param_a": self.param_a,
            "param_b": self.param_b,
            "correlation": round(float(self.correlation), 4),
            "tradeoff_direction": self.tradeoff_direction,
            "explanation": self.explanation,
            "max_cross_span": round(float(self.max_cross_span), 4),
        }


@dataclass
class CompetingFitSolution:
    """A distinct plausible parameter combination within the objective tolerance of the best fit."""

    rank: int
    belt_tension_n: float
    corner_joint_type: CornerJointType
    rail_preload: RailPreloadType
    rail_quality: RailQualityType
    data_loss: float
    loss_delta: float
    mean_abs_error_pct: float
    axis_peak_hz: dict[str, float]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "belt_tension_n": round(float(self.belt_tension_n), 2),
            "corner_joint_type": str(self.corner_joint_type),
            "rail_preload": str(self.rail_preload),
            "rail_quality": str(self.rail_quality),
            "data_loss": round(float(self.data_loss), 4),
            "loss_delta": round(float(self.loss_delta), 4),
            "mean_abs_error_pct": round(float(self.mean_abs_error_pct), 2),
            "axis_peak_hz": {k: round(float(v), 2) for k, v in self.axis_peak_hz.items()},
            "summary": self.summary,
        }


@dataclass
class NextMeasurementRecommendation:
    """Actionable next physical measurement predicted to best resolve parameter confounding."""

    kind: Literal[
        "none",
        "second_workspace_position",
        "toolhead_mass_delta",
        "static_deflection_check",
        "belt_pluck_tension",
        "hardware_inspection",
    ]
    title: str
    rationale: str
    target_parameters: list[str]
    expected_separation_metric: str
    suggested_action: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "title": self.title,
            "rationale": self.rationale,
            "target_parameters": list(self.target_parameters),
            "expected_separation_metric": self.expected_separation_metric,
            "suggested_action": self.suggested_action,
        }


@dataclass
class AdxlIdentifiabilityReport:
    """Structured parameter identifiability and competing-fit diagnostics for an ADXL inverse fit."""

    overall_status: Literal["identifiable", "partially_confounded", "confounded"]
    objective_tolerance: float
    best_data_loss: float
    condition_number: float | None
    fixed_params: dict[str, float | str]
    identifiable_parameters: list[str]
    unidentifiable_parameters: list[str]
    parameter_profiles: dict[str, ParameterProfileResult]
    confounded_pairs: list[ConfoundedParameterPair]
    competing_fits: list[CompetingFitSolution]
    recommended_next_measurement: NextMeasurementRecommendation
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "objective_tolerance": round(float(self.objective_tolerance), 4),
            "best_data_loss": round(float(self.best_data_loss), 4),
            "condition_number": (
                round(float(self.condition_number), 2)
                if self.condition_number is not None and math.isfinite(self.condition_number)
                else None
            ),
            "fixed_params": {
                k: (round(float(v), 3) if isinstance(v, (int, float)) else str(v))
                for k, v in self.fixed_params.items()
            },
            "identifiable_parameters": list(self.identifiable_parameters),
            "unidentifiable_parameters": list(self.unidentifiable_parameters),
            "parameter_profiles": {k: v.to_dict() for k, v in self.parameter_profiles.items()},
            "confounded_pairs": [p.to_dict() for p in self.confounded_pairs],
            "competing_fits": [f.to_dict() for f in self.competing_fits],
            "recommended_next_measurement": self.recommended_next_measurement.to_dict(),
            "summary": self.summary,
        }


@dataclass
class AdxlFitReport:
    """Result of inverse auto-fitting a PrinterSpec digital twin to measured ADXL345 PSDs."""

    printer_name: str
    before_mean_abs_error_pct: float
    after_mean_abs_error_pct: float
    before_axes: dict[str, AxisCalibrationResult]
    after_axes: dict[str, AxisCalibrationResult]
    fitted_spec: PrinterSpec
    changes: list[AdxlFitChange]
    summary: str
    identifiability: AdxlIdentifiabilityReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "before_mean_abs_error_pct": round(float(self.before_mean_abs_error_pct), 2),
            "after_mean_abs_error_pct": round(float(self.after_mean_abs_error_pct), 2),
            "before_axes": {k: v.to_dict() for k, v in self.before_axes.items()},
            "after_axes": {k: v.to_dict() for k, v in self.after_axes.items()},
            "fitted_spec": self.fitted_spec.model_dump(mode="json"),
            "changes": [c.to_dict() for c in self.changes],
            "summary": self.summary,
            "identifiability": (
                self.identifiability.to_dict() if self.identifiability is not None else None
            ),
        }


@dataclass
class _MeasuredAxisContext:
    """Measured PSD, read as SHAPER_CALIBRATE reads it, and its graph, reused across fit evaluations."""

    axis: str
    fit_psd: ShaperFitPsd
    meas_freqs_band: np.ndarray
    meas_psd_band: np.ndarray
    measured_damping: float
    meas_graph: AxisShaperGraph
    zv_readiness: dict | None = None


_FIT_CORNER_JOINTS: tuple[CornerJointType, ...] = (
    "l_bracket",
    "blind_joint",
    "gusset_plate",
    "corner_cube",
)
_FIT_RAIL_PRELOADS: tuple[RailPreloadType, ...] = ("ZF", "Z0", "Z1", "ZA")
_FIT_RAIL_QUALITIES: tuple[RailQualityType, ...] = (
    "budget_generic",
    "midgrade_matched",
    "hiwin_genuine",
    "precision_thk_nsk",
)

_PARAM_TENSION = "gantry.belt.pretension_n"
_PARAM_CORNER_JOINT = "frame.corner_joint_type"
_PARAM_RAIL_PRELOAD = "gantry.rail_preload"
_PARAM_RAIL_QUALITY = "gantry.rail_quality"
_PARAM_TOOLHEAD_MASS = "toolhead.total_mass_g"
_PARAM_BRACKET_MATERIAL = "gantry.bracket_material"

_FIT_PARAM_ORDER: tuple[str, ...] = (
    _PARAM_TENSION,
    _PARAM_CORNER_JOINT,
    _PARAM_RAIL_PRELOAD,
    _PARAM_RAIL_QUALITY,
)

_FIT_PARAM_LABELS: dict[str, str] = {
    _PARAM_TENSION: "Belt Tension (N)",
    _PARAM_CORNER_JOINT: "Frame Corner Joint",
    _PARAM_RAIL_PRELOAD: "Rail Carriage Preload",
    _PARAM_RAIL_QUALITY: "Linear Rail Quality",
    _PARAM_TOOLHEAD_MASS: "Toolhead Mass (g)",
    _PARAM_BRACKET_MATERIAL: "Gantry Bracket Material",
}

_FIXED_PARAM_ALIASES: dict[str, str] = {
    _PARAM_TENSION: _PARAM_TENSION,
    "belt.pretension_n": _PARAM_TENSION,
    "pretension_n": _PARAM_TENSION,
    "belt_tension_n": _PARAM_TENSION,
    _PARAM_CORNER_JOINT: _PARAM_CORNER_JOINT,
    "corner_joint_type": _PARAM_CORNER_JOINT,
    "corner_joint": _PARAM_CORNER_JOINT,
    _PARAM_RAIL_PRELOAD: _PARAM_RAIL_PRELOAD,
    "rail_preload": _PARAM_RAIL_PRELOAD,
    _PARAM_RAIL_QUALITY: _PARAM_RAIL_QUALITY,
    "rail_quality": _PARAM_RAIL_QUALITY,
    _PARAM_TOOLHEAD_MASS: _PARAM_TOOLHEAD_MASS,
    "toolhead_mass_g": _PARAM_TOOLHEAD_MASS,
    "total_mass_g": _PARAM_TOOLHEAD_MASS,
    _PARAM_BRACKET_MATERIAL: _PARAM_BRACKET_MATERIAL,
    "bracket_material": _PARAM_BRACKET_MATERIAL,
}

# Default profile-likelihood objective tolerance (in %^2 weighted modal/shaper squared-error units):
# corresponds to ~1.67% RMS peak+shaper repeatability (~1.0 Hz at 60 Hz, matching ADXL bin & sweep scatter).
_DEFAULT_IDENTIFIABILITY_LOSS_TOL: float = 3.5


def _detect_delimiter(line: str) -> str:
    for delim in (",", ";", "\t"):
        if delim in line:
            return delim
    return ","


def _is_psd_col(name: str) -> bool:
    return name == "psd" or name.startswith("psd_")


def _detect_csv_header(
    lines: list[str],
) -> tuple[int, list[str], str, SourceFormat]:
    """Locate the CSV header row and classify it as `klipper_psd_csv` or `raw_accel_csv`."""
    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        candidate = stripped.lstrip("#").strip()
        if not candidate:
            continue
        delim = _detect_delimiter(candidate)
        cols = [c.strip().lower() for c in next(csv.reader([candidate], delimiter=delim))]
        if len(cols) < 2:
            continue
        # Reject prose comments that happen to contain keywords like "freq" or "time"
        if not all((not c or _HEADER_TOKEN_RE.match(c)) for c in cols):
            continue

        has_freq = any(c in _FREQ_COL_NAMES for c in cols)
        has_psd = any(_is_psd_col(c) for c in cols)
        if has_freq and has_psd:
            return idx, cols, delim, "klipper_psd_csv"

        has_time = any(c in _TIME_COL_NAMES for c in cols)
        has_accel = any(c in _ALL_ACCEL_COL_NAMES for c in cols)
        if has_time and has_accel:
            return idx, cols, delim, "raw_accel_csv"

    raise ValueError(
        "Unrecognized CSV format: expected Klipper PSD columns (freq,psd_x,...) "
        "or raw ADXL345 time-series columns (time,accel_x,accel_y,accel_z)."
    )


def _parse_float_cell(row: list[str], idx: int) -> float | None:
    if idx >= len(row):
        return None
    val_str = row[idx].strip()
    if not val_str:
        return None
    try:
        val = float(val_str)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _parse_klipper_psd_rows(
    data_lines: list[str],
    cols: list[str],
    delim: str,
    axis: str,
) -> ParsedAdxlData:
    freq_col = next(i for i, c in enumerate(cols) if c in _FREQ_COL_NAMES)
    psd_cols = [(i, c) for i, c in enumerate(cols) if _is_psd_col(c)]

    freqs: list[float] = []
    col_series: dict[str, list[float]] = {name: [] for _, name in psd_cols}

    for row in csv.reader(data_lines, delimiter=delim):
        if not row:
            continue
        first = row[0].strip()
        if not first or first.startswith("#"):
            continue
        f_val = _parse_float_cell(row, freq_col)
        if f_val is None:
            continue

        parsed_psds: dict[str, float] = {}
        valid_row = True
        for c_idx, c_name in psd_cols:
            p_val = _parse_float_cell(row, c_idx)
            if p_val is None:
                valid_row = False
                break
            parsed_psds[c_name] = p_val
        if not valid_row:
            continue

        freqs.append(f_val)
        for c_name, p_val in parsed_psds.items():
            col_series[c_name].append(p_val)

    if len(freqs) < 3:
        raise ValueError(
            f"Klipper PSD CSV for axis {axis} requires at least 3 numeric frequency rows (got {len(freqs)})."
        )

    sample_count = len(freqs)
    freq_arr = np.asarray(freqs, dtype=float)
    series_arrays = {name: np.maximum(np.asarray(vals, dtype=float), 0.0) for name, vals in col_series.items()}

    axis_col = f"psd_{axis.lower()}"
    selected_col: str | None = None
    for candidate_name in (axis_col, "psd_xyz", "psd"):
        if candidate_name in series_arrays and float(np.max(series_arrays[candidate_name])) > 0.0:
            selected_col = candidate_name
            break

    if selected_col is None:
        dominant_name = max(series_arrays, key=lambda k: float(np.max(series_arrays[k])))
        if float(np.max(series_arrays[dominant_name])) > 0.0:
            selected_col = dominant_name

    if selected_col is None:
        raise ValueError(f"Klipper PSD CSV for axis {axis} contains no positive PSD signal energy.")

    psd_arr = series_arrays[selected_col]
    order = np.argsort(freq_arr, kind="mergesort")
    freq_arr = freq_arr[order]
    psd_arr = psd_arr[order]

    # Deduplicate identical frequency bins (if any) by averaging
    unique_freqs, inverse = np.unique(freq_arr, return_inverse=True)
    if unique_freqs.size != freq_arr.size:
        avg_psd = np.zeros_like(unique_freqs, dtype=float)
        counts = np.zeros_like(unique_freqs, dtype=float)
        np.add.at(avg_psd, inverse, psd_arr)
        np.add.at(counts, inverse, 1.0)
        freq_arr = unique_freqs
        psd_arr = avg_psd / np.maximum(counts, 1.0)

    return ParsedAdxlData(
        axis=axis,
        source_format="klipper_psd_csv",
        freqs_hz=freq_arr,
        psd=psd_arr,
        sample_count=sample_count,
        selected_column=selected_col,
    )


def _compute_welch_nperseg(n_samples: int, fs_hz: float) -> int:
    """Klipper's power-of-two segment length, truncated for short captures."""
    from printsim.fea.psd_damping_reading import klipper_window_samples

    return min(n_samples, klipper_window_samples(fs_hz))


def _parse_raw_accel_rows(
    data_lines: list[str],
    cols: list[str],
    delim: str,
    axis: str,
    min_freq_hz: float,
) -> ParsedAdxlData:
    time_col_idx = next(i for i, c in enumerate(cols) if c in _TIME_COL_NAMES)
    time_scale = 1e-3 if cols[time_col_idx] in _TIME_MS_COL_NAMES else 1.0
    accel_cols = [(i, c) for i, c in enumerate(cols) if c in _ALL_ACCEL_COL_NAMES]

    times: list[float] = []
    col_series: dict[str, list[float]] = {name: [] for _, name in accel_cols}

    for row in csv.reader(data_lines, delimiter=delim):
        if not row:
            continue
        first = row[0].strip()
        if not first or first.startswith("#"):
            continue
        t_val = _parse_float_cell(row, time_col_idx)
        if t_val is None:
            continue

        parsed_acc: dict[str, float] = {}
        valid_row = True
        for c_idx, c_name in accel_cols:
            a_val = _parse_float_cell(row, c_idx)
            if a_val is None:
                valid_row = False
                break
            parsed_acc[c_name] = a_val
        if not valid_row:
            continue

        times.append(t_val * time_scale)
        for c_name, a_val in parsed_acc.items():
            col_series[c_name].append(a_val)

    if len(times) < 16:
        raise ValueError(
            f"Raw ADXL CSV for axis {axis} requires at least 16 time-series samples (got {len(times)})."
        )

    sample_count = len(times)
    t_arr = np.asarray(times, dtype=float)
    order = np.argsort(t_arr, kind="mergesort")
    t_arr = t_arr[order]
    dt_vals = np.diff(t_arr)
    pos_dt = dt_vals[dt_vals > 0.0]
    if pos_dt.size == 0:
        raise ValueError(f"Raw ADXL CSV for axis {axis} has non-increasing timestamps.")

    dt_med = float(np.median(pos_dt))
    fs_hz = 1.0 / dt_med
    if fs_hz <= 2.0 * max(min_freq_hz, 5.0):
        raise ValueError(
            f"Raw ADXL sample rate ({fs_hz:.2f} Hz) is too low for resonance analysis."
        )

    series_arrays = {
        name: np.asarray(vals, dtype=float)[order] for name, vals in col_series.items()
    }

    selected_col: str | None = None
    for candidate_name in _AXIS_ACCEL_CANDIDATES[axis] + ("accel", "acc", "a", "signal"):
        if candidate_name in series_arrays and float(np.std(series_arrays[candidate_name])) > 1e-9:
            selected_col = candidate_name
            break

    if selected_col is None:
        dominant_name = max(series_arrays, key=lambda k: float(np.std(series_arrays[k])))
        if float(np.std(series_arrays[dominant_name])) > 1e-12:
            selected_col = dominant_name

    if selected_col is None:
        raise ValueError(f"Raw ADXL CSV for axis {axis} contains no dynamic acceleration signal.")

    # Resample all available acceleration columns onto a uniform grid if timestamps
    # exhibit jitter or dropped SPI packets, then sum Welch PSDs across all axes
    # (matching Klipper shaper_calibrate.process_accelerometer_data).
    rel_dt_jitter = float(np.std(pos_dt)) / dt_med if pos_dt.size > 1 else 0.0
    if rel_dt_jitter > 0.15 or np.any(dt_vals <= 0.0):
        unique_t, unique_idx = np.unique(t_arr, return_index=True)
        if unique_t.size < 16:
            raise ValueError(f"Raw ADXL CSV for axis {axis} has insufficient unique timestamps.")
        uniform_t = np.arange(unique_t[0], unique_t[-1] + 0.25 * dt_med, dt_med, dtype=float)
        resampled_arrays = {
            name: np.interp(uniform_t, unique_t, arr[unique_idx])
            for name, arr in series_arrays.items()
        }
    else:
        resampled_arrays = series_arrays
        # A constant 3200 Hz logged with microsecond timestamps alternates
        # 312 and 313 µs. Use the full interval to avoid bias from timestamp rounding.
        fs_hz = (sample_count - 1) / float(t_arr[-1] - t_arr[0])

    n_sig = len(next(iter(resampled_arrays.values())))
    from scipy.signal import welch  # lazy: see module-level import note

    from printsim.fea.psd_damping_reading import KLIPPER_KAISER_BETA

    # Use the same symmetric Kaiser window as Klipper and the damping inversion.
    # A shorter capture still gives a useful spectrum, but cannot be de-windowed
    # with the nominal Klipper segment length.
    nperseg = _compute_welch_nperseg(n_sig, fs_hz)
    window = np.kaiser(nperseg, KLIPPER_KAISER_BETA)
    welch_freqs: np.ndarray | None = None
    psd_sum: np.ndarray | None = None
    for col_sig in resampled_arrays.values():
        col_freqs, col_psd = welch(
            col_sig,
            fs=fs_hz,
            window=window,
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
        )
        col_psd_pos = np.maximum(np.asarray(col_psd, dtype=float), 0.0)
        if welch_freqs is None:
            welch_freqs = np.asarray(col_freqs, dtype=float)
            psd_sum = col_psd_pos
        else:
            psd_sum = psd_sum + col_psd_pos

    assert welch_freqs is not None and psd_sum is not None

    # Klipper CalibrationData.normalize_to_frequencies(): divide by (f + 0.1) and
    # smoothly attenuate < 2*MIN_FREQ low-frequency drift.
    psd_norm = psd_sum / (welch_freqs + 0.1)
    min_f = max(float(min_freq_hz), 0.0)
    if min_f > 0.0:
        low_freqs = welch_freqs < 2.0 * min_f
        if np.any(low_freqs):
            psd_norm[low_freqs] *= np.exp(
                -((2.0 * min_f / (welch_freqs[low_freqs] + 0.1)) ** 2) + 1.0
            )

    return ParsedAdxlData(
        axis=axis,
        source_format="raw_accel_csv",
        freqs_hz=welch_freqs,
        psd=np.maximum(psd_norm, 0.0),
        sample_count=sample_count,
        selected_column=selected_col,
        sample_rate_hz=fs_hz,
    )


@dataclass
class ShaperFitPsd:
    """The PSD a firmware's SHAPER_CALIBRATE fits, read from a CSV the way its own script reads it."""

    freqs_hz: np.ndarray
    psd: np.ndarray
    source_format: SourceFormat
    column: str
    divided_by_frequency: bool  # True: divided here; False: the CSV already was (it carries shaper columns)
    sample_count: int = 0  # frequency rows read (PSD CSV) or time samples (raw log), before the band cut
    sample_rate_hz: float | None = None  # recoverable only for raw accelerometer logs


def _normalize_to_frequencies(freqs: np.ndarray, psd: np.ndarray, firmware: str) -> np.ndarray:
    """``CalibrationData.normalize_to_frequencies``: Klipper's, or Kalico's tanh low-frequency roll-off."""
    if firmware == "kalico":
        return psd * np.tanh(0.5 / MIN_FREQ_HZ * freqs) / (freqs + 0.1)
    out = psd / (freqs + 0.1)
    low = freqs < 2.0 * MIN_FREQ_HZ
    out[low] *= np.exp(-((2.0 * MIN_FREQ_HZ / (freqs[low] + 0.1)) ** 2) + 1.0)
    return out


def load_shaper_fit_psd(
    csv_text: str,
    firmware: str | None = None,
    max_freq_hz: float = KLIPPER_FIT_MAX_FREQ_HZ,
    axis: str = "X",
) -> ShaperFitPsd:
    """Read the PSD SHAPER_CALIBRATE fits from a Klipper/Kalico CSV or a raw accelerometer log.

    Mirrors ``scripts/calibrate_shaper.py``: from a resonances CSV it takes ``psd_xyz`` (the sum of
    all three axes, so cross-axis motion and a rotated sensor count), and divides by frequency
    unless the file already has shaper columns (SHAPER_CALIBRATE output, saved after that step:
    ``mzv(..)`` in older Klipper, ``shapers:`` then the shapers in current Klipper). TEST_RESONANCES
    output (``resonances_*.csv``) is saved before it, so it is divided here. A raw log's spectrum
    is summed over its accelerometer columns and divided the same way. The result is cut to
    ``[MIN_FREQ_HZ, max_freq_hz]``; the default is Klipper's own ``MAX_FREQ``. ``axis`` only names
    the axis in error messages.
    """
    from printsim.fea.klipper_shaper import normalize_shaper_firmware

    fw = normalize_shaper_firmware(firmware)
    if not csv_text or not csv_text.strip():
        raise ValueError(f"CSV input for axis {axis} is empty.")
    lines = csv_text.lstrip("\ufeff").splitlines()
    header_idx, cols, delim, source_format = _detect_csv_header(lines)
    data_lines = lines[header_idx + 1 :]
    sample_rate_hz = None
    if source_format == "klipper_psd_csv":
        freq_col = next(i for i, c in enumerate(cols) if c in _FREQ_COL_NAMES)
        psd_cols = {c: i for i, c in enumerate(cols) if _is_psd_col(c)}
        shaper_cols = [c for c in cols if c and c not in _FREQ_COL_NAMES and not _is_psd_col(c)]
        rows: list[tuple[float, dict[str, float]]] = []
        for row in csv.reader(data_lines, delimiter=delim):
            if not row or not row[0].strip() or row[0].strip().startswith("#"):
                continue
            f_val = _parse_float_cell(row, freq_col)
            if f_val is None:
                continue
            vals = {c: _parse_float_cell(row, i) for c, i in psd_cols.items()}
            if any(v is None for v in vals.values()):
                continue
            rows.append((f_val, vals))  # type: ignore[arg-type]
        if len(rows) < 3:
            raise ValueError(
                f"Klipper PSD CSV for axis {axis} requires at least 3 numeric frequency rows (got {len(rows)})."
            )
        sample_count = len(rows)
        rows.sort(key=lambda r: r[0])
        freqs = np.asarray([r[0] for r in rows], dtype=float)
        if "psd_xyz" in psd_cols:
            column = "psd_xyz"
            psd = np.asarray([r[1]["psd_xyz"] for r in rows], dtype=float)
        elif all(c in psd_cols for c in ("psd_x", "psd_y", "psd_z")):
            column = "psd_x+psd_y+psd_z"
            psd = np.asarray([r[1]["psd_x"] + r[1]["psd_y"] + r[1]["psd_z"] for r in rows], dtype=float)
        else:
            column = max(psd_cols, key=lambda c: max(r[1][c] for r in rows))
            psd = np.asarray([r[1][column] for r in rows], dtype=float)
        psd = np.maximum(psd, 0.0)
        divided = not shaper_cols
        if divided:
            psd = _normalize_to_frequencies(freqs, psd, fw)
    else:
        parsed = _parse_raw_accel_rows(data_lines, cols, delim, axis.strip().upper(), min_freq_hz=0.0)
        freqs = np.asarray(parsed.freqs_hz, dtype=float)
        # undo the plain 1/(f + 0.1) and apply the firmware's own normalization
        psd = _normalize_to_frequencies(freqs, np.asarray(parsed.psd, dtype=float) * (freqs + 0.1), fw)
        column = "sum of accelerometer axes"
        divided = True
        sample_count = parsed.sample_count
        sample_rate_hz = parsed.sample_rate_hz
    band = (freqs >= MIN_FREQ_HZ - 1e-9) & (freqs <= max_freq_hz + 1e-9)
    if int(np.sum(band)) < 3:
        raise ValueError(f"Axis {axis} CSV has fewer than 3 samples in [{MIN_FREQ_HZ}, {max_freq_hz}] Hz.")
    if float(np.max(psd[band])) <= 0.0:
        raise ValueError(f"Axis {axis} CSV has zero PSD signal energy within [{MIN_FREQ_HZ}, {max_freq_hz}] Hz.")
    return ShaperFitPsd(
        freqs_hz=freqs[band],
        psd=np.maximum(psd[band], 0.0),
        source_format=source_format,
        column=column,
        divided_by_frequency=divided,
        sample_count=int(sample_count),
        sample_rate_hz=sample_rate_hz,
    )


def measured_shaper_graph(
    fit_psd: ShaperFitPsd,
    axis: str = "X",
    firmware: str | None = None,
    scv: float = 5.0,
    shaper_ei_defs: str | None = None,
    max_smoothing_mm: float | None = None,
    shaketune_test_max_freq_hz: float | None = None,
    shaketune_fix_damping_bugs: bool = False,
) -> AxisShaperGraph:
    """The firmware's automatic shaper pick (with ZV readiness) on a PSD read by ``load_shaper_fit_psd``.

    ``shaper_ei_defs`` is the EI / 2HUMP_EI / 3HUMP_EI definition (None: the firmware rule's own).

    The one place a measured graph is built, so ``shaper_readiness_from_csv`` and the ADXL
    calibration report cannot disagree about the same CSV. ``max_smoothing_mm`` is the firmware's
    ``[resonance_tester] max_smoothing`` (None: no limit).
    """
    return calibrate_axis_shapers(
        axis=axis,
        primary_freq_hz=float(fit_psd.freqs_hz[int(np.argmax(fit_psd.psd))]),
        scv=scv,
        shaper_choice="auto",
        freqs_hz=fit_psd.freqs_hz,
        raw_psd=fit_psd.psd,
        shaper_firmware=firmware,
        include_step_response=False,
        shaper_ei_defs=shaper_ei_defs,
        max_smoothing_mm=max_smoothing_mm,
        shaketune_test_max_freq_hz=shaketune_test_max_freq_hz,
        shaketune_fix_damping_bugs=shaketune_fix_damping_bugs,
    )


def shaper_readiness_from_csv(
    csv_text: str,
    axis: str = "X",
    firmware: str | None = None,
    scv: float = 5.0,
    shaper_ei_defs: str | None = None,
    max_smoothing_mm: float | None = None,
) -> dict:
    """Firmware pick and ZV readiness for one measured axis, from its CSV (see ``load_shaper_fit_psd``)."""
    fit_psd = load_shaper_fit_psd(csv_text, firmware=firmware, axis=axis)
    graph = measured_shaper_graph(
        fit_psd, axis=axis, firmware=firmware, scv=scv, shaper_ei_defs=shaper_ei_defs, max_smoothing_mm=max_smoothing_mm
    )
    return {
        "axis": axis.upper(),
        "source_format": fit_psd.source_format,
        "column": fit_psd.column,
        "divided_by_frequency": fit_psd.divided_by_frequency,
        "peak_freq_hz": round(float(graph.peak_freq_hz), 2),
        "recommended_shaper": graph.recommended_shaper,
        "recommended_freq_hz": round(float(graph.recommended_freq_hz), 2),
        "recommended_max_accel_mm_s2": round(float(graph.recommended_max_accel_mm_s2), 0),
        "shaper_firmware": graph.shaper_firmware,
        "shaper_ei_defs": graph.shaper_ei_defs,
        "candidates": [
            {k: v for k, v in c.to_dict().items() if k != "attenuation_curve"} for c in graph.candidates
        ],
        "zv_readiness": graph.zv_readiness,
        **({"max_smoothing_mm": graph.max_smoothing_mm} if graph.max_smoothing_mm is not None else {}),
    }


def parse_adxl_csv(
    csv_text: str,
    axis: str = "X",
    min_freq_hz: float = MIN_FREQ_HZ,
) -> ParsedAdxlData:
    """Parse either a Klipper `TEST_RESONANCES` PSD CSV or a raw ADXL345 time-series CSV.

    For a PSD CSV this returns the axis column (``psd_x`` / ``psd_y``) as stored, not divided by
    frequency. That is not what SHAPER_CALIBRATE fits: the calibration report reads CSVs with
    ``load_shaper_fit_psd`` instead.
    """
    axis_norm = axis.strip().upper()
    if axis_norm not in ("X", "Y"):
        raise ValueError(f"axis must be 'X' or 'Y', got {axis!r}")
    if not csv_text or not csv_text.strip():
        raise ValueError(f"CSV input for axis {axis_norm} is empty.")

    lines = csv_text.lstrip("\ufeff").splitlines()
    header_idx, cols, delim, source_format = _detect_csv_header(lines)
    data_lines = lines[header_idx + 1 :]

    if source_format == "klipper_psd_csv":
        return _parse_klipper_psd_rows(data_lines, cols, delim, axis_norm)
    return _parse_raw_accel_rows(data_lines, cols, delim, axis_norm, min_freq_hz=min_freq_hz)


def _pearson_correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return 0.0
    std_a = float(np.std(a))
    std_b = float(np.std(b))
    if std_a < 1e-12 or std_b < 1e-12:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    if not math.isfinite(r):
        return 0.0
    return max(-1.0, min(1.0, r))


def compute_spectral_frac(
    freqs_hz: np.ndarray,
    measured_psd: np.ndarray,
    simulated_psd: np.ndarray,
    *,
    band_hz: tuple[float, float] = (25.0, 120.0),
) -> tuple[float, float, tuple[float, float]]:
    """Compute Frequency Response Assurance Criterion (FRAC) and amplitude NRMSE over a frequency band.

    Evaluates FRAC on amplitude spectra ``H(f) = sqrt(max(PSD(f), 0))`` so off-peak flanks and
    secondary resonances carry physical amplitude weight rather than squared-power suppression:

    .. math::

        \\mathrm{FRAC} = \\frac{(H_{\\text{exp}} \\cdot H_{\\text{sim}})^2}
                              {\\|H_{\\text{exp}}\\|_2^2 \\, \\|H_{\\text{sim}}\\|_2^2} \\in [0, 1]

    Also returns the peak-normalized amplitude NRMSE over the same band so bandwidth and peak
    broadening discrepancies are exposed directly alongside FRAC.
    """
    f = np.asarray(freqs_hz, dtype=float)
    pm = np.asarray(measured_psd, dtype=float)
    ps = np.asarray(simulated_psd, dtype=float)
    if f.size < 2 or pm.size != f.size or ps.size != f.size:
        return 0.0, 1.0, (float(band_hz[0]), float(band_hz[1]))

    lo_req, hi_req = float(band_hz[0]), float(band_hz[1])
    if hi_req <= lo_req:
        lo_req, hi_req = float(np.min(f)), float(np.max(f))
    mask = (f >= lo_req - 1e-9) & (f <= hi_req + 1e-9)
    if int(np.sum(mask)) < 3:
        mask = np.ones_like(f, dtype=bool)
    f_band = f[mask]
    eff_band = (float(np.min(f_band)), float(np.max(f_band)))

    hm = np.sqrt(np.maximum(pm[mask], 0.0))
    hs = np.sqrt(np.maximum(ps[mask], 0.0))
    nm2 = float(np.dot(hm, hm))
    ns2 = float(np.dot(hs, hs))
    if nm2 <= 1e-24 or ns2 <= 1e-24:
        return 0.0, 1.0, eff_band

    dot = float(np.dot(hm, hs))
    frac = max(0.0, min(1.0, (dot * dot) / (nm2 * ns2)))

    hm_norm = hm / max(float(np.max(hm)), 1e-12)
    hs_norm = hs / max(float(np.max(hs)), 1e-12)
    nrmse = float(np.sqrt(np.mean((hm_norm - hs_norm) ** 2)))
    if not math.isfinite(frac):
        frac = 0.0
    if not math.isfinite(nrmse):
        nrmse = 1.0
    return frac, nrmse, eff_band


def _build_axis_diagnostics(
    spec: PrinterSpec,
    axis: str,
    measured_peak_hz: float,
    simulated_peak_hz: float,
    peak_delta_hz: float,
    peak_error_pct: float,
    measured_damping: float,
    simulated_damping: float,
    measured_graph: AxisShaperGraph,
    simulated_graph: AxisShaperGraph,
    spectral_correlation: float,
    spectral_frac: float = 1.0,
    frac_band_hz: tuple[float, float] = (25.0, 120.0),
) -> tuple[list[str], list[str]]:
    """Generate physical root-cause diagnostics and actionable PrintSim/hardware adjustments."""
    diags: list[str] = []
    adjustments: list[str] = []

    belt = spec.gantry.belt
    pluck_hz = belt.pluck_freq_hz(150.0)

    if peak_error_pct < -10.0:
        diags.append(
            f"{axis}-axis measured peak ({measured_peak_hz:.1f} Hz) is {abs(peak_error_pct):.1f}% lower "
            f"than simulated ({simulated_peak_hz:.1f} Hz, {peak_delta_hz:+.1f} Hz): real machine has lower "
            f"effective stiffness or higher moving mass. Check belt tension / pluck frequency "
            f"(modeled {belt.pretension_n:.0f} N ≈ {pluck_hz:.0f} Hz on 150 mm span), linear rail preload/quality "
            f"(modeled {spec.gantry.rail_preload} / {spec.gantry.rail_quality}), or loose corner/XY-joint/motor-mount "
            f"fasteners (modeled '{spec.frame.corner_joint_type}', '{spec.gantry.bracket_material}')."
        )
        adjustments.append(
            f"[{axis}] Measure XY belt pluck frequency against {pluck_hz:.0f} Hz (150 mm span) and inspect "
            f"corner/XY-joint/motor fasteners; or lower gantry.belt.pretension_n / step down gantry.rail_preload "
            f"or frame.corner_joint_type in PrintSim if hardware tension is already at spec."
        )
    elif peak_error_pct > 10.0:
        diags.append(
            f"{axis}-axis measured peak ({measured_peak_hz:.1f} Hz) is {peak_error_pct:.1f}% higher "
            f"than simulated ({simulated_peak_hz:.1f} Hz, {peak_delta_hz:+.1f} Hz): real build is stiffer or lighter "
            f"than modeled. Likely tighter belt tension than {belt.pretension_n:.0f} N, stiffer/metal XY-joint or motor "
            f"brackets than '{spec.gantry.bracket_material}', stiffer structural panels/corner joints, or lighter "
            f"actual toolhead/gantry mass than {spec.toolhead.total_mass_g:.0f} g."
        )
        adjustments.append(
            f"[{axis}] Verify real belt tension is safely below {belt.max_working_tension_n:.0f} N working limit "
            f"and update gantry.belt.pretension_n, gantry.bracket_material, or toolhead.total_mass_g in PrintSim to match."
        )
    elif abs(peak_error_pct) >= 5.0:
        diags.append(
            f"{axis}-axis measured peak ({measured_peak_hz:.1f} Hz) has a minor {peak_error_pct:+.1f}% offset "
            f"vs simulated ({simulated_peak_hz:.1f} Hz): check fine belt tension balance, carriage preload "
            f"({spec.gantry.rail_preload}), and umbilical/wiring mass on toolhead."
        )
        adjustments.append(
            f"[{axis}] Fine-tune gantry.belt.pretension_n (~{belt.pretension_n:.0f} N) or toolhead.total_mass_g "
            f"to close the {abs(peak_delta_hz):.1f} Hz gap."
        )
    else:
        diags.append(
            f"{axis}-axis resonance frequency matches digital twin closely ({measured_peak_hz:.1f} Hz measured "
            f"vs {simulated_peak_hz:.1f} Hz simulated, {peak_error_pct:+.1f}% error)."
        )

    zeta_diff = measured_damping - simulated_damping
    if zeta_diff >= 0.015:
        diags.append(
            f"{axis}-axis measured damping (zeta={measured_damping:.4f}) is noticeably higher than simulated "
            f"({simulated_damping:.4f}, {zeta_diff:+.4f}): likely extra dissipation from frame feet "
            f"('{spec.frame.feet_type}'), enclosure panel foam seals, tight linear rail wipers/heavy grease, "
            f"or extrusion cavity fill ('{spec.frame.extrusion_filling}'). Verify rail carriages glide smoothly without binding."
        )
        adjustments.append(
            f"[{axis}] Check rail seal drag/grease viscosity and enclosure panel foam seals; update frame.feet_type "
            f"or frame.extrusion_filling in PrintSim if benchtop/panel damping exceeds baseline."
        )
    elif zeta_diff <= -0.015:
        diags.append(
            f"{axis}-axis measured damping (zeta={measured_damping:.4f}) is noticeably lower than simulated "
            f"({simulated_damping:.4f}, {zeta_diff:+.4f}): sharp lightly-damped resonance peak typical of "
            f"rigid bench mounting, bare unsealed panels/extrusions, or lightly-lubricated rail seals."
        )
        adjustments.append(
            f"[{axis}] Sharp resonance peak: consider panel foam tape or MZV/EI shaper for wider frequency "
            f"robustness (or hula_feet/sorbothane_50d/paver_on_foam when mount modes couple near the axis peak); "
            f"or set frame.feet_type='rigid_bolted' in PrintSim."
        )

    # Flag sub-25 Hz whole-printer mount/table sway peaks on toolhead ADXL CSVs so users don't
    # mistake desk/foot motion (where nozzle and bed move together) for a soft structural frame.
    freqs_arr = np.asarray(measured_graph.freqs_hz, dtype=float)
    psd_arr = np.asarray(measured_graph.raw_psd, dtype=float)
    if freqs_arr.size >= 5 and psd_arr.size == freqs_arr.size:
        max_psd = float(np.max(psd_arr))
        if max_psd > 0.0:
            if 5.0 <= measured_peak_hz <= 25.0:
                diags.append(
                    f"{axis}-axis dominant peak at {measured_peak_hz:.1f} Hz sits in the whole-printer "
                    "mount/table sway band (5-25 Hz): a toolhead accelerometer reads absolute chassis "
                    "motion even when nozzle and bed move together — do not mistake desk/foot wobble for a soft frame."
                )
                adjustments.append(
                    f"[{axis}] Set frame.feet_type ('hula_feet', 'sorbothane_50d', 'paver_on_foam', or "
                    "'rubber_feet') and frame.bench_surface ('wood_desk', 'light_table') in PrintSim rather "
                    "than softening frame/belt stiffness to chase a sub-25 Hz mount peak."
                )
            elif measured_peak_hz > 25.0:
                low_mask = (freqs_arr >= 5.0) & (freqs_arr <= 25.0)
                if np.any(low_mask):
                    low_indices = np.flatnonzero(low_mask)
                    low_rel_idx = int(np.argmax(psd_arr[low_indices]))
                    low_i = int(low_indices[low_rel_idx])
                    low_psd = float(psd_arr[low_i])
                    low_hz = float(freqs_arr[low_i])
                    ratio = low_psd / max_psd
                    main_i = int(np.argmax(psd_arr))
                    valley_ok = False
                    if low_i < main_i and (main_i - low_i) >= 2:
                        valley = float(np.min(psd_arr[low_i : main_i + 1]))
                        valley_ok = valley <= 0.70 * low_psd
                    if ratio >= 0.15 and valley_ok:
                        diags.append(
                            f"{axis}-axis CSV shows a secondary low-frequency peak at {low_hz:.1f} Hz "
                            f"({100.0 * ratio:.0f}% of the main {measured_peak_hz:.1f} Hz peak) — typical of "
                            "whole-printer foot/table rocking on a toolhead accelerometer (nozzle and bed move "
                            "together, causing minimal print ringing)."
                        )
                        if (
                            spec.frame.feet_type == "rigid_bolted"
                            and getattr(spec.frame, "bench_surface", "rigid") == "rigid"
                        ):
                            adjustments.append(
                                f"[{axis}] Set frame.feet_type and frame.bench_surface in PrintSim to match "
                                f"your feet/table so the digital twin predicts this {low_hz:.1f} Hz mount mode."
                            )

    if spectral_correlation < 0.70:
        if abs(peak_error_pct) <= 10.0:
            diags.append(
                f"{axis}-axis spectral curve correlation is low (r={spectral_correlation:.2f}, FRAC={spectral_frac:.2f} "
                f"over {frac_band_hz[0]:.0f}-{frac_band_hz[1]:.0f} Hz): secondary peaks or "
                f"broad/split modal energy detected (e.g. panel drum vibration, umbilical slap, or belt-span asymmetry)."
            )
            adjustments.append(
                f"[{axis}] Inspect secondary peaks in the PSD overlay (panels, Z-rails, toolhead umbilical) and prefer "
                f"MZV/EI over ZV if multiple modes sit within +/-15 Hz."
            )
        else:
            diags.append(
                f"{axis}-axis spectral curve correlation is low (r={spectral_correlation:.2f}, FRAC={spectral_frac:.2f}), "
                f"primarily driven by the {peak_delta_hz:+.1f} Hz primary resonance shift (and any secondary structural/panel modes)."
            )
    elif spectral_frac < 0.85:
        diags.append(
            f"{axis}-axis broadband resonance-band FRAC is below the 0.85 fidelity gate "
            f"(FRAC={spectral_frac:.2f} over {frac_band_hz[0]:.0f}-{frac_band_hz[1]:.0f} Hz despite r={spectral_correlation:.2f}): "
            "off-peak bandwidth, damping skirt, or secondary modal energy differs from the digital twin."
        )

    if (
        measured_graph.recommended_shaper != simulated_graph.recommended_shaper
        or abs(measured_graph.recommended_max_accel_mm_s2 - simulated_graph.recommended_max_accel_mm_s2)
        > 0.15 * max(simulated_graph.recommended_max_accel_mm_s2, 100.0)
    ):
        diags.append(
            f"{axis}-axis shaper recommendation differs: measured recommends {measured_graph.recommended_shaper} "
            f"@ {measured_graph.recommended_freq_hz:.1f} Hz ({measured_graph.recommended_max_accel_mm_s2:.0f} mm/s^2) "
            f"vs simulated {simulated_graph.recommended_shaper} @ {simulated_graph.recommended_freq_hz:.1f} Hz "
            f"({simulated_graph.recommended_max_accel_mm_s2:.0f} mm/s^2)."
        )

    return diags, adjustments


def _prepare_measured_axis(
    spec: PrinterSpec,
    axis: str,
    csv_text: str,
    max_freq_hz: float,
) -> _MeasuredAxisContext:
    # The whole measured side (peak, damping, overlay, shaper pick, fit loss) is the PSD
    # SHAPER_CALIBRATE fits: ``psd_xyz`` divided by frequency, as the simulated graph models it
    # (``synthesize_axis_psd``) and as the shaper benchmark's measured picks were made.
    firmware = spec.kinematics.shaper_firmware
    fit_psd = load_shaper_fit_psd(csv_text, firmware=firmware, max_freq_hz=max_freq_hz, axis=axis)
    meas_graph = measured_shaper_graph(
        fit_psd,
        axis=axis,
        firmware=firmware,
        scv=spec.kinematics.square_corner_velocity_mm_s,
        shaper_ei_defs=spec.kinematics.shaper_ei_defs,
        max_smoothing_mm=spec.kinematics.shaper_max_smoothing_mm,
        shaketune_test_max_freq_hz=spec.kinematics.shaketune_test_max_freq_hz,
        shaketune_fix_damping_bugs=bool(spec.kinematics.shaketune_fix_damping_bugs),
    )
    return _MeasuredAxisContext(
        axis=axis,
        fit_psd=fit_psd,
        meas_freqs_band=fit_psd.freqs_hz,
        meas_psd_band=fit_psd.psd,
        measured_damping=float(meas_graph.damping_ratio),
        meas_graph=meas_graph,
        zv_readiness=meas_graph.zv_readiness,
    )


def _collect_measured_contexts(
    spec: PrinterSpec,
    axis_x_csv: str | None,
    axis_y_csv: str | None,
    max_freq_hz: float,
) -> dict[str, _MeasuredAxisContext]:
    has_x = bool(axis_x_csv and axis_x_csv.strip())
    has_y = bool(axis_y_csv and axis_y_csv.strip())
    if not has_x and not has_y:
        raise ValueError("Provide at least one measured CSV string (`axis_x_csv` and/or `axis_y_csv`).")
    if max_freq_hz < 20.0:
        raise ValueError(f"max_freq_hz must be >= 20.0 Hz, got {max_freq_hz}")

    contexts: dict[str, _MeasuredAxisContext] = {}
    if has_x and axis_x_csv is not None:
        contexts["X"] = _prepare_measured_axis(spec, "X", axis_x_csv, max_freq_hz)
    if has_y and axis_y_csv is not None:
        contexts["Y"] = _prepare_measured_axis(spec, "Y", axis_y_csv, max_freq_hz)
    return contexts


def _sim_peak_within_band(
    sim_graph: AxisShaperGraph,
    max_freq_hz: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    sim_mask = sim_graph.freqs_hz <= max_freq_hz + 1e-9
    grid_freqs = sim_graph.freqs_hz[sim_mask]
    sim_psd_grid = sim_graph.raw_psd[sim_mask]
    if grid_freqs.size < 3:
        raise ValueError(f"max_freq_hz={max_freq_hz} yields fewer than 3 simulated frequency bins.")

    simulated_peak_hz = (
        float(sim_graph.peak_freq_hz)
        if sim_graph.peak_freq_hz <= max_freq_hz + 1e-9
        else float(grid_freqs[int(np.argmax(sim_psd_grid))])
    )
    return simulated_peak_hz, grid_freqs, sim_psd_grid


def _build_axis_result_from_context(
    spec: PrinterSpec,
    ctx: _MeasuredAxisContext,
    sim_graph: AxisShaperGraph,
    max_freq_hz: float,
    *,
    sim_rec: Any = None,
) -> tuple[AxisCalibrationResult, list[str]]:
    from printsim.fea.psd_damping_reading import (
        ACCELEROMETER_RATE_HZ,
        KLIPPER_TEST_MAX_FREQ_HZ,
        damping_ratio_from_reading,
        klipper_bin_hz,
    )

    simulated_peak_hz, grid_freqs, sim_psd_grid = _sim_peak_within_band(sim_graph, max_freq_hz)

    meas_psd_interp = np.interp(grid_freqs, ctx.meas_freqs_band, ctx.meas_psd_band, left=0.0, right=0.0)
    meas_peak_grid = float(np.max(meas_psd_interp))
    sim_peak_grid = float(np.max(sim_psd_grid))
    meas_norm = meas_psd_interp / max(meas_peak_grid, 1e-12)
    sim_norm = sim_psd_grid / max(sim_peak_grid, 1e-12)

    measured_peak_hz = float(ctx.meas_graph.peak_freq_hz)
    peak_delta_hz = measured_peak_hz - simulated_peak_hz
    peak_error_pct = (peak_delta_hz / max(simulated_peak_hz, 1e-6)) * 100.0
    spectral_corr = _pearson_correlation(meas_norm, sim_norm)
    frac_hi = max(100.0, min(120.0, float(max_freq_hz)))
    spectral_frac, spectral_band_nrmse, frac_band_hz = compute_spectral_frac(
        grid_freqs,
        meas_norm,
        sim_norm,
        band_hz=(25.0, frac_hi),
    )

    st_max = getattr(spec.kinematics, "shaketune_test_max_freq_hz", None)
    test_max_freq_hz = (
        float(st_max)
        if st_max is not None and float(st_max) > 0.0
        else KLIPPER_TEST_MAX_FREQ_HZ
    )
    fs = ctx.fit_psd.sample_rate_hz
    measured_damping_true = None
    if fs is None or math.isclose(float(ctx.meas_freqs_band[1] - ctx.meas_freqs_band[0]), klipper_bin_hz(fs)):
        measured_damping_true = damping_ratio_from_reading(
            ctx.measured_damping,
            measured_peak_hz,
            "half_power",
            test_max_freq_hz=test_max_freq_hz,
            sample_rate_hz=fs if fs is not None else ACCELEROMETER_RATE_HZ,
        )
    rec_zeta = float(getattr(sim_rec, "damping_ratio", 0.0) or 0.0) if sim_rec is not None else 0.0
    if rec_zeta > 0.0:
        simulated_damping_true: float | None = rec_zeta
    else:
        simulated_damping_true = damping_ratio_from_reading(
            float(sim_graph.damping_ratio),
            simulated_peak_hz,
            "half_power",
            test_max_freq_hz=test_max_freq_hz,
        )

    diags, adjustments = _build_axis_diagnostics(
        spec=spec,
        axis=ctx.axis,
        measured_peak_hz=measured_peak_hz,
        simulated_peak_hz=simulated_peak_hz,
        peak_delta_hz=peak_delta_hz,
        peak_error_pct=peak_error_pct,
        measured_damping=ctx.measured_damping,
        simulated_damping=float(sim_graph.damping_ratio),
        measured_graph=ctx.meas_graph,
        simulated_graph=sim_graph,
        spectral_correlation=spectral_corr,
        spectral_frac=spectral_frac,
        frac_band_hz=frac_band_hz,
    )

    result = AxisCalibrationResult(
        axis=ctx.axis,
        source_format=ctx.fit_psd.source_format,
        freqs_hz=[float(v) for v in grid_freqs],
        measured_psd_norm=[float(v) for v in meas_norm],
        simulated_psd_norm=[float(v) for v in sim_norm],
        measured_peak_hz=measured_peak_hz,
        simulated_peak_hz=simulated_peak_hz,
        peak_delta_hz=peak_delta_hz,
        peak_error_pct=peak_error_pct,
        measured_damping_ratio=ctx.measured_damping,
        simulated_damping_ratio=float(sim_graph.damping_ratio),
        measured_shaper=ctx.meas_graph.recommended_shaper,
        measured_shaper_freq_hz=float(ctx.meas_graph.recommended_freq_hz),
        measured_max_accel_mm_s2=float(ctx.meas_graph.recommended_max_accel_mm_s2),
        simulated_shaper=sim_graph.recommended_shaper,
        simulated_shaper_freq_hz=float(sim_graph.recommended_freq_hz),
        simulated_max_accel_mm_s2=float(sim_graph.recommended_max_accel_mm_s2),
        spectral_correlation=spectral_corr,
        sample_count=ctx.fit_psd.sample_count,
        diagnostics=diags,
        zv_readiness=ctx.zv_readiness,
        measured_psd_column=ctx.fit_psd.column,
        measured_psd_divided_by_frequency=ctx.fit_psd.divided_by_frequency,
        measured_damping_ratio_true=measured_damping_true,
        simulated_damping_ratio_true=simulated_damping_true,
        spectral_frac=spectral_frac,
        spectral_band_nrmse=spectral_band_nrmse,
        frac_band_hz=frac_band_hz,
    )
    return result, adjustments


def _build_report_from_contexts(
    spec: PrinterSpec,
    modal_res: ModalResult,
    contexts: dict[str, _MeasuredAxisContext],
    max_freq_hz: float,
) -> AdxlCalibrationReport:
    axes_out: dict[str, AxisCalibrationResult] = {}
    all_adjustments: list[str] = []

    for ax_key, ctx in contexts.items():
        sim_graph = modal_res.shaper_graph_x if ax_key == "X" else modal_res.shaper_graph_y
        sim_rec = modal_res.shaper_x if ax_key == "X" else modal_res.shaper_y
        if sim_graph is None:
            raise RuntimeError(f"Modal FEA did not produce shaper_graph_{ax_key.lower()}.")
        res_ax, adj_ax = _build_axis_result_from_context(
            spec, ctx, sim_graph, max_freq_hz, sim_rec=sim_rec
        )
        axes_out[ax_key] = res_ax
        all_adjustments.extend(adj_ax)

    dedup_adjustments: list[str] = []
    seen: set[str] = set()
    for item in all_adjustments:
        if item not in seen:
            seen.add(item)
            dedup_adjustments.append(item)
    if not dedup_adjustments:
        dedup_adjustments.append(
            "Digital twin matches measured ADXL345 resonance within 5%; apply the recommended Klipper shaper settings directly."
        )

    axis_snippets = [
        (
            f"{ax}: {res.measured_peak_hz:.1f} Hz meas vs {res.simulated_peak_hz:.1f} Hz sim "
            f"({res.peak_error_pct:+.1f}%, r={res.spectral_correlation:.2f}, "
            f"rec {res.measured_shaper} @ {res.measured_max_accel_mm_s2:.0f} mm/s^2)"
        )
        for ax, res in axes_out.items()
    ]
    mean_abs_err = sum(abs(r.peak_error_pct) for r in axes_out.values()) / len(axes_out)
    fit_quality = (
        "excellent"
        if mean_abs_err <= 5.0
        else ("moderate" if mean_abs_err <= 10.0 else "divergent")
    )
    overall_summary = (
        f"{spec.name} ADXL345 calibration ({fit_quality} fit, mean |err|={mean_abs_err:.1f}%): "
        + " | ".join(axis_snippets)
    )

    return AdxlCalibrationReport(
        printer_name=spec.name,
        axes=axes_out,
        overall_summary=overall_summary,
        recommended_adjustments=dedup_adjustments,
    )


def calibrate_printer_against_adxl(
    spec: PrinterSpec,
    axis_x_csv: str | None = None,
    axis_y_csv: str | None = None,
    max_freq_hz: float = 200.0,
) -> AdxlCalibrationReport:
    """Compare real Klipper ADXL345 / Shake&Tune CSV measurements against PrintSim FEA PSDs."""
    contexts = _collect_measured_contexts(spec, axis_x_csv, axis_y_csv, max_freq_hz)
    modal_res = solve_modal_fea(build_assembly(spec))
    return _build_report_from_contexts(spec, modal_res, contexts, max_freq_hz)


def _score_modal_against_contexts(
    modal_res: ModalResult,
    contexts: dict[str, _MeasuredAxisContext],
    max_freq_hz: float,
    tension_n: float,
    orig_tension_n: float,
) -> tuple[float, float]:
    """Compute inverse-fit loss and mean absolute peak frequency error (%) across supplied axes."""
    peak_errs: list[float] = []
    shaper_errs: list[float] = []
    for ax_key, ctx in contexts.items():
        sim_graph = modal_res.shaper_graph_x if ax_key == "X" else modal_res.shaper_graph_y
        if sim_graph is None:
            raise RuntimeError(f"Modal FEA did not produce shaper_graph_{ax_key.lower()}.")
        sim_peak_hz, _, _ = _sim_peak_within_band(sim_graph, max_freq_hz)
        meas_peak_hz = float(ctx.meas_graph.peak_freq_hz)
        peak_err_pct = ((meas_peak_hz - sim_peak_hz) / max(sim_peak_hz, 1e-6)) * 100.0

        sim_shaper_hz = float(sim_graph.recommended_freq_hz)
        meas_shaper_hz = float(ctx.meas_graph.recommended_freq_hz)
        shaper_err_pct = ((meas_shaper_hz - sim_shaper_hz) / max(sim_shaper_hz, 1e-6)) * 100.0

        peak_errs.append(peak_err_pct)
        shaper_errs.append(shaper_err_pct)

    n_axes = len(contexts)
    mean_peak_sq = sum(e * e for e in peak_errs) / n_axes
    mean_shaper_sq = sum(e * e for e in shaper_errs) / n_axes
    reg_penalty = 0.02 * (((tension_n - orig_tension_n) / max(orig_tension_n, 10.0)) ** 2)
    loss = mean_peak_sq + 0.25 * mean_shaper_sq + reg_penalty
    mean_abs_err = sum(abs(e) for e in peak_errs) / n_axes
    return loss, mean_abs_err


def _build_fit_changes(
    orig_spec: PrinterSpec,
    fitted_spec: PrinterSpec,
    axes_label: str,
    locked_params: Mapping[str, float | str] | None = None,
) -> list[AdxlFitChange]:
    locked = locked_params or {}
    changes: list[AdxlFitChange] = []
    if fitted_spec.frame.corner_joint_type != orig_spec.frame.corner_joint_type:
        changes.append(
            AdxlFitChange(
                field=_PARAM_CORNER_JOINT,
                label="Frame Corner Joint",
                before=str(orig_spec.frame.corner_joint_type),
                after=str(fitted_spec.frame.corner_joint_type),
                reason=(
                    "Locked to user-measured value via fixed_params"
                    if _PARAM_CORNER_JOINT in locked
                    else f"Adjusted frame corner joint stiffness to match measured {axes_label} structural resonance"
                ),
            )
        )
    if fitted_spec.gantry.rail_preload != orig_spec.gantry.rail_preload:
        changes.append(
            AdxlFitChange(
                field=_PARAM_RAIL_PRELOAD,
                label="Rail Carriage Preload",
                before=str(orig_spec.gantry.rail_preload),
                after=str(fitted_spec.gantry.rail_preload),
                reason=(
                    "Locked to user-measured value via fixed_params"
                    if _PARAM_RAIL_PRELOAD in locked
                    else f"Adjusted linear carriage preload class to match measured {axes_label} resonance"
                ),
            )
        )
    if fitted_spec.gantry.rail_quality != orig_spec.gantry.rail_quality:
        changes.append(
            AdxlFitChange(
                field=_PARAM_RAIL_QUALITY,
                label="Linear Rail Quality",
                before=str(orig_spec.gantry.rail_quality),
                after=str(fitted_spec.gantry.rail_quality),
                reason=(
                    "Locked to user-measured value via fixed_params"
                    if _PARAM_RAIL_QUALITY in locked
                    else f"Adjusted linear rail ball-sharing stiffness grade to match measured {axes_label} resonance"
                ),
            )
        )
    orig_t = float(orig_spec.gantry.belt.pretension_n)
    fit_t = float(fitted_spec.gantry.belt.pretension_n)
    if abs(fit_t - orig_t) >= 0.1:
        changes.append(
            AdxlFitChange(
                field=_PARAM_TENSION,
                label="Belt Tension (N)",
                before=round(orig_t, 2),
                after=round(fit_t, 2),
                reason=(
                    "Locked to user-measured value via fixed_params"
                    if _PARAM_TENSION in locked
                    else f"Matched measured {axes_label} resonance peak and shaper frequency"
                ),
            )
        )
    orig_m = float(orig_spec.toolhead.total_mass_g)
    fit_m = float(fitted_spec.toolhead.total_mass_g)
    if abs(fit_m - orig_m) >= 0.1:
        changes.append(
            AdxlFitChange(
                field=_PARAM_TOOLHEAD_MASS,
                label="Toolhead Mass (g)",
                before=round(orig_m, 2),
                after=round(fit_m, 2),
                reason="Locked to user-measured value via fixed_params",
            )
        )
    if fitted_spec.gantry.bracket_material != orig_spec.gantry.bracket_material:
        changes.append(
            AdxlFitChange(
                field=_PARAM_BRACKET_MATERIAL,
                label="Gantry Bracket Material",
                before=str(orig_spec.gantry.bracket_material),
                after=str(fitted_spec.gantry.bracket_material),
                reason="Locked to user-measured value via fixed_params",
            )
        )
    return changes


@dataclass
class _MeasurementConditionContext:
    """Parsed measurement condition (ADXL CSVs and/or static stiffness) reused across evaluations."""

    label: str
    toolhead_rel_pos: tuple[float, float, float]
    toolhead_mass_delta_g: float
    contexts: dict[str, _MeasuredAxisContext]
    static_stiffness_x_n_per_mm: float | None = None
    static_stiffness_y_n_per_mm: float | None = None


@dataclass
class _EvalRecord:
    """Cached multi-condition evaluation record for one parameter vector."""

    total_loss: float
    data_loss: float
    primary_mean_abs_err_pct: float
    primary_signed_err_pct: float
    all_modal_signed_err_pct: float
    primary_modal: ModalResult
    cand_spec: PrinterSpec
    tension_n: float
    rail_quality: RailQualityType
    rail_preload: RailPreloadType
    corner_joint: CornerJointType
    axis_peaks_hz: dict[str, float]
    obs_vector: np.ndarray


def _validate_rel_pos(pos: tuple[float, float, float]) -> tuple[float, float, float]:
    if len(pos) != 3:
        raise ValueError(f"toolhead_rel_pos must have 3 elements, got {pos!r}")
    out = tuple(float(v) for v in pos)
    if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in out):
        raise ValueError(f"toolhead_rel_pos coordinates must be finite values in [0, 1], got {pos!r}")
    return (out[0], out[1], out[2])


def _apply_fixed_params(
    spec: PrinterSpec,
    fixed_params: Mapping[str, float | str | None] | Sequence[str] | set[str] | None,
) -> tuple[PrinterSpec, dict[str, float | str], bool]:
    """Validate and apply user-locked measured parameters onto a copy of ``spec``.

    Returns ``(working_spec, locked_canonical_map, spec_was_modified)``.
    """
    working = spec.model_copy(deep=True)
    if fixed_params is None:
        return working, {}, False

    if isinstance(fixed_params, Mapping):
        items: list[tuple[str, float | str | None]] = list(fixed_params.items())
    elif isinstance(fixed_params, (str, bytes)):
        raise ValueError("fixed_params must be a mapping or sequence of parameter names, not a bare string.")
    else:
        items = [(str(k), None) for k in fixed_params]

    locked: dict[str, float | str] = {}
    modified = False
    for raw_key, raw_val in items:
        norm_key = _FIXED_PARAM_ALIASES.get(str(raw_key).strip())
        if norm_key is None:
            allowed = ", ".join(sorted(set(_FIXED_PARAM_ALIASES.values())))
            raise ValueError(f"Unsupported fixed_params key {raw_key!r}. Supported parameters: {allowed}.")

        if norm_key == _PARAM_TENSION:
            if raw_val is None:
                val_f = float(working.gantry.belt.pretension_n)
            else:
                val_f = float(raw_val)
                if not math.isfinite(val_f) or val_f <= 0.0:
                    raise ValueError(f"fixed_params[{raw_key!r}] must be a positive finite number, got {raw_val!r}")
                if abs(val_f - float(working.gantry.belt.pretension_n)) > 1e-9:
                    modified = True
                working.gantry.belt.pretension_n = val_f
            locked[norm_key] = val_f
        elif norm_key == _PARAM_CORNER_JOINT:
            if raw_val is None:
                val_cj = working.frame.corner_joint_type
            else:
                val_s = str(raw_val)
                if val_s not in _FIT_CORNER_JOINTS:
                    raise ValueError(
                        f"fixed_params[{raw_key!r}] must be one of {_FIT_CORNER_JOINTS}, got {raw_val!r}"
                    )
                val_cj = val_s  # type: ignore[assignment]
                if val_cj != working.frame.corner_joint_type:
                    modified = True
                working.frame.corner_joint_type = val_cj
            locked[norm_key] = str(val_cj)
        elif norm_key == _PARAM_RAIL_PRELOAD:
            if raw_val is None:
                val_rp = working.gantry.rail_preload
            else:
                val_s = str(raw_val)
                if val_s not in _FIT_RAIL_PRELOADS:
                    raise ValueError(
                        f"fixed_params[{raw_key!r}] must be one of {_FIT_RAIL_PRELOADS}, got {raw_val!r}"
                    )
                val_rp = val_s  # type: ignore[assignment]
                if val_rp != working.gantry.rail_preload:
                    modified = True
                working.gantry.rail_preload = val_rp
            locked[norm_key] = str(val_rp)
        elif norm_key == _PARAM_RAIL_QUALITY:
            if raw_val is None:
                val_rq = working.gantry.rail_quality
            else:
                val_s = str(raw_val)
                if val_s not in _FIT_RAIL_QUALITIES:
                    raise ValueError(
                        f"fixed_params[{raw_key!r}] must be one of {_FIT_RAIL_QUALITIES}, got {raw_val!r}"
                    )
                val_rq = val_s  # type: ignore[assignment]
                if val_rq != working.gantry.rail_quality:
                    modified = True
                working.gantry.rail_quality = val_rq
            locked[norm_key] = str(val_rq)
        elif norm_key == _PARAM_TOOLHEAD_MASS:
            if raw_val is None:
                val_m = float(working.toolhead.total_mass_g)
            else:
                val_m = float(raw_val)
                if not math.isfinite(val_m) or val_m <= 1.0:
                    raise ValueError(f"fixed_params[{raw_key!r}] must be > 1.0 g, got {raw_val!r}")
                if abs(val_m - float(working.toolhead.total_mass_g)) > 1e-9:
                    modified = True
                working.toolhead.total_mass_g = val_m
            locked[norm_key] = val_m
        elif norm_key == _PARAM_BRACKET_MATERIAL:
            if raw_val is None:
                val_bm = str(working.gantry.bracket_material)
            else:
                val_bm = str(raw_val).strip()
                if not val_bm:
                    raise ValueError(f"fixed_params[{raw_key!r}] must be a non-empty material id.")
                if val_bm != working.gantry.bracket_material:
                    modified = True
                working.gantry.bracket_material = val_bm
            locked[norm_key] = val_bm

    return working, locked, modified


def _prepare_extra_conditions(
    spec: PrinterSpec,
    extra_measurements: Sequence[AdxlMeasurementCondition] | None,
    max_freq_hz: float,
) -> list[_MeasurementConditionContext]:
    if not extra_measurements:
        return []
    prepared: list[_MeasurementConditionContext] = []
    for idx, cond in enumerate(extra_measurements):
        pos = _validate_rel_pos(cond.toolhead_rel_pos)
        delta_g = float(cond.toolhead_mass_delta_g)
        if not math.isfinite(delta_g):
            raise ValueError(f"extra_measurements[{idx}].toolhead_mass_delta_g must be finite.")
        if float(spec.toolhead.total_mass_g) + delta_g <= 1.0:
            raise ValueError(
                f"extra_measurements[{idx}].toolhead_mass_delta_g ({delta_g} g) leaves non-positive toolhead mass."
            )

        sx = cond.static_stiffness_x_n_per_mm
        sy = cond.static_stiffness_y_n_per_mm
        if sx is not None and (not math.isfinite(float(sx)) or float(sx) <= 0.0):
            raise ValueError(f"extra_measurements[{idx}].static_stiffness_x_n_per_mm must be positive finite.")
        if sy is not None and (not math.isfinite(float(sy)) or float(sy) <= 0.0):
            raise ValueError(f"extra_measurements[{idx}].static_stiffness_y_n_per_mm must be positive finite.")

        has_x = bool(cond.axis_x_csv and cond.axis_x_csv.strip())
        has_y = bool(cond.axis_y_csv and cond.axis_y_csv.strip())
        if not has_x and not has_y and sx is None and sy is None:
            raise ValueError(
                f"extra_measurements[{idx}] must supply at least one CSV or static stiffness reading."
            )

        ctx_map: dict[str, _MeasuredAxisContext] = {}
        if has_x and cond.axis_x_csv is not None:
            ctx_map["X"] = _prepare_measured_axis(spec, "X", cond.axis_x_csv, max_freq_hz)
        if has_y and cond.axis_y_csv is not None:
            ctx_map["Y"] = _prepare_measured_axis(spec, "Y", cond.axis_y_csv, max_freq_hz)

        label = cond.label.strip() or f"condition_{idx + 2}"
        prepared.append(
            _MeasurementConditionContext(
                label=label,
                toolhead_rel_pos=pos,
                toolhead_mass_delta_g=delta_g,
                contexts=ctx_map,
                static_stiffness_x_n_per_mm=float(sx) if sx is not None else None,
                static_stiffness_y_n_per_mm=float(sy) if sy is not None else None,
            )
        )
    return prepared


def _param_value_from_record(rec: _EvalRecord, param: str) -> float | str:
    if param == _PARAM_TENSION:
        return rec.tension_n
    if param == _PARAM_CORNER_JOINT:
        return rec.corner_joint
    if param == _PARAM_RAIL_PRELOAD:
        return rec.rail_preload
    if param == _PARAM_RAIL_QUALITY:
        return rec.rail_quality
    raise ValueError(f"Unknown fit parameter: {param!r}")


def _discrete_domain(param: str) -> tuple[str, ...]:
    if param == _PARAM_CORNER_JOINT:
        return _FIT_CORNER_JOINTS
    if param == _PARAM_RAIL_PRELOAD:
        return _FIT_RAIL_PRELOADS
    if param == _PARAM_RAIL_QUALITY:
        return _FIT_RAIL_QUALITIES
    raise ValueError(f"Not a discrete fit parameter: {param!r}")


def _pick_second_probe_position(primary_pos: tuple[float, float, float]) -> tuple[float, float, float]:
    """Select an off-center workspace corner maximally separated from ``primary_pos``."""
    candidates: tuple[tuple[float, float, float], ...] = (
        (0.1, 0.1, primary_pos[2]),
        (0.9, 0.9, primary_pos[2]),
        (0.1, 0.9, primary_pos[2]),
        (0.9, 0.1, primary_pos[2]),
    )
    return max(
        candidates,
        key=lambda c: (c[0] - primary_pos[0]) ** 2 + (c[1] - primary_pos[1]) ** 2,
    )


def _recommend_next_measurement(
    overall_status: Literal["identifiable", "partially_confounded", "confounded"],
    best_fit: CompetingFitSolution,
    competing_fits: list[CompetingFitSolution],
    parameter_profiles: dict[str, ParameterProfileResult],
    confounded_pairs: list[ConfoundedParameterPair],
    locked_params: Mapping[str, float | str],
    base_spec: PrinterSpec,
    primary_axes: Sequence[str],
    primary_pos: tuple[float, float, float],
    extra_conditions: Sequence[_MeasurementConditionContext],
    eval_static_fn: Callable[[RailQualityType, RailPreloadType, CornerJointType], tuple[float, float]],
    eval_modal_at_fn: Callable[
        [float, RailQualityType, RailPreloadType, CornerJointType, tuple[float, float, float], float],
        ModalResult,
    ],
) -> NextMeasurementRecommendation:
    """Rank candidate follow-up measurements by predicted physical separation between competing fits."""
    if overall_status == "identifiable":
        return NextMeasurementRecommendation(
            kind="none",
            title="No additional measurement required",
            rationale="All free hardware parameters are well-constrained within the ADXL objective tolerance.",
            target_parameters=[],
            expected_separation_metric="Single parameter region within objective tolerance",
            suggested_action="Proceed with the fitted digital twin and recommended input-shaper settings.",
        )

    # Choose the competing fit most distinct from rank-1 (preferring one that exercises a confounded pair).
    def _fit_distance(cand: CompetingFitSolution) -> float:
        t_dist = abs(cand.belt_tension_n - best_fit.belt_tension_n) / max(best_fit.belt_tension_n, 10.0)
        cj_dist = abs(
            _FIT_CORNER_JOINTS.index(cand.corner_joint_type)
            - _FIT_CORNER_JOINTS.index(best_fit.corner_joint_type)
        ) / max(len(_FIT_CORNER_JOINTS) - 1, 1)
        rp_dist = abs(
            _FIT_RAIL_PRELOADS.index(cand.rail_preload) - _FIT_RAIL_PRELOADS.index(best_fit.rail_preload)
        ) / max(len(_FIT_RAIL_PRELOADS) - 1, 1)
        rq_dist = abs(
            _FIT_RAIL_QUALITIES.index(cand.rail_quality) - _FIT_RAIL_QUALITIES.index(best_fit.rail_quality)
        ) / max(len(_FIT_RAIL_QUALITIES) - 1, 1)
        return 1.5 * cj_dist + 1.2 * t_dist + 0.6 * rp_dist + 0.6 * rq_dist

    alt_candidates = [f for f in competing_fits if f.rank != best_fit.rank]
    contrast_fit = max(alt_candidates, key=_fit_distance) if alt_candidates else best_fit

    if confounded_pairs:
        target_params = [confounded_pairs[0].param_a, confounded_pairs[0].param_b]
    else:
        target_params = [
            p
            for p, prof in parameter_profiles.items()
            if prof.status in ("non_identifiable", "weakly_identifiable")
        ]

    has_second_position = any(
        cond.contexts
        and (
            abs(cond.toolhead_rel_pos[0] - primary_pos[0]) >= 0.15
            or abs(cond.toolhead_rel_pos[1] - primary_pos[1]) >= 0.15
        )
        for cond in extra_conditions
    )
    has_static = any(
        cond.static_stiffness_x_n_per_mm is not None or cond.static_stiffness_y_n_per_mm is not None
        for cond in extra_conditions
    )
    has_mass_delta = any(abs(cond.toolhead_mass_delta_g) >= 20.0 for cond in extra_conditions)

    scored_options: list[tuple[float, NextMeasurementRecommendation]] = []

    # 1. Static deflection / stiffness check (directly decouples frame/rail compliance from belt tension)
    if not has_static and (
        contrast_fit.corner_joint_type != best_fit.corner_joint_type
        or contrast_fit.rail_preload != best_fit.rail_preload
        or contrast_fit.rail_quality != best_fit.rail_quality
    ):
        kx_a, ky_a = eval_static_fn(best_fit.rail_quality, best_fit.rail_preload, best_fit.corner_joint_type)
        kx_b, ky_b = eval_static_fn(
            contrast_fit.rail_quality, contrast_fit.rail_preload, contrast_fit.corner_joint_type
        )
        dx_pct = abs(kx_a - kx_b) / max(0.5 * (kx_a + kx_b), 1e-6) * 100.0
        dy_pct = abs(ky_a - ky_b) / max(0.5 * (ky_a + ky_b), 1e-6) * 100.0
        best_ax_static = "X" if dx_pct >= dy_pct else "Y"
        ka, kb = (kx_a, kx_b) if best_ax_static == "X" else (ky_a, ky_b)
        max_static_pct = max(dx_pct, dy_pct)
        snr_static = max_static_pct / 5.0
        if max_static_pct >= 2.0:
            scored_options.append(
                (
                    snr_static,
                    NextMeasurementRecommendation(
                        kind="static_deflection_check",
                        title=f"Static {best_ax_static}-axis deflection / stiffness check",
                        rationale=(
                            "Static frame/gantry deflection is independent of belt pretension and directly "
                            "separates frame corner-joint and rail compliance from belt tension."
                        ),
                        target_parameters=list(target_params),
                        expected_separation_metric=(
                            f"{best_ax_static} static stiffness differs by {abs(ka - kb):.1f} N/mm "
                            f"({max_static_pct:.1f}%: {ka:.1f} vs {kb:.1f} N/mm) between top competing fits"
                        ),
                        suggested_action=(
                            f"Apply a known 10-20 N push along {best_ax_static} at the toolhead with a luggage "
                            f"scale and dial indicator, then pass static_stiffness_{best_ax_static.lower()}_n_per_mm "
                            f"in extra_measurements."
                        ),
                    ),
                )
            )

    # 2. Second workspace position ADXL sweep (changes CoreXY belt-span geometry vs structural load path)
    if not has_second_position and contrast_fit is not best_fit:
        probe_pos = _pick_second_probe_position(primary_pos)
        m_a = eval_modal_at_fn(
            best_fit.belt_tension_n,
            best_fit.rail_quality,
            best_fit.rail_preload,
            best_fit.corner_joint_type,
            probe_pos,
            0.0,
        )
        m_b = eval_modal_at_fn(
            contrast_fit.belt_tension_n,
            contrast_fit.rail_quality,
            contrast_fit.rail_preload,
            contrast_fit.corner_joint_type,
            probe_pos,
            0.0,
        )
        best_pos_pct = 0.0
        best_pos_hz = 0.0
        best_pos_ax = primary_axes[0] if primary_axes else "X"
        fa_best, fb_best = 0.0, 0.0
        for ax in primary_axes:
            sh_a = m_a.shaper_x if ax == "X" else m_a.shaper_y
            sh_b = m_b.shaper_x if ax == "X" else m_b.shaper_y
            if sh_a is None or sh_b is None:
                continue
            fa = float(sh_a.effective_freq_hz)
            fb = float(sh_b.effective_freq_hz)
            dhz = abs(fa - fb)
            dpct = dhz / max(0.5 * (fa + fb), 1e-6) * 100.0
            if dpct > best_pos_pct:
                best_pos_pct = dpct
                best_pos_hz = dhz
                best_pos_ax = ax
                fa_best, fb_best = fa, fb
        snr_pos = best_pos_pct / 1.5
        if best_pos_hz >= 0.4:
            scored_options.append(
                (
                    snr_pos,
                    NextMeasurementRecommendation(
                        kind="second_workspace_position",
                        title=f"Second ADXL sweep at off-center position ({probe_pos[0]:.1f}, {probe_pos[1]:.1f})",
                        rationale=(
                            "Moving the toolhead away from center changes belt branch lengths independently "
                            "of frame corner-joint compliance, breaking single-position tension-vs-joint trade-offs."
                        ),
                        target_parameters=list(target_params),
                        expected_separation_metric=(
                            f"{best_pos_ax}-axis resonance separates by {best_pos_hz:.1f} Hz ({best_pos_pct:.1f}%: "
                            f"{fa_best:.1f} vs {fb_best:.1f} Hz) at relative position ({probe_pos[0]:.1f}, {probe_pos[1]:.1f})"
                        ),
                        suggested_action=(
                            f"Run TEST_RESONANCES AXIS={best_pos_ax} near build coordinates "
                            f"({probe_pos[0]*100:.0f}%, {probe_pos[1]*100:.0f}%) and pass it in extra_measurements "
                            f"with toolhead_rel_pos={probe_pos}."
                        ),
                    ),
                )
            )

    # 3. Direct belt pluck frequency / tension gauge (pins belt.pretension_n via fixed_params)
    t_prof = parameter_profiles.get(_PARAM_TENSION)
    if (
        _PARAM_TENSION not in locked_params
        and t_prof is not None
        and t_prof.plausible_range is not None
        and (t_prof.plausible_range[1] - t_prof.plausible_range[0]) >= 3.0
    ):
        t_min, t_max = t_prof.plausible_range
        s_lo = base_spec.model_copy(deep=True)
        s_lo.gantry.belt.pretension_n = max(float(t_min), 1.0)
        s_hi = base_spec.model_copy(deep=True)
        s_hi.gantry.belt.pretension_n = max(float(t_max), 1.0)
        pluck_lo = float(s_lo.gantry.belt.pluck_freq_hz(150.0))
        pluck_hi = float(s_hi.gantry.belt.pluck_freq_hz(150.0))
        pluck_pct = abs(pluck_hi - pluck_lo) / max(0.5 * (pluck_hi + pluck_lo), 1.0) * 100.0
        snr_pluck = pluck_pct / 6.0
        scored_options.append(
            (
                snr_pluck,
                NextMeasurementRecommendation(
                    kind="belt_pluck_tension",
                    title="Measure belt pluck frequency on a 150 mm span and lock belt tension",
                    rationale=(
                        "Plucking a 150 mm belt span directly measures belt pretension from string physics, "
                        "eliminating the belt-tension degree of freedom via fixed_params."
                    ),
                    target_parameters=list(target_params),
                    expected_separation_metric=(
                        f"Plausible tensions span {t_min:.1f}-{t_max:.1f} N "
                        f"({pluck_lo:.0f}-{pluck_hi:.0f} Hz pluck on 150 mm span)"
                    ),
                    suggested_action=(
                        "Measure the 150 mm belt span pluck frequency (Spectroid/Gates sonic meter), convert to N, "
                        "and re-run fit_printer_to_adxl with fixed_params={'gantry.belt.pretension_n': <measured_N>}."
                    ),
                ),
            )
        )

    # 4. Known toolhead mass delta (+100 g calibration weight) — run only when cheaper/stronger
    # measurements (static stiffness, second position, belt pluck) have not already produced a high-SNR winner.
    best_existing_snr = max((score for score, _ in scored_options), default=0.0)
    if not has_mass_delta and contrast_fit is not best_fit and best_existing_snr < 2.0:
        m_a0 = eval_modal_at_fn(
            best_fit.belt_tension_n,
            best_fit.rail_quality,
            best_fit.rail_preload,
            best_fit.corner_joint_type,
            primary_pos,
            0.0,
        )
        m_a1 = eval_modal_at_fn(
            best_fit.belt_tension_n,
            best_fit.rail_quality,
            best_fit.rail_preload,
            best_fit.corner_joint_type,
            primary_pos,
            100.0,
        )
        m_b0 = eval_modal_at_fn(
            contrast_fit.belt_tension_n,
            contrast_fit.rail_quality,
            contrast_fit.rail_preload,
            contrast_fit.corner_joint_type,
            primary_pos,
            0.0,
        )
        m_b1 = eval_modal_at_fn(
            contrast_fit.belt_tension_n,
            contrast_fit.rail_quality,
            contrast_fit.rail_preload,
            contrast_fit.corner_joint_type,
            primary_pos,
            100.0,
        )
        max_shift_diff_hz = 0.0
        max_shift_diff_pct = 0.0
        shift_ax = primary_axes[0] if primary_axes else "X"
        for ax in primary_axes:
            s_a0 = m_a0.shaper_x if ax == "X" else m_a0.shaper_y
            s_a1 = m_a1.shaper_x if ax == "X" else m_a1.shaper_y
            s_b0 = m_b0.shaper_x if ax == "X" else m_b0.shaper_y
            s_b1 = m_b1.shaper_x if ax == "X" else m_b1.shaper_y
            if None in (s_a0, s_a1, s_b0, s_b1):
                continue
            shift_a = float(s_a0.effective_freq_hz) - float(s_a1.effective_freq_hz)  # type: ignore[union-attr]
            shift_b = float(s_b0.effective_freq_hz) - float(s_b1.effective_freq_hz)  # type: ignore[union-attr]
            diff_hz = abs(shift_a - shift_b)
            diff_pct = diff_hz / max(float(s_a0.effective_freq_hz), 1e-6) * 100.0  # type: ignore[union-attr]
            if diff_pct > max_shift_diff_pct:
                max_shift_diff_pct = diff_pct
                max_shift_diff_hz = diff_hz
                shift_ax = ax
        snr_mass = max_shift_diff_pct / 1.5
        if max_shift_diff_hz >= 0.3:
            scored_options.append(
                (
                    snr_mass,
                    NextMeasurementRecommendation(
                        kind="toolhead_mass_delta",
                        title="Repeat ADXL sweep with a known +100 g test mass on the toolhead",
                        rationale=(
                            "Adding a known calibration mass shifts toolhead-dominated modes differently "
                            "from frame-dominated modes, separating moving-mass/belt stiffness from frame joints."
                        ),
                        target_parameters=list(target_params),
                        expected_separation_metric=(
                            f"+100 g mass-shift on {shift_ax} differs by {max_shift_diff_hz:.1f} Hz "
                            f"({max_shift_diff_pct:.1f}%) between top competing fits"
                        ),
                        suggested_action=(
                            "Attach a weighed ~100 g mass securely to the toolhead, re-run TEST_RESONANCES, "
                            "and pass it via extra_measurements with toolhead_mass_delta_g=100.0."
                        ),
                    ),
                )
            )

    if scored_options:
        scored_options.sort(key=lambda item: item[0], reverse=True)
        return scored_options[0][1]

    # Fallback when only insensitive discrete hardware grades (e.g. rail preload/quality) vary
    return NextMeasurementRecommendation(
        kind="hardware_inspection",
        title="Confirm rail/joint hardware specs and lock via fixed_params",
        rationale=(
            "The remaining ambiguous parameters produce sub-1% modal shifts on this capture, so "
            "direct hardware inspection (rail brand/preload code or corner joint type) is more reliable "
            "than inferring them from ADXL peak frequency alone."
        ),
        target_parameters=list(target_params),
        expected_separation_metric="Modal peak shift < 1% across remaining plausible hardware grades",
        suggested_action=(
            "Lock verified hardware classes via fixed_params (e.g. gantry.rail_quality, gantry.rail_preload, "
            "or frame.corner_joint_type) and re-run fit_printer_to_adxl."
        ),
    )


def fit_printer_to_adxl(
    spec: PrinterSpec,
    axis_x_csv: str | None = None,
    axis_y_csv: str | None = None,
    max_freq_hz: float = 200.0,
    progress_cb: Callable[[int, int, str], None] | None = None,
    *,
    fixed_params: Mapping[str, float | str | None] | Sequence[str] | set[str] | None = None,
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5),
    extra_measurements: Sequence[AdxlMeasurementCondition] | None = None,
    identifiability_loss_tol: float | None = None,
) -> AdxlFitReport:
    """Auto-fit belt pretension and discrete frame/rail stiffness knobs to measured ADXL345 PSDs.

    Also performs profile-likelihood parameter identifiability and competing-fit analysis across
    belt pretension, frame corner joint stiffness, rail preload, and rail quality.

    Parameters
    ----------
    fixed_params:
        Optional mapping (``{param: measured_value}``) or sequence of parameter names to lock
        during fitting (e.g. ``{"gantry.belt.pretension_n": 28.0}`` or
        ``["frame.corner_joint_type"]``). Supports canonical dotted paths and short aliases.
    toolhead_rel_pos:
        Normalized ``(u, v, w)`` in ``[0, 1]^3`` where the primary ADXL CSV was captured.
    extra_measurements:
        Optional additional independent measurement conditions (second workspace position,
        known ``toolhead_mass_delta_g``, or static stiffness checks) jointly fitted to resolve
        single-position parameter confounding.
    identifiability_loss_tol:
        Optional override for the profile-likelihood data-loss tolerance ``Delta L`` defining
        plausible competing fits (defaults to ``max(3.5, 0.25 * best_data_loss)``).
    """
    from printsim.fea.beam3d import GlobalSystem, assemble_global_system
    from printsim.fea.solver import solve_static_fea

    if identifiability_loss_tol is not None and (
        not math.isfinite(float(identifiability_loss_tol)) or float(identifiability_loss_tol) <= 0.0
    ):
        raise ValueError(f"identifiability_loss_tol must be a positive finite number, got {identifiability_loss_tol!r}")

    primary_pos = _validate_rel_pos(toolhead_rel_pos)
    working_spec, locked_params, fixed_modified_spec = _apply_fixed_params(spec, fixed_params)

    tension_free = _PARAM_TENSION not in locked_params
    cj_free = _PARAM_CORNER_JOINT not in locked_params
    rp_free = _PARAM_RAIL_PRELOAD not in locked_params
    rq_free = _PARAM_RAIL_QUALITY not in locked_params

    est_total = (
        2
        + (len(_FIT_CORNER_JOINTS) - 1 if cj_free else 0) * (3 if tension_free else 1)
        + (len(_FIT_RAIL_PRELOADS) - 1 if rp_free else 0) * (2 if tension_free else 1)
        + (len(_FIT_RAIL_QUALITIES) - 1 if rq_free else 0) * (2 if tension_free else 1)
        + (14 if tension_free else 2)
    )
    eval_count = 0
    stage_label = "Parsing measured ADXL345 PSDs"
    if progress_cb is not None:
        progress_cb(0, est_total, stage_label)

    contexts = _collect_measured_contexts(working_spec, axis_x_csv, axis_y_csv, max_freq_hz)
    extra_conditions = _prepare_extra_conditions(working_spec, extra_measurements, max_freq_hz)
    primary_cond = _MeasurementConditionContext(
        label="primary",
        toolhead_rel_pos=primary_pos,
        toolhead_mass_delta_g=0.0,
        contexts=contexts,
    )
    all_conditions: list[_MeasurementConditionContext] = [primary_cond, *extra_conditions]
    axes_label = "/".join(contexts.keys())

    orig_t = float(working_spec.gantry.belt.pretension_n)
    orig_rq: RailQualityType = working_spec.gantry.rail_quality
    orig_rp: RailPreloadType = working_spec.gantry.rail_preload
    orig_cj: CornerJointType = working_spec.frame.corner_joint_type

    t_lo = max(4.0, min(12.0, 0.35 * orig_t))
    t_hi = min(float(working_spec.gantry.belt.max_working_tension_n) * 0.92, 120.0)
    if t_lo >= t_hi - 0.5:
        t_hi = max(t_hi, 14.0)
        t_lo = min(t_lo, max(4.0, t_hi - 1.0))

    # Structural FEM K/M matrices are invariant to belt pretension, so cache GlobalSystem and
    # static stiffness by (rail_quality, rail_preload, corner_joint, pos, mass_delta).
    system_cache: dict[
        tuple[RailQualityType, RailPreloadType, CornerJointType, tuple[float, float, float], float],
        GlobalSystem,
    ] = {}
    static_cache: dict[
        tuple[RailQualityType, RailPreloadType, CornerJointType, tuple[float, float, float], float],
        tuple[float, float],
    ] = {}
    eval_cache: dict[
        tuple[float, RailQualityType, RailPreloadType, CornerJointType],
        _EvalRecord,
    ] = {}
    best_record: _EvalRecord | None = None

    def _build_cond_spec(
        tension_n: float,
        rail_quality: RailQualityType,
        rail_preload: RailPreloadType,
        corner_joint: CornerJointType,
        mass_delta_g: float = 0.0,
    ) -> PrinterSpec:
        cand_spec = working_spec.model_copy(deep=True)
        cand_spec.gantry.belt.pretension_n = float(tension_n)
        cand_spec.gantry.rail_quality = rail_quality
        cand_spec.gantry.rail_preload = rail_preload
        cand_spec.frame.corner_joint_type = corner_joint
        if abs(mass_delta_g) > 1e-9:
            cand_spec.toolhead.total_mass_g = float(cand_spec.toolhead.total_mass_g) + float(mass_delta_g)
        return cand_spec

    def _get_system(
        cand_spec: PrinterSpec,
        rail_quality: RailQualityType,
        rail_preload: RailPreloadType,
        corner_joint: CornerJointType,
        pos: tuple[float, float, float],
        mass_delta_g: float,
    ) -> tuple[Any, GlobalSystem]:
        skey = (rail_quality, rail_preload, corner_joint, pos, round(mass_delta_g, 3))
        asm = build_assembly(cand_spec, toolhead_rel_pos=pos)
        sys_cached = system_cache.get(skey)
        if sys_cached is None:
            sys_cached = assemble_global_system(asm)
            system_cache[skey] = sys_cached
        return asm, sys_cached

    def _get_static_stiffness(
        rail_quality: RailQualityType,
        rail_preload: RailPreloadType,
        corner_joint: CornerJointType,
        pos: tuple[float, float, float] = primary_pos,
        mass_delta_g: float = 0.0,
    ) -> tuple[float, float]:
        skey = (rail_quality, rail_preload, corner_joint, pos, round(mass_delta_g, 3))
        cached = static_cache.get(skey)
        if cached is not None:
            return cached
        cand_spec = _build_cond_spec(orig_t, rail_quality, rail_preload, corner_joint, mass_delta_g)
        asm, sys_obj = _get_system(cand_spec, rail_quality, rail_preload, corner_joint, pos, mass_delta_g)
        st_res = solve_static_fea(asm, system=sys_obj, part_fields=False)
        pair = (float(st_res.toolhead_stiffness_x_n_per_mm), float(st_res.toolhead_stiffness_y_n_per_mm))
        static_cache[skey] = pair
        return pair

    def _eval_modal_at(
        tension_n: float,
        rail_quality: RailQualityType,
        rail_preload: RailPreloadType,
        corner_joint: CornerJointType,
        pos: tuple[float, float, float],
        mass_delta_g: float,
    ) -> ModalResult:
        cand_spec = _build_cond_spec(tension_n, rail_quality, rail_preload, corner_joint, mass_delta_g)
        asm, sys_obj = _get_system(cand_spec, rail_quality, rail_preload, corner_joint, pos, mass_delta_g)
        return solve_modal_fea(asm, system=sys_obj, include_adxl_diagnostic=False, part_fields=False)

    def _evaluate(
        tension_n: float,
        rail_quality: RailQualityType,
        rail_preload: RailPreloadType,
        corner_joint: CornerJointType,
    ) -> _EvalRecord:
        nonlocal best_record, eval_count
        t_clean = float(tension_n)
        key = (round(t_clean, 2), rail_quality, rail_preload, corner_joint)
        if key in eval_cache:
            return eval_cache[key]

        cand_spec = _build_cond_spec(t_clean, rail_quality, rail_preload, corner_joint, 0.0)
        total_data_loss = 0.0
        primary_modal: ModalResult | None = None
        primary_mean_abs_err = 0.0
        primary_signed_err = 0.0
        all_signed_errs: list[float] = []
        axis_peaks_hz: dict[str, float] = {}
        obs_vals: list[float] = []

        for cond_idx, cond in enumerate(all_conditions):
            if cond.contexts:
                if cond_idx == 0:
                    asm, sys_obj = _get_system(
                        cand_spec, rail_quality, rail_preload, corner_joint, cond.toolhead_rel_pos, 0.0
                    )
                    modal_res = solve_modal_fea(
                        asm, system=sys_obj, include_adxl_diagnostic=False, part_fields=False
                    )
                    primary_modal = modal_res
                else:
                    modal_res = _eval_modal_at(
                        t_clean,
                        rail_quality,
                        rail_preload,
                        corner_joint,
                        cond.toolhead_rel_pos,
                        cond.toolhead_mass_delta_g,
                    )

                peak_errs: list[float] = []
                shaper_errs: list[float] = []
                for ax_key, ctx in cond.contexts.items():
                    sim_graph = modal_res.shaper_graph_x if ax_key == "X" else modal_res.shaper_graph_y
                    if sim_graph is None:
                        raise RuntimeError(f"Modal FEA did not produce shaper_graph_{ax_key.lower()}.")
                    sim_peak_hz, _, _ = _sim_peak_within_band(sim_graph, max_freq_hz)
                    meas_peak_hz = float(ctx.meas_graph.peak_freq_hz)
                    peak_err_pct = ((meas_peak_hz - sim_peak_hz) / max(sim_peak_hz, 1e-6)) * 100.0

                    sim_shaper_hz = float(sim_graph.recommended_freq_hz)
                    meas_shaper_hz = float(ctx.meas_graph.recommended_freq_hz)
                    shaper_err_pct = ((meas_shaper_hz - sim_shaper_hz) / max(sim_shaper_hz, 1e-6)) * 100.0

                    peak_errs.append(peak_err_pct)
                    shaper_errs.append(shaper_err_pct)
                    all_signed_errs.append(peak_err_pct)

                    sh_rec = modal_res.shaper_x if ax_key == "X" else modal_res.shaper_y
                    eff_hz = float(sh_rec.effective_freq_hz) if sh_rec is not None else float(sim_peak_hz)
                    obs_vals.append(eff_hz)
                    if cond_idx == 0:
                        axis_peaks_hz[ax_key] = float(sim_peak_hz)

                n_ax = len(peak_errs)
                cond_modal_loss = (
                    sum(e * e for e in peak_errs) / n_ax + 0.25 * sum(e * e for e in shaper_errs) / n_ax
                )
                total_data_loss += cond_modal_loss
                if cond_idx == 0:
                    primary_mean_abs_err = sum(abs(e) for e in peak_errs) / n_ax
                    primary_signed_err = sum(peak_errs) / n_ax

            if cond.static_stiffness_x_n_per_mm is not None or cond.static_stiffness_y_n_per_mm is not None:
                kx_sim, ky_sim = _get_static_stiffness(
                    rail_quality,
                    rail_preload,
                    corner_joint,
                    cond.toolhead_rel_pos,
                    cond.toolhead_mass_delta_g,
                )
                stiff_errs: list[float] = []
                if cond.static_stiffness_x_n_per_mm is not None:
                    stiff_errs.append(
                        ((cond.static_stiffness_x_n_per_mm - kx_sim) / max(kx_sim, 1e-6)) * 100.0
                    )
                    obs_vals.append(kx_sim)
                if cond.static_stiffness_y_n_per_mm is not None:
                    stiff_errs.append(
                        ((cond.static_stiffness_y_n_per_mm - ky_sim) / max(ky_sim, 1e-6)) * 100.0
                    )
                    obs_vals.append(ky_sim)
                total_data_loss += 0.5 * sum(e * e for e in stiff_errs) / len(stiff_errs)

        assert primary_modal is not None
        reg_penalty = 0.02 * (((t_clean - orig_t) / max(orig_t, 10.0)) ** 2)
        total_loss = total_data_loss + reg_penalty

        rec = _EvalRecord(
            total_loss=total_loss,
            data_loss=total_data_loss,
            primary_mean_abs_err_pct=primary_mean_abs_err,
            primary_signed_err_pct=primary_signed_err,
            all_modal_signed_err_pct=(
                sum(all_signed_errs) / len(all_signed_errs) if all_signed_errs else primary_signed_err
            ),
            primary_modal=primary_modal,
            cand_spec=cand_spec,
            tension_n=t_clean,
            rail_quality=rail_quality,
            rail_preload=rail_preload,
            corner_joint=corner_joint,
            axis_peaks_hz=axis_peaks_hz,
            obs_vector=np.asarray(obs_vals, dtype=float),
        )
        eval_cache[key] = rec
        eval_count += 1
        if progress_cb is not None:
            progress_cb(min(eval_count, est_total - 1), est_total, stage_label)
        if best_record is None or total_loss < best_record.total_loss - 1e-12:
            best_record = rec
        return rec

    stage_label = "Evaluating baseline modal response"
    base_rec = _evaluate(orig_t, orig_rq, orig_rp, orig_cj)
    before_report = _build_report_from_contexts(base_rec.cand_spec, base_rec.primary_modal, contexts, max_freq_hz)
    before_axes = before_report.axes
    before_mean_abs_error_pct = sum(abs(ax.peak_error_pct) for ax in before_axes.values()) / len(before_axes)

    from scipy.optimize import minimize_scalar  # lazy: see module-level import note

    def _optimize_log_tension(
        lo_n: float,
        hi_n: float,
        rq: RailQualityType,
        rp: RailPreloadType,
        cj: CornerJointType,
        maxiter: int,
    ) -> _EvalRecord:
        lo_u = math.log(max(lo_n, 1.0))
        hi_u = math.log(max(hi_n, lo_n + 1e-3))
        opt = minimize_scalar(
            lambda u_val: _evaluate(math.exp(float(u_val)), rq, rp, cj).total_loss,
            bounds=(lo_u, hi_u),
            method="bounded",
            options={"maxiter": maxiter, "xatol": 0.04},
        )
        return _evaluate(math.exp(float(opt.x)), rq, rp, cj)

    cur_rq, cur_rp, cur_cj = orig_rq, orig_rp, orig_cj
    if before_mean_abs_error_pct > 3.0 or extra_conditions:
        cur_loss = base_rec.total_loss
        if cj_free:
            stage_label = "Fitting frame corner joints"
            for cand_cj in _FIT_CORNER_JOINTS:
                if cand_cj == cur_cj:
                    continue
                cand_rec = _evaluate(orig_t, cur_rq, cur_rp, cand_cj)
                if cand_rec.total_loss < cur_loss - 1e-9:
                    cur_loss = cand_rec.total_loss
                    cur_cj = cand_cj

    if tension_free:
        stage_label = "Optimizing belt pretension"
        _optimize_log_tension(t_lo, t_hi, cur_rq, cur_rp, cur_cj, maxiter=6)

        # Probe endpoints if peak bins still differ by > 1% (handles discrete 1-2 Hz bin plateaus)
        if best_record is not None and best_record.primary_mean_abs_err_pct > 1.0:
            _evaluate(t_lo, cur_rq, cur_rp, cur_cj)
            _evaluate(t_hi, cur_rq, cur_rp, cur_cj)

    # -------------------------------------------------------------------------
    # Profile-likelihood sweep across every unlocked parameter:
    # 1) Refines the global optimum (escapes greedy discrete choices at orig_t)
    # 2) Discovers competing fits and compensating parameter ridges
    # -------------------------------------------------------------------------
    stage_label = "Analyzing parameter identifiability"
    assert best_record is not None

    def _estimate_log_freq_tension_slope(
        rq: RailQualityType,
        rp: RailPreloadType,
        cj: CornerJointType,
    ) -> float:
        """Estimate d(ln f) / d(ln T) from cached evaluations on the same discrete tuple."""
        pts = [
            (r.tension_n, float(np.mean(r.obs_vector)))
            for r in eval_cache.values()
            if (r.rail_quality, r.rail_preload, r.corner_joint) == (rq, rp, cj)
            and r.obs_vector.size > 0
            and r.tension_n > 0.0
        ]
        pts.sort(key=lambda pair: pair[0])
        if len(pts) >= 2 and pts[-1][0] > pts[0][0] * 1.15 and pts[0][1] > 0.0 and pts[-1][1] > 0.0:
            slope = math.log(pts[-1][1] / pts[0][1]) / math.log(pts[-1][0] / pts[0][0])
            if math.isfinite(slope) and slope > 0.01:
                return min(max(slope, 0.025), 0.35)
        return 0.08

    def _profile_discrete_level(
        anchor_t: float,
        rq: RailQualityType,
        rp: RailPreloadType,
        cj: CornerJointType,
        refine_iters: int = 3,
        err_skip_pct: float = 0.45,
    ) -> _EvalRecord:
        rec0 = _evaluate(anchor_t, rq, rp, cj)
        if not tension_free:
            return rec0
        signed_err = rec0.all_modal_signed_err_pct
        if abs(signed_err) <= err_skip_pct:
            return rec0

        # Physics-guided log-tension secant jump using the local d(ln f)/d(ln T) slope.
        slope = _estimate_log_freq_tension_slope(best_record.rail_quality, best_record.rail_preload, best_record.corner_joint)  # type: ignore[union-attr]
        delta_ln_t = max(-2.0, min(2.0, (signed_err / 100.0) / max(slope, 0.03)))
        t_guess = min(t_hi, max(t_lo, anchor_t * math.exp(delta_ln_t)))
        rec_best = rec0
        if abs(t_guess - anchor_t) >= max(0.5, 0.05 * anchor_t):
            rec_g = _evaluate(t_guess, rq, rp, cj)
            if rec_g.data_loss < rec_best.data_loss:
                rec_best = rec_g
        else:
            rec_g = rec0

        if refine_iters <= 0 or abs(rec_best.all_modal_signed_err_pct) <= 0.5:
            return rec_best

        # Refine inside a tight multiplicative bracket around the compensating guess.
        if signed_err > 0.0:
            lo_b = max(t_lo, min(anchor_t, t_guess / 1.8))
            hi_b = min(t_hi, max(t_guess * 2.0, anchor_t * 1.5))
        else:
            lo_b = max(t_lo, min(t_guess / 2.0, anchor_t / 1.5))
            hi_b = min(t_hi, max(anchor_t, t_guess * 1.8))
        if hi_b - lo_b >= 0.8:
            rec_dir = _optimize_log_tension(lo_b, hi_b, rq, rp, cj, maxiter=refine_iters)
            if rec_dir.data_loss < rec_best.data_loss:
                rec_best = rec_dir
        return rec_best

    # Profile corner joints (highest structural leverage vs belt tension), then rail preload & quality.
    anchor_rec = best_record
    if cj_free:
        for cand_cj in _FIT_CORNER_JOINTS:
            if cand_cj == anchor_rec.corner_joint:
                continue
            _profile_discrete_level(
                anchor_rec.tension_n,
                anchor_rec.rail_quality,
                anchor_rec.rail_preload,
                cand_cj,
                refine_iters=3,
                err_skip_pct=0.35,
            )
    if extra_conditions and tension_free and best_record.corner_joint != cur_cj:
        # The first bounded tension search was on a different frame. Re-profile
        # the winning frame before attributing the remaining error to rail preload.
        _optimize_log_tension(
            t_lo, t_hi, best_record.rail_quality, best_record.rail_preload,
            best_record.corner_joint, maxiter=8,
        )
    anchor_rec = best_record
    if rp_free:
        for cand_rp in _FIT_RAIL_PRELOADS:
            if cand_rp == anchor_rec.rail_preload:
                continue
            _profile_discrete_level(
                anchor_rec.tension_n,
                anchor_rec.rail_quality,
                cand_rp,
                anchor_rec.corner_joint,
                refine_iters=0,
                err_skip_pct=0.60,
            )
    anchor_rec = best_record
    if rq_free:
        for cand_rq in _FIT_RAIL_QUALITIES:
            if cand_rq == anchor_rec.rail_quality:
                continue
            _profile_discrete_level(
                anchor_rec.tension_n,
                cand_rq,
                anchor_rec.rail_preload,
                anchor_rec.corner_joint,
                refine_iters=1,
                err_skip_pct=0.60,
            )

    # Probe log-spaced belt tensions around the best discrete setting so the continuous tension
    # profile captures both low-tension curvature and high-tension plateaus.
    if tension_free:
        assert best_record is not None
        brq, brp, bcj = best_record.rail_quality, best_record.rail_preload, best_record.corner_joint
        existing_ts = [
            r.tension_n
            for r in eval_cache.values()
            if (r.rail_quality, r.rail_preload, r.corner_joint) == (brq, brp, bcj)
        ]
        probe_grid = list(np.geomspace(t_lo, t_hi, 4))
        for t_probe in probe_grid:
            t_f = float(t_probe)
            if any(abs(t_f - et) < max(1.5, 0.14 * t_f) for et in existing_ts):
                continue
            _evaluate(t_f, brq, brp, bcj)
            existing_ts.append(t_f)

    assert best_record is not None
    best_t = best_record.tension_n
    best_rq = best_record.rail_quality
    best_rp = best_record.rail_preload
    best_cj = best_record.corner_joint

    stage_label = "Finalizing ADXL calibration"
    if not tension_free or abs(best_t - orig_t) < 0.25:
        final_t = orig_t
    else:
        rounded_t = round(best_t, 1)
        rounded_rec = _evaluate(rounded_t, best_rq, best_rp, best_cj)
        final_t = rounded_t if rounded_rec.primary_mean_abs_err_pct <= best_record.primary_mean_abs_err_pct + 1e-4 else round(best_t, 2)

    final_rec = _evaluate(final_t, best_rq, best_rp, best_cj)
    after_report = _build_report_from_contexts(
        final_rec.cand_spec, final_rec.primary_modal, contexts, max_freq_hz
    )
    after_axes = after_report.axes
    after_mean_abs_error_pct = sum(abs(ax.peak_error_pct) for ax in after_axes.values()) / len(after_axes)

    # Build structured identifiability diagnostics from the complete profile-likelihood cache.
    all_evals = list(eval_cache.values())
    best_data_loss = min(r.data_loss for r in all_evals)
    loss_tol = (
        float(identifiability_loss_tol)
        if identifiability_loss_tol is not None
        else max(_DEFAULT_IDENTIFIABILITY_LOSS_TOL, 0.25 * best_data_loss)
    )
    plausible_evals = [r for r in all_evals if r.data_loss <= best_data_loss + loss_tol + 1e-9]
    if not plausible_evals:
        plausible_evals = [final_rec]

    # --- Local sensitivity Jacobian & conditioning across unlocked parameters ---
    free_params = [p for p in _FIT_PARAM_ORDER if p not in locked_params]
    jac_cols: dict[str, np.ndarray] = {}
    sens_pct_per_step: dict[str, float] = {p: 0.0 for p in _FIT_PARAM_ORDER}
    y0 = final_rec.obs_vector
    y0_safe = np.maximum(np.abs(y0), 1e-6)

    for p in free_params:
        if p == _PARAM_TENSION:
            step_t = max(2.0, 0.25 * final_t)
            # Reuse cached tension evaluations on the best discrete tuple when available
            same_disc = sorted(
                (
                    r
                    for r in eval_cache.values()
                    if (r.rail_quality, r.rail_preload, r.corner_joint)
                    == (final_rec.rail_quality, final_rec.rail_preload, final_rec.corner_joint)
                ),
                key=lambda r: r.tension_n,
            )
            below = [r for r in same_disc if r.tension_n < final_t - 0.5]
            above = [r for r in same_disc if r.tension_n > final_t + 0.5]
            r_lo = below[-1] if below else None
            r_hi = above[0] if above else None
            if r_lo is None and final_t > t_lo + 0.5:
                r_lo = _evaluate(
                    max(t_lo, final_t - step_t),
                    final_rec.rail_quality,
                    final_rec.rail_preload,
                    final_rec.corner_joint,
                )
            if r_hi is None and final_t < t_hi - 0.5:
                r_hi = _evaluate(
                    min(t_hi, final_t + step_t),
                    final_rec.rail_quality,
                    final_rec.rail_preload,
                    final_rec.corner_joint,
                )
            p_lo = r_lo if r_lo is not None else final_rec
            p_hi = r_hi if r_hi is not None else final_rec
            dt_fd = p_hi.tension_n - p_lo.tension_n
            if dt_fd > 0.5:
                scale = dt_fd / step_t
                col = ((p_hi.obs_vector - p_lo.obs_vector) / y0_safe) / max(scale, 1e-6)
            else:
                col = np.zeros_like(y0)
            jac_cols[p] = col
            sens_pct_per_step[p] = float(np.linalg.norm(col)) * 100.0
        else:
            dom = _discrete_domain(p)
            idx = dom.index(str(_param_value_from_record(final_rec, p)))

            def _find_or_eval_level(lv: str) -> _EvalRecord:
                # Prefer a cached record with the same other discrete values and closest tension
                best_cached: _EvalRecord | None = None
                best_dt = float("inf")
                for r in eval_cache.values():
                    if str(_param_value_from_record(r, p)) != lv:
                        continue
                    same_others = (
                        (p == _PARAM_RAIL_QUALITY or r.rail_quality == final_rec.rail_quality)
                        and (p == _PARAM_RAIL_PRELOAD or r.rail_preload == final_rec.rail_preload)
                        and (p == _PARAM_CORNER_JOINT or r.corner_joint == final_rec.corner_joint)
                    )
                    if not same_others:
                        continue
                    dt = abs(r.tension_n - final_rec.tension_n)
                    if dt < best_dt:
                        best_dt = dt
                        best_cached = r
                if best_cached is not None and best_dt <= max(0.5, 0.05 * final_rec.tension_n):
                    return best_cached
                return _evaluate(
                    final_rec.tension_n,
                    lv if p == _PARAM_RAIL_QUALITY else final_rec.rail_quality,  # type: ignore[arg-type]
                    lv if p == _PARAM_RAIL_PRELOAD else final_rec.rail_preload,  # type: ignore[arg-type]
                    lv if p == _PARAM_CORNER_JOINT else final_rec.corner_joint,  # type: ignore[arg-type]
                )

            # Use one adjacent step (preferring already-cached neighbor) to keep FD cost near-zero.
            cand_nbrs = [n for n in (idx - 1, idx + 1) if 0 <= n < len(dom)]
            if cand_nbrs:
                nbr_idx = cand_nbrs[0]
                r_nbr = _find_or_eval_level(dom[nbr_idx])
                step_sign = float(nbr_idx - idx)
                col = ((r_nbr.obs_vector - y0) / y0_safe) / step_sign
            else:
                col = np.zeros_like(y0)
            jac_cols[p] = col
            sens_pct_per_step[p] = float(np.linalg.norm(col)) * 100.0

    # Refresh all_evals/plausible_evals in case FD added points
    all_evals = list(eval_cache.values())
    best_data_loss = min(r.data_loss for r in all_evals)
    loss_tol = (
        float(identifiability_loss_tol)
        if identifiability_loss_tol is not None
        else max(_DEFAULT_IDENTIFIABILITY_LOSS_TOL, 0.25 * best_data_loss)
    )
    plausible_evals = [r for r in all_evals if r.data_loss <= best_data_loss + loss_tol + 1e-9]
    if not plausible_evals:
        plausible_evals = [final_rec]

    condition_number: float | None = None
    if len(free_params) >= 2 and y0.size > 0:
        j_mat = np.column_stack([jac_cols[p] for p in free_params])
        if j_mat.shape[0] < j_mat.shape[1]:
            condition_number = 1e6
        else:
            s_vals = np.linalg.svd(j_mat, compute_uv=False)
            if s_vals.size == 0 or s_vals[0] <= 1e-12 or s_vals[-1] <= 1e-9 * s_vals[0]:
                condition_number = 1e6
            else:
                condition_number = min(float(s_vals[0] / s_vals[-1]), 1e6)

    # --- Per-parameter profile results ---
    parameter_profiles: dict[str, ParameterProfileResult] = {}
    for p in _FIT_PARAM_ORDER:
        label = _FIT_PARAM_LABELS[p]
        if p in locked_params:
            val_locked = locked_params[p]
            parameter_profiles[p] = ParameterProfileResult(
                parameter=p,
                label=label,
                status="fixed",
                best_value=val_locked,
                plausible_values=[val_locked],
                plausible_range=(
                    (float(val_locked), float(val_locked)) if p == _PARAM_TENSION else None
                ),
                normalized_span=0.0,
                local_sensitivity_pct_per_step=0.0,
                profile_losses=[],
            )
            continue

        if p == _PARAM_TENSION:
            plaus_ts = sorted({round(r.tension_n, 2) for r in plausible_evals})
            t_min = float(min(plaus_ts))
            t_max = float(max(plaus_ts))
            span_n = t_max - t_min
            rel_width = span_n / max(final_t, 5.0)
            dom_frac = min(1.0, span_n / max(t_hi - t_lo, 1.0))
            if (rel_width <= 0.20 and span_n <= 6.0) or dom_frac <= 0.08:
                t_status: Literal["identifiable", "weakly_identifiable", "non_identifiable"] = "identifiable"
            elif rel_width <= 0.50 and dom_frac <= 0.35:
                t_status = "weakly_identifiable"
            else:
                t_status = "non_identifiable"

            # Profile curve: best data_loss at each sampled tension bin
            by_t: dict[float, _EvalRecord] = {}
            for r in all_evals:
                tb = round(r.tension_n, 1)
                if tb not in by_t or r.data_loss < by_t[tb].data_loss:
                    by_t[tb] = r
            prof_rows = [
                {
                    "value": round(tb, 2),
                    "data_loss": round(rec.data_loss, 4),
                    "mean_abs_error_pct": round(rec.primary_mean_abs_err_pct, 2),
                }
                for tb, rec in sorted(by_t.items())
            ]
            parameter_profiles[p] = ParameterProfileResult(
                parameter=p,
                label=label,
                status=t_status,
                best_value=round(final_t, 2),
                plausible_values=plaus_ts,
                plausible_range=(round(t_min, 2), round(t_max, 2)),
                normalized_span=dom_frac,
                local_sensitivity_pct_per_step=sens_pct_per_step[p],
                profile_losses=prof_rows,
            )
        else:
            dom = _discrete_domain(p)
            best_by_lv: dict[str, _EvalRecord] = {}
            for r in all_evals:
                lv = str(_param_value_from_record(r, p))
                if lv not in best_by_lv or r.data_loss < best_by_lv[lv].data_loss:
                    best_by_lv[lv] = r
            plaus_lvs = [
                lv for lv in dom if lv in best_by_lv and best_by_lv[lv].data_loss <= best_data_loss + loss_tol + 1e-9
            ]
            if not plaus_lvs:
                plaus_lvs = [str(_param_value_from_record(final_rec, p))]
            n_plaus = len(plaus_lvs)
            d_span = (n_plaus - 1) / max(len(dom) - 1, 1)
            if n_plaus <= 1:
                d_status: Literal["identifiable", "weakly_identifiable", "non_identifiable"] = "identifiable"
            elif n_plaus == 2:
                d_status = "weakly_identifiable"
            else:
                d_status = "non_identifiable"

            prof_rows = [
                {
                    "value": lv,
                    "best_tension_n": round(best_by_lv[lv].tension_n, 2),
                    "data_loss": round(best_by_lv[lv].data_loss, 4),
                    "mean_abs_error_pct": round(best_by_lv[lv].primary_mean_abs_err_pct, 2),
                }
                for lv in dom
                if lv in best_by_lv
            ]
            parameter_profiles[p] = ParameterProfileResult(
                parameter=p,
                label=label,
                status=d_status,
                best_value=str(_param_value_from_record(final_rec, p)),
                plausible_values=list(plaus_lvs),
                plausible_range=None,
                normalized_span=d_span,
                local_sensitivity_pct_per_step=sens_pct_per_step[p],
                profile_losses=prof_rows,
            )

    # --- Confounded pairs detection (profile ridge + Jacobian collinearity) ---
    confounded_pairs: list[ConfoundedParameterPair] = []
    for i, pa in enumerate(free_params):
        prof_a = parameter_profiles[pa]
        if prof_a.status == "identifiable":
            continue
        for pb in free_params[i + 1 :]:
            prof_b = parameter_profiles[pb]
            if prof_b.status == "identifiable":
                continue

            # Jacobian collinearity -> constant-response manifold trade-off correlation = -cos_sim
            col_a = jac_cols[pa]
            col_b = jac_cols[pb]
            na = float(np.linalg.norm(col_a))
            nb = float(np.linalg.norm(col_b))
            jac_tradeoff = 0.0
            if na > 1e-6 and nb > 1e-6:
                cos_ab = float(np.dot(col_a, col_b) / (na * nb))
                cos_ab = max(-1.0, min(1.0, cos_ab))
                jac_tradeoff = -cos_ab

            # Empirical trade-off along the plausible profile ridge
            emp_corr: float | None = None
            ridge_tension_shift = 0.0
            if pa == _PARAM_TENSION or pb == _PARAM_TENSION:
                disc_p = pb if pa == _PARAM_TENSION else pa
                dom = _discrete_domain(disc_p)
                pts_x: list[float] = []
                pts_t: list[float] = []
                for row in parameter_profiles[disc_p].profile_losses:
                    if row["data_loss"] <= best_data_loss + loss_tol + 1e-9:
                        pts_x.append(float(dom.index(str(row["value"]))))
                        pts_t.append(float(row["best_tension_n"]))
                if len(pts_x) >= 2:
                    ridge_tension_shift = max(pts_t) - min(pts_t)
                    if ridge_tension_shift >= 0.5:
                        emp_corr = _pearson_correlation(np.asarray(pts_x), np.asarray(pts_t))
            else:
                dom_a = _discrete_domain(pa)
                dom_b = _discrete_domain(pb)
                vals_a = np.asarray([dom_a.index(str(_param_value_from_record(r, pa))) for r in plausible_evals], dtype=float)
                vals_b = np.asarray([dom_b.index(str(_param_value_from_record(r, pb))) for r in plausible_evals], dtype=float)
                if np.std(vals_a) > 1e-9 and np.std(vals_b) > 1e-9:
                    emp_corr = _pearson_correlation(vals_a, vals_b)

            is_tension_pair = pa == _PARAM_TENSION or pb == _PARAM_TENSION
            # Flag pair if either a strong profile ridge exists or both have collinear non-trivial sensitivities
            has_ridge = is_tension_pair and ridge_tension_shift >= 2.0 and (emp_corr is not None and emp_corr <= -0.3)
            has_collinear = abs(jac_tradeoff) >= 0.80 and sens_pct_per_step[pa] >= 0.35 and sens_pct_per_step[pb] >= 0.35
            if not (has_ridge or has_collinear):
                continue

            corr_val = emp_corr if (emp_corr is not None and abs(emp_corr) >= 0.3) else jac_tradeoff
            if corr_val <= -0.25:
                direction: Literal["compensating", "co_varying", "ambiguous"] = "compensating"
            elif corr_val >= 0.25:
                direction = "co_varying"
            else:
                direction = "ambiguous"

            if is_tension_pair:
                disc_p = pb if pa == _PARAM_TENSION else pa
                disc_vals = parameter_profiles[disc_p].plausible_values
                t_rng = parameter_profiles[_PARAM_TENSION].plausible_range
                t_str = f"{t_rng[0]:.1f}-{t_rng[1]:.1f} N" if t_rng is not None else "wide range"
                explanation = (
                    f"{_FIT_PARAM_LABELS[disc_p]} ({', '.join(str(v) for v in disc_vals)}) trades off against "
                    f"{_FIT_PARAM_LABELS[_PARAM_TENSION]} ({t_str}): stiffer {disc_p.split('.')[-1]} with lower "
                    f"belt tension yields nearly identical resonance peaks on the supplied measurements."
                )
            else:
                explanation = (
                    f"{_FIT_PARAM_LABELS[pa]} and {_FIT_PARAM_LABELS[pb]} shift the measured resonance peaks "
                    f"along nearly collinear directions (trade-off r={corr_val:+.2f}), so opposing stiffness "
                    f"changes cannot be separated cleanly from this capture alone."
                )

            confounded_pairs.append(
                ConfoundedParameterPair(
                    param_a=pa,
                    param_b=pb,
                    correlation=corr_val,
                    tradeoff_direction=direction,
                    explanation=explanation,
                    max_cross_span=max(prof_a.normalized_span, prof_b.normalized_span),
                )
            )

    confounded_pairs.sort(key=lambda pair: abs(pair.correlation) * (0.5 + pair.max_cross_span), reverse=True)

    # --- Deduplicated distinct competing fits within objective tolerance ---
    by_discrete: dict[tuple[CornerJointType, RailPreloadType, RailQualityType], list[_EvalRecord]] = {}
    for r in plausible_evals:
        dkey = (r.corner_joint, r.rail_preload, r.rail_quality)
        by_discrete.setdefault(dkey, []).append(r)

    raw_competing: list[_EvalRecord] = []
    for dkey, recs in by_discrete.items():
        recs_sorted = sorted(recs, key=lambda r: (r.data_loss, r.primary_mean_abs_err_pct))
        best_in_grp = recs_sorted[0]
        raw_competing.append(best_in_grp)
        # On the overall best discrete group, also expose wide tension plateaus as distinct endpoints
        if dkey == (final_rec.corner_joint, final_rec.rail_preload, final_rec.rail_quality) and len(recs_sorted) >= 2:
            lo_t_rec = min(recs_sorted, key=lambda r: r.tension_n)
            hi_t_rec = max(recs_sorted, key=lambda r: r.tension_n)
            min_sep = max(4.0, 0.30 * max(best_in_grp.tension_n, 5.0))
            if abs(lo_t_rec.tension_n - best_in_grp.tension_n) >= min_sep:
                raw_competing.append(lo_t_rec)
            if abs(hi_t_rec.tension_n - best_in_grp.tension_n) >= min_sep and hi_t_rec is not lo_t_rec:
                raw_competing.append(hi_t_rec)

    raw_competing.sort(key=lambda r: (r.data_loss, r.primary_mean_abs_err_pct))
    # Ensure final_rec (or its discrete representative) is always represented and cap at 8 distinct entries
    selected_competing: list[_EvalRecord] = []
    seen_sigs: set[tuple[str, str, str, int]] = set()
    for r in raw_competing:
        sig = (r.corner_joint, r.rail_preload, r.rail_quality, int(round(r.tension_n)))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        selected_competing.append(r)
        if len(selected_competing) >= 8:
            break

    competing_fits: list[CompetingFitSolution] = []
    for idx_cf, r in enumerate(selected_competing, start=1):
        delta_l = max(0.0, r.data_loss - best_data_loss)
        competing_fits.append(
            CompetingFitSolution(
                rank=idx_cf,
                belt_tension_n=round(r.tension_n, 2),
                corner_joint_type=r.corner_joint,
                rail_preload=r.rail_preload,
                rail_quality=r.rail_quality,
                data_loss=r.data_loss,
                loss_delta=delta_l,
                mean_abs_error_pct=r.primary_mean_abs_err_pct,
                axis_peak_hz=dict(r.axis_peaks_hz),
                summary=(
                    f"{r.corner_joint} + {r.rail_quality}/{r.rail_preload} @ {r.tension_n:.1f} N "
                    f"(mean |err|={r.primary_mean_abs_err_pct:.1f}%, ΔL={delta_l:.2f})"
                ),
            )
        )

    identifiable_parameters = [
        p for p in free_params if parameter_profiles[p].status == "identifiable"
    ]
    unidentifiable_parameters = [
        p for p in free_params if parameter_profiles[p].status in ("weakly_identifiable", "non_identifiable")
    ]
    if not confounded_pairs and not unidentifiable_parameters:
        overall_status: Literal["identifiable", "partially_confounded", "confounded"] = "identifiable"
    elif confounded_pairs or (
        len(competing_fits) >= 2
        and any(parameter_profiles[p].status == "non_identifiable" for p in free_params)
    ):
        overall_status = "confounded"
    else:
        overall_status = "partially_confounded"

    recommendation = _recommend_next_measurement(
        overall_status=overall_status,
        best_fit=competing_fits[0],
        competing_fits=competing_fits,
        parameter_profiles=parameter_profiles,
        confounded_pairs=confounded_pairs,
        locked_params=locked_params,
        base_spec=working_spec,
        primary_axes=list(contexts.keys()),
        primary_pos=primary_pos,
        extra_conditions=extra_conditions,
        eval_static_fn=lambda rq, rp, cj: _get_static_stiffness(rq, rp, cj, primary_pos, 0.0),
        eval_modal_at_fn=_eval_modal_at,
    )

    if overall_status == "identifiable":
        ident_summary = (
            f"Fitted parameters are identifiable ({len(identifiable_parameters)} free identified, "
            f"{len(locked_params)} fixed, 1 plausible solution region within ΔL<={loss_tol:.2f})."
        )
    elif confounded_pairs:
        top_pair = confounded_pairs[0]
        ident_summary = (
            f"Confounded fit ({len(competing_fits)} distinct competing solutions within ΔL<={loss_tol:.2f}): "
            f"{top_pair.param_a} vs {top_pair.param_b} ({top_pair.tradeoff_direction}, r={top_pair.correlation:+.2f}). "
            f"Next best measurement: {recommendation.title}."
        )
    else:
        ident_summary = (
            f"Partially confounded fit ({len(competing_fits)} plausible solution(s) within ΔL<={loss_tol:.2f}; "
            f"{len(unidentifiable_parameters)} weakly/unconstrained parameter(s)). "
            f"Next best measurement: {recommendation.title}."
        )

    identifiability = AdxlIdentifiabilityReport(
        overall_status=overall_status,
        objective_tolerance=loss_tol,
        best_data_loss=best_data_loss,
        condition_number=condition_number,
        fixed_params=dict(locked_params),
        identifiable_parameters=identifiable_parameters,
        unidentifiable_parameters=unidentifiable_parameters,
        parameter_profiles=parameter_profiles,
        confounded_pairs=confounded_pairs,
        competing_fits=competing_fits,
        recommended_next_measurement=recommendation,
        summary=ident_summary,
    )

    changes = _build_fit_changes(spec, final_rec.cand_spec, axes_label, locked_params=locked_params)

    if progress_cb is not None:
        progress_cb(est_total, est_total, "ADXL calibration complete")

    no_improvement = (
        (final_rec.data_loss >= base_rec.data_loss - 1e-4)
        if extra_conditions
        else (after_mean_abs_error_pct >= before_mean_abs_error_pct - 1e-4)
    )
    if (not fixed_modified_spec and no_improvement) or not changes:
        return AdxlFitReport(
            printer_name=spec.name,
            before_mean_abs_error_pct=before_mean_abs_error_pct,
            after_mean_abs_error_pct=before_mean_abs_error_pct,
            before_axes=before_axes,
            after_axes=before_axes,
            fitted_spec=working_spec.model_copy(deep=True),
            changes=[],
            summary=(
                f"Current model already matches measured peaks within "
                f"{before_mean_abs_error_pct:.1f}% (no parameter changes applied)."
            ),
            identifiability=identifiability,
        )

    change_snippets = ", ".join(f"{c.label}: {c.before} -> {c.after}" for c in changes)
    summary = (
        f"Auto-fitted {spec.name} digital twin ({len(changes)} change(s)): mean |err| reduced "
        f"from {before_mean_abs_error_pct:.1f}% to {after_mean_abs_error_pct:.1f}% "
        f"({change_snippets})."
    )

    return AdxlFitReport(
        printer_name=spec.name,
        before_mean_abs_error_pct=before_mean_abs_error_pct,
        after_mean_abs_error_pct=after_mean_abs_error_pct,
        before_axes=before_axes,
        after_axes=after_axes,
        fitted_spec=final_rec.cand_spec,
        changes=changes,
        summary=summary,
        identifiability=identifiability,
    )

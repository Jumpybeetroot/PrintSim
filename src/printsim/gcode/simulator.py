"""Lookahead motion planner & multiphysics virtual print quality simulator."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from printsim.fea.klipper_shaper import (
    DEFAULT_SHAPER_DAMPING_RATIO,
    DEFAULT_TARGET_SMOOTHING,
    estimate_shaper,
    get_shaper_pulses,
    get_shaper_smoothing,
    resolve_shaper_ei_defs,
)
from printsim.fea.modal import ModalResult
from printsim.gcode.parser import (
    GCodeCoverageReport,
    GCodeMove,
    parse_gcode,
    parse_gcode_with_coverage,
)
from printsim.gcode.print_modes import PrintLimits
from printsim.geometry.builder import AssemblyModel
from printsim.kinematics.collision import check_trajectory_bounds
from printsim.kinematics.solvers import (
    KinematicsReport,
    PathDriveModel,
    PathMotorMarginResult,
    build_path_drive_model,
)
from printsim.thermal.filaments import FILAMENT_CATALOG, get_filament
from printsim.thermal.hotend import HotendThermalReport
from printsim.thermal.pressure_advance import (
    ToolpathPressureTracker,
    build_extrusion_pressure_model,
)

_PA_SET_RE = re.compile(
    r"^\s*SET_PRESSURE_ADVANCE\b.*\bADVANCE\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))",
    re.IGNORECASE,
)
_PA_M900_RE = re.compile(
    r"^\s*M900\b.*\bK\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))",
    re.IGNORECASE,
)
_PA_M572_RE = re.compile(
    r"^\s*M572\b.*\bS\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))",
    re.IGNORECASE,
)
_PA_PAREN_COMMENT_RE = re.compile(r"\([^)]*\)")


def _parse_gcode_pa_schedule(gcode_text: str) -> list[tuple[int, float]]:
    """Extract inline Klipper/Marlin/RRF pressure-advance commands as ``(source_line, K_s)``."""
    schedule: list[tuple[int, float]] = []
    for line_no, raw_line in enumerate(gcode_text.splitlines(), start=1):
        line = _PA_PAREN_COMMENT_RE.sub("", raw_line.split(";", 1)[0]).strip()
        if not line:
            continue
        match = _PA_SET_RE.match(line) or _PA_M900_RE.match(line) or _PA_M572_RE.match(line)
        if match is not None:
            try:
                schedule.append((line_no, max(0.0, float(match.group(1)))))
            except ValueError:
                continue
    return schedule

RINGING_VISIBLE_AMPLITUDE_UM: float = 15.0  # Physical onset of visible ghosting (~15-20 um)
RINGING_SEVERE_AMPLITUDE_UM: float = 50.0  # Severe ringing reference scale (severity = 1.0)
CORNER_SMOOTHING_LIMIT_UM: float = DEFAULT_TARGET_SMOOTHING * 1e3  # 120 um Klipper smoothing limit

_DEFECT_SEVERITY_TIER: dict[str, int] = {
    "infeasible_motion": 4,
    "step_skip": 3,
    "belt_slip": 3,
    "underextrusion": 2,
    "ringing": 1,
    "smoothing": 1,
    "cooling": 1,
}


def _segment_fault_names(seg: ToolpathSegmentResult) -> tuple[str, ...]:
    """Return deduplicated active fault names on a segment, preserving order."""
    names: list[str] = []
    for d in seg.defects:
        if d and d not in ("ok", "travel") and d not in names:
            names.append(d)
    if seg.defect and seg.defect not in ("ok", "travel") and seg.defect not in names:
        names.append(seg.defect)
    if not seg.motion_feasible and "infeasible_motion" not in names:
        names.append("infeasible_motion")
    return tuple(names)


def _downsample_toolpath_segments(
    segments: list[ToolpathSegmentResult],
    max_segments: int,
) -> list[ToolpathSegmentResult]:
    """Fault- and extrema-preserving bucketed downsampling for large toolpaths.

    Always preserves first/last segments, global & per-bucket first violation,
    worst excursion, and local extrema (peak flow, peak ringing, peak smoothing)
    while staying strictly within ``max_segments`` and preserving original order,
    segment ``index``, and G-code ``source_line``.
    """
    if max_segments <= 0 or not segments:
        return []
    n = len(segments)
    if n <= max_segments:
        return segments
    if max_segments == 1:
        return [segments[0]]
    if max_segments == 2:
        return [segments[0], segments[-1]]

    # Precompute per-segment metrics once in O(N)
    flows: list[float] = []
    ringings: list[float] = []
    smoothings: list[float] = []
    fault_names_list: list[tuple[str, ...]] = []
    is_fault: list[bool] = []
    exc_keys: list[tuple[int, int, float, float, float, float, float]] = []

    for seg in segments:
        flow = max(seg.peak_volumetric_flow_mm3_s, seg.volumetric_flow_mm3_s)
        ring_um = (
            seg.ringing_amplitude_um
            if seg.ringing_amplitude_um > 0.0
            else seg.ringing_severity * RINGING_SEVERE_AMPLITUDE_UM
        )
        smooth_um = seg.corner_smoothing_um
        fnames = _segment_fault_names(seg)
        fault = bool(fnames)
        tier = max((_DEFECT_SEVERITY_TIER.get(d, 1) for d in fnames), default=0)

        ring_ratio = ring_um / RINGING_VISIBLE_AMPLITUDE_UM
        smooth_ratio = smooth_um / CORNER_SMOOTHING_LIMIT_UM
        exc_ratio = max(ring_ratio, smooth_ratio)
        if tier == 2:
            primary_mag = flow
        elif tier == 1:
            primary_mag = exc_ratio
        elif tier >= 3:
            primary_mag = max(exc_ratio, seg.peak_speed_mm_s)
        else:
            primary_mag = max(exc_ratio, flow * 1e-3)

        flows.append(flow)
        ringings.append(ring_um)
        smoothings.append(smooth_um)
        fault_names_list.append(fnames)
        is_fault.append(fault)
        exc_keys.append(
            (
                tier,
                len(fnames),
                primary_mag,
                seg.underextrusion_length_mm,
                exc_ratio,
                flow,
                seg.peak_speed_mm_s,
            )
        )

    # Global anchors in strict priority order
    first_fault_idx: int | None = None
    worst_exc_idx: int | None = None
    peak_flow_idx: int | None = None
    peak_ring_idx: int | None = None
    peak_smooth_idx: int | None = None
    defect_first: dict[str, int] = {}
    defect_worst: dict[str, int] = {}

    for i in range(n):
        if is_fault[i]:
            if first_fault_idx is None:
                first_fault_idx = i
            if worst_exc_idx is None or exc_keys[i] > exc_keys[worst_exc_idx]:
                worst_exc_idx = i
            for d in fault_names_list[i]:
                if d not in defect_first:
                    defect_first[d] = i
                if d not in defect_worst or exc_keys[i] > exc_keys[defect_worst[d]]:
                    defect_worst[d] = i
        if flows[i] > 0.0 and (peak_flow_idx is None or flows[i] > flows[peak_flow_idx]):
            peak_flow_idx = i
        if ringings[i] > 0.0 and (peak_ring_idx is None or ringings[i] > ringings[peak_ring_idx]):
            peak_ring_idx = i
        if smoothings[i] > 0.0 and (
            peak_smooth_idx is None or smoothings[i] > smoothings[peak_smooth_idx]
        ):
            peak_smooth_idx = i

    global_priority: list[int] = [0, n - 1]
    for idx in (first_fault_idx, worst_exc_idx, peak_flow_idx, peak_ring_idx, peak_smooth_idx):
        if idx is not None and idx not in global_priority:
            global_priority.append(idx)
    for d in sorted(defect_worst, key=lambda name: _DEFECT_SEVERITY_TIER.get(name, 1), reverse=True):
        for idx in (defect_worst[d], defect_first[d]):
            if idx not in global_priority:
                global_priority.append(idx)

    if len(global_priority) >= max_segments:
        return [segments[i] for i in sorted(global_priority[:max_segments])]

    anchors: set[int] = set(global_priority)
    budget_for_buckets = max_segments - len(anchors)
    interior_len = n - 2

    def _collect_buckets(num_buckets: int) -> tuple[set[int], list[int]]:
        selected_b: set[int] = set()
        ordered_b: list[int] = []
        for b in range(num_buckets):
            lo = 1 + (b * interior_len) // num_buckets
            hi = 1 + ((b + 1) * interior_len) // num_buckets
            if lo >= hi:
                continue

            b_first_fault: int | None = None
            b_worst_fault: int | None = None
            b_peak_flow: int | None = None
            b_peak_ring: int | None = None
            b_peak_smooth: int | None = None

            for i in range(lo, hi):
                if is_fault[i]:
                    if b_first_fault is None:
                        b_first_fault = i
                    if b_worst_fault is None or exc_keys[i] > exc_keys[b_worst_fault]:
                        b_worst_fault = i
                if flows[i] > 0.0 and (b_peak_flow is None or flows[i] > flows[b_peak_flow]):
                    b_peak_flow = i
                if ringings[i] > 0.0 and (
                    b_peak_ring is None or ringings[i] > ringings[b_peak_ring]
                ):
                    b_peak_ring = i
                if smoothings[i] > 0.0 and (
                    b_peak_smooth is None or smoothings[i] > smoothings[b_peak_smooth]
                ):
                    b_peak_smooth = i

            candidates = [
                idx
                for idx in (
                    b_first_fault,
                    b_worst_fault,
                    b_peak_flow,
                    b_peak_ring,
                    b_peak_smooth,
                )
                if idx is not None
            ]
            if not candidates:
                candidates = [lo]

            for idx in candidates:
                if idx not in selected_b:
                    selected_b.add(idx)
                    ordered_b.append(idx)
        return selected_b, ordered_b

    num_buckets = min(interior_len, budget_for_buckets)
    bucket_set, bucket_ordered = _collect_buckets(num_buckets)
    iteration = 0
    while len(anchors | bucket_set) > max_segments and num_buckets > 1:
        added = len(bucket_set - anchors)
        next_buckets = int(num_buckets * budget_for_buckets / max(added, 1))
        next_buckets = min(num_buckets - 1, max(1, next_buckets))
        if iteration >= 4:
            next_buckets = min(next_buckets, max(1, (num_buckets * 4) // 5))
        num_buckets = next_buckets
        bucket_set, bucket_ordered = _collect_buckets(num_buckets)
        iteration += 1

    final_selected = set(anchors)
    if len(anchors | bucket_set) <= max_segments:
        final_selected.update(bucket_set)
    else:
        for idx in bucket_ordered:
            if len(final_selected) >= max_segments:
                break
            final_selected.add(idx)

    return [segments[i] for i in sorted(final_selected)]


@dataclass
class ToolpathSegmentResult:
    index: int
    layer_index: int
    start_mm: list[float]
    end_mm: list[float]
    is_extrusion: bool
    duration_s: float
    peak_speed_mm_s: float
    volumetric_flow_mm3_s: float
    ringing_severity: float  # physical amplitude / RINGING_SEVERE_AMPLITUDE_UM
    defect: str  # "ok", "travel", "ringing", "smoothing", "underextrusion", "step_skip", "belt_slip", "cooling"
    ringing_amplitude_um: float = 0.0
    corner_smoothing_um: float = 0.0
    source_line: int | None = None
    defects: list[str] = field(default_factory=list)
    dwell_s: float = 0.0
    peak_volumetric_flow_mm3_s: float = 0.0
    underextrusion_length_mm: float = 0.0
    underextrusion_duration_s: float = 0.0
    motion_feasible: bool = True
    pa_deposited_volume_mm3: float = 0.0
    pa_volume_error_mm3: float = 0.0
    pa_abs_volume_error_mm3: float = 0.0
    pa_max_lag_error_mm3_s: float = 0.0
    pa_pressure_end_mpa: float = 0.0
    motor_torque_margin: float | None = None
    motor_available_torque_nm: float = 0.0
    motor_required_torque_nm: float = 0.0
    motor_peak_rpm: float = 0.0
    motor_limiting_actuator: str = "none"
    # Distances follow the move from start_mm, including acceleration ramps.
    ringing_entry_um: float = 0.0
    ringing_visible_length_mm: float = 0.0
    underextrusion_start_mm: float = 0.0
    cooling_warning: bool = False


@dataclass
class VirtualPrintReport:
    total_time_s: float
    total_moves: int
    extrusion_moves: int
    layer_count: int
    filament_used_mm: float
    filament_used_g: float
    avg_print_speed_mm_s: float
    peak_print_speed_mm_s: float
    peak_volumetric_flow_mm3_s: float
    max_ringing_severity: float
    underextrusion_segments: int
    ringing_segments: int
    step_skip_segments: int
    cooling_warning_layers: int
    out_of_bounds_issues: list[str]
    print_quality_score: float  # 0..100
    segments: list[ToolpathSegmentResult] = field(default_factory=list)
    max_ringing_amplitude_um: float = 0.0
    max_corner_smoothing_um: float = 0.0
    smoothing_segments: int = 0
    belt_slip_segments: int = 0
    quality_score_status: str = "scored"
    gcode_coverage: GCodeCoverageReport | None = None
    extruded_length_mm: float = 0.0
    extruded_volume_mm3: float = 0.0
    underextrusion_length_mm: float = 0.0
    underextrusion_volume_mm3: float = 0.0
    underextrusion_duration_s: float = 0.0
    underextrusion_max_ratio: float = 0.0
    underextrusion_max_excess_mm3_s: float = 0.0
    ringing_length_mm: float = 0.0
    ringing_duration_s: float = 0.0
    smoothing_length_mm: float = 0.0
    step_skip_length_mm: float = 0.0
    step_skip_max_ratio: float = 0.0
    belt_slip_length_mm: float = 0.0
    belt_slip_max_ratio: float = 0.0
    motion_fault_length_mm: float = 0.0
    motion_feasible: bool = True
    infeasible_segments: int = 0
    infeasible_length_mm: float = 0.0
    stalled_axes: list[str] = field(default_factory=list)
    infeasible_axes: list[str] = field(default_factory=list)
    theoretical_time_s: float = 0.0
    # Rank 12: transient extrusion / pressure-advance history along toolpath
    pa_enabled: bool = False
    pa_active_s: float = 0.0
    pa_recommended_s: float = 0.0
    pa_net_commanded_volume_mm3: float = 0.0
    pa_deposited_volume_mm3: float = 0.0
    pa_ooze_volume_mm3: float = 0.0
    pa_residual_stored_volume_mm3: float = 0.0
    pa_missing_volume_mm3: float = 0.0
    pa_excess_volume_mm3: float = 0.0
    pa_volume_error_mm3: float = 0.0
    pa_signed_volume_error_mm3: float = 0.0
    pa_max_lag_error_mm3_s: float = 0.0
    pa_max_pressure_mpa: float = 0.0
    # Rank 17: path-aware motor torque/force margin at actual speed & XY direction
    min_motor_torque_margin: float = 0.0
    min_extrusion_motor_torque_margin: float = 0.0
    worst_motor_margin_speed_mm_s: float = 0.0
    worst_motor_margin_direction_deg: float = 0.0
    worst_motor_margin_actuator: str = "none"
    # Axis resonant damping ratios and 90%-amplitude ringing decay distances at mean extrusion speed:
    # d_90 = avg_print_speed_mm_s * ln(10) / (2 * pi * f_n * zeta)
    x_damping_ratio: float = 0.0
    y_damping_ratio: float = 0.0
    x_ring_decay_90_mm: float = 0.0
    y_ring_decay_90_mm: float = 0.0
    toolpath_intervals_approximate: bool = False
    limits: PrintLimits | None = None
    peak_accel_mm_s2: float = 0.0

    def to_dict(self, max_segments: int = 1500) -> dict:
        # Downsample very large G-code toolpaths while preserving faults and local extrema
        segs = _downsample_toolpath_segments(self.segments, max_segments)

        return {
            "limits": (
                {**asdict(self.limits), "peak_accel_mm_s2": self.peak_accel_mm_s2}
                if self.limits else None
            ),
            "corner_exceedances": {
                str(tol): sum(1 for s in self.segments if s.is_extrusion and s.corner_smoothing_um > tol)
                for tol in (20, 50, 100, 200)
            },
            "total_time_s": round(self.total_time_s, 1),
            "theoretical_time_s": round(self.theoretical_time_s, 1),
            "motion_feasible": self.motion_feasible,
            "infeasible_segments": self.infeasible_segments,
            "infeasible_length_mm": round(self.infeasible_length_mm, 2),
            "stalled_axes": list(self.stalled_axes),
            "infeasible_axes": list(self.infeasible_axes),
            "total_moves": self.total_moves,
            "extrusion_moves": self.extrusion_moves,
            "layer_count": self.layer_count,
            "filament_used_mm": round(self.filament_used_mm, 1),
            "filament_used_g": round(self.filament_used_g, 2),
            "avg_print_speed_mm_s": round(self.avg_print_speed_mm_s, 1),
            "peak_print_speed_mm_s": self.peak_print_speed_mm_s,
            "peak_volumetric_flow_mm3_s": self.peak_volumetric_flow_mm3_s,
            "max_ringing_severity": round(self.max_ringing_severity, 3),
            "max_ringing_amplitude_um": self.max_ringing_amplitude_um,
            "max_corner_smoothing_um": self.max_corner_smoothing_um,
            "ringing_visible_threshold_um": RINGING_VISIBLE_AMPLITUDE_UM,
            "corner_smoothing_limit_um": CORNER_SMOOTHING_LIMIT_UM,
            "toolpath_intervals_approximate": self.toolpath_intervals_approximate,
            "underextrusion_segments": self.underextrusion_segments,
            "ringing_segments": self.ringing_segments,
            "smoothing_segments": self.smoothing_segments,
            "step_skip_segments": self.step_skip_segments,
            "belt_slip_segments": self.belt_slip_segments,
            "cooling_warning_layers": self.cooling_warning_layers,
            "out_of_bounds_issues": self.out_of_bounds_issues,
            "print_quality_score": round(self.print_quality_score, 1),
            "quality_score_status": self.quality_score_status,
            "gcode_coverage": (
                self.gcode_coverage.to_dict() if self.gcode_coverage is not None else None
            ),
            "extruded_length_mm": round(self.extruded_length_mm, 2),
            "extruded_volume_mm3": round(self.extruded_volume_mm3, 2),
            "underextrusion_length_mm": round(self.underextrusion_length_mm, 2),
            "underextrusion_volume_mm3": round(self.underextrusion_volume_mm3, 2),
            "underextrusion_duration_s": round(self.underextrusion_duration_s, 3),
            "underextrusion_max_ratio": round(self.underextrusion_max_ratio, 3),
            "underextrusion_max_excess_mm3_s": round(self.underextrusion_max_excess_mm3_s, 2),
            "ringing_length_mm": round(self.ringing_length_mm, 2),
            "ringing_duration_s": round(self.ringing_duration_s, 3),
            "smoothing_length_mm": round(self.smoothing_length_mm, 2),
            "step_skip_length_mm": round(self.step_skip_length_mm, 2),
            "step_skip_max_ratio": round(self.step_skip_max_ratio, 3),
            "belt_slip_length_mm": round(self.belt_slip_length_mm, 2),
            "belt_slip_max_ratio": round(self.belt_slip_max_ratio, 3),
            "motion_fault_length_mm": round(self.motion_fault_length_mm, 2),
            "pa_enabled": self.pa_enabled,
            "pa_active_s": round(self.pa_active_s, 4),
            "pa_recommended_s": round(self.pa_recommended_s, 4),
            "pa_net_commanded_volume_mm3": round(self.pa_net_commanded_volume_mm3, 4),
            "pa_deposited_volume_mm3": round(self.pa_deposited_volume_mm3, 4),
            "pa_ooze_volume_mm3": round(self.pa_ooze_volume_mm3, 4),
            "pa_residual_stored_volume_mm3": round(self.pa_residual_stored_volume_mm3, 4),
            "pa_missing_volume_mm3": round(self.pa_missing_volume_mm3, 4),
            "pa_excess_volume_mm3": round(self.pa_excess_volume_mm3, 4),
            "pa_volume_error_mm3": round(self.pa_volume_error_mm3, 4),
            "pa_signed_volume_error_mm3": round(self.pa_signed_volume_error_mm3, 4),
            "pa_max_lag_error_mm3_s": round(self.pa_max_lag_error_mm3_s, 3),
            "pa_max_pressure_mpa": round(self.pa_max_pressure_mpa, 3),
            "min_motor_torque_margin": round(self.min_motor_torque_margin, 3),
            "min_extrusion_motor_torque_margin": round(self.min_extrusion_motor_torque_margin, 3),
            "worst_motor_margin_speed_mm_s": round(self.worst_motor_margin_speed_mm_s, 1),
            "worst_motor_margin_direction_deg": round(self.worst_motor_margin_direction_deg, 1),
            "worst_motor_margin_actuator": self.worst_motor_margin_actuator,
            "x_damping_ratio": round(self.x_damping_ratio, 4),
            "y_damping_ratio": round(self.y_damping_ratio, 4),
            "x_ring_decay_90_mm": round(self.x_ring_decay_90_mm, 2),
            "y_ring_decay_90_mm": round(self.y_ring_decay_90_mm, 2),
            "segments": [
                {
                    "index": s.index,
                    "layer_index": s.layer_index,
                    "source_line": s.source_line,
                    "start_mm": [round(v, 2) for v in s.start_mm],
                    "end_mm": [round(v, 2) for v in s.end_mm],
                    "is_extrusion": s.is_extrusion,
                    "peak_speed_mm_s": round(s.peak_speed_mm_s, 1),
                    "volumetric_flow_mm3_s": round(s.volumetric_flow_mm3_s, 2),
                    "peak_volumetric_flow_mm3_s": s.peak_volumetric_flow_mm3_s,
                    "ringing_severity": round(s.ringing_severity, 3),
                    "ringing_amplitude_um": round(s.ringing_amplitude_um, 2),
                    "ringing_entry_um": s.ringing_entry_um,
                    "ringing_visible_length_mm": round(s.ringing_visible_length_mm, 4),
                    "underextrusion_start_mm": round(s.underextrusion_start_mm, 4),
                    "underextrusion_length_mm": round(s.underextrusion_length_mm, 4),
                    "cooling_warning": s.cooling_warning,
                    "corner_smoothing_um": s.corner_smoothing_um,
                    "defect": s.defect,
                    "defects": list(s.defects),
                    "motion_feasible": s.motion_feasible,
                    "pa_deposited_volume_mm3": round(s.pa_deposited_volume_mm3, 4),
                    "pa_volume_error_mm3": round(s.pa_volume_error_mm3, 4),
                    "pa_abs_volume_error_mm3": round(s.pa_abs_volume_error_mm3, 4),
                    "pa_max_lag_error_mm3_s": round(s.pa_max_lag_error_mm3_s, 3),
                    "pa_pressure_end_mpa": round(s.pa_pressure_end_mpa, 3),
                    "motor_torque_margin": (
                        round(s.motor_torque_margin, 3) if s.motor_torque_margin is not None else None
                    ),
                    "motor_available_torque_nm": round(s.motor_available_torque_nm, 4),
                    "motor_required_torque_nm": round(s.motor_required_torque_nm, 4),
                    "motor_peak_rpm": round(s.motor_peak_rpm, 1),
                    "motor_limiting_actuator": s.motor_limiting_actuator,
                }
                for s in segs
            ],
        }


def _trapezoidal_segment_profile(
    dist: float,
    v_entry: float,
    v_cruise: float,
    v_exit: float,
    accel: float,
    minimum_cruise_ratio: float = 0.0,
) -> tuple[float, float, float, float, float, float, float]:
    """Return ``(t_acc, t_flat, t_dec, d_acc, d_flat, d_dec, v_peak)`` for a segment."""
    if dist <= 1e-6 or accel <= 1e-6:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, v_cruise

    mcr = float(np.clip(minimum_cruise_ratio, 0.0, 0.95))
    eff_accel = accel * (1.0 - mcr) if mcr > 0.0 else accel
    v_tri_sq = 0.5 * (v_entry**2 + v_exit**2) + max(eff_accel, 1e-6) * dist
    v_peak = min(v_cruise, math.sqrt(max(v_tri_sq, 0.0)))
    v_peak = max(v_peak, v_entry, v_exit)

    d_acc = max(0.0, (v_peak**2 - v_entry**2) / (2.0 * accel))
    d_dec = max(0.0, (v_peak**2 - v_exit**2) / (2.0 * accel))
    d_flat = max(0.0, dist - d_acc - d_dec)

    t_acc = max(0.0, v_peak - v_entry) / accel
    t_dec = max(0.0, v_peak - v_exit) / accel
    t_flat = d_flat / max(v_peak, 1e-6)
    return t_acc, t_flat, t_dec, d_acc, d_flat, d_dec, v_peak


def _trapezoidal_segment_time(
    dist: float,
    v_entry: float,
    v_cruise: float,
    v_exit: float,
    accel: float,
    minimum_cruise_ratio: float = 0.0,
) -> tuple[float, float]:
    """Compute exact trapezoidal/triangular segment duration and peak velocity.

    A minimum cruise ratio reduces the peak on short moves when the planned junction
    speeds allow it. A braking-only move reaches its peak at the entry junction.
    """
    t_acc, t_flat, t_dec, _d_acc, _d_flat, _d_dec, v_peak = _trapezoidal_segment_profile(
        dist, v_entry, v_cruise, v_exit, accel, minimum_cruise_ratio=minimum_cruise_ratio
    )
    return t_acc + t_flat + t_dec, v_peak


def _trapezoid_exceedance_above_speed(
    v_limit: float,
    v_entry: float,
    v_peak: float,
    v_exit: float,
    accel: float,
    dist: float,
    t_acc: float,
    t_flat: float,
    t_dec: float,
    d_flat: float,
) -> tuple[float, float]:
    """Exact ``(duration_s, distance_mm)`` spent with ``v(t) > v_limit`` on a trapezoid."""
    if v_peak <= v_limit or dist <= 1e-6:
        return 0.0, 0.0
    if v_limit <= 0.0 or accel <= 1e-6:
        return t_acc + t_flat + t_dec, dist

    t_over = 0.0
    d_over = 0.0
    if v_peak > v_entry:
        v0 = max(v_entry, v_limit)
        if v_peak > v0:
            t_over += (v_peak - v0) / accel
            d_over += (v_peak**2 - v0**2) / (2.0 * accel)
    t_over += t_flat
    d_over += d_flat
    if v_peak > v_exit:
        v1 = max(v_exit, v_limit)
        if v_peak > v1:
            t_over += (v_peak - v1) / accel
            d_over += (v_peak**2 - v1**2) / (2.0 * accel)

    t_total = t_acc + t_flat + t_dec
    return min(t_total, max(0.0, t_over)), min(dist, max(0.0, d_over))


def _trapezoid_distance_at_time(
    t_q: float,
    v_entry: float,
    v_peak: float,
    accel: float,
    t_acc: float,
    t_flat: float,
    t_dec: float,
    d_acc: float,
    d_flat: float,
    d_dec: float,
) -> float:
    """Exact distance traveled during ``[0, t_q]`` along a trapezoidal segment."""
    if t_q <= 0.0:
        return 0.0
    t_total = t_acc + t_flat + t_dec
    if t_q >= t_total:
        return d_acc + d_flat + d_dec
    if t_q <= t_acc:
        return v_entry * t_q + 0.5 * accel * t_q * t_q
    if t_q <= t_acc + t_flat:
        return d_acc + v_peak * (t_q - t_acc)
    td = t_q - t_acc - t_flat
    return d_acc + d_flat + v_peak * td - 0.5 * accel * td * td


def _klipper_junction_speed_mm_s(
    d_prev: np.ndarray,
    d_next: np.ndarray,
    len_prev: float,
    len_next: float,
    v_prev: float,
    v_next: float,
    accel_j: float,
    scv: float,
) -> float:
    """Compute exact Klipper toolhead.py centripetal junction_deviation corner speed.

    Let theta be the interior angle between incoming (-d_prev) and outgoing (+d_next) moves,
    so cos(theta) = -dot(d_prev, d_next) (theta=pi straight, pi/2 for 90 deg, 0 for 180 deg reversal).
    """
    if len_prev <= 1e-6 or len_next <= 1e-6:
        return 0.0

    jcos_theta = float(np.clip(-np.dot(d_prev, d_next), -1.0, 1.0))
    sin_theta_d2 = math.sqrt(max(0.5 * (1.0 - jcos_theta), 0.0))
    cos_theta_d2 = math.sqrt(max(0.5 * (1.0 + jcos_theta), 0.0))

    if sin_theta_d2 >= 1.0 - 1e-6:
        return min(v_prev, v_next)
    if sin_theta_d2 <= 1e-9:
        return 0.0

    a_j = max(accel_j, 1e-6)
    junction_dev = (scv**2) * (math.sqrt(2.0) - 1.0) / a_j
    v_j_sq = a_j * junction_dev * (sin_theta_d2 / (1.0 - sin_theta_d2))
    if cos_theta_d2 > 1e-6:
        tan_theta_d2 = sin_theta_d2 / cos_theta_d2
        v_j_sq = min(
            v_j_sq,
            0.5 * len_prev * tan_theta_d2 * a_j,
            0.5 * len_next * tan_theta_d2 * a_j,
        )
    return min(v_prev, v_next, math.sqrt(max(v_j_sq, 0.0)))


def _resolve_axis_shaper_response(
    axis_rec: object | None,
    axis_graph: object | None,
    shaper_choice: str,
    fallback_freq_hz: float,
    fallback_zeta: float,
    ei_defs: str = "closed_form",
) -> tuple[float, float, float, tuple[np.ndarray, np.ndarray] | None]:
    """Return `(f_n_hz, zeta, V_shaper(f_n, zeta), smoothing_shaper)` for one XY axis.

    ``ei_defs`` is the EI / 2HUMP_EI / 3HUMP_EI definition the machine's firmware runs
    (``resolve_shaper_ei_defs`` of the spec's ``shaper_ei_defs`` and ``shaper_firmware``).
    """
    eff_f = getattr(axis_rec, "effective_freq_hz", 0.0) if axis_rec is not None else 0.0
    f_n = float(eff_f) if eff_f and eff_f > 0.0 else max(float(fallback_freq_hz), 5.0)

    graph_zeta = getattr(axis_graph, "damping_ratio", 0.0) if axis_graph is not None else 0.0
    if (getattr(axis_graph, "fit_inputs", None) or {}).get("shaketune_test_max_freq_hz") is not None:
        graph_zeta = getattr(axis_rec, "damping_ratio", graph_zeta)
    zeta_raw = float(graph_zeta) if graph_zeta and graph_zeta > 0.0 else float(fallback_zeta)
    zeta = min(0.25, max(0.02, zeta_raw))

    choice_norm = shaper_choice.strip().upper()
    rec_shaper = getattr(axis_rec, "recommended_shaper", "") if axis_rec is not None else ""
    if choice_norm == "NONE":
        sh_name = "NONE"
    elif rec_shaper:
        sh_name = str(rec_shaper).strip().upper()
    elif choice_norm == "AUTO":
        sh_name = "MZV"
    else:
        sh_name = choice_norm

    if sh_name == "NONE":
        return f_n, zeta, 1.0, None

    rec_freq = getattr(axis_graph, "recommended_freq_hz", 0.0) if axis_graph is not None else 0.0
    sh_freq = float(rec_freq) if rec_freq and rec_freq > 0.0 else f_n
    design_zeta = getattr(axis_graph, "shaper_damping_ratio", DEFAULT_SHAPER_DAMPING_RATIO)
    sh_pulses = get_shaper_pulses(sh_name, sh_freq, damping_ratio=design_zeta, ei_defs=ei_defs)
    v_shaper = float(estimate_shaper(sh_pulses, [f_n], test_damping_ratio=zeta)[0])
    # Corner smoothing is taken from the kernel sent to the motor for every shaper, the
    # inverse-model smoothers included: the belt narrows what the toolhead does by the same amount
    # for all of them, so the motor-side kernels are the like-for-like comparison.
    return f_n, zeta, v_shaper, sh_pulses


def _resolve_gcode_drive_limits(
    spec: object,
    kinematics: KinematicsReport,
    motion_limits: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve effective motor/belt acceleration limits and per-axis stall flags for G-code simulation."""
    iso = getattr(spec, "subsystem_isolation", None)
    check_motor = not bool(getattr(iso, "rigid_motors", False))
    check_belt = not bool(getattr(iso, "rigid_belts", False))
    arch = str(getattr(spec, "architecture", ""))
    independent_axes = arch in ("box_cartesian", "cartesian_bedslinger")
    gantry = getattr(spec, "gantry", None)
    x_has_belt = (not independent_axes) or (getattr(gantry, "x_drive_kind", "belt") != "linear_motor")
    y_has_belt = (not independent_axes) or (getattr(gantry, "y_drive_kind", "belt") != "linear_motor")

    is_real_kin = (
        kinematics.motor_max_accel_mm_s2 > 0.0
        or float(kinematics.max_safe_accel_motor_mm_s2) <= 0.0
        or kinematics.motor_velocity_limit_axis is not None
        or kinematics.motor_velocity_limit_source == "linear_motor_thrust"
    )
    axes_ml = (motion_limits or {}).get("axes") or {}
    if motion_limits is not None:
        max_motor_accel = float(
            motion_limits.get("motor_max_accel_mm_s2", kinematics.max_safe_accel_motor_mm_s2)
        )
        belt_max_accel = float(
            motion_limits.get("belt_max_accel_mm_s2", kinematics.belt_max_accel_mm_s2)
        )
        motor_accel_x = float((axes_ml.get("x") or {}).get("motor_max_accel_mm_s2", max_motor_accel))
        motor_accel_y = float((axes_ml.get("y") or {}).get("motor_max_accel_mm_s2", max_motor_accel))
        vel_stalled = check_motor and (
            float(motion_limits.get("motor_max_velocity_mm_s", kinematics.motor_max_velocity_mm_s)) <= 0.0
        )
        if independent_axes:
            motor_stalled_x = check_motor and (
                motor_accel_x <= 0.0
                or (vel_stalled and kinematics.motor_velocity_limit_axis in ("X", None))
            )
            motor_stalled_y = check_motor and (
                motor_accel_y <= 0.0
                or (vel_stalled and kinematics.motor_velocity_limit_axis in ("Y", None))
            )
        else:
            coupled_motor_stalled = check_motor and (max_motor_accel <= 0.0 or vel_stalled)
            motor_stalled_x = motor_stalled_y = coupled_motor_stalled
    else:
        max_motor_accel = float(kinematics.max_safe_accel_motor_mm_s2)
        belt_max_accel = float(kinematics.belt_max_accel_mm_s2)
        # Distinguish real analyze_kinematics outputs from partial test mocks that only populate
        # max_safe_accel_motor_mm_s2 while leaving motor_max_accel_* / motor_max_velocity_mm_s at 0.
        has_per_axis_motor = (
            kinematics.motor_max_accel_x_mm_s2 > 0.0
            or kinematics.motor_max_accel_y_mm_s2 > 0.0
            or max_motor_accel <= 0.0
        )
        motor_accel_x = (
            float(kinematics.motor_max_accel_x_mm_s2) if has_per_axis_motor else max_motor_accel
        )
        motor_accel_y = (
            float(kinematics.motor_max_accel_y_mm_s2) if has_per_axis_motor else max_motor_accel
        )
        vel_stalled = check_motor and is_real_kin and float(kinematics.motor_max_velocity_mm_s) <= 0.0
        if independent_axes:
            motor_stalled_x = check_motor and (
                motor_accel_x <= 0.0
                or (vel_stalled and kinematics.motor_velocity_limit_axis in ("X", None))
            )
            motor_stalled_y = check_motor and (
                motor_accel_y <= 0.0
                or (vel_stalled and kinematics.motor_velocity_limit_axis in ("Y", None))
            )
        else:
            coupled_motor_stalled = check_motor and (max_motor_accel <= 0.0 or vel_stalled)
            motor_stalled_x = motor_stalled_y = coupled_motor_stalled

    def belt_limit(axis: str, installed: bool) -> float | None:
        if not installed:
            return None
        limit = getattr(kinematics, f"belt_max_accel_{axis}_mm_s2", None)
        limit = (axes_ml.get(axis) or {}).get("belt_max_accel_mm_s2", limit)
        return float(limit) if limit is not None else belt_max_accel

    belt_x_lim = belt_limit("x", x_has_belt)
    belt_y_lim = belt_limit("y", y_has_belt)
    has_belt_data = (
        motion_limits is not None or is_real_kin or kinematics.belt_slip_risk or kinematics.belt_overtension_risk
    )
    belt_stalled_x = check_belt and has_belt_data and belt_x_lim is not None and belt_x_lim <= 0.0
    belt_stalled_y = check_belt and has_belt_data and belt_y_lim is not None and belt_y_lim <= 0.0

    stalled_axes = [
        ax
        for ax, st in (
            ("X", motor_stalled_x or belt_stalled_x),
            ("Y", motor_stalled_y or belt_stalled_y),
        )
        if st
    ]
    return {
        "check_motor": check_motor,
        "check_belt": check_belt,
        "is_real_kin": is_real_kin,
        "independent_axes": independent_axes,
        "max_motor_accel": max_motor_accel,
        "motor_accel_x": motor_accel_x,
        "motor_accel_y": motor_accel_y,
        "belt_max_accel": belt_max_accel,
        "belt_accel_x": belt_x_lim,
        "belt_accel_y": belt_y_lim,
        "motor_stalled_x": motor_stalled_x,
        "motor_stalled_y": motor_stalled_y,
        "belt_stalled_x": belt_stalled_x,
        "belt_stalled_y": belt_stalled_y,
        "stalled_axes": stalled_axes,
    }


def simulate_gcode(
    gcode_text: str,
    assembly: AssemblyModel,
    modal: ModalResult,
    kinematics: KinematicsReport,
    thermal: HotendThermalReport,
    minimum_cruise_ratio: float = 0.0,
    motion_limits: dict[str, Any] | None = None,
    pressure_advance_s: float | str | None = None,
    print_limits: PrintLimits | None = None,
) -> VirtualPrintReport:
    """Execute a virtual print of G-code through lookahead motion & multiphysics defect models.

    ``pressure_advance_s`` controls linear pressure advance along the toolpath:
      - ``None`` (default): starts at ``0.0`` and honors any inline ``SET_PRESSURE_ADVANCE``,
        ``M900``, or ``M572`` commands in ``gcode_text``.
      - ``"auto"``: applies the physics-predicted secant PA constant for the installed extruder,
        hotend, and active filament.
      - ``float``: applies a constant pressure-advance value in seconds (``0.0`` = PA off).
    """
    drive_limits = _resolve_gcode_drive_limits(assembly.spec, kinematics, motion_limits)
    moves, coverage = parse_gcode_with_coverage(gcode_text)
    if not moves:
        empty_status = (
            "unscored_unparsed" if coverage.unresolved_lines > 0 else "unscored_empty"
        )
        return VirtualPrintReport(
            limits=print_limits,
            total_time_s=0.0,
            total_moves=0,
            extrusion_moves=0,
            layer_count=0,
            filament_used_mm=0.0,
            filament_used_g=0.0,
            avg_print_speed_mm_s=0.0,
            peak_print_speed_mm_s=0.0,
            peak_volumetric_flow_mm3_s=0.0,
            max_ringing_severity=0.0,
            underextrusion_segments=0,
            ringing_segments=0,
            step_skip_segments=0,
            cooling_warning_layers=0,
            out_of_bounds_issues=[],
            print_quality_score=0.0,
            segments=[],
            max_ringing_amplitude_um=0.0,
            max_corner_smoothing_um=0.0,
            smoothing_segments=0,
            belt_slip_segments=0,
            quality_score_status=empty_status,
            gcode_coverage=coverage,
            motion_feasible=True,
            stalled_axes=list(drive_limits["stalled_axes"]),
            theoretical_time_s=0.0,
        )

    spec = assembly.spec
    kin = spec.kinematics
    fil_area = math.pi * (spec.toolhead.extruder.filament_diameter_mm * 0.5) ** 2

    # Check bounds on all move endpoints
    pts = np.array([m.end_mm for m in moves], dtype=float)
    oob_issues = check_trajectory_bounds(assembly, pts)

    # Klipper/Kalico lookahead: SCV or C^2 corner-spline junctions, plus optional S-curve passes
    # (shared with the belt drive simulator through printsim.gcode.trajectory).
    from printsim.gcode.trajectory import plan_moves, scurve_segment_timing

    n = len(moves)
    scv = kin.square_corner_velocity_mm_s
    planner_kin = print_limits.prepare_moves(moves, kin, fil_area) if print_limits else kin
    plan = plan_moves(moves, planner_kin)
    dirs = plan.dirs
    lengths = plan.lengths_mm
    v_targets = plan.v_targets_mm_s
    accels = plan.accels_mm_s2
    junction_v = plan.junction_v_mm_s
    corner_angles_deg = plan.corner_angles_deg
    max_jerk = float(plan.max_jerk_mm_s3)
    corner_blends = plan.corner_blends
    leg_trim_start = plan.leg_trim_start_mm
    leg_trim_end = plan.leg_trim_end_mm

    # Precompute segment profiles (trapezoid or 7-segment S-curve + C^2 corner-spline blends)
    t_accs = np.zeros(n, dtype=float)
    t_flats = np.zeros(n, dtype=float)
    t_decs = np.zeros(n, dtype=float)
    jerk_times = np.zeros((n, 2), dtype=float) if max_jerk > 0.0 else None
    d_accs = np.zeros(n, dtype=float)
    d_flats = np.zeros(n, dtype=float)
    d_decs = np.zeros(n, dtype=float)
    durations = np.zeros(n, dtype=float)
    v_peaks = np.zeros(n, dtype=float)
    for i, m in enumerate(moves):
        if lengths[i] <= 1e-6:
            durations[i] = plan.dwells_s[i]
            v_peaks[i] = 0.0
        else:
            leg_len = float(lengths[i])
            if leg_trim_start is not None and leg_trim_end is not None:
                leg_len = max(0.0, leg_len - float(leg_trim_start[i]) - float(leg_trim_end[i]))
            blend_t = 0.0
            if corner_blends is not None and corner_blends[i] is not None:
                blend_t = 2.0 * float(corner_blends[i].t_half_s)
            if max_jerk > 0.0:
                tj_a, ta_a, t_f, tj_d, ta_d, v_p, t_leg = scurve_segment_timing(
                    leg_len,
                    float(junction_v[i]),
                    float(v_targets[i]),
                    float(junction_v[i + 1]),
                    float(accels[i]),
                    max_jerk,
                    minimum_cruise_ratio=minimum_cruise_ratio,
                )
                t_a = 2.0 * tj_a + ta_a
                t_d = 2.0 * tj_d + ta_d
                jerk_times[i] = (tj_a, tj_d)
                d_a = 0.5 * (float(junction_v[i]) + v_p) * t_a
                d_d = 0.5 * (v_p + float(junction_v[i + 1])) * t_d
                d_f = max(leg_len - d_a - d_d, 0.0)
            else:
                t_a, t_f, t_d, d_a, d_f, d_d, v_p = _trapezoidal_segment_profile(
                    leg_len,
                    junction_v[i],
                    v_targets[i],
                    junction_v[i + 1],
                    accels[i],
                    minimum_cruise_ratio=minimum_cruise_ratio,
                )
                t_leg = t_a + t_f + t_d
            t_accs[i] = t_a
            # The preceding two-cubic blend has its own speed and extrusion
            # ratio transition. Only the trimmed leg cruises at the peak.
            t_flats[i] = t_f
            t_decs[i] = t_d
            d_accs[i] = d_a
            d_flats[i] = d_f
            d_decs[i] = d_d
            durations[i] = t_leg + blend_t
            v_peaks[i] = v_p

    # Physical modal & input-shaper response per axis for junction ringing + corner smoothing
    fallback_f = max(float(modal.fundamental_freq_hz), 5.0)
    fallback_zeta = max(float(modal.frame_damping_ratio), 0.02)
    ei_defs = resolve_shaper_ei_defs(kin.shaper_ei_defs, kin.shaper_firmware)
    f_nx, zeta_x, v_sh_x, smooth_sh_x = _resolve_axis_shaper_response(
        modal.shaper_x, modal.shaper_graph_x, kin.input_shaper, fallback_f, fallback_zeta, ei_defs
    )
    f_ny, zeta_y, v_sh_y, smooth_sh_y = _resolve_axis_shaper_response(
        modal.shaper_y, modal.shaper_graph_y, kin.input_shaper, fallback_f, fallback_zeta, ei_defs
    )
    # CoreXY A/B belt tension mismatch couples X and Y modes; the primary shaper tuned to f_nx
    # imperfectly cancels cross-coupled excitation at f_ny (and vice versa).
    mismatch_pct = (
        max(0.0, float(spec.effective_belt_tension_mismatch_pct))
        if spec.architecture == "corexy"
        else 0.0
    )
    eta_xy_cross = min(0.45, 0.008 * mismatch_pct)
    v_cross_x_to_y = (
        float(estimate_shaper(smooth_sh_x, [f_ny], test_damping_ratio=zeta_y)[0])
        if (eta_xy_cross > 0.0 and smooth_sh_x is not None)
        else 1.0
    )
    v_cross_y_to_x = (
        float(estimate_shaper(smooth_sh_y, [f_nx], test_damping_ratio=zeta_x)[0])
        if (eta_xy_cross > 0.0 and smooth_sh_y is not None)
        else 1.0
    )

    corner_smoothing_um_by_accel: dict[float, tuple[float, float]] = {}

    check_motor = bool(drive_limits["check_motor"])
    check_belt = bool(drive_limits["check_belt"])
    is_real_kin = bool(drive_limits["is_real_kin"])
    independent_axes = bool(drive_limits["independent_axes"])
    max_motor_accel = float(drive_limits["max_motor_accel"])
    motor_accel_x = float(drive_limits["motor_accel_x"])
    motor_accel_y = float(drive_limits["motor_accel_y"])
    belt_max_accel = float(drive_limits["belt_max_accel"])
    belt_accel_x = drive_limits["belt_accel_x"]
    belt_accel_y = drive_limits["belt_accel_y"]
    motor_stalled_x = bool(drive_limits["motor_stalled_x"])
    motor_stalled_y = bool(drive_limits["motor_stalled_y"])
    belt_stalled_x = bool(drive_limits["belt_stalled_x"])
    belt_stalled_y = bool(drive_limits["belt_stalled_y"])
    stalled_axes: list[str] = list(drive_limits["stalled_axes"])
    max_flow = thermal.max_volumetric_flow_mm3_s

    # Rank 12: transient filament-path compliance & pressure-advance history model
    pa_model = build_extrusion_pressure_model(spec, thermal)
    pa_tracker = ToolpathPressureTracker(pa_model) if pa_model is not None else None
    pa_recommended_s = pa_model.recommended_pressure_advance_s if pa_model is not None else 0.0
    pa_schedule: list[tuple[int, float]] = []
    pa_sched_idx = 0
    if isinstance(pressure_advance_s, str):
        if pressure_advance_s.strip().lower() == "auto":
            active_pa_s = pa_recommended_s
        else:
            active_pa_s = max(0.0, float(pressure_advance_s))
    elif pressure_advance_s is not None:
        active_pa_s = max(0.0, float(pressure_advance_s))
    else:
        active_pa_s = 0.0
        pa_schedule = _parse_gcode_pa_schedule(gcode_text)
    pa_enabled = active_pa_s > 0.0

    # Rank 17: path-aware motor torque/force margin evaluator at actual speed & XY direction
    path_drive_model: PathDriveModel | None = (
        build_path_drive_model(assembly) if (check_motor and is_real_kin) else None
    )
    min_motor_margin_all = math.inf
    min_motor_margin_ext = math.inf
    worst_margin_speed_mm_s = 0.0
    worst_margin_dir_deg = 0.0
    worst_margin_actuator = "none"

    segments: list[ToolpathSegmentResult] = []
    total_time = 0.0
    total_fil_mm = 0.0
    net_cmd_fil_mm = 0.0
    ext_dist = 0.0
    ext_time = 0.0
    peak_speed = 0.0
    peak_accel = 0.0
    peak_flow = 0.0
    max_ringing = 0.0
    max_ringing_um = 0.0
    max_smoothing_um = 0.0
    underext_count = 0
    ringing_count = 0
    smoothing_count = 0
    step_skip_count = 0
    belt_slip_count = 0
    motion_fault_count = 0
    infeasible_count = 0

    # Physical discretization-invariant defect accumulators
    underext_length_mm = 0.0
    underext_volume_mm3 = 0.0
    underext_duration_s = 0.0
    ringing_length_mm = 0.0
    ringing_duration_s = 0.0
    smoothing_length_mm = 0.0
    step_skip_length_mm = 0.0
    step_skip_max_ratio = 0.0
    belt_slip_length_mm = 0.0
    belt_slip_max_ratio = 0.0
    motion_fault_length_mm = 0.0
    infeasible_length_mm = 0.0
    infeasible_axes_set: set[str] = set()

    # Continuous physical ringing decay envelope (amplitudes decay smoothly across
    # subdivided collinear segments so affected length/duration is discretization-invariant)
    ring_env_amp_um = 0.0
    ring_env_decay_rate = 2.0 * math.pi * fallback_f * fallback_zeta

    layer_times: dict[int, float] = {}
    fil_area_m2 = fil_area * 1e-6

    for i, m in enumerate(moves):
        dt = float(durations[i])
        v_peak = float(v_peaks[i])
        total_time += dt
        net_cmd_fil_mm += float(m.extrude_mm)
        layer_times[m.layer_index] = layer_times.get(m.layer_index, 0.0) + dt

        # Advance inline PA schedule when pressure_advance_s is sourced from G-code
        if pa_schedule and m.source_line is not None:
            while pa_sched_idx < len(pa_schedule) and pa_schedule[pa_sched_idx][0] <= m.source_line:
                active_pa_s = pa_schedule[pa_sched_idx][1]
                if active_pa_s > 0.0:
                    pa_enabled = True
                pa_sched_idx += 1

        # Peak instantaneous volumetric flow (mm^3/s) for proportional linear extrusion
        is_xy_ext = m.is_extrusion and lengths[i] > 1e-6
        linear_vol_mm3_per_mm = (
            (m.extrude_mm * fil_area / float(lengths[i])) if is_xy_ext else 0.0
        )
        peak_segment_flow = linear_vol_mm3_per_mm * v_peak if is_xy_ext else 0.0

        # Rank 12: propagate transient extrusion pressure state across consecutive moves
        seg_pa_dep_mm3 = 0.0
        seg_pa_err_mm3 = 0.0
        seg_pa_abs_err_mm3 = 0.0
        seg_pa_max_lag_mm3_s = 0.0
        seg_pa_p_end_mpa = 0.0
        if pa_tracker is not None and pa_model is not None:
            if is_xy_ext:
                extrude_ratio = float(m.extrude_mm) / float(lengths[i])
                blend = corner_blends[i] if corner_blends is not None else None
                pa_seg = pa_tracker.advance_extrusion_segment(
                    t_acc_s=float(t_accs[i]),
                    t_flat_s=float(t_flats[i]),
                    t_dec_s=float(t_decs[i]),
                    v_entry_m_s=float(junction_v[i]) * 1e-3,
                    v_peak_m_s=v_peak * 1e-3,
                    v_exit_m_s=float(junction_v[i + 1]) * 1e-3,
                    accel_m_s2=float(accels[i]) * 1e-3,
                    extrude_ratio=extrude_ratio,
                    pressure_advance_s=active_pa_s,
                    t_jerk_acc_s=float(jerk_times[i, 0]) if jerk_times is not None else 0.0,
                    t_jerk_dec_s=float(jerk_times[i, 1]) if jerk_times is not None else 0.0,
                    blend_half_s=blend.t_half_s if blend is not None else 0.0,
                    blend_entry_ratio=(
                        moves[i - 1].extrude_mm / lengths[i - 1] if blend is not None else 0.0
                    ),
                )
                seg_pa_dep_mm3 = pa_seg.outflow_m * fil_area_m2 * 1e9
                seg_pa_err_mm3 = (pa_seg.outflow_m - pa_seg.nominal_m) * fil_area_m2 * 1e9
                seg_pa_abs_err_mm3 = (pa_seg.missing_m + pa_seg.excess_m) * fil_area_m2 * 1e9
                seg_pa_max_lag_mm3_s = pa_seg.max_lag_error_m_s * fil_area_m2 * 1e9
                seg_pa_p_end_mpa = pa_model.pressure_pa(pa_seg.end_compression_m) * 1e-6
            else:
                pa_seg = pa_tracker.advance_non_extrusion_segment(
                    dt_s=dt,
                    extrude_m=float(m.extrude_mm) * 1e-3,
                    pressure_advance_s=active_pa_s,
                )
                seg_pa_dep_mm3 = pa_seg.outflow_m * fil_area_m2 * 1e9
                seg_pa_err_mm3 = seg_pa_dep_mm3  # Non-extrusion outflow is ooze
                seg_pa_p_end_mpa = pa_model.pressure_pa(pa_seg.end_compression_m) * 1e-6

        amp_um = 0.0
        ringing_sev = 0.0
        corner_smooth_um = 0.0
        entry_ring_amp = 0.0
        d_vis_seg = 0.0
        seg_underext_start = 0.0
        seg_underext_len = 0.0
        seg_underext_dur = 0.0
        seg_decay_rate = ring_env_decay_rate

        if is_xy_ext:
            ext_dist += float(lengths[i])
            ext_time += dt
            total_fil_mm += m.extrude_mm
            peak_speed = max(peak_speed, v_peak)
            # Peak tangential acceleration on the extrusion leg. A short S-curve
            # may reverse jerk before it reaches the requested acceleration.
            if jerk_times is not None:
                peak_accel = max(peak_accel, max_jerk * float(max(jerk_times[i])))
            elif t_accs[i] > 0 or t_decs[i] > 0:
                peak_accel = max(peak_accel, float(accels[i]))
            peak_flow = max(peak_flow, peak_segment_flow)

            # Skip artificial interior impulses on collinear subdivisions with continuous
            # velocity and unchanged target speed/accel (equivalent G-code representation).
            is_collinear_continuation = (
                i > 0
                and lengths[i - 1] > 1e-6
                and junction_v[i] > 1e-6
                and corner_angles_deg[i] < 1e-3
                and abs(float(v_targets[i]) - float(v_targets[i - 1])) <= 1e-3
                and abs(float(accels[i]) - float(accels[i - 1])) <= 1e-3
            )
            if is_collinear_continuation:
                dv_xy = np.zeros(2, dtype=float)
                dv_mm_s = 0.0
            else:
                v_in_xy = (
                    v_peaks[i - 1] * dirs[i - 1, :2]
                    if i > 0 and lengths[i - 1] > 1e-6
                    else np.zeros(2, dtype=float)
                )
                v_out_xy = v_peak * dirs[i, :2]
                dv_xy = v_out_xy - v_in_xy
                dv_mm_s = float(np.linalg.norm(dv_xy))

            if dv_mm_s > 1e-6:
                wx = abs(float(dv_xy[0]))
                wy = abs(float(dv_xy[1]))
                if wx + wy <= 1e-9:
                    wx = abs(float(dirs[i, 0]))
                    wy = abs(float(dirs[i, 1]))
                w_sum = max(wx + wy, 1e-9)
                f_n = (wx * f_nx + wy * f_ny) / w_sum
                zeta_eff = (wx * zeta_x + wy * zeta_y) / w_sum
                v_shaper = (wx * v_sh_x + wy * v_sh_y) / w_sum
                omega_n = 2.0 * math.pi * f_n
                seg_decay_rate = max(1e-3, zeta_eff * omega_n)
                dv_m_s = dv_mm_s * 1e-3
                a_m_s2 = float(accels[i]) * 1e-3
                # Finite-jerk / C^2 corner-spline continuous-acceleration Fourier attenuation
                # (1.0 identically when max_jerk == 0 and corner_spline_tolerance == 0)
                c2_atten = 1.0
                blend_i = corner_blends[i] if (corner_blends is not None) else None
                if blend_i is not None and blend_i.t_half_s > 1e-9:
                    u_c = f_n * float(blend_i.t_half_s)
                    sinc_c = math.sin(math.pi * u_c) / (math.pi * u_c) if u_c > 1e-6 else 1.0
                    c2_atten *= max(0.05, sinc_c * sinc_c)
                elif max_jerk > 0.0:
                    tj_est = float(accels[i]) / max_jerk
                    u_j = f_n * tj_est
                    sinc_j = abs(math.sin(math.pi * u_j) / (math.pi * u_j)) if u_j > 1e-6 else 1.0
                    c2_atten *= max(0.15, sinc_j)
                amp_direct_um = min(dv_m_s / omega_n, a_m_s2 / (omega_n * omega_n)) * v_shaper * c2_atten * 1e6
                if eta_xy_cross > 0.0:
                    # Cross-axis CoreXY A/B mismatch beat-frequency ringing (RSS with direct mode)
                    omega_nx = 2.0 * math.pi * f_nx
                    omega_ny = 2.0 * math.pi * f_ny
                    dv_x_m = abs(float(dv_xy[0])) * 1e-3
                    dv_y_m = abs(float(dv_xy[1])) * 1e-3
                    amp_cxy = eta_xy_cross * min(dv_x_m / omega_ny, a_m_s2 / (omega_ny * omega_ny)) * v_cross_x_to_y * c2_atten * 1e6
                    amp_cyx = eta_xy_cross * min(dv_y_m / omega_nx, a_m_s2 / (omega_nx * omega_nx)) * v_cross_y_to_x * c2_atten * 1e6
                    amp_um = math.sqrt(amp_direct_um**2 + amp_cxy**2 + amp_cyx**2)
                else:
                    amp_um = amp_direct_um
                ringing_sev = amp_um / RINGING_SEVERE_AMPLITUDE_UM
                max_ringing_um = max(max_ringing_um, amp_um)
                max_ringing = max(max_ringing, ringing_sev)

                if corner_angles_deg[i] >= 15.0:
                    # Corner smoothing depends only on (axis shaper, accel); G-code uses a handful
                    # of distinct accelerations, so memoize instead of re-evaluating per corner.
                    accel_i = float(accels[i])
                    sm_pair = corner_smoothing_um_by_accel.get(accel_i)
                    if sm_pair is None:
                        sm_pair = (
                            get_shaper_smoothing(smooth_sh_x, accel=accel_i, scv=scv) * 1e3
                            if smooth_sh_x is not None
                            else 0.0,
                            get_shaper_smoothing(smooth_sh_y, accel=accel_i, scv=scv) * 1e3
                            if smooth_sh_y is not None
                            else 0.0,
                        )
                        corner_smoothing_um_by_accel[accel_i] = sm_pair
                    sm_x_um, sm_y_um = sm_pair
                    # Geometric turn-angle scaling: 1.0 at 90 deg, smaller for shallow bends, up to sqrt(2) at 180 deg
                    angle_scale = math.sin(0.5 * math.radians(float(corner_angles_deg[i]))) / math.sin(0.25 * math.pi)
                    shaper_smooth_um = ((wx * sm_x_um + wy * sm_y_um) / w_sum) * angle_scale
                    if blend_i is not None:
                        # Blend replaces sharp corner kink with bounded geometric deviation (<= tol)
                        # combined in quadrature with post-shaper smoothing.
                        spline_dev_um = float(blend_i.deviation_mm) * 1000.0
                        corner_smooth_um = math.hypot(shaper_smooth_um * 0.78, spline_dev_um)
                    else:
                        corner_smooth_um = shaper_smooth_um
                    max_smoothing_um = max(max_smoothing_um, corner_smooth_um)

            # Propagate physical ringing decay across this extrusion segment
            if amp_um >= ring_env_amp_um:
                entry_ring_amp = amp_um
                if amp_um > 0.0:
                    ring_env_decay_rate = seg_decay_rate
            else:
                entry_ring_amp = ring_env_amp_um

            if entry_ring_amp >= RINGING_VISIBLE_AMPLITUDE_UM and dt > 0.0:
                if entry_ring_amp == RINGING_VISIBLE_AMPLITUDE_UM:
                    t_vis_seg = 0.0
                else:
                    t_vis_seg = min(
                        dt,
                        math.log(entry_ring_amp / RINGING_VISIBLE_AMPLITUDE_UM)
                        / max(ring_env_decay_rate, 1e-6),
                    )
                if t_vis_seg > 0.0:
                    d_vis_seg = _trapezoid_distance_at_time(
                        t_vis_seg,
                        float(junction_v[i]),
                        v_peak,
                        float(accels[i]),
                        float(t_accs[i]),
                        float(t_flats[i]),
                        float(t_decs[i]),
                        float(d_accs[i]),
                        float(d_flats[i]),
                        float(d_decs[i]),
                    )
                    ringing_duration_s += t_vis_seg
                    ringing_length_mm += d_vis_seg
            ring_env_amp_um = (
                entry_ring_amp * math.exp(-ring_env_decay_rate * dt) if dt > 0.0 else entry_ring_amp
            )
        else:
            # Non-extrusion moves (travel, retract, dwell): ringing decays with time
            if dt > 0.0 and ring_env_amp_um > 0.0:
                ring_env_amp_um *= math.exp(-ring_env_decay_rate * dt)

        # Evaluate all defect mechanisms independently (Rank 13), while keeping primary
        # severity-ordered `defect` for heatmap coloring compatibility.
        seg_defects: list[str] = []
        defect = "travel" if not is_xy_ext else "ok"
        seg_len = float(lengths[i])
        accel_i = float(accels[i])
        moves_x = abs(float(m.end_mm[0]) - float(m.start_mm[0])) > 1e-6
        moves_y = abs(float(m.end_mm[1]) - float(m.start_mm[1])) > 1e-6
        moves_xy = moves_x or moves_y

        move_motor_stalled = (moves_x and motor_stalled_x) or (moves_y and motor_stalled_y)
        move_belt_stalled = (moves_x and belt_stalled_x) or (moves_y and belt_stalled_y)
        move_infeasible = move_motor_stalled or move_belt_stalled
        seg_motion_feasible = not move_infeasible

        if move_infeasible:
            infeasible_count += 1
            infeasible_length_mm += seg_len
            if moves_x and (motor_stalled_x or belt_stalled_x):
                infeasible_axes_set.add("X")
            if moves_y and (motor_stalled_y or belt_stalled_y):
                infeasible_axes_set.add("Y")

        # Rank 17: evaluate per-segment motor torque/force margin at actual peak speed & XY direction
        seg_pm: PathMotorMarginResult | None = None
        seg_skip_len = 0.0
        seg_motor_margin: float | None = None
        seg_motor_avail_nm = 0.0
        seg_motor_req_nm = 0.0
        seg_motor_rpm = 0.0
        seg_motor_act = "none"
        if path_drive_model is not None and moves_xy:
            mid_xy = (
                0.5 * (float(m.start_mm[0]) + float(m.end_mm[0])),
                0.5 * (float(m.start_mm[1]) + float(m.end_mm[1])),
            )
            seg_pm, seg_skip_len = path_drive_model.evaluate_segment_profile(
                v_entry_mm_s=float(junction_v[i]),
                v_peak_mm_s=v_peak,
                v_exit_mm_s=float(junction_v[i + 1]),
                accel_mm_s2=accel_i,
                dir_xy=(float(dirs[i, 0]), float(dirs[i, 1])),
                t_acc_s=float(t_accs[i]),
                t_flat_s=float(t_flats[i]),
                t_dec_s=float(t_decs[i]),
                d_acc_mm=float(d_accs[i]),
                d_flat_mm=float(d_flats[i]),
                d_dec_mm=float(d_decs[i]),
                pos_xy_mm=mid_xy,
            )
            eff_margin = 0.0 if move_motor_stalled else min(seg_pm.torque_margin, 999.0)
            seg_motor_margin = eff_margin
            seg_motor_avail_nm = seg_pm.available_torque_nm
            seg_motor_req_nm = seg_pm.required_torque_nm
            seg_motor_rpm = seg_pm.peak_motor_rpm
            seg_motor_act = seg_pm.limiting_motor
            if eff_margin < min_motor_margin_all:
                min_motor_margin_all = eff_margin
                worst_margin_speed_mm_s = v_peak
                worst_margin_dir_deg = math.degrees(
                    math.atan2(abs(float(dirs[i, 1])), abs(float(dirs[i, 0])))
                )
                worst_margin_actuator = seg_pm.limiting_motor
            if is_xy_ext and eff_margin < min_motor_margin_ext:
                min_motor_margin_ext = eff_margin

        if is_xy_ext:
            if not check_motor:
                exceeds_motor = False
            elif move_motor_stalled:
                exceeds_motor = True
            elif seg_pm is not None:
                exceeds_motor = seg_pm.step_skip
            elif independent_axes:
                accel_x_i = accel_i * abs(float(dirs[i, 0]))
                accel_y_i = accel_i * abs(float(dirs[i, 1]))
                exceeds_motor = (
                    (moves_x and motor_accel_x > 0.0 and accel_x_i > motor_accel_x * 1.15)
                    or (moves_y and motor_accel_y > 0.0 and accel_y_i > motor_accel_y * 1.15)
                )
            else:
                exceeds_motor = moves_xy and max_motor_accel > 0.0 and accel_i > max_motor_accel * 1.15

            belt_ratio = 0.0
            if check_belt and independent_axes:
                if moves_x and belt_accel_x is not None and belt_accel_x > 0.0:
                    belt_ratio = accel_i * abs(float(dirs[i, 0])) / belt_accel_x
                if moves_y and belt_accel_y is not None and belt_accel_y > 0.0:
                    belt_ratio = max(belt_ratio, accel_i * abs(float(dirs[i, 1])) / belt_accel_y)
            elif check_belt and moves_xy and belt_max_accel > 0.0:
                belt_ratio = accel_i / belt_max_accel
            path_belt_risk = (
                check_belt
                and seg_pm is not None
                and seg_pm.belt_slack_tension_n is not None
                and (seg_pm.belt_unloading or seg_pm.belt_tooth_jump_risk)
            )
            exceeds_belt = move_belt_stalled or belt_ratio > 1.0 or path_belt_risk
            exceeds_flow = (
                peak_segment_flow > max_flow * 1.03
                if max_flow > 0.0
                else peak_segment_flow > 0.0
            )
            exceeds_ringing = amp_um >= RINGING_VISIBLE_AMPLITUDE_UM
            exceeds_smoothing = corner_smooth_um > CORNER_SMOOTHING_LIMIT_UM

            if move_motor_stalled:
                step_skip_max_ratio = max(step_skip_max_ratio, 10.0)
            elif check_motor:
                if seg_pm is not None:
                    demand_ratio = (
                        min(10.0, 1.0 / max(seg_pm.torque_margin, 1e-6))
                        if math.isfinite(seg_pm.torque_margin)
                        else 0.0
                    )
                    step_skip_max_ratio = max(step_skip_max_ratio, demand_ratio)
                elif independent_axes:
                    if moves_x and motor_accel_x > 1e-9:
                        step_skip_max_ratio = max(
                            step_skip_max_ratio, (accel_i * abs(float(dirs[i, 0]))) / motor_accel_x
                        )
                    if moves_y and motor_accel_y > 1e-9:
                        step_skip_max_ratio = max(
                            step_skip_max_ratio, (accel_i * abs(float(dirs[i, 1]))) / motor_accel_y
                        )
                elif moves_xy and max_motor_accel > 1e-9:
                    step_skip_max_ratio = max(step_skip_max_ratio, accel_i / max_motor_accel)

            if move_belt_stalled:
                belt_slip_max_ratio = max(belt_slip_max_ratio, 10.0)
            else:
                belt_slip_max_ratio = max(belt_slip_max_ratio, belt_ratio)

            seg_motor_fault_len = 0.0
            if exceeds_motor:
                step_skip_count += 1
                seg_motor_fault_len = (
                    seg_len
                    if (move_motor_stalled or seg_pm is None)
                    else max(seg_skip_len, 0.0)
                )
                step_skip_length_mm += seg_motor_fault_len
                seg_defects.append("step_skip")
            if exceeds_belt:
                belt_slip_count += 1
                belt_slip_length_mm += seg_len
                seg_defects.append("belt_slip")
            if move_infeasible:
                seg_defects.append("infeasible_motion")
            if exceeds_motor or exceeds_belt:
                motion_fault_count += 1
                motion_fault_length_mm += seg_len if exceeds_belt else seg_motor_fault_len
            if exceeds_flow:
                underext_count += 1
                seg_defects.append("underextrusion")
                v_flow_limit = (
                    (max_flow * 1.03) / linear_vol_mm3_per_mm
                    if (max_flow > 0.0 and linear_vol_mm3_per_mm > 1e-12)
                    else 0.0
                )
                seg_underext_dur, seg_underext_len = _trapezoid_exceedance_above_speed(
                    v_flow_limit,
                    float(junction_v[i]),
                    v_peak,
                    float(junction_v[i + 1]),
                    accel_i,
                    seg_len,
                    float(t_accs[i]),
                    float(t_flats[i]),
                    float(t_decs[i]),
                    float(d_flats[i]),
                )
                if seg_underext_len > 0.0 and accel_i > 1e-6:
                    # Solve v² = v_entry² + 2 a s for the first crossing.
                    seg_underext_start = min(
                        seg_len - seg_underext_len,
                        max(0.0, (v_flow_limit**2 - float(junction_v[i])**2) / (2.0 * accel_i)),
                    )
                underext_duration_s += seg_underext_dur
                underext_length_mm += seg_underext_len
                underext_volume_mm3 += seg_underext_len * linear_vol_mm3_per_mm
            if exceeds_ringing:
                ringing_count += 1
                seg_defects.append("ringing")
            if exceeds_smoothing:
                smoothing_count += 1
                seg_defects.append("smoothing")
                # Geometric fillet tangent length around the smoothed corner (independent of leg length)
                alpha_rad = math.radians(min(179.0, max(1.0, float(corner_angles_deg[i]))))
                phi_rad = 0.5 * (math.pi - alpha_rad)
                delta_mm = corner_smooth_um * 1e-3
                d_tan_mm = delta_mm * math.cos(phi_rad) / max(1.0 - math.sin(phi_rad), 1e-6)
                smoothing_length_mm += 2.0 * d_tan_mm

            if seg_defects:
                defect = seg_defects[0]
        elif move_infeasible:
            # Travel move on a stalled axis is still physically infeasible.
            if move_motor_stalled:
                step_skip_count += 1
                step_skip_length_mm += seg_len
                step_skip_max_ratio = max(step_skip_max_ratio, 10.0)
                seg_defects.append("step_skip")
            if move_belt_stalled:
                belt_slip_count += 1
                belt_slip_length_mm += seg_len
                belt_slip_max_ratio = max(belt_slip_max_ratio, 10.0)
                seg_defects.append("belt_slip")
            seg_defects.append("infeasible_motion")
            motion_fault_count += 1
            motion_fault_length_mm += seg_len
            defect = seg_defects[0]
        elif seg_pm is not None and seg_pm.step_skip:
            # High-speed or worst-direction travel move exceeds motor pull-out torque
            demand_ratio = (
                min(10.0, 1.0 / max(seg_pm.torque_margin, 1e-6))
                if math.isfinite(seg_pm.torque_margin)
                else 10.0
            )
            step_skip_count += 1
            step_skip_length_mm += max(seg_skip_len, 0.0)
            step_skip_max_ratio = max(step_skip_max_ratio, demand_ratio)
            seg_defects.append("step_skip")
            defect = "step_skip"

        segments.append(
            ToolpathSegmentResult(
                index=m.index,
                layer_index=m.layer_index,
                start_mm=list(m.start_mm),
                end_mm=list(m.end_mm),
                is_extrusion=m.is_extrusion,
                duration_s=dt,
                peak_speed_mm_s=v_peak,
                volumetric_flow_mm3_s=m.extrude_mm * fil_area / dt if is_xy_ext and dt > 0.0 else 0.0,
                ringing_severity=ringing_sev,
                defect=defect,
                ringing_amplitude_um=amp_um,
                ringing_entry_um=entry_ring_amp,
                ringing_visible_length_mm=min(d_vis_seg, seg_len),
                corner_smoothing_um=corner_smooth_um,
                source_line=m.source_line,
                defects=seg_defects,
                dwell_s=m.dwell_s,
                peak_volumetric_flow_mm3_s=peak_segment_flow,
                underextrusion_length_mm=seg_underext_len,
                underextrusion_start_mm=seg_underext_start,
                underextrusion_duration_s=seg_underext_dur,
                motion_feasible=seg_motion_feasible,
                pa_deposited_volume_mm3=seg_pa_dep_mm3,
                pa_volume_error_mm3=seg_pa_err_mm3,
                pa_abs_volume_error_mm3=seg_pa_abs_err_mm3,
                pa_max_lag_error_mm3_s=seg_pa_max_lag_mm3_s,
                pa_pressure_end_mpa=seg_pa_p_end_mpa,
                motor_torque_margin=seg_motor_margin,
                motor_available_torque_nm=seg_motor_avail_nm,
                motor_required_torque_nm=seg_motor_req_nm,
                motor_peak_rpm=seg_motor_rpm,
                motor_limiting_actuator=seg_motor_act,
            )
        )

    if pa_tracker is not None:
        pa_tracker.finish(active_pa_s)

    extrusion_move_count = sum(1 for m in moves if m.is_extrusion)
    extruded_volume_mm3 = total_fil_mm * fil_area
    pa_net_cmd_vol_mm3 = net_cmd_fil_mm * fil_area
    if pa_tracker is not None and pa_model is not None:
        pa_dep_vol_mm3 = pa_tracker.total_extrusion_outflow_m * fil_area_m2 * 1e9
        pa_ooze_vol_mm3 = pa_tracker.total_ooze_outflow_m * fil_area_m2 * 1e9
        pa_resid_vol_mm3 = pa_tracker.compression_m * fil_area_m2 * 1e9
        pa_miss_vol_mm3 = pa_tracker.total_missing_m * fil_area_m2 * 1e9
        pa_exc_vol_mm3 = pa_tracker.total_excess_m * fil_area_m2 * 1e9
        pa_vol_err_mm3 = pa_miss_vol_mm3 + pa_exc_vol_mm3
        pa_signed_err_mm3 = pa_dep_vol_mm3 - extruded_volume_mm3
        pa_max_lag_mm3_s = pa_tracker.max_lag_error_m_s * fil_area_m2 * 1e9
        pa_max_p_mpa = pa_model.pressure_pa(pa_tracker.max_compression_m) * 1e-6
    else:
        pa_dep_vol_mm3 = extruded_volume_mm3
        pa_ooze_vol_mm3 = 0.0
        pa_resid_vol_mm3 = 0.0
        pa_miss_vol_mm3 = 0.0
        pa_exc_vol_mm3 = 0.0
        pa_vol_err_mm3 = 0.0
        pa_signed_err_mm3 = 0.0
        pa_max_lag_mm3_s = 0.0
        pa_max_p_mpa = 0.0

    min_motor_margin_report = (
        min_motor_margin_all if math.isfinite(min_motor_margin_all) else 0.0
    )
    min_ext_margin_report = (
        min_motor_margin_ext if math.isfinite(min_motor_margin_ext) else min_motor_margin_report
    )
    smoothing_length_mm = min(smoothing_length_mm, ext_dist)
    ringing_length_mm = min(ringing_length_mm, ext_dist)

    underext_max_ratio = (
        peak_flow / max_flow
        if max_flow > 1e-9
        else (10.0 if peak_flow > 0.0 else 0.0)
    )
    underext_max_excess = max(0.0, peak_flow - max_flow) if peak_flow > 0.0 else 0.0

    # Part cooling check: min layer time threshold improves with higher cooling fan CFM
    min_safe_layer_s = max(2.0, 12.0 - 0.75 * spec.toolhead.hotend.part_cooling_cfm)
    short_layers = {layer for layer, t in layer_times.items() if t < min_safe_layer_s}
    cooling_warn_layers = len(short_layers)
    for segment in segments:
        segment.cooling_warning = segment.is_extrusion and segment.layer_index in short_layers

    motion_feasible = infeasible_count == 0
    infeasible_axes = [ax for ax in ("X", "Y") if ax in infeasible_axes_set]

    if not motion_feasible:
        quality = 0.0
        quality_status = "infeasible_motion"
    elif extrusion_move_count == 0 or ext_dist <= 1e-9:
        quality = 0.0
        quality_status = "unscored_no_extrusion"
    else:
        ext_len_denom = max(ext_dist, 1e-9)
        ext_vol_denom = max(extruded_volume_mm3, 1e-9)

        # Discretization-invariant physical defect penalties
        motion_len_frac = min(1.0, motion_fault_length_mm / ext_len_denom)
        motor_excess = (
            max(0.0, (step_skip_max_ratio - 1.0) if path_drive_model is not None else (step_skip_max_ratio / 1.15 - 1.0))
            if step_skip_count > 0
            else 0.0
        )
        belt_excess = max(0.0, belt_slip_max_ratio - 1.0) if belt_slip_count > 0 else 0.0
        motion_worst_excess = max(motor_excess, belt_excess)
        motion_pen = (
            50.0 * motion_len_frac + 15.0 * min(1.0, motion_worst_excess)
            if motion_fault_length_mm > 0.0
            else 0.0
        )

        underext_len_frac = min(1.0, underext_length_mm / ext_len_denom)
        underext_vol_frac = min(1.0, underext_volume_mm3 / ext_vol_denom)
        underext_extent = 0.5 * (underext_len_frac + underext_vol_frac)
        underext_worst_excess = (
            max(0.0, underext_max_ratio - 1.03) if underext_count > 0 else 0.0
        )
        underext_pen = (
            35.0 * underext_extent + 10.0 * min(1.0, underext_worst_excess)
            if underext_count > 0
            else 0.0
        )

        ringing_len_frac = min(1.0, ringing_length_mm / ext_len_denom)
        ringing_worst_excess = (
            max(
                0.0,
                (max_ringing_um - RINGING_VISIBLE_AMPLITUDE_UM)
                / max(RINGING_SEVERE_AMPLITUDE_UM - RINGING_VISIBLE_AMPLITUDE_UM, 1e-6),
            )
            if ringing_count > 0
            else 0.0
        )
        ringing_pen = (
            22.0 * ringing_len_frac + 8.0 * min(1.0, ringing_worst_excess)
            if (ringing_length_mm > 0.0 or ringing_count > 0)
            else 0.0
        )

        smooth_len_frac = min(1.0, smoothing_length_mm / ext_len_denom)
        smooth_worst_excess = (
            max(
                0.0,
                (max_smoothing_um - CORNER_SMOOTHING_LIMIT_UM)
                / max(CORNER_SMOOTHING_LIMIT_UM, 1e-6),
            )
            if smoothing_count > 0
            else 0.0
        )
        smooth_pen = (
            6.0 * smooth_len_frac + 6.0 * min(1.0, smooth_worst_excess)
            if smoothing_count > 0
            else 0.0
        )

        cool_frac = cooling_warn_layers / max(1, len(layer_times))

        # Composite virtual print quality score (0..100)
        penalty = (
            motion_pen
            + underext_pen
            + ringing_pen
            + smooth_pen
            + 15.0 * cool_frac
            + (25.0 if oob_issues else 0.0)
            + (20.0 if thermal.heat_creep_risk else 0.0)
        )
        quality = max(0.0, min(100.0, 100.0 - penalty))
        quality_status = (
            "partial_coverage" if coverage.unresolved_lines > 0 else "scored"
        )

    # Filament mass using selected filament density from FILAMENT_CATALOG
    fil_spec = FILAMENT_CATALOG.get(thermal.filament_id) or get_filament("pla")
    fil_density_g_cm3 = fil_spec.density_kg_m3 * 1e-3
    fil_g = (extruded_volume_mm3 * 1e-3) * fil_density_g_cm3

    avg_print_speed = ext_dist / max(ext_time, 1e-6) if ext_dist > 1e-9 else 0.0
    ln10 = math.log(10.0)
    x_ring_decay_90_mm = (
        avg_print_speed * ln10 / (2.0 * math.pi * max(f_nx, 1.0) * max(zeta_x, 1e-4))
        if avg_print_speed > 0.0
        else 0.0
    )
    y_ring_decay_90_mm = (
        avg_print_speed * ln10 / (2.0 * math.pi * max(f_ny, 1.0) * max(zeta_y, 1e-4))
        if avg_print_speed > 0.0
        else 0.0
    )

    return VirtualPrintReport(
        total_time_s=total_time,
        total_moves=len(moves),
        extrusion_moves=extrusion_move_count,
        layer_count=len(layer_times),
        filament_used_mm=total_fil_mm,
        filament_used_g=fil_g,
        avg_print_speed_mm_s=avg_print_speed,
        peak_print_speed_mm_s=peak_speed,
        limits=print_limits,
        peak_accel_mm_s2=peak_accel,
        peak_volumetric_flow_mm3_s=peak_flow,
        max_ringing_severity=max_ringing,
        underextrusion_segments=underext_count,
        ringing_segments=ringing_count,
        step_skip_segments=step_skip_count,
        cooling_warning_layers=cooling_warn_layers,
        out_of_bounds_issues=oob_issues,
        print_quality_score=quality,
        segments=segments,
        max_ringing_amplitude_um=max_ringing_um,
        max_corner_smoothing_um=max_smoothing_um,
        smoothing_segments=smoothing_count,
        belt_slip_segments=belt_slip_count,
        quality_score_status=quality_status,
        gcode_coverage=coverage,
        extruded_length_mm=ext_dist,
        extruded_volume_mm3=extruded_volume_mm3,
        underextrusion_length_mm=underext_length_mm,
        underextrusion_volume_mm3=underext_volume_mm3,
        underextrusion_duration_s=underext_duration_s,
        underextrusion_max_ratio=underext_max_ratio,
        underextrusion_max_excess_mm3_s=underext_max_excess,
        ringing_length_mm=ringing_length_mm,
        ringing_duration_s=ringing_duration_s,
        smoothing_length_mm=smoothing_length_mm,
        step_skip_length_mm=step_skip_length_mm,
        step_skip_max_ratio=step_skip_max_ratio,
        belt_slip_length_mm=belt_slip_length_mm,
        belt_slip_max_ratio=belt_slip_max_ratio,
        motion_fault_length_mm=motion_fault_length_mm,
        motion_feasible=motion_feasible,
        infeasible_segments=infeasible_count,
        infeasible_length_mm=infeasible_length_mm,
        stalled_axes=stalled_axes,
        infeasible_axes=infeasible_axes,
        theoretical_time_s=total_time,
        pa_enabled=pa_enabled,
        pa_active_s=active_pa_s,
        pa_recommended_s=pa_recommended_s,
        pa_net_commanded_volume_mm3=pa_net_cmd_vol_mm3,
        pa_deposited_volume_mm3=pa_dep_vol_mm3,
        pa_ooze_volume_mm3=pa_ooze_vol_mm3,
        pa_residual_stored_volume_mm3=pa_resid_vol_mm3,
        pa_missing_volume_mm3=pa_miss_vol_mm3,
        pa_excess_volume_mm3=pa_exc_vol_mm3,
        pa_volume_error_mm3=pa_vol_err_mm3,
        pa_signed_volume_error_mm3=pa_signed_err_mm3,
        pa_max_lag_error_mm3_s=pa_max_lag_mm3_s,
        pa_max_pressure_mpa=pa_max_p_mpa,
        min_motor_torque_margin=min_motor_margin_report,
        min_extrusion_motor_torque_margin=min_ext_margin_report,
        worst_motor_margin_speed_mm_s=worst_margin_speed_mm_s,
        worst_motor_margin_direction_deg=worst_margin_dir_deg,
        worst_motor_margin_actuator=worst_margin_actuator,
        x_damping_ratio=zeta_x,
        y_damping_ratio=zeta_y,
        x_ring_decay_90_mm=x_ring_decay_90_mm,
        y_ring_decay_90_mm=y_ring_decay_90_mm,
        toolpath_intervals_approximate=max_jerk > 0.0 or corner_blends is not None,
    )

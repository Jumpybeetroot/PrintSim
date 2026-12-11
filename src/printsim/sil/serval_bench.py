"""Serval (``dderg/kalico``) motion-planner benchmark suite for PrintSim SIL.

Provides ground-truth geometric, mistuning, and follower-axis extrusion audits
for arbitrary 2D/3D planner trajectories (e.g. Serval clothoid ``shaped_corner``,
``mode_inverse`` feedforward, and Nonlinear PA follower trajectories) evaluated
on PrintSim's coupled CoreXY physical plants:

1. ``audit_corner_deviation``: vectorized point-to-polyline stray & missed
   geometric error (um), claimed-vs-actual budget verification, and post-corner
   ringing tail amplitude.
2. ``run_mode_inverse_stress_sweep``: belt-frequency mistuning sweep
   (``df in [-6%, +6%]``) plus spatial bed-corner stiffness shift check.
3. ``audit_follower_pa``: extruder velocity/acceleration saturation detection,
   first-principles filament-path compliance lag simulation (direct drive &
   Bowden), corner blob volume (mm^3), and bead-width error (%).
4. ``compare_trajectories`` & ``write_serval_diff_html``: A/B trajectory
   comparison with Pareto dominance verdict and self-contained dark-themed
   HTML/SVG visual diff report.
5. ``run_serval_fleet_bench``: standard 4-printer CoreXY regression fleet runner.

Strict SI units are used internally (m, s, kg, N, m^3/s); friendly suffixed
units (``_mm``, ``_um``, ``_mm_s``, ``_mm_s2``, ``_mm3``, ``_pct``, ``_ms``)
appear at dataclass/report boundaries.
"""

from __future__ import annotations

import dataclasses
import html
import math
import pathlib
from typing import Any, Sequence

import numpy as np

from .plant import PlantParams
from .stepper_plant import (
    Stepper2DSimResult,
    StepperDriveParams,
    simulate_2d_trajectory_on_plant,
)
from .trajectory_io import (
    PlannerTrajectory,
    build_clothoid_corner_trajectory,
    load_trajectory,
)

SERVAL_FLEET_SPECS: tuple[str, ...] = (
    "examples/corexy_voron_style.yaml",
    "examples/voron_monolith_awd.yaml",
    "examples/vzbot_330_awd.yaml",
    "docs/dual_ouroboros_reference_spec.yaml",
)

# Reference densification step for polyline distance auditing (mm)
_POLYLINE_STEP_MM: float = 0.02
_MAX_DENSIFIED_PTS: int = 20_000

# Baseline direct-drive pressure-advance lag constant (s) and Bowden slope (s / mm)
_PA_DIRECT_DRIVE_TAU_S: float = 0.025
_PA_BOWDEN_TAU_S_PER_MM: float = 0.00075

# Pareto verdict tolerances
_PARETO_TIME_TOL_MS: float = 0.5
_PARETO_ERR_TOL_UM: float = 1.0


# ---------------------------------------------------------------------------
# 1. Ground-Truth Geometric Corner Deviation Auditor
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CornerDeviationAudit:
    """Ground-truth geometric error audit of a simulated toolhead path."""

    stray_um: float
    missed_um: float
    worst_geom_err_um: float
    claimed_corner_dev_um: float | None
    claimed_vs_actual_ratio: float | None
    budget_met: bool | None
    ringing_tail_um: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "stray_um": round(self.stray_um, 4),
            "missed_um": round(self.missed_um, 4),
            "worst_geom_err_um": round(self.worst_geom_err_um, 4),
            "claimed_corner_dev_um": (
                round(self.claimed_corner_dev_um, 4)
                if self.claimed_corner_dev_um is not None
                else None
            ),
            "claimed_vs_actual_ratio": (
                round(self.claimed_vs_actual_ratio, 4)
                if self.claimed_vs_actual_ratio is not None
                else None
            ),
            "budget_met": self.budget_met,
            "ringing_tail_um": round(self.ringing_tail_um, 4),
        }


def _densify_polyline(pts: np.ndarray, step_mm: float = _POLYLINE_STEP_MM) -> np.ndarray:
    """Densify a 2D polyline ``(M, 2)`` so consecutive points are <= ``step_mm`` apart."""
    if len(pts) < 2:
        return pts.copy()
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = float(np.sum(seg_lens))
    if total_len <= 1e-12:
        return pts[:1].copy()

    eff_step = max(step_mm, total_len / float(_MAX_DENSIFIED_PTS))
    chunks: list[np.ndarray] = []
    for p0, seg, seg_len in zip(pts[:-1], diffs, seg_lens):
        if seg_len <= 1e-12:
            continue
        count = max(int(math.ceil(seg_len / eff_step)), 1)
        fracs = np.linspace(0.0, 1.0, count, endpoint=False)
        chunks.append(p0 + np.outer(fracs, seg))
    chunks.append(pts[-1:])
    return np.vstack(chunks)


def _point_to_polyline_distances(query_pts: np.ndarray, poly_pts: np.ndarray) -> np.ndarray:
    """Vectorized minimum Euclidean distance from each query point to polyline segments."""
    n = len(query_pts)
    if n == 0 or len(poly_pts) == 0:
        return np.zeros(n, dtype=float)
    if len(poly_pts) == 1:
        return np.hypot(query_pts[:, 0] - poly_pts[0, 0], query_pts[:, 1] - poly_pts[0, 1])

    best_sq = np.full(n, np.inf, dtype=float)
    qx = query_pts[:, 0]
    qy = query_pts[:, 1]
    for p0, p1 in zip(poly_pts[:-1], poly_pts[1:]):
        sx = float(p1[0] - p0[0])
        sy = float(p1[1] - p0[1])
        len2 = sx * sx + sy * sy
        if len2 <= 1e-18:
            dx = qx - p0[0]
            dy = qy - p0[1]
            d2 = dx * dx + dy * dy
        else:
            frac = np.clip(((qx - p0[0]) * sx + (qy - p0[1]) * sy) / len2, 0.0, 1.0)
            dx = qx - (p0[0] + frac * sx)
            dy = qy - (p0[1] + frac * sy)
            d2 = dx * dx + dy * dy
        best_sq = np.minimum(best_sq, d2)
    return np.sqrt(np.maximum(best_sq, 0.0))


def _point_to_segment_dist_vectorized(
    q: np.ndarray, p0: np.ndarray, p1: np.ndarray
) -> np.ndarray:
    """Exact distance from each ``q[i]`` to segment ``(p0[i], p1[i])``."""
    seg = p1 - p0
    len2 = seg[:, 0] * seg[:, 0] + seg[:, 1] * seg[:, 1]
    safe_len2 = np.where(len2 > 1e-18, len2, 1.0)
    proj = ((q[:, 0] - p0[:, 0]) * seg[:, 0] + (q[:, 1] - p0[:, 1]) * seg[:, 1]) / safe_len2
    frac = np.where(len2 > 1e-18, np.clip(proj, 0.0, 1.0), 0.0)
    dx = q[:, 0] - (p0[:, 0] + frac * seg[:, 0])
    dy = q[:, 1] - (p0[:, 1] + frac * seg[:, 1])
    return np.hypot(dx, dy)


def _max_distance_to_polyline_fast(query_pts: np.ndarray, target_poly: np.ndarray) -> float:
    """Maximum over ``query_pts`` of exact Euclidean distance to ``target_poly`` segments."""
    if len(query_pts) == 0 or len(target_poly) == 0:
        return 0.0
    if len(target_poly) == 1:
        return float(
            np.max(np.hypot(query_pts[:, 0] - target_poly[0, 0], query_pts[:, 1] - target_poly[0, 1]))
        )
    # For modest polylines, exact vectorized point-to-segment is already sub-millisecond
    if len(target_poly) <= 256:
        return float(np.max(_point_to_polyline_distances(query_pts, target_poly)))

    try:
        from scipy.spatial import cKDTree  # in-function to avoid boot-time import overhead
    except ImportError:  # pragma: no cover - scipy is a core dependency
        return float(np.max(_point_to_polyline_distances(query_pts, target_poly)))

    # Split long legs at collinear points so the search radius stays local even
    # when sampling density varies sharply. This creates at most 2N segments.
    legs = np.diff(target_poly, axis=0)
    lengths = np.linalg.norm(legs, axis=1)
    mean_length = float(np.mean(lengths))
    if mean_length == 0.0:
        return float(np.max(np.linalg.norm(query_pts - target_poly[0], axis=1)))
    counts = np.maximum(1, np.ceil(lengths / mean_length).astype(int))
    parent = np.repeat(np.arange(len(legs)), counts)
    first = np.cumsum(counts) - counts
    fraction = (np.arange(len(parent)) - first[parent]) / counts[parent]
    starts = target_poly[parent] + fraction[:, None] * legs[parent]
    ends = np.vstack((starts[1:], target_poly[-1]))
    tree = cKDTree(0.5 * (starts + ends))
    max_radius = 0.5 * np.max(np.linalg.norm(ends - starts, axis=1))

    # A segment closer than the current upper bound has its midpoint within
    # upper_bound + half_length. Check every such candidate in bounded batches.
    worst = 0.0
    for offset in range(0, len(query_pts), 128):
        q = query_pts[offset : offset + 128]
        _, nearest = tree.query(q)
        best = _point_to_segment_dist_vectorized(q, starts[nearest], ends[nearest])
        active = best > worst
        if not np.any(active):
            continue
        q, best = q[active], best[active]
        candidates = tree.query_ball_point(q, np.nextafter(best + max_radius, np.inf))
        owners = np.repeat(np.arange(len(q)), [len(group) for group in candidates])
        indices = np.concatenate(candidates).astype(int)
        distances = _point_to_segment_dist_vectorized(q[owners], starts[indices], ends[indices])
        np.minimum.at(best, owners, distances)
        worst = max(worst, float(np.max(best)))
    return worst


def audit_corner_deviation(
    x_load_mm: np.ndarray,
    y_load_mm: np.ndarray,
    reference_xy_mm: np.ndarray | None,
    *,
    claimed_corner_dev_um: float | None = None,
    t_s: np.ndarray | None = None,
) -> CornerDeviationAudit:
    """Compute exact vectorized point-to-polyline stray & missed distances in um.

    ``stray_um`` is the farthest the simulated toolhead path deviates from the
    reference polyline. ``missed_um`` is the farthest any point on the reference
    polyline lies from the simulated toolhead path (catching corner-cutting and
    smoothed-away fine features). If ``reference_xy_mm`` is ``None``, returns a
    graceful zero/None audit.
    """
    x = np.asarray(x_load_mm, dtype=float).ravel()
    y = np.asarray(y_load_mm, dtype=float).ravel()
    n = min(len(x), len(y))
    if reference_xy_mm is None or n == 0:
        return CornerDeviationAudit(
            stray_um=0.0,
            missed_um=0.0,
            worst_geom_err_um=0.0,
            claimed_corner_dev_um=claimed_corner_dev_um,
            claimed_vs_actual_ratio=None,
            budget_met=None,
            ringing_tail_um=0.0,
        )

    ref = np.asarray(reference_xy_mm, dtype=float)
    if ref.ndim != 2 or ref.shape[1] != 2 or len(ref) < 2:
        return CornerDeviationAudit(
            stray_um=0.0,
            missed_um=0.0,
            worst_geom_err_um=0.0,
            claimed_corner_dev_um=claimed_corner_dev_um,
            claimed_vs_actual_ratio=None,
            budget_met=None,
            ringing_tail_um=0.0,
        )

    th_full = np.column_stack([x[:n], y[:n]])

    # Exact point-to-segment distances for every toolhead sample (used for stray & ringing)
    dist_full_mm = _point_to_polyline_distances(th_full, ref)
    stray_mm = float(np.max(dist_full_mm)) if len(dist_full_mm) else 0.0

    # Deduplicate consecutive stationary toolhead samples and compute exact
    # point-to-segment distance from dense ideal reference points to the toolhead path.
    keep = np.ones(n, dtype=bool)
    if n > 2:
        keep[1:-1] = np.any(th_full[1:-1] != th_full[:-2], axis=1)
    th_compact = th_full[keep]
    ideal_dense = _densify_polyline(ref, step_mm=_POLYLINE_STEP_MM)
    missed_mm = _max_distance_to_polyline_fast(ideal_dense, th_compact)

    stray_um = stray_mm * 1000.0
    missed_um = missed_mm * 1000.0
    worst_geom_err_um = max(stray_um, missed_um)

    # Post-corner ringing tail amplitude: evaluate final 20% of the trajectory
    # (or last min(0.05 s, 25% duration) when timestamps are supplied), excluding
    # samples within 1.0 mm of interior vertices when enough tail samples remain.
    if t_s is not None and len(t_s) >= n and n >= 4:
        t_arr = np.asarray(t_s, dtype=float).ravel()[:n]
        dur = float(t_arr[-1] - t_arr[0])
        tail_win = min(0.05, 0.25 * dur) if dur > 0.0 else 0.0
        tail_mask = t_arr >= (t_arr[-1] - tail_win)
        if int(np.sum(tail_mask)) < 4:
            tail_mask = np.zeros(n, dtype=bool)
            tail_mask[max(0, int(0.8 * n)) :] = True
    else:
        tail_mask = np.zeros(n, dtype=bool)
        tail_mask[max(0, int(0.8 * n)) :] = True

    tail_dists_mm = dist_full_mm[tail_mask]
    if len(ref) > 2:
        tail_pts = th_full[tail_mask]
        interior = ref[1:-1]
        far_from_corner = np.ones(len(tail_pts), dtype=bool)
        for v in interior:
            far_from_corner &= np.hypot(tail_pts[:, 0] - v[0], tail_pts[:, 1] - v[1]) > 1.0
        if int(np.sum(far_from_corner)) >= 3:
            tail_dists_mm = tail_dists_mm[far_from_corner]
    ringing_tail_um = float(np.max(tail_dists_mm) * 1000.0) if len(tail_dists_mm) else 0.0

    claimed_vs_actual_ratio: float | None = None
    budget_met: bool | None = None
    if claimed_corner_dev_um is not None and claimed_corner_dev_um > 0.0:
        claimed_vs_actual_ratio = worst_geom_err_um / float(claimed_corner_dev_um)
        budget_met = bool(worst_geom_err_um <= float(claimed_corner_dev_um) + 1e-9)

    return CornerDeviationAudit(
        stray_um=stray_um,
        missed_um=missed_um,
        worst_geom_err_um=worst_geom_err_um,
        claimed_corner_dev_um=claimed_corner_dev_um,
        claimed_vs_actual_ratio=claimed_vs_actual_ratio,
        budget_met=budget_met,
        ringing_tail_um=ringing_tail_um,
    )


# ---------------------------------------------------------------------------
# 2. Mode-Inverse Mistuning & Spatial Bed-Position Stress Sweep
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ModeInverseCaseResult:
    """Single mistuning or bed-corner evaluation point in the stress sweep."""

    label: str
    df_frac: float
    bed_offset_xy_mm: tuple[float, float]
    worst_geom_err_um: float
    ringing_tail_um: float
    max_tracking_err_um: float
    peak_torque_util_pct: float
    missed_step_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "df_frac": round(self.df_frac, 6),
            "bed_offset_xy_mm": [
                round(self.bed_offset_xy_mm[0], 3),
                round(self.bed_offset_xy_mm[1], 3),
            ],
            "worst_geom_err_um": round(self.worst_geom_err_um, 4),
            "ringing_tail_um": round(self.ringing_tail_um, 4),
            "max_tracking_err_um": round(self.max_tracking_err_um, 4),
            "peak_torque_util_pct": round(self.peak_torque_util_pct, 3),
            "missed_step_detected": self.missed_step_detected,
        }


@dataclasses.dataclass
class ModeInverseStressReport:
    """Aggregated mistuning (df) and spatial bed-corner robustness report."""

    cases: list[ModeInverseCaseResult]
    nominal_err_um: float
    worst_mistuned_err_um: float
    drift_amplification_ratio: float
    any_missed_steps: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cases": [c.to_dict() for c in self.cases],
            "nominal_err_um": round(self.nominal_err_um, 4),
            "worst_mistuned_err_um": round(self.worst_mistuned_err_um, 4),
            "drift_amplification_ratio": round(self.drift_amplification_ratio, 4),
            "any_missed_steps": self.any_missed_steps,
        }


def _shift_trajectory_to_bed_center(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    ref_xy_mm: np.ndarray | None,
    target_cx_mm: float,
    target_cy_mm: float,
    params: PlantParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[float, float]]:
    """Translate trajectory so its bounding-box center sits at ``(target_cx_mm, target_cy_mm)``."""
    x_min_t, x_max_t = float(np.min(x_mm)), float(np.max(x_mm))
    y_min_t, y_max_t = float(np.min(y_mm)), float(np.max(y_mm))
    cur_cx = 0.5 * (x_min_t + x_max_t)
    cur_cy = 0.5 * (y_min_t + y_max_t)
    half_x = 0.5 * (x_max_t - x_min_t)
    half_y = 0.5 * (y_max_t - y_min_t)

    # Clamp target center so trajectory stays within bed bounds when possible
    lo_x = params.x_min_mm + half_x
    hi_x = params.x_max_mm - half_x
    lo_y = params.y_min_mm + half_y
    hi_y = params.y_max_mm - half_y
    cx = float(np.clip(target_cx_mm, lo_x, hi_x)) if lo_x <= hi_x else 0.5 * (params.x_min_mm + params.x_max_mm)
    cy = float(np.clip(target_cy_mm, lo_y, hi_y)) if lo_y <= hi_y else 0.5 * (params.y_min_mm + params.y_max_mm)

    dx = cx - cur_cx
    dy = cy - cur_cy
    x_shifted = x_mm + dx
    y_shifted = y_mm + dy
    ref_shifted = None
    if ref_xy_mm is not None:
        ref_arr = np.asarray(ref_xy_mm, dtype=float)
        if ref_arr.ndim == 2 and ref_arr.shape[1] == 2:
            ref_shifted = ref_arr + np.array([dx, dy], dtype=float)
    return x_shifted, y_shifted, ref_shifted, (cx, cy)


def run_mode_inverse_stress_sweep(
    traj: PlannerTrajectory,
    params: PlantParams,
    *,
    drive_type: str = "open_loop_stepper",
    stepper: StepperDriveParams | None = None,
    df_grid: Sequence[float] = (-0.06, -0.03, 0.0, 0.03, 0.06),
    include_corners: bool = True,
) -> ModeInverseStressReport:
    """Sweep belt-frequency mistuning ``df`` and optional spatial bed corners."""
    cx = 0.5 * (params.x_min_mm + params.x_max_mm)
    cy = 0.5 * (params.y_min_mm + params.y_max_mm)
    span_x = max(params.x_max_mm - params.x_min_mm, 1.0)
    span_y = max(params.y_max_mm - params.y_min_mm, 1.0)

    sweep_specs: list[tuple[str, float, float, float]] = []
    for df in df_grid:
        df_f = float(df)
        label = "nominal (df=0.0%)" if abs(df_f) < 1e-9 else f"center (df={df_f * 100.0:+.1f}%)"
        sweep_specs.append((label, df_f, cx, cy))

    if include_corners:
        margin_x = 0.15 * span_x
        margin_y = 0.15 * span_y
        sweep_specs.append(("corner_FL (df=0.0%)", 0.0, params.x_min_mm + margin_x, params.y_min_mm + margin_y))
        sweep_specs.append(("corner_RR (df=0.0%)", 0.0, params.x_max_mm - margin_x, params.y_max_mm - margin_y))

    cases: list[ModeInverseCaseResult] = []
    has_ref = traj.reference_xy_mm is not None

    for label, df_f, target_x, target_y in sweep_specs:
        x_cmd, y_cmd, ref_s, bed_xy = _shift_trajectory_to_bed_center(
            np.asarray(traj.x_mm, dtype=float),
            np.asarray(traj.y_mm, dtype=float),
            traj.reference_xy_mm,
            target_x,
            target_y,
            params,
        )
        sim: Stepper2DSimResult = simulate_2d_trajectory_on_plant(
            params,
            traj.t_s,
            x_cmd,
            y_cmd,
            drive_type=drive_type,
            stepper=stepper,
            df_x_frac=df_f,
            df_y_frac=df_f,
            spatial_stiffness=True,
        )
        audit = audit_corner_deviation(
            sim.x_load_mm,
            sim.y_load_mm,
            ref_s,
            claimed_corner_dev_um=traj.claimed_corner_dev_um,
            t_s=sim.t_s,
        )
        geom_err = audit.worst_geom_err_um if has_ref else float(sim.max_tracking_err_um)
        cases.append(
            ModeInverseCaseResult(
                label=label,
                df_frac=df_f,
                bed_offset_xy_mm=bed_xy,
                worst_geom_err_um=geom_err,
                ringing_tail_um=audit.ringing_tail_um,
                max_tracking_err_um=float(sim.max_tracking_err_um),
                peak_torque_util_pct=float(sim.peak_torque_util_pct),
                missed_step_detected=bool(sim.missed_step_detected),
            )
        )

    if not cases:
        return ModeInverseStressReport(
            cases=[],
            nominal_err_um=0.0,
            worst_mistuned_err_um=0.0,
            drift_amplification_ratio=1.0,
            any_missed_steps=False,
        )

    # Identify nominal center case (preferring df==0 at center)
    nominal_case = min(
        cases,
        key=lambda c: (
            abs(c.df_frac),
            math.hypot(c.bed_offset_xy_mm[0] - cx, c.bed_offset_xy_mm[1] - cy),
        ),
    )
    nominal_err = nominal_case.worst_geom_err_um
    worst_err = max(c.worst_geom_err_um for c in cases)
    if nominal_err > 1e-6:
        drift_ratio = worst_err / nominal_err
    else:
        drift_ratio = 1.0 if worst_err <= 1e-6 else worst_err

    return ModeInverseStressReport(
        cases=cases,
        nominal_err_um=nominal_err,
        worst_mistuned_err_um=worst_err,
        drift_amplification_ratio=drift_ratio,
        any_missed_steps=any(c.missed_step_detected for c in cases),
    )


# ---------------------------------------------------------------------------
# 3. Follower-Axis Nonlinear PA / Bead-Width & Extruder Saturation Auditor
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class FollowerPAAudit:
    """Audit of follower-axis extrusion velocity/accel limits and bead uniformity."""

    available: bool
    peak_e_vel_mm_s: float
    peak_e_accel_mm_s2: float
    extruder_saturated: bool
    max_corner_blob_mm3: float
    bead_width_err_pct: float
    extruder_mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "peak_e_vel_mm_s": round(self.peak_e_vel_mm_s, 4),
            "peak_e_accel_mm_s2": round(self.peak_e_accel_mm_s2, 3),
            "extruder_saturated": self.extruder_saturated,
            "max_corner_blob_mm3": round(self.max_corner_blob_mm3, 5),
            "bead_width_err_pct": round(self.bead_width_err_pct, 3),
            "extruder_mode": self.extruder_mode,
        }


def audit_follower_pa(
    traj: PlannerTrajectory,
    *,
    e_vmax_mm_s: float = 150.0,
    e_amax_mm_s2: float = 10000.0,
    bowden_length_mm: float = 0.0,
    filament_d_mm: float = 1.75,
) -> FollowerPAAudit:
    """Audit follower-axis E-kinematics, extruder saturation, and corner blobbing.

    Simulates a first-order filament-path compliance lag (``tau * dv_out/dt + v_out = v_drive``)
    subject to extruder stepper velocity/acceleration saturation
    (``e_vmax_mm_s``, ``e_amax_mm_s2``), comparing nozzle outflow ``v_out`` against
    the geometric nominal extrusion rate proportional to XY toolhead speed.
    """
    extruder_mode = "bowden" if bowden_length_mm > 0.0 else "direct_drive"
    if traj.e_mm is None:
        return FollowerPAAudit(
            available=False,
            peak_e_vel_mm_s=0.0,
            peak_e_accel_mm_s2=0.0,
            extruder_saturated=False,
            max_corner_blob_mm3=0.0,
            bead_width_err_pct=0.0,
            extruder_mode=extruder_mode,
        )

    t_s = np.asarray(traj.t_s, dtype=float).ravel()
    e_mm = np.asarray(traj.e_mm, dtype=float).ravel()
    n = min(len(t_s), len(e_mm))
    if n < 3 or float(np.ptp(e_mm[:n])) < 1e-9 or float(t_s[n - 1] - t_s[0]) <= 1e-12:
        return FollowerPAAudit(
            available=False,
            peak_e_vel_mm_s=0.0,
            peak_e_accel_mm_s2=0.0,
            extruder_saturated=False,
            max_corner_blob_mm3=0.0,
            bead_width_err_pct=0.0,
            extruder_mode=extruder_mode,
        )

    t = t_s[:n]
    e_m = e_mm[:n] * 1e-3  # SI (m)
    e_vel_m_s = np.gradient(e_m, t)
    e_acc_m_s2 = np.gradient(e_vel_m_s, t)

    peak_e_vel_mm_s = float(np.max(np.abs(e_vel_m_s)) * 1e3)
    peak_e_accel_mm_s2 = float(np.max(np.abs(e_acc_m_s2)) * 1e3)
    extruder_saturated = bool(
        peak_e_vel_mm_s > e_vmax_mm_s + 1e-9 or peak_e_accel_mm_s2 > e_amax_mm_s2 + 1e-9
    )

    # Compute nominal ideal extrusion rate v_nom_m_s from XY speed
    x_m = np.asarray(traj.x_mm, dtype=float).ravel()[:n] * 1e-3
    y_m = np.asarray(traj.y_mm, dtype=float).ravel()[:n] * 1e-3
    vx_m_s = np.gradient(x_m, t)
    vy_m_s = np.gradient(y_m, t)
    v_xy_m_s = np.hypot(vx_m_s, vy_m_s)

    dt_arr = np.diff(t)
    dt_pos = np.maximum(dt_arr, 1e-9)
    # Exclude true non-extruding G0 travel moves (|e_vel| == 0) while preserving
    # active printing segments where linear/nonlinear PA temporarily drives e_vel < 0
    # during corner deceleration, using signed net filament increments for exact E conservation.
    is_e_active = np.abs(e_vel_m_s) > 1e-6
    seg_active = is_e_active[:-1] | is_e_active[1:]
    xy_step_m = np.hypot(np.diff(x_m), np.diff(y_m))
    e_step_m = np.diff(e_m)
    xy_ext_m = float(np.sum(xy_step_m[seg_active]))
    e_ext_m = float(np.sum(e_step_m[seg_active]))
    if xy_ext_m > 1e-9 and e_ext_m > 1e-12:
        e_per_xy = e_ext_m / xy_ext_m
        v_nom_m_s = np.where(is_e_active, v_xy_m_s * e_per_xy, 0.0)
    else:
        v_nom_m_s = np.maximum(e_vel_m_s, 0.0)

    # Rate-limited drive-gear velocity (enforcing stepper vmax & amax)
    v_max_si = max(e_vmax_mm_s * 1e-3, 1e-6)
    a_max_si = max(e_amax_mm_s2 * 1e-3, 1e-6)
    v_drive = np.empty(n, dtype=float)
    v_drive[0] = float(np.clip(e_vel_m_s[0], -v_max_si, v_max_si))
    for i in range(1, n):
        dt = float(dt_pos[i - 1])
        v_target = float(np.clip(e_vel_m_s[i], -v_max_si, v_max_si))
        dv_lim = a_max_si * dt
        v_drive[i] = float(np.clip(v_target, v_drive[i - 1] - dv_lim, v_drive[i - 1] + dv_lim))

    # First-order filament-path compliance lag ODE: tau * dv_out/dt + v_out = v_drive
    tau_s = _PA_DIRECT_DRIVE_TAU_S + _PA_BOWDEN_TAU_S_PER_MM * max(bowden_length_mm, 0.0)
    v_out = np.empty(n, dtype=float)
    v_out[0] = max(v_nom_m_s[0], 0.0)
    for i in range(1, n):
        dt = float(dt_pos[i - 1])
        alpha = 1.0 - math.exp(-dt / max(tau_s, 1e-6))
        v_out[i] = v_out[i - 1] + alpha * (v_drive[i] - v_out[i - 1])

    # Volumetric corner blob (mm^3) from integrated flow discrepancy
    a_fil_m2 = math.pi * (0.5 * filament_d_mm * 1e-3) ** 2
    dq_m3_s = (v_out - v_nom_m_s) * a_fil_m2
    dt_mid = np.empty(n, dtype=float)
    dt_mid[0] = 0.0
    dt_mid[1:] = dt_pos
    vol_err_mm3 = np.cumsum(dq_m3_s * dt_mid) * 1e9
    max_corner_blob_mm3 = float(np.max(np.abs(vol_err_mm3)))

    # Bead-width error (%) over actively printing segments (v_xy > 5 mm/s),
    # normalized to cruise nominal extrusion rate so ramp endpoints do not blow up.
    active = (v_xy_m_s > 0.005) & (v_nom_m_s > 1e-7)
    if np.any(active):
        v_nom_ref = max(float(np.percentile(v_nom_m_s[active], 90.0)), 1e-9)
        rel_err_pct = 100.0 * np.abs(v_out[active] - v_nom_m_s[active]) / v_nom_ref
        bead_width_err_pct = float(min(np.percentile(rel_err_pct, 95.0), 200.0))
    else:
        bead_width_err_pct = 0.0

    return FollowerPAAudit(
        available=True,
        peak_e_vel_mm_s=peak_e_vel_mm_s,
        peak_e_accel_mm_s2=peak_e_accel_mm_s2,
        extruder_saturated=extruder_saturated,
        max_corner_blob_mm3=max_corner_blob_mm3,
        bead_width_err_pct=bead_width_err_pct,
        extruder_mode=extruder_mode,
    )


# ---------------------------------------------------------------------------
# 4. Single-Trajectory Evaluator & A/B Trajectory Diff + Pareto Verdict
# ---------------------------------------------------------------------------


def _serialize_continuity(continuity: dict[str, Any] | None) -> dict[str, Any]:
    if not continuity:
        return {}
    out: dict[str, Any] = {}
    for k, v in continuity.items():
        out[str(k)] = v.to_dict() if hasattr(v, "to_dict") else v
    return out


@dataclasses.dataclass
class ServalEvalReport:
    """End-to-end Serval SIL evaluation report for one trajectory on one printer."""

    printer_name: str
    trajectory_name: str
    drive_mode: str
    duration_s: float
    nominal_sim: dict[str, Any]
    corner_audit: CornerDeviationAudit
    mode_inverse_stress: ModeInverseStressReport
    follower_pa: FollowerPAAudit
    continuity: dict[str, Any]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "trajectory_name": self.trajectory_name,
            "drive_mode": self.drive_mode,
            "duration_s": round(self.duration_s, 6),
            "nominal_sim": self.nominal_sim,
            "corner_audit": self.corner_audit.to_dict(),
            "mode_inverse_stress": self.mode_inverse_stress.to_dict(),
            "follower_pa": self.follower_pa.to_dict(),
            "continuity": self.continuity,
            "passed": self.passed,
        }

    def to_markdown(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        ca = self.corner_audit
        ms = self.mode_inverse_stress
        pa = self.follower_pa
        lines = [
            f"### Serval SIL Evaluation — `{self.trajectory_name}` on **{self.printer_name}** ({status})",
            "",
            f"- **Drive mode**: `{self.drive_mode}` | **Duration**: `{self.duration_s * 1000.0:.2f} ms`",
            f"- **Corner audit**: stray `{ca.stray_um:.2f} um`, missed `{ca.missed_um:.2f} um`, "
            f"worst `{ca.worst_geom_err_um:.2f} um`, ringing tail `{ca.ringing_tail_um:.2f} um`",
            f"- **Mistuning stress**: nominal `{ms.nominal_err_um:.2f} um`, worst `{ms.worst_mistuned_err_um:.2f} um`, "
            f"drift ratio `{ms.drift_amplification_ratio:.2f}x`, missed steps `{ms.any_missed_steps}`",
            f"- **Follower PA** (`{pa.extruder_mode}`, available=`{pa.available}`): "
            f"peak E vel `{pa.peak_e_vel_mm_s:.1f} mm/s`, peak E accel `{pa.peak_e_accel_mm_s2:.0f} mm/s^2`, "
            f"saturated `{pa.extruder_saturated}`, corner blob `{pa.max_corner_blob_mm3:.4f} mm^3`, "
            f"bead err `{pa.bead_width_err_pct:.1f}%`",
        ]
        return "\n".join(lines)


def evaluate_serval_trajectory(
    traj: PlannerTrajectory,
    params: PlantParams,
    *,
    drive_type: str = "open_loop_stepper",
    stepper: StepperDriveParams | None = None,
    df_grid: Sequence[float] = (-0.06, -0.03, 0.0, 0.03, 0.06),
    bowden_length_mm: float = 0.0,
) -> ServalEvalReport:
    """Evaluate a planner trajectory on a coupled PrintSim plant."""
    cx = 0.5 * (params.x_min_mm + params.x_max_mm)
    cy = 0.5 * (params.y_min_mm + params.y_max_mm)
    x_cmd, y_cmd, ref_s, _ = _shift_trajectory_to_bed_center(
        np.asarray(traj.x_mm, dtype=float),
        np.asarray(traj.y_mm, dtype=float),
        traj.reference_xy_mm,
        cx,
        cy,
        params,
    )
    sim = simulate_2d_trajectory_on_plant(
        params,
        traj.t_s,
        x_cmd,
        y_cmd,
        drive_type=drive_type,
        stepper=stepper,
        df_x_frac=0.0,
        df_y_frac=0.0,
        spatial_stiffness=True,
    )
    corner_audit = audit_corner_deviation(
        sim.x_load_mm,
        sim.y_load_mm,
        ref_s,
        claimed_corner_dev_um=traj.claimed_corner_dev_um,
        t_s=sim.t_s,
    )
    stress = run_mode_inverse_stress_sweep(
        traj,
        params,
        drive_type=drive_type,
        stepper=stepper,
        df_grid=df_grid,
        include_corners=True,
    )
    follower_pa = audit_follower_pa(traj, bowden_length_mm=bowden_length_mm)
    continuity = _serialize_continuity(getattr(traj, "continuity", None))

    passed = (
        not bool(sim.missed_step_detected)
        and not bool(stress.any_missed_steps)
        and (corner_audit.budget_met is not False)
        and not bool(follower_pa.extruder_saturated)
    )

    return ServalEvalReport(
        printer_name=params.name,
        trajectory_name=traj.name,
        drive_mode=str(sim.drive_mode),
        duration_s=float(traj.duration_s),
        nominal_sim=sim.to_dict(),
        corner_audit=corner_audit,
        mode_inverse_stress=stress,
        follower_pa=follower_pa,
        continuity=continuity,
        passed=passed,
    )


@dataclasses.dataclass
class TrajectoryDiffReport:
    """A/B comparison between a baseline trajectory and a candidate trajectory."""

    printer_name: str
    drive_mode: str
    baseline_name: str
    candidate_name: str
    baseline: ServalEvalReport
    candidate: ServalEvalReport
    delta_duration_ms: float
    delta_duration_pct: float
    delta_worst_geom_err_um: float
    delta_mistuned_err_um: float
    delta_ringing_um: float
    pareto_verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "drive_mode": self.drive_mode,
            "baseline_name": self.baseline_name,
            "candidate_name": self.candidate_name,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "delta_duration_ms": round(self.delta_duration_ms, 4),
            "delta_duration_pct": round(self.delta_duration_pct, 3),
            "delta_worst_geom_err_um": round(self.delta_worst_geom_err_um, 4),
            "delta_mistuned_err_um": round(self.delta_mistuned_err_um, 4),
            "delta_ringing_um": round(self.delta_ringing_um, 4),
            "pareto_verdict": self.pareto_verdict,
        }

    def to_markdown(self) -> str:
        lines = [
            f"### Serval A/B Trajectory Diff — **{self.printer_name}** (`{self.drive_mode}`)",
            f"- **Baseline**: `{self.baseline_name}` vs **Candidate**: `{self.candidate_name}`",
            f"- **Pareto Verdict**: **`{self.pareto_verdict}`**",
            "",
            "| Metric | Baseline | Candidate | Delta (Cand - Base) |",
            "| :--- | ---: | ---: | ---: |",
            f"| Duration (ms) | {self.baseline.duration_s * 1000.0:.2f} | {self.candidate.duration_s * 1000.0:.2f} | {self.delta_duration_ms:+.2f} ({self.delta_duration_pct:+.1f}%) |",
            f"| Worst Geom Err (um) | {self.baseline.corner_audit.worst_geom_err_um:.2f} | {self.candidate.corner_audit.worst_geom_err_um:.2f} | {self.delta_worst_geom_err_um:+.2f} |",
            f"| Worst Mistuned Err (um) | {self.baseline.mode_inverse_stress.worst_mistuned_err_um:.2f} | {self.candidate.mode_inverse_stress.worst_mistuned_err_um:.2f} | {self.delta_mistuned_err_um:+.2f} |",
            f"| Ringing Tail (um) | {self.baseline.corner_audit.ringing_tail_um:.2f} | {self.candidate.corner_audit.ringing_tail_um:.2f} | {self.delta_ringing_um:+.2f} |",
        ]
        return "\n".join(lines)


def _classify_pareto_verdict(
    base_rep: ServalEvalReport,
    cand_rep: ServalEvalReport,
    delta_duration_ms: float,
    delta_geom_um: float,
    delta_mistuned_um: float,
) -> str:
    if cand_rep.mode_inverse_stress.any_missed_steps and not base_rep.mode_inverse_stress.any_missed_steps:
        return "regressed_missed_steps"

    faster = delta_duration_ms < -_PARETO_TIME_TOL_MS
    slower = delta_duration_ms > _PARETO_TIME_TOL_MS
    better_geom = delta_geom_um < -_PARETO_ERR_TOL_UM and delta_mistuned_um <= _PARETO_ERR_TOL_UM
    worse_geom = delta_geom_um > _PARETO_ERR_TOL_UM or delta_mistuned_um > _PARETO_ERR_TOL_UM

    if (faster and not worse_geom) or (better_geom and not slower):
        return "pareto_dominant"
    if (slower and not better_geom) or (worse_geom and not faster):
        return "pareto_dominated"
    if (
        abs(delta_duration_ms) <= _PARETO_TIME_TOL_MS
        and abs(delta_geom_um) <= _PARETO_ERR_TOL_UM
        and abs(delta_mistuned_um) <= _PARETO_ERR_TOL_UM
    ):
        return "equivalent"
    return "pareto_tradeoff"


def compare_trajectories(
    baseline: PlannerTrajectory,
    candidate: PlannerTrajectory,
    params: PlantParams,
    *,
    drive_type: str = "open_loop_stepper",
    stepper: StepperDriveParams | None = None,
    df_grid: Sequence[float] = (-0.06, -0.03, 0.0, 0.03, 0.06),
) -> TrajectoryDiffReport:
    """Run an A/B comparison of baseline vs candidate trajectories on the same plant."""
    base_rep = evaluate_serval_trajectory(
        baseline, params, drive_type=drive_type, stepper=stepper, df_grid=df_grid
    )
    cand_rep = evaluate_serval_trajectory(
        candidate, params, drive_type=drive_type, stepper=stepper, df_grid=df_grid
    )

    delta_dur_ms = (cand_rep.duration_s - base_rep.duration_s) * 1000.0
    delta_dur_pct = 100.0 * (cand_rep.duration_s - base_rep.duration_s) / max(base_rep.duration_s, 1e-9)
    delta_geom_um = cand_rep.corner_audit.worst_geom_err_um - base_rep.corner_audit.worst_geom_err_um
    delta_mistuned_um = (
        cand_rep.mode_inverse_stress.worst_mistuned_err_um
        - base_rep.mode_inverse_stress.worst_mistuned_err_um
    )
    delta_ring_um = cand_rep.corner_audit.ringing_tail_um - base_rep.corner_audit.ringing_tail_um

    verdict = _classify_pareto_verdict(
        base_rep, cand_rep, delta_dur_ms, delta_geom_um, delta_mistuned_um
    )

    return TrajectoryDiffReport(
        printer_name=params.name,
        drive_mode=cand_rep.drive_mode,
        baseline_name=baseline.name,
        candidate_name=candidate.name,
        baseline=base_rep,
        candidate=cand_rep,
        delta_duration_ms=delta_dur_ms,
        delta_duration_pct=delta_dur_pct,
        delta_worst_geom_err_um=delta_geom_um,
        delta_mistuned_err_um=delta_mistuned_um,
        delta_ringing_um=delta_ring_um,
        pareto_verdict=verdict,
    )


# ---------------------------------------------------------------------------
# 5. Self-Contained Dark-Themed HTML / Inline-SVG Visual Diff Report
# ---------------------------------------------------------------------------


def _downsample_xy(x: np.ndarray, y: np.ndarray, max_pts: int = 800) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(x), len(y))
    if n <= max_pts:
        return x[:n], y[:n]
    idx = np.linspace(0, n - 1, max_pts, dtype=int)
    return x[idx], y[idx]


def _svg_xy_overlay(
    baseline_xy_mm: tuple[np.ndarray, np.ndarray] | None,
    candidate_xy_mm: tuple[np.ndarray, np.ndarray] | None,
    reference_xy_mm: np.ndarray | None,
) -> str:
    w, h, pad = 540, 340, 38
    series: list[tuple[str, np.ndarray, np.ndarray, str, str]] = []
    if reference_xy_mm is not None:
        ref = np.asarray(reference_xy_mm, dtype=float)
        if ref.ndim == 2 and ref.shape[1] == 2 and len(ref) >= 2:
            series.append(("Reference", ref[:, 0], ref[:, 1], "#8b949e", 'stroke-dasharray="5,4" stroke-width="1.5"'))
    if baseline_xy_mm is not None:
        bx, by = _downsample_xy(np.asarray(baseline_xy_mm[0], dtype=float), np.asarray(baseline_xy_mm[1], dtype=float))
        if len(bx) >= 2:
            series.append(("Baseline", bx, by, "#d29922", 'stroke-width="2.0" opacity="0.9"'))
    if candidate_xy_mm is not None:
        cx, cy = _downsample_xy(np.asarray(candidate_xy_mm[0], dtype=float), np.asarray(candidate_xy_mm[1], dtype=float))
        if len(cx) >= 2:
            series.append(("Candidate", cx, cy, "#58a6ff", 'stroke-width="2.2"'))

    if not series:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="2D XY Overlay">'
            f'<rect width="{w}" height="{h}" rx="8" fill="#0d1117" stroke="#30363d"/>'
            f'<text x="{w / 2:.1f}" y="{h / 2:.1f}" fill="#8b949e" font-size="13" text-anchor="middle">'
            "No XY trace arrays supplied for 2D overlay</text></svg>"
        )

    all_x = np.concatenate([s[1] for s in series])
    all_y = np.concatenate([s[2] for s in series])
    x0, x1 = float(np.min(all_x)), float(np.max(all_x))
    y0, y1 = float(np.min(all_y)), float(np.max(all_y))
    span = max(x1 - x0, y1 - y0, 1e-3)
    xm = 0.5 * (x0 + x1)
    ym = 0.5 * (y0 + y1)
    plot_size = min(w - 2 * pad, h - 2 * pad - 20)
    ox = 0.5 * w
    oy = 0.5 * (h + 12)
    scale = plot_size / (span * 1.12)

    def map_pts(xs: np.ndarray, ys: np.ndarray) -> str:
        sx = ox + (xs - xm) * scale
        sy = oy - (ys - ym) * scale
        return " ".join(f"{px:.2f},{py:.2f}" for px, py in zip(sx, sy))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="2D XY Trajectory Overlay">',
        f'<rect width="{w}" height="{h}" rx="8" fill="#0d1117" stroke="#30363d"/>',
        f'<text x="14" y="22" fill="#e6edf3" font-size="12" font-weight="600">2D XY Toolhead Path Overlay (mm)</text>',
    ]
    # Legend
    lx = w - 14
    for name, _xs, _ys, color, _style in reversed(series):
        lx -= 86
        parts.append(f'<line x1="{lx}" y1="18" x2="{lx + 14}" y2="18" stroke="{color}" stroke-width="2.5"/>')
        parts.append(f'<text x="{lx + 18}" y="22" fill="#c9d1d9" font-size="11">{html.escape(name)}</text>')

    for _name, xs, ys, color, style in series:
        pts_str = map_pts(xs, ys)
        parts.append(f'<polyline fill="none" stroke="{color}" {style} points="{pts_str}"/>')

    parts.append(
        f'<text x="{w / 2:.1f}" y="{h - 8}" fill="#8b949e" font-size="10" text-anchor="middle">'
        f'X: [{x0:.2f}, {x1:.2f}] mm | Y: [{y0:.2f}, {y1:.2f}] mm</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_mistuning_bars(report: TrajectoryDiffReport | ServalEvalReport) -> str:
    w, h = 540, 340
    pad_l, pad_r, pad_t, pad_b = 54, 18, 36, 68
    is_diff = isinstance(report, TrajectoryDiffReport)
    cand_cases = report.candidate.mode_inverse_stress.cases if is_diff else report.mode_inverse_stress.cases
    base_cases = report.baseline.mode_inverse_stress.cases if is_diff else None

    if not cand_cases:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Mistuning Sweep Chart">'
            f'<rect width="{w}" height="{h}" rx="8" fill="#0d1117" stroke="#30363d"/>'
            f'<text x="{w / 2:.1f}" y="{h / 2:.1f}" fill="#8b949e" font-size="13" text-anchor="middle">'
            "No mistuning sweep cases</text></svg>"
        )

    base_map = {c.label: c.worst_geom_err_um for c in base_cases} if base_cases else {}
    max_val = max(
        [c.worst_geom_err_um for c in cand_cases] + list(base_map.values()) + [1.0]
    ) * 1.15
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    n_groups = len(cand_cases)
    group_w = plot_w / max(n_groups, 1)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Mistuning df Error Bar Chart">',
        f'<rect width="{w}" height="{h}" rx="8" fill="#0d1117" stroke="#30363d"/>',
        f'<text x="14" y="22" fill="#e6edf3" font-size="12" font-weight="600">Mode-Inverse Mistuning &amp; Corner Sweep (Worst Err, um)</text>',
    ]
    # Horizontal grid lines
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = pad_t + plot_h * (1.0 - frac)
        val = max_val * frac
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#21262d" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{gy + 3:.1f}" fill="#8b949e" font-size="10" text-anchor="end">{val:.1f}</text>')

    for idx, c in enumerate(cand_cases):
        gx = pad_l + idx * group_w
        if is_diff and c.label in base_map:
            bw = max(6.0, group_w * 0.34)
            b_val = base_map[c.label]
            bh = (b_val / max_val) * plot_h
            ch = (c.worst_geom_err_um / max_val) * plot_h
            bx = gx + group_w * 0.5 - bw - 1.5
            cx = gx + group_w * 0.5 + 1.5
            parts.append(f'<rect x="{bx:.1f}" y="{pad_t + plot_h - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="#d29922" opacity="0.88"/>')
            parts.append(f'<rect x="{cx:.1f}" y="{pad_t + plot_h - ch:.1f}" width="{bw:.1f}" height="{ch:.1f}" rx="2" fill="#58a6ff"/>')
        else:
            bw = max(8.0, group_w * 0.55)
            ch = (c.worst_geom_err_um / max_val) * plot_h
            cx = gx + 0.5 * (group_w - bw)
            fill = "#f85149" if c.missed_step_detected else "#58a6ff"
            parts.append(f'<rect x="{cx:.1f}" y="{pad_t + plot_h - ch:.1f}" width="{bw:.1f}" height="{ch:.1f}" rx="2" fill="{fill}"/>')

        lbl = c.label.replace("center ", "").replace("nominal ", "nom ")
        lx = gx + 0.5 * group_w
        ly = pad_t + plot_h + 14
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#c9d1d9" font-size="9.5" text-anchor="end" '
            f'transform="rotate(-28 {lx:.1f} {ly:.1f})">{html.escape(lbl)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def write_serval_diff_html(
    report: TrajectoryDiffReport | ServalEvalReport,
    out_path: str | pathlib.Path,
    *,
    baseline_xy_mm: tuple[np.ndarray, np.ndarray] | None = None,
    candidate_xy_mm: tuple[np.ndarray, np.ndarray] | None = None,
    reference_xy_mm: np.ndarray | None = None,
) -> pathlib.Path:
    """Write a zero-dependency dark-themed HTML/SVG visual diff report."""
    dest = pathlib.Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    is_diff = isinstance(report, TrajectoryDiffReport)
    primary = report.candidate if is_diff else report
    title_str = (
        f"Serval A/B Diff: {report.baseline_name} vs {report.candidate_name} ({report.printer_name})"
        if is_diff
        else f"Serval SIL Eval: {report.trajectory_name} ({report.printer_name})"
    )
    badge_text = report.pareto_verdict if is_diff else ("PASS" if report.passed else "FAIL")
    badge_color = (
        "#3fb950"
        if badge_text in ("PASS", "pareto_dominant", "equivalent")
        else ("#d29922" if badge_text == "pareto_tradeoff" else "#f85149")
    )

    svg_xy = _svg_xy_overlay(baseline_xy_mm, candidate_xy_mm, reference_xy_mm)
    svg_bars = _svg_mistuning_bars(report)

    ca = primary.corner_audit
    ms = primary.mode_inverse_stress
    pa = primary.follower_pa

    if is_diff:
        kpis = [
            ("Duration", f"{primary.duration_s * 1000.0:.2f} ms", f"{report.delta_duration_ms:+.2f} ms ({report.delta_duration_pct:+.1f}%)"),
            ("Worst Geom Err", f"{ca.worst_geom_err_um:.2f} um", f"{report.delta_worst_geom_err_um:+.2f} um vs base"),
            ("Worst Mistuned Err", f"{ms.worst_mistuned_err_um:.2f} um", f"{report.delta_mistuned_err_um:+.2f} um vs base"),
            ("Ringing Tail", f"{ca.ringing_tail_um:.2f} um", f"{report.delta_ringing_um:+.2f} um vs base"),
            ("Follower PA", f"{pa.max_corner_blob_mm3:.4f} mm^3", f"bead err {pa.bead_width_err_pct:.1f}% ({pa.extruder_mode})"),
        ]
    else:
        kpis = [
            ("Duration", f"{primary.duration_s * 1000.0:.2f} ms", primary.drive_mode),
            ("Worst Geom Err", f"{ca.worst_geom_err_um:.2f} um", f"stray {ca.stray_um:.2f} / missed {ca.missed_um:.2f}"),
            ("Worst Mistuned Err", f"{ms.worst_mistuned_err_um:.2f} um", f"drift ratio {ms.drift_amplification_ratio:.2f}x"),
            ("Ringing Tail", f"{ca.ringing_tail_um:.2f} um", f"budget met: {ca.budget_met}"),
            ("Follower PA", f"{pa.max_corner_blob_mm3:.4f} mm^3", f"bead err {pa.bead_width_err_pct:.1f}% ({pa.extruder_mode})"),
        ]

    kpi_html = "\n".join(
        f'<div class="kpi"><div class="kpi-label">{html.escape(lbl)}</div>'
        f'<div class="kpi-val">{html.escape(val)}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div></div>'
        for lbl, val, sub in kpis
    )

    rows_html = "\n".join(
        f"<tr><td>{html.escape(c.label)}</td>"
        f"<td>{c.df_frac * 100.0:+.1f}%</td>"
        f"<td>({c.bed_offset_xy_mm[0]:.1f}, {c.bed_offset_xy_mm[1]:.1f})</td>"
        f"<td>{c.worst_geom_err_um:.2f}</td>"
        f"<td>{c.ringing_tail_um:.2f}</td>"
        f"<td>{c.max_tracking_err_um:.2f}</td>"
        f"<td>{c.peak_torque_util_pct:.1f}%</td>"
        f"<td>{'YES' if c.missed_step_detected else 'no'}</td></tr>"
        for c in ms.cases
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title_str)}</title>
<style>
  :root {{
    --bg: #0d1117;
    --card: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1160px; margin: 0 auto; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: 1.25rem; font-weight: 600; }}
  .sub {{ color: var(--muted); font-size: 0.85rem; margin-top: 4px; }}
  .badge {{
    display: inline-block; padding: 5px 12px; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; color: #0d1117; background: {badge_color};
  }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px; margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.25rem; font-weight: 600; margin-top: 4px; }}
  .kpi-sub {{ color: var(--muted); font-size: 0.8rem; margin-top: 2px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 20px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>{html.escape(title_str)}</h1>
      <div class="sub">Drive mode: {html.escape(primary.drive_mode)}</div>
    </div>
    <span class="badge">{html.escape(badge_text)}</span>
  </header>
  <section class="kpis">{kpi_html}</section>
  <section class="grid">
    <div class="card">{svg_xy}</div>
    <div class="card">{svg_bars}</div>
  </section>
  <section class="card">
    <h2 style="margin:0 0 10px 0;font-size:1rem;">Mode-Inverse Mistuning &amp; Bed-Corner Cases</h2>
    <table>
      <thead>
        <tr>
          <th>Case</th><th>df</th><th>Bed XY (mm)</th><th>Worst Err (um)</th>
          <th>Ringing (um)</th><th>Track Err (um)</th><th>Torque Util</th><th>Missed Step</th>
        </tr>
      </thead>
      <tbody>{rows_html}</tbody>
    </table>
  </section>
</div>
</body>
</html>
"""
    dest.write_text(doc, encoding="utf-8")
    return dest


# ---------------------------------------------------------------------------
# 6. Standard 4-Printer CoreXY Regression Fleet Runner
# ---------------------------------------------------------------------------


def _resolve_spec_path(spec_path: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(spec_path)
    if p.exists():
        return p
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    candidate = repo_root / p
    if candidate.exists():
        return candidate
    return p


def run_serval_fleet_bench(
    traj: PlannerTrajectory,
    *,
    baseline: PlannerTrajectory | None = None,
    fleet_specs: Sequence[str] | None = None,
    drive_type: str = "open_loop_stepper",
) -> dict[str, Any]:
    """Run Serval trajectory evaluation (or A/B diff) across the standard CoreXY fleet."""
    from printsim.schema.printer import PrinterSpec

    specs = tuple(fleet_specs) if fleet_specs is not None else SERVAL_FLEET_SPECS
    printers_out: list[dict[str, Any]] = []
    all_passed = True

    for spec_rel in specs:
        resolved = _resolve_spec_path(spec_rel)
        spec = PrinterSpec.from_yaml(resolved)
        params = PlantParams.from_printer_spec(spec)
        stepper = StepperDriveParams.from_printer_spec(spec)
        stepper_meta = {
            "name": stepper.name,
            "motors_per_belt": int(stepper.motors_per_belt),
            "v_bus_v": round(float(stepper.v_bus_v), 2),
            "i_rms_a": round(float(stepper.i_rms_a), 3),
            "holding_torque_nm": round(float(stepper.holding_torque_nm), 4),
            "r_phase_ohm": round(float(stepper.r_phase_ohm), 4),
            "l_phase_mh": round(float(stepper.l_phase_h) * 1e3, 4),
        }
        if baseline is not None:
            diff = compare_trajectories(
                baseline, traj, params, drive_type=drive_type, stepper=stepper
            )
            entry = diff.to_dict()
            entry["spec_path"] = str(spec_rel)
            entry["stepper"] = stepper_meta
            printers_out.append(entry)
            if not diff.candidate.passed:
                all_passed = False
        else:
            rep = evaluate_serval_trajectory(
                traj, params, drive_type=drive_type, stepper=stepper
            )
            entry = rep.to_dict()
            entry["spec_path"] = str(spec_rel)
            entry["stepper"] = stepper_meta
            printers_out.append(entry)
            if not rep.passed:
                all_passed = False

    return {
        "trajectory_name": traj.name,
        "baseline_name": baseline.name if baseline is not None else None,
        "drive_mode": drive_type,
        "fleet_count": len(printers_out),
        "all_passed": all_passed,
        "printers": printers_out,
    }


def write_serval_fleet_html(
    fleet_payload: dict[str, Any],
    out_path: str | pathlib.Path,
) -> pathlib.Path:
    """Write a self-contained dark-themed HTML/SVG report for a Serval fleet run."""
    dest = pathlib.Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    printers: list[dict[str, Any]] = list(fleet_payload.get("printers", []))
    traj_name = str(fleet_payload.get("trajectory_name", "trajectory"))
    base_name = fleet_payload.get("baseline_name")
    drive_mode = str(fleet_payload.get("drive_mode", "open_loop_stepper"))
    all_passed = bool(fleet_payload.get("all_passed", False))

    rows_html_parts: list[str] = []
    bar_items: list[tuple[str, float, float, bool]] = []
    passed_count = 0
    missed_count = 0
    worst_geom = 0.0
    worst_mistuned = 0.0

    for row in printers:
        cand = row["candidate"] if "candidate" in row else row
        pname = str(row.get("printer_name", cand.get("printer_name", row.get("spec_path", "?"))))
        geom = float(cand.get("corner_audit", {}).get("worst_geom_err_um", 0.0))
        mist = float(cand.get("mode_inverse_stress", {}).get("worst_mistuned_err_um", 0.0))
        missed = bool(cand.get("mode_inverse_stress", {}).get("any_missed_steps", False))
        torque = float(cand.get("nominal_sim", {}).get("peak_torque_util_pct", 0.0))
        is_passed = bool(cand.get("passed", False))
        verdict = str(row.get("pareto_verdict", "PASS" if is_passed else "FAIL"))
        st = row.get("stepper", {})
        motor_desc = (
            f"{st.get('motors_per_belt', '?')}x/belt, {st.get('v_bus_v', '?')} V, "
            f"{st.get('i_rms_a', '?')} A"
            if isinstance(st, dict) and st
            else "n/a"
        )

        if is_passed:
            passed_count += 1
        if missed:
            missed_count += 1
        worst_geom = max(worst_geom, geom)
        worst_mistuned = max(worst_mistuned, mist)
        bar_items.append((pname, geom, mist, missed))

        rows_html_parts.append(
            f"<tr><td>{html.escape(pname)}</td>"
            f"<td>{html.escape(motor_desc)}</td>"
            f"<td>{geom:.2f}</td>"
            f"<td>{mist:.2f}</td>"
            f"<td>{torque:.1f}%</td>"
            f"<td>{'YES' if missed else 'no'}</td>"
            f"<td>{html.escape(verdict)}</td></tr>"
        )

    # Inline SVG bar chart comparing nominal vs worst-mistuned geometric error per printer
    svg_w = 920
    row_h = 38
    svg_h = max(140, 64 + len(bar_items) * row_h)
    max_val = max([1.0] + [max(g, m) for _, g, m, _ in bar_items])
    bar_x0 = 260
    bar_w_max = svg_w - bar_x0 - 80
    svg_elems = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="100%" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{svg_w}" height="{svg_h}" rx="8" fill="#161b22" stroke="#30363d"/>',
        '<text x="16" y="24" fill="#e6edf3" font-size="13" font-weight="600">'
        "Fleet Geometric Error (um): Nominal (blue) vs Worst Mistuned (amber/red)</text>",
    ]
    for idx, (pname, geom, mist, missed) in enumerate(bar_items):
        y0 = 42 + idx * row_h
        w_geom = max(2.0, bar_w_max * (geom / max_val))
        w_mist = max(2.0, bar_w_max * (mist / max_val))
        mist_color = "#f85149" if missed else "#d29922"
        label_short = pname if len(pname) <= 32 else pname[:29] + "..."
        svg_elems.append(
            f'<text x="16" y="{y0 + 18}" fill="#c9d1d9" font-size="12">{html.escape(label_short)}</text>'
        )
        svg_elems.append(
            f'<rect x="{bar_x0}" y="{y0 + 2}" width="{w_geom:.1f}" height="12" rx="2" fill="#58a6ff"/>'
        )
        svg_elems.append(
            f'<rect x="{bar_x0}" y="{y0 + 16}" width="{w_mist:.1f}" height="12" rx="2" fill="{mist_color}"/>'
        )
        svg_elems.append(
            f'<text x="{bar_x0 + max(w_geom, w_mist) + 8:.1f}" y="{y0 + 20}" '
            f'fill="#8b949e" font-size="11">{geom:.1f} / {mist:.1f} um</text>'
        )
    svg_elems.append("</svg>")
    svg_chart = "\n".join(svg_elems)

    badge_color = "#f85149" if missed_count > 0 else ("#3fb950" if all_passed else "#d29922")
    badge_text = (
        f"FAIL ({missed_count} MISSED STEPS)"
        if missed_count > 0
        else ("PASS" if all_passed else f"BUDGET EXCEEDED ({passed_count}/{len(printers)} PASS)")
    )
    subtitle = (
        f"Trajectory: {traj_name}"
        + (f" vs Baseline: {base_name}" if base_name else "")
        + f" | Drive mode: {drive_mode}"
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Serval SIL Fleet Report — {html.escape(traj_name)}</title>
<style>
  :root {{
    --bg: #0d1117; --card: #161b22; --border: #30363d; --text: #e6edf3; --muted: #8b949e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: 1.25rem; font-weight: 600; }}
  .sub {{ color: var(--muted); font-size: 0.85rem; margin-top: 4px; }}
  .badge {{
    display: inline-block; padding: 5px 12px; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; color: #0d1117; background: {badge_color};
  }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px; margin-bottom: 20px;
  }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }}
  .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.25rem; font-weight: 600; margin-top: 4px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px; margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Serval SIL Regression Fleet Report</h1>
      <div class="sub">{html.escape(subtitle)}</div>
    </div>
    <span class="badge">{html.escape(badge_text)}</span>
  </header>
  <section class="kpis">
    <div class="kpi"><div class="kpi-label">Fleet Size</div><div class="kpi-val">{len(printers)}</div></div>
    <div class="kpi"><div class="kpi-label">Passed</div><div class="kpi-val">{passed_count} / {len(printers)}</div></div>
    <div class="kpi"><div class="kpi-label">Missed Steps</div><div class="kpi-val">{missed_count}</div></div>
    <div class="kpi"><div class="kpi-label">Worst Geom Err</div><div class="kpi-val">{worst_geom:.1f} um</div></div>
    <div class="kpi"><div class="kpi-label">Worst Mistuned Err</div><div class="kpi-val">{worst_mistuned:.1f} um</div></div>
  </section>
  <section class="card">{svg_chart}</section>
  <section class="card">
    <h2 style="margin:0 0 10px 0;font-size:1rem;">Per-Printer Fleet Scorecard</h2>
    <table>
      <thead>
        <tr>
          <th>Printer</th><th>Motor Config</th><th>Geom Err (um)</th>
          <th>Mistuned Err (um)</th><th>Torque Util</th><th>Missed Step</th><th>Verdict</th>
        </tr>
      </thead>
      <tbody>{"".join(rows_html_parts)}</tbody>
    </table>
  </section>
</div>
</body>
</html>
"""
    dest.write_text(doc, encoding="utf-8")
    return dest


__all__ = [
    "CornerDeviationAudit",
    "FollowerPAAudit",
    "ModeInverseCaseResult",
    "ModeInverseStressReport",
    "SERVAL_FLEET_SPECS",
    "ServalEvalReport",
    "TrajectoryDiffReport",
    "audit_corner_deviation",
    "audit_follower_pa",
    "build_clothoid_corner_trajectory",
    "compare_trajectories",
    "evaluate_serval_trajectory",
    "load_trajectory",
    "run_mode_inverse_stress_sweep",
    "run_serval_fleet_bench",
    "write_serval_diff_html",
    "write_serval_fleet_html",
]

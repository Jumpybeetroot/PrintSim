"""Coupled 2D X+Y CoreXY G-code motion simulator and self-contained HTML/SVG report.

Executes real OrcaSlicer / PrusaSlicer / SuperSlicer G-code (or a built-in
multi-feature test shape) through:
  1. Real Kalico ``feature_accel.normalize_feature_name()`` canonical feature tagging,
  2. Per-feature directional CoreXY acceleration limits + 2D SCV junction lookahead,
  3. Real Kalico ``smooth_convex_kv`` (Y) and ``smooth_convex_kv`` / ``smooth_mzv`` (X),
  4. Real Kalico ``FFTableGenerator`` + ``BeltStretchFilter`` for both CoreXY belts,
  5. Coupled 25 kHz 2D X+Y Kelvin-Voigt belt + 180 Hz TMC4671 FOC + Coulomb friction
     plant dynamics + Bowden Pressure-Advance corner error model.

Also generates a zero-external-dependency, dark-themed HTML visual inspection
report with inline SVG plots and the complete 6-scenario Virtual Bench scorecard.
"""

from __future__ import annotations

import dataclasses
import html
import math
import pathlib
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from .kalico_bridge import KalicoBundle
from .plant import FaultConfig, PlantParams

if TYPE_CHECKING:
    from .runner import BenchReport


# ---------------------------------------------------------------------------
# Built-in Multi-Feature Test Shape (20 mm outer-wall square + 45 deg inner
# notch + sparse infill + bridge with M106 S255 + high-speed travel)
# ---------------------------------------------------------------------------

BUILTIN_2D_TEST_GCODE = """\
; Built-in PrintSim/Kalico 2D Multi-Feature SIL Test Shape
G90
M83
; Move to start corner (140, 140)
;TYPE:Travel
SET_PRINT_FEATURE FEATURE="Travel"
G0 X140.0 Y140.0 F36000
; 20 mm Outer-Wall Square (4 sides, 90 deg corners)
;TYPE:Outer wall
SET_PRINT_FEATURE FEATURE="Outer wall"
G1 X160.0 Y140.0 E0.80 F15000
G1 X160.0 Y160.0 E0.80 F15000
G1 X140.0 Y160.0 E0.80 F15000
G1 X140.0 Y140.0 E0.80 F15000
; 45 deg Inner-Wall Notch
;TYPE:Inner wall
SET_PRINT_FEATURE FEATURE="Inner wall"
G1 X142.0 Y142.0 E0.10 F18000
G1 X152.0 Y142.0 E0.40 F21000
G1 X158.0 Y148.0 E0.34 F21000
G1 X158.0 Y158.0 E0.40 F21000
G1 X142.0 Y158.0 E0.64 F21000
G1 X142.0 Y142.0 E0.64 F21000
; Sparse Infill Zig-Zag
;TYPE:Sparse infill
SET_PRINT_FEATURE FEATURE="Sparse infill"
G1 X156.0 Y156.0 E0.72 F27000
G1 X144.0 Y156.0 E0.45 F27000
G1 X156.0 Y144.0 E0.72 F27000
; Bridge with CPAP M106 ramp
;TYPE:Bridge
SET_PRINT_FEATURE FEATURE="Bridge"
M106 S255
G1 X144.0 Y144.0 E0.48 F15000
G1 X156.0 Y144.0 E0.48 F15000
M106 S51
; High-Speed Travel
;TYPE:Travel
SET_PRINT_FEATURE FEATURE="Travel"
G0 X175.0 Y165.0 F36000
"""


# ---------------------------------------------------------------------------
# Configuration & Result Dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FeatureMotionLimit:
    """Per-feature directional CoreXY motion limits."""

    max_x_accel_mm_s2: float
    max_y_accel_mm_s2: float
    scv_mm_s: float = 5.0
    max_vel_mm_s: float = 400.0


DEFAULT_FEATURE_LIMITS: dict[str, FeatureMotionLimit] = {
    "outer_wall": FeatureMotionLimit(90000.0, 35000.0, scv_mm_s=5.0, max_vel_mm_s=300.0),
    "inner_wall": FeatureMotionLimit(110000.0, 50000.0, scv_mm_s=6.0, max_vel_mm_s=400.0),
    "sparse_infill": FeatureMotionLimit(140000.0, 80000.0, scv_mm_s=8.0, max_vel_mm_s=500.0),
    "solid_infill": FeatureMotionLimit(120000.0, 60000.0, scv_mm_s=6.0, max_vel_mm_s=400.0),
    "top_surface": FeatureMotionLimit(90000.0, 35000.0, scv_mm_s=5.0, max_vel_mm_s=300.0),
    "bottom_surface": FeatureMotionLimit(100000.0, 45000.0, scv_mm_s=5.0, max_vel_mm_s=350.0),
    "bridge": FeatureMotionLimit(90000.0, 40000.0, scv_mm_s=5.0, max_vel_mm_s=250.0),
    "overhang": FeatureMotionLimit(90000.0, 35000.0, scv_mm_s=5.0, max_vel_mm_s=250.0),
    "support": FeatureMotionLimit(120000.0, 65000.0, scv_mm_s=7.0, max_vel_mm_s=450.0),
    "gap_fill": FeatureMotionLimit(100000.0, 45000.0, scv_mm_s=5.0, max_vel_mm_s=300.0),
    "travel": FeatureMotionLimit(140000.0, 80000.0, scv_mm_s=10.0, max_vel_mm_s=600.0),
    "default": FeatureMotionLimit(100000.0, 45000.0, scv_mm_s=5.0, max_vel_mm_s=350.0),
}


@dataclasses.dataclass
class Move2D:
    """Single parsed 2D XY G-code segment with canonical Kalico feature tag."""

    x0_mm: float
    y0_mm: float
    x1_mm: float
    y1_mm: float
    feed_mm_s: float
    de_mm: float
    feature: str
    is_travel: bool
    length_mm: float = 0.0
    ux: float = 0.0
    uy: float = 0.0
    accel_mm_s2: float = 0.0
    scv_mm_s: float = 5.0
    v_cruise_mm_s: float = 0.0
    v_start_mm_s: float = 0.0
    v_end_mm_s: float = 0.0
    t_acc_s: float = 0.0
    t_cruise_s: float = 0.0
    t_dec_s: float = 0.0
    t_start_s: float = 0.0
    t_end_s: float = 0.0


@dataclasses.dataclass
class FeatureStats:
    """Per-feature motion & accuracy summary."""

    feature: str
    move_count: int
    time_ms: float
    max_accel_mm_s2: float
    max_contour_err_um: float


@dataclasses.dataclass
class Sim2DResult:
    """Full 2D coupled X+Y CoreXY G-code simulation telemetry and metrics."""

    source: str
    t_s: np.ndarray
    x_cmd_mm: np.ndarray
    y_cmd_mm: np.ndarray
    x_sm_mm: np.ndarray
    y_sm_mm: np.ndarray
    x_act_mm: np.ndarray
    y_act_mm: np.ndarray
    contour_err_um: np.ndarray
    tracking_err_um: np.ndarray
    iq_meas_a_a: np.ndarray
    iq_meas_b_a: np.ndarray
    iq_ff_a_a: np.ndarray
    iq_ff_b_a: np.ndarray
    vq_v: np.ndarray
    feature_names: list[str]
    feature_idx: np.ndarray
    moves: list[Move2D]
    feature_stats: dict[str, FeatureStats]
    m106_events: int
    max_contour_err_um: float
    outer_wall_max_err_um: float
    rms_contour_err_um: float
    bowden_pa_corner_err_um: float
    peak_iq_a: float
    peak_vq_v: float
    smoother_x: str
    smoother_y: str
    total_time_ms: float
    frame_mode_peak_um: float = 0.0

    def summary_metrics(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "move_count": len(self.moves),
            "total_time_ms": round(self.total_time_ms, 2),
            "smoother_x": self.smoother_x,
            "smoother_y": self.smoother_y,
            "max_contour_err_um": round(self.max_contour_err_um, 2),
            "outer_wall_max_err_um": round(self.outer_wall_max_err_um, 2),
            "rms_contour_err_um": round(self.rms_contour_err_um, 2),
            "frame_mode_peak_um": round(self.frame_mode_peak_um, 2),
            "bowden_pa_corner_err_um": round(self.bowden_pa_corner_err_um, 2),
            "peak_iq_a": round(self.peak_iq_a, 3),
            "peak_vq_v": round(self.peak_vq_v, 2),
            "m106_events": self.m106_events,
            "feature_move_counts": {k: v.move_count for k, v in self.feature_stats.items()},
            "feature_breakdown": {
                k: {
                    "moves": v.move_count,
                    "time_ms": round(v.time_ms, 2),
                    "max_accel_mm_s2": round(v.max_accel_mm_s2, 1),
                    "max_contour_err_um": round(v.max_contour_err_um, 2),
                }
                for k, v in self.feature_stats.items()
            },
        }


# ---------------------------------------------------------------------------
# G-Code Parsing + 2D SCV Junction Lookahead Planner
# ---------------------------------------------------------------------------

_RE_SET_FEAT = re.compile(r'SET_PRINT_FEATURE\s+FEATURE=["\']?([^"\';\r\n]+)', re.IGNORECASE)
_RE_TYPE = re.compile(r";\s*(?:TYPE|FEATURE)\s*:\s*(.+)", re.IGNORECASE)
_RE_WORD = re.compile(r"([XYEF])\s*([-+]?\d*\.?\d+)", re.IGNORECASE)


def parse_gcode_2d(
    text: str,
    bundle: KalicoBundle,
    *,
    feature_limits: dict[str, FeatureMotionLimit] | None = None,
    max_moves: int = 350,
    start_xy_mm: tuple[float, float] = (140.0, 140.0),
) -> tuple[list[Move2D], int]:
    """Parse OrcaSlicer/PrusaSlicer/SuperSlicer G-code into 2D XY moves.

    Uses real Kalico ``feature_accel.normalize_feature_name()`` to canonicalize
    feature tags and counts ``M106``/``M107`` CPAP fan transitions.
    """
    fa = bundle.feature_accel
    limits = feature_limits or DEFAULT_FEATURE_LIMITS
    default_lim = limits.get("default", DEFAULT_FEATURE_LIMITS["default"])

    abs_xy = True
    abs_e = True
    cur_x, cur_y = float(start_xy_mm[0]), float(start_xy_mm[1])
    cur_e = 0.0
    cur_feed_mm_s = 200.0
    current_feature = "default"
    have_pos = False
    m106_events = 0
    moves: list[Move2D] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_sf = _RE_SET_FEAT.search(line)
        if m_sf:
            current_feature = fa.normalize_feature_name(m_sf.group(1))
            continue
        m_tp = _RE_TYPE.match(line)
        if m_tp:
            current_feature = fa.normalize_feature_name(m_tp.group(1))
            continue

        code_part = line.split(";", 1)[0].strip()
        if not code_part:
            continue
        upper = code_part.upper()

        if upper.startswith(("M106", "M107")):
            m106_events += 1
            continue
        if upper.startswith("G90"):
            abs_xy = True
            continue
        if upper.startswith("G91"):
            abs_xy = False
            continue
        if upper.startswith("M82"):
            abs_e = True
            continue
        if upper.startswith("M83"):
            abs_e = False
            continue
        if upper.startswith("G92"):
            for letter, val_s in _RE_WORD.findall(code_part[3:]):
                val = float(val_s)
                u = letter.upper()
                if u == "X":
                    cur_x = val
                elif u == "Y":
                    cur_y = val
                elif u == "E":
                    cur_e = val
            continue

        if not upper.startswith(("G0 ", "G1 ", "G0\t", "G1\t")):
            continue

        is_g0 = upper.startswith("G0")
        nx, ny, ne = cur_x, cur_y, cur_e
        de = 0.0
        has_xy = False
        for letter, val_s in _RE_WORD.findall(code_part[2:]):
            val = float(val_s)
            u = letter.upper()
            if u == "X":
                nx = val if abs_xy else cur_x + val
                has_xy = True
            elif u == "Y":
                ny = val if abs_xy else cur_y + val
                has_xy = True
            elif u == "E":
                if abs_e:
                    de = val - cur_e
                    ne = val
                else:
                    de = val
                    ne = cur_e + val
            elif u == "F" and val > 0.0:
                cur_feed_mm_s = val / 60.0

        if not has_xy:
            cur_e = ne
            continue

        # First positioning move establishes starting coordinates without a giant jump
        if not have_pos:
            cur_x, cur_y, cur_e = nx, ny, ne
            have_pos = True
            continue

        dx = nx - cur_x
        dy = ny - cur_y
        dist = math.hypot(dx, dy)
        if dist < 1e-4:
            cur_x, cur_y, cur_e = nx, ny, ne
            continue

        is_travel = is_g0 or (de <= 0.0 and current_feature == "travel")
        feat = "travel" if is_g0 else current_feature
        lim = limits.get(feat, default_lim)
        ux = dx / dist
        uy = dy / dist
        # Directional CoreXY limited acceleration: strictly respects both |a_x| <= a_x_max and |a_y| <= a_y_max
        ax_bound = lim.max_x_accel_mm_s2 / max(abs(ux), 1e-9)
        ay_bound = lim.max_y_accel_mm_s2 / max(abs(uy), 1e-9)
        a_move = min(ax_bound, ay_bound)
        v_nom = min(cur_feed_mm_s, lim.max_vel_mm_s)

        moves.append(
            Move2D(
                x0_mm=cur_x,
                y0_mm=cur_y,
                x1_mm=nx,
                y1_mm=ny,
                feed_mm_s=v_nom,
                de_mm=max(0.0, de),
                feature=feat,
                is_travel=is_travel,
                length_mm=dist,
                ux=ux,
                uy=uy,
                accel_mm_s2=a_move,
                scv_mm_s=lim.scv_mm_s,
                v_cruise_mm_s=v_nom,
            )
        )
        cur_x, cur_y, cur_e = nx, ny, ne
        if len(moves) >= max_moves:
            break

    return moves, m106_events


def _plan_lookahead_2d(moves: list[Move2D]) -> float:
    """Apply Klipper-style 2D SCV junction velocity and two-pass trapezoidal lookahead."""
    n = len(moves)
    if n == 0:
        return 0.0

    # 1. Junction speed caps between consecutive moves (exact Klipper SCV formula)
    junc_v = [0.0] * (n + 1)
    sqrt2_m1 = math.sqrt(2.0) - 1.0
    for i in range(1, n):
        m0 = moves[i - 1]
        m1 = moves[i]
        cos_theta = -(m0.ux * m1.ux + m0.uy * m1.uy)
        if cos_theta > 0.999999:
            v_j = 0.0
        elif cos_theta < -0.999999:
            v_j = min(m0.feed_mm_s, m1.feed_mm_s)
        else:
            sin_half = math.sqrt(max(0.0, 0.5 * (1.0 - cos_theta)))
            scv = min(m0.scv_mm_s, m1.scv_mm_s)
            v2 = scv * scv * sqrt2_m1 * sin_half / max(1.0 - sin_half, 1e-9)
            v_j = min(math.sqrt(max(0.0, v2)), m0.feed_mm_s, m1.feed_mm_s)
        junc_v[i] = v_j

    # 2. Backward pass (deceleration feasibility)
    for i in range(n - 1, -1, -1):
        m = moves[i]
        v_max_start = math.sqrt(junc_v[i + 1] ** 2 + 2.0 * m.accel_mm_s2 * m.length_mm)
        junc_v[i] = min(junc_v[i], v_max_start)

    # 3. Forward pass (acceleration feasibility)
    for i in range(n):
        m = moves[i]
        v_max_end = math.sqrt(junc_v[i] ** 2 + 2.0 * m.accel_mm_s2 * m.length_mm)
        junc_v[i + 1] = min(junc_v[i + 1], v_max_end)

    # 4. Exact trapezoid / triangle timing for each move
    t_cursor = 0.0
    for i, m in enumerate(moves):
        vs = junc_v[i]
        ve = junc_v[i + 1]
        a = m.accel_mm_s2
        L = m.length_mm
        vc = m.feed_mm_s
        # Peak reachable speed in triangle profile
        v_peak = math.sqrt(max(0.0, 0.5 * (vs * vs + ve * ve) + a * L))
        if v_peak <= vc:
            vc = v_peak
            t_acc = max(0.0, (vc - vs) / a)
            t_dec = max(0.0, (vc - ve) / a)
            t_cr = 0.0
        else:
            t_acc = max(0.0, (vc - vs) / a)
            t_dec = max(0.0, (vc - ve) / a)
            d_acc = 0.5 * (vs + vc) * t_acc
            d_dec = 0.5 * (vc + ve) * t_dec
            d_cr = max(0.0, L - d_acc - d_dec)
            t_cr = d_cr / max(vc, 1e-9)

        m.v_start_mm_s = vs
        m.v_end_mm_s = ve
        m.v_cruise_mm_s = vc
        m.t_acc_s = t_acc
        m.t_cruise_s = t_cr
        m.t_dec_s = t_dec
        m.t_start_s = t_cursor
        t_cursor += t_acc + t_cr + t_dec
        m.t_end_s = t_cursor

    return t_cursor


def _sample_2d_trajectory(
    moves: list[Move2D],
    dt: float,
    lead_s: float = 0.015,
    pad_s: float = 0.030,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Sample planned 2D piecewise-trapezoidal trajectory on a uniform grid."""
    t_move_total = moves[-1].t_end_s
    t_total = lead_s + t_move_total + pad_s
    n = int(round(t_total / dt)) + 1
    t = np.arange(n, dtype=float) * dt
    x = np.full(n, moves[0].x0_mm, dtype=float)
    y = np.full(n, moves[0].y0_mm, dtype=float)
    e_rate = np.zeros(n, dtype=float)

    feat_names = sorted({m.feature for m in moves})
    feat_to_idx = {f: i for i, f in enumerate(feat_names)}
    feat_idx = np.full(n, feat_to_idx[moves[0].feature], dtype=np.int32)

    for m in moves:
        t0 = lead_s + m.t_start_s
        t1 = lead_s + m.t_end_s
        i0 = max(0, int(math.floor(t0 / dt)))
        i1 = min(n, int(math.ceil(t1 / dt)) + 1)
        if i1 <= i0:
            continue
        tm = t[i0:i1] - t0
        a = m.accel_mm_s2
        vs = m.v_start_mm_s
        vc = m.v_cruise_mm_s
        ta = m.t_acc_s
        tc = m.t_cruise_s
        td = m.t_dec_s
        t_dur = ta + tc + td

        d_acc = vs * ta + 0.5 * a * ta * ta
        d_cr = vc * tc

        s = np.empty_like(tm)
        v_inst = np.empty_like(tm)
        m_pre = tm <= 0.0
        m_acc = (tm > 0.0) & (tm <= ta)
        m_cr = (tm > ta) & (tm <= ta + tc)
        m_dec = (tm > ta + tc) & (tm < t_dur)
        m_post = tm >= t_dur

        s[m_pre] = 0.0
        v_inst[m_pre] = vs

        s[m_acc] = vs * tm[m_acc] + 0.5 * a * tm[m_acc] ** 2
        v_inst[m_acc] = vs + a * tm[m_acc]

        dt_cr = tm[m_cr] - ta
        s[m_cr] = d_acc + vc * dt_cr
        v_inst[m_cr] = vc

        dt_dec = tm[m_dec] - (ta + tc)
        s[m_dec] = d_acc + d_cr + vc * dt_dec - 0.5 * a * dt_dec ** 2
        v_inst[m_dec] = np.maximum(0.0, vc - a * dt_dec)

        s[m_post] = m.length_mm
        v_inst[m_post] = m.v_end_mm_s

        s = np.clip(s, 0.0, m.length_mm)
        x[i0:i1] = m.x0_mm + m.ux * s
        y[i0:i1] = m.y0_mm + m.uy * s
        feat_idx[i0:i1] = feat_to_idx[m.feature]
        if m.de_mm > 0.0 and m.length_mm > 1e-9:
            e_rate[i0:i1] = (m.de_mm / m.length_mm) * v_inst

    # Fill trailing pad with final position and last feature
    last_i = min(n, int(math.ceil((lead_s + t_move_total) / dt)))
    if last_i < n:
        x[last_i:] = moves[-1].x1_mm
        y[last_i:] = moves[-1].y1_mm
        feat_idx[last_i:] = feat_to_idx[moves[-1].feature]

    return t, x, y, e_rate, feat_idx, feat_names


# ---------------------------------------------------------------------------
# Real Kalico Smoother + 2D CoreXY FF Table + Coupled 25 kHz 2D Plant
# ---------------------------------------------------------------------------


def _apply_smoother_1d(
    bundle: KalicoBundle,
    pos_raw: np.ndarray,
    dt: float,
    smoother_name: str,
    freq_hz: float,
    damping: float,
) -> tuple[np.ndarray, float]:
    from .kalico_chelper import CompiledIntegrateSmoother, is_kalico_chelper_available

    sd = bundle.shaper_defs
    cfg = {s.name: s for s in sd.INPUT_SMOOTHERS}[smoother_name]
    C, t_sm = cfg.init_func(freq_hz, damping)
    if is_kalico_chelper_available(bundle.repo_root):
        t_grid = np.arange(len(pos_raw), dtype=np.float64) * dt
        c_smoother = CompiledIntegrateSmoother(bundle.repo_root)
        pos_sm = c_smoother.smooth_axis_profile(
            t_grid, pos_raw, C, float(t_sm), normalized=True
        )
        return pos_sm, float(t_sm)
    offset = sd.get_smoother_offset(C, t_sm, normalized=True)
    half_n = int(math.ceil((0.5 * t_sm + abs(offset)) / dt)) + 2
    tk = np.arange(-half_n, half_n + 1) * dt
    half = 0.5 * t_sm
    u_all = tk + offset
    w = np.zeros_like(u_all)
    mask = (u_all >= -half) & (u_all <= half)
    u = u_all[mask]
    val = np.zeros_like(u)
    for c in reversed(C):
        val = val * u + c
    w[mask] = val
    w = w / (np.sum(w) * dt)
    pos_pad = np.pad(pos_raw, half_n, mode="edge")
    pos_sm = np.convolve(pos_pad, w * dt, mode="valid")
    return pos_sm, float(t_sm)


def _generate_corexy_ff_tables_2d(
    bundle: KalicoBundle,
    params: PlantParams,
    t_grid: np.ndarray,
    x_sm_mm: np.ndarray,
    y_sm_mm: np.ndarray,
    *,
    belt_inverse_mode: str = "kelvin_voigt",
    rail_friction_ff_n: float = 2.0,
    sync_rate_hz: int = 2000,
    ma_per_lsb: float = 1.0,
    cogging_lut_a: Any = None,
    cogging_lut_b: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate real Kalico FFTableGenerator velocity & Iq tables for CoreXY Belts A & B."""
    ff_mod = bundle.tmc4671_ff_table
    dt_table = 1.0 / float(sync_rate_hz)
    dt_grid = float(t_grid[1] - t_grid[0])
    t_max = float(t_grid[-1])

    rotor_g, load_x_g, load_y_g = ff_mod.calc_table_gains(
        mass_x_kg=params.m_x_kg,
        mass_y_kg=params.m_y_kg,
        motors_per_belt=params.motors_per_belt,
        rotation_distance_mm=params.rotation_distance_mm,
        torque_constant_nm_per_a=params.kt_peak_nm_per_a,
        rotor_inertia_kg_m2=params.rotor_inertia_kg_m2,
        kinematics="corexy",
    )
    fric_g = ff_mod.calc_friction_gain(
        motors_per_belt=params.motors_per_belt,
        rotation_distance_mm=params.rotation_distance_mm,
        torque_constant_nm_per_a=params.kt_peak_nm_per_a,
        kinematics="corexy",
    )

    def _interp(arr: np.ndarray, ts: float) -> float:
        if ts <= 0.0:
            return float(arr[0])
        if ts >= t_max:
            return float(arr[-1])
        idx = ts / dt_grid
        i0 = int(idx)
        frac = idx - i0
        return float(arr[i0] * (1.0 - frac) + arr[i0 + 1] * frac)

    def sample_a(t0: float, step: float, count: int) -> list[float]:
        return [_interp(x_sm_mm, t0 + k * step) + _interp(y_sm_mm, t0 + k * step) for k in range(count)]

    def sample_b(t0: float, step: float, count: int) -> list[float]:
        return [_interp(x_sm_mm, t0 + k * step) - _interp(y_sm_mm, t0 + k * step) for k in range(count)]

    vel_per_mm_s = 1000.0
    clamp_lsb = (params.i_peak_max_a * 1000.0) / ma_per_lsb
    p0_a = float(x_sm_mm[0] + y_sm_mm[0])
    p0_b = float(x_sm_mm[0] - y_sm_mm[0])

    n_ticks = int(math.ceil(t_max / dt_table)) + 1
    t_tab = np.arange(n_ticks, dtype=float) * dt_table

    def _gen_belt(
        sample_belt,
        p0_belt: float,
        load_signs: tuple[float, float],
        cogging_lut: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        gen = ff_mod.FFTableGenerator(
            tick_time=dt_table,
            vel_per_mm_s=vel_per_mm_s,
            vel_gain=1.0,
            rotor_gain=rotor_g,
            load_gains=(load_x_g, load_y_g),
            load_signs=load_signs,
            loads=(
                ff_mod.PlannedLoad(params.f_x_hz, params.zeta_x),
                ff_mod.PlannedLoad(params.f_y_hz, params.zeta_y),
            ),
            ma_per_lsb=ma_per_lsb,
            clamp_lsb=lambda: clamp_lsb,
            kinematics="corexy",
            belt_inverse_mode=belt_inverse_mode,
            rail_friction_ff_n=rail_friction_ff_n,
            rail_friction_ma_per_n=fric_g,
            rail_friction_v0_mm_s=params.rail_friction_v0_m_s * 1000.0,
            cogging_lut=cogging_lut,
        )
        gen.start(0.0, p0_belt, p0_a, p0_b)
        entries = gen.generate(sample_belt, sample_a, sample_b, t_max)
        v_tab = np.zeros(n_ticks, dtype=float)
        iq_tab = np.zeros(n_ticks, dtype=float)
        for ts, vel_reg, trq_lsb in entries:
            idx = int(round(ts / dt_table))
            if 0 <= idx < n_ticks:
                v_tab[idx] = vel_reg / vel_per_mm_s
                iq_tab[idx] = (trq_lsb * ma_per_lsb) / 1000.0
        return v_tab, iq_tab

    va_tab, iqa_tab = _gen_belt(sample_a, p0_a, (1.0, 1.0), cogging_lut=cogging_lut_a)
    vb_tab, iqb_tab = _gen_belt(sample_b, p0_b, (1.0, -1.0), cogging_lut=cogging_lut_b)

    # Kelvin-Voigt belt-stretch pre-compensation on X and Y, mapped to CoreXY Belts A & B
    x_load_tab = np.interp(t_tab, t_grid, x_sm_mm)
    y_load_tab = np.interp(t_tab, t_grid, y_sm_mm)
    if belt_inverse_mode == "kelvin_voigt":
        sfx = ff_mod.BeltStretchFilter(params.f_x_hz, params.zeta_x, mode="kelvin_voigt")
        sfy = ff_mod.BeltStretchFilter(params.f_y_hz, params.zeta_y, mode="kelvin_voigt")
        ax_tab = np.gradient(np.gradient(x_load_tab, dt_table), dt_table)
        ay_tab = np.gradient(np.gradient(y_load_tab, dt_table), dt_table)
        ux_tab = np.array([sfx.advance(float(a), dt_table) for a in ax_tab])
        uy_tab = np.array([sfy.advance(float(a), dt_table) for a in ay_tab])
        x_mot_tab = x_load_tab + ux_tab
        y_mot_tab = y_load_tab + uy_tab
    else:
        x_mot_tab = x_load_tab
        y_mot_tab = y_load_tab

    a_mot_tab = x_mot_tab + y_mot_tab
    b_mot_tab = x_mot_tab - y_mot_tab
    return t_tab, a_mot_tab, va_tab, iqa_tab, b_mot_tab, vb_tab, iqb_tab


def _compute_polyline_contour_error_um(
    x_act_mm: np.ndarray,
    y_act_mm: np.ndarray,
    moves: list[Move2D],
) -> np.ndarray:
    """Compute exact 2D geometric contour error (shortest distance to commanded polyline) in um."""
    n = len(x_act_mm)
    min_d2 = np.full(n, np.inf, dtype=float)
    for m in moves:
        dx = m.x1_mm - m.x0_mm
        dy = m.y1_mm - m.y0_mm
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            d2 = (x_act_mm - m.x0_mm) ** 2 + (y_act_mm - m.y0_mm) ** 2
        else:
            t_proj = ((x_act_mm - m.x0_mm) * dx + (y_act_mm - m.y0_mm) * dy) / l2
            t_proj = np.clip(t_proj, 0.0, 1.0)
            px = m.x0_mm + t_proj * dx
            py = m.y0_mm + t_proj * dy
            d2 = (x_act_mm - px) ** 2 + (y_act_mm - py) ** 2
        np.minimum(min_d2, d2, out=min_d2)
    return np.sqrt(min_d2) * 1000.0


def simulate_gcode_2d(
    bundle: KalicoBundle,
    params: PlantParams,
    gcode_text: str | None = None,
    *,
    source: str = "builtin_2d_test_shape",
    feature_limits: dict[str, FeatureMotionLimit] | None = None,
    smoother_y: str = "smooth_convex_kv",
    smoother_x: str = "smooth_convex_kv",
    smoother_damping_y: float = 0.18,
    smoother_damping_x: float = 0.18,
    bowden_pa_residual_s: float = 0.004,
    line_width_um: float = 450.0,
    faults: FaultConfig | None = None,
    include_frame_mode: bool = True,
    cogging_lut_a: Any = None,
    cogging_lut_b: Any = None,
    seed: int = 42,
) -> Sim2DResult:
    """Run coupled 2D X+Y CoreXY G-code simulation against real Kalico modules."""
    flt = faults or FaultConfig()
    text = gcode_text if gcode_text is not None else BUILTIN_2D_TEST_GCODE
    moves, m106_events = parse_gcode_2d(text, bundle, feature_limits=feature_limits)
    if not moves:
        raise ValueError(f"No valid 2D XY moves parsed from G-code source {source!r}")

    _plan_lookahead_2d(moves)
    dt = params.dt_plant_s
    t_grid, x_cmd, y_cmd, e_rate, feat_idx, feat_names = _sample_2d_trajectory(moves, dt)

    # Apply real Kalico input smoothers independently to X and Y (nominal controller tuning)
    x_sm, _ = _apply_smoother_1d(bundle, x_cmd, dt, smoother_x, params.f_x_hz, smoother_damping_x)
    y_sm, _ = _apply_smoother_1d(bundle, y_cmd, dt, smoother_y, params.f_y_hz, smoother_damping_y)

    # Generate real Kalico 2 kHz feedforward tables for CoreXY Belt A (X+Y) & Belt B (X-Y)
    t_tab, a_mot_tab, va_tab, iqa_tab, b_mot_tab, vb_tab, iqb_tab = _generate_corexy_ff_tables_2d(
        bundle,
        params,
        t_grid,
        x_sm,
        y_sm,
        belt_inverse_mode="kelvin_voigt",
        rail_friction_ff_n=params.rail_friction_n,
        cogging_lut_a=cogging_lut_a,
        cogging_lut_b=cogging_lut_b,
    )

    # Interpolate 2 kHz tables onto 25 kHz FOC plant grid (SI units: m, m/s, A)
    sa_ref = np.interp(t_grid, t_tab, a_mot_tab) * 1e-3
    va_ref = np.interp(t_grid, t_tab, va_tab) * 1e-3
    iqa_ff = np.interp(t_grid, t_tab, iqa_tab)
    sb_ref = np.interp(t_grid, t_tab, b_mot_tab) * 1e-3
    vb_ref = np.interp(t_grid, t_tab, vb_tab) * 1e-3
    iqb_ff = np.interp(t_grid, t_tab, iqb_tab)

    # Coupled 25 kHz 2D X+Y Kelvin-Voigt belt + 180 Hz TMC4671 FOC + Coulomb friction + faults + 2nd frame mode
    n = len(t_grid)
    rng = np.random.default_rng(seed)

    f_x_true = params.f_x_hz * (1.0 + flt.df_frac)
    f_y_true = params.f_y_hz * (1.0 + flt.df_frac)
    wx = 2.0 * math.pi * f_x_true
    wy = 2.0 * math.pi * f_y_true
    kx = params.m_x_kg * wx * wx
    cx = 2.0 * params.zeta_x * params.m_x_kg * wx
    ky = params.m_y_kg * wy * wy
    cy = 2.0 * params.zeta_y * params.m_y_kg * wy

    r_p = params.pulley_radius_m
    kt = params.kt_peak_nm_per_a
    m_rot_motor = params.rotor_inertia_kg_m2 / (r_p * r_p)
    n_mot_belt = float(params.motors_per_belt)
    m_rot_belt = n_mot_belt * m_rot_motor
    force_per_amp_motor = kt / r_p
    force_per_amp_belt = n_mot_belt * force_per_amp_motor

    kp_v = m_rot_motor * (2.0 * math.pi * params.foc_vel_bw_hz) / force_per_amp_motor
    kp_p = 2.0 * math.pi * (params.foc_vel_bw_hz / 4.0)
    rot_m = params.rotation_distance_mm * 1e-3
    enc_m = rot_m / float(params.encoder_counts_per_rev)
    f_fric_base = params.rail_friction_n if flt.rail_friction_n is None else flt.rail_friction_n
    v0 = params.rail_friction_v0_m_s
    i_max = params.i_peak_max_a
    r_ph = params.r_phase_ohm
    mx = params.m_x_kg
    my = params.m_y_kg
    adc_sigma = params.adc_noise_rms_a

    # Injectable disturbance constants
    cog_a = flt.cogging_50x_ma * 1e-3
    cog_phase_scale = 2.0 * math.pi * 50.0 / rot_m
    f_bias = force_per_amp_belt * (flt.awd_rear_bias_ma * 1e-3)
    hotspot_range = flt.hotspot_y_range_mm
    hotspot_extra = flt.hotspot_extra_n
    strike_t0 = flt.nozzle_strike_t_s
    strike_t1 = (strike_t0 + flt.nozzle_strike_dur_s) if strike_t0 is not None else -1.0
    strike_force = flt.nozzle_strike_force_n

    # Optional 2nd structural/frame modal oscillator (coupled base/portal racking)
    use_frame_mode = (
        include_frame_mode
        and params.frame_mode_freq_hz > 0.0
        and (params.frame_mode_share_x > 0.0 or params.frame_mode_share_y > 0.0)
    )
    wf = 2.0 * math.pi * params.frame_mode_freq_hz
    wf2 = wf * wf
    two_zf_wf = 2.0 * params.frame_mode_damping * wf
    share_fx = params.frame_mode_share_x
    share_fy = params.frame_mode_share_y
    xf = yf = vxf = vyf = 0.0
    frame_peak_m = 0.0

    # Initial state at rest on starting coordinate
    sa = float(sa_ref[0])
    sb = float(sb_ref[0])
    xl = 0.5 * (sa + sb)
    yl = 0.5 * (sa - sb)
    va = vb = vxl = vyl = 0.0

    xl_hist = np.empty(n, dtype=float)
    yl_hist = np.empty(n, dtype=float)
    vxl_hist = np.empty(n, dtype=float)
    vyl_hist = np.empty(n, dtype=float)
    iqa_hist = np.empty(n, dtype=float)
    iqb_hist = np.empty(n, dtype=float)
    vq_hist = np.empty(n, dtype=float)
    noise_a_arr = rng.normal(0.0, adc_sigma, n)
    noise_b_arr = rng.normal(0.0, adc_sigma, n)

    for i in range(n):
        ti = float(t_grid[i])
        xl_hist[i] = (xl + xf) * 1e3
        yl_hist[i] = (yl + yf) * 1e3
        vxl_hist[i] = (vxl + vxf) * 1e3
        vyl_hist[i] = (vyl + vyf) * 1e3

        sa_q = round(sa / enc_m) * enc_m
        sb_q = round(sb / enc_m) * enc_m

        v_cmd_a = va_ref[i] + kp_p * (sa_ref[i] - sa_q)
        v_cmd_b = vb_ref[i] + kp_p * (sb_ref[i] - sb_q)
        iq_a = iqa_ff[i] + kp_v * (v_cmd_a - va) + noise_a_arr[i]
        iq_b = iqb_ff[i] + kp_v * (v_cmd_b - vb) + noise_b_arr[i]
        if iq_a > i_max:
            iq_a = i_max
        elif iq_a < -i_max:
            iq_a = -i_max
        if iq_b > i_max:
            iq_b = i_max
        elif iq_b < -i_max:
            iq_b = -i_max

        iqa_hist[i] = iq_a
        iqb_hist[i] = iq_b
        vq_a = abs(iq_a) * r_ph + kt * abs(va) / r_p
        vq_b = abs(iq_b) * r_ph + kt * abs(vb) / r_p
        vq_hist[i] = vq_a if vq_a >= vq_b else vq_b

        # CoreXY kinematic transform from Belt A/B pulley positions to X/Y belt drive points
        xm = 0.5 * (sa + sb)
        ym = 0.5 * (sa - sb)
        vxm = 0.5 * (va + vb)
        vym = 0.5 * (va - vb)

        f_belt_x = kx * (xm - xl) + cx * (vxm - vxl)
        f_belt_y = ky * (ym - yl) + cy * (vym - vyl)

        # Virtual work projection of X/Y belt tensions back onto Belt A and Belt B
        f_belt_a = 0.5 * (f_belt_x + f_belt_y)
        f_belt_b = 0.5 * (f_belt_x - f_belt_y)

        # Coulomb rail drag + optional localized Y rail hotspot
        f_drag_y = f_fric_base
        if hotspot_range is not None:
            y_mm = yl * 1e3
            if hotspot_range[0] <= y_mm <= hotspot_range[1]:
                f_drag_y += hotspot_extra
        f_fric_x = f_fric_base * math.tanh(vxl / v0)
        f_fric_y = f_drag_y * math.tanh(vyl / v0)

        # Optional mid-corner nozzle strike external blocking force
        f_strike_x = 0.0
        f_strike_y = 0.0
        if strike_t0 is not None and strike_t0 <= ti <= strike_t1:
            spd = math.hypot(vxl, vyl)
            if spd > 1e-6:
                f_strike_x = strike_force * (vxl / spd)
                f_strike_y = strike_force * (vyl / spd)
            else:
                f_strike_y = strike_force

        # Optional 50x/rev motor cogging ripple + AWD rear bias
        f_cog_a = force_per_amp_belt * cog_a * math.sin(cog_phase_scale * sa) if cog_a != 0.0 else 0.0
        f_cog_b = force_per_amp_belt * cog_a * math.sin(cog_phase_scale * sb) if cog_a != 0.0 else 0.0

        f_mot_a = force_per_amp_belt * iq_a - f_cog_a - f_bias
        f_mot_b = force_per_amp_belt * iq_b - f_cog_b + f_bias

        aa = (f_mot_a - f_belt_a) / m_rot_belt
        ab = (f_mot_b - f_belt_b) / m_rot_belt
        axl = (f_belt_x - f_fric_x - f_strike_x) / mx
        ayl = (f_belt_y - f_fric_y - f_strike_y) / my

        va += aa * dt
        vb += ab * dt
        vxl += axl * dt
        vyl += ayl * dt
        sa += va * dt
        sb += vb * dt
        xl += vxl * dt
        yl += vyl * dt

        if use_frame_mode:
            axf = -share_fx * axl - two_zf_wf * vxf - wf2 * xf
            ayf = -share_fy * ayl - two_zf_wf * vyf - wf2 * yf
            vxf += axf * dt
            vyf += ayf * dt
            xf += vxf * dt
            yf += vyf * dt
            f_mag = math.hypot(xf, yf)
            if f_mag > frame_peak_m:
                frame_peak_m = f_mag

    frame_mode_peak_um = frame_peak_m * 1e6

    # 2D geometric contour error (point-to-commanded-polyline) & dynamic tracking error
    contour_err_um = _compute_polyline_contour_error_um(xl_hist, yl_hist, moves)
    tracking_err_um = np.hypot(xl_hist - x_sm, yl_hist - y_sm) * 1000.0

    # Bowden PA corner error: first-order residual pressure lag on extrusion speed transients
    speed_mm_s = np.hypot(vxl_hist, vyl_hist)
    if bowden_pa_residual_s > 0.0 and np.any(e_rate > 0.0):
        # First-order low-pass of extrusion flow rate with time constant tau = bowden_pa_residual_s
        alpha_pa = dt / (bowden_pa_residual_s + dt)
        q_act = np.zeros(n, dtype=float)
        q_cur = 0.0
        for i in range(n):
            q_cur += alpha_pa * (e_rate[i] - q_cur)
            q_act[i] = q_cur
        # Evaluate corner bead-width error during active printing (speed > 20 mm/s and extruding)
        extruding = (e_rate > 1e-4) & (speed_mm_s > 20.0)
        if np.any(extruding):
            rel_flow_err = np.abs(q_act[extruding] - e_rate[extruding]) / np.maximum(e_rate[extruding], 1e-3)
            # Bead width scales as sqrt(Q_act / Q_cmd) -> delta_w ~ 0.5 * W * |dQ/Q|
            pa_corner_err_um = float(np.percentile(0.5 * line_width_um * np.clip(rel_flow_err, 0.0, 0.5), 98))
        else:
            pa_corner_err_um = 0.0
    else:
        pa_corner_err_um = 0.0

    # Feature breakdown
    feature_stats: dict[str, FeatureStats] = {}
    for fi, fname in enumerate(feat_names):
        f_moves = [m for m in moves if m.feature == fname]
        mask = feat_idx == fi
        max_err = float(np.max(contour_err_um[mask])) if np.any(mask) else 0.0
        time_ms = sum((m.t_end_s - m.t_start_s) * 1000.0 for m in f_moves)
        max_acc = max((m.accel_mm_s2 for m in f_moves), default=0.0)
        feature_stats[fname] = FeatureStats(
            feature=fname,
            move_count=len(f_moves),
            time_ms=time_ms,
            max_accel_mm_s2=max_acc,
            max_contour_err_um=max_err,
        )

    outer_wall_max = (
        feature_stats["outer_wall"].max_contour_err_um
        if "outer_wall" in feature_stats
        else float(np.max(contour_err_um))
    )

    return Sim2DResult(
        source=source,
        t_s=t_grid,
        x_cmd_mm=x_cmd,
        y_cmd_mm=y_cmd,
        x_sm_mm=x_sm,
        y_sm_mm=y_sm,
        x_act_mm=xl_hist,
        y_act_mm=yl_hist,
        contour_err_um=contour_err_um,
        tracking_err_um=tracking_err_um,
        iq_meas_a_a=iqa_hist,
        iq_meas_b_a=iqb_hist,
        iq_ff_a_a=iqa_ff,
        iq_ff_b_a=iqb_ff,
        vq_v=vq_hist,
        feature_names=feat_names,
        feature_idx=feat_idx,
        moves=moves,
        feature_stats=feature_stats,
        m106_events=m106_events,
        max_contour_err_um=float(np.max(contour_err_um)),
        outer_wall_max_err_um=outer_wall_max,
        rms_contour_err_um=float(np.sqrt(np.mean(contour_err_um ** 2))),
        bowden_pa_corner_err_um=pa_corner_err_um,
        peak_iq_a=float(max(np.max(np.abs(iqa_hist)), np.max(np.abs(iqb_hist)))),
        peak_vq_v=float(np.max(vq_hist)),
        smoother_x=smoother_x,
        smoother_y=smoother_y,
        total_time_ms=float(t_grid[-1] * 1000.0),
        frame_mode_peak_um=frame_mode_peak_um,
    )


# ---------------------------------------------------------------------------
# Self-Contained Zero-Dependency Dark-Themed HTML / Inline-SVG Report
# ---------------------------------------------------------------------------

_FEATURE_COLORS: dict[str, str] = {
    "outer_wall": "#58a6ff",
    "inner_wall": "#3fb950",
    "sparse_infill": "#d29922",
    "solid_infill": "#f0883e",
    "bridge": "#bc8cff",
    "travel": "#8b949e",
    "top_surface": "#79c0ff",
    "bottom_surface": "#56d364",
    "overhang": "#ff7b72",
    "support": "#a5d6ff",
    "gap_fill": "#e3b341",
    "default": "#6e7681",
}


def _err_color(err_um: float) -> str:
    if err_um < 10.0:
        return "#3fb950"
    if err_um < 25.0:
        return "#58a6ff"
    if err_um < 40.0:
        return "#d29922"
    return "#f85149"


def _downsample_indices(n: int, max_pts: int = 700) -> np.ndarray:
    if n <= max_pts:
        return np.arange(n, dtype=np.int64)
    return np.linspace(0, n - 1, max_pts, dtype=np.int64)


def _svg_xy_path_plot(sim: Sim2DResult, width: int = 560, height: int = 420) -> str:
    pad_l, pad_r, pad_t, pad_b = 54, 24, 28, 46
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    all_x = np.concatenate([sim.x_cmd_mm, sim.x_act_mm])
    all_y = np.concatenate([sim.y_cmd_mm, sim.y_act_mm])
    xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
    ymin, ymax = float(np.min(all_y)), float(np.max(all_y))
    span = max(xmax - xmin, ymax - ymin, 1.0)
    margin = 0.08 * span
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    half = 0.5 * span + margin
    x0, x1 = cx - half, cx + half
    y0, y1 = cy - half, cy + half

    def sx(x: float) -> float:
        return pad_l + (x - x0) / (x1 - x0) * pw

    def sy(y: float) -> float:
        return pad_t + ph - (y - y0) / (y1 - y0) * ph

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="2D XY nozzle path overlay">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0d1117"/>',
    ]

    # Grid & ticks
    for k in range(5):
        frac = k / 4.0
        gx = pad_l + frac * pw
        gy = pad_t + frac * ph
        xv = x0 + frac * (x1 - x0)
        yv = y1 - frac * (y1 - y0)
        parts.append(f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t + ph}" stroke="#21262d" stroke-width="1"/>')
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + pw}" y2="{gy:.1f}" stroke="#21262d" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{pad_t + ph + 16}" fill="#8b949e" font-size="10" text-anchor="middle">{xv:.1f}</text>')
        parts.append(f'<text x="{pad_l - 8}" y="{gy + 3:.1f}" fill="#8b949e" font-size="10" text-anchor="end">{yv:.1f}</text>')

    parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{height - 8}" fill="#8b949e" font-size="11" text-anchor="middle">X Position (mm)</text>')
    parts.append(f'<text x="14" y="{pad_t + ph / 2:.1f}" fill="#8b949e" font-size="11" text-anchor="middle" transform="rotate(-90 14 {pad_t + ph / 2:.1f})">Y Position (mm)</text>')

    # Actual path colored by contour error (downsampled segments)
    idx = _downsample_indices(len(sim.t_s), 550)
    for k in range(len(idx) - 1):
        i0, i1 = int(idx[k]), int(idx[k + 1])
        col = _err_color(float(max(sim.contour_err_um[i0], sim.contour_err_um[i1])))
        parts.append(
            f'<line x1="{sx(float(sim.x_act_mm[i0])):.2f}" y1="{sy(float(sim.y_act_mm[i0])):.2f}" '
            f'x2="{sx(float(sim.x_act_mm[i1])):.2f}" y2="{sy(float(sim.y_act_mm[i1])):.2f}" '
            f'stroke="{col}" stroke-width="2.4" stroke-linecap="round"/>'
        )

    # Commanded polyline dashed overlay
    cmd_pts = [f"{sx(sim.moves[0].x0_mm):.2f},{sy(sim.moves[0].y0_mm):.2f}"]
    for m in sim.moves:
        cmd_pts.append(f"{sx(m.x1_mm):.2f},{sy(m.y1_mm):.2f}")
    parts.append(
        f'<polyline points="{" ".join(cmd_pts)}" fill="none" stroke="#f0f6fc" '
        f'stroke-width="1.2" stroke-dasharray="4 3" opacity="0.85"/>'
    )

    # Start / End markers
    parts.append(f'<circle cx="{sx(sim.moves[0].x0_mm):.2f}" cy="{sy(sim.moves[0].y0_mm):.2f}" r="4" fill="#3fb950" stroke="#0d1117" stroke-width="1.5"/>')
    parts.append(f'<circle cx="{sx(sim.moves[-1].x1_mm):.2f}" cy="{sy(sim.moves[-1].y1_mm):.2f}" r="4" fill="#f85149" stroke="#0d1117" stroke-width="1.5"/>')

    # Legend
    lx = pad_l + 6
    ly = 16
    legend_items = [
        ("#f0f6fc", "Commanded (dashed)"),
        ("#3fb950", "<10 um"),
        ("#58a6ff", "10-25 um"),
        ("#d29922", "25-40 um"),
        ("#f85149", ">40 um"),
    ]
    for col, lbl in legend_items:
        parts.append(f'<rect x="{lx}" y="{ly - 8}" width="10" height="6" rx="1" fill="{col}"/>')
        parts.append(f'<text x="{lx + 14}" y="{ly - 2}" fill="#c9d1d9" font-size="10">{lbl}</text>')
        lx += 78 if len(lbl) < 10 else 124

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_contour_err_timeseries(sim: Sim2DResult, width: int = 560, height: int = 240) -> str:
    pad_l, pad_r, pad_t, pad_b = 54, 18, 28, 38
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    t_ms = sim.t_s * 1000.0
    t_max = max(float(t_ms[-1]), 1.0)
    y_max = max(float(np.max(sim.contour_err_um)) * 1.15, 45.0)

    def sx(tm: float) -> float:
        return pad_l + (tm / t_max) * pw

    def sy(ev: float) -> float:
        return pad_t + ph - (ev / y_max) * ph

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Contour error time series">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0d1117"/>',
    ]

    # Feature background shading bands
    idx = _downsample_indices(len(sim.t_s), 650)
    run_start = 0
    for k in range(1, len(idx) + 1):
        changed = k == len(idx) or int(sim.feature_idx[idx[k]]) != int(sim.feature_idx[idx[run_start]])
        if changed:
            fi = int(sim.feature_idx[idx[run_start]])
            fname = sim.feature_names[fi]
            col = _FEATURE_COLORS.get(fname, "#6e7681")
            x_a = sx(float(t_ms[idx[run_start]]))
            x_b = sx(float(t_ms[idx[k - 1]]))
            parts.append(
                f'<rect x="{x_a:.2f}" y="{pad_t}" width="{max(1.0, x_b - x_a):.2f}" height="{ph}" '
                f'fill="{col}" opacity="0.14"/>'
            )
            run_start = k

    # Grid & Y ticks
    for k in range(5):
        frac = k / 4.0
        gy = pad_t + frac * ph
        yv = y_max * (1.0 - frac)
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + pw}" y2="{gy:.1f}" stroke="#21262d" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{gy + 3:.1f}" fill="#8b949e" font-size="10" text-anchor="end">{yv:.0f}</text>')
    for k in range(5):
        frac = k / 4.0
        gx = pad_l + frac * pw
        tv = t_max * frac
        parts.append(f'<text x="{gx:.1f}" y="{pad_t + ph + 14}" fill="#8b949e" font-size="10" text-anchor="middle">{tv:.0f}</text>')

    # 40 um outer-wall threshold dashed line
    y_thr = sy(40.0)
    parts.append(f'<line x1="{pad_l}" y1="{y_thr:.1f}" x2="{pad_l + pw}" y2="{y_thr:.1f}" stroke="#f85149" stroke-width="1" stroke-dasharray="4 3" opacity="0.75"/>')
    parts.append(f'<text x="{pad_l + pw - 4}" y="{y_thr - 4:.1f}" fill="#f85149" font-size="9" text-anchor="end">40 um outer-wall limit</text>')

    # Contour error polyline
    pts = [f"{sx(float(t_ms[i])):.2f},{sy(float(sim.contour_err_um[i])):.2f}" for i in idx]
    parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="#58a6ff" stroke-width="1.8"/>')

    # Axis labels & feature legend
    parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{height - 6}" fill="#8b949e" font-size="11" text-anchor="middle">Time (ms)</text>')
    parts.append(f'<text x="14" y="{pad_t + ph / 2:.1f}" fill="#8b949e" font-size="11" text-anchor="middle" transform="rotate(-90 14 {pad_t + ph / 2:.1f})">|Contour Err| (um)</text>')

    lx = pad_l + 4
    for fname in sim.feature_names[:6]:
        col = _FEATURE_COLORS.get(fname, "#6e7681")
        parts.append(f'<rect x="{lx}" y="8" width="9" height="9" rx="2" fill="{col}" opacity="0.75"/>')
        parts.append(f'<text x="{lx + 12}" y="16" fill="#c9d1d9" font-size="9.5">{html.escape(fname)}</text>')
        lx += max(72, 18 + len(fname) * 6)

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_iq_vq_timeseries(
    sim: Sim2DResult,
    i_peak_max_a: float,
    v_bus_usable_v: float,
    width: int = 560,
    height: int = 260,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 54, 48, 28, 38
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    t_ms = sim.t_s * 1000.0
    t_max = max(float(t_ms[-1]), 1.0)
    iq_lim = max(i_peak_max_a * 1.05, 1.0)
    vq_lim = max(v_bus_usable_v * 1.05, 10.0)

    def sx(tm: float) -> float:
        return pad_l + (tm / t_max) * pw

    def sy_iq(val: float) -> float:
        return pad_t + ph * (0.5 - 0.5 * (val / iq_lim))

    def sy_vq(val: float) -> float:
        return pad_t + ph - (val / vq_lim) * ph

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Iq and Vq time series">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0d1117"/>',
    ]

    # Grid + left axis (Iq A) + right axis (Vq V)
    for k in range(5):
        frac = k / 4.0
        gy = pad_t + frac * ph
        iq_v = iq_lim * (1.0 - 2.0 * frac)
        vq_v = vq_lim * (1.0 - frac)
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + pw}" y2="{gy:.1f}" stroke="#21262d" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{gy + 3:.1f}" fill="#58a6ff" font-size="10" text-anchor="end">{iq_v:+.1f}</text>')
        parts.append(f'<text x="{pad_l + pw + 6}" y="{gy + 3:.1f}" fill="#d29922" font-size="10" text-anchor="start">{vq_v:.0f}V</text>')
    for k in range(5):
        frac = k / 4.0
        gx = pad_l + frac * pw
        parts.append(f'<text x="{gx:.1f}" y="{pad_t + ph + 14}" fill="#8b949e" font-size="10" text-anchor="middle">{t_max * frac:.0f}</text>')

    idx = _downsample_indices(len(sim.t_s), 650)

    def _poly(arr: np.ndarray, yfn, color: str, sw: float = 1.5, dash: str = "") -> str:
        pts = [f"{sx(float(t_ms[i])):.2f},{yfn(float(arr[i])):.2f}" for i in idx]
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="{sw}"{d_attr}/>'

    parts.append(_poly(sim.iq_ff_a_a, sy_iq, "#79c0ff", 1.2, "3 2"))
    parts.append(_poly(sim.iq_meas_a_a, sy_iq, "#58a6ff", 1.7))
    parts.append(_poly(sim.iq_ff_b_a, sy_iq, "#56d364", 1.2, "3 2"))
    parts.append(_poly(sim.iq_meas_b_a, sy_iq, "#3fb950", 1.5))
    parts.append(_poly(sim.vq_v, sy_vq, "#d29922", 1.6))

    parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{height - 6}" fill="#8b949e" font-size="11" text-anchor="middle">Time (ms)</text>')
    parts.append(f'<text x="14" y="{pad_t + ph / 2:.1f}" fill="#58a6ff" font-size="11" text-anchor="middle" transform="rotate(-90 14 {pad_t + ph / 2:.1f})">Iq (A)</text>')
    parts.append(f'<text x="{width - 10}" y="{pad_t + ph / 2:.1f}" fill="#d29922" font-size="11" text-anchor="middle" transform="rotate(90 {width - 10} {pad_t + ph / 2:.1f})">Vq (V)</text>')

    legend = [
        ("#58a6ff", "Iq_A meas"),
        ("#79c0ff", "Iq_A FF"),
        ("#3fb950", "Iq_B meas"),
        ("#56d364", "Iq_B FF"),
        ("#d29922", "Vq bus (V)"),
    ]
    lx = pad_l + 4
    for col, lbl in legend:
        parts.append(f'<rect x="{lx}" y="9" width="9" height="6" rx="1" fill="{col}"/>')
        parts.append(f'<text x="{lx + 12}" y="16" fill="#c9d1d9" font-size="9.5">{lbl}</text>')
        lx += 82

    parts.append("</svg>")
    return "\n".join(parts)


def write_sil_html_report(
    report: BenchReport,
    sim_2d: Sim2DResult,
    out_path: str | pathlib.Path,
) -> pathlib.Path:
    """Write a self-contained, zero-external-dependency HTML/SVG SIL inspection report."""
    dest = pathlib.Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    p = report.plant
    i_peak_max = float(p.get("i_peak_max_a", 3.54))
    v_bus_usable = float(p.get("v_bus_usable_v", 44.2))

    svg_xy = _svg_xy_path_plot(sim_2d)
    svg_err = _svg_contour_err_timeseries(sim_2d)
    svg_iq = _svg_iq_vq_timeseries(sim_2d, i_peak_max, v_bus_usable)

    scenario_rows = []
    for s in report.scenarios:
        badge_cls = "pass" if s.passed else "fail"
        badge_txt = s.status.upper()
        scenario_rows.append(
            f"<tr>"
            f"<td class='mono'>{html.escape(s.name)}</td>"
            f"<td><span class='badge {badge_cls}'>{badge_txt}</span></td>"
            f"<td class='mono'>{html.escape(s.summary)}</td>"
            f"</tr>"
        )

    feat_rows = []
    for fname, st in sorted(sim_2d.feature_stats.items()):
        col = _FEATURE_COLORS.get(fname, "#6e7681")
        feat_rows.append(
            f"<tr>"
            f"<td><span class='dot' style='background:{col}'></span>{html.escape(fname)}</td>"
            f"<td class='num'>{st.move_count}</td>"
            f"<td class='num'>{st.time_ms:.1f} ms</td>"
            f"<td class='num'>{st.max_accel_mm_s2:,.0f} mm/s&sup2;</td>"
            f"<td class='num'>{st.max_contour_err_um:.2f} &mu;m</td>"
            f"</tr>"
        )

    overall_cls = "pass" if report.passed else "fail"
    n_scen = len(report.scenarios)
    overall_txt = f"ALL {n_scen} SCENARIOS PASS" if report.status == "pass" else f"BENCH {report.status.upper()}"
    frame_sub = (
        f" &middot; Frame={p['frame_mode_freq_hz']} Hz"
        if p.get("frame_mode_freq_hz", 0.0)
        else ""
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>PrintSim Kalico SIL/FIL Virtual Bench — {html.escape(report.printer_name)}</title>
<style>
  :root {{
    --bg: #0d1117;
    --card: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --pass: #3fb950;
    --fail: #f85149;
    --accent: #58a6ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: 1.35rem; font-weight: 600; }}
  .sub {{ color: var(--muted); font-size: 0.85rem; margin-top: 4px; }}
  .badge {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.04em;
  }}
  .badge.pass {{ background: rgba(63,185,80,0.16); color: var(--pass); border: 1px solid rgba(63,185,80,0.45); }}
  .badge.fail {{ background: rgba(248,81,73,0.16); color: var(--fail); border: 1px solid rgba(248,81,73,0.45); }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
    gap: 12px;
    margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
  }}
  .kpi .lbl {{ color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 1.25rem; font-weight: 600; margin-top: 4px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .grid2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
    gap: 16px;
    margin-bottom: 20px;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 16px;
  }}
  .card h2 {{
    margin: 0 0 12px 0;
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--text);
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  td.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; }}
  td.num {{ text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; vertical-align: middle; }}
  footer {{ color: var(--muted); font-size: 0.78rem; text-align: center; margin-top: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Kalico SIL/FIL Virtual Bench Report — {html.escape(report.printer_name)}</h1>
      <div class="sub">
        Plant: Y={p['f_y_hz']} Hz (&zeta;={p['zeta_y']}, m_y={p['m_y_g']} g) &middot;
        X={p['f_x_hz']} Hz (&zeta;={p['zeta_x']}, m_x={p['m_x_g']} g){frame_sub} &middot;
        FOC={p['foc_vel_bw_hz']} Hz &middot;
        Smoothers: X={html.escape(sim_2d.smoother_x)}, Y={html.escape(sim_2d.smoother_y)} &middot;
        Source: {html.escape(sim_2d.source)}
      </div>
    </div>
    <span class="badge {overall_cls}">{overall_txt}</span>
  </header>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Outer-Wall Max Err</div><div class="val">{sim_2d.outer_wall_max_err_um:.2f} &mu;m</div></div>
    <div class="kpi"><div class="lbl">Overall Max Contour Err</div><div class="val">{sim_2d.max_contour_err_um:.2f} &mu;m</div></div>
    <div class="kpi"><div class="lbl">Frame Mode Peak</div><div class="val">{sim_2d.frame_mode_peak_um:.2f} &mu;m</div></div>
    <div class="kpi"><div class="lbl">Bowden PA Corner Err</div><div class="val">{sim_2d.bowden_pa_corner_err_um:.2f} &mu;m</div></div>
    <div class="kpi"><div class="lbl">Peak Per-Motor Iq</div><div class="val">{sim_2d.peak_iq_a:.2f} / {i_peak_max:.2f} A</div></div>
    <div class="kpi"><div class="lbl">Peak Bus Vq</div><div class="val">{sim_2d.peak_vq_v:.1f} / {v_bus_usable:.1f} V</div></div>
    <div class="kpi"><div class="lbl">M106/M107 Transitions</div><div class="val">{sim_2d.m106_events}</div></div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>1. 2D XY Nozzle Path Overlay (Commanded Dashed vs. Actual Solid)</h2>
      {svg_xy}
    </div>
    <div>
      <div class="card">
        <h2>2. |Contour Error| (&mu;m) &amp; Canonical Feature Tags</h2>
        {svg_err}
      </div>
      <div class="card">
        <h2>3. Coupled CoreXY Motor Current (Iq_meas vs Iq_FF) &amp; Bus Voltage (Vq)</h2>
        {svg_iq}
      </div>
    </div>
  </div>

  <div class="card">
    <h2>4. Complete {n_scen}-Scenario Virtual Bench Pass/Fail Scorecard</h2>
    <table>
      <thead>
        <tr><th>Scenario</th><th>Status</th><th>Measured Telemetry</th></tr>
      </thead>
      <tbody>
        {"".join(scenario_rows)}
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2>2D G-Code Feature Breakdown</h2>
    <table>
      <thead>
        <tr><th>Canonical Feature</th><th style="text-align:right">Moves</th><th style="text-align:right">Time</th><th style="text-align:right">Max Accel</th><th style="text-align:right">Max Contour Err</th></tr>
      </thead>
      <tbody>
        {"".join(feat_rows)}
      </tbody>
    </table>
  </div>

  <footer>Generated by PrintSim Kalico SIL/FIL Virtual Bench &middot; 25 kHz Coupled CoreXY + Kelvin-Voigt Belt + 48 V TMC4671 FOC</footer>
</div>
</body>
</html>
"""
    dest.write_text(doc, encoding="utf-8")
    return dest

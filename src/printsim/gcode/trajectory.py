"""Commanded toolhead motion as a time series: lookahead plan, trapezoid sampling, test moves.

``plan_moves`` is the Klipper-style lookahead that :func:`printsim.gcode.simulator.simulate_gcode`
uses (square-corner-velocity junctions, then a backward and a forward pass), moved here so other
time-domain models can sample the same motion. ``sample_trajectory`` turns a plan into commanded
XY position, velocity and acceleration at a fixed step (strict SI). The scenario helpers build the
standard belt-drive test inputs: a 90 deg corner, a long straight move, Klipper's resonance sweep
and a capped G-code snippet.

NumPy and ``math`` only (Pyodide-safe).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

KLIPPER_DEFAULT_ACCEL_PER_HZ_MM_S2 = 75.0
DEFAULT_CORNER_SPLINE_JERK_TIME_S = 0.002


@dataclass
class CornerBlend:
    """Kalico C^2 symmetric 2-cubic corner-spline blend at vertex i (mm, s, mm/s, mm/s^2)."""

    trim_mm: float
    t_half_s: float
    v_c_mm_s: float
    p_in_mm: np.ndarray   # (2,) XY entry point P_v - trim * u1
    p_mid_mm: np.ndarray  # (2,) XY midpoint
    v_in_mm_s: np.ndarray   # (2,)
    v_mid_mm_s: np.ndarray  # (2,)
    a_peak_mm_s2: np.ndarray  # (2,)
    j1_mm_s3: np.ndarray  # (2,)
    deviation_mm: float


@dataclass
class MovePlan:
    """Per-move lookahead result (mm, mm/s, mm/s^2)."""

    starts_mm: np.ndarray  # (n, 3)
    dirs: np.ndarray  # (n, 3) unit direction (zero for zero-length moves)
    lengths_mm: np.ndarray  # (n,)
    v_targets_mm_s: np.ndarray  # (n,)
    accels_mm_s2: np.ndarray  # (n,)
    junction_v_mm_s: np.ndarray  # (n + 1,) entry speed of move i is junction_v[i]
    corner_angles_deg: np.ndarray  # (n,)
    dwells_s: np.ndarray | None = None  # (n,) time at fixed XYZ, including G4 and E-only moves
    max_jerk_mm_s3: float = 0.0
    corner_spline_tolerance_mm: float = 0.0
    leg_trim_start_mm: np.ndarray | None = None  # (n,) trim removed from start of move i
    leg_trim_end_mm: np.ndarray | None = None    # (n,) trim removed from end of move i
    corner_blends: list[CornerBlend | None] | None = None  # length n; entry i is blend before move i


# ---------------------------------------------------------------------------
# Kalico 7-Segment Finite-Jerk S-Curve Kinematics (strictly consistent units)
# ---------------------------------------------------------------------------


def scurve_ramp_params(v0: float, v1: float, accel: float, max_jerk: float) -> tuple[float, float, float]:
    """Return ``(t_j, t_a, a_eff)`` for a minimum-time S-curve speed transition ``v0 -> v1``."""
    dv = abs(v1 - v0)
    if dv <= 1e-12 or accel <= 1e-12:
        return 0.0, 0.0, 0.0
    if max_jerk <= 0.0:
        return 0.0, dv / accel, accel
    dv_tri = (accel * accel) / max_jerk
    if dv >= dv_tri:
        t_j = accel / max_jerk
        t_a = (dv - dv_tri) / accel
        return t_j, t_a, accel
    t_j = math.sqrt(dv / max_jerk)
    return t_j, 0.0, max_jerk * t_j


def scurve_ramp_dist(v0: float, v1: float, accel: float, max_jerk: float) -> float:
    """Distance covered during a symmetric finite-jerk S-curve transition ``v0 -> v1``."""
    t_j, t_a, _ = scurve_ramp_params(v0, v1, accel, max_jerk)
    return 0.5 * (v0 + v1) * (2.0 * t_j + t_a)


def scurve_max_end_v(v_start: float, accel: float, max_jerk: float, dist: float) -> float:
    """Maximum speed reachable from ``v_start`` over ``dist`` under ``(accel, max_jerk)``."""
    if dist <= 1e-12 or accel <= 1e-12:
        return v_start
    v_trap = math.sqrt(max(v_start * v_start + 2.0 * accel * dist, 0.0))
    if max_jerk <= 0.0:
        return v_trap
    lo, hi = v_start, v_trap
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if scurve_ramp_dist(v_start, mid, accel, max_jerk) <= dist:
            lo = mid
        else:
            hi = mid
    return lo


def scurve_solve_peak_v(
    dist: float,
    v0: float,
    v_cruise: float,
    v1: float,
    accel: float,
    max_jerk: float,
) -> float:
    """Exact peak velocity for a 7-segment S-curve leg over ``dist``."""
    if dist <= 1e-12 or accel <= 1e-12:
        return max(v0, v1)
    if max_jerk <= 0.0:
        v_tri = math.sqrt(max(0.5 * (v0 * v0 + v1 * v1) + accel * dist, 0.0))
        return max(min(v_cruise, v_tri), v0, v1)
    v_hi_min = max(v0, v1)
    if v_cruise <= v_hi_min + 1e-12:
        return v_hi_min
    d_need = scurve_ramp_dist(v0, v_cruise, accel, max_jerk) + scurve_ramp_dist(v_cruise, v1, accel, max_jerk)
    if d_need <= dist + 1e-12:
        return v_cruise
    lo, hi = v_hi_min, v_cruise
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        dm = scurve_ramp_dist(v0, mid, accel, max_jerk) + scurve_ramp_dist(mid, v1, accel, max_jerk)
        if dm <= dist:
            lo = mid
        else:
            hi = mid
    return lo


def scurve_segment_timing(
    dist: float,
    v0: float,
    v_cruise: float,
    v1: float,
    accel: float,
    max_jerk: float,
    minimum_cruise_ratio: float = 0.0,
) -> tuple[float, float, float, float, float, float, float]:
    """Return ``(tj_acc, ta_acc, t_flat, tj_dec, ta_dec, v_peak, total_t)``."""
    if dist <= 1e-12 or accel <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0, 0.0, max(v0, v1), 0.0
    # Reserve the requested distance for cruise, subject to entry/exit speeds.
    ramp_budget = dist * (1.0 - min(0.95, max(0.0, minimum_cruise_ratio)))
    v_pk = scurve_solve_peak_v(ramp_budget, v0, v_cruise, v1, accel, max_jerk)
    tj_acc, ta_acc, _ = scurve_ramp_params(v0, v_pk, accel, max_jerk)
    tj_dec, ta_dec, _ = scurve_ramp_params(v_pk, v1, accel, max_jerk)
    d_acc = 0.5 * (v0 + v_pk) * (2.0 * tj_acc + ta_acc)
    d_dec = 0.5 * (v_pk + v1) * (2.0 * tj_dec + ta_dec)
    t_flat = max(dist - d_acc - d_dec, 0.0) / max(v_pk, 1e-9)
    total_t = 2.0 * tj_acc + ta_acc + t_flat + 2.0 * tj_dec + ta_dec
    return tj_acc, ta_acc, t_flat, tj_dec, ta_dec, v_pk, total_t


def _build_corner_blend(
    vertex_xy_mm: np.ndarray,
    u1_xy: np.ndarray,
    u2_xy: np.ndarray,
    trim_mm: float,
    v_c_mm_s: float,
    sin_half: float,
) -> CornerBlend | None:
    """Construct exact C^2 symmetric 2-cubic corner-spline blend at ``vertex_xy_mm``."""
    if trim_mm <= 1e-9 or v_c_mm_s <= 1e-9:
        return None
    t_half = trim_mm / v_c_mm_s
    p_in = vertex_xy_mm - trim_mm * u1_xy
    v_in = v_c_mm_s * u1_xy
    dv = v_c_mm_s * (u2_xy - u1_xy)
    a_peak = dv / t_half
    j1 = a_peak / t_half
    p_mid = p_in + v_in * t_half + (1.0 / 6.0) * dv * t_half
    v_mid = v_in + 0.5 * dv
    dev = (1.0 / 3.0) * trim_mm * sin_half
    return CornerBlend(
        trim_mm=float(trim_mm),
        t_half_s=float(t_half),
        v_c_mm_s=float(v_c_mm_s),
        p_in_mm=p_in,
        p_mid_mm=p_mid,
        v_in_mm_s=v_in,
        v_mid_mm_s=v_mid,
        a_peak_mm_s2=a_peak,
        j1_mm_s3=j1,
        deviation_mm=float(dev),
    )


def plan_moves(moves: list, kin) -> MovePlan:
    """Klipper/Kalico lookahead over parsed moves (``GCodeMove`` list) for kinematics spec ``kin``.

    Supports stock trapezoidal SCV lookahead (default when ``max_jerk_mm_s3 == 0`` and
    ``corner_spline_tolerance_mm == 0``), Kalico 7-segment finite-jerk S-curve lookahead,
    and Kalico C^2 tolerance-bounded 2-cubic corner-spline blending.
    """
    from printsim.gcode.simulator import _klipper_junction_speed_mm_s

    n = len(moves)
    dirs = np.zeros((n, 3), dtype=float)
    lengths = np.zeros(n, dtype=float)
    v_targets = np.zeros(n, dtype=float)
    accels = np.zeros(n, dtype=float)
    starts = np.zeros((n, 3), dtype=float)
    dwells = np.zeros(n, dtype=float)

    max_jerk = max(0.0, float(getattr(kin, "max_jerk_mm_s3", 0.0) or 0.0))
    spline_tol = max(0.0, float(getattr(kin, "corner_spline_tolerance_mm", 0.0) or 0.0))

    for i, m in enumerate(moves):
        starts[i] = np.array(m.start_mm, dtype=float)
        d_vec = np.array(m.end_mm) - np.array(m.start_mm)
        dist = float(np.linalg.norm(d_vec))
        lengths[i] = dist
        if dist > 1e-6:
            dirs[i] = d_vec / dist
            # Clamp requested feedrate & accel to machine XY and projected Z limits
            v_cap = kin.max_velocity_mm_s
            a_base = m.accel_override_mm_s2 if m.accel_override_mm_s2 else kin.max_accel_mm_s2
            a_cap = kin.max_accel_mm_s2
            abs_dz = abs(float(dirs[i, 2]))
            if abs_dz > 1e-9:
                v_cap = min(v_cap, kin.max_z_velocity_mm_s / abs_dz)
                a_cap = min(a_cap, kin.max_z_accel_mm_s2 / abs_dz)
            v_targets[i] = min(m.feedrate_mm_s, v_cap)
            accels[i] = min(a_base, a_cap)
        else:
            # Zero-length E-only move (retract / unretract) stops XY motion at both ends
            v_targets[i] = 0.0
            accels[i] = kin.max_accel_mm_s2
            dwells[i] = max(0.0, float(getattr(m, "dwell_s", 0.0)))
            if dwells[i] == 0.0 and abs(m.extrude_mm) > 1e-6:
                dwells[i] = abs(m.extrude_mm) / max(m.feedrate_mm_s, 1e-6)

    # Junction speed calculation (and optional C^2 corner-spline trims) between consecutive moves
    scv = kin.square_corner_velocity_mm_s
    junction_v = np.zeros(n + 1, dtype=float)
    corner_angles_deg = np.zeros(n, dtype=float)
    leg_trim_start = np.zeros(n, dtype=float) if spline_tol > 0.0 else None
    leg_trim_end = np.zeros(n, dtype=float) if spline_tol > 0.0 else None
    blend_trims = np.zeros(n, dtype=float)
    blend_sin_half = np.zeros(n, dtype=float)

    for i in range(1, n):
        if lengths[i - 1] <= 1e-6 or lengths[i] <= 1e-6:
            corner_angles_deg[i] = 0.0
            junction_v[i] = 0.0
            continue
        cos_turn = float(np.clip(np.dot(dirs[i - 1], dirs[i]), -1.0, 1.0))
        ang_deg = math.degrees(math.acos(cos_turn))
        corner_angles_deg[i] = ang_deg
        accel_j = min(accels[i - 1], accels[i])
        v_scv = _klipper_junction_speed_mm_s(
            d_prev=dirs[i - 1],
            d_next=dirs[i],
            len_prev=lengths[i - 1],
            len_next=lengths[i],
            v_prev=v_targets[i - 1],
            v_next=v_targets[i],
            accel_j=accel_j,
            scv=scv,
        )
        junction_v[i] = v_scv
        if spline_tol <= 0.0:
            continue
        assert leg_trim_start is not None and leg_trim_end is not None
        # Match Kalico Move.calc_junction, including the default 1 mm/s
        # instantaneous change of extrusion velocity across a width change.
        r1 = moves[i - 1].extrude_mm / lengths[i - 1]
        r2 = moves[i].extrude_mm / lengths[i]
        v_e = 1.0 / abs(r2 - r1) if r2 != r1 else math.inf
        junction_v[i] = min(v_scv, v_e)
        sin_h = math.sqrt(max(0.5 * (1.0 - cos_turn), 0.0))
        if (
            not 1e-4 < sin_h < 0.9961947
            or abs(dirs[i - 1, 2]) > 0.05
            or abs(dirs[i, 2]) > 0.05
            or not (r1 == r2 == 0.0 or (r1 > 0.0 and r2 > 0.0))
        ):
            continue
        prev_leg = lengths[i - 1] - leg_trim_start[i - 1]
        trim_i = min(
            0.45 * min(lengths[i - 1], lengths[i]),
            prev_leg - 0.05 * lengths[i - 1],
            3.0 * spline_tol / sin_h,
        )
        if trim_i < 1e-4:
            continue
        j_corner = max_jerk if max_jerk > 0.0 else accel_j / DEFAULT_CORNER_SPLINE_JERK_TIME_S
        v_a = math.sqrt(accel_j * trim_i / (2.0 * sin_h))
        v_j = (j_corner * trim_i * trim_i / (2.0 * sin_h)) ** (1.0 / 3.0)
        v_reach = scurve_max_end_v(junction_v[i - 1], accels[i - 1], max_jerk, prev_leg - trim_i)
        v_c = min(v_targets[i - 1], v_targets[i], v_e, v_reach, v_a, v_j)
        if v_c <= 1.0:
            continue
        junction_v[i] = v_c
        blend_trims[i] = trim_i
        blend_sin_half[i] = sin_h
        leg_trim_end[i - 1] = trim_i
        leg_trim_start[i] = trim_i

    # Backward + forward lookahead pass using effective straight-leg length & optional finite jerk
    for i in range(n - 1, 0, -1):
        if lengths[i] <= 1e-6:
            junction_v[i] = 0.0
            junction_v[i + 1] = 0.0
            continue
        leg_len = float(lengths[i])
        if leg_trim_start is not None and leg_trim_end is not None:
            leg_len = max(0.0, leg_len - float(leg_trim_start[i]) - float(leg_trim_end[i]))
        if max_jerk > 0.0:
            v_max_entry = scurve_max_end_v(float(junction_v[i + 1]), float(accels[i]), max_jerk, leg_len)
        else:
            v_max_entry = math.sqrt(junction_v[i + 1] ** 2 + 2.0 * accels[i] * leg_len)
        junction_v[i] = min(junction_v[i], v_max_entry)
    for i in range(n):
        if lengths[i] <= 1e-6:
            junction_v[i] = 0.0
            junction_v[i + 1] = 0.0
            continue
        leg_len = float(lengths[i])
        if leg_trim_start is not None and leg_trim_end is not None:
            leg_len = max(0.0, leg_len - float(leg_trim_start[i]) - float(leg_trim_end[i]))
        if max_jerk > 0.0:
            v_max_exit = scurve_max_end_v(float(junction_v[i]), float(accels[i]), max_jerk, leg_len)
        else:
            v_max_exit = math.sqrt(junction_v[i] ** 2 + 2.0 * accels[i] * leg_len)
        junction_v[i + 1] = min(junction_v[i + 1], v_max_exit)

    corner_blends: list[CornerBlend | None] | None = None
    if spline_tol > 0.0:
        corner_blends = [None] * n
        for i in range(1, n):
            if blend_trims[i] > 1e-9 and junction_v[i] > 1e-6:
                corner_blends[i] = _build_corner_blend(
                    starts[i, :2],
                    dirs[i - 1, :2],
                    dirs[i, :2],
                    float(blend_trims[i]),
                    float(junction_v[i]),
                    float(blend_sin_half[i]),
                )
            elif blend_trims[i] > 1e-9:
                # Corner velocity collapsed to 0 -> un-trim so straight legs meet at vertex
                assert leg_trim_start is not None and leg_trim_end is not None
                leg_trim_end[i - 1] = 0.0
                leg_trim_start[i] = 0.0

    return MovePlan(
        starts_mm=starts,
        dirs=dirs,
        lengths_mm=lengths,
        v_targets_mm_s=v_targets,
        accels_mm_s2=accels,
        junction_v_mm_s=junction_v,
        corner_angles_deg=corner_angles_deg,
        dwells_s=dwells,
        max_jerk_mm_s3=max_jerk,
        corner_spline_tolerance_mm=spline_tol,
        leg_trim_start_mm=leg_trim_start,
        leg_trim_end_mm=leg_trim_end,
        corner_blends=corner_blends,
    )


@dataclass
class Trajectory:
    """Commanded XY motion sampled at a fixed step (SI)."""

    t_s: np.ndarray
    pos_m: np.ndarray  # (n, 2)
    vel_m_s: np.ndarray  # (n, 2)
    acc_m_s2: np.ndarray  # (n, 2)
    label: str = ""
    move_end_s: float = 0.0  # end of observed motion, or start of settling for a completed move
    meta: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return float(self.t_s[-1]) if self.t_s.size else 0.0


def _segment_profile(dist: float, v0: float, v_cruise: float, v1: float, accel: float):
    """Exact trapezoid (or triangle) through ``dist`` from ``v0`` to ``v1`` at ``accel`` (SI).

    Returns ``(t_acc, t_flat, t_dec, v_peak)``.
    """
    if dist <= 1e-12 or accel <= 1e-12:
        return 0.0, 0.0, 0.0, v0
    v_tri = math.sqrt(max(0.5 * (v0 * v0 + v1 * v1) + accel * dist, 0.0))
    v_peak = max(min(v_cruise, v_tri), v0, v1)
    t_acc = (v_peak - v0) / accel
    t_dec = (v_peak - v1) / accel
    d_acc = (v_peak * v_peak - v0 * v0) / (2.0 * accel)
    d_dec = (v_peak * v_peak - v1 * v1) / (2.0 * accel)
    t_flat = max(dist - d_acc - d_dec, 0.0) / max(v_peak, 1e-9)
    return t_acc, t_flat, t_dec, v_peak


def _eval_scurve_ramp_vec(
    tl: np.ndarray,
    s0: float,
    v0: float,
    tj: float,
    ta: float,
    a_eff: float,
    j_signed: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a 3-phase symmetric S-curve ramp (jerk-in, const-a, jerk-out) over ``tl``."""
    # Phase 1: [0, tj], a(t) = j*t
    # Phase 2: [tj, tj + ta], a(t) = a_signed
    # Phase 3: [tj + ta, 2*tj + ta], a(t) = a_signed - j*u
    sgn = 1.0 if j_signed >= 0.0 else -1.0
    a_s = sgn * a_eff
    j_s = j_signed
    v1 = v0 + 0.5 * j_s * tj * tj
    s1 = s0 + v0 * tj + (1.0 / 6.0) * j_s * (tj ** 3)
    v2 = v1 + a_s * ta
    s2 = s1 + v1 * ta + 0.5 * a_s * (ta ** 2)

    t1 = np.clip(tl, 0.0, tj)
    t2 = np.clip(tl - tj, 0.0, ta)
    t3 = np.clip(tl - tj - ta, 0.0, tj)

    in1 = tl < tj
    in2 = (~in1) & (tl < tj + ta)

    s = np.where(
        in1,
        s0 + v0 * t1 + (1.0 / 6.0) * j_s * (t1 ** 3),
        np.where(
            in2,
            s1 + v1 * t2 + 0.5 * a_s * (t2 ** 2),
            s2 + v2 * t3 + 0.5 * a_s * (t3 ** 2) - (1.0 / 6.0) * j_s * (t3 ** 3),
        ),
    )
    v = np.where(
        in1,
        v0 + 0.5 * j_s * (t1 ** 2),
        np.where(
            in2,
            v1 + a_s * t2,
            v2 + a_s * t3 - 0.5 * j_s * (t3 ** 2),
        ),
    )
    ac = np.where(
        in1,
        j_s * t1,
        np.where(in2, a_s, a_s - j_s * t3),
    )
    return s, v, ac


def sample_trajectory(
    plan: MovePlan,
    dt_s: float,
    *,
    settle_s: float = 0.1,
    max_duration_s: float | None = None,
    label: str = "gcode",
) -> Trajectory:
    """Sample a lookahead plan as commanded XY ``pos/vel/acc`` every ``dt_s`` (SI).

    Supports stock trapezoids, Kalico 7-segment finite-jerk S-curves (when
    ``plan.max_jerk_mm_s3 > 0``), and Kalico C^2 symmetric 2-cubic corner-spline
    blends (when ``plan.corner_blends`` is populated). ``settle_s`` of standstill
    is appended after a completed path. When a time cap cuts the path short, the
    last sample retains its commanded velocity and there is no settling interval.
    Pure Z and E motion consume time with XY held at its current position.
    """
    max_jerk_si = max(0.0, float(plan.max_jerk_mm_s3)) * 1e-3
    has_blends = plan.corner_blends is not None and any(b is not None for b in plan.corner_blends)

    # Pieces are tagged tuples:
    # ("trap", t0, t_acc, t_flat, t_dec, start_m, d_xy, v0, v_pk, a)
    # ("scurve", t0, tj_a, ta_a, t_flat, tj_d, ta_d, a_a, a_d, start_m, d_xy, v0, v_pk, j_si)
    # ("blend", t0, blend_obj)
    pieces: list[tuple] = []
    t_cursor = 0.0
    end_xy = plan.starts_mm[0, :2] * 1e-3 if len(plan.starts_mm) else np.zeros(2)
    if max_duration_s is not None and max_duration_s <= 0.0:
        raise ValueError("max_duration_s must be positive")
    for i in range(len(plan.lengths_mm)):
        # Emit C^2 corner-spline blend preceding move i if active
        if has_blends and plan.corner_blends is not None:
            blend_i = plan.corner_blends[i]
            if blend_i is not None and blend_i.t_half_s > 1e-12:
                pieces.append(("blend", t_cursor, blend_i))
                t_cursor += 2.0 * blend_i.t_half_s
                end_xy = (blend_i.p_mid_mm + blend_i.v_mid_mm_s * blend_i.t_half_s + 0.5 * blend_i.a_peak_mm_s2 * (blend_i.t_half_s ** 2) - (1.0 / 6.0) * blend_i.j1_mm_s3 * (blend_i.t_half_s ** 3)) * 1e-3
                if max_duration_s is not None and t_cursor > max_duration_s:
                    break

        dist_full = float(plan.lengths_mm[i]) * 1e-3
        d_xy = plan.dirs[i, :2].copy()
        dwell_i = float(plan.dwells_s[i]) if plan.dwells_s is not None else 0.0
        if dwell_i > 1e-9 and dist_full <= 1e-9:
            start_xy = plan.starts_mm[i, :2] * 1e-3
            end_xy = start_xy
            pieces.append(("trap", t_cursor, 0.0, dwell_i, 0.0, start_xy, np.zeros(2), 0.0, 0.0, 1.0))
            t_cursor += dwell_i
            if max_duration_s is not None and t_cursor > max_duration_s:
                break
            continue
        if dist_full <= 1e-9:
            continue

        trim_s = float(plan.leg_trim_start_mm[i]) * 1e-3 if plan.leg_trim_start_mm is not None else 0.0
        trim_e = float(plan.leg_trim_end_mm[i]) * 1e-3 if plan.leg_trim_end_mm is not None else 0.0
        dist = max(0.0, dist_full - trim_s - trim_e)
        start_xy = plan.starts_mm[i, :2] * 1e-3 + d_xy * trim_s
        if dist <= 1e-12:
            end_xy = start_xy
            continue

        a = float(plan.accels_mm_s2[i]) * 1e-3
        v0 = float(plan.junction_v_mm_s[i]) * 1e-3
        v1 = float(plan.junction_v_mm_s[i + 1]) * 1e-3
        vc = float(plan.v_targets_mm_s[i]) * 1e-3
        end_xy = start_xy + d_xy * dist
        if max_jerk_si > 0.0:
            tj_a, ta_a, t_flat, tj_d, ta_d, v_pk, t_seg = scurve_segment_timing(
                dist, v0, vc, v1, a, max_jerk_si
            )
            _, _, a_a = scurve_ramp_params(v0, v_pk, a, max_jerk_si)
            _, _, a_d = scurve_ramp_params(v_pk, v1, a, max_jerk_si)
            pieces.append((
                "scurve", t_cursor, tj_a, ta_a, t_flat, tj_d, ta_d,
                a_a, a_d, start_xy, d_xy, v0, v_pk, max_jerk_si,
            ))
            t_cursor += t_seg
        else:
            t_acc, t_flat, t_dec, v_pk = _segment_profile(dist, v0, vc, v1, a)
            pieces.append(("trap", t_cursor, t_acc, t_flat, t_dec, start_xy, d_xy, v0, v_pk, a))
            t_cursor += t_acc + t_flat + t_dec
        if max_duration_s is not None and t_cursor > max_duration_s:
            break
    truncated = max_duration_s is not None and t_cursor > max_duration_s
    if truncated:
        move_end = float(max_duration_s)
        n = max(int(math.ceil(move_end / dt_s)) + 1, 2)
        # The belt integrator requires uniform samples. Land exactly on the cap.
        t = np.linspace(0.0, move_end, n)
    else:
        move_end = t_cursor
        t_end = move_end + max(settle_s, 0.0)
        n = max(int(math.ceil(t_end / dt_s)) + 1, 2)
        t = np.arange(n) * dt_s
    # Unfilled samples belong to the settling interval after a completed path.
    pos = np.tile(end_xy, (n, 1))
    vel = np.zeros((n, 2))
    acc = np.zeros((n, 2))
    for piece in pieces:
        kind = piece[0]
        if kind == "trap":
            _, t0, t_acc, t_flat, t_dec, start, d_xy, v0, v_pk, a = piece
            t_tot = t_acc + t_flat + t_dec
            mask = (t >= t0) & (t < t0 + t_tot)
            tl = t[mask] - t0
            s_acc = v0 * t_acc + 0.5 * a * t_acc**2
            td = np.clip(tl - t_acc - t_flat, 0.0, None)
            s = np.where(
                tl < t_acc,
                v0 * tl + 0.5 * a * tl**2,
                np.where(tl < t_acc + t_flat, s_acc + v_pk * (tl - t_acc), s_acc + v_pk * t_flat + v_pk * td - 0.5 * a * td**2),
            )
            v = np.where(tl < t_acc, v0 + a * tl, np.where(tl < t_acc + t_flat, v_pk, v_pk - a * td))
            ac = np.where(tl < t_acc, a, np.where(tl < t_acc + t_flat, 0.0, -a))
            pos[mask] = start + np.outer(s, d_xy)
            vel[mask] = np.outer(v, d_xy)
            acc[mask] = np.outer(ac, d_xy)
        elif kind == "scurve":
            _, t0, tj_a, ta_a, t_flat, tj_d, ta_d, a_a, a_d, start, d_xy, v0, v_pk, j_si = piece
            t_acc = 2.0 * tj_a + ta_a
            t_dec = 2.0 * tj_d + ta_d
            t_tot = t_acc + t_flat + t_dec
            mask = (t >= t0) & (t < t0 + t_tot)
            if not np.any(mask):
                continue
            tl = t[mask] - t0
            s_acc = 0.5 * (v0 + v_pk) * t_acc
            s_flat_end = s_acc + v_pk * t_flat

            s = np.empty_like(tl)
            v = np.empty_like(tl)
            ac = np.empty_like(tl)

            m_acc = tl < t_acc
            m_flat = (~m_acc) & (tl < t_acc + t_flat)
            m_dec = ~(m_acc | m_flat)

            if np.any(m_acc):
                sa, va, aa = _eval_scurve_ramp_vec(tl[m_acc], 0.0, v0, tj_a, ta_a, a_a, +j_si)
                s[m_acc], v[m_acc], ac[m_acc] = sa, va, aa
            if np.any(m_flat):
                tf = tl[m_flat] - t_acc
                s[m_flat] = s_acc + v_pk * tf
                v[m_flat] = v_pk
                ac[m_flat] = 0.0
            if np.any(m_dec):
                sd, vd, ad = _eval_scurve_ramp_vec(
                    tl[m_dec] - t_acc - t_flat, s_flat_end, v_pk, tj_d, ta_d, a_d, -j_si
                )
                s[m_dec], v[m_dec], ac[m_dec] = sd, vd, ad

            pos[mask] = start + np.outer(s, d_xy)
            vel[mask] = np.outer(v, d_xy)
            acc[mask] = np.outer(ac, d_xy)
        elif kind == "blend":
            _, t0, b = piece
            th = b.t_half_s
            t_tot = 2.0 * th
            mask = (t >= t0) & (t < t0 + t_tot)
            if not np.any(mask):
                continue
            tl = t[mask] - t0
            p_in = b.p_in_mm * 1e-3
            p_mid = b.p_mid_mm * 1e-3
            v_in = b.v_in_mm_s * 1e-3
            v_mid = b.v_mid_mm_s * 1e-3
            a_pk = b.a_peak_mm_s2 * 1e-3
            j1 = b.j1_mm_s3 * 1e-3

            m1 = tl < th
            m2 = ~m1
            p_out = np.empty((int(np.sum(mask)), 2), dtype=float)
            v_out = np.empty_like(p_out)
            a_out = np.empty_like(p_out)
            if np.any(m1):
                u = tl[m1]
                p_out[m1] = p_in + np.outer(u, v_in) + (1.0 / 6.0) * np.outer(u ** 3, j1)
                v_out[m1] = v_in + 0.5 * np.outer(u ** 2, j1)
                a_out[m1] = np.outer(u, j1)
            if np.any(m2):
                u = tl[m2] - th
                p_out[m2] = (
                    p_mid
                    + np.outer(u, v_mid)
                    + 0.5 * np.outer(u ** 2, a_pk)
                    - (1.0 / 6.0) * np.outer(u ** 3, j1)
                )
                v_out[m2] = v_mid + np.outer(u, a_pk) - 0.5 * np.outer(u ** 2, j1)
                a_out[m2] = a_pk - np.outer(u, j1)
            pos[mask] = p_out
            vel[mask] = v_out
            acc[mask] = a_out
    return Trajectory(
        t,
        pos,
        vel,
        acc,
        label=label,
        move_end_s=move_end,
        meta={
            "truncated": truncated,
            "max_jerk_mm_s3": float(plan.max_jerk_mm_s3),
            "corner_spline_tolerance_mm": float(plan.corner_spline_tolerance_mm),
        },
    )


def _moves_from_points(points_mm: list[tuple[float, float]], feedrate_mm_s: float, accel_mm_s2: float | None):
    from printsim.gcode.parser import GCodeMove

    out = []
    for i in range(len(points_mm) - 1):
        p0, p1 = points_mm[i], points_mm[i + 1]
        out.append(
            GCodeMove(
                index=i,
                start_mm=(float(p0[0]), float(p0[1]), 0.0),
                end_mm=(float(p1[0]), float(p1[1]), 0.0),
                feedrate_mm_s=float(feedrate_mm_s),
                extrude_mm=0.0,
                is_extrusion=False,
                layer_index=0,
                accel_override_mm_s2=accel_mm_s2,
            )
        )
    return out


def corner_trajectory(
    kin,
    start_mm: tuple[float, float],
    *,
    leg_mm: float = 40.0,
    speed_mm_s: float | None = None,
    accel_mm_s2: float | None = None,
    dt_s: float = 5e-5,
    settle_s: float = 0.12,
) -> Trajectory:
    """``leg_mm`` +X then ``leg_mm`` +Y with Klipper's square-corner junction (ballbar benchmark A)."""
    v = float(speed_mm_s if speed_mm_s is not None else min(kin.max_velocity_mm_s, 300.0))
    x0, y0 = start_mm
    pts = [(x0, y0), (x0 + leg_mm, y0), (x0 + leg_mm, y0 + leg_mm)]
    plan = plan_moves(_moves_from_points(pts, v, accel_mm_s2), kin)
    traj = sample_trajectory(plan, dt_s, settle_s=settle_s, label="corner")
    traj.meta = {"leg_mm": leg_mm, "speed_mm_s": v, "accel_mm_s2": float(accel_mm_s2 or kin.max_accel_mm_s2)}
    return traj


def line_trajectory(
    kin,
    start_mm: tuple[float, float],
    *,
    length_mm: float = 150.0,
    axis: str = "x",
    speed_mm_s: float | None = None,
    accel_mm_s2: float | None = None,
    dt_s: float = 5e-5,
    settle_s: float = 0.12,
) -> Trajectory:
    """One long straight move along ``axis`` (belt runs through the pulleys, spans change length)."""
    v = float(speed_mm_s if speed_mm_s is not None else kin.max_velocity_mm_s)
    x0, y0 = start_mm
    end = (x0 + length_mm, y0) if axis.lower() == "x" else (x0, y0 + length_mm)
    plan = plan_moves(_moves_from_points([(x0, y0), end], v, accel_mm_s2), kin)
    traj = sample_trajectory(plan, dt_s, settle_s=settle_s, label=f"line_{axis.lower()}")
    traj.meta = {"length_mm": length_mm, "axis": axis.lower(), "speed_mm_s": v, "accel_mm_s2": float(accel_mm_s2 or kin.max_accel_mm_s2)}
    return traj


def shaker_trajectory(
    start_mm: tuple[float, float],
    *,
    axis: str = "x",
    f_start_hz: float = 10.0,
    f_end_hz: float = 130.0,
    sweep_rate_hz_per_s: float = 10.0,
    accel_per_hz_mm_s2: float = KLIPPER_DEFAULT_ACCEL_PER_HZ_MM_S2,
    dt_s: float = 5e-5,
    settle_s: float = 0.1,
) -> Trajectory:
    """Klipper resonance sweep as a chirp: ``a = accel_per_hz * f`` with a raised-cosine ramp-in.

    Same command as :func:`printsim.fea.belt_nonlinear.simulate_swept_sine_time_domain`
    (position amplitude ``accel_per_hz / (4 pi^2 f)``).
    """
    f0 = float(f_start_hz)
    rate = float(sweep_rate_hz_per_s)
    t_sweep = max((float(f_end_hz) - f0) / max(rate, 1e-9), 0.0)
    n = int(math.ceil((t_sweep + settle_s) / dt_s)) + 1
    t = np.arange(n) * dt_s
    a_per_hz = float(accel_per_hz_mm_s2) * 1e-3
    t_ramp = min(0.08, 0.25 * max(t_sweep, 1e-3))
    ts = np.minimum(t, t_sweep)
    f_inst = f0 + rate * ts
    phi = 2.0 * math.pi * (f0 * ts + 0.5 * rate * ts * ts)
    amp = a_per_hz / (4.0 * math.pi**2 * f_inst)
    u_in = np.clip(t / t_ramp, 0.0, 1.0)
    u_out = np.clip((t_sweep - t) / t_ramp, 0.0, 1.0)
    # Raised-cosine ramp in (as the reference sweep) and out, so the command stops smoothly.
    env = 0.25 * (1.0 - np.cos(math.pi * u_in)) * (1.0 - np.cos(math.pi * u_out))
    x = env * amp * np.sin(phi)
    v = np.gradient(x, dt_s)
    a = np.gradient(v, dt_s)
    pos = np.zeros((n, 2))
    vel = np.zeros((n, 2))
    acc = np.zeros((n, 2))
    k = 0 if axis.lower() == "x" else 1
    pos[:] = np.array(start_mm, dtype=float) * 1e-3
    pos[:, k] += x
    vel[:, k] = v
    acc[:, k] = a
    return Trajectory(
        t, pos, vel, acc, label=f"shaker_{axis.lower()}", move_end_s=t_sweep,
        meta={"axis": axis.lower(), "f_start_hz": f0, "f_end_hz": float(f_end_hz), "sweep_rate_hz_per_s": rate},
    )


def gcode_trajectory(
    gcode_text: str,
    kin,
    *,
    max_duration_s: float = 1.5,
    dt_s: float = 5e-5,
    settle_s: float = 0.1,
) -> Trajectory:
    """The first ``max_duration_s`` of commanded XY motion of a G-code snippet."""
    from printsim.gcode.parser import parse_gcode

    moves = parse_gcode(gcode_text)
    if not moves:
        raise ValueError("no moves in the G-code snippet")
    plan = plan_moves(moves, kin)
    traj = sample_trajectory(plan, dt_s, settle_s=settle_s, max_duration_s=max_duration_s, label="gcode")
    traj.meta.update({"moves": len(moves), "max_duration_s": max_duration_s})
    return traj


def apply_input_shaper(
    traj: Trajectory,
    shaper_name: str,
    shaper_freq_hz: float,
    damping_ratio: float = 0.1,
    ei_defs: str = "closed_form",
) -> Trajectory:
    """Shape the commanded motion with a Klipper input shaper (``fea/klipper_shaper.py``).

    ``ei_defs`` is the EI / 2HUMP_EI / 3HUMP_EI definition the firmware builds
    (``resolve_shaper_ei_defs``); the other shapers ignore it.
    """
    from printsim.fea.klipper_shaper import apply_shaper_to_trajectory, get_shaper_pulses

    shaper = get_shaper_pulses(shaper_name, shaper_freq_hz, damping_ratio, ei_defs=ei_defs)
    pos = apply_shaper_to_trajectory(traj.t_s, traj.pos_m, shaper)
    vel = np.gradient(pos, traj.t_s, axis=0)
    acc = np.gradient(vel, traj.t_s, axis=0)
    meta = dict(traj.meta)
    meta.update({"shaper": shaper_name, "shaper_freq_hz": float(shaper_freq_hz), "shaper_ei_defs": ei_defs})
    return Trajectory(traj.t_s, pos, vel, acc, label=traj.label, move_end_s=traj.move_end_s, meta=meta)

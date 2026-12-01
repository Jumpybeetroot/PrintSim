"""Time-domain CoreXY belt drive simulator: per-span tension, span flapping and nozzle error (SI).

Each belt is followed along its exact path (:mod:`printsim.geometry.belt_path`): straight spans
between pulleys, wraps round the pulleys, clamps on the toolhead. The model integrates, in time,
the toolhead carriage (X), the gantry (Y), every motor rotor and every idler, plus the sideways
flapping of each free span, driven by a commanded motion (a G-code move, a 90 deg corner, a long
line, Klipper's resonance sweep).

Stretch, per span
    Stretch waves run at ``sqrt(EA / mu)`` (about 1.9 km/s in 6 mm GT2), so below the first axial
    mode (~0.6-1 kHz for printer belts) a span stretches evenly. Each span therefore carries one
    tension. The belt material in a span changes only where belt crosses a pulley: a reference
    point fixed to each pulley's non-rotating frame sees the belt pass at the pulley's surface
    speed ``r * dphi/dt``. With ``Lambda_s(q)`` the path length between the reference points
    (``belt_path.chain_span_path_lengths_m``) and ``m_s = m0 + r_up phi_up - r_dn phi_dn`` the
    unstretched belt in the span, the stretch is ``delta = Lambda_s + dL_flap - m_s``. Tension
    follows ``delta = m_s * integral(dT / EA(T)) + c_ser * T`` with the shared Costello ``EA(T)``
    (``components.belt_tangent_ea_fn``) and a series compliance ``c_ser`` (wrap transitions, idler
    shafts and bearings, tooth mesh, sag). ``c_ser`` is set per branch so that the branch has
    exactly today's stiffness (``compute_drive_stiffness_details_n_per_m``,
    ``branch_k_by_id_n_m``) at the operating pretension, and shared among the branch's spans by
    their pulley contacts. Belts only pull: ``T >= 0``.

Flapping, per span (Galerkin, sine shapes)
    ``w(x, t) = sum_m q_m sin(m pi x / l)``: the axially moving string with bending
    (Wickert & Mote 1990; Beikmann, Perkins & Ulsoy 1996),
    ``q_m'' + (4 v / l) G q' + (2 v' / l) G q + omega_m^2 q = f_m``,
    ``omega_m^2 = (T / mu - v^2)(m pi / l)^2 + (EI / mu)(m pi / l)^4``, with
    ``G_mn = 2 m n / (m^2 - n^2)`` for ``m + n`` odd. ``v`` is the belt speed through the span
    (the mean of the speeds at its two ends relative to them). Span ends carried sideways by the
    toolhead or gantry drive the shapes through ``f_m = -(2 / (m pi)) (a_0 + (-1)^(m+1) a_l)``.
    The bowed belt uses ``dL = (pi^2 / 4 l) sum m^2 q_m^2`` more length, which feeds back into the
    span's stretch. Shapes above ``flap_cutoff_hz`` are left out. Span length changes are taken
    as slow (the shapes follow the current length), a first-order approximation at belt speeds
    far below the wave speed.

Moving parts
    Carriage X (toolhead, ``x_moving_mass_kg``) and gantry Y (``y_moving_mass_kg``) with rail
    friction (``axis_guideway_friction_n``) as smoothed Coulomb friction; each motor rotor
    (``rotor_inertia_kg_m2``) on its magnetic spring to the commanded angle
    (``k_motor_axis_n_m``) with the Acarnley / Leenhouts stepper damping
    (``stepper_em_damping_at_rpm``); each idler as a spinning disc whose inertia comes from its
    size (ASSUMED until real idlers are weighed) with a small bearing drag (ASSUMED). Half of each
    span's belt mass moves with each end. The frame is rigid.

Motor commands come from the belt geometry at the commanded position (the belt each motor must
feed so the stretch does not change), so they are exact for the routing; on an ideal layout they
reduce to ``A = (X + Y) / r``, ``B = (X - Y) / r`` (up to the routing's sign convention).

Lumped mode merges each branch (clamp to motor) into one spring with no idlers and no flapping:
today's treatment, for side-by-side comparison.

Integration: fixed-step RK4 at a step set from the fastest retained motion. NumPy only at import
time; nothing here is dispatched to the browser build.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from printsim.geometry.belt_path import (
    BODY_GANTRY,
    BODY_TOOLHEAD,
    CoreXYBeltLayout,
    chain_reference_angles,
    chain_span_path_lengths_m,
    corexy_belt_layout,
    evaluate_chain,
)

if TYPE_CHECKING:  # pragma: no cover
    from printsim.geometry.builder import AssemblyModel
    from printsim.gcode.trajectory import Trajectory

# ASSUMED (no source): GT2 idler as a spinning ring of aluminium pulley body and steel bearing
# outer races, 5 mm bore. Gives 3-5 g and ~9e-8 kg m^2 for a 20T idler.
ASSUMED_IDLER_DENSITY_KG_M3 = 4000.0
ASSUMED_IDLER_BORE_RADIUS_M = 0.0025
# ASSUMED: running friction torque of a sealed 5 mm idler bearing pair (~0.2 N mm).
ASSUMED_IDLER_FRICTION_TORQUE_NM = 2.0e-4
_FRICTION_V_EPS_M_S = 1.0e-3
_FRICTION_W_EPS_RAD_S = 1.0


@dataclass
class BeltSimOptions:
    """Switches and resolution of the belt drive simulation."""

    flapping: bool = True
    lumped: bool = False
    max_flap_modes: int = 8
    flap_cutoff_hz: float = 1500.0
    dt_s: float | None = None
    n_frames: int = 240
    n_record: int = 2000
    pretension_n: float | None = None
    linear_ea: bool = False
    damping: bool = True
    rail_friction: bool = True
    idler_inertia_scale: float = 1.0
    idler_friction: bool = True
    lock_motors: bool = False
    transverse_seed_m: float = 0.0
    initial_carriage_offset_m: tuple[float, float] = (0.0, 0.0)
    geometry_step_s: float = 1.0e-3


# ---------------------------------------------------------------------------
# Span flapping matrices (shared by the time integration and the eigen-analysis)
# ---------------------------------------------------------------------------


def gyroscopic_matrix(n_modes: int) -> np.ndarray:
    """``G_mn = integral(phi_m phi_n')`` for sine shapes: ``2mn / (m^2 - n^2)`` when m + n is odd."""
    g = np.zeros((n_modes, n_modes))
    for m in range(1, n_modes + 1):
        for n in range(1, n_modes + 1):
            if (m + n) % 2 == 1:
                g[m - 1, n - 1] = 2.0 * m * n / (m * m - n * n)
    return g


def span_flap_frequencies_hz(
    tension_n: float,
    linear_mass_kg_m: float,
    span_m: float,
    ei_nm2: float = 0.0,
    belt_speed_m_s: float = 0.0,
    n_modes: int = 8,
) -> np.ndarray:
    """Flapping frequencies of one span from the same Galerkin model the simulator integrates.

    Solves ``q'' + (4 v / l) G q' + Omega^2 q = 0`` as a first-order eigenproblem. At ``v = 0`` the
    result is ``(n / 2l) sqrt(T / mu) sqrt(1 + (EI / T)(n pi / l)^2)``.
    """
    mm = np.arange(1, n_modes + 1, dtype=float)
    k_wave = mm * math.pi / span_m
    om2 = (tension_n / linear_mass_kg_m - belt_speed_m_s**2) * k_wave**2 + (
        ei_nm2 / linear_mass_kg_m
    ) * k_wave**4
    a = np.zeros((2 * n_modes, 2 * n_modes))
    a[:n_modes, n_modes:] = np.eye(n_modes)
    a[n_modes:, :n_modes] = -np.diag(om2)
    a[n_modes:, n_modes:] = -(4.0 * belt_speed_m_s / span_m) * gyroscopic_matrix(n_modes)
    lam = np.linalg.eigvals(a)
    f = np.sort(np.abs(lam.imag[lam.imag > 0.0])) / (2.0 * math.pi)
    return f


# ---------------------------------------------------------------------------
# Tension law: delta = m * g(T) + c * T,  g(T) = integral_0^T dT' / EA(T')
# ---------------------------------------------------------------------------


class _TensionLaw:
    def __init__(self, ea_fn, t_ref_n: float, linear: bool) -> None:
        self.linear = bool(linear)
        self.ea0 = float(ea_fn(t_ref_n))
        t_max = max(40.0 * t_ref_n, 2000.0)
        tg = np.concatenate([[0.0], np.geomspace(1e-3, t_max, 600)])
        if self.linear:
            inv = np.full_like(tg, 1.0 / self.ea0)
        else:
            inv = np.array([1.0 / ea_fn(float(t)) for t in tg])
        g = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(tg))])
        self.tg = tg
        self.inv_ea = inv
        self.g = g

    def g_of(self, t: np.ndarray | float) -> np.ndarray:
        if self.linear:
            return np.asarray(t) / self.ea0
        return np.interp(t, self.tg, self.g)

    def solve(self, delta: np.ndarray, m: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Tension of each span for stretch ``delta`` (m), unstretched length ``m`` (m), ``c`` (m/N)."""
        if self.linear:
            return np.maximum(delta, 0.0) / (m / self.ea0 + c)
        t = np.maximum(delta, 0.0) / (m / self.ea0 + c)
        for _ in range(4):
            f = m * np.interp(t, self.tg, self.g) + c * t - delta
            fp = m * np.interp(t, self.tg, self.inv_ea) + c
            t = np.maximum(t - f / fp, 0.0)
        return np.where(delta > 0.0, t, 0.0)

    def energy(self, delta: np.ndarray, m: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Strain energy ``integral_0^delta T d(delta)`` (linear law only; used by tests)."""
        k = 1.0 / (m / self.ea0 + c)
        d = np.maximum(delta, 0.0)
        return 0.5 * k * d * d


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class _SpanDef:
    chain_idx: int
    branch_id: str
    label: str
    members: list[int]  # spans of the chain geometry it is made of (one, or a whole branch)
    up_pulley: int  # chain pulley index at its upstream end
    dn_pulley: int


@dataclass
class BeltDriveModel:
    """Everything the integrator needs, built once from the assembly (SI)."""

    layout: CoreXYBeltLayout
    options: BeltSimOptions
    span_labels: list[str]
    span_branch: list[str]
    span_chain: list[str]
    span_defs: list[_SpanDef]
    rot_ids: list[str]
    rot_is_drive: np.ndarray
    rot_radius: np.ndarray
    rot_inertia: np.ndarray
    rot_k_theta: np.ndarray
    rot_b_theta: np.ndarray
    rot_drag_nm: np.ndarray
    rot_back_tension: np.ndarray
    drive_rot_idx: np.ndarray  # rot index of each drive
    drive_spec: list[dict]  # how each drive's command is formed
    b_mat: np.ndarray  # (S, R) material flux incidence: m = m0 + B phi
    c_mat: np.ndarray  # (S, R) belt speed: v = C dphi
    m0: np.ndarray
    c_ser: np.ndarray
    c_damp: np.ndarray
    k_lin: np.ndarray
    law: _TensionLaw
    t0_n: float
    mu_kg_m: float
    ei_nm2: float
    zeta_flap: float
    n_modes: int
    mode_mask: np.ndarray  # (S, K)
    mass_matrix: np.ndarray  # (2, 2)
    mass_inv: np.ndarray
    rail_friction_n: np.ndarray  # (2,)
    hold_force_n: np.ndarray  # (2,)
    up_body_x: np.ndarray  # (S,) 1 where the span's upstream end moves with X
    up_body_y: np.ndarray
    dn_body_x: np.ndarray
    dn_body_y: np.ndarray
    ref_bed_xy_m: tuple[float, float]
    meta: dict = field(default_factory=dict)

    @property
    def n_spans(self) -> int:
        return len(self.span_labels)

    @property
    def n_rot(self) -> int:
        return len(self.rot_ids)

    def static_axis_stiffness_n_m(self, j_geo: np.ndarray, axis: str) -> float:
        """Carriage stiffness along ``axis`` with motors locked and idlers free (linear, at T0).

        Within one branch the free idlers equalise tension, so its spans act in series; branches
        act in parallel through their geometric lever ``dLambda / dq``.
        """
        a = 0 if axis.lower() == "x" else 1
        total = 0.0
        by_branch: dict[tuple[int, str], list[int]] = {}
        for s, d in enumerate(self.span_defs):
            by_branch.setdefault((d.chain_idx, d.branch_id), []).append(s)
        for spans in by_branch.values():
            c_b = float(np.sum(1.0 / self.k_lin[spans]))
            lever = float(np.sum(j_geo[spans, a]))
            total += lever * lever / c_b
        return total


def _bed_origin_m(spec) -> tuple[float, float]:
    from printsim.geometry.builder import corexy_frame_centerlines_m

    w, d, _ = corexy_frame_centerlines_m(spec)
    bx, by, _ = [float(v) * 1e-3 for v in spec.kinematics.build_volume_mm]
    return 0.5 * (w - bx), 0.5 * (d - by)


def _idler_inertia_kg_m2(radius_m: float, width_m: float) -> float:
    r_o = max(radius_m, ASSUMED_IDLER_BORE_RADIUS_M + 1e-3)
    r_i = ASSUMED_IDLER_BORE_RADIUS_M
    return 0.5 * ASSUMED_IDLER_DENSITY_KG_M3 * math.pi * width_m * (r_o**4 - r_i**4)


def build_belt_drive_model(assembly: AssemblyModel, options: BeltSimOptions | None = None) -> BeltDriveModel:
    """Assemble spans, pulleys, motors, masses and laws for ``assembly`` (CoreXY)."""
    from printsim.fea.components import (
        belt_flexural_rigidity_nm2,
        belt_tangent_ea_fn,
        operating_belt,
    )
    from printsim.fea.mechatronics import stepper_em_damping_at_rpm
    from printsim.fea.modal import _foc_motor_stiffness_multiplier
    from printsim.fea.modal_damping import axis_guideway_friction_n, belt_damping_breakdown
    from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m
    from printsim.schema.overrides import resolve_belt

    opt = options or BeltSimOptions()
    spec = assembly.spec
    if spec.architecture != "corexy":
        raise ValueError("the belt drive simulator covers CoreXY machines only")
    layout = corexy_belt_layout(assembly)
    belt = operating_belt(spec)
    belt_cfg = resolve_belt(spec)
    t_ch = float(spec.frame.chamber_temp_c)
    t0 = float(opt.pretension_n if opt.pretension_n is not None else belt.pretension_n)
    mu = max(float(belt_cfg["linear_mass_kg_m"]), 1e-4)
    ei = float(belt_flexural_rigidity_nm2(belt, chamber_temp_c=t_ch))
    ea_fn = belt_tangent_ea_fn(belt, float(belt_cfg["stiffness_ea_n"]), t_ch)
    law = _TensionLaw(ea_fn, t0, linear=opt.linear_ea)
    ea0 = law.ea0

    details = compute_drive_stiffness_details_n_per_m(assembly, "X")
    k_branch = dict(details.get("branch_k_by_id_n_m") or {})
    zeta_belt = float(belt_damping_breakdown(belt, details, chamber_temp_c=t_ch).damping_ratio)
    zeta_flap = max(0.025, 0.75 * zeta_belt)

    r_p = float(belt.pitch_radius_m)
    is_awd = spec.gantry.drive_mode == "awd"
    motor_factor = 4.0 if is_awd else 2.0
    k_theta = (
        float(details["k_motor_axis_n_m"]) / motor_factor * r_p * r_p
    ) * _foc_motor_stiffness_multiplier(assembly)
    kin = spec.kinematics
    max_rpm = (kin.max_velocity_mm_s * 1e-3 * 1.4142) / (2.0 * math.pi * r_p) * 60.0
    rpm_op = max(120.0, 0.35 * max_rpm)
    b_theta, _, _ = stepper_em_damping_at_rpm(kin.xy_stepper, rpm_op, k_theta)
    j_rotor = max(float(kin.xy_stepper.rotor_inertia_kg_m2), 1e-9)
    idler_w = (float(belt.hardware_width_mm) + 1.5) * 1e-3

    # --- geometry at the reference position -----------------------------------------------
    geo0 = [evaluate_chain(ch) for ch in layout.chains]
    refs = [chain_reference_angles(ch, g) for ch, g in zip(layout.chains, geo0)]
    lam0_chain = [chain_span_path_lengths_m(ch, g, r) for ch, g, r in zip(layout.chains, geo0, refs)]

    # --- spans (full: one per geometric span; lumped: one per branch) -------------------------
    span_defs: list[_SpanDef] = []
    for ci, ch in enumerate(layout.chains):
        ids = ch.span_branch_ids
        if opt.lumped:
            groups: list[list[int]] = []
            for s in range(ch.n_spans):
                if groups and ids[groups[-1][-1]] == ids[s]:
                    groups[-1].append(s)
                else:
                    groups.append([s])
        else:
            groups = [[s] for s in range(ch.n_spans)]
        for grp in groups:
            up, dn = grp[0], grp[-1] + 1
            lbl = f"{ch.chain_id}: {ch.pulleys[up].id} → {ch.pulleys[dn].id}"
            span_defs.append(_SpanDef(ci, ids[grp[0]], lbl, grp, up, dn))

    # --- rotating parts --------------------------------------------------------------------
    rot_key: dict[tuple[int, int], int] = {}
    rot_ids: list[str] = []
    rot_is_drive: list[bool] = []
    rot_r: list[float] = []
    rot_j: list[float] = []
    rot_k: list[float] = []
    rot_b: list[float] = []
    rot_drag: list[float] = []
    rot_back: list[float] = []
    for d in span_defs:
        ch = layout.chains[d.chain_idx]
        for pi in (d.up_pulley, d.dn_pulley):
            p = ch.pulleys[pi]
            if p.radius_m <= 0.0 or (d.chain_idx, pi) in rot_key:
                continue
            rot_key[(d.chain_idx, pi)] = len(rot_ids)
            rot_ids.append(f"{ch.chain_id}:{p.id}")
            is_drive = p.role == "drive"
            rot_is_drive.append(is_drive)
            rot_r.append(p.radius_m)
            rot_j.append(j_rotor if is_drive else opt.idler_inertia_scale * _idler_inertia_kg_m2(p.radius_m, idler_w))
            rot_k.append(k_theta if is_drive else 0.0)
            rot_b.append(float(b_theta) if (is_drive and opt.damping) else 0.0)
            rot_drag.append(ASSUMED_IDLER_FRICTION_TORQUE_NM if (not is_drive and opt.idler_friction) else 0.0)
            terminal = ch.terminal_drive and pi == len(ch.pulleys) - 1
            rot_back.append(t0 if terminal else 0.0)
    n_s, n_r = len(span_defs), len(rot_ids)
    a_up = np.zeros((n_s, n_r))
    a_dn = np.zeros((n_s, n_r))
    for s, d in enumerate(span_defs):
        ku = rot_key.get((d.chain_idx, d.up_pulley))
        kd = rot_key.get((d.chain_idx, d.dn_pulley))
        if ku is not None:
            a_up[s, ku] = rot_r[ku]
        if kd is not None:
            a_dn[s, kd] = rot_r[kd]
    b_mat = a_up - a_dn
    c_mat = 0.5 * (a_up + a_dn)

    # --- unstretched lengths and series compliance per branch ---------------------------------
    lam0 = np.array([float(np.sum(lam0_chain[d.chain_idx][d.members])) for d in span_defs])
    contacts = np.array(
        [
            sum(1 for pi in (d.up_pulley, d.dn_pulley) if layout.chains[d.chain_idx].pulleys[pi].radius_m > 0.0)
            for d in span_defs
        ],
        dtype=float,
    )
    c_ser = np.zeros(n_s)
    for bid in sorted({(d.chain_idx, d.branch_id) for d in span_defs}):
        idx = [s for s, d in enumerate(span_defs) if (d.chain_idx, d.branch_id) == bid]
        kb = float(k_branch.get(bid[1], 0.0))
        cord = float(np.sum(lam0[idx])) / ea0
        c_b = max(1.0 / kb - cord, 0.0) if kb > 0.0 else 0.0
        w = contacts[idx] / max(float(np.sum(contacts[idx])), 1e-12)
        c_ser[idx] = c_b * w
    m0 = (lam0 - c_ser * t0) / (1.0 + law.g_of(t0))
    k_lin = 1.0 / (m0 / ea0 + c_ser)

    # --- rotating inertia with half the adjacent belt mass -----------------------------------
    rot_j_eff = np.array(rot_j, dtype=float)
    for s in range(n_s):
        for ri in np.nonzero(a_up[s] + a_dn[s])[0]:
            rot_j_eff[ri] += 0.5 * mu * m0[s] * rot_r[ri] ** 2

    # --- carriage ---------------------------------------------------------------------------
    j0 = _span_jacobian(layout, span_defs, refs, 0.0, 0.0)
    mass = np.diag([float(assembly.x_moving_mass_kg), float(assembly.y_moving_mass_kg)])
    up_bx = np.zeros(n_s)
    up_by = np.zeros(n_s)
    dn_bx = np.zeros(n_s)
    dn_by = np.zeros(n_s)
    for s, d in enumerate(span_defs):
        ch = layout.chains[d.chain_idx]
        for pi, bx_arr, by_arr in ((d.up_pulley, up_bx, up_by), (d.dn_pulley, dn_bx, dn_by)):
            body = ch.pulleys[pi].body
            bx_arr[s] = 1.0 if body == BODY_TOOLHEAD else 0.0
            by_arr[s] = 1.0 if body in (BODY_TOOLHEAD, BODY_GANTRY) else 0.0
            if ch.pulleys[pi].radius_m <= 0.0:  # clamp end: half the span's belt rides with it
                mass += 0.5 * mu * m0[s] * np.outer(j0[s], j0[s])
    fr = np.zeros(2)
    if opt.rail_friction:
        fr[0] = float(axis_guideway_friction_n(assembly, "X")[0])
        fr[1] = float(axis_guideway_friction_n(assembly, "Y")[0])
    hold = np.sum(t0 * j0, axis=0)  # cancels the net pretension pull so the run starts at rest

    # --- damping: Kelvin-Voigt at the axis drive frequency -------------------------------------
    k_ax = sum(k_lin[s] * j0[s, 0] ** 2 for s in range(n_s))
    w_ref = math.sqrt(max(k_ax, 1.0) / max(mass[0, 0], 1e-3))
    c_damp = (2.0 * zeta_belt * k_lin / w_ref) if opt.damping else np.zeros(n_s)

    # --- flapping shapes -----------------------------------------------------------------------
    n_modes = max(int(opt.max_flap_modes), 1)
    mask = np.zeros((n_s, n_modes), dtype=bool)
    ell0 = np.array([float(np.sum(geo0[d.chain_idx].span_length_m[d.members])) for d in span_defs])
    if opt.flapping and not opt.lumped:
        for s in range(n_s):
            f = span_flap_frequencies_hz(t0, mu, max(ell0[s], 1e-4), ei, 0.0, n_modes)
            mask[s, : int(np.sum(f <= opt.flap_cutoff_hz))] = True

    # --- motor command definition ---------------------------------------------------------------
    drive_rot_idx = np.array([i for i, isd in enumerate(rot_is_drive) if isd], dtype=int)
    drive_spec: list[dict] = []
    for ri in drive_rot_idx:
        ups = [s for s in range(n_s) if a_dn[s, ri] > 0.0]
        dns = [s for s in range(n_s) if a_up[s, ri] > 0.0]
        ci = span_defs[(ups or dns)[0]].chain_idx
        # Spans of the same chain upstream / downstream of this drive
        up_all = [s for s, d in enumerate(span_defs) if d.chain_idx == ci and d.dn_pulley <= span_defs[ups[0]].dn_pulley] if ups else []
        dn_all = [s for s, d in enumerate(span_defs) if d.chain_idx == ci and d.up_pulley >= span_defs[dns[0]].up_pulley] if dns else []
        drive_spec.append({"rot": int(ri), "up": up_all, "dn": dn_all, "r": rot_r[ri]})

    orig = _bed_origin_m(spec)
    ref_bed = (layout.ref_toolhead_xy_m[0] - orig[0], layout.ref_toolhead_xy_m[1] - orig[1])
    return BeltDriveModel(
        layout=layout,
        options=opt,
        span_labels=[d.label for d in span_defs],
        span_branch=[d.branch_id for d in span_defs],
        span_chain=[layout.chains[d.chain_idx].chain_id for d in span_defs],
        span_defs=span_defs,
        rot_ids=rot_ids,
        rot_is_drive=np.array(rot_is_drive, dtype=bool),
        rot_radius=np.array(rot_r, dtype=float),
        rot_inertia=rot_j_eff,
        rot_k_theta=np.array(rot_k, dtype=float),
        rot_b_theta=np.array(rot_b, dtype=float),
        rot_drag_nm=np.array(rot_drag, dtype=float),
        rot_back_tension=np.array(rot_back, dtype=float),
        drive_rot_idx=drive_rot_idx,
        drive_spec=drive_spec,
        b_mat=b_mat,
        c_mat=c_mat,
        m0=m0,
        c_ser=c_ser,
        c_damp=c_damp,
        k_lin=k_lin,
        law=law,
        t0_n=t0,
        mu_kg_m=mu,
        ei_nm2=ei,
        zeta_flap=zeta_flap if opt.damping else 0.0,
        n_modes=n_modes,
        mode_mask=mask,
        mass_matrix=mass,
        mass_inv=np.linalg.inv(mass),
        rail_friction_n=fr,
        hold_force_n=hold,
        up_body_x=up_bx,
        up_body_y=up_by,
        dn_body_x=dn_bx,
        dn_body_y=dn_by,
        ref_bed_xy_m=ref_bed,
        meta={
            "ea0_n": ea0,
            "zeta_belt": zeta_belt,
            "k_theta_nm_rad": k_theta,
            "b_theta_nms_rad": float(b_theta),
            "rpm_op": rpm_op,
            "branch_k_n_m": k_branch,
            "k_belt_subsystem_n_m": float(details["k_belt_subsystem_n_m"]),
            "j0": j0,
            "lam0": lam0,
            "ell0": ell0,
        },
    )


def _span_geometry(layout, span_defs, refs, dx, dy):
    """``Lambda`` (path length), straight length and unit normal of every model span at an offset."""
    geos = [evaluate_chain(ch, dx, dy) for ch in layout.chains]
    lam = [chain_span_path_lengths_m(ch, g, r) for ch, g, r in zip(layout.chains, geos, refs)]
    n_s = len(span_defs)
    out_lam = np.zeros(n_s)
    out_ell = np.zeros(n_s)
    out_nrm = np.zeros((n_s, 2))
    out_a = np.zeros((n_s, 2))
    out_b = np.zeros((n_s, 2))
    for s, d in enumerate(span_defs):
        g = geos[d.chain_idx]
        out_lam[s] = float(np.sum(lam[d.chain_idx][d.members]))
        m = d.members[0]
        out_ell[s] = float(np.sum(g.span_length_m[d.members]))
        u = g.span_dir[m]
        out_nrm[s] = (-u[1], u[0])
        out_a[s] = g.span_start_m[m]
        out_b[s] = g.span_end_m[d.members[-1]]
    return out_lam, out_ell, out_nrm, out_a, out_b


def _span_jacobian(layout, span_defs, refs, dx, dy, h=1e-4):
    jac = np.zeros((len(span_defs), 2))
    for k, (ex, ey) in enumerate(((h, 0.0), (0.0, h))):
        lp = _span_geometry(layout, span_defs, refs, dx + ex, dy + ey)[0]
        lm = _span_geometry(layout, span_defs, refs, dx - ex, dy - ey)[0]
        jac[:, k] = (lp - lm) / (2.0 * h)
    return jac


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class BeltDriveSimResult:
    """Time series, animation frames and summary of one run (SI arrays; ``to_dict`` in mm/N/Hz)."""

    mode: str  # "full" | "lumped"
    scenario: str
    t_s: np.ndarray
    cmd_xy_m: np.ndarray
    xy_m: np.ndarray
    tension_n: np.ndarray  # (n, S)
    flap_mid_m: np.ndarray  # (n, S)
    motor_angle_rad: np.ndarray  # (n, D)
    frame_t_s: np.ndarray
    frame_xy_m: np.ndarray
    frame_offset_m: np.ndarray  # toolhead offset from the geometry's reference position
    frame_span_start_m: np.ndarray  # (F, S, 2)
    frame_span_end_m: np.ndarray
    frame_modes_m: np.ndarray  # (F, S, K)
    frame_tension_n: np.ndarray  # (F, S)
    span_labels: list[str]
    span_branch: list[str]
    span_chain: list[str]
    span_length_m: np.ndarray
    span_mode_count: np.ndarray
    span_z_m: np.ndarray
    pretension_n: float
    move_end_s: float
    dt_s: float
    n_steps: int
    runtime_s: float
    meta: dict = field(default_factory=dict)

    @property
    def error_m(self) -> np.ndarray:
        return self.xy_m - self.cmd_xy_m

    def summary(self, mu_kg_m: float, ei_nm2: float) -> dict:
        err = np.linalg.norm(self.error_m, axis=1)
        during = self.t_s <= self.move_end_s
        after = self.t_s > self.move_end_s
        spans = []
        dt_rec = float(self.t_s[1] - self.t_s[0]) if self.t_s.size > 1 else 1.0
        for s, lbl in enumerate(self.span_labels):
            tn = self.tension_n[:, s]
            w = self.flap_mid_m[:, s]
            # Ringing frequency: after the move when the span rings freely, else the whole record.
            f_peak = None
            seg = w[after] if int(np.sum(after)) >= 64 else w
            if self.span_mode_count[s] > 0 and np.max(np.abs(seg)) > 1e-12 and seg.size > 16:
                wd = (seg - np.mean(seg)) * np.hanning(seg.size)
                n_fft = 8 * seg.size
                spec = np.abs(np.fft.rfft(wd, n=n_fft))
                freqs = np.fft.rfftfreq(n_fft, dt_rec)
                spec[freqs < 5.0] = 0.0
                f_peak = float(freqs[int(np.argmax(spec))])
            ell = float(self.span_length_m[s])
            f1 = (
                float(span_flap_frequencies_hz(self.pretension_n, mu_kg_m, ell, ei_nm2, 0.0, 1)[0])
                if ell > 1e-4
                else None
            )
            spans.append(
                {
                    "label": lbl,
                    "chain": self.span_chain[s],
                    "branch": self.span_branch[s],
                    "length_mm": round(ell * 1e3, 2),
                    "tension_min_n": round(float(np.min(tn)), 3),
                    "tension_max_n": round(float(np.max(tn)), 3),
                    "tension_mean_n": round(float(np.mean(tn)), 3),
                    "slack_pct": round(100.0 * float(np.mean(tn <= 1e-9)), 2),
                    "flap_shapes": int(self.span_mode_count[s]),
                    "flap_peak_um": round(float(np.max(np.abs(w))) * 1e6, 3),
                    "flap_main_freq_hz": None if f_peak is None else round(f_peak, 1),
                    "flap_f1_at_rest_hz": None if f1 is None else round(f1, 1),
                }
            )
        return {
            "mode": self.mode,
            "nozzle_error_peak_um": round(float(np.max(err)) * 1e6, 3),
            "nozzle_error_peak_during_move_um": round(float(np.max(err[during])) * 1e6, 3) if during.any() else 0.0,
            "ringing_peak_after_move_um": round(float(np.max(err[after])) * 1e6, 3) if after.any() else 0.0,
            "ringing_rms_after_move_um": round(float(np.sqrt(np.mean(err[after] ** 2))) * 1e6, 3) if after.any() else 0.0,
            "min_span_tension_n": round(float(np.min(self.tension_n)), 3),
            "max_span_tension_n": round(float(np.max(self.tension_n)), 3),
            "any_slack": bool(np.any(self.tension_n <= 1e-9)),
            "spans": spans,
        }


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


def _estimate_dt(model: BeltDriveModel) -> float:
    """Step from the fastest retained motion: 0.5 / omega_max (RK4 is stable to 2.8)."""
    w2 = []
    t_hi = 1.5 * model.t0_n
    for s in range(model.n_spans):
        k = int(np.sum(model.mode_mask[s]))
        if k:
            ell = model.meta["ell0"][s]
            km = k * math.pi / ell
            w2.append((t_hi / model.mu_kg_m) * km * km + (model.ei_nm2 / model.mu_kg_m) * km**4)
    k_rot = (model.b_mat.T**2) @ model.k_lin + model.rot_k_theta
    w2 += list(k_rot / np.maximum(model.rot_inertia, 1e-12))
    k_q = np.einsum("s,si,sj->ij", model.k_lin, model.meta["j0"], model.meta["j0"])
    w2 += list(np.linalg.eigvalsh(model.mass_inv @ k_q).real)
    w_max = math.sqrt(max(max(w2), 1.0))
    return float(min(5e-5, max(2e-6, 0.5 / w_max)))


def simulate_belt_drive(
    assembly: AssemblyModel,
    trajectory: Trajectory,
    options: BeltSimOptions | None = None,
    model: BeltDriveModel | None = None,
) -> BeltDriveSimResult:
    """Integrate the belt drive through ``trajectory`` (bed coordinates, SI)."""
    t_start = time.perf_counter()
    opt = options or (model.options if model is not None else BeltSimOptions())
    mdl = model if model is not None else build_belt_drive_model(assembly, opt)
    lay = mdl.layout
    refs = [chain_reference_angles(ch, evaluate_chain(ch)) for ch in lay.chains]
    n_s, n_r, kmax = mdl.n_spans, mdl.n_rot, mdl.n_modes

    # Commanded motion in layout offsets
    ref = np.array(mdl.ref_bed_xy_m)
    t_tr = trajectory.t_s
    qc_tr = trajectory.pos_m - ref
    vc_tr = trajectory.vel_m_s
    dt_tr = float(t_tr[1] - t_tr[0])
    t_end = float(t_tr[-1])

    # Geometry along the commanded path (linearised between samples)
    n_g = max(int(math.ceil(t_end / opt.geometry_step_s)) + 1, 2)
    t_g = np.linspace(0.0, t_end, n_g)
    qc_g = np.column_stack([np.interp(t_g, t_tr, qc_tr[:, 0]), np.interp(t_g, t_tr, qc_tr[:, 1])])
    lam_g = np.zeros((n_g, n_s))
    ell_g = np.zeros((n_g, n_s))
    nrm_g = np.zeros((n_g, n_s, 2))
    jac_g = np.zeros((n_g, n_s, 2))
    for k in range(n_g):
        lam_g[k], ell_g[k], nrm_g[k], _, _ = _span_geometry(lay, mdl.span_defs, refs, qc_g[k, 0], qc_g[k, 1])
        jac_g[k] = _span_jacobian(lay, mdl.span_defs, refs, qc_g[k, 0], qc_g[k, 1])

    # Belt material that keeps every span at pretension moves by dLambda / (1 + g(T0)).
    lam_ref = np.asarray(mdl.meta["lam0"], dtype=float)
    feed = 1.0 / (1.0 + float(mdl.law.g_of(mdl.t0_n)))

    # Motor commands (absolute, from the reference position): the belt each motor must feed so
    # that its side of the chain keeps its stretch. Klipper's A = X + Y, B = X - Y on an ideal layout.
    n_d = len(mdl.drive_spec)
    phi_g = np.zeros((n_g, n_d))
    dphi_g = np.zeros((n_g, n_d, 2))
    for i, dsp in enumerate(mdl.drive_spec):
        r = dsp["r"]
        up_s, dn_s = dsp["up"], dsp["dn"]
        up = (lam_g[:, up_s].sum(axis=1) - lam_ref[up_s].sum()) * feed if up_s else np.zeros(n_g)
        dn = (lam_g[:, dn_s].sum(axis=1) - lam_ref[dn_s].sum()) * feed if dn_s else np.zeros(n_g)
        jup = jac_g[:, up_s].sum(axis=1) * feed if up_s else np.zeros((n_g, 2))
        jdn = jac_g[:, dn_s].sum(axis=1) * feed if dn_s else np.zeros((n_g, 2))
        if up_s and dn_s:
            phi_g[:, i] = (dn - up) / (2.0 * r)
            dphi_g[:, i] = (jdn - jup) / (2.0 * r)
        else:
            phi_g[:, i] = -up / r
            dphi_g[:, i] = -jup / r

    # Starting pulley angles: every span at pretension at the start position (B phi = dm).
    phi0 = np.linalg.lstsq(mdl.b_mat, (lam_g[0] - lam_ref) * feed, rcond=None)[0] if n_r else np.zeros(0)
    if n_d:
        phi0[mdl.drive_rot_idx] = phi_g[0]
    # Net pretension pull at the start position, held so the run starts at rest.
    hold_start = mdl.t0_n * np.sum(jac_g[0], axis=0)

    rot_drive = mdl.drive_rot_idx
    dt = float(opt.dt_s) if opt.dt_s else _estimate_dt(mdl)
    n_steps = max(int(math.ceil(t_end / dt)), 1)
    dt = t_end / n_steps

    mm = np.arange(1, kmax + 1, dtype=float)
    gmat = gyroscopic_matrix(kmax)
    sgn = np.where(mm % 2 == 1, 1.0, -1.0)  # (-1)^(m+1)
    c_a = -2.0 / (mm * math.pi)
    c_b = -2.0 * sgn / (mm * math.pi)
    sin_mid = np.sin(mm * math.pi / 2.0)
    mask = mdl.mode_mask.astype(float)
    mu, ei = mdl.mu_kg_m, mdl.ei_nm2
    zeta_w = mdl.zeta_flap
    m0, c_ser, c_damp = mdl.m0, mdl.c_ser, mdl.c_damp
    bmat, cmat = mdl.b_mat, mdl.c_mat
    j_rot = mdl.rot_inertia
    k_th, b_th = mdl.rot_k_theta, mdl.rot_b_theta
    drag = mdl.rot_drag_nm
    back_t = mdl.rot_back_tension
    rot_r = mdl.rot_radius
    minv = mdl.mass_inv
    fr = mdl.rail_friction_n
    hold = hold_start
    upx, upy, dnx, dny = mdl.up_body_x, mdl.up_body_y, mdl.dn_body_x, mdl.dn_body_y
    lock = bool(opt.lock_motors)
    inv_dtg = (n_g - 1) / max(t_end, 1e-12)
    inv_dtr = 1.0 / dt_tr
    n_tr = len(t_tr)

    def _interp_g(t: float):
        x = min(max(t * inv_dtg, 0.0), n_g - 1.000001)
        k = int(x)
        w = x - k
        return k, w

    def _cmd(t: float):
        x = min(max(t * inv_dtr, 0.0), n_tr - 1.000001)
        k = int(x)
        w = x - k
        qc = qc_tr[k] * (1.0 - w) + qc_tr[k + 1] * w
        vc = vc_tr[k] * (1.0 - w) + vc_tr[k + 1] * w
        return qc, vc

    def _state_forces(t, q, qd, phi, phid, wq, wd):
        k, w = _interp_g(t)
        lam = lam_g[k] * (1.0 - w) + lam_g[k + 1] * w
        jac = jac_g[k] * (1.0 - w) + jac_g[k + 1] * w
        ell = ell_g[k] * (1.0 - w) + ell_g[k + 1] * w
        nrm = nrm_g[k] * (1.0 - w) + nrm_g[k + 1] * w
        qcg = qc_g[k] * (1.0 - w) + qc_g[k + 1] * w
        kk = (mm[None, :] * math.pi) / ell[:, None]
        dl_w = (math.pi**2 / (4.0 * ell)) * np.sum((mm[None, :] ** 2) * wq * wq, axis=1)
        dl_w_dot = (math.pi**2 / (2.0 * ell)) * np.sum((mm[None, :] ** 2) * wq * wd, axis=1)
        m_s = m0 + bmat @ phi
        delta = lam + jac @ (q - qcg) + dl_w - m_s
        ddot = jac @ qd + dl_w_dot - bmat @ phid
        tens = mdl.law.solve(delta, m_s, c_ser) + c_damp * ddot
        tens = np.where(delta > 0.0, np.maximum(tens, 0.0), 0.0)
        return tens, jac, ell, nrm, kk

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        q, qd = y[0:2], y[2:4]
        phi, phid = y[4 : 4 + n_r], y[4 + n_r : 4 + 2 * n_r]
        o = 4 + 2 * n_r
        wq = y[o : o + n_s * kmax].reshape(n_s, kmax)
        wd = y[o + n_s * kmax :].reshape(n_s, kmax)
        tens, jac, ell, nrm, kk = _state_forces(t, q, qd, phi, phid, wq, wd)
        f_q = -(tens @ jac) + hold
        if fr[0] > 0.0 or fr[1] > 0.0:
            f_q = f_q - fr * np.tanh(qd / _FRICTION_V_EPS_M_S)
        qdd = minv @ f_q
        torque = bmat.T @ tens + rot_r * back_t - drag * np.tanh(phid / _FRICTION_W_EPS_RAD_S)
        if rot_drive.size:
            k_, w_ = _interp_g(t)
            qc, vc = _cmd(t)
            qcg = qc_g[k_] * (1.0 - w_) + qc_g[k_ + 1] * w_
            dph = dphi_g[k_] * (1.0 - w_) + dphi_g[k_ + 1] * w_
            ph_c = phi_g[k_] * (1.0 - w_) + phi_g[k_ + 1] * w_ + dph @ (qc - qcg)
            phd_c = dph @ vc
            torque[rot_drive] += k_th[rot_drive] * (ph_c - phi[rot_drive]) + b_th[rot_drive] * (
                phd_c - phid[rot_drive]
            )
        phidd = torque / j_rot
        if lock and rot_drive.size:
            phidd[rot_drive] = 0.0
        if kmax and mask.any():
            v = cmat @ phid
            vdot = cmat @ phidd
            om2 = np.maximum(tens / mu - v * v, 0.0)[:, None] * kk * kk + (ei / mu) * kk**4
            om = np.sqrt(om2)
            a0 = nrm[:, 0] * qdd[0] * upx + nrm[:, 1] * qdd[1] * upy
            al = nrm[:, 0] * qdd[0] * dnx + nrm[:, 1] * qdd[1] * dny
            wdd = (
                -om2 * wq
                - 2.0 * zeta_w * om * wd
                - (4.0 * v / ell)[:, None] * (wd @ gmat.T)
                - (2.0 * vdot / ell)[:, None] * (wq @ gmat.T)
                + a0[:, None] * c_a[None, :]
                + al[:, None] * c_b[None, :]
            ) * mask
        else:
            wdd = np.zeros((n_s, kmax))
        return np.concatenate([qd, qdd, phid, phidd, wd.ravel(), wdd.ravel()])

    # Initial state: at rest on the command, pretension everywhere
    qc0, _ = _cmd(0.0)
    y = np.zeros(4 + 2 * n_r + 2 * n_s * kmax)
    y[0:2] = qc0 + np.asarray(opt.initial_carriage_offset_m, dtype=float)
    y[4 : 4 + n_r] = phi0
    if opt.transverse_seed_m and mask.any():
        o = 4 + 2 * n_r
        seed = np.zeros((n_s, kmax))
        seed[:, 0] = float(opt.transverse_seed_m) * mask[:, 0]
        y[o : o + n_s * kmax] = seed.ravel()

    # Uniform strides, so the recorded series have one fixed time step (needed by the FFTs).
    rec_stride = max(1, int(math.ceil(n_steps / max(int(opt.n_record) - 1, 1))))
    fr_stride = max(1, int(math.ceil(n_steps / max(int(opt.n_frames) - 1, 1))))
    rec_set = set(range(0, n_steps + 1, rec_stride))
    fr_steps = set(range(0, n_steps + 1, fr_stride))

    rec_t, rec_qc, rec_q, rec_t_n, rec_w, rec_phi = [], [], [], [], [], []
    fr_t, fr_q, fr_modes, fr_tn = [], [], [], []

    def _record(step: int, t: float, yv: np.ndarray) -> None:
        q, qd = yv[0:2], yv[2:4]
        phi, phid = yv[4 : 4 + n_r], yv[4 + n_r : 4 + 2 * n_r]
        o = 4 + 2 * n_r
        wq = yv[o : o + n_s * kmax].reshape(n_s, kmax)
        wd = yv[o + n_s * kmax :].reshape(n_s, kmax)
        tens = _state_forces(t, q, qd, phi, phid, wq, wd)[0]
        qc, _ = _cmd(t)
        if step in rec_set:
            rec_t.append(t)
            rec_qc.append(qc + ref)
            rec_q.append(q + ref)
            rec_t_n.append(tens)
            rec_w.append(wq @ sin_mid)
            rec_phi.append(phi[rot_drive] if n_d else np.zeros(0))
        if step in fr_steps:
            fr_t.append(t)
            fr_q.append(q.copy())
            fr_modes.append(wq.copy())
            fr_tn.append(tens)

    t = 0.0
    _record(0, t, y)
    h = dt
    for step in range(1, n_steps + 1):
        k1 = rhs(t, y)
        k2 = rhs(t + 0.5 * h, y + 0.5 * h * k1)
        k3 = rhs(t + 0.5 * h, y + 0.5 * h * k2)
        k4 = rhs(t + h, y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t = step * h
        if not np.all(np.isfinite(y)):
            raise FloatingPointError(f"belt drive integration diverged at t = {t:.4f} s")
        if step in rec_set or step in fr_steps:
            _record(step, t, y)

    # Frame geometry at the simulated positions
    f_start = np.zeros((len(fr_t), n_s, 2))
    f_end = np.zeros((len(fr_t), n_s, 2))
    for i, q in enumerate(fr_q):
        _, _, _, a, b = _span_geometry(lay, mdl.span_defs, refs, float(q[0]), float(q[1]))
        f_start[i], f_end[i] = a, b
    span_z = np.array([lay.chains[d.chain_idx].z_m for d in mdl.span_defs])
    return BeltDriveSimResult(
        mode="lumped" if opt.lumped else "full",
        scenario=trajectory.label,
        t_s=np.array(rec_t),
        cmd_xy_m=np.array(rec_qc),
        xy_m=np.array(rec_q),
        tension_n=np.array(rec_t_n),
        flap_mid_m=np.array(rec_w),
        motor_angle_rad=np.array(rec_phi),
        frame_t_s=np.array(fr_t),
        frame_xy_m=np.array(fr_q) + ref,
        frame_offset_m=np.array(fr_q),
        frame_span_start_m=f_start,
        frame_span_end_m=f_end,
        frame_modes_m=np.array(fr_modes),
        frame_tension_n=np.array(fr_tn),
        span_labels=list(mdl.span_labels),
        span_branch=list(mdl.span_branch),
        span_chain=list(mdl.span_chain),
        span_length_m=np.asarray(mdl.meta["ell0"], dtype=float),
        span_mode_count=mdl.mode_mask.sum(axis=1).astype(int),
        span_z_m=span_z,
        pretension_n=mdl.t0_n,
        move_end_s=float(trajectory.move_end_s),
        dt_s=dt,
        n_steps=n_steps,
        runtime_s=time.perf_counter() - t_start,
        meta={"trajectory": dict(trajectory.meta)},
    )


# ---------------------------------------------------------------------------
# Scenarios and JSON output (CLI, API, MCP)
# ---------------------------------------------------------------------------

BELT_SIM_SCENARIOS = ("corner", "line", "shaker", "gcode")


def _r(a: np.ndarray, nd: int) -> list:
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def result_series_dict(res: BeltDriveSimResult) -> dict:
    """Decimated time series in display units (ms, mm, um, N)."""
    return {
        "t_ms": _r(res.t_s * 1e3, 3),
        "cmd_xy_mm": _r(res.cmd_xy_m * 1e3, 4),
        "xy_mm": _r(res.xy_m * 1e3, 4),
        "error_xy_um": _r(res.error_m * 1e6, 3),
        "tension_n": _r(res.tension_n.T, 3),
        "flap_mid_um": _r(res.flap_mid_m.T * 1e6, 3),
    }


def result_frames_dict(res: BeltDriveSimResult) -> dict:
    """Animation frames: toolhead offset, span ends, flap shape amplitudes and tension (mm, um, N)."""
    return {
        "t_ms": _r(res.frame_t_s * 1e3, 3),
        "offset_mm": _r(res.frame_offset_m * 1e3, 4),
        "span_start_mm": _r(res.frame_span_start_m * 1e3, 3),
        "span_end_mm": _r(res.frame_span_end_m * 1e3, 3),
        "modes_um": _r(res.frame_modes_m * 1e6, 3),
        "tension_n": _r(res.frame_tension_n, 3),
    }


def run_belt_scenario(
    spec,
    scenario: str = "corner",
    *,
    axis: str = "x",
    gcode_text: str | None = None,
    speed_mm_s: float | None = None,
    accel_mm_s2: float | None = None,
    leg_mm: float = 40.0,
    line_mm: float = 150.0,
    shaker_f_end_hz: float = 130.0,
    shaper: str | None = None,
    shaper_freq_hz: float | None = None,
    compare_lumped: bool = True,
    include_series: bool = True,
    include_frames: bool = True,
    options: BeltSimOptions | None = None,
    toolhead_rel_pos: tuple[float, float, float] | None = None,
) -> dict:
    """Build the assembly, run one scenario with the full belt (and lumped), return a JSON dict.

    The assembly sits at ``toolhead_rel_pos`` (fractions of travel; default the bed centre, as
    the Studio's own default); ``corner`` and ``line`` are centred on it so the animation offsets
    stay small. ``gcode`` uses the snippet's own coordinates.
    """
    from printsim.gcode.trajectory import (
        apply_input_shaper,
        corner_trajectory,
        gcode_trajectory,
        line_trajectory,
        shaker_trajectory,
    )
    from printsim.geometry import build_assembly
    from printsim.geometry.belt_path import belt_paths_to_dict, loop_length_variation_mm

    if scenario not in BELT_SIM_SCENARIOS:
        raise ValueError(f"scenario must be one of {BELT_SIM_SCENARIOS}")
    if spec.architecture != "corexy":
        raise ValueError("the belt drive simulator covers CoreXY machines only")
    opt = options or BeltSimOptions()
    asm = (
        build_assembly(spec, toolhead_rel_pos=tuple(float(v) for v in toolhead_rel_pos))  # type: ignore[arg-type]
        if toolhead_rel_pos is not None
        else build_assembly(spec)
    )
    kin = spec.kinematics
    bx, by, _ = [float(v) for v in kin.build_volume_mm]
    rel = asm.toolhead_rel_pos
    cx, cy = rel[0] * bx, rel[1] * by
    if scenario == "corner":
        traj = corner_trajectory(
            kin, (cx - 0.5 * leg_mm, cy - 0.5 * leg_mm), leg_mm=leg_mm,
            speed_mm_s=speed_mm_s, accel_mm_s2=accel_mm_s2,
        )
    elif scenario == "line":
        half = 0.5 * line_mm
        start = (cx - half, cy) if axis.lower() == "x" else (cx, cy - half)
        traj = line_trajectory(
            kin, start, length_mm=line_mm, axis=axis, speed_mm_s=speed_mm_s, accel_mm_s2=accel_mm_s2,
        )
    elif scenario == "shaker":
        traj = shaker_trajectory((cx, cy), axis=axis, f_end_hz=shaker_f_end_hz)
    else:
        if not gcode_text:
            raise ValueError("the gcode scenario needs G-code text")
        traj = gcode_trajectory(gcode_text, kin)
    if shaper:
        if not shaper_freq_hz:
            raise ValueError("an input shaper needs its frequency (shaper_freq_hz)")
        from printsim.fea.klipper_shaper import resolve_shaper_ei_defs

        ei_defs = resolve_shaper_ei_defs(kin.shaper_ei_defs, kin.shaper_firmware)
        traj = apply_input_shaper(traj, shaper, float(shaper_freq_hz), ei_defs=ei_defs)

    model_full = build_belt_drive_model(asm, opt)
    full = simulate_belt_drive(asm, traj, opt, model=model_full)
    out: dict = {
        "scenario": scenario,
        "trajectory": {
            "label": traj.label,
            "duration_ms": round(traj.duration_s * 1e3, 2),
            "move_end_ms": round(traj.move_end_s * 1e3, 2),
            **dict(traj.meta),
        },
        "belt": {
            "pretension_n": round(model_full.t0_n, 3),
            "linear_mass_g_m": round(model_full.mu_kg_m * 1e3, 3),
            "ea_at_pretension_n": round(model_full.law.ea0, 1),
            "bending_stiffness_nm2": model_full.ei_nm2,
            "damping_ratio": round(float(model_full.meta["zeta_belt"]), 4),
        },
        "motor": {
            "stiffness_nm_rad": round(float(model_full.meta["k_theta_nm_rad"]), 4),
            "damping_nms_rad": float(model_full.meta["b_theta_nms_rad"]),
        },
        "layout": belt_paths_to_dict(model_full.layout),
        "loop_length_across_bed_mm": loop_length_variation_mm(asm, model_full.layout),
        "spans": [
            {
                "label": model_full.span_labels[s],
                "chain": model_full.span_chain[s],
                "branch": model_full.span_branch[s],
                "length_mm": round(float(model_full.meta["ell0"][s]) * 1e3, 2),
                "z_mm": round(float(full.span_z_m[s]) * 1e3, 3),
                "flap_shapes": int(full.span_mode_count[s]),
            }
            for s in range(model_full.n_spans)
        ],
        "full": full.summary(model_full.mu_kg_m, model_full.ei_nm2),
        "runtime_s": {"full": round(full.runtime_s, 3)},
        "dt_us": round(full.dt_s * 1e6, 3),
    }
    if include_series:
        out["full_series"] = result_series_dict(full)
    if include_frames:
        out["frames"] = result_frames_dict(full)
    if compare_lumped:
        opt_l = BeltSimOptions(**{**opt.__dict__, "lumped": True, "flapping": False})
        model_l = build_belt_drive_model(asm, opt_l)
        lump = simulate_belt_drive(asm, traj, opt_l, model=model_l)
        out["lumped"] = lump.summary(model_l.mu_kg_m, model_l.ei_nm2)
        out["runtime_s"]["lumped"] = round(lump.runtime_s, 3)
        if include_series:
            out["lumped_series"] = {
                "t_ms": _r(lump.t_s * 1e3, 3),
                "error_xy_um": _r(lump.error_m * 1e6, 3),
            }
        out["comparison"] = {
            "nozzle_error_peak_delta_um": round(
                out["full"]["nozzle_error_peak_um"] - out["lumped"]["nozzle_error_peak_um"], 3
            ),
            "ringing_rms_delta_um": round(
                out["full"]["ringing_rms_after_move_um"] - out["lumped"]["ringing_rms_after_move_um"], 3
            ),
        }
    return out

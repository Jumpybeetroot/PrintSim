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
    (open-loop torque = k_theta sin(p error) / p, linear gain for a servo) with the Acarnley / Leenhouts damping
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
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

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
    from printsim.kinematics.solvers import StepperVoltageLimit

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
    pretension_n: float | None = None  # operating tension, after any thermal rise
    linear_ea: bool = False
    damping: bool = True
    rail_friction: bool = True
    idler_inertia_scale: float = 1.0
    idler_friction: bool = True
    lock_motors: bool = False
    transverse_seed_m: float = 0.0
    initial_carriage_offset_m: tuple[float, float] = (0.0, 0.0)
    geometry_step_s: float = 1.0e-3
    fast_preview: bool = False
    enable_yaw: bool = False  # Opt-in 3rd gantry DOF (beam yaw theta_z) for racking & skew
    initial_yaw_rad: float = 0.0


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
    if belt_speed_m_s == 0.0:
        return np.sort(np.sqrt(np.maximum(om2, 0.0))) / (2.0 * math.pi)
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
        self.inv_ea0 = 1.0 / self.ea0
        t_max = max(40.0 * t_ref_n, 2000.0)
        tg = np.concatenate([[0.0], np.geomspace(1e-3, t_max, 600)])
        if self.linear:
            inv = np.full_like(tg, self.inv_ea0)
        else:
            inv = np.array([1.0 / ea_fn(float(t)) for t in tg])
        g = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(tg))])
        self.tg = tg
        self.inv_ea = inv
        self.g = g

    def g_of(self, t: np.ndarray | float) -> np.ndarray:
        if self.linear:
            return np.asarray(t) * self.inv_ea0
        return np.interp(t, self.tg, self.g)

    def solve(
        self,
        delta: np.ndarray,
        m: np.ndarray,
        c: np.ndarray,
        t_guess: np.ndarray | None = None,
    ) -> np.ndarray:
        """Tension of each span for stretch ``delta`` (m), unstretched length ``m`` (m), ``c`` (m/N)."""
        min_r = np.minimum.reduce
        if self.linear:
            t = delta / (m * self.inv_ea0 + c)
            np.maximum(t, 0.0, out=t)
            return t
        tg = self.tg
        g = self.g
        inv_ea = self.inv_ea
        any_slack = min_r(delta) <= 0.0
        if t_guess is None:
            t = np.maximum(delta, 0.0) / (m * self.inv_ea0 + c) if any_slack else delta / (m * self.inv_ea0 + c)
            for _ in range(4):
                f = m * np.interp(t, tg, g) + c * t - delta
                fp = m * np.interp(t, tg, inv_ea) + c
                step_t = f / fp
                t -= step_t
                np.maximum(t, 0.0, out=t)
                if float(np.dot(step_t, step_t)) <= 1e-8:
                    break
            return np.where(delta > 0.0, t, 0.0) if any_slack else t

        if any_slack or min_r(t_guess) <= 0.0:
            t = np.where(delta > 0.0, np.where(t_guess > 0.0, t_guess, delta / (m * self.inv_ea0 + c)), 0.0)
        else:
            t = t_guess.copy()
        f = m * np.interp(t, tg, g) + c * t - delta
        fp = m * np.interp(t, tg, inv_ea) + c
        step_t = f / fp
        t -= step_t
        np.maximum(t, 0.0, out=t)
        if float(np.dot(step_t, step_t)) > 2.5e-3 or any_slack:
            for _ in range(3):
                f = m * np.interp(t, tg, g) + c * t - delta
                fp = m * np.interp(t, tg, inv_ea) + c
                step_t = f / fp
                t -= step_t
                np.maximum(t, 0.0, out=t)
                if float(np.dot(step_t, step_t)) <= 1e-8:
                    break
        return np.where(delta > 0.0, t, 0.0) if any_slack else t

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
    magnetic_pole_pairs: float = 0.0  # zero selects the closed-loop servo spring
    voltage_limit: StepperVoltageLimit | None = None
    servo_peak_torque_nm: float | None = None  # closed-loop FOC/stepper peak torque ceiling (N*m)
    # Opt-in beam-yaw (gantry racking) model parameters (populated when options.enable_yaw=True)
    yaw_enabled: bool = False
    yaw_inertia_kg_m2: float = 0.0  # bare gantry I_g about beam center (excl. m_th * d^2)
    yaw_toolhead_mass_kg: float = 0.0  # m_th contributing eccentric inertia m_th * d(x)
    yaw_beam_center_x_m: float = 0.0  # beam center offset in layout reference coordinates (dx_c)
    yaw_k_mech_nm_rad: float = 0.0  # series carriage + structural beam yaw stiffness
    yaw_c_mech_nms_rad: float = 0.0  # mechanical yaw viscous damping (0 when damping=False)
    yaw_span_j_theta: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    yaw_hold_torque_nm: float = 0.0  # cancels symmetric-pretension geometry offset at theta=0
    span_t0_n: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))

    def drive_restoring_torque_nm(
        self, angle_error_rad: float | np.ndarray, command_rad_s: float | np.ndarray = 0.0,
        rotor_rad_s: float | np.ndarray = 0.0,
    ) -> np.ndarray:
        """Magnetic or voltage/current-limited servo restoring torque at this load angle and speeds."""
        spring = self.rot_k_theta[self.drive_rot_idx]
        p = self.magnetic_pole_pairs
        if not p:
            raw = spring * angle_error_rad
            if self.servo_peak_torque_nm is None:
                return raw
            cap = float(self.servo_peak_torque_nm)
            if self.voltage_limit is not None:
                abs_w = np.abs(rotor_rad_s)
                scale_q = self.voltage_limit.torque_scale(0.5 * math.pi, 1.0, abs_w, abs_w)
                # Bus voltage limits motoring torque (same sign as velocity); braking stays current-limited.
                motoring = (raw * rotor_rad_s) >= 0.0
                cap_arr = cap * np.where(motoring, scale_q, 1.0)
                return np.clip(raw, -cap_arr, cap_arr)
            return np.clip(raw, -cap, cap)
        delta = p * angle_error_rad
        sine = np.sin(delta)
        scale = self.voltage_limit.torque_scale(delta, sine, command_rad_s, rotor_rad_s) if self.voltage_limit else 1.0
        return (spring / p) * sine * scale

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
        belt_effective_ea_n,
        belt_flexural_rigidity_nm2,
        belt_tangent_ea_fn,
        compute_bearing_cte_clearance_um,
        compute_stepper_mount_temp_c,
        operating_belt,
    )
    from printsim.fea.mechatronics import stepper_em_damping_at_rpm
    from printsim.fea.modal import _foc_motor_stiffness_multiplier
    from printsim.fea.modal_damping import axis_guideway_friction_n, belt_damping_breakdown
    from printsim.kinematics.solvers import (
        DRIVE_UTILIZATION,
        StepperVoltageLimit,
        compute_branch_idler_stiffness_n_m,
        compute_drive_stiffness_details_n_per_m,
    )
    from printsim.schema import get_material
    from printsim.schema.overrides import resolve_belt

    opt = options or BeltSimOptions()
    spec = assembly.spec
    if spec.architecture != "corexy":
        raise ValueError("the belt drive simulator covers CoreXY machines only")
    layout = corexy_belt_layout(assembly)
    belt = operating_belt(spec)
    belt_cfg = resolve_belt(spec)
    t_ch = float(spec.frame.chamber_temp_c)
    if opt.pretension_n is not None:
        if not math.isfinite(opt.pretension_n) or opt.pretension_n < 0.0:
            raise ValueError("operating pretension must be nonnegative and finite")
        belt = belt.model_copy(update={"pretension_n": float(opt.pretension_n)})
    t0 = float(belt.pretension_n)
    mu = max(float(belt_cfg["linear_mass_kg_m"]), 1e-4)
    ei = float(belt_flexural_rigidity_nm2(belt, chamber_temp_c=t_ch))
    ea_fn = belt_tangent_ea_fn(belt, float(belt_cfg["stiffness_ea_n"]), t_ch)
    law = _TensionLaw(ea_fn, t0, linear=opt.linear_ea)
    ea0 = law.ea0

    details = compute_drive_stiffness_details_n_per_m(assembly, "X", belt_override=belt)
    k_branch = dict(details.get("branch_k_by_id_n_m") or {})
    zeta_belt = float(belt_damping_breakdown(belt, details, chamber_temp_c=t_ch, tension_n=t0).damping_ratio)
    zeta_flap = max(0.025, 0.75 * zeta_belt)

    from printsim.fea.capstan import effective_drive_radius_m, effective_motor_inertia_kg_m2

    r_p = float(effective_drive_radius_m(spec, "X"))
    is_awd = spec.gantry.drive_mode == "awd"
    motor_factor = 4.0 if is_awd else 2.0
    k_theta = (
        float(details["k_motor_axis_n_m"]) / motor_factor * r_p * r_p
    ) * _foc_motor_stiffness_multiplier(assembly)
    kin = spec.kinematics
    voltage_limit = None
    servo_peak_torque_nm = None
    reported_k_theta = k_theta
    rpm_op = float(details["motor_rpm"])
    stiffness_reference_rpm = rpm_op
    if kin.drive_type == "open_loop_stepper":
        voltage_limit = StepperVoltageLimit.from_stepper(kin.xy_stepper, drive_type="open_loop_stepper")
        k_theta = kin.xy_stepper.pole_pairs * kin.xy_stepper.effective_holding_torque_nm
        stiffness_reference_rpm = 0.0
        reported_k_theta = k_theta * float(voltage_limit.torque_scale(0.0, 0.0, 0.0, 0.0))
    else:
        voltage_limit = StepperVoltageLimit.from_stepper(kin.xy_stepper, drive_type=kin.drive_type)
        torque_util, _ = DRIVE_UTILIZATION.get(kin.drive_type, DRIVE_UTILIZATION["foc_servo"])
        servo_peak_torque_nm = kin.xy_stepper.effective_holding_torque_nm * torque_util
    b_theta, _, _ = stepper_em_damping_at_rpm(kin.xy_stepper, rpm_op, k_theta)
    j_rotor = max(float(effective_motor_inertia_kg_m2(spec, kin.xy_stepper, "X")), 1e-9)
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
    belt_graph_3d = details.get("belt_graph_3d")
    ret_branches = getattr(belt_graph_3d, "return_branches", None) or {}
    motor_mount_temp_c, _ = compute_stepper_mount_temp_c(spec)
    bkt_mat = get_material(spec.gantry.bracket_material)
    e_bkt_eff = bkt_mat.effective_modulus_pa(motor_mount_temp_c)
    e_bkt_ch = bkt_mat.effective_modulus_pa(t_ch)
    cte_clearance_um, _ = compute_bearing_cte_clearance_um(spec, t_ch)
    axial_preload = spec.gantry.effective_idler_axial_preload == "disc_spring_m5"
    for bid in sorted({(d.chain_idx, d.branch_id) for d in span_defs}):
        idx = [s for s, d in enumerate(span_defs) if (d.chain_idx, d.branch_id) == bid]
        kb = float(k_branch.get(bid[1], 0.0))
        cord = float(np.sum(lam0[idx])) / ea0
        if kb > 0.0:
            c_b = max(1.0 / kb - cord, -0.75 * cord)
        elif bid[1] in ret_branches and belt_graph_3d is not None:
            # AWD rear + outer-Y return branch: include corner idler and wrap-transition compliance
            # using the same per-idler and wrap bending physics as the active branches.
            rbr = ret_branches[bid[1]]
            l_ret = max(float(np.sum(lam0[idx])), 0.05)
            ea_ret = belt_effective_ea_n(
                belt,
                l_ret,
                ea_override_n=float(belt_cfg["stiffness_ea_n"]),
                linear_mass_override_kg_m=mu,
                n_pulley_tangents=rbr.n_pulley_tangents,
                chamber_temp_c=t_ch,
                wrap_transition_radii_m=rbr.wrap_transition_radii_m,
                sag_geometry_m3=rbr.sag_geometry_m3,
            )
            id_ret = compute_branch_idler_stiffness_n_m(
                rbr,
                belt_graph_3d.pulleys,
                belt,
                e_bkt_eff,
                e_bkt_ch,
                cte_clearance_um,
                include_drive_pulley=False,
                axial_preload_active=axial_preload,
            )
            k_id_ret = max(float(id_ret["k_branch_idler_n_m"]), 1.0)
            c_ret_tot = l_ret / max(ea_ret, 1.0) + 1.0 / k_id_ret
            c_b = max(c_ret_tot - cord, 0.0)
        else:
            c_b = 0.0
        if c_b < 0.0:
            # Distribute negative length-reconciliation offset in proportion to span length so
            # every individual span keeps strictly positive net compliance (>= 0.25 * lam0 / ea0).
            w = lam0[idx] / max(float(np.sum(lam0[idx])), 1e-12)
        else:
            w = contacts[idx] / max(float(np.sum(contacts[idx])), 1e-12)
        c_ser[idx] = c_b * w
    # Per-span operating pretension (splits A/B when enable_yaw=True and mismatch > 0)
    mismatch_pct = float(spec.effective_belt_tension_mismatch_pct) if opt.enable_yaw else 0.0
    span_t0 = np.full(n_s, t0, dtype=float)
    if opt.enable_yaw and abs(mismatch_pct) > 1e-9:
        for s, d in enumerate(span_defs):
            if d.branch_id.startswith("A"):
                span_t0[s] = max(0.1, t0 * (1.0 + mismatch_pct / 200.0))
            elif d.branch_id.startswith("B"):
                span_t0[s] = max(0.1, t0 * (1.0 - mismatch_pct / 200.0))
    m0 = np.array(
        [(lam0[s] - c_ser[s] * span_t0[s]) / (1.0 + law.g_of(span_t0[s])) for s in range(n_s)],
        dtype=float,
    )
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
    hold = np.sum(span_t0[:, None] * j0, axis=0)  # cancels the net pretension pull so the run starts at rest

    # --- optional gantry beam yaw (racking) coordinate ----------------------------------------
    yaw_enabled = bool(opt.enable_yaw)
    yaw_ig = 0.0
    yaw_m_th = 0.0
    yaw_x_c_rel = 0.0
    yaw_k_mech = 0.0
    yaw_c_mech = 0.0
    yaw_j_theta = np.zeros(n_s, dtype=float)
    yaw_hold = 0.0
    if yaw_enabled:
        from printsim.fea.gantry_racking import (
            _carriage_yaw_stiffness_nm_rad,
            gantry_yaw_inertia_kg_m2,
            structural_yaw_compliance_rad_per_nm,
            xy_joint_x_m,
        )

        x_l, x_r = xy_joint_x_m(assembly)
        x_c_world = 0.5 * (x_l + x_r)
        yaw_x_c_rel = x_c_world - float(layout.ref_toolhead_xy_m[0])
        yaw_ig, _, yaw_m_th = gantry_yaw_inertia_kg_m2(assembly)
        yaw_m_th = min(float(yaw_m_th), 0.95 * float(mass[1, 1]))
        k_car_yaw = max(_carriage_yaw_stiffness_nm_rad(assembly), 1.0)
        c_str_yaw = max(structural_yaw_compliance_rad_per_nm(assembly), 0.0)
        yaw_k_mech = 1.0 / (1.0 / k_car_yaw + c_str_yaw)
        yaw_c_mech = (
            2.0 * zeta_belt * math.sqrt(max(yaw_k_mech * yaw_ig, 1e-12))
            if opt.damping
            else 0.0
        )
        # Exact geometric yaw lever dLambda_s / dtheta_z summed across member segments of each span
        for s, d in enumerate(span_defs):
            ch = layout.chains[d.chain_idx]
            g = geo0[d.chain_idx]
            jt = 0.0
            for m_idx in d.members:
                u_vec = g.span_dir[m_idx]
                p_u = ch.pulleys[m_idx]
                p_v = ch.pulleys[m_idx + 1]
                if p_u.body in (BODY_GANTRY, BODY_TOOLHEAD):
                    jt -= float(u_vec[1]) * (float(p_u.center_m[0]) - x_c_world)
                if p_v.body in (BODY_GANTRY, BODY_TOOLHEAD):
                    jt += float(u_vec[1]) * (float(p_v.center_m[0]) - x_c_world)
            yaw_j_theta[s] = jt
        # Cancel only balanced-tension geometry offset; unequal A/B tensions apply real racking torque
        yaw_hold = float(np.sum(t0 * yaw_j_theta))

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
        voltage_limit=voltage_limit,
        servo_peak_torque_nm=servo_peak_torque_nm,
        magnetic_pole_pairs=kin.xy_stepper.pole_pairs if kin.drive_type == "open_loop_stepper" else 0.0,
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
        yaw_enabled=yaw_enabled,
        yaw_inertia_kg_m2=yaw_ig,
        yaw_toolhead_mass_kg=yaw_m_th,
        yaw_beam_center_x_m=yaw_x_c_rel,
        yaw_k_mech_nm_rad=yaw_k_mech,
        yaw_c_mech_nms_rad=yaw_c_mech,
        yaw_span_j_theta=yaw_j_theta,
        yaw_hold_torque_nm=yaw_hold,
        span_t0_n=span_t0,
        meta={
            "ea0_n": ea0,
            "zeta_belt": zeta_belt,
            "k_theta_nm_rad": reported_k_theta,
            "stiffness_reference_rpm": stiffness_reference_rpm,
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
        members = d.members
        m = members[0]
        if len(members) == 1:
            out_lam[s] = lam[d.chain_idx][m]
            out_ell[s] = g.span_length_m[m]
        else:
            out_lam[s] = float(np.sum(lam[d.chain_idx][members]))
            out_ell[s] = float(np.sum(g.span_length_m[members]))
        u = g.span_dir[m]
        out_nrm[s, 0] = -u[1]
        out_nrm[s, 1] = u[0]
        out_a[s] = g.span_start_m[m]
        out_b[s] = g.span_end_m[members[-1]]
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
    yaw_rad: np.ndarray | None = None  # (n,) beam yaw angle when enable_yaw=True

    @property
    def error_m(self) -> np.ndarray:
        return self.xy_m - self.cmd_xy_m

    def summary(self, mu_kg_m: float, ei_nm2: float) -> dict:
        err = np.linalg.norm(self.error_m, axis=1)
        after = self.t_s > self.move_end_s
        if self.meta.get("trajectory", {}).get("truncated"):
            after[:] = False
        during = ~after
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
        out_summary: dict[str, Any] = {
            "mode": self.mode,
            "nozzle_error_peak_um": round(float(np.max(err)) * 1e6, 3),
            "nozzle_error_peak_during_move_um": round(float(np.max(err[during])) * 1e6, 3) if during.any() else 0.0,
            "ringing_peak_after_move_um": round(float(np.max(err[after])) * 1e6, 3) if after.any() else None,
            "ringing_rms_after_move_um": round(float(np.sqrt(np.mean(err[after] ** 2))) * 1e6, 3) if after.any() else None,
            "min_span_tension_n": round(float(np.min(self.tension_n)), 3),
            "max_span_tension_n": round(float(np.max(self.tension_n)), 3),
            "any_slack": bool(np.any(self.tension_n <= 1e-9)),
            "spans": spans,
        }
        if self.yaw_rad is not None and self.yaw_rad.size > 0:
            th_peak = float(np.max(np.abs(self.yaw_rad)))
            tail_n = max(1, self.yaw_rad.size // 5)
            th_steady = float(np.mean(self.yaw_rad[-tail_n:]))
            sin_st = max(-0.999, min(0.999, math.sin(abs(th_steady))))
            skew_100 = math.sqrt(2.0) * 100.0 * abs(math.sqrt(1.0 + sin_st) - math.sqrt(1.0 - sin_st))
            out_summary["yaw_peak_mrad"] = round(th_peak * 1e3, 4)
            out_summary["yaw_steady_mrad"] = round(th_steady * 1e3, 4)
            out_summary["predicted_100mm_diag_skew_mm"] = round(skew_100, 4)
        return out_summary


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
    if model.yaw_enabled and model.yaw_inertia_kg_m2 > 0.0:
        k_yaw_tot = model.yaw_k_mech_nm_rad + float(np.sum(model.k_lin * (model.yaw_span_j_theta ** 2)))
        w2.append(k_yaw_tot / max(model.yaw_inertia_kg_m2, 1e-9))
    w_max = math.sqrt(max(max(w2), 1.0))
    if model.options.fast_preview:
        return float(min(1.0e-4, max(4.0e-6, 1.1 / w_max)))
    return float(min(5e-5, max(2e-6, 0.5 / w_max)))


def simulate_belt_drive(
    assembly: AssemblyModel,
    trajectory: Trajectory,
    options: BeltSimOptions | None = None,
    model: BeltDriveModel | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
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
    t0_tr = float(t_tr[0])
    t_end = float(t_tr[-1])
    t_dur = max(t_end - t0_tr, 0.0)

    # Geometry along the commanded path (linearised between samples; skip stationary repeats)
    n_g = max(int(math.ceil(t_dur / opt.geometry_step_s)) + 1, 2)
    t_g = np.linspace(t0_tr, t_end, n_g)
    qc_g = np.column_stack([np.interp(t_g, t_tr, qc_tr[:, 0]), np.interp(t_g, t_tr, qc_tr[:, 1])])
    lam_g = np.zeros((n_g, n_s))
    ell_g = np.zeros((n_g, n_s))
    nrm_g = np.zeros((n_g, n_s, 2))
    jac_g = np.zeros((n_g, n_s, 2))
    prev_dx = float("nan")
    prev_dy = float("nan")
    for k in range(n_g):
        dx_k = float(qc_g[k, 0])
        dy_k = float(qc_g[k, 1])
        if k > 0 and dx_k == prev_dx and dy_k == prev_dy:
            lam_g[k] = lam_g[k - 1]
            ell_g[k] = ell_g[k - 1]
            nrm_g[k] = nrm_g[k - 1]
            jac_g[k] = jac_g[k - 1]
        else:
            lam_g[k], ell_g[k], nrm_g[k], _, _ = _span_geometry(lay, mdl.span_defs, refs, dx_k, dy_k)
            jac_g[k] = _span_jacobian(lay, mdl.span_defs, refs, dx_k, dy_k)
            prev_dx, prev_dy = dx_k, dy_k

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

    # Starting pulley angles: hold drives on their initial command and solve free idlers so every
    # span begins in equilibrium (B_free phi_free = dm - B_drive phi_drive).
    dm0 = (lam_g[0] - lam_ref) * feed
    phi0 = np.zeros(n_r, dtype=float)
    if n_r:
        if n_d:
            phi0[mdl.drive_rot_idx] = phi_g[0]
            free_rot = np.array([i for i in range(n_r) if not mdl.rot_is_drive[i]], dtype=int)
            if free_rot.size:
                rhs_free = dm0 - mdl.b_mat[:, mdl.drive_rot_idx] @ phi_g[0]
                phi0[free_rot] = np.linalg.lstsq(mdl.b_mat[:, free_rot], rhs_free, rcond=None)[0]
        else:
            phi0 = np.linalg.lstsq(mdl.b_mat, dm0, rcond=None)[0]
    # Net pretension pull at the start position, held so the run starts at rest.
    span_t0_arr = mdl.span_t0_n if mdl.span_t0_n.size == n_s else np.full(n_s, mdl.t0_n, dtype=float)
    hold_start = np.sum(span_t0_arr[:, None] * jac_g[0], axis=0)

    rot_drive = mdl.drive_rot_idx
    dt = float(opt.dt_s) if opt.dt_s else _estimate_dt(mdl)
    n_steps = max(int(math.ceil(t_dur / dt)), 1)
    dt = t_dur / n_steps

    # Hoist all invariant matrices, scalars, and feature flags outside the RK4 loop.
    mask_full = mdl.mode_mask
    has_flap = bool(kmax and mask_full.any())
    has_yaw = bool(mdl.yaw_enabled and mdl.yaw_inertia_kg_m2 > 0.0)
    k_eff = int(np.max(np.sum(mask_full, axis=1))) if has_flap else 0
    o_flap = 4 + 2 * n_r
    n_sk = n_s * k_eff
    o_yaw = o_flap + (2 * n_sk if has_flap else 0)
    state_size = o_yaw + (2 if has_yaw else 0)
    yaw_ig = float(mdl.yaw_inertia_kg_m2)
    yaw_m_th = float(mdl.yaw_toolhead_mass_kg)
    yaw_xc_rel = float(mdl.yaw_beam_center_x_m)
    yaw_k_mech = float(mdl.yaw_k_mech_nm_rad)
    yaw_c_mech = float(mdl.yaw_c_mech_nms_rad)
    yaw_jt = np.ascontiguousarray(mdl.yaw_span_j_theta) if has_yaw else np.zeros(0, dtype=float)
    yaw_hold = float(mdl.yaw_hold_torque_nm)
    m_x_scalar = float(mdl.mass_matrix[0, 0])
    m_y_scalar = float(mdl.mass_matrix[1, 1])

    mm_eff = np.arange(1, k_eff + 1, dtype=float) if has_flap else np.zeros(0, dtype=float)
    mm2_eff = mm_eff * mm_eff
    mm_pi2_eff = (mm_eff * math.pi) ** 2
    gmat_T = np.ascontiguousarray(gyroscopic_matrix(k_eff).T) if has_flap else np.zeros((0, 0))
    sgn_eff = np.where(mm_eff % 2 == 1, 1.0, -1.0)
    c_a_eff = -2.0 / (mm_eff * math.pi) if has_flap else np.zeros(0)
    c_b_eff = -2.0 * sgn_eff / (mm_eff * math.pi) if has_flap else np.zeros(0)
    sin_mid_eff = np.sin(mm_eff * math.pi / 2.0) if has_flap else np.zeros(0)
    mask_eff = mask_full[:, :k_eff].astype(float) if has_flap else np.zeros((n_s, 0))
    all_modes_active = bool(np.all(mask_eff)) if has_flap else True

    mu, ei = mdl.mu_kg_m, mdl.ei_nm2
    inv_mu = 1.0 / mu
    ei_mu_mm_pi4 = (ei * inv_mu) * (mm_pi2_eff * mm_pi2_eff)
    zeta_w = mdl.zeta_flap
    two_zeta_w = 2.0 * zeta_w
    has_zeta_w = bool(zeta_w > 0.0)
    m0, c_ser, c_damp = mdl.m0, mdl.c_ser, mdl.c_damp
    has_damp = bool(np.any(c_damp > 0.0))
    bmat = np.ascontiguousarray(mdl.b_mat)
    bmat_T = np.ascontiguousarray(mdl.b_mat.T)
    cmat = np.ascontiguousarray(mdl.c_mat)
    inv_j_rot = 1.0 / mdl.rot_inertia
    b_th = mdl.rot_b_theta
    has_b_th = bool(np.any(b_th != 0.0))
    b_th_drive = b_th[rot_drive] if n_d else np.zeros(0)
    drag = mdl.rot_drag_nm
    has_drag = bool(np.any(drag > 0.0))
    rot_r_back_t = mdl.rot_radius * mdl.rot_back_tension
    minv = mdl.mass_inv
    m00, m01 = float(minv[0, 0]), float(minv[0, 1])
    m10, m11 = float(minv[1, 0]), float(minv[1, 1])
    fr = mdl.rail_friction_n
    fr0, fr1 = float(fr[0]), float(fr[1])
    has_rail_fr = bool(fr0 > 0.0 or fr1 > 0.0)
    inv_fr_v_eps = 1.0 / _FRICTION_V_EPS_M_S
    inv_fr_w_eps = 1.0 / _FRICTION_W_EPS_RAD_S
    hold0, hold1 = float(hold_start[0]), float(hold_start[1])
    lock = bool(opt.lock_motors)
    has_lock_drive = bool(lock and rot_drive.size)
    law_solve = mdl.law.solve

    if has_flap:
        upx_ca_dnx_cb = (
            mdl.up_body_x[:, None] * c_a_eff[None, :] + mdl.dn_body_x[:, None] * c_b_eff[None, :]
        )
        upy_ca_dny_cb = (
            mdl.up_body_y[:, None] * c_a_eff[None, :] + mdl.dn_body_y[:, None] * c_b_eff[None, :]
        )
    else:
        upx_ca_dnx_cb = np.zeros((n_s, 0))
        upy_ca_dny_cb = np.zeros((n_s, 0))

    # Precompute forward finite differences for fast vectorized chunk interpolation
    dlam_g = np.diff(lam_g, axis=0)
    djac_g = np.diff(jac_g, axis=0)
    dell_g = np.diff(ell_g, axis=0)
    dnrm_g = np.diff(nrm_g, axis=0)
    dqc_g = np.diff(qc_g, axis=0)
    dphi_g_val = np.diff(phi_g, axis=0)
    ddphi_g = np.diff(dphi_g, axis=0)
    dqc_tr = np.diff(qc_tr, axis=0)
    dvc_tr = np.diff(vc_tr, axis=0)
    inv_dtg = (n_g - 1) / max(t_dur, 1e-12)
    inv_dtr = 1.0 / dt_tr
    n_tr = len(t_tr)
    g_clamp = n_g - 1.000001
    tr_clamp = n_tr - 1.000001

    def _prepare_chunk(step_start: int, step_end: int):
        """Vectorized pre-interpolation of geometry & motor commands over [step_start, step_end]."""
        n_half = 2 * (step_end - step_start) + 1
        t_c = (2 * step_start + np.arange(n_half, dtype=float)) * (0.5 * dt)
        xg = np.clip(t_c * inv_dtg, 0.0, g_clamp)
        kg = xg.astype(np.intp)
        wg = xg - kg
        wg1 = wg[:, None]
        wg2 = wg[:, None, None]

        lam_c = lam_g[kg] + wg1 * dlam_g[kg]
        jac_c = jac_g[kg] + wg2 * djac_g[kg]
        qcg_c = qc_g[kg] + wg1 * dqc_g[kg]
        lam_eff_c = lam_c - np.einsum("mij,mj->mi", jac_c, qcg_c)

        xtr = np.clip(t_c * inv_dtr, 0.0, tr_clamp)
        ktr = xtr.astype(np.intp)
        wtr1 = (xtr - ktr)[:, None]
        qc_c = qc_tr[ktr] + wtr1 * dqc_tr[ktr]
        vc_c = vc_tr[ktr] + wtr1 * dvc_tr[ktr]

        rot_cmd_c = np.broadcast_to(rot_r_back_t, (n_half, n_r)).copy()
        ph_c = phd_c = np.empty((n_half, 0))
        if n_d:
            dph_c = dphi_g[kg] + wg2 * ddphi_g[kg]
            ph_c = phi_g[kg] + wg1 * dphi_g_val[kg] + np.einsum("mij,mj->mi", dph_c, qc_c - qcg_c)
            phd_c = np.einsum("mij,mj->mi", dph_c, vc_c)
            rot_cmd_c[:, rot_drive] += b_th_drive[None, :] * phd_c

        if has_flap:
            ell_c = ell_g[kg] + wg1 * dell_g[kg]
            nrm_c = nrm_g[kg] + wg2 * dnrm_g[kg]
            inv_ell_c = 1.0 / ell_c
            inv_ell2_c = inv_ell_c * inv_ell_c
            pi2_4_c = (math.pi**2 / 4.0) * inv_ell_c
            pi2_2_c = (math.pi**2 / 2.0) * inv_ell_c
            four_inv_ell_c = 4.0 * inv_ell_c
            two_inv_ell_c = 2.0 * inv_ell_c
            ei_mu_kk4_c = (inv_ell2_c * inv_ell2_c)[:, :, None] * ei_mu_mm_pi4[None, None, :]
            nrm_fx_c = nrm_c[:, :, 0:1] * upx_ca_dnx_cb[None, :, :]
            nrm_fy_c = nrm_c[:, :, 1:2] * upy_ca_dny_cb[None, :, :]
        else:
            inv_ell2_c = pi2_4_c = pi2_2_c = four_inv_ell_c = two_inv_ell_c = None
            ei_mu_kk4_c = nrm_fx_c = nrm_fy_c = None
        return (
            lam_eff_c,
            jac_c,
            rot_cmd_c,
            ph_c,
            phd_c,
            qc_c,
            inv_ell2_c,
            pi2_4_c,
            pi2_2_c,
            four_inv_ell_c,
            two_inv_ell_c,
            ei_mu_kk4_c,
            nrm_fx_c,
            nrm_fy_c,
        )

    # Initial state: at rest on the command, pretension everywhere
    y = np.zeros(state_size, dtype=float)
    y[0:2] = qc_tr[0] + np.asarray(opt.initial_carriage_offset_m, dtype=float)
    y[4 : 4 + n_r] = phi0
    if opt.transverse_seed_m and has_flap:
        seed = np.zeros((n_s, k_eff), dtype=float)
        seed[:, 0] = float(opt.transverse_seed_m) * mask_eff[:, 0]
        y[o_flap : o_flap + n_sk] = seed.ravel()
    if has_yaw:
        y[o_yaw] = float(opt.initial_yaw_rad)
        y[o_yaw + 1] = 0.0

    # Preallocated RK4 scratch arrays and warm-start tension buffer
    k1 = np.empty(state_size, dtype=float)
    k2 = np.empty(state_size, dtype=float)
    k3 = np.empty(state_size, dtype=float)
    k4 = np.empty(state_size, dtype=float)
    y_tmp = np.empty(state_size, dtype=float)
    t_warm = span_t0_arr.copy()

    # Uniform strides, so the recorded series have one fixed time step (needed by the FFTs).
    rec_stride = max(1, int(math.ceil(n_steps / max(int(opt.n_record) - 1, 1))))
    fr_stride = max(1, int(math.ceil(n_steps / max(int(opt.n_frames) - 1, 1))))

    rec_t, rec_qc, rec_q, rec_t_n, rec_w, rec_phi, rec_yaw = [], [], [], [], [], [], []
    fr_t, fr_q, fr_modes, fr_tn = [], [], [], []
    zero_flap_mid = np.zeros(n_s, dtype=float)
    zero_modes_full = np.zeros((n_s, kmax), dtype=float)
    empty_phi = np.zeros(0, dtype=float)
    pad_k = kmax - k_eff

    h = dt
    half_h = 0.5 * h
    h_sixth = h / 6.0
    chunk_steps = 512
    prog_label = "Integrating lumped belt drive" if opt.lumped else "Integrating CoreXY belt drive"
    if progress_cb is not None:
        progress_cb(0, n_steps, prog_label)

    # Chunk-local state references updated on every chunk boundary
    lam_eff_c = jac_c = rot_cmd_c = ph_c = phd_c = qc_c = None
    inv_ell2_c = pi2_4_c = pi2_2_c = four_inv_ell_c = two_inv_ell_c = None
    ei_mu_kk4_c = nrm_fx_c = nrm_fy_c = None

    def _compute_tension(ci: int, yv: np.ndarray) -> np.ndarray:
        q = yv[0:2]
        qd = yv[2:4]
        phi = yv[4 : 4 + n_r]
        phid = yv[4 + n_r : o_flap]
        jac = jac_c[ci]
        m_s = m0 + bmat @ phi
        delta = lam_eff_c[ci] + jac @ q - m_s
        if has_yaw:
            delta = delta + yaw_jt * float(yv[o_yaw])
        if has_flap:
            wq = yv[o_flap : o_flap + n_sk].reshape(n_s, k_eff)
            wd = yv[o_flap + n_sk : o_yaw].reshape(n_s, k_eff)
            delta += pi2_4_c[ci] * ((wq * wq) @ mm2_eff)
        t_el = law_solve(delta, m_s, c_ser, t_warm)
        t_warm[:] = t_el
        if has_damp:
            ddot = jac @ qd - bmat @ phid
            if has_yaw:
                ddot = ddot + yaw_jt * float(yv[o_yaw + 1])
            if has_flap:
                ddot += pi2_2_c[ci] * ((wq * wd) @ mm2_eff)
            tens = t_el + c_damp * ddot
            np.maximum(tens, 0.0, out=tens)
            if np.minimum.reduce(delta) <= 0.0:
                tens = np.where(delta > 0.0, tens, 0.0)
            return tens
        return t_el

    def _rhs_into(ci: int, yv: np.ndarray, out: np.ndarray) -> None:
        q = yv[0:2]
        qd = yv[2:4]
        phi = yv[4 : 4 + n_r]
        phid = yv[4 + n_r : o_flap]
        jac = jac_c[ci]
        m_s = m0 + bmat @ phi
        delta = lam_eff_c[ci] + jac @ q - m_s
        if has_yaw:
            th = float(yv[o_yaw])
            thd = float(yv[o_yaw + 1])
            delta = delta + yaw_jt * th
        if has_flap:
            wq = yv[o_flap : o_flap + n_sk].reshape(n_s, k_eff)
            wd = yv[o_flap + n_sk : o_yaw].reshape(n_s, k_eff)
            delta += pi2_4_c[ci] * ((wq * wq) @ mm2_eff)
        t_el = law_solve(delta, m_s, c_ser, t_warm)
        t_warm[:] = t_el
        if has_damp:
            ddot = jac @ qd - bmat @ phid
            if has_yaw:
                ddot = ddot + yaw_jt * thd
            if has_flap:
                ddot += pi2_2_c[ci] * ((wq * wd) @ mm2_eff)
            tens = t_el + c_damp * ddot
            np.maximum(tens, 0.0, out=tens)
            if np.minimum.reduce(delta) <= 0.0:
                tens = np.where(delta > 0.0, tens, 0.0)
        else:
            tens = t_el

        tj = tens @ jac
        fq0 = hold0 - float(tj[0])
        fq1 = hold1 - float(tj[1])
        if has_rail_fr:
            fq0 -= fr0 * math.tanh(float(qd[0]) * inv_fr_v_eps)
            fq1 -= fr1 * math.tanh(float(qd[1]) * inv_fr_v_eps)

        if has_yaw:
            # Coupled [x, y, theta_z] dynamics with exact off-center toolhead inertia m_th * d(x)
            # and Coriolis/centrifugal terms preserving T + V energy conservation.
            d_arm = float(q[0]) - yaw_xc_rel
            xd = float(qd[0])
            yd = float(qd[1])
            tau_yaw = yaw_hold - float(np.dot(tens, yaw_jt)) - yaw_k_mech * th - yaw_c_mech * thd
            fx_eff = fq0 + yaw_m_th * yd * thd + yaw_m_th * d_arm * thd * thd
            fy_eff = fq1 - yaw_m_th * xd * thd
            ft_eff = tau_yaw - yaw_m_th * xd * yd - 2.0 * yaw_m_th * d_arm * xd * thd
            qdd0 = fx_eff / m_x_scalar
            m_yt = yaw_m_th * d_arm
            m_tt = yaw_ig + yaw_m_th * d_arm * d_arm
            det_yt = m_y_scalar * m_tt - m_yt * m_yt
            qdd1 = (m_tt * fy_eff - m_yt * ft_eff) / det_yt
            thdd = (-m_yt * fy_eff + m_y_scalar * ft_eff) / det_yt
            out[o_yaw] = thd
            out[o_yaw + 1] = thdd
        else:
            qdd0 = m00 * fq0 + m01 * fq1
            qdd1 = m10 * fq0 + m11 * fq1

        out[0] = qd[0]
        out[1] = qd[1]
        out[2] = qdd0
        out[3] = qdd1

        torque = bmat_T @ tens + rot_cmd_c[ci]
        if n_d and not lock:
            torque[rot_drive] += mdl.drive_restoring_torque_nm(
                ph_c[ci] - phi[rot_drive], phd_c[ci], phid[rot_drive]
            )
        if has_b_th:
            torque -= b_th * phid
        if has_drag:
            torque -= drag * np.tanh(phid * inv_fr_w_eps)
        phidd = torque * inv_j_rot
        if has_lock_drive:
            phidd[rot_drive] = 0.0

        out[4 : 4 + n_r] = phid
        out[4 + n_r : o_flap] = phidd

        if has_flap:
            out[o_flap : o_flap + n_sk] = yv[o_flap + n_sk : o_yaw]
            v = cmat @ phid
            vdot = cmat @ phidd
            c2 = tens * inv_mu - v * v
            np.maximum(c2, 0.0, out=c2)
            om2 = (c2 * inv_ell2_c[ci])[:, None] * mm_pi2_eff + ei_mu_kk4_c[ci]
            wdd = -om2 * wq
            if has_zeta_w:
                wdd -= (two_zeta_w * np.sqrt(om2)) * wd
            wdd -= (
                (four_inv_ell_c[ci] * v)[:, None] * wd + (two_inv_ell_c[ci] * vdot)[:, None] * wq
            ) @ gmat_T
            wdd += qdd0 * nrm_fx_c[ci] + qdd1 * nrm_fy_c[ci]
            if not all_modes_active:
                wdd *= mask_eff
            out[o_flap + n_sk : o_yaw] = wdd.ravel()

    def _record(step: int, ci: int, t: float, yv: np.ndarray) -> None:
        tens = _compute_tension(ci, yv)
        q = yv[0:2]
        if step % rec_stride == 0:
            rec_t.append(t)
            rec_qc.append(qc_c[ci] + ref)
            if has_yaw:
                th_rec = float(yv[o_yaw])
                d_arm_rec = float(q[0]) - yaw_xc_rel
                rec_q.append(np.array([float(q[0]) + ref[0], float(q[1]) + d_arm_rec * th_rec + ref[1]]))
                rec_yaw.append(th_rec)
            else:
                rec_q.append(q + ref)
            rec_t_n.append(tens.copy())
            if has_flap:
                wq = yv[o_flap : o_flap + n_sk].reshape(n_s, k_eff)
                rec_w.append(wq @ sin_mid_eff)
            else:
                rec_w.append(zero_flap_mid.copy())
            rec_phi.append(yv[4 : 4 + n_r][rot_drive].copy() if n_d else empty_phi)
        if step % fr_stride == 0:
            fr_t.append(t)
            fr_q.append(q.copy())
            if has_flap:
                wq = yv[o_flap : o_flap + n_sk].reshape(n_s, k_eff)
                if pad_k > 0:
                    padded = np.zeros((n_s, kmax), dtype=float)
                    padded[:, :k_eff] = wq
                    fr_modes.append(padded)
                else:
                    fr_modes.append(wq.copy())
            else:
                fr_modes.append(zero_modes_full.copy())
            fr_tn.append(tens.copy())

    for chunk_start in range(0, n_steps, chunk_steps):
        chunk_end = min(chunk_start + chunk_steps, n_steps)
        (
            lam_eff_c,
            jac_c,
            rot_cmd_c,
            ph_c,
            phd_c,
            qc_c,
            inv_ell2_c,
            pi2_4_c,
            pi2_2_c,
            four_inv_ell_c,
            two_inv_ell_c,
            ei_mu_kk4_c,
            nrm_fx_c,
            nrm_fy_c,
        ) = _prepare_chunk(chunk_start, chunk_end)

        if chunk_start == 0:
            _record(0, 0, t0_tr, y)

        for local_s in range(chunk_end - chunk_start):
            step = chunk_start + local_s + 1
            ci0 = 2 * local_s
            ci_half = ci0 + 1
            ci1 = ci0 + 2

            _rhs_into(ci0, y, k1)
            np.multiply(k1, half_h, out=y_tmp)
            y_tmp += y
            _rhs_into(ci_half, y_tmp, k2)
            np.multiply(k2, half_h, out=y_tmp)
            y_tmp += y
            _rhs_into(ci_half, y_tmp, k3)
            np.multiply(k3, h, out=y_tmp)
            y_tmp += y
            _rhs_into(ci1, y_tmp, k4)

            k2 += k3
            k2 *= 2.0
            k1 += k2
            k1 += k4
            k1 *= h_sixth
            y += k1

            if (step & 31) == 0 or step == n_steps:
                if not np.all(np.isfinite(y)):
                    raise FloatingPointError(f"belt drive integration diverged at t = {t0_tr + step * h:.4f} s")
            if step % rec_stride == 0 or step % fr_stride == 0:
                _record(step, ci1, t0_tr + step * h, y)

        if progress_cb is not None:
            progress_cb(chunk_end, n_steps, prog_label)

    # Frame geometry at the simulated positions
    f_start = np.zeros((len(fr_t), n_s, 2))
    f_end = np.zeros((len(fr_t), n_s, 2))
    prev_qx = float("nan")
    prev_qy = float("nan")
    for i, q in enumerate(fr_q):
        qx, qy = float(q[0]), float(q[1])
        if i > 0 and qx == prev_qx and qy == prev_qy:
            f_start[i] = f_start[i - 1]
            f_end[i] = f_end[i - 1]
        else:
            _, _, _, a, b = _span_geometry(lay, mdl.span_defs, refs, qx, qy)
            f_start[i], f_end[i] = a, b
            prev_qx, prev_qy = qx, qy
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
        yaw_rad=np.array(rec_yaw, dtype=float) if has_yaw else None,
    )


# ---------------------------------------------------------------------------
# Scenarios and JSON output (CLI, API, MCP)
# ---------------------------------------------------------------------------

BELT_SIM_SCENARIOS = ("corner", "line", "shaker", "gcode")


def _r(a: np.ndarray, nd: int) -> list:
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def result_series_dict(res: BeltDriveSimResult) -> dict:
    """Decimated time series in display units (ms, mm, um, N)."""
    out: dict[str, Any] = {
        "t_ms": _r(res.t_s * 1e3, 3),
        "cmd_xy_mm": _r(res.cmd_xy_m * 1e3, 4),
        "xy_mm": _r(res.xy_m * 1e3, 4),
        "error_xy_um": _r(res.error_m * 1e6, 3),
        "tension_n": _r(res.tension_n.T, 3),
        "flap_mid_um": _r(res.flap_mid_m.T * 1e6, 3),
    }
    if res.yaw_rad is not None:
        out["yaw_mrad"] = _r(res.yaw_rad * 1e3, 4)
    return out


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
    fast_preview: bool = False,
    max_flap_modes: int | None = None,
    flap_cutoff_hz: float | None = None,
    enable_yaw: bool | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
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

    base_opt = options if options is not None else BeltSimOptions()
    opt_kwargs = dict(base_opt.__dict__)
    if fast_preview:
        opt_kwargs["fast_preview"] = True
        opt_kwargs["max_flap_modes"] = min(int(opt_kwargs["max_flap_modes"]), 3)
        opt_kwargs["flap_cutoff_hz"] = min(float(opt_kwargs["flap_cutoff_hz"]), 700.0)
        opt_kwargs["n_frames"] = min(int(opt_kwargs["n_frames"]), 120)
        opt_kwargs["n_record"] = min(int(opt_kwargs["n_record"]), 800)
        opt_kwargs["geometry_step_s"] = max(float(opt_kwargs["geometry_step_s"]), 2.0e-3)
    if max_flap_modes is not None:
        opt_kwargs["max_flap_modes"] = max(1, int(max_flap_modes))
    if flap_cutoff_hz is not None:
        opt_kwargs["flap_cutoff_hz"] = float(flap_cutoff_hz)
    if enable_yaw is not None:
        opt_kwargs["enable_yaw"] = bool(enable_yaw)
    opt = BeltSimOptions(**opt_kwargs)

    if progress_cb is not None:
        progress_cb(0, 100, "Building belt drive model")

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
    full_cb: Callable[[int, int, str], None] | None = None
    if progress_cb is not None:
        full_span = 70 if compare_lumped else 90

        def _full_cb(step: int, total: int, msg: str) -> None:
            pct = 5 + int(full_span * step / max(total, 1))
            progress_cb(pct, 100, msg)

        full_cb = _full_cb

    full = simulate_belt_drive(asm, traj, opt, model=model_full, progress_cb=full_cb)
    out: dict = {
        "scenario": scenario,
        "fast_preview": bool(opt.fast_preview),
        "trajectory": {
            "label": traj.label,
            "duration_ms": round(traj.duration_s * 1e3, 2),
            "move_end_ms": None if traj.meta.get("truncated") else round(traj.move_end_s * 1e3, 2),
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
            "stiffness_reference_rpm": float(model_full.meta["stiffness_reference_rpm"]),
            "damping_reference_rpm": float(model_full.meta["rpm_op"]),
            "torque_model": (
                "voltage_limited_sine"
                if model_full.magnetic_pole_pairs > 0.0 and model_full.voltage_limit
                else ("voltage_limited_servo" if model_full.servo_peak_torque_nm is not None else "linear_position_gain")
            ),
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
        "yaw_enabled": bool(opt.enable_yaw),
    }
    if opt.enable_yaw:
        from printsim.fea.gantry_racking import compute_static_gantry_skew

        static_skew = compute_static_gantry_skew(asm, square_size_mm=100.0)
        if static_skew is not None:
            out["static_skew"] = static_skew
    if include_series:
        out["full_series"] = result_series_dict(full)
    if include_frames:
        out["frames"] = result_frames_dict(full)
    if compare_lumped:
        opt_l = BeltSimOptions(**{**opt.__dict__, "lumped": True, "flapping": False})
        model_l = build_belt_drive_model(asm, opt_l)
        lump_cb: Callable[[int, int, str], None] | None = None
        if progress_cb is not None:

            def _lump_cb(step: int, total: int, msg: str) -> None:
                pct = 75 + int(20 * step / max(total, 1))
                progress_cb(pct, 100, msg)

            lump_cb = _lump_cb

        lump = simulate_belt_drive(asm, traj, opt_l, model=model_l, progress_cb=lump_cb)
        out["lumped"] = lump.summary(model_l.mu_kg_m, model_l.ei_nm2)
        out["runtime_s"]["lumped"] = round(lump.runtime_s, 3)
        if include_series:
            out["lumped_series"] = {
                "t_ms": _r(lump.t_s * 1e3, 3),
                "error_xy_um": _r(lump.error_m * 1e6, 3),
            }
        full_rms = out["full"]["ringing_rms_after_move_um"]
        lumped_rms = out["lumped"]["ringing_rms_after_move_um"]
        out["comparison"] = {
            "nozzle_error_peak_delta_um": round(
                out["full"]["nozzle_error_peak_um"] - out["lumped"]["nozzle_error_peak_um"], 3
            ),
            "ringing_rms_delta_um": (
                round(full_rms - lumped_rms, 3) if full_rms is not None and lumped_rms is not None else None
            ),
        }
    if progress_cb is not None:
        progress_cb(100, 100, "Belt drive simulation complete")
    return out


# ---------------------------------------------------------------------------
# Per-span CoreXY belt modal & static tension payloads (FEA & Modal views)
# ---------------------------------------------------------------------------


def _resolve_corexy_belt_span_context(assembly: AssemblyModel, system=None):
    """Build or retrieve cached CoreXY belt graph, exact layout, FE node map, and belt physics."""
    from printsim.fea.belt_micromechanics import belt_back_to_cord_m
    from printsim.fea.components import (
        belt_flexural_rigidity_nm2,
        belt_tangent_ea_fn,
        operating_belt,
    )
    from printsim.fea.drive_frame_path import assembly_belt_graph, corexy_belt_load_node_map
    from printsim.fea.modal_damping import belt_damping_breakdown
    from printsim.geometry.belt_path import classify_belt_span_kind
    from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m
    from printsim.schema.overrides import resolve_belt

    spec = assembly.spec
    if spec.architecture != "corexy":
        return None
    if system is not None:
        graph = system.cached(("belt_path", "graph"), lambda: assembly_belt_graph(assembly))
        node_idx = system.node_idx
        fe_map = system.cached(
            ("belt_path", "load_nodes"),
            lambda: corexy_belt_load_node_map(assembly, graph, node_idx),
        )
    else:
        graph = assembly_belt_graph(assembly)
        node_idx = {n.id: i for i, n in enumerate(assembly.nodes)}
        fe_map = corexy_belt_load_node_map(assembly, graph, node_idx)

    layout = corexy_belt_layout(assembly, graph=graph)
    belt_cfg = resolve_belt(spec)
    mu = max(float(belt_cfg["linear_mass_kg_m"]), 1e-4)
    t_ch = float(spec.frame.chamber_temp_c)
    p_mis = float(spec.effective_belt_tension_mismatch_pct)
    belt_a = operating_belt(spec, 1.0 + p_mis / 200.0)
    belt_b = operating_belt(spec, 1.0 - p_mis / 200.0)
    t_a = max(float(belt_a.pretension_n), 0.0)
    t_b = max(float(belt_b.pretension_n), 0.0)
    ei_a = float(belt_flexural_rigidity_nm2(belt_a, chamber_temp_c=t_ch))
    ei_b = float(belt_flexural_rigidity_nm2(belt_b, chamber_temp_c=t_ch))
    ea_nom = float(belt_cfg["stiffness_ea_n"])
    ea_a = float(belt_tangent_ea_fn(belt_a, ea_nom, t_ch)(t_a))
    ea_b = float(belt_tangent_ea_fn(belt_b, ea_nom, t_ch)(t_b))

    details = compute_drive_stiffness_details_n_per_m(assembly, "X")
    zeta_belt = float(belt_damping_breakdown(belt_a, details, chamber_temp_c=t_ch).damping_ratio)
    zeta_flap = max(0.025, 0.75 * zeta_belt)

    prof_fam = str(belt_a.catalog_entry.get("profile_family", "2gt"))
    t_backing_m = max(2.0 * belt_back_to_cord_m(prof_fam, core=belt_a.core), 0.75e-3)
    width_m = max(float(belt_a.width_mm) * 1e-3, 1e-3)
    area_m2 = width_m * t_backing_m
    max_working_n = float(belt_a.catalog_entry.get("max_working_tension_n", 58.0))

    spans = []
    global_idx = 0
    for chain_idx, ch in enumerate(layout.chains):
        geo = evaluate_chain(ch)
        plane = ch.belt_plane
        t0 = t_a if plane == "A" else t_b
        ei = ei_a if plane == "A" else ei_b
        ea = ea_a if plane == "A" else ea_b
        for s in range(ch.n_spans):
            p0 = ch.pulleys[s]
            p1 = ch.pulleys[s + 1]
            ell = max(float(geo.span_length_m[s]), 1e-4)
            u_dir = geo.span_dir[s]
            n_xy = np.array([-float(u_dir[1]), float(u_dir[0])], dtype=float)
            kind = classify_belt_span_kind(ch, s, u_dir)
            spans.append(
                {
                    "span_index": global_idx,
                    "chain_idx": chain_idx,
                    "chain_id": ch.chain_id,
                    "local_span_index": s,
                    "belt_plane": plane,
                    "branch_id": ch.span_branch_ids[s],
                    "span_kind": kind,
                    "label": f"{ch.chain_id}: {p0.id} -> {p1.id}",
                    "start_pulley_id": p0.id,
                    "end_pulley_id": p1.id,
                    "fe_start_id": fe_map.get(p0.id, ""),
                    "fe_end_id": fe_map.get(p1.id, ""),
                    "start_m": geo.span_start_m[s],
                    "end_m": geo.span_end_m[s],
                    "z_m": float(ch.z_m),
                    "length_m": ell,
                    "dir_xy": u_dir,
                    "normal_xy": n_xy,
                    "t0_n": t0,
                    "ei_nm2": ei,
                    "ea_n": ea,
                    "k_axial_n_m": ea / ell,
                }
            )
            global_idx += 1

    return {
        "graph": graph,
        "layout": layout,
        "node_idx": node_idx,
        "fe_map": fe_map,
        "details": details,
        "mu_kg_m": mu,
        "t_a_n": t_a,
        "t_b_n": t_b,
        "ei_a_nm2": ei_a,
        "ei_b_nm2": ei_b,
        "ea_a_n": ea_a,
        "ea_b_n": ea_b,
        "zeta_flap": zeta_flap,
        "area_m2": area_m2,
        "max_working_tension_n": max_working_n,
        "spans": spans,
    }


def compute_corexy_belt_span_modal_data(
    assembly: AssemblyModel,
    modes: list,
    *,
    shaper_x_hz: float = 0.0,
    shaper_y_hz: float = 0.0,
    system=None,
    n_harmonics: int = 4,
) -> tuple[dict | None, list[list[dict]]]:
    """Compute per-span transverse string-beam modes and coupled modal participation for CoreXY.

    Returns ``(belt_span_modes_summary, per_mode_span_modes)`` where:
    - ``belt_span_modes_summary`` lists every span's exact Euler-Bernoulli tensioned string-beam
      harmonics ``f_n = (n / 2L) sqrt(T/mu + (pi n)^2 EI / (L^2 mu))`` and first axial mode
      ``(1 / 2L) sqrt(EA / mu)``.
    - ``per_mode_span_modes[i]`` gives the steady-state Galerkin standing-wave harmonic amplitudes
      ``sin(n pi xi)`` and axial tension participation of every span when structural mode ``modes[i]``
      oscillates at ``modes[i].frequency_hz``.
    """
    try:
        ctx = _resolve_corexy_belt_span_context(assembly, system=system)
    except (ValueError, KeyError):
        return None, [[] for _ in modes]
    if ctx is None:
        return None, [[] for _ in modes]

    mu = float(ctx["mu_kg_m"])
    zeta_flap = float(ctx["zeta_flap"])
    spans = ctx["spans"]
    n_h = max(int(n_harmonics), 1)
    xi_grid = np.linspace(0.0, 1.0, 17)
    sin_basis = np.sin(np.outer(np.arange(1, n_h + 1, dtype=float) * math.pi, xi_grid))

    span_freqs: list[np.ndarray] = []
    spans_summary: list[dict] = []
    lowest_f1 = float("inf")
    lowest_label = ""
    for sp in spans:
        ell = float(sp["length_m"])
        t0 = float(sp["t0_n"])
        ei = float(sp["ei_nm2"])
        ea = float(sp["ea_n"])
        freqs = span_flap_frequencies_hz(t0, mu, ell, ei, belt_speed_m_s=0.0, n_modes=n_h)
        span_freqs.append(freqs)
        f1 = float(freqs[0])
        f_ax1 = (1.0 / (2.0 * ell)) * math.sqrt(max(ea, 1.0) / mu)
        c_wave = math.sqrt(max(t0, 0.0) / mu)
        if f1 < lowest_f1:
            lowest_f1 = f1
            lowest_label = str(sp["label"])
        prox_x = round(abs(f1 - shaper_x_hz) / shaper_x_hz, 3) if shaper_x_hz > 1.0 else None
        prox_y = round(abs(f1 - shaper_y_hz) / shaper_y_hz, 3) if shaper_y_hz > 1.0 else None
        near_axis = bool(
            (prox_x is not None and prox_x <= 0.25) or (prox_y is not None and prox_y <= 0.25)
        )
        spans_summary.append(
            {
                "span_index": sp["span_index"],
                "chain_id": sp["chain_id"],
                "local_span_index": sp["local_span_index"],
                "belt_plane": sp["belt_plane"],
                "branch_id": sp["branch_id"],
                "span_kind": sp["span_kind"],
                "label": sp["label"],
                "start_pulley_id": sp["start_pulley_id"],
                "end_pulley_id": sp["end_pulley_id"],
                "start_mm": [round(float(v) * 1e3, 3) for v in sp["start_m"]],
                "end_mm": [round(float(v) * 1e3, 3) for v in sp["end_m"]],
                "z_mm": round(float(sp["z_m"]) * 1e3, 3),
                "normal_xy": [round(float(sp["normal_xy"][0]), 5), round(float(sp["normal_xy"][1]), 5)],
                "length_mm": round(ell * 1e3, 2),
                "tension_n": round(t0, 2),
                "wave_speed_m_s": round(c_wave, 2),
                "transverse_freqs_hz": [round(float(v), 2) for v in freqs],
                "fundamental_transverse_hz": round(f1, 2),
                "first_axial_freq_hz": round(f_ax1, 1),
                "coupled_shaper_x_proximity": prox_x,
                "coupled_shaper_y_proximity": prox_y,
                "near_axis_resonance": near_axis,
            }
        )

    k_max = max((float(sp["k_axial_n_m"]) for sp in spans), default=1.0)
    per_mode_out: list[list[dict]] = []
    for mode in modes:
        f_m = float(mode.frequency_hz)
        nv = mode.nodal_vectors or {}
        mode_entries: list[dict] = []
        raw_parts: list[float] = []
        for sp, freqs in zip(spans, span_freqs):
            ell = float(sp["length_m"])
            u_dir = sp["dir_xy"]
            n_xy = sp["normal_xy"]
            v0 = nv.get(sp["fe_start_id"], (0.0, 0.0, 0.0))
            v1 = nv.get(sp["fe_end_id"], (0.0, 0.0, 0.0))
            u0_n = float(v0[0]) * float(n_xy[0]) + float(v0[1]) * float(n_xy[1])
            u1_n = float(v1[0]) * float(n_xy[0]) + float(v1[1]) * float(n_xy[1])
            u0_z = float(v0[2])
            u1_z = float(v1[2])
            du_ax = (float(v1[0]) - float(v0[0])) * float(u_dir[0]) + (
                float(v1[1]) - float(v0[1])
            ) * float(u_dir[1])
            eps_ax = du_ax / ell

            harm_amps: list[float] = []
            harm_phases: list[float] = []
            harm_z_amps: list[float] = []
            for h_idx in range(n_h):
                nh = h_idx + 1
                fn = max(float(freqs[h_idx]), 1e-6)
                r = f_m / fn
                tf = (r * r) / complex(1.0 - r * r, 2.0 * zeta_flap * r)
                sgn = 1.0 if (nh % 2 == 1) else -1.0
                q_xy = (2.0 / (nh * math.pi)) * (u0_n + sgn * u1_n) * tf
                sign_xy = q_xy.real if abs(q_xy.real) > 1e-12 else q_xy.imag
                amp_xy = float(np.clip(math.copysign(abs(q_xy), sign_xy) if abs(q_xy) > 0.0 else 0.0, -8.0, 8.0))
                harm_amps.append(round(amp_xy, 4))
                harm_phases.append(round(math.atan2(q_xy.imag, q_xy.real), 4))

                q_z = (2.0 / (nh * math.pi)) * (u0_z + sgn * u1_z) * tf
                sign_z = q_z.real if abs(q_z.real) > 1e-12 else q_z.imag
                amp_z = float(np.clip(math.copysign(abs(q_z), sign_z) if abs(q_z) > 0.0 else 0.0, -8.0, 8.0))
                harm_z_amps.append(round(amp_z, 4))

            wave_profile = np.asarray(harm_amps, dtype=float) @ sin_basis
            peak_amp = float(np.max(np.abs(wave_profile))) if wave_profile.size else 0.0
            k_rel = float(sp["k_axial_n_m"]) / max(k_max, 1.0)
            raw_part = abs(du_ax) * k_rel + 0.35 * peak_amp
            raw_parts.append(raw_part)
            f1 = max(float(freqs[0]), 1e-6)
            mode_entries.append(
                {
                    "span_index": sp["span_index"],
                    "chain_id": sp["chain_id"],
                    "local_span_index": sp["local_span_index"],
                    "belt_plane": sp["belt_plane"],
                    "branch_id": sp["branch_id"],
                    "span_kind": sp["span_kind"],
                    "f1_hz": round(f1, 2),
                    "resonance_ratio": round(f_m / f1, 3),
                    "harmonic_amps_norm": harm_amps,
                    "harmonic_z_amps_norm": harm_z_amps,
                    "harmonic_phases_rad": harm_phases,
                    "peak_transverse_amp": round(peak_amp, 4),
                    "axial_strain_norm": round(eps_ax, 5),
                    "tension_participation": 0.0,  # filled after normalization below
                }
            )
        p_max = max(raw_parts) if raw_parts else 0.0
        if p_max > 1e-12:
            for ent, rp in zip(mode_entries, raw_parts):
                ent["tension_participation"] = round(min(1.0, rp / p_max), 4)
        per_mode_out.append(mode_entries)

    summary = {
        "drive_mode": ctx["layout"].drive_mode,
        "routing": ctx["layout"].routing,
        "pretension_a_n": round(float(ctx["t_a_n"]), 2),
        "pretension_b_n": round(float(ctx["t_b_n"]), 2),
        "linear_mass_g_m": round(mu * 1e3, 3),
        "bending_stiffness_nm2": float(ctx["ei_a_nm2"]),
        "damping_ratio": round(zeta_flap, 4),
        "lowest_span_freq_hz": round(lowest_f1, 2) if math.isfinite(lowest_f1) else 0.0,
        "lowest_span_label": lowest_label,
        "spans": spans_summary,
    }
    return summary, per_mode_out


def compute_corexy_static_belt_span_tensions(
    assembly: AssemblyModel,
    *,
    u_grav: np.ndarray,
    u_x: np.ndarray,
    u_y: np.ndarray,
    u_xy: np.ndarray,
    f_inertial_x_n: float,
    f_inertial_y_n: float,
    system=None,
) -> dict | None:
    """Compute per-span static axial belt tension, strain, stress, and utilization for CoreXY load cases."""
    from printsim.fea.drive_frame_path import corexy_unit_force_branch_tensions
    from printsim.fea.modal import _foc_motor_stiffness_multiplier

    try:
        ctx = _resolve_corexy_belt_span_context(assembly, system=system)
    except (ValueError, KeyError):
        return None
    if ctx is None:
        return None

    graph = ctx["graph"]
    layout = ctx["layout"]
    node_idx = ctx["node_idx"]
    details = ctx["details"]
    spans = ctx["spans"]
    area_m2 = float(ctx["area_m2"])
    max_working_n = max(float(ctx["max_working_tension_n"]), 1.0)
    branch_k = dict(details.get("branch_k_by_id_n_m") or {})
    t_per_n_x = corexy_unit_force_branch_tensions(graph, branch_k, "X")
    t_per_n_y = corexy_unit_force_branch_tensions(graph, branch_k, "Y")

    is_awd = layout.drive_mode == "awd"
    k_motor_single = (
        float(details.get("k_motor_axis_n_m", 0.0)) / (4.0 if is_awd else 2.0)
    ) * _foc_motor_stiffness_multiplier(assembly)
    ret_len_a = sum(float(sp["length_m"]) for sp in spans if sp["branch_id"] == "A_ret")
    ret_len_b = sum(float(sp["length_m"]) for sp in spans if sp["branch_id"] == "B_ret")
    k_ret_a = float(ctx["ea_a_n"]) / max(ret_len_a, 0.05) if ret_len_a > 0.0 else 0.0
    k_ret_b = float(ctx["ea_b_n"]) / max(ret_len_b, 0.05) if ret_len_b > 0.0 else 0.0
    coup_a = k_ret_a / max(k_motor_single + 2.0 * k_ret_a, 1.0) if k_ret_a > 0.0 else 0.0
    coup_b = k_ret_b / max(k_motor_single + 2.0 * k_ret_b, 1.0) if k_ret_b > 0.0 else 0.0

    case_specs = (
        ("gravity", 0.0, 0.0, u_grav),
        ("x", float(f_inertial_x_n), 0.0, u_x),
        ("y", 0.0, float(f_inertial_y_n), u_y),
        ("xy", float(f_inertial_x_n), float(f_inertial_y_n), u_xy),
    )

    def _nodal_disp_xy(u_vec: np.ndarray, fe_nid: str) -> tuple[float, float]:
        idx = node_idx.get(fe_nid)
        if idx is None or (6 * idx + 2) > u_vec.size:
            return 0.0, 0.0
        return float(u_vec[6 * idx]), float(u_vec[6 * idx + 1])

    case_branch_dt: dict[str, dict[str, float]] = {}
    for cname, fx, fy, _uvec in case_specs:
        dt_map: dict[str, float] = {}
        for bid in ("A1", "A2", "B1", "B2"):
            dt_map[bid] = fx * float(t_per_n_x.get(bid, 0.0)) + fy * float(t_per_n_y.get(bid, 0.0))
        if is_awd:
            # Rotor-coupled static tension transfer across AWD return spans:
            # dT_ret = (k_ret / (k_motor + 2 k_ret)) * (dT_1 + dT_2)
            dt_map["A_ret"] = coup_a * (dt_map["A1"] + dt_map["A2"])
            dt_map["B_ret"] = coup_b * (dt_map["B1"] + dt_map["B2"])
        case_branch_dt[cname] = dt_map

    spans_out: list[dict] = []
    peak_t_xy = 0.0
    min_t_xy = float("inf")
    any_slack = False
    max_util = 0.0

    for sp in spans:
        t0 = float(sp["t0_n"])
        ea = max(float(sp["ea_n"]), 1.0)
        k_ax = float(sp["k_axial_n_m"])
        bid = str(sp["branch_id"])
        u_dir = sp["dir_xy"]
        cases_dict: dict[str, dict] = {}
        for cname, _fx, _fy, u_vec in case_specs:
            ux0, uy0 = _nodal_disp_xy(u_vec, sp["fe_start_id"])
            ux1, uy1 = _nodal_disp_xy(u_vec, sp["fe_end_id"])
            du_ax = (ux1 - ux0) * float(u_dir[0]) + (uy1 - uy0) * float(u_dir[1])
            dt_struct = k_ax * du_ax
            if cname == "gravity":
                dt_raw = dt_struct
            elif bid.endswith("_ret"):
                dt_raw = case_branch_dt[cname].get(bid, 0.0) + dt_struct
            else:
                dt_raw = case_branch_dt[cname].get(bid, 0.0)
            t_raw = t0 + dt_raw
            is_slack = t_raw <= 1e-6
            t_eff = max(t_raw, 0.0)
            strain_pct = 100.0 * t_eff / ea
            stress_mpa = (t_eff / area_m2) * 1e-6
            util = t_eff / max_working_n
            sf = min(max_working_n / max(t_eff, 1e-6), 999.0)
            cases_dict[cname] = {
                "tension_n": round(t_eff, 3),
                "delta_tension_n": round(t_eff - t0, 3),
                "strain_pct": round(strain_pct, 4),
                "stress_mpa": round(stress_mpa, 3),
                "utilization": round(util, 4),
                "safety_factor": round(sf, 2),
                "is_slack": bool(is_slack),
            }
            if cname == "xy":
                peak_t_xy = max(peak_t_xy, t_eff)
                min_t_xy = min(min_t_xy, t_eff)
                any_slack = any_slack or is_slack
                max_util = max(max_util, util)
        spans_out.append(
            {
                "span_index": sp["span_index"],
                "chain_id": sp["chain_id"],
                "local_span_index": sp["local_span_index"],
                "belt_plane": sp["belt_plane"],
                "branch_id": bid,
                "span_kind": sp["span_kind"],
                "label": sp["label"],
                "start_pulley_id": sp["start_pulley_id"],
                "end_pulley_id": sp["end_pulley_id"],
                "length_mm": round(float(sp["length_m"]) * 1e3, 2),
                "pretension_n": round(t0, 2),
                "cases": cases_dict,
            }
        )

    return {
        "drive_mode": layout.drive_mode,
        "routing": layout.routing,
        "pretension_a_n": round(float(ctx["t_a_n"]), 2),
        "pretension_b_n": round(float(ctx["t_b_n"]), 2),
        "max_working_tension_n": round(max_working_n, 2),
        "ea_a_n": round(float(ctx["ea_a_n"]), 1),
        "ea_b_n": round(float(ctx["ea_b_n"]), 1),
        "max_tension_n": round(peak_t_xy, 3),
        "min_tension_n": round(min_t_xy, 3) if math.isfinite(min_t_xy) else 0.0,
        "any_slack": bool(any_slack),
        "max_utilization": round(max_util, 4),
        "spans": spans_out,
    }

"""Nonlinear AWD belt tension, slack/tooth-jump & thermal-tension simulator.

Models a 25 kHz coupled 4-motor AWD CoreXY belt loop with:
- Strict unilateral per-span tension (``T >= 0`` — a belt cannot push!) on
  rear, front, and return spans, exposing ``T_r_tight``, ``T_r_slack``,
  ``T_f_tight``, and ``T_f_slack``.
- 2 mm GT2 tooth-mesh tension modulation and 1x/rev pulley radial runout
  eccentricity (``±k_span * e_runout * sin(theta)``).
- Differential thermal expansion (``25 °C -> 60 °C``) between aluminum frame
  (``23.1e-6 /K``), optional CF X-beam (``1.0e-6 /K``), and fiberglass
  (``5.0e-6 /K``) or steel-core (``11.5e-6 /K``) GT2 belts, updating static
  pretension ``T_0(T_chamber)`` and effective modal frequency ``f_y(T_chamber)``.
- Exact slack-onset (``T_min -> 0 N``) and tooth-jump (Euler-Eytelwein / GT2
  wrap-ratio and tooth-shear limit) acceleration envelopes across chamber
  temperatures, bed positions (center vs. edge), and AWD drive strategies
  (50/50 equal drive vs. span-weighted AWD).

All internal physics uses strict SI units (m, kg, s, N, Pa, rad/s, K); public
configs and results use explicit suffixed units (``_mm``, ``_n``, ``_hz``,
``_mm_s2``, ``_c``, ``_um``).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Sequence

import numpy as np

from .plant import PlantParams

# Linear thermal expansion coefficients (1/K) aligned with PrintSim / PrintDB
BELT_CORD_CTE_1_K: dict[str, float] = {
    "fiberglass": 5.0e-6,
    "steel": 11.5e-6,
    "aramid": -2.0e-6,
}

ALUMINUM_FRAME_CTE_1_K: float = 23.1e-6
CF_X_BEAM_CTE_1_K: float = 1.0e-6


@dataclasses.dataclass
class NonlinearBeltConfig:
    """Configuration for the nonlinear unilateral AWD belt simulator."""

    # Static pretension & belt construction
    pretension_n: float = 65.0
    pretension_set_temp_c: float = 25.0
    chamber_temp_c: float = 25.0
    belt_core: str = "fiberglass"  # "fiberglass" | "steel" | "aramid"
    belt_width_mm: float = 9.0
    belt_pitch_mm: float = 2.0
    # Static axial rigidity EA (N) of one 9 mm GT2 belt with cord crimp (~22 kN for 9 mm FG)
    belt_ea_static_n: float = 22_000.0

    # Differential thermal expansion (1/K)
    alpha_frame_1_k: float = ALUMINUM_FRAME_CTE_1_K
    alpha_x_beam_1_k: float = CF_X_BEAM_CTE_1_K
    alpha_belt_1_k: float | None = None  # None -> lookup from belt_core
    # Fraction of closed belt loop length supported by the CF X-beam (0.0 = all-aluminum frame)
    x_beam_path_fraction: float = 0.0
    # Tension-stiffening & elastomer tooth-softening couplings for f(T_chamber)
    tension_stiffness_exponent: float = 0.25
    tooth_compliance_share: float = 0.20
    elastomer_softening_per_k: float = 0.0025

    # AWD belt-loop geometry
    effective_fixed_span_mm: float = 131.0  # X-half-span + idler path added to Y span
    return_span_stiffness_ratio: float = 0.25  # k_ret / k_active_center
    n_belts: int = 2  # CoreXY has 2 symmetric belt loops (Belt A + Belt B)

    # Periodic belt/pulley disturbances
    tooth_ripple_frac: float = 0.015  # 2 mm GT2 pitch-mesh tension modulation fraction of T_0
    e_runout_mm: float = 0.03  # 1x/rev pulley radial eccentricity (mm)
    pulley_phase_rad: float = 0.0

    # Tooth-jump / Euler-Eytelwein & GT2 wrap shear limits
    wrap_angle_deg: float = 180.0
    gt2_mu_eff: float = 0.55  # Effective GT2 tooth-climb friction coefficient (exp(mu*pi) ~= 5.63)
    min_seating_tension_n: float = 2.0  # Minimum slack-side tension to keep teeth seated
    tooth_shear_per_mm_width_n: float = 16.0  # Per-mm belt width shear ceiling at 180 deg wrap

    # AWD control strategy: "span_weighted" | "equal_50_50" | "span_weighted_ff_only"
    awd_drive_mode: str = "span_weighted"
    # Pre-stretch authority (0..1) in "span_weighted" mode: 1.0 = full 50/50 dynamic tension balance
    prestretch_authority: float = 1.0
    # Include motor current / 48 V saturation from PlantParams
    enforce_motor_limits: bool = True

    # Integration & move timing
    dt_s: float | None = None  # None -> params.dt_plant_s (40 us = 25 kHz)
    ramp_jerk_time_s: float = 0.002  # C2 S-curve transition duration per edge
    accel_hold_s: float = 0.008  # Constant-acceleration plateau duration
    cruise_s: float = 0.004  # Cruise duration before deceleration
    settle_s: float = 0.012  # Post-move settling window


@dataclasses.dataclass
class ThermalTensionState:
    """Analytical thermal-expansion tension and frequency state at ``chamber_temp_c``."""

    chamber_temp_c: float
    pretension_set_temp_c: float
    delta_temp_k: float
    alpha_struct_1_k: float
    alpha_belt_1_k: float
    thermal_tension_delta_n: float
    static_pretension_n: float
    freq_scale: float
    effective_freq_center_hz: float


@dataclasses.dataclass
class NonlinearBeltResult:
    """Time-domain results and peak/minimum tension metrics from ``simulate_nonlinear_belt``."""

    t_s: np.ndarray
    x_load_mm: np.ndarray
    v_load_mm_s: np.ndarray
    a_load_mm_s2: np.ndarray
    T_r_tight_n: np.ndarray
    T_r_slack_n: np.ndarray
    T_f_tight_n: np.ndarray
    T_f_slack_n: np.ndarray
    T_ret_n: np.ndarray
    iq_r_a: np.ndarray
    iq_f_a: np.ndarray

    chamber_temp_c: float
    y_pos_mm: float
    awd_drive_mode: str
    accel_mm_s2: float
    static_pretension_n: float
    thermal_tension_delta_n: float
    effective_freq_hz: float
    w_rear: float
    w_front: float

    min_tension_n: float
    min_r_slack_n: float
    min_f_slack_n: float
    min_ret_n: float
    max_tension_n: float
    max_tension_ratio: float
    tooth_jump_ratio_limit: float
    tooth_shear_limit_n: float
    went_slack: bool
    tooth_jumped: bool
    peak_iq_a: float
    post_move_ringing_um: float


@dataclasses.dataclass
class SlackEnvelopePoint:
    """Slack-onset and tooth-jump acceleration ceiling at one (temp, Y, mode) operating point."""

    chamber_temp_c: float
    y_pos_mm: float
    awd_drive_mode: str
    static_pretension_n: float
    thermal_tension_delta_n: float
    effective_freq_hz: float
    w_rear: float
    w_front: float
    ref_accel_mm_s2: float
    min_tension_at_ref_n: float
    slack_onset_accel_mm_s2: float
    tooth_jump_accel_mm_s2: float


@dataclasses.dataclass
class SlackEnvelopeReport:
    """Full thermal x bed-position x AWD-mode slack & tooth-jump envelope."""

    printer_name: str
    pretension_cold_n: float
    belt_core: str
    ref_accel_mm_s2: float
    points: list[SlackEnvelopePoint]

    def get(
        self,
        chamber_temp_c: float,
        y_pos_mm: float,
        awd_drive_mode: str,
    ) -> SlackEnvelopePoint:
        """Lookup a specific operating point in the envelope."""
        for pt in self.points:
            if (
                abs(pt.chamber_temp_c - chamber_temp_c) < 1e-6
                and abs(pt.y_pos_mm - y_pos_mm) < 1e-6
                and pt.awd_drive_mode == awd_drive_mode
            ):
                return pt
        raise KeyError(
            f"No envelope point for T={chamber_temp_c} C, Y={y_pos_mm} mm, mode={awd_drive_mode!r}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "pretension_cold_n": self.pretension_cold_n,
            "belt_core": self.belt_core,
            "ref_accel_mm_s2": self.ref_accel_mm_s2,
            "points": [dataclasses.asdict(p) for p in self.points],
        }

    def summary_table(self) -> str:
        header = (
            f"{'Temp(C)':>7} | {'Y(mm)':>5} | {'Mode':<14} | {'T0(N)':>6} | "
            f"{'f_y(Hz)':>7} | {'Tmin@Ref(N)':>11} | {'Jump(k)':>8} | {'Slack(k)':>8}"
        )
        sep = "-" * len(header)
        rows = [header, sep]
        for p in self.points:
            rows.append(
                f"{p.chamber_temp_c:7.1f} | {p.y_pos_mm:5.0f} | {p.awd_drive_mode:<14} | "
                f"{p.static_pretension_n:6.2f} | {p.effective_freq_hz:7.2f} | "
                f"{p.min_tension_at_ref_n:11.2f} | {p.tooth_jump_accel_mm_s2 / 1e3:8.1f} | "
                f"{p.slack_onset_accel_mm_s2 / 1e3:8.1f}"
            )
        return "\n".join(rows)


def compute_thermal_tension_state(
    params: PlantParams,
    config: NonlinearBeltConfig,
    *,
    chamber_temp_c: float | None = None,
    axis: str = "y",
) -> ThermalTensionState:
    """Compute exact static pretension ``T_0(T_chamber)`` and frequency ``f(T_chamber)``.

    Uses the linear differential thermal expansion relation:
        ``dT = EA_static * (alpha_struct - alpha_belt) * (T_chamber - T_set)``
    where ``alpha_struct = (1 - phi_x) * alpha_frame + phi_x * alpha_x_beam``.
    """
    t_ch = float(config.chamber_temp_c if chamber_temp_c is None else chamber_temp_c)
    t_set = float(config.pretension_set_temp_c)
    d_temp = t_ch - t_set

    phi_x = max(0.0, min(1.0, float(config.x_beam_path_fraction)))
    alpha_struct = (1.0 - phi_x) * float(config.alpha_frame_1_k) + phi_x * float(config.alpha_x_beam_1_k)
    if config.alpha_belt_1_k is not None:
        alpha_belt = float(config.alpha_belt_1_k)
    else:
        alpha_belt = float(BELT_CORD_CTE_1_K.get(config.belt_core.lower(), 5.0e-6))

    t0_cold = max(0.25, float(config.pretension_n))
    dt_therm = float(config.belt_ea_static_n) * (alpha_struct - alpha_belt) * d_temp
    t0_hot = max(0.25, t0_cold + dt_therm)

    # Effective modal frequency scaling: tension stiffening vs. elastomer tooth softening
    tension_factor = (t0_hot / t0_cold) ** float(config.tension_stiffness_exponent)
    tooth_ret = max(0.65, 1.0 - float(config.elastomer_softening_per_k) * max(0.0, d_temp))
    s_tooth = max(0.0, min(0.95, float(config.tooth_compliance_share)))
    elastomer_compliance_mult = (1.0 - s_tooth) + s_tooth / tooth_ret
    k_scale = max(0.1, tension_factor / elastomer_compliance_mult)
    f_scale = math.sqrt(k_scale)

    f_nom = float(params.f_y_hz if axis.lower() == "y" else params.f_x_hz)
    return ThermalTensionState(
        chamber_temp_c=t_ch,
        pretension_set_temp_c=t_set,
        delta_temp_k=d_temp,
        alpha_struct_1_k=alpha_struct,
        alpha_belt_1_k=alpha_belt,
        thermal_tension_delta_n=dt_therm,
        static_pretension_n=t0_hot,
        freq_scale=f_scale,
        effective_freq_center_hz=f_nom * f_scale,
    )


def awd_span_weights(
    params: PlantParams,
    y_pos_mm: float,
    effective_fixed_span_mm: float = 131.0,
) -> tuple[float, float, float]:
    """Return ``(w_rear, w_front, k_edge_over_k_center)`` at bed position ``y_pos_mm``.

    Near the front edge (``y_pos_mm -> 0``), the front active span is short and
    stiff (``w_front > 0.5``) while the rear active span is long and compliant
    (``w_rear < 0.5``). Parallel stiffness ``1/L_f + 1/L_r`` rises toward edges.
    """
    y_min = float(params.y_min_mm)
    y_max = float(params.y_max_mm)
    y_span = max(1.0, y_max - y_min)
    y_clamped = max(y_min, min(y_max, float(y_pos_mm)))
    l_fix = max(10.0, float(effective_fixed_span_mm))

    l_front = (y_clamped - y_min) + l_fix
    l_rear = (y_max - y_clamped) + l_fix
    l_center = 0.5 * y_span + l_fix

    inv_f = 1.0 / l_front
    inv_r = 1.0 / l_rear
    inv_tot = inv_f + inv_r
    w_front = inv_f / inv_tot
    w_rear = inv_r / inv_tot
    k_ratio = inv_tot / (2.0 / l_center)
    return w_rear, w_front, k_ratio


def _smooth_pulse_accel(t_s: np.ndarray, accel_m_s2: float, t_jerk: float, t_hold: float, t_cruise: float) -> np.ndarray:
    """Generate a C1-smooth symmetric +accel / cruise / -decel profile (m/s^2)."""
    a = np.zeros_like(t_s)
    t_j = max(1e-4, float(t_jerk))
    t_h = max(1e-4, float(t_hold))
    t_c = max(0.0, float(t_cruise))

    # Positive acceleration pulse: [0, 2*t_j + t_h]
    t1 = t_j
    t2 = t_j + t_h
    t3 = 2.0 * t_j + t_h
    # Negative deceleration pulse: [t3 + t_c, t3 + t_c + 2*t_j + t_h]
    t4 = t3 + t_c
    t5 = t4 + t_j
    t6 = t5 + t_h
    t7 = t6 + t_j

    m1 = (t_s >= 0.0) & (t_s < t1)
    a[m1] = 0.5 * accel_m_s2 * (1.0 - np.cos(math.pi * t_s[m1] / t_j))
    m2 = (t_s >= t1) & (t_s < t2)
    a[m2] = accel_m_s2
    m3 = (t_s >= t2) & (t_s < t3)
    a[m3] = 0.5 * accel_m_s2 * (1.0 + np.cos(math.pi * (t_s[m3] - t2) / t_j))

    m5 = (t_s >= t4) & (t_s < t5)
    a[m5] = -0.5 * accel_m_s2 * (1.0 - np.cos(math.pi * (t_s[m5] - t4) / t_j))
    m6 = (t_s >= t5) & (t_s < t6)
    a[m6] = -accel_m_s2
    m7 = (t_s >= t6) & (t_s < t7)
    a[m7] = -0.5 * accel_m_s2 * (1.0 + np.cos(math.pi * (t_s[m7] - t6) / t_j))
    return a


def simulate_nonlinear_belt(
    params: PlantParams,
    config: NonlinearBeltConfig | None = None,
    *,
    accel_mm_s2: float = 100_000.0,
    v_cruise_mm_s: float | None = None,
    y_pos_mm: float = 150.0,
    chamber_temp_c: float | None = None,
    awd_drive_mode: str | None = None,
    axis: str = "y",
) -> NonlinearBeltResult:
    """Simulate a 25 kHz unilateral 3-spring AWD belt loop with tooth-mesh & runout ripples.

    Each of the ``n_belts`` (2 in CoreXY) closed belt loops consists of:
    - Rear active span (between rear motor ``x_r`` and carriage ``x_l``)
    - Front active span (between front motor ``x_f`` and carriage ``x_l``)
    - Return span (between front motor ``x_f`` and rear motor ``x_r``)

    Every span enforces the strict unilateral constraint ``T = max(0.0, ...)``
    so a slack belt drops to ``0 N`` and cannot push.
    """
    cfg = config or NonlinearBeltConfig()
    mode = (awd_drive_mode or cfg.awd_drive_mode).lower()
    if mode not in ("span_weighted", "equal_50_50", "span_weighted_ff_only"):
        raise ValueError(
            f"Unsupported awd_drive_mode={mode!r}; expected 'span_weighted', "
            "'equal_50_50', or 'span_weighted_ff_only'"
        )

    dt = float(params.dt_plant_s if cfg.dt_s is None else cfg.dt_s)
    is_y = axis.lower() == "y"
    zeta = float(params.zeta_y if is_y else params.zeta_x)
    m_load = float(params.m_y_kg if is_y else params.m_x_kg)

    # 1. Thermal pretension & bed-position span stiffness
    therm = compute_thermal_tension_state(params, cfg, chamber_temp_c=chamber_temp_c, axis=axis)
    t0 = therm.static_pretension_n
    w_r, w_f, k_pos_ratio = awd_span_weights(params, y_pos_mm, cfg.effective_fixed_span_mm)

    f_eff = therm.effective_freq_center_hz * math.sqrt(k_pos_ratio)
    wn = 2.0 * math.pi * f_eff
    k_tot = m_load * wn * wn
    c_tot = 2.0 * zeta * m_load * wn

    n_belts = max(1, int(cfg.n_belts))
    k_belt = k_tot / float(n_belts)
    c_belt = c_tot / float(n_belts)
    k_r = w_r * k_belt
    k_f = w_f * k_belt
    c_r = w_r * c_belt
    c_f = w_f * c_belt

    # Return span stiffness per belt (scales with center stiffness, independent of Y)
    k_belt_center = k_belt / max(k_pos_ratio, 1e-6)
    c_belt_center = c_belt / max(k_pos_ratio, 1e-6)
    k_ret = float(cfg.return_span_stiffness_ratio) * k_belt_center
    c_ret = float(cfg.return_span_stiffness_ratio) * c_belt_center

    # 2. Build C1-smooth bidirectional accel/decel reference profile
    a_cmd_m_s2 = max(0.0, float(accel_mm_s2) * 1e-3)
    t_hold = float(cfg.accel_hold_s)
    if v_cruise_mm_s is not None and a_cmd_m_s2 > 0.0:
        # Cap hold duration so peak velocity does not exceed v_cruise_mm_s
        v_cap = max(0.05, float(v_cruise_mm_s) * 1e-3)
        t_hold = min(t_hold, max(0.001, v_cap / a_cmd_m_s2 - cfg.ramp_jerk_time_s))

    t_move = 2.0 * (2.0 * cfg.ramp_jerk_time_s + t_hold) + cfg.cruise_s
    t_total = t_move + cfg.settle_s
    n_steps = max(20, int(round(t_total / dt)))
    t_grid = np.arange(n_steps, dtype=float) * dt

    a_ref = _smooth_pulse_accel(t_grid, a_cmd_m_s2, cfg.ramp_jerk_time_s, t_hold, cfg.cruise_s)
    v_ref = np.cumsum(a_ref) * dt
    x_ref = np.cumsum(v_ref) * dt

    # 3. Exact 1-pole causal Kelvin-Voigt belt stretch inverse: (2*zeta/wn)*du/dt + u = a_ref/wn^2
    tau_kv = 2.0 * zeta / max(wn, 1.0)
    u_kv = np.zeros(n_steps, dtype=float)
    alpha_kv = dt / (tau_kv + dt)
    inv_wn2 = 1.0 / max(wn * wn, 1.0)
    for i in range(1, n_steps):
        u_kv[i] = u_kv[i - 1] + alpha_kv * (a_ref[i] * inv_wn2 - u_kv[i - 1])

    # Motor reference positions & feedforward currents per AWD strategy
    if mode == "span_weighted":
        auth = max(0.0, min(1.0, float(cfg.prestretch_authority)))
        # Blend between equal_x (auth=0) and exact 50/50 tension balance (auth=1)
        scale_r = (1.0 - auth) + auth * (0.5 / max(w_r, 0.05))
        scale_f = (1.0 - auth) + auth * (0.5 / max(w_f, 0.05))
        u_r_ref = scale_r * u_kv
        u_f_ref = scale_f * u_kv
    else:
        u_r_ref = u_kv
        u_f_ref = u_kv

    xr_ref = x_ref + u_r_ref
    xf_ref = x_ref + u_f_ref
    vr_ref = np.gradient(xr_ref, dt)
    vf_ref = np.gradient(xf_ref, dt)
    ar_ref = np.gradient(vr_ref, dt)
    af_ref = np.gradient(vf_ref, dt)

    r_p = float(params.pulley_radius_m)
    kt = float(params.kt_peak_nm_per_a)
    m_rot_motor = float(params.rotor_inertia_kg_m2) / (r_p * r_p)
    m_rot_pair = float(n_belts) * m_rot_motor  # 2 motors (A + B) per end
    force_per_amp_motor = kt / r_p
    force_per_amp_pair = float(n_belts) * force_per_amp_motor

    # Feedforward forces per motor pair
    f_load_ref = m_load * a_ref
    if mode == "equal_50_50":
        f_ff_r_belt = 0.5 * f_load_ref
        f_ff_f_belt = 0.5 * f_load_ref
    elif mode == "span_weighted_ff_only":
        f_ff_r_belt = w_r * f_load_ref
        f_ff_f_belt = w_f * f_load_ref
    else:
        # Span-weighted active differential pre-stretch:
        # Rear motor supplies T_r - T_ret, Front motor supplies T_ret - T_f
        du_ret_ref = u_f_ref - u_r_ref
        ddu_ret_ref = np.gradient(du_ret_ref, dt)
        f_ret_ref_pair = float(n_belts) * (k_ret * du_ret_ref + c_ret * ddu_ret_ref)
        auth = max(0.0, min(1.0, float(cfg.prestretch_authority)))
        share_r = (1.0 - auth) * w_r + auth * 0.5
        share_f = (1.0 - auth) * w_f + auth * 0.5
        f_ff_r_belt = share_r * f_load_ref - f_ret_ref_pair
        f_ff_f_belt = share_f * f_load_ref + f_ret_ref_pair

    iq_ff_r = (m_rot_pair * ar_ref + f_ff_r_belt) / force_per_amp_pair
    iq_ff_f = (m_rot_pair * af_ref + f_ff_f_belt) / force_per_amp_pair

    # Impedance-matched TMC4671 velocity/position cascade per motor
    kp_v = m_rot_motor * (2.0 * math.pi * float(params.foc_vel_bw_hz)) / force_per_amp_motor
    kp_p = 2.0 * math.pi * (float(params.foc_vel_bw_hz) / 4.0)
    i_max = float(params.i_peak_max_a) if cfg.enforce_motor_limits else 1e6

    # Periodic disturbance parameters
    pitch_m = max(1e-4, float(cfg.belt_pitch_mm) * 1e-3)
    rot_m = max(1e-3, float(params.rotation_distance_mm) * 1e-3)
    e_runout_m = max(0.0, float(cfg.e_runout_mm) * 1e-3)
    tooth_amp_n = max(0.0, float(cfg.tooth_ripple_frac)) * t0
    phi0 = float(cfg.pulley_phase_rad)

    f_fric_base = float(params.rail_friction_n)
    v0 = max(1e-4, float(params.rail_friction_v0_m_s))

    # Tooth-jump physical limits
    wrap_rad = math.radians(max(30.0, min(270.0, float(cfg.wrap_angle_deg))))
    tooth_jump_ratio_limit = math.exp(float(cfg.gt2_mu_eff) * wrap_rad)
    tooth_shear_limit_n = float(cfg.belt_width_mm) * float(cfg.tooth_shear_per_mm_width_n) * (
        wrap_rad / math.pi
    )

    # 4. 25 kHz coupled time-domain integration with strict unilateral T >= 0
    xr = xf = xl = 0.0
    vr = vf = vl = 0.0

    xl_hist = np.zeros(n_steps, dtype=float)
    vl_hist = np.zeros(n_steps, dtype=float)
    al_hist = np.zeros(n_steps, dtype=float)
    t_r_tight_hist = np.zeros(n_steps, dtype=float)
    t_r_slack_hist = np.zeros(n_steps, dtype=float)
    t_f_tight_hist = np.zeros(n_steps, dtype=float)
    t_f_slack_hist = np.zeros(n_steps, dtype=float)
    t_ret_hist = np.zeros(n_steps, dtype=float)
    iq_r_hist = np.zeros(n_steps, dtype=float)
    iq_f_hist = np.zeros(n_steps, dtype=float)

    two_pi_over_pitch = 2.0 * math.pi / pitch_m
    two_pi_over_rot = 2.0 * math.pi / rot_m
    max_ratio = 1.0
    tooth_jumped = False
    min_seating = float(cfg.min_seating_tension_n)

    for i in range(n_steps):
        xl_hist[i] = xl * 1e3
        vl_hist[i] = vl * 1e3

        # TMC4671 cascade
        v_cmd_r = vr_ref[i] + kp_p * (xr_ref[i] - xr)
        v_cmd_f = vf_ref[i] + kp_p * (xf_ref[i] - xf)
        iq_r = iq_ff_r[i] + kp_v * (v_cmd_r - vr)
        iq_f = iq_ff_f[i] + kp_v * (v_cmd_f - vf)
        if cfg.enforce_motor_limits:
            iq_r = max(-i_max, min(i_max, iq_r))
            iq_f = max(-i_max, min(i_max, iq_f))
        iq_r_hist[i] = iq_r
        iq_f_hist[i] = iq_f

        # 2 mm GT2 tooth-mesh modulation + 1x/rev pulley eccentricity
        dt_tooth_r = tooth_amp_n * math.sin(two_pi_over_pitch * xr + phi0) if tooth_amp_n > 0.0 else 0.0
        dt_tooth_f = tooth_amp_n * math.sin(two_pi_over_pitch * xf + phi0) if tooth_amp_n > 0.0 else 0.0
        dt_ecc_r = k_r * e_runout_m * math.sin(two_pi_over_rot * xr + phi0) if e_runout_m > 0.0 else 0.0
        dt_ecc_f = k_f * e_runout_m * math.sin(two_pi_over_rot * xf + phi0) if e_runout_m > 0.0 else 0.0

        # Unilateral per-span tensions (strictly T >= 0.0; a belt cannot push!)
        # Rear span pulls carriage toward +Y; Front span pulls carriage toward -Y
        t_r = max(0.0, t0 + k_r * (xr - xl) + c_r * (vr - vl) + dt_tooth_r + dt_ecc_r)
        t_f = max(0.0, t0 - k_f * (xf - xl) - c_f * (vf - vl) + dt_tooth_f + dt_ecc_f)
        t_ret = max(0.0, t0 + k_ret * (xf - xr) + c_ret * (vf - vr))

        # Tight & slack side tensions on Rear pulley (T_r vs T_ret) and Front pulley (T_f vs T_ret)
        if t_r >= t_ret:
            tr_tight, tr_slack = t_r, t_ret
        else:
            tr_tight, tr_slack = t_ret, t_r

        if t_f >= t_ret:
            tf_tight, tf_slack = t_f, t_ret
        else:
            tf_tight, tf_slack = t_ret, t_f

        t_r_tight_hist[i] = tr_tight
        t_r_slack_hist[i] = tr_slack
        t_f_tight_hist[i] = tf_tight
        t_f_slack_hist[i] = tf_slack
        t_ret_hist[i] = t_ret

        # Tooth-jump check on both pulleys
        ratio_r = tr_tight / max(tr_slack, 1e-6)
        ratio_f = tf_tight / max(tf_slack, 1e-6)
        step_ratio = ratio_r if ratio_r >= ratio_f else ratio_f
        if step_ratio > max_ratio:
            max_ratio = step_ratio

        if (
            step_ratio >= tooth_jump_ratio_limit
            or tr_slack <= min_seating
            or tf_slack <= min_seating
            or (tr_tight - tr_slack) >= tooth_shear_limit_n
            or (tf_tight - tf_slack) >= tooth_shear_limit_n
        ):
            tooth_jumped = True

        # Exact Newtonian force balance across n_belts loops
        f_belt_on_rear = float(n_belts) * (t_r - t_ret)
        f_belt_on_front = float(n_belts) * (t_ret - t_f)
        f_belt_on_load = float(n_belts) * (t_r - t_f)

        f_fric = f_fric_base * math.tanh(vl / v0)
        f_mot_r = force_per_amp_pair * iq_r
        f_mot_f = force_per_amp_pair * iq_f

        ar = (f_mot_r - f_belt_on_rear) / m_rot_pair
        af = (f_mot_f - f_belt_on_front) / m_rot_pair
        al = (f_belt_on_load - f_fric) / m_load
        al_hist[i] = al * 1e3

        vr += ar * dt
        vf += af * dt
        vl += al * dt
        xr += vr * dt
        xf += vf * dt
        xl += vl * dt

    min_r = float(np.min(t_r_slack_hist))
    min_f = float(np.min(t_f_slack_hist))
    min_ret = float(np.min(t_ret_hist))
    min_t = min(min_r, min_f, min_ret)
    max_t = float(max(np.max(t_r_tight_hist), np.max(t_f_tight_hist), np.max(t_ret_hist)))

    # Post-move ringing (peak-to-peak / 2 after t_move)
    settle_mask = t_grid >= t_move
    if np.any(settle_mask):
        x_settle = xl_hist[settle_mask]
        ring_um = float(0.5 * (np.max(x_settle) - np.min(x_settle)) * 1e3)
    else:
        ring_um = 0.0

    return NonlinearBeltResult(
        t_s=t_grid,
        x_load_mm=xl_hist,
        v_load_mm_s=vl_hist,
        a_load_mm_s2=al_hist,
        T_r_tight_n=t_r_tight_hist,
        T_r_slack_n=t_r_slack_hist,
        T_f_tight_n=t_f_tight_hist,
        T_f_slack_n=t_f_slack_hist,
        T_ret_n=t_ret_hist,
        iq_r_a=iq_r_hist,
        iq_f_a=iq_f_hist,
        chamber_temp_c=therm.chamber_temp_c,
        y_pos_mm=float(y_pos_mm),
        awd_drive_mode=mode,
        accel_mm_s2=float(accel_mm_s2),
        static_pretension_n=t0,
        thermal_tension_delta_n=therm.thermal_tension_delta_n,
        effective_freq_hz=f_eff,
        w_rear=w_r,
        w_front=w_f,
        min_tension_n=min_t,
        min_r_slack_n=min_r,
        min_f_slack_n=min_f,
        min_ret_n=min_ret,
        max_tension_n=max_t,
        max_tension_ratio=float(max_ratio),
        tooth_jump_ratio_limit=float(tooth_jump_ratio_limit),
        tooth_shear_limit_n=float(tooth_shear_limit_n),
        went_slack=bool(min_t <= 1e-6),
        tooth_jumped=bool(tooth_jumped),
        peak_iq_a=float(max(np.max(np.abs(iq_r_hist)), np.max(np.abs(iq_f_hist)))),
        post_move_ringing_um=ring_um,
    )


def _bisect_accel_threshold(
    params: PlantParams,
    cfg: NonlinearBeltConfig,
    *,
    y_pos_mm: float,
    chamber_temp_c: float,
    awd_drive_mode: str,
    predicate: Any,
    lo_mm_s2: float = 5_000.0,
    hi_mm_s2: float = 600_000.0,
    tol_mm_s2: float = 1_500.0,
    axis: str = "y",
) -> float:
    """Find the lowest acceleration where ``predicate(sim_result)`` becomes True."""
    # Disable motor current clamping during pure belt-limit search so we measure
    # the true belt slack / tooth-jump ceiling rather than hitting motor saturation early.
    belt_cfg = dataclasses.replace(cfg, enforce_motor_limits=False, settle_s=0.004)
    lo = float(lo_mm_s2)
    hi = float(hi_mm_s2)

    if predicate(
        simulate_nonlinear_belt(
            params,
            belt_cfg,
            accel_mm_s2=lo,
            y_pos_mm=y_pos_mm,
            chamber_temp_c=chamber_temp_c,
            awd_drive_mode=awd_drive_mode,
            axis=axis,
        )
    ):
        return lo

    # Expand upper bracket if needed (up to 1.5e6 mm/s^2)
    while hi < 1_500_000.0 and not predicate(
        simulate_nonlinear_belt(
            params,
            belt_cfg,
            accel_mm_s2=hi,
            y_pos_mm=y_pos_mm,
            chamber_temp_c=chamber_temp_c,
            awd_drive_mode=awd_drive_mode,
            axis=axis,
        )
    ):
        lo = hi
        hi *= 1.5

    for _ in range(14):
        if (hi - lo) <= tol_mm_s2:
            break
        mid = 0.5 * (lo + hi)
        res = simulate_nonlinear_belt(
            params,
            belt_cfg,
            accel_mm_s2=mid,
            y_pos_mm=y_pos_mm,
            chamber_temp_c=chamber_temp_c,
            awd_drive_mode=awd_drive_mode,
            axis=axis,
        )
        if predicate(res):
            hi = mid
        else:
            lo = mid
    return float(0.5 * (lo + hi))


def sweep_slack_envelope(
    params: PlantParams,
    temps_c: Sequence[float] = (25.0, 45.0, 60.0),
    *,
    config: NonlinearBeltConfig | None = None,
    y_positions_mm: Sequence[float] = (150.0, 15.0),
    awd_modes: Sequence[str] = ("equal_50_50", "span_weighted"),
    ref_accel_mm_s2: float = 140_000.0,
    axis: str = "y",
) -> SlackEnvelopeReport:
    """Sweep slack-onset & tooth-jump acceleration envelopes across temperature, Y, and AWD mode.

    Defaults compare bed center (``Y=150 mm``) vs. bed edge (``Y=15 mm``) and
    50/50 equal drive vs. span-weighted AWD across ``25 °C / 45 °C / 60 °C``,
    with reference minimum tension evaluated at ``140,000 mm/s^2``.
    """
    cfg = config or NonlinearBeltConfig()
    points: list[SlackEnvelopePoint] = []

    for t_c in temps_c:
        for y_mm in y_positions_mm:
            for mode in awd_modes:
                ref_res = simulate_nonlinear_belt(
                    params,
                    cfg,
                    accel_mm_s2=ref_accel_mm_s2,
                    y_pos_mm=y_mm,
                    chamber_temp_c=t_c,
                    awd_drive_mode=mode,
                    axis=axis,
                )
                jump_a = _bisect_accel_threshold(
                    params,
                    cfg,
                    y_pos_mm=y_mm,
                    chamber_temp_c=t_c,
                    awd_drive_mode=mode,
                    predicate=lambda r: r.tooth_jumped,
                    axis=axis,
                )
                slack_a = _bisect_accel_threshold(
                    params,
                    cfg,
                    y_pos_mm=y_mm,
                    chamber_temp_c=t_c,
                    awd_drive_mode=mode,
                    predicate=lambda r: r.min_tension_n <= 0.5,
                    lo_mm_s2=max(5_000.0, jump_a * 0.9),
                    axis=axis,
                )
                points.append(
                    SlackEnvelopePoint(
                        chamber_temp_c=float(t_c),
                        y_pos_mm=float(y_mm),
                        awd_drive_mode=str(mode),
                        static_pretension_n=ref_res.static_pretension_n,
                        thermal_tension_delta_n=ref_res.thermal_tension_delta_n,
                        effective_freq_hz=ref_res.effective_freq_hz,
                        w_rear=ref_res.w_rear,
                        w_front=ref_res.w_front,
                        ref_accel_mm_s2=float(ref_accel_mm_s2),
                        min_tension_at_ref_n=ref_res.min_tension_n,
                        slack_onset_accel_mm_s2=slack_a,
                        tooth_jump_accel_mm_s2=jump_a,
                    )
                )

    return SlackEnvelopeReport(
        printer_name=params.name,
        pretension_cold_n=float(cfg.pretension_n),
        belt_core=str(cfg.belt_core),
        ref_accel_mm_s2=float(ref_accel_mm_s2),
        points=points,
    )

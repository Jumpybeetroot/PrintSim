"""Coupled 2D CoreXY open-loop stepper & unified FOC physical plant for SIL testing.

Provides a fast, physics-based 2D CoreXY (A = x + y, B = x - y) plant supporting:
  1. ``open_loop_stepper``: Standard TMC2209 / TMC5160 2WD or AWD open-loop hybrid
     stepper drives with speed-derated two-phase phasor pull-out torque
     ``tau_avail(omega)``, sinusoidal electromagnetic restoring torque
     ``tau_avail(omega) * sin(p * (theta_cmd - theta_rot))``, back-EMF + hysteresis
     electromagnetic damping, 4x full-step detent ripple, and 90 deg electrical
     pull-out missed-step detection.
  2. ``foc_closed_loop``: Coupled 2D CoreXY TMC4671 impedance-matched FOC drive
     with quantized ABN encoders, current saturation, and rigid-body feedforward.

Both drive modes share the same Kelvin-Voigt belt springs (with optional CoreXY
bed-position spatial stiffness modulation), Coulomb rail friction + localized
hotspot/nozzle-strike fault injection, and optional 2nd structural frame mode.

All internal solver dynamics run in strict SI units (m, kg, s, N, rad, rad/s, N*m).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from .plant import FaultConfig, PlantParams


@dataclasses.dataclass
class StepperDriveParams:
    """Open-loop hybrid stepper motor & driver parameters (strict SI)."""

    name: str = "LDO-42STH48-2504AC"
    holding_torque_nm: float = 0.55
    pole_pairs: int = 50  # 1.8 deg hybrid stepper = 50 pole pairs
    rotor_inertia_kg_m2: float = 8.2e-6
    r_phase_ohm: float = 1.2
    l_phase_h: float = 1.6e-3
    v_bus_v: float = 48.0
    i_rms_a: float = 2.0
    detent_torque_nm: float = 0.015  # 4x full-step detent / cogging ripple
    microsteps: int = 16
    motors_per_belt: int = 2  # 1 for 2WD, 2 for AWD
    em_damping_scale: float = 1.0

    @classmethod
    def from_printer_spec(cls, spec: Any) -> "StepperDriveParams":
        """Hydrate open-loop stepper parameters from a PrintSim ``PrinterSpec``.

        Reads ``spec.kinematics.xy_stepper`` (with fallback to ``spec.kinematics.stepper``),
        bus voltage from ``stepper.supply_voltage_v`` / ``spec.kinematics.supply_voltage_v``,
        and 2WD/AWD motor count from ``spec.gantry.drive_mode``.
        """
        kin = getattr(spec, "kinematics", None)
        stepper = getattr(kin, "xy_stepper", None)
        if stepper is None:
            stepper = getattr(kin, "stepper", None)

        gantry = getattr(spec, "gantry", None)
        drive_mode = str(getattr(gantry, "drive_mode", "2wd") or "2wd").lower()
        motors_per_belt = 2 if drive_mode == "awd" else 1

        name = cls.name
        holding_torque_nm = cls.holding_torque_nm
        pole_pairs = cls.pole_pairs
        rotor_inertia_kg_m2 = cls.rotor_inertia_kg_m2
        r_phase_ohm = cls.r_phase_ohm
        l_phase_h = cls.l_phase_h
        v_bus_v = float(getattr(kin, "supply_voltage_v", 0.0) or 0.0)
        i_rms_a = cls.i_rms_a
        detent_torque_nm = cls.detent_torque_nm

        if stepper is not None:
            name = str(getattr(stepper, "name", name) or name)
            run_i = getattr(stepper, "run_current_a", None)
            rated_i = getattr(stepper, "rated_current_a", None)
            if run_i is not None and float(run_i) > 0.0:
                i_rms_a = float(run_i)
            elif rated_i is not None and float(rated_i) > 0.0:
                i_rms_a = float(rated_i)

            eff_ht = getattr(stepper, "effective_holding_torque_nm", None)
            raw_ht = getattr(stepper, "holding_torque_nm", None)
            if eff_ht is not None and float(eff_ht) > 0.0:
                holding_torque_nm = float(eff_ht)
            elif raw_ht is not None and float(raw_ht) > 0.0:
                if run_i is not None and rated_i is not None and float(rated_i) > 0.0:
                    ratio = float(run_i) / float(rated_i)
                    holding_torque_nm = float(raw_ht) * min(ratio, 1.3)
                else:
                    holding_torque_nm = float(raw_ht)

            pp = getattr(stepper, "pole_pairs", None)
            steps_rev = getattr(stepper, "steps_per_rev", None)
            if pp is not None and float(pp) > 0.0:
                pole_pairs = int(round(float(pp)))
            elif steps_rev is not None and int(steps_rev) > 0:
                pole_pairs = max(1, int(round(int(steps_rev) / 4.0)))

            j_si = getattr(stepper, "rotor_inertia_kg_m2", None)
            j_gcm2 = getattr(stepper, "rotor_inertia_g_cm2", None)
            if j_si is not None and float(j_si) > 0.0:
                rotor_inertia_kg_m2 = float(j_si)
            elif j_gcm2 is not None and float(j_gcm2) > 0.0:
                rotor_inertia_kg_m2 = float(j_gcm2) * 1e-7

            r_val = getattr(stepper, "phase_resistance_ohm", None)
            if r_val is not None and float(r_val) > 0.0:
                r_phase_ohm = float(r_val)

            l_mh = getattr(stepper, "inductance_mh", None)
            if l_mh is None:
                l_mh = getattr(stepper, "phase_inductance_mh", None)
            if l_mh is not None and float(l_mh) > 0.0:
                l_phase_h = float(l_mh) * 1e-3

            st_vbus = getattr(stepper, "supply_voltage_v", None)
            if st_vbus is not None and float(st_vbus) > 0.0:
                v_bus_v = float(st_vbus)

            # Detent torque is ~2.7% of rated holding torque for hybrid NEMA 17 steppers
            ref_ht = float(raw_ht) if (raw_ht is not None and float(raw_ht) > 0.0) else holding_torque_nm
            detent_torque_nm = max(0.005, round(0.027 * ref_ht, 5))

        if v_bus_v <= 0.0:
            v_bus_v = cls.v_bus_v

        return cls(
            name=name,
            holding_torque_nm=holding_torque_nm,
            pole_pairs=pole_pairs,
            rotor_inertia_kg_m2=rotor_inertia_kg_m2,
            r_phase_ohm=r_phase_ohm,
            l_phase_h=l_phase_h,
            v_bus_v=v_bus_v,
            i_rms_a=i_rms_a,
            detent_torque_nm=detent_torque_nm,
            motors_per_belt=motors_per_belt,
        )

    def available_torque_nm(self, omega_rad_s: float) -> float:
        """Speed-derated pull-out torque (N*m) from two-phase phasor voltage limit.

        Solves the constant-current chopper / voltage-limited phasor boundary:
            (R * I_q + K_e * |omega|)^2 + (p * |omega| * L * I_q)^2 = V_eff^2
        where I_pk = sqrt(2) * I_rms, K_e = T_hold / I_pk, and V_eff = 0.90 * V_bus.
        """
        t_hold = max(float(self.holding_torque_nm), 0.0)
        if t_hold <= 0.0:
            return 0.0

        omega = abs(float(omega_rad_s))
        i_pk = math.sqrt(2.0) * max(float(self.i_rms_a), 1e-6)
        k_e = t_hold / i_pk
        v_bemf = k_e * omega
        x_l = float(self.pole_pairs) * omega * max(float(self.l_phase_h), 0.0)
        r_ohm = max(float(self.r_phase_ohm), 1e-4)
        v_eff = max(0.90 * float(self.v_bus_v), 1.0)

        if math.hypot(r_ohm * i_pk + v_bemf, x_l * i_pk) <= v_eff:
            return t_hold
        if v_bemf >= v_eff:
            return 0.0

        z2 = r_ohm * r_ohm + x_l * x_l
        disc = (r_ohm * v_bemf) ** 2 + z2 * (v_eff * v_eff - v_bemf * v_bemf)
        i_q = (-r_ohm * v_bemf + math.sqrt(max(0.0, disc))) / max(z2, 1e-12)
        ratio = max(0.0, min(1.0, i_q / i_pk))
        return t_hold * ratio


@dataclasses.dataclass
class Stepper2DSimResult:
    """Outputs of a coupled 2D CoreXY open-loop stepper or closed-loop FOC run."""

    t_s: np.ndarray
    x_load_mm: np.ndarray
    y_load_mm: np.ndarray
    vx_load_mm_s: np.ndarray
    vy_load_mm_s: np.ndarray
    x_cmd_mm: np.ndarray
    y_cmd_mm: np.ndarray
    max_electrical_lag_deg: float
    peak_torque_util_pct: float
    missed_step_detected: bool
    peak_frame_mode_um: float
    max_tracking_err_um: float
    drive_mode: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary dictionary of key simulation KPIs."""
        duration_s = float(self.t_s[-1] - self.t_s[0]) if len(self.t_s) > 1 else 0.0
        return {
            "drive_mode": str(self.drive_mode),
            "n_samples": int(len(self.t_s)),
            "duration_s": round(duration_s, 6),
            "max_electrical_lag_deg": round(float(self.max_electrical_lag_deg), 3),
            "peak_torque_util_pct": round(float(self.peak_torque_util_pct), 2),
            "missed_step_detected": bool(self.missed_step_detected),
            "peak_frame_mode_um": round(float(self.peak_frame_mode_um), 3),
            "max_tracking_err_um": round(float(self.max_tracking_err_um), 3),
        }


def _default_stepper_from_plant(params: PlantParams) -> StepperDriveParams:
    """Construct a physically consistent default StepperDriveParams from PlantParams."""
    i_rms = max(params.i_peak_max_a / math.sqrt(2.0), 0.5)
    t_hold = max(params.kt_peak_nm_per_a * params.i_peak_max_a, 0.1)
    return StepperDriveParams(
        name=f"{params.name} Stepper",
        holding_torque_nm=t_hold,
        pole_pairs=50,
        rotor_inertia_kg_m2=params.rotor_inertia_kg_m2,
        r_phase_ohm=params.r_phase_ohm,
        l_phase_h=params.l_phase_h,
        v_bus_v=params.v_bus_usable_v / 0.92,
        i_rms_a=i_rms,
        detent_torque_nm=max(0.005, 0.027 * t_hold),
        motors_per_belt=params.motors_per_belt,
    )


def _prepare_sim_grid(
    t_s: np.ndarray,
    x_cmd_mm: np.ndarray,
    y_cmd_mm: np.ndarray,
    dt_sim: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate input command trajectory onto a uniform fine simulation grid (SI)."""
    t_in = np.asarray(t_s, dtype=float)
    x_in_mm = np.asarray(x_cmd_mm, dtype=float)
    y_in_mm = np.asarray(y_cmd_mm, dtype=float)
    if len(t_in) < 2:
        raise ValueError("t_s must contain at least 2 samples")
    if len(x_in_mm) != len(t_in) or len(y_in_mm) != len(t_in):
        raise ValueError("t_s, x_cmd_mm, and y_cmd_mm must have identical lengths")

    t0 = float(t_in[0])
    t1 = float(t_in[-1])
    if t1 <= t0:
        raise ValueError("t_s must be strictly increasing")

    n_steps = max(2, int(math.ceil((t1 - t0) / dt_sim)) + 1)
    t_sim = np.linspace(t0, t1, n_steps, dtype=float)
    x_sim_m = np.interp(t_sim, t_in, x_in_mm) * 1e-3
    y_sim_m = np.interp(t_sim, t_in, y_in_mm) * 1e-3
    return t_in, x_in_mm, y_in_mm, t_sim, x_sim_m, y_sim_m


def _spatial_stiffness_factors(
    x_m: float,
    y_m: float,
    x_min_m: float,
    x_span_m: float,
    y_min_m: float,
    y_span_m: float,
) -> tuple[float, float]:
    """CoreXY belt-span stiffness modulation across the bed (center=1.0, edges/corners +3.5%..+5.5%).

    In a CoreXY parallel-span loop (k ~ 1/L_1 + 1/L_2), total stiffness is minimized
    at the bed center (L_1 = L_2 = L/2) and increases toward the edges and corners
    where one branch shortens.
    """
    ux = (x_m - x_min_m) / x_span_m
    if ux < 0.0:
        ux = 0.0
    elif ux > 1.0:
        ux = 1.0
    uy = (y_m - y_min_m) / y_span_m
    if uy < 0.0:
        uy = 0.0
    elif uy > 1.0:
        uy = 1.0
    dx = 2.0 * ux - 1.0
    dy = 2.0 * uy - 1.0
    dx2 = dx * dx
    dy2 = dy * dy
    sx = 1.0 + 0.035 * dx2 + 0.015 * dy2
    sy = 1.0 + 0.040 * dy2 + 0.015 * dx2
    return sx, sy


def simulate_2d_open_loop_stepper_plant(
    params: PlantParams,
    t_s: np.ndarray,
    x_cmd_mm: np.ndarray,
    y_cmd_mm: np.ndarray,
    *,
    stepper: StepperDriveParams | None = None,
    faults: FaultConfig | None = None,
    df_x_frac: float = 0.0,
    df_y_frac: float = 0.0,
    spatial_stiffness: bool = True,
    dt_sim_s: float | None = None,
) -> Stepper2DSimResult:
    """Simulate a coupled 2D CoreXY open-loop stepper + Kelvin-Voigt belt plant.

    Integrates Belt A (x + y) and Belt B (x - y) stepper rotors with sinusoidal
    electromagnetic restoring torque ``tau_avail(omega) * sin(p * (theta_cmd - theta_rot))``,
    back-EMF + hysteresis electromagnetic damping, and 4x full-step detent ripple,
    coupled through Kelvin-Voigt belt springs to X/Y gantry masses with Coulomb
    rail friction and optional 2nd structural frame mode.
    """
    st = stepper if stepper is not None else _default_stepper_from_plant(params)
    flt = faults if faults is not None else FaultConfig()

    # Select fast, numerically stable integration timestep (default 10 kHz, or 20 kHz for very stiff rotors)
    p = float(st.pole_pairs)
    t_hold = max(float(st.holding_torque_nm), 1e-6)
    j_r = max(float(st.rotor_inertia_kg_m2), 1e-9)
    omega_em = math.sqrt(p * t_hold / j_r)
    if dt_sim_s is None:
        dt_target = 5e-5 if omega_em > 4000.0 else 1e-4
    else:
        dt_target = max(float(dt_sim_s), 1e-6)

    t_in, x_in_mm, y_in_mm, t_sim, x_sim_m, y_sim_m = _prepare_sim_grid(
        t_s, x_cmd_mm, y_cmd_mm, dt_target
    )
    n = len(t_sim)
    dt = float(t_sim[1] - t_sim[0])

    # CoreXY belt command trajectories and velocities
    sa_cmd = x_sim_m + y_sim_m
    sb_cmd = x_sim_m - y_sim_m
    va_cmd = np.gradient(sa_cmd, dt)
    vb_cmd = np.gradient(sb_cmd, dt)

    # Belt Kelvin-Voigt parameters (with optional frequency mismatch)
    fx_true = max(params.f_x_hz * (1.0 + df_x_frac + flt.df_frac), 1.0)
    fy_true = max(params.f_y_hz * (1.0 + df_y_frac + flt.df_frac), 1.0)
    wx = 2.0 * math.pi * fx_true
    wy = 2.0 * math.pi * fy_true
    mx = max(params.m_x_kg, 1e-4)
    my = max(params.m_y_kg, 1e-4)
    kx0 = mx * wx * wx
    cx0 = 2.0 * params.zeta_x * mx * wx
    ky0 = my * wy * wy
    cy0 = 2.0 * params.zeta_y * my * wy

    # Motor / rotor constants
    r_p = max(params.pulley_radius_m, 1e-4)
    inv_rp = 1.0 / r_p
    n_mot = float(max(st.motors_per_belt, 1))
    m_rot_belt = n_mot * j_r / (r_p * r_p)
    inv_m_rot_belt = 1.0 / m_rot_belt
    inv_mx = 1.0 / mx
    inv_my = 1.0 / my

    i_pk = math.sqrt(2.0) * max(float(st.i_rms_a), 1e-6)
    k_e = t_hold / i_pk
    r_ohm = max(float(st.r_phase_ohm), 1e-4)
    l_h = max(float(st.l_phase_h), 0.0)
    v_eff = max(0.90 * float(st.v_bus_v), 1.0)
    v_eff2 = v_eff * v_eff
    tau_e = l_h / r_ohm

    # Baseline mechanical + microstepping hysteresis damping + back-EMF damping
    b_crit = 2.0 * math.sqrt(p * t_hold * j_r)
    b_mech = 0.08 * b_crit
    b_bemf_base = 0.25 * (k_e * k_e) / r_ohm
    damp_scale = max(float(st.em_damping_scale), 0.0)
    t_detent = float(st.detent_torque_nm)
    four_p = 4.0 * p

    # Fault & friction parameters
    f_fric_base = params.rail_friction_n if flt.rail_friction_n is None else flt.rail_friction_n
    v0 = max(params.rail_friction_v0_m_s, 1e-6)
    hotspot_range = flt.hotspot_y_range_mm
    hotspot_extra = flt.hotspot_extra_n
    strike_t0 = flt.nozzle_strike_t_s
    strike_t1 = (strike_t0 + flt.nozzle_strike_dur_s) if strike_t0 is not None else -1.0
    strike_force = flt.nozzle_strike_force_n
    cog_tau_extra = k_e * (flt.cogging_50x_ma * 1e-3)
    # AWD rear-bias fault: internal opposing front/rear preload on the SAME belt loop
    # (zero net external force on the toolhead; has zero effect on 2WD where n_mot < 2).
    # For two motors with static phase offset +/-dte_bias:
    #   sin(te + dte_bias) + sin(te - dte_bias) = 2 * cos(dte_bias) * sin(te)
    # so peak torque headroom scales by cos(dte_bias) and the overloaded motor's lag is |te| + dte_bias.
    if n_mot >= 2.0 and flt.awd_rear_bias_ma != 0.0:
        bias_ratio = min(abs(flt.awd_rear_bias_ma * 1e-3) / max(i_pk, 1e-6), 0.999)
        dte_bias = math.asin(bias_ratio)
        cos_dte_bias = math.cos(dte_bias)
    else:
        dte_bias = 0.0
        cos_dte_bias = 1.0

    # Spatial stiffness bounds
    x_min_m = params.x_min_mm * 1e-3
    x_span_m = max((params.x_max_mm - params.x_min_mm) * 1e-3, 1e-3)
    y_min_m = params.y_min_mm * 1e-3
    y_span_m = max((params.y_max_mm - params.y_min_mm) * 1e-3, 1e-3)

    # Optional 2nd structural/frame modal oscillator
    use_frame_mode = (
        params.frame_mode_freq_hz > 0.0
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
    sa = float(sa_cmd[0])
    sb = float(sb_cmd[0])
    xl = 0.5 * (sa + sb)
    yl = 0.5 * (sa - sb)
    va = float(va_cmd[0])
    vb = float(vb_cmd[0])
    vxl = 0.5 * (va + vb)
    vyl = 0.5 * (va - vb)

    xl_hist = np.empty(n, dtype=float)
    yl_hist = np.empty(n, dtype=float)
    vxl_hist = np.empty(n, dtype=float)
    vyl_hist = np.empty(n, dtype=float)

    max_theta_e_rad = 0.0
    peak_util = 0.0
    missed_step = False
    max_err_m = 0.0
    half_pi = 0.5 * math.pi
    math_sin = math.sin
    math_tanh = math.tanh
    math_hypot = math.hypot
    math_sqrt = math.sqrt

    for i in range(n):
        ti = float(t_sim[i])
        x_tot = xl + xf
        y_tot = yl + yf
        xl_hist[i] = x_tot
        yl_hist[i] = y_tot
        vxl_hist[i] = vxl + vxf
        vyl_hist[i] = vyl + vyf

        err_m = math_hypot(x_tot - float(x_sim_m[i]), y_tot - float(y_sim_m[i]))
        if err_m > max_err_m:
            max_err_m = err_m

        # Rotor mechanical states
        th_a = sa * inv_rp
        th_b = sb * inv_rp
        w_a = va * inv_rp
        w_b = vb * inv_rp
        th_a_cmd = float(sa_cmd[i]) * inv_rp
        th_b_cmd = float(sb_cmd[i]) * inv_rp
        w_a_cmd = float(va_cmd[i]) * inv_rp
        w_b_cmd = float(vb_cmd[i]) * inv_rp

        # Electrical angle errors (rad); on AWD with rear-bias preload, the overloaded motor sees |te| + dte_bias
        te_a = p * (th_a_cmd - th_a)
        te_b = p * (th_b_cmd - th_b)
        abs_te_a = abs(te_a) + dte_bias
        abs_te_b = abs(te_b) + dte_bias
        te_max = abs_te_a if abs_te_a >= abs_te_b else abs_te_b
        if te_max > max_theta_e_rad:
            max_theta_e_rad = te_max
        if te_max > half_pi:
            missed_step = True

        # Inline speed-derated pull-out torque for Belt A
        wa_abs = abs(w_a)
        e_a = k_e * wa_abs
        xl_a = p * wa_abs * l_h
        if math_hypot(r_ohm * i_pk + e_a, xl_a * i_pk) <= v_eff:
            t_avail_a = t_hold
        elif e_a >= v_eff:
            t_avail_a = 0.0
        else:
            z2_a = r_ohm * r_ohm + xl_a * xl_a
            disc_a = (r_ohm * e_a) ** 2 + z2_a * (v_eff2 - e_a * e_a)
            iq_a = (-r_ohm * e_a + math_sqrt(disc_a if disc_a > 0.0 else 0.0)) / z2_a
            r_a = iq_a / i_pk
            t_avail_a = t_hold * (1.0 if r_a > 1.0 else (0.0 if r_a < 0.0 else r_a))

        # Inline speed-derated pull-out torque for Belt B
        wb_abs = abs(w_b)
        e_b = k_e * wb_abs
        xl_b = p * wb_abs * l_h
        if math_hypot(r_ohm * i_pk + e_b, xl_b * i_pk) <= v_eff:
            t_avail_b = t_hold
        elif e_b >= v_eff:
            t_avail_b = 0.0
        else:
            z2_b = r_ohm * r_ohm + xl_b * xl_b
            disc_b = (r_ohm * e_b) ** 2 + z2_b * (v_eff2 - e_b * e_b)
            iq_b = (-r_ohm * e_b + math_sqrt(disc_b if disc_b > 0.0 else 0.0)) / z2_b
            r_b = iq_b / i_pk
            t_avail_b = t_hold * (1.0 if r_b > 1.0 else (0.0 if r_b < 0.0 else r_b))

        sin_a = math_sin(te_a)
        sin_b = math_sin(te_b)

        util_a = 100.0 if abs_te_a >= half_pi else abs(math_sin(abs_te_a)) * 100.0
        util_b = 100.0 if abs_te_b >= half_pi else abs(math_sin(abs_te_b)) * 100.0
        if util_a > peak_util:
            peak_util = util_a
        if util_b > peak_util:
            peak_util = util_b

        # Electromagnetic damping (back-EMF + hysteresis) opposing relative velocity
        wt_a = p * wa_abs * tau_e
        wt_b = p * wb_abs * tau_e
        b_a = damp_scale * (b_mech + b_bemf_base / (1.0 + wt_a * wt_a))
        b_b = damp_scale * (b_mech + b_bemf_base / (1.0 + wt_b * wt_b))

        tau_a = t_avail_a * cos_dte_bias * sin_a - b_a * (w_a - w_a_cmd)
        tau_b = t_avail_b * cos_dte_bias * sin_b - b_b * (w_b - w_b_cmd)

        if t_detent != 0.0:
            tau_a -= t_detent * math_sin(four_p * th_a)
            tau_b -= t_detent * math_sin(four_p * th_b)
        if cog_tau_extra != 0.0:
            tau_a -= cog_tau_extra * math_sin(p * th_a)
            tau_b -= cog_tau_extra * math_sin(p * th_b)

        f_mot_a = n_mot * tau_a * inv_rp
        f_mot_b = n_mot * tau_b * inv_rp

        # CoreXY drive point & Kelvin-Voigt belt springs
        xm = 0.5 * (sa + sb)
        ym = 0.5 * (sa - sb)
        vxm = 0.5 * (va + vb)
        vym = 0.5 * (va - vb)

        if spatial_stiffness:
            sf_x, sf_y = _spatial_stiffness_factors(xl, yl, x_min_m, x_span_m, y_min_m, y_span_m)
            kx = kx0 * sf_x
            ky = ky0 * sf_y
            cx = cx0 * math_sqrt(sf_x)
            cy = cy0 * math_sqrt(sf_y)
        else:
            kx = kx0
            ky = ky0
            cx = cx0
            cy = cy0

        f_belt_x = kx * (xm - xl) + cx * (vxm - vxl)
        f_belt_y = ky * (ym - yl) + cy * (vym - vyl)

        # Virtual work projection of X/Y belt forces onto Belt A and Belt B
        f_belt_a = 0.5 * (f_belt_x + f_belt_y)
        f_belt_b = 0.5 * (f_belt_x - f_belt_y)

        # Coulomb rail friction + optional localized Y hotspot
        f_drag_y = f_fric_base
        if hotspot_range is not None:
            y_mm = yl * 1e3
            if hotspot_range[0] <= y_mm <= hotspot_range[1]:
                f_drag_y += hotspot_extra
        f_fric_x = f_fric_base * math_tanh(vxl / v0)
        f_fric_y = f_drag_y * math_tanh(vyl / v0)

        # Optional external nozzle-strike blocking force
        f_strike_x = 0.0
        f_strike_y = 0.0
        if strike_t0 is not None and strike_t0 <= ti <= strike_t1:
            spd = math_hypot(vxl, vyl)
            if spd > 1e-6:
                f_strike_x = strike_force * (vxl / spd)
                f_strike_y = strike_force * (vyl / spd)
            else:
                f_strike_y = strike_force

        # Symplectic Euler update
        aa = (f_mot_a - f_belt_a) * inv_m_rot_belt
        ab = (f_mot_b - f_belt_b) * inv_m_rot_belt
        axl = (f_belt_x - f_fric_x - f_strike_x) * inv_mx
        ayl = (f_belt_y - f_fric_y - f_strike_y) * inv_my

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
            f_mag = math_hypot(xf, yf)
            if f_mag > frame_peak_m:
                frame_peak_m = f_mag

    # Interpolate outputs back onto the caller's time grid (mm and mm/s)
    x_out_mm = np.interp(t_in, t_sim, xl_hist) * 1e3
    y_out_mm = np.interp(t_in, t_sim, yl_hist) * 1e3
    vx_out_mm_s = np.interp(t_in, t_sim, vxl_hist) * 1e3
    vy_out_mm_s = np.interp(t_in, t_sim, vyl_hist) * 1e3

    return Stepper2DSimResult(
        t_s=t_in,
        x_load_mm=x_out_mm,
        y_load_mm=y_out_mm,
        vx_load_mm_s=vx_out_mm_s,
        vy_load_mm_s=vy_out_mm_s,
        x_cmd_mm=x_in_mm,
        y_cmd_mm=y_in_mm,
        max_electrical_lag_deg=math.degrees(max_theta_e_rad),
        peak_torque_util_pct=peak_util,
        missed_step_detected=missed_step,
        peak_frame_mode_um=frame_peak_m * 1e6,
        max_tracking_err_um=max_err_m * 1e6,
        drive_mode="open_loop_stepper",
    )


def _simulate_2d_foc_closed_loop_plant(
    params: PlantParams,
    t_s: np.ndarray,
    x_cmd_mm: np.ndarray,
    y_cmd_mm: np.ndarray,
    *,
    faults: FaultConfig | None = None,
    df_x_frac: float = 0.0,
    df_y_frac: float = 0.0,
    spatial_stiffness: bool = True,
    dt_sim_s: float | None = None,
    seed: int = 42,
) -> Stepper2DSimResult:
    """Simulate a coupled 2D CoreXY TMC4671 FOC + Kelvin-Voigt belt + frame-mode plant."""
    flt = faults if faults is not None else FaultConfig()
    if dt_sim_s is None:
        dt_target = 5e-5 if params.foc_vel_bw_hz > 300.0 else 1e-4
    else:
        dt_target = max(float(dt_sim_s), 1e-6)

    t_in, x_in_mm, y_in_mm, t_sim, x_sim_m, y_sim_m = _prepare_sim_grid(
        t_s, x_cmd_mm, y_cmd_mm, dt_target
    )
    n = len(t_sim)
    dt = float(t_sim[1] - t_sim[0])
    rng = np.random.default_rng(seed)

    # CoreXY belt references + rigid-body inertial feedforward
    sa_ref = x_sim_m + y_sim_m
    sb_ref = x_sim_m - y_sim_m
    va_ref = np.gradient(sa_ref, dt)
    vb_ref = np.gradient(sb_ref, dt)
    aa_ref = np.gradient(va_ref, dt)
    ab_ref = np.gradient(vb_ref, dt)
    ax_ref = 0.5 * (aa_ref + ab_ref)
    ay_ref = 0.5 * (aa_ref - ab_ref)

    fx_true = max(params.f_x_hz * (1.0 + df_x_frac + flt.df_frac), 1.0)
    fy_true = max(params.f_y_hz * (1.0 + df_y_frac + flt.df_frac), 1.0)
    wx = 2.0 * math.pi * fx_true
    wy = 2.0 * math.pi * fy_true
    mx = max(params.m_x_kg, 1e-4)
    my = max(params.m_y_kg, 1e-4)
    kx0 = mx * wx * wx
    cx0 = 2.0 * params.zeta_x * mx * wx
    ky0 = my * wy * wy
    cy0 = 2.0 * params.zeta_y * my * wy

    r_p = max(params.pulley_radius_m, 1e-4)
    kt = max(params.kt_peak_nm_per_a, 1e-4)
    m_rot_motor = max(params.rotor_inertia_kg_m2, 1e-9) / (r_p * r_p)
    n_mot_belt = float(max(params.motors_per_belt, 1))
    m_rot_belt = n_mot_belt * m_rot_motor
    inv_m_rot_belt = 1.0 / m_rot_belt
    inv_mx = 1.0 / mx
    inv_my = 1.0 / my

    force_per_amp_motor = kt / r_p
    force_per_amp_belt = n_mot_belt * force_per_amp_motor

    # Impedance-matched TMC4671 velocity/position cascade
    kp_v = m_rot_motor * (2.0 * math.pi * params.foc_vel_bw_hz) / force_per_amp_motor
    kp_p = 2.0 * math.pi * (params.foc_vel_bw_hz / 4.0)
    rot_m = max(params.rotation_distance_mm * 1e-3, 1e-4)
    enc_m = rot_m / float(max(params.encoder_counts_per_rev, 1))
    inv_enc_m = 1.0 / enc_m
    i_max = max(params.i_peak_max_a, 0.1)

    iqa_ff = (m_rot_belt * aa_ref + 0.5 * (mx * ax_ref + my * ay_ref)) / force_per_amp_belt
    iqb_ff = (m_rot_belt * ab_ref + 0.5 * (mx * ax_ref - my * ay_ref)) / force_per_amp_belt

    f_fric_base = params.rail_friction_n if flt.rail_friction_n is None else flt.rail_friction_n
    v0 = max(params.rail_friction_v0_m_s, 1e-6)
    hotspot_range = flt.hotspot_y_range_mm
    hotspot_extra = flt.hotspot_extra_n
    strike_t0 = flt.nozzle_strike_t_s
    strike_t1 = (strike_t0 + flt.nozzle_strike_dur_s) if strike_t0 is not None else -1.0
    strike_force = flt.nozzle_strike_force_n
    cog_a = flt.cogging_50x_ma * 1e-3
    cog_phase_scale = 2.0 * math.pi * 50.0 / rot_m
    # AWD rear-bias fault: opposing front/rear current preload on the same belt loop
    # (zero net force when unsaturated; zero effect on 2WD where n_mot_belt < 2).
    i_bias_awd = (flt.awd_rear_bias_ma * 1e-3) if n_mot_belt >= 2.0 else 0.0

    x_min_m = params.x_min_mm * 1e-3
    x_span_m = max((params.x_max_mm - params.x_min_mm) * 1e-3, 1e-3)
    y_min_m = params.y_min_mm * 1e-3
    y_span_m = max((params.y_max_mm - params.y_min_mm) * 1e-3, 1e-3)

    use_frame_mode = (
        params.frame_mode_freq_hz > 0.0
        and (params.frame_mode_share_x > 0.0 or params.frame_mode_share_y > 0.0)
    )
    wf = 2.0 * math.pi * params.frame_mode_freq_hz
    wf2 = wf * wf
    two_zf_wf = 2.0 * params.frame_mode_damping * wf
    share_fx = params.frame_mode_share_x
    share_fy = params.frame_mode_share_y
    xf = yf = vxf = vyf = 0.0
    frame_peak_m = 0.0

    sa = float(sa_ref[0])
    sb = float(sb_ref[0])
    xl = 0.5 * (sa + sb)
    yl = 0.5 * (sa - sb)
    va = float(va_ref[0])
    vb = float(vb_ref[0])
    vxl = 0.5 * (va + vb)
    vyl = 0.5 * (va - vb)

    xl_hist = np.empty(n, dtype=float)
    yl_hist = np.empty(n, dtype=float)
    vxl_hist = np.empty(n, dtype=float)
    vyl_hist = np.empty(n, dtype=float)
    noise_a_arr = rng.normal(0.0, params.adc_noise_rms_a, n) if params.adc_noise_rms_a > 0.0 else np.zeros(n)
    noise_b_arr = rng.normal(0.0, params.adc_noise_rms_a, n) if params.adc_noise_rms_a > 0.0 else np.zeros(n)

    peak_iq = 0.0
    max_err_m = 0.0
    math_sin = math.sin
    math_tanh = math.tanh
    math_hypot = math.hypot
    math_sqrt = math.sqrt

    for i in range(n):
        ti = float(t_sim[i])
        x_tot = xl + xf
        y_tot = yl + yf
        xl_hist[i] = x_tot
        yl_hist[i] = y_tot
        vxl_hist[i] = vxl + vxf
        vyl_hist[i] = vyl + vyf

        err_m = math_hypot(x_tot - float(x_sim_m[i]), y_tot - float(y_sim_m[i]))
        if err_m > max_err_m:
            max_err_m = err_m

        sa_q = round(sa * inv_enc_m) * enc_m
        sb_q = round(sb * inv_enc_m) * enc_m

        v_cmd_a = float(va_ref[i]) + kp_p * (float(sa_ref[i]) - sa_q)
        v_cmd_b = float(vb_ref[i]) + kp_p * (float(sb_ref[i]) - sb_q)
        iq_a = float(iqa_ff[i]) + kp_v * (v_cmd_a - va) + float(noise_a_arr[i])
        iq_b = float(iqb_ff[i]) + kp_v * (v_cmd_b - vb) + float(noise_b_arr[i])

        if i_bias_awd != 0.0:
            # AWD opposing front/rear preload on the same belt loop: zero net push when
            # unsaturated, reduces headroom when the overloaded motor clips at +/-i_max.
            iq_a_f = iq_a + i_bias_awd
            iq_a_r = iq_a - i_bias_awd
            iq_b_f = iq_b + i_bias_awd
            iq_b_r = iq_b - i_bias_awd
            if iq_a_f > i_max:
                iq_a_f = i_max
            elif iq_a_f < -i_max:
                iq_a_f = -i_max
            if iq_a_r > i_max:
                iq_a_r = i_max
            elif iq_a_r < -i_max:
                iq_a_r = -i_max
            if iq_b_f > i_max:
                iq_b_f = i_max
            elif iq_b_f < -i_max:
                iq_b_f = -i_max
            if iq_b_r > i_max:
                iq_b_r = i_max
            elif iq_b_r < -i_max:
                iq_b_r = -i_max
            iq_a = 0.5 * (iq_a_f + iq_a_r)
            iq_b = 0.5 * (iq_b_f + iq_b_r)
            iq_abs = max(abs(iq_a_f), abs(iq_a_r), abs(iq_b_f), abs(iq_b_r))
        else:
            if iq_a > i_max:
                iq_a = i_max
            elif iq_a < -i_max:
                iq_a = -i_max
            if iq_b > i_max:
                iq_b = i_max
            elif iq_b < -i_max:
                iq_b = -i_max
            iq_abs = abs(iq_a) if abs(iq_a) >= abs(iq_b) else abs(iq_b)
        if iq_abs > peak_iq:
            peak_iq = iq_abs

        xm = 0.5 * (sa + sb)
        ym = 0.5 * (sa - sb)
        vxm = 0.5 * (va + vb)
        vym = 0.5 * (va - vb)

        if spatial_stiffness:
            sf_x, sf_y = _spatial_stiffness_factors(xl, yl, x_min_m, x_span_m, y_min_m, y_span_m)
            kx = kx0 * sf_x
            ky = ky0 * sf_y
            cx = cx0 * math_sqrt(sf_x)
            cy = cy0 * math_sqrt(sf_y)
        else:
            kx = kx0
            ky = ky0
            cx = cx0
            cy = cy0

        f_belt_x = kx * (xm - xl) + cx * (vxm - vxl)
        f_belt_y = ky * (ym - yl) + cy * (vym - vyl)

        f_belt_a = 0.5 * (f_belt_x + f_belt_y)
        f_belt_b = 0.5 * (f_belt_x - f_belt_y)

        f_drag_y = f_fric_base
        if hotspot_range is not None:
            y_mm = yl * 1e3
            if hotspot_range[0] <= y_mm <= hotspot_range[1]:
                f_drag_y += hotspot_extra
        f_fric_x = f_fric_base * math_tanh(vxl / v0)
        f_fric_y = f_drag_y * math_tanh(vyl / v0)

        f_strike_x = 0.0
        f_strike_y = 0.0
        if strike_t0 is not None and strike_t0 <= ti <= strike_t1:
            spd = math_hypot(vxl, vyl)
            if spd > 1e-6:
                f_strike_x = strike_force * (vxl / spd)
                f_strike_y = strike_force * (vyl / spd)
            else:
                f_strike_y = strike_force

        f_cog_a = force_per_amp_belt * cog_a * math_sin(cog_phase_scale * sa) if cog_a != 0.0 else 0.0
        f_cog_b = force_per_amp_belt * cog_a * math_sin(cog_phase_scale * sb) if cog_a != 0.0 else 0.0

        f_mot_a = force_per_amp_belt * iq_a - f_cog_a
        f_mot_b = force_per_amp_belt * iq_b - f_cog_b

        aa = (f_mot_a - f_belt_a) * inv_m_rot_belt
        ab = (f_mot_b - f_belt_b) * inv_m_rot_belt
        axl = (f_belt_x - f_fric_x - f_strike_x) * inv_mx
        ayl = (f_belt_y - f_fric_y - f_strike_y) * inv_my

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
            f_mag = math_hypot(xf, yf)
            if f_mag > frame_peak_m:
                frame_peak_m = f_mag

    x_out_mm = np.interp(t_in, t_sim, xl_hist) * 1e3
    y_out_mm = np.interp(t_in, t_sim, yl_hist) * 1e3
    vx_out_mm_s = np.interp(t_in, t_sim, vxl_hist) * 1e3
    vy_out_mm_s = np.interp(t_in, t_sim, vyl_hist) * 1e3

    return Stepper2DSimResult(
        t_s=t_in,
        x_load_mm=x_out_mm,
        y_load_mm=y_out_mm,
        vx_load_mm_s=vx_out_mm_s,
        vy_load_mm_s=vy_out_mm_s,
        x_cmd_mm=x_in_mm,
        y_cmd_mm=y_in_mm,
        max_electrical_lag_deg=0.0,
        peak_torque_util_pct=(peak_iq / i_max) * 100.0,
        missed_step_detected=False,
        peak_frame_mode_um=frame_peak_m * 1e6,
        max_tracking_err_um=max_err_m * 1e6,
        drive_mode="foc_closed_loop",
    )


def simulate_2d_trajectory_on_plant(
    params: PlantParams,
    t_s: np.ndarray,
    x_cmd_mm: np.ndarray,
    y_cmd_mm: np.ndarray,
    *,
    drive_type: str = "open_loop_stepper",
    stepper: StepperDriveParams | None = None,
    faults: FaultConfig | None = None,
    df_x_frac: float = 0.0,
    df_y_frac: float = 0.0,
    spatial_stiffness: bool = True,
    dt_sim_s: float | None = None,
) -> Stepper2DSimResult:
    """Unified 2D CoreXY trajectory simulator supporting open-loop steppers and FOC drives."""
    mode = str(drive_type).strip().lower()
    if mode == "open_loop_stepper":
        return simulate_2d_open_loop_stepper_plant(
            params,
            t_s,
            x_cmd_mm,
            y_cmd_mm,
            stepper=stepper,
            faults=faults,
            df_x_frac=df_x_frac,
            df_y_frac=df_y_frac,
            spatial_stiffness=spatial_stiffness,
            dt_sim_s=dt_sim_s,
        )
    if mode == "foc_closed_loop":
        return _simulate_2d_foc_closed_loop_plant(
            params,
            t_s,
            x_cmd_mm,
            y_cmd_mm,
            faults=faults,
            df_x_frac=df_x_frac,
            df_y_frac=df_y_frac,
            spatial_stiffness=spatial_stiffness,
            dt_sim_s=dt_sim_s,
        )
    raise ValueError(
        f"Unsupported drive_type={drive_type!r}; expected 'open_loop_stepper' or 'foc_closed_loop'"
    )

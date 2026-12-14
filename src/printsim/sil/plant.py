"""25 kHz coupled 4-motor AWD CoreXY + Kelvin-Voigt belt + 48 V TMC4671 physical plant.

Parameterized directly from any PrintSim `PrinterSpec` via `evaluate_printer()`
(exact modal frequencies/damping, moving X/Y masses, Ouroboros/stepper inertia,
electrical limits, and build volume), with a full fault-injection layer for
pre-hardware verification of Kalico's real host & C-ISR stack.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Generator
from typing import Any

import numpy as np


#: Default rotor-only 4:1 FOC velocity-loop bandwidth (Hz) for the 25 kHz SIL plant.
#: Unlike `mechatronics.py`'s decoupled 18:1 TMC4671 cascade (`servo_vel_bw_hz=450 Hz`,
#: `servo_pos_bw_hz=25 Hz` on total rotor+carriage inertia), the SIL plant uses a rotor-only
#: velocity gain (`m_rot * omega_v`) with `kp_p = omega_p` (default `omega_v / 4 = 45 Hz`) so
#: the position pole stays below the ~125 Hz belt mode and 1000-line encoder quantization noise
#: stays realistic. Set `foc_pos_bw_hz` explicitly to decouple the position loop.
SIL_FOC_DEFAULT_VEL_BW_HZ: float = 180.0


@dataclasses.dataclass
class PlantParams:
    """Physical plant parameters in strict SI (with explicit friendly-unit labels)."""

    name: str
    f_x_hz: float = 180.63
    zeta_x: float = 0.1042
    m_x_kg: float = 0.2036
    f_y_hz: float = 114.59
    zeta_y: float = 0.0657
    m_y_kg: float = 0.7124
    pulley_radius_m: float = 0.040 / (2.0 * math.pi)
    rotation_distance_mm: float = 40.0
    rotor_inertia_kg_m2: float = 8.2e-6
    kt_peak_nm_per_a: float = 0.1556
    r_phase_ohm: float = 0.78
    l_phase_h: float = 1.6e-3
    i_peak_max_a: float = 3.5
    v_bus_usable_v: float = 44.2
    encoder_counts_per_rev: int = 4000  # 1,000-line x 4 quadrature = 10 um/cnt
    foc_vel_bw_hz: float = SIL_FOC_DEFAULT_VEL_BW_HZ
    foc_pos_bw_hz: float | None = None  # None -> foc_vel_bw_hz / 4.0 (4:1 cascade)
    adc_noise_rms_a: float = 0.015
    rail_friction_n: float = 2.0
    rail_friction_v0_m_s: float = 0.005
    x_min_mm: float = 0.0
    x_max_mm: float = 300.0
    y_min_mm: float = 0.0
    y_max_mm: float = 300.0
    fixed_span_mm: float = 31.0
    motors_per_belt: int = 2
    dt_plant_s: float = 1.0 / 25000.0
    # 2nd structural/frame modal oscillator (0.0 Hz disables)
    frame_mode_freq_hz: float = 0.0
    frame_mode_damping: float = 0.025
    frame_mode_share_x: float = 0.0
    frame_mode_share_y: float = 0.0
    # Optional 3D FEA workspace frequency map & CoreXY cross-coupling (populated from workspace_frf)
    fea_x_points_mm: tuple[float, ...] | None = None
    fea_y_points_mm: tuple[float, ...] | None = None
    fea_freq_x_grid_hz: tuple[tuple[float, ...], ...] | None = None
    fea_freq_y_grid_hz: tuple[tuple[float, ...], ...] | None = None
    corexy_cross_coupling_gain: float = 0.0
    # A dynamic rotor solver needs the spring with its shaft held fixed.
    # f_x_hz/f_y_hz remain the coupled modal estimates used for shaper fits.
    locked_rotor_x_hz: float | None = None
    locked_rotor_y_hz: float | None = None

    def sample_spatial_freq_hz(self, x_mm: float, y_mm: float, axis: str) -> float:
        """Bilinearly interpolate 3D FEA local belt frequency ``f(x, y)`` (falls back to nominal)."""
        nom = self.f_y_hz if axis.lower() == "y" else self.f_x_hz
        grid = self.fea_freq_y_grid_hz if axis.lower() == "y" else self.fea_freq_x_grid_hz
        xs = self.fea_x_points_mm
        ys = self.fea_y_points_mm
        if not grid or not xs or not ys or len(xs) < 2 or len(ys) < 2:
            return float(nom)
        xc = min(max(float(x_mm), xs[0]), xs[-1])
        yc = min(max(float(y_mm), ys[0]), ys[-1])
        ix = 0
        while ix < len(xs) - 2 and xs[ix + 1] < xc:
            ix += 1
        iy = 0
        while iy < len(ys) - 2 and ys[iy + 1] < yc:
            iy += 1
        tx = (xc - xs[ix]) / max(xs[ix + 1] - xs[ix], 1e-9)
        ty = (yc - ys[iy]) / max(ys[iy + 1] - ys[iy], 1e-9)
        f00 = float(grid[iy][ix])
        f10 = float(grid[iy][ix + 1])
        f01 = float(grid[iy + 1][ix])
        f11 = float(grid[iy + 1][ix + 1])
        return (
            (1.0 - tx) * (1.0 - ty) * f00
            + tx * (1.0 - ty) * f10
            + (1.0 - tx) * ty * f01
            + tx * ty * f11
        )

    @classmethod
    def from_printer_spec(cls, spec: Any, *, explicit_rail_friction: bool = False) -> "PlantParams":
        """Use the shaker damping unless the plant integrates rail drag explicitly."""
        from printsim.engine.evaluator import evaluate_printer

        res = evaluate_printer(spec)
        sx = res.modal_fea.shaper_x
        sy = res.modal_fea.shaper_y
        f_x = float(sx.effective_freq_hz or 175.0)
        f_y = float(sy.effective_freq_hz or 112.0)
        z_x = float(sx.damping_ratio or 0.08)
        z_y = float(sy.damping_ratio or 0.065)
        if explicit_rail_friction:
            if sx.damping_ratio_without_rail_friction is None or sy.damping_ratio_without_rail_friction is None:
                raise ValueError("Explicit rail friction requires separate modal losses on both axes")
            z_x = sx.damping_ratio_without_rail_friction
            z_y = sy.damping_ratio_without_rail_friction
        m_x = float(sx.moving_mass_kg or 0.2036)
        m_y = float(sy.moving_mass_kg or 0.7124)

        belt = spec.gantry.belt
        rot_mm = float(belt.pulley_teeth * belt.pitch_mm)
        r_p = (rot_mm * 1e-3) / (2.0 * math.pi)
        drive_mode = str(spec.gantry.drive_mode).lower()
        motors_per_belt = 2 if drive_mode == "awd" else 1

        # Motor electrical/mechanical specs from spec.kinematics.xy_stepper (with legacy .stepper fallback)
        stepper = getattr(spec.kinematics, "xy_stepper", None)
        if stepper is None:
            stepper = getattr(spec.kinematics, "stepper", None)
        v_bus_raw = getattr(stepper, "supply_voltage_v", None) if stepper is not None else None
        if v_bus_raw is None:
            v_bus_raw = getattr(spec.kinematics, "supply_voltage_v", 48.0)
        v_bus = float(v_bus_raw or 48.0) * 0.92
        j_r = cls.rotor_inertia_kg_m2
        r_ph = cls.r_phase_ohm
        l_ph = cls.l_phase_h
        i_pk = cls.i_peak_max_a
        kt_pk = cls.kt_peak_nm_per_a
        if stepper is not None:
            j_si = getattr(stepper, "rotor_inertia_kg_m2", None)
            j_gcm2 = getattr(stepper, "rotor_inertia_g_cm2", None)
            if j_si:
                j_r = float(j_si)
            elif j_gcm2:
                j_r = float(j_gcm2) * 1e-7
            r_val = getattr(stepper, "phase_resistance_ohm", None)
            if r_val:
                r_ph = float(r_val)
            l_val = getattr(stepper, "inductance_mh", None)
            if l_val is None:
                l_val = getattr(stepper, "phase_inductance_mh", None)
            if l_val:
                l_ph = float(l_val) * 1e-3
            i_rated = getattr(stepper, "rated_current_a", None)
            i_run = getattr(stepper, "run_current_a", None)
            i_rated_pk = float(i_rated) * math.sqrt(2.0) if i_rated else None
            if i_run:
                i_pk = float(i_run) * math.sqrt(2.0)
            elif i_rated_pk:
                i_pk = i_rated_pk
            ht = getattr(stepper, "holding_torque_nm", None)
            kt_denom = i_rated_pk or i_pk
            if ht and kt_denom > 0:
                kt_pk = float(ht) / kt_denom
        # Keep the 25 kHz rotor-only 4:1 SIL cascade bandwidth at SIL_FOC_DEFAULT_VEL_BW_HZ
        # unless the caller overrides `PlantParams.foc_vel_bw_hz` / `foc_pos_bw_hz` directly;
        # `spec.kinematics.servo_vel_bw_hz` (450 Hz) is sized for `mechatronics.py`'s decoupled
        # 18:1 cascade (`servo_pos_bw_hz=25 Hz`) with a 1200 Hz current loop.
        foc_vel_bw = cls.foc_vel_bw_hz

        # 2nd structural/frame mode (e.g. open-front portal racking on 2020 vs stiff 3030)
        f_frame = float(getattr(res.modal_fea, "fundamental_freq_hz", 0.0) or 0.0)
        z_frame = float(getattr(res.modal_fea, "frame_damping_ratio", 0.025) or 0.025)
        raw_share_x = float((getattr(sx, "compliance_share_pct", None) or {}).get("frame", 0.0)) / 100.0
        raw_share_y = float((getattr(sy, "compliance_share_pct", None) or {}).get("frame", 0.0)) / 100.0
        # Sub-resonance modal participation: only frame modes sitting below the
        # primary axis resonance escape the primary smoother + Kelvin-Voigt belt inverse.
        modal_participation = 0.15
        sep_x = max(0.0, 1.0 - (f_frame / max(f_x, 1.0)) ** 2) if f_frame > 0.0 else 0.0
        sep_y = max(0.0, 1.0 - (f_frame / max(f_y, 1.0)) ** 2) if f_frame > 0.0 else 0.0
        frame_share_x = raw_share_x * sep_x * modal_participation
        frame_share_y = raw_share_y * sep_y * modal_participation

        bv = spec.kinematics.build_volume_mm
        bx_mm, by_mm = float(bv[0]), float(bv[1])
        wfrf = getattr(res, "workspace_frf", None)
        fea_x_pts = None
        fea_y_pts = None
        fea_fx_grid = None
        fea_fy_grid = None
        cross_gain = 0.0
        if wfrf is not None and wfrf.u_coords and wfrf.v_coords:
            fea_x_pts = tuple(round(float(u) * bx_mm, 2) for u in wfrf.u_coords)
            fea_y_pts = tuple(round(float(v) * by_mm, 2) for v in wfrf.v_coords)
            raw_fx = [[float(val) for val in row] for row in wfrf.freq_x_grid_hz]
            raw_fy = [[float(val) for val in row] for row in wfrf.freq_y_grid_hz]
            ic_y = len(raw_fx) // 2
            ic_x = len(raw_fx[0]) // 2 if raw_fx else 0
            c_fx = raw_fx[ic_y][ic_x] if (raw_fx and raw_fx[ic_y][ic_x] > 1e-6) else f_x
            c_fy = raw_fy[ic_y][ic_x] if (raw_fy and raw_fy[ic_y][ic_x] > 1e-6) else f_y
            fea_fx_grid = tuple(tuple(val * (f_x / c_fx) for val in row) for row in raw_fx)
            fea_fy_grid = tuple(tuple(val * (f_y / c_fy) for val in row) for row in raw_fy)
            raw_cross = float(getattr(wfrf, "max_cross_coupling_pct", 0.0) or 0.0) / 100.0
            if "corexy" in str(spec.architecture).lower() and raw_cross >= 0.04:
                cross_gain = round(min(0.35, raw_cross), 4)

        return cls(
            name=spec.name,
            f_x_hz=f_x,
            zeta_x=z_x,
            m_x_kg=m_x,
            f_y_hz=f_y,
            zeta_y=z_y,
            m_y_kg=m_y,
            pulley_radius_m=r_p,
            rotation_distance_mm=rot_mm,
            rotor_inertia_kg_m2=j_r,
            kt_peak_nm_per_a=kt_pk,
            r_phase_ohm=r_ph,
            l_phase_h=l_ph,
            i_peak_max_a=min(i_pk, 3.5),
            v_bus_usable_v=v_bus,
            foc_vel_bw_hz=foc_vel_bw,
            x_max_mm=bx_mm,
            y_max_mm=by_mm,
            motors_per_belt=motors_per_belt,
            frame_mode_freq_hz=f_frame,
            frame_mode_damping=z_frame,
            frame_mode_share_x=frame_share_x,
            frame_mode_share_y=frame_share_y,
            fea_x_points_mm=fea_x_pts,
            fea_y_points_mm=fea_y_pts,
            fea_freq_x_grid_hz=fea_fx_grid,
            fea_freq_y_grid_hz=fea_fy_grid,
            corexy_cross_coupling_gain=cross_gain,
            locked_rotor_x_hz=(math.sqrt(sx.locked_rotor_stiffness_n_m / m_x) / math.tau
                               if getattr(sx, "locked_rotor_stiffness_n_m", 0) else None),
            locked_rotor_y_hz=(math.sqrt(sy.locked_rotor_stiffness_n_m / m_y) / math.tau
                               if getattr(sy, "locked_rotor_stiffness_n_m", 0) else None),
        )


@dataclasses.dataclass
class FaultConfig:
    """Injectable physical faults for pre-hardware bench verification."""

    df_frac: float = 0.0                  # Belt frequency error (e.g. -0.05 for -5% soft creep)
    w_rear_true: float = 0.5              # True rear-span stiffness fraction (0.5 at bed center)
    rail_friction_n: float | None = None  # Override plant rail friction (None = use plant default)
    hotspot_y_range_mm: tuple[float, float] | None = None
    hotspot_extra_n: float = 0.0          # Localized extra rail bind force (N)
    cogging_50x_ma: float = 0.0           # 50x/rev motor cogging torque ripple amplitude (mA)
    nozzle_strike_t_s: float | None = None
    nozzle_strike_dur_s: float = 0.040
    nozzle_strike_force_n: float = 95.0   # External blocking force (~1.5 A/motor residual)
    awd_rear_bias_ma: float = 0.0         # Static AWD tension/preload imbalance on rear motors (mA)


@dataclasses.dataclass
class SimResult:
    """Outputs of a 25 kHz coupled FOC + Kelvin-Voigt belt simulation run."""

    t_s: np.ndarray
    x_load_mm: np.ndarray
    y_load_mm: np.ndarray
    vx_load_mm_s: np.ndarray
    vy_load_mm_s: np.ndarray
    iq_meas_r_a: np.ndarray
    iq_meas_f_a: np.ndarray
    iq_ff_r_a: np.ndarray
    iq_ff_f_a: np.ndarray
    pid_r_a: np.ndarray
    pid_f_a: np.ndarray
    peak_iq_a: float
    peak_vq_v: float
    peak_pid_diff_ma: float
    peak_frame_mode_um: float = 0.0


def simulate_2d_coupled_plant(
    params: PlantParams,
    t_grid: np.ndarray,
    t_tab: np.ndarray,
    x_mot_r_mm: np.ndarray,
    v_ref_r_mm_s: np.ndarray,
    iq_ff_r_a: np.ndarray,
    x_mot_f_mm: np.ndarray,
    v_ref_f_mm_s: np.ndarray,
    iq_ff_f_a: np.ndarray,
    *,
    axis: str = "y",
    y_offset_mm: float = 150.0,
    faults: FaultConfig | None = None,
    seed: int = 42,
    include_frame_mode: bool = True,
    freq_scale_series: np.ndarray | None = None,
    cross_accel_m_s2: np.ndarray | None = None,
) -> SimResult:
    """Legacy single-axis ideal current source, with no electrical feasibility claim."""
    axis_state = _axis_steps(
        params, t_grid, t_tab, x_mot_r_mm, v_ref_r_mm_s, iq_ff_r_a, x_mot_f_mm,
        v_ref_f_mm_s, iq_ff_f_a, axis=axis, y_offset_mm=y_offset_mm, faults=faults,
        seed=seed, include_frame_mode=include_frame_mode, freq_scale_series=freq_scale_series,
        cross_accel_m_s2=cross_accel_m_s2, fixed_shaft_spring=False,
    )
    try:
        while True:
            next(axis_state)
    except StopIteration as done:
        return done.value


_AxisSteps = Generator[tuple[float, float, float, float], tuple[float, float] | None, SimResult]


def drive_motor_pair(
    params: PlantParams, x_axis: _AxisSteps, y_axis: _AxisSteps, *, corexy: bool,
) -> tuple[SimResult, SimResult, dict[str, Any]]:
    """Advance both belt loads together, applying the motor limits before force.

    Coordinates are X/Y in the load solver and A=X+Y, B=X-Y at each CoreXY
    motor. Each winding follows the exact constant-voltage RL solution over
    one tick with speed held fixed. The proportional current regulator is
    tuned for 1200 Hz at the reference 1.6 mH winding, with back EMF and
    resistive feedforward. This is a q-axis estimate, without field weakening.
    """
    dt, bus = params.dt_plant_s, params.v_bus_usable_v
    r, inductance, limit = params.r_phase_ohm, params.l_phase_h, params.i_peak_max_a
    if not all(math.isfinite(v) and v > 0 for v in (r, inductance, dt, bus, limit)):
        raise ValueError("Invalid motor electrical parameters")
    if params.motors_per_belt not in (1, 2):
        raise ValueError("Expected one or two motors per belt")
    alpha = -math.expm1(-r * dt / inductance)
    gain = min(2 * math.pi * 1200.0 * 0.0016, r * (1.0 / alpha - 1.0))
    emf_per_speed = params.kt_peak_nm_per_a / params.pulley_radius_m
    current = [0.0] * 4
    max_i = max_v = max_request = max_applied = 0.0
    v_sat = i_sat = 0
    run = [0] * 4
    longest = 0

    def winding(index: int, demand: float, speed: float) -> float:
        nonlocal max_i, max_v, max_request, v_sat, i_sat, longest, max_applied
        prev = current[index]
        target = max(-limit, min(limit, demand))
        emf = emf_per_speed * speed
        voltage = emf + r * target + gain * (target - prev)
        applied = max(-bus, min(bus, voltage))
        actual = prev + alpha * ((applied - emf) / r - prev)
        current[index] = max(-limit, min(limit, actual))
        v_clip = abs(voltage) > bus
        i_clip = abs(demand) > limit or abs(actual) > limit
        run[index] = run[index] + 1 if v_clip or i_clip else 0
        longest = max(longest, run[index])
        v_sat += int(v_clip)
        i_sat += int(i_clip)
        max_i = max(max_i, abs(current[index]))
        max_request = max(max_request, abs(demand))
        max_v = max(max_v, abs(voltage))
        max_applied = max(max_applied, abs(applied))
        return current[index]

    x, y = next(x_axis), next(y_axis)
    while True:
        ix, iy = [0.0, 0.0], [0.0, 0.0]
        for end in range(params.motors_per_belt):
            if corexy:
                a = winding(2 * end, x[end] + y[end], x[2+end] + y[2+end])
                b = winding(2 * end + 1, x[end] - y[end], x[2+end] - y[2+end])
                ix[end], iy[end] = (a + b) / 2, (a - b) / 2
            else:
                ix[end] = winding(2 * end, x[end], x[2+end])
                iy[end] = winding(2 * end + 1, y[end], y[2+end])
        try:
            x = x_axis.send((ix[0], ix[1]))
        except StopIteration as end_x:
            result_x = end_x.value
            try:
                y_axis.send((iy[0], iy[1]))
            except StopIteration as end_y:
                result_y = end_y.value
                break
            raise ValueError("Inconsistent plant clocks") from None
        y = y_axis.send((iy[0], iy[1]))

    return result_x, result_y, {
        "spring_x_hz": params.locked_rotor_x_hz or params.f_x_hz,
        "spring_y_hz": params.locked_rotor_y_hz or params.f_y_hz,
        "motor_model": "q_axis_rl", "motors_per_belt": params.motors_per_belt,
        "peak_motor_iq_a": max_i, "peak_requested_iq_a": max_request,
        "peak_requested_vq_v": max_v, "peak_applied_vq_v": max_applied,
        "voltage_limited_motor_ticks": v_sat, "current_limited_motor_ticks": i_sat,
        "longest_saturation_s": longest * dt,
        "electrically_feasible": not (i_sat or v_sat),
    }


def _axis_steps(
    params: PlantParams,
    t_grid: np.ndarray,
    t_tab: np.ndarray,
    x_mot_r_mm: np.ndarray,
    v_ref_r_mm_s: np.ndarray,
    iq_ff_r_a: np.ndarray,
    x_mot_f_mm: np.ndarray,
    v_ref_f_mm_s: np.ndarray,
    iq_ff_f_a: np.ndarray,
    *,
    axis: str = "y",
    y_offset_mm: float = 150.0,
    faults: FaultConfig | None = None,
    seed: int = 42,
    include_frame_mode: bool = True,
    freq_scale_series: np.ndarray | None = None,
    cross_accel_m_s2: np.ndarray | None = None,
    corexy: bool = True,
    fixed_shaft_spring: bool = True,
) -> _AxisSteps:
    """Run a 25 kHz coupled rear-pair + front-pair TMC4671 + Kelvin-Voigt belt plant.

    Simulates an entire CoreXY axis (default Y) with independent rear and front
    motor pairs pulling on the same gantry mass through split Kelvin-Voigt belt
    spans (`w_rear_true`, `1 - w_rear_true`), quantized ABN encoders, 15 mA ADC
    noise, 48 V bus voltage tracking, Coulomb rail friction, optional 2nd
    structural frame-rocking modal oscillator (`frame_mode_freq_hz`), optional
    spatially-varying 3D FEA belt stiffness (`freq_scale_series`), optional
    CoreXY off-diagonal cross-coupling (`cross_accel_m_s2`), and injectable faults.
    """
    flt = faults or FaultConfig()
    dt = params.dt_plant_s
    n = len(t_grid)
    rng = np.random.default_rng(seed)

    is_y = axis.lower() == "y"
    f_nom = params.f_y_hz if is_y else params.f_x_hz
    if fixed_shaft_spring:
        f_nom = (params.locked_rotor_y_hz if is_y else params.locked_rotor_x_hz) or f_nom
    zeta = params.zeta_y if is_y else params.zeta_x
    m_load = params.m_y_kg if is_y else params.m_x_kg
    f_true = f_nom * (1.0 + flt.df_frac)
    wn = 2.0 * math.pi * f_true
    k_tot = m_load * wn * wn
    c_tot = 2.0 * zeta * m_load * wn
    w_r = float(flt.w_rear_true) if params.motors_per_belt == 2 else 1.0
    w_f = 1.0 - w_r
    k_r0, k_f0 = w_r * k_tot, w_f * k_tot
    c_r0, c_f0 = w_r * c_tot, w_f * c_tot

    use_spatial_f = freq_scale_series is not None and len(freq_scale_series) == n
    f_scale_arr = np.asarray(freq_scale_series, dtype=np.float64) if use_spatial_f else None
    use_cross = cross_accel_m_s2 is not None and len(cross_accel_m_s2) == n
    cross_arr = np.asarray(cross_accel_m_s2, dtype=np.float64) if use_cross else None

    # Optional 2nd structural/frame modal oscillator (exact parity with stepper_plant.py)
    share_f = float(params.frame_mode_share_y if is_y else params.frame_mode_share_x)
    use_frame_mode = (
        include_frame_mode
        and params.frame_mode_freq_hz > 0.0
        and share_f > 0.0
    )
    wf = 2.0 * math.pi * params.frame_mode_freq_hz
    wf2 = wf * wf
    two_zf_wf = 2.0 * params.frame_mode_damping * wf
    x_frame = 0.0
    v_frame = 0.0
    frame_peak_m = 0.0

    r_p = params.pulley_radius_m
    kt = params.kt_peak_nm_per_a
    m_rot_motor = params.rotor_inertia_kg_m2 / (r_p * r_p)
    drives = 2.0 if corexy else 1.0
    m_rot_pair = drives * m_rot_motor
    force_per_amp_motor = kt / r_p

    # Impedance-matched TMC4671 velocity/position cascade per motor
    kp_v = m_rot_motor * (2.0 * math.pi * params.foc_vel_bw_hz) / force_per_amp_motor
    pos_bw_hz = (
        float(params.foc_pos_bw_hz)
        if params.foc_pos_bw_hz is not None
        else (params.foc_vel_bw_hz / 4.0)
    )
    kp_p = 2.0 * math.pi * pos_bw_hz

    # Linear interpolation of host_table onto 25 kHz FOC grid
    xr_ref = np.interp(t_grid, t_tab, x_mot_r_mm) * 1e-3
    vr_ref = np.interp(t_grid, t_tab, v_ref_r_mm_s) * 1e-3
    iqr_ff = np.interp(t_grid, t_tab, iq_ff_r_a)
    xf_ref = np.interp(t_grid, t_tab, x_mot_f_mm) * 1e-3
    vf_ref = np.interp(t_grid, t_tab, v_ref_f_mm_s) * 1e-3
    iqf_ff = np.interp(t_grid, t_tab, iq_ff_f_a)

    enc_m = (params.rotation_distance_mm * 1e-3) / float(params.encoder_counts_per_rev)
    f_fric_base = params.rail_friction_n if flt.rail_friction_n is None else flt.rail_friction_n
    v0 = params.rail_friction_v0_m_s
    cog_a = flt.cogging_50x_ma * 1e-3
    awd_bias_a = flt.awd_rear_bias_ma * 1e-3
    rot_m = params.rotation_distance_mm * 1e-3

    xr = float(xr_ref[0])
    xf = float(xf_ref[0])
    xl = xr
    vr = vf = vl = 0.0

    xl_hist = np.zeros(n)
    vl_hist = np.zeros(n)
    iq_r_hist = np.zeros(n)
    iq_f_hist = np.zeros(n)
    pid_r_hist = np.zeros(n)
    pid_f_hist = np.zeros(n)
    vq_peak = 0.0

    for i in range(n):
        ti = float(t_grid[i])
        xl_hist[i] = (xl + x_frame) * 1e3
        vl_hist[i] = (vl + v_frame) * 1e3

        xr_q = round(xr / enc_m) * enc_m
        xf_q = round(xf / enc_m) * enc_m
        noise_r = float(rng.normal(0.0, params.adc_noise_rms_a))
        noise_f = float(rng.normal(0.0, params.adc_noise_rms_a))

        v_cmd_r = vr_ref[i] + kp_p * (xr_ref[i] - xr_q)
        v_cmd_f = vf_ref[i] + kp_p * (xf_ref[i] - xf_q)
        iq_pid_r = kp_v * (v_cmd_r - vr) + noise_r
        iq_pid_f = kp_v * (v_cmd_f - vf) + noise_f

        request_r = float(iqr_ff[i] + iq_pid_r)
        request_f = float(iqf_ff[i] + iq_pid_f)
        measured = yield request_r, request_f, float(vr), float(vf)
        if measured is None:
            iq_r = max(-params.i_peak_max_a, min(params.i_peak_max_a, request_r))
            iq_f = max(-params.i_peak_max_a, min(params.i_peak_max_a, request_f))
        else:
            iq_r, iq_f = measured

        iq_r_hist[i] = iq_r
        iq_f_hist[i] = iq_f
        pid_r_hist[i] = iq_pid_r
        pid_f_hist[i] = iq_pid_f

        w_m = max(abs(vr), abs(vf)) / r_p
        vq = max(abs(iq_r), abs(iq_f)) * params.r_phase_ohm + kt * w_m
        if vq > vq_peak:
            vq_peak = vq

        if use_spatial_f:
            sf = float(f_scale_arr[i])  # type: ignore[index]
            sf2 = sf * sf
            k_r = k_r0 * sf2
            k_f = k_f0 * sf2
            c_r = c_r0 * sf
            c_f = c_f0 * sf
        else:
            k_r, k_f = k_r0, k_f0
            c_r, c_f = c_r0, c_f0

        f_belt_r = k_r * (xr - xl) + c_r * (vr - vl)
        f_belt_f = k_f * (xf - xl) + c_f * (vf - vl)

        # Coulomb rail drag + optional localized rail bind hotspot
        f_drag = f_fric_base
        if flt.hotspot_y_range_mm is not None:
            pos_bed_mm = y_offset_mm + xl * 1e3
            if flt.hotspot_y_range_mm[0] <= pos_bed_mm <= flt.hotspot_y_range_mm[1]:
                f_drag += flt.hotspot_extra_n
        f_fric = f_drag * math.tanh(vl / v0)

        # Optional nozzle-strike external blocking force
        f_strike = 0.0
        if (
            flt.nozzle_strike_t_s is not None
            and flt.nozzle_strike_t_s <= ti <= flt.nozzle_strike_t_s + flt.nozzle_strike_dur_s
        ):
            f_strike = flt.nozzle_strike_force_n * (1.0 if vl >= 0.0 else -1.0)

        # Optional 50x/rev motor cogging disturbance + static AWD preload bias
        f_cog_r = (
            drives * force_per_amp_motor * cog_a * math.sin(2.0 * math.pi * 50.0 * xr / rot_m)
            if cog_a != 0.0
            else 0.0
        )
        f_cog_f = (
            drives * force_per_amp_motor * cog_a * math.sin(2.0 * math.pi * 50.0 * xf / rot_m)
            if cog_a != 0.0
            else 0.0
        )
        f_bias_r = drives * force_per_amp_motor * awd_bias_a

        f_mot_r = drives * force_per_amp_motor * iq_r - f_cog_r - f_bias_r
        f_mot_f = drives * force_per_amp_motor * iq_f - f_cog_f + f_bias_r

        f_cross = (m_load * float(cross_arr[i])) if use_cross else 0.0  # type: ignore[index]

        ar = (f_mot_r - f_belt_r) / m_rot_pair
        af = (f_mot_f - f_belt_f) / m_rot_pair
        al = (f_belt_r + f_belt_f - f_fric - f_strike + f_cross) / m_load

        vr += ar * dt
        vf += af * dt
        vl += al * dt
        xr += vr * dt
        xf += vf * dt
        xl += vl * dt

        if use_frame_mode:
            a_fr = -share_f * al - two_zf_wf * v_frame - wf2 * x_frame
            v_frame += a_fr * dt
            x_frame += v_frame * dt
            if abs(x_frame) > frame_peak_m:
                frame_peak_m = abs(x_frame)

    zeros = np.zeros(n)
    return SimResult(
        t_s=t_grid,
        x_load_mm=zeros if is_y else xl_hist,
        y_load_mm=xl_hist if is_y else zeros,
        vx_load_mm_s=zeros if is_y else vl_hist,
        vy_load_mm_s=vl_hist if is_y else zeros,
        iq_meas_r_a=iq_r_hist,
        iq_meas_f_a=iq_f_hist,
        iq_ff_r_a=iqr_ff,
        iq_ff_f_a=iqf_ff,
        pid_r_a=pid_r_hist,
        pid_f_a=pid_f_hist,
        peak_iq_a=float(max(np.max(np.abs(iq_r_hist)), np.max(np.abs(iq_f_hist)))),
        peak_vq_v=float(vq_peak),
        peak_pid_diff_ma=float(np.max(np.abs(pid_r_hist - pid_f_hist)) * 1000.0),
        peak_frame_mode_um=float(frame_peak_m * 1e6),
    )

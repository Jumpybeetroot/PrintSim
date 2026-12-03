"""Virtual Printed-Part Surface & Coupled Extrusion Simulator ("Digital Twin Ringing/VFA Tower").

Takes a coupled 2D CoreXY motion simulation (`Sim2DResult`) and physical plant
parameters (`PlantParams`) and simulates four coupled print-quality physics models:

1. **Coupled Melt-Pressure & `recipr` Nonlinear Bowden PA ODE**:
   Integrates axial filament compliance (`183.8 um/N` PLA `500 mm` Bowden default,
   scalable to `300 mm` Bowden or `50 mm` direct drive), shear-thinning power-law
   melt rheology, melt-chamber lag, and extruder acceleration saturation
   (`e_amax = 10,000 mm/s^2`) to compare `linear` vs. Kalico `recipr` Nonlinear PA
   on deposited bead width (`mm`), corner bulge/gap volume (`mm^3`), and peak
   extrusion error (`%`).
2. **Tricorn Long Thermal `MPC` vs. `PID` ODE**:
   Simulates a `120 W` (3x40 W) heater + `18 J/K` copper block + `0.25 W/K` ambient
   loss + volumetric filament melt enthalpy (`rho * c_p * Q * dT`) on the actual 2D
   extrusion flow profile `Q(t)`, reporting peak melt-temperature droop (`C`) for
   reactive `PID` vs. flow-feedforward `MPC`.
3. **CPAP `M106` Spin-Up Lag**:
   Compares stock `M106` (`200 ms` radial blower spin-up delay) vs. Kalico
   `[cpap_lookahead]` (`200 ms` pre-ramp) on bridge/overhang segments, reporting
   uncooled bridge distance (`mm`).
4. **VFA Surface Striation Model**:
   Combines signed 2D nozzle contour error + `50x/rev` motor cogging + `2 mm` GT2
   belt tooth-mesh ripple + `1x/rev` pulley runout into a spatial wall-surface
   height profile `z_surface(s)` (`um`) and computes `vfa_rms_um` and `vfa_peak_um`.

Also writes a zero-external-dependency, dark-themed HTML/SVG virtual ringing/VFA
tower inspection report (`write_digital_twin_html`).
"""

from __future__ import annotations

import dataclasses
import html
import math
import pathlib
from typing import Any

import numpy as np

from .gcode_2d import Move2D, Sim2DResult
from .plant import PlantParams


# ---------------------------------------------------------------------------
# Configuration & Result Dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class DigitalTwinConfig:
    """Configuration for the Digital Twin Ringing/VFA Tower & coupled extrusion ODEs."""

    # Extrusion / Bowden PA parameters
    bowden_length_mm: float = 500.0
    bowden_compliance_um_per_n_at_500mm: float = 183.8  # PLA 1.75 mm in 500 mm Bowden
    filament_compliance_um_per_n: float | None = None   # Explicit override (None = scale by bowden_length_mm)
    filament_diameter_mm: float = 1.75
    line_width_mm: float = 0.45
    layer_height_mm: float = 0.20
    melt_rheology_k_n_per_mm_s_n: float = 4.5           # Power-law K_v: F_ss = K_v * v_e^n (N, high-flow Tricorn)
    melt_rheology_n: float = 0.45                       # Shear-thinning exponent (PLA ~ 0.40-0.45)
    melt_chamber_tau_s: float = 0.0020                  # Melt-chamber pressure relaxation lag (s)
    pa_smooth_time_s: float = 0.015                     # Kalico PA velocity smoothing window (s)
    e_amax_mm_s2: float = 10000.0                       # Extruder max acceleration saturation (mm/s^2)
    e_vmax_mm_s: float = 120.0                          # Extruder max filament velocity (mm/s)

    # Tricorn Long thermal MPC vs PID parameters
    heater_power_w: float = 120.0                       # 3x40 W Tricorn Long cartridges
    block_heat_capacity_j_per_k: float = 18.0           # Copper melt-zone block thermal mass (J/K)
    ambient_loss_w_per_k: float = 0.25                  # Natural + part-fan convective loss (W/K)
    hotend_target_c: float = 220.0
    ambient_temp_c: float = 25.0
    filament_density_kg_m3: float = 1240.0              # PLA density (kg/m^3)
    filament_cp_j_per_kg_k: float = 1800.0              # PLA specific heat capacity (J/(kg*K))
    heater_lag_s: float = 0.08                          # Cartridge-to-block thermal lag (s)
    sensor_lag_s: float = 0.80                          # Block-to-thermistor measurement lag (s)
    pid_kp_w_per_k: float = 12.0
    pid_ki_w_per_k_s: float = 1.2
    pid_kd_w_s_per_k: float = 4.0
    mpc_kp_w_per_k: float = 10.0
    mpc_ki_w_per_k_s: float = 0.8

    # CPAP M106 spin-up lag parameters
    cpap_spinup_ms: float = 200.0                       # Radial blower spin-up time constant / ramp (ms)
    cpap_lookahead_ms: float = 200.0                    # [cpap_lookahead] pre-ramp lead time (ms)
    cpap_base_duty: float = 0.20                        # Normal printing CPAP duty (M106 S51)
    cpap_bridge_duty: float = 1.00                      # Bridge/overhang CPAP duty (M106 S255)
    cpap_cooling_ready_duty: float = 0.85               # Minimum duty considered adequately cooled

    # VFA surface striation model parameters
    belt_pitch_mm: float = 2.0                          # GT2 2 mm belt tooth pitch
    vfa_cogging_amp_um: float = 1.6                     # 50x/rev motor cogging surface ripple (um)
    vfa_belt_mesh_amp_um: float = 2.2                   # 2 mm GT2 tooth-mesh ripple (um)
    vfa_pulley_runout_amp_um: float = 3.0               # 1x/rev pulley concentricity runout (um)
    wall_sample_spacing_mm: float = 0.05                # Spatial sampling pitch along wall (mm)

    @property
    def effective_compliance_um_per_n(self) -> float:
        if self.filament_compliance_um_per_n is not None:
            return max(1e-3, float(self.filament_compliance_um_per_n))
        return max(1e-3, self.bowden_compliance_um_per_n_at_500mm * (self.bowden_length_mm / 500.0))


@dataclasses.dataclass
class DigitalTwinResult:
    """Outputs of the Virtual Printed-Part Surface & Coupled Extrusion Simulator."""

    printer_name: str
    source: str
    config: DigitalTwinConfig

    # Time-domain grid (resampled to ~5 kHz for compact storage & fast ODEs)
    t_s: np.ndarray
    q_cmd_mm3_s: np.ndarray
    q_linear_mm3_s: np.ndarray
    q_recipr_mm3_s: np.ndarray
    bead_width_linear_mm: np.ndarray
    bead_width_recipr_mm: np.ndarray

    # Coupled Bowden PA metrics (linear vs. recipr)
    compliance_um_per_n: float
    linear_pa_k_s: float
    recipr_pa_a_s: float
    recipr_pa_b_s_per_mm: float
    linear_corner_bulge_mm3: float
    recipr_corner_bulge_mm3: float
    linear_peak_extrusion_err_pct: float
    recipr_peak_extrusion_err_pct: float
    linear_max_bead_width_err_mm: float
    recipr_max_bead_width_err_mm: float
    linear_e_sat_frac: float
    recipr_e_sat_frac: float

    # Thermal MPC vs. PID traces & metrics
    t_block_pid_c: np.ndarray
    t_block_mpc_c: np.ndarray
    pid_peak_droop_c: float
    mpc_peak_droop_c: float
    peak_flow_mm3_s: float

    # CPAP M106 spin-up lag traces & metrics
    cpap_duty_stock: np.ndarray
    cpap_duty_lookahead: np.ndarray
    bridge_total_mm: float
    stock_uncooled_bridge_mm: float
    lookahead_uncooled_bridge_mm: float

    # VFA spatial wall-surface profile & metrics
    s_wall_mm: np.ndarray
    z_surface_um: np.ndarray
    z_contour_um: np.ndarray
    z_vfa_periodic_um: np.ndarray
    wall_corner_s_mm: list[float]
    vfa_rms_um: float
    vfa_peak_um: float

    def summary_metrics(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "source": self.source,
            "bowden_length_mm": round(self.config.bowden_length_mm, 1),
            "compliance_um_per_n": round(self.compliance_um_per_n, 2),
            "linear_corner_bulge_mm3": round(self.linear_corner_bulge_mm3, 4),
            "recipr_corner_bulge_mm3": round(self.recipr_corner_bulge_mm3, 4),
            "linear_peak_extrusion_err_pct": round(self.linear_peak_extrusion_err_pct, 2),
            "recipr_peak_extrusion_err_pct": round(self.recipr_peak_extrusion_err_pct, 2),
            "linear_max_bead_width_err_mm": round(self.linear_max_bead_width_err_mm, 4),
            "recipr_max_bead_width_err_mm": round(self.recipr_max_bead_width_err_mm, 4),
            "pid_peak_droop_c": round(self.pid_peak_droop_c, 3),
            "mpc_peak_droop_c": round(self.mpc_peak_droop_c, 3),
            "peak_flow_mm3_s": round(self.peak_flow_mm3_s, 2),
            "bridge_total_mm": round(self.bridge_total_mm, 2),
            "stock_uncooled_bridge_mm": round(self.stock_uncooled_bridge_mm, 2),
            "lookahead_uncooled_bridge_mm": round(self.lookahead_uncooled_bridge_mm, 2),
            "vfa_rms_um": round(self.vfa_rms_um, 2),
            "vfa_peak_um": round(self.vfa_peak_um, 2),
        }


# ---------------------------------------------------------------------------
# Internal Helpers: Trajectory & Extrusion Reconstruction
# ---------------------------------------------------------------------------


def _infer_lead_time_s(sim_2d: Sim2DResult) -> float:
    """Infer the pre-move lead-in time offset on ``sim_2d.t_s``."""
    if not sim_2d.moves or len(sim_2d.t_s) < 2:
        return 0.0
    dx = sim_2d.x_cmd_mm - sim_2d.x_cmd_mm[0]
    dy = sim_2d.y_cmd_mm - sim_2d.y_cmd_mm[0]
    moved = np.flatnonzero((dx * dx + dy * dy) > 1e-10)
    if len(moved) == 0:
        return 0.015
    # First moved sample is 1 tick after lead_s
    t_first = float(sim_2d.t_s[max(0, int(moved[0]) - 1)])
    # Cross-check against default 15 ms lead if close
    if abs(t_first - 0.015) < 0.002:
        return 0.015
    return max(0.0, t_first)


def _reconstruct_extrusion_and_move_index(
    t_s: np.ndarray,
    moves: list[Move2D],
    lead_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct exact commanded filament velocity `v_e_cmd` (mm/s), XY speed (mm/s), and move index."""
    n = len(t_s)
    v_xy_cmd = np.zeros(n, dtype=float)
    v_e_cmd = np.zeros(n, dtype=float)
    move_idx = np.full(n, -1, dtype=np.int32)
    if not moves or n == 0:
        return v_e_cmd, v_xy_cmd, move_idx

    dt = float(t_s[1] - t_s[0]) if n > 1 else 1e-3
    for mi, m in enumerate(moves):
        t0 = lead_s + m.t_start_s
        t1 = lead_s + m.t_end_s
        i0 = max(0, int(math.floor(t0 / dt)))
        i1 = min(n, int(math.ceil(t1 / dt)) + 1)
        if i1 <= i0:
            continue
        tm = t_s[i0:i1] - t0
        a = m.accel_mm_s2
        vs = m.v_start_mm_s
        vc = m.v_cruise_mm_s
        ta = m.t_acc_s
        tc = m.t_cruise_s
        td = m.t_dec_s
        t_dur = ta + tc + td

        v_inst = np.zeros_like(tm)
        m_acc = (tm >= 0.0) & (tm <= ta)
        m_cr = (tm > ta) & (tm <= ta + tc)
        m_dec = (tm > ta + tc) & (tm <= t_dur)

        v_inst[m_acc] = vs + a * tm[m_acc]
        v_inst[m_cr] = vc
        v_inst[m_dec] = np.maximum(0.0, vc - a * (tm[m_dec] - ta - tc))

        in_seg = (tm >= 0.0) & (tm <= t_dur)
        seg_slice = np.arange(i0, i1)[in_seg]
        if len(seg_slice) == 0:
            continue
        v_xy_cmd[seg_slice] = v_inst[in_seg]
        move_idx[seg_slice] = mi
        if m.de_mm > 0.0 and m.length_mm > 1e-9 and not m.is_travel:
            v_e_cmd[seg_slice] = (m.de_mm / m.length_mm) * v_inst[in_seg]

    return v_e_cmd, v_xy_cmd, move_idx


# ---------------------------------------------------------------------------
# 1. Coupled Melt-Pressure & Linear vs. `recipr` Nonlinear Bowden PA ODE
# ---------------------------------------------------------------------------


def _fit_pa_models(
    c_mm_per_n: float,
    k_v: float,
    n_rheo: float,
    v_e_max_mm_s: float,
) -> tuple[float, float, float]:
    """Fit optimal linear PA (`k_lin`) and Kalico `recipr` PA (`a / (1 + b * v)`) to power-law compression.

    Steady-state filament compression required by the shear-thinning melt zone is:
        dx_ss(v_e) = C_f * K_v * v_e^n_rheo   [mm]
    """
    vmax = max(v_e_max_mm_s, 1.0)
    v_grid = np.linspace(0.02 * vmax, vmax, 80)
    dx_ss = c_mm_per_n * k_v * np.power(v_grid, n_rheo)

    # Optimal least-squares linear PA: dx_lin(v) = k_lin * v
    k_lin = float(np.dot(v_grid, dx_ss) / max(np.dot(v_grid, v_grid), 1e-12))

    # Fit Kalico `recipr` model: dx_recipr(v) = (a * v) / (1 + b * v)
    # Using exact 1D grid search over b > 0 with closed-form optimal a(b)
    b_candidates = np.geomspace(1e-3 / vmax, 40.0 / vmax, 160)
    best_err = float("inf")
    best_a = k_lin
    best_b = 0.0
    for b in b_candidates:
        phi = v_grid / (1.0 + b * v_grid)
        denom = float(np.dot(phi, phi))
        if denom <= 1e-15:
            continue
        a = float(np.dot(phi, dx_ss) / denom)
        err = float(np.mean((a * phi - dx_ss) ** 2))
        if err < best_err:
            best_err = err
            best_a = a
            best_b = float(b)

    return k_lin, best_a, best_b


def _integrate_bowden_pa_ode(
    t_s: np.ndarray,
    v_e_cmd_mm_s: np.ndarray,
    v_xy_cmd_mm_s: np.ndarray,
    v_xy_act_mm_s: np.ndarray,
    cfg: DigitalTwinConfig,
    *,
    mode: str,
    k_lin: float,
    a_nl: float,
    b_nl: float,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Integrate coupled filament compliance + melt-chamber pressure lag ODE in SI units.

    State variables (strict SI):
      - `dx_m`: elastic filament compression stored in Bowden/extruder [m]
      - `f_ch_n`: melt-chamber driving force [N] (1st-order relaxation `tau_melt`)
      - `v_mot_m_s`: actual extruder motor filament velocity [m/s] (rate-limited by `e_amax`)
    """
    n = len(t_s)
    dt = float(t_s[1] - t_s[0]) if n > 1 else 1e-4

    # Filament cross-section in SI (m^2) and mm^2
    a_fil_mm2 = 0.25 * math.pi * (cfg.filament_diameter_mm ** 2)

    # Compliance in SI (m/N)
    c_m_per_n = cfg.effective_compliance_um_per_n * 1e-6
    inv_c = 1.0 / c_m_per_n
    k_v = cfg.melt_rheology_k_n_per_mm_s_n
    n_rheo = cfg.melt_rheology_n
    inv_n_rheo = 1.0 / n_rheo
    tau_melt = max(cfg.melt_chamber_tau_s, dt)

    # Sub-stepped linearized implicit integration for unconditional A-stability across DD & Bowden stiffness
    n_sub = 4
    dt_sub = dt / float(n_sub)
    beta_melt = dt_sub / (tau_melt + dt_sub)
    one_m_beta = 1.0 - beta_melt

    # Extruder kinematics limits in SI (m/s, m/s^2)
    e_amax_m_s2 = cfg.e_amax_mm_s2 * 1e-3
    e_vmax_m_s = cfg.e_vmax_mm_s * 1e-3
    dv_max = e_amax_m_s2 * dt

    # Compute target PA displacement e_pa_target(t) [m] using Klipper/Kalico-style smoothed v_e
    v_e_pos = np.maximum(0.0, v_e_cmd_mm_s)
    if cfg.pa_smooth_time_s > 2.0 * dt:
        half_w = max(1, int(round(0.5 * cfg.pa_smooth_time_s / dt)))
        tri = np.concatenate([np.arange(1, half_w + 1), np.arange(half_w + 1, 0, -1)]).astype(float)
        tri /= np.sum(tri)
        v_e_pa = np.convolve(np.pad(v_e_pos, half_w, mode="edge"), tri, mode="valid")
    else:
        v_e_pa = v_e_pos

    if mode == "linear":
        dx_pa_mm = k_lin * v_e_pa
    elif mode == "recipr":
        dx_pa_mm = (a_nl * v_e_pa) / (1.0 + b_nl * v_e_pa)
    else:
        dx_pa_mm = np.zeros_like(v_e_pa)

    # Target motor filament velocity = v_e_cmd + d(dx_pa)/dt [m/s]
    e_cmd_m = np.cumsum(v_e_pos * 1e-3) * dt
    e_target_m = e_cmd_m + dx_pa_mm * 1e-3
    v_mot_target_m_s = np.gradient(e_target_m, dt)

    # Position-tracking rate-limited extruder servo with parabolic braking (zero overshoot)
    kp_e = 100.0
    brake_accel = 1.6 * e_amax_m_s2  # 2 * 0.8 * e_amax for critically damped approach
    e_mot_m = float(e_target_m[0])
    v_mot_m_s = 0.0
    dx_m = 0.0
    f_ch_n = 0.0

    v_noz_mm_s = np.empty(n, dtype=float)
    sat_count = 0

    for i in range(n):
        e_err = float(e_target_m[i]) - e_mot_m
        abs_err = abs(e_err)
        v_corr_mag = min(kp_e * abs_err, math.sqrt(brake_accel * abs_err))
        v_corr = v_corr_mag if e_err >= 0.0 else -v_corr_mag
        v_des = float(v_mot_target_m_s[i]) + v_corr
        if v_des > e_vmax_m_s:
            v_des = e_vmax_m_s
        elif v_des < -e_vmax_m_s:
            v_des = -e_vmax_m_s

        dv = v_des - v_mot_m_s
        if abs(dv) > dv_max:
            sat_count += 1
            v_mot_m_s += dv_max if dv > 0.0 else -dv_max
        else:
            v_mot_m_s = v_des

        e_mot_m += v_mot_m_s * dt

        # Linearized backward-Euler sub-stepping for stiff filament spring + melt-chamber lag
        v_noz_mm = 0.0
        for _ in range(n_sub):
            f_spring_pred = dx_m * inv_c if dx_m > 0.0 else 0.0
            f_pred = one_m_beta * f_ch_n + beta_melt * f_spring_pred
            if f_pred > 1e-9:
                ratio = f_pred / k_v
                v_pred_mm = ratio ** inv_n_rheo
                dv_df_m_s_per_n = 1e-3 * (inv_n_rheo / k_v) * (ratio ** (inv_n_rheo - 1.0))
                jac = dv_df_m_s_per_n * beta_melt * inv_c
            else:
                v_pred_mm = 0.0
                jac = 0.0
            dx_m += dt_sub * (v_mot_m_s - v_pred_mm * 1e-3) / (1.0 + dt_sub * jac)
            if dx_m < -0.002:
                dx_m = -0.002
            f_spring_new = dx_m * inv_c if dx_m > 0.0 else 0.0
            f_ch_n = one_m_beta * f_ch_n + beta_melt * f_spring_new
            v_noz_mm = (f_ch_n / k_v) ** inv_n_rheo if f_ch_n > 1e-9 else 0.0

        v_noz_mm_s[i] = v_noz_mm

    q_cmd_mm3_s = a_fil_mm2 * v_e_pos
    q_act_mm3_s = a_fil_mm2 * v_noz_mm_s

    # Compute deposited bead width (mm), corner bulge/gap volume (mm^3), and peak extrusion error (%)
    w0 = cfg.line_width_mm
    h0 = cfg.layer_height_mm
    bead_width_mm = np.full(n, w0, dtype=float)
    active = (q_cmd_mm3_s > 0.1) & (v_xy_act_mm_s > 5.0)
    if np.any(active):
        # Deposited cross-section A_act = Q_act / v_xy_act; ideal A_cmd = Q_cmd / v_xy_cmd
        a_act = q_act_mm3_s[active] / np.maximum(v_xy_act_mm_s[active], 5.0)
        a_cmd = q_cmd_mm3_s[active] / np.maximum(v_xy_cmd_mm_s[active], 5.0)
        w_ratio = a_act / np.maximum(a_cmd, 1e-6)
        bead_width_mm[active] = np.clip(w0 * w_ratio, 0.1 * w0, 2.5 * w0)

        # Integrated volumetric bulge + gap error (mm^3) during active printing
        vol_err_mm3 = float(np.sum(np.abs(q_act_mm3_s[active] - q_cmd_mm3_s[active])) * dt)

        # Peak extrusion error (% of nominal flow, 95th percentile to reject 1-tick step edges)
        q_nom = max(float(np.median(q_cmd_mm3_s[active])), 0.5)
        rel_err_pct = 100.0 * np.abs(q_act_mm3_s[active] - q_cmd_mm3_s[active]) / np.maximum(
            q_cmd_mm3_s[active], q_nom
        )
        peak_err_pct = float(np.percentile(rel_err_pct, 95))
        max_w_err_mm = float(np.percentile(np.abs(bead_width_mm[active] - w0), 95))
    else:
        vol_err_mm3 = 0.0
        peak_err_pct = 0.0
        max_w_err_mm = 0.0

    sat_frac = float(sat_count) / max(float(n), 1.0)
    _ = h0
    return q_act_mm3_s, bead_width_mm, vol_err_mm3, peak_err_pct, max_w_err_mm, sat_frac


# ---------------------------------------------------------------------------
# 2. Tricorn Long Thermal MPC vs. PID ODE
# ---------------------------------------------------------------------------


def _simulate_thermal_mpc_vs_pid(
    t_s: np.ndarray,
    q_cmd_mm3_s: np.ndarray,
    q_act_mm3_s: np.ndarray,
    cfg: DigitalTwinConfig,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Simulate 120 W Tricorn Long copper block (18 J/K) under PID vs. flow-feedforward MPC."""
    n = len(t_s)
    dt = float(t_s[1] - t_s[0]) if n > 1 else 1e-4

    t_set = cfg.hotend_target_c
    t_amb = cfg.ambient_temp_c
    p_max = cfg.heater_power_w
    c_blk = cfg.block_heat_capacity_j_per_k
    g_amb = cfg.ambient_loss_w_per_k
    rho_cp = cfg.filament_density_kg_m3 * cfg.filament_cp_j_per_kg_k  # J/(m^3*K)

    alpha_h = dt / (max(cfg.heater_lag_s, dt) + dt)
    alpha_s = dt / (max(cfg.sensor_lag_s, dt) + dt)

    p_amb_ss = g_amb * (t_set - t_amb)

    # --- Reactive PID state (initialized at thermal equilibrium at t_set) ---
    t_blk_pid = t_set
    t_sens_pid = t_set
    p_eff_pid = p_amb_ss
    i_pid = p_amb_ss
    prev_err_pid = 0.0
    t_pid_hist = np.empty(n, dtype=float)

    # --- Physics-feedforward MPC state (Kalico [mpc] model) ---
    t_blk_mpc = t_set
    t_sens_mpc = t_set
    p_eff_mpc = p_amb_ss
    i_mpc = 0.0
    t_mpc_hist = np.empty(n, dtype=float)

    kp_pid = cfg.pid_kp_w_per_k
    ki_pid = cfg.pid_ki_w_per_k_s
    kd_pid = cfg.pid_kd_w_s_per_k
    kp_mpc = cfg.mpc_kp_w_per_k
    ki_mpc = cfg.mpc_ki_w_per_k_s

    for i in range(n):
        t_pid_hist[i] = t_blk_pid
        t_mpc_hist[i] = t_blk_mpc

        q_act_m3_s = float(q_act_mm3_s[i]) * 1e-9
        q_cmd_m3_s = float(q_cmd_mm3_s[i]) * 1e-9

        # PID control (no volumetric flow feedforward, sees lagged thermistor)
        err_pid = t_set - t_sens_pid
        i_pid = max(0.0, min(p_max, i_pid + ki_pid * err_pid * dt))
        d_err = (err_pid - prev_err_pid) / dt
        prev_err_pid = err_pid
        p_cmd_pid = max(0.0, min(p_max, kp_pid * err_pid + i_pid + kd_pid * d_err))

        p_eff_pid += alpha_h * (p_cmd_pid - p_eff_pid)
        p_loss_pid = g_amb * (t_blk_pid - t_amb) + rho_cp * q_act_m3_s * (t_blk_pid - t_amb)
        t_blk_pid += ((p_eff_pid - p_loss_pid) / c_blk) * dt
        t_sens_pid += alpha_s * (t_blk_pid - t_sens_pid)

        # MPC control (ambient + volumetric filament melt enthalpy feedforward + feedback)
        err_mpc = t_set - t_sens_mpc
        i_mpc = max(-30.0, min(30.0, i_mpc + ki_mpc * err_mpc * dt))
        p_ff_mpc = g_amb * (t_set - t_amb) + rho_cp * q_cmd_m3_s * (t_set - t_amb)
        p_cmd_mpc = max(0.0, min(p_max, p_ff_mpc + kp_mpc * err_mpc + i_mpc))

        p_eff_mpc += alpha_h * (p_cmd_mpc - p_eff_mpc)
        p_loss_mpc = g_amb * (t_blk_mpc - t_amb) + rho_cp * q_act_m3_s * (t_blk_mpc - t_amb)
        t_blk_mpc += ((p_eff_mpc - p_loss_mpc) / c_blk) * dt
        t_sens_mpc += alpha_s * (t_blk_mpc - t_sens_mpc)

    pid_droop_c = float(max(0.0, t_set - float(np.min(t_pid_hist))))
    mpc_droop_c = float(max(0.0, t_set - float(np.min(t_mpc_hist))))
    return t_pid_hist, t_mpc_hist, pid_droop_c, mpc_droop_c


# ---------------------------------------------------------------------------
# 3. CPAP M106 Spin-Up Lag vs. [cpap_lookahead]
# ---------------------------------------------------------------------------


def _simulate_cpap_spinup(
    t_s: np.ndarray,
    v_xy_act_mm_s: np.ndarray,
    moves: list[Move2D],
    lead_s: float,
    cfg: DigitalTwinConfig,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Compare stock M106 (200 ms spin-up lag) vs. [cpap_lookahead] (200 ms pre-ramp) on bridges/overhangs."""
    n = len(t_s)
    dt = float(t_s[1] - t_s[0]) if n > 1 else 1e-4

    base_d = cfg.cpap_base_duty
    bridge_d = cfg.cpap_bridge_duty
    ready_d = cfg.cpap_cooling_ready_duty
    spinup_s = max(cfg.cpap_spinup_ms * 1e-3, 1e-4)
    lookahead_s = max(cfg.cpap_lookahead_ms * 1e-3, 0.0)

    # Identify bridge/overhang time intervals
    is_bridge = np.zeros(n, dtype=bool)
    cmd_stock = np.full(n, base_d, dtype=float)
    cmd_lookahead = np.full(n, base_d, dtype=float)

    for m in moves:
        if m.feature in ("bridge", "overhang"):
            t0 = lead_s + m.t_start_s
            t1 = lead_s + m.t_end_s
            is_bridge |= (t_s >= t0) & (t_s <= t1)
            cmd_stock[(t_s >= t0) & (t_s <= t1)] = bridge_d
            t0_la = max(0.0, t0 - lookahead_s)
            cmd_lookahead[(t_s >= t0_la) & (t_s <= t1)] = bridge_d

    # First-order blower spin-up dynamics: reaches 90% of step in spinup_s -> tau = spinup_s / ln(10)
    tau_fan = spinup_s / math.log(10.0)
    alpha_fan = dt / (tau_fan + dt)

    duty_stock = np.empty(n, dtype=float)
    duty_la = np.empty(n, dtype=float)
    ds_cur = float(cmd_stock[0])
    dl_cur = float(cmd_lookahead[0])

    for i in range(n):
        ds_cur += alpha_fan * (float(cmd_stock[i]) - ds_cur)
        dl_cur += alpha_fan * (float(cmd_lookahead[i]) - dl_cur)
        duty_stock[i] = ds_cur
        duty_la[i] = dl_cur

    ds_mm = v_xy_act_mm_s * dt
    bridge_total_mm = float(np.sum(ds_mm[is_bridge]))
    stock_uncooled_mm = float(np.sum(ds_mm[is_bridge & (duty_stock < ready_d)]))
    la_uncooled_mm = float(np.sum(ds_mm[is_bridge & (duty_la < ready_d)]))
    return duty_stock, duty_la, bridge_total_mm, stock_uncooled_mm, la_uncooled_mm


# ---------------------------------------------------------------------------
# 4. VFA Surface Striation Model
# ---------------------------------------------------------------------------


def _compute_vfa_surface_profile(
    sim_2d: Sim2DResult,
    params: PlantParams,
    cfg: DigitalTwinConfig,
    lead_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float], float, float]:
    """Compute spatial wall-surface height profile `z_surface(s)` (um) and VFA RMS/peak metrics."""
    # Select outer_wall samples if present; otherwise all extruding moves
    if "outer_wall" in sim_2d.feature_names:
        ow_idx = sim_2d.feature_names.index("outer_wall")
        mask = sim_2d.feature_idx == ow_idx
        target_moves = [m for m in sim_2d.moves if m.feature == "outer_wall"]
    else:
        target_moves = [m for m in sim_2d.moves if not m.is_travel and m.de_mm > 0.0]
        if not target_moves:
            target_moves = list(sim_2d.moves)
        mask = np.ones(len(sim_2d.t_s), dtype=bool)

    idx = np.flatnonzero(mask)
    if len(idx) < 4:
        idx = np.arange(len(sim_2d.t_s))

    x_act = sim_2d.x_act_mm[idx]
    y_act = sim_2d.y_act_mm[idx]
    t_sub = sim_2d.t_s[idx]

    # Cumulative arc length s along the wall (mm)
    dx = np.diff(x_act, prepend=x_act[0])
    dy = np.diff(y_act, prepend=y_act[0])
    s_raw = np.cumsum(np.hypot(dx, dy))
    s_total = float(s_raw[-1])
    if s_total < 0.5:
        s_grid = np.linspace(0.0, 1.0, 20)
        z0 = np.zeros_like(s_grid)
        return s_grid, z0, z0, z0, [], 0.0, 0.0

    # Signed normal contour error along active moves (um)
    signed_err_um = np.zeros(len(idx), dtype=float)
    corner_s_mm: list[float] = []
    for mi, m in enumerate(target_moves):
        t0 = lead_s + m.t_start_s
        t1 = lead_s + m.t_end_s
        seg = (t_sub >= t0) & (t_sub <= t1)
        if not np.any(seg):
            continue
        # Signed perpendicular deviation: cross((p - p0), u) = (x - x0)*uy - (y - y0)*ux
        perp_mm = (x_act[seg] - m.x0_mm) * m.uy - (y_act[seg] - m.y0_mm) * m.ux
        signed_err_um[seg] = perp_mm * 1000.0
        if mi > 0:
            first_i = int(np.flatnonzero(seg)[0])
            corner_s_mm.append(float(s_raw[first_i]))

    # Resample onto a uniform spatial grid s_wall_mm
    ds = max(cfg.wall_sample_spacing_mm, s_total / 2000.0)
    n_s = max(64, int(round(s_total / ds)) + 1)
    s_wall = np.linspace(0.0, s_total, n_s)

    # Ensure strictly increasing s_raw for np.interp
    s_mono, uniq_idx = np.unique(s_raw, return_index=True)
    x_s = np.interp(s_wall, s_mono, x_act[uniq_idx])
    y_s = np.interp(s_wall, s_mono, y_act[uniq_idx])
    z_contour = np.interp(s_wall, s_mono, signed_err_um[uniq_idx])

    # CoreXY belt coordinates s_A = x + y, s_B = x - y (mm)
    s_a = x_s + y_s
    s_b = x_s - y_s
    rot_mm = max(params.rotation_distance_mm, 1.0)
    pitch_mm = max(cfg.belt_pitch_mm, 0.5)

    # 50x/rev motor cogging + 2 mm GT2 belt tooth-mesh + 1x/rev pulley runout
    z_cog = (
        cfg.vfa_cogging_amp_um
        * 0.5
        * (
            np.sin(2.0 * math.pi * 50.0 * s_a / rot_mm)
            + np.sin(2.0 * math.pi * 50.0 * s_b / rot_mm)
        )
    )
    z_belt = (
        cfg.vfa_belt_mesh_amp_um
        * 0.5
        * (
            np.sin(2.0 * math.pi * s_a / pitch_mm)
            + np.sin(2.0 * math.pi * s_b / pitch_mm)
        )
    )
    z_runout = (
        cfg.vfa_pulley_runout_amp_um
        * 0.5
        * (
            np.sin(2.0 * math.pi * s_a / rot_mm + 0.4)
            + np.sin(2.0 * math.pi * s_b / rot_mm + 1.1)
        )
    )

    z_periodic = z_cog + z_belt + z_runout
    z_surface = z_contour + z_periodic
    vfa_rms_um = float(np.sqrt(np.mean(z_surface ** 2)))
    vfa_peak_um = float(np.max(np.abs(z_surface)))
    return s_wall, z_surface, z_contour, z_periodic, corner_s_mm, vfa_rms_um, vfa_peak_um


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------


def simulate_digital_twin(
    sim_2d: Sim2DResult,
    params: PlantParams,
    config: DigitalTwinConfig | None = None,
) -> DigitalTwinResult:
    """Run the Virtual Printed-Part Surface & Coupled Extrusion Simulator on a 2D SIL run."""
    cfg = config or DigitalTwinConfig()
    lead_s = _infer_lead_time_s(sim_2d)

    # Resample 25 kHz Sim2DResult onto a ~5 kHz ODE grid (stride 5) for fast, crisp integration
    n_orig = len(sim_2d.t_s)
    dt_orig = float(sim_2d.t_s[1] - sim_2d.t_s[0]) if n_orig > 1 else 4e-5
    stride = max(1, int(round(2e-4 / max(dt_orig, 1e-6))))
    t_s = sim_2d.t_s[::stride].copy()
    x_act = sim_2d.x_act_mm[::stride]
    y_act = sim_2d.y_act_mm[::stride]
    dt = float(t_s[1] - t_s[0]) if len(t_s) > 1 else 2e-4

    vx_act = np.gradient(x_act, dt)
    vy_act = np.gradient(y_act, dt)
    v_xy_act = np.hypot(vx_act, vy_act)

    v_e_cmd, v_xy_cmd, _ = _reconstruct_extrusion_and_move_index(t_s, sim_2d.moves, lead_s)
    a_fil_mm2 = 0.25 * math.pi * (cfg.filament_diameter_mm ** 2)
    q_cmd = a_fil_mm2 * np.maximum(0.0, v_e_cmd)
    v_e_max = float(np.max(v_e_cmd)) if len(v_e_cmd) > 0 else 5.0

    # 1. Coupled Melt-Pressure & linear vs. recipr Nonlinear Bowden PA ODE
    c_um_per_n = cfg.effective_compliance_um_per_n
    c_mm_per_n = c_um_per_n * 1e-3
    k_lin, a_nl, b_nl = _fit_pa_models(
        c_mm_per_n,
        cfg.melt_rheology_k_n_per_mm_s_n,
        cfg.melt_rheology_n,
        max(v_e_max, 4.0),
    )

    q_lin, w_lin, bulge_lin, err_lin, w_err_lin, sat_lin = _integrate_bowden_pa_ode(
        t_s,
        v_e_cmd,
        v_xy_cmd,
        v_xy_act,
        cfg,
        mode="linear",
        k_lin=k_lin,
        a_nl=a_nl,
        b_nl=b_nl,
    )
    q_rec, w_rec, bulge_rec, err_rec, w_err_rec, sat_rec = _integrate_bowden_pa_ode(
        t_s,
        v_e_cmd,
        v_xy_cmd,
        v_xy_act,
        cfg,
        mode="recipr",
        k_lin=k_lin,
        a_nl=a_nl,
        b_nl=b_nl,
    )

    # 2. Tricorn Long Thermal MPC vs. PID ODE on actual 2D flow profile
    t_pid, t_mpc, pid_droop, mpc_droop = _simulate_thermal_mpc_vs_pid(t_s, q_cmd, q_rec, cfg)

    # 3. CPAP M106 Spin-Up Lag vs. [cpap_lookahead]
    cpap_stock, cpap_la, bridge_tot, stock_unc, la_unc = _simulate_cpap_spinup(
        t_s, v_xy_act, sim_2d.moves, lead_s, cfg
    )

    # 4. VFA Surface Striation Model
    s_wall, z_surf, z_cont, z_per, corner_s, vfa_rms, vfa_pk = _compute_vfa_surface_profile(
        sim_2d, params, cfg, lead_s
    )

    return DigitalTwinResult(
        printer_name=params.name,
        source=sim_2d.source,
        config=cfg,
        t_s=t_s,
        q_cmd_mm3_s=q_cmd,
        q_linear_mm3_s=q_lin,
        q_recipr_mm3_s=q_rec,
        bead_width_linear_mm=w_lin,
        bead_width_recipr_mm=w_rec,
        compliance_um_per_n=c_um_per_n,
        linear_pa_k_s=k_lin,
        recipr_pa_a_s=a_nl,
        recipr_pa_b_s_per_mm=b_nl,
        linear_corner_bulge_mm3=bulge_lin,
        recipr_corner_bulge_mm3=bulge_rec,
        linear_peak_extrusion_err_pct=err_lin,
        recipr_peak_extrusion_err_pct=err_rec,
        linear_max_bead_width_err_mm=w_err_lin,
        recipr_max_bead_width_err_mm=w_err_rec,
        linear_e_sat_frac=sat_lin,
        recipr_e_sat_frac=sat_rec,
        t_block_pid_c=t_pid,
        t_block_mpc_c=t_mpc,
        pid_peak_droop_c=pid_droop,
        mpc_peak_droop_c=mpc_droop,
        peak_flow_mm3_s=float(np.max(q_cmd)) if len(q_cmd) > 0 else 0.0,
        cpap_duty_stock=cpap_stock,
        cpap_duty_lookahead=cpap_la,
        bridge_total_mm=bridge_tot,
        stock_uncooled_bridge_mm=stock_unc,
        lookahead_uncooled_bridge_mm=la_unc,
        s_wall_mm=s_wall,
        z_surface_um=z_surf,
        z_contour_um=z_cont,
        z_vfa_periodic_um=z_per,
        wall_corner_s_mm=corner_s,
        vfa_rms_um=vfa_rms,
        vfa_peak_um=vfa_pk,
    )


# ---------------------------------------------------------------------------
# Self-Contained Dark-Themed HTML / Inline-SVG Virtual Ringing/VFA Tower Report
# ---------------------------------------------------------------------------


def _downsample_idx(n: int, max_pts: int = 500) -> np.ndarray:
    if n <= max_pts:
        return np.arange(n, dtype=np.int64)
    return np.linspace(0, n - 1, max_pts, dtype=np.int64)


def _svg_raking_light_wall(dt_res: DigitalTwinResult, width: int = 1120, height: int = 290) -> str:
    """Render virtual raking-light wall striation strip + spatial surface profile z(s)."""
    pad_l, pad_r, pad_t, pad_b = 56, 20, 26, 38
    pw = width - pad_l - pad_r
    strip_h = 98
    gap_h = 18
    trace_t = pad_t + strip_h + gap_h
    trace_h = height - trace_t - pad_b

    s = dt_res.s_wall_mm
    z = dt_res.z_surface_um
    s_max = max(float(s[-1]), 1.0)
    z_lim = max(float(np.max(np.abs(z))) * 1.18, 12.0)

    # Local slope dz/ds (um/mm = mrad) drives overhead grazing/raking light shading
    ds = float(s[1] - s[0]) if len(s) > 1 else 0.05
    slope = np.gradient(z, max(ds, 1e-4))
    slope_scale = max(float(np.percentile(np.abs(slope), 95)), 8.0)

    def sx(sv: float) -> float:
        return pad_l + (sv / s_max) * pw

    def sy_z(zv: float) -> float:
        return trace_t + trace_h * (0.5 - 0.5 * (zv / z_lim))

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Virtual raking-light wall striation strip">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0d1117"/>',
        f'<text x="{pad_l}" y="16" fill="#c9d1d9" font-size="10.5" font-weight="600">'
        f'Virtual Raking-Light Wall Surface (Overhead Grazing Light &middot; 50x Cogging + 2 mm GT2 + 1x Runout + 2D Contour)</text>',
    ]

    # Raking-light vertical striation columns
    n_cols = min(320, len(s))
    col_idx = _downsample_idx(len(s), n_cols)
    col_w = pw / max(len(col_idx) - 1, 1)
    for k in range(len(col_idx) - 1):
        i0 = int(col_idx[k])
        sl = float(slope[i0]) / slope_scale
        # Grazing Lambertian + subtle specular gleam in dark metallic-satin PLA palette
        illum = max(0.0, min(1.0, 0.44 + 0.34 * math.tanh(1.1 * sl) + 0.16 * max(0.0, sl) ** 2))
        r = int(round(28 + illum * 155))
        g = int(round(36 + illum * 170))
        b = int(round(48 + illum * 185))
        x_c = pad_l + k * col_w
        parts.append(
            f'<rect x="{x_c:.2f}" y="{pad_t}" width="{col_w + 0.6:.2f}" height="{strip_h}" '
            f'fill="rgb({r},{g},{b})"/>'
        )

    # Subtle horizontal FDM 0.20 mm layer-line bands over the wall strip
    for ly in range(pad_t + 6, pad_t + strip_h, 7):
        parts.append(
            f'<line x1="{pad_l}" y1="{ly}" x2="{pad_l + pw}" y2="{ly}" '
            f'stroke="#0d1117" stroke-width="1" opacity="0.22"/>'
        )
    parts.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{strip_h}" '
        f'fill="none" stroke="#30363d" stroke-width="1.2"/>'
    )

    # 90-degree corner markers across both the raking-light strip and the z(s) profile
    for cs in dt_res.wall_corner_s_mm:
        cx = sx(cs)
        parts.append(
            f'<line x1="{cx:.1f}" y1="{pad_t}" x2="{cx:.1f}" y2="{trace_t + trace_h}" '
            f'stroke="#d29922" stroke-width="1" stroke-dasharray="3 3" opacity="0.75"/>'
        )

    # z_surface(s) trace grid and ticks
    for k in range(5):
        frac = k / 4.0
        gy = trace_t + frac * trace_h
        zv = z_lim * (1.0 - 2.0 * frac)
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + pw}" y2="{gy:.1f}" stroke="#21262d" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{gy + 3:.1f}" fill="#8b949e" font-size="10" text-anchor="end">{zv:+.0f}</text>')
    for k in range(6):
        frac = k / 5.0
        gx = pad_l + frac * pw
        parts.append(f'<text x="{gx:.1f}" y="{trace_t + trace_h + 15}" fill="#8b949e" font-size="10" text-anchor="middle">{s_max * frac:.1f}</text>')

    t_idx = _downsample_idx(len(s), 600)
    pts_per = [f"{sx(float(s[i])):.2f},{sy_z(float(dt_res.z_vfa_periodic_um[i])):.2f}" for i in t_idx]
    pts_tot = [f"{sx(float(s[i])):.2f},{sy_z(float(z[i])):.2f}" for i in t_idx]
    parts.append(f'<polyline points="{" ".join(pts_per)}" fill="none" stroke="#8b949e" stroke-width="1.1" stroke-dasharray="3 2" opacity="0.8"/>')
    parts.append(f'<polyline points="{" ".join(pts_tot)}" fill="none" stroke="#58a6ff" stroke-width="1.7"/>')

    parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{height - 6}" fill="#8b949e" font-size="11" text-anchor="middle">Wall Arc Length s (mm)</text>')
    parts.append(f'<text x="14" y="{trace_t + trace_h / 2:.1f}" fill="#58a6ff" font-size="11" text-anchor="middle" transform="rotate(-90 14 {trace_t + trace_h / 2:.1f})">z_surface (um)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_bead_width_trace(dt_res: DigitalTwinResult, width: int = 540, height: int = 255) -> str:
    """Render deposited bead width (mm) trace comparing linear vs. recipr Nonlinear PA."""
    pad_l, pad_r, pad_t, pad_b = 54, 18, 28, 38
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    t_ms = dt_res.t_s * 1000.0
    t_max = max(float(t_ms[-1]), 1.0)
    w0 = dt_res.config.line_width_mm
    w_all = np.concatenate([dt_res.bead_width_linear_mm, dt_res.bead_width_recipr_mm])
    w_lo = min(float(np.min(w_all)) - 0.03, w0 - 0.12)
    w_hi = max(float(np.max(w_all)) + 0.03, w0 + 0.12)
    w_lo = max(0.0, w_lo)

    def sx(tm: float) -> float:
        return pad_l + (tm / t_max) * pw

    def sy(wv: float) -> float:
        return pad_t + ph - ((wv - w_lo) / max(w_hi - w_lo, 1e-4)) * ph

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Deposited bead width comparison">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0d1117"/>',
    ]

    for k in range(5):
        frac = k / 4.0
        gy = pad_t + frac * ph
        wv = w_hi - frac * (w_hi - w_lo)
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + pw}" y2="{gy:.1f}" stroke="#21262d" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{gy + 3:.1f}" fill="#8b949e" font-size="10" text-anchor="end">{wv:.2f}</text>')
    for k in range(5):
        frac = k / 4.0
        gx = pad_l + frac * pw
        parts.append(f'<text x="{gx:.1f}" y="{pad_t + ph + 14}" fill="#8b949e" font-size="10" text-anchor="middle">{t_max * frac:.0f}</text>')

    # Nominal bead width reference line
    y_nom = sy(w0)
    parts.append(f'<line x1="{pad_l}" y1="{y_nom:.1f}" x2="{pad_l + pw}" y2="{y_nom:.1f}" stroke="#8b949e" stroke-width="1" stroke-dasharray="4 3" opacity="0.75"/>')

    idx = _downsample_idx(len(dt_res.t_s), 520)
    pts_lin = [f"{sx(float(t_ms[i])):.2f},{sy(float(dt_res.bead_width_linear_mm[i])):.2f}" for i in idx]
    pts_rec = [f"{sx(float(t_ms[i])):.2f},{sy(float(dt_res.bead_width_recipr_mm[i])):.2f}" for i in idx]
    parts.append(f'<polyline points="{" ".join(pts_lin)}" fill="none" stroke="#f0883e" stroke-width="1.5" stroke-dasharray="4 2" opacity="0.9"/>')
    parts.append(f'<polyline points="{" ".join(pts_rec)}" fill="none" stroke="#3fb950" stroke-width="1.8"/>')

    parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{height - 6}" fill="#8b949e" font-size="11" text-anchor="middle">Time (ms)</text>')
    parts.append(f'<text x="14" y="{pad_t + ph / 2:.1f}" fill="#8b949e" font-size="11" text-anchor="middle" transform="rotate(-90 14 {pad_t + ph / 2:.1f})">Bead Width (mm)</text>')

    legend = [
        ("#3fb950", f"recipr PA ({dt_res.recipr_corner_bulge_mm3:.3f} mm^3)"),
        ("#f0883e", f"linear PA ({dt_res.linear_corner_bulge_mm3:.3f} mm^3)"),
        ("#8b949e", f"Nominal {w0:.2f} mm"),
    ]
    lx = pad_l + 4
    for col, lbl in legend:
        parts.append(f'<rect x="{lx}" y="8" width="9" height="6" rx="1" fill="{col}"/>')
        parts.append(f'<text x="{lx + 12}" y="15" fill="#c9d1d9" font-size="9.5">{html.escape(lbl)}</text>')
        lx += max(110, 18 + len(lbl) * 5.6)

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_thermal_droop_trace(dt_res: DigitalTwinResult, width: int = 540, height: int = 255) -> str:
    """Render Tricorn Long hotend block temperature droop: MPC vs. PID."""
    pad_l, pad_r, pad_t, pad_b = 54, 18, 28, 38
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    t_ms = dt_res.t_s * 1000.0
    t_max = max(float(t_ms[-1]), 1.0)
    t_set = dt_res.config.hotend_target_c
    t_min = min(float(np.min(dt_res.t_block_pid_c)), float(np.min(dt_res.t_block_mpc_c)), t_set - 0.5)
    t_lo = t_min - max(0.15 * (t_set - t_min), 0.1)
    t_hi = max(float(np.max(dt_res.t_block_mpc_c)), float(np.max(dt_res.t_block_pid_c)), t_set) + 0.15

    def sx(tm: float) -> float:
        return pad_l + (tm / t_max) * pw

    def sy(tv: float) -> float:
        return pad_t + ph - ((tv - t_lo) / max(t_hi - t_lo, 1e-4)) * ph

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MPC vs PID hotend temperature droop">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0d1117"/>',
    ]

    for k in range(5):
        frac = k / 4.0
        gy = pad_t + frac * ph
        tv = t_hi - frac * (t_hi - t_lo)
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + pw}" y2="{gy:.1f}" stroke="#21262d" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{gy + 3:.1f}" fill="#8b949e" font-size="10" text-anchor="end">{tv:.2f}</text>')
    for k in range(5):
        frac = k / 4.0
        gx = pad_l + frac * pw
        parts.append(f'<text x="{gx:.1f}" y="{pad_t + ph + 14}" fill="#8b949e" font-size="10" text-anchor="middle">{t_max * frac:.0f}</text>')

    y_set = sy(t_set)
    parts.append(f'<line x1="{pad_l}" y1="{y_set:.1f}" x2="{pad_l + pw}" y2="{y_set:.1f}" stroke="#8b949e" stroke-width="1" stroke-dasharray="4 3" opacity="0.75"/>')

    idx = _downsample_idx(len(dt_res.t_s), 520)
    pts_pid = [f"{sx(float(t_ms[i])):.2f},{sy(float(dt_res.t_block_pid_c[i])):.2f}" for i in idx]
    pts_mpc = [f"{sx(float(t_ms[i])):.2f},{sy(float(dt_res.t_block_mpc_c[i])):.2f}" for i in idx]
    parts.append(f'<polyline points="{" ".join(pts_pid)}" fill="none" stroke="#f85149" stroke-width="1.7"/>')
    parts.append(f'<polyline points="{" ".join(pts_mpc)}" fill="none" stroke="#58a6ff" stroke-width="1.9"/>')

    parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{height - 6}" fill="#8b949e" font-size="11" text-anchor="middle">Time (ms)</text>')
    parts.append(f'<text x="14" y="{pad_t + ph / 2:.1f}" fill="#8b949e" font-size="11" text-anchor="middle" transform="rotate(-90 14 {pad_t + ph / 2:.1f})">Hotend Block Temp (C)</text>')

    legend = [
        ("#58a6ff", f"MPC droop {dt_res.mpc_peak_droop_c:.3f} C"),
        ("#f85149", f"PID droop {dt_res.pid_peak_droop_c:.3f} C"),
        ("#8b949e", f"Target {t_set:.0f} C"),
    ]
    lx = pad_l + 4
    for col, lbl in legend:
        parts.append(f'<rect x="{lx}" y="8" width="9" height="6" rx="1" fill="{col}"/>')
        parts.append(f'<text x="{lx + 12}" y="15" fill="#c9d1d9" font-size="9.5">{html.escape(lbl)}</text>')
        lx += max(112, 18 + len(lbl) * 5.6)

    parts.append("</svg>")
    return "\n".join(parts)


def write_digital_twin_html(
    dt_res: DigitalTwinResult,
    out_path: str | pathlib.Path,
) -> pathlib.Path:
    """Write a self-contained, zero-external-dependency dark-themed HTML/SVG Digital Twin report."""
    dest = pathlib.Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    svg_wall = _svg_raking_light_wall(dt_res)
    svg_bead = _svg_bead_width_trace(dt_res)
    svg_temp = _svg_thermal_droop_trace(dt_res)

    cfg = dt_res.config
    pa_cut_pct = (
        100.0 * (1.0 - dt_res.recipr_corner_bulge_mm3 / dt_res.linear_corner_bulge_mm3)
        if dt_res.linear_corner_bulge_mm3 > 1e-9
        else 0.0
    )
    mpc_cut_pct = (
        100.0 * (1.0 - dt_res.mpc_peak_droop_c / dt_res.pid_peak_droop_c)
        if dt_res.pid_peak_droop_c > 1e-9
        else 0.0
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>PrintSim Digital Twin Ringing/VFA Tower — {html.escape(dt_res.printer_name)}</title>
<style>
  :root {{
    --bg: #0d1117;
    --card: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --pass: #3fb950;
    --warn: #d29922;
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
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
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
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    background: rgba(88,166,255,0.16);
    color: var(--accent);
    border: 1px solid rgba(88,166,255,0.45);
  }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
  }}
  .kpi .lbl {{ color: var(--muted); font-size: 0.73rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 1.18rem; font-weight: 600; margin-top: 4px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .kpi .subv {{ color: var(--pass); font-size: 0.76rem; margin-top: 2px; }}
  .grid2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(510px, 1fr));
    gap: 16px;
    margin-bottom: 16px;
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
  }}
  footer {{ color: var(--muted); font-size: 0.78rem; text-align: center; margin-top: 10px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Virtual Ringing/VFA Tower &amp; Coupled Extrusion Digital Twin — {html.escape(dt_res.printer_name)}</h1>
      <div class="sub">
        Bowden: {cfg.bowden_length_mm:.0f} mm ({dt_res.compliance_um_per_n:.1f} &mu;m/N, e_amax={cfg.e_amax_mm_s2:,.0f} mm/s&sup2;) &middot;
        Hotend: {cfg.heater_power_w:.0f} W / {cfg.block_heat_capacity_j_per_k:.0f} J/K @ {cfg.hotend_target_c:.0f} &deg;C &middot;
        CPAP: {cfg.cpap_spinup_ms:.0f} ms lag vs. {cfg.cpap_lookahead_ms:.0f} ms lookahead &middot;
        Source: {html.escape(dt_res.source)}
      </div>
    </div>
    <span class="badge">DIGITAL TWIN SIL</span>
  </header>

  <div class="kpis">
    <div class="kpi">
      <div class="lbl">VFA Wall RMS / Peak</div>
      <div class="val">{dt_res.vfa_rms_um:.2f} / {dt_res.vfa_peak_um:.1f} &mu;m</div>
      <div class="subv">50x cog + 2 mm GT2 + 1x runout</div>
    </div>
    <div class="kpi">
      <div class="lbl">Corner Bulge/Gap (recipr vs lin)</div>
      <div class="val">{dt_res.recipr_corner_bulge_mm3:.3f} vs {dt_res.linear_corner_bulge_mm3:.3f} mm&sup3;</div>
      <div class="subv">recipr cuts error by {pa_cut_pct:+.1f}%</div>
    </div>
    <div class="kpi">
      <div class="lbl">Peak Extrusion Err (recipr vs lin)</div>
      <div class="val">{dt_res.recipr_peak_extrusion_err_pct:.1f}% vs {dt_res.linear_peak_extrusion_err_pct:.1f}%</div>
      <div class="subv">Max bead &Delta;W: {dt_res.recipr_max_bead_width_err_mm:.3f} mm</div>
    </div>
    <div class="kpi">
      <div class="lbl">Hotend Droop (MPC vs PID)</div>
      <div class="val">{dt_res.mpc_peak_droop_c:.3f} vs {dt_res.pid_peak_droop_c:.3f} &deg;C</div>
      <div class="subv">MPC cuts droop by {mpc_cut_pct:+.1f}%</div>
    </div>
    <div class="kpi">
      <div class="lbl">Uncooled Bridge (Lookahead vs M106)</div>
      <div class="val">{dt_res.lookahead_uncooled_bridge_mm:.1f} vs {dt_res.stock_uncooled_bridge_mm:.1f} mm</div>
      <div class="subv">Total bridge: {dt_res.bridge_total_mm:.1f} mm</div>
    </div>
  </div>

  <div class="card">
    <h2>1. Virtual Raking-Light Wall Striation Strip &amp; Surface Height Profile z(s)</h2>
    {svg_wall}
  </div>

  <div class="grid2">
    <div class="card">
      <h2>2. Deposited Bead Width &amp; Corner Bulge Trace (recipr vs. linear PA)</h2>
      {svg_bead}
    </div>
    <div class="card">
      <h2>3. Tricorn Long 120 W Hotend Temperature Droop (MPC vs. PID)</h2>
      {svg_temp}
    </div>
  </div>

  <footer>Generated by PrintSim Digital Twin SIL &middot; Coupled Bowden PA + Tricorn Long MPC + CPAP Lookahead + VFA Raking-Light Surface</footer>
</div>
</body>
</html>
"""
    dest.write_text(doc, encoding="utf-8")
    return dest

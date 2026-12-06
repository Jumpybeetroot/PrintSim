"""Kinematics (CoreXY, Cartesian, Delta), motor torque curves, and belt dynamics."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from printsim.geometry.builder import AssemblyModel
from printsim.kinematics.motor_heat import RotaryWinding, estimate_rotary_winding, installed_xy_steppers
from printsim.schema import (
    BeltSpec,
    PrinterSpec,
    StepperSpec,
    get_material,
    resolve_bearing_clearance,
    resolve_belt,
    resolve_belt_routing,
    resolve_gantry_bracket,
)


@dataclass
class InstalledBelt:
    axis: str
    belt: BeltSpec
    steel_fatigue: bool
    bend_fatigue: bool
    creep: bool


def _installed_belt(
    axis: str,
    belt: BeltSpec,
    chamber_c: float,
    reverse_bend: bool,
    capstan: object | None = None,
) -> InstalledBelt:
    cap_drum_mm = getattr(capstan, "drum_diameter_mm", None) if capstan is not None else None
    is_cap = belt.is_capstan_media
    if is_cap:
        d_cable_mm = float(belt.cable_diameter_mm or belt.band_thickness_mm or 0.051)
        eff_drum_mm = (
            float(cap_drum_mm)
            if cap_drum_mm is not None
            else max(belt.pitch_diameter_mm - (d_cable_mm if belt.body_material != "steel_band" else 0.0), 4.0)
        )
        small_pulley = eff_drum_mm + 0.25 < belt.min_back_idler_diameter_mm
        small_idler = (
            belt.back_idler_diameter_mm is not None
            and float(belt.back_idler_diameter_mm) + 0.25 < belt.min_back_idler_diameter_mm
        )
        small_band_drum = small_pulley
    else:
        small_pulley = belt.pulley_teeth < belt.min_pulley_teeth
        small_idler = reverse_bend and belt.effective_back_idler_diameter_mm + 0.25 < belt.min_back_idler_diameter_mm
        small_band_drum = False

    steel_fatigue = (
        (belt.core == "steel" or belt.body_material in ("steel_band", "wire_rope"))
        and (
            (belt.type.startswith("gt2_") and belt.pulley_teeth <= 24)
            or small_pulley
            or small_idler
            or small_band_drum
        )
    )
    creep = (
        (belt.core == "aramid" and belt.pretension_n > 25.0)
        or (belt.body_material == "tpu" and chamber_c > 55.0 and belt.pretension_n > 30.0)
        or (belt.type == "capstan_dyneema_sk99_1_0mm" and (belt.pretension_n > 35.0 or chamber_c > 45.0))
        or (belt.type == "capstan_dyneema_dm20_1_2mm" and chamber_c > 55.0)
    )
    return InstalledBelt(axis, belt, steel_fatigue, small_pulley or small_idler or steel_fatigue, creep)


@dataclass
class KinematicsReport:
    architecture: str
    build_volume_liters: float
    frame_volume_liters: float
    packaging_efficiency_pct: float
    max_motor_rpm: float
    available_torque_at_vmax_nm: float
    required_torque_x_nm: float
    required_torque_y_nm: float
    torque_safety_margin: float
    max_safe_accel_motor_mm_s2: float
    step_skip_risk: bool
    belt_peak_tension_n: float
    belt_slip_risk: bool
    delta_workspace_valid: bool = True
    drive_mode: str = "2wd"
    drive_type: str = "open_loop_stepper"
    xy_motor_count: int = 2
    belt_pluck_freq_150mm_hz: float = 0.0
    belt_max_working_tension_n: float = 58.0
    belt_overtension_risk: bool = False
    shaft_bending_risk: bool = False
    frame_belt_preload_n: float = 0.0
    motor_run_current_a: float = 1.2
    motor_stiffness_n_per_mm: float = 0.0
    belt_stiffness_n_per_mm: float = 0.0
    bracket_material: str = "abs_printed"
    bracket_stiffness_n_per_mm: float = 0.0
    # Structure in series with the belts and motors on X (N/mm): the FE stiffness between the belt
    # pulleys for a CoreXY (brackets + frame + XY joints), the bracket term otherwise.
    drive_structure_stiffness_n_per_mm: float = 0.0
    drive_structure_source: str = "material_bracket"
    bracket_creep_risk: bool = False
    drive_stiffness_n_per_mm: float = 0.0
    motor_voltage_efficiency_pct: float = 100.0
    motor_heat_w_each: float = 0.0
    # Per-motor RMS phase current behind motor_heat_w_each (A): run_current_a for open- and
    # closed-loop steppers; the current the peak torque needs (capped at run_current_a) for FOC.
    motor_rms_current_a: float = 0.0
    # Per-motor worst-direction torque at max_accel incl. rotor inertia & friction (N*m).
    required_torque_peak_nm: float = 0.0
    motor_est_temp_c: float = 50.0
    motor_max_winding_temp_c: float = 130.0
    motor_thermal_risk: bool = False
    motor_overcurrent_risk: bool = False
    tooth_mesh_stiffness_n_per_mm: float = 0.0
    idler_shaft_stiffness_n_per_mm: float = 0.0
    idler_shaft_deflection_um: float = 0.0
    bearing_play_um: float = 7.5
    bracket_modulus_retention_pct: float = 100.0
    belt_routing: str = "stock_corexy"
    steel_core_fatigue_risk: bool = False
    belt_bend_fatigue_risk: bool = False
    belt_creep_risk: bool = False
    belt_min_pulley_teeth: int = 16
    belt_min_back_idler_mm: float = 12.0
    belt_back_idler_mm: float = 12.7
    belt_body_material: str = "epdm"
    belt_thermal_retention_pct: float = 100.0
    belt_label: str = "Gates 2GT 6mm (fiberglass)"
    belt_validation_tier: str = "proven"
    belt_theoretical_summary: str = ""
    belt_practical_issues: list[str] = field(default_factory=list)
    pulley_circumference_mm: float = 40.0
    vfa_belt_tooth_speed_range_mm_s: list[float] = field(default_factory=lambda: [60.0, 110.0])
    custom_bracket_active: bool = False
    custom_bracket_label: str = ""
    motor_max_accel_x_mm_s2: float = 0.0
    motor_max_accel_y_mm_s2: float = 0.0
    motor_max_accel_mm_s2: float = 0.0
    belt_max_accel_mm_s2: float = 0.0
    motor_max_velocity_mm_s: float = 0.0
    shaper_l1_accel_factor: float = 1.0
    rail_friction_x_n: float = 0.0
    rail_friction_y_n: float = 0.0
    motor_velocity_limit_source: str = "motor_voltage"
    motor_velocity_limit_axis: str | None = None
    required_thrust_x_n: float = 0.0
    required_thrust_y_n: float = 0.0
    belt_slip_pretension_n: float = 0.0
    motor_winding_axis: str | None = "XY"
    motor_rated_current_a: float | None = None
    motor_insulation_class: str | None = None
    rotary_windings: list[RotaryWinding] = field(default_factory=list)
    installed_belts: list[InstalledBelt] = field(default_factory=list)
    belt_max_accel_x_mm_s2: float | None = None
    belt_max_accel_y_mm_s2: float | None = None
    belt_center_slack_load_share: float = 0.5
    belt_worst_slack_load_share: float = 0.5
    belt_min_slack_tension_n: float = 0.0
    belt_teeth_in_mesh: float = 10.0
    belt_span_unloading_risk: bool = False
    belt_tooth_jump_risk: bool = False
    foc_uncompensated_vel_lag_um: float | None = None
    foc_vel_ff_accel_lag_um: float | None = None
    capstan: dict | None = None

    def to_dict(self) -> dict:
        result = {
            "architecture": self.architecture,
            "build_volume_liters": round(self.build_volume_liters, 2),
            "frame_volume_liters": round(self.frame_volume_liters, 2),
            "packaging_efficiency_pct": round(self.packaging_efficiency_pct, 1),
            "max_motor_rpm": round(self.max_motor_rpm, 1),
            "available_torque_at_vmax_nm": round(self.available_torque_at_vmax_nm, 3),
            "required_torque_x_nm": round(self.required_torque_x_nm, 3),
            "required_torque_y_nm": round(self.required_torque_y_nm, 3),
            "torque_safety_margin": round(self.torque_safety_margin, 2),
            "max_safe_accel_motor_mm_s2": round(self.max_safe_accel_motor_mm_s2, 0),
            "step_skip_risk": self.step_skip_risk,
            "belt_peak_tension_n": round(self.belt_peak_tension_n, 2),
            "belt_slip_risk": self.belt_slip_risk,
            "delta_workspace_valid": self.delta_workspace_valid,
            "drive_mode": self.drive_mode,
            "drive_type": self.drive_type,
            "belt_routing": self.belt_routing,
            "xy_motor_count": self.xy_motor_count,
            "belt_pluck_freq_150mm_hz": round(self.belt_pluck_freq_150mm_hz, 2),
            "belt_max_working_tension_n": round(self.belt_max_working_tension_n, 2),
            "belt_overtension_risk": self.belt_overtension_risk,
            "steel_core_fatigue_risk": self.steel_core_fatigue_risk,
            "belt_bend_fatigue_risk": self.belt_bend_fatigue_risk,
            "belt_creep_risk": self.belt_creep_risk,
            "belt_min_pulley_teeth": self.belt_min_pulley_teeth,
            "belt_min_back_idler_mm": round(self.belt_min_back_idler_mm, 1),
            "belt_back_idler_mm": round(self.belt_back_idler_mm, 1),
            "belt_body_material": self.belt_body_material,
            "belt_thermal_retention_pct": round(self.belt_thermal_retention_pct, 1),
            "belt_label": self.belt_label,
            "belt_validation_tier": self.belt_validation_tier,
            "belt_theoretical_summary": self.belt_theoretical_summary,
            "belt_practical_issues": list(self.belt_practical_issues),
            "pulley_circumference_mm": round(self.pulley_circumference_mm, 1),
            "vfa_belt_tooth_speed_range_mm_s": [
                round(float(v), 1) for v in self.vfa_belt_tooth_speed_range_mm_s
            ],
            "shaft_bending_risk": self.shaft_bending_risk,
            "frame_belt_preload_n": round(self.frame_belt_preload_n, 2),
            "motor_stiffness_n_per_mm": round(self.motor_stiffness_n_per_mm, 1),
            "belt_stiffness_n_per_mm": round(self.belt_stiffness_n_per_mm, 1),
            "bracket_material": self.bracket_material,
            "bracket_stiffness_n_per_mm": round(self.bracket_stiffness_n_per_mm, 1),
            "drive_structure_stiffness_n_per_mm": round(self.drive_structure_stiffness_n_per_mm, 1),
            "drive_structure_source": self.drive_structure_source,
            "bracket_creep_risk": self.bracket_creep_risk,
            "drive_stiffness_n_per_mm": round(self.drive_stiffness_n_per_mm, 1),
            "required_torque_peak_nm": round(self.required_torque_peak_nm, 4),
            "motor_thermal_risk": self.motor_thermal_risk,
            "motor_winding_axis": self.motor_winding_axis,
            "motor_overcurrent_risk": self.motor_overcurrent_risk,
            "tooth_mesh_stiffness_n_per_mm": round(self.tooth_mesh_stiffness_n_per_mm, 1),
            "idler_shaft_stiffness_n_per_mm": round(self.idler_shaft_stiffness_n_per_mm, 1),
            "idler_shaft_deflection_um": round(self.idler_shaft_deflection_um, 2),
            "bearing_play_um": round(self.bearing_play_um, 1),
            "bracket_modulus_retention_pct": round(self.bracket_modulus_retention_pct, 1),
            "custom_bracket_active": bool(self.custom_bracket_active),
            "custom_bracket_label": self.custom_bracket_label,
            "motor_max_accel_x_mm_s2": round(self.motor_max_accel_x_mm_s2, 0),
            "motor_max_accel_y_mm_s2": round(self.motor_max_accel_y_mm_s2, 0),
            "motor_max_accel_mm_s2": round(self.motor_max_accel_mm_s2, 0),
            "belt_max_accel_mm_s2": round(self.belt_max_accel_mm_s2, 0),
            "belt_max_accel_x_mm_s2": self.belt_max_accel_x_mm_s2,
            "belt_max_accel_y_mm_s2": self.belt_max_accel_y_mm_s2,
            "motor_max_velocity_mm_s": round(self.motor_max_velocity_mm_s, 0),
            "motor_velocity_limit_source": self.motor_velocity_limit_source,
            "motor_velocity_limit_axis": self.motor_velocity_limit_axis,
            "required_thrust_x_n": round(self.required_thrust_x_n, 3),
            "required_thrust_y_n": round(self.required_thrust_y_n, 3),
            "belt_slip_pretension_n": round(self.belt_slip_pretension_n, 2),
            "belt_center_slack_load_share": round(self.belt_center_slack_load_share, 4),
            "belt_worst_slack_load_share": round(self.belt_worst_slack_load_share, 4),
            "belt_min_slack_tension_n": round(self.belt_min_slack_tension_n, 2),
            "belt_teeth_in_mesh": round(self.belt_teeth_in_mesh, 2),
            "belt_span_unloading_risk": bool(self.belt_span_unloading_risk),
            "belt_tooth_jump_risk": bool(self.belt_tooth_jump_risk),
            "shaper_l1_accel_factor": round(self.shaper_l1_accel_factor, 3),
            "rail_friction_x_n": round(self.rail_friction_x_n, 3),
            "rail_friction_y_n": round(self.rail_friction_y_n, 3),
        }
        if self.foc_uncompensated_vel_lag_um is not None:
            result["foc_uncompensated_vel_lag_um"] = round(self.foc_uncompensated_vel_lag_um, 1)
        if self.foc_vel_ff_accel_lag_um is not None:
            result["foc_vel_ff_accel_lag_um"] = round(self.foc_vel_ff_accel_lag_um, 2)
        if self.capstan is not None:
            result["capstan"] = self.capstan
        if self.motor_winding_axis is not None:
            result.update({
                "motor_run_current_a": round(self.motor_run_current_a, 2),
                "motor_voltage_efficiency_pct": round(self.motor_voltage_efficiency_pct, 1),
                "motor_heat_w_each": round(self.motor_heat_w_each, 2),
                "motor_rms_current_a": round(self.motor_rms_current_a, 3),
                "motor_est_temp_c": round(self.motor_est_temp_c, 1),
                "motor_max_winding_temp_c": round(self.motor_max_winding_temp_c, 0),
                "motor_rated_current_a": self.motor_rated_current_a,
                "motor_insulation_class": self.motor_insulation_class,
            })
        return result


def _delta_towers_xy(spec: PrinterSpec) -> np.ndarray:
    r = spec.kinematics.delta_radius_mm
    angles = [math.radians(90.0), math.radians(210.0), math.radians(330.0)]
    return np.array([[r * math.cos(a), r * math.sin(a)] for a in angles], dtype=float)


def inverse_kinematics(spec: PrinterSpec, xyz_mm: tuple[float, float, float]) -> tuple[float, float, float]:
    """Map Cartesian nozzle coordinates (mm) to actuator positions (A, B, C) in mm."""
    x, y, z = xyz_mm
    if spec.architecture == "corexy":
        return (x + y, x - y, z)
    if spec.architecture in ("cartesian_bedslinger", "box_cartesian"):
        return (x, y, z)
    if spec.architecture == "delta":
        # Center delta coordinates around build center
        bx, by, _ = spec.kinematics.build_volume_mm
        cx, cy = x - bx * 0.5, y - by * 0.5
        arm = spec.kinematics.delta_arm_length_mm
        towers = _delta_towers_xy(spec)
        zs = []
        for tx, ty in towers:
            d2 = (cx - tx) ** 2 + (cy - ty) ** 2
            if d2 >= arm**2:
                raise ValueError(f"Delta position {xyz_mm} outside arm reach (L={arm}mm)")
            zs.append(z + math.sqrt(arm**2 - d2))
        return (zs[0], zs[1], zs[2])
    raise ValueError(f"Unsupported architecture: {spec.architecture}")


def forward_kinematics(spec: PrinterSpec, abc_mm: tuple[float, float, float]) -> tuple[float, float, float]:
    """Map actuator positions (A, B, C) in mm back to Cartesian nozzle coordinates (mm)."""
    a, b, c = abc_mm
    if spec.architecture == "corexy":
        return (0.5 * (a + b), 0.5 * (a - b), c)
    if spec.architecture in ("cartesian_bedslinger", "box_cartesian"):
        return (a, b, c)
    if spec.architecture == "delta":
        # Exact trilateration of 3 spheres centered at (tx_i, ty_i, z_i) with radius L
        bx, by, _ = spec.kinematics.build_volume_mm
        arm = spec.kinematics.delta_arm_length_mm
        towers = _delta_towers_xy(spec)
        p1 = np.array([towers[0, 0], towers[0, 1], a])
        p2 = np.array([towers[1, 0], towers[1, 1], b])
        p3 = np.array([towers[2, 0], towers[2, 1], c])

        ex = p2 - p1
        d = float(np.linalg.norm(ex))
        ex /= d
        i_val = float(np.dot(ex, p3 - p1))
        ey = p3 - p1 - i_val * ex
        ey /= float(np.linalg.norm(ey))
        ez = np.cross(ex, ey)
        j_val = float(np.dot(ey, p3 - p1))

        x_loc = d / 2.0
        y_loc = (i_val**2 + j_val**2) / (2.0 * j_val) - (i_val / j_val) * x_loc
        z_sq = arm**2 - x_loc**2 - y_loc**2
        if z_sq < 0:
            raise ValueError("Invalid delta carriage heights; spheres do not intersect")
        z_loc = math.sqrt(z_sq)

        # Pick lower intersection (effector hangs below carriages)
        cand1 = p1 + x_loc * ex + y_loc * ey + z_loc * ez
        cand2 = p1 + x_loc * ex + y_loc * ey - z_loc * ez
        pt = cand1 if cand1[2] < cand2[2] else cand2
        return (float(pt[0] + bx * 0.5), float(pt[1] + by * 0.5), float(pt[2]))
    raise ValueError(f"Unsupported architecture: {spec.architecture}")


def _delta_jacobian(spec: PrinterSpec, cx_m: float, cy_m: float) -> np.ndarray:
    """Exact 3x3 analytic Delta Jacobian J = d(z_0, z_1, z_2) / d(cx, cy, z) in SI units."""
    arm_m = max(spec.kinematics.delta_arm_length_mm * 1e-3, 1e-4)
    towers_m = _delta_towers_xy(spec) * 1e-3
    rows = []
    for tx, ty in towers_m:
        dx = cx_m - float(tx)
        dy = cy_m - float(ty)
        h_i = math.sqrt(max(arm_m * arm_m - dx * dx - dy * dy, 1e-6))
        rows.append([-dx / h_i, -dy / h_i, 1.0])
    return np.asarray(rows, dtype=float)


def _delta_center_j_norm(spec: PrinterSpec) -> float:
    """Center Jacobian projection factor mean(diag(J_xy^T J_xy)) = 1.5 * (R / h_0)^2."""
    j_xy = _delta_jacobian(spec, 0.0, 0.0)[:, :2]
    return float(np.mean(np.diag(j_xy.T @ j_xy)))


def _delta_workspace_envelope(
    spec: PrinterSpec,
    m_e_kg: float,
    m_c_kg: float,
    r_p_m: float,
    j_rot_kg_m2: float,
    f_fric_car_n: float,
) -> dict[str, object]:
    """Sweep inscribed circular Delta build disk (center, half-radius, perimeter) x 24 directions.

    Returns exact speed ratio max|J*u| and helpers for worst-case motor torque, belt force,
    and analytical closed-form max acceleration across all (point, direction, tower) triples.
    """
    bx_m, by_m, _ = [v * 1e-3 for v in spec.kinematics.build_volume_mm]
    r_bed_m = 0.5 * min(bx_m, by_m)
    g_acc = 9.80665
    g_vec = np.array([0.0, 0.0, g_acc], dtype=float)

    pts_xy: list[tuple[float, float]] = [(0.0, 0.0)]
    for rho in (0.5 * r_bed_m, r_bed_m):
        for k in range(24):
            ang = 2.0 * math.pi * k / 24.0
            pts_xy.append((rho * math.cos(ang), rho * math.sin(ang)))

    # 24 evenly spaced directions include exact pure-X (0, 180 deg) and pure-Y (90, 270 deg)
    u_vecs = np.array(
        [
            [math.cos(2.0 * math.pi * k / 24.0), math.sin(2.0 * math.pi * k / 24.0), 0.0]
            for k in range(24)
        ],
        dtype=float,
    )
    x_dir_mask = np.array([k in (0, 12) for k in range(24)], dtype=bool)
    y_dir_mask = np.array([k in (6, 18) for k in range(24)], dtype=bool)

    n_pts = len(pts_xy)
    n_dirs = len(u_vecs)
    tau_grav = np.zeros((n_pts, 3), dtype=float)
    f_grav = np.zeros((n_pts, 3), dtype=float)
    s_tau = np.zeros((n_pts, n_dirs, 3), dtype=float)
    s_belt = np.zeros((n_pts, n_dirs, 3), dtype=float)
    max_speed_ratio = 0.0

    for idx_p, (cx_m, cy_m) in enumerate(pts_xy):
        j_mat = _delta_jacobian(spec, cx_m, cy_m)
        jt_inv = np.linalg.inv(j_mat.T)
        f_g = jt_inv @ (m_e_kg * g_vec) + m_c_kg * g_acc
        f_grav[idx_p] = f_g
        tau_grav[idx_p] = r_p_m * f_g

        # Vectorized over all 24 directions (3 x 24 -> transpose to 24 x 3)
        j_u = (j_mat @ u_vecs.T).T
        max_speed_ratio = max(max_speed_ratio, float(np.max(np.abs(j_u))))
        f_eff_u = (jt_inv @ (m_e_kg * u_vecs.T)).T
        s_b = f_eff_u + m_c_kg * j_u
        s_belt[idx_p] = s_b
        s_tau[idx_p] = r_p_m * s_b + (j_rot_kg_m2 / max(r_p_m, 1e-6)) * j_u

    tau_fric = r_p_m * f_fric_car_n

    def _mask_slice(dir_filter: str | None) -> slice | np.ndarray:
        if dir_filter == "x":
            return x_dir_mask
        if dir_filter == "y":
            return y_dir_mask
        return slice(None)

    def max_torque_nm(a_m_s2: float, dir_filter: str | None = None) -> float:
        d_sel = _mask_slice(dir_filter)
        tau_dyn = tau_grav[:, None, :] + a_m_s2 * s_tau[:, d_sel, :]
        return float(np.max(np.abs(tau_dyn) + tau_fric))

    def max_belt_force_n(a_m_s2: float) -> float:
        f_dyn = f_grav[:, None, :] + a_m_s2 * s_belt
        return float(np.max(np.abs(f_dyn) + f_fric_car_n))

    def _solve_max_a(base_2d: np.ndarray, slope_3d: np.ndarray, net_budget: float) -> float:
        if net_budget <= 0.0:
            return 0.0
        base = base_2d[:, None, :]
        if float(np.max(np.abs(base))) >= net_budget:
            return 0.0
        # For each (pt, dir, tower): |base + a * slope| <= net_budget with a >= 0
        pos = slope_3d > 1e-12
        neg = slope_3d < -1e-12
        a_lim = math.inf
        if np.any(pos):
            a_pos = np.min((net_budget - np.broadcast_to(base, slope_3d.shape)[pos]) / slope_3d[pos])
            a_lim = min(a_lim, float(a_pos))
        if np.any(neg):
            a_neg = np.min((-net_budget - np.broadcast_to(base, slope_3d.shape)[neg]) / slope_3d[neg])
            a_lim = min(a_lim, float(a_neg))
        return max(0.0, a_lim)

    def max_accel_torque_m_s2(t_budget_nm: float, dir_filter: str | None = None) -> float:
        d_sel = _mask_slice(dir_filter)
        return _solve_max_a(tau_grav, s_tau[:, d_sel, :], t_budget_nm - tau_fric)

    def max_accel_belt_m_s2(f_budget_n: float) -> float:
        return _solve_max_a(f_grav, s_belt, f_budget_n - f_fric_car_n)

    return {
        "max_speed_ratio": max(max_speed_ratio, 1e-6),
        "max_torque_nm": max_torque_nm,
        "max_belt_force_n": max_belt_force_n,
        "max_accel_torque_m_s2": max_accel_torque_m_s2,
        "max_accel_belt_m_s2": max_accel_belt_m_s2,
    }


def _solve_worst_dir_corexy_accel(
    m_x: float,
    m_y: float,
    fx_fric: float,
    fy_fric: float,
    force_budget_n: float,
) -> float:
    """Solve sqrt((m_x*a + fx_fric)^2 + (m_y*a + fy_fric)^2) <= force_budget_n for a >= 0."""
    if force_budget_n <= 0.0:
        return 0.0
    a_q = m_x * m_x + m_y * m_y
    b_q = 2.0 * (m_x * fx_fric + m_y * fy_fric)
    c_q = fx_fric * fx_fric + fy_fric * fy_fric - force_budget_n * force_budget_n
    if c_q >= 0.0:
        return 0.0
    if a_q <= 1e-12:
        return 0.0
    return (-b_q + math.sqrt(max(b_q * b_q - 4.0 * a_q * c_q, 0.0))) / (2.0 * a_q)


#: (torque utilization, dual-H-bridge bus utilization) per drive type. 2-phase steppers have no
#: 3-phase SVPWM boost. Torque utilization is the share of the static current-torque curve the drive
#: turns into usable shaft torque.
DRIVE_UTILIZATION: dict[str, tuple[float, float]] = {
    "foc_servo": (0.95, 0.98),
    "closed_loop_stepper": (0.85, 0.92),
    "open_loop_stepper": (0.72, 0.90),
}


@dataclass(frozen=True)
class StepperVoltageLimit:
    """Quasi-steady voltage needed to maintain the commanded two-phase current vector."""

    stepper: StepperSpec
    resistive_v: float
    inductive_v_per_rad_s: float
    emf_v_per_rad_s: float
    bus_v: float

    @classmethod
    def from_stepper(
        cls,
        stepper: StepperSpec,
        winding_temp_c: float | None = None,
        drive_type: str = "open_loop_stepper",
        magnet_temp_c: float | None = None,
    ) -> StepperVoltageLimit:
        ke, i_peak = stepper._phase_constants()
        ke *= stepper.magnet_flux_retention(magnet_temp_c)
        _, bus_util = DRIVE_UTILIZATION.get(drive_type, DRIVE_UTILIZATION["open_loop_stepper"])
        r_ohm = stepper.resistance_at_temp_ohm(winding_temp_c)
        return cls(
            stepper=stepper.model_copy(),
            resistive_v=i_peak * r_ohm,
            inductive_v_per_rad_s=i_peak * stepper.inductance_mh * 1e-3 * stepper.pole_pairs,
            emf_v_per_rad_s=ke,
            bus_v=stepper._effective_phase_bus_v(bus_util),
        )

    def torque_scale(
        self, delta: float | np.ndarray, sin_delta: float | np.ndarray,
        command_rad_s: float | np.ndarray, rotor_rad_s: float | np.ndarray,
    ) -> float | np.ndarray:
        # In the frame of the current command, winding voltage is (RI, w_cmd p LI).
        # Rotor back EMF projects onto those axes at the electrical load angle delta.
        emf = self.emf_v_per_rad_s * rotor_rad_s
        x = self.inductive_v_per_rad_s * command_rad_s
        r = self.resistive_v
        z2 = r**2 + x**2
        dot = emf * (r * sin_delta + x * np.cos(delta))
        budget = self.bus_v**2 - emf**2
        if np.all(z2 + 2.0 * dot <= budget):
            return 1.0
        # Solve ||alpha V_winding + E|| <= Vbus along the requested current direction.
        disc = dot**2 + z2 * budget
        upper = (-dot + np.sqrt(np.maximum(disc, 0.0))) / np.maximum(z2, 1e-30)
        alpha = np.where(disc >= 0.0, np.clip(upper, 0.0, 1.0), 0.0)
        # If even the requested current is below the feasible interval (regeneration),
        # the current controller cannot regulate this vector. No synchronous torque credit.
        feasible = z2 * alpha**2 + 2.0 * dot * alpha <= budget + 1e-10 * self.bus_v**2
        alpha = np.where(feasible, alpha, 0.0)
        st = self.stepper
        if st.torque_saturation_current_a is None and st.run_current_a <= st.rated_current_a:
            return alpha
        flat = np.asarray(alpha).ravel()
        torque = [st.torque_at_rms_current_nm(float(v) * st.run_current_a) for v in flat]
        return np.asarray(torque).reshape(np.shape(alpha)) / st.effective_holding_torque_nm


def stepper_available_torque_nm(
    stepper: StepperSpec,
    rpm: float,
    drive_type: str = "open_loop_stepper",
    winding_temp_c: float | None = None,
) -> float:
    """Electromagnetic pull-out torque model using drive utilization & piecewise phasor voltage limit.

    Evaluates iron saturation at the actual voltage-limited quadrature RMS current I_q / sqrt(2),
    so high-speed torque remains monotonically non-decreasing even if run_current_a > rated_current_a.
    When ``winding_temp_c`` is provided, copper resistance scales with temperature via ``R(T_w)``.
    """
    util, bus_util = DRIVE_UTILIZATION.get(drive_type, DRIVE_UTILIZATION["open_loop_stepper"])
    eta_pullout = stepper.pullout_torque_efficiency(
        rpm, bus_utilization=bus_util, winding_temp_c=winding_temp_c
    )
    i_q_rms = stepper.run_current_a * eta_pullout
    return stepper.torque_at_rms_current_nm(i_q_rms) * util


def _operating_winding_temp_c(
    stepper: StepperSpec,
    chamber_temp_c: float,
    drive_type: str,
    peak_torque_nm: float | None = None,
) -> float:
    """Steady-state operating winding temperature (C) for warm-resistance voltage derating."""
    from printsim.kinematics.motor_heat import xy_motor_rms_current_a

    if drive_type == "foc_servo" and peak_torque_nm is not None:
        i_rms = xy_motor_rms_current_a(stepper, drive_type, peak_torque_nm)
    else:
        i_rms = float(stepper.run_current_a)
    return float(stepper.estimated_winding_temp_c(chamber_temp_c, heat_w=stepper.copper_loss_w(i_rms)))


def _compute_motor_max_velocity_mm_s(
    stepper: StepperSpec,
    r_p: float,
    drive_type: str,
    sf: float,
    vel_scale: float,
    t_req_reserve: float,
    winding_temp_c: float | None = None,
) -> float:
    """Solve torque-balance max Cartesian velocity (mm/s) along the piecewise pull-out curve."""

    def _feasible(v_m_s: float) -> bool:
        omega_m = (v_m_s * vel_scale) / max(r_p, 1e-6)
        rpm = (omega_m * 60.0) / (2.0 * math.pi)
        t_avail_v = stepper_available_torque_nm(
            stepper, rpm, drive_type=drive_type, winding_temp_c=winding_temp_c
        )
        return (t_avail_v / sf) >= t_req_reserve

    if not _feasible(0.02):
        return 0.0

    lo, hi = 0.02, 5.0
    while _feasible(hi) and hi < 25.0:
        lo = hi
        hi *= 2.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if _feasible(mid):
            lo = mid
        else:
            hi = mid
    return lo * 1000.0


def compute_bracket_stiffness_n_per_m(assembly: AssemblyModel) -> float:
    """Gantry bracket / motor-mount stiffness alone (N/m), scaled by E(T): the lumped bracket term.

    For a CoreXY with CAD corner stations the drive chain does not use it; it takes
    ``compute_drive_structure_stiffness_n_per_m`` (the FE stiffness between the belt pulleys,
    which holds the same brackets as superelements plus the frame between them).
    """
    return float(resolve_gantry_bracket(assembly.spec)["stiffness_n_m"])


def compute_drive_structure_stiffness_n_per_m(
    assembly: AssemblyModel,
    axis: str = "X",
    belt_graph_3d=None,
    branch_k_by_id: dict[str, float] | None = None,
) -> dict[str, object]:
    """Structure stiffness (N/m) in series with the belts and motors on ``axis``.

    - User bracket override (``gantry.custom_bracket_override`` or
      ``model_overrides.gantry_bracket.stiffness_n_per_mm``): that value (``source="override"``).
    - CoreXY: the FE stiffness between the belt pulleys, ``1 / (f^T K^-1 f)`` for the
      self-equilibrated pulley/idler/clamp loads of a unit carriage force (``fea/drive_frame_path``).
      CAD corner stations are superelements inside ``K``, so they are not added again. Without CAD
      corner stations the loads go on the frame corner nodes ``g_*`` and the lumped material
      bracket term (``_material_bracket_stiffness_n_m``) is added in series for the brackets the
      FE model does not hold (``source="fe_belt_path+material_bracket"``).
    - Bedslinger and delta: the lumped material bracket term (``source="material_bracket"``); their
      FE models have no belt pulley nodes.
    """
    from printsim.schema.overrides import (
        _cad_gantry_bracket_stiffness_n_m,
        _material_bracket_stiffness_n_m,
    )

    spec = assembly.spec
    gb = resolve_gantry_bracket(spec)
    overridden = spec.gantry.custom_bracket_override is not None or (
        spec.model_overrides.gantry_bracket.stiffness_n_per_mm is not None
    )
    k_lumped = float(gb["stiffness_n_m"])
    if spec.architecture != "corexy" or belt_graph_3d is None or not branch_k_by_id:
        return {"k_n_m": k_lumped, "source": "override" if overridden else "material_bracket"}

    from printsim.fea.drive_frame_path import corexy_belt_path_stiffness_n_m

    node_ids = {n.id for n in assembly.nodes}
    has_cad_corners = all(f"pulley_{t}" in node_ids for t in ("fl", "fr", "rl", "rr"))
    try:
        res = corexy_belt_path_stiffness_n_m(assembly, belt_graph_3d, branch_k_by_id, axis)
    except KeyError:
        # custom truss without the CoreXY corner / gantry nodes: nothing to load in the FE model
        return {"k_n_m": k_lumped, "source": "override" if overridden else "material_bracket"}
    k_fe = float(res["k_n_m"])
    out: dict[str, object] = {
        "k_fe_belt_path_n_m": k_fe,
        "branch_tension_per_n": res["branch_tension_per_n"],
        "load_nodes": res["load_nodes"],
    }
    k_mat = _material_bracket_stiffness_n_m(spec)
    if has_cad_corners:
        k_struct = k_fe
        out["source"] = "fe_belt_path"
    else:
        k_struct = 1.0 / (1.0 / k_fe + 1.0 / max(k_mat, 1.0))
        out.update({"k_material_bracket_n_m": k_mat, "source": "fe_belt_path+material_bracket"})
    if overridden:
        # A bracket override (stiffness of the brackets, N/mm) scales the structure term by its ratio
        # to the bracket stiffness it replaces, so an override equal to the default changes nothing.
        k_default = k_mat
        if bool(getattr(spec, "use_cad_superelements", True)):
            k_cad, _ = _cad_gantry_bracket_stiffness_n_m(spec, spec.resolve_effective_gantry_hardware_kit())
            if k_cad is not None:
                k_default = float(k_cad)
        out.update(
            {
                "override_scale": k_lumped / max(k_default, 1.0),
                "source": "override",
            }
        )
        k_struct *= k_lumped / max(k_default, 1.0)
    out["k_n_m"] = k_struct
    return out


def compute_per_idler_stiffness_n_m(
    belt: BeltSpec,
    shaft_architecture: str,
    bracket_e_pa: float,
    z_overhang_extra_m: float = 0.0,
    wrap_angle_deg: float = 90.0,
    thermal_clearance_um: float = 0.0,
    axial_preload_active: bool = False,
) -> dict[str, float]:
    """Compute exact per-idler Euler-Bernoulli shaft/bolt bending + root + Harris Hertzian bearing stiffness.

    Distinguishes:
      - ``single_shear_bolt`` / ``motor_single_shear``: cantilevered shaft with explicit stacked
        upper/lower belt-plane overhang ``z_overhang_extra_m`` (``k_beam = 3*EI / L_cant^3``).
      - ``double_shear_bolt`` / ``motor_double_shear``: simply-supported span ``L = a + b`` with
        eccentric load station ``(a, b)`` (``k_beam = 3*EI*L / (a^2 * b^2)``) and M5 bolt
        effective bending diameter ``0.94 * d_nom`` + 15% thread/shank clearance knockdown.
      - ``live_shaft`` (Monolith press-fit 5 mm ground dowel pin): full ground diameter ``d_nom``,
        short single-plane straddle span ``w_belt + 5.5 mm`` between housing-seated F695/695
        bearings, partial rotational end restraint (``c_end = 0.35``), and press-fit housing seat.
    """
    d_nom = max(float(belt.idler_shaft_diameter_mm), 2.0) * 1e-3
    w_m = float(belt.hardware_width_mm) * 1e-3
    e_steel = 205.0e9
    e_bkt = max(float(bracket_e_pa), 1.0e8)

    d_eff = (
        0.94 * d_nom
        if shaft_architecture in ("single_shear_bolt", "double_shear_bolt")
        else d_nom
    )
    i_shaft = math.pi * (d_eff**4) / 64.0
    ei_shaft = e_steel * i_shaft

    if shaft_architecture == "live_shaft":
        l_span = w_m + 0.0055
        a = 0.5 * l_span
        b = l_span - a
        d_pin = (a**2 * b**2) / max(3.0 * ei_shaft * l_span, 1e-18)
        d_fix = (a**3 * b**3) / max(3.0 * ei_shaft * (l_span**3), 1e-18)
        k_beam = 1.0 / max(0.65 * d_pin + 0.35 * d_fix, 1e-18)
        k_root = 18.0 * e_bkt * d_nom
    elif shaft_architecture in ("double_shear_bolt", "motor_double_shear"):
        l_span = 0.008 + 0.7 * w_m + abs(float(z_overhang_extra_m))
        a = min(
            max(0.5 * l_span + 0.5 * float(z_overhang_extra_m), 0.25 * l_span),
            0.75 * l_span,
        )
        b = l_span - a
        k_beam = 3.0 * ei_shaft * l_span / max((a**2) * (b**2), 1e-18)
        k_root = 12.0 * e_bkt * d_nom
        if shaft_architecture == "double_shear_bolt":
            k_beam *= 0.85
    else:
        l_cant = 0.009 + 0.5 * w_m + max(float(z_overhang_extra_m), 0.0)
        k_beam = 3.0 * ei_shaft / max(l_cant**3, 1e-18)
        k_root = 1.2 * e_bkt * d_nom
        if shaft_architecture == "single_shear_bolt":
            k_beam *= 0.88

    k_shaft = (k_beam * k_root) / max(k_beam + k_root, 1e-9)

    wrap_rad = math.radians(max(float(wrap_angle_deg), 10.0))
    f_pulley = max(2.0 * float(belt.pretension_n) * math.sin(0.5 * wrap_rad), 0.5)
    shaft_deflection_um = (f_pulley / max(k_shaft, 1.0)) * 1e6

    # Paired F695 (5 mm) / 626 (6 mm) deep-groove ball bearing radial stiffness (Harris Hertzian).
    # Axial disc-spring preload closes internal radial play (full 360-deg ball load zone, ~1.8x
    # Hertzian radial stiffness); double-shear motor shafts ride on 3 bearings (nose + 2 internal).
    z_balls = 8.0
    d_ball_mm = 2.0 if belt.idler_shaft_diameter_mm <= 5.2 else 2.38
    f_brg = max(0.5 * f_pulley, 1.0)
    q_max = 5.0 * f_brg / z_balls
    delta_r_m = 0.00044e-3 * (q_max ** (2.0 / 3.0)) / (d_ball_mm ** (1.0 / 3.0))
    n_brg_eff = 3.0 if shaft_architecture == "motor_double_shear" else 2.0
    preload_mult = 1.8 if (axial_preload_active and shaft_architecture == "live_shaft") else 1.0
    k_bearing = n_brg_eff * preload_mult * (1.5 * f_brg / max(delta_r_m, 1e-9))
    cte_play_um = max(float(thermal_clearance_um), 0.0)
    if cte_play_um > 0.0:
        k_bearing /= 1.0 + 0.08 * cte_play_um

    k_total = (k_shaft * k_bearing) / max(k_shaft + k_bearing, 1e-9)
    return {
        "k_shaft_n_m": k_shaft,
        "k_bearing_n_m": k_bearing,
        "k_idler_n_m": k_total,
        "shaft_deflection_um": shaft_deflection_um,
        "f_pulley_n": f_pulley,
    }


def compute_branch_idler_stiffness_n_m(
    branch: object,
    pulleys: dict[str, object],
    belt: BeltSpec,
    e_bkt_motor_pa: float,
    e_bkt_chamber_pa: float,
    thermal_clearance_um: float = 0.0,
    include_drive_pulley: bool = True,
    axial_preload_active: bool = False,
) -> dict[str, float]:
    """Combine per-idler and drive-pulley shaft compliances along a 3D CoreXY belt branch.

    Projects each intermediate frictionless idler onto the belt line via Castigliano virtual work
    ``alpha_i^2 / k_i`` where ``alpha_i = 2 * sin(wrap_i / 2)`` (and ``1.0 / k_drive`` for the
    terminal drive pulley carrying incremental branch tension ``dT``).
    """
    c_total = 0.0
    max_defl_um = 0.0

    for nid in branch.idler_node_ids:  # type: ignore[attr-defined]
        node = pulleys[nid]
        wrap_deg = float(node.wrap_angle_deg)  # type: ignore[attr-defined]
        if wrap_deg < 5.0:
            continue
        is_motor_corner = str(node.station) in ("rl", "rr")  # type: ignore[attr-defined]
        e_bkt = e_bkt_motor_pa if is_motor_corner else e_bkt_chamber_pa
        res = compute_per_idler_stiffness_n_m(
            belt=belt,
            shaft_architecture=str(node.shaft_architecture),  # type: ignore[attr-defined]
            bracket_e_pa=e_bkt,
            z_overhang_extra_m=float(node.z_overhang_extra_m),  # type: ignore[attr-defined]
            wrap_angle_deg=wrap_deg,
            thermal_clearance_um=thermal_clearance_um,
            axial_preload_active=axial_preload_active,
        )
        alpha = 2.0 * math.sin(0.5 * math.radians(wrap_deg))
        c_total += (alpha * alpha) / max(res["k_idler_n_m"], 1.0)
        max_defl_um = max(max_defl_um, res["shaft_deflection_um"])

    if include_drive_pulley:
        drv = pulleys[branch.drive_node_id]  # type: ignore[attr-defined]
        res_drv = compute_per_idler_stiffness_n_m(
            belt=belt,
            shaft_architecture=str(drv.shaft_architecture),  # type: ignore[attr-defined]
            bracket_e_pa=e_bkt_motor_pa,
            z_overhang_extra_m=float(drv.z_overhang_extra_m),  # type: ignore[attr-defined]
            wrap_angle_deg=float(drv.wrap_angle_deg),  # type: ignore[attr-defined]
            thermal_clearance_um=thermal_clearance_um,
            axial_preload_active=axial_preload_active,
        )
        c_total += 1.0 / max(res_drv["k_idler_n_m"], 1.0)
        max_defl_um = max(max_defl_um, res_drv["shaft_deflection_um"])

    return {
        "k_branch_idler_n_m": 1.0 / max(c_total, 1e-18),
        "max_shaft_deflection_um": max_defl_um,
    }


_DRIVE_DETAILS_CACHE_ATTR = "_printsim_drive_details_cache"


@contextmanager
def drive_details_memo(assembly: AssemblyModel) -> Iterator[None]:
    """Memoise `compute_drive_stiffness_details_n_per_m` on ``assembly`` for the block, then free it.

    The workspace map, the gantry racking model and the large-deflection belt check ask for the same
    positions and belt states many times. Outside such a block nothing is kept: a memo that stayed on
    the assembly would hold every result (each with its belt routing graph) and set the garbage
    collector off in unrelated solvers that visit many positions once (the ballbar path).
    """
    if getattr(assembly, _DRIVE_DETAILS_CACHE_ATTR, None) is not None:
        yield  # already inside a memo block for this assembly
        return
    object.__setattr__(assembly, _DRIVE_DETAILS_CACHE_ATTR, {})
    try:
        yield
    finally:
        object.__setattr__(assembly, _DRIVE_DETAILS_CACHE_ATTR, None)


def compute_drive_stiffness_details_n_per_m(
    assembly: AssemblyModel,
    axis: str = "X",
    u_rel: float | None = None,
    v_rel: float | None = None,
    belt_override: BeltSpec | None = None,
    motor_rpm: float | None = None,
    *,
    servo_impedance_at_belt_mode: bool = False,
) -> dict[str, object]:
    """`_compute_drive_stiffness_details_n_per_m`, memoised inside a `drive_details_memo` block.

    The cache distinguishes axis, position, belt state, motor speed and servo response.
    Each result is computed once per block and a shallow copy is returned.
    """
    if motor_rpm is not None and not math.isfinite(motor_rpm):
        raise ValueError("motor_rpm must be finite")
    cache = getattr(assembly, _DRIVE_DETAILS_CACHE_ATTR, None)
    if cache is None:
        return _compute_drive_stiffness_details_n_per_m(
            assembly, axis, u_rel, v_rel, belt_override, motor_rpm,
            servo_impedance_at_belt_mode=servo_impedance_at_belt_mode,
        )
    key = (
        axis.upper(),
        motor_rpm,
        servo_impedance_at_belt_mode,
        None if u_rel is None else float(u_rel),
        None if v_rel is None else float(v_rel),
        None if belt_override is None else belt_override.model_dump_json(),
    )
    if key not in cache:
        cache[key] = _compute_drive_stiffness_details_n_per_m(
            assembly, axis, u_rel, v_rel, belt_override, motor_rpm,
            servo_impedance_at_belt_mode=servo_impedance_at_belt_mode,
        )
    return dict(cache[key])


def _compute_drive_stiffness_details_n_per_m(
    assembly: AssemblyModel,
    axis: str = "X",
    u_rel: float | None = None,
    v_rel: float | None = None,
    belt_override: BeltSpec | None = None,
    motor_rpm: float | None = None,
    *,
    servo_impedance_at_belt_mode: bool = False,
) -> dict[str, object]:
    """Compute detailed series drive-train stiffness components using exact 3D pulley-to-pulley free spans.

    For CoreXY architectures, builds the explicit 3D pulley-coordinate belt routing graph
    (``build_corexy_belt_routing_graph_3d``) with stacked upper/lower belt planes, CAD corner
    stations when present, and per-idler Euler-Bernoulli bolt cantilever vs live-shaft
    compliance. ``belt_override`` evaluates the same drive with a different belt state (e.g.
    the A or B loop of a CoreXY with mismatched tension); ``u_rel`` / ``v_rel`` default to
    the toolhead position the assembly was built at. A supplied motor_rpm selects an explicit
    operating speed, including zero for a stationary drive. Scalar shaper estimates can
    request the FOC impedance magnitude at the belt mode. Other callers get elastic gain.
    """
    from printsim.fea.components import (
        operating_belt,
        belt_effective_ea_n,
        belt_tangent_ea_fn,
        compute_bearing_cte_clearance_um,
        compute_stepper_mount_temp_c,
        gerbert_tooth_mesh_stiffness_n_m,
        idler_shaft_and_bearing_stiffness,
    )
    from printsim.schema import get_profile

    spec = assembly.spec
    use_y_axis = axis.upper() == "Y" and spec.architecture in ("box_cartesian", "cartesian_bedslinger")
    if spec.uses_linear_motor(axis):
        lm = spec.gantry.linear_motor
        n_movers = 2.0 if (spec.architecture == "box_cartesian" and axis.upper() == "Y") else 1.0
        k_servo_n_m = n_movers * float(lm.servo_stiffness_n_per_mm) * 1e3
        k_struct = compute_drive_structure_stiffness_n_per_m(assembly, axis)
        k_bracket = float(k_struct["k_n_m"])
        k_belt_rigid = 1.0e12
        k_drive = 1.0 / (1.0 / max(k_servo_n_m, 1e-9) + 1.0 / max(k_bracket, 1e-9))
        return {
            "k_belt_cord_n_m": k_belt_rigid,
            "k_tooth_mesh_n_m": k_belt_rigid,
            "k_idler_shaft_n_m": k_belt_rigid,
            "k_belt_subsystem_n_m": k_belt_rigid,
            "k_motor_axis_n_m": k_servo_n_m,
            "motor_rpm": None,
            "k_bracket_n_m": k_bracket,
            "k_structure_source": k_struct["source"],
            "k_structure_detail": k_struct,
            "k_drive_n_m": k_drive,
            "idler_info": {
                "k_idler_n_m": k_belt_rigid,
                "idler_shaft_deflection_um": 0.0,
                "bearing_play_um": 0.0,
                "min_slack_tension_n": 0.0,
            },
            "bracket_retention_pct": 100.0,
            "k_A_n_m": k_servo_n_m,
            "k_B_n_m": k_servo_n_m,
            "branch_stiffnesses_n_m": (k_servo_n_m,),
            "branch_k_by_id_n_m": {},
            "belt_moving_mass_kg": 0.0,
            "longest_free_span_m": 0.0,
            "slack_load_share": 0.5,
            "cord_geometry_factor_m": 0.0,
        }
    belt = belt_override if belt_override is not None else operating_belt(spec, axis=axis)
    kin = spec.kinematics
    stepper_axis = kin.effective_y_stepper if use_y_axis else kin.effective_x_stepper
    w = spec.frame.width_mm * 1e-3
    d = spec.frame.depth_mm * 1e-3
    bx, by, _ = [v * 1e-3 for v in kin.build_volume_mm]
    b_ext = get_profile(spec.frame.profile).width_m
    # Inner pulley-to-pulley envelope used by non-CoreXY architectures (Cartesian bedslinger)
    wp = max(w - 2.0 * (b_ext + 0.025), bx + 0.04)
    dp = max(d - 2.0 * (b_ext + 0.025), by + 0.04)
    rel_pos = getattr(assembly, "toolhead_rel_pos", (0.5, 0.5, 0.5))
    u = float(min(max(rel_pos[0] if u_rel is None else u_rel, 0.05), 0.95))
    v = float(min(max(rel_pos[1] if v_rel is None else v_rel, 0.05), 0.95))
    t_ch = float(spec.frame.chamber_temp_c)
    motor_mount_temp_c, _ = compute_stepper_mount_temp_c(spec)
    bkt_mat = get_material(spec.gantry.bracket_material)
    e_bkt_eff = bkt_mat.effective_modulus_pa(motor_mount_temp_c)
    e_bkt_ch = bkt_mat.effective_modulus_pa(t_ch)

    belt_cfg = resolve_belt(spec, axis)
    belt_ea_n = float(belt_cfg["stiffness_ea_n"])
    belt_tooth_k = float(belt_cfg["tooth_shear_k_n_per_m_mm"])
    belt_mu_kg_m = float(belt_cfg["linear_mass_kg_m"])

    routing_cfg = resolve_belt_routing(spec)
    # Only apply user-explicit model_overrides.belt_routing ratios; baseline routing physics
    # come directly from the 3D pulley-coordinate belt graph (zero scalar 0.86x/1.45x fudge).
    ov_span_scale = float(routing_cfg["span_factor"]) / max(
        float(routing_cfg["baseline_span_factor"]), 1e-6
    )
    ov_idler_scale = float(routing_cfg["idler_stiffness_factor"]) / max(
        float(routing_cfg["baseline_idler_stiffness_factor"]), 1e-6
    )
    bc_cfg = resolve_bearing_clearance(spec)
    cte_clearance_um, _ = compute_bearing_cte_clearance_um(spec, t_ch)
    idler_info = idler_shaft_and_bearing_stiffness(
        belt,
        double_shear=spec.gantry.double_shear_pulleys,
        bracket_e_pa=e_bkt_eff,
        radial_play_um_override=float(bc_cfg["radial_play_um"]),
        thermal_clearance_um=cte_clearance_um,
    )
    k_idler_single = float(idler_info["k_idler_n_m"])

    # The Gerbert chain loads the cord over one tooth pitch. Remote sag and wrap are
    # already represented in the free-span compliance and cannot soften this local spring.
    from printsim.fea.capstan import (
        effective_drive_radius_m,
        effective_motor_inertia_kg_m2,
        evaluate_capstan_drive_for_spec,
    )

    ea_at_mesh = belt_tangent_ea_fn(belt, belt_ea_n, t_ch)(max(belt.pretension_n, 0.25))
    mesh_per_drive = gerbert_tooth_mesh_stiffness_n_m(
        belt, ea_at_mesh, t_ch, tooth_shear_override=belt_tooth_k, capstan=spec.gantry.capstan
    )
    cap_drive = evaluate_capstan_drive_for_spec(spec, axis)
    if cap_drive is not None and cap_drive.series_reducer_stiffness_n_m is not None:
        # Two-stage capstan reducer stage-1 compliance acts in series at each rotary motor drive.
        mesh_per_drive = 1.0 / (
            1.0 / max(mesh_per_drive, 1e-9)
            + 1.0 / max(float(cap_drive.series_reducer_stiffness_n_m), 1e-9)
        )
    belt_graph_3d = None
    branch_k_by_id: dict[str, float] = {}
    idler_arch_summary = "live_shaft" if spec.gantry.belt_routing == "monolith_short" else (
        "double_shear_bolt" if spec.gantry.double_shear_pulleys else "single_shear_bolt"
    )

    if spec.architecture == "corexy":
        from printsim.geometry._builder_gantry import build_corexy_belt_routing_graph_3d

        belt_graph_3d = build_corexy_belt_routing_graph_3d(
            assembly,
            u_rel=u,
            v_rel=v,
        )
        br_a1 = belt_graph_3d.branches["A1"]
        br_a2 = belt_graph_3d.branches["A2"]
        br_b1 = belt_graph_3d.branches["B1"]
        br_b2 = belt_graph_3d.branches["B2"]

        min_span = 0.12 if spec.gantry.drive_mode == "awd" else 0.20
        l_a1 = max(br_a1.total_length_m * ov_span_scale, min_span)
        l_a2 = max(br_a2.total_length_m * ov_span_scale, min_span)
        l_b1 = max(br_b1.total_length_m * ov_span_scale, min_span)
        l_b2 = max(br_b2.total_length_m * ov_span_scale, min_span)

        ea_a1 = belt_effective_ea_n(
            belt, l_a1, ea_override_n=belt_ea_n, linear_mass_override_kg_m=belt_mu_kg_m,
            n_pulley_tangents=br_a1.n_pulley_tangents, chamber_temp_c=t_ch,
            wrap_transition_radii_m=br_a1.wrap_transition_radii_m,
            sag_geometry_m3=br_a1.sag_geometry_m3 * ov_span_scale**3,
        )
        ea_a2 = belt_effective_ea_n(
            belt, l_a2, ea_override_n=belt_ea_n, linear_mass_override_kg_m=belt_mu_kg_m,
            n_pulley_tangents=br_a2.n_pulley_tangents, chamber_temp_c=t_ch,
            wrap_transition_radii_m=br_a2.wrap_transition_radii_m,
            sag_geometry_m3=br_a2.sag_geometry_m3 * ov_span_scale**3,
        )
        ea_b1 = belt_effective_ea_n(
            belt, l_b1, ea_override_n=belt_ea_n, linear_mass_override_kg_m=belt_mu_kg_m,
            n_pulley_tangents=br_b1.n_pulley_tangents, chamber_temp_c=t_ch,
            wrap_transition_radii_m=br_b1.wrap_transition_radii_m,
            sag_geometry_m3=br_b1.sag_geometry_m3 * ov_span_scale**3,
        )
        ea_b2 = belt_effective_ea_n(
            belt, l_b2, ea_override_n=belt_ea_n, linear_mass_override_kg_m=belt_mu_kg_m,
            n_pulley_tangents=br_b2.n_pulley_tangents, chamber_temp_c=t_ch,
            wrap_transition_radii_m=br_b2.wrap_transition_radii_m,
            sag_geometry_m3=br_b2.sag_geometry_m3 * ov_span_scale**3,
        )
        kc_a1, kc_a2 = ea_a1 / l_a1, ea_a2 / l_a2
        kc_b1, kc_b2 = ea_b1 / l_b1, ea_b2 / l_b2
        k_belt_cord = (kc_a1 + kc_a2) + (kc_b1 + kc_b2)
        inv_len_sum = 1.0 / l_a1 + 1.0 / l_a2 + 1.0 / l_b1 + 1.0 / l_b2

        axial_preload = spec.gantry.effective_idler_axial_preload == "disc_spring_m5"
        if spec.gantry.drive_mode == "awd":
            drive_branches = 4.0
            id_a1 = compute_branch_idler_stiffness_n_m(
                br_a1, belt_graph_3d.pulleys, belt, e_bkt_eff, e_bkt_ch, cte_clearance_um, True, axial_preload
            )
            id_a2 = compute_branch_idler_stiffness_n_m(
                br_a2, belt_graph_3d.pulleys, belt, e_bkt_eff, e_bkt_ch, cte_clearance_um, True, axial_preload
            )
            id_b1 = compute_branch_idler_stiffness_n_m(
                br_b1, belt_graph_3d.pulleys, belt, e_bkt_eff, e_bkt_ch, cte_clearance_um, True, axial_preload
            )
            id_b2 = compute_branch_idler_stiffness_n_m(
                br_b2, belt_graph_3d.pulleys, belt, e_bkt_eff, e_bkt_ch, cte_clearance_um, True, axial_preload
            )
            ki_a1 = id_a1["k_branch_idler_n_m"] * ov_idler_scale
            ki_a2 = id_a2["k_branch_idler_n_m"] * ov_idler_scale
            ki_b1 = id_b1["k_branch_idler_n_m"] * ov_idler_scale
            ki_b2 = id_b2["k_branch_idler_n_m"] * ov_idler_scale
            kb_a1 = 1.0 / (1.0 / kc_a1 + 1.0 / mesh_per_drive + 1.0 / ki_a1)
            kb_a2 = 1.0 / (1.0 / kc_a2 + 1.0 / mesh_per_drive + 1.0 / ki_a2)
            kb_b1 = 1.0 / (1.0 / kc_b1 + 1.0 / mesh_per_drive + 1.0 / ki_b1)
            kb_b2 = 1.0 / (1.0 / kc_b2 + 1.0 / mesh_per_drive + 1.0 / ki_b2)
            k_a_loop = kb_a1 + kb_a2
            k_b_loop = kb_b1 + kb_b2
            branch_stiffnesses = (kb_a1, kb_a2, kb_b1, kb_b2)
            branch_k_by_id = {"A1": kb_a1, "A2": kb_a2, "B1": kb_b1, "B2": kb_b2}
            k_tooth_mesh = drive_branches * mesh_per_drive
            k_idler_shaft = ki_a1 + ki_a2 + ki_b1 + ki_b2
            worst_defl_um = max(
                id_a1["max_shaft_deflection_um"],
                id_a2["max_shaft_deflection_um"],
                id_b1["max_shaft_deflection_um"],
                id_b2["max_shaft_deflection_um"],
            ) / max(ov_idler_scale, 1e-6)
        else:
            drive_branches = 2.0
            # In 2WD, each loop's two branches act in parallel between toolhead and shared rear motor:
            # per-branch idler compliance is in series with each branch cord, while the shared motor
            # shaft + tooth mesh sit in series with the parallel sum of the two branches.
            id_a1 = compute_branch_idler_stiffness_n_m(
                br_a1, belt_graph_3d.pulleys, belt, e_bkt_eff, e_bkt_ch, cte_clearance_um, False, axial_preload
            )
            id_a2 = compute_branch_idler_stiffness_n_m(
                br_a2, belt_graph_3d.pulleys, belt, e_bkt_eff, e_bkt_ch, cte_clearance_um, False, axial_preload
            )
            id_b1 = compute_branch_idler_stiffness_n_m(
                br_b1, belt_graph_3d.pulleys, belt, e_bkt_eff, e_bkt_ch, cte_clearance_um, False, axial_preload
            )
            id_b2 = compute_branch_idler_stiffness_n_m(
                br_b2, belt_graph_3d.pulleys, belt, e_bkt_eff, e_bkt_ch, cte_clearance_um, False, axial_preload
            )
            drv_a = belt_graph_3d.pulleys[br_a1.drive_node_id]
            drv_b = belt_graph_3d.pulleys[br_b1.drive_node_id]
            res_drv_a = compute_per_idler_stiffness_n_m(
                belt, drv_a.shaft_architecture, e_bkt_eff, drv_a.z_overhang_extra_m,
                drv_a.wrap_angle_deg, cte_clearance_um, axial_preload,
            )
            res_drv_b = compute_per_idler_stiffness_n_m(
                belt, drv_b.shaft_architecture, e_bkt_eff, drv_b.z_overhang_extra_m,
                drv_b.wrap_angle_deg, cte_clearance_um, axial_preload,
            )
            ki_a1 = id_a1["k_branch_idler_n_m"] * ov_idler_scale
            ki_a2 = id_a2["k_branch_idler_n_m"] * ov_idler_scale
            ki_b1 = id_b1["k_branch_idler_n_m"] * ov_idler_scale
            ki_b2 = id_b2["k_branch_idler_n_m"] * ov_idler_scale
            k_drv_a = res_drv_a["k_idler_n_m"] * ov_idler_scale
            k_drv_b = res_drv_b["k_idler_n_m"] * ov_idler_scale

            ka_br_par = (1.0 / (1.0 / kc_a1 + 1.0 / ki_a1)) + (1.0 / (1.0 / kc_a2 + 1.0 / ki_a2))
            kb_br_par = (1.0 / (1.0 / kc_b1 + 1.0 / ki_b1)) + (1.0 / (1.0 / kc_b2 + 1.0 / ki_b2))
            k_a_loop = 1.0 / (1.0 / max(ka_br_par, 1e-9) + 1.0 / mesh_per_drive + 1.0 / k_drv_a)
            k_b_loop = 1.0 / (1.0 / max(kb_br_par, 1e-9) + 1.0 / mesh_per_drive + 1.0 / k_drv_b)
            branch_stiffnesses = (k_a_loop, k_b_loop)
            # Per-branch share of each loop (the branches are in parallel up to the shared drive):
            # branch cord + idler stiffness, scaled so each loop's branches sum to the loop stiffness.
            kbr = {
                "A1": 1.0 / (1.0 / kc_a1 + 1.0 / ki_a1),
                "A2": 1.0 / (1.0 / kc_a2 + 1.0 / ki_a2),
                "B1": 1.0 / (1.0 / kc_b1 + 1.0 / ki_b1),
                "B2": 1.0 / (1.0 / kc_b2 + 1.0 / ki_b2),
            }
            branch_k_by_id = {
                b: kbr[b] * (k_a_loop if b[0] == "A" else k_b_loop) / max(ka_br_par if b[0] == "A" else kb_br_par, 1e-9)
                for b in kbr
            }
            k_tooth_mesh = drive_branches * mesh_per_drive
            ki_a_eff = 1.0 / (1.0 / max(ki_a1 + ki_a2, 1e-9) + 1.0 / max(k_drv_a, 1e-9))
            ki_b_eff = 1.0 / (1.0 / max(ki_b1 + ki_b2, 1e-9) + 1.0 / max(k_drv_b, 1e-9))
            k_idler_shaft = ki_a_eff + ki_b_eff
            worst_defl_um = max(
                id_a1["max_shaft_deflection_um"],
                id_a2["max_shaft_deflection_um"],
                id_b1["max_shaft_deflection_um"],
                id_b2["max_shaft_deflection_um"],
                res_drv_a["shaft_deflection_um"],
                res_drv_b["shaft_deflection_um"],
            ) / max(ov_idler_scale, 1e-6)

        k_belt_subsystem = k_a_loop + k_b_loop
        idler_info = dict(idler_info)
        idler_info["idler_shaft_deflection_um"] = worst_defl_um
        idler_info["k_idler_n_m"] = k_idler_shaft / max(drive_branches, 1.0)
        # Rayleigh moving-belt inertia across the 4 carriage-to-motor spans: (1/3)*mu*sum(L)
        belt_moving_mass_kg = (1.0 / 3.0) * belt_mu_kg_m * (l_a1 + l_a2 + l_b1 + l_b2)
        longest_free_span_m = belt_graph_3d.longest_free_span_m * ov_span_scale
        slack_load_share = max(
            max(kc_a1, kc_a2) / max(kc_a1 + kc_a2, 1e-9),
            max(kc_b1, kc_b2) / max(kc_b1 + kc_b2, 1e-9),
        )
    elif spec.architecture == "delta":
        # Project per-tower parallel upper/lower belt loop stiffness onto Cartesian XY via J_xy^T J_xy.
        # Active pulley-to-pulley span excludes top/bottom housing clearance (~25% of outer height;
        # FLSUN V400: 920 mm frame -> ~690 mm center distance, ~1380-1458 mm single-belt loop).
        j_norm = _delta_center_j_norm(spec)
        span_len = max(0.75 * spec.frame.height_mm * 1e-3, 0.38)
        span_short = 0.5 * span_len
        span_long = 1.5 * span_len
        # Transitions (none at the carriage clamp): the short strand enters the motor pulley; the
        # long strand wraps the top idler (in and out) and enters the motor pulley.
        ea_short = belt_effective_ea_n(
            belt, span_short, ea_override_n=belt_ea_n, linear_mass_override_kg_m=belt_mu_kg_m,
            n_pulley_tangents=1.0, chamber_temp_c=t_ch, sag_geometry_m3=0.0,
        )
        ea_long = belt_effective_ea_n(
            belt, span_long, ea_override_n=belt_ea_n, linear_mass_override_kg_m=belt_mu_kg_m,
            n_pulley_tangents=3.0, chamber_temp_c=t_ch, sag_geometry_m3=0.0,
        )
        kc_s, kc_l = ea_short / span_short, ea_long / span_long
        k_belt_cord = j_norm * (kc_s + kc_l)
        inv_len_sum = j_norm * (1.0 / span_short + 1.0 / span_long)
        drive_branches = j_norm
        k_a_loop = 0.0
        k_b_loop = 0.0
        branch_stiffnesses = ()
        belt_moving_mass_kg = j_norm * (1.0 / 3.0) * belt_mu_kg_m * (span_short + span_long)
        longest_free_span_m = span_len
        slack_load_share = max(kc_s, kc_l) / max(kc_s + kc_l, 1e-9)
    else:
        # A freely turning far idler transmits tension through the whole return run.
        # Opposing driven pulleys instead terminate both paths at their respective ends.
        box = spec.architecture == "box_cartesian"
        opposed_drives = box and spec.gantry.drive_mode == "awd"
        is_x = axis.upper() == "X"
        span_total = max(wp if is_x else dp, 0.22) * ov_span_scale
        drive_fraction = u if is_x else (1.0 - v if box else v)
        n_parallel_loops = 2.0 if box and not is_x else 1.0
        l1 = max(drive_fraction * span_total, 0.05)
        if opposed_drives:
            l2 = max((1.0 - drive_fraction) * span_total, 0.05)
            n_tan_2 = 1.0
        else:
            l2 = max((2.0 - drive_fraction) * span_total, 0.10)
            n_tan_2 = 3.0
        drive_branches = n_parallel_loops * (2.0 if opposed_drives else 1.0)

        ea1 = belt_effective_ea_n(
            belt, l1, ea_override_n=belt_ea_n, linear_mass_override_kg_m=belt_mu_kg_m,
            n_pulley_tangents=1.0, chamber_temp_c=t_ch,
        )
        ea2 = belt_effective_ea_n(
            belt, l2, ea_override_n=belt_ea_n, linear_mass_override_kg_m=belt_mu_kg_m,
            n_pulley_tangents=n_tan_2, chamber_temp_c=t_ch,
            sag_geometry_m3=l2**3 if opposed_drives else span_total**3 + ((1.0 - drive_fraction) * span_total)**3,
        )
        kc1, kc2 = ea1 / l1, ea2 / l2
        k_belt_cord = n_parallel_loops * (kc1 + kc2)
        inv_len_sum = n_parallel_loops * (1.0 / l1 + 1.0 / l2)
        k_a_loop = 0.0
        k_b_loop = 0.0
        branch_stiffnesses = ()
        belt_moving_mass_kg = n_parallel_loops * (1.0 / 3.0) * belt_mu_kg_m * (l1 + l2)
        longest_free_span_m = span_total
        slack_load_share = max(kc1, kc2) / max(kc1 + kc2, 1e-9)

    if spec.architecture != "corexy":
        k_tooth_mesh = drive_branches * mesh_per_drive
        k_idler_shaft = drive_branches * k_idler_single

        k_belt_subsystem = 1.0 / (
            1.0 / max(k_belt_cord, 1e-9)
            + 1.0 / max(k_tooth_mesh, 1e-9)
            + 1.0 / max(k_idler_shaft, 1e-9)
        )
        k_a_loop = k_belt_subsystem
        k_b_loop = k_belt_subsystem
        branch_stiffnesses = (k_belt_subsystem,)

    r_p = effective_drive_radius_m(spec, axis)
    if spec.architecture == "corexy":
        vel_scale = 1.4142
    elif spec.architecture == "delta":
        # Drive stiffness is evaluated at bed center (where ADXL resonance testing occurs):
        # center carriage-to-effector velocity ratio is R / h0 (not extreme perimeter 2.5x).
        j_xy_center = _delta_jacobian(spec, 0.0, 0.0)[:, :2]
        vel_scale = max(float(np.max(np.linalg.norm(j_xy_center, axis=1))), 1e-6)
    else:
        vel_scale = 1.0
    motor_lin_v = (kin.max_velocity_mm_s * 1e-3) * vel_scale
    max_rpm = (motor_lin_v / (2.0 * math.pi * r_p)) * 60.0
    rpm_op = max(120.0, 0.35 * max_rpm) if motor_rpm is None else abs(float(motor_rpm))

    if spec.architecture == "corexy":
        motor_factor = 4.0 if spec.gantry.drive_mode == "awd" else 2.0
    elif spec.architecture == "box_cartesian":
        if axis.upper() == "X":
            motor_factor = 2.0 if spec.gantry.drive_mode == "awd" else 1.0
        else:
            motor_factor = 4.0 if spec.gantry.drive_mode == "awd" else 2.0
    elif spec.architecture == "delta":
        motor_factor = j_norm
    else:
        motor_factor = 1.0

    if kin.drive_type == "foc_servo":
        # Under FOC (e.g. TMC4671 cascade), there is no passive open-loop magnetic spring
        # (p * T_hold): effective rotor stiffness comes from the closed-loop velocity/position
        # cascade acting through the current loop, matching fea/mechatronics.py::_stepper_em_params.
        # The elastic term is the position gain. Velocity feedback exerts a quadrature
        # force and the state-space solver carries the current-loop dynamics explicitly.
        j_mot_eff = effective_motor_inertia_kg_m2(spec, stepper_axis, axis)
        m_ref_1 = max(float(j_mot_eff), 0.0) / (r_p**2)
        m_axis = max(
            float(assembly.x_moving_mass_kg if axis.upper() == "X" else assembly.y_moving_mass_kg),
            0.05,
        )
        m_eff = m_ref_1 + m_axis / max(float(motor_factor), 1.0)
        omega_c = 2.0 * math.pi * 1200.0  # FOC_DEFAULT_CURR_BW_HZ (TMC4671 default)
        omega_v = min(2.0 * math.pi * max(float(kin.servo_vel_bw_hz), 10.0), 0.45 * omega_c)
        omega_p = 2.0 * math.pi * max(float(kin.servo_pos_bw_hz), 2.0)
        b_em = m_eff * omega_v
        k_dc = b_em * omega_p
        eta_v_foc = stepper_axis.dynamic_voltage_efficiency(rpm=rpm_op, bus_utilization=0.98)
        if servo_impedance_at_belt_mode:
            # Single-frequency response approximation used by the scalar shaper.
            omega_b = math.sqrt(k_belt_subsystem / m_axis)
            curr_lag = omega_c / math.hypot(omega_b, omega_c)
            k_motor_single = eta_v_foc * curr_lag * math.hypot(k_dc, omega_b * b_em)
        else:
            static_efficiency = stepper_axis.dynamic_voltage_efficiency(rpm=0.0, bus_utilization=0.98)
            k_motor_single = k_dc * eta_v_foc / static_efficiency
    elif motor_rpm is not None and kin.drive_type == "open_loop_stepper":
        # Tangent at zero electrical load angle and the specified synchronous speed.
        omega = rpm_op * (2.0 * math.pi / 60.0)
        voltage = StepperVoltageLimit.from_stepper(stepper_axis)
        available = stepper_axis.effective_holding_torque_nm * float(voltage.torque_scale(0.0, 0.0, omega, omega))
        k_motor_single = stepper_axis.pole_pairs * available / r_p**2
    else:
        k_theta = stepper_axis.torsional_stiffness_nm_per_rad(rpm=rpm_op)
        k_motor_single = k_theta / (r_p**2)

    k_motor_axis = motor_factor * k_motor_single
    override = spec.gantry.custom_bracket_override
    bracket_overridden = (
        override is not None or spec.model_overrides.gantry_bracket.stiffness_n_per_mm is not None
    )
    k_struct = compute_drive_structure_stiffness_n_per_m(
        assembly,
        axis,
        belt_graph_3d=belt_graph_3d,
        branch_k_by_id=branch_k_by_id if belt_graph_3d is not None else None,
    )
    k_bracket = float(k_struct["k_n_m"])
    if bracket_overridden:
        bracket_retention_pct = 100.0
    else:
        bracket_retention_pct = bkt_mat.modulus_retention_at_temp(motor_mount_temp_c) * 100.0
    k_drive = 1.0 / (
        1.0 / max(k_belt_subsystem, 1e-9)
        + 1.0 / max(k_motor_axis, 1e-9)
        + 1.0 / max(k_bracket, 1e-9)
    )
    out: dict[str, object] = {
        "k_belt_cord_n_m": k_belt_cord,
        "k_tooth_mesh_n_m": k_tooth_mesh,
        "k_idler_shaft_n_m": k_idler_shaft,
        "k_belt_subsystem_n_m": k_belt_subsystem,
        "k_motor_axis_n_m": k_motor_axis,
        "motor_rpm": rpm_op,
        # Structure between the belt pulleys (k_struct["source"]): the FE belt-path stiffness for
        # CoreXY (brackets, frame, XY joints; fea/drive_frame_path.py), the lumped bracket term for
        # bedslinger and delta, or the user's bracket override. Kept under the bracket key.
        "k_bracket_n_m": k_bracket,
        "k_structure_source": k_struct["source"],
        "k_structure_detail": k_struct,
        "k_drive_n_m": k_drive,
        "idler_info": idler_info,
        "bracket_retention_pct": bracket_retention_pct,
        "k_A_n_m": k_a_loop,
        "k_B_n_m": k_b_loop,
        "branch_stiffnesses_n_m": branch_stiffnesses,
        # CoreXY per-branch belt stiffness (clamp to drive, before the structure): A1, A2, B1, B2
        "branch_k_by_id_n_m": dict(branch_k_by_id),
        "belt_moving_mass_kg": belt_moving_mass_kg,
        "longest_free_span_m": longest_free_span_m,
        "slack_load_share": slack_load_share,
        # Belt-path geometry factor G [m]: cord compliance on this axis is G / EA for uniform EA
        "cord_geometry_factor_m": 1.0 / max(inv_len_sum, 1e-12),
    }
    if belt_graph_3d is not None:
        out["branch_lengths_m"] = {"A1": l_a1, "A2": l_a2, "B1": l_b1, "B2": l_b2}
        out.update(
            {
                "belt_graph_3d": belt_graph_3d,
                "belt_graph_uses_cad_stations": belt_graph_3d.uses_cad_stations,
                "belt_upper_plane_z_mm": round(belt_graph_3d.z_upper_plane_m * 1e3, 2),
                "belt_lower_plane_z_mm": round(belt_graph_3d.z_lower_plane_m * 1e3, 2),
                "belt_plane_dz_mm": round(belt_graph_3d.dz_belt_planes_m * 1e3, 2),
                "belt_upper_z_lever_mm": round(belt_graph_3d.upper_plane_z_lever_mm, 2),
                "belt_lower_z_lever_mm": round(belt_graph_3d.lower_plane_z_lever_mm, 2),
                "belt_to_cog_z_lever_mm": round(belt_graph_3d.belt_to_cog_z_lever_mm, 2),
                "belt_branch_lengths_mm": {
                    bid: round(br.total_length_m * ov_span_scale * 1e3, 2)
                    for bid, br in belt_graph_3d.branches.items()
                },
                "belt_effective_span_ratio_vs_stock": round(
                    belt_graph_3d.effective_span_ratio_vs_stock, 4
                ),
                "idler_architecture": idler_arch_summary,
            }
        )
    return out


def compute_drive_stiffness_n_per_m(
    assembly: AssemblyModel, axis: str = "X"
) -> tuple[float, float, float]:
    """Compute (k_belt_n_m, k_motor_axis_n_m, k_drive_n_m) coupling belt, tooth mesh, idler, motor, & bracket."""
    details = compute_drive_stiffness_details_n_per_m(assembly, axis)
    return (
        float(details["k_belt_subsystem_n_m"]),
        float(details["k_motor_axis_n_m"]),
        float(details["k_drive_n_m"]),
    )


#: Minimum slack-side tension fraction of transmitted belt loop pull to prevent curvilinear
#: tooth climb / ratcheting (industrial synchronous-belt design guideline: 10-30%, midpoint 20%).
BELT_TOOTH_JUMP_SLACK_FRAC: float = 0.20
#: Minimum teeth in simultaneous mesh on the drive pulley (Gates 2GT rating reference >= 6).
BELT_MIN_TEETH_IN_MESH: float = 6.0


def _worst_corner_slack_load_share(
    assembly: AssemblyModel,
    axis: str,
    belt: BeltSpec,
    center_share: float,
) -> float:
    """Fast O(1) worst-corner asymmetric slack-span load share ``max(k_1, k_2) / (k_1 + k_2)``.

    Evaluates pure branch geometry and cord/wrap/sag compliance at workspace extremes without
    re-solving structural FEA, catching corner span unloading missed at bed center.
    """
    from printsim.fea.components import belt_effective_ea_n
    from printsim.schema import get_profile

    spec = assembly.spec
    if spec.uses_linear_motor(axis):
        return 0.5
    t_ch = float(spec.frame.chamber_temp_c)
    belt_cfg = resolve_belt(spec, axis)
    belt_ea_n = float(belt_cfg["stiffness_ea_n"])
    belt_mu_kg_m = float(belt_cfg["linear_mass_kg_m"])
    routing_cfg = resolve_belt_routing(spec)
    ov_span_scale = float(routing_cfg["span_factor"]) / max(
        float(routing_cfg["baseline_span_factor"]), 1e-6
    )

    worst = float(center_share)
    if spec.architecture == "corexy":
        from printsim.geometry._builder_gantry import build_corexy_belt_routing_graph_3d

        min_span = 0.12 if spec.gantry.drive_mode == "awd" else 0.20
        for u_c, v_c in ((0.05, 0.05), (0.95, 0.05), (0.05, 0.95), (0.95, 0.95)):
            g = build_corexy_belt_routing_graph_3d(assembly, u_rel=u_c, v_rel=v_c)
            for b1_id, b2_id in (("A1", "A2"), ("B1", "B2")):
                br1 = g.branches[b1_id]
                br2 = g.branches[b2_id]
                l1 = max(br1.total_length_m * ov_span_scale, min_span)
                l2 = max(br2.total_length_m * ov_span_scale, min_span)
                ea1 = belt_effective_ea_n(
                    belt, l1, ea_override_n=belt_ea_n, linear_mass_override_kg_m=belt_mu_kg_m,
                    n_pulley_tangents=br1.n_pulley_tangents, chamber_temp_c=t_ch,
                    wrap_transition_radii_m=br1.wrap_transition_radii_m,
                    sag_geometry_m3=br1.sag_geometry_m3 * ov_span_scale**3,
                )
                ea2 = belt_effective_ea_n(
                    belt, l2, ea_override_n=belt_ea_n, linear_mass_override_kg_m=belt_mu_kg_m,
                    n_pulley_tangents=br2.n_pulley_tangents, chamber_temp_c=t_ch,
                    wrap_transition_radii_m=br2.wrap_transition_radii_m,
                    sag_geometry_m3=br2.sag_geometry_m3 * ov_span_scale**3,
                )
                kc1, kc2 = ea1 / l1, ea2 / l2
                share_2span = max(kc1, kc2) / max(kc1 + kc2, 1e-9)
                # 2WD has one motor per loop (2-span loop conservation: share = k_short/(k_1+k_2)).
                # 4WD AWD has two motors plus a motor-to-motor return span (L_ret ~= L_1 + L_2);
                # under equal front/rear motor load sharing, 3-span length conservation yields
                # share_awd = 0.5 * (1 + |1/k_1 - 1/k_2| / (1/k_1 + 1/k_2 + 1/k_ret))
                #           = 0.5 * (0.5 + share_2span).
                share_c = (
                    0.5 * (0.5 + share_2span)
                    if spec.gantry.drive_mode == "awd"
                    else share_2span
                )
                if share_c > worst:
                    worst = share_c
        return worst

    if spec.architecture in ("box_cartesian", "cartesian_bedslinger"):
        box = spec.architecture == "box_cartesian"
        opposed_drives = box and spec.gantry.drive_mode == "awd"
        is_x = axis.upper() == "X"
        w = spec.frame.width_mm * 1e-3
        d = spec.frame.depth_mm * 1e-3
        bx, by, _ = [v * 1e-3 for v in spec.kinematics.build_volume_mm]
        b_ext = get_profile(spec.frame.profile).width_m
        wp = max(w - 2.0 * (b_ext + 0.025), bx + 0.04)
        dp = max(d - 2.0 * (b_ext + 0.025), by + 0.04)
        span_total = max(wp if is_x else dp, 0.22) * ov_span_scale
        for frac in (0.05, 0.95):
            l1 = max(frac * span_total, 0.05)
            if opposed_drives:
                l2 = max((1.0 - frac) * span_total, 0.05)
                n_tan_2 = 1.0
                sag_2 = l2**3
            else:
                l2 = max((2.0 - frac) * span_total, 0.10)
                n_tan_2 = 3.0
                sag_2 = span_total**3 + ((1.0 - frac) * span_total) ** 3
            ea1 = belt_effective_ea_n(
                belt, l1, ea_override_n=belt_ea_n, linear_mass_override_kg_m=belt_mu_kg_m,
                n_pulley_tangents=1.0, chamber_temp_c=t_ch,
            )
            ea2 = belt_effective_ea_n(
                belt, l2, ea_override_n=belt_ea_n, linear_mass_override_kg_m=belt_mu_kg_m,
                n_pulley_tangents=n_tan_2, chamber_temp_c=t_ch, sag_geometry_m3=sag_2,
            )
            kc1, kc2 = ea1 / l1, ea2 / l2
            share_c = max(kc1, kc2) / max(kc1 + kc2, 1e-9)
            if share_c > worst:
                worst = share_c
        return worst

    return worst


@dataclass
class _BeltLoad:
    belt: BeltSpec
    loops: int
    peak_n: float
    rated_n: float
    slack_margin_n: float
    min_slack_tension_n: float
    center_slack_share: float
    worst_slack_share: float
    teeth_in_mesh: float
    span_unloading_risk: bool
    tooth_jump_risk: bool
    max_accel_m_s2: float
    shaft_bending_risk: bool
    idler_deflection_um: float


@dataclass
class _CartesianDrive:
    name: str
    max_accel_m_s2: float
    max_velocity_mm_s: float
    margin: float
    actuators: int
    max_rpm: float = 0.0
    torque_nm: float = 0.0
    available_torque_nm: float = 0.0
    thrust_n: float = 0.0
    belt_load: _BeltLoad | None = None


def _cartesian_axis_drive(
    assembly: AssemblyModel, axis: str, rail_drag_n: float, rotary_sf: float,
    shaper_factor: float, stiffness: dict[str, object],
) -> _CartesianDrive:
    """Single-axis motor and belt envelopes at requested acceleration, in SI until reporting."""
    from printsim.fea.components import operating_belt

    spec = assembly.spec
    kin = spec.kinematics
    gantry = spec.gantry
    x_axis = axis == "X"
    box = spec.architecture == "box_cartesian"
    # One actuator per loop (two per loop for rotary AWD); Box Y has two parallel drives.
    loops = 2 if box and not x_axis else 1
    mass = max(assembly.x_moving_mass_kg if x_axis else assembly.y_moving_mass_kg, 1e-9)
    accel = kin.max_accel_mm_s2 * 1e-3 * shaper_factor
    cruise_reserve = 0.5  # m/s², as for the coupled rotary drives
    if (gantry.x_drive_kind if x_axis else gantry.y_drive_kind) == "linear_motor":
        mover = gantry.linear_motor
        thrust_per_mover = (mass * accel + rail_drag_n) / loops
        peak_axis_force = loops * mover.peak_force_n / 1.15
        # The continuous rating sustains drag at cruise. Peak thrust must also start motion.
        can_cruise = rail_drag_n <= loops * mover.continuous_force_n and rail_drag_n < loops * mover.peak_force_n
        return _CartesianDrive(
            name=axis,
            actuators=loops,
            max_accel_m_s2=max(peak_axis_force - rail_drag_n, 0.0) / mass,
            max_velocity_mm_s=mover.max_velocity_mm_s if can_cruise else 0.0,
            margin=mover.peak_force_n / max(thrust_per_mover, 1e-12),
            thrust_n=thrust_per_mover,
        )

    from printsim.fea.capstan import (
        effective_drive_efficiency,
        effective_drive_radius_m,
        effective_motor_inertia_kg_m2,
        evaluate_capstan_drive_for_spec,
    )

    belt = operating_belt(spec, axis=axis)
    stepper = kin.effective_x_stepper if x_axis else kin.effective_y_stepper
    awd = box and gantry.drive_mode == "awd"
    motors = loops * (2 if awd else 1)
    if box:
        drag_scale = 0.65 if x_axis else 1.15
    else:
        drag_scale = 1.0 if x_axis else 1.4
    drag_n = rail_drag_n + 0.60 * (3.6 if awd else 2.5) * max(belt.rolling_drag_mult, 0.5) * drag_scale
    radius = effective_drive_radius_m(spec, axis)
    j_eff = effective_motor_inertia_kg_m2(spec, stepper, axis)
    eta_drive = effective_drive_efficiency(spec, axis)
    effective_mass = mass + motors * j_eff / radius**2
    torque_nm = ((mass * accel + drag_n) / eta_drive + (motors * j_eff / radius**2) * accel) * radius / motors
    max_rpm = kin.max_velocity_mm_s * 1e-3 * 60.0 / (2.0 * math.pi * radius)
    winding_temp_c = _operating_winding_temp_c(stepper, spec.frame.chamber_temp_c, kin.drive_type, torque_nm)
    available_nm = stepper_available_torque_nm(
        stepper, 0.70 * max_rpm, drive_type=kin.drive_type, winding_temp_c=winding_temp_c
    )
    velocity = _compute_motor_max_velocity_mm_s(
        stepper, radius, kin.drive_type, rotary_sf, 1.0,
        ((mass * cruise_reserve + drag_n) / eta_drive + (motors * j_eff / radius**2) * cruise_reserve) * radius / motors,
        winding_temp_c=winding_temp_c,
    )

    idler: dict[str, float] = stiffness["idler_info"]  # type: ignore[assignment]
    center_share = float(stiffness["slack_load_share"])
    worst_share = _worst_corner_slack_load_share(assembly, axis, belt, center_share)
    rating = spec.model_overrides.belt.max_working_tension_n
    rated_n = belt.max_working_tension_n if rating is None else rating
    # Each loop sees its own pretension and its share of the external carriage load.
    f_loop = (mass * accel + drag_n) / loops
    tension_swing = worst_share * f_loop
    t_slack_min = belt.pretension_n - tension_swing
    cap_ax = evaluate_capstan_drive_for_spec(
        spec, axis, peak_loop_force_n=f_loop, peak_belt_tension_n=belt.pretension_n + tension_swing
    )
    z_mesh = float(belt.pulley_teeth) * (float(belt.wrap_angle_deg) / 360.0)
    if belt.is_capstan_media:
        min_seating_n = float(idler["min_slack_tension_n"])
        f_avail_idler = max((belt.pretension_n - idler["min_slack_tension_n"]) / max(worst_share, 0.5), 0.0)
        f_avail_seating = (
            cap_ax.drum.traction_slip_force_n
            if cap_ax is not None and cap_ax.drum is not None and cap_ax.drum.termination == "friction_wrap"
            else max(belt.pretension_n / max(worst_share, 0.5), 0.0)
        )
        tooth_jump = False
        slack_margin_n = t_slack_min - min_seating_n
        if cap_ax is not None and (cap_ax.traction_slip_risk or cap_ax.stage1_slip_risk):
            slack_margin_n = min(slack_margin_n, -1.0)
    else:
        min_seating_n = max(float(idler["min_slack_tension_n"]), BELT_TOOTH_JUMP_SLACK_FRAC * f_loop)
        f_avail_idler = max((belt.pretension_n - idler["min_slack_tension_n"]) / max(worst_share, 0.5), 0.0)
        f_avail_seating = max(belt.pretension_n / max(worst_share + BELT_TOOTH_JUMP_SLACK_FRAC, 0.7), 0.0)
        tooth_jump = (t_slack_min < min_seating_n) or (z_mesh < BELT_MIN_TEETH_IN_MESH)
        slack_margin_n = t_slack_min - min_seating_n
        if cap_ax is not None and cap_ax.stage1_slip_risk:
            slack_margin_n = min(slack_margin_n, -1.0)
    f_avail_tight = max((rated_n - belt.pretension_n) / max(worst_share, 0.5), 0.0)
    f_avail_stage1 = math.inf
    if cap_ax is not None and cap_ax.reducer is not None:
        r2_eff = 0.5 * (cap_ax.reducer.output_drum_diam_m + cap_ax.reducer.stage1_cable_diam_m)
        r_drv = 0.5 * cap_ax.drive_drum_effective_diam_m
        f_avail_stage1 = cap_ax.reducer.stage1_slip_force_n * (r2_eff / max(r_drv, 1e-4))
    belt_force_limit = loops * min(f_avail_idler, f_avail_seating, f_avail_tight, f_avail_stage1)
    shaft_limit_n = 80.0 if stepper.shaft_diameter_mm >= 6.0 else 45.0
    load = _BeltLoad(
        belt=belt,
        loops=loops,
        peak_n=belt.pretension_n + tension_swing,
        rated_n=rated_n,
        slack_margin_n=slack_margin_n,
        min_slack_tension_n=t_slack_min,
        center_slack_share=center_share,
        worst_slack_share=worst_share,
        teeth_in_mesh=z_mesh,
        span_unloading_risk=t_slack_min <= 0.0,
        tooth_jump_risk=tooth_jump,
        max_accel_m_s2=max(belt_force_limit - drag_n, 0.0) / mass,
        idler_deflection_um=idler["idler_shaft_deflection_um"],
        shaft_bending_risk=(
            idler["idler_shaft_deflection_um"] > 12.0
            or (not gantry.double_shear_pulleys and belt.pretension_n > shaft_limit_n)
        ),
    )
    eff_mass_budget = mass / eta_drive + motors * j_eff / radius**2
    return _CartesianDrive(
        name=axis,
        actuators=motors,
        max_rpm=max_rpm,
        max_accel_m_s2=max(motors * available_nm / (rotary_sf * radius) - drag_n / eta_drive, 0.0) / eff_mass_budget,
        max_velocity_mm_s=velocity,
        margin=available_nm / max(torque_nm, 1e-12),
        torque_nm=torque_nm,
        available_torque_nm=available_nm,
        belt_load=load,
    )


def analyze_kinematics(assembly: AssemblyModel) -> KinematicsReport:
    """Evaluate packaging efficiency, stepper torque margin, belt slip, and workspace."""
    from printsim.fea.components import operating_belt

    spec = assembly.spec
    kin = spec.kinematics
    belt = operating_belt(spec)

    bx, by, bz = kin.build_volume_mm
    fw, fd, fh = spec.frame.width_mm, spec.frame.depth_mm, spec.frame.height_mm
    build_l = (bx * by * bz) * 1e-6
    frame_l = (fw * fd * fh) * 1e-6
    pkg_eff = 100.0 * build_l / max(frame_l, 1e-6)

    # Pulley / capstan drum kinematics (effective motor pitch radius = R_drive / N_red)
    from printsim.fea.capstan import (
        effective_drive_efficiency,
        effective_drive_radius_m,
        effective_motor_inertia_kg_m2,
        evaluate_capstan_drive_for_spec,
    )

    r_p = effective_drive_radius_m(spec, "X")
    eta_drive = effective_drive_efficiency(spec, "X")
    v_max_m_s = kin.max_velocity_mm_s * 1e-3
    a_max_m_s2 = kin.max_accel_mm_s2 * 1e-3

    is_awd = spec.architecture in ("corexy", "box_cartesian") and spec.gantry.drive_mode == "awd"
    drive_mode = "awd" if is_awd else "2wd"
    if spec.architecture == "box_cartesian":
        xy_motor_count = 6 if is_awd else 3
    else:
        xy_motor_count = 4 if is_awd else (3 if spec.architecture == "delta" else 2)

    # Linear friction: belt/idler rolling hysteresis (~60% of baseline 2.5 N / 3.6 N AWD,
    # scaled by belt.rolling_drag_mult) plus per-axis guideway carriage seal & preload friction
    # from HIWIN/THK rolling + seal drag (`axis_guideway_friction_n`).
    from printsim.fea.modal_damping import axis_guideway_friction_n

    f_fric_base = 3.6 if is_awd else 2.5
    drag_mult = max(float(belt.rolling_drag_mult), 0.5)
    f_belt_drag = 0.60 * f_fric_base * drag_mult
    rail_fric_x_n = float(axis_guideway_friction_n(assembly, "X")[0])
    rail_fric_y_n = float(axis_guideway_friction_n(assembly, "Y")[0])
    j_rot = effective_motor_inertia_kg_m2(spec, kin.xy_stepper, "X")
    m_x = assembly.x_moving_mass_kg
    m_y = assembly.y_moving_mass_kg

    delta_env: dict[str, object] | None = None
    if spec.architecture == "corexy":
        vel_scale = math.sqrt(2.0)
    elif spec.architecture == "delta":
        m_c_car = (spec.gantry.carriage_mass_g / 3.0) * 1e-3
        delta_env = _delta_workspace_envelope(
            spec=spec,
            m_e_kg=m_x,
            m_c_kg=m_c_car,
            r_p_m=r_p,
            j_rot_kg_m2=j_rot,
            f_fric_car_n=(f_belt_drag + rail_fric_x_n) / 3.0,
        )
        vel_scale = float(delta_env["max_speed_ratio"])
    else:
        vel_scale = 1.0

    # CoreXY diagonal moves run a single motor at sqrt(2)*v; Delta runs at max|J*u|*v
    motor_lin_v = v_max_m_s * vel_scale
    max_rpm = (motor_lin_v / (2.0 * math.pi * r_p)) * 60.0

    drive_type = kin.drive_type
    op_rpm = max_rpm * 0.7
    sf = 1.15 if drive_type == "foc_servo" else (1.20 if drive_type == "closed_loop_stepper" else 1.35)
    # Motor acceleration overhead of an inverse-model smoother (its kernel's L1 norm): 1.169 single
    # zero, 1.127 double zero, 1.087 split zeros. 1.0 for every non-negative kernel.
    from printsim.fea.klipper_shaper import INVERSE_MODEL_L1_ACCEL_FACTOR

    shaper_l1_factor = INVERSE_MODEL_L1_ACCEL_FACTOR.get(kin.input_shaper.strip().upper(), 1.0)
    independent_axes = spec.architecture in ("box_cartesian", "cartesian_bedslinger")
    a_reserve_m_s2 = 0.5  # 500 mm/s^2 cruise accel reserve
    details = compute_drive_stiffness_details_n_per_m(assembly, "X")
    details_y = compute_drive_stiffness_details_n_per_m(assembly, "Y") if independent_axes else details
    xy_winding_temp_c: float | None = None

    if spec.architecture == "corexy":
        k_mot = 4.0 if is_awd else 2.0
        # CoreXY always has 2 belt loops (A and B) transmitting carriage force; AWD halves per-motor
        # torque (k_mot = 4) and balances the 2WD 3:1 unequal branch split to 50/50, rather than doubling belts.
        k_belts_xy = 2.0
        fx_fric = f_belt_drag + rail_fric_x_n
        fy_fric = f_belt_drag + rail_fric_y_n
        m_x_mot = m_x / eta_drive + k_mot * j_rot / (r_p**2)
        m_y_mot = m_y / eta_drive + k_mot * j_rot / (r_p**2)
        fx_fric_eff = fx_fric / eta_drive
        fy_fric_eff = fy_fric / eta_drive
        # Pure X & pure Y motor torque demands (single-axis move) + exact worst-direction torque
        t_req_x = ((m_x_mot * a_max_m_s2 + fx_fric_eff) / k_mot) * r_p
        t_req_y = ((m_y_mot * a_max_m_s2 + fy_fric_eff) / k_mot) * r_p
        t_req_max = max(
            (math.hypot(m_x_mot * a_max_m_s2 + fx_fric_eff, m_y_mot * a_max_m_s2 + fy_fric_eff) / k_mot) * r_p,
            1e-6,
        )
        peak_belt_force = math.hypot(m_x * a_max_m_s2 + fx_fric, m_y * a_max_m_s2 + fy_fric) / k_belts_xy

        # Available torque at 70% peak speed with warm operating winding resistance R(T_w)
        xy_winding_temp_c = _operating_winding_temp_c(
            kin.xy_stepper, spec.frame.chamber_temp_c, drive_type, t_req_max
        )
        t_avail = stepper_available_torque_nm(
            kin.xy_stepper, op_rpm, drive_type=drive_type, winding_temp_c=xy_winding_temp_c
        )
        f_mot_budget = (t_avail / sf) / max(r_p, 1e-6) * k_mot
        a_x_m_s2 = max(f_mot_budget - fx_fric_eff, 0.0) / max(m_x_mot, 1e-9)
        a_y_m_s2 = max(f_mot_budget - fy_fric_eff, 0.0) / max(m_y_mot, 1e-9)
        a_worst_m_s2 = _solve_worst_dir_corexy_accel(m_x_mot, m_y_mot, fx_fric_eff, fy_fric_eff, f_mot_budget)
        motor_max_accel_x_mm_s2 = (a_x_m_s2 / shaper_l1_factor) * 1000.0
        motor_max_accel_y_mm_s2 = (a_y_m_s2 / shaper_l1_factor) * 1000.0
        motor_max_accel_mm_s2 = (a_worst_m_s2 / shaper_l1_factor) * 1000.0
        t_req_reserve = (
            math.hypot(m_x_mot * a_reserve_m_s2 + fx_fric_eff, m_y_mot * a_reserve_m_s2 + fy_fric_eff) / k_mot
        ) * r_p
    elif spec.architecture == "delta" and delta_env is not None:
        max_torque_fn = delta_env["max_torque_nm"]  # type: ignore[assignment]
        max_belt_fn = delta_env["max_belt_force_n"]  # type: ignore[assignment]
        max_a_torque_fn = delta_env["max_accel_torque_m_s2"]  # type: ignore[assignment]
        t_req_x = float(max_torque_fn(a_max_m_s2, "x"))  # type: ignore[operator]
        t_req_y = float(max_torque_fn(a_max_m_s2, "y"))  # type: ignore[operator]
        t_req_max = max(float(max_torque_fn(a_max_m_s2, None)), 1e-6)  # type: ignore[operator]
        peak_belt_force = float(max_belt_fn(a_max_m_s2))  # type: ignore[operator]

        xy_winding_temp_c = _operating_winding_temp_c(
            kin.xy_stepper, spec.frame.chamber_temp_c, drive_type, t_req_max
        )
        t_avail = stepper_available_torque_nm(
            kin.xy_stepper, op_rpm, drive_type=drive_type, winding_temp_c=xy_winding_temp_c
        )
        t_budget = t_avail / sf
        a_x_m_s2 = float(max_a_torque_fn(t_budget, "x"))  # type: ignore[operator]
        a_y_m_s2 = float(max_a_torque_fn(t_budget, "y"))  # type: ignore[operator]
        a_worst_m_s2 = float(max_a_torque_fn(t_budget, None))  # type: ignore[operator]
        motor_max_accel_x_mm_s2 = (a_x_m_s2 / shaper_l1_factor) * 1000.0
        motor_max_accel_y_mm_s2 = (a_y_m_s2 / shaper_l1_factor) * 1000.0
        motor_max_accel_mm_s2 = (a_worst_m_s2 / shaper_l1_factor) * 1000.0
        t_req_reserve = float(max_torque_fn(a_reserve_m_s2, None))  # type: ignore[operator]
    else:
        x_drive = _cartesian_axis_drive(assembly, "X", rail_fric_x_n, sf, shaper_l1_factor, details)
        y_drive = _cartesian_axis_drive(assembly, "Y", rail_fric_y_n, sf, shaper_l1_factor, details_y)
        drives = (x_drive, y_drive)
        xy_motor_count = x_drive.actuators + y_drive.actuators
        max_rpm = max(x_drive.max_rpm, y_drive.max_rpm)
        motor_max_accel_x_mm_s2 = 1000.0 * x_drive.max_accel_m_s2 / shaper_l1_factor
        motor_max_accel_y_mm_s2 = 1000.0 * y_drive.max_accel_m_s2 / shaper_l1_factor
        motor_max_accel_mm_s2 = min(motor_max_accel_x_mm_s2, motor_max_accel_y_mm_s2)
        t_req_x, t_req_y = x_drive.torque_nm, y_drive.torque_nm
        t_req_max = max(t_req_x, t_req_y)
        t_avail = min((d.available_torque_nm for d in drives if d.belt_load), default=0.0)

    if independent_axes:
        margin = min(d.margin for d in drives)
    else:
        margin = t_avail / t_req_max
    max_safe_a = motor_max_accel_mm_s2

    stepper = kin.xy_stepper
    k_belt_n_m = float(details["k_belt_subsystem_n_m"])
    k_tooth_n_m = float(details["k_tooth_mesh_n_m"])
    k_idler_n_m = float(details["k_idler_shaft_n_m"])
    k_motor_n_m = float(details["k_motor_axis_n_m"])
    k_bracket_n_m = float(details["k_bracket_n_m"])
    k_drive_n_m = float(details["k_drive_n_m"])
    idler_info: dict[str, float] = details["idler_info"]  # type: ignore[assignment]
    bracket_ret_pct = float(details["bracket_retention_pct"])

    max_idler_deflection = idler_info["idler_shaft_deflection_um"]
    speed_limit_axis = None
    speed_limit_source = "motor_voltage"
    slip_pretension = belt.pretension_n
    max_pretension = belt.pretension_n
    if independent_axes:
        speed_limit = min(drives, key=lambda d: d.max_velocity_mm_s)
        speed_limit_axis = speed_limit.name
        if speed_limit.belt_load is None:
            speed_limit_source = "linear_motor_rating" if speed_limit.max_velocity_mm_s > 0 else "linear_motor_thrust"
        motor_max_velocity_mm_s = speed_limit.max_velocity_mm_s
        loads = [d.belt_load for d in drives if d.belt_load is not None]
        belt_x_a, belt_y_a = (
            1000.0 * d.belt_load.max_accel_m_s2 / shaper_l1_factor if d.belt_load else None
            for d in drives
        )
        # Use a finite nonbinding ceiling for beltless machines in JSON reports.
        belt_max_accel_mm_s2 = 1000.0 * min((load.max_accel_m_s2 for load in loads), default=1e6) / shaper_l1_factor
        belt_slip = any(load.slack_margin_n < 0.0 for load in loads)
        belt_span_unloading = any(load.span_unloading_risk for load in loads)
        belt_tooth_jump = any(load.tooth_jump_risk for load in loads)
        belt_center_share = max((load.center_slack_share for load in loads), default=0.5)
        belt_worst_share = max((load.worst_slack_share for load in loads), default=0.5)
        belt_min_slack_t = min((load.min_slack_tension_n for load in loads), default=0.0)
        belt_z_mesh = min((load.teeth_in_mesh for load in loads), default=10.0)
        belt_overtension = any(load.peak_n > load.rated_n for load in loads)
        shaft_bending = any(load.shaft_bending_risk for load in loads)
        max_idler_deflection = max((load.idler_deflection_um for load in loads), default=0.0)
        frame_preload = sum(2.0 * load.loops * load.belt.pretension_n for load in loads)
        max_pretension = max((load.belt.pretension_n for load in loads), default=0.0)
        slip_pretension = min(loads, key=lambda load: load.slack_margin_n).belt.pretension_n if loads else 0.0
        # Expose the peak and applicable rating together for unequal belts.
        if loads:
            critical = max(loads, key=lambda load: load.peak_n / load.rated_n)
            peak_tension, belt_max_t = critical.peak_n, critical.rated_n
            belt = critical.belt
        else:
            peak_tension = belt_max_t = 0.0
        cap_summary = evaluate_capstan_drive_for_spec(
            spec,
            "X",
            peak_loop_force_n=max((peak_tension - belt.pretension_n) / max(belt_worst_share, 0.5), 0.0)
            if loads
            else 0.0,
            peak_belt_tension_n=peak_tension if loads else None,
        )
    else:
        # CoreXY and delta actuators share a belt type and couple XY motion.
        belt_max_t = float(resolve_belt(spec)["max_working_tension_n"])
        belt_center_share = float(details.get("slack_load_share", 0.5))
        belt_worst_share = _worst_corner_slack_load_share(assembly, "X", belt, belt_center_share)
        peak_tension = belt.pretension_n + belt_worst_share * peak_belt_force
        belt_min_slack_t = belt.pretension_n - belt_worst_share * peak_belt_force
        belt_z_mesh = float(belt.pulley_teeth) * (float(belt.wrap_angle_deg) / 360.0)
        cap_summary = evaluate_capstan_drive_for_spec(
            spec,
            "X",
            peak_loop_force_n=peak_belt_force,
            peak_belt_tension_n=peak_tension,
        )
        belt_span_unloading = belt_min_slack_t <= 0.0
        if belt.is_capstan_media:
            min_seating_n = float(idler_info["min_slack_tension_n"])
            belt_tooth_jump = False
            belt_slip = (
                belt_span_unloading
                or (belt_min_slack_t < min_seating_n)
                or (cap_summary is not None and (cap_summary.traction_slip_risk or cap_summary.stage1_slip_risk))
            )
            f_avail_idler = max(
                (belt.pretension_n - idler_info["min_slack_tension_n"]) / max(belt_worst_share, 0.5),
                0.0,
            )
            f_avail_seating = (
                cap_summary.drum.traction_slip_force_n
                if cap_summary is not None
                and cap_summary.drum is not None
                and cap_summary.drum.termination == "friction_wrap"
                else max(belt.pretension_n / max(belt_worst_share, 0.5), 0.0)
            )
        else:
            min_seating_n = max(
                float(idler_info["min_slack_tension_n"]), BELT_TOOTH_JUMP_SLACK_FRAC * peak_belt_force
            )
            belt_tooth_jump = (belt_min_slack_t < min_seating_n) or (belt_z_mesh < BELT_MIN_TEETH_IN_MESH)
            belt_slip = (belt_min_slack_t < min_seating_n) or (
                cap_summary is not None and cap_summary.stage1_slip_risk
            )
            f_avail_idler = max(
                (belt.pretension_n - idler_info["min_slack_tension_n"]) / max(belt_worst_share, 0.5),
                0.0,
            )
            f_avail_seating = max(
                belt.pretension_n / max(belt_worst_share + BELT_TOOTH_JUMP_SLACK_FRAC, 0.7),
                0.0,
            )
        f_avail_stage1 = math.inf
        if cap_summary is not None and cap_summary.reducer is not None:
            r2_eff = 0.5 * (cap_summary.reducer.output_drum_diam_m + cap_summary.reducer.stage1_cable_diam_m)
            r_drv = 0.5 * cap_summary.drive_drum_effective_diam_m
            motors_per_loop = 2.0 if (spec.architecture == "corexy" and is_awd) else 1.0
            f_avail_stage1 = motors_per_loop * cap_summary.reducer.stage1_slip_force_n * (r2_eff / max(r_drv, 1e-4))
        f_belt_avail = min(f_avail_idler, f_avail_seating, f_avail_stage1)
        if spec.architecture == "corexy":
            a_belt_worst = _solve_worst_dir_corexy_accel(m_x, m_y, fx_fric, fy_fric, 2.0 * f_belt_avail)
            frame_preload = (8.0 if is_awd else 4.0) * belt.pretension_n
        else:
            max_a_belt_fn = delta_env["max_accel_belt_m_s2"]  # type: ignore[index]
            a_belt_worst = float(max_a_belt_fn(f_belt_avail))
            frame_preload = 6.0 * belt.pretension_n
        belt_max_accel_mm_s2 = 1000.0 * a_belt_worst / shaper_l1_factor
        belt_x_a = belt_y_a = belt_max_accel_mm_s2
        belt_overtension = peak_tension > belt_max_t
        shaft_limit_n = 80.0 if stepper.shaft_diameter_mm >= 6.0 else 45.0
        shaft_bending = idler_info["idler_shaft_deflection_um"] > 12.0 or (
            not spec.gantry.double_shear_pulleys and belt.pretension_n > shaft_limit_n
        )
        motor_max_velocity_mm_s = _compute_motor_max_velocity_mm_s(
            stepper, r_p, drive_type, sf, vel_scale, t_req_reserve,
            winding_temp_c=xy_winding_temp_c,
        )
    belt_mass_override = spec.model_overrides.belt.linear_mass_g_per_m
    belt_mass_per_m = belt.linear_mass_kg_m if belt_mass_override is None else belt_mass_override * 1e-3
    belt_pluck_150 = belt.pluck_freq_hz(150.0, linear_mass_kg_m=belt_mass_per_m)

    # Validate Delta reachability & minimum arm elevation angle (>= 20 deg) across inscribed circular bed
    delta_ok = True
    if spec.architecture == "delta":
        r_bed = 0.5 * min(bx, by)
        cx_bed, cy_bed = 0.5 * bx, 0.5 * by
        arm_len = spec.kinematics.delta_arm_length_mm
        sin_min_angle = math.sin(math.radians(20.0))
        test_pts_xy = [(cx_bed, cy_bed)] + [
            (
                cx_bed + r_bed * math.cos(2.0 * math.pi * k / 24.0),
                cy_bed + r_bed * math.sin(2.0 * math.pi * k / 24.0),
            )
            for k in range(24)
        ]
        for px, py in test_pts_xy:
            for pz in (0.0, bz):
                try:
                    car_zs = inverse_kinematics(spec, (px, py, pz))
                except ValueError:
                    delta_ok = False
                    break
                if any(((z_c - pz) / max(arm_len, 1e-6)) < sin_min_angle for z_c in car_zs):
                    delta_ok = False
                    break
            if not delta_ok:
                break

    bkt_id = spec.gantry.bracket_material
    bkt_resolved = resolve_gantry_bracket(spec)
    bracket_creep = max_pretension > float(bkt_resolved["creep_tension_limit_n"])
    if independent_axes:
        operating_points = {d.name: (d.torque_nm, d.max_rpm) for d in drives}
    else:
        operating_points = {"XY": (t_req_max, max_rpm)}
    windings = [
        estimate_rotary_winding(spec, axis, motor, *operating_points[axis])
        for axis, motor in installed_xy_steppers(spec)
    ]
    # Legacy scalar metrics describe one installed motor, with an active warning taking priority.
    winding = max(windings, key=lambda w: (w.overcurrent, w.thermal_risk, w.heat_w), default=None)

    min_pulley_t = belt.min_pulley_teeth
    min_back_idler = belt.min_back_idler_diameter_mm
    eff_back_idler = belt.effective_back_idler_diameter_mm
    belt_thermal_ret_pct = belt.tooth_modulus_retention(spec.frame.chamber_temp_c) * 100.0
    if independent_axes:
        installed_belts = [
            _installed_belt(d.name, d.belt_load.belt, spec.frame.chamber_temp_c, False, spec.gantry.capstan)
            for d in drives if d.belt_load is not None
        ]
    else:
        installed_belts = [
            _installed_belt("XY", belt, spec.frame.chamber_temp_c, spec.architecture == "corexy", spec.gantry.capstan)
        ]
    if not installed_belts:
        belt_pluck_150 = 0.0
    if cap_summary is not None and cap_summary.is_capstan_media:
        pulley_circ_mm = math.pi * cap_summary.drive_drum_effective_diam_m * 1e3
        vfa_range: list[float] = []  # Smooth capstan cables/bands have zero chordal tooth-passing VFA
    else:
        pulley_circ_mm = float(belt.pulley_teeth) * float(belt.pitch_mm)
        m_x_eff = max(assembly.x_moving_mass_kg, 0.05)
        m_y_eff = max(assembly.y_moving_mass_kg, 0.05)
        k_drive_y_n_m = float(details_y["k_drive_n_m"])
        f_drive_x = math.sqrt(max(k_drive_n_m, 1.0) / m_x_eff) / (2.0 * math.pi)
        f_drive_y = math.sqrt(max(k_drive_y_n_m, 1.0) / m_y_eff) / (2.0 * math.pi)
        f_drive_ref = min(f_drive_x, f_drive_y)
        v_vfa_center = min(max(float(belt.pitch_mm) * f_drive_ref, 35.0), 304.0)
        vfa_range = [
            round(max(30.0, 0.85 * v_vfa_center), 1),
            round(min(350.0, 1.15 * v_vfa_center), 1),
        ]
    cap_bend_fatigue = bool(
        cap_summary is not None
        and (
            (cap_summary.drum is not None and cap_summary.drum.bend_fatigue_risk)
            or (cap_summary.reducer is not None and cap_summary.reducer.stage1_pinion_fatigue_risk)
        )
    )

    foc_vel_lag_um: float | None = None
    foc_accel_lag_um: float | None = None
    if drive_type == "foc_servo":
        omega_p = 2.0 * math.pi * max(float(kin.servo_pos_bw_hz), 2.0)
        omega_v = min(
            2.0 * math.pi * max(float(kin.servo_vel_bw_hz), 10.0),
            0.45 * 2.0 * math.pi * 1200.0,
        )
        # Steady-state following error in step/dir position mode without velocity FF: v / omega_p,
        # and with velocity FF enabled (no accel FF) during max_accel ramps: a / (omega_v * omega_p).
        foc_vel_lag_um = (v_max_m_s / omega_p) * 1e6
        foc_accel_lag_um = (a_max_m_s2 / (omega_v * omega_p)) * 1e6

    override = spec.gantry.custom_bracket_override
    return KinematicsReport(
        architecture=spec.architecture,
        build_volume_liters=build_l,
        frame_volume_liters=frame_l,
        packaging_efficiency_pct=pkg_eff,
        max_motor_rpm=max_rpm,
        available_torque_at_vmax_nm=t_avail,
        required_torque_x_nm=t_req_x,
        required_torque_y_nm=t_req_y,
        torque_safety_margin=margin,
        max_safe_accel_motor_mm_s2=max_safe_a,
        step_skip_risk=margin < 1.15,
        belt_peak_tension_n=peak_tension,
        belt_slip_risk=belt_slip,
        delta_workspace_valid=delta_ok,
        drive_mode=drive_mode,
        drive_type=drive_type,
        belt_routing=spec.gantry.belt_routing,
        xy_motor_count=xy_motor_count,
        belt_pluck_freq_150mm_hz=belt_pluck_150,
        belt_max_working_tension_n=belt_max_t,
        belt_overtension_risk=belt_overtension,
        installed_belts=installed_belts,
        steel_core_fatigue_risk=any(b.steel_fatigue for b in installed_belts),
        belt_bend_fatigue_risk=any(b.bend_fatigue for b in installed_belts) or cap_bend_fatigue,
        belt_creep_risk=any(b.creep for b in installed_belts),
        belt_min_pulley_teeth=min_pulley_t,
        belt_min_back_idler_mm=min_back_idler,
        belt_back_idler_mm=eff_back_idler,
        belt_body_material=belt.body_material,
        belt_thermal_retention_pct=belt_thermal_ret_pct,
        belt_label=belt.label if installed_belts else "No XY belt",
        belt_validation_tier=belt.validation_tier,
        belt_theoretical_summary=belt.theoretical_summary,
        belt_practical_issues=belt.practical_issues,
        pulley_circumference_mm=pulley_circ_mm,
        vfa_belt_tooth_speed_range_mm_s=vfa_range,
        shaft_bending_risk=shaft_bending,
        frame_belt_preload_n=frame_preload,
        motor_winding_axis=winding.axis if winding else None,
        motor_rated_current_a=winding.stepper.rated_current_a if winding else None,
        motor_insulation_class=winding.stepper.insulation_class if winding else None,
        rotary_windings=windings,
        motor_run_current_a=winding.stepper.run_current_a if winding else 0.0,
        motor_stiffness_n_per_mm=k_motor_n_m * 1e-3,
        belt_stiffness_n_per_mm=k_belt_n_m * 1e-3,
        bracket_material=bkt_id,
        bracket_stiffness_n_per_mm=compute_bracket_stiffness_n_per_m(assembly) * 1e-3,
        drive_structure_stiffness_n_per_mm=k_bracket_n_m * 1e-3,
        drive_structure_source=str(details.get("k_structure_source", "material_bracket")),
        bracket_creep_risk=bracket_creep,
        drive_stiffness_n_per_mm=k_drive_n_m * 1e-3,
        motor_voltage_efficiency_pct=winding.voltage_efficiency_pct if winding else 0.0,
        motor_heat_w_each=winding.heat_w if winding else 0.0,
        motor_rms_current_a=winding.current_a if winding else 0.0,
        required_torque_peak_nm=t_req_max,
        motor_est_temp_c=winding.temp_c if winding else 0.0,
        motor_max_winding_temp_c=winding.stepper.max_winding_temp_c if winding else 0.0,
        motor_thermal_risk=any(w.thermal_risk for w in windings),
        motor_overcurrent_risk=any(w.overcurrent for w in windings),
        tooth_mesh_stiffness_n_per_mm=k_tooth_n_m * 1e-3,
        idler_shaft_stiffness_n_per_mm=k_idler_n_m * 1e-3,
        idler_shaft_deflection_um=max_idler_deflection,
        bearing_play_um=idler_info["bearing_play_um"],
        bracket_modulus_retention_pct=bracket_ret_pct,
        custom_bracket_active=override is not None,
        custom_bracket_label=override.label if override is not None else "",
        motor_max_accel_x_mm_s2=motor_max_accel_x_mm_s2,
        motor_max_accel_y_mm_s2=motor_max_accel_y_mm_s2,
        motor_max_accel_mm_s2=motor_max_accel_mm_s2,
        belt_max_accel_mm_s2=belt_max_accel_mm_s2,
        belt_max_accel_x_mm_s2=belt_x_a,
        belt_max_accel_y_mm_s2=belt_y_a,
        motor_max_velocity_mm_s=motor_max_velocity_mm_s,
        motor_velocity_limit_axis=speed_limit_axis,
        motor_velocity_limit_source=speed_limit_source,
        required_thrust_x_n=x_drive.thrust_n if independent_axes else 0.0,
        required_thrust_y_n=y_drive.thrust_n if independent_axes else 0.0,
        belt_slip_pretension_n=slip_pretension,
        belt_center_slack_load_share=belt_center_share,
        belt_worst_slack_load_share=belt_worst_share,
        belt_min_slack_tension_n=belt_min_slack_t,
        belt_teeth_in_mesh=belt_z_mesh,
        belt_span_unloading_risk=belt_span_unloading,
        belt_tooth_jump_risk=belt_tooth_jump,
        foc_uncompensated_vel_lag_um=foc_vel_lag_um,
        foc_vel_ff_accel_lag_um=foc_accel_lag_um,
        capstan=cap_summary.to_dict() if cap_summary is not None else None,
        shaper_l1_accel_factor=shaper_l1_factor,
        rail_friction_x_n=rail_fric_x_n,
        rail_friction_y_n=rail_fric_y_n,
    )


@dataclass(frozen=True)
class PathMotorMarginResult:
    """Per-segment drive torque/force margin & belt unloading risk at actual speed, accel, and XY pos."""

    available_torque_nm: float
    required_torque_nm: float
    torque_margin: float  # available / required (or available_force / required_force for linear motors)
    peak_motor_rpm: float
    limiting_motor: str  # "A", "B", "X", "Y", "tower_0".."tower_2", or "none"
    safety_factor: float
    step_skip: bool  # True when margin < 1.0 (required exceeds usable drive capacity at this speed/dir)
    low_margin: bool  # True when margin < safety_factor
    max_accel_at_speed_mm_s2: float  # Directional safe max accel at this exact speed & direction
    belt_slack_tension_n: float | None = None
    belt_slack_load_share: float = 0.5
    belt_unloading: bool = False  # True when local slack-span tension <= 0 N
    belt_tooth_jump_risk: bool = False  # True when slack < max(min_idler, 0.20*|F_loop|) or Z_mesh < 6


@dataclass(frozen=True)
class PathDriveModel:
    """Precomputed installed-drive parameters for fast path-aware per-segment margin checks (SI)."""

    spec: PrinterSpec
    architecture: str
    drive_type: str
    safety_factor: float
    shaper_l1_factor: float
    is_awd: bool
    m_x_kg: float
    m_y_kg: float
    rail_fric_x_n: float
    rail_fric_y_n: float
    f_belt_drag_n: float
    # CoreXY / Delta shared stepper & pulley
    xy_stepper: StepperSpec
    r_p_m: float
    # Independent Cartesian (box_cartesian / cartesian_bedslinger) per-axis drive specs
    x_is_linear: bool = False
    y_is_linear: bool = False
    x_stepper: StepperSpec | None = None
    y_stepper: StepperSpec | None = None
    r_px_m: float = 0.006366197723675814
    r_py_m: float = 0.006366197723675814
    x_motors: int = 1
    y_motors: int = 1
    x_loops: int = 1
    y_loops: int = 1
    x_drag_n: float = 0.0
    y_drag_n: float = 0.0
    # Delta specifics
    delta_carriage_mass_kg: float = 0.0
    delta_fric_per_carriage_n: float = 0.0
    build_volume_m: tuple[float, float, float] = (0.3, 0.3, 0.3)
    # Warm operating winding temperatures (C) for R(T_w) voltage derating (None -> 25 C)
    xy_winding_temp_c: float | None = None
    x_winding_temp_c: float | None = None
    y_winding_temp_c: float | None = None
    # Belt unloading & tooth-jump parameters (None pretension disables belt check, e.g. linear motor)
    belt_pretension_n: float | None = None
    belt_min_slack_n: float = 1.8
    belt_teeth_in_mesh: float = 10.0
    belt_worst_slack_share: float = 0.5
    # CoreXY 4-corner branch lengths ((l_a1, l_a2, l_b1, l_b2) at (0.05,0.05),(0.95,0.05),(0.05,0.95),(0.95,0.95))
    corexy_corner_branch_m: tuple[tuple[float, float, float, float], ...] | None = None
    # Independent Cartesian per-axis belt specs
    x_belt_pretension_n: float | None = None
    x_belt_min_slack_n: float = 1.8
    x_belt_teeth_in_mesh: float = 10.0
    x_belt_worst_share: float = 0.5
    y_belt_pretension_n: float | None = None
    y_belt_min_slack_n: float = 1.8
    y_belt_teeth_in_mesh: float = 10.0
    y_belt_worst_share: float = 0.5
    # Capstan drum / two-stage reducer effective inertia, efficiency, and media flags
    xy_j_rot_eff_kg_m2: float | None = None
    x_j_rot_eff_kg_m2: float | None = None
    y_j_rot_eff_kg_m2: float | None = None
    drive_efficiency: float = 1.0
    is_capstan_media: bool = False
    x_is_capstan_media: bool = False
    y_is_capstan_media: bool = False

    def _corexy_loop_slack_shares(self, pos_xy_mm: tuple[float, float] | None) -> tuple[float, float]:
        """Fast O(1) position-aware CoreXY (share_A, share_B) via bilinear corner branch interpolation."""
        if self.corexy_corner_branch_m is None or pos_xy_mm is None:
            s = max(float(self.belt_worst_slack_share), 0.5)
            return s, s
        bx_mm = max(self.build_volume_m[0] * 1e3, 1.0)
        by_mm = max(self.build_volume_m[1] * 1e3, 1.0)
        u = min(max(float(pos_xy_mm[0]) / bx_mm, 0.05), 0.95)
        v = min(max(float(pos_xy_mm[1]) / by_mm, 0.05), 0.95)
        tu = (u - 0.05) / 0.90
        tv = (v - 0.05) / 0.90
        c00, c10, c01, c11 = self.corexy_corner_branch_m
        w00 = (1.0 - tu) * (1.0 - tv)
        w10 = tu * (1.0 - tv)
        w01 = (1.0 - tu) * tv
        w11 = tu * tv
        la1 = w00 * c00[0] + w10 * c10[0] + w01 * c01[0] + w11 * c11[0]
        la2 = w00 * c00[1] + w10 * c10[1] + w01 * c01[1] + w11 * c11[1]
        lb1 = w00 * c00[2] + w10 * c10[2] + w01 * c01[2] + w11 * c11[2]
        lb2 = w00 * c00[3] + w10 * c10[3] + w01 * c01[3] + w11 * c11[3]
        # Stiffness share k_short / (k_short + k_long) == L_long / (L_short + L_long);
        # for 4WD AWD include the motor-to-motor return span (L_ret ~= L_1 + L_2).
        share_a = max(la1, la2) / max(la1 + la2, 1e-9)
        share_b = max(lb1, lb2) / max(lb1 + lb2, 1e-9)
        if self.is_awd:
            share_a = 0.5 * (0.5 + share_a)
            share_b = 0.5 * (0.5 + share_b)
        return share_a, share_b

    def evaluate_point(
        self,
        v_mm_s: float,
        accel_mm_s2: float,
        dir_xy: tuple[float, float],
        pos_xy_mm: tuple[float, float] | None = None,
    ) -> PathMotorMarginResult:
        """Evaluate available vs required motor torque/force and belt unloading at ``(v, a, dir_xy)``.

        ``accel_mm_s2`` is signed along ``dir_xy`` (``+a`` during acceleration, ``0`` at cruise,
        ``-a`` during deceleration). ``dir_xy`` is the XY projection ``(dx, dy)`` of the segment
        unit direction vector.
        """
        dx, dy = float(dir_xy[0]), float(dir_xy[1])
        if abs(dx) <= 1e-9 and abs(dy) <= 1e-9:
            return PathMotorMarginResult(
                available_torque_nm=0.0,
                required_torque_nm=0.0,
                torque_margin=math.inf,
                peak_motor_rpm=0.0,
                limiting_motor="none",
                safety_factor=self.safety_factor,
                step_skip=False,
                low_margin=False,
                max_accel_at_speed_mm_s2=math.inf,
            )

        v_m_s = max(float(v_mm_s), 0.0) * 1e-3
        a_m_s2 = float(accel_mm_s2) * 1e-3
        a_eff = a_m_s2 * self.shaper_l1_factor
        sf = self.safety_factor

        if self.architecture == "corexy":
            k_loop = 2.0 if self.is_awd else 1.0
            r_p = max(self.r_p_m, 1e-6)
            j_rot = self.xy_j_rot_eff_kg_m2 if self.xy_j_rot_eff_kg_m2 is not None else self.xy_stepper.rotor_inertia_kg_m2
            eta = max(self.drive_efficiency, 0.5)

            s_a_dir = dx + dy
            s_b_dir = dx - dy
            v_a = v_m_s * s_a_dir
            v_b = v_m_s * s_b_dir
            rpm_a = abs(v_a) * 60.0 / (2.0 * math.pi * r_p)
            rpm_b = abs(v_b) * 60.0 / (2.0 * math.pi * r_p)

            t_avail_a = stepper_available_torque_nm(
                self.xy_stepper, rpm_a, drive_type=self.drive_type, winding_temp_c=self.xy_winding_temp_c
            )
            t_avail_b = stepper_available_torque_nm(
                self.xy_stepper, rpm_b, drive_type=self.drive_type, winding_temp_c=self.xy_winding_temp_c
            )

            sx = 1.0 if dx > 1e-9 else (-1.0 if dx < -1e-9 else 0.0)
            sy = 1.0 if dy > 1e-9 else (-1.0 if dy < -1e-9 else 0.0)
            sa = 1.0 if s_a_dir > 1e-9 else (-1.0 if s_a_dir < -1e-9 else 0.0)
            sb = 1.0 if s_b_dir > 1e-9 else (-1.0 if s_b_dir < -1e-9 else 0.0)

            fx = self.m_x_kg * (a_eff * dx) + sx * self.rail_fric_x_n
            fy = self.m_y_kg * (a_eff * dy) + sy * self.rail_fric_y_n
            fa = 0.5 * (fx + fy) + 0.5 * sa * self.f_belt_drag_n
            fb = 0.5 * (fx - fy) + 0.5 * sb * self.f_belt_drag_n

            t_req_a = abs((fa / (k_loop * eta)) * r_p + j_rot * (a_eff * s_a_dir / r_p))
            t_req_b = abs((fb / (k_loop * eta)) * r_p + j_rot * (a_eff * s_b_dir / r_p))

            margin_a = t_avail_a / t_req_a if t_req_a > 1e-12 else math.inf
            margin_b = t_avail_b / t_req_b if t_req_b > 1e-12 else math.inf

            # Directional safe max accel at this exact speed (positive accel direction)
            c_a = (0.5 * (self.m_x_kg * dx + self.m_y_kg * dy) / (k_loop * eta)) * r_p + j_rot * (s_a_dir / r_p)
            c_b = (0.5 * (self.m_x_kg * dx - self.m_y_kg * dy) / (k_loop * eta)) * r_p + j_rot * (s_b_dir / r_p)
            tf_a = (
                (0.5 * (sx * self.rail_fric_x_n + sy * self.rail_fric_y_n) + 0.5 * sa * self.f_belt_drag_n)
                / (k_loop * eta)
            ) * r_p
            tf_b = (
                (0.5 * (sx * self.rail_fric_x_n - sy * self.rail_fric_y_n) + 0.5 * sb * self.f_belt_drag_n)
                / (k_loop * eta)
            ) * r_p
            a_max_a = (
                max((t_avail_a / sf) - abs(tf_a), 0.0) / abs(c_a)
                if abs(c_a) > 1e-12
                else (0.0 if abs(tf_a) > t_avail_a / sf else math.inf)
            )
            a_max_b = (
                max((t_avail_b / sf) - abs(tf_b), 0.0) / abs(c_b)
                if abs(c_b) > 1e-12
                else (0.0 if abs(tf_b) > t_avail_b / sf else math.inf)
            )
            a_max_mm_s2 = (min(a_max_a, a_max_b) / self.shaper_l1_factor) * 1000.0

            if margin_a <= margin_b:
                t_avail, t_req, margin, rpm_lim, lim_name = t_avail_a, t_req_a, margin_a, rpm_a, "A"
            else:
                t_avail, t_req, margin, rpm_lim, lim_name = t_avail_b, t_req_b, margin_b, rpm_b, "B"

            belt_slack_n: float | None = None
            belt_share = 0.5
            belt_unload = False
            belt_jump = False
            if self.belt_pretension_n is not None:
                share_a, share_b = self._corexy_loop_slack_shares(pos_xy_mm)
                t0 = float(self.belt_pretension_n)
                t_slack_a = t0 - share_a * abs(fa)
                t_slack_b = t0 - share_b * abs(fb)
                if t_slack_a <= t_slack_b:
                    belt_slack_n, belt_share, f_crit = t_slack_a, share_a, abs(fa)
                else:
                    belt_slack_n, belt_share, f_crit = t_slack_b, share_b, abs(fb)
                min_seat = max(self.belt_min_slack_n, BELT_TOOTH_JUMP_SLACK_FRAC * f_crit)
                belt_unload = belt_slack_n <= 0.0
                belt_jump = (
                    False
                    if self.is_capstan_media
                    else ((belt_slack_n < min_seat) or (self.belt_teeth_in_mesh < BELT_MIN_TEETH_IN_MESH))
                )

            return PathMotorMarginResult(
                available_torque_nm=t_avail,
                required_torque_nm=t_req,
                torque_margin=margin,
                peak_motor_rpm=max(rpm_a, rpm_b),
                limiting_motor=lim_name,
                safety_factor=sf,
                step_skip=margin < 1.0,
                low_margin=margin < sf,
                max_accel_at_speed_mm_s2=a_max_mm_s2,
                belt_slack_tension_n=belt_slack_n,
                belt_slack_load_share=belt_share,
                belt_unloading=belt_unload,
                belt_tooth_jump_risk=belt_jump,
            )

        if self.architecture in ("box_cartesian", "cartesian_bedslinger"):
            candidates: list[tuple[float, float, float, float, str, float]] = []
            max_rpm = 0.0
            belt_checks: list[tuple[float, float, bool, bool]] = []
            for (
                axis, d_comp, mass, rail_f, is_lin, stepper, r_p, motors, loops, drag_n,
                w_temp, b_t0, b_min_s, b_z_mesh, b_w_share,
            ) in (
                (
                    "X",
                    dx,
                    self.m_x_kg,
                    self.rail_fric_x_n,
                    self.x_is_linear,
                    self.x_stepper,
                    self.r_px_m,
                    self.x_motors,
                    self.x_loops,
                    self.x_drag_n,
                    self.x_winding_temp_c,
                    self.x_belt_pretension_n,
                    self.x_belt_min_slack_n,
                    self.x_belt_teeth_in_mesh,
                    self.x_belt_worst_share,
                ),
                (
                    "Y",
                    dy,
                    self.m_y_kg,
                    self.rail_fric_y_n,
                    self.y_is_linear,
                    self.y_stepper,
                    self.r_py_m,
                    self.y_motors,
                    self.y_loops,
                    self.y_drag_n,
                    self.y_winding_temp_c,
                    self.y_belt_pretension_n,
                    self.y_belt_min_slack_n,
                    self.y_belt_teeth_in_mesh,
                    self.y_belt_worst_share,
                ),
            ):
                if abs(d_comp) <= 1e-9:
                    continue
                s_c = 1.0 if d_comp > 0.0 else -1.0
                v_ax = abs(v_m_s * d_comp)
                a_ax_eff = a_eff * d_comp
                if is_lin:
                    mover = self.spec.gantry.linear_motor
                    f_req = abs(mass * a_ax_eff + s_c * rail_f) / max(loops, 1)
                    if v_ax * 1000.0 > mover.max_velocity_mm_s + 1e-6:
                        f_avail = 0.0
                    elif abs(a_m_s2) <= 1e-9:
                        f_avail = min(mover.continuous_force_n, mover.peak_force_n)
                    else:
                        f_avail = mover.peak_force_n
                    margin_ax = f_avail / f_req if f_req > 1e-12 else math.inf
                    a_max_ax = (
                        max((loops * mover.peak_force_n / 1.15) - rail_f, 0.0)
                        / max(mass * abs(d_comp), 1e-12)
                        if v_ax * 1000.0 <= mover.max_velocity_mm_s + 1e-6
                        else 0.0
                    )
                    candidates.append(
                        (
                            margin_ax,
                            0.0,
                            0.0,
                            0.0,
                            axis,
                            (a_max_ax / self.shaper_l1_factor) * 1000.0,
                        )
                    )
                else:
                    assert stepper is not None
                    r_p_use = max(r_p, 1e-6)
                    rpm_ax = v_ax * 60.0 / (2.0 * math.pi * r_p_use)
                    max_rpm = max(max_rpm, rpm_ax)
                    t_avail_ax = stepper_available_torque_nm(
                        stepper, rpm_ax, drive_type=self.drive_type, winding_temp_c=w_temp
                    )
                    j_ax = (
                        (self.x_j_rot_eff_kg_m2 if axis == "X" else self.y_j_rot_eff_kg_m2)
                        or stepper.rotor_inertia_kg_m2
                    )
                    eta_ax = max(self.drive_efficiency, 0.5)
                    m_eff_ax = mass / eta_ax + motors * j_ax / (r_p_use**2)
                    t_req_ax = abs(m_eff_ax * a_ax_eff + s_c * drag_n / eta_ax) * r_p_use / max(motors, 1)
                    margin_ax = t_avail_ax / t_req_ax if t_req_ax > 1e-12 else math.inf
                    a_max_ax = (
                        max(motors * (t_avail_ax / sf) / r_p_use - drag_n / eta_ax, 0.0)
                        / max(m_eff_ax * abs(d_comp), 1e-12)
                    )
                    candidates.append(
                        (
                            margin_ax,
                            t_avail_ax,
                            t_req_ax,
                            rpm_ax,
                            axis,
                            (a_max_ax / self.shaper_l1_factor) * 1000.0,
                        )
                    )
                    if b_t0 is not None:
                        f_loop_ax = abs(mass * a_ax_eff + s_c * drag_n) / max(loops, 1)
                        if pos_xy_mm is not None:
                            box = self.architecture == "box_cartesian"
                            dim_mm = max(
                                (self.build_volume_m[0] if axis == "X" else self.build_volume_m[1]) * 1e3,
                                1.0,
                            )
                            frac = min(max(float(pos_xy_mm[0] if axis == "X" else pos_xy_mm[1]) / dim_mm, 0.05), 0.95)
                            if box and axis == "Y":
                                frac = 1.0 - frac
                            l1 = max(frac, 0.05)
                            l2 = max((1.0 - frac) if (box and self.is_awd) else (2.0 - frac), 0.05)
                            share_ax = max(l1, l2) / (l1 + l2)
                        else:
                            share_ax = max(float(b_w_share), 0.5)
                        t_slack_ax = float(b_t0) - share_ax * f_loop_ax
                        min_seat_ax = max(b_min_s, BELT_TOOTH_JUMP_SLACK_FRAC * f_loop_ax)
                        is_cap_ax = self.x_is_capstan_media if axis == "X" else self.y_is_capstan_media
                        belt_checks.append(
                            (
                                t_slack_ax,
                                share_ax,
                                t_slack_ax <= 0.0,
                                False
                                if is_cap_ax
                                else ((t_slack_ax < min_seat_ax) or (b_z_mesh < BELT_MIN_TEETH_IN_MESH)),
                            )
                        )

            worst = min(candidates, key=lambda c: c[0])
            margin_w, t_avail_w, t_req_w, _rpm_w, lim_w, _a_w = worst
            a_max_all = min(c[5] for c in candidates)
            if belt_checks:
                b_crit = min(belt_checks, key=lambda b: b[0])
                b_slack_n: float | None = b_crit[0]
                b_share_out = b_crit[1]
                b_unload_out = any(b[2] for b in belt_checks)
                b_jump_out = any(b[3] for b in belt_checks)
            else:
                b_slack_n = None
                b_share_out = 0.5
                b_unload_out = False
                b_jump_out = False
            return PathMotorMarginResult(
                available_torque_nm=t_avail_w,
                required_torque_nm=t_req_w,
                torque_margin=margin_w,
                peak_motor_rpm=max_rpm,
                limiting_motor=lim_w,
                safety_factor=sf,
                step_skip=margin_w < 1.0,
                low_margin=margin_w < sf,
                max_accel_at_speed_mm_s2=a_max_all,
                belt_slack_tension_n=b_slack_n,
                belt_slack_load_share=b_share_out,
                belt_unloading=b_unload_out,
                belt_tooth_jump_risk=b_jump_out,
            )

        # Delta architecture: exact position- & direction-dependent Jacobian dynamics
        bx_m, by_m, _ = self.build_volume_m
        if pos_xy_mm is not None:
            cx_m = float(pos_xy_mm[0]) * 1e-3 - 0.5 * bx_m
            cy_m = float(pos_xy_mm[1]) * 1e-3 - 0.5 * by_m
            r_bed_m = 0.5 * min(bx_m, by_m)
            rho = math.hypot(cx_m, cy_m)
            if rho > r_bed_m and rho > 1e-9:
                scale = r_bed_m / rho
                cx_m *= scale
                cy_m *= scale
        else:
            cx_m, cy_m = 0.0, 0.0

        j_mat = _delta_jacobian(self.spec, cx_m, cy_m)
        jt_inv = np.linalg.inv(j_mat.T)
        u_vec = np.array([dx, dy, 0.0], dtype=float)
        g_vec = np.array([0.0, 0.0, 9.80665], dtype=float)
        j_u = j_mat @ u_vec
        r_p = max(self.r_p_m, 1e-6)
        j_rot = self.xy_j_rot_eff_kg_m2 if self.xy_j_rot_eff_kg_m2 is not None else self.xy_stepper.rotor_inertia_kg_m2
        f_g = jt_inv @ (self.m_x_kg * g_vec) + self.delta_carriage_mass_kg * 9.80665
        s_belt = jt_inv @ (self.m_x_kg * u_vec) + self.delta_carriage_mass_kg * j_u
        s_tau = r_p * s_belt + (j_rot / r_p) * j_u
        tau_g = r_p * f_g
        tau_fric = r_p * self.delta_fric_per_carriage_n

        worst_margin = math.inf
        worst_avail = 0.0
        worst_req = 0.0
        worst_tower = "tower_0"
        max_rpm = 0.0
        a_max_min = math.inf
        worst_f_belt_delta = 0.0
        for k in range(3):
            rpm_k = abs(v_m_s * float(j_u[k])) * 60.0 / (2.0 * math.pi * r_p)
            max_rpm = max(max_rpm, rpm_k)
            t_avail_k = stepper_available_torque_nm(
                self.xy_stepper, rpm_k, drive_type=self.drive_type, winding_temp_c=self.xy_winding_temp_c
            )
            f_belt_k = abs(float(f_g[k]) + a_eff * float(s_belt[k])) + self.delta_fric_per_carriage_n
            if f_belt_k > worst_f_belt_delta:
                worst_f_belt_delta = f_belt_k
            t_req_k = abs(float(tau_g[k]) + a_eff * float(s_tau[k])) + tau_fric
            margin_k = t_avail_k / t_req_k if t_req_k > 1e-12 else math.inf
            if margin_k < worst_margin:
                worst_margin = margin_k
                worst_avail = t_avail_k
                worst_req = t_req_k
                worst_tower = f"tower_{k}"
            budget_k = t_avail_k / sf - tau_fric
            slope_k = float(s_tau[k])
            base_k = float(tau_g[k])
            if budget_k <= abs(base_k):
                a_k = 0.0
            elif abs(slope_k) > 1e-12:
                a_k = (budget_k - base_k) / slope_k if slope_k > 0.0 else (-budget_k - base_k) / slope_k
                a_k = max(0.0, a_k)
            else:
                a_k = math.inf
            a_max_min = min(a_max_min, a_k)

        d_slack_n: float | None = None
        d_share = max(float(self.belt_worst_slack_share), 0.5)
        d_unload = False
        d_jump = False
        if self.belt_pretension_n is not None:
            d_slack_n = float(self.belt_pretension_n) - d_share * worst_f_belt_delta
            min_seat_d = max(self.belt_min_slack_n, BELT_TOOTH_JUMP_SLACK_FRAC * worst_f_belt_delta)
            d_unload = d_slack_n <= 0.0
            d_jump = (
                False
                if self.is_capstan_media
                else ((d_slack_n < min_seat_d) or (self.belt_teeth_in_mesh < BELT_MIN_TEETH_IN_MESH))
            )

        return PathMotorMarginResult(
            available_torque_nm=worst_avail,
            required_torque_nm=worst_req,
            torque_margin=worst_margin,
            peak_motor_rpm=max_rpm,
            limiting_motor=worst_tower,
            safety_factor=sf,
            step_skip=worst_margin < 1.0,
            low_margin=worst_margin < sf,
            max_accel_at_speed_mm_s2=(a_max_min / self.shaper_l1_factor) * 1000.0,
            belt_slack_tension_n=d_slack_n,
            belt_slack_load_share=d_share,
            belt_unloading=d_unload,
            belt_tooth_jump_risk=d_jump,
        )

    def _ramp_skip_distance_mm(
        self,
        v_lo_mm_s: float,
        v_hi_mm_s: float,
        accel_signed_mm_s2: float,
        d_ramp_mm: float,
        dir_xy: tuple[float, float],
        pos_xy_mm: tuple[float, float] | None,
    ) -> float:
        """Exact distance along a ramp ``[v_lo, v_hi]`` where ``torque_margin < 1.0``."""
        if d_ramp_mm <= 1e-9 or abs(accel_signed_mm_s2) <= 1e-9:
            return 0.0
        lo_res = self.evaluate_point(v_lo_mm_s, accel_signed_mm_s2, dir_xy, pos_xy_mm)
        if lo_res.step_skip:
            return d_ramp_mm
        lo, hi = v_lo_mm_s, v_hi_mm_s
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            if self.evaluate_point(mid, accel_signed_mm_s2, dir_xy, pos_xy_mm).step_skip:
                hi = mid
            else:
                lo = mid
        v_skip = 0.5 * (lo + hi)
        return min(
            d_ramp_mm,
            max(0.0, (v_hi_mm_s * v_hi_mm_s - v_skip * v_skip) / (2.0 * abs(accel_signed_mm_s2))),
        )

    def evaluate_segment_profile(
        self,
        v_entry_mm_s: float,
        v_peak_mm_s: float,
        v_exit_mm_s: float,
        accel_mm_s2: float,
        dir_xy: tuple[float, float],
        t_acc_s: float,
        t_flat_s: float,
        t_dec_s: float,
        d_acc_mm: float,
        d_flat_mm: float,
        d_dec_mm: float,
        pos_xy_mm: tuple[float, float] | None = None,
    ) -> tuple[PathMotorMarginResult, float]:
        """Evaluate worst motor margin, belt unloading risk, and skipping distance across a segment."""
        results: list[PathMotorMarginResult] = []
        skip_len = 0.0

        if t_acc_s > 1e-12:
            res_acc = self.evaluate_point(v_peak_mm_s, +accel_mm_s2, dir_xy, pos_xy_mm)
            results.append(res_acc)
            if res_acc.step_skip:
                skip_len += self._ramp_skip_distance_mm(
                    v_entry_mm_s, v_peak_mm_s, +accel_mm_s2, d_acc_mm, dir_xy, pos_xy_mm
                )
        if t_flat_s > 1e-12:
            res_flat = self.evaluate_point(v_peak_mm_s, 0.0, dir_xy, pos_xy_mm)
            results.append(res_flat)
            if res_flat.step_skip:
                skip_len += d_flat_mm
        if t_dec_s > 1e-12:
            res_dec = self.evaluate_point(v_peak_mm_s, -accel_mm_s2, dir_xy, pos_xy_mm)
            results.append(res_dec)
            if res_dec.step_skip:
                skip_len += self._ramp_skip_distance_mm(
                    v_exit_mm_s, v_peak_mm_s, -accel_mm_s2, d_dec_mm, dir_xy, pos_xy_mm
                )

        if not results:
            res = self.evaluate_point(v_peak_mm_s, +accel_mm_s2, dir_xy, pos_xy_mm)
            return res, (d_acc_mm + d_flat_mm + d_dec_mm if res.step_skip else 0.0)

        worst = min(results, key=lambda r: r.torque_margin)
        slack_vals = [r for r in results if r.belt_slack_tension_n is not None]
        if slack_vals:
            b_worst = min(slack_vals, key=lambda r: float(r.belt_slack_tension_n))  # type: ignore[arg-type]
            worst = PathMotorMarginResult(
                available_torque_nm=worst.available_torque_nm,
                required_torque_nm=worst.required_torque_nm,
                torque_margin=worst.torque_margin,
                peak_motor_rpm=worst.peak_motor_rpm,
                limiting_motor=worst.limiting_motor,
                safety_factor=worst.safety_factor,
                step_skip=worst.step_skip,
                low_margin=worst.low_margin,
                max_accel_at_speed_mm_s2=worst.max_accel_at_speed_mm_s2,
                belt_slack_tension_n=b_worst.belt_slack_tension_n,
                belt_slack_load_share=b_worst.belt_slack_load_share,
                belt_unloading=any(r.belt_unloading for r in slack_vals),
                belt_tooth_jump_risk=any(r.belt_tooth_jump_risk for r in slack_vals),
            )
        return worst, skip_len


def build_path_drive_model(assembly: AssemblyModel) -> PathDriveModel:
    """Build a reusable ``PathDriveModel`` matching ``analyze_kinematics`` drive physics."""
    from printsim.fea.components import (
        compute_stepper_mount_temp_c,
        idler_shaft_and_bearing_stiffness,
        operating_belt,
    )
    from printsim.fea.klipper_shaper import INVERSE_MODEL_L1_ACCEL_FACTOR
    from printsim.fea.modal_damping import axis_guideway_friction_n

    spec = assembly.spec
    kin = spec.kinematics
    gantry = spec.gantry
    drive_type = kin.drive_type
    sf = 1.15 if drive_type == "foc_servo" else (1.20 if drive_type == "closed_loop_stepper" else 1.35)
    shaper_l1 = INVERSE_MODEL_L1_ACCEL_FACTOR.get(kin.input_shaper.strip().upper(), 1.0)
    is_awd = spec.architecture in ("corexy", "box_cartesian") and gantry.drive_mode == "awd"
    belt = operating_belt(spec)
    f_fric_base = 3.6 if is_awd else 2.5
    f_belt_drag = 0.60 * f_fric_base * max(float(belt.rolling_drag_mult), 0.5)
    rail_fric_x_n = float(axis_guideway_friction_n(assembly, "X")[0])
    rail_fric_y_n = float(axis_guideway_friction_n(assembly, "Y")[0])
    m_x = max(float(assembly.x_moving_mass_kg), 1e-9)
    m_y = max(float(assembly.y_moving_mass_kg), 1e-9)
    bx, by, bz = [v * 1e-3 for v in kin.build_volume_mm]
    t_ch = float(spec.frame.chamber_temp_c)
    motor_mount_temp_c, _ = compute_stepper_mount_temp_c(spec)
    e_bkt_eff = get_material(gantry.bracket_material).effective_modulus_pa(motor_mount_temp_c)

    if spec.architecture in ("box_cartesian", "cartesian_bedslinger"):
        box = spec.architecture == "box_cartesian"
        awd_bc = box and gantry.drive_mode == "awd"
        x_is_lin = gantry.x_drive_kind == "linear_motor"
        y_is_lin = gantry.y_drive_kind == "linear_motor"
        belt_x = operating_belt(spec, axis="X")
        belt_y = operating_belt(spec, axis="Y")
        x_loops = 1
        y_loops = 2 if box else 1
        x_motors = x_loops * (2 if awd_bc else 1)
        y_motors = y_loops * (2 if awd_bc else 1)
        x_drag = rail_fric_x_n + (
            0.0
            if x_is_lin
            else 0.60
            * (3.6 if awd_bc else 2.5)
            * max(float(belt_x.rolling_drag_mult), 0.5)
            * (0.65 if box else 1.0)
        )
        y_drag = rail_fric_y_n + (
            0.0
            if y_is_lin
            else 0.60
            * (3.6 if awd_bc else 2.5)
            * max(float(belt_y.rolling_drag_mult), 0.5)
            * (1.15 if box else 1.4)
        )
        from printsim.fea.capstan import (
            effective_drive_efficiency,
            effective_drive_radius_m,
            effective_motor_inertia_kg_m2,
        )

        x_st = kin.effective_x_stepper
        y_st = kin.effective_y_stepper
        r_px = effective_drive_radius_m(spec, "X")
        r_py = effective_drive_radius_m(spec, "Y")
        j_px = effective_motor_inertia_kg_m2(spec, x_st, "X")
        j_py = effective_motor_inertia_kg_m2(spec, y_st, "Y")
        eta_bc = effective_drive_efficiency(spec, "X")
        a_max_m_s2 = kin.max_accel_mm_s2 * 1e-3 * shaper_l1
        x_tq = (
            ((m_x / eta_bc + x_motors * j_px / max(r_px, 1e-6) ** 2) * a_max_m_s2 + x_drag / eta_bc)
            * r_px
            / max(x_motors, 1)
        )
        y_tq = (
            ((m_y / eta_bc + y_motors * j_py / max(r_py, 1e-6) ** 2) * a_max_m_s2 + y_drag / eta_bc)
            * r_py
            / max(y_motors, 1)
        )
        x_wtemp = None if x_is_lin else _operating_winding_temp_c(x_st, t_ch, drive_type, x_tq)
        y_wtemp = None if y_is_lin else _operating_winding_temp_c(y_st, t_ch, drive_type, y_tq)
        x_idler = idler_shaft_and_bearing_stiffness(belt_x, gantry.double_shear_pulleys, e_bkt_eff)
        y_idler = idler_shaft_and_bearing_stiffness(belt_y, gantry.double_shear_pulleys, e_bkt_eff)
        x_worst_s = 0.5 if x_is_lin else _worst_corner_slack_load_share(assembly, "X", belt_x, 0.5)
        y_worst_s = 0.5 if y_is_lin else _worst_corner_slack_load_share(assembly, "Y", belt_y, 0.5)
        return PathDriveModel(
            spec=spec,
            architecture=spec.architecture,
            drive_type=drive_type,
            safety_factor=sf,
            shaper_l1_factor=shaper_l1,
            is_awd=awd_bc,
            m_x_kg=m_x,
            m_y_kg=m_y,
            rail_fric_x_n=rail_fric_x_n,
            rail_fric_y_n=rail_fric_y_n,
            f_belt_drag_n=f_belt_drag,
            xy_stepper=kin.xy_stepper,
            r_p_m=r_px,
            x_is_linear=x_is_lin,
            y_is_linear=y_is_lin,
            x_stepper=x_st,
            y_stepper=y_st,
            r_px_m=r_px,
            r_py_m=r_py,
            x_motors=x_motors,
            y_motors=y_motors,
            x_loops=x_loops,
            y_loops=y_loops,
            x_drag_n=x_drag,
            y_drag_n=y_drag,
            build_volume_m=(bx, by, bz),
            x_winding_temp_c=x_wtemp,
            y_winding_temp_c=y_wtemp,
            x_belt_pretension_n=None if x_is_lin else float(belt_x.pretension_n),
            x_belt_min_slack_n=float(x_idler["min_slack_tension_n"]),
            x_belt_teeth_in_mesh=float(belt_x.pulley_teeth) * (float(belt_x.wrap_angle_deg) / 360.0),
            x_belt_worst_share=x_worst_s,
            y_belt_pretension_n=None if y_is_lin else float(belt_y.pretension_n),
            y_belt_min_slack_n=float(y_idler["min_slack_tension_n"]),
            y_belt_teeth_in_mesh=float(belt_y.pulley_teeth) * (float(belt_y.wrap_angle_deg) / 360.0),
            y_belt_worst_share=y_worst_s,
            x_j_rot_eff_kg_m2=j_px,
            y_j_rot_eff_kg_m2=j_py,
            drive_efficiency=eta_bc,
            x_is_capstan_media=belt_x.is_capstan_media,
            y_is_capstan_media=belt_y.is_capstan_media,
        )

    from printsim.fea.capstan import (
        effective_drive_efficiency,
        effective_drive_radius_m,
        effective_motor_inertia_kg_m2,
    )

    r_p = effective_drive_radius_m(spec, "X")
    eta_xy = effective_drive_efficiency(spec, "X")
    k_mot = 4.0 if is_awd else (3.0 if spec.architecture == "delta" else 2.0)
    a_max_m_s2 = kin.max_accel_mm_s2 * 1e-3 * shaper_l1
    j_rot = effective_motor_inertia_kg_m2(spec, kin.xy_stepper, "X")
    m_x_mot = m_x / eta_xy + k_mot * j_rot / max(r_p, 1e-6) ** 2
    m_y_mot = m_y / eta_xy + k_mot * j_rot / max(r_p, 1e-6) ** 2
    t_req_est = (
        math.hypot(
            m_x_mot * a_max_m_s2 + (f_belt_drag + rail_fric_x_n) / eta_xy,
            m_y_mot * a_max_m_s2 + (f_belt_drag + rail_fric_y_n) / eta_xy,
        )
        / k_mot
    ) * r_p
    xy_wtemp = _operating_winding_temp_c(kin.xy_stepper, t_ch, drive_type, t_req_est)
    idler_xy = idler_shaft_and_bearing_stiffness(belt, gantry.double_shear_pulleys, e_bkt_eff)
    worst_share_xy = _worst_corner_slack_load_share(assembly, "X", belt, 0.5)
    corners_m: tuple[tuple[float, float, float, float], ...] | None = None
    if spec.architecture == "corexy":
        from printsim.geometry._builder_gantry import build_corexy_belt_routing_graph_3d

        routing_cfg = resolve_belt_routing(spec)
        ov_span_scale = float(routing_cfg["span_factor"]) / max(
            float(routing_cfg["baseline_span_factor"]), 1e-6
        )
        min_span = 0.12 if is_awd else 0.20
        c_list: list[tuple[float, float, float, float]] = []
        for u_c, v_c in ((0.05, 0.05), (0.95, 0.05), (0.05, 0.95), (0.95, 0.95)):
            g = build_corexy_belt_routing_graph_3d(assembly, u_rel=u_c, v_rel=v_c)
            c_list.append(
                (
                    max(g.branches["A1"].total_length_m * ov_span_scale, min_span),
                    max(g.branches["A2"].total_length_m * ov_span_scale, min_span),
                    max(g.branches["B1"].total_length_m * ov_span_scale, min_span),
                    max(g.branches["B2"].total_length_m * ov_span_scale, min_span),
                )
            )
        corners_m = tuple(c_list)

    return PathDriveModel(
        spec=spec,
        architecture=spec.architecture,
        drive_type=drive_type,
        safety_factor=sf,
        shaper_l1_factor=shaper_l1,
        is_awd=is_awd,
        m_x_kg=m_x,
        m_y_kg=m_y,
        rail_fric_x_n=rail_fric_x_n,
        rail_fric_y_n=rail_fric_y_n,
        f_belt_drag_n=f_belt_drag,
        xy_stepper=kin.xy_stepper,
        r_p_m=r_p,
        delta_carriage_mass_kg=(gantry.carriage_mass_g / 3.0) * 1e-3,
        delta_fric_per_carriage_n=(f_belt_drag + rail_fric_x_n) / 3.0,
        build_volume_m=(bx, by, bz),
        xy_winding_temp_c=xy_wtemp,
        belt_pretension_n=float(belt.pretension_n),
        belt_min_slack_n=float(idler_xy["min_slack_tension_n"]),
        belt_teeth_in_mesh=float(belt.pulley_teeth) * (float(belt.wrap_angle_deg) / 360.0),
        belt_worst_slack_share=worst_share_xy,
        corexy_corner_branch_m=corners_m,
        xy_j_rot_eff_kg_m2=j_rot,
        drive_efficiency=eta_xy,
        is_capstan_media=belt.is_capstan_media,
    )

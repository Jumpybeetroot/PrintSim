"""Long-duration high-speed print soak simulator (motor thermal + 48 V regen + 10k-move soak).

Simulates a sustained multi-layer high-speed CoreXY AWD print (>= 10,000 moves with
dense 45° crosshatch & sinusoidal gyroid infill, outer/inner walls, bridges with CPAP
M106 transitions, and high-speed travels) on ``docs/dual_ouroboros_reference_spec.yaml``
(or any PrintSim ``PrinterSpec``) to catch long-duration hardware/software failure modes
before parts arrive:

1. **Motor Winding Thermal Soak (60 min in 60 °C chamber):**
   Coupled 2-node lumped thermal RC network (copper winding node + stator/housing node)
   with temperature-dependent copper phase resistance
   ``R_phase(T_w) = R_25 * (1 + alpha_cu * (T_w - 25))`` (``alpha_cu = +0.393%/K``,
   ``R_25 = 1.2 Ω`` for Isik's Tech Ouroboros ENCSTP) driven by the time-varying
   per-motor FOC ``I_rms(t)`` duty cycle from the actual ``140k X / 80k Y`` print stream.
   Checks peak winding temperature against IEC 60085 Class-B (``130 °C``) and Class-F
   (``155 °C``) insulation limits plus rotor NdFeB magnet demagnetization margin
   (``120 °C``), and contrasts against open-loop constant-current dissipation.

2. **48 V Bus Regenerative Braking Spike Analysis:**
   Computes instantaneous regenerative electrical power and reverse DC-bus current
   ``P_regen(t) = sum_m max(0, |tau_m * omega_m(t)| - I_m^2 * R_phase)`` when all 4 AWD
   motors decelerate simultaneously at ``140k X`` / ``80k Y`` from ``600–800 mm/s``
   (plus worst-case deceleration from the 10k-move print stream), integrates regenerated
   energy ``E_regen``, sweeps bulk capacitance ``2,000–10,000 µF`` for bus voltage rise
   (both linearized ``dV = E_regen / (C_bus * V_bus)`` and exact capacitor energy balance
   ``V_peak = sqrt(V_bus^2 + 2 * E_regen / C_bus)``), and emits a concrete Go/No-Go
   hardware recommendation against ``54 V`` PSU OVP and ``60 V`` TMC4671 abs-max.

3. **10,000-Move Streaming Soak:**
   Streams 10,000+ multi-layer G-code moves through Kalico's real ``feature_accel`` and
   ``cpap_lookahead`` host extras (with an automatic pure-Python fallback when a local
   Kalico checkout is unavailable, and optional real ``klippy.py`` batch-mode replay),
   verifying zero state leaks, bounded heap memory via ``tracemalloc``, strictly monotonic
   CPAP lookahead scheduling (zero ``Timer too close``), and zero ``stepcompress`` or
   feature-transition regressions.

Strict SI units are used internally across all physics equations; all user-facing
fields and report keys carry explicit unit suffixes.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import pathlib
import re
import tracemalloc
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Physical & Hardware Constants (SI / Explicit Units)
# ---------------------------------------------------------------------------

COPPER_TEMPCO_PER_K: float = 0.00393  # Standard annealed copper TCR (+0.393%/K)
COPPER_REF_TEMP_C: float = 25.0

INSULATION_CLASS_LIMITS_C: dict[str, float] = {
    "B": 130.0,
    "F": 155.0,
    "H": 180.0,
}

DEFAULT_MAGNET_DEMAG_LIMIT_C: float = 120.0  # NdFeB-H rotor magnet limit (°C)
DEFAULT_PSU_OVP_V: float = 54.0  # Typical 48 V PSU over-voltage protection (V)
DEFAULT_TMC4671_ABS_MAX_V: float = 60.0  # TMC4671 / 60 V power-stage abs-max (V)

DEFAULT_BULK_CAP_SWEEP_UF: tuple[float, ...] = (
    2000.0,
    3300.0,
    4700.0,
    6800.0,
    10000.0,
)
DEFAULT_REGEN_VEL_SWEEP_MM_S: tuple[float, ...] = (600.0, 700.0, 800.0)

# Reference NEMA 17 48 mm (375 g) 2-node thermal parameters calibrated to
# StepperSpec.thermal_resistance_k_per_w = 4.6 K/W (R_ws + R_sa = 1.4 + 3.2 = 4.6 K/W).
_REF_MOTOR_MASS_G: float = 375.0
_REF_R_TOTAL_K_PER_W: float = 4.6
_REF_R_WS_K_PER_W: float = 1.4
_REF_R_SA_K_PER_W: float = 3.2
_REF_C_WINDING_J_PER_K: float = 0.090 * 385.0  # ~90 g Cu * 385 J/(kg*K) = 34.65 J/K
_REF_C_STATOR_J_PER_K: float = 0.285 * 480.0  # ~285 g steel/Al * 480 J/(kg*K) = 136.80 J/K

# Extrusion volumetric factor: 0.45 mm width * 0.20 mm height / (pi * (1.75/2)^2)
_E_MM_PER_MM_TRAVEL: float = (0.45 * 0.20) / (math.pi * (0.875**2))


# ---------------------------------------------------------------------------
# Configuration & Parameter Dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SoakMotorParams:
    """Electromechanical & 2-node thermal parameters for an XY drive motor."""

    name: str = "Isik's Tech Ouroboros (48mm 1.8° 1000 PPR Encoder)"
    r_phase_25c_ohm: float = 1.2
    copper_tempco_per_k: float = COPPER_TEMPCO_PER_K
    l_phase_mh: float = 1.6
    holding_torque_nm: float = 0.55
    rated_current_rms_a: float = 2.5
    run_current_rms_a: float = 2.5
    rotor_inertia_kg_m2: float = 8.2e-6
    motor_mass_g: float = 375.0
    steps_per_rev: int = 200
    pole_pairs_override: int | None = None
    motor_phases: int = 2
    insulation_class: str = "B"
    supply_voltage_v: float = 48.0
    drive_type: str = "foc_servo"
    motors_per_belt: int = 2  # 2 = AWD (4 XY motors total), 1 = 2WD (2 XY motors total)
    pulley_radius_m: float = 0.040 / (2.0 * math.pi)
    rotation_distance_mm: float = 40.0
    m_x_kg: float = 0.2036
    m_y_kg: float = 0.7124
    rail_friction_n: float = 2.0

    # Lumped 2-node thermal network (winding <-> stator/housing <-> chamber air)
    r_ws_k_per_w: float = _REF_R_WS_K_PER_W
    r_sa_k_per_w: float = _REF_R_SA_K_PER_W
    c_winding_j_per_k: float = _REF_C_WINDING_J_PER_K
    c_stator_j_per_k: float = _REF_C_STATOR_J_PER_K
    rotor_winding_coupling: float = 0.35
    magnet_demag_limit_c: float = DEFAULT_MAGNET_DEMAG_LIMIT_C

    # Laminated stator core loss model: P_core(f_e) = k_h * f_e + k_e * f_e^2
    core_loss_kh_w_per_hz: float = 4.0e-4
    core_loss_ke_w_per_hz2: float = 8.0e-7

    # Small FOC PID/current-ripple quiescent floor during motion (A RMS/phase)
    foc_quiescent_rms_a: float = 0.20

    @property
    def pole_pairs(self) -> float:
        if self.pole_pairs_override is not None:
            return float(self.pole_pairs_override)
        return float(self.steps_per_rev) / 4.0

    @property
    def kt_rms_nm_per_a(self) -> float:
        """Torque constant referenced to per-phase RMS current (N·m / A_rms)."""
        return self.holding_torque_nm / max(self.rated_current_rms_a, 1e-6)

    @property
    def kt_peak_nm_per_a(self) -> float:
        """Torque constant referenced to per-phase peak current (N·m / A_pk)."""
        return self.holding_torque_nm / (math.sqrt(2.0) * max(self.rated_current_rms_a, 1e-6))

    @property
    def i_peak_max_a(self) -> float:
        """Driver peak phase current limit (A_pk)."""
        return math.sqrt(2.0) * self.run_current_rms_a

    @property
    def max_winding_temp_c(self) -> float:
        return INSULATION_CLASS_LIMITS_C.get(self.insulation_class.upper(), 130.0)

    @property
    def total_xy_motors(self) -> int:
        return 2 * max(1, int(self.motors_per_belt))

    @property
    def r_total_k_per_w(self) -> float:
        return self.r_ws_k_per_w + self.r_sa_k_per_w

    def phase_resistance_at_temp_ohm(self, temp_c: float) -> float:
        """Copper winding phase resistance R_phase(T) = R_25 * (1 + alpha_cu * (T - 25))."""
        return self.r_phase_25c_ohm * (
            1.0 + self.copper_tempco_per_k * (float(temp_c) - COPPER_REF_TEMP_C)
        )

    def core_loss_w(self, omega_mech_rad_s: float) -> float:
        """Stator iron/core loss (W) at mechanical angular speed omega (rad/s)."""
        f_elec_hz = self.pole_pairs * abs(float(omega_mech_rad_s)) / (2.0 * math.pi)
        return self.core_loss_kh_w_per_hz * f_elec_hz + self.core_loss_ke_w_per_hz2 * (
            f_elec_hz * f_elec_hz
        )

    @classmethod
    def from_printer_spec(
        cls,
        spec: Any,
        *,
        evaluate_masses: bool = True,
    ) -> "SoakMotorParams":
        """Hydrate motor & moving-mass parameters directly from a PrintSim ``PrinterSpec``."""
        kin = spec.kinematics
        stepper = getattr(kin, "xy_stepper", None)
        belt = spec.gantry.belt
        rot_mm = float(belt.pulley_teeth * belt.pitch_mm)
        r_p = (rot_mm * 1e-3) / (2.0 * math.pi)
        drive_mode = str(spec.gantry.drive_mode).lower()
        motors_per_belt = 2 if drive_mode == "awd" else 1

        m_x_kg = 0.2036
        m_y_kg = 0.7124
        if evaluate_masses:
            try:
                from printsim.engine.evaluator import evaluate_printer

                res = evaluate_printer(spec)
                if res.modal_fea.shaper_x.moving_mass_kg:
                    m_x_kg = float(res.modal_fea.shaper_x.moving_mass_kg)
                if res.modal_fea.shaper_y.moving_mass_kg:
                    m_y_kg = float(res.modal_fea.shaper_y.moving_mass_kg)
            except Exception:
                pass

        if stepper is None:
            return cls(
                name=str(getattr(spec, "name", "PrinterSpec")),
                motors_per_belt=motors_per_belt,
                pulley_radius_m=r_p,
                rotation_distance_mm=rot_mm,
                m_x_kg=m_x_kg,
                m_y_kg=m_y_kg,
                drive_type=str(getattr(kin, "drive_type", "foc_servo")),
            )

        mass_g = float(stepper.motor_mass_g)
        mass_scale = max(0.25, mass_g / _REF_MOTOR_MASS_G)
        r_th_total = float(stepper.thermal_resistance_k_per_w)
        r_scale = max(0.25, r_th_total / _REF_R_TOTAL_K_PER_W)

        return cls(
            name=str(stepper.name),
            r_phase_25c_ohm=float(stepper.phase_resistance_ohm),
            l_phase_mh=float(stepper.inductance_mh),
            holding_torque_nm=float(stepper.holding_torque_nm),
            rated_current_rms_a=float(stepper.rated_current_a),
            run_current_rms_a=float(stepper.run_current_a),
            rotor_inertia_kg_m2=float(stepper.rotor_inertia_kg_m2),
            motor_mass_g=mass_g,
            steps_per_rev=int(stepper.steps_per_rev),
            insulation_class=str(stepper.insulation_class),
            supply_voltage_v=float(stepper.supply_voltage_v),
            drive_type=str(getattr(kin, "drive_type", "foc_servo")),
            motors_per_belt=motors_per_belt,
            pulley_radius_m=r_p,
            rotation_distance_mm=rot_mm,
            m_x_kg=m_x_kg,
            m_y_kg=m_y_kg,
            r_ws_k_per_w=_REF_R_WS_K_PER_W * r_scale,
            r_sa_k_per_w=_REF_R_SA_K_PER_W * r_scale,
            c_winding_j_per_k=_REF_C_WINDING_J_PER_K * mass_scale,
            c_stator_j_per_k=_REF_C_STATOR_J_PER_K * mass_scale,
        )

    @classmethod
    def from_plant_params(cls, params: Any) -> "SoakMotorParams":
        """Hydrate motor parameters from an existing ``PlantParams`` instance."""
        i_rms = float(params.i_peak_max_a) / math.sqrt(2.0)
        t_hold = float(params.kt_peak_nm_per_a) * float(params.i_peak_max_a)
        return cls(
            name=str(params.name),
            r_phase_25c_ohm=float(params.r_phase_ohm),
            l_phase_mh=float(params.l_phase_h) * 1e3,
            holding_torque_nm=t_hold,
            rated_current_rms_a=i_rms,
            run_current_rms_a=i_rms,
            rotor_inertia_kg_m2=float(params.rotor_inertia_kg_m2),
            supply_voltage_v=float(params.v_bus_usable_v) / 0.92,
            motors_per_belt=int(params.motors_per_belt),
            pulley_radius_m=float(params.pulley_radius_m),
            rotation_distance_mm=float(params.rotation_distance_mm),
            m_x_kg=float(params.m_x_kg),
            m_y_kg=float(params.m_y_kg),
            rail_friction_n=float(params.rail_friction_n),
        )


@dataclasses.dataclass
class PrintSoakConfig:
    """Configuration for the long-duration print soak suite."""

    # Thermal soak parameters
    chamber_temp_c: float = 60.0
    initial_motor_temp_c: float = 60.0
    soak_duration_min: float = 60.0
    thermal_dt_s: float = 1.0

    # Motion limits for Dual-Ouroboros high-speed profile
    max_x_accel_mm_s2: float = 140_000.0
    max_y_accel_mm_s2: float = 80_000.0
    max_velocity_mm_s: float = 800.0
    square_corner_velocity_mm_s: float = 5.0

    # Multi-layer G-code generator (>= 10,000 moves)
    min_moves: int = 10_500
    part_size_mm: float = 80.0
    bed_center_mm: tuple[float, float] = (150.0, 150.0)
    infill_spacing_mm: float = 2.0
    gyroid_wavelength_mm: float = 10.0
    gyroid_segment_mm: float = 1.6
    layer_height_mm: float = 0.20

    # 48 V bus regenerative braking sweep parameters
    bulk_capacitance_sweep_uf: tuple[float, ...] = DEFAULT_BULK_CAP_SWEEP_UF
    nominal_bulk_capacitance_uf: float = 4700.0
    regen_velocity_sweep_mm_s: tuple[float, ...] = DEFAULT_REGEN_VEL_SWEEP_MM_S
    psu_ovp_v: float = DEFAULT_PSU_OVP_V
    tmc4671_abs_max_v: float = DEFAULT_TMC4671_ABS_MAX_V
    psu_voltage_tolerance_v: float = 0.5
    bus_quiescent_load_w: float = 0.0
    inverter_regen_efficiency: float = 1.0

    # Streaming soak / optional klippy.py batch parameters
    max_streaming_memory_growth_kb: float = 2048.0
    klippy_batch_timeout_s: float = 60.0
    klippy_batch_max_moves: int | None = 2000


# ---------------------------------------------------------------------------
# 1. Multi-Layer High-Speed G-Code Generator & 2D Lookahead Planner
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SoakMove:
    """Single 2D XY move in the sustained multi-layer print soak."""

    x0_mm: float
    y0_mm: float
    x1_mm: float
    y1_mm: float
    feed_mm_s: float
    feature: str
    is_travel: bool
    length_mm: float = 0.0
    ux: float = 0.0
    uy: float = 0.0
    accel_mm_s2: float = 0.0
    scv_mm_s: float = 5.0
    v_start_mm_s: float = 0.0
    v_peak_mm_s: float = 0.0
    v_end_mm_s: float = 0.0
    t_acc_s: float = 0.0
    t_cruise_s: float = 0.0
    t_dec_s: float = 0.0
    t_start_s: float = 0.0
    t_end_s: float = 0.0


@dataclasses.dataclass
class SoakGCodeProgram:
    """Generated >= 10,000-move multi-layer G-code program & planned kinematics."""

    gcode_text: str
    moves: list[SoakMove]
    move_count: int
    layer_count: int
    feature_move_counts: dict[str, int]
    m106_events: int
    total_print_time_s: float
    total_distance_mm: float
    accel_time_fraction: float


def _feature_motion_caps(
    feature: str,
    cfg: PrintSoakConfig,
) -> tuple[float, float, float, float]:
    """Return (max_x_accel, max_y_accel, max_vel, scv) in mm/s^2 & mm/s."""
    ax = float(cfg.max_x_accel_mm_s2)
    ay = float(cfg.max_y_accel_mm_s2)
    vmax = float(cfg.max_velocity_mm_s)
    scv_base = float(cfg.square_corner_velocity_mm_s)
    table: dict[str, tuple[float, float, float, float]] = {
        "outer_wall": (min(90_000.0, ax), min(35_000.0, ay), min(300.0, vmax), scv_base),
        "inner_wall": (min(110_000.0, ax), min(50_000.0, ay), min(400.0, vmax), max(scv_base, 6.0)),
        "sparse_infill": (ax, ay, min(600.0, vmax), max(scv_base, 8.0)),
        "bridge": (min(90_000.0, ax), min(40_000.0, ay), min(250.0, vmax), scv_base),
        "travel": (ax, ay, vmax, max(scv_base, 10.0)),
    }
    return table.get(feature, (min(100_000.0, ax), min(45_000.0, ay), min(350.0, vmax), scv_base))


def _plan_soak_moves(moves: list[SoakMove], cfg: PrintSoakConfig) -> tuple[float, float, float]:
    """Run O(N) CoreXY directional acceleration + Klipper SCV junction lookahead."""
    n = len(moves)
    if n == 0:
        return 0.0, 0.0, 0.0

    total_dist_mm = 0.0
    v_nom = np.empty(n, dtype=np.float64)
    a_lim = np.empty(n, dtype=np.float64)
    lengths = np.empty(n, dtype=np.float64)
    scv_arr = np.empty(n, dtype=np.float64)
    ux_arr = np.empty(n, dtype=np.float64)
    uy_arr = np.empty(n, dtype=np.float64)

    for i, mv in enumerate(moves):
        dx = mv.x1_mm - mv.x0_mm
        dy = mv.y1_mm - mv.y0_mm
        dist = math.hypot(dx, dy)
        mv.length_mm = dist
        total_dist_mm += dist
        lengths[i] = dist
        if dist > 1e-9:
            ux = dx / dist
            uy = dy / dist
        else:
            ux = 1.0
            uy = 0.0
        mv.ux = ux
        mv.uy = uy
        ux_arr[i] = ux
        uy_arr[i] = uy

        ax_cap, ay_cap, v_cap, scv = _feature_motion_caps(mv.feature, cfg)
        # Exact Kalico limited_corexy directional ellipse acceleration limit
        denom = math.hypot(ux / max(ax_cap, 1.0), uy / max(ay_cap, 1.0))
        acc = 1.0 / max(denom, 1e-12)
        mv.accel_mm_s2 = acc
        mv.scv_mm_s = scv
        v_nom[i] = min(mv.feed_mm_s, v_cap)
        a_lim[i] = acc
        scv_arr[i] = scv

    # Junction speed limits (Klipper square_corner_velocity formula)
    v_junc = np.zeros(n + 1, dtype=np.float64)
    for i in range(1, n):
        # Stop at feature/travel transitions where cooling or accel regime changes sharply
        if moves[i].is_travel != moves[i - 1].is_travel:
            v_junc[i] = 0.0
            continue
        cos_theta = -(ux_arr[i - 1] * ux_arr[i] + uy_arr[i - 1] * uy_arr[i])
        cos_theta = max(-1.0, min(1.0, cos_theta))
        sin_half = math.sqrt(max(0.0, 0.5 * (1.0 - cos_theta)))
        if sin_half <= 1e-6:
            v_corner = min(v_nom[i - 1], v_nom[i])
        elif sin_half >= 0.999999:
            v_corner = 0.0
        else:
            scv_eff = min(scv_arr[i - 1], scv_arr[i])
            # Klipper junction speed: v^2 = scv^2 * (sqrt(2) - 1) * sin(theta/2) / (1 - sin(theta/2))
            # (with standard Klipper factor ~1.0 at 90 deg: sin(45)/(1-sin(45)) * (sqrt(2)-1) = 1.0)
            ratio = (math.sqrt(2.0) - 1.0) * sin_half / max(1.0 - sin_half, 1e-9)
            v_corner = min(v_nom[i - 1], v_nom[i], scv_eff * math.sqrt(max(ratio, 0.0)))
        v_junc[i] = v_corner

    # Backward pass: ensure we can decelerate into every subsequent junction
    for i in range(n - 1, -1, -1):
        v_max_start = math.sqrt(v_junc[i + 1] * v_junc[i + 1] + 2.0 * a_lim[i] * lengths[i])
        if v_junc[i] > v_max_start:
            v_junc[i] = v_max_start

    # Forward pass: ensure we can accelerate out of every prior junction
    for i in range(n):
        v_max_end = math.sqrt(v_junc[i] * v_junc[i] + 2.0 * a_lim[i] * lengths[i])
        if v_junc[i + 1] > v_max_end:
            v_junc[i + 1] = v_max_end

    # Exact trapezoid timing for every move
    t_cursor = 0.0
    t_accel_decel = 0.0
    for i, mv in enumerate(moves):
        vs = float(v_junc[i])
        ve = float(v_junc[i + 1])
        vn = float(v_nom[i])
        acc = float(a_lim[i])
        dist = float(lengths[i])

        mv.v_start_mm_s = vs
        mv.v_end_mm_s = ve
        if dist <= 1e-9:
            mv.v_peak_mm_s = vs
            mv.t_acc_s = mv.t_cruise_s = mv.t_dec_s = 0.0
            mv.t_start_s = mv.t_end_s = t_cursor
            continue

        # Peak velocity reachable in triangular profile:
        v_tri_sq = 0.5 * (vs * vs + ve * ve) + acc * dist
        v_tri = math.sqrt(max(v_tri_sq, vs * vs, ve * ve))
        if v_tri <= vn:
            vp = v_tri
            t_acc = max(0.0, (vp - vs) / acc)
            t_dec = max(0.0, (vp - ve) / acc)
            t_cruise = 0.0
        else:
            vp = vn
            t_acc = max(0.0, (vp - vs) / acc)
            t_dec = max(0.0, (vp - ve) / acc)
            d_acc = 0.5 * (vs + vp) * t_acc
            d_dec = 0.5 * (vp + ve) * t_dec
            d_cruise = max(0.0, dist - d_acc - d_dec)
            t_cruise = d_cruise / max(vp, 1e-6)

        mv.v_peak_mm_s = vp
        mv.t_acc_s = t_acc
        mv.t_cruise_s = t_cruise
        mv.t_dec_s = t_dec
        mv.t_start_s = t_cursor
        t_cursor += t_acc + t_cruise + t_dec
        mv.t_end_s = t_cursor
        t_accel_decel += t_acc + t_dec

    accel_frac = t_accel_decel / max(t_cursor, 1e-9)
    return t_cursor, total_dist_mm, accel_frac


def generate_soak_gcode(config: PrintSoakConfig | None = None) -> SoakGCodeProgram:
    """Generate a deterministic multi-layer >= 10,000-move high-speed soak G-code program.

    Each layer combines:
      - ``outer_wall`` (300 mm/s, 90k X / 35k Y)
      - ``inner_wall`` (400 mm/s, 110k X / 50k Y)
      - Alternating dense 45°/-45° crosshatch infill & sinusoidal gyroid infill
        (500–600 mm/s, 140k X / 80k Y)
      - Periodic ``bridge`` spans with CPAP ``M106 S255`` / ``M106 S77`` transitions
      - High-speed ``travel`` moves (800 mm/s, 140k X / 80k Y)
    """
    cfg = config or PrintSoakConfig()
    cx, cy = float(cfg.bed_center_mm[0]), float(cfg.bed_center_mm[1])
    half = 0.5 * float(cfg.part_size_mm)
    x0, x1 = cx - half, cx + half
    y0, y1 = cy - half, cy + half

    lines: list[str] = [
        "; PrintSim SIL Long-Duration Multi-Layer High-Speed Print Soak",
        "G28",
        "G90",
        "M83",
    ]
    moves: list[SoakMove] = []
    feature_counts: dict[str, int] = {}
    m106_events = 0

    cur_x, cur_y = x0, y0
    cur_feature = "default"

    def set_feature(feat: str, *, allow_duplicate: bool = False) -> None:
        nonlocal cur_feature
        if feat != cur_feature or allow_duplicate:
            lines.append(f"SET_PRINT_FEATURE FEATURE={feat}")
            cur_feature = feat

    def emit_move(nx: float, ny: float, feed_mm_s: float, *, is_travel: bool) -> None:
        nonlocal cur_x, cur_y
        dist = math.hypot(nx - cur_x, ny - cur_y)
        if dist < 1e-4:
            return
        f_mm_min = feed_mm_s * 60.0
        if is_travel:
            lines.append(f"G0 X{nx:.3f} Y{ny:.3f} F{f_mm_min:.0f}")
        else:
            de = dist * _E_MM_PER_MM_TRAVEL
            lines.append(f"G1 X{nx:.3f} Y{ny:.3f} E{de:.4f} F{f_mm_min:.0f}")
        moves.append(
            SoakMove(
                x0_mm=cur_x,
                y0_mm=cur_y,
                x1_mm=nx,
                y1_mm=ny,
                feed_mm_s=feed_mm_s,
                feature=cur_feature,
                is_travel=is_travel,
            )
        )
        feature_counts[cur_feature] = feature_counts.get(cur_feature, 0) + 1
        cur_x, cur_y = nx, ny

    def emit_fan(pwm_0_255: int) -> None:
        nonlocal m106_events
        if pwm_0_255 <= 0:
            lines.append("M107")
        else:
            lines.append(f"M106 S{int(pwm_0_255)}")
        m106_events += 1

    # Start corner move from G28 home (0, 0)
    cur_x, cur_y = 0.0, 0.0
    set_feature("travel")
    lines.append(f"G1 Z{cfg.layer_height_mm:.3f} F1800")
    emit_move(x0, y0, cfg.max_velocity_mm_s, is_travel=True)
    emit_fan(77)  # 30% baseline CPAP airflow

    layer = 0
    infill_margin = 1.8
    ix0, ix1 = x0 + infill_margin, x1 - infill_margin
    iy0, iy1 = y0 + infill_margin, y1 - infill_margin
    infill_w = ix1 - ix0
    infill_h = iy1 - iy0
    step = max(0.8, float(cfg.infill_spacing_mm))
    gyr_lam = max(4.0, float(cfg.gyroid_wavelength_mm))
    gyr_seg = max(0.8, float(cfg.gyroid_segment_mm))
    gyr_amp = min(0.45 * step, 1.2)

    while len(moves) < cfg.min_moves:
        z_mm = (layer + 1) * cfg.layer_height_mm
        if layer > 0:
            lines.append(f";LAYER:{layer}")
            lines.append(f"G1 Z{z_mm:.3f} F1800")

        # 1. High-speed travel to outer wall corner (exercises 800 mm/s @ 140k X / 80k Y)
        set_feature("travel")
        emit_move(x0, y0, cfg.max_velocity_mm_s, is_travel=True)

        # 2. Outer wall (perimeter square)
        set_feature("outer_wall")
        emit_move(x1, y0, 300.0, is_travel=False)
        emit_move(x1, y1, 300.0, is_travel=False)
        emit_move(x0, y1, 300.0, is_travel=False)
        emit_move(x0, y0, 300.0, is_travel=False)

        # 3. Inner wall (inset loop)
        set_feature("inner_wall")
        inset = 0.9
        emit_move(x0 + inset, y0 + inset, 400.0, is_travel=False)
        emit_move(x1 - inset, y0 + inset, 400.0, is_travel=False)
        emit_move(x1 - inset, y1 - inset, 400.0, is_travel=False)
        emit_move(x0 + inset, y1 - inset, 400.0, is_travel=False)
        emit_move(x0 + inset, y0 + inset, 400.0, is_travel=False)

        # 4. Dense Infill: alternate 45°/-45° crosshatch (even layers) & gyroid (odd layers)
        set_feature("sparse_infill")
        # Intentional duplicate tag once per layer to verify feature_accel suppression
        set_feature("sparse_infill", allow_duplicate=True)

        if layer % 2 == 0:
            # Dense 45° / -45° rectilinear crosshatch
            diag_sign = 1 if (layer // 2) % 2 == 0 else -1
            diag_step = step * math.sqrt(2.0)
            c_min = -infill_h + diag_step * 0.5
            c_max = infill_w - diag_step * 0.5
            c_val = c_min
            flip = False
            while c_val <= c_max:
                # Line y - iy0 = (x - ix0) - c_val  (or mirrored for -45 deg)
                s_lo = max(0.0, c_val)
                s_hi = min(infill_w, infill_h + c_val)
                if s_hi - s_lo > 1.0:
                    xa = ix0 + s_lo
                    xb = ix0 + s_hi
                    if diag_sign > 0:
                        ya = iy0 + (s_lo - c_val)
                        yb = iy0 + (s_hi - c_val)
                    else:
                        ya = iy1 - (s_lo - c_val)
                        yb = iy1 - (s_hi - c_val)
                    if flip:
                        xa, xb = xb, xa
                        ya, yb = yb, ya
                    emit_move(xa, ya, 600.0, is_travel=False)
                    emit_move(xb, yb, 600.0, is_travel=False)
                    flip = not flip
                c_val += diag_step
        else:
            # Dense sinusoidal Gyroid infill (high-frequency XY direction reversals)
            n_lines = max(4, int(infill_h / (step * 1.5)))
            n_segs = max(8, int(infill_w / gyr_seg))
            phase_z = (layer * 0.55) % (2.0 * math.pi)
            for li in range(n_lines):
                y_base = iy0 + (li + 0.5) * (infill_h / n_lines)
                forward = (li % 2) == 0
                phase_y = (li * math.pi) + phase_z
                for si in range(n_segs + 1):
                    frac = (si / n_segs) if forward else (1.0 - si / n_segs)
                    px = ix0 + frac * infill_w
                    py = y_base + gyr_amp * math.sin(2.0 * math.pi * (px - ix0) / gyr_lam + phase_y)
                    py = max(iy0, min(iy1, py))
                    emit_move(px, py, 500.0, is_travel=False)

        # 5. Periodic Bridge feature with CPAP lookahead M106 S255 / S77 cycle
        if layer % 3 == 0:
            set_feature("travel")
            bx0 = cx - 0.30 * cfg.part_size_mm
            bx1 = cx + 0.30 * cfg.part_size_mm
            by0 = cy - 0.15 * cfg.part_size_mm
            emit_move(bx0, by0, cfg.max_velocity_mm_s, is_travel=True)
            set_feature("bridge")
            emit_fan(255)  # Full CPAP spin-up for bridge
            for bi in range(6):
                by = by0 + bi * 1.6
                if bi % 2 == 0:
                    emit_move(bx1, by, 250.0, is_travel=False)
                else:
                    emit_move(bx0, by, 250.0, is_travel=False)
            emit_fan(77)  # Spin-down back to 30%

        # 6. High-speed axis-aligned & diagonal travel to opposite corner
        set_feature("travel")
        if layer % 2 == 0:
            emit_move(x1, y1, cfg.max_velocity_mm_s, is_travel=True)
            emit_move(x0, y1, cfg.max_velocity_mm_s, is_travel=True)
        else:
            emit_move(x1, y0, cfg.max_velocity_mm_s, is_travel=True)
            emit_move(x1, y1, cfg.max_velocity_mm_s, is_travel=True)

        layer += 1

    emit_fan(0)
    lines.append("M400")

    total_time_s, total_dist_mm, accel_frac = _plan_soak_moves(moves, cfg)
    return SoakGCodeProgram(
        gcode_text="\n".join(lines) + "\n",
        moves=moves,
        move_count=len(moves),
        layer_count=layer,
        feature_move_counts=feature_counts,
        m106_events=m106_events,
        total_print_time_s=total_time_s,
        total_distance_mm=total_dist_mm,
        accel_time_fraction=accel_frac,
    )


# ---------------------------------------------------------------------------
# 2. Motor Duty-Cycle Extraction & Lumped 2-Node Thermal Soak (60 min @ 60 °C)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class MotorDutyCycleTelemetry:
    """Per-motor RMS current, torque, and core-loss duty cycle extracted from moves."""

    i_rms_belt_a_a: float
    i_rms_belt_b_a: float
    i_rms_worst_motor_a: float
    mean_core_loss_w_per_motor: float
    peak_torque_nm_per_motor: float
    peak_i_pk_a_per_motor: float
    peak_regen_power_w_in_gcode: float
    peak_regen_energy_j_in_gcode: float
    worst_gcode_decel_desc: str
    t_thermal_s: np.ndarray
    i_rms_profile_a: np.ndarray
    core_loss_profile_w: np.ndarray


@dataclasses.dataclass
class MotorThermalSoakResult:
    """60-minute 2-node motor winding + stator/housing thermal soak telemetry."""

    motor_name: str
    chamber_temp_c: float
    initial_motor_temp_c: float
    soak_duration_min: float
    insulation_class: str
    r_phase_25c_ohm: float
    copper_tempco_per_k: float
    r_ws_k_per_w: float
    r_sa_k_per_w: float
    c_winding_j_per_k: float
    c_stator_j_per_k: float

    # Time-domain trajectories
    t_min: np.ndarray
    t_winding_c: np.ndarray
    t_stator_c: np.ndarray
    t_rotor_c: np.ndarray
    r_phase_ohm: np.ndarray
    p_copper_w_per_motor: np.ndarray

    # Duty cycle & scalar summaries
    i_rms_belt_a_a: float
    i_rms_belt_b_a: float
    i_rms_effective_a: float
    mean_core_loss_w_per_motor: float
    mean_copper_loss_w_per_motor: float
    peak_copper_loss_w_per_motor: float
    peak_winding_temp_c: float
    final_winding_temp_c: float
    peak_stator_temp_c: float
    final_stator_temp_c: float
    peak_rotor_temp_c: float
    peak_r_phase_ohm: float
    r_phase_increase_pct: float

    # Thermal & demagnetization margins
    margin_class_b_c: float
    margin_class_f_c: float
    margin_motor_class_c: float
    magnet_demag_limit_c: float
    demag_margin_c: float
    open_loop_steady_winding_temp_c: float
    open_loop_thermal_runaway: bool

    thermal_runaway: bool
    passes_class_b: bool
    passes_class_f: bool
    passes_demag: bool
    passed: bool
    verdict: str
    summary: str

    def summary_dict(self) -> dict[str, Any]:
        return {
            "motor_name": self.motor_name,
            "chamber_temp_c": round(self.chamber_temp_c, 2),
            "soak_duration_min": round(self.soak_duration_min, 2),
            "insulation_class": self.insulation_class,
            "r_phase_25c_ohm": round(self.r_phase_25c_ohm, 4),
            "copper_tempco_per_k": self.copper_tempco_per_k,
            "i_rms_belt_a_a": round(self.i_rms_belt_a_a, 4),
            "i_rms_belt_b_a": round(self.i_rms_belt_b_a, 4),
            "i_rms_effective_a": round(self.i_rms_effective_a, 4),
            "mean_copper_loss_w_per_motor": round(self.mean_copper_loss_w_per_motor, 3),
            "peak_copper_loss_w_per_motor": round(self.peak_copper_loss_w_per_motor, 3),
            "mean_core_loss_w_per_motor": round(self.mean_core_loss_w_per_motor, 3),
            "peak_winding_temp_c": round(self.peak_winding_temp_c, 2),
            "final_winding_temp_c": round(self.final_winding_temp_c, 2),
            "peak_stator_temp_c": round(self.peak_stator_temp_c, 2),
            "final_stator_temp_c": round(self.final_stator_temp_c, 2),
            "peak_rotor_temp_c": round(self.peak_rotor_temp_c, 2),
            "peak_r_phase_ohm": round(self.peak_r_phase_ohm, 4),
            "r_phase_increase_pct": round(self.r_phase_increase_pct, 2),
            "margin_class_b_c": round(self.margin_class_b_c, 2),
            "margin_class_f_c": round(self.margin_class_f_c, 2),
            "margin_motor_class_c": round(self.margin_motor_class_c, 2),
            "magnet_demag_limit_c": round(self.magnet_demag_limit_c, 2),
            "demag_margin_c": round(self.demag_margin_c, 2),
            "open_loop_steady_winding_temp_c": (
                round(self.open_loop_steady_winding_temp_c, 2)
                if math.isfinite(self.open_loop_steady_winding_temp_c)
                else None
            ),
            "open_loop_thermal_runaway": self.open_loop_thermal_runaway,
            "thermal_runaway": self.thermal_runaway,
            "passes_class_b": self.passes_class_b,
            "passes_class_f": self.passes_class_f,
            "passes_demag": self.passes_demag,
            "passed": self.passed,
            "verdict": self.verdict,
            "summary": self.summary,
        }


def steady_state_winding_temp_c(
    motor: SoakMotorParams,
    i_rms_a: float,
    chamber_temp_c: float,
    *,
    core_loss_w: float = 0.0,
) -> tuple[float, float, bool]:
    """Closed-form steady-state ``(T_winding_c, T_stator_c, thermal_runaway)`` of the 2-node model.

    Solves at equilibrium (dT_w/dt = dT_s/dt = 0):
        T_s = T_ch + R_sa * (P_cu(T_w) + P_core)
        T_w = T_s + R_ws * P_cu(T_w)
            = T_ch + R_sa * P_core + (R_ws + R_sa) * P_25 * (1 + alpha_cu * (T_w - 25))
    """
    p_25 = 2.0 * (max(float(i_rms_a), 0.0) ** 2) * motor.r_phase_25c_ohm
    r_tot = motor.r_total_k_per_w
    alpha = motor.copper_tempco_per_k
    denom = 1.0 - r_tot * p_25 * alpha
    if denom <= 1e-6:
        return math.inf, math.inf, True
    t_w = (
        float(chamber_temp_c)
        + motor.r_sa_k_per_w * float(core_loss_w)
        + r_tot * p_25 * (1.0 - COPPER_REF_TEMP_C * alpha)
    ) / denom
    p_cu_ss = 2.0 * (max(float(i_rms_a), 0.0) ** 2) * motor.phase_resistance_at_temp_ohm(t_w)
    t_s = float(chamber_temp_c) + motor.r_sa_k_per_w * (p_cu_ss + float(core_loss_w))
    return t_w, t_s, False


def _motor_torques_for_segment(
    motor: SoakMotorParams,
    ux: float,
    uy: float,
    a_signed_m_s2: float,
    v_mag_m_s: float,
) -> tuple[float, float]:
    """Return signed per-motor electromagnetic torque (tau_a_nm, tau_b_nm) in CoreXY AWD."""
    ax = a_signed_m_s2 * ux
    ay = a_signed_m_s2 * uy
    # Coulomb rail friction opposes velocity direction (ux, uy) whenever moving
    fric_scale = 1.0 if v_mag_m_s > 1e-4 else 0.0
    fx = motor.m_x_kg * ax + fric_scale * motor.rail_friction_n * ux
    fy = motor.m_y_kg * ay + fric_scale * motor.rail_friction_n * uy

    f_belt_a = 0.5 * (fx + fy)
    f_belt_b = 0.5 * (fx - fy)

    a_belt_a = ax + ay
    a_belt_b = ax - ay

    r_p = motor.pulley_radius_m
    mpb = float(max(1, motor.motors_per_belt))
    tau_a = (f_belt_a / mpb) * r_p + motor.rotor_inertia_kg_m2 * (a_belt_a / r_p)
    tau_b = (f_belt_b / mpb) * r_p + motor.rotor_inertia_kg_m2 * (a_belt_b / r_p)
    return tau_a, tau_b


def extract_motor_duty_cycle(
    program: SoakGCodeProgram,
    motor: SoakMotorParams,
    config: PrintSoakConfig,
) -> MotorDutyCycleTelemetry:
    """Compute time-varying per-motor FOC ``I_rms(t)`` and core loss across the 10k+ moves."""
    duration_s = max(1.0, float(config.soak_duration_min) * 60.0)
    dt_s = max(0.05, float(config.thermal_dt_s))
    n_steps = int(round(duration_s / dt_s)) + 1
    t_thermal_s = np.arange(n_steps, dtype=np.float64) * dt_s

    if not program.moves or program.total_print_time_s <= 0.0:
        i_floor = (
            motor.run_current_rms_a
            if motor.drive_type != "foc_servo"
            else motor.foc_quiescent_rms_a
        )
        return MotorDutyCycleTelemetry(
            i_rms_belt_a_a=i_floor,
            i_rms_belt_b_a=i_floor,
            i_rms_worst_motor_a=i_floor,
            mean_core_loss_w_per_motor=0.0,
            peak_torque_nm_per_motor=0.0,
            peak_i_pk_a_per_motor=i_floor * math.sqrt(2.0),
            peak_regen_power_w_in_gcode=0.0,
            peak_regen_energy_j_in_gcode=0.0,
            worst_gcode_decel_desc="none",
            t_thermal_s=t_thermal_s,
            i_rms_profile_a=np.full(n_steps, i_floor, dtype=np.float64),
            core_loss_profile_w=np.zeros(n_steps, dtype=np.float64),
        )

    cycle_s = program.total_print_time_s
    # Bin the print cycle at ~1 s resolution (at least 1 bin) so bursts of infill vs walls
    # modulate the fast copper-winding thermal node during the 60-minute soak.
    n_cycle_bins = max(1, int(math.ceil(cycle_s / dt_s)))
    bin_dt_s = cycle_s / n_cycle_bins
    bin_i2_a = np.zeros(n_cycle_bins, dtype=np.float64)
    bin_i2_b = np.zeros(n_cycle_bins, dtype=np.float64)
    bin_pcore = np.zeros(n_cycle_bins, dtype=np.float64)
    bin_time = np.zeros(n_cycle_bins, dtype=np.float64)

    total_i2_a = 0.0
    total_i2_b = 0.0
    total_pcore = 0.0
    total_time = 0.0
    peak_torque_nm = 0.0
    peak_i_pk_a = 0.0
    peak_regen_w = 0.0
    peak_regen_j = 0.0
    worst_decel_desc = "none"

    is_foc = str(motor.drive_type).lower() == "foc_servo"
    kt_rms = motor.kt_rms_nm_per_a
    kt_pk = motor.kt_peak_nm_per_a
    i_run = motor.run_current_rms_a
    i_pk_max = motor.i_peak_max_a
    i_q_floor = motor.foc_quiescent_rms_a
    r_p = motor.pulley_radius_m
    mpb = float(max(1, motor.motors_per_belt))

    def accumulate_seg(
        t_mid: float,
        dur_s: float,
        ux: float,
        uy: float,
        a_m_s2: float,
        v_mean_m_s: float,
    ) -> tuple[float, float]:
        nonlocal total_i2_a, total_i2_b, total_pcore, total_time, peak_torque_nm, peak_i_pk_a
        if dur_s <= 0.0:
            return 0.0, 0.0
        tau_a, tau_b = _motor_torques_for_segment(motor, ux, uy, a_m_s2, v_mean_m_s)
        abs_ta = abs(tau_a)
        abs_tb = abs(tau_b)
        if abs_ta > peak_torque_nm:
            peak_torque_nm = abs_ta
        if abs_tb > peak_torque_nm:
            peak_torque_nm = abs_tb

        if is_foc:
            ia_rms = min(i_run, math.hypot(abs_ta / kt_rms, i_q_floor))
            ib_rms = min(i_run, math.hypot(abs_tb / kt_rms, i_q_floor))
        else:
            ia_rms = i_run
            ib_rms = i_run

        pk_cand = max(abs_ta, abs_tb) / kt_pk
        pk_cand = min(i_pk_max, pk_cand)
        if pk_cand > peak_i_pk_a:
            peak_i_pk_a = pk_cand

        va_m_s = v_mean_m_s * (ux + uy)
        vb_m_s = v_mean_m_s * (ux - uy)
        p_core = 0.5 * (motor.core_loss_w(va_m_s / r_p) + motor.core_loss_w(vb_m_s / r_p))

        ia2 = ia_rms * ia_rms
        ib2 = ib_rms * ib_rms
        total_i2_a += ia2 * dur_s
        total_i2_b += ib2 * dur_s
        total_pcore += p_core * dur_s
        total_time += dur_s

        bidx = min(n_cycle_bins - 1, int(t_mid / bin_dt_s))
        bin_i2_a[bidx] += ia2 * dur_s
        bin_i2_b[bidx] += ib2 * dur_s
        bin_pcore[bidx] += p_core * dur_s
        bin_time[bidx] += dur_s
        return tau_a, tau_b

    for mv in program.moves:
        a_m_s2 = mv.accel_mm_s2 * 1e-3
        vs = mv.v_start_mm_s * 1e-3
        vp = mv.v_peak_mm_s * 1e-3
        ve = mv.v_end_mm_s * 1e-3

        t_cur = mv.t_start_s
        if mv.t_acc_s > 0.0:
            accumulate_seg(t_cur + 0.5 * mv.t_acc_s, mv.t_acc_s, mv.ux, mv.uy, +a_m_s2, 0.5 * (vs + vp))
            t_cur += mv.t_acc_s
        if mv.t_cruise_s > 0.0:
            accumulate_seg(t_cur + 0.5 * mv.t_cruise_s, mv.t_cruise_s, mv.ux, mv.uy, 0.0, vp)
            t_cur += mv.t_cruise_s
        if mv.t_dec_s > 0.0:
            tau_a, tau_b = accumulate_seg(
                t_cur + 0.5 * mv.t_dec_s, mv.t_dec_s, mv.ux, mv.uy, -a_m_s2, 0.5 * (vp + ve)
            )
            # Track worst instantaneous regen power & energy observed directly in the 10k G-code
            omega_a0 = vp * (mv.ux + mv.uy) / r_p
            omega_b0 = vp * (mv.ux - mv.uy) / r_p
            omega_a1 = ve * (mv.ux + mv.uy) / r_p
            omega_b1 = ve * (mv.ux - mv.uy) / r_p
            # Mechanical power flowing into motor shaft during braking is -(tau * omega)
            p_mech_a0 = max(0.0, -tau_a * omega_a0)
            p_mech_b0 = max(0.0, -tau_b * omega_b0)
            i_pk_a = min(i_pk_max, abs(tau_a) / kt_pk)
            i_pk_b = min(i_pk_max, abs(tau_b) / kt_pk)
            p_cu_a = (i_pk_a * i_pk_a) * motor.r_phase_25c_ohm
            p_cu_b = (i_pk_b * i_pk_b) * motor.r_phase_25c_ohm
            p_reg0 = mpb * (max(0.0, p_mech_a0 - p_cu_a) + max(0.0, p_mech_b0 - p_cu_b))
            if p_reg0 > peak_regen_w:
                peak_regen_w = p_reg0
            # Exact energy over linear speed ramp vp -> ve for each belt
            e_reg_move = 0.0
            for p0, tau_m, om0, om1, p_cu in (
                (p_mech_a0, tau_a, omega_a0, omega_a1, p_cu_a),
                (p_mech_b0, tau_b, omega_b0, omega_b1, p_cu_b),
            ):
                p1 = max(0.0, -tau_m * om1)
                if p0 > p_cu:
                    if p1 >= p_cu:
                        e_reg_move += mpb * 0.5 * ((p0 - p_cu) + (p1 - p_cu)) * mv.t_dec_s
                    else:
                        frac_pos = (p0 - p_cu) / max(p0 - p1, 1e-12)
                        e_reg_move += mpb * 0.5 * (p0 - p_cu) * (mv.t_dec_s * frac_pos)
            if e_reg_move > peak_regen_j:
                peak_regen_j = e_reg_move
                worst_decel_desc = (
                    f"{mv.feature} decel {mv.v_peak_mm_s:.0f}->{mv.v_end_mm_s:.0f} mm/s "
                    f"@ {mv.accel_mm_s2 / 1000.0:.0f}k mm/s^2"
                )

    denom_t = max(total_time, 1e-9)
    i_rms_a = math.sqrt(total_i2_a / denom_t)
    i_rms_b = math.sqrt(total_i2_b / denom_t)
    use_belt_a = i_rms_a >= i_rms_b
    i_rms_worst = max(i_rms_a, i_rms_b)
    mean_pcore = total_pcore / denom_t

    # Build periodic thermal-grid current & core-loss profiles for the hottest belt pair
    bin_i2_hot = bin_i2_a if use_belt_a else bin_i2_b
    valid = bin_time > 1e-9
    bin_irms = np.full(n_cycle_bins, i_rms_worst, dtype=np.float64)
    bin_irms[valid] = np.sqrt(bin_i2_hot[valid] / bin_time[valid])
    bin_core_w = np.full(n_cycle_bins, mean_pcore, dtype=np.float64)
    bin_core_w[valid] = bin_pcore[valid] / bin_time[valid]

    phase_idx = np.floor((t_thermal_s % cycle_s) / bin_dt_s).astype(np.int64)
    phase_idx = np.clip(phase_idx, 0, n_cycle_bins - 1)
    i_rms_profile = bin_irms[phase_idx]
    core_loss_profile = bin_core_w[phase_idx]

    return MotorDutyCycleTelemetry(
        i_rms_belt_a_a=i_rms_a,
        i_rms_belt_b_a=i_rms_b,
        i_rms_worst_motor_a=i_rms_worst,
        mean_core_loss_w_per_motor=mean_pcore,
        peak_torque_nm_per_motor=peak_torque_nm,
        peak_i_pk_a_per_motor=peak_i_pk_a,
        peak_regen_power_w_in_gcode=peak_regen_w,
        peak_regen_energy_j_in_gcode=peak_regen_j,
        worst_gcode_decel_desc=worst_decel_desc,
        t_thermal_s=t_thermal_s,
        i_rms_profile_a=i_rms_profile,
        core_loss_profile_w=core_loss_profile,
    )


def simulate_motor_thermal_soak(
    motor: SoakMotorParams,
    config: PrintSoakConfig,
    *,
    i_rms_series_a: np.ndarray | float,
    core_loss_series_w: np.ndarray | float = 0.0,
    t_s: np.ndarray | None = None,
    i_rms_belt_a_a: float | None = None,
    i_rms_belt_b_a: float | None = None,
) -> MotorThermalSoakResult:
    """Integrate the coupled 2-node (winding + stator/housing) motor thermal model.

    Governing ODEs (SI: K, W, J/K, K/W, s):
        C_w * dT_w/dt = 2 * I_rms(t)^2 * R_25 * (1 + alpha_cu * (T_w - 25)) - (T_w - T_s) / R_ws
        C_s * dT_s/dt = P_core(t) + (T_w - T_s) / R_ws - (T_s - T_ch) / R_sa
    """
    duration_s = max(1.0, float(config.soak_duration_min) * 60.0)
    dt_s = max(0.05, float(config.thermal_dt_s))
    if t_s is None:
        n = int(round(duration_s / dt_s)) + 1
        t_grid = np.arange(n, dtype=np.float64) * dt_s
    else:
        t_grid = np.asarray(t_s, dtype=np.float64)
        n = len(t_grid)

    if np.ndim(i_rms_series_a) == 0:
        i_arr = np.full(n, float(i_rms_series_a), dtype=np.float64)
    else:
        i_arr = np.asarray(i_rms_series_a, dtype=np.float64)
        if len(i_arr) != n:
            raise ValueError(f"i_rms_series_a length {len(i_arr)} != t_s length {n}")

    if np.ndim(core_loss_series_w) == 0:
        pcore_arr = np.full(n, float(core_loss_series_w), dtype=np.float64)
    else:
        pcore_arr = np.asarray(core_loss_series_w, dtype=np.float64)
        if len(pcore_arr) != n:
            raise ValueError(f"core_loss_series_w length {len(pcore_arr)} != t_s length {n}")

    t_w = np.empty(n, dtype=np.float64)
    t_s_arr = np.empty(n, dtype=np.float64)
    r_arr = np.empty(n, dtype=np.float64)
    pcu_arr = np.empty(n, dtype=np.float64)

    tw = float(config.initial_motor_temp_c)
    ts = float(config.initial_motor_temp_c)
    t_ch = float(config.chamber_temp_c)
    r_ws = max(motor.r_ws_k_per_w, 1e-6)
    r_sa = max(motor.r_sa_k_per_w, 1e-6)
    c_w = max(motor.c_winding_j_per_k, 1e-6)
    c_s = max(motor.c_stator_j_per_k, 1e-6)
    r_25 = motor.r_phase_25c_ohm
    alpha = motor.copper_tempco_per_k

    runaway = False
    for k in range(n):
        r_now = r_25 * (1.0 + alpha * (tw - COPPER_REF_TEMP_C))
        i_now = float(i_arr[k])
        p_cu_now = 2.0 * (i_now * i_now) * r_now
        t_w[k] = tw
        t_s_arr[k] = ts
        r_arr[k] = r_now
        pcu_arr[k] = p_cu_now

        if tw > 400.0 or not math.isfinite(tw):
            runaway = True
            t_w[k:] = tw
            t_s_arr[k:] = ts
            r_arr[k:] = r_now
            pcu_arr[k:] = p_cu_now
            break

        if k + 1 < n:
            h = float(t_grid[k + 1] - t_grid[k])
            i_next = float(i_arr[k + 1])
            i_mid = 0.5 * (i_now + i_next)
            pc_now = float(pcore_arr[k])
            pc_mid = 0.5 * (pc_now + float(pcore_arr[k + 1]))

            # RK2 (Heun / midpoint) step for accurate transient integration
            q_ws_1 = (tw - ts) / r_ws
            dtw_1 = (p_cu_now - q_ws_1) / c_w
            dts_1 = (pc_now + q_ws_1 - (ts - t_ch) / r_sa) / c_s

            tw_mid = tw + 0.5 * h * dtw_1
            ts_mid = ts + 0.5 * h * dts_1
            r_mid = r_25 * (1.0 + alpha * (tw_mid - COPPER_REF_TEMP_C))
            p_cu_mid = 2.0 * (i_mid * i_mid) * r_mid
            q_ws_2 = (tw_mid - ts_mid) / r_ws
            dtw_2 = (p_cu_mid - q_ws_2) / c_w
            dts_2 = (pc_mid + q_ws_2 - (ts_mid - t_ch) / r_sa) / c_s

            tw += h * dtw_2
            ts += h * dts_2

    t_rotor = t_s_arr + motor.rotor_winding_coupling * (t_w - t_s_arr)
    peak_tw = float(np.max(t_w))
    final_tw = float(t_w[-1])
    peak_ts = float(np.max(t_s_arr))
    final_ts = float(t_s_arr[-1])
    peak_tr = float(np.max(t_rotor))
    peak_r = float(np.max(r_arr))
    r_inc_pct = 100.0 * (peak_r / max(r_25, 1e-9) - 1.0)

    i_eff = float(np.sqrt(np.mean(i_arr * i_arr)))
    ia = i_eff if i_rms_belt_a_a is None else float(i_rms_belt_a_a)
    ib = i_eff if i_rms_belt_b_a is None else float(i_rms_belt_b_a)

    margin_b = INSULATION_CLASS_LIMITS_C["B"] - peak_tw
    margin_f = INSULATION_CLASS_LIMITS_C["F"] - peak_tw
    margin_motor = motor.max_winding_temp_c - peak_tw
    demag_margin = motor.magnet_demag_limit_c - peak_tr

    ol_tw, _, ol_runaway = steady_state_winding_temp_c(
        motor, motor.run_current_rms_a, t_ch, core_loss_w=float(np.mean(pcore_arr))
    )

    passes_b = (not runaway) and (peak_tw <= INSULATION_CLASS_LIMITS_C["B"])
    passes_f = (not runaway) and (peak_tw <= INSULATION_CLASS_LIMITS_C["F"])
    passes_motor_cls = (not runaway) and (peak_tw <= motor.max_winding_temp_c)
    passes_demag = (not runaway) and (peak_tr <= motor.magnet_demag_limit_c)
    passed = passes_motor_cls and passes_demag

    if not passed:
        verdict = "FAIL"
    elif margin_motor < 15.0 or demag_margin < 15.0:
        verdict = "WARN"
    else:
        verdict = "PASS"

    summary = (
        f"{verdict}: peak T_w={peak_tw:.1f} °C (Class {motor.insulation_class} margin "
        f"{margin_motor:+.1f} °C, Class F margin {margin_f:+.1f} °C), "
        f"T_stator={peak_ts:.1f} °C, T_rotor={peak_tr:.1f} °C (demag margin {demag_margin:+.1f} °C), "
        f"I_rms={i_eff:.2f} A, R_hot={peak_r:.3f} Ω (+{r_inc_pct:.1f}%)"
    )

    return MotorThermalSoakResult(
        motor_name=motor.name,
        chamber_temp_c=t_ch,
        initial_motor_temp_c=float(config.initial_motor_temp_c),
        soak_duration_min=float(config.soak_duration_min),
        insulation_class=motor.insulation_class,
        r_phase_25c_ohm=r_25,
        copper_tempco_per_k=alpha,
        r_ws_k_per_w=r_ws,
        r_sa_k_per_w=r_sa,
        c_winding_j_per_k=c_w,
        c_stator_j_per_k=c_s,
        t_min=t_grid / 60.0,
        t_winding_c=t_w,
        t_stator_c=t_s_arr,
        t_rotor_c=t_rotor,
        r_phase_ohm=r_arr,
        p_copper_w_per_motor=pcu_arr,
        i_rms_belt_a_a=ia,
        i_rms_belt_b_a=ib,
        i_rms_effective_a=i_eff,
        mean_core_loss_w_per_motor=float(np.mean(pcore_arr)),
        mean_copper_loss_w_per_motor=float(np.mean(pcu_arr)),
        peak_copper_loss_w_per_motor=float(np.max(pcu_arr)),
        peak_winding_temp_c=peak_tw,
        final_winding_temp_c=final_tw,
        peak_stator_temp_c=peak_ts,
        final_stator_temp_c=final_ts,
        peak_rotor_temp_c=peak_tr,
        peak_r_phase_ohm=peak_r,
        r_phase_increase_pct=r_inc_pct,
        margin_class_b_c=margin_b,
        margin_class_f_c=margin_f,
        margin_motor_class_c=margin_motor,
        magnet_demag_limit_c=motor.magnet_demag_limit_c,
        demag_margin_c=demag_margin,
        open_loop_steady_winding_temp_c=ol_tw,
        open_loop_thermal_runaway=ol_runaway,
        thermal_runaway=runaway,
        passes_class_b=passes_b,
        passes_class_f=passes_f,
        passes_demag=passes_demag,
        passed=passed,
        verdict=verdict,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# 3. 48 V Bus Regenerative Braking Spike Analysis
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RegenEventResult:
    """Single simultaneous 4-motor AWD regenerative deceleration event."""

    label: str
    axis: str
    v_init_mm_s: float
    decel_mm_s2: float
    decel_time_ms: float
    r_phase_ohm: float
    kinetic_energy_total_j: float
    kinetic_energy_rotors_j: float
    kinetic_energy_gantry_j: float
    braking_torque_max_nm_per_motor: float
    peak_i_pk_a_per_motor: float
    peak_mech_power_w_total: float
    copper_loss_w_total: float
    peak_regen_power_w: float
    peak_reverse_current_a: float
    regen_energy_j: float


@dataclasses.dataclass
class BusCapSweepPoint:
    """DC-bus voltage rise at one bulk capacitance value."""

    c_bus_uf: float
    dv_linear_v: float
    dv_exact_v: float
    v_peak_v: float
    v_peak_with_tol_v: float
    margin_psu_ovp_v: float
    margin_tmc4671_abs_max_v: float
    passes_psu_ovp: bool
    passes_tmc4671_abs_max: bool


@dataclasses.dataclass
class RegenBrakingAnalysisResult:
    """Complete 48 V DC-bus regenerative braking analysis & hardware recommendation."""

    v_bus_nominal_v: float
    psu_ovp_v: float
    tmc4671_abs_max_v: float
    psu_voltage_tolerance_v: float
    events: list[RegenEventResult]
    worst_power_event: RegenEventResult
    worst_energy_event: RegenEventResult
    hot_winding_worst_energy_j: float
    gcode_peak_regen_power_w: float
    gcode_peak_regen_energy_j: float
    capacitance_sweep: list[BusCapSweepPoint]
    nominal_c_bus_uf: float
    nominal_dv_linear_v: float
    nominal_dv_exact_v: float
    nominal_v_peak_v: float
    min_ovp_capacitance_uf: float
    min_safe_capacitance_uf: float
    verdict: str  # "GO" | "CONDITIONAL_GO" | "NO_GO"
    needs_extra_bulk_caps: bool
    needs_tvs_clamp: bool
    needs_brake_resistor: bool
    recommended_bulk_cap_uf: float
    recommended_tvs_standoff_v: float
    recommended_brake_threshold_v: float
    recommendation: str

    def summary_dict(self) -> dict[str, Any]:
        return {
            "v_bus_nominal_v": round(self.v_bus_nominal_v, 2),
            "psu_ovp_v": round(self.psu_ovp_v, 2),
            "tmc4671_abs_max_v": round(self.tmc4671_abs_max_v, 2),
            "worst_power_event": dataclasses.asdict(self.worst_power_event),
            "worst_energy_event": dataclasses.asdict(self.worst_energy_event),
            "hot_winding_worst_energy_j": round(self.hot_winding_worst_energy_j, 4),
            "gcode_peak_regen_power_w": round(self.gcode_peak_regen_power_w, 2),
            "gcode_peak_regen_energy_j": round(self.gcode_peak_regen_energy_j, 4),
            "nominal_c_bus_uf": round(self.nominal_c_bus_uf, 1),
            "nominal_dv_linear_v": round(self.nominal_dv_linear_v, 3),
            "nominal_dv_exact_v": round(self.nominal_dv_exact_v, 3),
            "nominal_v_peak_v": round(self.nominal_v_peak_v, 3),
            "min_ovp_capacitance_uf": round(self.min_ovp_capacitance_uf, 1),
            "min_safe_capacitance_uf": round(self.min_safe_capacitance_uf, 1),
            "capacitance_sweep": [dataclasses.asdict(p) for p in self.capacitance_sweep],
            "verdict": self.verdict,
            "needs_extra_bulk_caps": self.needs_extra_bulk_caps,
            "needs_tvs_clamp": self.needs_tvs_clamp,
            "needs_brake_resistor": self.needs_brake_resistor,
            "recommended_bulk_cap_uf": round(self.recommended_bulk_cap_uf, 1),
            "recommended_tvs_standoff_v": round(self.recommended_tvs_standoff_v, 1),
            "recommended_brake_threshold_v": round(self.recommended_brake_threshold_v, 1),
            "recommendation": self.recommendation,
        }


def simulate_regen_decel_event(
    motor: SoakMotorParams,
    *,
    label: str,
    axis: str,
    ux: float,
    uy: float,
    v_init_mm_s: float,
    decel_mm_s2: float,
    r_phase_ohm: float | None = None,
    bus_quiescent_load_w: float = 0.0,
    inverter_regen_efficiency: float = 1.0,
    n_samples: int = 200,
) -> RegenEventResult:
    """Compute instantaneous regenerative power, reverse bus current, and energy for a decel ramp.

    For each motor ``m`` braking from ``omega_0`` to ``0``:
        P_regen_m(t) = max(0, |tau_m * omega_m(t)| - I_pk_m^2 * R_phase)
    where ``I_pk_m^2 * R_phase = 2 * I_rms_m^2 * R_phase`` is the 2-phase copper loss.
    """
    norm = math.hypot(ux, uy)
    ux_n = ux / max(norm, 1e-12)
    uy_n = uy / max(norm, 1e-12)

    v0_m_s = max(0.0, float(v_init_mm_s) * 1e-3)
    a_m_s2 = max(1e-6, float(decel_mm_s2) * 1e-3)
    t_dec_s = v0_m_s / a_m_s2
    r_ph = motor.r_phase_25c_ohm if r_phase_ohm is None else float(r_phase_ohm)

    r_p = motor.pulley_radius_m
    mpb = float(max(1, motor.motors_per_belt))

    # Translational + rotational kinetic energy at start of deceleration
    vx0 = v0_m_s * ux_n
    vy0 = v0_m_s * uy_n
    va0 = vx0 + vy0
    vb0 = vx0 - vy0
    om_a0 = va0 / r_p
    om_b0 = vb0 / r_p
    e_gantry = 0.5 * motor.m_x_kg * (vx0 * vx0) + 0.5 * motor.m_y_kg * (vy0 * vy0)
    e_rotors = 0.5 * mpb * motor.rotor_inertia_kg_m2 * (om_a0 * om_a0 + om_b0 * om_b0)
    e_total = e_gantry + e_rotors

    # Per-motor braking torque (negative acceleration along motion direction)
    tau_a, tau_b = _motor_torques_for_segment(motor, ux_n, uy_n, -a_m_s2, v0_m_s)
    i_pk_a = min(motor.i_peak_max_a, abs(tau_a) / motor.kt_peak_nm_per_a)
    i_pk_b = min(motor.i_peak_max_a, abs(tau_b) / motor.kt_peak_nm_per_a)

    # Effective electromagnetic braking torque if current-clamped
    tau_a_eff = math.copysign(min(abs(tau_a), i_pk_a * motor.kt_peak_nm_per_a), tau_a)
    tau_b_eff = math.copysign(min(abs(tau_b), i_pk_b * motor.kt_peak_nm_per_a), tau_b)

    p_cu_a = (i_pk_a * i_pk_a) * r_ph
    p_cu_b = (i_pk_b * i_pk_b) * r_ph
    p_cu_total = mpb * (p_cu_a + p_cu_b)

    # Time grid over [0, t_dec_s] with linear velocity ramp v(t) = v0 * (1 - t/t_dec)
    t_grid = np.linspace(0.0, t_dec_s, max(2, int(n_samples)))
    ramp = 1.0 - (t_grid / max(t_dec_s, 1e-12))

    p_mech_a = np.maximum(0.0, -tau_a_eff * om_a0 * ramp)
    p_mech_b = np.maximum(0.0, -tau_b_eff * om_b0 * ramp)
    p_reg_a = np.maximum(0.0, p_mech_a - p_cu_a)
    p_reg_b = np.maximum(0.0, p_mech_b - p_cu_b)
    p_reg_total = mpb * (p_reg_a + p_reg_b)
    p_bus = np.maximum(
        0.0, float(inverter_regen_efficiency) * p_reg_total - float(bus_quiescent_load_w)
    )

    peak_mech_w = float(mpb * (p_mech_a[0] + p_mech_b[0]))
    peak_regen_w = float(np.max(p_bus))
    peak_rev_a = peak_regen_w / max(motor.supply_voltage_v, 1.0)
    trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz
    e_regen_j = float(trapezoid_fn(p_bus, t_grid)) if t_dec_s > 0.0 else 0.0

    return RegenEventResult(
        label=label,
        axis=axis,
        v_init_mm_s=float(v_init_mm_s),
        decel_mm_s2=float(decel_mm_s2),
        decel_time_ms=t_dec_s * 1e3,
        r_phase_ohm=r_ph,
        kinetic_energy_total_j=e_total,
        kinetic_energy_rotors_j=e_rotors,
        kinetic_energy_gantry_j=e_gantry,
        braking_torque_max_nm_per_motor=max(abs(tau_a_eff), abs(tau_b_eff)),
        peak_i_pk_a_per_motor=max(i_pk_a, i_pk_b),
        peak_mech_power_w_total=peak_mech_w,
        copper_loss_w_total=p_cu_total,
        peak_regen_power_w=peak_regen_w,
        peak_reverse_current_a=peak_rev_a,
        regen_energy_j=e_regen_j,
    )


def analyze_regen_braking(
    motor: SoakMotorParams,
    config: PrintSoakConfig,
    *,
    hot_r_phase_ohm: float | None = None,
    gcode_peak_regen_power_w: float = 0.0,
    gcode_peak_regen_energy_j: float = 0.0,
) -> RegenBrakingAnalysisResult:
    """Analyze 48 V bus regenerative braking spikes across 600–800 mm/s & 2,000–10,000 µF.

    Uses cold winding resistance (``R_25``) as the conservative worst-case regen bound
    (minimum copper ``I^2 R`` dissipation dumps maximum energy onto the DC bus).
    """
    ax = float(config.max_x_accel_mm_s2)
    ay = float(config.max_y_accel_mm_s2)
    diag_dec = 1.0 / math.hypot(math.sqrt(0.5) / max(ax, 1.0), math.sqrt(0.5) / max(ay, 1.0))

    cases: list[tuple[str, str, float, float, float]] = [
        ("X_140k", "x", 1.0, 0.0, ax),
        ("Y_80k", "y", 0.0, 1.0, ay),
        ("Diag45", "xy_45deg", math.sqrt(0.5), math.sqrt(0.5), diag_dec),
    ]

    events: list[RegenEventResult] = []
    for v_mm_s in config.regen_velocity_sweep_mm_s:
        for tag, axis_name, ux, uy, dec_mm_s2 in cases:
            events.append(
                simulate_regen_decel_event(
                    motor,
                    label=f"{tag}@{v_mm_s:.0f}mm/s",
                    axis=axis_name,
                    ux=ux,
                    uy=uy,
                    v_init_mm_s=float(v_mm_s),
                    decel_mm_s2=dec_mm_s2,
                    r_phase_ohm=motor.r_phase_25c_ohm,
                    bus_quiescent_load_w=config.bus_quiescent_load_w,
                    inverter_regen_efficiency=config.inverter_regen_efficiency,
                )
            )

    worst_power = max(events, key=lambda e: e.peak_regen_power_w)
    worst_energy = max(events, key=lambda e: e.regen_energy_j)

    # Compare worst energy event at hot winding resistance (copper absorbs more energy when hot)
    r_hot = hot_r_phase_ohm if hot_r_phase_ohm is not None else motor.phase_resistance_at_temp_ohm(90.0)
    worst_ux, worst_uy = (
        (1.0, 0.0)
        if worst_energy.axis == "x"
        else ((0.0, 1.0) if worst_energy.axis == "y" else (math.sqrt(0.5), math.sqrt(0.5)))
    )
    hot_event = simulate_regen_decel_event(
        motor,
        label=worst_energy.label + "_hot",
        axis=worst_energy.axis,
        ux=worst_ux,
        uy=worst_uy,
        v_init_mm_s=worst_energy.v_init_mm_s,
        decel_mm_s2=worst_energy.decel_mm_s2,
        r_phase_ohm=r_hot,
        bus_quiescent_load_w=config.bus_quiescent_load_w,
        inverter_regen_efficiency=config.inverter_regen_efficiency,
    )

    e_design = max(worst_energy.regen_energy_j, float(gcode_peak_regen_energy_j))
    v_bus = float(motor.supply_voltage_v)
    v_ovp = float(config.psu_ovp_v)
    v_abs = float(config.tmc4671_abs_max_v)
    v_tol = float(config.psu_voltage_tolerance_v)

    def eval_cap(c_uf: float) -> BusCapSweepPoint:
        c_f = max(float(c_uf) * 1e-6, 1e-9)
        dv_lin = e_design / (c_f * max(v_bus, 1.0))
        v_pk = math.sqrt(v_bus * v_bus + 2.0 * e_design / c_f)
        dv_exact = v_pk - v_bus
        v_pk_tol = v_pk + v_tol
        return BusCapSweepPoint(
            c_bus_uf=float(c_uf),
            dv_linear_v=dv_lin,
            dv_exact_v=dv_exact,
            v_peak_v=v_pk,
            v_peak_with_tol_v=v_pk_tol,
            margin_psu_ovp_v=v_ovp - v_pk_tol,
            margin_tmc4671_abs_max_v=v_abs - v_pk_tol,
            passes_psu_ovp=v_pk_tol < v_ovp,
            passes_tmc4671_abs_max=v_pk_tol < v_abs,
        )

    sweep = [eval_cap(c_uf) for c_uf in config.bulk_capacitance_sweep_uf]
    nom_pt = eval_cap(config.nominal_bulk_capacitance_uf)

    # Exact minimum capacitance to stay below OVP and below (OVP - 2.0 V) safety target
    v_lim_ovp = max(v_bus + 0.1, v_ovp - v_tol)
    v_lim_safe = max(v_bus + 0.1, v_ovp - v_tol - 2.0)
    min_ovp_cap_uf = (2.0 * e_design / max(v_lim_ovp * v_lim_ovp - v_bus * v_bus, 1e-6)) * 1e6
    min_safe_cap_uf = (2.0 * e_design / max(v_lim_safe * v_lim_safe - v_bus * v_bus, 1e-6)) * 1e6

    # Check lowest capacitance in sweep (2,000 uF typical bare board without external cap bank)
    min_sweep_pt = min(sweep, key=lambda p: p.c_bus_uf) if sweep else nom_pt

    needs_extra_caps = (not nom_pt.passes_psu_ovp) or (nom_pt.margin_psu_ovp_v < 2.0)
    # Recommend TVS / brake shunt whenever bare 2,000 uF board lacks >= 2.0 V OVP margin
    # or nominal bulk cap lacks >= 2.5 V OVP margin (protects against E-stop / PSU isolation)
    needs_tvs = (nom_pt.margin_psu_ovp_v < 3.5) or (min_sweep_pt.margin_psu_ovp_v < 2.0)
    needs_brake = (not nom_pt.passes_psu_ovp) or (min_sweep_pt.v_peak_with_tol_v >= v_ovp)

    # Standard E6/electrolytic bulk capacitance recommendation
    rec_cap = max(config.nominal_bulk_capacitance_uf, min_safe_cap_uf)
    for std_cap in (2200.0, 3300.0, 4700.0, 6800.0, 10000.0, 15000.0, 22000.0):
        if std_cap >= rec_cap:
            rec_cap = std_cap
            break

    rec_tvs_standoff = round(v_bus + 3.0, 1)  # 51.0 V standoff (clamps ~54-58 V before 60 V abs-max)
    rec_brake_thresh = round(min(v_ovp - 1.5, v_bus + 4.5), 1)  # 52.5 V active shunt turn-on

    if (not nom_pt.passes_tmc4671_abs_max) or (not nom_pt.passes_psu_ovp):
        verdict = "NO_GO"
        recommendation = (
            f"NO-GO at {config.nominal_bulk_capacitance_uf:.0f} uF: worst regen spike "
            f"({worst_energy.label}, E={e_design:.3f} J, P_pk={worst_power.peak_regen_power_w:.1f} W, "
            f"I_rev={worst_power.peak_reverse_current_a:.2f} A) drives V_bus to "
            f"{nom_pt.v_peak_with_tol_v:.2f} V (exceeds {v_ovp:.0f} V PSU OVP). "
            f"REQUIRED before 800 mm/s AWD operation: add >= {rec_cap:.0f} uF low-ESR 63 V bulk "
            f"capacitance + {rec_brake_thresh:.1f} V active brake/shunt resistor (>= {worst_power.peak_regen_power_w:.0f} W "
            f"pulse) + {rec_tvs_standoff:.0f} V bidirectional TVS (e.g. SMBJ51CA/5KP51A)."
        )
    elif needs_extra_caps or needs_brake or needs_tvs:
        verdict = "CONDITIONAL_GO"
        recommendation = (
            f"CONDITIONAL GO at {config.nominal_bulk_capacitance_uf:.0f} uF: V_peak="
            f"{nom_pt.v_peak_with_tol_v:.2f} V stays below {v_ovp:.0f} V PSU OVP "
            f"(margin {nom_pt.margin_psu_ovp_v:+.2f} V) and {v_abs:.0f} V TMC4671 abs-max "
            f"(P_pk={worst_power.peak_regen_power_w:.1f} W, I_rev={worst_power.peak_reverse_current_a:.2f} A, "
            f"E={e_design:.3f} J), but a bare {min_sweep_pt.c_bus_uf:.0f} uF bus reaches "
            f"{min_sweep_pt.v_peak_with_tol_v:.2f} V. Recommended: >= {rec_cap:.0f} uF 63 V low-ESR "
            f"bulk cap bank + {rec_tvs_standoff:.0f} V TVS clamp"
            + (
                f" (and optional {rec_brake_thresh:.1f} V brake resistor for E-stop margin)."
                if needs_brake
                else " (active brake resistor optional unless exceeding 800 mm/s)."
            )
        )
    else:
        verdict = "GO"
        recommendation = (
            f"GO at {config.nominal_bulk_capacitance_uf:.0f} uF: worst regen spike "
            f"({worst_energy.label}, E={e_design:.3f} J, P_pk={worst_power.peak_regen_power_w:.1f} W, "
            f"I_rev={worst_power.peak_reverse_current_a:.2f} A) rises only +{nom_pt.dv_exact_v:.2f} V "
            f"to {nom_pt.v_peak_with_tol_v:.2f} V (OVP margin {nom_pt.margin_psu_ovp_v:+.2f} V, "
            f"TMC4671 abs-max margin {nom_pt.margin_tmc4671_abs_max_v:+.2f} V). "
            f"No brake resistor required; standard {rec_tvs_standoff:.0f} V TVS recommended for fault hygiene."
        )

    return RegenBrakingAnalysisResult(
        v_bus_nominal_v=v_bus,
        psu_ovp_v=v_ovp,
        tmc4671_abs_max_v=v_abs,
        psu_voltage_tolerance_v=v_tol,
        events=events,
        worst_power_event=worst_power,
        worst_energy_event=worst_energy,
        hot_winding_worst_energy_j=hot_event.regen_energy_j,
        gcode_peak_regen_power_w=float(gcode_peak_regen_power_w),
        gcode_peak_regen_energy_j=float(gcode_peak_regen_energy_j),
        capacitance_sweep=sweep,
        nominal_c_bus_uf=float(config.nominal_bulk_capacitance_uf),
        nominal_dv_linear_v=nom_pt.dv_linear_v,
        nominal_dv_exact_v=nom_pt.dv_exact_v,
        nominal_v_peak_v=nom_pt.v_peak_v,
        min_ovp_capacitance_uf=min_ovp_cap_uf,
        min_safe_capacitance_uf=min_safe_cap_uf,
        verdict=verdict,
        needs_extra_bulk_caps=needs_extra_caps,
        needs_tvs_clamp=needs_tvs,
        needs_brake_resistor=needs_brake,
        recommended_bulk_cap_uf=rec_cap,
        recommended_tvs_standoff_v=rec_tvs_standoff,
        recommended_brake_threshold_v=rec_brake_thresh,
        recommendation=recommendation,
    )


# ---------------------------------------------------------------------------
# 4. 10,000-Move Streaming Soak (Kalico feature_accel + cpap_lookahead + batch)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class StreamingSoakResult:
    """Telemetry and regression checks from streaming 10,000+ moves through host extras."""

    mode: str  # "kalico_extras" | "kalico_extras+klippy_batch" | "pure_python_fallback"
    moves_processed: int
    feature_commands_processed: int
    feature_switches: int
    motion_updates: int
    suppressed_motion_calls: int
    ceiling_violations: int
    clamped_count: int
    m106_events_processed: int
    cpap_updates_total: int
    cpap_updates_clamped: int
    cpap_monotonic_violations: int
    cpap_timer_too_close_violations: int
    pending_lookahead_callbacks_at_end: int
    profile_count_before: int
    profile_count_after: int
    baseline_restore_ok: bool
    memory_warmup_kb: float
    memory_final_kb: float
    memory_growth_kb: float
    memory_bounded: bool
    klippy_batch_ran: bool
    klippy_batch_passed: bool | None
    klippy_batch_moves: int
    klippy_batch_total_steps: int
    klippy_batch_queue_step_packets: int
    klippy_batch_stepcompress_errors: int
    klippy_batch_error_lines: list[str]
    passed: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def is_kalico_soak_extras_available(kalico_repo: str | pathlib.Path | None) -> bool:
    """OSError-safe check for readable sibling Kalico ``feature_accel`` & ``cpap_lookahead``."""
    if kalico_repo is None:
        return False
    try:
        root = pathlib.Path(kalico_repo).expanduser().resolve()
        extras = root / "klippy" / "extras"
        return (extras / "feature_accel.py").is_file() and (
            extras / "cpap_lookahead.py"
        ).is_file()
    except OSError:
        return False


_RE_SET_FEATURE_CMD = re.compile(
    r'SET_PRINT_FEATURE\s+FEATURE=["\']?([^"\';\r\n]+)', re.IGNORECASE
)
_RE_M106_S = re.compile(r"\bS\s*([-+]?\d*\.?\d+)", re.IGNORECASE)
_RE_VEL_LIMIT_X = re.compile(r"X_ACCEL=([-+]?\d*\.?\d+)", re.IGNORECASE)
_RE_VEL_LIMIT_Y = re.compile(r"Y_ACCEL=([-+]?\d*\.?\d+)", re.IGNORECASE)
_RE_VEL_LIMIT_A = re.compile(r"\bACCEL=([-+]?\d*\.?\d+)", re.IGNORECASE)


class _SoakGCodeCommand:
    """Minimal Klipper GCodeCommand interface for real ``FeatureAccel`` / ``CpapLookahead``."""

    def __init__(self, params: dict[str, Any]):
        self._params = {k.upper(): v for k, v in params.items()}
        self.responses: list[str] = []

    def get(self, name: str, default: Any = None) -> Any:
        val = self._params.get(name.upper(), default)
        return default if val is None else str(val)

    def get_float(
        self,
        name: str,
        default: float | None = None,
        minval: float | None = None,
        maxval: float | None = None,
    ) -> float | None:
        raw = self._params.get(name.upper(), None)
        if raw is None:
            return default
        val = float(raw)
        if minval is not None and val < minval:
            raise ValueError(f"{name}={val} < minval {minval}")
        if maxval is not None and val > maxval:
            raise ValueError(f"{name}={val} > maxval {maxval}")
        return val

    def get_int(self, name: str, default: int | None = None) -> int | None:
        raw = self._params.get(name.upper(), None)
        if raw is None:
            return default
        return int(round(float(raw)))

    def respond_info(self, msg: str) -> None:
        self.responses.append(str(msg))


class _SoakHostHarness:
    """Faithful Klipper host harness for streaming 10,000+ moves into real Kalico extras."""

    def __init__(self, cfg: PrintSoakConfig):
        self.cfg = cfg
        self.monotonic_s: float = 0.0
        self.print_time_s: float = 0.400  # Realistic ~400 ms lookahead ahead of live MCU clock
        self.lookahead_buffer_s: float = 0.350
        self.commands: dict[str, Any] = {}
        self.event_handlers: dict[str, list[Any]] = {}
        self.lookahead_queue: collections.deque[tuple[float, Any]] = collections.deque()

        # Motion state captured from SET_VELOCITY_LIMIT scripts
        self.active_accel: float = max(cfg.max_x_accel_mm_s2, cfg.max_y_accel_mm_s2)
        self.active_x_accel: float = cfg.max_x_accel_mm_s2
        self.active_y_accel: float = cfg.max_y_accel_mm_s2
        self.ceiling_violations: int = 0
        self.velocity_limit_scripts: int = 0

        # Fan scheduling telemetry (checking monotonic spacing & Timer-too-close immunity)
        self.last_fan_time: float = 0.0
        self.last_fan_speed: float = 0.0
        self.fan_writes: int = 0
        self.cpap_monotonic_violations: int = 0
        self.cpap_timer_too_close_violations: int = 0

        self.reactor = self._Reactor(self)
        self.mcu = self._Mcu(self)
        self.fan_inner = self._InnerFan(self)
        self.fan_obj = self._PrinterFan(self.fan_inner)
        self.kin = self._Kinematics(cfg.max_x_accel_mm_s2, cfg.max_y_accel_mm_s2)
        self.toolhead = self._Toolhead(self)
        self.gcode = self._GCode(self)

    class _Reactor:
        def __init__(self, h: "_SoakHostHarness"):
            self._h = h

        def monotonic(self) -> float:
            return self._h.monotonic_s

    class _Mcu:
        def __init__(self, h: "_SoakHostHarness"):
            self._h = h

        def estimated_print_time(self, eventtime: float) -> float:
            return float(eventtime)

    class _InnerFan:
        def __init__(self, h: "_SoakHostHarness"):
            self._h = h
            self.last_fan_time: float = 0.0

        def get_mcu(self) -> Any:
            return self._h.mcu

        def set_speed(self, value: float, print_time: float | None = None) -> None:
            t_sched = self._h.print_time_s if print_time is None else float(print_time)
            now_pt = self._h.mcu.estimated_print_time(self._h.reactor.monotonic())
            if self._h.fan_writes > 0 and t_sched < self.last_fan_time + 0.015 - 1e-9:
                self._h.cpap_monotonic_violations += 1
            if t_sched < now_pt + 0.025 - 1e-9:
                self._h.cpap_timer_too_close_violations += 1
            self.last_fan_time = t_sched
            self._h.last_fan_time = t_sched
            self._h.last_fan_speed = float(value)
            self._h.fan_writes += 1

    class _PrinterFan:
        def __init__(self, inner: Any):
            self.fan = inner

    class _Kinematics:
        def __init__(self, max_x_accel: float, max_y_accel: float):
            self.max_x_accel = float(max_x_accel)
            self.max_y_accel = float(max_y_accel)

    class _Toolhead:
        def __init__(self, h: "_SoakHostHarness"):
            self._h = h
            self.square_corner_velocity = float(h.cfg.square_corner_velocity_mm_s)
            self.min_cruise_ratio = 0.5
            self.orig_cfg = {
                "max_accel": max(h.cfg.max_x_accel_mm_s2, h.cfg.max_y_accel_mm_s2),
                "max_x_accel": float(h.cfg.max_x_accel_mm_s2),
                "max_y_accel": float(h.cfg.max_y_accel_mm_s2),
                "square_corner_velocity": max(10.0, float(h.cfg.square_corner_velocity_mm_s)),
                "min_cruise_ratio": 0.5,
            }

        def get_max_velocity(self) -> tuple[float, float]:
            return (
                float(self._h.cfg.max_velocity_mm_s),
                max(self._h.cfg.max_x_accel_mm_s2, self._h.cfg.max_y_accel_mm_s2),
            )

        def get_kinematics(self) -> Any:
            return self._h.kin

        def register_lookahead_callback(self, cb: Any) -> None:
            self._h.lookahead_queue.append((self._h.print_time_s, cb))

    class _GCode:
        def __init__(self, h: "_SoakHostHarness"):
            self._h = h

        def register_command(self, name: str, func: Any, desc: str | None = None) -> Any:
            prev = self._h.commands.get(name)
            if func is None:
                self._h.commands.pop(name, None)
            else:
                self._h.commands[name] = func
            return prev

        def run_script_from_command(self, script: str) -> None:
            if script.startswith("SET_VELOCITY_LIMIT"):
                self._h.velocity_limit_scripts += 1
                ma = _RE_VEL_LIMIT_A.search(script)
                mx = _RE_VEL_LIMIT_X.search(script)
                my = _RE_VEL_LIMIT_Y.search(script)
                if ma:
                    self._h.active_accel = float(ma.group(1))
                if mx:
                    self._h.active_x_accel = float(mx.group(1))
                if my:
                    self._h.active_y_accel = float(my.group(1))
                if (
                    self._h.active_x_accel > self._h.cfg.max_x_accel_mm_s2 + 1e-3
                    or self._h.active_y_accel > self._h.cfg.max_y_accel_mm_s2 + 1e-3
                ):
                    self._h.ceiling_violations += 1

    class _ConfigSection:
        def __init__(self, h: "_SoakHostHarness", name: str, values: dict[str, Any]):
            self._h = h
            self._name = name
            self._vals = dict(values)

        def get_printer(self) -> "_SoakHostHarness":
            return self._h

        def get_name(self) -> str:
            return self._name

        def get(self, key: str, default: Any = None) -> Any:
            return self._vals.get(key, default)

        def getboolean(self, key: str, default: bool = False) -> bool:
            return bool(self._vals.get(key, default))

        def getfloat(
            self,
            key: str,
            default: float | None = None,
            **kwargs: Any,
        ) -> float | None:
            val = self._vals.get(key, default)
            return None if val is None else float(val)

    def get_reactor(self) -> Any:
        return self.reactor

    def lookup_object(self, name: str, default: Any = None) -> Any:
        mapping = {
            "gcode": self.gcode,
            "toolhead": self.toolhead,
            "fan": self.fan_obj,
        }
        return mapping.get(name, default)

    def register_event_handler(self, event: str, cb: Any) -> None:
        self.event_handlers.setdefault(event, []).append(cb)

    def fire_connect(self) -> None:
        for cb in self.event_handlers.get("klippy:connect", []):
            cb()

    def advance_move(self, dt_move_s: float) -> None:
        """Advance print_time and live MCU clock, flushing due lookahead callbacks."""
        self.print_time_s += max(0.0, float(dt_move_s))
        # Keep live MCU clock trailing print_time by lookahead_buffer_s
        target_now = max(self.monotonic_s, self.print_time_s - self.lookahead_buffer_s)
        self.monotonic_s = target_now
        # Flush lookahead callbacks once print_time has progressed past them
        while self.lookahead_queue and self.lookahead_queue[0][0] <= self.print_time_s:
            cb_pt, cb = self.lookahead_queue.popleft()
            cb(cb_pt)

    def flush_all_lookahead(self) -> None:
        while self.lookahead_queue:
            cb_pt, cb = self.lookahead_queue.popleft()
            cb(cb_pt)

    def make_config(self, section: str, values: dict[str, Any]) -> Any:
        return self._ConfigSection(self, section, values)


def _extract_batch_subset_gcode(gcode_text: str, max_moves: int | None) -> tuple[str, int]:
    """Optionally cap G0/G1 moves for fast klippy.py batch-mode verification."""
    if max_moves is None:
        mv_cnt = sum(
            1 for ln in gcode_text.splitlines() if ln.startswith(("G0 ", "G1 ")) and ("X" in ln or "Y" in ln)
        )
        return gcode_text, mv_cnt

    out_lines: list[str] = []
    mv_cnt = 0
    for ln in gcode_text.splitlines():
        if ln.startswith(("G0 ", "G1 ")) and ("X" in ln or "Y" in ln):
            if mv_cnt >= max_moves:
                continue
            mv_cnt += 1
        out_lines.append(ln)
    if not out_lines or out_lines[-1].strip() != "M400":
        out_lines.append("M400")
    return "\n".join(out_lines) + "\n", mv_cnt


def run_streaming_soak(
    program: SoakGCodeProgram,
    config: PrintSoakConfig,
    *,
    kalico_repo: str | pathlib.Path | None = None,
    run_klippy_batch_check: bool = False,
    f_x_hz: float = 180.6,
    f_y_hz: float = 114.6,
) -> StreamingSoakResult:
    """Stream 10,000+ moves through real Kalico ``feature_accel`` + ``cpap_lookahead`` (+ optional batch)."""
    use_kalico = is_kalico_soak_extras_available(kalico_repo)
    ax = float(config.max_x_accel_mm_s2)
    ay = float(config.max_y_accel_mm_s2)

    fa_cfg_vals: dict[str, Any] = {
        "enabled": True,
        "enable_shaper_switching": False,
        "default_accel": min(45_000.0, ay),
        "outer_wall_accel": min(90_000.0, ax),
        "outer_wall_max_x_accel": min(90_000.0, ax),
        "outer_wall_max_y_accel": min(35_000.0, ay),
        "outer_wall_square_corner_velocity": 5.0,
        "inner_wall_accel": min(110_000.0, ax),
        "inner_wall_max_x_accel": min(110_000.0, ax),
        "inner_wall_max_y_accel": min(50_000.0, ay),
        "inner_wall_square_corner_velocity": 6.0,
        "sparse_infill_accel": ax,
        "sparse_infill_max_x_accel": ax,
        "sparse_infill_max_y_accel": ay,
        "sparse_infill_square_corner_velocity": 8.0,
        "bridge_accel": min(90_000.0, ax),
        "bridge_max_x_accel": min(90_000.0, ax),
        "bridge_max_y_accel": min(40_000.0, ay),
        "travel_accel": ax,
        "travel_max_x_accel": ax,
        "travel_max_y_accel": ay,
        "travel_square_corner_velocity": 10.0,
    }
    cpap_cfg_vals: dict[str, Any] = {
        "fan": "fan",
        "spinup_lead_time": 0.200,
        "spindown_lead_time": 0.050,
        "min_mcu_margin": 0.025,
        "min_step_time": 0.015,
        "enabled": True,
    }

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()

    mem_warmup_kb = 0.0
    mem_final_kb = 0.0
    moves_processed = 0
    feat_cmds = 0
    m106_processed = 0
    move_durations = [mv.t_acc_s + mv.t_cruise_s + mv.t_dec_s for mv in program.moves]
    mv_idx = 0

    try:
        if use_kalico and kalico_repo is not None:
            from printsim.sil.kalico_bridge import load_kalico_bundle

            bundle = load_kalico_bundle(kalico_repo)
            harness = _SoakHostHarness(config)
            fa_obj = bundle.feature_accel.FeatureAccel(
                harness.make_config("feature_accel", fa_cfg_vals)
            )
            cpap_obj = bundle.cpap_lookahead.CpapLookahead(
                harness.make_config("cpap_lookahead", cpap_cfg_vals)
            )
            harness.fire_connect()
            profile_count_before = len(fa_obj.profiles)

            for raw_line in program.gcode_text.splitlines():
                line = raw_line.strip()
                if not line or line.startswith(";"):
                    continue
                m_sf = _RE_SET_FEATURE_CMD.match(line)
                if m_sf:
                    feat_cmds += 1
                    fa_obj.cmd_SET_PRINT_FEATURE(
                        _SoakGCodeCommand({"FEATURE": m_sf.group(1).strip()})
                    )
                    continue
                upper = line.upper()
                if upper.startswith("M106"):
                    m106_processed += 1
                    ms = _RE_M106_S.search(upper)
                    s_val = float(ms.group(1)) if ms else 255.0
                    cpap_obj.cmd_M106(_SoakGCodeCommand({"S": s_val}))
                    continue
                if upper.startswith("M107"):
                    m106_processed += 1
                    cpap_obj.cmd_M107(_SoakGCodeCommand({}))
                    continue
                if upper.startswith(("G0 ", "G1 ")) and ("X" in upper or "Y" in upper):
                    dt_mv = move_durations[mv_idx] if mv_idx < len(move_durations) else 0.01
                    mv_idx += 1
                    moves_processed += 1
                    harness.advance_move(dt_mv)
                    if moves_processed == 1000:
                        mem_warmup_kb = tracemalloc.get_traced_memory()[0] / 1024.0

            harness.flush_all_lookahead()
            # Query telemetry & verify disable/enable baseline restoration
            status_cmd = _SoakGCodeCommand({})
            fa_obj.cmd_FEATURE_ACCEL_STATUS(status_cmd)
            cpap_obj.cmd_QUERY_CPAP_LOOKAHEAD(status_cmd)

            fa_status = fa_obj.get_status()
            cpap_status = cpap_obj.get_status()
            profile_count_after = len(fa_obj.profiles)

            fa_obj.cmd_FEATURE_ACCEL_DISABLE(_SoakGCodeCommand({}))
            st_disabled = fa_obj.get_status()
            baseline_ok = (
                st_disabled["enabled"] is False
                and abs(st_disabled["effective_max_x_accel"] - ax) < 1e-3
                and abs(st_disabled["effective_max_y_accel"] - ay) < 1e-3
            )
            fa_obj.cmd_FEATURE_ACCEL_ENABLE(_SoakGCodeCommand({}))

            mem_final_kb = tracemalloc.get_traced_memory()[0] / 1024.0
            mode = "kalico_extras"
            feature_switches = int(fa_status["feature_switches"])
            motion_updates = int(fa_status["motion_updates"])
            suppressed_motion = int(fa_status["suppressed_motion_calls"])
            clamped_count = int(fa_status["clamped_count"])
            ceiling_violations = harness.ceiling_violations
            cpap_updates_total = int(cpap_status["updates_total"])
            cpap_updates_clamped = int(cpap_status["updates_clamped"])
            cpap_mono_viol = harness.cpap_monotonic_violations
            cpap_ttc_viol = harness.cpap_timer_too_close_violations
            pending_cbs = len(harness.lookahead_queue)
        else:
            # Pure-Python CI-safe mirror of feature_accel + cpap_lookahead invariants
            profile_count_before = 5
            profile_count_after = 5
            cur_feat = "default"
            last_limits: tuple[float, float] | None = None
            feature_switches = 0
            motion_updates = 0
            suppressed_motion = 0
            ceiling_violations = 0
            clamped_count = 0
            cpap_updates_total = 0
            cpap_updates_clamped = 0
            cpap_mono_viol = 0
            cpap_ttc_viol = 0
            pending_cbs = 0

            print_time = 0.400
            now_pt = 0.0
            last_sched = 0.0
            last_speed = 0.0

            for raw_line in program.gcode_text.splitlines():
                line = raw_line.strip()
                if not line or line.startswith(";"):
                    continue
                m_sf = _RE_SET_FEATURE_CMD.match(line)
                if m_sf:
                    feat_cmds += 1
                    nxt = m_sf.group(1).strip().lower()
                    if nxt != cur_feat:
                        feature_switches += 1
                        cur_feat = nxt
                    ax_c, ay_c, _, _ = _feature_motion_caps(cur_feat, config)
                    if ax_c > ax + 1e-6 or ay_c > ay + 1e-6:
                        ceiling_violations += 1
                    if last_limits == (ax_c, ay_c):
                        suppressed_motion += 1
                    else:
                        motion_updates += 1
                        last_limits = (ax_c, ay_c)
                    continue
                upper = line.upper()
                if upper.startswith(("M106", "M107")):
                    m106_processed += 1
                    if upper.startswith("M107"):
                        val = 0.0
                    else:
                        ms = _RE_M106_S.search(upper)
                        val = min(1.0, max(0.0, (float(ms.group(1)) if ms else 255.0) / 255.0))
                    lead = 0.200 if val > last_speed else 0.050
                    earliest = max(now_pt + 0.025, last_sched + 0.015 if last_sched > 0.0 else 0.0)
                    desired = print_time - lead
                    t_sched = max(earliest, desired)
                    cpap_updates_total += 1
                    if t_sched > desired + 1e-6:
                        cpap_updates_clamped += 1
                    if last_sched > 0.0 and t_sched < last_sched + 0.015 - 1e-9:
                        cpap_mono_viol += 1
                    if t_sched < now_pt + 0.025 - 1e-9:
                        cpap_ttc_viol += 1
                    last_sched = t_sched
                    last_speed = val
                    continue
                if upper.startswith(("G0 ", "G1 ")) and ("X" in upper or "Y" in upper):
                    dt_mv = move_durations[mv_idx] if mv_idx < len(move_durations) else 0.01
                    mv_idx += 1
                    moves_processed += 1
                    print_time += max(0.0, dt_mv)
                    now_pt = max(now_pt, print_time - 0.350)
                    if moves_processed == 1000:
                        mem_warmup_kb = tracemalloc.get_traced_memory()[0] / 1024.0

            baseline_ok = True
            mem_final_kb = tracemalloc.get_traced_memory()[0] / 1024.0
            mode = "pure_python_fallback"
    finally:
        if not was_tracing:
            tracemalloc.stop()

    if mem_warmup_kb <= 0.0:
        mem_warmup_kb = mem_final_kb
    mem_growth_kb = max(0.0, mem_final_kb - mem_warmup_kb)
    memory_bounded = mem_growth_kb <= float(config.max_streaming_memory_growth_kb)

    # Optional real klippy.py batch-mode execution when Kalico checkout is available
    kb_ran = False
    kb_passed: bool | None = None
    kb_moves = 0
    kb_steps = 0
    kb_qstep_pkts = 0
    kb_stepcompress_errs = 0
    kb_errors: list[str] = []

    if run_klippy_batch_check and kalico_repo is not None:
        from printsim.sil.klippy_batch import (
            generate_dual_ouroboros_batch_cfg,
            is_klippy_batch_available,
            run_klippy_batch,
        )

        if is_klippy_batch_available(kalico_repo):
            kb_ran = True
            batch_cfg = generate_dual_ouroboros_batch_cfg(
                f_x_hz=f_x_hz,
                f_y_hz=f_y_hz,
                max_x_accel_mm_s2=config.max_x_accel_mm_s2,
                max_y_accel_mm_s2=config.max_y_accel_mm_s2,
                max_velocity_mm_s=config.max_velocity_mm_s,
                enable_feature_accel=True,
                enable_cpap_lookahead=True,
                enable_belt_map=True,
            )
            batch_gcode, kb_moves = _extract_batch_subset_gcode(
                program.gcode_text, config.klippy_batch_max_moves
            )
            kb_res = run_klippy_batch(
                kalico_repo,
                batch_cfg,
                batch_gcode,
                timeout_s=config.klippy_batch_timeout_s,
            )
            kb_passed = kb_res.passed
            kb_steps = kb_res.total_steps
            kb_qstep_pkts = kb_res.queue_step_packets
            kb_errors = list(kb_res.error_lines)
            kb_stepcompress_errs = sum(
                1
                for ln in (kb_res.log_tail.splitlines() + kb_res.error_lines)
                if "stepcompress" in ln.lower() or "timer too close" in ln.lower()
            )
            if use_kalico:
                mode = "kalico_extras+klippy_batch"

    passed = (
        moves_processed >= 10_000
        and ceiling_violations == 0
        and cpap_mono_viol == 0
        and cpap_ttc_viol == 0
        and pending_cbs == 0
        and profile_count_before == profile_count_after
        and baseline_ok
        and memory_bounded
        and suppressed_motion >= 1
        and (kb_passed is not False)
        and kb_stepcompress_errs == 0
    )

    summary = (
        f"{'PASS' if passed else 'FAIL'} [{mode}]: {moves_processed:,} moves, "
        f"{feature_switches} feature switches ({suppressed_motion} suppressed, "
        f"{ceiling_violations} ceiling violations), {cpap_updates_total} CPAP updates "
        f"({cpap_mono_viol} mono / {cpap_ttc_viol} TTC violations), "
        f"heap_delta={mem_growth_kb:.1f} KB"
        + (
            f", klippy_batch={'PASS' if kb_passed else 'FAIL'} ({kb_steps:,} steps)"
            if kb_ran
            else ""
        )
    )

    return StreamingSoakResult(
        mode=mode,
        moves_processed=moves_processed,
        feature_commands_processed=feat_cmds,
        feature_switches=feature_switches,
        motion_updates=motion_updates,
        suppressed_motion_calls=suppressed_motion,
        ceiling_violations=ceiling_violations,
        clamped_count=clamped_count,
        m106_events_processed=m106_processed,
        cpap_updates_total=cpap_updates_total,
        cpap_updates_clamped=cpap_updates_clamped,
        cpap_monotonic_violations=cpap_mono_viol,
        cpap_timer_too_close_violations=cpap_ttc_viol,
        pending_lookahead_callbacks_at_end=pending_cbs,
        profile_count_before=profile_count_before,
        profile_count_after=profile_count_after,
        baseline_restore_ok=baseline_ok,
        memory_warmup_kb=round(mem_warmup_kb, 2),
        memory_final_kb=round(mem_final_kb, 2),
        memory_growth_kb=round(mem_growth_kb, 2),
        memory_bounded=memory_bounded,
        klippy_batch_ran=kb_ran,
        klippy_batch_passed=kb_passed,
        klippy_batch_moves=kb_moves,
        klippy_batch_total_steps=kb_steps,
        klippy_batch_queue_step_packets=kb_qstep_pkts,
        klippy_batch_stepcompress_errors=kb_stepcompress_errs,
        klippy_batch_error_lines=kb_errors,
        passed=passed,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# 5. Unified Long-Duration Print Soak Orchestrator
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class PrintSoakReport:
    """Complete long-duration print soak report (thermal + 48 V regen + 10k-move soak)."""

    printer_name: str
    config: PrintSoakConfig
    motor: SoakMotorParams
    gcode_move_count: int
    gcode_layer_count: int
    gcode_print_time_s: float
    gcode_distance_mm: float
    gcode_accel_time_fraction: float
    gcode_feature_move_counts: dict[str, int]
    thermal: MotorThermalSoakResult
    regen: RegenBrakingAnalysisResult
    streaming: StreamingSoakResult
    passed: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "passed": self.passed,
            "summary": self.summary,
            "gcode": {
                "move_count": self.gcode_move_count,
                "layer_count": self.gcode_layer_count,
                "print_time_s": round(self.gcode_print_time_s, 2),
                "distance_mm": round(self.gcode_distance_mm, 1),
                "accel_time_fraction": round(self.gcode_accel_time_fraction, 4),
                "feature_move_counts": dict(self.gcode_feature_move_counts),
            },
            "thermal": self.thermal.summary_dict(),
            "regen": self.regen.summary_dict(),
            "streaming": self.streaming.to_dict(),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def _resolve_motor_and_name(
    spec_or_params: Any,
    *,
    evaluate_masses: bool = True,
) -> tuple[str, SoakMotorParams, float, float]:
    """Resolve (printer_name, SoakMotorParams, f_x_hz, f_y_hz) from YAML path, Spec, or Params."""
    f_x_hz = 180.6
    f_y_hz = 114.6

    if spec_or_params is None:
        return "Dual-Ouroboros Trident 300 (Default)", SoakMotorParams(), f_x_hz, f_y_hz

    if isinstance(spec_or_params, SoakMotorParams):
        return spec_or_params.name, spec_or_params, f_x_hz, f_y_hz

    if isinstance(spec_or_params, (str, pathlib.Path)):
        from printsim.schema.printer import PrinterSpec

        spec = PrinterSpec.from_yaml(pathlib.Path(spec_or_params))
        motor = SoakMotorParams.from_printer_spec(spec, evaluate_masses=evaluate_masses)
        return str(spec.name), motor, f_x_hz, f_y_hz

    if hasattr(spec_or_params, "kinematics") and hasattr(spec_or_params, "gantry"):
        motor = SoakMotorParams.from_printer_spec(spec_or_params, evaluate_masses=evaluate_masses)
        return str(getattr(spec_or_params, "name", "PrinterSpec")), motor, f_x_hz, f_y_hz

    if hasattr(spec_or_params, "kt_peak_nm_per_a") and hasattr(spec_or_params, "m_y_kg"):
        motor = SoakMotorParams.from_plant_params(spec_or_params)
        f_x_hz = float(getattr(spec_or_params, "f_x_hz", f_x_hz))
        f_y_hz = float(getattr(spec_or_params, "f_y_hz", f_y_hz))
        return str(spec_or_params.name), motor, f_x_hz, f_y_hz

    raise TypeError(f"Unsupported spec_or_params type: {type(spec_or_params)!r}")


def run_print_soak(
    spec_or_params: Any = None,
    *,
    config: PrintSoakConfig | None = None,
    kalico_repo: str | pathlib.Path | None = None,
    run_klippy_batch_check: bool = False,
    evaluate_masses: bool = True,
) -> PrintSoakReport:
    """Execute the full long-duration print soak suite.

    Runs:
      1. Multi-layer >= 10,000-move high-speed G-code generation & CoreXY planning
      2. 60-minute motor winding 2-node thermal soak in a 60 °C chamber
      3. 48 V bus regenerative braking spike sweep & Go/No-Go hardware recommendation
      4. 10,000-move streaming soak through real Kalico extras (+ optional klippy batch)
    """
    cfg = config or PrintSoakConfig()
    printer_name, motor, f_x_hz, f_y_hz = _resolve_motor_and_name(
        spec_or_params, evaluate_masses=evaluate_masses
    )

    program = generate_soak_gcode(cfg)
    duty = extract_motor_duty_cycle(program, motor, cfg)
    thermal = simulate_motor_thermal_soak(
        motor,
        cfg,
        i_rms_series_a=duty.i_rms_profile_a,
        core_loss_series_w=duty.core_loss_profile_w,
        t_s=duty.t_thermal_s,
        i_rms_belt_a_a=duty.i_rms_belt_a_a,
        i_rms_belt_b_a=duty.i_rms_belt_b_a,
    )
    regen = analyze_regen_braking(
        motor,
        cfg,
        hot_r_phase_ohm=thermal.peak_r_phase_ohm,
        gcode_peak_regen_power_w=duty.peak_regen_power_w_in_gcode,
        gcode_peak_regen_energy_j=duty.peak_regen_energy_j_in_gcode,
    )
    streaming = run_streaming_soak(
        program,
        cfg,
        kalico_repo=kalico_repo,
        run_klippy_batch_check=run_klippy_batch_check,
        f_x_hz=f_x_hz,
        f_y_hz=f_y_hz,
    )

    passed = thermal.passed and (regen.verdict != "NO_GO") and streaming.passed
    summary = (
        f"PrintSoak {'PASS' if passed else 'FAIL'} ({printer_name}): "
        f"thermal={thermal.verdict} (T_w={thermal.peak_winding_temp_c:.1f}°C), "
        f"regen={regen.verdict} (V_pk={regen.nominal_v_peak_v:.2f}V @ "
        f"{regen.nominal_c_bus_uf:.0f}uF), "
        f"stream={'PASS' if streaming.passed else 'FAIL'} ({streaming.moves_processed:,} moves)"
    )

    return PrintSoakReport(
        printer_name=printer_name,
        config=cfg,
        motor=motor,
        gcode_move_count=program.move_count,
        gcode_layer_count=program.layer_count,
        gcode_print_time_s=program.total_print_time_s,
        gcode_distance_mm=program.total_distance_mm,
        gcode_accel_time_fraction=program.accel_time_fraction,
        gcode_feature_move_counts=program.feature_move_counts,
        thermal=thermal,
        regen=regen,
        streaming=streaming,
        passed=passed,
        summary=summary,
    )

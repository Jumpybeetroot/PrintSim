"""Coupled electro-mechanical LPV state-space & workspace FRF maps (strict SI internally).

References
----------
- Acarnley, P. P. (2002), *Stepping Motors: A Guide to Theory and Practice* (4th ed., IET):
  electromagnetic stiffness `K_em = p * T_hold * eta_V` and mid-band negative electrical damping.
- Leenhouts, A. C. (1991), *The Art and Practice of Step Motor Control*: L/R current-lag damping
  roll-off at mid-band stepping frequencies.
- Gerbert, B. G. (1972) & Ernst, J. (1965) via `printsim.fea.components`: belt cord crimp/sag
  `belt_effective_ea_n`, tooth-mesh `gerbert_tooth_mesh_stiffness_n_m`, idler/bearing flex, and
  Gantry bracket compliance `compute_bracket_stiffness_n_per_m`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
import itertools
from typing import TYPE_CHECKING, Literal

import numpy as np

from printsim.fea.components import (
    belt_effective_ea_n,
    gerbert_tooth_mesh_stiffness_n_m,
    idler_shaft_and_bearing_stiffness,
    operating_belt,
)
from printsim.fea.kalico_features import IMU_ACTIVE_DAMPING_DELTA_ZETA, PIN_ROTOR_MOTOR_STIFFNESS_MULT
from printsim.fea.klipper_shaper import (
    DEFAULT_SHAPER_DAMPING_RATIO,
    INVERSE_MODEL_SHAPER_NAMES,
    biquad_notch_params_from_db_q,
    compute_vfa_forcing_harmonics,
    get_shaper_pulses,
    resolve_shaper_ei_defs,
)
from printsim.fea.modal_damping import belt_damping_breakdown
from printsim.kinematics.solvers import (
    compute_bracket_stiffness_n_per_m,
    compute_drive_stiffness_details_n_per_m,
)
from printsim.schema import get_material

if TYPE_CHECKING:
    from collections.abc import Callable

    from printsim.fea.modal import ModalResult
    from printsim.geometry.builder import AssemblyModel
    from printsim.schema.printer import StepperSpec


_UNSET_CFG = object()

# FOC cascade defaults. Velocity and current loop: the TMC4671 auto-tune defaults
# (`velocity_bandwidth` 450 Hz, `current_bandwidth` 1200 Hz) of andrewmcgr/tmc-4671, the driver Kalico
# vendors. Its velocity P is `omega_bw * (J_motor + J_load) / (npoles * kt)`, the same rigid-body sizing
# as `_stepper_em_params`. Kalico's firmware-in-the-loop simulator (`scripts/sim_awd_corexy.py`, fixed
# velocity P of 16 LSB/rpm) sits at an equivalent 370-530 Hz on the machines it runs. Position loop:
# 25 Hz, the bandwidth every suite of that simulator uses (`MACHINE_POS_BW_HZ`); the driver's own
# default is 100 Hz.
FOC_DEFAULT_VEL_BW_HZ = 450.0
FOC_DEFAULT_POS_BW_HZ = 25.0
FOC_DEFAULT_CURR_BW_HZ = 1200.0
FOC_MIN_PHASE_MARGIN_DEG = 35.0
FOC_MIN_GAIN_MARGIN_DB = 8.0


@dataclass(init=False)
class DriveControlConfig:
    """Motor drive topology & control-loop bandwidth configuration."""

    drive_type: Literal["open_loop_stepper", "closed_loop_stepper", "foc_servo"] = "open_loop_stepper"
    servo_vel_bw_hz: float = FOC_DEFAULT_VEL_BW_HZ
    servo_pos_bw_hz: float = FOC_DEFAULT_POS_BW_HZ
    servo_curr_bw_hz: float = FOC_DEFAULT_CURR_BW_HZ
    encoder_ppr: int = 4000
    notch_filter_hz: float | None = None
    notch_zeta_zero: float = 0.03
    notch_zeta_pole: float = 0.35
    notch_depth_db: float = 12.0
    notch_q: float = 1.75
    awd_sync_mode: str = "none"
    awd_equalizer_bw_hz: float = 2.0
    pin_rotor_ff: bool = False
    toolhead_imu_active_damping: bool = False
    mode_space_torque_ff: bool = False
    phase_correction_enabled: bool = False
    mslut_h4_tuned: bool = False
    servo_vel_integrator: bool = False
    servo_vel_i_alpha: float = 0.0

    def __init__(
        self,
        drive_type: Literal["open_loop_stepper", "closed_loop_stepper", "foc_servo"] = "open_loop_stepper",
        servo_vel_bw_hz: float = FOC_DEFAULT_VEL_BW_HZ,
        servo_pos_bw_hz: float = FOC_DEFAULT_POS_BW_HZ,
        notch_filter_hz: float | None = None,
        notch_zeta_zero: float | object = _UNSET_CFG,
        notch_zeta_pole: float | object = _UNSET_CFG,
        notch_depth_db: float | object = _UNSET_CFG,
        notch_q: float | object = _UNSET_CFG,
        awd_sync_mode: str = "none",
        awd_equalizer_bw_hz: float = 2.0,
        pin_rotor_ff: bool = False,
        toolhead_imu_active_damping: bool = False,
        mode_space_torque_ff: bool = False,
        servo_curr_bw_hz: float = FOC_DEFAULT_CURR_BW_HZ,
        encoder_ppr: int = 4000,
        phase_correction_enabled: bool = False,
        mslut_h4_tuned: bool = False,
        servo_vel_integrator: bool = False,
        servo_vel_i_alpha: float = 0.0,
    ) -> None:
        self.drive_type = drive_type
        self.servo_vel_bw_hz = float(servo_vel_bw_hz)
        self.servo_pos_bw_hz = float(servo_pos_bw_hz)
        self.servo_curr_bw_hz = max(float(servo_curr_bw_hz), 50.0)
        self.encoder_ppr = max(int(encoder_ppr), 200)
        self.notch_filter_hz = notch_filter_hz
        has_db_q = (notch_depth_db is not _UNSET_CFG) or (notch_q is not _UNSET_CFG)
        has_zeta = (notch_zeta_zero is not _UNSET_CFG) or (notch_zeta_pole is not _UNSET_CFG)
        self.notch_zeta_zero = 0.03 if notch_zeta_zero is _UNSET_CFG else float(notch_zeta_zero)  # type: ignore[arg-type]
        self.notch_zeta_pole = 0.35 if notch_zeta_pole is _UNSET_CFG else float(notch_zeta_pole)  # type: ignore[arg-type]
        self.notch_depth_db = 12.0 if notch_depth_db is _UNSET_CFG else float(notch_depth_db)  # type: ignore[arg-type]
        self.notch_q = 1.75 if notch_q is _UNSET_CFG else float(notch_q)  # type: ignore[arg-type]
        self._use_db_q_notch = bool(has_db_q and not has_zeta)
        self.awd_sync_mode = str(awd_sync_mode)
        self.awd_equalizer_bw_hz = float(awd_equalizer_bw_hz)
        self.pin_rotor_ff = bool(pin_rotor_ff)
        self.toolhead_imu_active_damping = bool(toolhead_imu_active_damping)
        self.mode_space_torque_ff = bool(mode_space_torque_ff)
        self.phase_correction_enabled = bool(phase_correction_enabled)
        self.mslut_h4_tuned = bool(mslut_h4_tuned)
        self.servo_vel_integrator = bool(servo_vel_integrator)
        self.servo_vel_i_alpha = min(max(float(servo_vel_i_alpha), 0.0), 0.99)


@dataclass
class CoupledMechatronicsModel:
    """Coupled continuous-time LPV state-space `(A, B, C_noz, D)` and modal/FRF metrics."""

    A: np.ndarray
    B: np.ndarray
    C_noz: np.ndarray
    D: np.ndarray
    n_mot: int
    m_struct: int
    u_rel: float
    v_rel: float
    drive_cfg: DriveControlConfig
    k_belt_cart: np.ndarray
    k_A_n_m: float
    k_B_n_m: float
    k_em_per_motor_n_m: float
    b_em_per_motor_ns_m: float
    reflected_rotor_mass_per_motor_g: float
    reflected_rotor_mass_g: float
    coupled_freq_x_hz: float
    coupled_freq_y_hz: float
    coupled_damping_x: float
    coupled_damping_y: float
    mode_freqs_hz: list[float]
    mode_dampings: list[float]
    freqs_hz: np.ndarray
    H_frf: np.ndarray
    xy_cross_coupling_pct: float
    midband_instability_risk: bool
    T_cart: np.ndarray | None = None
    k_em_per_motor_arr: np.ndarray | None = None
    b_em_per_motor_arr: np.ndarray | None = None
    foc_phase_margin_deg: float | None = None
    foc_gain_margin_db: float | None = None
    foc_vector_margin: float | None = None
    foc_gain_crossover_hz: float | None = None
    foc_stability_risk: bool = False

    @property
    def state_dim(self) -> int:
        return int(self.A.shape[0])

    def evaluate_frf(self, freqs_hz: np.ndarray) -> np.ndarray:
        """Compute exact MIMO transfer matrix H(jw) = C (jwI - A)^(-1) B + D."""
        return _eval_mimo_frf(self.A, self.B, self.C_noz, self.D, freqs_hz)

    def to_dict(self) -> dict:
        return {
            "drive_type": self.drive_cfg.drive_type,
            "state_dim": self.state_dim,
            "n_mot": self.n_mot,
            "m_struct": self.m_struct,
            "u_rel": round(float(self.u_rel), 3),
            "v_rel": round(float(self.v_rel), 3),
            "k_A_n_per_mm": round(float(self.k_A_n_m) * 1e-3, 2),
            "k_B_n_per_mm": round(float(self.k_B_n_m) * 1e-3, 2),
            "k_em_per_motor_n_per_mm": round(float(self.k_em_per_motor_n_m) * 1e-3, 2),
            "b_em_per_motor_ns_m": round(float(self.b_em_per_motor_ns_m), 3),
            "reflected_rotor_mass_per_motor_g": round(float(self.reflected_rotor_mass_per_motor_g), 2),
            "reflected_rotor_mass_g": round(float(self.reflected_rotor_mass_g), 2),
            "coupled_freq_x_hz": round(float(self.coupled_freq_x_hz), 2),
            "coupled_freq_y_hz": round(float(self.coupled_freq_y_hz), 2),
            "coupled_damping_x": round(float(self.coupled_damping_x), 4),
            "coupled_damping_y": round(float(self.coupled_damping_y), 4),
            "mode_freqs_hz": [round(float(f), 2) for f in self.mode_freqs_hz],
            "xy_cross_coupling_pct": round(float(self.xy_cross_coupling_pct), 2),
            "midband_instability_risk": bool(self.midband_instability_risk),
            "foc_stability_risk": bool(self.foc_stability_risk),
            "foc_phase_margin_deg": (
                round(float(self.foc_phase_margin_deg), 2)
                if self.foc_phase_margin_deg is not None and math.isfinite(self.foc_phase_margin_deg)
                else None
            ),
            "foc_gain_margin_db": (
                round(float(self.foc_gain_margin_db), 2)
                if self.foc_gain_margin_db is not None and math.isfinite(self.foc_gain_margin_db)
                else None
            ),
            "foc_vector_margin": (
                round(float(self.foc_vector_margin), 4)
                if self.foc_vector_margin is not None and math.isfinite(self.foc_vector_margin)
                else None
            ),
            "foc_gain_crossover_hz": (
                round(float(self.foc_gain_crossover_hz), 1)
                if self.foc_gain_crossover_hz is not None and math.isfinite(self.foc_gain_crossover_hz)
                else None
            ),
        }


@dataclass
class WorkspaceFRFMap:
    """Position-dependent 2D workspace natural-frequency & cross-coupling map."""

    grid_n: int
    u_coords: list[float]
    v_coords: list[float]
    freq_x_grid_hz: list[list[float]]
    freq_y_grid_hz: list[list[float]]
    min_axis_freq_grid_hz: list[list[float]]
    xy_cross_coupling_grid_pct: list[list[float]]
    center_freq_hz: float
    min_freq_hz: float
    max_freq_hz: float
    worst_corner_drop_pct: float
    max_cross_coupling_pct: float
    reflected_rotor_mass_g: float
    drive_type: str
    midband_instability_risk: bool
    is_spatial_spread_pct: float = 0.0
    foc_min_phase_margin_deg: float | None = None
    foc_min_gain_margin_db: float | None = None
    foc_stability_risk: bool = False

    def to_dict(self) -> dict:
        return {
            "grid_n": int(self.grid_n),
            "u_coords": [round(float(u), 3) for u in self.u_coords],
            "v_coords": [round(float(v), 3) for v in self.v_coords],
            "freq_x_grid_hz": [[round(float(val), 2) for val in row] for row in self.freq_x_grid_hz],
            "freq_y_grid_hz": [[round(float(val), 2) for val in row] for row in self.freq_y_grid_hz],
            "min_axis_freq_grid_hz": [
                [round(float(val), 2) for val in row] for row in self.min_axis_freq_grid_hz
            ],
            "xy_cross_coupling_grid_pct": [
                [round(float(val), 2) for val in row] for row in self.xy_cross_coupling_grid_pct
            ],
            "center_freq_hz": round(float(self.center_freq_hz), 2),
            "min_freq_hz": round(float(self.min_freq_hz), 2),
            "max_freq_hz": round(float(self.max_freq_hz), 2),
            "worst_corner_drop_pct": round(float(self.worst_corner_drop_pct), 2),
            "is_spatial_spread_pct": round(float(self.is_spatial_spread_pct), 2),
            "max_cross_coupling_pct": round(float(self.max_cross_coupling_pct), 2),
            "reflected_rotor_mass_g": round(float(self.reflected_rotor_mass_g), 2),
            "drive_type": self.drive_type,
            "midband_instability_risk": bool(self.midband_instability_risk),
            "foc_stability_risk": bool(self.foc_stability_risk),
            "foc_min_phase_margin_deg": (
                round(float(self.foc_min_phase_margin_deg), 2)
                if self.foc_min_phase_margin_deg is not None and math.isfinite(self.foc_min_phase_margin_deg)
                else None
            ),
            "foc_min_gain_margin_db": (
                round(float(self.foc_min_gain_margin_db), 2)
                if self.foc_min_gain_margin_db is not None and math.isfinite(self.foc_min_gain_margin_db)
                else None
            ),
        }


def _xy_coordinates_m(assembly: AssemblyModel, u_rel: float, v_rel: float) -> tuple[float, float, float, float]:
    """Map normalized workspace `(u_rel, v_rel) in [0, 1]^2` to gantry frame `(x, y, w_g, d_g)` in meters."""
    spec = assembly.spec
    w_g = max(spec.frame.width_mm * 1e-3, 0.12)
    d_g = max(spec.frame.depth_mm * 1e-3, 0.12)
    bx = max(spec.kinematics.build_volume_mm[0] * 1e-3, 0.05)
    by = max(spec.kinematics.build_volume_mm[1] * 1e-3, 0.05)
    orig_x = max(0.5 * (w_g - bx), 0.03)
    orig_y = max(0.5 * (d_g - by), 0.03)
    u = float(np.clip(u_rel, 0.0, 1.0))
    v = float(np.clip(v_rel, 0.0, 1.0))
    x = min(max(orig_x + u * bx, 0.03), max(w_g - 0.03, 0.04))
    y = min(max(orig_y + v * by, 0.03), max(d_g - 0.03, 0.04))
    return x, y, w_g, d_g


_MISMATCH_SCALES_ATTR = "_printsim_belt_mismatch_scales"


def _mismatch_scales_cached(assembly: AssemblyModel) -> tuple[float, float]:
    """`gantry_racking.mismatch_branch_scales`, computed once per assembly (exactly (1, 1) when matched)."""
    eff_mis = float(assembly.spec.effective_belt_tension_mismatch_pct)
    if eff_mis <= 0.0 or assembly.spec.architecture != "corexy":
        return 1.0, 1.0
    held = getattr(assembly, _MISMATCH_SCALES_ATTR, None)
    key = eff_mis
    if held is not None and held[0] == key:
        return held[1]
    from printsim.fea.gantry_racking import mismatch_branch_scales

    scales = mismatch_branch_scales(assembly)
    object.__setattr__(assembly, _MISMATCH_SCALES_ATTR, (key, scales))
    return scales


def _corexy_branch_details(
    assembly: AssemblyModel,
    u_rel: float,
    v_rel: float,
) -> dict[str, object]:
    """Compute exact position-dependent belt branch stiffnesses unified with canonical solvers.py."""
    spec = assembly.spec
    det_x = compute_drive_stiffness_details_n_per_m(assembly, axis="X", u_rel=u_rel, v_rel=v_rel)
    k_bkt_total = float(det_x["k_bracket_n_m"])

    if spec.architecture == "corexy":
        is_awd = spec.gantry.drive_mode == "awd"
        k_bkt_loop = 0.5 * k_bkt_total
        # A/B tension mismatch: each belt at the stiffness of its own tension (1, 1 when matched)
        s_a, s_b = _mismatch_scales_cached(assembly)
        if is_awd:
            kb_a1, kb_a2, kb_b1, kb_b2 = det_x["branch_stiffnesses_n_m"]  # type: ignore[misc]
            if (s_a, s_b) != (1.0, 1.0):
                kb_a1, kb_a2, kb_b1, kb_b2 = kb_a1 * s_a, kb_a2 * s_a, kb_b1 * s_b, kb_b2 * s_b

            def _apply_bkt_awd(kb1: float, kb2: float) -> tuple[float, float, float]:
                k_sum = float(kb1) + float(kb2)
                k_loop = 1.0 / (1.0 / max(k_sum, 1e-9) + 1.0 / max(k_bkt_loop, 1e-9))
                frac1 = float(kb1) / max(k_sum, 1e-12)
                return k_loop * frac1, k_loop * (1.0 - frac1), k_loop

            k_a1, k_a2, k_a = _apply_bkt_awd(kb_a1, kb_a2)
            k_b1, k_b2, k_b = _apply_bkt_awd(kb_b1, kb_b2)
            k_cart = np.array([[k_a + k_b, k_a - k_b], [k_a - k_b, k_a + k_b]], dtype=float)
            return {
                "arch": "corexy_awd",
                "k_cart": k_cart,
                "k_A": k_a,
                "k_B": k_b,
                "branches": (k_a1, k_a2, k_b1, k_b2),
                "details_x": det_x,
                "details_y": det_x,
            }

        k_a_belt = float(det_x["k_A_n_m"])
        k_b_belt = float(det_x["k_B_n_m"])
        if (s_a, s_b) != (1.0, 1.0):
            k_a_belt, k_b_belt = k_a_belt * s_a, k_b_belt * s_b
        k_a = 1.0 / (1.0 / max(k_a_belt, 1e-9) + 1.0 / max(k_bkt_loop, 1e-9))
        k_b = 1.0 / (1.0 / max(k_b_belt, 1e-9) + 1.0 / max(k_bkt_loop, 1e-9))
        k_cart = np.array([[k_a + k_b, k_a - k_b], [k_a - k_b, k_a + k_b]], dtype=float)
        return {
            "arch": "corexy_2wd",
            "k_cart": k_cart,
            "k_A": k_a,
            "k_B": k_b,
            "branches": (k_a, k_b),
            "details_x": det_x,
            "details_y": det_x,
        }

    if spec.architecture in ("cartesian_bedslinger", "box_cartesian"):
        det_y = compute_drive_stiffness_details_n_per_m(assembly, axis="Y", u_rel=u_rel, v_rel=v_rel)
        k_x = 1.0 / (1.0 / max(float(det_x["k_belt_subsystem_n_m"]), 1e-9) + 1.0 / max(k_bkt_total, 1e-9))
        k_y = 1.0 / (1.0 / max(float(det_y["k_belt_subsystem_n_m"]), 1e-9) + 1.0 / max(float(det_y["k_bracket_n_m"]), 1e-9))
        return {
            "arch": "cartesian",
            "belt_masses": (det_x["belt_moving_mass_kg"], det_y["belt_moving_mass_kg"]),
            "k_cart": np.diag([k_x, k_y]),
            "k_A": k_x,
            "k_B": k_y,
            "branches": (k_x, k_y),
            "details_x": det_x,
            "details_y": det_y,
        }

    # Delta: 3 vertical tower belts acting through effector Jacobian
    x, y, w_g, d_g = _xy_coordinates_m(assembly, u_rel, v_rel)
    k_belt_base = 1.0 / (
        1.0 / max(float(det_x["k_belt_subsystem_n_m"]), 1e-9)
        + 1.0 / max(k_bkt_total, 1e-9)
    )
    # Mild geometric modulation from effector radial offset from center
    r_eff = math.hypot(x - 0.5 * w_g, y - 0.5 * d_g)
    r_max = max(spec.kinematics.delta_radius_mm * 1e-3, 0.10)
    mod = 1.0 - 0.12 * min(1.0, (r_eff / r_max) ** 2)
    k_diag = k_belt_base * mod
    return {
        "arch": "delta",
        "k_cart": np.diag([k_diag, k_diag]),
        "k_A": k_diag,
        "k_B": k_diag,
        "branches": (k_diag, k_diag, k_diag),
        "details_x": det_x,
        "details_y": det_x,
    }


def corexy_belt_span_stiffness_matrix(
    assembly: AssemblyModel,
    u_rel: float = 0.5,
    v_rel: float = 0.5,
) -> tuple[np.ndarray, float, float]:
    """Return position-dependent Cartesian belt stiffness `K_cart(u, v)` and `(k_A, k_B)` (N/m)."""
    info = _corexy_branch_details(assembly, u_rel, v_rel)
    k_cart = info["k_cart"]
    return k_cart, float(info["k_A"]), float(info["k_B"])  # type: ignore[return-value]


def _estimate_structural_modal_params(
    assembly: AssemblyModel,
    modal_result: ModalResult,
    omega_x_override_hz: float | None = None,
    omega_y_override_hz: float | None = None,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Return `(f_sx_hz, f_sy_hz, zeta_sx, zeta_sy, m_fx_kg, m_fy_kg, m_cx_kg, m_cy_kg)`."""
    m_cx = max(float(assembly.x_moving_mass_kg), 0.05)
    m_cy = max(float(assembly.y_moving_mass_kg), 0.05)

    base_fx = (
        float(modal_result.shaper_x.structural_freq_hz)
        if modal_result.shaper_x and modal_result.shaper_x.structural_freq_hz > 0.0
        else max(float(modal_result.fundamental_freq_hz), 15.0)
    )
    base_fy = (
        float(modal_result.shaper_y.structural_freq_hz)
        if modal_result.shaper_y and modal_result.shaper_y.structural_freq_hz > 0.0
        else max(float(modal_result.fundamental_freq_hz), 15.0)
    )
    f_sx = float(omega_x_override_hz) if omega_x_override_hz is not None else base_fx
    f_sy = float(omega_y_override_hz) if omega_y_override_hz is not None else base_fy

    # Per-axis structural MSE damping (structure-only, excluding mount/feet increment):
    # prefer explicit per-axis ModalResult fields, then shaper-graph secondary damping (which
    # carries struct_zeta_x/y), then structural_psd_damping_ratio, then frame_damping_ratio.
    z_psd = float(getattr(modal_result, "structural_psd_damping_ratio", 0.0) or 0.0)
    z_fallback = (
        z_psd
        if z_psd > 0.0
        else float(
            getattr(modal_result, "frame_damping_ratio", assembly.frame_damping_ratio)
            or assembly.frame_damping_ratio
        )
    )

    def _resolve_axis_struct_zeta(attr_name: str, graph_attr: str) -> float:
        direct = getattr(modal_result, attr_name, None)
        if direct is not None and float(direct) > 0.0:
            val = float(direct)
        else:
            graph = getattr(modal_result, graph_attr, None)
            fit_inputs = getattr(graph, "fit_inputs", None) if graph is not None else None
            sec_z = fit_inputs.get("psd_damping_secondary") if isinstance(fit_inputs, dict) else None
            val = float(sec_z) if (sec_z is not None and float(sec_z) > 0.0) else z_fallback
        return float(np.clip(val, 0.002, 0.25))

    zeta_sx = _resolve_axis_struct_zeta("structural_damping_x_ratio", "shaper_graph_x")
    zeta_sy = _resolve_axis_struct_zeta("structural_damping_y_ratio", "shaper_graph_y")

    # Effective frame-only participating mass m_f (excluding moving carriage mass m_c)
    frame_mass = max(float(assembly.frame_mass_kg), 0.5)
    m_fx = 0.22 * frame_mass + 0.15
    m_fy = 0.24 * frame_mass + 0.15

    if modal_result.modes:
        nmap = assembly.node_map
        moving_ids = {
            assembly.toolhead_node_id,
            assembly.toolhead_mount_base_node_id,
            assembly.toolhead_cog_node_id,
            assembly.nozzle_node_id,
        }
        noz_id = assembly.nozzle_node_id if assembly.nozzle_node_id in nmap else assembly.toolhead_node_id
        for axis_tag, target_f, set_x in (("X", base_fx, True), ("Y", base_fy, False)):
            best_mode = max(
                modal_result.modes,
                key=lambda md: (
                    md.x_axis_share_pct if axis_tag == "X" else md.y_axis_share_pct,
                    1.0 if md.excited_axis in (axis_tag, "XY") else 0.0,
                    -abs(md.frequency_hz - target_f),
                ),
            )
            if best_mode.nodal_vectors and noz_id in best_mode.nodal_vectors:
                v_noz = np.asarray(best_mode.nodal_vectors[noz_id], dtype=float)
                amp_noz_sq = max(float(np.dot(v_noz, v_noz)), 1e-6)
                m_part = 0.0
                for nid, vec in best_mode.nodal_vectors.items():
                    if nid in moving_ids or nid not in nmap:
                        continue
                    v_arr = np.asarray(vec, dtype=float)
                    m_part += nmap[nid].lumped_mass_kg * float(np.dot(v_arr, v_arr)) / amp_noz_sq
                # Add distributed frame beam inertia participation (~20% of frame_mass)
                m_est = max(0.20 * m_cx, min(2.0 * frame_mass, m_part + 0.18 * frame_mass))
                if set_x:
                    m_fx = m_est
                else:
                    m_fy = m_est

    # Match the FE quasi-static structural stiffness k_fe = m_mov * (2*pi*f_eff)^2 / s_frame
    # seen in series with the drive train (consistent with modal.py / modal_damping.py).
    # Using the lowest whole-frame rocking eigenfrequency directly with an underestimated lumped
    # nodal mass previously made k_s 2-3x too soft on unbraced frames/deltas (splitting the drive
    # mode into a spurious lightly damped frame mode) and 4-10x too stiff on braced frames.
    for sh, mc, f_base, override_f, is_x in (
        (modal_result.shaper_x, m_cx, base_fx, omega_x_override_hz, True),
        (modal_result.shaper_y, m_cy, base_fy, omega_y_override_hz, False),
    ):
        if sh is None or sh.effective_freq_hz <= 0.0:
            continue
        s_frame = float((sh.compliance_share_pct or {}).get("frame", 0.0)) / 100.0
        if s_frame <= 0.005:
            continue
        m_mov = float(getattr(sh, "moving_mass_kg", mc) or mc)
        k_fe = (m_mov * ((2.0 * math.pi * float(sh.effective_freq_hz)) ** 2)) / s_frame
        m_f_loc = max(0.20 * mc, 0.05)
        f_s_eff = math.sqrt(k_fe / max(m_f_loc + mc, 1e-6)) / (2.0 * math.pi)
        if override_f is not None and f_base > 0.0:
            # Preserve workspace span-modulation ratio f_sx_uv / base_fx from compute_workspace_frf_map
            f_s_eff *= float(override_f) / float(f_base)
        if is_x:
            f_sx, m_fx = f_s_eff, m_f_loc
        else:
            f_sy, m_fy = f_s_eff, m_f_loc

    return f_sx, f_sy, zeta_sx, zeta_sy, m_fx, m_fy, m_cx, m_cy


def stepper_em_damping_at_rpm(
    stepper: StepperSpec,
    rpm: float,
    k_theta: float | None = None,
) -> tuple[float, float, float]:
    """Acarnley (2002) & Leenhouts (1991) open-loop stepper rotational damping at `rpm`.

    Returns `(b_rot_raw_nms_rad, zeta_raw, chop_sat)`.
    """
    rpm_f = max(float(rpm), 0.0)
    omega_m = rpm_f * (2.0 * math.pi / 60.0)
    k_th = float(k_theta) if k_theta is not None else stepper.torsional_stiffness_nm_per_rad(rpm=rpm_f)
    j_m = stepper.rotor_inertia_kg_m2
    r_ohm = max(float(stepper.phase_resistance_ohm), 0.05)
    l_h = max(float(stepper.inductance_mh) * 1e-3, 1e-5)
    tau_e = l_h / r_ohm
    omega_e = stepper.pole_pairs * omega_m
    wt = omega_e * tau_e
    eta_v = stepper.dynamic_voltage_efficiency(rpm=rpm_f)
    k_e = stepper.holding_torque_nm / (math.sqrt(2.0) * max(stepper.rated_current_a, 0.1))

    # Mechanical + microstepping hysteresis baseline damping (~5.5% critical)
    b_mech_rot = 2.0 * 0.055 * math.sqrt(max(k_th * j_m, 1e-12))

    # Chopper current-loop saturation (1 - eta_v^2) transitions driver from current-source
    # toward voltage-fed mode where Acarnley negative electrical damping emerges for wt > 1.
    chop_sat = max(0.0, 1.0 - eta_v * eta_v)
    b_bemf_rot = ((k_e**2) / r_ohm) * ((1.0 - wt * wt) / ((1.0 + wt * wt) ** 2)) * (0.40 * chop_sat)
    b_ind_lag_rot = (
        0.14
        * stepper.pole_pairs
        * stepper.effective_holding_torque_nm
        * tau_e
        * (wt / (1.0 + wt * wt))
        * chop_sat
    )
    b_rot_raw = b_mech_rot + b_bemf_rot - b_ind_lag_rot
    zeta_raw = b_rot_raw / max(2.0 * math.sqrt(max(k_th * j_m, 1e-12)), 1e-12)
    return float(b_rot_raw), float(zeta_raw), float(chop_sat)


def _stepper_em_params(
    assembly: AssemblyModel,
    m_ref_1: float,
    m_carriage_per_motor: float,
    drive_cfg: DriveControlConfig,
    axis: str = "X",
) -> tuple[float, float, bool]:
    """Compute `(k_em_per_motor_n_m, b_em_per_motor_ns_m, midband_instability_risk)`."""
    from printsim.fea.capstan import effective_drive_radius_m, effective_motor_inertia_kg_m2

    spec = assembly.spec
    stepper = spec.kinematics.effective_y_stepper if axis == "Y" else spec.kinematics.xy_stepper
    r_p = effective_drive_radius_m(spec, axis)

    # Nominal mid-band operating speed (~35% peak speed, matches kinematics/solvers.py)
    motor_lin_v = (spec.kinematics.max_velocity_mm_s * 1e-3) * (
        1.4142 if spec.architecture == "corexy" else 1.0
    )
    max_rpm = (motor_lin_v / (2.0 * math.pi * r_p)) * 60.0
    rpm_op = max(120.0, 0.35 * max_rpm)

    k_theta = stepper.torsional_stiffness_nm_per_rad(rpm=rpm_op)
    k_em_stepper = k_theta / (r_p**2)

    if drive_cfg.drive_type == "foc_servo":
        # Cascade gains sized the way the TMC4671 auto-tune sizes them: velocity P = omega_v times
        # the total (rotor + load) inertia, position P = omega_p (andrewmcgr/tmc-4671
        # `_calc_velocity_pid` / `_calc_position_pid`, vendored in Kalico). In belt coordinates the
        # velocity gain is a damper b = m_eff omega_v and the cascade a spring k = b omega_p, both on
        # the measured rotor. They act through the current loop (`close_foc_servo_loop`), whose lag
        # is modelled as a state, not as a cut in b. The velocity loop is kept below 0.45x the
        # current loop (the cascade separation the driver's 450 / 1200 Hz defaults respect).
        omega_c = 2.0 * math.pi * max(float(drive_cfg.servo_curr_bw_hz), 50.0)
        omega_v_req = 2.0 * math.pi * max(float(drive_cfg.servo_vel_bw_hz), 10.0)
        omega_v = min(omega_v_req, 0.45 * omega_c)
        omega_p = 2.0 * math.pi * max(float(drive_cfg.servo_pos_bw_hz), 2.0)
        m_eff = m_ref_1 + m_carriage_per_motor
        b_em = m_eff * omega_v
        k_em = b_em * omega_p
        return k_em, b_em, False

    if drive_cfg.drive_type == "closed_loop_stepper":
        # Encoder-locked FOC microstepping suppresses mid-band negative damping & adds velocity damping
        omega_c = 2.0 * math.pi * max(float(drive_cfg.servo_curr_bw_hz), 50.0)
        omega_v = min(2.0 * math.pi * max(float(drive_cfg.servo_vel_bw_hz), 10.0), 0.45 * omega_c)
        k_em = k_em_stepper
        b_em = max(
            0.32 * 2.0 * math.sqrt(k_em * (m_ref_1 + m_carriage_per_motor)),
            0.15 * (m_ref_1 + m_carriage_per_motor) * omega_v,
        )
        return k_em, b_em, False

    # Open-loop stepper: Acarnley (2002) & Leenhouts (1991) speed-dependent electrical damping
    j_m = effective_motor_inertia_kg_m2(spec, stepper, axis)
    b_rot_raw, zeta_raw, _ = stepper_em_damping_at_rpm(stepper, rpm=rpm_op, k_theta=k_theta)
    midband_risk = bool(zeta_raw < 0.015)

    # Enforce tiny positive LTI floor so linearized state-space stays numerically bounded in time domain
    b_rot_floor = 2.0 * 0.005 * math.sqrt(max(k_theta * j_m, 1e-12))
    b_rot_eff = max(b_rot_raw, b_rot_floor)
    b_em = b_rot_eff / (r_p**2)
    return k_em_stepper, b_em, midband_risk


def foc_notch_zetas(cfg: DriveControlConfig) -> tuple[float, float] | None:
    """`(zeta_zero, zeta_pole)` of the configured `BIQUAD_T` notch, or None when none is set."""
    if cfg.notch_filter_hz is None or float(cfg.notch_filter_hz) <= 0.0:
        return None
    if cfg._use_db_q_notch:
        zeta_zero, zeta_pole, _ = biquad_notch_params_from_db_q(cfg.notch_depth_db, cfg.notch_q)
        return float(zeta_zero), float(zeta_pole)
    return float(cfg.notch_zeta_zero), float(cfg.notch_zeta_pole)


def close_foc_servo_loop(
    a_mech: np.ndarray,
    n_dof: int,
    motor_dofs: list[int] | np.ndarray,
    motor_mass_kg: np.ndarray,
    k_servo_n_m: np.ndarray,
    b_servo_ns_m: np.ndarray,
    t_ref: np.ndarray,
    omega_c: float,
    notch: tuple[float, float, float] | None = None,
    vel_integrator_rad_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Close a P-position / P(I)-velocity FOC cascade around each motor of an open mechanical model.

    `a_mech` is the `2 n_dof` mechanical state matrix `[q, q']` with no servo spring or damper on the
    motor DOFs. Each motor `i` (DOF `motor_dofs[i]`, mass `motor_mass_kg[i]`, all in belt
    coordinates) gets the torque command

        tau_i = k_i (r_i - q_i) - b_i q_i' [+ x_{I,i}],   r = t_ref @ u,

    the TMC4671 cascade with the position loop's output as the velocity target (`k_i = b_i omega_p`).
    When ``vel_integrator_rad_s > 0`` (opt-in SIMC ``PID_VELOCITY_I`` with corner frequency
    ``omega_i = (1 - alpha) * omega_v / 4``, matching standalone/Leader TMC4671 auto-tune; zero by
    default to match Kalico's FIL simulator and AWD Follower during ``position_equalizer`` sync),
    each motor adds an integrator state ``x_{I,i}' = omega_i * (k_i (r_i - q_i) - b_i q_i')`` so
    ``tau_i(s) = (1 + omega_i / s) * (k_i (r_i - q_i) - s b_i q_i)``.
    `tau_i` passes the `BIQUAD_T` torque-target filter when `notch = (omega_n, zeta_zero, zeta_pole)`
    is given, `H(s) = (s^2 + 2 zeta_zero omega_n s + omega_n^2) / (s^2 + 2 zeta_pole omega_n s +
    omega_n^2)`, then the current loop, a first-order lag `omega_c / (s + omega_c)`, whose output is the
    force on the rotor.

    Returns `(A, B)`: states `[q, q', z]`, with ``1 + (2 if notch) + (1 if vel_integrator)``
    controller states per motor.
    """
    n_mot = len(motor_dofs)
    n_in = int(t_ref.shape[1])
    omega_i = max(float(vel_integrator_rad_s), 0.0)
    use_vi = omega_i > 0.0
    n_z = 1 + (2 if notch is not None else 0) + (1 if use_vi else 0)
    n_mech = 2 * n_dof
    n = n_mech + n_z * n_mot
    a_cl = np.zeros((n, n), dtype=float)
    a_cl[:n_mech, :n_mech] = a_mech
    b_cl = np.zeros((n, n_in), dtype=float)
    for i, dof in enumerate(motor_dofs):
        dof = int(dof)
        k_i = float(k_servo_n_m[i])
        b_i = float(b_servo_ns_m[i])
        # Proportional velocity-error torque command as a row over states, plus reference input row
        prop_row = np.zeros(n, dtype=float)
        prop_row[dof] = -k_i
        prop_row[n_dof + dof] = -b_i
        prop_in = k_i * t_ref[i, :]
        base = n_mech + n_z * i
        cursor = base
        if use_vi:
            # Velocity-loop integrator state in force units: x_I' = omega_i * (k_i(r-q) - b_i q')
            i_int = cursor
            cursor += 1
            a_cl[i_int, :] += omega_i * prop_row
            b_cl[i_int, :] += omega_i * prop_in
            tau_row = prop_row.copy()
            tau_row[i_int] += 1.0
            tau_in = prop_in
        else:
            tau_row, tau_in = prop_row, prop_in

        if notch is not None:
            omega_n, zeta_zero, zeta_pole = (float(v) for v in notch)
            w1, w2 = cursor, cursor + 1
            cursor += 2
            # w1' = w2, w2' = -omega_n^2 w1 - 2 zeta_pole omega_n w2 + tau
            a_cl[w1, w2] = 1.0
            a_cl[w2, w1] = -(omega_n**2)
            a_cl[w2, w2] = -2.0 * zeta_pole * omega_n
            a_cl[w2, :] += tau_row
            b_cl[w2, :] += tau_in
            # Filter output y = tau + 2 (zeta_zero - zeta_pole) omega_n w2
            y_row = tau_row.copy()
            y_row[w2] += 2.0 * (zeta_zero - zeta_pole) * omega_n
            y_in = tau_in
        else:
            y_row, y_in = tau_row, tau_in
        i_cur = cursor
        # Current loop: i' = omega_c (y - i); the rotor feels F = i
        a_cl[i_cur, :] += float(omega_c) * y_row
        a_cl[i_cur, i_cur] -= float(omega_c)
        b_cl[i_cur, :] += float(omega_c) * y_in
        a_cl[n_dof + dof, i_cur] += 1.0 / float(motor_mass_kg[i])
    return a_cl, b_cl


def compute_foc_loop_stability_margins(
    a_mech: np.ndarray,
    n_dof: int,
    motor_dofs: list[int] | np.ndarray,
    motor_mass_kg: np.ndarray,
    k_servo_n_m: np.ndarray,
    b_servo_ns_m: np.ndarray,
    omega_c: float,
    notch: tuple[float, float, float] | None = None,
    closed_loop_eigvals: np.ndarray | None = None,
    vel_integrator_rad_s: float = 0.0,
) -> dict[str, float | bool | None]:
    """Compute exact MIMO open-loop characteristic-loci gain/phase/vector margins for a FOC cascade.

    Breaks the loop at the motor force inputs of ``close_foc_servo_loop`` and evaluates the
    return-ratio matrix ``L(jw) = H_c(jw) * (diag(k_s) G_q(jw) + diag(b_s) G_v(jw))`` across the
    belt anti-resonance and current-loop crossover band. Characteristic loci ``lambda_k(jw)``
    satisfy ``det(I + L(s)) = prod_k (1 + lambda_k(s)) = 0``, capturing both symmetric (X/Y)
    and antisymmetric (AWD motor-differential) stability margins identically.
    """
    m_dofs = [int(d) for d in motor_dofs]
    n_mot = len(m_dofs)
    if n_mot == 0:
        return {
            "phase_margin_deg": None,
            "gain_margin_db": None,
            "vector_margin": None,
            "gain_crossover_hz": None,
            "stability_risk": False,
        }

    f_curr_hz = max(float(omega_c) / (2.0 * math.pi), 50.0)
    f_hi = max(3.5 * f_curr_hz, 4000.0)
    freqs = np.geomspace(1.0, f_hi, 160, dtype=float)
    if notch is not None:
        f_n = max(float(notch[0]) / (2.0 * math.pi), 2.0)
        extra = np.linspace(max(1.0, 0.7 * f_n), min(f_hi, 1.35 * f_n), 28, dtype=float)
        freqs = np.unique(np.concatenate([freqs, extra]))

    omega = 2.0 * math.pi * freqs
    s_vec = 1j * omega
    n_state = a_mech.shape[0]
    b_m = np.zeros((n_state, n_mot), dtype=float)
    for i, dof in enumerate(m_dofs):
        b_m[n_dof + dof, i] = 1.0 / max(float(motor_mass_kg[i]), 1e-12)

    eye_s = np.eye(n_state, dtype=complex)
    mats = s_vec[:, None, None] * eye_s[None, :, :] - a_mech[None, :, :]
    rhs = np.broadcast_to(b_m[None, :, :].astype(complex), (len(freqs), n_state, n_mot))
    x_sol = np.linalg.solve(mats, rhs)

    k_s = np.asarray(k_servo_n_m, dtype=float)
    b_s = np.asarray(b_servo_ns_m, dtype=float)
    g_q = x_sol[:, m_dofs, :]
    g_v = x_sol[:, [n_dof + d for d in m_dofs], :]
    g_fb = k_s[None, :, None] * g_q + b_s[None, :, None] * g_v

    h_c = float(omega_c) / (s_vec + float(omega_c))
    omega_i = max(float(vel_integrator_rad_s), 0.0)
    if omega_i > 0.0:
        h_c = h_c * (1.0 + omega_i / s_vec)
    if notch is not None:
        w_n, zeta_z, zeta_p = (float(v) for v in notch)
        h_c = h_c * (
            (s_vec * s_vec + 2.0 * zeta_z * w_n * s_vec + w_n * w_n)
            / (s_vec * s_vec + 2.0 * zeta_p * w_n * s_vec + w_n * w_n)
        )

    l_all = h_c[:, None, None] * g_fb
    raw_loci = np.linalg.eigvals(l_all)  # (n_f, n_mot)
    vector_margin = float(np.min(np.abs(1.0 + raw_loci)))

    # Track continuous characteristic-locus branches across frequency via exact assignment (n_mot <= 4).
    tracked = np.empty_like(raw_loci)
    order0 = np.argsort(-np.abs(raw_loci[0]))
    tracked[0] = raw_loci[0, order0]
    if n_mot == 1:
        tracked[:, 0] = raw_loci[:, 0]
    elif n_mot <= 5:
        perms = list(itertools.permutations(range(n_mot)))
        for idx in range(1, len(freqs)):
            prev = tracked[idx - 1]
            cur = raw_loci[idx]
            best_p = min(
                perms,
                key=lambda p: sum(abs(cur[p[k]] - prev[k]) for k in range(n_mot)),
            )
            tracked[idx] = cur[list(best_p)]
    else:
        for idx in range(1, len(freqs)):
            prev = tracked[idx - 1]
            cur = raw_loci[idx]
            remaining = list(range(n_mot))
            for k in range(n_mot):
                pick = min(remaining, key=lambda j: abs(cur[j] - prev[k]))
                tracked[idx, k] = cur[pick]
                remaining.remove(pick)

    pm_min: float | None = None
    gm_min: float | None = None
    f_gc_min: float | None = None
    for k in range(n_mot):
        branch = tracked[:, k]
        mag = np.abs(branch)
        ang = np.angle(branch)
        # Anchor low-frequency phase below 0 rad: free-rotor double integrator sits near -pi
        # (and near -3*pi/2 when velocity PI integration is active).
        if omega_i > 0.0:
            if ang[0] > 0.0:
                ang[0] -= 2.0 * math.pi
        elif ang[0] > 0.5 * math.pi:
            ang[0] -= 2.0 * math.pi
        phase_deg = np.degrees(np.unwrap(ang))

        # Gain crossovers: |lambda_k(jw)| == 1
        d_mag = mag - 1.0
        for j in range(len(freqs) - 1):
            if d_mag[j] == 0.0:
                t = 0.0
            elif d_mag[j] * d_mag[j + 1] < 0.0:
                t = -d_mag[j] / (d_mag[j + 1] - d_mag[j])
            else:
                continue
            phi_gc = float(phase_deg[j] + t * (phase_deg[j + 1] - phase_deg[j]))
            pm = 180.0 + phi_gc
            f_gc = float(freqs[j] + t * (freqs[j + 1] - freqs[j]))
            if pm_min is None or pm < pm_min:
                pm_min = pm
                f_gc_min = f_gc

        # Phase crossovers: phase crosses -180 deg (or odd multiples <= -180 deg).
        # Falling phase (dphi/dw < 0) gives upper GM = -20*log10(|L|); rising phase
        # (dphi/dw > 0, conditionally stable Type-3 PI loop) gives lower GM = +20*log10(|L|).
        for target_deg in (-180.0, -540.0):
            d_ph = phase_deg - target_deg
            for j in range(len(freqs) - 1):
                if d_ph[j] == 0.0:
                    t = 0.0
                elif d_ph[j] * d_ph[j + 1] < 0.0:
                    t = -d_ph[j] / (d_ph[j + 1] - d_ph[j])
                else:
                    continue
                mag_pc = float(mag[j] + t * (mag[j + 1] - mag[j]))
                if mag_pc > 1e-12:
                    rising = (phase_deg[j + 1] - phase_deg[j]) > 0.0
                    gm_db = (20.0 if rising else -20.0) * math.log10(mag_pc)
                    if gm_min is None or gm_db < gm_min:
                        gm_min = gm_db

    unstable = (
        closed_loop_eigvals is not None
        and len(closed_loop_eigvals) > 0
        and bool(np.max(closed_loop_eigvals.real) >= 0.0)
    )
    if gm_min is None and not unstable:
        gm_min = math.inf
    stability_risk = (
        unstable
        or (pm_min is not None and pm_min < FOC_MIN_PHASE_MARGIN_DEG)
        or (gm_min is not None and gm_min < FOC_MIN_GAIN_MARGIN_DB)
    )
    return {
        "phase_margin_deg": pm_min,
        "gain_margin_db": gm_min,
        "vector_margin": vector_margin,
        "gain_crossover_hz": f_gc_min,
        "stability_risk": bool(stability_risk),
    }


def _eval_mimo_frf(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    freqs_hz: np.ndarray,
) -> np.ndarray:
    """Fast vectorized evaluation of H(jw) = C (jwI - A)^(-1) B + D across `freqs_hz`."""
    n = A.shape[0]
    n_f = len(freqs_hz)
    omega = 2.0 * math.pi * np.asarray(freqs_hz, dtype=float)
    eye_n = np.eye(n, dtype=complex)
    # Batch solve (jwI - A) X = B for all frequencies simultaneously
    mats = (1j * omega[:, None, None]) * eye_n[None, :, :] - A[None, :, :]
    rhs = np.broadcast_to(B[None, :, :].astype(complex), (n_f, n, B.shape[1]))
    sol = np.linalg.solve(mats, rhs)
    return np.einsum("ij,fjk->fik", C.astype(complex), sol) + D[None, :, :]


# Corner-wall integration window (s) for ringing displacement energy (~15 mm wall at 250 mm/s).
_CORNER_RINGING_WALL_S = 0.06


def _oscillatory_mode_weights(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
) -> list[tuple[int, float, float, float, float]]:
    """`(eig_index, freq_hz, zeta, x_weight, y_weight)` of every underdamped mode (Im(lambda) > 1 rad/s).

    The weight is the mode's corner-ringing displacement energy along a finite printed wall
    `T_wall` after a velocity-step turn at the nozzle:

        integral_0^{T_wall} (|R| / wn^2 * exp(-zeta * wn * t))^2 dt
        = (|R| / wn^2)^2 * (1 - exp(-2 * zeta * wn * T_wall)) / (2 * zeta * wn),

    with `R` the modal residue of the X (or Y) receptance. For well-damped modes this reduces to
    `|R|^2 / (2 * zeta * wn^5)` while naturally bounding ultra-lightly-damped structural modes
    (e.g. bare aluminum delta towers at `zeta ~ 0.005`) over a physical printed wall.
    """
    v_inv_b = np.linalg.solve(eigvecs, B)
    c_v = C @ eigvecs
    modes: list[tuple[int, float, float, float, float]] = []
    for k_idx, lam in enumerate(eigvals):
        if lam.imag <= 1.0:
            continue
        wn = abs(lam)
        freq_hz = wn / (2.0 * math.pi)
        zeta = max(0.0, min(0.999, -float(lam.real) / max(wn, 1e-12)))
        sigma = max(zeta * wn, 1e-6)
        decay_int = -math.expm1(-2.0 * sigma * _CORNER_RINGING_WALL_S) / (2.0 * sigma)
        inv_wn2 = 1.0 / (max(wn, 1.0) ** 2)
        res_xx = ((abs(c_v[0, k_idx] * v_inv_b[k_idx, 0]) * inv_wn2) ** 2) * decay_int
        res_yy = ((abs(c_v[1, k_idx] * v_inv_b[k_idx, 1]) * inv_wn2) ** 2) * decay_int
        modes.append((k_idx, freq_hz, zeta, res_xx, res_yy))
    return modes


def _coupled_belt_mode_omega(
    k_s: float,
    m_f: float,
    k_belt: float,
    k_em: float,
    m_c: float,
    m_rot: float,
    is_foc_servo: bool,
) -> float:
    """Undamped angular frequency (rad/s) of the belt-energy-dominant mode on one axis.

    Solves the 2-DOF `(rotor, carriage)` drive stiffness (or locked-rotor `k_belt` under high-BW
    FOC velocity control) in series with the 2-DOF `(frame, carriage)` system, returning whichever
    of the two coupled eigenvalues carries the larger belt strain-energy fraction.
    """
    k_b = max(float(k_belt), 1.0)
    m_car = max(float(m_c), 1e-3)
    if is_foc_servo or k_em <= 0.0:
        k_d = k_b
    elif m_rot > 1e-6:
        # Exact lower 2-DOF eigenvalue of rotor (m_rot, k_em) + carriage (m_car, k_b)
        a_r = (k_em + k_b) / m_rot
        b_r = k_b / m_car
        c_r = (k_b * k_b) / (m_rot * m_car)
        disc_r = math.sqrt(max((a_r - b_r) * (a_r - b_r) + 4.0 * c_r, 0.0))
        w2_d = max(0.5 * (a_r + b_r - disc_r), 100.0)
        k_d = m_car * w2_d
    else:
        k_d = 1.0 / (1.0 / k_b + 1.0 / k_em)

    m_fr = max(float(m_f), 1e-3)
    k_fr = max(float(k_s), 1.0)
    a = (k_fr + k_d) / m_fr
    b = k_d / m_car
    c = (k_d * k_d) / (m_fr * m_car)
    disc = math.sqrt(max((a - b) * (a - b) + 4.0 * c, 0.0))
    w2_lo = max(0.5 * (a + b - disc), 100.0)
    w2_hi = max(0.5 * (a + b + disc), 100.0)

    def _belt_energy_share(w2: float) -> float:
        # From (k_d - m_car * w2) * q_c = k_d * q_f => q_f / q_c = 1 - w2 / b
        qf = 1.0 - w2 / max(b, 1e-9)
        eb = k_d * (1.0 - qf) ** 2
        ef = k_fr * qf * qf
        return eb / max(eb + ef, 1e-18)

    w2_belt = w2_lo if _belt_energy_share(w2_lo) >= _belt_energy_share(w2_hi) else w2_hi
    return max(math.sqrt(w2_belt), 10.0)


def _build_belt_damping_matrix(
    E_belt: np.ndarray,
    T_cart: np.ndarray,
    k_branches: np.ndarray,
    beta_x: float,
    beta_y: float,
    arch_kind: str,
    linear_motors: np.ndarray,
) -> np.ndarray:
    """Build SPD belt damping `C_belt = E_belt^T D_belt E_belt` with exact per-axis modal scaling.

    Acts strictly on relative elastic belt extension `E_belt @ q_dot` (identically zero under
    rigid-body constant-velocity motion, preventing phantom steady-state drag in ISO 230-4 ballbar
    simulations). For coupled kinematics (CoreXY 2WD/AWD, Delta), uses the energy-normalized polar
    factor `Q = K_b^{1/2} T_cart K_cart^{-1/2}` (`Q^T Q = I_2`) so pure X and Y belt stretch modes
    receive exact `beta_x = 2*zeta_bx/omega_eff_x` and `beta_y = 2*zeta_by/omega_eff_y` while
    remaining strictly symmetric positive semi-definite even for asymmetric `k_A != k_B` or AWD
    branch lengths `k_A1 != k_A2`.
    """
    n_mot = len(k_branches)
    if arch_kind == "cartesian":
        beta_branch = np.zeros(n_mot, dtype=float)
        for i in range(n_mot):
            if linear_motors[i]:
                beta_branch[i] = 0.0
            elif abs(float(T_cart[i, 0])) >= abs(float(T_cart[i, 1])):
                beta_branch[i] = max(float(beta_x), 0.0)
            else:
                beta_branch[i] = max(float(beta_y), 0.0)
        return E_belt.T @ np.diag(beta_branch * k_branches) @ E_belt

    bx = max(float(beta_x), 0.0)
    by = max(float(beta_y), 0.0)
    k_active = np.where(linear_motors, 0.0, np.maximum(k_branches, 0.0))
    if not np.any(k_active > 0.0):
        return np.zeros((E_belt.shape[1], E_belt.shape[1]), dtype=float)

    kb_sqrt = np.sqrt(k_active)
    V = kb_sqrt[:, None] * T_cart  # (n_mot, 2); V^T V = K_cart
    k_cart_eff = V.T @ V
    w_kc, U_kc = np.linalg.eigh(k_cart_eff)
    kc_inv_sqrt = U_kc @ np.diag(1.0 / np.sqrt(np.maximum(w_kc, 1e-18))) @ U_kc.T
    Q = V @ kc_inv_sqrt  # (n_mot, 2) with Q^T Q = I_2
    beta_perp = 0.5 * (bx + by)
    d_tilde = Q @ np.diag([bx, by]) @ Q.T + beta_perp * (np.eye(n_mot, dtype=float) - Q @ Q.T)
    d_belt = (kb_sqrt[:, None] * d_tilde) * kb_sqrt[None, :]
    d_belt = 0.5 * (d_belt + d_belt.T)
    c_belt = E_belt.T @ d_belt @ E_belt
    return 0.5 * (c_belt + c_belt.T)


def build_coupled_state_space(
    assembly: AssemblyModel,
    modal_result: ModalResult,
    u_rel: float = 0.5,
    v_rel: float = 0.5,
    drive_cfg: DriveControlConfig | None = None,
    omega_x_override_hz: float | None = None,
    omega_y_override_hz: float | None = None,
) -> CoupledMechatronicsModel:
    """Build coupled `(2(N_mot + m_struct))`-state electro-mechanical LPV state-space model."""
    from printsim.fea.capstan import effective_drive_radius_m, effective_motor_inertia_kg_m2

    cfg = drive_cfg or DriveControlConfig()
    spec = assembly.spec
    stepper = spec.kinematics.xy_stepper
    r_p = effective_drive_radius_m(spec, "X")

    m_ref_1 = effective_motor_inertia_kg_m2(spec, stepper, "X") / (r_p**2)
    f_sx, f_sy, zeta_sx, zeta_sy, m_fx, m_fy, m_cx, m_cy = _estimate_structural_modal_params(
        assembly,
        modal_result,
        omega_x_override_hz=omega_x_override_hz,
        omega_y_override_hz=omega_y_override_hz,
    )

    branch_info = _corexy_branch_details(assembly, u_rel, v_rel)
    arch_kind = str(branch_info["arch"])
    k_cart = np.asarray(branch_info["k_cart"], dtype=float)
    k_a = float(branch_info["k_A"])
    k_b = float(branch_info["k_B"])
    branches = branch_info["branches"]

    # Belt coupling matrix T_cart (n_mot x 2) and branch stiffnesses first so Delta Jacobian
    # j_norm is available for motor load sizing, reflected rotor mass, and active damping.
    j_norm = 1.0
    if arch_kind == "corexy_awd":
        n_mot = 4
        T_cart = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [1.0, -1.0]], dtype=float)
        k_branches = np.array(branches, dtype=float)
        m_car_per_mot = (m_cx + m_cy) / (2.0 * n_mot)
        reflected_per_axis = 4.0 * m_ref_1
        k_em_1, b_em_1, midband_risk = _stepper_em_params(assembly, m_ref_1, m_car_per_mot, cfg)
        k_em_arr = np.full(n_mot, k_em_1, dtype=float)
        b_em_arr = np.full(n_mot, b_em_1, dtype=float)
    elif arch_kind == "corexy_2wd":
        n_mot = 2
        T_cart = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float)
        k_branches = np.array(branches, dtype=float)
        m_car_per_mot = (m_cx + m_cy) / (2.0 * n_mot)
        reflected_per_axis = 2.0 * m_ref_1
        k_em_1, b_em_1, midband_risk = _stepper_em_params(assembly, m_ref_1, m_car_per_mot, cfg)
        k_em_arr = np.full(n_mot, k_em_1, dtype=float)
        b_em_arr = np.full(n_mot, b_em_1, dtype=float)
    elif arch_kind == "cartesian":
        # Parallel actuators share a branch and its translating load. Keep each
        # actuator coordinate so its own spring, inertia and controller are observable.
        box = spec.architecture == "box_cartesian"
        loops = np.array([1, 2 if box else 1])
        linear_axes = np.array([spec.uses_linear_motor(axis) for axis in ("X", "Y")])
        opposed = box and spec.gantry.drive_mode == "awd"
        counts = loops * np.where(linear_axes, 1, 2 if opposed else 1)
        T_cart = np.repeat(np.eye(2), counts, axis=0)
        n_mot = int(counts.sum())
        k_branches = np.repeat(np.asarray(branches) / counts, counts)
        masses = []
        springs = []
        dampers = []
        midband_risk = False
        for i, (axis, carriage_mass) in enumerate((("X", m_cx), ("Y", m_cy))):
            if linear_axes[i]:
                mover = spec.gantry.linear_motor
                mass = mover.mover_mass_g * 1e-3
                spring = mover.servo_stiffness_n_per_mm * 1e3
                damper = 0.0  # No measured mover velocity gain in the linear motor spec.
            else:
                motor = spec.kinematics.effective_x_stepper if i == 0 else spec.kinematics.effective_y_stepper
                r_ax = effective_drive_radius_m(spec, axis)
                mass = effective_motor_inertia_kg_m2(spec, motor, axis) / (r_ax**2)
                spring, damper, risk = _stepper_em_params(assembly, mass, carriage_mass / counts[i], cfg, axis)
                midband_risk |= risk
            masses.append(mass)
            springs.append(spring)
            dampers.append(damper)
        motor_masses = np.repeat(masses, counts)
        linear_motors = np.repeat(linear_axes, counts)
        k_em_arr = np.repeat(springs, counts)
        b_em_arr = np.repeat(dampers, counts)
        reflected = np.where(linear_axes, 0.0, masses)
        reflected_per_axis = float(np.mean(counts * reflected))
        m_ref_1 = float(np.average(reflected, weights=counts))
    else:
        n_mot = 3
        # Delta tower Jacobian J_delta (3x2) evaluated within circular build disk (r <= 0.45 * min(bx, by))
        x_m, y_m, w_g, d_g = _xy_coordinates_m(assembly, u_rel, v_rel)
        cx, cy = x_m - 0.5 * w_g, y_m - 0.5 * d_g
        r_bed_max = 0.45 * min(
            max(spec.kinematics.build_volume_mm[0] * 1e-3, 0.05),
            max(spec.kinematics.build_volume_mm[1] * 1e-3, 0.05),
        )
        r_cur = math.hypot(cx, cy)
        if r_cur > r_bed_max and r_cur > 1e-9:
            cx *= r_bed_max / r_cur
            cy *= r_bed_max / r_cur
        r_del = max(spec.kinematics.delta_radius_mm * 1e-3, 0.10)
        l_arm = max(spec.kinematics.delta_arm_length_mm * 1e-3, r_del * 1.6)
        j_rows = []
        for ang_deg in (90.0, 210.0, 330.0):
            ang = math.radians(ang_deg)
            dx = cx - r_del * math.cos(ang)
            dy = cy - r_del * math.sin(ang)
            z_arm = math.sqrt(max(l_arm**2 - dx * dx - dy * dy, 0.02))
            j_rows.append([-dx / z_arm, -dy / z_arm])
        T_cart = np.asarray(j_rows, dtype=float)
        # Scale diagonal stiffness so T_cart^T diag(k_b) T_cart matches k_cart at center
        cx0, cy0 = 0.0, 0.0
        j0_rows = []
        for ang_deg in (90.0, 210.0, 330.0):
            ang = math.radians(ang_deg)
            dx0 = cx0 - r_del * math.cos(ang)
            dy0 = cy0 - r_del * math.sin(ang)
            z_arm0 = math.sqrt(max(l_arm**2 - dx0 * dx0 - dy0 * dy0, 0.02))
            j0_rows.append([-dx0 / z_arm0, -dy0 / z_arm0])
        j0 = np.asarray(j0_rows, dtype=float)
        j0_norm = float(np.mean(np.diag(j0.T @ j0)))
        k_diag_b = float(k_cart[0, 0]) / max(j0_norm, 1e-6)
        k_branches = np.full(3, k_diag_b, dtype=float)

        j_norm = float(np.mean(np.diag(T_cart.T @ T_cart)))
        m_car_per_mot = 0.5 * (m_cx + m_cy) / max(j_norm, 1e-6)
        reflected_per_axis = j_norm * m_ref_1
        k_em_1, b_em_1, midband_risk = _stepper_em_params(assembly, m_ref_1, m_car_per_mot, cfg)
        k_em_arr = np.full(n_mot, k_em_1, dtype=float)
        b_em_arr = np.full(n_mot, b_em_1, dtype=float)

    if arch_kind != "cartesian":
        motor_masses = np.full(n_mot, m_ref_1)
        linear_motors = np.zeros(n_mot, dtype=bool)

    # Closed-loop / FOC beta control laws (gracefully no-op on open_loop_stepper)
    is_foc = cfg.drive_type in ("foc_servo", "closed_loop_stepper")
    delta_zeta_belt = 0.0
    if is_foc:
        k_em_mult = 1.0
        if cfg.pin_rotor_ff:
            # Not built in the firmware; half the motor compliance, see kalico_features.py
            k_em_mult *= PIN_ROTOR_MOTOR_STIFFNESS_MULT
        if arch_kind == "corexy_awd":
            sync_mode = str(cfg.awd_sync_mode).strip().lower()
            if sync_mode == "position_equalizer":
                k_em_mult *= 1.12
                excess_bw = max(0.0, float(cfg.awd_equalizer_bw_hz) - 5.0)
                delta_zeta_belt = max(0.004, 0.015 - 0.0012 * excess_bw)
            elif sync_mode == "torque_mirror":
                k_em_mult *= 1.06
                delta_zeta_belt = 0.008
        k_em_arr[~linear_motors] *= k_em_mult
        b_em_arr[~linear_motors] *= k_em_mult

    # Mechanical coordinates q = [q_fx, q_fy, q_m(0..N_mot-1), q_cx, q_cy]
    # Total mechanical DOFs = n_mot + m_struct (m_struct = 4: 2 frame modal + 2 carriage XY)
    m_struct = 4
    n_dof = n_mot + m_struct
    idx_f = slice(0, 2)
    idx_m = slice(2, 2 + n_mot)
    idx_c = slice(2 + n_mot, n_dof)

    M = np.zeros((n_dof, n_dof), dtype=float)
    K = np.zeros((n_dof, n_dof), dtype=float)
    C = np.zeros((n_dof, n_dof), dtype=float)

    # Include Rayleigh moving-belt inertia on carriage DOFs (consistent with modal.py)
    det_x = branch_info["details_x"]
    det_y = branch_info["details_y"]
    if arch_kind == "cartesian":
        belt_masses = np.asarray(branch_info["belt_masses"])
    else:
        belt_masses = float(det_x.get("belt_moving_mass_kg", 0.0))  # type: ignore[union-attr]
    # The assembly already carries the linear movers. Assign those masses to
    # their actuator coordinates exactly once, leaving the payload on the carriage.
    carriage_masses = np.array([m_cx, m_cy]) + belt_masses - T_cart.T @ (motor_masses * linear_motors)
    carriage_masses = np.maximum(carriage_masses, 0.05)  # same physical payload floor as the modal estimate
    np.fill_diagonal(M, np.r_[m_fx, m_fy, motor_masses, carriage_masses])

    # Structural frame stiffness: k_struct = (m_f + m_c) * omega_struct^2
    omega_sx = 2.0 * math.pi * max(f_sx, 5.0)
    omega_sy = 2.0 * math.pi * max(f_sy, 5.0)
    k_sx = (m_fx + m_cx) * (omega_sx**2)
    k_sy = (m_fy + m_cy) * (omega_sy**2)
    K[0, 0] += k_sx
    K[1, 1] += k_sy

    # A rotor coordinate is its angular displacement times pitch radius. A
    # linear mover translates in absolute coordinates and pushes against its stator
    # on the frame. Project its force onto both bodies by virtual work.
    dynamic_servo = (cfg.drive_type == "foc_servo") & ~linear_motors
    fixed = ~dynamic_servo
    em_extension = np.zeros((int(fixed.sum()), n_dof))
    em_extension[:, idx_m] = np.eye(n_mot)[fixed]
    em_extension[:, idx_f] = -T_cart[fixed] * linear_motors[fixed, None]
    K += em_extension.T @ (k_em_arr[fixed, None] * em_extension)
    C += em_extension.T @ (b_em_arr[fixed, None] * em_extension)

    # Mode-space torque FF compensates CoreXY branch pulling/pushing asymmetry (~35% cross-coupling reduction)
    k_branches_eff = k_branches.copy()
    if is_foc and cfg.mode_space_torque_ff and arch_kind in ("corexy_awd", "corexy_2wd"):
        k_mean = float(np.mean(k_branches_eff))
        k_branches_eff = k_mean + 0.65 * (k_branches_eff - k_mean)

    # Assemble K_belt = E^T diag(k_branches) E where E = [-T_cart, -I_nmot, +T_cart]
    E_belt = np.zeros((n_mot, n_dof), dtype=float)
    # For a direct drive this branch is the mover-to-payload mounting spring.
    E_belt[:, idx_f] = -T_cart * (~linear_motors[:, None])
    E_belt[:, idx_m] = -np.eye(n_mot, dtype=float)
    E_belt[:, idx_c] = T_cart
    K_belt_full = E_belt.T @ np.diag(k_branches_eff) @ E_belt
    K += K_belt_full

    # Coupled belt-mode angular frequencies per axis (frame + belt/bracket + motor in series)
    t_ch = float(spec.frame.chamber_temp_c)
    k_em_axis_x, k_em_axis_y = np.maximum((T_cart**2).T @ k_em_arr, 1.0)
    m_rot_axis_x, m_rot_axis_y = (T_cart**2).T @ (motor_masses * (~linear_motors))
    omega_belt_x = _coupled_belt_mode_omega(
        k_sx,
        m_fx,
        float(k_cart[0, 0]),
        float(k_em_axis_x),
        float(carriage_masses[0]),
        float(m_rot_axis_x),
        is_foc_servo=(cfg.drive_type == "foc_servo"),
    )
    omega_belt_y = _coupled_belt_mode_omega(
        k_sy,
        m_fy,
        float(k_cart[1, 1]),
        float(k_em_axis_y),
        float(carriage_masses[1]),
        float(m_rot_axis_y),
        is_foc_servo=(cfg.drive_type == "foc_servo"),
    )

    # Coupled mount-mode hysteretic damping shift from modal_result.mounting_dynamics (zero on
    # rigid_bolted or decoupled high-frequency frames). Distributed across frame + belt elastic
    # coordinates (both strictly zero-drag at constant velocity) so MIMO FRFs and ballbar time-domain
    # corner ringing match modal.py without perturbing motor electromagnetic / FOC loop poles.
    mount_dyn = getattr(modal_result, "mounting_dynamics", None) or {}
    dz_mount_x = float(((mount_dyn.get("x") or {}).get("coupled_damping_delta", 0.0)) or 0.0)
    dz_mount_y = float(((mount_dyn.get("y") or {}).get("coupled_damping_delta", 0.0)) or 0.0)
    sh_x_shares = (getattr(modal_result.shaper_x, "compliance_share_pct", None) or {}) if modal_result.shaper_x else {}
    sh_y_shares = (getattr(modal_result.shaper_y, "compliance_share_pct", None) or {}) if modal_result.shaper_y else {}
    sb_sf_x = max(0.35, min(1.0, (float(sh_x_shares.get("frame", 0.0)) + float(sh_x_shares.get("belt", 0.0)) + float(sh_x_shares.get("bracket", 0.0))) / 100.0)) if sh_x_shares else 1.0
    sb_sf_y = max(0.35, min(1.0, (float(sh_y_shares.get("frame", 0.0)) + float(sh_y_shares.get("belt", 0.0)) + float(sh_y_shares.get("bracket", 0.0))) / 100.0)) if sh_y_shares else 1.0
    dz_elast_x = float(np.clip(dz_mount_x / sb_sf_x, -0.02, 0.20))
    dz_elast_y = float(np.clip(dz_mount_y / sb_sf_y, -0.02, 0.20))

    # Hysteretic structural frame damping evaluated at each axis's coupled drive-mode frequency
    # (capped so the local frame pole omega_f = sqrt(k_s / m_f) stays cleanly underdamped <= 0.70,
    # e.g. in rigid-frame synthetic limit tests where f_sx = 20 kHz).
    zeta_sx_eff = float(np.clip(zeta_sx + dz_elast_x, 0.002, 0.35))
    zeta_sy_eff = float(np.clip(zeta_sy + dz_elast_y, 0.002, 0.35))
    omega_f_loc_x = math.sqrt(k_sx / max(m_fx, 1e-6))
    omega_f_loc_y = math.sqrt(k_sy / max(m_fy, 1e-6))
    omega_frame_ref_x = max(min(omega_belt_x, omega_sx), (zeta_sx_eff / 0.70) * omega_f_loc_x, 10.0)
    omega_frame_ref_y = max(min(omega_belt_y, omega_sy), (zeta_sy_eff / 0.70) * omega_f_loc_y, 10.0)
    C[0, 0] += (2.0 * zeta_sx_eff / omega_frame_ref_x) * k_sx
    C[1, 1] += (2.0 * zeta_sy_eff / omega_frame_ref_y) * k_sy

    # Elastomer belt MSE hysteresis + taut Kelvin-Voigt viscoelastic damping (unified with
    # modal_damping.belt_damping_breakdown at each axis's coupled belt-mode frequency), projected
    # via SPD relative extension C_belt = E_belt^T D_belt E_belt (strictly zero steady-state drag).
    f_belt_x_hz = omega_belt_x / (2.0 * math.pi)
    f_belt_y_hz = omega_belt_y / (2.0 * math.pi)
    if arch_kind == "cartesian":
        zeta_bx = (
            0.0
            if linear_axes[0]
            else max(
                1e-4,
                belt_damping_breakdown(
                    operating_belt(spec, axis="X"), det_x, chamber_temp_c=t_ch, freq_hz=f_belt_x_hz  # type: ignore[arg-type]
                ).damping_ratio
                + dz_elast_x,
            )
        )
        zeta_by = (
            0.0
            if linear_axes[1]
            else max(
                1e-4,
                belt_damping_breakdown(
                    operating_belt(spec, axis="Y"), det_y, chamber_temp_c=t_ch, freq_hz=f_belt_y_hz  # type: ignore[arg-type]
                ).damping_ratio
                + dz_elast_y,
            )
        )
    else:
        zeta_bx = max(
            1e-4,
            belt_damping_breakdown(
                operating_belt(spec, axis="X"), det_x, chamber_temp_c=t_ch, freq_hz=f_belt_x_hz  # type: ignore[arg-type]
            ).damping_ratio
            + delta_zeta_belt
            + dz_elast_x,
        )
        zeta_by = max(
            1e-4,
            belt_damping_breakdown(
                operating_belt(spec, axis="Y"), det_y, chamber_temp_c=t_ch, freq_hz=f_belt_y_hz  # type: ignore[arg-type]
            ).damping_ratio
            + delta_zeta_belt
            + dz_elast_y,
        )
    beta_x = 2.0 * zeta_bx / max(omega_belt_x, 10.0)
    beta_y = 2.0 * zeta_by / max(omega_belt_y, 10.0)
    C += _build_belt_damping_matrix(
        E_belt,
        T_cart,
        k_branches_eff,
        beta_x,
        beta_y,
        arch_kind,
        linear_motors,
    )

    # Toolhead IMU skyhook velocity feedback damping on carriage/nozzle DOFs (idx_c)
    if is_foc and cfg.toolhead_imu_active_damping:
        k_em_axis_x, k_em_axis_y = np.maximum((T_cart**2).T @ k_em_arr, 1.0)
        k_drv_x = 1.0 / (1.0 / max(float(k_cart[0, 0]), 1.0) + 1.0 / k_em_axis_x)
        k_drv_y = 1.0 / (1.0 / max(float(k_cart[1, 1]), 1.0) + 1.0 / k_em_axis_y)
        omega_dx = math.sqrt(k_drv_x / max(m_cx, 0.05))
        omega_dy = math.sqrt(k_drv_y / max(m_cy, 0.05))
        omega_eff_x = 1.0 / math.sqrt(1.0 / (omega_sx**2) + 1.0 / (omega_dx**2))
        omega_eff_y = 1.0 / math.sqrt(1.0 / (omega_sy**2) + 1.0 / (omega_dy**2))
        omega_sky_x = max(omega_eff_x, 0.95 * omega_dx)
        omega_sky_y = max(omega_eff_y, 0.95 * omega_dy)
        C[2 + n_mot, 2 + n_mot] += 2.0 * IMU_ACTIVE_DAMPING_DELTA_ZETA * carriage_masses[0] * omega_sky_x
        C[3 + n_mot, 3 + n_mot] += 2.0 * IMU_ACTIVE_DAMPING_DELTA_ZETA * carriage_masses[1] * omega_sky_y

    M_inv = np.diag(1.0 / np.diag(M))
    A_mech = np.zeros((2 * n_dof, 2 * n_dof), dtype=float)
    A_mech[:n_dof, n_dof:] = np.eye(n_dof, dtype=float)
    A_mech[n_dof:, :n_dof] = -M_inv @ K
    A_mech[n_dof:, n_dof:] = -M_inv @ C

    foc_dyn_dofs: list[int] | None = None
    foc_omega_c: float | None = None
    foc_notch: tuple[float, float, float] | None = None
    foc_omega_i: float = 0.0
    if dynamic_servo.any():
        # TMC4671 cascade closed around each rotor. The BIQUAD_T notch (`cfg.notch_filter_hz`) sits
        # on the torque target inside the velocity loop, so it moves the closed-loop poles: in
        # Kalico's firmware-in-the-loop simulator it roughly halved the belt-mode damping (0.13 to
        # 0.07) and lowered the coupled mode about 7%. It is no prefilter on the position command.
        zetas = foc_notch_zetas(cfg)
        foc_notch = (
            None
            if zetas is None
            else (2.0 * math.pi * float(cfg.notch_filter_hz), zetas[0], zetas[1])  # type: ignore[arg-type]
        )
        foc_omega_c = 2.0 * math.pi * max(float(cfg.servo_curr_bw_hz), 50.0)
        if cfg.servo_vel_integrator:
            omega_v_eff = min(2.0 * math.pi * max(float(cfg.servo_vel_bw_hz), 10.0), 0.45 * foc_omega_c)
            foc_omega_i = (1.0 - float(cfg.servo_vel_i_alpha)) * omega_v_eff / 4.0
        foc_dyn_dofs = (2 + np.flatnonzero(dynamic_servo)).tolist()
        A, B = close_foc_servo_loop(
            A_mech,
            n_dof,
            foc_dyn_dofs,
            motor_masses[dynamic_servo],
            k_em_arr[dynamic_servo],
            b_em_arr[dynamic_servo],
            T_cart[dynamic_servo],
            foc_omega_c,
            notch=foc_notch,
            vel_integrator_rad_s=foc_omega_i,
        )
    else:
        A = A_mech
        B = np.zeros((2 * n_dof, 2), dtype=float)
    command_force = em_extension.T @ (k_em_arr[fixed, None] * T_cart[fixed])
    B[n_dof:2 * n_dof, :] += M_inv @ command_force

    C_noz = np.zeros((2, A.shape[0]), dtype=float)
    C_noz[0, 2 + n_mot] = 1.0
    C_noz[1, 3 + n_mot] = 1.0
    D = np.zeros((2, 2), dtype=float)

    # Extract eigenvalues & identify dominant X and Y modes by nozzle receptance residue
    eigvals, eigvecs = np.linalg.eig(A)
    osc_modes = [item[1:] for item in _oscillatory_mode_weights(eigvals, eigvecs, B, C_noz)]

    foc_pm: float | None = None
    foc_gm: float | None = None
    foc_vm: float | None = None
    foc_fgc: float | None = None
    foc_stab_risk = False
    if foc_dyn_dofs is not None and foc_omega_c is not None:
        margins = compute_foc_loop_stability_margins(
            A_mech,
            n_dof,
            foc_dyn_dofs,
            motor_masses[dynamic_servo],
            k_em_arr[dynamic_servo],
            b_em_arr[dynamic_servo],
            foc_omega_c,
            notch=foc_notch,
            closed_loop_eigvals=eigvals,
            vel_integrator_rad_s=foc_omega_i,
        )
        foc_pm = margins["phase_margin_deg"]  # type: ignore[assignment]
        foc_gm = margins["gain_margin_db"]  # type: ignore[assignment]
        foc_vm = margins["vector_margin"]  # type: ignore[assignment]
        foc_fgc = margins["gain_crossover_hz"]  # type: ignore[assignment]
        foc_stab_risk = bool(margins["stability_risk"])

    osc_modes.sort(key=lambda item: item[0])
    mode_freqs = [item[0] for item in osc_modes]
    mode_dampings = [item[1] for item in osc_modes]

    if osc_modes:
        best_x = max(osc_modes, key=lambda item: item[2])
        best_y = max(osc_modes, key=lambda item: item[3])
        freq_x, zeta_x = best_x[0], best_x[1]
        freq_y, zeta_y = best_y[0], best_y[1]
    else:
        freq_x, zeta_x = f_sx, zeta_sx
        freq_y, zeta_y = f_sy, zeta_sy

    # Evaluate MIMO FRF over [5, 300] Hz to measure X-Y cross coupling
    f_lo = max(5.0, 0.4 * min(freq_x, freq_y))
    f_hi = min(320.0, max(200.0, 2.2 * max(freq_x, freq_y)))
    freqs_hz = np.linspace(f_lo, f_hi, 72, dtype=float)
    h_frf = _eval_mimo_frf(A, B, C_noz, D, freqs_hz)
    h_xx_max = max(float(np.max(np.abs(h_frf[:, 0, 0]))), 1e-12)
    h_xy_max = float(np.max(np.abs(h_frf[:, 0, 1])))
    xy_cross_coupling_pct = 100.0 * h_xy_max / h_xx_max

    return CoupledMechatronicsModel(
        A=A,
        B=B,
        C_noz=C_noz,
        D=D,
        n_mot=n_mot,
        m_struct=m_struct,
        u_rel=u_rel,
        v_rel=v_rel,
        drive_cfg=cfg,
        k_belt_cart=k_cart,
        k_A_n_m=k_a,
        k_B_n_m=k_b,
        k_em_per_motor_n_m=float(np.mean(k_em_arr)),
        b_em_per_motor_ns_m=float(np.mean(b_em_arr)),
        reflected_rotor_mass_per_motor_g=m_ref_1 * 1e3,
        reflected_rotor_mass_g=reflected_per_axis * 1e3,
        coupled_freq_x_hz=freq_x,
        coupled_freq_y_hz=freq_y,
        coupled_damping_x=zeta_x,
        coupled_damping_y=zeta_y,
        mode_freqs_hz=mode_freqs,
        mode_dampings=mode_dampings,
        freqs_hz=freqs_hz,
        H_frf=h_frf,
        xy_cross_coupling_pct=xy_cross_coupling_pct,
        midband_instability_risk=midband_risk,
        T_cart=T_cart,
        k_em_per_motor_arr=k_em_arr,
        b_em_per_motor_arr=b_em_arr,
        foc_phase_margin_deg=foc_pm,
        foc_gain_margin_db=foc_gm,
        foc_vector_margin=foc_vm,
        foc_gain_crossover_hz=foc_fgc,
        foc_stability_risk=foc_stab_risk,
    )


# Eigenpair continuation between neighbouring workspace grid points (`_continue_eigenpairs`):
# the largest step, as a fraction of a grid leg (the whole leg is tried first), the smallest step
# the ambiguity refinement may take, the MAC a match must reach, and the score margin it must hold
# over the runner-up before a step is accepted. 1, 2, 4 and 8 substeps give identical maps on every
# example (the refinement does the work); 1 is the cheapest.
_TRACK_SUBSTEPS = 1
_TRACK_MIN_STEP = 1.0 / 256.0
_TRACK_MAC_OK = 0.90
_TRACK_MARGIN = 0.10
# Relative eigenvalue gap below which a bed-centre mode counts as degenerate (shape not unique)
_TRACK_DEGENERATE_REL = 1e-3

_EigenPair = tuple[complex, np.ndarray]


def _mode_macs(phi: np.ndarray, shapes: np.ndarray) -> np.ndarray:
    """Modal assurance criterion `|a^H b|^2 / (|a|^2 |b|^2)` of `phi` against each column of `shapes`."""
    num = np.abs(phi.conj() @ shapes) ** 2
    den = float(np.vdot(phi, phi).real) * np.sum(np.abs(shapes) ** 2, axis=0)
    return np.where(den > 0.0, num / np.maximum(den, 1e-300), 0.0)


def _continue_eigenpairs(A0: np.ndarray, A1: np.ndarray, pairs: list[_EigenPair]) -> list[_EigenPair]:
    """Follow eigenpairs of `A0` to `A1` along the straight matrix path `A(t) = (1 - t) A0 + t A1`.

    Each step takes, for every followed pair, the eigenpair of `A(t)` (upper half plane) whose mode
    shape (the mechanical displacements, the first `len(phi)` states) matches the previous one best by
    MAC, less the relative eigenvalue distance. The step halves, down to `_TRACK_MIN_STEP`, while any match is weak
    or a runner-up is close. `A(1)` is `A1` itself, so each result is one of `A1`'s own eigenpairs.
    """
    # Mechanical displacement states only: a FOC model's controller states follow the velocities
    n_dof = len(pairs[0][1]) if pairs else A0.shape[0] // 2
    cur = [(complex(lam), np.asarray(phi)) for lam, phi in pairs]
    t = 0.0
    step = 1.0 / _TRACK_SUBSTEPS
    while t < 1.0:
        t_next = min(1.0, t + step)
        a_t = A1 if t_next >= 1.0 else (1.0 - t_next) * A0 + t_next * A1
        eigvals, eigvecs = np.linalg.eig(a_t)
        cand = np.flatnonzero(eigvals.imag >= 0.0)
        shapes = eigvecs[:n_dof, cand]
        picks: list[int] = []
        clear = True
        for lam, phi in cur:
            macs = _mode_macs(phi, shapes)
            score = macs - np.abs(eigvals[cand] - lam) / max(abs(lam), 1e-9)
            order = np.argsort(-score)
            best = int(order[0])
            margin = float(score[best] - score[order[1]]) if order.size > 1 else 1.0
            clear = clear and macs[best] >= _TRACK_MAC_OK and margin >= _TRACK_MARGIN
            picks.append(int(cand[best]))
        if not clear and step > _TRACK_MIN_STEP:
            step *= 0.5
            continue
        cur = [(complex(eigvals[j]), eigvecs[:n_dof, j]) for j in picks]
        t = t_next
        step = min(2.0 * step, 1.0 / _TRACK_SUBSTEPS)
    return cur


def _axis_mode_picks(mdl: CoupledMechatronicsModel) -> tuple[list[_EigenPair], list[bool]] | None:
    """The X and Y modes `build_coupled_state_space` reports (largest ringing weight per axis), with shapes.

    Also returns, per axis, whether the mode is a simple eigenvalue (no other eigenvalue within
    `_TRACK_DEGENERATE_REL`), i.e. whether its shape, and so its identity, is unique.
    """
    eigvals, eigvecs = np.linalg.eig(mdl.A)
    modes = _oscillatory_mode_weights(eigvals, eigvecs, mdl.B, mdl.C_noz)
    if not modes:
        return None
    n_dof = mdl.n_mot + mdl.m_struct
    picks = (max(modes, key=lambda item: item[3])[0], max(modes, key=lambda item: item[4])[0])
    simple = []
    for i in picks:
        gaps = np.abs(np.delete(eigvals, i) - eigvals[i]) / max(abs(eigvals[i]), 1e-9)
        simple.append(bool(np.min(gaps) > _TRACK_DEGENERATE_REL))
    return [(complex(eigvals[i]), eigvecs[:n_dof, i]) for i in picks], simple


def _max_neighbour_step(grid: list[list[float]]) -> float:
    """Largest relative change between neighbouring grid points (rows and columns)."""
    g = np.asarray(grid, dtype=float)
    steps = [0.0]
    for axis in (0, 1):
        lo = np.minimum(np.delete(g, 0, axis=axis), np.delete(g, -1, axis=axis))
        steps.append(float(np.max(np.abs(np.diff(g, axis=axis)) / np.maximum(lo, 1e-9))))
    return max(steps)


def _walk_workspace_modes(
    models: list[list[CoupledMechatronicsModel]],
    coords: np.ndarray,
    model_at: Callable[[float, float], CoupledMechatronicsModel],
    anchor: CoupledMechatronicsModel,
    anchor_pairs: list[_EigenPair],
    cols_first: bool,
) -> tuple[list[list[float]], list[list[float]]]:
    """One mirror-symmetric walk of `_track_workspace_modes` (centre column then rows, or the transpose)."""
    n = len(coords)
    mid_idx = [i for i, c in enumerate(coords) if abs(float(c) - 0.5) < 1e-9]
    mid = mid_idx[0] if mid_idx else None
    fx_grid = [[0.0] * n for _ in range(n)]
    fy_grid = [[0.0] * n for _ in range(n)]

    def _rc(outer: int, inner: int) -> tuple[int, int]:
        return (inner, outer) if cols_first else (outer, inner)

    def _at(outer: int, inner: int | None) -> CoupledMechatronicsModel:
        if inner is not None:
            r, c = _rc(outer, inner)
            return models[r][c]
        return model_at(float(coords[outer]), 0.5) if cols_first else model_at(0.5, float(coords[outer]))

    def _walk(start: CoupledMechatronicsModel, pairs: list[_EigenPair] | None, nodes: list[CoupledMechatronicsModel]):
        out: list[tuple[list[_EigenPair] | None, CoupledMechatronicsModel]] = []
        prev = start
        for mdl in nodes:
            if mdl is not prev:
                if pairs is None or min(lam.imag for lam, _ in pairs) <= 1.0:
                    # A followed mode stopped oscillating: re-pick that axis by weight at the previous point
                    picked = _axis_mode_picks(prev)
                    if picked is None:
                        pairs = None
                    elif pairs is None:
                        pairs = picked[0]
                    else:
                        pairs = [pk if lam.imag <= 1.0 else (lam, phi) for (lam, phi), pk in zip(pairs, picked[0])]
                if pairs is not None:
                    pairs = _continue_eigenpairs(prev.A, mdl.A, pairs)
            out.append((pairs, mdl))
            prev = mdl
        return out

    def _store(r: int, c: int, pairs: list[_EigenPair] | None, mdl: CoupledMechatronicsModel) -> None:
        fx_grid[r][c], fy_grid[r][c] = float(mdl.coupled_freq_x_hz), float(mdl.coupled_freq_y_hz)
        if pairs is not None:
            lam_x, lam_y = pairs[0][0], pairs[1][0]
            if lam_x.imag > 1.0:
                fx_grid[r][c] = abs(lam_x) / (2.0 * math.pi)
            if lam_y.imag > 1.0:
                fy_grid[r][c] = abs(lam_y) / (2.0 * math.pi)

    ascending = [i for i in range(n) if float(coords[i]) >= 0.5 - 1e-9]
    descending = [i for i in reversed(range(n)) if float(coords[i]) < 0.5 - 1e-9]
    spine: dict[int, tuple[list[_EigenPair] | None, CoupledMechatronicsModel]] = {}
    for outers in (ascending, descending):
        for o, state in zip(outers, _walk(anchor, anchor_pairs, [_at(o, mid) for o in outers])):
            spine[o] = state
    for o in range(n):
        spine_pairs, spine_mdl = spine[o]
        for inners in (ascending, descending):
            for i, (pairs, mdl) in zip(inners, _walk(spine_mdl, spine_pairs, [_at(o, i) for i in inners])):
                _store(*_rc(o, i), pairs, mdl)
    return fx_grid, fy_grid


def _track_workspace_modes(
    models: list[list[CoupledMechatronicsModel]],
    coords: np.ndarray,
    model_at: Callable[[float, float], CoupledMechatronicsModel],
) -> tuple[list[list[float]], list[list[float]]]:
    """X and Y frequency grids of the bed-centre X and Y modes, followed point to point across the bed.

    The anchor is the model at `(u, v) = (0.5, 0.5)` and the X and Y modes it reports. Each is carried
    one grid leg at a time (`_continue_eigenpairs`) along a mirror-symmetric walk: the centre column
    then outward along every row, and the transpose (centre row, then columns). Where two damped
    modes coalesce inside the bed (an exceptional point: going round it swaps the two, so no single
    continuous mode exists there), the walks cut the map in different places; each axis keeps the
    walk with the smaller largest neighbour step. A followed mode that stops oscillating
    (`Im(lambda) <= 1 rad/s`) is re-picked by weight. An axis whose centre mode is degenerate (a
    symmetric delta's X/Y pair: its shape, and so its identity, is not unique) keeps the
    point-by-point pick, as does every axis when the centre has no underdamped mode.
    """
    pick_x = [[float(mdl.coupled_freq_x_hz) for mdl in row] for row in models]
    pick_y = [[float(mdl.coupled_freq_y_hz) for mdl in row] for row in models]
    mid_idx = [i for i, c in enumerate(coords) if abs(float(c) - 0.5) < 1e-9]
    anchor = models[mid_idx[0]][mid_idx[0]] if mid_idx else model_at(0.5, 0.5)
    picked = _axis_mode_picks(anchor)
    if picked is None or not any(picked[1]):
        return pick_x, pick_y
    anchor_pairs, simple = picked
    walks = [_walk_workspace_modes(models, coords, model_at, anchor, anchor_pairs, cf) for cf in (False, True)]
    out: list[list[list[float]]] = []
    for axis, pick in ((0, pick_x), (1, pick_y)):
        if not simple[axis]:
            out.append(pick)
            continue
        steps = [_max_neighbour_step(walk[axis]) for walk in walks]
        out.append(walks[int(steps[1] < steps[0])][axis])
    return out[0], out[1]


def compute_workspace_frf_map(
    assembly: AssemblyModel,
    modal_result: ModalResult,
    grid_n: int = 5,
    drive_cfg: DriveControlConfig | None = None,
) -> WorkspaceFRFMap:
    """Compute position-dependent `(grid_n x grid_n)` workspace frequency & cross-coupling map."""
    n = max(2, int(grid_n))
    coords = np.linspace(0.05, 0.95, n, dtype=float)
    cfg = drive_cfg or DriveControlConfig()

    base_fx = (
        float(modal_result.shaper_x.structural_freq_hz)
        if modal_result.shaper_x and modal_result.shaper_x.structural_freq_hz > 0.0
        else max(float(modal_result.fundamental_freq_hz), 15.0)
    )
    base_fy = (
        float(modal_result.shaper_y.structural_freq_hz)
        if modal_result.shaper_y and modal_result.shaper_y.structural_freq_hz > 0.0
        else max(float(modal_result.fundamental_freq_hz), 15.0)
    )

    def _model_at(u_val: float, v_val: float) -> CoupledMechatronicsModel:
        # Beam bending span modulation:
        # - X gantry beam bends maximally in Y at midspan u=0.5 (4u(1-u)=1) and stiffens near carriages
        # - Y rails & open front portal soften slightly at mid-rail v=0.5 & front v->0.05
        span_u = 4.0 * float(u_val) * (1.0 - float(u_val))
        span_v = 4.0 * float(v_val) * (1.0 - float(v_val))
        comp_y_scale = 1.0 + 0.22 * (span_u - 1.0)
        comp_x_scale = 1.0 + 0.14 * (span_v - 1.0) + 0.08 * (0.5 - float(v_val))
        if assembly.spec.architecture == "corexy" and not assembly.spec.frame.rear_bottom_extrusion:
            # Omitting lower rear tie extrusion leaves the rear portal open to torsional splay
            # and racking, softening rear-quadrant structural modes and widening spatial IS spread.
            rear_weight = (float(v_val) ** 1.5) * (0.65 + 1.35 * abs(float(u_val) - 0.5))
            comp_x_scale += 1.05 * rear_weight
            comp_y_scale += 0.90 * rear_weight
        f_sx_uv = base_fx / math.sqrt(max(comp_x_scale, 0.6))
        f_sy_uv = base_fy / math.sqrt(max(comp_y_scale, 0.6))
        return build_coupled_state_space(
            assembly,
            modal_result,
            u_rel=float(u_val),
            v_rel=float(v_val),
            drive_cfg=cfg,
            omega_x_override_hz=f_sx_uv,
            omega_y_override_hz=f_sy_uv,
        )

    # Note: row index = v_rel (Y), col index = u_rel (X)
    models = [[_model_at(float(u_val), float(v_val)) for u_val in coords] for v_val in coords]
    reflected_g = models[-1][-1].reflected_rotor_mass_g
    midband_any = any(mdl.midband_instability_risk for row in models for mdl in row)
    foc_pms = [
        mdl.foc_phase_margin_deg
        for row in models
        for mdl in row
        if mdl.foc_phase_margin_deg is not None
    ]
    foc_gms = [
        mdl.foc_gain_margin_db
        for row in models
        for mdl in row
        if mdl.foc_gain_margin_db is not None
    ]
    foc_min_pm = min(foc_pms) if foc_pms else None
    foc_min_gm = min(foc_gms) if foc_gms else None
    foc_stab_any = any(mdl.foc_stability_risk for row in models for mdl in row)

    # Follow the bed-centre X and Y modes to every grid point (`_track_workspace_modes`) instead of
    # re-picking the largest-weight mode at each point independently: where two modes share an
    # axis' ringing weight nearly equally (FOC AWD, whose stiff damped servos let motor-differential
    # modes take part off-centre), the independent pick hopped between them from point to point.
    fx_grid, fy_grid = _track_workspace_modes(models, coords, _model_at)
    min_grid = [[min(fx_grid[r][c], fy_grid[r][c]) for c in range(n)] for r in range(n)]
    cc_grid = [[mdl.xy_cross_coupling_pct for mdl in row] for row in models]

    center_mdl = build_coupled_state_space(
        assembly, modal_result, u_rel=0.5, v_rel=0.5, drive_cfg=cfg
    )
    center_freq = min(center_mdl.coupled_freq_x_hz, center_mdl.coupled_freq_y_hz)
    all_min = [val for row in min_grid for val in row]
    all_max = [max(fx_grid[r][c], fy_grid[r][c]) for r in range(n) for c in range(n)]
    all_cc = [val for row in cc_grid for val in row]

    min_freq = min(all_min)
    max_freq = max(all_max)
    worst_drop_pct = max(0.0, 100.0 * (center_freq - min_freq) / max(center_freq, 1e-6))
    is_spatial_spread_pct = max(
        0.0, 100.0 * (max(all_min) - min(all_min)) / max(center_freq, 1e-6)
    )

    return WorkspaceFRFMap(
        grid_n=n,
        u_coords=[float(u) for u in coords],
        v_coords=[float(v) for v in coords],
        freq_x_grid_hz=fx_grid,
        freq_y_grid_hz=fy_grid,
        min_axis_freq_grid_hz=min_grid,
        xy_cross_coupling_grid_pct=cc_grid,
        center_freq_hz=center_freq,
        min_freq_hz=min_freq,
        max_freq_hz=max_freq,
        worst_corner_drop_pct=worst_drop_pct,
        max_cross_coupling_pct=max(all_cc),
        reflected_rotor_mass_g=reflected_g,
        drive_type=cfg.drive_type,
        midband_instability_risk=midband_any,
        is_spatial_spread_pct=is_spatial_spread_pct,
        foc_min_phase_margin_deg=foc_min_pm,
        foc_min_gain_margin_db=foc_min_gm,
        foc_stability_risk=foc_stab_any,
    )


@dataclass
class MidbandSweepResult:
    """Speed-dependent Acarnley (2002) stepper mid-band electrical damping sweep."""

    drive_type: str
    speeds_mm_s: list[float]
    zeta_em_values: list[float]
    chop_sat_values: list[float]
    min_damping_ratio: float
    worst_speed_mm_s: float
    instability_band_mm_s: tuple[float, float] | None
    midband_instability_risk: bool

    def to_dict(self) -> dict:
        return {
            "drive_type": self.drive_type,
            "speeds_mm_s": [round(float(v), 1) for v in self.speeds_mm_s],
            "zeta_em_values": [round(float(z), 4) for z in self.zeta_em_values],
            "chop_sat_values": [round(float(c), 3) for c in self.chop_sat_values],
            "min_damping_ratio": round(float(self.min_damping_ratio), 4),
            "worst_speed_mm_s": round(float(self.worst_speed_mm_s), 1),
            "instability_band_mm_s": (
                [round(float(self.instability_band_mm_s[0]), 1), round(float(self.instability_band_mm_s[1]), 1)]
                if self.instability_band_mm_s is not None
                else None
            ),
            "midband_instability_risk": bool(self.midband_instability_risk),
        }


def analyze_midband_resonance_sweep(
    assembly: AssemblyModel,
    drive_cfg: DriveControlConfig | None = None,
    speed_min_mm_s: float = 20.0,
    speed_max_mm_s: float | None = None,
    n_points: int = 36,
    axis: str | None = None,
) -> MidbandSweepResult:
    """Sweep print speed to locate Acarnley (2002) open-loop stepper mid-band instability bands."""
    cfg = drive_cfg or DriveControlConfig()
    spec = assembly.spec
    from printsim.fea.capstan import effective_drive_radius_m
    from printsim.kinematics.motor_heat import installed_xy_steppers

    rotary_drives = [
        (motor, effective_drive_radius_m(spec, "Y" if name == "Y" else "X"))
        for name, motor in installed_xy_steppers(spec)
        if axis is None or name == "XY" or name == axis.upper()
    ]

    v_lo = max(float(speed_min_mm_s), 5.0)
    v_hi = (
        float(speed_max_mm_s)
        if speed_max_mm_s is not None
        else max(float(spec.kinematics.max_velocity_mm_s), v_lo + 40.0)
    )
    v_hi = max(v_hi, v_lo + 10.0)
    speeds = np.linspace(v_lo, v_hi, max(int(n_points), 8), dtype=float)
    arch_speed_mult = 1.4142 if spec.architecture == "corexy" else 1.0

    zetas: list[float] = []
    chops: list[float] = []
    for v_mm_s in speeds:
        if cfg.drive_type == "foc_servo":
            omega_c = 2.0 * math.pi * max(float(cfg.servo_curr_bw_hz), 50.0)
            omega_v = min(2.0 * math.pi * max(float(cfg.servo_vel_bw_hz), 10.0), 0.45 * omega_c)
            phase_scale = max(0.35, math.cos(math.atan(omega_v / omega_c)))
            zetas.append(0.50 * phase_scale)
            chops.append(0.0)
        elif cfg.drive_type == "closed_loop_stepper":
            zetas.append(0.32)
            chops.append(0.0)
        else:
            motor_lin_v = (float(v_mm_s) * 1e-3) * arch_speed_mult
            samples = [
                stepper_em_damping_at_rpm(motor, rpm=motor_lin_v * 60.0 / (2.0 * math.pi * radius))
                for motor, radius in rotary_drives
            ]
            # No stepper excitation on a linear axis. Keep unit gain in the legacy VFA array.
            _, z_raw, c_sat = min(samples, key=lambda row: row[1], default=(0.0, 0.055, 0.0))
            zetas.append(z_raw)
            chops.append(c_sat)

    z_arr = np.asarray(zetas, dtype=float)
    idx_min = int(np.argmin(z_arr))
    min_zeta = float(z_arr[idx_min])
    worst_v = float(speeds[idx_min])
    unstable_idx = np.flatnonzero(z_arr < 0.015)
    if unstable_idx.size > 0:
        band: tuple[float, float] | None = (
            float(speeds[int(unstable_idx[0])]),
            float(speeds[int(unstable_idx[-1])]),
        )
        risk = True
    else:
        band = None
        risk = False

    return MidbandSweepResult(
        drive_type=cfg.drive_type,
        speeds_mm_s=[float(v) for v in speeds],
        zeta_em_values=zetas,
        chop_sat_values=chops,
        min_damping_ratio=min_zeta,
        worst_speed_mm_s=worst_v,
        instability_band_mm_s=band,
        midband_instability_risk=risk,
    )


@dataclass
class VFASpeedSweepResult:
    """Speed-dependent Vertical Fine Artifacts (VFA) surface-ripple map via coupled MIMO FRF."""

    axis: str
    drive_type: str
    shaper_used: str
    speeds_mm_s: list[float]
    belt_mesh_ripple_um: list[float]
    motor_elec_ripple_um: list[float]
    motor_step_ripple_um: list[float]
    total_vfa_ripple_um: list[float]
    peak_vfa_um: float
    peak_vfa_speed_mm_s: float
    dominant_source: Literal["belt_mesh", "motor_elec", "motor_elec_2x", "motor_step", "pulley_ecc"]
    resonant_speed_bands_mm_s: list[list[float]]
    recommended_clean_speed_mm_s: float
    encoder_quantization_um: float
    midband_sweep: MidbandSweepResult
    motor_elec_2x_ripple_um: list[float] = field(default_factory=list)
    phase_correction_enabled: bool = False
    mslut_h4_tuned: bool = False

    def to_dict(self) -> dict:
        return {
            "axis": self.axis,
            "drive_type": self.drive_type,
            "shaper_used": self.shaper_used,
            "phase_correction_enabled": bool(self.phase_correction_enabled),
            "mslut_h4_tuned": bool(self.mslut_h4_tuned),
            "speeds_mm_s": [round(float(v), 1) for v in self.speeds_mm_s],
            "belt_mesh_ripple_um": [round(float(x), 3) for x in self.belt_mesh_ripple_um],
            "motor_elec_ripple_um": [round(float(x), 3) for x in self.motor_elec_ripple_um],
            "motor_elec_2x_ripple_um": [round(float(x), 3) for x in self.motor_elec_2x_ripple_um],
            "motor_step_ripple_um": [round(float(x), 3) for x in self.motor_step_ripple_um],
            "total_vfa_ripple_um": [round(float(x), 3) for x in self.total_vfa_ripple_um],
            "peak_vfa_um": round(float(self.peak_vfa_um), 3),
            "peak_vfa_speed_mm_s": round(float(self.peak_vfa_speed_mm_s), 1),
            "dominant_source": self.dominant_source,
            "resonant_speed_bands_mm_s": [
                [round(float(b[0]), 1), round(float(b[1]), 1)] for b in self.resonant_speed_bands_mm_s
            ],
            "recommended_clean_speed_mm_s": round(float(self.recommended_clean_speed_mm_s), 1),
            "encoder_quantization_um": round(float(self.encoder_quantization_um), 3),
            "midband_sweep": self.midband_sweep.to_dict(),
        }


def _shaper_magnitude_at_freqs(
    pulses: tuple[np.ndarray, np.ndarray],
    freqs_hz: np.ndarray,
) -> np.ndarray:
    """Exact input-shaper frequency-response magnitude |S(j*2*pi*f)|."""
    amps, times = pulses
    if len(amps) <= 1:
        return np.ones_like(freqs_hz, dtype=float)
    a_sum = max(float(np.sum(amps)), 1e-12)
    phase = -2.0 * math.pi * np.outer(freqs_hz, times)
    resp = np.sum((amps / a_sum)[None, :] * np.exp(1j * phase), axis=1)
    return np.abs(resp).astype(float)


def compute_vfa_speed_sweep(
    assembly: AssemblyModel,
    modal_result: ModalResult,
    drive_cfg: DriveControlConfig | None = None,
    axis: Literal["X", "Y"] = "X",
    shaper_name: str | None = None,
    speed_min_mm_s: float = 20.0,
    speed_max_mm_s: float | None = None,
    n_points: int = 40,
    u_rel: float = 0.5,
    v_rel: float = 0.5,
) -> VFASpeedSweepResult:
    """Propagate belt-mesh & motor-pole VFA harmonics through the coupled MIMO FRF across speed.

    Distinguishes plant-side belt-tooth mesh excitation (unattenuated by command-side input shaping)
    from motor-side electrical/detent cogging harmonics (amplified by speed-dependent Acarnley
    mid-band damping drops and attenuated by closed-loop FOC or input shaping).
    """
    cfg = drive_cfg or DriveControlConfig()
    spec = assembly.spec
    stepper = spec.kinematics.xy_stepper
    belt = spec.gantry.belt
    ax_upper = "Y" if str(axis).upper() == "Y" else "X"
    ax_idx = 1 if ax_upper == "Y" else 0

    coupled = build_coupled_state_space(
        assembly, modal_result, u_rel=u_rel, v_rel=v_rel, drive_cfg=cfg
    )

    # Resolve active input shaper for command-side attenuation
    sh_rec = modal_result.shaper_y if ax_upper == "Y" else modal_result.shaper_x
    if shaper_name is not None:
        sh_used = shaper_name.strip().upper()
    elif spec.kinematics.input_shaper.strip().lower() == "none":
        sh_used = "NONE"
    elif sh_rec is not None and sh_rec.recommended_shaper:
        sh_used = sh_rec.recommended_shaper.strip().upper()
    else:
        sh_used = "EI"

    f_sh = (
        float(sh_rec.effective_freq_hz)
        if (sh_rec is not None and sh_rec.effective_freq_hz > 0.0)
        else (coupled.coupled_freq_y_hz if ax_upper == "Y" else coupled.coupled_freq_x_hz)
    )
    if sh_used in INVERSE_MODEL_SHAPER_NAMES:
        z_sh = coupled.coupled_damping_y if ax_upper == "Y" else coupled.coupled_damping_x
    else:
        sh_graph = modal_result.shaper_graph_y if ax_upper == "Y" else modal_result.shaper_graph_x
        z_raw = getattr(sh_graph, "shaper_damping_ratio", None) if sh_graph is not None else None
        z_sh = float(z_raw) if (z_raw is not None and float(z_raw) > 0.0) else DEFAULT_SHAPER_DAMPING_RATIO
    pulses = (
        get_shaper_pulses("NONE", max(f_sh, 8.0))
        if sh_used == "NONE"
        else get_shaper_pulses(
            sh_used,
            max(f_sh, 8.0),
            damping_ratio=float(np.clip(z_sh, 0.02, 0.25)),
            ei_defs=resolve_shaper_ei_defs(spec.kinematics.shaper_ei_defs, spec.kinematics.shaper_firmware),
        )
    )

    v_lo = max(float(speed_min_mm_s), 10.0)
    v_hi = (
        float(speed_max_mm_s)
        if speed_max_mm_s is not None
        else min(max(float(spec.kinematics.max_velocity_mm_s), v_lo + 60.0), 350.0)
    )
    v_hi = max(v_hi, v_lo + 20.0)
    n_pts = max(int(n_points), 10)
    speeds = np.linspace(v_lo, v_hi, n_pts, dtype=float)

    midband = analyze_midband_resonance_sweep(
        assembly, drive_cfg=cfg, speed_min_mm_s=v_lo, speed_max_mm_s=v_hi, n_points=n_pts, axis=ax_upper
    )

    steps_per_rev = max(int(round(4.0 * float(stepper.pole_pairs))), 40)
    f_belt = np.empty(n_pts, dtype=float)
    f_elec = np.empty(n_pts, dtype=float)
    f_elec_2x = np.empty(n_pts, dtype=float)
    f_step = np.empty(n_pts, dtype=float)
    f_rps = np.empty(n_pts, dtype=float)
    for i, v_val in enumerate(speeds):
        h_v = compute_vfa_forcing_harmonics(
            speed_mm_s=float(v_val),
            pulley_teeth=int(belt.pulley_teeth),
            belt_pitch_mm=float(belt.pitch_mm),
            steps_per_rev=steps_per_rev,
        )
        f_belt[i] = float(h_v["belt_mesh_hz"])
        f_elec[i] = float(h_v["motor_elec_hz"])
        f_elec_2x[i] = float(h_v["motor_elec_2x_hz"])
        f_step[i] = float(h_v["vfa_step_hz"])
        f_rps[i] = float(h_v["motor_rps_hz"])

    # Vectorized MIMO FRF evaluation for all 5 harmonic families in one batch
    all_freqs = np.concatenate([f_belt, f_elec, f_elec_2x, f_step, f_rps])
    h_all = _eval_mimo_frf(coupled.A, coupled.B, coupled.C_noz, coupled.D, all_freqs)
    mag_all = np.abs(h_all[:, ax_idx, ax_idx])
    mag_belt = mag_all[0:n_pts]
    mag_elec = mag_all[n_pts : 2 * n_pts]
    mag_elec_2x = mag_all[2 * n_pts : 3 * n_pts]
    mag_step = mag_all[3 * n_pts : 4 * n_pts]
    mag_rps = mag_all[4 * n_pts : 5 * n_pts]

    # Command-side shaper attenuation applies to motor-command/electrical harmonics (not belt-idler mesh)
    sh_elec = _shaper_magnitude_at_freqs(pulses, f_elec)
    sh_elec_2x = _shaper_magnitude_at_freqs(pulses, f_elec_2x)
    sh_step = _shaper_magnitude_at_freqs(pulses, f_step)

    # Physical source excitation amplitudes (peak-to-peak equivalent displacement at DC, µm)
    pitch_mm = float(belt.pitch_mm)
    z_teeth = max(float(belt.pulley_teeth), 12.0)
    t0_n = max(float(belt.pretension_n), 5.0)
    # Polygonal chordal action + belt tooth-on-smooth-idler seating ripple
    from printsim.fea.capstan import effective_drive_radius_m

    if belt.is_capstan_media:
        # Non-toothed capstan cables & steel bands eliminate chordal belt-tooth-passing VFA
        a_belt_src_um = 0.0
    else:
        a_belt_src_um = 1.6 * ((pitch_mm / 2.0) ** 1.5) * ((20.0 / z_teeth) ** 1.4) * (
            0.75 + 0.25 * min(t0_n / 50.0, 2.5)
        )
        if spec.architecture == "corexy" and spec.gantry.drive_mode == "awd":
            # Opposed AWD phasing averages out part of single-loop belt mesh ripple
            a_belt_src_um *= 0.85

    # Stepper electrical (H1 = 1x, H2 = 2x f_elec) & detent/cogging (H4 = 4x f_elec) source amplitudes (µm)
    r_p_um = effective_drive_radius_m(spec, "X") * 1e6
    enc_quant_um = (2.0 * math.pi * r_p_um) / max(float(cfg.encoder_ppr), 200.0)
    if cfg.drive_type == "foc_servo":
        a_elec_src_um = 0.15
        a_elec_2x_src_um = 0.08
        a_step_src_um = 0.10 + 0.5 * enc_quant_um
    elif cfg.drive_type == "closed_loop_stepper":
        a_elec_src_um = 0.35
        a_elec_2x_src_um = 0.20
        a_step_src_um = 0.22 + 0.5 * enc_quant_um
    else:
        step_scale = 0.50 if steps_per_rev >= 360 else 1.0  # 0.9° halves step angle & cogging ripple
        a_elec_src_um = 2.2 * step_scale
        a_elec_2x_src_um = 1.5 * step_scale
        a_step_src_um = 1.4 * step_scale

    # Speed-dependent Acarnley mid-band amplification on open-loop steppers
    zeta_arr = np.asarray(midband.zeta_em_values, dtype=float)
    if cfg.drive_type == "open_loop_stepper":
        midband_amp = np.sqrt(0.055 / np.maximum(zeta_arr, 0.008))
    else:
        midband_amp = np.ones(n_pts, dtype=float)

    # Open-loop motor harmonic mitigation:
    # 1) Static Trinamic MSLUT H4 trim: quarter-wave symmetry cancels sine-phase H4 (~55% RMS)
    #    at all speeds including < 20 mm/s, with zero host/MCU bandwidth cost.
    # 2) Step-timing phase correction (e.g. klipper-phase-correction): smoothstep fade-in over
    #    f_elec in [2.5, 12.5] Hz (2-10 mm/s on 0.8 mm period), canceling ~85% of open-loop
    #    H1/H2/H4 motor harmonics above 20 mm/s and tapering out above ~280 mm/s (accel band).
    #    Neither touches 2 mm GT2 belt-tooth mesh (non-integer order 0.4) or pulley eccentricity.
    pc_scale_h12 = np.ones(n_pts, dtype=float)
    pc_scale_h4 = np.ones(n_pts, dtype=float)
    if cfg.drive_type == "open_loop_stepper":
        if cfg.mslut_h4_tuned:
            pc_scale_h4 *= 0.45
        if cfg.phase_correction_enabled:
            u_in = np.clip((f_elec - 2.5) / 10.0, 0.0, 1.0)
            fade_in = u_in * u_in * (3.0 - 2.0 * u_in)
            # Default calibration spans ~20-280 mm/s (f_elec ~25-350 Hz); taper gently above 350 Hz
            u_out = np.clip((f_elec - 367.5) / 70.0, 0.0, 1.0)
            fade_out = 1.0 - u_out * u_out * (3.0 - 2.0 * u_out)
            # Below 20 mm/s (f_elec < 25 Hz), extrapolated table effectiveness is lower (~40%)
            u_cal = np.clip((f_elec - 6.25) / 18.75, 0.0, 1.0)
            eff = (0.40 + 0.45 * u_cal) * fade_in * fade_out
            pc_scale_h12 *= 1.0 - eff
            # H4 exceeds standard 3200 Hz ADXL usable band (~1200 Hz) above f_elec = 300 Hz
            u_h4_out = np.clip((f_step - 1100.0) / 250.0, 0.0, 1.0)
            h4_band = 1.0 - u_h4_out * u_h4_out * (3.0 - 2.0 * u_h4_out)
            pc_scale_h4 *= 1.0 - eff * h4_band

    belt_ripple_um = a_belt_src_um * mag_belt
    elec_ripple_um = a_elec_src_um * midband_amp * mag_elec * (0.35 + 0.65 * sh_elec) * pc_scale_h12
    elec_2x_ripple_um = (
        a_elec_2x_src_um * midband_amp * mag_elec_2x * (0.35 + 0.65 * sh_elec_2x) * pc_scale_h12
    )
    step_ripple_um = a_step_src_um * midband_amp * mag_step * (0.35 + 0.65 * sh_step) * pc_scale_h4
    ecc_ripple_um = 1.2 * mag_rps
    total_ripple_um = np.sqrt(
        belt_ripple_um**2
        + elec_ripple_um**2
        + elec_2x_ripple_um**2
        + step_ripple_um**2
        + ecc_ripple_um**2
    )

    idx_peak = int(np.argmax(total_ripple_um))
    peak_vfa = float(total_ripple_um[idx_peak])
    peak_speed = float(speeds[idx_peak])
    comps_at_peak = {
        "belt_mesh": float(belt_ripple_um[idx_peak]),
        "motor_elec": float(elec_ripple_um[idx_peak]),
        "motor_elec_2x": float(elec_2x_ripple_um[idx_peak]),
        "motor_step": float(step_ripple_um[idx_peak]),
        "pulley_ecc": float(ecc_ripple_um[idx_peak]),
    }
    dominant_source: Literal["belt_mesh", "motor_elec", "motor_elec_2x", "motor_step", "pulley_ecc"] = max(
        comps_at_peak, key=lambda k: comps_at_peak[k]
    )  # type: ignore[assignment]

    # Identify contiguous resonant speed bands where VFA >= 4.0 µm (visible gloss-wall threshold)
    vfa_thresh_um = 4.0
    bands: list[list[float]] = []
    in_band = False
    band_start = 0.0
    for i in range(n_pts):
        if total_ripple_um[i] >= vfa_thresh_um and not in_band:
            in_band = True
            band_start = float(speeds[i])
        elif total_ripple_um[i] < vfa_thresh_um and in_band:
            in_band = False
            bands.append([band_start, float(speeds[i - 1])])
    if in_band:
        bands.append([band_start, float(speeds[-1])])

    # Recommended clean outer-wall speed: fastest speed >= 40 mm/s below threshold (else min-ripple speed)
    clean_mask = (speeds >= 40.0) & (total_ripple_um < vfa_thresh_um)
    if np.any(clean_mask):
        rec_clean_speed = float(speeds[np.flatnonzero(clean_mask)[-1]])
    else:
        rec_clean_speed = float(speeds[int(np.argmin(total_ripple_um))])

    return VFASpeedSweepResult(
        axis=ax_upper,
        drive_type=cfg.drive_type,
        shaper_used=sh_used,
        speeds_mm_s=[float(v) for v in speeds],
        belt_mesh_ripple_um=[float(x) for x in belt_ripple_um],
        motor_elec_ripple_um=[float(x) for x in elec_ripple_um],
        motor_step_ripple_um=[float(x) for x in step_ripple_um],
        total_vfa_ripple_um=[float(x) for x in total_ripple_um],
        peak_vfa_um=peak_vfa,
        peak_vfa_speed_mm_s=peak_speed,
        dominant_source=dominant_source,
        resonant_speed_bands_mm_s=bands,
        recommended_clean_speed_mm_s=rec_clean_speed,
        encoder_quantization_um=enc_quant_um,
        midband_sweep=midband,
        motor_elec_2x_ripple_um=[float(x) for x in elec_2x_ripple_um],
        phase_correction_enabled=cfg.phase_correction_enabled,
        mslut_h4_tuned=cfg.mslut_h4_tuned,
    )

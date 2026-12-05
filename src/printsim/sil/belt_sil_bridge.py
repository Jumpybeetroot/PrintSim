"""Bridge coupling Kalico/FOC SIL trajectories to full nonlinear per-span belt physics.

Connects PrintSim's Software-in-the-Loop (SIL) motion commands (1D Y/X reversals,
2D CoreXY corners, or smoothed/feedforward Kalico trajectories) directly into:

1. :mod:`printsim.fea.belt_drive_sim` (``build_belt_drive_model`` +
   ``simulate_belt_drive``): exact pulley-tangent spans, Costello nonlinear
   ``EA(T)`` with strict unilateral ``T >= 0``, Galerkin moving-string flapping
   with Wickert-Mote gyroscopic coupling, idler/rotor inertia, and smoothed
   Coulomb rail friction.
2. :mod:`printsim.fea.gantry_racking`: CoreXY gantry yaw-racking inertia,
   structural beam/XY-joint yaw compliance, and dynamic yaw-racking angle /
   nozzle error driven by off-center toolhead Y acceleration and asymmetric
   per-span belt pull.
3. Closed-loop TMC4671 FOC velocity/position cascade with per-motor feedforward
   torque (``equal_50_50`` vs ``span_weighted`` vs ``span_weighted_ff_only``
   AWD torque sharing), encoder quantization, and current / 48 V bus-voltage
   limits, plus a side-by-side comparison helper against the lumped linear
   Kelvin-Voigt plant in :mod:`printsim.sil.plant`.

All internal solver dynamics operate in strict SI units (``m``, ``kg``, ``s``,
``N``, ``rad``, ``A``, ``V``); public configurations, results, and JSON dicts
use explicit suffixed units (``_mm``, ``_um``, ``_n``, ``_hz``, ``_a``, ``_v``,
``_mrad``, ``_arcsec``, ``_deg``, ``_pct``).

Kept strictly outside ``wasm_dispatch.py``.
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from printsim.fea.belt_drive_sim import (
    BeltDriveModel,
    BeltDriveSimResult,
    BeltSimOptions,
    _estimate_dt,
    _span_geometry,
    _span_jacobian,
    build_belt_drive_model,
    gyroscopic_matrix,
    simulate_belt_drive,
    span_flap_frequencies_hz,
)
from printsim.fea.gantry_racking import (
    corexy_gantry_modes,
    gantry_yaw_inertia_kg_m2,
    structural_yaw_compliance_rad_per_nm,
    xy_joint_x_m,
)
from printsim.gcode.trajectory import Trajectory, corner_trajectory
from printsim.geometry.belt_path import chain_reference_angles, evaluate_chain
from printsim.geometry.builder import AssemblyModel, build_assembly

from .plant import FaultConfig, PlantParams, SIL_FOC_DEFAULT_VEL_BW_HZ, simulate_2d_coupled_plant

if TYPE_CHECKING:  # pragma: no cover
    from printsim.schema import PrinterSpec

    from .kalico_bridge import KalicoBundle

_FRICTION_V_EPS_M_S = 1.0e-3
_FRICTION_W_EPS_RAD_S = 1.0
_SUPPORTED_TRACKING_MODES = ("position", "foc_torque")
_SUPPORTED_AWD_MODES = ("span_weighted", "equal_50_50", "span_weighted_ff_only")


# ---------------------------------------------------------------------------
# Configuration & Input Trajectory Types
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class BeltSilConfig:
    """Configuration for coupling SIL trajectories into full nonlinear belt physics."""

    tracking_mode: str = "foc_torque"  # "position" | "foc_torque"
    position_motor_model: str = "stepper"  # "stepper" | "foc_equivalent" (for tracking_mode="position")
    awd_torque_sharing: str = "span_weighted"  # "span_weighted" | "equal_50_50" | "span_weighted_ff_only"
    use_belt_inverse_ff: bool = True
    prestretch_authority: float = 1.0  # 0..1 differential pre-stretch weight in span_weighted mode
    use_kalico_smoother: bool = False
    smoother_name: str = "smooth_mzv"  # "smooth_zv" | "smooth_mzv" | "smooth_convex_kv"

    # FOC motor cascade & electrical limits (used in foc_torque & foc_equivalent modes).
    # Shares SIL_FOC_DEFAULT_VEL_BW_HZ (180 Hz, 4:1 rotor-only cascade) with PlantParams;
    # set foc_pos_bw_hz explicitly to decouple the position loop (e.g. 450 Hz vel / 25 Hz pos).
    foc_vel_bw_hz: float = SIL_FOC_DEFAULT_VEL_BW_HZ
    foc_pos_bw_hz: float | None = None
    encoder_counts_per_rev: int = 4000  # 0 disables encoder quantization
    enforce_motor_limits: bool = True
    supply_voltage_v: float | None = None
    i_peak_max_a: float | None = None
    kt_peak_nm_per_a: float | None = None
    r_phase_ohm: float | None = None

    # Nonlinear per-span belt simulator options
    pretension_n: float | None = None
    flapping: bool = True
    linear_ea: bool = False
    damping: bool = True
    rail_friction: bool = True
    idler_friction: bool = True
    max_flap_modes: int = 6
    flap_cutoff_hz: float = 1500.0
    dt_s: float | None = None
    geometry_step_s: float = 1.0e-3
    fast_preview: bool = False
    n_record: int = 1000
    n_frames: int = 48

    # Tooth-jump / Euler-Eytelwein & GT2 wrap shear criteria
    gt2_mu_eff: float = 0.55
    min_seating_tension_n: float = 2.0
    tooth_shear_per_mm_width_n: float = 16.0

    def to_belt_sim_options(self) -> BeltSimOptions:
        return BeltSimOptions(
            flapping=bool(self.flapping),
            lumped=False,
            max_flap_modes=int(self.max_flap_modes),
            flap_cutoff_hz=float(self.flap_cutoff_hz),
            dt_s=self.dt_s,
            n_frames=int(self.n_frames),
            n_record=int(self.n_record),
            pretension_n=self.pretension_n,
            linear_ea=bool(self.linear_ea),
            damping=bool(self.damping),
            rail_friction=bool(self.rail_friction),
            idler_friction=bool(self.idler_friction),
            geometry_step_s=float(self.geometry_step_s),
            fast_preview=bool(self.fast_preview),
        )


@dataclasses.dataclass
class SilTrajectory:
    """SIL trajectory in friendly mm units with optional per-drive FF overrides."""

    t_s: np.ndarray
    pos_xy_mm: np.ndarray  # (n, 2)
    vel_xy_mm_s: np.ndarray  # (n, 2)
    acc_xy_mm_s2: np.ndarray  # (n, 2)
    move_end_s: float
    label: str = "sil_trajectory"
    iq_ff_by_drive_a: dict[str, np.ndarray] | None = None
    phi_ref_by_drive_rad: dict[str, np.ndarray] | None = None
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_si_trajectory(self) -> Trajectory:
        return Trajectory(
            t_s=np.asarray(self.t_s, dtype=float),
            pos_m=np.asarray(self.pos_xy_mm, dtype=float) * 1e-3,
            vel_m_s=np.asarray(self.vel_xy_mm_s, dtype=float) * 1e-3,
            acc_m_s2=np.asarray(self.acc_xy_mm_s2, dtype=float) * 1e-3,
            label=self.label,
            move_end_s=float(self.move_end_s),
            meta=dict(self.meta),
        )


# ---------------------------------------------------------------------------
# Output & Telemetry Dataclasses (Explicit Suffixed Units)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SpanTelemetry:
    """Per-span tension, slack, and Galerkin flapping metrics."""

    label: str
    chain: str
    branch: str
    length_mm: float
    tension_min_n: float
    tension_max_n: float
    tension_mean_n: float
    slack_pct: float
    went_slack: bool
    flap_peak_um: float
    flap_f1_at_rest_hz: float | None
    flap_main_freq_hz: float | None


@dataclasses.dataclass
class DrivePulleyTelemetry:
    """Per-motor electrical tracking and Euler-Eytelwein tooth-jump telemetry."""

    drive_id: str
    chain: str
    end: str  # "front" | "rear"
    wrap_angle_deg: float
    peak_iq_a: float
    rms_iq_a: float
    peak_vq_v: float
    peak_torque_nm: float
    max_tension_ratio: float
    tooth_jump_ratio_limit: float
    max_tension_diff_n: float
    tooth_shear_limit_n: float
    min_adjacent_tension_n: float
    tooth_jumped: bool
    saturated_current: bool
    saturated_voltage: bool


@dataclasses.dataclass
class YawRackingTelemetry:
    """Dynamic CoreXY gantry yaw-racking response coupled to ``gantry_racking.py``."""

    racking_freq_hz: float
    axis_freq_x_hz: float
    axis_freq_y_hz: float
    racking_toolhead_share_y: float
    toolhead_offset_mm: float
    yaw_inertia_kg_m2: float
    yaw_stiffness_nm_per_rad: float
    peak_yaw_angle_mrad: float
    peak_yaw_angle_arcsec: float
    peak_nozzle_yaw_error_um: float
    rms_nozzle_yaw_error_um: float
    peak_gantry_end_skew_um: float
    yaw_angle_rad: np.ndarray = dataclasses.field(repr=False)
    nozzle_yaw_error_um: np.ndarray = dataclasses.field(repr=False)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "racking_freq_hz": round(self.racking_freq_hz, 2),
            "axis_freq_x_hz": round(self.axis_freq_x_hz, 2),
            "axis_freq_y_hz": round(self.axis_freq_y_hz, 2),
            "racking_toolhead_share_y": round(self.racking_toolhead_share_y, 5),
            "toolhead_offset_mm": round(self.toolhead_offset_mm, 2),
            "yaw_inertia_kg_m2": self.yaw_inertia_kg_m2,
            "yaw_stiffness_nm_per_rad": round(self.yaw_stiffness_nm_per_rad, 2),
            "peak_yaw_angle_mrad": round(self.peak_yaw_angle_mrad, 4),
            "peak_yaw_angle_arcsec": round(self.peak_yaw_angle_arcsec, 2),
            "peak_nozzle_yaw_error_um": round(self.peak_nozzle_yaw_error_um, 3),
            "rms_nozzle_yaw_error_um": round(self.rms_nozzle_yaw_error_um, 3),
            "peak_gantry_end_skew_um": round(self.peak_gantry_end_skew_um, 3),
        }


@dataclasses.dataclass
class BeltSilResult:
    """Complete nonlinear per-span SIL simulation result."""

    printer_name: str
    drive_mode: str
    tracking_mode: str
    awd_torque_sharing: str
    scenario: str
    t_s: np.ndarray = dataclasses.field(repr=False)
    cmd_xy_mm: np.ndarray = dataclasses.field(repr=False)
    actual_xy_mm: np.ndarray = dataclasses.field(repr=False)
    error_xy_um: np.ndarray = dataclasses.field(repr=False)
    tension_n: np.ndarray = dataclasses.field(repr=False)
    flap_mid_um: np.ndarray = dataclasses.field(repr=False)
    motor_iq_a: np.ndarray = dataclasses.field(repr=False)
    motor_vq_v: np.ndarray = dataclasses.field(repr=False)
    motor_ids: list[str]
    spans: list[SpanTelemetry]
    drives: list[DrivePulleyTelemetry]
    yaw_racking: YawRackingTelemetry
    min_span_tension_n: float
    max_span_tension_n: float
    any_slack: bool
    any_tooth_jump: bool
    peak_flap_um: float
    peak_nozzle_error_um: float
    peak_nozzle_error_with_yaw_um: float
    ringing_peak_after_move_um: float
    ringing_rms_after_move_um: float
    peak_iq_a: float
    peak_vq_v: float
    awd_front_rear_iq_ratio: float | None
    awd_front_rear_tension_delta_n: float | None
    pretension_n: float
    move_end_s: float
    dt_s: float
    n_steps: int
    runtime_s: float
    raw_belt_sim: BeltDriveSimResult | None = dataclasses.field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "drive_mode": self.drive_mode,
            "tracking_mode": self.tracking_mode,
            "awd_torque_sharing": self.awd_torque_sharing,
            "scenario": self.scenario,
            "pretension_n": round(self.pretension_n, 3),
            "min_span_tension_n": round(self.min_span_tension_n, 3),
            "max_span_tension_n": round(self.max_span_tension_n, 3),
            "any_slack": self.any_slack,
            "any_tooth_jump": self.any_tooth_jump,
            "peak_flap_um": round(self.peak_flap_um, 3),
            "peak_nozzle_error_um": round(self.peak_nozzle_error_um, 3),
            "peak_nozzle_error_with_yaw_um": round(self.peak_nozzle_error_with_yaw_um, 3),
            "ringing_peak_after_move_um": round(self.ringing_peak_after_move_um, 3),
            "ringing_rms_after_move_um": round(self.ringing_rms_after_move_um, 3),
            "peak_iq_a": round(self.peak_iq_a, 3),
            "peak_vq_v": round(self.peak_vq_v, 3),
            "awd_front_rear_iq_ratio": (
                None if self.awd_front_rear_iq_ratio is None else round(self.awd_front_rear_iq_ratio, 4)
            ),
            "awd_front_rear_tension_delta_n": (
                None if self.awd_front_rear_tension_delta_n is None else round(self.awd_front_rear_tension_delta_n, 3)
            ),
            "move_end_s": round(self.move_end_s, 5),
            "dt_s": self.dt_s,
            "n_steps": self.n_steps,
            "runtime_s": round(self.runtime_s, 4),
            "yaw_racking": self.yaw_racking.to_summary_dict(),
            "spans": [dataclasses.asdict(s) for s in self.spans],
            "drives": [dataclasses.asdict(d) for d in self.drives],
        }


@dataclasses.dataclass
class BedStiffnessPoint:
    """Position-dependent nonlinear belt stiffness, flapping, and yaw-racking metrics."""

    label: str
    u_rel: float
    v_rel: float
    x_mm: float
    y_mm: float
    k_x_n_per_m: float
    k_y_n_per_m: float
    f_x_hz: float
    f_y_hz: float
    f_x_shift_pct: float
    f_y_shift_pct: float
    w_rear: float
    w_front: float
    w_rear_a: float
    w_front_a: float
    w_rear_b: float
    w_front_b: float
    branch_stiffness_n_per_m: dict[str, float]
    longest_span_mm: float
    min_flap_f1_hz: float
    racking_freq_hz: float
    racking_freq_ratio_y: float
    racking_toolhead_share_y: float
    # Optional dynamic reversal probe metrics (populated when run_dynamic_probes=True)
    probe_min_tension_n: float | None = None
    probe_peak_flap_um: float | None = None
    probe_peak_yaw_error_um: float | None = None
    probe_went_slack: bool | None = None
    probe_tooth_jumped: bool | None = None


@dataclasses.dataclass
class BedStiffnessSweepReport:
    """Center-vs-corners stiffness sweep for evaluating Kalico ``[belt_frequency_map]``."""

    printer_name: str
    drive_mode: str
    pretension_n: float
    center_f_x_hz: float
    center_f_y_hz: float
    x_freq_spread_pct: float
    y_freq_spread_pct: float
    corner_vs_center_f_y_ratio_min: float
    corner_vs_center_f_y_ratio_max: float
    max_awd_weight_imbalance: float
    unmapped_max_freq_error_pct: float
    mapped_max_freq_error_pct: float
    points: list[BedStiffnessPoint]
    kalico_belt_frequency_map_cfg: str

    def get(self, label: str) -> BedStiffnessPoint:
        for pt in self.points:
            if pt.label == label:
                return pt
        raise KeyError(f"Unknown bed sweep point {label!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "drive_mode": self.drive_mode,
            "pretension_n": round(self.pretension_n, 3),
            "center_f_x_hz": round(self.center_f_x_hz, 2),
            "center_f_y_hz": round(self.center_f_y_hz, 2),
            "x_freq_spread_pct": round(self.x_freq_spread_pct, 2),
            "y_freq_spread_pct": round(self.y_freq_spread_pct, 2),
            "corner_vs_center_f_y_ratio_min": round(self.corner_vs_center_f_y_ratio_min, 4),
            "corner_vs_center_f_y_ratio_max": round(self.corner_vs_center_f_y_ratio_max, 4),
            "max_awd_weight_imbalance": round(self.max_awd_weight_imbalance, 4),
            "unmapped_max_freq_error_pct": round(self.unmapped_max_freq_error_pct, 2),
            "mapped_max_freq_error_pct": round(self.mapped_max_freq_error_pct, 2),
            "points": [dataclasses.asdict(p) for p in self.points],
        }


@dataclasses.dataclass
class RegimeComparison:
    """Side-by-side linear (``sil/plant.py``) vs nonlinear (``belt_drive_sim.py``) metrics."""

    label: str
    axis: str
    accel_mm_s2: float
    start_xy_mm: tuple[float, float]
    linear_peak_error_um: float
    nonlinear_peak_error_um: float
    nonlinear_peak_error_with_yaw_um: float
    linear_rms_error_um: float
    nonlinear_rms_error_um: float
    linear_ringing_peak_um: float
    nonlinear_ringing_peak_um: float
    waveform_nrmse_pct: float
    tracking_error_delta_um: float
    tracking_error_ratio: float
    linear_peak_iq_a: float
    nonlinear_peak_iq_a: float
    linear_peak_vq_v: float
    nonlinear_peak_vq_v: float
    linear_unclamped_min_tension_n: float
    nonlinear_min_tension_n: float
    nonlinear_any_slack: bool
    nonlinear_any_tooth_jump: bool
    nonlinear_peak_flap_um: float
    nonlinear_peak_yaw_error_um: float
    linear_effective_freq_hz: float
    nonlinear_effective_freq_hz: float
    diverged: bool
    divergence_reasons: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class CornerVsCenterComparison:
    """Spatial frequency-shift divergence between constant-f linear SIL and per-span mechanics."""

    linear_constant_f_x_hz: float
    linear_constant_f_y_hz: float
    nonlinear_center_f_x_hz: float
    nonlinear_center_f_y_hz: float
    nonlinear_corner_f_x_range_hz: tuple[float, float]
    nonlinear_corner_f_y_range_hz: tuple[float, float]
    x_spatial_spread_pct: float
    y_spatial_spread_pct: float
    max_awd_weight_imbalance: float
    center_racking_toolhead_share_y: float
    corner_max_racking_toolhead_share_y: float


@dataclasses.dataclass
class LinearVsNonlinearComparison:
    """Complete side-by-side comparison of ``sil/plant.py`` vs ``belt_drive_sim.py``."""

    printer_name: str
    drive_mode: str
    nominal: RegimeComparison
    high_accel: RegimeComparison | None
    corner_vs_center: CornerVsCenterComparison | None
    agrees_at_nominal: bool
    divergence_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "drive_mode": self.drive_mode,
            "agrees_at_nominal": self.agrees_at_nominal,
            "divergence_reasons": list(self.divergence_reasons),
            "nominal": dataclasses.asdict(self.nominal),
            "high_accel": None if self.high_accel is None else dataclasses.asdict(self.high_accel),
            "corner_vs_center": (
                None if self.corner_vs_center is None else dataclasses.asdict(self.corner_vs_center)
            ),
        }

    def summary_markdown(self) -> str:
        n = self.nominal
        lines = [
            f"### Linear Kelvin-Voigt (`sil/plant.py`) vs Nonlinear Per-Span (`belt_drive_sim.py`) — {self.printer_name}",
            "",
            "| Metric | Linear (`sil/plant.py`) | Nonlinear (`belt_drive_sim.py`) | Delta |",
            "| :--- | :---: | :---: | :---: |",
            f"| Peak tracking error (um) | {n.linear_peak_error_um:.2f} | {n.nonlinear_peak_error_um:.2f} | {n.tracking_error_delta_um:+.2f} |",
            f"| Post-move ringing (um) | {n.linear_ringing_peak_um:.2f} | {n.nonlinear_ringing_peak_um:.2f} | {n.nonlinear_ringing_peak_um - n.linear_ringing_peak_um:+.2f} |",
            f"| Min span tension (N) | {n.linear_unclamped_min_tension_n:.2f} (unclamped) | {n.nonlinear_min_tension_n:.2f} | {n.nonlinear_min_tension_n - n.linear_unclamped_min_tension_n:+.2f} |",
            f"| Peak motor current (A) | {n.linear_peak_iq_a:.2f} | {n.nonlinear_peak_iq_a:.2f} | {n.nonlinear_peak_iq_a - n.linear_peak_iq_a:+.2f} |",
            f"| Span flapping / Yaw err (um) | 0.00 / 0.00 | {n.nonlinear_peak_flap_um:.2f} / {n.nonlinear_peak_yaw_error_um:.2f} | — |",
        ]
        if self.high_accel is not None:
            h = self.high_accel
            lines.append(
                f"| High-accel ({h.accel_mm_s2 / 1e3:.0f}k mm/s^2) slack/jump | not modeled | "
                f"slack={h.nonlinear_any_slack}, jump={h.nonlinear_any_tooth_jump} (minT={h.nonlinear_min_tension_n:.2f} N) | "
                f"err ratio {h.tracking_error_ratio:.2f}x |"
            )
        if self.corner_vs_center is not None:
            c = self.corner_vs_center
            lines.append(
                f"| Corner-vs-center Y freq spread | 0.0% (constant {c.linear_constant_f_y_hz:.1f} Hz) | "
                f"{c.y_spatial_spread_pct:.1f}% ({c.nonlinear_corner_f_y_range_hz[0]:.1f}–{c.nonlinear_corner_f_y_range_hz[1]:.1f} Hz) | — |"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Smoother & Trajectory Builders
# ---------------------------------------------------------------------------


def _eval_smoother_poly(coeffs: Sequence[float], t_sm: float, t_grid: np.ndarray) -> np.ndarray:
    half = 0.5 * t_sm
    w = np.zeros_like(t_grid)
    mask = (t_grid >= -half) & (t_grid <= half)
    u = t_grid[mask]
    val = np.zeros_like(u)
    for c in reversed(coeffs):
        val = val * u + float(c)
    w[mask] = val
    return w


def apply_smoother_kernel(
    pos_m: np.ndarray,
    dt_s: float,
    freq_hz: float,
    damping_ratio: float = 0.06,
    *,
    smoother_name: str = "smooth_mzv",
    kalico_bundle: KalicoBundle | None = None,
) -> tuple[np.ndarray, float]:
    """Convolve a 1D or 2D position series with a Kalico-compatible C2 smoother kernel.

    Uses ``kalico_bundle.shaper_defs`` when supplied; otherwise evaluates a
    zero-dependency continuous raised-cosine / MZV-equivalent smoothing kernel
    calibrated to ``freq_hz`` and ``damping_ratio``.
    """
    arr = np.asarray(pos_m, dtype=float)
    f_hz = max(float(freq_hz), 10.0)
    zeta = max(0.0, min(0.5, float(damping_ratio)))

    if kalico_bundle is not None:
        sd = kalico_bundle.shaper_defs
        smoothers = {s.name: s for s in sd.INPUT_SMOOTHERS}
        if smoother_name not in smoothers:
            raise ValueError(f"Unknown Kalico smoother {smoother_name!r}; available: {sorted(smoothers)}")
        cfg = smoothers[smoother_name]
        coeffs, t_sm = cfg.init_func(f_hz, zeta)
        offset = float(sd.get_smoother_offset(coeffs, t_sm, normalized=True))
        half_n = int(math.ceil((0.5 * float(t_sm) + abs(offset)) / dt_s)) + 2
        tk = np.arange(-half_n, half_n + 1, dtype=float) * dt_s
        w = _eval_smoother_poly(coeffs, float(t_sm), tk + offset)
        w = w / max(float(np.sum(w)), 1e-12)
        t_sm_out = float(t_sm)
    else:
        # Zero-dependency C2 continuous input-smoother kernels aligned with Kalico smoother durations
        name = smoother_name.lower()
        t_period = 1.0 / (f_hz * math.sqrt(max(1.0 - zeta * zeta, 0.25)))
        if name in ("smooth_zv", "zv"):
            t_sm_out = 1.0 * t_period
        elif name in ("smooth_convex_kv", "convex_kv"):
            t_sm_out = 1.25 * t_period
        else:
            # smooth_mzv default duration ~ 1.5 / f_n
            t_sm_out = 1.5 * t_period
        half_n = max(2, int(math.ceil(0.5 * t_sm_out / dt_s)))
        tk = np.arange(-half_n, half_n + 1, dtype=float) * dt_s
        u = np.clip(tk / max(0.5 * t_sm_out, 1e-9), -1.0, 1.0)
        # C2 quartic bell (1 - u^2)^2 gives zero value and zero slope at endpoints
        w = np.where(np.abs(tk) <= 0.5 * t_sm_out, (1.0 - u * u) ** 2, 0.0)
        w = w / max(float(np.sum(w)), 1e-12)

    if arr.ndim == 1:
        padded = np.pad(arr, half_n, mode="edge")
        return np.convolve(padded, w, mode="valid"), t_sm_out
    cols = []
    for c in range(arr.shape[1]):
        padded = np.pad(arr[:, c], half_n, mode="edge")
        cols.append(np.convolve(padded, w, mode="valid"))
    return np.column_stack(cols), t_sm_out


def _c1_pulse_1d(
    t_s: np.ndarray,
    accel_m_s2: float,
    t_jerk: float,
    t_hold: float,
    t_cruise: float,
    t_offset: float = 0.0,
) -> np.ndarray:
    """C1-smooth symmetric +accel / cruise / -decel profile starting at ``t_offset``."""
    tl = t_s - t_offset
    a = np.zeros_like(tl)
    t_j = max(1e-4, float(t_jerk))
    t_h = max(0.0, float(t_hold))
    t_c = max(0.0, float(t_cruise))

    t1 = t_j
    t2 = t_j + t_h
    t3 = 2.0 * t_j + t_h
    t4 = t3 + t_c
    t5 = t4 + t_j
    t6 = t5 + t_h
    t7 = t6 + t_j

    m1 = (tl >= 0.0) & (tl < t1)
    a[m1] = 0.5 * accel_m_s2 * (1.0 - np.cos(math.pi * tl[m1] / t_j))
    m2 = (tl >= t1) & (tl < t2)
    a[m2] = accel_m_s2
    m3 = (tl >= t2) & (tl < t3)
    a[m3] = 0.5 * accel_m_s2 * (1.0 + np.cos(math.pi * (tl[m3] - t2) / t_j))

    m5 = (tl >= t4) & (tl < t5)
    a[m5] = -0.5 * accel_m_s2 * (1.0 - np.cos(math.pi * (tl[m5] - t4) / t_j))
    m6 = (tl >= t5) & (tl < t6)
    a[m6] = -accel_m_s2
    m7 = (tl >= t6) & (tl < t7)
    a[m7] = -0.5 * accel_m_s2 * (1.0 + np.cos(math.pi * (tl[m7] - t6) / t_j))
    return a


def build_1d_reversal_trajectory(
    spec: PrinterSpec,
    *,
    axis: str = "y",
    start_xy_mm: tuple[float, float] | None = None,
    dist_mm: float = 20.0,
    speed_mm_s: float = 400.0,
    accel_mm_s2: float = 40_000.0,
    jerk_time_s: float = 0.002,
    bidirectional: bool = False,
    pause_s: float = 0.004,
    lead_s: float = 0.004,
    settle_s: float = 0.03,
    dt_s: float = 5e-5,
    smooth_hz: float | None = None,
    smooth_zeta: float = 0.06,
    smoother_name: str = "smooth_mzv",
    kalico_bundle: KalicoBundle | None = None,
) -> Trajectory:
    """Build a C1-smooth 1D X or Y move or bidirectional reversal in bed coordinates (SI)."""
    ax = axis.lower()
    if ax not in ("x", "y"):
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
    bx, by, _ = [float(v) for v in spec.kinematics.build_volume_mm]
    if start_xy_mm is None:
        x0, y0 = 0.5 * bx, 0.5 * by
    else:
        x0, y0 = float(start_xy_mm[0]), float(start_xy_mm[1])

    d_abs = max(abs(float(dist_mm)) * 1e-3, 1e-4)
    sgn = 1.0 if dist_mm >= 0.0 else -1.0
    v_max = max(float(speed_mm_s) * 1e-3, 0.02)
    a_max = max(float(accel_mm_s2) * 1e-3, 0.5)
    t_j = max(2e-4, float(jerk_time_s))

    # Distance of one C1 accel+decel pulse with accel peak a_max, hold t_h, cruise t_c:
    # v_peak = a_max * (t_j + t_h), pulse_dist = v_peak * (2 * t_j + t_h + t_c).
    # Choose t_h and t_c to match both d_abs and <= v_max.
    t_h_vmax = max(0.0, v_max / a_max - t_j)
    v_cap = a_max * (t_j + t_h_vmax)
    d_min_at_vmax = v_cap * (2.0 * t_j + t_h_vmax)
    if d_abs >= d_min_at_vmax:
        t_h = t_h_vmax
        t_c = (d_abs - d_min_at_vmax) / max(v_cap, 1e-6)
        a_eff = a_max
    else:
        # Short move: triangular C1 pulse (t_c = 0). Solve a_max*(t_j + t_h)*(2*t_j + t_h) = d_abs
        d_tj_only = 2.0 * a_max * t_j * t_j
        if d_abs >= d_tj_only:
            # t_h^2 + 3 t_j t_h + (2 t_j^2 - d_abs/a_max) = 0
            disc = 9.0 * t_j * t_j - 4.0 * (2.0 * t_j * t_j - d_abs / a_max)
            t_h = max(0.0, 0.5 * (-3.0 * t_j + math.sqrt(max(disc, 0.0))))
            t_c = 0.0
            a_eff = a_max
        else:
            t_h = 0.0
            t_c = 0.0
            a_eff = d_abs / max(2.0 * t_j * t_j, 1e-9)

    t_leg = 2.0 * (2.0 * t_j + t_h) + t_c
    t_move_end = lead_s + (2.0 * t_leg + pause_s if bidirectional else t_leg)
    t_total = t_move_end + max(settle_s, 0.005)
    n = max(int(math.ceil(t_total / dt_s)) + 1, 20)
    t = np.arange(n, dtype=float) * dt_s

    a_1d = sgn * _c1_pulse_1d(t, a_eff, t_j, t_h, t_c, t_offset=lead_s)
    if bidirectional:
        a_1d -= sgn * _c1_pulse_1d(t, a_eff, t_j, t_h, t_c, t_offset=lead_s + t_leg + pause_s)

    # Integrate analytically on uniform grid via cumulative trapezoidal rule
    v_1d = np.zeros(n, dtype=float)
    v_1d[1:] = np.cumsum(0.5 * (a_1d[:-1] + a_1d[1:]) * dt_s)
    p_1d = np.zeros(n, dtype=float)
    p_1d[1:] = np.cumsum(0.5 * (v_1d[:-1] + v_1d[1:]) * dt_s)

    if smooth_hz is not None and smooth_hz > 0.0:
        p_1d, t_sm = apply_smoother_kernel(
            p_1d, dt_s, smooth_hz, smooth_zeta, smoother_name=smoother_name, kalico_bundle=kalico_bundle
        )
        v_1d = np.gradient(p_1d, dt_s)
        a_1d = np.gradient(v_1d, dt_s)
        t_move_end = min(t[-1], t_move_end + 0.5 * t_sm)

    pos = np.tile(np.array([x0 * 1e-3, y0 * 1e-3], dtype=float), (n, 1))
    vel = np.zeros((n, 2), dtype=float)
    acc = np.zeros((n, 2), dtype=float)
    idx = 0 if ax == "x" else 1
    pos[:, idx] += p_1d
    vel[:, idx] = v_1d
    acc[:, idx] = a_1d

    label = f"1d_{ax}_{'reversal' if bidirectional else 'move'}_{accel_mm_s2 / 1e3:.0f}k"
    return Trajectory(
        t_s=t,
        pos_m=pos,
        vel_m_s=vel,
        acc_m_s2=acc,
        label=label,
        move_end_s=float(t_move_end),
        meta={
            "axis": ax,
            "dist_mm": float(dist_mm),
            "speed_mm_s": float(speed_mm_s),
            "accel_mm_s2": float(accel_mm_s2),
            "bidirectional": bool(bidirectional),
            "start_xy_mm": (x0, y0),
        },
    )


def build_2d_corner_trajectory(
    spec: PrinterSpec,
    *,
    start_xy_mm: tuple[float, float] | None = None,
    leg_mm: float = 25.0,
    speed_mm_s: float = 300.0,
    accel_mm_s2: float = 30_000.0,
    settle_s: float = 0.03,
    dt_s: float = 5e-5,
    smooth_x_hz: float | None = None,
    smooth_y_hz: float | None = None,
    smooth_zeta: float = 0.06,
    smoother_name: str = "smooth_mzv",
    kalico_bundle: KalicoBundle | None = None,
) -> Trajectory:
    """Build a 2D CoreXY 90-degree corner trajectory with optional per-axis smoothing."""
    bx, by, _ = [float(v) for v in spec.kinematics.build_volume_mm]
    if start_xy_mm is None:
        start_xy_mm = (max(10.0, 0.5 * bx - 0.5 * leg_mm), max(10.0, 0.5 * by - 0.5 * leg_mm))
    traj = corner_trajectory(
        spec.kinematics,
        start_xy_mm,
        leg_mm=leg_mm,
        speed_mm_s=speed_mm_s,
        accel_mm_s2=accel_mm_s2,
        dt_s=dt_s,
        settle_s=settle_s,
    )
    pos = traj.pos_m.copy()
    t_sm_max = 0.0
    if smooth_x_hz is not None and smooth_x_hz > 0.0:
        pos[:, 0], t_sm_x = apply_smoother_kernel(
            pos[:, 0], dt_s, smooth_x_hz, smooth_zeta, smoother_name=smoother_name, kalico_bundle=kalico_bundle
        )
        t_sm_max = max(t_sm_max, t_sm_x)
    if smooth_y_hz is not None and smooth_y_hz > 0.0:
        pos[:, 1], t_sm_y = apply_smoother_kernel(
            pos[:, 1], dt_s, smooth_y_hz, smooth_zeta, smoother_name=smoother_name, kalico_bundle=kalico_bundle
        )
        t_sm_max = max(t_sm_max, t_sm_y)
    if t_sm_max > 0.0:
        vel = np.column_stack([np.gradient(pos[:, 0], dt_s), np.gradient(pos[:, 1], dt_s)])
        acc = np.column_stack([np.gradient(vel[:, 0], dt_s), np.gradient(vel[:, 1], dt_s)])
        return Trajectory(
            t_s=traj.t_s,
            pos_m=pos,
            vel_m_s=vel,
            acc_m_s2=acc,
            label=f"2d_corner_smoothed_{accel_mm_s2 / 1e3:.0f}k",
            move_end_s=min(float(traj.t_s[-1]), float(traj.move_end_s) + 0.5 * t_sm_max),
            meta=dict(traj.meta, smoothed=True),
        )
    return traj


# ---------------------------------------------------------------------------
# Internal Helpers: Motor Electrical Params, Drive Metadata, Stiffness Eigenproblem
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _MotorElectrical:
    kt_nm_per_a: float
    r_phase_ohm: float
    i_peak_max_a: float
    v_bus_usable_v: float
    rotor_inertia_kg_m2: float
    pulley_radius_m: float


def _resolve_foc_cascade_bw_hz(cfg: BeltSilConfig) -> tuple[float, float]:
    """Resolve `(foc_vel_bw_hz, foc_pos_bw_hz)` for the rotor-only SIL FOC cascade."""
    vel_bw = max(float(cfg.foc_vel_bw_hz), 10.0)
    pos_bw = max(float(cfg.foc_pos_bw_hz), 2.0) if cfg.foc_pos_bw_hz is not None else (vel_bw / 4.0)
    return vel_bw, pos_bw


def _extract_motor_electrical(spec: PrinterSpec, cfg: BeltSilConfig, mdl: BeltDriveModel) -> _MotorElectrical:
    stepper = spec.kinematics.xy_stepper
    v_supply = float(
        cfg.supply_voltage_v
        if cfg.supply_voltage_v is not None
        else getattr(stepper, "supply_voltage_v", 48.0) or 48.0
    )
    v_bus = 0.92 * v_supply
    i_rms = float(getattr(stepper, "rated_current_a", 2.5) or 2.5)
    i_rated_peak = i_rms * math.sqrt(2.0)
    i_peak = float(cfg.i_peak_max_a if cfg.i_peak_max_a is not None else i_rated_peak)
    hold_t = float(getattr(stepper, "holding_torque_nm", 0.55) or 0.55)
    kt = float(cfg.kt_peak_nm_per_a if cfg.kt_peak_nm_per_a is not None else hold_t / max(i_rated_peak, 0.1))
    r_ph = float(cfg.r_phase_ohm if cfg.r_phase_ohm is not None else getattr(stepper, "phase_resistance_ohm", 0.78) or 0.78)
    j_rot = float(getattr(stepper, "rotor_inertia_kg_m2", 6.8e-6) or 6.8e-6)
    r_p = float(mdl.rot_radius[mdl.drive_rot_idx[0]]) if mdl.drive_rot_idx.size else float(spec.gantry.belt.pitch_radius_m)
    return _MotorElectrical(
        kt_nm_per_a=max(kt, 1e-3),
        r_phase_ohm=max(r_ph, 1e-2),
        i_peak_max_a=max(i_peak, 0.2),
        v_bus_usable_v=max(v_bus, 6.0),
        rotor_inertia_kg_m2=max(j_rot, 1e-8),
        pulley_radius_m=max(r_p, 1e-4),
    )


@dataclasses.dataclass(frozen=True)
class _DriveMeta:
    drive_idx: int
    rot_idx: int
    drive_id: str
    chain_id: str
    chain_idx: int
    pulley_idx: int
    end: str  # "front" | "rear"
    wrap_rad: float
    radius_m: float
    in_span_idx: int | None
    out_span_idx: int | None
    active_branch: str | None
    return_branch: str | None


def _inspect_drives(mdl: BeltDriveModel) -> list[_DriveMeta]:
    """Identify each drive pulley's chain, front/rear end, wrap angle, and adjacent spans."""
    geos = [evaluate_chain(ch) for ch in mdl.layout.chains]
    # Map rot_id -> (chain_idx, pulley_idx)
    rot_to_chain_pulley: dict[str, tuple[int, int]] = {}
    drive_ys: list[float] = []
    for ci, ch in enumerate(mdl.layout.chains):
        for pi, p in enumerate(ch.pulleys):
            if p.role == "drive":
                rot_to_chain_pulley[f"{ch.chain_id}:{p.id}"] = (ci, pi)
                drive_ys.append(float(p.center_m[1]))
    y_mid = 0.5 * (min(drive_ys) + max(drive_ys)) if drive_ys else 0.0

    out: list[_DriveMeta] = []
    for di, ri in enumerate(mdl.drive_rot_idx):
        rid = mdl.rot_ids[ri]
        ci, pi = rot_to_chain_pulley[rid]
        p = mdl.layout.chains[ci].pulleys[pi]
        st = p.station.lower()
        pid_l = p.id.lower()
        if any(tok in st or tok in pid_l for tok in ("fr", "fl", "front")):
            end = "front"
        elif any(tok in st or tok in pid_l for tok in ("rr", "rl", "rear")):
            end = "rear"
        else:
            end = "front" if float(p.center_m[1]) < y_mid else "rear"

        wrap = float(geos[ci].wrap_rad[pi])
        if wrap < math.radians(30.0):
            # Defensive fallback for terminal drive without traced wrap arc
            wrap = math.pi
        in_spans = [s for s in range(mdl.n_spans) if mdl.b_mat[s, ri] < 0.0]
        out_spans = [s for s in range(mdl.n_spans) if mdl.b_mat[s, ri] > 0.0]
        in_s = in_spans[0] if in_spans else None
        out_s = out_spans[0] if out_spans else None
        adj_branches = [mdl.span_branch[s] for s in (in_s, out_s) if s is not None]
        active_b = next((b for b in adj_branches if not b.endswith("_ret")), None)
        ret_b = next((b for b in adj_branches if b.endswith("_ret")), None)

        out.append(
            _DriveMeta(
                drive_idx=di,
                rot_idx=int(ri),
                drive_id=rid,
                chain_id=mdl.layout.chains[ci].chain_id,
                chain_idx=ci,
                pulley_idx=pi,
                end=end,
                wrap_rad=wrap,
                radius_m=float(mdl.rot_radius[ri]),
                in_span_idx=in_s,
                out_span_idx=out_s,
                active_branch=active_b,
                return_branch=ret_b,
            )
        )
    return out


def _branch_stiffnesses_at_offset(
    mdl: BeltDriveModel,
    refs: list[np.ndarray],
    dx: float,
    dy: float,
) -> tuple[dict[tuple[int, str], float], np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-branch linear stiffness (N/m) at carriage offset ``(dx, dy)``."""
    lam, ell, _, _, _ = _span_geometry(mdl.layout, mdl.span_defs, refs, dx, dy)
    jac = _span_jacobian(mdl.layout, mdl.span_defs, refs, dx, dy)
    ea0 = float(mdl.meta["ea0_n"])
    k_span = 1.0 / np.maximum(lam / ea0 + mdl.c_ser, 1e-12)
    by_b: dict[tuple[int, str], list[int]] = {}
    for s, d in enumerate(mdl.span_defs):
        by_b.setdefault((d.chain_idx, d.branch_id), []).append(s)
    k_branch: dict[tuple[int, str], float] = {}
    for key, spans in by_b.items():
        k_branch[key] = 1.0 / float(np.sum(1.0 / k_span[spans]))
    return k_branch, lam, ell, jac


def _coupled_axis_eigenfrequencies_at_offset(
    mdl: BeltDriveModel,
    refs: list[np.ndarray],
    dx: float,
    dy: float,
    *,
    rot_k_override: np.ndarray | None = None,
) -> tuple[float, float, float, float, dict[str, float], np.ndarray]:
    """Exact coupled carriage + drive-motor eigenfrequencies of ``BeltDriveModel`` at ``(dx, dy)``.

    Returns ``(f_x_hz, f_y_hz, k_x_locked_n_m, k_y_locked_n_m, branch_k_by_id, ell_m)``.
    """
    k_branch, _, ell, jac = _branch_stiffnesses_at_offset(mdl, refs, dx, dy)
    drive_idx = mdl.drive_rot_idx
    n_d = len(drive_idx)
    n = 2 + n_d
    K = np.zeros((n, n), dtype=float)
    M = np.zeros((n, n), dtype=float)
    M[:2, :2] = mdl.mass_matrix
    k_th = mdl.rot_k_theta if rot_k_override is None else rot_k_override
    for i, ri in enumerate(drive_idx):
        M[2 + i, 2 + i] = max(float(mdl.rot_inertia[ri]), 1e-10)
        K[2 + i, 2 + i] += max(float(k_th[ri]), 1e-6)

    by_b: dict[tuple[int, str], list[int]] = {}
    for s, d in enumerate(mdl.span_defs):
        by_b.setdefault((d.chain_idx, d.branch_id), []).append(s)

    kx_locked = 0.0
    ky_locked = 0.0
    branch_k_by_id: dict[str, float] = {}
    for key, spans in by_b.items():
        kb = k_branch[key]
        branch_k_by_id[key[1]] = kb
        j_sum = np.sum(jac[spans], axis=0)
        kx_locked += float(j_sum[0] ** 2) * kb
        ky_locked += float(j_sum[1] ** 2) * kb
        g = np.zeros(n, dtype=float)
        g[:2] = j_sum
        g[2:] = -np.sum(mdl.b_mat[spans][:, drive_idx], axis=0)
        K += kb * np.outer(g, g)

    l_inv = np.linalg.inv(np.linalg.cholesky(M))
    w2, vec = np.linalg.eigh(l_inv @ K @ l_inv.T)
    phi = l_inv.T @ vec
    freqs = np.sqrt(np.maximum(w2, 0.0)) / (2.0 * math.pi)
    fx = float(freqs[int(np.argmax(np.abs(phi[0, :])))])
    fy = float(freqs[int(np.argmax(np.abs(phi[1, :])))])
    return fx, fy, kx_locked, ky_locked, branch_k_by_id, ell


def _drive_awd_weights(
    drives: list[_DriveMeta],
    branch_k_by_id: dict[str, float],
) -> tuple[np.ndarray, float, float, float, float]:
    """Return per-drive stiffness weight vector plus ``(w_rear_a, w_front_a, w_rear_b, w_front_b)``."""
    n_d = len(drives)
    weights = np.full(n_d, 0.5, dtype=float)
    by_chain: dict[str, list[_DriveMeta]] = {}
    for d in drives:
        by_chain.setdefault(d.chain_id, []).append(d)

    wr_a = wf_a = wr_b = wf_b = 0.5
    for cid, c_drives in by_chain.items():
        if len(c_drives) < 2:
            for d in c_drives:
                weights[d.drive_idx] = 1.0
            continue
        ks = [max(float(branch_k_by_id.get(d.active_branch or "", 1.0)), 1.0) for d in c_drives]
        k_sum = sum(ks)
        for d, kd in zip(c_drives, ks):
            w = kd / k_sum
            weights[d.drive_idx] = w
            if cid.upper().startswith("A"):
                if d.end == "rear":
                    wr_a = w
                else:
                    wf_a = w
            elif cid.upper().startswith("B"):
                if d.end == "rear":
                    wr_b = w
                else:
                    wf_b = w
    return weights, wr_a, wf_a, wr_b, wf_b


# ---------------------------------------------------------------------------
# Yaw-Racking Post-Integration (Coupled to gantry_racking.py + Per-Span Tensions)
# ---------------------------------------------------------------------------


def _compute_yaw_racking(
    assembly: AssemblyModel,
    mdl: BeltDriveModel,
    refs: list[np.ndarray],
    t_s: np.ndarray,
    xy_m: np.ndarray,
    tension_n: np.ndarray,
    y_acc_m_s2: np.ndarray,
) -> YawRackingTelemetry:
    """Integrate gantry yaw racking ``theta(t)`` driven by off-center inertia + asymmetric spans."""
    spec = assembly.spec
    bx, by, _ = [float(v) * 1e-3 for v in spec.kinematics.build_volume_mm]
    x_mid_bed = float(np.mean(xy_m[:, 0]))
    y_mid_bed = float(np.mean(xy_m[:, 1]))
    u_mid = float(np.clip(x_mid_bed / max(bx, 1e-6), 0.02, 0.98))
    v_mid = float(np.clip(y_mid_bed / max(by, 1e-6), 0.02, 0.98))

    i_g, _, m_th = gantry_yaw_inertia_kg_m2(assembly)
    x_l, x_r = xy_joint_x_m(assembly)
    yaw_c = structural_yaw_compliance_rad_per_nm(assembly)
    gm = corexy_gantry_modes(
        assembly,
        u_mid,
        v_mid,
        inertia=(i_g, float(assembly.y_moving_mass_kg), m_th),
        yaw_compliance=yaw_c,
        joint_x=(x_l, x_r),
    )

    a_half = max(0.5 * (x_r - x_l), 0.05)
    # Bed-coordinate center of XY joints
    x_c_bed = 0.5 * bx
    d_series = xy_m[:, 0] - x_c_bed  # toolhead offset from beam center (m)
    d_mid = float(np.mean(d_series))

    if gm is not None:
        f_rack = max(float(gm["racking_freq_hz"]), 10.0)
        f_ax_x = float(gm["x"]["axis_freq_hz"])
        f_ax_y = float(gm["y"]["axis_freq_hz"])
        rack_share_y = float(gm["y"]["racking"]["toolhead_share"])
    else:
        f_rack = 180.0
        f_ax_x = 120.0
        f_ax_y = 100.0
        rack_share_y = 0.0

    i_mid = max(i_g + m_th * d_mid * d_mid, 1e-6)
    k_theta = i_mid * (2.0 * math.pi * f_rack) ** 2
    zeta_rack = max(float(mdl.meta.get("zeta_belt", 0.05)), 0.02)

    # Identify spans touching left vs right XY-joints so per-span belt asymmetry drives yaw
    left_mask = np.zeros(mdl.n_spans, dtype=bool)
    right_mask = np.zeros(mdl.n_spans, dtype=bool)
    for s, sd in enumerate(mdl.span_defs):
        ch = mdl.layout.chains[sd.chain_idx]
        stations = {ch.pulleys[sd.up_pulley].station, ch.pulleys[sd.dn_pulley].station}
        if "xy_l" in stations:
            left_mask[s] = True
        if "xy_r" in stations:
            right_mask[s] = True

    ref_bed = np.asarray(mdl.ref_bed_xy_m, dtype=float)
    jac_mid = _span_jacobian(
        mdl.layout, mdl.span_defs, refs, x_mid_bed - float(ref_bed[0]), y_mid_bed - float(ref_bed[1])
    )
    jy_left = np.where(left_mask, jac_mid[:, 1], 0.0)
    jy_right = np.where(right_mask, jac_mid[:, 1], 0.0)

    # Net Y force on right vs left XY-joint: F_y = -sum(T_s * J_{s,y})
    fy_left = -(tension_n @ jy_left)
    fy_right = -(tension_n @ jy_right)
    m_belt_asym = a_half * (fy_right - fy_left)
    # Subtract static t=0 equilibrium offset (just like BeltDriveModel hold_start)
    m_belt_asym = m_belt_asym - float(m_belt_asym[0])

    # Total yaw excitation torque: M_z(t) = -m_th * d(t) * ydd(t) + M_belt_asym(t)
    m_z = -m_th * d_series * y_acc_m_s2 + m_belt_asym

    # Integrate (I_g + m_th * d^2) * theta'' + c_th * theta' + k_th * theta = M_z(t) via sub-stepped RK4
    n = len(t_s)
    theta = np.zeros(n, dtype=float)
    th = 0.0
    thd = 0.0
    if n > 1:
        dt_rec = float(t_s[1] - t_s[0])
        sub = max(1, int(math.ceil(dt_rec * 24.0 * f_rack)))
        h = dt_rec / float(sub)
        for k in range(n - 1):
            m0_k, m1_k = float(m_z[k]), float(m_z[k + 1])
            d0_k, d1_k = float(d_series[k]), float(d_series[k + 1])
            for j in range(sub):
                f0 = j / float(sub)
                f_mid = (j + 0.5) / float(sub)
                f1 = (j + 1.0) / float(sub)

                def _acc(th_v: float, thd_v: float, frac: float) -> float:
                    d_v = d0_k + frac * (d1_k - d0_k)
                    m_v = m0_k + frac * (m1_k - m0_k)
                    i_v = max(i_g + m_th * d_v * d_v, 1e-6)
                    c_v = 2.0 * zeta_rack * math.sqrt(k_theta * i_v)
                    return (m_v - c_v * thd_v - k_theta * th_v) / i_v

                k1_x, k1_v = thd, _acc(th, thd, f0)
                k2_x, k2_v = thd + 0.5 * h * k1_v, _acc(th + 0.5 * h * k1_x, thd + 0.5 * h * k1_v, f_mid)
                k3_x, k3_v = thd + 0.5 * h * k2_v, _acc(th + 0.5 * h * k2_x, thd + 0.5 * h * k2_v, f_mid)
                k4_x, k4_v = thd + h * k3_v, _acc(th + h * k3_x, thd + h * k3_v, f1)
                th += (h / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
                thd += (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
            theta[k + 1] = th

    nozzle_err_um = (d_series * theta) * 1e6
    peak_th_rad = float(np.max(np.abs(theta))) if n else 0.0
    return YawRackingTelemetry(
        racking_freq_hz=f_rack,
        axis_freq_x_hz=f_ax_x,
        axis_freq_y_hz=f_ax_y,
        racking_toolhead_share_y=rack_share_y,
        toolhead_offset_mm=d_mid * 1e3,
        yaw_inertia_kg_m2=i_mid,
        yaw_stiffness_nm_per_rad=k_theta,
        peak_yaw_angle_mrad=peak_th_rad * 1e3,
        peak_yaw_angle_arcsec=math.degrees(peak_th_rad) * 3600.0,
        peak_nozzle_yaw_error_um=float(np.max(np.abs(nozzle_err_um))) if n else 0.0,
        rms_nozzle_yaw_error_um=float(np.sqrt(np.mean(nozzle_err_um * nozzle_err_um))) if n else 0.0,
        peak_gantry_end_skew_um=(2.0 * a_half * peak_th_rad) * 1e6,
        yaw_angle_rad=theta,
        nozzle_yaw_error_um=nozzle_err_um,
    )


# ---------------------------------------------------------------------------
# Telemetry Extraction (Spans + Drive Pulley Tooth-Jump)
# ---------------------------------------------------------------------------


def _build_span_and_drive_telemetry(
    spec: PrinterSpec,
    mdl: BeltDriveModel,
    cfg: BeltSilConfig,
    elec: _MotorElectrical,
    drives_meta: list[_DriveMeta],
    t_s: np.ndarray,
    tension_n: np.ndarray,
    flap_mid_m: np.ndarray,
    motor_iq_a: np.ndarray,
    motor_vq_v: np.ndarray,
    move_end_s: float,
) -> tuple[list[SpanTelemetry], list[DrivePulleyTelemetry]]:
    """Build per-span and per-drive telemetry including Euler-Eytelwein tooth-jump flags."""
    dt_rec = float(t_s[1] - t_s[0]) if t_s.size > 1 else 1.0
    after = t_s > move_end_s
    ell0 = np.asarray(mdl.meta["ell0"], dtype=float)
    mode_counts = mdl.mode_mask.sum(axis=1).astype(int)

    spans: list[SpanTelemetry] = []
    for s, lbl in enumerate(mdl.span_labels):
        tn = tension_n[:, s]
        w = flap_mid_m[:, s]
        f_peak = None
        seg = w[after] if int(np.sum(after)) >= 32 else w
        if mode_counts[s] > 0 and float(np.max(np.abs(seg))) > 1e-12 and seg.size > 16:
            wd = (seg - np.mean(seg)) * np.hanning(seg.size)
            n_fft = 8 * seg.size
            spec_w = np.abs(np.fft.rfft(wd, n=n_fft))
            freqs = np.fft.rfftfreq(n_fft, dt_rec)
            spec_w[freqs < 5.0] = 0.0
            f_peak = float(freqs[int(np.argmax(spec_w))])
        ell = float(ell0[s])
        f1 = (
            float(span_flap_frequencies_hz(mdl.t0_n, mdl.mu_kg_m, ell, mdl.ei_nm2, 0.0, 1)[0])
            if ell > 1e-4
            else None
        )
        t_min = float(np.min(tn))
        spans.append(
            SpanTelemetry(
                label=lbl,
                chain=mdl.span_chain[s],
                branch=mdl.span_branch[s],
                length_mm=round(ell * 1e3, 2),
                tension_min_n=round(t_min, 3),
                tension_max_n=round(float(np.max(tn)), 3),
                tension_mean_n=round(float(np.mean(tn)), 3),
                slack_pct=round(100.0 * float(np.mean(tn <= 1e-6)), 2),
                went_slack=bool(t_min <= 1e-6),
                flap_peak_um=round(float(np.max(np.abs(w))) * 1e6, 3),
                flap_f1_at_rest_hz=None if f1 is None else round(f1, 1),
                flap_main_freq_hz=None if f_peak is None else round(f_peak, 1),
            )
        )

    belt_w_mm = float(spec.gantry.belt.hardware_width_mm)
    min_seat = float(cfg.min_seating_tension_n)
    drives: list[DrivePulleyTelemetry] = []
    for dm in drives_meta:
        iq_d = motor_iq_a[:, dm.drive_idx]
        vq_d = motor_vq_v[:, dm.drive_idx]
        t_in = tension_n[:, dm.in_span_idx] if dm.in_span_idx is not None else np.full_like(t_s, mdl.t0_n)
        t_out = tension_n[:, dm.out_span_idx] if dm.out_span_idx is not None else np.full_like(t_s, mdl.t0_n)
        t_tight = np.maximum(t_in, t_out)
        t_slack = np.minimum(t_in, t_out)
        t_diff = t_tight - t_slack

        ratio_limit = math.exp(float(cfg.gt2_mu_eff) * dm.wrap_rad)
        shear_limit = belt_w_mm * float(cfg.tooth_shear_per_mm_width_n) * (dm.wrap_rad / math.pi)
        ratios = np.where(t_tight > min_seat, t_tight / np.maximum(t_slack, 0.05), 1.0)
        max_ratio = float(np.max(ratios)) if ratios.size else 1.0
        max_diff = float(np.max(t_diff)) if t_diff.size else 0.0
        min_adj = float(np.min(t_slack)) if t_slack.size else mdl.t0_n

        # Tooth-jump conditions (aligned with sil/nonlinear_belt.py + actual belt_path wrap angle)
        seat_jump = bool(np.any((t_slack < min_seat) & (t_diff > 0.25 * max(mdl.t0_n, 1.0))))
        ratio_jump = bool(max_ratio > ratio_limit)
        shear_jump = bool(max_diff > shear_limit)
        jumped = seat_jump or ratio_jump or shear_jump

        pk_iq = float(np.max(np.abs(iq_d))) if iq_d.size else 0.0
        rms_iq = float(np.sqrt(np.mean(iq_d * iq_d))) if iq_d.size else 0.0
        pk_vq = float(np.max(np.abs(vq_d))) if vq_d.size else 0.0
        drives.append(
            DrivePulleyTelemetry(
                drive_id=dm.drive_id,
                chain=dm.chain_id,
                end=dm.end,
                wrap_angle_deg=round(math.degrees(dm.wrap_rad), 1),
                peak_iq_a=round(pk_iq, 3),
                rms_iq_a=round(rms_iq, 3),
                peak_vq_v=round(pk_vq, 3),
                peak_torque_nm=round(pk_iq * elec.kt_nm_per_a, 4),
                max_tension_ratio=round(max_ratio, 3),
                tooth_jump_ratio_limit=round(ratio_limit, 3),
                max_tension_diff_n=round(max_diff, 3),
                tooth_shear_limit_n=round(shear_limit, 2),
                min_adjacent_tension_n=round(min_adj, 3),
                tooth_jumped=jumped,
                saturated_current=bool(cfg.enforce_motor_limits and pk_iq >= 0.995 * elec.i_peak_max_a),
                saturated_voltage=bool(cfg.enforce_motor_limits and pk_vq >= 0.995 * elec.v_bus_usable_v),
            )
        )
    return spans, drives


# ---------------------------------------------------------------------------
# Closed-Loop FOC Torque + Full Nonlinear Per-Span Integrator
# ---------------------------------------------------------------------------


def _causal_kv_prestretch_2d(
    t_s: np.ndarray,
    acc_m_s2: np.ndarray,
    f_x_hz: float,
    f_y_hz: float,
    zeta: float,
) -> np.ndarray:
    """Exact 1-pole causal Kelvin-Voigt belt-stretch inverse ``(2*zeta/wn)*du/dt + u = a/wn^2``."""
    n = len(t_s)
    u = np.zeros((n, 2), dtype=float)
    if n < 2:
        return u
    dt = float(t_s[1] - t_s[0])
    for ax, f_hz in ((0, f_x_hz), (1, f_y_hz)):
        wn = 2.0 * math.pi * max(float(f_hz), 10.0)
        tau = 2.0 * max(float(zeta), 1e-3) / wn
        alpha = dt / (tau + dt)
        inv_wn2 = 1.0 / (wn * wn)
        a_col = acc_m_s2[:, ax]
        u_col = u[:, ax]
        cur = 0.0
        for i in range(1, n):
            cur += alpha * (a_col[i] * inv_wn2 - cur)
            u_col[i] = cur
    return u


def _simulate_foc_torque_belt_drive(
    mdl: BeltDriveModel,
    refs: list[np.ndarray],
    drives_meta: list[_DriveMeta],
    elec: _MotorElectrical,
    traj: Trajectory,
    cfg: BeltSilConfig,
    *,
    iq_ff_override: dict[str, np.ndarray] | None = None,
    phi_ref_override: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Integrate ``BeltDriveModel`` with closed-loop TMC4671 FOC cascade & AWD torque sharing."""
    lay = mdl.layout
    n_s, n_r, kmax = mdl.n_spans, mdl.n_rot, mdl.n_modes
    rot_drive = mdl.drive_rot_idx
    n_d = len(rot_drive)
    is_awd = lay.drive_mode == "awd" and n_d >= 4
    awd_mode = cfg.awd_torque_sharing.lower()

    ref = np.array(mdl.ref_bed_xy_m, dtype=float)
    t_tr = traj.t_s
    qc_tr = traj.pos_m - ref
    vc_tr = traj.vel_m_s
    ac_tr = traj.acc_m_s2
    dt_tr = float(t_tr[1] - t_tr[0])
    t0_tr = float(t_tr[0])
    t_end = float(t_tr[-1])
    t_dur = max(t_end - t0_tr, 0.0)
    n_tr = len(t_tr)

    # Precompute geometry along commanded path
    n_g = max(int(math.ceil(t_dur / cfg.geometry_step_s)) + 1, 2)
    t_g = np.linspace(t0_tr, t_end, n_g)
    qc_g = np.column_stack([np.interp(t_g, t_tr, qc_tr[:, 0]), np.interp(t_g, t_tr, qc_tr[:, 1])])
    lam_g = np.zeros((n_g, n_s), dtype=float)
    ell_g = np.zeros((n_g, n_s), dtype=float)
    nrm_g = np.zeros((n_g, n_s, 2), dtype=float)
    jac_g = np.zeros((n_g, n_s, 2), dtype=float)
    prev_dx = float("nan")
    prev_dy = float("nan")
    for k in range(n_g):
        dx_k, dy_k = float(qc_g[k, 0]), float(qc_g[k, 1])
        if k > 0 and dx_k == prev_dx and dy_k == prev_dy:
            lam_g[k] = lam_g[k - 1]
            ell_g[k] = ell_g[k - 1]
            nrm_g[k] = nrm_g[k - 1]
            jac_g[k] = jac_g[k - 1]
        else:
            lam_g[k], ell_g[k], nrm_g[k], _, _ = _span_geometry(lay, mdl.span_defs, refs, dx_k, dy_k)
            jac_g[k] = _span_jacobian(lay, mdl.span_defs, refs, dx_k, dy_k)
            prev_dx, prev_dy = dx_k, dy_k

    # Local locked-motor belt frequencies & branch weights at move midpoint for KV belt-inverse
    # and AWD sharing. Because torque feedforward (iq_ff) cancels belt load & rotor inertia,
    # the motor follows phi_ref tightly and belt stretch is governed by the locked-motor belt stiffness.
    dx_mid = float(np.mean(qc_tr[:, 0]))
    dy_mid = float(np.mean(qc_tr[:, 1]))
    vel_bw_hz, pos_bw_hz = _resolve_foc_cascade_bw_hz(cfg)
    omega_bw = 2.0 * math.pi * vel_bw_hz
    kp_p = 2.0 * math.pi * pos_bw_hz
    kp_v_nm = elec.rotor_inertia_kg_m2 * omega_bw  # N*m / (rad/s)
    _, _, kx_lock, ky_lock, branch_k_mid, _ = _coupled_axis_eigenfrequencies_at_offset(
        mdl, refs, dx_mid, dy_mid
    )
    fx_loc = math.sqrt(max(kx_lock, 1.0) / max(float(mdl.mass_matrix[0, 0]), 1e-4)) / (2.0 * math.pi)
    fy_loc = math.sqrt(max(ky_lock, 1.0) / max(float(mdl.mass_matrix[1, 1]), 1e-4)) / (2.0 * math.pi)
    drive_weights, _, _, _, _ = _drive_awd_weights(drives_meta, branch_k_mid)

    lam_ref = np.asarray(mdl.meta["lam0"], dtype=float)
    feed = 1.0 / (1.0 + float(mdl.law.g_of(mdl.t0_n)))

    # Nominal kinematic motor angle & Jacobian along geometry grid
    phi_g = np.zeros((n_g, n_d), dtype=float)
    dphi_g = np.zeros((n_g, n_d, 2), dtype=float)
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

    # Precompute per-drive reference angle, velocity, and feedforward current on trajectory grid
    zeta_belt = float(mdl.meta.get("zeta_belt", 0.05))
    if cfg.use_belt_inverse_ff:
        u_kv_tr = _causal_kv_prestretch_2d(t_tr, ac_tr, fx_loc, fy_loc, zeta_belt)
    else:
        u_kv_tr = np.zeros((n_tr, 2), dtype=float)

    # Interpolate kinematic phi_g, dphi_g onto t_tr
    phi_ref_tr = np.zeros((n_tr, n_d), dtype=float)
    g_phi_tr = np.zeros((n_tr, n_d, 2), dtype=float)
    qc_g_tr = np.column_stack([np.interp(t_tr, t_g, qc_g[:, 0]), np.interp(t_tr, t_g, qc_g[:, 1])])
    for i in range(n_d):
        g0 = np.interp(t_tr, t_g, dphi_g[:, i, 0])
        g1 = np.interp(t_tr, t_g, dphi_g[:, i, 1])
        g_phi_tr[:, i, 0] = g0
        g_phi_tr[:, i, 1] = g1
        ph_kin = (
            np.interp(t_tr, t_g, phi_g[:, i])
            + g0 * (qc_tr[:, 0] - qc_g_tr[:, 0])
            + g1 * (qc_tr[:, 1] - qc_g_tr[:, 1])
        )
        # Differential pre-stretch scaling in AWD span_weighted mode
        if is_awd and awd_mode == "span_weighted" and cfg.use_belt_inverse_ff:
            auth = max(0.0, min(1.0, float(cfg.prestretch_authority)))
            scale_i = (1.0 - auth) + auth * (0.5 / max(float(drive_weights[i]), 0.1))
        else:
            scale_i = 1.0
        phi_ref_tr[:, i] = ph_kin + scale_i * (g0 * u_kv_tr[:, 0] + g1 * u_kv_tr[:, 1])

    if phi_ref_override:
        for dm in drives_meta:
            if dm.drive_id in phi_ref_override:
                phi_ref_tr[:, dm.drive_idx] = np.asarray(phi_ref_override[dm.drive_id], dtype=float)

    phid_ref_tr = np.column_stack([np.gradient(phi_ref_tr[:, i], dt_tr) for i in range(n_d)]) if n_d else np.zeros((n_tr, 0))
    phidd_ref_tr = np.column_stack([np.gradient(phid_ref_tr[:, i], dt_tr) for i in range(n_d)]) if n_d else np.zeros((n_tr, 0))

    # Build per-drive feedforward current iq_ff_tr (A)
    iq_ff_tr = np.zeros((n_tr, n_d), dtype=float)
    f_des_tr = ac_tr @ mdl.mass_matrix.T
    if cfg.rail_friction:
        f_des_tr[:, 0] += float(mdl.rail_friction_n[0]) * np.tanh(vc_tr[:, 0] / _FRICTION_V_EPS_M_S)
        f_des_tr[:, 1] += float(mdl.rail_friction_n[1]) * np.tanh(vc_tr[:, 1] / _FRICTION_V_EPS_M_S)

    # Weight matrix W for load-torque distribution across drives
    if is_awd and awd_mode == "span_weighted_ff_only":
        w_vec = drive_weights.copy()
    elif is_awd and awd_mode == "span_weighted":
        auth = max(0.0, min(1.0, float(cfg.prestretch_authority)))
        w_vec = (1.0 - auth) * drive_weights + auth * 0.5
    else:
        w_vec = np.full(n_d, 0.5 if is_awd else 1.0, dtype=float)

    # Precompute mean G_phi (2 x n_d) — nearly constant on CoreXY, update per sample via 2x2 solve
    g_mean = np.mean(g_phi_tr, axis=0).T  # (2, n_d)
    W_diag = np.diag(w_vec)
    gwgt = g_mean @ W_diag @ g_mean.T
    if n_d and np.linalg.cond(gwgt) < 1e10:
        pinv_w = W_diag @ g_mean.T @ np.linalg.inv(gwgt)  # (n_d, 2)
        tau_load_tr = f_des_tr @ pinv_w.T  # (n_tr, n_d)
    else:
        tau_load_tr = np.zeros((n_tr, n_d), dtype=float)

    # Return-span differential pre-stretch FF torque in AWD span_weighted mode
    if is_awd and awd_mode == "span_weighted" and cfg.use_belt_inverse_ff:
        # Differential motor angle relative to kinematic angle
        dphi_kv = np.zeros((n_tr, n_d), dtype=float)
        for i in range(n_d):
            auth = max(0.0, min(1.0, float(cfg.prestretch_authority)))
            scale_i = (1.0 - auth) + auth * (0.5 / max(float(drive_weights[i]), 0.1))
            dphi_kv[:, i] = scale_i * (g_phi_tr[:, i, 0] * u_kv_tr[:, 0] + g_phi_tr[:, i, 1] * u_kv_tr[:, 1])
        by_chain_ret: dict[int, list[int]] = {}
        for s, sd in enumerate(mdl.span_defs):
            if sd.branch_id.endswith("_ret"):
                by_chain_ret.setdefault(sd.chain_idx, []).append(s)
        for ci, ret_spans in by_chain_ret.items():
            k_ret = float(branch_k_mid.get(mdl.span_defs[ret_spans[0]].branch_id, 0.0))
            if k_ret <= 0.0:
                continue
            b_ret_drive = np.sum(mdl.b_mat[ret_spans][:, rot_drive], axis=0)  # (n_d,)
            # dT_ret = -k_ret * (b_ret_drive @ dphi_kv)
            dt_ret = -k_ret * (dphi_kv @ b_ret_drive)  # (n_tr,)
            tau_load_tr -= np.outer(dt_ret, b_ret_drive)

    for i, ri in enumerate(rot_drive):
        tau_tot = tau_load_tr[:, i] + float(mdl.rot_inertia[ri]) * phidd_ref_tr[:, i]
        iq_ff_tr[:, i] = tau_tot / elec.kt_nm_per_a

    if iq_ff_override:
        for dm in drives_meta:
            if dm.drive_id in iq_ff_override:
                iq_ff_tr[:, dm.drive_idx] = np.asarray(iq_ff_override[dm.drive_id], dtype=float)

    # Initial rotor angles: drives at phi_ref_tr[0], free idlers in equilibrium
    dm0 = (lam_g[0] - lam_ref) * feed
    phi0 = np.zeros(n_r, dtype=float)
    if n_r:
        if n_d:
            phi0[rot_drive] = phi_ref_tr[0]
            free_rot = np.array([i for i in range(n_r) if not mdl.rot_is_drive[i]], dtype=int)
            if free_rot.size:
                rhs_free = dm0 - mdl.b_mat[:, rot_drive] @ phi_ref_tr[0]
                phi0[free_rot] = np.linalg.lstsq(mdl.b_mat[:, free_rot], rhs_free, rcond=None)[0]
        else:
            phi0 = np.linalg.lstsq(mdl.b_mat, dm0, rcond=None)[0]
    hold_start = mdl.t0_n * np.sum(jac_g[0], axis=0)

    # Estimate stable RK4 timestep accounting for both belt/flap modes and FOC bandwidth
    dt_belt = float(cfg.dt_s) if cfg.dt_s is not None else _estimate_dt(mdl)
    dt_foc = 0.25 / max(omega_bw, 1.0)
    dt = min(dt_belt, dt_foc)
    n_steps = max(int(math.ceil(t_dur / dt)), 1)
    dt = t_dur / n_steps

    # Hoist invariants for fast RK4 integration
    mask_full = mdl.mode_mask
    has_flap = bool(kmax and mask_full.any())
    k_eff = int(np.max(np.sum(mask_full, axis=1))) if has_flap else 0
    o_flap = 4 + 2 * n_r
    n_sk = n_s * k_eff
    state_size = o_flap + (2 * n_sk if has_flap else 0)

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
    drag = mdl.rot_drag_nm
    has_drag = bool(np.any(drag > 0.0))
    rot_r_back_t = mdl.rot_radius * mdl.rot_back_tension
    minv = mdl.mass_inv
    m00, m01 = float(minv[0, 0]), float(minv[0, 1])
    m10, m11 = float(minv[1, 0]), float(minv[1, 1])
    fr0, fr1 = float(mdl.rail_friction_n[0]), float(mdl.rail_friction_n[1])
    has_rail_fr = bool(fr0 > 0.0 or fr1 > 0.0)
    inv_fr_v_eps = 1.0 / _FRICTION_V_EPS_M_S
    inv_fr_w_eps = 1.0 / _FRICTION_W_EPS_RAD_S
    hold0, hold1 = float(hold_start[0]), float(hold_start[1])
    law_solve = mdl.law.solve

    if has_flap:
        upx_ca_dnx_cb = mdl.up_body_x[:, None] * c_a_eff[None, :] + mdl.dn_body_x[:, None] * c_b_eff[None, :]
        upy_ca_dny_cb = mdl.up_body_y[:, None] * c_a_eff[None, :] + mdl.dn_body_y[:, None] * c_b_eff[None, :]
    else:
        upx_ca_dnx_cb = np.zeros((n_s, 0))
        upy_ca_dny_cb = np.zeros((n_s, 0))

    # FOC controller constants (angular coordinates)
    kt = elec.kt_nm_per_a
    r_ph = elec.r_phase_ohm
    i_lim = elec.i_peak_max_a if cfg.enforce_motor_limits else 1e6
    v_lim = elec.v_bus_usable_v if cfg.enforce_motor_limits else 1e6
    kp_v_a = kp_v_nm / kt  # A / (rad/s)
    enc_rad = (2.0 * math.pi / float(cfg.encoder_counts_per_rev)) if cfg.encoder_counts_per_rev > 0 else 0.0

    # Forward differences for vectorized chunk interpolation
    dlam_g = np.diff(lam_g, axis=0)
    djac_g = np.diff(jac_g, axis=0)
    dell_g = np.diff(ell_g, axis=0)
    dnrm_g = np.diff(nrm_g, axis=0)
    dqc_g = np.diff(qc_g, axis=0)
    dqc_tr = np.diff(qc_tr, axis=0)
    dphi_ref_tr = np.diff(phi_ref_tr, axis=0)
    dphid_ref_tr = np.diff(phid_ref_tr, axis=0)
    diq_ff_tr = np.diff(iq_ff_tr, axis=0)
    inv_dtg = (n_g - 1) / max(t_dur, 1e-12)
    inv_dtr = 1.0 / dt_tr
    g_clamp = n_g - 1.000001
    tr_clamp = n_tr - 1.000001

    def _prepare_chunk(step_start: int, step_end: int):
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
        phi_ref_c = phi_ref_tr[ktr] + wtr1 * dphi_ref_tr[ktr]
        phid_ref_c = phid_ref_tr[ktr] + wtr1 * dphid_ref_tr[ktr]
        iq_ff_c = iq_ff_tr[ktr] + wtr1 * diq_ff_tr[ktr]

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
            qc_c,
            phi_ref_c,
            phid_ref_c,
            iq_ff_c,
            inv_ell2_c,
            pi2_4_c,
            pi2_2_c,
            four_inv_ell_c,
            two_inv_ell_c,
            ei_mu_kk4_c,
            nrm_fx_c,
            nrm_fy_c,
        )

    y = np.zeros(state_size, dtype=float)
    y[0:2] = qc_tr[0]
    y[4 : 4 + n_r] = phi0

    k1 = np.empty(state_size, dtype=float)
    k2 = np.empty(state_size, dtype=float)
    k3 = np.empty(state_size, dtype=float)
    k4 = np.empty(state_size, dtype=float)
    y_tmp = np.empty(state_size, dtype=float)
    t_warm = np.full(n_s, mdl.t0_n, dtype=float)
    # ZOH encoder angle held constant across RK4 sub-stages of one control step
    phi_q_hold = phi0[rot_drive].copy() if n_d else np.zeros(0, dtype=float)

    rec_stride = max(1, int(math.ceil(n_steps / max(int(cfg.n_record) - 1, 1))))
    rec_t: list[float] = []
    rec_qc: list[np.ndarray] = []
    rec_q: list[np.ndarray] = []
    rec_qdd_y: list[float] = []
    rec_t_n: list[np.ndarray] = []
    rec_w: list[np.ndarray] = []
    rec_iq: list[np.ndarray] = []
    rec_vq: list[np.ndarray] = []
    zero_flap_mid = np.zeros(n_s, dtype=float)

    h = dt
    half_h = 0.5 * h
    h_sixth = h / 6.0
    chunk_steps = 512

    lam_eff_c = jac_c = qc_c = phi_ref_c = phid_ref_c = iq_ff_c = None
    inv_ell2_c = pi2_4_c = pi2_2_c = four_inv_ell_c = two_inv_ell_c = None
    ei_mu_kk4_c = nrm_fx_c = nrm_fy_c = None

    def _foc_current_and_voltage(ci: int, phid_d: np.ndarray, phi_q_d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v_cmd = phid_ref_c[ci] + kp_p * (phi_ref_c[ci] - phi_q_d)
        iq_raw = iq_ff_c[ci] + kp_v_a * (v_cmd - phid_d)
        iq = np.clip(iq_raw, -i_lim, i_lim)
        if cfg.enforce_motor_limits:
            bemf = kt * phid_d
            iq_hi = (v_lim - bemf) / r_ph
            iq_lo = (-v_lim - bemf) / r_ph
            iq = np.clip(iq, iq_lo, iq_hi)
        vq = np.abs(iq * r_ph + kt * phid_d)
        return iq, vq

    def _compute_forces_and_tension(ci: int, yv: np.ndarray) -> tuple[np.ndarray, float, float]:
        q = yv[0:2]
        qd = yv[2:4]
        phi = yv[4 : 4 + n_r]
        phid = yv[4 + n_r : o_flap]
        jac = jac_c[ci]
        m_s = m0 + bmat @ phi
        delta = lam_eff_c[ci] + jac @ q - m_s
        if has_flap:
            wq = yv[o_flap : o_flap + n_sk].reshape(n_s, k_eff)
            wd = yv[o_flap + n_sk :].reshape(n_s, k_eff)
            delta += pi2_4_c[ci] * ((wq * wq) @ mm2_eff)
        t_el = law_solve(delta, m_s, c_ser, t_warm)
        t_warm[:] = t_el
        if has_damp:
            ddot = jac @ qd - bmat @ phid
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
        return tens, fq0, fq1

    def _rhs_into(ci: int, yv: np.ndarray, out: np.ndarray) -> None:
        qd = yv[2:4]
        phid = yv[4 + n_r : o_flap]
        tens, fq0, fq1 = _compute_forces_and_tension(ci, yv)
        qdd0 = m00 * fq0 + m01 * fq1
        qdd1 = m10 * fq0 + m11 * fq1

        out[0] = qd[0]
        out[1] = qd[1]
        out[2] = qdd0
        out[3] = qdd1

        torque = bmat_T @ tens + rot_r_back_t
        if n_d:
            iq_d, _ = _foc_current_and_voltage(ci, phid[rot_drive], phi_q_hold)
            torque[rot_drive] += kt * iq_d
        if has_drag:
            torque -= drag * np.tanh(phid * inv_fr_w_eps)
        phidd = torque * inv_j_rot

        out[4 : 4 + n_r] = phid
        out[4 + n_r : o_flap] = phidd

        if has_flap:
            wq = yv[o_flap : o_flap + n_sk].reshape(n_s, k_eff)
            wd = yv[o_flap + n_sk :].reshape(n_s, k_eff)
            out[o_flap : o_flap + n_sk] = yv[o_flap + n_sk :]
            v = cmat @ phid
            vdot = cmat @ phidd
            c2 = tens * inv_mu - v * v
            np.maximum(c2, 0.0, out=c2)
            om2 = (c2 * inv_ell2_c[ci])[:, None] * mm_pi2_eff + ei_mu_kk4_c[ci]
            wdd = -om2 * wq
            if has_zeta_w:
                wdd -= (two_zeta_w * np.sqrt(om2)) * wd
            wdd -= ((four_inv_ell_c[ci] * v)[:, None] * wd + (two_inv_ell_c[ci] * vdot)[:, None] * wq) @ gmat_T
            wdd += qdd0 * nrm_fx_c[ci] + qdd1 * nrm_fy_c[ci]
            if not all_modes_active:
                wdd *= mask_eff
            out[o_flap + n_sk :] = wdd.ravel()

    def _record(ci: int, t: float, yv: np.ndarray) -> None:
        tens, fq0, fq1 = _compute_forces_and_tension(ci, yv)
        qdd1 = m10 * fq0 + m11 * fq1
        phid_d = yv[4 + n_r : o_flap][rot_drive] if n_d else np.zeros(0, dtype=float)
        phi_d = yv[4 : 4 + n_r][rot_drive] if n_d else np.zeros(0, dtype=float)
        phi_q_d = np.round(phi_d / enc_rad) * enc_rad if (enc_rad > 0.0 and n_d) else phi_d
        iq_d, vq_d = _foc_current_and_voltage(ci, phid_d, phi_q_d) if n_d else (np.zeros(0), np.zeros(0))
        rec_t.append(t)
        rec_qc.append(qc_c[ci] + ref)
        rec_q.append(yv[0:2] + ref)
        rec_qdd_y.append(float(qdd1))
        rec_t_n.append(tens.copy())
        if has_flap:
            wq = yv[o_flap : o_flap + n_sk].reshape(n_s, k_eff)
            rec_w.append(wq @ sin_mid_eff)
        else:
            rec_w.append(zero_flap_mid.copy())
        rec_iq.append(iq_d.copy())
        rec_vq.append(vq_d.copy())

    for chunk_start in range(0, n_steps, chunk_steps):
        chunk_end = min(chunk_start + chunk_steps, n_steps)
        (
            lam_eff_c,
            jac_c,
            qc_c,
            phi_ref_c,
            phid_ref_c,
            iq_ff_c,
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
            _record(0, t0_tr, y)

        for local_s in range(chunk_end - chunk_start):
            step = chunk_start + local_s + 1
            ci0 = 2 * local_s
            ci_half = ci0 + 1
            ci1 = ci0 + 2

            if n_d:
                phi_d_now = y[4 : 4 + n_r][rot_drive]
                phi_q_hold = np.round(phi_d_now / enc_rad) * enc_rad if enc_rad > 0.0 else phi_d_now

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
                    raise FloatingPointError(f"FOC belt drive integration diverged at t = {t0_tr + step * h:.4f} s")
            if step % rec_stride == 0 or step == n_steps:
                _record(ci1, t0_tr + step * h, y)

    return {
        "t_s": np.array(rec_t, dtype=float),
        "cmd_xy_m": np.array(rec_qc, dtype=float),
        "xy_m": np.array(rec_q, dtype=float),
        "y_acc_m_s2": np.array(rec_qdd_y, dtype=float),
        "tension_n": np.array(rec_t_n, dtype=float),
        "flap_mid_m": np.array(rec_w, dtype=float),
        "motor_iq_a": np.array(rec_iq, dtype=float),
        "motor_vq_v": np.array(rec_vq, dtype=float),
        "dt_s": dt,
        "n_steps": n_steps,
    }


# ---------------------------------------------------------------------------
# Main Public Entry Point: run_belt_sil()
# ---------------------------------------------------------------------------


def run_belt_sil(
    spec: PrinterSpec,
    trajectory: Trajectory | SilTrajectory,
    config: BeltSilConfig | None = None,
    *,
    assembly: AssemblyModel | None = None,
    model: BeltDriveModel | None = None,
    kalico_bundle: KalicoBundle | None = None,
) -> BeltSilResult:
    """Run a 1D or 2D SIL trajectory through PrintSim's full nonlinear per-span belt + yaw-racking physics.

    Supports both:
    - ``tracking_mode="position"``: executes ``build_belt_drive_model()`` +
      ``simulate_belt_drive()`` directly (with stepper or FOC-equivalent motor
      spring-damper tracking).
    - ``tracking_mode="foc_torque"``: executes ``build_belt_drive_model()`` +
      closed-loop TMC4671 FOC velocity/position cascade with per-motor FF
      torque sharing (``equal_50_50``, ``span_weighted``,
      ``span_weighted_ff_only``), encoder quantization, and current/voltage limits.
    """
    t_start = time.perf_counter()
    cfg = config or BeltSilConfig()
    mode = cfg.tracking_mode.lower()
    if mode not in _SUPPORTED_TRACKING_MODES:
        raise ValueError(f"Unsupported tracking_mode={mode!r}; expected one of {_SUPPORTED_TRACKING_MODES}")
    awd_mode = cfg.awd_torque_sharing.lower()
    if awd_mode not in _SUPPORTED_AWD_MODES:
        raise ValueError(f"Unsupported awd_torque_sharing={awd_mode!r}; expected one of {_SUPPORTED_AWD_MODES}")

    asm = assembly if assembly is not None else build_assembly(spec)
    opt = cfg.to_belt_sim_options()
    mdl = model if model is not None else build_belt_drive_model(asm, opt)
    refs = [chain_reference_angles(ch, evaluate_chain(ch)) for ch in mdl.layout.chains]
    elec = _extract_motor_electrical(spec, cfg, mdl)
    drives_meta = _inspect_drives(mdl)

    # Normalize trajectory
    iq_ff_ov = None
    phi_ref_ov = None
    if isinstance(trajectory, SilTrajectory):
        iq_ff_ov = trajectory.iq_ff_by_drive_a
        phi_ref_ov = trajectory.phi_ref_by_drive_rad
        traj = trajectory.to_si_trajectory()
    else:
        traj = trajectory

    # Optional input smoothing before running the plant
    if cfg.use_kalico_smoother:
        dx_m = float(np.mean(traj.pos_m[:, 0])) - float(mdl.ref_bed_xy_m[0])
        dy_m = float(np.mean(traj.pos_m[:, 1])) - float(mdl.ref_bed_xy_m[1])
        fx_loc, fy_loc, _, _, _, _ = _coupled_axis_eigenfrequencies_at_offset(mdl, refs, dx_m, dy_m)
        dt_tr = float(traj.t_s[1] - traj.t_s[0])
        zeta_b = float(mdl.meta.get("zeta_belt", 0.06))
        px_sm, t_sm_x = apply_smoother_kernel(
            traj.pos_m[:, 0], dt_tr, fx_loc, zeta_b, smoother_name=cfg.smoother_name, kalico_bundle=kalico_bundle
        )
        py_sm, t_sm_y = apply_smoother_kernel(
            traj.pos_m[:, 1], dt_tr, fy_loc, zeta_b, smoother_name=cfg.smoother_name, kalico_bundle=kalico_bundle
        )
        pos_sm = np.column_stack([px_sm, py_sm])
        vel_sm = np.column_stack([np.gradient(px_sm, dt_tr), np.gradient(py_sm, dt_tr)])
        acc_sm = np.column_stack([np.gradient(vel_sm[:, 0], dt_tr), np.gradient(vel_sm[:, 1], dt_tr)])
        traj = Trajectory(
            t_s=traj.t_s,
            pos_m=pos_sm,
            vel_m_s=vel_sm,
            acc_m_s2=acc_sm,
            label=f"{traj.label}_smoothed",
            move_end_s=min(float(traj.t_s[-1]), float(traj.move_end_s) + 0.5 * max(t_sm_x, t_sm_y)),
            meta=dict(traj.meta, smoothed=True),
        )

    raw_sim: BeltDriveSimResult | None = None
    if mode == "position":
        # Optionally swap motor spring-damper to FOC-equivalent gains on a shallow copy
        mdl_run = mdl
        if cfg.position_motor_model.lower() == "foc_equivalent":
            vel_bw_hz, pos_bw_hz = _resolve_foc_cascade_bw_hz(cfg)
            omega_bw = 2.0 * math.pi * vel_bw_hz
            b_foc = elec.rotor_inertia_kg_m2 * omega_bw
            k_foc = b_foc * (2.0 * math.pi * pos_bw_hz)
            rk = mdl.rot_k_theta.copy()
            rb = mdl.rot_b_theta.copy()
            rk[mdl.drive_rot_idx] = k_foc
            rb[mdl.drive_rot_idx] = b_foc
            mdl_run = dataclasses.replace(mdl, rot_k_theta=rk, rot_b_theta=rb, magnetic_pole_pairs=0.0)

        # If KV belt-inverse FF is requested in position mode, pre-stretch the commanded carriage path
        traj_cmd = traj
        if cfg.use_belt_inverse_ff:
            dx_m = float(np.mean(traj.pos_m[:, 0])) - float(mdl.ref_bed_xy_m[0])
            dy_m = float(np.mean(traj.pos_m[:, 1])) - float(mdl.ref_bed_xy_m[1])
            fx_loc, fy_loc, _, _, _, _ = _coupled_axis_eigenfrequencies_at_offset(mdl_run, refs, dx_m, dy_m)
            u_kv = _causal_kv_prestretch_2d(
                traj.t_s, traj.acc_m_s2, fx_loc, fy_loc, float(mdl_run.meta.get("zeta_belt", 0.05))
            )
            dt_tr = float(traj.t_s[1] - traj.t_s[0])
            pos_ps = traj.pos_m + u_kv
            vel_ps = np.column_stack([np.gradient(pos_ps[:, 0], dt_tr), np.gradient(pos_ps[:, 1], dt_tr)])
            acc_ps = np.column_stack([np.gradient(vel_ps[:, 0], dt_tr), np.gradient(vel_ps[:, 1], dt_tr)])
            traj_cmd = Trajectory(
                t_s=traj.t_s,
                pos_m=pos_ps,
                vel_m_s=vel_ps,
                acc_m_s2=acc_ps,
                label=traj.label,
                move_end_s=traj.move_end_s,
                meta=dict(traj.meta),
            )

        raw_sim = simulate_belt_drive(asm, traj_cmd, opt, model=mdl_run)
        t_s = raw_sim.t_s
        # Compare actual carriage position against the original un-prestretched target trajectory!
        cmd_xy_m = np.column_stack([
            np.interp(t_s, traj.t_s, traj.pos_m[:, 0]),
            np.interp(t_s, traj.t_s, traj.pos_m[:, 1]),
        ])
        xy_m = raw_sim.xy_m
        tension_n = raw_sim.tension_n
        flap_mid_m = raw_sim.flap_mid_m
        dt_s = raw_sim.dt_s
        n_steps = raw_sim.n_steps

        # Reconstruct motor torque / equivalent current & voltage from belt pull + rotor acceleration
        dt_rec = float(t_s[1] - t_s[0]) if t_s.size > 1 else 1.0
        n_d = len(mdl_run.drive_rot_idx)
        motor_iq_a = np.zeros((len(t_s), n_d), dtype=float)
        motor_vq_v = np.zeros((len(t_s), n_d), dtype=float)
        for dm in drives_meta:
            phi_d = raw_sim.motor_angle_rad[:, dm.drive_idx]
            phid_d = np.gradient(phi_d, dt_rec) if len(t_s) > 2 else np.zeros_like(phi_d)
            phidd_d = np.gradient(phid_d, dt_rec) if len(t_s) > 2 else np.zeros_like(phi_d)
            tau_belt = -(tension_n @ mdl_run.b_mat[:, dm.rot_idx])
            tau_mot = float(mdl_run.rot_inertia[dm.rot_idx]) * phidd_d + tau_belt
            iq_d = tau_mot / elec.kt_nm_per_a
            motor_iq_a[:, dm.drive_idx] = iq_d
            motor_vq_v[:, dm.drive_idx] = np.abs(iq_d * elec.r_phase_ohm + elec.kt_nm_per_a * phid_d)

        # Compute clean Y acceleration directly from recorded belt tensions + rail friction
        ref_bed = np.asarray(mdl_run.ref_bed_xy_m, dtype=float)
        jac_mid = _span_jacobian(
            mdl_run.layout,
            mdl_run.span_defs,
            refs,
            float(np.mean(xy_m[:, 0])) - float(ref_bed[0]),
            float(np.mean(xy_m[:, 1])) - float(ref_bed[1]),
        )
        hold_y = mdl_run.t0_n * float(np.sum(jac_mid[:, 1]))
        vy_rec = np.gradient(xy_m[:, 1], dt_rec) if len(t_s) > 2 else np.zeros(len(t_s))
        fy_net = hold_y - (tension_n @ jac_mid[:, 1])
        if cfg.rail_friction:
            fy_net = fy_net - float(mdl_run.rail_friction_n[1]) * np.tanh(vy_rec / _FRICTION_V_EPS_M_S)
        y_acc_m_s2 = fy_net / max(float(mdl_run.mass_matrix[1, 1]), 1e-3)
    else:
        foc_out = _simulate_foc_torque_belt_drive(
            mdl,
            refs,
            drives_meta,
            elec,
            traj,
            cfg,
            iq_ff_override=iq_ff_ov,
            phi_ref_override=phi_ref_ov,
        )
        t_s = foc_out["t_s"]
        cmd_xy_m = foc_out["cmd_xy_m"]
        xy_m = foc_out["xy_m"]
        y_acc_m_s2 = foc_out["y_acc_m_s2"]
        tension_n = foc_out["tension_n"]
        flap_mid_m = foc_out["flap_mid_m"]
        motor_iq_a = foc_out["motor_iq_a"]
        motor_vq_v = foc_out["motor_vq_v"]
        dt_s = float(foc_out["dt_s"])
        n_steps = int(foc_out["n_steps"])

    # Compute telemetry
    spans, drives = _build_span_and_drive_telemetry(
        spec, mdl, cfg, elec, drives_meta, t_s, tension_n, flap_mid_m, motor_iq_a, motor_vq_v, float(traj.move_end_s)
    )
    yaw_racking = _compute_yaw_racking(asm, mdl, refs, t_s, xy_m, tension_n, y_acc_m_s2)

    err_xy_um = (xy_m - cmd_xy_m) * 1e6
    err_norm_um = np.linalg.norm(err_xy_um, axis=1)
    err_with_yaw_um = np.hypot(err_xy_um[:, 0], err_xy_um[:, 1] + yaw_racking.nozzle_yaw_error_um)
    after = t_s > float(traj.move_end_s)

    # AWD front vs rear torque sharing & tension balance diagnostics
    front_drives = [d for d in drives if d.end == "front"]
    rear_drives = [d for d in drives if d.end == "rear"]
    awd_iq_ratio: float | None = None
    awd_t_delta: float | None = None
    if front_drives and rear_drives:
        front_rms = float(np.mean([d.rms_iq_a for d in front_drives]))
        rear_rms = float(np.mean([d.rms_iq_a for d in rear_drives]))
        awd_iq_ratio = front_rms / max(rear_rms, 1e-6) if (front_rms > 1e-6 or rear_rms > 1e-6) else 1.0
        front_min_t = float(min(d.min_adjacent_tension_n for d in front_drives))
        rear_min_t = float(min(d.min_adjacent_tension_n for d in rear_drives))
        awd_t_delta = front_min_t - rear_min_t

    return BeltSilResult(
        printer_name=spec.name,
        drive_mode=str(mdl.layout.drive_mode),
        tracking_mode=mode,
        awd_torque_sharing=awd_mode if mdl.layout.drive_mode == "awd" else "2wd_single",
        scenario=traj.label,
        t_s=t_s,
        cmd_xy_mm=cmd_xy_m * 1e3,
        actual_xy_mm=xy_m * 1e3,
        error_xy_um=err_xy_um,
        tension_n=tension_n,
        flap_mid_um=flap_mid_m * 1e6,
        motor_iq_a=motor_iq_a,
        motor_vq_v=motor_vq_v,
        motor_ids=[d.drive_id for d in drives_meta],
        spans=spans,
        drives=drives,
        yaw_racking=yaw_racking,
        min_span_tension_n=float(np.min(tension_n)),
        max_span_tension_n=float(np.max(tension_n)),
        any_slack=bool(any(s.went_slack for s in spans)),
        any_tooth_jump=bool(any(d.tooth_jumped for d in drives)),
        peak_flap_um=float(np.max(np.abs(flap_mid_m))) * 1e6 if flap_mid_m.size else 0.0,
        peak_nozzle_error_um=float(np.max(err_norm_um)) if err_norm_um.size else 0.0,
        peak_nozzle_error_with_yaw_um=float(np.max(err_with_yaw_um)) if err_with_yaw_um.size else 0.0,
        ringing_peak_after_move_um=float(np.max(err_norm_um[after])) if after.any() else 0.0,
        ringing_rms_after_move_um=float(np.sqrt(np.mean(err_norm_um[after] ** 2))) if after.any() else 0.0,
        peak_iq_a=float(np.max(np.abs(motor_iq_a))) if motor_iq_a.size else 0.0,
        peak_vq_v=float(np.max(np.abs(motor_vq_v))) if motor_vq_v.size else 0.0,
        awd_front_rear_iq_ratio=awd_iq_ratio,
        awd_front_rear_tension_delta_n=awd_t_delta,
        pretension_n=float(mdl.t0_n),
        move_end_s=float(traj.move_end_s),
        dt_s=dt_s,
        n_steps=n_steps,
        runtime_s=time.perf_counter() - t_start,
        raw_belt_sim=raw_sim,
    )


# ---------------------------------------------------------------------------
# Bed-Position Stiffness Sweep & Kalico [belt_frequency_map] Evaluation
# ---------------------------------------------------------------------------


DEFAULT_BED_POSITIONS_UV: tuple[tuple[str, float, float], ...] = (
    ("center", 0.50, 0.50),
    ("front_left", 0.08, 0.08),
    ("front_right", 0.92, 0.08),
    ("rear_left", 0.08, 0.92),
    ("rear_right", 0.92, 0.92),
)


def _format_kalico_belt_frequency_map_cfg(
    bx_mm: float,
    by_mm: float,
    mdl: BeltDriveModel,
    refs: list[np.ndarray],
    margin_frac: float = 0.08,
) -> str:
    """Emit a 3x3 Kalico ``[belt_frequency_map]`` section from true per-span eigenfrequencies."""
    us = (margin_frac, 0.5, 1.0 - margin_frac)
    vs = (margin_frac, 0.5, 1.0 - margin_frac)
    xs = [u * bx_mm for u in us]
    ys = [v * by_mm for v in vs]
    fxs: list[float] = []
    fys: list[float] = []
    for v in vs:
        for u in us:
            dx = (u * bx_mm) * 1e-3 - float(mdl.ref_bed_xy_m[0])
            dy = (v * by_mm) * 1e-3 - float(mdl.ref_bed_xy_m[1])
            fx, fy, _, _, _, _ = _coupled_axis_eigenfrequencies_at_offset(mdl, refs, dx, dy)
            fxs.append(fx)
            fys.append(fy)
    lines = [
        "[belt_frequency_map]",
        "x_points: " + ", ".join(f"{x:.1f}" for x in xs),
        "y_points: " + ", ".join(f"{y:.1f}" for y in ys),
        "freq_x: " + ", ".join(f"{f:.2f}" for f in fxs),
        "freq_y: " + ", ".join(f"{f:.2f}" for f in fys),
    ]
    return "\n".join(lines)


def sweep_bed_stiffness_map(
    spec: PrinterSpec,
    *,
    positions_uv: Sequence[tuple[str, float, float]] = DEFAULT_BED_POSITIONS_UV,
    config: BeltSilConfig | None = None,
    assembly: AssemblyModel | None = None,
    model: BeltDriveModel | None = None,
    kalico_map_residual_frac: float = 0.25,
    run_dynamic_probes: bool = False,
    probe_axis: str = "y",
    probe_accel_mm_s2: float = 35_000.0,
    probe_dist_mm: float = 12.0,
) -> BedStiffnessSweepReport:
    """Sweep true nonlinear per-span stiffness, flapping, AWD weights, and yaw racking across the bed.

    Evaluates center vs corners to benchmark Kalico ``[belt_frequency_map]``
    and AWD torque-sharing against exact tangent-span geometry.
    """
    cfg = config or BeltSilConfig(fast_preview=True)
    asm = assembly if assembly is not None else build_assembly(spec)
    opt = cfg.to_belt_sim_options()
    mdl = model if model is not None else build_belt_drive_model(asm, opt)
    refs = [chain_reference_angles(ch, evaluate_chain(ch)) for ch in mdl.layout.chains]
    drives_meta = _inspect_drives(mdl)

    bx_mm, by_mm, _ = [float(v) for v in spec.kinematics.build_volume_mm]
    inertia = gantry_yaw_inertia_kg_m2(asm)
    yaw_c = structural_yaw_compliance_rad_per_nm(asm)
    joint_x = xy_joint_x_m(asm)

    # Reference center frequencies
    dx_c = 0.5 * bx_mm * 1e-3 - float(mdl.ref_bed_xy_m[0])
    dy_c = 0.5 * by_mm * 1e-3 - float(mdl.ref_bed_xy_m[1])
    fx_c, fy_c, _, _, _, _ = _coupled_axis_eigenfrequencies_at_offset(mdl, refs, dx_c, dy_c)

    points: list[BedStiffnessPoint] = []
    for label, u_rel, v_rel in positions_uv:
        x_mm = float(u_rel) * bx_mm
        y_mm = float(v_rel) * by_mm
        dx = x_mm * 1e-3 - float(mdl.ref_bed_xy_m[0])
        dy = y_mm * 1e-3 - float(mdl.ref_bed_xy_m[1])
        fx, fy, kx, ky, branch_k, ell_m = _coupled_axis_eigenfrequencies_at_offset(mdl, refs, dx, dy)
        _, wr_a, wf_a, wr_b, wf_b = _drive_awd_weights(drives_meta, branch_k)
        w_rear = 0.5 * (wr_a + wr_b)
        w_front = 0.5 * (wf_a + wf_b)

        # Longest free span & its lowest flapping fundamental at (u, v)
        ell_max = float(np.max(ell_m)) if ell_m.size else 0.0
        f_flap_min = (
            float(span_flap_frequencies_hz(mdl.t0_n, mdl.mu_kg_m, max(ell_max, 1e-4), mdl.ei_nm2, 0.0, 1)[0])
            if ell_max > 1e-4
            else 0.0
        )

        gm = corexy_gantry_modes(
            asm, float(u_rel), float(v_rel), inertia=inertia, yaw_compliance=yaw_c, joint_x=joint_x
        )
        rack_f = float(gm["racking_freq_hz"]) if gm is not None else 0.0
        rack_ratio_y = float(gm["y"]["racking"]["freq_ratio"]) if gm is not None else 0.0
        rack_share_y = float(gm["y"]["racking"]["toolhead_share"]) if gm is not None else 0.0

        p_min_t = p_flap = p_yaw = None
        p_slack = p_jump = None
        if run_dynamic_probes:
            # Keep reversal strictly inside bed boundaries
            dir_sgn = 1.0 if (v_rel <= 0.5 if probe_axis.lower() == "y" else u_rel <= 0.5) else -1.0
            traj_p = build_1d_reversal_trajectory(
                spec,
                axis=probe_axis,
                start_xy_mm=(x_mm, y_mm),
                dist_mm=dir_sgn * abs(probe_dist_mm),
                speed_mm_s=min(float(spec.kinematics.max_velocity_mm_s), 400.0),
                accel_mm_s2=probe_accel_mm_s2,
                settle_s=0.02,
            )
            res_p = run_belt_sil(spec, traj_p, config=cfg, assembly=asm, model=mdl)
            p_min_t = round(res_p.min_span_tension_n, 3)
            p_flap = round(res_p.peak_flap_um, 3)
            p_yaw = round(res_p.yaw_racking.peak_nozzle_yaw_error_um, 3)
            p_slack = res_p.any_slack
            p_jump = res_p.any_tooth_jump

        points.append(
            BedStiffnessPoint(
                label=label,
                u_rel=float(u_rel),
                v_rel=float(v_rel),
                x_mm=round(x_mm, 2),
                y_mm=round(y_mm, 2),
                k_x_n_per_m=round(kx, 1),
                k_y_n_per_m=round(ky, 1),
                f_x_hz=round(fx, 2),
                f_y_hz=round(fy, 2),
                f_x_shift_pct=round(100.0 * (fx - fx_c) / max(fx_c, 1e-6), 2),
                f_y_shift_pct=round(100.0 * (fy - fy_c) / max(fy_c, 1e-6), 2),
                w_rear=round(w_rear, 4),
                w_front=round(w_front, 4),
                w_rear_a=round(wr_a, 4),
                w_front_a=round(wf_a, 4),
                w_rear_b=round(wr_b, 4),
                w_front_b=round(wf_b, 4),
                branch_stiffness_n_per_m={k: round(v, 1) for k, v in branch_k.items()},
                longest_span_mm=round(ell_max * 1e3, 2),
                min_flap_f1_hz=round(f_flap_min, 2),
                racking_freq_hz=round(rack_f, 2),
                racking_freq_ratio_y=round(rack_ratio_y, 3),
                racking_toolhead_share_y=round(rack_share_y, 5),
                probe_min_tension_n=p_min_t,
                probe_peak_flap_um=p_flap,
                probe_peak_yaw_error_um=p_yaw,
                probe_went_slack=p_slack,
                probe_tooth_jumped=p_jump,
            )
        )

    fxs = [p.f_x_hz for p in points]
    fys = [p.f_y_hz for p in points]
    x_spread_pct = 100.0 * (max(fxs) - min(fxs)) / max(fx_c, 1e-6)
    y_spread_pct = 100.0 * (max(fys) - min(fys)) / max(fy_c, 1e-6)
    unmapped_err_pct = max(
        max(abs(p.f_x_shift_pct) for p in points),
        max(abs(p.f_y_shift_pct) for p in points),
    )
    mapped_err_pct = unmapped_err_pct * max(0.0, min(1.0, float(kalico_map_residual_frac)))
    max_imb = max(max(abs(p.w_front_a - p.w_rear_a), abs(p.w_front_b - p.w_rear_b)) for p in points)

    cfg_text = _format_kalico_belt_frequency_map_cfg(bx_mm, by_mm, mdl, refs)
    return BedStiffnessSweepReport(
        printer_name=spec.name,
        drive_mode=str(mdl.layout.drive_mode),
        pretension_n=float(mdl.t0_n),
        center_f_x_hz=round(fx_c, 2),
        center_f_y_hz=round(fy_c, 2),
        x_freq_spread_pct=round(x_spread_pct, 2),
        y_freq_spread_pct=round(y_spread_pct, 2),
        corner_vs_center_f_y_ratio_min=round(min(fys) / max(fy_c, 1e-6), 4),
        corner_vs_center_f_y_ratio_max=round(max(fys) / max(fy_c, 1e-6), 4),
        max_awd_weight_imbalance=round(max_imb, 4),
        unmapped_max_freq_error_pct=round(unmapped_err_pct, 2),
        mapped_max_freq_error_pct=round(mapped_err_pct, 2),
        points=points,
        kalico_belt_frequency_map_cfg=cfg_text,
    )


def compare_awd_torque_sharing(
    spec: PrinterSpec,
    *,
    start_xy_mm: tuple[float, float] = (30.0, 30.0),
    axis: str = "y",
    accel_mm_s2: float = 50_000.0,
    dist_mm: float = 15.0,
    speed_mm_s: float = 400.0,
    base_config: BeltSilConfig | None = None,
    assembly: AssemblyModel | None = None,
) -> dict[str, BeltSilResult]:
    """Compare ``equal_50_50``, ``span_weighted_ff_only``, and ``span_weighted`` on true per-span AWD physics."""
    asm = assembly if assembly is not None else build_assembly(spec)
    base = base_config or BeltSilConfig(tracking_mode="foc_torque", fast_preview=True)
    mdl = build_belt_drive_model(asm, base.to_belt_sim_options())
    traj = build_1d_reversal_trajectory(
        spec,
        axis=axis,
        start_xy_mm=start_xy_mm,
        dist_mm=dist_mm,
        speed_mm_s=speed_mm_s,
        accel_mm_s2=accel_mm_s2,
        settle_s=0.025,
    )
    results: dict[str, BeltSilResult] = {}
    for mode in ("equal_50_50", "span_weighted_ff_only", "span_weighted"):
        cfg_m = dataclasses.replace(base, tracking_mode="foc_torque", awd_torque_sharing=mode)
        results[mode] = run_belt_sil(spec, traj, config=cfg_m, assembly=asm, model=mdl)
    return results


# ---------------------------------------------------------------------------
# Side-by-Side Linear (sil/plant.py) vs Nonlinear (belt_drive_sim.py) Comparison
# ---------------------------------------------------------------------------


def _run_linear_plant_on_1d_traj(
    params: PlantParams,
    traj: Trajectory,
    *,
    axis: str,
    w_rear_true: float,
    use_belt_inverse_ff: bool,
    pretension_n: float,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute ``sil/plant.py`` on the exact same 1D trajectory for apples-to-apples comparison."""
    is_y = axis.lower() == "y"
    idx = 1 if is_y else 0
    dt_p = float(params.dt_plant_s)
    t0_tr = float(traj.t_s[0])
    t_end = float(traj.t_s[-1])
    t_dur = max(t_end - t0_tr, 0.0)
    n_p = max(int(math.ceil(t_dur / dt_p)) + 1, 20)
    t_grid = t0_tr + np.arange(n_p, dtype=float) * dt_p

    # Relative displacement starting from 0 so sil/plant.py runs cleanly
    p0_m = float(traj.pos_m[0, idx])
    x_rel_m = np.interp(t_grid, traj.t_s, traj.pos_m[:, idx] - p0_m)
    v_rel_m_s = np.interp(t_grid, traj.t_s, traj.vel_m_s[:, idx])
    a_rel_m_s2 = np.interp(t_grid, traj.t_s, traj.acc_m_s2[:, idx])

    f_nom = float(params.f_y_hz if is_y else params.f_x_hz)
    zeta = float(params.zeta_y if is_y else params.zeta_x)
    m_load = float(params.m_y_kg if is_y else params.m_x_kg)
    wn = 2.0 * math.pi * max(f_nom, 10.0)

    # Causal KV belt-stretch inverse (matching BeltStretchFilter / belt_sil_bridge)
    u_kv_m = np.zeros(n_p, dtype=float)
    if use_belt_inverse_ff:
        tau = 2.0 * zeta / wn
        alpha = dt_p / (tau + dt_p)
        inv_wn2 = 1.0 / (wn * wn)
        cur = 0.0
        for i in range(1, n_p):
            cur += alpha * (a_rel_m_s2[i] * inv_wn2 - cur)
            u_kv_m[i] = cur

    x_mot_m = x_rel_m + u_kv_m
    v_mot_m_s = np.gradient(x_mot_m, dt_p)
    a_mot_m_s2 = np.gradient(v_mot_m_s, dt_p)

    r_p = float(params.pulley_radius_m)
    kt = float(params.kt_peak_nm_per_a)
    m_rot_pair = 2.0 * float(params.rotor_inertia_kg_m2) / (r_p * r_p)
    force_per_amp_pair = 2.0 * (kt / r_p)
    w_r = float(np.clip(w_rear_true, 0.05, 0.95))
    w_f = 1.0 - w_r
    f_fric = float(params.rail_friction_n) * np.tanh(v_rel_m_s / max(float(params.rail_friction_v0_m_s), 1e-4))
    f_load = m_load * a_rel_m_s2 + f_fric
    iq_ff_r = (m_rot_pair * a_mot_m_s2 + w_r * f_load) / force_per_amp_pair
    iq_ff_f = (m_rot_pair * a_mot_m_s2 + w_f * f_load) / force_per_amp_pair

    flt = FaultConfig(w_rear_true=w_r)
    sim = simulate_2d_coupled_plant(
        params,
        t_grid,
        t_grid,
        x_mot_m * 1e3,
        v_mot_m_s * 1e3,
        iq_ff_r,
        x_mot_m * 1e3,
        v_mot_m_s * 1e3,
        iq_ff_f,
        axis=axis,
        y_offset_mm=p0_m * 1e3,
        faults=flt,
        seed=seed,
    )
    load_mm = sim.y_load_mm if is_y else sim.x_load_mm
    err_um = (load_mm - x_rel_m * 1e3) * 1e3
    after = t_grid > float(traj.move_end_s)

    # Unclamped belt tension implied by the linear Kelvin-Voigt spring (can go negative!)
    k_tot = m_load * wn * wn
    c_tot = 2.0 * zeta * m_load * wn
    # Belt force on one end (2 belts per pair)
    xl_m = load_mm * 1e-3
    vl_m = (sim.vy_load_mm_s if is_y else sim.vx_load_mm_s) * 1e-3
    f_belt_r = w_r * (k_tot * (x_mot_m - xl_m) + c_tot * (v_mot_m_s - vl_m))
    f_belt_f = w_f * (k_tot * (x_mot_m - xl_m) + c_tot * (v_mot_m_s - vl_m))
    # Each belt carries 1/2 of pair force; slack side loses |F_belt|/2 (or |F_belt|/4 for symmetric push-pull)
    max_span_drop = max(float(np.max(np.abs(f_belt_r))), float(np.max(np.abs(f_belt_f)))) / 2.0
    unclamped_min_t = float(pretension_n) - max_span_drop

    return {
        "t_s": t_grid,
        "err_um": err_um,
        "peak_error_um": float(np.max(np.abs(err_um))),
        "rms_error_um": float(np.sqrt(np.mean(err_um * err_um))),
        "ringing_peak_um": float(np.max(np.abs(err_um[after]))) if after.any() else 0.0,
        "peak_iq_a": float(sim.peak_iq_a),
        "peak_vq_v": float(sim.peak_vq_v),
        "unclamped_min_tension_n": unclamped_min_t,
        "effective_freq_hz": f_nom,
    }


def _compare_one_regime(
    spec: PrinterSpec,
    asm: AssemblyModel,
    mdl: BeltDriveModel,
    refs: list[np.ndarray],
    params: PlantParams,
    cfg: BeltSilConfig,
    *,
    label: str,
    axis: str,
    accel_mm_s2: float,
    speed_mm_s: float,
    dist_mm: float,
    start_xy_mm: tuple[float, float],
    seed: int,
) -> RegimeComparison:
    traj = build_1d_reversal_trajectory(
        spec,
        axis=axis,
        start_xy_mm=start_xy_mm,
        dist_mm=dist_mm,
        speed_mm_s=speed_mm_s,
        accel_mm_s2=accel_mm_s2,
        settle_s=0.025,
    )
    dx = start_xy_mm[0] * 1e-3 - float(mdl.ref_bed_xy_m[0])
    dy = start_xy_mm[1] * 1e-3 - float(mdl.ref_bed_xy_m[1])
    fx_nl, fy_nl, _, _, branch_k, _ = _coupled_axis_eigenfrequencies_at_offset(mdl, refs, dx, dy)
    drives_meta = _inspect_drives(mdl)
    _, wr_a, _, wr_b, _ = _drive_awd_weights(drives_meta, branch_k)
    w_rear_true = 0.5 * (wr_a + wr_b)

    lin = _run_linear_plant_on_1d_traj(
        params,
        traj,
        axis=axis,
        w_rear_true=w_rear_true,
        use_belt_inverse_ff=cfg.use_belt_inverse_ff,
        pretension_n=float(mdl.t0_n),
        seed=seed,
    )
    nl = run_belt_sil(spec, traj, config=cfg, assembly=asm, model=mdl)

    ax_idx = 1 if axis.lower() == "y" else 0
    nl_err_1d = nl.error_xy_um[:, ax_idx]
    lin_err_interp = np.interp(nl.t_s, lin["t_s"], lin["err_um"])
    diff_rms = float(np.sqrt(np.mean((nl_err_1d - lin_err_interp) ** 2)))
    ref_scale = max(lin["peak_error_um"], nl.peak_nozzle_error_um, 1.0)
    nrmse_pct = 100.0 * diff_rms / ref_scale

    nl_pk = float(np.max(np.abs(nl_err_1d)))
    lin_pk = float(lin["peak_error_um"])
    nl_rms = float(np.sqrt(np.mean(nl_err_1d * nl_err_1d)))
    ratio = nl_pk / max(lin_pk, 1e-3)
    delta_um = nl_pk - lin_pk

    reasons: list[str] = []
    if nl.any_slack:
        reasons.append(
            f"unilateral belt slack onset (min tension {nl.min_span_tension_n:.2f} N "
            f"vs linear unclamped {lin['unclamped_min_tension_n']:.2f} N)"
        )
    if nl.any_tooth_jump:
        reasons.append("Euler-Eytelwein / GT2 tooth-jump limit exceeded on nonlinear spans")
    if nl.peak_flap_um >= 250.0:
        reasons.append(f"large transverse span flapping ({nl.peak_flap_um:.1f} um) induces nonlinear axial shortening")
    if nl.yaw_racking.peak_nozzle_yaw_error_um >= 10.0:
        reasons.append(f"gantry yaw racking added {nl.yaw_racking.peak_nozzle_yaw_error_um:.1f} um nozzle error")
    if abs(delta_um) > max(15.0, 0.40 * max(lin_pk, 1.0)):
        reasons.append(f"tracking error diverged by {delta_um:+.1f} um ({ratio:.2f}x linear)")

    f_nl = fy_nl if axis.lower() == "y" else fx_nl
    return RegimeComparison(
        label=label,
        axis=axis.lower(),
        accel_mm_s2=float(accel_mm_s2),
        start_xy_mm=(float(start_xy_mm[0]), float(start_xy_mm[1])),
        linear_peak_error_um=round(lin_pk, 3),
        nonlinear_peak_error_um=round(nl_pk, 3),
        nonlinear_peak_error_with_yaw_um=round(nl.peak_nozzle_error_with_yaw_um, 3),
        linear_rms_error_um=round(float(lin["rms_error_um"]), 3),
        nonlinear_rms_error_um=round(nl_rms, 3),
        linear_ringing_peak_um=round(float(lin["ringing_peak_um"]), 3),
        nonlinear_ringing_peak_um=round(nl.ringing_peak_after_move_um, 3),
        waveform_nrmse_pct=round(nrmse_pct, 2),
        tracking_error_delta_um=round(delta_um, 3),
        tracking_error_ratio=round(ratio, 3),
        linear_peak_iq_a=round(float(lin["peak_iq_a"]), 3),
        nonlinear_peak_iq_a=round(nl.peak_iq_a, 3),
        linear_peak_vq_v=round(float(lin["peak_vq_v"]), 3),
        nonlinear_peak_vq_v=round(nl.peak_vq_v, 3),
        linear_unclamped_min_tension_n=round(float(lin["unclamped_min_tension_n"]), 3),
        nonlinear_min_tension_n=round(nl.min_span_tension_n, 3),
        nonlinear_any_slack=nl.any_slack,
        nonlinear_any_tooth_jump=nl.any_tooth_jump,
        nonlinear_peak_flap_um=round(nl.peak_flap_um, 3),
        nonlinear_peak_yaw_error_um=round(nl.yaw_racking.peak_nozzle_yaw_error_um, 3),
        linear_effective_freq_hz=round(float(lin["effective_freq_hz"]), 2),
        nonlinear_effective_freq_hz=round(f_nl, 2),
        diverged=bool(reasons),
        divergence_reasons=reasons,
    )


def compare_linear_vs_nonlinear_sil(
    spec: PrinterSpec,
    *,
    axis: str = "y",
    accel_mm_s2: float = 25_000.0,
    speed_mm_s: float = 400.0,
    dist_mm: float = 16.0,
    start_xy_mm: tuple[float, float] | None = None,
    config: BeltSilConfig | None = None,
    plant_params: PlantParams | None = None,
    assembly: AssemblyModel | None = None,
    include_corner_vs_center: bool = True,
    high_accel_mm_s2: float | None = None,
    seed: int = 42,
) -> LinearVsNonlinearComparison:
    """Compare lumped Kelvin-Voigt SIL (``sil/plant.py``) against nonlinear per-span SIL (``belt_drive_sim.py``).

    Quantifies:
    1. Agreement vs divergence at the nominal acceleration and bed position.
    2. Optional high-acceleration slack-onset / tooth-jump divergence regime.
    3. Optional corner-vs-center frequency shift and gantry yaw-racking share
       that the constant-frequency lumped plant cannot capture.
    """
    asm = assembly if assembly is not None else build_assembly(spec)
    cfg = config or BeltSilConfig(tracking_mode="foc_torque", fast_preview=True)
    mdl = build_belt_drive_model(asm, cfg.to_belt_sim_options())
    refs = [chain_reference_angles(ch, evaluate_chain(ch)) for ch in mdl.layout.chains]
    params = plant_params if plant_params is not None else PlantParams.from_printer_spec(spec)

    bx, by, _ = [float(v) for v in spec.kinematics.build_volume_mm]
    start_xy = start_xy_mm if start_xy_mm is not None else (0.5 * bx, 0.5 * by)

    nominal = _compare_one_regime(
        spec,
        asm,
        mdl,
        refs,
        params,
        cfg,
        label="nominal",
        axis=axis,
        accel_mm_s2=accel_mm_s2,
        speed_mm_s=speed_mm_s,
        dist_mm=dist_mm,
        start_xy_mm=start_xy,
        seed=seed,
    )

    high_acc_res: RegimeComparison | None = None
    if high_accel_mm_s2 is not None:
        high_acc_res = _compare_one_regime(
            spec,
            asm,
            mdl,
            refs,
            params,
            cfg,
            label="high_accel",
            axis=axis,
            accel_mm_s2=high_accel_mm_s2,
            speed_mm_s=max(speed_mm_s, 600.0),
            dist_mm=dist_mm,
            start_xy_mm=start_xy,
            seed=seed,
        )

    cvc: CornerVsCenterComparison | None = None
    all_reasons = list(nominal.divergence_reasons)
    if high_acc_res is not None:
        for r in high_acc_res.divergence_reasons:
            all_reasons.append(f"[high_accel] {r}")

    if include_corner_vs_center:
        sweep = sweep_bed_stiffness_map(spec, config=cfg, assembly=asm, model=mdl)
        corners = [p for p in sweep.points if p.label != "center"]
        center_pt = sweep.get("center")
        f_x_corners = [p.f_x_hz for p in corners] or [sweep.center_f_x_hz]
        f_y_corners = [p.f_y_hz for p in corners] or [sweep.center_f_y_hz]
        corner_max_rack = max((p.racking_toolhead_share_y for p in corners), default=center_pt.racking_toolhead_share_y)
        cvc = CornerVsCenterComparison(
            linear_constant_f_x_hz=round(float(params.f_x_hz), 2),
            linear_constant_f_y_hz=round(float(params.f_y_hz), 2),
            nonlinear_center_f_x_hz=sweep.center_f_x_hz,
            nonlinear_center_f_y_hz=sweep.center_f_y_hz,
            nonlinear_corner_f_x_range_hz=(min(f_x_corners), max(f_x_corners)),
            nonlinear_corner_f_y_range_hz=(min(f_y_corners), max(f_y_corners)),
            x_spatial_spread_pct=sweep.x_freq_spread_pct,
            y_spatial_spread_pct=sweep.y_freq_spread_pct,
            max_awd_weight_imbalance=sweep.max_awd_weight_imbalance,
            center_racking_toolhead_share_y=center_pt.racking_toolhead_share_y,
            corner_max_racking_toolhead_share_y=corner_max_rack,
        )
        if sweep.y_freq_spread_pct >= 3.0 or sweep.x_freq_spread_pct >= 3.0:
            all_reasons.append(
                f"corner-vs-center spatial frequency shift (X: {sweep.x_freq_spread_pct:.1f}%, Y: {sweep.y_freq_spread_pct:.1f}%) absent in constant-f linear plant"
            )

    return LinearVsNonlinearComparison(
        printer_name=spec.name,
        drive_mode=str(mdl.layout.drive_mode),
        nominal=nominal,
        high_accel=high_acc_res,
        corner_vs_center=cvc,
        agrees_at_nominal=not nominal.diverged,
        divergence_reasons=all_reasons,
    )


__all__ = [
    "BedStiffnessPoint",
    "BedStiffnessSweepReport",
    "BeltSilConfig",
    "BeltSilResult",
    "CornerVsCenterComparison",
    "DEFAULT_BED_POSITIONS_UV",
    "DrivePulleyTelemetry",
    "LinearVsNonlinearComparison",
    "RegimeComparison",
    "SilTrajectory",
    "SpanTelemetry",
    "YawRackingTelemetry",
    "apply_smoother_kernel",
    "build_1d_reversal_trajectory",
    "build_2d_corner_trajectory",
    "compare_awd_torque_sharing",
    "compare_linear_vs_nonlinear_sil",
    "run_belt_sil",
    "sweep_bed_stiffness_map",
]

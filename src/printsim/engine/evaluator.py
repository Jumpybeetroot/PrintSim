"""Unified multiphysics simulation pipeline & structured scorecard for humans and AI agents."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
import time
from typing import Any

from printsim.fea.beam3d import shared_global_system
from printsim.fea.bed_plate_fem import BedPlateFEAResult, solve_bed_plate_fem
from printsim.fea.components import ThermalStructuralReport, compute_thermal_structural_report
from printsim.fea.kalico_features import (
    KALICO_FEATURE_STATUS,
    KALICO_USABLE_ACCEL_BY_POS_BW_HZ,
    UNBUILT_KALICO_FEATURES,
)
from printsim.fea.gantry_racking import scan_axis_modes_by_position
from printsim.fea.kalico_usable_accel import compute_kalico_usable_accel
from printsim.fea.klipper_shaper import INVERSE_MODEL_SHAPER_NAMES, biquad_notch_params_from_db_q
from printsim.fea.mechatronics import (
    DriveControlConfig,
    WorkspaceFRFMap,
    compute_workspace_frf_map,
)
from printsim.fea.modal import (
    ModalResult,
    inverse_model_freq_spread_for_spec,
    inverse_model_robustness_derate,
    solve_modal_fea,
)
from printsim.fea.rcsa import RCSAResult, analyze_toolhead_rcsa
from printsim.fea.sensitivity import SensitivityReport, compute_structural_sensitivities
from printsim.fea.solver import StaticFEAResult, solve_static_fea
from printsim.gcode.ballbar import TimeDomainMetrologyResult, simulate_time_domain_metrology
from printsim.gcode.parser import generate_benchmark_gcode
from printsim.gcode.simulator import VirtualPrintReport, simulate_gcode
from printsim.geometry.bom import generate_bom
from printsim.geometry.builder import AssemblyModel, build_assembly
from printsim.kinematics.collision import CollisionReport, check_frame_clearance
from printsim.kinematics.solvers import KinematicsReport, analyze_kinematics, drive_details_memo
from printsim.schema import (
    GANTRY_XY_JOINT_CATALOG,
    PrinterSpec,
    build_effective_model_params,
    build_model_confidence_audit,
    get_material,
    resolve_gantry_bracket,
)
from printsim.thermal.hotend import HotendThermalReport, simulate_hotend_thermal
from printsim.thermal.pressure_advance import PressureAdvanceReport, simulate_pressure_advance


@dataclass
class ScoreBreakdown:
    structural: float  # 0..100 (stiffness, deflection, resonance, safety factor)
    dynamics: float  # 0..100 (accel headroom, torque margin, belt integrity)
    thermal: float  # 0..100 (volumetric flow, heatup speed, zero heat creep)
    print_quality: float  # 0..100 (virtual G-code defect-free execution)
    efficiency: float  # 0..100 (build-to-frame packaging, mass-to-stiffness, cost)
    composite: float  # weighted overall 0..100

    def to_dict(self) -> dict:
        return {
            "structural": round(self.structural, 1),
            "dynamics": round(self.dynamics, 1),
            "thermal": round(self.thermal, 1),
            "print_quality": round(self.print_quality, 1),
            "efficiency": round(self.efficiency, 1),
            "composite": round(self.composite, 1),
        }


@dataclass
class SimulationReport:
    spec: PrinterSpec
    assembly: AssemblyModel
    collision: CollisionReport
    static_fea: StaticFEAResult
    modal_fea: ModalResult
    kinematics: KinematicsReport
    thermal: HotendThermalReport
    virtual_print: VirtualPrintReport
    scores: ScoreBreakdown
    thermal_structural: ThermalStructuralReport
    diagnostics: list[str] = field(default_factory=list)
    workspace_frf: WorkspaceFRFMap | None = None
    time_domain_metrology: TimeDomainMetrologyResult | None = None
    rcsa: RCSAResult | None = None
    sensitivity: SensitivityReport | None = None
    bed_plate_fea: BedPlateFEAResult | None = None
    weight_shaper_gains: dict[str, Any] | None = None
    motion_limits: dict[str, Any] | None = None
    bom_total_cost_usd: float | None = None
    bom_total_mass_kg: float | None = None
    effective_model_params: dict[str, Any] = field(default_factory=dict)
    model_confidence: dict[str, Any] = field(default_factory=dict)
    pressure_advance: PressureAdvanceReport | None = None
    # Kalico belt-stretch compensation: per-axis usable acceleration (`fea/kalico_usable_accel.py`).
    # Simulated, not hardware-verified; computed with the advanced analysis only.
    kalico_usable_accel: dict[str, Any] | None = None
    # Per axis and bed position: the other modes the toolhead sees within 50% of the axis mode, and
    # CoreXY gantry racking (`fea/gantry_racking.py`). Advanced analysis only.
    axis_modes_by_position: dict[str, Any] | None = None
    # Simulated Shake&Tune diagnostics: COMPARE_BELTS, AXES_MAP noise, sensor-vs-nozzle, active issues.
    shaketune_diagnostics: dict[str, Any] | None = None
    # FEA-driven part-by-part FDM print-settings recommendations (`fea/print_recommender.py`).
    print_settings_recommendations: dict[str, Any] | None = None
    # 3D FEA substructures for toolhead boards, Carto/Beacon probes, umbilical harness, and CPAP hose.
    toolhead_accessories_fea: dict[str, Any] | None = None
    bom_known_subtotal_usd: float | None = None
    bom_unpriced_items: list[str] = field(default_factory=list)

    def to_dict(self, include_toolpath_segments: bool = True) -> dict:
        vp = self.virtual_print.to_dict(max_segments=1500 if include_toolpath_segments else 0)
        return {
            "printer_name": self.spec.name,
            "architecture": self.spec.architecture,
            "scores": self.scores.to_dict(),
            "bom_total_cost_usd": self.bom_total_cost_usd,
            "bom_known_subtotal_usd": self.bom_known_subtotal_usd,
            "bom_unpriced_items": self.bom_unpriced_items,
            "bom_total_mass_kg": self.bom_total_mass_kg,
            "diagnostics": self.diagnostics,
            "geometry": self.assembly.to_geometry_dict(),
            "collision": self.collision.to_dict(),
            "static_fea": self.static_fea.to_dict(),
            "modal_fea": self.modal_fea.to_dict(),
            "kinematics": self.kinematics.to_dict(),
            "thermal": self.thermal.to_dict(),
            "thermal_structural": self.thermal_structural.to_dict(),
            "pressure_advance": (
                self.pressure_advance.to_dict() if self.pressure_advance is not None else None
            ),
            "virtual_print": vp,
            "workspace_frf": self.workspace_frf.to_dict() if self.workspace_frf is not None else None,
            "time_domain_metrology": (
                self.time_domain_metrology.to_dict()
                if self.time_domain_metrology is not None
                else None
            ),
            "rcsa": self.rcsa.to_dict() if self.rcsa is not None else None,
            "sensitivity": self.sensitivity.to_dict() if self.sensitivity is not None else None,
            "bed_plate_fea": (
                self.bed_plate_fea.to_dict() if self.bed_plate_fea is not None else None
            ),
            "weight_shaper_gains": self.weight_shaper_gains,
            "motion_limits": self.motion_limits,
            "effective_model_params": self.effective_model_params,
            "model_confidence": self.model_confidence,
            "kalico_usable_accel": self.kalico_usable_accel,
            "axis_modes_by_position": self.axis_modes_by_position,
            "shaketune_diagnostics": self.shaketune_diagnostics,
            "print_settings_recommendations": self.print_settings_recommendations,
            "toolhead_accessories_fea": self.toolhead_accessories_fea,
        }


def _kalico_feature_diagnostics(
    spec: PrinterSpec, modal_fea: ModalResult, kinematics: KinematicsReport
) -> list[str]:
    """Say what each Kalico / FOC feature does and does not buy, and which ones are not built.

    All of it is simulation only (Kalico's firmware-in-the-loop simulator and calibrator); see
    `printsim.fea.kalico_features`.
    """
    out: list[str] = []
    kin_spec = spec.kinematics
    shaper_id = kin_spec.input_shaper.strip().upper()
    is_foc = kin_spec.drive_type in ("foc_servo", "closed_loop_stepper")

    if shaper_id in INVERSE_MODEL_SHAPER_NAMES:
        spread = inverse_model_freq_spread_for_spec(spec, shaper_name=shaper_id)
        worst, derate = 0.0, 1.0
        for rec, graph in (
            (modal_fea.shaper_x, modal_fea.shaper_graph_x),
            (modal_fea.shaper_y, modal_fea.shaper_graph_y),
        ):
            if rec is None or graph is None or graph.recommended_shaper != shaper_id:
                continue
            d_axis, v_axis = inverse_model_robustness_derate(
                shaper_id, graph.recommended_freq_hz, rec.effective_freq_hz, spread
            )
            if v_axis > worst:
                worst, derate = v_axis, d_axis
        if derate < 1.0:
            if shaper_id == "SMOOTH_FLATNESS":
                if kin_spec.belt_freq_map:
                    fix = (
                        "Tighten belt_freq_map_residual_spread_pct (e.g. <= +/-2%) or use "
                        "smooth_flatness_zvd or smooth_flatness_ei."
                    )
                else:
                    fix = (
                        "Enable belt_freq_map ([belt_frequency_map], built in Kalico) or use "
                        "smooth_flatness_zvd or smooth_flatness_ei."
                    )
            else:
                fix = "Check the tuned frequency against the belt frequency across the bed."
            lpv_note = (
                " LPV bed-map scheduling would also fix it, but is not built in the firmware."
                if (
                    shaper_id == "SMOOTH_FLATNESS"
                    and not kin_spec.lpv_workspace_scheduling
                    and not kin_spec.belt_freq_map
                )
                else ""
            )
            spread_label = (
                "belt-frequency map residual spread"
                if (shaper_id == "SMOOTH_FLATNESS" and kin_spec.belt_freq_map and not kin_spec.lpv_workspace_scheduling)
                else "belt-frequency spread across the bed"
            )
            out.append(
                f"{shaper_id} is not robust to the +/-{100.0 * spread:.1f}% {spread_label}: "
                f"worst-case residual {100.0 * worst:.0f}% against a 5% tolerance, so the recommended "
                f"acceleration is cut to {100.0 * derate:.0f}% of its smoothing limit (Kalico's SHAPER_CALIBRATE "
                f"fits it with a small residual over its default +/-5% and rejects it over +/-12.3%). {fix}{lpv_note}"
            )
        if shaper_id == "SMOOTH_FLATNESS":
            effect = (
                "at its default window and without a belt-frequency map it reduces ringing and does not raise "
                "acceleration; with a map and a shorter window its stretch term does (see kalico_usable_accel)."
            )
        else:
            effect = (
                "a fixed kernel, it reduces ringing and does not raise acceleration at a given corner accuracy "
                "(its stretch term cannot follow a belt-frequency map)."
            )
        out.append(
            f"{shaper_id} is an inverse-model smoother: {effect} Kalico simulation, ideal motor, 100 Hz belt, "
            "25,000 mm/s^2, turnaround miss / ring over +/-12.3%: smooth_mzv 30 / 9-11 um, smooth_flatness 15 / "
            "3-10 um, smooth_flatness_zvd 91 / 2-6 um, smooth_flatness_ei 96 / 4-8 um. Not hardware-verified."
        )
        l1 = float(kinematics.shaper_l1_accel_factor)
        if kinematics.torque_safety_margin < 1.25:
            out.append(
                f"{shaper_id} with low torque safety margin ({kinematics.torque_safety_margin:.2f}x < 1.25x): "
                f"inverse-plant pre-lead creates a {l1:.3f}x worst-case L1 motor acceleration peak on tight zig-zags."
            )

    if kin_spec.awd_sync_mode == "position_equalizer" and kin_spec.awd_equalizer_bw_hz > 4.0:
        out.append(
            f"AWD position equalizer bandwidth ({kin_spec.awd_equalizer_bw_hz:.1f} Hz > 4.0 Hz) enters Report 1's "
            "1x/rev pulley runout band (6.25-25 Hz at 300-1000 mm/s): recommend 1.5-2.5 Hz with velocity/accel freeze."
        )
    if kin_spec.notch_filter_hz is not None:
        out.append(
            f"TMC4671 BIQUAD_T notch ({kin_spec.notch_filter_hz:.0f} Hz) is a velocity-loop stability device and does "
            "not change the recommended acceleration. In Kalico's simulator it gave no corner-error benefit, roughly "
            "halved belt-mode damping (0.13 to 0.07) and lowered the coupled mode about 7%. The coupled servo model "
            "carries it inside the loop, so the workspace map and ballbar show that cost."
        )
        if kin_spec.notch_depth_db > 15.0:
            _, _, notch_lag_deg = biquad_notch_params_from_db_q(kin_spec.notch_depth_db, kin_spec.notch_q)
            out.append(
                f"Excessive TMC4671 BIQUAD_T notch depth ({kin_spec.notch_depth_db:.1f} dB > 15 dB, Q={kin_spec.notch_q:.2f}) "
                f"introduces -{notch_lag_deg:.1f} deg (> 50 deg) biquad phase lag, risking velocity-loop instability as belt "
                "resonance shifts across the bed (recommend 10-12 dB, Q = 1.5-2.0)."
            )
    if kin_spec.drive_type == "open_loop_stepper" and (
        kin_spec.pin_rotor_ff
        or kin_spec.toolhead_imu_active_damping
        or kin_spec.awd_sync_mode != "none"
        or kin_spec.mode_space_torque_ff
    ):
        out.append(
            "Closed-loop FOC (foc_servo or closed_loop_stepper) is required for real-time 0x65/0x67 firmware loops "
            "(pin_rotor_ff, toolhead_imu_active_damping, awd_sync_mode, mode_space_torque_ff are ignored on open_loop_stepper)."
        )

    unbuilt = [
        str(KALICO_FEATURE_STATUS[key]["label"])
        for key in UNBUILT_KALICO_FEATURES
        if bool(getattr(kin_spec, key, False))
    ]
    if unbuilt and is_foc:
        out.append(
            "Not built in the Kalico firmware: " + "; ".join(unbuilt) + ". Their effect here is a bounded "
            "what-if estimate from simulation, not something the machine can run today."
        )

    if kin_spec.drive_type == "foc_servo":
        by_bw = "; ".join(
            f"{bw:.0f} Hz: {mzv:,.0f} / {zvd:,.0f}"
            for bw, (mzv, zvd) in sorted(KALICO_USABLE_ACCEL_BY_POS_BW_HZ.items())
        )
        two_motor = (
            " On a two-motor (2WD) build the feedforward built into the MCU is not available (it is built for a "
            "leader/follower pair only); the host feedforward table is (foc_ff_source: host_table, Kalico "
            "sync_mode: feedforward), experimental and never run on a board."
            if (spec.architecture == "corexy" and spec.gantry.drive_mode != "awd")
            else ""
        )
        out.append(
            f"FOC results depend on the position-loop bandwidth (servo_pos_bw_hz = {kin_spec.servo_pos_bw_hz:.0f} Hz, "
            "an assumption until measured on the machine). The recommended acceleration is the shaper smoothing "
            "budget and does not include servo tracking error. Kalico simulation, four-motor Monolith with "
            f"feedforward, usable acceleration at a 100 um corner error (smooth_mzv / smooth_flatness_zvd, mm/s^2): {by_bw}."
            f"{two_motor}"
        )
    return out


def _kalico_usable_accel_diagnostics(spec: PrinterSpec, usable: dict[str, Any] | None) -> list[str]:
    """One line on the belt-stretch compensation figures, for a spec that asks about them.

    A spec asks when it maps the belt frequency, fixes a smoothing window, selects the host
    feedforward table or runs SMOOTH_FLATNESS; the figures themselves are in `kalico_usable_accel`
    for every spec evaluated with the advanced analysis.
    """
    kin = spec.kinematics
    asked = (
        kin.belt_freq_map
        or kin.smoother_window_belt_periods != "auto"
        or kin.foc_ff_source == "host_table"
        or kin.input_shaper.strip().upper() == "SMOOTH_FLATNESS"
    )
    if not asked or not usable:
        return []
    parts = []
    for key in ("x", "y"):
        ax = usable.get(key)
        if not ax:
            continue
        window = ax["best_window_belt_periods"]
        window_txt = f"window {window:.2f}" if window is not None else "no window beats smooth_mzv"
        set_by = str(ax.get("expected_set_by", "whole_chain")).replace("_", " ")
        pot_accel = ax.get("potential_accel_mm_s2")
        pot_txt = (
            f", potential {pot_accel:,.0f}"
            if (pot_accel is not None and not ax.get("potential_unlocked", True))
            else ""
        )
        stock_label = f"{ax['stock_shaper']} {ax['stock_max_accel_mm_s2']:,.0f}" if ax.get("stock_shaper") else f"{ax['stock_max_accel_mm_s2']:,.0f}"
        parts.append(
            f"{ax['axis']} ({stock_label}) -> corner {ax['usable_accel_predicted_mm_s2']:,.0f}, "
            f"whole chain {ax['usable_accel_whole_chain_mm_s2']:,.0f}, fine detail "
            f"{ax['usable_accel_fine_detail_mm_s2']:,.0f}, expected {ax['usable_accel_expected_mm_s2']:,.0f}{pot_txt} mm/s^2 "
            f"({window_txt}, set by {set_by})"
        )
    if not parts:
        return []
    error = (
        f"a belt-frequency map good to +/-{kin.belt_freq_map_residual_spread_pct:.1f}%"
        if kin.belt_freq_map
        else "no belt-frequency map"
    )
    flags = sorted({f["id"] for key in ("x", "y") for f in ((usable.get(key) or {}).get("flags") or [])})
    flag_txt = f" Flags: {', '.join(flags)}." if flags else ""
    unlocks = [
        f"{(usable.get(key) or {}).get('axis', key.upper())}: {(usable.get(key) or {}).get('next_unlock')}"
        for key in ("x", "y")
        if (usable.get(key) or {}).get("next_unlock") and not (usable.get(key) or {}).get("potential_unlocked", True)
    ]
    unlock_txt = f" Next unlock: {'; '.join(unlocks)}." if unlocks else ""
    method = "path check" if any(
        ((usable.get(k) or {}).get("fine_detail") or {}).get("method") == "path_check" for k in ("x", "y")
    ) else "interpolated from Kalico's tables"
    return [
        f"Kalico belt-stretch compensation with {error}: " + "; ".join(parts)
        + f". Anchored to smooth_mzv at the stock auto baseline; the corner figure is an upper estimate, fine "
        f"detail is {method} and includes the second mode's share of the nozzle's motion; expected is the "
        f"smaller of whole chain and fine detail.{unlock_txt} Simulated, not hardware-verified." + flag_txt
    ]


def _compute_motion_limits(
    spec: PrinterSpec,
    modal_fea: ModalResult,
    kinematics: KinematicsReport,
    thermal: HotendThermalReport,
    kalico_usable_accel: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute unified 3-way achievable acceleration and 2-way achievable speed ceiling."""
    stock_shaper_a = float(modal_fea.recommended_max_accel_mm_s2)
    base_motor_a = float(kinematics.motor_max_accel_mm_s2)
    belt_a = float(kinematics.belt_max_accel_mm_s2)
    base_l1 = max(1.0, float(kinematics.shaper_l1_accel_factor))

    shaper_a = stock_shaper_a
    motor_a = base_motor_a
    eff_l1 = base_l1
    kalico_stretch_applied = False
    kalico_stretch_disclaimer: str | None = None

    stock_shaper_x = (
        float(modal_fea.shaper_x.max_accel_mm_s2)
        if modal_fea.shaper_x is not None
        else stock_shaper_a
    )
    stock_shaper_y = (
        float(modal_fea.shaper_y.max_accel_mm_s2)
        if modal_fea.shaper_y is not None
        else stock_shaper_a
    )
    shaper_x_a = stock_shaper_x
    shaper_y_a = stock_shaper_y

    kalico_opted_in = bool(
        kalico_usable_accel
        and (
            bool(spec.kinematics.belt_freq_map)
            or spec.kinematics.input_shaper == "smooth_flatness"
            or (
                spec.kinematics.drive_type in ("foc_servo", "closed_loop_stepper")
                and spec.kinematics.foc_ff_source == "host_table"
                and spec.kinematics.input_shaper not in ("smooth_flatness_zvd", "smooth_flatness_ei")
            )
        )
    )
    if kalico_opted_in and kalico_usable_accel:
        axes = [
            kalico_usable_accel[k]
            for k in ("x", "y")
            if isinstance(kalico_usable_accel.get(k), dict)
        ]
        if axes:
            shaper_a = min(float(ax["usable_accel_expected_mm_s2"]) for ax in axes)
            if isinstance(kalico_usable_accel.get("x"), dict):
                shaper_x_a = float(kalico_usable_accel["x"]["usable_accel_expected_mm_s2"])
            if isinstance(kalico_usable_accel.get("y"), dict):
                shaper_y_a = float(kalico_usable_accel["y"]["usable_accel_expected_mm_s2"])
            kalico_motor_factor = max(
                1.0, *(float(ax.get("motor_accel_factor") or 1.0) for ax in axes)
            )
            eff_l1 = max(base_l1, kalico_motor_factor)
            if eff_l1 > base_l1:
                motor_a = base_motor_a * (base_l1 / eff_l1)
            kalico_stretch_applied = True
            kalico_stretch_disclaimer = (
                "Includes simulated Kalico belt-stretch compensation (not hardware-verified)."
            )

    iso = spec.subsystem_isolation
    idealized = iso.active_rigid_subsystems()
    motor_v = float(kinematics.motor_max_velocity_mm_s)
    flow_v = float(thermal.max_linear_speed_02x04_mm_s)
    motor_vel_stalled = (not iso.rigid_motors) and (motor_v <= 0.0)

    eff_motor_a = 0.0 if motor_vel_stalled else motor_a
    eff_base_motor_a = 0.0 if motor_vel_stalled else base_motor_a

    accel_candidates: list[tuple[str, float]] = [("shaper", shaper_a)]
    stock_candidates: list[float] = [stock_shaper_a]
    if not iso.rigid_motors:
        accel_candidates.append(("motor", eff_motor_a))
        stock_candidates.append(eff_base_motor_a)
    if not iso.rigid_belts:
        accel_candidates.append(("belt", belt_a))
        stock_candidates.append(belt_a)
    achievable_a = min(val for _, val in accel_candidates)
    stock_achievable_a = min(stock_candidates)
    accel_limiting_factor = min(accel_candidates, key=lambda item: item[1])[0]

    # Per-axis envelope breakdown so independent-axis stalls (e.g. hybrid linear-motor X + belted Y)
    # propagate accurately to virtual print, workspace FEA, and diagnostics.
    independent_axes = spec.architecture in ("box_cartesian", "cartesian_bedslinger")
    l1_scale = (base_l1 / eff_l1) if eff_l1 > base_l1 else 1.0
    motor_x_a = float(kinematics.motor_max_accel_x_mm_s2) * l1_scale
    motor_y_a = float(kinematics.motor_max_accel_y_mm_s2) * l1_scale
    belt_x_a = kinematics.belt_max_accel_x_mm_s2
    belt_y_a = kinematics.belt_max_accel_y_mm_s2

    vel_stalled_x = motor_vel_stalled and (
        (not independent_axes) or kinematics.motor_velocity_limit_axis in ("X", None)
    )
    vel_stalled_y = motor_vel_stalled and (
        (not independent_axes) or kinematics.motor_velocity_limit_axis in ("Y", None)
    )

    axes_envelope: dict[str, dict[str, Any]] = {}
    stalled_axes: list[str] = []
    for axis_key, axis_label, s_a, m_a, b_a, v_stalled in (
        ("x", "X", shaper_x_a, motor_x_a, belt_x_a, vel_stalled_x),
        ("y", "Y", shaper_y_a, motor_y_a, belt_y_a, vel_stalled_y),
    ):
        ax_cands: list[tuple[str, float]] = [("shaper", s_a)]
        if not iso.rigid_motors:
            ax_cands.append(("motor", 0.0 if v_stalled else m_a))
        if not iso.rigid_belts and b_a is not None:
            ax_cands.append(("belt", b_a))
        ax_ach = min(val for _, val in ax_cands)
        ax_lim = min(ax_cands, key=lambda item: item[1])[0]
        ax_stalled = ax_ach <= 0.0 or v_stalled
        if ax_stalled:
            stalled_axes.append(axis_label)
        axes_envelope[axis_key] = {
            "shaper_max_accel_mm_s2": round(s_a, 0),
            "motor_max_accel_mm_s2": round(m_a, 0),
            "belt_max_accel_mm_s2": round(b_a, 0) if b_a is not None else None,
            "achievable_max_accel_mm_s2": round(ax_ach, 0),
            "accel_limiting_factor": ax_lim,
            "is_stalled": ax_stalled,
        }

    is_stalled = achievable_a <= 0.0 or motor_vel_stalled
    if is_stalled and (not independent_axes or not stalled_axes):
        stalled_axes = ["X", "Y"]

    stall_reason: str | None = None
    if is_stalled:
        axes_txt = "/".join(stalled_axes) if stalled_axes else "XY"
        if accel_limiting_factor == "motor" and motor_a <= 0.0:
            stall_reason = (
                f"{axes_txt} drive stalled (0 mm/s² achievable; drive force cannot overcome drag)"
            )
        elif motor_vel_stalled:
            stall_reason = (
                f"{axes_txt} drive cannot sustain travel velocity against drag "
                f"({kinematics.motor_velocity_limit_source})"
            )
        elif accel_limiting_factor == "belt" and belt_a <= 0.0:
            stall_reason = (
                f"{axes_txt} belt stalled (0 mm/s² achievable; belt cannot transmit load without slip/overtension)"
            )
        else:
            stall_reason = f"{axes_txt} axis has 0 mm/s² achievable acceleration ({accel_limiting_factor}-limited)"

    achievable_travel_v = 0.0 if is_stalled else motor_v
    achievable_print_v = 0.0 if is_stalled else min(motor_v, flow_v)

    return {
        "shaper_max_accel_mm_s2": round(shaper_a, 0),
        "stock_shaper_max_accel_mm_s2": round(stock_shaper_a, 0),
        "motor_max_accel_mm_s2": round(motor_a, 0),
        "belt_max_accel_mm_s2": round(belt_a, 0),
        "achievable_max_accel_mm_s2": round(achievable_a, 0),
        "stock_achievable_max_accel_mm_s2": round(stock_achievable_a, 0),
        "accel_limiting_factor": accel_limiting_factor,
        "motor_max_velocity_mm_s": round(motor_v, 0),
        "motor_velocity_limit_source": kinematics.motor_velocity_limit_source,
        "motor_velocity_limit_axis": kinematics.motor_velocity_limit_axis,
        "flow_max_velocity_mm_s": round(flow_v, 0),
        "achievable_travel_velocity_mm_s": round(achievable_travel_v, 0),
        "achievable_print_velocity_mm_s": round(achievable_print_v, 0),
        "configured_max_velocity_mm_s": round(spec.kinematics.max_velocity_mm_s, 0),
        "configured_max_accel_mm_s2": round(spec.kinematics.max_accel_mm_s2, 0),
        "speed_limiting_factor": kinematics.motor_velocity_limit_source if motor_v < flow_v else "hotend_flow",
        "motion_feasible": not is_stalled,
        "is_stalled": is_stalled,
        "stalled_axes": stalled_axes,
        "stall_reason": stall_reason,
        "axes": axes_envelope,
        "shaper_l1_accel_factor": round(eff_l1, 3),
        "kalico_stretch_applied": kalico_stretch_applied,
        "kalico_stretch_disclaimer": kalico_stretch_disclaimer,
        "idealized_subsystems": idealized,
    }


# A close call is worth a line only when the other side of the threshold moves that axis's
# acceleration limit by more than this.
SHAPER_CLOSE_CALL_MIN_ACCEL_CHANGE = 0.05


def _shaper_close_call_diagnostics(modal_fea: ModalResult) -> list[str]:
    """Say when the axis that sets the recommended acceleration was a close call under Klipper's rule.

    The rule is a hard either/or, so near its threshold a small design change swaps the shaper
    type and the recommended acceleration jumps although the machine barely changed. Nearly half
    the axes of the example printers sit within the close-call band (ZV against MZV, mostly), so
    only the limiting axis gets a line here; the shaper card shows both axes.
    """
    out: list[str] = []
    graphs = [g for g in (modal_fea.shaper_graph_x, modal_fea.shaper_graph_y) if g is not None]
    if not graphs:
        return out
    limiting = min(graphs, key=lambda g: float(g.recommended_max_accel_mm_s2))
    for graph in (limiting,):
        call = getattr(graph, "close_call", None)
        if not call:
            continue
        picked, other = float(call["selected_max_accel_mm_s2"]), float(call["other_max_accel_mm_s2"])
        if picked <= 0.0 or abs(other - picked) / picked < SHAPER_CLOSE_CALL_MIN_ACCEL_CHANGE:
            continue
        if call.get("test") == "zv_vibration":
            outcome = (
                f"was replaced because current Klipper hands ZV over when another shaper leaves 10 % less "
                f"vibration, a test it passed by only {call['margin_pct']:.0f} %"
                if call["relation"] == "displaced"
                else f"came within {call['margin_pct']:.0f} % of leaving the 10 % less vibration that would hand ZV over"
            )
        else:
            outcome = (
                f"missed Klipper's selection rule by {call['margin_pct']:.0f} %"
                if call["relation"] == "displaced"
                else f"came within {call['margin_pct']:.0f} % of replacing it"
            )
        out.append(
            f"{graph.axis} shaper is a close call: {call['selected_shaper']} at {picked:.0f} mm/s^2 is recommended; "
            f"{call['other_shaper']} ({other:.0f} mm/s^2, {call['other_vibrations_pct']:.2f} % residual vibration) {outcome}. "
            "A small design change can flip the choice and move the recommended acceleration without the machine getting better or worse."
        )
    return out


def _xy_joint_diagnostics(spec: PrinterSpec, assembly: AssemblyModel) -> list[str]:
    """Say what the model assumes for aftermarket XY-joints and flag a spec that names them half-applied."""
    requested = spec.gantry.xy_joints
    if requested == "kit":
        return []
    opt = GANTRY_XY_JOINT_CATALOG[requested]
    if spec.resolve_effective_gantry_xy_joints() == "kit":
        return [
            f"XY-joints: {opt['short_name']} do not fit the "
            f"{spec.resolve_effective_gantry_hardware_kit()} gantry kit, so the kit's own XY-joints are modeled."
        ]
    settings = opt["settings"]
    target_g = float(opt["dressed_pair_mass_g"])
    dressed_g = float(assembly.y_carriage_joints_mass_kg) * 1e3
    if opt.get("stiffness_model") == "baked_cad":
        exp_prefix = (
            "HIGHLY EXPERIMENTAL (unbuilt generative concept) — "
            if opt.get("experimental")
            else ""
        )
        out = [
            f"XY-joints: {exp_prefix}{opt['short_name']} at {dressed_g:.1f} g dressed per pair "
            f"({opt['verification']} mass), modeled with baked explicit bolted-contact CAD FEA superelements."
        ]
    else:
        out = [
            f"XY-joints: {opt['short_name']} at {dressed_g:.1f} g dressed per pair ({opt['verification']} mass). "
            "No CAD or stiffness measurement is published for them, so XY-station stiffness is still the kit's "
            "CAD joint; the maker states they are not designed for torsional loads and need a balanced toolhead."
        ]
    if spec.gantry.y_rail_profile != settings["y_rail_profile"] or abs(dressed_g - target_g) > 1.0:
        out.append(
            f"XY-joints: spec does not match {opt['short_name']} as weighed ({target_g:.1f} g dressed on "
            f"{settings['y_rail_profile']}): it has {dressed_g:.1f} g on {spec.gantry.y_rail_profile}. "
            "Use apply_gantry_xy_joints (or re-pick the option in Studio) to sync Y rails and carriage mass."
        )
    return out


def _compute_scores_and_diagnostics(
    spec: PrinterSpec,
    assembly: AssemblyModel,
    collision: CollisionReport,
    static_fea: StaticFEAResult,
    modal_fea: ModalResult,
    kinematics: KinematicsReport,
    thermal: HotendThermalReport,
    vprint: VirtualPrintReport,
    thermal_structural: ThermalStructuralReport | None = None,
    workspace_frf: WorkspaceFRFMap | None = None,
    rcsa: RCSAResult | None = None,
    bed_plate_fea: BedPlateFEAResult | None = None,
    motion_limits: dict[str, Any] | None = None,
    bom_total_cost_usd: float | None = None,
    accel_override_mm_s2: float | None = None,
    is_default_benchmark: bool = False,
) -> tuple[ScoreBreakdown, list[str]]:
    diag: list[str] = []
    if spec.subsystem_isolation.is_active():
        idealized_list = ", ".join(spec.subsystem_isolation.active_rigid_subsystems())
        diag.append(
            f"ISOLATION MODE: Idealized (rigid) subsystems: {idealized_list}. "
            "Shaper and acceleration scores reflect only the remaining active subsystems."
        )

    # 1. Structural score (non-cancelling dynamic flex at fixed 10k mm/s^2 reference,
    #    high fundamental freq rewarded up to 200 Hz, SF >= 4)
    sf_x = (
        float(static_fea.structural_flex_x_um)
        if getattr(static_fea, "structural_flex_x_um", 0.0) > 0.0
        else float(static_fea.accel_deflection_x_um)
    )
    sf_y = (
        float(static_fea.structural_flex_y_um)
        if getattr(static_fea, "structural_flex_y_um", 0.0) > 0.0
        else float(static_fea.accel_deflection_y_um)
    )
    inertial_defl_um = max(sf_x, sf_y)
    eval_accel_for_static = max(
        float(
            accel_override_mm_s2
            if accel_override_mm_s2 is not None
            else spec.kinematics.max_accel_mm_s2
        ),
        1.0,
    )
    inertial_defl_ref_um = inertial_defl_um * (10000.0 / eval_accel_for_static)
    # Smooth saturating deflection penalty (avoids hard clamp plateau and excludes static gravity sag)
    defl_pen = 45.0 * (1.0 - math.exp(-inertial_defl_ref_um / 40.0))
    f0 = modal_fea.fundamental_freq_hz
    freq_bonus = min(36.0, f0 * 0.60) + min(12.0, max(0.0, f0 - 60.0) / 12.0)
    sf_pen = 0.0 if static_fea.min_safety_factor >= 4.0 else (4.0 - static_fea.min_safety_factor) * 10.0
    mount_dyn = modal_fea.mounting_dynamics or {}
    mount_pen = 0.0
    if mount_dyn:
        # Compliant/suspended mounts trade anchoring rigidity for vibration isolation:
        # penalize whole-printer recoil (and overloaded/overstretched suspension lines) so
        # unbolting a frame into a free-free mode does not look like a structural upgrade.
        rx = float((mount_dyn.get("x") or {}).get("frame_recoil_ratio", 0.0))
        ry = float((mount_dyn.get("y") or {}).get("frame_recoil_ratio", 0.0))
        max_recoil = max(rx, ry)
        mount_pen += min(12.0, 90.0 * max_recoil)
        susp_info = mount_dyn.get("suspension")
        if susp_info:
            if float(susp_info["safety_factor"]) < float(susp_info["design_factor"]):
                mount_pen += 10.0
            if float(susp_info["static_stretch_mm"]) > 0.5 * float(susp_info["line_length_mm"]):
                mount_pen += 8.0
        stab_info = mount_dyn.get("stability")
        if stab_info:
            if stab_info.get("load_window_status") == "overloaded":
                mount_pen += 3.0
            if stab_info.get("tipping_risk"):
                mount_pen += 4.0
    structural = max(0.0, min(100.0, 52.0 + freq_bonus - defl_pen - sf_pen - mount_pen))

    if modal_fea.fundamental_freq_hz < 40.0:
        fund_mode = modal_fea.modes[0] if modal_fea.modes else None
        fund_area = fund_mode.dominant_problem_area if fund_mode is not None else "frame"
        bed_share = (
            float(fund_mode.subsystem_share_pct.get("bed", 0.0))
            if fund_mode is not None
            else 0.0
        )
        if fund_area == "bed" or bed_share >= 50.0:
            diag.append(
                f"Low bed/Z-mount natural frequency ({modal_fea.fundamental_freq_hz:.1f} Hz): "
                f"fundamental mode is a bed/Z-mount compliance mode ('{spec.bed.mount_type}' / '{spec.bed.z_drive}')."
            )
        elif fund_area in ("gantry", "toolhead"):
            diag.append(
                f"Low {fund_area} natural frequency ({modal_fea.fundamental_freq_hz:.1f} Hz): "
                f"fundamental mode is dominated by {fund_area} structural compliance relative to moving mass."
            )
        else:
            diag.append(
                f"Low frame natural frequency ({modal_fea.fundamental_freq_hz:.1f} Hz): "
                "main limit is outer frame racking and bending stiffness relative to moving/frame mass."
            )
    suspension = mount_dyn.get("suspension")
    if suspension:
        if float(suspension["safety_factor"]) < float(suspension["design_factor"]):
            diag.append(
                f"Suspension line overload ({suspension['line_tension_n']:.0f} N per line on "
                f"'{suspension['line']}', break {suspension['line_break_strength_n']:.0f} N): safety factor "
                f"{suspension['safety_factor']:.1f} is below the {suspension['design_factor']:.0f}x design factor "
                "for a hanging load; use a stronger line, more lines, or less ballast."
            )
        if float(suspension["static_stretch_mm"]) > 0.5 * float(suspension["line_length_mm"]):
            diag.append(
                f"Suspension line overstretched ({suspension['static_stretch_mm']:.0f} mm static stretch on a "
                f"{suspension['line_length_mm']:.0f} mm line): elastic cord this soft bottoms out; "
                "use a stiffer line or more strands."
            )
    mount_stab = mount_dyn.get("stability")
    if mount_stab:
        if mount_stab.get("load_window_status") == "overloaded":
            diag.append(
                f"Isolator feet are overloaded ({mount_stab['per_foot_load_n']:.1f} N/foot vs "
                f"{mount_stab['load_max_n']:.1f} N max rated; {mount_stab['preload_stiffness_scale']:.1f}x bottom-out stiffening)."
            )
        if mount_stab.get("walking_risk"):
            diag.append(
                f"Printer walking / foot-slip risk at {mount_stab['eval_accel_mm_s2']:.0f} mm/s² "
                f"(peak lateral shear {mount_stab['peak_foot_shear_n']:.1f} N vs "
                f"{mount_stab['static_friction_limit_n']:.1f} N friction, SF={mount_stab['slip_safety_factor']:.2f})."
            )
        if mount_stab.get("tipping_risk"):
            diag.append(
                f"Dynamic corner lift-off / rocking margin is low (tipping SF={mount_stab['tipping_safety_factor']:.2f} "
                f"at {mount_stab['eval_accel_mm_s2']:.0f} mm/s²); bolt the frame or add base ballast/paver."
            )
    if inertial_defl_um > 35.0:
        diag.append(
            f"High inertial nozzle deflection ({inertial_defl_um:.1f} um under {eval_accel_for_static:.0f} mm/s^2 acceleration, "
            f"{inertial_defl_ref_um:.1f} um @ 10k mm/s^2; static gravity sag {static_fea.gravity_sag_toolhead_um:.1f} um): "
            "main limit is gantry/toolhead dynamic structural stiffness relative to moving inertial load."
        )
    car_mat_id = spec.toolhead.effective_carriage_mount_material
    body_mat_id = spec.toolhead.effective_body_material
    th_mat_label = (
        f"'{body_mat_id}'"
        if car_mat_id == body_mat_id
        else f"'{car_mat_id}' carriage / '{body_mat_id}' body"
    )
    if static_fea.nozzle_twist_amplification_pct > 45.0:
        diag.append(
            f"High nozzle-tip lever-arm twist amplification (+{static_fea.nozzle_twist_amplification_pct:.1f}% vs X-beam center, "
            f"{static_fea.nozzle_twist_angle_mrad:.2f} mrad): main limit is toolhead mount compliance "
            f"({th_mat_label}) and CoG/nozzle lever arm overhang."
        )
    if spec.toolhead.z_probe_type in ("printed_tap", "cnc_tap"):
        max_th_share = max(
            (float(m.subsystem_share_pct.get("toolhead", 0.0)) for m in modal_fea.modes),
            default=0.0,
        )
        max_flop = max((float(m.toolhead_flop_pct) for m in modal_fea.modes), default=0.0)
        if (
            max_th_share > 25.0
            or max_flop > 25.0
            or static_fea.nozzle_twist_amplification_pct > 25.0
            or (rcsa is not None and rcsa.whip_risk)
        ):
            diag.append(
                f"Voron Tap probe ('{spec.toolhead.z_probe_type}') adds moving carriage mass and sliding-rail pitch compliance "
                f"(toolhead compliance {max_th_share:.1f}%, nozzle whip +{static_fea.nozzle_twist_amplification_pct:.1f}%): "
                "main limit is Z-probe carriage pitch compliance and overhanging mass."
            )
    if (
        spec.architecture == "corexy"
        and spec.frame.enclosed_panels
        and spec.frame.panel_mounting == "bolted_structural"
        and 0.0 < modal_fea.panel_drum_freq_hz < 65.0
    ):
        diag.append(
            f"Panel oil-canning / drum resonance risk ({modal_fea.panel_drum_freq_hz:.1f} Hz < 65 Hz): "
            f"{spec.frame.panel_thickness_mm:.1f} mm {spec.frame.panel_material} panels vibrate out-of-plane "
            "within print excitation bandwidth (main limit: panel flexural rigidity)."
        )
    if (
        structural < 80.0
        and spec.is_flying_gantry
        and spec.frame.enclosed_panels
        and spec.frame.panel_mounting == "bolted_structural"
        and spec.frame.bolt_panels_to_gantry
    ):
        diag.append(
            "Flying-gantry CoreXY (belted_quad_z): structural panels bolt only to the outer frame perimeter "
            "and cannot couple into the moving Z gantry beams (main limit: unbraced gantry Y-rail load path)."
        )
    if spec.frame.enclosed_panels and spec.frame.panel_mounting != "none":
        ch_t = float(spec.frame.chamber_temp_c)
        if ch_t >= 50.0:
            active_faces = ("rear", "left", "right") + (("top",) if spec.frame.top_panel else ())
            seen_panel_mats: set[str] = set()
            frame_mat = get_material(spec.frame.material)
            panel_span_mm = max(
                float(spec.frame.width_mm),
                float(spec.frame.depth_mm),
                float(spec.frame.height_mm),
            )
            for face in active_faces:
                mat_id, _ = spec.frame.effective_panel_spec(face)
                if mat_id in seen_panel_mats:
                    continue
                seen_panel_mats.add(mat_id)
                pmat = get_material(mat_id)
                if (
                    pmat.sandwich is not None
                    and pmat.sandwich.core_softening_temp_c is not None
                    and ch_t >= 60.0
                ):
                    core_ret_pct = pmat.sandwich.core_modulus_retention_at_temp(ch_t) * 100.0
                    g_core_mpa = pmat.sandwich.core_shear_modulus_at_temp_pa(ch_t) * 1e-6
                    if ch_t >= 80.0:
                        diag.append(
                            f"ACM panel LDPE core exceeds 80 C rated ceiling at {ch_t:.0f} C chamber "
                            f"('{pmat.id}' retains {core_ret_pct:.0f}% core shear modulus, G_core = {g_core_mpa:.0f} MPa): "
                            "severe bolt preload relaxation and core creep/delamination risk; switch to solid aluminum sheet."
                        )
                    else:
                        diag.append(
                            f"ACM panel LDPE core softening in heated chamber ({ch_t:.0f} C, approaching 80 C ceiling; "
                            f"'{pmat.id}' retains {core_ret_pct:.0f}% core shear modulus, G_core = {g_core_mpa:.0f} MPa): "
                            "unpotted M5 bolt preload creeps under heat; use solid aluminum sheet for structural hot chambers."
                        )
                elif (
                    spec.frame.panel_mounting == "bolted_structural"
                    and pmat.sandwich is None
                    and pmat.youngs_modulus_pa < 10.0e9
                    and pmat.thermal_expansion_1_k > 45.0e-6
                ):
                    delta_cte = max(0.0, float(pmat.thermal_expansion_1_k) - float(frame_mat.thermal_expansion_1_k))
                    dl_mm = delta_cte * max(ch_t - 25.0, 0.0) * panel_span_mm
                    near_tg = pmat.tg_c is not None and ch_t >= float(pmat.tg_c) - 20.0
                    if dl_mm >= 0.40 or near_tg:
                        e_ret_pct = pmat.modulus_retention_at_temp(ch_t) * 100.0
                        diag.append(
                            f"Bolted polymer panel CTE mismatch in heated chamber ({pmat.name} at {ch_t:.0f} C: "
                            f"~{dl_mm:.2f} mm differential expansion across {panel_span_mm:.0f} mm vs {frame_mat.name}, "
                            f"{e_ret_pct:.0f}% modulus retained): rigid perimeter M5 bolting risks bowing or hole crazing "
                            "(slotting holes removes shear coupling); use clip_enclosure or solid aluminum sheet."
                        )

    limits = (
        motion_limits
        if motion_limits is not None
        else _compute_motion_limits(spec, modal_fea, kinematics, thermal)
    )

    # 2. Dynamics score (3-way achievable accel capped by shaper/motor/belt & configured limit,
    #    torque margin at achievable envelope, belt integrity)
    achievable_a = float(limits["achievable_max_accel_mm_s2"])
    cfg_a = max(float(spec.kinematics.max_accel_mm_s2), 0.0)
    # 85% hardware capability + 15% configured utilization: rewards hardware upgrades even when
    # configured accel is below ceiling, while strictly penalizing derating below achievable limits.
    eff_a = 0.85 * achievable_a + 0.15 * min(achievable_a, cfg_a)
    accel_score = min(45.0, (eff_a / 12000.0) * 45.0) + min(
        10.0, max(0.0, eff_a - 12000.0) / 6000.0
    )
    drive_sf = (
        1.15
        if spec.kinematics.drive_type == "foc_servo"
        else (1.20 if spec.kinematics.drive_type == "closed_loop_stepper" else 1.35)
    )
    # Torque headroom is scored at the hardware's reference speed (the one vel_derate_pen below
    # measures derating against), not at the configured top speed: the stepper's available torque
    # falls with speed, so scoring it at the configured speed rewarded lowering that speed, which
    # the derating penalty only covers below the reference.
    ref_vel = min(450.0, float(kinematics.motor_max_velocity_mm_s))
    kin_torque = kinematics
    if abs(float(spec.kinematics.max_velocity_mm_s) - ref_vel) > 1e-9:
        import copy

        spec_ref = spec.model_copy(deep=True)
        spec_ref.kinematics.max_velocity_mm_s = ref_vel
        asm_ref = copy.copy(assembly)
        asm_ref.spec = spec_ref
        kin_torque = analyze_kinematics(asm_ref)
    intrinsic_torque_margin = drive_sf * (
        float(kin_torque.motor_max_accel_mm_s2) / max(achievable_a, 1.0)
    )
    eff_torque_margin = min(float(kin_torque.torque_safety_margin), intrinsic_torque_margin)
    torque_score = min(30.0, eff_torque_margin * 15.0)
    belt_score = 0.0 if kinematics.belt_slip_risk else 15.0
    belt_overtension_pen = 8.0 if kinematics.belt_overtension_risk else 0.0
    shaft_bend_pen = 6.0 if kinematics.shaft_bending_risk else 0.0
    bracket_creep_pen = 5.0 if kinematics.bracket_creep_risk else 0.0
    vel_derate_pen = (
        10.0 * max(0.0, 1.0 - float(spec.kinematics.max_velocity_mm_s) / max(ref_vel, 1.0))
        if float(spec.kinematics.max_velocity_mm_s) < ref_vel
        else 0.0
    )
    dynamics = max(
        0.0,
        min(
            100.0,
            accel_score
            + torque_score
            + belt_score
            - belt_overtension_pen
            - shaft_bend_pen
            - bracket_creep_pen
            - vel_derate_pen,
        ),
    )
    diag.extend(_xy_joint_diagnostics(spec, assembly))
    diag.extend(_shaper_close_call_diagnostics(modal_fea))
    if kinematics.step_skip_risk:
        diag.append(
            f"Motor drive margin is low ({kinematics.torque_safety_margin:.2f}x). "
            f"The installed drives support {kinematics.max_safe_accel_motor_mm_s2:.0f} mm/s^2 at target speed."
        )
    for winding in kinematics.rotary_windings:
        motor = winding.stepper
        if winding.overcurrent:
            diag.append(
                f"{winding.axis} stepper overcurrent risk ({winding.current_a:.2f} A RMS exceeds "
                f"105% of the {motor.rated_current_a:.2f} A rating, {winding.heat_w:.1f} W/motor)."
            )
        elif winding.thermal_risk:
            diag.append(
                f"{winding.axis} stepper winding thermal risk ({winding.temp_c:.0f}°C in "
                f"{spec.frame.chamber_temp_c:.0f}°C chamber, Class {motor.insulation_class} "
                f"{motor.max_winding_temp_c:.0f}°C limit, {winding.heat_w:.1f} W/motor)."
            )
    if kinematics.belt_span_unloading_risk:
        diag.append(
            f"Belt slack-span unloading risk at {spec.kinematics.max_accel_mm_s2:.0f} mm/s^2: "
            f"worst-corner slack tension drops to {kinematics.belt_min_slack_tension_n:.1f} N <= 0 N "
            f"(share {kinematics.belt_worst_slack_load_share:.2f} vs center {kinematics.belt_center_slack_load_share:.2f}; "
            f"pretension {kinematics.belt_slip_pretension_n:.1f} N)."
        )
    elif kinematics.belt_slip_risk or kinematics.belt_tooth_jump_risk:
        if kinematics.belt_teeth_in_mesh < 6.0:
            diag.append(
                f"Belt pulley tooth-jump risk: only {kinematics.belt_teeth_in_mesh:.1f} teeth in mesh "
                f"(below 6-tooth synchronous belt rating threshold)."
            )
        else:
            diag.append(
                f"Belt slack-side slip / tooth-jump risk at {spec.kinematics.max_accel_mm_s2:.0f} mm/s^2: "
                f"worst-corner slack tension {kinematics.belt_min_slack_tension_n:.1f} N "
                f"(share {kinematics.belt_worst_slack_load_share:.2f}, pretension {kinematics.belt_slip_pretension_n:.1f} N)."
            )
    if kinematics.belt_overtension_risk:
        diag.append(
            f"Belt overtension risk (peak {kinematics.belt_peak_tension_n:.1f} N > rated "
            f"{kinematics.belt_max_working_tension_n:.1f} N): peak dynamic load exceeds the "
            f"{kinematics.belt_label} working tension limit."
        )
    for installed in kinematics.installed_belts:
        belt = installed.belt
        if installed.steel_fatigue:
            diag.append(
                f"Steel-core belt fatigue fracture risk ({installed.axis} {belt.label}): "
                f"steel cords bend repeatedly around the {belt.pulley_teeth}T pulley."
            )
        elif installed.bend_fatigue:
            diag.append(
                f"Belt minimum bend-radius risk ({installed.axis} {belt.label}): "
                f"{belt.pulley_teeth}T pulley / {belt.effective_back_idler_diameter_mm:.1f} mm back-idler "
                f"against a {belt.min_pulley_teeth}T / {belt.min_back_idler_diameter_mm:.0f} mm minimum."
            )
        if installed.creep:
            if belt.core == "aramid":
                diag.append(
                    f"Aramid belt cord viscoelastic relaxation risk ({installed.axis}, {belt.pretension_n:.0f} N "
                    "sustained preload): aramid/Kevlar cords exhibit tension relaxation under high preload."
                )
            elif belt.body_material == "fiber_braid":
                diag.append(
                    f"UHMWPE/Dyneema capstan line creep risk ({installed.axis} {belt.label} at "
                    f"{belt.pretension_n:.0f} N, {spec.frame.chamber_temp_c:.0f}°C): consider Dyneema DM20 "
                    "(<=55°C) or Vectran LCP (zero creep, 150°C) for permanent preload."
                )
            else:
                retention = 100.0 * belt.tooth_modulus_retention(spec.frame.chamber_temp_c)
                diag.append(
                    f"TPU belt matrix thermal softening & relaxation risk ({installed.axis} {belt.label} at "
                    f"{spec.frame.chamber_temp_c:.0f} C, {retention:.0f}% tooth stiffness retention)."
                )
        if belt.validation_tier in ("theoretical", "experimental"):
            tier_label = (
                "Theoretical / unproven on 3D printers" if belt.validation_tier == "theoretical"
                else "Experimental custom-hardware belt"
            )
            lead_issue = f" Key real-world caveat: {belt.practical_issues[0]}" if belt.practical_issues else ""
            diag.append(f"{tier_label} ({installed.axis} {belt.label}): {belt.theoretical_summary}{lead_issue}")
    cap_info = kinematics.capstan
    if isinstance(cap_info, dict) and cap_info.get("active"):
        drum_d = cap_info.get("drum")
        red_d = cap_info.get("reducer")
        if isinstance(drum_d, dict):
            if drum_d.get("fleet_angle_risk"):
                diag.append(
                    f"Capstan drum fleet-angle risk ({drum_d['fleet_angle_deg']:.2f}° > "
                    f"{drum_d['fleet_angle_limit_deg']:.1f}° limit, axial travel {drum_d['axial_travel_mm']:.1f} mm "
                    f"over {drum_d['lead_distance_mm']:.0f} mm lead): increase drum diameter, lead distance, or use a translating drum."
                )
            if cap_info.get("traction_slip_risk"):
                diag.append(
                    f"Friction-wrapped capstan traction slip risk (margin {cap_info['traction_safety_margin']:.2f}x, "
                    f"mu_eff={drum_d['mu_eff']:.2f} over {drum_d['wrap_turns']:.1f} turns): add wraps, switch to V-groove, or clamp/pin cable to drum."
                )
            if drum_d.get("plastic_drum_creep_risk"):
                diag.append(
                    "Printed PET-CF capstan drum creep risk (>45 N cable preload): switch to 7075-T6 / 6061-T6 aluminum or steel drums."
                )
        if isinstance(red_d, dict):
            if red_d.get("stage1_pinion_fatigue_risk"):
                diag.append(
                    f"Capstan reducer stage-1 pinion bending fatigue risk (D/d={red_d['stage1_pinion_d_over_d']:.1f} < "
                    f"{red_d['stage1_min_d_over_d']:.1f} on {red_d['input_pinion_diam_mm']:.1f} mm pinion, "
                    f"sigma_b={red_d['stage1_outer_wire_stress_mpa']:.0f} MPa): enlarge input pinion or switch stage-1 cable to 0.61 mm tungsten / Dyneema DM20 / Vectran."
                )
            if red_d.get("stage1_unloading_risk") or red_d.get("stage1_slip_risk"):
                diag.append(
                    f"Capstan reducer stage-1 traction/unloading risk (required {red_d['stage1_required_force_n']:.1f} N vs "
                    f"limit {red_d['stage1_slip_force_n']:.1f} N at {red_d['stage1_pretension_n']:.0f} N preload): increase stage-1 pretension or enable dual-cable figure-8."
                )
    if kinematics.bracket_creep_risk:
        peak_preload = max(b.belt.pretension_n for b in kinematics.installed_belts)
        creep_limit_n = float(resolve_gantry_bracket(spec)["creep_tension_limit_n"])
        diag.append(
            f"Gantry bracket creep risk ({peak_preload:.0f} N belt pretension > "
            f"{creep_limit_n:.0f} N sustained limit for '{spec.gantry.bracket_material}'): "
            "main limit is sustained viscoelastic creep strength of the bracket material."
        )
    carriage_preload = max(
        (b.belt.pretension_n for b in kinematics.installed_belts if b.axis in ("X", "XY")), default=0.0
    )
    if (carriage_preload > 50.0 and car_mat_id == "abs_printed"
            and not (kinematics.bracket_creep_risk and spec.gantry.bracket_material == "abs_printed")):
        diag.append(
            f"High-tension printed mount creep warning ({carriage_preload:.0f} N with "
            f"'{car_mat_id}' toolhead carriage): sustained belt preload exceeds long-term "
            "viscoelastic creep margin of unfilled polymer."
        )
    if kinematics.shaft_bending_risk:
        detail = (
            f"idler shaft deflection {kinematics.idler_shaft_deflection_um:.1f} µm exceeds 12 µm"
            if kinematics.idler_shaft_deflection_um > 12.0 else "installed belt pretension exceeds the single-shear shaft limit"
        )
        support = " Consider double-shear support." if not spec.gantry.double_shear_pulleys else ""
        diag.append(f"Pulley shaft bending risk: {detail}.{support}")
    if not kinematics.delta_workspace_valid:
        diag.append(
            f"Delta arm workspace geometry limit: arm length ({spec.kinematics.delta_arm_length_mm:.0f} mm) "
            "cannot reach full build volume perimeter within rod-angle limits."
        )
    if workspace_frf is not None:
        if workspace_frf.worst_corner_drop_pct > 12.0:
            diag.append(
                f"CoreXY corner belt-span asymmetry drops workspace frequency by "
                f"{workspace_frf.worst_corner_drop_pct:.1f}% (center {workspace_frf.center_freq_hz:.1f} Hz -> "
                f"corner {workspace_frf.min_freq_hz:.1f} Hz, max X-Y cross-coupling {workspace_frf.max_cross_coupling_pct:.1f}%): "
                "main limit is asymmetric free belt-span stiffness across the XY workspace."
            )
        if workspace_frf.midband_instability_risk and kinematics.rotary_windings:
            diag.append(
                "Open-loop stepper mid-band resonance risk (negative electrical L/R damping at speed): "
                "main limit is winding inductance-to-voltage time constant limiting high-speed phase margin."
            )
        if workspace_frf.foc_stability_risk:
            pm_txt = (
                f"{workspace_frf.foc_min_phase_margin_deg:.1f}° PM"
                if workspace_frf.foc_min_phase_margin_deg is not None
                else "low PM"
            )
            gm_txt = (
                f", {workspace_frf.foc_min_gain_margin_db:.1f} dB GM"
                if workspace_frf.foc_min_gain_margin_db is not None
                and math.isfinite(workspace_frf.foc_min_gain_margin_db)
                else ""
            )
            diag.append(
                f"FOC closed-loop stability margin warning ({pm_txt}{gm_txt}; targets >= 35° PM, >= 8 dB GM): "
                "lower velocity/position loop bandwidth or widen/detune the BIQUAD_T notch across belt anti-resonance."
            )
    if rcsa is not None and rcsa.whip_risk:
        diag.append(
            f"Nozzle-to-sensor whip risk ({rcsa.nozzle_to_sensor_amp_ratio:.2f}x > 1.35x at "
            f"{rcsa.nozzle_tip_peak_freq_hz:.1f} Hz): main limit is toolhead mount bending stiffness "
            f"({th_mat_label}) and CoG/nozzle lever arm."
        )

    diag.extend(_kalico_feature_diagnostics(spec, modal_fea, kinematics))

    shaper_a = float(modal_fea.recommended_max_accel_mm_s2)
    motor_a = float(kinematics.motor_max_accel_mm_s2)
    if limits["accel_limiting_factor"] == "motor" and motor_a < shaper_a * 0.95:
        limiting_drive = (
            spec.gantry.x_drive_kind if kinematics.motor_max_accel_x_mm_s2 <= kinematics.motor_max_accel_y_mm_s2
            else spec.gantry.y_drive_kind
        )
        if spec.architecture in ("box_cartesian", "cartesian_bedslinger") and limiting_drive == "linear_motor":
            diag.append(
                f"Linear motor thrust limits acceleration to {motor_a:.0f} mm/s^2 "
                f"(shaper {shaper_a:.0f} mm/s^2). Reduce moving mass or increase mover thrust."
            )
        else:
            diag.append(
                f"Acceleration is motor-torque limited ({motor_a:.0f} mm/s^2 vs shaper {shaper_a:.0f} mm/s^2): "
                "main levers are 48 V bus voltage, AWD / FOC Servo drive, higher run current, "
                "20T pulleys for torque (vs 24T for top speed), and lighter moving gantry/toolhead mass."
            )
    if spec.kinematics.max_velocity_mm_s > kinematics.motor_max_velocity_mm_s * 1.05:
        if kinematics.motor_velocity_limit_source == "linear_motor_thrust":
            ceiling = f"{kinematics.motor_velocity_limit_axis} linear drive cannot sustain motion against rail drag"
        elif kinematics.motor_velocity_limit_source == "linear_motor_rating":
            ceiling = f"{kinematics.motor_velocity_limit_axis} linear drive speed limit"
        else:
            motor = (spec.kinematics.effective_y_stepper if kinematics.motor_velocity_limit_axis == "Y"
                     else spec.kinematics.effective_x_stepper)
            ceiling = f"motor back-EMF + w_e*L*i voltage ceiling at {motor.supply_voltage_v:.0f} V"
        diag.append(
            f"WARN: Configured max velocity ({spec.kinematics.max_velocity_mm_s:.0f} mm/s) exceeds "
            f"{ceiling} ({kinematics.motor_max_velocity_mm_s:.0f} mm/s)."
        )

    # 3. Thermal score (volumetric flow, heatup speed, heat creep safety)
    flow_score = min(55.0, (thermal.max_volumetric_flow_mm3_s / 35.0) * 55.0)
    if thermal.heatup_time_215c_s is None:
        heatup_score = 0.0
    else:
        heatup_score = max(
            0.0, min(25.0, 25.0 * (1.0 - max(0.0, thermal.heatup_time_215c_s - 25.0) / 140.0))
        )
    creep_score = 0.0 if thermal.heat_creep_risk else 20.0
    thermal_score = max(0.0, min(100.0, flow_score + heatup_score + creep_score))
    if thermal.target_exceeds_hotend_rating:
        diag.append(
            f"WARN: Requested {thermal.target_temp_c:.0f} C exceeds the installed hotend's "
            f"{thermal.hotend_max_temp_c:.0f} C rating. Usable extrusion flow is zero at this setpoint."
        )
    if not thermal.target_temp_reachable:
        diag.append(
            f"WARN: Hotend cannot reach target temperature ({thermal.target_temp_c:.0f} C): "
            f"steady heat loss ({thermal.steady_heat_loss_w:.1f} W) exceeds heater power."
        )
    if thermal.heat_creep_risk:
        diag.append(
            f"Heat creep risk (cold-side throat {thermal.cold_side_temp_c:.1f} C > 52 C): "
            "main limit is heatbreak axial thermal conductance relative to heatsink convective cooling capacity."
        )
    if thermal.max_volumetric_flow_mm3_s < 18.0:
        detail = ""
        if thermal.flow_limiting_factor == "melt_zone_conduction":
            detail = (
                f" (Cool Center exit core {thermal.melt_exit_core_temp_c:.0f} C vs "
                f"mean {thermal.melt_exit_temp_c:.0f} C; a CHT/HF core or longer melt zone cures core starvation)"
            )
        diag.append(
            f"Hotend volumetric flow capped at {thermal.max_volumetric_flow_mm3_s:.1f} mm^3/s: "
            f"primary thermal/extrusion bottleneck is {thermal.flow_limiting_factor}{detail}."
        )
    if (
        thermal.silicone_sock == "none"
        and thermal.flow_limiting_factor == "heater_power"
        and thermal.heater_duty_at_max_flow_pct >= 80.0
    ):
        diag.append(
            f"Bare uninsulated heater block under airflow (printing heat loss {thermal.printing_heat_loss_w:.1f} W, "
            f"{thermal.heater_duty_at_max_flow_pct:.0f}% heater duty): installing a silicone sock lowers convective "
            "heat loss and frees wattage for melt throughput."
        )
    if (
        thermal.target_temp_reachable
        and thermal.max_volumetric_flow_mm3_s > 0.0
        and (thermal.target_temp_c - thermal.nozzle_tip_temp_c) >= 18.0
    ):
        diag.append(
            f"Exposed nozzle tip droop ({thermal.nozzle_tip_temp_c:.0f} C vs {thermal.target_temp_c:.0f} C setpoint): "
            "low-conductivity nozzle alloy or dry M6 threads cool the tip under flow; boron nitride paste or "
            "tungsten carbide / ObXidian copper-core nozzles recover tip temperature."
        )
    if thermal_structural is not None and thermal_structural.x_beam_tg_warning:
        x_beam_mat = get_material(spec.gantry.x_beam_material)
        tg_note = f" (Tg {x_beam_mat.tg_c:.0f} C)" if x_beam_mat.tg_c is not None else ""
        diag.append(
            f"Composite X-beam epoxy matrix softening at {thermal_structural.chamber_temp_c:.0f} C chamber"
            f"{tg_note} ('{spec.gantry.x_beam_material}' retains "
            f"{thermal_structural.x_beam_modulus_retention_pct:.1f}% E / "
            f"{thermal_structural.x_beam_shear_retention_pct:.1f}% G): "
            "main limit is matrix glass-transition softening; upgrade to "
            "'carbon_fiber_torsional_45' or 'carbon_fiber_high_tg' for heated chambers."
        )
    if spec.gantry.x_beam_profile == "cf_tube_20x20x1":
        diag.append(
            "Thin 1.0 mm carbon fiber X-beam wall ('cf_tube_20x20x1') risks local bolt-bearing "
            "crushing under M3 rail fasteners and high belt tension: install internal "
            "PET-CF/PPA-CF nut-bar inserts or step up to a 1.5-2.0 mm wall tube."
        )
    from printsim.geometry._builder_toolhead import legacy_toolhead_offset_hint

    legacy_offsets = legacy_toolhead_offset_hint(spec)
    if legacy_offsets:
        diag.append(legacy_offsets)
    x_beam_mat_tip = get_material(spec.gantry.x_beam_material)
    if (
        spec.architecture == "corexy"
        and spec.gantry.x_beam_material
        in ("carbon_fiber_tube", "carbon_fiber_high_tg", "carbon_fiber_3k_twill")
        and x_beam_mat_tip.effective_shear_modulus_pa <= 6.0e9
        and float(spec.toolhead.nozzle_offset_mm[2]) <= -35.0
    ):
        diag.append(
            f"Low-shear 0/90 carbon fiber X-beam (G = {x_beam_mat_tip.effective_shear_modulus_pa * 1e-9:.1f} GPa <= 6 GPa) "
            f"with cantilevered toolhead (nozzle Z = {spec.toolhead.nozzle_offset_mm[2]:.0f} mm): "
            "upgrading to ±45°/0° 'carbon_fiber_torsional_45' or 'carbon_fiber_m40j_hm' provides "
            "3-4.5x higher torsional rigidity against cantilevered toolhead twist."
        )
    if thermal_structural is not None:
        if thermal_structural.gantry_bimetallic_bow_um > 40.0:
            diag.append(
                f"Bimetallic X-gantry thermal bow ({thermal_structural.gantry_bimetallic_bow_um:.1f} um at "
                f"{thermal_structural.chamber_temp_c:.0f} C chamber): main limit is CTE mismatch between the "
                "X-gantry beam and steel linear rail causing asymmetric thermal bending."
            )
        if (
            thermal_structural.bed_mount_type == "rigid_4pt"
            and thermal_structural.bed_buckling_taco_um > 30.0
        ):
            diag.append(
                f"Rigid 4-point bed thermal taco buckling ({thermal_structural.bed_buckling_taco_um:.1f} um at "
                f"{thermal_structural.bed_target_temp_c:.0f} C): main limit is over-constrained lateral mounting "
                "blocking radial thermal expansion."
            )
        if thermal_structural.bracket_tg_warning:
            mount_t = float(
                getattr(thermal_structural, "motor_mount_temp_c", thermal_structural.chamber_temp_c)
            )
            gasket_tip = (
                " Adding 2mm PTFE stepper gaskets cuts motor-mount temperature by ~14 C."
                if spec.gantry.stepper_thermal_gasket == "none" and kinematics.rotary_windings
                else ""
            )
            diag.append(
                f"Polymer bracket thermal softening near Tg ({spec.gantry.bracket_material} retains "
                f"{thermal_structural.bracket_modulus_retention_pct:.1f}% modulus at "
                f"{mount_t:.0f} C motor-mount / {thermal_structural.chamber_temp_c:.0f} C chamber): "
                f"main limit is bracket polymer Tg stiffness retention.{gasket_tip}"
            )
        if bool(getattr(thermal_structural, "bearing_cte_pressfit_warning", False)):
            brg_t = float(getattr(thermal_structural, "bearing_temp_c", thermal_structural.chamber_temp_c))
            brg_clr = float(getattr(thermal_structural, "bearing_cte_clearance_um", 0.0))
            diag.append(
                f"F695 bearing press-fit CTE clearance risk ({brg_clr:.1f} um at {brg_t:.0f} C bearing temp "
                "in aluminum housing >66 C): add M5 Belleville disc springs (10x5.2x0.25 mm) for axial preload."
            )
        if bool(getattr(thermal_structural, "toolhead_x_roll_warning", False)):
            cog_dz = float(getattr(thermal_structural, "toolhead_belt_cog_z_offset_mm", 0.0))
            noz_dy = float(getattr(thermal_structural, "toolhead_nozzle_y_lever_mm", 0.0))
            diag.append(
                f"Toolhead X-roll torque overhang (CoG-to-belt Z offset {cog_dz:.1f} mm, nozzle Y lever "
                f"{noz_dy:.1f} mm): aligns inertia off the MGN12H roll neutral axis — belt-coplanar "
                "toolhead geometry (e.g. Monolith Toolhead) minimizes X-axis roll ringing."
            )
        elif spec.toolhead.mount_material != spec.gantry.bracket_material:
            th_mat = get_material(spec.toolhead.mount_material)
            th_ret = th_mat.modulus_retention_at_temp(thermal_structural.chamber_temp_c)
            if th_mat.tg_c is not None and (
                thermal_structural.chamber_temp_c >= th_mat.tg_c - 5.0 or th_ret < 0.80
            ):
                diag.append(
                    f"Toolhead mount polymer thermal softening near Tg ({spec.toolhead.mount_material} retains "
                    f"{th_ret * 100.0:.1f}% modulus at {thermal_structural.chamber_temp_c:.0f} C): "
                    "main limit is mount polymer Tg stiffness retention."
                )

    if bed_plate_fea is not None:
        if bed_plate_fea.plate_flatness_um >= 50.0:
            if bed_plate_fea.taco_buckling_um >= 30.0:
                diag.append(
                    f"Bed plate flatness error is {bed_plate_fea.plate_flatness_um:.1f} um after plane removal "
                    f"({bed_plate_fea.first_layer_risk} first-layer risk; rigid tilt {bed_plate_fea.rigid_tilt_um:.1f} um, "
                    f"mount settlement {bed_plate_fea.mount_settlement_um:.1f} um): main limit is over-constrained "
                    f"thermal bow ({bed_plate_fea.taco_buckling_um:.1f} um) from rigid lateral mounting."
                )
            else:
                diag.append(
                    f"Bed plate flatness error is {bed_plate_fea.plate_flatness_um:.1f} um after plane removal "
                    f"({bed_plate_fea.first_layer_risk} first-layer risk; rigid tilt {bed_plate_fea.rigid_tilt_um:.1f} um, "
                    f"mount settlement {bed_plate_fea.mount_settlement_um:.1f} um): main limit is bed plate flexural "
                    "rigidity against non-planar gravity sag and thermal gradient bow."
                )
        elif bed_plate_fea.rigid_tilt_um >= 120.0:
            diag.append(
                f"Large cantilevered bed tilt/droop ({bed_plate_fea.rigid_tilt_um:.1f} um rigid tilt; "
                f"non-planar plate flatness error {bed_plate_fea.plate_flatness_um:.1f} um after plane removal, "
                f"{bed_plate_fea.first_layer_risk} first-layer risk): main limit is cantilevered Z-bed support "
                "compliance causing front-edge droop under load."
            )
        if bed_plate_fea.plate_first_mode_hz < 60.0:
            if bed_plate_fea.plate_first_mode_type == "cantilever_flap":
                bed_mode_limit = "cantilevered Z-support pitch compliance"
            elif bed_plate_fea.plate_first_mode_type == "mount_bounce":
                bed_mode_limit = "compliant bed-mount vertical spring stiffness"
            else:
                bed_mode_limit = "bed plate flexural stiffness relative to bed mass and support span"
            diag.append(
                f"Low bed plate natural frequency ({bed_plate_fea.plate_first_mode_hz:.1f} Hz, "
                f"{bed_plate_fea.plate_first_mode_type}): main limit is {bed_mode_limit}."
            )

    # 4. Print quality score (directly from virtual G-code print; for default benchmark,
    #    replace small-cube layer-time artifact with speed-independent part-cooling adequacy)
    if not vprint.motion_feasible or vprint.quality_score_status == "infeasible_motion":
        print_quality = 0.0
    elif is_default_benchmark:
        cool_frac = vprint.cooling_warning_layers / max(1, vprint.layer_count)
        intrinsic_cool_pen = max(0.0, (8.0 - spec.toolhead.hotend.part_cooling_cfm) / 8.0) * 12.0
        print_quality = max(
            0.0,
            min(100.0, vprint.print_quality_score + 15.0 * cool_frac - intrinsic_cool_pen),
        )
    else:
        print_quality = vprint.print_quality_score
    if not vprint.motion_feasible:
        axes_txt = "/".join(vprint.infeasible_axes or limits.get("stalled_axes") or ["XY"])
        diag.append(
            f"Virtual print motion infeasible: {vprint.infeasible_segments} commanded move(s) "
            f"({vprint.infeasible_length_mm:.1f} mm) require stalled {axes_txt} axis "
            f"(achievable accel {limits['achievable_max_accel_mm_s2']:.0f} mm/s^2; "
            f"shaper-only limit {limits['shaper_max_accel_mm_s2']:.0f} mm/s^2)."
        )
    if vprint.underextrusion_segments > 0:
        diag.append(
            f"Virtual print detected {vprint.underextrusion_segments} under-extruded moves "
            f"(peak {vprint.peak_volumetric_flow_mm3_s:.1f} vs hotend max {thermal.max_volumetric_flow_mm3_s:.1f} mm^3/s)."
        )
    if vprint.ringing_segments > 0:
        diag.append(
            f"Virtual print detected {vprint.ringing_segments} moves with visible ghosting/ringing "
            f"(recommended input shaper max accel: {modal_fea.recommended_max_accel_mm_s2:.0f} mm/s^2)."
        )

    # 5. Packaging / moving-mass / cost efficiency
    pkg_score = min(45.0, kinematics.packaging_efficiency_pct * 1.4)
    moving_mass_score = max(0.0, min(20.0, 20.0 * (1.0 - max(0.0, assembly.y_moving_mass_kg - 0.35) / 1.5)))
    frame_mass_score = max(0.0, min(10.0, 10.0 * (1.0 - max(0.0, assembly.total_mass_kg - 15.0) / 60.0)))
    mass_score = moving_mass_score + frame_mass_score
    if bom_total_cost_usd is not None:
        cost_score = max(
            0.0,
            min(25.0, 25.0 * (1.0 - max(0.0, bom_total_cost_usd - 550.0) / 2000.0)),
        )
        efficiency = pkg_score + mass_score + cost_score
    else:
        # Packaging and mass account for 75 of the 100 possible points.
        efficiency = (pkg_score + mass_score) * 100.0 / 75.0
        diag.append("BOM pricing is incomplete. The efficiency score uses packaging and mass only.")
    efficiency = max(0.0, min(100.0, efficiency))

    # Hard collision penalty
    collision_pen = 30.0 if collision.has_collision else 0.0
    for issue in collision.issues:
        diag.append(f"COLLISION: {issue}")

    composite = max(
        0.0,
        min(
            100.0,
            0.26 * structural
            + 0.24 * dynamics
            + 0.18 * thermal_score
            + 0.22 * print_quality
            + 0.10 * efficiency
            - collision_pen,
        ),
    )

    if not diag:
        diag.append("Design passes all structural, kinematic, thermal, and virtual print checks cleanly.")

    return (
        ScoreBreakdown(
            structural=structural,
            dynamics=dynamics,
            thermal=thermal_score,
            print_quality=print_quality,
            efficiency=efficiency,
            composite=composite,
        ),
        diag,
    )


def _extract_struct_mass_slope(
    sensitivity: SensitivityReport | None,
    node_ids: tuple[str, ...] | list[str],
    member_ids: tuple[str, ...] | list[str],
    ms_key: str,
) -> float:
    """Return positive structural frequency slope ``df / d(-100 g)`` in ``Hz / -100g``."""
    if sensitivity is None:
        return 0.0
    lumped = getattr(sensitivity, "lumped_mass_sensitivities", None) or {}
    members = getattr(sensitivity, "member_sensitivities", None) or {}
    ms_tot = 0.0
    mass_tot = 0.0
    fallback_hz_weighted = 0.0
    has_ms = False
    for coll, ids in ((lumped, node_ids), (members, member_ids)):
        for key in ids:
            d = coll.get(key)
            if not isinstance(d, dict):
                continue
            mk = float(d.get("mass_kg", 0.0) or 0.0)
            if mk <= 1e-8:
                continue
            mass_tot += mk
            if ms_key in d or "mass_sens_hz" in d:
                has_ms = True
                ms_tot += float(d.get(ms_key, d.get("mass_sens_hz", 0.0)) or 0.0)
            else:
                fallback_hz_weighted += float(d.get("hz_per_100g", 0.0) or 0.0) * mk
    if mass_tot <= 1e-8:
        return 0.0
    if has_ms:
        return max(0.0, -0.1 * ms_tot / mass_tot)
    return max(0.0, -fallback_hz_weighted / mass_tot)


def compute_weight_shaper_gains(
    assembly: AssemblyModel,
    modal_fea: ModalResult,
    sensitivity: SensitivityReport | None = None,
) -> dict[str, Any]:
    """Compute coupled drive + structural input-shaper gains from component weight cuts."""
    sx = modal_fea.shaper_x
    sy = modal_fea.shaper_y
    if sx is None or sy is None:
        limiting_axis = "Y"
        lim = sy if sy is not None else sx
    elif sx.max_accel_mm_s2 < sy.max_accel_mm_s2:
        limiting_axis = "X"
        lim = sx
    elif sy.max_accel_mm_s2 < sx.max_accel_mm_s2:
        limiting_axis = "Y"
        lim = sy
    elif sx.effective_freq_hz < sy.effective_freq_hz:
        limiting_axis = "X"
        lim = sx
    else:
        limiting_axis = "Y"
        lim = sy

    if lim is not None:
        f_eff = float(lim.effective_freq_hz)
        f_struct = float(lim.structural_freq_hz)
        f_drive = float(lim.drive_freq_hz)
        a_max = float(lim.max_accel_mm_s2)
    else:
        f_eff = max(float(modal_fea.fundamental_freq_hz), 5.0)
        f_struct = f_eff
        f_drive = f_eff
        a_max = max(float(modal_fea.recommended_max_accel_mm_s2), 0.0)

    m_lim_g = float(
        assembly.x_moving_mass_kg if limiting_axis == "X" else assembly.y_moving_mass_kg
    ) * 1000.0
    ms_key = "mass_sens_x_hz" if limiting_axis == "X" else "mass_sens_y_hz"

    def _coupled_gain(
        cut_g: float,
        moves_on_limiting: bool,
        struct_hz_per_100g: float,
    ) -> tuple[float, float]:
        if m_lim_g <= 1.0 or f_eff <= 0.0:
            return 0.0, 0.0
        cut_safe = max(0.0, min(float(cut_g), 0.75 * m_lim_g))
        if cut_safe <= 0.0:
            return 0.0, 0.0

        # B-01 consistent moving-mass compliance split:
        # 1/f_eff^2 = 1/f_struct_m^2 + 1/f_drive^2 on the same moving mass m_lim_g.
        inv_f_eff2 = 1.0 / (max(f_eff, 1.0) ** 2)
        inv_f_drv2 = 1.0 / (max(f_drive, 1.0) ** 2)
        inv_f_str_m2 = max(inv_f_eff2 - inv_f_drv2, 1e-12)
        f_struct_m = 1.0 / math.sqrt(inv_f_str_m2)

        if moves_on_limiting:
            mass_boost = math.sqrt(m_lim_g / max(m_lim_g - cut_safe, 1.0))
            f_drive_new = f_drive * mass_boost
            # Cutting moving mass on the limiting axis raises both drive and
            # moving-mass structural compliance frequency; cap structural gain by mass_boost.
            struct_slope_boost = (
                1.0 + max(0.0, float(struct_hz_per_100g)) * (cut_safe / 100.0) / max(f_struct, 5.0)
            )
            f_struct_m_new = f_struct_m * min(max(struct_slope_boost, 1.0), mass_boost)
            # If sensitivity slope is unavailable (or small), moving-mass inertia reduction still
            # lifts the moving-mass compliance mode at least partially via mass_boost.
            if struct_hz_per_100g <= 0.0:
                f_struct_m_new = f_struct_m * mass_boost
        else:
            f_drive_new = f_drive
            if struct_hz_per_100g <= 0.0:
                return 0.0, 0.0
            struct_slope_boost = min(
                1.0 + max(0.0, float(struct_hz_per_100g)) * (cut_safe / 100.0) / max(f_struct, 5.0),
                1.35,
            )
            f_struct_m_new = f_struct_m * struct_slope_boost

        f_eff_new = 1.0 / math.sqrt(
            1.0 / (max(f_struct_m_new, 5.0) ** 2) + 1.0 / (max(f_drive_new, 5.0) ** 2)
        )
        df_hz = max(0.0, f_eff_new - f_eff)
        da = max(0.0, a_max * ((f_eff_new / max(f_eff, 1.0)) ** 2 - 1.0))
        return df_hz, da

    spec = assembly.spec
    arch = spec.architecture
    nmap = assembly.node_map
    gantry_members = [m for m in assembly.members if m.role == "gantry"]

    from printsim.geometry.builder import resolve_toolhead_hardware_accessories

    th_acc = resolve_toolhead_hardware_accessories(spec)
    hotend_mass_g = float(th_acc["effective_hotend_mass_g"])
    toolhead_mass_g = float(assembly.x_moving_mass_kg) * 1000.0
    if toolhead_mass_g <= 0.0:
        toolhead_mass_g = float(th_acc["effective_total_mass_g"])

    hotend_slope = _extract_struct_mass_slope(sensitivity, ("nozzle_tip",), (), ms_key)
    toolhead_slope = _extract_struct_mass_slope(
        sensitivity, ("toolhead_cog", "toolhead", "nozzle_tip"), (), ms_key
    )

    x_beam_mass_g = float(getattr(assembly, "x_beam_mass_kg", 0.0) or 0.0) * 1000.0
    if x_beam_mass_g <= 0.0:
        x_beam_mass_g = (
            sum(
                max(m.mass_kg(nmap) - m.rail_mass_kg - m.backer_mass_kg - m.fill_mass_kg, 0.0)
                for m in gantry_members
                if m.start_id in nmap and m.end_id in nmap
            )
            * 1000.0
        )

    x_rail_mass_g = float(getattr(assembly, "x_rail_mass_kg", 0.0) or 0.0) * 1000.0
    x_backer_mass_g = float(getattr(assembly, "x_backer_mass_kg", 0.0) or 0.0) * 1000.0
    x_rail_backer_g = x_rail_mass_g + x_backer_mass_g
    if x_rail_backer_g <= 0.0:
        x_rail_backer_g = (
            sum(m.rail_mass_kg + m.backer_mass_kg for m in gantry_members) * 1000.0
        )

    y_carriages_g = float(getattr(assembly, "y_carriage_joints_mass_kg", 0.0) or 0.0) * 1000.0
    if y_carriages_g <= 0.0:
        y_carriages_g = float(spec.gantry.carriage_mass_g)

    member_sens = (getattr(sensitivity, "member_sensitivities", None) or {}) if sensitivity else {}
    x_gantry_mids = ("x_gantry_l", "x_gantry_r")
    x_gantry_slope = _extract_struct_mass_slope(sensitivity, (), x_gantry_mids, ms_key)

    raw_items: list[tuple[str, str, float, float, str, bool, float, str]] = []
    if arch == "cartesian_bedslinger":
        raw_items.append(
            (
                "hotend",
                "Hotend & Nozzle",
                hotend_mass_g,
                round(min(25.0, 0.35 * hotend_mass_g), 1),
                "X",
                limiting_axis == "X",
                hotend_slope,
                "Bare hotend, heatbreak, and heatsink assembly mass; translates on the X carriage and loads the nozzle cantilever.",
            )
        )
        raw_items.append(
            (
                "toolhead",
                "Toolhead Total",
                toolhead_mass_g,
                round(min(100.0, 0.30 * toolhead_mass_g), 1),
                "X",
                limiting_axis == "X",
                toolhead_slope,
                "Total X-moving toolhead, carriage block, extruder, and probe mass; accelerates along X only and is stationary during Y bed moves.",
            )
        )
        moving_bed_g = float(assembly.y_moving_mass_kg) * 1000.0
        if moving_bed_g <= 0.0:
            moving_bed_g = float(spec.bed.mass_g)
        bed_slope = _extract_struct_mass_slope(sensitivity, ("bed_surface",), (), ms_key)
        raw_items.append(
            (
                "moving_bed",
                "Moving Y-Bed Assembly",
                moving_bed_g,
                round(0.25 * moving_bed_g, 1),
                "Y",
                limiting_axis == "Y",
                bed_slope,
                "Total Y-moving heated bed plate, magnetic sheet, heater, and Y-carriage mass; carries full Y-axis inertial and belt-drive load.",
            )
        )
        if x_rail_mass_g > 0.0:
            bs_x_beam_g = x_beam_mass_g + x_rail_mass_g
        else:
            bs_x_beam_g = (
                sum(
                    max(m.mass_kg(nmap) - m.backer_mass_kg - m.fill_mass_kg, 0.0)
                    for m in gantry_members
                    if m.start_id in nmap and m.end_id in nmap
                )
                * 1000.0
            )
        raw_items.append(
            (
                "x_beam",
                "X-Beam & Rail",
                bs_x_beam_g,
                round(min(100.0, 0.35 * bs_x_beam_g), 1),
                "X",
                False,
                x_gantry_slope,
                "X-axis portal crossbeam and linear rail mass; stationary during X and Y print moves while contributing to X/Z portal structural modes.",
            )
        )
        total_struct_slope = bed_slope if limiting_axis == "Y" else toolhead_slope
    elif arch == "delta":
        arm_mids = [mid for mid in member_sens if mid.startswith("arm_")]
        delta_car_nodes = ("c_0", "c_1", "c_2")
        delta_car_slope = _extract_struct_mass_slope(sensitivity, delta_car_nodes, arm_mids, ms_key)
        delta_total_slope = _extract_struct_mass_slope(
            sensitivity,
            ("nozzle_tip", "toolhead_cog", "toolhead", "c_0", "c_1", "c_2"),
            arm_mids,
            ms_key,
        )
        y_gantry_total_g = float(assembly.y_moving_mass_kg) * 1000.0
        if y_gantry_total_g <= 0.0:
            y_gantry_total_g = toolhead_mass_g
        raw_items.extend(
            [
                (
                    "hotend",
                    "Hotend & Nozzle",
                    hotend_mass_g,
                    round(min(25.0, 0.35 * hotend_mass_g), 1),
                    "XY",
                    True,
                    hotend_slope,
                    "Bare hotend, heatbreak, and heatsink assembly mass; moves with the effector in X, Y, and Z at the nozzle cantilever tip.",
                ),
                (
                    "toolhead",
                    "Effector & Toolhead Total",
                    toolhead_mass_g,
                    round(min(100.0, 0.30 * toolhead_mass_g), 1),
                    "XY",
                    True,
                    toolhead_slope,
                    "Total moving effector, toolhead, probe, and bracket mass; accelerates in all XY directions across the parallel delta linkage.",
                ),
                (
                    "y_carriages",
                    "Arms & Carriages",
                    y_carriages_g,
                    round(min(80.0, 0.35 * y_carriages_g), 1),
                    "XY",
                    True,
                    delta_car_slope,
                    "Tower linear carriages and delta rod linkage mass coupled into 3-axis effector acceleration.",
                ),
                (
                    "y_gantry_total",
                    "Total Moving Effector + Arms",
                    y_gantry_total_g,
                    round(0.25 * y_gantry_total_g, 1),
                    "XY",
                    True,
                    delta_total_slope,
                    "Total equivalent moving effector and delta arm inertia reflected to the XY/Z parallel drive.",
                ),
            ]
        )
        total_struct_slope = delta_total_slope
    else:
        y_car_slope = _extract_struct_mass_slope(sensitivity, ("y_car_l", "y_car_r"), (), ms_key)
        y_gantry_total_g = float(assembly.y_moving_mass_kg) * 1000.0
        if y_gantry_total_g <= 0.0:
            y_gantry_total_g = toolhead_mass_g + x_beam_mass_g + x_rail_backer_g + y_carriages_g
        y_gantry_slope = _extract_struct_mass_slope(
            sensitivity,
            ("nozzle_tip", "toolhead_cog", "toolhead", "y_car_l", "y_car_r"),
            x_gantry_mids,
            ms_key,
        )
        raw_items.extend(
            [
                (
                    "hotend",
                    "Hotend & Nozzle",
                    hotend_mass_g,
                    round(min(25.0, 0.35 * hotend_mass_g), 1),
                    "XY",
                    True,
                    hotend_slope,
                    "Bare hotend, heatbreak, and heatsink assembly mass; moves on both X and Y axes and sits at the nozzle cantilever tip.",
                ),
                (
                    "toolhead",
                    "Toolhead Total",
                    toolhead_mass_g,
                    round(min(100.0, 0.30 * toolhead_mass_g), 1),
                    "XY",
                    True,
                    toolhead_slope,
                    "Total X-moving toolhead, carriage block, extruder, probe, and mount mass; accelerates on every X and Y print move.",
                ),
                (
                    "x_beam",
                    "X-Beam (Bare)",
                    x_beam_mass_g,
                    round(min(100.0, 0.40 * x_beam_mass_g), 1),
                    "Y",
                    limiting_axis == "Y",
                    x_gantry_slope,
                    "Bare X-gantry beam structural mass excluding linear rail and backer; accelerates on every Y move and governs X-gantry span inertia.",
                ),
                (
                    "x_rail_backer",
                    "X-Rail & Backer",
                    x_rail_backer_g,
                    round(min(100.0, 0.35 * x_rail_backer_g), 1),
                    "Y",
                    limiting_axis == "Y",
                    x_gantry_slope,
                    "X-axis linear guide rail and backer bar mass mounted along the X gantry; rides along on every Y acceleration.",
                ),
                (
                    "y_carriages",
                    "XY-Joints & Y-Carriages",
                    y_carriages_g,
                    round(min(80.0, 0.35 * y_carriages_g), 1),
                    "Y",
                    limiting_axis == "Y",
                    y_car_slope,
                    "Combined left/right Y-rail carriages and XY-joint bracket hardware; accelerates on Y moves and carries gantry belt tension.",
                ),
                (
                    "y_gantry_total",
                    "Total Moving Y-Gantry",
                    y_gantry_total_g,
                    round(0.25 * y_gantry_total_g, 1),
                    "Y",
                    limiting_axis == "Y",
                    y_gantry_slope,
                    "Combined Y-axis moving assembly (toolhead, X-beam, X-rail, backer, and XY-joints/carriages) accelerated by the Y drive path.",
                ),
            ]
        )
        total_struct_slope = y_gantry_slope if limiting_axis == "Y" else toolhead_slope

    delta_cut = min(10.0, 0.25 * m_lim_g) if m_lim_g > 1.0 else 0.0
    slope_scale = (100.0 / delta_cut) if delta_cut > 0.0 else 0.0

    items: list[dict[str, Any]] = []
    for item_id, label, mass_g, cut_g, affects_axis, moves_on_lim, struct_slope, note in raw_items:
        df_hz, da = _coupled_gain(cut_g, moves_on_lim, struct_slope)
        hz_100 = (
            _coupled_gain(delta_cut, moves_on_lim, struct_slope)[0] * slope_scale
            if delta_cut > 0.0
            else 0.0
        )
        items.append(
            {
                "id": item_id,
                "label": label,
                "current_mass_g": round(float(mass_g), 1),
                "example_cut_g": round(float(cut_g), 1),
                "hz_per_100g": round(float(hz_100), 2),
                "est_hz_gain": round(float(df_hz), 2),
                "est_accel_gain_mm_s2": round(float(da), 0),
                "affects_axis": affects_axis,
                "note": note,
            }
        )

    total_potential_cut_g = round(0.25 * m_lim_g, 1)
    tot_df_hz, tot_da = _coupled_gain(total_potential_cut_g, True, total_struct_slope)

    return {
        "limiting_axis": limiting_axis,
        "limiting_shaper_hz": round(float(f_eff), 2),
        "limiting_max_accel_mm_s2": round(float(a_max), 0),
        "limiting_moving_mass_g": round(float(m_lim_g), 1),
        "total_potential_cut_g": total_potential_cut_g,
        "total_potential_hz_gain": round(float(tot_df_hz), 2),
        "total_potential_accel_gain_mm_s2": round(float(tot_da), 0),
        "items": items,
    }


def evaluate_printer(
    spec: PrinterSpec,
    gcode_text: str | None = None,
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5),
    filament_id: str = "pla",
    panel_mesh_n: int = 3,
    bed_mesh_n: int = 8,
    include_advanced_analysis: bool = True,
    accel_override_mm_s2: float | None = None,
    kalico_fine_detail: bool = False,
    fine_detail_speed_mm_s: float = 300.0,
    part_fields: bool = True,
    minimum_cruise_ratio: float = 0.0,
    position_ref: str = "gantry",
) -> SimulationReport:
    """Run the full multiphysics simulation suite on a PrinterSpec.

    ``part_fields=False`` skips the per-part 3D flex/stress fields of the static solve and of each
    mode (the Studio heat maps), about a third of a fast-path evaluation: use it in sweeps,
    optimizers and benchmarks that only read scalar results.

    ``kalico_fine_detail`` runs Kalico's fine-detail path check on this machine for the
    usable-acceleration figures (tens of seconds) instead of interpolating Kalico's tables.
    """
    input_spec = spec
    thermal = simulate_hotend_thermal(spec, filament_id=filament_id)
    if spec.bed.target_temp_c != thermal.bed_target_temp_c:
        bed = spec.bed.model_copy(update={"target_temp_c": thermal.bed_target_temp_c})
        spec = spec.model_copy(update={"bed": bed})
    assembly = build_assembly(
        spec,
        toolhead_rel_pos=toolhead_rel_pos,
        panel_mesh_n=panel_mesh_n,
        position_ref=position_ref,
    )
    collision = check_frame_clearance(assembly)
    # Assemble K/M and element blocks once; static, modal, and sensitivity solves share them
    # (plus the K_ff factorization and eigenpairs) instead of rebuilding identical matrices.
    fe_system = shared_global_system(assembly)
    static_fea = solve_static_fea(
        assembly, accel_mm_s2=accel_override_mm_s2, system=fe_system, part_fields=part_fields
    )
    modal_fea = solve_modal_fea(
        assembly,
        include_adxl_diagnostic=include_advanced_analysis,
        system=fe_system,
        part_fields=part_fields,
    )
    kinematics = analyze_kinematics(assembly)
    pressure_advance = simulate_pressure_advance(spec, filament_id=filament_id, thermal=thermal)
    thermal_structural = compute_thermal_structural_report(assembly)

    workspace_frf: WorkspaceFRFMap | None = None
    time_domain_metrology: TimeDomainMetrologyResult | None = None
    rcsa: RCSAResult | None = None
    sensitivity: SensitivityReport | None = None
    bed_plate_fea: BedPlateFEAResult | None = None
    kalico_usable_accel: dict[str, Any] | None = None
    axis_modes_by_position: dict[str, Any] | None = None
    if include_advanced_analysis:
        drive_cfg = DriveControlConfig(
            drive_type=spec.kinematics.drive_type,
            servo_vel_bw_hz=spec.kinematics.servo_vel_bw_hz,
            servo_pos_bw_hz=spec.kinematics.servo_pos_bw_hz,
            servo_vel_integrator=spec.kinematics.servo_vel_integrator,
            notch_filter_hz=spec.kinematics.notch_filter_hz,
            notch_depth_db=spec.kinematics.notch_depth_db,
            notch_q=spec.kinematics.notch_q,
            awd_sync_mode=spec.kinematics.awd_sync_mode,
            awd_equalizer_bw_hz=spec.kinematics.awd_equalizer_bw_hz,
            pin_rotor_ff=spec.kinematics.pin_rotor_ff,
            toolhead_imu_active_damping=spec.kinematics.toolhead_imu_active_damping,
            mode_space_torque_ff=spec.kinematics.mode_space_torque_ff,
        )
        time_domain_metrology = simulate_time_domain_metrology(
            assembly, modal_fea, drive_cfg=drive_cfg
        )
        rcsa = analyze_toolhead_rcsa(assembly, modal_fea)
        sensitivity = compute_structural_sensitivities(
            assembly, static_fea, modal_fea, system=fe_system
        )
        bed_plate_fea = solve_bed_plate_fem(spec, mesh_n=max(4, int(bed_mesh_n)))
        # The workspace map, the position scan and the usable-acceleration figures visit the same
        # grid points and belt states: share the drive-stiffness details between them, then free them.
        with drive_details_memo(assembly):
            workspace_frf = compute_workspace_frf_map(
                assembly, modal_fea, grid_n=5, drive_cfg=drive_cfg
            )
            axis_modes_by_position = scan_axis_modes_by_position(
                assembly, modal_fea, workspace_frf, panel_mesh_n=panel_mesh_n
            )
            kalico_usable_accel = compute_kalico_usable_accel(
                spec,
                modal_fea,
                workspace_frf,
                assembly=assembly,
                position_modes=axis_modes_by_position,
            )
        if kalico_fine_detail and kalico_usable_accel:
            from printsim.fea.kalico_fine_detail import run_fine_detail_paths

            run_fine_detail_paths(kalico_usable_accel, speed_mm_s=fine_detail_speed_mm_s)

    motion_limits = _compute_motion_limits(
        spec, modal_fea, kinematics, thermal, kalico_usable_accel=kalico_usable_accel
    )
    bom = generate_bom(assembly)
    bom_total_cost_usd = bom.total_cost_usd
    bom_total_mass_kg = float(bom.total_mass_kg)

    is_default_benchmark = gcode_text is None
    if gcode_text is None:
        bx, by, _ = spec.kinematics.build_volume_mm
        cube_size = min(40.0, bx * 0.25, by * 0.25)
        bench_layer_h = 0.25
        bench_line_w = 0.42
        flow_v_bench = (float(thermal.max_volumetric_flow_mm3_s) * 0.98) / (
            bench_line_w * bench_layer_h
        )
        achievable_v = max(
            20.0,
            min(float(spec.kinematics.max_velocity_mm_s), float(kinematics.motor_max_velocity_mm_s)),
        )
        bench_accel = max(
            500.0,
            min(
                float(spec.kinematics.max_accel_mm_s2),
                float(motion_limits["achievable_max_accel_mm_s2"]),
            ),
        )
        bench_infill_v = max(15.0, min(320.0, achievable_v * 0.85, flow_v_bench))
        bench_print_v = max(15.0, min(220.0, achievable_v * 0.65, flow_v_bench * 0.85))
        gcode_text = f"M204 S{bench_accel:.0f}\n" + generate_benchmark_gcode(
            build_center_xy=(bx * 0.5, by * 0.5),
            size_mm=cube_size,
            height_mm=15.0,
            layer_height_mm=bench_layer_h,
            print_speed_mm_s=bench_print_v,
            infill_speed_mm_s=bench_infill_v,
            travel_speed_mm_s=achievable_v,
        )

    vprint = simulate_gcode(
        gcode_text,
        assembly,
        modal_fea,
        kinematics,
        thermal,
        motion_limits=motion_limits,
        minimum_cruise_ratio=minimum_cruise_ratio,
    )
    scores, diagnostics = _compute_scores_and_diagnostics(
        spec,
        assembly,
        collision,
        static_fea,
        modal_fea,
        kinematics,
        thermal,
        vprint,
        thermal_structural=thermal_structural,
        workspace_frf=workspace_frf,
        rcsa=rcsa,
        bed_plate_fea=bed_plate_fea,
        motion_limits=motion_limits,
        bom_total_cost_usd=bom_total_cost_usd,
        accel_override_mm_s2=accel_override_mm_s2,
        is_default_benchmark=is_default_benchmark,
    )
    diagnostics.extend(_kalico_usable_accel_diagnostics(spec, kalico_usable_accel))
    # Solver fallbacks used to be silent. A singular or indefinite stiffness matrix means part of
    # the model is a mechanism or floats free, and every number below is then unreliable.
    numerical_health = [
        text
        for key, text in (
            ("stiffness_regularized", "the static solve needed Tikhonov regularization"),
            ("stiffness_not_positive_definite", "the modal solve fell back to an indefinite eigen-solve"),
            ("negative_eigenvalues_clamped", "negative eigenvalues were clamped to 0 Hz"),
        )
        if fe_system.peek(key)
    ]
    if numerical_health:
        diagnostics.insert(
            0,
            "Numerical health: the stiffness matrix is singular or indefinite ("
            + "; ".join(numerical_health)
            + "). Part of the structure is unconstrained or floating, so stiffness, deflection and "
            "frequency results are unreliable. Run `printsim check <spec.yaml>` to locate it.",
        )

    from printsim.fea.diagnostics_sim import build_shaketune_diagnostics

    shaketune_diagnostics = build_shaketune_diagnostics(assembly, modal_fea, rcsa=rcsa)
    for sym in shaketune_diagnostics.get("symptom_summary") or ():
        if sym not in diagnostics:
            diagnostics.append(sym)

    weight_shaper_gains = compute_weight_shaper_gains(assembly, modal_fea, sensitivity)
    effective_model_params = build_effective_model_params(spec)
    model_confidence = build_model_confidence_audit(spec)

    from printsim.fea.toolhead_accessories_fea import solve_toolhead_accessories_fea

    toolhead_accessories_fea = solve_toolhead_accessories_fea(assembly, static_fea, modal_fea)

    from printsim.fea.print_recommender import recommend_print_settings

    # Pass lightweight structural/modal summary views instead of serializing full 1.5 MB part fields.
    print_settings_recommendations = recommend_print_settings(
        spec,
        {
            "static_fea": {
                "toolhead_parts": static_fea.toolhead_parts,
                "toolhead_flex_breakdown": static_fea.toolhead_flex_breakdown,
                "max_von_mises_mpa": round(static_fea.max_von_mises_mpa, 3),
            },
            "modal_fea": {
                "fundamental_freq_hz": round(modal_fea.fundamental_freq_hz, 2),
                "shaper_x": (
                    {"effective_freq_hz": round(modal_fea.shaper_x.effective_freq_hz, 2)}
                    if modal_fea.shaper_x is not None
                    else None
                ),
                "shaper_y": (
                    {"effective_freq_hz": round(modal_fea.shaper_y.effective_freq_hz, 2)}
                    if modal_fea.shaper_y is not None
                    else None
                ),
                "modes": [],
            },
            "sensitivity": (
                {"part_group_sensitivities": sensitivity.part_group_sensitivities}
                if sensitivity is not None
                else {}
            ),
            "kinematics": {},
        },
        assembly=assembly,
    )

    return SimulationReport(
        spec=input_spec,
        assembly=assembly,
        collision=collision,
        static_fea=static_fea,
        modal_fea=modal_fea,
        kinematics=kinematics,
        thermal=thermal,
        virtual_print=vprint,
        scores=scores,
        thermal_structural=thermal_structural,
        diagnostics=diagnostics,
        workspace_frf=workspace_frf,
        time_domain_metrology=time_domain_metrology,
        rcsa=rcsa,
        sensitivity=sensitivity,
        bed_plate_fea=bed_plate_fea,
        weight_shaper_gains=weight_shaper_gains,
        motion_limits=motion_limits,
        bom_total_cost_usd=bom_total_cost_usd,
        bom_total_mass_kg=bom_total_mass_kg,
        bom_known_subtotal_usd=bom.known_subtotal_usd,
        bom_unpriced_items=bom.unpriced_items,
        effective_model_params=effective_model_params,
        model_confidence=model_confidence,
        pressure_advance=pressure_advance,
        kalico_usable_accel=kalico_usable_accel,
        axis_modes_by_position=axis_modes_by_position,
        shaketune_diagnostics=shaketune_diagnostics,
        print_settings_recommendations=print_settings_recommendations,
        toolhead_accessories_fea=toolhead_accessories_fea,
    )


def _extract_verify_summary(report: SimulationReport, solve_time_ms: float) -> dict:
    bp = report.bed_plate_fea
    ml = report.motion_limits or {}
    shaper_acc = float(ml.get("shaper_max_accel_mm_s2", report.modal_fea.recommended_max_accel_mm_s2))
    motor_acc = float(ml.get("motor_max_accel_mm_s2", report.kinematics.motor_max_accel_mm_s2))
    belt_acc = float(ml.get("belt_max_accel_mm_s2", report.kinematics.belt_max_accel_mm_s2))
    achievable_acc = float(ml.get("achievable_max_accel_mm_s2", min(shaper_acc, motor_acc, belt_acc)))
    return {
        "fundamental_freq_hz": round(float(report.modal_fea.fundamental_freq_hz), 2),
        "recommended_max_accel_mm_s2": round(float(report.modal_fea.recommended_max_accel_mm_s2), 0),
        "shaper_max_accel_mm_s2": round(shaper_acc, 0),
        "motor_max_accel_mm_s2": round(motor_acc, 0),
        "belt_max_accel_mm_s2": round(belt_acc, 0),
        "achievable_max_accel_mm_s2": round(achievable_acc, 0),
        "accel_limiting_factor": str(ml.get("accel_limiting_factor", "shaper")),
        "is_stalled": bool(ml.get("is_stalled", achievable_acc <= 0.0)),
        "combined_max_deflection_um": round(float(report.static_fea.combined_max_deflection_um), 2),
        "panel_drum_freq_hz": round(float(report.modal_fea.panel_drum_freq_hz), 2),
        "panel_max_von_mises_mpa": round(float(report.static_fea.panel_max_von_mises_mpa), 3),
        "num_shell_elements": len(report.assembly.shell_elements),
        "bed_flatness_error_um": round(float(bp.total_flatness_error_um), 2) if bp else 0.0,
        "bed_first_mode_hz": round(float(bp.plate_first_mode_hz), 2) if bp else 0.0,
        "solve_time_ms": round(float(solve_time_ms), 1),
    }


def verify_printer_deep(
    spec: PrinterSpec,
    gcode_text: str | None = None,
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5),
    filament_id: str = "pla",
    deep_mesh_n: int = 8,
    deep_bed_mesh_n: int = 16,
    progress_cb: Callable[[int, int, str], None] | None = None,
    position_ref: str = "gantry",
) -> dict:
    """Compare balanced interactive 3x3/8x8 FEA vs maximum-accuracy 8x8/16x16 verification."""
    fast_n = 3
    fast_bed_n = 8
    deep_n = max(4, int(deep_mesh_n))
    deep_bed_n = max(8, int(deep_bed_mesh_n))

    if progress_cb is not None:
        progress_cb(0, 2, f"Solving baseline {fast_n}x{fast_n}/{fast_bed_n}x{fast_bed_n} mesh")

    t0 = time.perf_counter()
    fast_report = evaluate_printer(
        spec,
        gcode_text=gcode_text,
        toolhead_rel_pos=toolhead_rel_pos,
        filament_id=filament_id,
        panel_mesh_n=fast_n,
        bed_mesh_n=fast_bed_n,
        position_ref=position_ref,
    )
    fast_ms = (time.perf_counter() - t0) * 1000.0

    if progress_cb is not None:
        progress_cb(1, 2, f"Solving fine {deep_n}x{deep_n}/{deep_bed_n}x{deep_bed_n} mesh")

    t1 = time.perf_counter()
    deep_report = evaluate_printer(
        spec,
        gcode_text=gcode_text,
        toolhead_rel_pos=toolhead_rel_pos,
        filament_id=filament_id,
        panel_mesh_n=deep_n,
        bed_mesh_n=deep_bed_n,
        position_ref=position_ref,
    )
    deep_ms = (time.perf_counter() - t1) * 1000.0

    if progress_cb is not None:
        progress_cb(2, 2, "Deep verification complete")

    fast_summary = _extract_verify_summary(fast_report, fast_ms)
    deep_summary = _extract_verify_summary(deep_report, deep_ms)

    f_fast = fast_summary["fundamental_freq_hz"]
    f_deep = deep_summary["fundamental_freq_hz"]
    d_fast = fast_summary["combined_max_deflection_um"]
    d_deep = deep_summary["combined_max_deflection_um"]
    a_fast = fast_summary["recommended_max_accel_mm_s2"]
    a_deep = deep_summary["recommended_max_accel_mm_s2"]

    freq_diff_pct = round(abs(f_deep - f_fast) / max(f_deep, 1e-6) * 100.0, 2)
    deflection_diff_pct = round(abs(d_deep - d_fast) / max(d_deep, 1e-6) * 100.0, 2)
    accel_diff_pct = round(abs(a_deep - a_fast) / max(a_deep, 1e-6) * 100.0, 2)
    converged = bool(freq_diff_pct <= 15.0 and deflection_diff_pct <= 15.0)

    return {
        "fast_mesh_n": fast_n,
        "deep_mesh_n": deep_n,
        "fast_bed_mesh_n": fast_bed_n,
        "deep_bed_mesh_n": deep_bed_n,
        "fast_summary": fast_summary,
        "deep_summary": deep_summary,
        "convergence": {
            "freq_diff_pct": freq_diff_pct,
            "deflection_diff_pct": deflection_diff_pct,
            "accel_diff_pct": accel_diff_pct,
            "converged": converged,
        },
        "deep_simulation": deep_report.to_dict(include_toolpath_segments=False),
    }

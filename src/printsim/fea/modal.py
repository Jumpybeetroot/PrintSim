"""3D Modal Finite Element Analysis (K phi = omega^2 M phi) & Input Shaper Tuning."""

from __future__ import annotations

import math
from typing import Any
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from printsim.fea.beam3d import (
    GlobalSystem,
    register_shared_global_system,
    shared_global_system,
    beam_rotation_matrix,
    beam_shear_coefficients,
    local_beam_mass,
    local_beam_stiffness,
    node_rotational_inertia_xyz,
    superelement_element_matrices,
    transformation_12x12,
)
from printsim.fea.belt_nonlinear import (
    KLIPPER_DEFAULT_ACCEL_PER_HZ_MM_S2,
    NonlinearBeltDriveSpec,
    routed_shaker_branches,
    solve_nonlinear_belt_shaker_response,
)
from printsim.fea.components import (
    belt_flexural_rigidity_nm2,
    belt_operating_pretension_n,
    belt_tangent_ea_fn,
    belt_thermal_tension_delta_n,
    operating_belt,
)
from printsim.fea.kalico_features import (
    IMU_ACTIVE_DAMPING_DELTA_ZETA,
    LPV_RESIDUAL_SPREAD_FRACTION,
    PIN_ROTOR_MOTOR_STIFFNESS_MULT,
)
from printsim.fea.klipper_shaper import (
    DEFAULT_SHAPER_DAMPING_RATIO,
    EI_SHAPER_VIB_TOL,
    INVERSE_MODEL_FREQ_SPREAD,
    INVERSE_MODEL_SHAPER_NAMES,
    MAX_FREQ_HZ,
    UNRESOLVED_UPPER_MODE_HEIGHT,
    AxisShaperGraph,
    calibrate_axis_shapers,
    compute_step_response,
    estimate_psd_damping_ratio,
    estimate_shaper,
    freq_spread_shifts,
    get_shaper_pulses,
    resolved_peak_fraction,
    synthesize_axis_psd,
)
from printsim.fea.modal_damping import (
    LOSS_FACTOR_TABLE,
    DampingBreakdown,
    axis_guideway_friction_n,
    axis_viscous_drag_n_s_per_m,
    belt_damping_breakdown,
    bracket_assembly_damping_ratio,
    bracket_damping_ratio,
    classify_elements,
    coulomb_friction_damping_ratio,
    coulomb_half_power_damping_ratio,
    is_assumed,
    is_calibrated,
    material_component,
    strain_energy_damping,
    structural_damping_by_load,
    viscous_drag_damping_ratio,
)
from printsim.fea.shell_mitc4 import fastener_spring_matrices, mitc4_shell_matrices
from printsim.fea.solver import classify_part_group
from printsim.geometry.builder import AssemblyModel
from printsim.kinematics.solvers import (
    compute_bracket_stiffness_n_per_m,
    compute_drive_stiffness_details_n_per_m,
    compute_drive_stiffness_n_per_m,
)
from printsim.schema import (
    GANTRY_BRACKET_CATALOG,
    PrinterSpec,
    get_material,
    resolve_belt,
    resolve_frame_feet,
)

_G_ACC = 9.80665  # standard gravity (m/s^2)

_BOTTLENECK_LABELS: dict[str, str] = {
    "frame": "Frame & Gantry Structure",
    "belt": "Belt Stretch",
    "motor": "Motor Magnetic Stiffness",
    "bracket": "Gantry Bracket Flex",
}

_BOTTLENECK_TIPS: dict[str, str] = {
    "frame": "Main limit: outer frame racking, rail-beam bending, and toolhead-mount structural stiffness along the load path.",
    "belt": "Main limit: belt tensile axial stiffness and free-span drive-path compliance.",
    "motor": "Main limit: stepper electromagnetic stiffness (holding torque headroom and winding L/R back-EMF margin) relative to moving inertia.",
    "bracket": "Main limit: XY-joint / motor-mount bracket compliance and cantilevered pulley shaft bending.",
}

_LIMITING_KIND_LABELS: dict[str, str] = {
    "structural": "Frame & Gantry Structure",
    "belt": "Belt Stretch",
    "motor": "Stepper Motor Magnetic Stiffness",
    "bracket": "Gantry Bracket Flex",
}


@dataclass
class ModeShape:
    mode_number: int
    frequency_hz: float
    dominant_axis: str
    toolhead_participation_xyz: list[float]
    nodal_vectors: dict[str, list[float]]  # normalized 3D displacement per node for animation
    nodal_rotations: dict[str, list[float]] = field(default_factory=dict)
    excited_axis: str = "XY"
    mode_label: str = ""
    what_is_shaking: str = ""
    how_to_fix: str = ""
    severity: str = "moderate"
    subsystem_share_pct: dict[str, float] = field(
        default_factory=lambda: {"toolhead": 0.0, "gantry": 0.0, "frame": 0.0, "bed": 0.0}
    )
    nozzle_whip_ratio: float = 1.0
    toolhead_flop_pct: float = 0.0
    relative_nozzle_bed_amp: float = 0.0
    print_impact_score: float = 0.0
    print_impact_level: str = "low"
    dominant_problem_area: str = "frame"
    top_causes: list[dict] = field(default_factory=list)
    limiting_axis_share_pct: float = 0.0
    x_axis_share_pct: float = 0.0
    y_axis_share_pct: float = 0.0
    is_limiting_axis_mode: bool = False
    is_primary_limiting_mode: bool = False
    toolhead_part_flex: list[dict] = field(default_factory=list)
    toolhead_mode_fields: dict[str, dict] = field(default_factory=dict)
    mode_part_fields: dict[str, dict[str, Any]] = field(default_factory=dict)
    span_modes: list[dict] = field(default_factory=list)
    # Accelerance residue (1/kg) under the unit X / Y inertial load at the toolhead (carriage ADXL
    # row) and at the nozzle; see `axis_mode_amplitudes`. Not serialized.
    accelerance_toolhead_xy: tuple[float, float] = (0.0, 0.0)
    accelerance_nozzle_xy: tuple[float, float] = (0.0, 0.0)
    # Signed share of the nozzle's motion that goes through this mode under a base acceleration of
    # the toolhead in X / Y: c_k = phi_k(nozzle - bed) * phi_k^T M r / m_gen, the two-mode share of
    # Kalico's G1 * ((1 - c) + c * G2) (`kalico_second_mode`). Not serialized.
    nozzle_participation_xy: tuple[float, float] = (0.0, 0.0)
    # Per-mode modal strain energy (MSE) damping ratio from `fea/modal_damping.py` (0.0 when unset).
    damping_ratio: float = 0.0


@dataclass
class InputShaperRecommendation:
    axis: str
    effective_freq_hz: float
    structural_freq_hz: float
    belt_freq_hz: float
    motor_freq_hz: float
    drive_freq_hz: float
    recommended_shaper: str  # ZV, MZV, EI
    max_accel_mm_s2: float
    estimated_ringing_ratio: float  # residual vibration amplitude ratio at current max_accel
    bracket_freq_hz: float = 0.0
    compliance_share_pct: dict[str, float] = field(default_factory=dict)
    primary_bottleneck: str = "frame"
    # Moving mass and damping ratio of the axis mode (the drive model's), and the drive's own upper
    # (rotor-belt antiphase) mode as (frequency Hz, peak toolhead acceleration relative to the axis
    # mode's). Used by `axis_mode_amplitudes`; not serialized.
    moving_mass_kg: float = 0.0
    damping_ratio: float = 0.0
    drive_second_mode: tuple[float, float] | None = None
    locked_rotor_stiffness_n_m: float = 0.0
    damping_breakdown: dict[str, Any] = field(default_factory=dict)
    # Internal handoff for time-domain plants which apply rail friction as a force.
    damping_ratio_without_rail_friction: float | None = None


@dataclass
class ModalResult:
    fundamental_freq_hz: float
    modes: list[ModeShape] = field(default_factory=list)
    shaper_x: InputShaperRecommendation | None = None
    shaper_y: InputShaperRecommendation | None = None
    shaper_graph_x: AxisShaperGraph | None = None
    shaper_graph_y: AxisShaperGraph | None = None
    recommended_max_accel_mm_s2: float = 0.0
    # Resonance holding the largest share of the toolhead's tilt compliance (pitch about X or roll
    # about Y, whichever is lower); see `_toolhead_tilt_frequency_hz`.
    nozzle_pitch_twist_freq_hz: float = 0.0
    # Lowest resonance with more than half its energy in the enclosure panels (0.0 = none scanned);
    # see `_panel_drum_frequency_hz`.
    panel_drum_freq_hz: float = 0.0
    frame_damping_ratio: float = 0.042
    accel_bottleneck: dict | None = None
    worst_print_mode_number: int = 1
    limiting_modal_summary: dict | None = None
    adxl_vs_nozzle_diagnostic: dict | None = None
    # Every scanned eigenfrequency in ascending order, before any mode is classified or dropped from
    # `modes`. `fundamental_freq_hz` is the first mode that survives the reporting filters (panel
    # drums, pure vertical bounce, mount modes), so it can jump when a mode crosses a filter
    # threshold; this list cannot. Not serialised (`to_dict`): it exists for `engine/invariants.py`.
    raw_eigen_freqs_hz: tuple[float, ...] = ()
    mounting_dynamics: dict | None = None
    belt_dynamics: dict | None = None
    belt_span_modes: dict | None = None
    # Damping ratio of the structural modes in the shaper PSD (structure only, no feet increment).
    structural_psd_damping_ratio: float = 0.0
    # Axis-specific structural MSE damping ratios (X and Y inertial loads, structure only).
    structural_damping_x_ratio: float = 0.0
    structural_damping_y_ratio: float = 0.0
    # Per-axis drive-mode damping breakdown with uncertainty bounds and provenance shares.
    damping_breakdown: dict[str, Any] = field(default_factory=dict)
    # Per axis ("x" / "y"): the other modes the toolhead sees when that axis rings, each with its
    # peak acceleration at the toolhead relative to the axis mode's (`axis_mode_amplitudes`).
    axis_mode_amplitudes: dict[str, list[dict[str, Any]]] | None = None

    def to_dict(self) -> dict:
        out = {
            "axis_mode_amplitudes": self.axis_mode_amplitudes,
            "fundamental_freq_hz": round(self.fundamental_freq_hz, 2),
            "nozzle_pitch_twist_freq_hz": round(self.nozzle_pitch_twist_freq_hz, 2),
            "panel_drum_freq_hz": round(self.panel_drum_freq_hz, 2),
            "frame_damping_ratio": round(self.frame_damping_ratio, 4),
            "recommended_max_accel_mm_s2": round(self.recommended_max_accel_mm_s2, 0),
            "accel_bottleneck": self.accel_bottleneck,
            "worst_print_mode_number": self.worst_print_mode_number,
            "limiting_modal_summary": self.limiting_modal_summary,
            "adxl_vs_nozzle_diagnostic": self.adxl_vs_nozzle_diagnostic,
            "mounting_dynamics": self.mounting_dynamics,
            "belt_dynamics": self.belt_dynamics,
            "belt_span_modes": self.belt_span_modes,
            "shaper_x": _shaper_dict(self.shaper_x) if self.shaper_x else None,
            "shaper_y": _shaper_dict(self.shaper_y) if self.shaper_y else None,
            "shaper_graphs": {
                "x": self.shaper_graph_x.to_dict() if self.shaper_graph_x else None,
                "y": self.shaper_graph_y.to_dict() if self.shaper_graph_y else None,
            },
            "modes": [
                {
                    "mode_number": m.mode_number,
                    "frequency_hz": round(m.frequency_hz, 2),
                    "damping_ratio": round(m.damping_ratio, 5),
                    "dominant_axis": m.dominant_axis,
                    "excited_axis": m.excited_axis,
                    "toolhead_participation_xyz": [round(v, 3) for v in m.toolhead_participation_xyz],
                    "nodal_vectors": m.nodal_vectors,
                    "nodal_rotations": m.nodal_rotations,
                    "mode_label": m.mode_label,
                    "what_is_shaking": m.what_is_shaking,
                    "how_to_fix": m.how_to_fix,
                    "severity": m.severity,
                    "subsystem_share_pct": m.subsystem_share_pct,
                    "nozzle_whip_ratio": m.nozzle_whip_ratio,
                    "toolhead_flop_pct": m.toolhead_flop_pct,
                    "relative_nozzle_bed_amp": m.relative_nozzle_bed_amp,
                    "print_impact_score": m.print_impact_score,
                    "print_impact_level": m.print_impact_level,
                    "dominant_problem_area": m.dominant_problem_area,
                    "top_causes": m.top_causes,
                    "limiting_axis_share_pct": m.limiting_axis_share_pct,
                    "x_axis_share_pct": m.x_axis_share_pct,
                    "y_axis_share_pct": m.y_axis_share_pct,
                    "is_limiting_axis_mode": m.is_limiting_axis_mode,
                    "is_primary_limiting_mode": m.is_primary_limiting_mode,
                    "toolhead_part_flex": m.toolhead_part_flex,
                    "toolhead_mode_fields": m.toolhead_mode_fields,
                    "mode_part_fields": m.mode_part_fields,
                    "span_modes": m.span_modes,
                }
                for m in self.modes
            ],
        }
        if self.damping_breakdown:
            out["damping_breakdown"] = self.damping_breakdown
        return out


def _shaper_dict(s: InputShaperRecommendation) -> dict:
    return {
        "axis": s.axis,
        "axis_model": {
            "version": 1,
            "mass_basis": "axis_moving_mass",
            "moving_mass_kg": s.moving_mass_kg,
            "damping_ratio": s.damping_ratio,
            "motor_compliance_included": False,
            "locked_rotor_stiffness_n_m": s.locked_rotor_stiffness_n_m,
            "locked_rotor_frequency_hz": (
                math.sqrt(s.locked_rotor_stiffness_n_m / s.moving_mass_kg) / math.tau
                if s.moving_mass_kg > 0.0 else None
            ),
            "current_basis": "rated_and_run_rms_torque_constant_peak",
            "foc_peak_ceiling_a": 3.5,
        },
        "effective_freq_hz": round(s.effective_freq_hz, 2),
        "structural_freq_hz": round(s.structural_freq_hz, 2),
        "belt_freq_hz": round(s.belt_freq_hz, 2),
        "motor_freq_hz": round(s.motor_freq_hz, 2),
        "bracket_freq_hz": round(s.bracket_freq_hz, 2),
        "drive_freq_hz": round(s.drive_freq_hz, 2),
        "recommended_shaper": s.recommended_shaper,
        "max_accel_mm_s2": round(s.max_accel_mm_s2, 0),
        "estimated_ringing_ratio": round(s.estimated_ringing_ratio, 3),
        "primary_bottleneck": s.primary_bottleneck,
        "compliance_share_pct": s.compliance_share_pct,
    }


def inverse_model_freq_spread(assembly: AssemblyModel | None, shaper_name: str | None = None) -> float:
    """+/- belt-frequency spread an inverse-model smoother has to absorb on this machine.

    `INVERSE_MODEL_FREQ_SPREAD` (the belt-frequency spread across the bed, +/-5%, Kalico's calibrator
    default), reduced to `belt_freq_map_residual_spread_pct` for `SMOOTH_FLATNESS` when Kalico's
    built `[belt_frequency_map]` (`belt_freq_map`) is enabled, or to `LPV_RESIDUAL_SPREAD_FRACTION`
    of the default spread when unbuilt LPV bed-map scheduling is enabled.
    """
    return (
        INVERSE_MODEL_FREQ_SPREAD
        if assembly is None
        else inverse_model_freq_spread_for_spec(assembly.spec, shaper_name=shaper_name)
    )


def inverse_model_freq_spread_for_spec(spec: PrinterSpec, shaper_name: str | None = None) -> float:
    """`inverse_model_freq_spread` from a spec alone.

    `belt_freq_map` (built in Kalico) scales single-zero `SMOOTH_FLATNESS`'s stretch term across
    the bed, so `SMOOTH_FLATNESS` (and generic spec queries) see the map's residual spread (capped
    at the unmapped bed spread). Fixed-kernel `SMOOTH_FLATNESS_ZVD` and `SMOOTH_FLATNESS_EI`
    cannot follow `[belt_frequency_map]` and only shrink under unbuilt `lpv_workspace_scheduling`.
    """
    spread = INVERSE_MODEL_FREQ_SPREAD
    kin = spec.kinematics
    shaper_id = (shaper_name if shaper_name is not None else kin.input_shaper).strip().upper()
    if kin.belt_freq_map and shaper_id not in ("SMOOTH_FLATNESS_ZVD", "SMOOTH_FLATNESS_EI"):
        spread = min(spread, float(kin.belt_freq_map_residual_spread_pct) / 100.0)
    if kin.lpv_workspace_scheduling:
        spread = min(spread, INVERSE_MODEL_FREQ_SPREAD * LPV_RESIDUAL_SPREAD_FRACTION)
    return spread


def inverse_model_robustness_derate(
    shaper_name: str,
    shaper_freq_hz: float,
    resonance_hz: float,
    freq_spread: float,
    damping_ratio: float = DEFAULT_SHAPER_DAMPING_RATIO,
) -> tuple[float, float]:
    """Return `(derate, worst_residual)` for an inverse-model smoother over a belt-frequency spread.

    `worst_residual` is the kernel's residual vibration ratio at the worst point of
    `resonance_hz * (1 +/- freq_spread)`. Ringing left after a move scales with residual times
    acceleration, so the acceleration at which that worst case rings no more than a kernel meeting
    Klipper's 5% tolerance (`EI_SHAPER_VIB_TOL`) is `tolerance / worst_residual` of the smoothing-
    limited one. The double-zero and split-zero kernels stay under 5% over +/-5% (and over +/-12.3%)
    and are not derated; the single-zero kernel reaches about 6% over +/-5% and loses about a fifth
    (over +/-12.3% it reaches about 15% and loses about two thirds, and Kalico's calibrator rejects
    it). The derate was `max(0.60, ...)` on a narrower spread until 2026-11-30.
    """
    pulses = get_shaper_pulses(shaper_name, float(shaper_freq_hz), damping_ratio=damping_ratio)
    test_freqs = [float(resonance_hz) * (1.0 + shift) for shift in freq_spread_shifts(freq_spread)]
    worst = float(np.max(estimate_shaper(pulses, test_freqs, test_damping_ratio=damping_ratio)))
    if worst <= EI_SHAPER_VIB_TOL:
        return 1.0, worst
    return EI_SHAPER_VIB_TOL / worst, worst


def _show_active_damping_on_graph(
    graph: AxisShaperGraph,
    axis: str,
    f_eff: float,
    secondary_modes: list[tuple[float, float] | tuple[float, float, float]],
    zeta_fit: float,
    zeta_eff: float,
    zeta_secondary: float,
    shaper_damping: float,
) -> None:
    """Redraw a fitted shaper graph with active damping on; the recommendation is left as fitted.

    The peak is scaled by `(zeta_fit / zeta_eff)^2` (resonant amplitude goes as `1 / zeta`), so it
    reads against the same 0-100 scale as the loop-off sweep.
    """
    fit = graph.fit_inputs or {}
    end_hz = fit.get("shaketune_test_max_freq_hz")
    inputs = dict(
        axis=axis, primary_freq_hz=f_eff, secondary_modes=secondary_modes,
        damping_primary=zeta_eff, damping_secondary=zeta_secondary,
        upper_mode_height=float(fit.get("upper_mode_height", UNRESOLVED_UPPER_MODE_HEIGHT)),
        sensor_local_modes=fit.get("sensor_local_modes") or (), noise_floor_delta=fit.get("noise_floor_delta", 0.0),
    )
    attenuation = graph.shaped_psd / np.maximum(graph.raw_psd, 1e-12)
    bins, psd = synthesize_axis_psd(**inputs, freqs_hz=graph.freqs_hz, shaketune_test_max_freq_hz=end_hz)
    graph.raw_psd = psd * (zeta_fit / zeta_eff) ** 2
    graph.shaped_psd = graph.raw_psd * attenuation
    if end_hz is None:
        f_p = max(float(f_eff), 5.0)
        fine = np.arange(max(2.0, f_p * 0.5), min(MAX_FREQ_HZ, max(f_p * 1.6, f_p + 12.0)) + 0.05, 0.15)
        bins, psd = synthesize_axis_psd(**inputs, freqs_hz=fine)
    graph.damping_ratio = estimate_psd_damping_ratio(bins, psd)
    if graph.step_response is not None:
        graph.step_response = compute_step_response(
            freq_hz=graph.peak_freq_hz,
            damping_ratio=graph.damping_ratio,
            shaper_name=graph.recommended_shaper,
            shaper_freq_hz=graph.recommended_freq_hz,
            shaper_damping_ratio=shaper_damping,
            shaper_ei_defs=graph.shaper_ei_defs,
        )


def _foc_motor_stiffness_multiplier(assembly: AssemblyModel, axis: str = "X") -> float:
    """Closed-loop FOC motor-loop stiffness multiplier from pin_rotor_ff and AWD sync."""
    spec = assembly.spec
    kin = spec.kinematics
    if spec.uses_linear_motor(axis) or kin.drive_type not in ("foc_servo", "closed_loop_stepper"):
        return 1.0
    mult = PIN_ROTOR_MOTOR_STIFFNESS_MULT if kin.pin_rotor_ff else 1.0
    if spec.architecture == "corexy" and spec.gantry.drive_mode == "awd":
        if kin.awd_sync_mode == "position_equalizer":
            mult *= 1.12
        elif kin.awd_sync_mode == "torque_mirror":
            mult *= 1.06
    return mult


def _awd_sync_damping_delta(assembly: AssemblyModel) -> float:
    """Belt damping delta from closed-loop/FOC AWD sync mode."""
    spec = assembly.spec
    kin = spec.kinematics
    if kin.drive_type not in ("foc_servo", "closed_loop_stepper"):
        return 0.0
    if spec.architecture != "corexy" or spec.gantry.drive_mode != "awd":
        return 0.0
    if kin.awd_sync_mode == "position_equalizer":
        excess_bw = max(0.0, float(kin.awd_equalizer_bw_hz) - 5.0)
        return max(0.004, 0.015 - 0.0012 * excess_bw)
    if kin.awd_sync_mode == "torque_mirror":
        return 0.008
    return 0.0


def _reflected_rotor_mass_kg(assembly: AssemblyModel, axis: str = "X") -> float:
    """Reflected stepper rotor inertia J_rot / r_p^2 projected onto one Cartesian axis (kg)."""
    spec = assembly.spec
    use_y = axis.upper() == "Y" and spec.architecture in ("box_cartesian", "cartesian_bedslinger")
    if spec.uses_linear_motor(axis):
        return 0.0  # The builder already includes the translating mover.
    from printsim.fea.capstan import effective_drive_radius_m, effective_motor_inertia_kg_m2

    stepper_axis = spec.kinematics.effective_y_stepper if use_y else spec.kinematics.effective_x_stepper
    r_p = max(float(effective_drive_radius_m(spec, axis)), 1e-6)
    j_mot = effective_motor_inertia_kg_m2(spec, stepper_axis, axis)
    m_rot_1 = max(float(j_mot), 0.0) / (r_p**2)
    if spec.architecture == "corexy":
        return (4.0 if spec.gantry.drive_mode == "awd" else 2.0) * m_rot_1
    if spec.architecture == "box_cartesian":
        if axis.upper() == "X":
            return (2.0 if spec.gantry.drive_mode == "awd" else 1.0) * m_rot_1
        return (4.0 if spec.gantry.drive_mode == "awd" else 2.0) * m_rot_1
    if spec.architecture == "delta":
        from printsim.kinematics.solvers import _delta_center_j_norm

        return _delta_center_j_norm(spec) * m_rot_1
    return m_rot_1


def _solve_coupled_drive_2dof(
    k_belt_n_m: float,
    k_motor_raw_n_m: float,
    k_bracket_n_m: float,
    m_car_eff_kg: float,
    m_rot_kg: float,
) -> dict[str, float]:
    """Exact closed-form 2-DOF eigenproblem for `ground --k_motor--> [m_rot] --(k_belt||series k_bkt)--> [m_car]`.

    Replaces the 1-DOF Rayleigh rigid-body approximation (which underestimates drive frequency
    by up to 11.5% on light AWD carriages where m_rot > m_car) with exact eigenvalues (w1, w2)
    and exact mode-1 modal strain-energy compliance shares for belt, motor, and bracket.
    """
    kb = max(float(k_belt_n_m), 1.0)
    km = max(float(k_motor_raw_n_m), 1.0)
    kbkt = max(float(k_bracket_n_m), 1.0)
    mc = max(float(m_car_eff_kg), 0.02)
    mr = max(float(m_rot_kg), 0.0)
    k_bb = 1.0 / (1.0 / kb + 1.0 / kbkt)

    if mr <= 1e-12:
        c_drv = 1.0 / kb + 1.0 / km + 1.0 / kbkt
        w1_sq = 1.0 / (mc * c_drv)
        return {
            "w1_sq": w1_sq,
            "w2_sq": 1e18,
            "c_drive_n_inv": c_drv,
            "k_drive_eff_n_m": 1.0 / c_drv,
            "u_belt_frac": (1.0 / kb) / c_drv,
            "u_motor_frac": (1.0 / km) / c_drv,
            "u_bracket_frac": (1.0 / kbkt) / c_drv,
            "mode2_car_part": 0.0,
            "mode2_accel_share": 0.0,
        }

    # det([[km + k_bb - w^2*mr, -k_bb], [-k_bb, k_bb - w^2*mc]]) = 0
    # => w^4 - b_q * w^2 + c_q = 0
    b_q = (km + k_bb) / mr + k_bb / mc
    c_q = (km * k_bb) / (mr * mc)
    disc = math.sqrt(max(b_q * b_q - 4.0 * c_q, 0.0))
    w1_sq = max(0.5 * (b_q - disc), 1e-6)
    w2_sq = max(0.5 * (b_q + disc), w1_sq + 1.0)

    c_drv = 1.0 / (mc * w1_sq)
    # Mode-1 eigenvector normalized to carriage amplitude = 1: phi_1 = [alpha_1, 1]^T
    alpha_1 = k_bb / max(km + k_bb - w1_sq * mr, 1e-9)
    alpha_1 = max(0.0, min(1.0, alpha_1))
    u_mot = 0.5 * km * (alpha_1**2)
    u_bb = 0.5 * k_bb * ((1.0 - alpha_1) ** 2)
    u_belt = u_bb * (k_bb / kb)
    u_bkt = u_bb * (k_bb / kbkt)
    u_tot = max(u_mot + u_belt + u_bkt, 1e-18)

    # Mode-2 relative carriage acceleration-receptance weight vs mode-1 (for upper rotor-belt PSD bump)
    # Force applied at carriage -> modal residue ratio R2/R1 = (m_gen_1 * w1^2) / (m_gen_2 * w2^2) * ...
    # With phi_k = [alpha_k, 1]^T, m_gen_k = mr * alpha_k^2 + mc:
    alpha_2 = k_bb / min(km + k_bb - w2_sq * mr, -1e-9)
    m_gen_1 = mr * (alpha_1**2) + mc
    m_gen_2 = mr * (alpha_2**2) + mc
    # Static receptance residue ratio = (1 / (m_gen_2 * w2^2)) / (1 / (m_gen_1 * w1^2))
    res_ratio = (m_gen_1 * w1_sq) / max(m_gen_2 * w2_sq, 1e-12)
    mode2_part = math.sqrt(max(0.0, min(1.0, res_ratio)))
    # Peak carriage acceleration of mode 2 relative to mode 1 at equal damping: the accelerance
    # residues phi_c^2 / m_gen (carriage amplitude 1 in both) are 1 / m_gen_2 against 1 / m_gen_1.
    mode2_accel_share = m_gen_1 / max(m_gen_2, 1e-12)

    return {
        "w1_sq": w1_sq,
        "w2_sq": w2_sq,
        "c_drive_n_inv": c_drv,
        "k_drive_eff_n_m": 1.0 / c_drv,
        "u_belt_frac": u_belt / u_tot,
        "u_motor_frac": u_mot / u_tot,
        "u_bracket_frac": u_bkt / u_tot,
        "mode2_car_part": mode2_part,
        "mode2_accel_share": mode2_accel_share,
    }


_RIGID_DRIVE_K_N_M = 1e11


def _get_isolation(assembly: AssemblyModel | None) -> Any | None:
    if assembly is None:
        return None
    return getattr(getattr(assembly, "spec", None), "subsystem_isolation", None)


def _shaker_drive_details(assembly: AssemblyModel, axis: str) -> dict[str, object]:
    """Use the supplied pure-axis command speed when the resonance waveform is known."""
    spec = assembly.spec
    velocity = spec.kinematics.shaper_axis_rms_velocity_mm_s
    if velocity is None and spec.kinematics.shaper_pulse_only and spec.kinematics.shaper_accel_per_hz_mm_s2 is not None:
        # The acceleration magnitude A*f acts for 1/(4*f) from zero to peak
        # speed, so the triangular velocity has peak A/4 and RMS A/(4 sqrt(3)).
        velocity = spec.kinematics.shaper_accel_per_hz_mm_s2 / (4.0 * math.sqrt(3))
    if velocity is None or spec.uses_linear_motor(axis):
        return compute_drive_stiffness_details_n_per_m(assembly, axis, servo_impedance_at_belt_mode=True)
    from printsim.fea.capstan import effective_drive_radius_m

    rpm = 60.0 * velocity * 1e-3 / (2.0 * math.pi * effective_drive_radius_m(spec, axis))
    if spec.architecture != "delta":
        return compute_drive_stiffness_details_n_per_m(assembly, axis, motor_rpm=rpm, servo_impedance_at_belt_mode=True)

    # Tower velocities differ on a Delta. The axis energy is the sum of the
    # tower energies, each weighted by squared leverage at its own speed.
    from printsim.kinematics.solvers import _delta_jacobian

    jac = _delta_jacobian(spec, 0.0, 0.0)[:, 0 if axis.upper() == "X" else 1]
    weights = jac**2 / np.dot(jac, jac)
    tower_details = [
        compute_drive_stiffness_details_n_per_m(
            assembly, axis, motor_rpm=abs(j) * rpm, servo_impedance_at_belt_mode=True
        )
        for j in jac
    ]
    details = dict(tower_details[0])
    k_motor = sum(w * float(d["k_motor_axis_n_m"]) for w, d in zip(weights, tower_details))
    details["k_motor_axis_n_m"] = k_motor
    details["k_drive_n_m"] = 1.0 / (
        1.0 / float(details["k_belt_subsystem_n_m"]) + 1.0 / float(details["k_bracket_n_m"]) + 1.0 / max(k_motor, 1e-9)
    )
    details["motor_rpm"] = None
    details["tower_motor_rpm"] = tuple(abs(j) * rpm for j in jac)
    return details


def _drive_axis_stiffness_n_per_m(
    assembly: AssemblyModel, axis: str
) -> tuple[float, float, float, float, float]:
    """Return ``(k_belt, k_motor_eff, k_bracket, k_drive, m_moving_eff_kg)`` in strict SI.

    Uses the exact 2-DOF `[m_rot, m_car + m_belt_eff]` coupled drive eigenproblem rather than
    the 1-DOF Rayleigh approximation, and includes Rayleigh moving-belt inertia `(1/3)*mu*L`.
    """
    iso = _get_isolation(assembly)
    rigid_belts = bool(getattr(iso, "rigid_belts", False))
    rigid_motors = bool(getattr(iso, "rigid_motors", False))
    rigid_gantry = bool(getattr(iso, "rigid_gantry", False))

    details = _shaker_drive_details(assembly, axis)
    k_belt = _RIGID_DRIVE_K_N_M if rigid_belts else float(details["k_belt_subsystem_n_m"])
    if rigid_motors:
        k_motor_raw = _RIGID_DRIVE_K_N_M
    else:
        k_motor_raw = float(details["k_motor_axis_n_m"])
        k_mult = _foc_motor_stiffness_multiplier(assembly, axis)
        if k_mult != 1.0:
            k_motor_raw = k_motor_raw * k_mult
    k_bracket = _RIGID_DRIVE_K_N_M if rigid_gantry else float(details["k_bracket_n_m"])
    mass_base = max(assembly.x_moving_mass_kg if axis == "X" else assembly.y_moving_mass_kg, 0.05)
    m_belt_eff = 0.0 if rigid_belts else float(details.get("belt_moving_mass_kg", 0.0))
    mass = mass_base + m_belt_eff
    m_rot = 0.0 if rigid_motors else _reflected_rotor_mass_kg(assembly, axis=axis)
    sol = _solve_coupled_drive_2dof(k_belt, k_motor_raw, k_bracket, mass, m_rot)
    # Expose rigid-belt rotor-adjusted motor stiffness for standalone motor_freq_hz readout
    k_motor_eff = k_motor_raw * (mass / max(mass + m_rot, 1e-6))
    return k_belt, k_motor_eff, k_bracket, float(sol["k_drive_eff_n_m"]), mass


def _drive_axis_resonances_hz(assembly: AssemblyModel, axis: str) -> tuple[float, float, float, float]:
    """Compute (belt_freq_hz, motor_freq_hz, bracket_freq_hz, drive_freq_hz) for X or Y."""
    k_belt, k_motor_axis, k_bracket, k_drive, mass = _drive_axis_stiffness_n_per_m(assembly, axis)
    c = 1.0 / (2.0 * math.pi)
    return (
        c * math.sqrt(k_belt / mass),
        c * math.sqrt(k_motor_axis / mass),
        c * math.sqrt(k_bracket / mass),
        c * math.sqrt(k_drive / mass),
    )


def _belt_axis_resonance_hz(assembly: AssemblyModel, axis: str) -> float:
    """Compute belt-driven axial spring-mass natural frequency f = (1/2pi) * sqrt(k_belt / m)."""
    return _drive_axis_resonances_hz(assembly, axis)[0]


def _compute_compliance_shares(
    c_struct_m_per_n: float,
    k_belt_n_m: float,
    k_motor_n_m: float,
    k_bracket_n_m: float,
    c_drive_override: float | None = None,
    drive_energy_fracs: tuple[float, float, float] | None = None,
) -> tuple[dict[str, float], str]:
    """Exact modal strain-energy compliance shares summing to 100.0% (B-01 + exact 2-DOF)."""
    c_frame = max(c_struct_m_per_n, 0.0)
    if c_drive_override is not None and drive_energy_fracs is not None:
        c_drv = max(float(c_drive_override), 1e-18)
        fb, fm, fbkt = drive_energy_fracs
        c_belt = c_drv * max(fb, 0.0)
        c_motor = c_drv * max(fm, 0.0)
        c_bracket = c_drv * max(fbkt, 0.0)
    else:
        c_belt = 1.0 / max(k_belt_n_m, 1.0)
        c_motor = 1.0 / max(k_motor_n_m, 1.0)
        c_bracket = 1.0 / max(k_bracket_n_m, 1.0)
    c_tot = max(c_frame + c_belt + c_motor + c_bracket, 1e-18)
    raw = {
        "frame": 100.0 * c_frame / c_tot,
        "belt": 100.0 * c_belt / c_tot,
        "motor": 100.0 * c_motor / c_tot,
        "bracket": 100.0 * c_bracket / c_tot,
    }
    primary = max(raw, key=lambda k: raw[k])
    rounded = {k: round(v, 1) for k, v in raw.items()}
    # Keep rounded percentages summing to exactly 100.0% by absorbing 0.1% rounding residue on primary
    diff = round(100.0 - sum(rounded.values()), 1)
    rounded[primary] = round(rounded[primary] + diff, 1)
    return rounded, primary


def _drive_structure_damping_breakdown(
    assembly: AssemblyModel,
    axis: str,
    details: dict[str, Any],
    *,
    system: GlobalSystem | None = None,
    lu_solver: Any = None,
    freq_hz: float | None = None,
) -> DampingBreakdown:
    """MSE damping breakdown of the drive's structural/bracket compliance term (`k_bracket_n_m`).

    On CoreXY builds whose `k_bracket_n_m` comes from the FE belt-path solve
    (`corexy_belt_path_stiffness_n_m`), evaluates exact strain-energy damping on the
    self-equilibrated belt-path static deflection `u_bp` (combining frame extrusions, corner
    joints, panel fasteners, linear guides, gantry beam, inserts, and CAD bracket superelements).
    For lumped or hybrid (`fe_belt_path+material_bracket`) paths, blends by exact series compliance
    share with :func:`bracket_assembly_damping_ratio`.
    """
    spec = assembly.spec
    t_ch = float(spec.frame.chamber_temp_c)
    bkt_mat = get_material(spec.gantry.bracket_material)
    mat_key = material_component(bkt_mat)
    f_joint = (
        0.0
        if bkt_mat.is_printed_polymer
        else min(0.25, 0.10 + max(0.0, 1.0 - float(bkt_mat.bolted_joint_stiffness_factor)))
    )
    z_mat = bracket_assembly_damping_ratio(bkt_mat, t_ch, joint_compliance_share=f_joint)
    lf_mat = LOSS_FACTOR_TABLE.get(mat_key)
    d_lo_mat = (
        0.5 * (1.0 - f_joint) * max(0.0, lf_mat.eta - lf_mat.eta_low)
        if (lf_mat is not None and lf_mat.eta_low is not None)
        else 0.0
    )
    d_hi_mat = (
        0.5 * (1.0 - f_joint) * max(0.0, lf_mat.eta_high - lf_mat.eta)
        if (lf_mat is not None and lf_mat.eta_high is not None)
        else 0.0
    )
    cal_mat = (1.0 - f_joint) * (1.0 if is_calibrated(mat_key) else 0.0) + f_joint * (
        1.0 if is_calibrated("bolted_joint") else 0.0
    )
    ass_mat = (1.0 - f_joint) * (1.0 if is_assumed(mat_key) else 0.0) + f_joint * (
        1.0 if is_assumed("bolted_joint") else 0.0
    )
    bd_mat = DampingBreakdown(
        loss_factor=2.0 * z_mat,
        damping_ratio=z_mat,
        energy_share={mat_key: 1.0 - f_joint, **({"bolted_joint": f_joint} if f_joint > 0.0 else {})},
        assumed_share=ass_mat,
        calibrated_share=cal_mat,
        damping_ratio_low=max(0.0, z_mat - d_lo_mat),
        damping_ratio_high=z_mat + d_hi_mat,
    )

    k_detail = details.get("k_structure_detail")
    src = str(details.get("k_structure_source", "material_bracket"))
    if (
        system is None
        or not isinstance(k_detail, dict)
        or not k_detail.get("branch_tension_per_n")
        or src == "material_bracket"
    ):
        return bd_mat

    f_key = None if not freq_hz else round(float(freq_hz), 1)
    cache_key = ("modal_damping", "belt_path", axis.upper(), f_key)

    def _compute_fe_bd() -> DampingBreakdown:
        from printsim.fea.drive_frame_path import (
            assembly_belt_graph,
            corexy_belt_path_load_vector,
        )

        fe_graph = system.cached(("belt_path", "graph"), lambda: assembly_belt_graph(assembly))
        f_bp = corexy_belt_path_load_vector(assembly, system, fe_graph, k_detail["branch_tension_per_n"])
        free = system.free_dofs
        rhs = np.asarray(f_bp, dtype=float)[free]
        solver = lu_solver
        if solver is None:
            try:
                solver = system.reduced_stiffness_lu()
            except RuntimeError:
                solver = None
        if solver is not None:
            u_bp = solver.solve(rhs)
        else:
            u_bp = np.linalg.lstsq(system.reduced_stiffness(), rhs, rcond=None)[0]
        classes = classify_elements(assembly, system, freq_hz=freq_hz)
        return strain_energy_damping(system, classes, (u_bp,), exclude=("isolator",))

    try:
        bd_fe = system.cached(cache_key, _compute_fe_bd)
    except (KeyError, ValueError, RuntimeError, np.linalg.LinAlgError):
        return bd_mat

    if bd_fe.total_energy_j <= 0.0:
        return bd_mat

    k_fe = float(k_detail.get("k_fe_belt_path_n_m", 0.0))
    k_mat = float(k_detail.get("k_material_bracket_n_m", 0.0))
    if k_fe > 0.0 and k_mat > 0.0:
        c_fe = 1.0 / k_fe
        c_mat = 1.0 / k_mat
        c_tot = c_fe + c_mat
        w_fe = c_fe / c_tot
        w_mat = c_mat / c_tot
        z_mix = w_fe * bd_fe.damping_ratio + w_mat * bd_mat.damping_ratio
        z_lo = w_fe * bd_fe.damping_ratio_low + w_mat * bd_mat.damping_ratio_low
        z_hi = w_fe * bd_fe.damping_ratio_high + w_mat * bd_mat.damping_ratio_high
        return DampingBreakdown(
            loss_factor=2.0 * z_mix,
            damping_ratio=z_mix,
            assumed_share=w_fe * bd_fe.assumed_share + w_mat * bd_mat.assumed_share,
            calibrated_share=w_fe * bd_fe.calibrated_share + w_mat * bd_mat.calibrated_share,
            damping_ratio_low=z_lo,
            damping_ratio_high=z_hi,
        )
    return bd_fe


_RIGID_MATERIAL_TOKENS: tuple[str, ...] = (
    "aluminum",
    "slm",
    "steel",
    "titanium",
    "magnesium",
    "carbon",
    "billet",
)


def _is_rigid_structural_material(material_id: str | None) -> bool:
    s = str(material_id or "").lower()
    return any(tok in s for tok in _RIGID_MATERIAL_TOKENS)


def unresolved_upper_mode_height(assembly: AssemblyModel | None) -> float:
    """Hardware-derived unresolved upper-band (~1.4x) sub-assembly ringing height.

    Combines independent sub-assembly chatter sources not individually discretized in the macro
    beam/shell FE mesh in quadrature, capped at ``UNRESOLVED_UPPER_MODE_HEIGHT`` (0.15):
      1. Multi-piece / compliant toolhead shroud, seam, and fan-duct sub-modes (vanishes for
         single-piece metal/CF CNC/SLM monoblocks with high internal stiffness >= 1500 N/mm).
      2. Sliding-rail / docked Z-probe chatter (``printed_tap``, ``cnc_tap``, ``klicky_inductive``;
         zero for rigidly bolted static eddy / inductive probes).
      3. Printed polymer gantry brackets & single-shear cantilevered idler shafts (zero for
         metal/CF double-shear gantry blocks).
      4. Flying-gantry Z-belt suspension (``belted_quad_z`` on CoreXY: 4 long vertical Z-belts
         and corner joints; zero for fixed bolted gantries).
      5. Asymmetric single-sided 2WD belt loops / passive return spans on CoreXY and bedslingers
         (zero for symmetric AWD CoreXY, crossed-gantry, box-Cartesian, and delta).

    Each subsystem term respects ``spec.subsystem_isolation`` (``rigid_toolhead`` / ``rigid_gantry``
    / ``rigid_frame``). When all unmodeled sources are absent (e.g. an SLM/CNC metal monoblock
    toolhead + static eddy probe + metal double-shear fixed AWD gantry), returns ``0.0`` so only
    FE-resolved structural, drive, and sensor modes appear on the shaper graph.
    """
    if assembly is None:
        return UNRESOLVED_UPPER_MODE_HEIGHT
    spec = assembly.spec
    iso = spec.subsystem_isolation
    if iso.rigid_toolhead and iso.rigid_gantry and iso.rigid_frame:
        return 0.0

    th = spec.toolhead
    gn = spec.gantry
    bed = spec.bed

    if iso.rigid_toolhead:
        h_th = 0.0
        h_probe = 0.0
    else:
        bc = str(th.body_construction or "multi_piece_clamshell").lower()
        mat_th = th.body_material or th.mount_material
        is_metal_th = _is_rigid_structural_material(mat_th)
        k_th = float(th.internal_stiffness_n_per_mm or 350.0)
        if bc == "cnc_monoblock" and is_metal_th and k_th >= 1500.0:
            h_th = 0.0
        elif bc == "cnc_monoblock":
            h_th = max(0.0, 0.05 * (1500.0 - k_th) / 700.0) if k_th < 1500.0 else 0.0
        elif bc in ("plate_sandwich_cf", "extruder_as_chassis"):
            h_th = max(0.0, min(0.06, 0.05 * (1000.0 / max(k_th, 400.0)) ** 0.7))
        elif bc == "compact_cage":
            h_th = max(0.015, min(0.11, 0.11 * (550.0 / max(k_th, 300.0)) ** 0.9))
            if is_metal_th:
                h_th *= 0.6
        else:
            # multi_piece_clamshell / cantilever_bowden
            h_th = 0.13

        probe = str(th.z_probe_type or "static_eddy").lower()
        if probe == "printed_tap":
            h_probe = 0.12
        elif probe == "cnc_tap":
            h_probe = 0.08
        elif probe == "klicky_inductive":
            h_probe = 0.04
        else:
            h_probe = 0.0

    if iso.rigid_gantry:
        h_bkt = 0.0
        h_fly = 0.0
        h_drv = 0.0
    else:
        is_metal_bkt = _is_rigid_structural_material(gn.bracket_material)
        ds = bool(gn.double_shear_pulleys)
        if is_metal_bkt and ds:
            h_bkt = 0.0
        elif is_metal_bkt:
            h_bkt = 0.045
        elif ds:
            h_bkt = 0.055
        else:
            h_bkt = 0.09

        is_flying = str(bed.z_drive or "").lower() == "belted_quad_z" and spec.architecture == "corexy"
        h_fly = 0.135 if is_flying else 0.0

        is_asym_drive = (
            spec.architecture == "corexy" and str(gn.drive_mode or "2wd").lower() != "awd"
        ) or spec.architecture == "cartesian_bedslinger"
        h_drv = 0.135 if is_asym_drive else 0.0

    h_tot = math.hypot(h_th, h_probe, h_bkt, h_fly, h_drv)
    return float(min(UNRESOLVED_UPPER_MODE_HEIGHT, h_tot))


def _recommend_shaper(
    axis: str,
    structural_hz: float,
    belt_hz: float,
    motor_hz: float,
    bracket_hz: float,
    drive_hz: float,
    c_struct_m_per_n: float,
    m_moving_kg: float,
    k_belt_n_m: float,
    k_motor_n_m: float,
    k_bracket_n_m: float,
    k_drive_n_m: float,
    configured_accel: float,
    shaper_choice: str,
    scv_mm_s: float = 5.0,
    scanned_modes: list[tuple[float, float] | tuple[float, float, float]] | None = None,
    psd_damping_ratio: float | None = None,
    assembly: AssemblyModel | None = None,
    fast_diagnostic: bool = False,
    sensor_local_modes: list[tuple[float, float, float]] | None = None,
    noise_floor_delta: float = 0.0,
    system: GlobalSystem | None = None,
    lu_solver: Any = None,
    struct_breakdown: DampingBreakdown | None = None,
    mount_modes: list[dict] | None = None,
    mount_mass_ratio: float = 0.0,
    m_raw_moving_kg: float | None = None,
    feet_override_damping_delta: float = 0.0,
    include_mount_adxl: bool = False,
    pitch_3d_modes: list[tuple[float, float, float]] | None = None,
) -> tuple[InputShaperRecommendation, AxisShaperGraph]:
    # Exact 2-DOF drive coupling + first-principles nonlinear belt shaker dynamics + strain-energy damping
    c_struct = max(c_struct_m_per_n, 0.0)
    k_belt_eff = max(float(k_belt_n_m), 1.0)
    k_bracket_eff = max(float(k_bracket_n_m), 1.0)
    m_eff = max(float(m_moving_kg), 0.05)
    m_raw = m_eff if m_raw_moving_kg is None else max(float(m_raw_moving_kg), 0.05)
    nl_zeta_delta = 0.0
    delta_zeta_mount = 0.0
    mount_energy_share = 0.0
    extra_belt_modes: list[tuple[float, float]] = []
    drive_second_mode: tuple[float, float] | None = None
    delta_zeta_umbilical = 0.0
    delta_zeta_grub = 0.0
    grub_severity = 0.0
    iso = _get_isolation(assembly)
    rigid_belts = bool(getattr(iso, "rigid_belts", False))
    rigid_motors = bool(getattr(iso, "rigid_motors", False))
    rigid_gantry = bool(getattr(iso, "rigid_gantry", False))
    rigid_toolhead = bool(getattr(iso, "rigid_toolhead", False))

    linear_motor = assembly is not None and assembly.spec.uses_linear_motor(axis)
    if assembly is not None:
        if not rigid_toolhead:
            whip_k = float(assembly.spec.toolhead.effective_umbilical_whip_stiffness_n_per_m)
            if whip_k > 0.0 and not rigid_belts:
                k_belt_eff += whip_k
            whip_z_raw = float(assembly.spec.toolhead.effective_umbilical_whip_damping_ratio)
            if whip_z_raw > 0.0:
                # Viscous/hysteretic cable whip damping ratio scales inversely with moving axis mass
                delta_zeta_umbilical = whip_z_raw * min(1.0, 0.45 / max(m_eff, 0.15))
        if not rigid_belts and not linear_motor:
            grub_severity = float(getattr(assembly.spec.issues, "loose_pulley_grub_screw", 0.0))
            if grub_severity > 0.0:
                k_belt_eff *= 1.0 / (1.0 + 0.45 * grub_severity)
                delta_zeta_grub = 0.045 * grub_severity

    zeta_frame = 0.055 if psd_damping_ratio is None else float(psd_damping_ratio)
    is_foc = (
        assembly is not None
        and assembly.spec.kinematics.drive_type in ("foc_servo", "closed_loop_stepper")
    )

    if assembly is not None:
        spec = assembly.spec
        belt = operating_belt(spec, axis=axis)
        t_ch = float(spec.frame.chamber_temp_c)
        belt_cfg = resolve_belt(spec, axis)
        ea_override_n = float(belt_cfg["stiffness_ea_n"])
        belt_mu_kg_m = max(float(belt_cfg["linear_mass_kg_m"]), 1e-4)

        details = _shaker_drive_details(assembly, axis)
        if rigid_motors:
            k_motor_raw = _RIGID_DRIVE_K_N_M
            m_rot = 0.0
        else:
            k_motor_raw = float(details["k_motor_axis_n_m"]) * _foc_motor_stiffness_multiplier(assembly, axis)
            m_rot = _reflected_rotor_mass_kg(assembly, axis=axis)
        if rigid_belts:
            k_belt_eff = _RIGID_DRIVE_K_N_M
        if rigid_gantry:
            k_bracket_eff = _RIGID_DRIVE_K_N_M
        sol = _solve_coupled_drive_2dof(k_belt_eff, k_motor_raw, k_bracket_eff, m_eff, m_rot)
        c_drv = float(sol["c_drive_n_inv"])

        # First-principles coupled longitudinal-transverse nonlinear shaker dynamics
        # (unilateral tension-only branches with Costello tangent EA(T) + Beikmann-Perkins-Ulsoy
        # 1:1 sag/runout & 2:1 parametric Mathieu-Duffing transverse whip).
        if spec.architecture == "corexy":
            n_loops = 2.0
        elif spec.architecture == "delta":
            from printsim.kinematics.solvers import _delta_center_j_norm

            n_loops = max(float(_delta_center_j_norm(spec)), 1.0)
        else:
            n_loops = 1.0
        slack_share = float(details.get("slack_load_share", 0.5))
        t0 = max(float(belt.pretension_n), 0.25)
        l_free = max(float(details.get("longest_free_span_m", 0.35)), 0.10)
        ei_belt = belt_flexural_rigidity_nm2(belt, chamber_temp_c=t_ch)
        # Belt material damping from the parts: strain-energy shares of cord stretch, tooth/elastomer
        # mesh shear and idler shafts, each with its cited loss factor (fea/modal_damping.py). Low
        # tension slackening and transverse whip come from NonlinearBeltDriveSpec (nl_zeta_delta).
        # Linear coupled drive-mode frequency (structure + 2-DOF drive in series): the frequency at
        # which a frequency-proportional (Kelvin-Voigt) cord loss factor is evaluated.
        f_drive_lin_hz = 1.0 / (
            2.0 * math.pi * math.sqrt(max(m_eff * (c_struct + float(sol["c_drive_n_inv"])), 1e-15))
        )
        belt_bd = (
            DampingBreakdown(0.0, 0.0)
            if rigid_belts or linear_motor
            else belt_damping_breakdown(
                belt, details, chamber_temp_c=t_ch, freq_hz=f_drive_lin_hz
            )
        )
        zeta_belt_mat = belt_bd.damping_ratio
        zeta_belt_lin = zeta_belt_mat
        # ASSUMED (no source): stepper/servo electromagnetic damping of the drive mode.
        zeta_motor_lin = 0.080 if is_foc or linear_motor else 0.050
        bkt_bd = (
            DampingBreakdown(0.0, 0.0)
            if rigid_gantry
            else _drive_structure_damping_breakdown(
                assembly,
                axis,
                details,
                system=system,
                lu_solver=lu_solver,
                freq_hz=f_drive_lin_hz,
            )
        )
        zeta_bracket = bkt_bd.damping_ratio
        # Rail-carriage Coulomb friction (THK seal resistance + HIWIN mu, fea/modal_damping.py) plus
        # amplitude-independent lubricated guideway & belt-loop idler-bearing viscous grease drag
        # (Imai & Noguchi 2021; SKF miniature bearing model) as equivalent drive-mode damping.
        f_rail_n = 0.0 if rigid_gantry else axis_guideway_friction_n(assembly, axis)[0]
        c_visc_axis = axis_viscous_drag_n_s_per_m(
            assembly, axis, rigid_gantry=rigid_gantry, rigid_belts=rigid_belts
        )[0]
        zeta_viscous_drag = viscous_drag_damping_ratio(c_visc_axis, m_eff, f_drive_lin_hz)
        shares_lin, _ = _compute_compliance_shares(
            c_struct,
            k_belt_eff,
            k_motor_n_m,
            k_bracket_eff,
            c_drive_override=float(sol["c_drive_n_inv"]),
            drive_energy_fracs=(
                float(sol["u_belt_frac"]),
                float(sol["u_motor_frac"]),
                float(sol["u_bracket_frac"]),
            ),
        )
        zeta_other_lin = (
            (shares_lin["frame"] / 100.0) * zeta_frame
            + (shares_lin["belt"] / 100.0) * zeta_belt_lin
            + (shares_lin["motor"] / 100.0) * zeta_motor_lin
            + (shares_lin["bracket"] / 100.0) * zeta_bracket
        )
        mount_damp_pre = compute_mount_coupled_damping(
            mount_modes or [],
            axis,
            f_drive_lin_hz,
            m_raw,
            zeta_other_lin,
            mass_ratio_total=mount_mass_ratio,
        )
        dz_mount_pre = float(mount_damp_pre["delta_zeta"]) + float(feet_override_damping_delta)
        # Dissipation at the carriage changes the resonant stroke, and therefore the
        # equivalent Coulomb loss. Include the hose/umbilical and pulley slip in both
        # the friction balance and the nonlinear shaker, just as in the final PSD.
        zeta_direct = zeta_viscous_drag + delta_zeta_umbilical + delta_zeta_grub
        zeta_other_lin_eff = max(1e-4, zeta_other_lin + dz_mount_pre + zeta_direct)
        pulse_accel = spec.kinematics.shaper_accel_per_hz_mm_s2
        nominal_accel = KLIPPER_DEFAULT_ACCEL_PER_HZ_MM_S2
        eff_pulse_accel = nominal_accel if pulse_accel is None else pulse_accel
        # Separate exact peak-amplitude resonant stroke equivalence (for NonlinearBeltDriveSpec.zeta_car)
        # from exact Den Hartog harmonic-balance -3 dB half-power spectral width (for PSD damping zeta_lin):
        # Coulomb dissipation grows as 1/X off-resonance, pinching the skirts below the peak-amplitude ratio.
        zeta_friction_stroke = coulomb_friction_damping_ratio(
            f_rail_n, m_eff, f_drive_lin_hz, zeta_other_lin_eff,
            accel_per_hz_mm_s2=eff_pulse_accel,
        )
        zeta_friction = coulomb_half_power_damping_ratio(
            f_rail_n, m_eff, f_drive_lin_hz, zeta_other_lin_eff,
            accel_per_hz_mm_s2=eff_pulse_accel,
        )
        c_b_lin = 1.0 / max(k_belt_eff, 1.0)
        c_bkt_lin = 1.0 / max(k_bracket_eff, 1.0)
        c_bb_lin = c_b_lin + c_bkt_lin + c_struct
        zeta_series_eff = (
            c_b_lin * zeta_belt_lin + c_bkt_lin * zeta_bracket + c_struct * zeta_frame
        ) / max(c_bb_lin, 1e-18)

        nl_res = None
        if not rigid_belts and not linear_motor:
            _belt_ea_fn = belt_tangent_ea_fn(belt, ea_override_n, t_ch)
            branches, span_index = None, 0
            gravity_fraction = 0.0 if spec.architecture == "delta" else 1.0
            if details.get("belt_graph_3d") and math.isclose(k_belt_eff, details["k_belt_subsystem_n_m"]):
                branches, span_index, l_free, gravity_fraction = routed_shaker_branches(
                    details, axis, t0, _belt_ea_fn, ei_belt
                )

            # Keep modal.py on small-signal tangent k_motor_raw (motor_elec_rad_length_m=0.0):
            # real hybrid steppers show reluctance/detent stiffness above ideal sin(N_r*theta)
            # (Jolliffe +38% at 0.45 deg; CloakedWayne 1.0-2.8 A 1/f^2 linear in 1/I to <0.6%),
            # so applying ideal sine softening on top of N_r*T_hold double-penalizes low-current
            # sweeps; opt-in sinusoidal rotor studies remain available on NonlinearBeltDriveSpec.
            nl_drive = NonlinearBeltDriveSpec(
                m_car_eff_kg=m_eff,
                # With a recorded command, match the first Fourier coefficient of
                # Klipper's square acceleration to the solver's sinusoidal drive.
                accel_per_hz_mm_s2=nominal_accel if pulse_accel is None else (4.0 / math.pi) * pulse_accel,
                branches=branches,
                transverse_span_branch_index=span_index,
                gravity_m_s2=_G_ACC * gravity_fraction,
                m_rot_kg=m_rot,
                k_motor_raw_n_m=k_motor_raw,
                k_bracket_n_m=k_bracket_eff,
                c_struct_m_per_n=c_struct,
                pretension_n=t0,
                k_belt_linear_n_m=k_belt_eff,
                n_loops=n_loops,
                slack_load_share=slack_share,
                ea_fn=_belt_ea_fn,
                longest_free_span_m=l_free,
                belt_linear_mass_kg_m=belt_mu_kg_m,
                belt_ei_nm2=ei_belt,
                transverse_damping_ratio=max(0.025, 0.75 * zeta_belt_mat),
                pulley_eccentricity_m=0.0,
                zeta_belt_base=zeta_belt_mat,
                zeta_motor=zeta_motor_lin,
                zeta_car=max(0.0, zeta_friction_stroke + zeta_direct + dz_mount_pre),
                zeta_series_eff=zeta_series_eff,
            )
            nl_res = solve_nonlinear_belt_shaker_response(
                nl_drive,
                num_freq_bins=72 if fast_diagnostic else 108,
            )
            nl_zeta_delta = float(nl_res.zeta_nl_delta)
            if nl_res.slack_duty_cycle > 0.0 or nl_res.stiffness_ratio < 0.995:
                k_belt_eff = max(float(nl_res.k_belt_eff_n_m), 1.0)
                sol = _solve_coupled_drive_2dof(k_belt_eff, k_motor_raw, k_bracket_eff, m_eff, m_rot)
                c_drv = float(sol["c_drive_n_inv"])
                belt_hz = math.sqrt(k_belt_eff / m_eff) / (2.0 * math.pi)
                drive_hz = math.sqrt(float(sol["w1_sq"])) / (2.0 * math.pi)

        c_total = c_struct + c_drv
        f_eff = 1.0 / (2.0 * math.pi * math.sqrt(max(m_eff * c_total, 1e-15)))
        shares_pct, primary_bn = _compute_compliance_shares(
            c_struct,
            k_belt_eff,
            k_motor_n_m,
            k_bracket_eff,
            c_drive_override=c_drv,
            drive_energy_fracs=(
                float(sol["u_belt_frac"]),
                float(sol["u_motor_frac"]),
                float(sol["u_bracket_frac"]),
            ),
        )

        # Upper 2-DOF rotor-belt antiphase mode if inside the shaper band with meaningful carriage weight
        f2_hz = math.sqrt(float(sol["w2_sq"])) / (2.0 * math.pi)
        m2_part = float(sol["mode2_car_part"])
        if m2_part > 0.0:
            extra_belt_modes.append((f2_hz, m2_part))
        drive_second_mode = (f2_hz, float(sol["mode2_accel_share"]))

        # Add first-principles nonlinear softening-shoulder and Beikmann-Perkins-Ulsoy whip sidebands
        if nl_res is not None:
            for mf_nl, part_nl in nl_res.extra_modes:
                if part_nl > 0.0:
                    extra_belt_modes.append((float(mf_nl), float(part_nl)))

            # During deep intermittent slack-branch unloading (slack_duty_cycle > 0.28 with meaningful
            # cycle-averaged stiffness loss), the belt spends duty fraction D in the unloaded branch
            # stiffness k_belt * (1 - slack_share), radiating low-side spectral power at the exact
            # slack-branch frequency f_slack (matching the time-domain ODE Welch PSD ZV -> MZV transition).
            duty = float(nl_res.slack_duty_cycle)
            s_belt_frac = shares_pct["belt"] / 100.0
            if duty > 0.28 and nl_res.stiffness_ratio < 0.97 and s_belt_frac >= 0.20:
                c_slack_ratio = s_belt_frac * (slack_share / max(1.0 - slack_share, 0.15))
                f_slack = max(10.0, f_eff / math.sqrt(1.0 + c_slack_ratio))
                # Convert duty-cycle PSD fraction into synthesize_axis_psd participation space (0.45 * p^2)
                p_slack = min(1.15, math.sqrt((1.5 * duty) / 0.45))
                extra_belt_modes.append((f_slack, p_slack))
        if grub_severity > 0.0:
            # Slipping pulley grub screw injects low-side backlash softening shoulder energy
            f_grub = max(14.0, 0.65 * f_eff)
            extra_belt_modes.append((f_grub, min(0.85, 0.70 * grub_severity)))
    else:
        c_total = c_struct + 1.0 / max(k_drive_n_m, 1.0)
        f_eff = 1.0 / (2.0 * math.pi * math.sqrt(max(m_eff * c_total, 1e-15)))
        shares_pct, primary_bn = _compute_compliance_shares(
            c_struct, k_belt_eff, k_motor_n_m, k_bracket_eff
        )

    # No cuts here: synthesize_axis_psd gates each mode continuously on sensor band, participation
    # and separation from the primary peak (klipper_shaper.secondary_mode_amplitude).
    secondary_modes: list[tuple[float, float] | tuple[float, float, float]] = [
        entry
        for entry in list(scanned_modes or []) + extra_belt_modes
        if float(entry[1]) > 0.0
    ]

    if assembly is not None:
        # Ross-Ungar-Kerwin modal strain-energy weighted internal hysteretic damping of the
        # drive+structure chain (series springs share one force -> compliance shares = energy shares),
        # coupled with rigid-body mount springs before adding direct carriage dissipation (Coulomb
        # guideway friction, umbilical whip, grub-screw slip, and nonlinear belt broadening).
        zeta_internal = (
            (shares_pct["frame"] / 100.0) * zeta_frame
            + (shares_pct["belt"] / 100.0) * zeta_belt_lin
            + (shares_pct["motor"] / 100.0) * zeta_motor_lin
            + (shares_pct["bracket"] / 100.0) * zeta_bracket
        )
        mount_damp = compute_mount_coupled_damping(
            mount_modes or [],
            axis,
            f_eff,
            m_raw,
            zeta_internal,
            mass_ratio_total=mount_mass_ratio,
        )
        delta_zeta_mount = float(mount_damp["delta_zeta"]) + float(feet_override_damping_delta)
        mount_energy_share = float(mount_damp["mount_energy_share"])
        zeta_lin = (
            zeta_internal
            + delta_zeta_mount
            + zeta_friction  # rail friction acts on the carriage directly, not through a series share
            + zeta_direct
        )
        # 1e-3 is a numerical guard for the PSD grid only, not a damping assumption
        zeta_base = float(min(0.25, max(1e-3, zeta_lin + nl_zeta_delta)))
    else:
        zeta_base = zeta_frame

    delta_zeta_awd = _awd_sync_damping_delta(assembly) if assembly is not None else 0.0
    delta_zeta_tmd = 0.0
    if assembly is not None:
        tmd_g = float(getattr(assembly.spec.toolhead, "tmd_mass_g", 0.0) or 0.0)
        tmd_tgt = str(getattr(assembly.spec.toolhead, "tmd_target", "belt_mode"))
        if tmd_g > 0.0 and tmd_tgt == "belt_mode":
            from printsim.fea.kalico_features import tmd_den_hartog_delta_zeta

            host_kg = (
                float(assembly.x_moving_mass_kg)
                if axis.upper() == "X"
                else float(assembly.y_moving_mass_kg)
            )
            delta_zeta_tmd = tmd_den_hartog_delta_zeta(tmd_g, host_kg)
    delta_zeta_active = (
        IMU_ACTIVE_DAMPING_DELTA_ZETA
        if (is_foc and assembly is not None and assembly.spec.kinematics.toolhead_imu_active_damping)
        else 0.0
    )
    # The shaper is fitted with the active-damping loop off; a passive bolt-on TMD is physically
    # present during the sweep so it damps the measured belt peak directly.
    zeta_fit = float(min(0.25, zeta_base + delta_zeta_awd + delta_zeta_tmd))
    # A plant with a separate Coulomb force must not also pay its equivalent
    # half-power loss. Remove only that term *before* the numerical bounds.
    # Retain viscous drag and the belt response at the actual shaker stroke.
    zeta_without_rail_friction = zeta_fit
    if assembly is not None:
        residual = zeta_internal + delta_zeta_mount + zeta_direct + nl_zeta_delta
        bounded = min(0.25, max(1e-3, residual))
        zeta_without_rail_friction = float(min(0.25, bounded + delta_zeta_awd + delta_zeta_tmd))
    zeta_eff = float(min(0.25, zeta_fit + delta_zeta_active))
    shaper_damping = float(min(0.25, DEFAULT_SHAPER_DAMPING_RATIO + delta_zeta_awd + 0.5 * delta_zeta_tmd))

    # A physical toolhead accelerometer reads absolute motion, so whole-printer mount modes inside
    # the shaper band appear at relative peak height (A_k / (2 zeta_mount_k)) / ((1/m) / (2 zeta_fit))
    # = m A_k zeta_fit / zeta_mount_k using the exact drive-mode damping zeta_fit and per-mode MSE zeta_mount_k.
    if include_mount_adxl and mount_modes:
        mount_adxl_entries: list[tuple[float, float, float]] = []
        a_key = f"a_{axis.lower()}"
        for mm in mount_modes:
            if mm.get("recoil_only"):
                continue
            f_m = float(mm["freq_hz"])
            if f_m < MOUNT_MODE_BAND_FLOOR_HZ:
                continue
            a_k = max(float(mm.get(a_key, 0.0)), 0.0)
            if a_k <= 0.0:
                continue
            z_mk = max(float(mm.get("mode_zeta", 0.05)), 0.005)
            peak_r = min(1.0, m_raw * a_k * zeta_fit / z_mk)
            if peak_r > 0.0:
                mount_adxl_entries.append((f_m, peak_r, z_mk))
        if mount_adxl_entries:
            secondary_modes = _merge_psd_modes(secondary_modes, mount_adxl_entries)

    # 3-axis accelerometer readout (`psd_xyz = psd_x + psd_y + psd_z`) captures out-of-plane Z
    # acceleration of pitching/whipping toolhead modes (e.g. Voron Tap / soft mounts excited by
    # horizontal Y acceleration) that 1D drive-axis receptance under-weights or merges with dom_f.
    if pitch_3d_modes:
        pitch_entries: list[tuple[float, float, float]] = []
        for f_p, acc_3d, z_pk in pitch_3d_modes:
            if f_p <= f_eff * 1.12 or f_p > MAX_FREQ_HZ:
                continue
            z_use = max(float(z_pk), 0.025)
            amp_3d = min(1.0, m_raw * float(acc_3d) * min(1.5, zeta_fit / z_use))
            if amp_3d >= 0.10:
                pitch_entries.append((float(f_p), amp_3d, z_use))
        if pitch_entries:
            secondary_modes = _merge_psd_modes(secondary_modes, pitch_entries)

    # Every Kalico / FOC feature goes through the same calibration as a stock machine: the PSD an
    # accelerometer sweep would measure, normalised to its peak, and the shaper fit on it.
    #
    # - TMC4671 BIQUAD_T notch (`notch_filter_hz`): no effect here. It sits inside the velocity loop
    #   and is a loop-stability device. In Kalico's simulator it gave no corner-error benefit,
    #   roughly halved belt-mode damping (0.13 to 0.07) and lowered the coupled mode about 7%. It
    #   used to be carved out of this PSD, which raised the recommended acceleration by a third or
    #   more; a notch in the servo does not remove the resonance from the toolhead.
    # - Toolhead IMU active damping (not built): no effect on the recommended shaper or
    #   acceleration. It used to scale the PSD down against an undamped reference, worth about +30
    #   to +45%. The recommended acceleration is a corner-smoothing budget, which damping does not
    #   change, and in Kalico's damping study doubling the belt-mode damping changed the error after
    #   a move by a fraction of a micrometre. Fitting on the broadened peak instead would push the
    #   calibrator to a wider shaper and halve the figure, which is not a real loss either. The
    #   damping is shown on the graph (lower, broader peak and a faster-decaying step response).
    # - Inverse-model smoothers: scored on their worst case over the belt-frequency spread.
    inverse_model = shaper_choice.strip().upper() in INVERSE_MODEL_SHAPER_NAMES
    spread = inverse_model_freq_spread(assembly, shaper_name=shaper_choice) if inverse_model else None
    upper_h = unresolved_upper_mode_height(assembly)
    graph = calibrate_axis_shapers(
        axis=axis,
        primary_freq_hz=f_eff,
        secondary_modes=secondary_modes,
        scv=scv_mm_s,
        shaper_choice=shaper_choice,
        damping_ratio=shaper_damping,
        psd_damping_ratio=zeta_fit,
        psd_damping_secondary=zeta_frame,
        fast_diagnostic=fast_diagnostic,
        inverse_model_freq_spread=spread,
        shaper_firmware=assembly.spec.kinematics.shaper_firmware if assembly is not None else None,
        # Hardware-derived unresolved upper-band sub-assembly ringing (0 on rigid CNC/SLM monoblock AWD).
        upper_mode_height=upper_h,
        max_smoothing_mm=assembly.spec.kinematics.shaper_max_smoothing_mm if assembly is not None else None,
        shaper_ei_defs=assembly.spec.kinematics.shaper_ei_defs if assembly is not None else None,
        sensor_local_modes=sensor_local_modes or (),
        noise_floor_delta=noise_floor_delta,
        shaketune_test_max_freq_hz=assembly.spec.kinematics.shaketune_test_max_freq_hz if assembly is not None else None,
        shaketune_fix_damping_bugs=bool(assembly.spec.kinematics.shaketune_fix_damping_bugs) if assembly is not None else False,
    )
    shaper_damping = graph.shaper_damping_ratio

    shaper = graph.recommended_shaper
    max_accel = graph.recommended_max_accel_mm_s2

    if delta_zeta_active > 0.0:
        _show_active_damping_on_graph(graph, axis, f_eff, secondary_modes, zeta_fit, zeta_eff, zeta_frame, shaper_damping)

    if inverse_model and spread is not None and shaper in INVERSE_MODEL_SHAPER_NAMES:
        derate, _ = inverse_model_robustness_derate(
            shaper, graph.recommended_freq_hz, f_eff, spread, damping_ratio=shaper_damping
        )
        if derate < 1.0:
            max_accel = float(round((max_accel * derate) / 100.0) * 100.0)
            graph.recommended_max_accel_mm_s2 = max_accel

    # Estimate residual ringing risk (0 = crisp, >1 = visible ghosting)
    ringing_ratio = configured_accel / max(max_accel, 100.0)
    damping_breakdown: dict[str, Any] = {}
    if assembly is not None:
        w_fr = shares_pct["frame"] / 100.0
        w_bl = shares_pct["belt"] / 100.0
        w_mt = shares_pct["motor"] / 100.0
        w_bk = shares_pct["bracket"] / 100.0
        d_lo_fr = (
            max(0.0, struct_breakdown.damping_ratio - struct_breakdown.damping_ratio_low)
            if struct_breakdown is not None and struct_breakdown.damping_ratio_low > 0.0
            else 0.0
        )
        d_hi_fr = (
            max(0.0, struct_breakdown.damping_ratio_high - struct_breakdown.damping_ratio)
            if struct_breakdown is not None and struct_breakdown.damping_ratio_high > 0.0
            else 0.0
        )
        cal_fr = float(struct_breakdown.calibrated_share) if struct_breakdown is not None else 0.0
        ass_fr = float(struct_breakdown.assumed_share) if struct_breakdown is not None else 0.0
        d_lo_bk = (
            max(0.0, bkt_bd.damping_ratio - bkt_bd.damping_ratio_low)
            if bkt_bd.damping_ratio_low > 0.0
            else 0.0
        )
        d_hi_bk = (
            max(0.0, bkt_bd.damping_ratio_high - bkt_bd.damping_ratio)
            if bkt_bd.damping_ratio_high > 0.0
            else 0.0
        )
        d_lo_tot = w_fr * d_lo_fr + w_bk * d_lo_bk
        d_hi_tot = w_fr * d_hi_fr + w_bk * d_hi_bk
        cal_share = (1.0 - mount_energy_share) * (
            w_fr * cal_fr + w_bl * belt_bd.calibrated_share + w_bk * bkt_bd.calibrated_share
        )
        ass_share = (1.0 - mount_energy_share) * (
            w_fr * ass_fr + w_bl * belt_bd.assumed_share + w_mt + w_bk * bkt_bd.assumed_share
        ) + mount_energy_share
        damping_breakdown = {
            "damping_ratio": round(zeta_fit, 5),
            "damping_ratio_low": round(max(1e-3, zeta_fit - d_lo_tot), 5),
            "damping_ratio_high": round(min(0.35, zeta_fit + d_hi_tot), 5),
            "calibrated_share": round(min(1.0, max(0.0, cal_share)), 4),
            "assumed_share": round(min(1.0, max(0.0, ass_share)), 4),
            "mount_energy_share": round(mount_energy_share, 5),
            "components": {
                "frame": round(w_fr * zeta_frame, 5),
                "belt": round(w_bl * zeta_belt_lin, 5),
                "motor": round(w_mt * zeta_motor_lin, 5),
                "bracket": round(w_bk * zeta_bracket, 5),
                "mount": round(delta_zeta_mount, 5),
                "friction": round(zeta_friction, 5),
                "viscous_drag": round(zeta_viscous_drag, 5),
                "nonlinear_delta": round(nl_zeta_delta, 5),
                "umbilical": round(delta_zeta_umbilical, 5),
                "grub_screw": round(delta_zeta_grub, 5),
                "awd_sync": round(delta_zeta_awd, 5),
                "tmd": round(delta_zeta_tmd, 5),
                "active_imu": round(delta_zeta_active, 5),
            },
            "component_zeta": {
                "frame": round(zeta_frame, 5),
                "belt": round(zeta_belt_lin, 5),
                "motor": round(zeta_motor_lin, 5),
                "bracket": round(zeta_bracket, 5),
            },
            "bracket_source": str(details.get("k_structure_source", "material_bracket")),
        }
    rec = InputShaperRecommendation(
        axis=axis,
        effective_freq_hz=f_eff,
        structural_freq_hz=structural_hz,
        belt_freq_hz=belt_hz,
        motor_freq_hz=motor_hz,
        bracket_freq_hz=bracket_hz,
        drive_freq_hz=drive_hz,
        recommended_shaper=shaper,
        max_accel_mm_s2=max_accel,
        estimated_ringing_ratio=ringing_ratio,
        compliance_share_pct=shares_pct,
        primary_bottleneck=primary_bn,
        moving_mass_kg=m_eff,
        # Static carriage compliance with motor shafts fixed, after any
        # nonlinear belt correction. A weighted modal frequency is not a spring.
        locked_rotor_stiffness_n_m=1.0 / (c_struct + 1.0 / k_belt_eff + 1.0 / k_bracket_eff),
        damping_ratio=zeta_fit,
        damping_ratio_without_rail_friction=zeta_without_rail_friction,
        drive_second_mode=drive_second_mode,
        damping_breakdown=damping_breakdown,
    )
    return rec, graph


def _mode_severity(freq_hz: float) -> str:
    if freq_hz < 65.0:
        return "critical"
    if freq_hz < 115.0:
        return "moderate"
    return "stiff"


def _frame_mode_fix_hint(assembly: AssemblyModel) -> str:
    spec = assembly.spec
    if spec.architecture == "corexy":
        if not spec.frame.has_any_bolted_panel:
            return (
                "Main limit: outer frame shear & racking stiffness "
                "(open or non-structural enclosure panels leave frame columns uncoupled in shear)."
            )
        _steel_panel = spec.frame.panel_material in ("stainless_304", "steel_1018", "sheet_metal_steel")
        _stiff_panel = _steel_panel or spec.frame.panel_material in (
            "aluminum_5052_sheet",
            "aluminum_6061_t6",
            "carbon_fiber_plate",
        )
        _min_thick = 2.5 if _steel_panel else 4.0
        if not _stiff_panel or spec.frame.panel_thickness_mm < _min_thick:
            return (
                "Main limit: outer frame shear-panel in-plane stiffness, fastener shear stiffness, "
                "and perimeter racking rigidity."
            )
        return "Main limit: outer frame extrusion bending/torsional stiffness and corner-joint rigidity."
    if spec.architecture == "cartesian_bedslinger":
        return "Main limit: Z-portal lateral/fore-aft bending stiffness and diagonal portal racking rigidity."
    return "Main limit: vertical tower extrusion bending/torsional stiffness and perimeter triangulation rigidity."


def _toolhead_mode_fix_hint(assembly: AssemblyModel) -> str:
    spec = assembly.spec
    car_mat = spec.toolhead.effective_carriage_mount_material
    body_mat = spec.toolhead.effective_body_material
    mat_label = f"'{body_mat}'" if car_mat == body_mat else f"'{car_mat}' carriage / '{body_mat}' body"
    if spec.architecture == "delta":
        return (
            f"Main limit: effector mount compliance ({mat_label}), "
            "nozzle/CoG lever arm overhang, and effector moving mass."
        )
    return (
        f"Main limit: toolhead mount stiffness ({mat_label}), "
        "rail carriage pitch/torsional compliance, CoG/nozzle lever arm, and toolhead mass."
    )


def _gantry_mode_fix_hint(assembly: AssemblyModel) -> str:
    spec = assembly.spec
    if spec.architecture == "delta":
        return "Main limit: delta tower bending stiffness, perimeter bracing rigidity, and diagonal arm axial stiffness."
    return (
        "Main limit: X-gantry beam & rail bending/torsional stiffness, XY-joint bracket compliance, "
        "and moving gantry inertia."
    )


def _bed_mode_fix_hint(assembly: AssemblyModel) -> str:
    spec = assembly.spec
    if spec.architecture == "cartesian_bedslinger":
        return "Main limit: moving Y-bed carriage stiffness, Y-axis belt stiffness, and heated bed inertia."
    return "Main limit: Z-drive / bed support axial/cantilever stiffness and bed plate flexural rigidity."


def _classify_mode_diagnosis(
    assembly: AssemblyModel,
    freq_hz: float,
    dom_axis: str,
    excited_axis: str,
    frame_ke_share: float,
    gantry_ke_share: float,
    th_ke_share: float,
    bed_ke_share: float,
    frame_amp: float,
    gantry_amp: float,
    noz_amp: float,
    th_amp: float,
    is_torsional: bool,
) -> tuple[str, str, str, str]:
    """Return ``(mode_label, what_is_shaking, how_to_fix, severity)`` for a structural mode."""
    spec = assembly.spec
    severity = _mode_severity(freq_hz)
    axis_use = excited_axis if excited_axis in ("X", "Y") else (dom_axis if dom_axis in ("X", "Y") else "XY")

    if is_torsional and frame_amp > 0.40 and frame_ke_share > 0.25 and noz_amp < 0.75:
        return (
            "Frame Torsional Twist",
            "Opposite sides of the outer frame twist out of phase in torsion during rapid gantry cornering.",
            _frame_mode_fix_hint(assembly),
            severity,
        )

    if frame_ke_share > 0.42 or (
        frame_amp > 0.75 and noz_amp < 0.45 and bed_ke_share < 0.50 and gantry_ke_share < 0.35
    ):
        frame_desc = "Z-axis portal frame" if spec.architecture == "cartesian_bedslinger" else "outer extrusion frame"
        if axis_use == "Y":
            label = "Whole-Frame Y Sway"
            shaking = (
                f"The {frame_desc} rocks sideways as a parallelogram when the gantry accelerates in Y."
            )
        elif axis_use == "X":
            label = "Whole-Frame X Racking"
            shaking = (
                f"The {frame_desc} shears and racks side-to-side along X under rapid toolhead acceleration."
            )
        else:
            label = "Frame Torsional Twist"
            shaking = f"The {frame_desc} flexes diagonally across X and Y during rapid cornering moves."
        return label, shaking, _frame_mode_fix_hint(assembly), severity

    if (noz_amp > 1.25 * max(th_amp, 1e-6) and (th_ke_share > 0.35 or noz_amp > 0.50)) or th_ke_share > 0.55:
        anchor = "effector" if spec.architecture == "delta" else "linear carriage"
        return (
            "Toolhead & Nozzle Pitch Whip",
            f"The nozzle tip whips relative to the {anchor} due to toolhead CoG overhang and mount compliance.",
            _toolhead_mode_fix_hint(assembly),
            severity,
        )

    if bed_ke_share >= 0.45 and bed_ke_share > (gantry_ke_share + th_ke_share):
        if spec.architecture == "cartesian_bedslinger":
            shaking = (
                "The moving heated bed assembly flexes on its Y-belt and carriage supports during rapid Y acceleration."
            )
        else:
            shaking = "The heated bed assembly flexes relative to the nozzle and frame during rapid acceleration."
        return "Bed Support Vibration", shaking, _bed_mode_fix_hint(assembly), severity

    if gantry_ke_share >= 0.25 or gantry_amp >= 0.65:
        if spec.architecture == "delta":
            return (
                "Delta Tower & Arm Resonance",
                "The diagonal carbon arms and tower carriages vibrate against the vertical towers during rapid effector moves.",
                _gantry_mode_fix_hint(assembly),
                severity,
            )
        if axis_use == "Y":
            return (
                "Moving X-Gantry Flex",
                "The moving X-gantry beam bends and twists along Y under rapid toolhead acceleration.",
                _gantry_mode_fix_hint(assembly),
                severity,
            )
        return (
            "Gantry & Y-Rail Flex",
            "The moving X-gantry and Y-axis rail beams flex laterally under rapid acceleration.",
            _gantry_mode_fix_hint(assembly),
            severity,
        )

    if frame_ke_share >= max(gantry_ke_share, th_ke_share, bed_ke_share):
        fix_hint = _frame_mode_fix_hint(assembly)
    elif th_ke_share >= max(gantry_ke_share, bed_ke_share):
        fix_hint = _toolhead_mode_fix_hint(assembly)
    else:
        fix_hint = _gantry_mode_fix_hint(assembly)

    return (
        "Coupled Frame & Gantry Resonance",
        f"Coupled vibration of the frame, gantry, and toolhead along {excited_axis} during rapid print moves.",
        fix_hint,
        severity,
    )


def _canonical_bay_key(bay: str) -> str:
    if bay in ("top_brace", "front_brace", "backbone"):
        return bay
    return bay.split("_")[0]


def _classify_modal_group(member_id: str, role: str = "", bay: str = "") -> tuple[str, str]:
    """Map member/spring/bay IDs to canonical physical part groups (matching sensitivity.py)."""
    mid = member_id.strip()
    if mid.startswith(("feet_", "bench_")) or role in ("foot", "bench") or bay in ("feet", "bench", "bench_tie"):
        return "frame_feet", "Machine Feet & Benchtop Pads"
    if bay == "z_joint" or mid.startswith("z_joint"):
        return "z_gantry_joints", "Z-Axis Gantry Joints"
    if bay == "y_carriage" or mid.startswith("y_car_bearing_"):
        return "y_rail_carriages", "Y-Rail Carriage Bearings (Hertzian)"
    if bay in ("bed_z_drive", "z_guide") or mid.startswith(("z_bed_drive_", "z_rod_brg_")):
        return "bed_support", "Bed Support & Z Arms"
    if bay == "top_brace" or mid.startswith(("bay_top_brace", "top_brace")):
        return "top_brace", "Top Open-Center Brace"
    if bay == "front_brace" or mid.startswith(("bay_front_brace", "front_brace")):
        return "front_brace", "Front Open-Door Brace"
    return classify_part_group(member_id, role)


def _role_to_subsystem(role: str) -> str:
    if role in ("toolhead", "cog", "nozzle"):
        return "toolhead"
    if role in ("gantry", "rail"):
        return "gantry"
    if role == "bed":
        return "bed"
    return "frame"


def _classify_lumped_mass_group(
    assembly: AssemblyModel, node_id: str, role: str
) -> tuple[str, str, str]:
    """Group non-fixed lumped masses into clean physical moving/structural inertia bodies."""
    th_ids = {
        assembly.toolhead_node_id,
        assembly.toolhead_mount_base_node_id,
        assembly.toolhead_cog_node_id,
        assembly.nozzle_node_id,
    }
    if node_id in th_ids or role in ("toolhead", "cog", "nozzle"):
        return "toolhead_assembly", "Toolhead Moving Mass", "toolhead"
    if node_id.startswith("y_car_"):
        return "y_carriages", "Y-Axis Gantry Carriages", "gantry"
    if node_id in ("z_l", "z_r"):
        return "z_carriages", "Z-Axis Carriages & X-Motor", "gantry"
    if node_id.startswith("c_") and role == "gantry":
        return "delta_carriages", "Delta Tower Carriages", "gantry"
    if role == "bed":
        if assembly.spec.architecture == "cartesian_bedslinger":
            return "moving_y_bed", "Moving Y-Bed Mass", "bed"
        return "bed_assembly", "Heated Bed Assembly", "bed"
    if role in ("foot", "bench"):
        return "frame_feet", "Machine Feet & Base Corners", "frame"
    if role == "gantry":
        return "gantry_motors_idlers", "Gantry Motors & Idler Corners", "gantry"
    if role in ("frame", "mount", "tower", "brace"):
        return "frame_motors_mounts", "Frame Motors & Corner Hardware", "frame"
    gid, label = _classify_modal_group(node_id, role)
    return gid, label, _role_to_subsystem(role)


def _precompute_modal_element_blocks(
    assembly: AssemblyModel,
    node_idx: dict[str, int],
    system: GlobalSystem | None = None,
) -> tuple[
    list[tuple[str, str, str, list[int], np.ndarray, np.ndarray | None]],
    list[tuple[str, str, str, int, np.ndarray]],
]:
    """Precompute element (Ke, Me) and lumped-mass blocks once per solve_modal_fea call.

    With a shared ``system`` the element matrices already computed during global assembly are
    reused (identical values) instead of being re-derived per element.
    """
    elem_blocks: list[tuple[str, str, str, list[int], np.ndarray, np.ndarray | None]] = []

    for m_i, mem in enumerate(assembly.members):
        if system is not None:
            dofs, ke, me, _ = system.member_blocks[m_i]
            gid, label = _classify_modal_group(mem.id, mem.role)
            elem_blocks.append((gid, label, _role_to_subsystem(mem.role), dofs, ke, me))
            continue
        i0 = node_idx[mem.start_id]
        i1 = node_idx[mem.end_id]
        p0 = assembly.nodes[i0].position_m
        p1 = assembly.nodes[i1].position_m
        r_mat, length = beam_rotation_matrix(p0, p1)
        t_mat = transformation_12x12(r_mat)
        bend_scale = 0.08 if mem.is_truss else 1.0
        kappa_y, kappa_z = beam_shear_coefficients(mem)
        k_loc = local_beam_stiffness(
            e_pa=mem.material.youngs_modulus_pa,
            g_pa=mem.material.effective_shear_modulus_pa,
            area=mem.profile.area_m2,
            iy=mem.profile.iy_m4,
            iz=mem.profile.iz_m4,
            j_torsion=mem.profile.j_m4,
            length=length,
            bending_scale=bend_scale,
            kappa_shear_y=kappa_y,
            kappa_shear_z=kappa_z,
        )
        m_loc = local_beam_mass(
            rho=mem.material.density_kg_m3,
            area=mem.profile.area_m2,
            iy=mem.profile.iy_m4,
            iz=mem.profile.iz_m4,
            length=length,
        )
        ke = t_mat.T @ k_loc @ t_mat
        me = t_mat.T @ m_loc @ t_mat
        dofs = [6 * i0 + d for d in range(6)] + [6 * i1 + d for d in range(6)]
        gid, label = _classify_modal_group(mem.id, mem.role)
        elem_blocks.append((gid, label, _role_to_subsystem(mem.role), dofs, ke, me))

    for sh_i, sh in enumerate(assembly.shell_elements):
        if system is not None:
            dofs, k_sh, m_sh = system.shell_blocks[sh_i]
        else:
            n_indices = [node_idx[nid] for nid in sh.node_ids]
            coords = np.array([assembly.nodes[ni].position_m for ni in n_indices], dtype=float)
            k_sh, m_sh, _ = mitc4_shell_matrices(
                coords_3d=coords,
                e_pa=sh.material.youngs_modulus_pa,
                nu=sh.material.poisson_ratio,
                thickness_m=sh.thickness_m,
                areal_mass_kg_m2=sh.areal_mass_kg_m2,
                d_bend_nm=sh.d_bend_nm,
                g_transverse_h_n_m=sh.g_transverse_h_n_m,
                e_mem_h_n_m=sh.e_mem_h_n_m,
            )
            dofs = [6 * ni + d for ni in n_indices for d in range(6)]
        bay_key = _canonical_bay_key(sh.bay)
        gid, label = _classify_modal_group(f"bay_{bay_key}", "panel", bay=sh.bay)
        elem_blocks.append((gid, label, "frame", dofs, k_sh, m_sh))

    for sp_i, sp in enumerate(assembly.fastener_springs):
        if system is not None:
            dofs, k_sp = system.spring_blocks[sp_i]
        else:
            i_s = node_idx[sp.shell_node_id]
            i_f = node_idx[sp.frame_node_id]
            k_sp = fastener_spring_matrices(
                k_shear_n_m=sp.k_shear_n_m,
                k_normal_n_m=sp.k_normal_n_m,
                k_rot_nm_rad=sp.k_rot_nm_rad,
                normal_vec=np.asarray(sp.normal_vec, dtype=float),
                offset_vec=np.asarray(sp.offset_m, dtype=float),
                k_diag_6dof=sp.k_diag_6dof,
                offset_vec_frame=(
                    None
                    if getattr(sp, "offset_frame_m", None) is None
                    else np.asarray(sp.offset_frame_m, dtype=float)
                ),
            )
            dofs = [6 * i_s + d for d in range(6)] + [6 * i_f + d for d in range(6)]
        bay_raw = sp.bay
        bay_prefix = _canonical_bay_key(bay_raw)
        if bay_raw not in ("bed_mount", "bed_z_drive", "z_guide", "toolhead", "feet", "z_joint", "y_carriage") and bay_prefix in (
            "left",
            "right",
            "rear",
            "top",
            "backbone",
            "top_brace",
            "front_brace",
        ):
            gid, label = _classify_modal_group(f"bay_{bay_prefix}", "panel", bay=bay_raw)
            subsys = "frame"
        else:
            sp_role = (
                "bed"
                if bay_raw in ("bed_mount", "bed_z_drive", "z_guide")
                else (
                    "toolhead"
                    if bay_raw == "toolhead"
                    else ("gantry" if bay_raw == "z_joint" else "frame")
                )
            )
            gid, label = _classify_modal_group(sp.id, sp_role, bay_raw)
            subsys = _role_to_subsystem(sp_role)
        elem_blocks.append((gid, label, subsys, dofs, k_sp, None))

    internal_dof_cursor = 6 * len(assembly.nodes)
    for se_i, se in enumerate(getattr(assembly, "superelements", ())):
        if system is not None:
            dofs_se, ke_se, me_se = system.superelement_blocks[se_i]
        else:
            dofs_se, ke_se, me_se = superelement_element_matrices(
                se, assembly, node_idx, internal_dof_cursor
            )
        internal_dof_cursor += max(0, int(getattr(se, "n_internal_modes", max(0, ke_se.shape[0] - 12))))
        gid = getattr(se, "part_group_id", "") or "toolhead_mount"
        label = getattr(se, "part_group_label", "") or "Toolhead & Nozzle Mount"
        subsys = _role_to_subsystem(getattr(se, "role", "toolhead"))
        elem_blocks.append((gid, label, subsys, dofs_se, ke_se, me_se))

    lumped_blocks: list[tuple[str, str, str, int, np.ndarray]] = []
    for i, node in enumerate(assembly.nodes):
        if node.lumped_mass_kg <= 0.0 or node.fixed:
            continue
        m_val = float(node.lumped_mass_kg)
        ixx, iyy, izz = node_rotational_inertia_xyz(node, assembly)
        m_diag_6 = np.array([m_val, m_val, m_val, ixx, iyy, izz], dtype=float)
        gid, label, subsys = _classify_lumped_mass_group(assembly, node.id, node.role)
        lumped_blocks.append((gid, label, subsys, 6 * i, m_diag_6))

    return elem_blocks, lumped_blocks


def _fmt_hz_gain(gain: float) -> str:
    return f"{gain:.2f}" if 0.0 < gain < 0.5 else f"{gain:.1f}"


def _compute_mode_root_causes(
    full_vec: np.ndarray,
    lam: float,
    freq_hz: float,
    elem_blocks: list[tuple[str, str, str, list[int], np.ndarray, np.ndarray | None]],
    lumped_blocks: list[tuple[str, str, str, int, np.ndarray]],
) -> tuple[list[dict], dict[str, dict], float, dict[str, dict], float]:
    """Compute exact per-group strain & kinetic energy shares and Fox-Kapoor mode causes."""
    u_groups: dict[str, dict] = {}
    t_groups: dict[str, dict] = {}
    u_total = 0.0
    t_total = 0.0

    for gid, label, subsys, dofs, ke, me in elem_blocks:
        u_e = full_vec[dofs]
        strain_e = max(0.0, float(u_e @ ke @ u_e))
        u_total += strain_e
        ug = u_groups.get(gid)
        if ug is None:
            u_groups[gid] = {"id": gid, "label": label, "subsystem": subsys, "energy": strain_e}
        else:
            ug["energy"] += strain_e

        if me is not None:
            kin_e = max(0.0, float(u_e @ me @ u_e))
            t_total += kin_e
            tg = t_groups.get(gid)
            if tg is None:
                t_groups[gid] = {"id": gid, "label": label, "subsystem": subsys, "energy": kin_e}
            else:
                tg["energy"] += kin_e

    for gid, label, subsys, base_dof, m_diag_6 in lumped_blocks:
        u_nd = full_vec[base_dof : base_dof + 6]
        kin_nd = max(0.0, float(np.sum(m_diag_6 * (u_nd * u_nd))))
        t_total += kin_nd
        tg = t_groups.get(gid)
        if tg is None:
            t_groups[gid] = {"id": gid, "label": label, "subsystem": subsys, "energy": kin_nd}
        else:
            tg["energy"] += kin_nd

    denom_fk = 8.0 * (math.pi**2) * max(freq_hz, 1e-6)
    u_norm_denom = max(u_total, 1e-18)
    t_norm_denom = max(t_total, 1e-18)

    stiff_all: list[dict] = []
    for gid, g in u_groups.items():
        u_val = float(g["energy"])
        share_pct = round(100.0 * u_val / u_norm_denom, 1)
        # C-08: Frozen-mode Rayleigh quotient frequency gain for +50% stiffness
        est_hz = round(
            max(0.0, freq_hz * (math.sqrt(1.0 + 0.5 * (u_val / u_norm_denom)) - 1.0)), 2
        )
        hz_s = _fmt_hz_gain(est_hz)
        if gid in (
            "side_panels",
            "rear_panel",
            "top_panel",
            "enclosure_panels",
            "trident_backbone",
            "top_brace",
            "front_brace",
        ):
            detail = f"{share_pct:.0f}% of mode shear/panel flex (+{hz_s} Hz if +50% stiffer)"
        elif gid == "frame_feet":
            detail = f"{share_pct:.0f}% of mode anchor flex (+{hz_s} Hz if +50% stiffer)"
        elif gid == "z_gantry_joints":
            detail = f"{share_pct:.0f}% of mode Z-joint flex (+{hz_s} Hz if +50% stiffer)"
        else:
            detail = f"{share_pct:.0f}% of mode bending flex (+{hz_s} Hz if +50% stiffer)"
        stiff_all.append(
            {
                "id": gid,
                "label": str(g["label"]),
                "subsystem": str(g["subsystem"]),
                "kind": "stiffness",
                "share_pct": float(share_pct),
                "est_hz_gain": float(est_hz),
                "detail": detail,
            }
        )

    stiff_eligible = [c for c in stiff_all if c["share_pct"] >= 5.0]
    stiff_eligible.sort(key=lambda c: (-c["est_hz_gain"], -c["share_pct"]))
    stiff_picked = stiff_eligible[:3]
    if not stiff_picked and u_total > 1e-18 and stiff_all:
        stiff_picked = [max(stiff_all, key=lambda c: (c["share_pct"], c["est_hz_gain"]))]

    mass_all: list[dict] = []
    for gid, g in t_groups.items():
        t_val = float(g["energy"])
        share_pct = round(100.0 * t_val / t_norm_denom, 1)
        est_hz = round(0.25 * max(lam, 0.0) * t_val / denom_fk, 2)
        hz_s = _fmt_hz_gain(est_hz)
        mass_all.append(
            {
                "id": gid,
                "label": str(g["label"]),
                "subsystem": str(g["subsystem"]),
                "kind": "mass",
                "share_pct": float(share_pct),
                "est_hz_gain": float(est_hz),
                "detail": f"{share_pct:.0f}% of mode swinging inertia (+{hz_s} Hz if 25% lighter)",
            }
        )

    mass_eligible = [c for c in mass_all if c["share_pct"] >= 12.0]
    mass_eligible.sort(key=lambda c: (-c["est_hz_gain"], -c["share_pct"]))
    mass_picked = mass_eligible[:2]

    top_causes = stiff_picked + mass_picked
    top_causes.sort(key=lambda c: (-c["est_hz_gain"], c["kind"] != "stiffness", -c["share_pct"]))
    return top_causes[:5], u_groups, u_total, t_groups, t_total


def _build_limiting_modal_summary(
    assembly: AssemblyModel,
    limiting: InputShaperRecommendation,
    other: InputShaperRecommendation,
    primary_mode: ModeShape | None,
    primary_u_groups: dict[str, dict],
    primary_u_total: float,
    primary_t_groups: dict[str, dict],
    primary_t_total: float,
    ratio_lim: float,
    feet_rock_frac: float = 0.0,
) -> dict:
    """Build unified limiting-resonance summary bridging 3D structural modes and drive train."""
    spec = assembly.spec
    ax = limiting.axis
    f_eff = float(limiting.effective_freq_hz)
    struct_hz = float(limiting.structural_freq_hz)
    belt_hz = float(limiting.belt_freq_hz)
    accel = float(limiting.max_accel_mm_s2)

    details = _shaker_drive_details(assembly, ax)
    k_cord = float(details["k_belt_cord_n_m"])  # type: ignore[arg-type]
    k_mesh = float(details["k_tooth_mesh_n_m"])  # type: ignore[arg-type]
    k_idler = float(details["k_idler_shaft_n_m"])  # type: ignore[arg-type]
    k_sub = float(details["k_belt_subsystem_n_m"])  # type: ignore[arg-type]
    k_motor_axis = float(details["k_motor_axis_n_m"]) * _foc_motor_stiffness_multiplier(assembly, ax)  # type: ignore[operator]
    k_bracket = float(details["k_bracket_n_m"])  # type: ignore[arg-type]

    inv_cord = 1.0 / max(k_cord, 1e-9)
    inv_mesh = 1.0 / max(k_mesh, 1e-9)
    inv_idler = 1.0 / max(k_idler, 1e-9)
    inv_tot = max(inv_cord + inv_mesh + inv_idler, 1e-18)
    cord_frac = inv_cord / inv_tot
    mesh_frac = inv_mesh / inv_tot
    idler_frac = inv_idler / inv_tot

    raw_belt_shares = {
        "belt_cord_share_pct": 100.0 * cord_frac,
        "tooth_mesh_share_pct": 100.0 * mesh_frac,
        "idler_shaft_share_pct": 100.0 * idler_frac,
    }
    belt_shares_rounded = {k: round(v, 1) for k, v in raw_belt_shares.items()}
    top_belt_key = max(raw_belt_shares, key=lambda k: raw_belt_shares[k])
    belt_shares_rounded[top_belt_key] = round(
        belt_shares_rounded[top_belt_key] + round(100.0 - sum(belt_shares_rounded.values()), 1),
        1,
    )

    belt = spec.gantry.belt
    belt_label = belt.label

    belt_sub_breakdown = {
        "belt_label": belt_label,
        "k_belt_cord_n_per_mm": round(k_cord * 1e-3, 1),
        "k_tooth_mesh_n_per_mm": round(k_mesh * 1e-3, 1),
        "k_idler_shaft_n_per_mm": round(k_idler * 1e-3, 1),
        "k_belt_total_n_per_mm": round(k_sub * 1e-3, 1),
        **belt_shares_rounded,
    }

    s_struct = float(limiting.compliance_share_pct.get("frame", 0.0))
    s_belt = float(limiting.compliance_share_pct.get("belt", 0.0))
    s_motor = float(limiting.compliance_share_pct.get("motor", 0.0))
    s_bracket = float(limiting.compliance_share_pct.get("bracket", 0.0))

    bkt_info = GANTRY_BRACKET_CATALOG.get(
        spec.gantry.bracket_material, GANTRY_BRACKET_CATALOG["abs_printed"]
    )
    bkt_name = str(bkt_info.get("short_name", spec.gantry.bracket_material))

    def _overall_gain(share_val: float) -> tuple[float, float]:
        p = min(max(share_val, 0.0) / 100.0, 0.99)
        f_new = f_eff / math.sqrt(max(1.0 - p / 3.0, 0.05))
        hz_gain = round(max(0.0, f_new - f_eff), 2)
        accel_gain = round(max(0.0, accel * ((f_new / max(f_eff, 1.0)) ** 2 - 1.0)), 0)
        return float(hz_gain), float(accel_gain)

    raw_overall: list[dict] = []

    def _add_overall_item(
        item_id: str,
        label: str,
        category: str,
        subsystem: str,
        raw_share: float,
        detail_prefix: str,
    ) -> None:
        share_r = round(raw_share, 1)
        if share_r < 1.5:
            return
        hz_g, acc_g = _overall_gain(raw_share)
        hz_s = _fmt_hz_gain(hz_g)
        raw_overall.append(
            {
                "id": item_id,
                "label": label,
                "category": category,
                "subsystem": subsystem,
                "share_pct": float(share_r),
                "est_hz_gain": float(hz_g),
                "est_accel_gain_mm_s2": float(acc_g),
                "detail": f"{share_r:.0f}% of total {ax} compliance — {detail_prefix}; +50% stiffer adds +{hz_s} Hz",
            }
        )

    _add_overall_item(
        "belt_cord_stretch",
        f"Belt Cord Stretch ({belt_label})",
        "belt",
        "drive",
        s_belt * cord_frac,
        f"k_cord = {k_cord * 1e-3:.0f} N/mm",
    )
    _add_overall_item(
        "belt_tooth_mesh",
        "Pulley Tooth-Mesh Compliance",
        "belt",
        "drive",
        s_belt * mesh_frac,
        f"k_mesh = {k_mesh * 1e-3:.0f} N/mm",
    )
    _add_overall_item(
        "belt_idler_shaft",
        "Idler Shaft & Bearing Flex",
        "belt",
        "drive",
        s_belt * idler_frac,
        f"k_idler = {k_idler * 1e-3:.0f} N/mm",
    )
    _is_foc_servo = spec.kinematics.drive_type == "foc_servo"
    _add_overall_item(
        "motor_stiffness",
        "FOC Servo Loop Stiffness" if _is_foc_servo else "Stepper Motor Magnetic Stiffness",
        "motor",
        "drive",
        s_motor,
        f"k_motor = {k_motor_axis * 1e-3:.0f} N/mm ({limiting.motor_freq_hz:.1f} Hz)",
    )
    _add_overall_item(
        "gantry_brackets",
        f"Gantry Brackets ({bkt_name})",
        "bracket",
        "drive",
        s_bracket,
        f"k_bracket = {k_bracket * 1e-3:.0f} N/mm ({limiting.bracket_freq_hz:.1f} Hz)",
    )

    pm_num = primary_mode.mode_number if primary_mode is not None else 1
    pm_label = primary_mode.mode_label if primary_mode is not None else "Primary Structural Mode"

    struct_parts: dict[str, dict] = {}
    feet_share = s_struct * min(max(feet_rock_frac, 0.0), 0.99) if s_struct > 0.0 else 0.0
    internal_struct_share = max(0.0, s_struct - feet_share)
    car_struct_share = internal_struct_share / max(ratio_lim, 1.0)
    if primary_u_total > 1e-18 and primary_u_groups:
        for gid, g in primary_u_groups.items():
            g_share = car_struct_share * (float(g["energy"]) / primary_u_total)
            struct_parts[gid] = {
                "id": gid,
                "label": str(g["label"]),
                "subsystem": str(g["subsystem"]),
                "share": g_share,
            }
    elif internal_struct_share > 0.0:
        struct_parts["frame_perimeter_beams"] = {
            "id": "frame_perimeter_beams",
            "label": "Frame & Gantry Structure",
            "subsystem": "frame",
            "share": car_struct_share,
        }

    if ratio_lim > 1.05 and internal_struct_share > 0.0:
        pitch_share = internal_struct_share * (1.0 - 1.0 / ratio_lim)
        if "toolhead_mount" in struct_parts:
            struct_parts["toolhead_mount"]["share"] += pitch_share
            struct_parts["toolhead_mount"]["label"] = "Toolhead & Nozzle Pitch Mount"
        else:
            struct_parts["toolhead_mount"] = {
                "id": "toolhead_mount",
                "label": "Toolhead & Nozzle Pitch Mount",
                "subsystem": "toolhead",
                "share": pitch_share,
            }

    if feet_share > 0.0:
        struct_parts["frame_feet"] = {
            "id": "frame_feet",
            "label": "Benchtop Feet / Isolation Pads",
            "subsystem": "frame",
            "share": feet_share,
        }

    for sp in struct_parts.values():
        _add_overall_item(
            str(sp["id"]),
            str(sp["label"]),
            "structural",
            str(sp["subsystem"]),
            float(sp["share"]),
            f"Mode M{pm_num}",
        )

    raw_overall.sort(key=lambda x: (-x["share_pct"], -x["est_hz_gain"]))
    top_overall_causes = raw_overall[:6]

    mass_lim_kg = float(assembly.x_moving_mass_kg if ax == "X" else assembly.y_moving_mass_kg)
    arch = spec.architecture
    if arch == "delta":
        mass_label = "Moving Effector + Arms"
        mov_groups = {"toolhead_assembly", "delta_carriages", "delta_arms"}
    elif arch == "cartesian_bedslinger":
        if ax == "Y":
            mass_label = "Moving Y Heated Bed"
            mov_groups = {"moving_y_bed"}
        else:
            mass_label = "Moving Toolhead"
            mov_groups = {"toolhead_assembly"}
    else:
        if ax == "Y":
            mass_label = "Moving Y-Gantry + Toolhead"
            mov_groups = {"toolhead_assembly", "x_gantry_beam", "y_carriages"}
        else:
            mass_label = "Moving Toolhead"
            mov_groups = {"toolhead_assembly"}

    t_mov = sum(
        float(primary_t_groups[g]["energy"]) for g in mov_groups if g in primary_t_groups
    )
    t_mov_share = min(1.0, max(0.0, t_mov / max(primary_t_total, 1e-18))) if primary_t_total > 1e-18 else 0.0
    # B-01: In compliance domain c_total = c_struct + 1/k_drive, reducing moving mass by 25% scales drive
    # compliance 100% and structural compliance by t_mov_share on the primary mode.
    s_struct_frac = min(1.0, max(0.0, s_struct / 100.0))
    s_drive_frac = max(0.0, 1.0 - s_struct_frac)
    f_eff_new_mass = f_eff / math.sqrt(
        max(1.0 - 0.25 * (s_drive_frac + s_struct_frac * t_mov_share), 0.75)
    )
    est_hz_gain_25 = round(max(0.0, f_eff_new_mass - f_eff), 2)
    est_accel_gain_25 = round(
        max(0.0, accel * ((f_eff_new_mass / max(f_eff, 1.0)) ** 2 - 1.0)), 0
    )

    moving_mass_info = {
        "axis": ax,
        "mass_g": round(mass_lim_kg * 1000.0, 1),
        "label": mass_label,
        "est_hz_gain_25pct_lighter": float(est_hz_gain_25),
        "est_accel_gain_25pct_lighter_mm_s2": float(est_accel_gain_25),
    }

    limiting_kind = (
        "structural" if limiting.primary_bottleneck == "frame" else limiting.primary_bottleneck
    )
    limiting_kind_label = (
        "FOC Servo Loop Stiffness"
        if limiting_kind == "motor" and _is_foc_servo
        else _LIMITING_KIND_LABELS.get(limiting_kind, limiting_kind)
    )

    if limiting_kind == "structural":
        headline = (
            f"{ax}-Axis @ {f_eff:.1f} Hz ({accel:,.0f} mm/s²) — Limited by Structural Mode "
            f"M{pm_num} ({pm_label}, {s_struct:.0f}% structural vs {s_belt:.0f}% belt)"
        )
    elif limiting_kind == "belt":
        headline = (
            f"{ax}-Axis @ {f_eff:.1f} Hz ({accel:,.0f} mm/s²) — Limited by {ax}-Belt Stretch "
            f"({s_belt:.0f}% belt vs {s_struct:.0f}% structural)"
        )
    elif limiting_kind == "motor":
        _motor_kind_str = "FOC Servo Stiffness" if _is_foc_servo else "Stepper Magnetic Stiffness"
        headline = (
            f"{ax}-Axis @ {f_eff:.1f} Hz ({accel:,.0f} mm/s²) — Limited by {_motor_kind_str} "
            f"({s_motor:.0f}% motor vs {s_struct:.0f}% structural)"
        )
    else:
        headline = (
            f"{ax}-Axis @ {f_eff:.1f} Hz ({accel:,.0f} mm/s²) — Limited by Gantry Bracket Flex "
            f"({s_bracket:.0f}% bracket vs {s_struct:.0f}% structural)"
        )

    belt_included_note = (
        f"Belt stretch IS included in Input Shaper & Max Accel ({s_belt:.0f}% of {ax} compliance, "
        f"{belt_hz:.1f} Hz belt vs {struct_hz:.1f} Hz structural → {f_eff:.1f} Hz effective). "
        "The 3D mode animations below isolate pure structural frame/gantry vibration (locked belts)."
    )

    return {
        "limiting_axis": ax,
        "other_axis": other.axis,
        "effective_freq_hz": round(f_eff, 2),
        "structural_freq_hz": round(struct_hz, 2),
        "belt_freq_hz": round(belt_hz, 2),
        "motor_freq_hz": round(float(limiting.motor_freq_hz), 2),
        "bracket_freq_hz": round(float(limiting.bracket_freq_hz), 2),
        "drive_freq_hz": round(float(limiting.drive_freq_hz), 2),
        "recommended_shaper": limiting.recommended_shaper,
        "max_accel_mm_s2": round(accel, 0),
        "other_axis_effective_freq_hz": round(float(other.effective_freq_hz), 2),
        "other_axis_max_accel_mm_s2": round(float(other.max_accel_mm_s2), 0),
        "limiting_kind": limiting_kind,
        "limiting_kind_label": limiting_kind_label,
        "compliance_share_pct": dict(limiting.compliance_share_pct),
        "structural_share_pct": round(s_struct, 1),
        "belt_share_pct": round(s_belt, 1),
        "motor_share_pct": round(s_motor, 1),
        "bracket_share_pct": round(s_bracket, 1),
        "drive_share_pct": round(s_belt + s_motor + s_bracket, 1),
        "primary_structural_mode_number": int(pm_num),
        "primary_structural_mode_freq_hz": round(float(primary_mode.frequency_hz), 2)
        if primary_mode is not None
        else 0.0,
        "primary_structural_mode_label": pm_label,
        "primary_structural_mode_axis": primary_mode.excited_axis
        if primary_mode is not None
        else ax,
        "primary_structural_mode_share_pct": round(float(primary_mode.limiting_axis_share_pct), 1)
        if primary_mode is not None
        else 0.0,
        "nozzle_pitch_amplification_ratio": round(float(ratio_lim), 3),
        "nozzle_whip_amp_ratio": round(float(ratio_lim), 3),
        "belt_sub_breakdown": belt_sub_breakdown,
        "top_overall_causes": top_overall_causes,
        "moving_mass_info": moving_mass_info,
        "headline": headline,
        "belt_included_note": belt_included_note,
    }


def _solve_generalized_eigenproblem(
    K_ff: np.ndarray,
    M_ff: np.ndarray,
    target_scan: int,
    system: GlobalSystem | None = None,
) -> tuple[np.ndarray, np.ndarray, object | None]:
    """Solve K_ff phi = lam M_ff phi with sparse shift-invert or dense Cholesky eigh.

    With a shared ``system`` the sparse ``K_ff`` factorization is reused from the static solve
    and the M-orthonormalized eigenpairs are published under ``("eigen", method, k)`` so the
    sensitivity solver can skip an identical second eigensolve.
    """
    n_free = K_ff.shape[0]
    k_scan = min(target_scan, n_free - 2 if n_free > 250 else n_free)
    used_sparse = False
    lu_solver = None
    if n_free > 250 and 1 <= k_scan < n_free - 1:
        try:
            k_csc = system.reduced_stiffness_csc() if system is not None else csc_matrix(K_ff)
            m_csc = csc_matrix(M_ff)
            lu = system.reduced_stiffness_lu() if system is not None else splu(k_csc)
            lu_solver = lu
            op = LinearOperator(K_ff.shape, matvec=lu.solve, dtype=float)
            v0 = np.random.default_rng(0).standard_normal(n_free)
            eigvals, eigvecs = eigsh(
                k_csc,
                k=k_scan,
                M=m_csc,
                sigma=0.0,
                which="LM",
                OPinv=op,
                v0=v0,
            )
            order = np.argsort(eigvals)
            eigvals = eigvals[order]
            eigvecs = eigvecs[:, order]
            used_sparse = True
        except RuntimeError:
            lu_solver = None
            used_sparse = False

    if not used_sparse:
        k_scan = min(target_scan, n_free)
        try:
            # Invert to M_ff phi = mu K_ff phi so eigh Cholesky-factorizes well-conditioned SPD K_ff
            mu, eigvecs = eigh(
                M_ff,
                K_ff,
                subset_by_index=[n_free - k_scan, n_free - 1],
            )
            mu = mu[::-1]
            eigvecs = eigvecs[:, ::-1].copy()
            eigvals = 1.0 / np.maximum(mu, 1e-30)
        except np.linalg.LinAlgError:
            # Clean fallback if K_ff is singular/semidefinite (e.g. unconstrained mechanism)
            if system is not None:
                system.store("stiffness_not_positive_definite", True)
            eigvals, eigvecs = eigh(K_ff, M_ff, subset_by_index=[0, k_scan - 1])

    # Negative eigenvalues (an indefinite K_ff) are clamped below; record that it happened so
    # the evaluator can say so instead of silently reporting 0 Hz modes.
    if system is not None and eigvals.size:
        n_negative = int(np.sum(eigvals < -1e-9 * max(float(np.max(np.abs(eigvals))), 1.0)))
        if n_negative:
            system.store("negative_eigenvalues_clamped", n_negative)
    eigvals = np.maximum(eigvals, 0.0)
    for j in range(eigvecs.shape[1]):
        v = eigvecs[:, j]
        m_gen_j = float(v @ M_ff @ v)
        if m_gen_j > 1e-24:
            v = v / math.sqrt(m_gen_j)
        max_abs = float(np.max(np.abs(v)))
        if max_abs > 0.0:
            lead_idx = int(np.flatnonzero(np.abs(v) >= 0.99 * max_abs)[0])
            if v[lead_idx] < 0.0:
                v = -v
        eigvecs[:, j] = v

    if system is not None:
        system.store(
            ("eigen", "sparse" if used_sparse else "dense", int(k_scan)),
            (eigvals.copy(), eigvecs.copy()),
        )
    return eigvals, eigvecs, lu_solver


def _receptance_structural_freq_and_psd(
    rmodes: list[tuple[float, float]],
    fallback_hz: float,
    damping_ratio: float | None = None,
    *,
    cand_indices: list[int] | None = None,
    mode_damping_fn: Any = None,
) -> tuple[float, list[tuple[float, float] | tuple[float, float, float]]]:
    """Compute acceleration-weighted structural frequency & secondary PSD modes (B-02).

    Under Klipper input shaping, the max acceleration penalty of a resonant mode at
    frequency f_k with signed nozzle-to-bed modal compliance residue R_k scales as
    w_k = R_k / f_k^2. Secondary PSD amplitudes are normalized by max(R_k) across
    significant modes so soft low-frequency feet-bounce modes with small residues
    cannot saturate internal structural modes to 1.0.

    Each secondary amplitude is scaled by how well the mode resolves from the dominant one
    (``resolved_peak_fraction`` with the mode's own MSE ``damping_ratio`` when supplied, else the
    axis structural ``damping_ratio``), so a neighbour fades in with separation instead of
    switching on. The dominant mode itself is left out because the primary peak already carries it.
    The weighted frequency returned is an average, not a resonance, so modes near it are not
    excluded.

    The 1 % weight cut is deliberately still a hard cut. A fade was tried (0.5-1 %, 0.75-1.25 %,
    0.5-2 % of the top weight) and made things worse: on machines whose top weight is a
    low-frequency mount mode (VzBot 330: 21 Hz) the cut sits on high-residue modes near 200 Hz,
    and passing those through intermediate strengths walked the shaper choice through more types
    (mass sweep: 3 jumps, worst 27 % with the cut; 5 jumps, worst 45 % with the fade).
    """
    use_per_mode = cand_indices is not None and mode_damping_fn is not None and len(cand_indices) == len(rmodes)
    weighted = [
        (f, abs(r), abs(r) / (f * f), cand_indices[i] if use_per_mode else -1)
        for i, (f, r) in enumerate(rmodes)
        if f >= 5.0 and abs(r) > 1e-24
    ]
    if not weighted:
        return fallback_hz, []
    wmax = max(w for _, _, w, _ in weighted)
    if wmax <= 1e-24:
        return fallback_hz, []
    sig = [(f, r, w, ci) for f, r, w, ci in weighted if w >= 0.01 * wmax]
    if not sig:
        return fallback_hz, []
    w_tot = sum(w for _, _, w, _ in sig)
    inv_f2 = sum(w / (f * f) for f, _, w, _ in sig) / max(w_tot, 1e-24)
    eff_hz = 1.0 / math.sqrt(max(inv_f2, 1e-12))

    dom_f, _, _, dom_ci = max(sig, key=lambda item: item[2])
    dom_zeta = float(mode_damping_fn(dom_ci)) if (use_per_mode and dom_ci >= 0) else None
    zeta_ref = (
        max(float(damping_ratio), dom_zeta)
        if (dom_zeta is not None and dom_zeta > 0.0 and damping_ratio is not None)
        else (dom_zeta if (dom_zeta is not None and dom_zeta > 0.0) else damping_ratio)
    )
    r_tot = sum(r for _, r, _, _ in sig)
    sec_modes: list[tuple[float, float] | tuple[float, float, float]] = []
    for f, r, _, ci in sig:
        mode_zeta = float(mode_damping_fn(ci)) if (use_per_mode and ci >= 0) else None
        resolved = resolved_peak_fraction(f - dom_f, dom_f, zeta_ref)
        if resolved > 0.0:
            # Normalize by total significant residue sum(r) so hybridizing one frame mode across N
            # panel-drumming modes conserves total secondary PSD energy instead of inflating by N.
            amp = resolved * min(1.0, math.sqrt(r / max(r_tot, 1e-18)))
            # Mobility resonance amplitude scales as 1/zeta (PSD peak as 1/zeta^2): attenuate
            # heavily damped polymer/panel-dominated modes (mode_zeta > zeta_ref) so peak-normalized
            # _mobility_psd does not turn high-loss clipped panel modes into broad energy mountains.
            if (
                mode_zeta is not None
                and zeta_ref is not None
                and mode_zeta > zeta_ref
                and zeta_ref > 0.0
            ):
                amp *= float(zeta_ref) / float(mode_zeta)
            if mode_zeta is not None and mode_zeta > 0.0:
                sec_modes.append((f, amp, mode_zeta))
            else:
                sec_modes.append((f, amp))
    return eff_hz, sec_modes


def _eval_panel_drum_status(
    phi: np.ndarray,
    m_phi: np.ndarray,
    m_gen: float,
    trans: np.ndarray,
    noz_norm_all: float,
    has_panels: bool,
    panel_indices: list[int],
    non_panel_indices: list[int],
    gantry_indices: list[int],
    free_panel_mask: np.ndarray,
    free_th_mask: np.ndarray,
) -> tuple[bool, float, float, bool]:
    """Classify isolated enclosure panel-drum modes cleanly across both free and pinned solves."""
    if not has_panels:
        return False, 0.0, 1.0, False
    np_max = float(np.max(np.linalg.norm(trans[non_panel_indices], axis=1)))
    gantry_max = (
        float(np.max(np.linalg.norm(trans[gantry_indices], axis=1)))
        if gantry_indices
        else np_max
    )
    phi_p = np.where(free_panel_mask, phi, 0.0)
    ke_panel = float(phi_p @ np.where(free_panel_mask, m_phi, 0.0)) / m_gen
    ke_th_total = max(0.0, float(phi[free_th_mask] @ m_phi[free_th_mask]) / m_gen)
    is_drum = (
        (ke_panel > 0.55 and noz_norm_all < 0.12 and ke_th_total < 0.055)
        or (ke_panel > 0.58 and noz_norm_all < 0.25 and ke_th_total < 0.04)
        or (ke_panel > 0.68 and gantry_max < 0.35 and noz_norm_all < 0.28)
        or (ke_panel > 0.80 and noz_norm_all < 0.28 and ke_th_total < 0.06)
        or (ke_panel > 0.85 and ke_th_total < 0.05)
        or (np_max < 0.25 and gantry_max < 0.20)
    )
    return is_drum, ke_panel, gantry_max, ke_panel > 0.50


def _unresolved_mode_band(freqs_hz: np.ndarray, centre: int, damping_ratio: float) -> np.ndarray:
    """Indices of the modes that a damped response cannot tell apart from mode ``centre``.

    Two resonances closer than the half-power bandwidth ``2 * zeta * f`` merge into one peak. When
    a parameter sweep carries one mode across another, the eigensolver returns arbitrary mixtures
    of the two inside that band, so a label must be read from the band as a whole and never from
    one of its eigenvectors.
    """
    f_c = float(freqs_hz[centre])
    return np.flatnonzero(np.abs(freqs_hz - f_c) <= 2.0 * damping_ratio * f_c)


def _resonance_pooled_residues(
    freqs_hz: np.ndarray,
    moving_part_motion: np.ndarray,
    residues: np.ndarray,
    damping_ratio: float,
) -> np.ndarray:
    """Receptance residue per mode, with a shared resonance counted once at its main member.

    When a local mode that does not move the nozzle (a panel drum mode) is tuned onto a structural
    mode ``g``, the two eigenvectors become ``sin(t) g + cos(t) d`` and ``cos(t) g - sin(t) d`` and
    the structural mode's nozzle residue is shared between them as ``sin(t)^2`` and ``cos(t)^2``.
    The sum is the residue of the one structural resonance; either share alone understates it, and
    a test of the form "residue below x % of the largest" then drops both hybrids at once.

    Hybrids of one structural mode move the gantry, toolhead and bed in the same shape. Modes
    inside one unresolved band (``_unresolved_mode_band``) whose motion over those nodes
    (``moving_part_motion``, one row per mode) has a modal assurance criterion of at least 0.9,
    the usual same-mode limit, are one resonance. Its whole residue is given to the member that
    holds the largest share, and the other members keep their own, so the resonance is reported
    once. Where a hybrid partner drops below the 0.9 limit it holds almost none of the structural
    mode, so the residue it stops contributing is negligible.
    """
    own = np.asarray(residues, dtype=float)
    n_modes = own.shape[0]
    if n_modes < 2 or moving_part_motion.size == 0:
        return own.copy()
    freqs = np.asarray(freqs_hz, dtype=float)
    gram = moving_part_motion @ moving_part_motion.T
    norm2 = np.diag(gram)
    valid = (freqs > 0.0) & (norm2 > 1e-30)
    in_band = np.abs(freqs[None, :] - freqs[:, None]) <= 2.0 * damping_ratio * freqs[:, None]
    partner = in_band & (gram**2 >= 0.9 * np.outer(norm2, norm2)) & valid[:, None] & valid[None, :]
    np.fill_diagonal(partner, False)
    order = np.arange(n_modes)
    beats = (own[:, None] > own[None, :]) | (
        (own[:, None] == own[None, :]) & (order[:, None] < order[None, :])
    )
    is_main = np.all(beats | ~partner, axis=1) & np.any(partner, axis=1)
    return own + np.where(is_main, partner @ own, 0.0)


def _panel_drum_frequency_hz(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    m_ff: np.ndarray,
    free_dofs: list[int],
    n_dof: int,
    free_panel_mask: np.ndarray,
    shell_blocks: list[tuple[list[int], np.ndarray, np.ndarray]],
    damping_ratio: float,
) -> float:
    """Lowest enclosure-panel drum frequency [Hz], or 0.0 when the scanned band holds none.

    A drum mode is a resonance of the panels themselves: over one cycle most of its mechanical
    energy sits in the panel shells. For a mass-normalised mode that share is
    ``(T_panel + U_shell) / 2``, the kinetic energy of the panel nodes plus the strain energy of
    the shell elements. Kinetic energy alone is not enough: panels riding on a frame mode carry
    kinetic energy without bending, and so do panels bouncing as rigid masses on the extrusions.

    Where the drum mode sits within one half-power bandwidth of a gantry or toolhead mode the
    eigenvectors are mixtures (see ``_unresolved_mode_band``). Inside each band the share operator
    is diagonalised, the combinations holding more than half their energy in the panels are kept,
    and their frequencies are the Rayleigh-Ritz values of that subspace. A band's answer is only
    accepted within half a bandwidth of its centre, so every mode it could be mixed with was in
    the band. The result follows the drum mode through a crossing instead of jumping to the next
    panel-heavy mode.
    """
    lam = np.maximum(np.asarray(eigvals, dtype=float), 0.0)
    n_modes = lam.shape[0]
    if n_modes == 0 or not shell_blocks or not bool(np.any(free_panel_mask)):
        return 0.0
    freqs = np.sqrt(lam) / (2.0 * math.pi)

    # Kinetic energy operator of the panel nodes in modal coordinates (modes are M-orthonormal)
    phi_p = eigvecs[free_panel_mask, :]
    t_op = phi_p.T @ (m_ff[free_panel_mask] @ eigvecs)
    t_op = 0.5 * (t_op + t_op.T)

    # Strain energy operator of the shell elements: sum over elements of Phi_e^T K_e Phi_e
    full = np.zeros((n_dof, n_modes), dtype=float)
    full[np.asarray(free_dofs), :] = eigvecs
    dofs_e = np.asarray([blk[0] for blk in shell_blocks], dtype=int)
    k_e = np.asarray([blk[1] for blk in shell_blocks], dtype=float)
    phi_e = full[dofs_e]
    u_op = np.einsum("eim,ein->mn", phi_e, k_e @ phi_e, optimize=True)
    u_op = 0.5 * (u_op + u_op.T)

    inv_omega = np.where(lam > 1.0, 1.0 / np.sqrt(np.maximum(lam, 1e-30)), 0.0)
    share_op = 0.5 * (t_op + u_op * np.outer(inv_omega, inv_omega))

    for centre in range(n_modes):
        if lam[centre] <= 1.0:
            continue
        band = _unresolved_mode_band(freqs, centre, damping_ratio)
        band = band[lam[band] > 1.0]
        share, vecs = np.linalg.eigh(share_op[np.ix_(band, band)])
        keep = share > 0.5
        if not bool(np.any(keep)):
            continue
        v_drum = vecs[:, keep]
        ritz = np.linalg.eigvalsh(v_drum.T @ (lam[band][:, None] * v_drum))
        for lam_r in ritz:
            f_r = math.sqrt(max(float(lam_r), 0.0)) / (2.0 * math.pi)
            if abs(f_r - float(freqs[centre])) <= damping_ratio * float(freqs[centre]):
                return f_r
    return 0.0


def _toolhead_tilt_frequency_hz(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    m_ff: np.ndarray,
    free_dofs: list[int],
    n_dof: int,
    node_positions_m: list[np.ndarray],
    toolhead_node_indices: list[int],
    damping_ratio: float,
    mount_mode_mask: np.ndarray | None = None,
    solve_k_ff: Any = None,
) -> float | None:
    """Frequency [Hz] of the resonance that dominates the toolhead's tilt response.

    The nozzle swings relative to the carriage when the toolhead assembly (carriage, body, hotend,
    nozzle) rotates about a horizontal axis: pitch about X, roll about Y. For each axis the rigid
    rotation of the toolhead nodes about their centre of mass is the pattern ``r`` (rotation about
    any point, made M-orthogonal to the three rigid translations, so a mode in which the toolhead
    only rides along with the gantry scores zero). Mode ``k`` carries the share
    ``g_k = (phi_k^T M r)^2 / (r^T M r)`` of the toolhead's tilt inertia (the shares of a complete
    mode set sum to 1) and adds ``g_k / lambda_k`` to its static tilt compliance, which is also its
    peak height in the tilt receptance at equal damping. The pitch-twist mode is the tallest of
    those peaks.

    Modes within one half-power bandwidth of that peak are one resonance
    (``_unresolved_mode_band``); the reported frequency is the Rayleigh quotient of the projection
    of ``r`` onto the band, ``sum(g_k lambda_k) / sum(g_k)``.

    An axis only counts when the scan proves it: the modes above the scanned band hold the
    remaining inertia share ``1 - sum(g_k)`` at eigenvalues above the last scanned one, so none of
    them can exceed ``(1 - sum(g_k)) / lambda_max``. A peak below that bound is discarded (a stiff
    mount puts the roll resonance above the scan and leaves only round-off in it). Rigid-body
    modes of the whole printer on its feet or suspension (``mount_mode_mask``) rotate the toolhead
    with everything else and are not candidates.

    The lower of the pitch and roll answers is returned, or ``None`` when neither axis is
    resolved or the toolhead has no rotational inertia to project (a single point mass).
    """
    lam = np.maximum(np.asarray(eigvals, dtype=float), 0.0)
    if lam.shape[0] == 0 or not toolhead_node_indices:
        return None
    freqs = np.sqrt(lam) / (2.0 * math.pi)
    free = np.asarray(free_dofs)
    th = np.asarray(toolhead_node_indices, dtype=int)
    pos = np.asarray([node_positions_m[i] for i in toolhead_node_indices], dtype=float)
    rel = pos - pos.mean(axis=0)

    trans = np.zeros((n_dof, 3), dtype=float)
    for axis in range(3):
        trans[6 * th + axis, axis] = 1.0
    trans_f = trans[free]
    m_trans = m_ff @ trans_f
    gram = trans_f.T @ m_trans

    best: float | None = None
    for axis in (0, 1):
        omega = np.zeros(3, dtype=float)
        omega[axis] = 1.0
        rot = np.zeros(n_dof, dtype=float)
        lever = np.cross(omega, rel)
        for comp in range(3):
            rot[6 * th + comp] = lever[:, comp]
        rot[6 * th + 3 + axis] = 1.0
        r_f = rot[free]
        coeff = np.linalg.lstsq(gram, m_trans.T @ r_f, rcond=None)[0]
        r_f = r_f - trans_f @ coeff
        m_r = m_ff @ r_f
        inertia = float(r_f @ m_r)
        if inertia <= 1e-10:
            continue
        g = (eigvecs.T @ m_r) ** 2 / inertia
        eligible = lam > 1.0
        if mount_mode_mask is not None:
            eligible &= ~mount_mode_mask
        residue = np.where(eligible, g / np.maximum(lam, 1e-30), 0.0)
        peak = int(np.argmax(residue))
        res_band = 0.0
        f_band: float | None = None
        if residue[peak] > 0.0:
            band = _unresolved_mode_band(freqs, peak, damping_ratio)
            band = band[eligible[band]]
            g_band = g[band]
            res_band = float(np.sum(residue[band]))
            f_band = math.sqrt(float(g_band @ lam[band]) / float(np.sum(g_band))) / (2.0 * math.pi)
        unscanned_bound = max(0.0, 1.0 - float(np.sum(g))) / max(float(lam[-1]), 1e-30)
        if f_band is not None and res_band >= unscanned_bound:
            f_axis = f_band
        elif solve_k_ff is not None and float(lam[0]) > 1.0:
            try:
                u_r = np.asarray(solve_k_ff(m_r), dtype=float)
            except (np.linalg.LinAlgError, RuntimeError):
                continue
            total_res = float(m_r @ u_r) / inertia
            scanned_res_all = float(np.sum(g / np.maximum(lam, 1e-30)))
            res_unscanned = max(0.0, total_res - scanned_res_all)
            g_unscanned = max(0.0, 1.0 - float(np.sum(g)))
            if f_band is not None and float(np.sum(g_band)) >= 0.05 and res_band >= res_unscanned:
                f_axis = f_band
            elif res_unscanned > 0.0 and g_unscanned > 1e-4:
                lam_eff = max(g_unscanned / res_unscanned, float(lam[-1]))
                f_axis = math.sqrt(lam_eff) / (2.0 * math.pi)
            else:
                continue
        else:
            continue
        best = f_axis if best is None else min(best, f_axis)
    return best


# Mount (feet / suspension-line) rigid-body modes: a mode counts as a mount mode when at least
# this share of its strain energy sits in the mount springs.
MOUNT_MODE_STRAIN_SHARE = 0.50
# Mount modes below the Klipper resonance-test band are reported in `mounting_dynamics` only.
MOUNT_MODE_BAND_FLOOR_HZ = 5.0
# Cap on the reduced-mass correction m * A_dyn (keeps the reduced moving mass >= 45% of m).
_MOUNT_MASS_RATIO_CAP = 0.55


def mount_decoupling_factor(freq_ratio: float) -> float:
    """Inertial decoupling ``d(r) = r^4 / (1 + r^4)`` of a mount mode at ``r = f / f_mount``.

    A mount mode far above the frequency of interest (``r << 1``) acts as a quasi-static
    spring (``d -> 0``: its static residue is kept). Far below it (``r >> 1``) the frame is
    inertially free of the mount (``d -> 1``: the static residue is dropped and the frame
    recoils as a free mass). The quartic form is the regularised limit of the undamped modal
    receptance factor ``1 / (1 - r^2)`` with the resonance singularity at ``r = 1`` removed,
    because the mount mode itself is drawn as its own peak on the shaper graph.
    """
    r = max(float(freq_ratio), 0.0)
    r4 = r**4
    return r4 / (1.0 + r4)


def _solve_grounded_base_displacements(
    assembly: AssemblyModel,
    node_idx: dict[str, int],
    K_ff: np.ndarray,
    lu_solver: Any,
    free_dofs: list[int],
    u_x_stat: np.ndarray,
    u_y_stat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Static displacements with the printer's base mount corners rigidly grounded (exact Schur complement).

    Reuses the already-factored ``lu_solver`` (or one batched dense solve for small systems) to
    enforce ``u[S] = 0`` at the base corner DOFs ``S`` in <1 ms with zero extra matrix assembly.
    """
    base_ids = list(getattr(assembly, "mount_base_node_ids", None) or ())
    if base_ids:
        base_idxs = sorted({node_idx[bid] for bid in base_ids if bid in node_idx})
    else:
        feet_sp = [sp for sp in assembly.fastener_springs if sp.bay == "feet"]
        if assembly.spec.frame.feet_type != "suspended_lines" and feet_sp:
            base_idxs = sorted({node_idx[sp.frame_node_id] for sp in feet_sp if sp.frame_node_id in node_idx})
        else:
            cand = [
                i
                for i, n in enumerate(assembly.nodes)
                if n.role in ("frame", "foot", "tower") and not n.fixed
            ]
            if not cand:
                return None
            z_min = min(float(assembly.nodes[i].position_m[2]) for i in cand)
            base_idxs = [i for i in cand if float(assembly.nodes[i].position_m[2]) <= z_min + 2e-3]
    if not base_idxs:
        return None

    g_to_f = {int(g): fi for fi, g in enumerate(free_dofs)}
    s_idx = [g_to_f[6 * bi + d] for bi in base_idxs for d in range(6) if (6 * bi + d) in g_to_f]
    if not s_idx:
        return None

    n_free = len(free_dofs)
    n_s = len(s_idx)
    if lu_solver is not None:
        Z = np.empty((n_free, n_s), dtype=float)
        e_col = np.zeros(n_free, dtype=float)
        for col, si in enumerate(s_idx):
            e_col[si] = 1.0
            Z[:, col] = lu_solver.solve(e_col)
            e_col[si] = 0.0
    else:
        E_s = np.zeros((n_free, n_s), dtype=float)
        for col, si in enumerate(s_idx):
            E_s[si, col] = 1.0
        Z = np.linalg.solve(K_ff, E_s)

    G = Z[s_idx, :]
    rhs_xy = np.column_stack((u_x_stat[s_idx], u_y_stat[s_idx]))
    try:
        lam_xy = np.linalg.solve(G, rhs_xy)
    except np.linalg.LinAlgError:
        lam_xy, *_ = np.linalg.lstsq(G, rhs_xy, rcond=None)
    u_x_fixed = u_x_stat - Z @ lam_xy[:, 0]
    u_y_fixed = u_y_stat - Z @ lam_xy[:, 1]
    return u_x_fixed, u_y_fixed


def solve_mount_coupled_axis(
    mount_modes: list[dict],
    axis: str,
    c_static_m_per_n: float,
    c_drive_m_per_n: float,
    m_moving_kg: float,
    residue_key: str | None = None,
    allow_negative_mount_residues: bool = False,
    c_floor_m_per_n: float | None = None,
) -> dict[str, float]:
    """Couple one drive axis to the mount's rigid-body modes (modal receptance, fixed point).

    The FE static nozzle-to-bed compliance on compliant mounts is the complete modal sum
    ``c_static = sum_k R_k``. Mount modes below the axis resonance do not respond
    quasi-statically there, so their residues are removed in proportion to ``d(r_k)``
    (inertia relief), and the frame they release recoils against the moving mass:

        c_dyn  = c_static - sum_mount R_k d(r_k)
        A_dyn  = sum_mount A_k d(r_k)          A_k = (phi_k^T F)^2 / m_gen,k   [1/kg]
        m_red  = m (1 - m A_dyn)               (two-body reduced mass: 1 + m/M_f = 1/(1 - m A))
        f      = 1 / (2 pi sqrt(m_red (c_dyn + c_drive)))

    For top-hung suspension lines (``allow_negative_mount_residues=True``), pure rigid-body
    pendulum sway/rocking modes have ``R_k < 0`` because the bottom bed swings farther than the
    top-hung nozzle; subtracting those negative residues restores the true free-free elastic
    compliance ``c_dyn > c_static``. Solved by fixed-point iteration on ``r_k = f / f_k``.
    With no mount modes this returns the static chain unchanged.
    """
    key_r = residue_key or f"r_{axis.lower()}"
    key_a = f"a_{axis.lower()}"
    c_static = max(float(c_static_m_per_n), 1e-12)
    c_drv = max(float(c_drive_m_per_n), 0.0)
    m = max(float(m_moving_kg), 1e-6)
    two_pi = 2.0 * math.pi
    f_static = 1.0 / (two_pi * math.sqrt(max(m * (c_static + c_drv), 1e-18)))
    if not mount_modes:
        return {
            "c_dyn_m_per_n": c_static,
            "m_reduced_kg": m,
            "freq_hz": f_static,
            "freq_static_hz": f_static,
            "mass_ratio": 0.0,
            "inertance_1_per_kg": 0.0,
            "retained_mount_compliance_m_per_n": 0.0,
            "inertia_relief_weight": 0.0,
        }

    f = f_static
    c_dyn = c_static
    m_red = m
    a_dyn = 0.0
    retained = 0.0
    for _ in range(8):
        removed = 0.0
        a_dyn = 0.0
        retained = 0.0
        for mm in mount_modes:
            f_k = max(float(mm["freq_hz"]), 1e-3)
            d = mount_decoupling_factor(f / f_k)
            r_k = float(mm.get(key_r, 0.0))
            # For bottom-mounted feet, only remove positive mount-rocking compliance (0 < r_k <= c_static)
            # so cantilevered-bed hybridization (r_k < 0 paired with an elastic bed mode) is not corrupted.
            # For top-hung suspension lines, pure rigid-body mount modes (u_feet_share >= 0.85) legitimately
            # have r_k < 0 and must be subtracted to recover the true free-free elastic compliance.
            is_pure_mount = float(mm.get("u_feet_share", 1.0)) >= 0.85
            if (0.0 < r_k <= c_static) or (allow_negative_mount_residues and is_pure_mount and r_k < 0.0):
                removed += r_k * d
                if r_k > 0.0:
                    retained += r_k * (1.0 - d)
            a_dyn += float(mm.get(key_a, 0.0)) * d
        if allow_negative_mount_residues:
            c_dyn = max(c_static - removed, 0.05 * c_static)
        else:
            c_dyn = min(max(c_static - removed, 0.05 * c_static), c_static)
        # Compliant feet/bench/lines can remove static foot-lift warping or top-line short-circuit
        # artifacts, but cannot make an unbraced frame elastically stiffer than the identical frame
        # with its base corners rigidly grounded (prevents hybridized bare-frame racking compliance
        # from being deleted when low-Hz mount modes mix with weak unbraced columns).
        if c_floor_m_per_n is not None:
            c_dyn = max(c_dyn, float(c_floor_m_per_n))
        mass_ratio = min(max(m * a_dyn, 0.0), _MOUNT_MASS_RATIO_CAP)
        m_red = m * (1.0 - mass_ratio)
        f_new = 1.0 / (two_pi * math.sqrt(max(m_red * (c_dyn + c_drv), 1e-18)))
        if abs(f_new - f) <= 1e-4 * max(f, 1.0):
            f = f_new
            break
        f = 0.5 * (f + f_new)
    a_tot_axis = sum(max(float(mm.get(key_a, 0.0)), 0.0) for mm in mount_modes)
    d_bar = (
        min(
            1.0,
            max(
                0.0,
                sum(
                    max(float(mm.get(key_a, 0.0)), 0.0)
                    * mount_decoupling_factor(f / max(float(mm["freq_hz"]), 1e-3))
                    for mm in mount_modes
                )
                / a_tot_axis,
            ),
        )
        if a_tot_axis > 1e-18
        else 0.0
    )
    return {
        "c_dyn_m_per_n": c_dyn,
        "m_reduced_kg": m_red,
        "freq_hz": f,
        "freq_static_hz": f_static,
        "mass_ratio": min(max(m * a_dyn, 0.0), _MOUNT_MASS_RATIO_CAP),
        "inertance_1_per_kg": a_dyn,
        "retained_mount_compliance_m_per_n": max(retained, 0.0),
        "inertia_relief_weight": d_bar,
    }


def compute_mount_coupled_damping(
    mount_modes: list[dict],
    axis: str,
    freq_hz: float,
    m_moving_kg: float,
    zeta_base: float,
    mass_ratio_total: float = 0.0,
) -> dict[str, float]:
    """Coupled hysteretic damping added to an axis drive mode by rigid-body mount modes.

    From the exact two-body complex-stiffness characteristic equation using FE mount inertances
    ``A_k = (phi_k^T F)^2 / m_gen,k`` and per-mode MSE damping ``zeta_m,k``, each mount mode at
    frequency ratio ``r_k = f_drive / f_k`` carries strain-energy share ``u_m,k`` in the coupled
    drive resonance:

        mu_k    = m A_k / (1 - m A_dyn)
        alpha_k = mu_k r_k^2 / ((r_k^2 - 1)^2 + (2 (zeta_m,k - zeta_0))^2 + mu_k r_k^2)
        u_m,k   = alpha_k / (1 + sum_j alpha_j)
        delta_z = sum_k u_m,k (zeta_m,k - zeta_0)

    Limits:
      - Decoupled soft mounts (``r_k >> 1``): ``u_m,k ~ mu_k / r_k^2 -> 0``.
      - Very stiff mounts (``r_k << 1``): ``u_m,k ~ mu_k r_k^2 -> 0`` (converges to ``rigid_bolted``).
      - Coincident mount (``r_k = 1``): ``u_m -> 1/2``, bounding ``zeta_eff`` cleanly as a convex
        combination of ``zeta_0`` and ``zeta_m,k`` without a resonance singularity.
    """
    if not mount_modes or freq_hz <= 0.0 or m_moving_kg <= 0.0:
        return {"delta_zeta": 0.0, "mount_energy_share": 0.0, "mount_zeta_eff": 0.0}
    key_a = f"a_{axis.lower()}"
    f_d = float(freq_hz)
    m_mov = float(m_moving_kg)
    z0 = max(float(zeta_base), 1e-4)
    denom_recoil = max(1.0 - min(max(float(mass_ratio_total), 0.0), _MOUNT_MASS_RATIO_CAP), 0.1)
    terms: list[tuple[float, float]] = []
    for mm in mount_modes:
        a_k = max(float(mm.get(key_a, 0.0)), 0.0)
        if a_k <= 1e-18:
            continue
        f_k = max(float(mm["freq_hz"]), 1e-3)
        z_mk = max(float(mm.get("mode_zeta", 0.05)), 1e-4)
        r = f_d / f_k
        r2 = r * r
        mu_k = (m_mov * a_k) / denom_recoil
        denom = (r2 - 1.0) ** 2 + (2.0 * (z_mk - z0)) ** 2 + mu_k * r2
        alpha_k = (mu_k * r2) / max(denom, 1e-12)
        terms.append((alpha_k, z_mk))
    alpha_tot = sum(a for a, _ in terms)
    if alpha_tot <= 0.0:
        return {"delta_zeta": 0.0, "mount_energy_share": 0.0, "mount_zeta_eff": 0.0}
    inv_norm = 1.0 / (1.0 + alpha_tot)
    u_tot = alpha_tot * inv_norm
    delta_zeta = sum((a * inv_norm) * (z_mk - z0) for a, z_mk in terms)
    z_m_eff = sum((a * inv_norm) * z_mk for a, z_mk in terms) / max(u_tot, 1e-18)
    return {
        "delta_zeta": float(delta_zeta),
        "mount_energy_share": float(u_tot),
        "mount_zeta_eff": float(z_m_eff),
    }


def solve_corexy_cross_axis_coupling(
    k_x_n_m: float,
    k_y_n_m: float,
    m_x_kg: float,
    m_y_kg: float,
    coupling: float,
) -> dict[str, float]:
    """Exact 2-DOF X/Y eigenproblem of a CoreXY whose A and B belt loops differ in stiffness.

    With the motors holding, belt A stretches by ``x + y`` and belt B by ``x - y``, so
    ``V = k_A (x + y)^2 / 2 + k_B (x - y)^2 / 2`` and

        K = [[k_A + k_B, k_A - k_B], [k_A - k_B, k_A + k_B]],   M = diag(m_x, m_y).

    Written per axis: ``K = [[k_x, c], [c, k_y]]`` with ``c = coupling * sqrt(k_x k_y)`` and
    ``coupling = (k_A - k_B) / (k_A + k_B)`` for a belt-only drive. Matched belts (c = 0) leave
    X and Y uncoupled; any mismatch puts each axis' resonance into the other axis' graph.
    Returns the X- and Y-dominant coupled frequencies and the cross peak of each graph as
    ``sqrt`` of its receptance-residue ratio to that graph's own main peak.
    """
    kx = max(float(k_x_n_m), 1e-6)
    ky = max(float(k_y_n_m), 1e-6)
    mx = max(float(m_x_kg), 1e-9)
    my = max(float(m_y_kg), 1e-9)
    c = max(-0.999, min(0.999, float(coupling))) * math.sqrt(kx * ky)
    two_pi = 2.0 * math.pi
    wx2, wy2 = kx / mx, ky / my
    # det([[kx - w mx, c], [c, ky - w my]]) = 0  ->  w^2 - (wx2 + wy2) w + wx2 wy2 - c^2/(mx my) = 0
    b_q = wx2 + wy2
    disc = math.sqrt(max((wx2 - wy2) ** 2 + 4.0 * c * c / (mx * my), 0.0))
    lam = (0.5 * (b_q - disc), 0.5 * (b_q + disc))
    modes = []
    for lam_j in lam:
        lam_j = max(lam_j, 1e-12)
        # Eigenvector from the better-conditioned row
        if abs(kx - lam_j * mx) >= abs(ky - lam_j * my):
            vec = (-c, kx - lam_j * mx)
        else:
            vec = (ky - lam_j * my, -c)
        if abs(vec[0]) + abs(vec[1]) < 1e-30:
            vec = (1.0, 0.0) if abs(wx2 - lam_j) <= abs(wy2 - lam_j) else (0.0, 1.0)
        m_gen = mx * vec[0] ** 2 + my * vec[1] ** 2
        modes.append(
            {
                "lam": lam_j,
                "res_x": vec[0] ** 2 / (m_gen * lam_j),
                "res_y": vec[1] ** 2 / (m_gen * lam_j),
                "x_share": mx * vec[0] ** 2 / m_gen,
            }
        )
    x_dom, y_dom = (modes[0], modes[1]) if modes[0]["x_share"] >= modes[1]["x_share"] else (modes[1], modes[0])
    return {
        "f_x_hz": math.sqrt(x_dom["lam"]) / two_pi,
        "f_y_hz": math.sqrt(y_dom["lam"]) / two_pi,
        "f_x_uncoupled_hz": math.sqrt(wx2) / two_pi,
        "f_y_uncoupled_hz": math.sqrt(wy2) / two_pi,
        # Y-dominant mode seen on the X graph, and X-dominant mode seen on the Y graph
        "cross_peak_in_x": math.sqrt(min(1.0, y_dom["res_x"] / max(x_dom["res_x"], 1e-30))),
        "cross_peak_in_y": math.sqrt(min(1.0, x_dom["res_y"] / max(y_dom["res_y"], 1e-30))),
        # The same cross peaks as peak acceleration ratios (accelerance residue = res * lambda)
        "cross_accel_in_x": (y_dom["res_x"] * y_dom["lam"]) / max(x_dom["res_x"] * x_dom["lam"], 1e-30),
        "cross_accel_in_y": (x_dom["res_y"] * x_dom["lam"]) / max(y_dom["res_y"] * y_dom["lam"], 1e-30),
    }


def _belt_tension_state(assembly: AssemblyModel) -> dict:
    """Operating belt tension, pluck frequencies, and CoreXY A/B loop stiffness mismatch."""
    spec = assembly.spec
    belt = spec.gantry.belt
    t_installed = float(belt.pretension_n)
    t_op = belt_operating_pretension_n(spec)
    mu = max(float(belt.linear_mass_kg_m), 1e-6)

    def _pluck_hz(tension_n: float) -> float:
        return (1.0 / (2.0 * 0.150)) * math.sqrt(max(tension_n, 0.0) / mu)

    eff_mismatch = float(spec.effective_belt_tension_mismatch_pct)
    rack_mm = float(getattr(spec.issues, "gantry_racking_mm", 0.0))
    if spec.architecture == "corexy" and rack_mm > 0.0:
        eff_mismatch = min(60.0, eff_mismatch + 2.5 * rack_mm)
    out: dict = {
        "installed_pretension_n": round(t_installed, 2),
        "operating_pretension_n": round(t_op, 2),
        "thermal_tension_delta_n": round(belt_thermal_tension_delta_n(spec), 2),
        "pretension_set_temp_c": belt.pretension_set_temp_c,
        "pluck_hz_150mm_installed": round(_pluck_hz(t_installed), 1),
        "pluck_hz_150mm_operating": round(_pluck_hz(t_op), 1),
        "tension_mismatch_pct": round(eff_mismatch, 2),
        "coupling_kappa": 0.0,
    }
    p = eff_mismatch
    if spec.architecture == "corexy" and p > 0.0:
        belt_a = operating_belt(spec, 1.0 + p / 200.0)
        belt_b = operating_belt(spec, 1.0 - p / 200.0)
        k_a = float(
            compute_drive_stiffness_details_n_per_m(assembly, "X", belt_override=belt_a)[
                "k_belt_subsystem_n_m"
            ]
        )
        k_b = float(
            compute_drive_stiffness_details_n_per_m(assembly, "X", belt_override=belt_b)[
                "k_belt_subsystem_n_m"
            ]
        )
        out.update(
            {
                "tension_a_n": round(float(belt_a.pretension_n), 2),
                "tension_b_n": round(float(belt_b.pretension_n), 2),
                "pluck_hz_150mm_a": round(_pluck_hz(float(belt_a.pretension_n)), 1),
                "pluck_hz_150mm_b": round(_pluck_hz(float(belt_b.pretension_n)), 1),
                "k_belt_a_n_per_mm": round(k_a * 1e-3, 2),
                "k_belt_b_n_per_mm": round(k_b * 1e-3, 2),
                "coupling_kappa": (k_a - k_b) / max(k_a + k_b, 1e-9),
            }
        )
    return out


def _merge_psd_modes(
    base: list[tuple[float, float] | tuple[float, float, float]],
    extra: list[tuple[float, float] | tuple[float, float, float]],
) -> list[tuple[float, float] | tuple[float, float, float]]:
    """Merge extra ``(freq_hz, relative_peak[, damping_ratio])`` PSD modes, keeping the taller of peaks within 3 Hz."""
    merged = list(base)
    for entry in extra:
        f_e, p_e = float(entry[0]), float(entry[1])
        z_e = float(entry[2]) if len(entry) >= 3 else None
        for i, existing in enumerate(merged):
            f_b, p_b = float(existing[0]), float(existing[1])
            z_b = float(existing[2]) if len(existing) >= 3 else None
            if abs(f_b - f_e) < 3.0:
                if p_e > p_b:
                    if z_e is not None:
                        merged[i] = (f_b, p_e, z_e)
                    elif z_b is not None:
                        merged[i] = (f_b, p_e, z_b)
                    else:
                        merged[i] = (f_b, p_e)
                break
        else:
            merged.append(entry)
    return merged


def _classify_mount_mode(p_frac_xyz: tuple[float, float, float], rot_mean: np.ndarray) -> str:
    """Label a rigid-body mount mode from its translational effective-mass fractions."""
    px, py, pz = p_frac_xyz
    best = max(px, py, pz)
    if best >= 0.45:
        if best == pz:
            return "bounce_z"
        return "sway_x" if best == px else "sway_y"
    ax = int(np.argmax(np.abs(rot_mean))) if float(np.linalg.norm(rot_mean)) > 1e-12 else 2
    return ("rock_about_x", "rock_about_y", "yaw")[ax]


_MOUNT_MODE_LABELS = {
    "sway_x": "Whole-printer X sway",
    "sway_y": "Whole-printer Y sway",
    "bounce_z": "Whole-printer vertical bounce",
    "rock_about_x": "Whole-printer rocking (front-back tilt)",
    "rock_about_y": "Whole-printer rocking (left-right tilt)",
    "yaw": "Whole-printer yaw twist",
}


def _build_mounting_dynamics(
    assembly: AssemblyModel,
    feet_cfg: dict,
    mount_modes: list[dict],
    total_mass_kg: float,
    axis_x: dict[str, float],
    axis_y: dict[str, float],
    m_x_kg: float,
    m_y_kg: float,
    freq_x_hz: float = 60.0,
    freq_y_hz: float = 60.0,
) -> dict:
    """Assemble the user-facing mount report: rigid-body modes, recoil, transmissibility, stability, and suspension safety."""
    from printsim.fea.components import (
        compute_mount_stability_margins,
        compute_mount_transmissibility,
        isolator_loss_factor_at_freq,
    )

    spec = assembly.spec
    is_suspended = bool(feet_cfg.get("is_suspended", False))
    mount_zeta_val = float(feet_cfg.get("mount_damping_ratio", 0.05))
    mount_eta_val = float(feet_cfg.get("loss_factor", 2.0 * mount_zeta_val))
    n_feet = max(len([sp for sp in assembly.fastener_springs if sp.bay == "feet"]), 1)
    preload_k_scale = float(getattr(assembly, "foot_preload_stiffness_scale", 1.0))
    preload_l_scale = float(getattr(assembly, "foot_preload_loss_scale", 1.0))
    f_drive_ref = 0.5 * (max(float(freq_x_hz), 5.0) + max(float(freq_y_hz), 5.0))
    eta_at_drive = float(isolator_loss_factor_at_freq(feet_cfg, f_drive_ref)) * preload_l_scale
    trans = compute_mount_transmissibility(
        feet_cfg,
        total_mass_kg=total_mass_kg,
        n_feet=n_feet,
        freq_x_hz=freq_x_hz,
        freq_y_hz=freq_y_hz,
        preload_stiffness_scale=preload_k_scale,
        preload_loss_scale=preload_l_scale,
    )

    def _mode_label(mm: dict) -> str:
        base_lbl = _MOUNT_MODE_LABELS.get(mm["kind"], mm["kind"])
        src = str(mm.get("source", "feet"))
        if src == "bench":
            return base_lbl.replace("Whole-printer", "Bench")
        if src == "coupled":
            return f"{base_lbl} (on bench)"
        return base_lbl

    pure_mount_modes = [mm for mm in mount_modes if not mm.get("recoil_only")]
    rb_modes = [
        {
            "frequency_hz": round(float(mm["freq_hz"]), 3),
            "kind": mm["kind"],
            "source": str(mm.get("source", "feet")),
            "label": _mode_label(mm),
            "mount_strain_share_pct": round(100.0 * float(mm["u_feet_share"]), 1),
            "damping_ratio": round(float(mm.get("mode_zeta", mount_zeta_val)), 4),
            "in_shaper_band": bool(float(mm["freq_hz"]) >= MOUNT_MODE_BAND_FLOOR_HZ),
            # Peak height a toolhead accelerometer reads for this whole-printer mode, relative
            # to the axis' main resonance peak (absolute motion; nozzle and bed move together).
            "adxl_peak_ratio_x": round(float(mm.get("adxl_x", 0.0)), 3),
            "adxl_peak_ratio_y": round(float(mm.get("adxl_y", 0.0)), 3),
        }
        for mm in sorted(pure_mount_modes, key=lambda item: float(item["freq_hz"]))
    ]

    def _axis_block(sol: dict[str, float], m_kg: float) -> dict:
        ratio = float(sol["mass_ratio"])
        return {
            "moving_mass_kg": round(float(m_kg), 4),
            "reduced_moving_mass_kg": round(float(sol["m_reduced_kg"]), 4),
            # Frame recoil per unit of toolhead travel relative to the frame (momentum balance)
            "frame_recoil_ratio": round(ratio, 4),
            "frame_recoil_um_per_mm": round(1e3 * ratio, 1),
            # Drive-resonance rise from the frame recoiling as a free body: 1 / sqrt(1 - m A)
            "recoil_freq_gain_pct": round(100.0 * (1.0 / math.sqrt(max(1.0 - ratio, 1e-6)) - 1.0), 2),
            "retained_mount_compliance_um_per_n": round(
                float(sol["retained_mount_compliance_m_per_n"]) * 1e6, 4
            ),
            "coupled_damping_delta": round(float(sol.get("coupled_damping_delta", 0.0)), 5),
            "mount_energy_share_pct": round(100.0 * float(sol.get("mount_energy_share", 0.0)), 2),
        }

    sway = [float(mm["freq_hz"]) for mm in mount_modes if mm["kind"] in ("sway_x", "sway_y")]
    lowest_sway_val = round(min(sway), 3) if sway else None

    # Base footprint spans & moving-mass elevation for lateral slip ("walking") & dynamic tipping checks
    foot_pos = [n.position_m for n in assembly.nodes if n.role == "foot"]
    if len(foot_pos) >= 2:
        xs_f = [float(p[0]) for p in foot_pos]
        ys_f = [float(p[1]) for p in foot_pos]
        z_base = min(float(p[2]) for p in foot_pos)
        span_x_m = max(max(xs_f) - min(xs_f), float(spec.frame.width_mm) * 0.5e-3)
        span_y_m = max(max(ys_f) - min(ys_f), float(spec.frame.depth_mm) * 0.5e-3)
    else:
        z_base = 0.0
        span_x_m = max(float(spec.frame.width_mm) * 1e-3, 0.15)
        span_y_m = max(float(spec.frame.depth_mm) * 1e-3, 0.15)
    nmap = assembly.node_map
    th_node = nmap.get(assembly.toolhead_node_id)
    bed_node = nmap.get(assembly.bed_node_id) if assembly.bed_node_id else None
    z_th = max(float(th_node.position_m[2]) - z_base, 0.08) if th_node is not None else float(spec.frame.height_mm) * 0.6e-3
    z_y_mov = (
        max(float(bed_node.position_m[2]) - z_base, 0.06)
        if (spec.architecture == "cartesian_bedslinger" and bed_node is not None)
        else z_th
    )
    stability = compute_mount_stability_margins(
        feet_cfg,
        total_mass_kg=total_mass_kg,
        m_x_kg=m_x_kg,
        m_y_kg=m_y_kg,
        max_accel_mm_s2=float(spec.kinematics.max_accel_mm_s2),
        max_velocity_mm_s=float(spec.kinematics.max_velocity_mm_s),
        base_span_x_m=span_x_m,
        base_span_y_m=span_y_m,
        z_moving_x_m=z_th,
        z_moving_y_m=z_y_mov,
        lowest_sway_hz=lowest_sway_val,
        n_feet=n_feet,
        chamber_temp_c=float(spec.frame.chamber_temp_c),
    )

    out: dict = {
        "feet_type": spec.frame.feet_type,
        "bench_surface": str(feet_cfg.get("bench_surface", getattr(spec.frame, "bench_surface", "rigid"))),
        "bench_surface_name": str(feet_cfg.get("bench_surface_name", "Idealized Rigid Ground")),
        "mount_damping_ratio": round(mount_zeta_val, 4),
        "mount_loss_factor": round(mount_eta_val, 4),
        "isolator_loss_factor_at_drive_hz": round(eta_at_drive, 4),
        "force_transmissibility_x": trans["force_transmissibility_x"],
        "force_transmissibility_y": trans["force_transmissibility_y"],
        "band_transmissibility_rms": trans["band_transmissibility_rms"],
        "structure_borne_isolation_db": trans["structure_borne_isolation_db"],
        "estimated_table_noise_delta_db": trans["estimated_table_noise_delta_db"],
        "total_mass_kg": round(float(total_mass_kg), 3),
        "ballast_mass_kg": round(float(assembly.ballast_mass_kg), 3),
        "ballast_location": spec.frame.ballast_location,
        "rigid_body_modes": rb_modes,
        "lowest_sway_hz": lowest_sway_val,
        "stability": stability,
        "x": _axis_block(axis_x, m_x_kg),
        "y": _axis_block(axis_y, m_y_kg),
        "notes": [],
    }
    notes: list[str] = out["notes"]
    if stability["load_window_status"] == "overloaded":
        notes.append(
            f"Feet overloaded ({stability['per_foot_load_n']:.1f} N/foot vs {stability['load_max_n']:.1f} N max): "
            f"elastomer bottoms out ({stability['preload_stiffness_scale']:.1f}x stiffer, reduced loss factor); use higher-durometer pads or more feet."
        )
    elif stability["load_window_status"] == "underloaded":
        notes.append(
            f"Feet underloaded ({stability['per_foot_load_n']:.1f} N/foot vs {stability['load_min_n']:.1f} N min): "
            "isolation frequency stays high for this lightweight frame; softer/smaller pads or base ballast will improve isolation."
        )
    if stability["walking_risk"]:
        notes.append(
            f"Walking / foot-slip risk at {stability['eval_accel_mm_s2']:.0f} mm/s² "
            f"(peak lateral shear {stability['peak_foot_shear_n']:.1f} N vs {stability['static_friction_limit_n']:.1f} N static grip, "
            f"SF={stability['slip_safety_factor']:.2f})."
        )
    if stability["stroke_limit_risk"]:
        notes.append(
            f"Peak lateral glide ({stability['peak_recoil_stroke_mm']:.2f} mm) approaches isolator travel stop "
            f"(±{stability['max_lateral_stroke_mm']:.1f} mm)."
        )
    if stability["tipping_risk"]:
        notes.append(
            f"Low dynamic tipping / corner lift-off margin (SF={stability['tipping_safety_factor']:.2f} at "
            f"{stability['eval_accel_mm_s2']:.0f} mm/s²): tall CG or high accel can lift feet; bolt down or add base ballast."
        )
    if (
        not is_suspended
        and max(trans["force_transmissibility_x"], trans["force_transmissibility_y"]) > 1.15
    ):
        notes.append(
            f"Support transmissibility exceeds unity ({max(trans['force_transmissibility_x'], trans['force_transmissibility_y']):.2f}x) "
            "near the drive resonance: softer isolators or a heavier bench/paver will improve isolation."
        )
    elif (
        not is_suspended
        and bool(feet_cfg.get("bench_is_compliant", False))
        and not bool(feet_cfg.get("foot_is_compliant", False))
        and str(feet_cfg.get("bench_surface", "rigid")) in ("wood_desk", "light_table")
    ):
        notes.append(
            f"Bolted directly to {feet_cfg.get('bench_surface_name', 'table')}: tabletop compliance governs "
            f"low-frequency sway and radiates structure-borne noise ({trans['estimated_table_noise_delta_db']:+.1f} dB vs bare wood desk)."
        )
    in_band = [m for m in rb_modes if m["in_shaper_band"]]
    if in_band:
        lo = min(m["frequency_hz"] for m in in_band)
        hi = max(m["frequency_hz"] for m in in_band)
        span = f"{lo:.0f} Hz" if hi - lo < 1.0 else f"{lo:.0f}-{hi:.0f} Hz"
        peak = max(max(m["adxl_peak_ratio_x"], m["adxl_peak_ratio_y"]) for m in in_band)
        if peak >= 0.15:
            notes.append(
                f"Whole-printer mount modes at {span} sit inside the resonance-test band and reach "
                f"{100.0 * peak:.0f}% of the main peak on a toolhead accelerometer, although nozzle "
                "and bed move together in them."
            )
        else:
            notes.append(
                f"Whole-printer mount modes at {span} sit inside the resonance-test band but stay "
                f"below {max(100.0 * peak, 1.0):.0f}% of the main peak on a toolhead accelerometer."
            )
    if is_suspended:
        line_len_m = float(feet_cfg.get("line_length_m", 0.0))
        tension_n = float(assembly.suspension_line_tension_n)
        break_n = float(feet_cfg.get("line_break_strength_n", 0.0))
        f_pend = math.sqrt(_G_ACC / max(line_len_m, 1e-3)) / (2.0 * math.pi)
        v_max_mm_s = float(spec.kinematics.max_velocity_mm_s)
        out["suspension"] = {
            "line": feet_cfg.get("suspension_line", ""),
            "line_length_mm": round(line_len_m * 1e3, 1),
            "line_count": len([sp for sp in assembly.fastener_springs if sp.bay == "feet"]),
            "line_tension_n": round(tension_n, 2),
            "line_break_strength_n": round(break_n, 1),
            "safety_factor": round(break_n / max(tension_n, 1e-6), 1),
            "static_stretch_mm": round(
                1e3 * tension_n * line_len_m / max(float(feet_cfg.get("line_ea_n", 0.0)), 1e-6), 2
            ),
            "pendulum_hz_analytic": round(f_pend, 3),
            # Back-and-forth moves whose reversal rate v / (2 l) matches the pendulum pump the swing
            "swing_resonant_line_length_mm": round(v_max_mm_s / (2.0 * f_pend), 0),
        }
        design_factor = float(feet_cfg.get("line_design_factor", 5.0))
        out["suspension"]["design_factor"] = design_factor
        if break_n / max(tension_n, 1e-6) < design_factor:
            notes.append(
                f"Line tension {tension_n:.0f} N is above 1/{design_factor:.0f} of the "
                f"{break_n:.0f} N break strength: use a stronger line or more lines."
            )
        notes.append(
            f"Pendulum sway at {f_pend:.2f} Hz is far below the shaper band, so the frame reacts "
            "to toolhead moves as a free body; long straight moves reversing near that rate "
            f"(about {v_max_mm_s / (2.0 * f_pend):.0f} mm lines at {v_max_mm_s:.0f} mm/s) build up visible swing."
        )
    return out


def solve_modal_fea(
    assembly: AssemblyModel,
    num_modes: int = 6,
    include_adxl_diagnostic: bool = True,
    system: GlobalSystem | None = None,
    modes_only: bool = False,
    part_fields: bool = True,
) -> ModalResult:
    """Solve generalized structural eigenproblem K phi = omega^2 M phi.

    Pass a pre-assembled ``system`` (``assemble_global_system(assembly)``) to share the global
    matrices, element blocks, and ``K_ff`` factorization with the static and sensitivity solvers.
    ``modes_only`` returns the labelled mode list (with accelerances and the structural PSD damping)
    without the per-part mode fields, the drive model or the shaper fits: for scans of the mode
    list at other toolhead positions. ``part_fields=False`` keeps the full result but skips the
    per-part 3D flex/stress fields of each mode (``toolhead_part_flex``, ``toolhead_mode_fields``,
    ``mode_part_fields`` stay empty): for callers that only read scalar results.
    """
    if system is None:
        system = shared_global_system(assembly)
    else:
        register_shared_global_system(assembly, system)
    K, M, _, node_idx, free_dofs = system.as_tuple()
    n_free = len(free_dofs)
    if n_free == 0:
        return ModalResult(fundamental_freq_hz=0.0)

    # Symmetrized free-free blocks; M_ff carries the strictly positive-definite diagonal floor
    # (for zero-mass rotational DOFs if any). Shared read-only via the GlobalSystem cache.
    K_ff = system.reduced_stiffness()
    M_ff = system.reduced_mass()

    panel_indices = [i for i, n in enumerate(assembly.nodes) if n.role == "panel"]
    non_panel_indices = [i for i, n in enumerate(assembly.nodes) if n.role != "panel"]
    gantry_indices = [
        i
        for i, n in enumerate(assembly.nodes)
        if n.role in ("gantry", "toolhead", "nozzle", "cog")
    ]
    has_panels = len(panel_indices) > 0 and len(non_panel_indices) > 0

    iso = _get_isolation(assembly)
    rigid_frame = bool(getattr(iso, "rigid_frame", False))
    rigid_belts = bool(getattr(iso, "rigid_belts", False))
    rigid_toolhead = bool(getattr(iso, "rigid_toolhead", False))

    feet_springs = (
        [] if rigid_frame else [sp for sp in assembly.fastener_springs if sp.bay in ("feet", "bench")]
    )
    has_bench_dof = any(sp.bay == "bench" for sp in feet_springs)
    has_feet = bool(feet_springs)

    k_ret = min(num_modes, n_free)
    if has_bench_dof:
        target_scan = max(64 if has_panels else 44, min(n_free, k_ret * 2))
    else:
        target_scan = max(56 if has_panels else (32 if has_feet else 24), min(n_free, k_ret * 2))
    if modes_only:
        # Position scans need the modes up to 1.5x the axis mode, below the panel-drum crowd
        target_scan = min(target_scan, 32)
    eigvals, eigvecs, lu_solver = _solve_generalized_eigenproblem(
        K_ff, M_ff, target_scan, system=system
    )

    th_idx = node_idx[assembly.toolhead_node_id]
    cog_id = (
        assembly.toolhead_cog_node_id
        if assembly.toolhead_cog_node_id in node_idx
        else assembly.toolhead_node_id
    )
    cog_idx = node_idx[cog_id]
    noz_id = (
        assembly.nozzle_node_id
        if assembly.nozzle_node_id in node_idx
        else assembly.toolhead_node_id
    )
    noz_idx = node_idx[noz_id]
    has_nozzle = noz_idx != th_idx
    bed_idx = node_idx.get(assembly.bed_node_id) if assembly.bed_node_id else None
    if bed_idx is not None:
        r_bed = assembly.nodes[bed_idx].position_m
        dr_noz = assembly.nodes[noz_idx].position_m - r_bed
        dr_th = assembly.nodes[th_idx].position_m - r_bed
    else:
        dr_noz = np.zeros(3, dtype=float)
        dr_th = np.zeros(3, dtype=float)

    feet_blocks: list[tuple[list[int], np.ndarray, str]] = []
    for sp in feet_springs:
        i_s = node_idx[sp.shell_node_id]
        i_f = node_idx[sp.frame_node_id]
        k_sp = fastener_spring_matrices(
            k_shear_n_m=sp.k_shear_n_m,
            k_normal_n_m=sp.k_normal_n_m,
            k_rot_nm_rad=sp.k_rot_nm_rad,
            normal_vec=np.asarray(sp.normal_vec, dtype=float),
            offset_vec=np.asarray(sp.offset_m, dtype=float),
        )
        dofs_sp = [6 * i_s + d for d in range(6)] + [6 * i_f + d for d in range(6)]
        feet_blocks.append((dofs_sp, k_sp, sp.bay))

    n_dof = K.shape[0]
    # Exact unit inertial excitation force patterns for X and Y acceleration (used for modal receptance).
    # Split the toolhead inertial load between toolhead_cog and nozzle_tip in proportion to their
    # physical lumped masses (Newton's 2nd law F_i = m_i * a) so cantilevered hotend compliance
    # (e.g. V6 groove-mount vs rigid 4-bolt vs braced Tricorn) contributes physically to nozzle receptance.
    m_cog_lumped = max(float(assembly.nodes[cog_idx].lumped_mass_kg), 0.0)
    m_noz_lumped = max(float(assembly.nodes[noz_idx].lumped_mass_kg), 0.0) if noz_idx != cog_idx else 0.0
    if noz_idx != cog_idx and (m_cog_lumped + m_noz_lumped) > 1e-9:
        noz_inertia_frac = m_noz_lumped / (m_cog_lumped + m_noz_lumped)
        cog_inertia_frac = 1.0 - noz_inertia_frac
    else:
        noz_inertia_frac = 0.0
        cog_inertia_frac = 1.0
    # Mass the unit inertial load stands for: its residues times this are the modes' participation
    # in the nozzle's motion under a base acceleration of the toolhead.
    m_toolhead_load_kg = m_cog_lumped + m_noz_lumped
    m_y_load_kg = m_toolhead_load_kg
    if assembly.spec.architecture == "cartesian_bedslinger" and bed_idx is not None:
        m_y_load_kg = max(float(assembly.nodes[bed_idx].lumped_mass_kg), 0.0)  # the Y load is on the bed

    fx_exc = np.zeros(n_dof, dtype=float)
    fx_exc[6 * cog_idx + 0] = cog_inertia_frac
    if noz_inertia_frac > 0.0:
        fx_exc[6 * noz_idx + 0] += noz_inertia_frac

    fy_exc = np.zeros(n_dof, dtype=float)
    if assembly.spec.architecture == "cartesian_bedslinger":
        if bed_idx is not None:
            fy_exc[6 * bed_idx + 1] = -1.0
        else:
            fy_exc[6 * cog_idx + 1] = cog_inertia_frac
            if noz_inertia_frac > 0.0:
                fy_exc[6 * noz_idx + 1] += noz_inertia_frac
    elif assembly.spec.architecture == "delta":
        fy_exc[6 * cog_idx + 1] = cog_inertia_frac
        if noz_inertia_frac > 0.0:
            fy_exc[6 * noz_idx + 1] += noz_inertia_frac
    else:
        th_share = min(
            1.0,
            max(0.0, assembly.toolhead_moving_mass_kg / max(assembly.y_moving_mass_kg, 1e-6)),
        )
        other_gantry = [
            gid
            for gid in assembly.gantry_node_ids
            if gid != assembly.toolhead_node_id and gid in node_idx
        ]
        if other_gantry:
            fy_exc[6 * cog_idx + 1] = th_share * cog_inertia_frac
            if noz_inertia_frac > 0.0:
                fy_exc[6 * noz_idx + 1] += th_share * noz_inertia_frac
            rem = (1.0 - th_share) / len(other_gantry)
            for gid in other_gantry:
                fy_exc[6 * node_idx[gid] + 1] += rem
        else:
            fy_exc[6 * cog_idx + 1] = cog_inertia_frac
            if noz_inertia_frac > 0.0:
                fy_exc[6 * noz_idx + 1] += noz_inertia_frac

    # Precompute role-DOF masks in free_dofs space for fast modal kinetic energy partitioning
    free_panel_mask = np.zeros(n_free, dtype=bool)
    if has_panels:
        panel_dof_set = {6 * pi + d for pi in panel_indices for d in range(6)}
        free_panel_mask = np.array([dof in panel_dof_set for dof in free_dofs], dtype=bool)

    frame_node_indices = [
        i
        for i, n in enumerate(assembly.nodes)
        if n.role in ("frame", "mount", "foot", "tower", "brace", "backbone")
    ]
    active_frame_indices = [
        i
        for i, n in enumerate(assembly.nodes)
        if n.role in ("frame", "mount", "tower", "foot") and not n.fixed
    ]
    gantry_only_indices = [i for i, n in enumerate(assembly.nodes) if n.role == "gantry"]
    th_all_indices = [
        i for i, n in enumerate(assembly.nodes) if n.role in ("toolhead", "cog", "nozzle")
    ]
    bed_all_indices = [i for i, n in enumerate(assembly.nodes) if n.role == "bed"]

    internal_dof_cursor = 6 * len(assembly.nodes)
    se_dofs_by_sub: dict[str, set[int]] = {"frame": set(), "gantry": set(), "toolhead": set(), "bed": set()}
    for se in getattr(assembly, "superelements", ()):
        n_m_se = max(0, int(getattr(se, "n_internal_modes", max(0, np.asarray(se.K_cb).shape[0] - 12))))
        if n_m_se > 0:
            sub = _role_to_subsystem(getattr(se, "role", "toolhead"))
            se_dofs_by_sub[sub].update(range(internal_dof_cursor, internal_dof_cursor + n_m_se))
            internal_dof_cursor += n_m_se

    def _free_mask(node_list: list[int], extra_dofs: set[int] | None = None) -> np.ndarray:
        if not node_list and not extra_dofs:
            return np.zeros(n_free, dtype=bool)
        dset = {6 * ni + d for ni in node_list for d in range(6)}
        if extra_dofs:
            dset.update(extra_dofs)
        return np.array([dof in dset for dof in free_dofs], dtype=bool)

    free_frame_mask = _free_mask(frame_node_indices, se_dofs_by_sub["frame"])
    free_gantry_mask = _free_mask(gantry_only_indices, se_dofs_by_sub["gantry"])
    free_th_mask = _free_mask(th_all_indices, se_dofs_by_sub["toolhead"])
    free_bed_mask = _free_mask(bed_all_indices, se_dofs_by_sub["bed"])

    feet_cfg = resolve_frame_feet(assembly.spec) if has_feet else {}
    feet_base_mass_kg = float(feet_cfg.get("base_mass_kg", 0.0)) if has_feet else 0.0
    mount_is_suspended = bool(feet_cfg.get("is_suspended", False))
    foot_node_ids = {sp.frame_node_id for sp in feet_springs if sp.frame_node_id in node_idx}

    # Exact workplane-compensated relative displacement extraction rows (dual to nozzle - (bed + theta_bed x dr))
    cx_rel = np.zeros(n_dof, dtype=float)
    cx_rel[6 * noz_idx + 0] = 1.0
    cy_rel = np.zeros(n_dof, dtype=float)
    cy_rel[6 * noz_idx + 1] = 1.0
    cz_rel = np.zeros(n_dof, dtype=float)
    cz_rel[6 * noz_idx + 2] = 1.0
    if bed_idx is not None:
        cx_rel[6 * bed_idx + 0] -= 1.0
        cx_rel[6 * bed_idx + 4] -= float(dr_noz[2])
        cx_rel[6 * bed_idx + 5] += float(dr_noz[1])
        cy_rel[6 * bed_idx + 1] -= 1.0
        cy_rel[6 * bed_idx + 5] -= float(dr_noz[0])
        cy_rel[6 * bed_idx + 3] += float(dr_noz[2])
        cz_rel[6 * bed_idx + 2] -= 1.0
        cz_rel[6 * bed_idx + 3] -= float(dr_noz[1])
        cz_rel[6 * bed_idx + 4] += float(dr_noz[0])

    # Carriage-mounted ADXL relative displacement extraction rows (th_idx relative to bed_idx)
    cx_car_rel = np.zeros(n_dof, dtype=float)
    cx_car_rel[6 * th_idx + 0] = 1.0
    cy_car_rel = np.zeros(n_dof, dtype=float)
    cy_car_rel[6 * th_idx + 1] = 1.0
    cz_car_rel = np.zeros(n_dof, dtype=float)
    cz_car_rel[6 * th_idx + 2] = 1.0
    if bed_idx is not None:
        cx_car_rel[6 * bed_idx + 0] -= 1.0
        cx_car_rel[6 * bed_idx + 4] -= float(dr_th[2])
        cx_car_rel[6 * bed_idx + 5] += float(dr_th[1])
        cy_car_rel[6 * bed_idx + 1] -= 1.0
        cy_car_rel[6 * bed_idx + 5] -= float(dr_th[0])
        cy_car_rel[6 * bed_idx + 3] += float(dr_th[2])
        cz_car_rel[6 * bed_idx + 2] -= 1.0
        cz_car_rel[6 * bed_idx + 3] -= float(dr_th[1])
        cz_car_rel[6 * bed_idx + 4] += float(dr_th[0])

    # Selected accelerometer datum extraction rows (probe_carto, probe_beacon, toolhead_board, x_carriage, bed)
    adxl_src = str(assembly.spec.toolhead.resolved_accelerometer_source)
    use_custom_sensor_datum = adxl_src in ("probe_carto", "probe_beacon", "toolhead_board", "x_carriage", "bed")
    cx_sensor_rel = cx_rel
    cy_sensor_rel = cy_rel
    cz_sensor_rel = cz_rel
    if adxl_src in ("probe_carto", "probe_beacon", "toolhead_board"):
        from printsim.geometry._builder_toolhead import resolve_probe_and_board_mounts

        pb_all = resolve_probe_and_board_mounts(assembly.spec)
        pb_info = pb_all["board_mount"] if adxl_src == "toolhead_board" else pb_all["probe"]
        sensor_adxl_m = np.array(pb_info["adxl_offset_mm"], dtype=float) * 1e-3
        p_sensor_m = assembly.nodes[th_idx].position_m + sensor_adxl_m
        junc_idx = node_idx.get(assembly.toolhead_junction_node_id, noz_idx)
        dr_jp = p_sensor_m - assembly.nodes[junc_idx].position_m
        cx_sensor_rel = np.zeros(n_dof, dtype=float)
        cy_sensor_rel = np.zeros(n_dof, dtype=float)
        cz_sensor_rel = np.zeros(n_dof, dtype=float)
        cx_sensor_rel[6 * junc_idx + 0] = 1.0
        cx_sensor_rel[6 * junc_idx + 4] = float(dr_jp[2])
        cx_sensor_rel[6 * junc_idx + 5] = -float(dr_jp[1])
        cy_sensor_rel[6 * junc_idx + 1] = 1.0
        cy_sensor_rel[6 * junc_idx + 5] = float(dr_jp[0])
        cy_sensor_rel[6 * junc_idx + 3] = -float(dr_jp[2])
        cz_sensor_rel[6 * junc_idx + 2] = 1.0
        cz_sensor_rel[6 * junc_idx + 3] = float(dr_jp[1])
        cz_sensor_rel[6 * junc_idx + 4] = -float(dr_jp[0])
        if bed_idx is not None:
            dr_pb = p_sensor_m - assembly.nodes[bed_idx].position_m
            cx_sensor_rel[6 * bed_idx + 0] -= 1.0
            cx_sensor_rel[6 * bed_idx + 4] -= float(dr_pb[2])
            cx_sensor_rel[6 * bed_idx + 5] += float(dr_pb[1])
            cy_sensor_rel[6 * bed_idx + 1] -= 1.0
            cy_sensor_rel[6 * bed_idx + 5] -= float(dr_pb[0])
            cy_sensor_rel[6 * bed_idx + 3] += float(dr_pb[2])
            cz_sensor_rel[6 * bed_idx + 2] -= 1.0
            cz_sensor_rel[6 * bed_idx + 3] -= float(dr_pb[1])
            cz_sensor_rel[6 * bed_idx + 4] += float(dr_pb[0])
    elif adxl_src == "x_carriage" and noz_idx != th_idx:
        cx_sensor_rel = cx_car_rel
        cy_sensor_rel = cy_car_rel
        cz_sensor_rel = cz_car_rel
    elif adxl_src == "bed" and bed_idx is not None:
        cx_sensor_rel = np.zeros(n_dof, dtype=float)
        cx_sensor_rel[6 * bed_idx + 0] = 1.0
        cz_sensor_rel = np.zeros(n_dof, dtype=float)
        cz_sensor_rel[6 * bed_idx + 2] = 1.0
        if assembly.spec.architecture == "cartesian_bedslinger":
            cy_sensor_rel = cy_rel
            cz_sensor_rel = cz_rel
        else:
            cy_sensor_rel = np.zeros(n_dof, dtype=float)
            cy_sensor_rel[6 * bed_idx + 1] = 1.0
    else:
        use_custom_sensor_datum = False

    # Exact unit-load static nozzle-to-bed structural compliance c_struct [m/N] (zero mode-truncation drift, B-01/B-02).
    # For top-heavy toolheads (cog_z > 0, noz_z < 0), out-of-phase toolhead pitch swings the nozzle
    # opposite to the carriage (c_noz < c_car). In dynamic vibration / input shaping, opposite-phase
    # pitch whip ADDS resonance compliance rather than stiffening the frame, so we form the
    # zero-truncation non-collocated compliance c_eff = c_car + w_th * |c_noz - c_car|.
    # Weighting the relative nozzle-to-carriage pitch whip by the toolhead moving-mass share
    # w_th = m_toolhead / m_axis (1.0 on X; ~0.35-0.50 on CoreXY Y) prevents a cantilevered nozzle
    # tip from attributing 100% of its local pitch whip to the X-beam and Y-carriage mass, while
    # staying exact and linear in mount-mode residues.
    w_th_x = 1.0
    if (
        assembly.spec.architecture == "corexy"
        and assembly.toolhead_moving_mass_kg > 0.0
        and assembly.y_moving_mass_kg > 0.0
    ):
        w_th_y = min(1.0, max(0.15, assembly.toolhead_moving_mass_kg / assembly.y_moving_mass_kg))
    else:
        w_th_y = 1.0
    try:
        u_x_stat = lu_solver.solve(fx_exc[free_dofs]) if lu_solver is not None else np.linalg.solve(K_ff, fx_exc[free_dofs])
        u_y_stat = lu_solver.solve(fy_exc[free_dofs]) if lu_solver is not None else np.linalg.solve(K_ff, fy_exc[free_dofs])
        c_noz_x_raw = float(cx_rel[free_dofs] @ u_x_stat)
        c_noz_y_raw = float(cy_rel[free_dofs] @ u_y_stat)
        c_car_x_raw = float(cx_car_rel[free_dofs] @ u_x_stat)
        c_car_y_raw = float(cy_car_rel[free_dofs] @ u_y_stat)
        flip_pitch_x = noz_idx != th_idx and c_noz_x_raw < c_car_x_raw
        flip_pitch_y = noz_idx != th_idx and c_noz_y_raw < c_car_y_raw
        c_struct_fe_x = max(
            1e-12,
            c_car_x_raw + w_th_x * ((c_car_x_raw - c_noz_x_raw) if flip_pitch_x else (c_noz_x_raw - c_car_x_raw)),
        )
        c_struct_fe_y = max(
            1e-12,
            c_car_y_raw + w_th_y * ((c_car_y_raw - c_noz_y_raw) if flip_pitch_y else (c_noz_y_raw - c_car_y_raw)),
        )
        c_struct_fe_car_x = max(1e-12, c_car_x_raw)
        c_struct_fe_car_y = max(1e-12, c_car_y_raw)
        if use_custom_sensor_datum:
            c_sens_x_raw = float(cx_sensor_rel[free_dofs] @ u_x_stat)
            c_sens_y_raw = float(cy_sensor_rel[free_dofs] @ u_y_stat)
            if adxl_src in ("probe_carto", "probe_beacon", "toolhead_board"):
                flip_s_x = c_sens_x_raw < c_car_x_raw
                flip_s_y = c_sens_y_raw < c_car_y_raw
                c_struct_fe_sens_x = max(
                    1e-12,
                    c_car_x_raw + w_th_x * ((c_car_x_raw - c_sens_x_raw) if flip_s_x else (c_sens_x_raw - c_car_x_raw)),
                )
                c_struct_fe_sens_y = max(
                    1e-12,
                    c_car_y_raw + w_th_y * ((c_car_y_raw - c_sens_y_raw) if flip_s_y else (c_sens_y_raw - c_car_y_raw)),
                )
            elif adxl_src == "bed":
                c_struct_fe_sens_x = max(1e-12, abs(c_sens_x_raw))
                c_struct_fe_sens_y = (
                    c_struct_fe_y
                    if assembly.spec.architecture == "cartesian_bedslinger"
                    else max(1e-12, abs(c_sens_y_raw))
                )
            else:
                c_struct_fe_sens_x = c_struct_fe_car_x
                c_struct_fe_sens_y = c_struct_fe_car_y
        else:
            c_struct_fe_sens_x = c_struct_fe_x
            c_struct_fe_sens_y = c_struct_fe_y
        c_struct_fixed_x: float | None = None
        c_struct_fixed_y: float | None = None
        c_struct_fixed_car_x: float | None = None
        c_struct_fixed_car_y: float | None = None
        c_struct_fixed_sens_x: float | None = None
        c_struct_fixed_sens_y: float | None = None
        if has_feet:
            grounded_uv = _solve_grounded_base_displacements(
                assembly, node_idx, K_ff, lu_solver, free_dofs, u_x_stat, u_y_stat
            )
            if grounded_uv is not None:
                u_x_fix, u_y_fix = grounded_uv
                cnx_f = float(cx_rel[free_dofs] @ u_x_fix)
                cny_f = float(cy_rel[free_dofs] @ u_y_fix)
                ccx_f = float(cx_car_rel[free_dofs] @ u_x_fix)
                ccy_f = float(cy_car_rel[free_dofs] @ u_y_fix)
                flx_f = noz_idx != th_idx and cnx_f < ccx_f
                fly_f = noz_idx != th_idx and cny_f < ccy_f
                c_struct_fixed_x = max(
                    1e-12,
                    ccx_f + w_th_x * ((ccx_f - cnx_f) if flx_f else (cnx_f - ccx_f)),
                )
                c_struct_fixed_y = max(
                    1e-12,
                    ccy_f + w_th_y * ((ccy_f - cny_f) if fly_f else (cny_f - ccy_f)),
                )
                c_struct_fixed_car_x = max(1e-12, ccx_f)
                c_struct_fixed_car_y = max(1e-12, ccy_f)
                if use_custom_sensor_datum:
                    csx_f = float(cx_sensor_rel[free_dofs] @ u_x_fix)
                    csy_f = float(cy_sensor_rel[free_dofs] @ u_y_fix)
                    if adxl_src in ("probe_carto", "probe_beacon", "toolhead_board"):
                        flsx_f = csx_f < ccx_f
                        flsy_f = csy_f < ccy_f
                        c_struct_fixed_sens_x = max(
                            1e-12,
                            ccx_f + w_th_x * ((ccx_f - csx_f) if flsx_f else (csx_f - ccx_f)),
                        )
                        c_struct_fixed_sens_y = max(
                            1e-12,
                            ccy_f + w_th_y * ((ccy_f - csy_f) if flsy_f else (csy_f - ccy_f)),
                        )
                    elif adxl_src == "bed":
                        c_struct_fixed_sens_x = max(1e-12, abs(csx_f))
                        c_struct_fixed_sens_y = (
                            c_struct_fixed_y
                            if assembly.spec.architecture == "cartesian_bedslinger"
                            else max(1e-12, abs(csy_f))
                        )
                    else:
                        c_struct_fixed_sens_x = c_struct_fixed_car_x
                        c_struct_fixed_sens_y = c_struct_fixed_car_y
                else:
                    c_struct_fixed_sens_x = c_struct_fixed_x
                    c_struct_fixed_sens_y = c_struct_fixed_y
    except (np.linalg.LinAlgError, RuntimeError):
        flip_pitch_x = False
        flip_pitch_y = False
        c_struct_fe_x = 1e-6
        c_struct_fe_y = 1e-6
        c_struct_fe_car_x = 1e-6
        c_struct_fe_car_y = 1e-6
        c_struct_fe_sens_x = 1e-6
        c_struct_fe_sens_y = 1e-6
        c_struct_fixed_x = None
        c_struct_fixed_y = None
        c_struct_fixed_car_x = None
        c_struct_fixed_car_y = None
        c_struct_fixed_sens_x = None
        c_struct_fixed_sens_y = None

    candidates: list[dict] = []
    mount_modes: list[dict] = []
    n_nodal_dofs_all = 6 * len(assembly.nodes)
    mount_dir_vecs: list[np.ndarray] = []
    for d_ax in range(3):
        e_dir = np.zeros(n_free, dtype=float)
        if feet_blocks:
            for fi, gdof in enumerate(free_dofs):
                if int(gdof) < n_nodal_dofs_all and int(gdof) % 6 == d_ax:
                    e_dir[fi] = 1.0
        mount_dir_vecs.append(e_dir)
    mount_total_mass_kg = (
        max(float(mount_dir_vecs[0] @ M_ff @ mount_dir_vecs[0]), 1e-6) if feet_blocks else 1.0
    )
    frame_struct_idx = [
        i for i, n in enumerate(assembly.nodes) if n.role in ("frame", "foot", "tower", "mount")
    ]
    receptance_x: list[tuple[float, float]] = []
    receptance_y: list[tuple[float, float]] = []
    receptance_cand_idx: list[int] = []
    carriage_rec_x: list[tuple[float, float]] = []
    carriage_rec_y: list[tuple[float, float]] = []
    carriage_rec_cand_idx: list[int] = []
    sensor_rec_x: list[tuple[float, float]] = []
    sensor_rec_y: list[tuple[float, float]] = []
    sensor_rec_cand_idx: list[int] = []
    pitch3d_noz_raw_x: list[tuple[float, float, int]] = []
    pitch3d_noz_raw_y: list[tuple[float, float, int]] = []
    pitch3d_sens_raw_x: list[tuple[float, float, int]] = []
    pitch3d_sens_raw_y: list[tuple[float, float, int]] = []

    for idx in range(len(eigvals)):
        lam = max(float(eigvals[idx]), 0.0)
        freq_hz = math.sqrt(lam) / (2.0 * math.pi)
        phi = eigvecs[:, idx]
        m_phi = M_ff @ phi
        m_gen = max(float(phi @ m_phi), 1e-18)

        full_vec = np.zeros(n_dof, dtype=float)
        full_vec[free_dofs] = phi

        # Extract translational 3D displacements per node and normalize max translation to 1.0
        trans_raw = np.array([full_vec[6 * i : 6 * i + 3] for i in range(len(assembly.nodes))])
        rot_raw = np.array([full_vec[6 * i + 3 : 6 * i + 6] for i in range(len(assembly.nodes))])
        max_amp = float(np.max(np.linalg.norm(trans_raw, axis=1)))
        trans = trans_raw / max_amp if max_amp > 1e-12 else trans_raw.copy()
        rot = rot_raw / max_amp if max_amp > 1e-12 else rot_raw.copy()

        if bed_idx is not None:
            bed_wp_noz = trans[bed_idx] + (np.cross(rot[bed_idx], dr_noz) if has_feet else 0.0)
            bed_wp_th = trans[bed_idx] + (np.cross(rot[bed_idx], dr_th) if has_feet else 0.0)
            noz_rel_all = np.abs(trans[noz_idx] - bed_wp_noz)
        else:
            noz_rel_all = np.abs(trans[noz_idx])
        noz_norm_all = float(np.linalg.norm(noz_rel_all))

        is_isolated_panel_drum, ke_panel, gantry_max_mode, _ = _eval_panel_drum_status(
            phi=phi,
            m_phi=m_phi,
            m_gen=m_gen,
            trans=trans,
            noz_norm_all=noz_norm_all,
            has_panels=has_panels,
            panel_indices=panel_indices,
            non_panel_indices=non_panel_indices,
            gantry_indices=gantry_indices,
            free_panel_mask=free_panel_mask,
            free_th_mask=free_th_mask,
        )
        if has_panels:
            tr_struct = trans_raw[non_panel_indices]
            max_struct = max(float(np.max(np.linalg.norm(tr_struct, axis=1))), 1e-12)
            if bed_idx is not None:
                rot_bed_s = rot_raw[bed_idx] / max_struct
                bed_wp_noz_s = trans_raw[bed_idx] / max_struct + (
                    np.cross(rot_bed_s, dr_noz) if has_feet else 0.0
                )
                bed_wp_th_s = trans_raw[bed_idx] / max_struct + (
                    np.cross(rot_bed_s, dr_th) if has_feet else 0.0
                )
                noz_rel = np.abs(trans_raw[noz_idx] / max_struct - bed_wp_noz_s)
                th_rel = np.abs(trans_raw[th_idx] / max_struct - bed_wp_th_s)
                bed_z_amp = abs(float(trans_raw[bed_idx][2] / max_struct))
            else:
                noz_rel = np.abs(trans_raw[noz_idx]) / max_struct
                th_rel = np.abs(trans_raw[th_idx]) / max_struct
                bed_z_amp = 0.0
            axis_energy = np.sum(tr_struct**2, axis=0)
            tr_norm = trans_raw / max_struct
        else:
            noz_rel = noz_rel_all
            th_rel = (
                np.abs(trans[th_idx] - bed_wp_th) if bed_idx is not None else np.abs(trans[th_idx])
            )
            bed_z_amp = abs(float(trans[bed_idx][2])) if bed_idx is not None else 0.0
            axis_energy = np.sum(trans**2, axis=0)
            tr_norm = trans

        ke_struct = max(1.0 - max(0.0, ke_panel), 1e-6)
        frame_ke_share = max(0.0, float(phi[free_frame_mask] @ m_phi[free_frame_mask]) / m_gen) / ke_struct
        gantry_ke_share = max(0.0, float(phi[free_gantry_mask] @ m_phi[free_gantry_mask]) / m_gen) / ke_struct
        th_ke_share = max(0.0, float(phi[free_th_mask] @ m_phi[free_th_mask]) / m_gen) / ke_struct
        bed_ke_share = max(0.0, float(phi[free_bed_mask] @ m_phi[free_bed_mask]) / m_gen) / ke_struct

        frame_amp = (
            float(np.max(np.linalg.norm(tr_norm[active_frame_indices], axis=1)))
            if active_frame_indices
            else 0.0
        )
        gantry_amp = (
            float(np.max(np.linalg.norm(tr_norm[gantry_only_indices], axis=1)))
            if gantry_only_indices
            else 0.0
        )

        is_torsional = False
        if all(cid in node_idx for cid in ("t_fl", "t_fr", "t_rl", "t_rr")) and frame_amp > 1e-6:
            v_fl = tr_norm[node_idx["t_fl"]]
            v_fr = tr_norm[node_idx["t_fr"]]
            v_rl = tr_norm[node_idx["t_rl"]]
            opp_y = v_fl[1] * v_fr[1] < -0.02 and min(abs(v_fl[1]), abs(v_fr[1])) > 0.25 * frame_amp
            opp_x = v_fl[0] * v_rl[0] < -0.02 and min(abs(v_fl[0]), abs(v_rl[0])) > 0.25 * frame_amp
            is_torsional = bool(opp_y or opp_x)
        elif all(cid in node_idx for cid in ("p_tl", "p_tr")) and frame_amp > 1e-6:
            v_pl = tr_norm[node_idx["p_tl"]]
            v_pr = tr_norm[node_idx["p_tr"]]
            is_torsional = bool(
                v_pl[1] * v_pr[1] < -0.02 and min(abs(v_pl[1]), abs(v_pr[1])) > 0.25 * frame_amp
            )

        noz_norm = float(np.linalg.norm(noz_rel))
        th_norm = float(np.linalg.norm(th_rel))
        noz_th_diff_norm = (
            float(np.linalg.norm(tr_norm[noz_idx] - tr_norm[th_idx])) if has_nozzle else 0.0
        )
        part = (noz_rel / noz_norm).tolist() if noz_norm > 1e-9 else [0.0, 0.0, 0.0]

        dom_axis = ["X", "Y", "Z"][int(np.argmax(axis_energy))]
        is_bed_z_mode = bed_idx is not None and (
            (bed_z_amp > 0.60 and float(noz_rel[0]) < 0.20 and float(noz_rel[1]) < 0.20)
            or (dom_axis == "Z" and bed_z_amp > 0.70 and float(max(noz_rel[0], noz_rel[1])) < 0.40)
            or (dom_axis == "Z" and bed_z_amp > 0.80)
        )

        # Exact signed modal compliance / receptance residue at the nozzle-to-bed interface (B-02):
        # R_{k,a} = (phi_{k,rel,a} * (phi_k^T F_a)) / (m_{gen,k} * omega_k^2)
        rec_x = 0.0
        rec_y = 0.0
        u_feet_share = 0.0
        # Accelerance residues (1/kg) of this mode under the unit X / Y inertial load, at the toolhead
        # (carriage ADXL row) and at the nozzle: |c . phi| |phi^T F| / m_gen. With the axis mode's
        # 1 / m_eff and the two damping ratios they give the mode's peak relative to the axis mode.
        acc_th = (0.0, 0.0)
        acc_noz = (0.0, 0.0)
        noz_part = (0.0, 0.0)
        if lam > 1.0:
            u_feet_only_e = 0.0
            u_bench_only_e = 0.0
            if feet_blocks:
                for dofs_sp, k_sp, sp_bay in feet_blocks:
                    e_sp = max(0.0, float(full_vec[dofs_sp] @ k_sp @ full_vec[dofs_sp]))
                    if sp_bay == "bench":
                        u_bench_only_e += e_sp
                    else:
                        u_feet_only_e += e_sp
                u_feet_share = min(1.0, max(0.0, (u_feet_only_e + u_bench_only_e) / lam))

            pf_x = float(full_vec @ fx_exc)
            pf_y = float(full_vec @ fy_exc)
            rel_x_raw = float(cx_rel @ full_vec)
            rel_y_raw = float(cy_rel @ full_vec)

            comp_x_noz = (rel_x_raw * pf_x) / (m_gen * lam)
            comp_y_noz = (rel_y_raw * pf_y) / (m_gen * lam)
            rec_x = abs(comp_x_noz)
            rec_y = abs(comp_y_noz)
            acc_th = (
                abs(float(cx_car_rel @ full_vec) * pf_x) / m_gen,
                abs(float(cy_car_rel @ full_vec) * pf_y) / m_gen,
            )
            acc_noz = (abs(rel_x_raw * pf_x) / m_gen, abs(rel_y_raw * pf_y) / m_gen)
            noz_part = (m_toolhead_load_kg * rel_x_raw * pf_x / m_gen, m_y_load_kg * rel_y_raw * pf_y / m_gen)

            p_frac = (0.0, 0.0, 0.0)
            if feet_blocks:
                p_lin = [float(e_dir @ m_phi) for e_dir in mount_dir_vecs]
                p_frac = tuple(
                    min(1.0, (pv * pv) / (m_gen * mount_total_mass_kg)) for pv in p_lin
                )
            # When an enclosure panel drum frequency coincides with a whole-printer foot sway mode,
            # eigh() hybridizes the degenerate eigenspace; normalize foot strain share by non-panel
            # structural energy `ke_struct` so hybridized sway modes retain their mount classification.
            # Do NOT promote cantilevered-bed elastic modes (large bed_ke_share with < 50% foot
            # strain energy) into mount_modes.
            is_bed_hybrid = u_feet_share < MOUNT_MODE_STRAIN_SHARE and bed_ke_share > 0.35
            u_feet_struct = (
                min(1.0, u_feet_share / ke_struct)
                if (has_panels and not is_isolated_panel_drum and u_feet_share >= 0.08)
                else u_feet_share
            )
            is_mount_mode = bool(
                feet_blocks
                and not is_bed_hybrid
                and (
                    u_feet_struct >= MOUNT_MODE_STRAIN_SHARE
                    or (u_feet_share >= 0.35 and max(p_frac) >= 0.65)
                )
            )
            # When a cantilevered-bed elastic mode coincides with a whole-printer foot-sway mode
            # (e.g. light Voron V0.2 on rubber feet at ~38–44 Hz), eigh() splits the sway mode
            # across two hybridized modes with bed_ke_share > 0.35 and u_feet_share ~0.20–0.48.
            # Keep those modes as elastic candidates (is_mount_mode = False, r_x = r_y = 0 so
            # bed compliance is never stripped), but retain their exact modal inertance (a_x, a_y)
            # in mount_modes (recoil_only=True) so whole-printer recoil stays continuous by Parseval.
            ke_bed_raw = bed_ke_share * ke_struct
            is_bed_sway_hybrid = bool(
                feet_blocks
                and not is_mount_mode
                and is_bed_hybrid
                and not is_isolated_panel_drum
                and u_feet_share >= 0.15
                and ke_bed_raw < 0.80
                and (
                    u_feet_share / max(1.0 - ke_bed_raw, 0.20) >= MOUNT_MODE_STRAIN_SHARE
                    or u_feet_share / max(ke_struct * (1.0 - bed_ke_share), 0.15) >= MOUNT_MODE_STRAIN_SHARE
                )
            )
            if is_mount_mode or is_bed_sway_hybrid:
                rot_mean = (
                    np.mean(rot_raw[frame_struct_idx], axis=0)
                    if frame_struct_idx
                    else np.zeros(3, dtype=float)
                )
                u_mount_tot = max(u_feet_only_e + u_bench_only_e, 1e-30)
                if has_bench_dof and u_bench_only_e >= 0.65 * u_mount_tot:
                    m_source = "bench"
                elif has_bench_dof and u_feet_only_e < 0.65 * u_mount_tot:
                    m_source = "coupled"
                else:
                    m_source = "feet"
                if is_mount_mode:
                    rel_car_x_m = float(cx_car_rel @ full_vec)
                    rel_car_y_m = float(cy_car_rel @ full_vec)
                    r_car_x_m = (rel_car_x_m * pf_x) / (m_gen * lam)
                    r_car_y_m = (rel_car_y_m * pf_y) / (m_gen * lam)
                    r_x_m = r_car_x_m + w_th_x * ((r_car_x_m - comp_x_noz) if flip_pitch_x else (comp_x_noz - r_car_x_m))
                    r_y_m = r_car_y_m + w_th_y * ((r_car_y_m - comp_y_noz) if flip_pitch_y else (comp_y_noz - r_car_y_m))
                    # Subtract elastic carriage-to-bed racking from the modal excitation displacement
                    # so hybridized bare-frame column bending inside a foot mode cannot inflate
                    # whole-printer recoil inertance above the rigid-frame value (exact two-body
                    # limit pf_rb == pf when rel_car == 0).
                    pf_rb_x = pf_x - rel_car_x_m
                    pf_rb_y = (
                        pf_y
                        if assembly.spec.architecture == "cartesian_bedslinger"
                        else (pf_y - rel_car_y_m)
                    )
                else:
                    r_car_x_m = 0.0
                    r_car_y_m = 0.0
                    r_x_m = 0.0
                    r_y_m = 0.0
                    pf_rb_x = pf_x
                    pf_rb_y = pf_y
                mount_modes.append(
                    {
                        "cand_idx": len(candidates),
                        "freq_hz": freq_hz,
                        "source": m_source,
                        "r_x": r_x_m,
                        "r_y": r_y_m,
                        "r_car_x": r_car_x_m,
                        "r_car_y": r_car_y_m,
                        "a_x": (pf_rb_x * pf_rb_x) / m_gen,
                        "a_y": (pf_rb_y * pf_rb_y) / m_gen,
                        "u_feet_share": u_feet_share,
                        "kind": _classify_mount_mode(p_frac, rot_mean),
                        "recoil_only": not is_mount_mode,
                    }
                )

            # Exclude local corner-paver mass bounce modes above the whole-body rock band (>35 Hz)
            # created when paver base_mass_kg is lumped at frame corner nodes.
            is_local_paver_mode = False
            if feet_base_mass_kg > 0.0 and foot_node_ids and freq_hz > 35.0:
                ke_foot = (
                    sum(
                        assembly.nodes[node_idx[fid]].lumped_mass_kg
                        * float(np.sum(full_vec[6 * node_idx[fid] : 6 * node_idx[fid] + 3] ** 2))
                        for fid in foot_node_ids
                    )
                    / m_gen
                )
                is_local_paver_mode = ke_foot > 0.12

            if not is_isolated_panel_drum and not is_local_paver_mode and not is_mount_mode:
                cand_i_cur = len(candidates)
                receptance_x.append((freq_hz, comp_x_noz))
                receptance_y.append((freq_hz, comp_y_noz))
                receptance_cand_idx.append(cand_i_cur)
                if noz_idx != th_idx:
                    rel_car_x_raw = float(cx_car_rel @ full_vec)
                    rel_car_y_raw = float(cy_car_rel @ full_vec)
                    carriage_rec_x.append((freq_hz, (rel_car_x_raw * pf_x) / (m_gen * lam)))
                    carriage_rec_y.append((freq_hz, (rel_car_y_raw * pf_y) / (m_gen * lam)))
                    carriage_rec_cand_idx.append(cand_i_cur)
                if use_custom_sensor_datum:
                    rel_sens_x_raw = float(cx_sensor_rel @ full_vec)
                    rel_sens_y_raw = float(cy_sensor_rel @ full_vec)
                    sensor_rec_x.append((freq_hz, (rel_sens_x_raw * pf_x) / (m_gen * lam)))
                    sensor_rec_y.append((freq_hz, (rel_sens_y_raw * pf_y) / (m_gen * lam)))
                    sensor_rec_cand_idx.append(cand_i_cur)

                # Capture 3-axis (`psd_xyz`) toolhead pitch/whip modes with significant out-of-plane Z
                # motion excited by horizontal X/Y acceleration (e.g. Voron Tap / soft toolhead mounts).
                if has_nozzle and freq_hz <= MAX_FREQ_HZ and (noz_norm / max(th_norm, 1e-6)) >= 1.35:
                    rel_z_raw = float(cz_rel @ full_vec)
                    u_noz_3d = math.hypot(rel_x_raw, rel_y_raw, rel_z_raw)
                    if u_noz_3d > 1e-12 and abs(rel_z_raw) / u_noz_3d >= 0.25:
                        if abs(rel_x_raw) / u_noz_3d >= 0.15 and abs(pf_x) > 1e-12:
                            pitch3d_noz_raw_x.append((freq_hz, (u_noz_3d * abs(pf_x)) / m_gen, cand_i_cur))
                        if abs(rel_y_raw) / u_noz_3d >= 0.15 and abs(pf_y) > 1e-12:
                            pitch3d_noz_raw_y.append((freq_hz, (u_noz_3d * abs(pf_y)) / m_gen, cand_i_cur))
                    if use_custom_sensor_datum and adxl_src not in ("x_carriage", "bed"):
                        rel_sens_z_raw = float(cz_sensor_rel @ full_vec)
                        u_sens_3d = math.hypot(rel_sens_x_raw, rel_sens_y_raw, rel_sens_z_raw)
                        if u_sens_3d > 1e-12 and abs(rel_sens_z_raw) / u_sens_3d >= 0.25:
                            if abs(rel_sens_x_raw) / u_sens_3d >= 0.15 and abs(pf_x) > 1e-12:
                                pitch3d_sens_raw_x.append((freq_hz, (u_sens_3d * abs(pf_x)) / m_gen, cand_i_cur))
                            if abs(rel_sens_y_raw) / u_sens_3d >= 0.15 and abs(pf_y) > 1e-12:
                                pitch3d_sens_raw_y.append((freq_hz, (u_sens_3d * abs(pf_y)) / m_gen, cand_i_cur))

        candidates.append(
            {
                "lam": lam,
                "full_vec": full_vec,
                "freq_hz": freq_hz,
                "dom_axis": dom_axis,
                "part": part,
                "trans": trans,
                "rot": rot,
                "noz_rel": noz_rel,
                "noz_norm": noz_norm,
                "th_norm": th_norm,
                "noz_th_diff_norm": noz_th_diff_norm,
                "is_isolated_panel_drum": is_isolated_panel_drum,
                "is_bed_z_mode": is_bed_z_mode,
                "is_mount_mode": is_mount_mode if lam > 1.0 else False,
                "u_feet_share": u_feet_share,
                "rec_x": rec_x,
                "rec_y": rec_y,
                "acc_th": acc_th,
                "acc_noz": acc_noz,
                "noz_part": noz_part,
                "frame_ke_share": frame_ke_share,
                "gantry_ke_share": gantry_ke_share,
                "th_ke_share": th_ke_share,
                "bed_ke_share": bed_ke_share,
                "frame_amp": frame_amp,
                "gantry_amp": gantry_amp,
                "is_torsional": is_torsional,
            }
        )

    # B-14: mount (feet / suspension) rigid-body modes couple to each drive axis through their
    # FE modal receptance: inertia relief of the static compliance + free-frame reduced mass.
    # Evaluate before structural_damping_by_load so the static MSE load vectors use the exact
    # axis mount decoupling weights (preventing soft-pad / overhead-line static reaction artifacts).
    k_belt_x = k_motor_x = k_bracket_x = k_drive_x = 0.0
    k_belt_y = k_motor_y = k_bracket_y = k_drive_y = 0.0
    m_x_eff = float(assembly.x_moving_mass_kg)
    m_y_eff = float(assembly.y_moving_mass_kg)
    if not modes_only:
        k_belt_x, k_motor_x, k_bracket_x, k_drive_x, m_x_eff = _drive_axis_stiffness_n_per_m(assembly, "X")
        k_belt_y, k_motor_y, k_bracket_y, k_drive_y, m_y_eff = _drive_axis_stiffness_n_per_m(assembly, "Y")
        mount_x = solve_mount_coupled_axis(
            mount_modes, "X", c_struct_fe_x, 1.0 / max(k_drive_x, 1.0), m_x_eff,
            allow_negative_mount_residues=mount_is_suspended,
            c_floor_m_per_n=c_struct_fixed_x,
        )
        mount_y = solve_mount_coupled_axis(
            mount_modes, "Y", c_struct_fe_y, 1.0 / max(k_drive_y, 1.0), m_y_eff,
            allow_negative_mount_residues=mount_is_suspended,
            c_floor_m_per_n=c_struct_fixed_y,
        )
    elif has_feet and mount_modes:
        mount_x = solve_mount_coupled_axis(
            mount_modes, "X", c_struct_fe_x, 0.0, m_x_eff,
            allow_negative_mount_residues=mount_is_suspended,
            c_floor_m_per_n=c_struct_fixed_x,
        )
        mount_y = solve_mount_coupled_axis(
            mount_modes, "Y", c_struct_fe_y, 0.0, m_y_eff,
            allow_negative_mount_residues=mount_is_suspended,
            c_floor_m_per_n=c_struct_fixed_y,
        )
    else:
        mount_x = {"inertia_relief_weight": 0.0}
        mount_y = {"inertia_relief_weight": 0.0}

    ir_weights = (
        (float(mount_x["inertia_relief_weight"]), float(mount_y["inertia_relief_weight"]))
        if has_feet and mount_modes
        else None
    )

    # Structural damping from the parts: modal strain energy of the mount-decoupled elastic
    # deflection under the X and Y inertial load patterns (fea/modal_damping.py).
    # Isolators are excluded from this elastic-frame sum; their exact viscoelastic dissipation
    # enters every FE eigenmode via _candidate_mode_zeta (exclude=()) and enters the drive mode
    # via two-body mount coupling (compute_mount_coupled_damping).
    f_elastic_hz = [
        float(c["freq_hz"])
        for c in candidates
        if not c["is_mount_mode"] and float(c["freq_hz"]) >= 5.0
    ]
    if not f_elastic_hz:
        f_elastic_hz = [
            math.sqrt(float(lam)) / (2.0 * math.pi) for lam in eigvals if float(lam) > 0.0
        ]
        f_elastic_hz = [f for f in f_elastic_hz if f >= 5.0]
    struct_damping, struct_damping_xy = structural_damping_by_load(
        assembly,
        system,
        (fx_exc, fy_exc),
        lu_solver=lu_solver,
        freq_hz=(f_elastic_hz[0] if f_elastic_hz else None),
        inertia_relief_weights=ir_weights,
    )
    system.store(("modal_damping", "structural"), struct_damping)
    system.store(("modal_damping", "structural_x"), struct_damping_xy[0])
    system.store(("modal_damping", "structural_y"), struct_damping_xy[1])
    # Polymer 2-wall insert damping is weighted by X-beam strain energy inside modal_damping.py.
    struct_zeta = min(0.14, struct_damping.damping_ratio)
    # Each axis's drive mode deflects the structure under its own inertial load, so its frame share
    # takes that load's damping; the combined value stays for the receptance and mount modes.
    struct_zeta_x = min(0.14, struct_damping_xy[0].damping_ratio)
    struct_zeta_y = min(0.14, struct_damping_xy[1].damping_ratio)
    # Catalog feet damping is now modeled physically via per-foot loss_factor in modal MSE and
    # two-body coupled mount-mode damping (never a flat additive offset on frame_damping_ratio).
    # Preserve explicit user overrides of frame_feet.damping_delta as a delta relative to baseline
    # (matching gantry_bracket.damping_delta so pinning to baseline is bit-identical).
    ov_ff = assembly.spec.model_overrides.frame_feet
    feet_ov_dd = (
        float(ov_ff.damping_delta) - float(feet_cfg.get("baseline_damping_delta", 0.0))
        if (has_feet and ov_ff.damping_delta is not None)
        else 0.0
    )
    modal_frame_zeta = min(0.14, max(1e-4, struct_zeta + feet_ov_dd))
    moving_part_dofs = [
        6 * i + d for i in (*gantry_only_indices, *th_all_indices, *bed_all_indices) for d in range(3)
    ]
    cand_freqs = np.array([float(c["freq_hz"]) for c in candidates], dtype=float)
    cand_motion = (
        np.array([c["full_vec"][moving_part_dofs] for c in candidates], dtype=float)
        if candidates and moving_part_dofs
        else np.zeros((len(candidates), 0), dtype=float)
    )
    res_rec_x = _resonance_pooled_residues(
        cand_freqs, cand_motion, np.array([c["rec_x"] for c in candidates], dtype=float), modal_frame_zeta
    )
    res_rec_y = _resonance_pooled_residues(
        cand_freqs, cand_motion, np.array([c["rec_y"] for c in candidates], dtype=float), modal_frame_zeta
    )
    rx_max = float(np.max(res_rec_x)) if candidates else 0.0
    ry_max = float(np.max(res_rec_y)) if candidates else 0.0
    rot_node_ids: list[str] = []
    for nid in (
        assembly.toolhead_node_id,
        assembly.toolhead_mount_base_node_id,
        assembly.toolhead_junction_node_id,
        assembly.toolhead_cog_node_id,
        assembly.nozzle_node_id,
        assembly.bed_node_id,
        "toolhead",
        "toolhead_chassis",
        "toolhead_cog",
        "nozzle_tip",
        "y_rail_car_l",
        "y_rail_car_r",
        "y_car_l",
        "y_car_r",
        "x_beam_l",
        "x_beam_r",
        "g_fl",
        "g_fr",
        "g_rl",
        "g_rr",
        "pulley_fl",
        "pulley_fr",
        "pulley_rl",
        "pulley_rr",
        "col_g_fl",
        "col_g_fr",
        "col_g_rl",
        "col_g_rr",
        "bed_surface",
        "bed_frame",
        "bed_t_fl",
        "bed_t_fr",
        "bed_t_rear_mount",
        "bed_rail_fl",
        "bed_rail_fr",
        "bed_rail_rl",
        "bed_rail_rr",
        "bed_rail_r",
        "bed_v0_fl",
        "bed_v0_fr",
        "bed_v0_r",
        "bed_car_fl",
        "bed_car_fr",
        "bed_car_rl",
        "bed_car_rr",
        "z_bed_fl",
        "z_bed_fr",
        "z_bed_l",
        "z_bed_r",
        "z_bed_rl",
        "z_bed_rr",
        "z_arm_tip_fl",
        "z_arm_tip_fr",
        "z_arm_tip_r",
        "z_brg_lf",
        "z_brg_lr",
        "z_brg_rf",
        "z_brg_rr",
    ):
        if nid and nid in node_idx and nid not in rot_node_ids:
            rot_node_ids.append(nid)

    _cand_zeta_cache: dict[int, float] = {}

    def _candidate_mode_zeta(cand_i: int) -> float:
        cached = _cand_zeta_cache.get(cand_i)
        if cached is not None:
            return cached
        c_item = candidates[cand_i]
        f_k = float(c_item["freq_hz"])
        # Round frequency to 0.1 Hz for Zener panel loss caching while staying accurate to <0.5%
        f_q = round(f_k, 1) if f_k > 0.0 else None
        mode_classes = classify_elements(assembly, system, freq_hz=f_q)
        # Include isolator springs in per-mode MSE so hybrid elastic/rocking modes (and mount
        # modes) carry exact strain-energy-weighted viscoelastic foot damping.
        mode_bd = strain_energy_damping(
            system, mode_classes, (c_item["full_vec"][free_dofs],), exclude=()
        )
        z_k = float(min(0.75, max(1e-4, mode_bd.damping_ratio))) if mode_bd.total_energy_j > 0.0 else float(struct_zeta)
        _cand_zeta_cache[cand_i] = z_k
        return z_k

    mount_zeta = max(float(feet_cfg.get("mount_damping_ratio", 0.05)), 0.005) if has_feet else 0.05
    for mm in mount_modes:
        c_idx = mm.get("cand_idx")
        mm["mode_zeta"] = (
            max(_candidate_mode_zeta(int(c_idx)), 0.005) if c_idx is not None else mount_zeta
        )

    def _build_mode_shape(
        c: dict,
        cand_idx: int,
        mode_num: int,
        dom_axis: str,
        excited_axis: str,
        noz_norm: float,
        th_norm: float,
        part: list[float],
    ) -> tuple[ModeShape, float]:
        freq_hz = float(c["freq_hz"])
        frame_ke = max(0.0, float(c["frame_ke_share"]))
        gantry_ke = max(0.0, float(c["gantry_ke_share"]))
        th_ke = max(0.0, float(c["th_ke_share"]))
        bed_ke = max(0.0, float(c["bed_ke_share"]))

        raw_sub = {
            "toolhead": th_ke,
            "gantry": gantry_ke,
            "frame": frame_ke,
            "bed": bed_ke,
        }
        sub_tot = sum(raw_sub.values())
        if sub_tot <= 1e-12:
            raw_sub = {"toolhead": 0.0, "gantry": 0.0, "frame": 1.0, "bed": 0.0}
            sub_tot = 1.0
        sub_pct = {k: round(100.0 * v / sub_tot, 1) for k, v in raw_sub.items()}
        dom_sub = max(raw_sub, key=lambda k: raw_sub[k])
        diff_sub = round(100.0 - sum(sub_pct.values()), 1)
        sub_pct[dom_sub] = round(sub_pct[dom_sub] + diff_sub, 1)

        if not has_nozzle:
            whip_ratio = 1.0
            flop_pct = 0.0
        else:
            whip_ratio = round(min(10.0, max(0.0, noz_norm / max(th_norm, 1e-6))), 2)
            if noz_norm < 1e-6:
                flop_pct = 0.0
            else:
                flop_pct = round(
                    min(100.0, 100.0 * float(c["noz_th_diff_norm"]) / max(noz_norm, 1e-9)),
                    1,
                )

        rel_noz_bed = round(noz_norm, 3)

        trans = c["trans"]
        # Position scans (`modes_only`) do not draw the mode, so they skip its per-node vectors
        nodal_vectors = (
            {}
            if modes_only
            else {node.id: [round(float(v), 4) for v in trans[i]] for i, node in enumerate(assembly.nodes)}
        )
        rot = c["rot"]
        nodal_rotations = (
            {}
            if modes_only
            else {nid: [round(float(v), 4) for v in rot[node_idx[nid]]] for nid in rot_node_ids}
        )
        m_lbl, m_shake, m_fix, m_sev = _classify_mode_diagnosis(
            assembly=assembly,
            freq_hz=freq_hz,
            dom_axis=dom_axis,
            excited_axis=excited_axis,
            frame_ke_share=frame_ke,
            gantry_ke_share=gantry_ke,
            th_ke_share=th_ke,
            bed_ke_share=bed_ke,
            frame_amp=float(c["frame_amp"]),
            gantry_amp=float(c["gantry_amp"]),
            noz_amp=noz_norm,
            th_amp=th_norm,
            is_torsional=bool(c["is_torsional"]),
        )

        if (
            flop_pct >= 35.0
            or (whip_ratio >= 1.30 and noz_norm >= 0.35)
            or th_ke > max(gantry_ke, frame_ke, bed_ke)
        ):
            dom_area = "toolhead"
        elif m_lbl in ("Whole-Frame Y Sway", "Whole-Frame X Racking", "Frame Torsional Twist"):
            dom_area = "frame"
        elif m_lbl == "Bed Support Vibration":
            dom_area = "bed"
        elif m_lbl in ("Moving X-Gantry Flex", "Gantry & Y-Rail Flex", "Delta Tower & Arm Resonance"):
            dom_area = "gantry"
        else:
            dom_area = max(
                (("gantry", gantry_ke), ("frame", frame_ke), ("bed", bed_ke)),
                key=lambda kv: kv[1],
            )[0]

        if modes_only or not part_fields:
            # Position scans need the mode, its label and its accelerance, not the per-part fields
            th_part_flex: list[dict] = []
            mode_part_fields: dict[str, dict[str, Any]] = {}
        else:
            from printsim.fea.toolhead_parts import (
                compute_modal_toolhead_parts,
                compute_printer_part_fields,
            )

            phi_norm = np.hstack(
                [np.asarray(trans, dtype=np.float64), np.asarray(rot, dtype=np.float64)]
            ).ravel()
            th_part_flex = compute_modal_toolhead_parts(
                assembly=assembly,
                node_idx=node_idx,
                phi_vec=phi_norm,
                max_node_disp=1.0,
            )
            mode_part_fields = compute_printer_part_fields(
                assembly=assembly,
                node_idx=node_idx,
                u_vec=phi_norm,
                normalized=True,
            )
        th_mode_fields = {
            k: v for k, v in mode_part_fields.items() if k in ("toolhead_mount", "nozzle_stem")
        }

        c_k = (float(c["rec_x"]) + float(c["rec_y"])) / max(freq_hz**2, 1.0)
        mode_zeta = _candidate_mode_zeta(cand_idx)
        ms = ModeShape(
            mode_number=mode_num,
            frequency_hz=freq_hz,
            dominant_axis=dom_axis,
            toolhead_participation_xyz=part,
            nodal_vectors=nodal_vectors,
            nodal_rotations=nodal_rotations,
            excited_axis=excited_axis,
            mode_label=m_lbl,
            what_is_shaking=m_shake,
            how_to_fix=m_fix,
            severity=m_sev,
            subsystem_share_pct=sub_pct,
            nozzle_whip_ratio=whip_ratio,
            toolhead_flop_pct=flop_pct,
            relative_nozzle_bed_amp=rel_noz_bed,
            dominant_problem_area=dom_area,
            toolhead_part_flex=th_part_flex,
            toolhead_mode_fields=th_mode_fields,
            mode_part_fields=mode_part_fields,
            accelerance_toolhead_xy=(float(c["acc_th"][0]), float(c["acc_th"][1])),
            accelerance_nozzle_xy=(float(c["acc_noz"][0]), float(c["acc_noz"][1])),
            nozzle_participation_xy=(float(c["noz_part"][0]), float(c["noz_part"][1])),
            damping_ratio=mode_zeta,
        )
        return ms, c_k

    modes: list[ModeShape] = []
    mode_cks: list[float] = []
    selected_candidates: list[dict] = []
    fallback_specs: list[tuple[dict, int, str, str, float, float, list[float]]] = []

    for cand_i, c in enumerate(candidates):
        dom_axis = c["dom_axis"]
        noz_rel = c["noz_rel"]
        rec_x = float(c["rec_x"])
        rec_y = float(c["rec_y"])
        part = c["part"]
        freq_hz = float(c["freq_hz"])
        noz_norm = float(c["noz_norm"])
        th_norm = float(c["th_norm"])

        r_tot = rec_x + rec_y
        if r_tot <= 1e-18:
            excited_axis = dom_axis if dom_axis in ("X", "Y") else "XY"
        elif rec_x >= 3.0 * rec_y:
            excited_axis = "X"
        elif rec_y >= 3.0 * rec_x:
            excited_axis = "Y"
        else:
            excited_axis = "XY"

        is_pure_vertical_z = dom_axis == "Z" and (
            bool(c["is_bed_z_mode"])
            or float(max(noz_rel[0], noz_rel[1])) < 0.15
            or (
                rx_max > 1e-18
                and ry_max > 1e-18
                and float(res_rec_x[cand_i]) < 0.05 * rx_max
                and float(res_rec_y[cand_i]) < 0.05 * ry_max
            )
        )

        c_feet_share = float(c.get("u_feet_share", 0.0))
        # Whole-printer rigid-body mount modes (feet sway/rock/bounce or overhead pendulum swing)
        # are reported in `mounting_dynamics`, never as the frame's structural elastic fundamental.
        is_extra_feet_mode = bool(c.get("is_mount_mode", False)) or (
            len(modes) >= 1 and c_feet_share > 0.72
        )
        if not c["is_isolated_panel_drum"] and not is_pure_vertical_z and not is_extra_feet_mode:
            if len(modes) < k_ret:
                ms, c_k = _build_mode_shape(
                    c, cand_i, len(modes) + 1, dom_axis, excited_axis, noz_norm, th_norm, part
                )
                modes.append(ms)
                mode_cks.append(c_k)
                selected_candidates.append(c)
        elif not modes and len(fallback_specs) < k_ret:
            fallback_specs.append((c, cand_i, dom_axis, excited_axis, noz_norm, th_norm, part))

    if not modes and fallback_specs:
        for c, cand_i, dom_axis, excited_axis, noz_norm, th_norm, part in fallback_specs:
            ms, c_k = _build_mode_shape(
                c, cand_i, len(modes) + 1, dom_axis, excited_axis, noz_norm, th_norm, part
            )
            modes.append(ms)
            mode_cks.append(c_k)
            selected_candidates.append(c)

    c_max = max(mode_cks, default=0.0)
    for m, c_k in zip(modes, mode_cks):
        if c_max <= 1e-30 or m.relative_nozzle_bed_amp < 1e-6:
            score = 0.0
        else:
            c_norm = max(0.0, c_k / c_max)
            amp_factor = min(1.0, max(0.0, m.relative_nozzle_bed_amp) / 0.30)
            freq_urgency = min(1.0, (140.0 / max(m.frequency_hz, 20.0)) ** 0.6)
            whip_boost = (
                1.0 + 0.15 * min(1.0, max(0.0, (m.nozzle_whip_ratio - 1.35) / 1.5))
                if m.relative_nozzle_bed_amp >= 0.25
                else 1.0
            )
            raw_score = 100.0 * (c_norm**0.5) * (0.15 + 0.85 * amp_factor) * freq_urgency * whip_boost
            score = round(min(100.0, max(0.0, raw_score)), 1)
        m.print_impact_score = score
        if score >= 75.0:
            m.print_impact_level = "critical"
        elif score >= 45.0:
            m.print_impact_level = "high"
        elif score >= 20.0:
            m.print_impact_level = "moderate"
        else:
            m.print_impact_level = "low"

    worst_print_mode_number = (
        max(modes, key=lambda m: (m.print_impact_score, -m.mode_number)).mode_number
        if modes
        else 1
    )
    fundamental = modes[0].frequency_hz if modes else 0.0

    # B-02 & B-14: Signed nozzle-to-bed modal receptance directly from the FE model
    # (no _geometric_car_freq truncation, no redundant Dunkerley overhang double-count).
    psd_zeta = struct_zeta  # shaper PSD and mount modes: structure only, no feet increment
    if modes_only:
        return ModalResult(
            fundamental_freq_hz=fundamental,
            modes=modes,
            frame_damping_ratio=modal_frame_zeta,
            worst_print_mode_number=worst_print_mode_number,
            structural_psd_damping_ratio=psd_zeta,
            structural_damping_x_ratio=struct_zeta_x,
            structural_damping_y_ratio=struct_zeta_y,
        )

    struct_x, norm_scanned_x = _receptance_structural_freq_and_psd(
        receptance_x,
        fundamental,
        damping_ratio=struct_zeta_x,
        cand_indices=receptance_cand_idx,
        mode_damping_fn=_candidate_mode_zeta,
    )
    struct_y, norm_scanned_y = _receptance_structural_freq_and_psd(
        receptance_y,
        fundamental,
        damping_ratio=struct_zeta_y,
        cand_indices=receptance_cand_idx,
        mode_damping_fn=_candidate_mode_zeta,
    )

    # Labels read from the eigen-solution by energy and inertia shares, never by first match
    # (`_panel_drum_frequency_hz`, `_toolhead_tilt_frequency_hz`).
    resolved_panel_drum = (
        _panel_drum_frequency_hz(
            eigvals,
            eigvecs,
            M_ff,
            free_dofs,
            n_dof,
            free_panel_mask,
            system.shell_blocks,
            modal_frame_zeta,
        )
        if has_panels
        else 0.0
    )
    nozzle_twist_freq = (
        _toolhead_tilt_frequency_hz(
            eigvals,
            eigvecs,
            M_ff,
            free_dofs,
            n_dof,
            [n.position_m for n in assembly.nodes],
            th_all_indices,
            modal_frame_zeta,
            mount_mode_mask=np.array(
                [float(c["u_feet_share"]) >= MOUNT_MODE_STRAIN_SHARE for c in candidates], dtype=bool
            ),
            solve_k_ff=(
                lu_solver.solve
                if lu_solver is not None
                else (lambda rhs: np.linalg.solve(K_ff, rhs))
            ),
        )
        if has_nozzle
        else None
    )
    if nozzle_twist_freq is None:
        nozzle_twist_freq = min(struct_x, struct_y)

    c_struct_x = float(mount_x["c_dyn_m_per_n"])
    c_struct_y = float(mount_y["c_dyn_m_per_n"])
    m_x_drive = float(mount_x["m_reduced_kg"])
    m_y_drive = float(mount_y["m_reduced_kg"])
    mount_mass_ratio_x = float(mount_x["mass_ratio"])
    mount_mass_ratio_y = float(mount_y["mass_ratio"])
    # CoreXY A/B belt tension mismatch: the two loops sit at different points of the belt's
    # low-tension stiffness toe, so k_A != k_B couples X and Y into a double peak.
    belt_dynamics = _belt_tension_state(assembly)
    cross_modes_x: list[tuple[float, float]] = []
    cross_modes_y: list[tuple[float, float]] = []
    cross_accel_x: tuple[float, float] | None = None
    cross_accel_y: tuple[float, float] | None = None
    kappa_belt = 0.0 if rigid_belts else float(belt_dynamics["coupling_kappa"])
    if abs(kappa_belt) > 1e-9:
        c_tot_x = c_struct_x + 1.0 / max(k_drive_x, 1.0)
        c_tot_y = c_struct_y + 1.0 / max(k_drive_y, 1.0)
        # Only the belt's share of each axis' compliance takes part in the A/B coupling
        s_belt_x = min(1.0, (1.0 / max(k_belt_x, 1.0)) / max(c_tot_x, 1e-18))
        s_belt_y = min(1.0, (1.0 / max(k_belt_y, 1.0)) / max(c_tot_y, 1e-18))
        kappa_eff = kappa_belt * math.sqrt(s_belt_x * s_belt_y)
        cpl = solve_corexy_cross_axis_coupling(
            1.0 / c_tot_x, 1.0 / c_tot_y, m_x_drive, m_y_drive, kappa_eff
        )
        # Carry the coupled-mode frequency shift into each axis through its moving mass (f ~ m^-1/2)
        m_x_drive *= (cpl["f_x_uncoupled_hz"] / max(cpl["f_x_hz"], 1e-9)) ** 2
        m_y_drive *= (cpl["f_y_uncoupled_hz"] / max(cpl["f_y_hz"], 1e-9)) ** 2
        cross_modes_x.append((cpl["f_y_hz"], cpl["cross_peak_in_x"]))
        cross_modes_y.append((cpl["f_x_hz"], cpl["cross_peak_in_y"]))
        cross_accel_x = (cpl["f_y_hz"], cpl["cross_accel_in_x"])
        cross_accel_y = (cpl["f_x_hz"], cpl["cross_accel_in_y"])
        belt_dynamics.update(
            {
                "effective_coupling": round(kappa_eff, 4),
                "coupled_x_hz": round(cpl["f_x_hz"], 2),
                "coupled_y_hz": round(cpl["f_y_hz"], 2),
                "cross_peak_in_x": round(cpl["cross_peak_in_x"], 3),
                "cross_peak_in_y": round(cpl["cross_peak_in_y"], 3),
            }
        )
    belt_dynamics["coupling_kappa"] = round(kappa_belt, 4)

    belt_x, motor_x, bracket_x, drive_x = _drive_axis_resonances_hz(assembly, "X")
    belt_y, motor_y, bracket_y, drive_y = _drive_axis_resonances_hz(assembly, "Y")

    scv_mm_s = assembly.spec.kinematics.square_corner_velocity_mm_s
    configured_accel = assembly.spec.kinematics.max_accel_mm_s2
    shaper_choice = assembly.spec.kinematics.input_shaper

    from printsim.fea.diagnostics_sim import compute_toolhead_board_substructure
    from printsim.schema.printer import UMBILICAL_RUBBING_CATALOG

    board_sub = compute_toolhead_board_substructure(assembly.spec)
    rub_cat = UMBILICAL_RUBBING_CATALOG.get(
        assembly.spec.effective_umbilical_rubbing, UMBILICAL_RUBBING_CATALOG["none"]
    )
    rub_floor_x = 0.0 if rigid_toolhead else float(rub_cat["psd_floor_delta_x"])
    rub_floor_y = 0.0 if rigid_toolhead else float(rub_cat["psd_floor_delta_y"])
    board_x_modes = [] if rigid_toolhead else list(board_sub["x_modes"])
    board_y_modes = [] if rigid_toolhead else list(board_sub["y_modes"])

    if use_custom_sensor_datum:
        struct_sens_x, norm_scanned_sens_x = _receptance_structural_freq_and_psd(
            sensor_rec_x,
            fundamental,
            damping_ratio=struct_zeta_x,
            cand_indices=sensor_rec_cand_idx,
            mode_damping_fn=_candidate_mode_zeta,
        )
        struct_sens_y, norm_scanned_sens_y = _receptance_structural_freq_and_psd(
            sensor_rec_y,
            fundamental,
            damping_ratio=struct_zeta_y,
            cand_indices=sensor_rec_cand_idx,
            mode_damping_fn=_candidate_mode_zeta,
        )
        r_key_x = "r_car_x" if adxl_src == "x_carriage" else "r_x"
        r_key_y = "r_car_y" if adxl_src == "x_carriage" else "r_y"
        c_struct_sens_x = float(
            solve_mount_coupled_axis(
                mount_modes, "X", c_struct_fe_sens_x, 1.0 / max(k_drive_x, 1.0), m_x_eff,
                residue_key=r_key_x,
                allow_negative_mount_residues=mount_is_suspended,
                c_floor_m_per_n=c_struct_fixed_sens_x,
            )["c_dyn_m_per_n"]
        )
        c_struct_sens_y = float(
            solve_mount_coupled_axis(
                mount_modes, "Y", c_struct_fe_sens_y, 1.0 / max(k_drive_y, 1.0), m_y_eff,
                residue_key=r_key_y,
                allow_negative_mount_residues=mount_is_suspended,
                c_floor_m_per_n=c_struct_fixed_sens_y,
            )["c_dyn_m_per_n"]
        )
    else:
        struct_sens_x, norm_scanned_sens_x, c_struct_sens_x = struct_x, norm_scanned_x, c_struct_x
        struct_sens_y, norm_scanned_sens_y, c_struct_sens_y = struct_y, norm_scanned_y, c_struct_y

    # Physical toolhead accelerometers measure absolute acceleration (including whole-printer mount modes);
    # the default nozzle-to-bed response tracks relative nozzle-bed motion where rigid-body sway cancels.
    sensor_reads_mount_adxl = bool(
        has_feet
        and use_custom_sensor_datum
        and adxl_src in ("x_carriage", "probe_carto", "probe_beacon", "toolhead_board")
    )

    def _resolve_pitch3d(raw_list: list[tuple[float, float, int]], default_z: float) -> list[tuple[float, float, float]]:
        return [
            (f_p, acc_3d, float(_candidate_mode_zeta(ci) or default_z))
            for f_p, acc_3d, ci in raw_list
        ]

    pitch3d_noz_x = _resolve_pitch3d(pitch3d_noz_raw_x, struct_zeta_x)
    pitch3d_noz_y = _resolve_pitch3d(pitch3d_noz_raw_y, struct_zeta_y)
    if use_custom_sensor_datum:
        pitch3d_sens_x = (
            _resolve_pitch3d(pitch3d_sens_raw_x, struct_zeta_x)
            if adxl_src not in ("x_carriage", "bed")
            else []
        )
        pitch3d_sens_y = (
            _resolve_pitch3d(pitch3d_sens_raw_y, struct_zeta_y)
            if adxl_src not in ("x_carriage", "bed")
            else []
        )
    else:
        pitch3d_sens_x = pitch3d_noz_x
        pitch3d_sens_y = pitch3d_noz_y

    shaper_x, shaper_graph_x = _recommend_shaper(
        "X",
        struct_sens_x,
        belt_x,
        motor_x,
        bracket_x,
        drive_x,
        c_struct_sens_x,
        m_x_drive,
        k_belt_x,
        k_motor_x,
        k_bracket_x,
        k_drive_x,
        configured_accel,
        shaper_choice,
        scv_mm_s=scv_mm_s,
        scanned_modes=_merge_psd_modes(norm_scanned_sens_x, cross_modes_x),
        psd_damping_ratio=struct_zeta_x,
        assembly=assembly,
        sensor_local_modes=board_x_modes,
        noise_floor_delta=rub_floor_x,
        system=system,
        lu_solver=lu_solver,
        struct_breakdown=struct_damping_xy[0],
        mount_modes=mount_modes,
        mount_mass_ratio=mount_mass_ratio_x,
        m_raw_moving_kg=m_x_eff,
        feet_override_damping_delta=feet_ov_dd,
        include_mount_adxl=sensor_reads_mount_adxl,
        pitch_3d_modes=pitch3d_sens_x,
    )
    shaper_y, shaper_graph_y = _recommend_shaper(
        "Y",
        struct_sens_y,
        belt_y,
        motor_y,
        bracket_y,
        drive_y,
        c_struct_sens_y,
        m_y_drive,
        k_belt_y,
        k_motor_y,
        k_bracket_y,
        k_drive_y,
        configured_accel,
        shaper_choice,
        scv_mm_s=scv_mm_s,
        scanned_modes=_merge_psd_modes(norm_scanned_sens_y, cross_modes_y),
        psd_damping_ratio=struct_zeta_y,
        assembly=assembly,
        sensor_local_modes=board_y_modes,
        noise_floor_delta=rub_floor_y,
        system=system,
        lu_solver=lu_solver,
        struct_breakdown=struct_damping_xy[1],
        mount_modes=mount_modes,
        mount_mass_ratio=mount_mass_ratio_y,
        m_raw_moving_kg=m_y_eff,
        feet_override_damping_delta=feet_ov_dd,
        include_mount_adxl=sensor_reads_mount_adxl,
        pitch_3d_modes=pitch3d_sens_y,
    )

    # A toolhead accelerometer measures absolute motion, so it also reads the whole-printer mount
    # modes. Peak height relative to the axis' main resonance (acceleration response to the same
    # swept force): (A_k / (2 zeta_mount_k)) / ((1 / m) / (2 zeta_main)) = m A_k zeta_main / zeta_mount_k.
    zeta_main_x = max(float(shaper_x.damping_ratio), 1e-3)
    zeta_main_y = max(float(shaper_y.damping_ratio), 1e-3)
    for mm in mount_modes:
        z_mk = max(float(mm.get("mode_zeta", mount_zeta)), 0.005)
        mm["adxl_x"] = min(1.0, m_x_eff * float(mm["a_x"]) * zeta_main_x / z_mk)
        mm["adxl_y"] = min(1.0, m_y_eff * float(mm["a_y"]) * zeta_main_y / z_mk)

    mounting_dynamics: dict | None = None
    if has_feet:
        bd_x_cmp = (shaper_x.damping_breakdown or {}).get("components") or {}
        bd_y_cmp = (shaper_y.damping_breakdown or {}).get("components") or {}
        mount_x["coupled_damping_delta"] = float(bd_x_cmp.get("mount", 0.0))
        mount_y["coupled_damping_delta"] = float(bd_y_cmp.get("mount", 0.0))
        mount_x["mount_energy_share"] = float((shaper_x.damping_breakdown or {}).get("mount_energy_share", 0.0))
        mount_y["mount_energy_share"] = float((shaper_y.damping_breakdown or {}).get("mount_energy_share", 0.0))
        printer_total_mass_kg = (
            max(float(assembly.total_mass_kg), 1.0) if has_bench_dof else mount_total_mass_kg
        )
        mounting_dynamics = _build_mounting_dynamics(
            assembly=assembly,
            feet_cfg=feet_cfg,
            mount_modes=mount_modes,
            total_mass_kg=printer_total_mass_kg,
            axis_x=mount_x,
            axis_y=mount_y,
            m_x_kg=m_x_eff,
            m_y_kg=m_y_eff,
            freq_x_hz=float(shaper_x.effective_freq_hz),
            freq_y_hz=float(shaper_y.effective_freq_hz),
        )

    adxl_vs_nozzle_diagnostic: dict | None = None
    if include_adxl_diagnostic and noz_idx != th_idx:
        # When a toolhead board PCB/Tap peak or non-nozzle sensor datum is active, compute the clean
        # nozzle-tip response so true nozzle ringing is tracked separately.
        if board_x_modes or rub_floor_x > 0.0 or use_custom_sensor_datum:
            noz_clean_shaper_x, noz_clean_graph_x = _recommend_shaper(
                "X",
                struct_x,
                belt_x,
                motor_x,
                bracket_x,
                drive_x,
                c_struct_x,
                m_x_drive,
                k_belt_x,
                k_motor_x,
                k_bracket_x,
                k_drive_x,
                configured_accel,
                shaper_choice,
                scv_mm_s=scv_mm_s,
                scanned_modes=_merge_psd_modes(norm_scanned_x, cross_modes_x),
                psd_damping_ratio=struct_zeta_x,
                assembly=assembly,
                fast_diagnostic=True,
                system=system,
                lu_solver=lu_solver,
                struct_breakdown=struct_damping_xy[0],
                mount_modes=mount_modes,
                mount_mass_ratio=mount_mass_ratio_x,
                m_raw_moving_kg=m_x_eff,
                feet_override_damping_delta=feet_ov_dd,
                include_mount_adxl=False,
                pitch_3d_modes=pitch3d_noz_x,
            )
        else:
            noz_clean_shaper_x, noz_clean_graph_x = shaper_x, shaper_graph_x

        if board_y_modes or rub_floor_y > 0.0 or use_custom_sensor_datum:
            noz_clean_shaper_y, noz_clean_graph_y = _recommend_shaper(
                "Y",
                struct_y,
                belt_y,
                motor_y,
                bracket_y,
                drive_y,
                c_struct_y,
                m_y_drive,
                k_belt_y,
                k_motor_y,
                k_bracket_y,
                k_drive_y,
                configured_accel,
                shaper_choice,
                scv_mm_s=scv_mm_s,
                scanned_modes=_merge_psd_modes(norm_scanned_y, cross_modes_y),
                psd_damping_ratio=struct_zeta_y,
                assembly=assembly,
                fast_diagnostic=True,
                system=system,
                lu_solver=lu_solver,
                struct_breakdown=struct_damping_xy[1],
                mount_modes=mount_modes,
                mount_mass_ratio=mount_mass_ratio_y,
                m_raw_moving_kg=m_y_eff,
                feet_override_damping_delta=feet_ov_dd,
                include_mount_adxl=False,
                pitch_3d_modes=pitch3d_noz_y,
            )
        else:
            noz_clean_shaper_y, noz_clean_graph_y = shaper_y, shaper_graph_y

        struct_car_x, norm_scanned_car_x = _receptance_structural_freq_and_psd(
            carriage_rec_x,
            fundamental,
            damping_ratio=struct_zeta_x,
            cand_indices=carriage_rec_cand_idx,
            mode_damping_fn=_candidate_mode_zeta,
        )
        struct_car_y, norm_scanned_car_y = _receptance_structural_freq_and_psd(
            carriage_rec_y,
            fundamental,
            damping_ratio=struct_zeta_y,
            cand_indices=carriage_rec_cand_idx,
            mode_damping_fn=_candidate_mode_zeta,
        )
        c_struct_carriage_x = float(
            solve_mount_coupled_axis(
                mount_modes, "X", c_struct_fe_car_x, 1.0 / max(k_drive_x, 1.0), m_x_eff,
                residue_key="r_car_x",
                allow_negative_mount_residues=mount_is_suspended,
                c_floor_m_per_n=c_struct_fixed_car_x,
            )["c_dyn_m_per_n"]
        )
        c_struct_carriage_y = float(
            solve_mount_coupled_axis(
                mount_modes, "Y", c_struct_fe_car_y, 1.0 / max(k_drive_y, 1.0), m_y_eff,
                residue_key="r_car_y",
                allow_negative_mount_residues=mount_is_suspended,
                c_floor_m_per_n=c_struct_fixed_car_y,
            )["c_dyn_m_per_n"]
        )

        car_shaper_x, car_graph_x = _recommend_shaper(
            "X",
            struct_car_x,
            belt_x,
            motor_x,
            bracket_x,
            drive_x,
            c_struct_carriage_x,
            m_x_drive,
            k_belt_x,
            k_motor_x,
            k_bracket_x,
            k_drive_x,
            configured_accel,
            shaper_choice,
            scv_mm_s=scv_mm_s,
            scanned_modes=_merge_psd_modes(norm_scanned_car_x, cross_modes_x),
            psd_damping_ratio=struct_zeta_x,
            assembly=assembly,
            fast_diagnostic=True,
            sensor_local_modes=board_x_modes,
            noise_floor_delta=rub_floor_x,
            system=system,
            lu_solver=lu_solver,
            struct_breakdown=struct_damping_xy[0],
            mount_modes=mount_modes,
            mount_mass_ratio=mount_mass_ratio_x,
            m_raw_moving_kg=m_x_eff,
            feet_override_damping_delta=feet_ov_dd,
            include_mount_adxl=has_feet,
        )
        car_shaper_y, car_graph_y = _recommend_shaper(
            "Y",
            struct_car_y,
            belt_y,
            motor_y,
            bracket_y,
            drive_y,
            c_struct_carriage_y,
            m_y_drive,
            k_belt_y,
            k_motor_y,
            k_bracket_y,
            k_drive_y,
            configured_accel,
            shaper_choice,
            scv_mm_s=scv_mm_s,
            scanned_modes=_merge_psd_modes(norm_scanned_car_y, cross_modes_y),
            psd_damping_ratio=struct_zeta_y,
            assembly=assembly,
            fast_diagnostic=True,
            sensor_local_modes=board_y_modes,
            noise_floor_delta=rub_floor_y,
            system=system,
            lu_solver=lu_solver,
            struct_breakdown=struct_damping_xy[1],
            mount_modes=mount_modes,
            mount_mass_ratio=mount_mass_ratio_y,
            m_raw_moving_kg=m_y_eff,
            feet_override_damping_delta=feet_ov_dd,
            include_mount_adxl=has_feet,
        )

        def _build_adxl_diag_axis(
            sensor_gr: AxisShaperGraph,
            car_sh: InputShaperRecommendation,
            car_gr: AxisShaperGraph,
            noz_sh: InputShaperRecommendation,
            noz_gr: AxisShaperGraph,
            c_noz_fe: float,
            c_car_fe: float,
            axis_board_modes: list[tuple[float, float, float]],
            axis_rub_floor: float,
        ) -> dict:
            def on_sensor_bins(graph: AxisShaperGraph) -> np.ndarray:
                psd = graph.raw_psd
                if not np.array_equal(graph.freqs_hz, sensor_gr.freqs_hz):
                    psd = np.interp(sensor_gr.freqs_hz, graph.freqs_hz, psd, left=0.0, right=0.0)
                return psd
            car_peak = float(car_sh.effective_freq_hz)
            noz_peak = float(noz_sh.effective_freq_hz)
            ratio = float(c_noz_fe / max(c_car_fe, 1e-12))
            has_div = bool(
                car_gr.recommended_shaper != noz_gr.recommended_shaper
                or abs(car_peak - noz_peak) >= 3.0
                or ratio >= 1.25
                or bool(axis_board_modes)
            )
            out_ax: dict[str, Any] = {
                "carriage_peak_hz": round(car_peak, 1),
                "nozzle_peak_hz": round(noz_peak, 1),
                "nozzle_damping_ratio": noz_sh.damping_ratio,
                "nozzle_to_carriage_ratio": round(ratio, 3),
                "carriage_recommended_shaper": car_gr.recommended_shaper,
                "carriage_recommended_freq_hz": round(float(car_gr.recommended_freq_hz), 1),
                "carriage_max_accel_mm_s2": round(float(car_sh.max_accel_mm_s2), 0),
                "nozzle_recommended_shaper": noz_gr.recommended_shaper,
                "nozzle_recommended_freq_hz": round(float(noz_gr.recommended_freq_hz), 1),
                "nozzle_max_accel_mm_s2": round(float(noz_sh.max_accel_mm_s2), 0),
                "carriage_raw_psd": np.round(on_sensor_bins(car_gr), 3).tolist(),
                "has_significant_divergence": has_div,
            }
            if noz_gr is not sensor_gr:
                out_ax["nozzle_raw_psd"] = on_sensor_bins(noz_gr).tolist()
            if axis_board_modes or axis_rub_floor > 0.0:
                out_ax["sensor_secondary_peak_hz"] = (
                    round(float(axis_board_modes[0][0]), 1) if axis_board_modes else None
                )
            return out_ax

        adxl_vs_nozzle_diagnostic = {
            "x": _build_adxl_diag_axis(
                shaper_graph_x,
                car_shaper_x,
                car_graph_x,
                noz_clean_shaper_x,
                noz_clean_graph_x,
                c_struct_fe_x,
                c_struct_fe_car_x,
                board_x_modes,
                rub_floor_x,
            ),
            "y": _build_adxl_diag_axis(
                shaper_graph_y,
                car_shaper_y,
                car_graph_y,
                noz_clean_shaper_y,
                noz_clean_graph_y,
                c_struct_fe_y,
                c_struct_fe_car_y,
                board_y_modes,
                rub_floor_y,
            ),
            "accelerometer_source": adxl_src,
            "board_preset_id": board_sub["board_preset_id"],
            "board_mount_type": board_sub.get("board_mount_type"),
            "board_resonance_hz": board_sub["board_resonance_hz"],
            "sensor_resonance_hz": board_sub.get("sensor_resonance_hz"),
            "pcb_artifact_detected": bool(board_sub["pcb_artifact_detected"]),
        }

    limiting = shaper_y if shaper_y.max_accel_mm_s2 <= shaper_x.max_accel_mm_s2 else shaper_x
    other = shaper_x if limiting.axis == "Y" else shaper_y
    primary_src = limiting.primary_bottleneck
    _is_foc_servo_bn = assembly.spec.kinematics.drive_type == "foc_servo"
    _bn_label = (
        "FOC Servo Stiffness"
        if primary_src == "motor" and _is_foc_servo_bn
        else _BOTTLENECK_LABELS.get(primary_src, primary_src)
    )
    _bn_tip = (
        "Main limit: FOC servo loop stiffness (velocity/position bandwidth and bus voltage/inductance headroom) relative to moving inertia."
        if primary_src == "motor" and _is_foc_servo_bn
        else _BOTTLENECK_TIPS.get(primary_src, "")
    )
    accel_bottleneck = {
        "limiting_axis": limiting.axis,
        "primary_source": primary_src,
        "primary_label": _bn_label,
        "primary_share_pct": limiting.compliance_share_pct.get(primary_src, 0.0),
        "shares_pct": limiting.compliance_share_pct,
        "x_shares_pct": shaper_x.compliance_share_pct,
        "y_shares_pct": shaper_y.compliance_share_pct,
        "recommendation": _bn_tip,
    }

    # Per-mode exact root causes (Fox-Kapoor) & axis compliance shares
    tot_w_x = sum(
        float(c["rec_x"]) / max(float(c["freq_hz"]) ** 2, 1e-12)
        for c in candidates
        if not c["is_isolated_panel_drum"] and float(c["rec_x"]) > 0.0 and float(c["lam"]) > 1.0
    )
    tot_w_y = sum(
        float(c["rec_y"]) / max(float(c["freq_hz"]) ** 2, 1e-12)
        for c in candidates
        if not c["is_isolated_panel_drum"] and float(c["rec_y"]) > 0.0 and float(c["lam"]) > 1.0
    )

    elem_blocks, lumped_blocks = _precompute_modal_element_blocks(
        assembly, node_idx, system=system
    )
    mode_energy_data: list[tuple[dict[str, dict], float, dict[str, dict], float, float]] = []
    for m, c_m in zip(modes, selected_candidates):
        top_causes, u_groups, u_total, t_groups, t_total = _compute_mode_root_causes(
            full_vec=c_m["full_vec"],
            lam=float(c_m["lam"]),
            freq_hz=m.frequency_hz,
            elem_blocks=elem_blocks,
            lumped_blocks=lumped_blocks,
        )
        m.top_causes = top_causes

        if c_m["is_isolated_panel_drum"] or float(c_m["lam"]) <= 1.0:
            raw_x_pct = 0.0
            raw_y_pct = 0.0
        else:
            f2_safe = max(float(c_m["freq_hz"]) ** 2, 1e-12)
            wx_m = float(c_m["rec_x"]) / f2_safe
            wy_m = float(c_m["rec_y"]) / f2_safe
            raw_x_pct = 100.0 * wx_m / tot_w_x if tot_w_x > 1e-24 else 0.0
            raw_y_pct = 100.0 * wy_m / tot_w_y if tot_w_y > 1e-24 else 0.0

        m.x_axis_share_pct = round(raw_x_pct, 1)
        m.y_axis_share_pct = round(raw_y_pct, 1)
        raw_lim_pct = raw_x_pct if limiting.axis == "X" else raw_y_pct
        m.limiting_axis_share_pct = (
            m.x_axis_share_pct if limiting.axis == "X" else m.y_axis_share_pct
        )
        m.is_limiting_axis_mode = bool(
            m.limiting_axis_share_pct >= 5.0 or m.excited_axis in (limiting.axis, "XY")
        )
        mode_energy_data.append((u_groups, u_total, t_groups, t_total, raw_lim_pct))

    primary_mode: ModeShape | None = None
    primary_u_groups: dict[str, dict] = {}
    primary_u_total = 0.0
    primary_t_groups: dict[str, dict] = {}
    primary_t_total = 0.0
    if modes:
        max_lim_share = max(m.limiting_axis_share_pct for m in modes)
        if max_lim_share > 0.0:
            primary_idx = max(
                range(len(modes)),
                key=lambda idx: (
                    modes[idx].limiting_axis_share_pct,
                    mode_energy_data[idx][4],
                    -modes[idx].mode_number,
                ),
            )
        else:
            exact_matches = [
                idx for idx, m in enumerate(modes) if m.excited_axis == limiting.axis
            ]
            xy_matches = [idx for idx, m in enumerate(modes) if m.excited_axis == "XY"]
            if exact_matches:
                primary_idx = min(exact_matches, key=lambda idx: modes[idx].mode_number)
            elif xy_matches:
                primary_idx = min(xy_matches, key=lambda idx: modes[idx].mode_number)
            else:
                primary_idx = 0
        modes[primary_idx].is_primary_limiting_mode = True
        modes[primary_idx].is_limiting_axis_mode = True
        primary_mode = modes[primary_idx]
        primary_u_groups, primary_u_total, primary_t_groups, primary_t_total, _ = mode_energy_data[
            primary_idx
        ]

    # Share of the limiting axis' structural compliance still carried quasi-statically by the mount
    mount_lim = mount_x if limiting.axis == "X" else mount_y
    c_feet_lim = float(mount_lim["retained_mount_compliance_m_per_n"])
    c_struct_lim = c_struct_x if limiting.axis == "X" else c_struct_y
    feet_rock_frac = (
        min(0.99, c_feet_lim / max(c_struct_lim, 1e-18)) if (has_feet and c_feet_lim > 0.0) else 0.0
    )

    limiting_modal_summary = _build_limiting_modal_summary(
        assembly=assembly,
        limiting=limiting,
        other=other,
        primary_mode=primary_mode,
        primary_u_groups=primary_u_groups,
        primary_u_total=primary_u_total,
        primary_t_groups=primary_t_groups,
        primary_t_total=primary_t_total,
        ratio_lim=1.0,
        feet_rock_frac=feet_rock_frac,
    )

    belt_span_modes: dict | None = None
    if assembly.spec.architecture == "corexy":
        from printsim.fea.belt_drive_sim import compute_corexy_belt_span_modal_data

        belt_span_modes, per_mode_span_modes = compute_corexy_belt_span_modal_data(
            assembly,
            modes,
            shaper_x_hz=float(shaper_x.effective_freq_hz),
            shaper_y_hz=float(shaper_y.effective_freq_hz),
            system=system,
        )
        for m_obj, sp_list in zip(modes, per_mode_span_modes):
            m_obj.span_modes = sp_list

    return ModalResult(
        fundamental_freq_hz=fundamental,
        raw_eigen_freqs_hz=tuple(
            float(math.sqrt(max(float(lam), 0.0)) / (2.0 * math.pi)) for lam in eigvals
        ),
        modes=modes,
        shaper_x=shaper_x,
        shaper_y=shaper_y,
        shaper_graph_x=shaper_graph_x,
        shaper_graph_y=shaper_graph_y,
        recommended_max_accel_mm_s2=min(shaper_x.max_accel_mm_s2, shaper_y.max_accel_mm_s2),
        nozzle_pitch_twist_freq_hz=nozzle_twist_freq,
        panel_drum_freq_hz=resolved_panel_drum,
        frame_damping_ratio=modal_frame_zeta,
        accel_bottleneck=accel_bottleneck,
        worst_print_mode_number=worst_print_mode_number,
        limiting_modal_summary=limiting_modal_summary,
        adxl_vs_nozzle_diagnostic=adxl_vs_nozzle_diagnostic,
        mounting_dynamics=mounting_dynamics,
        belt_dynamics=belt_dynamics,
        belt_span_modes=belt_span_modes,
        structural_psd_damping_ratio=psd_zeta,
        structural_damping_x_ratio=struct_zeta_x,
        structural_damping_y_ratio=struct_zeta_y,
        damping_breakdown={
            "x": shaper_x.damping_breakdown,
            "y": shaper_y.damping_breakdown,
        },
        axis_mode_amplitudes={
            "x": axis_mode_amplitudes(modes, shaper_x, struct_zeta_x, "X", cross_accel_x),
            "y": axis_mode_amplitudes(modes, shaper_y, struct_zeta_y, "Y", cross_accel_y),
        },
    )


def axis_mode_amplitudes(
    modes: list[ModeShape],
    rec: InputShaperRecommendation | None,
    structural_zeta: float,
    axis: str,
    cross_mode: tuple[float, float] | None = None,
    window: float = 0.5,
    f_axis_hz: float | None = None,
) -> list[dict[str, Any]]:
    """Other modes the toolhead sees when ``axis`` rings, within ``window`` of the axis mode.

    Each is ``{freq_hz, label, source, toolhead_share, nozzle_share[, damping_ratio]}``: the mode's
    peak acceleration at the toolhead (carriage ADXL row) and at the nozzle, in the axis direction,
    relative to the axis mode's, for the axis' inertial load. A structural mode's accelerance
    residue ``A_k`` against the axis mode's ``1 / m_eff`` gives ``m_eff A_k zeta_axis / zeta_k``
    (the peak of a resonance is ``A / (2 zeta)``), using the mode's own MSE ``damping_ratio`` when
    populated (> 0) and falling back to ``structural_zeta`` otherwise. The drive's rotor-belt mode
    and the A/B belt-mismatch cross mode come from their own lumped models on the same basis. Not
    the compliance share: a mode can hold a large share of the static compliance and still ring
    little at the toolhead, or the reverse. ``f_axis_hz`` centres the window on the axis mode at
    another bed position.
    """
    if rec is None or rec.effective_freq_hz <= 0.0 or rec.moving_mass_kg <= 0.0:
        return []
    f_axis = float(f_axis_hz) if f_axis_hz else float(rec.effective_freq_hz)
    zeta_axis = max(float(rec.damping_ratio), 1e-3)
    zeta_default = max(float(structural_zeta), 1e-3)
    idx = 0 if axis.upper() == "X" else 1
    out: list[dict[str, Any]] = []
    for m in modes:
        if abs(m.frequency_hz - f_axis) > window * f_axis:
            continue
        zeta_k = max(float(m.damping_ratio), 1e-3) if float(m.damping_ratio) > 0.0 else zeta_default
        scale = rec.moving_mass_kg * zeta_axis / zeta_k
        out.append(
            {
                "freq_hz": round(float(m.frequency_hz), 2),
                "label": m.mode_label,
                "source": "structure",
                "damping_ratio": round(zeta_k, 5),
                "toolhead_share": round(scale * float(m.accelerance_toolhead_xy[idx]), 4),
                "nozzle_share": round(scale * float(m.accelerance_nozzle_xy[idx]), 4),
            }
        )
    for freq_hz, share, label, source in (
        (*(rec.drive_second_mode or (0.0, 0.0)), "Drive rotor-belt antiphase mode", "drive"),
        (*(cross_mode or (0.0, 0.0)), "Other axis through A/B belt mismatch", "belt_mismatch"),
    ):
        if freq_hz > 0.0 and share > 0.0 and abs(freq_hz - f_axis) <= window * f_axis:
            out.append(
                {
                    "freq_hz": round(float(freq_hz), 2),
                    "label": label,
                    "source": source,
                    "toolhead_share": round(float(share), 4),
                    "nozzle_share": round(float(share), 4),
                }
            )
    out.sort(key=lambda d: d["freq_hz"])
    return out

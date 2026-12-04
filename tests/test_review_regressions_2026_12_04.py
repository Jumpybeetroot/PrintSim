"""Regression tests for all findings in docs/CODE_AND_MATH_REVIEW_2026-12-04.md."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from printsim.engine.evaluator import evaluate_printer
from printsim.engine.pareto import (
    evaluate_pareto_batch,
    finalize_pareto_from_evaluations,
)
from printsim.fea.beam3d import (
    assemble_global_system,
    element_internal_forces,
)
from printsim.fea.modal import solve_modal_fea
from printsim.gcode.parser import parse_gcode
from printsim.gcode.simulator import simulate_gcode
from printsim.gcode.trajectory import gcode_trajectory, plan_moves
from printsim.geometry import AssemblyModel, StructuralMember, StructuralNode
from printsim.geometry.builder import build_assembly
from printsim.kinematics.solvers import (
    analyze_kinematics,
    compute_drive_stiffness_details_n_per_m,
)
from printsim.schema import PrinterSpec, get_material, get_profile
from printsim.thermal.chamber import simulate_chamber_and_cpap
from printsim.thermal.hotend import simulate_hotend_thermal

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BEDSLINGER_YAML = REPO_ROOT / "examples" / "cartesian_bedslinger.yaml"
RENOCART_YAML = REPO_ROOT / "examples" / "box_cartesian_renocart.yaml"


# ---------------------------------------------------------------------------
# P1 #1: Pareto optimizer must not recommend colliding/infeasible designs
# ---------------------------------------------------------------------------


def test_pareto_all_infeasible_returns_empty_frontier_and_retains_flags():
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    spec.kinematics.build_volume_mm = (560.0, 560.0, 560.0)

    records = evaluate_pareto_batch(spec, [[0] * 12])
    result = finalize_pareto_from_evaluations(spec, records)

    assert result.baseline.feasible is False
    assert "collision" in result.baseline.failed_constraints
    assert result.pareto_front == []


def test_pareto_mixed_pool_ranks_only_feasible_candidates():
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    records = evaluate_pareto_batch(spec, [[0] * 12])
    # Mark a synthetic copy of the first record as infeasible to form a mixed pool
    infeasible_rec = dict(records[0])
    infeasible_rec["genes"] = [1] + [0] * 11
    infeasible_rec["feasible"] = False
    infeasible_rec["g"] = [1.0, -1.0, -1.0, -1.0, -1.0]
    infeasible_rec["total_cost_usd"] = 1.0
    infeasible_rec["f"] = [1.0, -1e9, 0.0]  # dominates every feasible record if it leaks

    result = finalize_pareto_from_evaluations(spec, [records[0], infeasible_rec])
    assert result.evaluations == 3  # baseline and both distinct candidates
    assert len(result.pareto_front) >= 1
    assert all(pt.feasible for pt in result.pareto_front)
    assert all(pt.failed_constraints == [] for pt in result.pareto_front)
    assert all(pt.total_cost_usd > infeasible_rec["total_cost_usd"] for pt in result.pareto_front)


def test_zero_flow_has_no_tuning_or_pareto_recommendation():
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    spec.toolhead.hotend.heater_power_w = 6.0
    report = evaluate_printer(spec, include_advanced_analysis=False, part_fields=False)
    assert report.thermal.max_volumetric_flow_mm3_s == 0
    assert report.pressure_advance is None
    records = evaluate_pareto_batch(spec, [[0] * 12])
    for baseline in (None, records[0]):
        result = finalize_pareto_from_evaluations(spec, records, baseline_evaluation=baseline)
        assert "no_sustainable_flow" in result.baseline.failed_constraints
        assert not result.baseline.feasible
        assert not result.pareto_front


def test_older_batch_baseline_retains_constraints_and_rejects_zero_capacity():
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    (record,) = evaluate_pareto_batch(spec, [[0] * 12])
    record.update(g=[1, -1, -1, -1, -1], feasible=False, safe_max_accel_mm_s2=0, max_flow_mm3_s=0)
    result = finalize_pareto_from_evaluations(spec, [record], baseline_evaluation=record)
    assert not result.baseline.feasible
    assert set(result.baseline.failed_constraints) == {"collision", "no_safe_acceleration", "no_sustainable_flow"}
    assert not result.pareto_front


def test_pareto_excludes_linear_drive_that_can_accelerate_but_cannot_cruise():
    spec = PrinterSpec.from_yaml(RENOCART_YAML)
    spec.gantry.x_drive_kind = "linear_motor"
    spec.issues.binding_rail_n = 20.0
    spec.gantry.linear_motor.continuous_force_n = 1.0
    spec.gantry.linear_motor.peak_force_n = 100.0
    kin = analyze_kinematics(build_assembly(spec))
    assert kin.motor_max_accel_mm_s2 > 0
    assert kin.motor_max_velocity_mm_s == 0
    (record,) = evaluate_pareto_batch(spec, [[0] * 12])
    legacy = dict(record, g=record["g"][:5], feasible=True)
    for candidate in (record, legacy):
        result = finalize_pareto_from_evaluations(spec, [candidate], baseline_evaluation=candidate)
        assert "no_sustainable_motion" in result.baseline.failed_constraints
        assert not result.pareto_front


# ---------------------------------------------------------------------------
# P1 #2: Linear-servo stiffness N/mm -> N/m conversion (factor 1,000)
# ---------------------------------------------------------------------------


def test_linear_servo_stiffness_conversion_one_and_two_movers():
    spec = PrinterSpec.from_yaml(RENOCART_YAML)
    spec.gantry.x_drive_kind = "linear_motor"
    spec.gantry.y_drive_kind = "linear_motor"
    spec.gantry.linear_motor.servo_stiffness_n_per_mm = 1500.0
    asm = build_assembly(spec)

    det_x = compute_drive_stiffness_details_n_per_m(asm, "X")
    det_y = compute_drive_stiffness_details_n_per_m(asm, "Y")

    # 1 mover on X -> 1.5 MN/m; 2 movers on Y -> 3.0 MN/m
    assert det_x["k_motor_axis_n_m"] == pytest.approx(1_500_000.0, rel=1e-6)
    assert det_y["k_motor_axis_n_m"] == pytest.approx(3_000_000.0, rel=1e-6)

    for det in (det_x, det_y):
        expected_k_drive = 1.0 / (
            1.0 / det["k_motor_axis_n_m"] + 1.0 / det["k_bracket_n_m"]
        )
        assert det["k_drive_n_m"] == pytest.approx(expected_k_drive, rel=1e-6)


# ---------------------------------------------------------------------------
# P1 #3: Bedslinger Y acceleration limit uses its effective Y motor & belt
# ---------------------------------------------------------------------------


def test_bedslinger_y_accel_respects_explicit_y_stepper_and_shared_fallback():
    base_spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    base_kin = analyze_kinematics(build_assembly(base_spec))

    # Shared-motor fallback: explicit copy of xy_stepper must match default
    same_y_spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    same_y_spec.kinematics.y_stepper = same_y_spec.kinematics.xy_stepper.model_copy(deep=True)
    same_y_kin = analyze_kinematics(build_assembly(same_y_spec))
    assert same_y_kin.motor_max_accel_x_mm_s2 == pytest.approx(base_kin.motor_max_accel_x_mm_s2, rel=1e-6)
    assert same_y_kin.motor_max_accel_y_mm_s2 == pytest.approx(base_kin.motor_max_accel_y_mm_s2, rel=1e-6)

    # Weak Y motor (10x lower holding torque) must drop Y accel & margin while X stays identical
    weak_y_spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    weak_y_spec.kinematics.y_stepper = weak_y_spec.kinematics.xy_stepper.model_copy(
        update={"holding_torque_nm": 0.042}
    )
    weak_y_kin = analyze_kinematics(build_assembly(weak_y_spec))

    assert weak_y_kin.motor_max_accel_x_mm_s2 == pytest.approx(base_kin.motor_max_accel_x_mm_s2, rel=1e-6)
    assert weak_y_kin.motor_max_accel_y_mm_s2 < base_kin.motor_max_accel_y_mm_s2 * 0.25
    assert weak_y_kin.motor_max_accel_mm_s2 == pytest.approx(weak_y_kin.motor_max_accel_y_mm_s2, rel=1e-6)
    assert weak_y_kin.torque_safety_margin < base_kin.torque_safety_margin * 0.2


# ---------------------------------------------------------------------------
# P1 #4: Linear drives derive velocity ceiling from installed linear_motor
# ---------------------------------------------------------------------------


def test_linear_motor_velocity_ceiling_full_and_hybrid():
    # Fully linear low ceiling (250 mm/s)
    spec_low = PrinterSpec.from_yaml(RENOCART_YAML)
    spec_low.gantry.x_drive_kind = "linear_motor"
    spec_low.gantry.y_drive_kind = "linear_motor"
    spec_low.gantry.linear_motor.max_velocity_mm_s = 250.0
    kin_low = analyze_kinematics(build_assembly(spec_low))
    assert kin_low.motor_max_velocity_mm_s == pytest.approx(250.0, rel=1e-6)

    # Fully linear high ceiling (5800 mm/s)
    spec_high = PrinterSpec.from_yaml(RENOCART_YAML)
    spec_high.gantry.x_drive_kind = "linear_motor"
    spec_high.gantry.y_drive_kind = "linear_motor"
    spec_high.gantry.linear_motor.max_velocity_mm_s = 5800.0
    kin_high = analyze_kinematics(build_assembly(spec_high))
    assert kin_high.motor_max_velocity_mm_s == pytest.approx(5800.0, rel=1e-6)

    # Hybrid (linear X @ 5800 mm/s, rotary Y): bounded by rotary Y axis
    spec_hybrid = PrinterSpec.from_yaml(RENOCART_YAML)
    spec_hybrid.gantry.x_drive_kind = "linear_motor"
    spec_hybrid.gantry.y_drive_kind = "belt"
    spec_hybrid.gantry.linear_motor.max_velocity_mm_s = 5800.0
    kin_hybrid = analyze_kinematics(build_assembly(spec_hybrid))
    assert kin_hybrid.motor_max_velocity_mm_s < 5800.0

    # Hybrid (linear X @ 250 mm/s, rotary Y): bounded by linear X axis
    spec_hybrid_low = PrinterSpec.from_yaml(RENOCART_YAML)
    spec_hybrid_low.gantry.x_drive_kind = "linear_motor"
    spec_hybrid_low.gantry.y_drive_kind = "belt"
    spec_hybrid_low.gantry.linear_motor.max_velocity_mm_s = 250.0
    kin_hybrid_low = analyze_kinematics(build_assembly(spec_hybrid_low))
    assert kin_hybrid_low.motor_max_velocity_mm_s == pytest.approx(250.0, rel=1e-6)


# ---------------------------------------------------------------------------
# P1 #5: Mixed XYZ moves respect Z velocity and acceleration limits
# ---------------------------------------------------------------------------


def test_plan_moves_projects_z_limits_on_diagonal_xy_and_pure_z():
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    kin = spec.kinematics

    # Pure XY, pure Z, and 45-degree XZ diagonal
    gcode = "\n".join(
        [
            "G1 X100 F12000",
            "G1 Z100 F6000",
            "G1 X200 Z200 F6000",
        ]
    )
    moves = parse_gcode(gcode)
    plan = plan_moves(moves, kin)

    # Move 0: pure XY -> uses XY limits
    assert plan.v_targets_mm_s[0] == pytest.approx(min(200.0, kin.max_velocity_mm_s), rel=1e-6)
    assert plan.accels_mm_s2[0] == pytest.approx(kin.max_accel_mm_s2, rel=1e-6)

    # Move 1: pure Z -> uses Z limits
    assert plan.v_targets_mm_s[1] == pytest.approx(kin.max_z_velocity_mm_s, rel=1e-6)
    assert plan.accels_mm_s2[1] == pytest.approx(kin.max_z_accel_mm_s2, rel=1e-6)

    # Move 2: 45-deg XZ diagonal -> projected Z speed & accel never exceed Z limits
    dz = abs(float(plan.dirs[2, 2]))
    assert dz == pytest.approx(math.sqrt(0.5), rel=1e-6)
    assert plan.v_targets_mm_s[2] * dz <= kin.max_z_velocity_mm_s + 1e-6
    assert plan.accels_mm_s2[2] * dz <= kin.max_z_accel_mm_s2 + 1e-6
    assert plan.v_targets_mm_s[2] * dz == pytest.approx(kin.max_z_velocity_mm_s, rel=1e-6)
    assert plan.accels_mm_s2[2] * dz == pytest.approx(kin.max_z_accel_mm_s2, rel=1e-6)


# ---------------------------------------------------------------------------
# P2 #6: Beam stress recovery includes consistent gravity load
# ---------------------------------------------------------------------------


def test_cantilever_gravity_and_tip_load_moment_recovery():
    mat = get_material("aluminum_6063_t5")
    prof = get_profile("extrusion_2020")
    length = 0.5
    g_acc = 9.80665

    n0 = StructuralNode(id="n0", position_m=np.array([0.0, 0.0, 0.0]), fixed=True, role="frame")
    n1 = StructuralNode(id="n1", position_m=np.array([length, 0.0, 0.0]), fixed=False, role="toolhead")
    member = StructuralMember("m0", "n0", "n1", prof, mat, role="frame")
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    asm = AssemblyModel(spec=spec, nodes=[n0, n1], members=[member])

    sys = assemble_global_system(asm)
    free = sys.free_dofs
    k_ff = sys.K[np.ix_(free, free)]

    def _solve(f_vec: np.ndarray) -> np.ndarray:
        u = np.zeros(sys.K.shape[0], dtype=float)
        u[free] = np.linalg.solve(k_ff, f_vec[free])
        return u

    # 1. Pure gravity self-weight
    u_grav = _solve(sys.F_grav)
    res_grav = element_internal_forces(
        member, n0.position_m, n1.position_m, u_grav, include_gravity=True, g_acc=g_acc
    )
    w = prof.area_m2 * mat.density_kg_m3 * g_acc
    expected_root_m = 0.5 * w * (length**2)
    assert res_grav["start_bending_moment_nm"] == pytest.approx(expected_root_m, rel=1e-4)
    assert res_grav["end_bending_moment_nm"] == pytest.approx(0.0, abs=1e-6)
    assert res_grav["max_bending_moment_nm"] == pytest.approx(expected_root_m, rel=1e-4)

    # 2. Pure tip load (no gravity): include_gravity=False gives exact P * L
    p_tip = 10.0
    f_tip = np.zeros_like(sys.F_grav)
    f_tip[6 + 2] = -p_tip
    u_tip = _solve(f_tip)
    res_tip = element_internal_forces(
        member, n0.position_m, n1.position_m, u_tip, include_gravity=False
    )
    assert res_tip["start_bending_moment_nm"] == pytest.approx(p_tip * length, rel=1e-4)
    assert res_tip["end_bending_moment_nm"] == pytest.approx(0.0, abs=1e-6)

    # Both supports now restrain translation but allow bending rotation.
    # The end moments vanish while the span carries w L²/8 at its centre.
    rotations = [4, 10]
    u_pinned = np.zeros_like(sys.F_grav)
    u_pinned[rotations] = np.linalg.solve(sys.K[np.ix_(rotations, rotations)], sys.F_grav[rotations])
    pinned = element_internal_forces(member, n0.position_m, n1.position_m, u_pinned, include_gravity=True)
    assert pinned["start_bending_moment_nm"] == pytest.approx(0.0, abs=1e-8)
    assert pinned["end_bending_moment_nm"] == pytest.approx(0.0, abs=1e-8)
    assert pinned["max_bending_moment_nm"] == pytest.approx(w * length**2 / 8)


# ---------------------------------------------------------------------------
# P2 #7: Peak instantaneous volumetric flow catches underextrusion
# ---------------------------------------------------------------------------


def test_gcode_simulator_uses_peak_instantaneous_flow_for_underextrusion():
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    asm = build_assembly(spec)
    kin_rep = analyze_kinematics(asm)
    th_rep = simulate_hotend_thermal(spec, filament_id="pla")
    modal_rep = solve_modal_fea(asm)

    gcode = "M204 S1000\nG1 X10 E1 F12000\n"
    vp = simulate_gcode(gcode, asm, modal=modal_rep, kinematics=kin_rep, thermal=th_rep)

    # Triangular move: v_peak = sqrt(a * d) = 100 mm/s -> peak flow = (1 * pi * 0.875^2 / 10) * 100 = 24.05 mm^3/s
    expected_peak = (1.0 * math.pi * (1.75 / 2.0) ** 2 / 10.0) * 100.0
    assert vp.peak_volumetric_flow_mm3_s == pytest.approx(expected_peak, rel=0.02)
    assert vp.segments[0].volumetric_flow_mm3_s == pytest.approx(expected_peak / 2)
    assert vp.peak_volumetric_flow_mm3_s > th_rep.max_volumetric_flow_mm3_s
    assert vp.underextrusion_segments >= 1

    # The short last segment starts at sqrt(2 a L) and brakes all the way to rest.
    # Its entry speed also sets its peak flow, even with a requested cruise fraction.
    braking = simulate_gcode(
        "G1 X100 F12000\nG1 X101 E0.08 F12000", asm, modal_rep, kin_rep, th_rep,
        minimum_cruise_ratio=0.5,
    )
    entry_speed = math.sqrt(2 * spec.kinematics.max_accel_mm_s2 * 1.0)
    expected_flow = 0.08 * math.pi * 0.875**2 * entry_speed
    assert braking.segments[-1].peak_speed_mm_s == pytest.approx(entry_speed)
    assert braking.segments[-1].duration_s == pytest.approx(entry_speed / spec.kinematics.max_accel_mm_s2)
    assert braking.peak_volumetric_flow_mm3_s == pytest.approx(expected_flow)
    assert braking.segments[-1].defect == "underextrusion"


# ---------------------------------------------------------------------------
# P2 #8: Unreachable hotend reports zero sustainable flow and unreachable status
# ---------------------------------------------------------------------------


def test_unreachable_hotend_reports_zero_flow_and_distinguishes_timeout():
    # Unreachable: 6 W heater cannot overcome ~10.1 W steady loss at 215 C
    spec_unreach = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    spec_unreach.toolhead.hotend.heater_power_w = 6.0
    th_unreach = simulate_hotend_thermal(spec_unreach, filament_id="pla")

    assert th_unreach.target_temp_reachable is False
    assert th_unreach.heatup_status == "unreachable"
    assert th_unreach.heatup_time_215c_s is None
    assert th_unreach.max_volumetric_flow_mm3_s == 0.0
    d = th_unreach.to_dict()
    assert d["target_temp_reachable"] is False
    assert d["heatup_status"] == "unreachable"
    assert d["heatup_time_215c_s"] is None

    # Timeout (reachable but slow): just above steady loss + high thermal mass
    spec_slow = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    spec_slow.toolhead.hotend.heater_power_w = th_unreach.steady_heat_loss_w + 1.5
    spec_slow.toolhead.hotend.block_mass_g = 400.0
    th_slow = simulate_hotend_thermal(spec_slow, filament_id="pla")
    assert th_slow.target_temp_reachable is True
    assert th_slow.heatup_status == "timeout"
    assert th_slow.heatup_time_215c_s is None


# ---------------------------------------------------------------------------
# P2 #9: Bed-only chamber heating cannot exceed bed setpoint
# ---------------------------------------------------------------------------


def test_bed_only_chamber_equilibrium_stays_at_or_below_bed_temp():
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    spec.frame.enclosed_panels = True
    spec.frame.top_panel = True
    spec.frame.chamber_insulation_mm = 50.0
    spec.frame.chamber_heater_id = "none"
    spec.toolhead.cpap_blower_id = "none"
    spec.bed.size_mm = (330.0, 330.0)
    spec.bed.target_temp_c = 70.0

    rep = simulate_chamber_and_cpap(spec, room_temp_c=22.0)
    assert rep.chamber_steady_temp_c <= spec.bed.target_temp_c
    assert rep.chamber_steady_temp_c > 22.0
    bed_ua = 11.0 * 0.33**2
    expected = (bed_ua * 70.0 + rep.enclosure_ua_w_per_k * 22.0) / (bed_ua + rep.enclosure_ua_w_per_k)
    assert rep.chamber_steady_temp_c == pytest.approx(expected)


def test_warmup_tolerance_cannot_override_insufficient_steady_heater_power():
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    hotend = spec.toolhead.hotend
    hotend.heatbreak_material = "copper_c110"
    hotend.heatbreak_length_mm = 5.0
    hotend.heatbreak_wall_mm = 0.8
    hotend.heatsink_thermal_resistance_k_w = 1.0
    hotend.heater_power_w = 76.172
    thermal = simulate_hotend_thermal(spec, target_temp_c=215.0)
    assert thermal.steady_heat_loss_w > hotend.heater_power_w
    assert not thermal.target_temp_reachable
    assert thermal.heatup_status == "unreachable"
    assert thermal.heatup_time_215c_s is None


# ---------------------------------------------------------------------------
# P2 #10: Slow segment respects max_duration_s time cap
# ---------------------------------------------------------------------------


def test_gcode_trajectory_caps_slow_segment_at_max_duration_s():
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    traj = gcode_trajectory(
        "G1 X100 F600",
        spec.kinematics,
        max_duration_s=1.5,
        dt_s=0.001,
        settle_s=0.0,
    )
    assert traj.move_end_s == pytest.approx(1.5, abs=1e-6)
    assert float(traj.t_s[-1]) == pytest.approx(1.5, abs=0.002)
    # 10 mm/s for 1.5 s -> ~15 mm (0.015 m)
    assert float(traj.pos_m[-1, 0]) == pytest.approx(0.015, abs=0.0005)

    # Cutting a cruising move short provides no physical stop or subsequent ringing window.
    traj_settle = gcode_trajectory(
        "G1 X100 F600",
        spec.kinematics,
        max_duration_s=1.5,
        dt_s=0.001,
        settle_s=0.2,
    )
    assert traj_settle.move_end_s == pytest.approx(1.5, abs=1e-6)
    assert traj_settle.meta["truncated"]
    assert float(traj_settle.t_s[-1]) == pytest.approx(1.5)
    assert float(traj_settle.pos_m[-1, 0]) == pytest.approx(0.015, abs=0.0005)
    assert float(traj_settle.vel_m_s[-1, 0]) == pytest.approx(0.010)

    completed = gcode_trajectory("G1 X1 F600", spec.kinematics, max_duration_s=1.5, settle_s=0.2)
    assert not completed.meta["truncated"]
    assert completed.duration_s == pytest.approx(completed.move_end_s + 0.2, abs=0.00005)
    assert float(completed.vel_m_s[-1, 0]) == 0.0


# ---------------------------------------------------------------------------
# P2 #11: Single-axis and pair G28 homing preserves unselected coordinates
# ---------------------------------------------------------------------------


def test_g28_homing_single_axis_pair_and_all():
    # Single axis: G28 X preserves Y and Z
    m_single = parse_gcode("G1 X30 Y40 Z20\nG28 X\nG1 X10\n")
    assert m_single[-1].start_mm == pytest.approx((0.0, 40.0, 20.0))
    assert m_single[-1].end_mm == pytest.approx((10.0, 40.0, 20.0))

    # Pair of axes: G28 X Z preserves Y
    m_pair = parse_gcode("G1 X30 Y40 Z20\nG28 X Z\nG1 X5\n")
    assert m_pair[-1].start_mm == pytest.approx((0.0, 40.0, 0.0))

    for cmd in ("G28 X0Y0Z0", "g28x0y0z0"):
        packed = parse_gcode(f"G1 X30 Y40 Z20\n{cmd}\nG1 X5")
        assert packed[-1].start_mm == pytest.approx((0.0, 0.0, 0.0))
    packed_pair = parse_gcode("G1 X30 Y40 Z20\nG28 X0Z0 (leave Y in place)\nG1 X5")
    assert packed_pair[-1].start_mm == pytest.approx((0.0, 40.0, 0.0))

    # Bare G28 resets all three
    m_all = parse_gcode("G1 X30 Y40 Z20\nG28\nG1 X5\n")
    assert m_all[-1].start_mm == pytest.approx((0.0, 0.0, 0.0))

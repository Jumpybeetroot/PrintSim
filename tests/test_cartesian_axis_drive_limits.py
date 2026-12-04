"""Independent-axis force, speed and belt limits for bedslingers and box Cartesians."""

from pathlib import Path

import pytest

from printsim.fea.modal import _reflected_rotor_mass_kg
from printsim.geometry.builder import build_assembly
from printsim.kinematics.solvers import analyze_kinematics
from printsim.schema import PrinterSpec

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
BED = "cartesian_bedslinger"
BOX = "box_cartesian_renocart"


def _spec(example):
    return PrinterSpec.from_yaml(EXAMPLES / f"{example}.yaml")


@pytest.mark.parametrize(("example", "y_loops"), [(BED, 1), (BOX, 2)])
def test_independent_y_belt_slip_and_preload(example, y_loops):
    spec = _spec(example)
    spec.gantry.y_belt = spec.gantry.belt.model_copy(update={"pretension_n": 1.0})
    kin = analyze_kinematics(build_assembly(spec))
    assert kin.belt_slip_risk
    assert kin.belt_slip_pretension_n == pytest.approx(1.0)
    assert kin.belt_max_accel_mm_s2 == 0.0
    assert kin.frame_belt_preload_n == pytest.approx(2 * (spec.gantry.belt.pretension_n + y_loops))
    spec.kinematics.max_accel_mm_s2 = 1.0
    assert analyze_kinematics(build_assembly(spec)).belt_slip_risk


def test_y_tight_side_and_shaft_have_their_own_limits():
    spec = _spec(BED)
    rating = spec.gantry.belt.max_working_tension_n
    spec.gantry.y_belt = spec.gantry.belt.model_copy(update={"pretension_n": rating + 1})
    kin = analyze_kinematics(build_assembly(spec))
    assert kin.belt_overtension_risk
    assert kin.belt_peak_tension_n > kin.belt_max_working_tension_n == rating
    assert kin.belt_max_accel_mm_s2 == 0.0
    assert kin.shaft_bending_risk
    spec.gantry.y_drive_kind = "linear_motor"
    kin = analyze_kinematics(build_assembly(spec))
    assert not kin.belt_overtension_risk
    assert not kin.shaft_bending_risk


def test_y_belt_drag_does_not_depend_on_the_x_belt():
    spec = _spec(BED)
    spec.gantry.y_belt = spec.gantry.belt.model_copy(deep=True)
    baseline = analyze_kinematics(build_assembly(spec))
    spec.gantry.belt.type = "gt3_10mm"
    new = analyze_kinematics(build_assembly(spec))
    assert spec.gantry.belt.rolling_drag_mult != spec.gantry.y_belt.rolling_drag_mult
    assert new.required_torque_y_nm == pytest.approx(baseline.required_torque_y_nm)
    assert new.required_torque_x_nm != pytest.approx(baseline.required_torque_x_nm)


@pytest.mark.parametrize(("example", "y_movers"), [(BED, 1), (BOX, 2)])
def test_linear_drive_uses_mover_mass_and_rated_force(example, y_movers):
    spec = _spec(example)
    spec.gantry.x_drive_kind = spec.gantry.y_drive_kind = "linear_motor"
    spec.gantry.belt.pretension_n = 200.0
    spec.gantry.linear_motor.mover_mass_g = 30.0
    light = build_assembly(spec)
    spec = spec.model_copy(deep=True)
    spec.gantry.linear_motor.mover_mass_g = 2800.0
    heavy = build_assembly(spec)
    assert heavy.x_moving_mass_kg - light.x_moving_mass_kg == pytest.approx(2.77)
    # The X mover travels along Y as well on a Box Cartesian.
    assert heavy.y_moving_mass_kg - light.y_moving_mass_kg == pytest.approx(
        2.77 * (y_movers + (example == BOX))
    )
    assert heavy.total_mass_kg - light.total_mass_kg == pytest.approx(2.77 * (1 + y_movers))
    assert _reflected_rotor_mass_kg(heavy, "X") == _reflected_rotor_mass_kg(heavy, "Y") == 0.0
    kin = analyze_kinematics(heavy)
    motor = spec.gantry.linear_motor
    expected_x = (motor.peak_force_n / 1.15 - kin.rail_friction_x_n) / heavy.x_moving_mass_kg
    expected_y = (y_movers * motor.peak_force_n / 1.15 - kin.rail_friction_y_n) / heavy.y_moving_mass_kg
    assert kin.motor_max_accel_x_mm_s2 == pytest.approx(1000 * expected_x)
    assert kin.motor_max_accel_y_mm_s2 == pytest.approx(1000 * expected_y)
    accel = spec.kinematics.max_accel_mm_s2 * 1e-3
    assert kin.required_thrust_x_n == pytest.approx(heavy.x_moving_mass_kg * accel + kin.rail_friction_x_n)
    assert kin.required_thrust_y_n == pytest.approx((heavy.y_moving_mass_kg * accel + kin.rail_friction_y_n) / y_movers)
    assert kin.torque_safety_margin == pytest.approx(motor.peak_force_n / max(kin.required_thrust_x_n, kin.required_thrust_y_n))
    assert kin.required_torque_peak_nm == kin.required_torque_x_nm == kin.required_torque_y_nm == 0.0
    assert kin.max_motor_rpm == 0.0
    assert kin.xy_motor_count == 1 + y_movers
    assert kin.frame_belt_preload_n == kin.belt_peak_tension_n == 0.0
    assert not (kin.belt_overtension_risk or kin.belt_slip_risk or kin.shaft_bending_risk)
    assert kin.to_dict()["motor_velocity_limit_source"] == "linear_motor_rating"


def test_hybrid_velocity_attribution_and_stalled_linear_axis():
    spec = _spec(BOX)
    spec.gantry.x_drive_kind = "linear_motor"
    spec.gantry.linear_motor.max_velocity_mm_s = 250
    slow = analyze_kinematics(build_assembly(spec))
    assert (slow.motor_velocity_limit_source, slow.motor_velocity_limit_axis) == ("linear_motor_rating", "X")
    spec.gantry.linear_motor.max_velocity_mm_s = 5800
    fast = analyze_kinematics(build_assembly(spec))
    assert (fast.motor_velocity_limit_source, fast.motor_velocity_limit_axis) == ("motor_voltage", "Y")
    spec.issues.binding_rail_n = 30
    spec.gantry.linear_motor.peak_force_n = 5
    stalled = analyze_kinematics(build_assembly(spec))
    assert stalled.motor_max_velocity_mm_s == stalled.motor_max_accel_mm_s2 == 0.0
    assert stalled.step_skip_risk


@pytest.mark.parametrize("mode", ["2wd", "awd"])
def test_box_y_stators_load_only_the_four_frame_mounts(mode):
    from printsim.fea.beam3d import assemble_global_system

    spec = _spec(BOX)
    spec.gantry.drive_mode = mode
    spec.gantry.y_drive_kind = "linear_motor"
    spec.gantry.linear_motor.stator_mass_g = 800
    light = build_assembly(spec)
    spec = spec.model_copy(deep=True)
    spec.gantry.linear_motor.stator_mass_g = 1400
    spec.kinematics.y_stepper.motor_mass_g += 1000  # Uninstalled motor must contribute zero.
    heavy = build_assembly(spec)
    assert heavy.x_moving_mass_kg == pytest.approx(light.x_moving_mass_kg)
    assert heavy.y_moving_mass_kg == pytest.approx(light.y_moving_mass_kg)
    assert heavy.total_mass_kg - light.total_mass_kg == pytest.approx(2 * 0.6)
    for corner in ("g_fl", "g_fr", "g_rl", "g_rr"):
        assert heavy.node_map[corner].lumped_mass_kg == pytest.approx(0.7)

    light_system, heavy_system = assemble_global_system(light), assemble_global_system(heavy)
    # Each end supports half of its stator. Confirm the lump enters the actual FE mass matrix.
    for direction in range(3):
        nodal_dofs = slice(direction, 6 * len(light.nodes), 6)
        difference = heavy_system.M.diagonal()[nodal_dofs] - light_system.M.diagonal()[nodal_dofs]
        assert difference.sum() == pytest.approx(1.2)


def test_linear_cruise_uses_continuous_thrust_and_only_drag_at_speed():
    spec = _spec(BED)
    spec.gantry.x_drive_kind = spec.gantry.y_drive_kind = "linear_motor"
    motor = spec.gantry.linear_motor
    initial = analyze_kinematics(build_assembly(spec))
    # Peak has enough reserve for some acceleration, while continuous thrust cannot hold Y speed.
    motor.continuous_force_n = 0.8 * initial.rail_friction_y_n
    limited = analyze_kinematics(build_assembly(spec))
    assert limited.motor_max_accel_mm_s2 > 0
    assert (limited.motor_max_velocity_mm_s, limited.motor_velocity_limit_source) == (0, "linear_motor_thrust")
    # Requiring 500 mm/s² of acceleration at cruise would wrongly reject this heavy mover.
    motor.mover_mass_g = 2800
    motor.continuous_force_n = motor.peak_force_n = 4.0
    running = analyze_kinematics(build_assembly(spec))
    assert 0 < running.motor_max_accel_mm_s2 < 500
    assert running.motor_max_velocity_mm_s == motor.max_velocity_mm_s


def test_winding_uses_installed_axis_rating_and_omits_linear_motor_thermals():
    from printsim.engine.evaluator import evaluate_printer
    from printsim.kinematics.motor_heat import xy_motor_heat_w

    spec = _spec(BED)
    spec.gantry.x_drive_kind = "linear_motor"
    y_motor = spec.kinematics.xy_stepper.model_copy(
        update={"rated_current_a": 0.8, "run_current_a": 1.0, "phase_resistance_ohm": 3.0}
    )
    spec.kinematics.y_stepper = y_motor
    report = evaluate_printer(spec, include_advanced_analysis=False)
    kin = report.kinematics
    assert kin.motor_winding_axis == "Y"
    assert kin.motor_overcurrent_risk
    assert kin.motor_rated_current_a == y_motor.rated_current_a
    assert kin.motor_heat_w_each == pytest.approx(2 * y_motor.run_current_a**2 * y_motor.phase_resistance_ohm)
    assert xy_motor_heat_w(spec) == kin.motor_heat_w_each
    assert any("Y stepper overcurrent" in line and "0.80 A rating" in line for line in report.diagnostics)
    spec.gantry.y_drive_kind = "linear_motor"
    linear = evaluate_printer(spec, include_advanced_analysis=False)
    payload = linear.kinematics.to_dict()
    assert payload["motor_winding_axis"] is None
    assert not payload["motor_overcurrent_risk"] and not payload["motor_thermal_risk"]
    assert "motor_est_temp_c" not in payload and "motor_heat_w_each" not in payload
    assert xy_motor_heat_w(spec) == 0
    assert not any("stepper overcurrent" in line or "winding thermal risk" in line for line in linear.diagnostics)


def test_foc_current_demand_below_rating_does_not_trigger_overcurrent():
    from printsim.kinematics.motor_heat import xy_motor_rms_current_a

    spec = _spec(BED)
    spec.gantry.x_drive_kind = "linear_motor"
    spec.kinematics.drive_type = "foc_servo"
    spec.kinematics.max_accel_mm_s2 = 1000
    spec.kinematics.y_stepper = spec.kinematics.xy_stepper.model_copy(
        update={"rated_current_a": 1.0, "run_current_a": 2.0, "holding_torque_nm": 0.7}
    )
    kin = analyze_kinematics(build_assembly(spec))
    y_motor = spec.kinematics.y_stepper
    expected = xy_motor_rms_current_a(y_motor, "foc_servo", kin.required_torque_y_nm)
    assert kin.motor_rms_current_a == pytest.approx(expected)
    assert kin.motor_rms_current_a < y_motor.rated_current_a < kin.motor_run_current_a
    assert not kin.motor_overcurrent_risk


def test_phantom_x_belt_never_flags_fatigue_or_printed_mount():
    from printsim.engine.evaluator import evaluate_printer

    spec = _spec(BED)
    spec.gantry.y_belt = spec.gantry.belt.model_copy(deep=True)
    spec.gantry.x_drive_kind = "linear_motor"
    spec.gantry.belt.core = "steel"
    spec.gantry.belt.pretension_n = 120
    first = evaluate_printer(spec, include_advanced_analysis=False)
    assert not first.kinematics.steel_core_fatigue_risk
    assert not any("Steel-core belt" in d or "High-tension printed mount" in d for d in first.diagnostics)
    spec.gantry.y_belt.core = "steel"
    second = evaluate_printer(spec, include_advanced_analysis=False)
    assert second.kinematics.steel_core_fatigue_risk
    assert any("Steel-core belt fatigue fracture risk (Y " in d for d in second.diagnostics)


def test_uninstalled_stepper_cannot_trigger_midband_warning():
    from printsim.fea.mechatronics import analyze_midband_resonance_sweep

    spec = _spec(BED)
    spec.gantry.x_drive_kind = spec.gantry.y_drive_kind = "linear_motor"
    sweep = analyze_midband_resonance_sweep(build_assembly(spec))
    assert sweep.instability_band_mm_s is None
    assert sweep.midband_instability_risk is False

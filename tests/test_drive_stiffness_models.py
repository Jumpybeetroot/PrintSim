"""Analytical drive geometry, operating-point parity and actuator energy checks."""

from pathlib import Path

import numpy as np
import pytest

from printsim.fea import modal
from printsim.fea.belt_drive_sim import BeltSimOptions, build_belt_drive_model
from printsim.fea.mechatronics import DriveControlConfig, build_coupled_state_space
from printsim.geometry import build_assembly
from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m
from printsim.schema import PrinterSpec


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75])
def test_bedslinger_single_drive_has_a_free_idler_return(fraction):
    asm = build_assembly(PrinterSpec.from_yaml(EXAMPLES / "cartesian_bedslinger.yaml"))
    details = compute_drive_stiffness_details_n_per_m(asm, "X", u_rel=fraction)
    distance = details["longest_free_span_m"]
    l1, l2 = fraction * distance, (2 - fraction) * distance
    assert details["cord_geometry_factor_m"] == pytest.approx(1 / (1 / l1 + 1 / l2))
    assert details["belt_moving_mass_kg"] == pytest.approx(asm.spec.gantry.belt.linear_mass_kg_m * (l1 + l2) / 3)


@pytest.mark.parametrize("name", ["voron_trident_300.yaml", "vzbot_330_awd.yaml"])
@pytest.mark.parametrize("lumped", [False, True])
def test_pretension_override_rebuilds_every_branch_at_the_operating_point(name, lumped):
    spec = PrinterSpec.from_yaml(EXAMPLES / name)
    spec.gantry.belt.pretension_n = 9.0
    original = build_assembly(spec)
    override = build_belt_drive_model(original, BeltSimOptions(lumped=lumped, pretension_n=30.0))
    assert original.spec.gantry.belt.pretension_n == 9.0
    spec.gantry.belt.pretension_n = 30.0
    reference = build_belt_drive_model(build_assembly(spec), BeltSimOptions(lumped=lumped))
    np.testing.assert_allclose(override.c_ser, reference.c_ser)
    np.testing.assert_allclose(override.k_lin, reference.k_lin)


@pytest.mark.parametrize("drive", ["open_loop_stepper", "foc_servo"])
def test_motor_tangent_at_eighty_percent_load(drive):
    spec = PrinterSpec.from_yaml(EXAMPLES / "voron_trident_300.yaml")
    spec.kinematics.drive_type = drive
    model = build_belt_drive_model(build_assembly(spec))
    p = spec.kinematics.xy_stepper.pole_pairs
    error = np.arcsin(0.8) / p
    spring = model.rot_k_theta[model.drive_rot_idx]
    h = 1e-7
    slope = (model.drive_restoring_torque_nm(error + h) - model.drive_restoring_torque_nm(error - h)) / (2 * h)
    if drive == "open_loop_stepper":
        np.testing.assert_allclose(slope, 0.6 * spring)
        np.testing.assert_allclose(model.drive_restoring_torque_nm(np.pi / (2 * p)), spring / p)
        np.testing.assert_allclose(model.drive_restoring_torque_nm(np.pi / p), 0, atol=1e-13)
    else:
        np.testing.assert_allclose(slope, spring)


def test_independent_y_shaker_uses_its_own_mass_and_tension(monkeypatch):
    spec = PrinterSpec.from_yaml(EXAMPLES / "cartesian_bedslinger.yaml")
    spec.gantry.y_belt = spec.gantry.belt.model_copy(update={"type": "gt2_9mm", "pretension_n": 35.0})
    spec.gantry.belt.pretension_n = 9.0
    inputs = []
    solve = modal.solve_nonlinear_belt_shaker_response

    def observe(drive, **kwargs):
        inputs.append((drive.pretension_n, drive.belt_linear_mass_kg_m))
        return solve(drive, **kwargs)

    monkeypatch.setattr(modal, "solve_nonlinear_belt_shaker_response", observe)
    modal.solve_modal_fea(build_assembly(spec), include_adxl_diagnostic=False)
    assert inputs[:2] == [(9.0, spec.gantry.belt.linear_mass_kg_m), (35.0, spec.gantry.y_belt.linear_mass_kg_m)]


@pytest.mark.parametrize(
    ("x_kind", "y_kind"),
    [("belt", "belt"), ("belt", "linear_motor"), ("linear_motor", "belt"), ("linear_motor", "linear_motor")],
)
def test_cartesian_coupled_actuators_match_installed_springs_and_masses(x_kind, y_kind):
    spec = PrinterSpec.from_yaml(EXAMPLES / "box_cartesian_renocart.yaml")
    spec.gantry.x_drive_kind, spec.gantry.y_drive_kind = x_kind, y_kind
    asm = build_assembly(spec)
    modes = modal.solve_modal_fea(asm, include_adxl_diagnostic=False)
    model = build_coupled_state_space(asm, modes)
    springs = model.k_em_per_motor_arr
    transform = model.T_cart
    n_dof = model.n_mot + model.m_struct
    axis_springs = np.diag(transform.T @ np.diag(springs) @ transform)
    for i, axis in enumerate(("X", "Y")):
        details = compute_drive_stiffness_details_n_per_m(asm, axis)
        assert axis_springs[i] == pytest.approx(details["k_motor_axis_n_m"])
        if spec.uses_linear_motor(axis):
            mass = spec.gantry.linear_motor.mover_mass_g * 1e-3
        else:
            motor = spec.kinematics.effective_x_stepper if axis == "X" else spec.kinematics.effective_y_stepper
            mass = motor.rotor_inertia_kg_m2 / spec.belt_for_axis(axis).pitch_radius_m**2
        indices = np.flatnonzero(transform[:, i])
        np.testing.assert_allclose(model.B[n_dof + 2 + indices, i], springs[indices] / mass)
        if spec.uses_linear_motor(axis):
            # Translating both ends together stretches neither the servo nor its mount.
            translated = np.zeros(model.state_dim)
            translated[i] = translated[2 + model.n_mot + i] = 1
            translated[2 + indices] = 1
            acceleration = (model.A @ translated)[n_dof:2 * n_dof]
            np.testing.assert_allclose(acceleration[2 + indices], 0, atol=1e-7)
            assert model.B[n_dof + i, i] < 0  # equal and opposite stator reaction
    dc_gain = -model.C_noz @ np.linalg.solve(model.A, model.B)
    np.testing.assert_allclose(dc_gain, np.eye(2), atol=1e-10)
    if x_kind == y_kind == "linear_motor":
        assert model.reflected_rotor_mass_g == 0.0
        spec.kinematics.xy_stepper.run_current_a *= 0.4
        changed = build_assembly(spec)
        changed_modes = modal.solve_modal_fea(changed, include_adxl_diagnostic=False)
        other = build_coupled_state_space(changed, changed_modes)
        np.testing.assert_allclose(other.A, model.A)
        np.testing.assert_allclose(other.B, model.B)
    if x_kind != y_kind:
        foc = build_coupled_state_space(asm, modes, drive_cfg=DriveControlConfig(drive_type="foc_servo"))
        np.testing.assert_allclose(-foc.C_noz @ np.linalg.solve(foc.A, foc.B), np.eye(2), atol=1e-10)


def test_supported_spans_have_independent_sag_and_local_tooth_mesh():
    from printsim.fea.components import belt_effective_ea_n

    spec = PrinterSpec.from_yaml(EXAMPLES / "voron_trident_300.yaml")
    asm = build_assembly(spec)
    belt = spec.gantry.belt
    left = compute_drive_stiffness_details_n_per_m(asm, u_rel=0.25)
    right = compute_drive_stiffness_details_n_per_m(asm, u_rel=0.75)
    assert left["k_tooth_mesh_n_m"] == right["k_tooth_mesh_n_m"]
    graph = left["belt_graph_3d"]
    branch = graph.branches["A2"]
    # L³ times the horizontal gravity fraction also equals L times the
    # squared horizontal run. Use independent endpoint coordinates to check it.
    geometry = sum(seg.length_m * np.sum((np.array(seg.end_m[:2]) - seg.start_m[:2])**2) for seg in branch.segments)
    assert branch.sag_geometry_m3 == pytest.approx(geometry)
    length = 0.8
    def compliance(g):
        return length / belt_effective_ea_n(belt, length, n_pulley_tangents=0, sag_geometry_m3=g)
    no_sag = compliance(0.0)
    extra = compliance(length**3) - no_sag
    assert extra == pytest.approx((belt.linear_mass_kg_m * 9.80665)**2 * length**3 / (12 * belt.pretension_n**3))
    assert compliance(2 * (length / 2)**3) - no_sag == pytest.approx(extra / 4)


@pytest.mark.parametrize("example", ["voron_trident_300.yaml", "voron_monolith_awd.yaml"])
def test_routed_shaker_preserves_each_branch_tangent_and_signed_motion(example):
    from printsim.fea.belt_nonlinear import routed_shaker_branches
    from printsim.fea.components import belt_tangent_ea_fn, belt_flexural_rigidity_nm2, operating_belt
    from printsim.schema import resolve_belt

    spec = PrinterSpec.from_yaml(EXAMPLES / example)
    asm = build_assembly(spec)
    belt = operating_belt(spec)
    temp = spec.frame.chamber_temp_c
    cord = belt_tangent_ea_fn(belt, resolve_belt(spec)["stiffness_ea_n"], temp)
    for axis in ("X", "Y"):
        d = compute_drive_stiffness_details_n_per_m(asm, axis)
        branches, longest, length, gravity_fraction = routed_shaker_branches(d, axis, belt.pretension_n, cord, belt_flexural_rigidity_nm2(belt, temp))
        other = compute_drive_stiffness_details_n_per_m(asm, axis, u_rel=0.501 if axis == "X" else 0.5,
                                                        v_rel=0.501 if axis == "Y" else 0.5)
        names = list(d["belt_graph_3d"].branches)
        for name, branch in zip(names, branches):
            assert branch.linear_stiffness_n_m() == pytest.approx(d["branch_k_by_id_n_m"][name])
            change = other["branch_lengths_m"][name] - d["branch_lengths_m"][name]
            assert np.sign(change) == branch.sign
        spans = d["belt_graph_3d"].branches[names[longest]].segments
        assert max(seg.length_m for seg in spans) == pytest.approx(length)
        assert 0.0 <= gravity_fraction <= 1.0 + 1e-12


def test_motor_voltage_circle_at_quadrature_and_with_reversals():
    spec = PrinterSpec.from_yaml(EXAMPLES / "voron_trident_300.yaml")
    model = build_belt_drive_model(build_assembly(spec))
    stepper = spec.kinematics.xy_stepper
    angle = np.pi / (2.0 * stepper.pole_pairs)
    for rpm in (0, 600, 1000, 1500):
        omega = rpm * np.pi / 30.0
        current = stepper.run_current_a * stepper.pullout_torque_efficiency(rpm)
        torque = model.drive_restoring_torque_nm(angle, omega, omega)
        np.testing.assert_allclose(torque, stepper.torque_at_rms_current_nm(current), atol=1e-12)
        np.testing.assert_allclose(model.drive_restoring_torque_nm(-angle, -omega, -omega), -torque, atol=1e-12)
    omega = 1000 * np.pi / 30.0
    assert np.all(model.drive_restoring_torque_nm(angle, omega, 0) > model.drive_restoring_torque_nm(angle, omega, omega))


@pytest.mark.parametrize("example", ["voron_trident_300.yaml", "flsun_v400_delta.yaml"])
def test_explicit_shaker_speed_excludes_print_speed_and_uses_axis_projection(example):
    from printsim.kinematics.solvers import _delta_jacobian, drive_details_memo

    spec = PrinterSpec.from_yaml(EXAMPLES / example)
    spec.kinematics.shaper_axis_rms_velocity_mm_s = 210.0
    initial = modal._shaker_drive_details(build_assembly(spec), "X")
    spec.kinematics.max_velocity_mm_s = 1000
    asm = build_assembly(spec)
    with drive_details_memo(asm):
        d = modal._shaker_drive_details(asm, "X")
        static = compute_drive_stiffness_details_n_per_m(asm, "X", motor_rpm=0.0)
        fast = compute_drive_stiffness_details_n_per_m(asm, "X", motor_rpm=2000.0)
    assert d["k_motor_axis_n_m"] == pytest.approx(initial["k_motor_axis_n_m"])
    assert static["k_motor_axis_n_m"] > fast["k_motor_axis_n_m"]
    rpm = 60 * 0.210 / (2*np.pi * spec.gantry.belt.pitch_radius_m)
    if spec.architecture == "delta":
        np.testing.assert_allclose(d["tower_motor_rpm"], np.abs(_delta_jacobian(spec, 0, 0)[:, 0]) * rpm)
    else:
        assert d["motor_rpm"] == pytest.approx(rpm)


def test_reported_standstill_tangent_when_winding_resistance_limits_current():
    spec = PrinterSpec.from_yaml(EXAMPLES / "voron_trident_300.yaml")
    motor = spec.kinematics.xy_stepper
    motor.supply_voltage_v = 12.0
    motor.phase_resistance_ohm = 8.0
    model = build_belt_drive_model(build_assembly(spec))
    current_rms = 0.9 * motor.supply_voltage_v / (np.sqrt(2) * motor.phase_resistance_ohm)
    assert current_rms < motor.run_current_a
    expected = motor.pole_pairs * motor.torque_at_rms_current_nm(current_rms)
    assert model.meta["stiffness_reference_rpm"] == 0.0
    assert model.meta["k_theta_nm_rad"] == pytest.approx(expected)
    h = 1e-8
    np.testing.assert_allclose(model.drive_restoring_torque_nm(h) / h, expected)


def test_recorded_pulse_amplitude_reaches_belt_and_friction_once(monkeypatch):
    spec = PrinterSpec.from_yaml(EXAMPLES / "voron_trident_300.yaml")
    spec.kinematics.shaper_accel_per_hz_mm_s2 = 100
    spec.kinematics.shaper_pulse_only = True
    asm = build_assembly(spec)
    radius = spec.gantry.belt.pitch_radius_m
    speed_rms_m_s = 0.100 / (4 * np.sqrt(3))
    assert modal._shaker_drive_details(asm, "X")["motor_rpm"] == pytest.approx(60 * speed_rms_m_s / (2 * np.pi * radius))
    sin_amplitudes, pulse_amplitudes = [], []
    original_belt = modal.solve_nonlinear_belt_shaker_response
    original_friction = modal.coulomb_friction_damping_ratio

    def belt(drive, **kwargs):
        sin_amplitudes.append(drive.accel_per_hz_mm_s2)
        return original_belt(drive, **kwargs)

    def friction(*args, accel_per_hz_mm_s2):
        pulse_amplitudes.append(accel_per_hz_mm_s2)
        return original_friction(*args, accel_per_hz_mm_s2=accel_per_hz_mm_s2)

    monkeypatch.setattr(modal, "solve_nonlinear_belt_shaker_response", belt)
    monkeypatch.setattr(modal, "coulomb_friction_damping_ratio", friction)
    modal.solve_modal_fea(build_assembly(spec), include_adxl_diagnostic=False)
    assert len(sin_amplitudes) >= 2 and len(pulse_amplitudes) >= 2
    np.testing.assert_allclose(sin_amplitudes, 400 / np.pi)
    np.testing.assert_allclose(pulse_amplitudes, 100)

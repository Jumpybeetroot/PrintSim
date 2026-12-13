"""Analytic d/q, heat transfer and coupled work checks for the firmware lab."""

from __future__ import annotations

import json
import math

import pytest

from printsim.sil.dq_feedback import DQCoreXYFeedback
from printsim.sil.plant import PlantParams
from printsim.sil.print_soak import SoakMotorParams, steady_state_winding_temp_c

CLOCK = 20_000_000
LSB_A = 0.001272
STEP = 800  # 40 microseconds


def test_rest_diagnostics_and_thermal_overrides():
    p = PlantParams("idle", r_phase_ohm=1.2)
    thermal = SoakMotorParams(r_phase_25c_ohm=2.0, c_winding_j_per_k=21.5, copper_tempco_per_k=0.004)
    plant = DQCoreXYFeedback(p, CLOCK, pole_pairs=36, ambient_c=50.0, initial_c=50.0, thermal=thermal)
    info = json.loads(json.dumps(plant.model_info(), allow_nan=False))
    assert info["pole_pairs"] == 36 and info["thermal"]["c_winding_j_per_k"] == 21.5
    assert info["r_phase_25c_ohm"] == 1.2
    assert info["frame"] == json.loads(json.dumps(plant.frame.model_info()))
    plant.advance(STEP + 1)
    plant.advance(STEP + 1)
    assert plant.substeps == 2
    assert plant.resistance_ohm == pytest.approx([1.32] * 4)
    assert plant.winding_c == plant.case_c == [50.0] * 4
    assert plant.peak_winding_c == 50.0
    assert plant.voltage == plant.vq_v == plant.vd_v == [0.0] * 4
    assert plant.torque_nm == plant.id_a == plant.current == [0.0] * 4
    assert plant.peak_frame_m == plant.peak_id_a == 0.0
    assert plant.xy == plant.frame_m == [0.0] * 2
    assert plant.thermal_residual_j == plant.energy_residual_j == plant.electrical_energy_residual_j == 0.0
    with pytest.raises(ValueError, match="backwards"):
        plant.advance(STEP)


@pytest.mark.parametrize("sign", [-1, 1])
def test_standstill_flux_step_and_copper_heat(sign):
    p = PlantParams("locked", v_bus_usable_v=2.0)
    plant = DQCoreXYFeedback(p, CLOCK, frame=False)
    plant.flux_lsb[1] = sign * 1000
    plant.advance(STEP)
    h = STEP / CLOCK
    # Midpoint RL solution under constant voltage from an unenergized winding.
    expected = sign * p.v_bus_usable_v / (p.l_phase_h / h + 0.5 * p.r_phase_ohm)
    assert plant.id_a == pytest.approx([0.0, expected, 0.0, 0.0])
    assert plant.peak_id_a == plant.peak_current_a == pytest.approx(abs(expected))
    assert plant.vd_v[1] == sign * p.v_bus_usable_v
    assert plant.voltage_limited_ticks == 1
    assert plant.current == plant.pos == [0.0] * 4
    assert plant.motor_work_j == plant.mechanical_energy_j == 0.0
    assert plant.magnetic_energy_j == pytest.approx(0.5 * p.l_phase_h * expected**2)
    assert plant.copper_loss_j == pytest.approx(h * p.r_phase_ohm * (0.5 * expected) ** 2)
    assert abs(plant.electrical_energy_residual_j) < 1e-15
    assert abs(plant.thermal_residual_j) < 1e-15


@pytest.mark.parametrize("bus", [4.0, 44.2])
def test_two_phase_rotation_and_instantaneous_power(bus):
    p = PlantParams("rotation", v_bus_usable_v=bus, rail_friction_n=0.0)
    plant = DQCoreXYFeedback(p, CLOCK, pole_pairs=37)
    v = [0.8, -0.7, -0.2, 0.15]
    d = [-0.9, 0.6, 0.5, -0.25]
    q = [0.4, -0.5, 0.8, -1.0]
    plant.rotor_v[:] = v
    plant.id_a[:] = d
    plant.current[:] = q
    plant.flux_lsb[:] = [-200, 800, -500, 200]
    plant.torque[:] = [300, -100, -200, 500]
    plant.advance(STEP)
    h = STEP / CLOCK
    for i in range(4):
        # Reconstruct both winding equations from independent state samples.
        wm = plant.pos[i] / (p.pulley_radius_m * h)
        omega_e = 37 * v[i] / p.pulley_radius_m
        dm = 0.5 * (d[i] + plant.id_a[i])
        qm = 0.5 * (q[i] + plant.current[i])
        vd = p.r_phase_ohm * dm + p.l_phase_h * ((plant.id_a[i] - d[i]) / h - omega_e * qm)
        vq = p.r_phase_ohm * qm + p.l_phase_h * ((plant.current[i] - q[i]) / h + omega_e * dm)
        assert plant.vd_v[i] == pytest.approx(vd, abs=1e-11)
        assert plant.vq_v[i] == pytest.approx(vq + p.kt_peak_nm_per_a * wm, abs=1e-11)
        assert plant.torque_nm[i] == p.kt_peak_nm_per_a * plant.current[i]
        assert math.hypot(plant.vd_v[i], plant.vq_v[i]) <= bus + 1e-12
    assert plant.peak_applied_v <= bus
    assert (plant.voltage_limited_ticks > 0) == (bus == 4.0)
    assert abs(plant.energy_residual_j) < 1e-12
    assert abs(plant.electrical_energy_residual_j) < 1e-12


@pytest.mark.parametrize("direction", [-1, 1])
def test_negative_flux_reduces_emf_in_both_directions(direction):
    p = PlantParams("weakening", rail_friction_n=0.0, v_bus_usable_v=44.2)
    speed = direction * 3000 * p.rotation_distance_mm * 1e-3 / 60.0
    for flux in (0, -600):
        plant = DQCoreXYFeedback(p, CLOCK, frame=False)
        plant.rotor_v[:] = [speed] * 4
        plant.xy_v[0] = speed
        plant.vel[:] = [direction * 3000] * 4
        plant.flux_lsb[:] = [flux] * 4
        plant.id_a[:] = [flux * LSB_A] * 4
        assert [plant.request(i) for i in range(4)] == [0] * 4
        plant.advance(STEP)
        vd = p.r_phase_ohm * flux * LSB_A
        vq = speed / p.pulley_radius_m * (p.kt_peak_nm_per_a + 50 * p.l_phase_h * flux * LSB_A)
        assert plant.peak_requested_v == pytest.approx(math.hypot(vd, vq))
        if flux:
            assert plant.voltage_limited_ticks == 0
            assert plant.current == pytest.approx([0.0] * 4, abs=1e-12)
            assert plant.vq_v == pytest.approx([vq] * 4)
        else:
            assert plant.voltage_limited_ticks == 4
            assert plant.current[0] * direction < 0.0
            assert plant.electrical_work_j < 0.0


def test_vector_limit_is_distinct_from_pid_and_voltage_limits():
    p = PlantParams("limit", i_peak_max_a=1.272)
    plant = DQCoreXYFeedback(p, CLOCK, pid_limit_lsb=400)
    plant.target[0] = 10000
    assert plant.request(0) == 400
    plant.torque[0] = 400
    plant.flux_lsb[0] = -800
    plant.advance(STEP)
    # Both components fit independently, but their vector exceeds 1.272 A.
    assert plant.current_limited_ticks == plant.pid_limited_ticks == 1
    assert plant.voltage_limited_ticks == plant.overcurrent_ticks == 0
    assert plant.peak_requested_current_a == pytest.approx(math.sqrt(2) * 800 * LSB_A)
    assert plant.vq_v[0] == -plant.vd_v[0] > 0.0
    gain = p.r_phase_ohm + math.tau * 1200 * 0.0016
    assert plant.peak_requested_v == pytest.approx(p.i_peak_max_a * gain)
    assert plant.peak_current_a == math.hypot(plant.id_a[0], plant.current[0])


def test_backdriven_current_can_exceed_the_command_limit():
    p = PlantParams("overspeed", i_peak_max_a=0.5, v_bus_usable_v=2.0)
    plant = DQCoreXYFeedback(p, CLOCK)
    plant.rotor_v[0] = 1.5
    plant.advance(STEP)
    assert plant.voltage_limited_ticks == plant.overcurrent_ticks == 1
    assert plant.current_limited_ticks == 0
    assert plant.current[0] < -0.5
    assert abs(plant.electrical_energy_residual_j) < 1e-12


def test_hot_winding_changes_the_achievable_current_at_fixed_voltage():
    p = PlantParams("derating", r_phase_ohm=1.2, v_bus_usable_v=1.5)
    cold = DQCoreXYFeedback(p, CLOCK)
    hot = DQCoreXYFeedback(p, CLOCK, initial_c=100.0, ambient_c=100.0)
    for plant in (cold, hot):
        plant.flux_lsb[0] = 900
        plant.advance(CLOCK // 50)
    assert cold.id_a[0] == pytest.approx(900 * LSB_A)
    assert hot.id_a[0] == pytest.approx(p.v_bus_usable_v / hot.resistance_ohm[0])
    assert hot.id_a[0] < cold.id_a[0]
    assert hot.voltage_limited_ticks > cold.voltage_limited_ticks


def test_steady_flux_converges_to_independent_two_node_equilibrium():
    # Reduce capacities only to shorten the test. Static equilibrium is
    # independent of both capacities. Each motor sees a different heat input.
    p = PlantParams("warm", r_phase_ohm=1.2)
    thermal = SoakMotorParams(c_winding_j_per_k=0.001, c_stator_j_per_k=0.002)
    plant = DQCoreXYFeedback(p, CLOCK, initial_c=40.0, ambient_c=40.0, thermal=thermal)
    plant.flux_lsb[:] = [-1400, 800, 400, 0]
    plant.id_a[:] = [cmd * LSB_A for cmd in plant.flux_lsb]
    plant.advance(CLOCK // 100)
    early = plant.winding_c[:]
    plant.advance(CLOCK // 5)
    assert plant.current == [0.0] * 4
    assert (
        plant.resistance_ohm[0] > plant.resistance_ohm[1] > plant.resistance_ohm[2] > plant.resistance_ohm[3]
    )
    for i in range(4):
        rms = abs(plant.flux_lsb[i] * LSB_A) / math.sqrt(2.0)
        tw, tc, runaway = steady_state_winding_temp_c(thermal, rms, 40.0)
        assert not runaway
        assert plant.winding_c[i] == pytest.approx(tw, rel=0.0, abs=1e-6)
        assert plant.case_c[i] == pytest.approx(tc, rel=0.0, abs=1e-6)
        assert plant.resistance_ohm[i] == pytest.approx(thermal.phase_resistance_at_temp_ohm(tw))
        stored = thermal.c_winding_j_per_k * (plant.winding_c[i] - 40.0)
        stored += thermal.c_stator_j_per_k * (plant.case_c[i] - 40.0)
        assert stored + plant.case_to_ambient_j[i] == pytest.approx(
            plant.copper_loss_by_motor_j[i], abs=1e-12
        )
        if i < 3:
            assert 40.0 < early[i] < plant.winding_c[i]
        else:
            assert early[i] == 40.0 == plant.winding_c[i]
    assert plant.peak_winding_c == plant.winding_c[0]
    assert abs(plant.thermal_residual_j) < 1e-12


@pytest.mark.parametrize("initial", [10.0, 70.0])
def test_idle_heat_flow_matches_two_exponential_solution(initial):
    t = SoakMotorParams(c_winding_j_per_k=0.04, c_stator_j_per_k=0.03)
    plant = DQCoreXYFeedback(PlantParams("passive"), CLOCK, initial_c=initial, ambient_c=40.0, thermal=t)
    elapsed = 0.02
    plant.advance(round(elapsed * CLOCK))
    # Two real decay rates from the characteristic polynomial of the
    # homogeneous thermal network. The winding starts at zero slope.
    a = 1.0 / (t.r_ws_k_per_w * t.c_winding_j_per_k)
    b = 1.0 / (t.r_ws_k_per_w * t.c_stator_j_per_k)
    c = 1.0 / (t.r_sa_k_per_w * t.c_stator_j_per_k)
    total = a + b + c
    disc = math.sqrt(total**2 - 4.0 * a * c)
    lo, hi = 0.5 * (total - disc), 0.5 * (total + disc)
    x, y = math.exp(-lo * elapsed), math.exp(-hi * elapsed)
    tw = (hi * x - lo * y) / disc
    tc = tw + lo * hi * (y - x) / (disc * a)
    assert plant.winding_c == pytest.approx([40.0 + (initial - 40.0) * tw] * 4, rel=0.0, abs=2e-6)
    assert plant.case_c == pytest.approx([40.0 + (initial - 40.0) * tc] * 4, rel=0.0, abs=2e-6)
    assert plant.copper_loss_j == 0.0
    assert plant.case_to_ambient_j[0] * (initial - 40.0) > 0.0
    assert abs(plant.thermal_residual_j) < 1e-12


@pytest.mark.parametrize("flex", [False, True])
def test_asymmetric_drive_balances_three_energy_domains(flex):
    p = PlantParams("coupled", frame_mode_freq_hz=60.0, frame_mode_share_x=0.08, frame_mode_share_y=0.12)
    plant = DQCoreXYFeedback(p, CLOCK, frame=flex, load_bias_a=(0.3, 0.0, -0.2, 0.0))
    plant.target[:] = [1500, 1400, -500, -400]
    plant.flux_lsb[:] = [-700, 0, -30, 180]
    for i in range(100):
        plant.torque[:] = [50 + 2 * i, 0, -2 * i, 0]
        plant.advance((i + 1) * 2467)
    assert plant.dissipated_j > 0.0 and plant.copper_loss_j > 0.0
    assert plant.peak_id_a > 0.1 and plant.peak_winding_c > 25.0
    assert (plant.peak_frame_m > 0.0) == flex
    assert abs(plant.energy_residual_j) < 1e-11
    assert abs(plant.electrical_energy_residual_j) < 1e-11
    assert abs(plant.thermal_residual_j) < 1e-11
    heat = 34.65 * sum(t - 25.0 for t in plant.winding_c)
    heat += 136.8 * sum(t - 25.0 for t in plant.case_c)
    available = plant.electrical_work_j + plant.load_work_j - plant.dissipated_j
    stored = plant.mechanical_energy_j + plant.magnetic_energy_j + heat
    assert stored + sum(plant.case_to_ambient_j) == pytest.approx(available, rel=0.0, abs=1e-11)


def test_coupled_motion_converges_under_substep_refinement():
    def endpoint(dt):
        p = PlantParams(
            "refine", dt_plant_s=dt, frame_mode_freq_hz=60.0, frame_mode_share_x=0.04, frame_mode_share_y=0.08
        )
        plant = DQCoreXYFeedback(p, CLOCK, initial_c=70.0, ambient_c=55.0, load_bias_a=(0.2, 0.1, -0.2, -0.1))
        plant.target[:] = [2000, 1840, 1150, 1070]
        plant.torque[:] = [30, 23, -80, -50]
        plant.flux_lsb[:] = [-225, -10, -325, -325]
        plant.advance(31000)
        return plant.xy

    fine = endpoint(1e-6)
    errors = [math.dist(endpoint(dt), fine) for dt in (40e-6, 20e-6, 10e-6)]
    assert errors[2] < errors[1] < errors[0] < 3e-6
    assert endpoint(1e-6) == fine


@pytest.mark.parametrize(
    "overrides",
    [
        dict(pole_pairs=0),
        dict(pole_pairs=1.25),
        dict(pole_pairs=True),
        dict(initial_c=math.inf),
        dict(ambient_c=math.nan),
        dict(ambient_c=-250),
        dict(thermal=SoakMotorParams(r_ws_k_per_w=0.0)),
        dict(thermal=SoakMotorParams(c_stator_j_per_k=-5.0)),
        dict(thermal=SoakMotorParams(copper_tempco_per_k=-0.01)),
    ],
)
def test_invalid_motor_configuration_rejected(overrides):
    with pytest.raises(ValueError):
        DQCoreXYFeedback(PlantParams("invalid"), CLOCK, **overrides)

"""Independent mechanics and winding checks for the four-rotor firmware plant."""

from __future__ import annotations

import math

import pytest

from printsim.sil.corexy_feedback import CoreXYFeedback
from printsim.sil.plant import PlantParams


CLOCK_HZ = 20_000_000


def test_rest_clock_and_unwrapped_encoder():
    params = PlantParams("rest", dt_plant_s=0.001)
    plant = CoreXYFeedback(params, CLOCK_HZ)
    plant.advance(0)
    assert plant.substeps == 0
    plant.advance(801)
    plant.advance(801)
    assert plant.clock == 801 and plant.substeps == 2
    assert plant.xy == plant.xy_v == [0.0] * 2
    assert plant.current == plant.pos == plant.rotor_v == [0.0] * 4
    assert plant.mechanical_energy_j == plant.magnetic_energy_j == 0.0
    with pytest.raises(ValueError, match="backwards"):
        plant.advance(800)
    pitch = params.rotation_distance_mm * 1e-3
    increment = pitch / params.encoder_counts_per_rev
    plant.pos[:] = [0.49 * increment, 0.51 * increment, 65537 * pitch, -65537 * pitch - increment]
    assert [plant.encoder(i) for i in range(4)] == [0, 16, 65537 * 65536, -65537 * 65536 - 16]


@pytest.mark.parametrize("axis", [0, 1])
def test_locked_shaft_stiffness_and_rotor_reaction(axis):
    params = PlantParams(
        "locked", locked_rotor_x_hz=145.0, locked_rotor_y_hz=87.0, zeta_x=0.0, zeta_y=0.0, rail_friction_n=0.0
    )
    p = CoreXYFeedback(params, CLOCK_HZ)
    frequency = (145.0, 87.0)[axis]
    mass = (params.m_x_kg, params.m_y_kg)[axis]
    k = mass * (math.tau * frequency) ** 2
    displacement = 0.0001
    p.xy[axis] = displacement
    assert p.mechanical_energy_j == pytest.approx(0.5 * k * displacement**2)
    # Short time expansion from rest gives F_load = -K*x. Half the force
    # is carried by each end, split again across the A and B pulleys.
    p.advance(1)
    acceleration = -((math.tau * frequency) ** 2) * displacement
    assert p.xy_v[axis] * CLOCK_HZ == pytest.approx(acceleration, rel=1e-7)
    assert p.xy_v[1 - axis] == 0.0
    reaction = k * displacement * params.pulley_radius_m**2 / (4 * params.rotor_inertia_kg_m2)
    signs = (1, 1, 1, 1) if axis == 0 else (1, 1, -1, -1)
    assert [v * CLOCK_HZ for v in p.rotor_v] == pytest.approx([reaction * s for s in signs], rel=1e-7)


def test_virtual_work_of_four_independent_spans():
    params = PlantParams("virtual_work", rail_friction_n=0.0, zeta_x=0.0, zeta_y=0.0)
    p = CoreXYFeedback(params, CLOCK_HZ)
    p.pos[:] = [0.0003, -0.0001, 0.0002, 0.0007]
    p.xy[:] = [0.00015, -0.0003]
    p.target[:] = [p.encoder(i) for i in range(4)]
    q = p.pos + p.xy
    delta = [1.3, 0.7, -0.5, -1.2, -0.8, 0.6]

    def potential(epsilon):
        a0, a1, b0, b1, x, y = (u + epsilon * d for u, d in zip(q, delta))
        kx, ky = p.stiffness_n_m
        return sum(
            (kx * (a + b - 2 * x) ** 2 + ky * (a - b - 2 * y) ** 2) / 16.0 for a, b in ((a0, b0), (a1, b1))
        )

    assert p.mechanical_energy_j == pytest.approx(potential(0.0))
    p.advance(1)
    force = [
        v * m * CLOCK_HZ for v, m in zip(p.rotor_v + p.xy_v, [p.rotor_mass_kg] * 4 + list(p.axis_mass_kg))
    ]
    work = sum(f * d for f, d in zip(force, delta))
    assert work == pytest.approx(-(potential(1e-8) - potential(-1e-8)) / 2e-8, rel=1e-7)


@pytest.mark.parametrize(
    "targets,xy_counts",
    [
        ((800, 800, 800, 800), (800, 0)),
        ((800, 800, -800, -800), (0, 800)),
        ((-800, -800, 0, 0), (-400, -400)),
        ((0, 0, 800, 800), (400, -400)),
    ],
)
def test_axis_and_diagonal_tracking(targets, xy_counts):
    p = CoreXYFeedback(PlantParams("axes"), CLOCK_HZ)
    p.target[:] = targets
    p.advance(CLOCK_HZ // 10)
    # Final position agrees to within one 4000 CPR encoder increment.
    assert p.xy == pytest.approx([c * 0.04 / 65536 for c in xy_counts], abs=1e-5)
    assert p.pos[0] == p.pos[1] and p.pos[2] == p.pos[3]
    for axis, c in enumerate(xy_counts):
        if not c:
            assert p.xy[axis] == p.xy_v[axis] == 0.0


def test_signed_rl_response_and_voltage_clamp():
    values = []
    for bus in (2.0, 44.2):
        params = PlantParams("windings", v_bus_usable_v=bus)
        p = CoreXYFeedback(params, CLOCK_HZ)
        p.torque[:] = [2000, -2000, -1000, 1000]
        assert [p.request(i) for i in range(4)] == [0] * 4
        h = 40e-6
        p.advance(800)
        # Closed-form constant-voltage winding with back EMF evaluated at
        # the actual mean pulley speed during this event interval.
        alpha = -math.expm1(-params.r_phase_ohm * h / params.l_phase_h)
        for i, v in enumerate(p.voltage):
            back_emf = params.kt_peak_nm_per_a * p.pos[i] / (h * params.pulley_radius_m)
            assert p.current[i] == pytest.approx(alpha * (v - back_emf) / params.r_phase_ohm)
        assert p.current[0] == pytest.approx(-p.current[1])
        assert p.current[2] == pytest.approx(-p.current[3])
        assert p.voltage_limited_ticks == (4 if bus == 2.0 else 0)
        assert p.peak_applied_v <= bus and p.peak_requested_v > 2.0
        values.append(p.peak_current_a)
    assert 0.0 < values[0] < values[1] < 3.5


@pytest.mark.parametrize("sign", [1, -1])
def test_pid_headroom_for_torque_feedforward_and_independent_clipping(sign):
    params = PlantParams("limit", i_peak_max_a=2.0)
    limit = int(0.7 * params.i_peak_max_a / 0.001272)
    for torque in (0, 300, 600):
        p = CoreXYFeedback(params, CLOCK_HZ, pid_limit_lsb=limit)
        p.target[0] = sign * 5000
        p.torque[0] = sign * torque
        assert p.request(0) == sign * limit
        assert p.request(1) == 0
        p.advance(800)
        assert p.pid_limited_ticks == 1
        assert p.peak_pid_demand_a > params.i_peak_max_a
        assert p.peak_requested_current_a == pytest.approx((limit + torque) * 0.001272)
        assert p.current_limited_ticks == (1 if torque == 600 else 0)
        assert p.overcurrent_ticks == p.voltage_limited_ticks == 0
        assert 0.0 < sign * p.current[0] < params.i_peak_max_a
    for invalid in [-1, 0, math.ceil(params.i_peak_max_a / 0.001272)]:
        with pytest.raises(ValueError, match="pid_limit_lsb"):
            CoreXYFeedback(params, CLOCK_HZ, pid_limit_lsb=invalid)


def test_unequal_end_load_and_electromechanical_work_balance():
    params = PlantParams("shared belt")
    previous_x = math.inf
    previous_demand = -math.inf
    for bias in (0.0, 0.1, 0.3):
        p = CoreXYFeedback(params, CLOCK_HZ, load_bias_a=(bias, 0.0, 0.0, 0.0))
        p.target[:] = [800] * 4
        p.advance(100_000)
        assert p.xy[0] < previous_x
        assert p.request(0) > previous_demand
        previous_x, previous_demand = p.xy[0], p.request(0)
        if bias:
            assert p.pos[0] < p.pos[1] and p.xy[1] < 0.0
        for tick in range(1, 21):
            p.vel[:] = [tick * 3, 20, -tick, 0]
            p.torque[:] = [10 * tick, -tick, -20 * tick, 0]
            p.advance(100_000 + tick * 2971)
        assert p.load_work_j == pytest.approx(
            -bias * params.kt_peak_nm_per_a / params.pulley_radius_m * p.pos[0]
        )
        assert p.dissipated_j > 0.0 and p.copper_loss_j > 0.0
        assert abs(p.energy_residual_j) < 1e-12
        assert abs(p.electrical_energy_residual_j) < 1e-12
        assert p.electrical_work_j + p.load_work_j == pytest.approx(
            p.mechanical_energy_j + p.magnetic_energy_j + p.copper_loss_j + p.dissipated_j,
            abs=1e-12,
        )


def test_smaller_substeps_converge_and_identical_inputs_repeat():
    def endpoint(dt):
        p = CoreXYFeedback(PlantParams("refine", dt_plant_s=dt), CLOCK_HZ)
        p.target[:] = [1800, 1780, 820, 810]
        p.advance(50000)
        return p.xy

    fine = endpoint(2e-6)
    errors = [math.dist(endpoint(t), fine) for t in (40e-6, 20e-6, 10e-6)]
    assert errors[2] < errors[1] < errors[0] < 5e-6
    assert fine == endpoint(2e-6)


@pytest.mark.parametrize(
    "bad",
    [
        dict(motors_per_belt=1),
        dict(locked_rotor_x_hz=0.0),
        dict(zeta_x=-0.1),
        dict(encoder_counts_per_rev=0),
        dict(l_phase_h=0.0),
        dict(v_bus_usable_v=math.inf),
    ],
)
def test_invalid_model_rejected(bad):
    with pytest.raises(ValueError):
        CoreXYFeedback(PlantParams("invalid", **bad), CLOCK_HZ)


def test_signed_rpm_and_backdriven_winding_overcurrent_are_observable():
    params = PlantParams("regen", i_peak_max_a=0.5, v_bus_usable_v=2.0)
    p = CoreXYFeedback(params, CLOCK_HZ)
    p.vel[:] = [30, -30, 0, 0]
    speed = 30.0 * params.rotation_distance_mm * 1e-3 / 60.0
    demand = p.rotor_mass_kg * math.tau * params.foc_vel_bw_hz * speed
    lsb = round(demand * params.pulley_radius_m / params.kt_peak_nm_per_a / 0.001272)
    assert [p.request(i) for i in range(4)] == [lsb, -lsb, 0, 0]
    p.vel[:] = [0] * 4
    # High positive shaft speed at low bus voltage forces regenerating
    # current even with feedback demand limited to the configured maximum.
    p.rotor_v[0] = 1.5
    p.advance(800)
    assert p.pid_limited_ticks == p.voltage_limited_ticks == p.overcurrent_ticks == 1
    assert p.current_limited_ticks == 0
    assert p.current[0] < -params.i_peak_max_a
    assert abs(p.energy_residual_j) < 1e-12
    assert abs(p.electrical_energy_residual_j) < 1e-12

"""Independent checks of the two-way projected frame and four-rotor mechanics."""

import math
from dataclasses import replace

import numpy as np
import pytest
from printsim.sil.corexy_feedback import CoreXYFeedback
from printsim.sil.flexible_frame import FlexibleFrame
from printsim.sil.plant import PlantParams

PARAMS = PlantParams(
    "two projected modes",
    locked_rotor_x_hz=165.0,
    locked_rotor_y_hz=98.0,
    frame_mode_freq_hz=58.0,
    frame_mode_share_x=0.14,
    frame_mode_share_y=0.23,
)
ZERO = (0.0,) * 4


def _new(params=PARAMS, *, enabled=True):
    return CoreXYFeedback(params, 20_000_000), FlexibleFrame(params, enabled=enabled)


def _advance(p, frame, h, drive=ZERO, drag=ZERO):
    """Commit the rotor updates separately, just as the electrical solver does."""
    speeds = frame.step(p, h, drive, drag)
    for i, speed in enumerate(speeds):
        p.pos[i] += h * speed
        p.rotor_v[i] = 2.0 * speed - p.rotor_v[i]
    return speeds


def _state(p, frame):
    q = p.pos + p.xy
    v = p.rotor_v + p.xy_v
    if frame.enabled:
        q += frame.frame_m
        v += frame.frame_v_m_s
    return np.array(q), np.array(v)


def _dense_system(p, frame, drag):
    """Construct full mass, stiffness, damping and rail Jacobian matrices."""
    n = 8 if frame.enabled else 6
    mass = [p.rotor_mass_kg] * 4 + list(p.axis_mass_kg)
    if frame.enabled:
        mass += list(frame.modal_mass_kg)
    stiffness = np.zeros((n, n))
    damping = np.zeros_like(stiffness)
    damping[:4, :4] = np.diag(drag)
    rail = np.zeros((2, n))
    for axis in (0, 1):
        rail[axis, 4 + axis] = 1
        if frame.enabled:
            rail[axis, 6 + axis] = -1
            stiffness[6 + axis, 6 + axis] = frame.frame_stiffness_n_m[axis]
            damping[6 + axis, 6 + axis] = frame.frame_damping_ns_m[axis]
        for end in (0, 1):
            stretch = -rail[axis]
            stretch[end] = 0.5
            stretch[end + 2] = 0.5 if axis == 0 else -0.5
            stiffness += 0.5 * frame.span_stiffness_n_m[axis] * np.outer(stretch, stretch)
            damping += 0.5 * frame.span_damping_ns_m[axis] * np.outer(stretch, stretch)
    return np.array(mass), stiffness, damping, rail


@pytest.mark.parametrize("axis", [0, 1])
def test_series_compliance_and_modal_mass_preserve_locked_static_response(axis):
    p, frame = _new()
    share = (PARAMS.frame_mode_share_x, PARAMS.frame_mode_share_y)[axis]
    k = p.stiffness_n_m[axis]
    omega = math.tau * PARAMS.frame_mode_freq_hz
    assert frame.frame_stiffness_n_m[axis] == pytest.approx(frame.modal_mass_kg[axis] * omega**2)
    # Lock all four shafts. Under load F, the support takes fraction s of
    # the total nozzle deflection. Both springs must transmit exactly F.
    force = 13.0
    p.xy[axis] = force / k
    frame.frame_m[axis] = share * p.xy[axis]
    assert frame.frame_m[axis] * frame.frame_stiffness_n_m[axis] == pytest.approx(force)
    assert (p.xy[axis] - frame.frame_m[axis]) * frame.span_stiffness_n_m[axis] == pytest.approx(force)
    assert frame.mechanical_energy_j(p) == pytest.approx(0.5 * force**2 / k)
    assert frame.model_info()["enabled"] is True


@pytest.mark.parametrize("enabled", [True, False])
def test_midpoint_matches_independent_dense_mechanical_equations(enabled):
    p, frame = _new(enabled=enabled)
    p.pos[:] = [0.0004, -0.0001, 0.0002, 0.0006]
    p.rotor_v[:] = [-0.002, 0.24, 0.035, -0.1]
    p.xy[:] = [-0.0001, 0.0004]
    p.xy_v[:] = [0.002, -0.1]
    if enabled:
        frame.frame_m[:] = [0.00003, -0.00004]
        frame.frame_v_m_s[:] = [-0.001, -0.1]
    drive = [34.7, -56.3, 5.9, 103.4]
    drag = [580.0, 710.0, 0.1, 122.0]
    h = 40e-6
    mass, stiffness, damping, rail = _dense_system(p, frame, drag)
    q0, v0 = _state(p, frame)
    expected_energy = 0.5 * (v0 @ (mass * v0) + q0 @ stiffness @ q0)
    assert frame.mechanical_energy_j(p) == pytest.approx(expected_energy)
    speeds = frame.step(p, h, drive, drag)
    np.testing.assert_array_equal(p.pos, q0[:4])
    np.testing.assert_array_equal(p.rotor_v, v0[:4])
    for i, speed in enumerate(speeds):
        p.pos[i] += h * speed
        p.rotor_v[i] = 2 * speed - v0[i]
    q1, v1 = _state(p, frame)
    vm = 0.5 * (v0 + v1)
    np.testing.assert_allclose(q1 - q0, h * vm, atol=1e-18)
    force = mass * (v1 - v0) / h + stiffness @ (0.5 * (q0 + q1)) + damping @ vm
    force += rail.T @ (PARAMS.rail_friction_n * np.tanh((rail @ vm) / PARAMS.rail_friction_v0_m_s))
    np.testing.assert_allclose(force, np.pad(drive, (0, len(mass) - 4)), rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("enabled", [True, False])
def test_variable_step_and_unequal_motor_drag_close_the_mechanical_work_balance(enabled):
    p, frame = _new(enabled=enabled)
    work = 0.0
    previous_loss = 0.0
    peak = 0.0
    for i in range(5000):
        drive = [20.0 * math.sin(i * 0.02 + j * 1.5) for j in range(4)]
        drag = [abs(10.0 * math.sin(i * 0.1 + j)) for j in range(4)]
        h = (1 + i % 13) * 3e-6
        speeds = _advance(p, frame, h, drive, drag)
        work += h * sum(u * (d - c * u) for u, d, c in zip(speeds, drive, drag))
        assert p.dissipated_j >= previous_loss
        previous_loss = p.dissipated_j
        peak = max(peak, math.hypot(*frame.frame_m))
        assert abs(frame.mechanical_energy_j(p) + p.dissipated_j - work) < 1e-10
    assert p.dissipated_j > 0.0
    assert frame.peak_frame_m == peak
    assert (peak > 0.0) == enabled


@pytest.mark.parametrize("axis", [0, 1])
def test_symmetric_load_has_opposing_frame_motion_and_no_cross_axis_response(axis):
    p, frame = _new()
    sign = 1 if axis == 0 else -1
    drive = [10.0, 10.0, sign * 10.0, sign * 10.0]
    for _ in range(20):
        _advance(p, frame, 40e-6, drive, [0.5] * 4)
    assert p.xy[axis] > 0.0 > frame.frame_m[axis]
    assert p.xy[1 - axis] == frame.frame_m[1 - axis] == 0.0
    assert p.pos[0] == p.pos[1] == sign * p.pos[2] == sign * p.pos[3]


def test_frame_reaction_drives_the_rotors_and_decays_without_external_work():
    p, frame = _new()
    frame.frame_m[0] = 0.0001
    before = frame.mechanical_energy_j(p)
    _advance(p, frame, 1e-6)
    assert all(v < 0.0 for v in p.rotor_v)
    assert p.xy_v[0] > 0.0 > frame.frame_v_m_s[0]
    for _ in range(2500):
        _advance(p, frame, 40e-6)
    after = frame.mechanical_energy_j(p)
    assert 0.0 < after < before
    assert before == pytest.approx(after + p.dissipated_j, abs=1e-12)


def test_one_unresolved_projection_stays_rigid_under_diagonal_motion():
    p, frame = _new(replace(PARAMS, frame_mode_share_y=0.0))
    rigid, off = _new(enabled=False)
    drive = [10.0, 10.0, 0.0, 0.0]
    for _ in range(50):
        _advance(p, frame, 40e-6, drive)
        _advance(rigid, off, 40e-6, drive)
    assert frame.enabled and frame.frame_m[0] != 0.0
    assert frame.frame_m[1] == frame.frame_v_m_s[1] == 0.0
    assert p.xy[1] == pytest.approx(rigid.xy[1], abs=1e-15)
    assert abs(p.xy[0] - rigid.xy[0]) > 1e-9


def test_rigid_limit_equals_existing_corexy_step_and_tiny_participation_is_continuous():
    ref, _ = _new()
    rigid, off = _new(enabled=False)
    p, tiny = _new(replace(PARAMS, frame_mode_share_x=1e-12, frame_mode_share_y=1e-12))
    assert not FlexibleFrame(replace(PARAMS, frame_mode_freq_hz=0.0)).enabled
    assert not FlexibleFrame(PlantParams("no frame inputs")).enabled
    h = 30e-6
    for i in range(200):
        drive = [2.0 + i / 30.0, 5.0, -4.0, 7.0]
        x0, x1 = ref._axis_step(0, 1, drive, 2.3, h)
        y0, y1 = ref._axis_step(1, -1, drive, 2.3, h)
        expected = (x0 + y0, x1 + y1, x0 - y0, x1 - y1)
        for j, u in enumerate(expected):
            ref.pos[j] += h * u
            ref.rotor_v[j] = 2.0 * u - ref.rotor_v[j]
        assert _advance(rigid, off, h, drive, [2.3] * 4) == expected
        _advance(p, tiny, h, drive, [2.3] * 4)
    assert rigid.xy == ref.xy
    assert off.mechanical_energy_j(rigid) == ref.mechanical_energy_j
    assert p.xy == pytest.approx(ref.xy, abs=1e-12)
    assert p.pos == pytest.approx(ref.pos, abs=1e-12)


def test_undamped_midpoint_is_second_order_against_exact_modal_solution():
    params = replace(PARAMS, zeta_x=0.0, zeta_y=0.0, frame_mode_damping=0.0, rail_friction_n=0.0)
    p, frame = _new(params)
    mass, stiffness, _, _ = _dense_system(p, frame, ZERO)
    # Symmetric mass normalization gives a closed form for release from rest.
    root = np.sqrt(mass)
    values, modes = np.linalg.eigh(stiffness / np.outer(root, root))
    q0 = 1e-4 * np.array([1.0, 1.2, -1.0, 1.5, 0.7, -0.8, 0.1, 0.05])
    duration = 0.0064
    exact = modes @ (np.cos(np.sqrt(np.maximum(values, 0.0)) * duration) * (modes.T @ (root * q0))) / root
    errors = []
    for n in (80, 160, 320):
        p, frame = _new(params)
        p.pos[:], p.xy[:], frame.frame_m[:] = q0[:4].tolist(), q0[4:6].tolist(), q0[6:].tolist()
        initial = frame.mechanical_energy_j(p)
        for _ in range(n):
            _advance(p, frame, duration / n)
        assert frame.mechanical_energy_j(p) == pytest.approx(initial, abs=1e-12)
        assert p.dissipated_j == 0.0
        q1, _ = _state(p, frame)
        errors.append(np.linalg.norm(q1 - exact))
    assert 3.8 < errors[0] / errors[1] < 4.2
    assert 3.8 < errors[1] / errors[2] < 4.2


@pytest.mark.parametrize(
    "field,value",
    [
        ("frame_mode_share_x", -0.1),
        ("frame_mode_share_y", 1.0),
        ("frame_mode_freq_hz", float("nan")),
        ("frame_mode_damping", -0.1),
        ("frame_mode_freq_hz", 1e-200),
        ("frame_mode_share_x", 1e-320),
    ],
)
def test_invalid_modal_parameters_are_rejected(field, value):
    with pytest.raises(ValueError):
        FlexibleFrame(replace(PARAMS, **{field: value}))


def test_invalid_motor_inputs_do_not_mutate_mechanics():
    p, frame = _new()
    with pytest.raises(ValueError):
        frame.step(p, -0.1, ZERO, ZERO)
    with pytest.raises(ValueError):
        frame.step(p, 40e-6, ZERO, [0, 1, -1, 3])
    assert frame.mechanical_energy_j(p) == p.dissipated_j == 0.0

"""Offline, plan-only XY position correction for the paired firmware experiment.

Estimate nozzle displacement using the original Kalico knots, then invert
the local linear response to bounded changes in velocity. The torque words,
timestamps, sparse stream and polarity qualification remain Kalico's.
"""

from __future__ import annotations

import math

import numpy as np

from .firmware_control import ContourConfig, FrictionConfig
from .virtual_peripherals import TMC4671_MA_PER_LSB

_STARTUP_S = 0.010
_MAX_RPM_SHARE = 0.15
_MOTION_SUBSTEPS = 4


def _dynamics(p, axis, dt):
    """Discrete six-state rotor, belt and load model for one Cartesian axis."""
    m = (p.m_x_kg, p.m_y_kg)[axis]
    w = math.tau * (p.locked_rotor_x_hz, p.locked_rotor_y_hz)[axis]
    c = 2 * m * w * (p.zeta_x, p.zeta_y)[axis]
    k = m * w * w
    # Four rotor inertias reflected into each axis via A=X+Y, B=X-Y.
    M = 4 * p.rotor_inertia_kg_m2 / p.pulley_radius_m**2
    v = math.tau * p.foc_vel_bw_hz
    x = math.tau * (p.foc_pos_bw_hz or p.foc_vel_bw_hz / 4)
    i = math.tau * 1200
    e = 1 / 160e-6
    # State order: rotor speed/position, load speed/position, drive
    # acceleration and estimated rotor speed. The last two columns hold
    # constant equivalent input speed and opposing friction (N).
    a = np.zeros((8, 8))
    a[:6] = [
        [-c / M, -k / M, c / M, k / M, 1, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        [c / m, k / m, -c / m, -k / m, 0, 0, 0, -1 / m],
        [0, 0, 1, 0, 0, 0, 0, 0],
        [0, -i * v * x, 0, 0, -i, -i * v, i * v, 0],
        [e, 0, 0, 0, 0, -e, 0, 0],
    ]
    # Sixteen midpoint substeps per sync tick, condensed once per axis.
    eye = np.eye(8)
    update = np.linalg.matrix_power(np.linalg.solve(eye - (dt / 32) * a, eye + (dt / 32) * a), 16)
    return update[:6, :6].copy(), update[:6, 6:]


def _turn_weight(nominal, radius):
    """Measure the turn between two nominal XY chords at each knot."""
    k = np.arange(nominal.shape[1])
    before = nominal - nominal[:, np.maximum(k - radius, 0)]
    after = nominal[:, np.minimum(k + radius, len(k) - 1)] - nominal
    for chord in (before, after):
        chord /= np.maximum(np.linalg.norm(chord, axis=0), 1e-12)
    # Blend from cos(theta)=0.35 to -0.75. At a stop a missing
    # chord gives zero cosine, the same partial weight as a right angle.
    return np.clip((0.35 - (before * after).sum(axis=0)) / 1.10, 0.0, 1.0)


def _goal(shaped, nominal, cfg, *, sync_hz=None):
    """Retain more of the shaped timing along the local direction of travel."""
    tangent = np.gradient(shaped, axis=1)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=0), 1e-12)
    offset = nominal - shaped
    along = (offset * tangent).sum(axis=0) * tangent
    share = cfg.tangent_share
    if isinstance(cfg, ContourConfig):
        # At a reversal, missing the tip looks entirely tangential.
        # Project the goal onto the half-space retaining at least a
        # fraction of that signed gap. The floor vanishes on straights.
        radius = max(1, round(cfg.turn_window_ms * 1e-3 * sync_hz))
        share = np.maximum(share, cfg.turn_floor * _turn_weight(nominal, radius))
    return shaped + cfg.normal_share * (offset - along) + share * along


def _inverse(error_rate, response):
    """Eight iterations minimizing ||G d - e||² + ||d||² using the FIR adjoint."""
    # Young's inequality bounds the convolution operator norm by ||h||_1.
    step = 1 / (1 + np.sum(abs(response)) ** 2)
    n = len(error_rate)
    correction = np.zeros(n)
    for _ in range(8):
        residual = error_rate - np.convolve(correction, response)[:n]
        gradient = np.convolve(residual, response[::-1])[len(response) - 1 :]
        correction += step * (gradient - correction)
    return correction


def _rail_drag(free_speed, compliance, limit, knee_speed):
    """Signed opposing load for the self-consistent midpoint velocity."""
    if not free_speed or not limit:
        return 0.0
    speed = abs(free_speed)
    # F = limit * tanh((speed - compliance * F) / knee_speed).
    # Positive compliance makes this residual strictly monotone, including
    # at a reversal where explicit Coulomb sign switching can chatter.
    lo, hi = 0.0, min(limit, speed / compliance) if compliance > 0 else limit
    for _ in range(32):
        force = (lo + hi) * 0.5
        if force < limit * math.tanh((speed - compliance * force) / knee_speed):
            lo = force
        else:
            hi = force
    return math.copysign(0.5 * (lo + hi), free_speed)


def _drag_error(transition, inputs, midpoints, goal, limit, knee_speed):
    state = np.zeros(6)
    error = np.zeros_like(goal)
    compliance = -0.5 * inputs[2, 1]
    for j, speed in enumerate(midpoints, 1):
        free = transition @ state + inputs[:, 0] * speed
        drag = _rail_drag(0.5 * (state[2] + free[2]), compliance, limit, knee_speed)
        state = free + inputs[:, 1] * drag
        error[j] = goal[j] - state[3]
    return error


def _axis_correction(p, axis, dt, command, goal, equivalent_speed, horizon, *, cfg=None):
    transition, inputs = _dynamics(p, axis, dt)
    friction = p.rail_friction_n * np.tanh(np.diff(command) / dt / p.rail_friction_v0_m_s)
    speed = equivalent_speed + math.tau * (p.foc_pos_bw_hz or p.foc_vel_bw_hz / 4) * command
    midpoints = 0.5 * (speed[1:] + speed[:-1])
    forcing = np.column_stack((midpoints, friction)) @ inputs.T
    state = np.zeros(6)
    error = np.zeros_like(goal)
    for j, force in enumerate(forcing, 1):
        state = transition @ state + force
        error[j] = goal[j] - state[3]

    if isinstance(cfg, FrictionConfig) and p.rail_friction_n:
        # Penalize excess assist on a low-drag rail while retaining nominal
        # and high-drag predictions. The weighted squared-error objective
        # has the same gradient as fitting this weighted mean residual.
        error *= 0.5
        for scale, weight in (
            (1 - cfg.drag_spread, 0.20 + cfg.low_drag_bias / 2),
            (1.0, 0.10),
            (1 + cfg.drag_spread, 0.20 - cfg.low_drag_bias / 2),
        ):
            error += weight * _drag_error(
                transition, inputs, midpoints, goal, p.rail_friction_n * scale, p.rail_friction_v0_m_s
            )

    impulse = np.empty(horizon)
    state = inputs[:, 0]
    for j in range(horizon):
        impulse[j] = state[3] / dt
        state = transition @ state
    # Adjacent knots contribute equally to the midpoint command.
    return _inverse(error / dt, np.convolve(impulse, [0.5, 0.5]))


def _project(table, delta_rpm, period, sync_hz, max_torque_lsb, rpm_per_lsb, startup_s=_STARTUP_S):
    if not table:
        return []
    result = []
    for stamp, rpm, iq in table:
        # Keep startup identical for at least 10 ms, then engage smoothly over 4 ms.
        # The firmware's own sign learner can take longer and remains active.
        elapsed = (stamp - table[0][0]) / period / sync_hz
        weight = min(1.0, max(0.0, (elapsed - startup_s) / 0.004))
        room = math.floor(min(_MAX_RPM_SHARE * abs(rpm), max(0, max_torque_lsb - abs(iq)) * rpm_per_lsb))
        change = round(weight * delta_rpm[stamp // period])
        speed = rpm + min(room, max(-room, change))
        result.append((stamp, max(-2000, min(2000, speed)), iq))
    return result


def _motion_response(p, axis, dt, command, equivalent_speed, horizon):
    """Predict held FF, continuously varying position demand and load drag."""
    # Integrate the planner trace at four phases of each sample-and-hold.
    n = _MOTION_SUBSTEPS
    A, B = _dynamics(p, axis, dt / n)
    gain = math.tau * (p.foc_pos_bw_hz or p.foc_vel_bw_hz / 4)
    ff = 0.5 * (equivalent_speed[:-1] + equivalent_speed[1:])
    drive = np.repeat(ff, n) + gain * 0.5 * (command[1:] + command[:-1])
    forces = drive[:, None] * B[:, 0]
    state = np.zeros(6)
    positions = np.zeros(len(equivalent_speed))
    limit = p.rail_friction_n
    knee = p.rail_friction_v0_m_s
    compliance = -0.5 * B[2, 1]
    for i, force in enumerate(forces, 1):
        free = A @ state + force
        midpoint = 0.5 * (state[2] + free[2])
        # Skip bisection when even maximum drag leaves the velocity
        # beyond nine knees, where 1 - tanh(z) is below 3.1e-8.
        if abs(midpoint) > 9 * knee + compliance * limit:
            drag = math.copysign(limit, midpoint)
        else:
            drag = _rail_drag(midpoint, compliance, limit, knee)
        state = free + B[:, 1] * drag
        if i % n == 0:
            positions[i // n] = state[3]
    # Freeze the predicted drag for the incremental linear response.
    # d[k] drives half the interval ending at k and half the next.
    response = np.empty(horizon)
    state = np.zeros(6)
    for j in range(horizon):
        for _ in range(n):
            state = A @ state
            if j < 2:
                state += 0.5 * B[:, 0]
        response[j] = state[3] / dt
    return positions, response


def _motion_inverse(error_rate, response, room):
    """Projected least squares in XY with constraints on individual belts."""
    # Minimize ||Gd-e||² + damping ||d||² + smooth ||diff(d)||².
    # Bound the largest curvature of the half-squared objective with
    # Young's convolution inequality and ||diff||_2 <= 2.
    damping = 0.6
    smooth = 0.4
    step = 1 / (max(np.sum(abs(g)) ** 2 for g in response) + damping + 4 * smooth)
    delta = np.zeros_like(error_rate)
    for _ in range(24):
        gradient = np.empty_like(delta)
        for axis, g in enumerate(response):
            residual = error_rate[axis] - np.convolve(delta[axis], g)[: delta.shape[1]]
            gradient[axis] = np.convolve(residual, g[::-1])[len(g) - 1 :]
        change = np.diff(delta, axis=1)
        gradient[:, :-1] += smooth * change
        gradient[:, 1:] -= smooth * change
        x, y = delta + step * (gradient - damping * delta)
        # The CoreXY transform is orthogonal up to scale. Clipping
        # in belt coordinates enforces both strips in one projection.
        a = np.clip(x + y, -room[0], room[0])
        b = np.clip(x - y, -room[1], room[1])
        delta[0], delta[1] = 0.5 * (a + b), 0.5 * (a - b)
    return delta


def tracking_tables(tables, p, cfg, times, channels, period, sync_hz, ticks, max_torque_lsb):
    """Reshape Kalico speed only. All inputs are available before replay."""
    grid = np.arange(ticks + 1) * period
    a, b, x, y = [np.interp(grid, times, values) * 0.001 for values in channels]
    shaped = np.stack((0.5 * (a + b), 0.5 * (a - b)))
    goal = _goal(shaped, np.stack((x, y)), cfg, sync_hz=sync_hz)
    startup_s = cfg.startup_ms * 1e-3 if isinstance(cfg, ContourConfig) else _STARTUP_S
    speed_per_rpm = p.rotation_distance_mm * 1e-3 / 60
    rotor_mass = p.rotor_inertia_kg_m2 / p.pulley_radius_m**2
    force_per_amp = p.kt_peak_nm_per_a / p.pulley_radius_m
    speed_per_lsb = TMC4671_MA_PER_LSB * 1e-3 * force_per_amp / (rotor_mass * math.tau * p.foc_vel_bw_hz)
    # Fill omitted idle intervals only in the internal prediction.
    equivalent = np.zeros_like(shaped)
    for belt, table in enumerate(tables):
        for stamp, rpm, iq in table:
            if stamp % period or not 0 <= stamp <= ticks * period:
                raise ValueError("Tracking requires Kalico knots on the sync tick grid")
            equivalent[belt, stamp // period] = rpm * speed_per_rpm + iq * speed_per_lsb
    if getattr(cfg, "motion_preview", False):
        n = _MOTION_SUBSTEPS
        fine_grid = np.arange(n * ticks + 1) * (period / n)
        aa, bb = [np.interp(fine_grid, times, c) * 0.001 for c in channels[:2]]
        predicted, response = zip(
            *[
                _motion_response(
                    p,
                    axis,
                    1 / sync_hz,
                    0.5 * (aa + sign * bb),
                    0.5 * (equivalent[0] + sign * equivalent[1]),
                    cfg.response_ticks,
                )
                for axis, sign in enumerate((1, -1))
            ]
        )
        # Solve with the continuous allowance in m/s. _project applies
        # the actual integer limits and engagement ramp once at output.
        room = np.zeros_like(shaped)
        for belt, table in enumerate(tables):
            for stamp, rpm, iq in table:
                if stamp - table[0][0] > startup_s * period * sync_hz:
                    room[belt, stamp // period] = min(
                        abs(rpm) * speed_per_rpm * _MAX_RPM_SHARE,
                        max(0, max_torque_lsb - abs(iq)) * speed_per_lsb,
                    )
        cx, cy = _motion_inverse((goal - predicted) * sync_hz, response, room)
    else:
        cx, cy = [
            _axis_correction(
                p,
                axis,
                1 / sync_hz,
                shaped[axis],
                goal[axis],
                0.5 * (equivalent[0] + sign * equivalent[1]),
                cfg.response_ticks,
                cfg=cfg,
            )
            for axis, sign in enumerate((1, -1))
        ]
    if not np.isfinite((cx, cy)).all():
        raise ArithmeticError("Non-finite planned position correction")
    return tuple(
        _project(
            table,
            cfg.correction_gain * (cx + sign * cy) / speed_per_rpm,
            period,
            sync_hz,
            max_torque_lsb,
            speed_per_lsb / speed_per_rpm,
            startup_s,
        )
        for table, sign in zip(tables, (1, -1))
    )

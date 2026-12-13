"""Optional host-side controllers for the paired simulation only.

Kalico still computes the signed torque, burst clamp and inverse belt
dynamics. A short-horizon predictor can reshape the velocity knots before
the real MCU interpolator and sign guard. See docs/firmware_control.md.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from .virtual_peripherals import TMC4671_MA_PER_LSB


@dataclass(frozen=True)
class ControlConfig:
    preview_ms: float = 0.0
    horizon_ticks: int = 0
    current_penalty: float = 0.06
    slew_penalty: float = 0.03
    mode_space_gain: float = 0.0
    span_gain: float = 0.0
    position_gain: float = 0.0
    temp_coefficient_per_c: float = 0.0

    def __post_init__(self):
        if type(self.horizon_ticks) is not int or not 0 <= self.horizon_ticks <= 16:
            raise ValueError("horizon_ticks must be an integer in [0, 16]")
        for key, lo, hi in (
            ("preview_ms", -0.5, 0.5),
            ("current_penalty", 0.0, 1.0),
            ("slew_penalty", 0.0, 1.0),
            ("mode_space_gain", -1.0, 1.0),
            ("span_gain", 0.0, 1.0),
            ("position_gain", 0.0, 1.0),
            ("temp_coefficient_per_c", -0.005, 0.005),
        ):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{key} must be finite in [{lo}, {hi}]")


@dataclass(frozen=True)
class TrackingConfig(ControlConfig):
    """Extra fields only on the tracking trial so prior manifests stay identical."""

    response_ticks: int = 16
    normal_share: float = 0.40
    tangent_share: float = 0.10
    correction_gain: float = 1.25

    def __post_init__(self):
        super().__post_init__()
        if type(self.response_ticks) is not int or not 1 <= self.response_ticks <= 32:
            raise ValueError("response_ticks must be an integer in [1, 32]")
        for key, limit in (("normal_share", 1.0), ("tangent_share", 1.0), ("correction_gain", 1.5)):
            value = getattr(self, key)
            if type(value) not in (int, float) or not 0 <= value <= limit:
                raise ValueError(f"{key} must be in [0, {limit}]")


@dataclass(frozen=True)
class FrictionConfig(TrackingConfig):
    """An offline sensitivity envelope anchored to the nominal tracking plan."""

    normal_share: float = 0.44
    tangent_share: float = 0.08
    drag_spread: float = 0.30
    low_drag_bias: float = 0.20

    def __post_init__(self):
        super().__post_init__()
        for key, limit in (("drag_spread", 0.30), ("low_drag_bias", 0.40)):
            value = getattr(self, key)
            if type(value) not in (int, float) or not 0 <= value <= limit:
                raise ValueError(f"{key} must be in [0, {limit}]")


@dataclass(frozen=True)
class AdaptiveDragConfig(TrackingConfig):
    """Only the velocity portion of unsent knots can depend on telemetry."""

    feedback_delay_ticks: int = 2
    acceleration_aware: bool = False
    rapid_withdrawal: bool = False
    variable_withdrawal: bool = False
    planned_withdrawal: bool = False
    motion_preview: bool = False

    def __post_init__(self):
        super().__post_init__()
        if type(self.acceleration_aware) is not bool:
            raise ValueError("Expected a boolean acceleration option")
        if type(self.rapid_withdrawal) is not bool or (
            self.rapid_withdrawal and not self.acceleration_aware
        ):
            raise ValueError("Rapid withdrawal requires the acceleration-aware estimator")
        if any(
            type(v) is not bool
            for v in (self.variable_withdrawal, self.planned_withdrawal, self.motion_preview)
        ):
            raise ValueError("Expected boolean preview and withdrawal options")
        if self.variable_withdrawal and not self.rapid_withdrawal:
            raise ValueError("Variable withdrawal requires rapid withdrawal")
        if self.planned_withdrawal and not self.variable_withdrawal:
            raise ValueError("Planned withdrawal requires variable withdrawal")
        if type(self.feedback_delay_ticks) is not int or not 1 <= self.feedback_delay_ticks <= 20:
            raise ValueError("Expected 1 to 20 ticks of measured feedback delay")
        if self.span_gain:
            raise ValueError("Adaptive drag requires mirrored tables")


@dataclass(frozen=True)
class ContourConfig(AdaptiveDragConfig):
    """Project the preview goal toward the nominal tip at tight turns."""

    acceleration_aware: bool = True
    rapid_withdrawal: bool = True
    motion_preview: bool = True
    normal_share: float = 0.30
    tangent_share: float = 0.0
    correction_gain: float = 1.0
    turn_floor: float = 0.18
    turn_window_ms: float = 5.0
    startup_ms: float = 19.0

    def __post_init__(self):
        super().__post_init__()
        if not self.motion_preview:
            raise ValueError("Contour correction requires motion preview")
        for key, lo, hi in (
            ("turn_floor", 0.0, 1.0),
            ("turn_window_ms", 1.0, 15.0),
            ("startup_ms", 10.0, 50.0),
        ):
            value = getattr(self, key)
            if type(value) not in (int, float) or not lo <= value <= hi:
                raise ValueError(f"{key} must be in [{lo}, {hi}]")


_RAPID = AdaptiveDragConfig(acceleration_aware=True, rapid_withdrawal=True)
_VARIABLE = replace(_RAPID, variable_withdrawal=True)
_PLANNED = replace(_VARIABLE, planned_withdrawal=True)
_PREVIEW = replace(_RAPID, normal_share=0.25, tangent_share=0.0, correction_gain=1.0, motion_preview=True)


CONTROL_PRESETS = {
    "stock": ControlConfig(),
    "preview": ControlConfig(preview_ms=0.15),
    "coupled": ControlConfig(mode_space_gain=0.25, position_gain=0.35, temp_coefficient_per_c=-0.001),
    "predictive": ControlConfig(horizon_ticks=6),
    "combined": ControlConfig(
        preview_ms=-0.40,
        horizon_ticks=8,
        current_penalty=0.05,
        slew_penalty=0.08,
        mode_space_gain=0.25,
        position_gain=0.35,
        temp_coefficient_per_c=-0.001,
    ),
    "span": ControlConfig(span_gain=0.5),
    "tracking": TrackingConfig(),
    "friction": FrictionConfig(),
    "adaptive_drag": AdaptiveDragConfig(),
    "accel_drag": AdaptiveDragConfig(acceleration_aware=True),
    "transition_drag": _RAPID,
    "variable_drag": _VARIABLE,
    "planned_drag": _PLANNED,
    "preview_drag": _PREVIEW,
    "contour_drag": ContourConfig(),
    "combined_drag": replace(_PREVIEW, variable_withdrawal=True, planned_withdrawal=True),
}


def generator_options(ff, p, origin, control, ambient_c, axis, motor_end):
    """Bind the real generator's callbacks to absolute XY in the fixture."""
    x0, y0 = origin
    bounds = p.x_min_mm, p.x_max_mm, p.y_min_mm, p.y_max_mm
    options = {}
    if control.mode_space_gain:
        coupling = ff.CoreXYModeSpaceCoupling(
            *bounds, belt_share=control.mode_space_gain, fixed_span_mm=p.fixed_span_mm
        )
        options["mode_space_coupling"] = lambda x, y: coupling(x0 + x, y0 + y)
    if control.span_gain:
        span = ff.AWDSpanWeighting(
            *bounds, belt_axis=axis, motor_end=motor_end, fixed_span_mm=p.fixed_span_mm
        )
        options["span_weight"] = lambda x, y: 1.0 + control.span_gain * (span(x0 + x, y0 + y) - 1.0)
    if control.position_gain or control.temp_coefficient_per_c:
        temperature = 1.0 + control.temp_coefficient_per_c * (ambient_c - 25.0)
        center = (0.5 * (bounds[0] + bounds[1]), 0.5 * (bounds[2] + bounds[3]))

        def frequency(direction, dx, dy):
            along_x = direction == "x"
            locked = p.locked_rotor_x_hz if along_x else p.locked_rotor_y_hz
            ratio = 1.0
            if control.position_gain:
                x, y = x0 + dx, y0 + dy
                grid = p.fea_freq_x_grid_hz if along_x else p.fea_freq_y_grid_hz
                if grid is not None and p.fea_x_points_mm is not None and p.fea_y_points_mm is not None:
                    ratio = p.sample_spatial_freq_hz(x, y, direction) / p.sample_spatial_freq_hz(
                        *center, direction
                    )
                else:
                    # Two parallel elastic spans on each loop. With unequal
                    # lengths the stiffness ratio to center is 1/(4*w*(1-w)).
                    stiffness = 0.0
                    for belt in (0, 1):
                        rear, front = ff.calc_awd_span_weights(
                            x, y, *bounds, belt_axis=belt, fixed_span_mm=p.fixed_span_mm
                        )
                        stiffness += 0.5 / (4.0 * rear * front)
                    ratio = math.sqrt(stiffness)
            factor = temperature * (1 + control.position_gain * (ratio - 1))
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError("Invalid spatial or temperature frequency correction")
            return locked * max(0.85, min(1.15, factor))

        options["belt_freq"] = frequency
    return options


def _first_move(horizon, decay, current, slew):
    """Condense a linear finite-horizon tracking problem to its first move.

    Units are rpm, with current represented by its equivalent velocity
    error. Inputs are initial speed, previous command, desired end speeds,
    known acceleration forcing and the Kalico torque plan.
    """
    i = np.arange(horizon)
    lag = i[:, None] - i
    g = (1.0 - decay) * np.tril(decay ** np.maximum(lag, 0))
    prior = np.vstack((np.zeros(horizon), g[:-1]))
    identity = np.eye(horizon)
    response = identity - prior
    diff = identity - np.eye(horizon, k=-1)
    normal = g.T @ g + current * response.T @ response + slew * diff.T @ diff
    first = np.linalg.solve(normal, identity[0])
    tracking = g @ first
    effort = current * (response @ first)
    state = (effort - decay * tracking) @ (decay**i)
    return state, slew * first[0], tracking, effort @ prior - tracking @ g, -effort


def predictive_velocity(table, p, config, period, sync_hz, max_torque_lsb, resistance_ratio):
    """Replan speed on each uninterrupted stream, preserving every torque and clock."""
    h = config.horizon_ticks
    if not h or not table:
        return table
    omega = math.tau * p.foc_vel_bw_hz
    beta = omega / sync_hz
    decay = math.exp(-beta)
    # The same rotor-only velocity loop used by CoreXYFeedback, expressed
    # as amperes per rpm. Never infer future feedback from a replay.
    amp_rpm = (
        p.rotor_inertia_kg_m2
        * omega
        / (p.pulley_radius_m * p.kt_peak_nm_per_a)
        * p.rotation_distance_mm
        * 1e-3
        / 60.0
    )
    lsb_rpm = TMC4671_MA_PER_LSB * 1e-3 / amp_rpm
    state, prior, track, forcing, effort = _first_move(
        h, decay, config.current_penalty * resistance_ratio, config.slew_penalty
    )
    result = []
    start = 0
    while start < len(table):
        end = start + 1
        while end < len(table) and table[end][0] == table[end - 1][0] + period:
            end += 1
        block = table[start:end]
        # The final zero is explicit. Pad the short remaining horizons at
        # rest. The solver restarts after true gaps in the sparse stream.
        speed = np.array([v for _, v, _ in block] + [0] * h, dtype=float)
        torque = np.array([iq for _, _, iq in block] + [0] * h, dtype=float)
        target = 0.5 * (speed[:-1] + speed[1:])
        accel = (speed[1:] - np.r_[0.0, speed[:-2]]) / (2.0 * beta)
        # All future terms are known on the shaped plan. Only two scalar
        # state terms depend on previously projected, quantized commands.
        bias = (
            np.correlate(target, track, "valid")
            + np.correlate(accel, forcing, "valid")
            + np.correlate(torque[:-1] * lsb_rpm, effort, "valid")
        )
        v = prev = 0.0
        for i, (stamp, rpm, iq) in enumerate(block):
            proposed = bias[i] + state * v + prior * prev
            # Preserve zero and sign, limit extra velocity-loop demand by
            # the remaining current reserve and respect the MCU speed cap.
            room = min(abs(rpm) * 0.2, max(0, max_torque_lsb - abs(iq)) * lsb_rpm)
            delta = max(-math.floor(room), min(math.floor(room), round(proposed - rpm)))
            prev = max(-2000, min(2000, rpm + delta))
            result.append((stamp, prev, iq))
            v = decay * v + (1.0 - decay) * (prev + accel[i])
        start = end
    return result


def align_streams(rear, front):
    """Pair board knots without inserting packets across mutual idle gaps."""

    def expand(table):
        return {t: (v, iq) for t, v, iq in table}

    a, b = expand(rear), expand(front)
    stamps = sorted(a.keys() | b.keys())
    return tuple([(t, *stream.get(t, (0, 0))) for t in stamps] for stream in (a, b))

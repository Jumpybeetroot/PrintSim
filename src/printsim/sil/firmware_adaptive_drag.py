"""Causal feedback to the Kalico host-table experiment, isolated from the plant."""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from .kalico_bridge import _load_py_module


@dataclass(frozen=True)
class DragPlan:
    """Nominal inputs only. Built before perturbing the simulated machine."""

    module: str
    calibration: tuple[float, ...]
    low: tuple
    high: tuple
    period: int
    delay: int
    acceleration_aware: bool = False
    rapid_withdrawal: bool = False
    variable_withdrawal: bool = False
    planned_withdrawal: bool = False

    def __post_init__(self):
        if type(self.rapid_withdrawal) is not bool or (
            self.rapid_withdrawal and not self.acceleration_aware
        ):
            raise ValueError("Rapid withdrawal requires the acceleration-aware estimator")

        if type(self.variable_withdrawal) is not bool or (
            self.variable_withdrawal and not self.rapid_withdrawal
        ):
            raise ValueError("Variable withdrawal requires rapid withdrawal")
        if type(self.planned_withdrawal) is not bool or (
            self.planned_withdrawal and not self.variable_withdrawal
        ):
            raise ValueError("Planned withdrawal requires variable withdrawal")

    @classmethod
    def build(
        cls,
        repo,
        p,
        tables,
        low,
        high,
        period,
        delay,
        *,
        acceleration_aware=False,
        rapid_withdrawal=False,
        variable_withdrawal=False,
        planned_withdrawal=False,
    ):
        for nominal, left, right in zip(tables, low, high, strict=True):
            for base, a, b in zip(nominal, left, right, strict=True):
                if a[::2] != base[::2] or b[::2] != base[::2]:
                    raise ValueError("Adaptive knots must preserve time and torque")
        module = Path(repo).resolve() / "klippy/extras/tmc4671_rail_drag.py"
        if not module.is_file():
            raise ValueError("Adaptive drag requires a matching Kalico host with tmc4671_rail_drag.py")
        reflected = 4 * p.rotor_inertia_kg_m2 / p.pulley_radius_m**2
        calibration = (
            p.rail_friction_n,
            p.kt_peak_nm_per_a / p.pulley_radius_m,
            p.rotation_distance_mm,
            p.m_x_kg + reflected,
            p.m_y_kg + reflected,
        )
        if acceleration_aware:
            # Use the nominal locked-rotor calibration, never the machine under test.
            calibration += (
                reflected,
                p.locked_rotor_x_hz,
                p.locked_rotor_y_hz,
                p.rail_friction_v0_m_s * 1000,
            )
        return cls(
            str(module),
            calibration,
            low,
            high,
            period,
            delay,
            acceleration_aware,
            rapid_withdrawal,
            variable_withdrawal,
            planned_withdrawal,
        )

    def identity(self):
        return dict(
            nominal_n=self.calibration[0],
            acceleration_aware=self.acceleration_aware,
            **({"rapid_withdrawal": True} if self.rapid_withdrawal else {}),
            **({"variable_withdrawal": True} if self.variable_withdrawal else {}),
            **({"planned_withdrawal": True} if self.planned_withdrawal else {}),
            calibration=list(self.calibration),
            feedback_delay_ms=self.delay,
            encoder_counts_per_rev=65536,
            samples_per_tick=25,
            low_sha256=hashlib.sha256(repr(self.low).encode()).hexdigest(),
            high_sha256=hashlib.sha256(repr(self.high).encode()).hexdigest(),
        )


class DragFeedback:
    """One fresh observer for both boards. Never given the trial's machine or truth."""

    def __init__(self, plan, *, sensor=None, motion=None):
        self.sensor = sensor
        self.delay = sensor.delay_ticks if sensor is not None else plan.delay
        self.plan = plan
        module = _load_py_module("sil_kalico_rail_drag", Path(plan.module))
        if plan.acceleration_aware and not hasattr(module, "AccelDragEstimator"):
            raise ValueError("accel_drag needs a Kalico checkout with AccelDragEstimator")
        estimator = module.AccelDragEstimator if plan.acceleration_aware else module.RailDragEstimator
        if plan.rapid_withdrawal:
            if not hasattr(module, "TransitionDragEstimator"):
                raise ValueError("transition_drag needs a Kalico checkout with TransitionDragEstimator")
            estimator = module.TransitionDragEstimator
        options = {}
        if plan.variable_withdrawal:
            if not hasattr(module, "AdaptiveWithdrawalEstimator"):
                raise ValueError("Variable withdrawal needs Kalico AdaptiveWithdrawalEstimator")
            estimator = module.AdaptiveWithdrawalEstimator
            if plan.planned_withdrawal and motion is None:
                raise ValueError("Planned withdrawal needs the frozen XY capture")
            options = dict(motion=motion if plan.planned_withdrawal else None, delay=self.delay)
        self.estimator = estimator(*plan.calibration, **options)
        self.last_live_ms = None
        self.pending = deque()
        self.sums = [0.0] * 4
        self.count = 0
        self.adjusted = self.submitted = self.peak = 0
        self.first = self.last = None
        self.last_tick = 0
        self.commands = hashlib.sha256()

    def adc(self, iq):
        # Snapshot the measured q ADC after each PWM sample. The array is
        # mutable, so accumulate now rather than retaining a reference.
        for i in range(4):
            self.sums[i] += iq[i]
        self.count += 1

    def sample(self, tick, enc):
        if tick != self.last_tick + 1:
            raise ValueError("Expected contiguous observer ticks")
        self.last_tick = tick
        mean = tuple(v / 25 for v in self.sums) if self.count == 25 else None
        self.sums = [0.0] * 4
        self.count = 0
        if self.sensor is not None:
            mean = self.sensor.measure(tick, mean)
        self.pending.append((tick, tuple(enc), mean))
        if len(self.pending) > self.delay:
            self.estimator.observe(*self.pending.popleft())
        if self.estimator.estimate_n is not None:
            self.last = self.estimator.estimate_n
            self.last_live_ms = tick
        return dict(
            drag_iq_a=list(mean) if mean is not None else None,
            drag_encoder=list(enc),
            drag_estimate_n=self.estimator.estimate_n,
            drag_scale=self.estimator.scale,
        )

    def speed(self, axis, index, stamp, rpm):
        # Called only at submission. The board retains its timestamp,
        # torque, queue horizon, transport, polarity learner and guards.
        offset = self.estimator.scale - 1.0
        bank = self.plan.high if offset > 0 else self.plan.low
        at, endpoint, _ = bank[axis][index]
        if at != stamp or stamp <= self.last_tick * self.plan.period:
            raise ValueError("Expected an unsent future adaptive knot")
        change = round((endpoint - rpm) * min(1.0, abs(offset) / 0.30))
        speed = rpm + change
        if not -2000 <= speed <= 2000 or speed * rpm < 0:
            raise ValueError("Invalid adaptive velocity")
        self.submitted += 1
        self.commands.update(f"{self.last_tick},{axis},{stamp},{speed}\n".encode())
        if change:
            self.adjusted += 1
            self.peak = max(self.peak, abs(change))
            if self.first is None:
                self.first = stamp / self.plan.period
        return speed

    def summary(self):
        return dict(
            nominal_n=self.plan.calibration[0],
            estimate_n=self.last,
            last_live_ms=self.last_live_ms,
            **(
                dict(
                    dynamic_windows=self.estimator.dynamic_windows,
                    ambiguity_ticks=self.estimator.ambiguous_updates,
                )
                if self.plan.acceleration_aware
                else {}
            ),
            **(
                dict(
                    withdrawals=self.estimator.withdrawals,
                    last_withdrawal_ms=(
                        self.estimator.last_withdrawal_tick + self.delay
                        if self.estimator.last_withdrawal_tick is not None
                        else None
                    ),
                )
                if self.plan.rapid_withdrawal
                else {}
            ),
            **(
                dict(
                    strength_vetoes=self.estimator.strength_vetoes,
                    motion_vetoes=self.estimator.motion_vetoes,
                    last_strength=self.estimator.last_strength,
                )
                if self.plan.variable_withdrawal
                else {}
            ),
            accepted_windows=self.estimator.accepted,
            rejected_windows=self.estimator.rejected,
            submitted_knots=self.submitted,
            adjusted_knots=self.adjusted,
            first_change_ms=self.first,
            peak_change_rpm=self.peak,
            feedback_delay_ms=self.delay,
            commands_sha256=self.commands.hexdigest(),
        )

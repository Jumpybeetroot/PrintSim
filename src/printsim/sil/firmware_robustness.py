"""Seeded, matched changes of rail load and nuisance conditions for paired replay.

Only the sensor model belongs on the telemetry path. Load, timing and machine
draws remain on the plant side. Ranges describe sensitivity tests, not priors.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from .firmware_lab import DragStep, Experiment


@dataclass(frozen=True)
class SensorProfile:
    """Post-conversion error of the four reported q currents, in A1/A2/B1/B2 order."""

    delay_ticks: int
    bias_ma: tuple[float, ...]
    drift_ma: tuple[float, ...]
    tau_ms: float

    def __post_init__(self):
        if type(self.delay_ticks) is not int or not 1 <= self.delay_ticks <= 6:
            raise ValueError("Expected a sensor delay of 1 to 6 milliseconds")
        if type(self.tau_ms) not in (float, int) or not 50 <= self.tau_ms <= 500:
            raise ValueError("Expected a sensor drift time constant of 50 to 500 ms")
        for field in ("bias_ma", "drift_ma"):
            values = getattr(self, field)
            if (
                not isinstance(values, (list, tuple))
                or len(values) != 4
                or any(type(v) not in (float, int) or not -3.0 <= v <= 3.0 for v in values)
            ):
                raise ValueError("Expected four finite sensor offsets within ±3 mA")
            # JSON rehydrates the channel tuples as lists.
            object.__setattr__(self, field, tuple(values))

    def measure(self, tick, mean):
        """Sample at acquisition time, before delaying the complete 1 ms frame."""
        if type(tick) is not int or tick < 1:
            raise ValueError("Expected a positive millisecond telemetry clock")
        if (
            not isinstance(mean, (tuple, list))
            or len(mean) != 4
            or any(type(v) not in (int, float) or not -3.5 <= v <= 3.5 for v in mean)
        ):
            return None
        fraction = -math.expm1(-tick / self.tau_ms)
        # Do not clip: an out-of-range measurement must disarm the estimator.
        return tuple(
            iq + (bias + fraction * drift) * 1e-3
            for iq, bias, drift in zip(mean, self.bias_ma, self.drift_ma, strict=True)
        )


@dataclass(frozen=True)
class RobustnessProfile:
    sensor: SensorProfile
    drive_seed: int
    adc_noise_ma: float
    encoder_runout_um: float
    transport_seed: int
    latency_us: float
    jitter_us: float
    stall_us: float
    damping_scale: float
    backlash_um: float
    runout_um: float


@dataclass(frozen=True, kw_only=True)
class RobustControl(Experiment):
    robustness: RobustnessProfile


@dataclass(frozen=True, kw_only=True)
class RobustStep(DragStep):
    robustness: RobustnessProfile


def robustness_cases(nominal_end_ticks: int, period: int, count: int, seed: int) -> tuple[Experiment, ...]:
    """Return one constant control and one hidden step per independent draw.

    Freeze once per job on the reference clock. As with the fixed timing
    sweep, the denominator includes lead-in and excludes post-motion settling.
    Draws are prefix-stable across counts and shared across jobs of a stage.
    """
    if type(count) is not int or not 0 <= count <= 64 or type(seed) is not int:
        raise ValueError("Expected 0 to 64 robustness pairs and an integer seed")
    if not count:
        return ()
    if (
        type(period) is not int
        or period < 1
        or type(nominal_end_ticks) is not int
        or nominal_end_ticks < 2 * period
    ):
        raise ValueError("Robustness needs at least two nominal sync intervals")
    rows = []
    order = random.Random(f"robust-order-v1/{seed}")
    delays = list(range(1, 7))
    for index in range(count):
        # Balance direction in consecutive pairs and delay in blocks of six.
        if index % 6 == 0:
            order.shuffle(delays)
        if index % 2 == 0:
            rising = bool(order.getrandbits(1))
        else:
            rising = not rising
        rng = random.Random(f"robust-v1/{seed}/{index}")
        draw = rng.uniform
        low, high = draw(0.70, 0.90), draw(1.10, 1.30)
        start, end = (low, high) if rising else (high, low)
        permille = rng.randint(250, 750)
        tick = max(1, nominal_end_ticks * permille // (1000 * period))
        profile = RobustnessProfile(
            sensor=SensorProfile(
                delay_ticks=delays[index % 6],
                bias_ma=tuple(draw(-2, 2) for _ in range(4)),
                drift_ma=tuple(draw(-3, 3) for _ in range(4)),
                tau_ms=draw(50, 500),
            ),
            drive_seed=rng.randrange(2**31),
            adc_noise_ma=draw(0.2, 2.0),
            encoder_runout_um=draw(0.5, 3.0),
            transport_seed=rng.randrange(2**31),
            latency_us=draw(200, 400),
            jitter_us=draw(50, 200),
            stall_us=draw(0, 650),
            damping_scale=draw(0.8, 1.2),
            backlash_um=draw(0, 5),
            runout_um=draw(1, 8),
        )
        common = dict(
            drag_scale=start,
            x_stiffness_scale=draw(0.90, 1.10),
            y_stiffness_scale=draw(0.90, 1.10),
            robustness=profile,
        )
        label = f"robust_{index + 1:03d}"
        rows.append(RobustControl(label + "_control", **common))
        rows.append(RobustStep(label + "_step", change_tick=tick, end_drag_scale=end, **common))
    return tuple(rows)


def apply_robustness(data, case):
    """Replace only the simulated plant and packet settings after planning."""
    if not isinstance(case, (RobustControl, RobustStep)):
        return data
    a = data.advanced
    if a is None or a.transport is None or a.mechanics is None or a.drive is None:
        raise ValueError("Robustness requires sampled drive, mechanics and transport")
    if data.clock_hz != 1000 * data.period:
        raise ValueError("Robustness requires a 1 kHz sync clock")
    p = case.robustness
    advanced = replace(
        a,
        drive=replace(
            a.drive, seed=p.drive_seed, adc_noise_ma=p.adc_noise_ma, encoder_runout_um=p.encoder_runout_um
        ),
        mechanics=replace(
            a.mechanics, damping_scale=p.damping_scale, backlash_um=p.backlash_um, runout_um=p.runout_um
        ),
        transport=replace(
            a.transport,
            seed=p.transport_seed,
            latency_us=p.latency_us,
            jitter_us=p.jitter_us,
            stall_us=p.stall_us,
        ),
    )
    return replace(data, advanced=advanced)

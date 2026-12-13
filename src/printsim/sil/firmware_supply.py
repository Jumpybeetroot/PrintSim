"""Optional common DC link for all four two-phase inverters.

Positive power is drawn from the link. Simultaneous generating and motoring
drives exchange power before the capacitor or shunt sees the difference.
The source supplies but cannot sink current. Conversion losses, parasitic
inductance, switching ripple, supply shutdown and brake temperature are
outside this averaged model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .print_soak import PrintSoakConfig

# PlantParams reserves eight percent of DC voltage for modulation headroom.
USABLE_FRACTION = 0.92


class SupplyCollapseError(ValueError):
    """The requested step has no positive DC operating voltage."""


def _positive(value: float, name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class SupplyConfig:
    """Common-link parameters. Source impedance and current limit are assumptions.

    With a brake resistance, the ideal chopper turns on at brake_threshold_v
    (nominal + 4.5 V by default, following print_soak's 48 V example).
    """

    capacitance_uf: float = PrintSoakConfig.nominal_bulk_capacitance_uf
    source_resistance_ohm: float = 0.10
    source_limit_a: float = 10.0
    brake_resistance_ohm: float | None = None
    brake_threshold_v: float | None = None

    def __post_init__(self):
        _positive(self.capacitance_uf, "capacitance_uf")
        _positive(self.source_resistance_ohm, "source_resistance_ohm")
        _positive(self.source_limit_a, "source_limit_a")
        if self.brake_resistance_ohm is not None:
            _positive(self.brake_resistance_ohm, "brake_resistance_ohm")
        if self.brake_threshold_v is not None:
            _positive(self.brake_threshold_v, "brake_threshold_v")
            if self.brake_resistance_ohm is None:
                raise ValueError("brake_threshold_v requires brake_resistance_ohm")


class SharedSupply:
    """Finite DC link driven by the signed mean terminal power of one substep.

    Use the voltage at the beginning of each substep to cap all drive
    commands together. The supply updates once their electrical work is
    known. Source, brake and load energies are measured at the DC link.
    """

    def __init__(self, nominal_v: float, config: SupplyConfig):
        _positive(nominal_v, "nominal_v")
        self.config = config
        self.nominal_v = nominal_v
        self.capacitance_f = config.capacitance_uf * 1e-6
        self.brake_threshold_v = config.brake_threshold_v
        if config.brake_resistance_ohm is not None:
            if self.brake_threshold_v is None:
                self.brake_threshold_v = nominal_v + 4.5
            if self.brake_threshold_v <= nominal_v:
                raise ValueError("brake_threshold_v must exceed nominal_v")
        self.voltage_v = self.min_bus_v = self.peak_bus_v = nominal_v
        self.power_w = self.source_a = self.brake_w = 0.0
        self.source_j = self.brake_j = self.load_j = self.regen_j = 0.0
        self.peak_source_a = self.peak_brake_w = self.peak_load_w = self.peak_regen_w = 0.0

    @property
    def usable_v(self) -> float:
        return USABLE_FRACTION * self.voltage_v

    @property
    def supply_residual_j(self) -> float:
        v0, v = self.nominal_v, self.voltage_v
        delta = 0.5 * self.capacitance_f * (v - v0) * (v + v0)
        return delta + self.load_j - self.regen_j + self.brake_j - self.source_j

    def model_info(self) -> dict:
        return dict(
            nominal_v=self.nominal_v,
            usable_fraction=USABLE_FRACTION,
            capacitance_uf=self.config.capacitance_uf,
            source_resistance_ohm=self.config.source_resistance_ohm,
            source_limit_a=self.config.source_limit_a,
            brake_resistance_ohm=self.config.brake_resistance_ohm,
            brake_threshold_v=self.brake_threshold_v,
        )

    def metrics(self) -> dict[str, float]:
        return dict(
            min_bus_v=self.min_bus_v,
            peak_bus_v=self.peak_bus_v,
            peak_source_a=self.peak_source_a,
            peak_brake_w=self.peak_brake_w,
            peak_load_w=self.peak_load_w,
            peak_regen_w=self.peak_regen_w,
            source_j=self.source_j,
            load_j=self.load_j,
            regen_j=self.regen_j,
            brake_j=self.brake_j,
            supply_residual_j=self.supply_residual_j,
        )

    def _brake_work(self, h: float, power_w: float) -> float:
        """Integrate resistor heat with turn-on, turn-off and duty modulation.

        Above the threshold, excess capacitor energy x obeys
        dx/dt = -P - Vth^2/R - 2x/(RC). At x=0 a chopper can match
        regeneration up to Vth^2/R by modulating the resistor duty.
        """
        threshold, r = self.brake_threshold_v, self.config.brake_resistance_ohm
        if threshold is None or r is None:
            return 0.0
        c, v = self.capacitance_f, self.voltage_v
        excess = 0.5 * c * (v - threshold) * (v + threshold)
        if excess <= 0.0:
            if excess <= h * power_w:
                return 0.0
            # Threshold crossed partway through a generating interval.
            h -= excess / power_w
            excess = 0.0
        decay = 2.0 / (r * c)
        base = power_w + threshold * threshold / r
        drop = (base + decay * excess) * (-math.expm1(-decay * h) / decay)
        if drop > excess:
            if power_w > 0.0:
                # Reach the release voltage and switch off for the remainder.
                h = math.log1p(decay * excess / base) / decay
            drop = excess
        return max(0.0, drop - h * power_w)

    def step(self, h: float, power_w: float) -> None:
        """Account for h seconds of net load, or raise on a collapsed link.

        The backward Euler balance in capacitor *energy* uses the endpoint
        source current clip((Vn - V) / R, 0, Imax). Each branch is a quadratic
        in V. The positive high-voltage root continues the preceding state.
        With the source off, capacitor and resistor energy are integrated
        exactly for held power. brake_w is averaged over this interval.
        """
        _positive(h, "step duration")
        if not math.isfinite(power_w):
            raise ValueError("Expected finite net drive power")
        c, v0, vn = self.capacitance_f, self.voltage_v, self.nominal_v
        brake_j = self._brake_work(h, power_w)
        work = h * power_w + brake_j
        deficit = 0.5 * c * (vn - v0) * (vn + v0) + work
        source_a, source_time = 0.0, h
        if deficit > 0.0:
            if v0 > vn and power_w > 0.0:
                # No source current flows until the capacitor reaches Vn.
                source_time = deficit / power_w
            # In voltage drop d = Vn - V, solve
            # deficit = (C + h/R)*Vn*d - (C/2 + h/R)*d^2.
            # Rationalizing the small root protects readings near idle.
            r = self.config.source_resistance_ohm
            g = source_time / r
            linear = (c + g) * vn
            disc = linear * linear - 4.0 * (0.5 * c + g) * deficit
            if disc < 0.0:
                self._collapse(h, power_w)
            drop = 2.0 * deficit / (linear + math.sqrt(disc))
            source_a = drop / r
            v = vn - drop
            if source_a > self.config.source_limit_a:
                # Current limited: C/2 * V^2 - h * Imax * V = E0 - work.
                source_a = self.config.source_limit_a
                charge = source_time * source_a
                disc = charge * charge + 2.0 * c * (0.5 * c * v0 * v0 - work)
                if disc < 0.0:
                    self._collapse(h, power_w)
                v = (charge + math.sqrt(disc)) / c
        else:
            v = math.sqrt(v0 * v0 - 2.0 * work / c)
        if not math.isfinite(v) or v <= 0.0:
            self._collapse(h, power_w)
        self.voltage_v, self.power_w = v, power_w
        self.source_a, self.brake_w = source_a, brake_j / h
        self.min_bus_v, self.peak_bus_v = min(self.min_bus_v, v), max(self.peak_bus_v, v)
        self.peak_source_a = max(self.peak_source_a, source_a)
        self.peak_brake_w = max(self.peak_brake_w, self.brake_w)
        self.peak_load_w = max(self.peak_load_w, power_w)
        self.peak_regen_w = max(self.peak_regen_w, -power_w)
        self.source_j += source_time * v * source_a
        self.brake_j += brake_j
        if power_w < 0.0:
            self.regen_j -= h * power_w
        else:
            self.load_j += h * power_w

    def _collapse(self, h: float, power_w: float) -> None:
        raise SupplyCollapseError(
            f"DC bus collapse from {self.voltage_v:g} V at {power_w:g} W over {h:g} s"
        )

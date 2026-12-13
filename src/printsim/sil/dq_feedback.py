"""Two-phase rotating-frame CoreXY drive with individual motor temperatures.

The two orthogonal windings use peak currents and a power-invariant rotation:
copper loss is R*(id**2 + iq**2) and shaft torque is Kt*iq. Both axes use
the same phase inductance. The regulator averages switching over the step
and assumes ideal phase alignment. No inverter, iron or magnet losses are
included. A prescribed bus is the default. An optional finite shared supply
responds to the signed electrical work of all four motors.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .corexy_feedback import _AMP_PER_LSB, CoreXYFeedback
from .firmware_supply import USABLE_FRACTION, SharedSupply, SupplyConfig
from .flexible_frame import FlexibleFrame
from .plant import PlantParams
from .print_soak import COPPER_REF_TEMP_C, SoakMotorParams

if TYPE_CHECKING:
    from .firmware_mechanics import MechanicsConfig


class DQCoreXYFeedback(CoreXYFeedback):
    """Optional four-drive plant for the firmware lab.

    The inherited current and voltage arrays are signed q-axis values.
    flux_lsb commands signed d-axis current in the same units as torque.
    The peak and limit counters use vector magnitudes after PID and offsets.
    Temperatures start at initial_c for both nodes of every motor. Only
    thermal RC constants and the copper coefficient come from thermal.
    """

    def __init__(
        self,
        params: PlantParams,
        clock_hz: int,
        *,
        pole_pairs: int = 50,
        ambient_c: float = 25.0,
        initial_c: float = 25.0,
        frame: bool = True,
        pid_limit_lsb: int | None = None,
        load_bias_a: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0),
        thermal: SoakMotorParams | None = None,
        supply: SupplyConfig | None = None,
        mechanics: MechanicsConfig | None = None,
    ):
        super().__init__(params, clock_hz, pid_limit_lsb=pid_limit_lsb, load_bias_a=load_bias_a)
        if (
            isinstance(pole_pairs, bool)
            or not math.isfinite(pole_pairs)
            or pole_pairs < 1
            or pole_pairs != int(pole_pairs)
        ):
            raise ValueError("pole_pairs must be a positive integer")
        self.pole_pairs = int(pole_pairs)
        self.ambient_c, self.initial_c = float(ambient_c), float(initial_c)
        t = thermal if thermal is not None else SoakMotorParams.from_plant_params(params)
        self._rw, self._rc = t.r_ws_k_per_w, t.r_sa_k_per_w
        self._cw, self._cc = t.c_winding_j_per_k, t.c_stator_j_per_k
        self._alpha = t.copper_tempco_per_k
        if not all(math.isfinite(x) and x > 0 for x in (self._rw, self._rc, self._cw, self._cc)):
            raise ValueError("Thermal resistances and heat capacities must be finite and positive")
        if not math.isfinite(self._alpha) or self._alpha < 0:
            raise ValueError("Copper coefficient must be finite and nonnegative")
        for temp in (self.ambient_c, self.initial_c):
            resistance = self._resistance_at(temp)
            if temp <= -273.15 or not math.isfinite(resistance) or resistance <= 0:
                raise ValueError("Invalid temperature for the linear copper resistance model")
        self._kt = params.kt_peak_nm_per_a
        self._radius = params.pulley_radius_m
        self._reactance_per_speed = self._inductance * self.pole_pairs / self._radius
        self.frame = FlexibleFrame(params, enabled=frame)
        self._pwm_v = None
        self.mechanics = None
        if mechanics is not None:
            from .firmware_mechanics import BeltMechanics

            self.mechanics = BeltMechanics(params, self.frame, mechanics)
        self.supply = SharedSupply(self._bus / USABLE_FRACTION, supply) if supply is not None else None
        self.flux_lsb = [0] * 4
        self.id_a = [0.0] * 4
        self.vd_v = [0.0] * 4
        self.vq_v = self.voltage
        self.torque_nm = [0.0] * 4
        self.peak_id_a = 0.0
        self.winding_c = [self.initial_c] * 4
        self.case_c = [self.initial_c] * 4
        self.resistance_ohm = [self._resistance_at(self.initial_c)] * 4
        self.peak_winding_c = self.initial_c
        self.copper_loss_by_motor_j = [0.0] * 4
        self.case_to_ambient_j = [0.0] * 4
        # Tiny thermal steps retain precision as differences from initial_c.
        self._winding_rise = [0.0] * 4
        self._case_rise = [0.0] * 4
        self._initial_heat_j = 0.0
        self.current_square_a2s = [0.0] * 4

    def start_thermal(self, winding, case):
        """Initialize a fresh controller replay with the preceding thermal state."""
        if self.substeps or len(winding) != 4 or len(case) != 4:
            raise ValueError("Expected four winding/case temperatures before any motion")
        if any(not math.isfinite(t) or self._resistance_at(t) <= 0 for t in (*winding, *case)):
            raise ValueError("Invalid thermal state")
        self.winding_c[:], self.case_c[:] = winding, case
        self._winding_rise = [t - self.initial_c for t in winding]
        self._case_rise = [t - self.initial_c for t in case]
        self._initial_heat_j = self._cw * sum(self._winding_rise) + self._cc * sum(self._case_rise)
        self.resistance_ohm = [self._resistance_at(t) for t in winding]
        self.peak_winding_c = max(winding)

    def _resistance_at(self, temp_c: float) -> float:
        return self._resistance * (1.0 + self._alpha * (temp_c - COPPER_REF_TEMP_C))

    def model_info(self) -> dict:
        """Serializable drive and thermal assumptions for replay reports."""
        info = dict(
            motor_phases=2,
            pole_pairs=self.pole_pairs,
            r_phase_25c_ohm=self._resistance,
            l_phase_h=self._inductance,
            kt_peak_nm_per_a=self._kt,
            i_peak_limit_a=self._limit,
            v_bus_usable_v=self._bus,
            pid_limit_lsb=self.pid_limit_lsb,
            ambient_c=self.ambient_c,
            initial_c=self.initial_c,
            thermal=dict(
                copper_tempco_per_k=self._alpha,
                r_ws_k_per_w=self._rw,
                r_sa_k_per_w=self._rc,
                c_winding_j_per_k=self._cw,
                c_stator_j_per_k=self._cc,
            ),
            frame=self.frame.model_info(),
        )
        if self.supply is not None:
            info["supply"] = self.supply.model_info()
        if self.mechanics is not None:
            info["mechanics"] = self.mechanics.model_info()
        return info

    @property
    def frame_m(self) -> list[float]:
        return self.frame.frame_m

    @property
    def peak_frame_m(self) -> float:
        return self.frame.peak_frame_m

    @property
    def mechanical_energy_j(self) -> float:
        if self.mechanics is not None:
            return self.mechanics.mechanical_energy_j(self)
        return self.frame.mechanical_energy_j(self)

    @property
    def magnetic_energy_j(self) -> float:
        return super().magnetic_energy_j + 0.5 * self._inductance * sum(d * d for d in self.id_a)

    @property
    def thermal_residual_j(self) -> float:
        """Change of stored heat plus signed heat rejected minus electrical loss."""
        stored = self._cw * sum(self._winding_rise) + self._cc * sum(self._case_rise)
        return stored - self._initial_heat_j + sum(self.case_to_ambient_j) - self.copper_loss_j

    def _step(self, h: float) -> None:
        # Midpoint winding equations for each non-salient motor:
        #   vd = R*id + L*id' - b*iq
        #   vq = R*iq + L*iq' + b*id + k*v
        # Freeze b = electrical_speed * L and R at the start of the
        # interval. The skew terms do zero work for any b. Use the exact
        # midpoint shaft speed v for back EMF and for mechanical work.
        k = self._force_per_amp
        bus = self._bus if self.supply is None else self.supply.usable_v
        dynamic = 2.0 * self._inductance / h
        drive, drag = [0.0] * 4, [0.0] * 4
        winding = []
        for i in range(4):
            raw = self._raw_request(i)
            pid = max(-self.pid_limit_lsb, min(self.pid_limit_lsb, raw))
            q_target = (pid + self.torque[i]) * _AMP_PER_LSB
            d_target = self.flux_lsb[i] * _AMP_PER_LSB
            demand = math.hypot(d_target, q_target)
            self.pid_limited_ticks += int(raw != pid)
            self.peak_pid_demand_a = max(self.peak_pid_demand_a, abs(raw) * _AMP_PER_LSB)
            self.peak_requested_current_a = max(self.peak_requested_current_a, demand)
            if demand > self._limit:
                scale = self._limit / demand
                d_target *= scale
                q_target *= scale
                self.current_limited_ticks += 1

            d, q = self.id_a[i], self.current[i]
            r = self.resistance_ohm[i]
            a = dynamic + r
            b = self._reactance_per_speed * self.rotor_v[i]
            # Compensate the present speed and current. The 1200 Hz gain
            # at 1.6 mH is bounded by the standstill midpoint deadbeat gain.
            if self._pwm_v is None:
                gain = min(r + math.tau * 1200.0 * 0.0016, 0.5 * a)
                vd = r * d - b * q + gain * (d_target - d)
                vq = r * q + b * d + k * self.rotor_v[i] + gain * (q_target - q)
            else:
                vd, vq = self._pwm_v[i]
            requested = math.hypot(vd, vq)
            self.peak_requested_v = max(self.peak_requested_v, requested)
            if requested > bus:
                scale = bus / requested
                vd *= scale
                vq *= scale
                self.voltage_limited_ticks += 1
            self.peak_applied_v = max(self.peak_applied_v, min(requested, bus))
            self.vd_v[i], self.vq_v[i] = vd, vq

            # Invert [[a,-b],[b,a]] to express the two midpoint current
            # increments as (d0,q0) - (bd,bq)*v. The mechanical solver
            # can then use a linear force drive - drag*v for each rotor.
            u, w = vd - r * d + b * q, vq - r * q - b * d
            inv = 1.0 / (a * a + b * b)
            d0, q0 = (a * u + b * w) * inv, (a * w - b * u) * inv
            bd, bq = b * k * inv, a * k * inv
            drive[i] = k * (q + q0 - self.load_bias_a[i])
            drag[i] = k * bq
            winding.append((d0, q0, bd, bq))

        solver = self.frame if self.mechanics is None else self.mechanics
        speeds = solver.step(self, h, drive, drag)
        # Thermal midpoint solve. The 2x2 conductance matrix is identical
        # for all motors. Only the heat input and node temperatures differ.
        hw, ha = h / self._rw, h / self._rc
        off = 0.5 * hw
        aw, ac = self._cw + off, self._cc + off + 0.5 * ha
        inv = 1.0 / (aw * ac - off * off)
        net_power_w = 0.0
        for i, speed in enumerate(speeds):
            self.pos[i] += h * speed
            self.rotor_v[i] = 2.0 * speed - self.rotor_v[i]
            d0, q0, bd, bq = winding[i]
            dd, dq = d0 - bd * speed, q0 - bq * speed
            dm, qm = self.id_a[i] + dd, self.current[i] + dq
            self.id_a[i] += 2.0 * dd
            self.current[i] += 2.0 * dq
            self.torque_nm[i] = self._kt * self.current[i]
            # Preserve overshoot and regenerative current above the demand limit.
            measured = math.hypot(self.id_a[i], self.current[i])
            self.overcurrent_ticks += int(measured > self._limit)
            self.peak_current_a = max(self.peak_current_a, measured)
            self.peak_id_a = max(self.peak_id_a, abs(self.id_a[i]))
            self.motor_work_j += h * k * speed * qm
            self.load_work_j -= h * k * speed * self.load_bias_a[i]
            power_w = self.vd_v[i] * dm + self.vq_v[i] * qm
            self.electrical_work_j += h * power_w
            net_power_w += power_w
            self.current_square_a2s[i] += h * (dm * dm + qm * qm)
            heat = h * self.resistance_ohm[i] * (dm * dm + qm * qm)
            self.copper_loss_by_motor_j[i] += heat
            self.copper_loss_j += heat

            case_delta = self._case_rise[i] + (self.initial_c - self.ambient_c)
            transfer = hw * (self._winding_rise[i] - self._case_rise[i])
            qw, qc = heat - transfer, transfer - ha * case_delta
            dw = (ac * qw + off * qc) * inv
            dc = (aw * qc + off * qw) * inv
            self.case_to_ambient_j[i] += ha * (case_delta + 0.5 * dc)
            self._winding_rise[i] += dw
            self._case_rise[i] += dc
            self.winding_c[i] = self.initial_c + self._winding_rise[i]
            self.case_c[i] = self.initial_c + self._case_rise[i]
            self.resistance_ohm[i] = self._resistance_at(self.winding_c[i])
            self.peak_winding_c = max(self.peak_winding_c, self.winding_c[i])
        if self.supply is not None:
            self.supply.step(h, net_power_w)
        self.substeps += 1

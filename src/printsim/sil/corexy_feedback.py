"""Causal four-rotor CoreXY feedback plant for timestamped firmware events.

One A/B pair drives each end of a shared XY load. Each end sees half of
the locked-shaft axis stiffness and damping. Rotary inertia is reflected
through the pulley once. All motion and electrical state is in SI units.
The command lists use TMC4671 position counts, mechanical rpm and torque LSB.

Assumptions include constant span stiffness, a velocity estimate equal to
rotor speed, proportional position and velocity loops and a q-axis current
regulator. Encoder position is quantized. The model omits field weakening,
frame modes, ADC noise, backlash, travel stops and switching ripple.
"""

from __future__ import annotations

import math
from operator import index

from .plant import PlantParams
from .virtual_peripherals import TMC4671_COUNTS_PER_REV, TMC4671_MA_PER_LSB

_AMP_PER_LSB = TMC4671_MA_PER_LSB * 1e-3


class CoreXYFeedback:
    """Advance held inputs to each absolute MCU clock before applying a change.

    Motor indices are A leader, A follower, B leader, B follower. Positions
    are unwrapped. A positive load_bias_a subtracts torque from that rotor.
    Limit counters count motor-substeps, up to four counts per substep.
    pid_limit_lsb caps the feedback request before the signed torque offset.
    current_limited_ticks counts post-offset demand above the physical limit.
    """

    def __init__(
        self,
        params: PlantParams,
        clock_hz: int,
        *,
        load_bias_a: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0),
        pid_limit_lsb: int | None = None,
    ):
        p = params
        self.clock_hz = index(clock_hz)
        self.clock = self.substeps = 0
        self.path_observer = None
        if p.motors_per_belt != 2:
            raise ValueError("CoreXYFeedback requires two motors per belt")
        if len(load_bias_a) != 4 or not all(math.isfinite(v) for v in load_bias_a):
            raise ValueError("Expected four finite load biases in A")
        self.load_bias_a = tuple(load_bias_a)
        self.axis_mass_kg = (p.m_x_kg, p.m_y_kg)
        self.locked_hz = (
            p.locked_rotor_x_hz if p.locked_rotor_x_hz is not None else p.f_x_hz,
            p.locked_rotor_y_hz if p.locked_rotor_y_hz is not None else p.f_y_hz,
        )
        pos_bw = p.foc_vel_bw_hz / 4.0 if p.foc_pos_bw_hz is None else p.foc_pos_bw_hz
        positive = (
            self.clock_hz,
            *self.axis_mass_kg,
            *self.locked_hz,
            p.rotation_distance_mm,
            p.pulley_radius_m,
            p.rotor_inertia_kg_m2,
            p.kt_peak_nm_per_a,
            p.r_phase_ohm,
            p.l_phase_h,
            p.v_bus_usable_v,
            p.i_peak_max_a,
            p.foc_vel_bw_hz,
            pos_bw,
            p.dt_plant_s,
            p.rail_friction_v0_m_s,
            p.encoder_counts_per_rev,
        )
        if not all(math.isfinite(v) and v > 0.0 for v in positive):
            raise ValueError("Expected positive finite motor, load and timing parameters")
        if not all(math.isfinite(v) and v >= 0.0 for v in (p.zeta_x, p.zeta_y, p.rail_friction_n)):
            raise ValueError("Damping and rail drag must be finite and non-negative")
        self._dt_max = min(40e-6, p.dt_plant_s)
        self._friction = p.rail_friction_n
        self._friction_speed = p.rail_friction_v0_m_s
        self.stiffness_n_m = tuple(
            m * (math.tau * f) ** 2 for m, f in zip(self.axis_mass_kg, self.locked_hz)
        )
        self.damping_ns_m = tuple(
            2.0 * zeta * m * math.tau * f
            for zeta, m, f in zip((p.zeta_x, p.zeta_y), self.axis_mass_kg, self.locked_hz)
        )
        self.rotor_mass_kg = p.rotor_inertia_kg_m2 / p.pulley_radius_m**2
        self._force_per_amp = p.kt_peak_nm_per_a / p.pulley_radius_m
        self._resistance = p.r_phase_ohm
        self._inductance = p.l_phase_h
        self._bus = p.v_bus_usable_v
        self._limit = min(p.i_peak_max_a, 3.5)
        max_pid = min(2750, int(self._limit / _AMP_PER_LSB))
        self.pid_limit_lsb = max_pid if pid_limit_lsb is None else index(pid_limit_lsb)
        if not 1 <= self.pid_limit_lsb <= max_pid:
            raise ValueError(f"pid_limit_lsb must be in [1, {max_pid}] for this motor")
        self._gain_v = (
            self.rotor_mass_kg * math.tau * p.foc_vel_bw_hz / (self._force_per_amp * _AMP_PER_LSB)
        )
        pitch = p.rotation_distance_mm * 1e-3
        self._gain_p = math.tau * pos_bw * pitch / TMC4671_COUNTS_PER_REV
        self._rpm_to_speed = pitch / 60.0
        self._cpr_per_m = p.encoder_counts_per_rev / pitch
        self._tmc_per_count = TMC4671_COUNTS_PER_REV / p.encoder_counts_per_rev

        self.target = [0] * 4
        self.vel = [0] * 4
        self.torque = [0] * 4
        self.pos = [0.0] * 4
        self.rotor_v = [0.0] * 4
        self.current = [0.0] * 4
        self.voltage = [0.0] * 4
        self.xy = [0.0, 0.0]
        self.xy_v = [0.0, 0.0]
        self.peak_current_a = self.peak_requested_current_a = self.peak_pid_demand_a = 0.0
        self.peak_requested_v = self.peak_applied_v = 0.0
        self.pid_limited_ticks = self.voltage_limited_ticks = self.current_limited_ticks = (
            self.overcurrent_ticks
        ) = 0
        self.motor_work_j = self.load_work_j = self.dissipated_j = 0.0
        self.electrical_work_j = self.copper_loss_j = 0.0
        self._initial_mechanical_j = self._initial_magnetic_j = 0.0

    def set_rail_friction(self, force_n: float):
        """Change the kinetic force at an interval boundary without resetting motion."""
        if not math.isfinite(force_n) or force_n < 0:
            raise ValueError("Rail drag must be finite and non-negative")
        self._friction = force_n

    def encoder(self, i: int) -> int:
        """ABN sample quantized at the encoder, then mapped into unwrapped PID counts."""
        return round(round(self.pos[i] * self._cpr_per_m) * self._tmc_per_count)

    def _raw_request(self, i: int) -> int:
        speed = self._gain_p * (self.target[i] - self.encoder(i)) + self.vel[i] * self._rpm_to_speed
        return round(self._gain_v * (speed - self.rotor_v[i]))

    def request(self, i: int) -> int:
        """Signed position/velocity cascade demand before torque feedforward."""
        return max(-self.pid_limit_lsb, min(self.pid_limit_lsb, self._raw_request(i)))

    @property
    def mechanical_energy_j(self) -> float:
        energy = 0.5 * self.rotor_mass_kg * sum(v * v for v in self.rotor_v)
        for axis, sign in ((0, 1), (1, -1)):
            energy += 0.5 * self.axis_mass_kg[axis] * self.xy_v[axis] ** 2
            for i in (0, 1):
                stretch = 0.5 * (self.pos[i] + sign * self.pos[i + 2]) - self.xy[axis]
                energy += 0.25 * self.stiffness_n_m[axis] * stretch**2
        return energy

    @property
    def magnetic_energy_j(self) -> float:
        return 0.5 * self._inductance * sum(i * i for i in self.current)

    @property
    def energy_residual_j(self) -> float:
        """Mechanical storage change minus net work, including rail and belt losses."""
        return (
            self.mechanical_energy_j
            - self._initial_mechanical_j
            - self.motor_work_j
            - self.load_work_j
            + self.dissipated_j
        )

    @property
    def electrical_energy_residual_j(self) -> float:
        return (
            self.magnetic_energy_j
            - self._initial_magnetic_j
            + self.motor_work_j
            + self.copper_loss_j
            - self.electrical_work_j
        )

    def _load_speed(self, force: float, impedance: float) -> float:
        """Solve impedance*v + friction*tanh(v/v0) = force at the midpoint."""
        f, v0 = self._friction, self._friction_speed
        if not f or not force:
            return force / impedance
        mag = abs(force)
        v = max(0.0, (mag - f) / impedance)
        # On the positive half-line the function is concave. Newton steps
        # from this lower bound monotonically approach the unique root.
        for _ in range(16):
            s = math.tanh(v / v0)
            change = (mag - impedance * v - f * s) / (impedance + f / v0 * (1.0 - s * s))
            v += change
            if abs(change) <= 1e-14:
                break
        return math.copysign(v, force)

    def _axis_step(
        self,
        axis: int,
        sign: int,
        drive: list[float],
        electrical_drag: float,
        h: float,
    ) -> tuple[float, float]:
        # At either end u=(A+sign*B)/2. The conjugate force is F_A+sign*F_B,
        # and each end has two reflected inertias. Split locked-shaft K,C
        # equally over the two ends. Solve the 3x3 midpoint system by
        # eliminating the two end velocities from the load equation.
        k, c = 0.5 * self.stiffness_n_m[axis], 0.5 * self.damping_ns_m[axis]
        rotor = 4.0 * self.rotor_mass_kg / h
        load = 2.0 * self.axis_mass_kg[axis] / h
        g = c + k * h * 0.5
        inv = 1.0 / (rotor + 2.0 * electrical_drag + g)
        x, v = self.pos, self.rotor_v
        ext0 = 0.5 * (x[0] + sign * x[2]) - self.xy[axis]
        ext1 = 0.5 * (x[1] + sign * x[3]) - self.xy[axis]
        a = inv * (rotor * 0.5 * (v[0] + sign * v[2]) + drive[0] + sign * drive[2] - k * ext0)
        b = inv * (rotor * 0.5 * (v[1] + sign * v[3]) + drive[1] + sign * drive[3] - k * ext1)
        rhs = load * self.xy_v[axis] + k * (ext0 + ext1) + g * (a + b)
        w = self._load_speed(rhs, load + 2.0 * g * (1.0 - g * inv))
        u0, u1 = a + g * inv * w, b + g * inv * w
        self.xy[axis] += h * w
        self.xy_v[axis] = 2.0 * w - self.xy_v[axis]
        drag = self._friction * math.tanh(w / self._friction_speed)
        self.dissipated_j += h * (c * ((u0 - w) ** 2 + (u1 - w) ** 2) + drag * w)
        return u0, u1

    def _step(self, h: float) -> None:
        # The q-axis RL solution holds applied voltage and mean speed over
        # the step. beta is the mean of exp(-Rt/L). Integrating current over
        # the interval couples torque and back EMF at exactly the same speed.
        r = self._resistance
        x = r * h / self._inductance
        alpha = -math.expm1(-x)
        beta = alpha / x
        one_minus_beta = (1.0 - beta) if x > 1e-4 else x * (0.5 - x / 6.0 + x * x / 24.0)
        variance = beta * (one_minus_beta - 0.5 * alpha)
        k = self._force_per_amp
        drag = k * k * one_minus_beta / r
        # Same 1200 Hz design at 1.6 mH as plant.drive_motor_pair, capped
        # at the monotone deadbeat gain for this winding and time step.
        kp = min(math.tau * 1200.0 * 0.0016, r * (1.0 / alpha - 1.0))
        drive = [0.0] * 4
        for i in range(4):
            raw = self._raw_request(i)
            pid = max(-self.pid_limit_lsb, min(self.pid_limit_lsb, raw))
            demand = (pid + self.torque[i]) * _AMP_PER_LSB
            target = max(-self._limit, min(self._limit, demand))
            self.pid_limited_ticks += int(raw != pid)
            self.current_limited_ticks += int(target != demand)
            self.peak_pid_demand_a = max(self.peak_pid_demand_a, abs(raw) * _AMP_PER_LSB)
            self.peak_requested_current_a = max(self.peak_requested_current_a, abs(demand))
            voltage = k * self.rotor_v[i] + r * target + kp * (target - self.current[i])
            applied = max(-self._bus, min(self._bus, voltage))
            self.voltage[i] = applied
            self.voltage_limited_ticks += int(applied != voltage)
            self.peak_requested_v = max(self.peak_requested_v, abs(voltage))
            self.peak_applied_v = max(self.peak_applied_v, abs(applied))
            drive[i] = k * (beta * self.current[i] + one_minus_beta * applied / r - self.load_bias_a[i])

        x0, x1 = self._axis_step(0, 1, drive, drag, h)
        y0, y1 = self._axis_step(1, -1, drive, drag, h)
        for i, speed in enumerate((x0 + y0, x1 + y1, x0 - y0, x1 - y1)):
            self.pos[i] += h * speed
            self.rotor_v[i] = 2.0 * speed - self.rotor_v[i]
            delta = (self.voltage[i] - k * speed) / r - self.current[i]
            mean = self.current[i] + one_minus_beta * delta
            # A voltage-limited inverter can be backdriven above the demand
            # limit. Preserve that measured current and flag it explicitly.
            self.current[i] += alpha * delta
            self.overcurrent_ticks += int(abs(self.current[i]) > self._limit)
            self.peak_current_a = max(self.peak_current_a, abs(self.current[i]))
            self.motor_work_j += h * k * speed * mean
            self.load_work_j -= h * k * speed * self.load_bias_a[i]
            self.electrical_work_j += h * self.voltage[i] * mean
            self.copper_loss_j += h * r * (mean * mean + variance * delta * delta)
        self.substeps += 1

    def advance(self, clock: int) -> None:
        """Integrate to the absolute event time, using only current and past inputs."""
        clock = index(clock)
        if clock < self.clock:
            raise ValueError("CoreXY clock cannot run backwards")
        if clock == self.clock:
            return
        if self.substeps == 0:
            self._initial_mechanical_j = self.mechanical_energy_j
            self._initial_magnetic_j = self.magnetic_energy_j
        dt = (clock - self.clock) / self.clock_hz
        n = max(1, math.ceil(dt / self._dt_max))
        h = dt / n
        observe = self.path_observer
        if observe is None:
            for _ in range(n):
                self._step(h)
        else:
            for j in range(1, n + 1):
                self._step(h)
                observe(self.clock + (clock - self.clock) * j / n, self.xy)
        self.clock = clock

"""Sampled two-phase drive model for disturbance and controller experiments.

No claim of register-accurate TMC4671 internals. The real Kalico firmware
owns its target words. The sampled plant closes the current loop at 25 kHz.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from operator import index

from .corexy_feedback import _AMP_PER_LSB
from .dq_feedback import DQCoreXYFeedback

PWM_HZ = 25000


@dataclass(frozen=True)
class DriveConfig:
    seed: int = 4671
    phase_deg: float = 0.6
    encoder_runout_um: float = 1.5
    adc_offset_ma: float = 1.0
    adc_noise_ma: float = 0.8
    adc_step_ma: float = 1.272
    bandwidth_hz: float = 1200.0
    velocity_tau_us: float = 160.0
    dropout_motor: int = 1
    dropout_start_ms: float = 40.0
    dropout_ms: float = 0.0

    def __post_init__(self):
        if (
            type(self.seed) is not int
            or type(self.dropout_motor) is not int
            or not 0 <= self.dropout_motor <= 3
        ):
            raise ValueError("Specify a whole-number noise seed and a motor index in [0,3]")
        for key, lo, hi in (
            ("phase_deg", -30, 30),
            ("encoder_runout_um", 0, 100),
            ("adc_offset_ma", -100, 100),
            ("adc_noise_ma", 0, 100),
            ("adc_step_ma", 0.01, 100),
            ("bandwidth_hz", 100, 3500),
            ("velocity_tau_us", 40, 2000),
            ("dropout_start_ms", 0, 12000),
            ("dropout_ms", 0, 1000),
        ):
            v = getattr(self, key)
            if not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"{key} must be finite and in [{lo}, {hi}]")


class SampledDrive(DQCoreXYFeedback):
    """Independent current PI state per motor, shared clock and supply."""

    def __init__(self, *args, drive: DriveConfig, **kwargs):
        super().__init__(*args, **kwargs)
        if self.clock_hz % PWM_HZ:
            raise ValueError("Sampled drive needs integer ticks per 25 kHz period")
        self.drive = drive
        self._pwm_ticks = self.clock_hz // PWM_HZ
        self._next_sample = 0
        # Resolve the half-open window once in MCU ticks. Comparing floats
        # in milliseconds can add a spurious sample (e.g. 0.28 + 0.08).
        self._drop_start = round(drive.dropout_start_ms * self.clock_hz / 1000)
        self._drop_end = round((drive.dropout_start_ms + drive.dropout_ms) * self.clock_hz / 1000)
        self._electrical_rad_per_m = self.pole_pairs / self._radius
        self._phase_offset = math.radians(drive.phase_deg)
        self._adc_rng = random.Random(drive.seed)
        self._adc_step = drive.adc_step_ma * 1e-3
        self._noise = math.sqrt(3.0) * drive.adc_noise_ma * 1e-3
        self._alpha = -math.expm1(-1.0e6 / (PWM_HZ * drive.velocity_tau_us))
        self._latched = [0] * 4
        self._previous = [0] * 4
        self._velocity = [0.0] * 4
        self._pi = [[0.0, 0.0] for _ in range(4)]
        self._pwm_v = [(0.0, 0.0)] * 4
        self._held_v = self._pwm_v.copy()
        self._held_pos = self.pos.copy()
        self._held_torque = self.torque.copy()
        self._held_flux = self.flux_lsb.copy()
        self.iq_observer = None
        self._adc_q = [0.0] * 4
        self._adc_d = [0.0] * 4
        self._angle_error = [0.0] * 4
        self._drive_ticks = self._lost_samples = self._antiwindup = 0
        self._peak_sensor = self._peak_adc = self._peak_phase = 0.0

    def model_info(self):
        return dict(super().model_info(), drive=dict(**asdict(self.drive), pwm_hz=PWM_HZ))

    def drive_fields(self):
        return dict(
            adc_q_a=self._adc_q.copy(),
            adc_d_a=self._adc_d.copy(),
            phase_error_deg=[math.degrees(v) for v in self._angle_error],
            estimated_mm_s=[v * 1.0e3 for v in self._velocity],
        )

    def drive_metrics(self):
        return dict(
            pwm_updates=self._drive_ticks,
            encoder_drops=self._lost_samples,
            peak_encoder_displacement_um=self._peak_sensor,
            peak_adc_error_ma=self._peak_adc,
            peak_phase_error_deg=math.degrees(self._peak_phase),
            antiwindup_ticks=self._antiwindup,
        )

    def _freeze(self, i):
        return i == self.drive.dropout_motor and self._drop_start <= self.clock < self._drop_end

    def encoder(self, i):
        if self._freeze(i):
            return self._previous[i]
        # Periodic error relative to the calibrated start, before ABN quantization.
        phase = i * math.pi / 2
        e = (
            self.drive.encoder_runout_um
            * 1.0e-6
            * (math.sin(self.pos[i] / self._radius + phase) - math.sin(phase))
        )
        return round(round((self.pos[i] + e) * self._cpr_per_m) * self._tmc_per_count)

    def _raw_request(self, i):
        return self._latched[i]

    def _convert(self, value, bias):
        v = value + bias + self._noise * (2 * self._adc_rng.random() - 1)
        measured = round(v / self._adc_step) * self._adc_step
        self._peak_adc = max(self._peak_adc, abs(measured - value) * 1000)
        return measured

    def _sample_drive(self):
        cfg = self.drive
        self._drive_ticks += 1
        omega = math.tau * cfg.bandwidth_hz
        kp = omega * self._inductance
        pitch_counts = self._cpr_per_m * self._tmc_per_count
        bus = self._bus if self.supply is None else self.supply.usable_v
        self._held_pos[:] = self.pos
        self._held_torque[:] = self.torque
        self._held_flux[:] = self.flux_lsb
        for i in range(4):
            enc = self.encoder(i)
            if self._freeze(i):
                self._lost_samples += 1
            # The first sample establishes position. No prior displacement
            # has been observed, even for a nonzero initial shaft angle.
            if self._drive_ticks > 1:
                speed = (enc - self._previous[i]) * PWM_HZ / pitch_counts
                self._velocity[i] += self._alpha * (speed - self._velocity[i])
            self._previous[i] = enc
            e = enc / pitch_counts - self.pos[i]
            self._peak_sensor = max(self._peak_sensor, abs(e) * 1.0e6)
            sign = 1 if i % 2 == 0 else -1
            angle = self._angle_error[i] = e * self._electrical_rad_per_m + sign * self._phase_offset
            self._peak_phase = max(self._peak_phase, abs(angle))
            c, s = math.cos(angle), math.sin(angle)
            raw = round(
                self._gain_v
                * (
                    self._gain_p * (self.target[i] - enc)
                    + self.vel[i] * self._rpm_to_speed
                    - self._velocity[i]
                )
            )
            self._latched[i] = raw
            iq = (max(-self.pid_limit_lsb, min(self.pid_limit_lsb, raw)) + self.torque[i]) * _AMP_PER_LSB
            id_ = self.flux_lsb[i] * _AMP_PER_LSB
            scale = self._limit / max(self._limit, math.hypot(iq, id_))
            bias = sign * cfg.adc_offset_ma * 1.0e-3
            d = self._adc_d[i] = self._convert(c * self.id_a[i] + s * self.current[i], bias)
            q = self._adc_q[i] = self._convert(c * self.current[i] - s * self.id_a[i], -bias)
            ed, eq = id_ * scale - d, iq * scale - q
            z = self._pi[i]
            b = self._reactance_per_speed * self._velocity[i]
            vd = z[0] + kp * ed - b * q
            vq = z[1] + kp * eq + b * d + self._force_per_amp * self._velocity[i]
            # Store the stator command in the basis at this sample.
            self._held_v[i] = (c * vd - s * vq, s * vd + c * vq)
            if math.hypot(vd, vq) > bus and vd * ed + vq * eq > 0:
                self._antiwindup += 1
            else:
                ki_dt = omega * self.resistance_ohm[i] / PWM_HZ
                z[0] += ki_dt * ed
                z[1] += ki_dt * eq

    def _step(self, h):
        # PWM holds a stator voltage vector. Its components in the true
        # moving d/q frame rotate back as the rotor advances. Project at
        # the substep midpoint with the same frozen speed as the winding
        # equation, even for intervals split by unrelated MCU events.
        for i, (d, q) in enumerate(self._held_v):
            delta = self.pos[i] - self._held_pos[i] + 0.5 * h * self.rotor_v[i]
            angle = delta * self._electrical_rad_per_m
            c, s = math.cos(angle), math.sin(angle)
            self._pwm_v[i] = c * d + s * q, c * q - s * d
        # DQ records demand and limits per physical integration substep.
        # A write between samples cannot change the held current demand.
        torque, flux = self.torque, self.flux_lsb
        self.torque, self.flux_lsb = self._held_torque, self._held_flux
        try:
            super()._step(h)
        finally:
            self.torque, self.flux_lsb = torque, flux

    def advance(self, clock):
        clock = index(clock)
        if clock < self.clock:
            raise ValueError("CoreXY clock cannot run backwards")
        while self.clock < clock:
            # At a tie, consume target events before opening the next interval.
            if self.clock == self._next_sample:
                self._sample_drive()
                if self.iq_observer is not None:
                    self.iq_observer(self._adc_q)
                self._next_sample += self._pwm_ticks
            super().advance(min(clock, self._next_sample))

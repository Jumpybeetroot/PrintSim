"""Deterministic one-belt feedback experiment with Kalico's host-compiled MCU.

The binary schedules the STEP/DIR edges and runs the TIM6 position equalizer.
Both rotors drive one modeled mass. Feedforward comes from actual ISR SPI
writes. Encoder, torque request and winding current are sampled at TIM6 entry
and held during that interrupt. The ISR reads torque *requests* (0x64) and
position feedback (0x6b). Winding current (0x69) is available for readback.

This short synthetic move exercises one board and a prescribed table. It does
not model a physical SPI bus, a complete printer, or a live host planner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .mcu_c_fil import (
    SimulatorBuildArtifact,
    SimulatorMCU,
    StepEdgeEvent,
    build_simulator_mcu,
)
from .plant import PlantParams
from .virtual_peripherals import TMC4671_COUNTS_PER_REV, TMC4671_MA_PER_LSB

_CS = (4, 5)
_STEPS_PER_REV = 3200
_AMP_PER_LSB = TMC4671_MA_PER_LSB * 1e-3


def _signed(word: int, bits: int) -> int:
    half = 1 << (bits - 1)
    return (word + half) % (2 * half) - half


@dataclass(frozen=True)
class BeltTick:
    """Pre-IRQ plant state, followed by the compiled controller's outputs."""

    clock: int
    cycle_count: int
    mode: int
    step_count: int
    target_counts: int
    encoder_counts: tuple[int, int]
    load_m: float
    iq_actual_lsb: tuple[int, int]
    iq_request_lsb: tuple[int, int]
    trim_counts: int
    follower_target_counts: int
    velocity_offset_rpm: tuple[int, int]
    torque_offset_lsb: tuple[int, int]
    applied: int
    underruns: int


@dataclass(frozen=True)
class BeltFeedbackRun:
    clock_hz: int
    period_ticks: int
    edges: tuple[StepEdgeEvent, ...]
    ticks: tuple[BeltTick, ...]
    # (submission tick, MCU timestamp, signed velocity rpm, signed torque LSB)
    table: tuple[tuple[int, int, int, int], ...]
    shutdown_clock: int | None
    shutdown_reason: str
    timer_stopped: bool
    command_source: str = "synthetic queue_step and host table, compiled stepper.c edges"
    controller_source: str = "compiled TIM6 ISR, SPI writes and msgproto counters"
    feedback_source: str = "modeled two-rotor shared belt, quantized encoders and q-axis current"
    geometry_source: str = "one linear belt, no XYZ or part geometry"


class _Belt:
    """Reduced Y-axis Kelvin–Voigt load with two independently driven rotors."""

    def __init__(self, frequency: int, load_bias_lsb: int):
        self.p = p = PlantParams(name="lockstep_belt")
        self.frequency = frequency
        self.clock = 0
        self.load_m = self.load_v = 0.0
        self.x = [0.0, 0.0]
        self.v = [0.0, 0.0]
        self.current = [0.0, 0.0]
        self.target = [0, 0]
        self.vel = [0, 0]
        self.torque = [0, 0]
        self.leader_enabled = True
        self.load_bias_a = load_bias_lsb * _AMP_PER_LSB
        self.pitch_m = p.rotation_distance_mm * 1e-3
        self.mass = p.rotor_inertia_kg_m2 / p.pulley_radius_m**2
        self.n_per_a = p.kt_peak_nm_per_a / p.pulley_radius_m
        self.gain_v = self.mass * math.tau * p.foc_vel_bw_hz / self.n_per_a
        self.gain_p = math.tau * (p.foc_pos_bw_hz or p.foc_vel_bw_hz / 4.0)
        self.gain_i = math.tau * 1200 * p.l_phase_h
        omega = math.tau * p.f_y_hz
        self.k = 0.5 * p.m_y_kg * omega**2
        self.c = p.m_y_kg * p.zeta_y * omega

    def encoder(self, i: int) -> int:
        cpr = self.p.encoder_counts_per_rev
        count = round(self.x[i] / self.pitch_m * cpr)
        return round(count * TMC4671_COUNTS_PER_REV / cpr)

    def request(self, i: int) -> int:
        if i == 0 and not self.leader_enabled:
            return 0
        err = (self.target[i] - self.encoder(i)) * self.pitch_m / TMC4671_COUNTS_PER_REV
        demand = self.gain_p * err + self.vel[i] * self.pitch_m / 60.0
        return max(-1800, min(1800, round(self.gain_v * (demand - self.v[i]) / _AMP_PER_LSB)))

    def advance(self, clock: int) -> None:
        if clock < self.clock:
            raise RuntimeError("Non-monotonic MCU event")
        p = self.p
        dt = (clock - self.clock) / self.frequency
        self.clock = clock
        if dt == 0.0:
            return
        n = math.ceil(dt / p.dt_plant_s)
        h = dt / n
        alpha = -math.expm1(-p.r_phase_ohm * h / p.l_phase_h)
        for _ in range(n):
            force = -p.rail_friction_n * math.tanh(self.load_v / p.rail_friction_v0_m_s)
            for i in (0, 1):
                span = self.k * (self.x[i] - self.load_m) + self.c * (self.v[i] - self.load_v)
                force += span
                demand = (self.request(i) + self.torque[i]) * _AMP_PER_LSB
                # RL winding under a proportional current regulator and back EMF.
                emf = self.n_per_a * self.v[i]
                voltage = emf + p.r_phase_ohm * demand + self.gain_i * (demand - self.current[i])
                voltage = max(-p.v_bus_usable_v, min(p.v_bus_usable_v, voltage))
                actual = self.current[i] + alpha * ((voltage - emf) / p.r_phase_ohm - self.current[i])
                self.current[i] = max(-p.i_peak_max_a, min(p.i_peak_max_a, actual))
                drive = (self.current[i] - (self.load_bias_a if i == 0 else 0.0)) * self.n_per_a
                self.v[i] += h * (drive - span) / self.mass
                self.x[i] += h * self.v[i]
            self.load_v += h * force / p.m_y_kg
            self.load_m += h * self.load_v

    def consume_write(self, clock: int, pin: int, frame: bytes) -> None:
        if len(frame) != 5 or not frame[0] & 0x80:
            return
        self.advance(clock)
        i = _CS.index(pin)
        word = int.from_bytes(frame[1:], "big")
        if frame[0] == 0xE8:
            self.target[i] = _signed(word, 32)
        elif frame[0] == 0xE7:
            self.vel[i] = _signed(word, 32)
        elif frame[0] == 0xE5:
            self.torque[i] = _signed(word >> 16, 16)


def run_lockstep_belt_fil(
    artifact: SimulatorBuildArtifact | None = None,
    *,
    direction: int = 1,
    velocity_rpm: int = 120,
    torque_lsb: int = 745,
    load_bias_lsb: int = 0,
    encoder_fault_counts: int = 0,
) -> BeltFeedbackRun:
    """Replay 64 emitted edges, an underrun and a mode closure at 2 kHz.

    The optional bias is an opposing load torque on the leader expressed in
    equivalent current LSB. The optional fault shifts the follower's returned
    encoder on tick 14. All timing uses the virtual MCU clock.
    """
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    if not 0 <= torque_lsb <= 900 or not 0 <= velocity_rpm <= 2000:
        raise ValueError("Requested offsets exceed the experiment limits")
    if abs(load_bias_lsb) > 900 or abs(encoder_fault_counts) > 32768:
        raise ValueError("Invalid load bias or encoder fault")
    art = artifact or build_simulator_mcu(enable_tim6_emu=True)
    if not art.enable_tim6_emu or art.clock_freq_hz % 16000:
        raise ValueError("Requires TIM6 emulation and an integer 62.5 us half-step")
    period = art.clock_freq_hz // 2000
    belt = _Belt(art.clock_freq_hz, load_bias_lsb)
    samples = []
    table = []
    edges = []
    shutdown_clock = None
    with SimulatorMCU(art, clock_mode="lockstep", name="belt") as mcu:
        mcu.configure_and_finalize(
            [
                "config_spi oid=0 pin=PA4 cs_active_high=0",
                "spi_set_bus oid=0 spi_bus=spi2 mode=3 rate=8000000",
                "config_spi oid=1 pin=PA5 cs_active_high=0",
                "spi_set_bus oid=1 spi_bus=spi2 mode=3 rate=8000000",
                "config_tmc4671_sync oid=2 leader_spi_oid=0 follower_spi_oid=1 "
                "traj_decim=1 sync_mode=1 eq_gain_q16=512 eq_deadband=0 max_trim=4000 slosh_gain_q8=0",
                "config_stepper oid=3 step_pin=PA0 dir_pin=PA1 invert_step=-1 step_pulse_ticks=0",
            ],
            oid_count=8,
        )
        mcu.send_command(
            "tmc4671_sync_config_ff oid=2 vel_gain_q16=0 accel_gain_q16=0 "
            "accel_lpf_alpha_q16=0 max_vel=2000 max_torque_lsb=900"
        )
        mcu.send_command(
            "tmc4671_sync_config_ff_table oid=2 enable=1 max_gap_ticks=4 polarity=1 guard_ticks=4 min_delta=1"
        )
        mcu.send_command(f"tmc4671_sync_start oid=2 clock=0 rest_ticks={period} pos_offset=0")
        mcu.step_ticks(0)
        if not mcu.stats().tim6_enabled:
            raise RuntimeError("TIM6 did not start")
        mcu.send_command(f"set_next_step_dir oid=3 dir={int(direction > 0)}")
        mcu.send_command("reset_step_clock oid=3 clock=0")
        mcu.send_command(f"queue_step oid=3 interval={period // 8} count=1 add=0")
        mcu.send_command(f"queue_step oid=3 interval={period // 4} count=63 add=0")
        gpio = []
        for tick in range(1, 19):
            clock = tick * period
            if tick in (3, 13):
                for end in (tick, tick + (2 if tick == 3 else 4)):
                    stamp = end * period + period // 2
                    v, iq = direction * velocity_rpm, direction * torque_lsb
                    table.append((tick, stamp, v, iq))
                    mcu.send_command(f"tmc4671_sync_queue_ff oid=2 motor=0 clock={stamp} vel={v} torque={iq}")

            # Edges are deliberately half a STEP interval away from any IRQ.
            # First drain all past GPIO, then publish feedback for this IRQ.
            before = mcu.advance_to(clock - 1)
            if before.tim6_irqs or before.shutdown_hit or before.clock != clock - 1:
                raise RuntimeError("Could not isolate the TIM6 sampling boundary")
            gpio.extend(e for e in mcu.drain_events() if e.pin in (0, 1) and e.kind.startswith("gpio_"))
            emitted = mcu.extract_step_events(gpio, step_pin=0, dir_pin=1)
            for edge in emitted[len(edges) :]:
                belt.advance(edge.clock)
                belt.target[0] = round(edge.cumulative_steps * TMC4671_COUNTS_PER_REV / _STEPS_PER_REV)
            edges = emitted
            belt.advance(clock)
            load_m = belt.load_m
            mode = 0 if tick == 15 else 3
            belt.leader_enabled = mode == 3
            mcu.set_tmc_reg(4, 0x63, mode)
            mcu.set_tmc_reg(4, 0x68, belt.target[0])
            enc = (belt.encoder(0), belt.encoder(1) + (encoder_fault_counts if tick == 14 else 0))
            req = (belt.request(0), belt.request(1))
            for i, cs in enumerate(_CS):
                mcu.set_tmc_reg(cs, 0x6B, enc[i])
                mcu.set_tmc_reg(cs, 0x64, req[i] << 16)
                mcu.set_tmc_reg(cs, 0x69, round(belt.current[i] / _AMP_PER_LSB) << 16)

            after = mcu.advance_to(clock)
            if after.shutdown_hit or mcu.is_shutdown:
                mcu.recv_messages(expected_name="shutdown")
                shutdown_clock = clock
                break
            events = mcu.drain_events()
            if [e.clock for e in events if e.kind == "tim6"] != [clock]:
                raise RuntimeError("Missing or shifted TIM6 interrupt")
            for ev in events:
                if ev.kind == "spi":
                    belt.consume_write(ev.clock, ev.pin, bytes.fromhex(ev.data_hex))
                elif ev.kind == "gpio_toggle" and ev.pin == 0:
                    raise RuntimeError("Unexpected simultaneous STEP and TIM6")
            status = mcu.query("tmc4671_sync_status oid=2", "tmc4671_sync_status_response")
            ff = mcu.query(
                "tmc4671_sync_ff_table_status oid=2 motor=0", "tmc4671_sync_ff_table_status_response"
            )
            observed = tuple(
                _signed(status[f"last_{name}_value"] >> 16, 16) for name in ("leader", "follower")
            )
            if observed != req:
                raise RuntimeError("Controller did not consume the returned torque requests")
            samples.append(
                BeltTick(
                    clock,
                    status["cycle_count"],
                    mode,
                    edges[-1].cumulative_steps,
                    belt.target[0],
                    enc,
                    load_m,
                    tuple(_signed(mcu.get_tmc_reg(cs, 0x69) >> 16, 16) for cs in _CS),
                    observed,
                    status["trim_counts"],
                    belt.target[1],
                    tuple(belt.vel),
                    tuple(belt.torque),
                    ff["applied"],
                    ff["underruns"],
                )
            )
        reason = mcu.shutdown_reason
        stopped = not mcu.stats().tim6_enabled
    return BeltFeedbackRun(
        art.clock_freq_hz,
        period,
        tuple(edges),
        tuple(samples),
        tuple(table),
        shutdown_clock,
        reason,
        stopped,
    )

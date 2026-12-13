"""Drive a real host-compiled Kalico stepper and position equalizer per belt."""

from __future__ import annotations

import hashlib
import struct

from .firmware_inputs import LabInputs
from .firmware_transport import PacketTransport, TransportConfig
from .mcu_c_fil import SimulatorMCU
from .virtual_peripherals import TMC4671_COUNTS_PER_REV, TMC4671_MA_PER_LSB


def _signed(value, width):
    high = 1 << (width - 1)
    return ((value + high) % (2 * high)) - high


class BeltBoard:
    """One isolated serial connection, local OIDs, virtual clock and SPI bus."""

    def __init__(
        self,
        mcu: SimulatorMCU,
        inputs: LabInputs,
        axis: int,
        *,
        feedforward: bool,
        gap: tuple[int, int] | None,
        transport: TransportConfig | None = None,
    ):
        self.mcu = mcu
        self.axis = axis
        self.name = "AB"[axis]
        self.period = inputs.period
        self.packets = (inputs.motion.a, inputs.motion.b)[axis]
        self.clocks = inputs.motion.edge_clocks[axis]
        self.counts = inputs.motion.edge_counts[axis]
        self.steps_per_rev = inputs.motion.steps_per_rev
        self.table = inputs.tables[axis] if feedforward else []
        self.speed_policy = None
        followers = getattr(inputs, "follower_tables", None)
        self.follower = followers[axis] if feedforward and followers is not None else None
        self.follower_status = None
        if self.follower is not None and (
            len(self.follower) != len(self.table)
            or any(a[0] != b[0] for a, b in zip(self.table, self.follower))
        ):
            raise ValueError("Dual feedforward requires aligned leader and follower timestamps")
        self.gap = gap
        self.transport = PacketTransport(mcu, axis, transport) if transport is not None else None
        self.packet = self.knot = self.dropped = self.edges = self.count = 0
        self.last_direction = None
        self.positive = False
        self.trim = self.max_delay = self.late_edges = 0
        self.edge_hash = hashlib.sha256()
        self.write_hash = hashlib.sha256()
        self.applied = self.rejected = self.underruns = self.fault = 0
        self.cycle = self.frozen = self.writes = 0
        self.table_status_cycle = None
        self.closed = False
        cfg = inputs.setup
        self.policy = cfg.get("ff_table_policy")
        self.polarity = 0
        self.first_offset_ms = None
        table_settings = self.policy or dict(max_gap_ticks=4, polarity=1, guard_ticks=4, min_delta=1)
        eq = " ".join(f"{key}={cfg[key]}" for key in ("eq_gain_q16", "eq_deadband", "max_trim"))
        guards = " ".join(f"{key}={cfg[key]}" for key in ("lpf_alpha_q16", "freeze_vel", "freeze_accel"))
        mcu.configure_and_finalize(
            [
                "config_spi oid=0 pin=PA4 cs_active_high=0",
                "spi_set_bus oid=0 spi_bus=spi2 mode=3 rate=8000000",
                "config_spi oid=1 pin=PA5 cs_active_high=0",
                "spi_set_bus oid=1 spi_bus=spi2 mode=3 rate=8000000",
                "config_tmc4671_sync oid=2 leader_spi_oid=0 follower_spi_oid=1 "
                f"traj_decim=1 sync_mode=1 {eq} slosh_gain_q8=0",
                "config_stepper oid=3 step_pin=PA0 dir_pin=PA1 invert_step=-1 step_pulse_ticks=0",
            ],
            oid_count=8,
        )
        for pin in (4, 5):
            mcu.set_tmc_reg(pin, 0x63, 3)
            mcu.set_tmc_reg(pin, 0x5E, cfg["pid_limit_lsb"])
        mcu.send_command(f"tmc4671_sync_config_eq oid=2 {eq} {guards} zoh_lead=1")
        mcu.send_command(
            "tmc4671_sync_config_ff oid=2 vel_gain_q16=0 accel_gain_q16=0 "
            f"accel_lpf_alpha_q16=0 max_vel=2000 max_torque_lsb={cfg['max_torque_lsb']}"
        )
        mcu.send_command(
            f"tmc4671_sync_config_ff_table oid=2 enable={int(feedforward)} "
            + " ".join(
                f"{k}={table_settings[k]}"
                for k in ("max_gap_ticks", "polarity", "guard_ticks", "min_delta")
            )
        )
        self.flux_limit = cfg.get("fw_max_flux_lsb", 0) if feedforward else 0
        if self.flux_limit:
            mcu.send_command(
                f"tmc4671_sync_config_fw oid=2 vel_knee={cfg['fw_vel_knee']} "
                f"slope_q16={cfg['fw_slope_q16']} max_flux_lsb={self.flux_limit}"
            )
        mcu.send_command(f"reset_step_clock oid=3 clock={inputs.motion.reset_clocks[axis]}")
        mcu.send_command(f"tmc4671_sync_start oid=2 clock=0 rest_ticks={self.period} pos_offset=0")
        mcu.step_ticks(0)
        stats = mcu.stats()
        if (
            not stats.tim6_enabled
            or stats.clock
            or stats.tim6_period_us * mcu.clock_freq_hz != self.period * 10**6
        ):
            raise RuntimeError(f"{self.name} failed to start with requested TIM6 period at clock zero")
        mcu.drain_events()

    @property
    def delivery_us(self):
        return self.transport.delivery_us if self.transport else 0.0

    @property
    def pending_packets(self):
        return self.transport.pending_packets if self.transport else 0

    def _submit(self, deadline, commands, *, step):
        if self.transport:
            self.transport.submit(self.cycle * self.period, deadline, commands, step=step)
        else:
            for command in commands:
                self.mcu.send_command(command)

    def before_sample(self, clock):
        """Bound queue lookahead, including across pauses in the source stream."""
        # Host batches become available at the preceding sync boundary.
        horizon = clock + 2 * self.period
        if self.transport:
            horizon = self.cycle * self.period + self.transport.step_lead_ticks
        while self.packet < len(self.packets):
            move = self.packets[self.packet]
            if move.first_clock > horizon:
                break
            commands = (move.command,)
            if move.positive != self.last_direction:
                commands = (f"set_next_step_dir oid=3 dir={int(move.positive)}", move.command)
                self.last_direction = move.positive
            self._submit(move.first_clock, commands, step=True)
            self.packet += 1
        # Firmware discards preloaded entries while qualifying position
        # mode. Wait for both samples before filling either host table.
        while self.cycle >= 2 and self.knot < len(self.table):
            stamp, vel, torque = self.table[self.knot]
            if stamp > clock + 10 * self.period:
                break
            self.knot += 1
            if self.gap and self.gap[0] <= stamp < self.gap[1]:
                self.dropped += 1
                continue
            if self.speed_policy is not None:
                vel = self.speed_policy(self.axis, self.knot - 1, stamp, vel)
            command = f"tmc4671_sync_queue_ff oid=2 motor=0 clock={stamp} vel={vel} torque={torque}"
            self._submit(stamp, (command,), step=False)
            if self.follower is not None:
                _, fv, ft = self.follower[self.knot - 1]
                command = f"tmc4671_sync_queue_ff oid=2 motor=1 clock={stamp} vel={fv} torque={ft}"
                self._submit(stamp, (command,), step=False)
        if self.transport:
            self.transport.deliver_before(clock)
        step = self.mcu.advance_to(clock - 1)
        if step.clock != clock - 1 or step.tim6_irqs or step.shutdown_hit or self.mcu.is_shutdown:
            raise RuntimeError(
                f"{self.name} missed pre-IRQ boundary at {clock}: {self.mcu.shutdown_reason or step}"
            )
        return self.mcu.drain_events()

    def publish(self, plant, encoder, requests):
        """Latch both rotor states before permitting either board's TIM6 to run."""
        i = 2 * self.axis
        self.mcu.set_tmc_reg(4, 0x68, plant.target[i])
        for motor, cs in ((i, 4), (i + 1, 5)):
            self.mcu.set_tmc_reg(cs, 0x6B, encoder[motor])
            self.mcu.set_tmc_reg(cs, 0x64, requests[motor] << 16)
            iq = round(getattr(plant, "_adc_q", plant.current)[motor] * 1000 / TMC4671_MA_PER_LSB)
            flux = (
                round(getattr(plant, "_adc_d", plant.id_a)[motor] * 1000 / TMC4671_MA_PER_LSB)
                if hasattr(plant, "id_a")
                else 0
            )
            self.mcu.set_tmc_reg(cs, 0x69, (iq << 16) | (flux & 0xFFFF))

    def interrupt(self, clock, requests):
        step = self.mcu.advance_to(clock)
        if step.shutdown_hit or self.mcu.is_shutdown:
            self.mcu.recv_messages(expected_name="shutdown")
            if not self.mcu.is_shutdown or self.mcu.stats().tim6_enabled:
                raise RuntimeError(f"{self.name} shutdown did not stop TIM6")
            self.closed = True
            return []
        events = self.mcu.drain_events()
        if [e.clock for e in events if e.kind == "tim6"] != [clock]:
            raise RuntimeError(f"{self.name} missing or shifted TIM6 at {clock}")
        status = self.mcu.query("tmc4671_sync_status oid=2", "tmc4671_sync_status_response")
        self.cycle = status["cycle_count"]
        if self.cycle != clock // self.period or status["overrun_count"] or status["paused_count"]:
            raise RuntimeError(f"{self.name} skipped controller update at {clock}")
        observed = [_signed(status[f"last_{name}_value"] >> 16, 16) for name in ("leader", "follower")]
        if observed != requests[2 * self.axis : 2 * self.axis + 2]:
            raise RuntimeError(f"{self.name} did not read the supplied torque feedback")
        self.trim = status["trim_counts"]
        self.frozen = status["eq_frozen_count"]
        return events

    def apply(self, plant, event):
        """Only real stepper.c GPIO and decoded ISR transactions can drive targets."""
        i = 2 * self.axis
        if event.kind.startswith("gpio_") and event.pin == 1:
            self.positive = bool(event.value)
        elif event.kind == "gpio_toggle" and event.pin == 0:
            self.count += 1 if self.positive else -1
            if self.edges >= len(self.counts) or self.count != self.counts[self.edges]:
                raise RuntimeError(f"{self.name} unexpected STEP direction at {event.clock}")
            delay = event.clock - int(self.clocks[self.edges])
            if delay < 0 or delay >= self.period:
                raise RuntimeError(f"{self.name} STEP timing mismatch at {event.clock} ({delay} ticks)")
            self.late_edges += int(delay > 0)
            self.max_delay = max(self.max_delay, delay)
            self.edges += 1
            self.edge_hash.update(struct.pack("<Qi", event.clock, self.count))
            plant.advance(event.clock)
            plant.target[i] = round(self.count * TMC4671_COUNTS_PER_REV / self.steps_per_rev)
        elif event.kind == "spi":
            frame = bytes.fromhex(event.data_hex)
            if len(frame) != 5 or not frame[0] & 0x80:
                return
            if event.pin not in (4, 5):
                raise RuntimeError(f"{self.name} unexpected SPI device {event.pin}")
            plant.advance(event.clock)
            self.writes += 1
            self.write_hash.update(struct.pack("<QB", event.clock, event.pin) + frame)
            idx = i + event.pin - 4
            word = int.from_bytes(frame[1:], "big", signed=True)
            if frame[0] == 0xE8 and idx == i + 1:
                plant.target[idx] = word
            elif frame[0] == 0xE7:
                plant.vel[idx] = word
            elif frame[0] == 0xE5:
                flux = _signed(word, 16)
                if not -self.flux_limit <= flux <= 0:
                    raise RuntimeError(f"{self.name} invalid field weakening offset {flux}")
                if hasattr(plant, "flux_lsb"):
                    plant.flux_lsb[idx] = flux
                elif flux:
                    raise RuntimeError("A d-axis target requires the advanced motor model")
                plant.torque[idx] = word >> 16
            else:
                raise RuntimeError(f"{self.name} unsupported drive write {frame.hex()}")

    def snapshot_table(self):
        # Status commands are unavailable after shutdown. Mark the cutoff
        # explicitly when the harness has taken a pre-fault snapshot.
        ff = self.mcu.query(
            "tmc4671_sync_ff_table_status oid=2 motor=0", "tmc4671_sync_ff_table_status_response"
        )
        for key in ("applied", "underruns", "rejected", "fault"):
            setattr(self, key, ff[key])
        if self.follower is not None:
            second = self.mcu.query(
                "tmc4671_sync_ff_table_status oid=2 motor=1", "tmc4671_sync_ff_table_status_response"
            )
            self.follower_status = {
                k: second[k] for k in ("applied", "underruns", "rejected", "fault", "polarity")
            }
        self.polarity = ff["polarity"]
        self.table_status_cycle = self.cycle

    def stop(self):
        if self.closed:
            return
        self.snapshot_table()
        self.mcu.send_command("tmc4671_sync_stop oid=2")
        self.mcu.step_ticks(0)
        if self.mcu.stats().tim6_enabled or any(
            self.mcu.get_tmc_reg(pin, reg) for pin in (4, 5) for reg in (0x65, 0x67)
        ):
            raise RuntimeError(f"{self.name} retained a running timer or live offsets after stop")
        self.closed = True

    def summary(self):
        result = dict(
            edges=self.edges,
            expected_edges=len(self.clocks),
            final_steps=self.count,
            late_edges=self.late_edges,
            max_step_delay_ticks=self.max_delay,
            step_sha256=self.edge_hash.hexdigest(),
            spi_writes=self.writes,
            spi_sha256=self.write_hash.hexdigest(),
            sampled_cycles=self.cycle,
            frozen=self.frozen,
            table_status_cycle=self.table_status_cycle,
            sent=self.knot - self.dropped,
            dropped=self.dropped,
            applied=self.applied,
            underruns=self.underruns,
            rejected=self.rejected,
            fault=self.fault,
            shutdown=self.mcu.shutdown_reason,
            timer_stopped=self.closed,
        )
        if self.follower_status is not None:
            result["follower_table"] = dict(
                self.follower_status, sent=self.knot - self.dropped, dropped=self.dropped
            )
        if self.policy:
            result["polarity"] = self.polarity
            result["first_offset_ms"] = self.first_offset_ms
        if self.transport:
            result["transport"] = self.transport.summary()
        return result

"""Deterministic, opt-in transport for paired Kalico firmware replay.

Only streamed STEP and FF traffic uses this link. Configuration and diagnostic
queries are harness operations. The model schedules bounded host waits and
serialized packets. It omits USB controller internals and retransmissions.
"""

from __future__ import annotations

import hashlib
import math
import random
import struct
from collections import deque
from dataclasses import dataclass

from .mcu_c_fil import SimulatorMCU


@dataclass(frozen=True)
class TransportConfig:
    """Host waits latency ± uniform jitter (floored at zero) before scheduling.

    A shared blackout of stall_us starts at stall_start_us and repeats after
    each further 100 ms of service. STEP lookahead starts at clock zero and
    cannot exceed the lead actually available in the captured job.
    """

    seed: int = 4671
    latency_us: float = 250.0
    jitter_us: float = 125.0
    stall_us: float = 0.0
    stall_start_us: float = 40_000.0
    step_lead_us: float = 20_000.0

    def __post_init__(self):
        if type(self.seed) is not int:
            raise ValueError("Transport seed must be an integer")
        for key in ("latency_us", "jitter_us", "stall_us", "stall_start_us", "step_lead_us"):
            value = getattr(self, key)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Transport {key} must be finite and nonnegative")
        if not self.step_lead_us:
            raise ValueError("Transport step_lead_us must be positive")


class TransportDeadlineError(RuntimeError):
    """The next STEP command would be stale before it reached the firmware."""


@dataclass(frozen=True)
class _Packet:
    submitted: int
    arrival: int
    deadline: int
    step: bool
    commands: tuple[str, ...]
    size: int


class PacketTransport:
    """One ordered endpoint on a shared, fixed-slot virtual bus.

    Split each 125 µs host scheduling quantum equally between boards A and B.
    Each slot carries one ≤64 byte payload at 12 Mbit/s plus an allowance of
    13 bytes for transaction overhead. Unused slots stay idle. Reserving the
    two halves independently makes delivery invariant to board polling order.
    """

    def __init__(self, mcu: SimulatorMCU, axis: int, config: TransportConfig):
        self.config = config
        self.mcu = mcu
        self.hz = mcu.clock_freq_hz
        self._rng = random.Random(f"firmware-lab:{config.seed}:{axis}")
        self._frame = round(self.hz / 8000)
        self._phase = axis * (self._frame // 2)
        self._stall = self._ticks(config.stall_us)
        self._stall_start = self._ticks(config.stall_start_us)
        self.step_lead_ticks = self._ticks(config.step_lead_us)
        self._queue: deque[_Packet] = deque()
        self._digest = hashlib.sha256()
        self._free = self._total = self._peak = self._last = 0
        self._size = self._max_pending = self._stall_hits = 0
        self.step_arrivals = self.ff_arrivals = self.late_ff = self.missed_steps = 0

    def _ticks(self, us):
        return round(us * self.hz / 1_000_000)

    def _slot(self, ready):
        return self._phase + (ready - self._phase + self._frame - 1) // self._frame * self._frame

    @property
    def pending_packets(self):
        return len(self._queue)

    @property
    def delivery_us(self):
        """Last actual delivery latency, held between arrivals."""
        return self._last * 1_000_000 / self.hz

    def submit(self, now: int, deadline: int, commands: tuple[str, ...], *, step: bool):
        # Use real msgproto sizes, including framing and CRC. A direction
        # change shares the slot with its STEP. Reserve no sequence numbers
        # here as diagnostics may still be sent before this packet arrives.
        size = sum(len(self.mcu.encode_command_frame(cmd, seq=0)[1]) for cmd in commands)
        duration = math.ceil((size + 13) * 8 * self.hz / 12_000_000)
        if size > 64 or duration > self._frame // 2:
            raise ValueError(f"Packet of {size} bytes exceeds transport slot capacity")
        cfg = self.config
        jitter = self._rng.uniform(-cfg.jitter_us, cfg.jitter_us)
        ready = now + self._ticks(max(0.0, cfg.latency_us + jitter))
        start = self._slot(max(ready, self._free))
        if self._stall and start >= self._stall_start:
            offset = (start - self._stall_start) % (self._stall + self.hz // 10)
            if offset < self._stall:
                self._stall_hits += 1
                start = self._slot(start + self._stall - offset)
        self._free = start + duration
        if step and self._free >= deadline:
            self.missed_steps += 1
            raise TransportDeadlineError(
                f"Board {self.mcu.name} missed STEP deadline at tick {deadline}. "
                f"Earliest arrival tick {self._free} after submission at {now}"
            )
        self._queue.append(_Packet(now, self._free, deadline, step, commands, size))
        self._max_pending = max(self._max_pending, len(self._queue))

    def deliver_before(self, clock: int):
        """Deliver only before this TIM6 boundary. Firmware owns late FF handling."""
        while self._queue and self._queue[0].arrival < clock:
            packet = self._queue[0]
            result = self.mcu.advance_to(packet.arrival)
            # A busy ISR can defer a delivery until the C core is available.
            now = result.clock
            if (
                now < packet.arrival
                or now >= clock
                or result.tim6_irqs
                or result.shutdown_hit
                or self.mcu.is_shutdown
            ):
                raise RuntimeError(f"Board {self.mcu.name} transport lost clock lock at {clock}: {result}")
            if packet.step and now >= packet.deadline:
                self.missed_steps += 1
                raise TransportDeadlineError(
                    f"Board {self.mcu.name} missed STEP deadline at tick {packet.deadline}. "
                    f"Firmware busy through tick {now}"
                )
            for command in packet.commands:
                self.mcu.send_command(command)
            self._queue.popleft()
            self._last = now - packet.submitted
            self._total += self._last
            self._peak = max(self._peak, self._last)
            self._size += packet.size
            self._digest.update(
                struct.pack("<QQQ?B", packet.submitted, now, packet.deadline, packet.step, packet.size)
            )
            if packet.step:
                self.step_arrivals += 1
            else:
                self.ff_arrivals += 1
                # Compare to the knot's timestamp. Actual interpolation
                # coverage and underruns are reported by the firmware.
                self.late_ff += int(now >= packet.deadline)

    def summary(self):
        arrivals = self.step_arrivals + self.ff_arrivals
        return dict(
            arrivals=arrivals,
            step_arrivals=self.step_arrivals,
            ff_arrivals=self.ff_arrivals,
            late_ff=self.late_ff,
            missed_steps=self.missed_steps,
            bytes_delivered=self._size,
            stall_hits=self._stall_hits,
            pending_packets=self.pending_packets,
            max_pending_packets=self._max_pending,
            mean_latency_us=self._total * 1_000_000 / (self.hz * max(1, arrivals)),
            max_latency_us=self._peak * 1_000_000 / self.hz,
            arrival_sha256=self._digest.hexdigest(),
        )

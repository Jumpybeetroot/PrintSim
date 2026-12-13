"""Live bidirectional Virtual MCU engine speaking real Kalico/Klipper ``msgproto``.

Boots an unmodified Kalico/Klipper ``klippy.py`` host process over a real POSIX
PTY (or ``socket.socketpair()`` for deterministic lockstep testing) against
PrintSim's closed-loop :class:`~printsim.sil.virtual_peripherals.VirtualPrinterPlant`:

- Pure-Python Klipper binary framing, CRC-16-CCITT, VLQ varint codec, multi-command
  block unpacking, sequence-number ACK/NAK handshake, and zlib-compressed
  ``identify`` dictionary streaming.
- Full MCU command coverage: ``identify``, ``get_clock``, ``get_uptime``,
  ``get_config``, ``allocate_oids``, ``finalize_config``, ``emergency_stop``,
  ``clear_shutdown``, ``reset``, ``config_stepper``, ``queue_step``,
  ``queue_step_hp``, ``set_next_step_dir``, ``reset_step_clock``,
  ``stepper_get_position``, ``stepper_stop_on_trigger``,
  ``stepper_zero_awd_position``, ``config_digital_out``, ``update_digital_out``,
  ``queue_digital_out``, ``set_digital_out_pwm_cycle``, ``config_pwm_out``,
  ``queue_pwm_out``, ``config_endstop``, ``endstop_home``,
  ``endstop_query_state``, ``config_trsync``, ``trsync_start``,
  ``trsync_set_timeout``, ``trsync_trigger``, ``config_analog_in``,
  ``query_analog_in``, ``config_spi``, ``config_spi_without_cs``,
  ``spi_set_bus``, ``spi_set_sw_bus``, ``spi_transfer``, ``spi_send``,
  ``config_adxl345``, ``query_adxl345``, ``query_adxl345_status``,
  ``config_lis2dw``, ``query_lis2dw``, ``query_lis2dw_status``,
  ``config_tmcuart``, ``tmcuart_send``, ``config_hx71x``,
  ``hx71x_attach_load_cell_probe``, ``query_hx71x``, ``query_hx71x_status``,
  ``config_sos_filter``, ``sos_filter_set_section``, ``sos_filter_set_state``,
  ``sos_filter_set_active``, ``config_load_cell_probe``,
  ``load_cell_probe_set_range``, ``load_cell_probe_home``,
  ``load_cell_probe_query_state``, ``config_buttons``/``buttons_*``, and
  ``config_tmc4671_sync`` / ``tmc4671_sync_*``.
- Supports both **wall-clock scaled real-time** (``time_scale`` up to 4x at
  480 MHz for accelerated live ``klippy.py`` runs) and **deterministic lockstep**
  virtual time (``clock_mode="lockstep"`` via ``step(dt_s)`` / ``feed_bytes``).
- Includes :class:`KlippyApiClient` and :class:`LiveKlippySession` for driving
  live ``klippy.py`` over its Unix API socket (``-a``) just like Moonraker /
  Mainsail.

Kept strictly outside ``wasm_dispatch.py``.
"""

from __future__ import annotations

import collections
import configparser
import contextlib
import dataclasses
import errno
import json
import math
import os
import pathlib
import pty
import re
import select
import socket
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import tty
import uuid
import zlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from printsim.sil.klippy_batch import (
    _ensure_kalico_c_helper_compiled,
    _resolve_kalico_python,
    build_stm32h723_mcu_dict,
    is_klippy_batch_available,
)
from printsim.sil.virtual_peripherals import (
    ADXL345_BYTES_PER_SAMPLE,
    ADXL345_SAMPLES_PER_BLOCK,
    LIS2DW_BYTES_PER_SAMPLE,
    LIS2DW_SAMPLES_PER_BLOCK,
    BedSurfaceModel,
    HeaterThermalChannel,
    StepperChannelConfig,
    VirtualADXL345,
    VirtualEndstopConfig,
    VirtualLIS2DW,
    VirtualLoadCell,
    VirtualPrinterPlant,
    VirtualThermistor,
    VirtualTMC2209,
    VirtualTMC4671,
    VirtualTMC5160,
)
from printsim.sil.wire_to_plant import (
    _canonical_pin_name,
    _expand_step_packet_ticks,
    _parse_pin_spec,
)

# ---------------------------------------------------------------------------
# Klipper Framing & VLQ Codec (matching klippy/msgproto.py & src/command.c)
# ---------------------------------------------------------------------------

MESSAGE_MIN = 5
MESSAGE_MAX = 64
MESSAGE_HEADER_SIZE = 2
MESSAGE_TRAILER_SIZE = 3
MESSAGE_POS_LEN = 0
MESSAGE_POS_SEQ = 1
MESSAGE_TRAILER_CRC = 3
MESSAGE_TRAILER_SYNC = 1
MESSAGE_PAYLOAD_MAX = MESSAGE_MAX - MESSAGE_MIN
MESSAGE_SEQ_MASK = 0x0F
MESSAGE_DEST = 0x10
MESSAGE_SYNC = 0x7E


def crc16_ccitt(buf: bytes | bytearray | Sequence[int]) -> int:
    """Compute Klipper's exact CRC-16-CCITT checksum."""
    crc = 0xFFFF
    for b in buf:
        data = (b ^ (crc & 0xFF)) & 0xFF
        data ^= (data & 0x0F) << 4
        crc = (((data << 8) | (crc >> 8)) ^ (data >> 4) ^ (data << 3)) & 0xFFFF
    return crc


def vlq_encode(out: bytearray, v: int) -> None:
    """Encode a 32-bit signed/unsigned integer as Klipper VLQ."""
    # Convert unsigned values >= 2^31 to signed 32-bit range like C `int32_t sv = v`
    v = int(v)
    if v >= 0x80000000:
        v -= 0x100000000
    if v >= 0xC000000 or v < -0x4000000:
        out.append(((v >> 28) & 0x7F) | 0x80)
    if v >= 0x180000 or v < -0x80000:
        out.append(((v >> 21) & 0x7F) | 0x80)
    if v >= 0x3000 or v < -0x1000:
        out.append(((v >> 14) & 0x7F) | 0x80)
    if v >= 0x60 or v < -0x20:
        out.append(((v >> 7) & 0x7F) | 0x80)
    out.append(v & 0x7F)


def vlq_parse(buf: bytes | bytearray, pos: int, *, signed: bool = False) -> tuple[int, int]:
    """Parse one Klipper VLQ integer from ``buf`` starting at ``pos``."""
    c = buf[pos]
    pos += 1
    v = c & 0x7F
    if (c & 0x60) == 0x60:
        v |= -0x20
    while c & 0x80:
        c = buf[pos]
        pos += 1
        v = (v << 7) | (c & 0x7F)
    if not signed:
        v &= 0xFFFFFFFF
    return v, pos


def frame_msgblock(seq: int, payload: bytes | bytearray) -> bytes:
    """Wrap raw payload bytes into a Klipper framed packet."""
    msglen = MESSAGE_MIN + len(payload)
    if msglen > MESSAGE_MAX:
        raise ValueError(f"Klipper packet exceeds {MESSAGE_MAX} bytes (got {msglen})")
    hdr = bytes((msglen, (seq & MESSAGE_SEQ_MASK) | MESSAGE_DEST))
    body = hdr + bytes(payload)
    crc = crc16_ccitt(body)
    return body + bytes(((crc >> 8) & 0xFF, crc & 0xFF, MESSAGE_SYNC))


# ---------------------------------------------------------------------------
# Virtual STM32H723 Dictionary Builder
# ---------------------------------------------------------------------------

_EXTRA_COMMANDS: tuple[str, ...] = (
    "config_reset",
    "stepper_zero_awd_position oid=%c",
    # Bulk accelerometers
    "config_adxl345 oid=%c spi_oid=%c",
    "query_adxl345 oid=%c rest_ticks=%u",
    "query_adxl345_status oid=%c",
    "config_lis2dw oid=%c bus_oid=%c bus_oid_type=%c lis_chip_type=%c",
    "query_lis2dw oid=%c rest_ticks=%u",
    "query_lis2dw_status oid=%c",
    # TMC bit-banged UART
    "config_tmcuart oid=%c rx_pin=%u pull_up=%c tx_pin=%u bit_time=%u",
    "tmcuart_send oid=%c write=%*s read=%c",
    # HX711 / HX717 & load-cell probe & SOS filter
    "config_hx71x oid=%c gain_channel=%c dout_pin=%u sclk_pin=%u",
    "hx71x_attach_load_cell_probe oid=%c load_cell_probe_oid=%c",
    "query_hx71x oid=%c rest_ticks=%u",
    "query_hx71x_status oid=%c",
    "config_sos_filter oid=%c max_sections=%c",
    "sos_filter_set_section oid=%c section_idx=%c sos0=%i sos1=%i sos2=%i sos3=%i sos4=%i",
    "sos_filter_set_state oid=%c section_idx=%c state0=%i state1=%i",
    "sos_filter_set_active oid=%c n_sections=%c coeff_int_bits=%c",
    "config_load_cell_probe oid=%c sos_filter_oid=%c",
    "load_cell_probe_set_range oid=%c safety_counts_min=%i safety_counts_max=%i tare_counts=%i trigger_grams=%u grams_per_count=%i",
    "load_cell_probe_home oid=%c trsync_oid=%c trigger_reason=%c error_reason=%c clock=%u rest_ticks=%u timeout=%u",
    "load_cell_probe_query_state oid=%c",
    # Buttons (for status pins / filament switches)
    "config_buttons oid=%c button_count=%c",
    "buttons_add oid=%c pos=%c pin=%u pull_up=%c",
    "buttons_query oid=%c clock=%u rest_ticks=%u retransmit_count=%c invert=%c",
    "buttons_ack oid=%c count=%c",
    # I2C
    "config_i2c oid=%c",
    "i2c_set_bus oid=%c i2c_bus=%u rate=%u address=%u",
    "i2c_write oid=%c data=%*s",
    "i2c_read oid=%c reg=%*s read_len=%u",
)

_EXTRA_RESPONSES: tuple[str, ...] = (
    "sensor_bulk_data oid=%c sequence=%hu data=%*s",
    "sensor_bulk_status oid=%c clock=%u query_ticks=%u next_sequence=%hu buffered=%u possible_overflows=%hu",
    "tmcuart_response oid=%c read=%*s",
    "load_cell_probe_state oid=%c is_homing_trigger=%c trigger_ticks=%u",
    "buttons_state oid=%c ack_count=%c state=%*s",
    "i2c_read_response oid=%c response=%*s",
)


def build_virtual_mcu_dict(clock_freq_hz: int = 480_000_000) -> dict[str, Any]:
    """Build a complete STM32H723 MCU dictionary for live ``klippy.py`` identification.

    Preserves Klipper's bootstrap ``DefaultMessages`` invariant:
    - ``identify_response offset=%u data=%.*s`` == ID ``0``
    - ``identify offset=%u count=%c`` == ID ``1``
    """
    base = build_stm32h723_mcu_dict(clock_freq_hz=clock_freq_hz)
    cmd_formats = list(base["commands"].keys())
    resp_formats = list(base["responses"].keys())

    for fmt in _EXTRA_COMMANDS:
        if fmt not in cmd_formats:
            cmd_formats.append(fmt)
    for fmt in _EXTRA_RESPONSES:
        if fmt not in resp_formats:
            resp_formats.append(fmt)

    # Bootstrap IDs: 0 = identify_response, 1 = identify
    id_resp_fmt = "identify_response offset=%u data=%.*s"
    id_cmd_fmt = "identify offset=%u count=%c"
    commands: dict[str, int] = {id_cmd_fmt: 1}
    responses: dict[str, int] = {id_resp_fmt: 0}
    next_id = 2
    for fmt in cmd_formats:
        if fmt not in commands:
            commands[fmt] = next_id
            next_id += 1
    for fmt in resp_formats:
        if fmt not in responses:
            responses[fmt] = next_id
            next_id += 1

    enums = dict(base["enumerations"])
    enums["bus_oid_type"] = {"spi": 0, "i2c": 1}
    enums["lis_chip_type"] = {"LIS2DW": 0, "LIS3DH": 1}
    enums["i2c_bus"] = {"i2c1": 0, "i2c2": 1, "i2c3": 2}
    ss = dict(enums.get("static_string_id", {}))
    for msg in (
        "Command request",
        "MCU shutdown",
        "Timer too close",
        "ADC out of range",
        "Invalid command",
        "Missed scheduling of next digital out event",
        "Heater thermal fault",
    ):
        if msg not in ss:
            ss[msg] = max(ss.values(), default=0) + 1
    enums["static_string_id"] = ss

    cfg = dict(base["config"])
    cfg["CLOCK_FREQ"] = int(clock_freq_hz)
    # Remove SERIAL_BAUD if present so pipe/PTY runs without artificial baud throttling
    cfg.pop("SERIAL_BAUD", None)

    return {
        "app": base.get("app", "Kalico"),
        "version": base.get("version", "v0.12.0-printsim-sil"),
        "build_versions": base.get("build_versions", "gcc: printsim-sil-stm32h723"),
        "commands": commands,
        "responses": responses,
        "output": {},
        "enumerations": enums,
        "config": cfg,
    }


class _CompiledMsgFormat:
    """Fast encoder/decoder for one Klipper message format string."""

    __slots__ = ("msgid", "msgid_bytes", "name", "msgformat", "params")

    def __init__(self, msgid: int, msgformat: str) -> None:
        self.msgid = int(msgid)
        raw_id = bytearray()
        vlq_encode(raw_id, self.msgid)
        self.msgid_bytes = bytes(raw_id)
        parts = msgformat.split()
        self.name = parts[0]
        self.msgformat = msgformat
        self.params: list[tuple[str, str]] = []
        for token in parts[1:]:
            pname, pfmt = token.split("=", 1)
            self.params.append((pname, pfmt))

    def parse(self, buf: bytes | bytearray, pos: int) -> tuple[dict[str, Any], int]:
        out: dict[str, Any] = {}
        for pname, pfmt in self.params:
            if pfmt in ("%*s", "%.*s", "%s"):
                n = buf[pos]
                pos += 1
                out[pname] = bytes(buf[pos : pos + n])
                pos += n
            elif pfmt in ("%i", "%hi"):
                val, pos = vlq_parse(buf, pos, signed=True)
                out[pname] = val
            else:
                val, pos = vlq_parse(buf, pos, signed=False)
                out[pname] = val
        return out, pos

    def encode(self, kwargs: dict[str, Any]) -> bytes:
        out = bytearray(self.msgid_bytes)
        for pname, pfmt in self.params:
            val = kwargs[pname]
            if pfmt in ("%*s", "%.*s", "%s"):
                b = bytes(val)
                out.append(len(b))
                out.extend(b)
            else:
                vlq_encode(out, int(val))
        return bytes(out)


class MsgProtoCodec:
    """Self-contained Klipper ``msgproto`` packet codec for :class:`VirtualMCU`."""

    def __init__(self, mcu_dict: dict[str, Any]) -> None:
        self.mcu_dict = mcu_dict
        self.dict_json_bytes = json.dumps(mcu_dict, separators=(",", ":")).encode("utf-8")
        self.identify_zlib_bytes = zlib.compress(self.dict_json_bytes)
        self.commands_by_id: dict[int, _CompiledMsgFormat] = {}
        self.commands_by_name: dict[str, _CompiledMsgFormat] = {}
        self.responses_by_name: dict[str, _CompiledMsgFormat] = {}
        self.responses_by_id: dict[int, _CompiledMsgFormat] = {}
        self.static_strings: dict[str, int] = dict(
            mcu_dict.get("enumerations", {}).get("static_string_id", {})
        )

        for fmt, mid in mcu_dict["commands"].items():
            cm = _CompiledMsgFormat(int(mid), fmt)
            self.commands_by_id[cm.msgid] = cm
            self.commands_by_name[cm.name] = cm
        for fmt, mid in mcu_dict["responses"].items():
            rm = _CompiledMsgFormat(int(mid), fmt)
            self.responses_by_name[rm.name] = rm
            self.responses_by_id[rm.msgid] = rm

    def encode_response(self, name: str, **kwargs: Any) -> bytes:
        return self.responses_by_name[name].encode(kwargs)

    def encode_command(self, name: str, **kwargs: Any) -> bytes:
        return self.commands_by_name[name].encode(kwargs)

    def decode_command_block(self, payload: bytes | bytearray) -> list[tuple[str, dict[str, Any]]]:
        """Decode all concatenated commands in a single Klipper packet payload."""
        out: list[tuple[str, dict[str, Any]]] = []
        pos = 0
        end = len(payload)
        while pos < end:
            msgid, pos = vlq_parse(payload, pos, signed=False)
            cm = self.commands_by_id.get(msgid)
            if cm is None:
                raise KeyError(f"Unknown MCU command id {msgid}")
            params, pos = cm.parse(payload, pos)
            out.append((cm.name, params))
        return out

    def decode_response_block(self, payload: bytes | bytearray) -> list[tuple[str, dict[str, Any]]]:
        """Decode all concatenated responses in a single MCU-to-host packet payload."""
        out: list[tuple[str, dict[str, Any]]] = []
        pos = 0
        end = len(payload)
        while pos < end:
            msgid, pos = vlq_parse(payload, pos, signed=False)
            rm = self.responses_by_id.get(msgid)
            if rm is None:
                raise KeyError(f"Unknown MCU response id {msgid}")
            params, pos = rm.parse(payload, pos)
            out.append((rm.name, params))
        return out


# ---------------------------------------------------------------------------
# Internal MCU Peripheral State Structures
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _McuStepperState:
    oid: int
    step_pin: str
    dir_pin: str
    role: str | None = None
    position: int = 0
    next_dir: int = 1
    next_step_time_32: int = 0
    last_step_clock: int = 0
    need_reset: bool = False
    # Deque of [step_clocks_int64, cursor_idx, dir_sign]
    pending_chunks: collections.deque[list[Any]] = dataclasses.field(
        default_factory=collections.deque
    )
    awd_abs_target: int = 0
    total_steps_executed: int = 0

    def advance_to(self, target_clock: int) -> bool:
        """Execute all queued steps with ``step_clock <= target_clock``."""
        changed = False
        while self.pending_chunks:
            chunk = self.pending_chunks[0]
            clocks: np.ndarray = chunk[0]
            idx: int = chunk[1]
            sign: int = chunk[2]
            if int(clocks[-1]) <= target_clock:
                delta = len(clocks) - idx
                self.position += sign * delta
                self.awd_abs_target += sign * delta
                self.total_steps_executed += delta
                self.pending_chunks.popleft()
                changed = True
            elif int(clocks[idx]) <= target_clock:
                new_idx = int(np.searchsorted(clocks, target_clock, side="right"))
                delta = new_idx - idx
                if delta > 0:
                    self.position += sign * delta
                    self.awd_abs_target += sign * delta
                    self.total_steps_executed += delta
                    chunk[1] = new_idx
                    changed = True
                break
            else:
                break
        return changed

    def next_step_clock(self) -> int | None:
        if not self.pending_chunks:
            return None
        chunk = self.pending_chunks[0]
        return int(chunk[0][chunk[1]])

    def stop_at(self, trigger_clock: int) -> None:
        """Execute steps up to ``trigger_clock`` then flush remaining queue (homing stop)."""
        self.advance_to(trigger_clock)
        self.pending_chunks.clear()
        self.need_reset = True
        self.next_step_time_32 = 0


@dataclasses.dataclass
class _McuDigitalPwmState:
    oid: int
    pin: str
    is_hw_pwm: bool = False
    cycle_ticks: int = 0
    pwm_max: int = 255
    value: int = 0
    default_value: int = 0
    max_duration: int = 0
    # Scheduled updates: deque of (clock64, duty, pulse_width_s)
    pending: collections.deque[tuple[int, float, float]] = dataclasses.field(
        default_factory=collections.deque
    )


@dataclasses.dataclass
class _McuEndstopState:
    oid: int
    pin: str
    pull_up: int = 0
    homing: bool = False
    trsync_oid: int | None = None
    trigger_reason: int = 1
    expected_pin_value: int = 1
    sample_ticks: int = 0
    sample_count: int = 0
    rest_ticks: int = 0
    next_poll_clock: int = 0
    nextwake: int = 0
    matched_count: int = 0
    first_match_clock: int = 0


@dataclasses.dataclass
class _McuTrsyncState:
    oid: int
    can_trigger: bool = False
    trigger_reason: int = 0
    expire_reason: int = 4
    report_ticks: int = 0
    next_report_clock: int = 0
    expire_clock: int = 0
    has_timeout: bool = False
    stepper_oids: list[int] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class _McuAnalogInState:
    oid: int
    pin: str
    active: bool = False
    next_clock: int = 0
    sample_ticks: int = 0
    sample_count: int = 1
    rest_ticks: int = 0
    min_value: int = 0
    max_value: int = 65535
    range_check_count: int = 0
    invalid_count: int = 0


@dataclasses.dataclass
class _McuSpiState:
    oid: int
    cs_pin: str | None = None
    cs_active_high: int = 0
    spi_bus: int = 0
    mode: int = 0
    rate: int = 1_000_000


@dataclasses.dataclass
class _McuTmcUartState:
    oid: int
    rx_pin: str
    tx_pin: str
    pull_up: int = 0
    bit_time: int = 0


@dataclasses.dataclass
class _McuSosFilterState:
    oid: int
    max_sections: int
    n_sections: int = 0
    coeff_frac_bits: int = 29
    is_active: bool = False
    coeffs: list[list[int]] = dataclasses.field(default_factory=list)
    states: list[list[int]] = dataclasses.field(default_factory=list)

    def apply(self, x: int) -> int:
        if not self.is_active or self.n_sections == 0:
            return int(x)
        rounding = 1 << (self.coeff_frac_bits - 1)
        cur = int(x)
        for i in range(self.n_sections):
            c = self.coeffs[i]
            st = self.states[i]
            nxt = ((c[0] * cur + rounding) >> self.coeff_frac_bits) + st[0]
            st[0] = (
                ((c[1] * cur + rounding) >> self.coeff_frac_bits)
                - ((c[3] * nxt + rounding) >> self.coeff_frac_bits)
                + st[1]
            )
            st[1] = (
                ((c[2] * cur + rounding) >> self.coeff_frac_bits)
                - ((c[4] * nxt + rounding) >> self.coeff_frac_bits)
            )
            cur = nxt
        return cur


@dataclasses.dataclass
class _McuLoadCellProbeState:
    oid: int
    sos_filter_oid: int
    safety_counts_min: int = -0x7FFFFFFF
    safety_counts_max: int = 0x7FFFFFFF
    tare_counts: int = 0
    trigger_grams: int = 100
    grams_per_count_q2: int = 0
    homing: bool = False
    homing_triggered: bool = False
    trsync_oid: int | None = None
    trigger_reason: int = 1
    error_reason: int = 5
    homing_start_clock: int = 0
    trigger_ticks: int = 0


@dataclasses.dataclass
class _VirtualTable:
    """One motor's integer interpolation, mode gate and underrun response."""

    valid: int = 0
    previous: int | None = None
    learned: int = 0
    mismatch: int = 0
    fault: bool = False
    output: tuple[int, int] = (0, 0)
    ramp_from: tuple[int, int] = (0, 0)
    remaining: int = 0

    def step(self, sync, motor, target, mode):
        q = sync.ff_queues[motor]
        dt = sync.rest_ticks
        t = sync.next_tick_clock - dt + dt // 2
        self.valid = min(2, self.valid + 1) if mode == 3 else 0
        if self.valid < 2:
            q.clear()
            self.previous = None
            self.output = (0, 0)
            self.remaining = 0
            return self.output
        delta = 0 if self.previous is None else ((target - self.previous + (1 << 31)) % (1 << 32)) - (1 << 31)
        self.previous = target
        while len(q) >= 2 and q[1][0] <= t:
            q.popleft()
        hit = None
        if q and q[0][0] <= t:
            t0, v, iq = q[0]
            off = t - t0
            if len(q) > 1 and q[1][0] - t0 <= sync.ff_gap_ticks * dt:
                end, v1, iq1 = q[1]
                frac = (off << 16) // (end - t0)
                hit = (v + (((v1 - v) * frac + 32768) >> 16),
                       iq + (((iq1 - iq) * frac + 32768) >> 16))
            elif off <= dt:
                hit = v, iq
            elif len(q) == 1 and off > sync.ff_gap_ticks * dt:
                q.clear()
        if hit is not None and not self.fault:
            v, iq = hit
            pol = sync.ff_table_polarity[motor]
            if abs(delta) >= sync.ff_min_delta and v:
                sign = 1 if delta * v > 0 else -1
                if pol == 0:
                    self.learned = self.learned + sign if sign * self.learned > 0 else sign
                    if abs(self.learned) >= 4:
                        pol = sync.ff_table_polarity[motor] = 1 if sign > 0 else 2
                else:
                    self.mismatch = self.mismatch + 1 if (pol == 1) != (sign > 0) else 0
                    self.fault = bool(sync.ff_guard_ticks and self.mismatch >= sync.ff_guard_ticks)
            self.remaining = 0
            if pol and not self.fault:
                sync.ff_table_applied[motor] += 1
                sign = 1 if pol == 1 else -1
                self.output = sign * v, sign * iq
            else:
                self.output = (0, 0)
        elif self.fault:
            self.output = (0, 0)
        elif any(self.output):
            if not self.remaining:
                self.ramp_from = self.output
                self.remaining = 6
                sync.ff_table_underruns[motor] += 1
            self.remaining -= 1
            self.output = tuple(int(v * self.remaining / 6) for v in self.ramp_from)
        self.output = tuple(max(-limit, min(limit, value)) for limit, value in
                            zip((sync.ff_max_vel, sync.ff_max_torque), self.output))
        return self.output


@dataclasses.dataclass
class _McuTmc4671SyncState:
    oid: int
    leader_spi_oid: int
    follower_spi_oid: int
    traj_decim: int
    sync_mode: int
    eq_gain_q16: int
    eq_deadband: int
    max_trim: int
    slosh_gain_q8: int
    active: bool = False
    paused: bool = False
    rest_ticks: int = 480_000
    next_tick_clock: int = 0
    pos_offset: int = 0
    cycle_count: int = 0
    overrun_count: int = 0
    paused_count: int = 0
    pause_ticks: int = 0
    eq_frozen_count: int = 0
    last_leader_value: int = 0
    last_follower_value: int = 0
    trim_counts: int = 0
    last_vel_ff: int = 0
    last_torque_ff: int = 0
    ff_table_enable: list[int] = dataclasses.field(default_factory=lambda: [0, 0])
    ff_table_polarity: list[int] = dataclasses.field(default_factory=lambda: [1, 1])
    ff_table_applied: list[int] = dataclasses.field(default_factory=lambda: [0, 0])
    ff_table_underruns: list[int] = dataclasses.field(default_factory=lambda: [0, 0])
    ff_table_rejected: list[int] = dataclasses.field(default_factory=lambda: [0, 0])
    ff_max_vel: int = 0
    ff_max_torque: int = 0
    ff_gap_ticks: int = 1
    ff_guard_ticks: int = 0
    ff_min_delta: int = 1
    ff_polarity_cfg: int = 0
    dual_seen: bool = False
    tables: list[_VirtualTable] = dataclasses.field(default_factory=lambda: [_VirtualTable(), _VirtualTable()])
    ff_queues: list[collections.deque[tuple[int, int, int]]] = dataclasses.field(
        default_factory=lambda: [collections.deque(), collections.deque()]
    )


# ---------------------------------------------------------------------------
# VirtualMCU Engine
# ---------------------------------------------------------------------------


class VirtualMCU:
    """Live bidirectional Klipper/Kalico virtual microcontroller.

    Parameters
    ----------
    plant:
        Coupled :class:`VirtualPrinterPlant` providing physical responses.
    clock_freq_hz:
        Nominal MCU timer frequency advertised in ``CLOCK_FREQ`` (default 480 MHz).
    clock_mode:
        ``"realtime"`` (tracks host wall time scaled by ``time_scale``) or
        ``"lockstep"`` (only advances via explicit :meth:`step` / :meth:`advance_to`).
    time_scale:
        Virtual-to-wall-time multiplier in ``"realtime"`` mode. Values in
        ``[1.0, 4.0]`` are safe for unmodified ``klippy.py`` at 480 MHz
        (avoiding ``verify_mainthread_time`` and 32-bit clock wrap aliasing).
    name:
        Logical MCU name (default ``"mcu"``).
    """

    def __init__(
        self,
        plant: VirtualPrinterPlant | None = None,
        *,
        clock_freq_hz: int = 480_000_000,
        clock_mode: str = "realtime",
        time_scale: float = 1.0,
        name: str = "mcu",
        advance_physics: bool = True,
    ) -> None:
        self.name = str(name)
        self.advance_physics = bool(advance_physics)
        self.plant = plant if plant is not None else VirtualPrinterPlant()
        self.clock_freq_hz = int(clock_freq_hz)
        self.clock_mode = str(clock_mode).lower()
        if self.clock_mode not in ("realtime", "lockstep"):
            raise ValueError(f"Unsupported clock_mode '{clock_mode}'")
        self.time_scale = max(0.05, float(time_scale))

        self.mcu_dict = build_virtual_mcu_dict(clock_freq_hz=self.clock_freq_hz)
        self.codec = MsgProtoCodec(self.mcu_dict)
        self.pwm_max = int(self.mcu_dict["config"]["PWM_MAX"])

        # Framing & protocol state
        self._lock = threading.RLock()
        self._rx_buf = bytearray()
        self._tx_queue = bytearray()
        self._next_seq: int = MESSAGE_DEST  # 0x10
        self._need_sync: bool = False
        self._sent_response_in_block: bool = False

        # Clock state (64-bit monotonic MCU ticks)
        self._wall_origin_s: float = time.monotonic()
        self._clock64: int = 0
        self._last_stats_clock: int = 0

        # Config & shutdown state
        self.is_configured: bool = False
        self.config_crc: int = 0
        self.oid_count: int = 0
        self.move_count: int = 0
        self.is_shutdown: bool = False
        self.shutdown_reason: str = ""

        # Configured MCU objects keyed by OID
        self.steppers: dict[int, _McuStepperState] = {}
        self.pwms: dict[int, _McuDigitalPwmState] = {}
        self.endstops: dict[int, _McuEndstopState] = {}
        self.trsyncs: dict[int, _McuTrsyncState] = {}
        self.analogs: dict[int, _McuAnalogInState] = {}
        self.spis: dict[int, _McuSpiState] = {}
        self.tmcuarts: dict[int, _McuTmcUartState] = {}
        self.adxls: dict[int, VirtualADXL345] = {}
        self.lis2dws: dict[int, VirtualLIS2DW] = {}
        self.hx71xs: dict[int, VirtualLoadCell] = {}
        self.sos_filters: dict[int, _McuSosFilterState] = {}
        self.load_cell_probes: dict[int, _McuLoadCellProbeState] = {}
        self.tmc4671_syncs: dict[int, _McuTmc4671SyncState] = {}
        self.buttons: dict[int, dict[str, Any]] = {}

        # Command telemetry counters (handy for diagnostics & assertions)
        self.command_counts: collections.Counter[str] = collections.Counter()
        self.packets_received: int = 0
        self.packets_sent: int = 0
        self.naks_sent: int = 0

        # Transport handles (PTY or socket)
        self._master_fd: int | None = None
        self._slave_fd: int | None = None
        self._slave_path: str | None = None
        self._symlink_path: str | None = None
        self._sock: socket.socket | None = None
        self._stop_event = threading.Event()
        self._io_thread: threading.Thread | None = None

    # -- Clock helpers -------------------------------------------------------

    def _refresh_realtime_clock(self) -> int:
        if self.clock_mode == "realtime":
            elapsed_s = max(0.0, time.monotonic() - self._wall_origin_s) * self.time_scale
            target = int(elapsed_s * self.clock_freq_hz)
            if target > self._clock64:
                self._advance_internal(target)
        return self._clock64

    @property
    def clock64(self) -> int:
        with self._lock:
            return self._clock64

    @property
    def virtual_time_s(self) -> float:
        with self._lock:
            return self._clock64 / float(self.clock_freq_hz)

    def clock32_to_clock64(self, clock32: int, ref_clock: int | None = None) -> int:
        ref = self._clock64 if ref_clock is None else int(ref_clock)
        diff = (int(clock32) - ref) & 0xFFFFFFFF
        if diff & 0x80000000:
            diff -= 0x100000000
        return ref + diff

    def seconds_to_ticks(self, dt_s: float) -> int:
        return int(round(float(dt_s) * self.clock_freq_hz))

    def step(self, dt_s: float) -> bytes:
        """Advance virtual time by ``dt_s`` seconds (primarily for lockstep mode).

        Returns any framed MCU response packets generated during this interval.
        """
        with self._lock:
            target = self._clock64 + max(0, self.seconds_to_ticks(dt_s))
            self._advance_internal(target)
            return self._pop_tx_bytes()

    def advance_to(self, target_clock: int) -> bytes:
        """Advance virtual time to ``target_clock`` ticks and return generated wire bytes."""
        with self._lock:
            if int(target_clock) > self._clock64:
                self._advance_internal(int(target_clock))
            return self._pop_tx_bytes()

    # -- Transport lifecycle (PTY / Socket / Direct bytes) -------------------

    @property
    def serial_path(self) -> str:
        """Path to pass as ``serial:`` in ``printer.cfg``."""
        if self._symlink_path is not None:
            return self._symlink_path
        if self._slave_path is not None:
            return self._slave_path
        raise RuntimeError("VirtualMCU PTY has not been started; call start_pty() first")

    def start_pty(self, *, symlink_dir: str | pathlib.Path = "/tmp") -> str:
        """Create a raw POSIX PTY + ``/tmp/klipper_host_*`` symlink and start I/O loop."""
        if self._io_thread is not None:
            return self.serial_path
        self._master_fd, self._slave_fd = pty.openpty()
        try:
            return self._configure_pty(self._master_fd, self._slave_fd, symlink_dir)
        except BaseException:
            self.stop()
            raise

    def _configure_pty(self, master_fd: int, slave_fd: int, symlink_dir: str | pathlib.Path) -> str:
        tty.setraw(slave_fd)
        # Disable echo & canonical processing on both ends
        attrs = termios.tcgetattr(slave_fd)
        attrs[3] &= ~(termios.ECHO | termios.ICANON | termios.ISIG | termios.IEXTEN)
        termios.tcsetattr(slave_fd, termios.TCSANOW, attrs)
        os.set_blocking(master_fd, False)

        try:
            slave_path = os.ttyname(slave_fd)
        except OSError:
            if sys.platform == "darwin":
                import fcntl

                buf = bytearray(128)
                fcntl.ioctl(master_fd, 0x40807453, buf)  # macOS TIOCPTYGNAME
                slave_path = buf.split(b"\x00", 1)[0].decode("utf-8")
            else:
                raise
        tag = f"klipper_host_printsim_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        symlink_path = str(pathlib.Path(symlink_dir) / tag)
        try:
            os.symlink(slave_path, symlink_path)
        except OSError:
            symlink_path = slave_path

        self._slave_path = slave_path
        self._symlink_path = symlink_path
        self._wall_origin_s = time.monotonic()
        self._stop_event.clear()
        self._io_thread = threading.Thread(
            target=self._pty_io_loop,
            name=f"virtual-mcu-{self.name}",
            daemon=True,
        )
        self._io_thread.start()
        return self.serial_path

    def attach_socket(self, sock: socket.socket, *, start_thread: bool = False) -> None:
        """Attach one end of a ``socket.socketpair()`` for bidirectional I/O."""
        sock.setblocking(False)
        self._sock = sock
        self._wall_origin_s = time.monotonic()
        if start_thread:
            self._stop_event.clear()
            self._io_thread = threading.Thread(
                target=self._socket_io_loop,
                name=f"virtual-mcu-sock-{self.name}",
                daemon=True,
            )
            self._io_thread.start()

    def poll_socket_once(self) -> int:
        """Non-blocking lockstep poll: read pending bytes from attached socket & write responses."""
        if self._sock is None:
            return 0
        total_rx = 0
        while True:
            try:
                chunk = self._sock.recv(4096)
            except BlockingIOError:
                break
            except OSError:
                break
            if not chunk:
                break
            total_rx += len(chunk)
            out = self.feed_bytes(chunk)
            if out:
                self._write_all_socket(self._sock, out)
        # Flush any buffered responses from step()
        with self._lock:
            pending = self._pop_tx_bytes()
        if pending:
            self._write_all_socket(self._sock, pending)
        return total_rx

    def stop(self) -> None:
        """Stop background I/O thread and release PTY / socket resources."""
        self._stop_event.set()
        if self._io_thread is not None:
            if self._io_thread.ident is not None:
                self._io_thread.join(timeout=2.0)
            self._io_thread = None
        for fd_attr in ("_master_fd", "_slave_fd"):
            fd = getattr(self, fd_attr)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, fd_attr, None)
        if self._symlink_path and self._symlink_path != self._slave_path:
            try:
                if os.readlink(self._symlink_path) == self._slave_path:
                    os.unlink(self._symlink_path)
            except OSError:
                pass
        self._symlink_path = None
        self._slave_path = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _has_high_rate_activity(self) -> bool:
        if any(e.homing for e in self.endstops.values()):
            return True
        if any(a.active for a in self.adxls.values()):
            return True
        if any(l.active for l in self.lis2dws.values()):
            return True
        if any(h.active for h in self.hx71xs.values()):
            return True
        if any(s.pending_chunks for s in self.steppers.values()):
            return True
        if any(t.can_trigger for t in self.trsyncs.values()):
            return True
        return False

    def _write_all_fd(self, fd: int, data: bytes) -> None:
        view = memoryview(data)
        sent = 0
        deadline = time.monotonic() + 1.0
        while sent < len(view) and not self._stop_event.is_set():
            try:
                n = os.write(fd, view[sent:])
                if n <= 0:
                    break
                sent += n
            except BlockingIOError:
                if time.monotonic() > deadline:
                    break
                select.select([], [fd], [], 0.005)
            except OSError:
                break

    def _write_all_socket(self, sock: socket.socket, data: bytes) -> None:
        view = memoryview(data)
        sent = 0
        deadline = time.monotonic() + 1.0
        while sent < len(view) and not self._stop_event.is_set():
            try:
                n = sock.send(view[sent:])
                if n <= 0:
                    break
                sent += n
            except BlockingIOError:
                if time.monotonic() > deadline:
                    break
                select.select([], [sock], [], 0.005)
            except OSError:
                break

    def _pty_io_loop(self) -> None:
        fd = self._master_fd
        assert fd is not None
        while not self._stop_event.is_set():
            timeout = 0.0005 if self._has_high_rate_activity() else 0.002
            try:
                rlist, _, _ = select.select([fd], [], [], timeout)
            except (OSError, ValueError):
                break
            if rlist:
                while True:
                    try:
                        chunk = os.read(fd, 4096)
                    except BlockingIOError:
                        break
                    except OSError as exc:
                        if exc.errno == errno.EIO:
                            # Slave side closed or not yet opened — wait briefly
                            time.sleep(0.005)
                            break
                        return
                    if not chunk:
                        break
                    out = self.feed_bytes(chunk)
                    if out:
                        self._write_all_fd(fd, out)
            with self._lock:
                self._refresh_realtime_clock()
                pending = self._pop_tx_bytes()
            if pending:
                self._write_all_fd(fd, pending)

    def _socket_io_loop(self) -> None:
        sock = self._sock
        assert sock is not None
        while not self._stop_event.is_set():
            timeout = 0.0005 if self._has_high_rate_activity() else 0.002
            try:
                rlist, _, _ = select.select([sock], [], [], timeout)
            except (OSError, ValueError):
                break
            if rlist:
                while True:
                    try:
                        chunk = sock.recv(4096)
                    except BlockingIOError:
                        break
                    except OSError:
                        return
                    if not chunk:
                        return
                    out = self.feed_bytes(chunk)
                    if out:
                        self._write_all_socket(sock, out)
            with self._lock:
                self._refresh_realtime_clock()
                pending = self._pop_tx_bytes()
            if pending:
                self._write_all_socket(sock, pending)

    # -- Wire Packet Framing, Parsing & Dispatch -----------------------------

    def _send_frame(self, payload: bytes = b"") -> None:
        pkt = frame_msgblock(self._next_seq, payload)
        self._tx_queue.extend(pkt)
        self.packets_sent += 1
        if payload:
            self._sent_response_in_block = True

    def _send_response(self, name: str, **kwargs: Any) -> None:
        payload = self.codec.encode_response(name, **kwargs)
        self._send_frame(payload)

    def _pop_tx_bytes(self) -> bytes:
        if not self._tx_queue:
            return b""
        data = bytes(self._tx_queue)
        self._tx_queue.clear()
        return data

    def feed_bytes(self, data: bytes) -> bytes:
        """Feed raw bytes from the host and return all framed MCU response bytes."""
        with self._lock:
            self._refresh_realtime_clock()
            self._rx_buf.extend(data)
            self._process_rx_buffer()
            return self._pop_tx_bytes()

    def _process_rx_buffer(self) -> None:
        buf = self._rx_buf
        while buf:
            if self._need_sync:
                sync_idx = buf.find(MESSAGE_SYNC)
                if sync_idx < 0:
                    buf.clear()
                    return
                del buf[: sync_idx + 1]
                self._need_sync = False
                continue

            if len(buf) < MESSAGE_MIN:
                return

            if buf[0] == MESSAGE_SYNC:
                # Ignore leading sync bytes (matching src/command.c)
                del buf[:1]
                continue

            msglen = buf[MESSAGE_POS_LEN]
            msgseq = buf[MESSAGE_POS_SEQ]
            if (
                msglen < MESSAGE_MIN
                or msglen > MESSAGE_MAX
                or (msgseq & ~MESSAGE_SEQ_MASK) != MESSAGE_DEST
            ):
                self._need_sync = True
                self.naks_sent += 1
                self._send_frame(b"")
                continue

            if len(buf) < msglen:
                return

            if buf[msglen - MESSAGE_TRAILER_SYNC] != MESSAGE_SYNC:
                self._need_sync = True
                self.naks_sent += 1
                self._send_frame(b"")
                continue

            pkt = bytes(buf[:msglen])
            msg_crc = (pkt[msglen - MESSAGE_TRAILER_CRC] << 8) | pkt[
                msglen - MESSAGE_TRAILER_CRC + 1
            ]
            calc_crc = crc16_ccitt(pkt[: msglen - MESSAGE_TRAILER_SIZE])
            if msg_crc != calc_crc:
                self._need_sync = True
                self.naks_sent += 1
                self._send_frame(b"")
                continue

            # Valid packet consumed
            del buf[:msglen]
            self.packets_received += 1

            if msgseq != self._next_seq:
                # Out-of-sequence packet -> NAK with expected sequence
                self.naks_sent += 1
                self._send_frame(b"")
                continue

            # Advance sequence BEFORE dispatching commands so responses carry ACK seq
            self._next_seq = ((msgseq + 1) & MESSAGE_SEQ_MASK) | MESSAGE_DEST
            self._sent_response_in_block = False

            payload = pkt[MESSAGE_HEADER_SIZE : msglen - MESSAGE_TRAILER_SIZE]
            if payload:
                try:
                    cmds = self.codec.decode_command_block(payload)
                except KeyError:
                    self._trigger_shutdown("Invalid command")
                    cmds = []
                for cname, params in cmds:
                    self._dispatch_command(cname, params)

            # Always send trailing 5-byte empty ACK block (len == MESSAGE_MIN) after
            # dispatching a command block, matching src/command.c:command_send_ack().
            # serialqueue.c only wakes raw_send_wait_ack() waiters on empty ACK frames!
            self._send_frame(b"")

    def _trigger_shutdown(self, reason: str) -> None:
        if self.is_shutdown:
            return
        self.is_shutdown = True
        self.shutdown_reason = str(reason)
        # Immediately disarm heaters, steppers, and trsyncs on shutdown
        for st in self.steppers.values():
            st.pending_chunks.clear()
            st.need_reset = True
        for pwm in self.pwms.values():
            pwm.pending.clear()
            self.plant.set_pwm_duty(pwm.pin, 0.0)
        for ts in self.trsyncs.values():
            ts.can_trigger = False
        ssid = self.codec.static_strings.get(
            reason, self.codec.static_strings.get("MCU shutdown", 1)
        )
        self._send_response(
            "shutdown",
            clock=self._clock64 & 0xFFFFFFFF,
            static_string_id=ssid,
        )

    # -- Time-Stepping & Plant Advancement -----------------------------------

    def _advance_internal(self, target_clock: int) -> None:
        """Advance MCU clock from ``self._clock64`` to ``target_clock`` firing all timed events."""
        if target_clock <= self._clock64:
            return

        # Determine sub-stepping interval based on active peripherals
        active_endstops = [e for e in self.endstops.values() if e.homing]
        active_adxls = [a for a in self.adxls.values() if a.active]
        active_lis = [l for l in self.lis2dws.values() if l.active]
        active_hx = [h for h in self.hx71xs.values() if h.active]

        if active_adxls or active_lis:
            max_rate = max(
                [a.data_rate_hz for a in active_adxls]
                + [l.data_rate_hz for l in active_lis]
            )
            step_ticks = max(1, int(round(self.clock_freq_hz / float(max_rate))))
        elif active_endstops:
            min_rest = min(max(e.rest_ticks, 1) for e in active_endstops)
            step_ticks = min(min_rest, self.seconds_to_ticks(0.001))
        elif active_hx:
            step_ticks = self.seconds_to_ticks(0.002)
        elif any(s.pending_chunks for s in self.steppers.values()):
            step_ticks = self.seconds_to_ticks(0.001)
        else:
            step_ticks = self.seconds_to_ticks(0.010)

        step_ticks = max(1, step_ticks)
        cur = self._clock64
        while cur < target_clock:
            nxt = min(target_clock, cur + step_ticks)
            # Clamp to earliest due endstop / trsync / analog_in event if closer
            for sync in self.tmc4671_syncs.values():
                if sync.active and cur < sync.next_tick_clock < nxt:
                    nxt = sync.next_tick_clock
            for e in active_endstops:
                if e.homing and cur < e.next_poll_clock < nxt:
                    nxt = e.next_poll_clock
            for adc in self.analogs.values():
                if adc.active and cur < adc.next_clock < nxt:
                    nxt = adc.next_clock
            for ts in self.trsyncs.values():
                if ts.can_trigger:
                    if ts.report_ticks > 0 and cur < ts.next_report_clock < nxt:
                        nxt = ts.next_report_clock
                    if ts.has_timeout and cur < ts.expire_clock < nxt:
                        nxt = ts.expire_clock

            dt_s = (nxt - cur) / float(self.clock_freq_hz)
            cur = nxt
            self._clock64 = cur

            # 1. Apply due PWM / digital-out transitions
            for pwm in self.pwms.values():
                while pwm.pending and pwm.pending[0][0] <= cur:
                    _, duty, pulse_s = pwm.pending.popleft()
                    self.plant.set_pwm_duty(pwm.pin, duty, pulse_width_s=pulse_s)

            # 2. Execute due stepper steps and update plant kinematics.
            # If an endstop is actively homing and a late-arriving step chunk spans
            # multiple steps already <= cur (e.g. under time_scale > 1 or host stall),
            # sub-step at the endstop polling cadence so steps never tunnel past the
            # physical trigger point.
            homing_now = [e for e in self.endstops.values() if e.homing]
            earliest_due: int | None = None
            if homing_now:
                for st in self.steppers.values():
                    ns = st.next_step_clock()
                    if ns is not None and ns < cur:
                        if earliest_due is None or ns < earliest_due:
                            earliest_due = ns

            if homing_now and earliest_due is not None and (cur - earliest_due) > self.seconds_to_ticks(0.002):
                poll_stride = max(
                    self.seconds_to_ticks(0.001),
                    min(max(e.rest_ticks, 1) for e in homing_now),
                )
                sub_t = earliest_due
                prev_sub = earliest_due
                while sub_t < cur:
                    sub_t = min(cur, sub_t + poll_stride)
                    sub_dt = max(0.0, (sub_t - prev_sub) / float(self.clock_freq_hz))
                    prev_sub = sub_t
                    for st in self.steppers.values():
                        st.advance_to(sub_t)
                        if st.role is not None:
                            self.plant.update_stepper_steps(st.role, st.position, sub_dt)
                    if self.advance_physics:
                        self.plant.step_physics(sub_dt)
                    else:
                        self.plant.refresh_kinematics(sub_dt)
                    for e in list(self.endstops.values()):
                        if not e.homing or sub_t < e.next_poll_clock:
                            continue
                        val = self.plant.read_endstop_pin_value(e.pin, mcu_name=self.name)
                        if val == e.expected_pin_value:
                            if e.matched_count == 0:
                                e.first_match_clock = sub_t
                            e.matched_count += 1
                            if e.matched_count >= max(1, e.sample_count):
                                e.nextwake = e.first_match_clock + e.rest_ticks
                                e.homing = False
                                if e.trsync_oid is not None:
                                    self._trsync_do_trigger(
                                        e.trsync_oid, e.trigger_reason, sub_t
                                    )
                            else:
                                e.next_poll_clock = sub_t + max(1, e.sample_ticks)
                        else:
                            e.matched_count = 0
                            e.next_poll_clock = sub_t + max(1, e.rest_ticks)
                    if not any(e.homing for e in self.endstops.values()):
                        break
                # Advance any remaining non-homing steppers to cur
                for st in self.steppers.values():
                    st.advance_to(cur)
                    if st.role is not None:
                        self.plant.update_stepper_steps(st.role, st.position, 0.0)
            else:
                for st in self.steppers.values():
                    st.advance_to(cur)
                    if st.role is not None:
                        self.plant.update_stepper_steps(st.role, st.position, dt_s)

                # 3. Advance coupled physical plant (structural oscillator + thermal + TMC)
                if self.advance_physics:
                    self.plant.step_physics(dt_s)
                else:
                    self.plant.refresh_kinematics(dt_s)

            # 4. Evaluate active endstops / probes
            for e in list(self.endstops.values()):
                if not e.homing or cur < e.next_poll_clock:
                    continue
                val = self.plant.read_endstop_pin_value(e.pin, mcu_name=self.name)
                if val == e.expected_pin_value:
                    if e.matched_count == 0:
                        e.first_match_clock = cur
                    e.matched_count += 1
                    if e.matched_count >= max(1, e.sample_count):
                        e.nextwake = e.first_match_clock + e.rest_ticks
                        e.homing = False
                        if e.trsync_oid is not None:
                            self._trsync_do_trigger(
                                e.trsync_oid, e.trigger_reason, cur
                            )
                    else:
                        e.next_poll_clock = cur + max(1, e.sample_ticks)
                else:
                    e.matched_count = 0
                    e.next_poll_clock = cur + max(1, e.rest_ticks)

            # 5. Evaluate trsync periodic reports & timeouts
            for ts in self.trsyncs.values():
                if not ts.can_trigger:
                    continue
                if ts.has_timeout and cur >= ts.expire_clock:
                    self._trsync_do_trigger(ts.oid, ts.expire_reason, cur)
                    continue
                if ts.report_ticks > 0 and cur >= ts.next_report_clock:
                    while ts.next_report_clock <= cur:
                        ts.next_report_clock += ts.report_ticks
                    self._send_response(
                        "trsync_state",
                        oid=ts.oid,
                        can_trigger=1,
                        trigger_reason=0,
                        clock=cur & 0xFFFFFFFF,
                    )

            # 6. Sample & stream ADXL345 / LIS2DW bulk packets
            for oid, dev in self.adxls.items():
                if not dev.active:
                    continue
                period = max(1, int(round(self.clock_freq_hz / float(dev.data_rate_hz))))
                while dev.next_sample_clock <= cur:
                    dev.next_sample_clock += period
                    accel = self.plant.sample_accelerometer_mm_s2(noise_rms=dev.noise_mm_s2_rms)
                    dev.pending_bytes.extend(dev.pack_sample_5bytes(accel))
                    dev.total_samples += 1
                    blk = ADXL345_SAMPLES_PER_BLOCK * ADXL345_BYTES_PER_SAMPLE
                    if len(dev.pending_bytes) >= blk:
                        chunk_bytes = bytes(dev.pending_bytes[:blk])
                        del dev.pending_bytes[:blk]
                        self._send_response(
                            "sensor_bulk_data",
                            oid=oid,
                            sequence=dev.sequence & 0xFFFF,
                            data=chunk_bytes,
                        )
                        dev.sequence = (dev.sequence + 1) & 0xFFFF

            for oid, dev in self.lis2dws.items():
                if not dev.active:
                    continue
                period = max(1, int(round(self.clock_freq_hz / float(dev.data_rate_hz))))
                while dev.next_sample_clock <= cur:
                    dev.next_sample_clock += period
                    accel = self.plant.sample_accelerometer_mm_s2(noise_rms=dev.noise_mm_s2_rms)
                    dev.pending_bytes.extend(dev.pack_sample_6bytes(accel))
                    dev.total_samples += 1
                    blk = LIS2DW_SAMPLES_PER_BLOCK * LIS2DW_BYTES_PER_SAMPLE
                    if len(dev.pending_bytes) >= blk:
                        chunk_bytes = bytes(dev.pending_bytes[:blk])
                        del dev.pending_bytes[:blk]
                        self._send_response(
                            "sensor_bulk_data",
                            oid=oid,
                            sequence=dev.sequence & 0xFFFF,
                            data=chunk_bytes,
                        )
                        dev.sequence = (dev.sequence + 1) & 0xFFFF

            # 7. Sample & stream HX71x load-cell + load_cell_probe trigger check
            for oid, lc in self.hx71xs.items():
                if not lc.active:
                    continue
                period = max(1, int(round(self.clock_freq_hz / max(lc.sample_rate_hz, 1.0))))
                while lc.next_sample_clock <= cur:
                    lc.next_sample_clock += period
                    force_n = self.plant.current_contact_force_n(lc.probe_z_offset_mm)
                    counts = lc.compute_counts(force_n, self.plant.rng)
                    lc.pending_bytes.extend(struct.pack("<i", counts))
                    lc.total_samples += 1
                    if lc.load_cell_probe_oid is not None:
                        self._load_cell_probe_report(lc.load_cell_probe_oid, counts, cur)
                    if len(lc.pending_bytes) >= 48:
                        chunk_bytes = bytes(lc.pending_bytes[:48])
                        del lc.pending_bytes[:48]
                        self._send_response(
                            "sensor_bulk_data",
                            oid=oid,
                            sequence=lc.sequence & 0xFFFF,
                            data=chunk_bytes,
                        )
                        lc.sequence = (lc.sequence + 1) & 0xFFFF

            # 8. Analog-in ADC reports (thermistors)
            for adc in self.analogs.values():
                if not adc.active or cur < adc.next_clock:
                    continue
                self.plant.force_step_thermal()
                ch = self.plant.thermistor_by_pin.get(adc.pin)
                if ch is not None:
                    val = ch.read_adc_raw_sum(sample_count=adc.sample_count, rng=self.plant.rng)
                else:
                    val = 2048 * max(1, adc.sample_count)
                if adc.range_check_count > 0:
                    if adc.min_value <= val <= adc.max_value:
                        adc.invalid_count = 0
                    else:
                        adc.invalid_count += 1
                        if adc.invalid_count >= adc.range_check_count:
                            adc.invalid_count = 0
                            self._trigger_shutdown("ADC out of range")
                adc.next_clock += max(1, adc.rest_ticks)
                self._send_response(
                    "analog_in_state",
                    oid=adc.oid,
                    next_clock=adc.next_clock & 0xFFFFFFFF,
                    value=val & 0xFFFF,
                )

            # 9. TMC4671 sync tick advancement
            for sync in self.tmc4671_syncs.values():
                if not sync.active:
                    continue
                while sync.next_tick_clock <= cur:
                    sync.next_tick_clock += max(1, sync.rest_ticks)
                    if sync.paused:
                        sync.paused_count += 1
                        sync.pause_ticks += 1
                        for table in sync.tables:
                            table.previous = None
                        if sync.pause_ticks * sync.rest_ticks >= self.seconds_to_ticks(0.05):
                            sync.paused = False
                        continue
                    sync.cycle_count += 1
                    ldr_spi = self.spis.get(sync.leader_spi_oid)
                    flw_spi = self.spis.get(sync.follower_spi_oid)
                    ldr_drv = (
                        self.plant.lookup_pin(self.plant.tmc4671_by_cs_pin, self.name, ldr_spi.cs_pin)
                        if (ldr_spi and ldr_spi.cs_pin)
                        else None
                    )
                    flw_drv = (
                        self.plant.lookup_pin(self.plant.tmc4671_by_cs_pin, self.name, flw_spi.cs_pin)
                        if (flw_spi and flw_spi.cs_pin)
                        else None
                    )
                    drivers = (ldr_drv, flw_drv)
                    targets = [d.read_reg(0x68) if d else 0 for d in drivers]
                    sync.last_leader_value, sync.last_follower_value = (
                        d.read_reg(0x64) if d else 0 for d in drivers
                    )
                    modes = [d.read_reg(0x63) & 255 if d else 0 for d in drivers]
                    for motor, drv in enumerate(drivers):
                        src = motor if sync.sync_mode == 2 else 0
                        if motor == 1 and sync.sync_mode == 1 and not sync.dual_seen:
                            vel, torque = sync.tables[0].output
                        else:
                            vel, torque = sync.tables[motor].step(sync, motor, targets[src], modes[src])
                        if drv is not None and sync.ff_table_enable[motor]:
                            drv.write_reg(0x67, vel & 0xffffffff)
                            drv.write_reg(0x65, (torque & 0xffff) << 16)
                    sync.last_vel_ff, sync.last_torque_ff = sync.tables[0].output
                    if sync.sync_mode == 1 and sync.tables[0].valid == 2 and flw_drv:
                        flw_drv.write_reg(0x68, (targets[0] + sync.pos_offset + sync.trim_counts) & 0xffffffff)

            # 10. Periodic MCU stats (every 5.0 s virtual time)
            stats_period = self.seconds_to_ticks(5.0)
            if cur - self._last_stats_clock >= stats_period:
                self._last_stats_clock = cur
                self._send_response("stats", count=100, sum=5000, sumsq=1000)

    def _trsync_do_trigger(self, trsync_oid: int, reason: int, trigger_clock: int) -> None:
        ts = self.trsyncs.get(trsync_oid)
        if ts is None or not ts.can_trigger:
            return
        ts.can_trigger = False
        ts.trigger_reason = int(reason)
        ts.has_timeout = False
        for s_oid in ts.stepper_oids:
            st = self.steppers.get(s_oid)
            if st is not None:
                st.stop_at(trigger_clock)
                if st.role is not None:
                    self.plant.update_stepper_steps(st.role, st.position, 0.0)
        ts.stepper_oids.clear()
        self._send_response(
            "trsync_state",
            oid=ts.oid,
            can_trigger=0,
            trigger_reason=ts.trigger_reason,
            clock=trigger_clock & 0xFFFFFFFF,
        )

    def _load_cell_probe_report(self, lcp_oid: int, counts: int, cur_clock: int) -> None:
        lcp = self.load_cell_probes.get(lcp_oid)
        if lcp is None or not lcp.homing or lcp.homing_triggered:
            return
        if cur_clock < lcp.homing_start_clock:
            return
        if counts <= lcp.safety_counts_min or counts >= lcp.safety_counts_max:
            if lcp.trsync_oid is not None:
                self._trsync_do_trigger(lcp.trsync_oid, lcp.error_reason, cur_clock)
            return
        delta = counts - lcp.tare_counts
        raw_grams_q15 = (delta * lcp.grams_per_count_q2) >> 14
        sf = self.sos_filters.get(lcp.sos_filter_oid)
        filtered = sf.apply(raw_grams_q15) if sf is not None else raw_grams_q15
        if abs(filtered) >= (lcp.trigger_grams << 15):
            lcp.homing_triggered = True
            lcp.trigger_ticks = cur_clock & 0xFFFFFFFF
            if lcp.trsync_oid is not None:
                self._trsync_do_trigger(lcp.trsync_oid, lcp.trigger_reason, cur_clock)

    # -- Command Dispatcher --------------------------------------------------

    def _reset_tables(self, sync: _McuTmc4671SyncState, *, start: bool = False) -> None:
        sync.tables = [_VirtualTable(), _VirtualTable()]
        sync.ff_table_polarity = [sync.ff_polarity_cfg] * 2
        # Firmware flushes entries at stop and reconfiguration, retaining
        # the completed run's counters until the next SYNC_START.
        if start:
            sync.ff_table_applied = [0, 0]
            sync.ff_table_underruns = [0, 0]
            sync.ff_table_rejected = [0, 0]
        sync.dual_seen = False
        sync.last_vel_ff = sync.last_torque_ff = 0
        for q, oid in zip(sync.ff_queues, (sync.leader_spi_oid, sync.follower_spi_oid)):
            q.clear()
            spi = self.spis.get(oid)
            if spi and spi.cs_pin:
                drv = self.plant.lookup_pin(self.plant.tmc4671_by_cs_pin, self.name, spi.cs_pin)
                if drv:
                    drv.write_reg(0x65, 0)
                    drv.write_reg(0x67, 0)

    def _dispatch_command(self, name: str, p: dict[str, Any]) -> None:
        self.command_counts[name] += 1

        # Commands allowed while shutdown
        if name == "identify":
            offset = int(p["offset"])
            count = int(p["count"])
            zdata = self.codec.identify_zlib_bytes
            chunk = b"" if offset >= len(zdata) else zdata[offset : offset + count]
            self._send_response("identify_response", offset=offset, data=chunk)
            return
        if name == "get_clock":
            self._send_response("clock", clock=self._clock64 & 0xFFFFFFFF)
            return
        if name == "get_uptime":
            self._send_response(
                "uptime",
                high=(self._clock64 >> 32) & 0xFFFFFFFF,
                clock=self._clock64 & 0xFFFFFFFF,
            )
            return
        if name == "get_config":
            self._send_response(
                "config",
                is_config=1 if self.is_configured else 0,
                crc=self.config_crc & 0xFFFFFFFF,
                is_shutdown=1 if self.is_shutdown else 0,
                move_count=self.move_count,
            )
            return
        if name == "emergency_stop":
            self._trigger_shutdown("Command request")
            return
        if name == "clear_shutdown":
            self.is_shutdown = False
            self.shutdown_reason = ""
            return
        if name in ("config_reset", "reset"):
            self.is_shutdown = False
            self.is_configured = False
            self.config_crc = 0
            self.move_count = 0
            self.steppers.clear()
            self.pwms.clear()
            self.endstops.clear()
            self.trsyncs.clear()
            self.analogs.clear()
            self.spis.clear()
            self.tmcuarts.clear()
            self.adxls.clear()
            self.lis2dws.clear()
            self.hx71xs.clear()
            self.sos_filters.clear()
            self.load_cell_probes.clear()
            self.tmc4671_syncs.clear()
            self.buttons.clear()
            return

        if self.is_shutdown:
            ssid = self.codec.static_strings.get(self.shutdown_reason, 1)
            self._send_response("is_shutdown", static_string_id=ssid)
            return

        # Configuration lifecycle
        if name == "allocate_oids":
            self.oid_count = int(p["count"])
            return
        if name == "finalize_config":
            self.is_configured = True
            self.config_crc = int(p["crc"]) & 0xFFFFFFFF
            self.move_count = 1024
            return

        # Steppers
        if name == "config_stepper":
            oid = int(p["oid"])
            spin = _canonical_pin_name(p["step_pin"]) or str(p["step_pin"])
            dpin = _canonical_pin_name(p["dir_pin"]) or str(p["dir_pin"])
            cfg = self.plant.lookup_pin(self.plant.stepper_by_pin, self.name, spin)
            role = cfg.role if cfg is not None else None
            self.steppers[oid] = _McuStepperState(
                oid=oid, step_pin=spin, dir_pin=dpin, role=role
            )
            return
        if name == "set_next_step_dir":
            st = self.steppers.get(int(p["oid"]))
            if st is not None:
                st.next_dir = 1 if int(p["dir"]) else 0
            return
        if name == "reset_step_clock":
            st = self.steppers.get(int(p["oid"]))
            if st is not None:
                raw_clk = int(p["clock"]) & 0xFFFFFFFF
                st.need_reset = False
                st.next_step_time_32 = raw_clk
                st.last_step_clock = 0 if raw_clk == 0 else self.clock32_to_clock64(raw_clk)
            return
        if name in ("queue_step", "queue_step_hp"):
            st = self.steppers.get(int(p["oid"]))
            if st is None:
                return
            if st.need_reset and not st.pending_chunks:
                return
            count = int(p["count"])
            if count <= 0:
                return
            is_hp = name == "queue_step_hp"
            interval = int(p["interval"])
            add = int(p["add"])
            add2 = int(p["add2"]) if is_hp else 0
            shift = int(p["shift"]) if is_hp else 0
            cum_ticks, _ = _expand_step_packet_ticks(
                interval=interval, count=count, add=add, add2=add2, shift=shift
            )
            cum_i64 = np.rint(cum_ticks).astype(np.int64)
            if st.pending_chunks:
                step_clocks = st.last_step_clock + cum_i64
            else:
                first_tick_32 = (st.next_step_time_32 + int(cum_i64[0])) & 0xFFFFFFFF
                first_clock64 = self.clock32_to_clock64(first_tick_32)
                step_clocks = first_clock64 + (cum_i64 - cum_i64[0])
            st.last_step_clock = int(step_clocks[-1])
            st.next_step_time_32 = st.last_step_clock & 0xFFFFFFFF
            sign = 1 if st.next_dir else -1
            st.pending_chunks.append([step_clocks, 0, sign])
            return
        if name == "stepper_get_position":
            oid = int(p["oid"])
            st = self.steppers.get(oid)
            pos = st.position if st is not None else 0
            self._send_response("stepper_position", oid=oid, pos=pos)
            return
        if name == "stepper_zero_awd_position":
            st = self.steppers.get(int(p["oid"]))
            if st is not None:
                st.awd_abs_target = 0
            return
        if name == "stepper_stop_on_trigger":
            s_oid = int(p["oid"])
            ts_oid = int(p["trsync_oid"])
            ts = self.trsyncs.get(ts_oid)
            if ts is not None and s_oid not in ts.stepper_oids:
                ts.stepper_oids.append(s_oid)
            return

        # Digital out & PWM (heaters, fans, BLTouch servo, stepper enable pins)
        if name == "config_digital_out":
            oid = int(p["oid"])
            pin = _canonical_pin_name(p["pin"]) or str(p["pin"])
            val = int(p["value"])
            self.pwms[oid] = _McuDigitalPwmState(
                oid=oid,
                pin=pin,
                is_hw_pwm=False,
                value=val,
                default_value=int(p["default_value"]),
                max_duration=int(p["max_duration"]),
            )
            self.plant.set_pwm_duty(pin, 1.0 if val else 0.0)
            return
        if name == "set_digital_out_pwm_cycle":
            pwm = self.pwms.get(int(p["oid"]))
            if pwm is not None:
                pwm.cycle_ticks = int(p["cycle_ticks"])
            return
        if name == "update_digital_out":
            pwm = self.pwms.get(int(p["oid"]))
            if pwm is not None:
                val = int(p["value"])
                pwm.value = val
                self.plant.set_pwm_duty(pwm.pin, 1.0 if val else 0.0)
            return
        if name == "set_digital_out":
            pin = _canonical_pin_name(p["pin"]) or str(p["pin"])
            self.plant.set_pwm_duty(pin, 1.0 if int(p["value"]) else 0.0)
            return
        if name == "queue_digital_out":
            pwm = self.pwms.get(int(p["oid"]))
            if pwm is not None:
                clk64 = self.clock32_to_clock64(int(p["clock"]))
                on_ticks = int(p["on_ticks"])
                if pwm.cycle_ticks > 0:
                    duty = max(0.0, min(1.0, on_ticks / float(pwm.cycle_ticks)))
                    pulse_s = on_ticks / float(self.clock_freq_hz)
                else:
                    duty = 1.0 if on_ticks else 0.0
                    pulse_s = 0.0
                if clk64 <= self._clock64:
                    self.plant.set_pwm_duty(pwm.pin, duty, pulse_width_s=pulse_s)
                else:
                    pwm.pending.append((clk64, duty, pulse_s))
            return
        if name == "config_pwm_out":
            oid = int(p["oid"])
            pin = _canonical_pin_name(p["pin"]) or str(p["pin"])
            val = int(p["value"])
            self.pwms[oid] = _McuDigitalPwmState(
                oid=oid,
                pin=pin,
                is_hw_pwm=True,
                cycle_ticks=int(p["cycle_ticks"]),
                pwm_max=self.pwm_max,
                value=val,
                default_value=int(p["default_value"]),
                max_duration=int(p["max_duration"]),
            )
            duty = val / float(max(self.pwm_max, 1))
            self.plant.set_pwm_duty(pin, duty)
            return
        if name == "queue_pwm_out":
            pwm = self.pwms.get(int(p["oid"]))
            if pwm is not None:
                clk64 = self.clock32_to_clock64(int(p["clock"]))
                val = int(p["value"])
                duty = max(0.0, min(1.0, val / float(max(pwm.pwm_max, 1))))
                pulse_s = duty * (pwm.cycle_ticks / float(self.clock_freq_hz)) if pwm.cycle_ticks > 0 else 0.0
                if clk64 <= self._clock64:
                    self.plant.set_pwm_duty(pwm.pin, duty, pulse_width_s=pulse_s)
                else:
                    pwm.pending.append((clk64, duty, pulse_s))
            return

        # Endstops & Trsync
        if name == "config_endstop":
            oid = int(p["oid"])
            pin = _canonical_pin_name(p["pin"]) or str(p["pin"])
            self.endstops[oid] = _McuEndstopState(oid=oid, pin=pin, pull_up=int(p["pull_up"]))
            return
        if name == "endstop_home":
            e = self.endstops.get(int(p["oid"]))
            if e is None:
                return
            sample_count = int(p["sample_count"])
            if sample_count == 0:
                e.homing = False
                e.trsync_oid = None
                return
            e.homing = True
            e.next_poll_clock = self.clock32_to_clock64(int(p["clock"]))
            e.sample_ticks = int(p["sample_ticks"])
            e.sample_count = sample_count
            e.rest_ticks = max(1, int(p["rest_ticks"]))
            e.expected_pin_value = 1 if int(p["pin_value"]) else 0
            e.trsync_oid = int(p["trsync_oid"])
            e.trigger_reason = int(p["trigger_reason"])
            e.matched_count = 0
            return
        if name == "endstop_query_state":
            oid = int(p["oid"])
            e = self.endstops.get(oid)
            if e is None:
                self._send_response("endstop_state", oid=oid, homing=0, next_clock=0, pin_value=0)
                return
            val = self.plant.read_endstop_pin_value(e.pin, mcu_name=self.name)
            self._send_response(
                "endstop_state",
                oid=oid,
                homing=1 if e.homing else 0,
                next_clock=e.nextwake & 0xFFFFFFFF,
                pin_value=val,
            )
            return
        if name == "config_trsync":
            oid = int(p["oid"])
            self.trsyncs[oid] = _McuTrsyncState(oid=oid)
            return
        if name == "trsync_start":
            ts = self.trsyncs.get(int(p["oid"]))
            if ts is None:
                return
            ts.stepper_oids.clear()
            ts.trigger_reason = 0
            ts.has_timeout = False
            ts.report_ticks = int(p["report_ticks"])
            ts.expire_reason = int(p["expire_reason"])
            if ts.report_ticks == 0 and ts.expire_reason == 0:
                # Restart/disable form (`on_restart=True`)
                ts.can_trigger = False
            else:
                ts.can_trigger = True
                ts.next_report_clock = self.clock32_to_clock64(int(p["report_clock"]))
            return
        if name == "trsync_set_timeout":
            ts = self.trsyncs.get(int(p["oid"]))
            if ts is not None and ts.can_trigger:
                ts.expire_clock = self.clock32_to_clock64(int(p["clock"]))
                ts.has_timeout = True
            return
        if name == "trsync_trigger":
            oid = int(p["oid"])
            ts = self.trsyncs.get(oid)
            if ts is None:
                self._send_response("trsync_state", oid=oid, can_trigger=0, trigger_reason=int(p["reason"]), clock=0)
                return
            if ts.can_trigger:
                self._trsync_do_trigger(oid, int(p["reason"]), self._clock64)
            else:
                ts.has_timeout = False
                self._send_response(
                    "trsync_state",
                    oid=oid,
                    can_trigger=0,
                    trigger_reason=ts.trigger_reason,
                    clock=0,
                )
            return

        # Analog In (Thermistors)
        if name == "config_analog_in":
            oid = int(p["oid"])
            pin = _canonical_pin_name(p["pin"]) or str(p["pin"])
            self.analogs[oid] = _McuAnalogInState(oid=oid, pin=pin)
            return
        if name == "query_analog_in":
            adc = self.analogs.get(int(p["oid"]))
            if adc is None:
                return
            sc = int(p["sample_count"])
            if sc == 0:
                adc.active = False
                return
            adc.active = True
            adc.next_clock = self.clock32_to_clock64(int(p["clock"]))
            adc.sample_ticks = int(p["sample_ticks"])
            adc.sample_count = sc
            adc.rest_ticks = max(1, int(p["rest_ticks"]))
            adc.min_value = int(p["min_value"])
            adc.max_value = int(p["max_value"])
            adc.range_check_count = int(p["range_check_count"])
            adc.invalid_count = 0
            return

        # SPI Bus & Devices (ADXL345, LIS2DW, TMC5160, TMC4671)
        if name == "config_spi":
            oid = int(p["oid"])
            cs_pin = _canonical_pin_name(p["pin"]) or str(p["pin"])
            self.spis[oid] = _McuSpiState(
                oid=oid, cs_pin=cs_pin, cs_active_high=int(p["cs_active_high"])
            )
            return
        if name == "config_spi_without_cs":
            oid = int(p["oid"])
            self.spis[oid] = _McuSpiState(oid=oid, cs_pin=None)
            return
        if name == "spi_set_bus":
            spi = self.spis.get(int(p["oid"]))
            if spi is not None:
                spi.spi_bus = int(p["spi_bus"])
                spi.mode = int(p["mode"])
                spi.rate = int(p["rate"])
            return
        if name in ("spi_set_sw_bus", "config_spi_shutdown"):
            return
        if name in ("spi_transfer", "spi_send", "spi_transfer_tmc4671"):
            oid = int(p["oid"])
            tx = (bytes([int(p["reg"]) & 127, 0, 0, 0, 0])
                  if name == "spi_transfer_tmc4671" else bytes(p["data"]))
            rx = self._route_spi(oid, tx)
            if name != "spi_send":
                self._send_response("spi_transfer_response", oid=oid, response=rx)
            return

        # Bulk Accelerometers (ADXL345 / LIS2DW)
        if name == "config_adxl345":
            oid = int(p["oid"])
            spi_oid = int(p["spi_oid"])
            spi = self.spis.get(spi_oid)
            cs_pin = spi.cs_pin if spi and spi.cs_pin else f"SPI_{spi_oid}"
            dev = self.plant.adxl_by_cs_pin.get(cs_pin)
            if dev is None:
                dev = VirtualADXL345(cs_pin=cs_pin)
                self.plant.register_adxl345(dev)
            dev.oid = oid
            dev.spi_oid = spi_oid
            self.adxls[oid] = dev
            return
        if name == "query_adxl345":
            dev = self.adxls.get(int(p["oid"]))
            if dev is None:
                return
            rest_ticks = int(p["rest_ticks"])
            if rest_ticks == 0:
                dev.active = False
            else:
                dev.active = True
                dev.sequence = 0
                dev.possible_overflows = 0
                dev.pending_bytes.clear()
                dev.total_samples = 0
                dev.start_clock = self._clock64
                period = max(1, int(round(self.clock_freq_hz / float(dev.data_rate_hz))))
                dev.next_sample_clock = self._clock64 + period
            return
        if name == "query_adxl345_status":
            oid = int(p["oid"])
            dev = self.adxls.get(oid)
            if dev is None:
                return
            q_ticks = max(1, self.clock_freq_hz // 1_000_000)
            self._send_response(
                "sensor_bulk_status",
                oid=oid,
                clock=self._clock64 & 0xFFFFFFFF,
                query_ticks=q_ticks,
                next_sequence=dev.sequence & 0xFFFF,
                buffered=len(dev.pending_bytes),
                possible_overflows=dev.possible_overflows & 0xFFFF,
            )
            return
        if name == "config_lis2dw":
            oid = int(p["oid"])
            bus_oid = int(p["bus_oid"])
            spi = self.spis.get(bus_oid)
            cs_pin = spi.cs_pin if spi and spi.cs_pin else f"SPI_{bus_oid}"
            dev = self.plant.lis2dw_by_cs_pin.get(cs_pin)
            if dev is None:
                dev = VirtualLIS2DW(cs_pin=cs_pin)
                self.plant.register_lis2dw(dev)
            dev.oid = oid
            dev.spi_oid = bus_oid
            self.lis2dws[oid] = dev
            return
        if name == "query_lis2dw":
            dev = self.lis2dws.get(int(p["oid"]))
            if dev is None:
                return
            rest_ticks = int(p["rest_ticks"])
            if rest_ticks == 0:
                dev.active = False
            else:
                dev.active = True
                dev.sequence = 0
                dev.possible_overflows = 0
                dev.pending_bytes.clear()
                dev.total_samples = 0
                dev.start_clock = self._clock64
                period = max(1, int(round(self.clock_freq_hz / float(dev.data_rate_hz))))
                dev.next_sample_clock = self._clock64 + period
            return
        if name == "query_lis2dw_status":
            oid = int(p["oid"])
            dev = self.lis2dws.get(oid)
            if dev is None:
                return
            q_ticks = max(1, self.clock_freq_hz // 1_000_000)
            self._send_response(
                "sensor_bulk_status",
                oid=oid,
                clock=self._clock64 & 0xFFFFFFFF,
                query_ticks=q_ticks,
                next_sequence=dev.sequence & 0xFFFF,
                buffered=len(dev.pending_bytes),
                possible_overflows=dev.possible_overflows & 0xFFFF,
            )
            return

        # TMC Single-Wire UART (TMC2209)
        if name == "config_tmcuart":
            oid = int(p["oid"])
            rx_pin = _canonical_pin_name(p["rx_pin"]) or str(p["rx_pin"])
            tx_pin = _canonical_pin_name(p["tx_pin"]) or str(p["tx_pin"])
            self.tmcuarts[oid] = _McuTmcUartState(
                oid=oid,
                rx_pin=rx_pin,
                tx_pin=tx_pin,
                pull_up=int(p["pull_up"]),
                bit_time=int(p["bit_time"]),
            )
            return
        if name == "tmcuart_send":
            oid = int(p["oid"])
            uart = self.tmcuarts.get(oid)
            write_bits = bytes(p["write"])
            read_len = int(p["read"])
            reply = b""
            if uart is not None:
                for (u_pin, _addr), drv in self.plant.tmc2209_by_uart.items():
                    if u_pin in (uart.rx_pin, uart.tx_pin):
                        res = drv.handle_uart_datagram(write_bits, read_len)
                        if res:
                            reply = res
                            break
            self._send_response("tmcuart_response", oid=oid, read=reply)
            return

        # HX711/HX717 + SOS Filter + Load Cell Probe
        if name == "config_hx71x":
            oid = int(p["oid"])
            dout_pin = _canonical_pin_name(p["dout_pin"]) or str(p["dout_pin"])
            sclk_pin = _canonical_pin_name(p["sclk_pin"]) or str(p["sclk_pin"])
            lc = self.plant.load_cell
            if lc is None:
                lc = VirtualLoadCell(dout_pin=dout_pin, sclk_pin=sclk_pin)
                self.plant.register_load_cell(lc)
            lc.oid = oid
            self.hx71xs[oid] = lc
            return
        if name == "hx71x_attach_load_cell_probe":
            lc = self.hx71xs.get(int(p["oid"]))
            if lc is not None:
                lc.load_cell_probe_oid = int(p["load_cell_probe_oid"])
            return
        if name == "query_hx71x":
            lc = self.hx71xs.get(int(p["oid"]))
            if lc is None:
                return
            rest_ticks = int(p["rest_ticks"])
            if rest_ticks == 0:
                lc.active = False
            else:
                lc.active = True
                lc.sequence = 0
                lc.possible_overflows = 0
                lc.pending_bytes.clear()
                lc.total_samples = 0
                lc.start_clock = self._clock64
                period = max(1, int(round(self.clock_freq_hz / max(lc.sample_rate_hz, 1.0))))
                lc.next_sample_clock = self._clock64 + period
            return
        if name == "query_hx71x_status":
            oid = int(p["oid"])
            lc = self.hx71xs.get(oid)
            if lc is None:
                return
            self._send_response(
                "sensor_bulk_status",
                oid=oid,
                clock=self._clock64 & 0xFFFFFFFF,
                query_ticks=100,
                next_sequence=lc.sequence & 0xFFFF,
                buffered=len(lc.pending_bytes),
                possible_overflows=lc.possible_overflows & 0xFFFF,
            )
            return
        if name == "config_sos_filter":
            oid = int(p["oid"])
            ms = int(p["max_sections"])
            self.sos_filters[oid] = _McuSosFilterState(
                oid=oid,
                max_sections=ms,
                coeffs=[[0, 0, 0, 0, 0] for _ in range(ms)],
                states=[[0, 0] for _ in range(ms)],
            )
            return
        if name == "sos_filter_set_section":
            sf = self.sos_filters.get(int(p["oid"]))
            if sf is not None:
                idx = int(p["section_idx"])
                if 0 <= idx < sf.max_sections:
                    sf.coeffs[idx] = [
                        int(p["sos0"]),
                        int(p["sos1"]),
                        int(p["sos2"]),
                        int(p["sos3"]),
                        int(p["sos4"]),
                    ]
                    sf.is_active = False
            return
        if name == "sos_filter_set_state":
            sf = self.sos_filters.get(int(p["oid"]))
            if sf is not None:
                idx = int(p["section_idx"])
                if 0 <= idx < sf.max_sections:
                    sf.states[idx] = [int(p["state0"]), int(p["state1"])]
                    sf.is_active = False
            return
        if name == "sos_filter_set_active":
            sf = self.sos_filters.get(int(p["oid"]))
            if sf is not None:
                sf.n_sections = int(p["n_sections"])
                sf.coeff_frac_bits = 31 - int(p["coeff_int_bits"])
                sf.is_active = True
            return
        if name == "config_load_cell_probe":
            oid = int(p["oid"])
            self.load_cell_probes[oid] = _McuLoadCellProbeState(
                oid=oid, sos_filter_oid=int(p["sos_filter_oid"])
            )
            return
        if name == "load_cell_probe_set_range":
            lcp = self.load_cell_probes.get(int(p["oid"]))
            if lcp is not None:
                lcp.safety_counts_min = int(p["safety_counts_min"])
                lcp.safety_counts_max = int(p["safety_counts_max"])
                lcp.tare_counts = int(p["tare_counts"])
                lcp.trigger_grams = int(p["trigger_grams"])
                lcp.grams_per_count_q2 = int(p["grams_per_count"])
            return
        if name == "load_cell_probe_home":
            lcp = self.load_cell_probes.get(int(p["oid"]))
            if lcp is None:
                return
            if int(p["error_reason"]) == 0:
                lcp.homing = False
                lcp.homing_triggered = False
                lcp.trsync_oid = None
            else:
                lcp.homing = True
                lcp.homing_triggered = False
                lcp.trsync_oid = int(p["trsync_oid"])
                lcp.trigger_reason = int(p["trigger_reason"])
                lcp.error_reason = int(p["error_reason"])
                lcp.homing_start_clock = self.clock32_to_clock64(int(p["clock"]))
            return
        if name == "load_cell_probe_query_state":
            oid = int(p["oid"])
            lcp = self.load_cell_probes.get(oid)
            self._send_response(
                "load_cell_probe_state",
                oid=oid,
                is_homing_trigger=1 if (lcp and lcp.homing_triggered) else 0,
                trigger_ticks=lcp.trigger_ticks if lcp else 0,
            )
            return

        # TMC4671 AWD Sync Engine
        if name == "config_tmc4671_sync":
            oid = int(p["oid"])
            self.tmc4671_syncs[oid] = _McuTmc4671SyncState(
                oid=oid,
                leader_spi_oid=int(p["leader_spi_oid"]),
                follower_spi_oid=int(p["follower_spi_oid"]),
                traj_decim=int(p["traj_decim"]),
                sync_mode=int(p["sync_mode"]),
                eq_gain_q16=int(p["eq_gain_q16"]),
                eq_deadband=int(p["eq_deadband"]),
                max_trim=int(p["max_trim"]),
                slosh_gain_q8=int(p["slosh_gain_q8"]),
            )
            return
        if name == "tmc4671_sync_config_eq":
            sync = self.tmc4671_syncs.get(int(p["oid"]))
            if sync is not None:
                sync.eq_gain_q16 = int(p["eq_gain_q16"])
                sync.eq_deadband = int(p["eq_deadband"])
                sync.max_trim = int(p["max_trim"])
            return
        if name == "tmc4671_sync_config_ff":
            sync = self.tmc4671_syncs.get(int(p["oid"]))
            if sync:
                sync.ff_max_vel = max(0, int(p["max_vel"]))
                sync.ff_max_torque = min(32767, int(p["max_torque_lsb"]))
            return
        if name in (
            "tmc4671_sync_config_fw",
            "tmc4671_sync_config_recoil",
            "tmc4671_sync_config_guard",
        ):
            return
        if name == "tmc4671_sync_config_ff_table":
            sync = self.tmc4671_syncs.get(int(p["oid"]))
            if sync is not None:
                en = 1 if int(p["enable"]) else 0
                pol = int(p["polarity"])
                sync.ff_table_enable = [en, en]
                sync.ff_polarity_cfg = pol
                sync.ff_gap_ticks = max(1, int(p["max_gap_ticks"]))
                sync.ff_guard_ticks = int(p["guard_ticks"])
                sync.ff_min_delta = max(1, int(p["min_delta"]))
                self._reset_tables(sync)
            return
        if name == "tmc4671_sync_queue_ff":
            sync = self.tmc4671_syncs.get(int(p["oid"]))
            if sync is not None:
                m = int(p["motor"])
                if m not in (0, 1) or (m and sync.sync_mode == 0):
                    sync.ff_table_rejected[0] += 1
                    return
                clk64 = self.clock32_to_clock64(int(p["clock"]))
                q = sync.ff_queues[m]
                if len(q) >= 31 or (q and clk64 <= q[-1][0]):
                    sync.ff_table_rejected[m] += 1
                    return
                q.append((clk64, int(p["vel"]), int(p["torque"])))
                sync.dual_seen |= m == 1
            return
        if name == "tmc4671_sync_start":
            sync = self.tmc4671_syncs.get(int(p["oid"]))
            if sync is not None:
                self._reset_tables(sync, start=True)
                sync.active = True
                sync.paused = False
                sync.cycle_count = 0
                sync.overrun_count = 0
                sync.paused_count = 0
                sync.eq_frozen_count = 0
                sync.trim_counts = 0
                sync.pos_offset = int(p["pos_offset"])
                sync.rest_ticks = max(1, int(p["rest_ticks"]))
                sync.next_tick_clock = self.clock32_to_clock64(int(p["clock"]))
            return
        if name == "tmc4671_sync_stop":
            sync = self.tmc4671_syncs.get(int(p["oid"]))
            if sync is not None:
                sync.active = False
                sync.paused = False
                self._reset_tables(sync)
            return
        if name == "tmc4671_sync_pause":
            sync = self.tmc4671_syncs.get(int(p["oid"]))
            if sync is not None:
                sync.paused = True
                sync.pause_ticks = 0
            return
        if name == "tmc4671_sync_resume":
            sync = self.tmc4671_syncs.get(int(p["oid"]))
            if sync is not None:
                sync.paused = False
            return
        if name == "tmc4671_sync_status":
            oid = int(p["oid"])
            sync = self.tmc4671_syncs.get(oid)
            if sync is None:
                return
            self._send_response(
                "tmc4671_sync_status_response",
                oid=oid,
                cycle_count=sync.cycle_count & 0xFFFFFFFF,
                overrun_count=sync.overrun_count & 0xFFFFFFFF,
                paused_count=sync.paused_count & 0xFFFFFFFF,
                eq_frozen_count=sync.eq_frozen_count & 0xFFFFFFFF,
                last_leader_value=sync.last_leader_value & 0xFFFFFFFF,
                last_follower_value=sync.last_follower_value & 0xFFFFFFFF,
                trim_counts=sync.trim_counts,
                # Python emulation cannot measure H723 cycles.
                max_isr_cycles=0,
                last_isr_cycles=0,
                last_vel_ff=sync.last_vel_ff,
                last_torque_ff=sync.last_torque_ff,
            )
            return
        if name == "tmc4671_sync_ff_table_status":
            oid = int(p["oid"])
            motor = int(p["motor"])
            sync = self.tmc4671_syncs.get(oid)
            if sync is None or motor not in (0, 1):
                return
            self._send_response(
                "tmc4671_sync_ff_table_status_response",
                oid=oid,
                motor=motor,
                enable=sync.ff_table_enable[motor],
                queued=min(255, len(sync.ff_queues[motor])),
                polarity=sync.ff_table_polarity[motor],
                fault=int(sync.tables[motor].fault),
                applied=sync.ff_table_applied[motor] & 0xFFFFFFFF,
                underruns=sync.ff_table_underruns[motor] & 0xFFFFFFFF,
                rejected=sync.ff_table_rejected[motor] & 0xFFFFFFFF,
            )
            return

        # Buttons & I2C stubs (cleanly handled when referenced in configs)
        if name == "config_buttons":
            self.buttons[int(p["oid"])] = {"count": int(p["button_count"]), "pins": {}}
            return
        if name == "buttons_add":
            b = self.buttons.get(int(p["oid"]))
            if b is not None:
                b["pins"][int(p["pos"])] = _canonical_pin_name(p["pin"]) or str(p["pin"])
            return
        if name in ("buttons_query", "buttons_ack", "config_i2c", "i2c_set_bus", "i2c_write"):
            return
        if name == "i2c_read":
            oid = int(p["oid"])
            rlen = int(p["read_len"])
            self._send_response("i2c_read_response", oid=oid, response=bytes(rlen))
            return

    def _route_spi(self, spi_oid: int, tx_data: bytes) -> bytes:
        spi = self.spis.get(spi_oid)
        cs_pin = spi.cs_pin if spi is not None else None
        if cs_pin is not None:
            if cs_pin in self.plant.adxl_by_cs_pin:
                accel = self.plant.sample_accelerometer_mm_s2(noise_rms=0.0)
                return self.plant.adxl_by_cs_pin[cs_pin].handle_spi(tx_data, accel)
            if cs_pin in self.plant.lis2dw_by_cs_pin:
                accel = self.plant.sample_accelerometer_mm_s2(noise_rms=0.0)
                return self.plant.lis2dw_by_cs_pin[cs_pin].handle_spi(tx_data, accel)
            tmc4671_drv = self.plant.lookup_pin(self.plant.tmc4671_by_cs_pin, self.name, cs_pin)
            if tmc4671_drv is not None:
                return tmc4671_drv.handle_spi(tx_data)
            if cs_pin in self.plant.tmc5160_by_cs_pin:
                return self.plant.tmc5160_by_cs_pin[cs_pin].handle_spi(tx_data)
        return bytes(len(tx_data))


# ---------------------------------------------------------------------------
# Auto-Wiring Helper from `printer.cfg`
# ---------------------------------------------------------------------------


def bind_plant_from_printer_cfg(
    plant: VirtualPrinterPlant,
    cfg_text: str,
    *,
    initial_positions_mm: dict[str, float] | None = None,
    probe_kind: str = "probe_tap",
) -> VirtualPrinterPlant:
    """Parse a Klipper/Kalico ``printer.cfg`` and bind all pins onto ``plant``."""
    parser = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=("#", ";"))
    parser.read_string(cfg_text)

    if parser.has_section("printer") and parser.has_option("printer", "kinematics"):
        kin = parser.get("printer", "kinematics").strip().lower()
        # Thermal-only configurations intentionally omit all motion axes.
        if kin == "none":
            plant.kinematics = "none"
        elif kin in {"cartesian", "limited_cartesian", "corexy", "limited_corexy"}:
            plant.kinematics = kin.removeprefix("limited_")
        else:
            raise ValueError(f"Unsupported virtual MCU kinematics {kin!r}")

    init_pos = dict(initial_positions_mm or {})

    # 1. Steppers & endstops
    stepper_sections = [
        sec
        for sec in parser.sections()
        if sec.startswith("stepper_") or sec.startswith("kalico_follower_stepper ") or sec == "extruder"
    ]
    for sec in stepper_sections:
        if not parser.has_option(sec, "step_pin"):
            continue
        mcu_pfx, step_pin, _ = _parse_pin_spec(parser.get(sec, "step_pin"))
        if not step_pin:
            continue
        role_name = sec.split(None, 1)[1].strip() if sec.startswith("kalico_follower_stepper ") else sec
        dir_inv = False
        if parser.has_option(sec, "dir_pin"):
            _, _, dir_inv = _parse_pin_spec(parser.get(sec, "dir_pin"))
        rot_dist = parser.getfloat(sec, "rotation_distance", fallback=40.0)
        microsteps = parser.getint(sec, "microsteps", fallback=16)
        full_steps = parser.getint(sec, "full_steps_per_rotation", fallback=200)
        step_dist = rot_dist / float(max(microsteps * full_steps, 1))
        pos_min = parser.getfloat(sec, "position_min", fallback=None) if parser.has_option(sec, "position_min") else None
        pos_max = parser.getfloat(sec, "position_max", fallback=None) if parser.has_option(sec, "position_max") else None
        pos_endstop = parser.getfloat(sec, "position_endstop", fallback=0.0) if parser.has_option(sec, "position_endstop") else None

        # Choose sensible initial physical position away from endstop so G28 moves cleanly
        if role_name in init_pos:
            start_mm = float(init_pos[role_name])
        elif role_name in ("stepper_x", "stepper_x1"):
            start_mm = 100.0 if "corexy" in plant.kinematics else 50.0
        elif role_name in ("stepper_y", "stepper_y1"):
            start_mm = 0.0 if "corexy" in plant.kinematics else 50.0
        elif role_name.startswith("stepper_z"):
            start_mm = 15.0
        else:
            start_mm = 0.0

        plant.register_stepper(
            StepperChannelConfig(
                role=role_name,
                step_pin=step_pin,
                step_distance_mm=step_dist,
                dir_invert=dir_inv,
                initial_pos_mm=start_mm,
                min_pos_mm=pos_min,
                max_pos_mm=pos_max,
                mcu_name=mcu_pfx or "mcu",
            )
        )

        # Register physical endstop if present and not virtual probe endstop
        if parser.has_option(sec, "endstop_pin"):
            raw_ep = parser.get(sec, "endstop_pin").strip()
            if not raw_ep.startswith("probe:") and "virtual_endstop" not in raw_ep:
                ep_mcu, ep_pin, ep_inv = _parse_pin_spec(raw_ep)
                if ep_pin and pos_endstop is not None:
                    axis = "x" if "x" in role_name else ("y" if "y" in role_name else "z")
                    is_max = pos_max is not None and abs(pos_endstop - pos_max) < 1.0 and pos_endstop > 1.0
                    plant.register_endstop(
                        VirtualEndstopConfig(
                            pin=ep_pin,
                            kind="axis_max" if is_max else "axis_min",
                            axis=axis,
                            trigger_pos_mm=float(pos_endstop),
                            invert_pin=ep_inv,
                            mcu_name=ep_mcu or "mcu",
                        )
                    )

    # 2. Heaters & thermistors & fan
    for hsec, channel in (("extruder", plant.hotend_thermal), ("heater_bed", plant.bed_thermal)):
        if parser.has_section(hsec) and parser.has_option(hsec, "heater_pin") and parser.has_option(hsec, "sensor_pin"):
            _, h_pin, _ = _parse_pin_spec(parser.get(hsec, "heater_pin"))
            _, s_pin, _ = _parse_pin_spec(parser.get(hsec, "sensor_pin"))
            s_type = parser.get(hsec, "sensor_type", fallback="Generic 3950").strip()
            pullup = parser.getfloat(hsec, "pullup_resistor", fallback=4700.0)
            inline_r = parser.getfloat(hsec, "inline_resistor", fallback=0.0)
            channel.thermistor = VirtualThermistor(
                s_type, pullup_resistor_ohm=pullup, inline_resistor_ohm=inline_r
            )
            if h_pin and s_pin:
                plant.register_heater(h_pin, s_pin, channel)

    for fan_sec in ("fan", "fan_generic part_fan", "fan_generic cpap"):
        if parser.has_section(fan_sec) and parser.has_option(fan_sec, "pin"):
            _, f_pin, _ = _parse_pin_spec(parser.get(fan_sec, "pin"))
            if f_pin:
                plant.register_part_fan(f_pin)

    # 3. Probe / BLTouch
    if parser.has_section("probe") and parser.has_option("probe", "pin"):
        if probe_kind not in ("probe_tap", "probe_beacon"):
            raise ValueError("Use probe_tap or probe_beacon for [probe], or configure [bltouch] separately")
        _, p_pin, p_inv = _parse_pin_spec(parser.get("probe", "pin"))
        if p_pin:
            plant.register_endstop(
                VirtualEndstopConfig(
                    pin=p_pin,
                    kind=probe_kind,
                    axis="z",
                    invert_pin=p_inv,
                    probe_offset_x_mm=parser.getfloat("probe", "x_offset", fallback=0.0),
                    probe_offset_y_mm=parser.getfloat("probe", "y_offset", fallback=0.0),
                    probe_z_offset_mm=parser.getfloat("probe", "z_offset", fallback=0.0),
                )
            )
    if parser.has_section("bltouch") and parser.has_option("bltouch", "sensor_pin"):
        _, s_pin, s_inv = _parse_pin_spec(parser.get("bltouch", "sensor_pin"))
        _, c_pin, _ = _parse_pin_spec(parser.get("bltouch", "control_pin", fallback=""))
        if s_pin:
            plant.register_endstop(
                VirtualEndstopConfig(
                    pin=s_pin,
                    kind="probe_bltouch",
                    axis="z",
                    invert_pin=s_inv,
                    probe_offset_x_mm=parser.getfloat("bltouch", "x_offset", fallback=0.0),
                    probe_offset_y_mm=parser.getfloat("bltouch", "y_offset", fallback=0.0),
                    probe_z_offset_mm=parser.getfloat("bltouch", "z_offset", fallback=0.0),
                    bltouch_control_pin=c_pin,
                )
            )

    # 4. Accelerometers (ADXL345 / LIS2DW)
    for sec in parser.sections():
        if sec == "adxl345" or sec.startswith("adxl345 "):
            if parser.has_option(sec, "cs_pin"):
                _, cs_pin, _ = _parse_pin_spec(parser.get(sec, "cs_pin"))
                if cs_pin and cs_pin not in plant.adxl_by_cs_pin:
                    rate = parser.getint(sec, "rate", fallback=3200)
                    plant.register_adxl345(VirtualADXL345(cs_pin=cs_pin, data_rate_hz=rate))
        elif sec == "lis2dw" or sec.startswith("lis2dw "):
            if parser.has_option(sec, "cs_pin"):
                _, cs_pin, _ = _parse_pin_spec(parser.get(sec, "cs_pin"))
                if cs_pin and cs_pin not in plant.lis2dw_by_cs_pin:
                    plant.register_lis2dw(VirtualLIS2DW(cs_pin=cs_pin))

    # 5. TMC drivers (TMC2209 / TMC5160 / TMC4671)
    for sec in parser.sections():
        if sec.startswith("tmc2209 "):
            stepper_name = sec.split(None, 1)[1].strip()
            axis = "y" if "y" in stepper_name else "x"
            _, u_pin, _ = _parse_pin_spec(parser.get(sec, "uart_pin", fallback=""))
            addr = parser.getint(sec, "uart_address", fallback=0)
            _, d_pin, _ = _parse_pin_spec(parser.get(sec, "diag_pin", fallback=""))
            if u_pin:
                plant.register_tmc2209(
                    VirtualTMC2209(uart_pin=u_pin, uart_address=addr, axis=axis, diag_pin=d_pin)
                )
                if d_pin and d_pin not in plant.endstops_by_pin:
                    plant.register_endstop(
                        VirtualEndstopConfig(
                            pin=d_pin, kind="stallguard", axis=axis, stallguard_driver_pin=d_pin
                        )
                    )
        elif sec.startswith("tmc5160 "):
            stepper_name = sec.split(None, 1)[1].strip()
            axis = "y" if "y" in stepper_name else "x"
            _, cs_pin, _ = _parse_pin_spec(parser.get(sec, "cs_pin", fallback=""))
            _, d_pin, _ = _parse_pin_spec(parser.get(sec, "diag1_pin", fallback=""))
            if cs_pin:
                plant.register_tmc5160(VirtualTMC5160(cs_pin=cs_pin, axis=axis, diag_pin=d_pin))
                if d_pin and d_pin not in plant.endstops_by_pin:
                    plant.register_endstop(
                        VirtualEndstopConfig(
                            pin=d_pin, kind="stallguard", axis=axis, stallguard_driver_pin=d_pin
                        )
                    )
        elif sec.startswith("tmc4671 "):
            stepper_name = sec.split(None, 1)[1].strip()
            axis = "y" if "y" in stepper_name else "x"
            role = "follower" if stepper_name.endswith("1") else "leader"
            cs_mcu, cs_pin, _ = _parse_pin_spec(parser.get(sec, "cs_pin", fallback=""))
            mcu_name = cs_mcu or "mcu"
            scoped_key = plant._scoped_pin(mcu_name, cs_pin) if cs_pin else ""
            if cs_pin and scoped_key not in plant.tmc4671_by_cs_pin:
                plant.register_tmc4671(
                    VirtualTMC4671(
                        cs_pin=cs_pin,
                        axis=axis,
                        role=role,
                        mcu_name=mcu_name,
                    )
                )

    # 6. Load cell (HX71x)
    for sec in ("load_cell", "load_cell_probe"):
        if parser.has_section(sec) and parser.has_option(sec, "dout_pin"):
            _, dout_pin, _ = _parse_pin_spec(parser.get(sec, "dout_pin"))
            _, sclk_pin, _ = _parse_pin_spec(parser.get(sec, "sclk_pin", fallback=""))
            if dout_pin and sclk_pin and plant.load_cell is None:
                plant.register_load_cell(VirtualLoadCell(dout_pin=dout_pin, sclk_pin=sclk_pin))

    return plant


# ---------------------------------------------------------------------------
# Klippy Unix API Socket Client (Moonraker / Mainsail JSON-RPC protocol)
# ---------------------------------------------------------------------------


class KlippyApiError(RuntimeError):
    """Raised when Klipper's webhooks API returns an error response."""


class KlippyApiClient:
    """Client for Kalico/Klipper's ``-a`` Unix domain socket (``\\x03``-framed JSON-RPC)."""

    def __init__(self, uds_path: str | pathlib.Path, *, connect_timeout_s: float = 15.0) -> None:
        self.uds_path = str(uds_path)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        deadline = time.monotonic() + float(connect_timeout_s)
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                self._sock.connect(self.uds_path)
                last_err = None
                break
            except OSError as exc:
                last_err = exc
                time.sleep(0.05)
        if last_err is not None:
            self._sock.close()
            raise TimeoutError(
                f"Timed out connecting to Klippy API socket {self.uds_path}: {last_err}"
            )
        self._sock.setblocking(False)
        self._rx_buf = bytearray()
        self._next_id = 1
        self._responses: dict[int, dict[str, Any]] = {}
        self._gcode_lines: list[str] = []

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def _poll_messages(self, timeout_s: float) -> None:
        rlist, _, _ = select.select([self._sock], [], [], max(0.0, timeout_s))
        if not rlist:
            return
        while True:
            try:
                data = self._sock.recv(8192)
            except BlockingIOError:
                break
            except OSError:
                break
            if not data:
                break
            self._rx_buf.extend(data)
        while b"\x03" in self._rx_buf:
            idx = self._rx_buf.index(0x03)
            raw = bytes(self._rx_buf[:idx])
            del self._rx_buf[: idx + 1]
            if not raw:
                continue
            msg = json.loads(raw.decode("utf-8"))
            if "id" in msg and msg["id"] is not None:
                self._responses[int(msg["id"])] = msg
            elif "params" in msg and isinstance(msg["params"], dict):
                resp_text = msg["params"].get("response")
                if isinstance(resp_text, str):
                    self._gcode_lines.append(resp_text)

    def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float = 30.0,
    ) -> Any:
        req_id = self._next_id
        self._next_id += 1
        payload = json.dumps(
            {"id": req_id, "method": method, "params": params or {}},
            separators=(",", ":"),
        ).encode("utf-8") + b"\x03"
        deadline = time.monotonic() + float(timeout_s)
        view = memoryview(payload)
        sent = 0
        while sent < len(payload):
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(f"Klippy API call '{method}' send timed out after {timeout_s:.1f}s")
            try:
                n = self._sock.send(view[sent:])
                if n <= 0:
                    raise BrokenPipeError("Klippy API socket closed during send")
                sent += n
            except BlockingIOError:
                select.select([], [self._sock], [], min(0.05, rem))
                self._poll_messages(0.0)
        while time.monotonic() < deadline:
            if req_id in self._responses:
                msg = self._responses.pop(req_id)
                if "error" in msg:
                    raise KlippyApiError(str(msg["error"]))
                return msg.get("result", {})
            self._poll_messages(min(0.05, max(0.001, deadline - time.monotonic())))
        raise TimeoutError(f"Klippy API call '{method}' timed out after {timeout_s:.1f}s")

    def info(self, *, timeout_s: float = 10.0) -> dict[str, Any]:
        return dict(self.call("info", timeout_s=timeout_s))

    def wait_ready(self, *, timeout_s: float = 20.0) -> dict[str, Any]:
        deadline = time.monotonic() + float(timeout_s)
        last: dict[str, Any] = {}
        while time.monotonic() < deadline:
            last = self.info(timeout_s=min(5.0, max(0.5, deadline - time.monotonic())))
            state = last.get("state")
            if state == "ready":
                return last
            if state in ("error", "shutdown"):
                raise KlippyApiError(
                    f"Klippy entered state '{state}': {last.get('state_message', '')}"
                )
            time.sleep(0.05)
        raise TimeoutError(f"Klippy did not become ready within {timeout_s:.1f}s (last={last})")

    def subscribe_gcode_output(self) -> None:
        self.call(
            "gcode/subscribe_output",
            {"response_template": {"method": "gcode_output"}},
            timeout_s=5.0,
        )

    def drain_gcode_output(self, *, wait_s: float = 0.05) -> list[str]:
        if wait_s > 0.0:
            self._poll_messages(wait_s)
        lines = list(self._gcode_lines)
        self._gcode_lines.clear()
        return lines

    def run_gcode(self, script: str, *, timeout_s: float = 60.0) -> list[str]:
        """Execute a G-code script synchronously and return captured console output lines."""
        self.drain_gcode_output(wait_s=0.0)
        self.call("gcode/script", {"script": str(script)}, timeout_s=timeout_s)
        return self.drain_gcode_output(wait_s=0.05)

    def query_objects(
        self, objects: dict[str, Any], *, timeout_s: float = 10.0
    ) -> dict[str, Any]:
        res = self.call("objects/query", {"objects": objects}, timeout_s=timeout_s)
        return dict(res.get("status", {}))

    def emergency_stop(self) -> None:
        self.call("emergency_stop", timeout_s=5.0)


# ---------------------------------------------------------------------------
# Live Klippy Process Context Manager
# ---------------------------------------------------------------------------


class LiveCcoreMcuHandle:
    """Running host-compiled Kalico C-core ``kalico.elf`` bound to a live PTY."""

    def __init__(
        self,
        binary_path: pathlib.Path,
        pty_path: pathlib.Path,
        *,
        name: str = "mcu",
    ) -> None:
        self.name = str(name)
        self.pty_path = pathlib.Path(pty_path)
        self._closed = False
        if os.path.lexists(self.pty_path):
            raise FileExistsError(self.pty_path)
        # The session cannot register this handle until construction returns.
        # Keep both pipe pairs owned even if the second pipe or Popen fails.
        with contextlib.ExitStack() as host, contextlib.ExitStack() as child:
            c2m_r, self._ctrl_w_fd = os.pipe()
            child.callback(os.close, c2m_r)
            host.callback(os.close, self._ctrl_w_fd)
            self._ctrl_r_fd, m2c_w = os.pipe()
            host.callback(os.close, self._ctrl_r_fd)
            child.callback(os.close, m2c_w)
            cmd = [
                str(binary_path),
                "--virtual-clock=realtime",
                "--pty",
                str(self.pty_path),
                "--control-fd",
                f"{c2m_r},{m2c_w}",
            ]
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                pass_fds=(c2m_r, m2c_w),
            )
            host.pop_all()
        try:
            self._wait_for_start()
        except BaseException:
            self.stop()
            raise

    def _wait_for_start(self) -> None:
        pong = self.ctrl_cmd("PING", timeout_s=5.0)
        if pong != "OK PONG":
            raise RuntimeError(f"[{self.name}] kalico.elf PING failed: {pong!r}")
        deadline = time.monotonic() + 5.0
        while not self.pty_path.exists() and time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"[{self.name}] kalico.elf exited early: {err}")
            time.sleep(0.02)
        if not self.pty_path.exists():
            raise TimeoutError(f"[{self.name}] Timed out waiting for PTY symlink {self.pty_path}")

    def ctrl_cmd(self, cmd: str, *, timeout_s: float = 5.0) -> str:
        if self._closed:
            raise RuntimeError(f"[{self.name}] LiveCcoreMcuHandle is closed")
        os.write(self._ctrl_w_fd, (cmd.strip() + "\n").encode("ascii"))
        buf = bytearray()
        deadline = time.monotonic() + float(timeout_s)
        while b"\n" not in buf:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(f"[{self.name}] Control command timed out: {cmd!r}")
            r, _, _ = select.select([self._ctrl_r_fd], [], [], min(0.05, rem))
            if r:
                chunk = os.read(self._ctrl_r_fd, 4096)
                if not chunk:
                    raise EOFError(f"[{self.name}] Control pipe closed during {cmd!r}")
                buf.extend(chunk)
        return bytes(buf).split(b"\n", 1)[0].decode("ascii", errors="replace").strip()

    def stats(self) -> dict[str, int]:
        line = self.ctrl_cmd("STATS")
        out: dict[str, int] = {}
        for tok in line.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    out[k] = int(v)
                except ValueError:
                    pass
        return out

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            os.write(self._ctrl_w_fd, b"QUIT\n")
        except OSError:
            pass
        for fd in (self._ctrl_w_fd, self._ctrl_r_fd):
            try:
                os.close(fd)
            except OSError:
                pass
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
        if self.proc.stderr is not None:
            try:
                self.proc.stderr.close()
            except OSError:
                pass
        try:
            if self.pty_path.is_symlink():
                self.pty_path.unlink(missing_ok=True)
        except OSError:
            pass


def _virtual_mcu_names(cfg: str) -> list[str]:
    """Require explicit, per-board virtual ports before starting any live resources."""
    # Mirror Klippy's initial hash-comment pass. Includes and SAVE_CONFIG are
    # separate config sources which would bypass validation of the supplied text.
    lines = cfg.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if any(line.lstrip().startswith("#*#") for line in lines):
        raise ValueError("Remove the SAVE_CONFIG block before starting a virtual printer")
    text = "\n".join(line.partition("#")[0] for line in lines)
    if re.search(r"(?im)^\s*\[\s*include\b|!!include\b", text):
        raise ValueError("Inline all includes before starting a virtual printer")
    parser = configparser.RawConfigParser(inline_comment_prefixes=(";", "#"))
    try:
        parser.read_string(text)
    except configparser.Error as exc:
        raise ValueError("Invalid virtual printer configuration") from exc
    if parser.defaults() or not parser.has_section("mcu"):
        raise ValueError("A virtual printer needs an explicit [mcu] and no [DEFAULT] options")
    extra_names = []
    for section in parser.sections():
        options = parser[section]
        if "canbus_uuid" in options or "canbus_interface" in options:
            raise ValueError("CAN bus connections are unavailable in virtual sessions")
        if not re.match(r"(?i)^mcu(?:\s|$)", section.strip()):
            if "serial" in options:
                raise ValueError("Only virtual MCU serial connections are supported")
            continue
        match = re.fullmatch(r"mcu(?: ([A-Za-z0-9_]+))?", section)
        if not match or match[1] == "mcu":
            raise ValueError(f"Unsupported virtual MCU section [{section}]")
        name = match[1]
        placeholder = f"{{serial_{name}}}" if name else "{serial}"
        if options.get("serial") != placeholder:
            raise ValueError(f"Use serial: {placeholder} in [{section}] for a virtual connection")
        if name:
            extra_names.append(name)
    return extra_names


class LiveKlippySession:
    """Boot an unmodified Kalico ``klippy.py`` against one or more :class:`VirtualMCU`s.

    Example
    -------
    >>> with LiveKlippySession(kalico_repo, cfg_text, plant=plant, time_scale=2.0) as sess:
    ...     out = sess.api.run_gcode("G28\\nPROBE_ACCURACY SAMPLES=3")
    ...     status = sess.api.query_objects({"toolhead": None})
    """

    def __init__(
        self,
        kalico_repo: str | pathlib.Path,
        cfg_text: str,
        *,
        plant: VirtualPrinterPlant | None = None,
        clock_freq_hz: int = 480_000_000,
        time_scale: float = 1.0,
        auto_bind_cfg: bool = True,
        probe_kind: str = "probe_tap",
        initial_positions_mm: dict[str, float] | None = None,
        ready_timeout_s: float = 20.0,
        c_core_mcus: Sequence[str] | set[str] | None = None,
    ) -> None:
        self.kalico_repo = pathlib.Path(kalico_repo).expanduser().resolve()
        if not is_klippy_batch_available(self.kalico_repo):
            raise FileNotFoundError(f"Kalico checkout not found at {self.kalico_repo}")
        self.raw_cfg_text = str(cfg_text)
        self.plant = plant if plant is not None else VirtualPrinterPlant()
        self.clock_freq_hz = int(clock_freq_hz)
        self.time_scale = float(time_scale)
        self.auto_bind_cfg = bool(auto_bind_cfg)
        self.probe_kind = str(probe_kind)
        self.initial_positions_mm = initial_positions_mm
        self.ready_timeout_s = float(ready_timeout_s)
        self.c_core_mcus: set[str] = {str(m) for m in (c_core_mcus or ())}
        if self.c_core_mcus and self.time_scale != 1.0:
            raise ValueError("Compiled PTY boards use wall time and require time_scale=1")

        self.mcu: VirtualMCU | None = None
        self.mcus: dict[str, VirtualMCU] = {}
        self.c_core_handles: dict[str, LiveCcoreMcuHandle] = {}
        self.api: KlippyApiClient | None = None
        self.proc: subprocess.Popen[str] | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self.log_path: pathlib.Path | None = None
        self.uds_path: pathlib.Path | None = None
        self.cfg_path: pathlib.Path | None = None
        self._tty_drain_stop = threading.Event()
        self._tty_drain_thread: threading.Thread | None = None
        self._input_tty_path: pathlib.Path | None = None

    @property
    def provenance(self) -> dict[str, dict[str, str]]:
        """Identify the feedback boundary of every board in this live session."""
        return {
            name: {
                "commands": "klippy_pty",
                "offsets": "compiled_tim6" if compiled else "python_table_model",
                "feedback": "simulated_registers" if compiled else "virtual_printer_plant",
                "counters": "host_compiled_firmware" if compiled else "python_events",
                "isr_timing": "unmeasured",
                "geometry": "printer_cfg" if self.auto_bind_cfg else "supplied_plant",
            }
            for compiled, boards in ((False, self.mcus), (True, self.c_core_handles))
            for name in boards
        }

    def start(self) -> "LiveKlippySession":
        if self._tmpdir is not None:
            raise RuntimeError("Virtual printer session already started")
        try:
            return self._start(_virtual_mcu_names(self.raw_cfg_text))
        except BaseException:
            self.close()
            raise

    def _start(self, extra_names: list[str]) -> "LiveKlippySession":
        _ensure_kalico_c_helper_compiled(self.kalico_repo)
        if self.auto_bind_cfg:
            bind_plant_from_printer_cfg(
                self.plant,
                self.raw_cfg_text,
                initial_positions_mm=self.initial_positions_mm,
                probe_kind=self.probe_kind,
            )

        self._tmpdir = tempfile.TemporaryDirectory(prefix="ps_klippy_", dir="/tmp")
        tmp = pathlib.Path(self._tmpdir.name)
        self.uds_path = tmp / "k.uds"
        self.log_path = tmp / "klippy.log"
        self.cfg_path = tmp / "printer.cfg"
        input_tty_path = tmp / "printer.tty"

        c_core_binary: pathlib.Path | None = None
        if self.c_core_mcus:
            from printsim.sil.mcu_c_fil import build_simulator_mcu

            c_core_binary = build_simulator_mcu(self.kalico_repo).binary_path

        self.mcus = {}
        self.c_core_handles = {}
        if "mcu" in self.c_core_mcus:
            assert c_core_binary is not None
            pty_link = pathlib.Path(f"/tmp/klipper_host_ccore_mcu_{uuid.uuid4().hex[:8]}")
            h_main = LiveCcoreMcuHandle(c_core_binary, pty_link, name="mcu")
            self.c_core_handles["mcu"] = h_main
            self.mcu = None
            serial_path = str(h_main.pty_path)
        else:
            self.mcu = VirtualMCU(
                plant=self.plant,
                clock_freq_hz=self.clock_freq_hz,
                clock_mode="realtime",
                time_scale=self.time_scale,
                name="mcu",
                advance_physics=True,
            )
            self.mcus["mcu"] = self.mcu
            serial_path = self.mcu.start_pty()

        rendered_cfg = self.raw_cfg_text.replace("{serial}", serial_path)
        # Auto-spawn secondary VirtualMCUs or compiled C-core kalico.elf binaries
        for extra_name in extra_names:
            if extra_name in self.c_core_mcus:
                assert c_core_binary is not None
                pty_link = pathlib.Path(
                    f"/tmp/klipper_host_ccore_{extra_name}_{uuid.uuid4().hex[:8]}"
                )
                h_ext = LiveCcoreMcuHandle(
                    c_core_binary, pty_link, name=extra_name
                )
                self.c_core_handles[extra_name] = h_ext
                extra_serial = str(h_ext.pty_path)
            else:
                extra_mcu = VirtualMCU(
                    plant=self.plant,
                    clock_freq_hz=self.clock_freq_hz,
                    clock_mode="realtime",
                    time_scale=self.time_scale,
                    name=extra_name,
                    advance_physics=False,
                )
                self.mcus[extra_name] = extra_mcu
                extra_serial = extra_mcu.start_pty()
            rendered_cfg = rendered_cfg.replace(f"{{serial_{extra_name}}}", extra_serial)
        self.cfg_path.write_text(rendered_cfg, encoding="utf-8")

        env = dict(os.environ)
        if sys.platform == "darwin":
            # macOS compatibility shims for unmodified klippy.py:
            # 1) os.ttyname() raises ERANGE in restricted sandboxes -> F_GETPATH fallback.
            # 2) multiprocessing.Pipe() defaults to 8 KB SO_SNDBUF on macOS, causing
            #    shaper_calibrate.background_process_exec() to deadlock on >8 KB CalibrationData.
            shim_dir = tmp / "pyshim"
            shim_dir.mkdir(exist_ok=True)
            (shim_dir / "sitecustomize.py").write_text(
                "import errno, fcntl, multiprocessing, os, socket\n"
                "_orig_ttyname = os.ttyname\n"
                "def _safe_ttyname(fd):\n"
                "    try:\n"
                "        return _orig_ttyname(fd)\n"
                "    except OSError as exc:\n"
                "        if exc.errno == errno.ERANGE:\n"
                "            return fcntl.fcntl(fd, 50, bytes(1024)).split(bytes(1), 1)[0].decode('utf-8')\n"
                "        raise\n"
                "os.ttyname = _safe_ttyname\n"
                "_orig_pipe = multiprocessing.Pipe\n"
                "def _large_pipe(duplex=True):\n"
                "    c1, c2 = _orig_pipe(duplex)\n"
                "    for c in (c1, c2):\n"
                "        try:\n"
                "            s = socket.socket(fileno=os.dup(c.fileno()))\n"
                "            try:\n"
                "                s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024 * 1024)\n"
                "                s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)\n"
                "            finally:\n"
                "                s.close()\n"
                "        except OSError:\n"
                "            pass\n"
                "    return c1, c2\n"
                "multiprocessing.Pipe = _large_pipe\n",
                encoding="utf-8",
            )
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{shim_dir}{os.pathsep}{prev_pp}" if prev_pp else str(shim_dir)

        py_exe = _resolve_kalico_python(self.kalico_repo)
        cmd = [
            str(py_exe),
            str(self.kalico_repo / "klippy" / "klippy.py"),
            str(self.cfg_path),
            "-I",
            str(input_tty_path),
            "-a",
            str(self.uds_path),
            "-l",
            str(self.log_path),
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.kalico_repo),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            # Wait for UDS file to appear, aborting early if klippy exits
            deadline = time.monotonic() + self.ready_timeout_s
            while not self.uds_path.exists() and time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    out, err = self.proc.communicate(timeout=2.0)
                    raise RuntimeError(
                        f"klippy.py exited prematurely (rc={self.proc.returncode}):\n"
                        f"STDERR:\n{err[-1500:]}\nSTDOUT:\n{out[-500:]}"
                    )
                time.sleep(0.05)
            rem = max(1.0, deadline - time.monotonic())
            self.api = KlippyApiClient(self.uds_path, connect_timeout_s=rem)
            self.api.wait_ready(timeout_s=rem)
            self.api.subscribe_gcode_output()
            # Drain Klippy's `-I` G-code pseudo-TTY so verbose commands never fill its PTY buffer
            self._input_tty_path = input_tty_path
            self._tty_drain_stop.clear()
            self._tty_drain_thread = threading.Thread(
                target=self._drain_input_tty,
                name="klippy-tty-drain",
                daemon=True,
            )
            self._tty_drain_thread.start()
        except Exception as exc:
            log_tail = self.read_log_tail(60)
            raise RuntimeError(
                f"LiveKlippySession failed to start ({exc}):\n{log_tail}"
            ) from exc
        return self

    def read_log_tail(self, lines: int = 40) -> str:
        if self.log_path is None or not self.log_path.is_file():
            return ""
        text = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(text[-lines:])

    def _drain_input_tty(self) -> None:
        if self._input_tty_path is None:
            return
        fd: int | None = None
        try:
            fd = os.open(str(self._input_tty_path), os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
            while not self._tty_drain_stop.is_set():
                rlist, _, _ = select.select([fd], [], [], 0.05)
                if not rlist:
                    continue
                try:
                    data = os.read(fd, 4096)
                    if not data:
                        break
                except BlockingIOError:
                    continue
                except OSError:
                    break
        except OSError:
            pass
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def close(self) -> None:
        self._tty_drain_stop.set()
        if self._tty_drain_thread is not None:
            if self._tty_drain_thread.ident is not None:
                self._tty_drain_thread.join(timeout=1.0)
            self._tty_drain_thread = None
        if self.api is not None:
            self.api.close()
            self.api = None
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
            self.proc = None
        for m in list(self.mcus.values()):
            m.stop()
        self.mcus.clear()
        self.mcu = None
        for h in list(self.c_core_handles.values()):
            h.stop()
        self.c_core_handles.clear()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self) -> "LiveKlippySession":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

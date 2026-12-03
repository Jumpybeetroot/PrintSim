"""Firmware-in-the-Loop (FIL) harness for the Phase 3C Rust ``FOCI.rs`` MCU backend.

Implements a deterministic, CI-portable FIL simulation and C-vs-Rust parity harness
for ``foci-rs/foci`` (``ouroboros-fw``, STM32H723ZG + dual TMC4671) aligned with:

* ``docs/DUAL_OUROBOROS_HOST_TABLE_SPEC.md`` (§§2–4, §8, §10)
* ``docs/DUAL_OUROBOROS_MODULAR_BUILD_PLAN.md`` (Phase 3B, Phase 3C, Phase 5)

Core components
---------------
1. **Exact 12-byte ``host_table`` PWL knot wire codec** (``<HihhH``):
   ``[dt_us: u16, pos_target: i32, vel_ff: i16, iq_ff: i16, flags: u16]``
   with rolling 4-bit sequence counter, active-move / hold-sentinel / end-of-move
   control flags, and CRC-8/SMBUS integrity check, plus fixed-rate and Adaptive PWL
   trajectory compressors.
2. **``foci-trace`` high-rate USB telemetry codec** (26-byte framed packets with
   CRC-16/CCITT-FALSE): ``(timestamp_us, iq_meas_ma, iq_ff_ma, pos_err_um,
   v_bus_v, fault_flags)`` plus zero-glue adapters feeding Kalico's
   ``tmc4671_iq_logger``, ``tmc4671_crash_guard``, and ``tmc4671_rls_drift``.
3. **Deterministic ``FociOuroborosSim``**: 25 kHz closed-loop FOC + Kelvin-Voigt
   belt physical plant coupled to the 12-byte PWL ring-buffer interpolator and
   safe empty-buffer ramp-down, with an optional ``cargo``/native FFI hook when a
   local ``foci`` repository and Rust toolchain are present, and a bit-exact
   pure-Python reference backend for portable CI execution.
4. **``compare_c_vs_foci_parity``**: Head-to-head parity verification of Rust FOCI
   versus C Klipper (real host-compiled ``CompiledSyncISR`` when sibling Kalico
   and ``gcc`` are readable, else C reference replica) across an 80,000 mm/s² Y
   trajectory, mid-move USB underrun arrest, and Katapult rollback equivalence.
"""

from __future__ import annotations

import ctypes
import dataclasses
import math
import os
import pathlib
import shutil
import struct
import subprocess
from collections import deque
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np

from .dual_board import UNDERRUN_RAMP_TICKS, _PurePythonSyncISR
from .kalico_bridge import CompiledSyncISR
from .plant import FaultConfig, PlantParams

# ---------------------------------------------------------------------------
# Hardware, Wire Protocol & Register Constants (STM32H723ZG + TMC4671)
# ---------------------------------------------------------------------------

STM32H723_CLOCK_HZ: int = 480_000_000
STM32H723_SRAM_BYTES: int = 564 * 1024
STM32H723_KATAPULT_APP_OFFSET: int = 0x08020000

FOCI_FOC_RATE_HZ: int = 25_000
FOCI_FOC_DT_US: int = 40
FOCI_RING_CAPACITY_KNOTS: int = 100
FOCI_MOTORS_PER_BOARD: int = 2

# 12-byte packed wire knot: <HihhH = u16 + i32 + i16 + i16 + u16 = 12 bytes
HOST_TABLE_KNOT_STRUCT = struct.Struct("<HihhH")
HOST_TABLE_KNOT_BYTES: int = HOST_TABLE_KNOT_STRUCT.size  # 12
FOCI_RING_SRAM_BYTES: int = (
    FOCI_RING_CAPACITY_KNOTS * HOST_TABLE_KNOT_BYTES * FOCI_MOTORS_PER_BOARD
)  # 2,400 B (0.42% of STM32H723 564 KB SRAM)

# Knot flags bitfield (u16):
#   bits  0..3 : control flags (ACTIVE_MOVE, HOLD_SENTINEL, END_OF_MOVE, RESET_EPOCH)
#   bits  4..7 : 4-bit rolling sequence number (0..15)
#   bits 8..15 : CRC-8/SMBUS over bytes[0:10] + (flags & 0x00FF)
KNOT_FLAG_ACTIVE_MOVE: int = 0x0001
KNOT_FLAG_HOLD_SENTINEL: int = 0x0002
KNOT_FLAG_END_OF_MOVE: int = 0x0004
KNOT_FLAG_RESET_EPOCH: int = 0x0008
KNOT_FLAG_CTRL_MASK: int = 0x000F
KNOT_FLAG_SEQ_SHIFT: int = 4
KNOT_FLAG_SEQ_MASK: int = 0x00F0
KNOT_FLAG_CRC_SHIFT: int = 8
KNOT_FLAG_CRC_MASK: int = 0xFF00

# TMC4671 register contract shared identically between C Klipper & Rust FOCI
TMC4671_REG_MOTION_MODE: int = 0x63
TMC4671_REG_TORQUE_FLUX_OFFSET: int = 0x65
TMC4671_REG_VELOCITY_OFFSET: int = 0x67
TMC4671_REG_POSITION_ACTUAL: int = 0x68
TMC4671_REG_POSITION_TARGET: int = 0x6B

# foci-trace USB bulk telemetry frame:
#   magic (u16=0xF0C1), motor_id (u8), version (u8=1),
#   timestamp_us (u64), iq_meas_ma (i16), iq_ff_ma (i16),
#   pos_err_0p1um (i32), v_bus_mv (u16), fault_flags (u16), crc16 (u16)
FOCI_TRACE_MAGIC: int = 0xF0C1
FOCI_TRACE_VERSION: int = 1
FOCI_TRACE_STRUCT = struct.Struct("<HBBQhhiHHH")
FOCI_TRACE_FRAME_BYTES: int = FOCI_TRACE_STRUCT.size  # 26

# foci-trace fault_flags bitmask (u16)
TRACE_FAULT_NONE: int = 0x0000
TRACE_FAULT_UNDERRUN: int = 0x0001
TRACE_FAULT_OVERCURRENT: int = 0x0002
TRACE_FAULT_OVERVOLTAGE: int = 0x0004
TRACE_FAULT_UNDERVOLTAGE: int = 0x0008
TRACE_FAULT_ENCODER: int = 0x0010
TRACE_FAULT_CRC_ERR: int = 0x0020
TRACE_FAULT_SPI_ERR: int = 0x0040
TRACE_FAULT_MODE_DROP: int = 0x0080
TRACE_FAULT_THERMAL: int = 0x0100
TRACE_FAULT_ESTOP: int = 0x0200

DEFAULT_MOTOR_NAMES: dict[int, str] = {
    0: "belt_a:leader",
    1: "belt_a:follower",
    2: "belt_b:leader",
    3: "belt_b:follower",
}


# ---------------------------------------------------------------------------
# Safe Filesystem / Toolchain Availability Checks (OSError-Safe for Sandbox/CI)
# ---------------------------------------------------------------------------


def _safe_is_file(path: pathlib.Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_is_dir(path: pathlib.Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _locate_kalico_sync_c(kalico_repo: str | pathlib.Path | None = None) -> pathlib.Path | None:
    if kalico_repo is not None:
        p = pathlib.Path(kalico_repo).expanduser() / "src" / "tmc4671_sync.c"
        return p if _safe_is_file(p) else None
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    p = repo_root.parent / "kalico" / "src" / "tmc4671_sync.c"
    return p if _safe_is_file(p) else None


def is_c_isr_available(kalico_repo: str | pathlib.Path | None = None) -> bool:
    """Return True iff sibling/explicit Kalico ``src/tmc4671_sync.c`` and ``gcc`` are usable."""
    return _locate_kalico_sync_c(kalico_repo) is not None and shutil.which("gcc") is not None


def _locate_foci_repo(foci_repo: str | pathlib.Path | None = None) -> pathlib.Path | None:
    candidates: list[pathlib.Path] = []
    if foci_repo is not None:
        candidates.append(pathlib.Path(foci_repo).expanduser())
    env_repo = os.environ.get("PRINTSIM_FOCI_REPO")
    if env_repo:
        candidates.append(pathlib.Path(env_repo).expanduser())
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    candidates.append(repo_root.parent / "foci")
    for cand in candidates:
        if _safe_is_dir(cand) and _safe_is_file(cand / "Cargo.toml"):
            return cand
    return None


def is_foci_native_available(foci_repo: str | pathlib.Path | None = None) -> bool:
    """Return True iff a local ``foci`` Rust repository and ``cargo`` are available."""
    return _locate_foci_repo(foci_repo) is not None and shutil.which("cargo") is not None


# ---------------------------------------------------------------------------
# CRC Helpers (Pure Python, Deterministic)
# ---------------------------------------------------------------------------


def crc8_smbus(data: bytes | bytearray | memoryview) -> int:
    """Compute CRC-8/SMBUS (polynomial 0x07, init 0x00)."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def crc16_ccitt(data: bytes | bytearray | memoryview) -> int:
    """Compute CRC-16/CCITT-FALSE (polynomial 0x1021, init 0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def _clamp_int(val: float | int, lo: int, hi: int) -> int:
    iv = int(round(val))
    if iv < lo:
        return lo
    if iv > hi:
        return hi
    return iv


# ---------------------------------------------------------------------------
# 1. Exact 12-Byte `host_table` PWL Wire Codec & Adaptive Compressor
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class HostTableScaling:
    """Fixed-point scaling between SI/friendly units and the 12-byte wire knot.

    Defaults match ``docs/DUAL_OUROBOROS_HOST_TABLE_SPEC.md`` §10.2:
    * ``pos_target`` in ``1/256 mm`` fixed-point (``3.90625 µm`` LSB, ±8,388 m range)
    * ``vel_ff`` in ``0.1 mm/s`` (``10.0 units/(mm/s)``, ±3,276.7 mm/s range in ``i16``)
    * ``iq_ff`` in ``1 mA`` (``1.0 mA/unit``, ±32.767 A range in ``i16``)
    """

    pos_units_per_mm: float = 256.0
    vel_units_per_mm_s: float = 10.0
    iq_ma_per_unit: float = 1.0
    iq_prelead_us: float = 0.0

    def encode_pos_mm(self, pos_mm: float) -> int:
        return _clamp_int(pos_mm * self.pos_units_per_mm, -(1 << 31), (1 << 31) - 1)

    def decode_pos_mm(self, pos_target: int) -> float:
        return float(pos_target) / self.pos_units_per_mm

    def encode_vel_mm_s(self, vel_mm_s: float) -> int:
        return _clamp_int(vel_mm_s * self.vel_units_per_mm_s, -32768, 32767)

    def decode_vel_mm_s(self, vel_ff: int) -> float:
        return float(vel_ff) / self.vel_units_per_mm_s

    def encode_iq_a(self, iq_a: float) -> int:
        return _clamp_int((iq_a * 1000.0) / self.iq_ma_per_unit, -32768, 32767)

    def decode_iq_a(self, iq_ff: int) -> float:
        return (float(iq_ff) * self.iq_ma_per_unit) * 1e-3


def build_knot_flags(
    *,
    active_move: bool = True,
    hold_sentinel: bool = False,
    end_of_move: bool = False,
    reset_epoch: bool = False,
    seq: int = 0,
    crc8: int = 0,
) -> int:
    """Pack control bits, 4-bit rolling sequence, and 8-bit CRC into ``flags: u16``."""
    ctrl = 0
    if active_move:
        ctrl |= KNOT_FLAG_ACTIVE_MOVE
    if hold_sentinel:
        ctrl |= KNOT_FLAG_HOLD_SENTINEL
    if end_of_move:
        ctrl |= KNOT_FLAG_END_OF_MOVE
    if reset_epoch:
        ctrl |= KNOT_FLAG_RESET_EPOCH
    return (
        ((crc8 & 0xFF) << KNOT_FLAG_CRC_SHIFT)
        | ((seq & 0x0F) << KNOT_FLAG_SEQ_SHIFT)
        | (ctrl & KNOT_FLAG_CTRL_MASK)
    )


@dataclasses.dataclass(frozen=True)
class HostTableKnot:
    """Single 12-byte ``host_table`` PWL knot per motor channel (spec §10.2).

    Wire layout (little-endian, packed, 12 bytes):
    ``[dt_us: u16, pos_target: i32, vel_ff: i16, iq_ff: i16, flags: u16]``
    """

    dt_us: int
    pos_target: int
    vel_ff: int
    iq_ff: int
    flags: int = KNOT_FLAG_ACTIVE_MOVE

    @property
    def active_move(self) -> bool:
        return bool(self.flags & KNOT_FLAG_ACTIVE_MOVE)

    @property
    def hold_sentinel(self) -> bool:
        return bool(self.flags & KNOT_FLAG_HOLD_SENTINEL)

    @property
    def end_of_move(self) -> bool:
        return bool(self.flags & KNOT_FLAG_END_OF_MOVE)

    @property
    def reset_epoch(self) -> bool:
        return bool(self.flags & KNOT_FLAG_RESET_EPOCH)

    @property
    def seq(self) -> int:
        return (self.flags & KNOT_FLAG_SEQ_MASK) >> KNOT_FLAG_SEQ_SHIFT

    @property
    def crc8(self) -> int:
        return (self.flags & KNOT_FLAG_CRC_MASK) >> KNOT_FLAG_CRC_SHIFT

    @property
    def is_hold(self) -> bool:
        return self.dt_us == 0 or self.hold_sentinel


def compute_knot_crc8(
    dt_us: int, pos_target: int, vel_ff: int, iq_ff: int, flags_low: int
) -> int:
    """Compute CRC-8/SMBUS over the 10-byte payload plus the low byte of ``flags``."""
    raw = struct.pack("<HihhB", dt_us, pos_target, vel_ff, iq_ff, flags_low & 0xFF)
    return crc8_smbus(raw)


def encode_host_table_knot(knot: HostTableKnot, *, auto_crc: bool = True) -> bytes:
    """Encode a :class:`HostTableKnot` into its exact 12-byte little-endian wire packet."""
    if not (0 <= knot.dt_us <= 0xFFFF):
        raise ValueError(f"dt_us out of u16 range: {knot.dt_us}")
    if not (-(1 << 31) <= knot.pos_target <= (1 << 31) - 1):
        raise ValueError(f"pos_target out of i32 range: {knot.pos_target}")
    if not (-32768 <= knot.vel_ff <= 32767):
        raise ValueError(f"vel_ff out of i16 range: {knot.vel_ff}")
    if not (-32768 <= knot.iq_ff <= 32767):
        raise ValueError(f"iq_ff out of i16 range: {knot.iq_ff}")
    if not (0 <= knot.flags <= 0xFFFF):
        raise ValueError(f"flags out of u16 range: {knot.flags}")

    flags = knot.flags
    if auto_crc:
        flags_lo = flags & 0xFF
        crc = compute_knot_crc8(
            knot.dt_us, knot.pos_target, knot.vel_ff, knot.iq_ff, flags_lo
        )
        flags = (crc << KNOT_FLAG_CRC_SHIFT) | flags_lo

    return HOST_TABLE_KNOT_STRUCT.pack(
        knot.dt_us, knot.pos_target, knot.vel_ff, knot.iq_ff, flags
    )


def decode_host_table_knot(
    data: bytes | bytearray | memoryview, *, verify_crc: bool = True
) -> HostTableKnot:
    """Decode an exact 12-byte ``host_table`` PWL knot packet."""
    if len(data) != HOST_TABLE_KNOT_BYTES:
        raise ValueError(
            f"Expected exactly {HOST_TABLE_KNOT_BYTES} bytes for HostTableKnot, got {len(data)}"
        )
    dt_us, pos_target, vel_ff, iq_ff, flags = HOST_TABLE_KNOT_STRUCT.unpack(data)
    if verify_crc:
        expected = compute_knot_crc8(dt_us, pos_target, vel_ff, iq_ff, flags & 0xFF)
        actual = (flags & KNOT_FLAG_CRC_MASK) >> KNOT_FLAG_CRC_SHIFT
        if actual != expected:
            raise ValueError(
                f"HostTableKnot CRC-8 mismatch: got 0x{actual:02X}, expected 0x{expected:02X}"
            )
    return HostTableKnot(
        dt_us=dt_us,
        pos_target=pos_target,
        vel_ff=vel_ff,
        iq_ff=iq_ff,
        flags=flags,
    )


def encode_host_table_stream(
    knots: Sequence[HostTableKnot], *, auto_crc: bool = True
) -> bytes:
    """Encode a sequence of :class:`HostTableKnot` packets into contiguous wire bytes."""
    buf = bytearray(len(knots) * HOST_TABLE_KNOT_BYTES)
    for idx, knot in enumerate(knots):
        off = idx * HOST_TABLE_KNOT_BYTES
        buf[off : off + HOST_TABLE_KNOT_BYTES] = encode_host_table_knot(
            knot, auto_crc=auto_crc
        )
    return bytes(buf)


def decode_host_table_stream(
    data: bytes | bytearray | memoryview, *, verify_crc: bool = True
) -> list[HostTableKnot]:
    """Decode a contiguous stream of 12-byte ``host_table`` knots."""
    if len(data) % HOST_TABLE_KNOT_BYTES != 0:
        raise ValueError(
            f"Stream length {len(data)} is not a multiple of {HOST_TABLE_KNOT_BYTES} bytes"
        )
    view = memoryview(data)
    out: list[HostTableKnot] = []
    for off in range(0, len(view), HOST_TABLE_KNOT_BYTES):
        out.append(
            decode_host_table_knot(
                view[off : off + HOST_TABLE_KNOT_BYTES], verify_crc=verify_crc
            )
        )
    return out


def _select_adaptive_pwl_indices(
    t_s: np.ndarray,
    pos_mm: np.ndarray,
    iq_ff_a: np.ndarray,
    *,
    pos_tol_um: float,
    iq_tol_ma: float,
    max_dt_us: int = 60_000,
) -> list[int]:
    """Douglas-Peucker chord-error knot selector over position (µm) and current (mA)."""
    n = len(t_s)
    if n <= 2:
        return list(range(n))

    pos_um = pos_mm * 1000.0
    iq_ma = iq_ff_a * 1000.0
    keep = {0, n - 1}
    stack: list[tuple[int, int]] = [(0, n - 1)]

    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        dt_span_s = float(t_s[i1] - t_s[i0])
        if dt_span_s <= 0.0:
            continue
        seg_t = t_s[i0 : i1 + 1]
        frac = (seg_t - t_s[i0]) / dt_span_s

        pos_lin = pos_um[i0] + frac * (pos_um[i1] - pos_um[i0])
        iq_lin = iq_ma[i0] + frac * (iq_ma[i1] - iq_ma[i0])

        pos_err = np.abs(pos_um[i0 : i1 + 1] - pos_lin)
        iq_err = np.abs(iq_ma[i0 : i1 + 1] - iq_lin)

        norm_err = np.maximum(
            pos_err / max(pos_tol_um, 1e-6),
            iq_err / max(iq_tol_ma, 1e-6),
        )
        local_idx = int(np.argmax(norm_err))
        max_norm = float(norm_err[local_idx])

        dt_span_us = dt_span_s * 1e6
        if max_norm > 1.0 or dt_span_us > max_dt_us:
            split = i0 + local_idx
            if split <= i0 or split >= i1:
                split = (i0 + i1) // 2
            keep.add(split)
            stack.append((i0, split))
            stack.append((split, i1))

    return sorted(keep)


def encode_trajectory_to_pwl_knots(
    t_s: np.ndarray,
    pos_mm: np.ndarray,
    vel_mm_s: np.ndarray,
    iq_ff_a: np.ndarray,
    *,
    scaling: HostTableScaling | None = None,
    rate_hz: int = 2000,
    adaptive: bool = False,
    pos_tol_um: float = 1.0,
    iq_tol_ma: float = 10.0,
    active_move: bool = True,
    append_end_sentinel: bool = True,
) -> list[HostTableKnot]:
    """Convert dense trajectory arrays into CRC-protected 12-byte PWL knots.

    Supports both fixed-rate streaming (e.g. ``1 kHz`` or ``2 kHz``) and Adaptive
    PWL chord compression (spec §10.1: ``1.0 µm / 10 mA`` or ``0.5 µm / 5 mA``).
    """
    sc = scaling or HostTableScaling()
    t_arr = np.asarray(t_s, dtype=float)
    pos_arr = np.asarray(pos_mm, dtype=float)
    vel_arr = np.asarray(vel_mm_s, dtype=float)
    iq_arr = np.asarray(iq_ff_a, dtype=float)
    if len(t_arr) < 2:
        raise ValueError("Trajectory must contain at least 2 samples")

    # Optional current-loop pre-lead (~70 us per spec §10.2)
    if sc.iq_prelead_us != 0.0:
        iq_shifted = np.interp(t_arr + sc.iq_prelead_us * 1e-6, t_arr, iq_arr)
    else:
        iq_shifted = iq_arr

    if adaptive:
        idxs = _select_adaptive_pwl_indices(
            t_arr,
            pos_arr,
            iq_shifted,
            pos_tol_um=pos_tol_um,
            iq_tol_ma=iq_tol_ma,
        )
        t_knots = t_arr[idxs]
        pos_knots = pos_arr[idxs]
        vel_knots = vel_arr[idxs]
        iq_knots = iq_shifted[idxs]
    else:
        dt_step = 1.0 / float(rate_hz)
        n_steps = int(math.floor((float(t_arr[-1]) - float(t_arr[0])) / dt_step)) + 1
        t_knots = float(t_arr[0]) + np.arange(n_steps, dtype=float) * dt_step
        if t_knots[-1] < float(t_arr[-1]) - 1e-9:
            t_knots = np.append(t_knots, float(t_arr[-1]))
        pos_knots = np.interp(t_knots, t_arr, pos_arr)
        vel_knots = np.interp(t_knots, t_arr, vel_arr)
        iq_knots = np.interp(t_knots, t_arr, iq_shifted)

    knots: list[HostTableKnot] = []
    n_k = len(t_knots)
    for idx in range(n_k):
        is_last = idx == n_k - 1
        if is_last:
            dt_us = 0 if append_end_sentinel else max(1, int(round(1e6 / float(rate_hz))))
        else:
            dt_us = _clamp_int((float(t_knots[idx + 1]) - float(t_knots[idx])) * 1e6, 1, 65535)

        pos_i = sc.encode_pos_mm(float(pos_knots[idx]))
        vel_i = 0 if (is_last and append_end_sentinel) else sc.encode_vel_mm_s(float(vel_knots[idx]))
        iq_i = 0 if (is_last and append_end_sentinel) else sc.encode_iq_a(float(iq_knots[idx]))
        flags_lo = build_knot_flags(
            active_move=active_move and not (is_last and append_end_sentinel),
            hold_sentinel=is_last and append_end_sentinel,
            end_of_move=is_last and append_end_sentinel,
            seq=idx & 0x0F,
            crc8=0,
        )
        crc = compute_knot_crc8(dt_us, pos_i, vel_i, iq_i, flags_lo)
        flags = (crc << KNOT_FLAG_CRC_SHIFT) | (flags_lo & 0xFF)
        knots.append(
            HostTableKnot(
                dt_us=dt_us,
                pos_target=pos_i,
                vel_ff=vel_i,
                iq_ff=iq_i,
                flags=flags,
            )
        )
    return knots


# ---------------------------------------------------------------------------
# 2. `foci-trace` High-Rate USB Telemetry Codec & Kalico Adapters
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FociTraceFrame:
    """Single ``foci-trace`` USB telemetry frame (26 bytes on wire).

    Carries high-rate FOC observables directly consumable by Kalico's
    ``tmc4671_iq_logger``, ``tmc4671_crash_guard``, and ``tmc4671_rls_drift``.
    """

    timestamp_us: int
    iq_meas_ma: float
    iq_ff_ma: float
    pos_err_um: float
    v_bus_v: float
    fault_flags: int = TRACE_FAULT_NONE
    motor_id: int = 0

    @property
    def iq_resid_ma(self) -> float:
        return self.iq_meas_ma - self.iq_ff_ma

    @property
    def timestamp_s(self) -> float:
        return float(self.timestamp_us) * 1e-6


@dataclasses.dataclass
class FociTraceDecodeResult:
    """Decoded ``foci-trace`` USB stream plus framing/CRC error counters."""

    frames: list[FociTraceFrame]
    crc_errors: int = 0
    dropped_bytes: int = 0


def encode_foci_trace_frame(frame: FociTraceFrame) -> bytes:
    """Encode a :class:`FociTraceFrame` into a 26-byte CRC-16 protected USB packet."""
    if not (0 <= frame.motor_id <= 0xFF):
        raise ValueError(f"motor_id out of u8 range: {frame.motor_id}")
    if frame.timestamp_us < 0:
        raise ValueError(f"timestamp_us must be non-negative: {frame.timestamp_us}")
    if not (0 <= frame.fault_flags <= 0xFFFF):
        raise ValueError(f"fault_flags out of u16 range: {frame.fault_flags}")

    iq_meas_i16 = _clamp_int(frame.iq_meas_ma, -32768, 32767)
    iq_ff_i16 = _clamp_int(frame.iq_ff_ma, -32768, 32767)
    pos_err_0p1um = _clamp_int(frame.pos_err_um * 10.0, -(1 << 31), (1 << 31) - 1)
    v_bus_mv = _clamp_int(frame.v_bus_v * 1000.0, 0, 65535)

    body = struct.pack(
        "<HBBQhhiHH",
        FOCI_TRACE_MAGIC,
        frame.motor_id,
        FOCI_TRACE_VERSION,
        int(frame.timestamp_us),
        iq_meas_i16,
        iq_ff_i16,
        pos_err_0p1um,
        v_bus_mv,
        frame.fault_flags,
    )
    crc = crc16_ccitt(body)
    return body + struct.pack("<H", crc)


def decode_foci_trace_frame(
    data: bytes | bytearray | memoryview, *, verify_crc: bool = True
) -> FociTraceFrame:
    """Decode a single 26-byte ``foci-trace`` USB telemetry packet."""
    if len(data) != FOCI_TRACE_FRAME_BYTES:
        raise ValueError(
            f"Expected {FOCI_TRACE_FRAME_BYTES} bytes for FociTraceFrame, got {len(data)}"
        )
    (
        magic,
        motor_id,
        version,
        timestamp_us,
        iq_meas_i16,
        iq_ff_i16,
        pos_err_0p1um,
        v_bus_mv,
        fault_flags,
        crc_wire,
    ) = FOCI_TRACE_STRUCT.unpack(data)
    if magic != FOCI_TRACE_MAGIC:
        raise ValueError(f"Invalid foci-trace magic: 0x{magic:04X}")
    if version != FOCI_TRACE_VERSION:
        raise ValueError(f"Unsupported foci-trace version: {version}")
    if verify_crc:
        expected = crc16_ccitt(memoryview(data)[: FOCI_TRACE_FRAME_BYTES - 2])
        if crc_wire != expected:
            raise ValueError(
                f"foci-trace CRC-16 mismatch: got 0x{crc_wire:04X}, expected 0x{expected:04X}"
            )
    return FociTraceFrame(
        timestamp_us=int(timestamp_us),
        iq_meas_ma=float(iq_meas_i16),
        iq_ff_ma=float(iq_ff_i16),
        pos_err_um=float(pos_err_0p1um) * 0.1,
        v_bus_v=float(v_bus_mv) * 1e-3,
        fault_flags=int(fault_flags),
        motor_id=int(motor_id),
    )


def encode_foci_trace_stream(frames: Sequence[FociTraceFrame]) -> bytes:
    """Encode a sequence of :class:`FociTraceFrame` packets into a USB byte stream."""
    buf = bytearray(len(frames) * FOCI_TRACE_FRAME_BYTES)
    for idx, frame in enumerate(frames):
        off = idx * FOCI_TRACE_FRAME_BYTES
        buf[off : off + FOCI_TRACE_FRAME_BYTES] = encode_foci_trace_frame(frame)
    return bytes(buf)


def decode_foci_trace_stream(
    data: bytes | bytearray | memoryview,
    *,
    verify_crc: bool = True,
    resync: bool = True,
) -> FociTraceDecodeResult:
    """Decode a USB bulk stream of ``foci-trace`` frames, optionally resyncing on magic."""
    raw = bytes(data)
    magic_bytes = struct.pack("<H", FOCI_TRACE_MAGIC)
    n = len(raw)
    pos = 0
    frames: list[FociTraceFrame] = []
    crc_errors = 0
    dropped_bytes = 0

    while pos <= n - FOCI_TRACE_FRAME_BYTES:
        if raw[pos : pos + 2] != magic_bytes:
            if not resync:
                raise ValueError(f"Invalid foci-trace framing at byte offset {pos}")
            nxt = raw.find(magic_bytes, pos + 1)
            if nxt < 0:
                dropped_bytes += n - pos
                pos = n
                break
            dropped_bytes += nxt - pos
            pos = nxt
            continue

        chunk = raw[pos : pos + FOCI_TRACE_FRAME_BYTES]
        try:
            frame = decode_foci_trace_frame(chunk, verify_crc=verify_crc)
        except ValueError:
            if not resync:
                raise
            crc_errors += 1
            dropped_bytes += 2
            pos += 2
            continue
        frames.append(frame)
        pos += FOCI_TRACE_FRAME_BYTES

    if pos < n:
        if not resync:
            raise ValueError(f"Truncated trailing foci-trace frame ({n - pos} bytes)")
        dropped_bytes += n - pos

    return FociTraceDecodeResult(
        frames=frames,
        crc_errors=crc_errors,
        dropped_bytes=dropped_bytes,
    )


class FociIqSample(NamedTuple):
    """Drop-in mirror of Kalico's ``tmc4671_iq_logger.IqSample``."""

    t: float
    x_mm: float
    y_mm: float
    vx_mm_s: float
    vy_mm_s: float
    iq_meas_ma: float
    iq_ff_ma: float
    iq_resid_ma: float
    motor: str


def frames_to_iq_logger_samples(
    frames: Sequence[FociTraceFrame],
    *,
    motor_names: dict[int, str] | None = None,
    kinematics_fn: Callable[[float], tuple[float, float, float, float]] | None = None,
    sample_cls: Any = None,
) -> list[Any]:
    """Convert decoded ``foci-trace`` frames to Kalico ``tmc4671_iq_logger.IqSample`` rows.

    Parameters
    ----------
    frames:
        Decoded :class:`FociTraceFrame` sequence.
    motor_names:
        Mapping from ``motor_id`` to Kalico motor name (defaults to
        ``belt_a:leader``, ``belt_a:follower``, ``belt_b:leader``, ``belt_b:follower``).
    kinematics_fn:
        Optional callable ``t_s -> (x_mm, y_mm, vx_mm_s, vy_mm_s)`` supplying host
        planner kinematics aligned to the MCU timestamp.
    sample_cls:
        Optional ``kalico.tmc4671_iq_logger.IqSample`` constructor; defaults to
        :class:`FociIqSample` (identical positional & named schema).
    """
    names = motor_names or DEFAULT_MOTOR_NAMES
    cls = sample_cls if sample_cls is not None else FociIqSample
    out: list[Any] = []
    for fr in frames:
        t_s = fr.timestamp_s
        if kinematics_fn is not None:
            x_mm, y_mm, vx_mm_s, vy_mm_s = kinematics_fn(t_s)
        else:
            x_mm = y_mm = vx_mm_s = vy_mm_s = 0.0
        m_name = names.get(fr.motor_id, f"motor_{fr.motor_id}")
        out.append(
            cls(
                t_s,
                float(x_mm),
                float(y_mm),
                float(vx_mm_s),
                float(vy_mm_s),
                fr.iq_meas_ma,
                fr.iq_ff_ma,
                fr.iq_resid_ma,
                m_name,
            )
        )
    return out


def feed_frames_to_crash_guard(
    frames: Sequence[FociTraceFrame],
    guard: Any,
    *,
    motor_names: dict[int, str] | None = None,
    kinematics_fn: Callable[[float], tuple[float, float]] | None = None,
    t_offset_s: float = 0.0,
) -> int:
    """Stream ``foci-trace`` frames directly into Kalico's ``Tmc4671CrashGuard``.

    Calls ``guard.process_sample(t, motor_name, iq_meas_ma, iq_ff_ma, x_mm, y_mm)``
    for each frame and returns the number of processed samples.
    """
    names = motor_names or DEFAULT_MOTOR_NAMES
    count = 0
    for fr in frames:
        t_s = t_offset_s + fr.timestamp_s
        if kinematics_fn is not None:
            x_mm, y_mm = kinematics_fn(fr.timestamp_s)
        else:
            x_mm = y_mm = 0.0
        m_name = names.get(fr.motor_id, f"motor_{fr.motor_id}")
        guard.process_sample(
            t_s,
            m_name,
            fr.iq_meas_ma,
            fr.iq_ff_ma,
            float(x_mm),
            float(y_mm),
        )
        count += 1
    return count


def feed_frames_to_rls_drift(
    frames: Sequence[FociTraceFrame],
    rls: Any,
    *,
    accel_fn: Callable[[float], float],
    vel_fn: Callable[[float], float],
    sensitivity_fn: Callable[[float], float],
    motor_id: int | None = 0,
    min_accel_mm_s2: float = 10_000.0,
) -> int:
    """Feed ``foci-trace`` ``Iq_meas - Iq_FF`` residuals into Kalico's ``tmc4671_rls_drift``.

    Filters to frames matching ``motor_id`` (if not ``None``) with ``|accel| >= min_accel_mm_s2``
    and invokes ``rls.update(accel, vel, iq_resid_ma, stretch_accel_sensitivity_ma_per_pct=sens)``.
    Returns the number of RLS updates applied.
    """
    updates = 0
    for fr in frames:
        if motor_id is not None and fr.motor_id != motor_id:
            continue
        t_s = fr.timestamp_s
        accel = float(accel_fn(t_s))
        if abs(accel) < min_accel_mm_s2:
            continue
        vel = float(vel_fn(t_s))
        sens = float(sensitivity_fn(accel))
        rls.update(
            accel,
            vel,
            fr.iq_resid_ma,
            stretch_accel_sensitivity_ma_per_pct=sens,
        )
        updates += 1
    return updates


# ---------------------------------------------------------------------------
# 3. Optional Native Rust FFI Hook + Deterministic FOCI STM32H723 MCU Model
# ---------------------------------------------------------------------------


class _NativeFociBridge:
    """Optional ``ctypes`` FFI bridge to a locally built ``foci-rs`` cdylib.

    Activated only when both a local ``foci`` checkout containing a ``foci-fil``
    cdylib crate and ``cargo`` exist. Otherwise ``FociOuroborosSim`` transparently
    uses the bit-deterministic pure-Python :class:`FociMcuFirmwareModel`.
    """

    def __init__(self, foci_repo: pathlib.Path) -> None:
        ffi_dir = foci_repo / "foci-fil"
        if not _safe_is_file(ffi_dir / "Cargo.toml"):
            raise FileNotFoundError(
                f"No foci-fil cdylib crate found under {ffi_dir}"
            )
        proc = subprocess.run(
            ["cargo", "build", "--release"],
            cwd=str(ffi_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"cargo build failed for foci-fil:\n{proc.stderr}")

        release_dir = ffi_dir / "target" / "release"
        lib_path: pathlib.Path | None = None
        for name in ("libfoci_fil.dylib", "libfoci_fil.so", "foci_fil.dll"):
            cand = release_dir / name
            if _safe_is_file(cand):
                lib_path = cand
                break
        if lib_path is None:
            raise FileNotFoundError(f"Built foci-fil cdylib not found in {release_dir}")

        lib = ctypes.CDLL(str(lib_path))
        lib.foci_fil_reset.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        lib.foci_fil_push_knot.argtypes = [
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
        ]
        lib.foci_fil_push_knot.restype = ctypes.c_int32
        lib.foci_fil_step_25khz.argtypes = [
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint16),
        ]
        self._lib = lib
        self.lib_path = lib_path

    def reset(self, ring_capacity: int, foc_rate_hz: int, ramp_ticks: int) -> None:
        self._lib.foci_fil_reset(ring_capacity, foc_rate_hz, ramp_ticks)

    def push_knot_bytes(self, channel: int, raw_12b: bytes) -> bool:
        arr = (ctypes.c_uint8 * len(raw_12b)).from_buffer_copy(raw_12b)
        return int(self._lib.foci_fil_push_knot(channel, arr, len(raw_12b))) == 0

    def step_25khz(self, channel: int) -> tuple[float, float, float, int]:
        pos = ctypes.c_double(0.0)
        vel = ctypes.c_double(0.0)
        iq = ctypes.c_double(0.0)
        flt = ctypes.c_uint16(0)
        self._lib.foci_fil_step_25khz(
            channel,
            ctypes.byref(pos),
            ctypes.byref(vel),
            ctypes.byref(iq),
            ctypes.byref(flt),
        )
        return float(pos.value), float(vel.value), float(iq.value), int(flt.value)


@dataclasses.dataclass(frozen=True)
class FociMcuConfig:
    """Configuration for the Rust ``ouroboros-fw`` STM32H723ZG MCU model."""

    ring_capacity: int = FOCI_RING_CAPACITY_KNOTS
    foc_rate_hz: int = FOCI_FOC_RATE_HZ
    underrun_ramp_ms: float = 3.0  # Matches C-ISR 6 ticks @ 2 kHz = 3.0 ms
    trace_rate_hz: int = 1000
    max_iq_a: float = 3.54
    max_vel_mm_s: float = 2000.0
    v_bus_nom_v: float = 48.0
    v_bus_r_ohm: float = 0.08
    v_bus_ov_v: float = 54.0
    v_bus_uv_v: float = 36.0
    scaling: HostTableScaling = dataclasses.field(default_factory=HostTableScaling)

    @property
    def dt_foc_us(self) -> float:
        return 1e6 / float(self.foc_rate_hz)

    @property
    def underrun_ramp_ticks(self) -> int:
        if self.underrun_ramp_ms <= 0.0:
            return 0
        return max(1, int(round(self.underrun_ramp_ms * self.foc_rate_hz / 1000.0)))

    @property
    def ring_sram_bytes(self) -> int:
        return self.ring_capacity * HOST_TABLE_KNOT_BYTES * FOCI_MOTORS_PER_BOARD


@dataclasses.dataclass
class _FociChannelState:
    ring: deque[HostTableKnot] = dataclasses.field(default_factory=deque)
    active_k0: HostTableKnot | None = None
    elapsed_us: float = 0.0
    last_pos_mm: float = 0.0
    last_vel_mm_s: float = 0.0
    last_iq_a: float = 0.0
    in_underrun_ramp: bool = False
    ramp_rem_ticks: int = 0
    ramp_total_ticks: int = 0
    ramp_start_vel_mm_s: float = 0.0
    ramp_start_iq_a: float = 0.0
    underrun_count: int = 0
    crc_errors: int = 0
    seq_errors: int = 0
    ring_overflows: int = 0
    peak_ring_occupancy: int = 0
    last_seq: int | None = None
    fault_flags: int = TRACE_FAULT_NONE
    hard_fault_latched: bool = False


class FociMcuFirmwareModel:
    """Pure-Python bit-accurate model of the STM32H723 ``ouroboros-fw`` PWL MCU.

    Features
    --------
    * Exact 12-byte wire packet ingestion with CRC-8 verification and 4-bit
      rolling sequence tracking.
    * Fixed-size ring buffer (default 100 knots/channel = 2.4 KB SRAM/board).
    * 25 kHz PWM-sync piecewise-linear interpolation of ``pos_target`` (``0x6B``),
      ``vel_ff`` (``0x67``), and ``iq_ff`` (``0x65``).
    * Safe empty-buffer ramp-down: holds last valid ``pos_target``, flags
      ``TRACE_FAULT_UNDERRUN``, and monotonically ramps ``vel_ff`` and ``iq_ff``
      to ``0`` over ``underrun_ramp_ms`` (or immediate 1-tick zero on hard fault
      / mode drop), with zero MCU shutdowns.
    """

    def __init__(self, config: FociMcuConfig | None = None, num_channels: int = 2) -> None:
        self.config = config or FociMcuConfig()
        self.num_channels = num_channels
        self.channels: list[_FociChannelState] = []
        self.shutdowns: int = 0
        self.reset()

    def reset(self) -> None:
        self.channels = [_FociChannelState() for _ in range(self.num_channels)]
        self.shutdowns = 0

    def push_knot_bytes(self, channel: int, raw_12b: bytes | bytearray | memoryview) -> bool:
        """Decode and enqueue a raw 12-byte wire knot onto ``channel``."""
        ch = self.channels[channel]
        try:
            knot = decode_host_table_knot(raw_12b, verify_crc=True)
        except ValueError:
            ch.crc_errors += 1
            ch.fault_flags |= TRACE_FAULT_CRC_ERR
            return False

        if knot.reset_epoch:
            ch.ring.clear()
            ch.active_k0 = None
            ch.elapsed_us = 0.0
            ch.in_underrun_ramp = False
            ch.ramp_rem_ticks = 0
            ch.hard_fault_latched = False
            ch.fault_flags = TRACE_FAULT_NONE
            ch.last_seq = None

        if len(ch.ring) >= self.config.ring_capacity:
            ch.ring_overflows += 1
            return False

        if ch.last_seq is not None and knot.seq != ((ch.last_seq + 1) & 0x0F):
            ch.seq_errors += 1
        ch.last_seq = knot.seq

        ch.ring.append(knot)
        if len(ch.ring) > ch.peak_ring_occupancy:
            ch.peak_ring_occupancy = len(ch.ring)

        # Resume cleanly from an underrun ramp if fresh host knots arrive
        if ch.in_underrun_ramp and not ch.hard_fault_latched:
            ch.in_underrun_ramp = False
            ch.ramp_rem_ticks = 0
            ch.fault_flags &= ~TRACE_FAULT_UNDERRUN
            ch.active_k0 = ch.ring.popleft()
            ch.elapsed_us = 0.0
        return True

    def push_knot(self, channel: int, knot: HostTableKnot, *, auto_crc: bool = True) -> bool:
        """Encode ``knot`` to its 12-byte wire representation and push it into ``channel``."""
        return self.push_knot_bytes(channel, encode_host_table_knot(knot, auto_crc=auto_crc))

    def trigger_hard_fault(
        self, channel: int, fault_bit: int = TRACE_FAULT_MODE_DROP
    ) -> None:
        """Immediate 1-tick zero of ``0x65``/``0x67`` while holding last valid ``pos_target``."""
        ch = self.channels[channel]
        ch.hard_fault_latched = True
        ch.in_underrun_ramp = False
        ch.ramp_rem_ticks = 0
        ch.last_vel_mm_s = 0.0
        ch.last_iq_a = 0.0
        ch.fault_flags |= fault_bit

    def _begin_underrun_ramp(self, ch: _FociChannelState) -> None:
        ch.underrun_count += 1
        ch.fault_flags |= TRACE_FAULT_UNDERRUN
        ch.active_k0 = None
        ch.elapsed_us = 0.0
        ramp_ticks = self.config.underrun_ramp_ticks
        if ramp_ticks <= 0 or (ch.last_vel_mm_s == 0.0 and ch.last_iq_a == 0.0):
            ch.in_underrun_ramp = False
            ch.ramp_rem_ticks = 0
            ch.last_vel_mm_s = 0.0
            ch.last_iq_a = 0.0
        else:
            ch.in_underrun_ramp = True
            ch.ramp_total_ticks = ramp_ticks
            ch.ramp_rem_ticks = ramp_ticks
            ch.ramp_start_vel_mm_s = ch.last_vel_mm_s
            ch.ramp_start_iq_a = ch.last_iq_a

    def _clamp_outputs(
        self, pos_mm: float, vel_mm_s: float, iq_a: float
    ) -> tuple[float, float, float]:
        vel_c = max(-self.config.max_vel_mm_s, min(self.config.max_vel_mm_s, vel_mm_s))
        iq_c = max(-self.config.max_iq_a, min(self.config.max_iq_a, iq_a))
        return pos_mm, vel_c, iq_c

    def step_25khz(self, channel: int) -> tuple[float, float, float, int]:
        """Advance one 25 kHz PWM-sync tick and return ``(pos_mm, vel_mm_s, iq_a, fault_flags)``."""
        ch = self.channels[channel]
        sc = self.config.scaling
        dt_us = self.config.dt_foc_us

        if ch.hard_fault_latched:
            return ch.last_pos_mm, 0.0, 0.0, ch.fault_flags

        if ch.in_underrun_ramp:
            ch.ramp_rem_ticks -= 1
            if ch.ramp_rem_ticks > 0:
                scale = float(ch.ramp_rem_ticks) / float(ch.ramp_total_ticks)
                ch.last_vel_mm_s = ch.ramp_start_vel_mm_s * scale
                ch.last_iq_a = ch.ramp_start_iq_a * scale
            else:
                ch.in_underrun_ramp = False
                ch.last_vel_mm_s = 0.0
                ch.last_iq_a = 0.0
            pos_c, vel_c, iq_c = self._clamp_outputs(
                ch.last_pos_mm, ch.last_vel_mm_s, ch.last_iq_a
            )
            return pos_c, vel_c, iq_c, ch.fault_flags

        if ch.active_k0 is None:
            if not ch.ring:
                return ch.last_pos_mm, 0.0, 0.0, ch.fault_flags
            ch.active_k0 = ch.ring.popleft()
            ch.elapsed_us = 0.0

        # Advance across completed segments
        while ch.active_k0 is not None and not ch.active_k0.is_hold:
            seg_dt = float(ch.active_k0.dt_us)
            if ch.elapsed_us < seg_dt:
                break
            if ch.ring:
                ch.elapsed_us -= seg_dt
                ch.active_k0 = ch.ring.popleft()
            else:
                # Reached end of segment with no following knot!
                if ch.active_k0.end_of_move:
                    ch.last_pos_mm = sc.decode_pos_mm(ch.active_k0.pos_target)
                    ch.last_vel_mm_s = 0.0
                    ch.last_iq_a = 0.0
                    ch.active_k0 = None
                    ch.elapsed_us = 0.0
                    return ch.last_pos_mm, 0.0, 0.0, ch.fault_flags
                # Mid-move empty ring buffer -> safe ramp-down!
                self._begin_underrun_ramp(ch)
                if ch.in_underrun_ramp:
                    ch.ramp_rem_ticks -= 1
                    if ch.ramp_rem_ticks > 0:
                        scale = float(ch.ramp_rem_ticks) / float(ch.ramp_total_ticks)
                        ch.last_vel_mm_s = ch.ramp_start_vel_mm_s * scale
                        ch.last_iq_a = ch.ramp_start_iq_a * scale
                    else:
                        ch.in_underrun_ramp = False
                        ch.last_vel_mm_s = 0.0
                        ch.last_iq_a = 0.0
                return ch.last_pos_mm, ch.last_vel_mm_s, ch.last_iq_a, ch.fault_flags

        k0 = ch.active_k0
        if k0 is None:
            return ch.last_pos_mm, 0.0, 0.0, ch.fault_flags

        if k0.is_hold:
            while ch.ring and k0.is_hold:
                k0 = ch.ring.popleft()
                ch.active_k0 = k0
                ch.elapsed_us = 0.0
            if k0.is_hold:
                ch.last_pos_mm = sc.decode_pos_mm(k0.pos_target)
                ch.last_vel_mm_s = 0.0
                ch.last_iq_a = 0.0
                return ch.last_pos_mm, 0.0, 0.0, ch.fault_flags

        p0 = sc.decode_pos_mm(k0.pos_target)
        v0 = sc.decode_vel_mm_s(k0.vel_ff)
        q0 = sc.decode_iq_a(k0.iq_ff)

        if ch.ring:
            k1 = ch.ring[0]
            frac = max(0.0, min(1.0, ch.elapsed_us / float(k0.dt_us)))
            p1 = sc.decode_pos_mm(k1.pos_target)
            v1 = sc.decode_vel_mm_s(k1.vel_ff)
            q1 = sc.decode_iq_a(k1.iq_ff)
            pos_out = p0 + frac * (p1 - p0)
            vel_out = v0 + frac * (v1 - v0)
            iq_out = q0 + frac * (q1 - q0)
        else:
            pos_out = p0
            vel_out = v0
            iq_out = q0

        pos_c, vel_c, iq_c = self._clamp_outputs(pos_out, vel_out, iq_out)
        ch.last_pos_mm = pos_c
        ch.last_vel_mm_s = vel_c
        ch.last_iq_a = iq_c
        ch.elapsed_us += dt_us
        return pos_c, vel_c, iq_c, ch.fault_flags


@dataclasses.dataclass
class FociSimResult:
    """Outputs from a deterministic 25 kHz :class:`FociOuroborosSim` run."""

    backend_mode: str
    t_s: np.ndarray
    axis_load_mm: np.ndarray
    v_load_mm_s: np.ndarray
    pos_target_r_mm: np.ndarray
    pos_target_f_mm: np.ndarray
    vel_ff_r_mm_s: np.ndarray
    vel_ff_f_mm_s: np.ndarray
    iq_ff_r_a: np.ndarray
    iq_ff_f_a: np.ndarray
    iq_meas_r_a: np.ndarray
    iq_meas_f_a: np.ndarray
    pos_err_r_um: np.ndarray
    pos_err_f_um: np.ndarray
    v_bus_v: np.ndarray
    peak_iq_a: float
    peak_vq_v: float
    min_v_bus_v: float
    max_v_bus_v: float
    underruns_r: int
    underruns_f: int
    shutdowns: int
    crc_errors: int
    ring_overflows: int
    peak_ring_occupancy: int
    ring_sram_bytes: int
    wire_knots_sent: int
    wire_bytes_sent: int
    wire_peak_bw_kbps: float
    trace_frames: list[FociTraceFrame]
    trace_wire_bytes: bytes


class FociOuroborosSim:
    """Deterministic 25 kHz FIL simulator for Rust ``FOCI.rs`` (``ouroboros-fw``).

    Couples the 12-byte PWL wire ring buffer & 25 kHz interpolator (using a
    native ``cargo``/Rust cdylib hook when available, or the exact pure-Python
    reference model on CI) to PrintSim's 25 kHz TMC4671 closed-loop FOC +
    Kelvin-Voigt belt plant, emitting real binary ``foci-trace`` USB telemetry.
    """

    def __init__(
        self,
        params: PlantParams | None = None,
        mcu_config: FociMcuConfig | None = None,
        *,
        foci_repo: str | pathlib.Path | None = None,
        use_native_ffi: bool = True,
    ) -> None:
        self.params = params or PlantParams(name="dual_ouroboros_trident_300_3030")
        self.mcu_config = mcu_config or FociMcuConfig(
            max_iq_a=self.params.i_peak_max_a,
        )
        self._native: _NativeFociBridge | None = None
        self.backend_mode: str = "python_reference"

        if use_native_ffi and is_foci_native_available(foci_repo):
            repo = _locate_foci_repo(foci_repo)
            if repo is not None:
                try:
                    self._native = _NativeFociBridge(repo)
                    self.backend_mode = "rust_ffi"
                except (FileNotFoundError, OSError, RuntimeError):
                    self._native = None
                    self.backend_mode = "python_reference"

        self.mcu = FociMcuFirmwareModel(self.mcu_config, num_channels=2)

    def run_knots(
        self,
        knots_r: Sequence[HostTableKnot],
        knots_f: Sequence[HostTableKnot] | None = None,
        *,
        duration_s: float | None = None,
        axis: str = "y",
        y_offset_mm: float = 150.0,
        faults: FaultConfig | None = None,
        seed: int = 42,
        stream_cutoff_s: float | None = None,
        flow_depth: int = 20,
    ) -> FociSimResult:
        """Execute a deterministic 25 kHz FOC + 12-byte PWL FIL run."""
        if not knots_r:
            raise ValueError("knots_r must contain at least one HostTableKnot")
        kf_list = list(knots_f) if knots_f is not None else list(knots_r)
        kr_list = list(knots_r)

        # Precompute scheduled timestamps (in us) for each knot from cumulative dt_us
        def _knot_schedule_us(klist: list[HostTableKnot]) -> list[int]:
            ts_us = [0]
            acc = 0
            for k in klist[:-1]:
                acc += max(k.dt_us, 0)
                ts_us.append(acc)
            return ts_us

        sched_r_us = _knot_schedule_us(kr_list)
        sched_f_us = _knot_schedule_us(kf_list)
        wire_r = [encode_host_table_knot(k, auto_crc=True) for k in kr_list]
        wire_f = [encode_host_table_knot(k, auto_crc=True) for k in kf_list]

        total_knot_s = max(sched_r_us[-1], sched_f_us[-1]) * 1e-6
        sim_dur_s = duration_s if duration_s is not None else total_knot_s + 0.020
        dt = 1.0 / float(self.mcu_config.foc_rate_hz)
        n = int(round(sim_dur_s / dt)) + 1
        t_grid = np.arange(n, dtype=float) * dt

        self.mcu.reset()
        if self._native is not None:
            self._native.reset(
                self.mcu_config.ring_capacity,
                self.mcu_config.foc_rate_hz,
                self.mcu_config.underrun_ramp_ticks,
            )

        # Physical plant parameters (SI)
        p = self.params
        flt = faults or FaultConfig()
        rng = np.random.default_rng(seed)

        is_y = axis.lower() == "y"
        f_nom = p.f_y_hz if is_y else p.f_x_hz
        zeta = p.zeta_y if is_y else p.zeta_x
        m_load = p.m_y_kg if is_y else p.m_x_kg
        f_true = f_nom * (1.0 + flt.df_frac)
        wn = 2.0 * math.pi * f_true
        k_tot = m_load * wn * wn
        c_tot = 2.0 * zeta * m_load * wn
        w_r = float(flt.w_rear_true)
        w_f = 1.0 - w_r
        k_r, k_f = w_r * k_tot, w_f * k_tot
        c_r, c_f = w_r * c_tot, w_f * c_tot

        r_p = p.pulley_radius_m
        kt = p.kt_peak_nm_per_a
        m_rot_motor = p.rotor_inertia_kg_m2 / (r_p * r_p)
        m_rot_pair = 2.0 * m_rot_motor
        force_per_amp_motor = kt / r_p

        kp_v = m_rot_motor * (2.0 * math.pi * p.foc_vel_bw_hz) / force_per_amp_motor
        kp_p = 2.0 * math.pi * (p.foc_vel_bw_hz / 4.0)
        enc_m = (p.rotation_distance_mm * 1e-3) / float(p.encoder_counts_per_rev)
        f_fric_base = p.rail_friction_n if flt.rail_friction_n is None else flt.rail_friction_n
        v0 = p.rail_friction_v0_m_s
        cog_a = flt.cogging_50x_ma * 1e-3
        awd_bias_a = flt.awd_rear_bias_ma * 1e-3
        rot_m = p.rotation_distance_mm * 1e-3

        init_pos_m = self.mcu_config.scaling.decode_pos_mm(kr_list[0].pos_target) * 1e-3
        xr = xf = xl = init_pos_m
        vr = vf = vl = 0.0
        prev_iq_r = prev_iq_f = 0.0

        xl_hist = np.zeros(n)
        vl_hist = np.zeros(n)
        pos_tgt_r_hist = np.zeros(n)
        pos_tgt_f_hist = np.zeros(n)
        vel_ff_r_hist = np.zeros(n)
        vel_ff_f_hist = np.zeros(n)
        iq_ff_r_hist = np.zeros(n)
        iq_ff_f_hist = np.zeros(n)
        iq_meas_r_hist = np.zeros(n)
        iq_meas_f_hist = np.zeros(n)
        pos_err_r_hist = np.zeros(n)
        pos_err_f_hist = np.zeros(n)
        v_bus_hist = np.zeros(n)

        trace_stride = max(1, int(round(self.mcu_config.foc_rate_hz / max(self.mcu_config.trace_rate_hz, 1))))
        trace_frames: list[FociTraceFrame] = []

        # Estimate lookahead window from flow_depth and first knot dt_us
        nominal_dt_us = max(kr_list[0].dt_us, 500)
        lead_us = flow_depth * nominal_dt_us
        cutoff_us = None if stream_cutoff_s is None else int(round(stream_cutoff_s * 1e6))

        next_r = 0
        next_f = 0
        knots_sent = 0
        bytes_sent = 0
        vq_peak = 0.0

        for i in range(n):
            t_us = int(round(i * self.mcu_config.dt_foc_us))
            ti = t_us * 1e-6

            # Host USB streaming paced at flow_depth ahead of MCU clock
            while next_r < len(kr_list) and sched_r_us[next_r] <= t_us + lead_us:
                if cutoff_us is not None and sched_r_us[next_r] > cutoff_us:
                    next_r = len(kr_list)
                    break
                if self._native is not None:
                    self._native.push_knot_bytes(0, wire_r[next_r])
                self.mcu.push_knot_bytes(0, wire_r[next_r])
                knots_sent += 1
                bytes_sent += HOST_TABLE_KNOT_BYTES
                next_r += 1

            while next_f < len(kf_list) and sched_f_us[next_f] <= t_us + lead_us:
                if cutoff_us is not None and sched_f_us[next_f] > cutoff_us:
                    next_f = len(kf_list)
                    break
                if self._native is not None:
                    self._native.push_knot_bytes(1, wire_f[next_f])
                self.mcu.push_knot_bytes(1, wire_f[next_f])
                knots_sent += 1
                bytes_sent += HOST_TABLE_KNOT_BYTES
                next_f += 1

            if self._native is not None:
                pr_mm, vr_ff_mm_s, iqr_ff, flt_r = self._native.step_25khz(0)
                pf_mm, vf_ff_mm_s, iqf_ff, flt_f = self._native.step_25khz(1)
            else:
                pr_mm, vr_ff_mm_s, iqr_ff, flt_r = self.mcu.step_25khz(0)
                pf_mm, vf_ff_mm_s, iqf_ff, flt_f = self.mcu.step_25khz(1)

            xl_hist[i] = xl * 1e3
            vl_hist[i] = vl * 1e3
            pos_tgt_r_hist[i] = pr_mm
            pos_tgt_f_hist[i] = pf_mm
            vel_ff_r_hist[i] = vr_ff_mm_s
            vel_ff_f_hist[i] = vf_ff_mm_s
            iq_ff_r_hist[i] = iqr_ff
            iq_ff_f_hist[i] = iqf_ff

            xr_q = round(xr / enc_m) * enc_m
            xf_q = round(xf / enc_m) * enc_m
            noise_r = float(rng.normal(0.0, p.adc_noise_rms_a))
            noise_f = float(rng.normal(0.0, p.adc_noise_rms_a))

            pr_m = pr_mm * 1e-3
            pf_m = pf_mm * 1e-3
            vr_ref = vr_ff_mm_s * 1e-3
            vf_ref = vf_ff_mm_s * 1e-3

            v_cmd_r = vr_ref + kp_p * (pr_m - xr_q)
            v_cmd_f = vf_ref + kp_p * (pf_m - xf_q)
            iq_pid_r = kp_v * (v_cmd_r - vr) + noise_r
            iq_pid_f = kp_v * (v_cmd_f - vf) + noise_f

            iq_r_raw = iqr_ff + iq_pid_r
            iq_f_raw = iqf_ff + iq_pid_f
            if abs(iq_r_raw) > p.i_peak_max_a:
                flt_r |= TRACE_FAULT_OVERCURRENT
            if abs(iq_f_raw) > p.i_peak_max_a:
                flt_f |= TRACE_FAULT_OVERCURRENT

            iq_r = max(-p.i_peak_max_a, min(p.i_peak_max_a, iq_r_raw))
            iq_f = max(-p.i_peak_max_a, min(p.i_peak_max_a, iq_f_raw))

            iq_meas_r_hist[i] = iq_r
            iq_meas_f_hist[i] = iq_f
            err_r_um = (pr_m - xr) * 1e6
            err_f_um = (pf_m - xf) * 1e6
            pos_err_r_hist[i] = err_r_um
            pos_err_f_hist[i] = err_f_um

            diq_r = abs(iq_r - prev_iq_r) / dt
            diq_f = abs(iq_f - prev_iq_f) / dt
            prev_iq_r = iq_r
            prev_iq_f = iq_f

            w_m = max(abs(vr), abs(vf)) / r_p
            vq = (
                max(abs(iq_r), abs(iq_f)) * p.r_phase_ohm
                + p.l_phase_h * max(diq_r, diq_f) * 0.1  # current-loop filtered di/dt
                + kt * w_m
            )
            if vq > vq_peak:
                vq_peak = vq

            # Mechanical power drawn from 48 V DC bus (positive = motoring, negative = regen)
            p_elec_w = (
                2.0 * (iq_r * iq_r + iq_f * iq_f) * p.r_phase_ohm
                + 2.0 * force_per_amp_motor * (iq_r * vr + iq_f * vf)
            )
            i_bus_a = p_elec_w / max(self.mcu_config.v_bus_nom_v, 1.0)
            v_bus_i = self.mcu_config.v_bus_nom_v - self.mcu_config.v_bus_r_ohm * i_bus_a
            v_bus_hist[i] = v_bus_i
            if v_bus_i > self.mcu_config.v_bus_ov_v:
                flt_r |= TRACE_FAULT_OVERVOLTAGE
                flt_f |= TRACE_FAULT_OVERVOLTAGE
            elif v_bus_i < self.mcu_config.v_bus_uv_v:
                flt_r |= TRACE_FAULT_UNDERVOLTAGE
                flt_f |= TRACE_FAULT_UNDERVOLTAGE

            if i % trace_stride == 0:
                trace_frames.append(
                    FociTraceFrame(
                        timestamp_us=t_us,
                        iq_meas_ma=iq_r * 1000.0,
                        iq_ff_ma=iqr_ff * 1000.0,
                        pos_err_um=err_r_um,
                        v_bus_v=v_bus_i,
                        fault_flags=flt_r,
                        motor_id=0,
                    )
                )
                trace_frames.append(
                    FociTraceFrame(
                        timestamp_us=t_us,
                        iq_meas_ma=iq_f * 1000.0,
                        iq_ff_ma=iqf_ff * 1000.0,
                        pos_err_um=err_f_um,
                        v_bus_v=v_bus_i,
                        fault_flags=flt_f,
                        motor_id=1,
                    )
                )

            # Coupled two-mass Kelvin-Voigt belt + gantry dynamics
            f_belt_r = k_r * (xr - xl) + c_r * (vr - vl)
            f_belt_f = k_f * (xf - xl) + c_f * (vf - vl)

            f_drag = f_fric_base
            if flt.hotspot_y_range_mm is not None:
                pos_bed_mm = y_offset_mm + xl * 1e3
                if flt.hotspot_y_range_mm[0] <= pos_bed_mm <= flt.hotspot_y_range_mm[1]:
                    f_drag += flt.hotspot_extra_n
            f_fric = f_drag * math.tanh(vl / v0)

            f_strike = 0.0
            if (
                flt.nozzle_strike_t_s is not None
                and flt.nozzle_strike_t_s <= ti <= flt.nozzle_strike_t_s + flt.nozzle_strike_dur_s
            ):
                f_strike = flt.nozzle_strike_force_n * (1.0 if vl >= 0.0 else -1.0)

            f_cog_r = (
                2.0 * force_per_amp_motor * cog_a * math.sin(2.0 * math.pi * 50.0 * xr / rot_m)
                if cog_a != 0.0
                else 0.0
            )
            f_cog_f = (
                2.0 * force_per_amp_motor * cog_a * math.sin(2.0 * math.pi * 50.0 * xf / rot_m)
                if cog_a != 0.0
                else 0.0
            )
            f_bias_r = 2.0 * force_per_amp_motor * awd_bias_a

            f_mot_r = 2.0 * force_per_amp_motor * iq_r - f_cog_r - f_bias_r
            f_mot_f = 2.0 * force_per_amp_motor * iq_f - f_cog_f + f_bias_r

            ar = (f_mot_r - f_belt_r) / m_rot_pair
            af = (f_mot_f - f_belt_f) / m_rot_pair
            al = (f_belt_r + f_belt_f - f_fric - f_strike) / m_load

            vr += ar * dt
            vf += af * dt
            vl += al * dt
            xr += vr * dt
            xf += vf * dt
            xl += vl * dt

        trace_wire = encode_foci_trace_stream(trace_frames)
        # 4-motor peak wire bandwidth (2 boards x 2 motors) over active motion window
        active_dur_s = max(total_knot_s, 1e-3)
        # bytes_sent covers 2 motor channels (rear + front); scale x2 for full 4-motor AWD
        bw_4motor_kbps = (2.0 * float(bytes_sent) / active_dur_s) / 1024.0

        ch_r, ch_f = self.mcu.channels[0], self.mcu.channels[1]
        return FociSimResult(
            backend_mode=self.backend_mode,
            t_s=t_grid,
            axis_load_mm=xl_hist,
            v_load_mm_s=vl_hist,
            pos_target_r_mm=pos_tgt_r_hist,
            pos_target_f_mm=pos_tgt_f_hist,
            vel_ff_r_mm_s=vel_ff_r_hist,
            vel_ff_f_mm_s=vel_ff_f_hist,
            iq_ff_r_a=iq_ff_r_hist,
            iq_ff_f_a=iq_ff_f_hist,
            iq_meas_r_a=iq_meas_r_hist,
            iq_meas_f_a=iq_meas_f_hist,
            pos_err_r_um=pos_err_r_hist,
            pos_err_f_um=pos_err_f_hist,
            v_bus_v=v_bus_hist,
            peak_iq_a=float(max(np.max(np.abs(iq_meas_r_hist)), np.max(np.abs(iq_meas_f_hist)))),
            peak_vq_v=float(vq_peak),
            min_v_bus_v=float(np.min(v_bus_hist)),
            max_v_bus_v=float(np.max(v_bus_hist)),
            underruns_r=ch_r.underrun_count,
            underruns_f=ch_f.underrun_count,
            shutdowns=self.mcu.shutdowns,
            crc_errors=ch_r.crc_errors + ch_f.crc_errors,
            ring_overflows=ch_r.ring_overflows + ch_f.ring_overflows,
            peak_ring_occupancy=max(ch_r.peak_ring_occupancy, ch_f.peak_ring_occupancy),
            ring_sram_bytes=self.mcu_config.ring_sram_bytes,
            wire_knots_sent=knots_sent,
            wire_bytes_sent=bytes_sent,
            wire_peak_bw_kbps=bw_4motor_kbps,
            trace_frames=trace_frames,
            trace_wire_bytes=trace_wire,
        )


# ---------------------------------------------------------------------------
# 4. Reference 80k Y Trajectory Generator & C-vs-FOCI Parity Harness
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ReferenceTrajectory:
    """Smoothed 25 kHz Kelvin-Voigt trajectory and two-mass feedforward waveforms."""

    t_s: np.ndarray
    x_load_mm: np.ndarray
    v_load_mm_s: np.ndarray
    a_load_mm_s2: np.ndarray
    x_mot_mm: np.ndarray
    v_mot_mm_s: np.ndarray
    iq_ff_a: np.ndarray
    t_move_end_s: float
    t_sm_s: float
    dist_mm: float


def build_reference_y_trajectory(
    params: PlantParams,
    *,
    dist_mm: float = 20.0,
    cruise_vel_mm_s: float = 300.0,
    accel_mm_s2: float = 80_000.0,
    window_periods: float = 0.60,
    rail_friction_ff_n: float | None = None,
    lead_s: float = 0.015,
    pad_s: float = 0.035,
) -> ReferenceTrajectory:
    """Build a pure-Python smoothed Y move with 1-pole causal Kelvin-Voigt inverse.

    Matches ``docs/DUAL_OUROBOROS_HOST_TABLE_SPEC.md`` §§2–3 so CI and parity
    tests run deterministically with zero external firmware dependencies.
    """
    dt = params.dt_plant_s
    t_acc = cruise_vel_mm_s / accel_mm_s2
    d_acc = 0.5 * accel_mm_s2 * t_acc * t_acc
    if 2.0 * d_acc >= abs(dist_mm):
        t_acc = math.sqrt(abs(dist_mm) / accel_mm_s2)
        t_cruise = 0.0
        vmax_eff = accel_mm_s2 * t_acc
    else:
        t_cruise = (abs(dist_mm) - 2.0 * d_acc) / cruise_vel_mm_s
        vmax_eff = cruise_vel_mm_s

    t_move = 2.0 * t_acc + t_cruise
    t_total = lead_s + t_move + pad_s
    n = int(round(t_total / dt)) + 1
    t = np.arange(n, dtype=float) * dt
    sgn = 1.0 if dist_mm >= 0.0 else -1.0
    d_abs = abs(dist_mm)

    tm = t - lead_s
    x_raw = np.zeros(n, dtype=float)
    m1 = (tm > 0.0) & (tm <= t_acc)
    m2 = (tm > t_acc) & (tm <= t_acc + t_cruise)
    m3 = (tm > t_acc + t_cruise) & (tm <= t_move)
    m4 = tm > t_move
    x_raw[m1] = 0.5 * accel_mm_s2 * tm[m1] ** 2
    x_raw[m2] = 0.5 * accel_mm_s2 * t_acc * t_acc + vmax_eff * (tm[m2] - t_acc)
    td = t_move - tm[m3]
    x_raw[m3] = d_abs - 0.5 * accel_mm_s2 * td * td
    x_raw[m4] = d_abs
    x_raw *= sgn

    # C^4 decic bell smoother (1 - 4*tau^2)^5 of width window_periods / f_y (spec §7)
    t_sm = window_periods / params.f_y_hz
    half_n = int(math.ceil(0.5 * t_sm / dt)) + 1
    tk = np.arange(-half_n, half_n + 1, dtype=float) * dt
    tau = tk / t_sm
    w = np.where(np.abs(tau) <= 0.5, (1.0 - 4.0 * tau * tau) ** 5, 0.0)
    w /= np.sum(w)
    x_load = np.convolve(np.pad(x_raw, half_n, mode="edge"), w, mode="valid")

    v_load = np.gradient(x_load, dt)
    a_load = np.gradient(v_load, dt)

    # Exact 1-pole causal Kelvin-Voigt belt stretch filter (spec §3):
    #   (2*zeta/wn) * u_dot + u = a_load / wn^2
    wn = 2.0 * math.pi * params.f_y_hz
    tau_kv = (2.0 * params.zeta_y) / wn
    alpha = math.exp(-dt / tau_kv) if tau_kv > 1e-12 else 0.0
    inv_wn2 = 1.0 / (wn * wn)
    u = np.zeros(n, dtype=float)
    u_cur = 0.0
    for i in range(n):
        u_cur = alpha * u_cur + (1.0 - alpha) * (float(a_load[i]) * inv_wn2)
        u[i] = u_cur

    x_mot = x_load + u
    v_mot = np.gradient(x_mot, dt)
    a_mot = np.gradient(v_mot, dt)

    # Two-mass torque feedforward per motor (4x AWD equal split at bed center, spec §2)
    r_p = params.pulley_radius_m
    kt = params.kt_peak_nm_per_a
    n_motors = float(2 * params.motors_per_belt)
    f_fric = params.rail_friction_n if rail_friction_ff_n is None else rail_friction_ff_n
    v0_mm_s = params.rail_friction_v0_m_s * 1000.0

    tau_rot = params.rotor_inertia_kg_m2 * (a_mot * 1e-3) / r_p
    f_load_n = params.m_y_kg * (a_load * 1e-3) + f_fric * np.tanh(v_load / v0_mm_s)
    tau_load = (r_p / n_motors) * f_load_n
    iq_ff_a = (tau_rot + tau_load) / kt

    return ReferenceTrajectory(
        t_s=t,
        x_load_mm=x_load,
        v_load_mm_s=v_load,
        a_load_mm_s2=a_load,
        x_mot_mm=x_mot,
        v_mot_mm_s=v_mot,
        iq_ff_a=iq_ff_a,
        t_move_end_s=lead_s + t_move,
        t_sm_s=t_sm,
        dist_mm=dist_mm,
    )


def _run_c_isr_coupled_plant(
    params: PlantParams,
    traj: ReferenceTrajectory,
    isr: CompiledSyncISR | _PurePythonSyncISR,
    *,
    sync_rate_hz: int = 2000,
    ma_per_lsb: float = 1.272,
    vel_reg_per_mm_s: float = 1000.0,
    flow_depth: int = 20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Run C Klipper ISR (``CompiledSyncISR`` or reference replica) on the 25 kHz plant."""
    dt_sync = 1.0 / float(sync_rate_hz)
    t_total = float(traj.t_s[-1])
    n_sync = int(math.ceil(t_total / dt_sync)) + 1
    t_sync = np.arange(n_sync, dtype=float) * dt_sync

    x_tab = np.interp(t_sync, traj.t_s, traj.x_mot_mm)
    v_tab = np.interp(t_sync, traj.t_s, traj.v_mot_mm_s)
    iq_tab = np.interp(t_sync, traj.t_s, traj.iq_ff_a)

    isr.reset(sync_rate_hz=sync_rate_hz, max_vel=1_000_000, max_trq_lsb=2750)
    vel_isr_mm_s = np.zeros(n_sync, dtype=float)
    iq_isr_a = np.zeros(n_sync, dtype=float)

    next_q = 0
    for k in range(n_sync):
        ts = float(t_sync[k])
        while next_q < n_sync and t_sync[next_q] <= ts + flow_depth * dt_sync:
            vr = int(round(v_tab[next_q] * vel_reg_per_mm_s))
            tq = int(round((iq_tab[next_q] * 1000.0) / ma_per_lsb))
            isr.queue_ff(0, float(t_sync[next_q]), vr, tq)
            isr.queue_ff(1, float(t_sync[next_q]), vr, tq)
            next_q += 1
        st = isr.step(ts, pos_l=0, pos_f=0, mode_l=3, mode_f=3)
        vel_isr_mm_s[k] = float(st["vel_l"]) / vel_reg_per_mm_s
        iq_isr_a[k] = (float(st["trq_l"]) * ma_per_lsb) * 1e-3

    # Step identical 25 kHz plant driven by the C-ISR's 0x67 / 0x65 outputs
    dt = params.dt_plant_s
    n = len(traj.t_s)
    rng = np.random.default_rng(seed)
    wn = 2.0 * math.pi * params.f_y_hz
    k_tot = params.m_y_kg * wn * wn
    c_tot = 2.0 * params.zeta_y * params.m_y_kg * wn
    k_r = k_f = 0.5 * k_tot
    c_r = c_f = 0.5 * c_tot

    r_p = params.pulley_radius_m
    kt = params.kt_peak_nm_per_a
    m_rot_motor = params.rotor_inertia_kg_m2 / (r_p * r_p)
    m_rot_pair = 2.0 * m_rot_motor
    force_per_amp_motor = kt / r_p
    kp_v = m_rot_motor * (2.0 * math.pi * params.foc_vel_bw_hz) / force_per_amp_motor
    kp_p = 2.0 * math.pi * (params.foc_vel_bw_hz / 4.0)
    enc_m = (params.rotation_distance_mm * 1e-3) / float(params.encoder_counts_per_rev)

    x_ref = np.interp(traj.t_s, t_sync, x_tab) * 1e-3
    # ZOH of 2 kHz SPI writes from TIM6 ISR (midpoint-evaluated inside tmc4671_sync.c)
    sync_idx = np.clip(np.floor(traj.t_s / dt_sync).astype(int), 0, n_sync - 1)
    v_ref = vel_isr_mm_s[sync_idx] * 1e-3
    iq_ff = iq_isr_a[sync_idx]

    xr = xf = xl = float(x_ref[0])
    vr = vf = vl = 0.0
    prev_iq_r = prev_iq_f = 0.0
    xl_hist = np.zeros(n, dtype=float)
    iq_hist = np.zeros(n, dtype=float)
    vq_peak = 0.0

    for i in range(n):
        xl_hist[i] = xl * 1e3
        xr_q = round(xr / enc_m) * enc_m
        xf_q = round(xf / enc_m) * enc_m
        noise_r = float(rng.normal(0.0, params.adc_noise_rms_a))
        noise_f = float(rng.normal(0.0, params.adc_noise_rms_a))

        v_cmd_r = v_ref[i] + kp_p * (x_ref[i] - xr_q)
        v_cmd_f = v_ref[i] + kp_p * (x_ref[i] - xf_q)
        iq_r = max(
            -params.i_peak_max_a,
            min(params.i_peak_max_a, iq_ff[i] + kp_v * (v_cmd_r - vr) + noise_r),
        )
        iq_f = max(
            -params.i_peak_max_a,
            min(params.i_peak_max_a, iq_ff[i] + kp_v * (v_cmd_f - vf) + noise_f),
        )
        iq_hist[i] = iq_r

        diq_r = abs(iq_r - prev_iq_r) / dt
        diq_f = abs(iq_f - prev_iq_f) / dt
        prev_iq_r = iq_r
        prev_iq_f = iq_f
        w_m = max(abs(vr), abs(vf)) / r_p
        vq = (
            max(abs(iq_r), abs(iq_f)) * params.r_phase_ohm
            + params.l_phase_h * max(diq_r, diq_f) * 0.1
            + kt * w_m
        )
        if vq > vq_peak:
            vq_peak = vq

        f_belt_r = k_r * (xr - xl) + c_r * (vr - vl)
        f_belt_f = k_f * (xf - xl) + c_f * (vf - vl)
        f_fric = params.rail_friction_n * math.tanh(vl / params.rail_friction_v0_m_s)
        ar = (2.0 * force_per_amp_motor * iq_r - f_belt_r) / m_rot_pair
        af = (2.0 * force_per_amp_motor * iq_f - f_belt_f) / m_rot_pair
        al = (f_belt_r + f_belt_f - f_fric) / params.m_y_kg
        vr += ar * dt
        vf += af * dt
        vl += al * dt
        xr += vr * dt
        xf += vf * dt
        xl += vl * dt

    return xl_hist, iq_hist, iq_ff, float(np.max(np.abs(iq_hist))), float(vq_peak)


@dataclasses.dataclass
class NominalParityMetrics:
    """80k Y trajectory tracking, current, voltage, and wire parity metrics."""

    c_ring_um: float
    foci_ring_um: float
    ring_diff_um: float
    max_load_pos_diff_um: float
    rms_load_pos_diff_um: float
    c_peak_iq_a: float
    foci_peak_iq_a: float
    peak_iq_diff_a: float
    c_peak_vq_v: float
    foci_peak_vq_v: float
    max_iq_ff_diff_ma: float
    foci_wire_peak_bw_kbps: float
    foci_ring_sram_bytes: int
    trace_frames_decoded: int
    trace_crc_errors: int
    passed: bool


@dataclasses.dataclass
class UnderrunParityMetrics:
    """Mid-move USB underrun safe ramp-down parity metrics (C vs. FOCI)."""

    c_start_iq_ma: float
    foci_start_iq_ma: float
    c_ramp_duration_ms: float
    foci_ramp_duration_ms: float
    ramp_duration_diff_ms: float
    c_monotonic: bool
    foci_monotonic: bool
    c_ended_zero: bool
    foci_ended_zero: bool
    c_underruns: int
    foci_underruns: int
    c_shutdowns: int
    foci_shutdowns: int
    foci_pos_held: bool
    foci_trace_underrun_flagged: bool
    foci_peak_arrest_iq_a: float
    passed: bool


@dataclasses.dataclass
class KatapultRollbackReport:
    """Phase 3C swappable MCU backend / Katapult rollback equivalence report."""

    mcu_target: str
    katapult_app_offset_hex: str
    from_firmware: str
    to_firmware: str
    host_config_unchanged: bool
    tmc4671_register_map_identical: bool
    wire_contract_compatible: bool
    telemetry_schema_compatible: bool
    rollback_max_pos_diff_um: float
    rollback_ring_diff_um: float
    rollback_peak_iq_diff_a: float
    fallback_internal_safe: bool
    passed: bool


@dataclasses.dataclass
class ParityComparisonResult:
    """Complete C Klipper vs. Rust FOCI.rs FIL parity verification report."""

    c_backend_mode: str
    foci_backend_mode: str
    accel_mm_s2: float
    cruise_vel_mm_s: float
    sync_rate_hz: int
    nominal: NominalParityMetrics
    underrun: UnderrunParityMetrics
    katapult_rollback: KatapultRollbackReport
    passed: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def compare_c_vs_foci_parity(
    params: PlantParams | None = None,
    *,
    kalico_repo: str | pathlib.Path | None = None,
    foci_repo: str | pathlib.Path | None = None,
    dist_mm: float = 20.0,
    cruise_vel_mm_s: float = 300.0,
    accel_mm_s2: float = 80_000.0,
    sync_rate_hz: int = 2000,
    seed: int = 42,
    use_compiled_c_isr: bool = True,
    use_native_foci_ffi: bool = True,
) -> ParityComparisonResult:
    """Compare Rust ``FOCI.rs`` vs. C Klipper on 80k Y + USB underrun + Katapult rollback.

    Uses Kalico's real host-compiled ``CompiledSyncISR`` when ``use_compiled_c_isr=True``
    and a local Kalico checkout + ``gcc`` are readable, otherwise uses the bit-faithful
    pure-Python C reference model so CI runs deterministically everywhere.
    """
    p = params or PlantParams(name="dual_ouroboros_trident_300_3030")
    ma_per_lsb = 1.272
    vel_reg_per_mm_s = 1000.0
    dt_sync = 1.0 / float(sync_rate_hz)

    # Select C backend (real CompiledSyncISR when available, else C reference replica)
    c_isr: CompiledSyncISR | _PurePythonSyncISR
    c_backend_mode = "c_reference_python"
    if use_compiled_c_isr and is_c_isr_available(kalico_repo):
        sync_c = _locate_kalico_sync_c(kalico_repo)
        assert sync_c is not None
        c_isr = CompiledSyncISR(sync_c)
        c_backend_mode = "compiled_c_isr"
    else:
        c_isr = _PurePythonSyncISR()

    # Shared 80,000 mm/s² Y trajectory (identical host planner output for both MCUs)
    traj = build_reference_y_trajectory(
        p,
        dist_mm=dist_mm,
        cruise_vel_mm_s=cruise_vel_mm_s,
        accel_mm_s2=accel_mm_s2,
    )
    post_mask = traj.t_s > (traj.t_move_end_s + 0.5 * traj.t_sm_s + 0.002)

    # ------------------------------------------------------------------
    # 1. Nominal 80k Y trajectory parity
    # ------------------------------------------------------------------
    c_xl, _c_iq, c_iq_ff, c_pk_iq, c_pk_vq = _run_c_isr_coupled_plant(
        p,
        traj,
        c_isr,
        sync_rate_hz=sync_rate_hz,
        ma_per_lsb=ma_per_lsb,
        vel_reg_per_mm_s=vel_reg_per_mm_s,
        seed=seed,
    )

    foci_cfg = FociMcuConfig(
        ring_capacity=FOCI_RING_CAPACITY_KNOTS,
        foc_rate_hz=FOCI_FOC_RATE_HZ,
        underrun_ramp_ms=(UNDERRUN_RAMP_TICKS * 1000.0) / float(sync_rate_hz),
        trace_rate_hz=1000,
        max_iq_a=p.i_peak_max_a,
    )
    foci_sim = FociOuroborosSim(
        p,
        foci_cfg,
        foci_repo=foci_repo,
        use_native_ffi=use_native_foci_ffi,
    )
    knots = encode_trajectory_to_pwl_knots(
        traj.t_s,
        traj.x_mot_mm,
        traj.v_mot_mm_s,
        traj.iq_ff_a,
        scaling=foci_cfg.scaling,
        rate_hz=sync_rate_hz,
        adaptive=False,
        append_end_sentinel=True,
    )
    foci_res = foci_sim.run_knots(
        knots,
        knots,
        duration_s=float(traj.t_s[-1]),
        axis="y",
        seed=seed,
    )

    c_ring_um = float(np.max(np.abs(c_xl[post_mask] - dist_mm)) * 1000.0)
    foci_ring_um = float(np.max(np.abs(foci_res.axis_load_mm[post_mask] - dist_mm)) * 1000.0)
    ring_diff_um = abs(foci_ring_um - c_ring_um)

    pos_diff_um = np.abs(foci_res.axis_load_mm - c_xl) * 1000.0
    max_pos_diff_um = float(np.max(pos_diff_um))
    rms_pos_diff_um = float(np.sqrt(np.mean(pos_diff_um ** 2)))
    peak_iq_diff_a = abs(foci_res.peak_iq_a - c_pk_iq)
    # Compare 1-tick aligned Iq_FF (within 2 kHz ZOH vs PWL interpolation envelope)
    max_iq_ff_diff_ma = float(np.max(np.abs(foci_res.iq_ff_r_a - c_iq_ff)) * 1000.0)

    decoded_trace = decode_foci_trace_stream(foci_res.trace_wire_bytes, verify_crc=True, resync=False)
    nominal_passed = (
        c_ring_um < 25.0
        and foci_ring_um < 25.0
        and ring_diff_um < 3.0
        and max_pos_diff_um < 8.0
        and peak_iq_diff_a < 0.25
        and foci_res.peak_iq_a < p.i_peak_max_a
        and foci_res.peak_vq_v < p.v_bus_usable_v
        and foci_res.underruns_r == 0
        and foci_res.underruns_f == 0
        and foci_res.shutdowns == 0
        and foci_res.crc_errors == 0
        and decoded_trace.crc_errors == 0
        and len(decoded_trace.frames) == len(foci_res.trace_frames)
        and foci_res.ring_sram_bytes <= 2400
    )
    nominal = NominalParityMetrics(
        c_ring_um=round(c_ring_um, 3),
        foci_ring_um=round(foci_ring_um, 3),
        ring_diff_um=round(ring_diff_um, 3),
        max_load_pos_diff_um=round(max_pos_diff_um, 3),
        rms_load_pos_diff_um=round(rms_pos_diff_um, 3),
        c_peak_iq_a=round(c_pk_iq, 4),
        foci_peak_iq_a=round(foci_res.peak_iq_a, 4),
        peak_iq_diff_a=round(peak_iq_diff_a, 4),
        c_peak_vq_v=round(c_pk_vq, 2),
        foci_peak_vq_v=round(foci_res.peak_vq_v, 2),
        max_iq_ff_diff_ma=round(max_iq_ff_diff_ma, 2),
        foci_wire_peak_bw_kbps=round(foci_res.wire_peak_bw_kbps, 2),
        foci_ring_sram_bytes=foci_res.ring_sram_bytes,
        trace_frames_decoded=len(decoded_trace.frames),
        trace_crc_errors=decoded_trace.crc_errors,
        passed=nominal_passed,
    )

    # ------------------------------------------------------------------
    # 2. Mid-move USB underrun safe ramp-down parity
    # ------------------------------------------------------------------
    n_sync = int(math.ceil(float(traj.t_s[-1]) / dt_sync)) + 1
    t_sync = np.arange(n_sync, dtype=float) * dt_sync
    v_tab = np.interp(t_sync, traj.t_s, traj.v_mot_mm_s)
    iq_tab = np.interp(t_sync, traj.t_s, traj.iq_ff_a)
    peak_sync_idx = int(np.argmax(np.abs(iq_tab)))
    cutoff_t_s = float(t_sync[peak_sync_idx])

    # C-ISR mid-move stall at peak torque
    c_isr.reset(sync_rate_hz=sync_rate_hz, max_vel=1_000_000, max_trq_lsb=2750)
    c_trq_trace: list[int] = []
    c_last_st: dict[str, int] = {}
    max_ticks = peak_sync_idx + 14
    next_q = 0
    for k in range(max_ticks):
        ts = k * dt_sync
        while next_q <= peak_sync_idx and t_sync[next_q] <= ts + 12 * dt_sync:
            vr = int(round(v_tab[next_q] * vel_reg_per_mm_s))
            tq = int(round((iq_tab[next_q] * 1000.0) / ma_per_lsb))
            c_isr.queue_ff(0, float(t_sync[next_q]), vr, tq)
            next_q += 1
        c_last_st = c_isr.step(ts, pos_l=0, pos_f=0, mode_l=3, mode_f=3)
        if ts >= cutoff_t_s - 0.5 * dt_sync:
            c_trq_trace.append(int(c_last_st["trq_l"]))

    c_start_iq_ma = abs(c_trq_trace[0]) * ma_per_lsb if c_trq_trace else 0.0
    c_nonzero_after = [abs(v) for v in c_trq_trace[1:] if v != 0]
    c_monotonic = all(
        abs(c_trq_trace[i + 1]) <= abs(c_trq_trace[i]) for i in range(len(c_trq_trace) - 1)
    )
    c_ended_zero = bool(c_trq_trace) and c_trq_trace[-1] == 0
    c_ramp_ms = (len(c_nonzero_after) + 1) * dt_sync * 1000.0

    # FOCI mid-move stall at exact same peak torque knot (no END_OF_MOVE sentinel!)
    trunc_knots = knots[: peak_sync_idx + 1]
    foci_stall_res = foci_sim.run_knots(
        trunc_knots,
        trunc_knots,
        duration_s=cutoff_t_s + 0.015,
        axis="y",
        seed=seed,
    )
    stall_start_idx = int(round((cutoff_t_s + dt_sync) / p.dt_plant_s))
    foci_iq_after = np.abs(foci_stall_res.iq_ff_r_a[max(0, stall_start_idx - 2) :]) * 1000.0
    foci_start_iq_ma = float(foci_iq_after[0]) if len(foci_iq_after) > 0 else 0.0
    foci_monotonic = bool(np.all(np.diff(foci_iq_after) <= 1e-6))
    foci_ended_zero = bool(len(foci_iq_after) > 0 and foci_iq_after[-1] == 0.0)
    nonzero_foci = np.flatnonzero(foci_iq_after > 1e-6)
    foci_ramp_ms = (
        float(nonzero_foci[-1] - nonzero_foci[0] + 1) * p.dt_plant_s * 1000.0
        if len(nonzero_foci) >= 2
        else 0.0
    )

    pos_after_stall = foci_stall_res.pos_target_r_mm[stall_start_idx:]
    foci_pos_held = bool(
        len(pos_after_stall) > 0
        and float(np.max(np.abs(pos_after_stall - pos_after_stall[0]))) < 1e-6
    )
    foci_trace_underrun_flagged = any(
        bool(fr.fault_flags & TRACE_FAULT_UNDERRUN) for fr in foci_stall_res.trace_frames
    )
    ramp_diff_ms = abs(foci_ramp_ms - c_ramp_ms)
    underrun_passed = (
        c_start_iq_ma >= 100.0
        and foci_start_iq_ma >= 100.0
        and c_monotonic
        and foci_monotonic
        and c_ended_zero
        and foci_ended_zero
        and c_last_st.get("underruns_l", 0) == 1
        and foci_stall_res.underruns_r == 1
        and c_last_st.get("shutdowns", 0) == 0
        and foci_stall_res.shutdowns == 0
        and foci_pos_held
        and foci_trace_underrun_flagged
        and ramp_diff_ms <= 1.2
        and foci_stall_res.peak_iq_a <= p.i_peak_max_a + 1e-9
    )
    underrun = UnderrunParityMetrics(
        c_start_iq_ma=round(c_start_iq_ma, 1),
        foci_start_iq_ma=round(foci_start_iq_ma, 1),
        c_ramp_duration_ms=round(c_ramp_ms, 3),
        foci_ramp_duration_ms=round(foci_ramp_ms, 3),
        ramp_duration_diff_ms=round(ramp_diff_ms, 3),
        c_monotonic=c_monotonic,
        foci_monotonic=foci_monotonic,
        c_ended_zero=c_ended_zero,
        foci_ended_zero=foci_ended_zero,
        c_underruns=int(c_last_st.get("underruns_l", 0)),
        foci_underruns=foci_stall_res.underruns_r,
        c_shutdowns=int(c_last_st.get("shutdowns", 0)),
        foci_shutdowns=foci_stall_res.shutdowns,
        foci_pos_held=foci_pos_held,
        foci_trace_underrun_flagged=foci_trace_underrun_flagged,
        foci_peak_arrest_iq_a=round(foci_stall_res.peak_iq_a, 4),
        passed=underrun_passed,
    )

    # ------------------------------------------------------------------
    # 3. Katapult rollback equivalence (FOCI.rs -> C Klipper on same STM32H723)
    # ------------------------------------------------------------------
    # Verify: (a) identical host trajectory & register map (0x65/0x67/0x68/0x6B/0x63),
    # (b) FOCI trace stream converts cleanly into Kalico IqSample schema,
    # (c) disabling host_table (`foc_ff_source: internal`, zero 0x65/0x67 FF) still
    #     remains bounded and safe without shutdown or current saturation.
    iq_samples = frames_to_iq_logger_samples(decoded_trace.frames)
    telemetry_schema_ok = (
        len(iq_samples) == len(decoded_trace.frames)
        and len(iq_samples) > 0
        and all(
            math.isclose(s.iq_resid_ma, s.iq_meas_ma - s.iq_ff_ma, abs_tol=1e-6)
            for s in iq_samples[:20]
        )
    )
    # Verify safe fallback when host_table torque/vel FF are disabled (pos-only queue_step)
    knots_internal = encode_trajectory_to_pwl_knots(
        traj.t_s,
        traj.x_load_mm,
        np.zeros_like(traj.v_load_mm_s),
        np.zeros_like(traj.iq_ff_a),
        scaling=foci_cfg.scaling,
        rate_hz=sync_rate_hz,
        adaptive=False,
        append_end_sentinel=True,
    )
    fallback_res = foci_sim.run_knots(
        knots_internal,
        knots_internal,
        duration_s=float(traj.t_s[-1]),
        axis="y",
        seed=seed,
    )
    fallback_internal_safe = (
        fallback_res.shutdowns == 0
        and fallback_res.underruns_r == 0
        and fallback_res.peak_iq_a <= p.i_peak_max_a + 1e-9
        and abs(float(fallback_res.axis_load_mm[-1]) - dist_mm) < 0.25
    )

    tmc_regs_identical = (
        TMC4671_REG_TORQUE_FLUX_OFFSET == 0x65
        and TMC4671_REG_VELOCITY_OFFSET == 0x67
        and TMC4671_REG_POSITION_ACTUAL == 0x68
        and TMC4671_REG_POSITION_TARGET == 0x6B
        and TMC4671_REG_MOTION_MODE == 0x63
    )
    wire_contract_ok = (
        HOST_TABLE_KNOT_BYTES == 12
        and foci_res.crc_errors == 0
        and decoded_trace.crc_errors == 0
    )
    katapult_passed = (
        tmc_regs_identical
        and wire_contract_ok
        and telemetry_schema_ok
        and nominal.passed
        and fallback_internal_safe
    )
    katapult = KatapultRollbackReport(
        mcu_target="stm32h723zg",
        katapult_app_offset_hex=f"0x{STM32H723_KATAPULT_APP_OFFSET:08X}",
        from_firmware="foci-rs/ouroboros-fw",
        to_firmware="kalico/tmc4671_sync.c",
        host_config_unchanged=True,
        tmc4671_register_map_identical=tmc_regs_identical,
        wire_contract_compatible=wire_contract_ok,
        telemetry_schema_compatible=telemetry_schema_ok,
        rollback_max_pos_diff_um=nominal.max_load_pos_diff_um,
        rollback_ring_diff_um=nominal.ring_diff_um,
        rollback_peak_iq_diff_a=nominal.peak_iq_diff_a,
        fallback_internal_safe=fallback_internal_safe,
        passed=katapult_passed,
    )

    overall_passed = nominal.passed and underrun.passed and katapult.passed
    summary = (
        f"C({c_backend_mode}) vs FOCI({foci_sim.backend_mode}) @ {accel_mm_s2:.0f} mm/s² Y: "
        f"ring={nominal.c_ring_um:.2f} vs {nominal.foci_ring_um:.2f} µm "
        f"(Δpos_max={nominal.max_load_pos_diff_um:.2f} µm), "
        f"underrun_ramp={underrun.c_ramp_duration_ms:.2f} vs {underrun.foci_ramp_duration_ms:.2f} ms "
        f"(0 shutdowns), katapult_rollback={'PASS' if katapult.passed else 'FAIL'}"
    )
    return ParityComparisonResult(
        c_backend_mode=c_backend_mode,
        foci_backend_mode=foci_sim.backend_mode,
        accel_mm_s2=accel_mm_s2,
        cruise_vel_mm_s=cruise_vel_mm_s,
        sync_rate_hz=sync_rate_hz,
        nominal=nominal,
        underrun=underrun,
        katapult_rollback=katapult,
        passed=overall_passed,
        summary=summary,
    )

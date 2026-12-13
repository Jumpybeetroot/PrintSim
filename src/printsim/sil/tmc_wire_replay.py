"""Kalico `tmc4671_sync.py` Host-to-MCU Wire-Protocol Replay Harness.

Closes the binary wire-protocol loop between Kalico's real production host Python
(`klippy/extras/tmc4671_ff_table.py`, `klippy/extras/tmc4671_sync.py`,
`klippy/msgproto.py`) and Kalico's real compiled STM32H7 C-ISR
(`src/tmc4671_sync.c` via :class:`~printsim.sil.kalico_bridge.CompiledSyncISR`).

All MCU commands (`config_tmc4671_sync`, `tmc4671_sync_config_ff`,
`tmc4671_sync_start`, `tmc4671_sync_config_ff_table`, `tmc4671_sync_queue_ff`,
`tmc4671_sync_stop`) are encoded into actual Klipper framed packets
(`[len, seq|0x10, *vlq_payload, crc16_hi, crc16_lo, 0x7E]`) using
`klippy.msgproto.MessageParser` initialized with `build_stm32h723_mcu_dict()`,
verified for framing/CRC-16-CCITT/varint integrity, decoded back out, and
dispatched directly into the compiled C command handlers and `TIM6_DAC_IRQHandler`.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import importlib.util
import json
import math
import pathlib
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .kalico_bridge import CompiledSyncISR, load_kalico_bundle
from .klippy_batch import build_stm32h723_mcu_dict

CLOCK_HZ_DEFAULT = 480_000_000
FF_QUEUE_SIZE = 32  # TMC_SYNC_FF_QUEUE_SIZE in src/tmc4671_sync.c
FF_QUEUE_CAPACITY = FF_QUEUE_SIZE - 1  # one slot kept free
FF_UNDERRUN_RAMP_TICKS = 6  # TMC_SYNC_FF_UNDERRUN_RAMP_TICKS in src/tmc4671_sync.c
FF_TORQUE_HW_CEILING_LSB = 2750  # 3.5 A @ 1.272 mA/LSB hard ceiling in C & host
FF_MAX_VEL_CEILING = 1_000_000  # hard velocity ceiling in src/tmc4671_sync.c


# ---------------------------------------------------------------------------
# Availability & Dynamic Kalico Loaders (OSError-safe)
# ---------------------------------------------------------------------------


def _safe_is_file(path: pathlib.Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def is_tmc_wire_replay_available(kalico_repo: str | pathlib.Path) -> bool:
    """Return True if Kalico sources and `gcc` are available and readable."""
    try:
        root = pathlib.Path(kalico_repo).expanduser().resolve()
    except OSError:
        return False
    required = (
        root / "src" / "tmc4671_sync.c",
        root / "klippy" / "msgproto.py",
        root / "klippy" / "extras" / "tmc4671_sync.py",
        root / "klippy" / "extras" / "tmc4671_ff_table.py",
        root / "klippy" / "extras" / "shaper_defs.py",
    )
    return all(_safe_is_file(p) for p in required) and shutil.which("gcc") is not None


def _load_module_from_path(module_name: str, path: pathlib.Path) -> Any:
    if not _safe_is_file(path):
        raise FileNotFoundError(f"Kalico module not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_kalico_msgproto(kalico_repo: str | pathlib.Path) -> Any:
    """Load Kalico's real `klippy/msgproto.py` without mutating `sys.path`."""
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    return _load_module_from_path("sil_wire_kalico_msgproto", root / "klippy" / "msgproto.py")


def load_kalico_tmc_sync_module(kalico_repo: str | pathlib.Path) -> Any:
    """Load Kalico's real `klippy/extras/tmc4671_sync.py` without mutating `sys.path`."""
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    return _load_module_from_path(
        "sil_wire_kalico_tmc4671_sync",
        root / "klippy" / "extras" / "tmc4671_sync.py",
    )


def create_stm32h723_message_parser(
    kalico_repo: str | pathlib.Path,
    clock_freq_hz: int = CLOCK_HZ_DEFAULT,
) -> tuple[Any, Any]:
    """Instantiate real `klippy.msgproto.MessageParser` with STM32H723 dictionary."""
    msgproto = load_kalico_msgproto(kalico_repo)
    mcu_dict = build_stm32h723_mcu_dict(clock_freq_hz=clock_freq_hz)
    dict_bytes = json.dumps(mcu_dict, separators=(",", ":")).encode("utf-8")
    mp = msgproto.MessageParser()
    mp.process_identify(dict_bytes, decompress=False)
    return msgproto, mp


# ---------------------------------------------------------------------------
# Klipper Binary Wire Framing, CRC-16-CCITT & Varint Codec
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class WireFrameRecord:
    """Single framed Klipper MCU packet emitted by the host."""

    seq: int
    frame: bytes
    command_name: str
    params: dict[str, Any]
    minclock: int = 0
    reqclock: int = 0


def encode_klipper_frame(
    msgproto_mod: Any,
    payload: Sequence[int],
    seq: int = 0,
) -> bytes:
    """Frame a raw Klipper VLQ payload into `[len, seq|0x10, *payload, crc_hi, crc_lo, 0x7E]`."""
    payload_list = [int(b) & 0xFF for b in payload]
    msglen = msgproto_mod.MESSAGE_MIN + len(payload_list)
    if msglen > msgproto_mod.MESSAGE_MAX:
        raise ValueError(
            f"Payload length {len(payload_list)} exceeds MESSAGE_PAYLOAD_MAX "
            f"({msgproto_mod.MESSAGE_PAYLOAD_MAX})"
        )
    seq_byte = (int(seq) & msgproto_mod.MESSAGE_SEQ_MASK) | msgproto_mod.MESSAGE_DEST
    body = [msglen, seq_byte] + payload_list
    crc = msgproto_mod.crc16_ccitt(body)
    return bytes(body + list(crc) + [msgproto_mod.MESSAGE_SYNC])


def encode_command_payload(
    parser: Any,
    cmd_name: str,
    params: dict[str, Any] | Sequence[Any],
) -> list[int]:
    """Encode a single command using real `msgproto.MessageFormat` VLQ encoders."""
    mf = parser.messages_by_name.get(cmd_name)
    if mf is None:
        raise KeyError(f"Unknown Klipper command: {cmd_name}")
    if isinstance(params, dict):
        return list(mf.encode_by_name(**params))
    return list(mf.encode(list(params)))


def encode_command_frame(
    msgproto_mod: Any,
    parser: Any,
    cmd_name: str,
    params: dict[str, Any] | Sequence[Any],
    seq: int = 0,
) -> bytes:
    """Encode a single command into a CRC-protected Klipper binary wire frame."""
    payload = encode_command_payload(parser, cmd_name, params)
    return encode_klipper_frame(msgproto_mod, payload, seq=seq)


def encode_packed_frames(
    msgproto_mod: Any,
    parser: Any,
    commands: Sequence[tuple[str, dict[str, Any] | Sequence[Any]]],
    start_seq: int = 0,
) -> list[bytes]:
    """Pack multiple commands into `<= 64`-byte Klipper frames (matching `serialqueue.c`)."""
    frames: list[bytes] = []
    cur_payload: list[int] = []
    seq = int(start_seq)
    max_payload = msgproto_mod.MESSAGE_PAYLOAD_MAX
    for cmd_name, params in commands:
        encoded = encode_command_payload(parser, cmd_name, params)
        if len(encoded) > max_payload:
            raise ValueError(f"Command '{cmd_name}' payload ({len(encoded)} B) exceeds {max_payload} B")
        if cur_payload and len(cur_payload) + len(encoded) > max_payload:
            frames.append(encode_klipper_frame(msgproto_mod, cur_payload, seq=seq))
            seq = (seq + 1) & msgproto_mod.MESSAGE_SEQ_MASK
            cur_payload = []
        cur_payload.extend(encoded)
    if cur_payload:
        frames.append(encode_klipper_frame(msgproto_mod, cur_payload, seq=seq))
    return frames


def decode_wire_frame(
    msgproto_mod: Any,
    parser: Any,
    frame: bytes | bytearray,
) -> list[dict[str, Any]]:
    """Validate framing + CRC-16-CCITT and decode all commands inside a Klipper wire frame."""
    raw = bytearray(frame)
    pkt_len = parser.check_packet(raw)
    if pkt_len != len(raw):
        raise ValueError(
            f"Invalid Klipper wire frame (check_packet={pkt_len}, len={len(raw)})"
        )
    end_pos = len(raw) - msgproto_mod.MESSAGE_TRAILER_SIZE
    pos = msgproto_mod.MESSAGE_HEADER_SIZE
    decoded: list[dict[str, Any]] = []
    while pos < end_pos:
        msgid, _ = parser.msgid_parser.parse(raw, pos)
        mid = parser.messages_by_id.get(msgid)
        if mid is None:
            raise ValueError(f"Unknown msgid {msgid} in wire frame")
        params, pos = mid.parse(raw, pos)
        params["#name"] = mid.name
        decoded.append(params)
    if pos != end_pos:
        raise ValueError(f"Trailing bytes in Klipper wire frame (pos={pos}, end={end_pos})")
    return decoded


def decode_wire_stream(
    msgproto_mod: Any,
    parser: Any,
    stream: bytes | bytearray,
) -> list[dict[str, Any]]:
    """Decode a concatenated stream of Klipper wire frames with strict CRC validation."""
    buf = bytearray(stream)
    out: list[dict[str, Any]] = []
    offset = 0
    while offset < len(buf):
        view = buf[offset:]
        pkt_len = parser.check_packet(view)
        if pkt_len <= 0:
            raise ValueError(
                f"Corrupt or truncated frame at byte offset {offset} (check_packet={pkt_len})"
            )
        out.extend(decode_wire_frame(msgproto_mod, parser, view[:pkt_len]))
        offset += pkt_len
    return out


# ---------------------------------------------------------------------------
# Extended Compiled C-ISR Wrapper (inherits CompiledSyncISR)
# ---------------------------------------------------------------------------


_WIRE_ISR_HARNESS_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CONFIG_CLOCK_FREQ 480000000u
#define CONFIG_MACH_STM32H7 1

/* Minimal Klipper MCU stubs matching host test harness */
volatile uint8_t kalico_spi_active = 0;
static uint32_t sim_clock = 0;

struct spidev_s { int id; };
static struct spidev_s spi_l = { 1 };
static struct spidev_s spi_f = { 2 };
static void *oid_slots[16];

void *oid_alloc(uint8_t oid, void *t, uint16_t sz) {
    (void)t;
    if (oid >= 16) return NULL;
    if (oid_slots[oid]) free(oid_slots[oid]);
    oid_slots[oid] = calloc(1, sz);
    return oid_slots[oid];
}
void *oid_lookup(uint8_t oid, void *t) {
    (void)t;
    if (oid >= 16) return NULL;
    return oid_slots[oid];
}
struct spidev_s *spidev_oid_lookup(uint8_t oid) { return oid == 1 ? &spi_l : &spi_f; }

static uint32_t reg_l_pos = 0, reg_f_pos = 0;
static uint32_t reg_l_mode = 3, reg_f_mode = 3;
static int32_t reg_l_lag = 0, reg_f_lag = 0;
static int32_t wr_vel_l = 0, wr_vel_f = 0;
static int16_t wr_trq_l = 0, wr_trq_f = 0;
static int16_t wr_flux_l = 0, wr_flux_f = 0;
static int ff_writes = 0;
static uint32_t spi_writes_vel[2] = { 0, 0 };
static uint32_t spi_writes_trq[2] = { 0, 0 };
static int shutdown_calls = 0;

static uint32_t to_be32(uint32_t x) {
    return ((x & 0xffu) << 24) | ((x & 0xff00u) << 8)
         | ((x & 0xff0000u) >> 8) | ((x >> 24) & 0xffu);
}

void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *d) {
    uint32_t v = 0;
    int foll = (spi->id == 2);
    if (d[0] == 0x68) v = foll ? reg_f_pos : reg_l_pos;
    else if (d[0] == 0x6B) v = foll ? (reg_f_pos - (uint32_t)reg_f_lag)
                                    : (reg_l_pos - (uint32_t)reg_l_lag);
    else if (d[0] == 0x63) v = foll ? reg_f_mode : reg_l_mode;
    uint32_t be = to_be32(v);
    memcpy(&d[1], &be, 4);
}

void spidev_transfer(struct spidev_s *spi, uint8_t rx, uint8_t len, uint8_t *d) {
    (void)rx; (void)len;
    int foll = (spi->id == 2);
    uint8_t reg = d[0] & 0x7Fu;
    uint32_t v = ((uint32_t)d[1] << 24) | ((uint32_t)d[2] << 16)
               | ((uint32_t)d[3] << 8) | (uint32_t)d[4];
    if (reg == 0x67) {
        if (foll) wr_vel_f = (int32_t)v; else wr_vel_l = (int32_t)v;
        spi_writes_vel[foll ? 1 : 0]++;
        ff_writes++;
    } else if (reg == 0x65) {
        int16_t tq = (int16_t)(v >> 16);
        int16_t fl = (int16_t)(v & 0xFFFFu);
        if (foll) { wr_trq_f = tq; wr_flux_f = fl; }
        else { wr_trq_l = tq; wr_flux_l = fl; }
        spi_writes_trq[foll ? 1 : 0]++;
        ff_writes++;
    }
}

/* STM32H7 TIM6/NVIC minimal stubs */
typedef struct {
    volatile uint32_t CR1;
    volatile uint32_t CR2;
    volatile uint32_t RESERVED0;
    volatile uint32_t DIER;
    volatile uint32_t SR;
    volatile uint32_t EGR;
    volatile uint32_t RESERVED1[3];
    volatile uint32_t CNT;
    volatile uint32_t PSC;
    volatile uint32_t ARR;
} TIM_TypeDef;
static TIM_TypeDef fake_tim6;
#define TIM6 (&fake_tim6)
#define TIM_CR1_CEN 1u
#define TIM_DIER_UIE 1u
#define TIM_SR_UIF 1u
#define TIM_EGR_UG 1u
typedef struct { volatile uint32_t APB1LENR; } RCC_TypeDef;
static RCC_TypeDef fake_rcc;
#define RCC (&fake_rcc)
#define RCC_APB1LENR_TIM6EN 1u
#define TIM6_DAC_IRQn 54
static inline void NVIC_SetPriority(int n, int p) { (void)n; (void)p; }
static inline void NVIC_EnableIRQ(int n) { (void)n; }
static inline void NVIC_DisableIRQ(int n) { (void)n; }
static inline void armcm_enable_irq(void (*fn)(void), int n, int p) { (void)fn; (void)n; (void)p; }
static inline void enable_pclock(uint32_t periph) { (void)periph; }
#define TIM6_BASE 0u
static inline void __disable_irq(void) {}
static inline void __enable_irq(void) {}
static inline void __DSB(void) {}
static inline uint32_t get_pclock_frequency(uint32_t p) { (void)p; return 240000000u; }
static inline uint32_t timer_read_time(void) { return sim_clock; }
static inline uint32_t be32_to_cpu(uint32_t x) { return to_be32(x); }
static inline uint32_t cpu_to_be32(uint32_t x) { return to_be32(x); }
static inline void try_shutdown(const char *msg) { (void)msg; shutdown_calls++; }
#define DECL_COMMAND(fn, msg)
#define DECL_SHUTDOWN(fn)
#define sendf(...) ((void)0)

#include "tmc4671_sync.c"

void sil_clear_all(void) {
    for (int i = 0; i < 16; i++) {
        if (oid_slots[i]) {
            free(oid_slots[i]);
            oid_slots[i] = NULL;
        }
    }
    sync_global = NULL;
    sim_clock = 0;
    reg_l_pos = 0; reg_f_pos = 0;
    reg_l_mode = 3; reg_f_mode = 3;
    reg_l_lag = 0; reg_f_lag = 0;
    wr_vel_l = 0; wr_vel_f = 0;
    wr_trq_l = 0; wr_trq_f = 0;
    wr_flux_l = 0; wr_flux_f = 0;
    ff_writes = 0;
    spi_writes_vel[0] = spi_writes_vel[1] = 0;
    spi_writes_trq[0] = spi_writes_trq[1] = 0;
    shutdown_calls = 0;
    memset(&fake_tim6, 0, sizeof(fake_tim6));
}

void sil_reset(uint32_t sync_rate_hz, int32_t max_vel, uint16_t max_trq_lsb) {
    sil_clear_all();

    uint32_t rest_ticks = CONFIG_CLOCK_FREQ / (sync_rate_hz ? sync_rate_hz : 1000u);
    uint32_t cfg[9] = { 1, 1, 2, 10, TMC_SYNC_MODE_FEEDFORWARD, 0, 0, 500, 0 };
    command_config_tmc4671_sync(cfg);

    uint32_t ff[6] = { 1, 0, 0, 0, (uint32_t)max_vel, (uint32_t)max_trq_lsb };
    command_tmc4671_sync_config_ff(ff);

    uint32_t st[4] = { 1, 0, rest_ticks, 0 };
    command_tmc4671_sync_start(st);

    uint32_t tbl[6] = { 1, 1, 16, 1, 8, 16 };
    command_tmc4671_sync_config_ff_table(tbl);

    /* Open mode gate (valid_mode_ticks reaches 2) */
    sim_clock = 0; fake_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();
    sim_clock = rest_ticks; fake_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();
    ff_writes = 0;
    spi_writes_vel[0] = spi_writes_vel[1] = 0;
    spi_writes_trq[0] = spi_writes_trq[1] = 0;
}

void sil_queue_ff(uint8_t motor, uint32_t clk, int32_t vel, int32_t torque_lsb) {
    uint32_t args[5] = { 1, (uint32_t)motor, clk, (uint32_t)vel, (uint32_t)torque_lsb };
    command_tmc4671_sync_queue_ff(args);
}

void sil_step(uint32_t clk, uint32_t pos_l, uint32_t pos_f, uint32_t mode_l, uint32_t mode_f) {
    sim_clock = clk;
    reg_l_pos = pos_l;
    reg_f_pos = pos_f;
    reg_l_mode = mode_l;
    reg_f_mode = mode_f;
    fake_tim6.SR = TIM_SR_UIF;
    TIM6_DAC_IRQHandler();
}

int32_t sil_get_vel_l(void) { return wr_vel_l; }
int32_t sil_get_vel_f(void) { return wr_vel_f; }
int32_t sil_get_trq_l(void) { return (int32_t)wr_trq_l; }
int32_t sil_get_trq_f(void) { return (int32_t)wr_trq_f; }
int32_t sil_get_flux_l(void) { return (int32_t)wr_flux_l; }
int32_t sil_get_flux_f(void) { return (int32_t)wr_flux_f; }
int32_t sil_get_ff_writes(void) { return ff_writes; }
int32_t sil_get_shutdowns(void) { return shutdown_calls; }

uint32_t sil_get_underruns(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return sync_global->ft[motor].underruns;
}
uint32_t sil_get_rejected(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return sync_global->ft[motor].rejected;
}
uint32_t sil_get_applied(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return sync_global->ft[motor].applied;
}
uint32_t sil_get_queued(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return (uint32_t)((sync_global->ft[motor].tail - sync_global->ft[motor].head)
                      & TMC_SYNC_FF_QUEUE_MASK);
}
int32_t sil_get_polarity(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return (int32_t)sync_global->ft[motor].polarity;
}
uint32_t sil_get_fault(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return (uint32_t)sync_global->ft[motor].fault;
}
uint32_t sil_get_underrun_ramp_rem(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return (uint32_t)sync_global->ft[motor].underrun_ramp_rem;
}
uint32_t sil_get_ff_table_enable(void) {
    if (!sync_global) return 0;
    return (uint32_t)sync_global->ff_table_enable;
}
uint32_t sil_get_rest_time(void) {
    if (!sync_global) return 0;
    return sync_global->rest_time;
}
int32_t sil_get_max_vel(void) {
    if (!sync_global) return 0;
    return sync_global->ff_max_vel;
}
uint32_t sil_get_max_torque_lsb(void) {
    if (!sync_global) return 0;
    return (uint32_t)sync_global->ff_max_torque_lsb;
}
int32_t sil_get_pos_offset(void) {
    if (!sync_global) return 0;
    return sync_global->pos_offset;
}
uint32_t sil_get_sync_mode(void) {
    if (!sync_global) return 0;
    return (uint32_t)sync_global->sync_mode;
}
uint32_t sil_get_cycle_count(void) {
    if (!sync_global) return 0;
    return sync_global->cycle_count;
}
uint32_t sil_get_spi_writes_vel(uint8_t motor) {
    return motor < 2 ? spi_writes_vel[motor] : 0;
}
uint32_t sil_get_spi_writes_trq(uint8_t motor) {
    return motor < 2 ? spi_writes_trq[motor] : 0;
}
"""


class CompiledWireSyncISR(CompiledSyncISR):
    """`CompiledSyncISR` subclass exposing exact C ring/rejection/SPI counters."""

    def __init__(self, sync_c_path: pathlib.Path, cache_dir: pathlib.Path | None = None):
        if not _safe_is_file(sync_c_path):
            raise FileNotFoundError(f"tmc4671_sync.c not found at {sync_c_path}")
        src_bytes = sync_c_path.read_bytes()
        digest = hashlib.sha256(src_bytes + _WIRE_ISR_HARNESS_C.encode("utf-8")).hexdigest()[:16]
        if cache_dir is None:
            cache_dir = pathlib.Path(__file__).resolve().parents[3] / ".cache" / "sil"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"tmc4671_sync_wire_{digest}.so"

        if not so_path.is_file():
            with tempfile.TemporaryDirectory() as td:
                tmp = pathlib.Path(td)
                (tmp / "tmc4671_sync.c").write_bytes(src_bytes)
                (tmp / "board").mkdir()
                (tmp / "stm32").mkdir()
                (tmp / "generic").mkdir()
                for hdr in (
                    "autoconf.h",
                    "basecmd.h",
                    "byteorder.h",
                    "command.h",
                    "sched.h",
                    "spicmds.h",
                    "board/misc.h",
                    "stm32/internal.h",
                    "generic/armcm_boot.h",
                ):
                    (tmp / hdr).write_text("/* provided by SIL wire harness */\n")
                harness = tmp / "wire_harness.c"
                harness.write_text(_WIRE_ISR_HARNESS_C)
                cmd = [
                    "gcc",
                    "-O2",
                    "-shared",
                    "-fPIC",
                    "-std=gnu99",
                    "-Wno-unused-function",
                    "-Wno-unused-parameter",
                    f"-I{tmp}",
                    str(harness),
                    "-o",
                    str(so_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Failed to compile tmc4671_sync.c wire harness:\n{proc.stderr}"
                    )

        lib = ctypes.CDLL(str(so_path))
        lib.sil_clear_all.argtypes = []
        lib.sil_reset.argtypes = [ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint16]
        lib.sil_queue_ff.argtypes = [
            ctypes.c_uint8,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.sil_step.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        for fn_name in (
            "sil_get_vel_l",
            "sil_get_vel_f",
            "sil_get_trq_l",
            "sil_get_trq_f",
            "sil_get_flux_l",
            "sil_get_flux_f",
            "sil_get_ff_writes",
            "sil_get_shutdowns",
            "sil_get_max_vel",
            "sil_get_pos_offset",
        ):
            getattr(lib, fn_name).restype = ctypes.c_int32
        for fn_name in (
            "sil_get_ff_table_enable",
            "sil_get_rest_time",
            "sil_get_max_torque_lsb",
            "sil_get_sync_mode",
            "sil_get_cycle_count",
        ):
            getattr(lib, fn_name).restype = ctypes.c_uint32
        for fn_name in (
            "sil_get_underruns",
            "sil_get_rejected",
            "sil_get_applied",
            "sil_get_queued",
            "sil_get_fault",
            "sil_get_underrun_ramp_rem",
            "sil_get_spi_writes_vel",
            "sil_get_spi_writes_trq",
        ):
            fn = getattr(lib, fn_name)
            fn.argtypes = [ctypes.c_uint8]
            fn.restype = ctypes.c_uint32
        lib.sil_get_polarity.argtypes = [ctypes.c_uint8]
        lib.sil_get_polarity.restype = ctypes.c_int32

        self._lib = lib
        self.so_path = so_path

    def clear_all(self) -> None:
        self._lib.sil_clear_all()

    def step_clock(
        self,
        clock_ticks: int,
        pos_l: int = 0,
        pos_f: int = 0,
        mode_l: int = 3,
        mode_f: int = 3,
    ) -> dict[str, int]:
        """Advance TIM6 ISR at an exact 32-bit MCU clock tick."""
        self._lib.sil_step(
            int(clock_ticks) & 0xFFFFFFFF,
            int(pos_l) & 0xFFFFFFFF,
            int(pos_f) & 0xFFFFFFFF,
            int(mode_l) & 0xFF,
            int(mode_f) & 0xFF,
        )
        return self.sync_state()

    def ff_table_status(self, motor: int = 0) -> dict[str, int]:
        """Read exact C `struct tmc4671_ff_table` status counters for `motor` (0 or 1)."""
        m = 1 if motor else 0
        return {
            "motor": m,
            "enable": int(self._lib.sil_get_ff_table_enable()),
            "queued": int(self._lib.sil_get_queued(m)),
            "polarity": int(self._lib.sil_get_polarity(m)),
            "fault": int(self._lib.sil_get_fault(m)),
            "applied": int(self._lib.sil_get_applied(m)),
            "underruns": int(self._lib.sil_get_underruns(m)),
            "rejected": int(self._lib.sil_get_rejected(m)),
            "underrun_ramp_rem": int(self._lib.sil_get_underrun_ramp_rem(m)),
        }

    def sync_state(self) -> dict[str, int]:
        """Snapshot full C-ISR register outputs and ring/SPI telemetry."""
        return {
            "vel_l": int(self._lib.sil_get_vel_l()),
            "vel_f": int(self._lib.sil_get_vel_f()),
            "trq_l": int(self._lib.sil_get_trq_l()),
            "trq_f": int(self._lib.sil_get_trq_f()),
            "flux_l": int(self._lib.sil_get_flux_l()),
            "flux_f": int(self._lib.sil_get_flux_f()),
            "ff_writes": int(self._lib.sil_get_ff_writes()),
            "shutdowns": int(self._lib.sil_get_shutdowns()),
            "underruns_l": int(self._lib.sil_get_underruns(0)),
            "underruns_f": int(self._lib.sil_get_underruns(1)),
            "rejected_l": int(self._lib.sil_get_rejected(0)),
            "rejected_f": int(self._lib.sil_get_rejected(1)),
            "applied_l": int(self._lib.sil_get_applied(0)),
            "applied_f": int(self._lib.sil_get_applied(1)),
            "queued_l": int(self._lib.sil_get_queued(0)),
            "queued_f": int(self._lib.sil_get_queued(1)),
            "ff_table_enable": int(self._lib.sil_get_ff_table_enable()),
            "rest_time": int(self._lib.sil_get_rest_time()),
            "max_vel": int(self._lib.sil_get_max_vel()),
            "max_torque_lsb": int(self._lib.sil_get_max_torque_lsb()),
            "pos_offset": int(self._lib.sil_get_pos_offset()),
            "sync_mode": int(self._lib.sil_get_sync_mode()),
            "cycle_count": int(self._lib.sil_get_cycle_count()),
            "spi_writes_vel_l": int(self._lib.sil_get_spi_writes_vel(0)),
            "spi_writes_vel_f": int(self._lib.sil_get_spi_writes_vel(1)),
            "spi_writes_trq_l": int(self._lib.sil_get_spi_writes_trq(0)),
            "spi_writes_trq_f": int(self._lib.sil_get_spi_writes_trq(1)),
        }


# ---------------------------------------------------------------------------
# Decoded Klipper Command -> Real C-ISR Dispatcher
# ---------------------------------------------------------------------------


_COMMAND_ARG_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "config_tmc4671_sync": (
        "command_config_tmc4671_sync",
        (
            "oid",
            "leader_spi_oid",
            "follower_spi_oid",
            "traj_decim",
            "sync_mode",
            "eq_gain_q16",
            "eq_deadband",
            "max_trim",
            "slosh_gain_q8",
        ),
    ),
    "tmc4671_sync_config_eq": (
        "command_tmc4671_sync_config_eq",
        (
            "oid",
            "eq_gain_q16",
            "eq_deadband",
            "max_trim",
            "lpf_alpha_q16",
            "freeze_vel",
            "freeze_accel",
            "zoh_lead",
        ),
    ),
    "tmc4671_sync_config_ff": (
        "command_tmc4671_sync_config_ff",
        (
            "oid",
            "vel_gain_q16",
            "accel_gain_q16",
            "accel_lpf_alpha_q16",
            "max_vel",
            "max_torque_lsb",
        ),
    ),
    "tmc4671_sync_config_fw": (
        "command_tmc4671_sync_config_fw",
        ("oid", "vel_knee", "slope_q16", "max_flux_lsb"),
    ),
    "tmc4671_sync_config_recoil": (
        "command_tmc4671_sync_config_recoil",
        ("oid", "w2_q16", "damp_q16", "gain_q16"),
    ),
    "tmc4671_sync_config_guard": (
        "command_tmc4671_sync_config_guard",
        ("oid", "div_thresh_lsb", "div_ticks"),
    ),
    "tmc4671_sync_config_ff_table": (
        "command_tmc4671_sync_config_ff_table",
        ("oid", "enable", "max_gap_ticks", "polarity", "guard_ticks", "min_delta"),
    ),
    "tmc4671_sync_queue_ff": (
        "command_tmc4671_sync_queue_ff",
        ("oid", "motor", "clock", "vel", "torque"),
    ),
    "tmc4671_sync_start": (
        "command_tmc4671_sync_start",
        ("oid", "clock", "rest_ticks", "pos_offset"),
    ),
    "tmc4671_sync_stop": ("command_tmc4671_sync_stop", ("oid",)),
    "tmc4671_sync_pause": ("command_tmc4671_sync_pause", ("oid",)),
    "tmc4671_sync_resume": ("command_tmc4671_sync_resume", ("oid",)),
    "tmc4671_sync_status": ("command_tmc4671_sync_status", ("oid",)),
    "tmc4671_sync_ff_table_status": ("command_tmc4671_sync_ff_table_status", ("oid", "motor")),
}


def dispatch_decoded_command(isr: CompiledSyncISR, decoded: dict[str, Any]) -> bool:
    """Dispatch a decoded Klipper command dict directly into `CompiledSyncISR` C handlers.

    Works with both plain :class:`CompiledSyncISR` and :class:`CompiledWireSyncISR`.
    Returns True if the command was dispatched to `src/tmc4671_sync.c`, False if unrelated.
    """
    cmd_name = decoded.get("#name", "")
    spec = _COMMAND_ARG_SPECS.get(cmd_name)
    if spec is None:
        return False
    c_sym, field_names = spec
    fn = getattr(isr._lib, c_sym)
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    fn.restype = None
    vals = [int(decoded[k]) & 0xFFFFFFFF for k in field_names]
    arr = (ctypes.c_uint32 * len(vals))(*vals)
    fn(arr)
    return True


def dispatch_wire_frame(
    msgproto_mod: Any,
    parser: Any,
    isr: CompiledSyncISR,
    frame: bytes | bytearray,
) -> list[dict[str, Any]]:
    """Verify CRC/framing, decode every command in `frame`, and dispatch into `isr`."""
    decoded = decode_wire_frame(msgproto_mod, parser, frame)
    for cmd in decoded:
        dispatch_decoded_command(isr, cmd)
    return decoded


# ---------------------------------------------------------------------------
# Real Kalico Host `TMC4671Sync` Wire-Capture Harness
# ---------------------------------------------------------------------------


class _WireCommand:
    """Minimal Klipper `CommandWrapper` that encodes every `.send()` into a binary wire frame."""

    def __init__(self, mcu: _WireMCU, msgformat: str, query_reply: Callable[[list[Any]], dict[str, Any]] | None = None):
        self._mcu = mcu
        self._mf = mcu.parser.lookup_command(msgformat)
        self._query_reply = query_reply

    def send(self, data: Sequence[Any] = (), minclock: int = 0, reqclock: int = 0) -> Any:
        params_list = list(data)
        payload = self._mf.encode(params_list)
        seq = self._mcu.next_seq()
        frame = encode_klipper_frame(self._mcu.msgproto, payload, seq=seq)
        if self._mcu.parser.check_packet(frame) != len(frame):
            raise RuntimeError(f"Self-check failed for encoded wire frame '{self._mf.name}'")
        params_dict = {name: val for (name, _), val in zip(self._mf.param_names, params_list)}
        self._mcu.frames.append(
            WireFrameRecord(
                seq=seq,
                frame=frame,
                command_name=self._mf.name,
                params=params_dict,
                minclock=int(minclock),
                reqclock=int(reqclock),
            )
        )
        if self._query_reply is not None:
            return self._query_reply(params_list)
        return None


class _WireMCU:
    """Host-side MCU transport backed by real `klippy.msgproto.MessageParser`."""

    def __init__(self, msgproto_mod: Any, parser: Any, clock_freq_hz: int = CLOCK_HZ_DEFAULT):
        self.msgproto = msgproto_mod
        self.parser = parser
        self.clock_freq_hz = int(clock_freq_hz)
        self._next_oid = 1
        self._seq = 0
        self.frames: list[WireFrameRecord] = []
        self.config_frames: list[WireFrameRecord] = []
        self.restart_frames: list[WireFrameRecord] = []

    def next_seq(self) -> int:
        seq = self._seq
        self._seq = (self._seq + 1) & self.msgproto.MESSAGE_SEQ_MASK
        return seq

    def create_oid(self) -> int:
        oid = self._next_oid
        self._next_oid += 1
        return oid

    def alloc_command_queue(self) -> object:
        return object()

    def add_config_cmd(self, cmd_str: str, on_restart: bool = False) -> None:
        payload = self.parser.create_command(cmd_str)
        seq = self.next_seq()
        frame = encode_klipper_frame(self.msgproto, payload, seq=seq)
        decoded = decode_wire_frame(self.msgproto, self.parser, frame)[0]
        cmd_name = decoded["#name"]
        params = {k: v for k, v in decoded.items() if k != "#name"}
        rec = WireFrameRecord(seq=seq, frame=frame, command_name=cmd_name, params=params)
        if on_restart:
            self.restart_frames.append(rec)
        else:
            self.config_frames.append(rec)
            self.frames.append(rec)

    def lookup_command(self, msgformat: str, cq: Any = None) -> _WireCommand:
        del cq
        return _WireCommand(self, msgformat)

    def lookup_query_command(
        self,
        msgformat: str,
        respformat: str,
        oid: int | None = None,
        cq: Any = None,
    ) -> _WireCommand:
        del respformat, oid, cq
        return _WireCommand(self, msgformat, query_reply=lambda _p: {})

    def print_time_to_clock(self, print_time: float) -> int:
        return int(round(float(print_time) * self.clock_freq_hz))

    def seconds_to_clock(self, seconds: float) -> int:
        return int(round(float(seconds) * self.clock_freq_hz))

    def estimated_print_time(self, eventtime: float) -> float:
        return float(eventtime)

    def get_query_slot(self, print_time: float) -> int:
        return self.print_time_to_clock(print_time)


class _FakeReactor:
    NEVER = 999999999999.9

    def monotonic(self) -> float:
        return 0.0

    def register_callback(self, cb: Any) -> None:
        del cb

    def register_timer(self, cb: Any, waketime: float) -> object:
        del cb, waketime
        return object()

    def update_timer(self, timer: Any, waketime: float) -> None:
        del timer, waketime

    def pause(self, waketime: float) -> float:
        return waketime


class _FakeGCode:
    class error(Exception):
        pass

    def __init__(self) -> None:
        self.commands: dict[str, Any] = {}
        self.responses: list[str] = []

    def register_command(self, name: str, func: Any, desc: str = "") -> None:
        del desc
        self.commands[name] = func


class _FakeGCodeCmd:
    error = _FakeGCode.error

    def __init__(self, params: dict[str, Any] | None = None):
        self._params = dict(params or {})
        self.messages: list[str] = []

    def get(self, name: str, default: Any = None) -> Any:
        return self._params.get(name, default)

    def get_int(self, name: str, default: int = 0, minval: int | None = None, maxval: int | None = None) -> int:
        val = int(self._params.get(name, default))
        if minval is not None and val < minval:
            raise self.error(f"{name} < {minval}")
        if maxval is not None and val > maxval:
            raise self.error(f"{name} > {maxval}")
        return val

    def respond_info(self, msg: str) -> None:
        self.messages.append(msg)


class _FakeMotionQueuing:
    def __init__(self) -> None:
        self.callbacks: list[Any] = []

    def register_flush_callback(self, cb: Any) -> None:
        self.callbacks.append(cb)

    def unregister_flush_callback(self, cb: Any) -> None:
        if cb in self.callbacks:
            self.callbacks.remove(cb)


class _FakeStepper:
    def __init__(self, name: str, start_pos: float = 0.0):
        self._name = name
        self._pos = float(start_pos)

    def get_name(self) -> str:
        return self._name

    def get_commanded_position(self) -> float:
        return self._pos


class _FakeRail:
    def __init__(self, lo: float = 0.0, hi: float = 300.0):
        self._lo = float(lo)
        self._hi = float(hi)

    def get_range(self) -> tuple[float, float]:
        return self._lo, self._hi


# Dynamically attach module name ending in `.corexy` so TMC4671Sync detects CoreXY kinematics
class _FakeCoreXYKinematics:
    def __init__(self, stepper_x: _FakeStepper, stepper_y: _FakeStepper):
        self._steppers = [stepper_x, stepper_y]
        self.rails = [_FakeRail(0.0, 300.0), _FakeRail(0.0, 300.0)]

    def get_steppers(self) -> list[_FakeStepper]:
        return list(self._steppers)


_FakeCoreXYKinematics.__module__ = "klippy.kinematics.corexy"


class _FakeToolhead:
    def __init__(self, kin: _FakeCoreXYKinematics, max_velocity: float = 800.0, max_accel: float = 80_000.0):
        self._kin = kin
        self.max_velocity = float(max_velocity)
        self.max_accel = float(max_accel)
        self._last_move_time = 0.0

    def get_kinematics(self) -> _FakeCoreXYKinematics:
        return self._kin

    def get_last_move_time(self) -> float:
        return self._last_move_time

    def wait_moves(self) -> None:
        pass


class _FakeTmcSpi:
    def __init__(self, mcu: _WireMCU):
        self.spi = self
        self._mcu = mcu

    def get_mcu(self) -> _WireMCU:
        return self._mcu


class _FakeMcuTmc:
    def __init__(self, mcu: _WireMCU, limit_lsb: int = 0):
        self.tmc_spi = _FakeTmcSpi(mcu)
        self._regs: dict[str, int] = {
            "CHIPINFO_SI_TYPE": 0x34363731,
            "MOTOR_TYPE_N_POLE_PAIRS": (3 << 16) | 50,
            "PID_TORQUE_FLUX_LIMITS": int(limit_lsb),
            "PID_POSITION_TARGET": 0,
            "PID_POSITION_ACTUAL": 0,
        }
        self.name_to_reg: dict[str, tuple[int, int | None]] = {
            "PID_TORQUE_FLUX_LIMITS": (0x5E, None),
            "PID_POSITION_TARGET": (0x68, None),
            "PID_POSITION_ACTUAL": (0x6B, None),
        }

    def get_register(self, name: str) -> int:
        return self._regs.get(name, 0)

    def set_register(self, name: str, val: int, print_time: float | None = None) -> None:
        del print_time
        self._regs[name] = int(val)

    def set_register_once(self, name: str, val: int, print_time: float | None = None) -> None:
        del print_time
        self._regs[name] = int(val)

    def get_fields(self) -> Any:
        class _Fields:
            def __init__(self, regs: dict[str, int]):
                self.registers = dict(regs)

        return _Fields(self._regs)


class _FakeCurrentHelper:
    def __init__(self, current_scale: float = 1.272, run_current: float = 0.0):
        self.current_scale = float(current_scale)
        self.run_current = float(run_current)
        self.homing_current = float(run_current)


class _FakeTmcDriver:
    # Protocol harness begins after the separate driver commissioning phase.
    init_done = True
    alignment_done = True

    def __init__(self, mcu: _WireMCU, spi_oid: int, current_scale: float = 1.272, run_current: float = 0.0):
        self._spi_oid = int(spi_oid)
        self.mcu_tmc = _FakeMcuTmc(mcu, limit_lsb=int(round(run_current * 1000.0 / current_scale)))
        self.current_helper = _FakeCurrentHelper(current_scale=current_scale, run_current=run_current)

    def get_spi_oid(self) -> int:
        return self._spi_oid


class _FakePrinter:
    command_error = _FakeGCode.error

    def __init__(self, objects: dict[str, Any]):
        self._objects = dict(objects)
        self._reactor = _FakeReactor()
        self.events: dict[str, list[Any]] = {}
        self.shutdowns: list[str] = []

    def get_reactor(self) -> _FakeReactor:
        return self._reactor

    def lookup_object(self, name: str, default: Any = None) -> Any:
        if name in self._objects:
            return self._objects[name]
        if default is not None:
            return default
        return None

    def register_event_handler(self, event: str, cb: Any) -> None:
        self.events.setdefault(event, []).append(cb)

    def invoke_shutdown(self, msg: str) -> None:
        self.shutdowns.append(msg)


class _FakeConfig:
    class error(Exception):
        pass

    def __init__(self, printer: _FakePrinter, name: str, values: dict[str, Any]):
        self._printer = printer
        self._name = name
        self._values = dict(values)

    def get_printer(self) -> _FakePrinter:
        return self._printer

    def get_name(self) -> str:
        return self._name

    def has_section(self, section: str) -> bool:
        del section
        return False

    def get(self, key: str, default: Any = _FakeReactor.NEVER) -> Any:
        if key in self._values:
            return self._values[key]
        if default is not _FakeReactor.NEVER:
            return default
        raise self.error(f"Missing required option '{key}'")

    def getchoice(self, key: str, choices: dict[str, Any], default: Any = _FakeReactor.NEVER) -> Any:
        raw = self.get(key, default)
        if raw not in choices:
            raise self.error(f"Invalid choice '{raw}' for '{key}'")
        return choices[raw]

    def getint(self, key: str, default: Any = _FakeReactor.NEVER, **kw: Any) -> Any:
        del kw
        val = self.get(key, default)
        return None if val is None else int(val)

    def getfloat(self, key: str, default: Any = _FakeReactor.NEVER, **kw: Any) -> Any:
        del kw
        val = self.get(key, default)
        return None if val is None else float(val)

    def getboolean(self, key: str, default: Any = _FakeReactor.NEVER) -> bool:
        val = self.get(key, default)
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in ("1", "true", "yes", "on")


class HostTmcSyncWireHarness:
    """Runs Kalico's real `TMC4671Sync` host class and captures framed binary MCU packets."""

    def __init__(
        self,
        kalico_repo: str | pathlib.Path,
        *,
        sync_rate_hz: int = 2000,
        clock_freq_hz: int = CLOCK_HZ_DEFAULT,
        f_x_hz: float = 180.6,
        f_y_hz: float = 114.6,
        rotor_gain_ma_per_m_s2: float = 12.0,
        load_x_gain_ma_per_m_s2: float = 6.0,
        load_y_gain_ma_per_m_s2: float = 10.0,
        rail_friction_ff_n: float = 2.0,
        vel_pole_ratio: float = 500.0,
        current_scale_ma_lsb: float = 1.272,
        max_torque_ma: float = 3500.0,
        motor_burst_current_ma: float = 3500.0,
        run_current_a: float = 0.0,
        polarity: str = "same",
        belt_inverse_mode: str = "kelvin_voigt",
        start_x_mm: float = 150.0,
        start_y_mm: float = 150.0,
    ):
        self.kalico_repo = pathlib.Path(kalico_repo).expanduser().resolve()
        self.sync_rate_hz = int(sync_rate_hz)
        self.clock_freq_hz = int(clock_freq_hz)
        self.msgproto, self.parser = create_stm32h723_message_parser(
            self.kalico_repo, clock_freq_hz=self.clock_freq_hz
        )
        self.tmc_sync_mod = load_kalico_tmc_sync_module(self.kalico_repo)
        self.mcu = _WireMCU(self.msgproto, self.parser, clock_freq_hz=self.clock_freq_hz)

        # CoreXY belt coordinates at start: A = x + y, B = x - y
        pos_a0 = start_x_mm + start_y_mm
        pos_b0 = start_x_mm - start_y_mm
        self.stepper_x = _FakeStepper("stepper_x", start_pos=pos_a0)
        self.stepper_y = _FakeStepper("stepper_y", start_pos=pos_b0)
        kin = _FakeCoreXYKinematics(self.stepper_x, self.stepper_y)
        self.toolhead = _FakeToolhead(kin, max_velocity=800.0, max_accel=80_000.0)
        self.motion_queuing = _FakeMotionQueuing()
        self.gcode = _FakeGCode()

        self.leader = _FakeTmcDriver(
            self.mcu, spi_oid=1, current_scale=current_scale_ma_lsb, run_current=run_current_a
        )
        self.follower = _FakeTmcDriver(
            self.mcu, spi_oid=2, current_scale=current_scale_ma_lsb, run_current=run_current_a
        )
        self.printer = _FakePrinter(
            {
                "gcode": self.gcode,
                "toolhead": self.toolhead,
                "motion_queuing": self.motion_queuing,
                "tmc4671 stepper_x": self.leader,
                "tmc4671 stepper_y": self.follower,
            }
        )
        cfg_values: dict[str, Any] = {
            "leader": "stepper_x",
            "follower": "stepper_y",
            "sync_mode": "feedforward",
            "sync_rate": self.sync_rate_hz,
            "trajectory_rate": self.sync_rate_hz // 10 if self.sync_rate_hz >= 100 else self.sync_rate_hz,
            "rotation_distance": 40.0,
            "current_scale_ma_lsb": current_scale_ma_lsb,
            "ff_source": "host_table",
            "ff_velocity_gain": 1.0,
            "ff_max_velocity_rpm": FF_MAX_VEL_CEILING,
            "ff_max_torque_ma": max_torque_ma,
            "motor_burst_current_ma": motor_burst_current_ma,
            "ff_vel_pole_ratio": vel_pole_ratio,
            "ff_table_rotor_ma_per_m_s2": rotor_gain_ma_per_m_s2,
            "ff_table_load_x_ma_per_m_s2": load_x_gain_ma_per_m_s2,
            "ff_table_load_y_ma_per_m_s2": load_y_gain_ma_per_m_s2,
            "ff_table_belt_freq_x": f_x_hz,
            "ff_table_belt_freq_y": f_y_hz,
            "ff_table_damping_ratio_x": 0.05,
            "ff_table_damping_ratio_y": 0.05,
            "ff_table_polarity": polarity,
            "ff_table_entry_ticks": 1,
            "ff_table_time_offset": 0.0,
            "belt_inverse_mode": belt_inverse_mode,
            "rail_friction_ff_n": rail_friction_ff_n,
            "rail_friction_v0_mm_s": 5.0,
        }
        cfg = _FakeConfig(self.printer, "tmc4671_sync wire_bench", cfg_values)
        self.sync = self.tmc_sync_mod.TMC4671Sync(cfg)

    def start_sync(
        self,
        sample_a: Callable[[float, float, int], list[float]],
        sample_b: Callable[[float, float, int], list[float]],
    ) -> None:
        """Run `handle_mcu_identify()` and `cmd_SYNC_START()`, emitting setup wire frames."""

        def _sampler_factory(stepper: _FakeStepper) -> Callable[[float, float, int], list[float]]:
            if stepper.get_name() == "stepper_x":
                return sample_a
            return sample_b

        self.sync._ff_table_sampler_factory = _sampler_factory
        self.sync.handle_mcu_identify()
        gcmd = _FakeGCodeCmd({"CHIP_CHECK": 1})
        self.sync.cmd_SYNC_START(gcmd)

    def flush_to(self, end_time_s: float, chunk_s: float = 0.010) -> None:
        """Advance host motion flushing in realistic chunks up to `end_time_s`."""
        t = chunk_s
        while t < end_time_s - 1e-9:
            self.sync._ff_table_flush(t, t)
            t += chunk_s
        self.sync._ff_table_flush(end_time_s, end_time_s)

    def stop_sync(self) -> None:
        self.sync.cmd_SYNC_STOP(_FakeGCodeCmd())

    @property
    def frames(self) -> list[WireFrameRecord]:
        return self.mcu.frames


# ---------------------------------------------------------------------------
# 80k Y Bidirectional Trajectory Helper (with real Kalico `smooth_convex_kv`)
# ---------------------------------------------------------------------------


def _eval_smoother_kernel(C: Sequence[float], t_sm: float, t_grid: np.ndarray) -> np.ndarray:
    half = 0.5 * t_sm
    w = np.zeros_like(t_grid)
    mask = (t_grid >= -half) & (t_grid <= half)
    u = t_grid[mask]
    val = np.zeros_like(u)
    for c in reversed(C):
        val = val * u + c
    w[mask] = val
    return w


def _build_trapezoid_1d(
    dist_mm: float,
    vmax_mm_s: float,
    accel_mm_s2: float,
    dt: float,
    lead_s: float = 0.010,
    pad_s: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    t_acc = vmax_mm_s / accel_mm_s2
    d_acc = 0.5 * accel_mm_s2 * t_acc * t_acc
    if 2.0 * d_acc >= abs(dist_mm):
        t_acc = math.sqrt(abs(dist_mm) / accel_mm_s2)
        t_cruise = 0.0
        vmax_eff = accel_mm_s2 * t_acc
    else:
        t_cruise = (abs(dist_mm) - 2.0 * d_acc) / vmax_mm_s
        vmax_eff = vmax_mm_s
    t_move = 2.0 * t_acc + t_cruise
    t_total = lead_s + t_move + pad_s
    n = int(round(t_total / dt)) + 1
    t = np.arange(n, dtype=np.float64) * dt
    sgn = 1.0 if dist_mm >= 0.0 else -1.0
    d_abs = abs(dist_mm)
    x = np.zeros(n, dtype=np.float64)
    for i, ti in enumerate(t):
        tm = float(ti) - lead_s
        if tm <= 0.0:
            val = 0.0
        elif tm <= t_acc:
            val = 0.5 * accel_mm_s2 * tm * tm
        elif tm <= t_acc + t_cruise:
            val = 0.5 * accel_mm_s2 * t_acc * t_acc + vmax_eff * (tm - t_acc)
        elif tm <= t_move:
            td = t_move - tm
            val = d_abs - 0.5 * accel_mm_s2 * td * td
        else:
            val = d_abs
        x[i] = sgn * val
    return t, x


def build_80k_y_bidirectional_trajectory(
    kalico_repo: str | pathlib.Path,
    *,
    stroke_mm: float = 24.0,
    vmax_mm_s: float = 380.0,
    accel_mm_s2: float = 80_000.0,
    f_y_hz: float = 114.6,
    damping: float = 0.18,
    dt_s: float = 1.0 / 25_000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a bidirectional +Y then -Y 80k trajectory smoothed with real `smooth_convex_kv`."""
    bundle = load_kalico_bundle(kalico_repo)
    sd = bundle.shaper_defs
    cfg = {s.name: s for s in sd.INPUT_SMOOTHERS}["smooth_convex_kv"]
    C, t_sm = cfg.init_func(f_y_hz, damping)
    offset = sd.get_smoother_offset(C, t_sm, normalized=True)

    t_fwd, y_fwd = _build_trapezoid_1d(stroke_mm, vmax_mm_s, accel_mm_s2, dt_s, lead_s=0.010, pad_s=0.010)
    t_rev, y_rev = _build_trapezoid_1d(-stroke_mm, vmax_mm_s, accel_mm_s2, dt_s, lead_s=0.005, pad_s=0.015)
    t_all = np.concatenate([t_fwd, t_fwd[-1] + dt_s + t_rev])
    y_raw = np.concatenate([y_fwd, stroke_mm + y_rev])

    half_n = int(math.ceil((0.5 * t_sm + abs(offset)) / dt_s)) + 2
    tk = np.arange(-half_n, half_n + 1, dtype=np.float64) * dt_s
    w = _eval_smoother_kernel(C, t_sm, tk + offset)
    w = w / (np.sum(w) * dt_s)
    y_pad = np.pad(y_raw, half_n, mode="edge")
    y_sm = np.convolve(y_pad, w * dt_s, mode="valid")
    return t_all, y_sm


def _make_y_belt_samplers(
    t_grid: np.ndarray,
    y_disp_mm: np.ndarray,
    *,
    x_mid_mm: float = 150.0,
    y_base_mm: float = 150.0,
) -> tuple[Callable[[float, float, int], list[float]], Callable[[float, float, int], list[float]]]:
    dt_grid = float(t_grid[1] - t_grid[0])
    t_max = float(t_grid[-1])
    y_arr = y_disp_mm

    def _interp(ts: float) -> float:
        if ts <= 0.0:
            return float(y_arr[0])
        if ts >= t_max:
            return float(y_arr[-1])
        idx = ts / dt_grid
        i0 = int(idx)
        frac = idx - i0
        return float(y_arr[i0] * (1.0 - frac) + y_arr[i0 + 1] * frac)

    def sample_a(t0: float, step: float, count: int) -> list[float]:
        return [x_mid_mm + y_base_mm + _interp(t0 + k * step) for k in range(count)]

    def sample_b(t0: float, step: float, count: int) -> list[float]:
        return [x_mid_mm - (y_base_mm + _interp(t0 + k * step)) for k in range(count)]

    return sample_a, sample_b


# ---------------------------------------------------------------------------
# End-to-End Verification Scenarios
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RoundTripReplayResult:
    """Verification report for host->wire->decode->C-ISR 80k Y trajectory replay."""

    passed: bool
    total_frames: int
    queue_ff_packets: int
    bit_exact_matches: int
    mismatches: int
    min_vel: int
    max_vel: int
    min_torque_lsb: int
    max_torque_lsb: int
    hit_positive_ceiling: bool
    hit_negative_ceiling: bool
    isr_applied_l: int
    isr_applied_f: int
    isr_rejected_l: int
    isr_rejected_f: int
    isr_underruns_l: int
    isr_underruns_f: int
    isr_shutdowns: int
    isr_spi_exact_matches: int
    isr_spi_mismatches: int
    commands_seen: dict[str, int]


@dataclasses.dataclass
class RejectionReplayResult:
    """Verification report for out-of-order clock & ring-overflow C rejection counters."""

    passed: bool
    out_of_order_sent: int
    out_of_order_rejected_c: int
    duplicate_clock_sent: int
    duplicate_clock_rejected_c: int
    ring_overflow_sent: int
    ring_overflow_rejected_c: int
    invalid_motor_sent: int
    invalid_motor_rejected_c: int
    wrap_clock_accepted: bool
    queued_at_full: int
    total_rejected_expected: int
    total_rejected_c: int
    recovered_after_rejections: bool


@dataclasses.dataclass
class UnderrunDropoutReplayResult:
    """Verification report for mid-move wire-packet dropout -> 6-tick safe underrun ramp."""

    passed: bool
    dropout_packet_index: int
    pre_dropout_vel: int
    pre_dropout_torque_lsb: int
    vel_ramp_trace: list[int]
    expected_vel_ramp: list[int]
    torque_ramp_trace: list[int]
    expected_torque_ramp: list[int]
    ramp_ticks: int
    vel_monotonic: bool
    torque_monotonic: bool
    ended_zero: bool
    post_zero_extra_spi_writes: int
    underruns: int
    shutdowns: int


@dataclasses.dataclass
class WireReplaySuiteReport:
    """Aggregate report for all wire-protocol replay checks."""

    passed: bool
    roundtrip_80k_nominal: RoundTripReplayResult
    roundtrip_80k_ceiling: RoundTripReplayResult
    rejection_counters: RejectionReplayResult
    underrun_dropout: UnderrunDropoutReplayResult


def _c_trunc_div(num: int, den: int) -> int:
    """C99 signed integer division (truncation toward zero)."""
    return int(num / den)


def run_80k_y_wire_roundtrip(
    kalico_repo: str | pathlib.Path,
    *,
    ceiling_clamp_stress: bool = False,
    sync_rate_hz: int = 2000,
    clock_freq_hz: int = CLOCK_HZ_DEFAULT,
    isr: CompiledWireSyncISR | None = None,
) -> RoundTripReplayResult:
    """Replay a real 80k Y bidirectional move through `TMC4671Sync` -> Klipper wire -> `CompiledWireSyncISR`.

    Verifies:
    - Real `config_tmc4671_sync`, `tmc4671_sync_config_ff`, `tmc4671_sync_start`,
      `tmc4671_sync_config_ff_table`, and `tmc4671_sync_queue_ff` frames pass CRC-16-CCITT.
    - Bit-exact round-trip of `oid`, `motor`, `clock` (`uint32`), signed `vel` (`int32`),
      and signed `torque` (`int16`) across positive and negative reversals.
    - Exact SPI `0x67` (`vel`) and `0x65` (`torque`) playback by the compiled C-ISR at
      knot-aligned mid-tick timestamps (`t_eval == knot_clock`).
    - When `ceiling_clamp_stress=True`, load gains push peak demand past 3.5 A so both
      `+2750` and `-2750` LSB ceiling clamping are exercised and verified bit-exact.
    """
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    t_grid, y_sm = build_80k_y_bidirectional_trajectory(root)
    sample_a, sample_b = _make_y_belt_samplers(t_grid, y_sm)

    # Higher load gain in ceiling-stress mode forces clamping at both +2750 and -2750 LSB
    load_y_gain = 65.0 if ceiling_clamp_stress else 10.0
    rotor_gain = 22.0 if ceiling_clamp_stress else 12.0

    harness = HostTmcSyncWireHarness(
        root,
        sync_rate_hz=sync_rate_hz,
        clock_freq_hz=clock_freq_hz,
        rotor_gain_ma_per_m_s2=rotor_gain,
        load_y_gain_ma_per_m_s2=load_y_gain,
        rail_friction_ff_n=2.0,
        vel_pole_ratio=500.0,
        polarity="same",
    )
    harness.start_sync(sample_a, sample_b)
    harness.flush_to(float(t_grid[-1]))

    wire_isr = isr if isr is not None else CompiledWireSyncISR(root / "src" / "tmc4671_sync.c")
    wire_isr.clear_all()

    rest_ticks = clock_freq_hz // sync_rate_hz
    half_rest = rest_ticks // 2

    setup_frames: list[WireFrameRecord] = []
    queue_records: list[tuple[WireFrameRecord, dict[str, Any]]] = []
    commands_seen: dict[str, int] = {}
    bit_exact_matches = 0
    mismatches = 0

    for rec in harness.frames:
        decoded_list = decode_wire_frame(harness.msgproto, harness.parser, rec.frame)
        assert len(decoded_list) == 1
        dec = decoded_list[0]
        cmd_name = dec["#name"]
        commands_seen[cmd_name] = commands_seen.get(cmd_name, 0) + 1

        # Verify every single field survived Klipper VLQ varint + CRC round-trip bit-exact
        field_ok = cmd_name == rec.command_name
        if field_ok:
            for k, orig_val in rec.params.items():
                if int(dec[k]) != int(orig_val):
                    field_ok = False
                    break
        if field_ok:
            bit_exact_matches += 1
        else:
            mismatches += 1

        if cmd_name == "tmc4671_sync_queue_ff":
            queue_records.append((rec, dec))
        else:
            setup_frames.append(rec)
            dispatch_decoded_command(wire_isr, dec)

    # Open the C-ISR mode gate (2 ticks in MODE_MOTION=3) before streaming trajectory knots
    wire_isr.step_clock(0, pos_l=0, pos_f=0, mode_l=3, mode_f=3)
    wire_isr.step_clock(rest_ticks, pos_l=0, pos_f=0, mode_l=3, mode_f=3)

    # Group decoded queue_ff packets by motor and clock for paced replay into real C-ISR
    by_motor: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for _, dec in queue_records:
        by_motor[int(dec["motor"])].append(dec)

    # Sort all unique knot clocks across both motors
    knot_map: dict[int, dict[int, dict[str, Any]]] = {}
    for m, lst in by_motor.items():
        for dec in lst:
            clk = int(dec["clock"])
            knot_map.setdefault(clk, {})[m] = dec

    all_clocks = sorted(knot_map.keys())
    all_vels = [int(dec["vel"]) for _, dec in queue_records]
    all_trqs = [int(dec["torque"]) for _, dec in queue_records]
    min_vel = min(all_vels) if all_vels else 0
    max_vel = max(all_vels) if all_vels else 0
    min_trq = min(all_trqs) if all_trqs else 0
    max_trq = max(all_trqs) if all_trqs else 0

    # Pace packets into the real C-ISR ring buffer (<= 16 entries ahead per motor, like FLOW_DEPTH)
    # and step TIM6 at `isr_start_t = clk - half_rest` so `t_eval = isr_start_t + rest_ticks//2 == clk`.
    next_idx = {0: 0, 1: 0}
    lookahead_ticks = 16 * rest_ticks
    counts_per_mm = 65536.0 / 40.0
    spi_exact = 0
    spi_mismatch = 0

    for clk in all_clocks:
        isr_t = (clk - half_rest) & 0xFFFFFFFF
        for m in (0, 1):
            mlist = by_motor[m]
            while next_idx[m] < len(mlist) and int(mlist[next_idx[m]]["clock"]) <= clk + lookahead_ticks:
                dispatch_decoded_command(wire_isr, mlist[next_idx[m]])
                next_idx[m] += 1

        # Compute exact matching motor encoder target counts for polarity-guard agreement
        t_sec = clk / float(clock_freq_hz)
        pa_mm = sample_a(t_sec, 1.0 / sync_rate_hz, 1)[0]
        pb_mm = sample_b(t_sec, 1.0 / sync_rate_hz, 1)[0]
        pos_l_cnt = int(round(pa_mm * counts_per_mm))
        pos_f_cnt = int(round(pb_mm * counts_per_mm))

        st = wire_isr.step_clock(isr_t, pos_l=pos_l_cnt, pos_f=pos_f_cnt, mode_l=3, mode_f=3)
        if 0 in knot_map[clk]:
            exp = knot_map[clk][0]
            if st["vel_l"] == int(exp["vel"]) and st["trq_l"] == int(exp["torque"]):
                spi_exact += 1
            else:
                spi_mismatch += 1
        if 1 in knot_map[clk]:
            exp = knot_map[clk][1]
            if st["vel_f"] == int(exp["vel"]) and st["trq_f"] == int(exp["torque"]):
                spi_exact += 1
            else:
                spi_mismatch += 1

    st_l = wire_isr.ff_table_status(0)
    st_f = wire_isr.ff_table_status(1)
    final_state = wire_isr.sync_state()

    has_required_cmds = (
        commands_seen.get("tmc4671_sync_start", 0) >= 1
        and commands_seen.get("tmc4671_sync_config_ff_table", 0) >= 1
        and commands_seen.get("tmc4671_sync_queue_ff", 0) > 20
    )
    has_reversals = min_vel < -5000 and max_vel > 5000 and min_trq < -100 and max_trq > 100
    hit_pos_ceil = max_trq == FF_TORQUE_HW_CEILING_LSB
    hit_neg_ceil = min_trq == -FF_TORQUE_HW_CEILING_LSB
    ceiling_ok = (hit_pos_ceil and hit_neg_ceil) if ceiling_clamp_stress else (
        max_trq <= FF_TORQUE_HW_CEILING_LSB and min_trq >= -FF_TORQUE_HW_CEILING_LSB
    )

    passed = (
        has_required_cmds
        and has_reversals
        and ceiling_ok
        and mismatches == 0
        and spi_mismatch == 0
        and spi_exact == len(queue_records)
        and st_l["rejected"] == 0
        and st_f["rejected"] == 0
        and st_l["underruns"] == 0
        and st_f["underruns"] == 0
        and st_l["fault"] == 0
        and st_f["fault"] == 0
        and final_state["shutdowns"] == 0
    )

    return RoundTripReplayResult(
        passed=passed,
        total_frames=len(harness.frames),
        queue_ff_packets=len(queue_records),
        bit_exact_matches=bit_exact_matches,
        mismatches=mismatches,
        min_vel=min_vel,
        max_vel=max_vel,
        min_torque_lsb=min_trq,
        max_torque_lsb=max_trq,
        hit_positive_ceiling=hit_pos_ceil,
        hit_negative_ceiling=hit_neg_ceil,
        isr_applied_l=st_l["applied"],
        isr_applied_f=st_f["applied"],
        isr_rejected_l=st_l["rejected"],
        isr_rejected_f=st_f["rejected"],
        isr_underruns_l=st_l["underruns"],
        isr_underruns_f=st_f["underruns"],
        isr_shutdowns=final_state["shutdowns"],
        isr_spi_exact_matches=spi_exact,
        isr_spi_mismatches=spi_mismatch,
        commands_seen=commands_seen,
    )


def run_packet_rejection_replay(
    kalico_repo: str | pathlib.Path,
    *,
    sync_rate_hz: int = 2000,
    clock_freq_hz: int = CLOCK_HZ_DEFAULT,
    isr: CompiledWireSyncISR | None = None,
) -> RejectionReplayResult:
    """Verify out-of-order clock, duplicate clock, invalid motor, and ring-overflow C rejection counters."""
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    msgproto, parser = create_stm32h723_message_parser(root, clock_freq_hz=clock_freq_hz)
    wire_isr = isr if isr is not None else CompiledWireSyncISR(root / "src" / "tmc4671_sync.c")
    wire_isr.clear_all()

    rest_ticks = clock_freq_hz // sync_rate_hz
    seq = 0

    def _send_and_dispatch(cmd_name: str, params: dict[str, Any]) -> None:
        nonlocal seq
        frame = encode_command_frame(msgproto, parser, cmd_name, params, seq=seq)
        seq = (seq + 1) & msgproto.MESSAGE_SEQ_MASK
        dispatch_wire_frame(msgproto, parser, wire_isr, frame)

    # Boot MCU sync state strictly via framed Klipper wire commands
    _send_and_dispatch(
        "config_tmc4671_sync",
        {
            "oid": 1,
            "leader_spi_oid": 1,
            "follower_spi_oid": 2,
            "traj_decim": 10,
            "sync_mode": 2,  # TMC_SYNC_MODE_FEEDFORWARD
            "eq_gain_q16": 0,
            "eq_deadband": 0,
            "max_trim": 500,
            "slosh_gain_q8": 0,
        },
    )
    _send_and_dispatch(
        "tmc4671_sync_config_ff",
        {
            "oid": 1,
            "vel_gain_q16": 0,
            "accel_gain_q16": 0,
            "accel_lpf_alpha_q16": 0,
            "max_vel": FF_MAX_VEL_CEILING,
            "max_torque_lsb": FF_TORQUE_HW_CEILING_LSB,
        },
    )
    _send_and_dispatch(
        "tmc4671_sync_start",
        {"oid": 1, "clock": 0, "rest_ticks": rest_ticks, "pos_offset": 0},
    )
    _send_and_dispatch(
        "tmc4671_sync_config_ff_table",
        {
            "oid": 1,
            "enable": 1,
            "max_gap_ticks": 16,
            "polarity": 1,  # same
            "guard_ticks": 8,
            "min_delta": 16,
        },
    )
    # Open mode gate
    wire_isr.step_clock(0, mode_l=3, mode_f=3)
    wire_isr.step_clock(rest_ticks, mode_l=3, mode_f=3)

    # 1. Seed 3 valid strictly-increasing packets on motor 0
    base_clk = 10 * rest_ticks
    for i in range(3):
        _send_and_dispatch(
            "tmc4671_sync_queue_ff",
            {
                "oid": 1,
                "motor": 0,
                "clock": base_clk + i * rest_ticks,
                "vel": 10_000 * (i + 1),
                "torque": 250 * (i + 1),
            },
        )
    assert wire_isr.ff_table_status(0)["queued"] == 3
    assert wire_isr.ff_table_status(0)["rejected"] == 0

    # 2. Duplicate clock (equal to newest queued clock) -> rejected
    newest_clk = base_clk + 2 * rest_ticks
    dup_sent = 2
    for _ in range(dup_sent):
        _send_and_dispatch(
            "tmc4671_sync_queue_ff",
            {"oid": 1, "motor": 0, "clock": newest_clk, "vel": 999, "torque": -100},
        )
    dup_rej = wire_isr.ff_table_status(0)["rejected"]

    # 3. Out-of-order (backward) clocks -> rejected
    ooo_sent = 3
    for back in (1, 2, 5):
        _send_and_dispatch(
            "tmc4671_sync_queue_ff",
            {
                "oid": 1,
                "motor": 0,
                "clock": newest_clk - back * rest_ticks,
                "vel": -12_345,
                "torque": -900,
            },
        )
    ooo_rej = wire_isr.ff_table_status(0)["rejected"] - dup_rej

    # 4. Invalid motor index (motor=2, motor=5) -> rejected into ft[0].rejected
    inv_motor_sent = 2
    for bad_m in (2, 5):
        _send_and_dispatch(
            "tmc4671_sync_queue_ff",
            {
                "oid": 1,
                "motor": bad_m,
                "clock": newest_clk + 100 * rest_ticks,
                "vel": 1000,
                "torque": 100,
            },
        )
    inv_motor_rej = wire_isr.ff_table_status(0)["rejected"] - dup_rej - ooo_rej

    # 5. Fill remaining ring slots up to 31 (FF_QUEUE_CAPACITY), then overflow by 5 packets
    remaining = FF_QUEUE_CAPACITY - wire_isr.ff_table_status(0)["queued"]
    next_clk = newest_clk + rest_ticks
    for k in range(remaining):
        _send_and_dispatch(
            "tmc4671_sync_queue_ff",
            {
                "oid": 1,
                "motor": 0,
                "clock": next_clk + k * rest_ticks,
                "vel": 20_000 + k * 100,
                "torque": 400 + k,
            },
        )
    queued_at_full = wire_isr.ff_table_status(0)["queued"]
    rej_before_overflow = wire_isr.ff_table_status(0)["rejected"]

    overflow_sent = 5
    overflow_base = next_clk + remaining * rest_ticks
    for k in range(overflow_sent):
        _send_and_dispatch(
            "tmc4671_sync_queue_ff",
            {
                "oid": 1,
                "motor": 0,
                "clock": overflow_base + k * rest_ticks,
                "vel": -50_000,
                "torque": -1500,
            },
        )
    overflow_rej = wire_isr.ff_table_status(0)["rejected"] - rej_before_overflow

    # 6. Drain the ring by stepping ISR and verify clean recovery with a fresh packet
    last_accepted_clk = overflow_base - rest_ticks
    half_rest = rest_ticks // 2
    wire_isr.step_clock((last_accepted_clk - half_rest) & 0xFFFFFFFF, mode_l=3, mode_f=3)
    recovery_clk = (last_accepted_clk + rest_ticks) & 0xFFFFFFFF
    rej_before_rec = wire_isr.ff_table_status(0)["rejected"]
    _send_and_dispatch(
        "tmc4671_sync_queue_ff",
        {"oid": 1, "motor": 0, "clock": recovery_clk, "vel": -42_000, "torque": -1234},
    )
    st_rec = wire_isr.step_clock((recovery_clk - half_rest) & 0xFFFFFFFF, mode_l=3, mode_f=3)
    recovered = (
        wire_isr.ff_table_status(0)["rejected"] == rej_before_rec
        and st_rec["vel_l"] == -42_000
        and st_rec["trq_l"] == -1234
    )

    # 7. Verify 32-bit unsigned clock wrap-around on motor 1 (0xFFFFF000 -> 0x00001000 is forward!)
    wrap_c0 = 0xFFFFF000
    wrap_c1 = 0x00001000
    _send_and_dispatch(
        "tmc4671_sync_queue_ff",
        {"oid": 1, "motor": 1, "clock": wrap_c0, "vel": 11_111, "torque": 777},
    )
    _send_and_dispatch(
        "tmc4671_sync_queue_ff",
        {"oid": 1, "motor": 1, "clock": wrap_c1, "vel": -22_222, "torque": -888},
    )
    st_m1 = wire_isr.ff_table_status(1)
    wrap_accepted = st_m1["queued"] == 2 and st_m1["rejected"] == 0

    total_expected = dup_sent + ooo_sent + inv_motor_sent + overflow_sent
    total_c = wire_isr.ff_table_status(0)["rejected"]
    passed = (
        dup_rej == dup_sent
        and ooo_rej == ooo_sent
        and inv_motor_rej == inv_motor_sent
        and queued_at_full == FF_QUEUE_CAPACITY
        and overflow_rej == overflow_sent
        and total_c == total_expected
        and recovered
        and wrap_accepted
    )
    return RejectionReplayResult(
        passed=passed,
        out_of_order_sent=ooo_sent,
        out_of_order_rejected_c=ooo_rej,
        duplicate_clock_sent=dup_sent,
        duplicate_clock_rejected_c=dup_rej,
        ring_overflow_sent=overflow_sent,
        ring_overflow_rejected_c=overflow_rej,
        invalid_motor_sent=inv_motor_sent,
        invalid_motor_rejected_c=inv_motor_rej,
        wrap_clock_accepted=wrap_accepted,
        queued_at_full=queued_at_full,
        total_rejected_expected=total_expected,
        total_rejected_c=total_c,
        recovered_after_rejections=recovered,
    )


def run_mid_move_dropout_underrun_replay(
    kalico_repo: str | pathlib.Path,
    *,
    sync_rate_hz: int = 2000,
    clock_freq_hz: int = CLOCK_HZ_DEFAULT,
    negative_direction: bool = False,
    isr: CompiledWireSyncISR | None = None,
) -> UnderrunDropoutReplayResult:
    """Drop all wire packets mid-move at peak torque and verify the exact 6-tick safe underrun ramp."""
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    t_grid, y_sm = build_80k_y_bidirectional_trajectory(root)
    if negative_direction:
        y_sm = -y_sm
    sample_a, sample_b = _make_y_belt_samplers(t_grid, y_sm)

    harness = HostTmcSyncWireHarness(
        root,
        sync_rate_hz=sync_rate_hz,
        clock_freq_hz=clock_freq_hz,
        rotor_gain_ma_per_m_s2=15.0,
        load_y_gain_ma_per_m_s2=15.0,
        rail_friction_ff_n=2.0,
        vel_pole_ratio=500.0,
        polarity="same",
    )
    harness.start_sync(sample_a, sample_b)
    harness.flush_to(float(t_grid[-1]))

    wire_isr = isr if isr is not None else CompiledWireSyncISR(root / "src" / "tmc4671_sync.c")
    wire_isr.clear_all()

    rest_ticks = clock_freq_hz // sync_rate_hz
    half_rest = rest_ticks // 2

    m0_packets: list[dict[str, Any]] = []
    for rec in harness.frames:
        dec = decode_wire_frame(harness.msgproto, harness.parser, rec.frame)[0]
        if dec["#name"] == "tmc4671_sync_queue_ff":
            if int(dec["motor"]) == 0:
                m0_packets.append(dec)
        else:
            dispatch_decoded_command(wire_isr, dec)

    # Open mode gate
    wire_isr.step_clock(0, mode_l=3, mode_f=3)
    wire_isr.step_clock(rest_ticks, mode_l=3, mode_f=3)

    # Pick a mid-move packet where BOTH vel and torque are strongly non-zero with requested sign
    if negative_direction:
        candidates = [
            i for i, p in enumerate(m0_packets) if int(p["vel"]) <= -20_000 and int(p["torque"]) <= -200
        ]
    else:
        candidates = [
            i for i, p in enumerate(m0_packets) if int(p["vel"]) >= 20_000 and int(p["torque"]) >= 200
        ]
    if not candidates:
        raise RuntimeError("No high-velocity + high-torque mid-move packet found for dropout test")
    dropout_idx = max(candidates, key=lambda i: abs(int(m0_packets[i]["torque"])))
    delivered = m0_packets[: dropout_idx + 1]
    cutoff_clk = int(delivered[-1]["clock"])

    # Stream and step only up to `dropout_idx`; drop every subsequent wire packet
    next_q = 0
    lookahead_ticks = 12 * rest_ticks
    counts_per_mm = 65536.0 / 40.0
    last_valid_state: dict[str, int] = {}

    for pkt in delivered:
        clk = int(pkt["clock"])
        isr_t = (clk - half_rest) & 0xFFFFFFFF
        while next_q < len(delivered) and int(delivered[next_q]["clock"]) <= clk + lookahead_ticks:
            dispatch_decoded_command(wire_isr, delivered[next_q])
            next_q += 1
        t_sec = clk / float(clock_freq_hz)
        pa_mm = sample_a(t_sec, 1.0 / sync_rate_hz, 1)[0]
        pos_l_cnt = int(round(pa_mm * counts_per_mm))
        last_valid_state = wire_isr.step_clock(isr_t, pos_l=pos_l_cnt, pos_f=0, mode_l=3, mode_f=3)

    # Recall `tmc4671_ff_table_step`: last entry holds for `off <= rest_time` (1 tick after cutoff_clk)
    hold_clk = cutoff_clk + rest_ticks
    last_valid_state = wire_isr.step_clock(
        (hold_clk - half_rest) & 0xFFFFFFFF, pos_l=0, pos_f=0, mode_l=3, mode_f=3
    )
    v0 = last_valid_state["vel_l"]
    t0 = last_valid_state["trq_l"]

    # Now advance 10 more ticks with NO wire packets arriving -> triggers 6-tick monotonic ramp-down!
    vel_ramp: list[int] = []
    trq_ramp: list[int] = []
    writes_at_zero: int | None = None
    final_st = last_valid_state
    for step_k in range(1, 11):
        clk = hold_clk + step_k * rest_ticks
        final_st = wire_isr.step_clock(
            (clk - half_rest) & 0xFFFFFFFF, pos_l=0, pos_f=0, mode_l=3, mode_f=3
        )
        if step_k <= FF_UNDERRUN_RAMP_TICKS:
            vel_ramp.append(final_st["vel_l"])
            trq_ramp.append(final_st["trq_l"])
            if step_k == FF_UNDERRUN_RAMP_TICKS:
                writes_at_zero = final_st["spi_writes_vel_l"] + final_st["spi_writes_trq_l"]

    expected_vel = [
        _c_trunc_div(v0 * rem, FF_UNDERRUN_RAMP_TICKS)
        for rem in range(FF_UNDERRUN_RAMP_TICKS - 1, -1, -1)
    ]
    expected_trq = [
        _c_trunc_div(t0 * rem, FF_UNDERRUN_RAMP_TICKS)
        for rem in range(FF_UNDERRUN_RAMP_TICKS - 1, -1, -1)
    ]

    full_vel_seq = [v0] + vel_ramp
    full_trq_seq = [t0] + trq_ramp
    vel_monotonic = all(
        abs(full_vel_seq[i + 1]) <= abs(full_vel_seq[i]) for i in range(len(full_vel_seq) - 1)
    )
    trq_monotonic = all(
        abs(full_trq_seq[i + 1]) <= abs(full_trq_seq[i]) for i in range(len(full_trq_seq) - 1)
    )
    ended_zero = final_st["vel_l"] == 0 and final_st["trq_l"] == 0
    writes_final = final_st["spi_writes_vel_l"] + final_st["spi_writes_trq_l"]
    post_zero_extra = writes_final - (writes_at_zero if writes_at_zero is not None else writes_final)

    passed = (
        abs(v0) >= 20_000
        and abs(t0) >= 200
        and vel_ramp == expected_vel
        and trq_ramp == expected_trq
        and vel_monotonic
        and trq_monotonic
        and ended_zero
        and post_zero_extra == 0
        and final_st["underruns_l"] == 1
        and final_st["shutdowns"] == 0
    )

    return UnderrunDropoutReplayResult(
        passed=passed,
        dropout_packet_index=dropout_idx,
        pre_dropout_vel=v0,
        pre_dropout_torque_lsb=t0,
        vel_ramp_trace=vel_ramp,
        expected_vel_ramp=expected_vel,
        torque_ramp_trace=trq_ramp,
        expected_torque_ramp=expected_trq,
        ramp_ticks=FF_UNDERRUN_RAMP_TICKS,
        vel_monotonic=vel_monotonic,
        torque_monotonic=trq_monotonic,
        ended_zero=ended_zero,
        post_zero_extra_spi_writes=post_zero_extra,
        underruns=final_st["underruns_l"],
        shutdowns=final_st["shutdowns"],
    )


def run_tmc_wire_replay_suite(
    kalico_repo: str | pathlib.Path,
    *,
    sync_rate_hz: int = 2000,
    clock_freq_hz: int = CLOCK_HZ_DEFAULT,
) -> WireReplaySuiteReport:
    """Run the full host-to-MCU TMC4671 wire-protocol replay verification suite."""
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    shared_isr = CompiledWireSyncISR(root / "src" / "tmc4671_sync.c")
    rt_nom = run_80k_y_wire_roundtrip(
        root,
        ceiling_clamp_stress=False,
        sync_rate_hz=sync_rate_hz,
        clock_freq_hz=clock_freq_hz,
        isr=shared_isr,
    )
    rt_ceil = run_80k_y_wire_roundtrip(
        root,
        ceiling_clamp_stress=True,
        sync_rate_hz=sync_rate_hz,
        clock_freq_hz=clock_freq_hz,
        isr=shared_isr,
    )
    rej = run_packet_rejection_replay(
        root,
        sync_rate_hz=sync_rate_hz,
        clock_freq_hz=clock_freq_hz,
        isr=shared_isr,
    )
    underrun = run_mid_move_dropout_underrun_replay(
        root,
        sync_rate_hz=sync_rate_hz,
        clock_freq_hz=clock_freq_hz,
        isr=shared_isr,
    )
    return WireReplaySuiteReport(
        passed=rt_nom.passed and rt_ceil.passed and rej.passed and underrun.passed,
        roundtrip_80k_nominal=rt_nom,
        roundtrip_80k_ceiling=rt_ceil,
        rejection_counters=rej,
        underrun_dropout=underrun,
    )

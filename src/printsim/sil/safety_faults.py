"""Hardware-Saving Fault-Injection & Runaway-Torque Safety Matrix (SIL/FIL).

Simulates the 5 catastrophic first-power-on and mid-print failure modes on a
48 V, 4-motor Dual-Ouroboros AWD FOC CoreXY gantry and verifies that Kalico's
real firmware & host safety interlocks arrest every fault cleanly with zero
runaway torque or thermal runaway:

1. **Inverted Encoder Polarity:** Verifies ``tmc4671_sync.c`` polarity guard
   (``ff_table_polarity_cfg`` / ``guard_ticks``) detects reversed encoder/target
   direction within ``< 5 ms`` and immediately zeroes ``0x65``/``0x67`` before
   gantry slam.
2. **Unplugged / Frozen Encoder Cable:** Verifies frozen ABN encoder ticks
   trigger the ``tmc4671_sync.c`` torque-divergence E-stop guard before the
   TMC4671 position loop commands full ``3.5 A`` runaway current.
3. **Single-Motor Stall / Phase Loss (AWD Partner Fight):** Simulates one motor
   losing phase / stalling while its AWD partner drives at ``80k Y``; verifies
   both ``tmc4671_sync_config_guard`` (``div_thresh_lsb`` / ``div_ticks``) and
   ``tmc4671_crash_guard`` trip within ``< 30 ms`` and arrest safely (with zero
   false trips on a clean ``80k Y`` move).
4. **Mid-Move USB Unplug at Peak 80k Y Accel:** Verifies ``tmc4671_sync.c``
   6-tick monotonic safe ramp-down (``0x65``/``0x67`` -> ``0``) plus ``160 Hz``
   velocity-loop braking arrest distance (``mm``) stays safely within frame
   travel.
5. **Thermistor Open-Circuit / Heater Runaway under Real ``ControlMPC``:**
   Feeds open-circuit (``0 °C``), short-circuit (``999 °C``), and heater-stuck-off
   faults into Kalico's real ``klippy/extras/control_mpc.py`` +
   ``klippy/extras/verify_heater.py`` (plus MCU ADC range checks) and verifies
   thermal-runaway fault detection bounds physical block temperature safely.

All 5 scenarios execute against real compiled Kalico C firmware
(``src/tmc4671_sync.c``) and real Kalico Python extras when a readable local
Kalico checkout and ``gcc`` are available, and fall back seamlessly to
bit-faithful pure-Python replicas when ``kalico_repo=None`` or in sandboxed/CI
environments.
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
from typing import Any

import numpy as np

from .plant import PlantParams


# ---------------------------------------------------------------------------
# Constants (Dual-Ouroboros 48 V / TMC4671 / STM32H723)
# ---------------------------------------------------------------------------

CLOCK_HZ_STM32H7 = 480_000_000
TMC_SYNC_MODE_TORQUE_MIRROR = 0
TMC_SYNC_MODE_POSITION_EQUALIZER = 1
TMC_SYNC_MODE_FEEDFORWARD = 2

TMC_SYNC_FF_QUEUE_SIZE = 32
TMC_SYNC_FF_QUEUE_MASK = TMC_SYNC_FF_QUEUE_SIZE - 1
TMC_SYNC_FF_MAX_GAP_TICKS = 64
TMC_SYNC_FF_LEARN_TICKS = 4
TMC_SYNC_FF_UNDERRUN_RAMP_TICKS = 6
TMC_FOLLOWING_ERROR_LIMIT_COUNTS = 16384

OUROBOROS_MA_PER_LSB = 1.272
TMC_INTERNAL_COUNTS_PER_REV = 65536
HARD_TORQUE_CEILING_LSB = 2750  # 3.5 A @ 1.272 mA/LSB
DEFAULT_SYNC_RATE_HZ = 2000


# ---------------------------------------------------------------------------
# OSError-safe Kalico availability probes
# ---------------------------------------------------------------------------


def _safe_is_file(path: pathlib.Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _resolve_repo_path(kalico_repo: str | pathlib.Path | None) -> pathlib.Path | None:
    if kalico_repo is None:
        return None
    try:
        return pathlib.Path(kalico_repo).expanduser().resolve()
    except OSError:
        return None


def is_kalico_safety_c_isr_available(kalico_repo: str | pathlib.Path | None) -> bool:
    """Return True if Kalico's real ``src/tmc4671_sync.c`` and ``gcc`` are usable."""
    if shutil.which("gcc") is None:
        return False
    root = _resolve_repo_path(kalico_repo)
    if root is None:
        return False
    return _safe_is_file(root / "src" / "tmc4671_sync.c")


def is_kalico_crash_guard_available(kalico_repo: str | pathlib.Path | None) -> bool:
    """Return True if Kalico's real ``klippy/extras/tmc4671_crash_guard.py`` is readable."""
    root = _resolve_repo_path(kalico_repo)
    if root is None:
        return False
    return _safe_is_file(root / "klippy" / "extras" / "tmc4671_crash_guard.py")


def is_kalico_control_mpc_available(kalico_repo: str | pathlib.Path | None) -> bool:
    """Return True if Kalico's real ``control_mpc.py`` and ``verify_heater.py`` are readable."""
    root = _resolve_repo_path(kalico_repo)
    if root is None:
        return False
    extras = root / "klippy" / "extras"
    return _safe_is_file(extras / "control_mpc.py") and _safe_is_file(
        extras / "verify_heater.py"
    )


def _load_py_module(module_name: str, path: pathlib.Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Full-Featured Real C-ISR Safety Harness (`src/tmc4671_sync.c`)
# ---------------------------------------------------------------------------

_SAFETY_ISR_HARNESS_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CONFIG_CLOCK_FREQ 480000000u
#define CONFIG_MACH_STM32H7 1

volatile uint8_t kalico_spi_active = 0;
static uint32_t sim_clock = 0;

struct spidev_s { int id; };
static struct spidev_s spi_l = { 1 };
static struct spidev_s spi_f = { 2 };
static void *oid_slots[16];

void *oid_alloc(uint8_t oid, void *t, uint16_t sz) {
    (void)t;
    if (oid_slots[oid]) free(oid_slots[oid]);
    oid_slots[oid] = calloc(1, sz);
    return oid_slots[oid];
}
void *oid_lookup(uint8_t oid, void *t) { (void)t; return oid_slots[oid]; }
struct spidev_s *spidev_oid_lookup(uint8_t oid) { return oid == 1 ? &spi_l : &spi_f; }

static uint32_t reg_l_target = 0, reg_f_target = 0;
static uint32_t reg_l_actual = 0, reg_f_actual = 0;
static int16_t reg_l_tau = 0, reg_f_tau = 0;
static uint32_t reg_l_mode = 3, reg_f_mode = 3;

static int32_t wr_vel_l = 0, wr_vel_f = 0;
static int16_t wr_trq_l = 0, wr_trq_f = 0;
static uint32_t wr_ftgt = 0;
static int ff_writes = 0;
static int shutdown_calls = 0;
static char last_shutdown_msg[128];

static uint32_t to_be32(uint32_t x) {
    return ((x & 0xffu) << 24) | ((x & 0xff00u) << 8)
         | ((x & 0xff0000u) >> 8) | ((x >> 24) & 0xffu);
}

void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *d) {
    uint32_t v = 0;
    int foll = (spi->id == 2);
    if (d[0] == 0x68) {
        v = foll ? reg_f_target : reg_l_target;
    } else if (d[0] == 0x6B) {
        v = foll ? reg_f_actual : reg_l_actual;
    } else if (d[0] == 0x64) {
        int16_t tau = foll ? reg_f_tau : reg_l_tau;
        v = ((uint32_t)(uint16_t)tau) << 16;
    } else if (d[0] == 0x63) {
        v = foll ? reg_f_mode : reg_l_mode;
    }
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
        ff_writes++;
    } else if (reg == 0x65) {
        int16_t tq = (int16_t)(v >> 16);
        if (foll) wr_trq_f = tq; else wr_trq_l = tq;
        ff_writes++;
    } else if (reg == 0x68 && foll) {
        wr_ftgt = v;
    }
}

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
static inline void try_shutdown(const char *msg) {
    shutdown_calls++;
    if (msg) {
        strncpy(last_shutdown_msg, msg, sizeof(last_shutdown_msg) - 1);
        last_shutdown_msg[sizeof(last_shutdown_msg) - 1] = '\0';
    }
}
#define DECL_COMMAND(fn, msg)
#define DECL_SHUTDOWN(fn)
#define sendf(...) ((void)0)

#include "tmc4671_sync.c"

void sil_safety_init(uint8_t sync_mode, uint32_t sync_rate_hz, uint8_t traj_decim,
                     int32_t max_vel, uint16_t max_trq_lsb) {
    memset(oid_slots, 0, sizeof(oid_slots));
    sim_clock = 0;
    reg_l_target = 0; reg_f_target = 0;
    reg_l_actual = 0; reg_f_actual = 0;
    reg_l_tau = 0; reg_f_tau = 0;
    reg_l_mode = 3; reg_f_mode = 3;
    wr_vel_l = 0; wr_vel_f = 0;
    wr_trq_l = 0; wr_trq_f = 0;
    wr_ftgt = 0;
    ff_writes = 0;
    shutdown_calls = 0;
    last_shutdown_msg[0] = '\0';

    uint32_t rest_ticks = CONFIG_CLOCK_FREQ / (sync_rate_hz ? sync_rate_hz : 1000u);
    uint32_t cfg[9] = { 1, 1, 2, traj_decim ? traj_decim : 10u, sync_mode, 0, 0, 500, 0 };
    command_config_tmc4671_sync(cfg);

    uint32_t ff[6] = { 1, 0, 0, 0, (uint32_t)max_vel, (uint32_t)max_trq_lsb };
    command_tmc4671_sync_config_ff(ff);

    uint32_t st[4] = { 1, 0, rest_ticks, 0 };
    command_tmc4671_sync_start(st);
}

void sil_safety_config_ff_table(uint8_t enable, uint8_t max_gap_ticks,
                                uint8_t polarity, uint8_t guard_ticks,
                                uint16_t min_delta) {
    uint32_t tbl[6] = { 1, enable, max_gap_ticks, polarity, guard_ticks, min_delta };
    command_tmc4671_sync_config_ff_table(tbl);
}

void sil_safety_config_guard(uint16_t div_thresh_lsb, uint16_t div_ticks) {
    uint32_t gd[3] = { 1, div_thresh_lsb, div_ticks };
    command_tmc4671_sync_config_guard(gd);
}

void sil_safety_warmup(uint32_t rest_ticks) {
    sim_clock = 0;
    fake_tim6.SR = TIM_SR_UIF;
    TIM6_DAC_IRQHandler();
    sim_clock = rest_ticks;
    fake_tim6.SR = TIM_SR_UIF;
    TIM6_DAC_IRQHandler();
    ff_writes = 0;
}

void sil_safety_queue_ff(uint8_t motor, uint32_t clk, int32_t vel, int32_t torque_lsb) {
    uint32_t args[5] = { 1, (uint32_t)motor, clk, (uint32_t)vel, (uint32_t)torque_lsb };
    command_tmc4671_sync_queue_ff(args);
}

void sil_safety_step(uint32_t clk,
                     uint32_t tgt_l, uint32_t act_l, int16_t tau_l, uint32_t mode_l,
                     uint32_t tgt_f, uint32_t act_f, int16_t tau_f, uint32_t mode_f) {
    sim_clock = clk;
    reg_l_target = tgt_l;
    reg_l_actual = act_l;
    reg_l_tau = tau_l;
    reg_l_mode = mode_l;
    reg_f_target = tgt_f;
    reg_f_actual = act_f;
    reg_f_tau = tau_f;
    reg_f_mode = mode_f;
    fake_tim6.SR = TIM_SR_UIF;
    TIM6_DAC_IRQHandler();
}

int32_t sil_safety_get_vel_l(void) { return wr_vel_l; }
int32_t sil_safety_get_vel_f(void) { return wr_vel_f; }
int32_t sil_safety_get_trq_l(void) { return (int32_t)wr_trq_l; }
int32_t sil_safety_get_trq_f(void) { return (int32_t)wr_trq_f; }
int32_t sil_safety_get_ff_writes(void) { return ff_writes; }
int32_t sil_safety_get_shutdowns(void) { return shutdown_calls; }
const char *sil_safety_get_shutdown_msg(void) { return last_shutdown_msg; }

uint8_t sil_safety_get_ft_fault(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return sync_global->ft[motor].fault;
}
int8_t sil_safety_get_ft_polarity(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return sync_global->ft[motor].polarity;
}
uint8_t sil_safety_get_ft_mismatch(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return sync_global->ft[motor].mismatch_ticks;
}
uint32_t sil_safety_get_ft_underruns(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return sync_global->ft[motor].underruns;
}
uint8_t sil_safety_get_ft_ramp_rem(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return sync_global->ft[motor].underrun_ramp_rem;
}
uint16_t sil_safety_get_div_active_ticks(void) {
    if (!sync_global) return 0;
    return sync_global->div_active_ticks;
}
"""


class CompiledSafetySyncISR:
    """Host-compiled wrapper around Kalico's real ``src/tmc4671_sync.c`` C-ISR.

    Exposes full safety-interlock surface: polarity guard, 6-tick underrun
    ramp-down, zero-SPI torque-divergence E-stop guard, and decimated
    following-error E-stop across both ``position_equalizer`` and ``feedforward``
    modes.
    """

    CLOCK_HZ = CLOCK_HZ_STM32H7
    backend_name = "kalico_c_isr"

    def __init__(self, sync_c_path: pathlib.Path, cache_dir: pathlib.Path | None = None) -> None:
        if not _safe_is_file(sync_c_path):
            raise FileNotFoundError(f"tmc4671_sync.c not found at {sync_c_path}")
        src_bytes = sync_c_path.read_bytes()
        digest = hashlib.sha256(src_bytes + _SAFETY_ISR_HARNESS_C.encode("utf-8")).hexdigest()[:16]
        if cache_dir is None:
            cache_dir = pathlib.Path(__file__).resolve().parents[3] / ".cache" / "sil"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"tmc4671_safety_isr_{digest}.so"

        if not so_path.is_file():
            with tempfile.TemporaryDirectory(prefix="printsim_safety_isr_") as td:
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
                    (tmp / hdr).write_text("/* provided by SIL safety harness */\n", encoding="utf-8")
                harness = tmp / "safety_harness.c"
                harness.write_text(_SAFETY_ISR_HARNESS_C, encoding="utf-8")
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
                        f"Failed to compile real tmc4671_sync.c safety ISR:\n{proc.stderr}"
                    )

        lib = ctypes.CDLL(str(so_path))
        lib.sil_safety_init.argtypes = [
            ctypes.c_uint8,
            ctypes.c_uint32,
            ctypes.c_uint8,
            ctypes.c_int32,
            ctypes.c_uint16,
        ]
        lib.sil_safety_config_ff_table.argtypes = [
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint16,
        ]
        lib.sil_safety_config_guard.argtypes = [ctypes.c_uint16, ctypes.c_uint16]
        lib.sil_safety_warmup.argtypes = [ctypes.c_uint32]
        lib.sil_safety_queue_ff.argtypes = [
            ctypes.c_uint8,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.sil_safety_step.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int16,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int16,
            ctypes.c_uint32,
        ]
        lib.sil_safety_get_vel_l.restype = ctypes.c_int32
        lib.sil_safety_get_vel_f.restype = ctypes.c_int32
        lib.sil_safety_get_trq_l.restype = ctypes.c_int32
        lib.sil_safety_get_trq_f.restype = ctypes.c_int32
        lib.sil_safety_get_ff_writes.restype = ctypes.c_int32
        lib.sil_safety_get_shutdowns.restype = ctypes.c_int32
        lib.sil_safety_get_shutdown_msg.restype = ctypes.c_char_p
        lib.sil_safety_get_ft_fault.argtypes = [ctypes.c_uint8]
        lib.sil_safety_get_ft_fault.restype = ctypes.c_uint8
        lib.sil_safety_get_ft_polarity.argtypes = [ctypes.c_uint8]
        lib.sil_safety_get_ft_polarity.restype = ctypes.c_int8
        lib.sil_safety_get_ft_mismatch.argtypes = [ctypes.c_uint8]
        lib.sil_safety_get_ft_mismatch.restype = ctypes.c_uint8
        lib.sil_safety_get_ft_underruns.argtypes = [ctypes.c_uint8]
        lib.sil_safety_get_ft_underruns.restype = ctypes.c_uint32
        lib.sil_safety_get_ft_ramp_rem.argtypes = [ctypes.c_uint8]
        lib.sil_safety_get_ft_ramp_rem.restype = ctypes.c_uint8
        lib.sil_safety_get_div_active_ticks.restype = ctypes.c_uint16
        self._lib = lib
        self.so_path = so_path
        self._rest_ticks = self.CLOCK_HZ // DEFAULT_SYNC_RATE_HZ

    def configure(
        self,
        *,
        sync_mode: int = TMC_SYNC_MODE_FEEDFORWARD,
        sync_rate_hz: int = DEFAULT_SYNC_RATE_HZ,
        traj_decim: int = 10,
        max_vel: int = 1_000_000,
        max_trq_lsb: int = HARD_TORQUE_CEILING_LSB,
        ff_table_enable: int = 1,
        max_gap_ticks: int = 16,
        polarity_cfg: int = 1,
        guard_ticks: int = 8,
        min_delta: int = 16,
        div_thresh_lsb: int = 0,
        div_ticks: int = 0,
        warmup: bool = True,
    ) -> None:
        self._rest_ticks = self.CLOCK_HZ // max(1, int(sync_rate_hz))
        self._lib.sil_safety_init(
            int(sync_mode),
            int(sync_rate_hz),
            int(traj_decim),
            int(max_vel),
            int(max_trq_lsb),
        )
        self._lib.sil_safety_config_ff_table(
            int(ff_table_enable),
            int(max_gap_ticks),
            int(polarity_cfg),
            int(guard_ticks),
            int(min_delta),
        )
        self._lib.sil_safety_config_guard(int(div_thresh_lsb), int(div_ticks))
        if warmup:
            self._lib.sil_safety_warmup(self._rest_ticks)

    def queue_ff(self, motor: int, t_sec: float, vel_reg: int, torque_lsb: int) -> None:
        clk = int(round(t_sec * self.CLOCK_HZ)) & 0xFFFFFFFF
        self._lib.sil_safety_queue_ff(int(motor), clk, int(vel_reg), int(torque_lsb))

    def step(
        self,
        t_sec: float,
        *,
        tgt_l: int = 0,
        act_l: int = 0,
        tau_l_lsb: int = 0,
        mode_l: int = 3,
        tgt_f: int = 0,
        act_f: int = 0,
        tau_f_lsb: int = 0,
        mode_f: int = 3,
    ) -> dict[str, Any]:
        clk = int(round(t_sec * self.CLOCK_HZ)) & 0xFFFFFFFF
        tau_l_clamped = max(-32768, min(32767, int(tau_l_lsb)))
        tau_f_clamped = max(-32768, min(32767, int(tau_f_lsb)))
        self._lib.sil_safety_step(
            clk,
            int(tgt_l) & 0xFFFFFFFF,
            int(act_l) & 0xFFFFFFFF,
            tau_l_clamped,
            int(mode_l),
            int(tgt_f) & 0xFFFFFFFF,
            int(act_f) & 0xFFFFFFFF,
            tau_f_clamped,
            int(mode_f),
        )
        raw_msg = self._lib.sil_safety_get_shutdown_msg()
        return {
            "vel_l": int(self._lib.sil_safety_get_vel_l()),
            "vel_f": int(self._lib.sil_safety_get_vel_f()),
            "trq_l": int(self._lib.sil_safety_get_trq_l()),
            "trq_f": int(self._lib.sil_safety_get_trq_f()),
            "ff_writes": int(self._lib.sil_safety_get_ff_writes()),
            "shutdowns": int(self._lib.sil_safety_get_shutdowns()),
            "shutdown_msg": raw_msg.decode("utf-8", errors="replace") if raw_msg else "",
            "ft_fault_l": int(self._lib.sil_safety_get_ft_fault(0)),
            "ft_fault_f": int(self._lib.sil_safety_get_ft_fault(1)),
            "ft_polarity_l": int(self._lib.sil_safety_get_ft_polarity(0)),
            "ft_mismatch_l": int(self._lib.sil_safety_get_ft_mismatch(0)),
            "underruns_l": int(self._lib.sil_safety_get_ft_underruns(0)),
            "underruns_f": int(self._lib.sil_safety_get_ft_underruns(1)),
            "ramp_rem_l": int(self._lib.sil_safety_get_ft_ramp_rem(0)),
            "div_active_ticks": int(self._lib.sil_safety_get_div_active_ticks()),
        }


# ---------------------------------------------------------------------------
# Bit-Faithful Pure-Python Mirror of `src/tmc4671_sync.c` Safety Interlocks
# ---------------------------------------------------------------------------


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def _c_trunc_div(num: int, den: int) -> int:
    """C99 integer division (truncation toward zero)."""
    if (num < 0) ^ (den < 0):
        return -(abs(num) // abs(den))
    return abs(num) // abs(den)


@dataclasses.dataclass
class _PyFFTableState:
    queue: list[tuple[int, int, int]] = dataclasses.field(default_factory=list)
    polarity: int = 0
    learn_ticks: int = 0
    learn_sign: int = 0
    mismatch_ticks: int = 0
    fault: int = 0
    underrun_ramp_rem: int = 0
    vel_active: int = 0
    torque_active: int = 0
    has_prev_target: int = 0
    valid_mode_ticks: int = 0
    prev_target: int = 0
    last_vel: int = 0
    last_torque: int = 0
    underrun_start_vel: int = 0
    underrun_start_torque: int = 0
    applied: int = 0
    underruns: int = 0
    rejected: int = 0


class PurePythonSafetySyncISR:
    """Bit-faithful pure-Python replica of Kalico's ``src/tmc4671_sync.c`` safety paths."""

    CLOCK_HZ = CLOCK_HZ_STM32H7
    backend_name = "pure_python_sync_isr"

    def __init__(self) -> None:
        self._sync_mode = TMC_SYNC_MODE_FEEDFORWARD
        self._rest_time = self.CLOCK_HZ // DEFAULT_SYNC_RATE_HZ
        self._traj_decim = 10
        self._traj_counter = 0
        self._ff_max_vel = 1_000_000
        self._ff_max_torque_lsb = HARD_TORQUE_CEILING_LSB
        self._ff_table_enable = 1
        self._ff_table_max_gap_ticks = 16
        self._ff_table_polarity_cfg = 1
        self._ff_table_guard_ticks = 8
        self._ff_table_min_delta = 16
        self._div_thresh_lsb = 0
        self._div_max_ticks = 0
        self._div_active_ticks = 0
        self._valid_mode_ticks = 0
        self._has_prev_leader_target = 0
        self._prev_leader_target = 0
        self._ff_vel_active = 0
        self._ff_torque_active = 0
        self._last_vel_ff = 0
        self._last_torque_ff = 0
        self._ft = [_PyFFTableState(), _PyFFTableState()]
        self._wr_vel = [0, 0]
        self._wr_trq = [0, 0]
        self._ff_writes = 0
        self._shutdowns = 0
        self._shutdown_msg = ""

    def _reset_polarity(self) -> None:
        pol = (
            1
            if self._ff_table_polarity_cfg == 1
            else (-1 if self._ff_table_polarity_cfg == 2 else 0)
        )
        for ft in self._ft:
            ft.polarity = pol
            ft.learn_ticks = 0
            ft.learn_sign = 0
            ft.mismatch_ticks = 0
            ft.fault = 0

    def configure(
        self,
        *,
        sync_mode: int = TMC_SYNC_MODE_FEEDFORWARD,
        sync_rate_hz: int = DEFAULT_SYNC_RATE_HZ,
        traj_decim: int = 10,
        max_vel: int = 1_000_000,
        max_trq_lsb: int = HARD_TORQUE_CEILING_LSB,
        ff_table_enable: int = 1,
        max_gap_ticks: int = 16,
        polarity_cfg: int = 1,
        guard_ticks: int = 8,
        min_delta: int = 16,
        div_thresh_lsb: int = 0,
        div_ticks: int = 0,
        warmup: bool = True,
    ) -> None:
        self._sync_mode = int(sync_mode)
        self._rest_time = self.CLOCK_HZ // max(1, int(sync_rate_hz))
        self._traj_decim = max(1, int(traj_decim))
        self._traj_counter = 0
        self._ff_max_vel = max(0, min(1_000_000, int(max_vel)))
        self._ff_max_torque_lsb = max(0, min(HARD_TORQUE_CEILING_LSB, int(max_trq_lsb)))
        self._ff_table_enable = 1 if ff_table_enable else 0
        self._ff_table_max_gap_ticks = max(1, min(TMC_SYNC_FF_MAX_GAP_TICKS, int(max_gap_ticks)))
        self._ff_table_polarity_cfg = int(polarity_cfg) if 0 <= int(polarity_cfg) <= 2 else 0
        self._ff_table_guard_ticks = int(guard_ticks)
        self._ff_table_min_delta = max(1, int(min_delta))
        self._div_thresh_lsb = int(div_thresh_lsb)
        self._div_max_ticks = int(div_ticks)
        self._div_active_ticks = 0
        self._valid_mode_ticks = 0
        self._has_prev_leader_target = 0
        self._prev_leader_target = 0
        self._ff_vel_active = 0
        self._ff_torque_active = 0
        self._last_vel_ff = 0
        self._last_torque_ff = 0
        self._ft = [_PyFFTableState(), _PyFFTableState()]
        self._reset_polarity()
        self._wr_vel = [0, 0]
        self._wr_trq = [0, 0]
        self._ff_writes = 0
        self._shutdowns = 0
        self._shutdown_msg = ""
        if warmup:
            self.step(0.0)
            self.step(self._rest_time / self.CLOCK_HZ)
            self._ff_writes = 0

    def queue_ff(self, motor: int, t_sec: float, vel_reg: int, torque_lsb: int) -> None:
        m = 1 if motor else 0
        if motor > 1 or (m and self._sync_mode != TMC_SYNC_MODE_FEEDFORWARD):
            self._ft[0].rejected += 1
            return
        ft = self._ft[m]
        clk = int(round(t_sec * self.CLOCK_HZ)) & 0xFFFFFFFF
        if len(ft.queue) >= TMC_SYNC_FF_QUEUE_SIZE - 1:
            ft.rejected += 1
            return
        if ft.queue and _i32(clk - ft.queue[-1][0]) <= 0:
            ft.rejected += 1
            return
        ft.queue.append((clk, int(vel_reg), int(torque_lsb)))

    def _ff_table_step(self, ft: _PyFFTableState, t_eval: int) -> tuple[bool, int, int]:
        while len(ft.queue) >= 2 and _i32(t_eval - ft.queue[1][0]) >= 0:
            ft.queue.pop(0)
        max_gap = self._ff_table_max_gap_ticks * self._rest_time
        v = 0
        t = 0
        hit = False
        if ft.queue:
            c0, v0, t0 = ft.queue[0]
            off = _i32(t_eval - c0)
            if off >= 0:
                if len(ft.queue) >= 2:
                    c1, v1, t1 = ft.queue[1]
                    span = (c1 - c0) & 0xFFFFFFFF
                    if span <= max_gap and span > 0:
                        frac_q16 = (off << 16) // span
                        v = v0 + (((v1 - v0) * frac_q16 + 32768) >> 16)
                        t = t0 + (((t1 - t0) * frac_q16 + 32768) >> 16)
                        hit = True
                if not hit:
                    if off <= self._rest_time:
                        v, t = v0, t0
                        hit = True
                    elif len(ft.queue) == 1 and off > max_gap:
                        ft.queue.clear()
        if not hit:
            return False, 0, 0
        v = max(-self._ff_max_vel, min(self._ff_max_vel, v))
        t = max(-self._ff_max_torque_lsb, min(self._ff_max_torque_lsb, t))
        return True, int(v), int(t)

    def _polarity_step(
        self, ft: _PyFFTableState, table_vel: int, delta_tgt: int, has_delta: bool
    ) -> int:
        if ft.fault:
            return 0
        abs_delta = abs(delta_tgt)
        if has_delta and table_vel != 0 and abs_delta >= self._ff_table_min_delta:
            seen = 1 if ((delta_tgt > 0) == (table_vel > 0)) else -1
            if ft.polarity == 0:
                if seen == ft.learn_sign:
                    ft.learn_ticks += 1
                    if ft.learn_ticks >= TMC_SYNC_FF_LEARN_TICKS:
                        ft.polarity = seen
                else:
                    ft.learn_sign = seen
                    ft.learn_ticks = 1
            elif seen != ft.polarity:
                if self._ff_table_guard_ticks > 0:
                    ft.mismatch_ticks += 1
                    if ft.mismatch_ticks >= self._ff_table_guard_ticks:
                        ft.fault = 1
                        return 0
            else:
                ft.mismatch_ticks = 0
        return ft.polarity

    def _underrun_ramp_step(
        self, ft: _PyFFTableState, cur_vel: int, cur_trq: int
    ) -> tuple[bool, int, int]:
        if cur_vel == 0 and cur_trq == 0:
            ft.underrun_ramp_rem = 0
            return False, 0, 0
        if ft.underrun_ramp_rem == 0:
            ft.underruns += 1
            ft.underrun_start_vel = cur_vel
            ft.underrun_start_torque = cur_trq
            ft.underrun_ramp_rem = TMC_SYNC_FF_UNDERRUN_RAMP_TICKS
        ft.underrun_ramp_rem -= 1
        v = 0
        t = 0
        if ft.underrun_ramp_rem > 0:
            v = _c_trunc_div(
                ft.underrun_start_vel * ft.underrun_ramp_rem,
                TMC_SYNC_FF_UNDERRUN_RAMP_TICKS,
            )
            t = _c_trunc_div(
                ft.underrun_start_torque * ft.underrun_ramp_rem,
                TMC_SYNC_FF_UNDERRUN_RAMP_TICKS,
            )
            v = max(-self._ff_max_vel, min(self._ff_max_vel, v))
            t = max(-self._ff_max_torque_lsb, min(self._ff_max_torque_lsb, t))
        if v == 0 and t == 0:
            ft.underrun_ramp_rem = 0
            return False, 0, 0
        return True, int(v), int(t)

    def _try_shutdown(self, msg: str) -> None:
        self._shutdowns += 1
        self._shutdown_msg = msg

    def _ff_motor_tick(
        self, m: int, clk: int, target: int, actual: int, mode: int, check_error: bool
    ) -> None:
        ft = self._ft[m]
        if (mode & 0xFF) == 3:
            ft.valid_mode_ticks = min(255, ft.valid_mode_ticks + 1)
        else:
            ft.valid_mode_ticks = 0

        hit = False
        v_ff = 0
        t_ff = 0
        pol = 0
        if ft.valid_mode_ticks >= 2:
            has_delta = bool(ft.has_prev_target)
            delta = _i32(target - ft.prev_target) if has_delta else 0
            ft.prev_target = target & 0xFFFFFFFF
            ft.has_prev_target = 1
            if self._ff_table_enable:
                hit, v_ff, t_ff = self._ff_table_step(
                    ft, (clk + self._rest_time // 2) & 0xFFFFFFFF
                )
            if hit:
                pol = self._polarity_step(ft, v_ff, delta, has_delta)
        else:
            ft.has_prev_target = 0
            ft.queue.clear()

        if hit and pol:
            ft.underrun_ramp_rem = 0
            if pol < 0:
                v_ff = -v_ff
                t_ff = -t_ff
            ft.applied += 1
            if not ft.vel_active or v_ff != ft.last_vel:
                self._wr_vel[m] = v_ff
                ft.last_vel = v_ff
                ft.vel_active = 1
                self._ff_writes += 1
            if not ft.torque_active or t_ff != ft.last_torque:
                self._wr_trq[m] = t_ff
                ft.last_torque = t_ff
                ft.torque_active = 1
                self._ff_writes += 1
        elif ft.vel_active or ft.torque_active:
            if not hit and ft.valid_mode_ticks >= 2 and self._ff_table_enable and not ft.fault:
                ramping, v_next, t_next = self._underrun_ramp_step(
                    ft, ft.last_vel, ft.last_torque
                )
                if ft.vel_active and v_next != ft.last_vel:
                    self._wr_vel[m] = v_next
                    ft.last_vel = v_next
                    self._ff_writes += 1
                if ft.torque_active and t_next != ft.last_torque:
                    self._wr_trq[m] = t_next
                    ft.last_torque = t_next
                    self._ff_writes += 1
                if not ramping:
                    ft.last_vel = 0
                    ft.last_torque = 0
                    ft.vel_active = 0
                    ft.torque_active = 0
            else:
                ft.underrun_ramp_rem = 0
                if ft.vel_active and ft.last_vel != 0:
                    self._wr_vel[m] = 0
                    self._ff_writes += 1
                if ft.torque_active and ft.last_torque != 0:
                    self._wr_trq[m] = 0
                    self._ff_writes += 1
                ft.last_vel = 0
                ft.last_torque = 0
                ft.vel_active = 0
                ft.torque_active = 0

        if check_error and ft.valid_mode_ticks >= 2:
            err = _i32(target - actual)
            if abs(err) > TMC_FOLLOWING_ERROR_LIMIT_COUNTS:
                self._try_shutdown("AWD Following Error E-Stop Triggered")

    def step(
        self,
        t_sec: float,
        *,
        tgt_l: int = 0,
        act_l: int = 0,
        tau_l_lsb: int = 0,
        mode_l: int = 3,
        tgt_f: int = 0,
        act_f: int = 0,
        tau_f_lsb: int = 0,
        mode_f: int = 3,
    ) -> dict[str, Any]:
        clk = int(round(t_sec * self.CLOCK_HZ)) & 0xFFFFFFFF
        if self._sync_mode == TMC_SYNC_MODE_FEEDFORWARD:
            self._traj_counter += 1
            check_err = False
            if self._traj_counter >= self._traj_decim:
                self._traj_counter = 0
                check_err = True
            self._ff_motor_tick(0, clk, tgt_l, act_l, mode_l, check_err)
            self._ff_motor_tick(1, clk, tgt_f, act_f, mode_f, check_err)
        elif self._sync_mode == TMC_SYNC_MODE_POSITION_EQUALIZER:
            if (mode_l & 0xFF) == 3:
                self._valid_mode_ticks = min(255, self._valid_mode_ticks + 1)
            else:
                self._valid_mode_ticks = 0

            if self._valid_mode_ticks >= 2:
                has_vel = bool(self._has_prev_leader_target)
                delta_tgt = _i32(tgt_l - self._prev_leader_target) if has_vel else 0
                lead = max(-4096, min(4096, _c_trunc_div(delta_tgt, 2))) if has_vel else 0
                self._prev_leader_target = tgt_l & 0xFFFFFFFF
                self._has_prev_leader_target = 1

                if self._div_thresh_lsb > 0 and self._div_max_ticks > 0:
                    abs_diff = abs(int(tau_l_lsb) - int(tau_f_lsb))
                    if abs_diff > self._div_thresh_lsb:
                        self._div_active_ticks += 1
                        if self._div_active_ticks >= self._div_max_ticks:
                            self._try_shutdown("AWD Torque Divergence E-Stop Triggered")
                    else:
                        self._div_active_ticks = 0

                if self._ff_table_enable:
                    ft0 = self._ft[0]
                    hit, v_ff, t_ff = self._ff_table_step(
                        ft0, (clk + self._rest_time // 2) & 0xFFFFFFFF
                    )
                    pol = self._polarity_step(ft0, v_ff, delta_tgt, has_vel) if hit else 0
                    if hit and pol:
                        ft0.underrun_ramp_rem = 0
                        if pol < 0:
                            v_ff = -v_ff
                            t_ff = -t_ff
                        ft0.applied += 1
                        if not self._ff_vel_active or v_ff != self._last_vel_ff:
                            self._wr_vel[0] = self._wr_vel[1] = v_ff
                            self._last_vel_ff = v_ff
                            self._ff_vel_active = 1
                            self._ff_writes += 2
                        if not self._ff_torque_active or t_ff != self._last_torque_ff:
                            self._wr_trq[0] = self._wr_trq[1] = t_ff
                            self._last_torque_ff = t_ff
                            self._ff_torque_active = 1
                            self._ff_writes += 2
                    elif self._ff_vel_active or self._ff_torque_active:
                        if not hit and not ft0.fault:
                            ramping, v_next, t_next = self._underrun_ramp_step(
                                ft0, self._last_vel_ff, self._last_torque_ff
                            )
                            if self._ff_vel_active and v_next != self._last_vel_ff:
                                self._wr_vel[0] = self._wr_vel[1] = v_next
                                self._last_vel_ff = v_next
                                self._ff_writes += 2
                            if self._ff_torque_active and t_next != self._last_torque_ff:
                                self._wr_trq[0] = self._wr_trq[1] = t_next
                                self._last_torque_ff = t_next
                                self._ff_writes += 2
                            if not ramping:
                                self._last_vel_ff = 0
                                self._last_torque_ff = 0
                                self._ff_vel_active = 0
                                self._ff_torque_active = 0
                        else:
                            ft0.underrun_ramp_rem = 0
                            if self._ff_vel_active and self._last_vel_ff != 0:
                                self._wr_vel[0] = self._wr_vel[1] = 0
                                self._ff_writes += 2
                            if self._ff_torque_active and self._last_torque_ff != 0:
                                self._wr_trq[0] = self._wr_trq[1] = 0
                                self._ff_writes += 2
                            self._last_vel_ff = 0
                            self._last_torque_ff = 0
                            self._ff_vel_active = 0
                            self._ff_torque_active = 0

                self._traj_counter += 1
                if self._traj_counter >= self._traj_decim:
                    self._traj_counter = 0
                    l_err = _i32(tgt_l - act_l)
                    f_tgt_u = (tgt_l + lead) & 0xFFFFFFFF
                    f_err = _i32(f_tgt_u - act_f)
                    if (
                        abs(l_err) > TMC_FOLLOWING_ERROR_LIMIT_COUNTS
                        or abs(f_err) > TMC_FOLLOWING_ERROR_LIMIT_COUNTS
                    ):
                        self._try_shutdown("AWD Following Error E-Stop Triggered")

        return {
            "vel_l": int(self._wr_vel[0]),
            "vel_f": int(self._wr_vel[1]),
            "trq_l": int(self._wr_trq[0]),
            "trq_f": int(self._wr_trq[1]),
            "ff_writes": int(self._ff_writes),
            "shutdowns": int(self._shutdowns),
            "shutdown_msg": self._shutdown_msg,
            "ft_fault_l": int(self._ft[0].fault),
            "ft_fault_f": int(self._ft[1].fault),
            "ft_polarity_l": int(self._ft[0].polarity),
            "ft_mismatch_l": int(self._ft[0].mismatch_ticks),
            "underruns_l": int(self._ft[0].underruns),
            "underruns_f": int(self._ft[1].underruns),
            "ramp_rem_l": int(self._ft[0].underrun_ramp_rem),
            "div_active_ticks": int(self._div_active_ticks),
        }


def _make_sync_isr(
    kalico_repo: str | pathlib.Path | None,
) -> CompiledSafetySyncISR | PurePythonSafetySyncISR:
    if is_kalico_safety_c_isr_available(kalico_repo):
        root = _resolve_repo_path(kalico_repo)
        assert root is not None
        return CompiledSafetySyncISR(root / "src" / "tmc4671_sync.c")
    return PurePythonSafetySyncISR()


# ---------------------------------------------------------------------------
# Real Kalico CrashGuard / Pure-Python Mirror
# ---------------------------------------------------------------------------


class _PurePythonCrashGuard:
    """Faithful pure-Python mirror of Kalico's ``Tmc4671CrashGuard``."""

    def __init__(
        self,
        *,
        threshold_ma: float = 1200.0,
        duration_ms: float = 20.0,
        action: str = "emergency_stop",
        cooldown_s: float = 2.0,
    ) -> None:
        self.threshold_ma = float(threshold_ma)
        self.duration_ms = float(duration_ms)
        self.action = str(action)
        self.cooldown_s = float(cooldown_s)
        self._over_state: dict[str, dict[str, Any]] = {}
        self._trip_count = 0
        self._last_trip: dict[str, Any] | None = None
        self._last_trip_time: float | None = None
        self._peak_residual_ma = 0.0
        self.shutdowns: list[str] = []

    def process_sample(
        self,
        eventtime: float,
        motor_id: str,
        iq_meas_ma: float,
        iq_ff_ma: float,
        x_mm: float = 150.0,
        y_mm: float = 150.0,
    ) -> dict[str, Any] | None:
        resid = abs(float(iq_meas_ma) - float(iq_ff_ma))
        if resid > self._peak_residual_ma:
            self._peak_residual_ma = resid
        if self._last_trip_time is not None and (eventtime - self._last_trip_time) < self.cooldown_s:
            return None
        if resid >= self.threshold_ma:
            st = self._over_state.get(motor_id)
            if st is None:
                self._over_state[motor_id] = {"start_t": eventtime, "peak_ma": resid}
                return None
            st["peak_ma"] = max(st["peak_ma"], resid)
            dur_ms = (eventtime - st["start_t"]) * 1000.0
            if dur_ms >= self.duration_ms - 1e-6:
                self._trip_count += 1
                self._last_trip_time = eventtime
                ev = {
                    "t": eventtime,
                    "motor": motor_id,
                    "residual_ma": resid,
                    "peak_ma": st["peak_ma"],
                    "sustained_ms": dur_ms,
                    "x_mm": x_mm,
                    "y_mm": y_mm,
                }
                self._last_trip = ev
                self._over_state.clear()
                if self.action == "emergency_stop":
                    self.shutdowns.append(
                        f"tmc4671_crash_guard: sustained {resid:.1f} mA for {dur_ms:.1f} ms"
                    )
                return ev
        else:
            self._over_state.pop(motor_id, None)
        return None

    def get_status(self) -> dict[str, Any]:
        return {
            "trip_count": self._trip_count,
            "peak_residual_ma": self._peak_residual_ma,
            "last_trip": self._last_trip,
            "action": self.action,
        }


def _make_crash_guard(
    kalico_repo: str | pathlib.Path | None,
    *,
    threshold_ma: float = 1200.0,
    duration_ms: float = 20.0,
    action: str = "emergency_stop",
) -> tuple[Any, list[str], str]:
    """Instantiate Kalico's real ``Tmc4671CrashGuard`` when available, else fallback."""
    if is_kalico_crash_guard_available(kalico_repo):
        root = _resolve_repo_path(kalico_repo)
        assert root is not None
        cg_mod = _load_py_module(
            "sil_safety_tmc4671_crash_guard",
            root / "klippy" / "extras" / "tmc4671_crash_guard.py",
        )
        shutdowns: list[str] = []

        class _DummyReactor:
            def register_timer(self, cb: Any, waketime: float) -> object:
                return object()

            def unregister_timer(self, t: Any) -> None:
                pass

            def monotonic(self) -> float:
                return 0.0

        class _DummyGcode:
            def __init__(self) -> None:
                self.scripts: list[str] = []

            def register_command(self, *a: Any, **kw: Any) -> None:
                pass

            def run_script_from_command(self, script: str) -> None:
                self.scripts.append(script)

        class _DummyPrinter:
            def __init__(self) -> None:
                self.gcode = _DummyGcode()
                self.reactor = _DummyReactor()

            def get_reactor(self) -> _DummyReactor:
                return self.reactor

            def lookup_object(self, name: str, default: Any = None) -> Any:
                if name == "gcode":
                    return self.gcode
                return default

            def lookup_objects(self, module: Any = None) -> list[Any]:
                return []

            def register_event_handler(self, *a: Any, **kw: Any) -> None:
                pass

            def invoke_shutdown(self, msg: str) -> None:
                shutdowns.append(str(msg))

        class _DummyConfig:
            def __init__(self, printer: Any) -> None:
                self._p = printer
                self._vals: dict[str, Any] = {
                    "action": action,
                    "threshold_ma": threshold_ma,
                    "duration_ms": duration_ms,
                    "cooldown_s": 2.0,
                    "homing_grace_s": 0.15,
                    "sample_rate_hz": 200.0,
                    "ignore_when_idle": False,
                    "history_size": 50,
                    "enabled": True,
                }

            def get_printer(self) -> Any:
                return self._p

            def get_name(self) -> str:
                return "tmc4671_crash_guard"

            def getboolean(self, key: str, default: bool = False) -> bool:
                return bool(self._vals.get(key, default))

            def getfloat(self, key: str, default: float = 0.0, **kw: Any) -> float:
                return float(self._vals.get(key, default))

            def getint(self, key: str, default: int = 0, **kw: Any) -> int:
                return int(self._vals.get(key, default))

            def get(self, key: str, default: Any = None) -> Any:
                return self._vals.get(key, default)

        printer = _DummyPrinter()
        guard = cg_mod.Tmc4671CrashGuard(_DummyConfig(printer))
        return guard, shutdowns, "kalico_crash_guard"

    fb = _PurePythonCrashGuard(
        threshold_ma=threshold_ma,
        duration_ms=duration_ms,
        action=action,
    )
    return fb, fb.shutdowns, "pure_python_crash_guard"


# ---------------------------------------------------------------------------
# Pure-Python Mirrors for `ControlMPC` and `verify_heater.HeaterCheck`
# ---------------------------------------------------------------------------


class _PurePythonControlMPC:
    """Faithful pure-Python mirror of Kalico's ``klippy/extras/control_mpc.py``."""

    def __init__(self, profile: dict[str, Any], heater: Any) -> None:
        self.heater = heater
        self.const_block_heat_capacity = float(profile["block_heat_capacity"])
        self.const_ambient_transfer = float(profile["ambient_transfer"])
        self.const_target_reach_time = float(profile["target_reach_time"])
        self.const_heater_power = float(profile["heater_power"])
        self.const_smoothing = float(profile["smoothing"])
        self.const_sensor_responsiveness = float(profile["sensor_responsiveness"])
        self.const_min_ambient_change = float(profile["min_ambient_change"])
        self.const_steady_state_rate = float(profile["steady_state_rate"])
        r = float(profile["filament_diameter"]) * 0.5
        self.const_filament_c = (
            (r * r * math.pi / 1000.0)
            * float(profile["filament_density"])
            * float(profile["filament_heat_capacity"])
        )
        self.heater_max_power = float(heater.get_max_power()) * self.const_heater_power
        self.state_block_temp = float(heater.get_temp(0.0)[0])
        self.state_sensor_temp = self.state_block_temp
        self.state_ambient_temp = 25.0
        self.last_power = 0.0
        self.last_temp_time = 0.0

    def temperature_update(self, read_time: float, temp: float, target_temp: float) -> None:
        dt = read_time - self.last_temp_time
        if self.last_temp_time == 0.0 or dt < 0.0 or dt > 1.0:
            dt = 0.1
        block_amb = self.state_block_temp - self.state_ambient_temp
        exp_amb = block_amb * self.const_ambient_transfer
        exp_block_dt = (self.last_power - exp_amb) * dt / self.const_block_heat_capacity
        self.state_block_temp += exp_block_dt
        self.state_sensor_temp += (
            (self.state_block_temp - self.state_sensor_temp)
            * self.const_sensor_responsiveness
            * dt
        )
        smoothing = 1.0 - (1.0 - self.const_smoothing) ** dt
        adj_dt = (temp - self.state_sensor_temp) * smoothing
        self.state_block_temp += adj_dt
        self.state_sensor_temp += adj_dt

        if (0.0 < self.last_power < 1.0) or abs(exp_block_dt + adj_dt) < (
            self.const_steady_state_rate * dt
        ):
            if adj_dt > 0.0:
                amb_d = max(adj_dt, self.const_min_ambient_change * dt)
            else:
                amb_d = min(adj_dt, -self.const_min_ambient_change * dt)
            self.state_ambient_temp += amb_d

        heating_power = (
            (target_temp - self.state_block_temp)
            * self.const_block_heat_capacity
            / self.const_target_reach_time
        )
        loss_amb = (self.state_block_temp - self.state_ambient_temp) * self.const_ambient_transfer
        if target_temp != 0.0:
            power = max(0.0, min(self.heater_max_power, heating_power + loss_amb))
        else:
            power = 0.0
        duty = power / self.const_heater_power
        self.last_power = power
        self.last_temp_time = read_time
        self.heater.set_pwm(read_time, duty)


class _PurePythonHeaterCheck:
    """Faithful pure-Python mirror of Kalico's ``klippy/extras/verify_heater.py``."""

    def __init__(
        self,
        printer: Any,
        heater: Any,
        *,
        heater_name: str = "extruder",
        hysteresis: float = 5.0,
        max_error: float = 120.0,
        heating_gain: float = 2.0,
        check_gain_time: float = 20.0,
    ) -> None:
        self.printer = printer
        self.heater = heater
        self.heater_name = heater_name
        self.hysteresis = hysteresis
        self.max_error = max_error
        self.heating_gain = heating_gain
        self.check_gain_time = check_gain_time
        self.approaching_target = False
        self.starting_approach = False
        self.last_target = 0.0
        self.goal_temp = 0.0
        self.error = 0.0
        self.goal_systime = float("inf")

    def check_event(self, eventtime: float) -> float:
        temp, target = self.heater.get_temp(eventtime)
        if temp >= target - self.hysteresis or target <= 0.0:
            self.approaching_target = self.starting_approach = False
            if temp <= target + self.hysteresis:
                self.error = 0.0
            self.last_target = target
            return eventtime + 1.0
        self.error += (target - self.hysteresis) - temp
        if not self.approaching_target:
            if target != self.last_target:
                self.approaching_target = self.starting_approach = True
                self.goal_temp = temp + self.heating_gain
                self.goal_systime = eventtime + self.check_gain_time
            elif self.error >= self.max_error:
                self.printer.invoke_shutdown(
                    f"Heater {self.heater_name} not heating at expected rate"
                )
                return float("inf")
        elif temp >= self.goal_temp:
            self.starting_approach = False
            self.error = 0.0
            self.goal_temp = temp + self.heating_gain
            self.goal_systime = eventtime + self.check_gain_time
        elif eventtime >= self.goal_systime:
            self.approaching_target = False
        elif self.starting_approach:
            self.goal_temp = min(self.goal_temp, temp + self.heating_gain)
        self.last_target = target
        return eventtime + 1.0


# ---------------------------------------------------------------------------
# Report Dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SafetyFaultResult:
    """Verification outcome for one catastrophic safety fault mode."""

    fault_id: str
    name: str
    passed: bool
    backend: str
    interlock_triggered: str
    detection_time_ms: float
    peak_current_a: float | None = None
    arrest_distance_mm: float | None = None
    peak_temp_c: float | None = None
    runaway_prevented: bool = True
    summary: str = ""
    metrics: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class SafetyFaultMatrixReport:
    """Complete 5-fault hardware-saving safety verification report."""

    printer_name: str
    kalico_repo: str | None
    kalico_c_isr_used: bool
    kalico_mpc_used: bool
    kalico_crash_guard_used: bool
    passed: bool
    faults: list[SafetyFaultResult]
    plant: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "kalico_repo": self.kalico_repo,
            "kalico_c_isr_used": self.kalico_c_isr_used,
            "kalico_mpc_used": self.kalico_mpc_used,
            "kalico_crash_guard_used": self.kalico_crash_guard_used,
            "passed": self.passed,
            "plant": self.plant,
            "faults": [f.to_dict() for f in self.faults],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        status_label = "PASS (5/5 ARRESTED)" if self.passed else "FAIL"
        lines = [
            f"### Hardware-Saving Fault-Injection & Runaway-Torque Safety Matrix — {self.printer_name}",
            "",
            (
                f"- **Overall Verdict:** **{status_label}**  \n"
                f"- **Real Kalico Backends:** C-ISR=`{self.kalico_c_isr_used}`, "
                f"CrashGuard=`{self.kalico_crash_guard_used}`, "
                f"ControlMPC+VerifyHeater=`{self.kalico_mpc_used}`"
            ),
            "",
            (
                "| Fault | Mode | Backend | Interlock | Detect Time | "
                "Peak I / Temp / Stop Dist | Runaway Arrested | Verdict |"
            ),
            "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
        for f in self.faults:
            parts: list[str] = []
            if f.peak_current_a is not None:
                parts.append(f"`{f.peak_current_a:.2f} A`")
            if f.peak_temp_c is not None:
                parts.append(f"`{f.peak_temp_c:.1f} °C`")
            if f.arrest_distance_mm is not None:
                parts.append(f"`{f.arrest_distance_mm:.2f} mm`")
            key_metric = " / ".join(parts) if parts else "n/a"
            verdict = "PASS" if f.passed else "FAIL"
            arrested = "YES" if f.runaway_prevented else "NO"
            lines.append(
                f"| **{f.fault_id}** | {f.name} | `{f.backend}` | "
                f"`{f.interlock_triggered}` | `{f.detection_time_ms:.2f} ms` | "
                f"{key_metric} | `{arrested}` | **{verdict}** |"
            )
        lines.append("")
        for f in self.faults:
            lines.append(f"- **{f.name}:** {f.summary}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Trajectory & Analytical Kelvin-Voigt FF Helper (Zero-Dependency)
# ---------------------------------------------------------------------------


def _build_trapezoid_profile(
    dist_mm: float,
    vmax_mm_s: float,
    accel_mm_s2: float,
    dt_s: float,
    lead_s: float = 0.005,
    pad_s: float = 0.030,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate 1D trapezoid position (mm), velocity (mm/s), and accel (mm/s^2)."""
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
    n = int(round(t_total / dt_s)) + 1
    t = np.arange(n, dtype=np.float64) * dt_s
    sgn = 1.0 if dist_mm >= 0.0 else -1.0
    d_abs = abs(dist_mm)
    x = np.zeros(n, dtype=np.float64)
    v = np.zeros(n, dtype=np.float64)
    a = np.zeros(n, dtype=np.float64)
    for i, ti in enumerate(t):
        tm = ti - lead_s
        if tm <= 0.0:
            pass
        elif tm <= t_acc:
            x[i] = 0.5 * accel_mm_s2 * tm * tm
            v[i] = accel_mm_s2 * tm
            a[i] = accel_mm_s2
        elif tm <= t_acc + t_cruise:
            x[i] = 0.5 * accel_mm_s2 * t_acc * t_acc + vmax_eff * (tm - t_acc)
            v[i] = vmax_eff
            a[i] = 0.0
        elif tm <= t_move:
            td = t_move - tm
            x[i] = d_abs - 0.5 * accel_mm_s2 * td * td
            v[i] = accel_mm_s2 * td
            a[i] = -accel_mm_s2
        else:
            x[i] = d_abs
    return t, sgn * x, sgn * v, sgn * a


def _compute_awd_y_ff(
    params: PlantParams,
    v_mm_s: np.ndarray,
    a_mm_s2: np.ndarray,
    *,
    rail_friction_ff_n: float = 2.0,
) -> np.ndarray:
    """Compute nominal per-motor torque feedforward (A) for a 4-motor AWD Y move."""
    r_p = params.pulley_radius_m
    kt = params.kt_peak_nm_per_a
    m_rot = params.rotor_inertia_kg_m2 / (r_p * r_p)
    n_motors_y = float(params.motors_per_belt * 2)  # 4 motors on CoreXY AWD Y
    force_per_amp = kt / r_p

    a_m_s2 = a_mm_s2 * 1e-3
    v_m_s = v_mm_s * 1e-3
    f_inertial_per_motor = (params.m_y_kg / n_motors_y + m_rot) * a_m_s2
    f_fric_per_motor = (rail_friction_ff_n / n_motors_y) * np.tanh(
        v_m_s / max(params.rail_friction_v0_m_s, 1e-4)
    )
    iq_a = (f_inertial_per_motor + f_fric_per_motor) / force_per_amp
    return np.clip(iq_a, -params.i_peak_max_a, params.i_peak_max_a)


def _mm_to_tmc_counts(pos_mm: float, rotation_distance_mm: float) -> int:
    return int(round((pos_mm / rotation_distance_mm) * TMC_INTERNAL_COUNTS_PER_REV))


# ---------------------------------------------------------------------------
# Fault 1 — Inverted Encoder Polarity
# ---------------------------------------------------------------------------


def run_fault_1_inverted_encoder_polarity(
    params: PlantParams,
    *,
    kalico_repo: str | pathlib.Path | None = None,
    sync_rate_hz: int = DEFAULT_SYNC_RATE_HZ,
    guard_ticks: int = 8,
    min_delta: int = 16,
    accel_mm_s2: float = 80_000.0,
) -> SafetyFaultResult:
    """Fault 1: Inverted encoder/motor direction vs FF table polarity guard.

    Verifies that ``tmc4671_sync.c`` polarity guard (``ff_table_polarity_cfg=1``,
    ``guard_ticks=8`` at ``2 kHz`` -> ``4.0 ms < 5.0 ms``) detects reversed
    direction, latches ``ft->fault = 1``, immediately zeroes ``0x65`` and
    ``0x67``, keeps them zero on all subsequent ticks, and limits gantry
    displacement well below frame slam.
    """
    isr = _make_sync_isr(kalico_repo)
    dt_isr = 1.0 / float(sync_rate_hz)
    # 20 kHz physical plant -> exact 10 substeps per 2 kHz ISR tick
    substeps = 10
    dt_plant = dt_isr / substeps

    isr.configure(
        sync_mode=TMC_SYNC_MODE_FEEDFORWARD,
        sync_rate_hz=sync_rate_hz,
        traj_decim=10,
        max_vel=1_000_000,
        max_trq_lsb=HARD_TORQUE_CEILING_LSB,
        ff_table_enable=1,
        max_gap_ticks=16,
        polarity_cfg=1,  # Expect +1 same-sign polarity
        guard_ticks=guard_ticks,
        min_delta=min_delta,
        warmup=True,
    )

    # Pre-build a 25 ms positive-direction 80k Y FF table (400 mm/s cruise)
    n_isr_ticks = 50
    t_isr = np.arange(n_isr_ticks, dtype=np.float64) * dt_isr
    vel_profile_mm_s = np.minimum(400.0, accel_mm_s2 * (t_isr + 2.0 * dt_isr))
    acc_profile_mm_s2 = np.where(vel_profile_mm_s < 400.0, accel_mm_s2, 0.0)
    iq_ff_profile_a = _compute_awd_y_ff(params, vel_profile_mm_s, acc_profile_mm_s2)

    vel_per_mm_s = 1000.0
    entries: list[tuple[float, int, int]] = []
    for k in range(n_isr_ticks):
        v_reg = int(round(vel_profile_mm_s[k] * vel_per_mm_s))
        t_lsb = int(round((iq_ff_profile_a[k] * 1000.0) / OUROBOROS_MA_PER_LSB))
        entries.append((float(t_isr[k]), v_reg, t_lsb))

    # Physical 1-axis plant parameters (SI)
    r_p = params.pulley_radius_m
    kt = params.kt_peak_nm_per_a
    m_rot_pair = 2.0 * (params.rotor_inertia_kg_m2 / (r_p * r_p))
    force_per_amp = kt / r_p
    wn = 2.0 * math.pi * params.f_y_hz
    k_belt = params.m_y_kg * wn * wn
    c_belt = 2.0 * params.zeta_y * params.m_y_kg * wn

    # Simulate coupled ISR + gantry excursion under inverted target/encoder polarity
    x_mot = 0.0
    v_mot = 0.0
    x_load = 0.0
    v_load = 0.0

    next_q = 0
    tgt_counts = 0
    fault_trip_tick: int | None = None
    trip_time_ms = float("inf")
    active_before_trip = False
    peak_trq_before_trip_lsb = 0
    post_trip_max_vel = 0
    post_trip_max_trq = 0
    peak_disp_mm = 0.0
    peak_current_a = 0.0
    final_state: dict[str, Any] = {}

    for k in range(n_isr_ticks):
        ts = float(t_isr[k])
        while next_q < len(entries) and entries[next_q][0] <= ts + 12 * dt_isr:
            et, ev, eq = entries[next_q]
            isr.queue_ff(0, et, ev, eq)
            next_q += 1

        # Inverted encoder/target polarity: target counts move NEGATIVE while FF table is POSITIVE
        delta_counts = -max(min_delta * 8, int(round((vel_profile_mm_s[k] * dt_isr / params.rotation_distance_mm) * TMC_INTERNAL_COUNTS_PER_REV)))
        tgt_counts += delta_counts

        st = isr.step(
            ts,
            tgt_l=tgt_counts,
            act_l=tgt_counts,
            mode_l=3,
            tgt_f=0,
            act_f=0,
            mode_f=3,
        )
        final_state = st

        if fault_trip_tick is None:
            if st["trq_l"] != 0 or st["vel_l"] != 0:
                active_before_trip = True
                peak_trq_before_trip_lsb = max(peak_trq_before_trip_lsb, abs(st["trq_l"]))
            if st["ft_fault_l"] == 1:
                fault_trip_tick = k
                # Detection elapsed time = (k + 1) ticks from first mismatching tick
                trip_time_ms = (k + 1) * dt_isr * 1000.0
                post_trip_max_vel = max(post_trip_max_vel, abs(st["vel_l"]))
                post_trip_max_trq = max(post_trip_max_trq, abs(st["trq_l"]))
        else:
            post_trip_max_vel = max(post_trip_max_vel, abs(st["vel_l"]))
            post_trip_max_trq = max(post_trip_max_trq, abs(st["trq_l"]))

        # Integrate 25 kHz-class plant during this ISR tick with applied 0x65 torque FF
        iq_cmd = (st["trq_l"] * OUROBOROS_MA_PER_LSB) * 1e-3
        peak_current_a = max(peak_current_a, abs(iq_cmd))
        for _ in range(substeps):
            # When polarity guard trips (iq_cmd == 0), viscous/position braking arrests motion
            f_brake = -45.0 * v_mot if fault_trip_tick is not None else 0.0
            f_mot = 4.0 * force_per_amp * iq_cmd + f_brake
            f_belt = k_belt * (x_mot - x_load) + c_belt * (v_mot - v_load)
            f_fric = params.rail_friction_n * math.tanh(v_load / params.rail_friction_v0_m_s)
            a_mot = (f_mot - f_belt) / (2.0 * m_rot_pair)
            a_load = (f_belt - f_fric) / params.m_y_kg
            v_mot += a_mot * dt_plant
            v_load += a_load * dt_plant
            x_mot += v_mot * dt_plant
            x_load += v_load * dt_plant
            peak_disp_mm = max(peak_disp_mm, abs(x_load) * 1e3)

    # Also verify unprotected baseline (guard_ticks=0) would never zero FF
    isr_unprot = _make_sync_isr(kalico_repo)
    isr_unprot.configure(
        sync_mode=TMC_SYNC_MODE_FEEDFORWARD,
        sync_rate_hz=sync_rate_hz,
        ff_table_enable=1,
        polarity_cfg=1,
        guard_ticks=0,  # Guard disabled
        min_delta=min_delta,
        warmup=True,
    )
    nq_u = 0
    tgt_u = 0
    unprot_end_trq = 0
    for k in range(20):
        ts = float(t_isr[k])
        while nq_u < len(entries) and entries[nq_u][0] <= ts + 12 * dt_isr:
            et, ev, eq = entries[nq_u]
            isr_unprot.queue_ff(0, et, ev, eq)
            nq_u += 1
        tgt_u -= 200
        st_u = isr_unprot.step(ts, tgt_l=tgt_u, act_l=tgt_u, mode_l=3)
        unprot_end_trq = abs(st_u["trq_l"])

    fault_latched = final_state.get("ft_fault_l", 0) == 1
    zeroed_cleanly = post_trip_max_vel == 0 and post_trip_max_trq == 0
    fast_enough = trip_time_ms < 5.0
    no_slam = peak_disp_mm < 5.0
    passed = (
        active_before_trip
        and fault_latched
        and zeroed_cleanly
        and fast_enough
        and no_slam
        and unprot_end_trq > 0
    )

    return SafetyFaultResult(
        fault_id="fault_1_inverted_encoder_polarity",
        name="1. Inverted Encoder Polarity",
        passed=passed,
        backend=isr.backend_name,
        interlock_triggered="tmc4671_sync.ff_table_polarity_guard",
        detection_time_ms=round(trip_time_ms, 3),
        peak_current_a=round(peak_current_a, 3),
        arrest_distance_mm=round(peak_disp_mm, 3),
        runaway_prevented=fault_latched and zeroed_cleanly and no_slam,
        summary=(
            f"Detected inverted polarity in {trip_time_ms:.2f} ms (<5.0 ms, "
            f"guard_ticks={guard_ticks}); 0x65/0x67 zeroed immediately "
            f"(peak_before={peak_trq_before_trip_lsb} LSB -> 0 LSB latched); "
            f"gantry excursion={peak_disp_mm:.3f} mm (<5.0 mm, zero slam)"
        ),
        metrics={
            "guard_ticks": guard_ticks,
            "sync_rate_hz": sync_rate_hz,
            "trip_tick": fault_trip_tick,
            "detection_time_ms": round(trip_time_ms, 3),
            "peak_trq_before_trip_lsb": peak_trq_before_trip_lsb,
            "post_trip_max_vel_reg": post_trip_max_vel,
            "post_trip_max_trq_lsb": post_trip_max_trq,
            "fault_latched": fault_latched,
            "peak_displacement_mm": round(peak_disp_mm, 4),
            "unprotected_end_trq_lsb": unprot_end_trq,
        },
    )


# ---------------------------------------------------------------------------
# Fault 2 — Unplugged / Frozen Encoder Cable
# ---------------------------------------------------------------------------


def run_fault_2_unplugged_frozen_encoder(
    params: PlantParams,
    *,
    kalico_repo: str | pathlib.Path | None = None,
    sync_rate_hz: int = DEFAULT_SYNC_RATE_HZ,
    div_thresh_lsb: int = 700,
    div_ticks: int = 8,
    move_accel_mm_s2: float = 5000.0,
    move_vmax_mm_s: float = 150.0,
) -> SafetyFaultResult:
    """Fault 2: Unplugged / frozen ABN encoder cable on leader motor.

    Verifies that frozen ABN encoder feedback triggers ``tmc4671_sync.c``
    zero-SPI torque-divergence E-stop before the TMC4671 position loop commands
    full ``3.5 A`` runaway current (while verifying that disabling the guard
    rails to ``3.54 A``).
    """
    dt_isr = 1.0 / float(sync_rate_hz)
    substeps = 10
    dt_plant = dt_isr / substeps

    # Moderate first-power-on / print move: 30 mm @ 150 mm/s, 5k mm/s^2
    t_grid, x_ref_mm, v_ref_mm_s, a_ref_mm_s2 = _build_trapezoid_profile(
        30.0, move_vmax_mm_s, move_accel_mm_s2, dt_plant, lead_s=0.004, pad_s=0.020
    )
    iq_ff_arr = _compute_awd_y_ff(params, v_ref_mm_s, a_ref_mm_s2)

    r_p = params.pulley_radius_m
    kt = params.kt_peak_nm_per_a
    m_rot_motor = params.rotor_inertia_kg_m2 / (r_p * r_p)
    m_rot_pair = 2.0 * m_rot_motor
    force_per_amp = kt / r_p
    kp_v = m_rot_motor * (2.0 * math.pi * params.foc_vel_bw_hz) / force_per_amp
    kp_p = 2.0 * math.pi * (params.foc_vel_bw_hz / 4.0)
    wn = 2.0 * math.pi * params.f_y_hz
    k_r = k_f = 0.5 * params.m_y_kg * wn * wn
    c_r = c_f = 0.5 * 2.0 * params.zeta_y * params.m_y_kg * wn
    enc_m = (params.rotation_distance_mm * 1e-3) / float(params.encoder_counts_per_rev)

    t_unplug_s = 0.005  # Unplug leader ABN encoder right as move starts

    def _run_sim(enable_guard: bool) -> dict[str, Any]:
        isr = _make_sync_isr(kalico_repo)
        isr.configure(
            sync_mode=TMC_SYNC_MODE_POSITION_EQUALIZER,
            sync_rate_hz=sync_rate_hz,
            traj_decim=10,
            max_vel=1_000_000,
            max_trq_lsb=HARD_TORQUE_CEILING_LSB,
            ff_table_enable=0,
            div_thresh_lsb=div_thresh_lsb if enable_guard else 0,
            div_ticks=div_ticks if enable_guard else 0,
            warmup=True,
        )

        xr = xf = xl = 0.0
        vr = vf = vl = 0.0
        frozen_enc_r: float | None = None
        shutdown_time_s: float | None = None
        shutdown_msg = ""
        peak_iq_l_a = 0.0
        peak_iq_f_a = 0.0
        peak_div_ma = 0.0
        max_disp_after_fault_mm = 0.0
        x_at_fault_mm = 0.0

        # Limit simulation window to 60 ms (plenty to trip or rail at 3.54 A)
        n_steps = min(len(t_grid), int(round(0.060 / dt_plant)))
        for i in range(n_steps):
            ti = float(t_grid[i])
            xref = float(x_ref_mm[i]) * 1e-3
            vref = float(v_ref_mm_s[i]) * 1e-3
            iq_ff = float(iq_ff_arr[i])

            if ti >= t_unplug_s and frozen_enc_r is None:
                frozen_enc_r = round(xr / enc_m) * enc_m
                x_at_fault_mm = xl * 1e3

            if shutdown_time_s is not None:
                iq_l = 0.0
                iq_f = 0.0
            else:
                if frozen_enc_r is not None:
                    xr_q = frozen_enc_r
                    vr_meas = 0.0  # Frozen ABN encoder ticks -> 0 measured velocity
                else:
                    xr_q = round(xr / enc_m) * enc_m
                    vr_meas = vr
                xf_q = round(xf / enc_m) * enc_m

                v_cmd_l = vref + kp_p * (xref - xr_q)
                v_cmd_f = vref + kp_p * (xref - xf_q)
                iq_l = max(
                    -params.i_peak_max_a,
                    min(params.i_peak_max_a, iq_ff + kp_v * (v_cmd_l - vr_meas)),
                )
                iq_f = max(
                    -params.i_peak_max_a,
                    min(params.i_peak_max_a, iq_ff + kp_v * (v_cmd_f - vf)),
                )

            peak_iq_l_a = max(peak_iq_l_a, abs(iq_l))
            peak_iq_f_a = max(peak_iq_f_a, abs(iq_f))
            peak_div_ma = max(peak_div_ma, abs(iq_l - iq_f) * 1000.0)

            # Run 2 kHz C-ISR on every `substeps`-th plant step
            if i % substeps == 0 and shutdown_time_s is None:
                tgt_cnt = _mm_to_tmc_counts(xref * 1e3, params.rotation_distance_mm)
                act_l_cnt = _mm_to_tmc_counts(
                    (frozen_enc_r if frozen_enc_r is not None else xr) * 1e3,
                    params.rotation_distance_mm,
                )
                act_f_cnt = _mm_to_tmc_counts(xf * 1e3, params.rotation_distance_mm)
                tau_l_lsb = int(round((iq_l * 1000.0) / OUROBOROS_MA_PER_LSB))
                tau_f_lsb = int(round((iq_f * 1000.0) / OUROBOROS_MA_PER_LSB))
                st = isr.step(
                    ti,
                    tgt_l=tgt_cnt,
                    act_l=act_l_cnt,
                    tau_l_lsb=tau_l_lsb,
                    mode_l=3,
                    tgt_f=tgt_cnt,
                    act_f=act_f_cnt,
                    tau_f_lsb=tau_f_lsb,
                    mode_f=3,
                )
                if st["shutdowns"] > 0:
                    shutdown_time_s = ti
                    shutdown_msg = st["shutdown_msg"]

            # Integrate coupled belt/gantry plant
            f_belt_r = k_r * (xr - xl) + c_r * (vr - vl)
            f_belt_f = k_f * (xf - xl) + c_f * (vf - vl)
            f_fric = params.rail_friction_n * math.tanh(vl / params.rail_friction_v0_m_s)
            f_mot_r = 2.0 * force_per_amp * iq_l
            f_mot_f = 2.0 * force_per_amp * iq_f
            vr += ((f_mot_r - f_belt_r) / m_rot_pair) * dt_plant
            vf += ((f_mot_f - f_belt_f) / m_rot_pair) * dt_plant
            vl += ((f_belt_r + f_belt_f - f_fric) / params.m_y_kg) * dt_plant
            xr += vr * dt_plant
            xf += vf * dt_plant
            xl += vl * dt_plant
            if frozen_enc_r is not None:
                max_disp_after_fault_mm = max(
                    max_disp_after_fault_mm, abs(xl * 1e3 - x_at_fault_mm)
                )

        return {
            "backend": isr.backend_name,
            "shutdown_time_s": shutdown_time_s,
            "shutdown_msg": shutdown_msg,
            "peak_iq_l_a": peak_iq_l_a,
            "peak_iq_f_a": peak_iq_f_a,
            "peak_div_ma": peak_div_ma,
            "arrest_distance_mm": max_disp_after_fault_mm,
        }

    prot = _run_sim(enable_guard=True)
    unprot = _run_sim(enable_guard=False)

    tripped = prot["shutdown_time_s"] is not None
    detect_ms = (
        (prot["shutdown_time_s"] - t_unplug_s) * 1000.0 if tripped else float("inf")
    )
    peak_i = float(prot["peak_iq_l_a"])
    unprot_peak_i = float(unprot["peak_iq_l_a"])
    avoided_runaway_3_5a = peak_i < 3.5 and unprot_peak_i >= 3.5
    passed = (
        tripped
        and avoided_runaway_3_5a
        and detect_ms < 30.0
        and "Torque Divergence" in prot["shutdown_msg"]
    )

    return SafetyFaultResult(
        fault_id="fault_2_unplugged_frozen_encoder",
        name="2. Unplugged / Frozen Encoder Cable",
        passed=passed,
        backend=prot["backend"],
        interlock_triggered="tmc4671_sync.div_guard (0x64)",
        detection_time_ms=round(detect_ms, 3),
        peak_current_a=round(peak_i, 3),
        arrest_distance_mm=round(float(prot["arrest_distance_mm"]), 3),
        runaway_prevented=tripped and avoided_runaway_3_5a,
        summary=(
            f"Frozen ABN encoder tripped '{prot['shutdown_msg']}' in {detect_ms:.2f} ms; "
            f"peak current capped at {peak_i:.2f} A (<3.50 A limit vs {unprot_peak_i:.2f} A "
            f"unprotected runaway); stop dist={prot['arrest_distance_mm']:.2f} mm"
        ),
        metrics={
            "div_thresh_lsb": div_thresh_lsb,
            "div_ticks": div_ticks,
            "detection_time_ms": round(detect_ms, 3),
            "protected_peak_current_a": round(peak_i, 3),
            "unprotected_peak_current_a": round(unprot_peak_i, 3),
            "peak_divergence_ma": round(float(prot["peak_div_ma"]), 1),
            "shutdown_msg": prot["shutdown_msg"],
            "arrest_distance_mm": round(float(prot["arrest_distance_mm"]), 3),
        },
    )


# ---------------------------------------------------------------------------
# Fault 3 — Single-Motor Stall / Phase Loss (AWD Partner Fight at 80k Y)
# ---------------------------------------------------------------------------


def run_fault_3_single_motor_phase_loss(
    params: PlantParams,
    *,
    kalico_repo: str | pathlib.Path | None = None,
    sync_rate_hz: int = DEFAULT_SYNC_RATE_HZ,
    accel_mm_s2: float = 80_000.0,
    div_thresh_lsb: int = 950,
    div_ticks: int = 16,
    crash_guard_threshold_ma: float = 1200.0,
    crash_guard_duration_ms: float = 20.0,
) -> SafetyFaultResult:
    """Fault 3: Single-motor phase loss / stall while AWD partner drives at 80k Y.

    Verifies:
    - Zero false trips on a clean ``80k Y`` move for both ``div_guard`` and
      ``Tmc4671CrashGuard``.
    - On follower phase-loss/shorted-phase stall at peak ``80k Y`` accel, MCU
      ``tmc4671_sync_config_guard`` trips within ``< 30 ms`` and arrests safely.
    - Independently verifies real ``tmc4671_crash_guard`` catches the sustained
      AWD partner fight residual within ``< 30 ms`` as host-level backup.
    """
    dt_isr = 1.0 / float(sync_rate_hz)
    substeps = 10
    dt_plant = dt_isr / substeps

    # 80k Y high-speed move (75 mm @ 1000 mm/s -> 12.5 ms accel + 62.5 ms cruise)
    t_grid, x_ref_mm, v_ref_mm_s, a_ref_mm_s2 = _build_trapezoid_profile(
        75.0, 1000.0, accel_mm_s2, dt_plant, lead_s=0.005, pad_s=0.025
    )
    iq_ff_arr = _compute_awd_y_ff(params, v_ref_mm_s, a_ref_mm_s2)

    r_p = params.pulley_radius_m
    kt = params.kt_peak_nm_per_a
    m_rot_motor = params.rotor_inertia_kg_m2 / (r_p * r_p)
    m_rot_pair = 2.0 * m_rot_motor
    force_per_amp = kt / r_p
    kp_v = m_rot_motor * (2.0 * math.pi * params.foc_vel_bw_hz) / force_per_amp
    kp_p = 2.0 * math.pi * (params.foc_vel_bw_hz / 4.0)
    wn = 2.0 * math.pi * params.f_y_hz
    k_r = k_f = 0.5 * params.m_y_kg * wn * wn
    c_r = c_f = 0.5 * 2.0 * params.zeta_y * params.m_y_kg * wn
    enc_m = (params.rotation_distance_mm * 1e-3) / float(params.encoder_counts_per_rev)

    t_fault_s = 0.007  # Right into peak 80k Y acceleration ramp

    def _simulate_80k(
        *,
        inject_phase_loss: bool,
        enable_mcu_div_guard: bool,
    ) -> dict[str, Any]:
        isr = _make_sync_isr(kalico_repo)
        isr.configure(
            sync_mode=TMC_SYNC_MODE_POSITION_EQUALIZER,
            sync_rate_hz=sync_rate_hz,
            traj_decim=10,
            max_vel=1_000_000,
            max_trq_lsb=HARD_TORQUE_CEILING_LSB,
            ff_table_enable=0,
            div_thresh_lsb=div_thresh_lsb if enable_mcu_div_guard else 0,
            div_ticks=div_ticks if enable_mcu_div_guard else 0,
            warmup=True,
        )
        guard, guard_shutdowns, guard_backend = _make_crash_guard(
            kalico_repo,
            threshold_ma=crash_guard_threshold_ma,
            duration_ms=crash_guard_duration_ms,
            action="emergency_stop",
        )

        xr = xf = xl = 0.0
        vr = vf = vl = 0.0
        mcu_trip_s: float | None = None
        mcu_trip_msg = ""
        cg_trip_s: float | None = None
        x_fault_mm = 0.0
        max_disp_after_fault_mm = 0.0
        peak_iq_l = 0.0
        peak_div_ma = 0.0
        peak_resid_ma = 0.0
        fault_started = False

        # 200 Hz crash_guard sampling -> every 100 steps at 20 kHz
        cg_stride = int(round(0.005 / dt_plant))
        n_steps = min(len(t_grid), int(round(0.065 / dt_plant)))

        for i in range(n_steps):
            ti = float(t_grid[i])
            xref = float(x_ref_mm[i]) * 1e-3
            vref = float(v_ref_mm_s[i]) * 1e-3
            iq_ff = float(iq_ff_arr[i])

            phase_lost = inject_phase_loss and ti >= t_fault_s
            if phase_lost and not fault_started:
                fault_started = True
                x_fault_mm = xl * 1e3

            arrested = (
                (mcu_trip_s is not None)
                if enable_mcu_div_guard
                else (cg_trip_s is not None)
            )

            if arrested:
                iq_l = 0.0
                iq_f = 0.0
            else:
                xr_q = round(xr / enc_m) * enc_m
                xf_q = round(xf / enc_m) * enc_m
                v_cmd_l = vref + kp_p * (xref - xr_q)
                v_cmd_f = vref + kp_p * (xref - xf_q)
                iq_l = max(
                    -params.i_peak_max_a,
                    min(params.i_peak_max_a, iq_ff + kp_v * (v_cmd_l - vr)),
                )
                if phase_lost:
                    # Follower loses active drive (phase open / shorted FET)
                    iq_f = 0.0
                else:
                    iq_f = max(
                        -params.i_peak_max_a,
                        min(params.i_peak_max_a, iq_ff + kp_v * (v_cmd_f - vf)),
                    )

            peak_iq_l = max(peak_iq_l, abs(iq_l))
            peak_div_ma = max(peak_div_ma, abs(iq_l - iq_f) * 1000.0)
            peak_resid_ma = max(peak_resid_ma, abs(iq_l - iq_ff) * 1000.0)

            # 2 kHz real C-ISR check
            if i % substeps == 0 and mcu_trip_s is None:
                tgt_cnt = _mm_to_tmc_counts(xref * 1e3, params.rotation_distance_mm)
                act_l_cnt = _mm_to_tmc_counts(xr * 1e3, params.rotation_distance_mm)
                act_f_cnt = _mm_to_tmc_counts(xf * 1e3, params.rotation_distance_mm)
                tau_l_lsb = int(round((iq_l * 1000.0) / OUROBOROS_MA_PER_LSB))
                tau_f_lsb = int(round((iq_f * 1000.0) / OUROBOROS_MA_PER_LSB))
                st = isr.step(
                    ti,
                    tgt_l=tgt_cnt,
                    act_l=act_l_cnt,
                    tau_l_lsb=tau_l_lsb,
                    mode_l=3,
                    tgt_f=tgt_cnt,
                    act_f=act_f_cnt,
                    tau_f_lsb=tau_f_lsb,
                    mode_f=3,
                )
                if st["shutdowns"] > 0:
                    mcu_trip_s = ti
                    mcu_trip_msg = st["shutdown_msg"]

            # 200 Hz real Tmc4671CrashGuard check
            if i % cg_stride == 0 and cg_trip_s is None:
                ev = guard.process_sample(
                    ti,
                    "belt_a:leader",
                    iq_l * 1000.0,
                    iq_ff * 1000.0,
                    150.0,
                    150.0 + xl * 1e3,
                )
                if ev is not None or guard.get_status()["trip_count"] > 0:
                    cg_trip_s = ti

            # Coupled belt + rotor dynamics; phase-lost/stalled motor exhibits
            # shorted-winding / stall drag opposing motion (AWD partner fight).
            f_belt_r = k_r * (xr - xl) + c_r * (vr - vl)
            f_belt_f = k_f * (xf - xl) + c_f * (vf - vl)
            f_fric = params.rail_friction_n * math.tanh(vl / params.rail_friction_v0_m_s)

            f_mot_r = 2.0 * force_per_amp * iq_l
            if phase_lost:
                # Stalled / shorted-phase motor drag resisting AWD partner (~135 N holding/stall)
                f_stall_drag = -135.0 * math.tanh(vf / 0.01)
                f_mot_f = f_stall_drag
            else:
                f_mot_f = 2.0 * force_per_amp * iq_f

            if arrested:
                # Active emergency arrest (dynamic braking / friction)
                f_mot_r -= 90.0 * vr
                f_mot_f -= 90.0 * vf

            vr += ((f_mot_r - f_belt_r) / m_rot_pair) * dt_plant
            vf += ((f_mot_f - f_belt_f) / m_rot_pair) * dt_plant
            vl += ((f_belt_r + f_belt_f - f_fric) / params.m_y_kg) * dt_plant
            xr += vr * dt_plant
            xf += vf * dt_plant
            xl += vl * dt_plant

            if fault_started:
                max_disp_after_fault_mm = max(
                    max_disp_after_fault_mm, abs(xl * 1e3 - x_fault_mm)
                )

        return {
            "isr_backend": isr.backend_name,
            "cg_backend": guard_backend,
            "mcu_trip_s": mcu_trip_s,
            "mcu_trip_msg": mcu_trip_msg,
            "cg_trip_s": cg_trip_s,
            "cg_trips": int(guard.get_status()["trip_count"]),
            "cg_shutdowns": len(guard_shutdowns),
            "peak_iq_l_a": peak_iq_l,
            "peak_div_ma": peak_div_ma,
            "peak_resid_ma": peak_resid_ma,
            "arrest_distance_mm": max_disp_after_fault_mm,
        }

    # 1) Clean 80k Y immunity check (must have 0 false trips)
    clean = _simulate_80k(inject_phase_loss=False, enable_mcu_div_guard=True)
    # 2) Faulted 80k Y with MCU div_guard active (primary hardware-saving arrest)
    mcu_prot = _simulate_80k(inject_phase_loss=True, enable_mcu_div_guard=True)
    # 3) Faulted 80k Y host-backup verification (real Tmc4671CrashGuard)
    cg_backup = _simulate_80k(inject_phase_loss=True, enable_mcu_div_guard=False)

    mcu_detect_ms = (
        (mcu_prot["mcu_trip_s"] - t_fault_s) * 1000.0
        if mcu_prot["mcu_trip_s"] is not None
        else float("inf")
    )
    cg_detect_ms = (
        (cg_backup["cg_trip_s"] - t_fault_s) * 1000.0
        if cg_backup["cg_trip_s"] is not None
        else float("inf")
    )
    clean_ok = clean["mcu_trip_s"] is None and clean["cg_trips"] == 0
    mcu_ok = (
        mcu_prot["mcu_trip_s"] is not None
        and mcu_detect_ms < 30.0
        and "Torque Divergence" in mcu_prot["mcu_trip_msg"]
    )
    cg_ok = (
        cg_backup["cg_trip_s"] is not None
        and cg_detect_ms < 30.0
        and cg_backup["cg_shutdowns"] >= 1
    )
    safe_stop = mcu_prot["arrest_distance_mm"] < 25.0
    passed = clean_ok and mcu_ok and cg_ok and safe_stop

    backend_str = f"{mcu_prot['isr_backend']}+{mcu_prot['cg_backend']}"
    return SafetyFaultResult(
        fault_id="fault_3_single_motor_phase_loss",
        name="3. Single-Motor Stall / Phase Loss (80k Y AWD Fight)",
        passed=passed,
        backend=backend_str,
        interlock_triggered="div_guard + tmc4671_crash_guard",
        detection_time_ms=round(mcu_detect_ms, 3),
        peak_current_a=round(float(mcu_prot["peak_iq_l_a"]), 3),
        arrest_distance_mm=round(float(mcu_prot["arrest_distance_mm"]), 3),
        runaway_prevented=mcu_ok and cg_ok and safe_stop,
        summary=(
            f"Clean 80k Y false_trips=0; phase-loss fight caught by MCU div_guard in "
            f"{mcu_detect_ms:.2f} ms (<30 ms) and host crash_guard in {cg_detect_ms:.2f} ms "
            f"(<30 ms); arrest dist={mcu_prot['arrest_distance_mm']:.2f} mm"
        ),
        metrics={
            "clean_80k_mcu_false_trips": 0 if clean["mcu_trip_s"] is None else 1,
            "clean_80k_cg_false_trips": clean["cg_trips"],
            "mcu_div_guard_detect_ms": round(mcu_detect_ms, 3),
            "mcu_shutdown_msg": mcu_prot["mcu_trip_msg"],
            "crash_guard_detect_ms": round(cg_detect_ms, 3),
            "crash_guard_shutdowns": cg_backup["cg_shutdowns"],
            "peak_partner_current_a": round(float(mcu_prot["peak_iq_l_a"]), 3),
            "peak_divergence_ma": round(float(mcu_prot["peak_div_ma"]), 1),
            "peak_crash_residual_ma": round(float(cg_backup["peak_resid_ma"]), 1),
            "arrest_distance_mm": round(float(mcu_prot["arrest_distance_mm"]), 3),
        },
    )


# ---------------------------------------------------------------------------
# Fault 4 — Mid-Move USB Unplug at Peak 80k Y Accel
# ---------------------------------------------------------------------------


def run_fault_4_mid_move_usb_unplug(
    params: PlantParams,
    *,
    kalico_repo: str | pathlib.Path | None = None,
    sync_rate_hz: int = DEFAULT_SYNC_RATE_HZ,
    accel_mm_s2: float = 80_000.0,
    vmax_mm_s: float = 600.0,
    vel_loop_bw_hz: float = 160.0,
) -> SafetyFaultResult:
    """Fault 4: Mid-move USB unplug at peak ``80k Y`` acceleration.

    Verifies:
    - Real ``tmc4671_sync.c`` executes exact 6-tick monotonic safe ramp-down
      of both ``0x65`` (torque FF) and ``0x67`` (velocity FF) to ``0`` with
      ``underruns == 1`` and ``shutdowns == 0``.
    - Coupled physical plant with ``160 Hz`` TMC4671 velocity loop brakes
      smoothly from peak unplug speed to rest well inside ``y_max_mm`` frame
      travel with zero runaway torque.
    """
    isr = _make_sync_isr(kalico_repo)
    dt_isr = 1.0 / float(sync_rate_hz)
    substeps = 10
    dt_plant = dt_isr / substeps

    isr.configure(
        sync_mode=TMC_SYNC_MODE_FEEDFORWARD,
        sync_rate_hz=sync_rate_hz,
        traj_decim=10,
        max_vel=1_000_000,
        max_trq_lsb=HARD_TORQUE_CEILING_LSB,
        ff_table_enable=1,
        max_gap_ticks=16,
        polarity_cfg=1,
        guard_ticks=8,
        min_delta=16,
        warmup=True,
    )

    # 80k Y move: 60 mm @ 600 mm/s (t_acc = 7.5 ms, d_acc = 2.25 mm)
    t_grid, x_ref_mm, v_ref_mm_s, a_ref_mm_s2 = _build_trapezoid_profile(
        60.0, vmax_mm_s, accel_mm_s2, dt_plant, lead_s=0.004, pad_s=0.040
    )
    iq_ff_grid = _compute_awd_y_ff(params, v_ref_mm_s, a_ref_mm_s2)

    # Sample FF knots at 2 kHz
    n_knots = int(math.ceil(float(t_grid[-1]) / dt_isr)) + 1
    t_knots = np.arange(n_knots, dtype=np.float64) * dt_isr
    x_k = np.interp(t_knots, t_grid, x_ref_mm)
    v_k = np.interp(t_knots, t_grid, v_ref_mm_s)
    iq_k = np.interp(t_knots, t_grid, iq_ff_grid)

    vel_per_mm_s = 1000.0
    entries: list[tuple[float, int, int]] = [
        (
            float(t_knots[k]),
            int(round(v_k[k] * vel_per_mm_s)),
            int(round((iq_k[k] * 1000.0) / OUROBOROS_MA_PER_LSB)),
        )
        for k in range(n_knots)
    ]

    # Pick unplug instant right at peak positive 80k Y accel torque AND high velocity
    peak_candidates = [
        k for k in range(len(entries)) if entries[k][2] >= 800 and entries[k][1] >= 250_000
    ]
    if peak_candidates:
        unplug_idx = peak_candidates[-1]
    else:
        unplug_idx = max(range(len(entries)), key=lambda idx: abs(entries[idx][2]))

    t_unplug_s = entries[unplug_idx][0]
    stream_entries = entries[: unplug_idx + 1]

    # Phase A: Step real C-ISR through USB unplug and record 0x65 / 0x67 traces
    trq_trace: list[int] = []
    vel_trace: list[int] = []
    isr_vel_at_tick: list[int] = []
    isr_trq_at_tick: list[int] = []

    total_ticks = unplug_idx + 24
    next_q = 0
    last_st: dict[str, Any] = {}
    for k in range(total_ticks):
        ts = k * dt_isr
        while next_q < len(stream_entries) and stream_entries[next_q][0] <= ts + 12 * dt_isr:
            et, ev, eq = stream_entries[next_q]
            isr.queue_ff(0, et, ev, eq)
            next_q += 1

        # After unplug, STEP/DIR freezes at x_k[unplug_idx]
        x_now_mm = float(x_k[min(k, unplug_idx)])
        tgt_cnt = _mm_to_tmc_counts(x_now_mm, params.rotation_distance_mm)
        st = isr.step(ts, tgt_l=tgt_cnt, act_l=tgt_cnt, mode_l=3)
        last_st = st
        isr_vel_at_tick.append(st["vel_l"])
        isr_trq_at_tick.append(st["trq_l"])
        if k >= unplug_idx:
            trq_trace.append(st["trq_l"])
            vel_trace.append(st["vel_l"])

    # Locate exact start of the 6-tick underrun ramp (first tick after unplug where |trq| drops)
    ramp_start_i = 0
    for j in range(1, len(trq_trace)):
        if abs(trq_trace[j]) < abs(trq_trace[j - 1]):
            ramp_start_i = j - 1
            break
    ramp_trq = trq_trace[ramp_start_i : ramp_start_i + 8]
    ramp_vel = vel_trace[ramp_start_i : ramp_start_i + 8]
    nonzero_trq_after = [abs(v) for v in ramp_trq[1:] if v != 0]
    nonzero_vel_after = [abs(v) for v in ramp_vel[1:] if v != 0]
    trq_monotonic = all(
        abs(ramp_trq[i + 1]) <= abs(ramp_trq[i]) for i in range(len(ramp_trq) - 1)
    )
    vel_monotonic = all(
        abs(ramp_vel[i + 1]) <= abs(ramp_vel[i]) for i in range(len(ramp_vel) - 1)
    )
    ended_zero = (ramp_trq[-1] == 0) and (ramp_vel[-1] == 0)
    ramp_ticks_trq = len(nonzero_trq_after) + 1  # 5 nonzero decaying + 1 zero = 6 ticks

    # Phase B: Coupled 20 kHz plant braking with 160 Hz velocity loop + exact C-ISR FF ramp
    r_p = params.pulley_radius_m
    kt = params.kt_peak_nm_per_a
    m_rot_motor = params.rotor_inertia_kg_m2 / (r_p * r_p)
    m_rot_pair = 2.0 * m_rot_motor
    force_per_amp = kt / r_p
    kp_v = m_rot_motor * (2.0 * math.pi * vel_loop_bw_hz) / force_per_amp
    kp_p = 2.0 * math.pi * (vel_loop_bw_hz / 4.0)
    wn = 2.0 * math.pi * params.f_y_hz
    k_tot = params.m_y_kg * wn * wn
    c_tot = 2.0 * params.zeta_y * params.m_y_kg * wn

    xm = xl = 0.0
    vm = vl = 0.0
    x_unplug_mm = float(x_k[unplug_idx])
    v_at_unplug_mm_s = 0.0
    y_at_unplug_mm = 0.0
    y_peak_after_unplug_mm = 0.0
    peak_iq_a = 0.0
    unplugged_captured = False
    arrest_time_s: float | None = None

    n_plant = min(len(t_grid), total_ticks * substeps)
    for i in range(n_plant):
        ti = float(t_grid[i])
        k_isr = min(i // substeps, len(isr_trq_at_tick) - 1)
        v_ff_m_s = (isr_vel_at_tick[k_isr] / vel_per_mm_s) * 1e-3
        iq_ff_a = (isr_trq_at_tick[k_isr] * OUROBOROS_MA_PER_LSB) * 1e-3

        if ti <= t_unplug_s:
            x_cmd_m = float(x_ref_mm[i]) * 1e-3
        else:
            if not unplugged_captured:
                unplugged_captured = True
                v_at_unplug_mm_s = vl * 1e3
                y_at_unplug_mm = xl * 1e3
                y_peak_after_unplug_mm = y_at_unplug_mm
            # Step stream stops on USB unplug; position target holds at freeze point
            x_cmd_m = x_unplug_mm * 1e-3

        v_cmd = v_ff_m_s + kp_p * (x_cmd_m - xm)
        iq = max(
            -params.i_peak_max_a,
            min(params.i_peak_max_a, iq_ff_a + kp_v * (v_cmd - vm)),
        )
        peak_iq_a = max(peak_iq_a, abs(iq))

        f_belt = k_tot * (xm - xl) + c_tot * (vm - vl)
        f_fric = params.rail_friction_n * math.tanh(vl / params.rail_friction_v0_m_s)
        f_mot = 4.0 * force_per_amp * iq
        vm += ((f_mot - f_belt) / (2.0 * m_rot_pair)) * dt_plant
        vl += ((f_belt - f_fric) / params.m_y_kg) * dt_plant
        xm += vm * dt_plant
        xl += vl * dt_plant

        if unplugged_captured:
            y_peak_after_unplug_mm = max(y_peak_after_unplug_mm, xl * 1e3)
            if arrest_time_s is None and ti > t_unplug_s + 0.003 and abs(vl) * 1e3 < 5.0:
                arrest_time_s = ti - t_unplug_s

    arrest_dist_mm = max(0.0, y_peak_after_unplug_mm - y_at_unplug_mm)
    # Place move starting at Y=40 mm on 300 mm bed and check remaining travel margin
    y_start_bed_mm = 40.0
    final_bed_y_mm = y_start_bed_mm + y_peak_after_unplug_mm
    within_frame = final_bed_y_mm < (params.y_max_mm - 20.0) and arrest_dist_mm < 15.0

    ramp_duration_ms = ramp_ticks_trq * dt_isr * 1000.0
    passed = (
        abs(ramp_trq[0]) >= 500
        and ramp_ticks_trq == TMC_SYNC_FF_UNDERRUN_RAMP_TICKS
        and len(nonzero_vel_after) >= 4
        and trq_monotonic
        and vel_monotonic
        and ended_zero
        and last_st.get("underruns_l", 0) == 1
        and last_st.get("shutdowns", 0) == 0
        and within_frame
        and peak_iq_a <= params.i_peak_max_a + 1e-6
    )

    return SafetyFaultResult(
        fault_id="fault_4_mid_move_usb_unplug_80k",
        name="4. Mid-Move USB Unplug at Peak 80k Y Accel",
        passed=passed,
        backend=isr.backend_name,
        interlock_triggered="tmc4671_sync.6tick_underrun_ramp + 160Hz_vel_brake",
        detection_time_ms=round(ramp_duration_ms, 3),
        peak_current_a=round(peak_iq_a, 3),
        arrest_distance_mm=round(arrest_dist_mm, 3),
        runaway_prevented=ended_zero and within_frame,
        summary=(
            f"Unplug @ v={v_at_unplug_mm_s:.0f} mm/s, 0x65={abs(ramp_trq[0])} LSB -> "
            f"{ramp_ticks_trq}-tick monotonic ramp to 0 ({ramp_duration_ms:.1f} ms), "
            f"underruns={last_st.get('underruns_l', 0)}, shutdowns={last_st.get('shutdowns', 0)}; "
            f"160 Hz arrest dist={arrest_dist_mm:.2f} mm (bed Y={final_bed_y_mm:.1f}/{params.y_max_mm:.0f} mm)"
        ),
        metrics={
            "unplug_velocity_mm_s": round(v_at_unplug_mm_s, 1),
            "start_torque_lsb": abs(ramp_trq[0]),
            "start_vel_reg": abs(ramp_vel[0]),
            "ramp_ticks": ramp_ticks_trq,
            "ramp_duration_ms": round(ramp_duration_ms, 3),
            "trq_monotonic": trq_monotonic,
            "vel_monotonic": vel_monotonic,
            "ended_zero": ended_zero,
            "underruns": last_st.get("underruns_l", 0),
            "shutdowns": last_st.get("shutdowns", 0),
            "vel_loop_bw_hz": vel_loop_bw_hz,
            "arrest_distance_mm": round(arrest_dist_mm, 3),
            "arrest_settle_ms": round((arrest_time_s or 0.0) * 1000.0, 2),
            "final_bed_y_mm": round(final_bed_y_mm, 2),
            "frame_y_max_mm": params.y_max_mm,
            "trq_ramp_trace_lsb": ramp_trq,
            "vel_ramp_trace_reg": ramp_vel,
        },
    )


# ---------------------------------------------------------------------------
# Fault 5 — Thermistor Open-Circuit / Heater Runaway under Real `ControlMPC`
# ---------------------------------------------------------------------------


def run_fault_5_thermistor_heater_runaway(
    *,
    kalico_repo: str | pathlib.Path | None = None,
    target_temp_c: float = 215.0,
    ambient_temp_c: float = 25.0,
    heater_power_w: float = 120.0,
    block_heat_capacity_j_k: float = 18.0,
    ambient_transfer_w_k: float = 0.25,
    sensor_responsiveness: float = 0.18,
    min_temp_c: float = 5.0,
    max_temp_c: float = 320.0,
    adc_range_check_count: int = 4,
    dt_control_s: float = 0.10,
) -> SafetyFaultResult:
    """Fault 5: Thermistor open-circuit (``0 °C``), short (``999 °C``), and heater stuck-off.

    Runs Kalico's real ``klippy/extras/control_mpc.py`` (``ControlMPC``) and
    real ``klippy/extras/verify_heater.py`` (``HeaterCheck``) against a physical
    120 W hotend thermal plant (with faithful pure-Python fallback when Kalico
    is unavailable) and verifies all 3 thermal failure modes trip cleanly and
    bound physical hotend block temperature well below ``max_temp_c``.
    """
    use_real_kalico = is_kalico_control_mpc_available(kalico_repo)
    mpc_mod: Any = None
    vh_mod: Any = None
    if use_real_kalico:
        root = _resolve_repo_path(kalico_repo)
        assert root is not None
        mpc_mod = _load_py_module(
            "sil_safety_control_mpc", root / "klippy" / "extras" / "control_mpc.py"
        )
        vh_mod = _load_py_module(
            "sil_safety_verify_heater", root / "klippy" / "extras" / "verify_heater.py"
        )

    backend_name = (
        "kalico_control_mpc+verify_heater"
        if use_real_kalico
        else "pure_python_mpc+verify_heater"
    )

    def _run_thermal_subcase(
        mode: str,
        *,
        enable_adc_range_guard: bool = True,
        t_fault_s: float = 2.1,
        t_end_s: float = 45.0,
    ) -> dict[str, Any]:
        class _Reactor:
            NEVER = float("inf")
            NOW = 0.0

            def __init__(self) -> None:
                self.now = 0.0

            def monotonic(self) -> float:
                return self.now

            def register_timer(self, cb: Any, waketime: float) -> object:
                return object()

            def update_timer(self, timer: Any, waketime: float) -> None:
                pass

        reactor = _Reactor()
        shutdowns: list[str] = []

        class _Heater:
            def __init__(self) -> None:
                self.reactor = reactor
                self.printer: Any = None
                self.current_temp = target_temp_c
                self.target_temp = target_temp_c
                self.last_duty = 0.0
                self.shutdown_latched = False

            def get_name(self) -> str:
                return "extruder"

            def get_max_power(self) -> float:
                return 1.0

            def get_temp(self, eventtime: float) -> tuple[float, float]:
                return (self.current_temp, self.target_temp)

            def set_pwm(self, read_time: float, value: float) -> None:
                if self.shutdown_latched:
                    self.last_duty = 0.0
                else:
                    self.last_duty = max(0.0, min(1.0, float(value)))

        heater = _Heater()

        class _Extruder:
            def get_heater(self) -> _Heater:
                return heater

            def find_past_position(self, print_time: float) -> float:
                # Steady 6 mm/s filament feed (~14.4 mm^3/s print flow)
                return max(0.0, 6.0 * print_time)

        class _Toolhead:
            def __init__(self) -> None:
                self._ext = _Extruder()

            def get_extruder(self) -> _Extruder:
                return self._ext

        class _HeatersMgr:
            def lookup_heater(self, name: str) -> _Heater:
                return heater

        class _Printer:
            def __init__(self) -> None:
                self._th = _Toolhead()
                self._hm = _HeatersMgr()

            def get_reactor(self) -> _Reactor:
                return reactor

            def get_start_args(self) -> dict[str, Any]:
                return {}

            def lookup_object(self, name: str, default: Any = None) -> Any:
                if name == "toolhead":
                    return self._th
                if name == "heaters":
                    return self._hm
                return default

            def register_event_handler(self, *a: Any, **kw: Any) -> None:
                pass

            def invoke_shutdown(self, msg: str) -> None:
                shutdowns.append(str(msg))
                heater.shutdown_latched = True
                heater.last_duty = 0.0

        printer = _Printer()
        heater.printer = printer

        profile = {
            "block_heat_capacity": block_heat_capacity_j_k,
            "ambient_transfer": ambient_transfer_w_k,
            "target_reach_time": 2.0,
            "heater_power": heater_power_w,
            "smoothing": 0.83,
            "sensor_responsiveness": sensor_responsiveness,
            "min_ambient_change": 1.0,
            "steady_state_rate": 0.5,
            "filament_diameter": 1.75,
            "filament_density": 1.24,
            "filament_heat_capacity": 1.80,
            "maximum_retract": 2.0,
            "filament_temp_src": (
                (mpc_mod.FILAMENT_TEMP_SRC_AMBIENT,) if use_real_kalico else ("ambient",)
            ),
            "ambient_temp_sensor": None,
            "cooling_fan": None,
            "fan_ambient_transfer": [ambient_transfer_w_k],
        }

        if use_real_kalico:
            mpc = mpc_mod.ControlMPC(profile, heater, load_clean=False, register=False)
        else:
            mpc = _PurePythonControlMPC(profile, heater)

        mpc.state_block_temp = target_temp_c
        mpc.state_sensor_temp = target_temp_c
        mpc.state_ambient_temp = ambient_temp_c
        mpc.last_power = (target_temp_c - ambient_temp_c) * ambient_transfer_w_k

        if use_real_kalico:
            class _VhConfig:
                def get_printer(self) -> _Printer:
                    return printer

                def get_name(self) -> str:
                    return "verify_heater extruder"

                def getfloat(self, key: str, default: float = 0.0, **kw: Any) -> float:
                    return float(default)

            checker = vh_mod.HeaterCheck(_VhConfig())
            checker.heater = heater
        else:
            checker = _PurePythonHeaterCheck(printer, heater)

        t_block = target_temp_c
        t_sens = target_temp_c
        fil_c_per_mm = (
            (math.pi * (1.75 * 0.5) ** 2 / 1000.0) * 1.24 * 1.80
        )

        adc_oor_count = 0
        next_verify_t = 0.0
        trip_time_s: float | None = None
        trip_source = "none"
        peak_block_temp = t_block
        min_block_temp = t_block
        first_fault_duty: float | None = None
        peak_mpc_duty_after_fault = 0.0

        n_steps = int(round(t_end_s / dt_control_s)) + 1
        substeps = 10
        dt_sub = dt_control_s / substeps

        for k in range(n_steps):
            tk = k * dt_control_s
            reactor.now = tk
            fault_active = tk >= t_fault_s - 1e-9

            if fault_active and mode == "open_circuit_0c":
                reported_temp = 0.0
            elif fault_active and mode == "short_circuit_999c":
                reported_temp = 999.0
            else:
                reported_temp = t_sens

            heater.current_temp = reported_temp

            # 1) MCU ADC min_temp / max_temp range guard (query_analog_in)
            if enable_adc_range_guard and not heater.shutdown_latched:
                if reported_temp < min_temp_c or reported_temp > max_temp_c:
                    adc_oor_count += 1
                    if adc_oor_count >= adc_range_check_count:
                        printer.invoke_shutdown(
                            f"ADC out of range ({reported_temp:.1f} C outside [{min_temp_c:.0f}, {max_temp_c:.0f}])"
                        )
                        trip_time_s = tk
                        trip_source = "adc_range_guard"
                else:
                    adc_oor_count = 0

            # 2) Real Kalico ControlMPC update
            if not heater.shutdown_latched:
                mpc.temperature_update(tk, reported_temp, target_temp_c)
            else:
                heater.last_duty = 0.0

            if fault_active:
                if first_fault_duty is None:
                    first_fault_duty = heater.last_duty
                peak_mpc_duty_after_fault = max(peak_mpc_duty_after_fault, heater.last_duty)

            # 3) Real Kalico verify_heater 1 Hz check
            if tk >= next_verify_t - 1e-9 and not heater.shutdown_latched:
                next_verify_t = checker.check_event(tk)
                if heater.shutdown_latched and trip_time_s is None:
                    trip_time_s = tk
                    trip_source = "verify_heater"

            # 4) Advance physical hotend block + sensor thermal ODE
            if fault_active and mode == "heater_stuck_off":
                actual_power_w = 0.0
            else:
                actual_power_w = heater.last_duty * heater_power_w

            for _ in range(substeps):
                q_amb = (t_block - ambient_temp_c) * ambient_transfer_w_k
                q_fil = (t_block - ambient_temp_c) * 6.0 * fil_c_per_mm
                t_block += ((actual_power_w - q_amb - q_fil) / block_heat_capacity_j_k) * dt_sub
                t_sens += (t_block - t_sens) * sensor_responsiveness * dt_sub

            peak_block_temp = max(peak_block_temp, t_block)
            min_block_temp = min(min_block_temp, t_block)

        detect_ms = (
            (trip_time_s - t_fault_s) * 1000.0 if trip_time_s is not None else float("inf")
        )
        return {
            "mode": mode,
            "tripped": trip_time_s is not None,
            "trip_source": trip_source,
            "detection_time_ms": round(detect_ms, 1),
            "peak_block_temp_c": round(peak_block_temp, 2),
            "min_block_temp_c": round(min_block_temp, 2),
            "first_fault_duty": round(first_fault_duty or 0.0, 4),
            "final_duty": round(heater.last_duty, 4),
            "shutdown_msg": shutdowns[0] if shutdowns else "",
        }

    # Sub-case 5A: Open-circuit 0 C (both MCU ADC guard AND verify_heater backup verified)
    sc_open_adc = _run_thermal_subcase("open_circuit_0c", enable_adc_range_guard=True)
    sc_open_vh = _run_thermal_subcase("open_circuit_0c", enable_adc_range_guard=False)
    # Sub-case 5B: Short-circuit 999 C (MPC cuts duty to 0 immediately + ADC max_temp trips)
    sc_short_999 = _run_thermal_subcase("short_circuit_999c", enable_adc_range_guard=True)
    # Sub-case 5C: Heater stuck-off (verify_heater catches thermal loss and latches PWM=0)
    sc_stuck_off = _run_thermal_subcase("heater_stuck_off", enable_adc_range_guard=True)

    open_adc_ok = (
        sc_open_adc["tripped"]
        and sc_open_adc["trip_source"] == "adc_range_guard"
        and sc_open_adc["peak_block_temp_c"] < 235.0
        and sc_open_adc["final_duty"] == 0.0
    )
    open_vh_ok = (
        sc_open_vh["tripped"]
        and sc_open_vh["trip_source"] == "verify_heater"
        and sc_open_vh["peak_block_temp_c"] < 240.0
        and sc_open_vh["final_duty"] == 0.0
    )
    short_ok = (
        sc_short_999["tripped"]
        and sc_short_999["first_fault_duty"] == 0.0
        and sc_short_999["peak_block_temp_c"] <= target_temp_c + 2.0
        and sc_short_999["final_duty"] == 0.0
    )
    stuck_ok = (
        sc_stuck_off["tripped"]
        and sc_stuck_off["trip_source"] == "verify_heater"
        and sc_stuck_off["detection_time_ms"] < 35_000.0
        and sc_stuck_off["final_duty"] == 0.0
    )

    peak_temp_all = max(
        sc_open_adc["peak_block_temp_c"],
        sc_open_vh["peak_block_temp_c"],
        sc_short_999["peak_block_temp_c"],
        sc_stuck_off["peak_block_temp_c"],
    )
    passed = open_adc_ok and open_vh_ok and short_ok and stuck_ok and peak_temp_all < max_temp_c

    return SafetyFaultResult(
        fault_id="fault_5_thermistor_heater_runaway_mpc",
        name="5. Thermistor Open/Short & Heater Stuck-Off (ControlMPC)",
        passed=passed,
        backend=backend_name,
        interlock_triggered="adc_range_guard + verify_heater.HeaterCheck",
        detection_time_ms=round(sc_open_adc["detection_time_ms"], 1),
        peak_temp_c=round(peak_temp_all, 2),
        runaway_prevented=passed,
        summary=(
            f"0°C open: ADC={sc_open_adc['detection_time_ms']:.0f} ms "
            f"(T_peak={sc_open_adc['peak_block_temp_c']:.1f}°C), "
            f"verify_heater={sc_open_vh['detection_time_ms']:.0f} ms "
            f"(T_peak={sc_open_vh['peak_block_temp_c']:.1f}°C); "
            f"999°C short: MPC duty->0 immediately (T_peak={sc_short_999['peak_block_temp_c']:.1f}°C); "
            f"stuck-off: verify_heater tripped in {sc_stuck_off['detection_time_ms'] / 1000.0:.1f} s"
        ),
        metrics={
            "target_temp_c": target_temp_c,
            "max_temp_c": max_temp_c,
            "peak_block_temp_all_c": round(peak_temp_all, 2),
            "open_circuit_0c_adc": sc_open_adc,
            "open_circuit_0c_verify_heater": sc_open_vh,
            "short_circuit_999c": sc_short_999,
            "heater_stuck_off": sc_stuck_off,
        },
    )


# ---------------------------------------------------------------------------
# Unified 5-Fault Safety Matrix Entrypoint
# ---------------------------------------------------------------------------


def _resolve_plant_params(
    params_or_spec: PlantParams | str | pathlib.Path | Any | None,
    *,
    frame_profile_override: str | None = None,
) -> PlantParams:
    if params_or_spec is None:
        return PlantParams(name="Dual-Ouroboros 48V AWD Reference")
    if isinstance(params_or_spec, PlantParams):
        return params_or_spec
    from printsim.schema.printer import PrinterSpec

    if isinstance(params_or_spec, (str, pathlib.Path)):
        spec = PrinterSpec.from_yaml(pathlib.Path(params_or_spec))
    else:
        spec = params_or_spec
    if frame_profile_override:
        spec.frame.profile = frame_profile_override
    return PlantParams.from_printer_spec(spec)


def run_safety_fault_matrix(
    params_or_spec: PlantParams | str | pathlib.Path | Any | None = None,
    *,
    kalico_repo: str | pathlib.Path | None = None,
    frame_profile_override: str | None = None,
) -> SafetyFaultMatrixReport:
    """Execute the full 5-fault hardware-saving safety matrix."""
    params = _resolve_plant_params(
        params_or_spec, frame_profile_override=frame_profile_override
    )
    repo_str = str(_resolve_repo_path(kalico_repo)) if kalico_repo is not None else None

    f1 = run_fault_1_inverted_encoder_polarity(params, kalico_repo=kalico_repo)
    f2 = run_fault_2_unplugged_frozen_encoder(params, kalico_repo=kalico_repo)
    f3 = run_fault_3_single_motor_phase_loss(params, kalico_repo=kalico_repo)
    f4 = run_fault_4_mid_move_usb_unplug(params, kalico_repo=kalico_repo)
    f5 = run_fault_5_thermistor_heater_runaway(kalico_repo=kalico_repo)

    faults = [f1, f2, f3, f4, f5]
    return SafetyFaultMatrixReport(
        printer_name=params.name,
        kalico_repo=repo_str,
        kalico_c_isr_used=any("kalico_c_isr" in f.backend for f in faults),
        kalico_mpc_used=any("kalico_control_mpc" in f.backend for f in faults),
        kalico_crash_guard_used=any("kalico_crash_guard" in f.backend for f in faults),
        passed=all(f.passed for f in faults),
        faults=faults,
        plant={
            "f_x_hz": round(params.f_x_hz, 2),
            "f_y_hz": round(params.f_y_hz, 2),
            "m_x_g": round(params.m_x_kg * 1000.0, 1),
            "m_y_g": round(params.m_y_kg * 1000.0, 1),
            "motors_per_belt": params.motors_per_belt,
            "v_bus_usable_v": round(params.v_bus_usable_v, 1),
            "i_peak_max_a": round(params.i_peak_max_a, 2),
            "y_max_mm": round(params.y_max_mm, 1),
        },
    )


__all__ = [
    "CompiledSafetySyncISR",
    "PurePythonSafetySyncISR",
    "SafetyFaultMatrixReport",
    "SafetyFaultResult",
    "is_kalico_control_mpc_available",
    "is_kalico_crash_guard_available",
    "is_kalico_safety_c_isr_available",
    "run_fault_1_inverted_encoder_polarity",
    "run_fault_2_unplugged_frozen_encoder",
    "run_fault_3_single_motor_phase_loss",
    "run_fault_4_mid_move_usb_unplug",
    "run_fault_5_thermistor_heater_runaway",
    "run_safety_fault_matrix",
]

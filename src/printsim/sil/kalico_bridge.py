"""Bridge to real Kalico Python extras and compiled C firmware (`src/tmc4671_sync.c`).

Loads actual Kalico modules directly from a local Kalico checkout without
mutating `sys.path`, and compiles the real `src/tmc4671_sync.c` ISR with host
SPI/clock stubs into a cached shared library (`.cache/sil/`) for tick-accurate
Firmware-in-the-Loop (FIL) execution.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import importlib.util
import os
import pathlib
import subprocess
import tempfile
from typing import Any


def resolve_kalico_repo(kalico_repo: str | pathlib.Path | None = None) -> pathlib.Path:
    """Resolve the local Kalico/Klipper checkout path.

    Resolution order when ``kalico_repo`` is omitted or blank:
    1. ``KALICO_REPO`` (or ``PRINTSIM_KALICO_REPO``) environment variable
    2. Sibling ``../kalico`` checkout next to the PrintSim repository root
    """
    if kalico_repo is not None and str(kalico_repo).strip():
        return pathlib.Path(kalico_repo).expanduser().resolve()
    for env_key in ("KALICO_REPO", "PRINTSIM_KALICO_REPO"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            return pathlib.Path(env_val).expanduser().resolve()
    printsim_root = pathlib.Path(__file__).resolve().parents[3]
    return (printsim_root.parent / "kalico").resolve()


def _load_py_module(module_name: str, path: pathlib.Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Kalico module not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclasses.dataclass
class KalicoBundle:
    """Loaded production Kalico host modules + path to C firmware sources."""

    repo_root: pathlib.Path
    shaper_defs: Any
    tmc4671_ff_table: Any
    feature_accel: Any
    cpap_lookahead: Any
    tmc4671_iq_logger: Any
    tmc4671_crash_guard: Any
    tmc4671_rls_drift: Any
    tmc4671_sync_c: pathlib.Path


def load_kalico_bundle(kalico_repo: str | pathlib.Path) -> KalicoBundle:
    """Load real Kalico production host modules from `kalico_repo`."""
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    extras = root / "klippy" / "extras"
    sync_c = root / "src" / "tmc4671_sync.c"
    if not extras.is_dir():
        raise FileNotFoundError(f"Kalico klippy/extras directory not found at {extras}")
    return KalicoBundle(
        repo_root=root,
        shaper_defs=_load_py_module("sil_kalico_shaper_defs", extras / "shaper_defs.py"),
        tmc4671_ff_table=_load_py_module(
            "sil_kalico_tmc4671_ff_table", extras / "tmc4671_ff_table.py"
        ),
        feature_accel=_load_py_module("sil_kalico_feature_accel", extras / "feature_accel.py"),
        cpap_lookahead=_load_py_module("sil_kalico_cpap_lookahead", extras / "cpap_lookahead.py"),
        tmc4671_iq_logger=_load_py_module(
            "sil_kalico_tmc4671_iq_logger", extras / "tmc4671_iq_logger.py"
        ),
        tmc4671_crash_guard=_load_py_module(
            "sil_kalico_tmc4671_crash_guard", extras / "tmc4671_crash_guard.py"
        ),
        tmc4671_rls_drift=_load_py_module(
            "sil_kalico_tmc4671_rls_drift", extras / "tmc4671_rls_drift.py"
        ),
        tmc4671_sync_c=sync_c,
    )


_ISR_HARNESS_C = r"""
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
    if (oid_slots[oid]) free(oid_slots[oid]);
    oid_slots[oid] = calloc(1, sz);
    return oid_slots[oid];
}
void *oid_lookup(uint8_t oid, void *t) { (void)t; return oid_slots[oid]; }
struct spidev_s *spidev_oid_lookup(uint8_t oid) { return oid == 1 ? &spi_l : &spi_f; }

static uint32_t reg_l_pos = 0, reg_f_pos = 0;
static uint32_t reg_l_mode = 3, reg_f_mode = 3;
static int32_t reg_l_lag = 0, reg_f_lag = 0;
static int32_t wr_vel_l = 0, wr_vel_f = 0;
static int16_t wr_trq_l = 0, wr_trq_f = 0;
static int ff_writes = 0;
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
        ff_writes++;
    } else if (reg == 0x65) {
        int16_t tq = (int16_t)(v >> 16);
        if (foll) wr_trq_f = tq; else wr_trq_l = tq;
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

/* Exported SIL control API */
void sil_reset(uint32_t sync_rate_hz, int32_t max_vel, uint16_t max_trq_lsb) {
    memset(oid_slots, 0, sizeof(oid_slots));
    sim_clock = 0;
    reg_l_pos = 0; reg_f_pos = 0;
    reg_l_mode = 3; reg_f_mode = 3;
    reg_l_lag = 0; reg_f_lag = 0;
    wr_vel_l = 0; wr_vel_f = 0;
    wr_trq_l = 0; wr_trq_f = 0;
    ff_writes = 0;
    shutdown_calls = 0;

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
int32_t sil_get_ff_writes(void) { return ff_writes; }
int32_t sil_get_shutdowns(void) { return shutdown_calls; }
uint32_t sil_get_underruns(uint8_t motor) {
    if (!sync_global || motor >= 2) return 0;
    return sync_global->ft[motor].underruns;
}
"""


class CompiledSyncISR:
    """Host-compiled wrapper around Kalico's real `src/tmc4671_sync.c` C-ISR."""

    CLOCK_HZ = 480_000_000

    def __init__(self, sync_c_path: pathlib.Path, cache_dir: pathlib.Path | None = None):
        if not sync_c_path.is_file():
            raise FileNotFoundError(f"tmc4671_sync.c not found at {sync_c_path}")
        src_bytes = sync_c_path.read_bytes()
        digest = hashlib.sha256(src_bytes + _ISR_HARNESS_C.encode("utf-8")).hexdigest()[:16]
        if cache_dir is None:
            cache_dir = pathlib.Path(__file__).resolve().parents[3] / ".cache" / "sil"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"tmc4671_sync_isr_{digest}.so"

        if not so_path.is_file():
            with tempfile.TemporaryDirectory() as td:
                tmp = pathlib.Path(td)
                (tmp / "tmc4671_sync.c").write_bytes(src_bytes)
                # Stub headers expected by #include lines in src/tmc4671_sync.c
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
                    (tmp / hdr).write_text("/* provided by SIL harness */\n")
                harness = tmp / "harness.c"
                harness.write_text(_ISR_HARNESS_C)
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
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Failed to compile real tmc4671_sync.c ISR:\n{proc.stderr}"
                    )

        lib = ctypes.CDLL(str(so_path))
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
        lib.sil_get_vel_l.restype = ctypes.c_int32
        lib.sil_get_vel_f.restype = ctypes.c_int32
        lib.sil_get_trq_l.restype = ctypes.c_int32
        lib.sil_get_trq_f.restype = ctypes.c_int32
        lib.sil_get_ff_writes.restype = ctypes.c_int32
        lib.sil_get_shutdowns.restype = ctypes.c_int32
        lib.sil_get_underruns.argtypes = [ctypes.c_uint8]
        lib.sil_get_underruns.restype = ctypes.c_uint32
        self._lib = lib
        self.so_path = so_path

    def reset(
        self,
        sync_rate_hz: int = 2000,
        max_vel: int = 2_000_000,
        max_trq_lsb: int = 2750,
    ) -> None:
        self._lib.sil_reset(sync_rate_hz, max_vel, max_trq_lsb)

    def queue_ff(self, motor: int, t_sec: float, vel_reg: int, torque_lsb: int) -> None:
        clk = int(round(t_sec * self.CLOCK_HZ)) & 0xFFFFFFFF
        self._lib.sil_queue_ff(motor, clk, int(vel_reg), int(torque_lsb))

    def step(
        self,
        t_sec: float,
        pos_l: int = 0,
        pos_f: int = 0,
        mode_l: int = 3,
        mode_f: int = 3,
    ) -> dict[str, int]:
        clk = int(round(t_sec * self.CLOCK_HZ)) & 0xFFFFFFFF
        self._lib.sil_step(clk, pos_l & 0xFFFFFFFF, pos_f & 0xFFFFFFFF, mode_l, mode_f)
        return {
            "vel_l": int(self._lib.sil_get_vel_l()),
            "vel_f": int(self._lib.sil_get_vel_f()),
            "trq_l": int(self._lib.sil_get_trq_l()),
            "trq_f": int(self._lib.sil_get_trq_f()),
            "ff_writes": int(self._lib.sil_get_ff_writes()),
            "shutdowns": int(self._lib.sil_get_shutdowns()),
            "underruns_l": int(self._lib.sil_get_underruns(0)),
            "underruns_f": int(self._lib.sil_get_underruns(1)),
        }

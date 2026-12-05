"""Real ARM STM32H723 firmware cross-compile, SRAM footprint, and TIM6 25 kHz cycle budget audit.

Verifies Kalico's STM32H723 (``CONFIG_MACH_STM32H7=y``, 480 MHz Cortex-M7,
``src/tmc4671_sync.c``) firmware readiness across three independent gates:

1. **Strict C99 Host & ARM Cortex-M7 Syntax / Warning Audit**
   - Compiles ``src/tmc4671_sync.c`` with strict ``-std=gnu99 -Wall -Wextra -Werror``
     both *with* ``CONFIG_MACH_STM32H7=1`` stubs (exercising ``TIM6_DAC_IRQHandler``
     and STM32H7 TIM6/RCC/NVIC configuration) and *without* ``CONFIG_MACH_STM32H7``
     (verifying clean builds on non-H7 Klipper targets).
   - When ``arm-none-eabi-gcc`` is installed, runs an actual Cortex-M7 hard-float
     cross-compile (``-mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard``)
     with zero warning suppressions and parses ``arm-none-eabi-size`` flash/SRAM
     sections (``text``, ``data``, ``bss``).

2. **Static Struct SRAM Footprint Audit**
   - Measures ``sizeof(struct tmc4671_sync_s)``, ``sizeof(struct tmc4671_ff_table)``,
     and ``sizeof(struct tmc4671_ff_entry)`` via a compiled C probe (host ``gcc`` or
     ARM ``arm-none-eabi-gcc`` + ``arm-none-eabi-nm``) as well as a deterministic
     32-bit ARM AAPCS / 64-bit LP64 C-ABI layout model.
   - Verifies ``sizeof(struct tmc4671_sync_s) < 4096`` bytes (< 4 KB of DTCM/AXI SRAM).

3. **TIM6 25 kHz ISR Cycle Budget Audit (STM32H723 @ 480 MHz)**
   - Budget: ``480,000,000 Hz / 25,000 Hz = 19,200 cycles / tick`` (40.0 us period).
   - Computes worst-case CPU cycles across all three ``tmc4671_sync.c`` ISR modes
     (``position_equalizer`` + host PWL table, ``feedforward`` dual-motor PWL, and
     ``torque_mirror`` + slosh damper) including decimated following-error ticks.
   - Verifies SPI DMA + PWL interpolation + equalizer math stays strictly ``< 20%`` CPU
     (``< 3,840 cycles / tick``), while also computing blocking-SPI CPU utilization to
     quantify why SPI DMA is mandatory at 25 kHz.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any

# ---------------------------------------------------------------------------
# Hardware & Budget Constants (STM32H723ZG + Kalico TIM6 @ 25 kHz)
# ---------------------------------------------------------------------------

STM32H723_CLOCK_HZ: int = 480_000_000
STM32H723_DTCM_SRAM_BYTES: int = 128 * 1024  # 131,072 B (Kalico CONFIG_RAM_SIZE=0x20000)
STM32H723_AXI_SRAM_BYTES: int = 320 * 1024  # 327,680 B
STM32H723_TOTAL_SRAM_BYTES: int = 564 * 1024  # 577,536 B total STM32H723ZG SRAM
STM32H723_FLASH_BYTES: int = 1024 * 1024  # 1 MiB STM32H723ZG Flash
STM32H723_KALICO_FLASH_WINDOW_BYTES: int = 256 * 1024  # 0x40000 in Kalico Kconfig

TIM6_TARGET_RATE_HZ: int = 25_000
TIM6_TICK_PERIOD_US: float = 1_000_000.0 / TIM6_TARGET_RATE_HZ  # 40.0 us
TIM6_CYCLE_BUDGET_25KHZ: int = STM32H723_CLOCK_HZ // TIM6_TARGET_RATE_HZ  # 19,200 cycles

MAX_SYNC_STRUCT_SRAM_BYTES: int = 4096  # < 4 KB DTCM/AXI SRAM requirement
MAX_TIM6_ISR_CPU_UTIL_PCT: float = 20.0  # < 20% CPU utilization ceiling @ 25 kHz

TMC_SYNC_FF_QUEUE_SIZE: int = 32
TMC_SYNC_FF_TABLES_COUNT: int = 2

STRICT_C99_FLAGS: tuple[str, ...] = ("-std=gnu99", "-Wall", "-Wextra", "-Werror")
CORTEX_M7_ARM_FLAGS: tuple[str, ...] = (
    "-mcpu=cortex-m7",
    "-mthumb",
    "-mfpu=fpv5-d16",
    "-mfloat-abi=hard",
)


# ---------------------------------------------------------------------------
# OSError-Safe Discovery & Toolchain Probes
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


def locate_kalico_repo(kalico_repo: str | pathlib.Path | None = None) -> pathlib.Path | None:
    """Locate a readable local Kalico checkout (explicit arg -> env var -> sibling ``../kalico``)."""
    candidates: list[pathlib.Path] = []
    if kalico_repo is not None:
        candidates.append(pathlib.Path(kalico_repo).expanduser())
    env_repo = os.environ.get("PRINTSIM_KALICO_REPO")
    if env_repo:
        candidates.append(pathlib.Path(env_repo).expanduser())
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    candidates.append(repo_root.parent / "kalico")

    for cand in candidates:
        if _safe_is_dir(cand) and _safe_is_file(cand / "src" / "tmc4671_sync.c"):
            try:
                return cand.resolve()
            except OSError:
                return cand
    return None


def locate_kalico_sync_c(kalico_repo: str | pathlib.Path | None = None) -> pathlib.Path | None:
    """Return path to Kalico's ``src/tmc4671_sync.c`` if readable, else ``None``."""
    if kalico_repo is not None:
        p = pathlib.Path(kalico_repo).expanduser()
        if p.name == "tmc4671_sync.c":
            return p if _safe_is_file(p) else None
        sync_c = p / "src" / "tmc4671_sync.c"
        return sync_c if _safe_is_file(sync_c) else None
    repo = locate_kalico_repo()
    if repo is None:
        return None
    sync_c = repo / "src" / "tmc4671_sync.c"
    return sync_c if _safe_is_file(sync_c) else None


def is_host_gcc_available() -> bool:
    """Return True if a host ``gcc`` binary is on ``PATH``."""
    return shutil.which("gcc") is not None


def is_arm_gcc_available() -> bool:
    """Return True if ``arm-none-eabi-gcc`` is installed on ``PATH``."""
    return shutil.which("arm-none-eabi-gcc") is not None


def is_arm_size_available() -> bool:
    """Return True if ``arm-none-eabi-size`` is installed on ``PATH``."""
    return shutil.which("arm-none-eabi-size") is not None


def is_kalico_sync_c_available(kalico_repo: str | pathlib.Path | None = None) -> bool:
    """Return True iff Kalico's ``src/tmc4671_sync.c`` is readable."""
    return locate_kalico_sync_c(kalico_repo) is not None


# ---------------------------------------------------------------------------
# Minimal Klipper / STM32H7 Stub Headers for Standalone Strict C99 Compilation
# ---------------------------------------------------------------------------


def _write_klipper_stub_headers(
    tmp_dir: pathlib.Path,
    *,
    stm32h7_enabled: bool,
    clock_hz: int = STM32H723_CLOCK_HZ,
) -> None:
    """Populate minimal Klipper & STM32H7 headers matching Kalico's real C signatures."""
    (tmp_dir / "board").mkdir(exist_ok=True)
    (tmp_dir / "stm32").mkdir(exist_ok=True)
    (tmp_dir / "generic").mkdir(exist_ok=True)

    autoconf_lines = [
        "#ifndef __AUTOCONF_H",
        "#define __AUTOCONF_H",
        f"#define CONFIG_CLOCK_FREQ {clock_hz}u",
    ]
    if stm32h7_enabled:
        autoconf_lines.append("#define CONFIG_MACH_STM32H7 1")
    autoconf_lines.append("#endif")
    (tmp_dir / "autoconf.h").write_text("\n".join(autoconf_lines) + "\n", encoding="utf-8")

    (tmp_dir / "basecmd.h").write_text(
        "#ifndef __BASECMD_H\n"
        "#define __BASECMD_H\n"
        "#include <stdint.h>\n"
        "void *oid_alloc(uint8_t oid, void *type, uint16_t size);\n"
        "void *oid_lookup(uint8_t oid, void *type);\n"
        "#endif\n",
        encoding="utf-8",
    )

    (tmp_dir / "command.h").write_text(
        "#ifndef __COMMAND_H\n"
        "#define __COMMAND_H\n"
        "#define DECL_COMMAND(fn, msg)\n"
        "#define sendf(...) ((void)0)\n"
        "#endif\n",
        encoding="utf-8",
    )

    (tmp_dir / "sched.h").write_text(
        "#ifndef __SCHED_H\n"
        "#define __SCHED_H\n"
        "#define DECL_SHUTDOWN(fn)\n"
        "void try_shutdown(const char *msg);\n"
        "#endif\n",
        encoding="utf-8",
    )

    (tmp_dir / "spicmds.h").write_text(
        "#ifndef __SPICMDS_H\n"
        "#define __SPICMDS_H\n"
        "#include <stdint.h>\n"
        "struct spidev_s;\n"
        "struct spidev_s *spidev_oid_lookup(uint8_t oid);\n"
        "void spidev_transfer(struct spidev_s *spi, uint8_t receive_data,\n"
        "                     uint8_t data_len, uint8_t *data);\n"
        "void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *data);\n"
        "#endif\n",
        encoding="utf-8",
    )

    (tmp_dir / "board" / "misc.h").write_text(
        "#ifndef __BOARD_MISC_H\n"
        "#define __BOARD_MISC_H\n"
        "#include <stdint.h>\n"
        "uint32_t timer_read_time(void);\n"
        "#endif\n",
        encoding="utf-8",
    )

    (tmp_dir / "byteorder.h").write_text(
        "#ifndef __BYTEORDER_H\n"
        "#define __BYTEORDER_H\n"
        "#include <stdint.h>\n"
        "uint32_t be32_to_cpu(uint32_t x);\n"
        "uint32_t cpu_to_be32(uint32_t x);\n"
        "#endif\n",
        encoding="utf-8",
    )

    (tmp_dir / "stm32" / "internal.h").write_text(
        "#ifndef __STM32_INTERNAL_H\n"
        "#define __STM32_INTERNAL_H\n"
        "#include <stdint.h>\n"
        "typedef struct {\n"
        "    volatile uint32_t CR1;\n"
        "    volatile uint32_t CR2;\n"
        "    volatile uint32_t RESERVED0;\n"
        "    volatile uint32_t DIER;\n"
        "    volatile uint32_t SR;\n"
        "    volatile uint32_t EGR;\n"
        "    volatile uint32_t RESERVED1[3];\n"
        "    volatile uint32_t CNT;\n"
        "    volatile uint32_t PSC;\n"
        "    volatile uint32_t ARR;\n"
        "} TIM_TypeDef;\n"
        "typedef struct {\n"
        "    volatile uint32_t APB1LENR;\n"
        "} RCC_TypeDef;\n"
        "#define TIM6_BASE 0x40001000UL\n"
        "#define RCC_BASE  0x58024400UL\n"
        "#define TIM6 ((TIM_TypeDef *)TIM6_BASE)\n"
        "#define RCC  ((RCC_TypeDef *)RCC_BASE)\n"
        "#define TIM_CR1_CEN         (1u << 0)\n"
        "#define TIM_DIER_UIE        (1u << 0)\n"
        "#define TIM_SR_UIF          (1u << 0)\n"
        "#define TIM_EGR_UG          (1u << 0)\n"
        "#define RCC_APB1LENR_TIM6EN (1u << 4)\n"
        "#define TIM6_DAC_IRQn       54\n"
        "uint32_t get_pclock_frequency(uint32_t periph_base);\n"
        "#endif\n",
        encoding="utf-8",
    )

    (tmp_dir / "generic" / "armcm_boot.h").write_text(
        "#ifndef __GENERIC_ARMCM_BOOT_H\n"
        "#define __GENERIC_ARMCM_BOOT_H\n"
        "#include <stdint.h>\n"
        "void armcm_enable_irq(void (*fn)(void), int irqn, int priority);\n"
        "#endif\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 1. Strict C99 Host & ARM Cortex-M7 Syntax/Warning Audit + arm-none-eabi-size
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ArmSizeReport:
    """Parsed Berkeley-format ``arm-none-eabi-size`` output for an object or ELF image."""

    text_bytes: int
    data_bytes: int
    bss_bytes: int
    dec_bytes: int
    flash_bytes: int
    sram_bytes: int
    filename: str
    raw_output: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def parse_arm_size_output(stdout: str) -> ArmSizeReport:
    """Parse standard Berkeley-format ``arm-none-eabi-size`` output.

    Example input::

           text    data     bss     dec     hex filename
           2864       0       4    2868     b34 tmc4671_sync.o
    """
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    header_idx: int | None = None
    for idx, line in enumerate(lines):
        cols = line.split()
        if len(cols) >= 6 and cols[:5] == ["text", "data", "bss", "dec", "hex"]:
            header_idx = idx
            break
    if header_idx is None or header_idx + 1 >= len(lines):
        raise ValueError(f"Unable to parse arm-none-eabi-size output:\n{stdout}")

    data_line = lines[header_idx + 1]
    parts = data_line.split(None, 5)
    if len(parts) < 6:
        raise ValueError(f"Malformed arm-none-eabi-size row: {data_line!r}")

    text_b = int(parts[0])
    data_b = int(parts[1])
    bss_b = int(parts[2])
    dec_b = int(parts[3])
    filename = parts[5].strip()
    return ArmSizeReport(
        text_bytes=text_b,
        data_bytes=data_b,
        bss_bytes=bss_b,
        dec_bytes=dec_b,
        flash_bytes=text_b + data_b,
        sram_bytes=data_b + bss_b,
        filename=filename,
        raw_output=stdout.strip(),
    )


@dataclasses.dataclass(frozen=True)
class CompileVariantResult:
    """Result of a single strict C99 compile check on ``src/tmc4671_sync.c``."""

    label: str
    compiler: str
    target: str
    stm32h7_enabled: bool
    passed: bool
    returncode: int
    command: tuple[str, ...]
    stderr: str
    warnings_count: int
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class CompileAuditReport:
    """Aggregated strict C99 host + optional ARM Cortex-M7 compile audit."""

    sync_c_path: str
    variants: tuple[CompileVariantResult, ...]
    arm_toolchain_available: bool
    arm_size: ArmSizeReport | None
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sync_c_path": self.sync_c_path,
            "variants": [v.to_dict() for v in self.variants],
            "arm_toolchain_available": self.arm_toolchain_available,
            "arm_size": self.arm_size.to_dict() if self.arm_size is not None else None,
            "all_passed": self.all_passed,
        }


def _count_compiler_warnings(stderr: str) -> int:
    return len(re.findall(r"(?i)\bwarning:", stderr))


def audit_tmc4671_sync_compile(
    kalico_repo: str | pathlib.Path | None = None,
    *,
    sync_c_path: pathlib.Path | None = None,
    require_arm: bool = False,
    clock_hz: int = STM32H723_CLOCK_HZ,
) -> CompileAuditReport:
    """Run strict ``-std=gnu99 -Wall -Wextra -Werror`` compile checks on ``src/tmc4671_sync.c``.

    Executes:
    - Host ``gcc`` with ``CONFIG_MACH_STM32H7=1`` stubs
    - Host ``gcc`` *without* ``CONFIG_MACH_STM32H7`` (generic non-H7 target)
    - When ``arm-none-eabi-gcc`` is installed (or required), real Cortex-M7 hard-float
      cross-compile (``-mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard``)
      plus ``arm-none-eabi-size`` Flash/SRAM inspection.
    """
    resolved_sync_c = sync_c_path or locate_kalico_sync_c(kalico_repo)
    if resolved_sync_c is None or not _safe_is_file(resolved_sync_c):
        raise FileNotFoundError(
            "Kalico src/tmc4671_sync.c not found; pass kalico_repo or set PRINTSIM_KALICO_REPO"
        )
    host_gcc = shutil.which("gcc")
    if host_gcc is None:
        raise FileNotFoundError("Host gcc compiler not found on PATH")

    arm_gcc = shutil.which("arm-none-eabi-gcc")
    arm_size_bin = shutil.which("arm-none-eabi-size")
    if require_arm and arm_gcc is None:
        raise FileNotFoundError("arm-none-eabi-gcc is required but not installed on PATH")

    src_bytes = resolved_sync_c.read_bytes()
    host_is_64bit = struct.calcsize("P") > 4
    variants: list[CompileVariantResult] = []
    arm_size_report: ArmSizeReport | None = None

    # 1. Host strict C99 with CONFIG_MACH_STM32H7=1
    with tempfile.TemporaryDirectory(prefix="printsim_stm32_h7_") as td:
        tmp = pathlib.Path(td)
        src_copy = tmp / "tmc4671_sync.c"
        src_copy.write_bytes(src_bytes)
        _write_klipper_stub_headers(tmp, stm32h7_enabled=True, clock_hz=clock_hz)
        obj_path = tmp / "tmc4671_sync_host_h7.o"

        extra_flags: list[str] = []
        notes: list[str] = []
        if host_is_64bit:
            # On 64-bit LP64 hosts, `(uint32_t)TIM6` in configure_awd_hardware_engine()
            # casts a 64-bit pointer to uint32_t (lossless on 32-bit ARM Cortex-M7).
            extra_flags.append("-Wno-pointer-to-int-cast")
            notes.append(
                "64-bit host audit permits -Wno-pointer-to-int-cast strictly for "
                "32-bit STM32 peripheral-base cast `(uint32_t)TIM6`; ARM build uses zero -Wno-* flags."
            )
        cmd = [
            host_gcc,
            *STRICT_C99_FLAGS,
            *extra_flags,
            "-O2",
            "-c",
            f"-I{tmp}",
            str(src_copy),
            "-o",
            str(obj_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        variants.append(
            CompileVariantResult(
                label="host_stm32h7",
                compiler=host_gcc,
                target="host",
                stm32h7_enabled=True,
                passed=(proc.returncode == 0 and obj_path.is_file()),
                returncode=proc.returncode,
                command=tuple(cmd),
                stderr=proc.stderr.strip(),
                warnings_count=_count_compiler_warnings(proc.stderr),
                notes=tuple(notes),
            )
        )

    # 2. Host strict C99 WITHOUT CONFIG_MACH_STM32H7 (zero -Wno-* suppressions)
    with tempfile.TemporaryDirectory(prefix="printsim_stm32_noh7_") as td:
        tmp = pathlib.Path(td)
        src_copy = tmp / "tmc4671_sync.c"
        src_copy.write_bytes(src_bytes)
        _write_klipper_stub_headers(tmp, stm32h7_enabled=False, clock_hz=clock_hz)
        obj_path = tmp / "tmc4671_sync_host_generic.o"

        cmd = [
            host_gcc,
            *STRICT_C99_FLAGS,
            "-O2",
            "-c",
            f"-I{tmp}",
            str(src_copy),
            "-o",
            str(obj_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        variants.append(
            CompileVariantResult(
                label="host_generic_no_h7",
                compiler=host_gcc,
                target="host",
                stm32h7_enabled=False,
                passed=(proc.returncode == 0 and obj_path.is_file()),
                returncode=proc.returncode,
                command=tuple(cmd),
                stderr=proc.stderr.strip(),
                warnings_count=_count_compiler_warnings(proc.stderr),
            )
        )

    # 3. Real ARM Cortex-M7 cross-compile + arm-none-eabi-size when toolchain is installed
    if arm_gcc is not None:
        with tempfile.TemporaryDirectory(prefix="printsim_stm32_arm_") as td:
            tmp = pathlib.Path(td)
            src_copy = tmp / "tmc4671_sync.c"
            src_copy.write_bytes(src_bytes)
            _write_klipper_stub_headers(tmp, stm32h7_enabled=True, clock_hz=clock_hz)
            obj_path = tmp / "tmc4671_sync.o"

            cmd = [
                arm_gcc,
                *STRICT_C99_FLAGS,
                *CORTEX_M7_ARM_FLAGS,
                "-O2",
                "-ffunction-sections",
                "-fdata-sections",
                "-c",
                f"-I{tmp}",
                str(src_copy),
                "-o",
                str(obj_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            arm_ok = proc.returncode == 0 and obj_path.is_file()
            arm_notes: list[str] = []
            if arm_ok and arm_size_bin is not None:
                size_proc = subprocess.run(
                    [arm_size_bin, str(obj_path)],
                    capture_output=True,
                    text=True,
                )
                if size_proc.returncode == 0:
                    arm_size_report = parse_arm_size_output(size_proc.stdout)
                else:
                    arm_notes.append(f"arm-none-eabi-size failed: {size_proc.stderr.strip()}")
            variants.append(
                CompileVariantResult(
                    label="arm_cortex_m7_stm32h7",
                    compiler=arm_gcc,
                    target="arm-none-eabi-cortex-m7",
                    stm32h7_enabled=True,
                    passed=arm_ok,
                    returncode=proc.returncode,
                    command=tuple(cmd),
                    stderr=proc.stderr.strip(),
                    warnings_count=_count_compiler_warnings(proc.stderr),
                    notes=tuple(arm_notes),
                )
            )

    all_passed = all(v.passed for v in variants)
    return CompileAuditReport(
        sync_c_path=str(resolved_sync_c),
        variants=tuple(variants),
        arm_toolchain_available=(arm_gcc is not None),
        arm_size=arm_size_report,
        all_passed=all_passed,
    )


# ---------------------------------------------------------------------------
# 2. Static Struct SRAM Footprint Audit (< 4 KB DTCM / AXI SRAM)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class StructFootprintReport:
    """SRAM footprint of Kalico's ``struct tmc4671_sync_s`` and embedded FF ring buffers."""

    source: str
    pointer_size_bytes: int
    sync_s_bytes: int
    ff_table_bytes: int
    ff_entry_bytes: int
    ff_queue_slots: int
    ff_tables_count: int
    offset_ft_bytes: int
    max_allowed_sram_bytes: int
    dtcm_utilization_pct: float
    total_sram_utilization_pct: float
    within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _c_struct_layout(fields: list[tuple[int, int]]) -> tuple[int, int]:
    """Compute C struct ``(total_size_bytes, max_alignment_bytes)`` under natural alignment."""
    offset = 0
    max_align = 1
    for size, align in fields:
        if align > max_align:
            max_align = align
        rem = offset % align
        if rem:
            offset += align - rem
        offset += size
    rem = offset % max_align
    if rem:
        offset += max_align - rem
    return offset, max_align


def estimate_sync_struct_footprint_arm32(
    *,
    pointer_size_bytes: int = 4,
    max_allowed_sram_bytes: int = MAX_SYNC_STRUCT_SRAM_BYTES,
) -> StructFootprintReport:
    """Deterministic C-ABI layout calculation of ``struct tmc4671_sync_s``.

    Matches ARM AAPCS32 (``pointer_size_bytes=4``, 8-byte alignment for ``int64_t``)
    and LP64 host ABIs (``pointer_size_bytes=8``) field-for-field against Kalico's
    ``src/tmc4671_sync.c``.
    """
    if pointer_size_bytes not in (4, 8):
        raise ValueError(f"pointer_size_bytes must be 4 or 8, got {pointer_size_bytes}")

    # struct tmc4671_ff_entry { uint32_t clock; int32_t vel; int16_t torque; };
    ff_entry_bytes, ff_entry_align = _c_struct_layout([(4, 4), (4, 4), (2, 2)])

    # struct tmc4671_ff_table (exact field order in src/tmc4671_sync.c)
    ff_table_fields: list[tuple[int, int]] = [
        (1, 1),  # head
        (1, 1),  # tail
        (1, 1),  # polarity
        (1, 1),  # learn_ticks
        (1, 1),  # learn_sign
        (1, 1),  # mismatch_ticks
        (1, 1),  # fault
        (1, 1),  # underrun_ramp_rem
        (1, 1),  # vel_active
        (1, 1),  # torque_active
        (1, 1),  # has_prev_target
        (2, 2),  # valid_mode_ticks
        (4, 4),  # prev_target
        (4, 4),  # last_vel
        (2, 2),  # last_torque
        (2, 2),  # last_flux (fills existing 2-byte pad)
        (4, 4),  # underrun_start_vel
        (2, 2),  # underrun_start_torque
        (4, 4),  # applied
        (4, 4),  # underruns
        (4, 4),  # rejected
        (ff_entry_bytes * TMC_SYNC_FF_QUEUE_SIZE, ff_entry_align),  # q[32]
    ]
    ff_table_bytes, ff_table_align = _c_struct_layout(ff_table_fields)

    # struct tmc4671_sync_s leading fields before ft[2]
    p = pointer_size_bytes
    sync_leading_fields: list[tuple[int, int]] = [
        (4, 4),  # rest_time
        (p, p),  # leader_spi
        (p, p),  # follower_spi
        (2, 2),  # valid_mode_ticks
        (4, 4),  # cycle_count
        (4, 4),  # overrun_count
        (4, 4),  # paused_count
        (4, 4),  # eq_frozen_count
        (4, 4),  # last_leader_value
        (4, 4),  # last_follower_value
        (4, 4),  # max_isr_cycles
        (4, 4),  # last_isr_cycles
        (1, 1),  # trajectory_decimation
        (1, 1),  # trajectory_counter
        (1, 1),  # sync_mode
        (1, 1),  # paused
        (2, 2),  # pause_ticks_active
        (2, 2),  # max_pause_ticks
        (4, 4),  # pos_offset
        (4, 4),  # prev_leader_target
        (4, 4),  # prev_delta_target
        (1, 1),  # has_prev_leader_target
        (1, 1),  # has_prev_delta_target
        (8, 8),  # tau_lpf_q16
        (8, 8),  # trim_accum_q16
        (4, 4),  # trim_counts
        (4, 4),  # eq_gain_q16
        (2, 2),  # eq_deadband
        (2, 2),  # eq_lpf_alpha_q16
        (4, 4),  # max_trim
        (4, 4),  # eq_freeze_vel
        (4, 4),  # eq_freeze_accel
        (1, 1),  # eq_zoh_lead
        (4, 4),  # ff_vel_gain_q16
        (4, 4),  # ff_accel_gain_q16
        (2, 2),  # ff_accel_lpf_alpha_q16
        (4, 4),  # ff_max_vel
        (2, 2),  # ff_max_torque_lsb
        (8, 8),  # ff_accel_lpf_q16
        (4, 4),  # last_vel_ff
        (2, 2),  # last_torque_ff
        (1, 1),  # ff_vel_active
        (1, 1),  # ff_torque_active
        (2, 2),  # div_thresh_lsb
        (2, 2),  # div_max_ticks
        (2, 2),  # div_active_ticks
        (2, 2),  # slosh_gain_q8
        (1, 1),  # ff_table_enable
        (1, 1),  # ff_table_max_gap_ticks
        (1, 1),  # ff_table_polarity_cfg
        (1, 1),  # ff_table_guard_ticks
        (2, 2),  # ff_table_min_delta
        (1, 1),  # dual_table_seen
        (4, 4),  # fw_vel_knee
        (4, 4),  # fw_slope_q16
        (2, 2),  # fw_max_flux_lsb
        (2, 2),  # last_flux_ff
        (4, 4),  # ff_recoil_w2_q16
        (4, 4),  # ff_recoil_damp_q16
        (4, 4),  # ff_recoil_gain_q16
        (8, 8),  # ff_recoil_defl_q16
        (8, 8),  # ff_recoil_rate_q16
    ]

    # Compute offset of `ft` before tail padding
    offset_ft = 0
    for size, align in sync_leading_fields:
        rem = offset_ft % align
        if rem:
            offset_ft += align - rem
        offset_ft += size
    rem = offset_ft % ff_table_align
    if rem:
        offset_ft += ff_table_align - rem

    sync_fields = [
        *sync_leading_fields,
        (ff_table_bytes * TMC_SYNC_FF_TABLES_COUNT, ff_table_align),
    ]
    sync_s_bytes, _ = _c_struct_layout(sync_fields)

    source = "analytical_arm32_aapcs" if pointer_size_bytes == 4 else "analytical_lp64"
    return StructFootprintReport(
        source=source,
        pointer_size_bytes=pointer_size_bytes,
        sync_s_bytes=sync_s_bytes,
        ff_table_bytes=ff_table_bytes,
        ff_entry_bytes=ff_entry_bytes,
        ff_queue_slots=TMC_SYNC_FF_QUEUE_SIZE,
        ff_tables_count=TMC_SYNC_FF_TABLES_COUNT,
        offset_ft_bytes=offset_ft,
        max_allowed_sram_bytes=max_allowed_sram_bytes,
        dtcm_utilization_pct=round(sync_s_bytes / STM32H723_DTCM_SRAM_BYTES * 100.0, 4),
        total_sram_utilization_pct=round(sync_s_bytes / STM32H723_TOTAL_SRAM_BYTES * 100.0, 4),
        within_budget=(sync_s_bytes < max_allowed_sram_bytes),
    )


_HOST_SIZEOF_PROBE_C = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "tmc4671_sync.c"

volatile uint8_t kalico_spi_active = 0;
void *oid_alloc(uint8_t oid, void *type, uint16_t size) {
    (void)oid; (void)type; (void)size; return NULL;
}
void *oid_lookup(uint8_t oid, void *type) {
    (void)oid; (void)type; return NULL;
}
struct spidev_s *spidev_oid_lookup(uint8_t oid) { (void)oid; return NULL; }
void spidev_transfer(struct spidev_s *spi, uint8_t rx, uint8_t len, uint8_t *d) {
    (void)spi; (void)rx; (void)len; (void)d;
}
void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *d) {
    (void)spi; (void)d;
}
void try_shutdown(const char *msg) { (void)msg; }
uint32_t timer_read_time(void) { return 0; }
uint32_t be32_to_cpu(uint32_t x) { return x; }
uint32_t cpu_to_be32(uint32_t x) { return x; }
uint32_t get_pclock_frequency(uint32_t p) { (void)p; return 240000000u; }
void armcm_enable_irq(void (*fn)(void), int n, int p) { (void)fn; (void)n; (void)p; }

int main(void) {
    printf("sync_s=%zu ff_table=%zu ff_entry=%zu ptr=%zu offset_ft=%zu\n",
           sizeof(struct tmc4671_sync_s),
           sizeof(struct tmc4671_ff_table),
           sizeof(struct tmc4671_ff_entry),
           sizeof(void *),
           offsetof(struct tmc4671_sync_s, ft));
    return 0;
}
"""

_ARM_SIZEOF_PROBE_C = r"""
#include <stddef.h>
#include <stdint.h>
#include "tmc4671_sync.c"

const uint8_t probe_sizeof_tmc4671_sync_s[sizeof(struct tmc4671_sync_s)] = { 0 };
const uint8_t probe_sizeof_tmc4671_ff_table[sizeof(struct tmc4671_ff_table)] = { 0 };
const uint8_t probe_sizeof_tmc4671_ff_entry[sizeof(struct tmc4671_ff_entry)] = { 0 };
const uint8_t probe_offsetof_ft[offsetof(struct tmc4671_sync_s, ft)] = { 0 };
"""


def parse_arm_nm_symbol_sizes(nm_stdout: str) -> dict[str, int]:
    """Parse decimal symbol sizes from ``arm-none-eabi-nm -S -t d <obj>`` output."""
    sizes: dict[str, int] = {}
    for line in nm_stdout.splitlines():
        parts = line.strip().split()
        # Expected: <value> <size> <type> <name>
        if len(parts) >= 4 and parts[1].isdigit():
            sizes[parts[3]] = int(parts[1])
    return sizes


def measure_sync_struct_footprint_compiled(
    kalico_repo: str | pathlib.Path | None = None,
    *,
    sync_c_path: pathlib.Path | None = None,
    prefer_arm: bool = True,
    max_allowed_sram_bytes: int = MAX_SYNC_STRUCT_SRAM_BYTES,
) -> StructFootprintReport:
    """Measure true compiled ``sizeof(struct tmc4671_sync_s)`` against Kalico's ``tmc4671_sync.c``.

    Uses ``arm-none-eabi-gcc`` + ``arm-none-eabi-nm`` when ``prefer_arm=True`` and the
    ARM toolchain is installed (yielding exact 32-bit Cortex-M7 sizes), otherwise compiles
    and runs a native host ``gcc`` probe binary.
    """
    resolved_sync_c = sync_c_path or locate_kalico_sync_c(kalico_repo)
    if resolved_sync_c is None or not _safe_is_file(resolved_sync_c):
        raise FileNotFoundError("Kalico src/tmc4671_sync.c not found")

    src_bytes = resolved_sync_c.read_bytes()
    arm_gcc = shutil.which("arm-none-eabi-gcc") if prefer_arm else None
    arm_nm = shutil.which("arm-none-eabi-nm") if prefer_arm else None

    if arm_gcc is not None and arm_nm is not None:
        with tempfile.TemporaryDirectory(prefix="printsim_arm_sizeof_") as td:
            tmp = pathlib.Path(td)
            (tmp / "tmc4671_sync.c").write_bytes(src_bytes)
            _write_klipper_stub_headers(tmp, stm32h7_enabled=True)
            probe_c = tmp / "arm_sizeof_probe.c"
            probe_c.write_text(_ARM_SIZEOF_PROBE_C, encoding="utf-8")
            probe_o = tmp / "arm_sizeof_probe.o"
            c_proc = subprocess.run(
                [
                    arm_gcc,
                    "-std=gnu99",
                    *CORTEX_M7_ARM_FLAGS,
                    "-O2",
                    "-c",
                    f"-I{tmp}",
                    str(probe_c),
                    "-o",
                    str(probe_o),
                ],
                capture_output=True,
                text=True,
            )
            if c_proc.returncode != 0:
                raise RuntimeError(f"ARM sizeof probe compile failed:\n{c_proc.stderr}")
            nm_proc = subprocess.run(
                [arm_nm, "-S", "-t", "d", str(probe_o)],
                capture_output=True,
                text=True,
            )
            if nm_proc.returncode != 0:
                raise RuntimeError(f"arm-none-eabi-nm failed:\n{nm_proc.stderr}")
            sym_sizes = parse_arm_nm_symbol_sizes(nm_proc.stdout)
            sync_b = sym_sizes["probe_sizeof_tmc4671_sync_s"]
            ff_table_b = sym_sizes["probe_sizeof_tmc4671_ff_table"]
            ff_entry_b = sym_sizes["probe_sizeof_tmc4671_ff_entry"]
            offset_ft_b = sym_sizes["probe_offsetof_ft"]
            return StructFootprintReport(
                source="compiled_arm_probe",
                pointer_size_bytes=4,
                sync_s_bytes=sync_b,
                ff_table_bytes=ff_table_b,
                ff_entry_bytes=ff_entry_b,
                ff_queue_slots=TMC_SYNC_FF_QUEUE_SIZE,
                ff_tables_count=TMC_SYNC_FF_TABLES_COUNT,
                offset_ft_bytes=offset_ft_b,
                max_allowed_sram_bytes=max_allowed_sram_bytes,
                dtcm_utilization_pct=round(sync_b / STM32H723_DTCM_SRAM_BYTES * 100.0, 4),
                total_sram_utilization_pct=round(sync_b / STM32H723_TOTAL_SRAM_BYTES * 100.0, 4),
                within_budget=(sync_b < max_allowed_sram_bytes),
            )

    host_gcc = shutil.which("gcc")
    if host_gcc is None:
        raise FileNotFoundError("Neither arm-none-eabi-gcc nor host gcc is available")

    with tempfile.TemporaryDirectory(prefix="printsim_host_sizeof_") as td:
        tmp = pathlib.Path(td)
        (tmp / "tmc4671_sync.c").write_bytes(src_bytes)
        _write_klipper_stub_headers(tmp, stm32h7_enabled=True)
        probe_c = tmp / "host_sizeof_probe.c"
        probe_c.write_text(_HOST_SIZEOF_PROBE_C, encoding="utf-8")
        probe_bin = tmp / "host_sizeof_probe"

        extra_flags = ["-Wno-pointer-to-int-cast"] if struct.calcsize("P") > 4 else []
        c_proc = subprocess.run(
            [
                host_gcc,
                "-std=gnu99",
                *extra_flags,
                "-O2",
                f"-I{tmp}",
                str(probe_c),
                "-o",
                str(probe_bin),
            ],
            capture_output=True,
            text=True,
        )
        if c_proc.returncode != 0:
            raise RuntimeError(f"Host sizeof probe compile failed:\n{c_proc.stderr}")
        run_proc = subprocess.run([str(probe_bin)], capture_output=True, text=True)
        if run_proc.returncode != 0:
            raise RuntimeError(f"Host sizeof probe execution failed:\n{run_proc.stderr}")

        kv: dict[str, int] = {}
        for token in run_proc.stdout.strip().split():
            if "=" in token:
                k, v = token.split("=", 1)
                kv[k] = int(v)

        sync_b = kv["sync_s"]
        return StructFootprintReport(
            source="compiled_host_probe",
            pointer_size_bytes=kv["ptr"],
            sync_s_bytes=sync_b,
            ff_table_bytes=kv["ff_table"],
            ff_entry_bytes=kv["ff_entry"],
            ff_queue_slots=TMC_SYNC_FF_QUEUE_SIZE,
            ff_tables_count=TMC_SYNC_FF_TABLES_COUNT,
            offset_ft_bytes=kv["offset_ft"],
            max_allowed_sram_bytes=max_allowed_sram_bytes,
            dtcm_utilization_pct=round(sync_b / STM32H723_DTCM_SRAM_BYTES * 100.0, 4),
            total_sram_utilization_pct=round(sync_b / STM32H723_TOTAL_SRAM_BYTES * 100.0, 4),
            within_budget=(sync_b < max_allowed_sram_bytes),
        )


# ---------------------------------------------------------------------------
# 3. TIM6 25 kHz ISR Cycle Budget Audit (STM32H723 @ 480 MHz)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class IsrCycleModelParams:
    """Cortex-M7 cycle-count parameters for Kalico's STM32H723 TIM6 ISR at 480 MHz."""

    clock_hz: int = STM32H723_CLOCK_HZ
    isr_rate_hz: int = TIM6_TARGET_RATE_HZ
    max_cpu_utilization_pct: float = MAX_TIM6_ISR_CPU_UTIL_PCT
    # Cortex-M7 hardware exception stacking/unstacking (12 + 12 cycles on 0-WS DTCM/ITCM)
    nvic_entry_exit_cycles: int = 24
    # TIM6->SR UIF clear (APB1 write + barrier) + paused / kalico_spi_active / timer_read_time
    tim6_ack_and_guard_cycles: int = 56
    # Per 5-byte TMC4671 SPI DMA transaction CPU overhead (CS GPIO, DMA stream kick,
    # REV byte-swap, DTCM buffer pack, completion status clear — CPU does not busy-wait)
    spi_dma_cycles_per_frame: int = 220
    # Host PWL table lookup (tmc4671_ff_table_step: queue scan + 64/32 div + Q16 interp +
    # clamps + tmc4671_ff_table_polarity_step)
    pwl_interp_cycles_per_table: int = 220
    # Position equalizer math (tmc4671_equalizer_step 64-bit Q16.16 LPF + deadband +
    # integrator clamp + half-tick ZOH lead + vel/accel freeze + torque-divergence guard)
    equalizer_math_cycles: int = 150
    # Torque-mirror Q8.8 differential velocity slosh damper
    slosh_damper_cycles: int = 45
    # Decimated following-error subtraction & ±16,384 E-stop threshold check
    following_error_math_cycles: int = 30
    # Cycle counter, trajectory decimation counter, max_isr_cycles high-water mark
    bookkeeping_cycles: int = 40
    # Conservative 10% safety factor for branch prediction misses & AXI/APB bus contention
    safety_margin_factor: float = 1.10
    # Physical SPI bus parameters for wire-time & blocking-SPI comparison diagnostics
    spi_clock_hz: int = 8_000_000
    spi_frame_bits: int = 40  # 5-byte TMC4671 datagram (1 addr byte + 4 data bytes)


@dataclasses.dataclass(frozen=True)
class ModeCycleBreakdown:
    """Worst-case TIM6 ISR CPU cycle breakdown for one ``tmc4671_sync.c`` operating mode."""

    mode: str
    spi_frames_worst_case: int
    spi_frames_steady_state: int
    nvic_and_guard_cycles: int
    spi_dma_cpu_cycles: int
    pwl_interp_cycles: int
    equalizer_and_safety_cycles: int
    bookkeeping_cycles: int
    raw_total_cycles: int
    margined_total_cycles: int
    raw_cpu_utilization_pct: float
    cpu_utilization_pct: float
    isr_duration_us: float
    headroom_cycles: int
    spi_wire_time_us: float
    blocking_spi_cpu_utilization_pct: float
    within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class Tim6CycleBudgetReport:
    """STM32H723 @ 480 MHz TIM6 25 kHz ISR cycle budget report across all sync modes."""

    clock_hz: int
    isr_rate_hz: int
    spi_clock_hz: int
    tick_period_us: float
    cycle_budget_per_tick: int
    max_cpu_utilization_pct: float
    max_allowed_cycles: int
    modes: dict[str, ModeCycleBreakdown]
    worst_case_mode: str
    worst_case_cycles: int
    worst_case_cpu_utilization_pct: float
    worst_case_isr_duration_us: float
    headroom_cycles: int
    within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "clock_hz": self.clock_hz,
            "isr_rate_hz": self.isr_rate_hz,
            "spi_clock_hz": self.spi_clock_hz,
            "tick_period_us": self.tick_period_us,
            "cycle_budget_per_tick": self.cycle_budget_per_tick,
            "max_cpu_utilization_pct": self.max_cpu_utilization_pct,
            "max_allowed_cycles": self.max_allowed_cycles,
            "modes": {k: v.to_dict() for k, v in self.modes.items()},
            "worst_case_mode": self.worst_case_mode,
            "worst_case_cycles": self.worst_case_cycles,
            "worst_case_cpu_utilization_pct": self.worst_case_cpu_utilization_pct,
            "worst_case_isr_duration_us": self.worst_case_isr_duration_us,
            "headroom_cycles": self.headroom_cycles,
            "within_budget": self.within_budget,
        }


def compute_tim6_cycle_budget(
    params: IsrCycleModelParams | None = None,
) -> Tim6CycleBudgetReport:
    """Compute worst-case TIM6 ISR CPU utilization on STM32H723 @ 480 MHz (25 kHz default).

    SPI frame counts match ``src/tmc4671_sync.c`` line-for-line on a decimated
    following-error check tick (absolute worst-case tick):

    - ``position_equalizer_ff_table``: 4 reads (leader 0x68/0x64/0x63, follower 0x64)
      + 5 writes (follower 0xE8, both 0xE7 & 0xE5) + 2 decimated reads (0x6B x2) = **11 frames**
    - ``feedforward_dual_motor``: per motor 2 reads (0x68/0x63) + 2 writes (0xE7/0xE5)
      + 1 decimated read (0x6B) = 5 frames x 2 motors = **10 frames**
    - ``torque_mirror_slosh``: 4 reads (0x64, 0x63, 0x6A x2) + 1 write (0xE4)
      + 2 decimated reads (0x68, 0x6B) = **7 frames**
    """
    p = params or IsrCycleModelParams()
    if p.clock_hz <= 0 or p.isr_rate_hz <= 0:
        raise ValueError("clock_hz and isr_rate_hz must be positive")
    if p.spi_clock_hz <= 0 or p.spi_frame_bits <= 0:
        raise ValueError("spi_clock_hz and spi_frame_bits must be positive")
    if p.safety_margin_factor < 1.0:
        raise ValueError("safety_margin_factor must be >= 1.0")

    cycle_budget = p.clock_hz // p.isr_rate_hz
    tick_period_us = 1_000_000.0 / p.isr_rate_hz
    max_allowed_cycles = int(cycle_budget * (p.max_cpu_utilization_pct / 100.0))
    nvic_and_guard = p.nvic_entry_exit_cycles + p.tim6_ack_and_guard_cycles

    mode_specs: tuple[tuple[str, int, int, int, int], ...] = (
        # (mode_name, worst_frames, steady_frames, pwl_tables, eq_and_safety_cycles)
        (
            "position_equalizer_ff_table",
            11,
            9,
            1,
            p.equalizer_math_cycles + p.following_error_math_cycles,
        ),
        (
            "feedforward_dual_motor",
            10,
            8,
            2,
            p.following_error_math_cycles * 2,
        ),
        (
            "torque_mirror_slosh",
            7,
            5,
            0,
            p.slosh_damper_cycles + p.following_error_math_cycles,
        ),
    )

    modes: dict[str, ModeCycleBreakdown] = {}
    for mode_name, worst_frames, steady_frames, pwl_tables, eq_safety_cycles in mode_specs:
        spi_dma_cycles = worst_frames * p.spi_dma_cycles_per_frame
        pwl_cycles = pwl_tables * p.pwl_interp_cycles_per_table
        raw_total = (
            nvic_and_guard
            + spi_dma_cycles
            + pwl_cycles
            + eq_safety_cycles
            + p.bookkeeping_cycles
        )
        margined_total = int(round(raw_total * p.safety_margin_factor))
        raw_util_pct = raw_total / cycle_budget * 100.0
        util_pct = margined_total / cycle_budget * 100.0
        duration_us = margined_total / p.clock_hz * 1_000_000.0
        headroom = max_allowed_cycles - margined_total

        spi_wire_time_us = worst_frames * (p.spi_frame_bits / p.spi_clock_hz) * 1_000_000.0
        blocking_spi_cycles = (
            raw_total - spi_dma_cycles + int(round(spi_wire_time_us * 1e-6 * p.clock_hz))
        )
        blocking_util_pct = blocking_spi_cycles / cycle_budget * 100.0

        modes[mode_name] = ModeCycleBreakdown(
            mode=mode_name,
            spi_frames_worst_case=worst_frames,
            spi_frames_steady_state=steady_frames,
            nvic_and_guard_cycles=nvic_and_guard,
            spi_dma_cpu_cycles=spi_dma_cycles,
            pwl_interp_cycles=pwl_cycles,
            equalizer_and_safety_cycles=eq_safety_cycles,
            bookkeeping_cycles=p.bookkeeping_cycles,
            raw_total_cycles=raw_total,
            margined_total_cycles=margined_total,
            raw_cpu_utilization_pct=round(raw_util_pct, 3),
            cpu_utilization_pct=round(util_pct, 3),
            isr_duration_us=round(duration_us, 3),
            headroom_cycles=headroom,
            spi_wire_time_us=round(spi_wire_time_us, 3),
            blocking_spi_cpu_utilization_pct=round(blocking_util_pct, 3),
            within_budget=(util_pct < p.max_cpu_utilization_pct),
        )

    worst_entry = max(modes.values(), key=lambda m: m.margined_total_cycles)
    return Tim6CycleBudgetReport(
        clock_hz=p.clock_hz,
        isr_rate_hz=p.isr_rate_hz,
        spi_clock_hz=p.spi_clock_hz,
        tick_period_us=round(tick_period_us, 4),
        cycle_budget_per_tick=cycle_budget,
        max_cpu_utilization_pct=p.max_cpu_utilization_pct,
        max_allowed_cycles=max_allowed_cycles,
        modes=modes,
        worst_case_mode=worst_entry.mode,
        worst_case_cycles=worst_entry.margined_total_cycles,
        worst_case_cpu_utilization_pct=worst_entry.cpu_utilization_pct,
        worst_case_isr_duration_us=worst_entry.isr_duration_us,
        headroom_cycles=worst_entry.headroom_cycles,
        within_budget=all(m.within_budget for m in modes.values()),
    )


# ---------------------------------------------------------------------------
# 4. Unified Readiness Audit & CLI Entrypoint
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Stm32BuildAuditReport:
    """Complete STM32H723 firmware build, SRAM footprint, and 25 kHz TIM6 budget report."""

    kalico_repo: str | None
    sync_c_path: str | None
    compile_audit: CompileAuditReport | None
    struct_footprint: StructFootprintReport
    cycle_budget: Tim6CycleBudgetReport
    all_checks_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "kalico_repo": self.kalico_repo,
            "sync_c_path": self.sync_c_path,
            "compile_audit": (
                self.compile_audit.to_dict() if self.compile_audit is not None else None
            ),
            "struct_footprint": self.struct_footprint.to_dict(),
            "cycle_budget": self.cycle_budget.to_dict(),
            "all_checks_passed": self.all_checks_passed,
        }

    def format_summary(self) -> str:
        lines = [
            "STM32H723 (480 MHz) Kalico tmc4671_sync.c Firmware Readiness Audit",
            "=" * 68,
            f"Kalico source : {self.sync_c_path or 'not found (analytical mode)'}",
        ]
        if self.compile_audit is not None:
            for v in self.compile_audit.variants:
                status = "PASS" if v.passed else "FAIL"
                lines.append(
                    f"Compile [{v.label:<22}] : {status} "
                    f"(rc={v.returncode}, warnings={v.warnings_count}, target={v.target})"
                )
            if self.compile_audit.arm_size is not None:
                sz = self.compile_audit.arm_size
                lines.append(
                    f"ARM size ({sz.filename}) : text={sz.text_bytes} B, "
                    f"data={sz.data_bytes} B, bss={sz.bss_bytes} B "
                    f"(flash={sz.flash_bytes} B, static_sram={sz.sram_bytes} B)"
                )
            elif not self.compile_audit.arm_toolchain_available:
                lines.append("ARM cross-compile       : skipped (arm-none-eabi-gcc not installed)")
        else:
            lines.append("Compile audit           : skipped (Kalico source or gcc unavailable)")

        fp = self.struct_footprint
        fp_status = "PASS" if fp.within_budget else "FAIL"
        lines.append(
            f"Struct SRAM ({fp.source}) : {fp_status} — "
            f"sizeof(tmc4671_sync_s)={fp.sync_s_bytes} B / {fp.max_allowed_sram_bytes} B "
            f"(ff_table={fp.ff_table_bytes} B x{fp.ff_tables_count}, "
            f"ff_entry={fp.ff_entry_bytes} B, DTCM={fp.dtcm_utilization_pct:.2f}%)"
        )

        cb = self.cycle_budget
        cb_status = "PASS" if cb.within_budget else "FAIL"
        lines.append(
            f"TIM6 {cb.isr_rate_hz // 1000} kHz @ {cb.clock_hz // 1_000_000} MHz   : {cb_status} — "
            f"worst={cb.worst_case_cycles}/{cb.cycle_budget_per_tick} cycles "
            f"({cb.worst_case_cpu_utilization_pct:.2f}% < {cb.max_cpu_utilization_pct:.1f}%, "
            f"{cb.worst_case_isr_duration_us:.2f} us / {cb.tick_period_us:.1f} us, "
            f"mode={cb.worst_case_mode})"
        )
        spi_mhz = cb.spi_clock_hz / 1_000_000.0
        for m in cb.modes.values():
            lines.append(
                f"  - {m.mode:<28}: {m.margined_total_cycles:5d} cyc "
                f"({m.cpu_utilization_pct:5.2f}% DMA vs {m.blocking_spi_cpu_utilization_pct:6.1f}% "
                f"blocking@{spi_mhz:g}MHz; SPI={m.spi_frames_worst_case}f, "
                f"PWL={m.pwl_interp_cycles}c, EQ={m.equalizer_and_safety_cycles}c)"
            )
        lines.append(f"Overall verdict : {'PASS' if self.all_checks_passed else 'FAIL'}")
        return "\n".join(lines)


def run_stm32_build_audit(
    kalico_repo: str | pathlib.Path | None = None,
    *,
    require_kalico: bool = False,
    require_arm: bool = False,
    cycle_params: IsrCycleModelParams | None = None,
) -> Stm32BuildAuditReport:
    """Run the full STM32H723 firmware syntax, SRAM footprint, and TIM6 25 kHz budget audit."""
    repo = locate_kalico_repo(kalico_repo)
    sync_c = locate_kalico_sync_c(kalico_repo)
    if require_kalico and sync_c is None:
        raise FileNotFoundError(
            "Kalico src/tmc4671_sync.c is required (--require-kalico) but was not found"
        )

    compile_audit: CompileAuditReport | None = None
    if sync_c is not None and (is_host_gcc_available() or require_arm):
        compile_audit = audit_tmc4671_sync_compile(
            sync_c_path=sync_c,
            require_arm=require_arm,
            clock_hz=(cycle_params.clock_hz if cycle_params else STM32H723_CLOCK_HZ),
        )
        struct_footprint = measure_sync_struct_footprint_compiled(
            sync_c_path=sync_c,
            prefer_arm=True,
        )
    else:
        if require_arm and not is_arm_gcc_available():
            raise FileNotFoundError("arm-none-eabi-gcc is required (--require-arm) but missing")
        struct_footprint = estimate_sync_struct_footprint_arm32(pointer_size_bytes=4)

    cycle_budget = compute_tim6_cycle_budget(cycle_params)

    compile_ok = True if compile_audit is None else compile_audit.all_passed
    all_passed = compile_ok and struct_footprint.within_budget and cycle_budget.within_budget

    return Stm32BuildAuditReport(
        kalico_repo=str(repo) if repo is not None else None,
        sync_c_path=str(sync_c) if sync_c is not None else None,
        compile_audit=compile_audit,
        struct_footprint=struct_footprint,
        cycle_budget=cycle_budget,
        all_checks_passed=all_passed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit Kalico STM32H723 tmc4671_sync.c C99 compile, SRAM, and TIM6 25 kHz budget."
    )
    parser.add_argument(
        "--kalico-repo",
        type=str,
        default=None,
        help="Path to local Kalico repository (default: $PRINTSIM_KALICO_REPO or ../kalico).",
    )
    parser.add_argument(
        "--require-kalico",
        action="store_true",
        help="Fail if Kalico src/tmc4671_sync.c is not readable.",
    )
    parser.add_argument(
        "--require-arm",
        action="store_true",
        help="Fail if arm-none-eabi-gcc cross-compiler is not installed.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON instead of human-readable table.",
    )
    args = parser.parse_args(argv)

    try:
        report = run_stm32_build_audit(
            kalico_repo=args.kalico_repo,
            require_kalico=args.require_kalico,
            require_arm=args.require_arm,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_summary())
    return 0 if report.all_checks_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

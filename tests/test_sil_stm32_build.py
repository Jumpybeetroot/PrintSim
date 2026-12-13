"""Tests for STM32H723 ARM firmware cross-compile, SRAM footprint, and TIM6 1 kHz cycle audit.

Deterministic TIM6 1 kHz cycle-budget, C-ABI struct-size, `arm-none-eabi-size`
parser, and GitHub Actions workflow YAML checks always run on CI. Tests that compile
Kalico's real `src/tmc4671_sync.c` or invoke `arm-none-eabi-gcc` use `OSError`-safe
availability skip guards.
"""

from __future__ import annotations

import json
import pathlib

import pytest
import yaml

from printsim.sil.stm32_build_check import (
    MAX_SYNC_STRUCT_SRAM_BYTES,
    MAX_TIM6_ISR_CPU_UTIL_PCT,
    STM32H723_CLOCK_HZ,
    TIM6_TARGET_RATE_HZ,
    IsrCycleModelParams,
    audit_tmc4671_sync_compile,
    compute_tim6_cycle_budget,
    estimate_sync_struct_footprint_arm32,
    is_arm_gcc_available,
    is_host_gcc_available,
    is_kalico_sync_c_available,
    main,
    measure_sync_struct_footprint_compiled,
    parse_arm_nm_symbol_sizes,
    parse_arm_size_output,
    run_stm32_build_audit,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
KALICO_REPO = REPO_ROOT.parent / "kalico"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "stm32-firmware-check.yml"

_REQUIRES_HOST_GCC = pytest.mark.skipif(
    not is_host_gcc_available(),
    reason="Requires host gcc on PATH",
)
_REQUIRES_KALICO_AND_GCC = pytest.mark.skipif(
    not is_kalico_sync_c_available(KALICO_REPO) or not is_host_gcc_available(),
    reason="Requires readable sibling Kalico src/tmc4671_sync.c and host gcc",
)
_REQUIRES_KALICO_AND_ARM_GCC = pytest.mark.skipif(
    not is_kalico_sync_c_available(KALICO_REPO) or not is_arm_gcc_available(),
    reason="Requires readable sibling Kalico src/tmc4671_sync.c and arm-none-eabi-gcc",
)


# ---------------------------------------------------------------------------
# 1. Deterministic TIM6 1 kHz @ 520 MHz ISR Cycle Budget Checks (Always CI)
# ---------------------------------------------------------------------------


def test_tim6_1khz_cycle_budget_within_20pct_on_stm32h723() -> None:
    """Verify STM32H723 @ 520 MHz has 520,000 cycles/tick and all sync modes stay < 20% CPU."""
    report = compute_tim6_cycle_budget()

    assert report.clock_hz == STM32H723_CLOCK_HZ == 520_000_000
    assert report.isr_rate_hz == TIM6_TARGET_RATE_HZ == 1_000
    assert report.tick_period_us == pytest.approx(1000.0)
    assert report.cycle_budget_per_tick == 520_000
    assert report.max_cpu_utilization_pct == pytest.approx(MAX_TIM6_ISR_CPU_UTIL_PCT)
    assert report.max_allowed_cycles == 104_000
    assert report.within_budget is True
    assert report.worst_case_cpu_utilization_pct < 20.0
    assert report.worst_case_cycles < report.max_allowed_cycles
    assert report.headroom_cycles > 0

    assert set(report.modes.keys()) == {
        "position_equalizer_ff_table",
        "feedforward_dual_motor",
        "torque_mirror_slosh",
    }
    for mode in report.modes.values():
        assert mode.within_budget is True
        assert 0.0 < mode.cpu_utilization_pct < 20.0
        assert mode.raw_total_cycles < mode.margined_total_cycles
        assert mode.isr_duration_us < report.tick_period_us * 0.20

    eq_mode = report.modes["position_equalizer_ff_table"]
    assert eq_mode.spi_frames_worst_case == 11
    assert eq_mode.spi_wire_time_us == pytest.approx(11 * 40 / 4.0625 + 3, abs=0.001)
    assert eq_mode.blocking_spi_cpu_utilization_pct > 11
    for hz, spi in [(10_000, 4_062_500), (25_000, 8_000_000)]:
        bad = compute_tim6_cycle_budget(IsrCycleModelParams(isr_rate_hz=hz, spi_clock_hz=spi))
        assert not bad.within_budget
        assert bad.modes["position_equalizer_ff_table"].spi_wire_time_us > bad.tick_period_us
    assert eq_mode.cpu_utilization_pct < 20.0


def test_tim6_cycle_budget_monotonicity_and_overrun_detection() -> None:
    """Cycle utilization scales monotonically with rate/clock and flags budget overruns."""
    base = compute_tim6_cycle_budget()
    faster_clock = compute_tim6_cycle_budget(IsrCycleModelParams(clock_hz=540_000_000))
    slower_rate = compute_tim6_cycle_budget(IsrCycleModelParams(isr_rate_hz=500))
    overrun_rate = compute_tim6_cycle_budget(IsrCycleModelParams(isr_rate_hz=60_000))

    assert faster_clock.worst_case_cpu_utilization_pct < base.worst_case_cpu_utilization_pct
    assert slower_rate.worst_case_cpu_utilization_pct < base.worst_case_cpu_utilization_pct
    assert overrun_rate.worst_case_cpu_utilization_pct > MAX_TIM6_ISR_CPU_UTIL_PCT
    assert overrun_rate.within_budget is False

    with pytest.raises(ValueError):
        compute_tim6_cycle_budget(IsrCycleModelParams(clock_hz=0))
    with pytest.raises(ValueError):
        compute_tim6_cycle_budget(IsrCycleModelParams(safety_margin_factor=0.9))


# ---------------------------------------------------------------------------
# 2. Deterministic C-ABI Struct Footprint & ARM Tool Output Parsers
# ---------------------------------------------------------------------------


def test_analytical_sync_struct_sram_footprint_under_4kb() -> None:
    """Analytical ARM32 AAPCS and LP64 layouts of struct tmc4671_sync_s stay well under 4 KB."""
    arm32 = estimate_sync_struct_footprint_arm32(pointer_size_bytes=4)
    lp64 = estimate_sync_struct_footprint_arm32(pointer_size_bytes=8)

    assert arm32.ff_entry_bytes == 12
    assert arm32.ff_table_bytes == 432
    assert arm32.ff_queue_slots == 32
    assert arm32.ff_tables_count == 2
    assert arm32.sync_s_bytes == 1072
    assert arm32.sync_s_bytes < MAX_SYNC_STRUCT_SRAM_BYTES
    assert arm32.dtcm_utilization_pct < 1.0
    assert arm32.within_budget is True

    assert lp64.ff_entry_bytes == 12
    assert lp64.ff_table_bytes == 432
    assert lp64.sync_s_bytes == 1088
    assert lp64.offset_ft_bytes == 224
    assert lp64.sync_s_bytes < MAX_SYNC_STRUCT_SRAM_BYTES
    assert lp64.within_budget is True

    with pytest.raises(ValueError):
        estimate_sync_struct_footprint_arm32(pointer_size_bytes=2)


def test_parse_arm_size_and_nm_outputs() -> None:
    """Parsers handle real Berkeley arm-none-eabi-size and arm-none-eabi-nm outputs."""
    sample_obj = (
        "   text    data     bss     dec     hex filename\n"
        "   2864       0       4    2868     b34 out/src/tmc4671_sync.o\n"
    )
    rep = parse_arm_size_output(sample_obj)
    assert rep.text_bytes == 2864
    assert rep.data_bytes == 0
    assert rep.bss_bytes == 4
    assert rep.dec_bytes == 2868
    assert rep.flash_bytes == 2864
    assert rep.sram_bytes == 4
    assert rep.filename == "out/src/tmc4671_sync.o"

    sample_elf = (
        "   text    data     bss     dec     hex filename\n"
        "  41280     192    6144   47616    ba00 out/klipper.elf\n"
    )
    elf_rep = parse_arm_size_output(sample_elf)
    assert elf_rep.flash_bytes == 41280 + 192
    assert elf_rep.sram_bytes == 192 + 6144

    with pytest.raises(ValueError):
        parse_arm_size_output("not a size table\n")

    nm_sample = (
        "00000000 00001032 R probe_sizeof_tmc4671_sync_s\n"
        "00000408 00000432 R probe_sizeof_tmc4671_ff_table\n"
        "000005b8 00000012 R probe_sizeof_tmc4671_ff_entry\n"
        "000005c4 00000168 R probe_offsetof_ft\n"
    )
    sym_sizes = parse_arm_nm_symbol_sizes(nm_sample)
    assert sym_sizes["probe_sizeof_tmc4671_sync_s"] == 1032
    assert sym_sizes["probe_sizeof_tmc4671_ff_table"] == 432
    assert sym_sizes["probe_sizeof_tmc4671_ff_entry"] == 12
    assert sym_sizes["probe_offsetof_ft"] == 168


def test_audit_analytical_fallback_and_cli_when_kalico_absent(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Audit runs cleanly in analytical mode when Kalico is absent, and errors if required."""
    missing = tmp_path / "no_such_kalico"
    rep = run_stm32_build_audit(kalico_repo=missing, require_kalico=False)
    assert rep.compile_audit is None
    assert rep.struct_footprint.source == "analytical_arm32_aapcs"
    assert rep.struct_footprint.within_budget is True
    assert rep.cycle_budget.within_budget is True
    assert rep.all_checks_passed is True
    assert "Overall verdict : PASS" in rep.format_summary()

    with pytest.raises(FileNotFoundError):
        run_stm32_build_audit(kalico_repo=missing, require_kalico=True)

    rc = main(["--kalico-repo", str(missing), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_checks_passed"] is True
    assert payload["cycle_budget"]["cycle_budget_per_tick"] == 520_000

    rc_req = main(["--kalico-repo", str(missing), "--require-kalico"])
    assert rc_req == 2


@_REQUIRES_HOST_GCC
def test_strict_c99_audit_catches_warning_as_error(tmp_path: pathlib.Path) -> None:
    """Confirm -Wall -Wextra -Werror rejects C sources containing compiler warnings."""
    bad_c = tmp_path / "tmc4671_sync.c"
    bad_c.write_text(
        '#include "autoconf.h"\n'
        "void dummy_warn(void) { int unused_var = 42; }\n",
        encoding="utf-8",
    )
    report = audit_tmc4671_sync_compile(sync_c_path=bad_c)
    assert report.all_passed is False
    assert all(not v.passed for v in report.variants)


# ---------------------------------------------------------------------------
# 3. GitHub Actions Workflow YAML Integrity Check (Always CI)
# ---------------------------------------------------------------------------


def test_stm32_firmware_github_workflow_yaml_valid() -> None:
    """Validate .github/workflows/stm32-firmware-check.yml schema, inputs, and ARM build steps."""
    assert WORKFLOW_PATH.is_file(), f"Missing workflow file: {WORKFLOW_PATH}"
    raw_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw_text)
    assert isinstance(doc, dict)

    # PyYAML (YAML 1.1) parses bare `on:` as boolean True
    triggers = doc.get("on") if "on" in doc else doc.get(True)
    assert isinstance(triggers, dict)
    assert "workflow_dispatch" in triggers
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert "kalico_ref" in inputs
    assert inputs["kalico_ref"].get("required") is False

    jobs = doc["jobs"]
    assert len(jobs) >= 1
    job = next(iter(jobs.values()))
    assert job["runs-on"] == "ubuntu-latest"

    all_runs = "\n".join(str(step.get("run", "")) for step in job["steps"])
    assert "gcc-arm-none-eabi" in all_runs
    assert "CONFIG_MACH_STM32H723=y" in all_runs or "stm32h723.config" in all_runs
    assert "klipper.bin" in all_runs
    assert "tmc4671_sync.o" in all_runs
    assert "arm-none-eabi-size" in all_runs
    assert "printsim.sil.stm32_build_check" in all_runs


# ---------------------------------------------------------------------------
# 4. Real Kalico src/tmc4671_sync.c Strict C99 & ARM Cross-Compile Checks
# ---------------------------------------------------------------------------


@_REQUIRES_KALICO_AND_GCC
def test_real_kalico_tmc4671_sync_strict_c99_and_sizeof_probe() -> None:
    """Compile real Kalico src/tmc4671_sync.c with strict C99 flags and probe exact struct SRAM."""
    compile_rep = audit_tmc4671_sync_compile(KALICO_REPO)
    assert compile_rep.all_passed is True
    labels = {v.label for v in compile_rep.variants}
    assert {"host_stm32h7", "host_generic_no_h7"}.issubset(labels)
    for v in compile_rep.variants:
        assert v.passed is True, f"{v.label} failed:\n{v.stderr}"
        assert v.warnings_count == 0, f"{v.label} emitted warnings:\n{v.stderr}"

    probe = measure_sync_struct_footprint_compiled(KALICO_REPO, prefer_arm=False)
    assert probe.source == "compiled_host_probe"
    assert probe.sync_s_bytes < MAX_SYNC_STRUCT_SRAM_BYTES
    assert probe.within_budget is True

    # Verify our analytical C-ABI calculator matches the real compiled struct bit-for-bit
    analytical = estimate_sync_struct_footprint_arm32(pointer_size_bytes=probe.pointer_size_bytes)
    assert probe.sync_s_bytes == analytical.sync_s_bytes
    assert probe.ff_table_bytes == analytical.ff_table_bytes
    assert probe.ff_entry_bytes == analytical.ff_entry_bytes
    assert probe.offset_ft_bytes == analytical.offset_ft_bytes

    full_rep = run_stm32_build_audit(KALICO_REPO, require_kalico=True)
    assert full_rep.all_checks_passed is True
    assert full_rep.cycle_budget.within_budget is True


@_REQUIRES_KALICO_AND_ARM_GCC
def test_real_kalico_arm_cortex_m7_cross_compile_and_size() -> None:
    """When arm-none-eabi-gcc is installed, cross-compile Cortex-M7 object & verify flash/SRAM."""
    compile_rep = audit_tmc4671_sync_compile(KALICO_REPO, require_arm=True)
    assert compile_rep.all_passed is True
    assert compile_rep.arm_toolchain_available is True

    arm_variants = [v for v in compile_rep.variants if v.label == "arm_cortex_m7_stm32h7"]
    assert len(arm_variants) == 1
    assert arm_variants[0].passed is True
    assert arm_variants[0].warnings_count == 0

    assert compile_rep.arm_size is not None
    assert compile_rep.arm_size.text_bytes > 0
    assert compile_rep.arm_size.flash_bytes < 32_768
    assert compile_rep.arm_size.sram_bytes < MAX_SYNC_STRUCT_SRAM_BYTES

    arm_probe = measure_sync_struct_footprint_compiled(KALICO_REPO, prefer_arm=True)
    assert arm_probe.source == "compiled_arm_probe"
    assert arm_probe.pointer_size_bytes == 4
    assert arm_probe.sync_s_bytes < MAX_SYNC_STRUCT_SRAM_BYTES
    assert arm_probe.within_budget is True

"""End-to-end Kalico `klippy.py` batch-mode dry-run tests for Dual-Ouroboros production configs."""

from __future__ import annotations

import configparser
import pathlib
import re

import pytest

from printsim.sil.klippy_batch import (
    is_klippy_batch_available,
    run_klippy_batch,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
KALICO_REPO = REPO_ROOT.parent / "kalico"
DAY1_CFG_PATH = REPO_ROOT / "docs" / "dual_ouroboros_day1_printer.cfg"
FULL_STACK_CFG_PATH = REPO_ROOT / "docs" / "dual_ouroboros_full_stack_printer.cfg"

_REQUIRES_KLIPPY = pytest.mark.skipif(
    not is_klippy_batch_available(KALICO_REPO),
    reason="Requires readable local sibling Kalico repo with klippy.py",
)

_PIN_OPTION_RE = re.compile(r"(?:^|_)pin$")
_PIN_PREFIX_STRIP = "!^~"

DAY1_DRY_RUN_GCODE = """\
G28
G90
G1 Z0.2 F600
G0 X80 Y80 F30000
G1 X220 Y80 F24000
G1 X220 Y220 F24000
G1 X80 Y220 F24000
G1 X80 Y80 F24000
M106 S255
G1 X200 Y200 F24000
M106 S128
G1 X100 Y200 F24000
M107
QUERY_CPAP_LOOKAHEAD
BELT_FREQUENCY_MAP
M400
"""

FULL_STACK_DRY_RUN_GCODE = """\
G28
G90
G1 Z0.2 F600
SET_PRINT_FEATURE FEATURE=outer_wall
G0 X80 Y80 F30000
G1 X220 Y80 F24000
G1 X220 Y220 F24000
SET_PRINT_FEATURE FEATURE=sparse_infill
G1 X80 Y220 F36000
G1 X80 Y80 F36000
SET_PRINT_FEATURE FEATURE=bridge
M106 S255
G1 X200 Y200 F24000
M106 S0
SET_PRINT_FEATURE FEATURE=travel
G0 X150 Y150 F36000
FEATURE_ACCEL_STATUS
QUERY_CPAP_LOOKAHEAD
BELT_FREQUENCY_MAP
CRASH_GUARD_STATUS
RLS_DRIFT_STATUS
M400
"""


def _parse_klipper_cfg(path: pathlib.Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    parser.read_string(path.read_text(encoding="utf-8"))
    return parser


def _extract_pins_by_mcu(cfg: configparser.ConfigParser) -> dict[str, list[tuple[str, str]]]:
    """Return {mcu_name: [(section.option, raw_pin), ...]} for every *_pin / pin option."""
    by_mcu: dict[str, list[tuple[str, str]]] = {}
    for section in cfg.sections():
        for opt, val in cfg.items(section):
            if not _PIN_OPTION_RE.search(opt):
                continue
            token = val.strip().lstrip(_PIN_PREFIX_STRIP)
            if ":" in token:
                mcu_name, pin_name = token.split(":", 1)
                mcu_name = mcu_name.strip()
                pin_name = pin_name.strip().lstrip(_PIN_PREFIX_STRIP)
            else:
                mcu_name = "mcu"
                pin_name = token
            by_mcu.setdefault(mcu_name, []).append((f"{section}.{opt}", pin_name))
    return by_mcu


@pytest.mark.parametrize("cfg_path", [DAY1_CFG_PATH, FULL_STACK_CFG_PATH])
def test_production_cfg_pinout_has_zero_conflicts_and_valid_mcus(cfg_path: pathlib.Path):
    """Both production configs define dual STM32H723 MCUs with zero pin conflicts."""
    assert cfg_path.is_file(), f"Missing production config: {cfg_path}"
    cfg = _parse_klipper_cfg(cfg_path)

    assert cfg.has_section("mcu")
    assert cfg.has_section("mcu ouroboros_b")
    assert cfg.get("printer", "kinematics") == "limited_corexy"
    assert cfg.get("extruder", "control") == "mpc"
    assert cfg.get("extruder", "pressure_advance_model") == "recipr"
    assert cfg.has_section("cpap_lookahead")
    assert cfg.has_section("belt_frequency_map")

    by_mcu = _extract_pins_by_mcu(cfg)
    assert "mcu" in by_mcu
    assert "ouroboros_b" in by_mcu

    # Verify zero duplicate pins and no USB-reserved PA11/PA12 usage on any MCU
    for mcu_name, entries in by_mcu.items():
        seen: dict[str, str] = {}
        for owner, pin in entries:
            assert pin not in ("PA11", "PA12"), (
                f"{cfg_path.name}: {owner} uses USB-reserved pin {pin} on MCU '{mcu_name}'"
            )
            assert pin not in seen, (
                f"{cfg_path.name}: pin conflict on MCU '{mcu_name}' pin {pin}: "
                f"{seen[pin]} vs {owner}"
            )
            seen[pin] = owner


def test_day1_and_full_stack_cfg_safety_and_phase_sections():
    """Verify Day-1 limits and Full-Stack Phase 1-5 shadow-mode safety invariants."""
    day1 = _parse_klipper_cfg(DAY1_CFG_PATH)
    assert day1.getfloat("printer", "max_x_accel") == pytest.approx(140_000.0)
    assert day1.getfloat("printer", "max_y_accel") == pytest.approx(42_000.0)
    assert not day1.has_section("feature_accel")
    assert not day1.has_section("tmc4671_crash_guard")
    assert not day1.has_section("tmc4671_rls_drift")

    full = _parse_klipper_cfg(FULL_STACK_CFG_PATH)
    assert full.get("input_shaper", "shaper_type_y") == "smooth_convex_kv"
    assert full.has_section("feature_accel")
    assert full.has_section("tmc4671_iq_logger")
    assert full.has_section("tmc4671_crash_guard")
    assert full.get("tmc4671_crash_guard", "action").strip().lower() == "log"
    assert full.has_section("tmc4671_rls_drift")
    assert full.getboolean("tmc4671_rls_drift", "auto_trim") is False


@_REQUIRES_KLIPPY
def test_day1_production_cfg_boots_multi_mcu_kalico_batch():
    """Golden Day-1 dual-MCU cfg boots real Kalico klippy.py and emits steps + fan PWM."""
    cfg_text = DAY1_CFG_PATH.read_text(encoding="utf-8")
    res = run_klippy_batch(
        KALICO_REPO,
        cfg_text,
        DAY1_DRY_RUN_GCODE,
        extra_mcus=("ouroboros_b",),
    )
    assert res.passed, f"Day-1 cfg failed (rc={res.return_code}):\n{res.log_tail}"
    assert res.return_code == 0
    assert not res.shutdown_detected
    assert res.error_lines == []
    assert res.total_packets > 100
    assert res.queue_step_packets > 100
    assert res.total_steps > 10_000
    assert res.fan_pwm_events >= 2
    # Both [mcu] and [mcu ouroboros_b] must emit finalize_config
    assert res.command_counts.get("finalize_config", 0) >= 2


@_REQUIRES_KLIPPY
def test_full_stack_production_cfg_boots_multi_mcu_kalico_batch():
    """Full Phase 1-5 dual-MCU cfg boots real Kalico klippy.py with zero errors/shutdowns."""
    cfg_text = FULL_STACK_CFG_PATH.read_text(encoding="utf-8")
    res = run_klippy_batch(
        KALICO_REPO,
        cfg_text,
        FULL_STACK_DRY_RUN_GCODE,
        extra_mcus=("ouroboros_b",),
    )
    assert res.passed, f"Full-stack cfg failed (rc={res.return_code}):\n{res.log_tail}"
    assert res.return_code == 0
    assert not res.shutdown_detected
    assert res.error_lines == []
    assert res.total_packets > 100
    assert res.queue_step_packets > 100
    assert res.total_steps > 10_000
    assert res.fan_pwm_events >= 2
    assert res.command_counts.get("finalize_config", 0) >= 2

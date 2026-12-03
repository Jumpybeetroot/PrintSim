"""Tests for full Kalico `klippy.py` batch-mode host replay & wire-packet decoder."""

from __future__ import annotations

import pathlib

import pytest

from printsim.sil.klippy_batch import (
    DEFAULT_BATCH_GCODE,
    build_stm32h723_mcu_dict,
    generate_dual_ouroboros_batch_cfg,
    is_klippy_batch_available,
    run_klippy_batch,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
KALICO_REPO = REPO_ROOT.parent / "kalico"

_REQUIRES_KLIPPY = pytest.mark.skipif(
    not is_klippy_batch_available(KALICO_REPO),
    reason="Requires readable local sibling Kalico repo with klippy.py",
)


def test_stm32h723_dict_and_cfg_generation():
    """Synthetic STM32H723 dictionary and Dual-Ouroboros batch cfg are self-consistent."""
    d = build_stm32h723_mcu_dict(clock_freq_hz=480_000_000)
    assert d["config"]["CLOCK_FREQ"] == 480_000_000
    assert d["config"]["MCU"] == "stm32h723xx"
    assert any(k.startswith("queue_step ") for k in d["commands"])
    assert any(k.startswith("tmc4671_sync_queue_ff ") for k in d["commands"])
    assert any(k.startswith("tmc4671_sync_status_response ") for k in d["responses"])
    assert "PA0" in d["enumerations"]["pin"]

    cfg = generate_dual_ouroboros_batch_cfg(f_x_hz=180.6, f_y_hz=114.6)
    assert "kinematics: limited_corexy" in cfg
    assert "control: mpc" in cfg
    assert "pressure_advance_model: recipr" in cfg
    assert "shaper_type_y: smooth_convex_kv" in cfg
    assert "[feature_accel]" in cfg
    assert "[cpap_lookahead]" in cfg
    assert "[belt_frequency_map]" in cfg


@_REQUIRES_KLIPPY
def test_klippy_batch_full_dual_ouroboros_replay():
    """Real Kalico klippy.py boots Dual-Ouroboros cfg, runs G-code, and emits decoded steps."""
    cfg = generate_dual_ouroboros_batch_cfg(f_x_hz=180.6, f_y_hz=114.6)
    res = run_klippy_batch(KALICO_REPO, cfg, DEFAULT_BATCH_GCODE)
    assert res.passed, f"Klippy batch failed (rc={res.return_code}):\n{res.log_tail}"
    assert res.return_code == 0
    assert not res.shutdown_detected
    assert res.error_lines == []
    assert res.total_packets > 100
    assert res.queue_step_packets > 100
    assert res.total_steps > 10_000
    assert res.fan_pwm_events >= 2
    assert "finalize_config" in res.command_counts


@_REQUIRES_KLIPPY
def test_klippy_batch_catches_invalid_config():
    """Invalid printer.cfg option is caught cleanly by real klippy.py batch mode."""
    bad_cfg = generate_dual_ouroboros_batch_cfg() + "\n[cpap_lookahead]\nbogus_option: 123\n"
    res = run_klippy_batch(KALICO_REPO, bad_cfg, "G28\n")
    assert not res.passed
    assert res.return_code != 0
    assert any("Config error" in ln or "bogus_option" in ln for ln in res.error_lines) or (
        "bogus_option" in res.log_tail
    )

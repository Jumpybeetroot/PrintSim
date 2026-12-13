"""Tests for PrintSim's Kalico SIL/FIL Virtual Bench (`src/printsim/sil/`).

Skips cleanly on CI machines without a sibling local Kalico checkout so the
test suite remains 100% portable.
"""

from __future__ import annotations

import pathlib
import shutil

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "docs" / "dual_ouroboros_reference_spec.yaml"
KALICO_REPO = REPO_ROOT.parent / "kalico"


def test_sil_plant_extraction_from_spec():
    """PlantParams extracts valid SI modal/electrical parameters without Kalico."""
    from printsim.schema.printer import PrinterSpec
    from printsim.sil.plant import PlantParams

    spec = PrinterSpec.from_yaml(SPEC_PATH)
    spec.frame.profile = "extrusion_3030"
    p = PlantParams.from_printer_spec(spec)
    assert 90.0 < p.f_y_hz < 150.0
    assert 140.0 < p.f_x_hz < 230.0
    assert 0.4 < p.m_y_kg < 1.2
    assert p.motors_per_belt == 2
    assert p.v_bus_usable_v > 35.0
    assert p.frame_mode_freq_hz > 90.0
    assert p.frame_mode_damping > 0.0


def _safe_is_file(path: pathlib.Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


@pytest.mark.skipif(
    not _safe_is_file(KALICO_REPO / "klippy" / "extras" / "tmc4671_iq_logger.py"),
    reason="Requires the local Kalico IQ logger",
)
def test_iq_logger_collects_signed_currents_and_live_motion_at_its_default_rate():
    from printsim.schema import PrinterSpec
    from printsim.sil.kalico_bridge import load_kalico_bundle
    from printsim.sil.plant import PlantParams
    from printsim.sil.runner import _scenario_iq_logger_and_analyzer

    spec = PrinterSpec.from_yaml(SPEC_PATH)
    spec.frame.profile = "extrusion_3030"
    scenario = _scenario_iq_logger_and_analyzer(load_kalico_bundle(KALICO_REPO), PlantParams.from_printer_spec(spec))
    capture = scenario.metrics["logger_capture"]
    assert capture["passed"]
    assert capture["sample_rate_hz"] == 50.0
    assert capture["matched_polls"] == capture["polls"] == 65
    assert capture["motor_samples"] == 130
    assert capture["motion_source"] == "compiled_trapq"
    assert capture["positive_cruise_samples"] >= 29
    assert capture["negative_cruise_samples"] >= 29
    assert capture["cruise_samples"] == capture["positive_cruise_samples"] + capture["negative_cruise_samples"]
    assert scenario.metrics["offline_analyzer_passed"]
    assert scenario.metrics["motion_source"] == "synchronized_planned_trajectory"
    assert 500.0 < scenario.metrics["sample_rate_hz"] <= 1000.0  # resolve planted 250 Hz cogging
    assert scenario.metrics["awd_mean_diff_ma"] >= scenario.metrics["awd_alert_threshold_ma"]


@pytest.mark.skipif(
    not _safe_is_file(KALICO_REPO / "src" / "tmc4671_sync.c")
    or not _safe_is_file(KALICO_REPO / "klippy" / "extras" / "tmc4671_ff_table.py")
    or shutil.which("gcc") is None,
    reason="Requires readable local sibling Kalico repo and gcc for C-ISR compilation",
)
def test_sil_full_virtual_bench_passes_all_six_scenarios():
    """Full 11-scenario end-to-end SIL/FIL bench passes against real Kalico code."""
    from printsim.sil import run_virtual_bench

    report = run_virtual_bench(
        spec_path=SPEC_PATH,
        kalico_repo=KALICO_REPO,
        frame_profile_override="extrusion_3030",
    )
    assert len(report.scenarios) == 13
    failures = [f"{s.name}: {s.summary}" for s in report.scenarios if not s.passed]
    assert report.passed, f"SIL virtual bench failures:\n" + "\n".join(failures)

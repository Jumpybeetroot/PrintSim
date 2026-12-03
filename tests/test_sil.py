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

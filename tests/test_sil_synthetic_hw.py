"""Tests for synthetic hardware ground-truth & Phase 0A/0B what-if matrix."""

from __future__ import annotations

import math
import pathlib

from printsim.fea.adxl_calibration import parse_adxl_csv
from printsim.sil.plant import PlantParams
from printsim.sil.synthetic_hw import (
    DEFAULT_HARDWARE_REALITIES,
    apply_reality_to_plant,
    run_hardware_whatif_matrix,
    synthesize_5pt_belt_map,
    synthesize_klipper_adxl_csv,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "docs" / "dual_ouroboros_reference_spec.yaml"


def test_synthetic_adxl_csv_parses_exact_peaks():
    """Synthesized Klipper ADXL CSVs parse cleanly and recover planted resonance peaks."""
    base = PlantParams(name="TestCoreXY", f_x_hz=180.0, f_y_hz=115.0)
    p = apply_reality_to_plant(base, DEFAULT_HARDWARE_REALITIES[0])

    csv_y = synthesize_klipper_adxl_csv(p, axis="y", seed=42)
    parsed_y = parse_adxl_csv(csv_y, axis="y")
    pk_y = float(parsed_y.freqs_hz[parsed_y.psd.argmax()])
    assert abs(pk_y - p.f_y_hz) < 3.0

    csv_x = synthesize_klipper_adxl_csv(p, axis="x", seed=42)
    parsed_x = parse_adxl_csv(csv_x, axis="x")
    pk_x = float(parsed_x.freqs_hz[parsed_x.psd.argmax()])
    assert abs(pk_x - p.f_x_hz) < 4.0


def test_synthesize_5pt_belt_map_spread():
    """5-point belt map reproduces the configured ±spread% from front to rear."""
    base = PlantParams(name="TestCoreXY", f_x_hz=180.0, f_y_hz=115.0)
    case = DEFAULT_HARDWARE_REALITIES[1]  # ±5%
    pts = synthesize_5pt_belt_map(base, case, bed_x_mm=300.0, bed_y_mm=300.0)
    assert len(pts) == 5
    front_y = 0.5 * (pts[0]["f_y_hz"] + pts[1]["f_y_hz"])
    rear_y = 0.5 * (pts[3]["f_y_hz"] + pts[4]["f_y_hz"])
    assert front_y > rear_y + 7.0


def test_hardware_whatif_matrix_standalone_monotonic():
    """3-case hardware reality matrix runs cleanly standalone and orders Best <= Worst error."""
    rep = run_hardware_whatif_matrix(
        SPEC_PATH,
        kalico_repo=None,
        frame_profile_override="extrusion_3030",
    )
    assert len(rep.outcomes) == 3
    best, nominal, worst = rep.outcomes
    assert math.isfinite(best.outer_wall_err_80k_um)
    assert math.isfinite(worst.outer_wall_err_80k_um)
    assert worst.outer_wall_err_80k_um > best.outer_wall_err_80k_um
    assert best.max_safe_y_accel_mm_s2 >= worst.max_safe_y_accel_mm_s2
    md = rep.to_markdown()
    assert "best_stiff_3030" in md
    assert "nominal_2020_portal" in md
    assert "worst_loose_creep" in md

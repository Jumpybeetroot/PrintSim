"""Tests for coupled 2D X+Y CoreXY G-code SIL simulation and HTML/SVG report."""

from __future__ import annotations

import math
import pathlib
import shutil

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "docs" / "dual_ouroboros_reference_spec.yaml"
KALICO_REPO = REPO_ROOT.parent / "kalico"

def _safe_is_file(path: pathlib.Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


_REQUIRES_KALICO = pytest.mark.skipif(
    not _safe_is_file(KALICO_REPO / "klippy" / "extras" / "feature_accel.py"),
    reason="Requires local sibling Kalico repo checkout",
)
_REQUIRES_KALICO_AND_GCC = pytest.mark.skipif(
    not _safe_is_file(KALICO_REPO / "src" / "tmc4671_sync.c")
    or not _safe_is_file(KALICO_REPO / "klippy" / "extras" / "tmc4671_ff_table.py")
    or shutil.which("gcc") is None,
    reason="Requires readable local sibling Kalico repo and gcc for C-ISR compilation",
)


@_REQUIRES_KALICO
def test_sil_2d_gcode_tracking_and_electrical_limits():
    """Coupled 2D X+Y CoreXY G-code sim tracks accurately within electrical limits."""
    from printsim.schema.printer import PrinterSpec
    from printsim.sil.gcode_2d import simulate_gcode_2d
    from printsim.sil.kalico_bridge import load_kalico_bundle
    from printsim.sil.plant import PlantParams

    spec = PrinterSpec.from_yaml(SPEC_PATH)
    spec.frame.profile = "extrusion_3030"
    params = PlantParams.from_printer_spec(spec)
    bundle = load_kalico_bundle(KALICO_REPO)

    sim = simulate_gcode_2d(bundle, params)

    assert len(sim.moves) >= 12
    assert math.isfinite(sim.max_contour_err_um)
    assert math.isfinite(sim.outer_wall_max_err_um)
    assert math.isfinite(sim.rms_contour_err_um)
    assert math.isfinite(sim.bowden_pa_corner_err_um) and sim.bowden_pa_corner_err_um >= 0.0
    assert sim.outer_wall_max_err_um < 40.0, (
        f"Outer-wall max contour error {sim.outer_wall_max_err_um:.2f} um exceeded 40.0 um"
    )
    assert sim.peak_iq_a < params.i_peak_max_a, (
        f"Peak Iq {sim.peak_iq_a:.2f} A exceeded i_peak_max_a {params.i_peak_max_a:.2f} A"
    )
    assert sim.peak_vq_v < params.v_bus_usable_v, (
        f"Peak Vq {sim.peak_vq_v:.1f} V exceeded v_bus_usable_v {params.v_bus_usable_v:.1f} V"
    )

    for expected_feat in ("outer_wall", "inner_wall", "sparse_infill", "bridge", "travel"):
        assert expected_feat in sim.feature_stats, f"Missing feature {expected_feat}"
        assert sim.feature_stats[expected_feat].move_count >= 1
    assert sim.m106_events >= 2


@_REQUIRES_KALICO
def test_sil_2d_smooth_mzv_on_x_and_custom_gcode():
    """Supports smooth_mzv on X and parsing PrusaSlicer/SuperSlicer TYPE aliases."""
    from printsim.sil.gcode_2d import simulate_gcode_2d
    from printsim.sil.kalico_bridge import load_kalico_bundle
    from printsim.sil.plant import PlantParams

    params = PlantParams(name="TestCoreXY")
    bundle = load_kalico_bundle(KALICO_REPO)
    prusa_gcode = """\
G90
M83
G0 X100 Y100 F30000
;TYPE:External perimeter
G1 X120 Y100 E0.8 F12000
G1 X120 Y120 E0.8 F12000
;TYPE:Internal infill
G1 X100 Y120 E0.8 F24000
;TYPE:Bridge infill
M106 S255
G1 X100 Y100 E0.8 F12000
M107
"""
    sim = simulate_gcode_2d(bundle, params, gcode_text=prusa_gcode, smoother_x="smooth_mzv")
    assert "outer_wall" in sim.feature_stats
    assert "sparse_infill" in sim.feature_stats
    assert "bridge" in sim.feature_stats
    assert sim.m106_events == 2
    assert sim.outer_wall_max_err_um < 40.0
    assert sim.peak_iq_a < params.i_peak_max_a
    assert sim.peak_vq_v < params.v_bus_usable_v


@_REQUIRES_KALICO_AND_GCC
def test_sil_html_report_generation(tmp_path: pathlib.Path):
    """Virtual bench writes a valid self-contained HTML report with SVG plots and scorecard."""
    from printsim.sil import run_virtual_bench

    html_path = tmp_path / "sil_report.html"
    report = run_virtual_bench(
        spec_path=SPEC_PATH,
        kalico_repo=KALICO_REPO,
        frame_profile_override="extrusion_3030",
        report_html_path=html_path,
    )
    assert report.passed, [f"{s.name}: {s.summary}" for s in report.scenarios if not s.passed]
    assert html_path.is_file()

    content = html_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert content.count("<svg") >= 3
    # Zero external CDN dependencies (only the standard inline SVG XML namespace URI is allowed)
    stripped = content.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in stripped and "https://" not in stripped
    assert "<script" not in content
    for s in report.scenarios:
        assert s.name in content
    assert "Frame Mode Peak" in content
    assert "PASS" in content


@_REQUIRES_KALICO
def test_sil_2d_frame_mode_3030_beats_2020():
    """Stiff extrusion_3030 frame has lower 2nd-mode peak & 2D contour error than extrusion_2020."""
    from printsim.schema.printer import PrinterSpec
    from printsim.sil.gcode_2d import simulate_gcode_2d
    from printsim.sil.kalico_bridge import load_kalico_bundle
    from printsim.sil.plant import PlantParams

    bundle = load_kalico_bundle(KALICO_REPO)

    spec_2020 = PrinterSpec.from_yaml(SPEC_PATH)
    spec_2020.frame.profile = "extrusion_2020"
    p_2020 = PlantParams.from_printer_spec(spec_2020)

    spec_3030 = PrinterSpec.from_yaml(SPEC_PATH)
    spec_3030.frame.profile = "extrusion_3030"
    p_3030 = PlantParams.from_printer_spec(spec_3030)

    assert p_3030.frame_mode_freq_hz > p_2020.frame_mode_freq_hz

    sim_2020 = simulate_gcode_2d(bundle, p_2020, include_frame_mode=True)
    sim_3030 = simulate_gcode_2d(bundle, p_3030, include_frame_mode=True)
    sim_off = simulate_gcode_2d(bundle, p_2020, include_frame_mode=False)

    assert sim_off.frame_mode_peak_um == 0.0
    assert sim_2020.frame_mode_peak_um > 0.0
    assert sim_3030.frame_mode_peak_um < sim_2020.frame_mode_peak_um
    assert sim_3030.max_contour_err_um < sim_2020.max_contour_err_um
    assert sim_3030.rms_contour_err_um < sim_2020.rms_contour_err_um


@_REQUIRES_KALICO
def test_sil_2d_combined_fault_torture():
    """Combined-fault 2D torture run survives within contour & electrical/bus limits."""
    from printsim.schema.printer import PrinterSpec
    from printsim.sil.gcode_2d import simulate_gcode_2d
    from printsim.sil.kalico_bridge import load_kalico_bundle
    from printsim.sil.plant import FaultConfig, PlantParams

    spec = PrinterSpec.from_yaml(SPEC_PATH)
    spec.frame.profile = "extrusion_3030"
    params = PlantParams.from_printer_spec(spec)
    bundle = load_kalico_bundle(KALICO_REPO)

    cog_lut = bundle.tmc4671_ff_table.CoggingHarmonicLUT.from_harmonics(
        [(50, 0.0, 120.0)],
        rotation_distance_mm=params.rotation_distance_mm,
        gain=1.0,
    )
    sim = simulate_gcode_2d(
        bundle,
        params,
        faults=FaultConfig(
            df_frac=-0.05,
            rail_friction_n=2.5,
            hotspot_y_range_mm=(145.0, 155.0),
            hotspot_extra_n=2.0,
            cogging_50x_ma=120.0,
            awd_rear_bias_ma=40.0,
        ),
        include_frame_mode=True,
        cogging_lut_a=cog_lut,
        cogging_lut_b=cog_lut,
    )
    assert math.isfinite(sim.outer_wall_max_err_um)
    assert math.isfinite(sim.frame_mode_peak_um) and sim.frame_mode_peak_um > 0.0
    assert sim.outer_wall_max_err_um < 55.0
    assert sim.peak_iq_a < params.i_peak_max_a
    assert sim.peak_vq_v < params.v_bus_usable_v
    assert "frame_mode_peak_um" in sim.summary_metrics()

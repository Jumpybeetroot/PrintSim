"""Tests for Kalico Motion-Planner A/B SIL Bench, Lagged MPC Lookahead, Belt Stress & Fleet."""

from __future__ import annotations

import math
import pathlib

import pytest

from printsim.schema.printer import PrinterSpec
from printsim.sil.kalico_extruder_mpc import (
    is_kalico_extruder_available,
    run_mpc_lookahead_ab_bench,
)
from printsim.sil.klippy_batch import generate_dual_ouroboros_batch_cfg, is_klippy_batch_available
from printsim.sil.planner_ab_bench import (
    build_planner_torture_corpus,
    run_planner_ab_bench,
    run_planner_fleet_stress,
)
from printsim.sil.planner_crosscheck import (
    PlannerCrossCheckConfig,
    generate_planner_batch_cfg,
    run_kalico_sil_planner_replay,
    verify_planner_numerics,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "docs" / "dual_ouroboros_reference_spec.yaml"
KALICO_REPO = REPO_ROOT.parent / "kalico"

_REQUIRES_KLIPPY = pytest.mark.skipif(
    not is_klippy_batch_available(KALICO_REPO),
    reason="Requires readable local sibling Kalico repo with klippy.py",
)

_REQUIRES_KALICO_EXT = pytest.mark.skipif(
    not is_kalico_extruder_available(KALICO_REPO),
    reason="Requires readable local sibling Kalico repo (kin_extruder.c, control_mpc.py) and gcc",
)


def test_torture_corpus_and_extended_batch_cfg_generation():
    """Torture corpus builds all 4 jobs and batch cfg emits all Workstreams 1-3 options cleanly."""
    corpus = build_planner_torture_corpus()
    ids = [j.job_id for j in corpus]
    assert ids == [
        "mixed_geometry_shell",
        "arachne_thin_wall",
        "bed_mesh_zhop_layer",
        "multi_feature_crossfade_layer",
    ]
    for job in corpus:
        assert len(job.reference_xy_mm) >= 3
        assert "SET_KINEMATIC_POSITION" in job.gcode_text
        assert "M400" in job.gcode_text

    cfg = generate_dual_ouroboros_batch_cfg(
        accel_envelope="box",
        max_motor_x_accel_mm_s2=85_000.0,
        max_motor_y_accel_mm_s2=85_000.0,
        preserve_xy_scv=True,
        curve_junction_deviation_mm=0.025,
        curve_accel_ratio=0.45,
        curve_max_angle_deg=45.0,
        enable_gcode_arcs=True,
        arc_tolerance_mm=0.010,
        input_shaper_blend_time_s=0.040,
        feature_shaper_blend_time_s=0.040,
        filament_lookahead_time_s=0.25,
        instantaneous_width_change_velocity_mm_s=4.0,
        max_extrude_flow_mm3_s=50.0,
    )
    for expected in (
        "accel_envelope: box",
        "max_motor_x_accel: 85000.0",
        "preserve_xy_scv: true",
        "curve_junction_deviation: 0.02500",
        "arc_tolerance: 0.01000",
        "blend_time: 0.0400",
        "shaper_blend_time: 0.0400",
        "filament_lookahead_time: 0.2500",
        "instantaneous_width_change_velocity: 4.0000",
        "max_extrude_flow: 50.000",
    ):
        assert expected in cfg


@_REQUIRES_KALICO_EXT
def test_lagged_hotend_mpc_lookahead_reduces_droop_and_overshoot():
    """Real ControlMPC filament_lookahead_time beats baseline on lagged hotend with finite lookahead."""
    res = run_mpc_lookahead_ab_bench(KALICO_REPO)
    assert res.passed, f"Lagged MPC lookahead A/B failed: {res.to_dict()}"
    assert res.lookahead_droop_c < res.baseline_droop_c
    assert res.lookahead_overshoot_c < res.baseline_overshoot_c
    assert res.droop_reduction_pct >= 15.0
    assert res.overshoot_reduction_pct >= 15.0
    assert abs(res.lookahead_steady_state_bias_c) < 0.15
    assert res.lookahead_viscosity_surge_pct < res.baseline_viscosity_surge_pct


@_REQUIRES_KLIPPY
def test_planner_ab_bench_wire_to_plant_belt_stress_and_html(tmp_path):
    """End-to-end real klippy.py A/B torture bench + nonlinear belt stress + HTML report."""
    html_out = tmp_path / "planner_ab.html"
    report = run_planner_ab_bench(
        SPEC_PATH,
        KALICO_REPO,
        include_belt_stress=True,
        include_fleet_stress=False,
        include_mpc_lookahead=True,
        dt_plant_s=1.0 / 5_000.0,
        report_html_path=html_out,
    )
    assert html_out.is_file()
    assert "Kalico Motion-Planner A/B SIL Bench" in html_out.read_text(encoding="utf-8")

    # Verify every torture job passed step-timing, sync, flow cap, and finite geometry
    by_id = {j.job_id: j for j in report.jobs}
    assert set(by_id.keys()) == {
        "mixed_geometry_shell",
        "arachne_thin_wall",
        "bed_mesh_zhop_layer",
        "multi_feature_crossfade_layer",
    }
    for j in report.jobs:
        assert j.passed, f"Job {j.job_id} failed: {j.to_dict()}"
        assert j.tuned.step_timing_ok
        assert j.tuned.corexy_sync_ok
        assert j.tuned.missed_steps == 0

    # Mixed geometry shell & multi-feature crossfade must both finish faster!
    assert by_id["mixed_geometry_shell"].time_saved_pct > 5.0
    assert by_id["multi_feature_crossfade_layer"].time_saved_pct > 5.0
    # Arachne high-flow burst must respect max_extrude_flow cap!
    assert by_id["arachne_thin_wall"].flow_cap_respected
    assert by_id["arachne_thin_wall"].tuned.peak_flow_mm3_s < by_id["arachne_thin_wall"].baseline.peak_flow_mm3_s

    # Nonlinear per-span belt + yaw-racking checks: zero slack & zero tooth jump
    assert len(report.belt_stress) == 3
    for b in report.belt_stress:
        assert b.passed, f"Belt stress {b.label} failed: {b.to_dict()}"
        assert not b.any_slack
        assert not b.any_tooth_jump

    assert report.mpc_lookahead is not None and report.mpc_lookahead.passed
    assert report.passed


@_REQUIRES_KLIPPY
def test_planner_crosscheck_quadrature_with_box_curve_jd_and_flow_cap():
    """Real Kalico SIL batch capture with box+curve_jd+arc_tolerance+flow_cap passes quadrature."""
    spec = PrinterSpec.from_yaml(SPEC_PATH)
    cfg = PlannerCrossCheckConfig(
        kinematics_type="limited_corexy",
        minimum_cruise_ratio=0.15,
        accel_envelope="box",
        max_x_accel_mm_s2=45_000.0,
        max_y_accel_mm_s2=32_000.0,
        max_motor_x_accel_mm_s2=75_000.0,
        max_motor_y_accel_mm_s2=75_000.0,
        preserve_xy_scv=True,
        curve_junction_deviation_mm=0.025,
        curve_accel_ratio=0.45,
        arc_tolerance_mm=0.010,
        instantaneous_width_change_velocity_mm_s=4.0,
        max_extrude_flow_mm3_s=50.0,
        kalico_repo=KALICO_REPO,
    )
    cfg_txt = generate_planner_batch_cfg(spec.kinematics, cfg)
    assert "kinematics: limited_corexy" in cfg_txt
    assert "accel_envelope: box" in cfg_txt
    assert "curve_junction_deviation:" in cfg_txt
    assert "max_extrude_flow:" in cfg_txt

    corpus = {j.job_id: j for j in build_planner_torture_corpus()}
    # Strip SET_PRINT_FEATURE & replace SET_KINEMATIC_POSITION with G28 for minimal cfg
    body_lines = []
    for ln in corpus["arachne_thin_wall"].gcode_text.splitlines():
        if ln.startswith("SET_PRINT_FEATURE"):
            continue
        if ln.startswith("SET_KINEMATIC_POSITION"):
            body_lines.append("G28")
            body_lines.append("G0 X100.000 Y130.000 Z0.200 F30000")
            continue
        body_lines.append(ln)
    gcode = "\n".join(body_lines) + "\n"
    records, _ver, wire_sum = run_kalico_sil_planner_replay(gcode, spec.kinematics, cfg, KALICO_REPO)
    assert len(records) >= 20
    assert wire_sum is not None and wire_sum.passed
    num = verify_planner_numerics(
        records,
        max_extrude_flow_mm3_s=50.0,
        filament_diameter_mm=1.75,
    )
    assert num.passed, f"Quadrature check failed: {num.to_dict()}"
    assert num.max_flow_overshoot_mm3_s <= 0.05


@_REQUIRES_KLIPPY
def test_planner_4_printer_fleet_stress_zero_missed_steps():
    """Real klippy.py tuned stack passes across all 4 CoreXY fleet printers (stepper + FOC, ±5%)."""
    fleet = run_planner_fleet_stress(KALICO_REPO, printsim_root=REPO_ROOT)
    assert len(fleet) == 4
    for f in fleet:
        assert f.passed, f"Fleet printer {f.printer_name} failed: {f.to_dict()}"
        assert not f.missed_steps_detected
        assert f.time_saved_pct > 0.0
        assert math.isfinite(f.tuned_mistuned_worst_err_um)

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
from printsim.sil.plant import PlantParams
from printsim.sil.planner_ab_bench import (
    _build_4b_cfg_triplet,
    _build_4d_cfg_triplet,
    _build_5a_cfg_pair,
    _build_5a_lowfreq_2wd_cfg_pair,
    _build_5c_foc_cfg_quad,
    _build_5c_lowfreq_2wd_cfg_quad,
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
    """Torture corpus builds all 8 jobs (Workstreams 1-4D + Track 5A/5C) and batch cfgs emit all options cleanly."""
    corpus = build_planner_torture_corpus()
    ids = [j.job_id for j in corpus]
    assert ids == [
        "mixed_geometry_shell",
        "arachne_thin_wall",
        "bed_mesh_zhop_layer",
        "multi_feature_crossfade_layer",
        "blended_retract_ramp_seams",
        "high_speed_taper_asymmetric_brake",
        "shaped_corner_precision_pareto",
        "track5c_arc_pre_expand_holes",
        "scurve_c2_corner_spline_pareto",
        "state_shape_full_stack_pareto",
    ]
    by_id = {j.job_id: j for j in corpus}
    for job in corpus:
        assert len(job.reference_xy_mm) >= 3
        assert "SET_KINEMATIC_POSITION" in job.gcode_text
        assert "M400" in job.gcode_text
    assert "G10" in by_id["blended_retract_ramp_seams"].gcode_text
    assert "G11" in by_id["blended_retract_ramp_seams"].gcode_text
    assert "F57000" in by_id["high_speed_taper_asymmetric_brake"].gcode_text

    # Workstream 4B triplet: strict 0.4mm nozzle (no max_extrude_cross_section override) + ramp/spiral
    params = PlantParams.from_printer_spec(PrinterSpec.from_yaml(SPEC_PATH))
    cfg_4b_lin, cfg_4b_ramp, cfg_4b_spiral = _build_4b_cfg_triplet(params)
    for cfg_4b in (cfg_4b_lin, cfg_4b_ramp, cfg_4b_spiral):
        assert "max_extrude_cross_section:" not in cfg_4b
        assert "nozzle_diameter: 0.400" in cfg_4b
        assert "max_extrude_flow: 50.000" in cfg_4b
        assert "[firmware_retraction]" in cfg_4b
    assert "z_hop_type: linear" in cfg_4b_lin
    assert "z_hop_type: ramp" in cfg_4b_ramp
    assert "retract_blend_dist: 2.00" in cfg_4b_ramp
    assert "z_hop_type: spiral" in cfg_4b_spiral
    assert "z_hop_spiral_radius: 0.4" in cfg_4b_spiral

    # Workstream 4D triplet: flat high, 4D taper + asymmetric brake, flat throttled
    cfg_4d_high, cfg_4d_taper, cfg_4d_low = _build_4d_cfg_triplet(params)
    assert "max_velocity: 950.0" in cfg_4d_high
    assert "decel_accel_ratio: 1.35" in cfg_4d_taper
    assert "max_decel: 95000.0" in cfg_4d_taper
    assert "accel_taper_start_velocity: 350.0" in cfg_4d_taper
    assert "accel_taper_end_velocity: 950.0" in cfg_4d_taper
    assert "accel_taper_min_ratio: 0.45" in cfg_4d_taper
    assert "accel_taper_segments: 6" in cfg_4d_taper
    assert "max_x_accel: 35000.0" in cfg_4d_low

    # Track 5A pairs: FOC and low-freq 2WD open-loop stepper
    cfg_5a_base, cfg_5a_tuned = _build_5a_cfg_pair(params)
    assert "shaped_corner_deviation:" not in cfg_5a_base
    assert "shaped_corner_deviation: 0.0300" in cfg_5a_tuned
    assert "shaped_corner_min_accel_ratio: 0.400" in cfg_5a_tuned
    assert "shaped_corner_motor_accel_ratio: 0.600" in cfg_5a_tuned

    cfg_5a_2wd_base, cfg_5a_2wd_tuned = _build_5a_lowfreq_2wd_cfg_pair()
    assert "shaped_corner_deviation:" not in cfg_5a_2wd_base
    assert "shaped_corner_deviation: 0.0350" in cfg_5a_2wd_tuned
    assert "shaped_corner_min_accel_ratio: 0.500" in cfg_5a_2wd_tuned
    assert "shaper_type_y: ei" in cfg_5a_2wd_tuned

    # Track 5C quads: FOC and low-freq 2WD open-loop stepper
    cfg_5c_base, cfg_5c_tuned, cfg_5c_naive, cfg_5c_slow5a = _build_5c_foc_cfg_quad(params)
    assert "shaper_pre_expand:" not in cfg_5c_base
    assert "shaper_pre_expand: True" in cfg_5c_tuned
    assert "shaper_pre_expand_include_belt: True" in cfg_5c_tuned
    assert "shaper_pre_expand_include_belt: False" in cfg_5c_naive
    assert "shaped_corner_deviation: 0.025" in cfg_5c_slow5a

    cfg_5c_2wd_base, cfg_5c_2wd_tuned, cfg_5c_2wd_naive, cfg_5c_2wd_slow5a = (
        _build_5c_lowfreq_2wd_cfg_quad()
    )
    assert "shaper_pre_expand:" not in cfg_5c_2wd_base
    assert "shaper_pre_expand_include_belt: True" in cfg_5c_2wd_tuned
    assert "shaper_pre_expand_include_belt: False" in cfg_5c_2wd_naive
    assert "shaped_corner_deviation: 0.025" in cfg_5c_2wd_slow5a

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
        report_html_path=html_out,
    )
    # Sub-micron comparisons need the production 25 kHz motor loop. The
    # separate four-printer stress screen still exercises 5 kHz replay.
    assert report.to_dict()["corpus_dt_s"] == pytest.approx(1.0 / 25_000)
    assert html_out.is_file()
    html_text = html_out.read_text(encoding="utf-8")
    assert "Kalico Motion-Planner A/B SIL Bench" in html_text
    assert "Workstream 4B, 4D &amp; Track 5A/5C Pareto Verification" in html_text
    assert "40 µs" in html_text
    assert "Track 5A" in html_text
    assert "Track 5C" in html_text

    # Verify every torture job passed step-timing, sync, flow cap, and finite geometry
    by_id = {j.job_id: j for j in report.jobs}
    assert set(by_id.keys()) == {
        "mixed_geometry_shell",
        "arachne_thin_wall",
        "bed_mesh_zhop_layer",
        "multi_feature_crossfade_layer",
        "blended_retract_ramp_seams",
        "high_speed_taper_asymmetric_brake",
        "shaped_corner_precision_pareto",
        "track5c_arc_pre_expand_holes",
        "scurve_c2_corner_spline_pareto",
        "state_shape_full_stack_pareto",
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

    # Workstream 4B: blended retract + ramp Z-hop cuts duration >= 5%, no contour regression, spiral passes
    j_4b = by_id["blended_retract_ramp_seams"]
    assert j_4b.time_saved_pct >= 5.0
    assert j_4b.geom_err_delta_um <= 15.0
    assert j_4b.flow_cap_respected
    assert j_4b.extra_checks["strict_nozzle_cross_section_enforced"] is True
    assert j_4b.extra_checks["spiral_passed"] is True
    assert j_4b.extra_checks["spiral_missed_steps"] == 0

    # Workstream 4D: 950 mm/s taper + asymmetric braking cuts peak Vq vs flat high, faster than throttled
    j_4d = by_id["high_speed_taper_asymmetric_brake"]
    ec_4d = j_4d.extra_checks
    assert ec_4d["taper_4d_vq_v"] < ec_4d["flat_high_vq_v"]
    assert j_4d.tuned.job_duration_s < ec_4d["flat_throttled_duration_s"]
    assert ec_4d["open_loop_stepper_passed"] is True
    assert ec_4d["open_loop_stepper_missed_steps"] is False

    # Track 5A: shaped_corner reduces FOC stray/missed without ringing regression
    # and cuts low-freq 2WD R=1.5 mm circle shrinkage with zero missed steps
    j_5a = by_id["shaped_corner_precision_pareto"]
    ec_5a = j_5a.extra_checks
    assert ec_5a["foc_tuned_stray_um"] < ec_5a["foc_baseline_stray_um"]
    assert ec_5a["foc_tuned_missed_um"] < ec_5a["foc_baseline_missed_um"]
    assert j_5a.tuned.ringing_tail_um <= j_5a.baseline.ringing_tail_um + 5.0
    assert ec_5a["lowfreq_2wd_tuned_circle_shrinkage_um"] < ec_5a["lowfreq_2wd_baseline_circle_shrinkage_um"]
    assert ec_5a["lowfreq_2wd_circle_shrinkage_reduction_pct"] >= 20.0
    assert ec_5a["lowfreq_2wd_stepper_passed"] is True
    assert ec_5a["lowfreq_2wd_stepper_missed_steps"] is False

    # Track 5C: shaper_pre_expand (net toolhead) cuts R=1.5mm hole error on FOC+FF and 2WD stepper
    # while beating Track 5A slowdown speed and rejecting naive motor-only overshoot
    j_5c = by_id["track5c_arc_pre_expand_holes"]
    ec_5c = j_5c.extra_checks
    assert ec_5c["foc_tuned_max_dr_um"] < ec_5c["foc_base_max_dr_um"]
    assert ec_5c["foc_naive_mean_dr_um"] > 0.0
    assert ec_5c["foc_speedup_vs_5a_slowdown"] >= 1.10
    assert ec_5c["twd_max_dr_reduction_pct"] >= 25.0
    assert ec_5c["twd_mean_dr_reduction_pct"] >= 60.0
    assert ec_5c["twd_naive_mean_dr_um"] > 0.0
    assert ec_5c["twd_speedup_vs_5a_slowdown"] >= 1.30
    assert ec_5c["twd_stepper_passed"] is True
    assert ec_5c["twd_stepper_missed_steps"] is False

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

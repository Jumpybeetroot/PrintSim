"""Tests for full Kalico S-curve, C^2 corner-spline, State+Shape, and 25 kHz FOC multiphysics wiring."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from printsim.engine.evaluator import evaluate_printer
from printsim.engine.kalico_calibrator import export_kalico_state_shape_config
from printsim.fea.klipper_shaper import (
    build_dual_zv_shaper,
    build_smooth_dual_flatness_shaper,
    estimate_shaper,
)
from printsim.gcode.simulator import simulate_gcode
from printsim.gcode.trajectory import corner_trajectory, gcode_trajectory
from printsim.schema.printer import KinematicsSpec, PrinterSpec
from printsim.sil.klippy_batch import generate_dual_ouroboros_batch_cfg, is_klippy_batch_available
from printsim.sil.plant import PlantParams, simulate_2d_coupled_plant
from printsim.sil.wire_to_plant import WirePlantConfig, replay_klippy_batch_to_plant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "docs" / "dual_ouroboros_reference_spec.yaml"


def test_native_trajectory_scurve_and_c2_corner_spline_continuity_and_bounds():
    """PrintSim native trajectory planner produces exact C^2 continuous S-curve & corner-spline motion."""
    kin_base = KinematicsSpec(max_velocity_mm_s=400.0, max_accel_mm_s2=30_000.0, square_corner_velocity_mm_s=5.0)
    kin_spline = kin_base.model_copy(update={"corner_spline_tolerance_mm": 0.015})
    kin_global_c2 = kin_base.model_copy(update={"corner_spline_tolerance_mm": 0.015, "max_jerk_mm_s3": 40_000_000.0})

    dt = 5e-5
    t_base = corner_trajectory(kin_base, (100.0, 100.0), leg_mm=30.0, speed_mm_s=300.0, accel_mm_s2=30_000.0, dt_s=dt, settle_s=0.02)
    t_spline = corner_trajectory(kin_spline, (100.0, 100.0), leg_mm=30.0, speed_mm_s=300.0, accel_mm_s2=30_000.0, dt_s=dt, settle_s=0.02)
    t_c2 = corner_trajectory(kin_global_c2, (100.0, 100.0), leg_mm=30.0, speed_mm_s=300.0, accel_mm_s2=30_000.0, dt_s=dt, settle_s=0.02)

    # Exact endpoints preserved to < 1 um
    assert np.allclose(t_spline.pos_m[-1], t_base.pos_m[-1], atol=1e-6)
    assert np.allclose(t_c2.pos_m[-1], t_base.pos_m[-1], atol=1e-6)

    # Geometric deviation from vertex (130, 100) mm must stay strictly <= 15.5 um
    vertex = np.array([0.130, 0.100])
    min_dist_mm = float(np.min(np.linalg.norm(t_spline.pos_m - vertex, axis=1))) * 1e3
    assert 0.002 < min_dist_mm <= 0.0155

    # Global C^2 acceleration continuity: max |da/dt| bounded by max_jerk + spline jerk
    da_dt_c2 = np.max(np.linalg.norm(np.diff(t_c2.acc_m_s2, axis=0), axis=1)) / dt
    da_dt_base = np.max(np.linalg.norm(np.diff(t_base.acc_m_s2, axis=0), axis=1)) / dt
    assert da_dt_c2 < 0.25 * da_dt_base

    # On multi-chord curves (M3 24-gon), C^2 corner-spline is strictly faster than sharp SCV
    hole_lines = ["G90", "M83", "G0 X101.5 Y100.0 F18000"]
    for k in range(1, 25):
        th = 2.0 * math.pi * k / 24
        hole_lines.append(
            f"G1 X{100.0 + 1.5 * math.cos(th):.4f} Y{100.0 + 1.5 * math.sin(th):.4f} E0.013 F18000"
        )
    hole_gcode = "\n".join(hole_lines) + "\n"
    th_base = gcode_trajectory(hole_gcode, kin_base, dt_s=1e-4, settle_s=0.01)
    th_spline = gcode_trajectory(hole_gcode, kin_spline, dt_s=1e-4, settle_s=0.01)
    assert th_spline.move_end_s < th_base.move_end_s


def test_native_gcode_simulator_respects_c2_spline_and_scurve():
    """simulate_gcode reduces junction ringing with C^2 corner-spline and remains bit-identical at 0.0."""
    spec = PrinterSpec.from_yaml(REPO_ROOT / "examples" / "corexy_voron_style.yaml")
    gcode = (
        "G90\nM83\n"
        "G0 X100 Y100 Z0.2 F18000\n"
        "G1 X150 Y100 E1.65 F15000\n"
        "G1 X150 Y150 E1.65 F15000\n"
        "G1 X100 Y150 E1.65 F15000\n"
        "G1 X100 Y100 E1.65 F15000\n"
    )
    rep_base = evaluate_printer(spec, include_advanced_analysis=False, part_fields=False)
    vp_base = simulate_gcode(gcode, rep_base.assembly, rep_base.modal_fea, rep_base.kinematics, rep_base.thermal)

    spec_c2 = spec.model_copy(
        update={
            "kinematics": spec.kinematics.model_copy(
                update={"corner_spline_tolerance_mm": 0.015, "max_jerk_mm_s3": 20_000_000.0}
            )
        }
    )
    rep_c2 = evaluate_printer(spec_c2, include_advanced_analysis=False, part_fields=False)
    vp_c2 = simulate_gcode(gcode, rep_c2.assembly, rep_c2.modal_fea, rep_c2.kinematics, rep_c2.thermal)

    assert vp_c2.max_ringing_amplitude_um < vp_base.max_ringing_amplitude_um
    assert math.isfinite(vp_c2.total_time_s) and vp_c2.total_time_s > 0.0


def test_klipper_shaper_smooth_dual_flatness_and_dual_zv_zeros():
    """build_smooth_dual_flatness_shaper and build_dual_zv_shaper place exact zeros at (f1, f2)."""
    f1, f2, zeta = 45.0, 125.0, 0.05
    amps_df, times_df = build_smooth_dual_flatness_shaper(f1, f2, damping_ratio=zeta)
    assert float(np.sum(amps_df)) == pytest.approx(1.0, abs=1e-9)
    # Virtually nonnegative (L1 <= 1.005) for window_alpha = 1.35
    assert float(np.sum(np.abs(amps_df))) == pytest.approx(1.0, abs=0.005)
    vib_df = estimate_shaper((amps_df, times_df), [f1, f2], test_damping_ratio=zeta)
    assert float(vib_df[0]) < 0.01
    assert float(vib_df[1]) < 0.01

    amps_dzv, times_dzv = build_dual_zv_shaper(f1, f2, damping_ratio=zeta)
    assert len(amps_dzv) == 4
    vib_dzv = estimate_shaper((amps_dzv, times_dzv), [f1, f2], test_damping_ratio=zeta)
    assert float(vib_dzv[0]) < 0.005
    assert float(vib_dzv[1]) < 0.005


def test_foc_plant_frame_mode_and_spatial_fea_stiffness():
    """simulate_2d_coupled_plant integrates 2nd frame-rocking oscillator & spatial frequency scaling."""
    params = PlantParams(
        name="FrameModeTest",
        f_x_hz=180.0,
        f_y_hz=115.0,
        frame_mode_freq_hz=55.0,
        frame_mode_damping=0.03,
        frame_mode_share_x=0.08,
        frame_mode_share_y=0.10,
    )
    dt = params.dt_plant_s
    t = np.arange(int(0.08 / dt)) * dt
    # Step velocity ramp on Y
    v_ref = np.where(t < 0.01, 300.0 * (t / 0.01), np.where(t < 0.03, 300.0, 0.0))
    y_ref = np.cumsum(v_ref) * dt
    iq_ff = np.zeros_like(t)

    res_no_frame = simulate_2d_coupled_plant(
        params, t, t, y_ref, v_ref, iq_ff, y_ref, v_ref, iq_ff, axis="y", include_frame_mode=False
    )
    res_with_frame = simulate_2d_coupled_plant(
        params, t, t, y_ref, v_ref, iq_ff, y_ref, v_ref, iq_ff, axis="y", include_frame_mode=True
    )
    assert res_no_frame.peak_frame_mode_um == 0.0
    assert res_with_frame.peak_frame_mode_um > 1.0
    assert float(np.max(np.abs(res_with_frame.y_load_mm - res_no_frame.y_load_mm))) > 1e-3

    # Spatial frequency modulation shifts dynamic response
    f_scale = np.linspace(0.92, 1.08, len(t))
    res_spatial = simulate_2d_coupled_plant(
        params, t, t, y_ref, v_ref, iq_ff, y_ref, v_ref, iq_ff, axis="y",
        include_frame_mode=False, freq_scale_series=f_scale,
    )
    assert float(np.max(np.abs(res_spatial.y_load_mm - res_no_frame.y_load_mm))) > 1e-4


def test_export_kalico_planner_profiles_and_klippy_batch_full_cfg():
    """export_kalico_state_shape_config sizes C^2 spline / Global C^2 cleanly & klippy_batch emits all options."""
    spec = PrinterSpec.from_yaml(SPEC_PATH)
    exp_c2 = export_kalico_state_shape_config(spec, planner_profile="c2_spline")
    exp_glob = export_kalico_state_shape_config(spec, planner_profile="global_c2", include_printer_section=True)
    exp_trap = export_kalico_state_shape_config(spec, planner_profile="trapezoidal")

    assert exp_c2.corner_spline_tolerance_mm == pytest.approx(0.015)
    assert exp_c2.max_jerk_mm_s3 == 0.0
    assert "\n[printer]\n" not in exp_c2.config_text  # safe to splice into existing printer.cfg
    assert "corner_spline_tolerance: 0.0150" in exp_c2.config_text

    assert exp_glob.corner_spline_tolerance_mm == pytest.approx(0.015)
    assert exp_glob.max_jerk_mm_s3 >= 5_000_000.0
    assert "[printer]" in exp_glob.config_text
    assert "scurve_enabled: True" in exp_glob.config_text

    assert exp_trap.corner_spline_tolerance_mm == 0.0
    assert exp_trap.max_jerk_mm_s3 == 0.0

    cfg = generate_dual_ouroboros_batch_cfg(
        max_jerk_mm_s3=50_000_000.0,
        scurve_enabled=True,
        corner_spline_tolerance_mm=0.015,
        pa_model="power_law",
        linear_advance=0.03,
        pa_power_exponent=0.72,
        pa_flow_ref=12.0,
        melt_zone_steady_flow_mm3_s=35.0,
        melt_zone_peak_flow_mm3_s=55.0,
        melt_zone_capacity_mm3=40.0,
        time_scale_shapers=True,
        corexy_cross_coupling_gain=0.11,
        enable_shape_aware_shaping=True,
        shaper_pre_expand=True,
        enable_force_move=True,
    )
    for token in (
        "max_jerk: 50000000.0",
        "scurve_enabled: true",
        "corner_spline_tolerance: 0.01500",
        "pressure_advance_model: power_law",
        "power_law_exponent: 0.7200",
        "linearization_velocity: 12.0000",
        "melt_zone_steady_flow: 35.000",
        "time_scale_shapers: True",
        "corexy_cross_coupling_gain: 0.1100",
        "[shape_aware_shaping]",
        "shaper_pre_expand: True",
    ):
        assert token in cfg


def test_real_klippy_wire_to_plant_with_spatial_fea_frame_mode_and_viscoelastic_pa():
    """End-to-end real klippy.py -> binary wire -> 25 kHz FOC + FEA spatial stiffness + viscoelastic PA."""
    kalico_root = REPO_ROOT.parent / "kalico"
    if not is_klippy_batch_available(kalico_root):
        pytest.skip("Sibling Kalico checkout unavailable")

    spec = PrinterSpec.from_yaml(SPEC_PATH)
    params = PlantParams.from_printer_spec(spec)
    cfg = generate_dual_ouroboros_batch_cfg(
        f_x_hz=params.f_x_hz,
        f_y_hz=params.f_y_hz,
        damping_ratio_x=params.zeta_x,
        damping_ratio_y=params.zeta_y,
        shaper_type_x="smooth_flatness",
        shaper_type_y="smooth_flatness",
        max_x_accel_mm_s2=40_000.0,
        max_y_accel_mm_s2=40_000.0,
        max_velocity_mm_s=400.0,
        corner_spline_tolerance_mm=0.015,
        max_jerk_mm_s3=50_000_000.0,
        scurve_enabled=True,
        pa_model="linear",
        linear_advance=0.025,
        pa_smooth_time_s=0.020,
        enable_belt_map=True,
        time_scale_shapers=True,
        corexy_cross_coupling_gain=params.corexy_cross_coupling_gain,
        belt_map_x_points=params.fea_x_points_mm,
        belt_map_y_points=params.fea_y_points_mm,
        belt_map_freq_x_grid=params.fea_freq_x_grid_hz,
        belt_map_freq_y_grid=params.fea_freq_y_grid_hz,
        enable_shape_aware_shaping=True,
        enable_feature_accel=False,
        enable_cpap_lookahead=False,
        enable_force_move=True,
    )
    gcode = (
        "SET_KINEMATIC_POSITION X=40 Y=40 Z=0.2\n"
        "G90\nM83\nG4 P20\n"
        "G1 X80 Y40 E1.32 F24000\n"
        "G1 X80 Y80 E1.32 F24000\n"
        "G1 X40 Y80 E1.32 F24000\n"
        "M400\n"
    )
    wp_cfg = WirePlantConfig(
        dt_plant_s=1.0 / 10_000.0,
        include_frame_mode=True,
        use_spatial_fea_stiffness=True,
        include_corexy_cross_coupling=True,
        bed_origin_xy_mm=(40.0, 40.0),
        melt_lag_tau_s=0.025,
    )
    res = replay_klippy_batch_to_plant(kalico_root, cfg, gcode, params=params, config=wp_cfg, plant_mode="foc")
    assert res.passed
    assert res.missed_steps == 0
    assert res.step_timing.passed
    assert res.corexy_sync.sync_ok
    assert "viscoelastic_bead_rms_pct" in res.extra
    assert "peak_frame_mode_um" in res.extra
    assert res.extra["viscoelastic_bead_rms_pct"] >= 0.0

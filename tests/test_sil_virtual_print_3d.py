"""Tests for 3D Deposited-Bead Virtual Print Engine, Automated Virtual Metrology & SIL Replay Bundles."""

from __future__ import annotations

import base64
import json
import math
import pathlib
import struct

import numpy as np
import pytest

from printsim.schema import PrinterSpec
from printsim.sil.digital_twin import DigitalTwinConfig, simulate_digital_twin
from printsim.sil.gcode_2d import BUILTIN_2D_TEST_GCODE, FeatureStats, Move2D, Sim2DResult
from printsim.sil.plant import FaultConfig, PlantParams
from printsim.sil.replay_bundle import (
    TIMELINE_CHANNELS,
    FaultScheduleEvent,
    ReplayTimeline,
    ReplayTolerances,
    build_replay_bundle,
    build_replay_bundle_from_sim2d,
    build_replay_bundle_from_wire,
    diff_replay_bundles,
    fault_schedule_from_fault_config,
    load_replay_bundle,
    save_replay_bundle,
    verify_replay_bundle,
)
from printsim.sil.virtual_print_3d import (
    DEFECT_CHANNEL_NAMES,
    MetrologyThresholds,
    VirtualPrint3DConfig,
    build_virtual_print_3d_from_sim2d,
    build_virtual_print_3d_from_trajectory,
    build_virtual_print_3d_from_wire,
    export_bead_mesh_ply,
    export_bead_mesh_stl,
    generate_calibration_coupon_trajectory,
)
from printsim.sil.wire_to_plant import (
    CoreXYSyncReport,
    StepTimingAudit,
    ThermalCpapResponse,
    TmcFfSummary,
    WireToPlantResult,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_sim_2d(*, err_scale: float = 1.0) -> tuple[Sim2DResult, PlantParams]:
    """Deterministic self-contained 2D SIL result with outer_wall, sparse_infill, bridge & travel."""
    params = PlantParams(name="Dual-Ouroboros-Track4")
    dt = 1.0 / 5000.0
    lead_s = 0.015
    pad_s = 0.025

    raw_segments = [
        (140.0, 140.0, 160.0, 140.0, 250.0, 0.80, "outer_wall", 40000.0, False),
        (160.0, 140.0, 160.0, 160.0, 250.0, 0.80, "outer_wall", 35000.0, False),
        (160.0, 160.0, 140.0, 160.0, 250.0, 0.80, "outer_wall", 40000.0, False),
        (140.0, 160.0, 140.0, 140.0, 250.0, 0.80, "outer_wall", 35000.0, False),
        (140.0, 140.0, 172.0, 140.0, 420.0, 1.92, "sparse_infill", 60000.0, False),
        (172.0, 140.0, 140.0, 150.0, 400.0, 0.0, "travel", 70000.0, True),
        (140.0, 150.0, 162.0, 150.0, 200.0, 0.88, "bridge", 35000.0, False),
    ]

    moves: list[Move2D] = []
    t_cursor = 0.0
    for x0, y0, x1, y1, feed, de, feat, acc, is_tr in raw_segments:
        length = math.hypot(x1 - x0, y1 - y0)
        ux = (x1 - x0) / length
        uy = (y1 - y0) / length
        vs = 5.0
        ve = 5.0
        vc = min(feed, math.sqrt(0.5 * (vs * vs + ve * ve) + acc * length))
        ta = max(0.0, (vc - vs) / acc)
        td = max(0.0, (vc - ve) / acc)
        tc = max(0.0, length - 0.5 * (vs + vc) * ta - 0.5 * (vc + ve) * td) / max(vc, 1e-9)
        m = Move2D(
            x0_mm=x0,
            y0_mm=y0,
            x1_mm=x1,
            y1_mm=y1,
            feed_mm_s=feed,
            de_mm=de,
            feature=feat,
            is_travel=is_tr,
            length_mm=length,
            ux=ux,
            uy=uy,
            accel_mm_s2=acc,
            scv_mm_s=5.0,
            v_cruise_mm_s=vc,
            v_start_mm_s=vs,
            v_end_mm_s=ve,
            t_acc_s=ta,
            t_cruise_s=tc,
            t_dec_s=td,
            t_start_s=t_cursor,
            t_end_s=t_cursor + ta + tc + td,
        )
        t_cursor = m.t_end_s
        moves.append(m)

    t_total = lead_s + t_cursor + pad_s
    n = int(round(t_total / dt)) + 1
    t = np.arange(n, dtype=float) * dt
    x_cmd = np.full(n, moves[0].x0_mm, dtype=float)
    y_cmd = np.full(n, moves[0].y0_mm, dtype=float)
    feat_names = sorted({m.feature for m in moves})
    f2i = {f: i for i, f in enumerate(feat_names)}
    feat_idx = np.full(n, f2i[moves[0].feature], dtype=np.int32)

    for m in moves:
        t0 = lead_s + m.t_start_s
        t1 = lead_s + m.t_end_s
        i0 = max(0, int(math.floor(t0 / dt)))
        i1 = min(n, int(math.ceil(t1 / dt)) + 1)
        tm = t[i0:i1] - t0
        ta, tc, td = m.t_acc_s, m.t_cruise_s, m.t_dec_s
        t_dur = ta + tc + td
        d_acc = m.v_start_mm_s * ta + 0.5 * m.accel_mm_s2 * ta * ta
        d_cr = m.v_cruise_mm_s * tc
        s = np.zeros_like(tm)
        m_acc = (tm > 0.0) & (tm <= ta)
        m_cr = (tm > ta) & (tm <= ta + tc)
        m_dec = (tm > ta + tc) & (tm < t_dur)
        m_post = tm >= t_dur
        s[m_acc] = m.v_start_mm_s * tm[m_acc] + 0.5 * m.accel_mm_s2 * tm[m_acc] ** 2
        s[m_cr] = d_acc + m.v_cruise_mm_s * (tm[m_cr] - ta)
        td_el = tm[m_dec] - ta - tc
        s[m_dec] = d_acc + d_cr + m.v_cruise_mm_s * td_el - 0.5 * m.accel_mm_s2 * td_el ** 2
        s[m_post] = m.length_mm
        in_seg = (tm >= 0.0) & (tm <= t_dur)
        sl = np.arange(i0, i1)[in_seg]
        x_cmd[sl] = m.x0_mm + m.ux * s[in_seg]
        y_cmd[sl] = m.y0_mm + m.uy * s[in_seg]
        feat_idx[sl] = f2i[m.feature]
        if i1 < n:
            x_cmd[i1:] = m.x1_mm
            y_cmd[i1:] = m.y1_mm

    # Synthetic realistic contour error: belt ringing + corner transient scaled by err_scale
    ring_x = (0.014 * err_scale) * np.sin(2.0 * math.pi * 115.0 * t) * np.exp(-3.0 * t)
    ring_y = (0.022 * err_scale) * np.sin(2.0 * math.pi * 115.0 * t + 0.5) * np.exp(-2.5 * t)
    x_act = x_cmd + ring_x
    y_act = y_cmd + ring_y
    contour_err_um = np.hypot(x_act - x_cmd, y_act - y_cmd) * 1000.0

    # Synthetic motor currents (A) proportional to acceleration
    ax = np.gradient(np.gradient(x_act, dt), dt) * 1e-3
    ay = np.gradient(np.gradient(y_act, dt), dt) * 1e-3
    iq_a = np.clip((params.m_x_kg * ax + params.m_y_kg * ay) * params.pulley_radius_m / params.kt_peak_nm_per_a, -3.4, 3.4)
    iq_b = np.clip((params.m_x_kg * ax - params.m_y_kg * ay) * params.pulley_radius_m / params.kt_peak_nm_per_a, -3.4, 3.4)
    vq = np.clip(np.abs(iq_a) * 6.0 + 8.0, 0.0, 44.0)

    feat_stats = {
        fn: FeatureStats(
            feature=fn,
            move_count=sum(1 for m in moves if m.feature == fn),
            time_ms=float(np.sum(feat_idx == f2i[fn]) * dt * 1000.0),
            max_accel_mm_s2=max((m.accel_mm_s2 for m in moves if m.feature == fn), default=0.0),
            max_contour_err_um=float(np.max(contour_err_um[feat_idx == f2i[fn]]))
            if np.any(feat_idx == f2i[fn])
            else 0.0,
        )
        for fn in feat_names
    }

    sim_2d = Sim2DResult(
        source="synthetic_track4",
        t_s=t,
        x_cmd_mm=x_cmd,
        y_cmd_mm=y_cmd,
        x_sm_mm=x_cmd.copy(),
        y_sm_mm=y_cmd.copy(),
        x_act_mm=x_act,
        y_act_mm=y_act,
        contour_err_um=contour_err_um,
        tracking_err_um=contour_err_um.copy(),
        iq_meas_a_a=iq_a,
        iq_meas_b_a=iq_b,
        iq_ff_a_a=0.8 * iq_a,
        iq_ff_b_a=0.8 * iq_b,
        vq_v=vq,
        feature_names=feat_names,
        feature_idx=feat_idx,
        moves=moves,
        feature_stats=feat_stats,
        m106_events=2,
        max_contour_err_um=float(np.max(contour_err_um)),
        outer_wall_max_err_um=float(feat_stats["outer_wall"].max_contour_err_um),
        rms_contour_err_um=float(np.sqrt(np.mean(contour_err_um ** 2))),
        bowden_pa_corner_err_um=12.0 * err_scale,
        peak_iq_a=float(np.max(np.maximum(np.abs(iq_a), np.abs(iq_b)))),
        peak_vq_v=float(np.max(vq)),
        smoother_x="smooth_convex_kv",
        smoother_y="smooth_convex_kv",
        total_time_ms=float(t[-1] * 1000.0),
    )
    return sim_2d, params


def _make_synthetic_wire_result() -> tuple[WireToPlantResult, PlantParams]:
    params = PlantParams(name="WireReplay-CoreXY")
    t_s = np.linspace(0.0, 0.25, 1001)
    # 20 mm square side + turn
    u = np.clip(t_s / 0.125, 0.0, 1.0)
    u2 = np.clip((t_s - 0.125) / 0.125, 0.0, 1.0)
    xc = 140.0 + 20.0 * u
    yc = 140.0 + 20.0 * u2
    xa = xc + 0.015 * np.sin(2.0 * math.pi * 110.0 * t_s) * np.exp(-6.0 * t_s)
    ya = yc + 0.018 * np.sin(2.0 * math.pi * 110.0 * t_s) * np.exp(-6.0 * t_s)
    err = np.hypot(xa - xc, ya - yc) * 1000.0
    e_vel = np.where((t_s >= 0.01) & (t_s <= 0.24), 7.5, 0.0)
    t_th = np.linspace(0.0, 0.25, 251)

    res = WireToPlantResult(
        passed=True,
        plant_mode="foc_awd",
        clock_freq_hz=480_000_000,
        sim_duration_s=0.25,
        max_contour_err_um=float(np.max(err)),
        rms_contour_err_um=float(np.sqrt(np.mean(err ** 2))),
        p95_contour_err_um=float(np.percentile(err, 95)),
        peak_tracking_lag_um=float(np.max(err)),
        rms_tracking_lag_um=float(np.sqrt(np.mean(err ** 2))),
        peak_tracking_lag_x_um=15.0,
        peak_tracking_lag_y_um=18.0,
        peak_iq_a=2.1,
        peak_vq_v=26.0,
        missed_steps=0,
        max_electrical_lag_deg=0.0,
        step_timing=StepTimingAudit(
            passed=True,
            total_steps=6400,
            total_queue_step_packets=320,
            total_queue_step_hp_packets=160,
            non_monotonic_steps=0,
            non_positive_interval_steps=0,
            pulse_underrun_steps=0,
            zero_count_packets=0,
            clock_reset_backward_jumps=0,
            min_step_interval_us=30.0,
            max_step_rate_hz=33333.0,
            per_oid={},
            issues=[],
        ),
        corexy_sync=CoreXYSyncReport(
            kinematics="corexy",
            sync_ok=True,
            stepper_a_oid=1,
            stepper_b_oid=2,
            steps_a=3200,
            steps_b=3200,
            ab_start_skew_ms=0.02,
            ab_end_skew_ms=0.02,
            ab_max_time_skew_ms=0.02,
            x_span_mm=20.0,
            y_span_mm=20.0,
            path_length_mm=40.0,
            peak_xy_vel_mm_s=200.0,
        ),
        thermal_cpap=ThermalCpapResponse(
            heater_oid=5,
            heater_event_count=4,
            heater_mean_duty=0.55,
            heater_peak_duty=0.85,
            heater_temp_start_c=220.0,
            heater_temp_end_c=219.8,
            heater_temp_min_c=219.2,
            heater_temp_max_c=220.4,
            heater_peak_droop_c=0.8,
            peak_extrusion_flow_mm3_s=18.0,
            cpap_oid=6,
            cpap_event_count=2,
            cpap_peak_cmd_duty=1.0,
            cpap_peak_effective_duty=0.92,
            cpap_mean_effective_duty=0.78,
            cpap_rise_time_90_ms=45.0,
        ),
        tmc_ff=TmcFfSummary(
            knot_count=50,
            motors_present=[0, 1],
            oids_present=[10],
            monotonic=True,
            peak_vel_mm_s=200.0,
            peak_iq_ff_a=1.6,
        ),
        command_counts={"queue_step": 320, "queue_pwm_out": 6},
        t_s=t_s,
        x_cmd_mm=xc,
        y_cmd_mm=yc,
        x_act_mm=xa,
        y_act_mm=ya,
        contour_err_um=err,
        tracking_lag_um=err.copy(),
        t_thermal_s=t_th,
        heater_duty=np.full_like(t_th, 0.55),
        t_block_c=np.full_like(t_th, 219.8),
        cpap_cmd_duty=np.full_like(t_th, 0.8),
        cpap_effective_duty=np.full_like(t_th, 0.78),
        e_vel_mm_s=e_vel,
    )
    return res, params


# ---------------------------------------------------------------------------
# 1. 3D Deposited-Bead Geometry, Three.js Buffers & STL/PLY Export Tests
# ---------------------------------------------------------------------------


def test_virtual_print_3d_coupon_mesh_threejs_and_exports(tmp_path: pathlib.Path) -> None:
    traj = generate_calibration_coupon_trajectory(layers=3, layer_height_mm=0.20)
    res = build_virtual_print_3d_from_trajectory(traj)
    mesh = res.mesh

    assert mesh.layer_count == 3
    assert mesh.vertex_count > 500
    assert mesh.triangle_count > 500
    assert mesh.positions.dtype == np.float32
    assert mesh.normals.dtype == np.float32
    assert mesh.indices.dtype == np.uint32
    assert len(mesh.positions) == mesh.vertex_count * 3
    assert len(mesh.normals) == mesh.vertex_count * 3
    assert len(mesh.indices) == mesh.triangle_count * 3
    assert int(np.max(mesh.indices)) < mesh.vertex_count

    # Unit-length normals everywhere
    n_vecs = mesh.normals.reshape(-1, 3)
    n_lens = np.linalg.norm(n_vecs, axis=1)
    assert np.allclose(n_lens, 1.0, atol=1e-3)

    # Multi-layer Z bounds span ~0.0 to ~0.60 mm
    assert mesh.bounds_max_mm[2] > 0.50
    assert mesh.bounds_min_mm[2] < 0.25

    # All 5 per-vertex defect channels present with matching vertex count & float32 dtype
    channels = mesh.defect_channels()
    assert tuple(channels.keys()) == DEFECT_CHANNEL_NAMES
    for name, arr in channels.items():
        assert arr.dtype == np.float32, name
        assert len(arr) == mesh.vertex_count, name
        assert np.all(np.isfinite(arr)), name

    # Three.js list & base64 serialization
    three_list = mesh.to_threejs_dict(encoding="list")
    assert three_list["format"] == "printsim_threejs_bead_geometry_v1"
    for ch in DEFECT_CHANNEL_NAMES:
        assert ch in three_list["attributes"]
        assert len(three_list["attributes"][ch]["array"]) == mesh.vertex_count

    three_b64 = mesh.to_threejs_dict(encoding="base64")
    pos_bytes = base64.b64decode(three_b64["attributes"]["position"]["data"])
    assert len(pos_bytes) == mesh.vertex_count * 3 * 4
    idx_bytes = base64.b64decode(three_b64["index"]["data"])
    assert len(idx_bytes) == mesh.triangle_count * 3 * 4

    # Binary STL export: exact 84 + 50 * N_tris bytes
    stl_bin_path = tmp_path / "coupon.stl"
    stl_raw = export_bead_mesh_stl(mesh, stl_bin_path, binary=True)
    assert isinstance(stl_raw, bytes)
    assert len(stl_raw) == 84 + 50 * mesh.triangle_count
    assert struct.unpack("<I", stl_raw[80:84])[0] == mesh.triangle_count
    assert stl_bin_path.read_bytes() == stl_raw

    # ASCII STL export
    stl_asc_path = tmp_path / "coupon_ascii.stl"
    stl_txt = export_bead_mesh_stl(mesh, stl_asc_path, binary=False)
    assert isinstance(stl_txt, str)
    assert stl_txt.startswith("solid ")
    assert stl_txt.count("facet normal ") == mesh.triangle_count
    assert "endsolid " in stl_txt

    # ASCII & Binary PLY exports with all 5 defect properties
    ply_asc = export_bead_mesh_ply(mesh, tmp_path / "coupon.ply", binary=False, include_defect_channels=True)
    assert isinstance(ply_asc, str)
    assert f"element vertex {mesh.vertex_count}" in ply_asc
    assert f"element face {mesh.triangle_count}" in ply_asc
    for ch in DEFECT_CHANNEL_NAMES:
        assert f"property float {ch}" in ply_asc

    ply_bin = export_bead_mesh_ply(mesh, tmp_path / "coupon_bin.ply", binary=True, include_defect_channels=True)
    assert isinstance(ply_bin, bytes)
    header_end = ply_bin.index(b"end_header\n") + len(b"end_header\n")
    expected_payload = mesh.vertex_count * (6 + len(DEFECT_CHANNEL_NAMES)) * 4 + mesh.triangle_count * (1 + 3 * 4)
    assert len(ply_bin) - header_end == expected_payload


# ---------------------------------------------------------------------------
# 2. Physics Monotonicity & Automated Virtual Metrology Scorecard Tests
# ---------------------------------------------------------------------------


def test_virtual_metrology_monotonic_physics_cpap_cte_ringing_vfa_ooze() -> None:
    # A. CPAP lookahead strictly reduces overhang/bridge droop & uncooled distance
    traj = generate_calibration_coupon_trajectory(layers=2, bridge_span_mm=18.0)
    res_stock_cpap = build_virtual_print_3d_from_trajectory(
        traj,
        config=VirtualPrint3DConfig(cpap_spinup_ms=200.0, cpap_lookahead_ms=0.0),
    )
    res_la_cpap = build_virtual_print_3d_from_trajectory(
        traj,
        config=VirtualPrint3DConfig(cpap_spinup_ms=200.0, cpap_lookahead_ms=200.0),
    )
    assert res_la_cpap.scorecard.overhang_droop_max_um < res_stock_cpap.scorecard.overhang_droop_max_um
    assert res_la_cpap.scorecard.uncooled_bridge_mm < res_stock_cpap.scorecard.uncooled_bridge_mm

    # B. Higher CTE / glass transition (ABS vs PLA) increases thermal shrinkage on OD & ID hole
    res_pla = build_virtual_print_3d_from_trajectory(
        traj,
        config=VirtualPrint3DConfig(glass_transition_temp_c=60.0, chamber_temp_c=35.0, thermal_cte_per_k=6.8e-5),
    )
    res_abs = build_virtual_print_3d_from_trajectory(
        traj,
        config=VirtualPrint3DConfig(glass_transition_temp_c=105.0, chamber_temp_c=40.0, thermal_cte_per_k=9.0e-5),
    )
    assert res_pla.scorecard.od_error_um < 0.0
    assert res_abs.scorecard.od_error_um < res_pla.scorecard.od_error_um
    assert res_abs.scorecard.id_hole_error_um < res_pla.scorecard.id_hole_error_um
    # Concave ID hoop factor causes larger fractional shrinkage on ID than OD
    frac_od = abs(res_abs.scorecard.od_error_um) / (res_abs.scorecard.od_nominal_mm * 1000.0)
    frac_id = abs(res_abs.scorecard.id_hole_error_um) / (res_abs.scorecard.id_hole_nominal_mm * 1000.0)
    assert frac_id > frac_od

    # C. Ringing amplitude & decay monotonicity + frequency recovery (~115 Hz)
    traj_low_ring = generate_calibration_coupon_trajectory(
        layers=1, ringing_amp_um=8.0, ringing_freq_hz=115.0, ringing_decay_mm=3.5
    )
    traj_high_ring = generate_calibration_coupon_trajectory(
        layers=1, ringing_amp_um=55.0, ringing_freq_hz=115.0, ringing_decay_mm=10.0
    )
    sc_low = build_virtual_print_3d_from_trajectory(traj_low_ring).scorecard
    sc_high = build_virtual_print_3d_from_trajectory(traj_high_ring).scorecard
    assert sc_high.ringing_peak_um > sc_low.ringing_peak_um * 3.0
    assert sc_high.ringing_decay_distance_mm > sc_low.ringing_decay_distance_mm
    assert 80.0 <= sc_high.ringing_dominant_freq_hz <= 150.0
    assert sc_high.corner_count >= 3

    # D. VFA amplitude & pitch extraction
    sc_vfa_base = build_virtual_print_3d_from_trajectory(
        traj_low_ring,
        config=VirtualPrint3DConfig(vfa_belt_mesh_amp_um=2.0, vfa_cogging_amp_um=0.5, vfa_pulley_runout_amp_um=0.5),
    ).scorecard
    sc_vfa_loud = build_virtual_print_3d_from_trajectory(
        traj_low_ring,
        config=VirtualPrint3DConfig(vfa_belt_mesh_amp_um=10.0, vfa_cogging_amp_um=0.5, vfa_pulley_runout_amp_um=0.5),
    ).scorecard
    assert sc_vfa_loud.vfa_rms_um > sc_vfa_base.vfa_rms_um * 2.5
    assert sc_vfa_loud.vfa_dominant_pitch_mm > 0.5
    assert sc_vfa_loud.vfa_dominant_freq_hz > 10.0

    # E. Retraction ooze / stringing decreases monotonically with retraction length & shorter Bowden
    sc_no_retract = build_virtual_print_3d_from_trajectory(
        traj,
        config=VirtualPrint3DConfig(bowden_length_mm=500.0, retraction_length_mm=0.0),
    ).scorecard
    sc_good_retract = build_virtual_print_3d_from_trajectory(
        traj,
        config=VirtualPrint3DConfig(bowden_length_mm=500.0, retraction_length_mm=3.5),
    ).scorecard
    sc_dd = build_virtual_print_3d_from_trajectory(
        traj,
        config=VirtualPrint3DConfig(bowden_length_mm=50.0, retraction_length_mm=0.8),
    ).scorecard
    assert sc_no_retract.retraction_travel_count >= 2
    assert sc_no_retract.retraction_ooze_volume_mm3 > sc_good_retract.retraction_ooze_volume_mm3
    assert sc_no_retract.retraction_string_length_mm > sc_good_retract.retraction_string_length_mm
    assert sc_dd.retraction_ooze_volume_mm3 < sc_no_retract.retraction_ooze_volume_mm3


def test_virtual_metrology_scorecard_gates_pass_and_fail() -> None:
    clean_traj = generate_calibration_coupon_trajectory(
        layers=2,
        ringing_amp_um=6.0,
        ringing_decay_mm=3.0,
        corner_rounding_um=25.0,
    )
    clean_res = build_virtual_print_3d_from_trajectory(
        clean_traj,
        config=VirtualPrint3DConfig(
            cpap_lookahead_ms=200.0,
            bowden_length_mm=80.0,
            retraction_length_mm=1.2,
            z_seam_base_scar_um=15.0,
        ),
    )
    sc_clean = clean_res.scorecard
    sc_dict = sc_clean.to_dict()
    # Explicit unit suffixes verified on serialized scorecard
    for key in (
        "od_error_um",
        "id_hole_error_um",
        "corner_overshoot_um",
        "corner_rounding_um",
        "ringing_decay_distance_mm",
        "ringing_dominant_freq_hz",
        "vfa_dominant_pitch_mm",
        "vfa_dominant_freq_hz",
        "z_seam_scar_height_um",
        "overhang_droop_max_um",
        "retraction_ooze_volume_mm3",
        "retraction_string_length_mm",
        "retraction_ooze_score_pct",
        "bead_width_err_p95_pct",
        "overall_score_pct",
    ):
        assert key in sc_dict, f"Missing expected unit-suffixed metric {key}"
    assert sc_clean.passed, f"Clean coupon unexpectedly failed gates: {sc_clean.failed_gates}"
    assert sc_clean.overall_score_pct > 75.0

    # Degraded print should fail specific gates cleanly
    bad_traj = generate_calibration_coupon_trajectory(
        layers=2,
        ringing_amp_um=120.0,
        ringing_decay_mm=16.0,
        corner_rounding_um=240.0,
    )
    bad_res = build_virtual_print_3d_from_trajectory(
        bad_traj,
        config=VirtualPrint3DConfig(
            cpap_lookahead_ms=0.0,
            overhang_gravity_droop_base_um=450.0,
            vfa_belt_mesh_amp_um=30.0,
            z_seam_base_scar_um=140.0,
            bowden_length_mm=500.0,
            retraction_length_mm=0.0,
        ),
        thresholds=MetrologyThresholds(),
    )
    sc_bad = bad_res.scorecard
    assert not sc_bad.passed
    assert "ringing_peak_um" in sc_bad.failed_gates
    assert "corner_rounding_um" in sc_bad.failed_gates
    assert "vfa_rms_um" in sc_bad.failed_gates
    assert "z_seam_scar_height_um" in sc_bad.failed_gates
    assert "overhang_droop_max_um" in sc_bad.failed_gates
    assert sc_bad.overall_score_pct < sc_clean.overall_score_pct


def test_virtual_print_3d_from_sim2d_and_wire_result() -> None:
    sim_2d, params = _make_synthetic_sim_2d()
    twin = simulate_digital_twin(sim_2d, params, DigitalTwinConfig(bowden_length_mm=400.0))

    res_sim = build_virtual_print_3d_from_sim2d(
        sim_2d,
        params,
        digital_twin=twin,
        layers=3,
        use_cpap_lookahead=True,
    )
    assert res_sim.mesh.layer_count == 3
    assert len(res_sim.layer_summaries) == 3
    assert res_sim.mesh.vertex_count > 100
    assert res_sim.scorecard.z_seam_count >= 3

    wire_res, wire_params = _make_synthetic_wire_result()
    res_wire = build_virtual_print_3d_from_wire(wire_res, wire_params)
    assert res_wire.mesh.layer_count == 1
    assert res_wire.mesh.vertex_count > 50
    assert res_wire.source == "wire_to_plant:foc_awd"


# ---------------------------------------------------------------------------
# 3. Deterministic SIL Replay Bundle, JSON/NPZ Persistence & A/B Diff Tests
# ---------------------------------------------------------------------------


def test_replay_bundle_digests_json_npz_and_verification(tmp_path: pathlib.Path) -> None:
    sim_2d, params = _make_synthetic_sim_2d(err_scale=1.0)
    twin = simulate_digital_twin(sim_2d, params)
    spec = PrinterSpec(name="Track4-AWD-300")
    printer_cfg = "[printer]\nkinematics: corexy\nmax_velocity: 500\nmax_accel: 40000\n"
    fault_cfg = FaultConfig(df_frac=-0.04, nozzle_strike_t_s=0.12, nozzle_strike_force_n=85.0)

    bundle = build_replay_bundle_from_sim2d(
        sim_2d,
        params,
        digital_twin=twin,
        label="baseline_awd",
        spec=spec,
        printer_cfg_text=printer_cfg,
        gcode_text=BUILTIN_2D_TEST_GCODE,
        plant_seed=1337,
        fault_config=fault_cfg,
        sample_dt_ms=1.0,
    )

    # Verify RunManifest extension and all provenance digests
    assert bundle.run_manifest is not None
    assert bundle.digests.manifest_digest == bundle.run_manifest.manifest_digest()
    assert bundle.digests.spec_digest == bundle.run_manifest.spec_digest
    assert bundle.digests.gcode_digest == bundle.run_manifest.gcode_digest
    assert bundle.digests.printer_cfg_digest is not None
    assert bundle.digests.plant_seed == 1337
    assert len(bundle.fault_schedule) == 2

    # Verify all 13 required indexed millisecond timeline channels exist and align
    tl = bundle.timeline
    assert tl.sample_count > 50
    assert abs(tl.dt_ms - 1.0) < 0.05
    snap = tl.at_time(0.05)
    for ch in TIMELINE_CHANNELS:
        assert ch in snap, f"Missing timeline channel {ch}"
    assert np.any(tl.gcode_line > 0)
    assert np.any(tl.move_idx >= 0)
    assert "outer_wall" in tl.feature_vocab
    assert float(np.min(tl.belt_min_t_n)) >= 0.0
    assert float(np.min(tl.v_bus_v)) > 0.0

    # Time-travel indexing queries
    ow_idx = tl.indices_for_feature("outer_wall")
    assert len(ow_idx) > 10
    sliced = tl.slice_time(0.02, 0.08)
    assert 0 < sliced.sample_count < tl.sample_count
    worst = tl.worst_error_events(top_k=3, min_separation_ms=15.0)
    assert len(worst) >= 1

    # Determinism: rebuilding identically yields byte-for-byte identical bundle_digest
    bundle_dup = build_replay_bundle_from_sim2d(
        sim_2d,
        params,
        digital_twin=twin,
        label="baseline_awd",
        spec=spec,
        printer_cfg_text=printer_cfg,
        gcode_text=BUILTIN_2D_TEST_GCODE,
        plant_seed=1337,
        fault_config=fault_cfg,
        sample_dt_ms=1.0,
    )
    assert bundle_dup.digests.timeline_digest == bundle.digests.timeline_digest
    assert bundle_dup.digests.bundle_digest == bundle.digests.bundle_digest

    # JSON & NPZ round-trip persistence
    json_path = save_replay_bundle(bundle, tmp_path / "run.json")
    npz_path = save_replay_bundle(bundle, tmp_path / "run.npz")
    assert npz_path.stat().st_size < json_path.stat().st_size

    loaded_json = load_replay_bundle(json_path)
    loaded_npz = load_replay_bundle(npz_path)

    assert loaded_npz.digests.bundle_digest == bundle.digests.bundle_digest
    assert loaded_npz.digests.timeline_digest == loaded_npz.timeline.compute_digest()
    assert loaded_json.digests.bundle_digest == bundle.digests.bundle_digest
    assert loaded_npz.printer_cfg_text == printer_cfg
    assert loaded_npz.gcode_text == BUILTIN_2D_TEST_GCODE

    # Deterministic replay verification (passes on NPZ & exact replay callback)
    v_ok = verify_replay_bundle(
        loaded_npz,
        replay_fn=lambda _b: bundle_dup,
        expected_spec=spec,
        expected_printer_cfg=printer_cfg,
        expected_gcode=BUILTIN_2D_TEST_GCODE,
        expected_plant_seed=1337,
    )
    assert v_ok.passed
    assert v_ok.digest_ok
    assert v_ok.inputs_match
    assert v_ok.replayed
    assert v_ok.exact_match

    # Tamper detection on timeline array
    loaded_npz.timeline.err_um[5] += 25.0
    v_tamper = verify_replay_bundle(loaded_npz)
    assert not v_tamper.passed
    assert not v_tamper.digest_ok
    assert any("timeline_digest" in m for m in v_tamper.mismatches)

    # Drift detection in replay callback
    sim_drifted, _ = _make_synthetic_sim_2d(err_scale=1.5)
    bundle_drifted = build_replay_bundle_from_sim2d(
        sim_drifted,
        params,
        digital_twin=twin,
        spec=spec,
        printer_cfg_text=printer_cfg,
        gcode_text=BUILTIN_2D_TEST_GCODE,
        plant_seed=1337,
        fault_config=fault_cfg,
    )
    v_drift = verify_replay_bundle(
        bundle,
        replay_fn=lambda _b: bundle_drifted,
        tolerances=ReplayTolerances(max_err_um=1.0),
    )
    assert not v_drift.passed
    assert not v_drift.exact_match
    assert v_drift.max_channel_deltas["err_um"] > 1.0


def test_replay_bundle_from_wire_and_ab_diff_bundle(tmp_path: pathlib.Path) -> None:
    # Build wire replay bundle with real wire_cmd_idx
    wire_res, wire_params = _make_synthetic_wire_result()
    wire_bundle = build_replay_bundle_from_wire(
        wire_res,
        wire_params,
        label="wire_run",
        plant_seed=7,
        sample_dt_ms=1.0,
    )
    assert wire_bundle.timeline.sample_count > 100
    assert int(np.max(wire_bundle.timeline.wire_cmd_idx)) > 0
    assert verify_replay_bundle(wire_bundle).passed

    # A/B Diff Bundle: baseline (err_scale=1.6) vs improved candidate (err_scale=0.6)
    sim_a, params = _make_synthetic_sim_2d(err_scale=1.6)
    sim_b, _ = _make_synthetic_sim_2d(err_scale=0.6)
    twin_a = simulate_digital_twin(sim_a, params)
    twin_b = simulate_digital_twin(sim_b, params)
    spec_a = PrinterSpec(name="AB-Test-300")
    spec_b = spec_a.model_copy(deep=True)

    bundle_a = build_replay_bundle_from_sim2d(
        sim_a,
        params,
        digital_twin=twin_a,
        label="stock_mzv",
        spec=spec_a,
        printer_cfg_text="[input_shaper]\nshaper_type_y: mzv\n",
        gcode_text=BUILTIN_2D_TEST_GCODE,
        plant_seed=42,
        sample_dt_ms=1.0,
    )
    bundle_b = build_replay_bundle_from_sim2d(
        sim_b,
        params,
        digital_twin=twin_b,
        label="smooth_convex_kv",
        spec=spec_b,
        printer_cfg_text="[input_shaper]\nshaper_type_y: smooth_convex_kv\n",
        gcode_text=BUILTIN_2D_TEST_GCODE,
        plant_seed=42,
        sample_dt_ms=2.0,  # Intentionally different sample rate to test time-grid alignment
    )

    diff = diff_replay_bundles(bundle_a, bundle_b, top_k_events=5, min_separation_ms=15.0)
    assert diff.input_diffs["printer_cfg_changed"] is True
    assert diff.input_diffs["gcode_changed"] is False
    assert diff.overall_deltas["delta_err_rms_um"] < 0.0
    assert diff.overall_deltas["delta_err_max_um"] < 0.0
    assert len(diff.worst_error_timestamps) >= 1
    assert len(diff.worst_improvement_timestamps) >= 1
    assert "outer_wall" in diff.per_feature_deltas
    assert diff.per_feature_deltas["outer_wall"].delta_err_rms_um < 0.0
    assert "outer_wall" in diff.improved_features

    # Ensure events are properly separated in time
    if len(diff.worst_error_timestamps) >= 2:
        times = [e.t_s for e in diff.worst_error_timestamps]
        for i in range(len(times)):
            for j in range(i + 1, len(times)):
                assert abs(times[i] - times[j]) >= 0.015 - 1e-6

    # Serialize A/B diff bundle to JSON cleanly
    diff_path = diff.save_json(tmp_path / "ab_diff.json")
    parsed = json.loads(diff_path.read_text(encoding="utf-8"))
    assert parsed["label_a"] == "stock_mzv"
    assert parsed["label_b"] == "smooth_convex_kv"
    assert "per_feature_deltas" in parsed
    assert "worst_error_timestamps" in parsed


def test_track4_modules_stay_outside_wasm_dispatch() -> None:
    """Confirm virtual_print_3d and replay_bundle are strictly outside wasm_dispatch imports."""
    import subprocess
    import sys

    probe = (
        "import sys\n"
        "import printsim.wasm_dispatch\n"
        "assert 'printsim.sil.virtual_print_3d' not in sys.modules\n"
        "assert 'printsim.sil.replay_bundle' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"WASM isolation probe failed:\n{proc.stderr}"


@pytest.mark.realtime
def test_live_klippy_virtual_print_3d_state_shape_improves_holes_and_speed() -> None:
    """End-to-end real klippy.py step-stream -> 25 kHz plant -> 3D Virtual Print metrology."""
    from printsim.schema import PrinterSpec
    from printsim.sil.kalico_bridge import resolve_kalico_repo
    from printsim.sil.klippy_batch import is_klippy_batch_available
    from printsim.sil.plant import PlantParams
    from printsim.sil.virtual_print_3d import run_live_klippy_virtual_print_3d

    kalico_repo = resolve_kalico_repo(None)
    if not is_klippy_batch_available(kalico_repo):
        pytest.skip("Sibling Kalico checkout not available for live klippy.py virtual print")

    spec = PrinterSpec.from_yaml(
        pathlib.Path(__file__).resolve().parents[1] / "examples" / "voron_monolith_awd.yaml"
    )
    params = PlantParams.from_printer_spec(spec)

    vp_stock, wr_stock = run_live_klippy_virtual_print_3d(
        spec,
        kalico_repo,
        layers=2,
        max_accel_mm_s2=25000.0,
        shaper_type_x="mzv",
        damping_ratio_x=0.10,
        damping_ratio_y=0.10,
    )
    vp_full, wr_full = run_live_klippy_virtual_print_3d(
        spec,
        kalico_repo,
        layers=2,
        max_accel_mm_s2=25000.0,
        shaper_type_x="smooth_flatness",
        damping_ratio_x=params.zeta_x,
        damping_ratio_y=params.zeta_y,
        enable_belt_map=True,
        time_scale_shapers=True,
        enable_shape_aware_shaping=True,
        corner_spline_tolerance_mm=0.015,
        pa_model="power_law",
    )

    assert vp_stock.mesh.layer_count == 2
    assert vp_full.mesh.layer_count == 2
    assert vp_stock.scorecard.corner_count >= 6
    assert vp_full.scorecard.corner_count >= 6
    assert wr_full.missed_steps == 0
    # Full State+Shape+AUTO-zeta+C2+power_law prints faster, passes ALL 13 metrology gates,
    # holds sub-20um bolt-hole accuracy, and cuts ringing & bead-width error vs stock!
    assert wr_full.sim_duration_s < wr_stock.sim_duration_s
    assert vp_full.scorecard.passed is True
    assert vp_full.scorecard.id_hole_abs_error_um <= 20.0
    assert vp_full.scorecard.ringing_peak_um < vp_stock.scorecard.ringing_peak_um
    assert vp_full.scorecard.overall_score_pct > vp_stock.scorecard.overall_score_pct


@pytest.mark.realtime
def test_live_klippy_virtual_print_3d_fleet_global_c2_and_power_law_pa() -> None:
    """Verify Global C^2 + State+Shape beats stock across Bedslinger and Voron 2.4
    and that pa_model='power_law' wires Kalico's power_law_exponent cleanly."""
    from printsim.schema import PrinterSpec
    from printsim.sil.kalico_bridge import resolve_kalico_repo
    from printsim.sil.klippy_batch import is_klippy_batch_available
    from printsim.sil.virtual_print_3d import run_live_klippy_virtual_print_3d

    kalico_repo = resolve_kalico_repo(None)
    if not is_klippy_batch_available(kalico_repo):
        pytest.skip("Sibling Kalico checkout not available for live klippy.py virtual print")

    root = pathlib.Path(__file__).resolve().parents[1]
    for rel_yaml, feed_mm_s, accel_mm_s2 in (
        ("examples/ldo_voron_24_revd_300.yaml", 200.0, 10000.0),
        ("examples/cartesian_bedslinger.yaml", 160.0, 6000.0),
    ):
        spec = PrinterSpec.from_yaml(root / rel_yaml)
        vp_stock, _ = run_live_klippy_virtual_print_3d(
            spec,
            kalico_repo,
            layers=2,
            feed_mm_s=feed_mm_s,
            max_accel_mm_s2=accel_mm_s2,
            shaper_type_x="mzv",
            pa_model="linear",
            cpap_lookahead=False,
        )
        vp_c2, wr_c2 = run_live_klippy_virtual_print_3d(
            spec,
            kalico_repo,
            layers=2,
            feed_mm_s=feed_mm_s,
            max_accel_mm_s2=accel_mm_s2,
            shaper_type_x="smooth_flatness",
            enable_belt_map=True,
            time_scale_shapers=True,
            enable_shape_aware_shaping=True,
            corner_spline_tolerance_mm=0.015,
            max_jerk_mm_s3=40_000_000.0,
            pa_model="power_law",
            cpap_lookahead=True,
        )
        assert wr_c2.klippy_batch_passed
        assert wr_c2.missed_steps == 0
        assert vp_c2.scorecard.passed is True, f"{rel_yaml} failed gates: {vp_c2.scorecard.failed_gates}"
        assert vp_c2.scorecard.id_hole_abs_error_um <= 20.0
        assert vp_c2.scorecard.corner_rounding_um <= 60.0
        assert vp_c2.scorecard.corner_rounding_um <= vp_stock.scorecard.corner_rounding_um + 15.0
        assert vp_c2.scorecard.overhang_droop_max_um < vp_stock.scorecard.overhang_droop_max_um
        assert vp_c2.scorecard.ringing_rms_um <= vp_stock.scorecard.ringing_rms_um + 0.2
        assert vp_c2.scorecard.bead_width_err_p95_pct < vp_stock.scorecard.bead_width_err_p95_pct
        assert vp_c2.scorecard.overall_score_pct > vp_stock.scorecard.overall_score_pct


@pytest.mark.realtime
def test_live_klippy_virtual_print_3d_48v_foc_50k_80k_planned_load_ff() -> None:
    """Compare the 48 V FOC plant with and without planned-load feedforward.

    Check motion, metrology and final-layer contour error at 50k and 80k mm/s².
    The 30 µm hole tolerance applies to the measured bead clearance.
    """
    import numpy as np

    from printsim.schema import PrinterSpec
    from printsim.sil.kalico_bridge import resolve_kalico_repo
    from printsim.sil.klippy_batch import is_klippy_batch_available
    from printsim.sil.plant import PlantParams
    from printsim.sil.virtual_print_3d import run_live_klippy_virtual_print_3d

    kalico_repo = resolve_kalico_repo(None)
    if not is_klippy_batch_available(kalico_repo):
        pytest.skip("Sibling Kalico checkout not available for live klippy.py FOC virtual print")

    spec = PrinterSpec.from_yaml(
        pathlib.Path(__file__).resolve().parents[1] / "examples" / "monolith_awd_servo_48v_300.yaml"
    )
    params = PlantParams.from_printer_spec(spec)

    for accel_mm_s2, feed_mm_s in ((50_000.0, 300.0), (80_000.0, 400.0)):
        common_kw = dict(
            layers=2,
            feed_mm_s=feed_mm_s,
            max_accel_mm_s2=accel_mm_s2,
            shaper_type_x="smooth_flatness",
            damping_ratio_x=params.zeta_x,
            damping_ratio_y=params.zeta_y,
            enable_belt_map=True,
            time_scale_shapers=True,
            enable_shape_aware_shaping=True,
            corner_spline_tolerance_mm=0.015,
            max_jerk_mm_s3=80_000_000.0,
            pa_model="recipr",
            cpap_lookahead=True,
            plant_mode="foc",
        )
        vp_noff, wr_noff = run_live_klippy_virtual_print_3d(
            spec, kalico_repo, enable_foc_host_table_ff=False, **common_kw
        )
        vp_ff, wr_ff = run_live_klippy_virtual_print_3d(
            spec, kalico_repo, enable_foc_host_table_ff=True, **common_kw
        )
        lag_noff = float(np.max(np.hypot(wr_noff.x_act_mm - wr_noff.x_cmd_mm, wr_noff.y_act_mm - wr_noff.y_cmd_mm)) * 1000.0)
        lag_ff = float(np.max(np.hypot(wr_ff.x_act_mm - wr_ff.x_cmd_mm, wr_ff.y_act_mm - wr_ff.y_cmd_mm)) * 1000.0)
        assert wr_ff.klippy_batch_passed
        assert wr_ff.missed_steps == 0
        assert wr_ff.extra["motor_model"] == wr_noff.extra["motor_model"] == "q_axis_rl"
        assert wr_ff.extra["spring_x_hz"] == params.locked_rotor_x_hz
        assert wr_ff.extra["offset_source"] == "modeled_planned_load_no_host_queue"
        assert wr_ff.extra["electrically_feasible"] and wr_ff.passed
        assert wr_ff.peak_vq_v < params.v_bus_usable_v
        assert wr_ff.peak_iq_a < params.i_peak_max_a
        for result, enabled in ((wr_noff, False), (wr_ff, True)):
            lag_um = 1000 * np.hypot(result.x_act_mm - result.x_cmd_mm, result.y_act_mm - result.y_cmd_mm)
            assert result.extra["foc_host_table_ff"] is enabled
            assert np.allclose(result.tracking_lag_um, lag_um)
            assert result.peak_tracking_lag_um == pytest.approx(lag_um.max())
            assert result.rms_tracking_lag_um == pytest.approx(np.sqrt(np.mean(lag_um ** 2)))
        assert lag_ff < 60.0 and lag_ff < 0.25 * lag_noff
        assert vp_ff.scorecard.passed is True, f"accel={accel_mm_s2} failed gates: {vp_ff.scorecard.failed_gates}"
        assert vp_noff.scorecard.passed is False
        assert vp_ff.scorecard.overall_score_pct >= 92.0
        assert vp_ff.scorecard.overall_score_pct > vp_noff.scorecard.overall_score_pct + 5.0
        assert vp_ff.scorecard.bead_width_err_p95_pct < 25.0
        assert vp_ff.scorecard.od_abs_error_um < 25.0
        assert vp_ff.scorecard.id_hole_abs_error_um < 30.0
        assert vp_ff.scorecard.od_abs_error_um < 0.25 * vp_noff.scorecard.od_abs_error_um
        assert vp_ff.layer_summaries[-1]["max_contour_error_um"] < 0.35 * vp_noff.layer_summaries[-1]["max_contour_error_um"]

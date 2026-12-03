"""Tests for the Virtual Printed-Part Surface & Coupled Extrusion Digital Twin Simulator."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from printsim.sil.digital_twin import (
    DigitalTwinConfig,
    simulate_digital_twin,
    write_digital_twin_html,
)
from printsim.sil.gcode_2d import FeatureStats, Move2D, Sim2DResult
from printsim.sil.plant import PlantParams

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


def _make_synthetic_sim_2d() -> tuple[Sim2DResult, PlantParams]:
    """Build a realistic self-contained Sim2DResult (square + high-flow infill + bridge) for CI-safe tests."""
    params = PlantParams(name="Dual-Ouroboros-Synthetic")
    dt = 1.0 / 5000.0
    lead_s = 0.015
    pad_s = 0.030

    # Define a 20 mm outer-wall square + high-flow sparse infill + 24 mm bridge
    raw_segments = [
        (140.0, 140.0, 160.0, 140.0, 250.0, 0.80, "outer_wall", 40000.0),
        (160.0, 140.0, 160.0, 160.0, 250.0, 0.80, "outer_wall", 35000.0),
        (160.0, 160.0, 140.0, 160.0, 250.0, 0.80, "outer_wall", 40000.0),
        (140.0, 160.0, 140.0, 140.0, 250.0, 0.80, "outer_wall", 35000.0),
        (140.0, 140.0, 180.0, 140.0, 450.0, 2.40, "sparse_infill", 60000.0),
        (180.0, 140.0, 140.0, 140.0, 450.0, 2.40, "sparse_infill", 60000.0),
        (140.0, 140.0, 164.0, 140.0, 220.0, 0.96, "bridge", 35000.0),
    ]

    moves: list[Move2D] = []
    t_cursor = 0.0
    for x0, y0, x1, y1, feed, de, feat, acc in raw_segments:
        length = math.hypot(x1 - x0, y1 - y0)
        ux = (x1 - x0) / length
        uy = (y1 - y0) / length
        vs = 5.0
        ve = 5.0
        v_peak = math.sqrt(0.5 * (vs * vs + ve * ve) + acc * length)
        vc = min(feed, v_peak)
        ta = max(0.0, (vc - vs) / acc)
        td = max(0.0, (vc - ve) / acc)
        d_acc = 0.5 * (vs + vc) * ta
        d_dec = 0.5 * (vc + ve) * td
        tc = max(0.0, length - d_acc - d_dec) / max(vc, 1e-9)
        m = Move2D(
            x0_mm=x0,
            y0_mm=y0,
            x1_mm=x1,
            y1_mm=y1,
            feed_mm_s=feed,
            de_mm=de,
            feature=feat,
            is_travel=False,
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
        dt_dec = tm[m_dec] - (ta + tc)
        s[m_dec] = d_acc + d_cr + m.v_cruise_mm_s * dt_dec - 0.5 * m.accel_mm_s2 * dt_dec ** 2
        s[m_post] = m.length_mm
        s = np.clip(s, 0.0, m.length_mm)
        x_cmd[i0:i1] = m.x0_mm + m.ux * s
        y_cmd[i0:i1] = m.y0_mm + m.uy * s
        feat_idx[i0:i1] = f2i[m.feature]

    last_i = min(n, int(math.ceil((lead_s + t_cursor) / dt)))
    x_cmd[last_i:] = moves[-1].x1_mm
    y_cmd[last_i:] = moves[-1].y1_mm

    # Add small realistic ringing perturbation (~8 um) to actual nozzle position
    ring_x = 0.008 * np.sin(2.0 * math.pi * 115.0 * t)
    ring_y = 0.006 * np.cos(2.0 * math.pi * 175.0 * t)
    x_act = x_cmd + ring_x
    y_act = y_cmd + ring_y
    contour_err = np.hypot(ring_x, ring_y) * 1000.0
    zeros = np.zeros(n, dtype=float)

    sim = Sim2DResult(
        source="synthetic_digital_twin_test",
        t_s=t,
        x_cmd_mm=x_cmd,
        y_cmd_mm=y_cmd,
        x_sm_mm=x_cmd,
        y_sm_mm=y_cmd,
        x_act_mm=x_act,
        y_act_mm=y_act,
        contour_err_um=contour_err,
        tracking_err_um=contour_err,
        iq_meas_a_a=zeros,
        iq_meas_b_a=zeros,
        iq_ff_a_a=zeros,
        iq_ff_b_a=zeros,
        vq_v=zeros,
        feature_names=feat_names,
        feature_idx=feat_idx,
        moves=moves,
        feature_stats={
            f: FeatureStats(f, 1, 100.0, 40000.0, float(np.max(contour_err)))
            for f in feat_names
        },
        m106_events=2,
        max_contour_err_um=float(np.max(contour_err)),
        outer_wall_max_err_um=float(np.max(contour_err)),
        rms_contour_err_um=float(np.sqrt(np.mean(contour_err ** 2))),
        bowden_pa_corner_err_um=12.0,
        peak_iq_a=2.1,
        peak_vq_v=28.0,
        smoother_x="smooth_convex_kv",
        smoother_y="smooth_convex_kv",
        total_time_ms=float(t[-1] * 1000.0),
    )
    return sim, params


def test_recipr_nonlinear_pa_cuts_bulge_and_dd_beats_bowden():
    """recipr Nonlinear PA cuts corner bulge vs. linear PA, and 50 mm DD beats 500 mm Bowden."""
    sim, params = _make_synthetic_sim_2d()

    res_bowden_500 = simulate_digital_twin(sim, params, DigitalTwinConfig(bowden_length_mm=500.0))
    res_bowden_300 = simulate_digital_twin(sim, params, DigitalTwinConfig(bowden_length_mm=300.0))
    res_dd_50 = simulate_digital_twin(sim, params, DigitalTwinConfig(bowden_length_mm=50.0))

    assert math.isclose(res_bowden_500.compliance_um_per_n, 183.8, rel_tol=1e-6)
    assert res_bowden_500.recipr_corner_bulge_mm3 < res_bowden_500.linear_corner_bulge_mm3, (
        f"Expected recipr bulge ({res_bowden_500.recipr_corner_bulge_mm3:.4f} mm^3) "
        f"< linear bulge ({res_bowden_500.linear_corner_bulge_mm3:.4f} mm^3)"
    )
    assert res_bowden_500.recipr_peak_extrusion_err_pct < res_bowden_500.linear_peak_extrusion_err_pct

    # Monotonic improvement as Bowden length shrinks: 50 mm DD < 300 mm Bowden < 500 mm Bowden
    assert res_dd_50.recipr_corner_bulge_mm3 < res_bowden_300.recipr_corner_bulge_mm3
    assert res_bowden_300.recipr_corner_bulge_mm3 < res_bowden_500.recipr_corner_bulge_mm3
    assert res_dd_50.linear_corner_bulge_mm3 < res_bowden_500.linear_corner_bulge_mm3


def test_mpc_cuts_melt_temp_droop_vs_pid():
    """Tricorn Long 120 W flow-feedforward MPC cuts peak melt-temp droop vs. reactive PID."""
    sim, params = _make_synthetic_sim_2d()
    res = simulate_digital_twin(sim, params)

    assert res.peak_flow_mm3_s > 15.0
    assert res.pid_peak_droop_c > 0.05
    assert res.mpc_peak_droop_c < res.pid_peak_droop_c, (
        f"Expected MPC droop ({res.mpc_peak_droop_c:.3f} C) < PID droop ({res.pid_peak_droop_c:.3f} C)"
    )
    # MPC should cut droop by at least 50% on high-flow step transitions
    assert res.mpc_peak_droop_c < 0.5 * res.pid_peak_droop_c


def test_cpap_lookahead_cuts_uncooled_bridge_distance():
    """[cpap_lookahead] (200 ms pre-ramp) dramatically cuts uncooled bridge distance vs. stock M106."""
    sim, params = _make_synthetic_sim_2d()
    res = simulate_digital_twin(sim, params)

    assert res.bridge_total_mm > 20.0
    assert res.stock_uncooled_bridge_mm > 15.0
    assert res.lookahead_uncooled_bridge_mm < res.stock_uncooled_bridge_mm
    assert res.lookahead_uncooled_bridge_mm < 1.0


def test_vfa_surface_striation_and_html_report(tmp_path: pathlib.Path):
    """VFA surface model produces valid striation metrics and self-contained HTML/SVG report."""
    sim, params = _make_synthetic_sim_2d()
    res = simulate_digital_twin(sim, params)
    res_quiet = simulate_digital_twin(
        sim,
        params,
        DigitalTwinConfig(
            vfa_cogging_amp_um=0.0,
            vfa_belt_mesh_amp_um=0.0,
            vfa_pulley_runout_amp_um=0.0,
        ),
    )

    assert len(res.s_wall_mm) >= 64
    assert len(res.z_surface_um) == len(res.s_wall_mm)
    assert math.isfinite(res.vfa_rms_um) and res.vfa_rms_um > 0.0
    assert math.isfinite(res.vfa_peak_um) and res.vfa_peak_um >= res.vfa_rms_um
    assert res.vfa_rms_um > res_quiet.vfa_rms_um

    out_html = tmp_path / "digital_twin_tower.html"
    written = write_digital_twin_html(res, out_html)
    assert written == out_html
    assert out_html.is_file()

    content = out_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert content.count("<svg") >= 3
    assert "Virtual Raking-Light Wall Surface" in content
    assert "Bead Width" in content
    assert "Hotend Block Temp" in content
    # Strictly self-contained (no external URLs other than SVG XML namespace, no JS)
    stripped = content.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in stripped and "https://" not in stripped
    assert "<script" not in content

    metrics = res.summary_metrics()
    for key in (
        "linear_corner_bulge_mm3",
        "recipr_corner_bulge_mm3",
        "pid_peak_droop_c",
        "mpc_peak_droop_c",
        "stock_uncooled_bridge_mm",
        "lookahead_uncooled_bridge_mm",
        "vfa_rms_um",
        "vfa_peak_um",
    ):
        assert key in metrics


@_REQUIRES_KALICO
def test_dual_ouroboros_end_to_end_digital_twin(tmp_path: pathlib.Path):
    """End-to-end Dual-Ouroboros 2D SIL -> Digital Twin Ringing/VFA Tower verification."""
    from printsim.schema.printer import PrinterSpec
    from printsim.sil.gcode_2d import simulate_gcode_2d
    from printsim.sil.kalico_bridge import load_kalico_bundle

    spec = PrinterSpec.from_yaml(SPEC_PATH)
    spec.frame.profile = "extrusion_3030"
    params = PlantParams.from_printer_spec(spec)
    bundle = load_kalico_bundle(KALICO_REPO)

    sim_2d = simulate_gcode_2d(bundle, params)
    dt_500 = simulate_digital_twin(sim_2d, params, DigitalTwinConfig(bowden_length_mm=500.0))
    dt_dd = simulate_digital_twin(sim_2d, params, DigitalTwinConfig(bowden_length_mm=50.0))

    assert dt_500.recipr_corner_bulge_mm3 < dt_500.linear_corner_bulge_mm3
    assert dt_dd.recipr_corner_bulge_mm3 < dt_500.recipr_corner_bulge_mm3
    assert dt_500.mpc_peak_droop_c < dt_500.pid_peak_droop_c
    assert dt_500.lookahead_uncooled_bridge_mm < dt_500.stock_uncooled_bridge_mm
    assert dt_500.vfa_rms_um > 0.0

    html_path = tmp_path / "dual_ouroboros_digital_twin.html"
    write_digital_twin_html(dt_500, html_path)
    assert html_path.is_file()
    assert "<svg" in html_path.read_text(encoding="utf-8")

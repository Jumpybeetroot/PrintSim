"""Tests for the Serval (dderg/kalico) SIL motion-planner benchmark suite."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from printsim.sil.plant import PlantParams
from printsim.sil.serval_bench import (
    SERVAL_FLEET_SPECS,
    CornerDeviationAudit,
    FollowerPAAudit,
    ModeInverseStressReport,
    ServalEvalReport,
    TrajectoryDiffReport,
    audit_corner_deviation,
    audit_follower_pa,
    build_clothoid_corner_trajectory,
    compare_trajectories,
    evaluate_serval_trajectory,
    run_mode_inverse_stress_sweep,
    run_serval_fleet_bench,
    write_serval_diff_html,
)


# ---------------------------------------------------------------------------
# 1. Analytical Ground-Truth Corner Deviation Audit Tests
# ---------------------------------------------------------------------------


def test_audit_corner_deviation_exact_match_zero_error() -> None:
    ref = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0]], dtype=float)
    x = np.concatenate([np.linspace(0.0, 20.0, 101), np.full(100, 20.0)])
    y = np.concatenate([np.zeros(101), np.linspace(0.2, 20.0, 100)])
    t = np.linspace(0.0, 0.2, len(x))

    audit = audit_corner_deviation(x, y, ref, claimed_corner_dev_um=50.0, t_s=t)
    assert isinstance(audit, CornerDeviationAudit)
    assert audit.stray_um < 1e-6
    assert audit.missed_um < 1e-6
    assert audit.worst_geom_err_um < 1e-6
    assert audit.ringing_tail_um < 1e-6
    assert audit.claimed_vs_actual_ratio is not None
    assert audit.claimed_vs_actual_ratio < 1e-6
    assert audit.budget_met is True


def test_audit_corner_deviation_analytical_45deg_chamfer() -> None:
    """Closed-form geometry check on a 90-degree corner chamfered by leg length ``a``.

    For reference L-corner ``(0, 0) -> (L, 0) -> (L, L)`` and chamfer from
    ``(L - a, 0)`` to ``(L, a)``:
    - Farthest point on chamfer from reference legs is midpoint ``(L - a/2, a/2)``,
      giving exact ``stray = a / 2``.
    - Farthest point on reference from chamfer is corner ``(L, 0)``, giving exact
      ``missed = a / sqrt(2)``.
    """
    L = 20.0
    a = 0.200  # 200 um leg chamfer
    ref = np.array([[0.0, 0.0], [L, 0.0], [L, L]], dtype=float)

    leg1_x = np.linspace(0.0, L - a, 200)
    leg1_y = np.zeros_like(leg1_x)
    chamf_x = np.linspace(L - a, L, 51)
    chamf_y = np.linspace(0.0, a, 51)
    leg2_x = np.full(200, L)
    leg2_y = np.linspace(a, L, 200)

    x = np.concatenate([leg1_x, chamf_x[1:], leg2_x[1:]])
    y = np.concatenate([leg1_y, chamf_y[1:], leg2_y[1:]])

    expected_stray_um = (0.5 * a) * 1000.0
    expected_missed_um = (a / math.sqrt(2.0)) * 1000.0

    audit_pass = audit_corner_deviation(x, y, ref, claimed_corner_dev_um=150.0)
    assert audit_pass.stray_um == pytest.approx(expected_stray_um, abs=1.5)
    assert audit_pass.missed_um == pytest.approx(expected_missed_um, abs=2.0)
    assert audit_pass.worst_geom_err_um == pytest.approx(expected_missed_um, abs=2.0)
    assert audit_pass.budget_met is True
    assert audit_pass.claimed_vs_actual_ratio == pytest.approx(
        audit_pass.worst_geom_err_um / 150.0, rel=1e-4
    )

    audit_fail = audit_corner_deviation(x, y, ref, claimed_corner_dev_um=100.0)
    assert audit_fail.budget_met is False
    assert audit_fail.claimed_vs_actual_ratio is not None
    assert audit_fail.claimed_vs_actual_ratio > 1.35


def test_audit_corner_deviation_ringing_tail_and_none_ref() -> None:
    ref = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0]], dtype=float)
    n1, n2 = 150, 250
    t = np.linspace(0.0, 0.2, n1 + n2)
    amp_mm = 0.025  # 25 um ringing on second leg
    x = np.concatenate([np.linspace(0.0, 20.0, n1), 20.0 + amp_mm * np.sin(2.0 * math.pi * 12.0 * np.linspace(0.0, 1.0, n2))])
    y = np.concatenate([np.zeros(n1), np.linspace(0.0, 20.0, n2)])

    audit = audit_corner_deviation(x, y, ref, t_s=t)
    assert audit.ringing_tail_um == pytest.approx(25.0, abs=1.5)

    none_audit = audit_corner_deviation(x, y, None, claimed_corner_dev_um=30.0)
    assert none_audit.worst_geom_err_um == 0.0
    assert none_audit.claimed_vs_actual_ratio is None
    assert none_audit.budget_met is None


# ---------------------------------------------------------------------------
# 2. Follower-Axis Nonlinear PA & Extruder Saturation Tests
# ---------------------------------------------------------------------------


def test_audit_follower_pa_direct_drive_vs_bowden_and_saturation() -> None:
    verts = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)]
    traj = build_clothoid_corner_trajectory(
        verts,
        cruise_vel_mm_s=300.0,
        accel_mm_s2=25000.0,
        corner_dev_um=30.0,
        dt_sample_s=2e-4,
        e_per_mm=0.04,
        name="pa_test",
    )

    dd = audit_follower_pa(traj, e_vmax_mm_s=150.0, e_amax_mm_s2=10000.0, bowden_length_mm=0.0)
    bowden = audit_follower_pa(traj, e_vmax_mm_s=150.0, e_amax_mm_s2=10000.0, bowden_length_mm=400.0)

    assert isinstance(dd, FollowerPAAudit)
    assert dd.available is True
    assert dd.extruder_mode == "direct_drive"
    assert bowden.extruder_mode == "bowden"
    assert dd.peak_e_vel_mm_s > 0.0
    assert bowden.max_corner_blob_mm3 > dd.max_corner_blob_mm3
    assert bowden.bead_width_err_pct >= dd.bead_width_err_pct

    # Tight extruder limits trigger saturation
    sat = audit_follower_pa(traj, e_vmax_mm_s=2.0, e_amax_mm_s2=50.0, bowden_length_mm=0.0)
    assert sat.extruder_saturated is True

    # Missing E channel degrades gracefully
    traj_no_e = build_clothoid_corner_trajectory(
        verts,
        cruise_vel_mm_s=200.0,
        accel_mm_s2=15000.0,
        corner_dev_um=30.0,
        dt_sample_s=2e-4,
        e_per_mm=None,
        name="no_e",
    )
    pa_none = audit_follower_pa(traj_no_e)
    assert pa_none.available is False
    assert pa_none.extruder_saturated is False
    assert pa_none.max_corner_blob_mm3 == 0.0


# ---------------------------------------------------------------------------
# 3. Mode-Inverse Mistuning Sweep, Evaluation, Diff & HTML Report
# ---------------------------------------------------------------------------


def test_mode_inverse_sweep_and_compare_and_html(tmp_path: pathlib.Path) -> None:
    params = PlantParams(name="TestCoreXY", f_x_hz=120.0, f_y_hz=95.0, zeta_x=0.07, zeta_y=0.06)
    verts = [(0.0, 0.0), (15.0, 0.0), (15.0, 15.0)]

    base_traj = build_clothoid_corner_trajectory(
        verts,
        cruise_vel_mm_s=250.0,
        accel_mm_s2=20000.0,
        corner_dev_um=50.0,
        dt_sample_s=2e-4,
        name="baseline_50um",
    )
    cand_traj = build_clothoid_corner_trajectory(
        verts,
        cruise_vel_mm_s=250.0,
        accel_mm_s2=20000.0,
        corner_dev_um=25.0,
        dt_sample_s=2e-4,
        name="candidate_25um",
    )

    sweep = run_mode_inverse_stress_sweep(
        cand_traj,
        params,
        df_grid=(-0.06, 0.0, 0.06),
        include_corners=True,
    )
    assert isinstance(sweep, ModeInverseStressReport)
    assert len(sweep.cases) == 5  # 3 df points + 2 bed corners
    assert sweep.worst_mistuned_err_um >= sweep.nominal_err_um
    assert sweep.drift_amplification_ratio >= 1.0 - 1e-6

    sweep_no_corners = run_mode_inverse_stress_sweep(
        cand_traj,
        params,
        df_grid=(-0.06, 0.0, 0.06),
        include_corners=False,
    )
    assert len(sweep_no_corners.cases) == 3

    eval_rep = evaluate_serval_trajectory(
        cand_traj, params, df_grid=(-0.06, 0.0, 0.06)
    )
    assert isinstance(eval_rep, ServalEvalReport)
    assert eval_rep.printer_name == "TestCoreXY"
    assert "Serval SIL Evaluation" in eval_rep.to_markdown()
    assert isinstance(eval_rep.to_dict(), dict)

    diff = compare_trajectories(
        base_traj, cand_traj, params, df_grid=(-0.06, 0.0, 0.06)
    )
    assert isinstance(diff, TrajectoryDiffReport)
    assert diff.pareto_verdict in {
        "pareto_dominant",
        "pareto_dominated",
        "pareto_tradeoff",
        "equivalent",
        "regressed_missed_steps",
    }
    assert "Serval A/B Trajectory Diff" in diff.to_markdown()
    diff_dict = diff.to_dict()
    assert diff_dict["baseline_name"] == "baseline_50um"
    assert diff_dict["candidate_name"] == "candidate_25um"

    # Self-contained HTML/SVG report for both diff and single-eval modes
    html_diff_path = write_serval_diff_html(
        diff,
        tmp_path / "serval_diff.html",
        baseline_xy_mm=(base_traj.x_mm, base_traj.y_mm),
        candidate_xy_mm=(cand_traj.x_mm, cand_traj.y_mm),
        reference_xy_mm=cand_traj.reference_xy_mm,
    )
    assert html_diff_path.exists()
    text = html_diff_path.read_text(encoding="utf-8")
    assert "<svg" in text
    assert "<polyline" in text
    assert "<rect" in text
    assert "baseline_50um" in text
    assert "candidate_25um" in text

    html_single_path = write_serval_diff_html(eval_rep, tmp_path / "serval_eval.html")
    assert html_single_path.exists()
    assert "TestCoreXY" in html_single_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. Standard 4-Printer Fleet Benchmark Runner
# ---------------------------------------------------------------------------


def test_serval_fleet_specs_exist_and_runner_works() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    assert len(SERVAL_FLEET_SPECS) == 4
    for rel in SERVAL_FLEET_SPECS:
        assert (repo_root / rel).exists(), f"Missing fleet spec: {rel}"

    verts = [(0.0, 0.0), (12.0, 0.0), (12.0, 12.0)]
    base_traj = build_clothoid_corner_trajectory(
        verts,
        cruise_vel_mm_s=200.0,
        accel_mm_s2=15000.0,
        corner_dev_um=40.0,
        dt_sample_s=4e-4,
        name="fleet_base",
    )
    cand_traj = build_clothoid_corner_trajectory(
        verts,
        cruise_vel_mm_s=200.0,
        accel_mm_s2=15000.0,
        corner_dev_um=25.0,
        dt_sample_s=4e-4,
        name="fleet_cand",
    )

    # Single-spec smoke run (keeps test suite fast while exercising full YAML -> PlantParams -> SIL)
    single_res = run_serval_fleet_bench(
        cand_traj,
        fleet_specs=(SERVAL_FLEET_SPECS[0],),
    )
    assert single_res["fleet_count"] == 1
    assert single_res["baseline_name"] is None
    assert len(single_res["printers"]) == 1
    assert "corner_audit" in single_res["printers"][0]

    diff_res = run_serval_fleet_bench(
        cand_traj,
        baseline=base_traj,
        fleet_specs=(SERVAL_FLEET_SPECS[0],),
    )
    assert diff_res["fleet_count"] == 1
    assert diff_res["baseline_name"] == "fleet_base"
    assert "pareto_verdict" in diff_res["printers"][0]

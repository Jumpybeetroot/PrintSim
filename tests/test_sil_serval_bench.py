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
    # Candidate tightens corner_dev_um (50 -> 25 um) at the cost of slower duration,
    # so it must not be classified as equivalent or regressed_missed_steps.
    assert diff.delta_duration_ms > 0.0
    assert diff.pareto_verdict in {"pareto_tradeoff", "pareto_dominated"}
    assert "Serval A/B Trajectory Diff" in diff.to_markdown()
    diff_dict = diff.to_dict()
    assert diff_dict["baseline_name"] == "baseline_50um"
    assert diff_dict["candidate_name"] == "candidate_25um"

    # Comparing identical trajectories must classify as strictly equivalent
    same_diff = compare_trajectories(
        base_traj, base_traj, params, df_grid=(-0.06, 0.0, 0.06)
    )
    assert same_diff.pareto_verdict == "equivalent"

    # Unit-test all 5 Pareto verdict branches directly so none can silently rot
    from types import SimpleNamespace
    from printsim.sil.serval_bench import _classify_pareto_verdict

    ok_rep = SimpleNamespace(mode_inverse_stress=SimpleNamespace(any_missed_steps=False))
    miss_rep = SimpleNamespace(mode_inverse_stress=SimpleNamespace(any_missed_steps=True))
    assert _classify_pareto_verdict(ok_rep, miss_rep, -10.0, -5.0, -5.0) == "regressed_missed_steps"
    assert _classify_pareto_verdict(ok_rep, ok_rep, -10.0, -2.0, 0.0) == "pareto_dominant"
    assert _classify_pareto_verdict(ok_rep, ok_rep, 10.0, 2.0, 0.0) == "pareto_dominated"
    assert _classify_pareto_verdict(ok_rep, ok_rep, -10.0, 5.0, 0.0) == "pareto_tradeoff"
    assert _classify_pareto_verdict(ok_rep, ok_rep, 0.0, 0.0, 0.0) == "equivalent"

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


def test_serval_fleet_bench_uses_per_printer_motors() -> None:
    """Fleet runner must hydrate each printer's own stepper (2WD 24V vs AWD 48V)."""
    verts = [(0.0, 0.0), (15.0, 0.0), (15.0, 15.0)]
    traj = build_clothoid_corner_trajectory(
        verts,
        cruise_vel_mm_s=300.0,
        accel_mm_s2=35000.0,
        corner_dev_um=30.0,
        dt_sample_s=4e-4,
        name="fleet_motor_diff",
    )

    fleet_res = run_serval_fleet_bench(
        traj,
        fleet_specs=(
            "examples/corexy_voron_style.yaml",
            "examples/voron_monolith_awd.yaml",
        ),
    )
    assert fleet_res["fleet_count"] == 2
    voron_2wd, monolith_awd = fleet_res["printers"]

    assert voron_2wd["stepper"]["motors_per_belt"] == 1
    assert voron_2wd["stepper"]["v_bus_v"] == pytest.approx(24.0, abs=0.1)
    assert monolith_awd["stepper"]["motors_per_belt"] == 2
    assert monolith_awd["stepper"]["v_bus_v"] == pytest.approx(48.0, abs=0.1)
    assert voron_2wd["stepper"]["holding_torque_nm"] != monolith_awd["stepper"]["holding_torque_nm"]

    # 2WD 24V Voron must have significantly higher torque utilization than 48V AWD Monolith
    voron_torque = float(voron_2wd["nominal_sim"]["peak_torque_util_pct"])
    monolith_torque = float(monolith_awd["nominal_sim"]["peak_torque_util_pct"])
    assert voron_torque > monolith_torque * 1.5


def test_cli_sil_serval_fleet_writes_html_report(tmp_path: pathlib.Path) -> None:
    """`sil-serval --fleet --report-html` writes a valid fleet HTML/SVG report."""
    from typer.testing import CliRunner

    from printsim.cli import app
    from printsim.sil.trajectory_io import save_trajectory_npz

    verts = [(140.0, 140.0), (160.0, 140.0), (160.0, 160.0), (140.0, 160.0), (140.0, 140.0)]
    traj = build_clothoid_corner_trajectory(
        verts,
        cruise_vel_mm_s=250.0,
        accel_mm_s2=6000.0,
        corner_dev_um=60.0,
        dt_sample_s=4e-4,
        name="fleet_html_smoke",
    )
    traj_path = save_trajectory_npz(traj, tmp_path / "smoke.npz")
    html_path = tmp_path / "fleet_report.html"

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "sil-serval",
            "examples/voron_monolith_awd.yaml",
            "--trajectory",
            str(traj_path),
            "--fleet",
            "--strict",
            "--report-html",
            str(html_path),
        ],
    )
    assert res.exit_code == 0, res.output
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "Serval SIL Regression Fleet Report" in html_text
    assert "24.0 V" in html_text
    assert "48.0 V" in html_text


def test_cli_sil_json_runs_wire_plant_and_nonlinear_belt_and_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """`printsim sil --json` must run --wire-plant and --nonlinear-belt and exit 1 on wire-plant failure."""
    import json
    from types import SimpleNamespace

    from typer.testing import CliRunner

    import printsim.sil as sil_pkg
    from printsim.cli import app

    fake_report = SimpleNamespace(
        passed=True,
        printer_name="MockPrinter",
        plant={
            "f_y_hz": 90.0,
            "zeta_y": 0.05,
            "m_y_g": 650.0,
            "f_x_hz": 120.0,
            "zeta_x": 0.05,
            "m_x_g": 220.0,
            "foc_vel_bw_hz": 450.0,
            "i_peak_max_a": 3.5,
            "v_bus_usable_v": 44.0,
        },
        scenarios=[],
        to_dict=lambda: {"printer_name": "MockPrinter", "passed": True, "scenarios": []},
        to_json=lambda: json.dumps({"printer_name": "MockPrinter", "passed": True, "scenarios": []}),
    )
    fake_wp = SimpleNamespace(
        passed=False,
        plant_mode="foc",
        step_timing=SimpleNamespace(total_steps=1234),
        max_contour_err_um=95.0,
        p95_contour_err_um=42.0,
        peak_tracking_lag_um=60.0,
        missed_steps=3,
        to_dict=lambda: {"passed": False, "plant_mode": "foc", "missed_steps": 3},
    )
    fake_nb = SimpleNamespace(
        regimes=[],
        to_dict=lambda: {"regimes": [{"label": "center", "nonlinear_peak_error_um": 18.2}]},
    )

    calls: list[str] = []
    monkeypatch.setattr(sil_pkg, "resolve_kalico_repo", lambda k: tmp_path)
    monkeypatch.setattr(sil_pkg, "run_virtual_bench", lambda **kw: fake_report)
    monkeypatch.setattr(
        sil_pkg,
        "generate_dual_ouroboros_batch_cfg",
        lambda **kw: "[stepper_x]\n",
    )

    def _fake_wire(*args, **kwargs):
        calls.append("wire_plant")
        return fake_wp

    def _fake_nb(*args, **kwargs):
        calls.append("nonlinear_belt")
        return fake_nb

    monkeypatch.setattr(sil_pkg, "replay_klippy_batch_to_plant", _fake_wire)
    monkeypatch.setattr(sil_pkg, "compare_linear_vs_nonlinear_sil", _fake_nb)

    runner = CliRunner()
    res_json = runner.invoke(
        app,
        [
            "sil",
            "examples/voron_monolith_awd.yaml",
            "--wire-plant",
            "--nonlinear-belt",
            "--json",
        ],
    )
    assert res_json.exit_code == 1, res_json.output
    assert calls == ["wire_plant", "nonlinear_belt"]
    payload = json.loads(res_json.stdout)
    assert payload["passed"] is False
    assert payload["wire_plant"]["missed_steps"] == 3
    assert payload["nonlinear_belt"]["regimes"][0]["label"] == "center"

    # Non-JSON mode must also exit 1 when wire-plant fails
    calls.clear()
    res_text = runner.invoke(
        app,
        [
            "sil",
            "examples/voron_monolith_awd.yaml",
            "--wire-plant",
        ],
    )
    assert res_text.exit_code == 1, res_text.output
    assert calls == ["wire_plant"]


def test_dual_ouroboros_spec_bfe_gear_ratio() -> None:
    """Dual-Ouroboros reference spec BFE extruder gear_ratio matches 37:17 in printer.cfg."""
    from printsim.schema.printer import PrinterSpec

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    spec = PrinterSpec.from_yaml(repo_root / "docs" / "dual_ouroboros_reference_spec.yaml")
    assert spec.toolhead.extruder.gear_ratio == pytest.approx(37.0 / 17.0, abs=1e-3)

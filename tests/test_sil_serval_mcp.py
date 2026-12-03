"""Tests for Serval SIL v1 MCP tools and `printsim sil-serval` CLI command."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from printsim import mcp_server
from printsim.cli import app
from printsim.mcp_server import dispatch_tool
from printsim.sil import build_clothoid_corner_trajectory, save_trajectory_npz

SPEC_PATH = "examples/voron_monolith_awd.yaml"
SQUARE_WAYPOINTS = [
    (140.0, 140.0),
    (160.0, 140.0),
    (160.0, 160.0),
    (140.0, 160.0),
    (140.0, 140.0),
]


def test_mcp_tool_schemas_registered() -> None:
    """Verify Serval SIL MCP tools are registered with valid JSON schemas."""
    tools_by_name = {t["name"]: t for t in mcp_server.TOOLS_SCHEMA}

    assert "evaluate_serval_trajectory" in tools_by_name
    assert "compare_serval_trajectories" in tools_by_name

    eval_tool = tools_by_name["evaluate_serval_trajectory"]
    assert eval_tool.get("description")
    eval_schema = eval_tool["inputSchema"]
    assert eval_schema["type"] == "object"
    eval_props = eval_schema["properties"]
    for key in ("spec_path", "trajectory_path", "drive_type", "bowden_length_mm", "fleet"):
        assert key in eval_props
    assert eval_props["drive_type"]["enum"] == ["open_loop_stepper", "foc_closed_loop"]
    assert eval_schema["required"] == []

    cmp_tool = tools_by_name["compare_serval_trajectories"]
    assert cmp_tool.get("description")
    cmp_schema = cmp_tool["inputSchema"]
    assert cmp_schema["type"] == "object"
    cmp_props = cmp_schema["properties"]
    for key in (
        "spec_path",
        "baseline_path",
        "candidate_path",
        "drive_type",
        "report_html_path",
    ):
        assert key in cmp_props
    assert cmp_props["drive_type"]["enum"] == ["open_loop_stepper", "foc_closed_loop"]
    assert set(cmp_schema["required"]) == {"baseline_path", "candidate_path"}


def test_mcp_evaluate_serval_builtin_open_loop_and_foc() -> None:
    """Evaluate built-in clothoid on both open-loop stepper and closed-loop FOC plants."""
    for drive_type in ("open_loop_stepper", "foc_closed_loop"):
        res = dispatch_tool(
            "evaluate_serval_trajectory",
            {
                "spec_path": SPEC_PATH,
                "drive_type": drive_type,
            },
        )
        # Must be strictly JSON-serializable with no NaN/Inf
        serialized = json.dumps(res, allow_nan=False)
        assert len(serialized) > 100

        assert res["drive_mode"] == drive_type
        assert res["duration_s"] > 0.0
        assert isinstance(res["passed"], bool)

        ca = res["corner_audit"]
        for key in ("stray_um", "missed_um", "worst_geom_err_um", "ringing_tail_um"):
            assert key in ca
            assert ca[key] >= 0.0

        ms = res["mode_inverse_stress"]
        assert ms["nominal_err_um"] >= 0.0
        assert ms["worst_mistuned_err_um"] >= 0.0
        assert isinstance(ms["any_missed_steps"], bool)
        assert len(ms["cases"]) > 0

        pa = res["follower_pa"]
        assert pa["extruder_mode"] == "direct_drive"
        assert isinstance(pa["available"], bool)

        assert isinstance(res["continuity"], dict)


def test_mcp_evaluate_serval_custom_json_and_csv(tmp_path: Path) -> None:
    """Load and evaluate custom piecewise-cubic JSON and sampled CSV trajectories."""
    # 1. Piecewise-cubic JSON: smooth 2-segment C2 ramp + decel along X with gentle Y turn and E
    # Segment 1 (t in [0, 0.05]): x(u) = 140 + 2000*u^2 - 13333.333333*u^3 (starts at v=0, ends at u=0.05 with v=100, a=0)
    # Segment 2 (t in [0.05, 0.10]): x(u) = 143.3333333333 + 100*u - 13333.333333*u^3 ...
    # Even simpler: symmetric Hermite cubic from rest to rest over dt=0.05s:
    # p(u) = p0 + 3*L*(u/T)^2 - 2*L*(u/T)^3 => v(0)=0, v(T)=0, p(T)=p0+L
    T = 0.05
    Lx = 10.0
    Ly = 10.0
    Le = 0.8
    cubic_payload = {
        "name": "custom_cubic_l_corner",
        "claimed_corner_dev_um": 50.0,
        "reference_xy_mm": [[140.0, 140.0], [150.0, 140.0], [150.0, 150.0]],
        "axes": {
            "x": [
                {
                    "t0_s": 0.0,
                    "dt_s": T,
                    "c0": 140.0,
                    "c1": 0.0,
                    "c2": 3.0 * Lx / (T**2),
                    "c3": -2.0 * Lx / (T**3),
                },
                {
                    "t0_s": T,
                    "dt_s": T,
                    "c0": 150.0,
                    "c1": 0.0,
                    "c2": 0.0,
                    "c3": 0.0,
                },
            ],
            "y": [
                {
                    "t0_s": 0.0,
                    "dt_s": T,
                    "c0": 140.0,
                    "c1": 0.0,
                    "c2": 0.0,
                    "c3": 0.0,
                },
                {
                    "t0_s": T,
                    "dt_s": T,
                    "c0": 140.0,
                    "c1": 0.0,
                    "c2": 3.0 * Ly / (T**2),
                    "c3": -2.0 * Ly / (T**3),
                },
            ],
            "e": [
                {
                    "t0_s": 0.0,
                    "dt_s": T,
                    "c0": 0.0,
                    "c1": 0.0,
                    "c2": 3.0 * Le / (T**2),
                    "c3": -2.0 * Le / (T**3),
                },
                {
                    "t0_s": T,
                    "dt_s": T,
                    "c0": Le,
                    "c1": 0.0,
                    "c2": 3.0 * Le / (T**2),
                    "c3": -2.0 * Le / (T**3),
                },
            ],
        },
    }
    json_path = tmp_path / "custom_cubic.json"
    json_path.write_text(json.dumps(cubic_payload), encoding="utf-8")

    res_json = dispatch_tool(
        "evaluate_serval_trajectory",
        {
            "spec_path": SPEC_PATH,
            "trajectory_path": str(json_path),
            "bowden_length_mm": 0.0,
        },
    )
    json.dumps(res_json, allow_nan=False)
    assert res_json["trajectory_name"] == "custom_cubic_l_corner"
    assert res_json["duration_s"] > 0.0
    assert res_json["follower_pa"]["extruder_mode"] == "direct_drive"
    assert "x" in res_json["continuity"]
    assert "y" in res_json["continuity"]

    # 2. Sampled CSV trajectory with bowden_length_mm=500.0
    traj = build_clothoid_corner_trajectory(
        [(140.0, 140.0), (160.0, 140.0), (160.0, 160.0)],
        cruise_vel_mm_s=250.0,
        accel_mm_s2=20000.0,
        corner_dev_um=30.0,
        name="sampled_csv_corner",
    )
    csv_path = tmp_path / "sampled_corner.csv"
    e_arr = traj.e_mm if traj.e_mm is not None else np.linspace(0.0, 1.5, len(traj.t_s))
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t_s", "x_mm", "y_mm", "e_mm"])
        for t, x, y, e in zip(traj.t_s, traj.x_mm, traj.y_mm, e_arr):
            writer.writerow([f"{t:.6f}", f"{x:.6f}", f"{y:.6f}", f"{e:.6f}"])

    res_csv = dispatch_tool(
        "evaluate_serval_trajectory",
        {
            "spec_path": SPEC_PATH,
            "trajectory_path": str(csv_path),
            "bowden_length_mm": 500.0,
        },
    )
    json.dumps(res_csv, allow_nan=False)
    assert res_csv["trajectory_name"] == "sampled_corner"
    assert res_csv["duration_s"] > 0.0
    assert res_csv["follower_pa"]["extruder_mode"] == "bowden"
    assert res_csv["follower_pa"]["available"] is True


def test_mcp_compare_serval_trajectories_and_html(tmp_path: Path) -> None:
    """Compare two clothoid trajectories via MCP and emit HTML/SVG visual diff report."""
    base_traj = build_clothoid_corner_trajectory(
        SQUARE_WAYPOINTS,
        cruise_vel_mm_s=300.0,
        accel_mm_s2=30000.0,
        corner_dev_um=20.0,
        name="clothoid_20um",
    )
    cand_traj = build_clothoid_corner_trajectory(
        SQUARE_WAYPOINTS,
        cruise_vel_mm_s=300.0,
        accel_mm_s2=30000.0,
        corner_dev_um=45.0,
        name="clothoid_45um",
    )
    base_path = save_trajectory_npz(base_traj, tmp_path / "base_20um.npz")
    cand_path = save_trajectory_npz(cand_traj, tmp_path / "cand_45um.npz")
    html_path = tmp_path / "serval_diff.html"

    res = dispatch_tool(
        "compare_serval_trajectories",
        {
            "spec_path": SPEC_PATH,
            "baseline_path": str(base_path),
            "candidate_path": str(cand_path),
            "drive_type": "open_loop_stepper",
            "report_html_path": str(html_path),
        },
    )
    json.dumps(res, allow_nan=False)

    assert isinstance(res["pareto_verdict"], str) and len(res["pareto_verdict"]) > 0
    assert isinstance(res["delta_duration_ms"], (int, float))
    assert np.isfinite(res["delta_duration_ms"])
    assert res["baseline_name"] == "clothoid_20um"
    assert res["candidate_name"] == "clothoid_45um"
    assert "baseline" in res and "candidate" in res

    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert res["report_html_path"] == str(html_path)


def test_cli_sil_serval_json_and_html(tmp_path: Path) -> None:
    """Run `printsim sil-serval` with `--json` and `--report-html` flags."""
    runner = CliRunner()

    res_json = runner.invoke(app, ["sil-serval", SPEC_PATH, "--json"])
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.stdout)
    assert payload["drive_mode"] == "open_loop_stepper"
    assert "corner_audit" in payload
    assert "mode_inverse_stress" in payload
    assert "follower_pa" in payload
    assert "continuity" in payload

    html_path = tmp_path / "cli_serval_report.html"
    res_html = runner.invoke(
        app, ["sil-serval", SPEC_PATH, "--report-html", str(html_path)]
    )
    assert res_html.exit_code == 0, res_html.output
    assert html_path.is_file()
    assert "<svg" in html_path.read_text(encoding="utf-8")


def test_cli_sil_serval_compare_and_strict(tmp_path: Path) -> None:
    """Verify `--compare` A/B output and `--strict` non-zero exit on budget violation."""
    runner = CliRunner()

    base_traj = build_clothoid_corner_trajectory(
        SQUARE_WAYPOINTS,
        cruise_vel_mm_s=300.0,
        accel_mm_s2=30000.0,
        corner_dev_um=20.0,
        name="cli_base_20um",
    )
    cand_traj = build_clothoid_corner_trajectory(
        SQUARE_WAYPOINTS,
        cruise_vel_mm_s=300.0,
        accel_mm_s2=30000.0,
        corner_dev_um=45.0,
        name="cli_cand_45um",
    )
    base_path = save_trajectory_npz(base_traj, tmp_path / "cli_base.npz")
    cand_path = save_trajectory_npz(cand_traj, tmp_path / "cli_cand.npz")

    res_cmp = runner.invoke(
        app,
        [
            "sil-serval",
            SPEC_PATH,
            "--trajectory",
            str(cand_path),
            "--compare",
            str(base_path),
            "--json",
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.output
    cmp_payload = json.loads(res_cmp.stdout)
    assert isinstance(cmp_payload["pareto_verdict"], str) and cmp_payload["pareto_verdict"]
    assert isinstance(cmp_payload["delta_duration_ms"], (int, float))

    # Built-in unshaped 40k clothoid exceeds its claimed 30 um corner_deviation budget
    res_strict = runner.invoke(app, ["sil-serval", SPEC_PATH, "--strict"])
    assert res_strict.exit_code == 1, res_strict.output

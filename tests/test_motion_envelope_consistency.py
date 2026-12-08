"""Wave 1C acceptance & physics tests: Unified Physically Achievable Motion Envelope (Rank 1).

Verifies that shaper/vibration, drive/motor, belt, and physically achievable acceleration
limits remain explicitly separated and that zero-travel / stalled-axis states propagate
consistently through evaluator motion_limits, signoff workspace_fea + readiness checks,
virtual print feasibility/scoring, and CLI summaries.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from printsim.cli import app as cli_app
from printsim.engine.evaluator import evaluate_printer
from printsim.engine.signoff import run_signoff_verification
from printsim.schema.printer import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"

BASE_X_MOVE_GCODE = "\n".join(
    [
        "G90",
        "M83",
        "M204 S1000",
        "G1 X100 E3 F600",
    ]
)


def _stalled_hybrid_renocart() -> PrinterSpec:
    """Exact Rank 1 repro from docs/RESEARCH_PRIORITIES_2026-12-04.md."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "box_cartesian_renocart.yaml")
    spec.gantry.x_drive_kind = "linear_motor"
    spec.gantry.linear_motor.peak_force_n = 5.0
    spec.issues.binding_rail_n = 25.0
    return spec


def test_stalled_hybrid_renocart_signoff_and_evaluator_consistency(tmp_path: Path) -> None:
    """Rank 1 acceptance test: stalled hybrid Renocart reports 0 achievable motion everywhere,
    flags the commanded X move as infeasible (quality != 100), and still exposes shaper-only limit.
    """
    spec = _stalled_hybrid_renocart()
    spec_path = tmp_path / "stalled_renocart.yaml"
    spec_path.write_text(spec.to_yaml(), encoding="utf-8")
    gcode_path = tmp_path / "base_x.gcode"
    gcode_path.write_text(BASE_X_MOVE_GCODE, encoding="utf-8")

    # 1. Sign-off verification (fast mesh settings for deterministic CI speed)
    signoff = run_signoff_verification(
        spec,
        deep_mesh_n=4,
        deep_bed_mesh_n=8,
        workspace_grid_n=2,
        include_z_extremes=True,
        max_uncertainty_groups=2,
    )

    ws = signoff["workspace_fea"]
    deep_ml = signoff["deep_simulation"]["motion_limits"]
    top_ml = signoff["motion_limits"]

    # Unified motion_limits: 0 achievable, stalled X, explicit separation of shaper/motor/belt
    for ml in (deep_ml, top_ml):
        assert ml["achievable_max_accel_mm_s2"] == 0.0
        assert ml["motor_max_accel_mm_s2"] == 0.0
        assert ml["belt_max_accel_mm_s2"] > 0.0
        assert 8000.0 <= ml["shaper_max_accel_mm_s2"] <= 18000.0
        assert ml["accel_limiting_factor"] == "motor"
        assert ml["motion_feasible"] is False
        assert ml["is_stalled"] is True
        assert ml["stalled_axes"] == ["X"]
        assert ml["achievable_travel_velocity_mm_s"] == 0.0
        assert ml["achievable_print_velocity_mm_s"] == 0.0
        assert ml["axes"]["x"]["achievable_max_accel_mm_s2"] == 0.0
        assert ml["axes"]["x"]["is_stalled"] is True
        assert ml["axes"]["y"]["achievable_max_accel_mm_s2"] > 0.0
        assert ml["axes"]["y"]["is_stalled"] is False

    # Workspace FEA must propagate 0 achievable accel while keeping shaper-only limit for diagnosis
    assert ws["worst_case_safe_accel_mm_s2"] == 0.0
    assert ws["center_safe_accel_mm_s2"] == 0.0
    assert ws["worst_case_achievable_accel_mm_s2"] == 0.0
    assert ws["center_achievable_accel_mm_s2"] == 0.0
    assert ws["worst_case_motor_accel_mm_s2"] == 0.0
    assert ws["worst_case_belt_accel_mm_s2"] > 0.0
    assert 8000.0 <= ws["worst_case_shaper_accel_mm_s2"] <= 18000.0
    assert 8000.0 <= ws["center_shaper_accel_mm_s2"] <= 18000.0
    assert ws["accel_limiting_factor"] == "motor"
    assert ws["motion_feasible"] is False
    assert ws["is_stalled"] is True
    assert ws["stalled_axes"] == ["X"]
    assert all(val == 0.0 for row in ws["safe_accel_grid_mm_s2"] for val in row)
    assert all(val >= 8000.0 for row in ws["shaper_accel_grid_mm_s2"] for val in row)
    assert all(row["safe_accel_mm_s2"] == 0.0 for row in ws["z_sweep"])
    assert all(row["shaper_max_accel_mm_s2"] >= 8000.0 for row in ws["z_sweep"])

    # Uncertainty bands keep shaper band for diagnosis and clamp achievable band to 0
    assert signoff["uncertainty"]["bands"]["achievable_max_accel_mm_s2"]["nominal"] == 0.0
    assert signoff["uncertainty"]["bands"]["achievable_max_accel_mm_s2"]["p95"] == 0.0
    assert signoff["uncertainty"]["bands"]["shaper_max_accel_mm_s2"]["nominal"] >= 8000.0

    # Sign-off readiness verdict must fail on stalled motion
    assert signoff["verdict"] == "fail"
    checks_by_id = {c["id"]: c for c in signoff["checks"]}
    assert checks_by_id["workspace_uniformity"]["status"] == "fail"
    assert checks_by_id["mechanical_margins"]["status"] == "fail"

    # 2. Evaluate via CLI `--gcode --json --no-segments` (exact repro workflow)
    runner = CliRunner()
    eval_res = runner.invoke(
        cli_app,
        [
            "evaluate",
            str(spec_path),
            "--gcode",
            str(gcode_path),
            "--json",
            "--no-segments",
        ],
    )
    assert eval_res.exit_code == 0, eval_res.output
    payload = json.loads(eval_res.output)

    ml_eval = payload["motion_limits"]
    vp = payload["virtual_print"]
    assert ml_eval["achievable_max_accel_mm_s2"] == 0.0
    assert ml_eval["motor_max_accel_mm_s2"] == 0.0
    assert 8000.0 <= ml_eval["shaper_max_accel_mm_s2"] <= 18000.0
    assert ml_eval["is_stalled"] is True
    assert ml_eval["stalled_axes"] == ["X"]

    # Commanded X move is flagged infeasible and never awarded 100/100,
    # while theoretical duration is still preserved for diagnosis.
    assert vp["motion_feasible"] is False
    assert vp["infeasible_segments"] == 1
    assert vp["infeasible_length_mm"] == pytest.approx(100.0, abs=1e-2)
    assert vp["infeasible_axes"] == ["X"]
    assert vp["stalled_axes"] == ["X"]
    assert vp["step_skip_segments"] >= 1
    assert vp["print_quality_score"] == 0.0
    assert vp["print_quality_score"] != 100.0
    assert vp["quality_score_status"] == "infeasible_motion"
    assert vp["theoretical_time_s"] == pytest.approx(10.0, abs=0.2)
    assert vp["total_time_s"] == pytest.approx(10.0, abs=0.2)
    assert payload["scores"]["print_quality"] == 0.0

    # Default benchmark cube on the stalled machine also gets 0 print quality (not lifted by cooling adj)
    rep_default = evaluate_printer(spec, panel_mesh_n=2, include_advanced_analysis=False)
    assert rep_default.virtual_print.motion_feasible is False
    assert rep_default.virtual_print.print_quality_score == 0.0
    assert rep_default.scores.print_quality == 0.0

    # 3. CLI human-readable summaries expose both achievable (0) and shaper-only limits
    eval_text = runner.invoke(cli_app, ["evaluate", str(spec_path), "--gcode", str(gcode_path)])
    assert eval_text.exit_code == 0, eval_text.output
    assert "Motion Envelope" in eval_text.output
    assert "Achievable: 0 mm/s^2" in eval_text.output
    assert "STALLED: X" in eval_text.output
    assert "INFEASIBLE" in eval_text.output
    assert "Theoretical time" in eval_text.output

    signoff_text = runner.invoke(
        cli_app,
        [
            "signoff",
            str(spec_path),
            "--mesh-n",
            "4",
            "--bed-mesh-n",
            "8",
            "--grid-n",
            "2",
            "--no-z-extremes",
        ],
    )
    assert signoff_text.exit_code == 0, signoff_text.output
    assert "Achievable 0 mm/s" in signoff_text.output
    assert "STALLED: X" in signoff_text.output
    assert "Shaper" in signoff_text.output


def test_per_axis_stall_isolation_and_travel_move_infeasibility() -> None:
    """On an X-stalled independent Cartesian machine, travel on X is infeasible while pure-Y motion is feasible."""
    spec = _stalled_hybrid_renocart()

    # Travel-only move along stalled X is infeasible
    x_travel = "G90\nM204 S1000\nG0 X100 F6000\n"
    rep_travel = evaluate_printer(
        spec, gcode_text=x_travel, panel_mesh_n=2, include_advanced_analysis=False
    )
    vp_travel = rep_travel.virtual_print
    assert vp_travel.motion_feasible is False
    assert vp_travel.infeasible_segments == 1
    assert vp_travel.infeasible_axes == ["X"]
    assert vp_travel.quality_score_status == "infeasible_motion"
    assert vp_travel.print_quality_score == 0.0
    assert vp_travel.segments[0].motion_feasible is False
    assert "infeasible_motion" in vp_travel.segments[0].defects

    # Pure-Y move does not command the stalled X axis, so the Y move itself is feasible,
    # while the machine envelope still reports X stalled (achievable_max_accel_mm_s2 == 0).
    y_only = "G90\nM83\nM204 S1000\nG1 Y100 E3 F600\n"
    rep_y = evaluate_printer(
        spec, gcode_text=y_only, panel_mesh_n=2, include_advanced_analysis=False
    )
    assert rep_y.motion_limits is not None
    assert rep_y.motion_limits["achievable_max_accel_mm_s2"] == 0.0
    assert rep_y.motion_limits["stalled_axes"] == ["X"]
    assert rep_y.virtual_print.motion_feasible is True
    assert rep_y.virtual_print.infeasible_segments == 0
    assert rep_y.virtual_print.stalled_axes == ["X"]
    assert rep_y.virtual_print.print_quality_score > 0.0


def test_belt_stalled_and_velocity_stalled_machines_propagate_zero_travel() -> None:
    """Belt slip (belt_max_accel == 0) and zero sustained cruise velocity both propagate stalled state."""
    # Case A: Belt-stalled bedslinger (pretension too low -> belt_max_accel == 0)
    bed_spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    bed_spec.gantry.belt.pretension_n = 1.0
    rep_belt = evaluate_printer(
        bed_spec, gcode_text=BASE_X_MOVE_GCODE, panel_mesh_n=2, include_advanced_analysis=False
    )
    ml_belt = rep_belt.motion_limits
    assert ml_belt is not None
    assert ml_belt["belt_max_accel_mm_s2"] == 0.0
    assert ml_belt["achievable_max_accel_mm_s2"] == 0.0
    assert ml_belt["shaper_max_accel_mm_s2"] > 0.0
    assert ml_belt["accel_limiting_factor"] == "belt"
    assert ml_belt["is_stalled"] is True
    assert rep_belt.virtual_print.motion_feasible is False
    assert rep_belt.virtual_print.belt_slip_segments >= 1
    assert rep_belt.virtual_print.print_quality_score == 0.0
    assert rep_belt.virtual_print.quality_score_status == "infeasible_motion"

    # Case B: Linear motor with peak thrust > drag but continuous thrust < drag (zero sustained travel)
    vel_spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "box_cartesian_renocart.yaml")
    vel_spec.gantry.x_drive_kind = "linear_motor"
    vel_spec.gantry.linear_motor.peak_force_n = 40.0
    vel_spec.gantry.linear_motor.continuous_force_n = 2.0
    vel_spec.issues.binding_rail_n = 10.0
    rep_vel = evaluate_printer(
        vel_spec, gcode_text=BASE_X_MOVE_GCODE, panel_mesh_n=2, include_advanced_analysis=False
    )
    ml_vel = rep_vel.motion_limits
    assert ml_vel is not None
    assert ml_vel["motor_max_velocity_mm_s"] == 0.0
    assert ml_vel["achievable_max_accel_mm_s2"] == 0.0
    assert ml_vel["motor_max_accel_mm_s2"] > 0.0  # Peak-thrust accel still exposed for diagnosis
    assert ml_vel["shaper_max_accel_mm_s2"] > 0.0
    assert ml_vel["is_stalled"] is True
    assert ml_vel["stalled_axes"] == ["X"]
    assert rep_vel.virtual_print.motion_feasible is False
    assert rep_vel.virtual_print.print_quality_score == 0.0


def test_healthy_printer_envelope_consistent_across_evaluator_and_signoff() -> None:
    """On a healthy machine, evaluator and signoff agree on achievable, shaper, motor, and belt limits."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    rep = evaluate_printer(
        spec, gcode_text=BASE_X_MOVE_GCODE, panel_mesh_n=3, include_advanced_analysis=False
    )
    ml = rep.motion_limits
    assert ml is not None
    assert ml["is_stalled"] is False
    assert ml["motion_feasible"] is True
    assert ml["stalled_axes"] == []
    assert ml["achievable_max_accel_mm_s2"] == min(
        ml["shaper_max_accel_mm_s2"],
        ml["motor_max_accel_mm_s2"],
        ml["belt_max_accel_mm_s2"],
    )
    assert ml["achievable_max_accel_mm_s2"] > 0.0
    assert rep.virtual_print.motion_feasible is True
    assert rep.virtual_print.infeasible_segments == 0
    assert rep.virtual_print.print_quality_score > 0.0

    signoff = run_signoff_verification(
        spec,
        deep_mesh_n=4,
        deep_bed_mesh_n=8,
        workspace_grid_n=2,
        include_z_extremes=False,
        max_uncertainty_groups=1,
    )
    ws = signoff["workspace_fea"]
    assert ws["is_stalled"] is False
    assert ws["motion_feasible"] is True
    assert ws["center_safe_accel_mm_s2"] == pytest.approx(ml["achievable_max_accel_mm_s2"], abs=1.0)
    assert ws["center_shaper_accel_mm_s2"] == pytest.approx(ml["shaper_max_accel_mm_s2"], abs=1.0)
    assert ws["worst_case_safe_accel_mm_s2"] <= ws["center_safe_accel_mm_s2"] + 1e-6

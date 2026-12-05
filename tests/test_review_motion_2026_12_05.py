"""End-to-end motion and benchmark regressions from the December 5 physics review."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from printsim.cli import app
from printsim.engine.evaluator import evaluate_printer
from printsim.engine.manifest import build_run_manifest, replay_from_manifest
from printsim.engine.sweep import run_sweep
from printsim.fea.modal import solve_modal_fea
from printsim.gcode.ballbar import simulate_time_domain_metrology
from printsim.gcode.simulator import simulate_gcode
from printsim.gcode.trajectory import gcode_trajectory
from printsim.geometry import build_assembly
from printsim.schema import PrinterSpec
from printsim.schema.printer import BeltSpec
from printsim.sil.serval_bench import audit_corner_deviation


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
BEDSLINGER = EXAMPLES / "cartesian_bedslinger.yaml"


def test_independent_belt_limit_reaches_virtual_print():
    spec = PrinterSpec.from_yaml(BEDSLINGER)
    spec.gantry.y_belt = spec.gantry.belt.model_copy(update={"pretension_n": 1.0})
    gcode = "M204 S1000\nG1 X100 E1 F600"
    report = evaluate_printer(spec, gcode_text=gcode, include_advanced_analysis=False, part_fields=False)
    limits = report.motion_limits
    assert limits["axes"]["x"]["achievable_max_accel_mm_s2"] > 1000
    assert limits["axes"]["y"]["achievable_max_accel_mm_s2"] == 0
    assert report.virtual_print.motion_feasible and report.virtual_print.belt_slip_segments == 0
    assembly = build_assembly(spec)
    for move, expected in [(gcode, []), ("G1 Y100 E1 F600", ["Y"]), ("G1 X50 Y50 E1 F600", ["Y"])]:
        result = simulate_gcode(move, assembly, report.modal_fea, report.kinematics, report.thermal)
        assert result.infeasible_axes == expected
        assert bool(result.belt_slip_segments) == bool(expected)


@pytest.mark.parametrize("prefix", ["G1 Z30 F60", "M83\nG1 E-3 F60", "G4 P3000"])
def test_belt_trajectory_preserves_stationary_xy_time(prefix):
    spec = PrinterSpec.from_yaml(BEDSLINGER)
    trace = gcode_trajectory(prefix + "\nG1 X10 F600", spec.kinematics, dt_s=0.001, max_duration_s=1.5)
    assert trace.meta["truncated"]
    assert trace.move_end_s == pytest.approx(1.5)
    assert np.all(trace.pos_m == 0) and np.all(trace.vel_m_s == 0)


def test_linear_drives_do_not_acquire_belt_reversal_play():
    spec = PrinterSpec.from_yaml(EXAMPLES / "box_cartesian_renocart.yaml")
    spec.gantry.x_drive_kind = spec.gantry.y_drive_kind = "linear_motor"
    results = []
    for belt in (BeltSpec(type="gt2_6mm"), BeltSpec(type="htd3m_15mm", pulley_teeth=60, pretension_n=90)):
        spec.gantry.belt = spec.gantry.y_belt = belt
        assembly = build_assembly(spec)
        results.append(simulate_time_domain_metrology(assembly, solve_modal_fea(assembly), shaper_name="NONE"))
    for result in results:
        assert result.reversal_backlash_um == 0
    assert results[0].circularity_gxy_um == pytest.approx(results[1].circularity_gxy_um)

    # In the hybrid configuration the sole installed Y belt defines reversal play.
    spec.gantry.y_drive_kind = "belt"
    reversal_play = []
    for belt_type in ("gt2_6mm", "htd3m_15mm"):
        spec.gantry.y_belt = BeltSpec(type=belt_type)
        assembly = build_assembly(spec)
        result = simulate_time_domain_metrology(assembly, solve_modal_fea(assembly), shaper_name="NONE")
        reversal_play.append(result.reversal_backlash_um)
    assert 0 < reversal_play[0] < reversal_play[1]


@pytest.mark.parametrize("ratio", [0.0, 0.5])
def test_public_sweep_and_replay_apply_cruise_ratio(tmp_path, ratio):
    spec = PrinterSpec.from_yaml(BEDSLINGER)
    gcode = "M204 S1000\n" + "\n".join(["G1 X10 F6000", "G1 X0 F6000"] * 5)
    options = dict(gcode_text=gcode, minimum_cruise_ratio=ratio, include_advanced_analysis=False, part_fields=False)
    manifest = build_run_manifest(spec, **options, bundle_spec=True, bundle_gcode=True)
    peak = math.sqrt(1000 * 10 * (1 - ratio))
    expected = 10 * (2 * peak / 1000 + ratio * 10 / peak)
    assert replay_from_manifest(manifest).virtual_print.total_time_s == pytest.approx(expected)
    config = {**options, "base_spec": str(BEDSLINGER), "cases": [{"label": "base", "overrides": {}}]}
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(config))
    case = run_sweep(path, out_dir=tmp_path / "out", workers=1, use_cache=False).cases[0]
    assert case.status == "ok", case.error
    assert case.diagnosis["virtual_print"]["total_time_s"] == round(expected, 1)


def test_corner_budget_invariant_to_sampling_of_the_same_legs():
    reference = np.array([[0., 0.], [20., 0.], [20., .1], [0., .1]])
    trace = np.vstack((reference[:2], np.column_stack((np.linspace(20, 0, 300), np.full(300, .1)))))
    for path in (trace, trace[::-1]):
        result = audit_corner_deviation(*path.T, reference, claimed_corner_dev_um=25)
        assert result.missed_um == pytest.approx(0, abs=1e-8)
        assert result.budget_met


def test_indexed_segment_distance_matches_exhaustive_geometry():
    from printsim.sil.serval_bench import _max_distance_to_polyline_fast, _point_to_polyline_distances

    rng = np.random.default_rng(427)
    path = np.cumsum(rng.normal(size=(650, 2)), axis=0)
    path[55:80] = path[54]
    path[150, 0] += 100
    queries = rng.normal(8, 20, size=(330, 2))
    exact = max(_point_to_polyline_distances(queries, path))
    assert _max_distance_to_polyline_fast(queries, path) == pytest.approx(exact, abs=1e-10)


def test_new_benchmark_rows_cannot_mask_a_paired_regression(tmp_path, monkeypatch):
    def row(name, error):
        return {"id": name, "name": name, "tier": 1, "measured_x_hz": 100, "x_shaper": "MZV",
                "predicted_x_hz": 100 + error, "x_error_pct": error}

    base = {"machines": [row("kept", 4), row("removed", 6), row("changed", 20)],
            "summary": {"all": {"overall_mape_pct": 10}}}
    now = {"machines": [row("kept", 6), row("new", 0), {**row("changed", 0), "x_shaper": "EI"}],
           "summary": {"all": {"overall_mape_pct": 2}}}
    from printsim.kb import shaper_benchmarks

    monkeypatch.setattr(shaper_benchmarks, "run_shaper_benchmarks", lambda **kw: now)
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(base))
    result = CliRunner().invoke(app, ["shaper-benchmark", "--compare", str(path), "--max-regression-pp", "0.3", "--json"])
    assert result.exit_code == 1, result.output
    output = json.loads(result.output)
    assert any("4.00" in reason and "6.00" in reason for reason in output["regression"]["reasons"])
    paired = output["diff"]["paired_axes"]
    assert paired["matched"] == 1 and paired["removed"] == ["removed:X"] and paired["added"] == ["new:X"]
    assert paired["changed"] == ["changed:X"]

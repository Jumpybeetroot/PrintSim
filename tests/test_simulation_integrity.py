"""Regression checks for the December simulation and replay review."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from printsim.engine.evaluator import evaluate_printer
from printsim.engine.manifest import build_run_manifest, replay_from_manifest
from printsim.engine.optimizer import _score_objective, optimize_design
from printsim.engine.sweep import run_sweep
from printsim.fea import assemble_global_system, solve_modal_fea
from printsim.fea.beam3d import shared_global_system
from printsim.gcode.parser import parse_gcode_with_coverage
from printsim.gcode.trajectory import scurve_segment_timing
from printsim.geometry import build_assembly
from printsim.presets import load_preset_by_id
from printsim.sil.firmware_adapter import (
    AdapterRunConfig, KalicoAdapter, MainlineKlipperAdapter, ServalAdapter, parse_gcode_3d_moves,
)
from printsim.sil.plant import PlantParams
from printsim.sil.replay_bundle import SILReplayBundle, build_replay_bundle, verify_replay_bundle
from printsim.sil.virtual_peripherals import VirtualPrinterPlant
from printsim.sil.virtual_print_3d import (
    build_virtual_print_3d_from_trajectory, build_virtual_print_3d_from_wire,
    generate_calibration_coupon_trajectory,
)


@pytest.fixture
def printer():
    return load_preset_by_id("cartesian_bedslinger")


@pytest.mark.parametrize("first", [True, False])
def test_sweep_cache_preserves_current_bundle_choices(tmp_path, first):
    source = "G1 X17 F3000 ; private-test-sentinel"
    path = tmp_path / "sweep.yaml"
    for i, bundle in enumerate((first, not first)):
        config = dict(base_spec="examples/cartesian_bedslinger.yaml", gcode_text=source,
                      bundle_gcode=bundle, bundle_spec=bundle, include_advanced_analysis=False)
        path.write_text(yaml.safe_dump(config))
        out = tmp_path / str(i)
        run = run_sweep(path, cache_db=tmp_path / "cache.sqlite", workers=1, out_dir=out)
        assert run.cache_hits == i
        assert (source in (out / "results.json").read_text()) == bundle
        assert ("bundled_spec" in run.cases[0].manifest) == bundle


def test_position_reference_is_a_replay_dependency():
    spec = load_preset_by_id("voron_trident_300")
    options = dict(include_advanced_analysis=False, bundle_spec=True)
    nozzle = build_run_manifest(spec, position_ref="nozzle", **options)
    assert nozzle.manifest_digest() != build_run_manifest(spec, **options).manifest_digest()
    solved = evaluate_printer(spec, position_ref="nozzle", include_advanced_analysis=False)
    assert replay_from_manifest(nozzle).modal_fea.fundamental_freq_hz == pytest.approx(
        solved.modal_fea.fundamental_freq_hz
    )


def test_mutating_structural_inputs_invalidates_shared_system(printer):
    asm = build_assembly(printer)
    old = solve_modal_fea(asm, modes_only=True)
    node = asm.node_map[asm.toolhead_cog_node_id]
    node.lumped_mass_kg += 0.100
    new = solve_modal_fea(asm, modes_only=True)
    ref = solve_modal_fea(asm, modes_only=True, system=assemble_global_system(asm))
    assert new.fundamental_freq_hz < old.fundamental_freq_hz
    assert new.fundamental_freq_hz == pytest.approx(ref.fundamental_freq_hz)
    cached = shared_global_system(asm)
    assert cached is shared_global_system(asm)
    node.position_m[0] += 0.001
    moved = shared_global_system(asm)
    assert moved is not cached
    assert np.array_equal(moved.K, assemble_global_system(asm).K)
    node.pinned = True
    assert len(shared_global_system(asm).free_dofs) == len(moved.free_dofs) - 3


def test_coordinate_reset_is_continuous_and_keeps_machine_bounds(printer):
    g = "G90\nG1 X210 Y5 F6000\nG92 X0\nG91\nG1 X10 E1\nG90\nG92 E0\nG1 X20 E2"
    moves, _ = parse_gcode_with_coverage(g)
    plan = parse_gcode_3d_moves(g)
    assert moves[1].start_mm == moves[0].end_mm
    assert [m.end_mm[0] for m in moves] == [m.x1_mm for m in plan] == [210, 220, 230]
    assert moves[-1].end_mm[1] == plan[-1].y1_mm == 5
    assert moves[-1].extrude_mm == plan[-1].de_mm == 2
    assert evaluate_printer(printer, gcode_text=g, include_advanced_analysis=False).virtual_print.out_of_bounds_issues


def test_finite_jerk_cruise_distance(printer):
    peak_times = []
    for ratio in (0, 0.5, 0.9):
        *_, cruise, _, _, peak, duration = scurve_segment_timing(
            10, 0, 200, 0, 4500, 20_000_000, minimum_cruise_ratio=ratio,
        )
        assert cruise * peak >= 10 * ratio - 1e-8
        peak_times.append(duration)
    assert peak_times[0] < peak_times[1] < peak_times[2]
    printer.kinematics.max_jerk_mm_s3 = 20_000_000
    def elapsed(ratio):
        return evaluate_printer(printer, gcode_text="G1 X10 E1 F12000", minimum_cruise_ratio=ratio,
                                include_advanced_analysis=False).virtual_print.total_time_s
    assert elapsed(0.9) > elapsed(0)


def test_optimizer_reports_full_resolution_gain():
    spec = load_preset_by_id("voron_trident_300")
    result = optimize_design(spec, iterations=1, seed=42)
    actual = _score_objective(result.best_report, "balanced")
    assert result.best_objective == pytest.approx(actual)
    assert result.improvement_delta == pytest.approx(actual - _score_objective(evaluate_printer(spec), "balanced"))


def test_nominal_dimensions_cannot_change_measured_geometry():
    traj = generate_calibration_coupon_trajectory(layers=1)
    a = build_virtual_print_3d_from_trajectory(traj)
    traj.nominal_od_mm, traj.nominal_id_hole_mm = 34, 6
    b = build_virtual_print_3d_from_trajectory(traj)
    assert np.array_equal(a.mesh.positions, b.mesh.positions)
    assert a.scorecard.od_measured_mm == b.scorecard.od_measured_mm
    assert a.scorecard.id_hole_measured_mm == b.scorecard.id_hole_measured_mm
    assert b.scorecard.od_error_um == pytest.approx(a.scorecard.od_error_um - 10_000)
    assert not b.scorecard.passed
    traj.is_travel[np.asarray(traj.feature_labels) == "hole"] = True
    missing = build_virtual_print_3d_from_trajectory(traj)
    assert "id_hole_abs_error_um" in missing.scorecard.failed_gates


def test_no_extrusion_cannot_pass_or_bridge_a_gap(printer):
    params = PlantParams.from_printer_spec(printer)
    t = np.arange(0, 0.26, 0.0002)
    x = 100 * t
    z = np.zeros_like(t)
    def print_wire(e, x=x, y=z, segments=None):
        wire = SimpleNamespace(t_s=t, x_cmd_mm=x, y_cmd_mm=y, x_act_mm=x, y_act_mm=y,
                               z_cmd_mm=z, e_cmd_mm=e, e_vel_mm_s=None, t_thermal_s=[],
                               plant_mode="open_loop_stepper")
        return build_virtual_print_3d_from_wire(wire, params, nominal_segments=segments)
    for empty in (print_wire(z), print_wire(-t), print_wire(None)):
        assert empty.mesh.triangle_count == 0
        assert not empty.scorecard.passed
        assert empty.scorecard.overall_score_pct == 0
    paused = 4 * (np.minimum(t, 0.1) + np.maximum(0, t - 0.15))
    relief = paused - 0.1 * np.clip(t - 0.1, 0, 0.05)
    split = [(0, 0, 10, 0, 0.2, "outer_wall"), (15, 0, 26, 0, 0.2, "outer_wall")]
    for gap in (print_wire(paused), print_wire(relief), print_wire(relief, segments=split)):
        vertices = gap.mesh.positions[::3]
        assert vertices.size and not np.any((vertices > 11) & (vertices < 14))
    corner = [(0, 0, 12, 0, 0.2, "outer_wall"), (12, 0, 12, 14, 0.2, "outer_wall")]
    bead = print_wire(relief, np.minimum(x, 12), np.maximum(x - 12, 0), corner)
    assert np.any((bead.mesh.positions[::3] > 11) & (bead.mesh.positions[1::3] < 1))
    assert "id_hole_abs_error_um" not in {gate.metric_key for gate in gap.scorecard.gates}


def test_firmware_preserves_dwell_source_and_absolute_e(printer):
    g = "G1 X10 E1 F600\n; comment\nG4 P5000\n\nG1 X20 E2"
    moves = parse_gcode_3d_moves(g)
    assert [m.source_line for m in moves] == [1, 3, 5]
    assert sum(m.de_mm for m in moves) == 2
    adapter = MainlineKlipperAdapter(shaper_type="none")
    plan = adapter.plan_gcode(g, printer)
    assert plan.duration_s > 7
    tr = plan.trajectory_3d
    assert np.allclose(tr.x_mm[(tr.t_s > 1.1) & (tr.t_s < 6)], 10)
    assert tr.metadata["move_features"][1] == "dwell"


def test_shaper_and_tool_choices_are_honest(printer):
    g = "G0 X20 F6000\nG1 Y20 E1"
    def motion(key):
        return MainlineKlipperAdapter(shaper_type=key).plan_gcode(g, printer).trajectory_3d.x_mm
    assert not np.array_equal(motion("mzv"), motion("zvd"))
    for path in (g, g + "\nG4 P200"):
        off = ServalAdapter(shaper_type="none").plan_gcode(path, printer)
        inverse = ServalAdapter(shaper_type="none", mode_inverse="kelvin_voigt").plan_gcode(path, printer)
        assert off.shaper_applied == "none"
        assert inverse.shaper_applied == "none+kelvin_voigt"
        assert not np.array_equal(off.trajectory_3d.x_mm, inverse.trajectory_3d.x_mm)
    with pytest.raises(ValueError):
        motion("invalid")
    with pytest.raises(ValueError, match="one tool"):
        KalicoAdapter().plan_gcode("T1\n" + g, printer, config=AdapterRunConfig(use_live_binary=True))


def test_virtual_mcu_uses_typed_heater_and_rejects_delta(printer):
    for spec in (printer, load_preset_by_id("voron_monolith_awd")):
        plant = VirtualPrinterPlant.from_printer_spec(spec)
        assert plant.hotend_thermal.heater_power_w == spec.toolhead.hotend.heater_power_w
    with pytest.raises(ValueError, match="Delta"):
        VirtualPrinterPlant.from_printer_spec(load_preset_by_id("delta_racer"))

    from printsim.sil.virtual_mcu import bind_plant_from_printer_cfg
    for kin, expected in (("none", "none"), ("limited_corexy", "corexy"), ("cartesian", "cartesian")):
        bind_plant_from_printer_cfg(plant, f"[printer]\nkinematics: {kin}")
        assert plant.kinematics == expected
    with pytest.raises(ValueError, match="delta"):
        bind_plant_from_printer_cfg(plant, "[printer]\nkinematics: delta")


def test_travel_replay_and_tamper_detection(printer, tmp_path):
    from fastapi.testclient import TestClient
    from printsim.api.server import create_app

    g = "; start\nG0 X40 F6000\n\nG0 Y10"
    data = TestClient(create_app()).post("/api/sil/replay-diff", json={
        "spec_path": "examples/cartesian_bedslinger.yaml", "gcode_text": g,
    }).json()
    raw = data["bundle_a"]
    assert "delta_iq_peak_a" not in data["diff"]["overall_deltas"]
    original = SILReplayBundle.from_dict(raw)
    assert verify_replay_bundle(original).digest_ok
    assert not verify_replay_bundle(original).exact_match
    loaded = SILReplayBundle.load_npz(original.save_npz(tmp_path / "replay.npz"))
    assert verify_replay_bundle(loaded).digest_ok
    tl = loaded.timeline
    assert "iq_a" in tl.unavailable_channels
    assert set(tl.gcode_line) == {2, 4}
    assert set(tl.move_idx) == {0, 1}
    assert set(tl.feature_type) == {"travel"}
    assert not np.any(tl.flow_mm3_s)
    for key in ("seed", "filament", "summary", "label", "firmware"):
        bad = deepcopy(raw)
        if key == "seed":
            bad["plant_seed"] += 1
        elif key == "summary":
            bad["summary_metrics"]["err_max_um"] += 1
        elif key == "label":
            bad["label"] = "different"
        elif key == "firmware":
            bad["metadata"]["execution_mode"] = "other"
        else:
            bad["run_manifest"]["filament_id"] = "abs"
        assert not verify_replay_bundle(SILReplayBundle.from_dict(bad)).digest_ok
    client = TestClient(create_app())
    for key in ("bundle_a", "bundle_b"):
        assert client.post("/api/sil/replay-diff", json={key: raw}).status_code == 422
    from printsim.sil.replay_bundle import diff_replay_bundles
    disjoint = deepcopy(tl)
    disjoint.t_s += tl.t_s[-1] + 1
    with pytest.raises(ValueError, match="overlapping"):
        diff_replay_bundles(original, build_replay_bundle(disjoint, spec=printer, gcode_text=g))
    tl.t_s *= 2
    retimed = build_replay_bundle(tl, spec=printer, gcode_text=g)
    result = verify_replay_bundle(original, replay_fn=lambda _: retimed)
    assert not result.passed and any("t_s" in message for message in result.mismatches)


def test_live_configuration_uses_drive_and_filament_path(monkeypatch):
    from printsim.sil import wire_to_plant
    from printsim.sil.virtual_print_3d import run_live_klippy_virtual_print_3d

    class Captured(Exception):
        pass

    def capture(repo, cfg_text, gcode, **kwargs):
        raise Captured(kwargs["plant_mode"], cfg_text)

    def generated(spec):
        with pytest.raises(Captured) as result:
            run_live_klippy_virtual_print_3d(spec, layers=1, pa_model="recipr")
        return result.value.args

    monkeypatch.setattr(wire_to_plant, "replay_klippy_batch_to_plant", capture)
    modes = SimpleNamespace(sample_spatial_freq_hz=lambda x, y, axis: 75.0)
    monkeypatch.setattr(PlantParams, "from_printer_spec", lambda spec: modes)
    servo = load_preset_by_id("monolith_awd_servo_48v_300")
    servo.name = "anonymous"
    assert generated(servo)[0] == "foc"
    delta = load_preset_by_id("delta_racer")
    # The file-output fixture has no delta tower kinematics. Exercise the
    # same Bowden extruder on a supported machine with its own drive model.
    with pytest.raises(ValueError, match="delta"):
        generated(delta)
    bowden = load_preset_by_id("corexy_voron_style")
    bowden.toolhead.extruder = delta.toolhead.extruder
    offsets = []
    for tube in (150, 950):
        bowden.toolhead.extruder.bowden_tube_length_mm = tube
        mode, config = generated(bowden)
        assert mode == "open_loop_stepper"
        offsets.append(float(config.split("nonlinear_offset: ")[1].splitlines()[0]))
    assert offsets[1] > offsets[0]

"""Physics invariants of solved printer models (``printsim check --physics``).

* Every shipped example is checked (parametrized from ``examples/*.yaml``, so a new example is
  covered the moment it exists). Known failures are waived in ``contract_waivers.yaml``.
* Each invariant is then shown to catch a deliberately planted defect: a green gate has to
  mean something.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from printsim.cad_assets.contracts import load_waivers, run_contract_gate
from printsim.cli import app
from printsim.engine import evaluate_printer, invariants
from printsim.engine.invariants import (
    check_perturbation_invariants,
    check_physics_invariants,
    check_spec_files,
    check_structure_invariants,
    example_spec_paths,
)
from printsim.geometry import build_assembly
from printsim.geometry.builder import FastenerSpring, StructuralNode
from printsim.schema import PrinterSpec

EXAMPLES = example_spec_paths()
VORON = next(p for p in EXAMPLES if p.name == "corexy_voron_style.yaml")


def _failed(checks) -> set[str]:
    return {c.check for c in checks if c.status == "fail"}


# ---------------------------------------------------------------------------
# Every shipped example
# ---------------------------------------------------------------------------


def test_examples_are_discovered():
    assert len(EXAMPLES) >= 20


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_every_example_satisfies_the_physics_invariants(path: Path):
    waived = {(str(w["check"]), str(w["target"])) for w in load_waivers()}
    checks = check_physics_invariants(PrinterSpec.from_yaml(path), path.stem)
    ran = {c.check for c in checks}
    assert {
        "topology_well_formed", "matrices_symmetric", "elements_rigid_body_invariant",
        "stiffness_positive_definite", "mass_isotropic_and_conserved", "toolhead_mass_conserved",
        "loads_do_positive_work", "gravity_moves_nozzle_down", "report_all_finite", "shares_sum_to_100",
        "results_plausible", "heavier_toolhead_never_raises_a_frequency", "deflection_linear_in_acceleration",
        "mirrored_toolhead_position_gives_same_response",
    } <= ran
    unwaived = [c for c in checks if c.status == "fail" and (c.check, c.target) not in waived]
    assert not unwaived, "\n".join(
        f"{c.target} {c.check}: measured {c.measured}, expected {c.expected}. {c.detail}" for c in unwaived
    )


def test_spec_waivers_are_not_stale():
    """Every waiver for a shipped spec still corresponds to a real failure (the list only shrinks)."""
    # The seven spec findings of 2026-11-28 were all fixed the same week, so this list may be empty.
    spec_waivers = [w for w in load_waivers() if str(w["target"]).startswith("specs/")]
    by_stem = {p.stem: p for p in EXAMPLES}
    for w in spec_waivers:
        stem = str(w["target"]).split("/", 1)[1]
        assert stem in by_stem, f"waiver for a spec that no longer exists: {w}"
        checks = check_physics_invariants(PrinterSpec.from_yaml(by_stem[stem]), stem)
        assert str(w["check"]) in _failed(checks), f"waived check now passes, delete the waiver: {w}"


def test_asset_only_gate_leaves_spec_waivers_alone():
    report = run_contract_gate()
    assert report.passed and not report.stale_waivers


# ---------------------------------------------------------------------------
# Planted defects
# ---------------------------------------------------------------------------


def test_spring_between_separated_nodes_without_rigid_arms_is_caught():
    spec = PrinterSpec.from_yaml(VORON)
    asm = build_assembly(spec)
    assert "elements_rigid_body_invariant" not in _failed(check_structure_invariants(spec, "specs/t", assembly=asm))
    # Same defect class as the inner-rail Y-carriage bug: a 6-DOF spring treated as co-located
    a, b = asm.node_map["toolhead_cog"], asm.node_map["nozzle_tip"]
    assert np.linalg.norm(a.position_m - b.position_m) > 0.02
    asm.fastener_springs.append(
        FastenerSpring(id="planted_no_arm", bay="toolhead", shell_node_id=a.id, frame_node_id=b.id,
                       k_shear_n_m=1e6, k_normal_n_m=1e6, k_rot_nm_rad=1e3)
    )
    checks = check_structure_invariants(spec, "specs/t", assembly=asm)
    assert "elements_rigid_body_invariant" in _failed(checks)
    offenders = next(c for c in checks if c.check == "elements_rigid_body_invariant").measured["offenders"]
    assert [o["id"] for o in offenders] == ["planted_no_arm"]


def test_floating_node_is_caught_as_a_singular_stiffness():
    spec = PrinterSpec.from_yaml(VORON)
    asm = build_assembly(spec)
    asm.nodes.append(StructuralNode(id="planted_floating", position_m=np.array([0.1, 0.1, 0.1]), lumped_mass_kg=0.01))
    assert "stiffness_positive_definite" in _failed(check_structure_invariants(spec, "specs/t", assembly=asm))


def test_unaccounted_toolhead_mass_is_caught():
    spec = PrinterSpec.from_yaml(VORON)
    asm = build_assembly(spec)
    asm.toolhead_moving_mass_kg += 0.05
    assert "toolhead_mass_conserved" in _failed(check_structure_invariants(spec, "specs/t", assembly=asm))


def test_carriage_referenced_offsets_are_caught():
    stale = PrinterSpec.from_yaml(VORON)
    stale.toolhead.cog_offset_mm = (0.0, -24.0, 16.0)
    stale.toolhead.nozzle_offset_mm = (0.0, -34.0, -60.0)
    assert "toolhead_offsets_from_xbeam_centreline" in _failed(check_structure_invariants(stale, "specs/t"))


def test_upside_down_toolhead_is_caught():
    flipped = PrinterSpec.from_yaml(VORON)
    flipped.toolhead.nozzle_offset_mm = (0.0, -52.0, 60.0)
    assert "nozzle_is_lowest_toolhead_node" in _failed(check_structure_invariants(flipped, "specs/t"))


def test_non_finite_numbers_are_located():
    paths = invariants._non_finite_paths({"a": {"b": [1.0, float("nan")]}, "c": float("inf"), "ok": 2.0, "flag": True})
    assert paths == ["a.b[1]", "c"]


def test_a_frequency_that_rises_with_mass_is_caught(monkeypatch):
    spec = PrinterSpec.from_yaml(VORON)
    base_mass = float(spec.toolhead.total_mass_g)
    real = invariants._solve

    def planted(s, **kw):
        asm, st, mo = real(s, **kw)
        if float(s.toolhead.total_mass_g) > base_mass:  # the "heavier" re-solve
            mo = SimpleNamespace(
                # +15 % mass really lowers this by ~5 %; plant a net rise
                shaper_x=SimpleNamespace(effective_freq_hz=mo.shaper_x.effective_freq_hz * 1.2),
                shaper_y=mo.shaper_y,
                fundamental_freq_hz=mo.fundamental_freq_hz,
                raw_eigen_freqs_hz=mo.raw_eigen_freqs_hz,
            )
        return asm, st, mo

    assert not _failed(check_perturbation_invariants(spec, "specs/t"))
    monkeypatch.setattr(invariants, "_solve", planted)
    checks = check_perturbation_invariants(spec, "specs/t")
    assert _failed(checks) == {"heavier_toolhead_never_raises_a_frequency"}
    assert "shaper_x_hz" in next(c for c in checks if c.status == "fail").measured


def test_an_eigenfrequency_that_rises_with_mass_is_caught_but_a_dropped_mode_is_not(monkeypatch):
    """The raw spectrum is the law; the filtered "fundamental" may jump when a mode leaves the list."""
    spec = PrinterSpec.from_yaml(VORON)
    base_mass = float(spec.toolhead.total_mass_g)
    real = invariants._solve

    def planted(change):
        def _planted(s, **kw):
            asm, st, mo = real(s, **kw)
            if float(s.toolhead.total_mass_g) > base_mass:
                raw = list(mo.raw_eigen_freqs_hz)
                fundamental = mo.fundamental_freq_hz
                if change == "eigenvalue":
                    raw[2] *= 1.05
                else:  # a vertical mode drops out of the reported list: fundamental jumps, spectrum does not
                    fundamental *= 1.05
                mo = SimpleNamespace(shaper_x=mo.shaper_x, shaper_y=mo.shaper_y,
                                     fundamental_freq_hz=fundamental, raw_eigen_freqs_hz=tuple(raw))
            return asm, st, mo
        return _planted

    monkeypatch.setattr(invariants, "_solve", planted("eigenvalue"))
    checks = check_perturbation_invariants(spec, "specs/t")
    assert _failed(checks) == {"heavier_toolhead_never_raises_a_frequency"}
    assert "eigen_mode_3_hz" in next(c for c in checks if c.status == "fail").measured

    monkeypatch.setattr(invariants, "_solve", planted("reported_fundamental"))
    checks = check_perturbation_invariants(spec, "specs/t")
    assert not _failed(checks)
    mass_check = next(c for c in checks if c.check == "heavier_toolhead_never_raises_a_frequency")
    assert "reported_fundamental_hz" in mass_check.measured


def test_stage_stiffnesses_shown_beside_the_shares_combine_to_the_tip_stiffness():
    """Frame + rail + body + hotend in series give the tip stiffness back on a compact lumped toolhead."""
    from printsim.fea.solver import solve_static_fea
    from printsim.geometry import build_assembly

    spec = PrinterSpec.from_yaml(next(p for p in EXAMPLES if p.name == "delta_racer.yaml"))
    flex = solve_static_fea(build_assembly(spec)).toolhead_flex_breakdown
    subs = {s["id"]: s["stiffness_n_per_mm"] for s in flex["sub_causes"] if s.get("stiffness_n_per_mm")}
    assert set(subs) == {"x_beam", "rail_carriage", "toolhead_body", "hotend_nozzle"}
    composed = 1.0 / sum(1.0 / v for v in subs.values())
    assert composed == pytest.approx(flex["effective_tip_stiffness_n_per_mm"], rel=0.01)
    # each stage's share is its compliance over the total
    for sid, key in (("rail_carriage", "rail_carriage_pct"), ("toolhead_body", "toolhead_body_pct")):
        assert 100.0 * flex["effective_tip_stiffness_n_per_mm"] / subs[sid] == pytest.approx(flex[key], abs=0.3)


def test_delta_bracket_material_mass_rides_on_the_tower_carriages():
    """An aluminium bracket's extra mass is carriage hardware, not effector mass."""
    from printsim.geometry import build_assembly

    spec = PrinterSpec.from_yaml(next(p for p in EXAMPLES if p.name == "flsun_v400_delta.yaml"))
    asm = build_assembly(spec)
    nmap = {n.id: n for n in asm.nodes}
    effector = sum(nmap[i].lumped_mass_kg for i in ("toolhead", "toolhead_cog", "nozzle_tip"))
    assert effector == pytest.approx(asm.toolhead_moving_mass_kg, rel=1e-9)
    plain = spec.model_copy(deep=True)
    plain.gantry.bracket_material = "abs_printed"
    nmap_plain = {n.id: n for n in build_assembly(plain).nodes}
    extra = sum(nmap[f"c_{i}"].lumped_mass_kg - nmap_plain[f"c_{i}"].lumped_mass_kg for i in range(3))
    assert extra == pytest.approx(asm.x_moving_mass_kg - asm.toolhead_moving_mass_kg - 0.09, abs=1e-9)
    assert extra > 0.0


# ---------------------------------------------------------------------------
# Solver fallbacks are reported, not hidden
# ---------------------------------------------------------------------------


def test_singular_static_solve_records_that_it_regularized():
    from printsim.fea.solver import _build_factorized_solver

    class Stub:
        def __init__(self, k):
            self.k, self.flags = k, {}

        def reduced_stiffness(self):
            return self.k

        def store(self, key, value):
            self.flags[key] = value

    singular = Stub(np.array([[1.0, -1.0], [-1.0, 1.0]]))  # a free-floating two-node spring
    solve = _build_factorized_solver(singular.k, [0, 1], system=singular)
    assert singular.flags == {"stiffness_regularized": True}
    assert np.all(np.isfinite(solve(np.array([1.0, -1.0]))))

    healthy = Stub(np.array([[2.0, -1.0], [-1.0, 2.0]]))
    _build_factorized_solver(healthy.k, [0, 1], system=healthy)
    assert healthy.flags == {}


def test_evaluator_reports_a_singular_stiffness_matrix(monkeypatch):
    import printsim.engine.evaluator as evaluator

    spec = PrinterSpec.from_yaml(VORON)
    clean = evaluate_printer(spec, include_advanced_analysis=False)
    assert not any(d.startswith("Numerical health") for d in clean.diagnostics)

    real = evaluator.shared_global_system

    def flagged(assembly, *args, **kwargs):
        system = real(assembly, *args, **kwargs)
        system.store("stiffness_regularized", True)
        return system

    monkeypatch.setattr(evaluator, "shared_global_system", flagged)
    report = evaluate_printer(spec, include_advanced_analysis=False)
    assert report.diagnostics[0].startswith("Numerical health: the stiffness matrix is singular or indefinite")
    assert "Tikhonov regularization" in report.diagnostics[0]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_checks_a_spec_file_and_exits_nonzero_on_a_defect(tmp_path):
    runner = CliRunner()
    ok = runner.invoke(app, ["check", str(VORON), "--json"])
    assert ok.exit_code == 0, ok.output
    payload = json.loads(ok.output)
    assert payload["passed"] is True and payload["targets"] == 1 and payload["counts"]["pass"] >= 15

    stale = PrinterSpec.from_yaml(VORON)
    stale.toolhead.cog_offset_mm = (0.0, -24.0, 16.0)
    stale.toolhead.nozzle_offset_mm = (0.0, -34.0, -60.0)
    bad_path = tmp_path / "old_save.yaml"
    bad_path.write_text(stale.to_yaml() if hasattr(stale, "to_yaml") else json.dumps(stale.model_dump(mode="json")))
    bad = runner.invoke(app, ["check", str(bad_path), "--no-perturbations", "--json"])
    assert bad.exit_code == 1, bad.output
    failing = {c["check"] for c in json.loads(bad.output)["checks"] if c["status"] == "fail"}
    assert "toolhead_offsets_from_xbeam_centreline" in failing

    broken = tmp_path / "broken.yaml"
    broken.write_text("architecture: not_a_printer\n")
    res = runner.invoke(app, ["check", str(broken), "--json"])
    assert res.exit_code == 1
    assert {c["check"] for c in json.loads(res.output)["checks"]} == {"spec_loads"}


def test_unreadable_spec_is_a_failed_check_not_a_crash(tmp_path):
    missing = tmp_path / "nope.yaml"
    checks = check_spec_files([missing])
    assert [(c.check, c.status, c.target) for c in checks] == [("spec_loads", "fail", "specs/nope")]


# ---------------------------------------------------------------------------
# What the browser drew vs the model (scene_state published by the Studio viewport)
# ---------------------------------------------------------------------------

# Captured from the running Studio (window.__printsimSceneState.toolhead) on 2026-11-28
SCENE_VZBOT = {"cad_toolhead": True, "port0_from_xbeam_axis_mm": [0, 0, 20],
               "hotend_mount_from_xbeam_axis_mm": [-0.06, -22.36, 15], "nozzle_tip_from_xbeam_axis_mm": [-0.06, -22.36, -54.24],
               "hotend_drop_mm": 69.24, "hotend_yaw_deg": 0}
# Re-captured 2026-11-28 after the Archetype manifest gained its long-duct nozzle datum (-57.5 mm):
# the 66 mm Chube now seats at +8.5 mm, the chube_mount seat face in the CAD (was drawn at +13.5).
SCENE_ARCHETYPE = {"cad_toolhead": True, "port0_from_xbeam_axis_mm": [0, -23, 0],
                   "hotend_mount_from_xbeam_axis_mm": [0, -44.7, 8.5], "nozzle_tip_from_xbeam_axis_mm": [0, -44.7, -57.5],
                   "hotend_drop_mm": 66, "hotend_yaw_deg": 0}
# Captured 2026-11-28 from ratrig_vcore31_300 after the EVA 3 re-bake (Port 1 on the hotend seat,
# nozzle datum 63.8 mm below the carriage bolt face, which sits 23 mm above this machine's beam axis).
SCENE_EVA3 = {"cad_toolhead": True, "port0_from_xbeam_axis_mm": [0, 0, 23],
              "hotend_mount_from_xbeam_axis_mm": [0, -30.15, 13.701], "nozzle_tip_from_xbeam_axis_mm": [0, -30.15, -40.8],
              "hotend_drop_mm": 54.501, "hotend_yaw_deg": 0}
SCENE_SB_DRAGON_HF = {"cad_toolhead": True, "port0_from_xbeam_axis_mm": [0, -23, 0],
                      "hotend_mount_from_xbeam_axis_mm": [0.2, -51.9, 1.981], "nozzle_tip_from_xbeam_axis_mm": [0.2, -51.9, -51],
                      "hotend_drop_mm": 52.981, "hotend_yaw_deg": 0}
SCENE_MICROWAVED_TRICORN = {"cad_toolhead": True, "port0_from_xbeam_axis_mm": [0, -23, 0],
                            "hotend_mount_from_xbeam_axis_mm": [0, -32.76, 30.5], "nozzle_tip_from_xbeam_axis_mm": [0, -32.76, -35.502],
                            "hotend_drop_mm": 66.002, "hotend_yaw_deg": 180}


def _scene(toolhead: dict, **extra) -> dict:
    return {"view_mode": "assembly", "rest_pose": True, "toolhead": toolhead, **extra}


def _spec_data(name: str, preset: str | None = None, hotend: str | None = None) -> dict:
    from printsim.schema.printer import TOOLHEAD_PRESETS

    spec = PrinterSpec.from_yaml(next(p for p in EXAMPLES if p.stem == name))
    if preset:
        spec.toolhead.preset_id = preset
        spec.toolhead.cog_offset_mm = tuple(TOOLHEAD_PRESETS[preset]["cog_offset_mm"])
        spec.toolhead.nozzle_offset_mm = tuple(TOOLHEAD_PRESETS[preset]["nozzle_offset_mm"])
    if hotend:
        spec.toolhead.hotend.preset_id = hotend
    return spec.model_dump(mode="json")


def test_real_viewport_placements_match_the_model():
    check = invariants.check_scene_against_model
    for scene, spec in (
        (SCENE_VZBOT, _spec_data("vzbot_330_awd")),  # top-mounted carriage
        (SCENE_ARCHETYPE, _spec_data("voron_monolith_awd")),
        (SCENE_EVA3, _spec_data("ratrig_vcore31_300")),  # top-mounted, fixed nozzle datum
        (SCENE_MICROWAVED_TRICORN, _spec_data("corexy_voron_style", "microwaved_bowden", "tricorn_long")),
    ):
        result = check(_scene(scene), spec)
        assert result["status"] == "pass", result
        assert max(result["gaps"].values()) <= 0.05


def test_scene_check_exposes_the_dragon_hf_visual_being_longer_than_its_fea_port():
    # StealthBurner re-seats the hotend so the nozzle tip stays on its datum, but the Dragon HF
    # visual is 7.5 mm longer than its FEA nozzle port (waived asset finding), so the drawn
    # hotend mount sits 7.5 mm higher than the model expects.
    result = invariants.check_scene_against_model(_scene(SCENE_SB_DRAGON_HF), _spec_data("corexy_voron_style"))
    assert result["status"] == "fail" and result["failing"] == ["hotend_mount_mm"]
    assert result["gaps"]["nozzle_tip_mm"] <= 0.05 and result["gaps"]["port0_mm"] <= 0.05
    assert result["gaps"]["hotend_mount_mm"] == pytest.approx(7.47, abs=0.05)


def test_scene_check_catches_a_misplaced_or_misrotated_toolhead():
    spec = _spec_data("vzbot_330_awd")
    off_carriage = dict(SCENE_VZBOT, port0_from_xbeam_axis_mm=[0, 0, 55])  # bounding-box placement bug (pitfall 4A)
    assert "port0_mm" in invariants.check_scene_against_model(_scene(off_carriage), spec)["failing"]
    low_nozzle = dict(SCENE_VZBOT, nozzle_tip_from_xbeam_axis_mm=[-0.06, -22.36, -60.0])
    assert invariants.check_scene_against_model(_scene(low_nozzle), spec)["failing"] == ["nozzle_tip_mm"]
    spun = dict(SCENE_MICROWAVED_TRICORN, hotend_yaw_deg=0)
    spec_mw = _spec_data("corexy_voron_style", "microwaved_bowden", "tricorn_long")
    assert invariants.check_scene_against_model(_scene(spun), spec_mw)["failing"] == ["hotend_yaw_deg"]


def test_scene_check_is_not_applicable_when_there_is_nothing_to_compare():
    check = invariants.check_scene_against_model
    assert check(_scene(SCENE_VZBOT, rest_pose=False), _spec_data("vzbot_330_awd"))["status"] == "not_applicable"
    assert check(_scene(dict(SCENE_VZBOT, port0_from_xbeam_axis_mm=None)), _spec_data("corexy_fixed_gantry_300"))["status"] == "not_applicable"
    assert check({"view_mode": "assembly"}, _spec_data("vzbot_330_awd"))["status"] == "not_applicable"


def test_scene_check_catches_a_toolhead_hinged_off_its_carriage_in_a_deformed_view():
    """Static FEA view: no rest datums to compare, but the bolt face must stay shut."""
    check = invariants.check_scene_against_model
    spec = _spec_data("vzbot_330_awd")
    flush = check(_scene(dict(SCENE_VZBOT, carriage_bolt_face_gap_mm=0.0), rest_pose=False), spec)
    assert flush["status"] == "pass" and flush["pose"] == "deformed" and flush["failing"] == []
    # about 1.19 mm is what a ~7 deg swing about Port 0 (the old static view at x600) opens at the probes
    hinged = check(_scene(dict(SCENE_VZBOT, carriage_bolt_face_gap_mm=1.19), rest_pose=False), spec)
    assert hinged["status"] == "fail" and hinged["failing"] == ["carriage_bolt_face_gap_mm"]
    assert hinged["gaps"] == {"carriage_bolt_face_gap_mm": 1.19}
    # Exploded view or a procedural toolhead reports no gap: nothing to check
    none = check(_scene(dict(SCENE_VZBOT, carriage_bolt_face_gap_mm=None), rest_pose=False), spec)
    assert none["status"] == "not_applicable"


def test_live_session_reports_the_scene_check(tmp_path, monkeypatch):
    from printsim.api import session as live

    monkeypatch.setenv("PRINTSIM_SESSION_DIR", str(tmp_path))
    monkeypatch.setattr(live, "get_session_dir", lambda: tmp_path)
    live.record_ui_state({"spec": _spec_data("vzbot_330_awd"), "scene_state": _scene(SCENE_VZBOT)})
    state = live.get_live_session()
    assert state["scene_state"]["toolhead"]["port0_from_xbeam_axis_mm"] == [0, 0, 20]
    assert state["scene_check"]["status"] == "pass"
    live.record_ui_state({"scene_state": {"toolhead": "garbage"}})
    assert live.get_live_session()["scene_check"]["status"] in ("not_applicable", "error")

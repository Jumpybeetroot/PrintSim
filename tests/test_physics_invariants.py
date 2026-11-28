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
    spec_waivers = [w for w in load_waivers() if str(w["target"]).startswith("specs/")]
    assert spec_waivers, "expected the untriaged spec findings to be recorded"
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
    assert not _failed(check_structure_invariants(spec, "specs/t", assembly=asm))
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
            )
        return asm, st, mo

    assert not _failed(check_perturbation_invariants(spec, "specs/t"))
    monkeypatch.setattr(invariants, "_solve", planted)
    checks = check_perturbation_invariants(spec, "specs/t")
    assert _failed(checks) == {"heavier_toolhead_never_raises_a_frequency"}
    assert "shaper_x_hz" in next(c for c in checks if c.status == "fail").measured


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

    real = evaluator.assemble_global_system

    def flagged(assembly, *args, **kwargs):
        system = real(assembly, *args, **kwargs)
        system.store("stiffness_regularized", True)
        return system

    monkeypatch.setattr(evaluator, "assemble_global_system", flagged)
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

"""Tests for the pymoo (NSGA-II) multi-objective Pareto design optimizer."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from _timing import time_budget
from printsim.engine import (
    ParetoPoint,
    ParetoResult,
    is_pymoo_available,
    optimize_pareto_front,
)
from printsim.engine import pareto as pareto_mod
from printsim.schema import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _assert_pareto_invariants(front: list[ParetoPoint]) -> None:
    """Assert ascending cost sorting and strict non-dominance on raw & rounded objectives."""
    assert len(front) >= 1
    assert len(front) <= pareto_mod.MAX_PARETO_POINTS

    # Sorted by ascending total_cost_usd
    costs = [p.total_cost_usd for p in front]
    assert costs == sorted(costs), "Pareto front must be sorted by ascending total_cost_usd"

    # Distinct IDs and distinct objective tuples
    assert len({p.id for p in front}) == len(front)

    # Strict non-dominance across (cost, -safe_accel, nozzle_deflection)
    for i, a in enumerate(front):
        for j, b in enumerate(front):
            if i == j:
                continue
            a_dom_b = (
                a.total_cost_usd <= b.total_cost_usd
                and a.safe_max_accel_mm_s2 >= b.safe_max_accel_mm_s2
                and a.nozzle_deflection_um <= b.nozzle_deflection_um
                and (
                    a.total_cost_usd < b.total_cost_usd
                    or a.safe_max_accel_mm_s2 > b.safe_max_accel_mm_s2
                    or a.nozzle_deflection_um < b.nozzle_deflection_um
                )
            )
            assert not a_dom_b, (
                f"Pareto point {a.id} ({a.total_cost_usd}, {a.safe_max_accel_mm_s2}, {a.nozzle_deflection_um}) "
                f"strictly dominates {b.id} ({b.total_cost_usd}, {b.safe_max_accel_mm_s2}, {b.nozzle_deflection_um})"
            )


def test_pymoo_available():
    if not is_pymoo_available():
        pytest.skip("Optional pymoo extra not installed (`uv sync --extra opt`)")
    assert is_pymoo_available() is True


def test_voron_trident_pareto_front():
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")

    t0 = time.perf_counter()
    result = optimize_pareto_front(spec, population_size=14, generations=5, seed=42)
    elapsed_s = time.perf_counter() - t0

    assert isinstance(result, ParetoResult)
    expected_backend = "pymoo (NSGA-II)" if is_pymoo_available() else "numpy (NSGA-II fallback)"
    assert result.backend == expected_backend
    budget_s = time_budget(18.0, 135.0)
    assert elapsed_s < budget_s, f"Pareto optimization took too long: {elapsed_s:.2f}s"
    assert result.evaluations >= 14
    assert len(result.pareto_front) >= 4

    _assert_pareto_invariants(result.pareto_front)

    # Frontier must strictly beat Stock Voron Trident on both speed and nozzle stiffness
    max_accel = max(p.safe_max_accel_mm_s2 for p in result.pareto_front)
    min_defl = min(p.nozzle_deflection_um for p in result.pareto_front)
    assert max_accel > result.baseline.safe_max_accel_mm_s2 * 2.0
    assert min_defl < result.baseline.nozzle_deflection_um * 0.5

    # Standout labels must include Sweet Spot (Knee) or Fastest Safe Accel, plus Best Budget
    labels = {p.label for p in result.pareto_front}
    assert "Best Budget" in labels
    assert ("Sweet Spot (Knee)" in labels) or ("Fastest Safe Accel" in labels)

    # Verify architectural & hardware engineering invariants on every Pareto spec
    assert all(opt[3] == "fiberglass" for opt in pareto_mod.BELT_OPTIONS)
    for pt in result.pareto_front:
        assert pt.spec.architecture == spec.architecture
        assert pt.spec.kinematics.build_volume_mm == spec.kinematics.build_volume_mm
        assert pt.spec.frame.width_mm == spec.frame.width_mm
        assert pt.spec.frame.depth_mm == spec.frame.depth_mm
        assert pt.spec.frame.height_mm == spec.frame.height_mm
        assert pt.spec.gantry.belt.core == "fiberglass"
        if pt.spec.gantry.belt.pretension_n > 45.0 or pt.spec.gantry.drive_mode == "awd":
            assert pt.spec.gantry.double_shear_pulleys is True
        if (
            pt.spec.frame.enclosed_panels
            and pt.spec.frame.panel_mounting == "bolted_structural"
            and not pt.spec.is_flying_gantry
        ):
            assert pt.spec.frame.bolt_panels_to_gantry is True

    # Verify clean JSON serialization & valid embedded PrinterSpec dicts
    payload = result.to_dict(include_specs=True)
    serialized = json.dumps(payload)
    parsed = json.loads(serialized)
    assert parsed["backend"] == expected_backend
    assert len(parsed["pareto_front"]) == len(result.pareto_front)
    for item in parsed["pareto_front"]:
        assert "spec" in item
        validated = PrinterSpec.model_validate(item["spec"])
        assert validated.architecture == "corexy"

    compact = result.to_dict(include_specs=False)
    assert "spec" not in compact["baseline"]
    assert all("spec" not in item for item in compact["pareto_front"])


def test_flying_gantry_and_non_corexy_architectures():
    # Flying gantry CoreXY must NOT enable bolt_panels_to_gantry
    flying = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    assert flying.is_flying_gantry is True
    res_flying = optimize_pareto_front(flying, population_size=10, generations=3, seed=7)
    _assert_pareto_invariants(res_flying.pareto_front)
    for pt in res_flying.pareto_front:
        assert pt.spec.panels_bolted_to_gantry_effective is False
        if pt.spec.frame.panel_mounting == "bolted_structural" and pt.changes != ["Baseline (unchanged)"]:
            assert pt.spec.frame.bolt_panels_to_gantry is False

    # Cartesian bedslinger preserves architecture and keeps drive_mode == "2wd"
    cart = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    res_cart = optimize_pareto_front(cart, population_size=10, generations=3, seed=7)
    _assert_pareto_invariants(res_cart.pareto_front)
    assert len(res_cart.pareto_front) >= 2
    for pt in res_cart.pareto_front:
        assert pt.spec.architecture == "cartesian_bedslinger"
        assert pt.spec.gantry.drive_mode == "2wd"


def test_numpy_fallback_path(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(pareto_mod, "is_pymoo_available", lambda: False)
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")

    result = optimize_pareto_front(spec, population_size=10, generations=4, seed=42)
    assert result.backend == "numpy (NSGA-II fallback)"
    assert len(result.pareto_front) >= 3
    _assert_pareto_invariants(result.pareto_front)


def test_deterministic_reproducibility():
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    r1 = optimize_pareto_front(spec, population_size=10, generations=3, seed=123)
    r2 = optimize_pareto_front(spec, population_size=10, generations=3, seed=123)

    assert len(r1.pareto_front) == len(r2.pareto_front)
    for p1, p2 in zip(r1.pareto_front, r2.pareto_front, strict=True):
        assert p1.label == p2.label
        assert p1.total_cost_usd == pytest.approx(p2.total_cost_usd)
        assert p1.safe_max_accel_mm_s2 == pytest.approx(p2.safe_max_accel_mm_s2)
        assert p1.nozzle_deflection_um == pytest.approx(p2.nozzle_deflection_um)


@pytest.mark.parametrize("use_pymoo", [False, True], ids=["numpy", "pymoo"])
def test_linear_machine_with_missing_price_has_no_cost_frontier(monkeypatch, use_pymoo):
    if use_pymoo and not is_pymoo_available():
        pytest.skip("Optional pymoo extra is unavailable")
    monkeypatch.setattr(pareto_mod, "is_pymoo_available", lambda: use_pymoo)
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "box_cartesian_renocart.yaml")
    spec.gantry.x_drive_kind = "linear_motor"
    result = optimize_pareto_front(spec, population_size=4, generations=2)

    assert result.baseline.feasible and not result.baseline.failed_constraints
    assert result.baseline.known_subtotal_usd > 0
    assert result.baseline.total_cost_usd is None
    assert result.pareto_front == []
    assert result.unpriced_feasible_count >= 1
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["baseline"]["total_cost_usd"] is None
    assert payload["unpriced_feasible_count"] == result.unpriced_feasible_count


def test_worker_records_reprice_legacy_cartesian_bom_and_deduplicate_baseline():
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "box_cartesian_renocart.yaml")
    spec.gantry.x_drive_kind = "linear_motor"
    genes = pareto_mod._encode_baseline_vector(spec)
    (record,) = pareto_mod.evaluate_pareto_batch(spec, [genes])
    assert record["f"][0] is None
    assert record["total_cost_usd"] is None
    assert json.loads(json.dumps(record, allow_nan=False))["known_subtotal_usd"] > 0
    legacy = dict(record, total_cost_usd=1.0, total_mass_kg=0.01, f=[1.0, *record["f"][1:]])
    del legacy["known_subtotal_usd"]
    migrated = pareto_mod.finalize_pareto_from_evaluations(spec, [legacy, legacy], baseline_evaluation=legacy)
    assert migrated.baseline.total_cost_usd is None
    assert migrated.baseline.known_subtotal_usd == record["known_subtotal_usd"]
    assert migrated.baseline.total_mass_kg == record["total_mass_kg"]
    assert migrated.unpriced_feasible_count == 1
    assert migrated.pareto_front == []
    assert len(pareto_mod.evolve_pareto_offspring(spec, [legacy], population_size=4)) == 4

    # The same legacy worker costs must also be replaced when an actual quote is available.
    spec.gantry.linear_motor.unit_cost_usd = 123.45
    priced = pareto_mod.finalize_pareto_from_evaluations(spec, [legacy], baseline_evaluation=legacy)
    assert priced.baseline.total_cost_usd == pytest.approx(record["known_subtotal_usd"] + 123.45)
    assert priced.baseline.known_subtotal_usd == priced.baseline.total_cost_usd
    assert priced.pareto_front[0].label == "Best Budget"
    assert priced.unpriced_feasible_count == 0


def test_mixed_worker_pool_ranks_only_priced_safe_designs(monkeypatch):
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    baseline_genes = list(pareto_mod._encode_baseline_vector(spec))
    (baseline,) = pareto_mod.evaluate_pareto_batch(spec, [baseline_genes])
    genes_a, genes_b = list(baseline_genes), list(baseline_genes)
    genes_a[0] = (baseline_genes[0] + 1) % 3
    genes_b[0] = (baseline_genes[0] + 2) % 3
    unpriced = dict(
        baseline, total_cost_usd=None, known_subtotal_usd=1.0,
        safe_max_accel_mm_s2=1e9, nozzle_deflection_um=0.0, f=[None, -1e9, 0.0],
    )
    unsafe = dict(unpriced, genes=genes_a, g=[1.0, *baseline["g"][1:]])
    priced = dict(baseline, genes=genes_b)
    records = [unpriced, unsafe, priced]
    result = pareto_mod.finalize_pareto_from_evaluations(spec, records, baseline_evaluation=unpriced)
    assert result.unpriced_feasible_count == 1
    assert [p.total_cost_usd for p in result.pareto_front] == [priced["total_cost_usd"]]
    assert result.pareto_front[0].label == "Best Budget"
    only_unsafe = pareto_mod.finalize_pareto_from_evaluations(spec, [], baseline_evaluation=unsafe)
    assert only_unsafe.baseline.failed_constraints == ["collision"]
    assert not only_unsafe.baseline.feasible
    assert only_unsafe.unpriced_feasible_count == 0
    assert not only_unsafe.pareto_front

    def unexpected_decode(*args):
        pytest.fail("Current and compact records contain everything needed for selection")

    monkeypatch.setattr(pareto_mod, "_decode_candidate", unexpected_decode)
    assert len(pareto_mod.evolve_pareto_offspring(spec, records, population_size=4)) == 4

    genes = pareto_mod.generate_pareto_seed_genes(spec, population_size=8)
    ranked = [
        {"genes": row, "feasible": True, "f": [100.0 + i, -25.0, 10.0]}
        for i, row in enumerate(genes[:4])
    ]
    extra = [
        {"genes": genes[4], "feasible": True, "f": [None, -1e9, 0.0]},
        {"genes": genes[5], "feasible": False, "f": [1.0, -1e9, 0.0]},
    ]
    # Four eligible parents fill the pool even with otherwise attractive extra candidates.
    offspring = pareto_mod.evolve_pareto_offspring(spec, ranked, population_size=4)
    assert pareto_mod.evolve_pareto_offspring(spec, ranked + extra, population_size=4) == offspring


@pytest.mark.parametrize(
    "drive_x,drive_y,y_belt_override,y_motor_override,belt_label,motor_label",
    [
        ("linear_motor", "linear_motor", False, False, None, None),
        ("linear_motor", "belt", True, True, None, None),
        ("linear_motor", "belt", False, False, "Y Belt", "Y Motors"),
        ("belt", "linear_motor", False, False, "X Belt", "X Motors"),
        ("belt", "belt", True, False, "X Belt", "XY Motors"),
        ("linear_motor", "belt", False, True, "Y Belt", None),
    ],
)
def test_pareto_drive_choices_follow_installed_shared_hardware(
    drive_x, drive_y, y_belt_override, y_motor_override, belt_label, motor_label,
):
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "box_cartesian_renocart.yaml")
    spec.gantry.x_drive_kind = drive_x
    spec.gantry.y_drive_kind = drive_y
    if not y_belt_override:
        spec.gantry.y_belt = None
    if not y_motor_override:
        spec.kinematics.y_stepper = None
    base_vector = pareto_mod._encode_baseline_vector(spec)
    alternatives = list(base_vector)
    alternatives[5] = (base_vector[5] + 1) % len(pareto_mod.BELT_OPTIONS)
    alternatives[6] = (base_vector[6] + 1) % len(pareto_mod.STEPPER_SETUPS)

    candidate, changes = pareto_mod._decode_candidate(spec, tuple(alternatives))
    assert (candidate.gantry.belt != spec.gantry.belt) == bool(belt_label)
    assert (candidate.kinematics.xy_stepper != spec.kinematics.xy_stepper) == bool(motor_label)
    assert candidate.gantry.y_belt == spec.gantry.y_belt
    assert candidate.kinematics.y_stepper == spec.kinematics.y_stepper
    if belt_label or motor_label:
        assert [change.split(":")[0] for change in changes] == [s for s in (belt_label, motor_label) if s]
    else:
        assert candidate == spec
        assert changes == ["Baseline (unchanged)"]
        assert all(row[5:7] == [0, 0] for row in pareto_mod.generate_pareto_seed_genes(spec))


def test_worker_deduplicates_unused_drive_choices_and_drops_legacy_upgrade_labels():
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "box_cartesian_renocart.yaml")
    spec.gantry.x_drive_kind = "linear_motor"  # Y has its own belt and stepper overrides.
    spec.gantry.linear_motor.unit_cost_usd = 99.0
    baseline = list(pareto_mod._encode_baseline_vector(spec))
    dormant = baseline.copy()
    dormant[5:7] = [3, 5]
    first, second = pareto_mod.evaluate_pareto_batch(spec, [baseline, dormant])
    assert first == second
    assert second["changes"] == ["Baseline (unchanged)"]
    old = dict(second, genes=dormant, changes=["Belt: nonexistent", "XY Motors: nonexistent"])
    cheaper = old["total_cost_usd"] - 10.0
    legacy_variant = dict(
        old, genes=[(dormant[0] + 1) % 3, *dormant[1:]], total_cost_usd=cheaper,
        known_subtotal_usd=cheaper, safe_max_accel_mm_s2=old["safe_max_accel_mm_s2"] * 0.5,
    )
    result = pareto_mod.finalize_pareto_from_evaluations(spec, [old, first, legacy_variant])
    assert result.evaluations == 3  # Exact baseline plus two distinct evaluated gene vectors.
    assert len(result.pareto_front) == 2
    assert all("nonexistent" not in change for p in result.pareto_front for change in p.changes)
    assert any(p.spec == spec for p in result.pareto_front)

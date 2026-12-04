"""Acceptance tests for Rank 20: Robust Pareto Shortlist Ranking Under Shared Operating Uncertainty."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

from _timing import time_budget
from printsim.engine.pareto import (
    OperatingCondition,
    ParetoPoint,
    RobustParetoCandidate,
    RobustParetoResult,
    _evaluate_spec_candidate,
    evaluate_robust_pareto_shortlist,
    optimize_pareto_front,
)
from printsim.schema import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _load_example(filename: str) -> PrinterSpec:
    return PrinterSpec.from_yaml(EXAMPLES_DIR / filename)


def _eval_point(spec: PrinterSpec, point_id: str, label: str) -> ParetoPoint:
    return _evaluate_spec_candidate(
        spec=spec.model_copy(deep=True),
        changes=[label],
        filament_id="pla",
        point_id=point_id,
        label=label,
    ).point


class TestRobustParetoShortlist:
    """Core Rank 20 acceptance checks: budget, shared sampling, reversals, ties, and pricing."""

    def test_pareto_shortlist_under_fixed_budget_is_deterministic_and_reproducible(self) -> None:
        base_spec = _load_example("voron_trident_300.yaml")
        t0 = time.perf_counter()
        pareto_res = optimize_pareto_front(base_spec, population_size=8, generations=2, seed=42)
        assert len(pareto_res.pareto_front) >= 3

        budget = 27  # 3 candidates * 3 conditions * 3 draws = 27 exact FEA solves
        progress_events: list[tuple[int, int, str]] = []

        r1 = evaluate_robust_pareto_shortlist(
            base_spec,
            pareto_res,
            objective="safe_max_accel_mm_s2",
            shortlist_size=3,
            n_draws=10,  # Intentionally exceeds budget -> must be capped to 3 draws
            evaluation_budget=budget,
            seed=123,
            progress_cb=lambda cur, tot, msg: progress_events.append((cur, tot, msg)),
        )
        r2 = evaluate_robust_pareto_shortlist(
            base_spec,
            pareto_res,
            objective="safe_max_accel_mm_s2",
            shortlist_size=3,
            n_draws=10,
            evaluation_budget=budget,
            seed=123,
        )
        elapsed_s = time.perf_counter() - t0
        assert elapsed_s < time_budget(25.0, 125.0), f"Test exceeded time budget: {elapsed_s:.2f}s"

        assert isinstance(r1, RobustParetoResult)
        assert r1.evaluation_budget == budget
        assert r1.evaluations_used <= budget
        assert r1.evaluations_used == 27
        assert r1.n_draws == 3
        assert r1.n_draws_requested == 10
        assert len(r1.operating_conditions) == 3
        assert len(r1.shared_draw_z) == r1.n_draws
        assert set(r1.shared_uncertainty_factors) == {
            "corner_joint",
            "gantry_bracket",
            "belt",
            "belt_pretension",
            "rail_quality",
            "rail_preload",
            "chamber_temp",
        }
        assert len(progress_events) >= 2
        assert progress_events[-1][0] == progress_events[-1][1]

        # Win probabilities conserve probability mass and ranks are a valid permutation
        assert sum(c.win_probability for c in r1.candidates) == pytest.approx(1.0)
        assert [c.robust_rank for c in r1.candidates] == [1, 2, 3]
        assert sorted(c.nominal_rank for c in r1.candidates) == [1, 2, 3]
        assert all(0.0 <= c.rank_reversal_rate <= 1.0 for c in r1.candidates)
        assert 0.0 <= r1.top_pick_reversal_rate <= 1.0
        assert 0.0 <= r1.overall_rank_reversal_rate <= 1.0
        assert r1.verdict in ("supported_winner", "indistinguishable")

        # Exact deterministic reproducibility across identical seeds
        assert r1.shared_draw_z == r2.shared_draw_z
        assert r1.verdict == r2.verdict
        assert r1.robust_winner_id == r2.robust_winner_id
        assert r1.top_pick_reversal_rate == pytest.approx(r2.top_pick_reversal_rate)
        assert r1.overall_rank_reversal_rate == pytest.approx(r2.overall_rank_reversal_rate)
        for c1, c2 in zip(r1.candidates, r2.candidates, strict=True):
            assert isinstance(c1, RobustParetoCandidate)
            assert c1.candidate_id == c2.candidate_id
            assert c1.robust_rank == c2.robust_rank
            assert c1.nominal_rank == c2.nominal_rank
            assert c1.win_probability == pytest.approx(c2.win_probability)
            assert c1.rank_reversal_rate == pytest.approx(c2.rank_reversal_rate)
            assert c1.draw_values == pytest.approx(c2.draw_values)
            assert c1.draw_ranks == c2.draw_ranks

        # Clean finite JSON serialization (both compact and with specs)
        payload = json.loads(json.dumps(r1.to_dict(include_specs=False), allow_nan=False))
        assert payload["evaluations_used"] == 27
        assert payload["evaluation_budget"] == 27
        assert len(payload["candidates"]) == 3
        assert all("spec" not in c for c in payload["candidates"])

        payload_with_specs = json.loads(json.dumps(r1.to_dict(include_specs=True), allow_nan=False))
        assert all("spec" in c for c in payload_with_specs["candidates"])

    def test_nominal_vs_robust_rank_reversal_under_operating_duty_conditions(self) -> None:
        """A candidate that wins at room-temp center can reverse under warm enclosed duty."""
        base_spec = _load_example("voron_trident_300.yaml")
        base_spec.frame.chamber_temp_c = 25.0

        # Candidate A: ABS printed mounts/brackets with a lighter toolhead -> higher nominal center
        # accel at 25 C, but ABS softens strongly in a warm enclosed chamber (+45 C -> 70 C).
        spec_abs_light = base_spec.model_copy(deep=True)
        spec_abs_light.name = "ABS Light"
        spec_abs_light.gantry.bracket_material = "abs_printed"
        spec_abs_light.toolhead.mount_material = "abs_printed"
        spec_abs_light.toolhead.total_mass_g = max(180.0, float(base_spec.toolhead.total_mass_g) - 90.0)
        spec_abs_light.gantry.belt.type = "gt2_9mm"
        spec_abs_light.gantry.belt.pretension_n = 55.0
        spec_abs_light.gantry.double_shear_pulleys = True

        # Candidate B: CNC aluminum brackets & mount with slightly heavier toolhead -> slightly
        # lower nominal center accel at 25 C, but thermally invariant at 70 C warm duty.
        spec_cnc_stable = base_spec.model_copy(deep=True)
        spec_cnc_stable.name = "CNC Stable"
        spec_cnc_stable.gantry.bracket_material = "aluminum_6061_t6"
        spec_cnc_stable.toolhead.mount_material = "aluminum_6061_t6"
        spec_cnc_stable.toolhead.internal_stiffness_n_per_mm = 1850.0
        spec_cnc_stable.toolhead.total_mass_g = float(base_spec.toolhead.total_mass_g) + 10.0
        spec_cnc_stable.gantry.belt.type = "gt2_9mm"
        spec_cnc_stable.gantry.belt.pretension_n = 55.0
        spec_cnc_stable.gantry.double_shear_pulleys = True

        pt_abs = _eval_point(spec_abs_light, "abs_light", "ABS Light")
        pt_cnc = _eval_point(spec_cnc_stable, "cnc_stable", "CNC Stable")
        assert pt_abs.safe_max_accel_mm_s2 > pt_cnc.safe_max_accel_mm_s2

        # Snapshot original specs to verify zero mutation
        abs_before = spec_abs_light.model_dump(mode="json")
        cnc_before = spec_cnc_stable.model_dump(mode="json")

        warm_conditions = [
            OperatingCondition("center_room", (0.5, 0.5, 0.5), chamber_temp_delta_c=0.0),
            OperatingCondition("corner_warm_duty", (0.15, 0.85, 0.85), chamber_temp_delta_c=45.0),
        ]
        res = evaluate_robust_pareto_shortlist(
            base_spec,
            [pt_abs, pt_cnc],
            objective="safe_max_accel_mm_s2",
            n_draws=4,
            operating_conditions=warm_conditions,
            condition_aggregation="worst_case",
            evaluation_budget=16,
            seed=7,
        )

        # Input specs must remain untouched
        assert spec_abs_light.model_dump(mode="json") == abs_before
        assert spec_cnc_stable.model_dump(mode="json") == cnc_before

        assert res.evaluations_used == 16
        assert res.nominal_winner_id == "abs_light"
        assert res.robust_winner_id == "cnc_stable"
        assert res.nominal_winner_changed is True
        assert res.top_pick_reversal_rate > 0.0
        assert res.overall_rank_reversal_rate > 0.0

        by_id = {c.candidate_id: c for c in res.candidates}
        # Per-condition medians capture the warm-duty softening of ABS vs CNC aluminum
        abs_drop = (
            by_id["abs_light"].condition_medians["center_room"]
            - by_id["abs_light"].condition_medians["corner_warm_duty"]
        )
        cnc_drop = (
            by_id["cnc_stable"].condition_medians["center_room"]
            - by_id["cnc_stable"].condition_medians["corner_warm_duty"]
        )
        assert abs_drop > cnc_drop, "Warm enclosed duty must soften ABS more than CNC aluminum"
        assert by_id["cnc_stable"].nominal_rank == 2
        assert by_id["cnc_stable"].robust_rank == 1
        assert by_id["cnc_stable"].rank_changed_vs_nominal is True
        assert by_id["cnc_stable"].rank_delta_vs_nominal == 1
        assert by_id["abs_light"].nominal_rank == 1
        assert by_id["abs_light"].robust_rank == 2
        assert by_id["abs_light"].rank_delta_vs_nominal == -1
        assert by_id["abs_light"].rank_reversal_rate > 0.0
        assert by_id["cnc_stable"].win_probability > by_id["abs_light"].win_probability
        assert sum(c.win_probability for c in res.candidates) == pytest.approx(1.0)

    def test_identical_and_near_tie_candidates_are_flagged_indistinguishable(self) -> None:
        base_spec = _load_example("voron_trident_300.yaml")
        pt_a = _eval_point(base_spec, "build_a", "Build A")
        pt_a_clone = replace(pt_a, id="build_a_clone", label="Build A Clone")

        # 1. Exact identical pair under shared sampling -> exact 50/50 split & indistinguishable
        conds = [
            OperatingCondition("center", (0.5, 0.5, 0.5), 0.0),
            OperatingCondition("corner", (0.15, 0.85, 0.5), 10.0),
        ]
        res_exact = evaluate_robust_pareto_shortlist(
            base_spec,
            [pt_a, pt_a_clone],
            objective="safe_max_accel_mm_s2",
            n_draws=4,
            operating_conditions=conds,
            seed=99,
        )
        assert res_exact.verdict == "indistinguishable"
        assert set(res_exact.indistinguishable_candidate_ids) == {"build_a", "build_a_clone"}
        assert res_exact.top_pick_reversal_rate == pytest.approx(0.0)
        assert res_exact.overall_rank_reversal_rate == pytest.approx(0.0)
        for cand in res_exact.candidates:
            assert cand.win_probability == pytest.approx(0.5)
            assert cand.strict_win_probability == pytest.approx(0.0)
            assert cand.rank_reversal_rate == pytest.approx(0.0)

        # 2. Negligible perturbation (+1.5 g toolhead mass -> <0.5% delta) -> still indistinguishable
        near_spec = base_spec.model_copy(deep=True)
        near_spec.toolhead.total_mass_g = float(base_spec.toolhead.total_mass_g) + 1.5
        pt_near = _eval_point(near_spec, "build_near", "Build Near-Tie")

        res_near = evaluate_robust_pareto_shortlist(
            base_spec,
            [pt_a, pt_near],
            objective="safe_max_accel_mm_s2",
            n_draws=4,
            operating_conditions=conds,
            seed=99,
        )
        assert res_near.verdict == "indistinguishable"
        assert set(res_near.indistinguishable_candidate_ids) == {"build_a", "build_near"}
        assert res_near.top_pair_median_margin is not None
        assert res_near.top_pair_median_margin <= res_near.practical_equivalence_eps

        # 3. Clear structural & drive upgrade -> supported_winner
        strong_spec = base_spec.model_copy(deep=True)
        strong_spec.gantry.drive_mode = "awd"
        strong_spec.gantry.belt.type = "gt2_9mm"
        strong_spec.gantry.belt.pretension_n = 62.0
        strong_spec.gantry.double_shear_pulleys = True
        strong_spec.gantry.bracket_material = "aluminum_6061_t6"
        strong_spec.gantry.x_beam_profile = "cf_tube_20x20_carbonara"
        strong_spec.gantry.x_beam_material = "carbon_fiber_torsional_45"
        strong_spec.frame.enclosed_panels = True
        strong_spec.frame.panel_mounting = "bolted_structural"
        strong_spec.frame.panel_material = "acm_dibond"
        strong_spec.frame.panel_thickness_mm = 4.0
        strong_spec.frame.bolt_panels_to_gantry = True
        pt_strong = _eval_point(strong_spec, "awd_upgrade", "AWD Upgrade")

        res_clear = evaluate_robust_pareto_shortlist(
            base_spec,
            [pt_a, pt_strong],
            objective="safe_max_accel_mm_s2",
            n_draws=4,
            operating_conditions=conds,
            seed=99,
        )
        assert res_clear.verdict == "supported_winner"
        assert res_clear.robust_winner_id == "awd_upgrade"
        assert res_clear.indistinguishable_candidate_ids == []
        assert res_clear.candidates[0].win_probability >= 0.75
        assert res_clear.top_pair_median_margin is not None
        assert res_clear.top_pair_median_margin > res_clear.practical_equivalence_eps

    def test_missing_price_disclosure_never_fabricates_zero(self) -> None:
        belted_spec = _load_example("box_cartesian_renocart.yaml")
        linear_spec = belted_spec.model_copy(deep=True)
        linear_spec.gantry.x_drive_kind = "linear_motor"
        assert linear_spec.gantry.linear_motor.unit_cost_usd is None

        pt_belted = _eval_point(belted_spec, "belted_priced", "Belted Priced")
        pt_linear = _eval_point(linear_spec, "linear_unpriced", "Linear Unpriced")

        assert pt_belted.total_cost_usd is not None and pt_belted.total_cost_usd > 0.0
        assert pt_linear.total_cost_usd is None
        assert pt_linear.known_subtotal_usd > 0.0
        assert pt_linear.unpriced_items == ["MTR-LINEAR-X"]

        conds = [
            OperatingCondition("center", (0.5, 0.5, 0.5), 0.0),
            OperatingCondition("corner", (0.2, 0.8, 0.5), 10.0),
        ]

        # 1. On a physical objective, both compete fairly while missing price is cleanly disclosed
        res_accel = evaluate_robust_pareto_shortlist(
            belted_spec,
            [pt_belted, pt_linear],
            objective="safe_max_accel_mm_s2",
            n_draws=3,
            operating_conditions=conds,
            seed=11,
        )
        assert res_accel.has_unpriced_candidates is True
        assert res_accel.unpriced_candidate_ids == ["linear_unpriced"]
        assert res_accel.pricing_disclosure is not None
        assert "MTR-LINEAR-X" in res_accel.pricing_disclosure
        assert "$0" in res_accel.pricing_disclosure

        by_id = {c.candidate_id: c for c in res_accel.candidates}
        assert by_id["linear_unpriced"].total_cost_usd is None
        assert by_id["linear_unpriced"].unpriced is True
        assert by_id["linear_unpriced"].pricing_status == "unpriced"
        assert by_id["linear_unpriced"].known_subtotal_usd == pytest.approx(pt_linear.known_subtotal_usd)
        assert by_id["linear_unpriced"].unpriced_items == ["MTR-LINEAR-X"]
        assert by_id["linear_unpriced"].breakeven_unpriced_budget_usd == pytest.approx(
            round(pt_belted.total_cost_usd - pt_linear.known_subtotal_usd, 2)
        )
        assert by_id["belted_priced"].unpriced is False
        assert by_id["belted_priced"].pricing_status == "priced"

        # 2. On cost_efficiency, unpriced candidate MUST NOT get $0 fabricated or beat priced
        res_cost = evaluate_robust_pareto_shortlist(
            belted_spec,
            [pt_belted, pt_linear],
            objective="cost_efficiency",
            n_draws=3,
            operating_conditions=conds,
            seed=11,
        )
        assert res_cost.robust_winner_id == "belted_priced"
        assert res_cost.verdict == "supported_winner"
        assert res_cost.has_unpriced_candidates is True
        cost_by_id = {c.candidate_id: c for c in res_cost.candidates}
        assert cost_by_id["linear_unpriced"].total_cost_usd is None
        assert cost_by_id["linear_unpriced"].unpriced is True
        assert cost_by_id["linear_unpriced"].robust_objective_median is None
        assert cost_by_id["linear_unpriced"].win_probability == pytest.approx(0.0)
        assert cost_by_id["belted_priced"].win_probability == pytest.approx(1.0)

        payload = json.loads(json.dumps(res_cost.to_dict(), allow_nan=False))
        unpriced_row = next(c for c in payload["candidates"] if c["candidate_id"] == "linear_unpriced")
        assert unpriced_row["total_cost_usd"] is None
        assert unpriced_row["unpriced"] is True
        assert unpriced_row["robust_objective_median"] is None

        # 3. All-unpriced shortlist on cost_efficiency -> indistinguishable, zero $0 fabrication
        pt_linear_2 = replace(pt_linear, id="linear_unpriced_2", label="Linear Unpriced 2")
        res_all_unpriced = evaluate_robust_pareto_shortlist(
            belted_spec,
            [pt_linear, pt_linear_2],
            objective="cost_efficiency",
            n_draws=2,
            operating_conditions=[OperatingCondition("center", (0.5, 0.5, 0.5), 0.0)],
            seed=11,
        )
        assert res_all_unpriced.verdict == "indistinguishable"
        assert all(c.total_cost_usd is None and c.unpriced for c in res_all_unpriced.candidates)
        assert all(c.win_probability == pytest.approx(0.0) for c in res_all_unpriced.candidates)

    def test_infeasible_filtering_tight_budget_mean_aggregation_and_validation(self) -> None:
        base_spec = _load_example("voron_trident_300.yaml")
        pt_ok = _eval_point(base_spec, "ok_1", "OK 1")
        pt_bad = replace(pt_ok, id="bad_collision", feasible=False, failed_constraints=["collision"])

        # Raw PrinterSpec + ParetoPoint + infeasible candidate under tight budget
        alt_spec = base_spec.model_copy(deep=True)
        alt_spec.gantry.belt.type = "gt2_9mm"
        alt_spec.gantry.belt.pretension_n = 55.0
        alt_spec.gantry.double_shear_pulleys = True

        # Budget = 9: 1 nominal eval for alt_spec + 2 candidates * 2 draws * 2 conditions = 9
        res = evaluate_robust_pareto_shortlist(
            base_spec,
            [pt_ok, pt_bad, alt_spec],
            objective="nozzle_deflection_um",
            n_draws=5,
            condition_aggregation="mean",
            evaluation_budget=9,
            seed=5,
        )
        assert res.excluded_infeasible_ids == ["bad_collision"]
        assert res.evaluations_used <= 9
        assert res.n_draws >= 2
        assert len(res.candidates) == 2
        assert res.higher_is_better is False

        # Validation errors
        with pytest.raises(ValueError, match="Unsupported objective"):
            evaluate_robust_pareto_shortlist(base_spec, [pt_ok], objective="invalid_obj")
        with pytest.raises(ValueError, match="condition_aggregation"):
            evaluate_robust_pareto_shortlist(base_spec, [pt_ok], condition_aggregation="median")
        with pytest.raises(ValueError, match="No feasible candidates"):
            evaluate_robust_pareto_shortlist(base_spec, [pt_bad])
        with pytest.raises(ValueError, match="evaluation_budget"):
            evaluate_robust_pareto_shortlist(base_spec, [pt_ok, replace(pt_ok, id="ok_2")], evaluation_budget=1)

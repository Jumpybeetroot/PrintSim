"""Acceptance tests for Rank 37: Break-Even BOM Quotes & Upgrade Cost-Per-Gain."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from printsim.engine.pareto import (
    ParetoPoint,
    evaluate_pareto_batch,
    evaluate_pareto_point_breakeven,
    evaluate_pareto_upgrade_cost_per_gain,
    finalize_pareto_from_evaluations,
    optimize_pareto_front,
    _encode_baseline_vector,
)
from printsim.geometry.bom import (
    BOMBreakEvenQuote,
    UpgradeCostPerGain,
    compute_bom_breakeven_quote,
    compute_upgrade_cost_per_gain,
    generate_bom,
)
from printsim.schema import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _load_example(filename: str) -> PrinterSpec:
    return PrinterSpec.from_yaml(EXAMPLES_DIR / filename)


class TestBOMBreakEvenQuote:
    """Verify exact break-even quote thresholds and decision flips on unpriced linear builds."""

    def test_linear_x_missing_price_flips_budget_decision_at_exact_threshold(self) -> None:
        spec = _load_example("box_cartesian_renocart.yaml")
        spec.gantry.x_drive_kind = "linear_motor"
        assert spec.gantry.linear_motor.unit_cost_usd is None

        bom = generate_bom(spec)
        assert bom.total_cost_usd is None
        assert bom.unpriced_items == ["MTR-LINEAR-X"]

        target_budget = round(bom.known_subtotal_usd + 275.40, 2)
        quote = bom.breakeven_quote(target_budget_usd=target_budget)
        assert isinstance(quote, BOMBreakEvenQuote)
        assert quote.basis == "target_budget"
        assert quote.decision == "quote_required"
        assert quote.meets_target_if_priced is None
        assert quote.unpriced_items == ["MTR-LINEAR-X"]
        assert quote.unpriced_total_quantity == pytest.approx(1.0)
        assert quote.unpriced_unit == "pairs"
        assert quote.breakeven_unpriced_budget_usd == pytest.approx(275.40)
        assert quote.breakeven_unit_cost_usd == pytest.approx(275.40)

        # JSON serialization must be strictly finite and faithful.
        exported = json.loads(json.dumps(quote.to_dict(), allow_nan=False))
        assert exported["breakeven_unpriced_budget_usd"] == pytest.approx(275.40)

        # Supplying a price just below the threshold fits the budget.
        spec_below = spec.model_copy(deep=True)
        spec_below.gantry.linear_motor.unit_cost_usd = quote.breakeven_unit_cost_usd - 0.01
        bom_below = generate_bom(spec_below)
        res_below = bom_below.breakeven_quote(target_budget_usd=target_budget)
        assert bom_below.total_cost_usd == pytest.approx(target_budget - 0.01)
        assert res_below.decision == "within_budget"
        assert res_below.meets_target_if_priced is True
        assert res_below.breakeven_unpriced_budget_usd is None

        # Supplying the exact threshold fits the budget (<= target_budget).
        spec_exact = spec.model_copy(deep=True)
        spec_exact.gantry.linear_motor.unit_cost_usd = quote.breakeven_unit_cost_usd
        bom_exact = generate_bom(spec_exact)
        res_exact = bom_exact.breakeven_quote(target_budget_usd=target_budget)
        assert bom_exact.total_cost_usd == pytest.approx(target_budget)
        assert res_exact.decision == "within_budget"
        assert res_exact.meets_target_if_priced is True

        # Supplying a price just above the threshold flips to over_budget.
        spec_above = spec.model_copy(deep=True)
        spec_above.gantry.linear_motor.unit_cost_usd = quote.breakeven_unit_cost_usd + 0.01
        bom_above = generate_bom(spec_above)
        res_above = bom_above.breakeven_quote(target_budget_usd=target_budget)
        assert bom_above.total_cost_usd == pytest.approx(target_budget + 0.01)
        assert res_above.decision == "over_budget"
        assert res_above.meets_target_if_priced is False

    @pytest.mark.parametrize("axis, expected_qty", [("X", 1), ("Y", 2)])
    def test_linear_axis_flips_comparator_decision_at_exact_unit_threshold(
        self, axis: str, expected_qty: int
    ) -> None:
        belted_spec = _load_example("box_cartesian_renocart.yaml")
        comparator_bom = generate_bom(belted_spec)
        assert comparator_bom.total_cost_usd is not None

        lin_spec = belted_spec.model_copy(deep=True)
        setattr(lin_spec.gantry, f"{axis.lower()}_drive_kind", "linear_motor")
        lin_bom = generate_bom(lin_spec)
        assert lin_bom.unpriced_items == [f"MTR-LINEAR-{axis}"]

        # Removing rotary motors + belts lowers known_subtotal below belted comparator.
        assert lin_bom.known_subtotal_usd < comparator_bom.total_cost_usd
        expected_total_threshold = round(comparator_bom.total_cost_usd - lin_bom.known_subtotal_usd, 2)
        expected_unit_threshold = round(expected_total_threshold / expected_qty, 4)

        quote = compute_bom_breakeven_quote(lin_bom, comparator_bom=comparator_bom)
        assert quote.basis == "comparator"
        assert quote.decision == "quote_required"
        assert quote.unpriced_total_quantity == pytest.approx(expected_qty)
        assert quote.breakeven_unpriced_budget_usd == pytest.approx(expected_total_threshold)
        assert quote.breakeven_unit_cost_usd == pytest.approx(expected_unit_threshold)

        # Just below per-unit threshold strictly beats the comparator on total cost.
        below_spec = lin_spec.model_copy(deep=True)
        below_spec.gantry.linear_motor.unit_cost_usd = round(expected_unit_threshold - 0.01, 2)
        bom_below = generate_bom(below_spec)
        dec_below = compute_bom_breakeven_quote(bom_below, comparator_bom=comparator_bom)
        assert bom_below.total_cost_usd < comparator_bom.total_cost_usd
        assert dec_below.decision == "beats_comparator"
        assert dec_below.meets_target_if_priced is True

        # Just above per-unit threshold exceeds the comparator on total cost.
        above_spec = lin_spec.model_copy(deep=True)
        above_spec.gantry.linear_motor.unit_cost_usd = round(expected_unit_threshold + 0.01, 2)
        bom_above = generate_bom(above_spec)
        dec_above = compute_bom_breakeven_quote(bom_above, comparator_bom=comparator_bom)
        assert bom_above.total_cost_usd > comparator_bom.total_cost_usd
        assert dec_above.decision == "exceeds_comparator"
        assert dec_above.meets_target_if_priced is False

    def test_infeasible_at_zero_quote_and_unresolved_comparator(self) -> None:
        spec = _load_example("box_cartesian_renocart.yaml")
        spec.gantry.x_drive_kind = "linear_motor"
        bom = generate_bom(spec)

        # Budget below known_subtotal cannot be met even at $0 quote.
        tight_budget = round(bom.known_subtotal_usd - 50.0, 2)
        quote = compute_bom_breakeven_quote(bom, target_budget_usd=tight_budget)
        assert quote.breakeven_unpriced_budget_usd is None
        assert quote.breakeven_unit_cost_usd is None
        assert quote.raw_headroom_usd == pytest.approx(-50.0)
        assert quote.meets_target_if_priced is False
        assert quote.decision == "infeasible_at_zero_quote"

        # Unpriced comparator yields unresolved_comparator instead of raising.
        unpriced_comp = compute_bom_breakeven_quote(bom, comparator_bom=bom)
        assert unpriced_comp.decision == "unresolved_comparator"
        assert unpriced_comp.breakeven_unpriced_budget_usd is None
        assert unpriced_comp.target_total_cost_usd is None

    def test_invalid_arguments_raise_value_error(self) -> None:
        bom = generate_bom(_load_example("box_cartesian_renocart.yaml"))
        with pytest.raises(ValueError):
            compute_bom_breakeven_quote(bom)
        with pytest.raises(ValueError):
            compute_bom_breakeven_quote(bom, target_budget_usd=1000.0, comparator_total_cost_usd=1000.0)
        with pytest.raises(ValueError):
            compute_bom_breakeven_quote(bom, target_budget_usd=-10.0)
        with pytest.raises(ValueError):
            compute_bom_breakeven_quote(bom, target_budget_usd=float("nan"))


class TestUpgradeCostPerGain:
    """Verify incremental cost-per-gain math and explicit suppression of non-actionable ratios."""

    def test_positive_gain_above_noise_floor_computes_exact_ratio(self) -> None:
        # +$150 for +3,000 mm/s² -> $50.00 / (1000 mm/s²)
        res = compute_upgrade_cost_per_gain(
            baseline_cost_usd=1200.0,
            upgrade_cost_usd=1350.0,
            baseline_metric=5000.0,
            upgrade_metric=8000.0,
            metric="safe_max_accel_mm_s2",
        )
        assert isinstance(res, UpgradeCostPerGain)
        assert res.suppressed is False
        assert res.suppression_reason is None
        assert res.unit_label == "$/(1000 mm/s²)"
        assert res.delta_cost_usd == pytest.approx(150.0)
        assert res.delta_gain == pytest.approx(3000.0)
        assert res.cost_per_gain_unit_usd == pytest.approx(50.0)
        assert json.loads(json.dumps(res.to_dict(), allow_nan=False))["cost_per_gain_unit_usd"] == 50.0

        # Lower-is-better metric (nozzle deflection reduction: 12.0 um -> 7.0 um = +5.0 um gain)
        defl_res = compute_upgrade_cost_per_gain(
            baseline_cost_usd=1000.0,
            upgrade_cost_usd=1100.0,
            baseline_metric=12.0,
            upgrade_metric=7.0,
            metric="nozzle_deflection_um",
        )
        assert defl_res.suppressed is False
        assert defl_res.delta_gain == pytest.approx(5.0)
        assert defl_res.cost_per_gain_unit_usd == pytest.approx(20.0)

    def test_zero_negative_negligible_and_unresolved_gains_are_suppressed(self) -> None:
        # 1. Zero gain
        zero = compute_upgrade_cost_per_gain(1000.0, 1150.0, 6000.0, 6000.0)
        assert zero.cost_per_gain_unit_usd is None
        assert zero.suppressed is True
        assert zero.suppression_reason == "non_positive_gain"

        # 2. Negative gain (regression)
        reg = compute_upgrade_cost_per_gain(1000.0, 1150.0, 6000.0, 5500.0)
        assert reg.cost_per_gain_unit_usd is None
        assert reg.suppressed is True
        assert reg.suppression_reason == "non_positive_gain"

        # 3. Negligible positive gain below absolute noise floor (50 mm/s² < 250 mm/s²)
        neg_abs = compute_upgrade_cost_per_gain(1000.0, 1150.0, 6000.0, 6050.0)
        assert neg_abs.cost_per_gain_unit_usd is None
        assert neg_abs.suppressed is True
        assert neg_abs.suppression_reason == "negligible_gain"

        # 4. Negligible gain below explicit repeatability uncertainty (400 < 600 mm/s²)
        neg_unc = compute_upgrade_cost_per_gain(
            1000.0, 1150.0, 6000.0, 6400.0, gain_uncertainty=600.0
        )
        assert neg_unc.cost_per_gain_unit_usd is None
        assert neg_unc.suppressed is True
        assert neg_unc.suppression_reason == "negligible_gain"

        # 5. Unresolved cost (missing linear motor price)
        unres_cost = compute_upgrade_cost_per_gain(1000.0, None, 6000.0, 12000.0)
        assert unres_cost.cost_per_gain_unit_usd is None
        assert unres_cost.suppressed is True
        assert unres_cost.suppression_reason == "unresolved_cost"

        # 6. Unresolved metric
        unres_gain = compute_upgrade_cost_per_gain(1000.0, 1200.0, 6000.0, None)
        assert unres_gain.cost_per_gain_unit_usd is None
        assert unres_gain.suppressed is True
        assert unres_gain.suppression_reason == "unresolved_gain"


class TestParetoBreakEvenIntegration:
    """Verify break-even quote thresholds and cost-per-gain ratios in the Pareto engine."""

    def test_pareto_reports_exact_breakeven_and_flips_on_quote(self) -> None:
        spec = _load_example("box_cartesian_renocart.yaml")
        spec.gantry.x_drive_kind = "linear_motor"
        bom = generate_bom(spec)
        target_budget = round(bom.known_subtotal_usd + 180.0, 2)

        genes = list(_encode_baseline_vector(spec))
        (rec,) = evaluate_pareto_batch(spec, [genes])
        res = finalize_pareto_from_evaluations(
            spec,
            [rec],
            baseline_evaluation=rec,
            target_budget_usd=target_budget,
        )

        assert res.pareto_front == []
        assert res.unpriced_feasible_count == 1
        assert res.baseline.total_cost_usd is None
        assert res.baseline.unpriced_items == ["MTR-LINEAR-X"]
        assert res.baseline.breakeven_unpriced_budget_usd == pytest.approx(180.0)
        assert len(res.unpriced_candidates) == 1
        assert res.unpriced_candidates[0].breakeven_unpriced_budget_usd == pytest.approx(180.0)

        payload = json.loads(json.dumps(res.to_dict(include_specs=False), allow_nan=False))
        assert payload["target_budget_usd"] == pytest.approx(target_budget)
        assert payload["baseline"]["breakeven_unpriced_budget_usd"] == pytest.approx(180.0)
        assert payload["unpriced_candidates"][0]["breakeven_unpriced_budget_usd"] == pytest.approx(180.0)

        # Helper agrees with BOM break-even quote and flips across threshold.
        point_quote = evaluate_pareto_point_breakeven(
            res.baseline, target_budget_usd=target_budget
        )
        assert point_quote.breakeven_unpriced_budget_usd == pytest.approx(180.0)
        assert point_quote.breakeven_unit_cost_usd == pytest.approx(180.0)

        # Supplying quote just below vs just above flips budget fit on priced Pareto result.
        below_spec = spec.model_copy(deep=True)
        below_spec.gantry.linear_motor.unit_cost_usd = 179.99
        (rec_below,) = evaluate_pareto_batch(below_spec, [genes])
        res_below = finalize_pareto_from_evaluations(
            below_spec, [rec_below], baseline_evaluation=rec_below, target_budget_usd=target_budget
        )
        assert res_below.pareto_front[0].total_cost_usd <= target_budget

        above_spec = spec.model_copy(deep=True)
        above_spec.gantry.linear_motor.unit_cost_usd = 180.01
        (rec_above,) = evaluate_pareto_batch(above_spec, [genes])
        res_above = finalize_pareto_from_evaluations(
            above_spec, [rec_above], baseline_evaluation=rec_above, target_budget_usd=target_budget
        )
        assert res_above.pareto_front[0].total_cost_usd > target_budget

    def test_pareto_upgrade_cost_per_gain_and_suppression(self) -> None:
        spec = _load_example("voron_trident_300.yaml")
        result = optimize_pareto_front(spec, population_size=6, generations=1, seed=42)

        assert result.baseline.cost_per_1000_accel_usd is None
        assert len(result.pareto_front) >= 2

        # Any frontier point with a large accel gain over baseline gets a finite ratio.
        gainers = [
            pt for pt in result.pareto_front
            if pt.safe_max_accel_mm_s2 - result.baseline.safe_max_accel_mm_s2 >= 500.0
        ]
        assert len(gainers) >= 1
        for pt in gainers:
            assert pt.cost_per_1000_accel_usd is not None
            cpg = evaluate_pareto_upgrade_cost_per_gain(result.baseline, pt)
            assert cpg.suppressed is False
            assert cpg.cost_per_gain_unit_usd == pytest.approx(pt.cost_per_1000_accel_usd)

        # Synthetic negligible-gain candidate has ratio explicitly suppressed (None).
        tiny_gain_pt = ParetoPoint(
            id="tiny",
            label="Tiny Gain",
            changes=["Minor tweak"],
            total_cost_usd=(result.baseline.total_cost_usd or 1000.0) + 75.0,
            known_subtotal_usd=(result.baseline.total_cost_usd or 1000.0) + 75.0,
            safe_max_accel_mm_s2=result.baseline.safe_max_accel_mm_s2 + 25.0,
            nozzle_deflection_um=result.baseline.nozzle_deflection_um,
            fundamental_freq_hz=result.baseline.fundamental_freq_hz,
            max_flow_mm3_s=result.baseline.max_flow_mm3_s,
            total_mass_kg=result.baseline.total_mass_kg,
            composite_score=result.baseline.composite_score,
            spec=spec,
        )
        cpg_tiny = evaluate_pareto_upgrade_cost_per_gain(result.baseline, tiny_gain_pt)
        assert cpg_tiny.cost_per_gain_unit_usd is None
        assert cpg_tiny.suppressed is True
        assert cpg_tiny.suppression_reason == "negligible_gain"

        # Unpriced candidate also suppresses ratio.
        unpriced_pt = ParetoPoint(
            id="unpriced",
            label="Unpriced",
            changes=["Linear X"],
            total_cost_usd=None,
            known_subtotal_usd=900.0,
            safe_max_accel_mm_s2=result.baseline.safe_max_accel_mm_s2 + 5000.0,
            nozzle_deflection_um=result.baseline.nozzle_deflection_um,
            fundamental_freq_hz=result.baseline.fundamental_freq_hz,
            max_flow_mm3_s=result.baseline.max_flow_mm3_s,
            total_mass_kg=result.baseline.total_mass_kg,
            composite_score=result.baseline.composite_score,
            spec=spec,
            unpriced_items=["MTR-LINEAR-X"],
        )
        cpg_unpriced = evaluate_pareto_upgrade_cost_per_gain(result.baseline, unpriced_pt)
        assert cpg_unpriced.cost_per_gain_unit_usd is None
        assert cpg_unpriced.suppressed is True
        assert cpg_unpriced.suppression_reason == "unresolved_cost"

"""Acceptance tests for correlated paired A/B uncertainty & model-form discrepancy (Rank 6)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from printsim.engine.signoff import (
    _build_discrepancy_subsamples,
    _norm_ppf,
    _recompute_achievable_accel,
    compare_designs_with_uncertainty,
    estimate_model_discrepancy,
)
from printsim.schema.printer import PrinterSpec


def test_norm_ppf_and_discrepancy_subsamples_exact_moments() -> None:
    """Analytical checks: inverse normal accuracy and exact sign-symmetric discrepancy moments."""
    assert _norm_ppf(0.5) == pytest.approx(0.0, abs=1e-9)
    assert _norm_ppf(0.95) == pytest.approx(1.6448536269514722, abs=1e-7)
    assert _norm_ppf(0.05) == pytest.approx(-1.6448536269514722, abs=1e-7)

    # Identical correlation rho=1 -> zero difference bit-for-bit
    db_id, dc_id = _build_discrepancy_subsamples(0.09, 0.09, 1.0, 25, seed=7)
    assert np.allclose(dc_id - db_id, 0.0, atol=1e-15)
    assert float(np.mean(db_id)) == pytest.approx(0.0, abs=1e-12)
    assert float(np.median(db_id)) == pytest.approx(0.0, abs=1e-12)
    assert float(np.std(db_id, ddof=0)) == pytest.approx(0.09, rel=1e-12)

    # Correlated rho=0.8 -> exact marginal sigmas, paired difference sigma, and zero median
    sig_b, sig_c, rho = 0.092, 0.092, 0.81
    db, dc = _build_discrepancy_subsamples(sig_b, sig_c, rho, 25, seed=42)
    diff = dc - db
    expected_diff_sig = math.sqrt(sig_b**2 + sig_c**2 - 2.0 * rho * sig_b * sig_c)
    assert float(np.mean(diff)) == pytest.approx(0.0, abs=1e-12)
    assert float(np.median(diff)) == pytest.approx(0.0, abs=1e-12)
    assert float(np.std(diff, ddof=0)) == pytest.approx(expected_diff_sig, rel=1e-12)


def test_recompute_achievable_accel_handles_three_way_constraints_and_isolation() -> None:
    """Active constraint recomputation selects min(shaper, motor, belt) and respects isolation/stall."""
    assert _recompute_achievable_accel(
        5000.0, 9000.0, 12000.0, rigid_motors=False, rigid_belts=False, is_stalled=False
    ) == (5000.0, "shaper")
    assert _recompute_achievable_accel(
        9000.0, 4200.0, 12000.0, rigid_motors=False, rigid_belts=False, is_stalled=False
    ) == (4200.0, "motor")
    assert _recompute_achievable_accel(
        9000.0, 12000.0, 3800.0, rigid_motors=False, rigid_belts=False, is_stalled=False
    ) == (3800.0, "belt")
    # Rigid motors / belts ignore those caps
    assert _recompute_achievable_accel(
        9000.0, 4200.0, 3800.0, rigid_motors=True, rigid_belts=True, is_stalled=False
    ) == (9000.0, "shaper")
    # Stalled drive always produces zero achievable motion
    assert _recompute_achievable_accel(
        9000.0, 4200.0, 3800.0, rigid_motors=False, rigid_belts=False, is_stalled=True
    ) == (0.0, "motor")


def test_model_discrepancy_calibration_from_shaper_benchmarks() -> None:
    """Discrepancy is calibrated from held-out shaper residuals with reported coverage & sample size."""
    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    mod = base.model_copy(deep=True)
    mod.gantry.drive_mode = "awd"
    mod.gantry.belt.type = "gt2_9mm"

    d_same = estimate_model_discrepancy(base, base.model_copy(deep=True))
    assert d_same["paired_sigma_log_freq"] == 0.0
    assert d_same["discrepancy_correlation"] == 1.0
    assert d_same["benchmark_machines_n"] >= 40
    assert d_same["controlled_sweeps_n"] >= 20
    assert 0.5 <= d_same["heldout_sweep_nominal_90_coverage"] <= 1.0
    assert d_same["heldout_sweep_coverage_se"] > 0.0

    d_mod = estimate_model_discrepancy(base, mod)
    assert 0.0 < d_mod["paired_sigma_log_freq"] < d_mod["naive_independent_sigma_log_freq"]
    assert 0.5 < d_mod["discrepancy_correlation"] < 1.0

    # Cross-architecture comparison cannot cancel shared same-architecture model-form bias
    delta = PrinterSpec.from_yaml("examples/delta_racer.yaml")
    d_cross = estimate_model_discrepancy(base, delta)
    assert d_cross["discrepancy_correlation"] == 0.0
    assert d_cross["paired_sigma_log_freq"] == pytest.approx(
        d_cross["naive_independent_sigma_log_freq"], rel=1e-4
    )
    assert d_cross["candidate_abs_sigma_log_freq"] > d_cross["baseline_abs_sigma_log_freq"]


def test_identical_builds_give_zero_delta_and_zero_parametric_spread() -> None:
    """Paired identical builds must give exact zero delta and zero parametric spread."""
    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    res = compare_designs_with_uncertainty(
        base, base.model_copy(deep=True), n_samples=12, seed=42
    )

    assert res["is_identical"] is True
    assert res["verdict"] == "indistinguishable"
    assert res["n"] == 12
    assert res["independent_factor_ids"] == []
    assert "chamber_temp" in res["shared_factor_ids"]
    assert "motor_torque" in res["shared_factor_ids"]
    assert "belt_pretension" in res["shared_factor_ids"]

    for key in ("achievable_max_accel_mm_s2", "min_axis_hz", "shaper_x_hz", "shaper_y_hz"):
        m = res["metrics"][key]
        assert m["n"] == 12
        assert m["nominal_delta"] == 0.0
        assert m["lower"] == 0.0
        assert m["median"] == 0.0
        assert m["upper"] == 0.0
        assert m["interval_width"] == 0.0
        assert m["parametric"]["lower"] == 0.0
        assert m["parametric"]["median"] == 0.0
        assert m["parametric"]["upper"] == 0.0
        assert m["parametric"]["interval_width"] == 0.0
        assert m["parametric"]["std"] == 0.0
        assert m["prob_candidate_beats_baseline"] == 0.0
        assert m["prob_tie"] == 1.0
        assert m["verdict"] == "indistinguishable"
        assert m["interval_width"] < m["naive_independent_interval_width"]


def test_tiny_tweak_gives_indistinguishable_near_tie_verdict() -> None:
    """A negligible hardware tweak (-3 g toolhead mass) must be classified as indistinguishable."""
    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    tiny = base.model_copy(deep=True)
    tiny.toolhead.total_mass_g = max(50.0, base.toolhead.total_mass_g - 3.0)

    res = compare_designs_with_uncertainty(base, tiny, n_samples=12, seed=42)

    assert res["is_identical"] is False
    assert res["n"] == 12
    assert res["verdict"] == "indistinguishable"
    assert "chamber_temp" in res["shared_factor_ids"]
    assert "belt" in res["shared_factor_ids"]
    assert "rail_quality" in res["shared_factor_ids"]

    for key in ("achievable_max_accel_mm_s2", "min_axis_hz"):
        m = res["metrics"][key]
        assert m["verdict"] == "indistinguishable"
        assert m["lower"] <= 0.0 <= m["upper"]
        assert m["interval_width"] > 0.0
        assert 0.0 <= m["prob_candidate_beats_baseline"] <= 1.0
        # Model discrepancy is disclosed separately from parametric uncertainty
        assert m["model_discrepancy"]["applied"] is True
        assert m["model_discrepancy"]["discrepancy_only_half_width_90"] > 0.0
        assert m["total"]["interval_width"] > m["parametric"]["interval_width"]


def test_major_stiffness_upgrade_supported_gain_and_narrower_than_naive() -> None:
    """6mm 2WD -> 9mm AWD gives supported_gain with narrower paired width than naive subtraction."""
    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    cand = base.model_copy(deep=True)
    cand.gantry.drive_mode = "awd"
    cand.gantry.belt.type = "gt2_9mm"
    cand.gantry.belt.pretension_n = 45.0

    res = compare_designs_with_uncertainty(base, cand, n_samples=16, seed=42)

    assert res["verdict"] == "supported_gain"
    assert res["n"] == 16
    # Shared unchanged subsystems vs independent changed drive hardware
    assert {"chamber_temp", "corner_joint", "rail_quality", "toolhead_preset"} <= set(
        res["shared_factor_ids"]
    )
    assert {"belt", "belt_routing", "belt_pretension", "gantry_bracket", "motor_torque"} <= set(
        res["independent_factor_ids"]
    )

    for key in ("achievable_max_accel_mm_s2", "min_axis_hz"):
        m = res["metrics"][key]
        assert m["verdict"] == "supported_gain"
        assert m["lower"] > 0.0
        assert m["lower"] <= m["median"] <= m["upper"]
        assert m["interval_width"] == pytest.approx(m["upper"] - m["lower"], abs=1e-6)
        assert m["prob_candidate_beats_baseline"] >= 0.95
        # Paired width must be strictly narrower than naive independent-variance subtraction
        assert m["interval_width"] < m["naive_independent_interval_width"]
        assert m["parametric"]["interval_width"] < m["parametric"]["naive_independent_interval_width"]
        assert m["width_reduction_vs_naive_pct"] > 10.0

    # Disabling model discrepancy returns pure parametric intervals
    res_param = compare_designs_with_uncertainty(
        base, cand, n_samples=16, seed=42, include_model_discrepancy=False
    )
    assert res_param["metrics"]["min_axis_hz"]["model_discrepancy"]["applied"] is False
    assert (
        res_param["metrics"]["min_axis_hz"]["interval_width"]
        == res_param["metrics"]["min_axis_hz"]["parametric"]["interval_width"]
    )
    assert (
        res_param["metrics"]["min_axis_hz"]["interval_width"]
        < res["metrics"]["min_axis_hz"]["interval_width"]
    )

    # Reversing the comparison gives supported_regression
    res_rev = compare_designs_with_uncertainty(cand, base, n_samples=12, seed=42)
    assert res_rev["verdict"] == "supported_regression"
    assert res_rev["metrics"]["achievable_max_accel_mm_s2"]["upper"] < 0.0
    assert res_rev["metrics"]["achievable_max_accel_mm_s2"]["prob_baseline_beats_candidate"] >= 0.95


def test_active_constraint_recomputation_across_paired_samples() -> None:
    """Verify shaper vs motor active-constraint switching is recomputed on every paired sample."""
    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    # Weak stepper places motor acceleration right beside the upgraded shaper ceiling
    base_boundary = base.model_copy(deep=True)
    base_boundary.kinematics.xy_stepper.holding_torque_nm = 0.14
    base_boundary.kinematics.xy_stepper.run_current_a = 1.2

    cand_boundary = base_boundary.model_copy(deep=True)
    cand_boundary.gantry.belt.type = "gt2_9mm"
    cand_boundary.gantry.belt.pretension_n = 45.0
    cand_boundary.gantry.bracket_material = "aluminum_6061_t6"

    res_sw = compare_designs_with_uncertainty(
        base_boundary, cand_boundary, n_samples=16, seed=42
    )
    ac = res_sw["active_constraints"]
    assert len(ac["per_sample"]) == 16
    assert sum(ac["baseline_shares"].values()) == pytest.approx(1.0, abs=1e-3)
    assert sum(ac["candidate_shares"].values()) == pytest.approx(1.0, abs=1e-3)
    assert ac["candidate_switches_across_samples"] is True
    assert ac["candidate_shares"]["shaper"] > 0.0
    assert ac["candidate_shares"]["motor"] > 0.0
    assert ac["candidate_parametric_shares"]["motor"] > 0.0
    assert ac["constraint_switch_probability"] > 0.0

    # Deeply motor-limited machine: stiffening gantry & frame raises shaper frequency and
    # shaper-only accel (supported_gain), yet achievable acceleration does NOT gain (it slightly
    # regresses due to heavier 9mm belt/CNC gantry mass under the unchanged low-current motor).
    base_mot = base.model_copy(deep=True)
    base_mot.kinematics.xy_stepper.holding_torque_nm = 0.55
    base_mot.kinematics.xy_stepper.run_current_a = 0.16
    cand_mot = base_mot.model_copy(deep=True)
    cand_mot.gantry.belt.type = "gt2_9mm"
    cand_mot.gantry.belt.pretension_n = 45.0
    cand_mot.gantry.belt_routing = "monolith_short"
    cand_mot.gantry.bracket_material = "aluminum_6061_t6"
    cand_mot.frame.bracing = "gussets_and_flat_bars"

    res_mot = compare_designs_with_uncertainty(base_mot, cand_mot, n_samples=12, seed=42)
    assert res_mot["active_constraints"]["baseline_shares"]["motor"] > 0.9
    assert res_mot["active_constraints"]["candidate_shares"]["motor"] > 0.9
    assert res_mot["metrics"]["min_axis_hz"]["verdict"] == "supported_gain"
    assert res_mot["metrics"]["shaper_max_accel_mm_s2"]["verdict"] == "supported_gain"
    assert res_mot["metrics"]["achievable_max_accel_mm_s2"]["verdict"] != "supported_gain"
    assert res_mot["metrics"]["achievable_max_accel_mm_s2"]["prob_candidate_beats_baseline"] < 0.1
    assert res_mot["verdict"] != "supported_gain"


def test_ab_uncertainty_deterministic_and_validates_primary_metric() -> None:
    """Identical seed reproduces identical intervals, and unknown primary_metric raises ValueError."""
    base = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    cand = base.model_copy(deep=True)
    cand.gantry.belt.type = "gt2_9mm"

    r1 = compare_designs_with_uncertainty(base, cand, n_samples=8, seed=99)
    r2 = compare_designs_with_uncertainty(base, cand, n_samples=8, seed=99)
    assert r1["metrics"] == r2["metrics"]
    assert r1["active_constraints"] == r2["active_constraints"]

    with pytest.raises(ValueError, match="Unsupported primary_metric"):
        compare_designs_with_uncertainty(base, cand, primary_metric="not_a_metric")

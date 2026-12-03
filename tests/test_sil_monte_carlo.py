"""Unit tests for PrintSim SIL Monte Carlo tolerance & sensitivity envelope engine.

Works both with a live Kalico checkout and with the pure-NumPy fallback kernel
when Kalico is absent, so CI runs the full envelope & sensitivity checks everywhere.
"""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

from printsim.sil.monte_carlo import (
    MonteCarloResult,
    ToleranceSpec,
    run_monte_carlo_envelope,
    spearman_rank_correlation,
)
from printsim.sil.plant import PlantParams

_KALICO_REPO = pathlib.Path("/Users/jumpybeetroot/Projects/kalico")


def _maybe_load_kalico_bundle():
    try:
        if not (_KALICO_REPO / "klippy" / "extras").is_dir():
            return None
        from printsim.sil.kalico_bridge import load_kalico_bundle

        return load_kalico_bundle(_KALICO_REPO)
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Pure-NumPy Spearman Rank Correlation Tests
# ---------------------------------------------------------------------------


def test_spearman_rank_correlation_analytical():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert spearman_rank_correlation(x, x * 2.0 + 3.0) == pytest.approx(1.0, abs=1e-12)
    assert spearman_rank_correlation(x, -x**3) == pytest.approx(-1.0, abs=1e-12)
    # Zero-variance constant vector returns 0.0 cleanly (never NaN)
    assert spearman_rank_correlation(np.ones(10), np.arange(10, dtype=float)) == 0.0
    assert spearman_rank_correlation(np.arange(10, dtype=float), np.ones(10)) == 0.0
    # Ties handled properly and bounded in [-1, 1]
    xt = np.array([1.0, 1.0, 2.0, 3.0, 3.0])
    yt = np.array([10.0, 12.0, 20.0, 30.0, 31.0])
    rho = spearman_rank_correlation(xt, yt)
    assert math.isfinite(rho) and 0.9 < rho <= 1.0


# ---------------------------------------------------------------------------
# Monte Carlo Envelope Core Invariants (Always Runs in CI via Fallback)
# ---------------------------------------------------------------------------


def test_monte_carlo_deterministic_reproducibility():
    params = PlantParams(name="Dual-Ouroboros-Test")
    r1 = run_monte_carlo_envelope(params, bundle=None, n_trials=20, seed=123)
    r2 = run_monte_carlo_envelope(params, bundle=None, n_trials=20, seed=123)
    r3 = run_monte_carlo_envelope(params, bundle=None, n_trials=20, seed=999)

    assert isinstance(r1, MonteCarloResult)
    assert r1.used_kalico is False
    assert r1.p50_ring_um == r2.p50_ring_um
    assert r1.p95_ring_um == r2.p95_ring_um
    assert r1.p99_ring_um == r2.p99_ring_um
    assert r1.max_ring_um == r2.max_ring_um
    assert r1.pass_rate_pct == r2.pass_rate_pct
    assert [d.spearman_rho for d in r1.sensitivity_drivers] == [
        d.spearman_rho for d in r2.sensitivity_drivers
    ]
    # Different seed produces distinct trial draws
    assert r1.p50_ring_um != r3.p50_ring_um or r1.max_ring_um != r3.max_ring_um


def test_monte_carlo_percentile_ordering_and_serialization():
    params = PlantParams(name="Dual-Ouroboros-Test")
    res = run_monte_carlo_envelope(params, bundle=None, n_trials=30, seed=42)

    assert res.n_trials == 30
    assert len(res.trials) == 30
    assert 0.0 <= res.p50_ring_um <= res.p95_ring_um <= res.p99_ring_um <= res.max_ring_um
    assert 0.0 < res.p95_peak_iq_a <= res.p99_peak_iq_a <= params.i_peak_max_a + 1e-6
    assert 0.0 < res.p99_peak_vq_v < params.v_bus_usable_v
    assert 0.0 <= res.pass_rate_pct <= 100.0

    # Serialization round-trip
    raw = json.loads(res.to_json(include_trials=False))
    assert raw["printer_name"] == "Dual-Ouroboros-Test"
    assert raw["n_trials"] == 30
    assert "trials" not in raw
    assert len(raw["sensitivity_drivers"]) == 7

    raw_with_trials = res.to_dict(include_trials=True)
    assert len(raw_with_trials["trials"]) == 30

    with pytest.raises(ValueError, match="n_trials"):
        run_monte_carlo_envelope(params, bundle=None, n_trials=0)


def test_monte_carlo_zero_tolerance_collapses_spread_and_raises_pass_rate():
    params = PlantParams(name="Dual-Ouroboros-Test")
    wide = run_monte_carlo_envelope(
        params,
        bundle=None,
        n_trials=25,
        seed=42,
        tolerances=ToleranceSpec(
            df_frac_std=0.05,
            df_frac_clamp=0.10,
            kt_scale_range=(0.82, 1.18),
            rail_friction_range_n=(0.8, 3.6),
        ),
    )
    tight = run_monte_carlo_envelope(
        params,
        bundle=None,
        n_trials=25,
        seed=42,
        tolerances=ToleranceSpec.zero(params),
    )

    wide_spread = wide.p99_ring_um - wide.p50_ring_um
    tight_spread = tight.p99_ring_um - tight.p50_ring_um
    assert tight_spread < 1.5, f"Expected near-zero spread for zero tolerance, got {tight_spread:.3f} um"
    assert tight_spread < wide_spread * 0.2
    assert tight.pass_rate_pct >= wide.pass_rate_pct
    assert tight.pass_rate_pct == pytest.approx(100.0)


def test_monte_carlo_sensitivity_ranking_identifies_key_drivers():
    params = PlantParams(name="Dual-Ouroboros-Test")

    # 1. Full manufacturing tolerance sweep: all correlations finite in [-1, 1] and sorted
    full_res = run_monte_carlo_envelope(params, bundle=None, n_trials=40, seed=42)
    abs_rhos = [d.abs_rho for d in full_res.sensitivity_drivers]
    assert abs_rhos == sorted(abs_rhos, reverse=True)
    for d in full_res.sensitivity_drivers:
        assert math.isfinite(d.spearman_rho) and -1.0 <= d.spearman_rho <= 1.0
        assert math.isfinite(d.signed_rho) and -1.0 <= d.signed_rho <= 1.0
        assert math.isfinite(d.deviation_rho) and -1.0 <= d.deviation_rho <= 1.0
    top3_full = {d.parameter for d in full_res.sensitivity_drivers[:3]}
    assert top3_full & {"df_frac", "rail_friction_n"}, (
        f"Expected df_frac or rail_friction_n in top 3 drivers, got {full_res.sensitivity_drivers[:3]}"
    )

    # 2. Calibrated-motor sweep (Kt fixed): belt df_frac & rail_friction_n dominate
    mech_tol = ToleranceSpec(
        df_frac_std=0.04,
        df_frac_clamp=0.08,
        rail_friction_range_n=(1.0, 3.4),
        kt_scale_range=(1.0, 1.0),
        r_phase_scale_range=(1.0, 1.0),
        cogging_50x_range_ma=(0.0, 60.0),
        w_rear_range=(0.40, 0.60),
        adc_noise_range_ma=(10.0, 20.0),
    )
    mech_res = run_monte_carlo_envelope(
        params, bundle=None, n_trials=40, seed=42, tolerances=mech_tol
    )
    top2_mech = {d.parameter for d in mech_res.sensitivity_drivers[:2]}
    assert top2_mech & {"df_frac", "rail_friction_n"}, (
        f"Expected df_frac / rail_friction_n in top 2 mechanical drivers, got {mech_res.sensitivity_drivers[:3]}"
    )


# ---------------------------------------------------------------------------
# Live Kalico 60-Trial Dual-Ouroboros Envelope Test (Runs When Kalico Present)
# ---------------------------------------------------------------------------


def test_monte_carlo_dual_ouroboros_with_kalico():
    bundle = _maybe_load_kalico_bundle()
    if bundle is None:
        pytest.skip("Local Kalico checkout not present; fallback suite covers CI")

    params = PlantParams(name="Dual-Ouroboros")
    res = run_monte_carlo_envelope(params, bundle=bundle, n_trials=60, seed=42)

    assert res.used_kalico is True
    assert res.n_trials == 60
    assert 0.0 < res.p50_ring_um <= res.p95_ring_um <= res.p99_ring_um <= res.max_ring_um
    assert res.p99_peak_iq_a < params.i_peak_max_a
    assert res.p99_peak_vq_v < params.v_bus_usable_v
    assert 50.0 <= res.pass_rate_pct <= 100.0

    # Zero tolerance with real Kalico FF collapses spread and hits 100% pass rate
    tight = run_monte_carlo_envelope(
        params, bundle=bundle, n_trials=10, seed=42, tolerances=ToleranceSpec.zero(params)
    )
    assert (tight.p99_ring_um - tight.p50_ring_um) < 1.5
    assert tight.pass_rate_pct == pytest.approx(100.0)

    top4 = {d.parameter for d in res.sensitivity_drivers[:4]}
    assert "rail_friction_n" in top4 and "df_frac" in top4

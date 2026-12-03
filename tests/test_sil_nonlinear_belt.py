"""Unit tests for the nonlinear unilateral AWD belt & thermal-tension simulator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from printsim.sil.nonlinear_belt import (
    ALUMINUM_FRAME_CTE_1_K,
    BELT_CORD_CTE_1_K,
    CF_X_BEAM_CTE_1_K,
    NonlinearBeltConfig,
    awd_span_weights,
    compute_thermal_tension_state,
    simulate_nonlinear_belt,
    sweep_slack_envelope,
)
from printsim.sil.plant import PlantParams


def _dual_ouroboros_params() -> PlantParams:
    return PlantParams(
        name="Dual Ouroboros Reference (Trident 300 AWD)",
        f_x_hz=172.47,
        zeta_x=0.1042,
        m_x_kg=0.2036,
        f_y_hz=111.21,
        zeta_y=0.0650,
        m_y_kg=0.7167,
    )


def test_unilateral_tension_never_negative() -> None:
    """Strict unilateral belt constraint T >= 0 holds even under extreme slack-inducing accel."""
    params = _dual_ouroboros_params()
    cfg = NonlinearBeltConfig(
        pretension_n=15.0,
        e_runout_mm=0.05,
        tooth_ripple_frac=0.03,
        enforce_motor_limits=False,
    )
    res = simulate_nonlinear_belt(
        params,
        cfg,
        accel_mm_s2=400_000.0,
        y_pos_mm=15.0,
        awd_drive_mode="equal_50_50",
    )

    assert np.all(res.T_r_tight_n >= 0.0)
    assert np.all(res.T_r_slack_n >= 0.0)
    assert np.all(res.T_f_tight_n >= 0.0)
    assert np.all(res.T_f_slack_n >= 0.0)
    assert np.all(res.T_ret_n >= 0.0)
    assert np.all(res.T_r_tight_n >= res.T_r_slack_n)
    assert np.all(res.T_f_tight_n >= res.T_f_slack_n)
    assert res.min_tension_n == pytest.approx(0.0, abs=1e-9)
    assert res.went_slack is True
    assert res.tooth_jumped is True


def test_higher_pretension_monotonically_raises_slack_onset_accel() -> None:
    """Higher static pretension (65 N vs 35 N) monotonically raises slack-onset & tooth-jump accel."""
    params = _dual_ouroboros_params()
    env_35 = sweep_slack_envelope(
        params,
        temps_c=(25.0,),
        config=NonlinearBeltConfig(pretension_n=35.0),
        y_positions_mm=(150.0, 15.0),
        awd_modes=("equal_50_50", "span_weighted"),
    )
    env_65 = sweep_slack_envelope(
        params,
        temps_c=(25.0,),
        config=NonlinearBeltConfig(pretension_n=65.0),
        y_positions_mm=(150.0, 15.0),
        awd_modes=("equal_50_50", "span_weighted"),
    )

    for y_mm in (150.0, 15.0):
        for mode in ("equal_50_50", "span_weighted"):
            p35 = env_35.get(25.0, y_mm, mode)
            p65 = env_65.get(25.0, y_mm, mode)
            assert p65.slack_onset_accel_mm_s2 > p35.slack_onset_accel_mm_s2 * 1.4
            assert p65.tooth_jump_accel_mm_s2 > p35.tooth_jump_accel_mm_s2 * 1.4
            assert p65.min_tension_at_ref_n > p35.min_tension_at_ref_n


def test_span_weighted_awd_raises_edge_min_tension_vs_equal_drive() -> None:
    """At bed edge (Y=15 mm), span-weighted AWD raises min_tension_n & slack ceiling vs 50/50 drive."""
    params = _dual_ouroboros_params()
    cfg = NonlinearBeltConfig(pretension_n=65.0)

    w_r_center, w_f_center, _ = awd_span_weights(params, 150.0, cfg.effective_fixed_span_mm)
    w_r_edge, w_f_edge, k_ratio_edge = awd_span_weights(params, 15.0, cfg.effective_fixed_span_mm)
    assert w_r_center == pytest.approx(0.5, abs=1e-9)
    assert w_f_center == pytest.approx(0.5, abs=1e-9)
    assert w_f_edge > 0.70
    assert w_r_edge < 0.30
    assert k_ratio_edge > 1.15

    res_eq = simulate_nonlinear_belt(
        params,
        cfg,
        accel_mm_s2=140_000.0,
        y_pos_mm=15.0,
        awd_drive_mode="equal_50_50",
    )
    res_sw = simulate_nonlinear_belt(
        params,
        cfg,
        accel_mm_s2=140_000.0,
        y_pos_mm=15.0,
        awd_drive_mode="span_weighted",
    )

    assert res_sw.min_tension_n > res_eq.min_tension_n + 5.0
    assert res_sw.min_tension_n > 20.0
    assert res_sw.went_slack is False

    env = sweep_slack_envelope(
        params,
        temps_c=(25.0,),
        config=cfg,
        y_positions_mm=(15.0,),
        awd_modes=("equal_50_50", "span_weighted"),
    )
    p_eq = env.get(25.0, 15.0, "equal_50_50")
    p_sw = env.get(25.0, 15.0, "span_weighted")
    assert p_sw.slack_onset_accel_mm_s2 > p_eq.slack_onset_accel_mm_s2
    assert p_sw.tooth_jump_accel_mm_s2 > p_eq.tooth_jump_accel_mm_s2


def test_differential_thermal_expansion_analytical_check() -> None:
    """25 C -> 60 C aluminum frame + fiberglass belt matches exact analytical dT = EA * d_alpha * dT_c."""
    params = _dual_ouroboros_params()
    ea = 22_000.0
    t0_cold = 65.0
    cfg_fg = NonlinearBeltConfig(
        pretension_n=t0_cold,
        pretension_set_temp_c=25.0,
        belt_core="fiberglass",
        belt_ea_static_n=ea,
        alpha_frame_1_k=ALUMINUM_FRAME_CTE_1_K,
        x_beam_path_fraction=0.0,
    )

    st_25 = compute_thermal_tension_state(params, cfg_fg, chamber_temp_c=25.0)
    st_60 = compute_thermal_tension_state(params, cfg_fg, chamber_temp_c=60.0)

    expected_dt = ea * (ALUMINUM_FRAME_CTE_1_K - BELT_CORD_CTE_1_K["fiberglass"]) * (60.0 - 25.0)
    assert st_25.thermal_tension_delta_n == pytest.approx(0.0, abs=1e-9)
    assert st_25.static_pretension_n == pytest.approx(t0_cold, abs=1e-9)
    assert st_60.thermal_tension_delta_n == pytest.approx(expected_dt, rel=1e-9)
    assert st_60.static_pretension_n == pytest.approx(t0_cold + expected_dt, rel=1e-9)
    assert st_60.static_pretension_n > st_25.static_pretension_n
    assert st_60.effective_freq_center_hz > st_25.effective_freq_center_hz

    # Steel core (11.5e-6 /K) has smaller CTE mismatch against aluminum than fiberglass (5.0e-6 /K)
    cfg_steel = NonlinearBeltConfig(
        pretension_n=t0_cold,
        pretension_set_temp_c=25.0,
        belt_core="steel",
        belt_ea_static_n=ea,
        x_beam_path_fraction=0.0,
    )
    st_steel_60 = compute_thermal_tension_state(params, cfg_steel, chamber_temp_c=60.0)
    expected_dt_steel = ea * (ALUMINUM_FRAME_CTE_1_K - BELT_CORD_CTE_1_K["steel"]) * 35.0
    assert st_steel_60.thermal_tension_delta_n == pytest.approx(expected_dt_steel, rel=1e-9)
    assert 0.0 < st_steel_60.thermal_tension_delta_n < st_60.thermal_tension_delta_n

    # Adding CF X-beam path fraction reduces effective structural CTE linearly
    cfg_cf_blend = NonlinearBeltConfig(
        pretension_n=t0_cold,
        pretension_set_temp_c=25.0,
        belt_core="fiberglass",
        belt_ea_static_n=ea,
        x_beam_path_fraction=0.35,
    )
    st_cf_60 = compute_thermal_tension_state(params, cfg_cf_blend, chamber_temp_c=60.0)
    alpha_blend = 0.65 * ALUMINUM_FRAME_CTE_1_K + 0.35 * CF_X_BEAM_CTE_1_K
    expected_dt_cf = ea * (alpha_blend - BELT_CORD_CTE_1_K["fiberglass"]) * 35.0
    assert st_cf_60.thermal_tension_delta_n == pytest.approx(expected_dt_cf, rel=1e-9)
    assert 0.0 < st_cf_60.thermal_tension_delta_n < st_60.thermal_tension_delta_n


def test_pulley_eccentricity_and_tooth_ripple_reduce_min_tension() -> None:
    """2 mm tooth-mesh ripple and 1x/rev pulley eccentricity modulate belt tension & lower T_min."""
    params = _dual_ouroboros_params()
    cfg_clean = NonlinearBeltConfig(pretension_n=65.0, tooth_ripple_frac=0.0, e_runout_mm=0.0)
    cfg_noisy = NonlinearBeltConfig(pretension_n=65.0, tooth_ripple_frac=0.02, e_runout_mm=0.04)

    res_clean = simulate_nonlinear_belt(params, cfg_clean, accel_mm_s2=100_000.0, y_pos_mm=150.0)
    res_noisy = simulate_nonlinear_belt(params, cfg_noisy, accel_mm_s2=100_000.0, y_pos_mm=150.0)

    assert res_noisy.min_tension_n < res_clean.min_tension_n
    assert res_noisy.max_tension_n > res_clean.max_tension_n


def test_sweep_slack_envelope_structure_and_thermal_monotonicity() -> None:
    """Full 25/45/60 C x center/edge x 50-50/span-weighted envelope is complete & monotonic."""
    params = _dual_ouroboros_params()
    report = sweep_slack_envelope(params, temps_c=(25.0, 45.0, 60.0))

    assert len(report.points) == 12
    assert "Temp(C)" in report.summary_table()
    assert len(report.to_dict()["points"]) == 12

    for pt in report.points:
        assert pt.tooth_jump_accel_mm_s2 <= pt.slack_onset_accel_mm_s2 + 1e-6
        assert pt.min_tension_at_ref_n >= 0.0

    # Warmer aluminum frame increases fiberglass belt pretension & slack ceiling from 25 -> 45 -> 60 C
    for y_mm in (150.0, 15.0):
        for mode in ("equal_50_50", "span_weighted"):
            p25 = report.get(25.0, y_mm, mode)
            p45 = report.get(45.0, y_mm, mode)
            p60 = report.get(60.0, y_mm, mode)
            assert p25.static_pretension_n < p45.static_pretension_n < p60.static_pretension_n
            assert p25.slack_onset_accel_mm_s2 < p45.slack_onset_accel_mm_s2 < p60.slack_onset_accel_mm_s2


def test_invalid_awd_drive_mode_raises() -> None:
    params = _dual_ouroboros_params()
    with pytest.raises(ValueError, match="Unsupported awd_drive_mode"):
        simulate_nonlinear_belt(params, awd_drive_mode="invalid_mode")

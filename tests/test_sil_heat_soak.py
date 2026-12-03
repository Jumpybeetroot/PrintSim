"""Unit tests for the time-domain chamber heat-soak simulator (printsim.sil.heat_soak)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from printsim.schema.printer import PrinterSpec
from printsim.schema.profiles import get_profile
from printsim.sil.heat_soak import (
    HeatSoakConfig,
    HeatSoakResult,
    simulate_heat_soak,
    timoshenko_bimetallic_curvature,
)
from printsim.sil.plant import PlantParams


REPO_ROOT = Path(__file__).resolve().parents[1]
DUAL_OUROBOROS_SPEC_PATH = REPO_ROOT / "docs" / "dual_ouroboros_reference_spec.yaml"


def test_zero_delta_t_produces_exact_zero_drift_and_bow() -> None:
    """Zero temperature rise (ΔT = 0) must yield exact 0.0 bow, Z-drift, and belt freq drift."""
    cfg = HeatSoakConfig(t_ambient_c=25.0, t_chamber_c=25.0, duration_min=60.0)
    res = simulate_heat_soak(PlantParams(name="Zero-DT Test"), config=cfg)

    assert isinstance(res, HeatSoakResult)
    assert res.final_bow_z_um == 0.0
    assert res.peak_abs_bow_z_um == 0.0
    assert res.final_alu_beam_bow_z_um == 0.0
    assert res.final_z_drift_um == 0.0
    assert res.final_dz_dt_um_per_min == 0.0
    assert res.final_belt_delta_tension_n == 0.0
    assert res.final_f_y_drift_pct == 0.0
    assert res.final_df_y_dt_hz_per_min == 0.0
    assert res.recommended_soak_min == 0.0
    assert res.converged is True

    assert np.all(res.bow_z_um == 0.0)
    assert np.all(res.z_drift_um == 0.0)
    assert np.all(res.f_y_drift_pct == 0.0)


def test_timoshenko_bimetallic_bow_closed_form_and_monotonic() -> None:
    """Timoshenko curvature matches exact closed-form κ * L^2 / 8 and is monotonic with ΔT."""
    # 1. Verify exact algebraic equivalence with classic Timoshenko (1925) rectangular strip formula
    w = 0.012
    h1, h2 = 0.020, 0.008
    e1, e2 = 87.0e9, 205.0e9
    a1, a2 = w * h1, w * h2
    i1, i2 = w * (h1**3) / 12.0, w * (h2**3) / 12.0
    alpha1, alpha2 = 1.0e-6, 11.5e-6
    dt = 35.0
    h = h1 + h2
    m = h1 / h2
    n = e1 / e2
    kappa_classic = (
        6.0
        * (alpha1 - alpha2)
        * dt
        * ((1.0 + m) ** 2)
        / (h * (3.0 * ((1.0 + m) ** 2) + (1.0 + m * n) * (m * m + 1.0 / (m * n))))
    )
    kappa_fn = timoshenko_bimetallic_curvature(
        alpha_beam_1_k=alpha1,
        e_beam_pa=e1,
        a_beam_m2=a1,
        i_beam_m4=i1,
        alpha_rail_1_k=alpha2,
        e_rail_pa=e2,
        a_rail_m2=a2,
        i_rail_m4=i2,
        centroid_offset_m=0.5 * h,
        dt_beam_k=dt,
        dt_rail_k=dt,
        gamma=1.0,
    )
    assert math.isclose(float(kappa_fn), kappa_classic, rel_tol=1e-12)

    # 2. Verify steady-state simulator matches κ * L^2 / 8 analytically for CF tube + MGN12 rail
    l_x_mm = 360.0
    l_x_m = l_x_mm * 1e-3
    p_cf = get_profile("cf_tube_20x20_carbonara")
    p_rail = get_profile("mgn12_rail")
    c_m = 0.5 * p_cf.height_m + 0.5 * p_rail.height_m

    bows_abs: list[float] = []
    for dt_rise in (10.0, 20.0, 35.0, 50.0):
        cfg = HeatSoakConfig(
            t_ambient_c=25.0,
            t_chamber_c=25.0 + dt_rise,
            duration_min=180.0,  # Long soak to reach exact steady state
            dt_min=0.5,
            x_span_mm=l_x_mm,
        )
        res = simulate_heat_soak(None, config=cfg)
        kappa_exact = float(
            timoshenko_bimetallic_curvature(
                alpha_beam_1_k=cfg.alpha_x_beam_1_k,
                e_beam_pa=cfg.e_x_beam_pa,
                a_beam_m2=p_cf.area_m2,
                i_beam_m4=p_cf.iy_m4,
                alpha_rail_1_k=cfg.alpha_rail_1_k,
                e_rail_pa=cfg.e_rail_pa,
                a_rail_m2=p_rail.area_m2,
                i_rail_m4=p_rail.iy_m4,
                centroid_offset_m=c_m,
                dt_beam_k=dt_rise,
                dt_rail_k=dt_rise,
                gamma=1.0,
            )
        )
        bow_exact_um = kappa_exact * (l_x_m**2) / 8.0 * 1e6
        assert math.isclose(res.final_bow_z_um, bow_exact_um, rel_tol=1e-3)
        # CF expands less than steel rail -> negative signed curvature, Alu expands more -> positive
        assert res.final_bow_z_um < 0.0
        assert res.final_alu_beam_bow_z_um > 0.0
        bows_abs.append(abs(res.final_bow_z_um))

    assert bows_abs == sorted(bows_abs)
    assert all(b2 > b1 for b1, b2 in zip(bows_abs, bows_abs[1:]))


def test_frame_3030_soaks_slower_than_2020_and_both_converge_within_60_min() -> None:
    """Heavier 3030 frame must have longer tau_frame and recommended_soak_min than 2020."""
    cfg_2020 = HeatSoakConfig(
        t_ambient_c=25.0,
        t_chamber_c=60.0,
        duration_min=60.0,
        frame_profile="extrusion_2020",
    )
    cfg_3030 = HeatSoakConfig(
        t_ambient_c=25.0,
        t_chamber_c=60.0,
        duration_min=60.0,
        frame_profile="extrusion_3030",
    )

    res_2020 = simulate_heat_soak(None, config=cfg_2020)
    res_3030 = simulate_heat_soak(None, config=cfg_3030)

    assert res_3030.effective_tau_frame_min > res_2020.effective_tau_frame_min
    assert res_3030.recommended_soak_min > res_2020.recommended_soak_min

    # Both converge cleanly within 60 minutes
    assert res_2020.converged is True
    assert res_3030.converged is True
    assert 10.0 < res_2020.recommended_soak_min < 60.0
    assert 10.0 < res_3030.recommended_soak_min < 60.0
    assert abs(res_2020.final_dz_dt_um_per_min) < cfg_2020.z_drift_rate_limit_um_per_min
    assert abs(res_3030.final_dz_dt_um_per_min) < cfg_3030.z_drift_rate_limit_um_per_min
    assert abs(res_2020.final_df_y_dt_hz_per_min) < cfg_2020.f_y_drift_rate_limit_hz_per_min
    assert abs(res_3030.final_df_y_dt_hz_per_min) < cfg_3030.f_y_drift_rate_limit_hz_per_min


def test_dual_ouroboros_reference_spec_heat_soak() -> None:
    """Dual-Ouroboros Trident 300 reference spec simulates cleanly from 25 °C -> 60 °C."""
    if not DUAL_OUROBOROS_SPEC_PATH.exists():
        pytest.skip("dual_ouroboros_reference_spec.yaml not present")

    spec = PrinterSpec.from_yaml(DUAL_OUROBOROS_SPEC_PATH)
    res = simulate_heat_soak(
        spec,
        config=HeatSoakConfig(t_ambient_c=25.0, t_chamber_c=60.0, duration_min=60.0),
    )

    assert res.converged is True
    # CF beam vs steel rail bows negatively (~250-350 um full composite)
    assert res.final_bow_z_um < -100.0
    # Aluminum 2020 comparison bows positively in the opposite direction
    assert res.final_alu_beam_bow_z_um > 100.0
    # Aluminum frame expands more than steel leadscrews -> positive Z-drift (~100-200 um)
    assert 80.0 < res.final_z_drift_um < 220.0
    # Belt tension rises as aluminum frame expands more than fiberglass cord
    assert 2.0 < res.final_belt_delta_tension_n < 30.0
    assert res.final_f_y_drift_pct > 0.25
    assert 15.0 < res.recommended_soak_min < 55.0

    # Summary dict is cleanly JSON-serializable
    summary = res.summary_dict()
    encoded = json.dumps(summary)
    assert "recommended_soak_min" in encoded
    assert summary["converged"] is True

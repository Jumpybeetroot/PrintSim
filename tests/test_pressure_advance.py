"""Pressure-advance, filament-path compliance, and extrusion transient tests.

Closed-form checks:
- Two-domain Tait melt bulk modulus across all PrintDB-hydrated polymers (PLA, PETG, ABS,
  ASA, PA12-CF, TPU 95A, PC) plus PrintDB ABS worked example.
- Exact analytical formulas for each series compliance term: Mahieux-Reifsnider solid-column
  thermal softening E(T), Hertz-Mindlin drive-gear tooth indentation, Lubinski-Mitchell
  guide-clearance radial bowing, and curved Bowden capstan friction amplification.
- Linear nozzle F = R v behind a spring C is a first-order lag with time constant tau = R C;
  linear advance with K = tau cancels it; ooze volume after a hard stop equals C F A_fil.
- Real-machine Klipper/Kalico pressure-advance benchmark table (Ellis' Print Tuning Guide,
  Klipper docs, Voron reference profiles) across DD PLA/ABS/ASA/PETG/PA12-CF/TPU and
  300-500 mm Bowden PLA/ABS.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from printsim.schema import PrinterSpec
from printsim.thermal.filaments import FILAMENT_CATALOG, get_filament
from printsim.thermal.hotend import simulate_hotend_thermal
from printsim.thermal.pressure_advance import (
    BOWDEN_EXTRUDER_BODY_TEMP_RISE_K,
    BOWDEN_TUBE_OD_M,
    DD_EXTRUDER_BODY_TEMP_RISE_K,
    DUAL_PA_SETTLE_TIME_DEFAULT_S,
    PA_SMOOTH_TIME_DEFAULT_S,
    PIRO_AREA_WINDOW_DEFAULT_S,
    PIRO_EDGE_DIP_WINDOW_DEFAULT_S,
    PIRO_PULSE_ACCEL_DEFAULT_MM_S2,
    PIRO_PULSE_FAST_FLOW_DEFAULT_MM3_S,
    PIRO_PULSE_FAST_TIME_DEFAULT_S,
    PIRO_PULSE_SLOW_FLOW_DEFAULT_MM3_S,
    PIRO_PULSE_SLOW_TIME_DEFAULT_S,
    PTFE_TUBE_MODULUS_PA,
    TAIT_ABS_B3M_PA,
    TAIT_ABS_B4M_PER_K,
    TAIT_ABS_B5_K,
    TAIT_PVT_CATALOG,
    LoadCellPAPulseReport,
    PAControllerComparisonReport,
    bowden_capstan_factors,
    build_extrusion_pressure_model,
    build_push_force_table,
    compare_pa_controllers,
    compute_filament_path_compliance,
    depressurization_time_s,
    drive_gear_bite_compliance_m_per_n,
    filament_modulus_at_temp_pa,
    fit_kalico_nonlinear_pa,
    get_tait_pvt,
    guide_bowing_compliance_m_per_n,
    simulate_extrusion_transient,
    simulate_pa_loadcell_pulse,
    simulate_pressure_advance,
    tait_melt_bulk_modulus_pa,
)

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "corexy_voron_style.yaml"
_BASE = yaml.safe_load(_EXAMPLE.read_text())


def _spec(
    *,
    hotend_overrides: dict | None = None,
    chamber_temp_c: float | None = None,
    **extruder_overrides,
) -> PrinterSpec:
    data = copy.deepcopy(_BASE)
    if extruder_overrides:
        data.setdefault("toolhead", {}).setdefault("extruder", {}).update(extruder_overrides)
    if hotend_overrides:
        data.setdefault("toolhead", {}).setdefault("hotend", {}).update(hotend_overrides)
    if chamber_temp_c is not None:
        data.setdefault("frame", {})["chamber_temp_c"] = chamber_temp_c
    return PrinterSpec.model_validate(data)


def _linear_tables(r_ns_per_m: float, v_max: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    v = np.linspace(0.0, v_max, 6)
    return v, r_ns_per_m * v


# --------------------------------------------------------------------------- Tait melt compressibility


def test_tait_bulk_modulus_matches_printdb_abs_worked_example():
    # PrintDB references/thermal/thermal-properties-vs-temperature-pvt worked example:
    # ABS at 230 C: beta_T = 4.03e-10 1/Pa (2.48 GPa) at 0 Pa and 3.73e-10 1/Pa at 20 MPa.
    assert 1.0 / tait_melt_bulk_modulus_pa(230.0, 0.0) == pytest.approx(4.03e-10, rel=5e-3)
    assert 1.0 / tait_melt_bulk_modulus_pa(230.0, 20e6) == pytest.approx(3.73e-10, rel=5e-3)


@pytest.mark.parametrize("polymer_id", ["pla", "petg", "abs", "asa", "pa12_cf", "tpu_95a", "pc"])
def test_per_polymer_tait_pvt_exists_and_scales_physically(polymer_id: str):
    tait = get_tait_pvt(polymer_id)
    assert tait.source == f"tait_{polymer_id}"
    k_lo = tait_melt_bulk_modulus_pa(260.0, 0.0, tait.b3m_pa, tait.b4m_per_k, tait.b5_k)
    k_mid = tait_melt_bulk_modulus_pa(230.0, 0.0, tait.b3m_pa, tait.b4m_per_k, tait.b5_k)
    k_hi = tait_melt_bulk_modulus_pa(200.0, 0.0, tait.b3m_pa, tait.b4m_per_k, tait.b5_k)
    k_press = tait_melt_bulk_modulus_pa(230.0, 30e6, tait.b3m_pa, tait.b4m_per_k, tait.b5_k)
    assert 4.0e8 < k_mid < 3.5e9
    assert k_lo < k_mid < k_hi
    assert k_press > k_mid


def test_unknown_polymer_falls_back_to_abs_tait_proxy():
    tait = get_tait_pvt("custom_exotic_polymer")
    assert tait.source == "tait_abs_proxy"
    assert tait.b3m_pa == pytest.approx(TAIT_ABS_B3M_PA)
    assert tait.b4m_per_k == pytest.approx(TAIT_ABS_B4M_PER_K)
    assert tait.b5_k == pytest.approx(TAIT_ABS_B5_K)


# --------------------------------------------------------------------------- series compliance closed forms


def test_mahieux_reifsnider_thermal_softening_monotonic_and_polymer_specific():
    pla = get_filament("pla")
    abs_fil = get_filament("abs")
    pa_cf = get_filament("pa12_cf")

    # Normalized to exact catalog Young's modulus at 25 C
    assert filament_modulus_at_temp_pa(pla, 25.0) == pytest.approx(pla.youngs_modulus_pa, rel=1e-12)
    assert filament_modulus_at_temp_pa(abs_fil, 25.0) == pytest.approx(abs_fil.youngs_modulus_pa, rel=1e-12)
    # Monotonic softening with rising chamber/extruder temperature
    e25 = filament_modulus_at_temp_pa(pla, 25.0)
    e40 = filament_modulus_at_temp_pa(pla, 40.0)
    e55 = filament_modulus_at_temp_pa(pla, 55.0)
    e70 = filament_modulus_at_temp_pa(pla, 70.0)
    assert e25 > e40 > e55 > e70 > 0.0
    # At 55 C (near PLA Tg=58 C), PLA softens much more than ABS (Tg=105 C)
    assert (e55 / e25) < (filament_modulus_at_temp_pa(abs_fil, 55.0) / abs_fil.youngs_modulus_pa)
    # Fiber-reinforced PA12-CF retains a higher stiffness floor above Tg than amorphous PLA
    assert (
        filament_modulus_at_temp_pa(pa_cf, 95.0) / pa_cf.youngs_modulus_pa
        > filament_modulus_at_temp_pa(pla, 95.0) / pla.youngs_modulus_pa
    )


def test_bowden_capstan_factors_match_closed_form():
    assert bowden_capstan_factors(0.0, 180.0) == (1.0, 1.0)
    assert bowden_capstan_factors(0.15, 0.0) == (1.0, 1.0)

    mu, deg = 0.14, 180.0
    theta = math.radians(deg)
    gain, phi = bowden_capstan_factors(mu, deg)
    assert gain == pytest.approx(math.exp(mu * theta), rel=1e-12)
    assert phi == pytest.approx((math.exp(mu * theta) - 1.0) / (mu * theta), rel=1e-12)
    assert 1.0 < phi < gain


def test_guide_bowing_compliance_matches_lubinski_closed_form():
    d_fil = 1.75e-3
    e_pa = 3.5e9
    length = 0.400
    i_fil = math.pi * d_fil**4 / 64.0

    # Zero clearance -> zero radial bowing compliance
    assert guide_bowing_compliance_m_per_n(length, d_fil, d_fil, e_pa) == 0.0
    assert guide_bowing_compliance_m_per_n(length, 1.6e-3, d_fil, e_pa) == 0.0

    c_20 = guide_bowing_compliance_m_per_n(length, 2.0e-3, d_fil, e_pa)
    c_19 = guide_bowing_compliance_m_per_n(length, 1.9e-3, d_fil, e_pa)
    assert c_20 == pytest.approx((0.125e-3) ** 2 * length / (4.0 * e_pa * i_fil), rel=1e-12)
    # Quadratic scaling with radial clearance: (0.075 / 0.125)^2 = 0.36
    assert c_19 / c_20 == pytest.approx((0.15 / 0.25) ** 2, rel=1e-12)


def test_drive_gear_bite_compliance_scales_with_gear_count_ratio_and_temperature():
    pla = get_filament("pla")
    d_fil = 1.75e-3
    e_cool = filament_modulus_at_temp_pa(pla, 37.0)
    e_warm = filament_modulus_at_temp_pa(pla, 55.0)

    c_dual = drive_gear_bite_compliance_m_per_n(pla, d_fil, e_cool, gear_ratio=5.0, dual_gear=True)
    c_single = drive_gear_bite_compliance_m_per_n(pla, d_fil, e_cool, gear_ratio=5.0, dual_gear=False)
    c_direct_1to1 = drive_gear_bite_compliance_m_per_n(pla, d_fil, e_cool, gear_ratio=1.0, dual_gear=False)
    c_warm = drive_gear_bite_compliance_m_per_n(pla, d_fil, e_warm, gear_ratio=5.0, dual_gear=True)
    c_cap = drive_gear_bite_compliance_m_per_n(pla, d_fil, e_cool, gear_ratio=5.0, capstan_gain=1.5)

    assert c_single > c_dual > 0.0
    assert c_direct_1to1 > c_single
    assert c_warm > c_dual
    assert c_cap == pytest.approx(1.5 * c_dual, rel=1e-12)


def test_direct_drive_compliance_matches_closed_form():
    spec = _spec(type="direct_drive", filament_path_length_mm=40.0, chamber_temp_c=25.0)
    fil = get_filament("pla")
    he = spec.toolhead.hotend
    ext = spec.toolhead.extruder
    comp = compute_filament_path_compliance(spec, fil, target_temp_c=215.0, cold_side_temp_c=45.0)

    d_fil = ext.filament_diameter_mm * 1e-3
    a_fil = math.pi * (0.5 * d_fil) ** 2
    i_fil = math.pi * d_fil**4 / 64.0
    tait = get_tait_pvt("pla")

    assert comp.bowden_tube_m_per_n == 0.0
    assert comp.bowden_slack_m == 0.0
    assert comp.bowden_capstan_gain == 1.0
    assert comp.bowden_capstan_mean_factor == 1.0
    assert comp.melt_bulk_modulus_source == "tait_pla"
    assert 0.0 < comp.column_thermal_softening_ratio < 1.0

    # Melt volume and split-temperature Tait compliance (melt zone at T_target + hot heatbreak at midpoint)
    hot_fraction = (215.0 - fil.glass_transition_c) / (215.0 - 45.0)
    bore_area = 0.25 * math.pi * (he.heatbreak_id_mm * 1e-3) ** 2
    v_mz = bore_area * he.melt_zone_length_mm * 1e-3
    v_hb_hot = bore_area * hot_fraction * he.heatbreak_length_mm * 1e-3
    assert comp.compressible_volume_m3 == pytest.approx(v_mz + v_hb_hot, rel=1e-12)
    k_mz = tait_melt_bulk_modulus_pa(215.0, 0.0, tait.b3m_pa, tait.b4m_per_k, tait.b5_k)
    k_hb = tait_melt_bulk_modulus_pa(
        0.5 * (fil.glass_transition_c + 215.0), 0.0, tait.b3m_pa, tait.b4m_per_k, tait.b5_k
    )
    assert comp.melt_bulk_modulus_pa == pytest.approx(k_mz, rel=1e-12)
    assert comp.melt_m_per_n == pytest.approx((v_mz / k_mz + v_hb_hot / k_hb) / a_fil**2, rel=1e-12)

    # Gear bite & Lubinski bowing & Euler buckling at thermally softened modulus
    t_gear = max(he.ambient_temp_c, spec.frame.chamber_temp_c) + DD_EXTRUDER_BODY_TEMP_RISE_K
    e_gear = filament_modulus_at_temp_pa(fil, t_gear)
    assert comp.gear_bite_m_per_n == pytest.approx(
        drive_gear_bite_compliance_m_per_n(fil, d_fil, e_gear, ext.gear_ratio), rel=1e-12
    )
    assert comp.guide_bowing_m_per_n == pytest.approx(
        guide_bowing_compliance_m_per_n(0.040, he.heatbreak_id_mm * 1e-3, d_fil, comp.effective_column_modulus_pa),
        rel=1e-12,
    )
    assert comp.column_buckling_load_n == pytest.approx(
        math.pi**2 * comp.effective_column_modulus_pa * i_fil / 0.020**2, rel=1e-12
    )
    assert comp.total_m_per_n == pytest.approx(
        comp.filament_column_m_per_n
        + comp.bowden_tube_m_per_n
        + comp.melt_m_per_n
        + comp.gear_bite_m_per_n
        + comp.guide_bowing_m_per_n,
        rel=1e-12,
    )


def test_bowden_adds_tube_stretch_capstan_friction_bowing_and_bend_slack():
    fil = get_filament("pla")
    spec = _spec(type="bowden", bowden_tube_length_mm=600.0, bowden_tube_id_mm=2.0, chamber_temp_c=25.0)
    bw_zero_mu = compute_filament_path_compliance(
        spec, fil, 215.0, 45.0, bowden_bend_angle_deg=90.0, bowden_friction_mu=0.0
    )
    bw_cap = compute_filament_path_compliance(
        spec, fil, 215.0, 45.0, bowden_bend_angle_deg=180.0, bowden_friction_mu=0.14
    )
    dd = compute_filament_path_compliance(_spec(type="direct_drive", chamber_temp_c=25.0), fil, 215.0, 45.0)

    a_tube = 0.25 * math.pi * (BOWDEN_TUBE_OD_M**2 - 2.0e-3**2)
    # Frictionless limit recovers exact L / (E_ptfe * A_tube)
    assert bw_zero_mu.bowden_capstan_gain == pytest.approx(1.0)
    assert bw_zero_mu.bowden_tube_m_per_n == pytest.approx(0.600 / (PTFE_TUBE_MODULUS_PA * a_tube), rel=1e-12)
    assert bw_zero_mu.bowden_slack_m == pytest.approx(0.5 * math.pi * 0.25e-3, rel=1e-12)

    # Curved capstan friction amplifies tube stretch, column, bowing by Phi and gear bite by exp(mu*theta)
    gain, phi = bowden_capstan_factors(0.14, 180.0)
    assert bw_cap.bowden_capstan_gain == pytest.approx(gain, rel=1e-12)
    assert bw_cap.bowden_capstan_mean_factor == pytest.approx(phi, rel=1e-12)
    assert bw_cap.bowden_tube_m_per_n == pytest.approx(phi * 0.600 / (PTFE_TUBE_MODULUS_PA * a_tube), rel=1e-12)
    assert bw_cap.bowden_slack_m == pytest.approx(math.pi * 0.25e-3, rel=1e-12)
    assert bw_cap.guide_bowing_m_per_n > bw_zero_mu.guide_bowing_m_per_n > dd.guide_bowing_m_per_n
    assert bw_cap.gear_bite_m_per_n > bw_zero_mu.gear_bite_m_per_n
    assert bw_cap.melt_m_per_n == pytest.approx(dd.melt_m_per_n)
    assert bw_cap.total_m_per_n > bw_zero_mu.total_m_per_n > 5.0 * dd.total_m_per_n


# --------------------------------------------------------------------------- linear-nozzle transients


def test_step_response_of_linear_nozzle_is_first_order_lag():
    r, c = 2000.0, 1.0e-5  # N*s/m, m/N -> tau = 20 ms
    tau = r * c
    v_tab, f_tab = _linear_tables(r)
    t = np.arange(0.0, 0.2, 1e-4)
    v0 = 0.005
    res = simulate_extrusion_transient(t, np.full_like(t, v0), c, v_tab, f_tab)
    expected = v0 * (1.0 - np.exp(-t / tau))
    assert np.max(np.abs(res.outflow_speed_m_s - expected)) < 1e-6 * v0
    # Under-extruded volume during the start-up equals the stored compression C*F*A = tau*v0*A
    a_fil = math.pi * (0.5 * 1.75e-3) ** 2
    assert -res.volume_error_m3(a_fil)[-1] == pytest.approx(tau * v0 * a_fil, rel=2e-3)


def test_linear_advance_equal_to_time_constant_cancels_the_lag_on_a_ramp():
    r, c = 2000.0, 1.0e-5
    tau = r * c
    v_tab, f_tab = _linear_tables(r)
    t = np.arange(0.0, 0.1, 1e-4)
    accel = 0.05  # m/s^2 of filament
    v_nom = accel * t

    uncompensated = simulate_extrusion_transient(t, v_nom, c, v_tab, f_tab)
    compensated = simulate_extrusion_transient(t, v_nom, c, v_tab, f_tab, pressure_advance_s=tau)

    # Without advance the outflow trails the ramp by tau * accel once the start-up decays
    assert (v_nom - uncompensated.outflow_speed_m_s)[-1] == pytest.approx(
        tau * accel * (1.0 - math.exp(-t[-1] / tau)), rel=1e-3
    )
    # With K = tau the outflow tracks the commanded ramp
    assert np.max(np.abs(compensated.outflow_speed_m_s - v_nom)) < 2e-3 * v_nom[-1]


def test_ooze_volume_after_hard_stop_equals_stored_compression():
    r, c = 2000.0, 1.0e-5
    v_tab, f_tab = _linear_tables(r)
    v0 = 0.005
    x0 = c * r * v0
    t = np.arange(0.0, 0.4, 1e-4)
    res = simulate_extrusion_transient(t, np.zeros_like(t), c, v_tab, f_tab, initial_compression_m=x0)
    oozed_m = float(np.sum(0.5 * (res.outflow_speed_m_s[1:] + res.outflow_speed_m_s[:-1]) * np.diff(t)))
    assert oozed_m == pytest.approx(x0, rel=1e-3)
    assert res.compression_m[-1] < 1e-6 * x0
    assert np.all(res.compression_m >= 0.0)


def test_depressurization_time_matches_linear_closed_form():
    r, c = 2000.0, 1.0e-5
    v_tab, f_tab = _linear_tables(r)
    t95 = depressurization_time_s(c, v_tab, f_tab, start_speed_m_s=0.005, end_fraction=0.05)
    assert t95 == pytest.approx(r * c * math.log(20.0), rel=1e-3)


def test_transient_rejects_non_uniform_time_grid():
    v_tab, f_tab = _linear_tables(2000.0)
    with pytest.raises(ValueError):
        simulate_extrusion_transient(np.array([0.0, 0.1, 0.3]), np.zeros(3), 1e-5, v_tab, f_tab)


# --------------------------------------------------------------------------- full report & benchmark table


def test_report_is_self_consistent_and_in_documented_klipper_band():
    spec = _spec(type="direct_drive")
    rep = simulate_pressure_advance(spec, filament_id="pla")
    a_fil_mm2 = math.pi * 0.875**2

    assert rep.reference_flow_mm3_s == pytest.approx(12.0)
    assert rep.reference_filament_speed_mm_s == pytest.approx(12.0 / a_fil_mm2, rel=1e-9)
    assert rep.stored_filament_compression_mm == pytest.approx(
        rep.pressure_advance_s * rep.reference_filament_speed_mm_s, rel=1e-9
    )
    assert rep.stored_filament_compression_mm == pytest.approx(
        rep.system_compliance_um_per_n * 1e-3 * rep.push_force_at_reference_n, rel=1e-9
    )
    assert rep.system_compliance_um_per_n == pytest.approx(
        rep.filament_column_compliance_um_per_n
        + rep.bowden_tube_compliance_um_per_n
        + rep.melt_compliance_um_per_n
        + rep.gear_bite_compliance_um_per_n
        + rep.guide_bowing_compliance_um_per_n,
        rel=1e-9,
    )
    assert rep.ooze_volume_mm3 == pytest.approx(rep.stored_filament_compression_mm * a_fil_mm2, rel=1e-9)
    assert rep.system_stiffness_n_per_mm == pytest.approx(1e3 / rep.system_compliance_um_per_n, rel=1e-9)
    assert rep.extruder_push_force_n == pytest.approx(rep.push_force_at_reference_n, rel=1e-9)
    assert rep.melt_bulk_modulus_source == "tait_pla"
    assert rep.straight_column_valid and not rep.warnings

    # Calibrated DD PLA sits cleanly in Ellis' / Voron / Klipper direct-drive PLA band (0.030-0.055 s)
    assert 0.030 <= rep.pressure_advance_s <= 0.055

    bowden = simulate_pressure_advance(_spec(type="bowden"), filament_id="pla")
    assert 0.30 <= bowden.pressure_advance_s <= 0.70
    assert bowden.pressure_advance_s > 8.0 * rep.pressure_advance_s
    assert bowden.bowden_capstan_gain > 1.3
    assert bowden.extruder_push_force_n == pytest.approx(
        bowden.push_force_at_reference_n * bowden.bowden_capstan_gain, rel=1e-9
    )
    assert bowden.min_retraction_mm == pytest.approx(
        bowden.stored_filament_compression_mm + bowden.bowden_slack_mm, rel=1e-9
    )
    assert bowden.pa_extruder_velocity_spike_mm_s > 8.0 * rep.pa_extruder_velocity_spike_mm_s


# Real tuned Klipper / Kalico Pressure Advance benchmark table (PrintDB
# references/dynamics/pressure-advance-compliance-benchmarks):
#   - Ellis' Print Tuning Guide (ellis3dp.com / AndrewEllis93/Print-Tuning-Guide)
#   - Klipper docs/Pressure_Advance.md (12 mm^3/s tuning tower reference)
#   - Voron Design reference profiles (Clockwork 2 / Sherpa / Orbiter direct drive)
_KLIPPER_PA_BENCHMARKS = [
    # (label, filament_id, ext_overrides, hotend_overrides, chamber_c, ref_flow, k_min_s, k_max_s)
    ("DD PLA 0.4 mm (Ellis/Voron)", "pla", {"type": "direct_drive"}, {}, 25.0, None, 0.025, 0.055),
    ("DD ABS 0.4 mm 55 C (Ellis/Voron)", "abs", {"type": "direct_drive"}, {}, 55.0, None, 0.030, 0.060),
    ("DD ASA 0.4 mm 55 C (Voron)", "asa", {"type": "direct_drive"}, {}, 55.0, None, 0.030, 0.060),
    ("DD PETG 0.4 mm (Ellis/Voron)", "petg", {"type": "direct_drive"}, {}, 25.0, None, 0.040, 0.080),
    (
        "DD PA12-CF 0.6 mm 60 C (Voron)",
        "pa12_cf",
        {"type": "direct_drive"},
        {"nozzle_diameter_mm": 0.6},
        60.0,
        10.0,
        0.060,
        0.120,
    ),
    (
        "DD TPU 95A constrained 0.6 mm (Ellis/Voron)",
        "tpu_95a",
        {"type": "direct_drive", "filament_path_length_mm": 35.0},
        {"nozzle_diameter_mm": 0.6, "heatbreak_id_mm": 1.9},
        25.0,
        6.0,
        0.050,
        0.350,  # Exact oedometric confinement (11.56x at nu=0.485); straight_column_valid=False
    ),
    (
        "Bowden 300 mm PLA (Klipper/Ellis)",
        "pla",
        {"type": "bowden", "bowden_tube_length_mm": 300.0, "bowden_tube_id_mm": 2.0},
        {},
        25.0,
        None,
        0.220,
        0.500,
    ),
    (
        "Bowden 400 mm PLA (Klipper/Ellis)",
        "pla",
        {"type": "bowden", "bowden_tube_length_mm": 400.0, "bowden_tube_id_mm": 2.0},
        {},
        25.0,
        None,
        0.280,
        0.600,
    ),
    (
        "Bowden 500 mm PLA (Klipper/Ellis)",
        "pla",
        {"type": "bowden", "bowden_tube_length_mm": 500.0, "bowden_tube_id_mm": 2.0},
        {},
        25.0,
        None,
        0.350,
        0.700,
    ),
    (
        "Bowden 400 mm ABS 50 C (Klipper/Ellis)",
        "abs",
        {"type": "bowden", "bowden_tube_length_mm": 400.0, "bowden_tube_id_mm": 2.0},
        {},
        50.0,
        None,
        0.350,
        0.700,
    ),
    (
        "Bowden 500 mm ABS 50 C (Klipper/Ellis)",
        "abs",
        {"type": "bowden", "bowden_tube_length_mm": 500.0, "bowden_tube_id_mm": 2.0},
        {},
        50.0,
        None,
        0.400,
        0.800,
    ),
]


@pytest.mark.parametrize(
    ("label", "filament_id", "ext_ovr", "he_ovr", "chamber_c", "ref_flow", "k_min", "k_max"),
    _KLIPPER_PA_BENCHMARKS,
    ids=[row[0] for row in _KLIPPER_PA_BENCHMARKS],
)
def test_calibrated_pa_matches_klipper_kalico_benchmarks(
    label: str,
    filament_id: str,
    ext_ovr: dict,
    he_ovr: dict,
    chamber_c: float,
    ref_flow: float | None,
    k_min: float,
    k_max: float,
):
    spec = _spec(hotend_overrides=he_ovr or None, chamber_temp_c=chamber_c, **ext_ovr)
    rep = simulate_pressure_advance(spec, filament_id=filament_id, reference_flow_mm3_s=ref_flow)
    assert rep.melt_bulk_modulus_source == f"tait_{filament_id}"
    assert k_min <= rep.pressure_advance_s <= k_max, (
        f"{label}: predicted K={rep.pressure_advance_s:.4f} s outside documented [{k_min:.3f}, {k_max:.3f}] s"
    )


def test_equivalent_constant_falls_with_flow_while_shear_thinning_dominates():
    rep = simulate_pressure_advance(_spec(), filament_id="pla")
    ks = [pt["pressure_advance_s"] for pt in rep.advance_curve]
    # 5 %..50 % of the flow limit sits in the shear-thinning regime, before the melt plug term
    assert ks[0] > ks[1] > ks[2] > ks[3] > ks[4]
    # The advance itself always grows with flow
    adv = [pt["advance_mm"] for pt in rep.advance_curve]
    assert all(b > a for a, b in zip(adv, adv[1:]))


def test_physical_monotonic_trends():
    base = simulate_pressure_advance(_spec(type="bowden", bowden_tube_length_mm=400.0), "pla")
    longer = simulate_pressure_advance(_spec(type="bowden", bowden_tube_length_mm=800.0), "pla")
    assert longer.pressure_advance_s > base.pressure_advance_s

    # Larger Bowden bend angle increases capstan friction gain, extruder force, slack, and PA
    straight = simulate_pressure_advance(
        _spec(type="bowden", bowden_tube_length_mm=400.0), "pla", bowden_bend_angle_deg=0.0
    )
    curved = simulate_pressure_advance(
        _spec(type="bowden", bowden_tube_length_mm=400.0), "pla", bowden_bend_angle_deg=270.0
    )
    assert curved.bowden_capstan_gain > base.bowden_capstan_gain > straight.bowden_capstan_gain == 1.0
    assert curved.extruder_push_force_n > base.extruder_push_force_n > straight.extruder_push_force_n
    assert curved.pressure_advance_s > base.pressure_advance_s > straight.pressure_advance_s

    # Tighter Bowden ID (Capricorn 1.9 mm vs 2.0 mm) reduces slack, bowing compliance, and PA
    tight = simulate_pressure_advance(
        _spec(type="bowden", bowden_tube_length_mm=400.0, bowden_tube_id_mm=1.9), "pla"
    )
    assert tight.bowden_slack_mm < base.bowden_slack_mm
    assert tight.guide_bowing_compliance_um_per_n < base.guide_bowing_compliance_um_per_n
    assert tight.pressure_advance_s < base.pressure_advance_s

    # Heated chamber softens upstream solid PLA column and raises PA
    pla_cool_ch = simulate_pressure_advance(_spec(chamber_temp_c=25.0), "pla")
    pla_warm_ch = simulate_pressure_advance(_spec(chamber_temp_c=45.0), "pla")
    assert pla_warm_ch.column_thermal_softening_ratio < pla_cool_ch.column_thermal_softening_ratio
    assert pla_warm_ch.filament_column_compliance_um_per_n > pla_cool_ch.filament_column_compliance_um_per_n
    assert pla_warm_ch.pressure_advance_s > pla_cool_ch.pressure_advance_s

    # Higher nozzle temperature lowers viscosity, push force, and PA
    spec = _spec()
    cool = simulate_pressure_advance(spec, "pla", target_temp_c=200.0, reference_flow_mm3_s=6.0)
    hot = simulate_pressure_advance(spec, "pla", target_temp_c=235.0, reference_flow_mm3_s=6.0)
    assert hot.push_force_at_reference_n < cool.push_force_at_reference_n
    assert hot.pressure_advance_s < cool.pressure_advance_s

    # Larger nozzle lowers push force and PA
    wide = simulate_pressure_advance(_spec(hotend_overrides={"nozzle_diameter_mm": 0.6}), "pla", reference_flow_mm3_s=6.0)
    narrow = simulate_pressure_advance(spec, "pla", reference_flow_mm3_s=6.0)
    assert wide.pressure_advance_s < narrow.pressure_advance_s


def test_flexible_filament_is_flagged_outside_straight_column_validity():
    rep = simulate_pressure_advance(_spec(), filament_id="tpu_95a")
    assert rep.push_force_at_reference_n > rep.column_buckling_load_n
    assert not rep.straight_column_valid
    assert rep.warnings and "buckling" in rep.warnings[0]
    # Direct-drive radial bore confinement keeps TPU 95A far below unconstrained Bowden compliance
    bw_tpu = simulate_pressure_advance(_spec(type="bowden", bowden_tube_length_mm=400.0), filament_id="tpu_95a")
    assert bw_tpu.pressure_advance_s > 20.0 * rep.pressure_advance_s


def test_predicted_advance_removes_most_of_the_acceleration_flow_error():
    spec = _spec()
    fil = get_filament("pla")
    thermal = simulate_hotend_thermal(spec, filament_id="pla")
    rep = simulate_pressure_advance(spec, "pla", thermal=thermal)
    v_tab, f_tab = build_push_force_table(
        spec, fil, thermal.target_temp_c, thermal.nozzle_type, thermal.max_volumetric_flow_mm3_s * 1e-9
    )
    c = rep.system_compliance_um_per_n * 1e-6
    v_ref = rep.reference_filament_speed_mm_s * 1e-3
    dt = 2e-4
    t = np.arange(0.0, 0.5, dt)
    # 20 ms ramp from 20 % to 100 % of the reference speed, started at steady state
    v_nom = np.clip(0.2 * v_ref + (0.8 * v_ref / 0.02) * (t - 0.05), 0.2 * v_ref, v_ref)
    x0 = c * float(np.interp(0.2 * v_ref, v_tab, f_tab))

    raw = simulate_extrusion_transient(t, v_nom, c, v_tab, f_tab, initial_compression_m=x0)
    chord_k = (c * float(np.interp(v_ref, v_tab, f_tab)) - x0) / (0.8 * v_ref)
    comp = simulate_extrusion_transient(
        t, v_nom, c, v_tab, f_tab, pressure_advance_s=chord_k, initial_compression_m=x0
    )
    a_fil = math.pi * (0.5 * spec.toolhead.extruder.filament_diameter_mm * 1e-3) ** 2
    raw_deficit = -raw.volume_error_m3(a_fil)[-1]
    comp_deficit = abs(comp.volume_error_m3(a_fil)[-1])
    # Uncompensated deficit is the extra stored compression between the two speeds
    assert raw_deficit == pytest.approx((c * float(np.interp(v_ref, v_tab, f_tab)) - x0) * a_fil, rel=0.02)
    assert comp_deficit < 0.05 * raw_deficit


def test_thermal_report_reuse_matches_standalone_call():
    spec = _spec()
    thermal = simulate_hotend_thermal(spec, filament_id="petg")
    a = simulate_pressure_advance(spec, "petg", thermal=thermal)
    b = simulate_pressure_advance(spec, "petg")
    assert a.to_dict() == b.to_dict()


# --------------------------------------------------------------------------- PrintDB single source of truth


def test_constants_match_printdb_records_when_available():
    from printsim.schema.printdb_bridge import FILAMENT_PRINTDB_MAP, get_printdb, get_record_specs

    if get_printdb() is None:
        pytest.skip("PrintDB not installed")

    ptfe = get_record_specs("materials/ptfe-gasket-sheet", si=True)
    assert ptfe["tensile_modulus_pa"] == pytest.approx(PTFE_TUBE_MODULUS_PA)

    ref = get_record_specs("references/dynamics/pressure-advance-compliance-benchmarks", si=False)
    assert ref is not None
    assert ref["dd_extruder_body_temp_rise_k"] == pytest.approx(DD_EXTRUDER_BODY_TEMP_RISE_K)
    assert ref["bowden_extruder_body_temp_rise_k"] == pytest.approx(BOWDEN_EXTRUDER_BODY_TEMP_RISE_K)

    dual_ref = get_record_specs("references/dynamics/dual-pressure-advance-and-loadcell-pa-calibration", si=False)
    assert dual_ref is not None
    assert dual_ref["dual_pa_settle_time_default_s"] == pytest.approx(DUAL_PA_SETTLE_TIME_DEFAULT_S)
    assert dual_ref["piro_pulse_slow_flow_default_mm3_per_s"] == pytest.approx(PIRO_PULSE_SLOW_FLOW_DEFAULT_MM3_S)
    assert dual_ref["piro_pulse_fast_flow_default_mm3_per_s"] == pytest.approx(PIRO_PULSE_FAST_FLOW_DEFAULT_MM3_S)
    assert dual_ref["piro_pulse_fast_time_default_s"] == pytest.approx(PIRO_PULSE_FAST_TIME_DEFAULT_S)
    assert dual_ref["piro_pulse_slow_time_default_s"] == pytest.approx(PIRO_PULSE_SLOW_TIME_DEFAULT_S)
    assert dual_ref["piro_pulse_test_accel_default_mm_per_s2"] == pytest.approx(PIRO_PULSE_ACCEL_DEFAULT_MM_S2)
    assert dual_ref["piro_area_integration_window_s"] == pytest.approx(PIRO_AREA_WINDOW_DEFAULT_S)
    assert dual_ref["piro_edge_dip_moving_mean_window_s"] == pytest.approx(PIRO_EDGE_DIP_WINDOW_DEFAULT_S)

    nl_ref = get_record_specs("references/dynamics/nonlinear-pressure-advance-kalico", si=False)
    assert nl_ref is not None
    assert nl_ref["pressure_advance_smooth_time_default_s"] == pytest.approx(PA_SMOOTH_TIME_DEFAULT_S)

    tait_map = {**FILAMENT_PRINTDB_MAP, "pc": "materials/generic-pc"}
    for key, rid in tait_map.items():
        si = get_record_specs(rid, si=True)
        assert si is not None and si.get("tait_pvt"), f"{rid} missing tait_pvt in PrintDB"
        tait_db = si["tait_pvt"]
        tait_cat = TAIT_PVT_CATALOG[key]
        assert tait_cat.b3m_pa == pytest.approx(tait_db["b3m_pa"]), key
        assert tait_cat.b4m_per_k == pytest.approx(tait_db["b4m_per_k"]), key
        assert tait_cat.b5_k == pytest.approx(tait_db["b5_k"]), key
        assert tait_cat.b3s_pa == pytest.approx(tait_db["b3s_pa"]), key
        assert tait_cat.b4s_per_k == pytest.approx(tait_db["b4s_per_k"]), key
        if key in FILAMENT_CATALOG:
            assert FILAMENT_CATALOG[key].youngs_modulus_pa == pytest.approx(si["tensile_modulus_pa"]), key


def test_builtin_tait_fallbacks_match_printdb_hydrated_values():
    """Built-in fallbacks (CI, Pyodide without PrintDB) must match PrintDB-hydrated Tait values."""
    from printsim.schema.printdb_bridge import get_printdb

    if get_printdb() is None:
        pytest.skip("PrintDB not installed")

    probe = (
        "import json, sys\n"
        "sys.modules['printdb'] = None\n"
        "from printsim.thermal.pressure_advance import TAIT_PVT_CATALOG\n"
        "print(json.dumps({k: [v.b3m_pa, v.b4m_per_k, v.b5_k, v.b3s_pa, v.b4s_per_k] "
        "for k, v in TAIT_PVT_CATALOG.items()}))\n"
    )
    fallback = json.loads(subprocess.check_output([sys.executable, "-c", probe]))
    for key, params in TAIT_PVT_CATALOG.items():
        expected = [params.b3m_pa, params.b4m_per_k, params.b5_k, params.b3s_pa, params.b4s_per_k]
        assert fallback[key] == pytest.approx(expected, rel=1e-9), key


# --------------------------------------------------------------------------- Dual PA, hysteresis, load-cell pulse & controller comparison


def _ldo_voron_petg_model():
    ldo_path = Path(__file__).resolve().parents[1] / "examples" / "ldo_voron_24_revd_300.yaml"
    spec = PrinterSpec.model_validate(yaml.safe_load(ldo_path.read_text()))
    thermal = simulate_hotend_thermal(spec, target_temp_c=240.0, filament_id="petg")
    model = build_extrusion_pressure_model(spec, thermal, filament_id="petg")
    assert model is not None
    return model


def _trapezoid_zero_to_zero_profile(
    v_cruise: float = 0.005,
    t_ramp: float = 0.04,
    t_cruise: float = 0.35,
    dt: float = 5e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly spaced 0 -> v_cruise -> 0 profile with zero margins at both ends."""
    t_lead = 0.08
    t_tail = 0.15
    t_tot = t_lead + t_ramp + t_cruise + t_ramp + t_tail
    t = np.arange(0.0, t_tot, dt)
    v = np.zeros_like(t)
    t1 = t_lead + t_ramp
    t2 = t1 + t_cruise
    t3 = t2 + t_ramp
    m_up = (t >= t_lead) & (t < t1)
    v[m_up] = v_cruise * (t[m_up] - t_lead) / t_ramp
    v[(t >= t1) & (t < t2)] = v_cruise
    m_dn = (t >= t2) & (t < t3)
    v[m_dn] = v_cruise * (1.0 - (t[m_dn] - t2) / t_ramp)
    return t, v


def test_dual_pa_with_equal_push_and_pull_matches_linear_identically():
    r, c = 2500.0, 2.0e-5
    v_tab, f_tab = _linear_tables(r)
    t, v_nom = _trapezoid_zero_to_zero_profile()

    lin = simulate_extrusion_transient(
        t, v_nom, c, v_tab, f_tab, pressure_advance_s=0.055, smooth_time_s=0.04, pa_model="linear"
    )
    dual_eq = simulate_extrusion_transient(
        t,
        v_nom,
        c,
        v_tab,
        f_tab,
        pressure_advance_s=0.055,
        dual_pa_pull_s=0.055,
        dual_pa_settle_time_s=0.2,
        smooth_time_s=0.04,
        pa_model="dual",
    )
    assert np.allclose(dual_eq.commanded_speed_m_s, lin.commanded_speed_m_s, rtol=0.0, atol=1e-15)
    assert np.allclose(dual_eq.outflow_speed_m_s, lin.outflow_speed_m_s, rtol=0.0, atol=1e-15)
    assert np.allclose(dual_eq.compression_m, lin.compression_m, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize(
    ("pa_model", "extra"),
    [
        ("linear", {"pressure_advance_s": 0.06, "smooth_time_s": 0.04}),
        ("dual", {"pressure_advance_s": 0.065, "dual_pa_pull_s": 0.050, "dual_pa_settle_time_s": 0.2, "smooth_time_s": 0.04}),
        ("dual", {"pressure_advance_s": 0.065, "dual_pa_pull_s": 0.050, "dual_pa_settle_time_s": 0.6, "smooth_time_s": 0.04}),
        ("tanh", {"pressure_advance_s": 0.025, "nonlinear_offset_m": 0.10e-3, "linearization_velocity_m_s": 1e-3, "smooth_time_s": 0.03, "time_offset_s": 0.004}),
        ("recipr", {"pressure_advance_s": 0.025, "nonlinear_offset_m": 0.10e-3, "linearization_velocity_m_s": 1e-3, "smooth_time_s": 0.03, "time_offset_s": 0.004}),
    ],
)
def test_pa_models_conserve_net_commanded_filament_volume(pa_model: str, extra: dict):
    r, c = 2500.0, 2.0e-5
    v_tab, f_tab = _linear_tables(r)
    # Include both a settled long cruise and an unsettled short cruise (t_cruise=0.08 < settle_time)
    t, v_nom = _trapezoid_zero_to_zero_profile(t_cruise=0.08 if extra.get("dual_pa_settle_time_s", 0.0) > 0.3 else 0.35)
    res = simulate_extrusion_transient(t, v_nom, c, v_tab, f_tab, pa_model=pa_model, **extra)
    vol_nom = float(np.trapezoid(v_nom, t))
    vol_cmd = float(np.trapezoid(res.commanded_speed_m_s, t))
    assert vol_cmd == pytest.approx(vol_nom, rel=1e-9, abs=1e-12)


def test_dual_pa_cruise_settle_imposes_analytical_flow_perturbation():
    # PrintDB references/dynamics/dual-pressure-advance-and-loadcell-pa-calibration:
    # During cruise settle, dQ/Q = -(k_push - k_pull) / t_settle.
    r, c = 2500.0, 2.0e-5
    v_tab, f_tab = _linear_tables(r)
    k_push, k_pull, t_settle = 0.0578, 0.0493, 0.20
    expected_rel = -(k_push - k_pull) / t_settle  # -4.25 %
    t, v_nom = _trapezoid_zero_to_zero_profile(v_cruise=0.005, t_ramp=0.02, t_cruise=0.40, dt=5e-4)
    res = simulate_extrusion_transient(
        t,
        v_nom,
        c,
        v_tab,
        f_tab,
        pressure_advance_s=k_push,
        dual_pa_pull_s=k_pull,
        dual_pa_settle_time_s=t_settle,
        smooth_time_s=0.02,
        pa_model="dual",
    )
    # Middle of settle window (cruise starts at t = 0.10 s, settles until 0.30 s)
    m_settle = (t >= 0.15) & (t <= 0.25)
    m_hold = (t >= 0.35) & (t <= 0.45)
    rel_cmd_settle = float(np.mean((res.commanded_speed_m_s[m_settle] - v_nom[m_settle]) / v_nom[m_settle]))
    rel_cmd_hold = float(np.mean((res.commanded_speed_m_s[m_hold] - v_nom[m_hold]) / v_nom[m_hold]))
    assert rel_cmd_settle == pytest.approx(expected_rel, rel=0.05)
    assert abs(rel_cmd_hold) < 1e-4


def test_directional_hysteresis_bounds_nozzle_force_and_preserves_zero_speed_ooze():
    r, c = 2000.0, 1.0e-5
    v_tab, f_tab = _linear_tables(r)
    v0 = 0.005
    x0 = c * r * v0
    t = np.arange(0.0, 0.4, 2e-4)
    # Hard stop (v_in = 0): tanh(0) = 0 -> exact ooze conservation and non-negative force/compression
    res_stop = simulate_extrusion_transient(
        t, np.zeros_like(t), c, v_tab, f_tab, initial_compression_m=x0, hysteresis_friction_n=2.0
    )
    oozed_m = float(np.trapezoid(res_stop.outflow_speed_m_s, t))
    assert oozed_m == pytest.approx(x0, rel=2e-3)
    assert np.all(res_stop.compression_m >= 0.0)
    assert res_stop.nozzle_force_n is not None and np.all(res_stop.nozzle_force_n >= 0.0)

    # Strong deceleration with hysteresis keeps F_nozzle >= 0 and compression >= 0 everywhere
    t2, v_nom = _trapezoid_zero_to_zero_profile(v_cruise=0.005, t_ramp=0.02, t_cruise=0.25, dt=5e-4)
    res_hyst = simulate_extrusion_transient(
        t2, v_nom, c, v_tab, f_tab, pressure_advance_s=0.04, smooth_time_s=0.02, hysteresis_friction_n=2.5
    )
    assert np.all(res_hyst.compression_m >= 0.0)
    assert res_hyst.nozzle_force_n is not None and np.all(res_hyst.nozzle_force_n >= 0.0)


def test_loadcell_pulse_zero_hysteresis_petg_shows_rise_gt_fall_and_positive_force_bias():
    model = _ldo_voron_petg_model()
    rep = simulate_pa_loadcell_pulse(model, hysteresis_friction_n=0.0, sensor_delay_s=0.0)
    assert isinstance(rep, LoadCellPAPulseReport)
    d = rep.to_dict()

    # Sensible positive PA values matching recommended_pressure_advance_s order of magnitude
    k_rec = model.recommended_pressure_advance_s
    for k_val in (
        rep.piro_fall_pa_s,
        rep.piro_rise_pa_s,
        rep.piro_area_pa_s,
        rep.piro_edge_pa_s,
        rep.true_outflow_rise_pa_s,
        rep.true_outflow_fall_pa_s,
    ):
        assert 0.5 * k_rec < k_val < 1.8 * k_rec

    # Zero-hysteresis Cross-WLF + Graetz PETG already exhibits k_rise > k_fall (+1..8%)
    assert rep.piro_rise_pa_s > rep.piro_fall_pa_s
    assert rep.push_pull_asymmetry_pct > 1.0
    # PIRO-EDGE sits below PIRO-AREA (matching PIRO-AIR Run 42 behavior)
    assert rep.piro_edge_pa_s < rep.piro_area_pa_s
    # Force integral from ramp midpoint yields a positive bias vs true nozzle outflow error
    assert rep.force_vs_outflow_bias_pct > 0.0
    assert abs(rep.estimated_time_offset_s) < 0.003
    assert d["piro_fall_pa_s"] == pytest.approx(rep.piro_fall_pa_s, abs=1e-4)
    assert len(d["sweep_points"]) >= 10


def test_loadcell_pulse_push_pull_gap_increases_monotonically_with_hysteresis_and_tracks_delay():
    model = _ldo_voron_petg_model()
    gaps = [
        simulate_pa_loadcell_pulse(model, hysteresis_friction_n=fh).push_pull_asymmetry_pct
        for fh in (0.0, 0.5, 1.0, 2.0)
    ]
    assert gaps[0] < gaps[1] < gaps[2] < gaps[3]
    assert gaps[2] > 10.0  # ~12-15% gap at 1 N guide/heatbreak friction

    # Sensor delay shifts estimated_time_offset_s by ~sensor_delay_s
    rep_0 = simulate_pa_loadcell_pulse(model, sensor_delay_s=0.0)
    rep_5ms = simulate_pa_loadcell_pulse(model, sensor_delay_s=0.005)
    assert (rep_5ms.estimated_time_offset_s - rep_0.estimated_time_offset_s) == pytest.approx(0.005, abs=0.001)


def test_compare_pa_controllers_beats_uncompensated_and_exposes_dual_settle_tradeoff():
    # Shear-thinning PLA benchmark on corexy_voron_style.yaml
    spec_pla = _spec(type="direct_drive")
    th_pla = simulate_hotend_thermal(spec_pla, target_temp_c=215.0, filament_id="pla")
    mod_pla = build_extrusion_pressure_model(spec_pla, th_pla, filament_id="pla")
    assert mod_pla is not None

    fit_r = fit_kalico_nonlinear_pa(mod_pla, pa_model="recipr")
    assert fit_r["linear_advance_s"] >= 0.0
    assert fit_r["nonlinear_offset_m"] >= 0.0
    assert fit_r["linearization_velocity_m_s"] > 0.0

    cmp_pla = compare_pa_controllers(mod_pla, cruise_speed_mm_s=150.0, corner_speed_mm_s=40.0, kalico_model="recipr")
    assert isinstance(cmp_pla, PAControllerComparisonReport)
    ctrls = cmp_pla.controllers
    assert set(ctrls.keys()) == {"none", "linear", "dual", "kalico_recipr"}

    # All PA controllers dramatically reduce RMS flow error and corner excess/missing volume vs none
    for name in ("linear", "dual", "kalico_recipr"):
        assert ctrls[name].rms_flow_error_pct < 0.25 * ctrls["none"].rms_flow_error_pct
        assert ctrls[name].peak_corner_excess_mm3 < 0.25 * ctrls["none"].peak_corner_excess_mm3
        assert ctrls[name].peak_corner_missing_mm3 < 0.25 * ctrls["none"].peak_corner_missing_mm3
        assert abs(ctrls[name].net_volume_conservation_error_mm3) < 1e-6

    # Kalico nonlinear recipr outperforms linear PA on PLA corner transitions & cruise
    assert ctrls["kalico_recipr"].rms_flow_error_pct <= ctrls["linear"].rms_flow_error_pct
    assert ctrls["kalico_recipr"].peak_corner_excess_mm3 < ctrls["linear"].peak_corner_excess_mm3

    # Dual PA with hysteresis exhibits a larger steady-state cruise settle flow perturbation than linear
    mod_petg = _ldo_voron_petg_model()
    cmp_petg = compare_pa_controllers(
        mod_petg,
        cruise_speed_mm_s=133.3,
        corner_speed_mm_s=35.0,
        hysteresis_friction_n=1.0,
        kalico_model="tanh",
    )
    assert "kalico_tanh" in cmp_petg.controllers
    assert cmp_petg.controllers["dual"].steady_cruise_flow_error_pct > cmp_petg.controllers["linear"].steady_cruise_flow_error_pct
    assert cmp_petg.controllers["dual"].cruise_settle_signed_error_pct < 0.0
    d = cmp_petg.to_dict()
    assert d["best_rms_controller"] in d["controllers"]
    assert d["controllers"]["dual"]["net_volume_conservation_error_mm3"] == pytest.approx(0.0, abs=1e-5)

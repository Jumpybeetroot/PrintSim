"""Tests for long-duration print soak simulator (printsim.sil.print_soak).

Includes:
  - CI-safe pure-Python closed-form analytical physics checks (2-node motor thermal
    model with copper tempco +0.393%/K, 48 V AWD regenerative braking energy & bus rise)
  - Go / Conditional-Go / No-Go capacitance & speed verdict tests
  - Full >= 10,000-move soak on ``docs/dual_ouroboros_reference_spec.yaml``
  - OSError-safe Kalico-coupled streaming soak tests (real ``feature_accel`` +
    ``cpap_lookahead`` + optional ``klippy.py`` batch mode)
"""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

from printsim.schema.printer import PrinterSpec
from printsim.sil.klippy_batch import is_klippy_batch_available
from printsim.sil.print_soak import (
    COPPER_TEMPCO_PER_K,
    PrintSoakConfig,
    SoakMotorParams,
    analyze_regen_braking,
    generate_soak_gcode,
    is_kalico_soak_extras_available,
    run_print_soak,
    run_streaming_soak,
    simulate_motor_thermal_soak,
    simulate_regen_decel_event,
    steady_state_winding_temp_c,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "docs" / "dual_ouroboros_reference_spec.yaml"
KALICO_REPO = REPO_ROOT.parent / "kalico"


def _safe_kalico_extras_ready() -> bool:
    try:
        return is_kalico_soak_extras_available(KALICO_REPO)
    except OSError:
        return False


def _safe_klippy_batch_ready() -> bool:
    try:
        return is_klippy_batch_available(KALICO_REPO)
    except OSError:
        return False


_REQUIRES_KALICO_EXTRAS = pytest.mark.skipif(
    not _safe_kalico_extras_ready(),
    reason="Requires readable local sibling Kalico repo with feature_accel & cpap_lookahead",
)
_REQUIRES_KLIPPY_BATCH = pytest.mark.skipif(
    not _safe_klippy_batch_ready(),
    reason="Requires readable local sibling Kalico repo with klippy.py",
)


# ---------------------------------------------------------------------------
# 1. Closed-Form Motor Winding 2-Node Thermal Model Tests
# ---------------------------------------------------------------------------


def test_motor_thermal_zero_current_stays_at_chamber_temp() -> None:
    """Zero current & zero core loss keeps winding, stator, and rotor exactly at chamber temp."""
    motor = SoakMotorParams(r_phase_25c_ohm=1.2, copper_tempco_per_k=COPPER_TEMPCO_PER_K)
    cfg = PrintSoakConfig(chamber_temp_c=60.0, initial_motor_temp_c=60.0, soak_duration_min=60.0)
    res = simulate_motor_thermal_soak(motor, cfg, i_rms_series_a=0.0, core_loss_series_w=0.0)

    assert res.passed is True
    assert res.thermal_runaway is False
    assert np.allclose(res.t_winding_c, 60.0, atol=1e-12)
    assert np.allclose(res.t_stator_c, 60.0, atol=1e-12)
    assert np.allclose(res.t_rotor_c, 60.0, atol=1e-12)
    expected_r_60 = 1.2 * (1.0 + COPPER_TEMPCO_PER_K * (60.0 - 25.0))
    assert math.isclose(res.peak_r_phase_ohm, expected_r_60, rel_tol=1e-9)
    assert math.isclose(res.margin_class_b_c, 70.0, abs_tol=1e-9)
    assert math.isclose(res.margin_class_f_c, 95.0, abs_tol=1e-9)


def test_motor_thermal_two_node_converges_to_exact_closed_form_steady_state() -> None:
    """Long constant-current integration matches closed-form algebraic steady state & copper TCR."""
    motor = SoakMotorParams(
        r_phase_25c_ohm=1.2,
        copper_tempco_per_k=COPPER_TEMPCO_PER_K,
        r_ws_k_per_w=1.4,
        r_sa_k_per_w=3.2,
    )
    i_rms = 1.25
    core_w = 0.50
    cfg = PrintSoakConfig(
        chamber_temp_c=60.0,
        initial_motor_temp_c=60.0,
        soak_duration_min=180.0,  # ~20 housing time constants -> exact steady state
        thermal_dt_s=1.0,
    )

    tw_exact, ts_exact, runaway_exact = steady_state_winding_temp_c(
        motor, i_rms, chamber_temp_c=60.0, core_loss_w=core_w
    )
    assert runaway_exact is False

    res = simulate_motor_thermal_soak(motor, cfg, i_rms_series_a=i_rms, core_loss_series_w=core_w)
    assert res.thermal_runaway is False
    assert math.isclose(res.final_winding_temp_c, tw_exact, rel_tol=1e-4)
    assert math.isclose(res.final_stator_temp_c, ts_exact, rel_tol=1e-4)
    # Physical ordering: T_winding > T_rotor > T_stator > T_chamber
    assert res.final_winding_temp_c > res.peak_rotor_temp_c > res.final_stator_temp_c > 60.0

    # Verify positive copper tempco (+0.393%/K) strictly raises T_w vs zero-tempco copper
    motor_no_tcr = SoakMotorParams(
        r_phase_25c_ohm=1.2,
        copper_tempco_per_k=0.0,
        r_ws_k_per_w=1.4,
        r_sa_k_per_w=3.2,
    )
    tw_no_tcr, _, _ = steady_state_winding_temp_c(
        motor_no_tcr, i_rms, chamber_temp_c=60.0, core_loss_w=core_w
    )
    assert tw_exact > tw_no_tcr + 2.0


def test_motor_thermal_monotonic_and_detects_overtemp_or_runaway() -> None:
    """Peak winding temp rises monotonically with I_rms and flags Class-B failure & runaway."""
    motor = SoakMotorParams(r_phase_25c_ohm=1.2, insulation_class="B")
    cfg = PrintSoakConfig(chamber_temp_c=60.0, initial_motor_temp_c=60.0, soak_duration_min=60.0)

    peaks = []
    for i_a in (0.5, 1.0, 1.5, 2.5):
        r = simulate_motor_thermal_soak(motor, cfg, i_rms_series_a=i_a)
        peaks.append(r.peak_winding_temp_c)

    assert all(b > a for a, b in zip(peaks, peaks[1:]))
    # Constant 2.5 A open-loop in 60 °C chamber (15 W @ 25 °C -> > 20 W hot) must exceed 130 °C Class-B!
    res_ol = simulate_motor_thermal_soak(motor, cfg, i_rms_series_a=2.5)
    assert res_ol.peak_winding_temp_c > 130.0
    assert res_ol.passes_class_b is False
    assert res_ol.passed is False
    assert res_ol.verdict == "FAIL"

    # Extreme current triggers algebraic thermal runaway (R_tot * P_25 * alpha >= 1)
    _, _, is_runaway = steady_state_winding_temp_c(motor, 6.0, chamber_temp_c=60.0)
    assert is_runaway is True


# ---------------------------------------------------------------------------
# 2. Closed-Form 48 V Bus Regenerative Braking Spike Analysis Tests
# ---------------------------------------------------------------------------


def test_regen_decel_matches_exact_analytical_energy_and_conservation() -> None:
    """Numerical regen integration matches exact closed-form integral and obeys E_regen < E_kin."""
    motor = SoakMotorParams(
        r_phase_25c_ohm=1.2,
        holding_torque_nm=0.55,
        rated_current_rms_a=2.5,
        run_current_rms_a=2.5,
        rotor_inertia_kg_m2=8.2e-6,
        supply_voltage_v=48.0,
        motors_per_belt=2,
        m_x_kg=0.2036,
        m_y_kg=0.7124,
        rail_friction_n=2.0,
    )
    ev = simulate_regen_decel_event(
        motor,
        label="Y_80k@800",
        axis="y",
        ux=0.0,
        uy=1.0,
        v_init_mm_s=800.0,
        decel_mm_s2=80_000.0,
        r_phase_ohm=1.2,
        n_samples=400,
    )

    # Exact closed-form analytical check for pure Y deceleration with 4 identical motors
    r_p = motor.pulley_radius_m
    v0 = 0.8
    a_y = 80.0
    t_dec = v0 / a_y
    f_load_brake = motor.m_y_kg * a_y - motor.rail_friction_n
    tau_m = (f_load_brake / 4.0) * r_p + motor.rotor_inertia_kg_m2 * (a_y / r_p)
    omega_0 = v0 / r_p
    p_mech_0 = tau_m * omega_0
    i_pk = tau_m / motor.kt_peak_nm_per_a
    p_cu = (i_pk * i_pk) * 1.2
    p_regen_0_total = 4.0 * (p_mech_0 - p_cu)
    # Integral of max(0, P_mech_0*(1 - t/t_dec) - P_cu) dt = 0.5 * (P_mech_0 - P_cu)^2 / P_mech_0 * t_dec
    e_regen_exact = 4.0 * 0.5 * ((p_mech_0 - p_cu) ** 2) / p_mech_0 * t_dec

    assert math.isclose(ev.peak_regen_power_w, p_regen_0_total, rel_tol=1e-6)
    assert math.isclose(ev.peak_reverse_current_a, p_regen_0_total / 48.0, rel_tol=1e-6)
    assert math.isclose(ev.regen_energy_j, e_regen_exact, rel_tol=1e-3)
    assert 0.0 < ev.regen_energy_j < ev.kinetic_energy_total_j


def test_regen_capacitance_sweep_and_go_nogo_recommendations() -> None:
    """Bus rise scales inversely with C_bus, hot winding lowers regen, and low C_bus triggers NO_GO."""
    motor = SoakMotorParams()

    # Standard 4,700 uF Dual-Ouroboros sweep (2,000 - 10,000 uF across 600 - 800 mm/s)
    cfg = PrintSoakConfig(nominal_bulk_capacitance_uf=4700.0)
    rep = analyze_regen_braking(motor, cfg, hot_r_phase_ohm=1.55)

    assert len(rep.events) == 9  # 3 speeds x 3 axes (X_140k, Y_80k, Diag45)
    assert len(rep.capacitance_sweep) == 5
    # Higher winding resistance at operating temp absorbs more I^2*R -> strictly less regen energy
    assert rep.hot_winding_worst_energy_j < rep.worst_energy_event.regen_energy_j
    # Voltage rise must strictly decrease as bulk capacitance increases
    dvs = [pt.dv_exact_v for pt in rep.capacitance_sweep]
    assert all(b < a for a, b in zip(dvs, dvs[1:]))
    # Linearized dV = E / (C * V_bus) agrees closely with exact sqrt formula
    for pt in rep.capacitance_sweep:
        assert abs(pt.dv_linear_v - pt.dv_exact_v) / max(pt.dv_exact_v, 1e-6) < 0.06
    assert rep.nominal_v_peak_v < cfg.psu_ovp_v
    assert rep.verdict in ("GO", "CONDITIONAL_GO")
    assert rep.recommendation

    # Undersized 400 uF bus capacitance must trip 54 V PSU OVP -> NO_GO
    cfg_tiny_cap = PrintSoakConfig(
        nominal_bulk_capacitance_uf=400.0,
        bulk_capacitance_sweep_uf=(400.0, 2000.0, 4700.0),
    )
    rep_nogo = analyze_regen_braking(motor, cfg_tiny_cap)
    assert rep_nogo.verdict == "NO_GO"
    assert rep_nogo.needs_extra_bulk_caps is True
    assert rep_nogo.needs_brake_resistor is True
    assert "NO-GO" in rep_nogo.recommendation

    # Generous 10,000 uF bus across conservative caps yields clean GO
    cfg_big_cap = PrintSoakConfig(
        nominal_bulk_capacitance_uf=10000.0,
        bulk_capacitance_sweep_uf=(4700.0, 6800.0, 10000.0),
    )
    rep_go = analyze_regen_braking(motor, cfg_big_cap)
    assert rep_go.verdict == "GO"
    assert rep_go.needs_extra_bulk_caps is False
    assert rep_go.needs_brake_resistor is False


# ---------------------------------------------------------------------------
# 3. Full >= 10,000-Move Dual-Ouroboros Reference Spec Soak (CI-Safe)
# ---------------------------------------------------------------------------


def test_dual_ouroboros_reference_spec_full_10k_print_soak() -> None:
    """Full 60-min thermal + 48 V regen + 10k-move soak on dual_ouroboros_reference_spec.yaml."""
    if not SPEC_PATH.is_file():
        pytest.skip("docs/dual_ouroboros_reference_spec.yaml not present")

    spec = PrinterSpec.from_yaml(SPEC_PATH)
    motor = SoakMotorParams.from_printer_spec(spec, evaluate_masses=False)
    assert math.isclose(motor.r_phase_25c_ohm, 1.2, rel_tol=1e-6)
    assert math.isclose(motor.supply_voltage_v, 48.0, rel_tol=1e-6)
    assert motor.insulation_class == "B"
    assert motor.motors_per_belt == 2
    assert motor.total_xy_motors == 4

    report = run_print_soak(
        spec,
        config=PrintSoakConfig(chamber_temp_c=60.0, soak_duration_min=60.0, min_moves=10_500),
        kalico_repo=None,  # Pure-Python CI-safe path
        evaluate_masses=True,
    )

    assert report.gcode_move_count >= 10_000
    assert report.gcode_layer_count >= 4
    for feat in ("outer_wall", "inner_wall", "sparse_infill", "bridge", "travel"):
        assert report.gcode_feature_move_counts.get(feat, 0) > 0

    # FOC current-on-demand keeps Ouroboros windings well inside 130 °C Class-B & 120 °C demag
    assert report.thermal.passed is True
    assert report.thermal.passes_class_b is True
    assert report.thermal.passes_class_f is True
    assert report.thermal.passes_demag is True
    assert 60.0 < report.thermal.peak_winding_temp_c < 115.0
    assert report.thermal.peak_r_phase_ohm > 1.2
    # Contrasting open-loop constant 2.5 A would exceed Class-B in 60 °C chamber
    assert report.thermal.open_loop_steady_winding_temp_c > 130.0

    # 48 V regen spike analysis stays below 54 V PSU OVP at nominal 4,700 uF
    assert report.regen.worst_power_event.peak_regen_power_w > 50.0
    assert report.regen.nominal_v_peak_v < 54.0
    assert report.regen.verdict in ("GO", "CONDITIONAL_GO")

    # 10k-move streaming soak passes with zero violations & bounded memory
    assert report.streaming.passed is True
    assert report.streaming.moves_processed >= 10_000
    assert report.streaming.ceiling_violations == 0
    assert report.streaming.cpap_monotonic_violations == 0
    assert report.streaming.cpap_timer_too_close_violations == 0
    assert report.streaming.pending_lookahead_callbacks_at_end == 0
    assert report.streaming.memory_bounded is True
    assert report.passed is True

    # JSON serialization round-trip
    payload = json.loads(report.to_json())
    assert payload["passed"] is True
    assert payload["gcode"]["move_count"] >= 10_000
    assert "margin_class_b_c" in payload["thermal"]
    assert "recommendation" in payload["regen"]


# ---------------------------------------------------------------------------
# 4. OSError-Safe Real Kalico-Coupled 10,000-Move Streaming Soak Tests
# ---------------------------------------------------------------------------


@_REQUIRES_KALICO_EXTRAS
def test_kalico_coupled_10k_move_feature_accel_and_cpap_streaming_soak() -> None:
    """Streams >= 10,000 moves through Kalico's real FeatureAccel + CpapLookahead extras."""
    cfg = PrintSoakConfig(min_moves=10_500)
    program = generate_soak_gcode(cfg)
    assert program.move_count >= 10_000

    res = run_streaming_soak(
        program,
        cfg,
        kalico_repo=KALICO_REPO,
        run_klippy_batch_check=False,
    )

    assert res.mode == "kalico_extras"
    assert res.passed is True, res.summary
    assert res.moves_processed >= 10_000
    assert res.feature_switches >= 20
    assert res.suppressed_motion_calls >= 4
    assert res.ceiling_violations == 0
    assert res.cpap_updates_total >= 10
    assert res.cpap_monotonic_violations == 0
    assert res.cpap_timer_too_close_violations == 0
    assert res.pending_lookahead_callbacks_at_end == 0
    assert res.profile_count_before == res.profile_count_after
    assert res.baseline_restore_ok is True
    assert res.memory_bounded is True


@_REQUIRES_KLIPPY_BATCH
def test_kalico_klippy_batch_multi_layer_soak_zero_stepcompress_errors() -> None:
    """Real Kalico klippy.py batch mode executes multi-layer soak G-code with 0 stepcompress errors."""
    cfg = PrintSoakConfig(min_moves=10_500, klippy_batch_max_moves=1200, klippy_batch_timeout_s=60.0)
    program = generate_soak_gcode(cfg)

    res = run_streaming_soak(
        program,
        cfg,
        kalico_repo=KALICO_REPO,
        run_klippy_batch_check=True,
    )

    assert res.passed is True, res.summary
    assert res.klippy_batch_ran is True
    assert res.klippy_batch_passed is True
    assert res.klippy_batch_stepcompress_errors == 0
    assert res.klippy_batch_error_lines == []
    assert res.klippy_batch_total_steps > 50_000
    assert res.klippy_batch_queue_step_packets > 500

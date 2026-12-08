"""Closed-form and monotonic physics tests for warm-R(Tw) voltage limits, worst-corner
asymmetric belt unloading & tooth-jump gates, PathDriveModel belt risk, MIMO FOC Bode
gain/phase stability margins (with and without SIMC PID_VELOCITY_I), two-length belt rig &
+50 g mass-delta / 4 s Welch identification helpers, and CLI/diagnostics surfacing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from printsim.cli import app as cli_app
from printsim.engine import evaluate_printer
from printsim.engine.diagnostics import diagnose_printer
from printsim.fea import solve_modal_fea
from printsim.fea.belt_identification import (
    compute_high_res_welch_peak,
    identify_belt_from_two_length_rig,
    identify_belt_rig_from_csv,
    identify_modal_stiffness_from_adxl_csvs,
    identify_modal_stiffness_from_mass_delta,
    parse_raw_adxl_csv,
)
from printsim.fea.mechatronics import (
    FOC_MIN_GAIN_MARGIN_DB,
    FOC_MIN_PHASE_MARGIN_DEG,
    DriveControlConfig,
    build_coupled_state_space,
    close_foc_servo_loop,
    compute_foc_loop_stability_margins,
)
from printsim.geometry import build_assembly
from printsim.kinematics.solvers import (
    BELT_MIN_TEETH_IN_MESH,
    BELT_TOOTH_JUMP_SLACK_FRAC,
    StepperVoltageLimit,
    analyze_kinematics,
    build_path_drive_model,
    stepper_available_torque_nm,
)
from printsim.schema import PrinterSpec, StepperSpec

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


# ---------------------------------------------------------------------------
# 1. Warm winding resistance R(T_w) in voltage-limited torque & velocity
# ---------------------------------------------------------------------------


def test_warm_winding_resistance_closed_form_and_voltage_derating() -> None:
    """R(T_w) matches IEC 60085 25 C copper TCR and monotonically reduces voltage-limited torque."""
    st = StepperSpec(
        holding_torque_nm=0.40,
        rated_current_a=2.0,
        run_current_a=1.4,
        phase_resistance_ohm=1.45,
        inductance_mh=2.0,
        supply_voltage_v=24.0,
        steps_per_rev=400,  # 0.9 deg LDO-2004MAH (voltage-limited at 24 V)
    )
    assert st.resistance_at_temp_ohm(None) == pytest.approx(1.45, rel=1e-12)
    assert st.resistance_at_temp_ohm(25.0) == pytest.approx(1.45, rel=1e-12)
    r_80 = st.resistance_at_temp_ohm(80.0)
    assert r_80 == pytest.approx(1.45 * (1.0 + 0.003854 * 55.0), rel=1e-12)

    # StepperVoltageLimit.from_stepper forwards R(T_w) exactly into resistive_v.
    vl_cold = StepperVoltageLimit.from_stepper(st, winding_temp_c=25.0)
    vl_hot = StepperVoltageLimit.from_stepper(st, winding_temp_c=80.0)
    assert vl_hot.resistive_v == pytest.approx(math.sqrt(2.0) * 1.4 * r_80, rel=1e-12)
    assert vl_hot.resistive_v > vl_cold.resistive_v

    # Above the voltage knee (750 rpm on 24 V 0.9 deg), hot windings cut available torque.
    t_25 = stepper_available_torque_nm(st, 750.0, "open_loop_stepper", winding_temp_c=25.0)
    t_80 = stepper_available_torque_nm(st, 750.0, "open_loop_stepper", winding_temp_c=80.0)
    t_120 = stepper_available_torque_nm(st, 750.0, "open_loop_stepper", winding_temp_c=120.0)
    assert t_25 > t_80 > t_120 > 0.0


def test_chamber_temperature_derates_kinematics_motor_ceiling() -> None:
    """Raising chamber temp raises winding temp -> R(T_w) -> lowers voltage-limited speed/torque."""
    cold = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    cold.kinematics.xy_stepper = StepperSpec(
        preset_id="ldo_09deg_2004mah",
        holding_torque_nm=0.40,
        rated_current_a=2.0,
        run_current_a=1.4,
        phase_resistance_ohm=1.45,
        inductance_mh=2.0,
        supply_voltage_v=24.0,
        steps_per_rev=400,
    )
    cold.kinematics.max_velocity_mm_s = 600.0
    cold.frame.chamber_temp_c = 25.0

    hot = cold.model_copy(deep=True)
    hot.frame.chamber_temp_c = 70.0

    kin_cold = analyze_kinematics(build_assembly(cold))
    kin_hot = analyze_kinematics(build_assembly(hot))
    assert kin_hot.motor_est_temp_c > kin_cold.motor_est_temp_c + 40.0
    assert kin_hot.available_torque_at_vmax_nm < kin_cold.available_torque_at_vmax_nm
    assert kin_hot.motor_max_velocity_mm_s < kin_cold.motor_max_velocity_mm_s

    pdm_cold = build_path_drive_model(build_assembly(cold))
    pdm_hot = build_path_drive_model(build_assembly(hot))
    assert pdm_hot.xy_winding_temp_c is not None and pdm_cold.xy_winding_temp_c is not None
    assert pdm_hot.xy_winding_temp_c > pdm_cold.xy_winding_temp_c + 40.0
    pt_cold = pdm_cold.evaluate_point(500.0, 5000.0, (1.0, 0.0))
    pt_hot = pdm_hot.evaluate_point(500.0, 5000.0, (1.0, 0.0))
    assert pt_hot.available_torque_nm < pt_cold.available_torque_nm


# ---------------------------------------------------------------------------
# 2. Worst-corner asymmetric belt unloading, tooth-jump gate & PathDriveModel
# ---------------------------------------------------------------------------


def test_trident_worst_corner_unloading_and_two_tier_tooth_jump_gates() -> None:
    """Fast-path kinematics sweeps worst-corner slack share and separates tooth-jump from unloading."""
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    base.gantry.belt.pretension_n = 9.0
    base.kinematics.max_accel_mm_s2 = 7500.0
    kin_lo = analyze_kinematics(build_assembly(base))

    # Corner share strictly exceeds bed-center share on 2WD CoreXY (~0.67 vs ~0.52).
    assert kin_lo.belt_worst_slack_load_share > kin_lo.belt_center_slack_load_share + 0.10
    assert kin_lo.belt_teeth_in_mesh == pytest.approx(10.0, abs=1e-6)
    assert kin_lo.belt_span_unloading_risk is False
    assert kin_lo.belt_tooth_jump_risk is False

    # High acceleration unloads the shorter corner span completely (T_slack <= 0).
    hi = base.model_copy(deep=True)
    hi.kinematics.max_accel_mm_s2 = 25000.0
    kin_hi = analyze_kinematics(build_assembly(hi))
    assert kin_hi.belt_min_slack_tension_n <= 0.0
    assert kin_hi.belt_span_unloading_risk is True
    assert kin_hi.belt_tooth_jump_risk is True
    assert kin_hi.belt_slip_risk is True

    # Intermediate acceleration triggers tooth-jump seating warning before full zero-tension unloading.
    mid = base.model_copy(deep=True)
    mid.kinematics.max_accel_mm_s2 = 16500.0
    kin_mid = analyze_kinematics(build_assembly(mid))
    assert kin_mid.belt_min_slack_tension_n > 0.0
    assert kin_mid.belt_span_unloading_risk is False
    assert kin_mid.belt_tooth_jump_risk is True
    assert kin_mid.belt_slip_risk is True

    # Low teeth-in-mesh (Z_mesh < 6) triggers tooth-jump risk even at gentle acceleration.
    low_wrap = base.model_copy(deep=True)
    low_wrap.gantry.belt.wrap_angle_deg = 90.0  # 20T * 90/360 = 5.0 teeth < 6
    kin_wrap = analyze_kinematics(build_assembly(low_wrap))
    assert kin_wrap.belt_teeth_in_mesh == pytest.approx(5.0, abs=1e-6)
    assert kin_wrap.belt_teeth_in_mesh < BELT_MIN_TEETH_IN_MESH
    assert kin_wrap.belt_tooth_jump_risk is True
    assert kin_wrap.belt_span_unloading_risk is False


def test_path_drive_model_detects_corner_belt_unloading_before_bed_center() -> None:
    """Same CoreXY move has lower slack tension at an asymmetric bed corner than at bed center."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    spec.gantry.belt.pretension_n = 9.0
    asm = build_assembly(spec)
    pdm = build_path_drive_model(asm)

    # Pure Y acceleration of 25 m/s^2 loads both A and B loops equally by |F_y|/2.
    # At bed center (150, 150) branches are ~equal; at corner (285, 285) loop B has ~0.68 share.
    res_center = pdm.evaluate_point(200.0, 25000.0, (0.0, 1.0), pos_xy_mm=(150.0, 150.0))
    res_corner = pdm.evaluate_point(200.0, 25000.0, (0.0, 1.0), pos_xy_mm=(285.0, 285.0))
    assert res_center.belt_slack_tension_n is not None
    assert res_corner.belt_slack_tension_n is not None
    assert res_corner.belt_slack_load_share > res_center.belt_slack_load_share + 0.10
    assert res_corner.belt_slack_tension_n < res_center.belt_slack_tension_n - 1.5
    assert res_corner.belt_unloading is True
    assert res_corner.belt_tooth_jump_risk is True
    assert res_center.belt_unloading is False
    assert BELT_TOOTH_JUMP_SLACK_FRAC == pytest.approx(0.20)


# ---------------------------------------------------------------------------
# 3. MIMO FOC open-loop gain/phase stability margin & feedforward lag budget
# ---------------------------------------------------------------------------


def test_foc_loop_stability_margins_match_closed_form_rigid_plant() -> None:
    """Exact SISO check: L(s) = (w_c/(s+w_c)) * (w_v(s+w_p)/s^2) on rigid belt matches PM within 0.5 deg."""
    m_r, m_c, k_rigid = 0.17, 0.24, 1.0e11
    wp = 2.0 * math.pi * 100.0
    wv = 2.0 * math.pi * 450.0
    wc = 2.0 * math.pi * 1200.0
    b_s = (m_r + m_c) * wv
    k_s = b_s * wp

    a_mech = np.zeros((4, 4), dtype=float)
    a_mech[0, 2] = 1.0
    a_mech[1, 3] = 1.0
    a_mech[2, 0] = -k_rigid / m_r
    a_mech[2, 1] = k_rigid / m_r
    a_mech[3, 0] = k_rigid / m_c
    a_mech[3, 1] = -k_rigid / m_c
    a_cl, _ = close_foc_servo_loop(
        a_mech, 2, [0], np.array([m_r]), np.array([k_s]), np.array([b_s]), np.array([[1.0]]), wc
    )
    margins = compute_foc_loop_stability_margins(
        a_mech,
        2,
        [0],
        np.array([m_r]),
        np.array([k_s]),
        np.array([b_s]),
        wc,
        closed_loop_eigvals=np.linalg.eigvals(a_cl),
    )

    ws = np.geomspace(10.0, 50000.0, 200000)
    l_exact = (wc / (1j * ws + wc)) * (wv * (1j * ws + wp) / (-ws * ws))
    w_gc_exact = float(ws[int(np.argmin(np.abs(np.abs(l_exact) - 1.0)))])
    pm_exact_deg = math.degrees(math.atan(w_gc_exact / wp) - math.atan(w_gc_exact / wc))

    assert margins["phase_margin_deg"] == pytest.approx(pm_exact_deg, abs=0.5)
    assert margins["gain_crossover_hz"] == pytest.approx(w_gc_exact / (2.0 * math.pi), rel=0.02)
    assert math.isinf(float(margins["gain_margin_db"]))
    assert float(margins["vector_margin"]) > 0.70
    assert margins["stability_risk"] is False


def test_foc_corexy_stability_gate_and_feedforward_lag_budget() -> None:
    """Default Ouroboros FOC passes >=35 deg PM; aggressive/notched tuning trips stability gate."""
    sp = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    sp.kinematics.drive_type = "foc_servo"
    sp.kinematics.servo_pos_bw_hz = 100.0
    sp.kinematics.servo_vel_bw_hz = 450.0
    sp.kinematics.max_velocity_mm_s = 500.0
    sp.kinematics.max_accel_mm_s2 = 20000.0
    asm = build_assembly(sp)
    kin = analyze_kinematics(asm)

    # Exact closed-form step/dir lag without velocity FF: v / (2*pi*f_pos) = 795.8 um at 500 mm/s, 100 Hz
    assert kin.foc_uncompensated_vel_lag_um == pytest.approx(
        (0.5 / (2.0 * math.pi * 100.0)) * 1e6, rel=1e-6
    )
    # With velocity FF ON (no accel FF): a / ((2*pi*f_v)*(2*pi*f_p)) = 11.26 um at 20 m/s^2
    assert kin.foc_vel_ff_accel_lag_um == pytest.approx(
        (20.0 / ((2.0 * math.pi * 450.0) * (2.0 * math.pi * 100.0))) * 1e6, rel=1e-6
    )

    mod = solve_modal_fea(asm)
    cfg_ok = DriveControlConfig(
        drive_type="foc_servo", servo_pos_bw_hz=100.0, servo_vel_bw_hz=450.0, servo_curr_bw_hz=1200.0
    )
    mdl_ok = build_coupled_state_space(asm, mod, 0.5, 0.5, drive_cfg=cfg_ok)
    assert mdl_ok.foc_phase_margin_deg is not None
    assert mdl_ok.foc_phase_margin_deg > FOC_MIN_PHASE_MARGIN_DEG
    assert mdl_ok.foc_stability_risk is False

    # Aggressive bandwidth ratio (high f_pos / low f_curr) erodes phase margin below 35 deg.
    cfg_bad = DriveControlConfig(
        drive_type="foc_servo", servo_pos_bw_hz=220.0, servo_vel_bw_hz=500.0, servo_curr_bw_hz=350.0
    )
    mdl_bad = build_coupled_state_space(asm, mod, 0.5, 0.5, drive_cfg=cfg_bad)
    assert mdl_bad.foc_phase_margin_deg is not None
    assert mdl_bad.foc_phase_margin_deg < FOC_MIN_PHASE_MARGIN_DEG
    assert mdl_bad.foc_stability_risk is True

    # Non-FOC drives report None margins and no FOC stability risk.
    cfg_ol = DriveControlConfig(drive_type="open_loop_stepper")
    mdl_ol = build_coupled_state_space(asm, mod, 0.5, 0.5, drive_cfg=cfg_ol)
    assert mdl_ol.foc_phase_margin_deg is None
    assert mdl_ol.foc_stability_risk is False

    # End-to-end evaluator surfaces FOC stability risk diagnostic when a deep BIQUAD_T notch
    # sits inside the velocity loop on the belt anti-resonance.
    sp_bad = sp.model_copy(deep=True)
    sp_bad.kinematics.servo_pos_bw_hz = 100.0
    sp_bad.kinematics.servo_vel_bw_hz = 450.0
    sp_bad.kinematics.notch_filter_hz = 105.0
    rep = evaluate_printer(sp_bad, panel_mesh_n=2, bed_mesh_n=4, include_advanced_analysis=True)
    assert rep.workspace_frf is not None
    assert rep.workspace_frf.foc_stability_risk is True
    assert any("FOC closed-loop stability margin" in d for d in rep.diagnostics)


def test_foc_simc_velocity_integrator_exact_poly_dc_gain_and_bode_margins() -> None:
    """Optional SIMC PID_VELOCITY_I matches exact Type-3 closed-form poles, DC gain=1, and Bode margins."""
    m_r, m_c, k_rigid = 0.17, 0.24, 1.0e11
    wp = 2.0 * math.pi * 80.0
    wv = 2.0 * math.pi * 450.0
    wc = 2.0 * math.pi * 1200.0
    wi = 0.25 * wv  # SIMC corner omega_i = (1 - alpha) * omega_v / 4 with alpha = 0
    b_s = (m_r + m_c) * wv
    k_s = b_s * wp

    a_mech = np.zeros((4, 4), dtype=float)
    a_mech[0, 2] = 1.0
    a_mech[1, 3] = 1.0
    a_mech[2, 0] = -k_rigid / m_r
    a_mech[2, 1] = k_rigid / m_r
    a_mech[3, 0] = k_rigid / m_c
    a_mech[3, 1] = -k_rigid / m_c

    a_cl, b_cl = close_foc_servo_loop(
        a_mech,
        2,
        [0],
        np.array([m_r]),
        np.array([k_s]),
        np.array([b_s]),
        np.array([[1.0]]),
        wc,
        vel_integrator_rad_s=wi,
    )
    assert a_cl.shape == (6, 6)  # 4 mech + 1 velocity integrator + 1 current lag

    # Exact unit DC position gain: x_ss = -A_cl^-1 B_cl -> q_motor == q_carriage == 1.0
    x_ss = -np.linalg.solve(a_cl, b_cl[:, 0])
    assert x_ss[0] == pytest.approx(1.0, rel=1e-9)
    assert x_ss[1] == pytest.approx(1.0, rel=1e-9)

    # Exact 4 low-frequency rigid-body poles satisfy s^3(s + wc) + wc*wv*(s + wi)*(s + wp) = 0
    eigs = np.linalg.eigvals(a_cl)
    low_eigs = sorted(eigs[np.abs(eigs) < 1e5], key=lambda z: (z.real, z.imag))
    expected_roots = sorted(
        np.roots([1.0, wc, wc * wv, wc * wv * (wi + wp), wc * wv * wi * wp]),
        key=lambda z: (z.real, z.imag),
    )
    assert len(low_eigs) == 4
    for got, exp in zip(low_eigs, expected_roots):
        assert abs(got - exp) / max(abs(exp), 1.0) < 1e-4

    # Exact Bode PM and conditional-stability lower GM vs analytical L(jw)
    margins = compute_foc_loop_stability_margins(
        a_mech,
        2,
        [0],
        np.array([m_r]),
        np.array([k_s]),
        np.array([b_s]),
        wc,
        closed_loop_eigvals=eigs,
        vel_integrator_rad_s=wi,
    )
    ws = np.geomspace(1.0, 50000.0, 250000)
    s = 1j * ws
    l_exact = (wc / (s + wc)) * (1.0 + wi / s) * (wv * (s + wp) / (s * s))
    w_gc = float(ws[int(np.argmin(np.abs(np.abs(l_exact) - 1.0)))])
    # Phase of L(jw) at gain crossover: -pi - pi/2 (from 1/s^3) + atan(w/wi) + atan(w/wp) - atan(w/wc)
    phi_gc_deg = -270.0 + math.degrees(
        math.atan(w_gc / wi) + math.atan(w_gc / wp) - math.atan(w_gc / wc)
    )
    pm_exact_deg = 180.0 + phi_gc_deg
    # Low-frequency rising phase crossing through -180 deg occurs where atan(w/wi)+atan(w/wp)-atan(w/wc) = pi/2
    phase_deg = -270.0 + np.degrees(np.arctan(ws / wi) + np.arctan(ws / wp) - np.arctan(ws / wc))
    pc_idx = int(np.argmin(np.abs(phase_deg + 180.0)))
    gm_lower_exact_db = 20.0 * math.log10(abs(l_exact[pc_idx]))

    assert margins["phase_margin_deg"] == pytest.approx(pm_exact_deg, abs=0.6)
    assert margins["gain_margin_db"] == pytest.approx(gm_lower_exact_db, abs=0.4)
    assert float(margins["gain_margin_db"]) > FOC_MIN_GAIN_MARGIN_DB
    assert margins["stability_risk"] is False

    # End-to-end Monolith AWD FOC: servo_vel_integrator=True lowers PM slightly vs False yet stays safe
    sp = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    sp.kinematics.drive_type = "foc_servo"
    sp.kinematics.servo_pos_bw_hz = 100.0
    sp.kinematics.servo_vel_bw_hz = 350.0
    sp_vi = sp.model_copy(deep=True)
    sp_vi.kinematics.servo_vel_integrator = True

    asm = build_assembly(sp)
    mod = solve_modal_fea(asm)
    m_off = build_coupled_state_space(
        asm,
        mod,
        0.5,
        0.5,
        drive_cfg=DriveControlConfig(
            drive_type="foc_servo", servo_pos_bw_hz=100.0, servo_vel_bw_hz=350.0, servo_vel_integrator=False
        ),
    )
    m_on = build_coupled_state_space(
        asm,
        mod,
        0.5,
        0.5,
        drive_cfg=DriveControlConfig(
            drive_type="foc_servo", servo_pos_bw_hz=100.0, servo_vel_bw_hz=350.0, servo_vel_integrator=True
        ),
    )
    assert m_off.foc_phase_margin_deg is not None and m_on.foc_phase_margin_deg is not None
    assert m_on.foc_phase_margin_deg < m_off.foc_phase_margin_deg
    assert m_on.foc_phase_margin_deg > FOC_MIN_PHASE_MARGIN_DEG
    assert m_on.foc_gain_margin_db is not None and math.isfinite(m_on.foc_gain_margin_db)
    assert m_on.foc_gain_margin_db > FOC_MIN_GAIN_MARGIN_DB
    assert m_on.foc_stability_risk is False

    # Across the full 5x5 workspace, aggressive f_pos=100 Hz + PID_VELOCITY_I drops corner PM below 35 deg
    # (belt short-span anti-resonance interacts with integrator phase lag), whereas standard f_pos=50 Hz
    # keeps workspace PM > 35 deg and GM > 8 dB everywhere.
    rep_vi_agg = evaluate_printer(sp_vi, panel_mesh_n=2, bed_mesh_n=4, include_advanced_analysis=True)
    assert rep_vi_agg.workspace_frf is not None
    assert rep_vi_agg.workspace_frf.foc_min_phase_margin_deg is not None
    assert rep_vi_agg.workspace_frf.foc_min_phase_margin_deg < m_on.foc_phase_margin_deg
    assert rep_vi_agg.workspace_frf.foc_min_phase_margin_deg < FOC_MIN_PHASE_MARGIN_DEG
    assert rep_vi_agg.workspace_frf.foc_stability_risk is True

    sp_vi_safe = sp_vi.model_copy(deep=True)
    sp_vi_safe.kinematics.servo_pos_bw_hz = 50.0
    rep_vi_safe = evaluate_printer(sp_vi_safe, panel_mesh_n=2, bed_mesh_n=4, include_advanced_analysis=True)
    assert rep_vi_safe.workspace_frf is not None
    assert rep_vi_safe.workspace_frf.foc_min_phase_margin_deg is not None
    assert rep_vi_safe.workspace_frf.foc_min_phase_margin_deg > FOC_MIN_PHASE_MARGIN_DEG
    assert rep_vi_safe.workspace_frf.foc_min_gain_margin_db is not None
    assert rep_vi_safe.workspace_frf.foc_min_gain_margin_db > FOC_MIN_GAIN_MARGIN_DB
    assert rep_vi_safe.workspace_frf.foc_stability_risk is False


# ---------------------------------------------------------------------------
# 4. Bench Test 2 (Two-Length Belt Rig) & Test 3 (+50 g Mass-Delta / 4 s Welch)
# ---------------------------------------------------------------------------


def test_two_length_belt_rig_identification_exact_recovery_and_csv() -> None:
    """Two-length complex compliance fit separates pure EA_dyn, tan(delta), and C_clamp exactly."""
    ea_true = 21800.0  # N (Costello-clean 6 mm 2GT)
    c_clamp_true = 3.2e-6  # m/N (3.2 um/N)
    tan_delta_true = 0.045
    force_n = 4.0

    def _synth(lengths: list[float], ea: float, c_cl: float, td: float) -> list[tuple[float, float, float, float]]:
        pts = []
        for l_m in lengths:
            c_re = c_cl + l_m / ea
            c_im = (l_m / ea) * td
            c_mag = math.hypot(c_re, c_im)
            phi = math.atan2(c_im, c_re)
            pts.append((l_m, force_n, c_mag * force_n, phi))
        return pts

    res_a = identify_belt_from_two_length_rig(
        _synth([0.15, 0.35, 0.60], ea_true, c_clamp_true, tan_delta_true),
        ea_static_ref_n=16900.0,
        preload_n=15.0,
        freq_hz=50.0,
        clamp_type="bolted_toothed_plate",
    )
    assert res_a.ea_dyn_n == pytest.approx(ea_true, rel=1e-9)
    assert res_a.clamp_compliance_m_per_n == pytest.approx(c_clamp_true, rel=1e-9)
    assert res_a.loss_factor_tan_delta == pytest.approx(tan_delta_true, rel=1e-9)
    assert res_a.r_squared == pytest.approx(1.0, abs=1e-12)
    assert res_a.ea_over_static == pytest.approx(ea_true / 16900.0, rel=1e-9)
    assert res_a.outcome_class == "A_costello_clean"

    res_b = identify_belt_from_two_length_rig(
        _synth([0.15, 0.50], 21000.0, 15.0e-6, 0.03), ea_static_ref_n=16900.0
    )
    assert res_b.outcome_class == "B_clamp_dominated"

    res_c = identify_belt_from_two_length_rig(
        _synth([0.15, 0.50], 30000.0, 2.0e-6, 0.06), ea_static_ref_n=16900.0
    )
    assert res_c.outcome_class == "C_viscoelastic_stiffening"

    # CSV grouping separates distinct clamp types / preloads cleanly
    pts_1 = _synth([0.15, 0.45], 21800.0, 3.2e-6, 0.045)
    pts_2 = _synth([0.15, 0.45], 29500.0, 1.8e-6, 0.070)
    lines = ["belt_lot_id,clamp_type,preload_n,freq_hz,temp_c,gauge_len_m,force_n,disp_m,phase_rad"]
    for l_m, f_n, d_m, phi in pts_1:
        lines.append(f"gates_6mm,bolted,15,50,24,{l_m},{f_n},{d_m:.12e},{phi:.12e}")
    for l_m, f_n, d_m, phi in pts_2:
        lines.append(f"gates_6mm,wrapped,25,80,24,{l_m},{f_n},{d_m:.12e},{phi:.12e}")
    groups = identify_belt_rig_from_csv("\n".join(lines), ea_static_ref_n=16900.0)
    assert len(groups) == 2
    assert groups[0].ea_dyn_n == pytest.approx(21800.0, rel=1e-6)
    assert groups[1].ea_dyn_n == pytest.approx(29500.0, rel=1e-6)
    assert groups[1].outcome_class == "C_viscoelastic_stiffening"


def test_mass_delta_stiffness_inversion_and_4s_welch_peak() -> None:
    """Exact +50 g SDOF stiffness inversion and 4.0 s pure-NumPy Welch PSD resolve sub-Hz shifts."""
    k_true = 24000.0  # N/m (24.0 N/mm)
    m_true = 0.350  # kg (350 g)
    dm = 0.050  # kg (+50 g)
    f1 = math.sqrt(k_true / m_true) / (2.0 * math.pi)
    f2 = math.sqrt(k_true / (m_true + dm)) / (2.0 * math.pi)

    res_4s = identify_modal_stiffness_from_mass_delta(f1, f2, dm, freq_uncertainty_hz=0.25)
    assert res_4s.k_eff_n_per_m == pytest.approx(k_true, rel=1e-12)
    assert res_4s.m_eff_kg == pytest.approx(m_true, rel=1e-12)
    assert res_4s.resolvable_with_window is True

    # Same ~2.7 Hz shift is NOT 3-sigma resolvable with Klipper's 0.5 s Welch window (df = 1.5625 Hz)
    res_klipper = identify_modal_stiffness_from_mass_delta(f1, f2, dm, freq_uncertainty_hz=1.5625)
    assert res_klipper.resolvable_with_window is False
    assert res_klipper.k_eff_rel_unc_pct > 5.0 * res_4s.k_eff_rel_unc_pct

    # Pure-NumPy 4.0 s Welch PSD on a 1600 Hz damped oscillator excited by a linear chirp (like TEST_RESONANCES)
    fs = 1600.0
    dur = 20.0
    n_samp = int(fs * dur)
    t = np.arange(n_samp) / fs
    f0 = 54.25
    zeta = 0.035
    w0 = 2.0 * math.pi * f0
    # Flat-spectrum linear chirp from 15 Hz to 140 Hz convolved with the exact SDOF impulse response
    f_start, f_end = 15.0, 140.0
    chirp = np.sin(2.0 * math.pi * (f_start * t + 0.5 * ((f_end - f_start) / dur) * t * t))
    h_len = int(fs * 2.0)
    th = np.arange(h_len) / fs
    wd = w0 * math.sqrt(1.0 - zeta * zeta)
    ir = np.exp(-zeta * w0 * th) * np.sin(wd * th)
    sig = np.convolve(chirp, ir, mode="same")

    wp = compute_high_res_welch_peak(sig, fs, window_sec=4.0, f_min_hz=20.0, f_max_hz=130.0)
    assert wp.df_hz == pytest.approx(0.25, abs=1e-12)
    assert wp.n_segments >= 9
    assert abs(wp.peak_freq_hz - f0) <= 0.25
    assert wp.half_power_damping_ratio is not None
    assert wp.half_power_damping_ratio == pytest.approx(zeta, abs=0.008)


# ---------------------------------------------------------------------------
# 5. CLI & Diagnostics Surfacing
# ---------------------------------------------------------------------------


def test_cli_belt_rig_mass_delta_and_diagnose_drive_safety(tmp_path: Path) -> None:
    """CLI belt-rig-fit, mass-delta-stiffness, and diagnose_printer surface drive safety cleanly."""
    runner = CliRunner()

    csv_file = tmp_path / "rig.csv"
    csv_file.write_text(
        "clamp_type,preload_n,freq_hz,gauge_len_m,force_n,disp_m,phase_rad\n"
        "bolted,15,50,0.15,4.0,4.032e-5,0.030\n"
        "bolted,15,50,0.55,4.0,1.137e-4,0.038\n",
        encoding="utf-8",
    )
    r_rig = runner.invoke(cli_app, ["belt-rig-fit", str(csv_file), "--ea-static-n", "16900", "--json"])
    assert r_rig.exit_code == 0, r_rig.output
    rig_data = json.loads(r_rig.output)
    assert len(rig_data) == 1
    assert rig_data[0]["ea_dyn_n"] > 18000.0
    assert "outcome_class" in rig_data[0]

    r_md = runner.invoke(cli_app, ["mass-delta-stiffness", "56.0", "53.5", "50.0", "--json"])
    assert r_md.exit_code == 0, r_md.output
    md_data = json.loads(r_md.output)
    assert md_data["k_eff_n_per_mm"] > 50.0
    assert md_data["m_eff_g"] > 400.0
    assert md_data["resolvable_with_window"] is True

    # Raw Klipper ADXL CSV mode on mass-delta-stiffness (4.0 s Welch -> 0.25 Hz resolution)
    fs = 1600.0
    dur = 12.0
    t = np.arange(int(fs * dur)) / fs
    chirp = np.sin(2.0 * math.pi * (20.0 * t + 0.5 * ((110.0 - 20.0) / dur) * t * t))
    th = np.arange(int(fs * 2.0)) / fs

    def _sdof_csv(f_hz: float) -> str:
        w = 2.0 * math.pi * f_hz
        z = 0.035
        ir = np.exp(-z * w * th) * np.sin(w * math.sqrt(1.0 - z * z) * th)
        ax = np.convolve(chirp, ir, mode="same")
        rows = ["#time,accel_x,accel_y,accel_z"]
        # Subsample check not needed; 19200 rows takes ~20 ms to write/parse
        for ti, xi in zip(t, ax):
            rows.append(f"{ti:.6f},{xi:.5f},0.001,9.81")
        return "\n".join(rows) + "\n"

    k_true = 24000.0
    m_true = 0.350
    f1_true = math.sqrt(k_true / m_true) / (2.0 * math.pi)
    f2_true = math.sqrt(k_true / (m_true + 0.050)) / (2.0 * math.pi)
    base_csv_path = tmp_path / "raw_base.csv"
    added_csv_path = tmp_path / "raw_added.csv"
    base_txt = _sdof_csv(f1_true)
    added_txt = _sdof_csv(f2_true)
    base_csv_path.write_text(base_txt, encoding="utf-8")
    added_csv_path.write_text(added_txt, encoding="utf-8")

    sig_p, fs_p, ax_p = parse_raw_adxl_csv(base_txt, axis="auto")
    assert ax_p == "x"
    assert fs_p == pytest.approx(fs, rel=1e-3)
    assert len(sig_p) == len(t)

    res_csv, wp_b, wp_a, sel_ax = identify_modal_stiffness_from_adxl_csvs(
        base_txt, added_txt, 0.050, axis="auto", window_sec=4.0
    )
    assert sel_ax == "x"
    assert wp_b.df_hz == pytest.approx(0.25, abs=1e-12)
    assert abs(wp_b.peak_freq_hz - f1_true) <= 0.25
    assert abs(wp_a.peak_freq_hz - f2_true) <= 0.25
    assert res_csv.k_eff_n_per_m == pytest.approx(k_true, rel=0.15)
    assert res_csv.m_eff_kg == pytest.approx(m_true, rel=0.15)
    assert res_csv.resolvable_with_window is True

    r_csv = runner.invoke(
        cli_app,
        [
            "mass-delta-stiffness",
            "--base-csv",
            str(base_csv_path),
            "--added-csv",
            str(added_csv_path),
            "--delta-mass-g",
            "50.0",
            "--axis",
            "auto",
            "--json",
        ],
    )
    assert r_csv.exit_code == 0, r_csv.output
    csv_data = json.loads(r_csv.output)
    assert csv_data["axis"] == "x"
    assert csv_data["base_welch"]["df_hz"] == pytest.approx(0.25, abs=1e-6)
    assert csv_data["added_welch"]["peak_freq_hz"] < csv_data["base_welch"]["peak_freq_hz"]
    assert csv_data["resolvable_with_window"] is True

    # diagnose_printer exposes drive_safety and preserves compact <=45-line markdown
    diag_trident = diagnose_printer(EXAMPLES_DIR / "voron_trident_300.yaml")
    d_t = diag_trident.to_dict()
    assert d_t["drive_safety"] is not None
    assert "belt_min_slack_tension_n" in d_t["drive_safety"]
    assert "belt_worst_slack_load_share" in d_t["drive_safety"]
    assert "belt_tooth_jump_risk" in d_t["drive_safety"]
    md_t = diag_trident.to_markdown()
    assert "- Drive Safety:" in md_t
    assert len(md_t.splitlines()) <= 45

    sp_foc = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    sp_foc.kinematics.drive_type = "foc_servo"
    sp_foc.kinematics.servo_pos_bw_hz = 100.0
    sp_foc.kinematics.servo_vel_bw_hz = 450.0
    diag_foc = diagnose_printer(sp_foc)
    d_f = diag_foc.to_dict()
    assert d_f["drive_safety"]["foc_min_phase_margin_deg"] is not None
    assert d_f["drive_safety"]["foc_uncompensated_vel_lag_um"] is not None
    assert "FOC PM=" in diag_foc.to_markdown()
    assert len(diag_foc.to_markdown().splitlines()) <= 45

"""Closed-form physics & end-to-end multiphysics integration tests for capstan drives."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from printsim.engine import diagnose_printer, evaluate_printer
from printsim.fea.belt_drive_sim import BeltSimOptions, build_belt_drive_model, simulate_belt_drive
from printsim.fea.capstan import (
    capstan_bending_efficiency,
    capstan_crimp_factor,
    capstan_drum_friction_coeff,
    capstan_traction_limit_n,
    compute_capstan_reducer_metrics,
    compute_helical_drum_metrics,
    effective_drive_radius_m,
    evaluate_capstan_drive_for_spec,
    outer_wire_bending_stress_pa,
    werkmeister_slocum_capstan_stiffness_n_m,
    werkmeister_slocum_wrap_compliance_m_per_n,
    wire_rope_flexural_rigidity_nm2,
)
from printsim.fea.components import (
    belt_damping_ratio,
    belt_flexural_rigidity_nm2,
    belt_thermal_tension_delta_n,
    gerbert_tooth_mesh_stiffness_n_m,
)
from printsim.fea.mechatronics import (
    DriveControlConfig,
    build_coupled_state_space,
    compute_vfa_speed_sweep,
)
from printsim.gcode.trajectory import corner_trajectory
from printsim.geometry import build_assembly
from printsim.geometry.bom import generate_bom
from printsim.kinematics.solvers import analyze_kinematics, build_path_drive_model
from printsim.schema import BELT_CATALOG, BeltSpec, CapstanDriveSpec, PrinterSpec, is_printdb_available

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_euler_eytelwein_traction_and_clamp_relief() -> None:
    """Verify exact closed-form Euler-Eytelwein slip force F_slip = 2*T0*tanh(mu*theta/2) and V-groove 2x wedge."""
    t0 = 80.0
    mu = 0.18
    turns = 2.5
    theta = 2.0 * math.pi * turns

    f_slip, relief = capstan_traction_limit_n(t0, mu, turns, "friction_wrap")
    assert f_slip == pytest.approx(2.0 * t0 * math.tanh(0.5 * mu * theta), rel=1e-12)
    assert relief == pytest.approx(math.exp(-mu * theta), rel=1e-12)

    # More wraps strictly increases friction-wrap slip force toward unloading ceiling 2*T0
    f_more, relief_more = capstan_traction_limit_n(t0, mu, 4.5, "friction_wrap")
    assert f_more > f_slip
    assert f_more < 2.0 * t0
    assert relief_more < relief

    # Clamped/pinned capstan resists up to unloading (2*T0) while dead wraps relieve the clamp
    f_pin, relief_pin = capstan_traction_limit_n(t0, mu, turns, "clamped_pinned")
    assert f_pin == pytest.approx(2.0 * t0, rel=1e-12)
    assert relief_pin == pytest.approx(relief, rel=1e-12)

    # V-groove (60 deg included angle) doubles effective Coulomb friction via 1 / sin(30 deg)
    mu_flat = capstan_drum_friction_coeff("wire_rope", "tungsten", "aluminum_7075", "helical_grooved")
    mu_v = capstan_drum_friction_coeff("wire_rope", "tungsten", "aluminum_7075", "v_groove")
    assert mu_v == pytest.approx(2.0 * mu_flat, rel=1e-12)


def test_werkmeister_slocum_wrap_compliance_limits_and_monotonicity() -> None:
    """Verify Werkmeister & Slocum (2007) wrap-arc compliance limits as mu -> 0 and mu -> inf."""
    ea = 68_200.0
    r_eff = 0.0125
    turns = 3.5
    theta = 2.0 * math.pi * turns

    # Zero-friction limit: full wrapped length R*theta stretches freely
    c_zero = werkmeister_slocum_wrap_compliance_m_per_n(ea, r_eff, 0.0, turns)
    assert c_zero == pytest.approx((r_eff * theta) / ea, rel=1e-12)

    # High-friction exponential saturation: C_wrap -> R / (mu * EA)
    mu_hi = 0.50
    c_hi = werkmeister_slocum_wrap_compliance_m_per_n(ea, r_eff, mu_hi, turns)
    assert c_hi == pytest.approx((r_eff / (mu_hi * ea)) * (1.0 - math.exp(-mu_hi * theta)), rel=1e-12)
    assert c_hi < c_zero

    # Stiffness increases monotonically with friction and EA
    k_lo = werkmeister_slocum_capstan_stiffness_n_m(ea, r_eff, 0.10, turns)
    k_hi = werkmeister_slocum_capstan_stiffness_n_m(ea, r_eff, 0.20, turns)
    assert k_hi > k_lo > 0.0


def test_wire_rope_ei_outer_wire_stress_and_crimp_quadrature() -> None:
    """Verify Costello wire-rope EI, Drucker-Tachau outer-wire stress, and exact secant crimp integral."""
    d_w_09 = 0.00091 / 15.0
    ei_expected = 133 * (math.pi / 64.0) * (d_w_09**4) * 405.0e9 * 0.94
    assert wire_rope_flexural_rigidity_nm2(0.00091, 405.0e9, "7x19") == pytest.approx(ei_expected, rel=1e-12)

    # 7x49 1.2mm cable has finer outer wires (d/25 = 0.048 mm) than 7x19 0.91mm (d/15 = 0.0607 mm)
    sig_7x19 = outer_wire_bending_stress_pa(0.00091, 0.024, 405.0e9, "7x19")
    sig_7x49 = outer_wire_bending_stress_pa(0.00120, 0.024, 405.0e9, "7x49")
    assert sig_7x19 == pytest.approx(405.0e9 * (0.00091 / 15.0) / 0.024, rel=1e-12)
    assert sig_7x49 < sig_7x19
    assert outer_wire_bending_stress_pa(0.0012, 0.012, 120.0e9, "12_strand_braid", body_material="fiber_braid") == 0.0

    # Exact secant crimp integral matches numerical Simpson/trapezoid quadrature of 1 / c_tangent(T)
    for bm in ("wire_rope", "fiber_braid"):
        t_val = 25.0
        u = np.linspace(0.0, t_val, 4001)
        inv_c = np.array([1.0 / capstan_crimp_factor(bm, float(ti), secant=False) for ti in u])
        sec_num = t_val / float(np.trapezoid(inv_c, u))
        sec_exact = capstan_crimp_factor(bm, t_val, secant=True)
        assert sec_exact == pytest.approx(sec_num, rel=1e-5)
        assert capstan_crimp_factor(bm, 80.0) > capstan_crimp_factor(bm, 5.0)


def test_helical_drum_fleet_angle_and_translating_relief() -> None:
    """Verify exact helical axial travel, fleet angle trigger, and translating-drum zeroing."""
    drum = compute_helical_drum_metrics(
        drum_root_diam_m=0.024,
        cable_diam_m=0.00091,
        ea_n=68_200.0,
        pretension_n=90.0,
        stroke_m=0.60,
        lead_distance_m=0.08,  # Deliberately short lead to trip >2 deg fleet angle
        body_material="wire_rope",
        cable_core="tungsten",
        wire_modulus_pa=405.0e9,
        construction="7x19",
        min_pulley_diam_m=0.0228,
        groove_style="helical_grooved",
        translating_drum=False,
    )
    d_eff = 0.024 + 0.00091
    expected_dz = (0.60 / (math.pi * d_eff)) * (1.18 * 0.00091)
    expected_fleet = math.degrees(math.atan2(0.5 * expected_dz, 0.08))
    assert drum.axial_travel_m == pytest.approx(expected_dz, rel=1e-12)
    assert drum.fleet_angle_deg == pytest.approx(expected_fleet, rel=1e-12)
    assert drum.fleet_angle_deg > 2.0
    assert drum.fleet_angle_risk is True
    assert drum.bend_fatigue_risk is False

    drum_tr = compute_helical_drum_metrics(
        drum_root_diam_m=0.024,
        cable_diam_m=0.00091,
        ea_n=68_200.0,
        pretension_n=90.0,
        stroke_m=0.60,
        lead_distance_m=0.08,
        body_material="wire_rope",
        cable_core="tungsten",
        wire_modulus_pa=405.0e9,
        construction="7x19",
        min_pulley_diam_m=0.0228,
        groove_style="helical_grooved",
        translating_drum=True,
    )
    assert drum_tr.fleet_angle_deg == pytest.approx(0.0)
    assert drum_tr.fleet_angle_risk is False


def test_two_stage_capstan_reducer_ratio_stiffness_efficiency_and_fatigue() -> None:
    """Verify exact 2-stage capstan speed reducer mechanics, dual figure-8 2x stiffness, and pinion fatigue."""
    s1_entry = BELT_CATALOG["capstan_tungsten_0_6mm"]
    red_dual = compute_capstan_reducer_metrics(
        input_pinion_diam_m=0.016,
        output_drum_diam_m=0.040,
        drive_radius_m=0.012455,
        stage1_cable_type="capstan_tungsten_0_6mm",
        stage1_entry=s1_entry,
        stage1_pretension_n=120.0,
        stage1_center_distance_m=0.036,
        stage1_wrap_turns=3.5,
        stage1_dual_cable=True,
        drum_material="aluminum_7075",
        groove_style="helical_grooved",
        termination="clamped_pinned",
    )
    red_single = compute_capstan_reducer_metrics(
        input_pinion_diam_m=0.016,
        output_drum_diam_m=0.040,
        drive_radius_m=0.012455,
        stage1_cable_type="capstan_tungsten_0_6mm",
        stage1_entry=s1_entry,
        stage1_pretension_n=120.0,
        stage1_center_distance_m=0.036,
        stage1_wrap_turns=3.5,
        stage1_dual_cable=False,
        drum_material="aluminum_7075",
        groove_style="helical_grooved",
        termination="clamped_pinned",
    )
    expected_n = (0.040 + 0.00061) / (0.016 + 0.00061)
    assert red_dual.reduction_ratio == pytest.approx(expected_n, rel=1e-12)
    assert red_dual.torsional_stiffness_nm_per_rad == pytest.approx(2.0 * red_single.torsional_stiffness_nm_per_rad, rel=1e-12)
    assert red_dual.linear_stiffness_n_m == pytest.approx(2.0 * red_single.linear_stiffness_n_m, rel=1e-12)
    assert 0.96 < red_dual.efficiency < 0.995
    assert red_dual.efficiency == pytest.approx(capstan_bending_efficiency(0.00061, 0.016, 0.040, "wire_rope"))
    assert red_dual.stage1_pinion_fatigue_risk is False
    assert red_dual.backlash_um == 0.0

    # Undersized 10 mm pinion violates 15.2 mm minimum for 0.61 mm tungsten
    red_small = compute_capstan_reducer_metrics(
        input_pinion_diam_m=0.010,
        output_drum_diam_m=0.040,
        drive_radius_m=0.012455,
        stage1_cable_type="capstan_tungsten_0_6mm",
        stage1_entry=s1_entry,
        stage1_pretension_n=120.0,
        stage1_center_distance_m=0.036,
        stage1_wrap_turns=3.5,
        stage1_dual_cable=True,
        drum_material="aluminum_7075",
        groove_style="helical_grooved",
        termination="clamped_pinned",
    )
    assert red_small.stage1_pinion_fatigue_risk is True
    assert red_small.stage1_outer_wire_stress_pa > red_dual.stage1_outer_wire_stress_pa


def test_capstan_thermal_cte_and_creep_physics() -> None:
    """Negative-CTE Dyneema tightens more in a heated Al frame than 304 SS; Vectran resists hot-chamber creep."""
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "monolith_awd_dyneema_capstan_300.yaml")
    base.frame.chamber_temp_c = 62.0
    base.gantry.belt.pretension_set_temp_c = 22.0

    spec_ss = base.model_copy(deep=True)
    spec_ss.gantry.belt = BeltSpec(
        type="capstan_ss_7x19_1_2mm", core="steel", pulley_teeth=48, pretension_n=75.0, pretension_set_temp_c=22.0
    )
    spec_dyneema = base.model_copy(deep=True)
    spec_dyneema.gantry.belt = BeltSpec(
        type="capstan_dyneema_sk99_1_0mm", core="uhmwpe", pulley_teeth=32, pretension_n=75.0, pretension_set_temp_c=22.0
    )
    spec_vectran = base.model_copy(deep=True)
    spec_vectran.gantry.belt = BeltSpec(
        type="capstan_vectran_1_0mm", core="vectran", pulley_teeth=32, pretension_n=75.0, pretension_set_temp_c=22.0
    )

    # Dyneema negative CTE (-12 ppm/K) vs Al (+23.1 ppm/K) produces a far larger tension rise than 304 SS (+16.5 ppm/K)
    dt_ss = belt_thermal_tension_delta_n(spec_ss, "X")
    dt_dyn = belt_thermal_tension_delta_n(spec_dyneema, "X")
    assert dt_dyn > dt_ss > 0.0

    # SK99 creeps in a 62 C chamber; Vectran LCP (150 C rated, zero creep) does not
    k_dyn = analyze_kinematics(build_assembly(spec_dyneema))
    k_vec = analyze_kinematics(build_assembly(spec_vectran))
    assert k_dyn.belt_creep_risk is True
    assert k_vec.belt_creep_risk is False


def test_capstan_reducer_works_on_standard_gt2_belt() -> None:
    """Enabling the 2-stage capstan reducer on a standard GT2 belt scales RPM, torque, and series stiffness."""
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "monolith_awd_servo_48v_300.yaml")
    reduced = base.model_copy(deep=True)
    reduced.gantry.capstan = CapstanDriveSpec(
        reducer_enabled=True,
        input_pinion_diameter_mm=16.0,
        output_drum_diameter_mm=40.0,
        stage1_cable_type="capstan_tungsten_0_6mm",
        stage1_pretension_n=120.0,
        stage1_center_distance_mm=36.0,
        stage1_dual_cable=True,
    )

    k_base = analyze_kinematics(build_assembly(base))
    k_red = analyze_kinematics(build_assembly(reduced))
    assert k_base.capstan is None
    assert k_red.capstan is not None
    assert k_red.capstan["reducer_enabled"] is True
    assert k_red.capstan["is_capstan_media"] is False

    ratio = k_red.capstan["reduction_ratio"]
    assert ratio == pytest.approx((40.0 + 0.61) / (16.0 + 0.61), rel=1e-3)
    assert k_red.max_motor_rpm == pytest.approx(k_base.max_motor_rpm * ratio, rel=1e-3)
    assert effective_drive_radius_m(reduced, "X") == pytest.approx(
        effective_drive_radius_m(base, "X") / ratio, rel=1e-4
    )
    # Series stage-1 compliance lowers pure belt-subsystem stiffness slightly while raising motor torque capacity
    assert k_red.belt_stiffness_n_per_mm < k_base.belt_stiffness_n_per_mm
    assert k_red.capstan["reducer"]["backlash_um"] == 0.0


def test_capstan_presets_end_to_end_evaluation_bom_mechatronics_and_belt_sim() -> None:
    """Full end-to-end verification of Tungsten & Dyneema capstan AWD presets across all PrintSim solvers."""
    for fname in ("monolith_awd_tungsten_capstan_300.yaml", "monolith_awd_dyneema_capstan_300.yaml"):
        spec = PrinterSpec.from_yaml(EXAMPLES_DIR / fname)
        rep = evaluate_printer(spec)
        kin = rep.kinematics
        assert kin.capstan is not None
        assert kin.capstan["active"] is True
        assert kin.capstan["is_capstan_media"] is True
        assert kin.capstan["reducer_enabled"] is True
        assert kin.belt_tooth_jump_risk is False
        assert kin.belt_bend_fatigue_risk is False
        assert kin.capstan["drum"]["fleet_angle_risk"] is False
        assert kin.capstan["reducer"]["stage1_pinion_fatigue_risk"] is False
        assert kin.vfa_belt_tooth_speed_range_mm_s == []
        assert rep.modal_fea.shaper_x is not None and rep.modal_fea.shaper_x.effective_freq_hz > 140.0
        assert rep.modal_fea.shaper_y is not None and rep.modal_fea.shaper_y.effective_freq_hz > 100.0

        # 3D viewport payload includes backend-driven capstan_visual metadata
        bp = rep.to_dict()["geometry"].get("belt_paths")
        assert isinstance(bp, dict)
        cv = bp.get("capstan_visual")
        assert isinstance(cv, dict)
        assert cv["reducer_enabled"] is True
        assert cv["media_kind"] in ("wire_rope", "fiber_braid")

        # BOM includes capstan cable, CNC drive drums, and 2-stage reducer kits
        asm = build_assembly(spec)
        from printsim.geometry.belt_path import corexy_belt_layout, evaluate_chain

        layout = corexy_belt_layout(asm)
        for ch in layout.chains:
            lengths = [
                evaluate_chain(ch, dx, dy).path_length_m
                for dx in (-0.12, 0.0, 0.12)
                for dy in (-0.12, 0.0, 0.12)
            ]
            assert (max(lengths) - min(lengths)) * 1e3 < 0.05

        bom = generate_bom(asm)
        skus = {item.sku for item in bom.items}
        assert "MOT-CAPSTAN-XY" in skus
        assert "MOT-DRUM-DRV" in skus
        assert "MOT-CAP-RED" in skus
        assert "MOT-CAP-S1CABLE" in skus

        # Path drive model + VFA spectrum + time-domain belt simulator work cleanly
        pdm = build_path_drive_model(asm)
        res_pm = pdm.evaluate_point(600.0, 40_000.0, (1.0, 0.0), (150.0, 150.0))
        assert res_pm.belt_tooth_jump_risk is False
        assert math.isfinite(res_pm.torque_margin) and res_pm.torque_margin > 1.0

        diag = diagnose_printer(spec)
        assert "Capstan:" in diag.to_markdown()

    # Run coupled mechatronics + VFA + time-domain belt simulator on tungsten capstan preset
    spec_w = PrinterSpec.from_yaml(EXAMPLES_DIR / "monolith_awd_tungsten_capstan_300.yaml")
    rep_w = evaluate_printer(spec_w)
    asm_w = build_assembly(spec_w)
    cfg = DriveControlConfig(drive_type="foc_servo", servo_vel_bw_hz=500.0, servo_pos_bw_hz=100.0)
    mech = build_coupled_state_space(asm_w, rep_w.modal_fea, drive_cfg=cfg)
    assert mech.state_dim > 0
    vfa = compute_vfa_speed_sweep(asm_w, rep_w.modal_fea, drive_cfg=cfg)
    assert max(vfa.belt_mesh_ripple_um) == pytest.approx(0.0)

    bmodel = build_belt_drive_model(asm_w, BeltSimOptions(lumped=True, fast_preview=True))
    traj = corner_trajectory(
        spec_w.kinematics, (130.0, 130.0), leg_mm=20.0, speed_mm_s=300.0, accel_mm_s2=25_000.0, dt_s=5e-4, settle_s=0.04
    )
    bsim = simulate_belt_drive(asm_w, traj, model=bmodel)
    assert bsim.t_s.size > 10
    assert np.all(np.isfinite(bsim.xy_m))
    assert np.all(np.isfinite(bsim.tension_n))


def test_friction_wrap_slip_risk_and_printdb_hydration() -> None:
    """Verify friction-wrap slip triggers on slick Dyneema with too few wraps, and PrintDB hydrates all 8 cables."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "monolith_awd_dyneema_capstan_300.yaml")
    spec.gantry.capstan.termination = "friction_wrap"
    spec.gantry.capstan.wrap_turns = 0.75  # Slick mu=0.11 over 0.75 turns -> F_slip ~ 38 N < 45 N corner load
    spec.gantry.capstan.reducer_enabled = False
    spec.kinematics.max_accel_mm_s2 = 120_000.0

    rep = evaluate_printer(spec)
    assert rep.kinematics.capstan is not None
    assert rep.kinematics.capstan["traction_slip_risk"] is True
    assert rep.kinematics.belt_slip_risk is True
    assert any("Friction-wrapped capstan traction slip risk" in d for d in rep.diagnostics)

    # All 8 new capstan cables exist in BELT_CATALOG and have valid physics & PrintDB IDs
    expected_ids = (
        "capstan_ss_7x19_0_8mm",
        "capstan_ss_7x19_1_2mm",
        "capstan_tungsten_0_6mm",
        "capstan_tungsten_0_9mm",
        "capstan_tungsten_1_2mm",
        "capstan_dyneema_sk99_1_0mm",
        "capstan_dyneema_dm20_1_2mm",
        "capstan_vectran_1_0mm",
    )
    printdb_available = is_printdb_available()
    for cid in expected_ids:
        entry = BELT_CATALOG[cid]
        if printdb_available:
            assert entry.get("printdb_id", "").startswith("components/belts/")
        b = BeltSpec(type=cid, pretension_n=60.0)
        assert b.is_capstan_media is True
        assert belt_flexural_rigidity_nm2(b, 40.0) > 0.0
        assert belt_damping_ratio(b, 40.0) > 0.01
        assert gerbert_tooth_mesh_stiffness_n_m(b, b.stiffness_ea_n, 40.0) > 1.0e5

    # Default Voron Trident has capstan=None (zero regression on standard timing belts)
    trident = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    assert evaluate_capstan_drive_for_spec(trident, "X") is None

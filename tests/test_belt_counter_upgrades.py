"""Tests for bolt-on belt-counter hardware upgrades (Smart Idler, Load-Cell Tensioner, Linear Encoders, Den Hartog TMD)."""

from __future__ import annotations

import math

from printsim.engine.evaluator import evaluate_printer
from printsim.fea.kalico_features import tmd_den_hartog_delta_zeta
from printsim.geometry.bom import generate_bom
from printsim.geometry.builder import build_assembly
from printsim.schema import PrinterSpec


def test_den_hartog_tmd_closed_form_and_monotonic() -> None:
    assert tmd_den_hartog_delta_zeta(0.0, 0.5) == 0.0
    mu = 0.030 / 0.500
    expected = 0.5 * math.sqrt(mu / (2.0 + mu)) * 0.70
    assert abs(tmd_den_hartog_delta_zeta(30.0, 0.5) - expected) < 1e-9
    assert tmd_den_hartog_delta_zeta(40.0, 0.5) > tmd_den_hartog_delta_zeta(20.0, 0.5) > 0.0


def test_smart_idler_encoder_tightens_map_and_raises_kalico_accel() -> None:
    base = PrinterSpec.from_yaml("examples/voron_trident_300.yaml")
    base.kinematics.belt_freq_map = True
    base.kinematics.belt_freq_map_residual_spread_pct = 3.0

    with_idler = base.model_copy(deep=True)
    with_idler.gantry.smart_idler_encoder = True

    # Zero moving mass added on CoreXY
    asm_base = build_assembly(base)
    asm_idler = build_assembly(with_idler)
    assert abs(asm_idler.x_moving_mass_kg - asm_base.x_moving_mass_kg) < 1e-9
    assert abs(asm_idler.y_moving_mass_kg - asm_base.y_moving_mass_kg) < 1e-9

    rep_base = evaluate_printer(base)
    rep_idler = evaluate_printer(with_idler)
    assert rep_idler.kalico_usable_accel["inputs"]["belt_freq_map_residual_spread_pct"] == 1.5
    assert (
        rep_idler.kalico_usable_accel["x"]["usable_accel_expected_mm_s2"]
        > rep_base.kalico_usable_accel["x"]["usable_accel_expected_mm_s2"]
    )
    assert any(f["id"] == "smart_idler_encoder" for f in rep_idler.kalico_usable_accel["x"]["flags"])

    bom_2wd = generate_bom(with_idler)
    assert any(item.sku == "GNT-SMART-IDLER-ENC" for item in bom_2wd.items)

    # On 4-motor AWD FOC, all 4 corners already have rotary encoders -> no extra idler BOM cost
    awd_foc = PrinterSpec.from_yaml("examples/voron_monolith_awd.yaml")
    awd_foc.kinematics.drive_type = "foc_servo"
    awd_foc.gantry.smart_idler_encoder = True
    bom_awd_foc = generate_bom(awd_foc)
    assert not any(item.sku == "GNT-SMART-IDLER-ENC" for item in bom_awd_foc.items)


def test_load_cell_tensioner_eliminates_ab_mismatch_and_adds_bom() -> None:
    spec = PrinterSpec.from_yaml("examples/voron_trident_300.yaml")
    spec.gantry.belt.tension_mismatch_pct = 25.0
    assert spec.effective_belt_tension_mismatch_pct == 25.0

    fixed = spec.model_copy(deep=True)
    fixed.gantry.load_cell_tensioner = True
    fixed.kinematics.belt_freq_map = True
    assert fixed.effective_belt_tension_mismatch_pct == 1.0

    rep_fixed = evaluate_printer(fixed)
    assert rep_fixed.kalico_usable_accel["inputs"]["belt_freq_map_residual_spread_pct"] == 2.0
    assert any(f["id"] == "load_cell_tensioner" for f in rep_fixed.kalico_usable_accel["x"]["flags"])
    assert any(item.sku == "GNT-LOADCELL-TENS" for item in generate_bom(fixed).items)


def test_linear_axis_encoders_mass_and_arch_map_caps() -> None:
    # CoreXY: +20 g per axis, <=2.0% calibration map cap
    cxy = PrinterSpec.from_yaml("examples/voron_trident_300.yaml")
    cxy.kinematics.belt_freq_map = True
    asm_cxy_0 = build_assembly(cxy)
    cxy_lin = cxy.model_copy(deep=True)
    cxy_lin.gantry.linear_axis_encoders = True
    asm_cxy_1 = build_assembly(cxy_lin)
    assert abs((asm_cxy_1.x_moving_mass_kg - asm_cxy_0.x_moving_mass_kg) - 0.020) < 1e-6
    assert abs((asm_cxy_1.y_moving_mass_kg - asm_cxy_0.y_moving_mass_kg) - 0.040) < 1e-6
    rep_cxy = evaluate_printer(cxy_lin)
    assert rep_cxy.kalico_usable_accel["inputs"]["belt_freq_map_residual_spread_pct"] == 2.0

    # Box Cartesian + FOC: <=1.2% dual-loop map cap
    bc = PrinterSpec.from_yaml("examples/box_cartesian_renocart.yaml")
    bc.kinematics.drive_type = "foc_servo"
    bc.kinematics.foc_ff_source = "host_table"
    bc.kinematics.belt_freq_map = True
    bc.gantry.linear_axis_encoders = True
    rep_bc = evaluate_printer(bc)
    assert rep_bc.kalico_usable_accel["inputs"]["belt_freq_map_residual_spread_pct"] == 1.2
    assert any(item.sku == "GNT-LIN-ENC-XY" for item in generate_bom(bc).items)


def test_bolt_on_tmd_damps_belt_mode_and_unlocks_second_mode() -> None:
    base = PrinterSpec.from_yaml("examples/voron_monolith_awd.yaml")
    base.kinematics.drive_type = "foc_servo"
    base.kinematics.foc_ff_source = "host_table"
    base.kinematics.belt_freq_map = True

    # 1) Belt-mode TMD adds moving mass and raises primary belt damping ratio
    tmd_belt = base.model_copy(deep=True)
    tmd_belt.toolhead.tmd_mass_g = 30.0
    tmd_belt.toolhead.tmd_target = "belt_mode"
    asm_0 = build_assembly(base)
    asm_b = build_assembly(tmd_belt)
    assert abs((asm_b.x_moving_mass_kg - asm_0.x_moving_mass_kg) - 0.030) < 1e-6

    rep_0 = evaluate_printer(base)
    rep_b = evaluate_printer(tmd_belt)
    assert rep_b.modal_fea.shaper_graph_x.damping_ratio > rep_0.modal_fea.shaper_graph_x.damping_ratio

    # 2) Second-mode TMD attenuates Monolith X's 261 Hz Toolhead Pitch Whip and unlocks Kalico fine-detail accel
    tmd_2nd = base.model_copy(deep=True)
    tmd_2nd.toolhead.tmd_mass_g = 30.0
    tmd_2nd.toolhead.tmd_target = "second_mode"
    rep_2nd = evaluate_printer(tmd_2nd)
    x0 = rep_0.kalico_usable_accel["x"]
    x2 = rep_2nd.kalico_usable_accel["x"]
    assert x2["second_mode_fine_detail"]["share"] < x0["second_mode_fine_detail"]["share"] * 0.5
    assert x2["usable_accel_expected_mm_s2"] > x0["usable_accel_expected_mm_s2"]
    assert any(f["id"] == "tmd_second_mode" for f in x2["flags"])
    assert any(item.sku == "TH-TMD-FLEXURE" for item in generate_bom(tmd_2nd).items)

"""Explicit bolted-joint gantry and Z brackets (pitfalls §1I): the factor hook and the baked assets."""

from __future__ import annotations

import numpy as np
import pytest

from printsim.cad_assets.registry import (
    gantry_bracket_polymer_knockdown,
    is_explicit_joint_asset,
    lumped_bolted_joint_factor,
    xy_joint_needs_lumped_bolted_seams,
)
from printsim.schema.materials import get_material

# ---------------------------------------------------------------------------
# The hook: which lumped factors an explicit bake replaces and which it keeps
# ---------------------------------------------------------------------------

FUSED_ABS = {"reference_material_id": "abs_printed", "is_fdm_anisotropic": True}
EXPLICIT_ABS = {**FUSED_ABS, "joint_model": "explicit"}
EXPLICIT_AL = {"reference_material_id": "aluminum_6061_t6", "joint_model": "explicit"}


def test_explicit_joint_model_is_read_from_the_manifest() -> None:
    assert is_explicit_joint_asset(EXPLICIT_ABS)
    assert not is_explicit_joint_asset(FUSED_ABS)
    assert not is_explicit_joint_asset(None)
    assert not xy_joint_needs_lumped_bolted_seams(EXPLICIT_ABS)
    assert xy_joint_needs_lumped_bolted_seams(FUSED_ABS)


def test_bolted_seam_factor_is_relative_to_the_bake_on_explicit_assets() -> None:
    slm = get_material("slm_aluminum").bolted_joint_stiffness_factor
    assert slm < 1.0
    # fused bake: the material's lumped factor, unchanged
    assert lumped_bolted_joint_factor("slm_aluminum", FUSED_ABS) == pytest.approx(slm)
    # explicit bake keeping its reference material: the contact is in the bake, nothing to add
    assert lumped_bolted_joint_factor("abs_printed", EXPLICIT_ABS) == 1.0
    assert lumped_bolted_joint_factor("aluminum_6061_t6", EXPLICIT_AL) == 1.0
    # explicit CNC bake re-specified as as-sintered SLM: only the change in mating-face contact
    assert lumped_bolted_joint_factor("slm_aluminum", EXPLICIT_AL) == pytest.approx(slm)


@pytest.mark.parametrize("temp_c", [25.0, 60.0, 80.0])
def test_explicit_bake_drops_infill_and_layer_factors_but_keeps_moisture_and_creep(temp_c: float) -> None:
    kd_x = gantry_bracket_polymer_knockdown(
        "abs_printed", temp_c, reference_is_fdm=False, reference_material_id="abs_printed", explicit_joints=True
    )
    # infill and layer direction are in the bake: no factor for the reference filament
    assert kd_x["fdm_anisotropy_infill_factor"] == pytest.approx(1.0)
    # moisture and sustained-load creep are not modelled by the bake and stay
    kd_fused = gantry_bracket_polymer_knockdown("abs_printed", temp_c, reference_is_fdm=False)
    assert kd_x["moisture_conditioning_factor"] == kd_fused["moisture_conditioning_factor"] < 1.0
    assert kd_x["hdt_creep_factor"] == kd_fused["hdt_creep_factor"]
    assert kd_x["total_stiffness_factor"] == pytest.approx(
        kd_x["moisture_conditioning_factor"] * kd_x["hdt_creep_factor"], rel=1e-3
    )
    # the fused non-FDM path still applies the infill/shell knockdown
    assert kd_fused["fdm_anisotropy_infill_factor"] < 0.9
    assert kd_x["hdt_creep_factor"] <= 1.0
    if temp_c > 60.0:
        assert kd_x["hdt_creep_factor"] < 1.0


def test_explicit_bake_rescales_only_the_filament_anisotropy_change() -> None:
    kd = gantry_bracket_polymer_knockdown(
        "pa12_cf_printed", 25.0, reference_material_id="abs_printed", explicit_joints=True
    )
    kd_ref = gantry_bracket_polymer_knockdown(
        "pa12_cf_printed", 25.0, reference_is_fdm=True, reference_material_id="abs_printed"
    )
    assert kd["fdm_anisotropy_infill_factor"] == kd_ref["fdm_anisotropy_infill_factor"] < 1.0
    # a metal reference has no print structure in it: a printed filament keeps the full knockdown
    kd_metal = gantry_bracket_polymer_knockdown(
        "abs_printed", 25.0, reference_material_id="aluminum_6061_t6", explicit_joints=True
    )
    kd_fused = gantry_bracket_polymer_knockdown("abs_printed", 25.0, reference_is_fdm=False)
    assert kd_metal == kd_fused


def test_xy_joint_assembly_skips_lumped_seams_for_explicit_bakes() -> None:
    from printsim.geometry._builder_gantry import _assemble_xy_joint_with_bolted_seams
    from printsim.schema import PrinterSpec

    spec = PrinterSpec.from_yaml("examples/corexy_voron_style.yaml")
    c_body = np.diag([1e-6, 2e-6, 3e-6, 1e-2, 2e-2, 3e-2])
    dp = np.array([0.045, 0.014, 0.020])
    _, info_fused = _assemble_xy_joint_with_bolted_seams(c_body, dp, spec)
    _, info_x = _assemble_xy_joint_with_bolted_seams(c_body, dp, spec, include_bolted_seams=False)
    assert info_x["kx_n_per_mm"] == pytest.approx(1e-3 / 1e-6, rel=1e-6)
    assert info_x["ky_n_per_mm"] == pytest.approx(1e-3 / 2e-6, rel=1e-6)
    for ax in ("kx_n_per_mm", "ky_n_per_mm", "kz_n_per_mm"):
        assert info_fused[ax] < info_x[ax]


# ---------------------------------------------------------------------------
# The baked explicit-joint gantry and Z brackets
# ---------------------------------------------------------------------------

# (asset id, screws into port 0, screws into port 1): the real count read from the CAD
EXPLICIT_GANTRY = [
    ("voron_trident_z_mount_left", 4, 4),  # 2x M5 frame + 2x M3 cover into the frame | 4x M3 motor
    ("voron_trident_z_mount_right", 4, 4),
    ("voron_trident_z_mount_rear", 4, 4),
    ("voron_trident_z_mount", 4, 4),  # legacy alias of the left station
    ("voron_stock_xy_left", 4, 3),  # 4x M3 into the MGN9H | 3x M5 into X-beam T-nuts
    ("voron_stock_xy_right", 4, 3),
    ("voron_stock_rear_left", 8, 4),  # 8x M5 into frame T-nuts | 4x M3 into the motor
    ("voron_stock_rear_right", 8, 4),
]
MIRROR_PAIRS = [
    ("voron_trident_z_mount_left", "voron_trident_z_mount_right"),
    ("voron_stock_xy_left", "voron_stock_xy_right"),
    ("voron_stock_rear_left", "voron_stock_rear_right"),
]


@pytest.mark.parametrize(("asset_id", "n_port0", "n_port1"), EXPLICIT_GANTRY)
def test_explicit_gantry_brackets_tie_both_ports_through_their_cad_screws(asset_id: str, n_port0: int, n_port1: int) -> None:
    from printsim.cad_assets.registry import get_hardware_asset_manifest, load_superelement

    m = get_hardware_asset_manifest("gantry_brackets", asset_id)
    assert m is not None and m.get("joint_model") == "explicit"
    assert not m.get("is_unibody") and not m.get("multi_piece_bolted")
    rep = m["explicit_joint_report"]
    ends = [(j.get("shank") or {}).get("to") for j in rep["joints"] if "skipped" not in j]
    # at least four screws, or the real count where the part has fewer (pitfalls 1I item 7)
    assert ends.count("port0") == n_port0 and ends.count("port1") == n_port1, asset_id
    assert min(n_port0, n_port1) >= 3
    assert rep["screws_per_port"] == {"port0": n_port0, "port1": n_port1}
    assert not rep["floating_bodies_excluded_from_stiffness"]
    # Voron's published print settings, and every printed body oriented from Voron's own STL
    ps = m["print_settings"]
    assert (ps["walls"], ps["top_bottom_layers"], ps["infill_fraction"]) == (4, 5, 0.4)
    assert m["print_orientation"]
    for name, o in m["print_orientation"].items():
        assert o["registration_mean_mm"] < 0.5, (asset_id, name, o)
        assert abs(o["stl_volume_mm3"] - o["step_volume_mm3"]) < 0.05 * o["step_volume_mm3"]

    se = load_superelement("gantry_brackets", asset_id)
    assert se is not None and se.manifest["rigid_body_max_freq_hz"] < 0.05
    rec = se.subpart_recovery
    assert rec is not None and "bolted_joints" in rec.names
    # the sub-parts, joints included, carry all of the boundary stiffness
    K = se.K_cb[:12, :12]
    np.testing.assert_allclose(rec.K_bb.sum(axis=0), K, rtol=1e-6, atol=1e-6 * np.abs(K).max())
    share = {n: float(np.trace(k)) for n, k in zip(rec.names, rec.K_bb)}
    assert share["bolted_joints"] > 0.02 * sum(share.values())


@pytest.mark.parametrize(("left", "right"), MIRROR_PAIRS)
def test_explicit_gantry_mirror_pairs_match(left: str, right: str) -> None:
    from printsim.cad_assets.registry import get_hardware_asset_manifest

    ml = get_hardware_asset_manifest("gantry_brackets", left)
    mr = get_hardware_asset_manifest("gantry_brackets", right)
    for p in ("port0_mm", "port1_mm"):
        assert ml[p][0] == pytest.approx(-mr[p][0]) and ml[p][1:] == pytest.approx(mr[p][1:])
    assert ml["mass_kg"] == pytest.approx(mr["mass_kg"], rel=0.03)
    for ax in ("kx", "ky", "kz"):
        assert ml["port_stiffness_n_per_mm"][ax] == pytest.approx(mr["port_stiffness_n_per_mm"][ax], rel=0.08)
    # The Voron right XY joint's upper is 4 % smaller than the left (cable-bridge cut-outs), which
    # shows most in yaw; the other pairs are mirror parts.
    tol = 0.20 if "xy" in left else 0.05
    for ax in ("krx", "kry", "krz"):
        assert ml["port_rot_stiffness_nm_per_rad"][ax] == pytest.approx(mr["port_rot_stiffness_nm_per_rad"][ax], rel=tol)


def test_loader_applies_no_infill_factor_to_explicit_abs_brackets() -> None:
    from printsim.cad_assets.registry import load_superelement

    se = load_superelement("gantry_brackets", "voron_stock_xy_left", material_id="abs_printed", chamber_temp_c=25.0)
    kd = se.manifest["polymer_knockdown_applied"]
    assert kd["fdm_anisotropy_infill_factor"] == pytest.approx(1.0)
    assert se.stiffness_scale_applied == pytest.approx(kd["total_stiffness_factor"], rel=1e-9)


def test_builder_puts_no_lumped_seams_on_explicit_xy_joints() -> None:
    from printsim.engine import evaluate_printer
    from printsim.schema import PrinterSpec

    spec = PrinterSpec.from_yaml("examples/voron_trident_300.yaml")
    rep = evaluate_printer(spec, include_advanced_analysis=False)
    xy = [se for se in rep.assembly.superelements if se.asset_id == "voron_stock_xy_left"]
    assert xy
    m = xy[0].manifest
    # with no pads in series the effective stiffness is the bake's own (times the moisture/creep scale)
    eff = m["effective_bolted_stiffness_n_per_mm"]["kx_n_per_mm"]
    assert eff == pytest.approx(m["port_stiffness_n_per_mm"]["kx"], rel=0.02)

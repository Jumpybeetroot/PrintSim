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

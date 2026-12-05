"""Tests for frame-to-panel structural spacers, cranked-down soft gaskets, continuous strips & bolt standoffs."""

from __future__ import annotations

import math

import numpy as np
import pytest

from printsim.engine import evaluate_printer
from printsim.fea.modal_damping import classify_elements, strain_energy_damping
from printsim.fea.shell_mitc4 import bolted_panel_spacer_mechanics, clip_gasket_stiffness_per_m
from printsim.geometry import build_assembly
from printsim.geometry._builder_panels import bolted_flange_rot_stiffness_per_m, panel_mechanical_properties
from printsim.geometry.bom import generate_bom
from printsim.schema import (
    MATERIAL_CATALOG,
    PANEL_SPACER_GASKET_MATERIAL_IDS,
    PANEL_SPACER_RIGID_MATERIAL_IDS,
    PrinterSpec,
    get_material,
    get_profile,
)
from printsim.schema.overrides import build_model_confidence_audit
from printsim.thermal.chamber import simulate_chamber_and_cpap


def _base_corexy_spec(
    *,
    enclosed: bool = True,
    mounting: str = "bolted_structural",
    panel_material: str = "aluminum_5052_sheet",
    panel_thickness_mm: float = 3.0,
    spacer_mode: str = "none",
    spacer_material: str = "epdm_foam_gasket",
    spacer_thickness_mm: float = 3.0,
    gasket_compression: float = 0.50,
    chamber_temp_c: float = 25.0,
) -> PrinterSpec:
    return PrinterSpec.model_validate(
        {
            "name": "Panel Spacer Test CoreXY",
            "architecture": "corexy",
            "frame": {
                "width_mm": 460.0,
                "depth_mm": 460.0,
                "height_mm": 500.0,
                "profile": "extrusion_2020",
                "material": "aluminum_6063_t5",
                "enclosed_panels": enclosed,
                "panel_mounting": mounting,
                "panel_material": panel_material,
                "panel_thickness_mm": panel_thickness_mm,
                "panel_spacer_mode": spacer_mode,
                "panel_spacer_material": spacer_material,
                "panel_spacer_thickness_mm": spacer_thickness_mm,
                "panel_gasket_compression": gasket_compression,
                "chamber_temp_c": chamber_temp_c,
                "top_panel": True,
                "bolt_panels_to_gantry": True,
            },
        }
    )


def test_spacer_material_catalog_and_exports() -> None:
    expected_new = (
        "g10_fr4",
        "acetal_pom",
        "epdm_foam_gasket",
        "pu_foam_gasket",
        "silicone_gasket",
        "rubberized_cork_gasket",
    )
    for mid in expected_new:
        assert mid in MATERIAL_CATALOG, f"Missing material {mid}"
        mat = get_material(mid)
        assert mat.youngs_modulus_pa > 0.0
        assert mat.density_kg_m3 > 0.0
        assert mat.color_hex.startswith("#")

    assert MATERIAL_CATALOG["g10_fr4"].e3_ratio == pytest.approx(0.425)
    assert set(PANEL_SPACER_GASKET_MATERIAL_IDS) == {
        "epdm_foam_gasket",
        "pu_foam_gasket",
        "silicone_gasket",
        "rubberized_cork_gasket",
    }
    for mid in PANEL_SPACER_RIGID_MATERIAL_IDS:
        assert mid in MATERIAL_CATALOG


def test_none_mode_is_bit_identical_to_default() -> None:
    spec_default = PrinterSpec.model_validate(
        {
            "name": "Default",
            "architecture": "corexy",
            "frame": {
                "enclosed_panels": True,
                "panel_mounting": "bolted_structural",
                "panel_material": "acm_dibond",
                "panel_thickness_mm": 3.0,
            },
        }
    )
    spec_explicit = spec_default.model_copy(
        update={
            "frame": spec_default.frame.model_copy(
                update={
                    "panel_spacer_mode": "none",
                    "panel_spacer_material": "g10_fr4",
                    "panel_spacer_thickness_mm": 6.0,
                }
            )
        }
    )
    assert spec_default.frame.effective_panel_spacer_mode == "none"
    assert spec_explicit.frame.effective_panel_spacer_mode == "none"

    res_def = evaluate_printer(spec_default)
    res_exp = evaluate_printer(spec_explicit)
    assert res_def.static_fea.toolhead_stiffness_x_n_per_mm == res_exp.static_fea.toolhead_stiffness_x_n_per_mm
    assert res_def.static_fea.toolhead_stiffness_y_n_per_mm == res_exp.static_fea.toolhead_stiffness_y_n_per_mm
    assert res_def.modal_fea.shaper_x is not None and res_exp.modal_fea.shaper_x is not None
    assert res_def.modal_fea.shaper_y is not None and res_exp.modal_fea.shaper_y is not None
    assert res_def.modal_fea.shaper_x.effective_freq_hz == res_exp.modal_fea.shaper_x.effective_freq_hz
    assert res_def.modal_fea.shaper_y.effective_freq_hz == res_exp.modal_fea.shaper_y.effective_freq_hz
    assert res_def.modal_fea.frame_damping_ratio == res_exp.modal_fea.frame_damping_ratio

    # Non-bolted panel mounting ignores spacer_mode
    spec_clip = _base_corexy_spec(mounting="clip_enclosure", spacer_mode="soft_gasket")
    assert spec_clip.frame.effective_panel_spacer_mode == "none"


def test_unit_mechanics_stiffness_ordering_and_monotonicity() -> None:
    pmat = get_material("aluminum_5052_sheet")
    props = panel_mechanical_properties(pmat, 0.003, 0.46, 0.50, "bolted_structural", bolted_to_gantry=True)
    n_edge = max(3.0, round(0.46 / 0.085) + 1.0)
    k_sh_flush = (n_edge * (props["k_mount_n_m"] / (0.5 * n_edge * 1.35))) / 0.46
    k_n_flush = max(1.0e6, 2.0 * k_sh_flush)
    k_rot_flush = bolted_flange_rot_stiffness_per_m(props["flexural_d_nm"], 0.003, 0.020, 1.0)

    def _run(mode: str, mid: str, t_mm: float = 3.0, comp: float = 0.50) -> dict:
        return bolted_panel_spacer_mechanics(
            spacer_mode=mode,
            spacer_mat=get_material(mid),
            spacer_thickness_m=t_mm * 1e-3,
            gasket_compression=comp,
            frame_width_m=0.020,
            panel_t_m=0.003,
            panel_flexural_d_nm=props["flexural_d_nm"],
            panel_clamp_eff=1.0,
            k_shear_flush_per_m=k_sh_flush,
            k_normal_flush_per_m=k_n_flush,
            k_rot_flush_per_m=k_rot_flush,
            chamber_temp_c=25.0,
        )

    flush = _run("none", "aluminum_6061_t6")
    c_alu = _run("continuous_strip", "aluminum_6061_t6")
    c_g10 = _run("continuous_strip", "g10_fr4")
    so_alu = _run("bolt_standoffs", "aluminum_6061_t6")
    so_g10 = _run("bolt_standoffs", "g10_fr4")
    g_cork = _run("soft_gasket", "rubberized_cork_gasket")
    g_sil = _run("soft_gasket", "silicone_gasket")
    g_epdm = _run("soft_gasket", "epdm_foam_gasket")
    g_pu = _run("soft_gasket", "pu_foam_gasket")
    clip = clip_gasket_stiffness_per_m(frame_width_m=0.020, chamber_temp_c=25.0)

    # Strict shear stiffness hierarchy
    assert flush["k_shear_per_m"] >= c_alu["k_shear_per_m"]
    assert c_alu["k_shear_per_m"] > c_g10["k_shear_per_m"]
    assert c_g10["k_shear_per_m"] > so_alu["k_shear_per_m"]
    assert so_alu["k_shear_per_m"] > so_g10["k_shear_per_m"]
    assert so_g10["k_shear_per_m"] > g_cork["k_shear_per_m"]
    assert g_cork["k_shear_per_m"] > g_sil["k_shear_per_m"]
    assert g_sil["k_shear_per_m"] > g_epdm["k_shear_per_m"]
    assert g_epdm["k_shear_per_m"] > g_pu["k_shear_per_m"]
    assert g_pu["k_shear_per_m"] > clip["k_shear_per_m"]

    # Adding any spacer or soft gasket must NEVER stiffen edge rotation above flush bolted contact
    for sp_res in (c_alu, c_g10, so_alu, so_g10, g_cork, g_sil, g_epdm, g_pu):
        assert 0.0 < sp_res["k_rot_per_m"] <= flush["k_rot_per_m"] + 1e-9

    # Verify soft_gasket rotational stiffness never exceeds flush on low-preload ACM / PMMA either
    acm = get_material("acm_dibond")
    acm_props = panel_mechanical_properties(acm, 0.003, 0.46, 0.50, "bolted_structural", bolted_to_gantry=True)
    acm_k_sh = (n_edge * (acm_props["k_mount_n_m"] / (0.5 * n_edge * 1.35))) / 0.46
    acm_k_rot = bolted_flange_rot_stiffness_per_m(acm_props["flexural_d_nm"], 0.003, 0.020, 0.20)
    for gmat in PANEL_SPACER_GASKET_MATERIAL_IDS:
        g_acm = bolted_panel_spacer_mechanics(
            spacer_mode="soft_gasket",
            spacer_mat=get_material(gmat),
            spacer_thickness_m=0.003,
            gasket_compression=0.50,
            frame_width_m=0.020,
            panel_t_m=0.003,
            panel_flexural_d_nm=acm_props["flexural_d_nm"],
            panel_clamp_eff=0.20,
            k_shear_flush_per_m=acm_k_sh,
            k_normal_flush_per_m=2.0 * acm_k_sh,
            k_rot_flush_per_m=acm_k_rot,
            chamber_temp_c=25.0,
        )
        assert 0.0 < g_acm["k_rot_per_m"] < acm_k_rot

    # Viscoelastic loss factors match spec; rigid spacers stay strictly below soft gaskets
    assert g_pu["loss_factor_override"] == pytest.approx(0.34)
    assert g_epdm["loss_factor_override"] == pytest.approx(0.30)
    assert g_cork["loss_factor_override"] == pytest.approx(0.26)
    assert g_sil["loss_factor_override"] == pytest.approx(0.22)
    assert flush["loss_factor_override"] is None  # classified as panel_bolted_flush (0.13)
    for rigid_res in (c_alu, c_g10, so_alu, so_g10):
        eta_r = rigid_res["loss_factor_override"]
        assert eta_r is not None
        assert 0.05 < float(eta_r) < float(g_sil["loss_factor_override"])
    assert so_alu["has_perimeter_air_gap"] is True
    assert c_g10["has_perimeter_air_gap"] is False

    # Compression monotonicity on soft gaskets (mass conserved!)
    epdm_lo = _run("soft_gasket", "epdm_foam_gasket", t_mm=3.0, comp=0.20)
    epdm_hi = _run("soft_gasket", "epdm_foam_gasket", t_mm=3.0, comp=0.60)
    assert epdm_hi["t_eff_m"] < epdm_lo["t_eff_m"]
    assert epdm_hi["k_normal_per_m"] > epdm_lo["k_normal_per_m"]
    assert epdm_hi["k_rot_per_m"] > epdm_lo["k_rot_per_m"]
    assert epdm_hi["k_shear_per_m"] > epdm_lo["k_shear_per_m"]
    assert epdm_hi["mass_per_m_kg"] == pytest.approx(epdm_lo["mass_per_m_kg"])

    # Thickness monotonicity on standoffs (symmetric clamped-guided end-rocking + 1/t^3 bending) and gaskets
    so_2 = _run("bolt_standoffs", "aluminum_6061_t6", t_mm=2.0)
    so_6 = _run("bolt_standoffs", "aluminum_6061_t6", t_mm=6.0)
    assert so_6["k_shear_per_m"] < 0.65 * so_2["k_shear_per_m"]

    epdm_2 = _run("soft_gasket", "epdm_foam_gasket", t_mm=2.0, comp=0.50)
    epdm_6 = _run("soft_gasket", "epdm_foam_gasket", t_mm=6.0, comp=0.50)
    assert epdm_6["k_shear_per_m"] < epdm_2["k_shear_per_m"]
    assert epdm_6["k_normal_per_m"] < epdm_2["k_normal_per_m"]


def test_full_fem_stiffness_ordering_and_all_materials() -> None:
    # Verify all 4 gaskets, 5 continuous strips, and 3 standoffs evaluate cleanly
    for mid in PANEL_SPACER_GASKET_MATERIAL_IDS:
        res = evaluate_printer(_base_corexy_spec(spacer_mode="soft_gasket", spacer_material=mid))
        assert res.static_fea.toolhead_stiffness_x_n_per_mm > 0.0
    for mid in ("aluminum_6061_t6", "g10_fr4", "sheet_metal_steel", "acetal_pom", "abs_printed"):
        res = evaluate_printer(_base_corexy_spec(spacer_mode="continuous_strip", spacer_material=mid))
        assert res.static_fea.toolhead_stiffness_x_n_per_mm > 0.0
    for mid in ("aluminum_6061_t6", "brass_c360", "g10_fr4"):
        res = evaluate_printer(_base_corexy_spec(spacer_mode="bolt_standoffs", spacer_material=mid))
        assert res.static_fea.toolhead_stiffness_x_n_per_mm > 0.0

    # Full-assembly frame stiffness ordering across modes
    cases = [
        ("flush", _base_corexy_spec(spacer_mode="none")),
        ("c_alu", _base_corexy_spec(spacer_mode="continuous_strip", spacer_material="aluminum_6061_t6")),
        ("c_g10", _base_corexy_spec(spacer_mode="continuous_strip", spacer_material="g10_fr4")),
        ("standoffs", _base_corexy_spec(spacer_mode="bolt_standoffs", spacer_material="aluminum_6061_t6")),
        ("cork", _base_corexy_spec(spacer_mode="soft_gasket", spacer_material="rubberized_cork_gasket")),
        ("silicone", _base_corexy_spec(spacer_mode="soft_gasket", spacer_material="silicone_gasket")),
        ("epdm", _base_corexy_spec(spacer_mode="soft_gasket", spacer_material="epdm_foam_gasket")),
        ("pu", _base_corexy_spec(spacer_mode="soft_gasket", spacer_material="pu_foam_gasket")),
        ("clip", _base_corexy_spec(mounting="clip_enclosure")),
        ("open", _base_corexy_spec(enclosed=False)),
    ]
    stiff = {name: evaluate_printer(sp).static_fea.toolhead_stiffness_x_n_per_mm for name, sp in cases}

    assert stiff["flush"] >= stiff["c_alu"]
    assert stiff["c_alu"] > stiff["c_g10"]
    assert stiff["c_g10"] > stiff["standoffs"]
    assert stiff["standoffs"] > stiff["cork"]
    assert stiff["cork"] > stiff["silicone"]
    assert stiff["silicone"] > stiff["epdm"]
    assert stiff["epdm"] > stiff["pu"]
    assert stiff["pu"] > stiff["clip"]
    assert stiff["clip"] > stiff["open"]


def test_shell_node_offset_and_geometry_dict_payload() -> None:
    spec = _base_corexy_spec(
        spacer_mode="continuous_strip",
        spacer_material="g10_fr4",
        spacer_thickness_mm=4.0,
    )
    asm = build_assembly(spec)
    frame_w = get_profile(spec.frame.profile).width_m
    panel_t = spec.frame.panel_thickness_mm * 1e-3
    expected_offset = 0.5 * frame_w + 0.004 + 0.5 * panel_t

    rear_nodes = [n for n in asm.nodes if n.id.startswith("pan_rear")]
    assert rear_nodes
    y_frame_rear = float(asm.node_map["b_rl"].position_m[1])
    for n in rear_nodes:
        assert (float(n.position_m[1]) - y_frame_rear) == pytest.approx(expected_offset, abs=1e-6)

    geom = asm.to_geometry_dict()
    pan = geom["panels"]
    assert pan["spacer_mode"] == "continuous_strip"
    assert pan["spacer_material_id"] == "g10_fr4"
    assert pan["spacer_color_hex"] == "#6b8e5a"
    assert pan["spacer_nominal_mm"] == pytest.approx(4.0)
    assert pan["spacer_effective_mm"] == pytest.approx(4.0)
    assert pan["spacer_compression"] == pytest.approx(0.0)
    assert pan["spacer_mass_g"] > 0.0
    assert pan["spacer_standoff_od_mm"] == pytest.approx(10.0)
    assert pan["spacer_bolt_pitch_mm"] == pytest.approx(85.0)

    # Rear-center Z-column flush contact spring omitted when t_eff >= 0.5 mm
    spec_trident = _base_corexy_spec(
        spacer_mode="bolt_standoffs",
        spacer_material="aluminum_6061_t6",
        spacer_thickness_mm=3.0,
    )
    spec_trident.bed.z_drive = "leadscrew_triple"
    asm_trident = build_assembly(spec_trident)
    # No zero-shear interior rear-Z contact springs when spaced off by 3 mm
    rear_z_contacts = [
        sp for sp in asm_trident.fastener_springs
        if sp.bay.startswith("rear") and sp.k_shear_n_m == 0.0 and sp.k_normal_n_m > 0.0
    ]
    assert len(rear_z_contacts) == 0


def test_modal_damping_increases_for_soft_gaskets_vs_rigid_strips() -> None:
    spec_rigid = _base_corexy_spec(
        spacer_mode="continuous_strip",
        spacer_material="aluminum_6061_t6",
        spacer_thickness_mm=3.0,
    )
    spec_gasket = _base_corexy_spec(
        spacer_mode="soft_gasket",
        spacer_material="pu_foam_gasket",
        spacer_thickness_mm=3.0,
        gasket_compression=0.50,
    )
    res_rigid = evaluate_printer(spec_rigid)
    res_gasket = evaluate_printer(spec_gasket)

    # Compute MSE damping breakdown on the first elastic frame mode or static lateral load shape
    from printsim.fea.beam3d import assemble_global_system

    asm_r = build_assembly(spec_rigid)
    sys_r = assemble_global_system(asm_r)
    asm_g = build_assembly(spec_gasket)
    sys_g = assemble_global_system(asm_g)

    def _lateral_frame_damping(asm, sys_obj) -> float:
        n_dof = sys_obj.K.shape[0]
        f = np.zeros(n_dof, dtype=float)
        idx = sys_obj.node_idx[asm.toolhead_node_id]
        f[6 * idx + 0] = 100.0
        free = sys_obj.free_dofs
        k_ff = sys_obj.K[np.ix_(free, free)]
        u_free = np.linalg.solve(k_ff, f[free])
        classes = classify_elements(asm, sys_obj)
        bd = strain_energy_damping(sys_obj, classes, [u_free])
        return bd.damping_ratio

    zeta_rigid = _lateral_frame_damping(asm_r, sys_r)
    zeta_gasket = _lateral_frame_damping(asm_g, sys_g)
    assert zeta_gasket > zeta_rigid
    assert res_gasket.modal_fea.frame_damping_ratio > 0.0
    assert res_rigid.modal_fea.frame_damping_ratio > 0.0


def test_bom_chamber_thermal_and_confidence_audit() -> None:
    # 1. BOM line items for all 3 modes
    for mode, mat_id, expected_sku in (
        ("soft_gasket", "epdm_foam_gasket", "ENC-PANEL-GASKET"),
        ("continuous_strip", "g10_fr4", "ENC-PANEL-STRIP"),
        ("bolt_standoffs", "brass_c360", "ENC-PANEL-STANDOFF"),
    ):
        spec = _base_corexy_spec(spacer_mode=mode, spacer_material=mat_id, spacer_thickness_mm=3.5)
        asm = build_assembly(spec)
        bom = generate_bom(asm)
        matching = [it for it in bom.items if it.sku == expected_sku]
        assert len(matching) == 1
        assert matching[0].total_mass_g > 0.0
        assert f"+{math.ceil(3.5)} mm" in matching[0].specification

    # 2. Chamber thermal: bolt_standoffs increases UA (air gap), none unchanged, gaskets/G10 add note
    spec_none = _base_corexy_spec(spacer_mode="none")
    spec_so = _base_corexy_spec(spacer_mode="bolt_standoffs", spacer_material="aluminum_6061_t6", spacer_thickness_mm=4.0)
    spec_g10 = _base_corexy_spec(spacer_mode="continuous_strip", spacer_material="g10_fr4", spacer_thickness_mm=3.0)
    ch_none = simulate_chamber_and_cpap(spec_none)
    ch_so = simulate_chamber_and_cpap(spec_so)
    ch_g10 = simulate_chamber_and_cpap(spec_g10)

    assert ch_so.enclosure_ua_w_per_k > ch_none.enclosure_ua_w_per_k
    assert ch_so.chamber_steady_temp_c < ch_none.chamber_steady_temp_c
    assert any("air gap" in n.lower() for n in ch_so.cpap_cooling_notes)
    assert ch_g10.enclosure_ua_w_per_k == pytest.approx(ch_none.enclosure_ua_w_per_k)
    assert any("thermal break" in n.lower() for n in ch_g10.cpap_cooling_notes)

    # 3. Model confidence audit includes spacer summary
    audit = build_model_confidence_audit(spec_g10)
    ep_entry = next(e for e in audit["entries"] if e["id"] == "enclosure_panels")
    assert "G10" in ep_entry["active_values"]
    assert "continuous strip" in ep_entry["active_values"]


def test_continuous_strip_composite_flange_stiffening_and_mass_conservation() -> None:
    def _trident_spec(**kwargs) -> PrinterSpec:
        sp = _base_corexy_spec(**kwargs)
        sp.bed.z_drive = "leadscrew_triple"
        return sp

    spec_none = _trident_spec(spacer_mode="none")
    spec_strip = _trident_spec(
        spacer_mode="continuous_strip",
        spacer_material="aluminum_6061_t6",
        spacer_thickness_mm=3.0,
    )
    spec_gasket = _trident_spec(
        spacer_mode="soft_gasket",
        spacer_material="epdm_foam_gasket",
        spacer_thickness_mm=3.0,
    )
    spec_standoff = _trident_spec(
        spacer_mode="bolt_standoffs",
        spacer_material="aluminum_6061_t6",
        spacer_thickness_mm=3.0,
    )

    asm_none = build_assembly(spec_none)
    asm_strip = build_assembly(spec_strip)
    asm_gasket = build_assembly(spec_gasket)
    asm_standoff = build_assembly(spec_standoff)

    none_map = {m.id: m for m in asm_none.members}
    strip_map = {m.id: m for m in asm_strip.members}
    gasket_map = {m.id: m for m in asm_gasket.members}
    standoff_map = {m.id: m for m in asm_standoff.members}

    # Rear gantry bar (shared by rear_low & rear_top) must be stiffened ONCE (no double counting)
    gantry_rear_ids = [
        mid
        for mid, m in none_map.items()
        if m.role == "frame"
        and abs(float(asm_none.node_map[m.start_id].position_m[1]) - float(asm_none.node_map["g_rl"].position_m[1])) < 1e-4
        and abs(float(asm_none.node_map[m.end_id].position_m[1]) - float(asm_none.node_map["g_rl"].position_m[1])) < 1e-4
        and abs(float(asm_none.node_map[m.start_id].position_m[2]) - float(asm_none.node_map["g_rl"].position_m[2])) < 1e-4
        and abs(float(asm_none.node_map[m.end_id].position_m[2]) - float(asm_none.node_map["g_rl"].position_m[2])) < 1e-4
    ]
    assert gantry_rear_ids, "Expected rear gantry perimeter frame segments"

    frame_w = get_profile(spec_strip.frame.profile).width_m
    w_strip = max(0.008, min(0.75 * frame_w, 0.020))
    t_strip = 0.003
    a_s = w_strip * t_strip
    i_s = w_strip * (t_strip**3) / 12.0
    d_s = 0.5 * frame_w + 0.5 * t_strip
    gamma_strip = 0.30 * 1.0  # aluminum_5052_sheet clamp_eff = 1.0
    e_ratio = get_material("aluminum_6061_t6").youngs_modulus_pa / get_material("aluminum_6063_t5").youngs_modulus_pa
    expected_da = gamma_strip * e_ratio * a_s
    expected_di = gamma_strip * e_ratio * (a_s * (d_s**2) + i_s)

    for mid in gantry_rear_ids:
        m0 = none_map[mid]
        ms = strip_map[mid]
        assert (ms.profile.area_m2 - m0.profile.area_m2) == pytest.approx(expected_da, rel=1e-6)
        di_total = (ms.profile.iy_m4 - m0.profile.iy_m4) + (ms.profile.iz_m4 - m0.profile.iz_m4)
        assert di_total == pytest.approx(expected_di, rel=1e-6)
        # Mass must be conserved (spacer mass is already lumped on perimeter nodes)
        assert ms.mass_kg(asm_strip.node_map) == pytest.approx(m0.mass_kg(asm_none.node_map), rel=1e-12)
        # Soft gasket & bolt standoffs must NOT apply composite flange stiffening
        assert gasket_map[mid].profile.area_m2 == pytest.approx(m0.profile.area_m2, rel=1e-12)
        assert gasket_map[mid].profile.iy_m4 == pytest.approx(m0.profile.iy_m4, rel=1e-12)
        assert standoff_map[mid].profile.area_m2 == pytest.approx(m0.profile.area_m2, rel=1e-12)
        assert standoff_map[mid].profile.iz_m4 == pytest.approx(m0.profile.iz_m4, rel=1e-12)


def test_fea_spacer_stress_slip_and_strain_energy_recovery() -> None:
    res_none = evaluate_printer(_base_corexy_spec(spacer_mode="none"))
    sf_none = res_none.static_fea
    assert sf_none.spacer_max_stress_mpa == 0.0
    assert sf_none.spacer_max_shear_um == 0.0
    assert sf_none.spacer_strain_energy_pct == 0.0
    assert sf_none.panel_spacer_stresses == []

    cases = {
        "c_alu": _base_corexy_spec(spacer_mode="continuous_strip", spacer_material="aluminum_6061_t6"),
        "c_g10": _base_corexy_spec(spacer_mode="continuous_strip", spacer_material="g10_fr4"),
        "so_alu": _base_corexy_spec(spacer_mode="bolt_standoffs", spacer_material="aluminum_6061_t6"),
        "g_cork": _base_corexy_spec(spacer_mode="soft_gasket", spacer_material="rubberized_cork_gasket"),
        "g_sil": _base_corexy_spec(spacer_mode="soft_gasket", spacer_material="silicone_gasket"),
        "g_epdm": _base_corexy_spec(spacer_mode="soft_gasket", spacer_material="epdm_foam_gasket"),
        "g_pu": _base_corexy_spec(spacer_mode="soft_gasket", spacer_material="pu_foam_gasket"),
    }
    results = {k: evaluate_printer(sp).static_fea for k, sp in cases.items()}

    for k, sf in results.items():
        assert len(sf.panel_spacer_stresses) > 0, f"{k} missing panel_spacer_stresses"
        assert sf.spacer_max_stress_mpa > 0.0
        assert sf.spacer_max_shear_um > 0.0
        assert 0.0 < sf.spacer_strain_energy_pct < 100.0
        d = sf.to_dict()
        assert d["spacer_max_stress_mpa"] == pytest.approx(round(sf.spacer_max_stress_mpa, 4))
        assert d["spacer_max_shear_um"] == pytest.approx(round(sf.spacer_max_shear_um, 3))
        assert d["spacer_strain_energy_pct"] == pytest.approx(round(sf.spacer_strain_energy_pct, 3))
        assert len(d["panel_spacer_stresses"]) == len(sf.panel_spacer_stresses)
        for item in sf.panel_spacer_stresses:
            assert item.safety_factor > 0.0
            assert item.von_mises_mpa >= 0.0

    # Strict shear-slip & strain-energy ordering from stiffest continuous strip to softest PU foam
    assert results["c_alu"].spacer_max_shear_um < results["c_g10"].spacer_max_shear_um
    assert results["c_g10"].spacer_max_shear_um < results["so_alu"].spacer_max_shear_um
    assert results["so_alu"].spacer_max_shear_um < results["g_cork"].spacer_max_shear_um
    assert results["g_cork"].spacer_max_shear_um < results["g_sil"].spacer_max_shear_um
    assert results["g_sil"].spacer_max_shear_um < results["g_epdm"].spacer_max_shear_um
    assert results["g_epdm"].spacer_max_shear_um < results["g_pu"].spacer_max_shear_um

    assert results["c_alu"].spacer_strain_energy_pct < results["so_alu"].spacer_strain_energy_pct
    assert results["so_alu"].spacer_strain_energy_pct < results["g_cork"].spacer_strain_energy_pct
    assert results["g_cork"].spacer_strain_energy_pct < results["g_epdm"].spacer_strain_energy_pct
    assert results["g_epdm"].spacer_strain_energy_pct < results["g_pu"].spacer_strain_energy_pct

    # Discrete bolt standoffs concentrate bending + shear stress far above continuous strips
    assert results["so_alu"].spacer_max_stress_mpa > 10.0 * results["c_alu"].spacer_max_stress_mpa


def test_geometry_dict_panel_spacer_elements_export() -> None:
    geom_none = build_assembly(_base_corexy_spec(spacer_mode="none")).to_geometry_dict()
    assert geom_none["panel_spacer_elements"] == []

    for mode, mat_id in (
        ("continuous_strip", "g10_fr4"),
        ("bolt_standoffs", "aluminum_6061_t6"),
        ("soft_gasket", "epdm_foam_gasket"),
    ):
        asm = build_assembly(_base_corexy_spec(spacer_mode=mode, spacer_material=mat_id, spacer_thickness_mm=4.0))
        geom = asm.to_geometry_dict()
        elems = geom["panel_spacer_elements"]
        assert len(elems) > 0
        expected_keys = {
            "id",
            "bay",
            "frame_node_id",
            "shell_node_id",
            "normal_vec",
            "t_eff_mm",
            "width_mm",
            "standoff_od_mm",
            "mode",
        }
        for el in elems:
            assert set(el.keys()) == expected_keys
            assert el["mode"] == mode
            assert len(el["normal_vec"]) == 3
            assert el["standoff_od_mm"] == pytest.approx(10.0)
            assert el["width_mm"] == pytest.approx(15.0)
            assert el["t_eff_mm"] > 0.0


def test_sensitivity_panel_spacer_hotspot_tracking() -> None:
    from printsim.fea.sensitivity import compute_structural_sensitivities

    sens_none = compute_structural_sensitivities(build_assembly(_base_corexy_spec(spacer_mode="none")))
    assert "panel_spacer" not in sens_none.part_group_sensitivities

    sens_c_alu = compute_structural_sensitivities(
        build_assembly(_base_corexy_spec(spacer_mode="continuous_strip", spacer_material="aluminum_6061_t6"))
    )
    sens_so_alu = compute_structural_sensitivities(
        build_assembly(_base_corexy_spec(spacer_mode="bolt_standoffs", spacer_material="aluminum_6061_t6"))
    )
    sens_epdm = compute_structural_sensitivities(
        build_assembly(_base_corexy_spec(spacer_mode="soft_gasket", spacer_material="epdm_foam_gasket"))
    )
    sens_pu = compute_structural_sensitivities(
        build_assembly(_base_corexy_spec(spacer_mode="soft_gasket", spacer_material="pu_foam_gasket"))
    )

    for sens in (sens_c_alu, sens_so_alu, sens_epdm, sens_pu):
        assert "panel_spacer" in sens.part_group_sensitivities
        grp = sens.part_group_sensitivities["panel_spacer"]
        assert grp["label"] == "Panel Spacer / Gasket"
        assert grp["compliance_share_pct"] > 0.0
        assert grp["est_hz_gain"] > 0.0
        assert grp["action_hint"]
        assert grp["why_it_hurts"]
        sub_sum = sum(v["compliance_share_pct"] for v in sens.subsystem_breakdown.values())
        assert sub_sum == pytest.approx(100.0, abs=0.2)

    assert (
        sens_pu.part_group_sensitivities["panel_spacer"]["compliance_share_pct"]
        > sens_epdm.part_group_sensitivities["panel_spacer"]["compliance_share_pct"]
        > sens_so_alu.part_group_sensitivities["panel_spacer"]["compliance_share_pct"]
        > sens_c_alu.part_group_sensitivities["panel_spacer"]["compliance_share_pct"]
    )


def test_panel_fastener_damping_monotonicity_no_gasket_inversion() -> None:
    """Flush bolted metal < silicone (0.22) < cork (0.26) < EPDM (0.30) < PU foam (0.34) at spring & FEM level."""
    from printsim.fea.beam3d import assemble_global_system
    from printsim.fea.modal_damping import LOSS_FACTOR_TABLE

    ordered_specs = [
        ("flush", _base_corexy_spec(spacer_mode="none")),
        ("silicone", _base_corexy_spec(spacer_mode="soft_gasket", spacer_material="silicone_gasket")),
        ("cork", _base_corexy_spec(spacer_mode="soft_gasket", spacer_material="rubberized_cork_gasket")),
        ("epdm", _base_corexy_spec(spacer_mode="soft_gasket", spacer_material="epdm_foam_gasket")),
        ("pu", _base_corexy_spec(spacer_mode="soft_gasket", spacer_material="pu_foam_gasket")),
    ]
    spring_etas: dict[str, float] = {}
    fem_zetas: dict[str, float] = {}
    for name, sp in ordered_specs:
        asm = build_assembly(sp)
        sys_obj = assemble_global_system(asm)
        classes = classify_elements(asm, sys_obj)
        perim_etas = [
            float(entry[1])
            for spring, entry in zip(asm.fastener_springs, classes.spring)
            if spring.bay.startswith(("rear", "left", "right", "top"))
        ]
        assert perim_etas
        spring_etas[name] = float(np.mean(perim_etas))

        f = np.zeros(sys_obj.K.shape[0], dtype=float)
        idx = sys_obj.node_idx[asm.toolhead_node_id]
        f[6 * idx + 0] = 100.0
        free = sys_obj.free_dofs
        u_free = np.linalg.solve(sys_obj.K[np.ix_(free, free)], f[free])
        fem_zetas[name] = strain_energy_damping(sys_obj, classes, [u_free]).damping_ratio

    # Strict spring loss-factor hierarchy: flush metal < silicone < cork < EPDM < PU
    assert spring_etas["flush"] == pytest.approx(LOSS_FACTOR_TABLE["panel_bolted_flush"].eta)
    assert (
        spring_etas["flush"]
        < spring_etas["silicone"]
        < spring_etas["cork"]
        < spring_etas["epdm"]
        < spring_etas["pu"]
    )
    # Clip-in enclosure matches EPDM foam tape (0.30) and sits above flush bolted metal
    asm_clip = build_assembly(_base_corexy_spec(mounting="clip_enclosure"))
    cls_clip = classify_elements(asm_clip, assemble_global_system(asm_clip))
    clip_etas = [
        float(entry[1])
        for spring, entry in zip(asm_clip.fastener_springs, cls_clip.spring)
        if spring.bay.startswith(("rear", "left", "right", "top"))
    ]
    assert np.mean(clip_etas) == pytest.approx(0.30)
    assert spring_etas["flush"] < float(np.mean(clip_etas))

    # Full-FEM lateral frame damping increases monotonically from flush bolted metal to soft gaskets
    assert fem_zetas["flush"] < fem_zetas["silicone"]
    assert fem_zetas["flush"] < fem_zetas["cork"]
    assert fem_zetas["flush"] < fem_zetas["epdm"] < fem_zetas["pu"]


def test_mixed_mounting_soft_gasket_and_per_wall_gantry_split() -> None:
    """Mixed mounting (clipped rear/top + bolted side panels) must preserve soft_gasket and split only bolted walls."""
    from printsim.fea.beam3d import assemble_global_system
    from printsim.fea.modal_damping import LOSS_FACTOR_TABLE
    from printsim.schema.printer import PanelFaceOverride

    spec = _base_corexy_spec(
        mounting="clip_enclosure",
        spacer_mode="soft_gasket",
        spacer_material="silicone_gasket",
        spacer_thickness_mm=1.5,
        gasket_compression=0.40,
    )
    spec.bed.z_drive = "leadscrew_triple"
    spec.frame.bolt_panels_to_gantry = True
    spec.frame.panel_overrides = {
        "left": PanelFaceOverride(
            material_id="aluminum_6061_t6",
            thickness_mm=3.175,
            mounting="bolted_structural",
        ),
        "right": PanelFaceOverride(
            material_id="aluminum_6061_t6",
            thickness_mm=3.175,
            mounting="bolted_structural",
        ),
        "rear": PanelFaceOverride(
            material_id="g10_fr4",
            thickness_mm=3.0,
            mounting="clip_enclosure",
        ),
    }

    asm = build_assembly(spec)
    assert asm.panel_spacer_summary is not None
    assert asm.panel_spacer_summary["spacer_mode"] == "soft_gasket"
    assert asm.panel_spacer_summary["spacer_material_id"] == "silicone_gasket"

    # Bolted left/right walls are split across the gantry rail; clipped rear stays a single un-split panel
    shell_bays = {s.bay for s in asm.shell_elements}
    assert {"left_low", "left_top", "right_low", "right_top"}.issubset(shell_bays)
    assert "rear" in shell_bays
    assert "rear_low" not in shell_bays
    assert "rear_top" not in shell_bays

    # Bolted sides carry silicone_gasket loss factor (0.22); clipped rear stays on clip-in panel_fastener (0.30)
    sys_obj = assemble_global_system(asm)
    classes = classify_elements(asm, sys_obj)
    side_entries = [
        entry
        for sp, entry in zip(asm.fastener_springs, classes.spring)
        if sp.bay.startswith(("left", "right"))
    ]
    rear_entries = [
        entry
        for sp, entry in zip(asm.fastener_springs, classes.spring)
        if sp.bay.startswith("rear")
    ]
    assert side_entries and rear_entries
    assert all(cls_name == "panel_fastener" for cls_name, _ in side_entries)
    assert float(np.mean([eta for _, eta in side_entries])) == pytest.approx(0.22)
    assert all(cls_name == "panel_fastener" for cls_name, _ in rear_entries)
    assert float(np.mean([eta for _, eta in rear_entries])) == pytest.approx(0.30)

    # Flush bolted sides (no gasket) switch bolted sides to panel_bolted_flush and are stiffer laterally
    spec_flush = spec.model_copy(deep=True)
    spec_flush.frame.panel_spacer_mode = "none"
    asm_flush = build_assembly(spec_flush)
    cls_flush = classify_elements(asm_flush, assemble_global_system(asm_flush))
    side_flush_entries = [
        entry
        for sp, entry in zip(asm_flush.fastener_springs, cls_flush.spring)
        if sp.bay.startswith(("left", "right"))
    ]
    assert all(cls_name == "panel_bolted_flush" for cls_name, _ in side_flush_entries)
    assert float(np.mean([eta for _, eta in side_flush_entries])) == pytest.approx(
        LOSS_FACTOR_TABLE["panel_bolted_flush"].eta
    )
    res_gasket = evaluate_printer(spec)
    res_flush = evaluate_printer(spec_flush)
    assert res_gasket.static_fea.toolhead_stiffness_x_n_per_mm < res_flush.static_fea.toolhead_stiffness_x_n_per_mm

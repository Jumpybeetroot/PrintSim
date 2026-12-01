"""Unit tests for Tier 1 runtime FDM print settings and FEA-driven print-settings recommender."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from printsim.cad_assets.registry import list_hardware_assets, load_superelement
from printsim.engine import evaluate_printer
from printsim.fea.print_recommender import recommend_print_settings
from printsim.fea.print_structure import (
    VORON_DEFAULT_PRINT_SETTINGS,
    PrintSettings,
    effective_section_ratios,
    print_settings_from_manifest,
    print_settings_scale_factors,
)
from printsim.schema import PartPrintOverrideSpec, PrintSettingsSpec, PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _first_printed_superelement() -> tuple[str, str]:
    """Find a baked single-material printed-polymer superelement for direct matrix tests."""
    catalog = list_hardware_assets()
    for cat in ("gantry_brackets", "toolheads"):
        for aid, man in catalog.get(cat, {}).items():
            if not man.get("has_superelement"):
                continue
            if man.get("is_multi_material"):
                continue
            ref = str(man.get("reference_material_id") or "")
            if "printed" in ref:
                return cat, aid
    pytest.skip("No single-material printed superelement found in assets")


def test_effective_section_ratios_monotonic_and_thin_wall_saturation():
    """Increasing walls (2->4->8) and infill (15%->40%->100%) monotonically increases k_rel and m_rel."""
    # Thick 12 mm section: walls 2 -> 4 -> 8 strictly increases k_rel and m_rel
    ks_w, ms_w = [], []
    for w in (2, 4, 8):
        ps = PrintSettings(walls=w, top_bottom_layers=5, infill_fraction=0.40, line_width_m=0.40e-3, layer_height_m=0.20e-3)
        k_rel, m_rel = effective_section_ratios(0.012, ps)
        assert 0.0 < k_rel <= 1.0
        assert 0.0 < m_rel <= 1.0
        ks_w.append(k_rel)
        ms_w.append(m_rel)
    assert ks_w[0] < ks_w[1] < ks_w[2]
    assert ms_w[0] < ms_w[1] < ms_w[2]

    # Thick 12 mm section: infill 15% -> 40% -> 100% strictly increases k_rel and m_rel
    ks_i, ms_i = [], []
    for inf in (0.15, 0.40, 1.00):
        ps = PrintSettings(walls=4, top_bottom_layers=5, infill_fraction=inf, line_width_m=0.40e-3, layer_height_m=0.20e-3)
        k_rel, m_rel = effective_section_ratios(0.012, ps)
        ks_i.append(k_rel)
        ms_i.append(m_rel)
    assert ks_i[0] < ks_i[1] < ks_i[2]
    assert ms_i[0] < ms_i[1] < ms_i[2]
    assert pytest.approx(ks_i[2], abs=1e-12) == 1.0
    assert pytest.approx(ms_i[2], abs=1e-12) == 1.0

    # Thin 2.0 mm wall: 4 walls (1.6 mm) + 5 tb (1.0 mm) => t_skin = 1.3 mm > 1.0 mm => clamped to 100% solid
    ps_thin_low = PrintSettings(walls=4, top_bottom_layers=5, infill_fraction=0.15, line_width_m=0.40e-3, layer_height_m=0.20e-3)
    ps_thin_high = PrintSettings(walls=8, top_bottom_layers=8, infill_fraction=1.00, line_width_m=0.40e-3, layer_height_m=0.20e-3)
    k_lo, m_lo = effective_section_ratios(0.002, ps_thin_low)
    k_hi, m_hi = effective_section_ratios(0.002, ps_thin_high)
    assert pytest.approx(k_lo, abs=1e-12) == 1.0
    assert pytest.approx(m_lo, abs=1e-12) == 1.0
    assert pytest.approx(k_hi, abs=1e-12) == 1.0
    assert pytest.approx(m_hi, abs=1e-12) == 1.0

    # Identity invariant: target == reference returns exact (1.0, 1.0)
    assert print_settings_scale_factors(VORON_DEFAULT_PRINT_SETTINGS, VORON_DEFAULT_PRINT_SETTINGS, 0.010) == (1.0, 1.0)


def test_print_settings_from_manifest_defaults_and_parsing():
    assert print_settings_from_manifest(None) == VORON_DEFAULT_PRINT_SETTINGS
    assert print_settings_from_manifest({}) == VORON_DEFAULT_PRINT_SETTINGS
    parsed = print_settings_from_manifest(
        {"print_settings": {"walls": 6, "top_bottom_layers": 7, "infill_pct": 60.0, "line_width_mm": 0.45, "layer_height_mm": 0.20}}
    )
    assert parsed.walls == 6
    assert parsed.top_bottom_layers == 7
    assert pytest.approx(parsed.infill_fraction, abs=1e-9) == 0.60
    assert pytest.approx(parsed.line_width_m, abs=1e-9) == 0.45e-3


def test_asset_default_bit_identical_superelement_and_evaluate():
    """mode='asset_default' with empty overrides MUST be bit-identical on K_cb, M_cb, and X/Y resonance."""
    cat, aid = _first_printed_superelement()
    se_plain = load_superelement(cat, aid, material_id="abs_printed")
    se_default = load_superelement(cat, aid, material_id="abs_printed", print_settings=None)
    assert se_plain is not None and se_default is not None
    assert np.array_equal(se_plain.K_cb, se_default.K_cb)
    assert np.array_equal(se_plain.M_cb, se_default.M_cb)
    assert se_plain.stiffness_scale_applied == se_default.stiffness_scale_applied
    assert se_plain.mass_scale_applied == se_default.mass_scale_applied

    # Non-default print settings monotonically scale printed superelement K_cb and M_cb
    ps_light = PrintSettings(walls=2, top_bottom_layers=3, infill_fraction=0.15, line_width_m=0.40e-3, layer_height_m=0.20e-3)
    ps_heavy = PrintSettings(walls=8, top_bottom_layers=8, infill_fraction=1.00, line_width_m=0.40e-3, layer_height_m=0.20e-3)
    se_light = load_superelement(cat, aid, material_id="abs_printed", print_settings=ps_light)
    se_heavy = load_superelement(cat, aid, material_id="abs_printed", print_settings=ps_heavy)
    assert se_light is not None and se_heavy is not None
    assert se_light.stiffness_scale_applied < se_plain.stiffness_scale_applied < se_heavy.stiffness_scale_applied
    assert se_light.mass_scale_applied < se_plain.mass_scale_applied < se_heavy.mass_scale_applied
    assert "print_settings_applied" in se_heavy.manifest

    # Full evaluate_printer bit-identical check
    spec_base = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    spec_def = spec_base.model_copy(deep=True)
    spec_def.print_settings = PrintSettingsSpec(mode="asset_default", walls=8, infill_pct=100.0)
    assert spec_def.print_settings.is_default_noop

    rep_base = evaluate_printer(spec_base, include_advanced_analysis=False, part_fields=False)
    rep_def = evaluate_printer(spec_def, include_advanced_analysis=False, part_fields=False)
    assert rep_base.modal_fea.shaper_x.effective_freq_hz == rep_def.modal_fea.shaper_x.effective_freq_hz
    assert rep_base.modal_fea.shaper_y.effective_freq_hz == rep_def.modal_fea.shaper_y.effective_freq_hz
    assert rep_base.modal_fea.fundamental_freq_hz == rep_def.modal_fea.fundamental_freq_hz


def test_recommender_physics_stationary_vs_moving_shroud_and_cf_anisotropy():
    """Verify recommender upgrades high-strain stationary brackets, lightens low-strain shrouds, and respects CF e3_ratio."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    spec.gantry.bracket_material = "abs_printed"
    spec.toolhead.body_material = "abs_printed"

    synthetic_report = {
        "static_fea": {
            "max_von_mises_mpa": 8.0,
            "toolhead_flex_breakdown": {"carriage_and_body_pct": 18.0, "hotend_and_nozzle_pct": 5.0},
            "toolhead_parts": [
                {
                    "id": "part_cooling_shroud",
                    "name": "Part Cooling Fan Shroud",
                    "stage": "cooling_shroud",
                    "is_structural": False,
                    "mass_g": 45.0,
                    "compliance_share_pct": 0.1,
                    "stress_mpa": 0.2,
                },
                {
                    "id": "toolhead_chassis",
                    "name": "Toolhead Main Chassis",
                    "stage": "chassis",
                    "is_structural": True,
                    "mass_g": 38.0,
                    "compliance_share_pct": 14.0,
                    "stress_mpa": 6.0,
                },
            ],
        },
        "modal_fea": {
            "fundamental_freq_hz": 52.0,
            "shaper_x": {"effective_freq_hz": 60.0},
            "shaper_y": {"effective_freq_hz": 52.0},
            "modes": [],
        },
        "sensitivity": {
            "part_group_sensitivities": {
                "gantry_brackets": {"compliance_share_pct": 22.0, "mass_kg": 0.24},
                "xy_joints": {"compliance_share_pct": 10.0, "mass_kg": 0.09},
            }
        },
        "kinematics": {"x_moving_mass_kg": 0.35, "y_moving_mass_kg": 0.95},
    }

    rec = recommend_print_settings(spec, synthetic_report)
    assert rec["enabled"] is True
    assert rec["objective"] == "max_resonance_hz"
    by_id = {p["part_id"]: p for p in rec["parts"]}

    # 1. Stationary high-strain gantry brackets should upgrade above default 4w / 40%
    gb = by_id["gantry_brackets"]
    assert gb["is_moving"] is False
    assert gb["recommended"]["walls"] >= 5
    assert gb["recommended"]["infill_pct"] >= 60.0
    assert gb["delta_stiffness_pct"] > 0.0

    # 2. Moving low-strain fan shroud should lighten below default 4w / 40%
    shroud = by_id["part_cooling_shroud"]
    assert shroud["is_moving"] is True
    assert shroud["recommended"]["walls"] <= 3
    assert shroud["recommended"]["infill_pct"] <= 25.0
    assert shroud["delta_mass_g"] < 0.0

    # 3. Anisotropic CF filament (ppa_cf_printed, low e3_ratio) under significant load respects e3_ratio & SF
    spec_cf = spec.model_copy(deep=True)
    spec_cf.toolhead.body_material = "ppa_cf_printed"
    synthetic_report["static_fea"]["toolhead_parts"][1]["stress_mpa"] = 12.0
    rec_cf = recommend_print_settings(spec_cf, synthetic_report)
    ch_cf = {p["part_id"]: p for p in rec_cf["parts"]}["toolhead_chassis"]
    assert ch_cf["e3_ratio"] < 0.65
    assert ch_cf["safety_factor"] >= 2.0
    assert ch_cf["recommended"]["walls"] >= 4


def test_apply_recommended_overrides_second_pass():
    """Applying recommended_overrides in a second evaluate_printer() pass succeeds cleanly."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    rep1 = evaluate_printer(spec, include_advanced_analysis=False, part_fields=False)
    rec = rep1.print_settings_recommendations
    assert rec is not None
    assert rec["enabled"] is True
    assert rec["summary"]["printed_part_count"] >= 1
    assert isinstance(rec["recommended_overrides"], dict)

    # Apply recommended_overrides onto spec and run second pass
    spec2 = spec.model_copy(deep=True)
    spec2.print_settings = PrintSettingsSpec(
        mode="custom",
        preset="custom",
        part_overrides={
            pid: PartPrintOverrideSpec(
                walls=int(cfg["walls"]),
                top_bottom_layers=int(cfg["top_bottom_layers"]),
                infill_pct=float(cfg["infill_pct"]),
            )
            for pid, cfg in rec["recommended_overrides"].items()
        },
    )
    rep2 = evaluate_printer(spec2, include_advanced_analysis=False, part_fields=False)
    assert rep2.modal_fea.shaper_x.effective_freq_hz > 10.0
    assert rep2.modal_fea.shaper_y.effective_freq_hz > 10.0
    d2 = rep2.to_dict(include_toolpath_segments=False)
    assert "print_settings_recommendations" in d2
    assert d2["print_settings_recommendations"]["enabled"] is True

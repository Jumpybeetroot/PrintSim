"""Parametric 3D printer assembly DSL (YAML / JSON / Python)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel, Field, SerializerFunctionWrapHandler, field_validator, model_serializer, model_validator,
)

from .overrides import (
    BeltRoutingOverride,
    GantryBracketOverride,
    ModelOverridesSpec,
)
from .retail_pricing import retail_price_catalog

Architecture = Literal["corexy", "box_cartesian", "cartesian_bedslinger", "delta"]
BracingType = Literal[
    "none",
    "cast_corner_brackets",
    "cnc_corner_gussets",
    "rear_flat_bar_x",
    "side_flat_bar_x",
    "rear_and_side_flat_bars",
    "gussets_and_flat_bars",
    "corner_anchors_and_x_bars",
    "big_corner_gussets_150",
]

LEGACY_BRACING_ALIASES: dict[str, str] = {
    "corner_gussets": "cnc_corner_gussets",
    "top_cross": "cnc_corner_gussets",
    "rear_cross": "rear_flat_bar_x",
    "side_cross": "side_flat_bar_x",
    "rear_and_sides": "rear_and_side_flat_bars",
    "full_truss": "gussets_and_flat_bars",
}
TopBraceType = Literal[
    "none",
    "cnc_halo_ring",
    "bent_al_top_rim",
    "rear_v_and_front_corners",
    "corner_45_bars",
]
FrontBraceType = Literal[
    "none",
    "cnc_portal_frame",
    "header_and_skirt",
    "bent_al_standoff_portal",
    "corner_45_bars",
]
PanelMountingType = Literal["none", "clip_enclosure", "bolted_structural"]
PanelSpacerModeType = Literal["none", "soft_gasket", "continuous_strip", "bolt_standoffs"]
PanelFaceName = Literal["rear", "left", "right", "top"]


class PanelFaceOverride(BaseModel):
    """Per-face panel material, sheet thickness, and mounting override for mixed-material enclosures."""

    material: str | None = Field(
        None,
        description="Optional material ID override for this panel face",
    )
    thickness_mm: float | None = Field(
        None,
        ge=1.0,
        le=12.0,
        description="Optional panel sheet thickness override (mm) for this panel face",
    )
    mounting: PanelMountingType | None = Field(
        None,
        description="Optional mounting style override for this panel face (none, clip_enclosure, bolted_structural)",
    )
ExtrusionFillingType = Literal[
    "none",
    "pu_foam",
    "silica_sand",
    "lead_shot",
    "epoxy_granite",
    "uhpc_grout",
]
BracketMaterialType = Literal[
    "abs_printed",
    "abs_gf_printed",
    "pet_cf_printed",
    "pa12_cf_printed",
    "pc_pbt_gf_printed",
    "ppa_cf_printed",
    "pps_cf_printed",
    "slm_aluminum",
    "slm_ti6al4v",
    "slm_maraging_steel",
    "slm_316l_steel",
    "slm_17_4ph_steel",
    "sheet_metal_steel",
    "aluminum_5052_sheet",
    "aluminum_6061_t6",
    "aluminum_7075_t6",
]
GantryHardwareKitType = Literal[
    "auto",
    "voron_stock_printed",
    "ldo_voron_kit",
    "siboor_cnc_awd",
    "siboor_cnc_2wd",
    "monolith_ldo_cnc_awd",
    "monolith_ldo_cnc_2wd",
    "monolith_printed_awd",
    "monolith_printed_2wd",
    "monolith_sheet_awd",
    "monolith_sheet_2wd",
    "vzbot_330_awd",
    "vzbot_330_2wd",
    "procedural",
]
GantryXYJointType = Literal[
    "kit",
    "dderg_milled_mgn9h_ti",
    "dderg_milled_mgn9h_ldo_shaft",
    "slm_ti_organic_mgn9h",
    "apex_f1_al_mono_mgn9h",
    "apex_f1_ti_mono_mgn9h",
    "apex_f1_al_split_mgn9h",
    "apex_f1_ti_split_mgn9h",
    "apex_f1_unibody_simp_al_mgn9h",
    "apex_f1_unibody_gen_al_mgn9h",
]
ChamberHeaterType = Literal["none", "monolith_100w_ptc", "qidi_plus4_400w_ptc", "monolith_500w_ptc"]
CpapBlowerType = Literal["none", "ws7040_24v", "wm9290_24v", "wm7575_220vac"]
StepperThermalGasketType = Literal["none", "ptfe_2mm"]
IdlerAxialPreloadType = Literal["auto", "none", "disc_spring_m5"]
TmdTargetType = Literal["belt_mode", "second_mode"]
ZJointType = Literal["single", "double"]
ZJointMaterialType = Literal["printed", "hybrid", "slm", "milled"]
MotorMountProtrusionType = Literal["full_travel", "no_protrusion"]
MotorShaftLayoutType = Literal["long_shaft", "standard_shaft"]
DriveModeType = Literal["2wd", "awd"]
AxisDriveKindType = Literal["belt", "linear_motor"]
XRailMountType = Literal["front", "top", "bottom", "dual_top_bottom"]
YRailMountType = Literal["top", "inner", "bottom"]
DriveType = Literal["open_loop_stepper", "closed_loop_stepper", "foc_servo"]
AwdSyncMode = Literal["none", "torque_mirror", "position_equalizer"]
InputShaperType = Literal[
    "auto",
    "none",
    "zv",
    "mzv",
    "ei",
    "2hump_ei",
    "3hump_ei",
    "zvdd",
    "smooth_zv",
    "smooth_ei",
    "smooth_flatness",
    "smooth_flatness_zvd",
    "smooth_flatness_ei",
    # Kalico's own polynomial smoothers (``shaper_type: smooth_mzv`` etc. in Kalico's config).
    # ``smooth_zv`` / ``smooth_ei`` above are PrintSim's sin^2 approximations, not these.
    "kalico_smooth_zv",
    "kalico_smooth_mzv",
    "kalico_smooth_ei",
    "kalico_smooth_2hump_ei",
    "kalico_smooth_zvd_ei",
    "kalico_smooth_si",
]
# Firmware whose SHAPER_CALIBRATE automatic pick ``input_shaper: auto`` reproduces: current Klipper
# (since commit c339bb0c, on master 2025-11-21), Klipper before that change, or Kalico (its polynomial
# smoothers first, then MZV / EI / 2HUMP_EI).
ShaperFirmwareType = Literal["klipper", "klipper_legacy", "kalico"]
BeltFreqBedSpreadSource = Literal["fixed", "workspace", "belt_span", "larger"]
FocFeedforwardSource = Literal["internal", "host_table"]
# Which definition of EI, 2HUMP_EI and 3HUMP_EI the shaper fit uses. ``auto``: the rule's own (the damping
# polynomials under klipper and kalico, the closed forms under klipper_legacy). ``closed_form``: Klipper
# before 2025-09-22, Kalico before 2026-11-02. ``polynomial_missing_comma``: the polynomials with
# 3HUMP_EI's table typo (Klipper 2025-09-22 to 2026-03-31, Kalico 2026-11-02 to 2026-11-18).
# ``polynomial``: Klipper since 2026-03-31, Kalico since 2026-11-18.
ShaperEiDefsType = Literal["auto", "closed_form", "polynomial", "polynomial_missing_comma"]
CornerJointType = Literal["rigid", "l_bracket", "blind_joint", "gusset_plate", "corner_cube"]
RailPreloadType = Literal["ZF", "Z0", "Z1", "ZA", "ZB"]
RailQualityType = Literal[
    "budget_generic",
    "midgrade_matched",
    "hiwin_genuine",
    "precision_thk_nsk",
]
RailBlockType = Literal["C", "H"]
RailBackerMaterialType = Literal["none", "steel_4140", "titanium_grade5"]
CFRailMountingType = Literal["auto", "single_wall_bare", "two_wall_clamped_inserts", "metal_inserts"]
BedMountType = Literal[
    "kinematic_3pt",
    "whopping_pochard_kinematic",
    "trident_3pt_standoffs",
    "cnc_kelvin_magnetic",
    "captive_belleville_kinematic",
    "dual_leaf_ti_kinematic",
    "spherical_3pt_ratrig",
    "craz_kinematic_ge5c",
    "rigid_4pt",
    "floating_4pt",
    "silicone_4pt",
    "silicone_4pt_clamped",
    "springs_3pt",
    "springs_4pt",
]
BedSubframeStyleType = Literal[
    "auto",
    "voron_24_twin_2020",
    "trident_t_subframe",
    "v0_cantilever_1515",
    "ratrig_vcore_3pt",
    "vzbot_4rod_carrier",
    "craz_wishbone",
    "generic_twin_rail",
]
FrameFeetType = Literal[
    "rigid_bolted",
    "rubber_feet",
    "anti_vib_pads",
    "hula_feet",
    "sorbothane_50d",
    "paver_on_foam",
    "suspended_lines",
]
BenchSurfaceType = Literal[
    "rigid",
    "concrete_granite",
    "heavy_workbench",
    "wood_desk",
    "light_table",
]
SuspensionLineType = Literal[
    "paracord_550",
    "uhmwpe_braid_200lb",
    "nylon_mono_100lb",
    "steel_cable_1_5mm",
    "bungee_cord_6mm",
]
FrameBallastLocationType = Literal["base", "top", "distributed"]
BearingClearanceType = Literal["C2", "CN", "C3"]
ZProbeType = Literal[
    "static_eddy",
    "cartographer_v3",
    "cartographer_flat",
    "cartographer_low_profile",
    "beacon_revh",
    "beacon_low_profile",
    "klicky_inductive",
    "cnc_tap",
    "printed_tap",
]
AccelerometerSourceType = Literal[
    "auto",
    "toolhead_board",
    "probe_carto",
    "probe_beacon",
    "nozzle",
    "x_carriage",
    "bed",
]
ToolheadBoardPresetType = Literal[
    "none",
    "board_36",
    "board_42",
    "nitehawk_sb",
    "nitehawk_36",
    "ebb36",
    "ebb42",
    "sb2209_can",
    "fly_sht36_v3",
    "nozzle_adxl",
]
ToolheadBoardMountType = Literal[
    "auto",
    "rear_nema14_standoff",
    "rear_nema17_standoff",
    "sb_cowl_internal",
    "top_bracket",
    "cnc_mount",
]
ToolheadBoardMountStyle = Literal[
    "rigid_cnc",
    "printed_standoffs",
    "flexible_clip",
    "loose_screw",
]
ExtruderPresetType = Literal[
    "auto",
    "sherpa_mini",
    "sherpa_micro",
    "orbiter_v2",
    "galileo_2_g2sa",
    "vz_hextrudort_cnc",
    "lgx_lite_v2",
    "cw2_integrated",
    "monolith_worm_integrated",
    "bambu_h2s_integrated",
    "bowden_remote",
]
UmbilicalType = Literal[
    "none",
    "standard",
    "usb_umbilical",
    "can_umbilical",
    "cpap_15mm",
    "cpap_18mm",
    "water_cooled",
    "custom",
]
UmbilicalSupportType = Literal[
    "none",
    "nitinol_wire",
    "piano_wire",
    "pug",
    "pg7_gland",
    "badge_retractor",
    "bungee_cord",
    "flex_boom",
]
CpapSupportType = Literal[
    "none",
    "coroute_umbilical",
    "badge_retractor",
    "bungee_cord",
    "flex_boom",
]
UmbilicalRubbingType = Literal["none", "x_beam", "frame_panel", "gantry_belt"]
ConduitEntryWallType = Literal[
    "auto",
    "rear_center",
    "rear_left",
    "rear_right",
    "top_center",
    "top_rear",
    "left_side",
    "right_side",
    "rear_bottom",
]
ConduitSimModeType = Literal["simple", "detailed"]
BeltRoutingType = Literal["stock_corexy", "monolith_short"]
BeltType = Literal[
    "gt2_6mm",
    "gt2_9mm",
    "gt3_9mm",
    "gt2_10mm",
    "gt3_10mm",
    "gt2_12mm",
    "gt2_15mm",
    "gt2_dual_9mm",
    "3gt_9mm",
    "3gt_12mm",
    "3gt_15mm",
    "at3_10mm",
    "at3_16mm",
    "at3_gen3_16mm",
    "htd3m_15mm",
    "at5_16mm",
    "steel_band_10mm",
    "steel_band_12mm",
    "capstan_ss_7x19_0_8mm",
    "capstan_ss_7x19_1_2mm",
    "capstan_tungsten_0_6mm",
    "capstan_tungsten_0_9mm",
    "capstan_tungsten_1_2mm",
    "capstan_dyneema_sk99_1_0mm",
    "capstan_dyneema_dm20_1_2mm",
    "capstan_vectran_1_0mm",
]
BeltCoreType = Literal["fiberglass", "steel", "aramid", "tungsten", "uhmwpe", "vectran"]
BeltBodyMaterialType = Literal["epdm", "tpu", "steel_band", "wire_rope", "fiber_braid"]
BeltValidationTierType = Literal["proven", "experimental", "theoretical"]
CapstanTerminationType = Literal["clamped_pinned", "friction_wrap"]
CapstanDrumMaterialType = Literal["aluminum_7075", "aluminum_6061", "steel_4140", "pet_cf_printed"]
CapstanGrooveStyleType = Literal["helical_grooved", "smooth_crowned", "v_groove"]

# Commercial open-ended & linear synchronous timing belt catalog
# Sources:
# - Gates PowerGrip GT2/GT3 Synchronous Belt Data Summary (2M/3M/5M tensile modulus ratio 18k:30k:86k lbf/in)
# - Elatech / SIT Type-M open-ended PU steel-cord linear catalogs (C_spez: AT3 10mm=80kN, 16mm=135kN;
#   HTD 3M 15mm=127.5kN; AT5 16mm=280kN)
# - ContiTech Synchroflex AT3 Gen III technical sheet (F_zul 16mm=1002N @ 0.4% -> C_spez~250kN, z_min=20, d_min=20mm)
# - Breco / Mulco contraflexure (reverse-bend back-idler) minimum diameter guidelines
# NOTE: 2GT 6/9/12 mm belts are empirically calibrated against community CoreXY ADXL shaper logs;
# 2GT 15 mm / Dual 9 mm are experimental custom-hardware builds; 3GT / AT3 / HTD3M / AT5 entries are
# THEORETICAL datasheet-extrapolated models (unproven on real CoreXY 3D printers).
#
# Gates fiberglass `ea_static_n` follows PrintDB `tensile_stiffness_n_per_strain`: the Gates Light
# Power & Precision manual Table 6 long-length belting rows (tension at 0.1 % elongation: LL2MGT06
# 3.8 lb -> 16.9 kN, LL2MGT09 5.7 lb -> 25.4 kN, LL3MGT09 8.9 lb -> 39.6 kN) and, for widths the
# table does not list, the SDP/Gates unit-strain modulus (2M 18,000 / 3M 30,000 lb/in per inch of
# width) with its narrow-belt rule (-10 % for 1/4-1/2 in wide; none above 1/2 in). The earlier
# catalog used the underated 18,000 lb/in figure at every width (18.9 kN at 6 mm).
#
# Small-amplitude 40-150 Hz dynamic-to-static stiffness ratio of Gates neoprene/fiberglass belting
# as installed. Fitted 2026-11-26 to controlled same-machine measurements on the Monolith 300 mm
# testbed (10 mm Gates EPDM at 89 N): AWD vs 2WD on one day (178.6 / 114.4 Hz vs 129.0 / 83.2 Hz)
# and a stepper-current sweep in AWD (Y ZV 97.4 -> 111.6 Hz from 1 A to 2.8 A). The nine
# measurements are reproduced within 3.5 % rms; values from 1.6 to 2.0 fit about equally well.
# Earlier values (2.0 on underated statics, then 2.23) were fitted across different machines with
# a 2WD belt routing that was one third too stiff.
# Re-checked 2026-11-30 after the testbed benchmark rows got their weighed joint mass (12 matched-
# shaper points, 9 Y and 3 X): 3.4 % rms at 1.85, minimum 3.3 % at 1.8, and 1.7 to 1.9 fit about
# equally. Y alone prefers about 1.7 and X alone about 2.2; the X gap is an AWD-specific shortfall
# that this factor does not fix (docs/MODEL_CONFIDENCE_AND_REFERENCES.md, Calibration History).
GATES_FIBERGLASS_DYNAMIC_STIFFENING = 1.85
# GT3 (2MGT) softer base elastomer vs 2GT EPDM at matched tension (Monolith shootout: 110.6 Hz vs
# 113.8 Hz ZV), applied on top of the family ratio above.
GT3_2MGT_DYNAMIC_STIFFENING = round(GATES_FIBERGLASS_DYNAMIC_STIFFENING * 0.97, 4)

BELT_CATALOG: dict[str, dict[str, Any]] = {
    "gt2_6mm": {
        "id": "gt2_6mm",
        "label": "Gates 2GT 6mm",
        "profile_family": "2gt",
        "pitch_mm": 2.0,
        "width_mm": 6.0,
        "hardware_width_mm": 6.0,
        "default_core": "fiberglass",
        "body_material": "epdm",
        "ea_static_n": 16900.0,  # Gates Table 6 LL2MGT06: 3.8 lb at 0.1 % elongation (PrintDB gates-2gt-6mm-ll)
        "dynamic_stiffening_factor": GATES_FIBERGLASS_DYNAMIC_STIFFENING,
        "ea_default_core_n": 16900.0 * GATES_FIBERGLASS_DYNAMIC_STIFFENING,  # ea_static_n * dynamic_stiffening_factor
        "linear_mass_kg_m": 0.0083,
        "max_working_tension_n": 58.0,
        "tooth_shear_k_n_per_m_mm": 32934.4,  # 3D Tet10 pitch-cell FEA k_t_full (data/touchstones/belt_pitch_cell_fea.json)
        "min_pulley_teeth": 16,
        "min_back_idler_mm": 12.0,
        "max_temp_c": 110.0,
        "cost_usd_per_m": 4.50,
        "validation_tier": "proven",
        "theoretical_summary": "Gates PowerGrip 2GT 6mm (16.9 kN quasi-static datasheet EA x 1.85 dynamic small-amplitude factor, Costello cord micromechanics & 3D Tet10 pitch-cell FEA).",
        "practical_issues": [],
    },
    "gt2_9mm": {
        "id": "gt2_9mm",
        "label": "Gates 2GT 9mm",
        "profile_family": "2gt",
        "pitch_mm": 2.0,
        "width_mm": 9.0,
        "hardware_width_mm": 9.0,
        "default_core": "fiberglass",
        "body_material": "epdm",
        "ea_static_n": 25500.0,  # Gates Table 6 LL2MGT09: 5.7 lb at 0.1 % elongation = 25.4 kN (PrintDB gates-2gt-9mm-ll)
        "dynamic_stiffening_factor": GATES_FIBERGLASS_DYNAMIC_STIFFENING,
        "ea_default_core_n": 25500.0 * GATES_FIBERGLASS_DYNAMIC_STIFFENING,  # ea_static_n * dynamic_stiffening_factor
        "linear_mass_kg_m": 0.01245,
        "max_working_tension_n": 92.8,
        "tooth_shear_k_n_per_m_mm": 32934.4,
        "min_pulley_teeth": 16,
        "min_back_idler_mm": 12.0,
        "max_temp_c": 110.0,
        "cost_usd_per_m": 6.50,
        "validation_tier": "proven",
        "theoretical_summary": "Gates PowerGrip 2GT 9mm (25.5 kN quasi-static datasheet EA x 1.85 dynamic factor, Costello cord micromechanics & 3D Tet10 pitch-cell FEA).",
        "practical_issues": [],
    },
    "gt2_10mm": {
        "id": "gt2_10mm",
        "label": "Gates 2GT 10mm (Monolith)",
        "profile_family": "2gt",
        "pitch_mm": 2.0,
        "width_mm": 10.0,
        "hardware_width_mm": 10.0,
        "default_core": "fiberglass",
        "body_material": "epdm",
        "ea_static_n": 28300.0,  # 10/9 x the 9 mm value (PrintDB gates-2gt-10mm-ll)
        "dynamic_stiffening_factor": GATES_FIBERGLASS_DYNAMIC_STIFFENING,
        "ea_default_core_n": 28300.0 * GATES_FIBERGLASS_DYNAMIC_STIFFENING,  # ea_static_n * dynamic_stiffening_factor
        "linear_mass_kg_m": 0.01236,  # Scale-weighed Monolith 2x1658 mm = 41.0 g (12.36 g/m)
        "max_working_tension_n": 105.0,
        "tooth_shear_k_n_per_m_mm": 32934.4,
        "elastomer_seating_factor": 1.0,
        "rolling_drag_mult": 1.0,
        "min_pulley_teeth": 16,
        "min_back_idler_mm": 12.0,
        "max_temp_c": 110.0,
        "cost_usd_per_m": 7.20,
        "validation_tier": "proven",
        "theoretical_summary": "Gates PowerGrip 2GT 10mm EPDM fiberglass (scale-weighed 12.36 g/m; Monolith Road-to-50k baseline: 113.8 Hz ZV @ 283 Hz / ~89 N).",
        "practical_issues": [],
    },
    "gt3_9mm": {
        "id": "gt3_9mm",
        "label": "Gates GT3 (2MGT) 9mm",
        "profile_family": "2mgt",
        "pitch_mm": 2.0,
        "width_mm": 9.0,
        "hardware_width_mm": 9.0,
        "default_core": "fiberglass",
        "body_material": "epdm",
        "ea_static_n": 25500.0,  # 9/10 width-scaled from Monolith GT3 10mm (same 2MGT fiberglass cords as 2GT 9mm)
        "dynamic_stiffening_factor": GT3_2MGT_DYNAMIC_STIFFENING,
        "ea_default_core_n": 25500.0 * GT3_2MGT_DYNAMIC_STIFFENING,
        "linear_mass_kg_m": 0.01349,  # 9/10 width-scaled from scale-weighed Monolith GT3 10mm (14.99 g/m)
        "max_working_tension_n": 94.5,
        "tooth_shear_k_n_per_m_mm": 32934.4,
        "elastomer_seating_factor": 0.90,
        "rolling_drag_mult": 1.18,
        "min_pulley_teeth": 16,
        "min_back_idler_mm": 12.0,
        "max_temp_c": 110.0,
        "cost_usd_per_m": 7.50,
        "validation_tier": "proven",
        "theoretical_summary": "Gates PowerGrip GT3 (2MGT) 9mm fiberglass (13.49 g/m; softer GT3 elastomer compound with 0.90x seating factor & 1.18x rolling drag, width-scaled from Monolith 10mm GT3 shootout).",
        "practical_issues": [
            "Softer base elastomer requires higher tension/elongation to reach cord stiffness and increases pulley rolling resistance.",
        ],
    },
    "gt3_10mm": {
        "id": "gt3_10mm",
        "label": "Gates GT3 (2MGT) 10mm",
        "profile_family": "2mgt",
        "pitch_mm": 2.0,
        "width_mm": 10.0,
        "hardware_width_mm": 10.0,
        "default_core": "fiberglass",
        "body_material": "epdm",
        "ea_static_n": 28300.0,  # Same tension cords as 2GT 10 mm; softer elastomer enters through the dynamic ratio
        "dynamic_stiffening_factor": GT3_2MGT_DYNAMIC_STIFFENING,
        "ea_default_core_n": 28300.0 * GT3_2MGT_DYNAMIC_STIFFENING,  # ea_static_n * dynamic_stiffening_factor
        "linear_mass_kg_m": 0.01499,  # Scale-weighed Monolith 2x1658 mm = 49.7 g (14.99 g/m)
        "max_working_tension_n": 105.0,
        "tooth_shear_k_n_per_m_mm": 32934.4,  # 2GT Tet10 k_t_full; softer GT3 compound enters via elastomer_seating_factor=0.90
        "elastomer_seating_factor": 0.90,  # Softer elastomer needs more tension/elongation to reach cord stiffness
        "rolling_drag_mult": 1.18,  # Higher pulley-wrap hysteresis & rolling resistance (Monolith belt shootout)
        "min_pulley_teeth": 16,
        "min_back_idler_mm": 12.0,
        "max_temp_c": 110.0,
        "cost_usd_per_m": 8.00,
        "validation_tier": "proven",
        "theoretical_summary": "Gates GT3 2MGT 10mm (scale-weighed 14.99 g/m; Monolith matched-tension shootout: 110.6 Hz ZV @ 257 Hz pluck vs 113.8 Hz for GT2 EPDM due to softer base elastomer & higher rolling drag).",
        "practical_issues": [
            "Softer base elastomer requires higher tension/elongation to match GT2 EPDM cord stiffness and increases pulley rolling resistance.",
        ],
    },
    "gt2_12mm": {
        "id": "gt2_12mm",
        "label": "Gates 2GT 12mm",
        "profile_family": "2gt",
        "pitch_mm": 2.0,
        "width_mm": 12.0,
        "hardware_width_mm": 12.0,
        "default_core": "fiberglass",
        "body_material": "epdm",
        "ea_static_n": 34000.0,  # 2M modulus 18,000 lb/in per inch x 12/25.4 x 0.90 narrow-belt factor
        "dynamic_stiffening_factor": GATES_FIBERGLASS_DYNAMIC_STIFFENING,
        "ea_default_core_n": 34000.0 * GATES_FIBERGLASS_DYNAMIC_STIFFENING,  # ea_static_n * dynamic_stiffening_factor
        "linear_mass_kg_m": 0.0166,
        "max_working_tension_n": 127.6,
        "tooth_shear_k_n_per_m_mm": 32934.4,
        "min_pulley_teeth": 16,
        "min_back_idler_mm": 12.0,
        "max_temp_c": 110.0,
        "cost_usd_per_m": 8.50,
        "validation_tier": "proven",
        "theoretical_summary": "Gates PowerGrip 2GT 12mm (34.0 kN quasi-static EA from the Gates narrow-belt rule x 1.85 dynamic factor) on high-tension AWD CoreXY builds.",
        "practical_issues": [
            "Requires 12 mm pulleys/idlers, double-shear motor supports, and taller XY-joint belt paths than stock 6 mm Voron kits.",
        ],
    },
    "gt2_15mm": {
        "id": "gt2_15mm",
        "label": "Gates 2GT 15mm",
        "profile_family": "2gt",
        "pitch_mm": 2.0,
        "width_mm": 15.0,
        "hardware_width_mm": 15.0,
        "default_core": "fiberglass",
        "body_material": "epdm",
        "ea_static_n": 47250.0,  # 2M modulus 18,000 lb/in per inch x 15/25.4 (wider than 1/2 in: no narrow-belt factor)
        "dynamic_stiffening_factor": GATES_FIBERGLASS_DYNAMIC_STIFFENING,
        "ea_default_core_n": 47250.0 * GATES_FIBERGLASS_DYNAMIC_STIFFENING,  # ea_static_n * dynamic_stiffening_factor
        "linear_mass_kg_m": 0.02075,
        "max_working_tension_n": 162.0,
        "tooth_shear_k_n_per_m_mm": 32934.4,
        "min_pulley_teeth": 16,
        "min_back_idler_mm": 12.0,
        "max_temp_c": 110.0,
        "cost_usd_per_m": 11.50,
        "validation_tier": "experimental",
        "theoretical_summary": "Experimental (extrapolated from Gates 2GT per-mm stiffness): rarely built on 3D printers due to custom wide-belt hardware.",
        "practical_issues": [
            "Scarce 15 mm 2GT pulleys and flanged idlers; requires custom CNC XY-joints and +6 mm taller belt stacks over 9 mm.",
            "High radial belt loads (>80–120 N) bend standard 5 mm NEMA17 shafts and overload F695 bearings without double-shear live shafts.",
            "Limited empirical shaper benchmarks compared to 6/9/12 mm 2GT.",
        ],
    },
    "gt2_dual_9mm": {
        "id": "gt2_dual_9mm",
        "label": "Dual Parallel Gates 2GT 9mm (18mm eff.)",
        "profile_family": "2gt",
        "pitch_mm": 2.0,
        "width_mm": 18.0,
        "hardware_width_mm": 20.0,
        "default_core": "fiberglass",
        "body_material": "epdm",
        "ea_static_n": 51000.0,  # 2 x the 9 mm value (ideal load sharing)
        "dynamic_stiffening_factor": GATES_FIBERGLASS_DYNAMIC_STIFFENING,
        "ea_default_core_n": 51000.0 * GATES_FIBERGLASS_DYNAMIC_STIFFENING,  # ea_static_n * dynamic_stiffening_factor
        "linear_mass_kg_m": 0.0249,
        "max_working_tension_n": 185.6,
        "tooth_shear_k_n_per_m_mm": 32934.4,
        "min_pulley_teeth": 16,
        "min_back_idler_mm": 12.0,
        "max_temp_c": 110.0,
        "cost_usd_per_m": 13.00,
        "validation_tier": "experimental",
        "theoretical_summary": "Experimental parallel-belt concept (ideal 2× 9 mm load sharing assumed; real tension mismatch reduces effective stiffness).",
        "practical_issues": [
            "Equalizing static tension between two parallel 9 mm loops is difficult; mismatch shifts load onto one belt and causes tracking drift.",
            "Needs ~20 mm tall stacked pulley/idler assemblies, long double-shear shafts, and custom dual-track carriage clamps.",
            "Double belt count doubles routing complexity and axial motor/frame preload.",
        ],
    },
    "3gt_9mm": {
        "id": "3gt_9mm",
        "label": "Gates 3GT (3MGT) 9mm",
        "profile_family": "3gt",
        "pitch_mm": 3.0,
        "width_mm": 9.0,
        "hardware_width_mm": 9.0,
        "default_core": "fiberglass",
        "body_material": "epdm",
        "ea_static_n": 39600.0,  # Gates Table 6 LL3MGT09: 8.9 lb at 0.1 % elongation (PrintDB gates-3gt-9mm)
        "dynamic_stiffening_factor": GATES_FIBERGLASS_DYNAMIC_STIFFENING,
        "ea_default_core_n": 39600.0 * GATES_FIBERGLASS_DYNAMIC_STIFFENING,  # ea_static_n * dynamic_stiffening_factor
        "linear_mass_kg_m": 0.0206,  # Gates long-length 3MR glass-fibre belting, 2.29 g/m per mm width (Sonic Tension Meter manual p. 9; PrintDB gates-3gt-9mm)
        "max_working_tension_n": 180.0,
        "tooth_shear_k_n_per_m_mm": 41378.2,  # 3D Tet10 pitch-cell FEA k_t_full (3GT)
        "min_pulley_teeth": 14,
        "min_back_idler_mm": 20.0,
        "max_temp_c": 100.0,
        "cost_usd_per_m": 9.50,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (datasheet-extrapolated from Gates 3GT tensile ratios; not empirically validated on CoreXY 3D printers).",
        "practical_issues": [
            "Coarser 3 mm tooth pitch increases tooth-mesh VFA ripple and chordal polygon action on small pulleys vs. 2GT.",
            "1.5× larger pulley diameter at the same tooth count (60 mm/rev @ 20T) reduces stepper force per N·m and microstep resolution by 33%.",
            "Requires ≥20 mm OD smooth back-idlers for reverse-bend life, forcing oversized CoreXY idler housings.",
            "3GT pulleys, clamps, and open-ended 9 mm belts have minimal off-the-shelf 3D printer ecosystem support.",
        ],
    },
    "3gt_12mm": {
        "id": "3gt_12mm",
        "label": "Gates 3GT (3MGT) 12mm",
        "profile_family": "3gt",
        "pitch_mm": 3.0,
        "width_mm": 12.0,
        "hardware_width_mm": 12.0,
        "default_core": "fiberglass",
        "body_material": "epdm",
        "ea_static_n": 56500.0,  # Between the Table 6 9 mm and 15 mm rows; 3M modulus x 12/25.4 x 0.90 gives 56.7 kN
        "dynamic_stiffening_factor": GATES_FIBERGLASS_DYNAMIC_STIFFENING,
        "ea_default_core_n": 56500.0 * GATES_FIBERGLASS_DYNAMIC_STIFFENING,  # ea_static_n * dynamic_stiffening_factor
        "linear_mass_kg_m": 0.0275,  # Gates long-length 3MR glass-fibre belting, 2.29 g/m per mm width (Sonic Tension Meter manual p. 9; PrintDB gates-3gt-12mm)
        "max_working_tension_n": 240.0,
        "tooth_shear_k_n_per_m_mm": 41378.2,
        "min_pulley_teeth": 14,
        "min_back_idler_mm": 20.0,
        "max_temp_c": 100.0,
        "cost_usd_per_m": 12.50,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (datasheet-extrapolated from Gates 3GT tensile ratios; not empirically validated on CoreXY 3D printers).",
        "practical_issues": [
            "Coarser 3 mm tooth pitch worsens VFA surface ripple and chordal polygon excitation relative to 2GT.",
            "Larger 3 mm-pitch pulleys (60 mm/rev @ 20T) cut motor mechanical advantage & step resolution by 1.5× without gear reduction.",
            "Requires ≥20 mm smooth back-idlers and heavy custom CNC double-shear brackets for 12 mm-wide 3GT hardware.",
            "Higher belt mass (27.5 g/m) and bending resistance add parasitic drag on NEMA17 drives.",
        ],
    },
    "3gt_15mm": {
        "id": "3gt_15mm",
        "label": "Gates 3GT (3MGT) 15mm",
        "profile_family": "3gt",
        "pitch_mm": 3.0,
        "width_mm": 15.0,
        "hardware_width_mm": 15.0,
        "default_core": "fiberglass",
        "body_material": "epdm",
        "ea_static_n": 73400.0,  # Gates Table 6 LL3MGT15: 16.5 lb at 0.1 % elongation (PrintDB gates-3gt-15mm)
        "dynamic_stiffening_factor": GATES_FIBERGLASS_DYNAMIC_STIFFENING,
        "ea_default_core_n": 73400.0 * GATES_FIBERGLASS_DYNAMIC_STIFFENING,  # ea_static_n * dynamic_stiffening_factor
        "linear_mass_kg_m": 0.0344,  # Gates long-length 3MR glass-fibre belting, 2.29 g/m per mm width (Sonic Tension Meter manual p. 9; PrintDB gates-3gt-15mm)
        "max_working_tension_n": 300.0,
        "tooth_shear_k_n_per_m_mm": 41378.2,
        "min_pulley_teeth": 14,
        "min_back_idler_mm": 20.0,
        "max_temp_c": 100.0,
        "cost_usd_per_m": 15.50,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (datasheet-extrapolated from Gates 3GT catalogs; unproven on real CoreXY printers).",
        "practical_issues": [
            "3 mm tooth pitch degrades fine VFA surface quality and cuts stepper torque advantage by 1.5× vs. 20T 2GT.",
            "Requires ≥20 mm OD back-idlers, 15 mm custom CNC pulleys/idlers, and rigid live-shaft mounts — does not fit standard Voron/VzBot frames.",
            "Heavy 34.4 g/m belt mass and high bending stiffness increase bearing friction and frame preload.",
        ],
    },
    "at3_10mm": {
        "id": "at3_10mm",
        "label": "Breco/Elatech AT3 10mm (Steel/TPU)",
        "profile_family": "at3",
        "pitch_mm": 3.0,
        "width_mm": 10.0,
        "hardware_width_mm": 10.0,
        "default_core": "steel",
        "body_material": "tpu",
        "ea_static_n": 80000.0,  # Exact Elatech/SIT C_spez = 80 kN (Hookean steel cords -> dynamic factor 1.0)
        "dynamic_stiffening_factor": 1.0,
        "ea_default_core_n": 80000.0,
        "linear_mass_kg_m": 0.0220,
        "max_working_tension_n": 320.0,
        "tooth_shear_k_n_per_m_mm": 108743.3,  # 3D Tet10 pitch-cell FEA k_t_full (AT3 92 ShA TPU)
        "min_pulley_teeth": 20,
        "min_back_idler_mm": 20.0,
        "max_temp_c": 80.0,
        "cost_usd_per_m": 14.00,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (extrapolated from Breco/Elatech linear-actuator C_spez datasheets; unproven in high-reversal CoreXY 3D printers).",
        "practical_issues": [
            "Steel cords suffer rapid reverse-bend (contraflexure) fatigue in CoreXY serpentine paths unless every smooth back-idler is ≥20 mm OD and pulleys ≥20T.",
            "92 ShA TPU polyurethane softens sharply above 55 °C chamber temperature (tooth cold-flow & stiffness loss), unlike EPDM 2GT.",
            "3 mm pitch at ≥20T gives ≥60 mm/rev (1.5× coarser than 20T 2GT), hurting VFA surface quality and reducing motor thrust per N·m by 33%.",
            "Stiff steel-cord tracking requires precision-crowned/flanged CNC pulleys and oversized custom XY-joints.",
        ],
    },
    "at3_16mm": {
        "id": "at3_16mm",
        "label": "Breco/Elatech AT3 16mm (Steel/TPU)",
        "profile_family": "at3",
        "pitch_mm": 3.0,
        "width_mm": 16.0,
        "hardware_width_mm": 16.0,
        "default_core": "steel",
        "body_material": "tpu",
        "ea_default_core_n": 135000.0,
        "linear_mass_kg_m": 0.0352,
        "max_working_tension_n": 540.0,
        "tooth_shear_k_n_per_m_mm": 108743.3,
        "min_pulley_teeth": 20,
        "min_back_idler_mm": 20.0,
        "max_temp_c": 80.0,
        "cost_usd_per_m": 21.00,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (extrapolated from Breco/Elatech linear-actuator C_spez datasheets; unproven in CoreXY 3D printers).",
        "practical_issues": [
            "Steel cords fracture under CoreXY reverse-bending unless smooth back-idlers are ≥20 mm OD and pulleys ≥20T (19.1 mm PD).",
            "92 ShA TPU body softens above 55 °C enclosed chamber temps, losing tooth shear stiffness and creeping under preload.",
            "16 mm belt width + ≥20 mm idlers require a ground-up CNC gantry redesign (massive stack height, 6–8 mm double-shear live shafts).",
            "60 mm/rev @ 20T (3 mm pitch) worsens VFA ripple and reduces stepper mechanical advantage by 1.5×; heavy 35 g/m belt mass.",
        ],
    },
    "at3_gen3_16mm": {
        "id": "at3_gen3_16mm",
        "label": "ContiTech AT3 Gen III 16mm (HD Steel/TPU)",
        "profile_family": "at3_gen3",
        "pitch_mm": 3.0,
        "width_mm": 16.0,
        "hardware_width_mm": 16.0,
        "default_core": "steel",
        "body_material": "tpu",
        "ea_default_core_n": 250000.0,
        "linear_mass_kg_m": 0.0420,
        "max_working_tension_n": 1002.0,
        "tooth_shear_k_n_per_m_mm": 119617.6,  # 1.10 x AT3 Tet10 k_t_full
        "min_pulley_teeth": 20,
        "min_back_idler_mm": 20.0,
        "max_temp_c": 80.0,
        "cost_usd_per_m": 34.00,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical upper-bound model (extrapolated from ContiTech Synchroflex Gen III C_spez; never validated in 3D printer CoreXY motion).",
        "practical_issues": [
            "High-density steel cords demand ≥20 mm OD smooth back-idlers (≥25 mm recommended) and ≥20T pulleys to avoid rapid contraflexure wire fatigue.",
            "92 ShA TPU matrix loses up to 30–65% tooth stiffness in 65–80 °C ABS/ASA chambers and can cold-flow in clamps.",
            "3 mm pitch @ ≥20T (60 mm/rev) reduces stepper torque advantage by 33% and introduces coarser tooth-mesh VFA artifacts.",
            "Very high bending stiffness, 42 g/m linear mass, expensive industrial pulleys/clamps, and requires CNC frame/gantry mounts capable of >150 N preload.",
        ],
    },
    "htd3m_15mm": {
        "id": "htd3m_15mm",
        "label": "Elatech HTD 3M 15mm (Steel/TPU)",
        "profile_family": "htd3m",
        "pitch_mm": 3.0,
        "width_mm": 15.0,
        "hardware_width_mm": 15.0,
        "default_core": "steel",
        "body_material": "tpu",
        "ea_default_core_n": 127500.0,
        "linear_mass_kg_m": 0.0300,
        "max_working_tension_n": 510.0,
        "tooth_shear_k_n_per_m_mm": 95694.1,  # 0.88 x AT3 Tet10 k_t_full
        "min_pulley_teeth": 20,
        "min_back_idler_mm": 30.0,
        "max_temp_c": 80.0,
        "cost_usd_per_m": 18.50,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (extrapolated from Elatech HTD 3M steel/TPU industrial catalogs; unproven on 3D printers).",
        "practical_issues": [
            "Requires ≥30 mm OD smooth back-idlers for reverse-bend steel-cord life — practically incompatible with compact CoreXY XY-joint geometry.",
            "HTD semicircular tooth profile has noticeably higher reversal backlash than 2GT/3GT/AT3 unless zero-clearance pulleys are custom-cut.",
            "92 ShA TPU softens above 55 °C chamber temperatures and 60 mm/rev (20T) reduces stepper resolution & torque advantage by 1.5×.",
        ],
    },
    "at5_16mm": {
        "id": "at5_16mm",
        "label": "Breco/Elatech AT5 16mm (Heavy Steel/TPU)",
        "profile_family": "at5",
        "pitch_mm": 5.0,
        "width_mm": 16.0,
        "hardware_width_mm": 16.0,
        "default_core": "steel",
        "body_material": "tpu",
        "ea_default_core_n": 280000.0,
        "linear_mass_kg_m": 0.0544,
        "max_working_tension_n": 1120.0,
        "tooth_shear_k_n_per_m_mm": 125054.8,  # 1.15 x AT3 Tet10 k_t_full
        "min_pulley_teeth": 20,
        "min_back_idler_mm": 60.0,
        "max_temp_c": 80.0,
        "cost_usd_per_m": 26.00,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical CNC upper-bound benchmark only (extrapolated from heavy industrial AT5 datasheets; completely impractical on standard CoreXY printers).",
        "practical_issues": [
            "Requires ≥60 mm OD smooth back-idlers and ≥20T pulleys (31.8 mm PD) — impossible inside Voron/VzBot-scale CoreXY gantries.",
            "5 mm pitch @ 20T gives 100 mm/rev (2.5× coarser than 20T 2GT), destroying step resolution and stepper torque advantage without planetary gearboxes.",
            "Severe 5 mm tooth-pitch chordal/VFA artifacts and heavy 54.4 g/m belt mass + stiffness drag.",
            "92 ShA TPU body softens above 55 °C enclosed chamber temperatures.",
        ],
    },
    "steel_band_10mm": {
        "id": "steel_band_10mm",
        "label": "301 SS Steel Band 10mm × 0.051mm",
        "profile_family": "steel_band",
        "pitch_mm": 2.0,
        "width_mm": 10.0,
        "hardware_width_mm": 10.0,
        "thickness_mm": 0.051,
        "youngs_modulus_pa": 193.0e9,
        "default_core": "steel",
        "body_material": "steel_band",
        "ea_static_n": 98430.0,  # 301 Full-Hard SS: E = 193 GPa * (10 mm * 0.051 mm) = 98.43 kN (Hookean)
        "dynamic_stiffening_factor": 1.0,
        "ea_default_core_n": 98430.0,
        "linear_mass_kg_m": 0.00403,  # 7900 kg/m^3 * 0.51 mm^2 = 4.03 g/m
        "max_working_tension_n": 100.0,
        "tooth_shear_k_n_per_m_mm": 1_000_000.0,  # Direct clamped/pinned capstan: zero elastomer tooth shear
        "rolling_drag_mult": 0.72,
        "min_pulley_teeth": 40,  # 25.5 mm pitch diameter -> D/t = 500 (Belt Technologies high-cycle rule)
        "min_back_idler_mm": 25.5,
        "max_temp_c": 300.0,
        "cost_usd_per_m": 28.00,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (Belt Technologies 301 Full-Hard SS 0.002 in × 10 mm strip: EA = 98.4 kN, zero tooth shear, zero thermal softening, 4.03 g/m).",
        "practical_issues": [
            "Requires ≥25.5 mm OD crowned/pinned pulleys and smooth idlers (D/t ≥ 500; ≥32 mm for >10^6 cycles) to stay below 301 SS bending-fatigue stress (sigma_b = E*t/D).",
            "Needs precision-crowned pulleys, rigid alignment, and pinned/clamped drum terminations — cannot run on standard 20T toothed GT2 pulleys.",
            "Very low intrinsic metal damping (~0.012 vs ~0.044 for EPDM) demands closed-loop servo velocity damping or well-tuned input smoothing.",
        ],
    },
    "steel_band_12mm": {
        "id": "steel_band_12mm",
        "label": "301 SS Steel Band 12mm × 0.076mm",
        "profile_family": "steel_band",
        "pitch_mm": 2.0,
        "width_mm": 12.0,
        "hardware_width_mm": 12.0,
        "thickness_mm": 0.076,
        "youngs_modulus_pa": 193.0e9,
        "default_core": "steel",
        "body_material": "steel_band",
        "ea_static_n": 176000.0,  # 301 Full-Hard SS: E = 193 GPa * (12 mm * 0.076 mm) = 176.0 kN (Hookean)
        "dynamic_stiffening_factor": 1.0,
        "ea_default_core_n": 176000.0,
        "linear_mass_kg_m": 0.00720,  # 7900 kg/m^3 * 0.912 mm^2 = 7.20 g/m
        "max_working_tension_n": 180.0,
        "tooth_shear_k_n_per_m_mm": 1_000_000.0,  # Direct clamped/pinned capstan: zero elastomer tooth shear
        "rolling_drag_mult": 0.72,
        "min_pulley_teeth": 60,  # 38.2 mm pitch diameter -> D/t = 502 (Belt Technologies high-cycle rule)
        "min_back_idler_mm": 38.0,
        "max_temp_c": 300.0,
        "cost_usd_per_m": 38.00,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (Belt Technologies 301 Full-Hard SS 0.003 in × 12 mm strip: EA = 176 kN, zero tooth shear, zero thermal softening, 7.20 g/m).",
        "practical_issues": [
            "Requires ≥38 mm OD crowned/pinned pulleys and idlers (D/t ≥ 500; ≥48 mm for >10^6 cycles) — requires oversized custom XY-joint drums and servo drives.",
            "Large ~38–48 mm drive drums demand high-RPM low-inertia BLDC/AC servos rather than NEMA 17 steppers.",
            "Very low intrinsic metal damping (~0.012) requires closed-loop servo damping or input smoothing.",
        ],
    },
    "capstan_ss_7x19_0_8mm": {
        "id": "capstan_ss_7x19_0_8mm",
        "label": "304 SS Wire Rope 0.8mm (7×19)",
        "profile_family": "wire_rope",
        "wire_construction": "7x19",
        "pitch_mm": 2.0,
        "width_mm": 0.8,
        "cable_diameter_mm": 0.8,
        "hardware_width_mm": 6.0,
        "youngs_modulus_pa": 193.0e9,
        "default_core": "steel",
        "body_material": "wire_rope",
        "ea_static_n": 25000.0,
        "dynamic_stiffening_factor": 1.0,
        "ea_default_core_n": 25000.0,
        "linear_mass_kg_m": 0.00232,
        "max_working_tension_n": 75.0,
        "tooth_shear_k_n_per_m_mm": 1_000_000.0,
        "rolling_drag_mult": 0.78,
        "min_pulley_teeth": 32,  # >= 20.0 mm root diameter (Sava D/d >= 25 for 7x19)
        "min_back_idler_mm": 20.0,
        "max_temp_c": 300.0,
        "cost_usd_per_m": 2.20,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (Sava 7×19 AISI 304 SS 0.80 mm wire rope: EA = 25.0 kN, 2.32 g/m, Werkmeister-Slocum wrap coupling, zero elastomer tooth shear, CTE 16.5 ppm/K).",
        "practical_issues": [
            "Requires ≥20 mm grooved sheaves and capstan drums (D/d ≥ 25) to avoid rapid outer-wire bending fatigue.",
            "Helical drum winding introduces a fleet angle — keep ≤2.0° (grooved) or use a translating drum.",
            "Lower intrinsic damping (~0.022 vs ~0.044 for EPDM) benefits from closed-loop FOC damping or input smoothing.",
        ],
    },
    "capstan_ss_7x19_1_2mm": {
        "id": "capstan_ss_7x19_1_2mm",
        "label": "304 SS Wire Rope 1.2mm (7×19)",
        "profile_family": "wire_rope",
        "wire_construction": "7x19",
        "pitch_mm": 2.0,
        "width_mm": 1.2,
        "cable_diameter_mm": 1.2,
        "hardware_width_mm": 6.0,
        "youngs_modulus_pa": 193.0e9,
        "default_core": "steel",
        "body_material": "wire_rope",
        "ea_static_n": 56000.0,
        "dynamic_stiffening_factor": 1.0,
        "ea_default_core_n": 56000.0,
        "linear_mass_kg_m": 0.00520,
        "max_working_tension_n": 180.0,
        "tooth_shear_k_n_per_m_mm": 1_000_000.0,
        "rolling_drag_mult": 0.80,
        "min_pulley_teeth": 48,  # >= 30.0 mm root diameter (Sava D/d >= 25 for 7x19)
        "min_back_idler_mm": 30.0,
        "max_temp_c": 300.0,
        "cost_usd_per_m": 2.80,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (Sava/Loos 7×19 AISI 304 SS 1.20 mm / 3/64\" wire rope: EA = 56.0 kN, 5.20 g/m, zero elastomer tooth shear, CTE 16.5 ppm/K).",
        "practical_issues": [
            "Requires ≥30 mm grooved sheaves and drums (D/d ≥ 25); pair with a 2-stage capstan reducer or high-torque servos.",
            "Helical drum winding requires fleet angle ≤2.0° and rigid tensioner clamps.",
            "Lower intrinsic damping (~0.022) demands tuned input smoothing or FOC servo velocity damping.",
        ],
    },
    "capstan_tungsten_0_6mm": {
        "id": "capstan_tungsten_0_6mm",
        "label": "Tungsten Cable 0.61mm (7×19)",
        "profile_family": "wire_rope",
        "wire_construction": "7x19",
        "pitch_mm": 2.0,
        "width_mm": 0.61,
        "cable_diameter_mm": 0.61,
        "hardware_width_mm": 6.0,
        "youngs_modulus_pa": 405.0e9,
        "default_core": "tungsten",
        "body_material": "wire_rope",
        "ea_static_n": 30700.0,
        "dynamic_stiffening_factor": 1.0,
        "ea_default_core_n": 30700.0,
        "linear_mass_kg_m": 0.00328,
        "max_working_tension_n": 90.0,
        "tooth_shear_k_n_per_m_mm": 1_000_000.0,
        "rolling_drag_mult": 0.76,
        "min_pulley_teeth": 25,  # >= 15.2 mm root diameter (D/d >= 25)
        "min_back_idler_mm": 15.2,
        "max_temp_c": 350.0,
        "cost_usd_per_m": 18.00,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (Sava 7×19 miniature tungsten cable 0.61 mm / 0.024\": E_w = 405 GPa -> EA = 30.7 kN, 3.28 g/m, compact ≥15.2 mm sheaves, zero tooth shear).",
        "practical_issues": [
            "Expensive specialty surgical/robotics cable; must be swaged or clamped carefully to prevent birdcaging.",
            "Low tungsten CTE (4.5 ppm/K) increases preload tension in heated aluminum chambers.",
            "Requires ≥15.2 mm grooved sheaves (D/d ≥ 25) and fleet angle ≤2.0°.",
        ],
    },
    "capstan_tungsten_0_9mm": {
        "id": "capstan_tungsten_0_9mm",
        "label": "Tungsten Cable 0.91mm (7×19)",
        "profile_family": "wire_rope",
        "wire_construction": "7x19",
        "pitch_mm": 2.0,
        "width_mm": 0.91,
        "cable_diameter_mm": 0.91,
        "hardware_width_mm": 6.0,
        "youngs_modulus_pa": 405.0e9,
        "default_core": "tungsten",
        "body_material": "wire_rope",
        "ea_static_n": 68200.0,
        "dynamic_stiffening_factor": 1.0,
        "ea_default_core_n": 68200.0,
        "linear_mass_kg_m": 0.00730,
        "max_working_tension_n": 200.0,
        "tooth_shear_k_n_per_m_mm": 1_000_000.0,
        "rolling_drag_mult": 0.76,
        "min_pulley_teeth": 36,  # >= 22.8 mm root diameter (D/d >= 25)
        "min_back_idler_mm": 22.8,
        "max_temp_c": 350.0,
        "cost_usd_per_m": 28.00,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (Sava 7×19 miniature tungsten cable 0.91 mm / 0.036\": EA = 68.2 kN at 7.30 g/m, zero tooth shear, zero chordal VFA, zero thermal softening).",
        "practical_issues": [
            "Requires ≥22.8 mm grooved sheaves and drums (D/d ≥ 25) plus swaged or double-clamped terminations.",
            "Low tungsten CTE (4.5 ppm/K) causes preload rise inside heated aluminum enclosures.",
            "Low metal damping (~0.020) benefits from closed-loop FOC damping or tuned input smoothing.",
        ],
    },
    "capstan_tungsten_1_2mm": {
        "id": "capstan_tungsten_1_2mm",
        "label": "Tungsten Cable 1.2mm (7×49)",
        "profile_family": "wire_rope",
        "wire_construction": "7x49",
        "pitch_mm": 2.0,
        "width_mm": 1.2,
        "cable_diameter_mm": 1.2,
        "hardware_width_mm": 6.0,
        "youngs_modulus_pa": 405.0e9,
        "default_core": "tungsten",
        "body_material": "wire_rope",
        "ea_static_n": 100600.0,
        "dynamic_stiffening_factor": 1.0,
        "ea_default_core_n": 100600.0,
        "linear_mass_kg_m": 0.01175,
        "max_working_tension_n": 260.0,
        "tooth_shear_k_n_per_m_mm": 1_000_000.0,
        "rolling_drag_mult": 0.78,
        "min_pulley_teeth": 35,  # >= 21.6 mm root diameter (Sava 7x49 D/d >= 18)
        "min_back_idler_mm": 21.6,
        "max_temp_c": 350.0,
        "cost_usd_per_m": 42.00,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (Sava 7×49 ultra-flex 343-wire tungsten cable 1.20 mm: EA = 100.6 kN matching 10 mm steel band on tighter ≥21.6 mm sheaves, D/d ≥ 18).",
        "practical_issues": [
            "Specialty custom-stranded robotic cable; high cost (~$42/m) and sensitive to sharp groove edges.",
            "Requires precision-machined ≥21.6 mm helical drums, hard-anodized grooves, and ≤2.0° fleet angle.",
            "Low intrinsic damping (~0.022) demands closed-loop servo damping or smooth input shaping.",
        ],
    },
    "capstan_dyneema_sk99_1_0mm": {
        "id": "capstan_dyneema_sk99_1_0mm",
        "label": "Dyneema SK99 Braid 1.0mm",
        "profile_family": "fiber_braid",
        "wire_construction": "12_strand_braid",
        "pitch_mm": 2.0,
        "width_mm": 1.0,
        "cable_diameter_mm": 1.0,
        "hardware_width_mm": 6.0,
        "youngs_modulus_pa": 155.0e9,
        "default_core": "uhmwpe",
        "body_material": "fiber_braid",
        "ea_static_n": 42000.0,
        "dynamic_stiffening_factor": 1.0,
        "ea_default_core_n": 42000.0,
        "linear_mass_kg_m": 0.00090,
        "max_working_tension_n": 180.0,
        "tooth_shear_k_n_per_m_mm": 1_000_000.0,
        "rolling_drag_mult": 0.70,
        "min_pulley_teeth": 16,  # >= 10.0 mm drum/sheave (D/d >= 10)
        "min_back_idler_mm": 10.0,
        "max_temp_c": 65.0,
        "cost_usd_per_m": 1.80,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (Marlow/Liros 12-strand pre-stretched Dyneema SK99 1.0 mm: EA = 42.0 kN, 0.90 g/m, tight ≥10 mm sheaves, zero chordal VFA).",
        "practical_issues": [
            "UHMWPE creeps under sustained static preload (especially >45 °C) and softens above 60 °C — not suited for hot ABS/ASA chambers.",
            "Very slick surface (mu ~ 0.10 on aluminum) requires mechanical clamping or ≥4–5 friction wraps to prevent capstan slip.",
            "Negative axial CTE (-12 ppm/K) increases tension strongly as chamber temperature rises.",
        ],
    },
    "capstan_dyneema_dm20_1_2mm": {
        "id": "capstan_dyneema_dm20_1_2mm",
        "label": "Dyneema DM20 Zero-Creep 1.2mm",
        "profile_family": "fiber_braid",
        "wire_construction": "12_strand_braid",
        "pitch_mm": 2.0,
        "width_mm": 1.2,
        "cable_diameter_mm": 1.2,
        "hardware_width_mm": 6.0,
        "youngs_modulus_pa": 120.0e9,
        "default_core": "uhmwpe",
        "body_material": "fiber_braid",
        "ea_static_n": 48000.0,
        "dynamic_stiffening_factor": 1.0,
        "ea_default_core_n": 48000.0,
        "linear_mass_kg_m": 0.00125,
        "max_working_tension_n": 200.0,
        "tooth_shear_k_n_per_m_mm": 1_000_000.0,
        "rolling_drag_mult": 0.72,
        "min_pulley_teeth": 20,  # >= 12.0 mm drum/sheave (D/d >= 10)
        "min_back_idler_mm": 12.0,
        "max_temp_c": 70.0,
        "cost_usd_per_m": 2.40,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (DSM Dyneema DM20 1.2 mm creep-engineered HMPE braid: EA = 48.0 kN, 1.25 g/m, negligible room-temp creep, ≥12 mm compact capstan drums).",
        "practical_issues": [
            "Still limited to moderate chamber temperatures (<=55–65 °C); melts ~145 °C.",
            "Low surface friction (mu ~ 0.11) requires pinned/clamped drums or >=4 wraps / V-groove.",
            "Negative axial CTE (-12 ppm/K) increases line tension in warm enclosures.",
        ],
    },
    "capstan_vectran_1_0mm": {
        "id": "capstan_vectran_1_0mm",
        "label": "Vectran LCP Braid 1.0mm",
        "profile_family": "fiber_braid",
        "wire_construction": "12_strand_braid",
        "pitch_mm": 2.0,
        "width_mm": 1.0,
        "cable_diameter_mm": 1.0,
        "hardware_width_mm": 6.0,
        "youngs_modulus_pa": 80.0e9,
        "default_core": "vectran",
        "body_material": "fiber_braid",
        "ea_static_n": 38000.0,
        "dynamic_stiffening_factor": 1.0,
        "ea_default_core_n": 38000.0,
        "linear_mass_kg_m": 0.00115,
        "max_working_tension_n": 180.0,
        "tooth_shear_k_n_per_m_mm": 1_000_000.0,
        "rolling_drag_mult": 0.74,
        "min_pulley_teeth": 16,  # >= 10.0 mm drum/sheave (D/d >= 10)
        "min_back_idler_mm": 10.0,
        "max_temp_c": 150.0,
        "cost_usd_per_m": 2.60,
        "validation_tier": "theoretical",
        "theoretical_summary": "Theoretical (Kuraray Vectran LCP 1.0 mm 12-strand braid: EA = 38.0 kN, 1.15 g/m, zero creep, 150 °C chamber rating, good aluminum grip mu ~ 0.18).",
        "practical_issues": [
            "Sensitive to UV exposure (enclose or use coated braid) and sharp machined burrs on sheaves.",
            "Needs pre-tensioned bedding-in cycle to seat 12-strand braid constructional stretch.",
            "Helical drum winding requires fleet angle ≤2.0° unless using a translating drum.",
        ],
    },
}
from printsim.schema.printdb_bridge import (
    hydrate_bed_mount_catalog as _hydrate_bed_mount_catalog,
    hydrate_belt_catalog as _hydrate_belt_catalog,
    hydrate_bench_surface_catalog as _hydrate_bench_surface_catalog,
    hydrate_frame_feet_catalog as _hydrate_frame_feet_catalog,
    hydrate_hotend_catalog as _hydrate_hotend_catalog,
    hydrate_stepper_catalog as _hydrate_stepper_catalog,
    hydrate_toolhead_board_catalog as _hydrate_toolhead_board_catalog,
    hydrate_z_drive_catalog as _hydrate_z_drive_catalog,
    hydrate_z_probe_catalog as _hydrate_z_probe_catalog,
)

_hydrate_belt_catalog(BELT_CATALOG)

HotendMountStyleType = Literal[
    "groove_mount", "rigid_4bolt_m3", "dragon_4bolt_m25", "chube_6bolt_m3_18pcd"
]
NozzleInternalType = Literal["standard", "cht", "revo_hf", "hf_core"]
NozzleStyleType = Literal["v6", "volcano", "revo", "bambu", "fin"]
MeltChannelGeometryType = Literal["straight_bore", "hf3_cloverleaf", "flat_slot"]
HeaterType = Literal[
    "cartridge_20mm",
    "cartridge_supervolcano",
    "triple_cartridge",
    "ceramic_ring",
    "revo_heatercore",
]
SiliconeSockType = Literal["silicone_sock", "ti_shield", "none"]
ThermalCompoundType = Literal["boron_nitride", "dry"]
HOTEND_MOUNT_CLAMP_BASE_N_PER_MM: dict[str, float] = {
    "groove_mount": 800.0,
    "rigid_4bolt_m3": 2200.0,
    "dragon_4bolt_m25": 3200.0,
    "chube_6bolt_m3_18pcd": 6500.0,
}
# Corner joint base stiffness for 2020 Al extrusion: (k_t_n_m, k_r_inplane_nm_rad, k_r_torsion_nm_rad)
# Calibrated via 100k-184k DOF 3D Tet10 continuum FEA (scripts/calibrate_corner_joints_fea.py)
# modeling Misumi HFS5-2020 1.65 mm T-slot lip flexure, M5/M6 preload, and Back-Burdekin/Yoshimura contact.
CORNER_JOINT_BASE_2020: dict[str, tuple[float, float, float]] = {
    "l_bracket": (6.5e6, 3100.0, 1400.0),
    "blind_joint": (1.6e7, 13800.0, 4200.0),
    "gusset_plate": (3.2e7, 36500.0, 7800.0),
    "corner_cube": (5.2e7, 88500.0, 11200.0),
    "rigid": (1.0e10, 1.0e9, 1.0e9),
}
CORNER_JOINT_IWAN_DAMPING: dict[str, float] = {
    "rigid": 0.0,
    "corner_cube": 0.001,
    "gusset_plate": 0.002,
    "blind_joint": 0.003,
    "l_bracket": 0.005,
}
# HIWIN MG/MGN 2-row miniature linear guideway preload fractions (Table 3.75: ZF 4-10 um backlash,
# Z0 0-3 um reduced play / very light preload, Z1 0-0.02 Cdyn; ZA/ZB heavier user-selected tiers).
RAIL_PRELOAD_FRACTIONS_MG: dict[str, float] = {
    "ZF": 0.002,
    "Z0": 0.0078,
    "Z1": 0.0172,
    "ZA": 0.045,
    "ZB": 0.080,
}
# HIWIN HG/QH 4-row heavy-load linear guideway preload fractions (Table 3.3: Z0 0-0.02 Cdyn,
# ZA 0.05-0.07 Cdyn, ZB > 0.1 Cdyn; ZF/Z1 interpolated for compatibility).
RAIL_PRELOAD_FRACTIONS_HG: dict[str, float] = {
    "ZF": 0.002,
    "Z0": 0.010,
    "Z1": 0.025,
    "ZA": 0.060,
    "ZB": 0.120,
}
# Default preload fraction lookup (MG miniature series; use ``rail_preload_fraction`` for series-aware lookup).
RAIL_PRELOAD_FRACTIONS: dict[str, float] = dict(RAIL_PRELOAD_FRACTIONS_MG)


def rail_preload_fraction(rail_profile_id: str, preload: str) -> float:
    """Return catalog preload fraction ``F_p / C_dyn`` for MG (2-row) vs HG/4-row linear guideways."""
    key = (rail_profile_id or "").lower().strip()
    pre = (preload or "Z1").upper().strip()
    table = (
        RAIL_PRELOAD_FRACTIONS_HG
        if (key.startswith("hgh") or key.startswith("hgw") or key.startswith("steel_rod_"))
        else RAIL_PRELOAD_FRACTIONS_MG
    )
    return float(table.get(pre, table["Z1"]))
BEARING_RADIAL_PLAY_UM: dict[str, float] = {
    "C2": 3.5,
    "CN": 7.5,
    "C3": 15.5,
}
ToolheadConstructionType = Literal[
    "multi_piece_clamshell",
    "compact_cage",
    "plate_sandwich_cf",
    "extruder_as_chassis",
    "cnc_monoblock",
    "cantilever_bowden",
]
ZDriveType = Literal[
    "leadscrew_single",
    "leadscrew_dual",
    "leadscrew_dual_belt_sync",
    "leadscrew_triple",
    "belted_quad_z",
]
ZRailProfileType = Literal[
    "mgn12_rail",
    "mgn9_rail",
    "mgn7_rail",
    "steel_rod_8mm",
    "steel_rod_10mm",
    "steel_rod_12mm",
    "none",
]
ZLeadscrewType = Literal[
    "auto",
    "tr8x4_pom",
    "tr8x4_wobblex",
    "tr8x8_pom",
    "tr8x8_brass",
    "sfu1204_bk10",
    "sfu1204_wobblex",
    "sfu1605_fk12",
    "gt2_6mm_z_belt",
    "gt2_9mm_z_belt",
    "gt2_9mm_planetary_z",
    "gt2_9mm_worm_z",
    "kevinakasam_belted_z",
]

# Commercial hotend thermomechanical & structural stiffness catalog
# Sources: manufacturer CAD/datasheets, CNC kitchen / Luke's Laboratory Chube structural benchmarks
HOTEND_CATALOG: dict[str, dict] = {
    "e3d_v6_groove": {
        "id": "e3d_v6_groove",
        "preset_id": "e3d_v6_groove",
        "name": "E3D V6 Groove-Mount (40W Al Block)",
        "short_name": "E3D V6 Groove",
        "mount_style": "groove_mount",
        "structural_stiffness_n_per_mm": 45.0,
        "mass_g": 42.0,
        "overall_length_mm": 62.3,
        "melt_zone_length_mm": 12.5,
        "heater_power_w": 40.0,
        "block_material": "aluminum_6061_t6",
        "block_mass_g": 12.0,
        "nozzle_material": "brass_c360",
        "nozzle_style": "v6",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "cartridge_20mm",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "stainless_304",
        "heatbreak_wall_mm": 0.30,
        "heatbreak_length_mm": 11.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 4.2,
        "max_temp_c": 285.0,
        "cost_usd": 55.0,
        "notes": "Classic J-head groove-mount collar with 0.30 mm SS304 heatbreak and Al block; compliant collar permits substantial nozzle whip",
    },
    "e3d_volcano": {
        "id": "e3d_volcano",
        "preset_id": "e3d_volcano",
        "name": "E3D Volcano Groove-Mount (40W Al Block, 21mm Melt)",
        "short_name": "E3D Volcano",
        "mount_style": "groove_mount",
        "structural_stiffness_n_per_mm": 36.0,
        "mass_g": 49.0,
        "overall_length_mm": 70.8,
        "melt_zone_length_mm": 21.0,
        "heater_power_w": 40.0,
        "block_material": "aluminum_6061_t6",
        "block_mass_g": 17.5,
        "nozzle_material": "brass_c360",
        "nozzle_style": "volcano",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "cartridge_20mm",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "stainless_304",
        "heatbreak_wall_mm": 0.30,
        "heatbreak_length_mm": 11.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 4.2,
        "max_temp_c": 285.0,
        "cost_usd": 65.0,
        "notes": "Classic E3D Volcano extended vertical 20 mm Al heater block (+8.5 mm over V6, 21 mm melt zone); canonical CNC Kitchen & E3D high-flow benchmark",
    },
    "e3d_revo_voron": {
        "id": "e3d_revo_voron",
        "preset_id": "e3d_revo_voron",
        "name": "E3D Revo Voron (40W RapidChange)",
        "short_name": "Revo Voron",
        "mount_style": "rigid_4bolt_m3",
        "structural_stiffness_n_per_mm": 165.0,
        "mass_g": 30.0,
        "overall_length_mm": 52.0,
        "melt_zone_length_mm": 13.2,
        "heater_power_w": 40.0,
        "block_material": "brass_c360",
        "block_mass_g": 8.0,
        "nozzle_material": "brass_c360",
        "nozzle_style": "revo",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "revo_heatercore",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "stainless_304",
        "heatbreak_wall_mm": 0.15,
        "heatbreak_length_mm": 10.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 3.6,
        "max_temp_c": 300.0,
        "cost_usd": 95.0,
        "notes": "Ultra-light 30g 4-bolt M3 rigid heatsink with 0.15 mm SS304 thin-wall integrated nozzle/heatbreak",
    },
    "bambu_x1_hotend": {
        "id": "bambu_x1_hotend",
        "preset_id": "bambu_x1_hotend",
        "name": "Bambu Lab X1/P1 Complete Hotend (48W Ceramic, Steel)",
        "short_name": "Bambu X1/P1",
        "mount_style": "rigid_4bolt_m3",
        "structural_stiffness_n_per_mm": 280.0,
        "mass_g": 26.0,
        "overall_length_mm": 47.3,
        "melt_zone_length_mm": 16.5,
        "heater_power_w": 48.0,
        "block_material": "copper_c110",
        "block_mass_g": 7.5,
        "nozzle_material": "hardened_steel",
        "nozzle_style": "bambu",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "ceramic_ring",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.20,
        "heatbreak_length_mm": 9.5,
        "heatbreak_id_mm": 1.95,
        "heatsink_thermal_resistance_k_w": 3.5,
        "max_temp_c": 300.0,
        "cost_usd": 35.0,
        "notes": "Monolithic press-fit hardened-steel nozzle & titanium throat with 48 W flat ceramic heater on compact Cu block (16.5 mm melt zone)",
    },
    "bambu_h2d_hotend": {
        "id": "bambu_h2d_hotend",
        "preset_id": "bambu_h2d_hotend",
        "name": "Bambu Lab H2D Complete Hotend & Heating Assembly (82W, 350 C)",
        "short_name": "Bambu H2D",
        "mount_style": "rigid_4bolt_m3",
        "structural_stiffness_n_per_mm": 310.0,
        "mass_g": 38.0,
        "overall_length_mm": 49.5,
        "melt_zone_length_mm": 24.0,
        "heater_power_w": 82.0,
        "block_material": "copper_c110",
        "block_mass_g": 9.5,
        "nozzle_material": "hardened_steel",
        "nozzle_style": "bambu",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "ceramic_ring",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.20,
        "heatbreak_length_mm": 9.5,
        "heatbreak_id_mm": 1.95,
        "heatsink_thermal_resistance_k_w": 3.2,
        "max_temp_c": 350.0,
        "cost_usd": 55.0,
        "notes": "Bambu Lab H2D Right Heating Assembly + quick-swap hardened-steel hotend (49.5 mm OAL, ~7 Ohm / 82 W 24 V ceramic heater, 350 C max, 40-42 mm^3/s standard / 58-65 mm^3/s High-Flow)",
    },
    "phaetus_dragon_hf": {
        "id": "phaetus_dragon_hf",
        "preset_id": "phaetus_dragon_hf",
        "name": "Phaetus Dragon HF (4-Bolt Rigid)",
        "short_name": "Dragon HF",
        "mount_style": "dragon_4bolt_m25",
        "structural_stiffness_n_per_mm": 550.0,
        "mass_g": 46.0,
        "overall_length_mm": 62.2,
        "melt_zone_length_mm": 17.5,
        "heater_power_w": 50.0,
        "block_material": "copper_c110",
        "block_mass_g": 13.0,
        "nozzle_material": "brass_c360",
        "nozzle_style": "v6",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "cartridge_20mm",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.20,
        "heatbreak_length_mm": 12.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 3.4,
        "max_temp_c": 350.0,
        "cost_usd": 85.0,
        "notes": "4x M2.5 rigid mount with 4 titanium structural standoffs bypassing the 0.20 mm Ti bi-metal heatbreak",
    },
    "phaetus_dragon_uhf": {
        "id": "phaetus_dragon_uhf",
        "preset_id": "phaetus_dragon_uhf",
        "name": "Phaetus Dragon UHF (Extended Melt)",
        "short_name": "Dragon UHF",
        "mount_style": "dragon_4bolt_m25",
        "structural_stiffness_n_per_mm": 340.0,
        "mass_g": 56.0,
        "overall_length_mm": 81.6,
        "melt_zone_length_mm": 30.0,
        "heater_power_w": 70.0,
        "block_material": "copper_c110",
        "block_mass_g": 18.0,
        "nozzle_material": "copper_c110",
        "nozzle_style": "v6",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "cartridge_20mm",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.25,
        "heatbreak_length_mm": 12.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 3.2,
        "max_temp_c": 350.0,
        "cost_usd": 105.0,
        "notes": "Extended 81.6 mm UHF copper melt zone; longer unsupported lower extender lowers tip stiffness vs Dragon HF",
    },
    "phaetus_rapido_2_hf": {
        "id": "phaetus_rapido_2_hf",
        "preset_id": "phaetus_rapido_2_hf",
        "name": "Phaetus Rapido 2 HF (85W Ceramic)",
        "short_name": "Rapido 2 HF",
        "mount_style": "dragon_4bolt_m25",
        "structural_stiffness_n_per_mm": 500.0,
        "mass_g": 50.0,
        "overall_length_mm": 71.0,
        "melt_zone_length_mm": 22.0,
        "heater_power_w": 85.0,
        "block_material": "copper_c110",
        "block_mass_g": 14.0,
        "nozzle_material": "copper_c110",
        "nozzle_style": "v6",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "ceramic_ring",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.25,
        "heatbreak_length_mm": 12.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 3.0,
        "max_temp_c": 350.0,
        "cost_usd": 95.0,
        "notes": "4-bolt rigid mount with 3 Ti screws and 85W cylindrical ceramic copper melt core",
    },
    "phaetus_rapido_2_uhf": {
        "id": "phaetus_rapido_2_uhf",
        "preset_id": "phaetus_rapido_2_uhf",
        "name": "Phaetus Rapido 2 UHF (85W Extended)",
        "short_name": "Rapido 2 UHF",
        "mount_style": "dragon_4bolt_m25",
        "structural_stiffness_n_per_mm": 320.0,
        "mass_g": 62.0,
        "overall_length_mm": 79.2,
        "melt_zone_length_mm": 34.0,
        "heater_power_w": 85.0,
        "block_material": "copper_c110",
        "block_mass_g": 17.0,
        "nozzle_material": "copper_c110",
        "nozzle_style": "volcano",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "ceramic_ring",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.25,
        "heatbreak_length_mm": 12.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 2.9,
        "max_temp_c": 350.0,
        "cost_usd": 115.0,
        "notes": "79.2 mm UHF ceramic-ring hotend with copper melt extender; extra lower lever arm trades tip stiffness for flow",
    },
    "mellow_goliath_air": {
        "id": "mellow_goliath_air",
        "preset_id": "mellow_goliath_air",
        "name": "Mellow Goliath Air (100W Long-Melt)",
        "short_name": "Goliath Air",
        "mount_style": "dragon_4bolt_m25",
        "structural_stiffness_n_per_mm": 750.0,
        "mass_g": 96.0,
        "overall_length_mm": 69.2,
        "melt_zone_length_mm": 50.0,
        "heater_power_w": 100.0,
        "block_material": "copper_c110",
        "block_mass_g": 26.0,
        "nozzle_material": "copper_c110",
        "nozzle_style": "v6",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "ceramic_ring",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.30,
        "heatbreak_length_mm": 12.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 2.8,
        "max_temp_c": 400.0,
        "cost_usd": 145.0,
        "notes": "Heavy 96g high-flow VzBot hotend with 50 mm copper melt zone and wide Ti structural posts",
    },
    "trianglelab_chc_xl": {
        "id": "trianglelab_chc_xl",
        "preset_id": "trianglelab_chc_xl",
        "name": "Trianglelab CHC XL (128W Ceramic High-Flow)",
        "short_name": "CHC XL",
        "mount_style": "dragon_4bolt_m25",
        "structural_stiffness_n_per_mm": 70.0,
        "mass_g": 48.0,
        "overall_length_mm": 68.8,
        "melt_zone_length_mm": 46.0,
        "heater_power_w": 128.0,
        "block_material": "copper_c110",
        "block_mass_g": 21.8,
        "nozzle_material": "brass_c360",
        "nozzle_style": "v6",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "ceramic_ring",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.25,
        "heatbreak_length_mm": 14.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 3.0,
        "max_temp_c": 330.0,
        "cost_usd": 65.0,
        "notes": "48 g 128 W 24V MCH ceramic-ring high-flow hotend (68.8 mm OAL, 46 mm melt zone, Goliath 4-bolt flange, V6 nozzle).",
    },
    "peopoly_lancer_long": {
        "id": "peopoly_lancer_long",
        "preset_id": "peopoly_lancer_long",
        "name": "Peopoly Lancer Long (120W 45mm Melt Zone)",
        "short_name": "Lancer Long",
        "mount_style": "dragon_4bolt_m25",
        "structural_stiffness_n_per_mm": 494.4,
        "mass_g": 50.0,
        "overall_length_mm": 75.0,
        "melt_zone_length_mm": 45.0,
        "heater_power_w": 120.0,
        "block_material": "copper_c110",
        "block_mass_g": 18.3,
        "nozzle_material": "hardened_steel",
        "nozzle_style": "volcano",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "ceramic_ring",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.25,
        "heatbreak_length_mm": 11.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 2.9,
        "max_temp_c": 300.0,
        "cost_usd": 79.0,
        "notes": "50 g 120 W dual ceramic-ring ultra-high-flow hotend (75.0 mm OAL, 45 mm melt zone, 3x SS304 M2+Ø3 mm anti-rotation standoffs on 18 mm BC, Volcano nozzle).",
    },
    "chube_compact": {
        "id": "chube_compact",
        "preset_id": "chube_compact",
        "name": "Luke's Lab Chube Compact (80W Ti Shell)",
        "short_name": "Chube Compact",
        "mount_style": "rigid_4bolt_m3",
        "structural_stiffness_n_per_mm": 2975.0,
        "mass_g": 63.0,
        "overall_length_mm": 47.2,
        "melt_zone_length_mm": 33.0,
        "heater_power_w": 80.0,
        "block_material": "copper_c110",
        "block_mass_g": 18.0,
        "nozzle_material": "copper_c110",
        "nozzle_style": "v6",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "cartridge_20mm",
        "silicone_sock": "ti_shield",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.25,
        "heatbreak_length_mm": 10.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 2.6,
        "max_temp_c": 500.0,
        "cost_usd": 170.0,
        "notes": "Official SolidWorks STEP (Chube_Compact_integration_assembly.STEP): 47.2 mm OAL w/ V6 nozzle, Ø22.23×0.89 mm Ti monocoque shell w/ exact 4× Ø12.50 mm cooling cutouts @ 45/135/225/315°, 4× M3 Ø16 mm Dragon PCD mount, 33 mm meltzone, Chalice Ti heatbreak, 50 g bare / 63 g dressed; 49.3k-elem Tet4 FEA calibrated stiffness 3,020/2,931 N/mm (short 47.2 mm lever arm + solid lower shell)",
    },
    "chube_air": {
        "id": "chube_air",
        "preset_id": "chube_air",
        "name": "Luke's Lab Chube Air (100W Ti Shell)",
        "short_name": "Chube Air",
        "mount_style": "chube_6bolt_m3_18pcd",
        "structural_stiffness_n_per_mm": 560.0,
        "mass_g": 79.0,
        "overall_length_mm": 66.0,
        "melt_zone_length_mm": 42.0,
        "heater_power_w": 100.0,
        "block_material": "copper_c110",
        "block_mass_g": 26.0,
        "nozzle_material": "copper_c110",
        "nozzle_style": "v6",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "cartridge_20mm",
        "silicone_sock": "ti_shield",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.25,
        "heatbreak_length_mm": 11.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 2.5,
        "max_temp_c": 500.0,
        "cost_usd": 260.0,
        "notes": "Official OEM STEP & Rev A drawing (CHUBE_INTEGRATION_REVA.STEP): 66.0 mm OAL w/ V6 nozzle (60.0 mm bare), Ø25.4×0.90 mm Ti monocoque shell w/ exact 6× staggered Ø19.0 mm cutouts, 6× M3 Ø18 mm PCD, 42 mm meltzone, 6×21 mm heater, 69 g bare (66.9 g FEA) / 79 g dressed, 500 °C rated; 70.7k-elem Tet4 FEA calibrated stiffness 549/568 N/mm",
    },
    "chube_conduction": {
        "id": "chube_conduction",
        "preset_id": "chube_conduction",
        "name": "Luke's Lab Chube Conduction (120W Ti Shell)",
        "short_name": "Chube Conduction",
        "mount_style": "chube_6bolt_m3_18pcd",
        "structural_stiffness_n_per_mm": 815.0,
        "mass_g": 90.0,
        "overall_length_mm": 66.0,
        "melt_zone_length_mm": 52.0,
        "heater_power_w": 120.0,
        "block_material": "copper_c110",
        "block_mass_g": 34.0,
        "nozzle_material": "copper_c110",
        "nozzle_style": "v6",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "cartridge_supervolcano",
        "silicone_sock": "ti_shield",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.25,
        "heatbreak_length_mm": 10.0,
        "heatbreak_id_mm": 2.0,
        "heatsink_thermal_resistance_k_w": 2.2,
        "max_temp_c": 500.0,
        "cost_usd": 320.0,
        "notes": "Official OEM STEP & Rev A drawing (CHUBE_INTEGRATION_REVA.STEP): 66.0 mm OAL w/ V6 nozzle (60.0 mm bare), Ø25.4×0.90 mm Ti monocoque shell w/ exact 6× staggered Ø19.0 mm cutouts + 8 mm solid CNC Al conduction top block, 6× M3 Ø18 mm PCD (requires ≥80 cm² metal mount), 52 mm meltzone, 6×46.5 mm 120W Supervolcano heater, 74 g bare (78.2 g FEA, CoM -35.2 mm) / 90 g dressed, 500 °C rated; 80.2k-elem Tet4 FEA calibrated stiffness 801/830 N/mm",
    },
    "tricorn_short": {
        "id": "tricorn_short",
        "preset_id": "tricorn_short",
        "name": "Tricorn Short (120W 3×40W Inverted Ti)",
        "short_name": "Tricorn Short",
        "mount_style": "rigid_4bolt_m3",
        "structural_stiffness_n_per_mm": 440.0,
        "mass_g": 50.0,
        "overall_length_mm": 54.0,
        "melt_zone_length_mm": 41.0,
        "heater_power_w": 120.0,
        "block_material": "copper_c110",
        "block_mass_g": 23.0,
        "nozzle_material": "copper_c110",
        "nozzle_style": "v6",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "triple_cartridge",
        "silicone_sock": "ti_shield",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.45,
        "heatbreak_length_mm": 13.0,
        "heatbreak_id_mm": 1.9,
        "heatsink_thermal_resistance_k_w": 2.6,
        "max_temp_c": 450.0,
        "cost_usd": 215.0,
        "notes": "Open-source Okano Tricorn Short (STEP CAD: 54 mm overall, 41 mm melt zone w/ V6 nozzle, 23 g CuCrZr block, 3×40W 4×40mm heaters, inverted Ti-6Al-4V heatbreak 0.45 mm wall, SLM Ti crown + M3 Dragon mount); 112k-elem Tet4 FEA calibrated unbraced stiffness 437/442 N/mm",
    },
    "tricorn_long": {
        "id": "tricorn_long",
        "preset_id": "tricorn_long",
        "name": "Tricorn Long (120W 3×40W Inverted Ti)",
        "short_name": "Tricorn Long",
        "mount_style": "rigid_4bolt_m3",
        "structural_stiffness_n_per_mm": 265.0,
        "mass_g": 62.0,
        "overall_length_mm": 66.0,
        "melt_zone_length_mm": 53.5,
        "heater_power_w": 120.0,
        "block_material": "copper_c110",
        "block_mass_g": 31.4,
        "nozzle_material": "copper_c110",
        "nozzle_style": "v6",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "triple_cartridge",
        "silicone_sock": "ti_shield",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.45,
        "heatbreak_length_mm": 13.0,
        "heatbreak_id_mm": 1.9,
        "heatsink_thermal_resistance_k_w": 2.4,
        "max_temp_c": 450.0,
        "cost_usd": 230.0,
        "notes": "Open-source Okano Tricorn Long (STEP CAD: 66 mm overall, 53.5 mm melt zone w/ V6 nozzle, 31.4 g CuCrZr block, 3×40W 4×40mm heaters, inverted Ti-6Al-4V heatbreak 0.45 mm wall, SLM Ti crown/shield + M3 Dragon mount); 116k-elem Tet4 FEA calibrated unbraced stiffness 262/264 N/mm (higher w/ Microwaved Ti bottom brace)",
    },
    "monolith_50mm_hf": {
        "id": "monolith_50mm_hf",
        "preset_id": "monolith_50mm_hf",
        "name": "Monolith HF3 45mm+V6 HF Hotend (Al Block, 100W PT1000)",
        "short_name": "Monolith HF3 45mm",
        "mount_style": "rigid_4bolt_m3",
        "structural_stiffness_n_per_mm": 920.0,
        "mass_g": 52.0,
        "overall_length_mm": 68.0,
        "melt_zone_length_mm": 45.0,
        "heater_power_w": 100.0,
        "block_material": "aluminum_6061_t6",
        "block_mass_g": 22.0,
        "nozzle_material": "copper_c110",
        "nozzle_style": "v6",
        "melt_channel_geometry": "hf3_cloverleaf",
        "heater_type": "cartridge_supervolcano",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.25,
        "heatbreak_length_mm": 10.5,
        "heatbreak_id_mm": 1.9,
        "heatsink_thermal_resistance_k_w": 2.4,
        "max_temp_c": 350.0,
        "cost_usd": 145.0,
        "notes": (
            "Monolith HF3 high-flow hotend (BOM V0.20 + Sep/Nov 2026 updates): 45 mm heated melt zone inside a "
            "9 mm OD aluminum block (earlier BOM V0.20 used SLM steel), smooth 6 mm OD Creality K1-style titanium "
            "heatbreak, 47 mm Supervolcano heater cartridge (80 W tested / 100 W+ recommended), 3 mm OD PT1000, "
            "BN paste, custom RTV silicone sock, and V6 nozzle; measured 78–83 mm³/s @ 300 °C, ~0.1 mm / 100 °C Z expansion."
        ),
    },
    "trianglelab_dragon_ace_volcano": {
        "id": "trianglelab_dragon_ace_volcano",
        "preset_id": "trianglelab_dragon_ace_volcano",
        "name": "Trianglelab Dragon Ace Volcano (70W Cu/Ti)",
        "short_name": "Dragon Ace Volcano",
        "mount_style": "dragon_4bolt_m25",
        "structural_stiffness_n_per_mm": 842.0,
        "mass_g": 45.0,
        "overall_length_mm": 59.4,
        "melt_zone_length_mm": 34.0,
        "heater_power_w": 70.0,
        "block_material": "copper_c110",
        "block_mass_g": 22.0,
        "nozzle_material": "copper_c110",
        "nozzle_style": "volcano",
        "melt_channel_geometry": "straight_bore",
        "heater_type": "cartridge_20mm",
        "silicone_sock": "silicone_sock",
        "thermal_compound": "boron_nitride",
        "heatbreak_material": "titanium_grade5",
        "heatbreak_wall_mm": 0.45,
        "heatbreak_length_mm": 11.0,
        "heatbreak_id_mm": 1.9,
        "heatsink_thermal_resistance_k_w": 3.1,
        "max_temp_c": 450.0,
        "cost_usd": 85.0,
        "notes": "Official default hotend of WV-Design Trinity 1.6 (Trinity DAV 1.6 STEP CAD): 59.4 mm OAL (60.6 mm vendor nominal), 34 mm heated Cu Volcano block + MZE + V6 nozzle, 70W 6×20 mm cartridge (80–120W compatible), thick-walled 0.45 mm Ti heatbreak + 4× Ø2.3×7.5 mm Ti standoffs on 12×12 mm square, 45 g dressed; 43.5k-elem Tet4 FEA calibrated unbraced stiffness 839/845 N/mm (3,126/3,147 N/mm braced inside Trinity unibody).",
    },
}
_hydrate_hotend_catalog(HOTEND_CATALOG)

# Z-axis drive mechanism catalog (ISO 2901 TR8 leadscrews, HIWIN/TBI SFU1204+BK10 ballscrew, Gates 2GT Z belts)
Z_DRIVE_MECHANISM_CATALOG: dict[str, dict] = {
    "tr8x4_pom": {
        "id": "tr8x4_pom",
        "name": "TR8x4 Leadscrew + POM Nut (2-Start)",
        "short_name": "TR8x4 POM",
        "kind": "leadscrew",
        "lead_mm": 4.0,
        "root_area_m2": 2.38e-5,
        "k_nut_n_per_um": 11.0,
        "k_thrust_n_per_um": 18.0,
        "k_drive_n_per_um_per_corner": None,
        "backlash_um": 28.0,
        "mass_kg_per_m": 0.28,
        "diameter_mm": 8.0,
        "wobble_decoupled": False,
        "self_locking": True,
        "unpowered_drop_risk": False,
        "gear_ratio": 1.0,
        "cost_per_axis_usd": 19.5,
        "notes": "Voron Trident standard 2-start 4 mm lead screw with anti-backdrive POM flanged nut",
    },
    "tr8x4_wobblex": {
        "id": "tr8x4_wobblex",
        "name": "TR8x4 Leadscrew + WobbleX Decoupler",
        "short_name": "TR8x4 + WobbleX",
        "kind": "leadscrew",
        "lead_mm": 4.0,
        "root_area_m2": 2.38e-5,
        "k_nut_n_per_um": 10.2,
        "k_thrust_n_per_um": 18.0,
        "k_drive_n_per_um_per_corner": None,
        "backlash_um": 18.0,
        "mass_kg_per_m": 0.31,
        "diameter_mm": 8.0,
        "wobble_decoupled": True,
        "self_locking": True,
        "unpowered_drop_risk": False,
        "gear_ratio": 1.0,
        "cost_per_axis_usd": 34.0,
        "notes": "TR8x4 leadscrew paired with MirageC WobbleX WS8 self-aligning pin-and-ball Oldham decoupler to eliminate Z-banding",
    },
    "tr8x8_pom": {
        "id": "tr8x8_pom",
        "name": "TR8x8 Leadscrew + POM Nut (4-Start)",
        "short_name": "TR8x8 POM",
        "kind": "leadscrew",
        "lead_mm": 8.0,
        "root_area_m2": 2.38e-5,
        "k_nut_n_per_um": 6.5,
        "k_thrust_n_per_um": 14.0,
        "k_drive_n_per_um_per_corner": None,
        "backlash_um": 45.0,
        "mass_kg_per_m": 0.27,
        "diameter_mm": 8.0,
        "wobble_decoupled": False,
        "self_locking": False,
        "unpowered_drop_risk": True,
        "gear_ratio": 1.0,
        "cost_per_axis_usd": 19.5,
        "notes": "Common 4-start 8 mm lead screw with Delrin/POM nut; higher helix reduces nut axial stiffness and allows backdrive",
    },
    "tr8x8_brass": {
        "id": "tr8x8_brass",
        "name": "TR8x8 Leadscrew + Brass Nut (4-Start)",
        "short_name": "TR8x8 Brass",
        "kind": "leadscrew",
        "lead_mm": 8.0,
        "root_area_m2": 2.38e-5,
        "k_nut_n_per_um": 38.0,
        "k_thrust_n_per_um": 22.0,
        "k_drive_n_per_um_per_corner": None,
        "backlash_um": 35.0,
        "mass_kg_per_m": 0.27,
        "diameter_mm": 8.0,
        "wobble_decoupled": False,
        "self_locking": False,
        "unpowered_drop_risk": True,
        "gear_ratio": 1.0,
        "cost_per_axis_usd": 22.0,
        "notes": "Machined C360 brass nut raises thread-flank stiffness substantially over POM on 8 mm leadscrews",
    },
    "sfu1204_bk10": {
        "id": "sfu1204_bk10",
        "name": "SFU1204 Ballscrew + BK10 Angular Bearing",
        "short_name": "SFU1204 + BK10",
        "kind": "ballscrew",
        "lead_mm": 4.0,
        "root_area_m2": 7.09e-5,
        "k_nut_n_per_um": 85.0,
        "k_thrust_n_per_um": 150.0,
        "k_drive_n_per_um_per_corner": None,
        "backlash_um": 8.0,
        "mass_kg_per_m": 0.68,
        "diameter_mm": 12.0,
        "wobble_decoupled": False,
        "self_locking": False,
        "unpowered_drop_risk": True,
        "gear_ratio": 1.0,
        "cost_per_axis_usd": 52.0,
        "notes": "12 mm rolled ballscrew with recirculating steel ball nut and preloaded BK10 angular-contact thrust block",
    },
    "sfu1204_wobblex": {
        "id": "sfu1204_wobblex",
        "name": "SFU1204 Ballscrew + BK10 + WobbleX (V-Core 4 / Trident)",
        "short_name": "SFU1204 + WobbleX",
        "kind": "ballscrew",
        "lead_mm": 4.0,
        "root_area_m2": 7.09e-5,
        "k_nut_n_per_um": 72.0,
        "k_thrust_n_per_um": 150.0,
        "k_drive_n_per_um_per_corner": None,
        "backlash_um": 6.0,
        "mass_kg_per_m": 0.72,
        "diameter_mm": 12.0,
        "wobble_decoupled": True,
        "self_locking": False,
        "unpowered_drop_risk": True,
        "gear_ratio": 1.0,
        "cost_per_axis_usd": 68.0,
        "notes": "Rolled SFU1204 ballscrew + BK10 angular-contact thrust block paired with WobbleX XY decoupler to isolate screw runout",
    },
    "sfu1605_fk12": {
        "id": "sfu1605_fk12",
        "name": "SFU1605 Heavy Ballscrew + FK12/BK12",
        "short_name": "SFU1605 + FK12",
        "kind": "ballscrew",
        "lead_mm": 5.0,
        "root_area_m2": 1.33e-4,
        "k_nut_n_per_um": 145.0,
        "k_thrust_n_per_um": 240.0,
        "k_drive_n_per_um_per_corner": None,
        "backlash_um": 5.0,
        "mass_kg_per_m": 1.25,
        "diameter_mm": 16.0,
        "wobble_decoupled": False,
        "self_locking": False,
        "unpowered_drop_risk": True,
        "gear_ratio": 1.0,
        "cost_per_axis_usd": 82.0,
        "notes": "Heavy-duty 16 mm C7 ballscrew with FK12/BK12 preloaded thrust bearings for large high-mass moving beds",
    },
    "gt2_6mm_z_belt": {
        "id": "gt2_6mm_z_belt",
        "name": "Gates GT2 6mm Z-Belt Drive (5:1 Reduction)",
        "short_name": "GT2 6mm Z-Belt",
        "kind": "belt",
        "lead_mm": 8.0,
        "root_area_m2": 9.6e-6,
        "k_nut_n_per_um": 0.0,
        "k_thrust_n_per_um": 0.0,
        "k_drive_n_per_um_per_corner": 0.18,
        "backlash_um": 18.0,
        "mass_kg_per_m": 0.017,
        "diameter_mm": 6.0,
        "wobble_decoupled": True,
        "self_locking": False,
        "unpowered_drop_risk": True,
        "gear_ratio": 5.0,
        "cost_per_axis_usd": 28.0,
        "notes": "Voron 2.4 standard 6 mm fiberglass GT2 Z-belt loop (~180 N/mm effective axial stiffness per corner)",
    },
    "gt2_9mm_z_belt": {
        "id": "gt2_9mm_z_belt",
        "name": "Gates GT2 9mm Z-Belt Drive (5:1 Reduction)",
        "short_name": "GT2 9mm Z-Belt",
        "kind": "belt",
        "lead_mm": 8.0,
        "root_area_m2": 1.44e-5,
        "k_nut_n_per_um": 0.0,
        "k_thrust_n_per_um": 0.0,
        "k_drive_n_per_um_per_corner": 0.27,
        "backlash_um": 12.0,
        "mass_kg_per_m": 0.025,
        "diameter_mm": 9.0,
        "wobble_decoupled": True,
        "self_locking": False,
        "unpowered_drop_risk": True,
        "gear_ratio": 5.0,
        "cost_per_axis_usd": 36.0,
        "notes": "Heavy-duty 9 mm fiberglass GT2 Z-belt upgrade (+50% Z-corner axial stiffness vs 6 mm belt)",
    },
    "gt2_9mm_planetary_z": {
        "id": "gt2_9mm_planetary_z",
        "name": "Trident / Moving-Bed 9mm Belted-Z (5:1 Planetary)",
        "short_name": "9mm Planetary Z",
        "kind": "belt",
        "lead_mm": 8.0,
        "root_area_m2": 1.44e-5,
        "k_nut_n_per_um": 0.0,
        "k_thrust_n_per_um": 0.0,
        "k_drive_n_per_um_per_corner": 0.31,
        "backlash_um": 14.0,
        "mass_kg_per_m": 0.025,
        "diameter_mm": 9.0,
        "wobble_decoupled": True,
        "self_locking": False,
        "unpowered_drop_risk": True,
        "gear_ratio": 5.0,
        "cost_per_axis_usd": 54.0,
        "notes": "Moving-bed 9 mm GT2 belted-Z conversion driven through compact 5:1 planetary gearboxes: zero Z-wobble and high lift speed",
    },
    "gt2_9mm_worm_z": {
        "id": "gt2_9mm_worm_z",
        "name": "9mm Belted-Z + Self-Locking Worm / 20:1 Gearbox",
        "short_name": "9mm Worm Belted Z",
        "kind": "belt",
        "lead_mm": 2.0,
        "root_area_m2": 1.44e-5,
        "k_nut_n_per_um": 0.0,
        "k_thrust_n_per_um": 0.0,
        "k_drive_n_per_um_per_corner": 0.34,
        "backlash_um": 16.0,
        "mass_kg_per_m": 0.025,
        "diameter_mm": 9.0,
        "wobble_decoupled": True,
        "self_locking": True,
        "unpowered_drop_risk": False,
        "gear_ratio": 20.0,
        "cost_per_axis_usd": 66.0,
        "notes": "9 mm GT2 belted-Z with 20:1 self-locking worm reducer: zero leadscrew wobble, highest belted-Z axial stiffness, and zero unpowered drop",
    },
    "kevinakasam_belted_z": {
        "id": "kevinakasam_belted_z",
        "name": "KevinAkaSam Belted-Z (80:16 5:1 + Keybak)",
        "short_name": "KevinAkaSam Z",
        "kind": "belt",
        "lead_mm": 8.0,
        "root_area_m2": 9.6e-6,
        "k_nut_n_per_um": 0.0,
        "k_thrust_n_per_um": 0.0,
        "k_drive_n_per_um_per_corner": 0.21,
        "backlash_um": 15.0,
        "mass_kg_per_m": 0.017,
        "diameter_mm": 6.0,
        "wobble_decoupled": True,
        "self_locking": False,
        "unpowered_drop_risk": False,
        "gear_ratio": 5.0,
        "cost_per_axis_usd": 32.0,
        "notes": "Popular open-source 80T:16T (5:1) dual-loop 6 mm GT2 belted-Z mod with Keybak retractable counterbalance preventing unpowered drop",
    },
}

# Z-axis linear guideway profile catalog
Z_RAIL_PROFILES: dict[str, dict] = {
    "mgn12_rail": {
        "id": "mgn12_rail",
        "name": "MGN12H Linear Rail (12x8mm)",
        "short_name": "MGN12H Rail",
        "kind": "linear_rail",
        "width_mm": 12.0,
        "height_mm": 8.0,
        "notes": "Bolted 12 mm steel guideway providing strong Newmark composite column stiffening and high carriage pitch rigidity",
    },
    "mgn9_rail": {
        "id": "mgn9_rail",
        "name": "MGN9H Linear Rail (9x6.5mm)",
        "short_name": "MGN9H Rail",
        "kind": "linear_rail",
        "width_mm": 9.0,
        "height_mm": 6.5,
        "notes": "Lightweight 9 mm steel linear guideway bolted to Z columns/uprights",
    },
    "mgn7_rail": {
        "id": "mgn7_rail",
        "name": "MGN7H Linear Rail (7x4.8mm)",
        "short_name": "MGN7H Rail",
        "kind": "linear_rail",
        "width_mm": 7.0,
        "height_mm": 4.8,
        "notes": "Compact 7 mm steel linear guideway for 1515-frame Voron V0.2 dual-rail rear Z",
    },
    "steel_rod_8mm": {
        "id": "steel_rod_8mm",
        "name": "8mm Hardened Linear Rod + LM8UU",
        "short_name": "8mm Smooth Rod",
        "kind": "smooth_rod",
        "width_mm": 8.0,
        "height_mm": 8.0,
        "notes": "Unsupported 8 mm chrome steel shaft with LM8UU ball bushing (no extrusion composite flange action)",
    },
    "steel_rod_10mm": {
        "id": "steel_rod_10mm",
        "name": "10mm Hardened Linear Rod + LM10UU",
        "short_name": "10mm Smooth Rod",
        "kind": "smooth_rod",
        "width_mm": 10.0,
        "height_mm": 10.0,
        "notes": "Unsupported 10 mm chrome steel shaft with LM10UU ball bushing (2.44x bending EI vs 8 mm rod)",
    },
    "steel_rod_12mm": {
        "id": "steel_rod_12mm",
        "name": "12mm Hardened Linear Rod + LM12UU",
        "short_name": "12mm Smooth Rod",
        "kind": "smooth_rod",
        "width_mm": 12.0,
        "height_mm": 12.0,
        "notes": "Heavy 12 mm chrome steel shaft with LM12UU ball bushing (5.06x bending EI vs 8 mm rod)",
    },
    "none": {
        "id": "none",
        "name": "None (Bare Frame / No Z Guide Rail)",
        "short_name": "None",
        "kind": "none",
        "width_mm": 0.0,
        "height_mm": 0.0,
        "notes": "Baseline bare frame column without bolted Z rail or steel guide rod",
    },
}

_EDDY_PROBE_COMPATIBLE_TOOLHEADS: list[str] = [
    "stealthburner",
    "stealthburner_tap",
    "xol_compact",
    "a4t_beacon",
    "dragon_burner",
    "archetype_cpap",
    "anthead",
    "monolith_toolhead_cpap",
    "microwaved_bowden",
    "microwaved_bowden_chube",
    "el_fuego",
    "takeoff_wc",
    "vz_printhead_cnc",
    "vz_printhead_printed",
    "trinity_1_6_dav",
    "trinity_1_6_chube",
    "p4t",
    "rx_toolhead_v55",
    "dreadnaught_cpap",
    "uap_v6",
    "fiberstream_cpap",
    "sheethead",
    "sphinx_tlw",
    "eva3",
    "heavy_uhf_long",
]

# Per-toolhead eddy-current probe mount catalog (31.6 mm 2x M3 Beacon/Cartographer mounting pattern).
# Matches baked CAD manifests under src/printsim/assets/hardware/mounts/probe_mount_*/manifest.json.
PROBE_MOUNT_CATALOG: dict[str, dict[str, Any]] = {
    "stealthburner": {
        "toolhead_preset_id": "stealthburner",
        "mount_asset_id": "probe_mount_stealthburner",
        "name": "StealthBurner Eddy-Current Probe Mount",
        "y_offset_from_nozzle_mm": 24.1,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 8.5,
        "mount_stiffness_n_per_mm": 140.0,
        "is_integrated_chassis": False,
        "is_polymer": True,
        "port0_mm": [0.0, 0.0, 0.0],
        "port1_mm": [0.0, 6.5, -26.0],
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "stealthburner_tap": {
        "toolhead_preset_id": "stealthburner_tap",
        "mount_asset_id": "probe_mount_stealthburner",
        "name": "StealthBurner Eddy-Current Probe Mount (replaces Tap)",
        "y_offset_from_nozzle_mm": 24.1,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 8.5,
        "mount_stiffness_n_per_mm": 140.0,
        "is_integrated_chassis": False,
        "is_polymer": True,
        "port0_mm": [0.0, 0.0, 0.0],
        "port1_mm": [0.0, 6.5, -26.0],
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "xol_compact": {
        "toolhead_preset_id": "xol_compact",
        "mount_asset_id": "probe_mount_xol",
        "name": "XOL Compact Eddy-Current Probe Mount",
        "y_offset_from_nozzle_mm": 22.5,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 6.8,
        "mount_stiffness_n_per_mm": 165.0,
        "is_integrated_chassis": False,
        "is_polymer": True,
        "port0_mm": [0.0, 0.0, 0.0],
        "port1_mm": [0.0, 5.0, -22.0],
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "a4t_beacon": {
        "toolhead_preset_id": "a4t_beacon",
        "mount_asset_id": "probe_mount_a4t",
        "name": "A4T Eddy-Current Probe Mount",
        "y_offset_from_nozzle_mm": 22.0,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 6.5,
        "mount_stiffness_n_per_mm": 180.0,
        "is_integrated_chassis": False,
        "is_polymer": True,
        "port0_mm": [0.0, 0.0, 0.0],
        "port1_mm": [0.0, 4.5, -21.5],
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "dragon_burner": {
        "toolhead_preset_id": "dragon_burner",
        "mount_asset_id": "probe_mount_dragon_burner",
        "name": "Dragon Burner Eddy-Current Probe Mount",
        "y_offset_from_nozzle_mm": 27.5,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 6.2,
        "mount_stiffness_n_per_mm": 160.0,
        "is_integrated_chassis": False,
        "is_polymer": True,
        "port0_mm": [0.0, 0.0, 0.0],
        "port1_mm": [0.0, 5.5, -20.0],
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "archetype_cpap": {
        "toolhead_preset_id": "archetype_cpap",
        "mount_asset_id": "probe_mount_archetype",
        "name": "Archetype CPAP Eddy-Current Probe Mount",
        "y_offset_from_nozzle_mm": 23.5,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 7.4,
        "mount_stiffness_n_per_mm": 175.0,
        "is_integrated_chassis": False,
        "is_polymer": True,
        "port0_mm": [0.0, 0.0, 0.0],
        "port1_mm": [0.0, 6.0, -24.0],
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "anthead": {
        "toolhead_preset_id": "anthead",
        "mount_asset_id": "probe_mount_anthead",
        "name": "AntHead Eddy-Current Probe Mount",
        "y_offset_from_nozzle_mm": 21.0,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 5.6,
        "mount_stiffness_n_per_mm": 170.0,
        "is_integrated_chassis": False,
        "is_polymer": True,
        "port0_mm": [0.0, 0.0, 0.0],
        "port1_mm": [0.0, 4.0, -19.0],
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "monolith_toolhead_cpap": {
        "toolhead_preset_id": "monolith_toolhead_cpap",
        "mount_asset_id": None,
        "name": "Integrated SLM Monolith Eddy Probe Boss (Beacon RevH Normal)",
        "y_offset_from_nozzle_mm": 17.0,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 420.0,
        "is_integrated_chassis": True,
        "is_polymer": False,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "microwaved_bowden": {
        "toolhead_preset_id": "microwaved_bowden",
        "mount_asset_id": None,
        "name": "Integrated SLM Microwaved Bowden Eddy Probe Boss",
        "y_offset_from_nozzle_mm": 20.5,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 460.0,
        "is_integrated_chassis": True,
        "is_polymer": False,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "microwaved_bowden_chube": {
        "toolhead_preset_id": "microwaved_bowden_chube",
        "mount_asset_id": None,
        "name": "Integrated SLM Microwaved Chube Eddy Probe Boss",
        "y_offset_from_nozzle_mm": 20.5,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 460.0,
        "is_integrated_chassis": True,
        "is_polymer": False,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "el_fuego": {
        "toolhead_preset_id": "el_fuego",
        "mount_asset_id": None,
        "name": "Integrated SLM El Fuego Eddy Probe Boss",
        "y_offset_from_nozzle_mm": 22.0,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 440.0,
        "is_integrated_chassis": True,
        "is_polymer": False,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "takeoff_wc": {
        "toolhead_preset_id": "takeoff_wc",
        "mount_asset_id": None,
        "name": "Integrated SLM Takeoff Duct Beacon RevH Boss",
        "y_offset_from_nozzle_mm": 0.0,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 420.0,
        "is_integrated_chassis": True,
        "is_polymer": False,
        "compatible_probes": [
            "beacon_revh",
            "beacon_low_profile",
            "cartographer_v3",
            "cartographer_low_profile",
        ],
    },
    "vz_printhead_cnc": {
        "toolhead_preset_id": "vz_printhead_cnc",
        "mount_asset_id": None,
        "name": "Integrated CNC Vz-Printhead Low-Profile Eddy Boss",
        "y_offset_from_nozzle_mm": 21.5,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 380.0,
        "is_integrated_chassis": True,
        "is_polymer": False,
        "compatible_probes": [
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_low_profile",
            "cartographer_v3",
            "beacon_revh",
        ],
    },
    "vz_printhead_printed": {
        "toolhead_preset_id": "vz_printhead_printed",
        "mount_asset_id": None,
        "name": "Integrated Printed Vz-Printhead Low-Profile Eddy Boss",
        "y_offset_from_nozzle_mm": 21.5,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 170.0,
        "is_integrated_chassis": True,
        "is_polymer": True,
        "compatible_probes": [
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_low_profile",
            "cartographer_v3",
            "beacon_revh",
        ],
    },
    "trinity_1_6_dav": {
        "toolhead_preset_id": "trinity_1_6_dav",
        "mount_asset_id": None,
        "name": "Integrated Trinity 1.6 Unibody Eddy Boss",
        "y_offset_from_nozzle_mm": 20.0,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 240.0,
        "is_integrated_chassis": True,
        "is_polymer": True,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "trinity_1_6_chube": {
        "toolhead_preset_id": "trinity_1_6_chube",
        "mount_asset_id": None,
        "name": "Integrated Trinity 1.6 Chube Unibody Eddy Boss",
        "y_offset_from_nozzle_mm": 20.0,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 240.0,
        "is_integrated_chassis": True,
        "is_polymer": True,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "p4t": {
        "toolhead_preset_id": "p4t",
        "mount_asset_id": None,
        "name": "Integrated P4T v1.4 Rear Eddy Boss",
        "y_offset_from_nozzle_mm": 26.0,
        "nozzle_recess_z_mm": 2.6,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 230.0,
        "is_integrated_chassis": True,
        "is_polymer": True,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "rx_toolhead_v55": {
        "toolhead_preset_id": "rx_toolhead_v55",
        "mount_asset_id": None,
        "name": "Integrated RX V5.5 Rear Eddy / Probe Mount",
        "y_offset_from_nozzle_mm": 38.3,
        "nozzle_recess_z_mm": 2.84,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 210.0,
        "is_integrated_chassis": True,
        "is_polymer": True,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "uap_v6": {
        "toolhead_preset_id": "uap_v6",
        "mount_asset_id": None,
        "name": "Integrated UAP V6 Rear Eddy Brace",
        "y_offset_from_nozzle_mm": 35.5,
        "nozzle_recess_z_mm": 2.5,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 240.0,
        "is_integrated_chassis": True,
        "is_polymer": True,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_revd",
        ],
    },
    "fiberstream_cpap": {
        "toolhead_preset_id": "fiberstream_cpap",
        "mount_asset_id": None,
        "name": "Integrated Fiberstream Rear Eddy Brace",
        "y_offset_from_nozzle_mm": 36.3,
        "nozzle_recess_z_mm": 2.5,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 220.0,
        "is_integrated_chassis": True,
        "is_polymer": True,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_revd",
        ],
    },
    "dreadnaught_cpap": {
        "toolhead_preset_id": "dreadnaught_cpap",
        "mount_asset_id": None,
        "name": "Integrated Dreadnaught Eddy Boss",
        "y_offset_from_nozzle_mm": 21.0,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 220.0,
        "is_integrated_chassis": True,
        "is_polymer": True,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "sheethead": {
        "toolhead_preset_id": "sheethead",
        "mount_asset_id": None,
        "name": "Sheethead Rear-Duct / Bottom-Plate Eddy Mount",
        "y_offset_from_nozzle_mm": 21.6,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 350.0,
        "is_integrated_chassis": True,
        "is_polymer": False,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "sphinx_tlw": {
        "toolhead_preset_id": "sphinx_tlw",
        "mount_asset_id": None,
        "name": "Integrated Sphinx tLW Eddy Boss",
        "y_offset_from_nozzle_mm": 22.0,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 0.0,
        "mount_stiffness_n_per_mm": 210.0,
        "is_integrated_chassis": True,
        "is_polymer": True,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
    "eva3": {
        "toolhead_preset_id": "eva3",
        "mount_asset_id": None,
        "name": "EVA 3 Rear Eddy Probe Adapter Bracket",
        "y_offset_from_nozzle_mm": 25.0,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 7.5,
        "mount_stiffness_n_per_mm": 145.0,
        "is_integrated_chassis": False,
        "is_polymer": True,
        "compatible_probes": [
            "cartographer_low_profile",
            "cartographer_flat",
            "beacon_low_profile",
            "cartographer_v3",
            "beacon_revh",
        ],
    },
    "heavy_uhf_long": {
        "toolhead_preset_id": "heavy_uhf_long",
        "mount_asset_id": None,
        "name": "UHF Long-Drop Eddy Probe Adapter Bracket",
        "y_offset_from_nozzle_mm": 26.0,
        "nozzle_recess_z_mm": 2.8,
        "mount_mass_g": 9.0,
        "mount_stiffness_n_per_mm": 125.0,
        "is_integrated_chassis": False,
        "is_polymer": True,
        "compatible_probes": [
            "cartographer_v3",
            "cartographer_flat",
            "cartographer_low_profile",
            "beacon_revh",
            "beacon_low_profile",
        ],
    },
}

# Z-probe carriage architecture catalog (mass, forward CoG overhang shift, sliding-rail pitch compliance,
# plus concrete Cartographer3D & Beacon RevH eddy-current probe variants with onboard ADXL345 datums).
Z_PROBE_CATALOG: dict[str, dict] = {
    "static_eddy": {
        "id": "static_eddy",
        "name": "Static Eddy / Rigid (Beacon / Cartographer)",
        "short_name": "Static Eddy",
        "probe_family": "generic_eddy",
        "added_mass_g": 0.0,
        "probe_mass_g": 0.0,
        "cog_y_shift_mm": 0.0,
        "compliance_factor": 1.0,
        "onboard_accel": None,
        "adxl_source_id": None,
        "asset_id": None,
        "compatible_toolheads": list(_EDDY_PROBE_COMPATIBLE_TOOLHEADS),
        "cost_usd": 75.0,
        "notes": "Rigidly bolted non-contact eddy probe baseline; zero carriage play and lowest moving mass",
    },
    "cartographer_v3": {
        "id": "cartographer_v3",
        "name": "Cartographer 3D v3/v4 (Standard Vertical Header)",
        "short_name": "Cartographer v3",
        "probe_family": "cartographer",
        "variant": "standard",
        "asset_id": "cartographer_v3_standard",
        "added_mass_g": 5.5,
        "probe_mass_g": 5.5,
        "cog_y_shift_mm": 0.0,
        "compliance_factor": 1.0,
        "onboard_accel": "ADXL345",
        "adxl_source_id": "probe_carto",
        "adxl_local_offset_mm": [4.0, -0.5, 3.65],
        "coil_local_offset_mm": [0.0, -14.5, -1.6],
        "connector_exit_local_mm": [0.0, 1.5, 9.2],
        "nozzle_recess_z_mm": 2.8,
        "mounting_hole_spacing_mm": 31.6,
        "interface": "usb_can",
        "max_temp_c": 85.0,
        "stationary_noise_mm_s2": 20.0,
        "sensor_angle_error_deg": 1.4,
        "compatible_toolheads": list(_EDDY_PROBE_COMPATIBLE_TOOLHEADS),
        "cost_usd": 42.0,
        "notes": "Cartographer 3D v3/v4 eddy-current probe (5.5 g) with stacked MCU daughterboard, vertical JST-PH, and onboard ADXL345 selectable for input shaping.",
    },
    "cartographer_flat": {
        "id": "cartographer_flat",
        "name": "Cartographer 3D v3/v4 (Flat Pack)",
        "short_name": "Carto Flat Pack",
        "probe_family": "cartographer",
        "variant": "flat_pack",
        "asset_id": "cartographer_v3_flat",
        "added_mass_g": 4.8,
        "probe_mass_g": 4.8,
        "cog_y_shift_mm": 0.0,
        "compliance_factor": 1.0,
        "onboard_accel": "ADXL345",
        "adxl_source_id": "probe_carto",
        "adxl_local_offset_mm": [4.0, -2.5, 0.45],
        "coil_local_offset_mm": [0.0, -14.5, -1.6],
        "connector_exit_local_mm": [0.0, 4.5, 0.2],
        "nozzle_recess_z_mm": 2.8,
        "mounting_hole_spacing_mm": 31.6,
        "interface": "usb_can",
        "max_temp_c": 85.0,
        "stationary_noise_mm_s2": 20.0,
        "sensor_angle_error_deg": 1.3,
        "compatible_toolheads": list(_EDDY_PROBE_COMPATIBLE_TOOLHEADS),
        "cost_usd": 39.0,
        "notes": "Ultra-thin single-PCB Cartographer 3D Flat Pack (4.8 g, 2.6 mm stack) with onboard ADXL345 for tight X-carriage clearance.",
    },
    "cartographer_low_profile": {
        "id": "cartographer_low_profile",
        "name": "Cartographer 3D v4 (Low-Profile Right-Angle)",
        "short_name": "Carto Low-Profile",
        "probe_family": "cartographer",
        "variant": "low_profile",
        "asset_id": "cartographer_v3_low_profile",
        "added_mass_g": 5.2,
        "probe_mass_g": 5.2,
        "cog_y_shift_mm": 0.0,
        "compliance_factor": 1.0,
        "onboard_accel": "ADXL345",
        "adxl_source_id": "probe_carto",
        "adxl_local_offset_mm": [4.0, -2.5, 0.45],
        "coil_local_offset_mm": [0.0, -14.5, -1.6],
        "connector_exit_local_mm": [0.0, 6.0, 2.1],
        "nozzle_recess_z_mm": 2.8,
        "mounting_hole_spacing_mm": 31.6,
        "interface": "usb_can",
        "max_temp_c": 105.0,
        "stationary_noise_mm_s2": 20.0,
        "sensor_angle_error_deg": 1.3,
        "compatible_toolheads": list(_EDDY_PROBE_COMPATIBLE_TOOLHEADS),
        "cost_usd": 48.0,
        "notes": "Low-profile right-angle rear-exit Cartographer 3D v4 (5.2 g, 105 C high-temp Survey Touch) with onboard ADXL345.",
    },
    "beacon_revh": {
        "id": "beacon_revh",
        "name": "Beacon3D Rev H (Normal Top Cable Exit)",
        "short_name": "Beacon Rev H",
        "probe_family": "beacon",
        "variant": "normal",
        "asset_id": "beacon_revh_normal",
        "added_mass_g": 3.3,
        "probe_mass_g": 3.3,
        "cog_y_shift_mm": 0.0,
        "compliance_factor": 1.0,
        "onboard_accel": "ADXL345-class",
        "adxl_source_id": "probe_beacon",
        "adxl_local_offset_mm": [4.5, -2.5, 0.45],
        "coil_local_offset_mm": [0.0, -14.5, -1.6],
        "connector_exit_local_mm": [0.0, 1.5, 6.2],
        "nozzle_recess_z_mm": 2.8,
        "mounting_hole_spacing_mm": 31.6,
        "interface": "usb",
        "max_temp_c": 110.0,
        "stationary_noise_mm_s2": 18.0,
        "sensor_angle_error_deg": 1.2,
        "compatible_toolheads": list(_EDDY_PROBE_COMPATIBLE_TOOLHEADS),
        "cost_usd": 80.0,
        "notes": "Ultralight 3.3 g Beacon3D Rev H eddy-current & Contact probe (110 C rated) with integrated nozzle-adjacent accelerometer.",
    },
    "beacon_low_profile": {
        "id": "beacon_low_profile",
        "name": "Beacon3D Rev H (Low-Profile Rear Exit)",
        "short_name": "Beacon Low-Profile",
        "probe_family": "beacon",
        "variant": "low_profile",
        "asset_id": "beacon_revh_low_profile",
        "added_mass_g": 3.3,
        "probe_mass_g": 3.3,
        "cog_y_shift_mm": 0.0,
        "compliance_factor": 1.0,
        "onboard_accel": "ADXL345-class",
        "adxl_source_id": "probe_beacon",
        "adxl_local_offset_mm": [4.5, -2.5, 0.45],
        "coil_local_offset_mm": [0.0, -14.5, -1.6],
        "connector_exit_local_mm": [0.0, 6.25, 1.7],
        "nozzle_recess_z_mm": 2.8,
        "mounting_hole_spacing_mm": 31.6,
        "interface": "usb",
        "max_temp_c": 110.0,
        "stationary_noise_mm_s2": 18.0,
        "sensor_angle_error_deg": 1.2,
        "compatible_toolheads": list(_EDDY_PROBE_COMPATIBLE_TOOLHEADS),
        "cost_usd": 80.0,
        "notes": "Low-profile flush rear-exit Beacon3D Rev H (3.3 g, 5.1 mm height, 110 C) with integrated accelerometer for tight carriage envelopes.",
    },
    "klicky_inductive": {
        "id": "klicky_inductive",
        "name": "Klicky / Inductive / Omron (Static Dock)",
        "short_name": "Klicky / Inductive",
        "probe_family": "docked",
        "added_mass_g": 12.0,
        "probe_mass_g": 12.0,
        "cog_y_shift_mm": -1.5,
        "compliance_factor": 0.98,
        "onboard_accel": None,
        "adxl_source_id": None,
        "asset_id": None,
        "compatible_toolheads": list(_EDDY_PROBE_COMPATIBLE_TOOLHEADS),
        "cost_usd": 15.0,
        "notes": "Docked microswitch or inductive probe; near-zero carriage compliance penalty",
    },
    "cnc_tap": {
        "id": "cnc_tap",
        "name": "CNC Voron Tap (ChaoticLab / Al Rail)",
        "short_name": "CNC Tap",
        "probe_family": "tap",
        "added_mass_g": 62.0,
        "probe_mass_g": 62.0,
        "cog_y_shift_mm": -6.5,
        "compliance_factor": 0.58,
        "onboard_accel": None,
        "adxl_source_id": None,
        "asset_id": None,
        "compatible_toolheads": ["stealthburner", "stealthburner_tap", "xol_compact", "dragon_burner"],
        "cost_usd": 55.0,
        "notes": "Nozzle-probing CNC optical rail; adds ~62g mass, forward overhang, and sliding-block pitch compliance (~12-20 Hz drop)",
    },
    "printed_tap": {
        "id": "printed_tap",
        "name": "Printed Voron Tap (ABS/ASA Sliding Rail)",
        "short_name": "Printed Tap",
        "probe_family": "tap",
        "added_mass_g": 78.0,
        "probe_mass_g": 78.0,
        "cog_y_shift_mm": -8.5,
        "compliance_factor": 0.34,
        "onboard_accel": None,
        "adxl_source_id": None,
        "asset_id": None,
        "compatible_toolheads": ["stealthburner", "stealthburner_tap", "xol_compact", "dragon_burner"],
        "cost_usd": 18.0,
        "notes": "Classic printed Tap carriage; adds ~78g and major sliding-mount flop (often 18-30 Hz resonance drop)",
    },
}
_hydrate_z_probe_catalog(Z_PROBE_CATALOG)

# CoreXY belt routing & idler shaft architecture catalog
BELT_ROUTING_CATALOG: dict[str, dict] = {
    "stock_corexy": {
        "id": "stock_corexy",
        "name": "Stock CoreXY Routing (Standard Bolt Idlers)",
        "short_name": "Stock CoreXY",
        "span_factor": 1.0,
        "idler_stiffness_factor": 1.0,
        "notes": "Standard perimeter CoreXY belt path with conventional M5 bolt idlers",
    },
    "monolith_short": {
        "id": "monolith_short",
        "name": "Monolith Short Path + Live-Shaft Idlers",
        "short_name": "Monolith Short",
        "span_factor": 0.86,
        "idler_stiffness_factor": 1.45,
        "notes": "14% shorter belt path with press-fit live-shaft idlers eliminating M5 bolt bending",
    },
}

# Bed frame mounting hardware catalog (SI-friendly explicit units; Slocum Hertzian kinematic vs elastomeric/spring stiffness)
BED_MOUNT_CATALOG: dict[str, dict] = {
    "kinematic_3pt": {
        "id": "kinematic_3pt",
        "name": "3-Point Maxwell Kinematic",
        "short_name": "Kinematic 3-Pt",
        "mount_points": 3,
        "k_axial_n_per_mm": 32000.0,
        "k_lateral_n_per_mm": 24000.0,
        "k_restraint_thermal_n_per_m": 0.0,
        "k_restraint_thermal": 0.0,  # deprecated alias
        "damping_delta": 0.0,
        "standoff_height_mm": 16.0,
        "radial_dof_mode": "maxwell_vgroove",
        "tap_rated": False,
        "mount_inset_ratio": 0.38,
        "cost_usd": 45.0,
        "notes": "Zero radial thermal constraint (no taco bow) with high Hertzian hardened-steel ball-groove stiffness",
    },
    "whopping_pochard_kinematic": {
        "id": "whopping_pochard_kinematic",
        "name": "Whopping Pochard Leaf-Spring Kinematic",
        "short_name": "Whopping Pochard",
        "mount_points": 3,
        "k_axial_n_per_mm": 24000.0,
        "k_lateral_n_per_mm": 16000.0,
        "k_restraint_thermal_n_per_m": 0.0,
        "k_restraint_thermal": 0.0,  # deprecated alias
        "damping_delta": 0.002,
        "standoff_height_mm": 14.0,
        "radial_dof_mode": "radial_flexure",
        "tap_rated": True,
        "mount_inset_ratio": 0.38,
        "cost_usd": 65.0,
        "notes": "Preloaded spring-steel leaf kinematic mount: zero thermal taco bow and rated for Voron Tap probing loads",
    },
    "trident_3pt_standoffs": {
        "id": "trident_3pt_standoffs",
        "name": "3-Point Trident Bakelite Standoffs + GE5C",
        "short_name": "Trident 3-Pt Bakelite",
        "mount_points": 3,
        "k_axial_n_per_mm": 18000.0,
        "k_lateral_n_per_mm": 9500.0,
        "k_restraint_thermal_n_per_m": 3.8e6,
        "k_restraint_thermal": 22.0,  # deprecated alias
        "damping_delta": 0.003,
        "standoff_height_mm": 10.0,
        "radial_dof_mode": "slotted_3pt_bakelite",
        "tap_rated": True,
        "mount_inset_ratio": 0.38,
        "cost_usd": 16.0,
        "notes": "Stock Voron/Siboor Trident 3-point Bakelite thermal-isolation standoffs on 2020 T-subframe with GE5C spherical Z-joints",
    },
    "cnc_kelvin_magnetic": {
        "id": "cnc_kelvin_magnetic",
        "name": "CNC N48SH Magnetic Kelvin Kinematic (MRW / ChaoticLab)",
        "short_name": "CNC Kelvin Mag",
        "mount_points": 3,
        "k_axial_n_per_mm": 42000.0,
        "k_lateral_n_per_mm": 30000.0,
        "k_restraint_thermal_n_per_m": 0.0,
        "k_restraint_thermal": 0.0,  # deprecated alias
        "damping_delta": 0.001,
        "standoff_height_mm": 15.0,
        "radial_dof_mode": "kelvin_cone_vee_flat",
        "tap_rated": False,
        "mount_inset_ratio": 0.38,
        "cost_usd": 75.0,
        "notes": "3-point CNC aluminum Kelvin coupling (cone + V-groove + flat) with hardened steel balls and 150C N48SH magnetic preload: zero thermal taco and very high Hertzian Z stiffness",
    },
    "captive_belleville_kinematic": {
        "id": "captive_belleville_kinematic",
        "name": "Super-Stiff Captive Belleville Kinematic (Tap-Rated)",
        "short_name": "Captive Belleville",
        "mount_points": 3,
        "k_axial_n_per_mm": 52000.0,
        "k_lateral_n_per_mm": 36000.0,
        "k_restraint_thermal_n_per_m": 0.0,
        "k_restraint_thermal": 0.0,  # deprecated alias
        "damping_delta": 0.002,
        "standoff_height_mm": 16.0,
        "radial_dof_mode": "maxwell_vgroove",
        "tap_rated": True,
        "mount_inset_ratio": 0.38,
        "cost_usd": 95.0,
        "notes": "Hardened steel ball-in-V-groove kinematic contacts mechanically preloaded with captive shoulder bolts and Belleville disc springs: highest kinematic Z stiffness, zero thermal taco, fully Tap-rated",
    },
    "dual_leaf_ti_kinematic": {
        "id": "dual_leaf_ti_kinematic",
        "name": "Dual-Blade Ti/301 Leaf-Spring Kinematic (Annex / Heavy Pochard)",
        "short_name": "Dual-Blade Ti Leaf",
        "mount_points": 3,
        "k_axial_n_per_mm": 38000.0,
        "k_lateral_n_per_mm": 26000.0,
        "k_restraint_thermal_n_per_m": 0.0,
        "k_restraint_thermal": 0.0,  # deprecated alias
        "damping_delta": 0.003,
        "standoff_height_mm": 14.0,
        "radial_dof_mode": "radial_flexure",
        "tap_rated": True,
        "mount_inset_ratio": 0.38,
        "cost_usd": 88.0,
        "notes": "Stacked twin spring-steel/Ti-6Al-4V radial leaf flexures: +58% higher Z stiffness than single-blade Pochard with zero play, zero thermal taco, and Tap rating",
    },
    "spherical_3pt_ratrig": {
        "id": "spherical_3pt_ratrig",
        "name": "RatRig V-Core 3/4 3-Pt Spherical Pivot Kinematic",
        "short_name": "RatRig Spherical 3-Pt",
        "mount_points": 3,
        "k_axial_n_per_mm": 30000.0,
        "k_lateral_n_per_mm": 20000.0,
        "k_restraint_thermal_n_per_m": 1.5e6,
        "k_restraint_thermal": 8.0,  # deprecated alias
        "damping_delta": 0.002,
        "standoff_height_mm": 15.0,
        "radial_dof_mode": "radial_flexure",
        "tap_rated": True,
        "mount_inset_ratio": 0.38,
        "cost_usd": 58.0,
        "notes": "3-point spherical ball-socket Z-arm pivots with radial thermal glide slot: eliminates tramming bind on large 300-500mm beds with high vertical Tap stiffness",
    },
    "craz_kinematic_ge5c": {
        "id": "craz_kinematic_ge5c",
        "name": "Monolith Cra-Z 2+2+2 Double-Wishbone GE5C",
        "short_name": "Monolith Cra-Z",
        "mount_points": 3,
        "k_axial_n_per_mm": 34000.0,
        "k_lateral_n_per_mm": 24000.0,
        "k_restraint_thermal_n_per_m": 0.0,
        "k_restraint_thermal": 0.0,
        "damping_delta": 0.002,
        "standoff_height_mm": 15.0,
        "radial_dof_mode": "double_wishbone_ge5c",
        "tap_rated": True,
        "mount_inset_ratio": 0.38,
        "cost_usd": 78.0,
        "notes": "Monolith SLM 2+2+2 double-wishbone bed suspension with GE5C spherical bearings close to Z rails + cylindrical bed-edge joints, gravity-preloaded in XY; zero thermal taco bow, drop-in for 3-screw Trident or 4-belt fixed-gantry V2.",
    },
    "rigid_4pt": {
        "id": "rigid_4pt",
        "name": "4-Point Rigid Hard-Bolted Standoffs",
        "short_name": "Rigid 4-Pt",
        "mount_points": 4,
        "k_axial_n_per_mm": 65000.0,
        "k_lateral_n_per_mm": 40000.0,
        "k_restraint_thermal_n_per_m": 8.0e7,  # B-13: 2x opposing rigid steel standoff lateral pair (N/m)
        "k_restraint_thermal": 8000.0,  # deprecated alias
        "damping_delta": -0.002,
        "standoff_height_mm": 12.0,
        "radial_dof_mode": "rigid_all",
        "tap_rated": True,
        "mount_inset_ratio": 0.38,
        "cost_usd": 12.0,
        "notes": "Highest mechanical rigidity (solid metal standoffs), but over-constrains thermal expansion (taco buckling above 80 C)",
    },
    "floating_4pt": {
        "id": "floating_4pt",
        "name": "4-Point Floating / Slotted Tabs",
        "short_name": "Floating 4-Pt",
        "mount_points": 4,
        "k_axial_n_per_mm": 12000.0,
        "k_lateral_n_per_mm": 6000.0,
        "k_restraint_thermal_n_per_m": 2.8e6,
        "k_restraint_thermal": 18.0,  # deprecated alias
        "damping_delta": 0.002,
        "standoff_height_mm": 12.0,
        "radial_dof_mode": "slotted_1fixed_3float",
        "tap_rated": True,
        "mount_inset_ratio": 0.38,
        "cost_usd": 22.0,
        "notes": "Slotted/shoulder-bolt tabs relieve radial thermal expansion with solid vertical support",
    },
    "silicone_4pt": {
        "id": "silicone_4pt",
        "name": "4-Point Silicone Spacers (70A)",
        "short_name": "Silicone 4-Pt",
        "mount_points": 4,
        "k_axial_n_per_mm": 48.0,
        "k_lateral_n_per_mm": 16.0,
        "k_restraint_thermal_n_per_m": 32000.0,
        "k_restraint_thermal": 12.0,  # deprecated alias
        "damping_delta": 0.008,
        "standoff_height_mm": 16.0,
        "radial_dof_mode": "elastomer_shear",
        "tap_rated": False,
        "mount_inset_ratio": 0.38,
        "cost_usd": 10.0,
        "notes": "Compliant 70A silicone columns relieve thermal stress and add damping, but allow noticeable bed bounce/tilt",
    },
    "silicone_4pt_clamped": {
        "id": "silicone_4pt_clamped",
        "name": "4-Point Silicone Spacers, Torqued Through-Bolt (VzBot M3x50)",
        "short_name": "Silicone 4-Pt Clamped",
        "mount_points": 4,
        # Preloaded bolted joint (plate -> 16 mm 70A spacer -> bed frame -> knob): for small-amplitude
        # vibration the M3 screw carries load in parallel with the elastomer until preload is lost.
        # Axial: screw EA/L = 200 GPa * 4.5 mm^2 / 50 mm ~ 18 kN/mm, capped by knob/frame flex.
        # Lateral: M3 minor-diameter shank bending over the 16 mm spacer, 3EI/L^3..12EI/L^3 = 235..940.
        "k_axial_n_per_mm": 2000.0,
        "k_lateral_n_per_mm": 400.0,
        # Large slow thermal growth (~0.3 mm radial at 110 C) slips through M3 hole clearance first,
        # so thermal restraint stays near 2x the free silicone shear rather than the shank stiffness.
        "k_restraint_thermal_n_per_m": 64000.0,
        "k_restraint_thermal": 64.0,  # deprecated alias
        "damping_delta": 0.006,
        "standoff_height_mm": 16.0,
        "radial_dof_mode": "elastomer_shear",
        "tap_rated": False,
        "mount_inset_ratio": 0.38,
        "cost_usd": 12.0,
        "notes": "VzBot-style silicone spacers clamped by M3x50 countersunk screws into bed-frame knobs: stiff preloaded joint for vibration, still leveling-adjustable",
    },
    "springs_3pt": {
        "id": "springs_3pt",
        "name": "3-Point Bed Springs + Thumbscrews (Voron V0.2)",
        "short_name": "Springs 3-Pt (V0)",
        "mount_points": 3,
        "k_axial_n_per_mm": 14.0,
        "k_lateral_n_per_mm": 4.0,
        "k_restraint_thermal_n_per_m": 7500.0,
        "k_restraint_thermal": 7.5,  # deprecated alias
        "damping_delta": 0.004,
        "standoff_height_mm": 14.0,
        "radial_dof_mode": "coil_spring_shear",
        "tap_rated": False,
        "mount_inset_ratio": 0.38,
        "cost_usd": 5.0,
        "notes": "Stock Voron V0.2 3-point M3 bed compression springs with knurled thumbnuts on 1515/Kirigami cantilevered bed carrier",
    },
    "springs_4pt": {
        "id": "springs_4pt",
        "name": "4-Point Yellow Die Springs",
        "short_name": "Springs 4-Pt",
        "mount_points": 4,
        "k_axial_n_per_mm": 16.0,
        "k_lateral_n_per_mm": 4.5,
        "k_restraint_thermal_n_per_m": 9000.0,
        "k_restraint_thermal": 8.0,  # deprecated alias
        "damping_delta": 0.004,
        "standoff_height_mm": 20.0,
        "radial_dof_mode": "coil_spring_shear",
        "tap_rated": False,
        "mount_inset_ratio": 0.38,
        "cost_usd": 6.0,
        "notes": "Classic leveling die springs; very low lateral & vertical stiffness prone to bed ringing and Z-bounce",
    },
}

# Machine benchtop feet / anti-vibration pad catalog (per-foot vertical & lateral stiffness).
# Calibrated to Gent/Lindley elastomer shape-factor mechanics, Sorbothane Data Sheet 101
# (50 Duro tan(delta) = 0.57-0.65 -> zeta ~ 0.28-0.32), HULA F8-22M + 95A TPU omnidirectional
# isolators, and CNC Kitchen 18 kg concrete paver on 25 mm closed-cell EVA/acoustic foam.
FRAME_FEET_CATALOG: dict[str, dict] = {
    "rigid_bolted": {
        "id": "rigid_bolted",
        "name": "Rigid Benchtop / Bolted",
        "short_name": "Rigid Bolted",
        "k_axial_n_per_mm": 0.0,
        "k_lateral_n_per_mm": 0.0,
        "damping_delta": 0.0,
        "loss_factor": 0.0,
        "friction_mu": None,
        "cost_usd": 4.0,
        "kit_mass_g": 45.0,
        "notes": "Idealized rigidly anchored frame feet",
    },
    "rubber_feet": {
        "id": "rubber_feet",
        "name": "Standard Rubber / TPU Feet",
        "short_name": "Rubber Feet",
        "k_axial_n_per_mm": 380.0,
        "k_lateral_n_per_mm": 148.0,
        "damping_delta": 0.006,
        "mount_damping_ratio": 0.06,
        "loss_factor": 0.12,
        "tan_delta_curve_hz": [(5.0, 0.11), (15.0, 0.12), (50.0, 0.13), (100.0, 0.14)],
        "dyn_stiffening_ref_hz": 15.0,
        "dyn_stiffening_exp": 0.05,
        "load_min_n": 10.0,
        "load_max_n": 250.0,
        "friction_mu": 0.70,
        "cost_usd": 6.0,
        "kit_mass_g": 60.0,
        "notes": "Typical Voron 65-70A neoprene/EPDM rubber or 95A TPU feet (SF=0.50, tan(delta)=0.12 @ 15 Hz)",
    },
    "anti_vib_pads": {
        "id": "anti_vib_pads",
        "name": "Soft Anti-Vibration Pads (Generic)",
        "short_name": "Anti-Vib Pads",
        "k_axial_n_per_mm": 65.0,
        "k_lateral_n_per_mm": 22.0,
        "damping_delta": 0.014,
        "mount_damping_ratio": 0.28,
        "loss_factor": 0.56,
        "tan_delta_curve_hz": [(5.0, 0.52), (15.0, 0.56), (30.0, 0.58), (50.0, 0.59)],
        "dyn_stiffening_ref_hz": 15.0,
        "dyn_stiffening_exp": 0.08,
        "load_min_n": 18.0,
        "load_max_n": 95.0,
        "friction_mu": 0.75,
        "cost_usd": 24.0,
        "kit_mass_g": 110.0,
        "notes": "Generic blended soft anti-vibration pad preset (~8-12 Hz lateral isolation, tan(delta)~0.56); pick HULA or Sorbothane 50D for hardware-specific dynamics",
    },
    "hula_feet": {
        "id": "hula_feet",
        "name": "HULA Omnidirectional Feet (F8-22M + 95A TPU)",
        "short_name": "HULA Feet",
        "k_axial_n_per_mm": 85.0,
        "k_lateral_n_per_mm": 24.0,
        "damping_delta": 0.012,
        "mount_damping_ratio": 0.22,
        "loss_factor": 0.44,
        "tan_delta_curve_hz": [(5.0, 0.41), (15.0, 0.44), (30.0, 0.46), (50.0, 0.47)],
        "dyn_stiffening_ref_hz": 15.0,
        "dyn_stiffening_exp": 0.04,
        "load_min_n": 15.0,
        "load_max_n": 120.0,
        "max_lateral_stroke_mm": 2.5,
        "friction_mu": 0.55,
        "cost_usd": 25.0,
        "kit_mass_g": 160.0,
        "notes": "F8-22M steel thrust bearing + 95A TPU centering ring (85 N/mm vertical resists tilt/rocking; 24 N/mm omnidirectional XY glide, ±2.5 mm travel, tan(delta)=0.44)",
    },
    "sorbothane_50d": {
        "id": "sorbothane_50d",
        "name": "Sorbothane 50D Hemispheres (1.5\")",
        "short_name": "Sorbothane 50D",
        "k_axial_n_per_mm": 45.0,
        "k_lateral_n_per_mm": 18.0,
        "damping_delta": 0.016,
        "mount_damping_ratio": 0.31,
        "loss_factor": 0.62,
        "tan_delta_curve_hz": [(5.0, 0.57), (15.0, 0.62), (30.0, 0.64), (50.0, 0.65)],
        "dyn_stiffening_ref_hz": 15.0,
        "dyn_stiffening_exp": 0.12,
        "load_min_n": 31.1,
        "load_max_n": 62.3,
        "temp_soften_ref_c": 22.0,
        "temp_soften_per_c": 0.012,
        "friction_mu": 0.90,
        "cost_usd": 32.0,
        "kit_mass_g": 140.0,
        "notes": "Sorbothane Data Sheet 101 50 Duro 1.5\" hemispheres (45/18 N/mm, rated 31-62 N/foot = 13-25 kg printer, tan(delta)=0.57-0.65 over 5-50 Hz)",
    },
    "paver_on_foam": {
        "id": "paver_on_foam",
        "name": "Concrete Paver on Foam Pad (18 kg Base)",
        "short_name": "Paver + Foam",
        "k_axial_n_per_mm": 215.0,
        "k_lateral_n_per_mm": 78.0,
        "damping_delta": 0.022,
        "mount_damping_ratio": 0.14,
        "loss_factor": 0.28,
        "tan_delta_curve_hz": [(5.0, 0.25), (15.0, 0.28), (30.0, 0.29), (50.0, 0.30)],
        "dyn_stiffening_ref_hz": 15.0,
        "dyn_stiffening_exp": 0.06,
        "load_min_n": 40.0,
        "load_max_n": 300.0,
        "friction_mu": 0.65,
        "cost_usd": 15.0,
        "kit_mass_g": 18200.0,
        "base_mass_kg": 18.0,
        "notes": "400x400x50 mm (18 kg) concrete paver on 25 mm EVA/acoustic foam (~10-15 Hz sway isolation, tan(delta)~0.28, lowers CoG & frame recoil)",
    },
    "suspended_lines": {
        "id": "suspended_lines",
        "name": "Suspended From Overhead Lines",
        "short_name": "Suspended",
        # Reference values only (4x Type III paracord, 600 mm drop, 15 kg printer). The solver
        # replaces them with k_axial = EA / L and the pendulum geometric stiffness
        # k_lateral = T / L = (M g / n) / L from `frame.suspension_line` & `frame.suspension_length_mm`.
        "k_axial_n_per_mm": 6.67,
        "k_lateral_n_per_mm": 0.061,
        "damping_delta": 0.0,
        "mount_damping_ratio": 0.05,
        "friction_mu": None,
        "cost_usd": 12.0,
        "kit_mass_g": 95.0,
        "notes": "Whole printer hangs from 4 overhead lines at the top frame corners: sub-1 Hz pendulum sway far below the shaper band, frame reacts as a free body (reduced-mass recoil), near-total structure-borne noise isolation",
    },
}

_hydrate_frame_feet_catalog(FRAME_FEET_CATALOG)

# Supporting bench / table surface impedance catalog (per-corner support stiffness, effective
# participating tabletop mass, structural/radiation loss factor, and tabletop sounding-board gain).
# Default "rigid" preserves idealized infinite-impedance ground for backward compatibility.
BENCH_SURFACE_CATALOG: dict[str, dict] = {
    "rigid": {
        "id": "rigid",
        "name": "Idealized Rigid Ground",
        "short_name": "Rigid Ground",
        "k_axial_n_per_mm": 0.0,
        "k_lateral_n_per_mm": 0.0,
        "effective_mass_kg": 0.0,
        "loss_factor": 0.0,
        "radiation_gain_db": 0.0,
        "notes": "Infinite-impedance rigid reference ground (zero bench compliance or wobble)",
    },
    "concrete_granite": {
        "id": "concrete_granite",
        "name": "Concrete Floor / Granite Surface Plate",
        "short_name": "Concrete / Granite",
        "k_axial_n_per_mm": 5000.0,
        "k_lateral_n_per_mm": 2500.0,
        "effective_mass_kg": 150.0,
        "loss_factor": 0.04,
        "radiation_gain_db": -12.0,
        "notes": "Massive masonry/granite support (>100 Hz support stiffness, minimal acoustic radiation)",
    },
    "heavy_workbench": {
        "id": "heavy_workbench",
        "name": "Heavy Shop Workbench (Butcher Block / Steel)",
        "short_name": "Heavy Workbench",
        "k_axial_n_per_mm": 800.0,
        "k_lateral_n_per_mm": 280.0,
        "effective_mass_kg": 45.0,
        "loss_factor": 0.08,
        "radiation_gain_db": -4.0,
        "notes": "Solid 45 mm timber/steel shop bench (~20-25 Hz sway, 45 kg effective mass, -4 dB vs hollow desk)",
    },
    "wood_desk": {
        "id": "wood_desk",
        "name": "Standard Wood Desk (IKEA Karlby / Office)",
        "short_name": "Wood Desk",
        "k_axial_n_per_mm": 280.0,
        "k_lateral_n_per_mm": 85.0,
        "effective_mass_kg": 18.0,
        "loss_factor": 0.10,
        "radiation_gain_db": 0.0,
        "notes": "Typical residential wooden desk (0 dB reference matching CNC Kitchen bare-table 67.7 dB(A) benchmark, ~14-18 Hz desk sway)",
    },
    "light_table": {
        "id": "light_table",
        "name": "Lightweight Hollow Table (IKEA Lack / Folding)",
        "short_name": "Light Table (Lack)",
        "k_axial_n_per_mm": 95.0,
        "k_lateral_n_per_mm": 24.0,
        "effective_mass_kg": 5.0,
        "loss_factor": 0.09,
        "radiation_gain_db": 4.5,
        "notes": "Hollow honeycomb / lightweight folding table (~10-14 Hz wobble, +4.5 dB sounding-board radiation)",
    },
}

_hydrate_bench_surface_catalog(BENCH_SURFACE_CATALOG)

# Suspension line catalog for `frame.feet_type = "suspended_lines"` (per single line; SI-friendly explicit units).
# `stiffness_ea_n` is the working-load secant axial stiffness EA [N] (force per unit strain) in the
# 10-25% of break-strength range used by a hanging printer, NOT the fibre modulus x nominal area.
SUSPENSION_LINE_CATALOG: dict[str, dict] = {
    "paracord_550": {
        "id": "paracord_550",
        "name": "550 Paracord (Nylon, 4 mm)",
        "short_name": "550 Paracord",
        "stiffness_ea_n": 4000.0,
        "break_strength_n": 2447.0,
        "design_factor": 10.0,
        "linear_mass_g_per_m": 6.6,
        "loss_factor": 0.10,
        "verification": "estimate",
        "notes": "MIL-C-5040H Type III: >=550 lbf (2447 N) break at >=30% elongation (secant EA <= 8.2 kN at break; ~half that in the light-load toe). Nylon beds in 3-6% and creeps, so re-level after the first days",
    },
    "uhmwpe_braid_200lb": {
        "id": "uhmwpe_braid_200lb",
        "name": "UHMWPE / Dyneema Braid (200 lb)",
        "short_name": "UHMWPE Braid",
        "stiffness_ea_n": 26000.0,
        "break_strength_n": 890.0,
        "design_factor": 5.0,
        "linear_mass_g_per_m": 0.75,
        "loss_factor": 0.03,
        "verification": "datasheet_scaled",
        "notes": "12-strand HMPE braid elastic elongation 0.46/0.70/0.96% at 10/20/30% of break (Samson AmSteel-Blue) -> EA ~ 29x break strength; Hangprinter firmware uses 20-100 kN for 1.1 mm line. Knots hold only ~35%: splice or use a design factor >= 5",
    },
    "nylon_mono_100lb": {
        "id": "nylon_mono_100lb",
        "name": "Nylon Monofilament (100 lb)",
        "short_name": "Nylon Mono",
        "stiffness_ea_n": 1700.0,
        "break_strength_n": 445.0,
        "design_factor": 10.0,
        "linear_mass_g_per_m": 0.73,
        "loss_factor": 0.08,
        "verification": "estimate",
        "notes": "Monofilament fishing line stretches 20-30% at break (secant EA ~ 4x break strength) and softens when damp; soft vertical bounce with a thin working-load margin",
    },
    "steel_cable_1_5mm": {
        "id": "steel_cable_1_5mm",
        "name": "Stainless Wire Rope (1.5 mm)",
        "short_name": "Steel Cable",
        "stiffness_ea_n": 101000.0,
        "break_strength_n": 1500.0,
        "design_factor": 5.0,
        "linear_mass_g_per_m": 9.0,
        "loss_factor": 0.015,
        "verification": "datasheet",
        "notes": "7x7 AISI 316 wire rope: E = 57.3 GPa on nominal area pi*D^2/4 (S3i) -> EA ~ 101 kN at 1.5 mm; no creep, lowest damping, stiffest vertical support",
    },
    "bungee_cord_6mm": {
        "id": "bungee_cord_6mm",
        "name": "Bungee Shock Cord (6 mm)",
        "short_name": "Bungee Cord",
        "stiffness_ea_n": 85.0,
        "break_strength_n": 534.0,
        "design_factor": 5.0,
        "linear_mass_g_per_m": 25.0,
        "loss_factor": 0.14,
        "verification": "datasheet_scaled",
        "notes": "MIL-C-5651 Type I 1/4 in shock cord: 10-18 lbf at 75% elongation (secant EA 60-107 N), 120 lbf break. ~1 Hz vertical bounce, the classic free-free modal-test suspension; needs long travel and the rubber ages",
    },
}

# Engineering catalog for frame extrusion cavity fillings (SI units; calibrated to Cortes & Castillo 2007,
# Suh & Lee 2008, Friend & Kinra 2000, Marhadi & Kinra 2005, and Mohring et al. 2015 tap-test literature)
EXTRUSION_FILLINGS: dict[str, dict] = {
    "none": {
        "id": "none",
        "name": "Hollow (Unfilled)",
        "short_name": "Hollow",
        "density_kg_m3": 0.0,
        "youngs_modulus_pa": 0.0,
        "bonded": False,
        "bond_efficiency": 0.0,
        "core_loss_factor": 0.005,
        "damping_boost": 0.0,
        "cost_per_kg_usd": 0.0,
        "color_hex": "#94a3b8",
        "notes": "Standard hollow aluminum extrusion (bare Al zeta ~ 0.002-0.003; assembled frame ~0.04)",
    },
    "pu_foam": {
        "id": "pu_foam",
        "name": "Expanding PU Acoustic Foam",
        "short_name": "PU Foam",
        "density_kg_m3": 45.0,
        "youngs_modulus_pa": 0.02e9,
        "bonded": False,
        "bond_efficiency": 0.0,
        "core_loss_factor": 0.06,
        "damping_boost": 0.008,
        "cost_per_kg_usd": 18.0,
        "color_hex": "#fde68a",
        "notes": "Ultra-light closed-cell acoustic deadening (delta_zeta=0.008); cuts high-frequency wall ringing with negligible mass or EI",
    },
    "silica_sand": {
        "id": "silica_sand",
        "name": "Kiln-Dried Silica Sand",
        "short_name": "Silica Sand",
        "density_kg_m3": 1550.0,
        "youngs_modulus_pa": 0.0,
        "bonded": False,
        "bond_efficiency": 0.0,
        "core_loss_factor": 0.08,
        "damping_boost": 0.022,
        "cost_per_kg_usd": 1.5,
        "color_hex": "#d6b88d",
        "notes": "Granular Coulomb particle friction damping (Friend & Kinra / Marhadi & Kinra: delta_zeta=0.022); zero bonded EI",
    },
    "lead_shot": {
        "id": "lead_shot",
        "name": "Fine Lead Shot (#8–#9)",
        "short_name": "Lead Shot",
        "density_kg_m3": 6800.0,
        "youngs_modulus_pa": 0.0,
        "bonded": False,
        "bond_efficiency": 0.0,
        "core_loss_factor": 0.14,
        "damping_boost": 0.038,
        "cost_per_kg_usd": 11.0,
        "color_hex": "#475569",
        "notes": "High-density granular impact & momentum-transfer damping (Marhadi & Kinra: delta_zeta=0.038); heavy mass lowers raw Hz",
    },
    "epoxy_granite": {
        "id": "epoxy_granite",
        "name": "Epoxy Granite (85% Quartz + Epoxy)",
        "short_name": "Epoxy Granite",
        "density_kg_m3": 2250.0,
        "youngs_modulus_pa": 30.0e9,
        "bonded": True,
        "bond_efficiency": 0.95,
        "core_loss_factor": 0.045,
        "damping_boost": 0.030,
        "cost_per_kg_usd": 9.5,
        "color_hex": "#64748b",
        "notes": "Mineral casting adheres strongly to cavity walls (eta_bond=0.95 -> +16-18% EI, Cortes/Suh delta_zeta=0.030)",
    },
    "uhpc_grout": {
        "id": "uhpc_grout",
        "name": "Non-Shrink UHPC / CSA Grout",
        "short_name": "UHPC Grout",
        "density_kg_m3": 2350.0,
        "youngs_modulus_pa": 42.0e9,
        "bonded": True,
        "bond_efficiency": 0.80,
        "core_loss_factor": 0.032,
        "damping_boost": 0.025,
        "cost_per_kg_usd": 4.5,
        "color_hex": "#9ca3af",
        "notes": "High-modulus cementitious grout (E=42 GPa, eta_bond=0.80 accounting for cure-shrinkage micro-slip -> +18-20% EI, delta_zeta=0.025)",
    },
}

# Gantry bracket / motor-mount / XY-joint material catalog (ISO 527 / ISO 75 TDS + Monolith data)
GANTRY_BRACKET_CATALOG: dict[str, dict] = {
    "abs_printed": {
        "id": "abs_printed",
        "name": "3D-Printed ABS / ASA (2.1 GPa)",
        "short_name": "Printed ABS",
        "youngs_modulus_gpa": 2.1,
        "hdt_c": 95.0,
        "creep_tension_limit_n": 45.0,
        "cnc_machined": False,
        "kit_cost_usd": 28.0,
        "carriage_mass_delta_g": 0.0,
        "color_hex": "#e63946",
    },
    "pet_cf_printed": {
        "id": "pet_cf_printed",
        "name": "3D-Printed PET-CF15 Annealed (5.2 GPa)",
        "short_name": "Printed PET-CF15",
        "youngs_modulus_gpa": 5.2,
        "hdt_c": 182.0,
        "creep_tension_limit_n": 75.0,
        "cnc_machined": False,
        "kit_cost_usd": 52.0,
        "carriage_mass_delta_g": 10.0,
        "color_hex": "#3b4252",
    },
    "pa12_cf_printed": {
        "id": "pa12_cf_printed",
        "name": "3D-Printed PA12-CF15 (3.3 GPa)",
        "short_name": "Printed PA12-CF",
        "youngs_modulus_gpa": 3.3,
        "hdt_c": 155.0,
        "creep_tension_limit_n": 65.0,
        "cnc_machined": False,
        "kit_cost_usd": 72.0,
        "carriage_mass_delta_g": 6.0,
        "color_hex": "#333840",
    },
    "abs_gf_printed": {
        "id": "abs_gf_printed",
        "name": "3D-Printed ABS-GF25 (3.75 GPa, 81°C HDT)",
        "short_name": "Printed ABS-GF25",
        "youngs_modulus_gpa": 3.75,
        "hdt_c": 81.0,
        "creep_tension_limit_n": 62.0,
        "cnc_machined": False,
        "kit_cost_usd": 52.0,
        "carriage_mass_delta_g": 4.0,
        "color_hex": "#3b4252",
    },
    "pc_pbt_gf_printed": {
        "id": "pc_pbt_gf_printed",
        "name": "3D-Printed PC-PBT-GF (6.1 GPa, 120°C HDT)",
        "short_name": "Printed PC-PBT-GF",
        "youngs_modulus_gpa": 6.1,
        "hdt_c": 120.0,
        "creep_tension_limit_n": 72.0,
        "cnc_machined": False,
        "kit_cost_usd": 78.0,
        "carriage_mass_delta_g": 8.0,
        "color_hex": "#334155",
    },
    "ppa_cf_printed": {
        "id": "ppa_cf_printed",
        "name": "3D-Printed PPA-CF Annealed (10.8 GPa)",
        "short_name": "Printed PPA-CF",
        "youngs_modulus_gpa": 10.8,
        "hdt_c": 196.0,
        "creep_tension_limit_n": 105.0,
        "cnc_machined": False,
        "kit_cost_usd": 98.0,
        "carriage_mass_delta_g": 9.0,
        "color_hex": "#2d333b",
    },
    "pps_cf_printed": {
        "id": "pps_cf_printed",
        "name": "3D-Printed PPS-CF Annealed (9.2 GPa, 252°C HDT)",
        "short_name": "Printed PPS-CF",
        "youngs_modulus_gpa": 9.2,
        "hdt_c": 252.0,
        "creep_tension_limit_n": 115.0,
        "cnc_machined": False,
        "kit_cost_usd": 120.0,
        "carriage_mass_delta_g": 12.0,
        "color_hex": "#23272e",
    },
    "slm_aluminum": {
        "id": "slm_aluminum",
        "name": "SLM 3D-Printed Aluminum AlSi10Mg (68 GPa)",
        "short_name": "SLM AlSi10Mg",
        "youngs_modulus_gpa": 68.0,
        "hdt_c": 300.0,
        "creep_tension_limit_n": 230.0,
        "cnc_machined": True,
        "manufacturing_process": "slm",
        "kit_cost_usd": 135.0,
        "carriage_mass_delta_g": 10.0,
        "color_hex": "#b8c4d0",
    },
    "slm_ti6al4v": {
        "id": "slm_ti6al4v",
        "name": "SLM 3D-Printed Titanium Ti-6Al-4V (110 GPa)",
        "short_name": "SLM Ti-6Al-4V",
        "youngs_modulus_gpa": 110.0,
        "hdt_c": 450.0,
        "creep_tension_limit_n": 340.0,
        "cnc_machined": True,
        "manufacturing_process": "slm",
        "kit_cost_usd": 295.0,
        "carriage_mass_delta_g": 28.0,
        "color_hex": "#7c7d8c",
    },
    "slm_maraging_steel": {
        "id": "slm_maraging_steel",
        "name": "SLM Maraging Steel MS1 1.2709 (180 GPa)",
        "short_name": "SLM MS1 Steel",
        "youngs_modulus_gpa": 180.0,
        "hdt_c": 450.0,
        "creep_tension_limit_n": 380.0,
        "cnc_machined": True,
        "manufacturing_process": "slm",
        "kit_cost_usd": 275.0,
        "carriage_mass_delta_g": 64.0,
        "color_hex": "#6b7280",
    },
    "slm_316l_steel": {
        "id": "slm_316l_steel",
        "name": "SLM 316L Stainless Steel (185 GPa)",
        "short_name": "SLM 316L Steel",
        "youngs_modulus_gpa": 185.0,
        "hdt_c": 450.0,
        "creep_tension_limit_n": 340.0,
        "cnc_machined": True,
        "manufacturing_process": "slm",
        "kit_cost_usd": 220.0,
        "carriage_mass_delta_g": 62.0,
        "color_hex": "#94a3b8",
    },
    "slm_17_4ph_steel": {
        "id": "slm_17_4ph_steel",
        "name": "SLM 17-4PH Stainless Steel H900 (190 GPa)",
        "short_name": "SLM 17-4PH",
        "youngs_modulus_gpa": 190.0,
        "hdt_c": 450.0,
        "creep_tension_limit_n": 380.0,
        "cnc_machined": True,
        "manufacturing_process": "slm",
        "kit_cost_usd": 245.0,
        "carriage_mass_delta_g": 60.0,
        "color_hex": "#7c8798",
    },
    "sheet_metal_steel": {
        "id": "sheet_metal_steel",
        "name": "Laser-Cut Steel Sheet (generic, 3–5mm, 200 GPa)",
        "short_name": "Sheet Metal Steel",
        "youngs_modulus_gpa": 200.0,
        "hdt_c": 400.0,
        "creep_tension_limit_n": 320.0,
        "cnc_machined": True,
        "manufacturing_process": "sheet_metal",
        "kit_cost_usd": 85.0,
        "carriage_mass_delta_g": 55.0,
        "color_hex": "#64748b",
    },
    "aluminum_5052_sheet": {
        "id": "aluminum_5052_sheet",
        "name": "Laser-Cut Aluminum 5052-H32 Sheet (70.3 GPa)",
        "short_name": "Al 5052 Sheet",
        "youngs_modulus_gpa": 70.3,
        "hdt_c": 300.0,
        # 6061-T6's 250 N scaled by yield strength (193 / 276 MPa)
        "creep_tension_limit_n": 175.0,
        "cnc_machined": True,
        "manufacturing_process": "sheet_metal",
        "kit_cost_usd": 85.0,
        # 6061-T6's 42 g scaled by density (2680 / 2700 kg/m3)
        "carriage_mass_delta_g": 42.0,
        "color_hex": "#94a3b8",
    },
    "aluminum_6061_t6": {
        "id": "aluminum_6061_t6",
        "name": "CNC Aluminum 6061-T6 (68.9 GPa)",
        "short_name": "CNC Al 6061",
        "youngs_modulus_gpa": 68.9,
        "hdt_c": 300.0,
        "creep_tension_limit_n": 250.0,
        "cnc_machined": True,
        "manufacturing_process": "cnc",
        "kit_cost_usd": 210.0,
        "carriage_mass_delta_g": 42.0,
        "color_hex": "#c6d0db",
    },
    "aluminum_7075_t6": {
        "id": "aluminum_7075_t6",
        "name": "CNC Aluminum 7075-T6 Billet (71.7 GPa)",
        "short_name": "CNC Al 7075",
        "youngs_modulus_gpa": 71.7,
        "hdt_c": 300.0,
        "creep_tension_limit_n": 280.0,
        "cnc_machined": True,
        "manufacturing_process": "cnc",
        "kit_cost_usd": 285.0,
        "carriage_mass_delta_g": 46.0,
        "color_hex": "#cbd5e1",
    },
}

_VORON_Z_STATIONS: dict[str, str] = {
    "z_drive_left": "voron_24_z_drive_left",
    "z_drive_right": "voron_24_z_drive_right",
    "z_joint": "voron_24_z_joint",
    "trident_z_mount": "voron_trident_z_mount_left",
    "trident_z_mount_left": "voron_trident_z_mount_left",
    "trident_z_mount_right": "voron_trident_z_mount_right",
    "trident_z_mount_rear": "voron_trident_z_mount_rear",
    "trident_bed_arm": "voron_trident_bed_arm_left",
    "trident_bed_arm_left": "voron_trident_bed_arm_left",
    "trident_bed_arm_right": "voron_trident_bed_arm_right",
    "trident_bed_arm_rear": "voron_trident_bed_arm_rear",
}

_VORON_STOCK_STATIONS: dict[str, str] = {
    "rear_left": "voron_stock_rear_left",
    "rear_right": "voron_stock_rear_right",
    "front_left": "voron_stock_front_left",
    "front_right": "voron_stock_front_right",
    "xy_left": "voron_stock_xy_left",
    "xy_right": "voron_stock_xy_right",
    **_VORON_Z_STATIONS,
}

# Printed and sheet-metal Monolith Gantry kits (Monolith3D/Monolith_Gantry). ``stations`` is the
# default configuration (9/10 mm belts, Trident, Full Travel, long-shaft steppers);
# ``resolve_gantry_kit_stations`` swaps in the station each spec's belt width, frame (flying V2 or
# fixed Trident), ``motor_mount_protrusion``, ``motor_shaft_layout`` and Z-joint choice call for.
# carriage_mass_g: dressed XY-joint pair from the CAD (``cad_recipes/bake_monolith_gantry_variants.py``)
# less the bracket-material and MGN9H Y-block deltas the builder adds back.
def _monolith_kit(material: str, drive: str) -> dict[str, Any]:
    printed = material == "printed"
    mat_name = "Printed" if printed else "Sheet-Metal"
    bracket = "abs_printed" if printed else "aluminum_5052_sheet"
    other = "2wd" if drive == "awd" else "awd"
    front = (f"monolith_{material}_awd_front_{{side}}_vt_9mm_long_ft" if drive == "awd"
             else f"monolith_{material}_2wd_front_{{side}}_vt_9mm")
    return {
        "id": f"monolith_{material}_{drive}",
        "monolith_family": [material, drive],
        "name": f"Monolith {mat_name} {drive.upper()} (Short-Path)",
        "short_name": f"Monolith {mat_name} {drive.upper()}",
        "description": (
            f"Monolith Gantry {'printed' if printed else 'laser-cut aluminium sheet-metal'} {drive.upper()} "
            "(Monolith3D/Monolith_Gantry CAD): Monolith Short-Path belt routing, double-shear live shafts, "
            "inner-mounted MGN9H Y carriages, front MGN12H X rail. Every published variant is baked: 6 and "
            "9/10 mm belts, V2 and Trident, Full Travel and No Protrusion, long- and standard-shaft steppers, "
            "and the printed, hybrid and SLM V2 Z joints."
        ),
        "default_bracket_material": bracket,
        "drive_mode": drive,
        "source": "Monolith3D/Monolith_Gantry CAD (CC BY-NC-SA 4.0)",
        "stations": {
            "rear_left": f"monolith_{material}_rear_left_vt_9mm_long_ft",
            "rear_right": f"monolith_{material}_rear_right_vt_9mm_long_ft",
            "front_left": front.format(side="left"),
            "front_right": front.format(side="right"),
            "xy_left": f"monolith_{material}_{drive}_xy_left_9mm",
            "xy_right": f"monolith_{material}_{drive}_xy_right_9mm",
            **_VORON_Z_STATIONS,
            "z_joint": f"monolith_{'printed' if printed else 'hybrid'}_z_joint_9mm_s_ft",
        },
        "kit_settings": {
            "drive_mode": drive,
            "belt_routing": "monolith_short",
            "bracket_material": bracket,
            "double_shear_pulleys": True,
            "x_rail_profile": "mgn12_rail",
            "y_rail_profile": "mgn9_rail",
            "x_rail_mount": "front",
            "y_rail_mount": "inner",
            "rail_block_type": "H",
            "belt_type": "gt2_9mm",
            "belt_pretension_n": 65.0 if drive == "awd" else 48.0,
            "carriage_mass_g": _MONOLITH_KIT_CARRIAGE_MASS_G[(material, drive)],
            "idler_axial_preload": "disc_spring_m5",
            "z_joint_material_flying": "printed" if printed else "hybrid",
            f"sibling_{other}_kit": f"monolith_{material}_{other}",
        },
    }


_MONOLITH_KIT_CARRIAGE_MASS_G: dict[tuple[str, str], float] = {
    # 9 mm joints, dressed pair with MGN9H blocks: printed 198.5 g (ABS at the FAQ print settings),
    # sheet 228.0 g (5052-H32); + 0 / -42 g bracket delta, +56 g back to the 2x MGN12H baseline
    ("printed", "awd"): 254.5,
    ("printed", "2wd"): 254.5,
    ("sheet", "awd"): 242.0,
    ("sheet", "2wd"): 242.0,
}


# CAD-backed CoreXY gantry hardware kit catalog (station -> gantry_brackets asset ID)
# Each concrete kit also defines `kit_settings` — the coordinated physical settings
# (drive mode, belt routing, bracket material, double-shear pulleys, X/Y rail type &
# orientation, belt width & recommended tension, carriage mass, axial bearing preload,
# and flying-gantry Z-joint hardware) that physically ship with the kit so upgrading
# or switching kits in Studio / Python / MCP updates everything consistently.
GANTRY_HARDWARE_KIT_CATALOG: dict[str, dict[str, Any]] = {
    "auto": {
        "id": "auto",
        "name": "Auto (Match Gantry & Material)",
        "short_name": "Auto",
        "description": "Legacy fallback: infers a CAD gantry kit from belt routing, drive mode, and bracket material.",
        "default_bracket_material": "abs_printed",
        "drive_mode": "auto",
        "source": "Auto-resolved from printer architecture, belt routing, drive mode, and bracket material",
        "stations": {},
        "kit_settings": None,
    },
    "voron_stock_printed": {
        "id": "voron_stock_printed",
        "name": "Voron Stock Printed (ABS/ASA · 2WD)",
        "short_name": "Voron Stock",
        "description": "Official Voron 2.4r2 / Trident stock printed ABS/ASA A/B drives, front idlers, XY-joints, 6 mm stock CoreXY belts, MGN12H front X / MGN9H bottom Y rails.",
        "default_bracket_material": "abs_printed",
        "drive_mode": "2wd",
        "source": "VoronDesign/Voron-2 & Voron-Trident official CAD",
        "stations": dict(_VORON_STOCK_STATIONS),
        "kit_settings": {
            "drive_mode": "2wd",
            "belt_routing": "stock_corexy",
            "bracket_material": "abs_printed",
            "double_shear_pulleys": False,
            "x_rail_profile": "mgn12_rail",
            "y_rail_profile": "mgn9_rail",
            "x_rail_mount": "front",
            "y_rail_mount": "bottom",
            "rail_block_type": "H",
            "belt_type": "gt2_6mm",
            "belt_pretension_n": 9.0,
            "carriage_mass_g": 196.0,
            "idler_axial_preload": "none",
            "z_joint_material_flying": "printed",
        },
    },
    "ldo_voron_kit": {
        "id": "ldo_voron_kit",
        "name": "LDO Motors Voron Kit (Printed + Precision Hardware · 2WD)",
        "short_name": "LDO Voron Kit",
        "description": "LDO Motors Voron 2.4 / Trident Rev D kit geometry with stock printed brackets, umbilical routing (no drag chains), 6 mm Gates belts, and matched MGN12H front X / MGN9H bottom Y rails.",
        "default_bracket_material": "abs_printed",
        "drive_mode": "2wd",
        "source": "LDO Motors Voron 2.4 / Trident Rev D Kit (VoronDesign CAD)",
        "stations": dict(_VORON_STOCK_STATIONS),
        "kit_settings": {
            "drive_mode": "2wd",
            "belt_routing": "stock_corexy",
            "bracket_material": "abs_printed",
            "double_shear_pulleys": False,
            "x_rail_profile": "mgn12_rail",
            "y_rail_profile": "mgn9_rail",
            "x_rail_mount": "front",
            "y_rail_mount": "bottom",
            "rail_block_type": "H",
            "belt_type": "gt2_6mm",
            "belt_pretension_n": 9.0,
            "carriage_mass_g": 180.0,
            "idler_axial_preload": "none",
            "z_joint_material_flying": "printed",
        },
    },
    "siboor_cnc_awd": {
        "id": "siboor_cnc_awd",
        "name": "Siboor CNC Aluminum 6061 AWD (9mm)",
        "short_name": "Siboor CNC AWD",
        "description": "Siboor / GKD CNC billet 6061-T6 4-motor AWD gantry with double-shear pulleys, stock CoreXY 9 mm belt routing, MGN12H front X / MGN9H bottom Y rails.",
        "default_bracket_material": "aluminum_6061_t6",
        "drive_mode": "awd",
        "source": "Siboor / GKD Voron CNC AWD Gantry Kit CAD",
        "stations": {
            "rear_left": "siboor_awd_rear_left",
            "rear_right": "siboor_awd_rear_right",
            "front_left": "siboor_awd_front_left",
            "front_right": "siboor_awd_front_right",
            "xy_left": "siboor_awd_xy_left",
            "xy_right": "siboor_awd_xy_right",
            **_VORON_Z_STATIONS,
        },
        "kit_settings": {
            "drive_mode": "awd",
            "belt_routing": "stock_corexy",
            "bracket_material": "aluminum_6061_t6",
            "double_shear_pulleys": True,
            "x_rail_profile": "mgn12_rail",
            "y_rail_profile": "mgn9_rail",
            "x_rail_mount": "front",
            "y_rail_mount": "bottom",
            "rail_block_type": "H",
            "belt_type": "gt2_9mm",
            "belt_pretension_n": 55.0,
            "carriage_mass_g": 210.0,
            "idler_axial_preload": "none",
            "z_joint_material_flying": "printed",
            "sibling_2wd_kit": "siboor_cnc_2wd",
        },
    },
    "siboor_cnc_2wd": {
        "id": "siboor_cnc_2wd",
        "name": "Siboor CNC Aluminum 6061 2WD (6mm)",
        "short_name": "Siboor CNC 2WD",
        "description": "Siboor / GKD CNC billet 6061-T6 2-motor rear drives, CNC front idlers & XY-joints with double-shear pulleys, stock CoreXY 6 mm belts, MGN12H front X / MGN9H bottom Y rails.",
        "default_bracket_material": "aluminum_6061_t6",
        "drive_mode": "2wd",
        "source": "Siboor / GKD Voron CNC 2WD Gantry Kit CAD",
        "stations": {
            "rear_left": "siboor_2wd_rear_left",
            "rear_right": "siboor_2wd_rear_right",
            "front_left": "siboor_2wd_front_left",
            "front_right": "siboor_2wd_front_right",
            "xy_left": "siboor_2wd_xy_left",
            "xy_right": "siboor_2wd_xy_right",
            **_VORON_Z_STATIONS,
        },
        "kit_settings": {
            "drive_mode": "2wd",
            "belt_routing": "stock_corexy",
            "bracket_material": "aluminum_6061_t6",
            "double_shear_pulleys": True,
            "x_rail_profile": "mgn12_rail",
            "y_rail_profile": "mgn9_rail",
            "x_rail_mount": "front",
            "y_rail_mount": "bottom",
            "rail_block_type": "H",
            "belt_type": "gt2_6mm",
            "belt_pretension_n": 32.0,
            "carriage_mass_g": 210.0,
            "idler_axial_preload": "none",
            "z_joint_material_flying": "printed",
            "sibling_awd_kit": "siboor_cnc_awd",
        },
    },
    "monolith_ldo_cnc_awd": {
        "id": "monolith_ldo_cnc_awd",
        "monolith_family": ["ldo", "awd"],
        "name": "Monolith × LDO CNC 6061 AWD (9mm Short-Path)",
        "short_name": "Monolith CNC AWD",
        "description": "CloakedWayne Monolith × LDO billet 6061-T6 4-motor AWD gantry: Monolith Short-Path 9 mm belt routing, double-shear live-shafts w/ M5 disc springs, inner-mounted MGN12H Y rails, front MGN12H X rail, and milled V2.4 Z-joints.",
        "default_bracket_material": "aluminum_6061_t6",
        "drive_mode": "awd",
        "source": "Monolith Gantry × LDO Motors Official CNC CAD",
        "stations": {
            "rear_left": "monolith_awd_rear_left",
            "rear_right": "monolith_awd_rear_right",
            "front_left": "monolith_awd_front_left",
            "front_right": "monolith_awd_front_right",
            "xy_left": "monolith_awd_xy_left",
            "xy_right": "monolith_awd_xy_right",
            **_VORON_Z_STATIONS,
            "z_joint": "monolith_v24_z_joint",
        },
        "kit_settings": {
            "drive_mode": "awd",
            "belt_routing": "monolith_short",
            "bracket_material": "aluminum_6061_t6",
            "double_shear_pulleys": True,
            "x_rail_profile": "mgn12_rail",
            "y_rail_profile": "mgn12_rail",
            "x_rail_mount": "front",
            "y_rail_mount": "inner",
            "rail_block_type": "H",
            "belt_type": "gt2_9mm",
            "belt_pretension_n": 65.0,
            "carriage_mass_g": 214.0,
            "idler_axial_preload": "disc_spring_m5",
            "z_joint_material_flying": "milled",
            "sibling_2wd_kit": "monolith_ldo_cnc_2wd",
        },
    },
    "monolith_ldo_cnc_2wd": {
        "id": "monolith_ldo_cnc_2wd",
        "monolith_family": ["ldo", "2wd"],
        "name": "Monolith × LDO CNC 6061 2WD (9mm Short-Path)",
        "short_name": "Monolith CNC 2WD",
        "description": "CloakedWayne Monolith × LDO billet 6061-T6 2-motor gantry: Monolith Short-Path 9 mm belt routing, double-shear live-shafts w/ M5 disc springs, inner-mounted MGN12H Y rails, front MGN12H X rail, and milled V2.4 Z-joints.",
        "default_bracket_material": "aluminum_6061_t6",
        "drive_mode": "2wd",
        "source": "Monolith Gantry × LDO Motors Official CNC CAD",
        "stations": {
            "rear_left": "monolith_awd_rear_left",
            "rear_right": "monolith_awd_rear_right",
            "front_left": "monolith_2wd_front_left",
            "front_right": "monolith_2wd_front_right",
            "xy_left": "monolith_2wd_xy_left",
            "xy_right": "monolith_2wd_xy_right",
            **_VORON_Z_STATIONS,
            "z_joint": "monolith_v24_z_joint",
        },
        "kit_settings": {
            "drive_mode": "2wd",
            "belt_routing": "monolith_short",
            "bracket_material": "aluminum_6061_t6",
            "double_shear_pulleys": True,
            "x_rail_profile": "mgn12_rail",
            "y_rail_profile": "mgn12_rail",
            "x_rail_mount": "front",
            "y_rail_mount": "inner",
            "rail_block_type": "H",
            "belt_type": "gt2_9mm",
            "belt_pretension_n": 48.0,
            "carriage_mass_g": 214.0,
            "idler_axial_preload": "disc_spring_m5",
            "z_joint_material_flying": "milled",
            "sibling_awd_kit": "monolith_ldo_cnc_awd",
        },
    },
    "vzbot_330_awd": {
        "id": "vzbot_330_awd",
        "name": "VzBot 330 AWD Gantry (Mellow CNC 6061 · 6mm)",
        "short_name": "VzBot 330 AWD",
        "description": "VzBoT Vz330 AWD gantry: rear motor mounts with integrated tensioners, AWD front idler/motor mounts, Y-gantry XY-joints clamping a 20x20 CF tube, top-mounted MGN9H X rail, MGN12H Y rails on the inner faces of the top-ring 2020 Y extrusions, 6 mm GT2 belts with 20T pulleys/idlers on double-shear Ti M5 shoulder bolts.",
        "default_bracket_material": "aluminum_6061_t6",
        "drive_mode": "awd",
        "source": "VzBoT3D/VzBoT-Vz330 official Vz-330_v1.2 full-printer CAD (printed-gantry geometry; Mellow CNC 6061 parts share the envelope)",
        "stations": {
            "rear_left": "vzbot_330_rear_left",
            "rear_right": "vzbot_330_rear_right",
            "front_left": "vzbot_330_awd_front_left",
            "front_right": "vzbot_330_awd_front_right",
            "xy_left": "vzbot_330_xy_left",
            "xy_right": "vzbot_330_xy_right",
        },
        "kit_settings": {
            "drive_mode": "awd",
            "belt_routing": "stock_corexy",
            "bracket_material": "aluminum_6061_t6",
            "double_shear_pulleys": True,
            "x_rail_profile": "mgn9_rail",
            "y_rail_profile": "mgn12_rail",
            "x_rail_mount": "top",
            "y_rail_mount": "inner",
            "rail_block_type": "H",
            "belt_type": "gt2_6mm",
            "belt_pretension_n": 22.0,
            "x_rail_bolt_pitch_mm": 80.0,
            "y_rail_bolt_pitch_mm": 50.0,
            "carriage_mass_g": 194.0,
            "idler_axial_preload": "none",
            "z_joint_material_flying": "printed",
            "sibling_2wd_kit": "vzbot_330_2wd",
        },
    },
    "vzbot_330_2wd": {
        "id": "vzbot_330_2wd",
        "name": "VzBot 330 2WD Gantry (Mellow CNC 6061 · 6mm)",
        "short_name": "VzBot 330 2WD",
        "description": "VzBoT Vz330 2WD gantry: rear motor mounts with integrated tensioners, 2WD front idler mounts, Y-gantry XY-joints clamping a 20x20 CF tube, top-mounted MGN9H X rail, inner-face MGN12H Y rails, 6 mm GT2 belts.",
        "default_bracket_material": "aluminum_6061_t6",
        "drive_mode": "2wd",
        "source": "VzBoT3D/VzBoT-Vz330 official Vz-330_v1.2 full-printer CAD (printed-gantry geometry; Mellow CNC 6061 parts share the envelope)",
        "stations": {
            "rear_left": "vzbot_330_rear_left",
            "rear_right": "vzbot_330_rear_right",
            "front_left": "vzbot_330_2wd_front_left",
            "front_right": "vzbot_330_2wd_front_right",
            "xy_left": "vzbot_330_xy_left",
            "xy_right": "vzbot_330_xy_right",
        },
        "kit_settings": {
            "drive_mode": "2wd",
            "belt_routing": "stock_corexy",
            "bracket_material": "aluminum_6061_t6",
            "double_shear_pulleys": True,
            "x_rail_profile": "mgn9_rail",
            "y_rail_profile": "mgn12_rail",
            "x_rail_mount": "top",
            "y_rail_mount": "inner",
            "rail_block_type": "H",
            "belt_type": "gt2_6mm",
            "belt_pretension_n": 22.0,
            "x_rail_bolt_pitch_mm": 80.0,
            "y_rail_bolt_pitch_mm": 50.0,
            "carriage_mass_g": 194.0,
            "idler_axial_preload": "none",
            "z_joint_material_flying": "printed",
            "sibling_awd_kit": "vzbot_330_awd",
        },
    },
    **{f"monolith_{m}_{d}": _monolith_kit(m, d) for m in ("printed", "sheet") for d in ("awd", "2wd")},
    "procedural": {
        "id": "procedural",
        "name": "Custom / Procedural DIY Hardware",
        "short_name": "Custom DIY",
        "description": "Use lightweight procedural 3D hardware meshes and analytical bracket stiffness scaling without locking to a commercial CAD gantry kit.",
        "default_bracket_material": "abs_printed",
        "drive_mode": "auto",
        "source": "PrintSim parametric geometry",
        "stations": {},
        "kit_settings": None,
    },
}


def monolith_belt_mm(spec: Any) -> int:
    """Monolith Gantry belt class of a spec: 6 (6 mm belts) or 9 (9/10 mm and wider; no wider CAD)."""
    btype = str(getattr(getattr(spec.gantry, "belt", None), "type", "gt2_9mm"))
    width = float((BELT_CATALOG.get(btype) or {}).get("hardware_width_mm") or 9.0)
    return 6 if width < 7.5 else 9


_LDO_LEGACY_STATIONS = {
    # LDO kit assets baked before the variants: the Trident Full-Travel corners (the user's Onshape
    # AWD 300), the shared XY joints, the 2WD Trident front idlers and the milled single Z joint.
    "awd": {"xy": "monolith_awd_xy_{side}", "front": "monolith_awd_front_{side}", "rear": "monolith_awd_rear_{side}"},
    "2wd": {"xy": "monolith_2wd_xy_{side}", "front": "monolith_2wd_front_{side}", "rear": "monolith_awd_rear_{side}"},
}
_Z_JOINT_PREFIX = {
    "printed": {"printed": "printed", "hybrid": "hybrid", "slm": "slm", "milled": "ldo_milled"},
    "sheet": {"printed": "printed", "hybrid": "hybrid", "slm": "slm", "milled": "ldo_milled"},
    "ldo": {"printed": "printed", "hybrid": "ldo_hybrid", "slm": "ldo_slm", "milled": "ldo_milled"},
}


def monolith_kit_variant_stations(spec: Any, kit_id: str) -> dict[str, str]:
    """Station -> asset ids for a Monolith kit's configuration (empty for any other kit).

    The configuration is read from the spec: belt width (6, or 9/10 mm), frame (``v2`` when the
    gantry flies, else ``vt``), ``gantry.motor_mount_protrusion`` (FT/NP), ``gantry.motor_shaft_layout``
    (6 mm belts only; 9/10 mm needs long shafts) and, on a flying gantry, ``gantry.z_joint_material`` and
    ``z_joint_type``. LDO makes 9/10 mm kits only.
    """
    meta = GANTRY_HARDWARE_KIT_CATALOG.get(kit_id) or {}
    fam = meta.get("monolith_family")
    if not fam:
        return {}
    material, drive = str(fam[0]), str(fam[1])
    g = spec.gantry
    belt = 9 if material == "ldo" else monolith_belt_mm(spec)
    frame = "v2" if bool(getattr(spec, "is_flying_gantry", False)) else "vt"
    prot = "np" if getattr(g, "motor_mount_protrusion", "full_travel") == "no_protrusion" else "ft"
    layout = "std" if (belt == 6 and getattr(g, "motor_shaft_layout", "long_shaft") == "standard_shaft") else "long"
    out: dict[str, str] = {}
    for side in ("left", "right"):
        if material == "ldo":
            legacy = _LDO_LEGACY_STATIONS[drive]
            out[f"xy_{side}"] = legacy["xy"].format(side=side)
            if frame == "vt" and prot == "ft":
                out[f"front_{side}"] = legacy["front"].format(side=side)
                out[f"rear_{side}"] = legacy["rear"].format(side=side)
                if drive == "2wd":
                    out[f"front_{side}"] = "monolith_2wd_front_" + side
                continue
            if drive == "2wd" and frame == "vt":
                out[f"front_{side}"] = "monolith_2wd_front_" + side
            elif drive == "2wd":
                out[f"front_{side}"] = f"monolith_ldo_2wd_front_{side}_{frame}_9mm"
            else:
                out[f"front_{side}"] = f"monolith_ldo_awd_front_{side}_{frame}_9mm_long_{prot}"
            out[f"rear_{side}"] = (legacy["rear"].format(side=side) if (frame == "vt" and prot == "ft")
                                   else f"monolith_ldo_rear_{side}_{frame}_9mm_long_{prot}")
            continue
        out[f"xy_{side}"] = f"monolith_{material}_{drive}_xy_{side}_{belt}mm"
        out[f"front_{side}"] = (f"monolith_{material}_awd_front_{side}_{frame}_{belt}mm_{layout}_{prot}"
                                if drive == "awd" else f"monolith_{material}_2wd_front_{side}_{frame}_{belt}mm")
        out[f"rear_{side}"] = f"monolith_{material}_rear_{side}_{frame}_{belt}mm_{layout}_{prot}"
    zmat = _Z_JOINT_PREFIX[material].get(str(getattr(g, "z_joint_material", "printed")), "printed")
    zbelt = 9 if zmat.startswith("ldo_") else belt
    sd = "d" if getattr(g, "z_joint_type", "single") == "double" else "s"
    z_id = f"monolith_{zmat}_z_joint_{zbelt}mm_{sd}_{prot}"
    out["z_joint"] = "monolith_v24_z_joint" if z_id == "monolith_ldo_milled_z_joint_9mm_s_ft" else z_id
    return out


def resolve_gantry_kit_stations(spec: Any, kit_id: str | None = None) -> dict[str, str]:
    """Station -> gantry_brackets asset id the builder uses for a spec's gantry kit.

    The kit's ``stations``, with each Monolith station replaced by the variant the spec's
    configuration calls for when that asset is baked (``monolith_kit_variant_stations``).
    """
    kid = kit_id or spec.resolve_effective_gantry_hardware_kit()
    stations = dict((GANTRY_HARDWARE_KIT_CATALOG.get(kid) or {}).get("stations") or {})
    variants = monolith_kit_variant_stations(spec, kid)
    if variants:
        try:
            from printsim.cad_assets.registry import has_hardware_asset
        except ImportError:  # pragma: no cover - registry is always importable
            return stations
        for key, aid in variants.items():
            if has_hardware_asset("gantry_brackets", aid):
                stations[key] = aid
    # Aftermarket XY-joint option with its own baked CAD superelement & visual GLB overrides xy_left/xy_right.
    xy_joint_id = spec.resolve_effective_gantry_xy_joints()
    xy_stations = (GANTRY_XY_JOINT_CATALOG.get(xy_joint_id) or {}).get("stations") or {}
    if xy_stations:
        try:
            from printsim.cad_assets.registry import has_hardware_asset
        except ImportError:  # pragma: no cover
            return stations
        for key, aid in xy_stations.items():
            if has_hardware_asset("gantry_brackets", aid):
                stations[key] = aid
    return stations


# Aftermarket XY-joint options that replace a gantry kit's own XY-joints (the moving brackets that
# carry the X-beam on the Y carriages). Each option names the kits it fits and the coupled settings
# it ships with. Masses are per PAIR, in grams, and cite the PrintDB record they come from.
#
# `settings.carriage_mass_g` is chosen so the dressed Y-carriage mass the builder computes
# (carriage_mass_g + bracket-material delta + Y-block delta vs 2x MGN12H) equals
# `dressed_pair_mass_g` on the compatible kits (6061 brackets: +42 g; MGN9H Y blocks: -56 g);
# `tests/test_gantry_xy_joints.py` checks that against the built model.
#
# No CAD has been published for the dderg joints, so `stiffness_model` is "kit_cad_stand_in": the
# kit's own XY-station superelement is kept and only mass and the Y carriage size change.
GANTRY_XY_JOINT_CATALOG: dict[str, dict[str, Any]] = {
    "kit": {
        "id": "kit",
        "name": "Kit XY-Joints (As Shipped)",
        "short_name": "Kit Stock",
        "description": "The XY-joints that ship with the selected gantry hardware kit.",
        "compatible_kits": [],
        "settings": None,
        "stiffness_model": "kit_cad",
        "verification": "n/a",
        "printdb_id": None,
        "source": "Selected gantry hardware kit",
        "notes": "No change: Y carriage size and XY-joint mass follow the gantry hardware kit.",
    },
    "dderg_milled_mgn9h_ti": {
        "id": "dderg_milled_mgn9h_ti",
        "name": "dderg Milled XY-Joints (MGN9H · Hollow Ti Live-Shafts)",
        "short_name": "dderg Milled (Ti Shafts)",
        "description": (
            "dderg's lightweight milled aluminium XY-joints for the Monolith gantry on MGN9H Y carriages, "
            "9/10 mm belts, Ti hardware and hollow Ti live-shafts."
        ),
        "compatible_kits": ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
        "joint_mass_g": 42.1,
        "y_carriage_block_mass_g": 25.2,
        "pair_mass_g": 134.6,
        "x_beam_fastener_mass_g": 7.6,
        "dressed_pair_mass_g": 142.2,
        "mass_saving_vs_kit_mgn9h_pair_g": 67.6,
        "settings": {
            "y_rail_profile": "mgn9_rail",
            "rail_block_type": "H",
            "carriage_mass_g": 156.2,
        },
        "stiffness_model": "kit_cad_stand_in",
        "verification": "measured",
        "printdb_id": "assemblies/gantries/dderg-milled-ti-xy-joints-mgn9h-pair",
        "source": (
            "CloakedWayne 0.1 g scale, Monolith Discord #updates 'The XY-Joint Weigh-In' and "
            "'The First Results with Dderg XY-Joints'; dderg, #user-projects thread 'dderg's milled xy joints'"
        ),
        "notes": (
            "Scale-weighed 42.1 g per joint (Ti hardware, hollow Ti live-shaft), 67.3 g with the LDO MGN9H "
            "carriage, 134.6 g per pair; +7.6 g X-beam fasteners (same allowance as the LDO kit class) = "
            "142.2 g dressed. 67.6 g per pair lighter than the LDO CNC joints on MGN9H; CloakedWayne measured "
            "about 11.3 % more recommended ZV acceleration at about 682 g vs 750 g moving mass. Stiffness is "
            "not measured and no CAD is published, so the kit's XY-station stiffness is kept as a stand-in; "
            "the maker states the joints are not designed for torsional loads and need a balanced toolhead. "
            "The MGN12 and 12 mm belt versions have no published weight and are not offered here."
        ),
    },
    "dderg_milled_mgn9h_ldo_shaft": {
        "id": "dderg_milled_mgn9h_ldo_shaft",
        "name": "dderg Milled XY-Joints (MGN9H · LDO Steel Live-Shafts)",
        "short_name": "dderg Milled (LDO Shafts)",
        "description": (
            "dderg's lightweight milled aluminium XY-joints for the Monolith gantry on MGN9H Y carriages, "
            "9/10 mm belts, Ti hardware, reusing the LDO kit's steel live-shafts."
        ),
        "compatible_kits": ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
        "joint_mass_g": 45.4,
        "y_carriage_block_mass_g": 25.2,
        "pair_mass_g": 141.2,
        "x_beam_fastener_mass_g": 7.6,
        "dressed_pair_mass_g": 148.8,
        "mass_saving_vs_kit_mgn9h_pair_g": 61.0,
        "settings": {
            "y_rail_profile": "mgn9_rail",
            "rail_block_type": "H",
            "carriage_mass_g": 162.8,
        },
        "stiffness_model": "kit_cad_stand_in",
        "verification": "calculated",
        "printdb_id": "assemblies/gantries/dderg-milled-xy-joints-mgn9h-ldo-live-shaft-pair",
        "source": (
            "CloakedWayne 0.1 g scale, Monolith Discord #updates 'The XY-Joint Weigh-In'; "
            "dderg, #user-projects thread 'dderg's milled xy joints'"
        ),
        "notes": (
            "Scale-weighed 45.4 g per joint with the LDO live-shaft; 141.2 g per pair is that plus the weighed "
            "25.2 g LDO MGN9H carriage, summed rather than weighed together; +7.6 g X-beam fasteners = 148.8 g "
            "dressed. The maker recommends hollow shafts over the steel LDO ones and asks for 0.2 mm between "
            "pulley and bearing. Same stiffness stand-in and torsional-load caveat as the Ti-shaft build."
        ),
    },
    "slm_ti_organic_mgn9h": {
        "id": "slm_ti_organic_mgn9h",
        "name": "[Highly Experimental] SLM Ti-6Al-4V Organic Generative XY-Joints (MGN9H · LDO Hardware)",
        "short_name": "SLM Ti Organic (48 g · Exp.)",
        "experimental": True,
        "experimental_note": (
            "HIGHLY EXPERIMENTAL — AI/solver-generated SLM concept CAD. Never physically printed, "
            "assembled, or ADXL-tested on a real machine; real-world fitment, SLM distortion, fatigue, "
            "and resonance behavior are unverified."
        ),
        "description": (
            "3D topology-optimized organic SLM Ti-6Al-4V XY-joints (48.2 g/pair body mass) for the "
            "Monolith 9/10 mm gantry on MGN9H Y carriages, reusing 100% of the LDO kit pulleys, "
            "bearings, shafts, and M3x30 smooth-idler standoffs."
        ),
        "compatible_kits": ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
        "joint_mass_g": 54.0,
        "y_carriage_block_mass_g": 25.2,
        "pair_mass_g": 158.4,
        "x_beam_fastener_mass_g": 8.2,
        "dressed_pair_mass_g": 166.6,
        "mass_saving_vs_kit_mgn9h_pair_g": 43.8,
        "settings": {
            "y_rail_profile": "mgn9_rail",
            "rail_block_type": "H",
            "carriage_mass_g": 180.6,
        },
        "stations": {
            "xy_left": "monolith_slm_ti_organic_xy_left",
            "xy_right": "monolith_slm_ti_organic_xy_right",
        },
        "material_id": "slm_ti6al4v",
        "stiffness_model": "baked_cad",
        "verification": "calculated",
        "printdb_id": "assemblies/gantries/slm-ti-organic-xy-joints-mgn9h-pair",
        "source": (
            "3D SIMP + PicoGK OpenVDB polished SLM Ti-6Al-4V CAD (48.17 g nominal / 48.36 g hand-ream "
            "body pair) combined with CloakedWayne 0.1 g scale LDO hardware & MGN9H carriage baseline; "
            "explicit bolted-contact PrintSim FEA at 2500 N CF-safe M5 preload."
        ),
        "notes": (
            "48.17 g/pair SLM Grade 5 Ti-6Al-4V organic generative bodies (eliminates LDO VC9-JSC spacer "
            "block and 8x M3x8 FHCS, saving 43.8 g/pair vs stock LDO CNC on MGN9H). Dressed pair mass "
            "166.6 g (54.0 g joint + 25.2 g MGN9H per side + 8.2 g X-beam fasteners). Uses its own baked "
            "explicit bolted-contact SLM Ti-6Al-4V CAD superelement (kx = 41.0 kN/mm, ky = 7.34 kN/mm, "
            "krz = 3.23 kNm/rad at 2500 N M5 preload) and 3D visual GLB."
        ),
    },
    "apex_f1_al_mono_mgn9h": {
        "id": "apex_f1_al_mono_mgn9h",
        "name": "[Highly Experimental] Apex F1 SLM AlSi10Mg Monolithic XY-Joints (MGN9H · Hollow 7075 Shafts)",
        "short_name": "Apex F1 Al Mono (125 g · Exp.)",
        "experimental": True,
        "experimental_note": (
            "HIGHLY EXPERIMENTAL — AI/solver-generated SLM concept CAD. Never physically printed, "
            "assembled, or ADXL-tested on a real machine; real-world fitment, SLM distortion, fatigue, "
            "and resonance behavior are unverified."
        ),
        "description": (
            "1-piece monolithic F1 rib-and-web SLM AlSi10Mg XY-joints (28.3 g/pair body mass, "
            "zero split seam, X-braced gothic MGN9H spine) with hollow 7075-T6 Al live-shafts, "
            "ceramic-hybrid F695/695 bearings, and Grade 5 Ti fasteners (124.7 g dressed — 17.5 g "
            "lighter than dderg milled Ti)."
        ),
        "compatible_kits": ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
        "joint_mass_g": 32.75,
        "y_carriage_block_mass_g": 25.2,
        "pair_mass_g": 115.9,
        "x_beam_fastener_mass_g": 8.8,
        "dressed_pair_mass_g": 124.7,
        "mass_saving_vs_kit_mgn9h_pair_g": 85.1,
        "settings": {
            "y_rail_profile": "mgn9_rail",
            "rail_block_type": "H",
            "carriage_mass_g": 138.7,
        },
        "stations": {
            "xy_left": "monolith_apex_f1_al_xy_left",
            "xy_right": "monolith_apex_f1_al_xy_right",
        },
        "material_id": "slm_aluminum",
        "stiffness_model": "baked_cad",
        "verification": "calculated",
        "printdb_id": "assemblies/gantries/apex-f1-slm-al-monolithic-xy-joints-mgn9h-pair",
        "source": (
            "0.10 mm PicoGK OpenVDB + C² elliptical-blade F1 rib-and-web SLM AlSi10Mg CAD "
            "(28.32 g nominal / 28.47 g hand-ream body pair) with hollow 7075-T6 Al live-shafts, "
            "ceramic-hybrid F695/695 bearings & Ti hardware; explicit bolted-contact PrintSim FEA."
        ),
        "notes": (
            "1-piece monolithic SLM AlSi10Mg (28.3 g/pair bodies, 124.7 g dressed pair on MGN9H — "
            "17.5 g lighter than dderg Ti and 85.1 g lighter than stock LDO CNC on MGN9H). Zero split "
            "seam with X-braced MGN9H spine; baked explicit bolted-contact slm_aluminum FEA superelements "
            "and brushed-Al PBR 3D visual GLB."
        ),
    },
    "apex_f1_ti_mono_mgn9h": {
        "id": "apex_f1_ti_mono_mgn9h",
        "name": "[Highly Experimental] Apex F1 SLM Ti-6Al-4V Monolithic XY-Joints (MGN9H · Hollow 7075 Shafts)",
        "short_name": "Apex F1 Ti Mono (137 g · Exp.)",
        "experimental": True,
        "experimental_note": (
            "HIGHLY EXPERIMENTAL — AI/solver-generated SLM concept CAD. Never physically printed, "
            "assembled, or ADXL-tested on a real machine; real-world fitment, SLM distortion, fatigue, "
            "and resonance behavior are unverified."
        ),
        "description": (
            "1-piece monolithic F1 rib-and-web SLM Ti-6Al-4V XY-joints (40.5 g/pair body mass, "
            "zero split seam, open sculptural teardrop windows, X-braced gothic MGN9H spine) with "
            "hollow 7075-T6 Al live-shafts, ceramic-hybrid F695/695 bearings, and Ti fasteners "
            "(136.9 g dressed — 5.3 g lighter than dderg milled 6082 Al in pure Titanium)."
        ),
        "compatible_kits": ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
        "joint_mass_g": 38.85,
        "y_carriage_block_mass_g": 25.2,
        "pair_mass_g": 128.1,
        "x_beam_fastener_mass_g": 8.8,
        "dressed_pair_mass_g": 136.9,
        "mass_saving_vs_kit_mgn9h_pair_g": 72.9,
        "settings": {
            "y_rail_profile": "mgn9_rail",
            "rail_block_type": "H",
            "carriage_mass_g": 150.9,
        },
        "stations": {
            "xy_left": "monolith_apex_f1_ti_xy_left",
            "xy_right": "monolith_apex_f1_ti_xy_right",
        },
        "material_id": "slm_ti6al4v",
        "stiffness_model": "baked_cad",
        "verification": "calculated",
        "printdb_id": "assemblies/gantries/apex-f1-slm-ti-monolithic-xy-joints-mgn9h-pair",
        "source": (
            "0.10 mm PicoGK OpenVDB + C² elliptical-blade F1 rib-and-web SLM Ti-6Al-4V CAD "
            "(40.54 g nominal / 40.78 g hand-ream body pair) with hollow 7075-T6 Al live-shafts, "
            "ceramic-hybrid F695/695 bearings & Ti hardware; explicit bolted-contact PrintSim FEA."
        ),
        "notes": (
            "1-piece monolithic SLM Grade 5 Ti-6Al-4V (40.5 g/pair bodies, 136.9 g dressed pair on "
            "MGN9H — 5.3 g lighter than dderg milled 6082 Al in pure Titanium, 45x static yield FoS). "
            "Baked explicit bolted-contact slm_ti6al4v FEA superelements and brushed-Ti 3D visual GLB."
        ),
    },
    "apex_f1_al_split_mgn9h": {
        "id": "apex_f1_al_split_mgn9h",
        "name": "[Highly Experimental] Apex F1 V2 SLM AlSi10Mg Split 2-Piece XY-Joints (MGN9H · Steel Brgs · Hollow Ti)",
        "short_name": "Apex F1 Al Split V2 (130 g · Exp.)",
        "experimental": True,
        "experimental_note": (
            "HIGHLY EXPERIMENTAL — AI/solver-generated SLM concept CAD. Never physically printed, "
            "assembled, or ADXL-tested on a real machine; real-world fitment, SLM distortion, fatigue, "
            "and resonance behavior are unverified."
        ),
        "description": (
            "Audit-verified V2 2-piece clamshell split SLM AlSi10Mg/6061 XY-joints (27.4 g/pair bodies, "
            "0.000 mm³ volumetric clash vs real LDO STEP + Carbonara v5/v7, 0 degenerate STL tris, "
            "7 mm split gap w/ 360° countersink rims, asymmetric 3-bolt Carbonara M5x12 clamp, "
            "2.53x-3.48x real-CoreXY 100k accel FoS) with stock LDO steel bearings "
            "(8x F695 + 2x 695 W5), hollow Gr5 Ti shafts & Ti bolts (130.0 g dressed — 12.2 g lighter "
            "than dderg milled Ti)."
        ),
        "compatible_kits": ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
        "joint_mass_g": 36.1,
        "y_carriage_block_mass_g": 25.2,
        "pair_mass_g": 122.6,
        "x_beam_fastener_mass_g": 7.4,
        "dressed_pair_mass_g": 130.0,
        "mass_saving_vs_kit_mgn9h_pair_g": 79.6,
        "settings": {
            "y_rail_profile": "mgn9_rail",
            "rail_block_type": "H",
            "carriage_mass_g": 144.0,
        },
        "stations": {
            "xy_left": "monolith_apex_f1_al_split_xy_left",
            "xy_right": "monolith_apex_f1_al_split_xy_right",
        },
        "material_id": "slm_aluminum",
        "stiffness_model": "baked_cad",
        "verification": "calculated",
        "printdb_id": "assemblies/gantries/apex-f1-slm-al-split-xy-joints-mgn9h-pair",
        "source": (
            "0.10 mm PicoGK OpenVDB + C² elliptical-blade F1 V2 2-piece split SLM AlSi10Mg/6061 CAD "
            "(27.38 g nominal / 27.50 g hand-ream / 27.80 g CNC-blank, 0 degenerate STL tris, 0.000 mm³ "
            "clash vs real LDO STEP) w/ stock steel bearings, hollow Gr5 Ti shafts & 3-bolt Carbonara FEA."
        ),
        "notes": (
            "Audit-verified V2 2-piece split SLM AlSi10Mg/6061 (27.38 g/pair bodies, 130.0 g dressed / "
            "130.9 g all-in w/ collared hollow Ti + 3DKATTEN + 7 mm spacer — zero ceramic bearings, "
            "zero 7075 fretting; 140.6 g / 142.7 g w/ spacers on 100% stock LDO steel shafts; "
            "krx = 8,567 N·m/rad, 2.53x-3.48x real-CoreXY 100k FoS). Baked 3-bolt FEA & smooth 34k GLB."
        ),
    },
    "apex_f1_ti_split_mgn9h": {
        "id": "apex_f1_ti_split_mgn9h",
        "name": "[Highly Experimental] Apex F1 V2 SLM Ti-6Al-4V Split 2-Piece XY-Joints (MGN9H · Steel Brgs · Hollow Ti)",
        "short_name": "Apex F1 Ti Split V2 (145 g · Exp.)",
        "experimental": True,
        "experimental_note": (
            "HIGHLY EXPERIMENTAL — AI/solver-generated SLM concept CAD. Never physically printed, "
            "assembled, or ADXL-tested on a real machine; real-world fitment, SLM distortion, fatigue, "
            "and resonance behavior are unverified."
        ),
        "description": (
            "Audit-verified V2 heavy-duty 2-piece clamshell split SLM Ti-6Al-4V XY-joints "
            "(42.73 g/pair bodies, >= 1.50 mm TC4 walls, 0 degenerate STL tris, 0.000 mm³ volumetric clash "
            "vs real LDO STEP + Carbonara v5/v7, krx = 11,431 N·m/rad, 9x+ rotation-compatible FoS) "
            "with stock LDO steel bearings (8x F695 + 2x 695 W5), hollow Gr5 Ti shafts & Ti bolts "
            "(145.3 g dressed)."
        ),
        "compatible_kits": ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
        "joint_mass_g": 43.75,
        "y_carriage_block_mass_g": 25.2,
        "pair_mass_g": 137.9,
        "x_beam_fastener_mass_g": 7.4,
        "dressed_pair_mass_g": 145.3,
        "mass_saving_vs_kit_mgn9h_pair_g": 64.3,
        "settings": {
            "y_rail_profile": "mgn9_rail",
            "rail_block_type": "H",
            "carriage_mass_g": 159.3,
        },
        "stations": {
            "xy_left": "monolith_apex_f1_ti_split_xy_left",
            "xy_right": "monolith_apex_f1_ti_split_xy_right",
        },
        "material_id": "slm_ti6al4v",
        "stiffness_model": "baked_cad",
        "verification": "calculated",
        "printdb_id": "assemblies/gantries/apex-f1-slm-ti-split-xy-joints-mgn9h-pair",
        "source": (
            "0.10 mm PicoGK OpenVDB + C² elliptical-blade F1 V2 2-piece split SLM Ti-6Al-4V CAD "
            "(42.73 g nominal / 42.92 g hand-ream / 43.41 g CNC-blank, 0 degenerate STL tris, 0.000 mm³ "
            "clash vs real LDO STEP) w/ stock steel bearings, hollow Gr5 Ti shafts & 3-bolt Carbonara FEA."
        ),
        "notes": (
            "Audit-verified V2 heavy-duty 2-piece split SLM Ti-6Al-4V (42.73 g/pair bodies, 145.3 g "
            "dressed / 147.4 g w/ spacers on stock steel bearings + hollow Gr5 Ti shafts; krx = 11,431 "
            "N·m/rad beats dderg torsional stiffness, 9x+ rotation-compatible FoS). Baked 3-bolt FEA & smooth 34k GLB."
        ),
    },
    "apex_f1_unibody_simp_al_mgn9h": {
        "id": "apex_f1_unibody_simp_al_mgn9h",
        "name": "[Highly Experimental] Apex F1 Pure SIMP Monolithic Unibody X-Beam + XY-Joints (SLM AlSi10Mg · 161 g)",
        "short_name": "Apex F1 SIMP Unibody (161 g · Exp.)",
        "experimental": True,
        "experimental_note": (
            "HIGHLY EXPERIMENTAL — AI/solver-generated 400 mm monolithic SLM unibody concept CAD. "
            "Never physically printed, assembled, or ADXL-tested; real-world SLM warp, powder removal, "
            "fitment, fatigue, and resonance behavior are unverified."
        ),
        "description": (
            "1-piece monolithic SLM AlSi10Mg X-beam + XY-joints (161.2 g full 400 mm span) "
            "generated directly from 8-load-case moving-toolhead 3D SIMP topology optimization "
            "with FEA strain-energy dead-end pruning + 26-connected SDF morphological closing (zero "
            "hanging nubs/horns/broken spars, 0.16 mm PicoGK OpenVDB fairing, 0.000000 mm³ volumetric clash "
            "across 45 real LDO/belt/rail/MBT/rear-mount solids, 0 zero-area tris, 36/36 rims). "
            "Uses zero-travel-loss parabolic rear bay (|X| < 114 mm -> Y <= +33.6 mm) and eliminates "
            "Carbonara tube, PET-CF inserts, M5 clamp bolts & split seam."
        ),
        "compatible_kits": ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
        "joint_mass_g": 38.8,
        "y_carriage_block_mass_g": 25.2,
        "pair_mass_g": 128.0,
        "x_beam_fastener_mass_g": 0.0,
        "dressed_pair_mass_g": 128.0,
        "mass_saving_vs_kit_mgn9h_pair_g": 81.6,
        "settings": {
            "y_rail_profile": "mgn9_rail",
            "rail_block_type": "H",
            "carriage_mass_g": 142.0,
            "x_beam_profile": "unibody_pure_simp_al",
            "x_beam_material": "slm_aluminum",
        },
        "stations": {
            "xy_left": "monolith_apex_f1_unibody_simp_al_left",
            "xy_right": "monolith_apex_f1_unibody_simp_al_right",
        },
        "material_id": "slm_aluminum",
        "stiffness_model": "baked_cad",
        "verification": "calculated",
        "printdb_id": "assemblies/gantries/apex-f1-unibody-pure-simp-al-300",
        "source": (
            "Pure solver-only 8-load-case moving-toolhead 3D SIMP + 0.16 mm PicoGK OpenVDB + exact "
            "manifold3d datums (121.03 g AlSi10Mg, 127k-DOF 3D Hex8 FEA: k_Y=816.4 N/mm, FoS=11.16x)."
        ),
        "notes": (
            "1-piece monolithic Pure SIMP SLM AlSi10Mg X-beam + XY-joints (121.03 g full 400 mm part: "
            "88.21 g central beam + 32.82 g integrated XY-ends; 128.0 g dressed XY-end hardware, "
            "zero M5 clamp bolts or Carbonara inserts). Auto-selects unibody_pure_simp_al and renders as one seamless 400 mm 3D GLB."
        ),
    },
    "apex_f1_unibody_gen_al_mgn9h": {
        "id": "apex_f1_unibody_gen_al_mgn9h",
        "name": "[Highly Experimental] Apex F1 Generative Monocoque Unibody X-Beam + XY-Joints (SLM AlSi10Mg · 131 g)",
        "short_name": "Apex F1 Gen Monocoque (131 g · Exp.)",
        "experimental": True,
        "experimental_note": (
            "HIGHLY EXPERIMENTAL — AI/solver-generated 400 mm thin-wall (0.84 mm skin) monolithic SLM "
            "monocoque concept CAD. Never physically printed, assembled, or ADXL-tested; real-world SLM "
            "warp, powder removal, fitment, fatigue, and resonance behavior are unverified."
        ),
        "description": (
            "1-piece monolithic SLM AlSi10Mg closed-cell hollow parabolic aero-monocoque X-beam + "
            "XY-joints (130.5 g full 400 mm span, compact 25.3 mm tall x 33.5 mm deep, 0.84 mm skin "
            "+ internal circular shear bulkheads + rear powder-drain ports) discovered by closed-loop "
            "multi-objective Generative Design across 1,062 candidates x 5 architectures x 3 alloys. "
            "Delivers 3.61x quarter-span Y, 3.05x Z, and 2.61x torsional stiffness (1,059 Hz mode) "
            "over Pure SIMP with 0.000000 mm³ clash, 36/36 rims, and 6.20x 100k accel FoS."
        ),
        "compatible_kits": ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
        "joint_mass_g": 43.4,
        "y_carriage_block_mass_g": 25.2,
        "pair_mass_g": 137.3,
        "x_beam_fastener_mass_g": 0.0,
        "dressed_pair_mass_g": 137.3,
        "mass_saving_vs_kit_mgn9h_pair_g": 72.3,
        "settings": {
            "y_rail_profile": "mgn9_rail",
            "rail_block_type": "H",
            "carriage_mass_g": 151.3,
            "x_beam_profile": "unibody_gen_monocoque_al",
            "x_beam_material": "slm_aluminum",
        },
        "stations": {
            "xy_left": "monolith_apex_f1_unibody_gen_al_left",
            "xy_right": "monolith_apex_f1_unibody_gen_al_right",
        },
        "material_id": "slm_aluminum",
        "stiffness_model": "baked_cad",
        "verification": "calculated",
        "printdb_id": "assemblies/gantries/apex-f1-unibody-gen-monocoque-al-300",
        "source": (
            "Closed-loop multi-objective Generative Design Pareto winner + 0.16 mm PicoGK --monocoque "
            "+ exact manifold3d datums (130.52 g AlSi10Mg, 265k-DOF 3D Hex8 FEA: k_Y=633.5/774.8 N/mm, "
            "k_Z=541.4 N/mm, k_Rx=603.4 N·m/rad, FoS=6.20x)."
        ),
        "notes": (
            "1-piece monolithic Closed-Cell Generative Monocoque SLM AlSi10Mg X-beam + XY-joints "
            "(130.52 g full 400 mm part: 88.47 g central beam + 42.05 g integrated XY-ends; 137.3 g "
            "dressed XY-end hardware, 3.61x quarter-span Y & 2.61x torsion vs Pure SIMP). "
            "Auto-selects unibody_gen_monocoque_al and renders seamlessly in 3D."
        ),
    },
}


# Y-gantry / XY-joint / carriage / idler / umbilical moving hardware weight classes
GANTRY_WEIGHT_CLASSES: dict[str, dict] = {
    "ultralight_printed": {
        "id": "ultralight_printed",
        "name": "Ultralight Printed (Minimalist / Umbilical)",
        "short_name": "Ultralight Printed",
        "carriage_mass_g": 141.0,
        "suggested_bracket_material": "abs_printed",
        "notes": "Minimalist printed XY-joints with umbilical wiring (no drag chain): 141 g dressed on MGN12H / 85 g on MGN9H.",
    },
    "standard_printed": {
        "id": "standard_printed",
        "name": "Standard Printed (Stock Voron ABS/ASA)",
        "short_name": "Standard Printed",
        "carriage_mass_g": 196.0,
        "suggested_bracket_material": "abs_printed",
        "notes": "Stock Voron Trident/2.4 printed ABS/ASA XY-joints, MGN blocks, idlers, and cable chain hardware (196 g dressed on MGN12H / 140 g on MGN9H).",
    },
    "stiffness_opt_printed": {
        "id": "stiffness_opt_printed",
        "name": "Stiffness-Optimized Printed (CF/GF + Double-Shear)",
        "short_name": "Stiff Printed (CF)",
        "carriage_mass_g": 185.0,
        "suggested_bracket_material": "pet_cf_printed",
        "notes": "Thicker ribbed PET-CF/PA-CF XY-joints with M5 double-shear shafts and steel idler stacks.",
    },
    "cnc_aluminum_light": {
        "id": "cnc_aluminum_light",
        "name": "CNC Aluminum Lightweight (Pocketed 6061)",
        "short_name": "CNC Al (Light)",
        "carriage_mass_g": 210.0,
        "suggested_bracket_material": "aluminum_6061_t6",
        "notes": "Pocketed billet CNC 6061 XY-joints (ChaoticLab/Vitalii/Funssor lightweight style) with zero creep.",
    },
    "monolith_cnc_awd": {
        "id": "monolith_cnc_awd",
        "name": "LDO Monolith CNC 6061 AWD (Scale-Weighed)",
        "short_name": "Monolith CNC AWD",
        "carriage_mass_g": 214.0,
        "suggested_bracket_material": "aluminum_6061_t6",
        "notes": "Scale-weighed LDO Monolith CNC 6061 AWD (CloakedWayne #updates): 2x 75.9 g assembled CNC XY-joints (151.8 g) + 2x 48.3 g LDO MGN12H blocks (96.6 g) + ~7.6 g X-beam fasteners = 256 g dressed (214 g base + 42 g Al delta; MGN9H builds save ~46 g -> ~210 g dressed).",
    },
    "monolith_slm_mgn12h": {
        "id": "monolith_slm_mgn12h",
        "name": "Monolith SLM Aluminum XY-Joints (Scale-Weighed)",
        "short_name": "Monolith SLM Al",
        "carriage_mass_g": 182.4,
        "suggested_bracket_material": "slm_aluminum",
        "notes": "1-piece SLM AlSi10Mg XY-joints (47.9 g bare each; 96.2 g w/ MGN12H carriage -> 192.4 g dressed pair, saving 56 g/pair vs LDO CNC MGN12H).",
    },
    "dderg_ti_mgn9h": {
        "id": "dderg_ti_mgn9h",
        "name": "dderg Ultralight Milled + Hollow Ti Live-Shafts (MGN9H)",
        "short_name": "dderg Ti MGN9H",
        "carriage_mass_g": 156.2,
        "suggested_bracket_material": "aluminum_6061_t6",
        "notes": "dderg lightweight milled XY-joints with hollow Ti live shafts & Ti hardware (42.1 g bare / 67.3 g w/ MGN9H -> 134.6 g pair, -67.6 g vs LDO MGN9H). 156.2 g base = 142.2 g dressed (134.6 g + 7.6 g X-beam fasteners) with 6061 brackets on MGN9H Y carriages; pick 'dderg Milled' under XY-Joints on a Monolith kit to set rails and mass together.",
    },
    "monolith_sheet_metal": {
        "id": "monolith_sheet_metal",
        "name": "Monolith Sheet Metal (3–3.2mm XY-Joints)",
        "short_name": "Monolith Sheet Metal",
        "carriage_mass_g": 235.0,
        "suggested_bracket_material": "aluminum_5052_sheet",
        "notes": "Monolith laser-cut aluminium sheet-metal gantry (3–3.2 mm XY-joint plates, 4.7–5 mm motor mounts & tensioners); the Monolith Sheet-Metal kits carry the CAD stations.",
    },
    "cnc_aluminum_hd": {
        "id": "cnc_aluminum_hd",
        "name": "CNC Aluminum Heavy-Duty (Monolith / AWD Billet)",
        "short_name": "CNC Al (Heavy-Duty)",
        "carriage_mass_g": 280.0,
        "suggested_bracket_material": "aluminum_6061_t6",
        "notes": "Thick solid billet CNC 6061/7075 double-shear XY-joints for 9mm/12mm AWD belt tension and MGN12H/15H blocks.",
    },
}


# Linear rail & carriage manufacturing/grinding precision grade catalog
# Backed by HIWIN GW-11-7-EN-2401-K, THK SRS/HSR, and NSK E728 radial clearance, conformity, & ISO 3290 ball tables.
# `stiffness_mult` is the nominal Z1 MGN12H reference ratio; actual Hertzian stiffness in `components.py`
# computes preload- and rail-size-dependent active-ball load sharing from `conformity_f`, `ball_raceway_tol_um`,
# and `clearance_bias_um`.
RAIL_QUALITY_CATALOG: dict[str, dict] = {
    "budget_generic": {
        "id": "budget_generic",
        "name": "Budget / Generic Clone (Loose Raceway)",
        "short_name": "Budget Clone",
        "stiffness_mult": 0.58,
        "drag_mult": 1.45,
        "cost_mult": 0.45,
        "conformity_f": 0.550,
        "ball_raceway_tol_um": 1.60,
        "clearance_bias_um": 0.25,
        "iso_ball_grade": "G28-G40",
        "notes": "Unsorted ISO G28-G40 balls (V_Dws=1.60 um scatter, +0.25 um contact bias, loose f=0.550 groove); severe active-ball drop at light ZF/Z0 preload.",
    },
    "midgrade_matched": {
        "id": "midgrade_matched",
        "name": "Matched 3D-Printer Grade (LDO / HoneyBadger / Fysetc)",
        "short_name": "LDO / Matched",
        "stiffness_mult": 0.88,
        "drag_mult": 1.05,
        "cost_mult": 0.85,
        "conformity_f": 0.532,
        "ball_raceway_tol_um": 0.55,
        "clearance_bias_um": 0.08,
        "iso_ball_grade": "G16",
        "notes": "Hand-sorted ISO G16 balls (V_Dws=0.55 um scatter, f=0.532 groove) matched for consistent Z0/Z1 CoreXY preload.",
    },
    "hiwin_genuine": {
        "id": "hiwin_genuine",
        "name": "Genuine HIWIN / PMI (Grade C/H)",
        "short_name": "HIWIN Genuine",
        "stiffness_mult": 1.00,
        "drag_mult": 1.00,
        "cost_mult": 1.00,
        "conformity_f": 0.525,
        "ball_raceway_tol_um": 0.25,
        "clearance_bias_um": 0.0,
        "iso_ball_grade": "G10",
        "notes": "Catalog HIWIN Grade C/H Gothic-arch ground raceways (f=0.525, ISO G10 balls V_Dws=0.25 um) matching Table 3.75/3.77 preload specs.",
    },
    "precision_thk_nsk": {
        "id": "precision_thk_nsk",
        "name": "Precision Ground (THK / NSK / IKO Grade P)",
        "short_name": "THK / NSK P",
        "stiffness_mult": 1.22,
        "drag_mult": 0.82,
        "cost_mult": 2.10,
        "conformity_f": 0.516,
        "ball_raceway_tol_um": 0.13,
        "clearance_bias_um": -0.12,
        "iso_ball_grade": "G5",
        "notes": "High-conformity Grade P / P4-P5 ground raceways (f=0.516, ISO G5 balls V_Dws=0.13 um, THK C1 negative-clearance tightening) for near-100% ball sharing.",
    },
}


# Modeled & simulated structural frame bracing catalog (3D CAD superelements + bolted flat-bar FEA)
FRAME_BRACING_CATALOG: dict[str, dict[str, Any]] = {
    "none": {
        "id": "none",
        "label": "None (Open Frame)",
        "short_label": "None",
        "kind": "none",
        "cad_asset_family": None,
        "physics_model": "Unbraced baseline extrusions",
        "description": "Open unbraced extrusion frame relying solely on primary corner joints.",
        "cost_usd": 0.0,
    },
    "cast_corner_brackets": {
        "id": "cast_corner_brackets",
        "label": "Cast Al Corner Brackets (HBLFSN5/6/8 — 3D CAD)",
        "short_label": "Cast Brackets (CAD)",
        "kind": "cad_superelement",
        "cad_asset_family": "cast_corner_bracket",
        "physics_model": "3D Tet4 Craig-Bampton CAD superelements + Huth T-nut compliance",
        "description": "Die-cast aluminum gusseted 90° L-brackets (Misumi HBLFSN5 2020 / HBLFSN6 3030 / HBLFSN8 4040) modeled as 3D solid-FEM superelements bolted inside every frame corner.",
        "cost_usd": 34.0,
    },
    "cnc_corner_gussets": {
        "id": "cnc_corner_gussets",
        "label": "CNC Al 5-Hole Corner Gusset Plates (5–6mm — 3D CAD)",
        "short_label": "CNC Gussets (CAD)",
        "kind": "cad_superelement",
        "cad_asset_family": "cnc_corner_gusset",
        "physics_model": "3D Tet4 Craig-Bampton CAD superelements + Huth 2-bolt flange compliance",
        "description": "5–6 mm CNC 6061-T6 aluminum 5-hole L-gusset plates (RatRig / Monolith / DoomCube style, 60–120 mm) modeled as 3D solid-FEM superelements bolted flush onto exterior frame corners.",
        "cost_usd": 62.0,
    },
    "rear_flat_bar_x": {
        "id": "rear_flat_bar_x",
        "label": "Bolted Rear Flat-Bar X-Brace (25×5mm Al 6061)",
        "short_label": "Rear Flat-Bar X",
        "kind": "flat_bar_fea",
        "cad_asset_family": None,
        "physics_model": "12-DOF Timoshenko 25×5mm Al beams + exterior CBUSH bolt springs",
        "description": "Two 25×5 mm 6061-T6 aluminum flat bars bolted diagonally across the rear face with exterior frame offset and M5 T-nut fastener compliance (open top & front door).",
        "cost_usd": 18.0,
    },
    "side_flat_bar_x": {
        "id": "side_flat_bar_x",
        "label": "Bolted Side Flat-Bar X-Braces (25×5mm Al 6061)",
        "short_label": "Side Flat-Bar X",
        "kind": "flat_bar_fea",
        "cad_asset_family": None,
        "physics_model": "12-DOF Timoshenko 25×5mm Al beams + exterior CBUSH bolt springs",
        "description": "Four 25×5 mm 6061-T6 aluminum flat bars bolted diagonally across the left and right faces with realistic frame offset and M5 T-nut compliance (open top & front door).",
        "cost_usd": 32.0,
    },
    "rear_and_side_flat_bars": {
        "id": "rear_and_side_flat_bars",
        "label": "Bolted Rear + Side Flat-Bar X-Braces (25×5mm Al)",
        "short_label": "Rear + Side Bars",
        "kind": "flat_bar_fea",
        "cad_asset_family": None,
        "physics_model": "12-DOF Timoshenko 25×5mm Al beams + exterior CBUSH bolt springs",
        "description": "Six 25×5 mm 6061-T6 aluminum flat bars triangulating rear, left, and right bays with exterior bolt springs while keeping both top and front door completely open.",
        "cost_usd": 48.0,
    },
    "gussets_and_flat_bars": {
        "id": "gussets_and_flat_bars",
        "label": "CNC Corner Gussets + Rear/Side Flat-Bar X-Braces",
        "short_label": "Gussets + X-Bars",
        "kind": "hybrid_cad_flat_bar",
        "cad_asset_family": "cnc_corner_gusset",
        "physics_model": "3D CAD corner gusset superelements + 25×5mm bolted flat-bar X-braces",
        "description": "Full open-top structural bracing package combining 3D CAD CNC aluminum 5-hole corner gusset plates at all corners with bolted 25×5 mm aluminum rear & side X-braces.",
        "cost_usd": 108.0,
    },
    "corner_anchors_and_x_bars": {
        "id": "corner_anchors_and_x_bars",
        "label": "Corner Anchor Plates + 1-Bolt X-Bars (Tiny Box + Local Bar)",
        "short_label": "Corner Anchors + X-Bars",
        "kind": "flatpack_shell_truss",
        "cad_asset_family": None,
        "material_id": "aluminum_5052_sheet",
        "thickness_mm": 4.0,
        "pack_box_mm": [120, 120, 55],
        "shipping_tier": "Tiny 120×120×55 mm box (~0.7 kg shipped) + local 25×4 mm Al flat bar",
        "physics_model": "12× full-width 110×110×4mm Al corner anchor plates bolted inline to frame T-slots + 6× flat 25×4mm Al X-bars (front & back face of anchor plate on 1 M6 pivot pin)",
        "description": "Ultra-cheap global shipping kit: ship only 12 identical full-width corner anchor L-plates (4 inline T-slot bolts each, clearing blind joints) in a tiny 120 mm box. Users cut 6 straight pieces of local hardware-store 25×4 mm Al flat bar with 1 hole per end and sandwich them on the front & back faces of each anchor plate's interior M6 pivot hole — zero corner spacers and 4 mm clearance at the center cross.",
        "cost_usd": 55.0,
    },
    "big_corner_gussets_150": {
        "id": "big_corner_gussets_150",
        "label": "16× Big 150mm Corner L-Gussets (4mm Al, Zero Diagonals)",
        "short_label": "16× 150mm L-Gussets",
        "kind": "flatpack_shell_truss",
        "cad_asset_family": None,
        "material_id": "aluminum_5052_sheet",
        "thickness_mm": 4.0,
        "pack_box_mm": [175, 175, 70],
        "shipping_tier": "Compact 175×175×70 mm cube (~2.0 kg, 1 single part SKU)",
        "physics_model": "16× identical full-width 150mm 4mm Al 5052 chamfered L-gussets (3 inline T-slot bolts per leg across Left, Right, Rear, and Top corners)",
        "description": "Fastest 10-minute bolt-on kit with zero diagonal cutting or crossings: 16 identical 150 mm L-plates bolted directly into real perpendicular extrusion T-slots (inset ≥30 mm from blind joints). Front door stays 100% untouched.",
        "cost_usd": 68.0,
    },
}

# Non-blocking open-center CoreXY top bracing & open-door front bracing catalogs
TOP_BRACE_CATALOG: dict[str, dict[str, Any]] = {
    "none": {
        "id": "none",
        "label": "None (Open Top)",
        "short_label": "None",
        "kind": "none",
        "thickness_mm": 0.0,
        "description": "Unbraced open top frame perimeter (baseline).",
        "cost_usd": 0.0,
    },
    "cnc_halo_ring": {
        "id": "cnc_halo_ring",
        "label": "CNC 5mm Al 5052 Halo Ring Plate",
        "short_label": "CNC Halo",
        "kind": "cnc_plate",
        "thickness_mm": 5.0,
        "description": "5.0 mm CNC-routed 5052-H32 aluminum open-center perimeter halo ring bolted to top frame rails with R20 inner fillets (full build-volume overhead access).",
        "cost_usd": 65.0,
    },
    "bent_al_top_rim": {
        "id": "bent_al_top_rim",
        "label": "Bent 2.5mm Al 5052 Flanged Top Rim (Lid Collar)",
        "short_label": "Bent Al Top Rim",
        "kind": "bent_al",
        "thickness_mm": 2.5,
        "description": "Lightweight 2.5 mm press-brake bent Al 5052-H32 open-center top perimeter rim (35 mm top flange + 25 mm 90° downward outer lip wrapping all 4 top extrusions): ~half the mass of a 5 mm CNC halo, closes T-slot torsion, and doubles as a drop-in lid/top-hat collar.",
        "cost_usd": 38.0,
    },
    "rear_v_and_front_corners": {
        "id": "rear_v_and_front_corners",
        "label": "Rear V + Front 45° Corner Bars (25x5mm Al)",
        "short_label": "Rear-V + Corners",
        "kind": "flat_bar",
        "thickness_mm": 5.0,
        "description": "25x5 mm 6061-T6 aluminum flat-bar kit forming a rear V-truss into the side rails plus two front 45° corner braces while keeping the top center open.",
        "cost_usd": 28.0,
    },
    "corner_45_bars": {
        "id": "corner_45_bars",
        "label": "4x Top 45° Corner Bars (25x5mm Al)",
        "short_label": "4x Corner Bars",
        "kind": "flat_bar",
        "thickness_mm": 5.0,
        "description": "Four 25x5 mm 6061-T6 aluminum 45° corner brace bars bolted across all four top frame corners with full open-top access.",
        "cost_usd": 24.0,
    },
}

FRONT_BRACE_CATALOG: dict[str, dict[str, Any]] = {
    "none": {
        "id": "none",
        "label": "None (Open Front Door)",
        "short_label": "None",
        "kind": "none",
        "thickness_mm": 0.0,
        "description": "Unbraced open front door portal (baseline).",
        "cost_usd": 0.0,
    },
    "cnc_portal_frame": {
        "id": "cnc_portal_frame",
        "label": "CNC 5mm Al 5052 Open-Door Portal Frame",
        "short_label": "CNC Portal",
        "kind": "cnc_plate",
        "thickness_mm": 5.0,
        "description": "5.0 mm CNC-routed 5052-H32 aluminum perimeter portal frame bolted around the front uprights and horizontal rails with R20 inner fillets and full open door.",
        "cost_usd": 78.0,
    },
    "header_and_skirt": {
        "id": "header_and_skirt",
        "label": "CNC 5mm Al 5052 Header + Lower Skirt",
        "short_label": "Header + Skirt",
        "kind": "cnc_plate",
        "thickness_mm": 5.0,
        "description": "Twin 5.0 mm CNC 5052 aluminum plates: upper gantry-clearance header + 90 mm lower front electronics skirt, leaving full-width front door access.",
        "cost_usd": 46.0,
    },
    "bent_al_standoff_portal": {
        "id": "bent_al_standoff_portal",
        "label": "Bent 3mm Al 5052 10mm-Standoff Mid-Split U-Portal (Unbroken AWD)",
        "short_label": "Bent Al U-Portal",
        "kind": "bent_al",
        "thickness_mm": 3.0,
        "description": "2-piece press-brake bent 3.0 mm Al 5052-H32 U-halves spliced at mid-column (zero-moment inflection point) with 10 mm deeper side shrouds & front standoffs that clear protruding Monolith AWD motors in one unbroken flat plane — full-depth header + 45° upper/lower haunches + continuous 20 mm inward door-jamb flange.",
        "cost_usd": 48.0,
    },
    "corner_45_bars": {
        "id": "corner_45_bars",
        "label": "4x Front 45° Corner Bars (25x5mm Al)",
        "short_label": "4x Corner Bars",
        "kind": "flat_bar",
        "thickness_mm": 5.0,
        "description": "Four 25x5 mm 6061-T6 aluminum 45° corner brace bars bolted across all four front portal corners without obstructing front door access.",
        "cost_usd": 24.0,
    },
}


class FrameNodeSpec(BaseModel):
    """Explicit 3D structural joint node (coordinates in mm)."""

    id: str
    position_mm: tuple[float, float, float]
    fixed: bool = False
    lumped_mass_g: float = Field(0.0, ge=0)
    role: Literal["frame", "gantry", "foot", "mount", "toolhead"] = "frame"


class FrameMemberSpec(BaseModel):
    """Explicit structural beam/bar/rail connecting two nodes."""

    id: str
    start_node: str
    end_node: str
    profile: str = "extrusion_2020"
    material: str = "aluminum_6063_t5"
    role: Literal["frame", "brace", "gantry", "rail", "tower"] = "frame"


class CustomMeshSpec(BaseModel):
    """Reference to an external STL / OBJ / STEP part attached to the printer."""

    id: str
    name: str
    file_path: str
    attach_to: Literal["frame", "gantry", "toolhead", "bed"] = "frame"
    position_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    material: str = "abs_printed"
    override_mass_g: float | None = Field(None, gt=0)


class FrameSpec(BaseModel):
    """Parametric frame specification with optional custom nodes/members override."""

    width_mm: float = Field(460.0, gt=100, description="Outer frame X span (mm)")
    depth_mm: float = Field(460.0, gt=100, description="Outer frame Y span (mm)")
    height_mm: float = Field(500.0, gt=100, description="Outer frame Z height (mm)")
    profile: str = Field("extrusion_2020", description="Primary structural frame profile ID")
    upright_profile: str | None = Field(
        None,
        description="Optional separate profile for vertical corner uprights/columns (e.g. extrusion_4040 uprights with extrusion_2020 horizontals on DoomCube); defaults to frame.profile",
    )
    material: str = Field("aluminum_6063_t5", description="Primary structural frame material ID")
    bracing: BracingType = Field(
        "none",
        description="Modeled & simulated structural frame bracing strategy (CAD corner brackets/gussets or bolted 25x5mm flat-bar X-braces)",
    )
    brace_profile: str = Field("brace_rod_10mm", description="Profile for diagonal braces")
    brace_material: str = Field("aluminum_6063_t5", description="Material for diagonal braces")
    enclosed_panels: bool = Field(
        False, description="Whether side/rear/top panels are installed on the frame"
    )
    top_panel: bool = Field(
        True,
        description="Include top enclosure/structural panel on CoreXY frames; disable for open-top or braced-top builds",
    )
    panel_mounting: PanelMountingType = Field(
        "bolted_structural",
        description="Panel attachment stiffness: none, clip_enclosure (loose), or bolted_structural (shear diaphragm)",
    )
    panel_spacer_mode: PanelSpacerModeType = Field(
        "none",
        description="Frame-to-panel spacer/gasket interface for bolted_structural panels: none (flush), soft_gasket (cranked-down foam/silicone/cork), continuous_strip (rigid Alu/G10/steel/etc strip), or bolt_standoffs (discrete cylindrical M5 standoffs)",
    )
    panel_spacer_material: str = Field(
        "epdm_foam_gasket",
        description="Material ID for frame-to-panel spacer/gasket/standoff",
    )
    panel_spacer_thickness_mm: float = Field(
        3.0,
        ge=0.5,
        le=15.0,
        description="Nominal uncompressed thickness/height of frame-to-panel spacer, gasket, or standoff (mm)",
    )
    panel_gasket_compression: float = Field(
        0.50,
        ge=0.05,
        le=0.75,
        description="Fractional bolt-crank compression for soft_gasket mode (e.g. 0.50 = 50% compressed; ignored for rigid strips/standoffs)",
    )

    @property
    def effective_panel_spacer_mode(self) -> PanelSpacerModeType:
        """Return active spacer mode (only applies when at least one bolted_structural panel face is active)."""
        if self.enclosed_panels and self.has_any_bolted_panel:
            return self.panel_spacer_mode
        return "none"
    panel_material: str = Field(
        "acm_dibond",
        description="Material ID for enclosure/structural panels (acrylic_pmma, polycarbonate, acm_dibond, aluminum_5052_sheet, carbon_fiber_plate)",
    )
    panel_thickness_mm: float = Field(3.0, ge=1.0, le=12.0, description="Panel sheet thickness (mm)")
    side_panel_material: str | None = Field(
        None,
        description=(
            "Optional left/right side-panel sheet material when it differs from panel_material "
            "(e.g. VzBot 3 mm aluminium rear + polycarbonate sides); None = same as panel_material"
        ),
    )
    panel_overrides: dict[PanelFaceName, PanelFaceOverride] = Field(
        default_factory=dict,
        description=(
            "Optional per-face panel material and thickness overrides (rear, left, right, top) "
            "for mixed-material enclosures"
        ),
    )

    def effective_panel_spec(self, bay: str) -> tuple[str, float]:
        """Return resolved (material_id, thickness_mm) for a panel face or split sub-bay."""
        face = bay[:-4] if bay.endswith(("_low", "_top")) else bay
        ov = self.panel_overrides.get(face) if face in ("rear", "left", "right", "top") else None
        mat_id = (
            (ov.material if ov and ov.material else None)
            or (self.side_panel_material if face in ("left", "right") and self.side_panel_material else None)
            or self.panel_material
        )
        thick_mm = (
            ov.thickness_mm
            if ov is not None and ov.thickness_mm is not None
            else self.panel_thickness_mm
        )
        return mat_id, float(thick_mm)

    def effective_panel_mounting(self, bay: str) -> PanelMountingType:
        """Return resolved mounting mode (none / clip_enclosure / bolted_structural) for a panel face or sub-bay."""
        face = bay[:-4] if bay.endswith(("_low", "_top")) else bay
        ov = self.panel_overrides.get(face) if face in ("rear", "left", "right", "top") else None
        if ov is not None and ov.mounting is not None:
            return ov.mounting
        return self.panel_mounting

    @property
    def has_any_active_panel(self) -> bool:
        """True if enclosed_panels is enabled and at least one panel face has mounting != none."""
        if not self.enclosed_panels:
            return False
        faces = ("rear", "left", "right", "top") if self.top_panel else ("rear", "left", "right")
        return any(self.effective_panel_mounting(f) != "none" for f in faces)

    @property
    def has_any_bolted_panel(self) -> bool:
        """True if enclosed_panels is enabled and at least one panel face uses bolted_structural mounting."""
        if not self.enclosed_panels:
            return False
        faces = ("rear", "left", "right", "top") if self.top_panel else ("rear", "left", "right")
        return any(self.effective_panel_mounting(f) == "bolted_structural" for f in faces)

    @property
    def has_mixed_panels(self) -> bool:
        """True if any panel face overrides the base panel material, thickness, or mounting."""
        if self.side_panel_material:
            return True
        return any(
            ov.material is not None or ov.thickness_mm is not None or ov.mounting is not None
            for ov in self.panel_overrides.values()
        )
    bolt_panels_to_gantry: bool = Field(
        True,
        description="On non-flying-gantry CoreXY machines, bolt structural panels directly to fixed Y-rail & rear gantry beams",
    )
    gantry_top_clearance_mm: float = Field(
        55.0,
        ge=25.0,
        le=300.0,
        description="Vertical distance from top frame extrusion down to the XY gantry plane (mm); 55 mm stock Voron, 80-200 mm for tall toolheads or integrated tophat",
    )
    gantry_on_top_frame: bool = Field(
        False,
        description=(
            "Fixed-gantry CoreXY whose Y rails bolt directly to the top-perimeter Y extrusions "
            "(VzBot 330/235 inner-face MGN12): the XY gantry plane IS the top frame ring, so no "
            "separate gantry ring or stub columns are built and gantry_top_clearance_mm is ignored"
        ),
    )
    trident_backbone: bool = Field(
        False,
        description="Clee Trident Backbone (West3D/KB-3D): 3 mm powder-coated mild steel lower-frame plate unifying all 3 Z-motor mounts & stiffening the bottom perimeter (fixed-gantry CoreXY / Voron Trident)",
    )
    top_brace: TopBraceType = Field(
        "none",
        description="Non-blocking open-center CoreXY top frame bracing: none, cnc_halo_ring (5mm Al 5052 perimeter ring), bent_al_top_rim (2.5mm lightweight L-bent flanged top rim / lid collar), rear_v_and_front_corners (25x5mm Al bars), or corner_45_bars (4x 25x5mm Al 45-deg corner bars)",
    )
    front_brace: FrontBraceType = Field(
        "none",
        description="Non-blocking open-door CoreXY front portal bracing: none, cnc_portal_frame (5mm Al 5052 full perimeter door frame), header_and_skirt (5mm Al 5052 upper header + lower skirt), bent_al_standoff_portal (3mm 2-pc mid-split 10mm-standoff unbroken AWD U-portal), or corner_45_bars (4x 25x5mm Al 45-deg corner bars)",
    )
    extrusion_filling: ExtrusionFillingType = Field(
        "none",
        description="Frame extrusion cavity filling for damping & bonded core stiffness (none, pu_foam, silica_sand, lead_shot, epoxy_granite, uhpc_grout)",
    )
    corner_joint_type: CornerJointType = Field(
        "blind_joint",
        description="Frame corner connection hardware: rigid, l_bracket, blind_joint, gusset_plate, corner_cube",
    )
    feet_type: FrameFeetType = Field(
        "rigid_bolted",
        description="Benchtop foot mounting compliance: rigid_bolted, rubber_feet, anti_vib_pads, hula_feet, sorbothane_50d, paver_on_foam, or suspended_lines (hanging from overhead rope / high-test line)",
    )
    bench_surface: BenchSurfaceType = Field(
        "rigid",
        description="Supporting bench/table surface impedance: rigid (idealized infinite-impedance ground), concrete_granite, heavy_workbench, wood_desk, or light_table (IKEA Lack / hollow folding table)",
    )
    suspension_line: SuspensionLineType = Field(
        "paracord_550",
        description="Line material when feet_type = suspended_lines: paracord_550, uhmwpe_braid_200lb (high-test line), nylon_mono_100lb, steel_cable_1_5mm, or bungee_cord_6mm",
    )
    suspension_length_mm: float = Field(
        600.0,
        ge=50.0,
        le=5000.0,
        description="Free line length from the overhead anchor down to each top frame corner when feet_type = suspended_lines (mm); sets the pendulum sway frequency (1/2pi)*sqrt(g/L)",
    )
    ballast_mass_kg: float = Field(
        0.0,
        ge=0.0,
        le=200.0,
        description="Extra dead weight rigidly fastened to the frame (kg): steel plate, spool on top, sandbags, bolted slab",
    )
    ballast_location: FrameBallastLocationType = Field(
        "base",
        description="Where frame.ballast_mass_kg is carried: base (bottom frame corners), top (top frame corners), or distributed (all frame corners)",
    )
    chamber_temp_c: float = Field(
        25.0, ge=15.0, le=120.0, description="Ambient/heated enclosure chamber air temperature (C)"
    )
    chamber_heater_id: ChamberHeaterType = Field(
        "none",
        description="Active chamber PTC heater kit: none, monolith_100w_ptc (100W 24V + 2x 3628), qidi_plus4_400w_ptc (Qidi Plus 4 400W AC drop-in PTC), or monolith_500w_ptc (500W AC + 2x 5032)",
    )
    chamber_insulation_mm: float = Field(
        0.0,
        ge=0.0,
        le=50.0,
        description="Internal PIR rigid chamber insulation foam thickness (mm; e.g., 10 mm Monolith Zero, 20 mm Fixed Gantry)",
    )
    rear_bottom_extrusion: bool = Field(
        True,
        description="Include lower rear horizontal perimeter extrusion (affects whole-frame torsion and spatial IS uniformity across bed)",
    )
    custom_nodes: list[FrameNodeSpec] = Field(default_factory=list)
    custom_members: list[FrameMemberSpec] = Field(default_factory=list)

    @field_validator("bracing", mode="before")
    @classmethod
    def _normalize_legacy_bracing(cls, v: Any) -> Any:
        if isinstance(v, str):
            key = v.strip().lower()
            return LEGACY_BRACING_ALIASES.get(key, key)
        return v

    @property
    def effective_upright_profile(self) -> str:
        """Vertical corner upright/column profile ID (falls back to primary frame.profile)."""
        return self.upright_profile or self.profile


class BeltSpec(BaseModel):
    """Drive belt or capstan cable/band specification hydrated from PrintDB."""

    type: BeltType = "gt2_6mm"
    core: BeltCoreType = "fiberglass"
    pulley_teeth: int = Field(20, ge=12, le=80)
    pitch_mm: float = Field(2.0, gt=0)
    pretension_n: float = Field(25.0, gt=0, le=400.0)
    pretension_set_temp_c: float | None = Field(
        None,
        ge=0.0,
        le=120.0,
        description="Frame temperature at which pretension_n was set or plucked (C). None = pretension_n already is the operating tension at frame.chamber_temp_c; set e.g. 22 to model the tension rise of a cold-tensioned belt in a heated chamber (frame CTE > cord CTE)",
    )
    tension_mismatch_pct: float = Field(
        0.0,
        ge=0.0,
        le=80.0,
        description="CoreXY A/B belt tension difference as a percentage of the mean tension (belt A = mean x (1 + p/200), belt B = mean x (1 - p/200)); couples X and Y resonances into a double peak",
    )
    wrap_angle_deg: float = Field(180.0, ge=60.0, le=240.0)
    idler_shaft_diameter_mm: float = Field(5.0, ge=3.0, le=12.0)
    back_idler_diameter_mm: float | None = Field(
        None,
        ge=8.0,
        le=80.0,
        description="Optional smooth back-side idler OD (mm) for reverse-bend fatigue check; defaults to pulley pitch diameter",
    )
    bearing_clearance_class: BearingClearanceType = "CN"

    @model_validator(mode="after")
    def _reconcile_catalog_defaults(self) -> BeltSpec:
        entry = BELT_CATALOG.get(self.type, BELT_CATALOG["gt2_6mm"])
        if "pitch_mm" not in self.model_fields_set:
            self.pitch_mm = float(entry["pitch_mm"])
        if "core" not in self.model_fields_set:
            self.core = entry["default_core"]
        return self

    @property
    def catalog_entry(self) -> dict[str, Any]:
        return BELT_CATALOG.get(self.type, BELT_CATALOG["gt2_6mm"])

    @property
    def label(self) -> str:
        return f"{self.catalog_entry['label']} ({self.core})"

    @property
    def width_mm(self) -> float:
        return float(self.catalog_entry["width_mm"])

    @property
    def hardware_width_mm(self) -> float:
        return float(self.catalog_entry["hardware_width_mm"])

    @property
    def body_material(self) -> BeltBodyMaterialType:
        return self.catalog_entry["body_material"]

    @property
    def validation_tier(self) -> BeltValidationTierType:
        return self.catalog_entry.get("validation_tier", "proven")

    @property
    def theoretical_summary(self) -> str:
        return str(self.catalog_entry.get("theoretical_summary", ""))

    @property
    def practical_issues(self) -> list[str]:
        return list(self.catalog_entry.get("practical_issues", []))

    @property
    def tooth_shear_k_n_per_m_mm(self) -> float:
        return float(self.catalog_entry["tooth_shear_k_n_per_m_mm"])

    @property
    def elastomer_seating_factor(self) -> float:
        return float(self.catalog_entry.get("elastomer_seating_factor", 1.0))

    @property
    def rolling_drag_mult(self) -> float:
        return float(self.catalog_entry.get("rolling_drag_mult", 1.0))

    @property
    def min_pulley_teeth(self) -> int:
        base_min = int(self.catalog_entry["min_pulley_teeth"])
        # Steel-core cords in 2GT pitch suffer severe flex fatigue on small <=20T pulleys
        if self.type.startswith("gt2_") and self.core == "steel":
            return max(base_min, 24)
        return base_min

    @property
    def min_back_idler_diameter_mm(self) -> float:
        base_d = float(self.catalog_entry["min_back_idler_mm"])
        if self.type.startswith("gt2_") and self.core == "steel":
            return max(base_d, 20.0)
        return base_d

    @property
    def pitch_diameter_mm(self) -> float:
        return (self.pulley_teeth * self.pitch_mm) / 3.141592653589793

    @property
    def effective_back_idler_diameter_mm(self) -> float:
        if self.back_idler_diameter_mm is not None:
            return float(self.back_idler_diameter_mm)
        return self.pitch_diameter_mm

    def tooth_modulus_retention(self, chamber_temp_c: float = 25.0) -> float:
        """Elastomer tooth-shear & backing stiffness retention vs. chamber temperature.

        EPDM / polychloroprene (Gates 2GT/3GT) stays stable through typical 60-80 C printer
        chambers and declines above 80 C toward ~56% storage-modulus retention at 120 C
        (Ling et al. 2020 DMA: EPDM/CSM timing-belt compound E' 24.8 -> 13.8 MPa at 120 C,
        tan delta ~0.06-0.08 across 20-130 C). 92 ShA TPU (Breco/Elatech/ContiTech linear
        belts) softens significantly above 45-55 C. Metallic capstan drives (301 SS band,
        304 SS & tungsten wire ropes) and Vectran LCP braids retain full elastic modulus across
        all printer chamber temperatures; UHMWPE/Dyneema braids soften above 45 C.
        """
        if self.body_material in ("steel_band", "wire_rope"):
            return 1.0
        t = float(chamber_temp_c)
        if self.body_material == "fiber_braid":
            if self.core == "vectran":
                return 1.0 if t <= 150.0 else max(0.75, 1.0 - 0.004 * (t - 150.0))
            if t <= 45.0:
                return 1.0
            return max(0.40, 1.0 - 0.010 * (t - 45.0))
        if self.body_material == "tpu":
            if t <= 45.0:
                return 1.0
            # ~0.72 at 65 C, ~0.50 at 80 C, floor 0.35
            return max(0.35, 1.0 - 0.014 * (t - 45.0))
        # EPDM / polychloroprene: rated plateau <= 80 C, then Ling et al. (2020) DMA slope (~0.56 @ 120 C)
        if t <= 80.0:
            return 1.0
        return max(0.55, 1.0 - 0.011 * (t - 80.0))

    @property
    def is_capstan_media(self) -> bool:
        """True for non-toothed capstan media (steel band, wire rope, or braided polymer cord)."""
        return self.body_material in ("steel_band", "wire_rope", "fiber_braid")

    @property
    def band_thickness_mm(self) -> float | None:
        """Monolithic metal band thickness (mm) for steel_band drives, else None."""
        t = self.catalog_entry.get("thickness_mm")
        return float(t) if t is not None else None

    @property
    def cable_diameter_mm(self) -> float | None:
        """Nominal outer diameter (mm) for wire-rope or fiber-braid capstan cables, else None."""
        d = self.catalog_entry.get("cable_diameter_mm")
        return float(d) if d is not None else None

    @property
    def wire_construction(self) -> str:
        """Stranding / braid construction label (e.g., '7x19', '7x49', '12_strand_braid') when applicable."""
        return str(self.catalog_entry.get("wire_construction", ""))

    @property
    def static_stiffness_ea_n(self) -> float:
        """Quasi-static manufacturer datasheet tensile modulus EA (Newtons)."""
        entry = self.catalog_entry
        base_static = float(entry.get("ea_static_n", entry["ea_default_core_n"]))
        default_core = str(entry["default_core"])
        if self.core == default_core or self.is_capstan_media:
            return base_static
        core_rel = {"fiberglass": 1.0, "aramid": 1.45, "steel": 2.70}
        return base_static * (core_rel.get(self.core, 1.0) / core_rel.get(default_core, 1.0))

    @property
    def dynamic_stiffening_factor(self) -> float:
        """Small-amplitude 40-150 Hz dynamic-to-static tangent modulus factor."""
        entry = self.catalog_entry
        return float(entry.get("dynamic_stiffening_factor", 1.0))

    @property
    def stiffness_ea_n(self) -> float:
        """Dynamic small-amplitude tensile modulus EA (Newtons) = static_stiffness_ea_n * dynamic_stiffening_factor."""
        return self.static_stiffness_ea_n * self.dynamic_stiffening_factor

    @property
    def linear_mass_kg_m(self) -> float:
        """Belt linear mass density mu (kg/m) calibrated to manufacturer datasheets."""
        entry = self.catalog_entry
        base_mu = float(entry["linear_mass_kg_m"])
        default_core = str(entry["default_core"])
        if self.core == default_core or self.is_capstan_media:
            return base_mu
        core_density_rel = {"fiberglass": 1.0, "aramid": 0.94, "steel": 1.35}
        return base_mu * (core_density_rel.get(self.core, 1.0) / core_density_rel.get(default_core, 1.0))

    @property
    def max_working_tension_n(self) -> float:
        """Safe continuous peak working tension (N) per manufacturer engineering ratings."""
        entry = self.catalog_entry
        base_t = float(entry["max_working_tension_n"])
        default_core = str(entry["default_core"])
        if self.core == default_core or self.is_capstan_media:
            return base_t
        core_rel = {"fiberglass": 58.0, "aramid": 85.0, "steel": 105.0}
        return base_t * (core_rel.get(self.core, 58.0) / core_rel.get(default_core, 58.0))

    def pluck_freq_hz(
        self, span_mm: float = 150.0, linear_mass_kg_m: float | None = None
    ) -> float:
        """Transverse acoustic belt pluck frequency at given free span (standard Voron/VzBot 150 mm)."""
        span_m = max(span_mm * 1e-3, 0.05)
        mu = self.linear_mass_kg_m if linear_mass_kg_m is None else float(linear_mass_kg_m)
        return (1.0 / (2.0 * span_m)) * ((self.pretension_n / mu) ** 0.5)

    @property
    def pitch_radius_m(self) -> float:
        return (self.pulley_teeth * self.pitch_mm * 1e-3) / (2.0 * 3.141592653589793)


class CustomBracketOverride(BaseModel):
    """Injected stiffness & mass override from a 3D Solid/Tet10/CMS bracket evaluation."""

    label: str = Field(..., min_length=1, description="Human-readable CAD bracket label")
    stiffness_n_per_mm: float = Field(
        ..., gt=1.0, le=500000.0, description="Condensed effective bracket stiffness (N/mm)"
    )
    mass_delta_g: float = Field(
        0.0, ge=-200.0, le=500.0, description="Net moving gantry mass delta vs baseline bracket (g)"
    )
    source: str = Field(
        "cms_superelement",
        description="Origin of override: cms_superelement, tet10_fea, hex8_fea, or custom_cad",
    )


class LinearMotorSpec(BaseModel):
    """Direct-drive ironless tubular linear servo motor (default: WD DRIVE TL-7230-400-13)."""

    preset_id: str = "wd_drive_tl_7230"
    name: str = "WD DRIVE TL-7230 Tubular Linear Motor (48V FOC)"
    peak_force_n: float = Field(34.0, gt=1.0, le=500.0, description="Peak thrust force per mover (N)")
    continuous_force_n: float = Field(10.0, gt=0.5, le=200.0, description="Continuous thrust force per mover (N)")
    mover_mass_g: float = Field(380.0, gt=20.0, le=3000.0, description="Moving coil/forcer mass per mover (g)")
    stator_mass_g: float = Field(
        1120.0, gt=50.0, le=8000.0, description="Magnetic stator rod + rail/end-mount mass per mover (g)"
    )
    unit_cost_usd: float | None = Field(
        None, ge=0, allow_inf_nan=False, description="Purchase price in USD for one complete mover and stator pair"
    )
    max_velocity_mm_s: float = Field(5800.0, gt=100.0, le=15000.0, description="Max rated linear speed (mm/s)")
    servo_stiffness_n_per_mm: float = Field(
        1500.0, gt=50.0, le=20000.0, description="Closed-loop 20 kHz FOC active stiffness per mover (N/mm)"
    )
    phase_resistance_ohm: float = Field(2.3, gt=0.05)
    force_constant_n_per_a: float = Field(4.34, gt=0.1)
    max_ambient_c: float = Field(70.0, ge=25.0, le=150.0)
    max_coil_temp_c: float = Field(100.0, ge=50.0, le=200.0)


class CapstanDriveSpec(BaseModel):
    """Capstan drive drum geometry and optional two-stage zero-backlash capstan speed reducer."""

    drum_diameter_mm: float | None = Field(
        None,
        ge=6.0,
        le=100.0,
        description="Optional primary capstan drum root diameter (mm). When None, derives from belt.pitch_diameter_mm.",
    )
    termination: CapstanTerminationType = Field(
        "clamped_pinned",
        description="Drum cable/band anchoring: clamped_pinned (positive anchor + dead wraps) or friction_wrap (Euler-Eytelwein traction limited).",
    )
    wrap_turns: float = Field(
        3.5,
        ge=0.5,
        le=12.0,
        description="Active or dead wrap turns on the primary capstan drum (turns; 1 turn = 2*pi rad).",
    )
    drum_material: CapstanDrumMaterialType = Field(
        "aluminum_7075",
        description="Capstan drum & reducer material (sets friction coefficient, inertia, and plastic-drum creep check).",
    )
    groove_style: CapstanGrooveStyleType = Field(
        "helical_grooved",
        description="Drum profile: helical_grooved (<=2.0 deg fleet), smooth_crowned (<=1.5 deg), or v_groove (2x wedge friction, <=3.0 deg).",
    )
    drum_friction_coeff: float | None = Field(
        None,
        gt=0.02,
        le=0.80,
        description="Optional Coulomb friction coefficient override between cable and drum; None derives from material pair.",
    )
    lead_distance_mm: float | None = Field(
        None,
        ge=25.0,
        le=1500.0,
        description="Distance from capstan drum to nearest fairlead/idler sheave (mm) for fleet-angle check; None uses gantry geometry.",
    )
    translating_drum: bool = Field(
        False,
        description="True for axially floating / leadscrew-translating drum (eliminates fleet angle).",
    )
    reducer_enabled: bool = Field(
        False,
        description="Enable a zero-backlash two-stage capstan speed reducer between each XY rotary motor and its primary drive pulley/drum.",
    )
    input_pinion_diameter_mm: float = Field(
        16.0,
        ge=5.0,
        le=40.0,
        description="Stage-1 motor-shaft capstan pinion root diameter D_in (mm).",
    )
    output_drum_diameter_mm: float = Field(
        56.0,
        ge=12.0,
        le=160.0,
        description="Stage-1 driven capstan output drum root diameter D_out (mm); N_red = (D_out + d_1)/(D_in + d_1).",
    )
    stage1_cable_type: BeltType = Field(
        "capstan_tungsten_0_6mm",
        description="Cable or metal band used on the stage-1 capstan speed reducer.",
    )
    stage1_pretension_n: float = Field(
        110.0,
        ge=10.0,
        le=400.0,
        description="Stage-1 reducer cable static preload per span (N).",
    )
    stage1_center_distance_mm: float = Field(
        48.0,
        ge=15.0,
        le=200.0,
        description="Center-to-center distance between stage-1 input pinion and output drum (mm).",
    )
    stage1_wrap_turns: float = Field(
        3.5,
        ge=1.0,
        le=10.0,
        description="Wrap turns on the stage-1 input pinion.",
    )
    stage1_dual_cable: bool = Field(
        True,
        description="Twin opposing / figure-8 stage-1 cables (2x torsional stiffness, balanced radial load).",
    )
    stage1_efficiency: float | None = Field(
        None,
        gt=0.70,
        le=1.0,
        description="Optional mechanical efficiency override for the capstan reducer; None computes Townsend-Salisbury bending + bearing efficiency.",
    )


class GantrySpec(BaseModel):
    """X/Y gantry beam, rails, drive architecture (2WD/AWD), and belt parameters."""

    hardware_kit: GantryHardwareKitType = Field(
        "auto",
        description="CAD-backed CoreXY gantry hardware kit: auto, voron_stock_printed, ldo_voron_kit, siboor_cnc_awd, siboor_cnc_2wd, monolith_ldo_cnc_awd, monolith_ldo_cnc_2wd, monolith_printed_awd, monolith_printed_2wd, monolith_sheet_awd, monolith_sheet_2wd, vzbot_330_awd, vzbot_330_2wd, or procedural",
    )
    xy_joints: GantryXYJointType = Field(
        "kit",
        description=(
            "XY-joints fitted in place of the hardware kit's own: kit (as shipped), "
            "dderg_milled_mgn9h_ti, dderg_milled_mgn9h_ldo_shaft, slm_ti_organic_mgn9h, "
            "apex_f1_al_mono_mgn9h, apex_f1_ti_mono_mgn9h, apex_f1_al_split_mgn9h, or "
            "apex_f1_ti_split_mgn9h (Monolith kits only). "
            "Set it with apply_gantry_xy_joints so Y rails and carriage mass follow"
        ),
    )
    drive_mode: DriveModeType = Field(
        "2wd", description="XY drive layout: 2wd (2-motor CoreXY) or awd (4-motor All-Wheel Drive)"
    )
    x_drive_kind: AxisDriveKindType = Field(
        "belt", description="X-axis actuation: belt or direct-drive linear_motor (Box Cartesian / Bedslinger)"
    )
    y_drive_kind: AxisDriveKindType = Field(
        "belt", description="Y-axis actuation: belt or direct-drive linear_motor (Box Cartesian / Bedslinger)"
    )
    linear_motor: LinearMotorSpec = Field(default_factory=LinearMotorSpec)
    belt_routing: BeltRoutingType = Field(
        "stock_corexy",
        description="CoreXY belt routing & idler shaft architecture: stock_corexy or monolith_short",
    )
    double_shear_pulleys: bool = Field(
        False, description="Double-shear bearing supports on XY motor shafts & idlers for high belt tension"
    )
    bracket_material: BracketMaterialType = Field(
        "abs_printed",
        description="Material for XY motor mounts, front idlers, and XY-joint gantry brackets",
    )
    x_beam_profile: str = "extrusion_2020"
    x_beam_material: str = "aluminum_6063_t5"
    x_rail_profile: str = "mgn12_rail"
    y_rail_profile: str = "mgn12_rail"
    rail_material: str = "steel_4140"
    x_rail_mount: XRailMountType = Field(
        "front",
        description="X-axis linear rail mounting face on the X gantry beam: front (Voron standard, max Y stiffness), top (RatRig/Annex, max Z stiffness), bottom (under-slung, shorter nozzle drop), or dual_top_bottom (symmetric dual-rail I-beam)",
    )
    y_rail_mount: YRailMountType = Field(
        "top",
        description="Y-axis linear rail mounting face on the left/right Y extrusions: top (Voron standard), inner (side-mounted Monolith/VzBot, max X stiffness), or bottom (inverted)",
    )
    rail_preload: RailPreloadType = Field(
        "Z1", description="Default HIWIN MGN/HGH carriage ball preload class (ZF, Z0, Z1, ZA, ZB) for rails without a per-axis override"
    )
    x_rail_preload: RailPreloadType | None = Field(
        None,
        description="Optional X-axis linear rail preload class (ZF, Z0, Z1, ZA, ZB); None falls back to rail_preload",
    )
    y_rail_preload: RailPreloadType | None = Field(
        None,
        description="Optional Y-axis linear rail preload class (ZF, Z0, Z1, ZA, ZB); None falls back to rail_preload",
    )
    z_rail_preload: RailPreloadType | None = Field(
        None,
        description="Optional Z-axis linear rail preload class (ZF, Z0, Z1, ZA, ZB); None falls back to rail_preload",
    )
    rail_quality: RailQualityType = Field(
        "hiwin_genuine",
        description="Linear rail & carriage manufacturing/grinding precision grade affecting Hertzian ball-sharing stiffness and rolling drag",
    )
    rail_block_type: RailBlockType = Field(
        "H", description="Linear carriage block length class (C standard vs H long)"
    )
    rail_bolt_pitch_mm: float = Field(
        25.0, ge=15.0, le=100.0, description="Linear rail M3 mounting fastener spacing (mm)"
    )
    x_rail_bolt_pitch_mm: float | None = Field(
        None,
        ge=15.0,
        le=150.0,
        description=(
            "X-rail fastener spacing actually populated (mm); None = rail_bolt_pitch_mm. "
            "E.g. VzBot MGN9 on CF tube: 6 screws every 4th 20 mm hole = 80 mm"
        ),
    )
    y_rail_bolt_pitch_mm: float | None = Field(
        None,
        ge=15.0,
        le=150.0,
        description=(
            "Y-rail fastener spacing actually populated (mm); None = rail_bolt_pitch_mm. "
            "E.g. VzBot MGN12 on 2020: every other 25 mm hole = 50 mm"
        ),
    )
    rail_backer_material: RailBackerMaterialType = Field(
        "none", description="Optional X-beam opposite-face thermal bow cancellation backer"
    )
    rail_backer_thickness_mm: float = Field(
        3.0, ge=1.0, le=8.0, description="Opposite-face rail backer bar thickness (mm)"
    )
    cf_rail_mounting: CFRailMountingType = Field(
        "auto",
        description=(
            "Hollow-tube X-beam linear rail mounting method (CF, titanium, aluminum, or steel tubes): "
            "auto (2-wall clamped internal inserts on Carbonara, single-wall bare on other tubes), "
            "single_wall_bare, two_wall_clamped_inserts (printed PET-CF/PC-CF inserts + M3x28 Ti bolts), "
            "or metal_inserts (machined 6061-T6 aluminum internal nut-bar & M5 end-plugs)"
        ),
    )
    dual_x_rails: bool = False
    carriage_mass_g: float = Field(
        140.0, ge=20.0, le=1200.0, description="Combined X/Y gantry carriages & joints (g)"
    )
    belt: BeltSpec = Field(default_factory=BeltSpec)
    y_belt: BeltSpec | None = Field(
        None,
        description="Optional independent Y-axis belt for decoupled Cartesian architectures (Box Cartesian / Bedslinger); defaults to `belt` when None",
    )
    capstan: CapstanDriveSpec = Field(
        default_factory=CapstanDriveSpec,
        description="Capstan drive drum geometry (wire rope / fiber braid / steel band) and optional two-stage gearless capstan speed reducer.",
    )
    stepper_thermal_gasket: StepperThermalGasketType = Field(
        "none",
        description="Stepper-to-bracket thermal isolation gasket: none or ptfe_2mm (drops motor mount temp ~14 C in 80 C chambers)",
    )
    idler_axial_preload: IdlerAxialPreloadType = Field(
        "auto",
        description="Axial preload on F695/695 live-shaft bearings to prevent Al-housing CTE press-fit loss >66 C: auto (disc_spring_m5 on monolith_short), none, or disc_spring_m5",
    )
    smart_idler_encoder: bool = Field(
        False,
        description=(
            "Bolt-on Smart Idler magnetic rotary encoder pod (MT6825/AS5048A + 20T rotating shaft) on opposite-end "
            "frame toothed idler(s) for 2WD/open-loop builds — exploratory model: tightens belt_freq_map residual to "
            "<=1.5% and halves large-deflection map error (0 g moving mass on CoreXY/Y; ignored on 4-motor AWD FOC, "
            "which uses awd_diff_encoder_telemetry instead)"
        ),
    )
    awd_diff_encoder_telemetry: bool = Field(
        False,
        description=(
            "Software-only AWD Differential Encoder / Torque-Current Telemetry on 4-motor AWD FOC ($0 extra hardware, "
            "0 g moving mass) — monitors inter-motor span & front/rear Iq torque share for tension imbalance, creep, "
            "and skip. Given 0% map-residual credit until hardware logs establish a measured residual."
        ),
    )
    load_cell_tensioner: bool = Field(
        False,
        description=(
            "Instrumented strain-gauge / load-cell front idler belt tensioner — equalizes A/B belt tension to <=1.0% "
            "(eliminating split double-peaks) and tracks thermal/creep tension shifts (tightens belt_freq_map residual to <=2.0%)"
        ),
    )
    linear_axis_encoders: bool = Field(
        False,
        description=(
            "1-5 um linear magnetic/optical axis encoders on X and Y rails (+20 g readhead mass per axis) — enables "
            "dual-loop outer position trim (<=1.2% map residual) on decoupled Cartesian/Box Cartesian FOC, or "
            "calibration/telemetry (<=2.0% map residual) on CoreXY"
        ),
    )
    z_joint_type: ZJointType = Field(
        "single",
        description="Flying-gantry V2 Z-joint carriage count per corner: single (1 carriage) or double (2 carriages per Z rail)",
    )
    z_joint_material: ZJointMaterialType = Field(
        "printed",
        description="Flying-gantry V2 Z-joint construction: printed, hybrid, slm, or milled (LDO Milled Z-Joint Kit w/ compliant spacers)",
    )
    motor_mount_protrusion: MotorMountProtrusionType = Field(
        "full_travel",
        description=(
            "Monolith Gantry motor-mount layout: full_travel (FT, the mounts stand 4 mm outside the frame for "
            "full travel; needs spaced panels or 4040 verticals) or no_protrusion (NP, inside the stock frame "
            "and panels). Picks the matching CAD station on Monolith kits."
        ),
    )
    motor_shaft_layout: MotorShaftLayoutType = Field(
        "long_shaft",
        description=(
            "Monolith Gantry stepper layout: long_shaft (long-shaft S45R-type steppers on top of the mounts, "
            "shaft in double shear below; the only layout for 9/10 mm belts) or standard_shaft (6 mm belts: "
            "standard-shaft steppers hung under the mounts, 'crazy ivan'). Picks the matching CAD station on "
            "Monolith kits."
        ),
    )
    custom_bracket_override: CustomBracketOverride | None = Field(
        None,
        description="Optional custom CAD/CMS-condensed bracket stiffness & mass injected into full-printer FEA",
    )

    @property
    def effective_x_rail_preload(self) -> RailPreloadType:
        """Resolved X-axis rail preload class, falling back to the shared rail_preload."""
        return self.x_rail_preload or self.rail_preload

    @property
    def effective_y_rail_preload(self) -> RailPreloadType:
        """Resolved Y-axis rail preload class, falling back to the shared rail_preload."""
        return self.y_rail_preload or self.rail_preload

    @property
    def effective_z_rail_preload(self) -> RailPreloadType:
        """Resolved Z-axis rail preload class, falling back to the shared rail_preload."""
        return self.z_rail_preload or self.rail_preload

    @property
    def effective_x_rail_bolt_pitch_mm(self) -> float:
        """Populated X-rail fastener spacing (mm), falling back to the shared rail_bolt_pitch_mm."""
        return float(self.x_rail_bolt_pitch_mm or self.rail_bolt_pitch_mm)

    @property
    def effective_y_rail_bolt_pitch_mm(self) -> float:
        """Populated Y-rail fastener spacing (mm), falling back to the shared rail_bolt_pitch_mm."""
        return float(self.y_rail_bolt_pitch_mm or self.rail_bolt_pitch_mm)

    @property
    def effective_x_rail_mount(self) -> XRailMountType:
        """Resolve effective X rail mount, honoring legacy ``dual_x_rails=True``."""
        if self.dual_x_rails or self.x_rail_mount == "dual_top_bottom":
            return "dual_top_bottom"
        return self.x_rail_mount

    @property
    def effective_dual_x_rails(self) -> bool:
        """True when dual top+bottom X rails are active."""
        return self.dual_x_rails or self.x_rail_mount == "dual_top_bottom"

    @property
    def is_hollow_tube_x_beam(self) -> bool:
        """True when the X-beam is a hollow square/rectangular tube (CF, Ti, Al, or steel)."""
        return (
            "_tube_" in self.x_beam_profile
            or self.x_beam_profile.startswith("cf_")
            or self.x_beam_material.startswith("carbon_fiber")
        )

    @property
    def effective_cf_rail_mounting(
        self,
    ) -> Literal["none", "single_wall_bare", "two_wall_clamped_inserts", "metal_inserts"]:
        """Resolve effective hollow-tube X-beam rail mounting architecture."""
        if not self.is_hollow_tube_x_beam:
            return "none"
        if self.cf_rail_mounting == "auto":
            return (
                "two_wall_clamped_inserts"
                if self.x_beam_profile.startswith("cf_tube_20x20_carbonara")
                else "single_wall_bare"
            )
        return self.cf_rail_mounting

    @property
    def effective_idler_axial_preload(self) -> Literal["none", "disc_spring_m5"]:
        """Resolve 'auto' axial bearing preload (Monolith short-path kits use M5 Belleville disc springs)."""
        if self.idler_axial_preload == "auto":
            return "disc_spring_m5" if self.belt_routing == "monolith_short" else "none"
        return self.idler_axial_preload

    @property
    def effective_x_belt(self) -> BeltSpec:
        """Primary / X-axis belt specification."""
        return self.belt

    @property
    def effective_y_belt(self) -> BeltSpec:
        """Y-axis belt specification (uses `y_belt` when set, else falls back to `belt`)."""
        return self.y_belt if self.y_belt is not None else self.belt

    def effective_xy_joints(self, architecture: str = "corexy") -> str:
        """Resolve the fitted XY-joint option; falls back to 'kit' when the kit cannot take it."""
        meta = GANTRY_XY_JOINT_CATALOG.get(self.xy_joints)
        if not meta or self.xy_joints == "kit":
            return "kit"
        if self.effective_hardware_kit(architecture) not in meta["compatible_kits"]:
            return "kit"
        return self.xy_joints

    def effective_hardware_kit(self, architecture: str = "corexy") -> str:
        """Resolve 'auto' CAD gantry hardware kit from architecture, belt routing, drive mode, and bracket material."""
        if self.hardware_kit != "auto":
            return self.hardware_kit
        if architecture != "corexy":
            return "procedural"
        if self.belt_routing == "monolith_short":
            return "monolith_ldo_cnc_awd" if self.drive_mode == "awd" else "monolith_ldo_cnc_2wd"
        if self.bracket_material in (
            "aluminum_6061_t6",
            "aluminum_7075_t6",
            "slm_aluminum",
            "slm_titanium",
        ):
            return "siboor_cnc_awd" if self.drive_mode == "awd" else "siboor_cnc_2wd"
        return "voron_stock_printed"


class StepperSpec(BaseModel):
    """Stepper motor electromechanical & thermal model calibrated to manufacturer datasheets."""

    preset_id: str = "ldo_2504ac"
    name: str = "NEMA17-48mm (LDO 42STH48-2504AC)"
    holding_torque_nm: float = Field(0.55, gt=0)
    rated_current_a: float = Field(2.5, gt=0, description="Motor datasheet rated RMS current per phase (A)")
    torque_saturation_current_a: float | None = Field(
        None, gt=0, allow_inf_nan=False,
        description="Motor-specific RMS phase-current scale for a tanh fit to static holding torque. "
        "Requires torque at two or more currents under the same excitation.",
    )
    run_current_a: float = Field(
        1.2,
        gt=0.1,
        le=25.0,
        description=(
            "Configured driver RMS phase current (A). Standard Klipper TMC drivers "
            "(TMC2209/5160) specify RMS; for [tmc4671] FOC configs (peak A), divide by sqrt(2)."
        ),
    )
    phase_resistance_ohm: float = Field(1.2, gt=0.05, description="Winding phase resistance R at 25C (Ohms)")
    inductance_mh: float = Field(1.5, gt=0, description="Winding phase inductance L (mH)")
    supply_voltage_v: float = Field(24.0, gt=0, le=400.0, description="Motor driver DC bus voltage (V)")
    rotor_inertia_kg_m2: float = Field(8.45e-6, gt=0)
    motor_mass_g: float = Field(350.0, gt=0)
    steps_per_rev: int = Field(200, ge=100, description="200 for 1.8 deg, 400 for 0.9 deg")
    pole_pairs_override: int | None = Field(
        None,
        ge=1,
        le=200,
        description="Explicit electromagnetic pole-pair count (e.g. 4 or 5 for 8/10-pole BLDC/AC servos; None uses steps_per_rev/4)",
    )
    motor_phases: Literal[2, 3] = Field(
        2,
        description="Winding phase count: 2 for hybrid steppers, 3 for Y-connected BLDC/AC PMSM servos",
    )
    default_supply_voltage_v: float | None = Field(
        None,
        gt=0,
        le=400.0,
        description="Nominal DC bus voltage for this motor preset (e.g. 310 V for 220 VAC industrial AC servo drives)",
    )
    nema_size: int = Field(17, ge=14, le=34, description="NEMA faceplate frame size (14, 17, 23)")
    body_length_mm: float = Field(48.0, gt=10.0, le=180.0, description="Motor stack body length (mm)")
    insulation_class: Literal["B", "F", "H"] = Field(
        "B", description="Winding thermal insulation class: B=130C, F=155C, H=180C"
    )
    has_encoder: bool = Field(
        False, description="Whether motor includes an integrated optical/magnetic shaft encoder"
    )

    @model_validator(mode="before")
    @classmethod
    def _apply_motor_preset(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("preset_id"), str) and data["preset_id"] in STEPPER_CATALOG:
            preset = STEPPER_CATALOG[data["preset_id"]]
            merged = {**{k: v for k, v in preset.items() if k in cls.model_fields}, **data}
            if "supply_voltage_v" not in data and preset.get("default_supply_voltage_v") is not None:
                merged["supply_voltage_v"] = float(preset["default_supply_voltage_v"])
            return merged
        return data

    @property
    def pole_pairs(self) -> float:
        """Electrical pole pairs (explicit override for BLDC/AC servos; steps_per_rev / 4 for steppers)."""
        if self.pole_pairs_override is not None:
            return float(self.pole_pairs_override)
        return self.steps_per_rev / 4.0

    @property
    def max_winding_temp_c(self) -> float:
        """IEC 60085 continuous winding insulation limit (Class B=130°C, F=155°C, H=180°C)."""
        return {"B": 130.0, "F": 155.0, "H": 180.0}.get(self.insulation_class, 130.0)

    @property
    def shaft_diameter_mm(self) -> float:
        """Standard output shaft diameter by NEMA frame size (NEMA 14/17: 5.0 mm, NEMA 23: 6.35 mm)."""
        return 6.35 if self.nema_size >= 23 else 5.0

    @property
    def thermal_resistance_k_per_w(self) -> float:
        """Steady-state winding-to-ambient thermal resistance R_th (K/W) scaled by motor surface area.

        Calibrated to NEMA 17 48 mm benchmark (~4.6 K/W mounted on aluminum/bracket in enclosure).
        """
        face_mm = {14: 35.2, 17: 42.3, 23: 57.0}.get(self.nema_size, 2.54 * self.nema_size)
        area_mm2 = 4.0 * face_mm * self.body_length_mm + 2.0 * (face_mm**2)
        area_ref_mm2 = 4.0 * 42.3 * 48.0 + 2.0 * (42.3**2)  # 11,700 mm^2 (NEMA 17 48 mm)
        return 4.6 * ((area_ref_mm2 / max(area_mm2, 1000.0)) ** 0.85)

    def magnet_flux_retention(self, magnet_temp_c: float | None = None) -> float:
        """Reversible NdFeB magnet remanence retention factor relative to 25°C (-0.12%/K).

        When ``magnet_temp_c`` is ``None``, returns ``1.0`` (25°C reference flux).
        """
        if magnet_temp_c is None:
            return 1.0
        alpha_br = -0.0012  # Sintered NdFeB reversible remanence TCR (K^-1)
        t_mag = max(-40.0, min(float(magnet_temp_c), 250.0))
        return max(0.5, min(1.15, 1.0 + alpha_br * (t_mag - 25.0)))

    def torque_at_rms_current_nm(
        self, i_rms_a: float, magnet_temp_c: float | None = None
    ) -> float:
        """Static torque at RMS phase current, anchored to the rated holding torque."""
        import math

        flux_scale = self.magnet_flux_retention(magnet_temp_c)
        if self.torque_saturation_current_a is not None:
            scale = self.torque_saturation_current_a
            return (
                self.holding_torque_nm
                * flux_scale
                * (math.tanh(max(i_rms_a, 0.0) / scale) / math.tanh(self.rated_current_a / scale))
            )
        ratio = max(i_rms_a, 0.0) / max(self.rated_current_a, 0.1)
        if ratio <= 1.0:
            return self.holding_torque_nm * flux_scale * ratio
        sat = 1.8
        return self.holding_torque_nm * flux_scale * (1.0 + math.tanh(sat * (ratio - 1.0)) / sat)

    @property
    def effective_holding_torque_nm(self) -> float:
        """Static holding torque at the configured run current."""
        return self.torque_at_rms_current_nm(self.run_current_a)

    def _phase_constants(self) -> tuple[float, float]:
        """Return consistent per-phase peak back-EMF constant Ke_ph_pk (V_pk/(rad/s)) and peak current I_pk (A).

        - 2-phase hybrid stepper: T_hold = sqrt(2) * Ke_ph_pk * I_rated_rms -> Ke_ph_pk = T / (sqrt(2) * I).
        - 3-phase Y-connected sinusoidal PMSM/BLDC servo: P = T * w = (3/2) * E_ph_pk * I_ph_pk
          with I_ph_pk = sqrt(2) * I_rms -> Ke_ph_pk = (sqrt(2) / 3) * (T / I_rms).
        """
        import math

        i_rated = max(self.rated_current_a, 0.1)
        if self.motor_phases == 3:
            k_e_phase = (math.sqrt(2.0) / 3.0) * (self.holding_torque_nm / i_rated)
        else:
            k_e_phase = self.holding_torque_nm / (math.sqrt(2.0) * i_rated)
        i_pk = math.sqrt(2.0) * self.run_current_a
        return k_e_phase, i_pk

    def _effective_phase_bus_v(self, bus_utilization: float = 0.90) -> float:
        """Maximum peak phase voltage (V_pk) from DC bus (dual H-bridge for 2-ph; SVPWM Vdc/sqrt(3) for 3-ph)."""
        import math

        if self.motor_phases == 3:
            return max((bus_utilization * self.supply_voltage_v) / math.sqrt(3.0), 1.0)
        return max(bus_utilization * self.supply_voltage_v, 1.0)

    def resistance_at_temp_ohm(self, winding_temp_c: float | None = None) -> float:
        """Phase winding resistance R(T_w) in Ohms including copper TCR (+0.3854%/K from 25°C).

        When ``winding_temp_c`` is ``None``, returns the 25°C datasheet ``phase_resistance_ohm``.
        """
        r_25 = float(self.phase_resistance_ohm)
        if winding_temp_c is None:
            return r_25
        alpha_cu = 0.003854  # Copper TCR referenced to 25°C (0.00393 / (1 + 5*0.00393))
        t_w = max(-40.0, min(float(winding_temp_c), 300.0))
        return max(r_25 * (1.0 + alpha_cu * (t_w - 25.0)), 0.01)

    def dynamic_voltage_efficiency(
        self,
        rpm: float = 250.0,
        bus_utilization: float = 0.90,
        winding_temp_c: float | None = None,
        magnet_temp_c: float | None = None,
    ) -> float:
        """Smooth back-EMF + inductive current-tracking efficiency eta_V in (0, 1] for EM stiffness & damping."""
        import math

        l_h = self.inductance_mh * 1e-3
        omega_mech = max(rpm, 10.0) * (2.0 * math.pi / 60.0)
        k_e, i_pk = self._phase_constants()
        k_e *= self.magnet_flux_retention(magnet_temp_c)
        r_ohm = self.resistance_at_temp_ohm(winding_temp_c)
        v_bemf = k_e * omega_mech
        v_inductive = omega_mech * self.pole_pairs * l_h * i_pk
        v_res = i_pk * r_ohm
        v_bus_eff = self._effective_phase_bus_v(bus_utilization)
        v_headroom = max(v_bus_eff - v_res, 1.0)
        return 1.0 / math.sqrt(
            1.0 + ((v_res + v_bemf) / v_bus_eff) ** 2 + (v_inductive / v_headroom) ** 2
        )

    def pullout_torque_efficiency(
        self,
        rpm: float = 250.0,
        bus_utilization: float = 0.90,
        winding_temp_c: float | None = None,
        magnet_temp_c: float | None = None,
    ) -> float:
        """Piecewise phasor voltage-limited pull-out torque ratio in [0, 1].

        Constant torque (1.0) up to corner speed where |(R(T_w) + j*w_e*L)*I_pk + E| <= V_bus_eff;
        above corner speed solves (R(T_w)*I_q + E)^2 + (w_e*L*I_q)^2 = V_bus_eff^2 for I_q / I_pk.
        """
        import math

        k_e, i_pk = self._phase_constants()
        k_e *= self.magnet_flux_retention(magnet_temp_c)
        omega_mech = max(rpm, 0.0) * (2.0 * math.pi / 60.0)
        v_bemf = k_e * omega_mech
        x_l = self.pole_pairs * omega_mech * (self.inductance_mh * 1e-3)
        r_ohm = self.resistance_at_temp_ohm(winding_temp_c)
        v_bus_eff = self._effective_phase_bus_v(bus_utilization)

        if math.hypot(r_ohm * i_pk + v_bemf, x_l * i_pk) <= v_bus_eff:
            return 1.0
        if v_bemf >= v_bus_eff:
            return 0.0

        z2 = r_ohm * r_ohm + x_l * x_l
        disc = (r_ohm * v_bemf) ** 2 + z2 * (v_bus_eff * v_bus_eff - v_bemf * v_bemf)
        i_q = (-r_ohm * v_bemf + math.sqrt(max(0.0, disc))) / max(z2, 1e-12)
        return max(0.0, min(1.0, i_q / max(i_pk, 1e-9)))

    def torsional_stiffness_nm_per_rad(
        self,
        rpm: float = 250.0,
        winding_temp_c: float | None = None,
        magnet_temp_c: float | None = None,
    ) -> float:
        """Electromagnetic torsional stiffness k_theta = p * T_hold(I, T_mag) * min(eta_V, eta_pullout) (N·m/rad).

        Bounding by ``pullout_torque_efficiency`` keeps low/mid-speed stiffness unchanged while
        ensuring stiffness drops cleanly to zero past back-EMF voltage collapse.
        """
        eta_v = self.dynamic_voltage_efficiency(
            rpm, winding_temp_c=winding_temp_c, magnet_temp_c=magnet_temp_c
        )
        eta_pullout = self.pullout_torque_efficiency(
            rpm, winding_temp_c=winding_temp_c, magnet_temp_c=magnet_temp_c
        )
        return (
            self.pole_pairs
            * self.torque_at_rms_current_nm(self.run_current_a, magnet_temp_c=magnet_temp_c)
            * min(eta_v, eta_pullout)
        )

    def rms_current_for_torque_a(self, torque_nm: float) -> float:
        """RMS phase current (A) that makes ``torque_nm``: the inverse of ``torque_at_rms_current_nm``.

        The default law is linear below rated current and saturates above it. With a measured
        saturation scale, invert the normalized tanh across the full range. Unreachable torque returns +inf.
        """
        import math

        t = max(float(torque_nm), 0.0)
        if self.torque_saturation_current_a is not None:
            if t == self.holding_torque_nm:
                return self.rated_current_a
            scale = self.torque_saturation_current_a
            fraction = (t / self.holding_torque_nm) * math.tanh(self.rated_current_a / scale)
            return scale * math.atanh(fraction) if fraction < 1.0 else math.inf
        i_rated = max(self.rated_current_a, 0.1)
        if t <= self.holding_torque_nm:
            return i_rated * t / self.holding_torque_nm
        sat = 1.8
        x = sat * (t / self.holding_torque_nm - 1.0)
        if x >= 1.0:
            return math.inf
        return i_rated * (1.0 + math.atanh(x) / sat)

    def copper_loss_w(self, i_rms_a: float) -> float:
        """25°C copper loss P = m * I_rms^2 * R (W; m=2 for hybrid steppers, m=3 for Y-connected 3-phase servos)."""
        return float(self.motor_phases) * (max(float(i_rms_a), 0.0) ** 2) * self.phase_resistance_ohm

    @property
    def power_dissipation_w(self) -> float:
        """Steady-state 2-phase 25°C copper heat at the configured run current, P = 2 * I_run^2 * R (W).

        This is the heat of a driver that holds ``run_current_a`` all the time (open-loop and
        closed-loop steppers). An FOC drive draws only the current the load needs: use
        ``printsim.kinematics.motor_heat`` for the drive-aware value.
        """
        return self.copper_loss_w(self.run_current_a)

    def estimated_winding_temp_c(
        self, ambient_temp_c: float = 25.0, heat_w: float | None = None
    ) -> float:
        """Self-consistent steady-state winding temperature including copper TCR (+0.3854%/K at 25°C).

        Solves T_w = T_amb + R_th * P_25 * (1 + alpha_cu * (T_w - 25)) in closed form. ``heat_w`` is
        the 25°C copper loss P_25; it defaults to ``power_dissipation_w`` (constant run current).
        """
        alpha_cu = 0.003854  # Copper TCR referenced to 25°C (0.00393 / (1 + 5*0.00393))
        p_25 = self.power_dissipation_w if heat_w is None else max(float(heat_w), 0.0)
        r_th_p = self.thermal_resistance_k_per_w * p_25
        denom = max(1.0 - r_th_p * alpha_cu, 0.15)
        t_w = (ambient_temp_c + r_th_p * (1.0 - 25.0 * alpha_cu)) / denom
        return max(ambient_temp_c, min(t_w, 300.0))


STEPPER_CATALOG: dict[str, dict] = {
    "excit3d_max": {
        "preset_id": "excit3d_max",
        "name": "Excit3D Max Motor (48mm 1.8° 4.0A 0.6mH Class H)",
        "holding_torque_nm": 0.56,
        "rated_current_a": 4.0,
        "run_current_a": 3.5,
        "phase_resistance_ohm": 0.45,
        "inductance_mh": 0.6,
        "rotor_inertia_kg_m2": 8.2e-6,
        "motor_mass_g": 370.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "H",
        "has_encoder": False,
        "unit_cost_usd": 35.0,
    },
    "isik_ouroboros": {
        "preset_id": "isik_ouroboros",
        "name": "Isik's Tech Ouroboros (48mm 1.8° 1000 PPR Encoder)",
        "holding_torque_nm": 0.55,
        "rated_current_a": 2.5,
        "run_current_a": 1.8,
        "phase_resistance_ohm": 1.2,
        "inductance_mh": 1.6,
        "rotor_inertia_kg_m2": 8.2e-6,
        "motor_mass_g": 375.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "B",
        "has_encoder": True,
        "unit_cost_usd": 39.0,
    },
    "wd_drive_stp_42_47_60": {
        "preset_id": "wd_drive_stp_42_47_60",
        "name": "WD DRIVE STP-42-47-60 (47mm 1.8° 20kHz FOC CANopen/Klipper, 14-bit Enc)",
        "holding_torque_nm": 0.60,
        "rated_current_a": 2.5,
        "run_current_a": 2.0,
        "phase_resistance_ohm": 0.9,
        "inductance_mh": 1.6,
        "rotor_inertia_kg_m2": 7.2e-6,
        "motor_mass_g": 350.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 47.4,
        "insulation_class": "B",
        "has_encoder": True,
        "unit_cost_usd": 65.0,
    },
    "nanotec_sc4118l1804_eno05k": {
        "preset_id": "nanotec_sc4118l1804_eno05k",
        "name": "Nanotec SC4118L1804-ENO05K (48.5mm 1.8° 4000 CPR Optical Encoder)",
        "holding_torque_nm": 0.50,
        "rated_current_a": 1.8,
        "run_current_a": 1.5,
        "phase_resistance_ohm": 1.75,
        "inductance_mh": 3.3,
        "rotor_inertia_kg_m2": 8.2e-6,
        "motor_mass_g": 340.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 48.5,
        "insulation_class": "B",
        "has_encoder": True,
        "unit_cost_usd": 95.0,
    },
    "ldo_2504ac": {
        "preset_id": "ldo_2504ac",
        "name": "LDO 42STH48-2504AC (48mm 1.8° Speedy Power)",
        "holding_torque_nm": 0.55,
        "rated_current_a": 2.5,
        "run_current_a": 1.2,
        "phase_resistance_ohm": 1.2,
        "inductance_mh": 1.5,
        "rotor_inertia_kg_m2": 8.45e-6,
        "motor_mass_g": 350.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 22.0,
    },
    "ldo_2504ah": {
        "preset_id": "ldo_2504ah",
        "name": "LDO 42STH48-2504AH (48mm 1.8° High-Temp 180°C)",
        "holding_torque_nm": 0.55,
        "rated_current_a": 2.5,
        "run_current_a": 2.0,
        "phase_resistance_ohm": 1.2,
        "inductance_mh": 1.5,
        "rotor_inertia_kg_m2": 8.45e-6,
        "motor_mass_g": 350.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "H",
        "has_encoder": False,
        "unit_cost_usd": 26.0,
    },
    "ldo_2504ah_s45r": {
        "preset_id": "ldo_2504ah_s45r",
        "name": "Monolith LDO 42STH48-2504AH-S45R (45mm Round Shaft, 2m Cable)",
        "holding_torque_nm": 0.55,
        "rated_current_a": 2.5,
        "run_current_a": 2.0,
        "phase_resistance_ohm": 1.2,
        "inductance_mh": 1.5,
        "rotor_inertia_kg_m2": 8.45e-6,
        "motor_mass_g": 372.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "H",
        "has_encoder": False,
        "unit_cost_usd": 29.0,
    },
    "ldo_2504ah_s80": {
        "preset_id": "ldo_2504ah_s80",
        "name": "Monolith Zero LDO 42STH48-2504AH-S80 (80mm Shaft)",
        "holding_torque_nm": 0.55,
        "rated_current_a": 2.5,
        "run_current_a": 1.8,
        "phase_resistance_ohm": 1.2,
        "inductance_mh": 1.5,
        "rotor_inertia_kg_m2": 8.45e-6,
        "motor_mass_g": 385.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "H",
        "has_encoder": False,
        "unit_cost_usd": 31.0,
    },
    "ldo_2804ah": {
        "preset_id": "ldo_2804ah",
        "name": "LDO 42STH48-2804AH (48mm 1.8° Super Power 0.6mH)",
        "holding_torque_nm": 0.42,
        "rated_current_a": 2.8,
        "run_current_a": 2.0,
        "phase_resistance_ohm": 0.7,
        "inductance_mh": 0.6,
        "rotor_inertia_kg_m2": 8.45e-6,
        "motor_mass_g": 350.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "H",
        "has_encoder": False,
        "unit_cost_usd": 28.0,
    },
    "ldo_2804ac": {
        # VzBot 330 BOM "Stepper X/Y Option 1: LDO Super Motor 42STH48 2804AC-R" (48 V + external
        # TMC5160). No public AC-suffix datasheet: winding (2.8 A, 0.7 ohm, 0.6 mH, 0.42 N*m) is the
        # documented 2804AH Super Power winding; the AC suffix is the standard Class B insulation build.
        "preset_id": "ldo_2804ac",
        "name": "LDO 42STH48-2804AC-R (48mm 1.8° Super Power 0.6mH, Class B)",
        "holding_torque_nm": 0.42,
        "rated_current_a": 2.8,
        "run_current_a": 1.9,
        "phase_resistance_ohm": 0.7,
        "inductance_mh": 0.6,
        "rotor_inertia_kg_m2": 8.45e-6,
        "motor_mass_g": 350.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 26.0,
    },
    "kraken_motor_v2": {
        "preset_id": "kraken_motor_v2",
        "name": "Kraken Motor V2 (60mm 1.8° 3.0A 1.6mH High-Speed)",
        "holding_torque_nm": 0.80,
        "rated_current_a": 3.0,
        "run_current_a": 2.4,
        "phase_resistance_ohm": 1.0,
        "inductance_mh": 1.6,
        "rotor_inertia_kg_m2": 10.0e-6,
        "motor_mass_g": 500.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 60.0,
        "insulation_class": "H",
        "has_encoder": False,
        "unit_cost_usd": 32.0,
    },
    "ldo_60_3004": {
        "preset_id": "ldo_60_3004",
        "name": "LDO 42STH60-3004AC (60mm 1.8° 3.0A High-Torque)",
        "holding_torque_nm": 0.90,
        "rated_current_a": 3.0,
        "run_current_a": 2.2,
        "phase_resistance_ohm": 1.1,
        "inductance_mh": 2.3,
        "rotor_inertia_kg_m2": 10.2e-6,
        "motor_mass_g": 500.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 60.0,
        "insulation_class": "H",
        "has_encoder": False,
        "unit_cost_usd": 30.0,
    },
    "ldo_60_2004ah": {
        "preset_id": "ldo_60_2004ah",
        "name": "LDO 42STH60-2004AH (60mm 1.8° 2.0A High-Temp)",
        "holding_torque_nm": 0.83,
        "rated_current_a": 2.0,
        "run_current_a": 1.6,
        "phase_resistance_ohm": 2.0,
        "inductance_mh": 3.3,
        "rotor_inertia_kg_m2": 10.2e-6,
        "motor_mass_g": 500.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 60.0,
        "insulation_class": "H",
        "has_encoder": False,
        "unit_cost_usd": 27.0,
    },
    "ldo_09deg_2504": {
        "preset_id": "ldo_09deg_2504",
        "name": "LDO 42STH48-2504MAC (48mm 0.9° 2× Magnetic Stiffness)",
        "holding_torque_nm": 0.45,
        "rated_current_a": 2.5,
        "run_current_a": 1.6,
        "phase_resistance_ohm": 1.2,
        "inductance_mh": 1.5,
        "rotor_inertia_kg_m2": 8.5e-6,
        "motor_mass_g": 340.0,
        "steps_per_rev": 400,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 25.0,
    },
    "ldo_09deg_2004mah": {
        "preset_id": "ldo_09deg_2004mah",
        "name": "LDO 42STH48-2004MAH(VRN) (48mm 0.9° 2.0A 1.45Ω 2.0mH Class H)",
        "holding_torque_nm": 0.40,
        "rated_current_a": 2.0,
        "run_current_a": 1.4,
        "phase_resistance_ohm": 1.45,
        "inductance_mh": 2.0,
        "rotor_inertia_kg_m2": 7.1e-6,
        "motor_mass_g": 350.0,
        "steps_per_rev": 400,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "H",
        "has_encoder": False,
        "unit_cost_usd": 24.0,
    },
    "moons_09deg_ha2p4200": {
        "preset_id": "moons_09deg_ha2p4200",
        "name": "MOONS' MS17HA2P4200 (40mm 0.9° 2.0A 1.05Ω 2.8mH)",
        "holding_torque_nm": 0.39,
        "rated_current_a": 2.0,
        "run_current_a": 1.4,
        "phase_resistance_ohm": 1.05,
        "inductance_mh": 2.8,
        "rotor_inertia_kg_m2": 5.7e-6,
        "motor_mass_g": 280.0,
        "steps_per_rev": 400,
        "nema_size": 17,
        "body_length_mm": 39.8,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 22.0,
    },
    "leadshine_42cm06": {
        "preset_id": "leadshine_42cm06",
        "name": "Leadshine 42CM06 (47mm 1.8° 0.60 N·m Low-R)",
        "holding_torque_nm": 0.60,
        "rated_current_a": 2.5,
        "run_current_a": 2.0,
        "phase_resistance_ohm": 0.9,
        "inductance_mh": 1.6,
        "rotor_inertia_kg_m2": 7.2e-6,
        "motor_mass_g": 350.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 47.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 24.0,
    },
    "moons_420i": {
        "preset_id": "moons_420i",
        "name": "MOONS' MS17HD6P420I (48mm 1.8° Voron Standard)",
        "holding_torque_nm": 0.67,
        "rated_current_a": 2.0,
        "run_current_a": 1.2,
        "phase_resistance_ohm": 1.3,
        "inductance_mh": 2.7,
        "rotor_inertia_kg_m2": 8.2e-6,
        "motor_mass_g": 360.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 48.3,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 23.0,
    },
    "stepperonline_2504s": {
        "preset_id": "stepperonline_2504s",
        "name": "STEPPERONLINE 17HS19-2504S (48mm 1.8° 2.5A 1.75mH)",
        "holding_torque_nm": 0.60,
        "rated_current_a": 2.5,
        "run_current_a": 1.8,
        "phase_resistance_ohm": 1.1,
        "inductance_mh": 1.75,
        "rotor_inertia_kg_m2": 6.8e-6,
        "motor_mass_g": 390.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 17.0,
    },
    "stepperonline_2004": {
        "preset_id": "stepperonline_2004",
        "name": "STEPPERONLINE 17HS19-2004S1 (48mm 1.8° Budget)",
        "holding_torque_nm": 0.59,
        "rated_current_a": 2.0,
        "run_current_a": 1.0,
        "phase_resistance_ohm": 1.4,
        "inductance_mh": 3.0,
        "rotor_inertia_kg_m2": 8.2e-6,
        "motor_mass_g": 390.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 14.0,
    },
    "stepperonline_09deg_2004": {
        "preset_id": "stepperonline_09deg_2004",
        "name": "STEPPERONLINE 17HM19-2004S (48mm 0.9° Budget)",
        "holding_torque_nm": 0.46,
        "rated_current_a": 2.0,
        "run_current_a": 1.4,
        "phase_resistance_ohm": 1.45,
        "inductance_mh": 4.0,
        "rotor_inertia_kg_m2": 8.2e-6,
        "motor_mass_g": 390.0,
        "steps_per_rev": 400,
        "nema_size": 17,
        "body_length_mm": 48.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 19.0,
    },
    "ldo_40_1684ac": {
        "preset_id": "ldo_40_1684ac",
        "name": "LDO 42STH40-1684AC (40mm 1.8° Compact)",
        "holding_torque_nm": 0.45,
        "rated_current_a": 1.68,
        "run_current_a": 1.0,
        "phase_resistance_ohm": 1.65,
        "inductance_mh": 3.6,
        "rotor_inertia_kg_m2": 5.3e-6,
        "motor_mass_g": 280.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 40.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 18.0,
    },
    "ldo_57_2804mac": {
        "preset_id": "ldo_57_2804mac",
        "name": "LDO 57STH41-2804MAC (NEMA 23 41mm 0.9° HevORT)",
        "holding_torque_nm": 0.60,
        "rated_current_a": 2.8,
        "run_current_a": 2.2,
        "phase_resistance_ohm": 0.7,
        "inductance_mh": 1.4,
        "rotor_inertia_kg_m2": 12.0e-6,
        "motor_mass_g": 420.0,
        "steps_per_rev": 400,
        "nema_size": 23,
        "body_length_mm": 41.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 38.0,
    },
    "stepperonline_23hs22_2804": {
        "preset_id": "stepperonline_23hs22_2804",
        "name": "STEPPERONLINE 23HS22-2804S (NEMA 23 56mm 1.8° 1.26 N·m)",
        "holding_torque_nm": 1.26,
        "rated_current_a": 2.8,
        "run_current_a": 2.4,
        "phase_resistance_ohm": 0.9,
        "inductance_mh": 2.5,
        "rotor_inertia_kg_m2": 30.0e-6,
        "motor_mass_g": 700.0,
        "steps_per_rev": 200,
        "nema_size": 23,
        "body_length_mm": 56.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 29.0,
    },
    "stepperonline_17hs08_1004s": {
        "preset_id": "stepperonline_17hs08_1004s",
        "name": "STEPPERONLINE 17HS08-1004S (NEMA 17 20mm Pancake, 140g)",
        "holding_torque_nm": 0.16,
        "rated_current_a": 1.0,
        "run_current_a": 0.85,
        "phase_resistance_ohm": 3.5,
        "inductance_mh": 4.5,
        "rotor_inertia_kg_m2": 2.2e-6,
        "motor_mass_g": 140.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 20.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 12.0,
    },
    "ldo_42sth25_1404mac": {
        "preset_id": "ldo_42sth25_1404mac",
        "name": "LDO 42STH25-1404MAC (NEMA 17 25mm Slim 0.9°, 150g)",
        "holding_torque_nm": 0.18,
        "rated_current_a": 1.4,
        "run_current_a": 1.1,
        "phase_resistance_ohm": 2.4,
        "inductance_mh": 5.5,
        "rotor_inertia_kg_m2": 2.0e-6,
        "motor_mass_g": 150.0,
        "steps_per_rev": 400,
        "nema_size": 17,
        "body_length_mm": 25.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 22.0,
    },
    "stepperonline_17hs13_1504s": {
        "preset_id": "stepperonline_17hs13_1504s",
        "name": "STEPPERONLINE 17HS13-1504S (NEMA 17 33mm Low-L 1.6mH, 220g)",
        "holding_torque_nm": 0.23,
        "rated_current_a": 1.5,
        "run_current_a": 1.3,
        "phase_resistance_ohm": 1.1,
        "inductance_mh": 1.6,
        "rotor_inertia_kg_m2": 3.5e-6,
        "motor_mass_g": 220.0,
        "steps_per_rev": 200,
        "nema_size": 17,
        "body_length_mm": 33.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 14.0,
    },
    "moons_ms14hs5p4150": {
        "preset_id": "moons_ms14hs5p4150",
        "name": "MOONS' MS14HS5P4150 (NEMA 14 55mm 0.40 N·m, 240g)",
        "holding_torque_nm": 0.40,
        "rated_current_a": 1.5,
        "run_current_a": 1.2,
        "phase_resistance_ohm": 2.2,
        "inductance_mh": 3.6,
        "rotor_inertia_kg_m2": 3.5e-6,
        "motor_mass_g": 240.0,
        "steps_per_rev": 200,
        "nema_size": 14,
        "body_length_mm": 55.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 24.0,
    },
    "ldo_35sth52_1504ah": {
        "preset_id": "ldo_35sth52_1504ah",
        "name": "LDO 35STH52-1504AH (NEMA 14 52mm Class H 180°C, 290g)",
        "holding_torque_nm": 0.37,
        "rated_current_a": 1.5,
        "run_current_a": 1.2,
        "phase_resistance_ohm": 2.8,
        "inductance_mh": 3.8,
        "rotor_inertia_kg_m2": 5.18e-6,
        "motor_mass_g": 290.0,
        "steps_per_rev": 200,
        "nema_size": 14,
        "body_length_mm": 52.0,
        "insulation_class": "H",
        "has_encoder": False,
        "unit_cost_usd": 25.0,
    },
    "jmc_ihsv57_180w": {
        "preset_id": "jmc_ihsv57_180w",
        "name": "JMC iHSV57-30-18-36 (180W Integrated NEMA 23 Servo, 1.71 N·m peak)",
        "holding_torque_nm": 1.71,
        "rated_current_a": 7.5,
        "run_current_a": 5.5,
        "phase_resistance_ohm": 0.265,
        "inductance_mh": 0.29,
        "rotor_inertia_kg_m2": 30.0e-6,
        "motor_mass_g": 1600.0,
        "steps_per_rev": 200,
        "pole_pairs_override": 4,
        "motor_phases": 3,
        "default_supply_voltage_v": 48.0,
        "nema_size": 23,
        "body_length_mm": 116.0,
        "insulation_class": "B",
        "has_encoder": True,
        "unit_cost_usd": 115.0,
    },
    "leadshine_elvm4010_48v_servo": {
        "preset_id": "leadshine_elvm4010_48v_servo",
        "name": "Leadshine ELVM4010V48FH (100W 40mm 48V BLDC Servo, 0.96 N·m peak, 62 g·cm²)",
        "holding_torque_nm": 0.96,
        "rated_current_a": 15.2,
        "run_current_a": 12.0,
        "phase_resistance_ohm": 0.275,
        "inductance_mh": 0.165,
        "rotor_inertia_kg_m2": 6.2e-6,
        "motor_mass_g": 460.0,
        "steps_per_rev": 200,
        "pole_pairs_override": 5,
        "motor_phases": 3,
        "default_supply_voltage_v": 48.0,
        "nema_size": 17,
        "body_length_mm": 99.0,
        "insulation_class": "F",
        "has_encoder": True,
        "unit_cost_usd": 145.0,
    },
    "delta_ecma_100w_ac_servo": {
        "preset_id": "delta_ecma_100w_ac_servo",
        "name": "Delta ECMA-C20401RS (100W 40mm AC Servo, 0.96 N·m peak, 37 g·cm², 5000 RPM)",
        "holding_torque_nm": 0.96,
        "rated_current_a": 2.7,
        "run_current_a": 2.7,
        "phase_resistance_ohm": 4.65,
        "inductance_mh": 12.0,
        "rotor_inertia_kg_m2": 3.7e-6,
        "motor_mass_g": 500.0,
        "steps_per_rev": 200,
        "pole_pairs_override": 5,
        "motor_phases": 3,
        "default_supply_voltage_v": 310.0,
        "nema_size": 17,
        "body_length_mm": 101.0,
        "insulation_class": "F",
        "has_encoder": True,
        "unit_cost_usd": 185.0,
    },
    "delta_ecma_400w_ac_servo": {
        "preset_id": "delta_ecma_400w_ac_servo",
        "name": "Delta ECMA-C20604RS (400W 60mm AC Servo, 3.82 N·m peak, 5000 RPM)",
        "holding_torque_nm": 3.82,
        "rated_current_a": 7.8,
        "run_current_a": 7.8,
        "phase_resistance_ohm": 0.775,
        "inductance_mh": 3.355,
        "rotor_inertia_kg_m2": 27.7e-6,
        "motor_mass_g": 1600.0,
        "steps_per_rev": 200,
        "pole_pairs_override": 5,
        "motor_phases": 3,
        "default_supply_voltage_v": 310.0,
        "nema_size": 24,
        "body_length_mm": 130.6,
        "insulation_class": "F",
        "has_encoder": True,
        "unit_cost_usd": 320.0,
    },
    "stepperonline_23hs30_2804s": {
        "preset_id": "stepperonline_23hs30_2804s",
        "name": "STEPPERONLINE 23HS30-2804S (NEMA 23 76mm 1.9 N·m, 1100g)",
        "holding_torque_nm": 1.9,
        "rated_current_a": 2.8,
        "run_current_a": 2.4,
        "phase_resistance_ohm": 1.13,
        "inductance_mh": 5.4,
        "rotor_inertia_kg_m2": 44.0e-6,
        "motor_mass_g": 1100.0,
        "steps_per_rev": 200,
        "nema_size": 23,
        "body_length_mm": 76.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 34.0,
    },
    "stepperonline_23hs45_4204s": {
        "preset_id": "stepperonline_23hs45_4204s",
        "name": "STEPPERONLINE 23HS45-4204S (NEMA 23 113mm 3.0 N·m, 1600g)",
        "holding_torque_nm": 3.0,
        "rated_current_a": 4.2,
        "run_current_a": 3.6,
        "phase_resistance_ohm": 0.88,
        "inductance_mh": 3.4,
        "rotor_inertia_kg_m2": 80.0e-6,
        "motor_mass_g": 1600.0,
        "steps_per_rev": 200,
        "nema_size": 23,
        "body_length_mm": 113.0,
        "insulation_class": "B",
        "has_encoder": False,
        "unit_cost_usd": 49.0,
    },
}
_hydrate_stepper_catalog(STEPPER_CATALOG)
for _motor_id, _motor_entry in STEPPER_CATALOG.items():
    _motor_price = retail_price_catalog().get(f"motor/{_motor_id}")
    if _motor_price is not None and _motor_price.complete:
        _motor_entry["unit_cost_usd"] = _motor_price.unit_cost_usd
_hydrate_z_drive_catalog(Z_DRIVE_MECHANISM_CATALOG)
_hydrate_bed_mount_catalog(BED_MOUNT_CATALOG)


class KinematicsSpec(BaseModel):
    """Motion limits, build volume, motors, and input shaping."""

    build_volume_mm: tuple[float, float, float] = (300.0, 300.0, 300.0)
    max_velocity_mm_s: float = Field(450.0, gt=0)
    max_accel_mm_s2: float = Field(8000.0, gt=0)
    max_z_velocity_mm_s: float = Field(25.0, gt=0)
    max_z_accel_mm_s2: float = Field(300.0, gt=0)
    square_corner_velocity_mm_s: float = Field(5.0, gt=0)
    max_jerk_mm_s3: float = Field(
        0.0,
        ge=0.0,
        allow_inf_nan=False,
        description="Kalico 7-segment finite-jerk S-curve limit (mm/s^3; 0.0 disables = stock trapezoidal)",
    )
    corner_spline_tolerance_mm: float = Field(
        0.0,
        ge=0.0,
        le=0.5,
        allow_inf_nan=False,
        description="Kalico C^2 tolerance-bounded 2-cubic corner-spline geometric deviation cap (mm; 0.0 disables)",
    )
    input_shaper: InputShaperType = "auto"
    shaper_firmware: ShaperFirmwareType = "klipper"
    shaketune_test_max_freq_hz: float | None = Field(
        None, gt=5.0, le=200.0, allow_inf_nan=False,
        description="Enable a Shake&Tune replay with this excitation end frequency (Hz). "
        "Fit the shaper using the damping read from the axis spectrum. Synthetic acquisition covers up to 200 Hz.",
    )
    shaketune_fix_damping_bugs: bool = Field(
        False,
        description="When Shake&Tune replay is active, apply corrected damping math instead of replicating "
        "upstream Shake&Tune quirks: measure half-power width at peak/2 (fixing klippain-shaketune#147's "
        "peak/sqrt(2)) and shift Klipper's robustness test damping band (-0.025, 0, +0.05) onto the measured "
        "damping ratio.",
    )
    shaper_accel_per_hz_mm_s2: float | None = Field(
        None, gt=0.0, allow_inf_nan=False,
        description="Configured resonance-test acceleration amplitude per Hz (mm/s²/Hz). "
        "The belt response uses the fundamental of the alternating acceleration pulses. "
        "Omit for the nominal shaker used with unknown test settings.",
    )
    shaper_pulse_only: bool = Field(
        False, description="The resonance test had no slow sweeping motion (Klipper sweeping_period = 0). "
        "With a known acceleration per Hz, this determines the command RMS speed.",
    )
    shaper_axis_rms_velocity_mm_s: float | None = Field(
        None, ge=0.0, allow_inf_nan=False,
        description="RMS Cartesian speed of the pure-axis resonance command, including slow sweep if present. "
        "Defaults to the pulse-only triangular velocity RMS when available, otherwise the nominal print-speed estimate.",
    )
    # [resonance_tester] max_smoothing (Klipper and Kalico; SHAPER_CALIBRATE MAX_SMOOTHING=), mm.
    # None: no limit, the firmware default. Set: each shaper's fit stops at the first frequency (walking
    # down from the top) whose smoothing exceeds it and takes the least-vibration one above it.
    shaper_max_smoothing_mm: float | None = Field(None, ge=0.05)
    # Definition of EI / 2HUMP_EI / 3HUMP_EI the firmware build ran (see ``ShaperEiDefsType``).
    shaper_ei_defs: ShaperEiDefsType = "auto"
    drive_type: DriveType = "open_loop_stepper"
    # FOC cascade bandwidths (rigid-body: velocity P = omega_v x rotor + load inertia, as the TMC4671
    # auto-tune sizes it). Velocity 450 Hz: andrewmcgr/tmc-4671's `velocity_bandwidth` default, the
    # driver Kalico vendors. Position 25 Hz: the bandwidth Kalico's firmware-in-the-loop simulator uses
    # (the driver's own default is 100 Hz). See `fea/mechatronics.py` FOC_DEFAULT_*.
    servo_vel_bw_hz: float = Field(450.0, ge=20.0, le=500.0)
    servo_pos_bw_hz: float = Field(25.0, ge=5.0, le=150.0)
    servo_vel_integrator: bool = Field(
        False,
        description=(
            "Include TMC4671 SIMC velocity-loop integrator (omega_i = omega_v / 4) in coupled FOC "
            "state-space & Bode margin checks (default False matches AWD Follower / Kalico FIL)."
        ),
    )
    notch_filter_hz: float | None = Field(None, ge=15.0, le=300.0)
    lpv_workspace_scheduling: bool = False
    awd_sync_mode: AwdSyncMode = "none"
    awd_equalizer_bw_hz: float = Field(2.0, ge=0.5, le=15.0)
    notch_depth_db: float = Field(12.0, ge=3.0, le=30.0)
    notch_q: float = Field(1.75, ge=0.5, le=8.0)
    pin_rotor_ff: bool = False
    toolhead_imu_active_damping: bool = False
    mode_space_torque_ff: bool = False
    # Kalico belt-stretch compensation: inputs of the usable-acceleration figures
    # (`fea/kalico_usable_accel.py`). They do not change the stock recommendation.
    belt_freq_map: bool = Field(
        False,
        description="Kalico [belt_frequency_map] present: smooth_flatness's stretch term follows the mapped belt frequency",
    )
    belt_freq_map_residual_spread_pct: float = Field(
        3.0,
        ge=0.0,
        le=50.0,
        description="Belt-frequency error the map leaves (+/- %, Kalico residual_spread x 100)",
    )
    belt_freq_bed_spread: BeltFreqBedSpreadSource = Field(
        "workspace",
        description=(
            "Belt-frequency error of an unmapped bed: 'workspace' PrintSim's workspace frequency map for the axis "
            "(belt_freq_bed_spread_pct when the map is not computed), 'belt_span' PrintSim's 11x11 drive-stiffness "
            "belt-span spread (computed lazily only when selected), 'fixed' belt_freq_bed_spread_pct, 'larger' "
            "the larger of workspace and fixed. The figures at Kalico's default +/-5% are always reported beside them"
        ),
    )
    belt_freq_bed_spread_pct: float = Field(
        5.0,
        ge=0.0,
        le=50.0,
        description="Fixed belt-frequency spread of an unmapped bed (+/- %; Kalico default 5, was 12.3)",
    )
    smoother_window_belt_periods: float | Literal["auto"] = Field(
        "auto",
        description="smooth_flatness smoothing window in belt periods (0.30-1.50), or 'auto' for the best one",
    )
    foc_ff_source: FocFeedforwardSource = Field(
        "internal",
        description="FOC feedforward (Kalico ff_source): 'internal' (built into the MCU) or 'host_table'",
    )
    smoother_max_motor_accel_factor: float = Field(
        2.0,
        ge=1.0,
        le=10.0,
        description="Largest motor acceleration a smoothing window may ask for, as a multiple of the toolhead's",
    )
    xy_stepper: StepperSpec = Field(default_factory=StepperSpec)
    y_stepper: StepperSpec | None = Field(
        None,
        description="Optional independent Y-axis stepper motor for decoupled Cartesian architectures (Box Cartesian / Bedslinger); defaults to `xy_stepper` when None",
    )
    z_stepper: StepperSpec = Field(
        default_factory=lambda: StepperSpec(
            name="NEMA17-40mm Z", holding_torque_nm=0.45, motor_mass_g=280.0
        )
    )

    @property
    def effective_x_stepper(self) -> StepperSpec:
        """Primary / X-axis stepper motor."""
        return self.xy_stepper

    @property
    def effective_y_stepper(self) -> StepperSpec:
        """Y-axis stepper motor (uses `y_stepper` when set, else falls back to `xy_stepper`)."""
        return self.y_stepper if self.y_stepper is not None else self.xy_stepper
    # Delta-specific parameters (ignored for CoreXY/Cartesian)
    delta_arm_length_mm: float = Field(280.0, gt=50)
    delta_radius_mm: float = Field(145.0, gt=30)

    @field_validator("smoother_window_belt_periods", mode="before")
    @classmethod
    def _check_smoother_window(cls, value: Any) -> Any:
        """'auto', or a window Kalico accepts (smoother_window_x/_y: 0.30-1.50 belt periods)."""
        if isinstance(value, str) and value.strip().lower() == "auto":
            return "auto"
        window = float(value)
        if not 0.30 <= window <= 1.50:
            raise ValueError("smoother_window_belt_periods must be 'auto' or between 0.30 and 1.50 belt periods")
        return window


_HOTEND_PRESET_FIELDS = (
    "name",
    "mount_style",
    "structural_stiffness_n_per_mm",
    "mass_g",
    "overall_length_mm",
    "melt_zone_length_mm",
    "heater_power_w",
    "block_material",
    "block_mass_g",
    "nozzle_material",
    "nozzle_style",
    "melt_channel_geometry",
    "heater_type",
    "silicone_sock",
    "thermal_compound",
    "heatbreak_material",
    "heatbreak_wall_mm",
    "heatbreak_length_mm",
    "heatbreak_id_mm",
    "heatsink_thermal_resistance_k_w",
    "max_temp_c",
)


class HotendSpec(BaseModel):
    """Thermomechanical hotend & melt-zone specification."""

    preset_id: str | None = None
    mount_style: HotendMountStyleType = "dragon_4bolt_m25"
    structural_stiffness_n_per_mm: float = Field(450.0, ge=15.0, le=6000.0)
    mass_g: float = Field(
        45.0,
        ge=5.0,
        le=400.0,
        description="Assembled bare hotend weight (g) including heatsink, heatbreak, heater block, heater/thermistor, and nozzle",
    )
    overall_length_mm: float = Field(62.0, ge=30.0, le=120.0)
    name: str = "High-Flow Bi-Metal Hotend"
    heater_power_w: float = Field(60.0, gt=5)
    block_material: str = "copper_c110"
    block_mass_g: float = Field(14.0, gt=1)
    nozzle_material: str = "brass_c360"
    nozzle_diameter_mm: float = Field(0.4, gt=0.1, le=2.0)
    nozzle_type: NozzleInternalType = Field(
        "standard",
        description="Internal nozzle melt geometry: standard (single bore), cht (3-channel splitter), revo_hf (dome + 4-bore), or hf_core (generic high-flow split core)",
    )
    nozzle_style: NozzleStyleType = Field(
        "v6",
        description="Mechanical nozzle ecosystem & thread/body geometry (v6, volcano, revo, bambu, fin)",
    )
    melt_channel_geometry: MeltChannelGeometryType = Field(
        "straight_bore",
        description="Heater-block melt channel cross-section (straight_bore, hf3_cloverleaf, or flat_slot)",
    )
    heater_type: HeaterType = Field(
        "cartridge_20mm",
        description="Heater element architecture governing active axial heated length along the melt zone",
    )
    silicone_sock: SiliconeSockType = Field(
        "silicone_sock",
        description="Heater-block thermal insulation under part-cooling airflow (silicone_sock, ti_shield, or none)",
    )
    thermal_compound: ThermalCompoundType = Field(
        "boron_nitride",
        description="M6 nozzle-to-block thread interface compound (boron_nitride paste vs dry threads)",
    )
    nozzle_cone_half_angle_deg: float = Field(
        30.0, ge=15.0, le=60.0, description="Internal nozzle converging-cone half-angle beta (deg; 30 deg = 60 deg included)"
    )
    nozzle_land_length_mm: float | None = Field(
        default=None, gt=0.1, le=6.0, description="Capillary orifice land length L_land (mm); defaults to ~1.5*d_n (min 0.6 mm)"
    )
    melt_zone_length_mm: float = Field(16.0, gt=4.0, le=80.0)
    heatbreak_material: str = "titanium_grade5"
    heatbreak_length_mm: float = Field(12.0, gt=3.0)
    heatbreak_wall_mm: float = Field(0.25, gt=0.05)
    heatbreak_id_mm: float = Field(2.0, gt=1.5)
    heatsink_thermal_resistance_k_w: float = Field(
        3.2, gt=0.2, description="Heatsink-to-ambient thermal resistance with fan running (K/W)"
    )
    part_cooling_cfm: float = Field(8.5, ge=0.0, description="Part cooling fan airflow (CFM)")
    max_temp_c: float = Field(300.0, gt=180.0, le=550.0)
    ambient_temp_c: float = Field(25.0, ge=0.0, le=100.0)

    @model_validator(mode="before")
    @classmethod
    def _apply_hotend_preset_defaults(cls, data: Any) -> Any:
        if isinstance(data, dict):
            pid = data.get("preset_id")
            if isinstance(pid, str) and pid in HOTEND_CATALOG:
                preset = HOTEND_CATALOG[pid]
                merged = dict(data)
                for field_name in _HOTEND_PRESET_FIELDS:
                    if field_name not in merged or merged[field_name] is None:
                        if field_name in preset:
                            merged[field_name] = preset[field_name]
                return merged
        return data

    def __setattr__(self, name: str, value: Any) -> None:
        prev = self.__dict__.get("preset_id") if name == "preset_id" else None
        super().__setattr__(name, value)
        if name == "preset_id" and isinstance(value, str) and value in HOTEND_CATALOG and value != prev:
            preset = HOTEND_CATALOG[value]
            for field_name in _HOTEND_PRESET_FIELDS:
                if field_name in preset:
                    super().__setattr__(field_name, preset[field_name])


class ExtruderSpec(BaseModel):
    """Filament drive extruder specification."""

    preset_id: ExtruderPresetType = Field(
        "auto",
        description=(
            "Direct-drive extruder CAD & hardware preset: auto (resolves from toolhead preset), "
            "sherpa_mini, sherpa_micro, orbiter_v2, galileo_2_g2sa, vz_hextrudort_cnc, "
            "lgx_lite_v2, cw2_integrated, or bowden_remote"
        ),
    )
    type: Literal["direct_drive", "bowden"] = "direct_drive"
    gear_ratio: float = Field(5.0, gt=0.5)
    max_push_force_n: float = Field(55.0, gt=5.0)
    filament_diameter_mm: float = Field(1.75, gt=1.0)
    filament_path_length_mm: float = Field(
        50.0,
        gt=5.0,
        le=300.0,
        description=(
            "Solid filament length between the drive-gear nip and the heat break inlet (mm). "
            "For Bowden setups this is the guided length inside the hotend cold side, "
            "added to bowden_tube_length_mm."
        ),
    )
    bowden_tube_length_mm: float = Field(
        500.0, gt=20.0, le=2500.0, description="PTFE Bowden tube length (mm); used when type is bowden"
    )
    bowden_tube_id_mm: float = Field(
        2.0, gt=1.0, le=4.0, description="PTFE Bowden tube inner diameter (mm); used when type is bowden"
    )


# Direct-drive extruder + NEMA14 pancake stepper catalog (backed by PrintDB & baked GLBs under assets/hardware/extruders/)
EXTRUDER_CATALOG: dict[str, dict[str, Any]] = {
    "sherpa_mini": {
        "id": "sherpa_mini",
        "name": "Annex Sherpa Mini (LDO-36STH20)",
        "short_name": "Sherpa Mini",
        "asset_id": "sherpa_mini",
        "printdb_id": "components/extruders/annex-sherpa-mini",
        "motor_id": "components/motors/ldo-36sth20-1004ahg",
        "mass_g": 115.0,
        "gear_ratio": 5.0,
        "max_push_force_n": 60.0,
        "stepper_rear_face_local_mm": [6.0, 28.0, 22.0],
        "filament_inlet_local_mm": [0.0, -1.0, 37.5],
        "umbilical_tie_local_mm": [6.0, 33.0, 40.0],
        "notes": "Open-source BMG dual-gear direct-drive extruder with LDO-36STH20 20 mm NEMA14 pancake stepper (~115 g).",
    },
    "sherpa_micro": {
        "id": "sherpa_micro",
        "name": "Annex Sherpa Micro (LDO-36STH17)",
        "short_name": "Sherpa Micro",
        "asset_id": "sherpa_micro",
        "printdb_id": "components/extruders/annex-sherpa-micro",
        "motor_id": "components/motors/ldo-36sth17-1004ahg",
        "mass_g": 105.0,
        "gear_ratio": 5.0,
        "max_push_force_n": 55.0,
        "stepper_rear_face_local_mm": [5.5, 24.2, 19.5],
        "filament_inlet_local_mm": [0.0, -0.8, 33.5],
        "umbilical_tie_local_mm": [5.5, 29.2, 36.5],
        "notes": "Compact lower-profile Sherpa revision with LDO-36STH17 17 mm NEMA14 pancake (~105 g).",
    },
    "orbiter_v2": {
        "id": "orbiter_v2",
        "name": "LDO Orbiter v2.0 (7.5:1 Planetary)",
        "short_name": "Orbiter v2.0",
        "asset_id": "orbiter_v2",
        "printdb_id": "components/extruders/ldo-orbiter-v2-0",
        "motor_id": "components/motors/ldo-36sth20-1004ahg",
        "mass_g": 135.0,
        "gear_ratio": 7.5,
        "max_push_force_n": 92.0,
        "stepper_rear_face_local_mm": [4.0, 28.5, 22.0],
        "filament_inlet_local_mm": [-4.0, -2.0, 40.0],
        "umbilical_tie_local_mm": [4.0, 33.5, 40.0],
        "notes": "7.5:1 planetary drive with hardened 12 mm dual gears and LDO-36STH20 pancake (~135 g, 92 N push).",
    },
    "galileo_2_g2sa": {
        "id": "galileo_2_g2sa",
        "name": "Galileo 2 Standalone (G2SA 9:1)",
        "short_name": "Galileo 2 (G2SA)",
        "asset_id": "galileo_2_g2sa",
        "printdb_id": "components/extruders/galileo-2-g2sa",
        "motor_id": "components/motors/ldo-36sth20-1004ahg",
        "mass_g": 145.0,
        "gear_ratio": 9.0,
        "max_push_force_n": 85.0,
        "stepper_rear_face_local_mm": [0.0, 27.5, 24.0],
        "filament_inlet_local_mm": [0.0, -1.0, 52.5],
        "umbilical_tie_local_mm": [0.0, 32.5, 44.0],
        "notes": "9:1 planetary drive with 16 mm single filament gear and LDO-36STH20-9T motor (~145 g).",
    },
    "vz_hextrudort_cnc": {
        "id": "vz_hextrudort_cnc",
        "name": "VzBoT Vz-HextrudORT Low Plus CNC",
        "short_name": "Vz-HextrudORT CNC",
        "asset_id": "vz_hextrudort_cnc",
        "printdb_id": "components/extruders/vzbot-vz-hextrudort-low-plus-cnc",
        "motor_id": "components/motors/moons-cse14hra1l410a",
        "mass_g": 143.0,
        "gear_ratio": 6.0,
        "max_push_force_n": 80.0,
        "stepper_rear_face_local_mm": [6.5, 28.5, 21.0],
        "filament_inlet_local_mm": [0.0, -1.0, 35.5],
        "umbilical_tie_local_mm": [6.5, 33.5, 39.0],
        "notes": "All-metal CNC 6061-T6 dual-gear extruder with HRC55 helical gears & Moons NEMA14 (~143 g).",
    },
    "lgx_lite_v2": {
        "id": "lgx_lite_v2",
        "name": "Bondtech LGX Lite V2",
        "short_name": "LGX Lite V2",
        "asset_id": "lgx_lite_v2",
        "printdb_id": "components/extruders/bondtech-lgx-lite-v2",
        "motor_id": "components/motors/ldo-36sth20-1004ahg",
        "mass_g": 147.0,
        "gear_ratio": 9.58,
        "max_push_force_n": 34.3,
        "stepper_rear_face_local_mm": [0.0, 28.5, 21.0],
        "filament_inlet_local_mm": [0.0, -1.0, 40.0],
        "umbilical_tie_local_mm": [0.0, 33.5, 40.0],
        "notes": "Bondtech Large Gears eXtruder with 3-position tension lever & NEMA14 20 mm pancake (~147 g).",
    },
    "cw2_integrated": {
        "id": "cw2_integrated",
        "name": "Voron Clockwork 2 (Integrated)",
        "short_name": "Clockwork 2",
        "asset_id": None,
        "printdb_id": "components/extruders/voron-clockwork-2",
        "motor_id": "components/motors/ldo-36sth20-1004ahg",
        "mass_g": 140.0,
        "gear_ratio": 5.0,
        "max_push_force_n": 60.0,
        "stepper_rear_face_local_mm": [0.0, 13.3, 47.3],
        "filament_inlet_local_mm": [0.0, -28.9, 107.0],
        "umbilical_tie_local_mm": [0.0, 18.0, 74.0],
        "notes": "Clockwork 2 extruder integrated into the StealthBurner toolhead body.",
    },
    "monolith_worm_integrated": {
        "id": "monolith_worm_integrated",
        "name": "Monolith 37:2 Double-Start Worm (Integrated)",
        "short_name": "Monolith 37:2 Worm",
        "asset_id": None,
        "printdb_id": "components/extruders/monolith-37-1-worm-extruder",
        "motor_id": "components/motors/ldo-36sth20-1004ahg",
        "mass_g": 96.0,
        "gear_ratio": 18.5,
        "max_push_force_n": 72.0,
        "stepper_rear_face_local_mm": [0.0, -14.0, 22.0],
        "filament_inlet_local_mm": [0.0, -28.0, 44.0],
        "umbilical_tie_local_mm": [12.0, -16.0, 38.0],
        "notes": (
            "Monolith BOM V0.20 integrated 37:2 (18.5:1) double-start worm extruder with Bondtech plastic LGX/HGX "
            "gearset, U 3×15.8×4 grooved ball-bearing idler, and 2× F3-8M thrust bearings (~96 g w/ 17 mm pancake, "
            "~111 g w/ 20 mm integrated-worm LDO stepper; runs on 24 V)."
        ),
    },
    "bambu_h2s_integrated": {
        "id": "bambu_h2s_integrated",
        "name": "Bambu Lab H2S / A1 Helical Extruder (Integrated)",
        "short_name": "Bambu H2S / A1",
        "asset_id": None,
        "printdb_id": "components/extruders/bambu-h2s-a1-extruder",
        "motor_id": None,
        "mass_g": 92.0,
        "gear_ratio": 5.89,
        "max_push_force_n": 75.0,
        "stepper_rear_face_local_mm": [0.85, 4.81, 37.68],
        "filament_inlet_local_mm": [0.64, -34.33, 66.13],
        "umbilical_tie_local_mm": [-0.40, 21.45, 93.74],
        "notes": (
            "Bambu Lab H2S / A1 hardened-steel 9:53 (5.89:1) helical dual-drive gearset + MR104ZZ bearing "
            "driven by Bambu P1S/X1C helical extruder stepper (~92 g combined; Klipper rotation_distance 4.7979)."
        ),
    },
    "bowden_remote": {
        "id": "bowden_remote",
        "name": "Remote Bowden Extruder (No Toolhead Motor)",
        "short_name": "Remote Bowden",
        "asset_id": None,
        "printdb_id": None,
        "motor_id": None,
        "mass_g": 0.0,
        "gear_ratio": 5.0,
        "max_push_force_n": 55.0,
        "stepper_rear_face_local_mm": None,
        "filament_inlet_local_mm": [0.0, -10.0, 35.0],
        "umbilical_tie_local_mm": [11.0, -14.0, 28.0],
        "notes": "Frame-mounted remote Bowden extruder (zero stepper mass on the toolhead).",
    },
}

# Per-toolhead extruder mount pad datums (local mm relative to toolhead Port 0 in baked GLB)
TOOLHEAD_EXTRUDER_MOUNT_CATALOG: dict[str, dict[str, Any]] = {
    "a4t_beacon": {
        "default_extruder_id": "sherpa_mini",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, -24.35, 16.9],
    },
    "dragon_burner": {
        "default_extruder_id": "orbiter_v2",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, -20.0, 19.9],
    },
    "uap_v6": {
        "default_extruder_id": "sherpa_mini",
        "has_integrated_extruder_mesh": True,
        "mount_pad_from_port0_mm": [0.0, -18.34, 20.0],
    },
    "fiberstream_cpap": {
        "default_extruder_id": "sherpa_mini",
        "has_integrated_extruder_mesh": True,
        "mount_pad_from_port0_mm": [0.0, -18.39, 20.0],
    },
    "dreadnaught_cpap": {
        "default_extruder_id": "orbiter_v2",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, -2.05, 26.7],
    },
    "sheethead": {
        "default_extruder_id": "orbiter_v2",
        "has_integrated_extruder_mesh": True,
        "mount_pad_from_port0_mm": [0.0, -21.61, 17.5],
    },
    "el_fuego": {
        "default_extruder_id": "sherpa_micro",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [-0.32, -19.93, 12.9],
    },
    "takeoff_wc": {
        "default_extruder_id": "lgx_lite_v2",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, -19.0, 18.8],
    },
    "vz_printhead_cnc": {
        "default_extruder_id": "vz_hextrudort_cnc",
        "has_integrated_extruder_mesh": True,
        "mount_pad_from_port0_mm": [-0.06, -22.36, 1.5],
        "integrated_stepper_rear_from_port0_mm": [10.0, 37.1, 44.0],
        "integrated_umbilical_tie_from_port0_mm": [10.0, 37.1, 64.0],
    },
    "vz_printhead_printed": {
        "default_extruder_id": "vz_hextrudort_cnc",
        "has_integrated_extruder_mesh": True,
        "mount_pad_from_port0_mm": [-0.06, -22.36, 1.5],
        "integrated_stepper_rear_from_port0_mm": [10.0, 37.1, 44.0],
        "integrated_umbilical_tie_from_port0_mm": [10.0, 37.1, 64.0],
    },
    "sphinx_tlw": {
        "default_extruder_id": "sherpa_mini",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, 8.4, 31.6],
    },
    "trinity_1_6_dav": {
        "default_extruder_id": "sherpa_mini",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, -9.74, 32.1],
    },
    "trinity_1_6_chube": {
        "default_extruder_id": "sherpa_mini",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, -9.74, 32.1],
    },
    "p4t": {
        "default_extruder_id": "orbiter_v2",
        "has_integrated_extruder_mesh": True,
        "mount_pad_from_port0_mm": [0.0, -9.64, 24.5],
        "integrated_stepper_rear_from_port0_mm": [-6.31, 32.85, 37.67],
        "integrated_umbilical_tie_from_port0_mm": [-6.31, 34.0, 56.0],
    },
    "rx_toolhead_v55": {
        "default_extruder_id": "bambu_h2s_integrated",
        "has_integrated_extruder_mesh": True,
        "mount_pad_from_port0_mm": [0.28, -34.42, 22.0],
        "integrated_stepper_rear_from_port0_mm": [0.85, 4.81, 37.68],
        "integrated_umbilical_tie_from_port0_mm": [-0.40, 21.45, 93.74],
    },
    "xol_compact": {
        "default_extruder_id": "sherpa_mini",
        "has_integrated_extruder_mesh": True,
        "mount_pad_from_port0_mm": [-0.1, -24.35, 36.0],
        "integrated_stepper_rear_from_port0_mm": [0.0, 10.8, 48.0],
        "integrated_umbilical_tie_from_port0_mm": [0.0, 19.2, 82.0],
    },
    "archetype_cpap": {
        "default_extruder_id": "sherpa_micro",
        "has_integrated_extruder_mesh": True,
        "mount_pad_from_port0_mm": [0.0, -21.7, 25.0],
        "integrated_stepper_rear_from_port0_mm": [15.4, 15.4, 43.3],
        "integrated_stepper_yaw_deg": -90.0,
        "integrated_umbilical_tie_from_port0_mm": [19.2, 2.0, 68.0],
        "default_board_mount_asset_id": "board_mount_archetype_breakneck",
    },
    "eva3": {
        "default_extruder_id": "orbiter_v2",
        "has_integrated_extruder_mesh": True,
        "mount_pad_from_port0_mm": [0.0, -30.15, 30.0],
        "integrated_stepper_rear_from_port0_mm": [0.0, 12.4, 42.0],
        "integrated_umbilical_tie_from_port0_mm": [0.0, 12.4, 68.0],
    },
    "stealthburner": {
        "default_extruder_id": "cw2_integrated",
        "has_integrated_extruder_mesh": True,
        "mount_pad_from_port0_mm": [0.2, -28.9, 24.0],
        "integrated_stepper_rear_from_port0_mm": [0.0, 13.3, 47.3],
        "integrated_umbilical_tie_from_port0_mm": [-0.6, 13.4, 107.3],
    },
    "stealthburner_tap": {
        "default_extruder_id": "cw2_integrated",
        "has_integrated_extruder_mesh": True,
        "mount_pad_from_port0_mm": [0.2, -37.4, 24.0],
        "integrated_stepper_rear_from_port0_mm": [0.0, 4.8, 47.3],
        "integrated_umbilical_tie_from_port0_mm": [-0.6, 5.0, 107.3],
    },
    "microwaved_bowden": {
        "default_extruder_id": "bowden_remote",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, -9.76, 52.6],
        "bowden_board_mount_from_port0_mm": [0.0, 24.9, 14.0],
    },
    "microwaved_bowden_chube": {
        "default_extruder_id": "bowden_remote",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, -12.76, 50.1],
        "bowden_board_mount_from_port0_mm": [0.0, 24.9, 14.0],
    },
    "monolith_toolhead_cpap": {
        "default_extruder_id": "monolith_worm_integrated",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, -28.0, 22.0],
    },
    "heavy_uhf_long": {
        "default_extruder_id": "sherpa_mini",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, -22.0, 26.0],
    },
    "anthead": {
        "default_extruder_id": "sherpa_mini",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, -22.0, 24.0],
    },
    "default": {
        "default_extruder_id": "sherpa_mini",
        "has_integrated_extruder_mesh": False,
        "mount_pad_from_port0_mm": [0.0, -24.0, 26.0],
    },
}


TOOLHEAD_CONSTRUCTION_CATALOG: dict[str, dict] = {
    "multi_piece_clamshell": {
        "id": "multi_piece_clamshell",
        "name": "Multi-Piece Clamshell (StealthBurner / Afterburner)",
        "short_name": "Clamshell",
        "body_stiffness_base_n_per_mm": 110.0,
        "torsion_mult": 0.72,
        "mass_delta_g": 0.0,
        "notes": "Split bolted housing halves with heat-set seam compliance along the carriage-to-hotend load path; easy maintenance but lower torsional rigidity.",
    },
    "compact_cage": {
        "id": "compact_cage",
        "name": "Compact Open-Cage Box (XOL / Dragon Burner / A4T)",
        "short_name": "Open Cage",
        "body_stiffness_base_n_per_mm": 185.0,
        "torsion_mult": 0.92,
        "mass_delta_g": 0.0,
        "notes": "Single-piece core cage with stiffening side cheeks and short X-carriage load path.",
    },
    "plate_sandwich_cf": {
        "id": "plate_sandwich_cf",
        "name": "Plate Sandwich + Standoffs (Archetype / VzBot / EVA)",
        "short_name": "Plate Sandwich",
        "body_stiffness_base_n_per_mm": 270.0,
        "torsion_mult": 1.05,
        "mass_delta_g": 0.0,
        "notes": "Twin flat structural plates tied with metal standoffs for high in-plane roll and bending stiffness.",
    },
    "extruder_as_chassis": {
        "id": "extruder_as_chassis",
        "name": "Integrated Extruder-as-Chassis (Direct-Bolted Core)",
        "short_name": "Extruder Core",
        "body_stiffness_base_n_per_mm": 320.0,
        "torsion_mult": 1.15,
        "mass_delta_g": 0.0,
        "notes": "Extruder gear frame & hotend clamp bolt directly to the X-carriage with minimal shroud load path.",
    },
    "cnc_monoblock": {
        "id": "cnc_monoblock",
        "name": "CNC Monoblock / Ribbed Billet Chassis",
        "short_name": "CNC Monoblock",
        "body_stiffness_base_n_per_mm": 480.0,
        "torsion_mult": 1.35,
        "mass_delta_g": 0.0,
        "notes": "Single-piece machined chassis uniting carriage mount, gusseted webs, and hotend clamp with zero seam slip.",
    },
    "cantilever_bowden": {
        "id": "cantilever_bowden",
        "name": "Minimalist Bowden / Remote-Drive Mount",
        "short_name": "Bowden Bracket",
        "body_stiffness_base_n_per_mm": 230.0,
        "torsion_mult": 1.00,
        "mass_delta_g": 0.0,
        "notes": "Compact hotend-only bracket providing a short, direct cantilever load path to the X-carriage for remote-drive setups.",
    },
}

TOOLHEAD_BOARD_MOUNT_STYLE_CATALOG: dict[str, dict[str, Any]] = {
    "rigid_cnc": {
        "id": "rigid_cnc",
        "name": "Rigid CNC / Metal Direct Mount",
        "short_name": "Rigid CNC",
        "stiffness_mult": 1.0,
        "damping_ratio": 0.025,
        "angle_error_base_deg": 0.8,
        "notes": "Bolted directly to machined aluminum/steel or nozzle block; pushes local sensor mode well above the shaper band.",
    },
    "printed_standoffs": {
        "id": "printed_standoffs",
        "name": "Printed ABS/ASA Standoffs / Clamshell",
        "short_name": "Printed Standoffs",
        "stiffness_mult": 0.36,
        "damping_ratio": 0.042,
        "angle_error_base_deg": 2.5,
        "notes": "Standard Voron StealthBurner/CW2 or NEMA14 rear printed ABS/ASA standoffs; softens in hot chambers and can exhibit 115–145 Hz lateral PCB modes.",
    },
    "flexible_clip": {
        "id": "flexible_clip",
        "name": "Flexible Clip / Snap-Fit Mount",
        "short_name": "Flexible Clip",
        "stiffness_mult": 0.16,
        "damping_ratio": 0.055,
        "angle_error_base_deg": 4.5,
        "notes": "Snap-fit plastic bracket or thin cantilevered tab; introduces prominent mid/high-band PCB rocking artifacts on the ADXL PSD.",
    },
    "loose_screw": {
        "id": "loose_screw",
        "name": "Loose / Stripped Mounting Screw",
        "short_name": "Loose Screw",
        "stiffness_mult": 0.07,
        "damping_ratio": 0.075,
        "angle_error_base_deg": 8.0,
        "notes": "Under-torqued screw or stripped heat-set insert; causes severe PCB buzz, false high-frequency peaks, and elevated AXES_MAP noise.",
    },
}

_NEMA14_TOOLHEADS: list[str] = [
    "stealthburner",
    "stealthburner_tap",
    "xol_compact",
    "a4t_beacon",
    "dragon_burner",
    "archetype_cpap",
    "anthead",
    "eva3",
    "el_fuego",
    "takeoff_wc",
    "vz_printhead_cnc",
    "vz_printhead_printed",
    "trinity_1_6_dav",
    "trinity_1_6_chube",
    "p4t",
    "rx_toolhead_v55",
    "dreadnaught_cpap",
    "uap_v6",
    "fiberstream_cpap",
    "sheethead",
    "sphinx_tlw",
    "monolith_toolhead_cpap",
]

# Physical toolhead board mounting bracket catalog (baked CAD manifests under assets/hardware/mounts/board_mount_*)
TOOLHEAD_BOARD_MOUNT_TYPE_CATALOG: dict[str, dict[str, Any]] = {
    "rear_nema14_standoff": {
        "id": "rear_nema14_standoff",
        "name": "Rear NEMA14 36mm Standoff Bracket + PUG",
        "short_name": "Rear NEMA14 Standoff",
        "asset_id": "board_mount_nema14_36",
        "mass_g": 7.2,
        "mount_stiffness_n_per_mm": 82.0,
        "is_polymer": True,
        "damping_ratio": 0.040,
        "board_offset_from_base_mm": [0.0, 8.0, 0.0],
        "strain_relief_local_mm": [0.0, 5.0, 27.5],
        "default_attach_offset_mm": [0.0, -24.0, 26.0],
        "compatible_boards": ["board_36", "nitehawk_36", "ebb36", "fly_sht36_v3"],
        "compatible_toolheads": list(_NEMA14_TOOLHEADS),
        "notes": "Printed ABS/ASA 43.85 mm 2x M3 rear NEMA14 pancake motor standoff bracket with integrated top umbilical PUG strain-relief.",
    },
    "rear_nema17_standoff": {
        "id": "rear_nema17_standoff",
        "name": "Rear NEMA17 42mm Standoff Bracket + PUG",
        "short_name": "Rear NEMA17 Standoff",
        "asset_id": "board_mount_nema17_42",
        "mass_g": 9.5,
        "mount_stiffness_n_per_mm": 98.0,
        "is_polymer": True,
        "damping_ratio": 0.038,
        "board_offset_from_base_mm": [0.0, 8.0, 0.0],
        "strain_relief_local_mm": [0.0, 5.0, 28.5],
        "default_attach_offset_mm": [0.0, -26.0, 24.0],
        "compatible_boards": ["board_42", "ebb42"],
        "compatible_toolheads": ["stealthburner", "stealthburner_tap", "eva3", "heavy_uhf_long"],
        "notes": "Printed 4-bolt 31x31 mm M3 rear NEMA17 motor standoff bracket with top umbilical strain-relief PUG.",
    },
    "sb_cowl_internal": {
        "id": "sb_cowl_internal",
        "name": "StealthBurner Internal CW2 PCB Standoff Mount",
        "short_name": "SB Cowl Internal",
        "asset_id": "board_mount_stealthburner_pcb",
        "mass_g": 11.5,
        "mount_stiffness_n_per_mm": 44.0,
        "is_polymer": True,
        "damping_ratio": 0.042,
        "board_offset_from_base_mm": [0.0, 6.0, 0.0],
        "strain_relief_local_mm": [0.0, 4.0, 46.5],
        "default_attach_offset_mm": [0.0, -34.0, 24.0],
        "compatible_boards": ["nitehawk_sb", "sb2209_can"],
        "compatible_toolheads": ["stealthburner", "stealthburner_tap"],
        "notes": "Two-piece hartk-footprint StealthBurner CW2 internal M3 standoff frame with top PG7/PUG umbilical gland tower.",
    },
    "top_bracket": {
        "id": "top_bracket",
        "name": "Top-of-Carriage Printed PCB Bracket",
        "short_name": "Top Bracket",
        "asset_id": None,
        "mass_g": 8.0,
        "mount_stiffness_n_per_mm": 58.0,
        "is_polymer": True,
        "damping_ratio": 0.046,
        "board_offset_from_base_mm": [0.0, 6.0, 12.0],
        "strain_relief_local_mm": [0.0, 6.0, 34.0],
        "default_attach_offset_mm": [0.0, -20.0, 38.0],
        "compatible_boards": ["nitehawk_36", "ebb36", "fly_sht36_v3", "ebb42", "nozzle_adxl"],
        "compatible_toolheads": list(_EDDY_PROBE_COMPATIBLE_TOOLHEADS),
        "notes": "Cantilevered printed top-of-carriage bracket elevating the PCB above the extruder/CPAP duct; taller lever arm lowers PCB mode vs rear motor standoffs.",
    },
    "cnc_mount": {
        "id": "cnc_mount",
        "name": "CNC 6061-T6 Billet Toolboard Mount",
        "short_name": "CNC Billet Mount",
        "asset_id": None,
        "mass_g": 14.0,
        "mount_stiffness_n_per_mm": 240.0,
        "is_polymer": False,
        "damping_ratio": 0.024,
        "board_offset_from_base_mm": [0.0, 6.0, 0.0],
        "strain_relief_local_mm": [0.0, 5.0, 28.0],
        "default_attach_offset_mm": [0.0, -24.0, 24.0],
        "compatible_boards": [
            "board_36",
            "board_42",
            "nitehawk_sb",
            "nitehawk_36",
            "ebb36",
            "ebb42",
            "sb2209_can",
            "fly_sht36_v3",
            "nozzle_adxl",
        ],
        "compatible_toolheads": list(_EDDY_PROBE_COMPATIBLE_TOOLHEADS),
        "notes": "Machined 6061-T6 aluminum standoff bracket (temperature-invariant stiffness) pushing PCB mount resonance well above the input-shaper band.",
    },
}

ACCELEROMETER_SOURCE_CATALOG: dict[str, dict[str, Any]] = {
    "auto": {
        "id": "auto",
        "name": "Auto (Active Board → Probe ADXL → Nozzle)",
        "short_name": "Auto",
        "datum_kind": "auto",
        "notes": "Automatically uses active toolhead board ADXL, else Cartographer/Beacon onboard ADXL if fitted, else nozzle tip.",
    },
    "toolhead_board": {
        "id": "toolhead_board",
        "name": "Toolhead Board Onboard ADXL / LIS2DW",
        "short_name": "Toolhead Board",
        "datum_kind": "toolhead_board",
        "notes": "Measures resonance at the toolhead PCB's onboard accelerometer IC (subject to PCB standoff flex & Tap/cowl amplification).",
    },
    "probe_carto": {
        "id": "probe_carto",
        "name": "Cartographer 3D Onboard ADXL345",
        "short_name": "Cartographer ADXL",
        "datum_kind": "probe",
        "notes": "Measures at Cartographer 3D's onboard ADXL345 bolted near the nozzle on a stiff 31.6 mm probe bracket; avoids rear PCB whip while capturing nozzle-adjacent roll/pitch.",
    },
    "probe_beacon": {
        "id": "probe_beacon",
        "name": "Beacon Rev H Onboard Accelerometer",
        "short_name": "Beacon Accel",
        "datum_kind": "probe",
        "notes": "Measures at Beacon3D Rev H's integrated accelerometer bolted right behind the nozzle; ultralight 3.3 g sensor with minimal bracket compliance.",
    },
    "nozzle": {
        "id": "nozzle",
        "name": "Nozzle-Mounted ADXL345 (True Tip Datum)",
        "short_name": "Nozzle Tip",
        "datum_kind": "nozzle",
        "notes": "Rigidly threaded/clamped directly to the nozzle or heater block; ground-truth nozzle motion free of PCB standoff modes.",
    },
    "x_carriage": {
        "id": "x_carriage",
        "name": "X-Carriage Mounted ADXL345",
        "short_name": "X-Carriage",
        "datum_kind": "x_carriage",
        "notes": "Mounted directly on the X-carriage / linear rail block; blind to lower toolhead chassis and hotend neck whip below the carriage.",
    },
    "bed": {
        "id": "bed",
        "name": "Print Bed Mounted ADXL345",
        "short_name": "Print Bed",
        "datum_kind": "bed",
        "notes": "Mounted on the heated bed plate (standard Y-axis measurement on bedslingers, or bed-frame resonance diagnostic on CoreXY).",
    },
}

TOOLHEAD_BOARD_CATALOG: dict[str, dict[str, Any]] = {
    "none": {
        "id": "none",
        "name": "None / Idealized Carriage ADXL",
        "short_name": "None",
        "asset_id": None,
        "bus": None,
        "mcu": None,
        "onboard_driver": None,
        "onboard_accel": "ADXL345",
        "mass_g": 0.0,
        "cog_offset_mm": [0.0, 0.0, 0.0],
        "sensor_offset_mm": [0.0, 0.0, 0.0],
        "adxl_local_offset_mm": [0.0, 0.0, 0.0],
        "umbilical_exit_local_mm": [0.0, 0.0, 0.0],
        "default_mount_type": "auto",
        "compatible_mount_types": [],
        "compatible_toolheads": list(_EDDY_PROBE_COMPATIBLE_TOOLHEADS),
        "mount_style": "rigid_cnc",
        "mount_stiffness_n_per_mm": 500.0,
        "sensor_angle_error_deg": 0.0,
        "stationary_noise_mm_s2": 20.0,
        "lateral_x_coupling": 0.0,
        "lateral_y_coupling": 0.0,
        "coupled_shroud_mass_g": 0.0,
        "notes": "Legacy/idealized mode with no separate PCB substructure mass or sensor-mount compliance.",
    },
    "board_36": {
        "id": "board_36",
        "name": "Generic 36 mm Toolhead Board (NEMA14)",
        "short_name": "36 mm Board",
        "primary": True,
        "board_size_mm": 36,
        "asset_id": "generic_board_36",
        "printdb_id": "components/boards/btt-ebb36-v1-2",
        "bus": "can_usb",
        "mcu": "RP2040 / STM32",
        "onboard_driver": "TMC2209",
        "onboard_accel": "ADXL345 / LIS2DW",
        "mass_g": 14.0,
        "cog_offset_mm": [0.0, -28.0, 26.0],
        "sensor_offset_mm": [0.0, -28.0, 20.0],
        "adxl_local_offset_mm": [0.0, 2.1, -9.5],
        "umbilical_exit_local_mm": [0.0, 4.6, 18.5],
        "default_mount_type": "rear_nema14_standoff",
        "compatible_mount_types": ["rear_nema14_standoff", "top_bracket", "cnc_mount"],
        "compatible_toolheads": list(_NEMA14_TOOLHEADS),
        "mount_style": "printed_standoffs",
        "mount_stiffness_n_per_mm": 82.0,
        "sensor_angle_error_deg": 1.8,
        "stationary_noise_mm_s2": 20.0,
        "lateral_x_coupling": 0.42,
        "lateral_y_coupling": 0.28,
        "coupled_shroud_mass_g": 6.0,
        "notes": "Generic 36 mm NEMA14 rear-motor toolhead board (43.85 mm 2x M3 pattern) mounted via printed or metal standoffs.",
    },
    "board_42": {
        "id": "board_42",
        "name": "Generic 42 mm Toolhead Board (NEMA17)",
        "short_name": "42 mm Board",
        "primary": True,
        "board_size_mm": 42,
        "asset_id": "generic_board_42",
        "printdb_id": "components/boards/btt-ebb42-v1-2",
        "bus": "can_usb",
        "mcu": "STM32 / RP2040",
        "onboard_driver": "TMC2209",
        "onboard_accel": "ADXL345",
        "mass_g": 19.0,
        "cog_offset_mm": [0.0, -30.0, 24.0],
        "sensor_offset_mm": [0.0, -30.0, 16.0],
        "adxl_local_offset_mm": [0.0, 2.1, -11.0],
        "umbilical_exit_local_mm": [0.0, 4.8, 21.0],
        "default_mount_type": "rear_nema17_standoff",
        "compatible_mount_types": ["rear_nema17_standoff", "top_bracket", "cnc_mount"],
        "compatible_toolheads": list(_EDDY_PROBE_COMPATIBLE_TOOLHEADS),
        "mount_style": "printed_standoffs",
        "mount_stiffness_n_per_mm": 115.0,
        "sensor_angle_error_deg": 1.5,
        "stationary_noise_mm_s2": 22.0,
        "lateral_x_coupling": 0.32,
        "lateral_y_coupling": 0.24,
        "coupled_shroud_mass_g": 7.0,
        "notes": "Generic 42 mm NEMA17 square toolhead board (31x31 mm 4x M3 pattern) mounted via 4 printed or metal hex standoffs.",
    },
    "nitehawk_sb": {
        "id": "nitehawk_sb",
        "name": "LDO Nitehawk-SB (USB Toolboard)",
        "short_name": "Nitehawk-SB",
        "asset_id": "ldo_nitehawk_sb",
        "bus": "usb",
        "mcu": "RP2040",
        "onboard_driver": "TMC2209",
        "onboard_accel": "ADXL345",
        "mass_g": 18.0,
        "cog_offset_mm": [0.0, -34.0, 32.0],
        "sensor_offset_mm": [0.0, -34.0, 38.0],
        "adxl_local_offset_mm": [8.5, 2.05, 18.0],
        "umbilical_exit_local_mm": [0.0, 5.2, 42.0],
        "default_mount_type": "sb_cowl_internal",
        "compatible_mount_types": ["sb_cowl_internal", "cnc_mount"],
        "compatible_toolheads": ["stealthburner", "stealthburner_tap"],
        "mount_style": "printed_standoffs",
        "mount_stiffness_n_per_mm": 44.0,
        "sensor_angle_error_deg": 3.5,
        "stationary_noise_mm_s2": 20.0,
        "lateral_x_coupling": 0.85,
        "lateral_y_coupling": 0.14,
        "coupled_shroud_mass_g": 12.0,
        "notes": "Two-piece StealthBurner USB toolboard (main PCB + fan breakout) mounted on printed CW2 standoffs high above X-rail; lateral X flex couples with Tap/CW2 to produce a ~120–135 Hz X-only ADXL peak.",
    },
    "nitehawk_36": {
        "id": "nitehawk_36",
        "name": "LDO Nitehawk-36 (USB Round 36mm)",
        "short_name": "Nitehawk-36",
        "asset_id": "ldo_nitehawk_36",
        "bus": "usb",
        "mcu": "RP2040",
        "onboard_driver": "TMC2209",
        "onboard_accel": "ADXL345",
        "mass_g": 12.5,
        "cog_offset_mm": [0.0, -28.0, 26.0],
        "sensor_offset_mm": [0.0, -28.0, 28.0],
        "adxl_local_offset_mm": [7.5, 2.05, 6.0],
        "umbilical_exit_local_mm": [0.0, 5.1, 18.0],
        "default_mount_type": "rear_nema14_standoff",
        "compatible_mount_types": ["rear_nema14_standoff", "top_bracket", "cnc_mount"],
        "compatible_toolheads": list(_NEMA14_TOOLHEADS),
        "mount_style": "printed_standoffs",
        "mount_stiffness_n_per_mm": 75.0,
        "sensor_angle_error_deg": 2.0,
        "stationary_noise_mm_s2": 20.0,
        "lateral_x_coupling": 0.45,
        "lateral_y_coupling": 0.28,
        "coupled_shroud_mass_g": 6.0,
        "notes": "Compact circular 36 mm USB toolhead board bolted behind NEMA14 pancake extruder motors (Sherpa/Orbiter/Xol).",
    },
    "ebb36": {
        "id": "ebb36",
        "name": "BigTreeTech EBB36 CAN v1.2",
        "short_name": "EBB36 CAN",
        "asset_id": "btt_ebb36_v1_2",
        "bus": "usb_can",
        "mcu": "STM32G0B1CBT6",
        "onboard_driver": "TMC2209",
        "onboard_accel": "ADXL345",
        "mass_g": 12.0,
        "cog_offset_mm": [0.0, -28.0, 26.0],
        "sensor_offset_mm": [0.0, -28.0, 28.0],
        "adxl_local_offset_mm": [7.5, 2.05, 6.0],
        "umbilical_exit_local_mm": [0.0, 5.35, 18.0],
        "default_mount_type": "rear_nema14_standoff",
        "compatible_mount_types": ["rear_nema14_standoff", "top_bracket", "cnc_mount"],
        "compatible_toolheads": list(_NEMA14_TOOLHEADS),
        "mount_style": "printed_standoffs",
        "mount_stiffness_n_per_mm": 72.0,
        "sensor_angle_error_deg": 2.2,
        "stationary_noise_mm_s2": 22.0,
        "lateral_x_coupling": 0.48,
        "lateral_y_coupling": 0.30,
        "coupled_shroud_mass_g": 6.0,
        "notes": "Compact 36 mm CAN/USB toolboard mounted on rear of NEMA14 pancake motor via 2x M3 standoffs.",
    },
    "ebb42": {
        "id": "ebb42",
        "name": "BigTreeTech EBB42 CAN v1.2",
        "short_name": "EBB42 CAN",
        "asset_id": "btt_ebb42_v1_2",
        "bus": "usb_can",
        "mcu": "STM32G0B1CBT6",
        "onboard_driver": "TMC2209",
        "onboard_accel": "ADXL345",
        "mass_g": 32.0,
        "cog_offset_mm": [0.0, -30.0, 24.0],
        "sensor_offset_mm": [0.0, -30.0, 24.0],
        "adxl_local_offset_mm": [7.5, 2.05, 6.5],
        "umbilical_exit_local_mm": [0.0, 5.35, 19.5],
        "default_mount_type": "rear_nema17_standoff",
        "compatible_mount_types": ["rear_nema17_standoff", "top_bracket", "cnc_mount"],
        "compatible_toolheads": ["stealthburner", "stealthburner_tap", "eva3", "heavy_uhf_long"],
        "mount_style": "printed_standoffs",
        "mount_stiffness_n_per_mm": 90.0,
        "sensor_angle_error_deg": 1.8,
        "stationary_noise_mm_s2": 22.0,
        "lateral_x_coupling": 0.42,
        "lateral_y_coupling": 0.25,
        "coupled_shroud_mass_g": 8.0,
        "notes": "40x40 mm 4-bolt NEMA17 rear CAN/USB toolhead board.",
    },
    "sb2209_can": {
        "id": "sb2209_can",
        "name": "BigTreeTech EBB SB2209 CAN (RP2040)",
        "short_name": "SB2209 CAN",
        "asset_id": "btt_sb2209_rp2040",
        "bus": "usb_can",
        "mcu": "RP2040",
        "onboard_driver": "TMC2209",
        "onboard_accel": "ADXL345",
        "mass_g": 22.0,
        "cog_offset_mm": [0.0, -34.0, 32.0],
        "sensor_offset_mm": [0.0, -34.0, 38.0],
        "adxl_local_offset_mm": [8.5, 2.05, 18.0],
        "umbilical_exit_local_mm": [0.0, 5.35, 42.0],
        "default_mount_type": "sb_cowl_internal",
        "compatible_mount_types": ["sb_cowl_internal", "cnc_mount"],
        "compatible_toolheads": ["stealthburner", "stealthburner_tap"],
        "mount_style": "printed_standoffs",
        "mount_stiffness_n_per_mm": 40.0,
        "sensor_angle_error_deg": 3.8,
        "stationary_noise_mm_s2": 24.0,
        "lateral_x_coupling": 0.88,
        "lateral_y_coupling": 0.16,
        "coupled_shroud_mass_g": 14.0,
        "notes": "Two-piece StealthBurner CAN toolboard (mainboard + SB0000 breakout) on printed CW2 standoffs.",
    },
    "fly_sht36_v3": {
        "id": "fly_sht36_v3",
        "name": "Mellow Fly SHT36 V3 (CAN / LIS2DW)",
        "short_name": "Fly SHT36 v3",
        "asset_id": "mellow_fly_sht36_v3",
        "bus": "can",
        "mcu": "RP2040",
        "onboard_driver": "TMC2209",
        "onboard_accel": "LIS2DW",
        "mass_g": 12.5,
        "cog_offset_mm": [0.0, -28.0, 26.0],
        "sensor_offset_mm": [0.0, -28.0, 28.0],
        "adxl_local_offset_mm": [7.5, 2.05, 6.0],
        "umbilical_exit_local_mm": [0.0, 5.35, 17.8],
        "default_mount_type": "rear_nema14_standoff",
        "compatible_mount_types": ["rear_nema14_standoff", "top_bracket", "cnc_mount"],
        "compatible_toolheads": list(_NEMA14_TOOLHEADS),
        "mount_style": "printed_standoffs",
        "mount_stiffness_n_per_mm": 74.0,
        "sensor_angle_error_deg": 2.0,
        "stationary_noise_mm_s2": 18.0,
        "lateral_x_coupling": 0.46,
        "lateral_y_coupling": 0.28,
        "coupled_shroud_mass_g": 6.0,
        "notes": "Compact 36 mm CAN/RS232 toolboard (RP2040 + TMC2209 + LIS2DW) mounted behind NEMA14 pancake extruder motors.",
    },
    "nozzle_adxl": {
        "id": "nozzle_adxl",
        "name": "Nozzle-Mounted ADXL345 (Rigid Block)",
        "short_name": "Nozzle ADXL",
        "asset_id": None,
        "bus": "spi",
        "mcu": None,
        "onboard_driver": None,
        "onboard_accel": "ADXL345",
        "mass_g": 5.0,
        "cog_offset_mm": [0.0, -52.0, -48.0],
        "sensor_offset_mm": [0.0, -52.0, -48.0],
        "adxl_local_offset_mm": [0.0, 0.0, 0.0],
        "umbilical_exit_local_mm": [0.0, 0.0, 0.0],
        "default_mount_type": "cnc_mount",
        "compatible_mount_types": ["cnc_mount", "top_bracket"],
        "compatible_toolheads": list(_EDDY_PROBE_COMPATIBLE_TOOLHEADS),
        "mount_style": "rigid_cnc",
        "mount_stiffness_n_per_mm": 350.0,
        "sensor_angle_error_deg": 1.0,
        "stationary_noise_mm_s2": 18.0,
        "lateral_x_coupling": 0.05,
        "lateral_y_coupling": 0.05,
        "coupled_shroud_mass_g": 0.0,
        "notes": "Rigidly bolted nozzle/heater-block ADXL345 breakout measuring true nozzle-tip motion free of upper PCB standoff modes.",
    },
}
_hydrate_toolhead_board_catalog(TOOLHEAD_BOARD_CATALOG)

UMBILICAL_TYPE_CATALOG: dict[str, dict[str, Any]] = {
    "none": {
        "id": "none",
        "name": "None (Zero Harness Mass)",
        "short_name": "None",
        "mass_g": 0.0,
        "whip_stiffness_n_per_m": 0.0,
        "whip_damping_ratio": 0.0,
        "outer_diameter_mm": 0.0,
        "linear_mass_kg_m": 0.0,
        "sheath_ei_nm2": 0.0,
        "min_bend_radius_mm": 0.0,
        "sheath_kind": "none",
        "notes": "Idealized massless wiring for reference baselines.",
    },
    "standard": {
        "id": "standard",
        "name": "Standard Wire Loom (40 g)",
        "short_name": "Standard Loom",
        "mass_g": 40.0,
        "whip_stiffness_n_per_m": 0.0,
        "whip_damping_ratio": 0.0,
        "outer_diameter_mm": 8.5,
        "linear_mass_kg_m": 0.068,
        "sheath_ei_nm2": 0.0055,
        "min_bend_radius_mm": 35.0,
        "sheath_kind": "braided_loom",
        "notes": "Conventional multi-conductor toolhead wire harness (~40 g moving mass).",
    },
    "usb_umbilical": {
        "id": "usb_umbilical",
        "name": "USB Toolboard Umbilical (Nitehawk 28 g)",
        "short_name": "USB Umbilical",
        "mass_g": 28.0,
        "whip_stiffness_n_per_m": 18.0,
        "whip_damping_ratio": 0.005,
        "outer_diameter_mm": 7.0,
        "linear_mass_kg_m": 0.048,
        "sheath_ei_nm2": 0.0045,
        "min_bend_radius_mm": 32.0,
        "sheath_kind": "braided_usb",
        "notes": "Overmolded braided USB data + 24V power umbilical (e.g., LDO Nitehawk flex cable + PTFE tube).",
    },
    "can_umbilical": {
        "id": "can_umbilical",
        "name": "CAN Bus Umbilical (20 g)",
        "short_name": "CAN Umbilical",
        "mass_g": 20.0,
        "whip_stiffness_n_per_m": 14.0,
        "whip_damping_ratio": 0.004,
        "outer_diameter_mm": 5.5,
        "linear_mass_kg_m": 0.032,
        "sheath_ei_nm2": 0.0018,
        "min_bend_radius_mm": 24.0,
        "sheath_kind": "silicone_can",
        "notes": "Lightweight 4-wire silicone CAN + 24V umbilical + PTFE tube.",
    },
    "cpap_15mm": {
        "id": "cpap_15mm",
        "name": "15 mm HT CPAP Hose + Umbilical (38 g)",
        "short_name": "15mm CPAP",
        "mass_g": 38.0,
        "whip_stiffness_n_per_m": 22.0,
        "whip_damping_ratio": 0.005,
        "outer_diameter_mm": 19.0,
        "linear_mass_kg_m": 0.062,
        "sheath_ei_nm2": 0.012,
        "min_bend_radius_mm": 45.0,
        "sheath_kind": "cpap_corrugated",
        "notes": "Corrugated 15 mm ID high-temp CPAP hose plus light toolhead wiring.",
    },
    "cpap_18mm": {
        "id": "cpap_18mm",
        "name": "18 mm Standard CPAP Hose + Umbilical (55 g)",
        "short_name": "18mm CPAP",
        "mass_g": 55.0,
        "whip_stiffness_n_per_m": 32.0,
        "whip_damping_ratio": 0.007,
        "outer_diameter_mm": 23.0,
        "linear_mass_kg_m": 0.088,
        "sheath_ei_nm2": 0.022,
        "min_bend_radius_mm": 55.0,
        "sheath_kind": "cpap_corrugated",
        "notes": "Standard 18 mm ID corrugated CPAP hose plus toolhead wiring.",
    },
    "water_cooled": {
        "id": "water_cooled",
        "name": "Water-Cooled Silicone Lines + CAN (58 g)",
        "short_name": "Water-Cooled",
        "mass_g": 58.0,
        "whip_stiffness_n_per_m": 26.0,
        "whip_damping_ratio": 0.009,
        "outer_diameter_mm": 16.0,
        "linear_mass_kg_m": 0.095,
        "sheath_ei_nm2": 0.0085,
        "min_bend_radius_mm": 40.0,
        "sheath_kind": "water_cooled",
        "notes": "Twin fluid-filled silicone coolant lines plus CAN/power toolhead umbilical (high viscous whip damping).",
    },
    "custom": {
        "id": "custom",
        "name": "Custom Umbilical Mass",
        "short_name": "Custom",
        "mass_g": 40.0,
        "whip_stiffness_n_per_m": 0.0,
        "whip_damping_ratio": 0.0,
        "outer_diameter_mm": 7.5,
        "linear_mass_kg_m": 0.055,
        "sheath_ei_nm2": 0.0040,
        "min_bend_radius_mm": 30.0,
        "sheath_kind": "custom",
        "notes": "Uses explicit umbilical_mass_g.",
    },
}

UMBILICAL_SUPPORT_CATALOG: dict[str, dict[str, Any]] = {
    "none": {
        "id": "none",
        "name": "None (Unsupported Loop)",
        "short_name": "None",
        "moving_mass_factor": 1.0,
        "mass_delta_g": 0.0,
        "whip_stiffness_delta_n_per_m": 0.0,
        "whip_damping_factor": 1.0,
        "whip_damping_delta": 0.0,
        "support_ei_delta_nm2": 0.0,
        "launch_elevation_deg": 20.0,
        "arch_lift_mm": -12.0,
        "notes": "No spring-wire or gland support; baseline umbilical loop prone to rear droop over X-beam.",
    },
    "nitinol_wire": {
        "id": "nitinol_wire",
        "name": "Nitinol Support Wire (Superelastic)",
        "short_name": "Nitinol Wire",
        "moving_mass_factor": 0.82,
        "mass_delta_g": 2.0,
        "whip_stiffness_delta_n_per_m": 16.0,
        "whip_damping_factor": 0.55,
        "whip_damping_delta": 0.0,
        "support_ei_delta_nm2": 0.0085,
        "launch_elevation_deg": 62.0,
        "arch_lift_mm": 24.0,
        "notes": "Superelastic Ø1.2 mm NiTi support spine (E~75 GPa) holding umbilical arch upright and taming cable whip (common with Nitehawk + PUG).",
    },
    "piano_wire": {
        "id": "piano_wire",
        "name": "Spring Steel Piano Wire",
        "short_name": "Piano Wire",
        "moving_mass_factor": 0.80,
        "mass_delta_g": 2.5,
        "whip_stiffness_delta_n_per_m": 26.0,
        "whip_damping_factor": 0.50,
        "whip_damping_delta": 0.0,
        "support_ei_delta_nm2": 0.0240,
        "launch_elevation_deg": 70.0,
        "arch_lift_mm": 32.0,
        "notes": "Stiffer Ø1.5 mm ASTM A228 spring-steel wire arch supporting the umbilical bundle high above the X-beam.",
    },
    "pug": {
        "id": "pug",
        "name": "PUG (Parametric Umbilical Gland)",
        "short_name": "PUG Gland",
        "moving_mass_factor": 0.90,
        "mass_delta_g": 1.5,
        "whip_stiffness_delta_n_per_m": 10.0,
        "whip_damping_factor": 0.72,
        "whip_damping_delta": 0.0,
        "support_ei_delta_nm2": 0.0035,
        "launch_elevation_deg": 54.0,
        "arch_lift_mm": 14.0,
        "notes": "Printed Parametric Umbilical Gland strain-relief at toolhead & exhaust.",
    },
    "pg7_gland": {
        "id": "pg7_gland",
        "name": "PG7 Cable Gland Strain Relief",
        "short_name": "PG7 Gland",
        "moving_mass_factor": 0.88,
        "mass_delta_g": 2.5,
        "whip_stiffness_delta_n_per_m": 14.0,
        "whip_damping_factor": 0.68,
        "whip_damping_delta": 0.0,
        "support_ei_delta_nm2": 0.0055,
        "launch_elevation_deg": 66.0,
        "arch_lift_mm": 18.0,
        "notes": "Threaded PG7 nylon/metal cable gland clamping umbilical entry on toolhead.",
    },
    "badge_retractor": {
        "id": "badge_retractor",
        "name": "Keychain Badge Retractor Suspension",
        "short_name": "Badge Retractor",
        "moving_mass_factor": 0.62,
        "mass_delta_g": 1.5,
        "whip_stiffness_delta_n_per_m": 24.0,
        "whip_damping_factor": 0.35,
        "whip_damping_delta": 0.0,
        "support_ei_delta_nm2": 0.0025,
        "launch_elevation_deg": 78.0,
        "arch_lift_mm": 30.0,
        "suspension_kind": "badge_retractor",
        "suspension_tension_n": 0.85,
        "suspension_stiffness_n_per_m": 28.0,
        "notes": "Overhead spring-reel keychain/badge retractor (~3 oz / 0.85 N constant upward tension) offloads mid-span cable inertia to the frame and eliminates parasitic whip.",
    },
    "bungee_cord": {
        "id": "bungee_cord",
        "name": "Overhead Bungee / Shock-Cord Suspension",
        "short_name": "Bungee Suspension",
        "moving_mass_factor": 0.64,
        "mass_delta_g": 1.5,
        "whip_stiffness_delta_n_per_m": 28.0,
        "whip_damping_factor": 0.30,
        "whip_damping_delta": 0.0,
        "support_ei_delta_nm2": 0.0025,
        "launch_elevation_deg": 76.0,
        "arch_lift_mm": 28.0,
        "suspension_kind": "bungee_cord",
        "suspension_tension_n": 0.65,
        "suspension_stiffness_n_per_m": 38.0,
        "notes": "Elastic 2.5 mm shock-cord tether from top crossmember to mid-span umbilical ring; offloads cable weight and suppresses erratic whip.",
    },
    "flex_boom": {
        "id": "flex_boom",
        "name": "Flexible Whip Boom (Fiberglass / CF Rod)",
        "short_name": "Flex Whip Boom",
        "moving_mass_factor": 0.58,
        "mass_delta_g": 2.0,
        "whip_stiffness_delta_n_per_m": 38.0,
        "whip_damping_factor": 0.38,
        "whip_damping_delta": 0.0,
        "support_ei_delta_nm2": 0.0180,
        "launch_elevation_deg": 80.0,
        "arch_lift_mm": 36.0,
        "suspension_kind": "flex_boom",
        "suspension_tension_n": 1.10,
        "suspension_stiffness_n_per_m": 55.0,
        "notes": "Flexible 2 mm fiberglass/carbon whip rod mounted to top-rear frame extrusion arching overhead to suspend the umbilical mid-span and offload moving inertia.",
    },
}

CPAP_SUPPORT_CATALOG: dict[str, dict[str, Any]] = {
    "none": {
        "id": "none",
        "name": "Free / Unsupported Hose",
        "short_name": "Free Hose",
        "moving_mass_factor": 1.0,
        "whip_stiffness_delta_n_per_m": 0.0,
        "whip_damping_factor": 1.0,
        "arch_lift_scale": 0.42,
        "sag_scale": 1.55,
        "notes": "Unconstrained corrugated CPAP hose draping freely with natural gravity slack and zero umbilical tie-clips.",
    },
    "coroute_umbilical": {
        "id": "coroute_umbilical",
        "name": "Clipped to Umbilical (Co-Routed Spine)",
        "short_name": "Clip to Umbilical",
        "moving_mass_factor": 0.92,
        "whip_stiffness_delta_n_per_m": 12.0,
        "whip_damping_factor": 0.80,
        "arch_lift_scale": 1.0,
        "sag_scale": 1.0,
        "coroute_umbilical": True,
        "notes": "Bundles the umbilical harness alongside the CPAP hose with figure-8 spine clips so both travel together as a single guided arch.",
    },
    "badge_retractor": {
        "id": "badge_retractor",
        "name": "Keychain Badge Retractor Suspension",
        "short_name": "Badge Retractor",
        "moving_mass_factor": 0.65,
        "whip_stiffness_delta_n_per_m": 26.0,
        "whip_damping_factor": 0.42,
        "arch_lift_scale": 0.96,
        "sag_scale": 0.20,
        "suspension_kind": "badge_retractor",
        "suspension_tension_n": 1.55,
        "suspension_stiffness_n_per_m": 38.0,
        "notes": "Overhead spring-reel retractor suspending the mid-span CPAP hose to offload moving inertia and keep the hose clear of the gantry.",
    },
    "bungee_cord": {
        "id": "bungee_cord",
        "name": "Overhead Bungee / Shock-Cord Suspension",
        "short_name": "Bungee Suspension",
        "moving_mass_factor": 0.68,
        "whip_stiffness_delta_n_per_m": 30.0,
        "whip_damping_factor": 0.38,
        "arch_lift_scale": 0.96,
        "sag_scale": 0.22,
        "suspension_kind": "bungee_cord",
        "suspension_tension_n": 1.45,
        "suspension_stiffness_n_per_m": 46.0,
        "notes": "Elastic shock-cord tether from the top frame crossmember to a mid-span CPAP hose ring.",
    },
    "flex_boom": {
        "id": "flex_boom",
        "name": "Flexible Whip Boom (Fiberglass / CF Rod)",
        "short_name": "Flex Whip Boom",
        "moving_mass_factor": 0.60,
        "whip_stiffness_delta_n_per_m": 42.0,
        "whip_damping_factor": 0.40,
        "arch_lift_scale": 1.05,
        "sag_scale": 0.16,
        "suspension_kind": "flex_boom",
        "suspension_tension_n": 1.85,
        "suspension_stiffness_n_per_m": 62.0,
        "notes": "Flexible fiberglass/carbon whip rod mounted to the rear-top extrusion suspending the CPAP hose cleanly overhead.",
    },
}

UMBILICAL_RUBBING_CATALOG: dict[str, dict[str, Any]] = {
    "none": {
        "id": "none",
        "name": "None (Clear Routing)",
        "short_name": "None",
        "friction_x_n": 0.0,
        "friction_y_n": 0.0,
        "stick_slip_noise_mm_s2": 0.0,
        "psd_floor_delta_x": 0.0,
        "psd_floor_delta_y": 0.0,
        "notes": "Umbilical clears the X-beam, panels, and belts across the full workspace.",
    },
    "x_beam": {
        "id": "x_beam",
        "name": "Rubbing on 2020 X-Beam",
        "short_name": "X-Beam Rub",
        "friction_x_n": 0.34,
        "friction_y_n": 0.0,
        "stick_slip_noise_mm_s2": 860.0,
        "psd_floor_delta_x": 0.008,
        "psd_floor_delta_y": 0.0,
        "notes": "Braided umbilical looping under toolboard and dragging across the anodized 2020 X-beam slot/edges (classic ~800–950 mm/s^2 AXES_MAP motion noise with low stationary noise).",
    },
    "frame_panel": {
        "id": "frame_panel",
        "name": "Rubbing on Rear / Side Panel",
        "short_name": "Panel Rub",
        "friction_x_n": 0.28,
        "friction_y_n": 0.28,
        "stick_slip_noise_mm_s2": 620.0,
        "psd_floor_delta_x": 0.006,
        "psd_floor_delta_y": 0.006,
        "notes": "Umbilical loop dragging against acrylic/ACM rear or side enclosure panels.",
    },
    "gantry_belt": {
        "id": "gantry_belt",
        "name": "Rubbing on Moving XY Belt",
        "short_name": "Belt Rub",
        "friction_x_n": 0.55,
        "friction_y_n": 0.50,
        "stick_slip_noise_mm_s2": 1050.0,
        "psd_floor_delta_x": 0.014,
        "psd_floor_delta_y": 0.012,
        "notes": "Umbilical snagging against a moving GT2 gantry belt; severe broadband noise, belt wear, and elevated damping.",
    },
}

# Frame/enclosure entry-point wall presets for umbilical cable & CPAP hose bulkheads
CONDUIT_ENTRY_WALL_CATALOG: dict[str, dict[str, Any]] = {
    "auto": {
        "id": "auto",
        "name": "Auto (Architecture Default)",
        "short_name": "Auto",
        "notes": "Uses architecture default (CoreXY rear-center upper exhaust; Delta top center; Bedslinger rear-left/right).",
    },
    "rear_center": {
        "id": "rear_center",
        "name": "Rear Wall — Upper Center",
        "short_name": "Rear Center",
        "notes": "Rear-center upper bulkhead / Voron exhaust port.",
    },
    "rear_left": {
        "id": "rear_left",
        "name": "Rear Wall — Upper Left",
        "short_name": "Rear Left",
        "notes": "Rear-left upper corner bulkhead near A-motor.",
    },
    "rear_right": {
        "id": "rear_right",
        "name": "Rear Wall — Upper Right",
        "short_name": "Rear Right",
        "notes": "Rear-right upper corner bulkhead near B-motor.",
    },
    "top_center": {
        "id": "top_center",
        "name": "Top Panel — Center Overhead",
        "short_name": "Top Center",
        "notes": "Overhead center drop through top panel or tophat.",
    },
    "top_rear": {
        "id": "top_rear",
        "name": "Top Panel — Rear Edge",
        "short_name": "Top Rear",
        "notes": "Overhead entry near the rear edge of the top panel.",
    },
    "left_side": {
        "id": "left_side",
        "name": "Left Side Panel — Upper Rear",
        "short_name": "Left Side",
        "notes": "Side-wall bulkhead entry on the left (-X) enclosure panel.",
    },
    "right_side": {
        "id": "right_side",
        "name": "Right Side Panel — Upper Rear",
        "short_name": "Right Side",
        "notes": "Side-wall bulkhead entry on the right (+X) enclosure panel.",
    },
    "rear_bottom": {
        "id": "rear_bottom",
        "name": "Rear Wall — Lower Bay",
        "short_name": "Rear Bottom",
        "notes": "Lower rear deck/electronics bay entry (e.g., skirt-mounted CPAP blower).",
    },
}

# Per-toolhead physical umbilical connection geometry & strain-relief style (offsets in mm from X-beam centerline)
TOOLHEAD_UMBILICAL_CONNECTION_CATALOG: dict[str, dict[str, Any]] = {
    "stealthburner": {
        "connection_style": "cw2_pg7_rear",
        "connection_label": "CW2 Rear-Top PG7 Gland",
        "exit_offset_mm": [0.0, -18.0, 56.0],
        "strain_relief_offset_mm": [0.0, -12.0, 74.0],
        "launch_elevation_deg": 52.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 22.0,
        "notes": "Clockwork 2 rear-top PG7 / PUG gland behind NEMA14 motor plate (or X-chain mount when cable_chain).",
    },
    "stealthburner_tap": {
        "connection_style": "cw2_pg7_rear",
        "connection_label": "CW2 Rear-Top PG7 Gland (Tap)",
        "exit_offset_mm": [0.0, -24.0, 56.0],
        "strain_relief_offset_mm": [0.0, -18.0, 74.0],
        "launch_elevation_deg": 52.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 20.0,
        "notes": "Clockwork 2 rear-top PG7 gland shifted forward by Voron Tap rail stack.",
    },
    "xol_compact": {
        "connection_style": "nema14_pug_rear",
        "connection_label": "XOL NEMA14 Rear PUG Relief",
        "exit_offset_mm": [0.0, -18.0, 46.0],
        "strain_relief_offset_mm": [0.0, -12.0, 64.0],
        "launch_elevation_deg": 48.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 24.0,
        "notes": "XOL rear-top Sherpa Mini / Wristwatch NEMA14 PUG umbilical clamp.",
    },
    "a4t_beacon": {
        "connection_style": "nema14_pug_rear",
        "connection_label": "A4T Rear-Top PUG Relief",
        "exit_offset_mm": [0.0, -16.0, 48.0],
        "strain_relief_offset_mm": [0.0, -10.0, 66.0],
        "launch_elevation_deg": 50.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 25.0,
        "notes": "A4T top-rear extruder strain-relief clamp / EBB36-Nitehawk PUG exit.",
    },
    "dragon_burner": {
        "connection_style": "nema14_pug_rear",
        "connection_label": "Dragon Burner NEMA14 PUG Relief",
        "exit_offset_mm": [0.0, -16.0, 44.0],
        "strain_relief_offset_mm": [0.0, -10.0, 62.0],
        "launch_elevation_deg": 46.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 22.0,
        "notes": "Dragon Burner Sherpa Mini / Orbiter rear-top PUG clamp.",
    },
    "anthead": {
        "connection_style": "nema14_pug_rear",
        "connection_label": "AntHead NEMA14 PUG Relief",
        "exit_offset_mm": [0.0, -15.0, 42.0],
        "strain_relief_offset_mm": [0.0, -9.0, 60.0],
        "launch_elevation_deg": 46.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 22.0,
        "notes": "AntHead compact rear-top umbilical clamp.",
    },
    "eva3": {
        "connection_style": "eva3_top_dock",
        "connection_label": "EVA 3 Top-Rear Backplate Dock",
        "exit_offset_mm": [0.0, -12.0, 50.0],
        "strain_relief_offset_mm": [0.0, -6.0, 68.0],
        "launch_elevation_deg": 54.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 26.0,
        "notes": "EVA 3 backplate top-rear umbilical strain-relief dock.",
    },
    "archetype_cpap": {
        "connection_style": "cpap_corouted_clip",
        "connection_label": "Archetype CPAP Co-Routed Spine Clip",
        "exit_offset_mm": [19.2, -21.0, 52.0],
        "strain_relief_offset_mm": [19.2, -21.0, 68.0],
        "launch_elevation_deg": 52.0,
        "coroute_with_cpap": True,
        "strain_relief_stiffness_n_per_mm": 24.0,
        "notes": "Umbilical exits beside the Sherpa Micro / Breakneck 45° 19 mm CPAP coupler and clips along the hose arch.",
    },
    "monolith_toolhead_cpap": {
        "connection_style": "cpap_corouted_clip",
        "connection_label": "Monolith SLM CPAP Co-Routed Tie",
        "exit_offset_mm": [12.0, -16.0, 38.0],
        "strain_relief_offset_mm": [14.0, -10.0, 58.0],
        "launch_elevation_deg": 56.0,
        "coroute_with_cpap": True,
        "strain_relief_stiffness_n_per_mm": 28.0,
        "notes": "Monolith SLM toolhead rear-top CAN/USB harness zip-tied parallel to the 15 mm CPAP hose.",
    },
    "el_fuego": {
        "connection_style": "cpap_corouted_clip",
        "connection_label": "El Fuego CPAP Co-Routed Spine Clip",
        "exit_offset_mm": [14.0, -22.0, 44.0],
        "strain_relief_offset_mm": [16.0, -16.0, 64.0],
        "launch_elevation_deg": 56.0,
        "coroute_with_cpap": True,
        "strain_relief_stiffness_n_per_mm": 26.0,
        "notes": "El Fuego SLM rear-top harness routed alongside the 19 mm CPAP air hose.",
    },
    "takeoff_wc": {
        "connection_style": "rear_top_tie",
        "connection_label": "Takeoff WC Rear-Top Umbilical + Coolant Lines",
        "exit_offset_mm": [14.0, -18.0, 42.0],
        "strain_relief_offset_mm": [16.0, -12.0, 60.0],
        "launch_elevation_deg": 55.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 28.0,
        "notes": "Takeoff Water-Cooled SLM rear-top harness with dual 3628 fan leads and water-cooling tubes.",
    },
    "vz_printhead_cnc": {
        "connection_style": "cpap_corouted_clip",
        "connection_label": "VzBoT CNC Rear-Top CPAP Tie",
        "exit_offset_mm": [13.0, -18.0, 44.0],
        "strain_relief_offset_mm": [15.0, -12.0, 64.0],
        "launch_elevation_deg": 54.0,
        "coroute_with_cpap": True,
        "strain_relief_stiffness_n_per_mm": 26.0,
        "notes": "VzBoT CNC HextrudORT umbilical bundled alongside the 15 mm CPAP hose.",
    },
    "vz_printhead_printed": {
        "connection_style": "cpap_corouted_clip",
        "connection_label": "VzBoT Printed Rear-Top CPAP Tie",
        "exit_offset_mm": [13.0, -18.0, 44.0],
        "strain_relief_offset_mm": [15.0, -12.0, 64.0],
        "launch_elevation_deg": 54.0,
        "coroute_with_cpap": True,
        "strain_relief_stiffness_n_per_mm": 22.0,
        "notes": "VzBoT printed HextrudORT umbilical bundled alongside the 15 mm CPAP hose.",
    },
    "uap_v6": {
        "connection_style": "cpap_corouted_clip",
        "connection_label": "UAP V6 Top-Rear Strain Relief",
        "exit_offset_mm": [0.0, 22.0, 50.0],
        "strain_relief_offset_mm": [0.0, 28.0, 62.0],
        "launch_elevation_deg": 56.0,
        "coroute_with_cpap": True,
        "strain_relief_stiffness_n_per_mm": 24.0,
        "notes": "UAP V6 top-rear strain relief co-routed with 15 mm CPAP hose.",
    },
    "fiberstream_cpap": {
        "connection_style": "cpap_corouted_clip",
        "connection_label": "Fiberstream Rear Wrap-Around Bracket",
        "exit_offset_mm": [0.0, 32.0, -8.0],
        "strain_relief_offset_mm": [0.0, 44.0, 12.0],
        "launch_elevation_deg": 54.0,
        "coroute_with_cpap": True,
        "strain_relief_stiffness_n_per_mm": 22.0,
        "notes": "Fiberstream rear wrap-around EBB36/umbilical bracket co-routed with 18 mm CPAP hose.",
    },
    "dreadnaught_cpap": {
        "connection_style": "cpap_corouted_clip",
        "connection_label": "Dreadnaught CPAP Co-Routed Tie",
        "exit_offset_mm": [14.0, -20.0, 48.0],
        "strain_relief_offset_mm": [16.0, -14.0, 68.0],
        "launch_elevation_deg": 56.0,
        "coroute_with_cpap": True,
        "strain_relief_stiffness_n_per_mm": 24.0,
        "notes": "Dreadnaught CPAP top-rear umbilical co-routed with 16 mm hose.",
    },
    "sheethead": {
        "connection_style": "cpap_corouted_clip",
        "connection_label": "Sheethead Rear-Duct CPAP Co-Routed Tie",
        "exit_offset_mm": [12.0, 14.0, 46.0],
        "strain_relief_offset_mm": [14.0, 22.0, 64.0],
        "launch_elevation_deg": 58.0,
        "coroute_with_cpap": True,
        "strain_relief_stiffness_n_per_mm": 26.0,
        "notes": "Sheethead umbilical co-routed up the rear VZDuct CPAP hose.",
    },
    "sphinx_tlw": {
        "connection_style": "cpap_corouted_clip",
        "connection_label": "Sphinx TLW CPAP Co-Routed Tie",
        "exit_offset_mm": [13.0, -20.0, 46.0],
        "strain_relief_offset_mm": [15.0, -14.0, 66.0],
        "launch_elevation_deg": 56.0,
        "coroute_with_cpap": True,
        "strain_relief_stiffness_n_per_mm": 25.0,
        "notes": "Sphinx TLW umbilical bundled with 15 mm CPAP hose.",
    },
    "microwaved_bowden": {
        "connection_style": "bowden_tie_rear",
        "connection_label": "Microwaved Bowden / CPAP Top Tie",
        "exit_offset_mm": [11.0, -14.0, 28.0],
        "strain_relief_offset_mm": [12.0, -8.0, 46.0],
        "launch_elevation_deg": 58.0,
        "coroute_with_cpap": True,
        "strain_relief_stiffness_n_per_mm": 24.0,
        "notes": "Ultralight heater/thermistor/Beacon harness tied cleanly to Bowden PTFE / CPAP hose.",
    },
    "microwaved_bowden_chube": {
        "connection_style": "bowden_tie_rear",
        "connection_label": "Microwaved Chube Bowden / CPAP Tie",
        "exit_offset_mm": [11.0, -16.0, 28.0],
        "strain_relief_offset_mm": [12.0, -10.0, 46.0],
        "launch_elevation_deg": 58.0,
        "coroute_with_cpap": True,
        "strain_relief_stiffness_n_per_mm": 24.0,
        "notes": "Ultralight heater/thermistor/Beacon harness tied to Bowden PTFE / CPAP hose.",
    },
    "trinity_1_6_dav": {
        "connection_style": "nema14_pug_rear",
        "connection_label": "Trinity Rear-Top PUG Relief",
        "exit_offset_mm": [0.0, -14.0, 42.0],
        "strain_relief_offset_mm": [0.0, -8.0, 60.0],
        "launch_elevation_deg": 50.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 24.0,
        "notes": "Trinity 1.6 rear-top umbilical strain relief.",
    },
    "trinity_1_6_chube": {
        "connection_style": "nema14_pug_rear",
        "connection_label": "Trinity Chube Rear-Top PUG Relief",
        "exit_offset_mm": [0.0, -14.0, 42.0],
        "strain_relief_offset_mm": [0.0, -8.0, 60.0],
        "launch_elevation_deg": 50.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 24.0,
        "notes": "Trinity 1.6 Chube rear-top umbilical strain relief.",
    },
    "p4t": {
        "connection_style": "nema14_pug_rear",
        "connection_label": "P4T Rear-Top PUG Relief",
        "exit_offset_mm": [-6.3, 10.0, 42.0],
        "strain_relief_offset_mm": [-6.3, 16.0, 60.0],
        "launch_elevation_deg": 52.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 24.0,
        "notes": "P4T v1.4 rear-top umbilical strain relief behind the 10-deg-tilted Orbiter 2 motor.",
    },
    "rx_toolhead_v55": {
        "connection_style": "cw2_pg7_rear",
        "connection_label": "RX V5.5 Rear-Top XT30 / PG7 Gland",
        "exit_offset_mm": [-0.4, -6.2, 86.0],
        "strain_relief_offset_mm": [-0.4, 0.0, 104.0],
        "launch_elevation_deg": 55.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 24.0,
        "notes": "RX Toolhead V5.5 rear-top XT30 / PG7 umbilical strain relief above the EBB36 housing.",
    },
    "heavy_uhf_long": {
        "connection_style": "cw2_pg7_rear",
        "connection_label": "Heavy UHF Rear-Top PG7 Gland",
        "exit_offset_mm": [0.0, -22.0, 52.0],
        "strain_relief_offset_mm": [0.0, -16.0, 70.0],
        "launch_elevation_deg": 50.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 24.0,
        "notes": "Heavy UHF direct-drive rear-top PG7 umbilical gland.",
    },
    "default": {
        "connection_style": "nema14_pug_rear",
        "connection_label": "Rear-Top Strain Relief Gland",
        "exit_offset_mm": [0.0, -18.0, 44.0],
        "strain_relief_offset_mm": [0.0, -12.0, 62.0],
        "launch_elevation_deg": 48.0,
        "coroute_with_cpap": False,
        "strain_relief_stiffness_n_per_mm": 22.0,
        "notes": "Generic rear-top toolhead umbilical strain relief.",
    },
}

# Per-toolhead CPAP hose coupler datums (inlet_from_port0_mm measured directly from baked CAD GLBs;
# inlet_offset_mm retained as fallback relative to X-beam centerline)
TOOLHEAD_CPAP_INLET_CATALOG: dict[str, dict[str, Any]] = {
    "archetype_cpap": {
        "collar_style": "top_rear_swept_45",
        "collar_label": "Breakneck 45° Swept 19 mm Coupler",
        "inlet_from_port0_mm": [0.0, -17.1, 70.2],
        "inlet_offset_mm": [0.0, -40.1, 70.2],
        "launch_dir": [0.0, 0.7071, 0.7071],
        "default_hose_id_mm": 19.0,
        "collar_stiffness_n_per_mm": 42.0,
        "is_native_cpap": True,
    },
    "monolith_toolhead_cpap": {
        "collar_style": "rear_integrated_port",
        "collar_label": "Monolith SLM Top-Rear 15 mm Port",
        "inlet_from_port0_mm": [0.0, 10.0, 42.0],
        "inlet_offset_mm": [0.0, -13.0, 42.0],
        "launch_dir": [0.0, 0.42, 0.91],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 52.0,
        "is_native_cpap": True,
    },
    "el_fuego": {
        "collar_style": "top_vertical_coupler",
        "collar_label": "El Fuego SLM Top 19 mm Coupler",
        "inlet_from_port0_mm": [0.0, -19.0, 85.1],
        "inlet_offset_mm": [0.0, -42.0, 85.1],
        "launch_dir": [0.0, 0.30, 0.95],
        "default_hose_id_mm": 19.0,
        "collar_stiffness_n_per_mm": 50.0,
        "is_native_cpap": True,
    },
    "vz_printhead_cnc": {
        "collar_style": "top_rear_swept_45",
        "collar_label": "VzBoT CNC Top-Rear 15 mm Coupler",
        "inlet_from_port0_mm": [0.0, 39.7, -9.2],
        "inlet_offset_mm": [0.0, 39.7, 10.8],
        "launch_dir": [0.0, 0.20, 0.98],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 45.0,
        "is_native_cpap": True,
    },
    "vz_printhead_printed": {
        "collar_style": "top_rear_swept_45",
        "collar_label": "VzBoT Printed Top-Rear 15 mm Coupler",
        "inlet_from_port0_mm": [0.0, 39.7, -9.2],
        "inlet_offset_mm": [0.0, 39.7, 10.8],
        "launch_dir": [0.0, 0.20, 0.98],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 32.0,
        "is_native_cpap": True,
    },
    "uap_v6": {
        "collar_style": "top_vertical_coupler",
        "collar_label": "UAP V6 Top 15 mm CPAP Inlet",
        "inlet_from_port0_mm": [0.0, -24.0, 76.7],
        "inlet_offset_mm": [0.0, -47.0, 76.7],
        "launch_dir": [0.0, 0.15, 0.99],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 36.0,
        "is_native_cpap": True,
    },
    "fiberstream_cpap": {
        "collar_style": "top_vertical_coupler",
        "collar_label": "Fiberstream Top 18 mm CPAP Inlet",
        "inlet_from_port0_mm": [0.0, -22.0, 55.7],
        "inlet_offset_mm": [0.0, -45.0, 55.7],
        "launch_dir": [0.0, 0.15, 0.99],
        "default_hose_id_mm": 18.0,
        "collar_stiffness_n_per_mm": 34.0,
        "is_native_cpap": True,
    },
    "dreadnaught_cpap": {
        "collar_style": "dual_manifold_y_coupler",
        "collar_label": "Dreadnaught Front-Duct 16 mm Y-Coupler",
        "inlet_from_port0_mm": [0.0, -31.1, 7.9],
        "inlet_offset_mm": [0.0, -54.1, 7.9],
        "launch_dir": [0.0, 0.12, 0.99],
        "default_hose_id_mm": 16.0,
        "collar_stiffness_n_per_mm": 36.0,
        "is_native_cpap": True,
    },
    "sheethead": {
        "collar_style": "top_rear_swept_45",
        "collar_label": "Sheethead Rear VZDuct 15 mm CPAP Inlet",
        "inlet_from_port0_mm": [0.0, 46.0, 57.5],
        "inlet_offset_mm": [0.0, 23.0, 57.5],
        "launch_dir": [0.0, 0.08, 0.99],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 34.0,
        "is_native_cpap": True,
    },
    "sphinx_tlw": {
        "collar_style": "top_rear_swept_45",
        "collar_label": "Sphinx TLW Rear-Duct 15 mm Coupler",
        "inlet_from_port0_mm": [0.0, 45.7, 45.0],
        "inlet_offset_mm": [0.0, 22.7, 45.0],
        "launch_dir": [0.0, 0.35, 0.94],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 40.0,
        "is_native_cpap": True,
    },
    "microwaved_bowden": {
        "collar_style": "rear_integrated_port",
        "collar_label": "Microwaved SLM Top 15 mm CPAP Port",
        "inlet_from_port0_mm": [0.0, 16.0, 52.6],
        "inlet_offset_mm": [0.0, -7.0, 52.6],
        "launch_dir": [0.0, 0.65, 0.76],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 54.0,
        "is_native_cpap": True,
    },
    "microwaved_bowden_chube": {
        "collar_style": "rear_integrated_port",
        "collar_label": "Microwaved Chube Top 15 mm CPAP Port",
        "inlet_from_port0_mm": [0.0, 14.4, 50.1],
        "inlet_offset_mm": [0.0, -8.6, 50.1],
        "launch_dir": [0.0, 0.25, 0.97],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 54.0,
        "is_native_cpap": True,
    },
    # Non-native CPAP toolheads: clean aftermarket CPAP shroud/adapter inlet datums clear of extruder & cowl
    "stealthburner": {
        "collar_style": "top_vertical_coupler",
        "collar_label": "StealthBurner Aftermarket CPAP Shroud Adapter",
        "inlet_from_port0_mm": [0.0, -52.0, 78.3],
        "inlet_offset_mm": [0.0, -75.0, 78.3],
        "launch_dir": [0.0, 0.25, 0.97],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 32.0,
        "is_native_cpap": False,
    },
    "stealthburner_tap": {
        "collar_style": "top_vertical_coupler",
        "collar_label": "StealthBurner Tap Aftermarket CPAP Shroud Adapter",
        "inlet_from_port0_mm": [0.0, -60.5, 78.3],
        "inlet_offset_mm": [0.0, -83.5, 78.3],
        "launch_dir": [0.0, 0.25, 0.97],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 32.0,
        "is_native_cpap": False,
    },
    "xol_compact": {
        "collar_style": "top_vertical_coupler",
        "collar_label": "XOL Aftermarket Front CPAP Shroud Adapter",
        "inlet_from_port0_mm": [0.0, -45.0, 26.0],
        "inlet_offset_mm": [0.0, -68.0, 26.0],
        "launch_dir": [0.0, 0.18, 0.98],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 34.0,
        "is_native_cpap": False,
    },
    "a4t_beacon": {
        "collar_style": "top_vertical_coupler",
        "collar_label": "A4T Aftermarket Front CPAP Shroud Adapter",
        "inlet_from_port0_mm": [0.0, -42.0, 25.9],
        "inlet_offset_mm": [0.0, -65.0, 25.9],
        "launch_dir": [0.0, 0.22, 0.98],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 34.0,
        "is_native_cpap": False,
    },
    "dragon_burner": {
        "collar_style": "top_vertical_coupler",
        "collar_label": "Dragon Burner Aftermarket Front CPAP Adapter",
        "inlet_from_port0_mm": [0.0, -36.0, 19.9],
        "inlet_offset_mm": [0.0, -59.0, 19.9],
        "launch_dir": [0.0, 0.20, 0.98],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 32.0,
        "is_native_cpap": False,
    },
    "eva3": {
        "collar_style": "top_rear_swept_45",
        "collar_label": "EVA 3 Rear CPAP Duct Adapter",
        "inlet_from_port0_mm": [0.0, 52.0, 31.1],
        "inlet_offset_mm": [0.0, 52.0, 51.1],
        "launch_dir": [0.0, 0.35, 0.94],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 35.0,
        "is_native_cpap": False,
    },
    "trinity_1_6_dav": {
        "collar_style": "top_vertical_coupler",
        "collar_label": "Trinity 1.6 Aftermarket Front CPAP Adapter",
        "inlet_from_port0_mm": [0.0, -24.0, 32.1],
        "inlet_offset_mm": [0.0, -47.0, 32.1],
        "launch_dir": [0.0, 0.20, 0.98],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 36.0,
        "is_native_cpap": False,
    },
    "trinity_1_6_chube": {
        "collar_style": "top_vertical_coupler",
        "collar_label": "Trinity 1.6 Chube Aftermarket Front CPAP Adapter",
        "inlet_from_port0_mm": [0.0, -24.0, 32.1],
        "inlet_offset_mm": [0.0, -47.0, 32.1],
        "launch_dir": [0.0, 0.20, 0.98],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 36.0,
        "is_native_cpap": False,
    },
    "p4t": {
        "collar_style": "top_vertical_coupler",
        "collar_label": "P4T Aftermarket Front CPAP Adapter",
        "inlet_from_port0_mm": [0.0, -24.0, 27.5],
        "inlet_offset_mm": [0.0, -47.0, 27.5],
        "launch_dir": [0.0, 0.20, 0.98],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 35.0,
        "is_native_cpap": False,
    },
    "rx_toolhead_v55": {
        "collar_style": "top_vertical_coupler",
        "collar_label": "RX V5.5 CPAP Front-Cover Duct Adapter",
        "inlet_from_port0_mm": [0.3, -55.0, 48.0],
        "inlet_offset_mm": [0.3, -78.0, 48.0],
        "launch_dir": [0.0, 0.18, 0.98],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 32.0,
        "is_native_cpap": False,
    },
    "heavy_uhf_long": {
        "collar_style": "top_rear_swept_45",
        "collar_label": "Heavy UHF Rear CPAP Adapter",
        "inlet_from_port0_mm": [0.0, -34.0, 34.0],
        "inlet_offset_mm": [0.0, -57.0, 34.0],
        "launch_dir": [0.0, 0.28, 0.96],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 35.0,
        "is_native_cpap": False,
    },
    "takeoff_wc": {
        "collar_style": "top_rear_swept_45",
        "collar_label": "Takeoff WC Aftermarket Rear CPAP Adapter",
        "inlet_from_port0_mm": [0.0, -24.0, 42.0],
        "inlet_offset_mm": [0.0, -47.0, 42.0],
        "launch_dir": [0.0, 0.25, 0.97],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 40.0,
        "is_native_cpap": False,
    },
    "default": {
        "collar_style": "top_rear_swept_45",
        "collar_label": "Top-Rear CPAP Hose Coupler",
        "inlet_offset_mm": [0.0, -26.0, 44.0],
        "launch_dir": [0.0, 0.38, 0.92],
        "default_hose_id_mm": 15.0,
        "collar_stiffness_n_per_mm": 35.0,
        "is_native_cpap": False,
    },
}


class ToolheadBoardSpec(BaseModel):
    """Toolhead PCB / ADXL345 accelerometer board & mounting substructure."""

    preset_id: ToolheadBoardPresetType = Field(
        "none",
        description="Toolhead board preset: none, nitehawk_sb, nitehawk_36, ebb36, ebb42, sb2209_can, fly_sht36_v3, or nozzle_adxl",
    )
    mount_type: ToolheadBoardMountType = Field(
        "auto",
        description=(
            "Physical toolhead board mount bracket: auto (resolves from board preset), "
            "rear_nema14_standoff, rear_nema17_standoff, sb_cowl_internal, top_bracket, or cnc_mount"
        ),
    )
    mass_g: float = Field(
        0.0,
        ge=0.0,
        le=120.0,
        description="Toolhead board PCB + connectors mass (g)",
    )
    cog_offset_mm: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0),
        description="Board CoG offset [dx, dy, dz] from X-beam centerline (mm)",
    )
    sensor_offset_mm: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0),
        description="Onboard ADXL345 IC position [dx, dy, dz] from X-beam centerline (mm)",
    )
    mount_style: ToolheadBoardMountStyle = Field(
        "rigid_cnc",
        description="PCB mechanical mounting style: rigid_cnc, printed_standoffs, flexible_clip, or loose_screw",
    )
    mount_stiffness_n_per_mm: float = Field(
        500.0,
        ge=0.5,
        le=5000.0,
        description="Base mounting standoff stiffness before mount_style & chamber-temp derating (N/mm)",
    )
    sensor_angle_error_deg: float = Field(
        0.0,
        ge=0.0,
        le=45.0,
        description="Accelerometer chip / PCB mounting angular misalignment relative to printer axes (deg)",
    )
    stationary_noise_mm_s2: float = Field(
        20.0,
        ge=1.0,
        le=500.0,
        description="Stationary MEMS accelerometer floor noise from MEASURE_AXES_NOISE (mm/s^2)",
    )

    @model_validator(mode="before")
    @classmethod
    def _populate_preset_defaults(cls, v: Any) -> Any:
        if v is None:
            return {}
        if isinstance(v, dict):
            pid = str(v.get("preset_id") or "none").strip()
            cat = TOOLHEAD_BOARD_CATALOG.get(pid)
            if cat is not None and pid != "none":
                out = dict(v)
                for fld in (
                    "mass_g",
                    "cog_offset_mm",
                    "sensor_offset_mm",
                    "mount_style",
                    "mount_stiffness_n_per_mm",
                    "sensor_angle_error_deg",
                    "stationary_noise_mm_s2",
                ):
                    if fld not in out or out[fld] is None:
                        val = cat[fld]
                        out[fld] = tuple(val) if isinstance(val, list) else val
                return out
        return v

    @property
    def is_active(self) -> bool:
        return self.preset_id != "none" or float(self.mass_g) > 0.0

    @property
    def resolved_mount_type(self) -> str:
        """Resolve ``mount_type='auto'`` to the concrete physical board mount type."""
        if self.mount_type != "auto":
            return str(self.mount_type)
        cat = TOOLHEAD_BOARD_CATALOG.get(self.preset_id)
        if cat is not None:
            dmt = str(cat.get("default_mount_type") or "auto")
            if dmt != "auto":
                return dmt
        if self.is_active:
            return "rear_nema14_standoff"
        return "none"


class ToolheadSpec(BaseModel):
    """Complete toolhead assembly (extruder, hotend, shroud, fans, carriage, CoG & nozzle lever arm)."""

    preset_id: str = "stealthburner"
    name: str = "Stealth-Style Direct Toolhead"
    total_mass_g: float = Field(380.0, gt=20.0)
    cog_offset_mm: tuple[float, float, float] = Field(
        (0.0, -36.0, -25.0),
        description=(
            "Toolhead center-of-mass offset [dx, dy, dz] from the X-beam centerline (mm), quoted on the "
            "reference mounting (20 mm beam + front MGN12H; see offset_datum_rail_mount)"
        ),
    )
    nozzle_offset_mm: tuple[float, float, float] = Field(
        (0.0, -40.0, -62.0),
        description=(
            "Nozzle tip offset [dx, dy, dz] from the X-beam centerline (mm), quoted on the reference "
            "mounting (20 mm beam + front MGN12H; see offset_datum_rail_mount)"
        ),
    )
    mount_material: BracketMaterialType = Field(
        "abs_printed",
        description="Toolhead carriage & XY-joint mount material affecting nozzle pitch/twist stiffness",
    )
    carriage_mount_material: str | None = Field(
        None,
        description="Optional override material for X-carriage backplate (falls back to mount_material)",
    )
    body_material: str | None = Field(
        None,
        description="Optional override material for toolhead body/shroud (falls back to mount_material)",
    )
    hotend_mount_material: str | None = Field(
        None,
        description="Optional override material for hotend mounting collar/clamp (falls back to mount_material)",
    )
    carriage_plate_thickness_mm: float = Field(
        5.0,
        ge=2.0,
        le=15.0,
        description="X-carriage backplate thickness (mm)",
    )
    body_wall_thickness_mm: float = Field(
        4.0,
        ge=2.0,
        le=12.0,
        description="Toolhead/extruder body housing wall thickness (mm)",
    )
    hotend_mount_thickness_mm: float = Field(
        8.0,
        ge=3.0,
        le=20.0,
        description="Hotend mount/clamp collar thickness (mm)",
    )
    body_construction: ToolheadConstructionType | None = Field(
        None,
        description="Structural architecture of the toolhead chassis (when set, derives Stage 2 body stiffness from construction + body_material + body_wall_thickness_mm instead of internal_stiffness_n_per_mm)",
    )
    internal_stiffness_n_per_mm: float = Field(
        450.0,
        ge=25.0,
        le=20000.0,
        description="Stage 2 toolhead body/housing stiffness (N/mm) used when body_construction is None; scaled by body_material and body_wall_thickness_mm, then combined in series with Stage 1 carriage plate and Stage 3 hotend clamp.",
    )
    z_probe_type: ZProbeType = Field(
        "static_eddy",
        description=(
            "Bed probing carriage architecture: static_eddy, cartographer_v3, cartographer_flat, "
            "cartographer_low_profile, beacon_revh, beacon_low_profile, klicky_inductive, cnc_tap, or printed_tap"
        ),
    )
    accelerometer_source: AccelerometerSourceType = Field(
        "auto",
        description=(
            "Active input-shaper accelerometer source: auto (toolhead_board if active, probe onboard ADXL "
            "if Cartographer/Beacon active, else nozzle), toolhead_board, probe_carto, probe_beacon, "
            "nozzle, x_carriage, or bed."
        ),
    )
    use_hotend_bottom_brace: bool = Field(
        default=True,
        description="Enable the toolhead's lower hotend brace (e.g., Microwaved Bowden Ti bottom brace on Tricorn Long) when a coupled braced CAD superelement is available",
    )
    nozzle_shield_mode: Literal["auto", "stock", "microwaved", "none"] = Field(
        default="auto",
        description=(
            "Nozzle thermal/airflow shield configuration for supported toolhead/hotend pairs "
            "(auto = Microwaved SLM Ti shield on Microwaved+Tricorn, stock Tricorn bucket otherwise; "
            "stock = stock Tricorn Ti bucket; microwaved = Microwaved optional SLM Ti shield; none = bare nozzle)"
        ),
    )
    envelope_mm: tuple[float, float, float] = (68.0, 74.0, 95.0)
    offset_datum_rail_mount: Literal["front", "top"] = Field(
        "front",
        description=(
            "X-rail mounting the cog_offset_mm / nozzle_offset_mm were measured on, relative to the "
            "X-beam axis: front (all front-carriage presets) or top (top-mounted rail, e.g. VzBot "
            "Vz-Printhead on MGN9H). The builder only applies its top/bottom-mount datum shift when "
            "gantry.x_rail_mount differs from this datum."
        ),
    )
    cpap_blower_id: CpapBlowerType = Field(
        "none",
        description="Remote CPAP part-cooling blower: none (onboard fans), ws7040_24v (5.8 dm3/s), wm9290_24v (9.2 dm3/s), or wm7575_220vac (11.6 dm3/s)",
    )
    cpap_hose_id_mm: float = Field(
        15.0,
        ge=10.0,
        le=25.0,
        description="CPAP air hose internal diameter (mm; 15 mm HT hose vs 18 mm standard hose)",
    )
    cpap_pwm_pct: float = Field(
        60.0,
        ge=0.0,
        le=100.0,
        description="Nominal CPAP blower PWM duty cycle (%)",
    )
    shared_heatsink_cpap_duct: bool = Field(
        False,
        description="Enforce Kalico [heater_fan] minimum CPAP airflow through hotend heatsink duct when hotend > 50 C",
    )
    cpap_entry_wall: ConduitEntryWallType = Field(
        "auto",
        description="Frame/enclosure bulkhead entry wall for CPAP air hose (auto, rear_center, rear_left, rear_right, top_center, top_rear, left_side, right_side, rear_bottom)",
    )
    cpap_entry_offset_mm: tuple[float, float, float] | None = Field(
        None,
        description="Optional fine [dx, dy, dz] shift (mm) applied to the CPAP hose frame bulkhead entry point",
    )
    cpap_slack_mm: float = Field(
        0.0,
        ge=-60.0,
        le=250.0,
        description="Extra CPAP hose slack fed inside the chamber (mm; 0 = auto reach slack, positive = longer/looser arch, negative = tighter)",
    )
    cpap_support: CpapSupportType = Field(
        "none",
        description="CPAP hose support system: none (free unconstrained hose), coroute_umbilical (clipped to umbilical), badge_retractor, bungee_cord, or flex_boom",
    )
    cpap_suspension_offset_mm: tuple[float, float, float] | None = Field(
        None,
        description="Optional [dx, dy, dz] shift (mm) applied to the overhead CPAP suspension mount point (badge retractor, bungee cord, or flex boom); can extend outside bare frame for tall toppers",
    )
    belt_plane_z_offset_mm: float = Field(
        0.0,
        ge=-40.0,
        le=40.0,
        description="Vertical offset from X-beam centerline to XY drive belt plane (mm); 0 mm = centered/coplanar",
    )
    umbilical_type: UmbilicalType = Field(
        "standard",
        description=(
            "Toolhead wiring/hose support architecture governing moving umbilical drag mass: "
            "none (0 g), can_umbilical (20 g), usb_umbilical (28 g), cpap_15mm (38 g), "
            "standard (40 g), cpap_18mm (55 g), cable_chain (60 g), or custom (uses umbilical_mass_g)."
        ),
    )
    umbilical_mass_g: float | None = Field(
        None,
        ge=0.0,
        le=250.0,
        description=(
            "Effective moving mass of umbilical harness, drag chains, CPAP hose, PTFE tube, and "
            "belt clamps carried by the toolhead in X and Y (g). None = derive from umbilical_type."
        ),
    )
    umbilical_support: UmbilicalSupportType = Field(
        "none",
        description="Umbilical support / strain-relief hardware: none, nitinol_wire, piano_wire, pug, or pg7_gland",
    )
    umbilical_attach_offset_mm: tuple[float, float, float] | None = Field(
        None,
        description=(
            "Optional umbilical/gland attachment offset [dx, dy, dz] from X-beam centerline (mm) "
            "for upper CoG shift calculation; None = no shift on legacy specs (auto upper-rear when usb_umbilical or support is set)."
        ),
    )
    umbilical_whip_stiffness_n_per_m: float | None = Field(
        None,
        ge=0.0,
        le=5000.0,
        description="Effective transverse cable/hose whip restoring stiffness (N/m); None = derive from umbilical_type + umbilical_support",
    )
    umbilical_whip_damping_ratio: float | None = Field(
        None,
        ge=0.0,
        le=0.5,
        description="Effective cable/hose whip damping ratio delta; None = derive from umbilical_type + umbilical_support",
    )
    umbilical_rubbing: UmbilicalRubbingType = Field(
        "none",
        description="Mechanical rubbing contact of umbilical loop: none, x_beam, frame_panel, or gantry_belt",
    )
    umbilical_entry_wall: ConduitEntryWallType = Field(
        "auto",
        description="Frame/enclosure bulkhead entry wall for umbilical harness (auto, rear_center, rear_left, rear_right, top_center, top_rear, left_side, right_side, rear_bottom)",
    )
    umbilical_entry_offset_mm: tuple[float, float, float] | None = Field(
        None,
        description="Optional fine [dx, dy, dz] shift (mm) applied to the umbilical frame bulkhead entry point",
    )
    umbilical_slack_mm: float = Field(
        0.0,
        ge=-60.0,
        le=250.0,
        description="Extra umbilical cable slack fed inside the chamber (mm; 0 = auto reach slack, positive = longer/looser loop, negative = tighter)",
    )
    umbilical_suspension_offset_mm: tuple[float, float, float] | None = Field(
        None,
        description="Optional [dx, dy, dz] shift (mm) applied to the overhead umbilical suspension mount point (badge retractor, bungee cord, or flex boom); can extend outside bare frame for tall toppers",
    )
    conduit_sim_mode: ConduitSimModeType = Field(
        "simple",
        description=(
            "Umbilical & CPAP simulation mode: "
            "'simple' simulates only moving drag mass and lumped whip damping/inertia without 3D routing, "
            "slack, entry walls, or suspension hardware; "
            "'detailed' runs full 3D elastica routing, clearances, glands, suspensions, and 25-node conduit FEA."
        ),
    )
    toolhead_board: ToolheadBoardSpec = Field(
        default_factory=ToolheadBoardSpec,
        description="Toolhead PCB / onboard ADXL345 mount substructure specification",
    )
    tmd_mass_g: float = Field(
        0.0,
        ge=0.0,
        le=120.0,
        description=(
            "Bolt-on Den Hartog Tuned Mass Damper (TMD) absorber mass on carriage/toolhead (g; 0 = disabled, "
            "typical 20-45 g brass/tungsten slug on TPU/flexure mount)"
        ),
    )
    tmd_target: TmdTargetType = Field(
        "belt_mode",
        description=(
            "Target resonance for bolt-on TMD tuning: 'belt_mode' (adds Den Hartog damping to primary belt/drive mode) "
            "or 'second_mode' (attenuates dominant secondary mode / toolhead pitch whip to unlock Kalico stretch compensation)"
        ),
    )
    hotend: HotendSpec = Field(default_factory=HotendSpec)
    extruder: ExtruderSpec = Field(default_factory=ExtruderSpec)

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_toolhead_fields(cls, v: Any) -> Any:
        if not isinstance(v, dict):
            return v
        out = dict(v)
        # Name-only builds predate preset IDs. Persist their identity so catalog
        # compatibility survives validation, export and reload.
        if not out.get("preset_id") and isinstance(out.get("name"), str):
            name = out["name"].strip().casefold()
            default_name = str(cls.model_fields["name"].default).casefold()
            if name == default_name:
                out["preset_id"] = cls.model_fields["preset_id"].default
            else:
                out["preset_id"] = next((
                    pid for pid, item in TOOLHEAD_PRESETS.items()
                    if name in (pid.casefold(), item["name"].casefold())
                ), "custom")
        if "adxl_source" in out:
            alias_val = out.pop("adxl_source")
            if alias_val is not None and (
                "accelerometer_source" not in out
                or out.get("accelerometer_source") in (None, "auto")
            ):
                out["accelerometer_source"] = alias_val
        # Migrate removed legacy 'cable_chain' YAML specs to custom 60 g moving harness + chain whip damping
        if out.get("umbilical_type") == "cable_chain":
            out["umbilical_type"] = "custom"
            if out.get("umbilical_mass_g") is None:
                out["umbilical_mass_g"] = 60.0
            if out.get("umbilical_whip_damping_ratio") is None:
                out["umbilical_whip_damping_ratio"] = 0.012
        return out

    @field_validator("toolhead_board", mode="before")
    @classmethod
    def _coerce_none_toolhead_board(cls, v: Any) -> Any:
        return {} if v is None else v

    @property
    def resolved_accelerometer_source(self) -> str:
        """Resolve ``accelerometer_source='auto'`` into a concrete physical sensor location."""
        if self.accelerometer_source != "auto":
            return str(self.accelerometer_source)
        if self.toolhead_board.is_active:
            if self.toolhead_board.preset_id == "nozzle_adxl":
                return "nozzle"
            return "toolhead_board"
        if self.z_probe_type in ("cartographer_v3", "cartographer_flat", "cartographer_low_profile"):
            return "probe_carto"
        if self.z_probe_type in ("beacon_revh", "beacon_low_profile"):
            return "probe_beacon"
        return "nozzle"

    @property
    def effective_umbilical_mass_g(self) -> float:
        sup = UMBILICAL_SUPPORT_CATALOG.get(self.umbilical_support, UMBILICAL_SUPPORT_CATALOG["none"])
        sup_g = float(sup["mass_delta_g"])
        mass_factor = float(sup.get("moving_mass_factor", 1.0))
        if self.umbilical_mass_g is not None:
            return float(self.umbilical_mass_g) * mass_factor + sup_g
        u_cat = UMBILICAL_TYPE_CATALOG.get(self.umbilical_type, UMBILICAL_TYPE_CATALOG["standard"])
        return float(u_cat["mass_g"]) * mass_factor + sup_g

    @property
    def effective_umbilical_whip_stiffness_n_per_m(self) -> float:
        if self.umbilical_whip_stiffness_n_per_m is not None:
            return float(self.umbilical_whip_stiffness_n_per_m)
        if self.umbilical_support == "none" and self.umbilical_type in ("none", "standard", "custom"):
            return 0.0
        u_cat = UMBILICAL_TYPE_CATALOG.get(self.umbilical_type, UMBILICAL_TYPE_CATALOG["standard"])
        sup = UMBILICAL_SUPPORT_CATALOG.get(self.umbilical_support, UMBILICAL_SUPPORT_CATALOG["none"])
        return float(u_cat["whip_stiffness_n_per_m"]) + float(sup["whip_stiffness_delta_n_per_m"])

    @property
    def effective_umbilical_whip_damping_ratio(self) -> float:
        if self.umbilical_whip_damping_ratio is not None:
            return float(self.umbilical_whip_damping_ratio)
        # Preserve bit-exact legacy behavior for default 'standard' / 'none' / 'custom' when unsupported;
        # real physical cables (can_umbilical, usb_umbilical, cable_chain, cpap_15mm, cpap_18mm) contribute
        # parasitic whip damping that is REDUCED when stabilized by a support spine or overhead suspension!
        if self.umbilical_support == "none" and self.umbilical_type in ("none", "standard", "custom"):
            return 0.0
        u_cat = UMBILICAL_TYPE_CATALOG.get(self.umbilical_type, UMBILICAL_TYPE_CATALOG["standard"])
        sup = UMBILICAL_SUPPORT_CATALOG.get(self.umbilical_support, UMBILICAL_SUPPORT_CATALOG["none"])
        base_z = float(u_cat["whip_damping_ratio"])
        z_factor = float(sup.get("whip_damping_factor", 1.0))
        return max(0.0, base_z * z_factor + float(sup["whip_damping_delta"]))

    @property
    def effective_carriage_mount_material(self) -> str:
        return self.carriage_mount_material or self.mount_material

    @property
    def effective_body_material(self) -> str:
        return self.body_material or self.mount_material

    @property
    def effective_hotend_mount_material(self) -> str:
        return self.hotend_mount_material or self.mount_material


# NOTE: total_mass_g specifies complete on-rail toolhead mass EXCLUDING the hotend, INCLUDING the 54 g
# baseline HIWIN MGN12H carriage block (48.3 g LDO on Monolith/MBT/El Fuego), extruder + motor,
# heatsink fan, part-cooling fans/CPAP duct, probe, housing & fasteners (_effective_toolhead_mass_kg
# adds hotend.mass_g + rail-block delta vs 54 g, matching DesignToolheadSection.tsx and ToolheadSpec).
# cog_offset_mm and nozzle_offset_mm are measured from the X-BEAM CENTRELINE (+X right, -Y front toward
# build plate, +Z up), quoted on the reference mounting: 20 mm X beam + front MGN12H (carriage bolt face
# 23 mm in front of the beam axis, block centre 18 mm) or, for offset_datum_rail_mount="top", top MGN9H
# (bolt face 20 mm above it). The builder roots the toolhead chain at a `toolhead_carriage` node at the
# carriage block centre and, on other beams / rails / mounts, moves the toolhead with its carriage
# (geometry/_builder_toolhead.py: toolhead_offsets_on_actual_mount_m). `printsim check` verifies every
# CAD-backed entry against its Port 1 datum; monolith_toolhead_cpap and heavy_uhf_long have no CAD and
# were re-based from the carriage centre (-18 mm Y) on the documented convention of the time.
TOOLHEAD_PRESETS: dict[str, dict] = {
    "stealthburner": {
        "preset_id": "stealthburner",
        "name": "Voron StealthBurner + CW2",
        "total_mass_g": 398.0,
        "cog_offset_mm": [0.0, -42.0, 16.0],
        "nozzle_offset_mm": [0.0, -52.0, -51.0],
        "mount_material": "abs_printed",
        "body_construction": "multi_piece_clamshell",
        "internal_stiffness_n_per_mm": 350.0,
        "z_probe_type": "static_eddy",
        "default_hardware_summary": (
            "Official Stealthburner_CW2.5 STEP (198 cm³ ABS ~158 g) + LDO-36STH20 (85 g) + BMG (26 g) + "
            "5015/4010 fans (42 g) + HIWIN MGN12H carriage (54 g) + PCB/LEDs/hardware (~33 g) = 398 g on-rail "
            "excl. hotend (444 g w/ Dragon HF; CW2 motor pulls CoG to Z +16 mm)."
        ),
    },
    "stealthburner_tap": {
        "preset_id": "stealthburner_tap",
        "name": "Voron StealthBurner + Printed Tap",
        "total_mass_g": 438.0,
        "cog_offset_mm": [0.0, -42.0, 14.0],
        "nozzle_offset_mm": [0.0, -52.0, -51.0],
        "mount_material": "abs_printed",
        "body_construction": "multi_piece_clamshell",
        "internal_stiffness_n_per_mm": 350.0,
        "z_probe_type": "printed_tap",
        "default_hardware_summary": (
            "StealthBurner + CW2 with Printed Voron Tap carriage (+40 g net over stock X-carriage for 50 mm "
            "MGN9H rail/block, PCB & magnets; -8.5 mm additional Y shift applied by printed_tap) = 438 g on-rail "
            "excl. hotend (484 g w/ Dragon HF)."
        ),
    },
    "xol_compact": {
        "preset_id": "xol_compact",
        "name": "XOL 2 Compact Dual-4010",
        "total_mass_g": 278.0,
        "cog_offset_mm": [0.0, -36.0, 10.0],
        "nozzle_offset_mm": [0.0, -47.0, -49.5],
        "mount_material": "pa12_cf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 650.0,
        "z_probe_type": "static_eddy",
        "default_hardware_summary": (
            "Official Xol Assembly STEP (60.4 cm³ ASA ~51 g) + Sherpa Mini w/ 36STH20 (115 g) + "
            "2×4010 blowers & 2510 fan (36.4 g) + HIWIN MGN12H carriage (54 g) + EBB36/probe/hardware (~22 g) = "
            "278 g on-rail excl. hotend (328 g w/ Rapido HF; ~274 g off-rail)."
        ),
    },
    "a4t_beacon": {
        "preset_id": "a4t_beacon",
        "envelope_mm": [70.0, 70.0, 73.0],
        "name": "A4T + WW-BMG/WWG2 + Static Beacon",
        "total_mass_g": 298.0,
        "cog_offset_mm": [0.0, -37.0, 8.0],
        "nozzle_offset_mm": [0.0, -47.35, -50.0],
        "mount_material": "ppa_cf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 1150.0,
        "z_probe_type": "static_eddy",
        "default_hardware_summary": (
            "Official A4T Cowling + HE Duct + Xol Carriage STEPs (71.8 cm³ ~60 g ASA) + WW-BMG/WWG2 (~134 g) + "
            "2×4010 blowers & Delta 2510 (36.4 g) + HIWIN MGN12H carriage (54 g) + Beacon/LEDs/hardware (~13 g) = "
            "298 g on-rail excl. hotend (344 g w/ Dragon HF; ~290 g off-rail)."
        ),
    },
    "dragon_burner": {
        "preset_id": "dragon_burner",
        "name": "Dragon Burner V8 (Orbiter 2 + Dual-4010)",
        "total_mass_g": 272.0,
        "cog_offset_mm": [0.0, -37.0, 4.5],
        "nozzle_offset_mm": [0.0, -43.0, -50.0],
        "mount_material": "pa12_cf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 720.0,
        "z_probe_type": "static_eddy",
        "default_hardware_summary": (
            "Official Dragon_Burner_v0.2_v8 STEP (27.7 cm³ core + ~18 cm³ MGN12H carriage = 37.5 g ABS) + "
            "Orbiter v2.0 (135 g) + 2×4010 blowers & 3010 fan (32 g) + HIWIN MGN12H carriage (54 g) + "
            "Beacon/hardware (~13.5 g) = 272 g on-rail excl. hotend (318 g w/ Dragon HF; ~264 g off-rail)."
        ),
    },
    "eva3": {
        "preset_id": "eva3",
        "name": "RatRig EVA 3 + Orbiter 2 + SuperPINDA",
        "total_mass_g": 340.0,
        # CoG is a CAD ESTIMATE, good to about +-8 mm, not a measurement: part centroids from the
        # EVA 3 STEP weighted by the masses in the summary below (extruder 135 g centred 57 mm
        # above the beam axis, printed core 95.5 g at +8, hotend 50 g at -20, carriage 34 g at +14).
        # It was (0, -14, -16), which put the CoG at heatsink height, below the beam.
        "cog_offset_mm": [0.0, -7.0, 26.0],
        # Nozzle from the EVA 3 CAD (Mosquito orifice 30.15 mm in front of the carriage bolt
        # pattern, 63.8 mm below its face = 43.8 mm below the beam axis on the top reference). Y is
        # stored 1.5 mm short because the default `klicky_inductive` probe shifts it by -1.5 mm.
        "nozzle_offset_mm": [0.0, -28.65, -43.8],
        "offset_datum_rail_mount": "top",
        "mount_material": "pet_cf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 550.0,
        "z_probe_type": "klicky_inductive",
        "envelope_mm": [67.7, 140.2, 145.6],
        "default_hardware_summary": (
            "Official EVA 3 Onshape CAD (113.7 cm³ printed core = 95.5 g ASA/PET-CF) + "
            "Orbiter 2.0 (135 g) + 5015 blower (27 g) + HIWIN MGN12C top carriage (34 g) + "
            "fasteners & probe (28.5 g) = 320 g on-rail w/ MGN12C (340 g in the 54 g MGN12H convention) "
            "excl. hotend (370 g dressed w/ Rapido 2 HF)."
        ),
    },
    "archetype_cpap": {
        "preset_id": "archetype_cpap",
        "envelope_mm": [59.7, 93.9, 134.1],
        "name": "Archetype Breakneck CPAP (Sherpa Micro)",
        "total_mass_g": 248.0,
        "cog_offset_mm": [0.0, -38.5, 12.0],
        "nozzle_offset_mm": [0.0, -45.0, -57.5],
        "mount_material": "ppa_cf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 950.0,
        "z_probe_type": "static_eddy",
        "cpap_blower_id": "ws7040_24v",
        "cpap_hose_id_mm": 19.0,
        "default_hardware_summary": (
            "Official Archetype Public CAD STEP (Breakneck v24: 81.5 cm³ printed core/duct/rear-bar ~68.4 g) + "
            "Sherpa Micro (105 g) + 2510 heatsink fan (6.4 g) + HIWIN MGN12H carriage (54 g) + Beacon & hardware "
            "(~14.3 g) + remote 19 mm CPAP hose = 248 g on-rail excl. hotend (344 g w/ Goliath Air; long Breakneck duct puts every long hotend's nozzle at Z -57.5 mm, "
            "4.5 mm under the duct lip and 2.5 mm under the Beacon, measured in the STEP)."
        ),
    },
    "monolith_toolhead_cpap": {
        "preset_id": "monolith_toolhead_cpap",
        "envelope_mm": [52, 56, 78],
        "name": "Monolith Toolhead (Belt-Coplanar CPAP + 37:2 Worm)",
        "total_mass_g": 218.0,
        "cog_offset_mm": [0.0, -28.0, -1.5],
        "nozzle_offset_mm": [0.0, -34.0, -52.0],
        "mount_material": "slm_aluminum",
        "body_construction": "cnc_monoblock",
        "internal_stiffness_n_per_mm": 2400.0,
        "z_probe_type": "static_eddy",
        "cpap_blower_id": "ws7040_24v",
        "cpap_hose_id_mm": 15.0,
        "shared_heatsink_cpap_duct": True,
        "belt_plane_z_offset_mm": -1.5,
        "default_hardware_summary": (
            "BOM V0.20 + CloakedWayne ~750 g 300 mm comparison: SLM AlSi10Mg main body w/ CPAP ducts-as-heatsink "
            "(~45 g) + SLM airflow shield (~3 g) + SLM Ti hotend brace (~7 g) + SLM/milled Al belt clamp (6.6 g / "
            "2.47 cm³) + 37:2 double-start worm w/ Bondtech plastic LGX/HGX gear & LDO-36STH17 (96 g; ~111 g w/ "
            "20 mm integrated-worm stepper) + LDO MGN12H Z2 (48.3 g) + rear Beacon RevH Normal & hardware (~12 g) "
            "= 218 g on-rail excl. hotend (270 g dressed w/ 52 g HF3 45 mm Al-block hotend)."
        ),
    },
    "microwaved_bowden": {
        "preset_id": "microwaved_bowden",
        "cpap_blower_id": "ws7040_24v",
        "cpap_hose_id_mm": 15.0,
        "name": "Microwaved Bowden SLM (CPAP + Beacon)",
        "total_mass_g": 130.0,
        "cog_offset_mm": [0.0, -23.8, -2.0],
        "nozzle_offset_mm": [0.0, -32.8, -35.5],
        "mount_material": "slm_aluminum",
        "body_construction": "cnc_monoblock",
        "internal_stiffness_n_per_mm": 5340.0,
        "z_probe_type": "static_eddy",
        "extruder_type": "bowden",
        "default_hardware_summary": (
            "Remote Bowden extruder (no onboard motor) — 130 g on-rail includes SLM 3D-printed AlSi10Mg body "
            "(43.4 g), SLM Ti-6Al-4V bottom brace & nozzle shield (2.9 g), LDO MGN12H carriage (48.3 g), "
            "Monolith SLM belt clamp (6.6 g Al / 19.7 g 316L SS), Beacon RevH & ECAS/fasteners (hotend added separately)."
        ),
    },
    "microwaved_bowden_chube": {
        "preset_id": "microwaved_bowden_chube",
        "cpap_blower_id": "ws7040_24v",
        "cpap_hose_id_mm": 15.0,
        "name": "Microwaved Bowden Chube V1 SLM (CPAP + Beacon)",
        "total_mass_g": 135.0,
        "cog_offset_mm": [0.0, -25.8, -3.0],
        "nozzle_offset_mm": [0.0, -35.8, -38.5],
        "mount_material": "slm_aluminum",
        "body_construction": "cnc_monoblock",
        "internal_stiffness_n_per_mm": 2990.0,
        "z_probe_type": "static_eddy",
        "extruder_type": "bowden",
        "default_hardware_summary": (
            "Remote Bowden extruder (no onboard motor) — 135 g on-rail includes SLM 3D-printed AlSi10Mg Chube V1 "
            "body (~55.9 g), LDO MGN12H carriage (48.3 g), Monolith SLM belt clamp (6.6 g Al / 19.7 g 316L SS), "
            "Beacon RevH & ECAS/fasteners (hotend added separately)."
        ),
    },
    "el_fuego": {
        "preset_id": "el_fuego",
        "name": "El Fuego SLM (CPAP + Sherpa Micro + Beacon)",
        # Designer's scale reading, not a parts sum: 362 g finished head off the rail (Chube Air fitted)
        # - 79 g dressed Chube Air - ~5 g loose leads + 48.3 g LDO MGN12H block = 326 g. The earlier
        # 262 g parts sum was ~64 g light. CoG not re-derived for the extra mass.
        "total_mass_g": 326.0,
        "cog_offset_mm": [0.0, -25.7, 2.0],
        "nozzle_offset_mm": [-0.3, -42.9, -63.7],
        "mount_material": "slm_aluminum",
        "body_construction": "cnc_monoblock",
        "internal_stiffness_n_per_mm": 1007.0,
        "z_probe_type": "static_eddy",
        "cpap_blower_id": "wm7575_220vac",
        "cpap_hose_id_mm": 19.0,
        "shared_heatsink_cpap_duct": True,
        "extruder_type": "direct_drive",
        "default_hardware_summary": (
            "Designer's scale reading: KhaymKhaym weighed his finished El Fuego at 362 g (Fusion estimate "
            "354 g; Monolith Discord, 2025-08-07) with the Agua Fuego SLM body, Burgo's metal SLM Sherpa Micro "
            "+ NEMA14 pancake, Chube Air, Beacon and loose leads, and no rail block. 326 g on-rail excl. "
            "hotend = 362 - 79 g dressed Chube Air - ~5 g leads + 48.3 g LDO MGN12H carriage. The 94.2 g "
            "3-part SLM CAD chassis (AlSi10Mg main body + Al belt plate + Ti extruder plate) leaves ~183 g "
            "for extruder, motor, Beacon and fasteners; a printed Sherpa Micro (~105 g w/ motor) is lighter. "
            "WM7575 CPAP (19 mm hose) w/ shared heatsink bleed. Hotend added separately; 3D mesh renders "
            "chassis only."
        ),
    },
    "takeoff_wc": {
        "preset_id": "takeoff_wc",
        "name": "Takeoff v2.2 WC SLM (Dual 3628 + LGX Lite Pro + Beacon)",
        # CAD parts sum on-rail excl. Chube Conduction (~90 g added separately):
        # 55.5 g SLM AlSi10Mg WC mainbody + 11.4 g Top Plate A + 24.0 g SLM ducts + 2.4 g belt clamps
        # + 64.4 g 2x Delta FFB03612EHNYCL 3628 + 187.0 g Bondtech LGX Lite Pro + 48.3 g LDO MGN12H
        # + 8.0 g Beacon RevH + ~19.0 g screws/90-deg water fittings/coolant = 420.0 g.
        "total_mass_g": 420.0,
        "cog_offset_mm": [0.0, -38.7, 7.9],
        "nozzle_offset_mm": [0.0, -42.0, -68.0],
        "mount_material": "slm_aluminum",
        "body_construction": "cnc_monoblock",
        "internal_stiffness_n_per_mm": 1588.0,
        "z_probe_type": "static_eddy",
        "extruder_type": "direct_drive",
        "extruder_gear_ratio": 13.5,
        "extruder_max_push_force_n": 68.6,
        "default_hardware_summary": (
            "Open-source SLM AlSi10Mg Takeoff v2.2 Water-Cooled toolhead (Kizime123/Takeoff-Toolhead, "
            "mainbody by TurtleCrawler): 55.5 g WC mainbody + 11.4 g Top Plate A + 24.0 g SLM ducts + "
            "2.4 g belt clamps + 2x Delta 3628 fans (64.4 g) + Bondtech LGX Lite Pro (187 g) + LDO MGN12H "
            "carriage (48.3 g) + Beacon RevH (8 g) + fasteners/water fittings (~19 g) = 420 g on-rail excl. "
            "hotend (Chube Conduction ~90 g added separately; Port 1 at [0, -19, -2] mm from MGN12H face)."
        ),
    },
    "vz_printhead_cnc": {
        "preset_id": "vz_printhead_cnc",
        "name": "VzBot Vz-Printhead CNC 6061 (HextrudORT Low + CPAP + Beacon)",
        "total_mass_g": 272.0,
        # CAD-exact datums about the X-beam (CF tube) axis, measured on the top-mounted MGN9H
        # (offset_datum_rail_mount="top": no builder top-mount shift is applied on a VzBot gantry).
        "cog_offset_mm": [1.9, -10.3, 13.4],
        "nozzle_offset_mm": [-0.1, -22.4, -54.2],
        "offset_datum_rail_mount": "top",
        "mount_material": "aluminum_6061_t6",
        "body_construction": "plate_sandwich_cf",
        "internal_stiffness_n_per_mm": 1200.0,
        "z_probe_type": "static_eddy",
        "cpap_blower_id": "ws7040_24v",
        "cpap_hose_id_mm": 15.0,
        "envelope_mm": [71.6, 102.3, 128.2],
        "default_hardware_summary": (
            "Mellow CNC Vz-Printhead: official v24 cage layout (top plate on the MGN9H, front/back pieces "
            "around the 20x20 CF tube, bottom plate, rear belt/cable pillar) modelled with 3.0 mm 6061-T6 "
            "CNC plates (40.8 g structural CAD cage) + CNC hotend adapter + ~5 g fasteners; Vz-HextrudORT Low "
            "CNC (47 g) w/ Moons NEMA14 (85 g), CPAP duct & 15 mm sliding mount (~26 g), Goliath 2510 shroud "
            "& fan (9 g), Beacon (7 g), endstop, cable holder & belt clips = 244 g on-rail w/ the real 26 g "
            "MGN9H (272 g in the 54 g MGN12H convention) excl. hotend; 340 g dressed w/ Goliath Air. Tet4 CMS "
            "of the bolted cage (0.58x seams)."
        ),
    },
    "vz_printhead_printed": {
        "preset_id": "vz_printhead_printed",
        "name": "VzBot Vz-Printhead Printed v24 (ABS/ASA, HextrudORT Low + CPAP + Beacon)",
        "total_mass_g": 276.0,
        "cog_offset_mm": [1.9, -10.3, 13.4],
        "nozzle_offset_mm": [-0.1, -22.4, -54.2],
        "offset_datum_rail_mount": "top",
        "mount_material": "abs_printed",
        "body_construction": "plate_sandwich_cf",
        "internal_stiffness_n_per_mm": 450.0,
        "z_probe_type": "static_eddy",
        "cpap_blower_id": "ws7040_24v",
        "cpap_hose_id_mm": 15.0,
        "envelope_mm": [71.6, 102.3, 128.2],
        "default_hardware_summary": (
            "Official VzBoT Vz-330_v1.2 printed v24 MGN9 cage, exact CAD: top plate 10.26 + back 8.69 + "
            "bottom 8.22 + front 3.25 + hotend adapter 2.23 cm^3 = 27.4 g ABS/ASA at VzBoT's 4-wall / "
            "40-50% infill (0.84 g/cm^3) + 4x M3 30 mm aluminium standoffs (6.4 g) + 17 heat-set inserts & "
            "screws (~8 g); same HextrudORT Low / CPAP / Beacon dressing as the CNC head = 248 g on-rail w/ "
            "the real MGN9H (276 g in the MGN12H convention) excl. hotend; 344 g dressed w/ Goliath Air. "
            "Tet4 CMS of the exact printed cage (0.32x printed multi-piece knockdown)."
        ),
    },
    "trinity_1_6_dav": {
        "preset_id": "trinity_1_6_dav",
        "name": "WV-Design Trinity 1.6 (Dragon Ace Volcano + Dual-3628)",
        "total_mass_g": 382.0,
        "cog_offset_mm": [0.0, -28.2, 3.6],
        "nozzle_offset_mm": [0.0, -32.74, -81.0],
        "mount_material": "ppa_cf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 1350.0,
        "z_probe_type": "static_eddy",
        "belt_plane_z_offset_mm": -0.3,
        "cpap_blower_id": "none",
        "extruder_type": "direct_drive",
        "extruder_gear_ratio": 6.25,
        "default_hotend_preset_id": "trianglelab_dragon_ace_volcano",
        "part_cooling_cfm": 20.0,
        "envelope_mm": [114.3, 62.9, 155.0],
        "default_hardware_summary": (
            "Official WV-design/Trinity-toolhead 1.6-stable STEP (Trinity DAV 1.6 - 10mm belts.STEP): "
            "monolithic unibody (65.94 cm³) + ducts_v3 (24.44 cm³) = 88.9 g in ABS-GF/PPA-CF (77.1 g ABS), "
            "FYSETC CNC Sherpa Mini v3 + Moons 36 mm pancake (135 g, 6.25:1), dual Delta FFB03612EHNYCL "
            "3628 12V 25 kHz PWM fans (64.4 g, ~20 CFM effective), Delta ASB02505SHA-AY6B 2510 HEF (6.4 g), "
            "Monolith SLM Al belt clamp (6.6 g), Beacon Rev H (8 g), fasteners/Apex clips (18 g) + HIWIN MGN12H "
            "(54 g) = 382 g on-rail excl. hotend (373 g off-rail dressed w/ 45 g DAV; dressed CoG Z -1.9 mm "
            "dead between MGN12H rail balls). Unibody wraps entire 23 mm DAV heatsink (Tet4 CMS of the printed unibody and ducts held by their CAD screws, no knockdown factor)."
        ),
    },
    "trinity_1_6_chube": {
        "preset_id": "trinity_1_6_chube",
        "name": "WV-Design Trinity 1.6 (Chube Compact + Dual-3628)",
        "total_mass_g": 394.0,
        "cog_offset_mm": [0.0, -28.5, 1.8],
        "nozzle_offset_mm": [0.0, -32.74, -81.18],
        "mount_material": "ppa_cf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 1350.0,
        "z_probe_type": "static_eddy",
        "belt_plane_z_offset_mm": -0.3,
        "cpap_blower_id": "none",
        "extruder_type": "direct_drive",
        "extruder_gear_ratio": 6.25,
        "default_hotend_preset_id": "chube_compact",
        "part_cooling_cfm": 20.0,
        "envelope_mm": [119.2, 60.9, 155.0],
        "default_hardware_summary": (
            "Official WV-design/Trinity-toolhead 1.6-stable STEP (Trinity Chube 1.6 - 10mm belts.step, "
            "Prooda/Martin Chube Compact variant): monolithic unibody (78.08 cm³) + wider ducts (24.23 cm³) "
            "= 100.7 g in ABS-GF/PPA-CF, FYSETC CNC Sherpa Mini v3 + Moons 36 mm pancake (135 g, 6.25:1), "
            "dual Delta FFB03612EHNYCL 3628 12V PWM fans (64.4 g, ~20 CFM effective), Delta 2510 HEF (6.4 g), "
            "Monolith SLM Al belt clamp (6.6 g), Beacon Rev H (8 g), fasteners/Apex clips (18 g) + HIWIN MGN12H "
            "(54 g) = 394 g on-rail excl. hotend (403 g off-rail dressed w/ 63 g Chube Compact; dressed CoG Z -5.9 mm). "
            "Unibody wraps upper 25.7 mm of Chube Compact Ti shell below its cooling cutouts (Tet4 CMS of the printed unibody and ducts held by their CAD screws, no knockdown factor)."
        ),
    },
    "p4t": {
        "preset_id": "p4t",
        "name": "P4T v1.4 Unibody (Dual-4010, Orbiter 2, PET-CF)",
        "total_mass_g": 369.0,
        "cog_offset_mm": [0.0, -21.4, 6.4],
        "nozzle_offset_mm": [0.0, -32.64, -76.0],
        "mount_material": "pet_cf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 1070.0,
        "z_probe_type": "static_eddy",
        "belt_plane_z_offset_mm": 0.0,
        "cpap_blower_id": "none",
        "extruder_type": "direct_drive",
        "extruder_gear_ratio": 7.5,
        "extruder_max_push_force_n": 92.0,
        "default_hotend_preset_id": "trianglelab_dragon_ace_volcano",
        "envelope_mm": [71.6, 69.3, 147.1],
        "default_hardware_summary": (
            "Official MonkeyBonkey22/P4T v1.4 STEP (P4T CAD V1.4.step): single-piece PET-CF unibody "
            "(87.20 cm³ = 96.6 g printed @ 6 walls / 6 top-bottom / 40% infill) + Orbiter 2 left/right braces "
            "(4.82 cm³ = 5.8 g) + 2x A4T backflow fan inserts (0.92 cm³ = 1.1 g) + Monolith Type 1 SLM Al "
            "belt clamp (6.6 g, up to 12 mm belts) + 10°-rear-tilted LDO Orbiter v2.0 (135 g, 7.5:1) + "
            "dual 4010 radial blowers (24 g) + rear 2510 axial HEF (6.4 g) + Beacon/Cartographer eddy probe "
            "(3.5 g, 26.0 mm behind nozzle) + stainless fasteners/inserts (35.7 g) + HIWIN MGN12H (54 g) = "
            "369 g on-rail excl. hotend (414 g dressed w/ 45 g Dragon Ace Volcano, CoG Y -22.6 mm / Z +0.4 mm "
            "inside the MGN12H block; 432 g w/ 63 g Chube Compact on shared Z -76.0 mm nozzle datum; designer "
            "solid-CAD total ~443 g / ~450 g IRL). Explicit bolted-assembly Tet4 CMS (4x M3x30 carriage + "
            "4x M2.5x40 hotend w/ 6 mm washers + brace screws, no knockdown factor)."
        ),
    },
    "rx_toolhead_v55": {
        "preset_id": "rx_toolhead_v55",
        "name": "RX Toolhead V5.5 (5015 Blower, Bambu H2S/H2D, PA12-CF)",
        "total_mass_g": 328.0,
        "cog_offset_mm": [1.4, -38.1, 14.5],
        "nozzle_offset_mm": [0.28, -57.42, -50.59],
        "mount_material": "pa12_cf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 578.0,
        "z_probe_type": "static_eddy",
        "belt_plane_z_offset_mm": 0.0,
        "cpap_blower_id": "none",
        "extruder_type": "direct_drive",
        "extruder_gear_ratio": 5.89,
        "extruder_max_push_force_n": 75.0,
        "default_hotend_preset_id": "bambu_h2d_hotend",
        "envelope_mm": [57.3, 93.2, 141.6],
        "default_hardware_summary": (
            "Official Raidy RX Toolhead V5.5 STEP (Printables #1779906, rx-h2sa1-gear-toolhead-5015-v552-4.step): "
            "137.4 cm³ printed PA12-CF/ABS chassis (Main Body + Back Electronics Housing + 2-piece MGN12H carriage "
            "+ Extruder Gearbox + magnetic Front Cover/duct + filament cutter arm + probe shield, ~115 g printed) "
            "+ Bambu H2S/A1 9:53 helical dual-drive gearset & P1S/X1C helical motor (92 g, rotation_distance 4.7979) "
            "+ single 5015 part-cooling blower (24.5 g) + side 2510 HEF (6.4 g) + rear BTT EBB36 CAN board (13 g) "
            "+ BTT Eddy/Beacon/Cartographer probe (5.5 g, 38.3 mm behind nozzle) + fasteners/magnets (17.6 g) "
            "+ HIWIN MGN12H (54 g) = 328 g on-rail excl. hotend (author scale-weighed 312 g off-rail dressed / "
            "366 g on-rail dressed w/ 38 g Bambu H2D hotend; 2 g heavier than 310 g Voron Downdraft). "
            "Fused-with-print-structure Tet4 CMS with per-part 3MF build directions (6 walls / 6 top-bottom / 50% infill)."
        ),
    },
    "uap_v6": {
        "preset_id": "uap_v6",
        "name": "UAP V6 CPAP (Smolboi, Sherpa 5:1 + SLM Clamp)",
        "total_mass_g": 312.0,
        "cog_offset_mm": [0.0, -28.0, 5.0],
        "nozzle_offset_mm": [0.0, -41.34, -69.61],
        "mount_material": "pet_cf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 1100.0,
        "z_probe_type": "static_eddy",
        "belt_plane_z_offset_mm": 0.0,
        "cpap_blower_id": "ws7040_24v",
        "cpap_hose_id_mm": 15.0,
        "extruder_type": "direct_drive",
        "extruder_gear_ratio": 5.0,
        "default_hotend_preset_id": "trianglelab_chc_xl",
        "envelope_mm": [55.6, 102.5, 147.3],
        "default_hardware_summary": (
            "Official Smolboi UAP-V6.step (Printables 1353685, UAP_V6_FDM_X): 95.37 cm³ printed PET-CF "
            "(~95-101 g across 7 parts) + Monolith SLM universal belt clamp (6.6 g Al, up to 10 mm belts) + "
            "integrated Sherpa fixed-idler 5:1 extruder w/ rear-mounted LDO-36STH20-1004 (105 g) + "
            "2510 heatsink fan (6.4 g) + Beacon/Cartographer (3.5 g) + fasteners (~40 g) + MGN12H (54 g) = "
            "312 g on-rail excl. hotend (360 g w/ 48 g Trianglelab CHC XL; 408 g w/ 96 g Goliath Air)."
        ),
    },
    "fiberstream_cpap": {
        "preset_id": "fiberstream_cpap",
        "name": "Fiberstream CPAP (RIDGA/BMG, ABS-GF25)",
        "total_mass_g": 298.0,
        "cog_offset_mm": [0.0, -25.0, 4.0],
        "nozzle_offset_mm": [0.0, -41.39, -69.84],
        "mount_material": "abs_gf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 920.0,
        "z_probe_type": "static_eddy",
        "belt_plane_z_offset_mm": 0.0,
        "cpap_blower_id": "ws7040_24v",
        "cpap_hose_id_mm": 18.0,
        "extruder_type": "direct_drive",
        "extruder_gear_ratio": 5.0,
        "default_hotend_preset_id": "mellow_goliath_air",
        "envelope_mm": [63.1, 90.9, 125.9],
        "default_hardware_summary": (
            "Official Dr. Rafi (Shamoon78) FIbre_Steam_RIDGA_Goliath_Mgn12_Cpap18.stp (remixed by Smolboi / "
            "Printables 1219174): 94.78 cm³ printed Qidi ABS-GF25 (87.2 g across 6 parts) + integrated "
            "RIDGA/BMG 5:1 extruder w/ rear-mounted LDO-36STH20-1004 (115 g) + 2510 heatsink fan (6.4 g) + "
            "Beacon/Cartographer (3.5 g) + fasteners/standoffs (31.9 g) + MGN12H (54 g) = 298 g on-rail excl. "
            "hotend (348 g w/ 50 g Peopoly Lancer Long; 394 g w/ 96 g Mellow Goliath Air; +~30 g w/ rear EBB36)."
        ),
    },
    "dreadnaught_cpap": {
        "preset_id": "dreadnaught_cpap",
        "name": "Dreadnaught Multicore CPAP v1 (Orbiter 2)",
        "total_mass_g": 321.0,
        "cog_offset_mm": [0.0, -20.6, 15.1],
        "nozzle_offset_mm": [0.0, -25.05, -86.8],
        "mount_material": "pet_cf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 1000.0,
        "z_probe_type": "static_eddy",
        "belt_plane_z_offset_mm": 0.0,
        "cpap_blower_id": "ws7040_24v",
        "cpap_hose_id_mm": 16.0,
        "extruder_type": "direct_drive",
        "extruder_gear_ratio": 7.5,
        "default_hotend_preset_id": "chube_air",
        "envelope_mm": [54.8, 68.5, 126.5],
        "default_hardware_summary": (
            "Official Thescarecow/Dreadnaught-Toolhead STEP (Dreadnaught Toolhead CPAP v1.02, Chube/Tricore "
            "assembly): core 32.19 + Chube-length ducts 30.63 + nut holder 3.52 + 2x 9 mm belt clamps 4.80 + "
            "Orb2 braces 3.76 = 74.89 cm³ -> 79.2 g in annealed PET-CF (1.29 g/cm³ x 0.82 fill), 51 CAD "
            "fasteners 5.48 cm³ = 43.0 g, Orbiter 2 (135 g, 7.5:1), Delta 2510 heatsink fan (6.4 g), Beacon "
            "(3.3 g), HIWIN MGN12H (54 g) = 321 g on-rail excl. hotend (400 g w/ 79 g Chube Air; dressed CoG "
            "inside the carriage block, matching the designer's CoM render). Hotend is underslung: its axis (the "
            "4x M3 bolt-pattern centre) is 2.05 mm in front of the carriage bolt face and the seat 20.8 mm below "
            "the block centre; Chube Air / Tricorn Long (66 mm) put the nozzle at Z -86.8 mm, 2.3 mm under the "
            "duct lip. CMS of the separate printed bodies (6 walls, 40 % infill) joined by their CAD screws, no knockdown factor. Extruder CoM is an estimate (no Orbiter CAD in the "
            "STEP). Designer scale photos: 309 g printed beta + Chube "
            "Conduction + Orbiter off-rail; 350-416 g fully loaded with a metal body (PrintDB). 16 mm CPAP "
            "hose boss with a 13.8 mm bore."
        ),
    },
    "sheethead": {
        "preset_id": "sheethead",
        "name": "Sheethead Sheet-Metal CPAP (Nicorn, Orbiter 2 + MGN12H)",
        "total_mass_g": 295.0,
        "cog_offset_mm": [0.0, -30.5, 17.0],
        "nozzle_offset_mm": [0.0, -44.61, -55.7],
        "mount_material": "aluminum_5052_sheet",
        "body_construction": "plate_sandwich_cf",
        "internal_stiffness_n_per_mm": 2200.0,
        "z_probe_type": "static_eddy",
        "belt_plane_z_offset_mm": 0.0,
        "cpap_blower_id": "ws7040_24v",
        "cpap_hose_id_mm": 15.0,
        "extruder_type": "direct_drive",
        "extruder_gear_ratio": 7.5,
        "default_hotend_preset_id": "mellow_goliath_air",
        "envelope_mm": [64.1, 94.5, 112.8],
        "default_hardware_summary": (
            "Official Nicorn Sheethead_VZDuct v1.step (Printables 1748827): 6 laser-cut Al 5052 plates "
            "(4 mm Top/Bottom/Carrier/2x Clamp + 2 mm Shim = 59.5 g) + 4x M3x5x27 standoffs (3.6 g) = "
            "62.9 g Tet10 bolted structural chassis + ~10 g M3/M2.5 fasteners + 26 g printed VZDuct CPAP "
            "duct + 135 g Orbiter 2/2.5 + ~7 g probe/ADXL + 54 g MGN12H = 295 g on-rail excl. hotend "
            "(~350-360 g w/ Rapido UHF, Contender UHF, or Goliath Air). Port 1 hotend seat on Top_plate "
            "underside at (0, -21.61, +13.5) mm from MGN12H bolt face."
        ),
    },
    "sphinx_tlw": {
        "preset_id": "sphinx_tlw",
        "name": "Sphinx tLW CPAP (Sherpa Mini, Micro Bowden)",
        "total_mass_g": 369.0,
        "cog_offset_mm": [0.0, -13.6, 5.4],
        "nozzle_offset_mm": [0.0, -33.0, -84.49],
        "mount_material": "pet_cf_printed",
        "body_construction": "compact_cage",
        "internal_stiffness_n_per_mm": 900.0,
        "z_probe_type": "static_eddy",
        "cpap_blower_id": "ws7040_24v",
        "cpap_hose_id_mm": 15.0,
        "shared_heatsink_cpap_duct": True,
        "extruder_type": "direct_drive",
        "extruder_gear_ratio": 5.0,
        "default_hotend_preset_id": "mellow_goliath_air",
        "envelope_mm": [65.0, 81.7, 140.2],
        "default_hardware_summary": (
            "Official riley-github/Sphinx-Toolhead STEP (voron_sphinx_tLW.step, Goliath main body; seven "
            "printed solids, 166.4 cm³): main body 96.0 + rear CPAP duct 31.9 + extruder plate 14.3 + Sherpa "
            "bracket 15.8 + mid support 6.1 + 2 belt clamps 2.3 cm³ = 166 g in ABS-CF at the designer's slicer "
            "masses (8 walls, 40 % infill; extruder plate capped at its 15.9 g solid mass), Sherpa Mini w/ "
            "36STH20 (115 g, 5:1), HIWIN MGN12H (54 g), Beacon (3.3 g), 64 BOM fasteners and inserts (~30 g, "
            "extrapolated from ISO 7380 masses; none are in the CAD) = 369 g on-rail excl. hotend (454 g w/ "
            "85 g Goliath Air). The body wraps the X beam: main body in front of the carriage, extruder plate "
            "over the beam, CPAP duct behind it. The main body bolts straight to the MGN12H block and carries "
            "the hotend seat, so it takes the one-piece printed CMS treatment (0.55x); the six bolted-on parts "
            "add 3-6 % to its translational port stiffness. Hotend axis 10 mm in front of the carriage bolt "
            "face; each hotend has its own main body and the ducts are shared, so the nozzle sits on one datum, "
            "Z -84.49 mm, 2.9 mm under the duct outlets (Goliath seat at Z -15.25 mm + 69.24 mm Goliath Air). "
            "Extruder CoM is an estimate (no Sherpa CAD in the STEP); with a 62 g Tricorn the dressed CoG "
            "computes 1.3 mm from the designer's Onshape value, which sits 0.4 mm from the carriage block "
            "centre. Designer's Onshape total: 410 g with Tricorn and CNC Sherpa Mini (selection not shown); "
            "no scale reading exists. Modelled in PET-CF15, the catalog entry nearest ABS-CF's 5.2 GPa. "
            "19 mm CPAP hose socket (15 mm ID hose assumed); WS7040 or WS9290 duct options. Micro-bowden "
            "Sherpa Mini rides on the toolhead."
        ),
    },
    "heavy_uhf_long": {
        "preset_id": "heavy_uhf_long",
        "name": "Heavy Long-Nozzle UHF Toolhead",
        "total_mass_g": 475.0,
        "cog_offset_mm": [0.0, -44.0, -34.0],
        "nozzle_offset_mm": [0.0, -46.0, -78.0],
        "mount_material": "abs_printed",
        "body_construction": "multi_piece_clamshell",
        "internal_stiffness_n_per_mm": 250.0,
        "z_probe_type": "static_eddy",
        "default_hardware_summary": (
            "Worst-case heavy direct-drive extruder, multi-blower UHF ABS shroud, long-nozzle drop spacer, "
            "MGN12H carriage (54 g) & static eddy probe = 475 g on-rail excl. hotend (hotend added separately)."
        ),
    },
}

# Remote CPAP part-cooling blower catalog (Monolith3D ducted flow & exhaust-heating benchmarks)
CPAP_BLOWER_CATALOG: dict[str, dict[str, Any]] = {
    "none": {
        "id": "none",
        "name": "Onboard Toolhead Fans (No CPAP)",
        "short_name": "Onboard Fans",
        "ducted_max_dm3_s": 0.0,
        "ducted_max_cfm": 0.0,
        "min_stable_pwm_pct": 0.0,
        "exhaust_heating_at_100pct_c": 0.0,
        "max_static_pressure_pa": 0.0,
        "voltage_v": 24.0,
        "acoustic_profile": "standard",
        "cost_usd": 0.0,
        "notes": "Uses HotendSpec.part_cooling_cfm directly without remote CPAP hose dynamics.",
    },
    "ws7040_24v": {
        "id": "ws7040_24v",
        "name": "WS7040-24-V200 Brushless CPAP (5.8 dm³/s)",
        "short_name": "WS7040 24V",
        "ducted_max_dm3_s": 5.8,
        "ducted_max_cfm": 12.29,
        "min_stable_pwm_pct": 18.0,
        "exhaust_heating_at_100pct_c": 5.5,
        "max_static_pressure_pa": 6500.0,
        "voltage_v": 24.0,
        "acoustic_profile": "moderate",
        "cost_usd": 42.0,
        "printdb_id": "components/fans/ws7040-24-v200-cpap",
        "notes": "Monolith benchmarked 5.8 dm³/s ducted max (~12.3 CFM) with +5.5 °C exhaust heating at 100% PWM.",
    },
    "wm9290_24v": {
        "id": "wm9290_24v",
        "name": "WM9290-24V Brushless CPAP (9.2 dm³/s, Quietest)",
        "short_name": "WM9290 24V",
        "ducted_max_dm3_s": 9.2,
        "ducted_max_cfm": 19.49,
        "min_stable_pwm_pct": 12.0,
        "exhaust_heating_at_100pct_c": 4.2,
        "max_static_pressure_pa": 7500.0,
        "voltage_v": 24.0,
        "acoustic_profile": "quiet",
        "cost_usd": 78.0,
        "printdb_id": "components/fans/wm9290-24v-cpap",
        "notes": "Monolith benchmarked 9.2 dm³/s ducted max (~19.5 CFM), smooth control down to 1.0 dm³/s at 25% PWM, quietest acoustic spectrum.",
    },
    "wm7575_220vac": {
        "id": "wm7575_220vac",
        "name": "WM7575-220VAC High-Output CPAP (11.6 dm³/s)",
        "short_name": "WM7575 AC",
        "ducted_max_dm3_s": 11.6,
        "ducted_max_cfm": 24.58,
        "min_stable_pwm_pct": 20.0,
        "exhaust_heating_at_100pct_c": 6.8,
        "max_static_pressure_pa": 9000.0,
        "voltage_v": 220.0,
        "acoustic_profile": "loud_hf",
        "cost_usd": 95.0,
        "printdb_id": "components/fans/wm7575-220vac-cpap",
        "notes": "Monolith benchmarked 11.6 dm³/s ducted max (~24.6 CFM) with loud high-frequency acoustic spectrum.",
    },
}

# Active PTC chamber heater duct kits (Monolith3D Builder / SLM_Chamber_Heater_Ducts)
CHAMBER_HEATER_CATALOG: dict[str, dict[str, Any]] = {
    "none": {
        "id": "none",
        "name": "Passive Bed Heating Only (No Active Heater)",
        "short_name": "None (Passive)",
        "power_w": 0.0,
        "voltage_v": 0.0,
        "fan_count": 0,
        "fan_size": "none",
        "ptc_dims_mm": (0.0, 0.0),
        "circulation_cfm": 0.0,
        "cost_usd": 0.0,
        "notes": "Chamber heated solely by bed convection/radiation.",
    },
    "monolith_100w_ptc": {
        "id": "monolith_100w_ptc",
        "name": "Monolith 100W 24V SLM PTC Heater (2× 3628 Fans)",
        "short_name": "Monolith 100W PTC",
        "power_w": 100.0,
        "voltage_v": 24.0,
        "fan_count": 2,
        "fan_size": "3628",
        "ptc_dims_mm": (98.0, 32.0),
        "circulation_cfm": 14.0,
        "cost_usd": 58.0,
        "printdb_id": "assemblies/printers/monolith-chamber-heater-100w-slm",
        "notes": "Monolith Builder 100W 24V PTC (98x32 mm) + SLM duct + 2x 3628 fans + 4x M3x15 F-F standoffs (panel or extrusion mount).",
    },
    "qidi_plus4_400w_ptc": {
        "id": "qidi_plus4_400w_ptc",
        "name": "Qidi Plus 4 400W AC PTC Chamber Heater (Drop-In)",
        "short_name": "Qidi Plus 4 400W PTC",
        "power_w": 400.0,
        "voltage_v": 120.0,
        "fan_count": 1,
        "fan_size": "6025",
        "ptc_dims_mm": (130.0, 50.0),
        "circulation_cfm": 18.0,
        "cost_usd": 55.0,
        "printdb_id": "assemblies/printers/qidi-plus4-400w-ptc-chamber-heater",
        "notes": "Qidi Plus 4 2nd-gen 400W AC mains PTC chamber heater module with integrated 24V circulation fan; drop-in rear-panel retrofit (Mitsulith Trident 250).",
    },
    "monolith_500w_ptc": {
        "id": "monolith_500w_ptc",
        "name": "Monolith 500W AC SLM PTC Heater (2× 5032 Fans)",
        "short_name": "Monolith 500W PTC",
        "power_w": 500.0,
        "voltage_v": 120.0,
        "fan_count": 2,
        "fan_size": "5032",
        "ptc_dims_mm": (140.0, 50.0),
        "circulation_cfm": 32.0,
        "cost_usd": 115.0,
        "printdb_id": "assemblies/printers/monolith-chamber-heater-500w-slm",
        "notes": "Monolith Builder 500W AC PTC (140x50 mm) + SLM duct + 2x 5032 fans + 4x M3x15 F-F standoffs (panel, fixed, or flying gantry mount).",
    },
}


class BedSpec(BaseModel):
    """Heated print bed & Z-axis mechanism."""

    size_mm: tuple[float, float] = (300.0, 300.0)
    plate_material: str = "mic6_aluminum"
    plate_thickness_mm: float = Field(8.0, gt=1.0)
    heater_power_w: float = Field(600.0, gt=50.0)
    mass_g: float = Field(2400.0, gt=100.0)
    z_drive: ZDriveType = "belted_quad_z"
    z_rail_profile: ZRailProfileType = Field(
        "mgn12_rail",
        description="Z-axis vertical guideway profile: mgn12_rail, mgn9_rail, steel_rod_8mm/10mm/12mm, or none",
    )
    z_leadscrew_type: ZLeadscrewType = Field(
        "auto",
        description="Z-axis drive screw/belt mechanism (auto resolves from z_drive)",
    )
    target_temp_c: float = Field(
        60.0, ge=20.0, le=160.0,
        description="Heated bed target temperature (C). Omit to use the selected filament's bed temperature.",
    )
    mount_type: BedMountType = Field(
        "kinematic_3pt",
        description=(
            "Bed frame attachment constraint: kinematic_3pt, whopping_pochard_kinematic, "
            "trident_3pt_standoffs, cnc_kelvin_magnetic, captive_belleville_kinematic, "
            "dual_leaf_ti_kinematic, spherical_3pt_ratrig, craz_kinematic_ge5c, rigid_4pt, "
            "floating_4pt, silicone_4pt, silicone_4pt_clamped, springs_3pt, or springs_4pt"
        ),
    )
    subframe_style: BedSubframeStyleType = Field(
        "auto",
        description=(
            "Physical bed subframe / Z-carrier architecture (auto resolves from z_drive, mount_type, "
            "and frame profile): voron_24_twin_2020, trident_t_subframe, v0_cantilever_1515, "
            "ratrig_vcore_3pt, vzbot_4rod_carrier, craz_wishbone, or generic_twin_rail"
        ),
    )

    @model_serializer(mode="wrap")
    def _serialize_bed(self, handler: SerializerFunctionWrapHandler):
        # An omitted setpoint selects the filament profile, even when the explicit
        # setpoint equals the 60 °C fallback used by standalone solvers.
        data = handler(self)
        if "target_temp_c" not in self.model_fields_set:
            data.pop("target_temp_c", None)
        return data

    @property
    def effective_z_leadscrew_type(self) -> str:
        """Resolve 'auto' Z-drive mechanism from z_drive architecture."""
        if self.z_leadscrew_type != "auto":
            return self.z_leadscrew_type
        if self.z_drive == "belted_quad_z":
            return "gt2_6mm_z_belt"
        if self.z_drive == "leadscrew_triple":
            return "tr8x4_pom"
        return "tr8x8_pom"


MACHINE_ISSUE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "id": "belt_tension_mismatch_pct",
        "label": "CoreXY A/B Belt Tension Mismatch",
        "unit": "%",
        "kind": "float",
        "min": 0.0,
        "max": 60.0,
        "step": 1.0,
        "default": 0.0,
        "shaketune_symptoms": "COMPARE_BELTS A/B peak split & lower similarity %; cross-axis secondary peaks on X and Y graphs.",
        "fix_hint": "Equalize A and B belt tension to within +/-2 Hz on a 150 mm pluck span.",
    },
    {
        "id": "umbilical_rubbing",
        "label": "Umbilical Rubbing Contact",
        "unit": "mode",
        "kind": "enum",
        "options": ["none", "x_beam", "frame_panel", "gantry_belt"],
        "default": "none",
        "shaketune_symptoms": "High AXES_MAP motion noise (600–1100 mm/s^2, 'Too high!') while stationary MEASURE_AXES_NOISE stays 20–40 mm/s^2; broadened damping.",
        "fix_hint": "Add PUG/gland strain relief or shorten/arch Nitinol wire so the braided umbilical clears the X-beam, panels, and belts.",
    },
    {
        "id": "loose_toolhead_board",
        "label": "Loose Toolhead Board / ADXL Mount",
        "unit": "0-1",
        "kind": "float",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "shaketune_symptoms": "Prominent 80–150 Hz sensor-only peak pulling Shake&Tune from MZV to 2HUMP_EI/3HUMP_EI, elevated AXES_MAP angle error & rattle noise.",
        "fix_hint": "Tighten PCB mounting screws, replace stripped heat-set inserts, or re-test with a rigid nozzle-mounted ADXL345.",
    },
    {
        "id": "tap_play_um",
        "label": "Voron Tap / Carriage Rail Play",
        "unit": "um",
        "kind": "float",
        "min": 0.0,
        "max": 250.0,
        "step": 5.0,
        "default": 0.0,
        "shaketune_symptoms": "Lower X/Y stiffness, amplified 110–140 Hz Tap rattle peak, degraded Z-repeatability, and increased nozzle-tip whip.",
        "fix_hint": "Inspect Tap MGN9H rail preload (Z1), tighten carriage screws, check N52H magnets, or upgrade to CNC Tap / static Beacon/Cartographer.",
    },
    {
        "id": "loose_pulley_grub_screw",
        "label": "Loose Motor Pulley Grub Screw",
        "unit": "0-1",
        "kind": "float",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "shaketune_symptoms": "Severe COMPARE_BELTS A/B asymmetry & dropped similarity, broadened low-side resonance shoulder, sudden backlash clicks in AXES_MAP.",
        "fix_hint": "Align pulley grub screw onto the motor shaft flat and re-torque with medium threadlocker (Loctite 243).",
    },
    {
        "id": "gantry_racking_mm",
        "label": "Out-of-Square / Racked Gantry",
        "unit": "mm",
        "kind": "float",
        "min": 0.0,
        "max": 10.0,
        "step": 0.25,
        "default": 0.0,
        "shaketune_symptoms": "Unequal A/B belt loading in COMPARE_BELTS, elevated Y-axis damping & binding friction, asymmetric low-frequency shoulders.",
        "fix_hint": "De-rack the gantry: loosen XY-joint fasteners with belts detached, square X-beam against front idlers, then re-tension A/B belts evenly.",
    },
    {
        "id": "binding_rail_n",
        "label": "Binding / Misaligned Linear Rail",
        "unit": "N",
        "kind": "float",
        "min": 0.0,
        "max": 25.0,
        "step": 0.5,
        "default": 0.0,
        "shaketune_symptoms": "Artificially high damping ratio (broad flat PSD peak), elevated motion noise, and reduced stepper torque margin / skipped-step risk.",
        "fix_hint": "Clean and re-lubricate rail carriage with EP1/EP2 grease, check rail parallelism/mounting flatness, and verify block preload.",
    },
]


class MachineIssuesSpec(BaseModel):
    """Composable real-world mechanical & assembly fault simulator (all default to 0 / 'none')."""

    belt_tension_mismatch_pct: float = Field(
        0.0,
        ge=0.0,
        le=60.0,
        description="CoreXY A/B belt tension imbalance percentage (+/- mismatch/2 % on A vs B)",
    )
    umbilical_rubbing: UmbilicalRubbingType = Field(
        "none",
        description="Umbilical rubbing contact surface: none, x_beam, frame_panel, or gantry_belt",
    )
    loose_toolhead_board: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Severity (0.0 = tight, 1.0 = severely loose) of toolhead PCB / ADXL mounting looseness",
    )
    tap_play_um: float = Field(
        0.0,
        ge=0.0,
        le=250.0,
        description="Mechanical clearance / radial play in Voron Tap sliding rail or carriage seat (um)",
    )
    loose_pulley_grub_screw: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Severity (0.0 = tight, 1.0 = heavily slipping) of a loose XY drive pulley grub screw",
    )
    gantry_racking_mm: float = Field(
        0.0,
        ge=0.0,
        le=10.0,
        description="Out-of-square CoreXY gantry racking skew between left and right Y-carriages (mm)",
    )
    binding_rail_n: float = Field(
        0.0,
        ge=0.0,
        le=25.0,
        description="Excess Coulomb drag force from a binding, dry, or misaligned linear rail (N)",
    )

    @property
    def has_any_active(self) -> bool:
        return bool(
            self.belt_tension_mismatch_pct > 0.0
            or self.umbilical_rubbing != "none"
            or self.loose_toolhead_board > 0.0
            or self.tap_play_um > 0.0
            or self.loose_pulley_grub_screw > 0.0
            or self.gantry_racking_mm > 0.0
            or self.binding_rail_n > 0.0
        )

    def to_compact_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.belt_tension_mismatch_pct > 0.0:
            out["belt_tension_mismatch_pct"] = self.belt_tension_mismatch_pct
        if self.umbilical_rubbing != "none":
            out["umbilical_rubbing"] = self.umbilical_rubbing
        if self.loose_toolhead_board > 0.0:
            out["loose_toolhead_board"] = self.loose_toolhead_board
        if self.tap_play_um > 0.0:
            out["tap_play_um"] = self.tap_play_um
        if self.loose_pulley_grub_screw > 0.0:
            out["loose_pulley_grub_screw"] = self.loose_pulley_grub_screw
        if self.gantry_racking_mm > 0.0:
            out["gantry_racking_mm"] = self.gantry_racking_mm
        if self.binding_rail_n > 0.0:
            out["binding_rail_n"] = self.binding_rail_n
        return out


PrintSettingsModeType = Literal["asset_default", "custom"]
PrintSettingsPresetType = Literal[
    "voron_standard",
    "lightweight",
    "structural",
    "monolith_heavy",
    "solid",
    "custom",
]

PRINT_SETTINGS_PRESETS: dict[str, dict[str, Any]] = {
    "voron_standard": {
        "id": "voron_standard",
        "name": "Voron Standard (4w / 5tb / 40%)",
        "walls": 4,
        "top_bottom_layers": 5,
        "infill_pct": 40.0,
        "line_width_mm": 0.40,
        "layer_height_mm": 0.20,
    },
    "lightweight": {
        "id": "lightweight",
        "name": "Lightweight (2w / 3tb / 15%)",
        "walls": 2,
        "top_bottom_layers": 3,
        "infill_pct": 15.0,
        "line_width_mm": 0.40,
        "layer_height_mm": 0.20,
    },
    "structural": {
        "id": "structural",
        "name": "Structural (5w / 6tb / 60%)",
        "walls": 5,
        "top_bottom_layers": 6,
        "infill_pct": 60.0,
        "line_width_mm": 0.40,
        "layer_height_mm": 0.20,
    },
    "monolith_heavy": {
        "id": "monolith_heavy",
        "name": "Monolith Heavy (6w / 6tb / 80%)",
        "walls": 6,
        "top_bottom_layers": 6,
        "infill_pct": 80.0,
        "line_width_mm": 0.45,
        "layer_height_mm": 0.20,
    },
    "solid": {
        "id": "solid",
        "name": "Solid (8w / 8tb / 100%)",
        "walls": 8,
        "top_bottom_layers": 8,
        "infill_pct": 100.0,
        "line_width_mm": 0.40,
        "layer_height_mm": 0.20,
    },
}


class PartPrintOverrideSpec(BaseModel):
    """Per-part / per-zone FDM slicer settings override (explicit unit suffixes)."""

    walls: int = Field(4, ge=1, le=20)
    top_bottom_layers: int = Field(5, ge=1, le=20)
    infill_pct: float = Field(40.0, ge=0.0, le=100.0)
    line_width_mm: float | None = Field(None, ge=0.20, le=1.20)
    layer_height_mm: float | None = Field(None, ge=0.05, le=0.60)


class PrintSettingsSpec(BaseModel):
    """Runtime FDM printed-part slicer settings (walls, top/bottom skins, gyroid infill).

    When ``mode == "asset_default"`` and ``part_overrides`` is empty, every baked CAD
    superelement keeps exact 1.0x scaling (bit-identical to its baked reference).
    """

    mode: PrintSettingsModeType = "asset_default"
    preset: PrintSettingsPresetType = "voron_standard"
    walls: int = Field(4, ge=1, le=20)
    top_bottom_layers: int = Field(5, ge=1, le=20)
    infill_pct: float = Field(40.0, ge=0.0, le=100.0)
    line_width_mm: float = Field(0.40, ge=0.20, le=1.20)
    layer_height_mm: float = Field(0.20, ge=0.05, le=0.60)
    part_overrides: dict[str, PartPrintOverrideSpec] = Field(default_factory=dict)

    @property
    def is_default_noop(self) -> bool:
        """True when all baked assets must retain exact 1.0x scaling."""
        return self.mode == "asset_default" and not self.part_overrides

    def resolve_for_part(self, *keys: str | None):
        """Return effective SI :class:`PrintSettings` for the first matching key, or ``None`` if no-op."""
        from printsim.fea.print_structure import PrintSettings

        override: PartPrintOverrideSpec | None = None
        if self.part_overrides:
            for k in keys:
                if k and k in self.part_overrides:
                    override = self.part_overrides[k]
                    break
        if override is not None:
            lw_mm = override.line_width_mm if override.line_width_mm is not None else self.line_width_mm
            lh_mm = override.layer_height_mm if override.layer_height_mm is not None else self.layer_height_mm
            return PrintSettings(
                walls=int(override.walls),
                top_bottom_layers=int(override.top_bottom_layers),
                infill_fraction=float(override.infill_pct) / 100.0,
                line_width_m=float(lw_mm) * 1e-3,
                layer_height_m=float(lh_mm) * 1e-3,
            )
        if self.mode == "asset_default":
            return None
        return PrintSettings(
            walls=int(self.walls),
            top_bottom_layers=int(self.top_bottom_layers),
            infill_fraction=float(self.infill_pct) / 100.0,
            line_width_m=float(self.line_width_mm) * 1e-3,
            layer_height_m=float(self.layer_height_mm) * 1e-3,
        )

    def resolve_subpart_overrides(self, prefix: str = "cad_th_") -> dict[str, Any]:
        """Return ``{subpart_name: PrintSettings}`` for any per-subpart overrides matching ``prefix``."""
        if not self.part_overrides:
            return {}
        from printsim.fea.print_structure import PrintSettings

        out: dict[str, Any] = {}
        for k, ov in self.part_overrides.items():
            sp_name = k[len(prefix):] if (prefix and k.startswith(prefix)) else k
            lw_mm = ov.line_width_mm if ov.line_width_mm is not None else self.line_width_mm
            lh_mm = ov.layer_height_mm if ov.layer_height_mm is not None else self.layer_height_mm
            out[sp_name] = PrintSettings(
                walls=int(ov.walls),
                top_bottom_layers=int(ov.top_bottom_layers),
                infill_fraction=float(ov.infill_pct) / 100.0,
                line_width_m=float(lw_mm) * 1e-3,
                layer_height_m=float(lh_mm) * 1e-3,
            )
        return out

    def to_compact_dict(self) -> dict[str, Any]:
        if self.is_default_noop and self.preset == "voron_standard":
            return {}
        data = self.model_dump(mode="json")
        if not self.part_overrides:
            data.pop("part_overrides", None)
        return data


class SubsystemIsolationSpec(BaseModel):
    """Diagnostic subsystem idealization switches for isolating shaper limiters.

    When a flag is ``True``, that subsystem's elastic compliance (and any associated
    accel/resonance limiter) is idealized (made rigid) while preserving real moving
    masses on all active subsystems. All flags default to ``False`` (full realistic
    machine).
    """

    rigid_frame: bool = Field(
        default=False,
        description="Idealize frame extrusions, corner joints, panels, bracing, and benchtop feet.",
    )
    rigid_gantry: bool = Field(
        default=False,
        description="Idealize X-beam, Y-rails, carriages, XY joints, and gantry brackets (preserves moving mass).",
    )
    rigid_belts: bool = Field(
        default=False,
        description="Idealize belt cord/tooth stretch, A/B tension mismatch, whip/slack, and belt accel cap.",
    )
    rigid_motors: bool = Field(
        default=False,
        description="Idealize motor electromagnetic stiffness, reflected rotor inertia, and motor torque cap.",
    )
    rigid_toolhead: bool = Field(
        default=False,
        description="Idealize toolhead mount, hotend clamp, nozzle stem, PCB modes, and umbilical noise (preserves mass).",
    )
    rigid_bed: bool = Field(
        default=False,
        description="Idealize bed support beams, bed mounts, and Z-drive / Z-guide compliance.",
    )

    def active_rigid_subsystems(self) -> list[str]:
        """Return canonical short names for all idealized subsystems."""
        out: list[str] = []
        if self.rigid_frame:
            out.append("frame")
        if self.rigid_gantry:
            out.append("gantry")
        if self.rigid_belts:
            out.append("belts")
        if self.rigid_motors:
            out.append("motors")
        if self.rigid_toolhead:
            out.append("toolhead")
        if self.rigid_bed:
            out.append("bed")
        return out

    def is_active(self) -> bool:
        """Return True when at least one subsystem is idealized."""
        return bool(self.active_rigid_subsystems())

    def to_compact_dict(self) -> dict[str, bool]:
        """Serialize only flags that are explicitly True."""
        return {
            k: True
            for k in (
                "rigid_frame",
                "rigid_gantry",
                "rigid_belts",
                "rigid_motors",
                "rigid_toolhead",
                "rigid_bed",
            )
            if getattr(self, k)
        }


class PrinterSpec(BaseModel):
    """Root declarative specification for a complete 3D printer design."""

    name: str = "Custom 3D Printer"
    description: str = ""
    architecture: Architecture = "corexy"
    frame: FrameSpec = Field(default_factory=FrameSpec)
    gantry: GantrySpec = Field(default_factory=GantrySpec)
    kinematics: KinematicsSpec = Field(default_factory=KinematicsSpec)
    toolhead: ToolheadSpec = Field(default_factory=ToolheadSpec)
    bed: BedSpec = Field(default_factory=BedSpec)
    issues: MachineIssuesSpec = Field(
        default_factory=MachineIssuesSpec,
        description="Optional mechanical/assembly fault simulator (all default to 0 / 'none')",
    )
    print_settings: PrintSettingsSpec = Field(
        default_factory=PrintSettingsSpec,
        description="Runtime FDM printed-part slicer settings (walls, top/bottom skins, gyroid infill)",
    )
    custom_meshes: list[CustomMeshSpec] = Field(default_factory=list)
    model_overrides: ModelOverridesSpec = Field(default_factory=ModelOverridesSpec)
    subsystem_isolation: SubsystemIsolationSpec = Field(
        default_factory=SubsystemIsolationSpec,
        description="Optional diagnostic subsystem idealization (rigidify non-focus subsystems for shaper isolation)",
    )
    use_cad_superelements: bool = Field(
        default=True,
        description="Use pre-baked 3D CAD Craig-Bampton superelements for toolheads/hotends when available",
    )

    @field_validator("model_overrides", mode="before")
    @classmethod
    def _coerce_none_model_overrides(cls, v: Any) -> Any:
        return {} if v is None else v

    @field_validator("subsystem_isolation", mode="before")
    @classmethod
    def _coerce_none_subsystem_isolation(cls, v: Any) -> Any:
        return {} if v is None else v

    @field_validator("issues", mode="before")
    @classmethod
    def _coerce_none_issues(cls, v: Any) -> Any:
        return {} if v is None else v

    @field_validator("print_settings", mode="before")
    @classmethod
    def _coerce_none_print_settings(cls, v: Any) -> Any:
        return {} if v is None else v

    @property
    def effective_belt_tension_mismatch_pct(self) -> float:
        """Combined CoreXY A/B belt tension mismatch from gantry.belt and issues.

        An instrumented load-cell tensioner equalizes A/B pretension in Newtons to within <= 1.0%.
        """
        raw = min(
            60.0,
            max(0.0, float(self.gantry.belt.tension_mismatch_pct))
            + max(0.0, float(self.issues.belt_tension_mismatch_pct)),
        )
        if self.gantry.load_cell_tensioner:
            return min(raw, 1.0)
        return raw

    @property
    def effective_umbilical_rubbing(self) -> UmbilicalRubbingType:
        """Effective umbilical rubbing contact mode (issues overrides toolhead when set)."""
        if self.issues.umbilical_rubbing != "none":
            return self.issues.umbilical_rubbing
        return self.toolhead.umbilical_rubbing

    def uses_linear_motor(self, axis: str) -> bool:
        if self.architecture not in ("cartesian_bedslinger", "box_cartesian"):
            return False
        return (self.gantry.y_drive_kind if axis.upper() == "Y" else self.gantry.x_drive_kind) == "linear_motor"

    def belt_for_axis(self, axis: str) -> BeltSpec:
        """Independent Cartesian Y belt, or the shared XY belt on a coupled drive."""
        if axis.upper() == "Y" and self.architecture in ("cartesian_bedslinger", "box_cartesian"):
            return self.gantry.effective_y_belt
        return self.gantry.belt

    @property
    def is_box_frame(self) -> bool:
        """True for cubic box-frame architectures (CoreXY and Box Cartesian)."""
        return self.architecture in ("corexy", "box_cartesian")

    @property
    def is_flying_gantry(self) -> bool:
        """True for flying-gantry box-frame machines (e.g. Voron 2.4 / Flying BoxCart) where the gantry moves in Z."""
        return self.is_box_frame and self.bed.z_drive == "belted_quad_z"

    @property
    def effective_bed_subframe_style(self) -> str:
        """Resolve the physical bed subframe / Z-carrier topology from kit & Z-drive settings."""
        if self.bed.subframe_style != "auto":
            return self.bed.subframe_style
        if not self.is_box_frame:
            return "generic_twin_rail"
        if self.is_flying_gantry:
            return "voron_24_twin_2020"
        if self.bed.z_drive == "leadscrew_dual_belt_sync":
            return "vzbot_4rod_carrier"
        if self.bed.z_drive == "leadscrew_single":
            return "v0_cantilever_1515"
        if self.bed.z_drive == "leadscrew_triple":
            if self.bed.mount_type == "spherical_3pt_ratrig":
                return "ratrig_vcore_3pt"
            if self.bed.mount_type == "craz_kinematic_ge5c":
                return "craz_wishbone"
            return "trident_t_subframe"
        return "generic_twin_rail"

    @property
    def panels_bolted_to_gantry_effective(self) -> bool:
        """True when bolted structural panels can and do tie directly into fixed gantry beams."""
        return (
            self.is_box_frame
            and self.frame.has_any_bolted_panel
            and self.frame.bolt_panels_to_gantry
            and not self.is_flying_gantry
        )

    def resolve_effective_gantry_hardware_kit(self) -> str:
        """Resolve effective CAD gantry hardware kit ID from spec settings."""
        return self.gantry.effective_hardware_kit(self.architecture)

    def resolve_gantry_kit_stations(self) -> dict[str, str]:
        """Station -> gantry_brackets asset id for this spec's kit and Monolith configuration."""
        return resolve_gantry_kit_stations(self)

    def apply_gantry_hardware_kit(self, kit_id: GantryHardwareKitType) -> list[str]:
        """Apply a gantry hardware kit and all coupled mechanical settings in place.

        Returns a list of human-readable change tags describing every coupled field updated.
        """
        return apply_gantry_hardware_kit(self, kit_id)

    def resolve_effective_gantry_xy_joints(self) -> str:
        """Resolve the fitted XY-joint option ID ('kit' when the kit cannot take the requested one)."""
        return self.gantry.effective_xy_joints(self.architecture)

    def apply_gantry_xy_joints(self, option_id: GantryXYJointType) -> list[str]:
        """Fit an XY-joint option and sync the Y carriage size and carriage mass it ships with.

        Returns a list of human-readable change tags describing every coupled field updated.
        """
        return apply_gantry_xy_joints(self, option_id)

    @model_validator(mode="after")
    def _validate_build_fits_frame(self) -> "PrinterSpec":
        # Warn/enforce only absurd negative clearances; collision engine handles fine clearances
        bx, by, bz = self.kinematics.build_volume_mm
        if bx <= 0 or by <= 0 or bz <= 0:
            raise ValueError("build_volume_mm dimensions must be positive")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PrinterSpec":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def to_yaml(self) -> str:
        data = self.model_dump(mode="json")
        compact_overrides = self.model_overrides.to_compact_dict()
        if compact_overrides:
            data["model_overrides"] = compact_overrides
        else:
            data.pop("model_overrides", None)
        compact_issues = self.issues.to_compact_dict()
        if compact_issues:
            data["issues"] = compact_issues
        else:
            data.pop("issues", None)
        compact_ps = self.print_settings.to_compact_dict()
        if compact_ps:
            data["print_settings"] = compact_ps
        else:
            data.pop("print_settings", None)
        compact_iso = self.subsystem_isolation.to_compact_dict()
        if compact_iso:
            data["subsystem_isolation"] = compact_iso
        else:
            data.pop("subsystem_isolation", None)
        return yaml.safe_dump(data, sort_keys=False)

    def save_yaml(self, path: str | Path) -> None:
        Path(path).write_text(self.to_yaml(), encoding="utf-8")


def apply_gantry_hardware_kit(
    spec: PrinterSpec,
    kit_id: GantryHardwareKitType,
) -> list[str]:
    """Switch ``spec.gantry.hardware_kit`` to ``kit_id`` and sync all coupled kit settings.

    Upgrading or swapping a gantry kit (e.g. from ``siboor_cnc_awd`` or ``ldo_voron_kit``
    to ``monolith_ldo_cnc_awd``) automatically updates every physical setting that ships
    with that gantry package: drive mode (2WD/AWD), belt routing, bracket material,
    double-shear pulleys, X/Y rail type & mount orientation, rail block class, belt width &
    recommended tension, XY-joint carriage mass, axial bearing preload, and (on flying
    gantries) V2.4 Z-joint hardware. Stale bracket/belt-routing model overrides are cleared.
    """
    spec.gantry.hardware_kit = kit_id
    # A kit swap resets rails and carriage mass below; aftermarket XY-joints are refitted at the end
    # when the new kit takes them (e.g. Monolith 2WD <-> AWD), otherwise the kit's own joints stay.
    prev_xy_joints = spec.gantry.xy_joints
    spec.gantry.xy_joints = "kit"
    kit_meta = GANTRY_HARDWARE_KIT_CATALOG.get(kit_id)
    if not kit_meta:
        return []
    settings = kit_meta.get("kit_settings")
    if not isinstance(settings, dict):
        return []

    changes: list[str] = []
    g = spec.gantry

    if "drive_mode" in settings and g.drive_mode != settings["drive_mode"]:
        g.drive_mode = settings["drive_mode"]
        changes.append("AWD (4-Motor)" if g.drive_mode == "awd" else "2WD (2-Motor)")

    if "belt_routing" in settings and g.belt_routing != settings["belt_routing"]:
        g.belt_routing = settings["belt_routing"]
        changes.append(
            "Monolith Short Path" if g.belt_routing == "monolith_short" else "Stock CoreXY Path"
        )
        spec.model_overrides.belt_routing = BeltRoutingOverride()

    if "bracket_material" in settings and g.bracket_material != settings["bracket_material"]:
        g.bracket_material = settings["bracket_material"]
        bkt = GANTRY_BRACKET_CATALOG.get(g.bracket_material, {})
        changes.append(str(bkt.get("short_name") or g.bracket_material))
        spec.model_overrides.gantry_bracket = GantryBracketOverride()

    if "double_shear_pulleys" in settings:
        ds = bool(settings["double_shear_pulleys"])
        if g.double_shear_pulleys != ds:
            g.double_shear_pulleys = ds
            changes.append("Double-Shear" if ds else "Single-Shear")

    rail_changed = False
    if "x_rail_profile" in settings and g.x_rail_profile != settings["x_rail_profile"]:
        g.x_rail_profile = settings["x_rail_profile"]
        rail_changed = True
    if "y_rail_profile" in settings and g.y_rail_profile != settings["y_rail_profile"]:
        g.y_rail_profile = settings["y_rail_profile"]
        rail_changed = True
    if "x_rail_mount" in settings and g.x_rail_mount != settings["x_rail_mount"]:
        g.x_rail_mount = settings["x_rail_mount"]
        if g.x_rail_mount != "dual_top_bottom":
            g.dual_x_rails = False
        rail_changed = True
    if "y_rail_mount" in settings and g.y_rail_mount != settings["y_rail_mount"]:
        g.y_rail_mount = settings["y_rail_mount"]
        rail_changed = True
    if "rail_block_type" in settings and g.rail_block_type != settings["rail_block_type"]:
        g.rail_block_type = settings["rail_block_type"]
        rail_changed = True
    if rail_changed:
        y_short = g.y_rail_profile.replace("_rail", "").upper()
        changes.append(f"{g.y_rail_mount.title()} {y_short}{g.rail_block_type} Y-Rails")

    belt_changed = False
    if "belt_type" in settings and g.belt.type != settings["belt_type"]:
        g.belt.type = settings["belt_type"]
        belt_changed = True
    if "belt_pretension_n" in settings and abs(g.belt.pretension_n - float(settings["belt_pretension_n"])) > 0.1:
        g.belt.pretension_n = float(settings["belt_pretension_n"])
        belt_changed = True
    if belt_changed:
        width_lbl = g.belt.type.replace("gt2_", "").replace("_", " ").upper()
        changes.append(f"{width_lbl} @ {int(round(g.belt.pretension_n))} N")

    if "carriage_mass_g" in settings and abs(g.carriage_mass_g - float(settings["carriage_mass_g"])) > 0.1:
        g.carriage_mass_g = float(settings["carriage_mass_g"])

    # Populated rail-fastener pitches ship with the kit (None = shared rail_bolt_pitch_mm)
    for key, label in (("x_rail_bolt_pitch_mm", "X"), ("y_rail_bolt_pitch_mm", "Y")):
        new_pitch = settings.get(key)
        if getattr(g, key) != new_pitch:
            setattr(g, key, new_pitch)
            if new_pitch is not None:
                changes.append(f"{label}-Rail Screws every {float(new_pitch):.0f} mm")

    if "idler_axial_preload" in settings and g.idler_axial_preload != settings["idler_axial_preload"]:
        g.idler_axial_preload = settings["idler_axial_preload"]
        if g.idler_axial_preload == "disc_spring_m5":
            changes.append("M5 Disc Springs")

    if spec.is_flying_gantry and "z_joint_material_flying" in settings:
        zm = settings["z_joint_material_flying"]
        if g.z_joint_material != zm:
            g.z_joint_material = zm
            changes.append("Milled V2 Z-Joints" if zm == "milled" else f"{zm.title()} Z-Joints")

    prev_xy_meta = GANTRY_XY_JOINT_CATALOG.get(prev_xy_joints)
    if (
        prev_xy_joints != "kit"
        and prev_xy_meta
        and spec.resolve_effective_gantry_hardware_kit() in prev_xy_meta["compatible_kits"]
    ):
        changes.extend(apply_gantry_xy_joints(spec, prev_xy_joints))

    return changes


def apply_gantry_xy_joints(
    spec: PrinterSpec,
    option_id: GantryXYJointType,
) -> list[str]:
    """Fit ``option_id`` XY-joints on ``spec`` and sync the settings that ship with them.

    The option's ``settings`` (Y rail size, carriage block class, carriage mass) are written to the
    spec, so the dressed Y-carriage mass the builder computes matches the option's weighed
    ``dressed_pair_mass_g``. ``"kit"`` puts the hardware kit's own Y rail, block class and carriage
    mass back. Raises ``ValueError`` if the effective gantry hardware kit cannot take the option.
    """
    meta = GANTRY_XY_JOINT_CATALOG.get(option_id)
    if meta is None:
        raise ValueError(f"Unknown XY-joint option {option_id!r}")
    g = spec.gantry
    kit_id = spec.resolve_effective_gantry_hardware_kit()

    if option_id == "kit":
        was_fitted = g.xy_joints != "kit"
        g.xy_joints = "kit"
        if not was_fitted:
            return []
        settings = (GANTRY_HARDWARE_KIT_CATALOG.get(kit_id) or {}).get("kit_settings") or {}
        label = str(meta["short_name"])
    else:
        if kit_id not in meta["compatible_kits"]:
            kit_name = (GANTRY_HARDWARE_KIT_CATALOG.get(kit_id) or {}).get("short_name", kit_id)
            fits = ", ".join(meta["compatible_kits"])
            raise ValueError(
                f"{meta['short_name']} XY-joints do not fit the {kit_name} gantry kit (fits: {fits})"
            )
        g.xy_joints = option_id
        settings = meta["settings"]
        label = str(meta["short_name"])

    changes: list[str] = [f"{label} XY-Joints"]
    rail_changed = False
    if "y_rail_profile" in settings and g.y_rail_profile != settings["y_rail_profile"]:
        g.y_rail_profile = settings["y_rail_profile"]
        rail_changed = True
    if "rail_block_type" in settings and g.rail_block_type != settings["rail_block_type"]:
        g.rail_block_type = settings["rail_block_type"]
        rail_changed = True
    if rail_changed:
        y_short = g.y_rail_profile.replace("_rail", "").upper()
        changes.append(f"{g.y_rail_mount.title()} {y_short}{g.rail_block_type} Y-Rails")
    if "carriage_mass_g" in settings and abs(g.carriage_mass_g - float(settings["carriage_mass_g"])) > 0.05:
        g.carriage_mass_g = float(settings["carriage_mass_g"])
        changes.append(f"Y-Carriages {g.carriage_mass_g:g} g")
    if "x_beam_profile" in settings and g.x_beam_profile != settings["x_beam_profile"]:
        g.x_beam_profile = str(settings["x_beam_profile"])
        changes.append(f"X-Beam {g.x_beam_profile}")
    elif "x_beam_profile" not in settings and g.x_beam_profile.startswith("unibody_"):
        g.x_beam_profile = "cf_tube_20x20_carbonara"
        g.x_beam_material = "carbon_fiber_torsional_45"
        changes.append("X-Beam cf_tube_20x20_carbonara")
    if "x_beam_material" in settings and g.x_beam_material != settings["x_beam_material"]:
        g.x_beam_material = str(settings["x_beam_material"])
    return changes

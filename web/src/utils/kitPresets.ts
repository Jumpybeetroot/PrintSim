import {
  BeltRoutingType,
  BracketMaterialType,
  GantryHardwareKitItem,
  GantryHardwareKitSettings,
  GantryHardwareKitType,
  GantryXYJointItem,
  GantryXYJointType,
  PrinterSpecData,
  XRailMountType,
  YRailMountType,
} from "../types";
import { PresetAffectsItem, clearModelOverrideGroup } from "../components/ModelOverrideControl";

export const FALLBACK_GANTRY_HARDWARE_KITS: GantryHardwareKitItem[] = [
  {
    id: "auto",
    name: "Auto (Match Preset & Drive Mode)",
    short_name: "Auto",
  },
  {
    id: "voron_stock_printed",
    name: "Voron Stock Printed Gantry (2WD)",
    short_name: "Voron Stock",
    default_bracket_material: "abs_printed",
    drive_mode: "2wd",
  },
  {
    id: "ldo_voron_kit",
    name: "LDO Voron Kit (Printed + CNC Upgrades)",
    short_name: "LDO Kit",
    default_bracket_material: "abs_printed",
    drive_mode: "2wd",
  },
  {
    id: "siboor_cnc_awd",
    name: "Siboor CNC Gantry Kit (AWD)",
    short_name: "Siboor CNC AWD",
    default_bracket_material: "aluminum_6061_t6",
    drive_mode: "awd",
  },
  {
    id: "siboor_cnc_2wd",
    name: "Siboor CNC Gantry Kit (2WD)",
    short_name: "Siboor CNC 2WD",
    default_bracket_material: "aluminum_6061_t6",
    drive_mode: "2wd",
  },
  {
    id: "monolith_ldo_cnc_awd",
    name: "Monolith / LDO CNC Gantry (AWD)",
    short_name: "Monolith CNC AWD",
    default_bracket_material: "aluminum_6061_t6",
    drive_mode: "awd",
  },
  {
    id: "monolith_ldo_cnc_2wd",
    name: "Monolith / LDO CNC Gantry (2WD)",
    short_name: "Monolith CNC 2WD",
    default_bracket_material: "aluminum_6061_t6",
    drive_mode: "2wd",
  },
  {
    id: "monolith_printed_awd",
    name: "Monolith Printed Gantry (AWD)",
    short_name: "Monolith Printed AWD",
    default_bracket_material: "abs_printed",
    drive_mode: "awd",
  },
  {
    id: "monolith_printed_2wd",
    name: "Monolith Printed Gantry (2WD)",
    short_name: "Monolith Printed 2WD",
    default_bracket_material: "abs_printed",
    drive_mode: "2wd",
  },
  {
    id: "monolith_sheet_awd",
    name: "Monolith Sheet-Metal Gantry (AWD)",
    short_name: "Monolith Sheet-Metal AWD",
    default_bracket_material: "aluminum_5052_sheet",
    drive_mode: "awd",
  },
  {
    id: "monolith_sheet_2wd",
    name: "Monolith Sheet-Metal Gantry (2WD)",
    short_name: "Monolith Sheet-Metal 2WD",
    default_bracket_material: "aluminum_5052_sheet",
    drive_mode: "2wd",
  },
  {
    id: "vzbot_330_awd",
    name: "VzBot 330 Gantry (AWD · 6mm · MGN9 CF)",
    short_name: "VzBot 330 AWD",
    default_bracket_material: "aluminum_6061_t6",
    drive_mode: "awd",
  },
  {
    id: "vzbot_330_2wd",
    name: "VzBot 330 Gantry (2WD · 6mm · MGN9 CF)",
    short_name: "VzBot 330 2WD",
    default_bracket_material: "aluminum_6061_t6",
    drive_mode: "2wd",
  },
  {
    id: "procedural",
    name: "Procedural Simplified Geometry",
    short_name: "Procedural",
  },
];

/**
 * Fallback kit_settings definitions mirroring backend GANTRY_HARDWARE_KIT_CATALOG
 * so gantry kit upgrades work seamlessly even if catalog.gantry_hardware_kits is minimal.
 */
export const FALLBACK_GANTRY_KIT_SETTINGS: Partial<
  Record<GantryHardwareKitType, GantryHardwareKitSettings>
> = {
  voron_stock_printed: {
    drive_mode: "2wd",
    belt_routing: "stock_corexy",
    bracket_material: "abs_printed",
    double_shear_pulleys: false,
    x_rail_profile: "mgn12_rail",
    y_rail_profile: "mgn9_rail",
    x_rail_mount: "front",
    y_rail_mount: "bottom",
    rail_block_type: "H",
    belt_type: "gt2_6mm",
    belt_pretension_n: 9.0,
    carriage_mass_g: 196,
    idler_axial_preload: "none",
    z_joint_material_flying: "printed",
  },
  ldo_voron_kit: {
    drive_mode: "2wd",
    belt_routing: "stock_corexy",
    bracket_material: "abs_printed",
    double_shear_pulleys: false,
    x_rail_profile: "mgn12_rail",
    y_rail_profile: "mgn9_rail",
    x_rail_mount: "front",
    y_rail_mount: "bottom",
    rail_block_type: "H",
    belt_type: "gt2_6mm",
    belt_pretension_n: 9.0,
    carriage_mass_g: 180,
    idler_axial_preload: "none",
    z_joint_material_flying: "printed",
  },
  siboor_cnc_awd: {
    drive_mode: "awd",
    belt_routing: "stock_corexy",
    bracket_material: "aluminum_6061_t6",
    double_shear_pulleys: true,
    x_rail_profile: "mgn12_rail",
    y_rail_profile: "mgn9_rail",
    x_rail_mount: "front",
    y_rail_mount: "bottom",
    rail_block_type: "H",
    belt_type: "gt2_9mm",
    belt_pretension_n: 55.0,
    carriage_mass_g: 210,
    idler_axial_preload: "none",
    z_joint_material_flying: "printed",
    sibling_2wd_kit: "siboor_cnc_2wd",
  },
  siboor_cnc_2wd: {
    drive_mode: "2wd",
    belt_routing: "stock_corexy",
    bracket_material: "aluminum_6061_t6",
    double_shear_pulleys: true,
    x_rail_profile: "mgn12_rail",
    y_rail_profile: "mgn9_rail",
    x_rail_mount: "front",
    y_rail_mount: "bottom",
    rail_block_type: "H",
    belt_type: "gt2_6mm",
    belt_pretension_n: 32.0,
    carriage_mass_g: 210,
    idler_axial_preload: "none",
    z_joint_material_flying: "printed",
    sibling_awd_kit: "siboor_cnc_awd",
  },
  monolith_ldo_cnc_awd: {
    drive_mode: "awd",
    belt_routing: "monolith_short",
    bracket_material: "aluminum_6061_t6",
    double_shear_pulleys: true,
    x_rail_profile: "mgn12_rail",
    y_rail_profile: "mgn12_rail",
    x_rail_mount: "front",
    y_rail_mount: "inner",
    rail_block_type: "H",
    belt_type: "gt2_9mm",
    belt_pretension_n: 65.0,
    carriage_mass_g: 214,
    idler_axial_preload: "disc_spring_m5",
    z_joint_material_flying: "milled",
    sibling_2wd_kit: "monolith_ldo_cnc_2wd",
  },
  monolith_ldo_cnc_2wd: {
    drive_mode: "2wd",
    belt_routing: "monolith_short",
    bracket_material: "aluminum_6061_t6",
    double_shear_pulleys: true,
    x_rail_profile: "mgn12_rail",
    y_rail_profile: "mgn12_rail",
    x_rail_mount: "front",
    y_rail_mount: "inner",
    rail_block_type: "H",
    belt_type: "gt2_9mm",
    belt_pretension_n: 48.0,
    carriage_mass_g: 214,
    idler_axial_preload: "disc_spring_m5",
    z_joint_material_flying: "milled",
    sibling_awd_kit: "monolith_ldo_cnc_awd",
  },
  monolith_printed_awd: {
    drive_mode: "awd",
    belt_routing: "monolith_short",
    bracket_material: "abs_printed",
    double_shear_pulleys: true,
    x_rail_profile: "mgn12_rail",
    y_rail_profile: "mgn9_rail",
    x_rail_mount: "front",
    y_rail_mount: "inner",
    rail_block_type: "H",
    belt_type: "gt2_9mm",
    belt_pretension_n: 65.0,
    carriage_mass_g: 254.5,
    idler_axial_preload: "disc_spring_m5",
    z_joint_material_flying: "printed",
    sibling_2wd_kit: "monolith_printed_2wd",
  },
  monolith_printed_2wd: {
    drive_mode: "2wd",
    belt_routing: "monolith_short",
    bracket_material: "abs_printed",
    double_shear_pulleys: true,
    x_rail_profile: "mgn12_rail",
    y_rail_profile: "mgn9_rail",
    x_rail_mount: "front",
    y_rail_mount: "inner",
    rail_block_type: "H",
    belt_type: "gt2_9mm",
    belt_pretension_n: 48.0,
    carriage_mass_g: 254.5,
    idler_axial_preload: "disc_spring_m5",
    z_joint_material_flying: "printed",
    sibling_awd_kit: "monolith_printed_awd",
  },
  monolith_sheet_awd: {
    drive_mode: "awd",
    belt_routing: "monolith_short",
    bracket_material: "aluminum_5052_sheet",
    double_shear_pulleys: true,
    x_rail_profile: "mgn12_rail",
    y_rail_profile: "mgn9_rail",
    x_rail_mount: "front",
    y_rail_mount: "inner",
    rail_block_type: "H",
    belt_type: "gt2_9mm",
    belt_pretension_n: 65.0,
    carriage_mass_g: 242.0,
    idler_axial_preload: "disc_spring_m5",
    z_joint_material_flying: "hybrid",
    sibling_2wd_kit: "monolith_sheet_2wd",
  },
  monolith_sheet_2wd: {
    drive_mode: "2wd",
    belt_routing: "monolith_short",
    bracket_material: "aluminum_5052_sheet",
    double_shear_pulleys: true,
    x_rail_profile: "mgn12_rail",
    y_rail_profile: "mgn9_rail",
    x_rail_mount: "front",
    y_rail_mount: "inner",
    rail_block_type: "H",
    belt_type: "gt2_9mm",
    belt_pretension_n: 48.0,
    carriage_mass_g: 242.0,
    idler_axial_preload: "disc_spring_m5",
    z_joint_material_flying: "hybrid",
    sibling_awd_kit: "monolith_sheet_awd",
  },
  vzbot_330_awd: {
    drive_mode: "awd",
    belt_routing: "stock_corexy",
    bracket_material: "aluminum_6061_t6",
    double_shear_pulleys: true,
    x_rail_profile: "mgn9_rail",
    y_rail_profile: "mgn12_rail",
    x_rail_mount: "top",
    y_rail_mount: "inner",
    rail_block_type: "H",
    belt_type: "gt2_6mm",
    belt_pretension_n: 22.0,
    carriage_mass_g: 194,
    idler_axial_preload: "none",
    z_joint_material_flying: "printed",
    sibling_2wd_kit: "vzbot_330_2wd",
  },
  vzbot_330_2wd: {
    drive_mode: "2wd",
    belt_routing: "stock_corexy",
    bracket_material: "aluminum_6061_t6",
    double_shear_pulleys: true,
    x_rail_profile: "mgn9_rail",
    y_rail_profile: "mgn12_rail",
    x_rail_mount: "top",
    y_rail_mount: "inner",
    rail_block_type: "H",
    belt_type: "gt2_6mm",
    belt_pretension_n: 22.0,
    carriage_mass_g: 194,
    idler_axial_preload: "none",
    z_joint_material_flying: "printed",
    sibling_awd_kit: "vzbot_330_awd",
  },
};

const BRACKET_SHORT_LABELS: Partial<Record<BracketMaterialType, string>> = {
  abs_printed: "Printed ABS",
  pet_cf_printed: "Printed PET-CF",
  pa12_cf_printed: "Printed PA12-CF",
  ppa_cf_printed: "Printed PPA-CF",
  pps_cf_printed: "Printed PPS-CF",
  slm_aluminum: "SLM Al",
  aluminum_5052_sheet: "Al 5052 Sheet",
  aluminum_6061_t6: "CNC Al 6061",
  aluminum_7075_t6: "CNC Al 7075",
};

const RAIL_MOUNT_SHORT: Record<XRailMountType | YRailMountType, string> = {
  front: "Front",
  top: "Top",
  bottom: "Bottom",
  inner: "Inner",
  dual_top_bottom: "Dual",
};

function shortRailName(profileId: string): string {
  return profileId.replace(/_hollow_rail$/i, " Hollow").replace(/_rail$/i, "").toUpperCase();
}

function shortBeltLabel(beltType: string): string {
  return beltType.replace(/^gt2_/i, "GT2 ").replace(/_/g, " ");
}

export function resolveKitSettings(
  kitId: GantryHardwareKitType,
  catalogKits?: GantryHardwareKitItem[]
): GantryHardwareKitSettings | null {
  const fromCatalog = catalogKits?.find((k) => k.id === kitId)?.kit_settings;
  if (fromCatalog) return fromCatalog;
  return FALLBACK_GANTRY_KIT_SETTINGS[kitId] ?? null;
}

/**
 * Switch `draft.gantry.hardware_kit` to `kitId` and apply all coupled physical settings
 * that ship with that gantry kit (drive mode, belt routing, bracket material, double-shear,
 * X/Y rail type & orientation, belt width & tension, carriage mass, axial bearing preload,
 * and V2.4 Z-joint hardware).
 */
export function applyGantryHardwareKit(
  draft: PrinterSpecData,
  kitId: GantryHardwareKitType,
  catalogKits?: GantryHardwareKitItem[],
  catalogXYJoints?: GantryXYJointItem[]
): string[] {
  draft.gantry.hardware_kit = kitId;
  // A kit swap resets rails and carriage mass; aftermarket XY-joints are refitted at the end
  // when the new kit takes them (e.g. Monolith 2WD <-> AWD), otherwise the kit's own joints stay.
  const prevXYJoints = (draft.gantry.xy_joints ?? "kit") as GantryXYJointType;
  draft.gantry.xy_joints = "kit";
  const settings = resolveKitSettings(kitId, catalogKits);
  if (!settings) return [];

  const changes: string[] = [];
  const g = draft.gantry;
  const isFlying = draft.architecture === "corexy" && draft.bed.z_drive === "belted_quad_z";

  if (settings.drive_mode && g.drive_mode !== settings.drive_mode) {
    g.drive_mode = settings.drive_mode;
    changes.push(g.drive_mode === "awd" ? "AWD (4-Motor)" : "2WD (2-Motor)");
  }

  if (settings.belt_routing && (g.belt_routing ?? "stock_corexy") !== settings.belt_routing) {
    g.belt_routing = settings.belt_routing as BeltRoutingType;
    changes.push(
      settings.belt_routing === "monolith_short" ? "Monolith Short Path" : "Stock CoreXY Path"
    );
    clearModelOverrideGroup(draft, "belt_routing");
  }

  if (
    settings.bracket_material &&
    (g.bracket_material ?? "abs_printed") !== settings.bracket_material
  ) {
    g.bracket_material = settings.bracket_material;
    changes.push(BRACKET_SHORT_LABELS[settings.bracket_material] ?? settings.bracket_material);
    clearModelOverrideGroup(draft, "gantry_bracket");
  }

  if (
    typeof settings.double_shear_pulleys === "boolean" &&
    Boolean(g.double_shear_pulleys) !== settings.double_shear_pulleys
  ) {
    g.double_shear_pulleys = settings.double_shear_pulleys;
    changes.push(settings.double_shear_pulleys ? "Double-Shear" : "Single-Shear");
  }

  let railsChanged = false;
  if (settings.x_rail_profile && g.x_rail_profile !== settings.x_rail_profile) {
    g.x_rail_profile = settings.x_rail_profile;
    railsChanged = true;
  }
  if (settings.y_rail_profile && g.y_rail_profile !== settings.y_rail_profile) {
    g.y_rail_profile = settings.y_rail_profile;
    railsChanged = true;
  }
  if (settings.x_rail_mount && (g.x_rail_mount ?? "front") !== settings.x_rail_mount) {
    g.x_rail_mount = settings.x_rail_mount;
    if (settings.x_rail_mount !== "dual_top_bottom") {
      g.dual_x_rails = false;
    }
    railsChanged = true;
  }
  if (settings.y_rail_mount && (g.y_rail_mount ?? "top") !== settings.y_rail_mount) {
    g.y_rail_mount = settings.y_rail_mount;
    railsChanged = true;
  }
  if (settings.rail_block_type && (g.rail_block_type ?? "H") !== settings.rail_block_type) {
    g.rail_block_type = settings.rail_block_type;
    railsChanged = true;
  }
  if (railsChanged) {
    const yMountLbl = RAIL_MOUNT_SHORT[g.y_rail_mount ?? "bottom"];
    changes.push(`${yMountLbl} ${shortRailName(g.y_rail_profile)}${g.rail_block_type ?? "H"} Y-Rails`);
  }

  let beltChanged = false;
  if (settings.belt_type && g.belt.type !== settings.belt_type) {
    g.belt.type = settings.belt_type;
    beltChanged = true;
  }
  if (
    typeof settings.belt_pretension_n === "number" &&
    Math.abs((g.belt.pretension_n ?? 0) - settings.belt_pretension_n) > 0.1
  ) {
    g.belt.pretension_n = settings.belt_pretension_n;
    beltChanged = true;
  }
  if (beltChanged) {
    changes.push(`${shortBeltLabel(g.belt.type)} @ ${Math.round(g.belt.pretension_n)} N`);
  }

  if (
    typeof settings.carriage_mass_g === "number" &&
    Math.abs(g.carriage_mass_g - settings.carriage_mass_g) > 0.1
  ) {
    g.carriage_mass_g = settings.carriage_mass_g;
  }

  if (
    settings.idler_axial_preload &&
    (g.idler_axial_preload ?? "auto") !== settings.idler_axial_preload
  ) {
    g.idler_axial_preload = settings.idler_axial_preload;
    if (settings.idler_axial_preload === "disc_spring_m5") {
      changes.push("M5 Disc Springs");
    }
  }

  if (
    isFlying &&
    settings.z_joint_material_flying &&
    (g.z_joint_material ?? "printed") !== settings.z_joint_material_flying
  ) {
    g.z_joint_material = settings.z_joint_material_flying;
    changes.push(
      settings.z_joint_material_flying === "milled" ? "Milled V2 Z-Joints" : "Printed V2 Z-Joints"
    );
  }

  if (
    prevXYJoints !== "kit" &&
    resolveXYJointOption(prevXYJoints, catalogXYJoints)?.compatible_kits.includes(kitId)
  ) {
    changes.push(...applyGantryXYJoints(draft, prevXYJoints, kitId, catalogXYJoints, catalogKits));
  }

  return changes;
}

/**
 * Fallback XY-joint options mirroring backend GANTRY_XY_JOINT_CATALOG, used when the catalog
 * payload predates `gantry_xy_joints`. Masses are per pair, in grams.
 */
export const FALLBACK_GANTRY_XY_JOINTS: GantryXYJointItem[] = [
  {
    id: "kit",
    name: "Kit XY-Joints (As Shipped)",
    short_name: "Kit Stock",
    compatible_kits: [],
    settings: null,
    stiffness_model: "kit_cad",
    notes: "No change: Y carriage size and XY-joint mass follow the gantry hardware kit.",
  },
  {
    id: "dderg_milled_mgn9h_ti",
    name: "dderg Milled XY-Joints (MGN9H · Hollow Ti Live-Shafts)",
    short_name: "dderg Milled (Ti Shafts)",
    compatible_kits: ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
    pair_mass_g: 134.6,
    dressed_pair_mass_g: 142.2,
    mass_saving_vs_kit_mgn9h_pair_g: 67.6,
    settings: { y_rail_profile: "mgn9_rail", rail_block_type: "H", carriage_mass_g: 156.2 },
    stiffness_model: "kit_cad_stand_in",
    verification: "measured",
    notes:
      "Scale-weighed 134.6 g per pair with MGN9H carriages (CloakedWayne, 0.1 g scale) + 7.6 g X-beam fasteners. Stiffness is not measured, so the kit's XY-station stiffness is kept; the maker states they are not designed for torsional loads and need a balanced toolhead.",
  },
  {
    id: "dderg_milled_mgn9h_ldo_shaft",
    name: "dderg Milled XY-Joints (MGN9H · LDO Steel Live-Shafts)",
    short_name: "dderg Milled (LDO Shafts)",
    compatible_kits: ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
    pair_mass_g: 141.2,
    dressed_pair_mass_g: 148.8,
    mass_saving_vs_kit_mgn9h_pair_g: 61.0,
    settings: { y_rail_profile: "mgn9_rail", rail_block_type: "H", carriage_mass_g: 162.8 },
    stiffness_model: "kit_cad_stand_in",
    verification: "calculated",
    notes:
      "141.2 g per pair is the weighed 45.4 g joint plus the weighed 25.2 g MGN9H carriage, summed; + 7.6 g X-beam fasteners. Same stiffness stand-in and torsional-load caveat as the Ti-shaft build.",
  },
  {
    id: "slm_ti_organic_mgn9h",
    name: "[Highly Experimental] SLM Ti-6Al-4V Organic Generative XY-Joints (MGN9H · LDO Hardware)",
    short_name: "SLM Ti Organic (48 g · Exp.)",
    experimental: true,
    experimental_note:
      "HIGHLY EXPERIMENTAL — AI/solver-generated SLM concept CAD. Never physically printed, assembled, or ADXL-tested on a real machine; real-world fitment, SLM distortion, fatigue, and resonance behavior are unverified.",
    compatible_kits: ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
    pair_mass_g: 158.4,
    dressed_pair_mass_g: 166.6,
    mass_saving_vs_kit_mgn9h_pair_g: 43.8,
    settings: { y_rail_profile: "mgn9_rail", rail_block_type: "H", carriage_mass_g: 180.6 },
    stiffness_model: "baked_cad",
    verification: "calculated",
    notes:
      "48.17 g/pair SLM Grade 5 Ti-6Al-4V organic generative bodies reusing 100% LDO Monolith 9 mm hardware (166.6 g dressed pair on MGN9H, saving 43.8 g/pair vs stock LDO CNC). Uses baked explicit bolted-contact SLM Ti-6Al-4V CAD FEA superelements and 3D visual GLB.",
  },
  {
    id: "apex_f1_al_mono_mgn9h",
    name: "[Highly Experimental] Apex F1 SLM AlSi10Mg Monolithic XY-Joints (MGN9H · Hollow 7075 Shafts)",
    short_name: "Apex F1 Al Mono (125 g · Exp.)",
    experimental: true,
    experimental_note:
      "HIGHLY EXPERIMENTAL — AI/solver-generated SLM concept CAD. Never physically printed, assembled, or ADXL-tested on a real machine; real-world fitment, SLM distortion, fatigue, and resonance behavior are unverified.",
    compatible_kits: ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
    pair_mass_g: 115.9,
    dressed_pair_mass_g: 124.7,
    mass_saving_vs_kit_mgn9h_pair_g: 85.1,
    settings: { y_rail_profile: "mgn9_rail", rail_block_type: "H", carriage_mass_g: 138.7 },
    stiffness_model: "baked_cad",
    verification: "calculated",
    notes:
      "1-piece monolithic SLM AlSi10Mg F1 rib-and-web XY-joints (28.3 g/pair bodies, 124.7 g dressed pair — 17.5 g lighter than dderg Ti). Uses baked explicit bolted-contact SLM AlSi10Mg CAD FEA superelements and 3D visual GLB.",
  },
  {
    id: "apex_f1_ti_mono_mgn9h",
    name: "[Highly Experimental] Apex F1 SLM Ti-6Al-4V Monolithic XY-Joints (MGN9H · Hollow 7075 Shafts)",
    short_name: "Apex F1 Ti Mono (137 g · Exp.)",
    experimental: true,
    experimental_note:
      "HIGHLY EXPERIMENTAL — AI/solver-generated SLM concept CAD. Never physically printed, assembled, or ADXL-tested on a real machine; real-world fitment, SLM distortion, fatigue, and resonance behavior are unverified.",
    compatible_kits: ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
    pair_mass_g: 128.1,
    dressed_pair_mass_g: 136.9,
    mass_saving_vs_kit_mgn9h_pair_g: 72.9,
    settings: { y_rail_profile: "mgn9_rail", rail_block_type: "H", carriage_mass_g: 150.9 },
    stiffness_model: "baked_cad",
    verification: "calculated",
    notes:
      "1-piece monolithic SLM Ti-6Al-4V F1 rib-and-web XY-joints (40.5 g/pair bodies, 136.9 g dressed pair — 5.3 g lighter than dderg milled 6082 Al in pure Titanium). Uses baked explicit bolted-contact SLM Ti-6Al-4V CAD FEA superelements and 3D visual GLB.",
  },
  {
    id: "apex_f1_al_split_mgn9h",
    name: "[Highly Experimental] Apex F1 V2 SLM AlSi10Mg Split 2-Piece XY-Joints (MGN9H · Steel Brgs · Hollow Ti)",
    short_name: "Apex F1 Al Split V2 (130 g · Exp.)",
    experimental: true,
    experimental_note:
      "HIGHLY EXPERIMENTAL — AI/solver-generated SLM concept CAD. Never physically printed, assembled, or ADXL-tested on a real machine; real-world fitment, SLM distortion, fatigue, and resonance behavior are unverified.",
    compatible_kits: ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
    pair_mass_g: 122.6,
    dressed_pair_mass_g: 130.0,
    mass_saving_vs_kit_mgn9h_pair_g: 79.6,
    settings: { y_rail_profile: "mgn9_rail", rail_block_type: "H", carriage_mass_g: 144.0 },
    stiffness_model: "baked_cad",
    verification: "calculated",
    notes:
      "Audit-verified V2 2-piece split SLM AlSi10Mg/6061 (27.4 g/pair bodies, 0 degenerate STL tris, krx = 8,567 N·m/rad, 2.53x-3.48x real-CoreXY 100k FoS, 0.000 mm³ clash vs real LDO STEP; 130.0 g dressed on stock LDO steel bearings + hollow Gr5 Ti shafts, 12.2 g lighter than dderg Ti).",
  },
  {
    id: "apex_f1_ti_split_mgn9h",
    name: "[Highly Experimental] Apex F1 V2 SLM Ti-6Al-4V Split 2-Piece XY-Joints (MGN9H · Steel Brgs · Hollow Ti)",
    short_name: "Apex F1 Ti Split V2 (145 g · Exp.)",
    experimental: true,
    experimental_note:
      "HIGHLY EXPERIMENTAL — AI/solver-generated SLM concept CAD. Never physically printed, assembled, or ADXL-tested on a real machine; real-world fitment, SLM distortion, fatigue, and resonance behavior are unverified.",
    compatible_kits: ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
    pair_mass_g: 137.9,
    dressed_pair_mass_g: 145.3,
    mass_saving_vs_kit_mgn9h_pair_g: 64.3,
    settings: { y_rail_profile: "mgn9_rail", rail_block_type: "H", carriage_mass_g: 159.3 },
    stiffness_model: "baked_cad",
    verification: "calculated",
    notes:
      "Audit-verified V2 heavy-duty 2-piece split SLM Ti-6Al-4V (42.73 g/pair bodies, >= 1.50 mm TC4 walls, 0 degenerate STL tris, 0.000 mm³ clash vs real LDO STEP, krx = 11,431 N·m/rad; 145.3 g dressed on stock steel bearings + hollow Gr5 Ti shafts).",
  },
  {
    id: "apex_f1_unibody_simp_al_mgn9h",
    name: "[Highly Experimental] Apex F1 Pure SIMP Monolithic Unibody X-Beam + XY-Joints (SLM AlSi10Mg · 161 g)",
    short_name: "Apex F1 SIMP Unibody (161 g · Exp.)",
    experimental: true,
    experimental_note:
      "HIGHLY EXPERIMENTAL — AI/solver-generated 400 mm monolithic SLM unibody concept CAD. Never physically printed, assembled, or ADXL-tested; real-world SLM warp, powder removal, fitment, fatigue, and resonance behavior are unverified.",
    compatible_kits: ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
    pair_mass_g: 128.0,
    dressed_pair_mass_g: 128.0,
    mass_saving_vs_kit_mgn9h_pair_g: 81.6,
    settings: {
      y_rail_profile: "mgn9_rail",
      rail_block_type: "H",
      carriage_mass_g: 142.0,
      x_beam_profile: "unibody_pure_simp_al",
      x_beam_material: "slm_aluminum",
    },
    stiffness_model: "baked_cad",
    verification: "calculated",
    notes:
      "1-piece monolithic Pure SIMP SLM AlSi10Mg X-beam + XY-joints (121.0 g full 400 mm part, zero hand-drawn struts, 0.000 mm³ clash across 45 solids, 11.16x 100k accel FoS, -29.0 g vs Carbonara+SplitV2). Auto-selects unibody_pure_simp_al beam profile and renders as one seamless 400 mm 3D GLB.",
  },
  {
    id: "apex_f1_unibody_gen_al_mgn9h",
    name: "[Highly Experimental] Apex F1 Generative Monocoque Unibody X-Beam + XY-Joints (SLM AlSi10Mg · 131 g)",
    short_name: "Apex F1 Gen Monocoque (131 g · Exp.)",
    experimental: true,
    experimental_note:
      "HIGHLY EXPERIMENTAL — AI/solver-generated 400 mm thin-wall (0.84 mm skin) monolithic SLM monocoque concept CAD. Never physically printed, assembled, or ADXL-tested; real-world SLM warp, powder removal, fitment, fatigue, and resonance behavior are unverified.",
    compatible_kits: ["monolith_ldo_cnc_awd", "monolith_ldo_cnc_2wd"],
    pair_mass_g: 137.3,
    dressed_pair_mass_g: 137.3,
    mass_saving_vs_kit_mgn9h_pair_g: 72.3,
    settings: {
      y_rail_profile: "mgn9_rail",
      rail_block_type: "H",
      carriage_mass_g: 151.3,
      x_beam_profile: "unibody_gen_monocoque_al",
      x_beam_material: "slm_aluminum",
    },
    stiffness_model: "baked_cad",
    verification: "calculated",
    notes:
      "1-piece monolithic Closed-Cell Generative Monocoque SLM AlSi10Mg X-beam + XY-joints (130.5 g full 400 mm part, compact 25.3 mm x 33.5 mm 0.84 mm skin + bulkheads, 3.61x quarter-span Y & 2.61x torsion vs Pure SIMP, 0.000 mm³ clash, 6.20x FoS). Auto-selects unibody_gen_monocoque_al and renders seamlessly in 3D.",
  },
];

export function resolveXYJointOption(
  optionId: GantryXYJointType | string,
  catalogXYJoints?: GantryXYJointItem[]
): GantryXYJointItem | null {
  const list =
    catalogXYJoints && catalogXYJoints.length > 0 ? catalogXYJoints : FALLBACK_GANTRY_XY_JOINTS;
  return list.find((o) => o.id === optionId) ?? null;
}

/**
 * Fit `optionId` XY-joints and apply the Y rail size, carriage block class and carriage mass
 * that ship with them; "kit" puts the kit's own values back. `effectiveKitId` is the resolved
 * gantry kit (never "auto"). An option the kit cannot take leaves the draft untouched.
 */
export function applyGantryXYJoints(
  draft: PrinterSpecData,
  optionId: GantryXYJointType,
  effectiveKitId: string,
  catalogXYJoints?: GantryXYJointItem[],
  catalogKits?: GantryHardwareKitItem[]
): string[] {
  const g = draft.gantry;
  const option = resolveXYJointOption(optionId, catalogXYJoints);
  if (!option) return [];

  let settings: {
    y_rail_profile?: string;
    rail_block_type?: string;
    carriage_mass_g?: number;
    x_beam_profile?: string;
    x_beam_material?: string;
  };
  if (optionId === "kit") {
    const wasFitted = (g.xy_joints ?? "kit") !== "kit";
    g.xy_joints = "kit";
    if (!wasFitted) return [];
    settings = resolveKitSettings(effectiveKitId as GantryHardwareKitType, catalogKits) ?? {};
  } else {
    if (!option.compatible_kits.includes(effectiveKitId)) return [];
    g.xy_joints = optionId;
    settings = option.settings ?? {};
  }

  const changes: string[] = [`${option.short_name} XY-Joints`];
  let railsChanged = false;
  if (settings.y_rail_profile && g.y_rail_profile !== settings.y_rail_profile) {
    g.y_rail_profile = settings.y_rail_profile;
    railsChanged = true;
  }
  if (settings.rail_block_type && (g.rail_block_type ?? "H") !== settings.rail_block_type) {
    g.rail_block_type = settings.rail_block_type as typeof g.rail_block_type;
    railsChanged = true;
  }
  if (railsChanged) {
    const yMountLbl = RAIL_MOUNT_SHORT[g.y_rail_mount ?? "bottom"];
    changes.push(`${yMountLbl} ${shortRailName(g.y_rail_profile)}${g.rail_block_type ?? "H"} Y-Rails`);
  }
  if (
    typeof settings.carriage_mass_g === "number" &&
    Math.abs(g.carriage_mass_g - settings.carriage_mass_g) > 0.05
  ) {
    g.carriage_mass_g = settings.carriage_mass_g;
    changes.push(`Y-Carriages ${settings.carriage_mass_g} g`);
  }
  if (settings.x_beam_profile && g.x_beam_profile !== settings.x_beam_profile) {
    g.x_beam_profile = settings.x_beam_profile;
    changes.push(`X-Beam ${settings.x_beam_profile}`);
  } else if (!settings.x_beam_profile && g.x_beam_profile?.startsWith("unibody_")) {
    g.x_beam_profile = "cf_tube_20x20_carbonara";
    g.x_beam_material = "carbon_fiber_torsional_45";
    changes.push("X-Beam cf_tube_20x20_carbonara");
  }
  if (settings.x_beam_material && g.x_beam_material !== settings.x_beam_material) {
    g.x_beam_material = settings.x_beam_material;
  }
  return changes;
}

/**
 * Toggle CoreXY 2WD <-> AWD and keep paired CAD gantry kits (e.g. Siboor CNC 2WD <-> AWD,
 * Monolith CNC 2WD <-> AWD) and their belt width/tension in sync.
 */
export function syncDriveModeWithHardwareKit(
  draft: PrinterSpecData,
  nextDriveMode: "2wd" | "awd",
  catalogKits?: GantryHardwareKitItem[]
): { switchedKitId: GantryHardwareKitType | null; changes: string[] } {
  const curKit = (draft.gantry.hardware_kit ?? "auto") as GantryHardwareKitType;
  const curSettings = resolveKitSettings(curKit, catalogKits);
  const siblingKit =
    nextDriveMode === "awd" ? curSettings?.sibling_awd_kit : curSettings?.sibling_2wd_kit;

  if (siblingKit) {
    const changes = applyGantryHardwareKit(draft, siblingKit, catalogKits);
    return { switchedKitId: siblingKit, changes };
  }

  draft.gantry.drive_mode = nextDriveMode;
  return { switchedKitId: null, changes: [] };
}

/**
 * Sync Z-coupled defaults when switching CoreXY Gantry & Z Architecture
 * (e.g. Fixed Gantry Triple-Z Trident <-> Flying Gantry Quad-Belted Z Voron 2.4).
 */
export function syncZArchitectureDefaults(
  draft: PrinterSpecData,
  nextZDrive: PrinterSpecData["bed"]["z_drive"]
): string[] {
  const prevIsFlying = draft.bed.z_drive === "belted_quad_z";
  const nextIsFlying = nextZDrive === "belted_quad_z";
  const changes: string[] = [];

  draft.bed.z_drive = nextZDrive;
  if (!draft.bed.z_leadscrew_type || draft.bed.z_leadscrew_type === "auto") {
    clearModelOverrideGroup(draft, "z_drive_mechanism");
  }

  if (draft.architecture !== "corexy" || prevIsFlying === nextIsFlying) {
    return changes;
  }

  const curClear = Math.round(draft.frame.gantry_top_clearance_mm ?? 55);
  const kitId = draft.gantry.hardware_kit ?? "auto";
  const isSiboor = kitId === "siboor_cnc_awd" || kitId === "siboor_cnc_2wd";
  const isMonolith = kitId === "monolith_ldo_cnc_awd" || kitId === "monolith_ldo_cnc_2wd";

  if (nextIsFlying) {
    // Fixed Trident -> Flying Voron 2.4
    if (curClear === 110) {
      draft.frame.gantry_top_clearance_mm = 55;
      changes.push("Top Clearance 55 mm");
    }
    const curLead = draft.bed.z_leadscrew_type ?? "auto";
    if (!curLead.includes("z_belt")) {
      const targetBelt = isSiboor ? "gt2_9mm_z_belt" : "gt2_6mm_z_belt";
      draft.bed.z_leadscrew_type = targetBelt;
      clearModelOverrideGroup(draft, "z_drive_mechanism");
      changes.push(isSiboor ? "9 mm Z Belts" : "6 mm Z Belts");
    }
    if (isMonolith && (draft.gantry.z_joint_material ?? "printed") !== "milled") {
      draft.gantry.z_joint_material = "milled";
      changes.push("Milled V2 Z-Joints");
    }
    if (
      Math.round(draft.frame.height_mm) === 500 &&
      Math.round(draft.kinematics.build_volume_mm[2]) === 250 &&
      Math.round(draft.bed.size_mm[0]) === 300
    ) {
      draft.frame.height_mm = 480;
      draft.kinematics.build_volume_mm = [
        draft.kinematics.build_volume_mm[0],
        draft.kinematics.build_volume_mm[1],
        300,
      ];
      changes.push("Frame 480 mm · 300 Z");
    }
  } else {
    // Flying Voron 2.4 -> Fixed Trident
    if (curClear === 55) {
      draft.frame.gantry_top_clearance_mm = 110;
      changes.push("110 mm Top Space");
    }
    const curLead = draft.bed.z_leadscrew_type ?? "auto";
    if (curLead.includes("z_belt") || curLead === "auto") {
      draft.bed.z_leadscrew_type = nextZDrive === "leadscrew_triple" ? "tr8x4_pom" : "tr8x8_pom";
      clearModelOverrideGroup(draft, "z_drive_mechanism");
      changes.push(nextZDrive === "leadscrew_triple" ? "TR8×4 Leadscrews" : "TR8×8 Leadscrews");
    }
    if (nextZDrive === "leadscrew_triple" && draft.bed.mount_type !== "trident_3pt_standoffs") {
      draft.bed.mount_type = "trident_3pt_standoffs";
      clearModelOverrideGroup(draft, "bed_mount");
      changes.push("Trident 3-Pt GE5C");
    }
    if (
      Math.round(draft.frame.height_mm) === 480 &&
      Math.round(draft.kinematics.build_volume_mm[2]) === 300 &&
      Math.round(draft.bed.size_mm[0]) === 300
    ) {
      draft.frame.height_mm = 500;
      draft.kinematics.build_volume_mm = [
        draft.kinematics.build_volume_mm[0],
        draft.kinematics.build_volume_mm[1],
        250,
      ];
      changes.push("Frame 500 mm · 250 Z");
    }
  }

  return changes;
}

/**
 * Build concise `PresetAffectsStrip` items summarizing what a gantry hardware kit configures.
 */
export function getGantryKitAffectsItems(
  kitId: GantryHardwareKitType,
  catalogKits?: GantryHardwareKitItem[]
): PresetAffectsItem[] {
  const s = resolveKitSettings(kitId, catalogKits);
  if (!s) return [];
  const items: PresetAffectsItem[] = [];
  if (s.drive_mode) {
    items.push({ label: "Drive", value: s.drive_mode === "awd" ? "AWD (4M)" : "2WD" });
  }
  if (s.belt_routing) {
    items.push({
      label: "Routing",
      value: s.belt_routing === "monolith_short" ? "Monolith Short" : "Stock CoreXY",
    });
  }
  if (s.bracket_material) {
    items.push({
      label: "Brackets",
      value: BRACKET_SHORT_LABELS[s.bracket_material] ?? s.bracket_material,
    });
  }
  if (s.y_rail_profile && s.y_rail_mount) {
    items.push({
      label: "Y Rails",
      value: `${RAIL_MOUNT_SHORT[s.y_rail_mount]} ${shortRailName(s.y_rail_profile)}${s.rail_block_type ?? "H"}`,
    });
  }
  if (s.belt_type && typeof s.belt_pretension_n === "number") {
    items.push({
      label: "Belt",
      value: `${shortBeltLabel(s.belt_type)} @ ${Math.round(s.belt_pretension_n)} N`,
    });
  }
  return items;
}

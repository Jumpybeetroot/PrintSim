import React, { useEffect, useRef, useState } from "react";
import { GantryNumberControl } from "./GantryNumberControl";
import {
  AWD_SYNC_LABELS,
  BELT_LABELS,
  SHAPER_FIRMWARE_LABELS,
  SHAPER_LABELS,
  getBeltDefaults,
  isCapstanBeltType,
} from "../constants/printerLabels";
import {
  AwdSyncMode,
  BearingClearanceClass,
  BeltRoutingType,
  BeltType,
  BracketMaterialType,
  CapstanDrumMaterialType,
  CapstanGrooveStyleType,
  CapstanTerminationType,
  CFRailMountingType,
  CatalogResponse,
  DriveType,
  GantryBracketInfo,
  GantryHardwareKitItem,
  GantryHardwareKitType,
  GantryWeightClassItem,
  GantryXYJointItem,
  GantryXYJointType,
  IdlerAxialPreloadType,
  PrinterSpecData,
  RailBackerMaterialType,
  RailBlockType,
  RailMountOption,
  RailPreloadType,
  RailQualityType,
  ShaperFirmwareType,
  SimulationResponse,
  BeltFreqBedSpreadSource,
  FocFeedforwardSource,
  StepperThermalGasketType,
  XRailMountType,
  YRailMountType,
  MotorMountProtrusionType,
  MotorShaftLayoutType,
  ZJointMaterialType,
  ZJointType,
} from "../types";
import {
  ModelOverrideControl,
  PresetAffectsStrip,
  clearModelOverrideGroup,
} from "./ModelOverrideControl";
import {
  FALLBACK_GANTRY_HARDWARE_KITS,
  FALLBACK_GANTRY_XY_JOINTS,
  applyGantryHardwareKit,
  applyGantryXYJoints,
  getGantryKitAffectsItems,
  syncDriveModeWithHardwareKit,
} from "../utils/kitPresets";
import { inferAutoXBeamMaterial } from "../utils/beamMaterials";

const DRIVE_TYPE_OPTIONS: Array<{ id: DriveType; label: string; shortLabel: string }> = [
  { id: "open_loop_stepper", label: "Open-Loop Stepper", shortLabel: "Open-Loop Stepper" },
  { id: "closed_loop_stepper", label: "Closed-Loop Stepper", shortLabel: "Closed-Loop Stepper" },
  { id: "foc_servo", label: "FOC Servo (Closed-Loop)", shortLabel: "FOC Servo" },
];

const AWD_SYNC_OPTIONS: Array<{ id: AwdSyncMode; label: string; shortLabel: string }> = [
  { id: "none", label: AWD_SYNC_LABELS.none, shortLabel: "Off" },
  { id: "torque_mirror", label: AWD_SYNC_LABELS.torque_mirror, shortLabel: "Torque Mirror" },
  { id: "position_equalizer", label: AWD_SYNC_LABELS.position_equalizer, shortLabel: "Pos + Equalizer" },
];

/** Belt-frequency spread an unmapped bed is scored against (kinematics.belt_freq_bed_spread). */
const BED_SPREAD_LABELS: Record<BeltFreqBedSpreadSource, string> = {
  workspace: "PrintSim workspace map",
  belt_span: "Belt-span stiffness model",
  fixed: "Fixed (Bed Spread)",
  larger: "Larger of the two",
};

/** FOC feedforward source (kinematics.foc_ff_source, Kalico ff_source). */
const FF_SOURCE_LABELS: Record<FocFeedforwardSource, string> = {
  internal: "Internal (MCU)",
  host_table: "Host table",
};

/**
 * Kalico inverse-model ("flatness") smoothers. Scored on the motor side they reduce ringing and do
 * not raise acceleration; single-zero SMOOTH_FLATNESS with a belt-frequency map does (see the
 * Belt-Stretch Compensation controls).
 */
const FLATNESS_SHAPER_IDS: ReadonlyArray<PrinterSpecData["kinematics"]["input_shaper"]> = [
  "smooth_flatness",
  "smooth_flatness_zvd",
  "smooth_flatness_ei",
];

/** Tooltip for the pill on features the Kalico firmware does not have. */
const NOT_BUILT_TITLE =
  "This feature does not exist in the Kalico firmware. Its effect here is a bounded what-if from simulation, not something the machine can run today.";

function computeNotchPhaseMetrics(depthDb: number, q: number): {
  maxLagDeg: number;
  peakLagFreqRatio: number;
} {
  const safeDepth = Math.max(0.5, Math.min(30, depthDb));
  const safeQ = Math.max(0.5, Math.min(8, q));
  const k = Math.pow(10, -safeDepth / 20);
  const sqrtK = Math.sqrt(k);
  const maxLagDeg = (Math.atan((1 - k) / (2 * sqrtK)) * 180) / Math.PI;
  const peakLagFreqRatio =
    Math.sqrt(1 + k / (4 * safeQ * safeQ)) - sqrtK / (2 * safeQ);
  return { maxLagDeg, peakLagFreqRatio };
}

const X_BEAM_METAL_PROFILE_IDS = new Set([
  "extrusion_2020",
  "extrusion_2040",
  "cnc_al_beam_20x20",
  "cnc_al_monocoque_20x20",
  "cnc_al_truss_voron24_lw",
  "cnc_al_fysetc_v0_15x15",
  "al_tube_12x12x1",
  "al_tube_20x20x2",
  "al_tube_20x20x3",
  "extrusion_3030",
]);

const X_BEAM_LIGHTWEIGHT_TUBE_IDS = new Set([
  "cf_tube_20x20x1",
  "cf_tube_20x20x1_5",
  "cf_tube_20x20_carbonara",
  "cf_tube_20x20_carbonara_2_5",
  "unibody_pure_simp_al",
  "unibody_gen_monocoque_al",
  "cf_tube_20x20x2",
  "cf_tube_30x20x2",
  "cf_tube_25x25x2",
  "ti_tube_20x20x1_2",
  "ti_tube_20x20x2",
  "unsupported_rail",
]);

const X_BEAM_MATERIAL_IDS = new Set([
  "aluminum_6063_t5",
  "aluminum_6061_t6",
  "aluminum_7075_t6",
  "slm_aluminum",
  "slm_ti6al4v",
  "carbon_fiber_3k_twill",
  "carbon_fiber_tube",
  "carbon_fiber_high_tg",
  "carbon_fiber_torsional_45",
  "carbon_fiber_m40j_hm",
  "titanium_grade5",
  "steel_4140",
]);

export { FALLBACK_GANTRY_HARDWARE_KITS } from "../utils/kitPresets";

export const FALLBACK_GANTRY_BRACKETS: GantryBracketInfo[] = [
  {
    id: "abs_printed",
    name: "3D-Printed ABS / ASA (2.1 GPa)",
    short_name: "Printed ABS",
    youngs_modulus_gpa: 2.1,
    hdt_c: 95,
    creep_tension_limit_n: 45,
    cnc_machined: false,
    kit_cost_usd: 28,
    carriage_mass_delta_g: 0,
    color_hex: "#e63946",
  },
  {
    id: "pet_cf_printed",
    name: "3D-Printed PET-CF15 Annealed (5.2 GPa)",
    short_name: "Printed PET-CF15",
    youngs_modulus_gpa: 5.2,
    hdt_c: 182,
    creep_tension_limit_n: 75,
    cnc_machined: false,
    kit_cost_usd: 52,
    carriage_mass_delta_g: 10,
    color_hex: "#3b4252",
  },
  {
    id: "pa12_cf_printed",
    name: "3D-Printed PA12-CF15 (3.3 GPa)",
    short_name: "Printed PA12-CF",
    youngs_modulus_gpa: 3.3,
    hdt_c: 155,
    creep_tension_limit_n: 65,
    cnc_machined: false,
    kit_cost_usd: 72,
    carriage_mass_delta_g: 6,
    color_hex: "#333840",
  },
  {
    id: "abs_gf_printed",
    name: "3D-Printed ABS-GF25 (3.75 GPa, 81°C HDT)",
    short_name: "Printed ABS-GF25",
    youngs_modulus_gpa: 3.75,
    hdt_c: 81,
    creep_tension_limit_n: 62,
    cnc_machined: false,
    kit_cost_usd: 52,
    carriage_mass_delta_g: 4,
    color_hex: "#3b4252",
  },
  {
    id: "pc_pbt_gf_printed",
    name: "3D-Printed PC-PBT-GF (6.1 GPa, 120°C HDT)",
    short_name: "Printed PC-PBT-GF",
    youngs_modulus_gpa: 6.1,
    hdt_c: 120,
    creep_tension_limit_n: 72,
    cnc_machined: false,
    kit_cost_usd: 78,
    carriage_mass_delta_g: 8,
    color_hex: "#334155",
  },
  {
    id: "ppa_cf_printed",
    name: "3D-Printed PPA-CF Annealed (11.8 GPa)",
    short_name: "Printed PPA-CF",
    youngs_modulus_gpa: 11.8,
    hdt_c: 196,
    creep_tension_limit_n: 105,
    cnc_machined: false,
    kit_cost_usd: 98,
    carriage_mass_delta_g: 9,
    color_hex: "#2d333b",
  },
  {
    id: "pps_cf_printed",
    name: "3D-Printed PPS-CF Annealed (8.5 GPa, 235°C HDT)",
    short_name: "Printed PPS-CF",
    youngs_modulus_gpa: 8.5,
    hdt_c: 235,
    creep_tension_limit_n: 115,
    cnc_machined: false,
    kit_cost_usd: 120,
    carriage_mass_delta_g: 12,
    color_hex: "#23272e",
  },
  {
    id: "slm_aluminum",
    name: "SLM 3D-Printed Aluminum AlSi10Mg (68 GPa)",
    short_name: "SLM AlSi10Mg",
    youngs_modulus_gpa: 68.0,
    hdt_c: 300,
    creep_tension_limit_n: 230,
    cnc_machined: true,
    manufacturing_process: "slm",
    kit_cost_usd: 135,
    carriage_mass_delta_g: 10,
    color_hex: "#b8c4d0",
  },
  {
    id: "slm_ti6al4v",
    name: "SLM 3D-Printed Titanium Ti-6Al-4V (110 GPa)",
    short_name: "SLM Ti-6Al-4V",
    youngs_modulus_gpa: 110.0,
    hdt_c: 450,
    creep_tension_limit_n: 340,
    cnc_machined: true,
    manufacturing_process: "slm",
    kit_cost_usd: 295,
    carriage_mass_delta_g: 28,
    color_hex: "#7c7d8c",
  },
  {
    id: "slm_maraging_steel",
    name: "SLM Maraging Steel MS1 1.2709 (180 GPa)",
    short_name: "SLM MS1 Steel",
    youngs_modulus_gpa: 180.0,
    hdt_c: 450,
    creep_tension_limit_n: 380,
    cnc_machined: true,
    manufacturing_process: "slm",
    kit_cost_usd: 275,
    carriage_mass_delta_g: 64,
    color_hex: "#6b7280",
  },
  {
    id: "slm_316l_steel",
    name: "SLM 316L Stainless Steel (185 GPa)",
    short_name: "SLM 316L Steel",
    youngs_modulus_gpa: 185.0,
    hdt_c: 450,
    creep_tension_limit_n: 340,
    cnc_machined: true,
    manufacturing_process: "slm",
    kit_cost_usd: 220,
    carriage_mass_delta_g: 62,
    color_hex: "#94a3b8",
  },
  {
    id: "slm_17_4ph_steel",
    name: "SLM 17-4PH Stainless Steel H900 (190 GPa)",
    short_name: "SLM 17-4PH",
    youngs_modulus_gpa: 190.0,
    hdt_c: 450,
    creep_tension_limit_n: 380,
    cnc_machined: true,
    manufacturing_process: "slm",
    kit_cost_usd: 245,
    carriage_mass_delta_g: 60,
    color_hex: "#7c8798",
  },
  {
    id: "aluminum_5052_sheet",
    name: "Laser-Cut Aluminum 5052-H32 Sheet (70.3 GPa)",
    short_name: "Al 5052 Sheet",
    youngs_modulus_gpa: 70.3,
    hdt_c: 300,
    creep_tension_limit_n: 175,
    cnc_machined: true,
    manufacturing_process: "sheet_metal",
    kit_cost_usd: 85,
    carriage_mass_delta_g: 42,
    color_hex: "#94a3b8",
  },
  {
    id: "sheet_metal_steel",
    name: "Laser-Cut Steel Sheet (generic, 3–5mm, 200 GPa)",
    short_name: "Sheet Metal Steel",
    youngs_modulus_gpa: 200.0,
    hdt_c: 400,
    creep_tension_limit_n: 320,
    cnc_machined: true,
    manufacturing_process: "sheet_metal",
    kit_cost_usd: 85,
    carriage_mass_delta_g: 55,
    color_hex: "#64748b",
  },
  {
    id: "aluminum_6061_t6",
    name: "CNC Aluminum 6061-T6 (68.9 GPa)",
    short_name: "CNC Al 6061",
    youngs_modulus_gpa: 68.9,
    hdt_c: 300,
    creep_tension_limit_n: 250,
    cnc_machined: true,
    manufacturing_process: "cnc",
    kit_cost_usd: 210,
    carriage_mass_delta_g: 42,
    color_hex: "#c6d0db",
  },
  {
    id: "aluminum_7075_t6",
    name: "CNC Aluminum 7075-T6 Billet (71.7 GPa)",
    short_name: "CNC Al 7075",
    youngs_modulus_gpa: 71.7,
    hdt_c: 300,
    creep_tension_limit_n: 280,
    cnc_machined: true,
    manufacturing_process: "cnc",
    kit_cost_usd: 285,
    carriage_mass_delta_g: 46,
    color_hex: "#cbd5e1",
  },
];

const FALLBACK_GANTRY_WEIGHT_CLASSES: GantryWeightClassItem[] = [
  {
    id: "ultralight_printed",
    name: "Ultralight Printed (141g)",
    short_name: "Ultralight Printed",
    carriage_mass_g: 141,
    suggested_bracket_material: "abs_printed",
    notes:
      "Minimalist printed XY joints & lightweight Y-carriages (141 g on MGN12H / 85 g on MGN9H).",
  },
  {
    id: "standard_printed",
    name: "Standard Printed (196g)",
    short_name: "Standard Printed",
    carriage_mass_g: 196,
    suggested_bracket_material: "abs_printed",
    notes:
      "Stock Voron 2.4 / Trident printed ABS/ASA XY joints, idlers & Y-carriages (196 g on MGN12H / 140 g on MGN9H).",
  },
  {
    id: "stiffness_printed_cf",
    name: "Stiffness-Optimized Printed CF (185g)",
    short_name: "Printed CF Stiff",
    carriage_mass_g: 185,
    suggested_bracket_material: "ppa_cf_printed",
    notes: "Beefed-up double-shear PPA-CF / PET-CF XY joints & gusseted Y-carriages.",
  },
  {
    id: "cnc_al_light",
    name: "CNC Aluminum Light (210g)",
    short_name: "CNC Al Light",
    carriage_mass_g: 210,
    suggested_bracket_material: "aluminum_6061_t6",
    notes: "Pocketed CNC 6061-T6 XY joints & lightweight machined Y-carriages.",
  },
  {
    id: "monolith_cnc_awd",
    name: "LDO Monolith CNC 6061 AWD (Scale-Weighed)",
    short_name: "Monolith CNC AWD",
    carriage_mass_g: 214,
    suggested_bracket_material: "aluminum_6061_t6",
    notes:
      "Scale-weighed LDO Monolith CNC 6061 AWD (CloakedWayne): 2× 75.9 g CNC XY-joints + 2× 48.3 g LDO MGN12H + fasteners = 256 g dressed (214 g base + 42 g Al; MGN9H ~210 g).",
  },
  {
    id: "monolith_slm_mgn12h",
    name: "Monolith SLM Aluminum XY-Joints (Scale-Weighed)",
    short_name: "Monolith SLM Al",
    carriage_mass_g: 182.4,
    suggested_bracket_material: "slm_aluminum",
    notes:
      "1-piece SLM AlSi10Mg XY-joints (47.9 g bare each; 96.2 g w/ MGN12H carriage -> 192.4 g dressed pair, saving 56 g/pair vs LDO CNC MGN12H).",
  },
  {
    id: "dderg_ti_mgn9h",
    name: "dderg Ultralight Milled + Hollow Ti Live-Shafts (MGN9H)",
    short_name: "dderg Ti MGN9H",
    carriage_mass_g: 156.2,
    suggested_bracket_material: "aluminum_6061_t6",
    notes:
      "dderg lightweight milled XY-joints with hollow Ti live shafts & Ti hardware (42.1 g bare / 67.3 g w/ MGN9H -> 134.6 g pair, -67.6 g vs LDO MGN9H).",
  },
  {
    id: "monolith_sheet_metal",
    name: "Monolith v1.5 Sheet Metal (3–3.2mm XY-Joints)",
    short_name: "Monolith Sheet Metal",
    carriage_mass_g: 235,
    suggested_bracket_material: "aluminum_5052_sheet",
    notes:
      "Monolith laser-cut aluminium sheet-metal gantry (3–3.2 mm XY-joint plates, 4.7–5 mm motor mounts & tensioners); pick the Monolith Sheet-Metal kit for the CAD stations.",
  },
  {
    id: "cnc_al_heavy",
    name: "CNC Aluminum Heavy-Duty (280g)",
    short_name: "CNC Al Heavy",
    carriage_mass_g: 280,
    suggested_bracket_material: "aluminum_7075_t6",
    notes: "Heavy billet CNC 7075-T6 AWD / double-shear XY blocks & thick Y-carriages.",
  },
];

const FALLBACK_RAIL_PRELOAD_FRACTION: Record<RailPreloadType, number> = {
  ZF: 0.002,
  Z0: 0.01,
  Z1: 0.03,
  ZA: 0.06,
  ZB: 0.1,
};

const FALLBACK_BEARING_PLAY_UM: Record<BearingClearanceClass, number> = {
  C2: 3.5,
  CN: 7.5,
  C3: 15.5,
};


const FALLBACK_BELT_ROUTING_PARAMS: Record<
  BeltRoutingType,
  { span_factor: number; idler_stiffness_factor: number }
> = {
  stock_corexy: { span_factor: 1.0, idler_stiffness_factor: 1.0 },
  monolith_short: { span_factor: 0.86, idler_stiffness_factor: 1.45 },
};


const BUS_VOLTAGE_PRESETS = [24, 36, 48, 60, 310];

const LINEAR_RAIL_PROFILES: Array<{ id: string; label: string; shortLabel: string }> = [
  { id: "mgn9_rail", label: "MGN9H (9×6.5mm)", shortLabel: "MGN9H" },
  { id: "mgn12_rail", label: "MGN12H (12×8mm)", shortLabel: "MGN12H" },
  { id: "mgn15_rail", label: "MGN15H (15×10mm)", shortLabel: "MGN15H" },
];

const X_LINEAR_RAIL_PROFILES: Array<{ id: string; label: string; shortLabel: string }> = [
  { id: "mgn9_rail", label: "MGN9H (9×6.5mm, 380 g/m)", shortLabel: "MGN9H" },
  {
    id: "mgn9_pocketed_rail",
    label: "Pocketed MGN9H (9×6.5mm, 299 g/m · Tet10)",
    shortLabel: "Pocketed MGN9H",
  },
  { id: "mgn12_rail", label: "MGN12H (12×8mm, 650 g/m)", shortLabel: "MGN12H" },
  {
    id: "mgn12_hollow_rail",
    label: "Hollow MGN12H (12×8mm, 441 g/m · Tet10)",
    shortLabel: "Hollow MGN12H",
  },
  {
    id: "mgn12_pocketed_rail",
    label: "Pocketed MGN12H (12×8mm, 485 g/m · Tet10)",
    shortLabel: "Pocketed MGN12H",
  },
  { id: "mgn15_rail", label: "MGN15H (15×10mm, 1060 g/m)", shortLabel: "MGN15H" },
  {
    id: "mgn15_pocketed_rail",
    label: "Pocketed MGN15H (15×10mm, 731 g/m · Tet10)",
    shortLabel: "Pocketed MGN15H",
  },
];

const FALLBACK_X_RAIL_MOUNTS: RailMountOption<XRailMountType>[] = [
  {
    id: "front",
    name: "Front Face (-Y)",
    short_name: "Front",
    notes: "Standard Voron front mount — maximum Y-axis composite bending stiffness",
  },
  {
    id: "top",
    name: "Top Face (+Z)",
    short_name: "Top",
    notes: "Top-mounted X rail — maximum vertical Z-axis stiffness",
  },
  {
    id: "bottom",
    name: "Bottom Face (-Z)",
    short_name: "Bottom",
    notes: "Under-slung X rail — shorter nozzle drop and lower X-beam pitch twist",
  },
  {
    id: "dual_top_bottom",
    name: "Dual Top + Bottom (±Z)",
    short_name: "Dual Top+Bot",
    notes: "Symmetric twin steel rails top & bottom — highest Z/torsional stiffness",
  },
];

const FALLBACK_Y_RAIL_MOUNTS: RailMountOption<YRailMountType>[] = [
  {
    id: "top",
    name: "Top Face (+Z)",
    short_name: "Top",
    notes: "Standard top-face Y linear rails",
  },
  {
    id: "inner",
    name: "Inner Side (±X)",
    short_name: "Inner Side",
    notes: "Inward side-mounted Y rails — maximum lateral X-axis bending stiffness",
  },
  {
    id: "bottom",
    name: "Bottom Face (-Z)",
    short_name: "Bottom",
    notes: "Under-slung bottom-face Y rails",
  },
];

function railProfileShort(id?: string): string {
  if (!id) return "MGN12H";
  const found = X_LINEAR_RAIL_PROFILES.find((r) => r.id === id);
  if (found) return found.shortLabel;
  if (id.includes("mgn9")) return "MGN9H";
  if (id.includes("mgn12")) return "MGN12H";
  return id;
}

function shortMotorName(name: string): string {
  return name.split("(")[0].trim() || name;
}

const RAIL_PRELOAD_OPTIONS: Array<{ id: RailPreloadType; label: string; shortLabel: string }> = [
  { id: "ZF", label: "ZF Clearance", shortLabel: "ZF" },
  { id: "Z0", label: "Z0 Very Light", shortLabel: "Z0" },
  { id: "Z1", label: "Z1 Light Preload", shortLabel: "Z1" },
  { id: "ZA", label: "ZA Medium", shortLabel: "ZA" },
  { id: "ZB", label: "ZB Heavy", shortLabel: "ZB" },
];

const FALLBACK_RAIL_QUALITIES: Array<{
  id: RailQualityType;
  name: string;
  short_name: string;
  stiffness_mult: number;
  drag_mult: number;
  cost_mult: number;
  notes: string;
}> = [
  {
    id: "budget_generic",
    name: "Budget / Generic Clone",
    short_name: "Budget Clone",
    stiffness_mult: 0.55,
    drag_mult: 1.45,
    cost_mult: 0.45,
    notes: "Loose ball-groove tolerance & uneven preload — noticeable carriage roll play.",
  },
  {
    id: "midgrade_matched",
    name: "Matched 3D-Printer Grade (LDO / HoneyBadger)",
    short_name: "LDO / Matched",
    stiffness_mult: 0.85,
    drag_mult: 1.05,
    cost_mult: 0.78,
    notes: "QC-matched carriage & rail set; smooth glide and solid value for CoreXY builds.",
  },
  {
    id: "hiwin_genuine",
    name: "Genuine HIWIN / PMI (Grade C/H)",
    short_name: "HIWIN",
    stiffness_mult: 1.0,
    drag_mult: 1.0,
    cost_mult: 1.0,
    notes: "Datasheet Hertzian ball contact stiffness with consistent preload and low drag.",
  },
  {
    id: "precision_thk_nsk",
    name: "Precision Ground (THK / NSK / IKO Grade P)",
    short_name: "THK / NSK P",
    stiffness_mult: 1.28,
    drag_mult: 0.85,
    cost_mult: 2.1,
    notes: "Precision-ground raceways & tight ball sorting for peak roll stiffness and ultra-low drag.",
  },
];

const RAIL_BLOCK_OPTIONS: Array<{ id: RailBlockType; label: string; shortLabel: string }> = [
  { id: "C", label: "C — Standard Block (Lighter)", shortLabel: "C" },
  { id: "H", label: "H — Long Block (High Roll/Pitch)", shortLabel: "H" },
];

const RAIL_BACKER_OPTIONS: Array<{ id: RailBackerMaterialType; label: string; shortLabel: string }> = [
  { id: "none", label: "None", shortLabel: "None" },
  { id: "titanium_grade5", label: "Titanium Gr5 (Anti-Bow)", shortLabel: "Ti Gr5" },
  { id: "steel_4140", label: "Steel 4140 (Anti-Bow)", shortLabel: "Steel 4140" },
];

const CF_RAIL_MOUNTING_OPTIONS: Array<{
  id: CFRailMountingType;
  label: string;
  shortLabel: string;
}> = [
  { id: "auto", label: "Auto (Carbonara 2-Wall / Bare)", shortLabel: "Auto" },
  {
    id: "two_wall_clamped_inserts",
    label: "2-Wall Printed Inserts (Carbonara · PET-CF + M3×28)",
    shortLabel: "2-Wall Printed Inserts",
  },
  {
    id: "metal_inserts",
    label: "Machined Al 6061 Inserts (Nut-Bar + M5 End-Plugs)",
    shortLabel: "Machined Al Inserts",
  },
  {
    id: "single_wall_bare",
    label: "Single-Wall Bare Bolted (1 Wall)",
    shortLabel: "Single-Wall Bare",
  },
];

const BEARING_CLEARANCE_OPTIONS: Array<{ id: BearingClearanceClass; label: string; shortLabel: string }> = [
  { id: "C2", label: "C2 Tight", shortLabel: "C2" },
  { id: "CN", label: "CN Standard", shortLabel: "CN" },
  { id: "C3", label: "C3 Loose", shortLabel: "C3" },
];


const BELT_ROUTING_OPTIONS: Array<{
  id: BeltRoutingType;
  label: string;
  shortLabel: string;
  hint: string;
}> = [
  {
    id: "stock_corexy",
    label: "Stock CoreXY Routing",
    shortLabel: "Stock CoreXY",
    hint: "Standard full-perimeter CoreXY belt loop with conventional fixed-pin idlers.",
  },
  {
    id: "monolith_short",
    label: "Monolith Short Path + Live-Shaft Idlers",
    shortLabel: "Monolith Short",
    hint: "Shortened belt spans + rigid live-shaft idler bearings boost belt frequency and curb idler deflection.",
  },
];

export interface DesignGantrySectionProps {
  spec: PrinterSpecData;
  catalog: CatalogResponse;
  sim: SimulationResponse | null;
  showHints: boolean;
  advancedMode: boolean;
  update: (mutator: (draft: PrinterSpecData) => void, changeLabel?: string) => void;
  updatePositiveNum: (
    raw: string,
    mutator: (draft: PrinterSpecData, val: number) => void,
    changeLabelBuilder: (val: number) => string
  ) => void;
  profileLabel: (id: string) => string;
  materialLabel: (id: string) => string;
}

export const DesignGantrySection: React.FC<DesignGantrySectionProps> = ({
  spec,
  catalog,
  sim,
  showHints,
  advancedMode,
  update,
  updatePositiveNum,
  profileLabel,
  materialLabel,
}) => {
  const beltDyn = sim?.modal_fea?.belt_dynamics ?? null;

  type MotorRecCandidate = {
    preset_id: string;
    name: string;
    x_preset_id: string;
    x_motor_name: string;
    x_motor_mass_g: number;
    y_preset_id: string;
    y_motor_name: string;
    y_motor_mass_g: number;
    x_pulley_teeth: number;
    y_pulley_teeth: number;
    motor_mass_g: number;
    holding_torque_nm: number;
    inductance_mh: number;
    usable_accel_mm_s2: number;
    motor_max_velocity_mm_s: number;
    est_winding_temp_c: number;
    thermal_risk: boolean;
    pulley_fatigue_risk?: boolean;
    y_moving_mass_g: number;
    y_mass_delta_g: number;
    score: number;
    badge: string;
    reason: string;
    is_current: boolean;
  };
  const [searchXMotor, setSearchXMotor] = useState<boolean>(true);
  const [searchYMotor, setSearchYMotor] = useState<boolean>(false);
  const [searchXPulley, setSearchXPulley] = useState<boolean>(false);
  const [searchYPulley, setSearchYPulley] = useState<boolean>(false);
  const [motorRecLoading, setMotorRecLoading] = useState<boolean>(false);
  const [motorRecError, setMotorRecError] = useState<string | null>(null);
  const [motorRecShowAll, setMotorRecShowAll] = useState<boolean>(false);
  const [motorRecData, setMotorRecData] = useState<{
    axis: string;
    supply_voltage_v: number;
    search_space_size?: number;
    searched?: {
      x_motor: boolean;
      y_motor: boolean;
      x_pulley: boolean;
      y_pulley: boolean;
    };
    candidates: MotorRecCandidate[];
  } | null>(null);

  const isDecoupledDrive =
    spec.architecture === "box_cartesian" || spec.architecture === "cartesian_bedslinger";

  const runMotorRecommender = async () => {
    const doXMot = searchXMotor;
    const doYMot = isDecoupledDrive && searchYMotor;
    const doXPul = searchXPulley;
    const doYPul = isDecoupledDrive && searchYPulley;
    if (!doXMot && !doYMot && !doXPul && !doYPul) {
      setMotorRecError("Select at least one motor or pulley option to search.");
      return;
    }
    setMotorRecLoading(true);
    setMotorRecError(null);
    try {
      const resp = await fetch("/api/recommend/motors", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          spec,
          search_x_motor: doXMot,
          search_y_motor: doYMot,
          search_x_pulley: doXPul,
          search_y_pulley: doYPul,
          top_n: 27,
        }),
      });
      if (!resp.ok) {
        const txt = await resp.text();
        throw new Error(txt || `HTTP ${resp.status}`);
      }
      const data = await resp.json();
      setMotorRecData(data);
    } catch (err) {
      setMotorRecError(err instanceof Error ? err.message : "Failed to rank drivetrain options");
    } finally {
      setMotorRecLoading(false);
    }
  };

  const [notchDraft, setNotchDraft] = useState<string>(
    spec.kinematics.notch_filter_hz != null ? String(Math.round(spec.kinematics.notch_filter_hz)) : ""
  );

  const [awdEqBwDraft, setAwdEqBwDraft] = useState<number>(
    Number((spec.kinematics.awd_equalizer_bw_hz ?? 2.0).toFixed(1))
  );
  const awdEqBwTimerRef = useRef<number | null>(null);

  const [notchDepthDraft, setNotchDepthDraft] = useState<number>(
    Number((spec.kinematics.notch_depth_db ?? 12.0).toFixed(1))
  );
  const notchDepthTimerRef = useRef<number | null>(null);

  const [notchQDraft, setNotchQDraft] = useState<number>(
    Number((spec.kinematics.notch_q ?? 1.75).toFixed(2))
  );
  const notchQTimerRef = useRef<number | null>(null);

  useEffect(() => {
    const nf = spec.kinematics.notch_filter_hz;
    setNotchDraft(nf != null && nf > 0 ? String(Math.round(nf)) : "");
  }, [spec.kinematics.notch_filter_hz]);

  useEffect(() => {
    setAwdEqBwDraft(Number((spec.kinematics.awd_equalizer_bw_hz ?? 2.0).toFixed(1)));
  }, [spec.kinematics.awd_equalizer_bw_hz]);

  useEffect(() => {
    setNotchDepthDraft(Number((spec.kinematics.notch_depth_db ?? 12.0).toFixed(1)));
  }, [spec.kinematics.notch_depth_db]);

  useEffect(() => {
    setNotchQDraft(Number((spec.kinematics.notch_q ?? 1.75).toFixed(2)));
  }, [spec.kinematics.notch_q]);

  useEffect(() => {
    return () => {
      if (awdEqBwTimerRef.current != null) window.clearTimeout(awdEqBwTimerRef.current);
      if (notchDepthTimerRef.current != null) window.clearTimeout(notchDepthTimerRef.current);
      if (notchQTimerRef.current != null) window.clearTimeout(notchQTimerRef.current);
    };
  }, []);

  const currentRailPreload: RailPreloadType = spec.gantry.rail_preload ?? "Z0";
  const currentRailQuality: RailQualityType = spec.gantry.rail_quality ?? "hiwin_genuine";
  const railQualityOptions =
    catalog.rail_qualities && catalog.rail_qualities.length > 0
      ? catalog.rail_qualities
      : FALLBACK_RAIL_QUALITIES;
  const selectedRailQuality =
    railQualityOptions.find((q) => q.id === currentRailQuality) ?? railQualityOptions[2] ?? railQualityOptions[0];
  const currentRailBlock: RailBlockType = spec.gantry.rail_block_type ?? "H";
  const currentRailBoltPitch: number = spec.gantry.rail_bolt_pitch_mm ?? 25;
  const currentRailBacker: RailBackerMaterialType = spec.gantry.rail_backer_material ?? "none";
  const currentCfRailMounting: CFRailMountingType = spec.gantry.cf_rail_mounting ?? "auto";
  const isHollowTubeXBeam =
    spec.gantry.x_beam_profile.includes("_tube_") ||
    spec.gantry.x_beam_profile.startsWith("cf_") ||
    spec.gantry.x_beam_material.startsWith("carbon_fiber");
  const currentIdlerShaftMm: number = spec.gantry.belt.idler_shaft_diameter_mm ?? 5;
  const currentBearingClass: BearingClearanceClass = spec.gantry.belt.bearing_clearance_class ?? "CN";
  const currentDriveType: DriveType = spec.kinematics.drive_type ?? "open_loop_stepper";
  const currentBeltRouting: BeltRoutingType = spec.gantry.belt_routing ?? "stock_corexy";

  const beltRoutingCatalogEntry = catalog.belt_routings?.find((r) => r.id === currentBeltRouting);
  const beltRoutingOptionMeta =
    BELT_ROUTING_OPTIONS.find((o) => o.id === currentBeltRouting) ?? BELT_ROUTING_OPTIONS[0];

  const currentServoVelBw: number = spec.kinematics.servo_vel_bw_hz ?? 450;
  const currentServoPosBw: number = spec.kinematics.servo_pos_bw_hz ?? 25;
  const currentServoVelIntegrator: boolean = Boolean(spec.kinematics.servo_vel_integrator ?? false);

  const commitNotchFilter = (raw: string) => {
    const trimmed = raw.trim();
    const prevVal = spec.kinematics.notch_filter_hz ?? null;
    if (trimmed === "") {
      if (prevVal === null) return;
      update(
        (d) => {
          d.kinematics.notch_filter_hz = null;
        },
        `Notch Filter: ${Math.round(prevVal)} Hz → Off`
      );
      return;
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed) || parsed <= 0) return;
    const clamped = Math.max(20, Math.min(500, Math.round(parsed)));
    setNotchDraft(String(clamped));
    if (prevVal != null && Math.round(prevVal) === clamped) return;
    const prevLbl = prevVal != null && prevVal > 0 ? `${Math.round(prevVal)} Hz` : "Off";
    update(
      (d) => {
        d.kinematics.notch_filter_hz = clamped;
      },
      `Notch Filter: ${prevLbl} → ${clamped} Hz`
    );
  };

  const driveMode: "2wd" | "awd" = spec.gantry.drive_mode || "2wd";
  const isOpenLoopDrive = currentDriveType === "open_loop_stepper";
  const currentLpv = Boolean(spec.kinematics.lpv_workspace_scheduling ?? false);
  const currentAwdSync: AwdSyncMode = spec.kinematics.awd_sync_mode ?? "none";
  const currentAwdEqBw = spec.kinematics.awd_equalizer_bw_hz ?? 2.0;
  const currentNotchDepthDb = spec.kinematics.notch_depth_db ?? 12.0;
  const currentNotchQ = spec.kinematics.notch_q ?? 1.75;
  const currentPinRotor = Boolean(spec.kinematics.pin_rotor_ff ?? false);
  const currentImuDamping = Boolean(spec.kinematics.toolhead_imu_active_damping ?? false);
  const currentModeSpaceFf = Boolean(spec.kinematics.mode_space_torque_ff ?? false);
  const currentBeltFreqMap = Boolean(spec.kinematics.belt_freq_map ?? false);
  const currentMapResidualPct = spec.kinematics.belt_freq_map_residual_spread_pct ?? 3.0;
  const currentBedSpreadSource: BeltFreqBedSpreadSource = spec.kinematics.belt_freq_bed_spread ?? "workspace";
  const currentBedSpreadPct = spec.kinematics.belt_freq_bed_spread_pct ?? 5.0;
  const currentWindow: number | "auto" = spec.kinematics.smoother_window_belt_periods ?? "auto";
  const currentFfSource: FocFeedforwardSource = spec.kinematics.foc_ff_source ?? "internal";
  const currentMaxMotorAccel = spec.kinematics.smoother_max_motor_accel_factor ?? 2.0;

  const currentSmartIdler = Boolean(spec.gantry.smart_idler_encoder ?? false);
  const currentAwdDiffTelem = Boolean(spec.gantry.awd_diff_encoder_telemetry ?? false);
  const currentLoadCell = Boolean(spec.gantry.load_cell_tensioner ?? false);
  const currentLinearEnc = Boolean(spec.gantry.linear_axis_encoders ?? false);
  const currentTmdMassG = spec.toolhead.tmd_mass_g ?? 0;
  const currentTmdTarget = spec.toolhead.tmd_target ?? "belt_mode";

  const isAwdFocDrive = driveMode === "awd" && !isOpenLoopDrive;
  const isFlatnessShaper = FLATNESS_SHAPER_IDS.includes(spec.kinematics.input_shaper);
  const activeBoltOnCount =
    (isAwdFocDrive ? (currentAwdDiffTelem ? 1 : 0) : (currentSmartIdler ? 1 : 0)) +
    (currentLoadCell ? 1 : 0) +
    (currentLinearEnc ? 1 : 0) +
    (currentTmdMassG > 0 ? 1 : 0);
  const activeWhatIfCount =
    (currentLpv ? 1 : 0) +
    (currentPinRotor ? 1 : 0) +
    (currentImuDamping ? 1 : 0) +
    (currentModeSpaceFf ? 1 : 0);
  const activeBetaCount =
    (isFlatnessShaper ? 1 : 0) +
    (currentBeltFreqMap ? 1 : 0) +
    (currentFfSource === "host_table" && !isOpenLoopDrive ? 1 : 0) +
    (currentAwdSync !== "none" ? 1 : 0) +
    activeBoltOnCount +
    activeWhatIfCount;

  const expectedBetaAwdSync: AwdSyncMode =
    driveMode === "awd" ? "position_equalizer" : "none";
  const allWhatIfOff = activeWhatIfCount === 0;
  // Built preset: maximize usable accel via belt-stretch compensation (FOC + Host Table + Map).
  const isStretchCompStackActive =
    currentDriveType === "foc_servo" &&
    !isFlatnessShaper &&
    currentFfSource === "host_table" &&
    currentBeltFreqMap &&
    currentAwdSync === expectedBetaAwdSync &&
    activeBoltOnCount === 0 &&
    allWhatIfOff;

  const notchPhaseMetrics = computeNotchPhaseMetrics(notchDepthDraft, notchQDraft);

  const commitAwdEqBw = (nextVal: number) => {
    const clamped = Math.max(0.5, Math.min(15.0, Math.round(nextVal * 2) / 2));
    if (Math.abs(clamped - currentAwdEqBw) < 0.05) return;
    update(
      (d) => {
        d.kinematics.awd_equalizer_bw_hz = clamped;
      },
      `AWD Equalizer BW: ${currentAwdEqBw.toFixed(1)} Hz → ${clamped.toFixed(1)} Hz`
    );
  };

  const handleAwdEqBwSliderChange = (nextVal: number) => {
    const rounded = Math.round(nextVal * 2) / 2;
    setAwdEqBwDraft(rounded);
    if (awdEqBwTimerRef.current != null) window.clearTimeout(awdEqBwTimerRef.current);
    awdEqBwTimerRef.current = window.setTimeout(() => commitAwdEqBw(rounded), 200);
  };

  const commitNotchDepth = (nextVal: number) => {
    const clamped = Math.max(3.0, Math.min(30.0, Math.round(nextVal * 2) / 2));
    if (Math.abs(clamped - currentNotchDepthDb) < 0.05) return;
    update(
      (d) => {
        d.kinematics.notch_depth_db = clamped;
      },
      `Notch Depth: ${currentNotchDepthDb.toFixed(1)} dB → ${clamped.toFixed(1)} dB`
    );
  };

  const handleNotchDepthSliderChange = (nextVal: number) => {
    const rounded = Math.round(nextVal * 2) / 2;
    setNotchDepthDraft(rounded);
    if (notchDepthTimerRef.current != null) window.clearTimeout(notchDepthTimerRef.current);
    notchDepthTimerRef.current = window.setTimeout(() => commitNotchDepth(rounded), 200);
  };

  const commitNotchQ = (nextVal: number) => {
    const clamped = Math.max(0.5, Math.min(8.0, Math.round(nextVal * 20) / 20));
    if (Math.abs(clamped - currentNotchQ) < 0.01) return;
    update(
      (d) => {
        d.kinematics.notch_q = clamped;
      },
      `Notch Q: ${currentNotchQ.toFixed(2)} → ${clamped.toFixed(2)}`
    );
  };

  const handleNotchQSliderChange = (nextVal: number) => {
    const rounded = Math.round(nextVal * 20) / 20;
    setNotchQDraft(rounded);
    if (notchQTimerRef.current != null) window.clearTimeout(notchQTimerRef.current);
    notchQTimerRef.current = window.setTimeout(() => commitNotchQ(rounded), 200);
  };

  const handleLoadStretchCompStack = () => {
    update(
      (d) => {
        d.kinematics.drive_type = "foc_servo";
        if (d.kinematics.servo_vel_bw_hz == null) {
          d.kinematics.servo_vel_bw_hz = 450;
        }
        // Keep stock auto shaper recommendation intact; belt-stretch compensation gains show on the Kalico card.
        if (FLATNESS_SHAPER_IDS.includes(d.kinematics.input_shaper)) {
          d.kinematics.input_shaper = "auto";
        }
        d.kinematics.foc_ff_source = "host_table";
        d.kinematics.belt_freq_map = true;
        d.kinematics.smoother_window_belt_periods = "auto";
        d.kinematics.awd_sync_mode =
          d.gantry.drive_mode === "awd" ? "position_equalizer" : "none";
        d.kinematics.awd_equalizer_bw_hz = 2.0;
        // Not built in the firmware: left off so the result is what the machine can run.
        d.kinematics.lpv_workspace_scheduling = false;
        d.kinematics.pin_rotor_ff = false;
        d.kinematics.toolhead_imu_active_damping = false;
        d.kinematics.mode_space_torque_ff = false;
        d.gantry.smart_idler_encoder = false;
        d.gantry.awd_diff_encoder_telemetry = false;
        d.gantry.load_cell_tensioner = false;
        d.gantry.linear_axis_encoders = false;
        d.toolhead.tmd_mass_g = 0;
      },
      "Loaded Kalico Stretch-Comp Stack (FOC + Map + Host Table)"
    );
  };

  const handleDisableBetaStack = () => {
    update(
      (d) => {
        if (FLATNESS_SHAPER_IDS.includes(d.kinematics.input_shaper)) {
          d.kinematics.input_shaper = "auto";
        }
        d.kinematics.lpv_workspace_scheduling = false;
        d.kinematics.awd_sync_mode = "none";
        d.kinematics.pin_rotor_ff = false;
        d.kinematics.toolhead_imu_active_damping = false;
        d.kinematics.mode_space_torque_ff = false;
        d.kinematics.belt_freq_map = false;
        d.kinematics.foc_ff_source = "internal";
        d.kinematics.smoother_window_belt_periods = "auto";
        d.gantry.smart_idler_encoder = false;
        d.gantry.awd_diff_encoder_telemetry = false;
        d.gantry.load_cell_tensioner = false;
        d.gantry.linear_axis_encoders = false;
        d.toolhead.tmd_mass_g = 0;
      },
      "Disabled Kalico / FOC & Bolt-On Upgrades"
    );
  };

  const doubleShearPulleys = Boolean(spec.gantry.double_shear_pulleys);
  const beltPluckHz = sim?.kinematics.belt_pluck_freq_150mm_hz;
  const beltPeakTensionN = sim?.kinematics.belt_peak_tension_n;
  const beltMaxWorkingN = sim?.kinematics.belt_max_working_tension_n;
  const beltOvertension = Boolean(sim?.kinematics.belt_overtension_risk);
  const shaftBendingRisk = Boolean(sim?.kinematics.shaft_bending_risk);

  const gantryBrackets: GantryBracketInfo[] =
    catalog.gantry_brackets && catalog.gantry_brackets.length > 0
      ? catalog.gantry_brackets
      : FALLBACK_GANTRY_BRACKETS;
  const gantryHardwareKits: GantryHardwareKitItem[] =
    catalog.gantry_hardware_kits && catalog.gantry_hardware_kits.length > 0
      ? catalog.gantry_hardware_kits
      : FALLBACK_GANTRY_HARDWARE_KITS;
  const currentHardwareKit: GantryHardwareKitType = spec.gantry.hardware_kit ?? "auto";
  const simGantryBrackets = sim?.geometry?.gantry_brackets;
  const isCadGantryKitActive = Boolean(simGantryBrackets?.cad_backed);
  const resolvedHardwareKitLabel =
    simGantryBrackets?.hardware_kit_label ??
    gantryHardwareKits.find((k) => k.id === simGantryBrackets?.hardware_kit)?.short_name ??
    null;
  const currentBracketId: BracketMaterialType = spec.gantry.bracket_material ?? "abs_printed";
  const selectedBracket =
    gantryBrackets.find((b) => b.id === currentBracketId) ?? gantryBrackets[0];
  const customBracketOverride = spec.gantry.custom_bracket_override ?? null;
  const simBracketStiffness = sim?.kinematics.bracket_stiffness_n_per_mm;
  const bracketCreepRisk = Boolean(sim?.kinematics.bracket_creep_risk);

  const gantryWeightClasses: GantryWeightClassItem[] =
    catalog.gantry_weight_classes && catalog.gantry_weight_classes.length > 0
      ? catalog.gantry_weight_classes
      : FALLBACK_GANTRY_WEIGHT_CLASSES;
  // Aftermarket XY-joints offered for the resolved gantry kit ("kit" = as shipped)
  const gantryXYJoints: GantryXYJointItem[] =
    catalog.gantry_xy_joints && catalog.gantry_xy_joints.length > 0
      ? catalog.gantry_xy_joints
      : FALLBACK_GANTRY_XY_JOINTS;
  const effectiveHardwareKitId: string =
    currentHardwareKit !== "auto" ? currentHardwareKit : (simGantryBrackets?.hardware_kit ?? "auto");
  const xyJointChoices = gantryXYJoints.filter(
    (o) => o.id === "kit" || o.compatible_kits.includes(effectiveHardwareKitId)
  );
  const requestedXYJoints = (spec.gantry.xy_joints ?? "kit") as GantryXYJointType;
  const currentXYJoints: GantryXYJointType = xyJointChoices.some((o) => o.id === requestedXYJoints)
    ? requestedXYJoints
    : "kit";
  const selectedXYJoint = xyJointChoices.find((o) => o.id === currentXYJoints) ?? null;

  const matchedWeightClass =
    gantryWeightClasses.find(
      (cls) => Math.abs(cls.carriage_mass_g - spec.gantry.carriage_mass_g) < 0.5
    ) ?? null;
  const bracketDeltaG = customBracketOverride
    ? Math.round(customBracketOverride.mass_delta_g ?? 0)
    : Math.round(selectedBracket.carriage_mass_delta_g ?? 0);
  const isSelectedBracketSlm =
    selectedBracket.manufacturing_process === "slm" || selectedBracket.id.startsWith("slm_");
  const isSelectedBracketSheetMetal =
    selectedBracket.manufacturing_process === "sheet_metal" ||
    selectedBracket.id === "sheet_metal_steel";
  const bracketDeltaShortLabel = customBracketOverride
    ? "CAD"
    : isSelectedBracketSlm
      ? "SLM"
      : isSelectedBracketSheetMetal
        ? "Steel"
        : selectedBracket.cnc_machined
          ? "CNC Al"
          : selectedBracket.short_name.replace(/^Printed\s+/i, "");
  const baseCarriageMassG = spec.gantry.carriage_mass_g;
  const dressedMovingXYJointsG = Number((baseCarriageMassG + bracketDeltaG).toFixed(2));
  const simMassSummary = sim?.geometry?.mass_summary ?? null;

  const xRailMounts: RailMountOption<XRailMountType>[] =
    catalog.x_rail_mounts && catalog.x_rail_mounts.length > 0
      ? catalog.x_rail_mounts
      : FALLBACK_X_RAIL_MOUNTS;
  const yRailMounts: RailMountOption<YRailMountType>[] =
    catalog.y_rail_mounts && catalog.y_rail_mounts.length > 0
      ? catalog.y_rail_mounts
      : FALLBACK_Y_RAIL_MOUNTS;
  const currentXRailMount: XRailMountType =
    spec.gantry.x_rail_mount ?? (spec.gantry.dual_x_rails ? "dual_top_bottom" : "front");
  const currentYRailMount: YRailMountType = spec.gantry.y_rail_mount ?? "top";
  const selectedXRailMount =
    xRailMounts.find((m) => m.id === currentXRailMount) ?? xRailMounts[0];
  const selectedYRailMount =
    yRailMounts.find((m) => m.id === currentYRailMount) ?? yRailMounts[0];
  const isFlyingGantry =
    (spec.architecture === "corexy" || spec.architecture === "box_cartesian") &&
    spec.bed.z_drive === "belted_quad_z";
  const currentXRailProfile = spec.gantry.x_rail_profile || "mgn12_rail";
  const currentYRailProfile = spec.gantry.y_rail_profile || "mgn9_rail";
  const xRailProfileOptions = X_LINEAR_RAIL_PROFILES.some((r) => r.id === currentXRailProfile)
    ? X_LINEAR_RAIL_PROFILES
    : [
        ...X_LINEAR_RAIL_PROFILES,
        { id: currentXRailProfile, label: profileLabel(currentXRailProfile), shortLabel: railProfileShort(currentXRailProfile) },
      ];
  const yRailProfileOptions = LINEAR_RAIL_PROFILES.some((r) => r.id === currentYRailProfile)
    ? LINEAR_RAIL_PROFILES
    : [
        ...LINEAR_RAIL_PROFILES,
        { id: currentYRailProfile, label: profileLabel(currentYRailProfile), shortLabel: railProfileShort(currentYRailProfile) },
      ];

  const stepperCatalog = catalog.steppers ?? [];
  const xyStepper = spec.kinematics.xy_stepper;
  const matchedStepper =
    stepperCatalog.find((s) => s.preset_id === xyStepper.preset_id) ??
    stepperCatalog.find((s) => s.name === xyStepper.name);
  const selectedStepperValue = matchedStepper ? matchedStepper.preset_id : "__custom__";
  const ratedCurrentA =
    typeof xyStepper.rated_current_a === "number" &&
    Number.isFinite(xyStepper.rated_current_a) &&
    xyStepper.rated_current_a > 0
      ? xyStepper.rated_current_a
      : 2.0;
  const runCurrentA = xyStepper.run_current_a ?? Math.min(ratedCurrentA, 1.2);
  const currentPctOfRated = Math.round((runCurrentA / ratedCurrentA) * 100);
  const phaseResistanceOhm = xyStepper.phase_resistance_ohm ?? 1.2;
  const motorPhases = xyStepper.motor_phases ?? 2;
  const estMotorHeatW = motorPhases * runCurrentA * runCurrentA * phaseResistanceOhm;
  const simXyStepper = sim?.spec?.kinematics?.xy_stepper;
  const simMatchesMotor = Boolean(
    simXyStepper &&
      simXyStepper.preset_id === xyStepper.preset_id &&
      Math.abs((simXyStepper.rated_current_a ?? 0) - ratedCurrentA) < 1e-3 &&
      Math.abs(
        (sim?.kinematics.motor_run_current_a ?? simXyStepper.run_current_a ?? 0) - runCurrentA
      ) < 0.05
  );
  const motorOvercurrent =
    runCurrentA > ratedCurrentA * 1.05 + 1e-6 ||
    (simMatchesMotor && Boolean(sim?.kinematics.motor_overcurrent_risk));

  return (
            <div className="section-card" data-design-section="gantry">
              <div className="section-title">
                <span>Gantry, Belts &amp; Kinematics</span>
                {simMassSummary && (
                  <span className="sub-block-tag" style={{ fontVariantNumeric: "tabular-nums" }}>
                    X {Math.round(simMassSummary.x_moving_mass_g)}g / Y{" "}
                    {Math.round(simMassSummary.y_moving_mass_g)}g
                  </span>
                )}
              </div>

              {customBracketOverride && (
                <div className="custom-bracket-pill">
                  <div className="custom-bracket-pill-text">
                    <span className="custom-bracket-dot" />
                    <span>
                      Custom CAD Bracket Active:{" "}
                      <strong>{customBracketOverride.label}</strong> (
                      {Math.round(customBracketOverride.stiffness_n_per_mm)} N/mm)
                    </span>
                  </div>
                  <button
                    type="button"
                    className="custom-bracket-clear-btn"
                    onClick={() =>
                      update(
                        (d) => {
                          d.gantry.custom_bracket_override = null;
                        },
                        `Custom CAD Bracket: ${customBracketOverride.label} → Cleared`
                      )
                    }
                  >
                    Clear
                  </button>
                </div>
              )}

              {spec.architecture === "corexy" && (() => {
                const kitAffectsItems = getGantryKitAffectsItems(
                  currentHardwareKit,
                  gantryHardwareKits
                );
                return (
                  <div className="field-row">
                    <label htmlFor="dp-gantry-hardware-kit">
                      <span>Gantry Kit / Upgrade</span>
                      {isCadGantryKitActive && (
                        <span
                          className="sub-block-tag ok"
                          title={
                            simGantryBrackets?.cad_stiffness_n_per_mm
                              ? `CAD-backed gantry hardware (${Math.round(simGantryBrackets.cad_stiffness_n_per_mm)} N/mm)`
                              : "Real 3D CAD gantry hardware meshes & stiffness active"
                          }
                        >
                          {currentHardwareKit === "auto" && resolvedHardwareKitLabel
                            ? `CAD · ${resolvedHardwareKitLabel}`
                            : "CAD-backed"}
                        </span>
                      )}
                    </label>
                    <select
                      id="dp-gantry-hardware-kit"
                      value={currentHardwareKit}
                      onChange={(e) => {
                        const nextKit = e.target.value as GantryHardwareKitType;
                        const prevLabel =
                          gantryHardwareKits.find((k) => k.id === currentHardwareKit)?.short_name ??
                          currentHardwareKit;
                        const nextLabel =
                          gantryHardwareKits.find((k) => k.id === nextKit)?.short_name ?? nextKit;
                        const draftPreview: PrinterSpecData = JSON.parse(JSON.stringify(spec));
                        const syncedChanges = applyGantryHardwareKit(
                          draftPreview,
                          nextKit,
                          gantryHardwareKits
                        );
                        const suffix =
                          syncedChanges.length > 0 ? ` (${syncedChanges.join(", ")})` : "";
                        update(
                          (d) => {
                            applyGantryHardwareKit(d, nextKit, gantryHardwareKits);
                          },
                          `Gantry Upgrade: ${prevLabel} → ${nextLabel}${suffix}`
                        );
                      }}
                    >
                      {(
                        [
                          ["complete", "Complete Models"],
                          ["wip_specific", "WIP Specific Models"],
                          ["generic_standin", "Generic Stand-Ins"],
                        ] as const
                      ).map(([statusKey, groupLabel]) => {
                        const groupKits = gantryHardwareKits.filter((kit) => {
                          if (kit.id === "auto" && currentHardwareKit !== "auto") return false;
                          const kitStatus =
                            kit.model_status ??
                            (kit.id === "auto" || kit.id === "procedural"
                              ? "generic_standin"
                              : "complete");
                          return kitStatus === statusKey;
                        });
                        if (groupKits.length === 0) return null;
                        return (
                          <optgroup key={statusKey} label={groupLabel}>
                            {groupKits.map((kit) => (
                              <option key={kit.id} value={kit.id}>
                                {kit.name}
                              </option>
                            ))}
                          </optgroup>
                        );
                      })}
                    </select>
                    <PresetAffectsStrip
                      visible={kitAffectsItems.length > 0}
                      items={kitAffectsItems}
                      suffix="· customize any field below"
                    />
                    {showHints && (
                      <div className="hint-line">
                        Upgrading your gantry kit automatically applies its drive mode, belt
                        routing, bracket material, double-shear pulleys, rail size &amp;
                        orientation, belt width/tension, and V2.4 Z-joint hardware.
                      </div>
                    )}
                  </div>
                );
              })()}

              {spec.architecture === "corexy" && effectiveHardwareKitId.startsWith("monolith_") && (
                <div className="field-grid-2">
                  <div className="field-row">
                    <label htmlFor="dp-monolith-protrusion">Motor Mounts</label>
                    <select
                      id="dp-monolith-protrusion"
                      value={spec.gantry.motor_mount_protrusion ?? "full_travel"}
                      title="Monolith motor-mount layout: Full Travel mounts stand 4 mm outside the frame (spaced panels or 4040 verticals); No Protrusion keeps them inside the stock frame and panels"
                      onChange={(e) => {
                        const nextVal = e.target.value as MotorMountProtrusionType;
                        const labels: Record<MotorMountProtrusionType, string> = {
                          full_travel: "Full Travel",
                          no_protrusion: "No Protrusion",
                        };
                        const prevKey = spec.gantry.motor_mount_protrusion ?? "full_travel";
                        update(
                          (d) => {
                            d.gantry.motor_mount_protrusion = nextVal;
                          },
                          `Motor Mounts: ${labels[prevKey]} → ${labels[nextVal]}`
                        );
                      }}
                    >
                      <option value="full_travel">Full Travel (FT)</option>
                      <option value="no_protrusion">No Protrusion (NP)</option>
                    </select>
                  </div>
                  {spec.gantry.belt.type === "gt2_6mm" && !effectiveHardwareKitId.startsWith("monolith_ldo_") && (
                    <div className="field-row">
                      <label htmlFor="dp-monolith-motor-layout">Motor Layout</label>
                      <select
                        id="dp-monolith-motor-layout"
                        value={spec.gantry.motor_shaft_layout ?? "long_shaft"}
                        title="6 mm belts only: long-shaft steppers on top of the mounts with the shaft in double shear below, or standard-shaft steppers hung under the mounts"
                        onChange={(e) => {
                          const nextVal = e.target.value as MotorShaftLayoutType;
                          const labels: Record<MotorShaftLayoutType, string> = {
                            long_shaft: "Long Shaft",
                            standard_shaft: "Standard Shaft",
                          };
                          const prevKey = spec.gantry.motor_shaft_layout ?? "long_shaft";
                          update(
                            (d) => {
                              d.gantry.motor_shaft_layout = nextVal;
                            },
                            `Motor Layout: ${labels[prevKey]} → ${labels[nextVal]}`
                          );
                        }}
                      >
                        <option value="long_shaft">Long Shaft (Motor on Top)</option>
                        <option value="standard_shaft">Standard Shaft (Motor Below)</option>
                      </select>
                    </div>
                  )}
                  {effectiveHardwareKitId.startsWith("monolith_sheet_") && (
                    <div className="field-row">
                      <label htmlFor="dp-monolith-sheet-grade">Sheet Grade</label>
                      <select
                        id="dp-monolith-sheet-grade"
                        value={currentBracketId}
                        title="Aluminium alloy the sheet-metal plates are cut from: 5052-H32 is what laser-cutting services stock by default in 3 mm and 5 mm; 6061-T6 and 7075-T6 are the stiffer-yield options"
                        onChange={(e) => {
                          const nextId = e.target.value as BracketMaterialType;
                          const nextItem =
                            gantryBrackets.find((b) => b.id === nextId) ?? gantryBrackets[0];
                          update(
                            (d) => {
                              d.gantry.bracket_material = nextId;
                              clearModelOverrideGroup(d, "gantry_bracket");
                            },
                            `Sheet Grade: ${selectedBracket.short_name} → ${nextItem.short_name}`
                          );
                        }}
                      >
                        {!["aluminum_5052_sheet", "aluminum_6061_t6", "aluminum_7075_t6"].includes(
                          currentBracketId
                        ) && <option value={currentBracketId}>{selectedBracket.name}</option>}
                        <option value="aluminum_5052_sheet">Al 5052-H32 (Most Common)</option>
                        <option value="aluminum_6061_t6">Al 6061-T6</option>
                        <option value="aluminum_7075_t6">Al 7075-T6</option>
                      </select>
                    </div>
                  )}
                  {showHints && (
                    <div className="hint-line">
                      The Monolith kits carry every published variant: the CAD station follows your
                      belt width, V2 or Trident frame, mount layout and Z-joints.
                    </div>
                  )}
                </div>
              )}

              {spec.architecture === "corexy" && xyJointChoices.length > 1 && (
                <div className="field-row">
                  <label htmlFor="dp-gantry-xy-joints">
                    <span>XY-Joints</span>
                    {currentXYJoints !== "kit" && selectedXYJoint?.verification && (
                      <span
                        className="sub-block-tag"
                        title="How the pair mass was obtained: measured = weighed as an assembly, calculated = sum of separately weighed parts"
                      >
                        {selectedXYJoint.verification} mass
                      </span>
                    )}
                  </label>
                  <select
                    id="dp-gantry-xy-joints"
                    value={currentXYJoints}
                    title="XY-joints fitted in place of the gantry kit's own. Picking one sets the Y carriage size and the XY-joints and Y-carriages mass that go with it."
                    onChange={(e) => {
                      const nextId = e.target.value as GantryXYJointType;
                      const prevLabel = selectedXYJoint?.short_name ?? currentXYJoints;
                      const nextLabel =
                        xyJointChoices.find((o) => o.id === nextId)?.short_name ?? nextId;
                      const draftPreview: PrinterSpecData = JSON.parse(JSON.stringify(spec));
                      const syncedChanges = applyGantryXYJoints(
                        draftPreview,
                        nextId,
                        effectiveHardwareKitId,
                        gantryXYJoints,
                        gantryHardwareKits
                      ).slice(1);
                      const suffix =
                        syncedChanges.length > 0 ? ` (${syncedChanges.join(", ")})` : "";
                      update(
                        (d) => {
                          applyGantryXYJoints(
                            d,
                            nextId,
                            effectiveHardwareKitId,
                            gantryXYJoints,
                            gantryHardwareKits
                          );
                        },
                        `XY-Joints: ${prevLabel} → ${nextLabel}${suffix}`
                      );
                    }}
                  >
                    {(() => {
                      const standardChoices = xyJointChoices.filter((o) => !o.experimental);
                      const experimentalChoices = xyJointChoices.filter((o) => o.experimental);
                      if (experimentalChoices.length === 0) {
                        return standardChoices.map((o) => (
                          <option key={o.id} value={o.id}>
                            {o.name}
                          </option>
                        ));
                      }
                      return (
                        <>
                          <optgroup label="Kit &amp; Community Hardware">
                            {standardChoices.map((o) => (
                              <option key={o.id} value={o.id}>
                                {o.name}
                              </option>
                            ))}
                          </optgroup>
                          <optgroup label="Highly Experimental — Generated SLM Concepts (Unbuilt)">
                            {experimentalChoices.map((o) => (
                              <option key={o.id} value={o.id}>
                                {o.name}
                              </option>
                            ))}
                          </optgroup>
                        </>
                      );
                    })()}
                  </select>
                  {selectedXYJoint?.experimental && (
                    <div className="belt-theory-callout theoretical">
                      <div className="belt-theory-header">
                        <span className="belt-tier-badge theoretical">
                          HIGHLY EXPERIMENTAL — GENERATED CONCEPT (UNBUILT)
                        </span>
                      </div>
                      <div className="belt-theory-summary">
                        {selectedXYJoint.experimental_note ??
                          "AI/solver-generated SLM concept CAD. Never physically printed, assembled, or ADXL-tested on a real machine; real-world fitment, SLM tolerances, fatigue, and resonance behavior are unverified."}
                      </div>
                    </div>
                  )}
                  <PresetAffectsStrip
                    visible={currentXYJoints !== "kit" && selectedXYJoint != null}
                    items={[
                      ...(selectedXYJoint?.experimental
                        ? [
                            {
                              label: "Status",
                              value: "Highly Experimental (Unbuilt Concept)",
                            },
                          ]
                        : []),
                      {
                        label: "Dressed Pair Mass",
                        value: `${selectedXYJoint?.dressed_pair_mass_g ?? "?"} g`,
                      },
                      {
                        label: "Y Carriages",
                        value: `${(selectedXYJoint?.settings?.y_rail_profile ?? "")
                          .replace("_rail", "")
                          .toUpperCase()}${selectedXYJoint?.settings?.rail_block_type ?? ""}`,
                      },
                      {
                        label: "XY-Joint Stiffness",
                        value:
                          selectedXYJoint?.stiffness_model === "kit_cad_stand_in"
                            ? "Kit CAD joint (stand-in, not measured)"
                            : selectedXYJoint?.stiffness_model === "baked_cad"
                              ? currentXYJoints === "apex_f1_al_mono_mgn9h" ||
                                currentXYJoints === "apex_f1_al_split_mgn9h" ||
                                currentXYJoints === "apex_f1_unibody_simp_al_mgn9h" ||
                                currentXYJoints === "apex_f1_unibody_gen_al_mgn9h"
                                ? "Baked CAD FEA (SLM AlSi10Mg)"
                                : "Baked CAD FEA (SLM Ti-6Al-4V)"
                              : "Kit CAD joint",
                      },
                    ]}
                  />
                  {showHints && (
                    <div className="hint-line">
                      {currentXYJoints !== "kit" && selectedXYJoint?.notes
                        ? selectedXYJoint.notes
                        : "Aftermarket XY-joints for this gantry kit. Lighter joints raise Y-axis resonance; the kit's own joints are used unless you pick another."}
                    </div>
                  )}
                </div>
              )}

              {isDecoupledDrive && (
                <div className="sub-block">
                  <div className="sub-block-title">
                    <span>Axis Actuation (Belt vs. Direct-Drive Linear)</span>
                    <span className="sub-block-tag">
                      {(spec.gantry.x_drive_kind ?? "belt") === "linear_motor" ||
                      (spec.gantry.y_drive_kind ?? "belt") === "linear_motor"
                        ? "WD DRIVE TL-7230"
                        : "Belted"}
                    </span>
                  </div>
                  <div className="field-grid-2">
                    <div className="field-row">
                      <label htmlFor="dp-x-drive-kind">X-Axis Drive</label>
                      <select
                        id="dp-x-drive-kind"
                        value={spec.gantry.x_drive_kind ?? "belt"}
                        onChange={(e) => {
                          const v = e.target.value as "belt" | "linear_motor";
                          update((d) => {
                            d.gantry.x_drive_kind = v;
                          }, `X-Axis Drive: ${v === "linear_motor" ? "WD DRIVE TL-7230 Linear Motor" : "Belt"}`);
                        }}
                      >
                        <option value="belt">Belt + Stepper</option>
                        <option value="linear_motor">Linear Motor (WD DRIVE TL-7230)</option>
                      </select>
                    </div>
                    <div className="field-row">
                      <label htmlFor="dp-y-drive-kind">Y-Axis Drive</label>
                      <select
                        id="dp-y-drive-kind"
                        value={spec.gantry.y_drive_kind ?? "belt"}
                        onChange={(e) => {
                          const v = e.target.value as "belt" | "linear_motor";
                          update((d) => {
                            d.gantry.y_drive_kind = v;
                          }, `Y-Axis Drive: ${v === "linear_motor" ? "WD DRIVE TL-7230 Linear Motor" : "Belt"}`);
                        }}
                      >
                        <option value="belt">Belt + Stepper</option>
                        <option value="linear_motor">2× Linear Motor (WD DRIVE TL-7230)</option>
                      </select>
                    </div>
                  </div>
                  {((spec.gantry.x_drive_kind ?? "belt") === "linear_motor" ||
                    (spec.gantry.y_drive_kind ?? "belt") === "linear_motor") && (
                    <>
                    <div className="field-row">
                      <label htmlFor="dp-linear-pair-price">Mover and stator price (USD per pair)</label>
                      <input
                        id="dp-linear-pair-price"
                        type="number"
                        min="0"
                        step="any"
                        key={spec.gantry.linear_motor?.unit_cost_usd ?? "unknown"}
                        defaultValue={spec.gantry.linear_motor?.unit_cost_usd ?? ""}
                        placeholder="Unknown"
                        onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }}
                        onBlur={(e) => {
                          const field = e.currentTarget;
                          const currentPrice = spec.gantry.linear_motor?.unit_cost_usd ?? null;
                          if (!field.validity.valid) {
                            field.value = currentPrice == null ? "" : String(currentPrice);
                            return;
                          }
                          const price = field.value === "" ? null : field.valueAsNumber;
                          if (price !== currentPrice) update((d) => {
                            d.gantry.linear_motor ??= {};
                            d.gantry.linear_motor.unit_cost_usd = price;
                          }, "Linear motor pair price");
                        }}
                      />
                    </div>
                    <div className="hint-line">
                      WD DRIVE TL-7230: 34 N peak / 10 N cont per mover · 380 g mover · 1.5 kg total
                      (400 mm) · 20 kHz FOC (±5 µm) · zero belt elasticity &amp; zero cogging · max
                      70 °C ambient.
                    </div>
                    </>
                  )}
                </div>
              )}

              {(spec.architecture === "corexy" || spec.architecture === "box_cartesian") && (
                <div className="field-row">
                  <label id="dp-xy-drive-mode-1">
                    <span>XY Drive Mode</span>
                    <span style={{ color: "var(--accent)", fontWeight: 500 }}>
                      {spec.architecture === "box_cartesian"
                        ? driveMode === "awd"
                          ? "6 Motors (4Y + 2X AWD)"
                          : "3 Motors (2Y + 1X)"
                        : driveMode === "awd"
                          ? "4 Motors (AWD)"
                          : "2 Motors (2WD)"}
                    </span>
                  </label>
                  <div role="group" aria-labelledby="dp-xy-drive-mode-1" className="engine-toggle">
                    <button
                      type="button"
                      className={`engine-toggle-btn ${driveMode === "2wd" ? "active" : ""}`}
 aria-pressed={driveMode === "2wd"}
                      onClick={() => {
                        if (driveMode === "2wd") return;
                        const preview: PrinterSpecData = JSON.parse(JSON.stringify(spec));
                        const { switchedKitId, changes } = syncDriveModeWithHardwareKit(
                          preview,
                          "2wd",
                          gantryHardwareKits
                        );
                        const kitNote = switchedKitId
                          ? ` + ${gantryHardwareKits.find((k) => k.id === switchedKitId)?.short_name ?? switchedKitId}`
                          : "";
                        const detailNote =
                          changes.length > 1 ? ` (${changes.slice(1).join(", ")})` : "";
                        update(
                          (d) => {
                            syncDriveModeWithHardwareKit(d, "2wd", gantryHardwareKits);
                          },
                          `Drive Mode: AWD → 2WD${kitNote}${detailNote}`
                        );
                      }}
                    >
                      2WD CoreXY
                      <span className="engine-toggle-sub">2 Motors</span>
                    </button>
                    <button
                      type="button"
                      className={`engine-toggle-btn ${driveMode === "awd" ? "active" : ""}`}
 aria-pressed={driveMode === "awd"}
                      onClick={() => {
                        if (driveMode === "awd") return;
                        const preview: PrinterSpecData = JSON.parse(JSON.stringify(spec));
                        const { switchedKitId, changes } = syncDriveModeWithHardwareKit(
                          preview,
                          "awd",
                          gantryHardwareKits
                        );
                        const kitNote = switchedKitId
                          ? ` + ${gantryHardwareKits.find((k) => k.id === switchedKitId)?.short_name ?? switchedKitId}`
                          : "";
                        const detailNote =
                          changes.length > 1 ? ` (${changes.slice(1).join(", ")})` : "";
                        update(
                          (d) => {
                            syncDriveModeWithHardwareKit(d, "awd", gantryHardwareKits);
                          },
                          `Drive Mode: 2WD → AWD${kitNote}${detailNote}`
                        );
                      }}
                    >
                      AWD CoreXY
                      <span className="engine-toggle-sub">4 Motors</span>
                    </button>
                  </div>
                  {showHints && (
                    <div className="hint-line">
                      AWD adds 2 front XY motors for 2× torque &amp; half belt span; switching on
                      Siboor CNC or Monolith CNC also switches to the matching 2WD/AWD CAD kit.
                    </div>
                  )}
                </div>
              )}

              {showHints && !currentXYJoints.includes("_unibody_") && (
                <div className="hint-line">Lighter X-beam = faster Y acceleration &amp; less ringing</div>
              )}

              {currentXYJoints.includes("_unibody_") ? (
                <div className="hint-line">
                  <strong>[Highly Experimental]</strong> Integrated 1-piece Monolithic Unibody X-Beam (
                  {profileLabel(spec.gantry.x_beam_profile)} · {materialLabel(spec.gantry.x_beam_material)}).
                  Unbuilt generative SLM concept — switch XY-Joints to select a separate X-beam.
                </div>
              ) : (
              <div className="field-grid-2 stack">
                <div className="field-row">
                  <label htmlFor="dp-x-beam-profile-2">X Beam Profile</label>
                  <select id="dp-x-beam-profile-2"
                    value={spec.gantry.x_beam_profile}
                    onChange={(e) => {
                      const nextVal = e.target.value;
                      const autoMat = inferAutoXBeamMaterial(nextVal, spec.gantry.x_beam_material);
                      const shouldPairMat =
                        autoMat != null && autoMat !== spec.gantry.x_beam_material;
                      const matchedUnibodyJoint: GantryXYJointType | null =
                        nextVal === "unibody_pure_simp_al"
                          ? "apex_f1_unibody_simp_al_mgn9h"
                          : nextVal === "unibody_gen_monocoque_al"
                            ? "apex_f1_unibody_gen_al_mgn9h"
                            : null;
                      update(
                        (d) => {
                          d.gantry.x_beam_profile = nextVal;
                          if (shouldPairMat && autoMat) {
                            d.gantry.x_beam_material = autoMat;
                          }
                          if (matchedUnibodyJoint) {
                            applyGantryXYJoints(
                              d,
                              matchedUnibodyJoint,
                              effectiveHardwareKitId,
                              gantryXYJoints,
                              gantryHardwareKits
                            );
                          }
                        },
                        shouldPairMat && autoMat
                          ? `X Beam Profile: ${profileLabel(spec.gantry.x_beam_profile)} → ${profileLabel(nextVal)} (${materialLabel(autoMat)})`
                          : `X Beam Profile: ${profileLabel(spec.gantry.x_beam_profile)} → ${profileLabel(nextVal)}`
                      );
                    }}
                  >
                    {(() => {
                      const xBeamProfiles = catalog.profiles.filter(
                        (p) =>
                          X_BEAM_METAL_PROFILE_IDS.has(p.id) ||
                          X_BEAM_LIGHTWEIGHT_TUBE_IDS.has(p.id)
                      );
                      const hasCurrent = xBeamProfiles.some(
                        (p) => p.id === spec.gantry.x_beam_profile
                      );
                      return (
                        <>
                          {!hasCurrent && (
                            <optgroup label="Generic Stand-Ins">
                              <option value={spec.gantry.x_beam_profile}>
                                {profileLabel(spec.gantry.x_beam_profile)} (Custom)
                              </option>
                            </optgroup>
                          )}
                          {(
                            [
                              ["complete", "Complete Models"],
                              ["wip_specific", "WIP Specific Models"],
                              ["generic_standin", "Generic Stand-Ins"],
                            ] as const
                          ).map(([statusKey, groupLabel]) => {
                            const groupItems = xBeamProfiles.filter(
                              (p) => !p.experimental && (p.model_status ?? "generic_standin") === statusKey
                            );
                            if (groupItems.length === 0) return null;
                            return (
                              <optgroup key={statusKey} label={groupLabel}>
                                {groupItems.map((p) => (
                                  <option key={p.id} value={p.id}>
                                    {p.name}
                                  </option>
                                ))}
                              </optgroup>
                            );
                          })}
                          {(() => {
                            const expItems = xBeamProfiles.filter((p) => p.experimental);
                            if (expItems.length === 0) return null;
                            return (
                              <optgroup label="Highly Experimental — Generated Unibody Concepts (Unbuilt)">
                                {expItems.map((p) => (
                                  <option key={p.id} value={p.id}>
                                    {p.name}
                                  </option>
                                ))}
                              </optgroup>
                            );
                          })()}
                        </>
                      );
                    })()}
                  </select>
                </div>
                <div className="field-row">
                  <label htmlFor="dp-x-beam-material-3">X Beam Material</label>
                  <select id="dp-x-beam-material-3"
                    value={spec.gantry.x_beam_material}
                    onChange={(e) => {
                      const nextVal = e.target.value;
                      update(
                        (d) => {
                          d.gantry.x_beam_material = nextVal;
                        },
                        `X Beam Material: ${materialLabel(spec.gantry.x_beam_material)} → ${materialLabel(nextVal)}`
                      );
                    }}
                  >
                    {(() => {
                      const beamMats = catalog.materials.filter((m) =>
                        X_BEAM_MATERIAL_IDS.has(m.id)
                      );
                      const hasCurrent = beamMats.some(
                        (m) => m.id === spec.gantry.x_beam_material
                      );
                      return (
                        <>
                          {!hasCurrent && (
                            <option value={spec.gantry.x_beam_material}>
                              {materialLabel(spec.gantry.x_beam_material)} (Custom)
                            </option>
                          )}
                          {beamMats.map((m) => (
                            <option key={m.id} value={m.id}>
                              {m.name}
                            </option>
                          ))}
                        </>
                      );
                    })()}
                  </select>
                </div>
              </div>
              )}

              {spec.architecture !== "delta" && isHollowTubeXBeam && (
                <div className="field-row stack">
                  <label htmlFor="dp-cf-rail-mounting">Tube Rail Mounting</label>
                  <select
                    id="dp-cf-rail-mounting"
                    value={currentCfRailMounting}
                    onChange={(e) => {
                      const nextVal = e.target.value as CFRailMountingType;
                      const prevLbl =
                        CF_RAIL_MOUNTING_OPTIONS.find((o) => o.id === currentCfRailMounting)
                          ?.shortLabel ?? currentCfRailMounting;
                      const nextLbl =
                        CF_RAIL_MOUNTING_OPTIONS.find((o) => o.id === nextVal)?.shortLabel ??
                        nextVal;
                      update(
                        (d) => {
                          d.gantry.cf_rail_mounting = nextVal;
                        },
                        `Tube Rail Mounting: ${prevLbl} → ${nextLbl}`
                      );
                    }}
                  >
                    {CF_RAIL_MOUNTING_OPTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {showHints && (
                <div className="hint-line">Wider/stiffer belts reduce stretch and sharpen corners</div>
              )}

              <div className="field-grid-2">
                <div className="field-row">
                  <label htmlFor="dp-belt-type-4">Belt Type</label>
                  <select id="dp-belt-type-4"
                    value={spec.gantry.belt.type}
                    onChange={(e) => {
                      const nextVal = e.target.value as PrinterSpecData["gantry"]["belt"]["type"];
                      const defaults = getBeltDefaults(nextVal);
                      const hadOv = Boolean(
                        spec.model_overrides?.belt &&
                          Object.values(spec.model_overrides.belt).some((v) => v != null)
                      );
                      update(
                        (d) => {
                          d.gantry.belt.type = nextVal;
                          d.gantry.belt.pitch_mm = defaults.pitch_mm;
                          d.gantry.belt.core = defaults.core;
                          clearModelOverrideGroup(d, "belt");
                        },
                        `Belt: ${BELT_LABELS[spec.gantry.belt.type] ?? spec.gantry.belt.type} → ${BELT_LABELS[nextVal]}${hadOv ? " (override reset)" : ""}`
                      );
                    }}
                  >
                    <optgroup label="2GT — Proven on 3D Printers (2 mm pitch)">
                      <option value="gt2_6mm">{BELT_LABELS.gt2_6mm}</option>
                      <option value="gt2_9mm">{BELT_LABELS.gt2_9mm}</option>
                      <option value="gt3_9mm">{BELT_LABELS.gt3_9mm}</option>
                      <option value="gt2_10mm">{BELT_LABELS.gt2_10mm}</option>
                      <option value="gt3_10mm">{BELT_LABELS.gt3_10mm}</option>
                      <option value="gt2_12mm">{BELT_LABELS.gt2_12mm}</option>
                    </optgroup>
                    <optgroup label="2GT — Experimental Custom Hardware">
                      <option value="gt2_15mm">{BELT_LABELS.gt2_15mm} (Exp.)</option>
                      <option value="gt2_dual_9mm">{BELT_LABELS.gt2_dual_9mm} (Exp.)</option>
                    </optgroup>
                    <optgroup label="Gates 3GT — Theoretical / Unproven (3 mm pitch)">
                      <option value="3gt_9mm">{BELT_LABELS["3gt_9mm"]} [Theoretical]</option>
                      <option value="3gt_12mm">{BELT_LABELS["3gt_12mm"]} [Theoretical]</option>
                      <option value="3gt_15mm">{BELT_LABELS["3gt_15mm"]} [Theoretical]</option>
                    </optgroup>
                    <optgroup label="Industrial Steel / TPU — Theoretical / Unproven (3–5 mm)">
                      <option value="at3_10mm">{BELT_LABELS.at3_10mm} [Theoretical]</option>
                      <option value="at3_16mm">{BELT_LABELS.at3_16mm} [Theoretical]</option>
                      <option value="at3_gen3_16mm">{BELT_LABELS.at3_gen3_16mm} [Theoretical]</option>
                      <option value="htd3m_15mm">{BELT_LABELS.htd3m_15mm} [Theoretical]</option>
                      <option value="at5_16mm">{BELT_LABELS.at5_16mm} [Theoretical]</option>
                    </optgroup>
                    <optgroup label="301 Stainless Steel Band / Capstan — Theoretical">
                      <option value="steel_band_10mm">{BELT_LABELS.steel_band_10mm} [Theoretical]</option>
                      <option value="steel_band_12mm">{BELT_LABELS.steel_band_12mm} [Theoretical]</option>
                    </optgroup>
                    <optgroup label="Wire Rope Capstan (Tungsten / 304 SS) — Theoretical">
                      <option value="capstan_tungsten_0_6mm">{BELT_LABELS.capstan_tungsten_0_6mm} [Theoretical]</option>
                      <option value="capstan_tungsten_0_9mm">{BELT_LABELS.capstan_tungsten_0_9mm} [Theoretical]</option>
                      <option value="capstan_tungsten_1_2mm">{BELT_LABELS.capstan_tungsten_1_2mm} [Theoretical]</option>
                      <option value="capstan_ss_7x19_0_8mm">{BELT_LABELS.capstan_ss_7x19_0_8mm} [Theoretical]</option>
                      <option value="capstan_ss_7x19_1_2mm">{BELT_LABELS.capstan_ss_7x19_1_2mm} [Theoretical]</option>
                    </optgroup>
                    <optgroup label="Braided Fiber Capstan (Dyneema / Vectran) — Theoretical">
                      <option value="capstan_dyneema_sk99_1_0mm">{BELT_LABELS.capstan_dyneema_sk99_1_0mm} [Theoretical]</option>
                      <option value="capstan_dyneema_dm20_1_2mm">{BELT_LABELS.capstan_dyneema_dm20_1_2mm} [Theoretical]</option>
                      <option value="capstan_vectran_1_0mm">{BELT_LABELS.capstan_vectran_1_0mm} [Theoretical]</option>
                    </optgroup>
                  </select>
                </div>
                <div className="field-row">
                  <label htmlFor="dp-belt-core-5">Belt Core</label>
                  <select id="dp-belt-core-5"
                    value={spec.gantry.belt.core}
                    onChange={(e) => {
                      const nextVal = e.target.value as PrinterSpecData["gantry"]["belt"]["core"];
                      const hadOv = Boolean(
                        spec.model_overrides?.belt &&
                          Object.values(spec.model_overrides.belt).some((v) => v != null)
                      );
                      update(
                        (d) => {
                          d.gantry.belt.core = nextVal;
                          clearModelOverrideGroup(d, "belt");
                        },
                        `Belt Core: ${spec.gantry.belt.core} → ${nextVal}${hadOv ? " (override reset)" : ""}`
                      );
                    }}
                  >
                    <option value="fiberglass">Fiberglass</option>
                    <option value="aramid">Aramid</option>
                    <option value="steel">Steel</option>
                    <option value="tungsten">Tungsten Wire Rope</option>
                    <option value="uhmwpe">UHMWPE / Dyneema</option>
                    <option value="vectran">Vectran LCP</option>
                  </select>
                </div>
              </div>

              {(() => {
                const beltMeta = catalog?.belts?.find((b) => b.id === spec.gantry.belt.type);
                return (
                  <ModelOverrideControl
                    visible={advancedMode}
                    idPrefix="ov-belt"
                    title="Belt & Core"
                    group="belt"
                    spec={spec}
                    sim={sim}
                    update={update}
                    fields={[
                      {
                        key: "stiffness_ea_n",
                        label: "Tensile EA",
                        unit: "N",
                        min: 5000,
                        max: 2000000,
                        step: 1000,
                        decimals: 0,
                        fallbackBaseline: beltMeta?.ea_default_core_n ?? 65000,
                        tooltip: "Axial tensile stiffness product E·A of the timing belt cord",
                      },
                      {
                        key: "tooth_shear_k_n_per_m_mm",
                        label: "Tooth Shear k",
                        unit: "N/(m·mm)",
                        min: 100,
                        max: 100000,
                        step: 100,
                        decimals: 0,
                        fallbackBaseline: beltMeta?.tooth_shear_k_n_per_m_mm ?? 3600,
                        tooltip: "Tooth-engagement shear stiffness per mm of belt width",
                      },
                      {
                        key: "linear_mass_g_per_m",
                        label: "Linear Mass",
                        unit: "g/m",
                        min: 1,
                        max: 300,
                        step: 0.5,
                        decimals: 1,
                        fallbackBaseline: beltMeta
                          ? Number((beltMeta.linear_mass_kg_m * 1000).toFixed(1))
                          : 11,
                        tooltip: "Belt mass per meter of length (affects pluck frequency & moving mass)",
                      },
                      {
                        key: "max_working_tension_n",
                        label: "Max Tension",
                        unit: "N",
                        min: 10,
                        max: 1000,
                        step: 5,
                        decimals: 0,
                        fallbackBaseline: beltMeta?.max_working_tension_n ?? 55,
                        tooltip: "Rated maximum dynamic working tension before cord fatigue/overtension",
                      },
                    ]}
                  />
                );
              })()}

              {(() => {
                const beltMeta = catalog?.belts?.find((b) => b.id === spec.gantry.belt.type);
                const tier = beltMeta?.validation_tier ?? sim?.kinematics?.belt_validation_tier ?? "proven";
                const summary =
                  beltMeta?.theoretical_summary ?? sim?.kinematics?.belt_theoretical_summary ?? "";
                const issues =
                  beltMeta?.practical_issues ?? sim?.kinematics?.belt_practical_issues ?? [];
                if (tier === "proven" && issues.length === 0) return null;
                const isTheoretical = tier === "theoretical";
                const minT = beltMeta?.min_pulley_teeth ?? sim?.kinematics?.belt_min_pulley_teeth;
                const minIdler = beltMeta?.min_back_idler_mm ?? sim?.kinematics?.belt_min_back_idler_mm;
                const bodyMat = (beltMeta?.body_material ?? sim?.kinematics?.belt_body_material ?? "epdm").toUpperCase();
                return (
                  <div className={`belt-theory-callout ${isTheoretical ? "theoretical" : "experimental"}`}>
                    <div className="belt-theory-header">
                      <span className={`belt-tier-badge ${isTheoretical ? "theoretical" : "experimental"}`}>
                        {isTheoretical
                          ? "THEORETICAL — UNPROVEN ON 3D PRINTERS"
                          : "EXPERIMENTAL — CUSTOM HARDWARE"}
                      </span>
                      {minT != null && minIdler != null && (
                        <span className="belt-theory-limits">
                          ≥{minT}T · ≥{Math.round(minIdler)}mm idler · {bodyMat}
                        </span>
                      )}
                    </div>
                    {summary && <div className="belt-theory-summary">{summary}</div>}
                    {issues.length > 0 && (
                      <ul className="belt-theory-issues">
                        {issues.map((issue, idx) => (
                          <li key={idx}>{issue}</li>
                        ))}
                      </ul>
                    )}
                  </div>
                );
              })()}

              <div className="slider-row">
                <label htmlFor="dp-belt-tension-n-6">
                  <span>Belt Tension (N)</span>
                  <span className="tension-readout">
                    <strong>{spec.gantry.belt.pretension_n} N</strong>
                    {beltPluckHz != null && (
                      <span className="tension-hz-pill">~{Math.round(beltPluckHz)} Hz @ 150 mm</span>
                    )}
                  </span>
                </label>
                <GantryNumberControl
                  id="dp-belt-tension-n-6"
                  field="beltTension"
                  numberLabel="Belt Tension (N) value"
                  value={spec.gantry.belt.pretension_n}
                  onCommit={(value) => update((d) => {
                    d.gantry.belt.pretension_n = value;
                  }, `Belt Tension: ${spec.gantry.belt.pretension_n} N → ${value} N`)}
                />
                {(beltOvertension || shaftBendingRisk || showHints) && (
                  <div className={`hint-line ${beltOvertension ? "danger" : shaftBendingRisk ? "warn" : ""}`}>
                    {beltOvertension
                      ? beltPeakTensionN != null && beltMaxWorkingN != null
                        ? `Peak dynamic tension ${beltPeakTensionN.toFixed(1)} N exceeds the installed belt's ${Math.round(beltMaxWorkingN)} N working rating.`
                        : `Peak dynamic belt tension exceeds ${
                            beltMaxWorkingN != null ? `${Math.round(beltMaxWorkingN)} N ` : ""
                          }working tension rating.`
                      : shaftBendingRisk
                        ? "The modeled belt load risks bending a motor or idler shaft. See drive diagnostics."
                        : "Check belt working tension and shaft deflection when increasing pretension."}
                  </div>
                )}
              </div>

              {(() => {
                const cap = spec.gantry.capstan ?? {};
                const isCapMedia = isCapstanBeltType(spec.gantry.belt.type);
                const redOn = Boolean(cap.reducer_enabled);
                const dIn = cap.input_pinion_diameter_mm ?? 16;
                const dOut = cap.output_drum_diameter_mm ?? 56;
                const estRatio = (dOut + 0.61) / Math.max(dIn + 0.61, 1);
                return (
                  <details
                    className="sub-accordion"
                    key={isCapMedia || redOn ? "dg-capstan-open" : "dg-capstan-closed"}
                    open={isCapMedia || redOn || undefined}
                  >
                    <summary>
                      <span>Capstan Drum &amp; 2-Stage Reducer</span>
                      <span className="sub-accordion-tag">
                        {redOn
                          ? `${estRatio.toFixed(2)}:1 reducer`
                          : isCapMedia
                            ? `Ø${cap.drum_diameter_mm ?? Math.round((spec.gantry.belt.pulley_teeth * spec.gantry.belt.pitch_mm) / Math.PI)} mm drum`
                            : "Direct belt"}
                      </span>
                    </summary>
                    <div className="sub-accordion-body">
                      {isCapMedia && (
                        <>
                          <div className="field-grid-2">
                            <div className="field-row">
                              <label htmlFor="dp-cap-drum-d">Capstan Drum Ø (mm)</label>
                              <input
                                id="dp-cap-drum-d"
                                type="number"
                                min={6}
                                max={100}
                                step={0.5}
                                placeholder="Auto"
                                value={cap.drum_diameter_mm ?? ""}
                                onChange={(e) => {
                                  const raw = e.target.value.trim();
                                  const v = raw === "" ? null : Number(raw);
                                  if (v !== null && (!Number.isFinite(v) || v < 6 || v > 100)) return;
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.drum_diameter_mm = v;
                                  }, `Capstan Drum Ø: ${v ?? "Auto"} mm`);
                                }}
                              />
                            </div>
                            <div className="field-row">
                              <label htmlFor="dp-cap-wraps">Drum Wrap Turns</label>
                              <input
                                id="dp-cap-wraps"
                                type="number"
                                min={0.5}
                                max={12}
                                step={0.5}
                                value={cap.wrap_turns ?? 3.5}
                                onChange={(e) => {
                                  const v = Number(e.target.value);
                                  if (!Number.isFinite(v) || v < 0.5 || v > 12) return;
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.wrap_turns = v;
                                  }, `Capstan Wraps: ${v} turns`);
                                }}
                              />
                            </div>
                          </div>
                          <div className="field-grid-2">
                            <div className="field-row">
                              <label htmlFor="dp-cap-term">Termination</label>
                              <select
                                id="dp-cap-term"
                                value={cap.termination ?? "clamped_pinned"}
                                onChange={(e) => {
                                  const v = e.target.value as CapstanTerminationType;
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.termination = v;
                                  }, `Capstan Termination: ${v}`);
                                }}
                              >
                                <option value="clamped_pinned">Clamped / Pinned</option>
                                <option value="friction_wrap">Friction Wrap (Euler)</option>
                              </select>
                            </div>
                            <div className="field-row">
                              <label htmlFor="dp-cap-groove">Groove Profile</label>
                              <select
                                id="dp-cap-groove"
                                value={cap.groove_style ?? "helical_grooved"}
                                onChange={(e) => {
                                  const v = e.target.value as CapstanGrooveStyleType;
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.groove_style = v;
                                  }, `Capstan Groove: ${v}`);
                                }}
                              >
                                <option value="helical_grooved">Helical Grooved (≤2° fleet)</option>
                                <option value="smooth_crowned">Smooth / Crowned (≤1.5°)</option>
                                <option value="v_groove">V-Groove Wedge (2× μ)</option>
                              </select>
                            </div>
                          </div>
                          <div className="field-grid-2">
                            <div className="field-row">
                              <label htmlFor="dp-cap-mat">Drum Material</label>
                              <select
                                id="dp-cap-mat"
                                value={cap.drum_material ?? "aluminum_7075"}
                                onChange={(e) => {
                                  const v = e.target.value as CapstanDrumMaterialType;
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.drum_material = v;
                                  }, `Capstan Drum Material: ${v}`);
                                }}
                              >
                                <option value="aluminum_7075">7075-T6 Aluminum</option>
                                <option value="aluminum_6061">6061-T6 Aluminum</option>
                                <option value="steel_4140">4140 Hardened Steel</option>
                                <option value="pet_cf_printed">PET-CF Printed</option>
                              </select>
                            </div>
                            <div className="field-row">
                              <label htmlFor="dp-cap-lead">Fairlead Distance (mm)</label>
                              <input
                                id="dp-cap-lead"
                                type="number"
                                min={25}
                                max={1500}
                                step={5}
                                placeholder="Auto"
                                value={cap.lead_distance_mm ?? ""}
                                onChange={(e) => {
                                  const raw = e.target.value.trim();
                                  const v = raw === "" ? null : Number(raw);
                                  if (v !== null && (!Number.isFinite(v) || v < 25 || v > 1500)) return;
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.lead_distance_mm = v;
                                  }, `Capstan Lead Distance: ${v ?? "Auto"} mm`);
                                }}
                              />
                            </div>
                          </div>
                          <div className="field-row">
                            <div role="group" aria-label="Translating Drum" className="engine-toggle">
                              <button
                                type="button"
                                className={`engine-toggle-btn ${!cap.translating_drum ? "active" : ""}`}
                                aria-pressed={!cap.translating_drum}
                                onClick={() =>
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.translating_drum = false;
                                  }, "Capstan Drum: Fixed Helical")
                                }
                              >
                                Fixed Helical Drum
                              </button>
                              <button
                                type="button"
                                className={`engine-toggle-btn ${cap.translating_drum ? "active" : ""}`}
                                aria-pressed={Boolean(cap.translating_drum)}
                                onClick={() =>
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.translating_drum = true;
                                  }, "Capstan Drum: Translating (0° Fleet)")
                                }
                              >
                                Translating Drum (0° Fleet)
                              </button>
                            </div>
                          </div>
                        </>
                      )}

                      <div className="field-row">
                        <div role="group" aria-label="Two-Stage Capstan Reducer" className="engine-toggle">
                          <button
                            type="button"
                            className={`engine-toggle-btn ${!redOn ? "active" : ""}`}
                            aria-pressed={!redOn}
                            onClick={() => {
                              if (!redOn) return;
                              update((d) => {
                                d.gantry.capstan ??= {};
                                d.gantry.capstan.reducer_enabled = false;
                              }, "2-Stage Capstan Reducer: Off");
                            }}
                          >
                            Direct Shaft (1:1)
                          </button>
                          <button
                            type="button"
                            className={`engine-toggle-btn ${redOn ? "active" : ""}`}
                            aria-pressed={redOn}
                            onClick={() => {
                              if (redOn) return;
                              update((d) => {
                                d.gantry.capstan ??= {};
                                d.gantry.capstan.reducer_enabled = true;
                              }, "2-Stage Capstan Reducer: Enabled");
                            }}
                          >
                            2-Stage Capstan Reducer
                          </button>
                        </div>
                      </div>

                      {redOn && (
                        <>
                          <div className="field-grid-2">
                            <div className="field-row">
                              <label htmlFor="dp-cap-pinion">Stage-1 Pinion Ø (mm)</label>
                              <input
                                id="dp-cap-pinion"
                                type="number"
                                min={5}
                                max={40}
                                step={0.5}
                                value={dIn}
                                onChange={(e) => {
                                  const v = Number(e.target.value);
                                  if (!Number.isFinite(v) || v < 5 || v > 40) return;
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.input_pinion_diameter_mm = v;
                                  }, `Reducer Pinion Ø: ${v} mm`);
                                }}
                              />
                            </div>
                            <div className="field-row">
                              <label htmlFor="dp-cap-outdrum">Stage-1 Drum Ø (mm)</label>
                              <input
                                id="dp-cap-outdrum"
                                type="number"
                                min={12}
                                max={160}
                                step={1}
                                value={dOut}
                                onChange={(e) => {
                                  const v = Number(e.target.value);
                                  if (!Number.isFinite(v) || v < 12 || v > 160) return;
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.output_drum_diameter_mm = v;
                                  }, `Reducer Output Drum Ø: ${v} mm`);
                                }}
                              />
                            </div>
                          </div>
                          <div className="field-grid-2">
                            <div className="field-row">
                              <label htmlFor="dp-cap-s1cable">Stage-1 Cable</label>
                              <select
                                id="dp-cap-s1cable"
                                value={cap.stage1_cable_type ?? "capstan_tungsten_0_6mm"}
                                onChange={(e) => {
                                  const v = e.target.value as BeltType;
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.stage1_cable_type = v;
                                  }, `Reducer Stage-1 Cable: ${BELT_LABELS[v] ?? v}`);
                                }}
                              >
                                <option value="capstan_tungsten_0_6mm">{BELT_LABELS.capstan_tungsten_0_6mm}</option>
                                <option value="capstan_tungsten_0_9mm">{BELT_LABELS.capstan_tungsten_0_9mm}</option>
                                <option value="capstan_tungsten_1_2mm">{BELT_LABELS.capstan_tungsten_1_2mm}</option>
                                <option value="capstan_ss_7x19_0_8mm">{BELT_LABELS.capstan_ss_7x19_0_8mm}</option>
                                <option value="capstan_dyneema_dm20_1_2mm">{BELT_LABELS.capstan_dyneema_dm20_1_2mm}</option>
                                <option value="capstan_vectran_1_0mm">{BELT_LABELS.capstan_vectran_1_0mm}</option>
                                <option value="steel_band_10mm">{BELT_LABELS.steel_band_10mm}</option>
                              </select>
                            </div>
                            <div className="field-row">
                              <label htmlFor="dp-cap-s1t">Stage-1 Preload (N)</label>
                              <input
                                id="dp-cap-s1t"
                                type="number"
                                min={10}
                                max={400}
                                step={5}
                                value={cap.stage1_pretension_n ?? 110}
                                onChange={(e) => {
                                  const v = Number(e.target.value);
                                  if (!Number.isFinite(v) || v < 10 || v > 400) return;
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.stage1_pretension_n = v;
                                  }, `Reducer Stage-1 Preload: ${v} N`);
                                }}
                              />
                            </div>
                          </div>
                          <div className="field-grid-2">
                            <div className="field-row">
                              <label htmlFor="dp-cap-s1cd">Center Distance (mm)</label>
                              <input
                                id="dp-cap-s1cd"
                                type="number"
                                min={15}
                                max={200}
                                step={1}
                                value={cap.stage1_center_distance_mm ?? 48}
                                onChange={(e) => {
                                  const v = Number(e.target.value);
                                  if (!Number.isFinite(v) || v < 15 || v > 200) return;
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.stage1_center_distance_mm = v;
                                  }, `Reducer Center Distance: ${v} mm`);
                                }}
                              />
                            </div>
                            <div className="field-row">
                              <label htmlFor="dp-cap-s1dual">Stage-1 Span Topology</label>
                              <select
                                id="dp-cap-s1dual"
                                value={(cap.stage1_dual_cable ?? true) ? "dual" : "single"}
                                onChange={(e) => {
                                  const dual = e.target.value === "dual";
                                  update((d) => {
                                    d.gantry.capstan ??= {};
                                    d.gantry.capstan.stage1_dual_cable = dual;
                                  }, `Reducer Stage-1: ${dual ? "Dual Figure-8" : "Single Loop"}`);
                                }}
                              >
                                <option value="dual">Dual Figure-8 (2× K)</option>
                                <option value="single">Single Cable Loop</option>
                              </select>
                            </div>
                          </div>
                        </>
                      )}
                    </div>
                  </details>
                );
              })()}

              <details
                className="sub-accordion"
                key={advancedMode ? "dg-belt-cal-eng" : "dg-belt-cal-std"}
                open={advancedMode || undefined}
              >
                <summary>
                  <span>Belt Tension Mismatch &amp; Thermal Drift</span>
                  <span className="sub-accordion-tag">
                    {spec.gantry.belt.tension_mismatch_pct ?? 0}% mismatch ·{" "}
                    {spec.gantry.belt.pretension_set_temp_c != null
                      ? `${spec.gantry.belt.pretension_set_temp_c}°C`
                      : "chamber"}
                  </span>
                </summary>
                <div className="sub-accordion-body">
              <div className="field-grid-2">
                {spec.architecture === "corexy" && (
                  <div className="field-row">
                    <label htmlFor="dp-belt-mismatch-71">A/B Tension Mismatch (%)</label>
                    <input
                      id="dp-belt-mismatch-71"
                      type="number"
                      min={0}
                      max={80}
                      step={5}
                      value={spec.gantry.belt.tension_mismatch_pct ?? 0}
                      title="Tension difference between the two CoreXY belts as a percentage of their mean; couples X and Y resonances into a double peak"
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        if (!Number.isFinite(v) || v < 0 || v > 80) return;
                        const prev = spec.gantry.belt.tension_mismatch_pct ?? 0;
                        if (v === prev) return;
                        update((d) => {
                          d.gantry.belt.tension_mismatch_pct = v;
                        }, `Belt A/B Tension Mismatch: ${prev}% → ${v}%`);
                      }}
                    />
                  </div>
                )}
                <div className="field-row">
                  <label htmlFor="dp-belt-set-temp-72">Tension Set At (°C)</label>
                  <input
                    id="dp-belt-set-temp-72"
                    type="number"
                    min={0}
                    max={120}
                    step={1}
                    placeholder="Chamber temp"
                    value={spec.gantry.belt.pretension_set_temp_c ?? ""}
                    title="Frame temperature when the belts were tensioned. Leave empty if the tension above was measured at chamber temperature"
                    onChange={(e) => {
                      const raw = e.target.value.trim();
                      const prev = spec.gantry.belt.pretension_set_temp_c ?? null;
                      if (raw === "") {
                        if (prev === null) return;
                        update((d) => {
                          d.gantry.belt.pretension_set_temp_c = null;
                        }, `Belt Tension Set Temperature: ${prev} °C → chamber temperature`);
                        return;
                      }
                      const v = Number(raw);
                      if (!Number.isFinite(v) || v < 0 || v > 120 || v === prev) return;
                      update((d) => {
                        d.gantry.belt.pretension_set_temp_c = v;
                      }, `Belt Tension Set Temperature: ${prev ?? "chamber"} → ${v} °C`);
                    }}
                  />
                </div>
              </div>
                </div>
              </details>
              {beltDyn && (beltDyn.thermal_tension_delta_n !== 0 || beltDyn.coupling_kappa !== 0) && (
                <div className="hint-line">
                  {beltDyn.thermal_tension_delta_n !== 0 &&
                    `Operating tension ${beltDyn.operating_pretension_n.toFixed(1)} N at chamber temperature (${
                      beltDyn.thermal_tension_delta_n > 0 ? "+" : ""
                    }${beltDyn.thermal_tension_delta_n.toFixed(1)} N, ~${Math.round(
                      beltDyn.pluck_hz_150mm_operating
                    )} Hz @ 150 mm). `}
                  {beltDyn.coupling_kappa !== 0 &&
                    beltDyn.cross_peak_in_x != null &&
                    beltDyn.cross_peak_in_y != null &&
                    `Belt A ${beltDyn.tension_a_n?.toFixed(1)} N / B ${beltDyn.tension_b_n?.toFixed(
                      1
                    )} N: cross-axis peak ${Math.round(100 * beltDyn.cross_peak_in_x)}% on X, ${Math.round(
                      100 * beltDyn.cross_peak_in_y
                    )}% on Y.`}
                </div>
              )}

              {(spec.architecture === "box_cartesian" ||
                spec.architecture === "cartesian_bedslinger") && (
                <div className="sub-block">
                  <div className="sub-block-title">
                    <span>Y-Axis Belt (Independent)</span>
                    <span className="sub-block-tag">
                      {spec.gantry.y_belt
                        ? `${BELT_LABELS[spec.gantry.y_belt.type] ?? spec.gantry.y_belt.type} · ${spec.gantry.y_belt.pretension_n} N`
                        : "Matches X Belt"}
                    </span>
                  </div>
                  <div className="field-row">
                    <div role="group" aria-label="Y-Axis Belt Mode" className="engine-toggle">
                      <button
                        type="button"
                        className={`engine-toggle-btn ${!spec.gantry.y_belt ? "active" : ""}`}
                        aria-pressed={!spec.gantry.y_belt}
                        onClick={() => {
                          if (!spec.gantry.y_belt) return;
                          update((d) => {
                            d.gantry.y_belt = null;
                          }, "Y-Axis Belt: Match X Belt");
                        }}
                      >
                        Match X Belt
                      </button>
                      <button
                        type="button"
                        className={`engine-toggle-btn ${spec.gantry.y_belt ? "active" : ""}`}
                        aria-pressed={Boolean(spec.gantry.y_belt)}
                        onClick={() => {
                          if (spec.gantry.y_belt) return;
                          update((d) => {
                            d.gantry.y_belt = JSON.parse(JSON.stringify(d.gantry.belt));
                          }, "Y-Axis Belt: Independent");
                        }}
                      >
                        Separate Y Belt
                      </button>
                    </div>
                  </div>
                  {spec.gantry.y_belt && (
                    <>
                      <div className="field-grid-2">
                        <div className="field-row">
                          <label htmlFor="dp-y-belt-type">Y Belt Type</label>
                          <select
                            id="dp-y-belt-type"
                            value={spec.gantry.y_belt.type}
                            onChange={(e) => {
                              const nextVal = e.target.value as PrinterSpecData["gantry"]["belt"]["type"];
                              const defaults = getBeltDefaults(nextVal);
                              update((d) => {
                                if (!d.gantry.y_belt) return;
                                d.gantry.y_belt.type = nextVal;
                                d.gantry.y_belt.pitch_mm = defaults.pitch_mm;
                                d.gantry.y_belt.core = defaults.core;
                              }, `Y Belt: ${BELT_LABELS[nextVal] ?? nextVal}`);
                            }}
                          >
                            <optgroup label="2GT (2 mm pitch)">
                              <option value="gt2_6mm">{BELT_LABELS.gt2_6mm}</option>
                              <option value="gt2_9mm">{BELT_LABELS.gt2_9mm}</option>
                              <option value="gt3_9mm">{BELT_LABELS.gt3_9mm}</option>
                              <option value="gt2_10mm">{BELT_LABELS.gt2_10mm}</option>
                              <option value="gt3_10mm">{BELT_LABELS.gt3_10mm}</option>
                              <option value="gt2_12mm">{BELT_LABELS.gt2_12mm}</option>
                            </optgroup>
                            <optgroup label="Heavy-Duty &amp; Industrial (2GT / 3GT / AT3 / AT5)">
                              <option value="gt2_15mm">{BELT_LABELS.gt2_15mm}</option>
                              <option value="3gt_9mm">{BELT_LABELS["3gt_9mm"]}</option>
                              <option value="3gt_12mm">{BELT_LABELS["3gt_12mm"]}</option>
                              <option value="3gt_15mm">{BELT_LABELS["3gt_15mm"]}</option>
                              <option value="at3_10mm">{BELT_LABELS.at3_10mm}</option>
                              <option value="at3_16mm">{BELT_LABELS.at3_16mm}</option>
                              <option value="htd3m_15mm">{BELT_LABELS.htd3m_15mm}</option>
                              <option value="at5_16mm">{BELT_LABELS.at5_16mm}</option>
                              <option value="steel_band_10mm">{BELT_LABELS.steel_band_10mm}</option>
                              <option value="steel_band_12mm">{BELT_LABELS.steel_band_12mm}</option>
                            </optgroup>
                            <optgroup label="Capstan Wire Rope &amp; Braided Fiber">
                              <option value="capstan_tungsten_0_6mm">{BELT_LABELS.capstan_tungsten_0_6mm}</option>
                              <option value="capstan_tungsten_0_9mm">{BELT_LABELS.capstan_tungsten_0_9mm}</option>
                              <option value="capstan_tungsten_1_2mm">{BELT_LABELS.capstan_tungsten_1_2mm}</option>
                              <option value="capstan_ss_7x19_0_8mm">{BELT_LABELS.capstan_ss_7x19_0_8mm}</option>
                              <option value="capstan_ss_7x19_1_2mm">{BELT_LABELS.capstan_ss_7x19_1_2mm}</option>
                              <option value="capstan_dyneema_sk99_1_0mm">{BELT_LABELS.capstan_dyneema_sk99_1_0mm}</option>
                              <option value="capstan_dyneema_dm20_1_2mm">{BELT_LABELS.capstan_dyneema_dm20_1_2mm}</option>
                              <option value="capstan_vectran_1_0mm">{BELT_LABELS.capstan_vectran_1_0mm}</option>
                            </optgroup>
                          </select>
                        </div>
                        <div className="field-row">
                          <label htmlFor="dp-y-belt-core">Y Belt Core</label>
                          <select
                            id="dp-y-belt-core"
                            value={spec.gantry.y_belt.core}
                            onChange={(e) => {
                              const nextVal = e.target.value as PrinterSpecData["gantry"]["belt"]["core"];
                              update((d) => {
                                if (!d.gantry.y_belt) return;
                                d.gantry.y_belt.core = nextVal;
                              }, `Y Belt Core: ${nextVal}`);
                            }}
                          >
                            <option value="fiberglass">Fiberglass (EPDM)</option>
                            <option value="steel">Steel Core</option>
                            <option value="aramid">Aramid / Kevlar</option>
                            <option value="tungsten">Tungsten Wire Rope</option>
                            <option value="uhmwpe">UHMWPE / Dyneema</option>
                            <option value="vectran">Vectran LCP</option>
                          </select>
                        </div>
                      </div>
                      <div className="field-grid-2">
                        <div className="field-row">
                          <label htmlFor="dp-y-belt-teeth">Y Pulley Teeth</label>
                          <input
                            id="dp-y-belt-teeth"
                            type="number"
                            min={12}
                            max={80}
                            step={2}
                            value={spec.gantry.y_belt.pulley_teeth}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (!Number.isFinite(v) || v < 12 || v > 80) return;
                              update((d) => {
                                if (!d.gantry.y_belt) return;
                                d.gantry.y_belt.pulley_teeth = Math.round(v);
                              }, `Y Pulley Teeth: ${Math.round(v)}T`);
                            }}
                          />
                        </div>
                        <div className="field-row">
                          <label htmlFor="dp-y-belt-tension">Y Tension (N)</label>
                          <input
                            id="dp-y-belt-tension"
                            type="number"
                            min={10}
                            max={250}
                            step={5}
                            value={spec.gantry.y_belt.pretension_n}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (!Number.isFinite(v) || v < 5 || v > 300) return;
                              update((d) => {
                                if (!d.gantry.y_belt) return;
                                d.gantry.y_belt.pretension_n = v;
                              }, `Y Belt Tension: ${v} N`);
                            }}
                          />
                        </div>
                      </div>
                    </>
                  )}
                </div>
              )}

              <div className="sub-block">
                <div className="sub-block-title">
                  <span>
                    {spec.architecture === "box_cartesian" && spec.kinematics.y_stepper
                      ? "X-Axis Stepper Motor (Gantry-Mounted)"
                      : "XY Stepper Motor & Driver Power"}
                  </span>
                  <span
                    className={`sub-block-tag ${
                      motorOvercurrent ? "danger" : currentPctOfRated > 88 ? "warn" : ""
                    }`}
                  >
                    {runCurrentA}A @ {xyStepper.supply_voltage_v}V
                  </span>
                </div>

                {showHints && (
                  <div className="hint-line">
                    Higher Amps strengthen magnetic holding stiffness (raises input-shaper Hz); higher
                    Voltage &amp; lower mH keep torque &amp; stiffness strong at high speed.
                  </div>
                )}

                <div className="field-row">
                  <label htmlFor="dp-motor-model-7">Motor Model</label>
                  <select id="dp-motor-model-7"
                    value={selectedStepperValue}
                    onChange={(e) => {
                      const nextId = e.target.value;
                      const chosen = stepperCatalog.find((s) => s.preset_id === nextId);
                      if (!chosen) return;
                      const prevName = shortMotorName(xyStepper.name);
                      const nextName = shortMotorName(chosen.name);
                      update(
                        (d) => {
                          d.kinematics.xy_stepper.preset_id = chosen.preset_id;
                          d.kinematics.xy_stepper.name = chosen.name;
                          d.kinematics.xy_stepper.holding_torque_nm = chosen.holding_torque_nm;
                          d.kinematics.xy_stepper.rated_current_a = chosen.rated_current_a;
                          d.kinematics.xy_stepper.torque_saturation_current_a = chosen.torque_saturation_current_a;
                          d.kinematics.xy_stepper.run_current_a = chosen.run_current_a;
                          d.kinematics.xy_stepper.phase_resistance_ohm = chosen.phase_resistance_ohm;
                          d.kinematics.xy_stepper.inductance_mh = chosen.inductance_mh;
                          d.kinematics.xy_stepper.rotor_inertia_kg_m2 = chosen.rotor_inertia_kg_m2;
                          d.kinematics.xy_stepper.motor_mass_g = chosen.motor_mass_g;
                          d.kinematics.xy_stepper.steps_per_rev = chosen.steps_per_rev;
                          d.kinematics.xy_stepper.pole_pairs_override = chosen.pole_pairs_override ?? null;
                          d.kinematics.xy_stepper.motor_phases = chosen.motor_phases ?? 2;
                          d.kinematics.xy_stepper.default_supply_voltage_v =
                            chosen.default_supply_voltage_v ?? null;
                          if (chosen.default_supply_voltage_v != null) {
                            d.kinematics.xy_stepper.supply_voltage_v = chosen.default_supply_voltage_v;
                          }
                          d.kinematics.xy_stepper.nema_size = chosen.nema_size ?? 17;
                          d.kinematics.xy_stepper.body_length_mm = chosen.body_length_mm ?? 48;
                          d.kinematics.xy_stepper.insulation_class = chosen.insulation_class ?? "B";
                          d.kinematics.xy_stepper.has_encoder = Boolean(chosen.has_encoder);
                        },
                        `XY Motor: ${prevName} → ${nextName}`
                      );
                    }}
                  >
                    {selectedStepperValue === "__custom__" && (
                      <option value="__custom__">
                        {xyStepper.name} — {Math.round(xyStepper.motor_mass_g)} g (Custom)
                      </option>
                    )}
                    {stepperCatalog.map((m) => (
                      <option key={m.preset_id} value={m.preset_id}>
                        {m.name} — {Math.round(m.motor_mass_g)} g
                      </option>
                    ))}
                  </select>
                  <div className="motor-spec-strip">
                    <span>{Math.round(xyStepper.motor_mass_g)} g</span>
                    <span>•</span>
                    <span>{xyStepper.holding_torque_nm.toFixed(2)} N·m</span>
                    <span>•</span>
                    <span>{xyStepper.inductance_mh.toFixed(2).replace(/0$/, "")} mH</span>
                    <span>•</span>
                    <span>{phaseResistanceOhm.toFixed(2).replace(/0$/, "")} Ω</span>
                    <span>•</span>
                    <span>{ratedCurrentA.toFixed(1)}A</span>
                    <span>•</span>
                    <span>{Math.round((xyStepper.rotor_inertia_kg_m2 ?? 8.2e-6) * 1e7)} g·cm²</span>
                    <span>•</span>
                    <span>
                      {xyStepper.pole_pairs_override != null
                        ? `${xyStepper.pole_pairs_override}pp ${xyStepper.motor_phases ?? 3}-ph`
                        : xyStepper.steps_per_rev === 400
                          ? "0.9°"
                          : "1.8°"}
                    </span>
                    <span>•</span>
                    <span>Class {xyStepper.insulation_class ?? "B"}</span>
                    {xyStepper.has_encoder && (
                      <>
                        <span>•</span>
                        <span>1000 PPR</span>
                      </>
                    )}
                  </div>
                </div>

                <details className="sub-accordion">
                  <summary>Measured motor torque curve</summary>
                  {(["xy_stepper", "y_stepper"] as const).map((axis) => {
                    const motor = spec.kinematics[axis];
                    if (!motor || (axis === "y_stepper" && !isDecoupledDrive)) return null;
                    const label = axis === "y_stepper" ? "Y" : isDecoupledDrive ? "X" : "XY";
                    const scale = motor.torque_saturation_current_a ?? null;
                    return (
                      <div key={axis} className="field-row">
                        <label htmlFor={`dp-saturation-${axis}`} title="Current scale fitted to holding torque at multiple currents for this motor.">
                          {label} saturation scale (A RMS)
                        </label>
                        <input type="number" id={`dp-saturation-${axis}`} min={0} step="any" placeholder="Catalog current law"
                          key={`${motor.preset_id}-${scale}`} defaultValue={scale ?? ""}
                          onBlur={(e) => {
                            const value = e.target.value === "" ? null : e.target.valueAsNumber;
                            if (value !== null && (!Number.isFinite(value) || value <= 0)) {
                              e.target.value = String(scale ?? "");
                              return;
                            }
                            if (value === scale) return;
                            update((d) => {
                              const target = d.kinematics[axis];
                              if (target) target.torque_saturation_current_a = value;
                            }, `Set ${label} motor saturation scale to ${value ?? "catalog"}`);
                          }}
                        />
                      </div>
                    );
                  })}
                </details>
                <div className="slider-row">
                  <label htmlFor="dp-run-current-amps-max-a-8">
                    <span>
                      Run Current (Amps){" "}
                      <span style={{ color: "var(--muted)", fontWeight: 500 }}>
                        max {ratedCurrentA.toFixed(1)}A
                      </span>
                    </span>
                    <span className="tension-readout">
                      <span
                        className={`tension-hz-pill ${
                          motorOvercurrent ? "danger" : currentPctOfRated > 88 ? "warn" : ""
                        }`}
                      >
                        {currentPctOfRated}% rated • ~{estMotorHeatW.toFixed(1)} W/ea
                      </span>
                    </span>
                  </label>
                  <GantryNumberControl
                    id="dp-run-current-amps-max-a-8"
                    field="driveCurrent"
                    numberLabel="Run Current (Amps) value"
                    value={runCurrentA}
                    onCommit={(value) => update((d) => {
                      d.kinematics.xy_stepper.run_current_a = value;
                    }, `Motor Current: ${runCurrentA} A → ${value} A`)}
                  />
                  {motorOvercurrent && (
                    <div className="hint-line danger">
                      Exceeds {ratedCurrentA.toFixed(1)}A motor rating — overheating &amp; torque saturation risk!
                    </div>
                  )}
                </div>

                <div className="field-row">
                  <label id="dp-bus-voltage-v-9">
                    <span>Bus Voltage (V)</span>
                    <span style={{ color: "var(--text)", fontWeight: 500 }}>
                      {xyStepper.supply_voltage_v}V DC
                    </span>
                  </label>
                  <div role="group" aria-labelledby="dp-bus-voltage-v-9" className="voltage-selector-row">
                    <div className="voltage-preset-group">
                      {BUS_VOLTAGE_PRESETS.map((v) => (
                        <button
                          key={v}
                          type="button"
                          className={`voltage-pill-btn ${
                            Math.abs(xyStepper.supply_voltage_v - v) < 0.5 ? "active" : ""
                          }`}
                          onClick={() => {
                            if (Math.abs(xyStepper.supply_voltage_v - v) < 0.5) return;
                            update(
                              (d) => {
                                d.kinematics.xy_stepper.supply_voltage_v = v;
                              },
                              `Stepper Voltage: ${xyStepper.supply_voltage_v}V → ${v}V`
                            );
                          }}
                        >
                          {v}V
                        </button>
                      ))}
                    </div>
                    <input aria-label="Bus Voltage (V) value"
                      type="number"
                      className="tension-num-input"
                      min={12}
                      max={400}
                      step={1}
                      value={xyStepper.supply_voltage_v}
                      onChange={(e) =>
                        updatePositiveNum(
                          e.target.value,
                          (d, v) => {
                            d.kinematics.xy_stepper.supply_voltage_v = v;
                          },
                          (v) => `Stepper Voltage: ${xyStepper.supply_voltage_v}V → ${v}V`
                        )
                      }
                      title="Custom stepper bus voltage (V)"
                    />
                  </div>
                </div>
              </div>

              {(spec.architecture === "box_cartesian" ||
                spec.architecture === "cartesian_bedslinger") && (
                <div className="sub-block">
                  <div className="sub-block-title">
                    <span>Y-Axis Stepper Motor (Frame-Mounted)</span>
                    <span className="sub-block-tag">
                      {spec.kinematics.y_stepper
                        ? `${(spec.kinematics.y_stepper.run_current_a ?? 1.2).toFixed(1)}A @ ${spec.kinematics.y_stepper.supply_voltage_v}V`
                        : "Matches X Motor"}
                    </span>
                  </div>
                  <div className="field-row">
                    <div role="group" aria-label="Y-Axis Motor Mode" className="engine-toggle">
                      <button
                        type="button"
                        className={`engine-toggle-btn ${!spec.kinematics.y_stepper ? "active" : ""}`}
                        aria-pressed={!spec.kinematics.y_stepper}
                        onClick={() => {
                          if (!spec.kinematics.y_stepper) return;
                          update((d) => {
                            d.kinematics.y_stepper = null;
                          }, "Y-Axis Motor: Match X Motor");
                        }}
                      >
                        Match X Motor
                      </button>
                      <button
                        type="button"
                        className={`engine-toggle-btn ${spec.kinematics.y_stepper ? "active" : ""}`}
                        aria-pressed={Boolean(spec.kinematics.y_stepper)}
                        onClick={() => {
                          if (spec.kinematics.y_stepper) return;
                          update((d) => {
                            d.kinematics.y_stepper = JSON.parse(
                              JSON.stringify(d.kinematics.xy_stepper)
                            );
                          }, "Y-Axis Motor: Independent");
                        }}
                      >
                        Separate Y Motor
                      </button>
                    </div>
                  </div>
                  {spec.kinematics.y_stepper && (
                    <>
                      <div className="field-row">
                        <label htmlFor="dp-y-stepper-preset">Y Motor Preset</label>
                        <select
                          id="dp-y-stepper-preset"
                          value={
                            stepperCatalog.some(
                              (s) => s.preset_id === spec.kinematics.y_stepper?.preset_id
                            )
                              ? spec.kinematics.y_stepper.preset_id
                              : "__custom__"
                          }
                          onChange={(e) => {
                            const chosen = stepperCatalog.find(
                              (s) => s.preset_id === e.target.value
                            );
                            if (!chosen) return;
                            update((d) => {
                              if (!d.kinematics.y_stepper) return;
                              d.kinematics.y_stepper.preset_id = chosen.preset_id;
                              d.kinematics.y_stepper.name = chosen.name;
                              d.kinematics.y_stepper.holding_torque_nm = chosen.holding_torque_nm;
                              d.kinematics.y_stepper.rated_current_a = chosen.rated_current_a;
                              d.kinematics.y_stepper.torque_saturation_current_a = chosen.torque_saturation_current_a;
                              d.kinematics.y_stepper.run_current_a = Number(
                                chosen.run_current_a.toFixed(1)
                              );
                              d.kinematics.y_stepper.phase_resistance_ohm =
                                chosen.phase_resistance_ohm;
                              d.kinematics.y_stepper.inductance_mh = chosen.inductance_mh;
                              d.kinematics.y_stepper.rotor_inertia_kg_m2 =
                                chosen.rotor_inertia_kg_m2;
                              d.kinematics.y_stepper.motor_mass_g = chosen.motor_mass_g;
                              d.kinematics.y_stepper.steps_per_rev = chosen.steps_per_rev;
                              d.kinematics.y_stepper.pole_pairs_override = chosen.pole_pairs_override ?? null;
                              d.kinematics.y_stepper.motor_phases = chosen.motor_phases ?? 2;
                              d.kinematics.y_stepper.default_supply_voltage_v =
                                chosen.default_supply_voltage_v ?? null;
                              if (chosen.default_supply_voltage_v != null) {
                                d.kinematics.y_stepper.supply_voltage_v = chosen.default_supply_voltage_v;
                              }
                              d.kinematics.y_stepper.nema_size = chosen.nema_size ?? 17;
                              d.kinematics.y_stepper.body_length_mm = chosen.body_length_mm ?? 48;
                              d.kinematics.y_stepper.insulation_class =
                                chosen.insulation_class ?? "B";
                              d.kinematics.y_stepper.has_encoder = Boolean(chosen.has_encoder);
                            }, `Y Motor: ${shortMotorName(chosen.name)}`);
                          }}
                        >
                          {!stepperCatalog.some(
                            (s) => s.preset_id === spec.kinematics.y_stepper?.preset_id
                          ) && (
                            <option value="__custom__">
                              {spec.kinematics.y_stepper.name} (Custom)
                            </option>
                          )}
                          {stepperCatalog.map((m) => (
                            <option key={m.preset_id} value={m.preset_id}>
                              {m.name} — {Math.round(m.motor_mass_g)} g
                            </option>
                          ))}
                        </select>
                      </div>
                      <div className="field-grid-2">
                        <div className="field-row">
                          <label htmlFor="dp-y-stepper-current">Y Run Current (A)</label>
                          <input
                            id="dp-y-stepper-current"
                            type="number"
                            min={0.2}
                            max={25.0}
                            step={0.1}
                            value={spec.kinematics.y_stepper.run_current_a ?? 1.2}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (!Number.isFinite(v) || v < 0.2 || v > 25.0) return;
                              update((d) => {
                                if (!d.kinematics.y_stepper) return;
                                d.kinematics.y_stepper.run_current_a = v;
                              }, `Y Motor Current: ${v.toFixed(1)} A`);
                            }}
                          />
                        </div>
                        <div className="field-row">
                          <label htmlFor="dp-y-stepper-voltage">Y Bus Voltage (V)</label>
                          <input
                            id="dp-y-stepper-voltage"
                            type="number"
                            min={12}
                            max={400}
                            step={12}
                            value={spec.kinematics.y_stepper.supply_voltage_v}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (!Number.isFinite(v) || v < 12 || v > 400) return;
                              update((d) => {
                                if (!d.kinematics.y_stepper) return;
                                d.kinematics.y_stepper.supply_voltage_v = v;
                              }, `Y Motor Voltage: ${v} V`);
                            }}
                          />
                        </div>
                      </div>
                      <div className="hint-line">
                        {spec.kinematics.y_stepper.holding_torque_nm.toFixed(2)} N·m ·{" "}
                        {spec.kinematics.y_stepper.motor_mass_g.toFixed(0)} g (stationary on frame —
                        0 g added to Y moving mass)
                      </div>
                    </>
                  )}
                </div>
              )}

              <div className="sub-block">
                <div className="sub-block-title">
                  <span>Drivetrain Finder (Motors &amp; Pulleys)</span>
                  <span className="sub-block-tag">{stepperCatalog.length} Motors · 16T–36T</span>
                </div>
                <div className="motor-rec-checks">
                  <label className="motor-rec-check">
                    <input
                      type="checkbox"
                      checked={searchXMotor}
                      onChange={(e) => setSearchXMotor(e.target.checked)}
                    />
                    <span>{isDecoupledDrive ? "Search X Motor" : "Search XY Motor"}</span>
                  </label>
                  {isDecoupledDrive && (
                    <label className="motor-rec-check">
                      <input
                        type="checkbox"
                        checked={searchYMotor}
                        onChange={(e) => setSearchYMotor(e.target.checked)}
                      />
                      <span>Search Y Motor</span>
                    </label>
                  )}
                  <label className="motor-rec-check">
                    <input
                      type="checkbox"
                      checked={searchXPulley}
                      onChange={(e) => setSearchXPulley(e.target.checked)}
                    />
                    <span>{isDecoupledDrive ? "Search X Pulley" : "Search XY Pulley"}</span>
                  </label>
                  {isDecoupledDrive && (
                    <label className="motor-rec-check">
                      <input
                        type="checkbox"
                        checked={searchYPulley}
                        onChange={(e) => setSearchYPulley(e.target.checked)}
                      />
                      <span>Search Y Pulley</span>
                    </label>
                  )}
                </div>
                <div className="motor-rec-bar">
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={runMotorRecommender}
                    disabled={motorRecLoading}
                  >
                    {motorRecLoading ? "Searching…" : "Find Best Setup"}
                  </button>
                  {motorRecData && (
                    <button
                      type="button"
                      className="btn-ghost"
                      onClick={() => setMotorRecData(null)}
                    >
                      Hide
                    </button>
                  )}
                </div>
                {motorRecError && <div className="hint-line">{motorRecError}</div>}
                {motorRecData && (
                  <div className="motor-rec-panel">
                    <div className="motor-rec-table-wrap">
                      <table className="motor-rec-table">
                        <thead>
                          <tr>
                            <th>Setup</th>
                            {(motorRecData.searched?.x_pulley ||
                              motorRecData.searched?.y_pulley) && <th className="num">Pulley</th>}
                            <th className="num">Mass (g)</th>
                            <th className="num">Accel</th>
                            <th className="num">Action</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(motorRecShowAll
                            ? motorRecData.candidates
                            : motorRecData.candidates.slice(0, 8)
                          ).map((c) => {
                            const showBothM = Boolean(
                              motorRecData.searched?.x_motor && motorRecData.searched?.y_motor
                            );
                            const showP = Boolean(
                              motorRecData.searched?.x_pulley || motorRecData.searched?.y_pulley
                            );
                            const rowKey = `${c.x_preset_id}:${c.y_preset_id}:${c.x_pulley_teeth}:${c.y_pulley_teeth}`;
                            return (
                              <tr
                                key={rowKey}
                                className={c.is_current ? "motor-rec-row-active" : ""}
                              >
                                <td>
                                  <div className="motor-rec-name">
                                    {showBothM
                                      ? `X: ${shortMotorName(c.x_motor_name)} / Y: ${shortMotorName(c.y_motor_name)}`
                                      : shortMotorName(c.name)}
                                  </div>
                                  <div className="motor-rec-meta">
                                    {c.badge} · {Math.round(c.motor_max_velocity_mm_s)} mm/s ·{" "}
                                    {Math.round(c.est_winding_temp_c)}°C
                                    {Math.abs(c.y_mass_delta_g) > 0.5
                                      ? ` · Y ${c.y_mass_delta_g > 0 ? "+" : ""}${Math.round(c.y_mass_delta_g)} g`
                                      : ""}
                                  </div>
                                </td>
                                {showP && (
                                  <td className="num">
                                    {isDecoupledDrive && c.x_pulley_teeth !== c.y_pulley_teeth
                                      ? `${c.x_pulley_teeth}T/${c.y_pulley_teeth}T`
                                      : `${c.x_pulley_teeth}T`}
                                  </td>
                                )}
                                <td className="num">
                                  {showBothM
                                    ? `${Math.round(c.x_motor_mass_g)}/${Math.round(c.y_motor_mass_g)}`
                                    : Math.round(c.motor_mass_g)}
                                </td>
                                <td className="num">
                                  {(c.usable_accel_mm_s2 / 1000).toFixed(1)}k
                                </td>
                                <td className="num">
                                  <button
                                    type="button"
                                    className="btn-ghost"
                                    disabled={c.is_current}
                                    onClick={() => {
                                      const s = motorRecData.searched;
                                      const chosenX = stepperCatalog.find(
                                        (m) => m.preset_id === c.x_preset_id
                                      );
                                      const chosenY = stepperCatalog.find(
                                        (m) => m.preset_id === c.y_preset_id
                                      );
                                      update((d) => {
                                        const applyMotor = (
                                          dst: PrinterSpecData["kinematics"]["xy_stepper"],
                                          src: (typeof stepperCatalog)[number]
                                        ) => {
                                          dst.preset_id = src.preset_id;
                                          dst.name = src.name;
                                          dst.holding_torque_nm = src.holding_torque_nm;
                                          dst.rated_current_a = src.rated_current_a;
                                          dst.torque_saturation_current_a = src.torque_saturation_current_a;
                                          dst.run_current_a = Number(
                                            src.run_current_a.toFixed(1)
                                          );
                                          dst.phase_resistance_ohm = src.phase_resistance_ohm;
                                          dst.inductance_mh = src.inductance_mh;
                                          dst.rotor_inertia_kg_m2 = src.rotor_inertia_kg_m2;
                                          dst.motor_mass_g = src.motor_mass_g;
                                          dst.steps_per_rev = src.steps_per_rev;
                                          dst.pole_pairs_override = src.pole_pairs_override ?? null;
                                          dst.motor_phases = src.motor_phases ?? 2;
                                          dst.default_supply_voltage_v = src.default_supply_voltage_v ?? null;
                                          if (src.default_supply_voltage_v != null) {
                                            dst.supply_voltage_v = src.default_supply_voltage_v;
                                          }
                                          dst.nema_size = src.nema_size ?? 17;
                                          dst.body_length_mm = src.body_length_mm ?? 48;
                                          dst.insulation_class = src.insulation_class ?? "B";
                                          dst.has_encoder = Boolean(src.has_encoder);
                                        };
                                        if (s?.x_motor && chosenX) {
                                          applyMotor(d.kinematics.xy_stepper, chosenX);
                                        }
                                        if (s?.y_motor && isDecoupledDrive && chosenY) {
                                          const yDst =
                                            d.kinematics.y_stepper ??
                                            (d.kinematics.y_stepper = JSON.parse(
                                              JSON.stringify(d.kinematics.xy_stepper)
                                            ));
                                          if (yDst) applyMotor(yDst, chosenY);
                                        }
                                        if (s?.x_pulley) {
                                          d.gantry.belt.pulley_teeth = c.x_pulley_teeth;
                                        }
                                        if (s?.y_pulley && isDecoupledDrive) {
                                          const yb =
                                            d.gantry.y_belt ??
                                            (d.gantry.y_belt = JSON.parse(
                                              JSON.stringify(d.gantry.belt)
                                            ));
                                          if (yb) yb.pulley_teeth = c.y_pulley_teeth;
                                        }
                                      }, `Drivetrain Finder: ${shortMotorName(c.x_motor_name)} (${c.x_pulley_teeth}T/${c.y_pulley_teeth}T)`);
                                    }}
                                  >
                                    {c.is_current ? "Active" : "Apply"}
                                  </button>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                    <div className="motor-rec-footer">
                      <span>
                        @ {motorRecData.supply_voltage_v}V ·{" "}
                        {(motorRecData.search_space_size ?? motorRecData.candidates.length).toLocaleString()}{" "}
                        combos searched
                      </span>
                      {motorRecData.candidates.length > 8 && (
                        <button
                          type="button"
                          className="btn-ghost"
                          onClick={() => setMotorRecShowAll((v) => !v)}
                        >
                          {motorRecShowAll
                            ? "Show Top 8"
                            : `Show All ${motorRecData.candidates.length}`}
                        </button>
                      )}
                    </div>
                  </div>
                )}
              </div>

              <div className="field-grid-2">
                <div className="field-row">
                  <label htmlFor="dp-max-vel-mm-s-10">Max Vel (mm/s)</label>
                  <input id="dp-max-vel-mm-s-10"
                    type="number"
                    value={spec.kinematics.max_velocity_mm_s}
                    onChange={(e) =>
                      updatePositiveNum(
                        e.target.value,
                        (d, v) => {
                          d.kinematics.max_velocity_mm_s = v;
                        },
                        (v) => `Max Vel: ${spec.kinematics.max_velocity_mm_s} → ${v} mm/s`
                      )
                    }
                  />
                </div>
                <div className="field-row">
                  <label htmlFor="dp-max-accel-mm-s-11">Max Accel (mm/s²)</label>
                  <input id="dp-max-accel-mm-s-11"
                    type="number"
                    step={500}
                    value={spec.kinematics.max_accel_mm_s2}
                    onChange={(e) =>
                      updatePositiveNum(
                        e.target.value,
                        (d, v) => {
                          d.kinematics.max_accel_mm_s2 = v;
                        },
                        (v) =>
                          `Max Accel: ${spec.kinematics.max_accel_mm_s2.toLocaleString()} → ${v.toLocaleString()} mm/s²`
                      )
                    }
                  />
                </div>
              </div>

              <div className="field-row">
                <label htmlFor="dp-input-shaper-12">Input Shaper</label>
                <select id="dp-input-shaper-12"
                  value={spec.kinematics.input_shaper}
                  onChange={(e) => {
                    const nextVal = e.target.value as PrinterSpecData["kinematics"]["input_shaper"];
                    update(
                      (d) => {
                        d.kinematics.input_shaper = nextVal;
                      },
                      `Input Shaper: ${SHAPER_LABELS[spec.kinematics.input_shaper] ?? spec.kinematics.input_shaper} → ${SHAPER_LABELS[nextVal] ?? nextVal}`
                    );
                  }}
                >
                  <option value="auto">Auto (Klipper)</option>
                  <option value="none">None</option>
                  <option value="zv">ZV</option>
                  <option value="mzv">MZV</option>
                  <option value="ei">EI</option>
                  <option value="2hump_ei">2HUMP_EI</option>
                  <option value="3hump_ei">3HUMP_EI</option>
                  <option value="zvdd">ZVDD</option>
                  <option value="smooth_zv">SMOOTH_ZV (sin² approx.)</option>
                  <option value="smooth_ei">SMOOTH_EI (sin² approx.)</option>
                  <option value="smooth_flatness">SMOOTH_FLATNESS (Kalico, single zero)</option>
                  <option value="smooth_flatness_zvd">SMOOTH_FLATNESS_ZVD (Kalico, double zero)</option>
                  <option value="smooth_flatness_ei">SMOOTH_FLATNESS_EI (Kalico, split zeros)</option>
                  <option value="kalico_smooth_zv">smooth_zv (Kalico)</option>
                  <option value="kalico_smooth_mzv">smooth_mzv (Kalico)</option>
                  <option value="kalico_smooth_ei">smooth_ei (Kalico)</option>
                  <option value="kalico_smooth_2hump_ei">smooth_2hump_ei (Kalico)</option>
                  <option value="kalico_smooth_zvd_ei">smooth_zvd_ei (Kalico)</option>
                  <option value="kalico_smooth_si">smooth_si (Kalico)</option>
                </select>
                {isFlatnessShaper && (
                  <div className="beta-guide-box">
                    <div className="beta-guide-head">
                      <span>SMOOTH_FLATNESS Guide</span>
                      {spec.kinematics.input_shaper === "smooth_flatness" ? (
                        <span
                          className="beta-pill warn"
                          title="One exact zero is only as good as the frequency it sits at. Over Kalico's default ±5% belt-frequency spread across the bed its residual reaches about 6% (about 15% over ±12.3%)."
                        >
                          Least robust
                        </span>
                      ) : (
                        <span
                          className="beta-pill ok"
                          title={
                            spec.kinematics.input_shaper === "smooth_flatness_ei"
                              ? "Residual stays under 4.5% over a ±20% belt-frequency spread"
                              : "Residual stays under 3% even over a ±12.3% belt-frequency spread"
                          }
                        >
                          Robust
                        </span>
                      )}
                    </div>
                    <p className="beta-guide-line">
                      <strong>What they are:</strong> Kalico inverse-model smoothers. The kernel
                      sent to the motor leads the predicted belt stretch and places exact zeros on
                      the belt resonance. The recommendation here scores every shaper on the kernel
                      sent to the motor; on that score they reduce ringing and do not raise
                      acceleration. Scored on what the toolhead does, single-zero{" "}
                      <code>SMOOTH_FLATNESS</code> with a belt-frequency map and a shorter window
                      does: on Kalico&apos;s default ±5% bed about 1.5× predicted without a map and
                      2.0–2.4× with a map good to ±3–2% (Shaper tab, Kalico Belt-Stretch
                      Compensation).
                    </p>
                    <p className="beta-guide-line">
                      <strong>Which one:</strong> <strong>Single zero</strong> (
                      <code>t_sm = 0.70 / f</code>, <code>1.169×</code> motor acceleration) is the
                      least robust: over the default ±5% bed spread PrintSim cuts its recommended
                      acceleration by about a fifth (to about a third over ±12.3%, where
                      Kalico&apos;s calibrator rejects it). <strong>Double zero</strong> (ZVD,{" "}
                      <code>t_sm = 1.18 / f</code>, <code>1.127×</code>) stays under 3% residual
                      even over ±12.3%. <strong>Split zeros</strong> (EI, <code>1.087×</code>) stays
                      under 4.5% over ±20%. Fitted over the default ±5% bed spread, the two robust
                      kernels give about three quarters of <code>MZV</code>&apos;s acceleration (two
                      thirds over ±12.3%) for roughly half the ringing.
                    </p>
                    <p className="beta-guide-line">
                      <strong>How to set it:</strong> Tune to your <strong>locked-rotor</strong>{" "}
                      belt frequency (<em>f</em><sub>b</sub>) and keep <code>≥ 1.25×</code> motor
                      torque headroom for the motor acceleration overhead above. Simulation only,
                      not hardware-verified.
                    </p>
                  </div>
                )}
              </div>

              <div className="field-row">
                <label
                  htmlFor="dp-shaper-firmware"
                  title="Whose automatic shaper choice (Input Shaper: Auto) to reproduce. Klipper since November 2025 hands ZV's pick to MZV whenever MZV leaves 10 % less vibration, so it almost never picks ZV. Older Klipper keeps ZV on a clean, narrow peak. Kalico tries its polynomial smoothers (smooth_zv to smooth_si) first, then MZV, EI and 2HUMP_EI, with no plain ZV; on a clean peak it picks smooth_mzv."
                >
                  Shaper Firmware
                </label>
                <select id="dp-shaper-firmware"
                  value={spec.kinematics.shaper_firmware ?? "klipper"}
                  onChange={(e) => {
                    const prevVal = spec.kinematics.shaper_firmware ?? "klipper";
                    const nextVal = e.target.value as ShaperFirmwareType;
                    update(
                      (d) => {
                        d.kinematics.shaper_firmware = nextVal;
                      },
                      `Shaper Firmware: ${SHAPER_FIRMWARE_LABELS[prevVal] ?? prevVal} → ${SHAPER_FIRMWARE_LABELS[nextVal] ?? nextVal}`
                    );
                  }}
                >
                  {(Object.keys(SHAPER_FIRMWARE_LABELS) as ShaperFirmwareType[]).map((fw) => (
                    <option key={fw} value={fw}>
                      {SHAPER_FIRMWARE_LABELS[fw]}
                    </option>
                  ))}
                </select>
              </div>

              <details className="sub-accordion">
                <summary>
                  <span>Resonance test settings</span>
                </summary>
                <div className="field-row">
                  <label htmlFor="dp-shaketune-end" title="Enter the Shake&Tune sweep end to fit each axis using its simulated accelerometer spectrum and damping.">
                    Shake&amp;Tune sweep end (Hz)
                  </label>
                  <input id="dp-shaketune-end" type="number" min={5} max={200} step="any" placeholder="Firmware default fit"
                    key={spec.kinematics.shaketune_test_max_freq_hz ?? "firmware"}
                    defaultValue={spec.kinematics.shaketune_test_max_freq_hz ?? ""}
                    onBlur={(e) => {
                      const value = e.target.value === "" ? null : e.target.valueAsNumber;
                      if (value !== null && (!Number.isFinite(value) || value <= 5 || value > 200)) {
                        e.target.value = String(spec.kinematics.shaketune_test_max_freq_hz ?? "");
                        return;
                      }
                      if (value === (spec.kinematics.shaketune_test_max_freq_hz ?? null)) return;
                      update((d) => { d.kinematics.shaketune_test_max_freq_hz = value; },
                        `Set shaper calibration to ${value === null ? "firmware" : `Shake&Tune at ${value} Hz`}`);
                    }}
                  />
                </div>
                <div className="field-row">
                  <label
                    htmlFor="dp-shaketune-fix-damping"
                    title={
                      spec.kinematics.shaketune_test_max_freq_hz == null
                        ? "Set Shake&Tune sweep end above to enable."
                        : "Measure half-power damping at peak/2 (fixing klippain-shaketune#147's peak/√2) and shift Klipper's robustness test band (-0.025, 0, +0.05) onto the measured damping so clean sharp peaks are not pushed to EI."
                    }
                  >
                    Fix Shake&amp;Tune damping bugs (P/2 + matched band)
                  </label>
                  <input
                    id="dp-shaketune-fix-damping"
                    type="checkbox"
                    disabled={spec.kinematics.shaketune_test_max_freq_hz == null}
                    checked={spec.kinematics.shaketune_fix_damping_bugs ?? false}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      update((d) => { d.kinematics.shaketune_fix_damping_bugs = checked; },
                        `Set Shake&Tune damping-bug fix ${checked ? "on" : "off"}`);
                    }}
                  />
                </div>
                <div className="field-row">
                  <label htmlFor="dp-shaker-accel">Acceleration per Hz (mm/s²/Hz)</label>
                  <input id="dp-shaker-accel" type="number" min={0} step="any" placeholder="Unknown"
                    value={spec.kinematics.shaper_accel_per_hz_mm_s2 ?? ""}
                    onChange={(e) => {
                      const value = e.target.value === "" ? null : e.target.valueAsNumber;
                      if (value !== null && (!Number.isFinite(value) || value <= 0)) return;
                      update((d) => { d.kinematics.shaper_accel_per_hz_mm_s2 = value; },
                        `Set resonance-test acceleration per Hz to ${value ?? "unknown"}`);
                    }}
                  />
                </div>
                <div className="field-row">
                  <label htmlFor="dp-shaker-pulse">Pulse only (sweeping period = 0)</label>
                  <input id="dp-shaker-pulse" type="checkbox" checked={spec.kinematics.shaper_pulse_only ?? false}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      update((d) => { d.kinematics.shaper_pulse_only = checked; },
                        `Set pulse-only resonance test ${checked ? "on" : "off"}`);
                    }}
                  />
                </div>
                <div className="field-row">
                  <label htmlFor="dp-shaker-rms">Command RMS speed (mm/s)</label>
                  <input id="dp-shaker-rms" type="number" min={0} step="any" placeholder="Automatic"
                    value={spec.kinematics.shaper_axis_rms_velocity_mm_s ?? ""}
                    onChange={(e) => {
                      const value = e.target.value === "" ? null : e.target.valueAsNumber;
                      if (value !== null && (!Number.isFinite(value) || value < 0)) return;
                      update((d) => { d.kinematics.shaper_axis_rms_velocity_mm_s = value; },
                        `Set resonance-test RMS speed to ${value ?? "automatic"}`);
                    }}
                  />
                </div>
              </details>
              <details className="sub-accordion">
                <summary>
                  <span>Gantry Hardware &amp; Brackets</span>
                  <span className="sub-accordion-tag">
                    {customBracketOverride ? "Custom CAD" : selectedBracket.short_name} ·{" "}
                    {dressedMovingXYJointsG}g
                  </span>
                </summary>
                <div className="sub-accordion-body">
                  {spec.architecture === "corexy" && (
                    <div className="field-row">
                      <label id="dp-pulley-mounts-13">Pulley Mounts</label>
                      <div role="group" aria-labelledby="dp-pulley-mounts-13" className="engine-toggle">
                        <button
                          type="button"
                          className={`engine-toggle-btn ${!doubleShearPulleys ? "active" : ""}`}
 aria-pressed={!doubleShearPulleys}
                          onClick={() => {
                            if (!doubleShearPulleys) return;
                            update(
                              (d) => {
                                d.gantry.double_shear_pulleys = false;
                              },
                              "Pulley Mounts: Double-Shear → Single-Shear"
                            );
                          }}
                        >
                          Single-Shear
                          <span className="engine-toggle-sub">Standard</span>
                        </button>
                        <button
                          type="button"
                          className={`engine-toggle-btn ${doubleShearPulleys ? "active" : ""}`}
 aria-pressed={doubleShearPulleys}
                          onClick={() => {
                            if (doubleShearPulleys) return;
                            update(
                              (d) => {
                                d.gantry.double_shear_pulleys = true;
                              },
                              "Pulley Mounts: Single-Shear → Double-Shear"
                            );
                          }}
                        >
                          Double-Shear
                          <span className="engine-toggle-sub">Bearings</span>
                        </button>
                      </div>
                    </div>
                  )}

                  <div className="field-row">
                    <label htmlFor="dp-gantry-brackets-preset">
                      <span>Gantry Brackets &amp; Motor Mounts</span>
                      <span
                        className={`sub-block-tag ${
                          customBracketOverride
                            ? "ok"
                            : bracketCreepRisk
                              ? "danger"
                              : selectedBracket.cnc_machined
                                ? "ok"
                                : ""
                        }`}
                      >
                        <span
                          className="swatch-dot"
                          style={{
                            background: customBracketOverride ? "#22d3ee" : selectedBracket.color_hex,
                            marginRight: 4,
                          }}
                        />
                        {customBracketOverride ? "Custom CAD Override" : selectedBracket.short_name}
                      </span>
                    </label>
                    {customBracketOverride && (
                      <div className="custom-bracket-pill" style={{ marginBottom: 4 }}>
                        <div className="custom-bracket-pill-text">
                          <span className="custom-bracket-dot" />
                          <span>
                            Custom CAD Bracket Active:{" "}
                            <strong>{customBracketOverride.label}</strong> (
                            {Math.round(customBracketOverride.stiffness_n_per_mm)} N/mm)
                          </span>
                        </div>
                        <button
                          type="button"
                          className="custom-bracket-clear-btn"
                          onClick={() =>
                            update(
                              (d) => {
                                d.gantry.custom_bracket_override = null;
                              },
                              `Custom CAD Bracket: ${customBracketOverride.label} → Cleared`
                            )
                          }
                        >
                          Clear
                        </button>
                      </div>
                    )}
                    <select id="dp-gantry-brackets-preset"
                      value={currentBracketId}
                      onChange={(e) => {
                        const nextId = e.target.value as BracketMaterialType;
                        const nextItem =
                          gantryBrackets.find((b) => b.id === nextId) ?? gantryBrackets[0];
                        const hadOv = Boolean(
                          spec.model_overrides?.gantry_bracket &&
                            Object.values(spec.model_overrides.gantry_bracket).some((v) => v != null)
                        );
                        update(
                          (d) => {
                            d.gantry.bracket_material = nextId;
                            clearModelOverrideGroup(d, "gantry_bracket");
                          },
                          `Gantry Brackets: ${selectedBracket.short_name} → ${nextItem.short_name}${hadOv ? " (override reset)" : ""}`
                        );
                      }}
                    >
                      {gantryBrackets.map((b) => (
                        <option key={b.id} value={b.id}>
                          {b.name}
                        </option>
                      ))}
                    </select>
                    {showHints && (
                      <div className="hint-line">
                        Motor mounts &amp; XY joints flex in series with belts. Printed ABS creeps
                        above ~45 N in heated chambers; annealed PPA-CF/PPS-CF, SLM printed metals
                        (lighter hollow geometry, 0.92–0.94× rough-face contact, lower CTE), or CNC
                        billet aluminum prevent creep &amp; sharpen resonance.
                      </div>
                    )}
                    <div className="bracket-readout-row">
                      <div className="inline-readout-strip">
                        {simBracketStiffness != null && (
                          <>
                            <strong>{Math.round(simBracketStiffness)} N/mm</strong>
                            <span>·</span>
                          </>
                        )}
                        <span>{Math.round(selectedBracket.hdt_c)}°C HDT</span>
                        <span>·</span>
                        <span>{Math.round(selectedBracket.creep_tension_limit_n)} N limit</span>
                      </div>
                      <div className="bracket-pill-row">
                        {bracketCreepRisk ? (
                          <span className="badge-pill bad">Creep Risk</span>
                        ) : isSelectedBracketSlm ? (
                          <span className="badge-pill ok">SLM Metal</span>
                        ) : isSelectedBracketSheetMetal ? (
                          <span className="badge-pill ok">Sheet Metal</span>
                        ) : selectedBracket.cnc_machined ? (
                          <span className="badge-pill ok">CNC Rigid</span>
                        ) : (
                          <span className="badge-pill ok">No Creep</span>
                        )}
                        <span className="bracket-mass-note">
                          {selectedBracket.carriage_mass_delta_g > 0
                            ? `+${Math.round(selectedBracket.carriage_mass_delta_g)}g moving`
                            : "Base Y-carriage mass"}
                        </span>
                      </div>
                    </div>
                    <ModelOverrideControl
                      visible={advancedMode}
                      idPrefix="ov-gantry-bracket"
                      title="Gantry Brackets"
                      group="gantry_bracket"
                      spec={spec}
                      sim={sim}
                      update={update}
                      fields={[
                        {
                          key: "stiffness_n_per_mm",
                          label: "Stiffness",
                          unit: "N/mm",
                          min: 10,
                          max: 50000,
                          step: 25,
                          decimals: 0,
                          fallbackBaseline:
                            simBracketStiffness ?? (selectedBracket.cnc_machined ? 1800 : 280),
                          tooltip: "Lumped in-series stiffness of motor mounts & XY-joint brackets",
                        },
                        {
                          key: "carriage_mass_delta_g",
                          label: "Mass Delta",
                          unit: "g",
                          min: -100,
                          max: 500,
                          step: 2,
                          decimals: 0,
                          fallbackBaseline: selectedBracket.carriage_mass_delta_g,
                          tooltip: "Added moving Y-carriage mass relative to baseline printed ABS",
                        },
                        {
                          key: "creep_tension_limit_n",
                          label: "Creep Limit",
                          unit: "N",
                          min: 10,
                          max: 1000,
                          step: 5,
                          decimals: 0,
                          fallbackBaseline: selectedBracket.creep_tension_limit_n,
                          tooltip: "Maximum sustained belt tension before polymer creep risk",
                        },
                        {
                          key: "damping_delta",
                          label: "Damping Delta",
                          unit: "ζ",
                          min: -0.02,
                          max: 0.1,
                          step: 0.001,
                          decimals: 3,
                          fallbackBaseline: isSelectedBracketSlm
                            ? -0.0015
                            : selectedBracket.cnc_machined
                              ? -0.003
                              : 0.004,
                          tooltip: "Modal damping contribution from bracket material hysteresis",
                        },
                      ]}
                    />
                  </div>

                  <div className="field-row">
                    <label htmlFor="dp-y-gantry-weight-class-preset-14">
                      <span>Y-Gantry Weight Class Preset</span>
                      <span className="sub-block-tag">
                        {matchedWeightClass ? matchedWeightClass.short_name : "Custom"}
                      </span>
                    </label>
                    <select id="dp-y-gantry-weight-class-preset-14"
                      value={matchedWeightClass ? matchedWeightClass.id : "__custom__"}
                      onChange={(e) => {
                        const nextId = e.target.value;
                        if (nextId === "__custom__") return;
                        const cls = gantryWeightClasses.find((c) => c.id === nextId);
                        if (!cls) return;
                        const nextBracketValid = gantryBrackets.some(
                          (b) => b.id === cls.suggested_bracket_material
                        );
                        update(
                          (d) => {
                            d.gantry.carriage_mass_g = cls.carriage_mass_g;
                            if (nextBracketValid) {
                              if (d.gantry.bracket_material !== cls.suggested_bracket_material) {
                                clearModelOverrideGroup(d, "gantry_bracket");
                              }
                              d.gantry.bracket_material =
                                cls.suggested_bracket_material as BracketMaterialType;
                            }
                          },
                          `Y-Gantry Weight Class: ${matchedWeightClass ? matchedWeightClass.short_name : `Custom (${Math.round(spec.gantry.carriage_mass_g)}g)`} → ${cls.short_name} (${Math.round(cls.carriage_mass_g)}g)`
                        );
                      }}
                    >
                      {gantryWeightClasses.map((cls) => (
                        <option key={cls.id} value={cls.id}>
                          {cls.name}
                        </option>
                      ))}
                      {!matchedWeightClass && (
                        <option value="__custom__">
                          Custom Weight ({Math.round(spec.gantry.carriage_mass_g)}g)
                        </option>
                      )}
                    </select>
                    <PresetAffectsStrip
                      visible={advancedMode}
                      items={[
                        {
                          label: "Base Carriage Mass",
                          value: `${Math.round(spec.gantry.carriage_mass_g)} g`,
                        },
                        {
                          label: "Bracket Material",
                          value: selectedBracket.short_name,
                        },
                      ]}
                      suffix="(editable above & below)"
                    />
                    {showHints && (
                      <div className="hint-line">
                        {matchedWeightClass?.notes ??
                          "Combined mass of XY-joint blocks, idler hardware & Y-rail carriages moving on Y."}
                      </div>
                    )}
                  </div>

                  <div className="slider-row">
                    <label htmlFor="dp-xy-joints-and-y-carriages-15">
                      <span>XY-Joints &amp; Y-Carriages Mass (g)</span>
                      <span className="tension-readout">
                        <strong>{baseCarriageMassG} g</strong>
                      </span>
                    </label>
                    <GantryNumberControl
                      id="dp-xy-joints-and-y-carriages-15"
                      field="carriageMass"
                      numberLabel="XY-Joints &amp; Y-Carriages Mass (g) value"
                      value={baseCarriageMassG}
                      onCommit={(value) => update((d) => {
                        d.gantry.carriage_mass_g = value;
                      }, `XY-Joints & Y-Carriages Mass: ${baseCarriageMassG} g → ${value} g`)}
                    />
                    <div
                      className="dressed-mass-note"
                      title="Moving XY-joint & Y-carriage total sent to FEA (bracket material mass delta is added automatically — no need to double-count it in the slider)"
                    >
                      {baseCarriageMassG}g base {bracketDeltaG >= 0 ? "+" : "−"}{" "}
                      {Math.abs(bracketDeltaG)}g {bracketDeltaShortLabel} ={" "}
                      <strong>{dressedMovingXYJointsG}g</strong> dressed moving XY-joints
                    </div>
                  </div>

                  <div className="field-row">
                    <label htmlFor="dp-stepper-thermal-gasket">Stepper Thermal Gasket</label>
                    <select
                      id="dp-stepper-thermal-gasket"
                      value={spec.gantry.stepper_thermal_gasket ?? "none"}
                      title="2mm PTFE thermal barrier between NEMA 17/23 motor face and printed/metal bracket cuts conducted mount heat by ~14 °C"
                      onChange={(e) => {
                        const nextVal = e.target.value as StepperThermalGasketType;
                        const prevLbl =
                          (spec.gantry.stepper_thermal_gasket ?? "none") === "ptfe_2mm"
                            ? "2mm PTFE"
                            : "None";
                        const nextLbl = nextVal === "ptfe_2mm" ? "2mm PTFE" : "None";
                        update(
                          (d) => {
                            d.gantry.stepper_thermal_gasket = nextVal;
                          },
                          `Stepper Thermal Gasket: ${prevLbl} → ${nextLbl}`
                        );
                      }}
                    >
                      <option value="none">None (Direct Mount)</option>
                      <option value="ptfe_2mm">2mm PTFE (-14 °C Mount)</option>
                    </select>
                    {showHints && (
                      <div className="hint-line">
                        2 mm PTFE motor gaskets insulate printed mounts from stepper face heat (−14 °C)
                        to preserve polymer modulus and prevent belt-tension creep.
                      </div>
                    )}
                  </div>

                  {isFlyingGantry && (
                    <div className="field-grid-2">
                      <div className="field-row">
                        <label htmlFor="dp-z-joint-type">V2 Z-Joints</label>
                        <select
                          id="dp-z-joint-type"
                          value={spec.gantry.z_joint_type ?? "single"}
                          title="Voron 2.4 flying-gantry corner Z-joint topology: single stock vs Monolith double-shear twin-arm"
                          onChange={(e) => {
                            const nextVal = e.target.value as ZJointType;
                            const prevLbl =
                              (spec.gantry.z_joint_type ?? "single") === "double"
                                ? "Double"
                                : "Single";
                            const nextLbl = nextVal === "double" ? "Double" : "Single";
                            update(
                              (d) => {
                                d.gantry.z_joint_type = nextVal;
                              },
                              `V2 Z-Joints: ${prevLbl} → ${nextLbl}`
                            );
                          }}
                        >
                          <option value="single">Single</option>
                          <option value="double">Double</option>
                        </select>
                      </div>
                      <div className="field-row">
                        <label htmlFor="dp-z-joint-material">Z-Joint Material</label>
                        <select
                          id="dp-z-joint-material"
                          value={spec.gantry.z_joint_material ?? "printed"}
                          title="Voron 2.4 flying-gantry corner Z-joint material stiffness and thermal stability"
                          onChange={(e) => {
                            const nextVal = e.target.value as ZJointMaterialType;
                            const matLabels: Record<ZJointMaterialType, string> = {
                              printed: "Printed",
                              hybrid: "Hybrid",
                              slm: "SLM Al",
                              milled: "Milled 6061",
                            };
                            const prevKey = spec.gantry.z_joint_material ?? "printed";
                            update(
                              (d) => {
                                d.gantry.z_joint_material = nextVal;
                              },
                              `Z-Joint Material: ${matLabels[prevKey]} → ${matLabels[nextVal]}`
                            );
                          }}
                        >
                          <option value="printed">Printed</option>
                          <option value="hybrid">Hybrid</option>
                          <option value="slm">SLM Al</option>
                          <option value="milled">Milled 6061</option>
                        </select>
                      </div>
                    </div>
                  )}

                  {simMassSummary && (
                    <div
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        alignItems: "center",
                        gap: "4px 6px",
                        padding: "6px 8px",
                        borderRadius: 6,
                        background: "rgba(13, 19, 29, 0.78)",
                        border: "1px solid rgba(56, 189, 248, 0.22)",
                        fontSize: 11,
                        lineHeight: 1.4,
                        color: "var(--muted)",
                        fontVariantNumeric: "tabular-nums",
                      }}
                    >
                      {simMassSummary.x_beam_mass_g != null && (
                        <>
                          <span>
                            X-Beam:{" "}
                            <strong style={{ color: "var(--text)" }}>
                              {Math.round(simMassSummary.x_beam_mass_g)}g
                            </strong>
                          </span>
                          <span style={{ opacity: 0.45 }}>·</span>
                        </>
                      )}
                      {simMassSummary.x_rail_mass_g != null && (
                        <>
                          <span>
                            X-Rail:{" "}
                            <strong style={{ color: "var(--text)" }}>
                              {Math.round(simMassSummary.x_rail_mass_g)}g
                            </strong>
                          </span>
                          <span style={{ opacity: 0.45 }}>·</span>
                        </>
                      )}
                      {(simMassSummary.x_backer_mass_g ?? 0) > 0 && (
                        <>
                          <span>
                            Backer:{" "}
                            <strong style={{ color: "var(--text)" }}>
                              {Math.round(simMassSummary.x_backer_mass_g!)}g
                            </strong>
                          </span>
                          <span style={{ opacity: 0.45 }}>·</span>
                        </>
                      )}
                      <span>
                        XY-Joints:{" "}
                        <strong style={{ color: "var(--text)" }}>
                          {Math.round(
                            simMassSummary.y_carriage_joints_mass_g ?? spec.gantry.carriage_mass_g
                          )}
                          g
                        </strong>
                      </span>
                      <span style={{ opacity: 0.45 }}>·</span>
                      <span>
                        Toolhead:{" "}
                        <strong style={{ color: "var(--text)" }}>
                          {Math.round(simMassSummary.x_moving_mass_g)}g
                        </strong>
                      </span>
                      <span style={{ color: "var(--accent)", fontWeight: 600, marginLeft: 2 }}>
                        → Total Y: {Math.round(simMassSummary.y_moving_mass_g)}g
                      </span>
                    </div>
                  )}
                </div>
              </details>

              <details className="sub-accordion">
                <summary>
                  <span>Linear Rails &amp; Mounting</span>
                  <span className="sub-accordion-tag">
                    X: {selectedXRailMount.short_name}
                    {spec.architecture === "corexy" ? ` · Y: ${selectedYRailMount.short_name}` : ""}
                  </span>
                </summary>
                <div className="sub-accordion-body">
                  {showHints && (
                    <div className="hint-line">
                      Front = max Y stiffness; Top = max Z stiffness; Bottom = shorter nozzle drop
                      &amp; less pitch twist; Inner Y = max X stiffness.
                    </div>
                  )}

                  <div className={spec.architecture === "corexy" ? "field-grid-2" : "field-row"}>
                    <div className="field-row">
                      <label htmlFor="dp-x-rail-profile-16">X Rail Profile</label>
                      <select id="dp-x-rail-profile-16"
                        value={currentXRailProfile}
                        onChange={(e) => {
                          const nextId = e.target.value;
                          update(
                            (d) => {
                              d.gantry.x_rail_profile = nextId;
                            },
                            `X Rail: ${railProfileShort(currentXRailProfile)} → ${railProfileShort(nextId)}`
                          );
                        }}
                      >
                        {xRailProfileOptions.map((r) => (
                          <option key={r.id} value={r.id}>
                            {r.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    {spec.architecture === "corexy" && (
                      <div className="field-row">
                        <label htmlFor="dp-y-rail-profile-17">Y Rail Profile</label>
                        <select id="dp-y-rail-profile-17"
                          value={currentYRailProfile}
                          onChange={(e) => {
                            const nextId = e.target.value;
                            update(
                              (d) => {
                                d.gantry.y_rail_profile = nextId;
                              },
                              `Y Rail: ${railProfileShort(currentYRailProfile)} → ${railProfileShort(nextId)}`
                            );
                          }}
                        >
                          {yRailProfileOptions.map((r) => (
                            <option key={r.id} value={r.id}>
                              {r.label}
                            </option>
                          ))}
                        </select>
                      </div>
                    )}
                  </div>

                  <div className="field-row">
                    <label id="dp-x-rail-mount-18">
                      <span>X Rail Mount</span>
                      <span style={{ color: "var(--text)", fontWeight: 500 }}>
                        {selectedXRailMount.name}
                      </span>
                    </label>
                    <div role="group" aria-labelledby="dp-x-rail-mount-18" className="voltage-preset-group" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>
                      {xRailMounts.map((opt) => (
                        <button
                          key={opt.id}
                          type="button"
                          className={`voltage-pill-btn ${currentXRailMount === opt.id ? "active" : ""}`}
 aria-pressed={currentXRailMount === opt.id}
                          style={{ fontSize: 11 }}
                          title={opt.notes}
                          onClick={() => {
                            if (currentXRailMount === opt.id) return;
                            update(
                              (d) => {
                                d.gantry.x_rail_mount = opt.id;
                                d.gantry.dual_x_rails = opt.id === "dual_top_bottom";
                              },
                              `X Rail Mount: ${selectedXRailMount.short_name} → ${opt.short_name}`
                            );
                          }}
                        >
                          {opt.short_name}
                        </button>
                      ))}
                    </div>
                  </div>

                  {spec.architecture === "corexy" && (
                    <div className="field-row">
                      <label id="dp-y-rail-mount-19">
                        <span>Y Rail Mount</span>
                        <span style={{ color: "var(--text)", fontWeight: 500 }}>
                          {selectedYRailMount.name}
                        </span>
                      </label>
                      <div role="group" aria-labelledby="dp-y-rail-mount-19" className="voltage-preset-group" style={{ gridTemplateColumns: "repeat(3, 1fr)" }}>
                        {yRailMounts.map((opt) => (
                          <button
                            key={opt.id}
                            type="button"
                            className={`voltage-pill-btn ${currentYRailMount === opt.id ? "active" : ""}`}
 aria-pressed={currentYRailMount === opt.id}
                            style={{ fontSize: 11 }}
                            title={opt.notes}
                            onClick={() => {
                              if (currentYRailMount === opt.id) return;
                              update(
                                (d) => {
                                  d.gantry.y_rail_mount = opt.id;
                                },
                                `Y Rail Mount: ${selectedYRailMount.short_name} → ${opt.short_name}`
                              );
                            }}
                          >
                            {opt.short_name}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="field-grid-2">
                    <div className="field-row">
                      <label htmlFor="dp-rail-preload-20">Rail Preload (Default)</label>
                      <select id="dp-rail-preload-20"
                        value={currentRailPreload}
                        onChange={(e) => {
                          const nextVal = e.target.value as RailPreloadType;
                          const hadOv = Boolean(
                            spec.model_overrides?.rail_preload &&
                              Object.values(spec.model_overrides.rail_preload).some((v) => v != null)
                          );
                          update(
                            (d) => {
                              d.gantry.rail_preload = nextVal;
                              clearModelOverrideGroup(d, "rail_preload");
                            },
                            `Rail Preload: ${currentRailPreload} → ${nextVal}${hadOv ? " (override reset)" : ""}`
                          );
                        }}
                      >
                        {RAIL_PRELOAD_OPTIONS.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field-row">
                      <label htmlFor="dp-rail-quality-grade-21">Rail Quality / Grade</label>
                      <select id="dp-rail-quality-grade-21"
                        value={currentRailQuality}
                        onChange={(e) => {
                          const nextVal = e.target.value as RailQualityType;
                          const prevLbl = selectedRailQuality.short_name;
                          const nextLbl =
                            railQualityOptions.find((q) => q.id === nextVal)?.short_name ?? nextVal;
                          const hadOv = Boolean(
                            spec.model_overrides?.rail_quality &&
                              Object.values(spec.model_overrides.rail_quality).some((v) => v != null)
                          );
                          update(
                            (d) => {
                              d.gantry.rail_quality = nextVal;
                              clearModelOverrideGroup(d, "rail_quality");
                            },
                            `Rail Quality: ${prevLbl} → ${nextLbl}${hadOv ? " (override reset)" : ""}`
                          );
                        }}
                      >
                        {railQualityOptions.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            {opt.name}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                  <div className="field-grid-2">
                    <div className="field-row">
                      <label htmlFor="dp-x-rail-preload">X Rail Preload</label>
                      <select
                        id="dp-x-rail-preload"
                        value={spec.gantry.x_rail_preload ?? ""}
                        onChange={(e) => {
                          const raw = e.target.value;
                          const nextVal = raw ? (raw as RailPreloadType) : null;
                          const prevLbl = spec.gantry.x_rail_preload ?? `Default (${currentRailPreload})`;
                          const nextLbl = nextVal ?? `Default (${currentRailPreload})`;
                          update(
                            (d) => {
                              d.gantry.x_rail_preload = nextVal;
                            },
                            `X Rail Preload: ${prevLbl} → ${nextLbl}`
                          );
                        }}
                      >
                        <option value="">Match Default ({currentRailPreload})</option>
                        {RAIL_PRELOAD_OPTIONS.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field-row">
                      <label htmlFor="dp-y-rail-preload">Y Rail Preload</label>
                      <select
                        id="dp-y-rail-preload"
                        value={spec.gantry.y_rail_preload ?? ""}
                        onChange={(e) => {
                          const raw = e.target.value;
                          const nextVal = raw ? (raw as RailPreloadType) : null;
                          const prevLbl = spec.gantry.y_rail_preload ?? `Default (${currentRailPreload})`;
                          const nextLbl = nextVal ?? `Default (${currentRailPreload})`;
                          update(
                            (d) => {
                              d.gantry.y_rail_preload = nextVal;
                            },
                            `Y Rail Preload: ${prevLbl} → ${nextLbl}`
                          );
                        }}
                      >
                        <option value="">Match Default ({currentRailPreload})</option>
                        {RAIL_PRELOAD_OPTIONS.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                  {showHints && selectedRailQuality.notes && (
                    <div
                      style={{
                        fontSize: 11,
                        color: "var(--muted)",
                        marginTop: -2,
                        marginBottom: 6,
                        lineHeight: 1.35,
                      }}
                    >
                      {selectedRailQuality.notes}
                    </div>
                  )}
                  <ModelOverrideControl
                    visible={advancedMode}
                    idPrefix="ov-rail-preload"
                    title="Rail Preload"
                    group="rail_preload"
                    spec={spec}
                    sim={sim}
                    update={update}
                    fields={[
                      {
                        key: "preload_fraction",
                        label: "Preload Fraction",
                        unit: "×C",
                        min: 0.0005,
                        max: 0.25,
                        step: 0.005,
                        decimals: 3,
                        fallbackBaseline:
                          catalog.rail_preloads?.find((p) => p.id === currentRailPreload)
                            ?.preload_fraction ?? FALLBACK_RAIL_PRELOAD_FRACTION[currentRailPreload],
                        tooltip: "Ball preload as fraction of dynamic load rating C (sets Hertzian stiffness & drag)",
                      },
                    ]}
                  />
                  <ModelOverrideControl
                    visible={advancedMode}
                    idPrefix="ov-rail-quality"
                    title="Rail Quality"
                    group="rail_quality"
                    spec={spec}
                    sim={sim}
                    update={update}
                    fields={[
                      {
                        key: "stiffness_mult",
                        label: "Stiffness Mult",
                        unit: "×",
                        min: 0.1,
                        max: 3.0,
                        step: 0.05,
                        decimals: 2,
                        fallbackBaseline: selectedRailQuality.stiffness_mult,
                        tooltip: "Ball-sharing & raceway conformity multiplier on carriage contact stiffness",
                      },
                      {
                        key: "drag_mult",
                        label: "Drag Mult",
                        unit: "×",
                        min: 0.1,
                        max: 5.0,
                        step: 0.05,
                        decimals: 2,
                        fallbackBaseline: selectedRailQuality.drag_mult,
                        tooltip: "Seal & rolling friction multiplier on rail carriage drag",
                      },
                    ]}
                  />

                  <div className="field-grid-2 stack">
                    <div className="field-row">
                      <label htmlFor="dp-carriage-block-22">Carriage Block</label>
                      <select id="dp-carriage-block-22"
                        value={currentRailBlock}
                        onChange={(e) => {
                          const nextVal = e.target.value as RailBlockType;
                          const prevLbl =
                            RAIL_BLOCK_OPTIONS.find((o) => o.id === currentRailBlock)?.label ?? currentRailBlock;
                          const nextLbl =
                            RAIL_BLOCK_OPTIONS.find((o) => o.id === nextVal)?.label ?? nextVal;
                          update(
                            (d) => {
                              d.gantry.rail_block_type = nextVal;
                            },
                            `Carriage Block: ${prevLbl} → ${nextLbl}`
                          );
                        }}
                      >
                        {RAIL_BLOCK_OPTIONS.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field-row">
                      <label htmlFor="dp-rail-bolt-pitch-23">Rail Bolt Pitch</label>
                      <select id="dp-rail-bolt-pitch-23"
                        value={currentRailBoltPitch}
                        onChange={(e) => {
                          const nextVal = Number(e.target.value);
                          if (!Number.isFinite(nextVal) || nextVal <= 0) return;
                          update(
                            (d) => {
                              d.gantry.rail_bolt_pitch_mm = nextVal;
                            },
                            `Rail Bolt Pitch: ${currentRailBoltPitch}mm → ${nextVal}mm`
                          );
                        }}
                      >
                        <option value={25}>25 mm (Every Hole)</option>
                        <option value={50}>50 mm (Every Other)</option>
                      </select>
                    </div>
                  </div>

                  <div className="field-row">
                    <label htmlFor="dp-thermal-rail-backer-24">Thermal Rail Backer</label>
                    <select id="dp-thermal-rail-backer-24"
                      value={currentRailBacker}
                      onChange={(e) => {
                        const nextVal = e.target.value as RailBackerMaterialType;
                        const prevLbl =
                          RAIL_BACKER_OPTIONS.find((o) => o.id === currentRailBacker)?.shortLabel ??
                          currentRailBacker;
                        const nextLbl =
                          RAIL_BACKER_OPTIONS.find((o) => o.id === nextVal)?.shortLabel ?? nextVal;
                        update(
                          (d) => {
                            d.gantry.rail_backer_material = nextVal;
                          },
                          `Rail Backer: ${prevLbl} → ${nextLbl}`
                        );
                      }}
                    >
                      {RAIL_BACKER_OPTIONS.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  {spec.architecture !== "delta" &&
                    sim?.geometry?.linear_rails &&
                    (() => {
                      const lr = sim.geometry.linear_rails;
                      const fmtSignedPct = (v: number) => `${v >= 0 ? "+" : ""}${Math.round(v)}%`;

                      const beamParts: string[] = [];
                      if (Number.isFinite(lr.x_beam_ei_y_boost_pct)) {
                        beamParts.push(`EI_y ${fmtSignedPct(lr.x_beam_ei_y_boost_pct)}`);
                      }
                      if (Number.isFinite(lr.x_beam_ei_z_boost_pct)) {
                        beamParts.push(`EI_z ${fmtSignedPct(lr.x_beam_ei_z_boost_pct)}`);
                      }
                      if (
                        lr.x_beam_gj_boost_pct != null &&
                        Number.isFinite(lr.x_beam_gj_boost_pct)
                      ) {
                        beamParts.push(`GJ ${fmtSignedPct(lr.x_beam_gj_boost_pct)}`);
                      }
                      if (
                        lr.x_rail_newmark_gamma != null &&
                        Number.isFinite(lr.x_rail_newmark_gamma)
                      ) {
                        beamParts.push(`γ ${lr.x_rail_newmark_gamma.toFixed(2)}`);
                      }
                      if (lr.cf_rail_mounting === "two_wall_clamped_inserts") {
                        if (
                          lr.x_beam_insert_mass_g != null &&
                          Number.isFinite(lr.x_beam_insert_mass_g) &&
                          lr.x_beam_insert_mass_g > 0
                        ) {
                          beamParts.push(
                            `2-Wall Printed Inserts (+${Math.round(lr.x_beam_insert_mass_g)} g)`
                          );
                        } else {
                          beamParts.push("2-Wall Printed Inserts");
                        }
                      } else if (lr.cf_rail_mounting === "metal_inserts") {
                        if (
                          lr.x_beam_insert_mass_g != null &&
                          Number.isFinite(lr.x_beam_insert_mass_g) &&
                          lr.x_beam_insert_mass_g > 0
                        ) {
                          beamParts.push(
                            `Machined Al Inserts (+${Math.round(lr.x_beam_insert_mass_g)} g)`
                          );
                        } else {
                          beamParts.push("Machined Al Inserts");
                        }
                      } else if (lr.cf_rail_mounting === "single_wall_bare") {
                        beamParts.push("Single-Wall Bare");
                      }

                      const carriageParts: string[] = [];
                      if (
                        lr.x_carriage_block_mass_g != null &&
                        Number.isFinite(lr.x_carriage_block_mass_g)
                      ) {
                        let massStr = `${Math.round(lr.x_carriage_block_mass_g)} g`;
                        if (
                          lr.x_carriage_block_delta_g != null &&
                          Number.isFinite(lr.x_carriage_block_delta_g) &&
                          Math.abs(lr.x_carriage_block_delta_g) >= 0.5
                        ) {
                          const roundedDelta = Math.round(lr.x_carriage_block_delta_g);
                          if (roundedDelta !== 0) {
                            massStr += ` (${roundedDelta > 0 ? "+" : ""}${roundedDelta} g vs MGN12H)`;
                          }
                        }
                        carriageParts.push(massStr);
                      }
                      const hasRx =
                        lr.x_carriage_k_rx_nm_rad != null &&
                        Number.isFinite(lr.x_carriage_k_rx_nm_rad);
                      const hasRy =
                        lr.x_carriage_k_ry_nm_rad != null &&
                        Number.isFinite(lr.x_carriage_k_ry_nm_rad);
                      if (hasRx && hasRy) {
                        carriageParts.push(
                          `Roll ${Math.round(lr.x_carriage_k_rx_nm_rad!).toLocaleString()} / Pitch ${Math.round(lr.x_carriage_k_ry_nm_rad!).toLocaleString()} N·m/rad`
                        );
                      } else if (hasRx) {
                        carriageParts.push(
                          `Roll ${Math.round(lr.x_carriage_k_rx_nm_rad!).toLocaleString()} N·m/rad`
                        );
                      } else if (hasRy) {
                        carriageParts.push(
                          `Pitch ${Math.round(lr.x_carriage_k_ry_nm_rad!).toLocaleString()} N·m/rad`
                        );
                      }
                      if (
                        lr.x_carriage_k_rad_n_per_um != null &&
                        Number.isFinite(lr.x_carriage_k_rad_n_per_um)
                      ) {
                        carriageParts.push(
                          `${Math.round(lr.x_carriage_k_rad_n_per_um).toLocaleString()} N/µm`
                        );
                      }

                      const yCarriageParts: string[] = [];
                      if (
                        spec.architecture === "corexy" &&
                        lr.y_carriage_block_mass_g != null &&
                        Number.isFinite(lr.y_carriage_block_mass_g) &&
                        lr.y_carriage_block_mass_g > 0
                      ) {
                        let yMassStr = `2× ${Math.round(lr.y_carriage_block_mass_g)} g`;
                        if (
                          lr.y_carriage_block_delta_g != null &&
                          Number.isFinite(lr.y_carriage_block_delta_g) &&
                          Math.abs(lr.y_carriage_block_delta_g) >= 0.5
                        ) {
                          const roundedYDelta = Math.round(lr.y_carriage_block_delta_g);
                          if (roundedYDelta !== 0) {
                            yMassStr += ` (${roundedYDelta > 0 ? "+" : ""}${roundedYDelta} g vs 2×12H)`;
                          }
                        }
                        yCarriageParts.push(yMassStr);
                        if (
                          lr.y_carriage_k_rx_nm_rad != null &&
                          Number.isFinite(lr.y_carriage_k_rx_nm_rad)
                        ) {
                          yCarriageParts.push(
                            `Roll ${Math.round(lr.y_carriage_k_rx_nm_rad).toLocaleString()} N·m/rad`
                          );
                        }
                      }

                      if (
                        beamParts.length === 0 &&
                        carriageParts.length === 0 &&
                        yCarriageParts.length === 0
                      ) {
                        return null;
                      }

                      return (
                        <div
                          className="cad-driven-summary cad-driven-summary-lines"
                          title="Composite X-beam stiffness boost from bolted linear rail (γ = Newmark partial-composite shear coupling, 0 = uncoupled, 1 = fully bonded), CF rail insert clamping, and Hertzian X/Y carriage block mass & contact stiffness."
                        >
                          {beamParts.length > 0 && (
                            <div>Composite X-Beam: {beamParts.join(" · ")}</div>
                          )}
                          {carriageParts.length > 0 && (
                            <div>Carriage: {carriageParts.join(" · ")}</div>
                          )}
                          {yCarriageParts.length > 0 && (
                            <div>Y-Carriages: {yCarriageParts.join(" · ")}</div>
                          )}
                        </div>
                      );
                    })()}
                </div>
              </details>

              {advancedMode && (
              <details className="sub-accordion">
                <summary>
                  <span>Belt Routing &amp; Idlers</span>
                  <span className="sub-accordion-tag">
                    {spec.architecture === "corexy"
                      ? beltRoutingOptionMeta.shortLabel
                      : `${currentIdlerShaftMm}mm Pin`}
                  </span>
                </summary>
                <div className="sub-accordion-body">
                  {spec.architecture === "corexy" && (
                    <div className="field-row">
                      <label htmlFor="dp-belt-path-and-idlers-25">
                        <span>Belt Path &amp; Idlers</span>
                        <span
                          style={{
                            color:
                              currentBeltRouting === "monolith_short"
                                ? "var(--accent)"
                                : "var(--muted)",
                            fontWeight: 500,
                          }}
                        >
                          {beltRoutingOptionMeta.shortLabel}
                        </span>
                      </label>
                      <select id="dp-belt-path-and-idlers-25"
                        value={currentBeltRouting}
                        onChange={(e) => {
                          const nextVal = e.target.value as BeltRoutingType;
                          const prevLbl =
                            BELT_ROUTING_OPTIONS.find((o) => o.id === currentBeltRouting)
                              ?.shortLabel ?? currentBeltRouting;
                          const nextLbl =
                            BELT_ROUTING_OPTIONS.find((o) => o.id === nextVal)?.shortLabel ??
                            nextVal;
                          const hadOv = Boolean(
                            spec.model_overrides?.belt_routing &&
                              Object.values(spec.model_overrides.belt_routing).some((v) => v != null)
                          );
                          update(
                            (d) => {
                              d.gantry.belt_routing = nextVal;
                              clearModelOverrideGroup(d, "belt_routing");
                            },
                            `Belt Path: ${prevLbl} → ${nextLbl}${hadOv ? " (override reset)" : ""}`
                          );
                        }}
                      >
                        {BELT_ROUTING_OPTIONS.map((opt) => {
                          const catItem = catalog.belt_routings?.find((r) => r.id === opt.id);
                          return (
                            <option key={opt.id} value={opt.id}>
                              {catItem?.name ?? opt.label}
                            </option>
                          );
                        })}
                      </select>
                      {showHints && (
                        <div className="hint-line">
                          {beltRoutingCatalogEntry?.notes || beltRoutingOptionMeta.hint}
                        </div>
                      )}
                      {(() => {
                        const fb = FALLBACK_BELT_ROUTING_PARAMS[currentBeltRouting];
                        return (
                          <ModelOverrideControl
                            visible={advancedMode}
                            idPrefix="ov-belt-routing"
                            title="Belt Routing"
                            group="belt_routing"
                            spec={spec}
                            sim={sim}
                            update={update}
                            fields={[
                              {
                                key: "span_factor",
                                label: "Span Factor",
                                unit: "×",
                                min: 0.3,
                                max: 2.0,
                                step: 0.02,
                                decimals: 2,
                                fallbackBaseline: beltRoutingCatalogEntry?.span_factor ?? fb.span_factor,
                                tooltip: "Multiplier on effective free belt span length",
                              },
                              {
                                key: "idler_stiffness_factor",
                                label: "Idler Stiffness",
                                unit: "×",
                                min: 0.2,
                                max: 5.0,
                                step: 0.05,
                                decimals: 2,
                                fallbackBaseline:
                                  beltRoutingCatalogEntry?.idler_stiffness_factor ??
                                  fb.idler_stiffness_factor,
                                tooltip: "Multiplier on idler pin/shaft bending stiffness",
                              },
                            ]}
                          />
                        );
                      })()}
                    </div>
                  )}

                  <div className="field-grid-2">
                    <div className="field-row">
                      <label htmlFor="dp-idler-shaft-26">Idler Shaft</label>
                      <select id="dp-idler-shaft-26"
                        value={currentIdlerShaftMm}
                        onChange={(e) => {
                          const nextVal = Number(e.target.value);
                          if (!Number.isFinite(nextVal) || nextVal <= 0) return;
                          update(
                            (d) => {
                              d.gantry.belt.idler_shaft_diameter_mm = nextVal;
                            },
                            `Idler Shaft: ${currentIdlerShaftMm}mm → ${nextVal}mm Pin`
                          );
                        }}
                      >
                        <option value={5}>5 mm Pin</option>
                        <option value={6}>6 mm Pin</option>
                      </select>
                    </div>
                    <div className="field-row">
                      <label htmlFor="dp-bearing-play-27">Bearing Play</label>
                      <select id="dp-bearing-play-27"
                        value={currentBearingClass}
                        onChange={(e) => {
                          const nextVal = e.target.value as BearingClearanceClass;
                          const prevLbl =
                            BEARING_CLEARANCE_OPTIONS.find((o) => o.id === currentBearingClass)
                              ?.shortLabel ?? currentBearingClass;
                          const nextLbl =
                            BEARING_CLEARANCE_OPTIONS.find((o) => o.id === nextVal)?.shortLabel ??
                            nextVal;
                          const hadOv = Boolean(
                            spec.model_overrides?.bearing_clearance &&
                              Object.values(spec.model_overrides.bearing_clearance).some((v) => v != null)
                          );
                          update(
                            (d) => {
                              d.gantry.belt.bearing_clearance_class = nextVal;
                              clearModelOverrideGroup(d, "bearing_clearance");
                            },
                            `Bearing Play: ${prevLbl} → ${nextLbl}${hadOv ? " (override reset)" : ""}`
                          );
                        }}
                      >
                        {BEARING_CLEARANCE_OPTIONS.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div className="field-row">
                    <label htmlFor="dp-idler-axial-preload">Idler Axial Preload</label>
                    <select
                      id="dp-idler-axial-preload"
                      value={spec.gantry.idler_axial_preload ?? "auto"}
                      title="M5 Belleville disc springs axially preload F695/695-2RS idler bearing stacks to eliminate axial play and reduce CTE press-fit binding"
                      onChange={(e) => {
                        const nextVal = e.target.value as IdlerAxialPreloadType;
                        const labels: Record<IdlerAxialPreloadType, string> = {
                          auto: "Auto",
                          none: "None",
                          disc_spring_m5: "M5 Disc Springs",
                        };
                        const prevKey = spec.gantry.idler_axial_preload ?? "auto";
                        update(
                          (d) => {
                            d.gantry.idler_axial_preload = nextVal;
                          },
                          `Idler Axial Preload: ${labels[prevKey]} → ${labels[nextVal]}`
                        );
                      }}
                    >
                      <option value="auto">Auto</option>
                      <option value="none">None</option>
                      <option value="disc_spring_m5">M5 Disc Springs</option>
                    </select>
                  </div>
                  <ModelOverrideControl
                    visible={advancedMode}
                    idPrefix="ov-bearing-clearance"
                    title="Bearing Clearance"
                    group="bearing_clearance"
                    spec={spec}
                    sim={sim}
                    update={update}
                    fields={[
                      {
                        key: "radial_play_um",
                        label: "Bearing Radial Play",
                        unit: "µm",
                        min: 0,
                        max: 100,
                        step: 0.5,
                        decimals: 1,
                        fallbackBaseline:
                          catalog.bearing_clearances?.find((b) => b.id === currentBearingClass)
                            ?.radial_play_um ?? FALLBACK_BEARING_PLAY_UM[currentBearingClass],
                        tooltip: "ISO 5753 radial internal clearance of idler pulley bearings",
                      },
                    ]}
                  />
                </div>
              </details>
              )}

              <details className="sub-accordion beta-accordion">
                <summary>
                  <span>
                    <span>Kalico / FOC</span>
                    <span className="beta-pill" title="Kalico simulation and PrintSim physics model only — not yet hardware-verified.">
                      BETA
                    </span>
                  </span>
                  <span
                    className={`sub-accordion-tag ${activeBetaCount > 0 ? "beta-active-tag" : ""}`}
                  >
                    {activeBetaCount > 0
                      ? `${activeBetaCount} active`
                      : DRIVE_TYPE_OPTIONS.find((o) => o.id === currentDriveType)?.shortLabel ?? "Off"}
                  </span>
                </summary>
                <div className="sub-accordion-body">
                  {/* Quick-Start Preset */}
                  <div
                    className="beta-stack-bar"
                    role="group"
                    aria-label="Kalico FOC preset"
                  >
                    <button
                      type="button"
                      className={`beta-stack-btn ${isStretchCompStackActive ? "active" : ""}`}
                      aria-pressed={isStretchCompStackActive}
                      onClick={handleLoadStretchCompStack}
                      title="FOC Servo + Host Table FF + Belt-Frequency Map (±3%) + AWD Equalizer (2.0 Hz). Uses built Kalico features only."
                    >
                      {isStretchCompStackActive ? "✓ " : ""}Kalico FOC + Map
                    </button>
                    {activeBetaCount > 0 && (
                      <button
                        type="button"
                        className="beta-stack-btn disable"
                        onClick={handleDisableBetaStack}
                        title="Reset all Kalico, FOC, and bolt-on upgrades to off"
                      >
                        Reset
                      </button>
                    )}
                  </div>

                  {/* Drive & Servo Control */}
                  <div className="beta-subcard">
                    <div className="field-row">
                      <label htmlFor="dp-drive-control-28">
                        <span>Drive Control</span>
                        <span style={{ color: "var(--accent)", fontWeight: 500 }}>
                          {DRIVE_TYPE_OPTIONS.find((o) => o.id === currentDriveType)?.shortLabel ??
                            currentDriveType}
                        </span>
                      </label>
                      <select
                        id="dp-drive-control-28"
                        value={currentDriveType}
                        onChange={(e) => {
                          const nextVal = e.target.value as DriveType;
                          if (nextVal === currentDriveType) return;
                          const prevLbl =
                            DRIVE_TYPE_OPTIONS.find((o) => o.id === currentDriveType)?.shortLabel ??
                            currentDriveType;
                          const nextLbl =
                            DRIVE_TYPE_OPTIONS.find((o) => o.id === nextVal)?.shortLabel ?? nextVal;
                          update(
                            (d) => {
                              d.kinematics.drive_type = nextVal;
                              if (
                                nextVal !== "open_loop_stepper" &&
                                d.kinematics.servo_vel_bw_hz == null
                              ) {
                                d.kinematics.servo_vel_bw_hz = nextVal === "foc_servo" ? 450 : 120;
                              }
                            },
                            `Drive Control: ${prevLbl} → ${nextLbl}`
                          );
                        }}
                      >
                        {DRIVE_TYPE_OPTIONS.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </div>

                    {!isOpenLoopDrive && (
                      <>
                        <div className="field-grid-2">
                          <div className="field-row">
                            <label htmlFor="dp-vel-bw-hz-30">Vel BW (Hz)</label>
                            <input
                              id="dp-vel-bw-hz-30"
                              type="number"
                              min={20}
                              max={500}
                              step={10}
                              value={currentServoVelBw}
                              onChange={(e) =>
                                updatePositiveNum(
                                  e.target.value,
                                  (d, v) => {
                                    d.kinematics.servo_vel_bw_hz = Math.max(20, Math.min(500, v));
                                  },
                                  (v) =>
                                    `Servo Vel BW: ${Math.round(currentServoVelBw)} Hz → ${Math.round(v)} Hz`
                                )
                              }
                            />
                          </div>
                          <div className="field-row">
                            <label
                              htmlFor="dp-pos-bw-hz-35"
                              title="Servo position-loop bandwidth (5–150 Hz). An assumption until measured on the machine. Kalico simulation, four-motor Monolith with feedforward, usable acceleration at a 100 µm corner error (SMOOTH_MZV / SMOOTH_FLATNESS_ZVD): 25 Hz 21,000 / 62,500 mm/s²; 50 Hz 42,500 / 42,500; 100 Hz 70,000 / 24,500."
                            >
                              Position Loop BW (Hz)
                            </label>
                            <input
                              id="dp-pos-bw-hz-35"
                              type="number"
                              min={5}
                              max={150}
                              step={5}
                              value={currentServoPosBw}
                              onChange={(e) =>
                                updatePositiveNum(
                                  e.target.value,
                                  (d, v) => {
                                    d.kinematics.servo_pos_bw_hz = Math.max(5, Math.min(150, v));
                                  },
                                  (v) =>
                                    `Servo Pos BW: ${Math.round(currentServoPosBw)} Hz → ${Math.round(Math.max(5, Math.min(150, v)))} Hz`
                                )
                              }
                            />
                          </div>
                        </div>
                        {currentDriveType === "foc_servo" && (
                          <label
                            className={`beta-toggle-row ${currentServoVelIntegrator ? "active" : ""}`}
                            title="Opt-in TMC4671 SIMC velocity-loop integrator (PID_VELOCITY_I, corner omega_v / 4). Off by default to match Kalico FIL and AWD Follower position_equalizer sync; enabling models Type-3 lower gain margin and corner anti-resonance phase-margin erosion."
                          >
                            <input
                              type="checkbox"
                              checked={currentServoVelIntegrator}
                              onChange={(e) => {
                                const on = e.target.checked;
                                update(
                                  (d) => {
                                    d.kinematics.servo_vel_integrator = on;
                                  },
                                  `FOC Velocity Integrator: ${currentServoVelIntegrator ? "On" : "Off"} → ${on ? "On" : "Off"}`
                                );
                              }}
                            />
                            <span className="beta-toggle-body">
                              <span className="beta-toggle-title">
                                SIMC Velocity Integrator (PID_VELOCITY_I)
                              </span>
                              <span className="beta-toggle-desc">
                                Models TMC4671 velocity integral lag (off for AWD Follower sync)
                              </span>
                            </span>
                          </label>
                        )}
                        {showHints && (
                          <div className="hint-line">
                            Position-loop bandwidth dominates FOC usable accel; measure on the
                            machine. Recommended accel is the shaper budget (excludes servo tracking
                            error).
                          </div>
                        )}
                      </>
                    )}
                  </div>

                  {/* 1. Built Kalico Software */}
                  <div className="sub-block">
                    <div className="sub-block-title">
                      <span>Kalico Software</span>
                      <span className="sub-block-tag ok">Built</span>
                    </div>
                  </div>

                  <div className="beta-subcard">
                    <label
                      className={`beta-toggle-row ${currentBeltFreqMap ? "active" : ""}`}
                      title="Kalico [belt_frequency_map]: measures belt frequency across the bed so smooth_flatness cancels belt stretch in every corner. Requires toolhead IMU (ADXL345 / LIS2DW); works on open-loop or FOC."
                    >
                      <div className="beta-toggle-main">
                        <span className="beta-toggle-head">
                          <span>Belt-Frequency Map</span>
                          <span className="beta-pill">
                            {currentBeltFreqMap ? `±${currentMapResidualPct.toFixed(1)}%` : "f(x, y)"}
                          </span>
                        </span>
                        <span className="beta-toggle-desc">
                          Compensates belt stretch across the bed instead of one worst-case corner.
                        </span>
                        {showHints && (
                          <span className="beta-req-line">
                            <strong>Requires:</strong> Toolhead IMU · Kalico{" "}
                            <code>[belt_frequency_map]</code>
                          </span>
                        )}
                      </div>
                      <input
                        type="checkbox"
                        checked={currentBeltFreqMap}
                        onChange={(e) => {
                          const checked = e.target.checked;
                          update(
                            (d) => {
                              d.kinematics.belt_freq_map = checked;
                            },
                            `Belt-Frequency Map: ${currentBeltFreqMap ? "On" : "Off"} → ${checked ? "On" : "Off"}`
                          );
                        }}
                      />
                    </label>

                    {!isOpenLoopDrive && (
                      <>
                        <div className="field-row">
                          <label
                            htmlFor="dp-kalico-ff-source"
                            title="Internal MCU feedforward lags stretch-compensating kernels (0.8× of MZV). Host Table pre-computes look-ahead two-mass feedforward so FOC tracks sharp commands (requires TMC4671 / FOC + motor encoders)."
                          >
                            <span>FOC Feedforward</span>
                            <span className="beta-pill muted">
                              {currentFfSource === "host_table" ? "Tracks comp" : "0.8× cap"}
                            </span>
                          </label>
                          <select
                            id="dp-kalico-ff-source"
                            value={currentFfSource}
                            onChange={(e) => {
                              const next = e.target.value as FocFeedforwardSource;
                              if (next === currentFfSource) return;
                              update((d) => {
                                d.kinematics.foc_ff_source = next;
                              }, `FOC Feedforward: ${FF_SOURCE_LABELS[currentFfSource]} → ${FF_SOURCE_LABELS[next]}`);
                            }}
                          >
                            {(Object.keys(FF_SOURCE_LABELS) as FocFeedforwardSource[]).map((id) => (
                              <option key={id} value={id}>
                                {FF_SOURCE_LABELS[id]}
                              </option>
                            ))}
                          </select>
                        </div>

                        {driveMode === "awd" && (
                          <>
                            <div className="field-row">
                              <label
                                htmlFor="dp-awd-sync-mode"
                                title="Shares torque cleanly between front & rear AWD motors without belt fighting (use 1.5–2.5 Hz equalizer BW). Requires 4-motor AWD FOC (Dual Ouroboros)."
                              >
                                <span>AWD FOC Sync Mode</span>
                                <span className="beta-pill muted">
                                  {currentAwdSync === "position_equalizer"
                                    ? `${awdEqBwDraft.toFixed(1)} Hz`
                                    : AWD_SYNC_OPTIONS.find((o) => o.id === currentAwdSync)?.shortLabel ??
                                      currentAwdSync}
                                </span>
                              </label>
                              <select
                                id="dp-awd-sync-mode"
                                value={currentAwdSync}
                                onChange={(e) => {
                                  const nextVal = e.target.value as AwdSyncMode;
                                  if (nextVal === currentAwdSync) return;
                                  update(
                                    (d) => {
                                      d.kinematics.awd_sync_mode = nextVal;
                                      if (
                                        nextVal === "position_equalizer" &&
                                        d.kinematics.awd_equalizer_bw_hz == null
                                      ) {
                                        d.kinematics.awd_equalizer_bw_hz = 2.0;
                                      }
                                    },
                                    `AWD Sync: ${AWD_SYNC_LABELS[currentAwdSync] ?? currentAwdSync} → ${AWD_SYNC_LABELS[nextVal] ?? nextVal}`
                                  );
                                }}
                              >
                                {AWD_SYNC_OPTIONS.map((opt) => (
                                  <option key={opt.id} value={opt.id}>
                                    {opt.label}
                                  </option>
                                ))}
                              </select>
                            </div>

                            {currentAwdSync === "position_equalizer" && (
                              <div className="slider-row">
                                <label htmlFor="dp-equalizer-bw-hz-31">
                                  <span>Equalizer BW (Hz)</span>
                                  <span className="beta-pill muted">{awdEqBwDraft.toFixed(1)} Hz</span>
                                </label>
                                <input
                                  id="dp-equalizer-bw-hz-31"
                                  type="range"
                                  min={0.5}
                                  max={15.0}
                                  step={0.5}
                                  value={awdEqBwDraft}
                                  onChange={(e) => handleAwdEqBwSliderChange(Number(e.target.value))}
                                  onMouseUp={() => commitAwdEqBw(awdEqBwDraft)}
                                  onTouchEnd={() => commitAwdEqBw(awdEqBwDraft)}
                                />
                              </div>
                            )}
                          </>
                        )}
                      </>
                    )}
                  </div>

                  {/* 2. Bolt-On Belt-Counter Hardware (collapsible) */}
                  <details className="beta-advanced-details" open={activeBoltOnCount > 0}>
                    <summary>
                      <span>
                        Bolt-On Belt-Counter Hardware
                        {activeBoltOnCount > 0 ? ` · ${activeBoltOnCount} fitted` : ""}
                      </span>
                    </summary>
                    <div className="beta-advanced-body">
                      <label
                        className={`beta-toggle-row ${(isAwdFocDrive ? currentAwdDiffTelem : currentSmartIdler) ? "active" : ""}`}
                        title={
                          isAwdFocDrive
                            ? "Software-only differential encoder & Iq torque-share telemetry on 4-motor AWD FOC ($0 hardware, 0% assumed map-residual credit until hardware logs establish a measured residual)."
                            : "Opposite-end magnetic encoder on frame toothed idlers for live belt-stretch & creep tracking (2× MT6825/AS5048A pods + 20T rotating shafts, ~$24; exploratory ≤±1.5% map cap)."
                        }
                      >
                        <div className="beta-toggle-main">
                          <span className="beta-toggle-head">
                            <span>
                              {isAwdFocDrive
                                ? "AWD Diff Encoder / Iq Telemetry"
                                : "Smart Idler Encoder Pod"}
                            </span>
                            <span className="beta-pill">
                              {isAwdFocDrive ? "$0 SW" : "≤±1.5% map"}
                            </span>
                          </span>
                          <span className="beta-toggle-desc">
                            {isAwdFocDrive
                              ? "Monitors inter-motor span & front/rear Iq torque share (0% assumed map credit)."
                              : "Tracks opposite-end belt stretch & creep on frame idlers (0 g moving mass)."}
                          </span>
                          {showHints && (
                            <span className="beta-req-line">
                              <strong>Requires:</strong>{" "}
                              {isAwdFocDrive
                                ? "Streamed TMC4671 Iq capture + existing 4 motor encoders ($0)"
                                : "2× MT6825/AS5048A pods + 20T rotating shafts (~$24)"}
                            </span>
                          )}
                        </div>
                        <input
                          type="checkbox"
                          checked={isAwdFocDrive ? currentAwdDiffTelem : currentSmartIdler}
                          onChange={(e) => {
                            const checked = e.target.checked;
                            update(
                              (d) => {
                                if (isAwdFocDrive) {
                                  d.gantry.awd_diff_encoder_telemetry = checked;
                                } else {
                                  d.gantry.smart_idler_encoder = checked;
                                  if (checked) {
                                    d.kinematics.belt_freq_map = true;
                                  }
                                }
                              },
                              `${isAwdFocDrive ? "AWD Differential Encoder / Iq Telemetry" : "Smart Idler Encoder Pod"}: ${(isAwdFocDrive ? currentAwdDiffTelem : currentSmartIdler) ? "On" : "Off"} → ${checked ? "On" : "Off"}`
                            );
                          }}
                        />
                      </label>

                      <label
                        className={`beta-toggle-row ${currentLoadCell ? "active" : ""}`}
                        title="Strain-gauge front idler tensioners (2× 10 kg strain gauges + HX711/ADS1220, ~$18) for live Newton readout, ≤1% A/B tension equalization, and thermal/creep drift tracking (≤±2.0% map error)."
                      >
                        <div className="beta-toggle-main">
                          <span className="beta-toggle-head">
                            <span>Load-Cell Belt Tensioner</span>
                            <span className="beta-pill">≤1% A/B</span>
                          </span>
                          <span className="beta-toggle-desc">
                            Equalizes A/B tension (kills split peaks) &amp; tracks thermal/creep drift.
                          </span>
                          {showHints && (
                            <span className="beta-req-line">
                              <strong>Requires:</strong> 2× 10 kg strain gauges + HX711/ADS1220 (~$18)
                            </span>
                          )}
                        </div>
                        <input
                          type="checkbox"
                          checked={currentLoadCell}
                          onChange={(e) => {
                            const checked = e.target.checked;
                            update(
                              (d) => {
                                d.gantry.load_cell_tensioner = checked;
                              },
                              `Load-Cell Belt Tensioner: ${currentLoadCell ? "On" : "Off"} → ${checked ? "On" : "Off"}`
                            );
                          }}
                        />
                      </label>

                      <label
                        className={`beta-toggle-row ${currentLinearEnc ? "active" : ""}`}
                        title="Non-contact 1–5 µm magnetic/optical linear scales on X & Y rails (~$140, +20 g readhead/axis); keep motor rotary encoders for FOC commutation."
                      >
                        <div className="beta-toggle-main">
                          <span className="beta-toggle-head">
                            <span>Linear Axis Encoders (1–5 µm)</span>
                            <span className="beta-pill">
                              {spec.architecture === "box_cartesian" || spec.architecture === "cartesian_bedslinger"
                                ? "≤±1.2%"
                                : "≤±2.0% cal"}
                            </span>
                          </span>
                          <span className="beta-toggle-desc">
                            {spec.architecture === "box_cartesian" || spec.architecture === "cartesian_bedslinger"
                              ? "Dual-loop outer trim on Cartesian FOC (+20 g/axis)."
                              : "True carriage telemetry & calibration on CoreXY (+20 g/axis)."}
                          </span>
                          {showHints && (
                            <span className="beta-req-line">
                              <strong>Requires:</strong> 2× linear scales + readheads (~$140)
                            </span>
                          )}
                        </div>
                        <input
                          type="checkbox"
                          checked={currentLinearEnc}
                          onChange={(e) => {
                            const checked = e.target.checked;
                            update(
                              (d) => {
                                d.gantry.linear_axis_encoders = checked;
                                if (checked) {
                                  d.kinematics.belt_freq_map = true;
                                }
                              },
                              `Linear Axis Encoders: ${currentLinearEnc ? "On" : "Off"} → ${checked ? "On" : "Off"}`
                            );
                          }}
                        />
                      </label>

                      <div className="field-grid-2">
                        <div className="field-row">
                          <label
                            htmlFor="dp-toolhead-tmd-mass"
                            title="Bolt-on Den Hartog Tuned Mass Damper (20–45 g brass/tungsten slug + TPU flexure, ~$8). Adds mass to carriage while damping the target resonance."
                          >
                            TMD Mass (g)
                          </label>
                          <input
                            id="dp-toolhead-tmd-mass"
                            type="number"
                            min={0}
                            max={120}
                            step={5}
                            value={currentTmdMassG}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (!Number.isFinite(v) || v < 0 || v > 120 || v === currentTmdMassG) return;
                              update((d) => {
                                d.toolhead.tmd_mass_g = v;
                              }, `Bolt-On TMD Mass: ${currentTmdMassG} g → ${v} g`);
                            }}
                          />
                        </div>
                        <div className="field-row">
                          <label
                            htmlFor="dp-toolhead-tmd-target"
                            title="Primary Belt Mode: damps main belt ringing. 2nd Mode: attenuates secondary toolhead pitch whip to unlock Kalico stretch compensation."
                          >
                            TMD Target
                          </label>
                          <select
                            id="dp-toolhead-tmd-target"
                            disabled={currentTmdMassG <= 0}
                            value={currentTmdTarget}
                            onChange={(e) => {
                              const next = e.target.value as "belt_mode" | "second_mode";
                              if (next === currentTmdTarget) return;
                              update((d) => {
                                d.toolhead.tmd_target = next;
                              }, `Bolt-On TMD Target: ${currentTmdTarget} → ${next}`);
                            }}
                          >
                            <option value="belt_mode">Primary Belt Mode</option>
                            <option value="second_mode">2nd Mode (Pitch Whip)</option>
                          </select>
                        </div>
                      </div>
                    </div>
                  </details>

                  {/* 3. Advanced Kalico & FOC Tuning (collapsed by default) */}
                  <details className="beta-advanced-details">
                    <summary>
                      <span>Advanced Kalico &amp; FOC Tuning</span>
                    </summary>
                    <div className="beta-advanced-body">
                      <div className="field-grid-2">
                        <div className="field-row">
                          <label
                            htmlFor="dp-kalico-map-error"
                            title="Manual map residual error (±%). Smart Idler (≤1.5%), Load-Cell (≤2.0%), and Linear Encoders (≤1.2% Cartesian) cap this automatically."
                          >
                            Map Error (±%)
                          </label>
                          <input
                            id="dp-kalico-map-error"
                            type="number"
                            min={0}
                            max={50}
                            step={0.5}
                            disabled={!currentBeltFreqMap}
                            value={currentMapResidualPct}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (!Number.isFinite(v) || v < 0 || v > 50 || v === currentMapResidualPct) return;
                              update((d) => {
                                d.kinematics.belt_freq_map_residual_spread_pct = v;
                              }, `Belt Map Error: ±${currentMapResidualPct}% → ±${v}%`);
                            }}
                          />
                        </div>
                        <div className="field-row">
                          <label
                            htmlFor="dp-kalico-bed-spread"
                            title="Unmapped bed frequency spread (±%) when Bed Spread Source is Fixed or Larger."
                          >
                            Bed Spread (±%)
                          </label>
                          <input
                            id="dp-kalico-bed-spread"
                            type="number"
                            min={0}
                            max={50}
                            step={0.1}
                            disabled={currentBedSpreadSource === "workspace" || currentBedSpreadSource === "belt_span"}
                            value={currentBedSpreadPct}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (!Number.isFinite(v) || v < 0 || v > 50 || v === currentBedSpreadPct) return;
                              update((d) => {
                                d.kinematics.belt_freq_bed_spread_pct = v;
                              }, `Bed Belt-Frequency Spread: ±${currentBedSpreadPct}% → ±${v}%`);
                            }}
                          />
                        </div>
                      </div>

                      <div className="field-row">
                        <label htmlFor="dp-kalico-bed-spread-source">Bed Spread Source</label>
                        <select
                          id="dp-kalico-bed-spread-source"
                          value={currentBedSpreadSource}
                          onChange={(e) => {
                            const next = e.target.value as BeltFreqBedSpreadSource;
                            if (next === currentBedSpreadSource) return;
                            update((d) => {
                              d.kinematics.belt_freq_bed_spread = next;
                            }, `Bed Spread Source: ${BED_SPREAD_LABELS[currentBedSpreadSource]} → ${BED_SPREAD_LABELS[next]}`);
                          }}
                        >
                          {(Object.keys(BED_SPREAD_LABELS) as BeltFreqBedSpreadSource[]).map((id) => (
                            <option key={id} value={id}>
                              {BED_SPREAD_LABELS[id]}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="field-grid-2">
                        <div className="field-row">
                          <label
                            htmlFor="dp-kalico-window"
                            title="smooth_flatness smoothing window in belt periods (0.30–1.50). Blank = Auto scan."
                          >
                            Window (periods)
                          </label>
                          <input
                            id="dp-kalico-window"
                            type="number"
                            min={0.3}
                            max={1.5}
                            step={0.05}
                            placeholder="Auto"
                            value={currentWindow === "auto" ? "" : currentWindow}
                            onChange={(e) => {
                              const raw = e.target.value.trim();
                              const next: number | "auto" = raw === "" ? "auto" : Number(raw);
                              if (next !== "auto" && (!Number.isFinite(next) || next < 0.3 || next > 1.5)) return;
                              if (next === currentWindow) return;
                              update((d) => {
                                d.kinematics.smoother_window_belt_periods = next;
                              }, `Smoothing Window: ${currentWindow === "auto" ? "Auto" : currentWindow} → ${next === "auto" ? "Auto" : next}`);
                            }}
                          />
                        </div>
                        <div className="field-row">
                          <label
                            htmlFor="dp-kalico-max-motor-accel"
                            title="Max motor accel multiple a stretch-comp window may request (1.17× at 0.70 periods, 2.0× at 0.55)."
                          >
                            Max Motor Accel (×)
                          </label>
                          <input
                            id="dp-kalico-max-motor-accel"
                            type="number"
                            min={1}
                            max={10}
                            step={0.1}
                            value={currentMaxMotorAccel}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (!Number.isFinite(v) || v < 1 || v > 10 || v === currentMaxMotorAccel) return;
                              update((d) => {
                                d.kinematics.smoother_max_motor_accel_factor = v;
                              }, `Max Motor Accel: ${currentMaxMotorAccel}× → ${v}×`);
                            }}
                          />
                        </div>
                      </div>

                      {!isOpenLoopDrive && (
                        <>
                          <div className="field-row">
                            <label
                              htmlFor="dp-notch-freq-hz-32"
                              title="TMC4671 BIQUAD_T velocity-loop stability notch (does not raise shaper accel). Leave blank for Off."
                            >
                              <span>TMC4671 Notch Freq (Hz)</span>
                              {notchDraft.trim() !== "" ? (
                                <span className={`beta-pill ${notchPhaseMetrics.maxLagDeg <= 45 ? "ok" : "warn"}`}>
                                  Lag -{Math.round(notchPhaseMetrics.maxLagDeg)}°
                                </span>
                              ) : (
                                <span className="beta-pill muted">Off</span>
                              )}
                            </label>
                            <input
                              id="dp-notch-freq-hz-32"
                              type="number"
                              min={20}
                              max={500}
                              step={5}
                              placeholder="Off (e.g. 120)"
                              value={notchDraft}
                              onChange={(e) => {
                                const raw = e.target.value;
                                setNotchDraft(raw);
                                if (raw.trim() === "") {
                                  commitNotchFilter("");
                                }
                              }}
                              onBlur={() => commitNotchFilter(notchDraft)}
                              onKeyDown={(e) => {
                                if (e.key === "Enter") {
                                  commitNotchFilter(notchDraft);
                                }
                              }}
                            />
                          </div>

                          {notchDraft.trim() !== "" && (
                            <div className="field-grid-2">
                              <div className="slider-row">
                                <label htmlFor="dp-depth-db-33">
                                  <span>Notch Depth (dB)</span>
                                  <span className="beta-pill muted">{notchDepthDraft.toFixed(1)} dB</span>
                                </label>
                                <input
                                  id="dp-depth-db-33"
                                  type="range"
                                  min={3}
                                  max={24}
                                  step={0.5}
                                  value={Math.min(24, Math.max(3, notchDepthDraft))}
                                  onChange={(e) => handleNotchDepthSliderChange(Number(e.target.value))}
                                  onMouseUp={() => commitNotchDepth(notchDepthDraft)}
                                  onTouchEnd={() => commitNotchDepth(notchDepthDraft)}
                                />
                              </div>
                              <div className="slider-row">
                                <label htmlFor="dp-notch-q-34">
                                  <span>Notch Q</span>
                                  <span className="beta-pill muted">{notchQDraft.toFixed(2)}</span>
                                </label>
                                <input
                                  id="dp-notch-q-34"
                                  type="range"
                                  min={0.8}
                                  max={5.0}
                                  step={0.05}
                                  value={Math.min(5.0, Math.max(0.8, notchQDraft))}
                                  onChange={(e) => handleNotchQSliderChange(Number(e.target.value))}
                                  onMouseUp={() => commitNotchQ(notchQDraft)}
                                  onTouchEnd={() => commitNotchQ(notchQDraft)}
                                />
                              </div>
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  </details>

                  {/* 4. Exploratory What-If Firmware (Engineer mode, or visible if already active) */}
                  {(advancedMode || activeWhatIfCount > 0) && (
                    <details className="beta-advanced-details" open={activeWhatIfCount > 0}>
                      <summary>
                        <span>
                          Exploratory Firmware (Not Built Yet)
                          {activeWhatIfCount > 0 ? ` · ${activeWhatIfCount} on` : ""}
                        </span>
                      </summary>
                      <div className="beta-advanced-body">
                        <label
                          className={`beta-toggle-row ${currentPinRotor ? "active" : ""} ${
                            isOpenLoopDrive ? "foc-inactive" : ""
                          }`}
                          title="Not built in firmware. Planned-trajectory torque feedforward cancelling motor rotor recoil against belt tension (requires custom Kalico firmware + FOC + encoders)."
                        >
                          <div className="beta-toggle-main">
                            <span className="beta-toggle-head">
                              <span>Pin-Rotor Recoil FF</span>
                              <span className="beta-pill warn" title={NOT_BUILT_TITLE}>
                                Not built
                              </span>
                            </span>
                            <span className="beta-toggle-desc">
                              Cancels half of motor compliance (×2.0 motor stiffness).
                            </span>
                          </div>
                          <input
                            type="checkbox"
                            checked={currentPinRotor}
                            onChange={(e) => {
                              const checked = e.target.checked;
                              update(
                                (d) => {
                                  d.kinematics.pin_rotor_ff = checked;
                                },
                                `Pin-Rotor FF (0x65): ${currentPinRotor ? "On" : "Off"} → ${checked ? "On" : "Off"}`
                              );
                            }}
                          />
                        </label>

                        <label
                          className={`beta-toggle-row ${currentLpv ? "active" : ""}`}
                          title="Not built in firmware. Schedules smoother frequency across a 3×3 bed map (requires custom Kalico firmware + toolhead IMU bed sweep)."
                        >
                          <div className="beta-toggle-main">
                            <span className="beta-toggle-head">
                              <span>LPV 3×3 Bed Scheduling</span>
                              <span className="beta-pill warn" title={NOT_BUILT_TITLE}>
                                Not built
                              </span>
                            </span>
                            <span className="beta-toggle-desc">
                              Retunes smoother frequency continuously across the bed.
                            </span>
                          </div>
                          <input
                            type="checkbox"
                            checked={currentLpv}
                            onChange={(e) => {
                              const checked = e.target.checked;
                              update(
                                (d) => {
                                  d.kinematics.lpv_workspace_scheduling = checked;
                                },
                                `LPV 3×3 Scheduling: ${currentLpv ? "On" : "Off"} → ${checked ? "On" : "Off"}`
                              );
                            }}
                          />
                        </label>

                        <label
                          className={`beta-toggle-row ${currentImuDamping ? "active" : ""} ${
                            isOpenLoopDrive ? "foc-inactive" : ""
                          }`}
                          title="Not built in firmware. High-rate 4 kHz SPI ICM-42688-P toolhead IMU skyhook damping (+0.07 ζ on primary drive mode)."
                        >
                          <div className="beta-toggle-main">
                            <span className="beta-toggle-head">
                              <span>4 kHz Toolhead IMU Damping</span>
                              <span className="beta-pill warn" title={NOT_BUILT_TITLE}>
                                Not built
                              </span>
                            </span>
                            <span className="beta-toggle-desc">
                              Feeds toolhead IMU velocity into FOC torque (+0.07 ζ belt damping).
                            </span>
                          </div>
                          <input
                            type="checkbox"
                            checked={currentImuDamping}
                            onChange={(e) => {
                              const checked = e.target.checked;
                              update(
                                (d) => {
                                  d.kinematics.toolhead_imu_active_damping = checked;
                                },
                                `Toolhead IMU Damping: ${currentImuDamping ? "On" : "Off"} → ${checked ? "On" : "Off"}`
                              );
                            }}
                          />
                        </label>

                        <label
                          className={`beta-toggle-row ${currentModeSpaceFf ? "active" : ""} ${
                            isOpenLoopDrive ? "foc-inactive" : ""
                          }`}
                          title="Not built in firmware. CoreXY diagonal inertia and pulling/pushing belt-span feedforward (improves ballbar circularity, not shaper accel)."
                        >
                          <div className="beta-toggle-main">
                            <span className="beta-toggle-head">
                              <span>Mode-Space CoreXY Torque FF</span>
                              <span className="beta-pill warn" title={NOT_BUILT_TITLE}>
                                Not built
                              </span>
                            </span>
                            <span className="beta-toggle-desc">
                              Compensates CoreXY diagonal inertia &amp; pulling/pushing asymmetry.
                            </span>
                          </div>
                          <input
                            type="checkbox"
                            checked={currentModeSpaceFf}
                            onChange={(e) => {
                              const checked = e.target.checked;
                              update(
                                (d) => {
                                  d.kinematics.mode_space_torque_ff = checked;
                                },
                                `Mode-Space Torque FF: ${currentModeSpaceFf ? "On" : "Off"} → ${checked ? "On" : "Off"}`
                              );
                            }}
                          />
                        </label>
                      </div>
                    </details>
                  )}
                </div>
              </details>
            </div>

  );
};

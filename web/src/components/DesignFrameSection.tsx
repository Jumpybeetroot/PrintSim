import React, { useEffect, useRef, useState } from "react";
import {
  ARCH_LABELS,
  BRACING_LABELS,
  CHAMBER_HEATER_LABELS,
  FRONT_BRACE_LABELS,
  TOP_BRACE_LABELS,
  Z_DRIVE_LABELS,
  normalizeBracingType,
} from "../constants/printerLabels";
import {
  BenchSurfaceType,
  CatalogResponse,
  ChamberHeaterType,
  CornerJointType,
  ExtrusionFillingInfo,
  ExtrusionFillingType,
  FrameBallastLocationType,
  FrameFeetType,
  FrontBraceType,
  PanelSpacerMode,
  PrinterSpecData,
  ProfileItem,
  SimulationResponse,
  SuspensionLineType,
  TopBraceType,
} from "../types";
import {
  ModelOverrideControl,
  PresetAffectsStrip,
  clearModelOverrideGroup,
} from "./ModelOverrideControl";
import { syncZArchitectureDefaults } from "../utils/kitPresets";

interface FrameSizePreset {
  id: string;
  label: string;
  frame: [number, number, number];
  build: [number, number, number];
  bed: [number, number];
}

// Real Voron 2.4 R2 (flying gantry) outer edge-to-edge 2020 frame dimensions:
// 250 -> 410×410×430 (370 horiz / 430 vert), 300 -> 460×460×480 (420 / 480),
// 350 -> 510×510×530 (470 / 530), 400 -> 560×560×580 (520 / 580).
const COREXY_V24_FRAME_SIZE_PRESETS: FrameSizePreset[] = [
  { id: "250", label: "250 mm", frame: [410, 410, 430], build: [250, 250, 250], bed: [250, 250] },
  { id: "300", label: "300 mm", frame: [460, 460, 480], build: [300, 300, 300], bed: [300, 300] },
  { id: "350", label: "350 mm", frame: [510, 510, 530], build: [350, 350, 350], bed: [350, 350] },
  { id: "400", label: "400 mm", frame: [560, 560, 580], build: [400, 400, 400], bed: [400, 400] },
];

// Real Voron Trident (fixed gantry) outer edge-to-edge 2020 frame dimensions,
// plus Monolith Zero (120×120×120 build on 230×230×300 1515 frame):
// 250/300/350 share 500 mm verticals (250 mm Z travel); 400 scales to 550 mm (300 mm Z).
const COREXY_TRIDENT_FRAME_SIZE_PRESETS: FrameSizePreset[] = [
  { id: "120", label: "Zero 120", frame: [230, 230, 300], build: [120, 120, 120], bed: [120, 120] },
  { id: "250", label: "250 mm", frame: [410, 410, 500], build: [250, 250, 250], bed: [250, 250] },
  { id: "300", label: "300 mm", frame: [460, 460, 500], build: [300, 300, 250], bed: [300, 300] },
  { id: "350", label: "350 mm", frame: [510, 510, 500], build: [350, 350, 250], bed: [350, 350] },
  { id: "400", label: "400 mm", frame: [560, 560, 550], build: [400, 400, 300], bed: [400, 400] },
];

const BEDSLINGER_FRAME_SIZE_PRESETS: FrameSizePreset[] = [
  { id: "250", label: "250 mm", frame: [400, 420, 460], build: [250, 250, 260], bed: [250, 250] },
  { id: "300", label: "300 mm", frame: [450, 470, 500], build: [300, 300, 300], bed: [300, 300] },
  { id: "350", label: "350 mm", frame: [500, 520, 550], build: [350, 350, 350], bed: [350, 350] },
  { id: "400", label: "400 mm", frame: [550, 570, 600], build: [400, 400, 400], bed: [400, 400] },
];

function inferProfileOuterDimsMm(profileId: string, profiles: ProfileItem[]): [number, number] {
  const found = profiles.find((p) => p.id === profileId);
  if (
    found &&
    Number.isFinite(found.width_m) &&
    found.width_m > 0 &&
    Number.isFinite(found.height_m) &&
    found.height_m > 0
  ) {
    return [Math.round(found.width_m * 1000), Math.round(found.height_m * 1000)];
  }
  if (profileId.includes("4040")) return [40, 40];
  if (profileId.includes("3030")) return [30, 30];
  if (profileId.includes("2040")) return [20, 40];
  if (profileId.includes("2020")) return [20, 20];
  if (profileId.includes("1515")) return [15, 15];
  return [20, 20];
}

function shortProfileCode(profileId: string, profileLabelFn: (id: string) => string): string {
  if (profileId === "extrusion_1515") return "1515";
  if (profileId.startsWith("extrusion_")) {
    return profileId.replace(/^extrusion_/, "");
  }
  return profileLabelFn(profileId).split(" ")[0] || profileId;
}

const FALLBACK_EXTRUSION_FILLINGS: ExtrusionFillingInfo[] = [
  {
    id: "none",
    name: "Hollow (Unfilled)",
    short_name: "Hollow",
    density_kg_m3: 0,
    youngs_modulus_pa: 0,
    bonded: false,
    damping_boost: 0,
    cost_per_kg_usd: 0,
    color_hex: "#94a3b8",
    notes: "Standard hollow aluminum extrusion (low structural damping)",
  },
  {
    id: "pu_foam",
    name: "Expanding PU Acoustic Foam",
    short_name: "PU Foam",
    density_kg_m3: 45,
    youngs_modulus_pa: 0.02e9,
    bonded: false,
    damping_boost: 0.01,
    cost_per_kg_usd: 18,
    color_hex: "#fde68a",
    notes: "Ultra-light acoustic deadening; negligible added mass or stiffness",
  },
  {
    id: "silica_sand",
    name: "Kiln-Dried Silica Sand",
    short_name: "Silica Sand",
    density_kg_m3: 1550,
    youngs_modulus_pa: 0,
    bonded: false,
    damping_boost: 0.028,
    cost_per_kg_usd: 1.5,
    color_hex: "#d6b88d",
    notes: "Low-cost granular Coulomb friction damping; zero bonded bending stiffness",
  },
  {
    id: "lead_shot",
    name: "Fine Lead Shot (#8–#9)",
    short_name: "Lead Shot",
    density_kg_m3: 6800,
    youngs_modulus_pa: 0,
    bonded: false,
    damping_boost: 0.042,
    cost_per_kg_usd: 11,
    color_hex: "#475569",
    notes: "Maximum granular impact damping & base inertia; heavy mass lowers raw Hz",
  },
  {
    id: "epoxy_granite",
    name: "Epoxy Granite (85% Quartz + Epoxy)",
    short_name: "Epoxy Granite",
    density_kg_m3: 2250,
    youngs_modulus_pa: 30e9,
    bonded: true,
    damping_boost: 0.036,
    cost_per_kg_usd: 9.5,
    color_hex: "#64748b",
    notes: "Mineral casting bonds to cavity walls: +10-16% bending stiffness & strong resin damping",
  },
  {
    id: "uhpc_grout",
    name: "Non-Shrink UHPC / CSA Grout",
    short_name: "UHPC Grout",
    density_kg_m3: 2350,
    youngs_modulus_pa: 40e9,
    bonded: true,
    damping_boost: 0.03,
    cost_per_kg_usd: 4.5,
    color_hex: "#9ca3af",
    notes: "High-modulus bonded cementitious grout: highest core EI boost + solid damping",
  },
];

const PANEL_MATERIALS: Array<{ id: string; label: string; shortLabel: string }> = [
  { id: "acrylic_pmma", label: "Cast Acrylic (PMMA)", shortLabel: "Acrylic" },
  { id: "polycarbonate", label: "Polycarbonate (PC)", shortLabel: "Polycarbonate" },
  { id: "acm_dibond", label: "ACM / Dibond", shortLabel: "ACM / Dibond" },
  { id: "aluminum_5052_sheet", label: "Aluminum 5052 Sheet", shortLabel: "Aluminum 5052" },
  { id: "carbon_fiber_plate", label: "Carbon Fiber 3K Sheet", shortLabel: "Carbon Fiber 3K" },
];

const FRAME_EXTRUSION_IDS = new Set([
  "extrusion_1515",
  "extrusion_2020",
  "extrusion_2040",
  "extrusion_3030",
  "extrusion_4040",
  "extrusion_3060",
]);

const FRAME_TUBE_IDS = new Set([
  "al_tube_20x20x2",
  "al_tube_30x30x3",
  "steel_tube_25x25x2",
]);

const FRAME_MATERIAL_IDS = new Set([
  "aluminum_6063_t5",
  "aluminum_6061_t6",
  "aluminum_7075_t6",
  "steel_4140",
  "stainless_304",
  "titanium_grade5",
]);

const PANEL_MOUNTING_SHORT: Record<string, string> = {
  none: "Open",
  clip_enclosure: "Clip-In",
  bolted_structural: "Bolted Structural",
};

const PANEL_SPACER_MODE_SHORT: Record<PanelSpacerMode, string> = {
  none: "Flush",
  soft_gasket: "Soft Gasket",
  continuous_strip: "Stiff Strip",
  bolt_standoffs: "Bolt Standoffs",
};

const PANEL_GASKET_MATERIALS: Array<{
  id: string;
  label: string;
  shortLabel: string;
  maxCompPct: number;
}> = [
  { id: "epdm_foam_gasket", label: "Closed-Cell EPDM Foam", shortLabel: "EPDM Foam", maxCompPct: 65 },
  { id: "pu_foam_gasket", label: "PU Foam Tape", shortLabel: "PU Foam", maxCompPct: 75 },
  { id: "silicone_gasket", label: "Solid Silicone (60A)", shortLabel: "Silicone 60A", maxCompPct: 35 },
  { id: "rubberized_cork_gasket", label: "Rubberized Cork", shortLabel: "Rubberized Cork", maxCompPct: 40 },
];

function gasketMaxCompPct(matId: string): number {
  return PANEL_GASKET_MATERIALS.find((m) => m.id === matId)?.maxCompPct ?? 65;
}

const PANEL_RIGID_SPACER_MATERIALS: Array<{ id: string; label: string; shortLabel: string }> = [
  { id: "aluminum_6061_t6", label: "Aluminum 6061-T6", shortLabel: "Al 6061" },
  { id: "g10_fr4", label: "G10 / FR4 Fiberglass", shortLabel: "G10 / FR4" },
  { id: "sheet_metal_steel", label: "Mild / 304 Steel", shortLabel: "Steel" },
  { id: "brass_c360", label: "Brass C360", shortLabel: "Brass" },
  { id: "acetal_pom", label: "Acetal / Delrin (POM)", shortLabel: "Acetal (POM)" },
  { id: "abs_printed", label: "Printed ABS / ASA", shortLabel: "ABS / ASA" },
  { id: "pa12_cf_printed", label: "Printed PA12-CF15", shortLabel: "PA12-CF15" },
];

const PANEL_GASKET_MATERIAL_IDS = new Set(PANEL_GASKET_MATERIALS.map((m) => m.id));
const PANEL_RIGID_SPACER_MATERIAL_IDS = new Set(PANEL_RIGID_SPACER_MATERIALS.map((m) => m.id));

const PANEL_THICKNESS_OPTIONS = [2, 3, 4, 5, 6];

function panelMaterialShort(id: string): string {
  return PANEL_MATERIALS.find((m) => m.id === id)?.shortLabel ?? id;
}

function panelSpacerMaterialShort(id: string): string {
  return (
    PANEL_GASKET_MATERIALS.find((m) => m.id === id)?.shortLabel ??
    PANEL_RIGID_SPACER_MATERIALS.find((m) => m.id === id)?.shortLabel ??
    id
  );
}

function formatPanelSummary(frame: PrinterSpecData["frame"]): string {
  const mounting = !frame.enclosed_panels ? "none" : frame.panel_mounting || "bolted_structural";
  if (!frame.enclosed_panels || mounting === "none") return "Open";
  const mat = panelMaterialShort(frame.panel_material || "acrylic_pmma");
  const mnt = PANEL_MOUNTING_SHORT[mounting] ?? mounting;
  const topSuffix = frame.top_panel === false ? ", No Top" : "";
  const spacerMode: PanelSpacerMode =
    mounting === "bolted_structural" ? (frame.panel_spacer_mode ?? "none") : "none";
  if (spacerMode === "none") {
    return `${frame.panel_thickness_mm}mm ${mat} (${mnt}${topSuffix})`;
  }
  const spLabel = PANEL_SPACER_MODE_SHORT[spacerMode] ?? spacerMode;
  const spMat = frame.panel_spacer_material
    ? panelSpacerMaterialShort(frame.panel_spacer_material)
    : "";
  const spThick = frame.panel_spacer_thickness_mm ?? 3;
  const compSuffix =
    spacerMode === "soft_gasket"
      ? ` @ ${Math.round((frame.panel_gasket_compression ?? 0.5) * 100)}%`
      : "";
  const spDesc = spMat
    ? `${spThick}mm ${spMat} ${spLabel}${compSuffix}`
    : `${spThick}mm ${spLabel}${compSuffix}`;
  return `${frame.panel_thickness_mm}mm ${mat} (${mnt}${topSuffix}, ${spDesc})`;
}

const CORNER_JOINT_OPTIONS: Array<{ id: CornerJointType; label: string; shortLabel: string }> = [
  { id: "blind_joint", label: "Blind Joint (T-Slot)", shortLabel: "Blind Joint" },
  { id: "l_bracket", label: "L-Bracket (Die-Cast)", shortLabel: "L-Bracket" },
  { id: "gusset_plate", label: "Gusset Plate", shortLabel: "Gusset Plate" },
  { id: "corner_cube", label: "3-Way Corner Cube", shortLabel: "Corner Cube" },
  { id: "rigid", label: "Ideal Rigid", shortLabel: "Ideal Rigid" },
];

const FALLBACK_CORNER_JOINT_PARAMS: Record<
  CornerJointType,
  { k_t_n_per_mm: number; k_r_inplane_nm_rad: number; k_r_torsion_nm_rad: number; damping_delta: number }
> = {
  l_bracket: { k_t_n_per_mm: 3500, k_r_inplane_nm_rad: 4500, k_r_torsion_nm_rad: 1800, damping_delta: 0.005 },
  blind_joint: { k_t_n_per_mm: 12000, k_r_inplane_nm_rad: 22000, k_r_torsion_nm_rad: 7500, damping_delta: 0.003 },
  gusset_plate: { k_t_n_per_mm: 22000, k_r_inplane_nm_rad: 42000, k_r_torsion_nm_rad: 14000, damping_delta: 0.002 },
  corner_cube: { k_t_n_per_mm: 38000, k_r_inplane_nm_rad: 85000, k_r_torsion_nm_rad: 28000, damping_delta: 0.001 },
  rigid: { k_t_n_per_mm: 10000000, k_r_inplane_nm_rad: 1000000000, k_r_torsion_nm_rad: 1000000000, damping_delta: 0 },
};

const FALLBACK_FRAME_FEET_PARAMS: Record<
  FrameFeetType,
  { k_axial_n_per_mm: number; k_lateral_n_per_mm: number; loss_factor: number; damping_delta: number; base_mass_kg: number }
> = {
  rigid_bolted: { k_axial_n_per_mm: 0, k_lateral_n_per_mm: 0, loss_factor: 0, damping_delta: 0, base_mass_kg: 0 },
  rubber_feet: { k_axial_n_per_mm: 380, k_lateral_n_per_mm: 148, loss_factor: 0.12, damping_delta: 0.006, base_mass_kg: 0 },
  anti_vib_pads: { k_axial_n_per_mm: 65, k_lateral_n_per_mm: 22, loss_factor: 0.56, damping_delta: 0.014, base_mass_kg: 0 },
  hula_feet: { k_axial_n_per_mm: 85, k_lateral_n_per_mm: 24, loss_factor: 0.44, damping_delta: 0.012, base_mass_kg: 0 },
  sorbothane_50d: { k_axial_n_per_mm: 45, k_lateral_n_per_mm: 18, loss_factor: 0.62, damping_delta: 0.016, base_mass_kg: 0 },
  paver_on_foam: { k_axial_n_per_mm: 215, k_lateral_n_per_mm: 78, loss_factor: 0.28, damping_delta: 0.022, base_mass_kg: 18 },
  suspended_lines: { k_axial_n_per_mm: 6.67, k_lateral_n_per_mm: 0.061, loss_factor: 0.1, damping_delta: 0, base_mass_kg: 0 },
};

const BENCH_SURFACE_OPTIONS: Array<{
  id: BenchSurfaceType;
  label: string;
  shortLabel: string;
  hint: string;
}> = [
  {
    id: "rigid",
    label: "Idealized Rigid Ground",
    shortLabel: "Rigid Ground",
    hint: "Infinite-impedance rigid reference ground (zero bench compliance or wobble).",
  },
  {
    id: "concrete_granite",
    label: "Concrete Floor / Granite Surface Plate",
    shortLabel: "Concrete / Granite",
    hint: "Massive masonry or granite slab (>100 Hz support stiffness, minimal acoustic radiation).",
  },
  {
    id: "heavy_workbench",
    label: "Heavy Shop Workbench (Butcher Block / Steel)",
    shortLabel: "Heavy Workbench",
    hint: "Solid timber or welded steel shop bench (~20–25 Hz sway, 45 kg participating mass).",
  },
  {
    id: "wood_desk",
    label: "Standard Wood Desk (IKEA Karlby / Office)",
    shortLabel: "Wood Desk",
    hint: "Typical residential wooden desk (CNC Kitchen 67.7 dB(A) bare-table baseline, ~14–18 Hz desk sway).",
  },
  {
    id: "light_table",
    label: "Lightweight Hollow Table (IKEA Lack / Folding)",
    shortLabel: "Light Table (Lack)",
    hint: "Hollow honeycomb or folding table (~10–14 Hz wobble, +4.5 dB sounding-board radiation).",
  },
];

const FALLBACK_SUSPENSION_LINES: Array<{ id: SuspensionLineType; name: string }> = [
  { id: "paracord_550", name: "550 Paracord (Nylon, 4 mm)" },
  { id: "uhmwpe_braid_200lb", name: "UHMWPE / Dyneema Braid (200 lb)" },
  { id: "nylon_mono_100lb", name: "Nylon Monofilament (100 lb)" },
  { id: "steel_cable_1_5mm", name: "Stainless Wire Rope (1.5 mm)" },
  { id: "bungee_cord_6mm", name: "Bungee Shock Cord (6 mm)" },
];

const BALLAST_LOCATION_OPTIONS: Array<{ id: FrameBallastLocationType; label: string }> = [
  { id: "base", label: "Base (bottom corners)" },
  { id: "top", label: "Top (top corners)" },
  { id: "distributed", label: "Distributed (all corners)" },
];

const FRAME_FEET_OPTIONS: Array<{
  id: FrameFeetType;
  label: string;
  shortLabel: string;
  hint: string;
}> = [
  {
    id: "rigid_bolted",
    label: "Rigid Bolted",
    shortLabel: "Rigid Bolted",
    hint: "Frame rigidly anchored to heavy benchtop — suppresses whole-frame sway so all modes are internal structural flex.",
  },
  {
    id: "rubber_feet",
    label: "Rubber / TPU Feet",
    shortLabel: "Rubber Feet",
    hint: "Compliant benchtop feet allow low-Hz whole-frame rocking (low nozzle-to-bed error!) while isolating bench vibrations.",
  },
  {
    id: "hula_feet",
    label: "HULA Omnidirectional Feet (F8-22M + 95A TPU)",
    shortLabel: "HULA Feet",
    hint: "F8-22M steel thrust bearing resists vertical tilt/rocking (85 N/mm) while 95A TPU decouples lateral sway (24 N/mm, η=0.44).",
  },
  {
    id: "sorbothane_50d",
    label: "Sorbothane 50D Hemispheres (1.5\")",
    shortLabel: "Sorbothane 50D",
    hint: "Ultra-high-loss viscoelastic polymer (tan δ = 0.57–0.65 over 5–50 Hz, 45/18 N/mm) for maximum mount damping and desk isolation.",
  },
  {
    id: "anti_vib_pads",
    label: "Soft Anti-Vibration Pads (Generic)",
    shortLabel: "Anti-Vib Pads",
    hint: "Generic blended soft anti-vibration pad preset (~8–12 Hz lateral isolation, η=0.56).",
  },
  {
    id: "paver_on_foam",
    label: "Concrete Paver on Foam (18 kg Inert Base)",
    shortLabel: "Paver on Foam",
    hint: "18 kg concrete paver over acoustic foam decouples benchtop noise while adding massive base inertia to resist frame rocking.",
  },
  {
    id: "suspended_lines",
    label: "Suspended From Overhead Lines",
    shortLabel: "Suspended",
    hint: "Printer hangs from four lines at the top frame corners. Pendulum sway sits below 1 Hz, far under the shaper band, so the frame recoils as a free body.",
  },
];

const TEST_POS_PRESETS: Array<{
  id: string;
  label: string;
  pos: [number, number, number];
}> = [
  { id: "center", label: "Center", pos: [0.5, 0.5, 0.5] },
  { id: "front_left", label: "Front-Left", pos: [0.15, 0.15, 0.5] },
  { id: "top_z", label: "Top Z", pos: [0.5, 0.5, 0.85] },
  { id: "low_z", label: "Low Z", pos: [0.5, 0.5, 0.15] },
];

export interface DesignFrameSectionProps {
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

export const DesignFrameSection: React.FC<DesignFrameSectionProps> = ({
  spec,
  catalog,
  sim,
  showHints,
  advancedMode,
  update,
  profileLabel,
  materialLabel,
}) => {
  const [chamberTempDraft, setChamberTempDraft] = useState<number>(
    Math.round(spec.frame.chamber_temp_c ?? 25)
  );
  const chamberTempTimerRef = useRef<number | null>(null);

  const [gantryClearanceDraft, setGantryClearanceDraft] = useState<number>(
    Math.round(spec.frame.gantry_top_clearance_mm ?? 55)
  );
  const gantryClearanceTimerRef = useRef<number | null>(null);

  const [spacerThicknessDraft, setSpacerThicknessDraft] = useState<number>(
    spec.frame.panel_spacer_thickness_mm ?? 3.0
  );
  const spacerThicknessTimerRef = useRef<number | null>(null);

  const [gasketCompressionPctDraft, setGasketCompressionPctDraft] = useState<number>(
    Math.round((spec.frame.panel_gasket_compression ?? 0.5) * 100)
  );
  const gasketCompressionTimerRef = useRef<number | null>(null);

  const [frameWidthDraft, setFrameWidthDraft] = useState<string>(
    String(Math.round(spec.frame.width_mm))
  );
  const [frameDepthDraft, setFrameDepthDraft] = useState<string>(
    String(Math.round(spec.frame.depth_mm))
  );
  const [frameHeightDraft, setFrameHeightDraft] = useState<string>(
    String(Math.round(spec.frame.height_mm))
  );
  const frameWidthInputRef = useRef<HTMLInputElement | null>(null);

  const [buildXDraft, setBuildXDraft] = useState<string>(
    String(Math.round(spec.kinematics.build_volume_mm[0]))
  );
  const [buildYDraft, setBuildYDraft] = useState<string>(
    String(Math.round(spec.kinematics.build_volume_mm[1]))
  );
  const [buildZDraft, setBuildZDraft] = useState<string>(
    String(Math.round(spec.kinematics.build_volume_mm[2]))
  );

  const [suspensionLengthDraft, setSuspensionLengthDraft] = useState<string>(
    String(Math.round(spec.frame.suspension_length_mm ?? 600))
  );
  const [ballastMassDraft, setBallastMassDraft] = useState<string>(
    String(spec.frame.ballast_mass_kg ?? 0)
  );

  useEffect(() => {
    setChamberTempDraft(Math.round(spec.frame.chamber_temp_c ?? 25));
  }, [spec.frame.chamber_temp_c]);

  useEffect(() => {
    setGantryClearanceDraft(Math.round(spec.frame.gantry_top_clearance_mm ?? 55));
  }, [spec.frame.gantry_top_clearance_mm]);

  useEffect(() => {
    setSpacerThicknessDraft(spec.frame.panel_spacer_thickness_mm ?? 3.0);
  }, [spec.frame.panel_spacer_thickness_mm]);

  useEffect(() => {
    setGasketCompressionPctDraft(
      Math.round((spec.frame.panel_gasket_compression ?? 0.5) * 100)
    );
  }, [spec.frame.panel_gasket_compression]);

  useEffect(() => {
    setFrameWidthDraft(String(Math.round(spec.frame.width_mm)));
  }, [spec.frame.width_mm]);

  useEffect(() => {
    setFrameDepthDraft(String(Math.round(spec.frame.depth_mm)));
  }, [spec.frame.depth_mm]);

  useEffect(() => {
    setFrameHeightDraft(String(Math.round(spec.frame.height_mm)));
  }, [spec.frame.height_mm]);

  useEffect(() => {
    setBuildXDraft(String(Math.round(spec.kinematics.build_volume_mm[0])));
  }, [spec.kinematics.build_volume_mm[0]]);

  useEffect(() => {
    setBuildYDraft(String(Math.round(spec.kinematics.build_volume_mm[1])));
  }, [spec.kinematics.build_volume_mm[1]]);

  useEffect(() => {
    setBuildZDraft(String(Math.round(spec.kinematics.build_volume_mm[2])));
  }, [spec.kinematics.build_volume_mm[2]]);

  useEffect(() => {
    setSuspensionLengthDraft(String(Math.round(spec.frame.suspension_length_mm ?? 600)));
  }, [spec.frame.suspension_length_mm]);

  useEffect(() => {
    setBallastMassDraft(String(spec.frame.ballast_mass_kg ?? 0));
  }, [spec.frame.ballast_mass_kg]);

  const commitSuspensionLength = (raw: string) => {
    const parsed = Number(raw);
    const prev = spec.frame.suspension_length_mm ?? 600;
    if (!Number.isFinite(parsed)) {
      setSuspensionLengthDraft(String(Math.round(prev)));
      return;
    }
    const val = Math.max(50, Math.min(5000, Math.round(parsed)));
    setSuspensionLengthDraft(String(val));
    if (val === prev) return;
    update((d) => {
      d.frame.suspension_length_mm = val;
    }, `Suspension Line Length: ${Math.round(prev)} mm → ${val} mm`);
  };

  const commitBallastMass = (raw: string) => {
    const parsed = Number(raw);
    const prev = spec.frame.ballast_mass_kg ?? 0;
    if (!Number.isFinite(parsed)) {
      setBallastMassDraft(String(prev));
      return;
    }
    const val = Math.max(0, Math.min(200, Math.round(parsed * 10) / 10));
    setBallastMassDraft(String(val));
    if (val === prev) return;
    update((d) => {
      d.frame.ballast_mass_kg = val;
    }, `Frame Ballast: ${prev} kg → ${val} kg`);
  };

  const currentFeetType: FrameFeetType = spec.frame.feet_type ?? "rigid_bolted";
  const suspensionLineOptions: Array<{ id: string; name: string }> =
    catalog.suspension_lines && catalog.suspension_lines.length > 0
      ? catalog.suspension_lines
      : FALLBACK_SUSPENSION_LINES;
  const suspensionLineName = (id: string) =>
    suspensionLineOptions.find((o) => o.id === id)?.name ?? id;
  const ballastLocationLabel = (id: string) =>
    BALLAST_LOCATION_OPTIONS.find((o) => o.id === id)?.label ?? id;
  const mountDyn = sim?.modal_fea?.mounting_dynamics ?? null;
  const frameFeetCatalogEntry = catalog.frame_feet?.find((f) => f.id === currentFeetType);
  const frameFeetOptionMeta =
    FRAME_FEET_OPTIONS.find((o) => o.id === currentFeetType) ?? FRAME_FEET_OPTIONS[0];

  useEffect(() => {
    return () => {
      if (chamberTempTimerRef.current != null) window.clearTimeout(chamberTempTimerRef.current);
      if (gantryClearanceTimerRef.current != null)
        window.clearTimeout(gantryClearanceTimerRef.current);
      if (spacerThicknessTimerRef.current != null)
        window.clearTimeout(spacerThicknessTimerRef.current);
      if (gasketCompressionTimerRef.current != null)
        window.clearTimeout(gasketCompressionTimerRef.current);
    };
  }, []);

  const specChamberTempC = Math.round(spec.frame.chamber_temp_c ?? 25);
  const commitChamberTemp = (rawVal: number) => {
    const val = Math.max(25, Math.min(85, Math.round(rawVal)));
    if (chamberTempTimerRef.current != null) {
      window.clearTimeout(chamberTempTimerRef.current);
      chamberTempTimerRef.current = null;
    }
    if (val === specChamberTempC) return;
    update(
      (d) => {
        d.frame.chamber_temp_c = val;
      },
      `Chamber Temp: ${specChamberTempC}°C → ${val}°C`
    );
  };

  const handleChamberTempSliderChange = (nextVal: number) => {
    setChamberTempDraft(nextVal);
    if (chamberTempTimerRef.current != null) window.clearTimeout(chamberTempTimerRef.current);
    chamberTempTimerRef.current = window.setTimeout(() => commitChamberTemp(nextVal), 220);
  };

  const specGantryClearanceMm = Math.round(spec.frame.gantry_top_clearance_mm ?? 55);
  const commitGantryClearance = (rawVal: number) => {
    const val = Math.max(25, Math.min(300, Math.round(rawVal)));
    if (gantryClearanceTimerRef.current != null) {
      window.clearTimeout(gantryClearanceTimerRef.current);
      gantryClearanceTimerRef.current = null;
    }
    if (val === specGantryClearanceMm) return;
    update(
      (d) => {
        d.frame.gantry_top_clearance_mm = val;
      },
      `Top-to-Gantry Clearance: ${specGantryClearanceMm} mm → ${val} mm`
    );
  };

  const handleGantryClearanceSliderChange = (nextVal: number) => {
    setGantryClearanceDraft(nextVal);
    if (gantryClearanceTimerRef.current != null)
      window.clearTimeout(gantryClearanceTimerRef.current);
    gantryClearanceTimerRef.current = window.setTimeout(
      () => commitGantryClearance(nextVal),
      220
    );
  };

  const currentCornerJoint: CornerJointType = spec.frame.corner_joint_type ?? "blind_joint";
  const effectivePanelMounting: PrinterSpecData["frame"]["panel_mounting"] = !spec.frame.enclosed_panels
    ? "none"
    : spec.frame.panel_mounting || "bolted_structural";
  const panelsEnabled = spec.frame.enclosed_panels && effectivePanelMounting !== "none";
  const currentPanelMaterial = spec.frame.panel_material || "acrylic_pmma";
  const currentPanelThickness = spec.frame.panel_thickness_mm || 3;
  const currentSpacerMode: PanelSpacerMode = spec.frame.panel_spacer_mode ?? "none";
  const currentSpacerMaterial =
    spec.frame.panel_spacer_material ||
    (currentSpacerMode === "soft_gasket"
      ? "epdm_foam_gasket"
      : currentSpacerMode === "bolt_standoffs"
        ? "aluminum_6061_t6"
        : "g10_fr4");
  const specSpacerThicknessMm = spec.frame.panel_spacer_thickness_mm ?? 3.0;
  const specGasketCompression = spec.frame.panel_gasket_compression ?? 0.5;

  const commitSpacerThickness = (rawVal: number) => {
    const val = Math.max(0.5, Math.min(15.0, Math.round(rawVal * 2) / 2));
    if (spacerThicknessTimerRef.current != null) {
      window.clearTimeout(spacerThicknessTimerRef.current);
      spacerThicknessTimerRef.current = null;
    }
    if (Math.abs(val - specSpacerThicknessMm) < 1e-6) return;
    const prevDesc = formatPanelSummary(spec.frame);
    const nextDesc = formatPanelSummary({
      ...spec.frame,
      panel_spacer_thickness_mm: val,
    });
    update(
      (d) => {
        d.frame.panel_spacer_thickness_mm = val;
      },
      `Panels: ${prevDesc} → ${nextDesc}`
    );
  };

  const handleSpacerThicknessSliderChange = (nextVal: number) => {
    setSpacerThicknessDraft(nextVal);
    if (spacerThicknessTimerRef.current != null)
      window.clearTimeout(spacerThicknessTimerRef.current);
    spacerThicknessTimerRef.current = window.setTimeout(
      () => commitSpacerThickness(nextVal),
      200
    );
  };

  const maxGasketCompPct = gasketMaxCompPct(currentSpacerMaterial);

  const commitGasketCompressionPct = (rawPct: number) => {
    const pct = Math.max(10, Math.min(maxGasketCompPct, Math.round(rawPct / 5) * 5));
    const frac = pct / 100;
    if (gasketCompressionTimerRef.current != null) {
      window.clearTimeout(gasketCompressionTimerRef.current);
      gasketCompressionTimerRef.current = null;
    }
    if (Math.abs(frac - specGasketCompression) < 1e-6) return;
    const prevDesc = formatPanelSummary(spec.frame);
    const nextDesc = formatPanelSummary({
      ...spec.frame,
      panel_gasket_compression: frac,
    });
    update(
      (d) => {
        d.frame.panel_gasket_compression = frac;
      },
      `Panels: ${prevDesc} → ${nextDesc}`
    );
  };

  const handleGasketCompressionSliderChange = (nextPct: number) => {
    setGasketCompressionPctDraft(nextPct);
    if (gasketCompressionTimerRef.current != null)
      window.clearTimeout(gasketCompressionTimerRef.current);
    gasketCompressionTimerRef.current = window.setTimeout(
      () => commitGasketCompressionPct(nextPct),
      200
    );
  };
  const isFlyingGantry = spec.bed.z_drive === "belted_quad_z";
  const boltPanelsToGantry = spec.frame.bolt_panels_to_gantry ?? true;
  const topPanelInstalled = spec.frame.top_panel ?? true;
  const tridentBackboneEnabled = Boolean(spec.frame.trident_backbone);
  const simBackbone = sim?.geometry.trident_backbone ?? null;
  const currentBracing = normalizeBracingType(spec.frame.bracing);
  const simFrameBracing =
    sim?.geometry.frame_bracing && sim.geometry.frame_bracing.type === currentBracing
      ? sim.geometry.frame_bracing
      : null;
  const frameBracingCatalogItem = catalog.frame_bracing?.find((b) => b.id === currentBracing);
  const currentTopBrace: TopBraceType = spec.frame.top_brace ?? "none";
  const currentFrontBrace: FrontBraceType = spec.frame.front_brace ?? "none";
  const simTopBrace =
    sim?.geometry.top_brace && sim.geometry.top_brace.id === currentTopBrace
      ? sim.geometry.top_brace
      : null;
  const simFrontBrace =
    sim?.geometry.front_brace && sim.geometry.front_brace.id === currentFrontBrace
      ? sim.geometry.front_brace
      : null;
  const topBraceCatalogItem = catalog.top_braces?.find((b) => b.id === currentTopBrace);
  const frontBraceCatalogItem = catalog.front_braces?.find((b) => b.id === currentFrontBrace);
  const isBentAlFrontBrace = currentFrontBrace === "bent_al_standoff_portal";
  const hasCncOpenBracePlate =
    currentTopBrace === "cnc_halo_ring" ||
    currentTopBrace === "bent_al_top_rim" ||
    currentFrontBrace === "cnc_portal_frame" ||
    currentFrontBrace === "header_and_skirt" ||
    isBentAlFrontBrace;
  const thicknessChoices = PANEL_THICKNESS_OPTIONS.includes(currentPanelThickness)
    ? PANEL_THICKNESS_OPTIONS
    : [...PANEL_THICKNESS_OPTIONS, currentPanelThickness].sort((a, b) => a - b);

  const extrusionFillings: ExtrusionFillingInfo[] =
    catalog.extrusion_fillings && catalog.extrusion_fillings.length > 0
      ? catalog.extrusion_fillings
      : FALLBACK_EXTRUSION_FILLINGS;
  const currentFillingId: ExtrusionFillingType = spec.frame.extrusion_filling ?? "none";
  const selectedFilling =
    extrusionFillings.find((f) => f.id === currentFillingId) ?? extrusionFillings[0];
  const simFilling =
    sim?.geometry.extrusion_filling && sim.geometry.extrusion_filling.id === currentFillingId
      ? sim.geometry.extrusion_filling
      : null;
  const fillingAddedMassKg = simFilling?.added_mass_kg ?? 0;
  const fillingDampingRatio =
    simFilling?.damping_ratio ??
    sim?.modal_fea.frame_damping_ratio ??
    0.042 + (selectedFilling?.damping_boost ?? 0);

  const [, frameProfileHeightMm] = inferProfileOuterDimsMm(spec.frame.profile, catalog.profiles);
  const uprightProfileId = spec.frame.upright_profile || spec.frame.profile;
  const [uprightProfileWidthMm, uprightProfileDepthMm] = inferProfileOuterDimsMm(
    uprightProfileId,
    catalog.profiles
  );
  const extraUprightXMm = Math.max(0, 2 * (uprightProfileWidthMm - 20));
  const extraUprightYMm = Math.max(0, 2 * (uprightProfileDepthMm - 20));

  const sizePresets: FrameSizePreset[] | null =
    (spec.architecture === "corexy" || spec.architecture === "box_cartesian")
      ? (isFlyingGantry ? COREXY_V24_FRAME_SIZE_PRESETS : COREXY_TRIDENT_FRAME_SIZE_PRESETS).map(
          (p) => ({
            ...p,
            frame: [p.frame[0] + extraUprightXMm, p.frame[1] + extraUprightYMm, p.frame[2]] as [
              number,
              number,
              number,
            ],
          })
        )
      : spec.architecture === "cartesian_bedslinger"
        ? BEDSLINGER_FRAME_SIZE_PRESETS
        : null;

  const activeSizePresetId: string | null = sizePresets
    ? (sizePresets.find(
        (p) =>
          Math.round(spec.frame.width_mm) === p.frame[0] &&
          Math.round(spec.frame.depth_mm) === p.frame[1] &&
          Math.round(spec.frame.height_mm) === p.frame[2] &&
          Math.round(spec.kinematics.build_volume_mm[0]) === p.build[0] &&
          Math.round(spec.kinematics.build_volume_mm[1]) === p.build[1] &&
          Math.round(spec.kinematics.build_volume_mm[2]) === p.build[2] &&
          Math.round(spec.bed.size_mm[0]) === p.bed[0] &&
          Math.round(spec.bed.size_mm[1]) === p.bed[1]
      )?.id ?? null)
    : null;

  const commitFrameDimension = (
    axis: "width_mm" | "depth_mm" | "height_mm",
    raw: string
  ) => {
    const current = Math.round(spec.frame[axis]);
    const setDraft =
      axis === "width_mm"
        ? setFrameWidthDraft
        : axis === "depth_mm"
          ? setFrameDepthDraft
          : setFrameHeightDraft;
    const parsed = Number(raw);
    if (raw.trim() === "" || !Number.isFinite(parsed)) {
      setDraft(String(current));
      return;
    }
    const clamped = Math.max(200, Math.min(1500, Math.round(parsed)));
    setDraft(String(clamped));
    if (clamped === current) return;
    const label =
      axis === "width_mm"
        ? "Frame Width"
        : axis === "depth_mm"
          ? "Frame Depth"
          : "Frame Height";
    update(
      (d) => {
        d.frame[axis] = clamped;
      },
      `${label}: ${current} → ${clamped} mm`
    );
  };

  const commitBuildDim = (axis: 0 | 1 | 2, raw: string) => {
    const current = Math.round(spec.kinematics.build_volume_mm[axis]);
    const setDraft =
      axis === 0 ? setBuildXDraft : axis === 1 ? setBuildYDraft : setBuildZDraft;
    const parsed = Number(raw);
    if (raw.trim() === "" || !Number.isFinite(parsed)) {
      setDraft(String(current));
      return;
    }
    const clamped = Math.max(80, Math.min(1300, Math.round(parsed)));
    setDraft(String(clamped));
    if (clamped === current) return;
    const axisName = axis === 0 ? "X" : axis === 1 ? "Y" : "Z";
    update(
      (d) => {
        const nextVol: [number, number, number] = [
          d.kinematics.build_volume_mm[0],
          d.kinematics.build_volume_mm[1],
          d.kinematics.build_volume_mm[2],
        ];
        nextVol[axis] = clamped;
        d.kinematics.build_volume_mm = nextVol;
      },
      `Build Volume ${axisName}: ${current} → ${clamped} mm`
    );
  };

  const handleApplyFramePreset = (preset: FrameSizePreset) => {
    setFrameWidthDraft(String(preset.frame[0]));
    setFrameDepthDraft(String(preset.frame[1]));
    setFrameHeightDraft(String(preset.frame[2]));
    setBuildXDraft(String(preset.build[0]));
    setBuildYDraft(String(preset.build[1]));
    setBuildZDraft(String(preset.build[2]));
    update(
      (d) => {
        d.frame.width_mm = preset.frame[0];
        d.frame.depth_mm = preset.frame[1];
        d.frame.height_mm = preset.frame[2];
        d.kinematics.build_volume_mm = [...preset.build] as [number, number, number];
        d.bed.size_mm = [...preset.bed] as [number, number];
      },
      `Frame Size Preset: ${preset.label} (${preset.frame.join("×")} mm)`
    );
  };

  const handleFitBedAndBuildToFrame = () => {
    const parseOrCurrent = (raw: string, fallback: number) => {
      const n = Number(raw);
      return raw.trim() !== "" && Number.isFinite(n)
        ? Math.max(200, Math.min(1500, Math.round(n)))
        : Math.round(fallback);
    };
    const fw = parseOrCurrent(frameWidthDraft, spec.frame.width_mm);
    const fd = parseOrCurrent(frameDepthDraft, spec.frame.depth_mm);
    const fh = parseOrCurrent(frameHeightDraft, spec.frame.height_mm);
    const isBedslinger = spec.architecture === "cartesian_bedslinger";
    const bx = Math.max(
      120,
      fw - (isBedslinger ? 110 + 2 * uprightProfileWidthMm : 120 + 2 * uprightProfileWidthMm)
    );
    const by = Math.max(120, fd - (isBedslinger ? 170 : 120 + 2 * uprightProfileDepthMm));
    const bz = Math.max(120, fh - (isBedslinger ? 200 : isFlyingGantry ? 180 : 250));
    setFrameWidthDraft(String(fw));
    setFrameDepthDraft(String(fd));
    setFrameHeightDraft(String(fh));
    setBuildXDraft(String(bx));
    setBuildYDraft(String(by));
    setBuildZDraft(String(bz));
    update(
      (d) => {
        d.frame.width_mm = fw;
        d.frame.depth_mm = fd;
        d.frame.height_mm = fh;
        d.kinematics.build_volume_mm = [bx, by, bz];
        d.bed.size_mm = [bx, by];
      },
      `Fit Bed & Build to Frame: ${bx}×${by}×${bz} mm`
    );
  };

  const outerWidthMm = Math.round(spec.frame.width_mm);
  const outerDepthMm = Math.round(spec.frame.depth_mm);
  const outerHeightMm = Math.round(spec.frame.height_mm);
  const innerWidthMm = Math.max(0, outerWidthMm - 2 * uprightProfileWidthMm);
  const innerDepthMm = Math.max(0, outerDepthMm - 2 * uprightProfileDepthMm);
  const innerHeightMm = Math.max(0, outerHeightMm - 2 * frameProfileHeightMm);
  const frameProfileCode = shortProfileCode(spec.frame.profile, profileLabel);
  const uprightProfileCode = shortProfileCode(uprightProfileId, profileLabel);
  const footprintDetail =
    spec.architecture === "delta"
      ? `${uprightProfileCode} 3-tower envelope`
      : uprightProfileCode !== frameProfileCode
        ? `inner clear ${innerWidthMm}×${innerDepthMm}×${innerHeightMm} mm · ${uprightProfileCode} uprights / ${frameProfileCode} rails`
        : `inner clear ${innerWidthMm}×${innerDepthMm}×${innerHeightMm} mm · ${frameProfileCode} frame`;

  return (
    <div className="section-card" data-design-section="frame">
      <div className="section-title">Frame &amp; Structure (FEA)</div>
      <details
        className="sub-accordion"
        key={advancedMode ? "df-base-eng" : "df-base-std"}
        open={advancedMode || undefined}
      >
        <summary>
          <span>Base Machine &amp; Frame Size</span>
          <span className="sub-accordion-tag">
            {ARCH_LABELS[spec.architecture]} · {Math.round(spec.frame.width_mm)}×
            {Math.round(spec.frame.depth_mm)}×{Math.round(spec.frame.height_mm)} mm ·{" "}
            {frameProfileCode}
          </span>
        </summary>
        <div className="sub-accordion-body">
      <div className="field-row">
        <label htmlFor="df-architecture-1">Architecture</label>
        <select id="df-architecture-1"
          value={spec.architecture}
          onChange={(e) => {
            const nextVal = e.target.value as PrinterSpecData["architecture"];
            update(
              (d) => {
                d.architecture = nextVal;
              },
              `Architecture: ${ARCH_LABELS[spec.architecture]} → ${ARCH_LABELS[nextVal]}`
            );
          }}
        >
          <option value="corexy">CoreXY</option>
          <option value="box_cartesian">Box Cartesian</option>
          <option value="cartesian_bedslinger">Cartesian Bedslinger</option>
          <option value="delta">Delta (3-Tower)</option>
        </select>
      </div>

      {(spec.architecture === "corexy" || spec.architecture === "box_cartesian") && (
        <>
          <div className="field-row">
            <label htmlFor="df-gantry-and-z-architecture-2">
              <span>Gantry &amp; Z Architecture</span>
              <span style={{ color: isFlyingGantry ? "var(--amber)" : "var(--accent)", fontWeight: 500 }}>
                {isFlyingGantry ? "Flying Gantry" : "Fixed Gantry"}
              </span>
            </label>
            <select id="df-gantry-and-z-architecture-2"
              value={spec.bed.z_drive}
              onChange={(e) => {
                const nextZ = e.target.value as PrinterSpecData["bed"]["z_drive"];
                const prevLabel = Z_DRIVE_LABELS[spec.bed.z_drive] ?? spec.bed.z_drive;
                const nextLabel = Z_DRIVE_LABELS[nextZ] ?? nextZ;
                const preview: PrinterSpecData = JSON.parse(JSON.stringify(spec));
                const synced = syncZArchitectureDefaults(preview, nextZ);
                const suffix = synced.length > 0 ? ` (${synced.join(", ")})` : "";
                update(
                  (d) => {
                    syncZArchitectureDefaults(d, nextZ);
                  },
                  `Gantry Type: ${prevLabel} → ${nextLabel}${suffix}`
                );
              }}
            >
              <option value="leadscrew_triple">Fixed Gantry — Triple-Z Bed (Trident/VzBot)</option>
              <option value="belted_quad_z">Flying Gantry — Quad-Belted Z (Voron 2.4)</option>
              <option value="leadscrew_dual">Fixed Gantry — Dual-Z Bed</option>
              <option value="leadscrew_dual_belt_sync">
                Fixed Gantry — Belt-Synced Dual-Z (VzBot)
              </option>
              {spec.bed.z_drive === "leadscrew_single" && (
                <option value="leadscrew_single">Fixed Gantry — Single-Z Bed</option>
              )}
            </select>
          </div>
          {showHints && (
            <div className="hint-line">
              Fixed gantry (bed moves Z) lets structural panels bolt straight to the Y-rail &amp; motor
              beams; flying gantry (Voron 2.4) moves XY in Z, so panels only stiffen the outer cube.
            </div>
          )}
        </>
      )}

      {showHints && (
        <div className="hint-line">
          Bigger/thicker extrusions = stiffer frame &amp; higher resonance, but heavier &amp; pricier
        </div>
      )}

      {sizePresets && (
        <div className="field-row">
          <label id="df-quick-frame-size-3">
            <span>Quick Frame Size</span>
            <span style={{ fontSize: 11, color: "var(--muted)" }}>
              {activeSizePresetId ? `${activeSizePresetId} Class` : "Custom"}
            </span>
          </label>
          <div role="group" aria-labelledby="df-quick-frame-size-3" className="frame-size-presets">
            {sizePresets.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className={`frame-size-pill ${activeSizePresetId === preset.id ? "active" : ""}`}
 aria-pressed={activeSizePresetId === preset.id}
                title={`Set frame ${preset.frame.join("×")} mm, build ${preset.build.join("×")} mm, bed ${preset.bed.join("×")} mm`}
                onClick={() => handleApplyFramePreset(preset)}
              >
                {preset.label}
              </button>
            ))}
            <button
              type="button"
              className={`frame-size-pill ${activeSizePresetId === null ? "active" : ""}`}
              aria-pressed={activeSizePresetId === null}
              title="Enter custom outer edge-to-edge frame dimensions below"
              onClick={() => {
                frameWidthInputRef.current?.focus();
                frameWidthInputRef.current?.select();
              }}
            >
              Custom
            </button>
          </div>
          <PresetAffectsStrip
            visible={advancedMode}
            items={[
              {
                label: "Frame",
                value: `${Math.round(spec.frame.width_mm)}×${Math.round(spec.frame.depth_mm)}×${Math.round(spec.frame.height_mm)} mm`,
              },
              {
                label: "Build",
                value: `${Math.round(spec.kinematics.build_volume_mm[0])}×${Math.round(spec.kinematics.build_volume_mm[1])}×${Math.round(spec.kinematics.build_volume_mm[2])} mm`,
              },
              {
                label: "Bed",
                value: `${Math.round(spec.bed.size_mm[0])}×${Math.round(spec.bed.size_mm[1])} mm`,
              },
            ]}
            suffix="(editable below)"
          />
        </div>
      )}

      <div className="field-grid-3">
        <div className="field-row">
          <label htmlFor="df-width-mm-4">Width (mm)</label>
          <input id="df-width-mm-4"
            ref={frameWidthInputRef}
            type="number"
            min={200}
            max={1500}
            step={10}
            value={frameWidthDraft}
            onChange={(e) => setFrameWidthDraft(e.target.value)}
            onBlur={() => commitFrameDimension("width_mm", frameWidthDraft)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                commitFrameDimension("width_mm", frameWidthDraft);
                e.currentTarget.blur();
              } else if (e.key === "Escape") {
                setFrameWidthDraft(String(Math.round(spec.frame.width_mm)));
                e.currentTarget.blur();
              }
            }}
          />
        </div>
        <div className="field-row">
          <label htmlFor="df-depth-mm-5">Depth (mm)</label>
          <input id="df-depth-mm-5"
            type="number"
            min={200}
            max={1500}
            step={10}
            value={frameDepthDraft}
            onChange={(e) => setFrameDepthDraft(e.target.value)}
            onBlur={() => commitFrameDimension("depth_mm", frameDepthDraft)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                commitFrameDimension("depth_mm", frameDepthDraft);
                e.currentTarget.blur();
              } else if (e.key === "Escape") {
                setFrameDepthDraft(String(Math.round(spec.frame.depth_mm)));
                e.currentTarget.blur();
              }
            }}
          />
        </div>
        <div className="field-row">
          <label htmlFor="df-height-mm-6">Height (mm)</label>
          <input id="df-height-mm-6"
            type="number"
            min={200}
            max={1500}
            step={10}
            value={frameHeightDraft}
            onChange={(e) => setFrameHeightDraft(e.target.value)}
            onBlur={() => commitFrameDimension("height_mm", frameHeightDraft)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                commitFrameDimension("height_mm", frameHeightDraft);
                e.currentTarget.blur();
              } else if (e.key === "Escape") {
                setFrameHeightDraft(String(Math.round(spec.frame.height_mm)));
                e.currentTarget.blur();
              }
            }}
          />
        </div>
      </div>

      <div className="frame-footprint-note">
        Outer edge-to-edge:{" "}
        <strong>
          {outerWidthMm} × {outerDepthMm} × {outerHeightMm} mm
        </strong>{" "}
        ({footprintDetail})
      </div>

      <div className="field-row">
        <div className="frame-build-header">
          <span className="frame-build-title">Build Volume X / Y / Z (mm)</span>
          <button
            type="button"
            className="frame-sync-btn"
            title="Resize build volume & bed plate to safely fit inside the current frame dimensions"
            onClick={handleFitBedAndBuildToFrame}
          >
            Fit Bed &amp; Build to Frame
          </button>
        </div>
        <div className="field-grid-3">
          <div className="field-row">
            <label htmlFor="df-build-x-mm-7">Build X (mm)</label>
            <input id="df-build-x-mm-7"
              type="number"
              min={80}
              max={1300}
              step={10}
              value={buildXDraft}
              onChange={(e) => setBuildXDraft(e.target.value)}
              onBlur={() => commitBuildDim(0, buildXDraft)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  commitBuildDim(0, buildXDraft);
                  e.currentTarget.blur();
                } else if (e.key === "Escape") {
                  setBuildXDraft(String(Math.round(spec.kinematics.build_volume_mm[0])));
                  e.currentTarget.blur();
                }
              }}
            />
          </div>
          <div className="field-row">
            <label htmlFor="df-build-y-mm-8">Build Y (mm)</label>
            <input id="df-build-y-mm-8"
              type="number"
              min={80}
              max={1300}
              step={10}
              value={buildYDraft}
              onChange={(e) => setBuildYDraft(e.target.value)}
              onBlur={() => commitBuildDim(1, buildYDraft)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  commitBuildDim(1, buildYDraft);
                  e.currentTarget.blur();
                } else if (e.key === "Escape") {
                  setBuildYDraft(String(Math.round(spec.kinematics.build_volume_mm[1])));
                  e.currentTarget.blur();
                }
              }}
            />
          </div>
          <div className="field-row">
            <label htmlFor="df-build-z-mm-9">Build Z (mm)</label>
            <input id="df-build-z-mm-9"
              type="number"
              min={80}
              max={1300}
              step={10}
              value={buildZDraft}
              onChange={(e) => setBuildZDraft(e.target.value)}
              onBlur={() => commitBuildDim(2, buildZDraft)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  commitBuildDim(2, buildZDraft);
                  e.currentTarget.blur();
                } else if (e.key === "Escape") {
                  setBuildZDraft(String(Math.round(spec.kinematics.build_volume_mm[2])));
                  e.currentTarget.blur();
                }
              }}
            />
          </div>
        </div>
      </div>

      <div className="field-grid-2 stack">
        <div className="field-row">
          <label htmlFor="df-frame-profile-10">Frame Profile</label>
          <select id="df-frame-profile-10"
            value={spec.frame.profile}
            onChange={(e) => {
              const nextVal = e.target.value;
              update(
                (d) => {
                  d.frame.profile = nextVal;
                },
                `Frame Profile: ${profileLabel(spec.frame.profile)} → ${profileLabel(nextVal)}`
              );
            }}
          >
            {(() => {
              const extrusions = catalog.profiles.filter((p) => FRAME_EXTRUSION_IDS.has(p.id));
              const tubes = catalog.profiles.filter((p) => FRAME_TUBE_IDS.has(p.id));
              const hasCurrent =
                extrusions.some((p) => p.id === spec.frame.profile) ||
                tubes.some((p) => p.id === spec.frame.profile);
              return (
                <>
                  {!hasCurrent && (
                    <option value={spec.frame.profile}>
                      {profileLabel(spec.frame.profile)} (Custom)
                    </option>
                  )}
                  <optgroup label="T-Slot Extrusions">
                    {extrusions.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </optgroup>
                  {tubes.length > 0 && (
                    <optgroup label="Structural Frame Tubes">
                      {tubes.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </>
              );
            })()}
          </select>
        </div>
        <div className="field-row">
          <label htmlFor="df-frame-material-11">Frame Material</label>
          <select id="df-frame-material-11"
            value={spec.frame.material}
            onChange={(e) => {
              const nextVal = e.target.value;
              update(
                (d) => {
                  d.frame.material = nextVal;
                },
                `Frame Material: ${materialLabel(spec.frame.material)} → ${materialLabel(nextVal)}`
              );
            }}
          >
            {(() => {
              const frameMats = catalog.materials.filter((m) => FRAME_MATERIAL_IDS.has(m.id));
              const hasCurrent = frameMats.some((m) => m.id === spec.frame.material);
              return (
                <>
                  {!hasCurrent && (
                    <option value={spec.frame.material}>
                      {materialLabel(spec.frame.material)} (Custom)
                    </option>
                  )}
                  {frameMats.map((m) => (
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

      {(() => {
        const extrusionProfiles = catalog.profiles.filter((p) =>
          p.id.startsWith("extrusion_")
        );
        const fallbackUprights = [
          { id: "extrusion_1515", name: "1515 Aluminum Extrusion" },
          { id: "extrusion_2020", name: "2020 Aluminum Extrusion" },
          { id: "extrusion_2040", name: "2040 Aluminum Extrusion" },
          { id: "extrusion_3030", name: "3030 Aluminum Extrusion" },
          { id: "extrusion_4040", name: "4040 Aluminum Extrusion" },
        ];
        const uprightOptions =
          extrusionProfiles.length > 0 ? extrusionProfiles : fallbackUprights;
        const currentUpright = spec.frame.upright_profile || "";
        const hasCustomUpright =
          Boolean(currentUpright) &&
          !uprightOptions.some((p) => p.id === currentUpright);
        const isMixed =
          Boolean(currentUpright) && currentUpright !== spec.frame.profile;

        return (
          <div className="field-row">
            <label htmlFor="df-corner-upright-profile-12">
              <span>Corner Upright Profile</span>
              {isMixed && (
                <span style={{ color: "var(--accent)", fontWeight: 500 }}>
                  Mixed Frame
                </span>
              )}
            </label>
            <select id="df-corner-upright-profile-12"
              value={currentUpright}
              onChange={(e) => {
                const raw = e.target.value;
                const nextUpright = raw ? raw : null;
                const prevLbl = spec.frame.upright_profile
                  ? profileLabel(spec.frame.upright_profile)
                  : "Same as Frame";
                const nextLbl = nextUpright
                  ? profileLabel(nextUpright)
                  : "Same as Frame";
                update(
                  (d) => {
                    d.frame.upright_profile = nextUpright;
                  },
                  `Corner Uprights: ${prevLbl} → ${nextLbl}`
                );
              }}
            >
              <option value="">
                Same as Frame ({profileLabel(spec.frame.profile)})
              </option>
              {uprightOptions.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
              {hasCustomUpright && (
                <option value={currentUpright}>
                  {profileLabel(currentUpright)}
                </option>
              )}
            </select>
            {showHints && (
              <div className="hint-line">
                Use heavier vertical corner columns (e.g. 4040 uprights + 2020
                horizontals, DoomCube style) for high frame rigidity without full-frame
                weight/cost.
              </div>
            )}
          </div>
        );
      })()}

      {(spec.architecture === "corexy" || spec.architecture === "box_cartesian") && !isFlyingGantry && (
        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={Boolean(spec.frame.gantry_on_top_frame)}
            onChange={(e) => {
              const nextVal = e.target.checked;
              update(
                (d) => {
                  d.frame.gantry_on_top_frame = nextVal;
                },
                nextVal
                  ? "Gantry Plane: Separate Ring → Top Frame Ring"
                  : "Gantry Plane: Top Frame Ring → Separate Ring"
              );
            }}
          />
          <span>Y rails on top frame ring (VzBot style)</span>
        </label>
      )}

      {(spec.architecture === "corexy" || spec.architecture === "box_cartesian") && !(spec.frame.gantry_on_top_frame && !isFlyingGantry) && (
        <div className="slider-row">
          <label htmlFor="df-top-to-gantry-clearance-mm-13">
            <span>Top-to-Gantry Clearance (mm)</span>
            <span className="tension-readout">
              <strong>{gantryClearanceDraft} mm</strong>
              <span className="kpi-sub">
                {!isFlyingGantry
                  ? gantryClearanceDraft < 90
                    ? "low headroom"
                    : gantryClearanceDraft <= 120
                      ? "Trident stock"
                      : `+${gantryClearanceDraft - 110} mm tophat`
                  : gantryClearanceDraft < 50
                    ? "compact"
                    : gantryClearanceDraft <= 60
                      ? "V2.4 stock"
                      : `+${gantryClearanceDraft - 55} mm tophat`}
              </span>
            </span>
          </label>
          <div className="tension-control-row">
            <input id="df-top-to-gantry-clearance-mm-13"
              type="range"
              min={25}
              max={250}
              step={5}
              value={Math.max(25, Math.min(250, gantryClearanceDraft))}
              onChange={(e) => handleGantryClearanceSliderChange(Number(e.target.value))}
              onPointerUp={() => commitGantryClearance(gantryClearanceDraft)}
              onKeyUp={() => commitGantryClearance(gantryClearanceDraft)}
            />
            <input aria-label="Top-to-Gantry Clearance (mm) value"
              type="number"
              className="tension-num-input"
              min={25}
              max={300}
              step={5}
              value={gantryClearanceDraft}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!Number.isFinite(v)) return;
                setGantryClearanceDraft(v);
                if (v >= 25 && v <= 300) commitGantryClearance(v);
              }}
              onBlur={() => commitGantryClearance(gantryClearanceDraft)}
            />
          </div>
          {showHints && (
            <div className="hint-line">
              Adds headroom above the gantry for tall toolheads, umbilicals, or a tophat
              while lengthening the upper frame columns.
            </div>
          )}
        </div>
      )}
        </div>
      </details>

      {showHints && (
        <div className="hint-line">Cuts frame wobble &amp; ghosting dramatically for low cost</div>
      )}

      <div className="field-row">
        <label htmlFor="df-bracing-14">
          <span>Frame Bracing</span>
          {currentBracing !== "none" && (
            <span style={{ color: "var(--accent)", fontWeight: 500 }}>
              {frameBracingCatalogItem?.short_label ?? BRACING_LABELS[currentBracing]}
            </span>
          )}
        </label>
        <select id="df-bracing-14"
          value={currentBracing}
          onChange={(e) => {
            const nextVal = normalizeBracingType(e.target.value);
            update(
              (d) => {
                d.frame.bracing = nextVal;
              },
              `Frame Bracing: ${BRACING_LABELS[currentBracing]} → ${BRACING_LABELS[nextVal]}`
            );
          }}
        >
          <option value="none">{BRACING_LABELS.none}</option>
          <optgroup label="Low-Cost / Compact-Shipping Panel Replacements">
            <option value="corner_anchors_and_x_bars">{BRACING_LABELS.corner_anchors_and_x_bars}</option>
            <option value="big_corner_gussets_150">{BRACING_LABELS.big_corner_gussets_150}</option>
          </optgroup>
          <optgroup label="Standard Corner Brackets & Flat-Bar X-Braces">
            <option value="cast_corner_brackets">{BRACING_LABELS.cast_corner_brackets}</option>
            <option value="cnc_corner_gussets">{BRACING_LABELS.cnc_corner_gussets}</option>
            <option value="rear_flat_bar_x">{BRACING_LABELS.rear_flat_bar_x}</option>
            <option value="side_flat_bar_x">{BRACING_LABELS.side_flat_bar_x}</option>
            <option value="rear_and_side_flat_bars">{BRACING_LABELS.rear_and_side_flat_bars}</option>
            <option value="gussets_and_flat_bars">{BRACING_LABELS.gussets_and_flat_bars}</option>
          </optgroup>
        </select>
        {currentBracing !== "none" && (
          <div className="inline-readout-strip">
            {simFrameBracing && simFrameBracing.cad_count > 0 && (
              <>
                <strong>{simFrameBracing.cad_count}× 3D CAD</strong>
                <span>•</span>
              </>
            )}
            {frameBracingCatalogItem?.pack_box_mm ? (
              <>
                <strong>
                  Pack {frameBracingCatalogItem.pack_box_mm[0]}×{frameBracingCatalogItem.pack_box_mm[1]}×
                  {frameBracingCatalogItem.pack_box_mm[2]} mm
                </strong>
                <span>•</span>
              </>
            ) : (
              simFrameBracing &&
              simFrameBracing.flat_bar_mass_kg > 0 && (
                <>
                  <strong>25×5mm Al bars</strong>
                  <span>•</span>
                </>
              )
            )}
            <span>
              +{(simFrameBracing?.total_mass_kg ?? 0.5).toFixed(2)} kg
            </span>
            <span>•</span>
            <span>
              ~${Math.round(simFrameBracing?.cost_usd ?? frameBracingCatalogItem?.cost_usd ?? 35)}
            </span>
          </div>
        )}
        {showHints && frameBracingCatalogItem?.description && currentBracing !== "none" && (
          <div className="hint-line">{frameBracingCatalogItem.description}</div>
        )}
      </div>

      {(spec.architecture === "corexy" || spec.architecture === "box_cartesian") && (
        <div className="gantry-bolt-block">
          {isFlyingGantry ? (
            <>
              <label className="checkbox-row disabled">
                <input type="checkbox" checked={false} disabled />
                <span>Trident Backbone (Clee — 3mm Steel)</span>
              </label>
              <div className="hint-line warn">
                Designed for fixed-gantry Voron Trident (replaces 3 bottom Z-motor mounts);
                unavailable on flying gantry.
              </div>
            </>
          ) : (
            <>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={tridentBackboneEnabled}
                  onChange={(e) => {
                    const nextVal = e.target.checked;
                    update(
                      (d) => {
                        d.frame.trident_backbone = nextVal;
                      },
                      nextVal
                        ? "Trident Backbone (Clee): Off → Installed (3mm Steel)"
                        : "Trident Backbone (Clee): Installed → Off"
                    );
                  }}
                />
                <span>Trident Backbone (Clee — 3mm Mild Steel)</span>
              </label>
              {tridentBackboneEnabled && (
                <div className="inline-readout-strip">
                  <strong>
                    +{(simBackbone && simBackbone.mass_kg > 0 ? simBackbone.mass_kg : 4.6).toFixed(2)} kg steel
                  </strong>
                  <span>·</span>
                  <span>
                    {(simBackbone && simBackbone.thickness_mm > 0 ? simBackbone.thickness_mm : 3).toFixed(0)}mm solid plate
                  </span>
                  {sim?.static_fea?.bed_deflection_um != null && (
                    <>
                      <span>·</span>
                      <span>Bed sag {sim.static_fea.bed_deflection_um.toFixed(1)} µm</span>
                    </>
                  )}
                  <span>·</span>
                  <span style={{ color: "var(--accent)" }}>
                    {(simBackbone && simBackbone.z_thrust_boost_factor > 0 ? simBackbone.z_thrust_boost_factor : 2.4).toFixed(1)}× Z-mount
                  </span>
                  <span>·</span>
                  <span>
                    +${(simBackbone && simBackbone.cost_usd > 0 ? simBackbone.cost_usd : 50).toFixed(0)}
                  </span>
                </div>
              )}
              {showHints && (
                <div className="hint-line">
                  West3D / Clee 3mm laser-cut powder-coated mild steel solid full-footprint
                  deck plate unifying all 3 bottom Z-motor mounts across the lower frame.
                </div>
              )}
            </>
          )}
        </div>
      )}

      {(spec.architecture === "corexy" || spec.architecture === "box_cartesian") && (
        <>
          <div className="field-row">
            <label htmlFor="df-top-brace-open-center-15">
              <span>Top Brace (Open Center)</span>
              {currentTopBrace !== "none" && (
                <span style={{ color: "var(--accent)", fontWeight: 500 }}>
                  {topBraceCatalogItem?.short_label ??
                    (currentTopBrace === "cnc_halo_ring"
                      ? "CNC Halo"
                      : currentTopBrace === "bent_al_top_rim"
                        ? "Bent Al Top Rim"
                        : currentTopBrace === "rear_v_and_front_corners"
                          ? "Rear-V + Corners"
                          : "4× Corner Bars")}
                </span>
              )}
            </label>
            <select id="df-top-brace-open-center-15"
              value={currentTopBrace}
              onChange={(e) => {
                const nextVal = e.target.value as TopBraceType;
                update(
                  (d) => {
                    d.frame.top_brace = nextVal;
                  },
                  `Top Brace: ${TOP_BRACE_LABELS[currentTopBrace]} → ${TOP_BRACE_LABELS[nextVal]}`
                );
              }}
            >
              <option value="none">{TOP_BRACE_LABELS.none}</option>
              <option value="bent_al_top_rim">{TOP_BRACE_LABELS.bent_al_top_rim}</option>
              <option value="cnc_halo_ring">{TOP_BRACE_LABELS.cnc_halo_ring}</option>
              <option value="rear_v_and_front_corners">
                {TOP_BRACE_LABELS.rear_v_and_front_corners}
              </option>
              <option value="corner_45_bars">{TOP_BRACE_LABELS.corner_45_bars}</option>
            </select>
            {currentTopBrace !== "none" && (
              <div className="inline-readout-strip">
                {simTopBrace && simTopBrace.cutout_w_mm > 0 && simTopBrace.cutout_d_mm > 0 ? (
                  <strong>
                    {Math.round(simTopBrace.cutout_w_mm)}×{Math.round(simTopBrace.cutout_d_mm)} mm
                    open center
                  </strong>
                ) : (
                  <strong>
                    {Math.max(120, Math.round(spec.frame.width_mm - 100))}×
                    {Math.max(120, Math.round(spec.frame.depth_mm - 100))} mm open center
                  </strong>
                )}
                <span>•</span>
                <span>
                  +
                  {(simTopBrace && simTopBrace.mass_kg > 0
                    ? simTopBrace.mass_kg
                    : currentTopBrace === "cnc_halo_ring"
                      ? 1.18
                      : 0.35
                  ).toFixed(2)}{" "}
                  kg
                </span>
                <span>•</span>
                <span>
                  ~$
                  {Math.round(
                    simTopBrace && simTopBrace.cost_usd > 0
                      ? simTopBrace.cost_usd
                      : (topBraceCatalogItem?.cost_usd ??
                          (currentTopBrace === "cnc_halo_ring" ? 55 : 22))
                  )}
                </span>
              </div>
            )}
            {showHints && topBraceCatalogItem?.description && currentTopBrace !== "none" && (
              <div className="hint-line">{topBraceCatalogItem.description}</div>
            )}
          </div>

          <div className="field-row">
            <label htmlFor="df-front-brace-open-door-16">
              <span>Front Brace (Open Door)</span>
              {currentFrontBrace !== "none" && (
                <span style={{ color: "var(--accent)", fontWeight: 500 }}>
                  {frontBraceCatalogItem?.short_label ??
                    (currentFrontBrace === "cnc_portal_frame"
                      ? "CNC Portal"
                      : currentFrontBrace === "header_and_skirt"
                        ? "Header + Skirt"
                        : isBentAlFrontBrace
                          ? "Bent Al Portal"
                          : "4× Corner Bars")}
                </span>
              )}
            </label>
            <select id="df-front-brace-open-door-16"
              value={currentFrontBrace}
              onChange={(e) => {
                const nextVal = e.target.value as FrontBraceType;
                update(
                  (d) => {
                    d.frame.front_brace = nextVal;
                  },
                  `Front Brace: ${FRONT_BRACE_LABELS[currentFrontBrace]} → ${FRONT_BRACE_LABELS[nextVal]}`
                );
              }}
            >
              <option value="none">{FRONT_BRACE_LABELS.none}</option>
              <option value="bent_al_standoff_portal">
                {FRONT_BRACE_LABELS.bent_al_standoff_portal}
              </option>
              <option value="cnc_portal_frame">{FRONT_BRACE_LABELS.cnc_portal_frame}</option>
              <option value="header_and_skirt">{FRONT_BRACE_LABELS.header_and_skirt}</option>
              <option value="corner_45_bars">{FRONT_BRACE_LABELS.corner_45_bars}</option>
            </select>
            {currentFrontBrace !== "none" && (
              <div className="inline-readout-strip">
                {simFrontBrace && simFrontBrace.cutout_w_mm > 0 && simFrontBrace.cutout_h_mm > 0 ? (
                  <strong>
                    {Math.round(simFrontBrace.cutout_w_mm)}×{Math.round(simFrontBrace.cutout_h_mm)}{" "}
                    mm clear door
                  </strong>
                ) : (
                  <strong>
                    {Math.max(120, Math.round(spec.frame.width_mm - 110))}×
                    {Math.max(120, Math.round(spec.frame.height_mm - 110))} mm clear door
                  </strong>
                )}
                <span>•</span>
                <span>
                  +
                  {(simFrontBrace && simFrontBrace.mass_kg > 0
                    ? simFrontBrace.mass_kg
                    : isBentAlFrontBrace
                      ? 1.46
                      : currentFrontBrace === "cnc_portal_frame"
                        ? 1.3
                        : currentFrontBrace === "header_and_skirt"
                          ? 0.95
                          : 0.35
                  ).toFixed(2)}{" "}
                  kg
                </span>
                <span>•</span>
                <span>
                  ~$
                  {Math.round(
                    simFrontBrace && simFrontBrace.cost_usd > 0
                      ? simFrontBrace.cost_usd
                      : (frontBraceCatalogItem?.cost_usd ??
                          (isBentAlFrontBrace
                            ? 48
                            : currentFrontBrace === "cnc_portal_frame"
                              ? 78
                              : currentFrontBrace === "header_and_skirt"
                                ? 46
                                : 24))
                  )}
                </span>
              </div>
            )}
            {showHints && frontBraceCatalogItem?.description && currentFrontBrace !== "none" && (
              <div className="hint-line">{frontBraceCatalogItem.description}</div>
            )}
          </div>

          {hasCncOpenBracePlate && (
            <div className="hint-line" style={{ color: "var(--accent)", marginTop: -2 }}>
              CNC Halo / Front Portal / Bent Al Header+Shrouds flat patterns (with BEND_LINES) are
              automatically included in <strong>DXF Plates</strong> export.
            </div>
          )}
        </>
      )}

      <div className="field-row">
        <label htmlFor="df-benchtop-feet-23">
          <span>Benchtop Feet</span>
          <span
            style={{
              color: currentFeetType === "rigid_bolted" ? "var(--muted)" : "var(--accent)",
              fontWeight: 500,
            }}
          >
            {frameFeetOptionMeta.shortLabel}
          </span>
        </label>
        <select
          id="df-benchtop-feet-23"
          value={currentFeetType}
          onChange={(e) => {
            const nextVal = e.target.value as FrameFeetType;
            const prevLbl =
              FRAME_FEET_OPTIONS.find((o) => o.id === currentFeetType)?.shortLabel ??
              currentFeetType;
            const nextLbl =
              FRAME_FEET_OPTIONS.find((o) => o.id === nextVal)?.shortLabel ?? nextVal;
            const hadOv = Boolean(
              spec.model_overrides?.frame_feet &&
                Object.values(spec.model_overrides.frame_feet).some((v) => v != null)
            );
            update(
              (d) => {
                d.frame.feet_type = nextVal;
                clearModelOverrideGroup(d, "frame_feet");
              },
              `Benchtop Feet: ${prevLbl} → ${nextLbl}${hadOv ? " (override reset)" : ""}`
            );
          }}
        >
          {FRAME_FEET_OPTIONS.map((opt) => {
            const catItem = catalog.frame_feet?.find((f) => f.id === opt.id);
            return (
              <option key={opt.id} value={opt.id}>
                {catItem?.name ?? opt.label}
              </option>
            );
          })}
        </select>
        {showHints && (
          <div className="hint-line">
            {frameFeetCatalogEntry?.notes || frameFeetOptionMeta.hint}
          </div>
        )}
        {(() => {
          const fb = FALLBACK_FRAME_FEET_PARAMS[currentFeetType];
          return (
            <ModelOverrideControl
              visible={advancedMode}
              idPrefix="ov-frame-feet"
              title="Benchtop Feet"
              group="frame_feet"
              spec={spec}
              sim={sim}
              update={update}
              note={
                currentFeetType === "rigid_bolted"
                  ? "0 N/mm = rigidly anchored to benchtop; enter positive stiffness to model compliant feet."
                  : undefined
              }
              fields={[
                {
                  key: "k_axial_n_per_mm",
                  label: "Vertical k_z",
                  unit: "N/mm",
                  min: 0,
                  max: 100000,
                  step: 10,
                  decimals: 0,
                  fallbackBaseline: frameFeetCatalogEntry?.k_axial_n_per_mm ?? fb.k_axial_n_per_mm,
                  tooltip: "Per-foot vertical compression stiffness",
                },
                {
                  key: "k_lateral_n_per_mm",
                  label: "Lateral k_xy",
                  unit: "N/mm",
                  min: 0,
                  max: 100000,
                  step: 5,
                  decimals: 0,
                  fallbackBaseline: frameFeetCatalogEntry?.k_lateral_n_per_mm ?? fb.k_lateral_n_per_mm,
                  tooltip: "Per-foot horizontal shear stiffness",
                },
                {
                  key: "loss_factor",
                  label: "Loss Factor η",
                  unit: "tan δ",
                  min: 0,
                  max: 1.5,
                  step: 0.02,
                  decimals: 2,
                  fallbackBaseline: frameFeetCatalogEntry?.loss_factor ?? fb.loss_factor,
                  tooltip: "Viscoelastic elastomer / suspension-line loss factor tan(δ) = 2·ζ_mount",
                },
                {
                  key: "damping_delta",
                  label: "Extra Δζ",
                  unit: "ζ",
                  min: 0,
                  max: 0.08,
                  step: 0.002,
                  decimals: 3,
                  fallbackBaseline: frameFeetCatalogEntry?.damping_delta ?? fb.damping_delta,
                  tooltip: "Optional additive damping ratio override relative to catalog baseline",
                },
                {
                  key: "base_mass_kg",
                  label: "Base Mass",
                  unit: "kg",
                  min: 0,
                  max: 200,
                  step: 1,
                  decimals: 1,
                  fallbackBaseline: frameFeetCatalogEntry?.base_mass_kg ?? fb.base_mass_kg,
                  tooltip: "Inertial base mass rigidly coupled to bottom frame (e.g. concrete paver)",
                },
              ]}
            />
          );
        })()}
      </div>

      {currentFeetType !== "suspended_lines" && (
        <div className="field-row stack">
          <label htmlFor="df-bench-surface-60">Workbench / Table Surface</label>
          <select
            id="df-bench-surface-60"
            value={spec.frame.bench_surface ?? "rigid"}
            onChange={(e) => {
              const nextVal = e.target.value as BenchSurfaceType;
              const prevVal = spec.frame.bench_surface ?? "rigid";
              const prevLbl =
                BENCH_SURFACE_OPTIONS.find((o) => o.id === prevVal)?.shortLabel ?? prevVal;
              const nextLbl =
                BENCH_SURFACE_OPTIONS.find((o) => o.id === nextVal)?.shortLabel ?? nextVal;
              update((d) => {
                d.frame.bench_surface = nextVal;
              }, `Bench Surface: ${prevLbl} → ${nextLbl}`);
            }}
          >
            {BENCH_SURFACE_OPTIONS.map((opt) => {
              const catItem = catalog.bench_surfaces?.find((b) => b.id === opt.id);
              return (
                <option key={opt.id} value={opt.id}>
                  {catItem?.name ?? opt.label}
                </option>
              );
            })}
          </select>
          {showHints && (
            <div className="hint-line">
              {catalog.bench_surfaces?.find(
                (b) => b.id === (spec.frame.bench_surface ?? "rigid")
              )?.notes ||
                BENCH_SURFACE_OPTIONS.find(
                  (o) => o.id === (spec.frame.bench_surface ?? "rigid")
                )?.hint}
            </div>
          )}
        </div>
      )}

      {currentFeetType === "suspended_lines" && (
        <div className="field-grid-2 stack">
          <div className="field-row">
            <label htmlFor="df-suspension-line-61">Suspension Line</label>
            <select
              id="df-suspension-line-61"
              value={spec.frame.suspension_line ?? "paracord_550"}
              title="Line material sets vertical bounce and tilt stiffness; pendulum sway depends only on length"
              onChange={(e) => {
                const nextVal = e.target.value as SuspensionLineType;
                const prevVal = spec.frame.suspension_line ?? "paracord_550";
                update((d) => {
                  d.frame.suspension_line = nextVal;
                }, `Suspension Line: ${suspensionLineName(prevVal)} → ${suspensionLineName(nextVal)}`);
              }}
            >
              {suspensionLineOptions.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.name}
                </option>
              ))}
            </select>
          </div>
          <div className="field-row">
            <label htmlFor="df-suspension-length-62">Line Length (mm)</label>
            <input
              id="df-suspension-length-62"
              type="number"
              min={50}
              max={5000}
              step={50}
              value={suspensionLengthDraft}
              title="Free length from the overhead anchor to each top frame corner"
              onChange={(e) => setSuspensionLengthDraft(e.target.value)}
              onBlur={() => commitSuspensionLength(suspensionLengthDraft)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  commitSuspensionLength(suspensionLengthDraft);
                  e.currentTarget.blur();
                }
              }}
            />
          </div>
        </div>
      )}

      {advancedMode && (
        <>
          <div className="field-grid-2 wide-last">
            <div className="field-row">
              <label htmlFor="df-ballast-mass-63">Frame Ballast (kg)</label>
              <input
                id="df-ballast-mass-63"
                type="number"
                min={0}
                max={200}
                step={0.5}
                value={ballastMassDraft}
                title="Extra dead weight fastened to the frame: steel plate, spool on top, sandbags"
                onChange={(e) => setBallastMassDraft(e.target.value)}
                onBlur={() => commitBallastMass(ballastMassDraft)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    commitBallastMass(ballastMassDraft);
                    e.currentTarget.blur();
                  }
                }}
              />
            </div>
            <div className="field-row">
              <label htmlFor="df-ballast-location-64">Ballast Location</label>
              <select
                id="df-ballast-location-64"
                value={spec.frame.ballast_location ?? "base"}
                onChange={(e) => {
                  const nextVal = e.target.value as FrameBallastLocationType;
                  const prevVal = spec.frame.ballast_location ?? "base";
                  update((d) => {
                    d.frame.ballast_location = nextVal;
                  }, `Ballast Location: ${ballastLocationLabel(prevVal)} → ${ballastLocationLabel(nextVal)}`);
                }}
              >
                {BALLAST_LOCATION_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
          </div>
          {showHints && (spec.frame.ballast_mass_kg ?? 0) > 0 && currentFeetType === "rigid_bolted" && (
            <div className="hint-line">
              {(spec.frame.ballast_location ?? "base") === "base"
                ? "Base ballast on a rigidly bolted frame does not change its dynamics."
                : "Ballast above the base lowers the frame's racking modes."}
            </div>
          )}
        </>
      )}

      {mountDyn && (
        <div className="sub-block">
          <div className="sub-block-title">
            <span>Mount Dynamics</span>
            <span className="sub-block-tag">{mountDyn.total_mass_kg.toFixed(1)} kg</span>
          </div>
          <div className="hint-line">
            {mountDyn.rigid_body_modes
              .map((m) => {
                const hz = m.frequency_hz < 10 ? m.frequency_hz.toFixed(2) : m.frequency_hz.toFixed(0);
                const zTag = m.damping_ratio != null ? ` (ζ=${m.damping_ratio.toFixed(2)})` : "";
                return `${m.label} ${hz} Hz${zTag}`;
              })
              .join(" · ")}
          </div>
          <div className="hint-line">
            Frame recoil per mm of travel: X {mountDyn.x.frame_recoil_um_per_mm.toFixed(0)} µm, Y{" "}
            {mountDyn.y.frame_recoil_um_per_mm.toFixed(0)} µm
          </div>
          {(mountDyn.x.coupled_damping_delta != null || mountDyn.y.coupled_damping_delta != null) && (
            <div className="hint-line">
              Coupled mount damping Δζ: X{" "}
              {(mountDyn.x.coupled_damping_delta ?? 0) >= 0 ? "+" : ""}
              {(mountDyn.x.coupled_damping_delta ?? 0).toFixed(4)}
              {mountDyn.x.mount_energy_share_pct != null && mountDyn.x.mount_energy_share_pct > 0.05
                ? ` (${mountDyn.x.mount_energy_share_pct.toFixed(1)}% share)`
                : ""}
              , Y {(mountDyn.y.coupled_damping_delta ?? 0) >= 0 ? "+" : ""}
              {(mountDyn.y.coupled_damping_delta ?? 0).toFixed(4)}
              {mountDyn.y.mount_energy_share_pct != null && mountDyn.y.mount_energy_share_pct > 0.05
                ? ` (${mountDyn.y.mount_energy_share_pct.toFixed(1)}% share)`
                : ""}
              {mountDyn.isolator_loss_factor_at_drive_hz != null
                ? ` · η_drv=${mountDyn.isolator_loss_factor_at_drive_hz.toFixed(2)}`
                : ""}
            </div>
          )}
          {mountDyn.structure_borne_isolation_db != null && (
            <div className="hint-line">
              Structure-borne isolation:{" "}
              {mountDyn.structure_borne_isolation_db > 0 ? "+" : ""}
              {mountDyn.structure_borne_isolation_db.toFixed(1)} dB
              {mountDyn.estimated_table_noise_delta_db != null
                ? ` (est. ${mountDyn.estimated_table_noise_delta_db > 0 ? "+" : ""}${mountDyn.estimated_table_noise_delta_db.toFixed(1)} dB room noise vs bare wood desk)`
                : ""}
            </div>
          )}
          {mountDyn.stability && (
            <div
              className={
                mountDyn.stability.load_window_status === "overloaded" ||
                mountDyn.stability.walking_risk ||
                mountDyn.stability.tipping_risk ||
                mountDyn.stability.stroke_limit_risk
                  ? "hint-line danger"
                  : "hint-line"
              }
            >
              Load: {mountDyn.stability.per_foot_load_n.toFixed(1)} N/foot
              {mountDyn.stability.load_min_n != null && mountDyn.stability.load_max_n != null
                ? ` (${mountDyn.stability.load_window_status}, rated ${mountDyn.stability.load_min_n.toFixed(0)}–${mountDyn.stability.load_max_n.toFixed(0)} N)`
                : ""}
              {mountDyn.stability.slip_safety_factor != null
                ? ` · Slip SF ${mountDyn.stability.slip_safety_factor.toFixed(1)}`
                : ""}
              {mountDyn.stability.tipping_safety_factor != null
                ? ` · Tip SF ${mountDyn.stability.tipping_safety_factor.toFixed(1)}`
                : ""}
              {mountDyn.stability.max_lateral_stroke_mm != null
                ? ` · Glide ${mountDyn.stability.peak_recoil_stroke_mm.toFixed(2)}/${mountDyn.stability.max_lateral_stroke_mm.toFixed(1)} mm`
                : ""}
            </div>
          )}
          {mountDyn.suspension && (
            <div
              className={
                mountDyn.suspension.safety_factor < mountDyn.suspension.design_factor
                  ? "hint-line danger"
                  : "hint-line"
              }
            >
              Line tension {mountDyn.suspension.line_tension_n.toFixed(0)} N each, safety factor{" "}
              {mountDyn.suspension.safety_factor.toFixed(1)} (needs{" "}
              {mountDyn.suspension.design_factor.toFixed(0)}), static stretch{" "}
              {mountDyn.suspension.static_stretch_mm.toFixed(1)} mm
            </div>
          )}
          {showHints &&
            mountDyn.notes.map((note) => (
              <div key={note} className="hint-line">
                {note}
              </div>
            ))}
        </div>
      )}

      {advancedMode && (
      <details className="sub-accordion">
        <summary>
          <span>Advanced Frame (Joints &amp; Cavity Fill)</span>
          <span className="sub-accordion-tag">
            {CORNER_JOINT_OPTIONS.find((o) => o.id === currentCornerJoint)?.shortLabel ??
              currentCornerJoint}{" "}
            · {selectedFilling.short_name}
          </span>
        </summary>
        <div className="sub-accordion-body">
          <div className="field-row">
            <label htmlFor="df-corner-joint-type-17">Corner Joint Type</label>
            <select id="df-corner-joint-type-17"
              value={currentCornerJoint}
              onChange={(e) => {
                const nextVal = e.target.value as CornerJointType;
                const prevLbl =
                  CORNER_JOINT_OPTIONS.find((o) => o.id === currentCornerJoint)?.shortLabel ??
                  currentCornerJoint;
                const nextLbl =
                  CORNER_JOINT_OPTIONS.find((o) => o.id === nextVal)?.shortLabel ?? nextVal;
                const hadOv = Boolean(
                  spec.model_overrides?.corner_joint &&
                    Object.values(spec.model_overrides.corner_joint).some((v) => v != null)
                );
                update(
                  (d) => {
                    d.frame.corner_joint_type = nextVal;
                    clearModelOverrideGroup(d, "corner_joint");
                  },
                  `Corner Joint: ${prevLbl} → ${nextLbl}${hadOv ? " (override reset)" : ""}`
                );
              }}
            >
              {CORNER_JOINT_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
            {(() => {
              const catJoint = catalog.corner_joints?.find((c) => c.id === currentCornerJoint);
              const fb = FALLBACK_CORNER_JOINT_PARAMS[currentCornerJoint];
              return (
                <ModelOverrideControl
                  visible={advancedMode}
                  idPrefix="ov-corner-joint"
                  title="Corner Joint"
                  group="corner_joint"
                  spec={spec}
                  sim={sim}
                  update={update}
                  fields={[
                    {
                      key: "k_t_n_per_mm",
                      label: "Translational k",
                      unit: "N/mm",
                      min: 10,
                      max: 100000000,
                      step: 500,
                      decimals: 0,
                      fallbackBaseline: catJoint?.k_t_n_per_mm ?? fb.k_t_n_per_mm,
                      tooltip: "Corner joint translational shear/axial spring stiffness",
                    },
                    {
                      key: "k_r_inplane_nm_rad",
                      label: "In-Plane k_r",
                      unit: "N·m/rad",
                      min: 10,
                      max: 10000000000,
                      step: 500,
                      decimals: 0,
                      fallbackBaseline: catJoint?.k_r_inplane_nm_rad ?? fb.k_r_inplane_nm_rad,
                      tooltip: "In-plane bending moment stiffness of each frame corner joint",
                    },
                    {
                      key: "k_r_torsion_nm_rad",
                      label: "Torsion k_t",
                      unit: "N·m/rad",
                      min: 10,
                      max: 10000000000,
                      step: 500,
                      decimals: 0,
                      fallbackBaseline: catJoint?.k_r_torsion_nm_rad ?? fb.k_r_torsion_nm_rad,
                      tooltip: "Out-of-plane / torsional rotational stiffness of each frame corner joint",
                    },
                    {
                      key: "damping_delta",
                      label: "Joint Damping",
                      unit: "ζ",
                      min: 0,
                      max: 0.15,
                      step: 0.001,
                      decimals: 3,
                      fallbackBaseline: catJoint?.damping_delta ?? fb.damping_delta,
                      tooltip: "Iwan micro-slip modal damping increment contributed by corner joints",
                    },
                  ]}
                />
              );
            })()}
          </div>

          <div className="field-row">
            <label htmlFor="df-extrusion-cavity-filling-18">
              <span>Extrusion Cavity Filling</span>
              <span
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 4,
                  color: currentFillingId !== "none" ? "var(--accent)" : "var(--muted)",
                  fontWeight: 500,
                }}
              >
                <span
                  className="swatch-dot"
                  style={{ background: selectedFilling.color_hex }}
                />
                {selectedFilling.short_name}
              </span>
            </label>
            <select id="df-extrusion-cavity-filling-18"
              value={currentFillingId}
              onChange={(e) => {
                const nextId = e.target.value as ExtrusionFillingType;
                const nextItem =
                  extrusionFillings.find((f) => f.id === nextId) ?? extrusionFillings[0];
                const hadOv = Boolean(
                  spec.model_overrides?.extrusion_filling &&
                    Object.values(spec.model_overrides.extrusion_filling).some((v) => v != null)
                );
                update(
                  (d) => {
                    d.frame.extrusion_filling = nextId;
                    clearModelOverrideGroup(d, "extrusion_filling");
                  },
                  `Extrusion Fill: ${selectedFilling.short_name} → ${nextItem.short_name}${hadOv ? " (override reset)" : ""}`
                );
              }}
            >
              {extrusionFillings.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.name}
                </option>
              ))}
            </select>
            <div className="inline-readout-strip">
              {currentFillingId === "none" ? (
                <>
                  <span>Hollow extrusion</span>
                  <span>·</span>
                  <span>ζ = {fillingDampingRatio.toFixed(3)}</span>
                  <span>·</span>
                  <span>Base stiffness</span>
                </>
              ) : (
                <>
                  <strong>+{fillingAddedMassKg.toFixed(2)} kg fill</strong>
                  <span>·</span>
                  <span>ζ = {fillingDampingRatio.toFixed(3)}</span>
                  <span>·</span>
                  <span
                    style={{
                      color: selectedFilling.bonded ? "var(--accent)" : "var(--green)",
                    }}
                  >
                    {selectedFilling.bonded ? "Bonded +EI" : "Granular Damping"}
                  </span>
                </>
              )}
            </div>
            {showHints && (
              <div className="hint-line">
                Fillings apply to stationary frame extrusions only (never the moving X-beam).
                Epoxy granite &amp; UHPC bond to cavity walls (+EI + damping); sand &amp;
                lead shot damp resonance without raising moving mass.
              </div>
            )}
            <ModelOverrideControl
              visible={advancedMode}
              idPrefix="ov-extrusion-filling"
              title="Extrusion Cavity Fill"
              group="extrusion_filling"
              spec={spec}
              sim={sim}
              update={update}
              fields={[
                {
                  key: "density_kg_m3",
                  label: "Density",
                  unit: "kg/m³",
                  min: 0,
                  max: 15000,
                  step: 50,
                  decimals: 0,
                  fallbackBaseline: selectedFilling.density_kg_m3,
                  tooltip: "Bulk density of material packed inside extrusion hollow core",
                },
                {
                  key: "youngs_modulus_gpa",
                  label: "Core E",
                  unit: "GPa",
                  min: 0,
                  max: 120,
                  step: 0.5,
                  decimals: 2,
                  fallbackBaseline: Number((selectedFilling.youngs_modulus_pa / 1e9).toFixed(2)),
                  tooltip: "Elastic modulus of cured cavity core (used when bonded to walls)",
                },
                {
                  key: "damping_boost",
                  label: "Damping Boost",
                  unit: "ζ",
                  min: 0,
                  max: 0.2,
                  step: 0.002,
                  decimals: 3,
                  fallbackBaseline: selectedFilling.damping_boost,
                  tooltip: "Added structural modal damping ratio from granular or resin fill",
                },
                {
                  key: "bonded",
                  label: "Bonded to Cavity Walls (+EI)",
                  type: "boolean",
                  fallbackBaseline: selectedFilling.bonded,
                  tooltip: "When enabled, core modulus adds composite bending stiffness to frame beams",
                },
              ]}
            />
          </div>

          {(spec.architecture === "corexy" || spec.architecture === "box_cartesian") && (
            <div className="field-row">
              <label className="checkbox-row">
                <input
                  id="df-rear-bottom-extrusion-27"
                  type="checkbox"
                  checked={spec.frame.rear_bottom_extrusion ?? true}
                  onChange={(e) => {
                    const nextVal = e.target.checked;
                    update(
                      (d) => {
                        d.frame.rear_bottom_extrusion = nextVal;
                      },
                      nextVal
                        ? "Rear Bottom Extrusion: Removed → Installed"
                        : "Rear Bottom Extrusion: Installed → Removed"
                    );
                  }}
                />
                <span>Rear Bottom Extrusion</span>
              </label>
              {showHints && (
                <div className="hint-line">
                  Closes the rear lower frame loop for torsional rigidity; uncheck for rear-pass-through
                  or under-bed electronics clearance.
                </div>
              )}
            </div>
          )}
        </div>
      </details>
      )}

      <div className="sub-block">
        <div className="sub-block-title">
          <span>Structural &amp; Enclosure Panels</span>
          {panelsEnabled && (
            <span className="sub-block-tag">
              {currentPanelThickness}mm {panelMaterialShort(currentPanelMaterial)}
              {(spec.architecture === "corexy" || spec.architecture === "box_cartesian") && !topPanelInstalled ? " · No Top" : ""}
            </span>
          )}
        </div>

        {showHints && (
          <div className="hint-line">
            Bolted aluminum sheet acts as a shear wall and helps the frame stay square under load.
          </div>
        )}

        <div className="field-row">
          <label htmlFor="df-panel-mounting-19">Panel Mounting</label>
          <select id="df-panel-mounting-19"
            value={effectivePanelMounting}
            onChange={(e) => {
              const nextMount = e.target.value as PrinterSpecData["frame"]["panel_mounting"];
              const prevDesc = formatPanelSummary(spec.frame);
              const nextFrame: PrinterSpecData["frame"] = {
                ...spec.frame,
                enclosed_panels: nextMount !== "none",
                panel_mounting: nextMount,
                panel_material: spec.frame.panel_material || "acrylic_pmma",
                panel_thickness_mm: spec.frame.panel_thickness_mm || 3,
              };
              const nextDesc = formatPanelSummary(nextFrame);
              update(
                (d) => {
                  d.frame.enclosed_panels = nextMount !== "none";
                  d.frame.panel_mounting = nextMount;
                  if (!d.frame.panel_material) d.frame.panel_material = "acrylic_pmma";
                  if (!d.frame.panel_thickness_mm) d.frame.panel_thickness_mm = 3;
                },
                `Panels: ${prevDesc} → ${nextDesc}`
              );
            }}
          >
            <option value="none">Open (No Panels)</option>
            <option value="clip_enclosure">Clip-In Enclosure</option>
            <option value="bolted_structural">Bolted Structural Panels</option>
          </select>
        </div>

        {panelsEnabled &&
          (() => {
            type PanelFace = "rear" | "left" | "right" | "top";
            const overrides = spec.frame.panel_overrides ?? {};
            const mixedPanelsEnabled =
              (spec.architecture === "corexy" || spec.architecture === "box_cartesian") &&
              (Boolean(spec.frame.side_panel_material) ||
                Object.values(overrides).some(
                  (ov) => Boolean(ov?.material) || ov?.thickness_mm != null
                ));

            const resolveFace = (face: PanelFace): { mat: string; thick: number } => {
              const ov = overrides[face];
              const mat =
                ov?.material ||
                ((face === "left" || face === "right") && spec.frame.side_panel_material
                  ? spec.frame.side_panel_material
                  : currentPanelMaterial);
              const thick =
                ov?.thickness_mm != null ? ov.thickness_mm : currentPanelThickness;
              return { mat, thick };
            };

            const faceRows: Array<{ face: PanelFace; label: string }> = [
              { face: "rear", label: "Rear Panel Material" },
              { face: "left", label: "Left Side Material" },
              { face: "right", label: "Right Side Material" },
              ...(topPanelInstalled ? [{ face: "top" as const, label: "Top Panel Material" }] : []),
            ];

            return (
              <>
                {!mixedPanelsEnabled && (
                  <div className="field-grid-2 wide-first">
                    <div className="field-row">
                      <label htmlFor="df-panel-material-20">Panel Material</label>
                      <select
                        id="df-panel-material-20"
                        value={currentPanelMaterial}
                        onChange={(e) => {
                          const nextMat = e.target.value;
                          const prevDesc = formatPanelSummary(spec.frame);
                          const nextDesc = formatPanelSummary({
                            ...spec.frame,
                            panel_material: nextMat,
                          });
                          update(
                            (d) => {
                              d.frame.panel_material = nextMat;
                            },
                            `Panels: ${prevDesc} → ${nextDesc}`
                          );
                        }}
                      >
                        {!PANEL_MATERIALS.some((pm) => pm.id === currentPanelMaterial) && (
                          <option value={currentPanelMaterial}>
                            {materialLabel(currentPanelMaterial)} (Custom)
                          </option>
                        )}
                        {PANEL_MATERIALS.map((pm) => (
                          <option key={pm.id} value={pm.id}>
                            {pm.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field-row">
                      <label htmlFor="df-thickness-mm-21">Thickness (mm)</label>
                      <select
                        id="df-thickness-mm-21"
                        value={currentPanelThickness}
                        onChange={(e) => {
                          const nextThick = Number(e.target.value);
                          if (!Number.isFinite(nextThick) || nextThick <= 0) return;
                          const prevDesc = formatPanelSummary(spec.frame);
                          const nextDesc = formatPanelSummary({
                            ...spec.frame,
                            panel_thickness_mm: nextThick,
                          });
                          update(
                            (d) => {
                              d.frame.panel_thickness_mm = nextThick;
                            },
                            `Panels: ${prevDesc} → ${nextDesc}`
                          );
                        }}
                      >
                        {thicknessChoices.map((mm) => (
                          <option key={mm} value={mm}>
                            {mm} mm
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                )}

                {(spec.architecture === "corexy" || spec.architecture === "box_cartesian") && (
                  <label className="checkbox-row" style={{ marginTop: 4 }}>
                    <input
                      type="checkbox"
                      checked={mixedPanelsEnabled}
                      onChange={(e) => {
                        const enabled = e.target.checked;
                        update(
                          (d) => {
                            if (enabled) {
                              const rear = resolveFace("rear");
                              const left = resolveFace("left");
                              const right = resolveFace("right");
                              const top = resolveFace("top");
                              d.frame.panel_overrides = {
                                rear: { material: rear.mat, thickness_mm: rear.thick },
                                left: { material: left.mat, thickness_mm: left.thick },
                                right: { material: right.mat, thickness_mm: right.thick },
                                top: { material: top.mat, thickness_mm: top.thick },
                              };
                              d.frame.side_panel_material = null;
                            } else {
                              d.frame.panel_overrides = {};
                              d.frame.side_panel_material = null;
                            }
                          },
                          enabled
                            ? "Panels: Uniform → Mixed Panel Materials"
                            : "Panels: Mixed → Uniform Panel Material"
                        );
                      }}
                    />
                    <span>Mixed Panel Materials</span>
                  </label>
                )}

                {mixedPanelsEnabled && (
                  <div className="sub-block">
                    {faceRows.map(({ face, label }) => {
                      const { mat, thick } = resolveFace(face);
                      const faceThicknessChoices = thicknessChoices.includes(thick)
                        ? thicknessChoices
                        : [...thicknessChoices, thick].sort((a, b) => a - b);
                      const matId = `df-panel-${face}-material`;
                      const thickId = `df-panel-${face}-thickness`;
                      return (
                        <div key={face} className="field-grid-2 wide-first">
                          <div className="field-row">
                            <label htmlFor={matId}>{label}</label>
                            <select
                              id={matId}
                              value={mat}
                              onChange={(e) => {
                                const nextMat = e.target.value;
                                update(
                                  (d) => {
                                    const nextOv = { ...(d.frame.panel_overrides ?? {}) };
                                    for (const f of ["rear", "left", "right", "top"] as const) {
                                      const cur = resolveFace(f);
                                      nextOv[f] = nextOv[f] ?? {
                                        material: cur.mat,
                                        thickness_mm: cur.thick,
                                      };
                                    }
                                    nextOv[face] = {
                                      ...nextOv[face],
                                      material: nextMat,
                                    };
                                    d.frame.panel_overrides = nextOv;
                                    d.frame.side_panel_material = null;
                                    if (face === "rear") {
                                      d.frame.panel_material = nextMat;
                                    }
                                  },
                                  `${label}: ${materialLabel(mat)} → ${materialLabel(nextMat)}`
                                );
                              }}
                            >
                              {!PANEL_MATERIALS.some((pm) => pm.id === mat) && (
                                <option value={mat}>{materialLabel(mat)} (Custom)</option>
                              )}
                              {PANEL_MATERIALS.map((pm) => (
                                <option key={pm.id} value={pm.id}>
                                  {pm.label}
                                </option>
                              ))}
                            </select>
                          </div>
                          <div className="field-row">
                            <label htmlFor={thickId}>Thickness (mm)</label>
                            <select
                              id={thickId}
                              value={thick}
                              onChange={(e) => {
                                const nextThick = Number(e.target.value);
                                if (!Number.isFinite(nextThick) || nextThick <= 0) return;
                                update(
                                  (d) => {
                                    const nextOv = { ...(d.frame.panel_overrides ?? {}) };
                                    for (const f of ["rear", "left", "right", "top"] as const) {
                                      const cur = resolveFace(f);
                                      nextOv[f] = nextOv[f] ?? {
                                        material: cur.mat,
                                        thickness_mm: cur.thick,
                                      };
                                    }
                                    nextOv[face] = {
                                      ...nextOv[face],
                                      thickness_mm: nextThick,
                                    };
                                    d.frame.panel_overrides = nextOv;
                                    d.frame.side_panel_material = null;
                                    if (face === "rear") {
                                      d.frame.panel_thickness_mm = nextThick;
                                    }
                                  },
                                  `${label.replace(" Material", "")}: ${thick} mm → ${nextThick} mm`
                                );
                              }}
                            >
                              {faceThicknessChoices.map((mm) => (
                                <option key={mm} value={mm}>
                                  {mm} mm
                                </option>
                              ))}
                            </select>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </>
            );
          })()}

        {(spec.architecture === "corexy" || spec.architecture === "box_cartesian") && panelsEnabled && (
          <label className="checkbox-row" style={{ marginTop: 4 }}>
            <input
              type="checkbox"
              checked={topPanelInstalled}
              onChange={(e) => {
                const nextVal = e.target.checked;
                update(
                  (d) => {
                    d.frame.top_panel = nextVal;
                  },
                  nextVal
                    ? "Top Panel: Open Top → Installed"
                    : "Top Panel: Installed → Open Top"
                );
              }}
            />
            <span>Include Top Panel</span>
          </label>
        )}

        {(spec.architecture === "corexy" || spec.architecture === "box_cartesian") &&
          panelsEnabled &&
          effectivePanelMounting === "bolted_structural" && (
            <div className="gantry-bolt-block">
              {isFlyingGantry ? (
                <>
                  <label className="checkbox-row disabled">
                    <input type="checkbox" checked={false} disabled />
                    <span>Bolt Panels Directly to Fixed Gantry Beams</span>
                  </label>
                  <div className="hint-line warn">
                    Unavailable on Flying Gantry (Voron 2.4) — the XY gantry moves up/down in Z, so
                    panels can only bolt to the outer cube.
                  </div>
                </>
              ) : (
                <>
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={boltPanelsToGantry}
                      onChange={(e) => {
                        const nextVal = e.target.checked;
                        update(
                          (d) => {
                            d.frame.bolt_panels_to_gantry = nextVal;
                          },
                          nextVal
                            ? "Panel Bolts: Outer Frame Only → Bolted to Fixed Gantry"
                            : "Panel Bolts: Bolted to Fixed Gantry → Outer Frame Only"
                        );
                      }}
                    />
                    <span>Bolt Panels Directly to Fixed Gantry Beams</span>
                  </label>
                  {showHints && (
                    <div className="hint-line">
                      Ties side &amp; rear panels straight into the fixed Y-rail and rear motor
                      extrusions for a major stiffness &amp; resonance boost.
                    </div>
                  )}
                </>
              )}
            </div>
          )}

        {panelsEnabled &&
          effectivePanelMounting === "bolted_structural" &&
          (() => {
            const spacerMaterialList =
              currentSpacerMode === "soft_gasket"
                ? PANEL_GASKET_MATERIALS
                : PANEL_RIGID_SPACER_MATERIALS;
            const thicknessLabel =
              currentSpacerMode === "soft_gasket"
                ? "Gasket Thickness (mm)"
                : currentSpacerMode === "bolt_standoffs"
                  ? "Standoff Height (mm)"
                  : "Spacer Thickness (mm)";
            const effectiveCompPct = Math.max(
              10,
              Math.min(maxGasketCompPct, gasketCompressionPctDraft)
            );
            // Matches backend shell_mitc4.py: t_eff = max(t_nom * (1 - comp_eff), 0.25 mm)
            const effectiveCompressedGapMm = Math.max(
              0.25,
              spacerThicknessDraft * (1 - effectiveCompPct / 100)
            );

            return (
              <div className="sub-block">
                <div className="field-row">
                  <label
                    htmlFor="df-panel-spacer-mode"
                    title="Interface between frame extrusions and bolted panels: flush metal-to-panel contact, cranked-down foam/elastomer gasket, continuous stiff spacer strip, or discrete cylindrical bolt standoffs."
                  >
                    Panel Spacer / Gasket
                  </label>
                  <select
                    id="df-panel-spacer-mode"
                    value={currentSpacerMode}
                    onChange={(e) => {
                      const nextMode = e.target.value as PanelSpacerMode;
                      const prevDesc = formatPanelSummary(spec.frame);
                      let nextMat = spec.frame.panel_spacer_material;
                      let nextThick = spec.frame.panel_spacer_thickness_mm ?? 3.0;
                      let nextComp = spec.frame.panel_gasket_compression ?? 0.5;

                      if (nextMode === "soft_gasket") {
                        if (!nextMat || !PANEL_GASKET_MATERIAL_IDS.has(nextMat)) {
                          nextMat = "epdm_foam_gasket";
                          nextThick = 3.0;
                          nextComp = 0.5;
                        }
                      } else if (nextMode === "continuous_strip") {
                        if (!nextMat || !PANEL_RIGID_SPACER_MATERIAL_IDS.has(nextMat)) {
                          nextMat = "g10_fr4";
                          nextThick = 3.0;
                        }
                      } else if (nextMode === "bolt_standoffs") {
                        if (!nextMat || !PANEL_RIGID_SPACER_MATERIAL_IDS.has(nextMat)) {
                          nextMat = "aluminum_6061_t6";
                          nextThick = 5.0;
                        }
                      }

                      const nextDesc = formatPanelSummary({
                        ...spec.frame,
                        panel_spacer_mode: nextMode,
                        panel_spacer_material: nextMat,
                        panel_spacer_thickness_mm: nextThick,
                        panel_gasket_compression: nextComp,
                      });
                      update(
                        (d) => {
                          d.frame.panel_spacer_mode = nextMode;
                          if (nextMode !== "none") {
                            d.frame.panel_spacer_material = nextMat;
                            d.frame.panel_spacer_thickness_mm = nextThick;
                            if (nextMode === "soft_gasket") {
                              d.frame.panel_gasket_compression = nextComp;
                            }
                          }
                        },
                        `Panels: ${prevDesc} → ${nextDesc}`
                      );
                    }}
                  >
                    <option value="none">None (Flush Bolted)</option>
                    <option value="soft_gasket">Soft Gasket (Cranked Down)</option>
                    <option value="continuous_strip">Continuous Stiff Strip</option>
                    <option value="bolt_standoffs">Discrete Bolt Standoffs</option>
                  </select>
                </div>

                {currentSpacerMode !== "none" && (
                  <>
                    <div className="field-row">
                      <label htmlFor="df-panel-spacer-material">
                        {currentSpacerMode === "soft_gasket" ? "Gasket Material" : "Spacer Material"}
                      </label>
                      <select
                        id="df-panel-spacer-material"
                        value={currentSpacerMaterial}
                        onChange={(e) => {
                          const nextMat = e.target.value;
                          const prevDesc = formatPanelSummary(spec.frame);
                          const nextMaxComp =
                            currentSpacerMode === "soft_gasket"
                              ? gasketMaxCompPct(nextMat) / 100
                              : null;
                          const clampedComp =
                            nextMaxComp != null
                              ? Math.min(specGasketCompression, nextMaxComp)
                              : spec.frame.panel_gasket_compression;
                          if (nextMaxComp != null && clampedComp != null) {
                            setGasketCompressionPctDraft(Math.round(clampedComp * 100));
                          }
                          const nextDesc = formatPanelSummary({
                            ...spec.frame,
                            panel_spacer_material: nextMat,
                            ...(nextMaxComp != null ? { panel_gasket_compression: clampedComp } : {}),
                          });
                          update(
                            (d) => {
                              d.frame.panel_spacer_material = nextMat;
                              if (nextMaxComp != null && clampedComp != null) {
                                d.frame.panel_gasket_compression = clampedComp;
                              }
                            },
                            `Panels: ${prevDesc} → ${nextDesc}`
                          );
                        }}
                      >
                        {!spacerMaterialList.some((m) => m.id === currentSpacerMaterial) && (
                          <option value={currentSpacerMaterial}>
                            {materialLabel(currentSpacerMaterial)} (Custom)
                          </option>
                        )}
                        {spacerMaterialList.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="slider-row">
                      <label htmlFor="df-panel-spacer-thickness">{thicknessLabel}</label>
                      <div className="tension-control-row">
                        <input
                          id="df-panel-spacer-thickness"
                          type="range"
                          min={0.5}
                          max={15}
                          step={0.5}
                          value={Math.max(0.5, Math.min(15, spacerThicknessDraft))}
                          onChange={(e) =>
                            handleSpacerThicknessSliderChange(Number(e.target.value))
                          }
                          onPointerUp={() => commitSpacerThickness(spacerThicknessDraft)}
                          onKeyUp={() => commitSpacerThickness(spacerThicknessDraft)}
                        />
                        <input
                          aria-label={`${thicknessLabel} value`}
                          type="number"
                          className="tension-num-input"
                          min={0.5}
                          max={15}
                          step={0.5}
                          value={spacerThicknessDraft}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (!Number.isFinite(v)) return;
                            setSpacerThicknessDraft(v);
                            if (v >= 0.5 && v <= 15) commitSpacerThickness(v);
                          }}
                          onBlur={() => commitSpacerThickness(spacerThicknessDraft)}
                        />
                      </div>
                    </div>

                    {currentSpacerMode === "soft_gasket" && (
                      <div className="slider-row">
                        <label
                          htmlFor="df-panel-gasket-compression"
                          title={`Fraction of uncompressed gasket thickness squished when panel bolts are tightened down (max ${maxGasketCompPct}% for ${panelSpacerMaterialShort(currentSpacerMaterial)}).`}
                        >
                          <span>Gasket Compression (%)</span>
                          <span className="tension-readout">
                            <strong>{effectiveCompPct}%</strong>
                            <span className="kpi-sub">
                              {effectiveCompressedGapMm.toFixed(2)} mm compressed
                            </span>
                          </span>
                        </label>
                        <input
                          id="df-panel-gasket-compression"
                          type="range"
                          min={10}
                          max={maxGasketCompPct}
                          step={5}
                          value={effectiveCompPct}
                          onChange={(e) =>
                            handleGasketCompressionSliderChange(Number(e.target.value))
                          }
                          onPointerUp={() => commitGasketCompressionPct(effectiveCompPct)}
                          onKeyUp={() => commitGasketCompressionPct(effectiveCompPct)}
                        />
                      </div>
                    )}
                  </>
                )}
              </div>
            );
          })()}

        <div className="slider-row" style={{ marginTop: 4 }}>
          <label htmlFor="df-chamber-temp-c-22">
            <span>Chamber Temp (°C)</span>
            <span className="tension-readout">
              <strong style={{ color: chamberTempDraft >= 55 ? "var(--amber)" : "var(--text)" }}>
                {chamberTempDraft} °C
              </strong>
              <span className="kpi-sub">
                {chamberTempDraft <= 25 ? "ambient" : `ΔT +${chamberTempDraft - 25} K`}
              </span>
            </span>
          </label>
          <div className="tension-control-row">
            <input id="df-chamber-temp-c-22"
              type="range"
              min={25}
              max={85}
              step={5}
              value={Math.max(25, Math.min(85, chamberTempDraft))}
              onChange={(e) => handleChamberTempSliderChange(Number(e.target.value))}
              onPointerUp={() => commitChamberTemp(chamberTempDraft)}
              onKeyUp={() => commitChamberTemp(chamberTempDraft)}
            />
            <input aria-label="Chamber Temp (°C) value"
              type="number"
              className="tension-num-input"
              min={25}
              max={85}
              step={5}
              value={chamberTempDraft}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!Number.isFinite(v)) return;
                setChamberTempDraft(v);
                if (v >= 25 && v <= 85) commitChamberTemp(v);
              }}
              onBlur={() => commitChamberTemp(chamberTempDraft)}
            />
          </div>
          {showHints && (
            <div className="hint-line">
              Heated chambers drive aluminum-steel bimetallic gantry bow, frame Z-drift, and
              printed bracket E(T) softening near polymer Tg.
            </div>
          )}
        </div>

        <div className="field-row">
          <label htmlFor="df-chamber-heater-25">Chamber Heater</label>
          <select
            id="df-chamber-heater-25"
            value={spec.frame.chamber_heater_id ?? "none"}
            onChange={(e) => {
              const nextVal = e.target.value as ChamberHeaterType;
              const prevLbl =
                CHAMBER_HEATER_LABELS[spec.frame.chamber_heater_id ?? "none"] ??
                spec.frame.chamber_heater_id ??
                "None (Passive)";
              const nextLbl = CHAMBER_HEATER_LABELS[nextVal] ?? nextVal;
              update(
                (d) => {
                  d.frame.chamber_heater_id = nextVal;
                },
                `Chamber Heater: ${prevLbl} → ${nextLbl}`
              );
            }}
          >
            <option value="none">None (Passive)</option>
            <option value="monolith_100w_ptc">Monolith 100W 24V PTC</option>
            <option value="qidi_plus4_400w_ptc">Qidi Plus 4 400W AC PTC</option>
            <option value="monolith_500w_ptc">Monolith 500W AC PTC</option>
          </select>
        </div>

        <div className="field-row">
          <label htmlFor="df-chamber-insulation-mm-26">PIR Insulation (mm)</label>
          <input
            id="df-chamber-insulation-mm-26"
            type="number"
            min={0}
            max={50}
            step={5}
            value={spec.frame.chamber_insulation_mm ?? 0}
            title="Polyisocyanurate (PIR) foam panel insulation thickness (0, 10, or 20 mm typical) for lower enclosure heat loss UA"
            onChange={(e) => {
              const parsed = Number(e.target.value);
              if (!Number.isFinite(parsed)) return;
              const clamped = Math.max(0, Math.min(50, Math.round(parsed)));
              const prev = spec.frame.chamber_insulation_mm ?? 0;
              if (clamped === prev) return;
              update(
                (d) => {
                  d.frame.chamber_insulation_mm = clamped;
                },
                `PIR Insulation: ${prev} → ${clamped} mm`
              );
            }}
          />
          {showHints && (
            <div className="hint-line">
              10–20 mm PIR foam cuts enclosure UA heat loss and speeds 60 °C chamber heat-up.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export interface DesignAnchoringSectionProps {
  showHints: boolean;
  toolheadRelPos: [number, number, number];
  onToolheadRelPosChange: (pos: [number, number, number], changeLabel?: string) => void;
  panelMeshN: number;
  onPanelMeshNChange: (n: number) => void;
}

export const DesignAnchoringSection: React.FC<DesignAnchoringSectionProps> = ({
  showHints,
  toolheadRelPos,
  onToolheadRelPosChange,
  panelMeshN,
  onPanelMeshNChange,
}) => {
  const [posDraft, setPosDraft] = useState<[number, number, number]>(toolheadRelPos);
  const posTimerRef = useRef<number | null>(null);

  useEffect(() => {
    setPosDraft(toolheadRelPos);
  }, [toolheadRelPos[0], toolheadRelPos[1], toolheadRelPos[2]]);

  useEffect(() => {
    return () => {
      if (posTimerRef.current != null) window.clearTimeout(posTimerRef.current);
    };
  }, []);

  const commitToolheadRelPos = (nextPos: [number, number, number], label?: string) => {
    if (posTimerRef.current != null) {
      window.clearTimeout(posTimerRef.current);
      posTimerRef.current = null;
    }
    if (
      Math.abs(nextPos[0] - toolheadRelPos[0]) < 0.005 &&
      Math.abs(nextPos[1] - toolheadRelPos[1]) < 0.005 &&
      Math.abs(nextPos[2] - toolheadRelPos[2]) < 0.005
    ) {
      return;
    }
    onToolheadRelPosChange(nextPos, label);
  };

  const handlePosAxisSlider = (axisIdx: 0 | 1 | 2, pctVal: number) => {
    const frac = Math.max(0.1, Math.min(0.9, Math.round(pctVal) / 100));
    const next: [number, number, number] = [posDraft[0], posDraft[1], posDraft[2]];
    next[axisIdx] = frac;
    setPosDraft(next);
    if (posTimerRef.current != null) window.clearTimeout(posTimerRef.current);
    posTimerRef.current = window.setTimeout(() => commitToolheadRelPos(next), 240);
  };

  return (
    <div className="section-card" data-design-section="sim">
      <details className="sub-accordion">
        <summary>
          <span>Simulation &amp; Mesh</span>
          <span className="sub-accordion-tag">
            {Math.round(posDraft[0] * 100)}/{Math.round(posDraft[1] * 100)}/
            {Math.round(posDraft[2] * 100)}% · {panelMeshN}×{panelMeshN}
          </span>
        </summary>
        <div className="sub-accordion-body">
          <div className="sub-block">
            <div className="sub-block-title">
              <span>Test Position (X, Y, Z)</span>
              <span className="sub-block-tag">
                {Math.round(posDraft[0] * 100)} / {Math.round(posDraft[1] * 100)} /{" "}
                {Math.round(posDraft[2] * 100)}%
              </span>
            </div>

            <div className="chip-group">
              {TEST_POS_PRESETS.map((preset) => {
                const isActive =
                  Math.abs(posDraft[0] - preset.pos[0]) < 0.03 &&
                  Math.abs(posDraft[1] - preset.pos[1]) < 0.03 &&
                  Math.abs(posDraft[2] - preset.pos[2]) < 0.03;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className={`chip-btn ${isActive ? "active" : ""}`}
 aria-pressed={isActive}
                    onClick={() => {
                      setPosDraft(preset.pos);
                      commitToolheadRelPos(preset.pos, `Test Position: ${preset.label}`);
                    }}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>

            <div className="pos-slider-grid">
              {(
                [
                  [0, "X"],
                  [1, "Y"],
                  [2, "Z"],
                ] as Array<[0 | 1 | 2, string]>
              ).map(([idx, axisName]) => {
                const pct = Math.round(posDraft[idx] * 100);
                return (
                  <div key={axisName} className="pos-slider-row">
                    <span className="pos-axis-lbl">{axisName}</span>
                    <input aria-label={`Toolhead test position ${axisName} (%)`}
                      type="range"
                      min={10}
                      max={90}
                      step={5}
                      value={pct}
                      onChange={(e) => handlePosAxisSlider(idx, Number(e.target.value))}
                      onPointerUp={() => commitToolheadRelPos(posDraft)}
                      onKeyUp={() => commitToolheadRelPos(posDraft)}
                    />
                    <span className="pos-axis-val">{pct}%</span>
                  </div>
                );
              })}
            </div>

            {showHints && (
              <div className="hint-line">
                Probe corners or Top/Low Z to reveal cantilever bed droop, Z-column flex, or
                asymmetric gantry modes.
              </div>
            )}
          </div>

          <div className="field-row">
            <label id="df-panel-shell-mesh-mitc4-24">Panel Shell Mesh (MITC4)</label>
            <div role="group" aria-labelledby="df-panel-shell-mesh-mitc4-24"
              className="engine-toggle engine-toggle-4"
              style={{ gridTemplateColumns: "repeat(4, minmax(0, 1fr))" }}
            >
              {(
                [
                  [2, "2×2 Fast"],
                  [3, "3×3 Balanced"],
                  [4, "4×4 Med"],
                  [8, "8×8 Max"],
                ] as Array<[number, string]>
              ).map(([n, label]) => (
                <button
                  key={n}
                  type="button"
                  className={`engine-toggle-btn ${panelMeshN === n ? "active" : ""}`}
 aria-pressed={panelMeshN === n}
                  onClick={() => onPanelMeshNChange(n)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </details>
    </div>
  );
};

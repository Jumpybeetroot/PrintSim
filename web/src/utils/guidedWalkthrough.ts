import type {
  CatalogResponse,
  GantryHardwareKitItem,
  PresetItem,
  PrinterSpecData,
  ToolheadPresetItem,
  ZProbeType,
} from "../types";
import { GUIDED_BED_MOUNTS } from "../constants/guidedOptions";
import { resolveKitSettings } from "./kitPresets";

export type WalkthroughFamilyId =
  | "voron_24"
  | "voron_trident"
  | "monolith"
  | "vzbot_ratrig"
  | "compact"
  | "bedslinger_delta";

export interface WalkthroughFamilyMeta {
  id: WalkthroughFamilyId;
  title: string;
  subtitle: string;
}

export const WALKTHROUGH_FAMILIES: WalkthroughFamilyMeta[] = [
  {
    id: "voron_24",
    title: "Voron 2.4 / Flying Gantry",
    subtitle: "CoreXY with quad-belted flying gantry (250–400 mm)",
  },
  {
    id: "voron_trident",
    title: "Voron Trident / Fixed Gantry",
    subtitle: "CoreXY with fixed top gantry and triple-Z moving bed",
  },
  {
    id: "monolith",
    title: "Monolith CoreXY",
    subtitle: "Short-span 9–10 mm belt CoreXY (2WD or AWD)",
  },
  {
    id: "vzbot_ratrig",
    title: "VzBoT & RatRig",
    subtitle: "High-speed CoreXY (VzBoT 235/330, V-Core 3/4)",
  },
  {
    id: "compact",
    title: "Compact CoreXY (Voron V0 / 120)",
    subtitle: "1515 extrusion desktop CoreXY (120 mm class)",
  },
  {
    id: "bedslinger_delta",
    title: "Bedslinger & Delta",
    subtitle: "Moving-Y cartesian bedslinger or 3-tower delta",
  },
];

export type WalkthroughQuestionId =
  | "printer_family"
  | "printer_model"
  | "frame_profile"
  | "frame_bracing"
  | "panels_presence"
  | "panels_details"
  | "panels_bolted_mount"
  | "chamber_and_feet"
  | "gantry_drive"
  | "belts_and_tension"
  | "xbeam_and_rails"
  | "motors_and_power"
  | "toolhead_choice"
  | "hotend_and_filament"
  | "bed_and_z"
  | "simulate_next";

export interface WalkthroughQuestionDef {
  id: WalkthroughQuestionId;
  phase: "setup" | "simulate";
  shortLabel: string;
  prompt: string;
  helper: string;
}

const QUESTION_META: Record<WalkthroughQuestionId, Omit<WalkthroughQuestionDef, "id">> = {
  printer_family: {
    phase: "setup",
    shortLabel: "Printer Type",
    prompt: "What type of printer are we setting up?",
    helper: "Your choice narrows the matching models, frame sizes, and hardware questions.",
  },
  printer_model: {
    phase: "setup",
    shortLabel: "Model & Size",
    prompt: "Which model and build size is closest to yours?",
    helper: "Pick the closest starting point — we'll adjust your exact mods in the next few questions.",
  },
  frame_profile: {
    phase: "setup",
    shortLabel: "Frame",
    prompt: "What is your frame built from?",
    helper: "Extrusion size and corner joints set your printer's baseline chassis rigidity.",
  },
  frame_bracing: {
    phase: "setup",
    shortLabel: "Bracing",
    prompt: "Do you have any frame bracing or stiffening plates?",
    helper: "Corner gussets, flat-bar diagonals, top halos, and backbones cut frame racking.",
  },
  panels_presence: {
    phase: "setup",
    shortLabel: "Panels",
    prompt: "Do you have enclosure panels on your frame?",
    helper: "Only bolted structural panels add frame stiffness; choosing Open Frame skips panel details.",
  },
  panels_details: {
    phase: "setup",
    shortLabel: "Top & Material",
    prompt: "Does that include a top panel, and what are the panels made of?",
    helper: "Top panels help close the upper box; stiff sheet materials like ACM or Aluminum cut sway.",
  },
  panels_bolted_mount: {
    phase: "setup",
    shortLabel: "Panel Mount",
    prompt: "How are your panels bolted to the frame?",
    helper: "Flush bolting transfers shear directly; soft foam gaskets cushion panels but reduce bracing.",
  },
  chamber_and_feet: {
    phase: "setup",
    shortLabel: "Chamber & Feet",
    prompt: "How does your printer sit on the bench?",
    helper: "Benchtop feet control whole-printer rocking, and chamber heat affects printed polymer stiffness.",
  },
  gantry_drive: {
    phase: "setup",
    shortLabel: "Drive & Kit",
    prompt: "Are you running 2WD or AWD, and which gantry kit?",
    helper: "Choosing 2WD or AWD narrows the compatible gantry kits shown below.",
  },
  belts_and_tension: {
    phase: "setup",
    shortLabel: "Belts",
    prompt: "What belt width, pulleys, and tension are installed?",
    helper: "Belt stretch is often the #1 input-shaper limit on CoreXY printers.",
  },
  xbeam_and_rails: {
    phase: "setup",
    shortLabel: "X-Beam & Rails",
    prompt: "What X-axis beam, gantry brackets, and linear rails do you have?",
    helper: "Beam mass and bracket stiffness directly control Y-axis resonance.",
  },
  motors_and_power: {
    phase: "setup",
    shortLabel: "Motors & Power",
    prompt: "What XY stepper motors, voltage, and input shaper do you run?",
    helper: "Higher supply voltage (e.g. 48 V) raises top speed and torque headroom at high RPM.",
  },
  toolhead_choice: {
    phase: "setup",
    shortLabel: "Toolhead & Probe",
    prompt: "Which toolhead, cooling style, and bed probe are you running?",
    helper: "Filter by cooling or extruder style — your toolhead narrows compatible hotends next.",
  },
  hotend_and_filament: {
    phase: "setup",
    shortLabel: "Hotend & Filament",
    prompt: "Which hotend, nozzle, and primary filament do you print with?",
    helper: "Only hotends listed as compatible with your toolhead are shown below.",
  },
  bed_and_z: {
    phase: "setup",
    shortLabel: "Bed & Z-Axis",
    prompt: "How is your bed plate thick, heated, and mounted?",
    helper: "Plate thickness and kinematic vs. rigid mounts control thermal warp and Z stiffness.",
  },
  simulate_next: {
    phase: "simulate",
    shortLabel: "Simulate",
    prompt: "Your machine is set — what do you want to simulate?",
    helper: "Compare different toolheads, panels, hotends, belts, or frame mods directly against your printer.",
  },
};

export function classifyPresetFamily(preset: PresetItem): WalkthroughFamilyId {
  const hay = `${preset.id} ${preset.name} ${preset.short_name || ""}`.toLowerCase();
  if (preset.architecture === "cartesian_bedslinger" || preset.architecture === "delta") {
    return "bedslinger_delta";
  }
  if (hay.includes("v0") || hay.includes("v02") || hay.includes("120") || hay.includes("zero")) {
    return "compact";
  }
  if (hay.includes("monolith")) return "monolith";
  if (hay.includes("trident")) return "voron_trident";
  if (hay.includes("24") || hay.includes("2.4") || hay.includes("doomcube") || hay.includes("flying")) {
    return "voron_24";
  }
  if (hay.includes("vzbot") || hay.includes("ratrig") || hay.includes("vcore")) return "vzbot_ratrig";
  if (preset.architecture === "corexy") return "voron_trident";
  return "bedslinger_delta";
}

export function inferWalkthroughFamily(
  spec: PrinterSpecData,
  selectedPreset: string,
  catalog: CatalogResponse | null
): WalkthroughFamilyId {
  const preset = catalog?.presets?.find((p) => p.id === selectedPreset);
  if (preset) return classifyPresetFamily(preset);
  if (spec.architecture === "cartesian_bedslinger" || spec.architecture === "delta") {
    return "bedslinger_delta";
  }
  const bv = spec.kinematics.build_volume_mm;
  if (bv && bv[0] <= 160 && bv[1] <= 160) return "compact";
  if (spec.bed.z_drive === "belted_quad_z") return "voron_24";
  if ((spec.gantry.hardware_kit ?? "").startsWith("monolith_")) return "monolith";
  if ((spec.gantry.hardware_kit ?? "").startsWith("vzbot_")) return "vzbot_ratrig";
  return "voron_trident";
}

export function filterPresetsForFamily(
  presets: PresetItem[],
  family: WalkthroughFamilyId
): PresetItem[] {
  const exact = presets.filter((p) => classifyPresetFamily(p) === family);
  return exact.length > 0 ? exact : presets;
}

/**
 * Dynamically builds the active walkthrough question list based on the user's current choices.
 * Irrelevant branches (e.g. enclosure panels on a bedslinger, top-panel & gasket follow-ups on
 * an open frame, 2WD/AWD gantry kits on non-CoreXY) are omitted automatically.
 */
export function computeWalkthroughQuestions(
  spec: PrinterSpecData
): WalkthroughQuestionDef[] {
  const isBoxFrame = spec.architecture === "corexy" || spec.architecture === "box_cartesian";
  const isCoreXY = spec.architecture === "corexy";
  const panelMounting = !spec.frame.enclosed_panels
    ? "none"
    : spec.frame.panel_mounting || "bolted_structural";
  const hasPanels = isBoxFrame && panelMounting !== "none";
  const isBoltedPanels = isBoxFrame && panelMounting === "bolted_structural";

  const ids: WalkthroughQuestionId[] = [
    "printer_family",
    "printer_model",
    "frame_profile",
    "frame_bracing",
  ];

  if (isBoxFrame) {
    ids.push("panels_presence");
    if (hasPanels) {
      ids.push("panels_details");
    }
    if (isBoltedPanels) {
      ids.push("panels_bolted_mount");
    }
  }

  ids.push("chamber_and_feet");

  if (isCoreXY) {
    ids.push("gantry_drive");
  }

  ids.push(
    "belts_and_tension",
    "xbeam_and_rails",
    "motors_and_power",
    "toolhead_choice",
    "hotend_and_filament",
    "bed_and_z",
    "simulate_next"
  );

  return ids.map((id) => ({ id, ...QUESTION_META[id] }));
}

/** Narrows gantry hardware kits to match the user's selected 2WD vs AWD drive layout. */
export function narrowGantryKitsForDrive(
  kits: GantryHardwareKitItem[],
  driveMode: "2wd" | "awd"
): GantryHardwareKitItem[] {
  return kits.filter((kit) => {
    if (kit.id === "auto") return true;
    if (kit.id === "procedural") return false;
    const settings = resolveKitSettings(kit.id as never, kits);
    const kitDrive = settings?.drive_mode ?? kit.drive_mode;
    if (!kitDrive) return true;
    return kitDrive === driveMode;
  });
}

export type ToolheadCoolingFilter = "all" | "onboard" | "cpap";
export type ToolheadExtruderFilter = "all" | "direct_drive" | "bowden";

/** Narrows catalog toolheads by cooling setup (Onboard vs CPAP) and extruder type (Direct vs Bowden). */
export function narrowToolheadPresets(
  presets: ToolheadPresetItem[],
  coolingFilter: ToolheadCoolingFilter,
  extruderFilter: ToolheadExtruderFilter,
  currentRailMount?: string
): ToolheadPresetItem[] {
  const filtered = presets.filter((tp) => {
    const usesCpap = Boolean(tp.cpap_blower_id && tp.cpap_blower_id !== "none");
    if (coolingFilter === "cpap" && !usesCpap) return false;
    if (coolingFilter === "onboard" && usesCpap) return false;
    const isBowden = tp.extruder_type === "bowden";
    if (extruderFilter === "bowden" && !isBowden) return false;
    if (extruderFilter === "direct_drive" && isBowden) return false;
    return true;
  });

  if (!currentRailMount) return filtered;
  return [...filtered].sort((a, b) => {
    const aMatch = (a.offset_datum_rail_mount ?? "front") === currentRailMount ? 0 : 1;
    const bMatch = (b.offset_datum_rail_mount ?? "front") === currentRailMount ? 0 : 1;
    if (aMatch !== bMatch) return aMatch - bMatch;
    return a.total_mass_g - b.total_mass_g;
  });
}

/** When Voron Tap is selected, orders Tap-rated bed mounts first and flags compatibility. */
export function narrowBedMountsForProbe(probeType: ZProbeType | undefined) {
  const usesTap = probeType === "cnc_tap" || probeType === "printed_tap";
  if (!usesTap) {
    return GUIDED_BED_MOUNTS.map((m) => ({ ...m, incompatibleWithTap: false }));
  }
  const tapRated = GUIDED_BED_MOUNTS.filter((m) => m.tapRated).map((m) => ({
    ...m,
    incompatibleWithTap: false,
  }));
  const notTapRated = GUIDED_BED_MOUNTS.filter((m) => !m.tapRated).map((m) => ({
    ...m,
    incompatibleWithTap: true,
  }));
  return [...tapRated, ...notTapRated];
}

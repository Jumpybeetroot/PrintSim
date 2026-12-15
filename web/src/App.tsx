import { getSceneState, subscribeSceneState } from "./viewport/sceneState";
import { bedTargetLabel } from "./utils/displayText";
import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { TooltipLayer } from "./components/TooltipLayer";
import { UpgradePreferencesContext } from "./components/SkippedUpgrades";
import { UpgradePrintSourceProvider } from "./components/UpgradePrintSource";
import { PrintUpgradePayoffCard } from "./components/PrintUpgradePayoffCard";
import type { SkippedUpgrade } from "./utils/skippedUpgrades";
import type { GuideLink, GuideTopic, ResultsFocus } from "./utils/studioGuide";
import { limitingModeIndex } from "./utils/simMetrics";
import { sourceLineRange } from "./utils/gcodeInput";
import { createUpgradeTargets } from "./utils/upgradeTargets";
const StudioGuide = lazy(() =>
  import("./components/StudioGuide").then((m) => ({ default: m.StudioGuide }))
);
const BaseMachineModal = lazy(() =>
  import("./components/BaseMachineModal").then((m) => ({ default: m.BaseMachineModal }))
);
const KlipperImportModal = lazy(() =>
  import("./components/KlipperImportModal").then((m) => ({ default: m.KlipperImportModal }))
);
const SettingsSearchModal = lazy(() =>
  import("./components/SettingsSearchModal").then((m) => ({ default: m.SettingsSearchModal }))
);
import {
  jumpToSettingInDom,
  SettingsSearchResult,
} from "./utils/settingsSearch";
import {
  diffPrinterSpecs,
  revertSpecField,
  SpecChangeItem,
} from "./utils/specDiff";
const RunLocalModal = lazy(() =>
  import("./components/RunLocalModal").then((m) => ({ default: m.RunLocalModal }))
);
const BaselineCompareDrawer = lazy(() =>
  import("./components/BaselineCompareDrawer").then((m) => ({ default: m.BaselineCompareDrawer }))
);
import { DesignPanel, type DesignTab } from "./components/DesignPanel";
const GuidedWizardPanel = lazy(() =>
  import("./components/GuidedWizardPanel").then((m) => ({ default: m.GuidedWizardPanel }))
);
import type { WizardGoal } from "./utils/guidedDiagnostics";
import type { FixPreviewResult, FixPreviewRunner } from "./utils/fixPreview";
import { MetricsPanel } from "./components/MetricsPanel";
const ParetoModal = lazy(() =>
  import("./components/ParetoModal").then((m) => ({ default: m.ParetoModal }))
);
import { PrinterViewport } from "./components/PrinterViewport";
import { PrintModeControls } from "./components/PrintModeControls";
import { usePrintPreview } from "./utils/printPreview";
import { MotionAmpViewLevel } from "./viewport/motionAmplification";
const SavedBuildsDrawer = lazy(() =>
  import("./components/SavedBuildsDrawer").then((m) => ({ default: m.SavedBuildsDrawer }))
);
import {
  FlexIsolationTarget,
  NO_FLEX_ISOLATION,
  isSameFlexIsolation,
} from "./viewport/flexIsolation";
import { BELT_SIM_SCENARIOS } from "./components/BeltSimPanel";
import { BeltPlaybackStore, createBeltPlaybackStore } from "./viewport/beltPlayback";
import {
  ARCH_LABELS,
  AWD_SYNC_LABELS,
  BELT_LABELS,
  BRACING_LABELS,
  FRONT_BRACE_LABELS,
  SHAPER_FIRMWARE_LABELS,
  TOP_BRACE_LABELS,
  Z_DRIVE_LABELS,
} from "./constants/printerLabels";
import {
  buildShareUrl,
  decodeSpecFromHash,
  encodeSpecToHash,
} from "./utils/shareSpec";
import {
  cancelActiveLocalJob,
  getLocalProgress,
  isAbortLikeError,
  LocalJobProgress,
  subscribeLocalProgress,
} from "./utils/localJobProgress";
import {
  cancelActiveHeavyJob,
  clearPagesCache,
  connectLocalEngine,
  disconnectLocalEngine,
  getLocalBackendUrl,
  getPagesEngineStatus,
  getPagesProgress,
  IS_STATIC_PAGES,
  PagesEngineStatus,
  PagesJobProgress,
  subscribePagesEngineStatus,
  subscribePagesProgress,
} from "./utils/pagesApiBridge";
import {
  clearAutoSavedSession,
  deleteSavedBuild,
  detailLevelToStudioMode,
  loadAutoSavedSession,
  loadBaseMachineChosenPreference,
  loadSavedBuilds,
  loadStudioModePreference,
  parseSettingsFile,
  saveAutoSavedSession,
  saveBaseMachineChosenPreference,
  saveStudioModePreference,
  SavedBuildEntry,
  serializeSettingsFile,
  StudioMode,
  studioModeToDetailLevel,
  StudioPersistedSettings,
  upsertSavedBuild,
} from "./utils/studioStorage";
import {
  AdjointLens,
  BeltSimResponse,
  BeltSimRun,
  BeltSimScenarioChoice,
  CatalogResponse,
  CompareMode,
  CustomBracketOverrideData,
  DeepVerifyResponse,
  FeaLoadCase,
  HistorySnapshot,
  SimulationInputs,
  ModalColorMode,
  ModalScaleMode,
  ParetoOptResponse,
  ParetoPointData,
  PrintUpgradePayoff,
  PrinterBOMResponse,
  PrinterSpecData,
  SimulationResponse,
  SolidFeaEngine,
  SolidFEAResponse,
  StudioCommand,
  StudioCommandsResponse,
  StudioSnapshotPayload,
  StudioStatePayload,
  TetFEAResponse,
  TopoOptRequestParams,
  TopologyOptResponse,
  ViewMode,
} from "./types";

function getOrCreateStudioClientId(): string {
  const storageKey = "printsim_studio_client_id";
  try {
    const existing = window.sessionStorage.getItem(storageKey);
    if (existing && existing.trim().length > 0) return existing;
    const created =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? `studio-${crypto.randomUUID()}`
        : `studio-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
    window.sessionStorage.setItem(storageKey, created);
    return created;
  } catch {
    return `studio-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  }
}

function arrayBufferToBase64(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  const chunkSize = 0x8000;
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += chunkSize) {
    parts.push(String.fromCharCode(...bytes.subarray(i, i + chunkSize)));
  }
  return btoa(parts.join(""));
}

const PANEL_MATERIAL_LABELS: Record<string, string> = {
  acrylic_pmma: "Acrylic",
  polycarbonate: "Polycarbonate",
  acm_dibond: "ACM / Dibond",
  aluminum_5052_sheet: "Aluminum 5052",
  carbon_fiber_plate: "Carbon Fiber 3K",
};

const PANEL_MOUNTING_LABELS: Record<string, string> = {
  none: "Open",
  clip_enclosure: "Clip-In",
  bolted_structural: "Bolted Structural",
};

const MOUNT_MATERIAL_LABELS: Record<string, string> = {
  abs_printed: "Printed ABS",
  abs_gf_printed: "Printed ABS-GF25",
  pet_cf_printed: "Printed PET-CF15",
  pa12_cf_printed: "Printed PA12-CF",
  pc_pbt_gf_printed: "Printed PC-PBT-GF",
  ppa_cf_printed: "Printed PPA-CF",
  pps_cf_printed: "Printed PPS-CF",
  slm_aluminum: "SLM AlSi10Mg",
  slm_ti6al4v: "SLM Ti-6Al-4V",
  slm_maraging_steel: "SLM MS1 Steel",
  slm_316l_steel: "SLM 316L Steel",
  slm_17_4ph_steel: "SLM 17-4PH",
  slm_cucrzr: "SLM CuCrZr",
  sheet_metal_steel: "Sheet Metal Steel",
  aluminum_5052_sheet: "Al 5052 Sheet",
  carbon_fiber_plate: "3K Carbon Fiber Plate",
  aluminum_6061_t6: "CNC Al 6061",
  aluminum_7075_t6: "CNC Al 7075",
  titanium_grade5: "CNC Ti-6Al-4V",
};

const Z_RAIL_LABELS: Record<string, string> = {
  mgn12_rail: "MGN12H",
  mgn9_rail: "MGN9H",
  mgn7_rail: "MGN7H",
  steel_rod_8mm: "8mm Smooth Rods",
  steel_rod_10mm: "10mm Smooth Rods",
  steel_rod_12mm: "12mm Smooth Rods",
  none: "None",
};

const Z_LEADSCREW_LABELS: Record<string, string> = {
  auto: "Auto",
  tr8x4_pom: "TR8×4 POM",
  tr8x4_wobblex: "TR8×4 + WobbleX",
  tr8x8_pom: "TR8×8 POM",
  tr8x8_brass: "TR8×8 Brass",
  sfu1204_bk10: "SFU1204 Ballscrew",
  sfu1204_wobblex: "SFU1204 + WobbleX",
  sfu1605_fk12: "SFU1605 + FK12",
  gt2_6mm_z_belt: "GT2 6mm Z-Belt",
  gt2_9mm_z_belt: "GT2 9mm Z-Belt",
  gt2_9mm_planetary_z: "9mm Belted-Z (5:1 Planetary)",
  gt2_9mm_worm_z: "9mm Belted-Z (20:1 Worm)",
  kevinakasam_belted_z: "KevinAkaSam Belted-Z",
};

const HOTEND_MOUNT_STYLE_LABELS: Record<string, string> = {
  groove_mount: "Groove Mount",
  rigid_4bolt_m3: "4× M3 Rigid",
  dragon_4bolt_m25: "Dragon 4× M2.5",
  chube_6bolt_m3_18pcd: "Chube 6× M3 Ti",
};

const EXTRUSION_FILLING_LABELS: Record<string, string> = {
  none: "Hollow",
  pu_foam: "PU Foam",
  silica_sand: "Silica Sand",
  lead_shot: "Lead Shot",
  epoxy_granite: "Epoxy Granite",
  uhpc_grout: "UHPC Grout",
};

const X_RAIL_MOUNT_LABELS: Record<string, string> = {
  front: "Front",
  top: "Top",
  bottom: "Bottom",
  dual_top_bottom: "Dual Top+Bot",
};

const Y_RAIL_MOUNT_LABELS: Record<string, string> = {
  top: "Top",
  inner: "Inner Side",
  bottom: "Bottom",
};

const RAIL_PROFILE_LABELS: Record<string, string> = {
  mgn9_rail: "MGN9H",
  mgn7_rail: "MGN7H",
  mgn9_pocketed_rail: "Pocketed MGN9H",
  mgn12_rail: "MGN12H",
  mgn12_hollow_rail: "Hollow MGN12H",
  mgn12_pocketed_rail: "Pocketed MGN12H",
  mgn15_rail: "MGN15H",
  mgn15_pocketed_rail: "Pocketed MGN15H",
};

const DRIVE_TYPE_LABELS: Record<string, string> = {
  open_loop_stepper: "Open-Loop Stepper",
  closed_loop_stepper: "Closed-Loop Stepper",
  foc_servo: "FOC Servo (Closed-Loop)",
};

const BED_MOUNT_LABELS: Record<string, string> = {
  kinematic_3pt: "3-Pt Kinematic",
  cnc_kelvin_magnetic: "CNC Kelvin Magnetic",
  captive_belleville_kinematic: "Captive Belleville Kinematic",
  dual_leaf_ti_kinematic: "Dual-Leaf Ti Kinematic",
  spherical_3pt_ratrig: "RatRig 3-Pt Spherical",
  craz_kinematic_ge5c: "Monolith Cra-Z 2+2+2 GE5C",
  trident_3pt_standoffs: "Trident 3-Pt Bakelite",
  whopping_pochard_kinematic: "Whopping Pochard Leaf-Spring",
  rigid_4pt: "4-Pt Rigid",
  floating_4pt: "4-Pt Floating",
  silicone_4pt: "4-Pt Silicone",
  silicone_4pt_clamped: "4-Pt Silicone Clamped",
  springs_3pt: "3-Pt Springs (V0)",
  springs_4pt: "4-Pt Springs",
};

const FRAME_FEET_LABELS: Record<string, string> = {
  rigid_bolted: "Rigid Bolted",
  rubber_feet: "Rubber / TPU Feet",
  anti_vib_pads: "Anti-Vib Pads (Generic)",
  hula_feet: "HULA Feet (F8-22M + TPU)",
  sorbothane_50d: "Sorbothane 50D Hemispheres",
  paver_on_foam: "Concrete Paver on Foam",
  suspended_lines: "Suspended From Lines",
};

const Z_PROBE_LABELS: Record<string, string> = {
  static_eddy: "Static Eddy (Beacon)",
  klicky_inductive: "Klicky / Inductive",
  cnc_tap: "CNC Voron Tap",
  printed_tap: "Printed Voron Tap",
};

const BELT_ROUTING_LABELS: Record<string, string> = {
  stock_corexy: "Stock CoreXY Routing",
  monolith_short: "Monolith Short Path",
};

const PANEL_SPACER_MODE_LABELS: Record<string, string> = {
  none: "Flush",
  soft_gasket: "Soft Gasket",
  continuous_strip: "Stiff Strip",
  bolt_standoffs: "Bolt Standoffs",
};

const PANEL_SPACER_MATERIAL_LABELS: Record<string, string> = {
  epdm_foam_gasket: "EPDM Foam",
  pu_foam_gasket: "PU Foam",
  silicone_gasket: "Silicone 60A",
  rubberized_cork_gasket: "Rubberized Cork",
  aluminum_6061_t6: "Al 6061",
  g10_fr4: "G10 / FR4",
  sheet_metal_steel: "Steel",
  brass_c360: "Brass",
  acetal_pom: "Acetal (POM)",
  abs_printed: "ABS / ASA",
  pa12_cf_printed: "PA12-CF15",
};

function formatPanelDesc(frame: PrinterSpecData["frame"]): string {
  const mounting = !frame.enclosed_panels ? "none" : frame.panel_mounting || "bolted_structural";
  if (!frame.enclosed_panels || mounting === "none") return "Open";
  const mat = PANEL_MATERIAL_LABELS[frame.panel_material] ?? frame.panel_material ?? "Acrylic";
  const mnt = PANEL_MOUNTING_LABELS[mounting] ?? mounting;
  const spacerMode = mounting === "bolted_structural" ? (frame.panel_spacer_mode ?? "none") : "none";
  if (spacerMode === "none") {
    return `${frame.panel_thickness_mm}mm ${mat} (${mnt})`;
  }
  const spLabel = PANEL_SPACER_MODE_LABELS[spacerMode] ?? spacerMode;
  const spMat =
    PANEL_SPACER_MATERIAL_LABELS[frame.panel_spacer_material ?? ""] ??
    frame.panel_spacer_material ??
    "";
  const spThick = frame.panel_spacer_thickness_mm ?? 3;
  const compSuffix =
    spacerMode === "soft_gasket"
      ? ` @ ${Math.round((frame.panel_gasket_compression ?? 0.5) * 100)}%`
      : "";
  const spDesc = spMat
    ? `${spThick}mm ${spMat} ${spLabel}${compSuffix}`
    : `${spThick}mm ${spLabel}${compSuffix}`;
  return `${frame.panel_thickness_mm}mm ${mat} (${mnt}, ${spDesc})`;
}

function formatDriveMode(mode?: string): string {
  return mode === "awd" ? "AWD (4-Motor)" : "2WD (2-Motor)";
}

function shortCatalogName(
  id: string,
  items?: Array<{ id: string; name: string }>
): string {
  const found = items?.find((it) => it.id === id);
  if (!found) return id;
  return found.name.replace(/\s*\([^)]*\)\s*/g, "").trim() || found.name;
}

function describeSpecDiff(
  prev: PrinterSpecData | null,
  next: PrinterSpecData,
  catalog: CatalogResponse | null
): string {
  if (!prev) return "Updated design";
  const diffs: string[] = [];

  if (prev.architecture !== next.architecture) {
    diffs.push(
      `Architecture: ${ARCH_LABELS[prev.architecture] ?? prev.architecture} → ${
        ARCH_LABELS[next.architecture] ?? next.architecture
      }`
    );
  }
  if (
    prev.frame.width_mm !== next.frame.width_mm ||
    prev.frame.depth_mm !== next.frame.depth_mm ||
    prev.frame.height_mm !== next.frame.height_mm
  ) {
    diffs.push(
      `Frame Size: ${prev.frame.width_mm}×${prev.frame.depth_mm}×${prev.frame.height_mm} → ${next.frame.width_mm}×${next.frame.depth_mm}×${next.frame.height_mm} mm`
    );
  }
  if (prev.frame.profile !== next.frame.profile) {
    diffs.push(
      `Frame Profile: ${shortCatalogName(prev.frame.profile, catalog?.profiles)} → ${shortCatalogName(
        next.frame.profile,
        catalog?.profiles
      )}`
    );
  }
  const prevUpright = prev.frame.upright_profile || null;
  const nextUpright = next.frame.upright_profile || null;
  if (prevUpright !== nextUpright) {
    const prevLbl = prevUpright ? shortCatalogName(prevUpright, catalog?.profiles) : "Same as Frame";
    const nextLbl = nextUpright ? shortCatalogName(nextUpright, catalog?.profiles) : "Same as Frame";
    diffs.push(`Corner Uprights: ${prevLbl} → ${nextLbl}`);
  }
  if (prev.frame.material !== next.frame.material) {
    diffs.push(
      `Frame Material: ${shortCatalogName(prev.frame.material, catalog?.materials)} → ${shortCatalogName(
        next.frame.material,
        catalog?.materials
      )}`
    );
  }
  if (prev.frame.bracing !== next.frame.bracing) {
    diffs.push(
      `Bracing: ${BRACING_LABELS[prev.frame.bracing] ?? prev.frame.bracing} → ${
        BRACING_LABELS[next.frame.bracing] ?? next.frame.bracing
      }`
    );
  }
  const prevTopBrace = prev.frame.top_brace ?? "none";
  const nextTopBrace = next.frame.top_brace ?? "none";
  if (prevTopBrace !== nextTopBrace) {
    diffs.push(
      `Top Brace: ${TOP_BRACE_LABELS[prevTopBrace] ?? prevTopBrace} → ${
        TOP_BRACE_LABELS[nextTopBrace] ?? nextTopBrace
      }`
    );
  }
  const prevFrontBrace = prev.frame.front_brace ?? "none";
  const nextFrontBrace = next.frame.front_brace ?? "none";
  if (prevFrontBrace !== nextFrontBrace) {
    diffs.push(
      `Front Brace: ${FRONT_BRACE_LABELS[prevFrontBrace] ?? prevFrontBrace} → ${
        FRONT_BRACE_LABELS[nextFrontBrace] ?? nextFrontBrace
      }`
    );
  }
  const prevFill = prev.frame.extrusion_filling ?? "none";
  const nextFill = next.frame.extrusion_filling ?? "none";
  if (prevFill !== nextFill) {
    const prevFillLabel =
      catalog?.extrusion_fillings?.find((f) => f.id === prevFill)?.short_name ??
      EXTRUSION_FILLING_LABELS[prevFill] ??
      prevFill;
    const nextFillLabel =
      catalog?.extrusion_fillings?.find((f) => f.id === nextFill)?.short_name ??
      EXTRUSION_FILLING_LABELS[nextFill] ??
      nextFill;
    diffs.push(`Extrusion Fill: ${prevFillLabel} → ${nextFillLabel}`);
  }
  if ((prev.frame.corner_joint_type ?? "blind_joint") !== (next.frame.corner_joint_type ?? "blind_joint")) {
    diffs.push(
      `Corner Joint: ${prev.frame.corner_joint_type ?? "blind_joint"} → ${next.frame.corner_joint_type ?? "blind_joint"}`
    );
  }
  const prevFeet = prev.frame.feet_type ?? "rigid_bolted";
  const nextFeet = next.frame.feet_type ?? "rigid_bolted";
  if (prevFeet !== nextFeet) {
    diffs.push(
      `Benchtop Feet: ${FRAME_FEET_LABELS[prevFeet] ?? prevFeet} → ${
        FRAME_FEET_LABELS[nextFeet] ?? nextFeet
      }`
    );
  }
  if (Math.round(prev.frame.chamber_temp_c ?? 25) !== Math.round(next.frame.chamber_temp_c ?? 25)) {
    diffs.push(
      `Chamber Temp: ${Math.round(prev.frame.chamber_temp_c ?? 25)}°C → ${Math.round(next.frame.chamber_temp_c ?? 25)}°C`
    );
  }
  if (prev.bed.target_temp_c !== next.bed.target_temp_c) {
    diffs.push(
      `Bed Temp: ${bedTargetLabel(prev.bed.target_temp_c)} → ${bedTargetLabel(next.bed.target_temp_c)}`
    );
  }
  const prevBedMount = prev.bed.mount_type ?? "kinematic_3pt";
  const nextBedMount = next.bed.mount_type ?? "kinematic_3pt";
  if (prevBedMount !== nextBedMount) {
    diffs.push(
      `Bed Mount: ${BED_MOUNT_LABELS[prevBedMount] ?? prevBedMount} → ${
        BED_MOUNT_LABELS[nextBedMount] ?? nextBedMount
      }`
    );
  }
  if (
    prev.kinematics.build_volume_mm[0] !== next.kinematics.build_volume_mm[0] ||
    prev.kinematics.build_volume_mm[1] !== next.kinematics.build_volume_mm[1] ||
    prev.kinematics.build_volume_mm[2] !== next.kinematics.build_volume_mm[2]
  ) {
    diffs.push(
      `Build Volume: ${prev.kinematics.build_volume_mm.join("×")} → ${next.kinematics.build_volume_mm.join("×")} mm`
    );
  }
  if (
    prev.bed.size_mm[0] !== next.bed.size_mm[0] ||
    prev.bed.size_mm[1] !== next.bed.size_mm[1]
  ) {
    diffs.push(
      `Bed Size: ${prev.bed.size_mm[0]}×${prev.bed.size_mm[1]} → ${next.bed.size_mm[0]}×${next.bed.size_mm[1]} mm`
    );
  }
  if (Math.round(prev.bed.heater_power_w) !== Math.round(next.bed.heater_power_w)) {
    diffs.push(
      `Bed Heater: ${Math.round(prev.bed.heater_power_w)}W → ${Math.round(next.bed.heater_power_w)}W`
    );
  }
  if (prev.bed.plate_thickness_mm !== next.bed.plate_thickness_mm) {
    diffs.push(`Plate Thickness: ${prev.bed.plate_thickness_mm} → ${next.bed.plate_thickness_mm} mm`);
  }
  if (prev.bed.mass_g !== next.bed.mass_g) {
    diffs.push(`Bed Mass: ${prev.bed.mass_g}g → ${next.bed.mass_g}g`);
  }
  if (prev.bed.plate_material !== next.bed.plate_material) {
    diffs.push(
      `Plate Material: ${shortCatalogName(prev.bed.plate_material, catalog?.materials)} → ${shortCatalogName(
        next.bed.plate_material,
        catalog?.materials
      )}`
    );
  }
  if (prev.bed.z_drive !== next.bed.z_drive) {
    diffs.push(
      `Gantry Type: ${Z_DRIVE_LABELS[prev.bed.z_drive] ?? prev.bed.z_drive} → ${
        Z_DRIVE_LABELS[next.bed.z_drive] ?? next.bed.z_drive
      }`
    );
  }
  const prevZRail = prev.bed.z_rail_profile ?? "mgn12_rail";
  const nextZRail = next.bed.z_rail_profile ?? "mgn12_rail";
  if (prevZRail !== nextZRail) {
    diffs.push(
      `Z Rails: ${Z_RAIL_LABELS[prevZRail] ?? prevZRail} → ${Z_RAIL_LABELS[nextZRail] ?? nextZRail}`
    );
  }
  const prevZLead = prev.bed.z_leadscrew_type ?? "auto";
  const nextZLead = next.bed.z_leadscrew_type ?? "auto";
  if (prevZLead !== nextZLead) {
    diffs.push(
      `Z Drive: ${Z_LEADSCREW_LABELS[prevZLead] ?? prevZLead} → ${Z_LEADSCREW_LABELS[nextZLead] ?? nextZLead}`
    );
  }
  if (
    prev.frame.enclosed_panels !== next.frame.enclosed_panels ||
    prev.frame.panel_mounting !== next.frame.panel_mounting ||
    prev.frame.panel_material !== next.frame.panel_material ||
    prev.frame.panel_thickness_mm !== next.frame.panel_thickness_mm ||
    (prev.frame.panel_spacer_mode ?? "none") !== (next.frame.panel_spacer_mode ?? "none") ||
    (prev.frame.panel_spacer_material ?? "") !== (next.frame.panel_spacer_material ?? "") ||
    (prev.frame.panel_spacer_thickness_mm ?? 3) !== (next.frame.panel_spacer_thickness_mm ?? 3) ||
    (prev.frame.panel_gasket_compression ?? 0.5) !== (next.frame.panel_gasket_compression ?? 0.5)
  ) {
    diffs.push(`Panels: ${formatPanelDesc(prev.frame)} → ${formatPanelDesc(next.frame)}`);
  }
  if (
    Boolean(prev.frame.bolt_panels_to_gantry ?? true) !==
    Boolean(next.frame.bolt_panels_to_gantry ?? true)
  ) {
    const prevGantryBolts = (prev.frame.bolt_panels_to_gantry ?? true)
      ? "Bolted to Fixed Gantry"
      : "Outer Frame Only";
    const nextGantryBolts = (next.frame.bolt_panels_to_gantry ?? true)
      ? "Bolted to Fixed Gantry"
      : "Outer Frame Only";
    diffs.push(`Panel Bolts: ${prevGantryBolts} → ${nextGantryBolts}`);
  }
  if ((prev.gantry.drive_mode ?? "2wd") !== (next.gantry.drive_mode ?? "2wd")) {
    diffs.push(
      `Drive Mode: ${formatDriveMode(prev.gantry.drive_mode)} → ${formatDriveMode(next.gantry.drive_mode)}`
    );
  }
  const prevBeltRouting = prev.gantry.belt_routing ?? "stock_corexy";
  const nextBeltRouting = next.gantry.belt_routing ?? "stock_corexy";
  if (prevBeltRouting !== nextBeltRouting) {
    const prevLbl =
      catalog?.belt_routings?.find((r) => r.id === prevBeltRouting)?.short_name ??
      BELT_ROUTING_LABELS[prevBeltRouting] ??
      prevBeltRouting;
    const nextLbl =
      catalog?.belt_routings?.find((r) => r.id === nextBeltRouting)?.short_name ??
      BELT_ROUTING_LABELS[nextBeltRouting] ??
      nextBeltRouting;
    diffs.push(`Belt Path: ${prevLbl} → ${nextLbl}`);
  }
  if (Boolean(prev.gantry.double_shear_pulleys) !== Boolean(next.gantry.double_shear_pulleys)) {
    diffs.push(
      `Pulley Mounts: ${prev.gantry.double_shear_pulleys ? "Double-Shear" : "Single-Shear"} → ${
        next.gantry.double_shear_pulleys ? "Double-Shear" : "Single-Shear"
      }`
    );
  }
  const prevBracket = prev.gantry.bracket_material ?? "abs_printed";
  const nextBracket = next.gantry.bracket_material ?? "abs_printed";
  if (prevBracket !== nextBracket) {
    const prevBracketLabel =
      catalog?.gantry_brackets?.find((b) => b.id === prevBracket)?.short_name ??
      MOUNT_MATERIAL_LABELS[prevBracket] ??
      prevBracket;
    const nextBracketLabel =
      catalog?.gantry_brackets?.find((b) => b.id === nextBracket)?.short_name ??
      MOUNT_MATERIAL_LABELS[nextBracket] ??
      nextBracket;
    diffs.push(`Gantry Brackets: ${prevBracketLabel} → ${nextBracketLabel}`);
  }
  const prevCustomOv = prev.gantry.custom_bracket_override ?? null;
  const nextCustomOv = next.gantry.custom_bracket_override ?? null;
  if (
    (prevCustomOv?.label ?? null) !== (nextCustomOv?.label ?? null) ||
    Math.round(prevCustomOv?.stiffness_n_per_mm ?? -1) !== Math.round(nextCustomOv?.stiffness_n_per_mm ?? -1)
  ) {
    diffs.push(
      `Custom CAD Bracket: ${
        prevCustomOv ? `${prevCustomOv.label} (${Math.round(prevCustomOv.stiffness_n_per_mm)} N/mm)` : "Off"
      } → ${
        nextCustomOv ? `${nextCustomOv.label} (${Math.round(nextCustomOv.stiffness_n_per_mm)} N/mm)` : "Cleared"
      }`
    );
  }
  if (prev.gantry.x_beam_profile !== next.gantry.x_beam_profile) {
    diffs.push(
      `X Beam: ${shortCatalogName(prev.gantry.x_beam_profile, catalog?.profiles)} → ${shortCatalogName(
        next.gantry.x_beam_profile,
        catalog?.profiles
      )}`
    );
  }
  if (prev.gantry.x_beam_material !== next.gantry.x_beam_material) {
    diffs.push(
      `X Beam Material: ${shortCatalogName(prev.gantry.x_beam_material, catalog?.materials)} → ${shortCatalogName(
        next.gantry.x_beam_material,
        catalog?.materials
      )}`
    );
  }
  const prevXMount = prev.gantry.x_rail_mount ?? (prev.gantry.dual_x_rails ? "dual_top_bottom" : "front");
  const nextXMount = next.gantry.x_rail_mount ?? (next.gantry.dual_x_rails ? "dual_top_bottom" : "front");
  if (prevXMount !== nextXMount) {
    const prevLabel =
      catalog?.x_rail_mounts?.find((m) => m.id === prevXMount)?.short_name ??
      X_RAIL_MOUNT_LABELS[prevXMount] ??
      prevXMount;
    const nextLabel =
      catalog?.x_rail_mounts?.find((m) => m.id === nextXMount)?.short_name ??
      X_RAIL_MOUNT_LABELS[nextXMount] ??
      nextXMount;
    diffs.push(`X Rail Mount: ${prevLabel} → ${nextLabel}`);
  }
  const prevYMount = prev.gantry.y_rail_mount ?? "top";
  const nextYMount = next.gantry.y_rail_mount ?? "top";
  if (prevYMount !== nextYMount) {
    const prevLabel =
      catalog?.y_rail_mounts?.find((m) => m.id === prevYMount)?.short_name ??
      Y_RAIL_MOUNT_LABELS[prevYMount] ??
      prevYMount;
    const nextLabel =
      catalog?.y_rail_mounts?.find((m) => m.id === nextYMount)?.short_name ??
      Y_RAIL_MOUNT_LABELS[nextYMount] ??
      nextYMount;
    diffs.push(`Y Rail Mount: ${prevLabel} → ${nextLabel}`);
  }
  if (prev.gantry.x_rail_profile !== next.gantry.x_rail_profile) {
    const prevRail =
      RAIL_PROFILE_LABELS[prev.gantry.x_rail_profile] ??
      shortCatalogName(prev.gantry.x_rail_profile, catalog?.profiles);
    const nextRail =
      RAIL_PROFILE_LABELS[next.gantry.x_rail_profile] ??
      shortCatalogName(next.gantry.x_rail_profile, catalog?.profiles);
    diffs.push(`X Rail: ${prevRail} → ${nextRail}`);
  }
  if (prev.gantry.y_rail_profile !== next.gantry.y_rail_profile) {
    const prevRail =
      RAIL_PROFILE_LABELS[prev.gantry.y_rail_profile] ??
      shortCatalogName(prev.gantry.y_rail_profile, catalog?.profiles);
    const nextRail =
      RAIL_PROFILE_LABELS[next.gantry.y_rail_profile] ??
      shortCatalogName(next.gantry.y_rail_profile, catalog?.profiles);
    diffs.push(`Y Rail: ${prevRail} → ${nextRail}`);
  }
  if (prev.gantry.belt.type !== next.gantry.belt.type) {
    diffs.push(
      `Belt: ${BELT_LABELS[prev.gantry.belt.type] ?? prev.gantry.belt.type} → ${
        BELT_LABELS[next.gantry.belt.type] ?? next.gantry.belt.type
      }`
    );
  }
  if (prev.gantry.belt.core !== next.gantry.belt.core) {
    diffs.push(`Belt Core: ${prev.gantry.belt.core} → ${next.gantry.belt.core}`);
  }
  if (prev.gantry.belt.pretension_n !== next.gantry.belt.pretension_n) {
    diffs.push(`Belt Tension: ${prev.gantry.belt.pretension_n} N → ${next.gantry.belt.pretension_n} N`);
  }
  if ((prev.gantry.rail_preload ?? "Z0") !== (next.gantry.rail_preload ?? "Z0")) {
    diffs.push(`Rail Preload: ${prev.gantry.rail_preload ?? "Z0"} → ${next.gantry.rail_preload ?? "Z0"}`);
  }
  if ((prev.gantry.x_rail_preload ?? null) !== (next.gantry.x_rail_preload ?? null)) {
    diffs.push(
      `X Rail Preload: ${prev.gantry.x_rail_preload ?? "Default"} → ${next.gantry.x_rail_preload ?? "Default"}`
    );
  }
  if ((prev.gantry.y_rail_preload ?? null) !== (next.gantry.y_rail_preload ?? null)) {
    diffs.push(
      `Y Rail Preload: ${prev.gantry.y_rail_preload ?? "Default"} → ${next.gantry.y_rail_preload ?? "Default"}`
    );
  }
  if ((prev.gantry.z_rail_preload ?? null) !== (next.gantry.z_rail_preload ?? null)) {
    diffs.push(
      `Z Rail Preload: ${prev.gantry.z_rail_preload ?? "Default"} → ${next.gantry.z_rail_preload ?? "Default"}`
    );
  }
  if ((prev.gantry.rail_block_type ?? "H") !== (next.gantry.rail_block_type ?? "H")) {
    diffs.push(`Carriage Block: ${prev.gantry.rail_block_type ?? "H"} → ${next.gantry.rail_block_type ?? "H"}`);
  }
  if ((prev.gantry.rail_bolt_pitch_mm ?? 25) !== (next.gantry.rail_bolt_pitch_mm ?? 25)) {
    diffs.push(`Rail Bolt Pitch: ${prev.gantry.rail_bolt_pitch_mm ?? 25}mm → ${next.gantry.rail_bolt_pitch_mm ?? 25}mm`);
  }
  if ((prev.gantry.rail_backer_material ?? "none") !== (next.gantry.rail_backer_material ?? "none")) {
    diffs.push(`Rail Backer: ${prev.gantry.rail_backer_material ?? "none"} → ${next.gantry.rail_backer_material ?? "none"}`);
  }
  if ((prev.gantry.belt.idler_shaft_diameter_mm ?? 5) !== (next.gantry.belt.idler_shaft_diameter_mm ?? 5)) {
    diffs.push(
      `Idler Shaft: ${prev.gantry.belt.idler_shaft_diameter_mm ?? 5}mm → ${next.gantry.belt.idler_shaft_diameter_mm ?? 5}mm`
    );
  }
  if ((prev.gantry.belt.bearing_clearance_class ?? "CN") !== (next.gantry.belt.bearing_clearance_class ?? "CN")) {
    diffs.push(
      `Bearing Play: ${prev.gantry.belt.bearing_clearance_class ?? "CN"} → ${next.gantry.belt.bearing_clearance_class ?? "CN"}`
    );
  }
  if (prev.kinematics.max_velocity_mm_s !== next.kinematics.max_velocity_mm_s) {
    diffs.push(`Max Vel: ${prev.kinematics.max_velocity_mm_s} → ${next.kinematics.max_velocity_mm_s} mm/s`);
  }
  if (prev.kinematics.max_accel_mm_s2 !== next.kinematics.max_accel_mm_s2) {
    diffs.push(
      `Max Accel: ${prev.kinematics.max_accel_mm_s2.toLocaleString()} → ${next.kinematics.max_accel_mm_s2.toLocaleString()} mm/s²`
    );
  }
  if (prev.kinematics.input_shaper !== next.kinematics.input_shaper) {
    diffs.push(`Input Shaper: ${prev.kinematics.input_shaper.toUpperCase()} → ${next.kinematics.input_shaper.toUpperCase()}`);
  }
  const prevShaperFw = prev.kinematics.shaper_firmware ?? "klipper";
  const nextShaperFw = next.kinematics.shaper_firmware ?? "klipper";
  if (prevShaperFw !== nextShaperFw) {
    diffs.push(
      `Shaper Firmware: ${SHAPER_FIRMWARE_LABELS[prevShaperFw] ?? prevShaperFw} → ${
        SHAPER_FIRMWARE_LABELS[nextShaperFw] ?? nextShaperFw
      }`
    );
  }
  const prevDriveType = prev.kinematics.drive_type ?? "open_loop_stepper";
  const nextDriveType = next.kinematics.drive_type ?? "open_loop_stepper";
  if (prevDriveType !== nextDriveType) {
    diffs.push(
      `Drive Control: ${DRIVE_TYPE_LABELS[prevDriveType] ?? prevDriveType} → ${
        DRIVE_TYPE_LABELS[nextDriveType] ?? nextDriveType
      }`
    );
  }
  const prevNotch = prev.kinematics.notch_filter_hz ?? null;
  const nextNotch = next.kinematics.notch_filter_hz ?? null;
  if (prevNotch !== nextNotch) {
    const fmtNotch = (v: number | null) => (v != null && v > 0 ? `${Math.round(v)} Hz` : "Off");
    diffs.push(`Notch Filter: ${fmtNotch(prevNotch)} → ${fmtNotch(nextNotch)}`);
  }
  const prevVelBw = prev.kinematics.servo_vel_bw_hz ?? 450;
  const nextVelBw = next.kinematics.servo_vel_bw_hz ?? 450;
  if (nextDriveType !== "open_loop_stepper" && Math.round(prevVelBw) !== Math.round(nextVelBw)) {
    diffs.push(`Servo Vel BW: ${Math.round(prevVelBw)} Hz → ${Math.round(nextVelBw)} Hz`);
  }
  const prevPosBw = prev.kinematics.servo_pos_bw_hz ?? 25;
  const nextPosBw = next.kinematics.servo_pos_bw_hz ?? 25;
  if (nextDriveType !== "open_loop_stepper" && Math.round(prevPosBw) !== Math.round(nextPosBw)) {
    diffs.push(`Servo Pos BW: ${Math.round(prevPosBw)} Hz → ${Math.round(nextPosBw)} Hz`);
  }
  const prevVelInt = Boolean(prev.kinematics.servo_vel_integrator ?? false);
  const nextVelInt = Boolean(next.kinematics.servo_vel_integrator ?? false);
  if (nextDriveType === "foc_servo" && prevVelInt !== nextVelInt) {
    diffs.push(`FOC Velocity Integrator: ${prevVelInt ? "On" : "Off"} → ${nextVelInt ? "On" : "Off"}`);
  }
  const prevLpv = Boolean(prev.kinematics.lpv_workspace_scheduling ?? false);
  const nextLpv = Boolean(next.kinematics.lpv_workspace_scheduling ?? false);
  if (prevLpv !== nextLpv) {
    diffs.push(`LPV 3×3 Scheduling: ${prevLpv ? "On" : "Off"} → ${nextLpv ? "On" : "Off"}`);
  }
  const prevAwdSync = prev.kinematics.awd_sync_mode ?? "none";
  const nextAwdSync = next.kinematics.awd_sync_mode ?? "none";
  if (prevAwdSync !== nextAwdSync) {
    diffs.push(
      `AWD Sync: ${AWD_SYNC_LABELS[prevAwdSync] ?? prevAwdSync} → ${AWD_SYNC_LABELS[nextAwdSync] ?? nextAwdSync}`
    );
  }
  const prevEqBw = prev.kinematics.awd_equalizer_bw_hz ?? 2.0;
  const nextEqBw = next.kinematics.awd_equalizer_bw_hz ?? 2.0;
  if (Math.abs(prevEqBw - nextEqBw) >= 0.05) {
    diffs.push(`AWD Equalizer BW: ${prevEqBw.toFixed(1)} Hz → ${nextEqBw.toFixed(1)} Hz`);
  }
  const prevNotchDepth = prev.kinematics.notch_depth_db ?? 12.0;
  const nextNotchDepth = next.kinematics.notch_depth_db ?? 12.0;
  if (Math.abs(prevNotchDepth - nextNotchDepth) >= 0.05) {
    diffs.push(`Notch Depth: ${prevNotchDepth.toFixed(1)} dB → ${nextNotchDepth.toFixed(1)} dB`);
  }
  const prevNotchQ = prev.kinematics.notch_q ?? 1.75;
  const nextNotchQ = next.kinematics.notch_q ?? 1.75;
  if (Math.abs(prevNotchQ - nextNotchQ) >= 0.01) {
    diffs.push(`Notch Q: ${prevNotchQ.toFixed(2)} → ${nextNotchQ.toFixed(2)}`);
  }
  const prevPinRotor = Boolean(prev.kinematics.pin_rotor_ff ?? false);
  const nextPinRotor = Boolean(next.kinematics.pin_rotor_ff ?? false);
  if (prevPinRotor !== nextPinRotor) {
    diffs.push(`Pin-Rotor FF (0x65): ${prevPinRotor ? "On" : "Off"} → ${nextPinRotor ? "On" : "Off"}`);
  }
  const prevImuDamp = Boolean(prev.kinematics.toolhead_imu_active_damping ?? false);
  const nextImuDamp = Boolean(next.kinematics.toolhead_imu_active_damping ?? false);
  if (prevImuDamp !== nextImuDamp) {
    diffs.push(`Toolhead IMU Damping: ${prevImuDamp ? "On" : "Off"} → ${nextImuDamp ? "On" : "Off"}`);
  }
  const prevModeSpace = Boolean(prev.kinematics.mode_space_torque_ff ?? false);
  const nextModeSpace = Boolean(next.kinematics.mode_space_torque_ff ?? false);
  if (prevModeSpace !== nextModeSpace) {
    diffs.push(`Mode-Space Torque FF: ${prevModeSpace ? "On" : "Off"} → ${nextModeSpace ? "On" : "Off"}`);
  }
  if (
    (prev.kinematics.xy_stepper.preset_id ?? "") !== (next.kinematics.xy_stepper.preset_id ?? "") ||
    prev.kinematics.xy_stepper.name !== next.kinematics.xy_stepper.name
  ) {
    const prevM = prev.kinematics.xy_stepper.name.split("(")[0].trim() || prev.kinematics.xy_stepper.name;
    const nextM = next.kinematics.xy_stepper.name.split("(")[0].trim() || next.kinematics.xy_stepper.name;
    diffs.push(`XY Motor: ${prevM} → ${nextM}`);
  }
  const prevRunA = prev.kinematics.xy_stepper.run_current_a ?? Math.min(prev.kinematics.xy_stepper.rated_current_a, 1.2);
  const nextRunA = next.kinematics.xy_stepper.run_current_a ?? Math.min(next.kinematics.xy_stepper.rated_current_a, 1.2);
  if (Math.abs(prevRunA - nextRunA) >= 0.05) {
    diffs.push(`Motor Current: ${prevRunA.toFixed(1)}A → ${nextRunA.toFixed(1)}A`);
  }
  if (prev.kinematics.xy_stepper.supply_voltage_v !== next.kinematics.xy_stepper.supply_voltage_v) {
    diffs.push(
      `Stepper Voltage: ${prev.kinematics.xy_stepper.supply_voltage_v}V → ${next.kinematics.xy_stepper.supply_voltage_v}V`
    );
  }
  if (
    prev.toolhead.preset_id !== next.toolhead.preset_id &&
    next.toolhead.preset_id &&
    next.toolhead.preset_id !== "custom"
  ) {
    diffs.push(`Toolhead: ${prev.toolhead.name} → ${next.toolhead.name}`);
  }
  const prevMount = prev.toolhead.mount_material ?? "abs_printed";
  const nextMount = next.toolhead.mount_material ?? "abs_printed";
  if (prevMount !== nextMount) {
    diffs.push(
      `Toolhead Mount: ${MOUNT_MATERIAL_LABELS[prevMount] ?? prevMount} → ${
        MOUNT_MATERIAL_LABELS[nextMount] ?? nextMount
      }`
    );
  }
  const prevCarMat = prev.toolhead.carriage_mount_material ?? prevMount;
  const nextCarMat = next.toolhead.carriage_mount_material ?? nextMount;
  if (prevCarMat !== nextCarMat && (prev.toolhead.carriage_mount_material || next.toolhead.carriage_mount_material)) {
    diffs.push(
      `Backplate: ${MOUNT_MATERIAL_LABELS[prevCarMat] ?? prevCarMat} → ${MOUNT_MATERIAL_LABELS[nextCarMat] ?? nextCarMat}`
    );
  }
  const prevBodyMat = prev.toolhead.body_material ?? prevMount;
  const nextBodyMat = next.toolhead.body_material ?? nextMount;
  if (prevBodyMat !== nextBodyMat && (prev.toolhead.body_material || next.toolhead.body_material)) {
    diffs.push(
      `Toolhead Body: ${MOUNT_MATERIAL_LABELS[prevBodyMat] ?? prevBodyMat} → ${MOUNT_MATERIAL_LABELS[nextBodyMat] ?? nextBodyMat}`
    );
  }
  const prevHeMountMat = prev.toolhead.hotend_mount_material ?? prevBodyMat;
  const nextHeMountMat = next.toolhead.hotend_mount_material ?? nextBodyMat;
  if (prevHeMountMat !== nextHeMountMat && (prev.toolhead.hotend_mount_material || next.toolhead.hotend_mount_material)) {
    diffs.push(
      `Hotend Clamp: ${MOUNT_MATERIAL_LABELS[prevHeMountMat] ?? prevHeMountMat} → ${MOUNT_MATERIAL_LABELS[nextHeMountMat] ?? nextHeMountMat}`
    );
  }
  if ((prev.toolhead.hotend.preset_id ?? "") !== (next.toolhead.hotend.preset_id ?? "") && next.toolhead.hotend.preset_id) {
    diffs.push(`Hotend: ${prev.toolhead.hotend.name} → ${next.toolhead.hotend.name}`);
  }
  const prevHeStyle = prev.toolhead.hotend.mount_style ?? "rigid_4bolt_m3";
  const nextHeStyle = next.toolhead.hotend.mount_style ?? "rigid_4bolt_m3";
  if (prevHeStyle !== nextHeStyle) {
    diffs.push(
      `Hotend Mount: ${HOTEND_MOUNT_STYLE_LABELS[prevHeStyle] ?? prevHeStyle} → ${HOTEND_MOUNT_STYLE_LABELS[nextHeStyle] ?? nextHeStyle}`
    );
  }
  const prevHeStiff = Math.round(prev.toolhead.hotend.structural_stiffness_n_per_mm ?? 450);
  const nextHeStiff = Math.round(next.toolhead.hotend.structural_stiffness_n_per_mm ?? 450);
  if (prevHeStiff !== nextHeStiff && (prev.toolhead.hotend.structural_stiffness_n_per_mm != null || next.toolhead.hotend.structural_stiffness_n_per_mm != null)) {
    diffs.push(`Hotend Stiffness: ${prevHeStiff} → ${nextHeStiff} N/mm`);
  }
  const prevZProbe = prev.toolhead.z_probe_type ?? "static_eddy";
  const nextZProbe = next.toolhead.z_probe_type ?? "static_eddy";
  if (prevZProbe !== nextZProbe) {
    const prevLbl =
      catalog?.z_probes?.find((p) => p.id === prevZProbe)?.short_name ??
      Z_PROBE_LABELS[prevZProbe] ??
      prevZProbe;
    const nextLbl =
      catalog?.z_probes?.find((p) => p.id === nextZProbe)?.short_name ??
      Z_PROBE_LABELS[nextZProbe] ??
      nextZProbe;
    diffs.push(`Z-Probe: ${prevLbl} → ${nextLbl}`);
  }
  if (prev.toolhead.total_mass_g !== next.toolhead.total_mass_g) {
    diffs.push(`Toolhead Mass: ${prev.toolhead.total_mass_g}g → ${next.toolhead.total_mass_g}g`);
  }
  const prevThStiff = Math.round(prev.toolhead.internal_stiffness_n_per_mm ?? 450);
  const nextThStiff = Math.round(next.toolhead.internal_stiffness_n_per_mm ?? 450);
  if (prevThStiff !== nextThStiff) {
    diffs.push(`Toolhead Stiffness: ${prevThStiff} → ${nextThStiff} N/mm`);
  }
  const prevCogY = Math.round(Math.abs(prev.toolhead.cog_offset_mm?.[1] ?? 18));
  const nextCogY = Math.round(Math.abs(next.toolhead.cog_offset_mm?.[1] ?? 18));
  if (prevCogY !== nextCogY) {
    diffs.push(`CoG Forward Y: ${prevCogY}mm → ${nextCogY}mm`);
  }
  const prevCogZ = Math.round(Math.abs(prev.toolhead.cog_offset_mm?.[2] ?? 25));
  const nextCogZ = Math.round(Math.abs(next.toolhead.cog_offset_mm?.[2] ?? 25));
  if (prevCogZ !== nextCogZ) {
    diffs.push(`CoG Drop Z: ${prevCogZ}mm → ${nextCogZ}mm`);
  }
  const prevNozZ = Math.round(Math.abs(prev.toolhead.nozzle_offset_mm?.[2] ?? 62));
  const nextNozZ = Math.round(Math.abs(next.toolhead.nozzle_offset_mm?.[2] ?? 62));
  if (prevNozZ !== nextNozZ) {
    diffs.push(`Nozzle Drop Z: ${prevNozZ}mm → ${nextNozZ}mm`);
  }
  if (prev.toolhead.hotend.heater_power_w !== next.toolhead.hotend.heater_power_w) {
    diffs.push(`Heater Power: ${prev.toolhead.hotend.heater_power_w}W → ${next.toolhead.hotend.heater_power_w}W`);
  }
  if (prev.toolhead.hotend.melt_zone_length_mm !== next.toolhead.hotend.melt_zone_length_mm) {
    diffs.push(
      `Melt Zone: ${prev.toolhead.hotend.melt_zone_length_mm} → ${next.toolhead.hotend.melt_zone_length_mm} mm`
    );
  }
  if (prev.toolhead.hotend.nozzle_diameter_mm !== next.toolhead.hotend.nozzle_diameter_mm) {
    diffs.push(
      `Nozzle: ${prev.toolhead.hotend.nozzle_diameter_mm} → ${next.toolhead.hotend.nozzle_diameter_mm} mm`
    );
  }
  if (prev.toolhead.hotend.heatbreak_material !== next.toolhead.hotend.heatbreak_material) {
    diffs.push(
      `Heatbreak: ${shortCatalogName(prev.toolhead.hotend.heatbreak_material, catalog?.materials)} → ${shortCatalogName(
        next.toolhead.hotend.heatbreak_material,
        catalog?.materials
      )}`
    );
  }
  if (prev.toolhead.hotend.part_cooling_cfm !== next.toolhead.hotend.part_cooling_cfm) {
    diffs.push(`Cooling Fan: ${prev.toolhead.hotend.part_cooling_cfm} → ${next.toolhead.hotend.part_cooling_cfm} CFM`);
  }
  const prevBottomBrace = prev.toolhead.use_hotend_bottom_brace ?? true;
  const nextBottomBrace = next.toolhead.use_hotend_bottom_brace ?? true;
  if (prevBottomBrace !== nextBottomBrace) {
    diffs.push(`Hotend Bottom Brace: ${prevBottomBrace ? "On" : "Off"} → ${nextBottomBrace ? "On" : "Off"}`);
  }
  const prevShieldMode = prev.toolhead.nozzle_shield_mode ?? "auto";
  const nextShieldMode = next.toolhead.nozzle_shield_mode ?? "auto";
  if (prevShieldMode !== nextShieldMode) {
    const shieldLabel = (m: string) =>
      m === "microwaved" ? "Microwaved" : m === "stock" ? "Stock" : m === "none" ? "None" : "Auto";
    diffs.push(`Nozzle Shield: ${shieldLabel(prevShieldMode)} → ${shieldLabel(nextShieldMode)}`);
  }
  const prevCadCms = prev.use_cad_superelements ?? true;
  const nextCadCms = next.use_cad_superelements ?? true;
  if (prevCadCms !== nextCadCms) {
    diffs.push(
      `CAD Superelements (CMS): ${prevCadCms ? "On" : "Off"} → ${nextCadCms ? "On" : "Off"}`
    );
  }

  if (diffs.length === 0) return "Updated parameters";
  if (diffs.length <= 2) return diffs.join(" • ");
  return `${diffs[0]} (+${diffs.length - 1} more)`;
}

export default function App() {
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [selectedPreset, setSelectedPreset] = useState<string>("ldo_voron_trident_revd_300");
  const [setupDialog, setSetupDialog] = useState<"printer" | "import" | null>(null);
  const [resultsFocus, setResultsFocus] = useState<ResultsFocus>();
  const [designTab, setDesignTab] = useState<DesignTab>("params");
  const [guideOpen, setGuideOpen] = useState(false);
  const [guideTopic, setGuideTopic] = useState<GuideTopic>("start");
  const openGuide = useCallback((topic?: GuideTopic) => {
    if (topic) setGuideTopic(topic);
    setGuideOpen(true);
  }, []);
  const [filamentId, setFilamentId] = useState<string>("pla");
  const [spec, setSpec] = useState<PrinterSpecData | null>(null);
  const [yamlText, setYamlText] = useState<string>("");
  const [gcodeText, setGcodeText] = useState<string>("");
  const [sim, setSim] = useState<SimulationResponse | null>(null);
  const [solidFea, setSolidFea] = useState<SolidFEAResponse | null>(null);
  const [tetFea, setTetFea] = useState<TetFEAResponse | null>(null);
  const [activeSolidEngine, setActiveSolidEngine] = useState<SolidFeaEngine>("tet10");
  const [topoResult, setTopoResult] = useState<TopologyOptResponse | null>(null);
  const [topoLoading, setTopoLoading] = useState<boolean>(false);
  // Time-domain belt drive simulation (Belts tab card + Assembly-view playback)
  const [beltSimRun, setBeltSimRun] = useState<BeltSimRun | null>(null);
  const [beltSimLoading, setBeltSimLoading] = useState<boolean>(false);
  const [beltSimError, setBeltSimError] = useState<string | null>(null);
  const beltSimReqIdRef = useRef<number>(0);
  const beltSimAbortRef = useRef<AbortController | null>(null);
  const [beltPlayback] = useState<BeltPlaybackStore>(() => createBeltPlaybackStore());
  useEffect(() => () => beltPlayback.dispose(), [beltPlayback]);
  const openResults = useCallback((target: ResultsFocus["target"]) => {
    setRightSidebarCollapsed(false);
    setNarrowPane("results");
    setResultsFocus({ target });
  }, []);
  const [exportingStep, setExportingStep] = useState<boolean>(false);
  const [exportingDxf, setExportingDxf] = useState<boolean>(false);
  const [shareCopied, setShareCopied] = useState<boolean>(false);
  const shareTimerRef = useRef<number | null>(null);
  const [baselinePinned, setBaselinePinned] = useState<boolean>(false);
  const pinTimerRef = useRef<number | null>(null);
  const [compareDrawerOpen, setCompareDrawerOpen] = useState<boolean>(false);
  const [savedDrawerOpen, setSavedDrawerOpen] = useState<boolean>(false);
  const [savedBuilds, setSavedBuilds] = useState<SavedBuildEntry[]>(() => loadSavedBuilds());
  const [activeSavedBuildId, setActiveSavedBuildId] = useState<string | null>(null);
  const [skippedUpgrades, setSkippedUpgrades] = useState<SkippedUpgrade[]>([]);
  const [upgradeTargets, setUpgradeTargets] = useState(createUpgradeTargets);
  const upgradePreferences = useMemo(() => ({
    skipped: skippedUpgrades, setSkipped: setSkippedUpgrades,
    targets: upgradeTargets, setTargets: setUpgradeTargets,
  }), [skippedUpgrades, upgradeTargets]);
  const [lastAutoSavedAt, setLastAutoSavedAt] = useState<string | null>(null);
  const [savedStatusMsg, setSavedStatusMsg] = useState<string | null>(null);
  const [savedStatusErr, setSavedStatusErr] = useState<string | null>(null);
  const [bom, setBom] = useState<PrinterBOMResponse | null>(null);
  const [bomLoading, setBomLoading] = useState<boolean>(false);
  const [stockLengthMm, setStockLengthMm] = useState<number>(1000);
  const [loading, setLoading] = useState<boolean>(false);
  // Which pane is shown when the window is too narrow for all three (see .pane-switch in styles.css).
  const [narrowPane, setNarrowPane] = useState<"design" | "view" | "results">("design");
  const [optimizing, setOptimizing] = useState<boolean>(false);
  const [optObjective, setOptObjective] = useState<"balanced" | "speed" | "rigidity" | "budget">("balanced");
  const [optMessage, setOptMessage] = useState<string | null>(null);
  const [paretoOpen, setParetoOpen] = useState<boolean>(false);
  const [paretoLoading, setParetoLoading] = useState<boolean>(false);
  const [paretoData, setParetoData] = useState<ParetoOptResponse | null>(null);
  const [paretoError, setParetoError] = useState<string | null>(null);
  const [deepVerifyLoading, setDeepVerifyLoading] = useState<boolean>(false);
  const [deepVerifyResult, setDeepVerifyResult] = useState<DeepVerifyResponse | null>(null);
  const [viewingDeepSim, setViewingDeepSim] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // Baseline & change-tracking state
  const [baselineSim, setBaselineSim] = useState<SimulationResponse | null>(null);
  const [baselineBom, setBaselineBom] = useState<PrinterBOMResponse | null>(null);
  const [baselineSpec, setBaselineSpec] = useState<PrinterSpecData | null>(null);
  const baselineReading = useRef<import("./components/MeasuredUpgrade").SavedReading | null>(null);
  useEffect(() => { baselineReading.current = null; }, [baselineSpec]);
  const [baselineInputs, setBaselineInputs] = useState<SimulationInputs>({
    filamentId: "pla", toolheadRelPos: [0.5, 0.5, 0.5], panelMeshN: 3, gcodeText: "",
  });
  // Controls may already contain the next edit while a solve is pending.
  const committedInputs = useRef<SimulationInputs>(baselineInputs);
  const [baselineLabel, setBaselineLabel] = useState<string>("Stock Voron Trident 300");
  const [history, setHistory] = useState<HistorySnapshot[]>([]);
  const [lastChangeSummary, setLastChangeSummary] = useState<string | null>(null);
  const [compareMode, setCompareMode] = useState<CompareMode>("last");

  const initialAutoSaved = useMemo<StudioPersistedSettings | null>(() => {
    try {
      if (window.location.hash.startsWith("#spec=")) return null;
      return loadAutoSavedSession();
    } catch {
      return null;
    }
  }, []);

  const [viewMode, setViewMode] = useState<ViewMode>(() => {
    const saved = initialAutoSaved?.viewMode;
    return saved && saved !== "topology" ? saved : "assembly";
  });
  const [selectedModeIdx, setSelectedModeIdx] = useState<number>(
    () => initialAutoSaved?.selectedModeIdx ?? 0
  );
  const [feaScale, setFeaScale] = useState<number>(() => initialAutoSaved?.feaScale ?? 600);
  const [feaLoadCase, setFeaLoadCase] = useState<FeaLoadCase>(
    () => initialAutoSaved?.feaLoadCase ?? "xy"
  );
  const [sensitivityLens, setSensitivityLens] = useState<AdjointLens>(
    () => initialAutoSaved?.sensitivityLens ?? "print_impact"
  );
  const [modalColorMode, setModalColorMode] = useState<ModalColorMode>(
    () => initialAutoSaved?.modalColorMode ?? "relative"
  );
  const [modalScaleMode, setModalScaleMode] = useState<ModalScaleMode>(
    () => initialAutoSaved?.modalScaleMode ?? "impact"
  );
  const [studioMode, setStudioMode] = useState<StudioMode>(() =>
    loadStudioModePreference()
  );
  const [guidedStep, setGuidedStep] = useState<number>(0);
  const [guidedFocus, setGuidedFocus] = useState<{ target: "step" | "budget" | "parts"; controlId?: string }>();
  const [guidedGoal, setGuidedGoal] = useState<WizardGoal>(initialAutoSaved?.guidedGoal ?? "accel");
  const [settingsSearchOpen, setSettingsSearchOpen] = useState<boolean>(false);
  const [leftSidebarCollapsed, setLeftSidebarCollapsed] = useState<boolean>(false);
  const [rightSidebarCollapsed, setRightSidebarCollapsed] = useState<boolean>(false);
  const studioDetailLevel: MotionAmpViewLevel = studioModeToDetailLevel(studioMode);
  const handleStudioModeChange = useCallback((next: StudioMode) => {
    if (next !== "engineer") setDesignTab("params");
    if (next !== "guided") setGuidedFocus(undefined);
    setStudioMode(next);
    saveStudioModePreference(next);
  }, []);

  const handleToggleFocus3d = useCallback(() => {
    setLeftSidebarCollapsed((l) => {
      const bothCollapsed = l && rightSidebarCollapsed;
      if (bothCollapsed) {
        setRightSidebarCollapsed(false);
        return false;
      }
      setRightSidebarCollapsed(true);
      return true;
    });
  }, [rightSidebarCollapsed]);

  const handleUndoRef = useRef<(expected?: HistorySnapshot) => void>(() => {});
  const canUndoRef = useRef<boolean>(false);

  useEffect(() => {
    const onGlobalKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isEditable =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        Boolean(target?.isContentEditable);

      if (e.defaultPrevented || e.isComposing) return;
      const finding = (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k";
      if (document.querySelector('dialog[open], [role="dialog"][aria-modal="true"]')) {
        if (finding && target?.closest(".settings-search-dialog")) {
          e.preventDefault();
          setSettingsSearchOpen(false);
        }
        return;
      }
      if (e.key === "?" && !e.altKey && !e.metaKey && !e.ctrlKey && !isEditable && !e.repeat) {
        e.preventDefault();
        openGuide();
        return;
      }
      if (finding) {
        e.preventDefault();
        setSettingsSearchOpen((open) => !open);
        return;
      }
      if ((e.metaKey || e.ctrlKey) && !e.shiftKey && e.key.toLowerCase() === "z" && !isEditable) {
        if (canUndoRef.current) {
          e.preventDefault();
          handleUndoRef.current();
        }
        return;
      }
      if (!e.metaKey && !e.ctrlKey && !e.altKey && e.key.toLowerCase() === "f" && !isEditable &&
          !e.repeat && window.matchMedia("(min-width: 1101px)").matches) {
        e.preventDefault();
        handleToggleFocus3d();
      }
    };
    window.addEventListener("keydown", onGlobalKeyDown);
    return () => window.removeEventListener("keydown", onGlobalKeyDown);
  }, [handleToggleFocus3d, openGuide]);

  const specChanges = useMemo(
    () => diffPrinterSpecs(spec, baselineSpec, catalog),
    [spec, baselineSpec, catalog]
  );

  const handleEditPartSection = useCallback(
    (sectionId: string, stepIdx: number) => {
      setNarrowPane("design");
      setLeftSidebarCollapsed(false);
      if (studioMode === "guided") {
        setGuidedStep(stepIdx);
      } else {
        setDesignTab("params");
        requestAnimationFrame(() => jumpToSettingInDom(sectionId));
      }
    },
    [studioMode]
  );

  const handleMoveHead = useCallback(() => {
    setViewMode("assembly");
    setNarrowPane("view");
    requestAnimationFrame(() => jumpToSettingInDom("viewport_head_pos"));
  }, []);

  const handleSelectSearchResult = useCallback(
    (result: SettingsSearchResult) => {
      if (result.sectionId === "gcode") return openGcodeEditor();
      if (result.sectionId === "viewport_head_pos") return handleMoveHead();
      setNarrowPane("design");
      setLeftSidebarCollapsed(false);
      if (!result.requiresModeUpgrade && studioMode === "guided" && result.guidedStep != null) {
        setGuidedStep(result.guidedStep);
        setGuidedFocus({ target: "step", controlId: result.guidedControlId });
        return;
      }
      if (result.requiresModeUpgrade || studioMode === "guided") {
        handleStudioModeChange(result.minMode === "guided" ? "standard" : result.minMode);
      }
      setDesignTab("params");
      requestAnimationFrame(() => jumpToSettingInDom(result.sectionId, result.labelMatch, result.controlId));
    },
    [handleMoveHead, handleStudioModeChange, studioMode]
  );

  const handleJumpToSpecChange = useCallback(
    (change: SpecChangeItem) => {
      handleEditPartSection(change.sectionId, change.guidedStep);
    },
    [handleEditPartSection]
  );
  const handleDetailLevelChange = useCallback((next: MotionAmpViewLevel) => {
    handleStudioModeChange(detailLevelToStudioMode(next));
  }, [handleStudioModeChange]);
  const [inspectedPartId, setInspectedPartId] = useState<string | null>(null);
  const [flexIsolation, setFlexIsolation] = useState<FlexIsolationTarget>(NO_FLEX_ISOLATION);
  const [focusFlexRequest, setFocusFlexRequest] = useState<{
    target: FlexIsolationTarget;
    nonce: number;
  } | null>(null);
  const focusFlexNonceRef = useRef<number>(0);

  const handleIsolateFlexTarget = useCallback((target: FlexIsolationTarget) => {
    setFlexIsolation((prev) => {
      if (isSameFlexIsolation(prev, target)) {
        return NO_FLEX_ISOLATION;
      }
      focusFlexNonceRef.current += 1;
      setFocusFlexRequest({ target, nonce: focusFlexNonceRef.current });
      return target;
    });
    setViewMode((prevMode) =>
      prevMode === "fea_stress" || prevMode === "modal" || prevMode === "sensitivity"
        ? prevMode
        : "sensitivity"
    );
  }, []);
  const [layerLimit, setLayerLimit] = useState<number>(() => initialAutoSaved?.layerLimit ?? 999);
  const [toolheadRelPos, setToolheadRelPos] = useState<[number, number, number]>(
    () => initialAutoSaved?.toolheadRelPos ?? [0.5, 0.5, 0.5]
  );
  const [panelMeshN, setPanelMeshN] = useState<number>(() => initialAutoSaved?.panelMeshN ?? 3);
  const [showBedWarp, setShowBedWarp] = useState<boolean>(
    () => initialAutoSaved?.showBedWarp ?? false
  );
  const [toolheadPunchIn, setToolheadPunchIn] = useState<boolean>(
    () => initialAutoSaved?.toolheadPunchIn ?? false
  );
  const [studioSyncStatus, setStudioSyncStatus] = useState<"connected" | "syncing" | "offline">("syncing");
  const [pagesEngineStatus, setPagesEngineStatus] = useState<PagesEngineStatus>(() =>
    getPagesEngineStatus()
  );
  const [pagesProgress, setPagesProgress] = useState<PagesJobProgress | null>(() =>
    getPagesProgress()
  );
  const [localJobProgress, setLocalJobProgress] = useState<LocalJobProgress | null>(() =>
    getLocalProgress()
  );
  const [localUrlInput, setLocalUrlInput] = useState<string>(() => getLocalBackendUrl());
  const [localConnectBusy, setLocalConnectBusy] = useState<boolean>(false);
  const [runLocalModalOpen, setRunLocalModalOpen] = useState<boolean>(false);
  const [localBannerDismissed, setLocalBannerDismissed] = useState<boolean>(() => {
    try {
      return localStorage.getItem("printsim:dismissLocalBanner") === "1";
    } catch {
      return false;
    }
  });
  const [enginePopoverMsg, setEnginePopoverMsg] = useState<{
    kind: "info" | "error";
    text: string;
  } | null>(null);

  useEffect(() => {
    if (!IS_STATIC_PAGES) {
      return subscribeLocalProgress(setLocalJobProgress);
    }
    const unsubStatus = subscribePagesEngineStatus(setPagesEngineStatus);
    const unsubProg = subscribePagesProgress(setPagesProgress);
    return () => {
      unsubStatus();
      unsubProg();
    };
  }, []);
  const [openMenu, setOpenMenu] = useState<"optimize" | "export" | "engine" | null>(null);
  const optimizeMenuRef = useRef<HTMLDivElement | null>(null);
  const exportMenuRef = useRef<HTMLDivElement | null>(null);
  const engineMenuRef = useRef<HTMLDivElement | null>(null);

  // Refs for atomic history capture, live studio bridge & stale-request guarding
  const clientIdRef = useRef<string>(getOrCreateStudioClientId());
  const simReqIdRef = useRef<number>(0);
  const simAbortRef = useRef<AbortController | null>(null);
  const simInFlightRef = useRef<boolean>(false);
  const conduitAbortRef = useRef<AbortController | null>(null);
  const paretoReqIdRef = useRef<number>(0);
  const deepVerifyReqIdRef = useRef<number>(0);
  const simRef = useRef<SimulationResponse | null>(null);
  const bomRef = useRef<PrinterBOMResponse | null>(null);
  const baselineSpecRef = useRef<PrinterSpecData | null>(null);
  const specRef = useRef<PrinterSpecData | null>(null);
  const gcodeTextRef = useRef<string>("");
  const viewModeRef = useRef<ViewMode>("assembly");
  const selectedModeIdxRef = useRef<number>(0);
  const filamentRef = useRef<string>("pla");
  const lastChangeRef = useRef<string | null>(null);
  const catalogRef = useRef<CatalogResponse | null>(null);
  const stockLengthRef = useRef<number>(1000);
  const toolheadRelPosRef = useRef<[number, number, number]>([0.5, 0.5, 0.5]);
  const panelMeshNRef = useRef<number>(3);
  const hasHydratedRef = useRef<boolean>(false);
  const persistedSnapshotRef = useRef<StudioPersistedSettings | null>(null);
  const viewportCaptureRef = useRef<((frames?: number, delayMs?: number) => Promise<string[]>) | null>(null);

  simRef.current = sim;
  bomRef.current = bom;
  baselineSpecRef.current = baselineSpec;
  specRef.current = spec;
  gcodeTextRef.current = gcodeText;
  viewModeRef.current = viewMode;
  selectedModeIdxRef.current = selectedModeIdx;
  filamentRef.current = filamentId;
  lastChangeRef.current = lastChangeSummary;
  catalogRef.current = catalog;
  stockLengthRef.current = stockLengthMm;
  toolheadRelPosRef.current = toolheadRelPos;
  panelMeshNRef.current = panelMeshN;
  persistedSnapshotRef.current = spec
    ? {
        version: 1,
        savedAt: new Date().toISOString(),
        spec,
        skippedUpgrades,
        upgradeTargets,
        guidedGoal,
        selectedPreset,
        filamentId,
        toolheadRelPos,
        panelMeshN,
        stockLengthMm,
        viewMode,
        selectedModeIdx,
        feaScale,
        feaLoadCase,
        sensitivityLens,
        modalColorMode,
        modalScaleMode,
        showBedWarp,
        toolheadPunchIn,
        layerLimit,
        optObjective,
        gcodeText,
        baseline: baselineSpec
          ? { spec: baselineSpec, label: baselineLabel, ...baselineInputs }
          : undefined,
      }
    : null;

  const handleRegisterCapture = useCallback(
    (fn: (frames?: number, delayMs?: number) => Promise<string[]>) => {
      viewportCaptureRef.current = fn;
    },
    []
  );

  const prevSnapshot = history.length > 0 ? history[history.length - 1] : null;
  const prevSim = prevSnapshot?.sim ?? null;
  const prevBom = prevSnapshot?.bom ?? null;

  const fetchBomForSpec = useCallback(
    async (specData: PrinterSpecData, stockLen: number, signal?: AbortSignal): Promise<PrinterBOMResponse | null> => {
      try {
        const res = await fetch("/api/bom", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ spec: specData, stock_length_mm: stockLen }),
          signal,
        });
        if (!res.ok) return null;
        return (await res.json()) as PrinterBOMResponse;
      } catch {
        return null;
      }
    },
    []
  );

  const clearDeepVerify = useCallback(() => {
    deepVerifyReqIdRef.current += 1;
    setDeepVerifyResult(null);
    setViewingDeepSim(false);
    setDeepVerifyLoading(false);
  }, []);

  // A build edit cancels background upgrade previews so it can use the simulation worker.
  const previewAbortRef = useRef<AbortController>(new AbortController());

  /** Simulate and price a preview without replacing the active build. */
  const fetchSimAndBom = useCallback(
    async (
      candidate: PrinterSpecData,
      filament: string,
      signal?: AbortSignal,
      scope?: "hardware",
      inputs?: SimulationInputs
    ): Promise<FixPreviewResult | null> => {
      try {
        // The upgrade table needs hardware limits. Its print comparison times the selected file separately.
        const gcode = scope === "hardware" ? "" : inputs?.gcodeText ?? gcodeTextRef.current;
        const res = await fetch("/api/simulate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            spec: candidate,
            record_studio_session: false,
            include_toolpath_segments: scope !== "hardware",
            filament_id: filament,
            gcode_text: gcode && gcode.trim().length > 0 ? gcode : null,
            toolhead_rel_pos: inputs?.toolheadRelPos ?? toolheadRelPosRef.current,
            position_ref: "nozzle",
            panel_mesh_n: inputs?.panelMeshN ?? panelMeshNRef.current,
          }),
          signal,
        });
        if (!res.ok) return null;
        const data: SimulationResponse = await res.json();
        if (signal?.aborted) return null;
        const bom = await fetchBomForSpec(data.spec, stockLengthRef.current, signal);
        if (signal?.aborted) return null;
        return { sim: data, bom };
      } catch {
        return null;
      }
    },
    [fetchBomForSpec]
  );

  const previewSpecImpact = useCallback<FixPreviewRunner>(
    async (candidate, signal, scope) => {
      const editSignal = previewAbortRef.current.signal;
      if (signal.aborted || editSignal.aborted) return null;
      const ctl = new AbortController();
      const abort = () => ctl.abort();
      signal.addEventListener("abort", abort, { once: true });
      editSignal.addEventListener("abort", abort, { once: true });
      try {
        return await fetchSimAndBom(candidate, filamentRef.current, ctl.signal, scope);
      } finally {
        signal.removeEventListener("abort", abort);
        editSignal.removeEventListener("abort", abort);
      }
    },
    // Stock length affects the candidate BOM even when the printer simulation is unchanged.
    [fetchSimAndBom, stockLengthMm]
  );

  const runSimulate = useCallback(
    async (
      payload: { spec?: PrinterSpecData; yaml_text?: string },
      customGcode?: string,
      filOverride?: string,
      options?: {
        changeLabel?: string;
        printPayoff?: PrintUpgradePayoff;
        isBaselineReset?: boolean;
        baselineName?: string;
        /** Exact baseline label; overrides the default `Stock ${baselineName}`. */
        baselineLabel?: string;
        toolheadRelPosOverride?: [number, number, number];
        panelMeshNOverride?: number;
        historyBaseSim?: SimulationResponse | null;
        keepConduitPreview?: boolean;
        /** Session restore: the baseline is already set, so leave it and start a fresh history. */
        preserveBaseline?: boolean;
      }
    ) => {
      const reqId = ++simReqIdRef.current;
      previewAbortRef.current.abort();
      previewAbortRef.current = new AbortController();
      // A newer run supersedes any simulate still in flight: abort it so the browser engine can
      // drop it from its queue (and the local server connection is released) instead of making
      // the latest edit wait behind results that will be discarded anyway.
      simAbortRef.current?.abort();
      if (!options?.keepConduitPreview) {
        conduitAbortRef.current?.abort();
      }
      const abortCtl = new AbortController();
      simAbortRef.current = abortCtl;
      simInFlightRef.current = true;
      const activeFil = filOverride ?? filamentRef.current;
      const activeRelPos = options?.toolheadRelPosOverride ?? toolheadRelPosRef.current;
      const activePanelMeshN = options?.panelMeshNOverride ?? panelMeshNRef.current;
      const baseSimForHistory =
        options?.historyBaseSim !== undefined ? options.historyBaseSim : simRef.current;
      clearDeepVerify();
      setLoading(true);
      setBomLoading(true);
      setError(null);
      try {
        const res = await fetch("/api/simulate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            ...payload,
            filament_id: activeFil,
            gcode_text: customGcode && customGcode.trim().length > 0 ? customGcode : null,
            toolhead_rel_pos: activeRelPos,
            position_ref: "nozzle",
            panel_mesh_n: activePanelMeshN,
          }),
          signal: abortCtl.signal,
        });
        if (!res.ok) {
          const errBody = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(errBody.detail || "Simulation failed");
        }
        const data: SimulationResponse = await res.json();
        // Superseded while solving: skip state commit and follow-up BOM request entirely
        if (reqId !== simReqIdRef.current) return false;

        const solvedInputs: SimulationInputs = {
          filamentId: activeFil, toolheadRelPos: activeRelPos,
          panelMeshN: activePanelMeshN, gcodeText: customGcode ?? "",
        };
        const isFirstSim = !baseSimForHistory && !options?.preserveBaseline;
        if (options?.preserveBaseline) {
          setHistory([]);
          setLastChangeSummary(options.changeLabel ?? null);
          setCompareMode("baseline");
        } else if (options?.isBaselineReset) {
          const label =
            options.baselineLabel || `Stock ${options.baselineName || data.printer_name}`;
          setBaselineSim(data);
          setBaselineSpec(data.spec);
          setBaselineInputs(solvedInputs);
          setBaselineLabel(label);
          setHistory([]);
          setLastChangeSummary(null);
          setCompareMode("last");
        } else if (baseSimForHistory) {
          const snap: HistorySnapshot = {
            sim: baseSimForHistory,
            bom: bomRef.current,
            spec: baseSimForHistory.spec,
            ...committedInputs.current,
            label: lastChangeRef.current,
            printPayoff: options?.printPayoff,
          };
          setHistory((prev) => [...prev.slice(-19), snap]);
          const resolvedLabel =
            options?.changeLabel ||
            describeSpecDiff(baseSimForHistory.spec, data.spec, catalogRef.current);
          setLastChangeSummary(resolvedLabel);
          setCompareMode("last");
        } else {
          // First simulation ever loaded
          setBaselineSim(data);
          setBaselineSpec(data.spec);
          setBaselineInputs(solvedInputs);
          setBaselineLabel(`Stock ${data.printer_name}`);
        }

        // Commit simulation immediately so 3D viewport & KPIs update without waiting on /api/bom
        committedInputs.current = solvedInputs;
        setSim(data);
        setBom(null);
        if (options?.isBaselineReset || isFirstSim) setBaselineBom(null);
        setSpec(data.spec);
        setYamlText(data.yaml_text);
        setLayerLimit(Math.max(0, data.virtual_print.layer_count - 1));
        setLoading(false);
        simInFlightRef.current = false;

        // Fetch BOM asynchronously in the background without delaying the viewport
        const requestedStockLength = stockLengthRef.current;
        void fetchBomForSpec(data.spec, requestedStockLength).then((bomData) => {
          if (reqId !== simReqIdRef.current || requestedStockLength !== stockLengthRef.current) return;
          setBom(bomData);
          if (options?.isBaselineReset || isFirstSim) {
            setBaselineBom(bomData);
          }
          setBomLoading(false);
        });
        return true;
      } catch (e) {
        if (reqId === simReqIdRef.current) {
          const isAbort = e instanceof DOMException && e.name === "AbortError";
          if (!isAbort) {
            setError(e instanceof Error ? e.message : String(e));
          }
        }
        return false;
      } finally {
        if (reqId === simReqIdRef.current) {
          simInFlightRef.current = false;
          setLoading(false);
          setBomLoading(false);
        }
      }
    },
    [clearDeepVerify, fetchBomForSpec]
  );

  const runConduitsFast = useCallback(
    async (
      nextSpec: PrinterSpecData,
      currentSim: SimulationResponse,
      options: {
        changeLabel: string;
        mode: "commit" | "preview";
        pairedSimReqId?: number;
      }
    ): Promise<boolean> => {
      conduitAbortRef.current?.abort();
      const abortCtl = new AbortController();
      conduitAbortRef.current = abortCtl;

      const reqIdAtStart =
        options.mode === "commit" ? ++simReqIdRef.current : (options.pairedSimReqId ?? simReqIdRef.current);

      const geom = currentSim.geometry;
      const thNodeId = geom.toolhead_node_id || "toolhead";
      const thNode = geom.nodes.find((n) => n.id === thNodeId);
      const baseNodeId =
        geom.toolhead_junction_node_id || geom.toolhead_cog_node_id || thNodeId;

      const sf = currentSim.static_fea;
      const dispXMap = sf.nodal_displacements_x_mm ?? sf.nodal_displacements_mm;
      const dispYMap = sf.nodal_displacements_y_mm ?? sf.nodal_displacements_mm;
      const rotXMap = sf.nodal_rotations_x_mrad ?? sf.nodal_rotations_mrad;
      const rotYMap = sf.nodal_rotations_y_mrad ?? sf.nodal_rotations_mrad;
      const dX = dispXMap?.[baseNodeId];
      const dY = dispYMap?.[baseNodeId];
      const rX = rotXMap?.[baseNodeId];
      const rY = rotYMap?.[baseNodeId];

      const modes = currentSim.modal_fea?.modes ?? [];
      const globalModeFreqs: number[] = [];
      const globalModeBaseVecs: number[][] = [];
      for (const m of modes) {
        globalModeFreqs.push(m.frequency_hz);
        const v = m.nodal_vectors?.[baseNodeId] ?? m.nodal_vectors?.[thNodeId] ?? [0, 0, 0];
        const r = m.nodal_rotations?.[baseNodeId] ?? m.nodal_rotations?.[thNodeId] ?? [0, 0, 0];
        globalModeBaseVecs.push([v[0], v[1], v[2], r[0], r[1], r[2]]);
      }

      try {
        const res = await fetch("/api/conduits", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            spec: nextSpec,
            toolhead_rel_pos: toolheadRelPosRef.current,
            toolhead_world_mm: thNode ? thNode.position_mm : null,
            base_disp_x_um: dX ? [dX[0] * 1000, dX[1] * 1000, dX[2] * 1000] : null,
            base_disp_y_um: dY ? [dY[0] * 1000, dY[1] * 1000, dY[2] * 1000] : null,
            base_rot_x_rad: rX ? [rX[0] * 1e-3, rX[1] * 1e-3, rX[2] * 1e-3] : null,
            base_rot_y_rad: rY ? [rY[0] * 1e-3, rY[1] * 1e-3, rY[2] * 1e-3] : null,
            global_mode_freqs_hz: globalModeFreqs,
            global_mode_base_vecs: globalModeBaseVecs,
          }),
          signal: abortCtl.signal,
        });
        if (!res.ok) return false;
        const patch = (await res.json()) as {
          umbilical: SimulationResponse["geometry"]["umbilical"];
          cpap_hose: SimulationResponse["geometry"]["cpap_hose"];
          umbilical_fea: NonNullable<SimulationResponse["toolhead_accessories_fea"]>["umbilical"];
          cpap_hose_fea: NonNullable<SimulationResponse["toolhead_accessories_fea"]>["cpap_hose"];
          spec: PrinterSpecData;
          yaml_text: string;
        };

        // Ignore if superseded by a newer simulation or if the full sim already landed
        if (abortCtl.signal.aborted || reqIdAtStart !== simReqIdRef.current) return false;
        if (options.mode === "preview" && !simInFlightRef.current) return false;

        const baseForPatch = simRef.current ?? currentSim;
        // Preserve static_fea, modal_fea, geometry.nodes/members/belts/etc. object references
        // so PrinterViewport skips full scene rebuild and only rebuilds the conduit subgroup!
        const patchedSim: SimulationResponse = {
          ...baseForPatch,
          spec: patch.spec,
          yaml_text: patch.yaml_text,
          geometry: {
            ...baseForPatch.geometry,
            umbilical: patch.umbilical,
            cpap_hose: patch.cpap_hose,
          },
          toolhead_accessories_fea: {
            ...(baseForPatch.toolhead_accessories_fea ?? {}),
            umbilical: patch.umbilical_fea,
            cpap_hose: patch.cpap_hose_fea,
          },
        };

        if (options.mode === "commit") {
          const snap: HistorySnapshot = {
            sim: baseForPatch,
            bom: bomRef.current,
            spec: baseForPatch.spec,
            ...committedInputs.current,
            label: lastChangeRef.current,
          };
          setHistory((prev) => [...prev.slice(-19), snap]);
          setLastChangeSummary(options.changeLabel);
          setCompareMode("last");
          setSpec(patch.spec);
          setYamlText(patch.yaml_text);
        }
        setSim(patchedSim);
        return true;
      } catch {
        return false;
      }
    },
    []
  );

  // Refresh BOM when user switches stock bar length (1000mm <-> 2000mm)
  const handleStockLengthChange = useCallback(
    async (lenMm: number) => {
      setStockLengthMm(lenMm);
      stockLengthRef.current = lenMm;
      if (!simRef.current) return;
      const currentSpec = simRef.current.spec;
      setBomLoading(true);
      try {
        const [curBom, baseBom] = await Promise.all([
          fetchBomForSpec(currentSpec, lenMm),
          baselineSpec ? fetchBomForSpec(baselineSpec, lenMm) : Promise.resolve(null),
        ]);
        if (lenMm !== stockLengthRef.current) return;
        if (currentSpec === simRef.current?.spec) setBom(curBom);
        if (baselineSpec === baselineSpecRef.current) setBaselineBom(baseBom);
      } finally {
        if (lenMm === stockLengthRef.current && currentSpec === simRef.current?.spec) setBomLoading(false);
      }
    },
    [baselineSpec, fetchBomForSpec]
  );

  const runPartFea = useCallback(
    async (params: {
      preset: string;
      materialId: string;
      forceN: [number, number, number];
      fdmAnisotropic: boolean;
      engine: SolidFeaEngine;
    }) => {
      setLoading(true);
      setError(null);
      try {
        if (params.engine === "tet10") {
          const res = await fetch("/api/fea/tet-part", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              preset: params.preset,
              material_id: params.materialId,
              force_n: params.forceN,
              order: 2,
              fdm_anisotropic: params.fdmAnisotropic,
            }),
          });
          if (!res.ok) {
            const errBody = await res.json().catch(() => ({ detail: res.statusText }));
            throw new Error(errBody.detail || "Curved Tet10 FEA failed");
          }
          const data: TetFEAResponse = await res.json();
          setTetFea(data);
          setActiveSolidEngine("tet10");
          setViewMode("solid_part");
        } else {
          const res = await fetch("/api/fea/solid-part", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              preset: params.preset,
              material_id: params.materialId,
              force_n: params.forceN,
              fdm_anisotropic: params.fdmAnisotropic,
            }),
          });
          if (!res.ok) {
            const errBody = await res.json().catch(() => ({ detail: res.statusText }));
            throw new Error(errBody.detail || "Solid Hex8 FEA failed");
          }
          const data: SolidFEAResponse = await res.json();
          setSolidFea(data);
          setActiveSolidEngine("hex8");
          setViewMode("solid_part");
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setLoading(false);
      }
    },
    []
  );

  const runStlFea = useCallback(
    async (params: {
      file: File;
      materialId: string;
      fixedFace: string;
      loadFace: string;
      forceN: [number, number, number];
      fdmAnisotropic: boolean;
    }) => {
      setLoading(true);
      setError(null);
      try {
        const buf = await params.file.arrayBuffer();
        const b64 = arrayBufferToBase64(buf);
        const ext = params.file.name.split(".").pop()?.toLowerCase() || "stl";

        if (ext === "step" || ext === "stp") {
          const res = await fetch("/api/fea/tet-step", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              part_name: params.file.name,
              step_base64: b64,
              material_id: params.materialId,
              fixed_face: params.fixedFace,
              load_face: params.loadFace,
              force_n: params.forceN,
              order: 2,
              fdm_anisotropic: params.fdmAnisotropic,
            }),
          });
          if (!res.ok) {
            const errBody = await res.json().catch(() => ({ detail: res.statusText }));
            throw new Error(errBody.detail || "STEP Tet10 FEA failed");
          }
          const data: TetFEAResponse = await res.json();
          setTetFea(data);
          setActiveSolidEngine("tet10");
          setViewMode("solid_part");
        } else {
          const res = await fetch("/api/fea/solid-stl", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              part_name: params.file.name,
              stl_base64: b64,
              file_type: ext,
              material_id: params.materialId,
              fixed_face: params.fixedFace,
              load_face: params.loadFace,
              force_n: params.forceN,
              fdm_anisotropic: params.fdmAnisotropic,
            }),
          });
          if (!res.ok) {
            const errBody = await res.json().catch(() => ({ detail: res.statusText }));
            throw new Error(errBody.detail || "STL Solid FEA failed");
          }
          const data: SolidFEAResponse = await res.json();
          setSolidFea(data);
          setActiveSolidEngine("hex8");
          setViewMode("solid_part");
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setLoading(false);
      }
    },
    []
  );

  const handleDownloadPartStep = useCallback(async (preset: string) => {
    setExportingStep(true);
    setError(null);
    try {
      const res = await fetch("/api/export/part-step", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(errBody.detail || "Bracket STEP export failed");
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${preset}.step`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setExportingStep(false);
    }
  }, []);

  const runTopoOpt = useCallback(async (params: TopoOptRequestParams) => {
    setTopoLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/fea/topology-optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          preset: params.preset,
          material_id: params.materialId,
          force_n: params.forceN,
          target_volume_fraction: params.targetVolumeFraction,
          iterations: params.iterations,
          preserve_boundaries: params.preserveBoundaries,
          fdm_anisotropic: params.fdmAnisotropic,
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(errBody.detail || "Topology optimization failed");
      }
      const data: TopologyOptResponse = await res.json();
      setTopoResult(data);
      setViewMode("topology");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setTopoLoading(false);
    }
  }, []);

  // Time-domain CoreXY belt drive simulation (runs in browser WASM heavy worker or local server).
  // The result stays here so the Shaper-tab card and the Assembly view play back the same run.
  const runBeltSim = useCallback(
    async (
      choice: BeltSimScenarioChoice,
      runSpec: PrinterSpecData,
      options?: { fastPreview?: boolean; enableYaw?: boolean }
    ) => {
      const scenario = BELT_SIM_SCENARIOS.find((s) => s.id === choice) ?? BELT_SIM_SCENARIOS[0];
      const reqId = ++beltSimReqIdRef.current;
      beltSimAbortRef.current?.abort();
      const abortCtl = new AbortController();
      beltSimAbortRef.current = abortCtl;
      beltPlayback.pause();
      setBeltSimLoading(true);
      setBeltSimError(null);
      try {
        const res = await fetch("/api/belt-sim", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            spec: runSpec,
            scenario: scenario.scenario,
            axis: scenario.axis,
            toolhead_rel_pos: toolheadRelPosRef.current,
            include_series: true,
            include_frames: true,
            fast_preview: Boolean(options?.fastPreview),
            enable_yaw: Boolean(options?.enableYaw),
          }),
          signal: abortCtl.signal,
        });
        if (res.status === 404 || res.status === 405) {
          throw new Error("This PrintSim server has no belt simulation yet: update it and restart printsim serve.");
        }
        if (!res.ok) {
          const errBody = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(errBody.detail || "Belt simulation failed");
        }
        const data: BeltSimResponse = await res.json();
        if (reqId !== beltSimReqIdRef.current) return;
        setBeltSimRun({ result: data, scenarioChoice: scenario.id, specKey: JSON.stringify(runSpec) });
        const frameTimes = data.frames?.t_ms;
        beltPlayback.load(
          frameTimes && frameTimes.length > 0 ? frameTimes[frameTimes.length - 1] : data.trajectory.duration_ms
        );
      } catch (e) {
        if (reqId !== beltSimReqIdRef.current) return;
        if (e instanceof DOMException && e.name === "AbortError") return;
        const msg = e instanceof Error ? e.message : String(e);
        setBeltSimError(msg ? msg[0].toUpperCase() + msg.slice(1) : "Belt simulation failed");
      } finally {
        if (reqId === beltSimReqIdRef.current) setBeltSimLoading(false);
      }
    },
    [beltPlayback]
  );

  const cancelBeltSim = useCallback(() => {
    beltSimReqIdRef.current += 1;
    beltSimAbortRef.current?.abort();
    beltSimAbortRef.current = null;
    setBeltSimLoading(false);
  }, []);

  const downloadTopoStl = useCallback(async (params: TopoOptRequestParams) => {
    setTopoLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/fea/topology-optimize/stl", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          preset: params.preset,
          material_id: params.materialId,
          force_n: params.forceN,
          target_volume_fraction: params.targetVolumeFraction,
          iterations: params.iterations,
          preserve_boundaries: params.preserveBoundaries,
          fdm_anisotropic: params.fdmAnisotropic,
          smooth_iterations: 0,
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(errBody.detail || "Topology STL export failed");
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${params.preset}_topo_${Math.round(params.targetVolumeFraction * 100)}pct.stl`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setTopoLoading(false);
    }
  }, []);

  const clearSpecHashIfPresent = useCallback(() => {
    try {
      if (window.location.hash.startsWith("#spec=")) {
        window.history.replaceState(
          null,
          "",
          `${window.location.pathname}${window.location.search}`
        );
      }
    } catch {
      // Ignore history API errors in restricted contexts
    }
  }, []);

  const applyPersistedSettings = useCallback(
    async (
      settings: StudioPersistedSettings,
      options?: {
        baselineName?: string;
        activeBuildId?: string | null;
        clearHash?: boolean;
        /** Re-pin the saved baseline (browser refresh) instead of making this spec the baseline. */
        restoreBaseline?: boolean;
      }
    ): Promise<boolean> => {
      const safeViewMode: ViewMode =
        settings.viewMode === "topology" ? "assembly" : settings.viewMode;

      setSelectedPreset(settings.selectedPreset);
      setSkippedUpgrades(settings.skippedUpgrades ?? []);
      setUpgradeTargets(settings.upgradeTargets ?? createUpgradeTargets());
      setGuidedGoal(settings.guidedGoal ?? "accel");
      setFilamentId(settings.filamentId);
      setToolheadRelPos(settings.toolheadRelPos);
      setPanelMeshN(settings.panelMeshN);
      setStockLengthMm(settings.stockLengthMm);
      setViewMode(safeViewMode);
      setSelectedModeIdx(settings.selectedModeIdx);
      setFeaScale(settings.feaScale);
      setFeaLoadCase(settings.feaLoadCase);
      setSensitivityLens(settings.sensitivityLens);
      setModalColorMode(settings.modalColorMode);
      setModalScaleMode(settings.modalScaleMode);
      setShowBedWarp(settings.showBedWarp);
      setToolheadPunchIn(Boolean(settings.toolheadPunchIn));
      if (typeof settings.layerLimit === "number" && Number.isFinite(settings.layerLimit)) {
        setLayerLimit(settings.layerLimit);
      }
      setOptObjective(settings.optObjective);
      setGcodeText(settings.gcodeText ?? "");
      setSpec(settings.spec);
      setOptMessage(null);
      if (options?.activeBuildId !== undefined) {
        setActiveSavedBuildId(options.activeBuildId);
      }
      if (options?.clearHash) {
        clearSpecHashIfPresent();
      }

      filamentRef.current = settings.filamentId;
      toolheadRelPosRef.current = settings.toolheadRelPos;
      panelMeshNRef.current = settings.panelMeshN;
      stockLengthRef.current = settings.stockLengthMm;
      viewModeRef.current = safeViewMode;
      selectedModeIdxRef.current = settings.selectedModeIdx;
      gcodeTextRef.current = settings.gcodeText ?? "";
      specRef.current = settings.spec;

      const savedBaseline = options?.restoreBaseline ? settings.baseline : undefined;
      const restoredInputs = savedBaseline && {
        filamentId: savedBaseline.filamentId,
        toolheadRelPos: savedBaseline.toolheadRelPos ?? settings.toolheadRelPos,
        panelMeshN: savedBaseline.panelMeshN ?? settings.panelMeshN,
        gcodeText: savedBaseline.gcodeText ?? settings.gcodeText ?? "",
      };
      if (
        savedBaseline && restoredInputs &&
        (restoredInputs.filamentId !== settings.filamentId ||
          restoredInputs.panelMeshN !== settings.panelMeshN ||
          restoredInputs.gcodeText !== (settings.gcodeText ?? "") ||
          restoredInputs.toolheadRelPos.some((v, i) => v !== settings.toolheadRelPos[i]) ||
          JSON.stringify(savedBaseline.spec) !== JSON.stringify(settings.spec))
      ) {
        // Rebuild the baseline first (with its BOM, for cost deltas), then load the edited spec
        // on top of it, so "N modified vs stock" and Change Impact survive the refresh.
        const base = await fetchSimAndBom(savedBaseline.spec, savedBaseline.filamentId, undefined, undefined, restoredInputs);
        if (base) {
          setBaselineSim(base.sim);
          setBaselineSpec(base.sim.spec);
          setBaselineBom(base.bom);
          setBaselineInputs(restoredInputs);
          setBaselineLabel(savedBaseline.label);
          return runSimulate({ spec: settings.spec }, settings.gcodeText ?? "", settings.filamentId, {
            preserveBaseline: true,
            changeLabel: `Restored session vs ${savedBaseline.label}`,
            toolheadRelPosOverride: settings.toolheadRelPos,
            panelMeshNOverride: settings.panelMeshN,
          });
        }
        // Baseline no longer simulates (e.g. catalog changed): fall back to pinning this spec.
      }

      return runSimulate(
        { spec: settings.spec },
        settings.gcodeText ?? "",
        settings.filamentId,
        {
          isBaselineReset: true,
          baselineName: options?.baselineName || settings.spec.name || "Saved Build",
          // Unchanged session: keep the saved label (e.g. "Pinned: …") rather than "Stock <name>".
          baselineLabel: savedBaseline?.label,
          toolheadRelPosOverride: settings.toolheadRelPos,
          panelMeshNOverride: settings.panelMeshN,
        }
      );
    },
    [clearSpecHashIfPresent, fetchSimAndBom, runSimulate]
  );

  // Keep the current machine intact until the replacement has actually solved.
  const presetRequest = useRef(0);
  const loadPreset = useCallback(
    async (presetId: string) => {
      if (!presetId) return false;
      const request = ++presetRequest.current;
      const previousSolve = simReqIdRef.current;
      try {
        const res = await fetch(`/api/presets/${presetId}`);
        if (!res.ok) throw new Error("Could not load this printer. Choose another model or retry.");
        const data = await res.json();
        if (request !== presetRequest.current || previousSolve !== simReqIdRef.current) return false;
        const ok = await runSimulate({ spec: data.spec }, gcodeTextRef.current, undefined, {
          isBaselineReset: true,
          baselineName: data.spec?.name,
        });
        if (!ok) return false;
        setSelectedPreset(presetId);
        saveBaseMachineChosenPreference(true);
        setActiveSavedBuildId(null);
        setOptMessage(null);
        clearSpecHashIfPresent();
        setSkippedUpgrades([]);
        setUpgradeTargets(createUpgradeTargets());
        return true;
      } catch (err) {
        if (request === presetRequest.current) setError(err instanceof Error ? err.message : String(err));
        return false;
      }
    },
    [clearSpecHashIfPresent, runSimulate]
  );

  const selectPreset = async (presetId: string) => {
    if (presetId === selectedPreset) return true;
    const replacingBuild = !!spec && (!selectedPreset || specChanges.length > 0 ||
      !baselineLabel.startsWith("Stock ") || history.length > 0);
    if (replacingBuild && !window.confirm(
      "Switch printers? This replaces your current settings, comparison baseline and undo history with the new kit."
    )) return false;
    return loadPreset(presetId);
  };

  useEffect(() => {
    (async () => {
      try {
        const res = await fetch("/api/catalog");
        const data: CatalogResponse = await res.json();
        setCatalog(data);
        const firstId =
          data.presets.find((p) => p.id === "ldo_voron_trident_revd_300")?.id ||
          data.presets.find((p) => p.id === "corexy_fixed_gantry_300")?.id ||
          data.presets[0]?.id;

        const sharedSpec = decodeSpecFromHash(window.location.hash);
        if (sharedSpec) {
          setSelectedPreset("");
          setSpec(sharedSpec);
          await runSimulate({ spec: sharedSpec }, gcodeTextRef.current, undefined, {
            isBaselineReset: true,
            baselineName: sharedSpec.name || "Shared Build",
          });
        } else {
          const autoSaved = loadAutoSavedSession();
          let restoredOk = false;
          if (autoSaved) {
            const validPreset =
              autoSaved.selectedPreset &&
              data.presets.some((p) => p.id === autoSaved.selectedPreset)
                ? autoSaved.selectedPreset
                : "";
            const validFilament = data.filaments.some((f) => f.id === autoSaved.filamentId)
              ? autoSaved.filamentId
              : "pla";
            restoredOk = await applyPersistedSettings(
              {
                ...autoSaved,
                selectedPreset: validPreset,
                filamentId: validFilament,
              },
              { baselineName: autoSaved.spec.name || "Restored Session", restoreBaseline: true }
            );
            if (restoredOk) {
              setLastAutoSavedAt(autoSaved.savedAt);
            }
          }
          if (!restoredOk && firstId) {
            const alreadyChose = loadBaseMachineChosenPreference();
            const loaded = await loadPreset(firstId);
            if (loaded && !alreadyChose) {
              setSetupDialog("printer");
            }
          }
        }
        hasHydratedRef.current = true;
      } catch {
        setError("Failed to connect to PrintSim backend API on /api. Is `printsim serve` running?");
      }
    })();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Lazily preload default Curved Tet10 bracket FEA (with Hex8 fallback) only when Part FEA /
  // Topology view is opened, avoiding an expensive 3D solid FEA solve on every initial page load.
  const partFeaPreloadedRef = useRef<boolean>(false);
  useEffect(() => {
    if (
      partFeaPreloadedRef.current ||
      tetFea !== null ||
      solidFea !== null ||
      (viewMode !== "solid_part" && viewMode !== "topology")
    ) {
      return;
    }
    partFeaPreloadedRef.current = true;
    let cancelled = false;
    (async () => {
      try {
        const tetRes = await fetch("/api/fea/tet-part", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            preset: "corner_gusset",
            material_id: "pa12_cf_printed",
            force_n: [60, 0, 0],
            order: 2,
            fdm_anisotropic: true,
          }),
        });
        if (!cancelled && tetRes.ok) {
          setTetFea(await tetRes.json());
          setActiveSolidEngine("tet10");
          return;
        }
        const pRes = await fetch("/api/fea/solid-part", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ preset: "corner_gusset", material_id: "abs_printed" }),
        });
        if (!cancelled && pRes.ok) {
          setSolidFea(await pRes.json());
          setActiveSolidEngine("hex8");
        }
      } catch {
        partFeaPreloadedRef.current = false;
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [viewMode, tetFea, solidFea]);

  // Auto-save active studio settings to localStorage so browser refreshes never lose edits
  useEffect(() => {
    if (!hasHydratedRef.current || !spec) return;
    const timer = window.setTimeout(() => {
      const snapshot = persistedSnapshotRef.current;
      if (!snapshot) return;
      const res = saveAutoSavedSession({
        ...snapshot,
        savedAt: new Date().toISOString(),
      });
      if (res.ok && res.data) {
        setLastAutoSavedAt(res.data);
      }
    }, 250);
    return () => window.clearTimeout(timer);
  }, [
    spec,
    selectedPreset,
    skippedUpgrades,
    upgradeTargets,
    guidedGoal,
    filamentId,
    toolheadRelPos,
    panelMeshN,
    stockLengthMm,
    viewMode,
    selectedModeIdx,
    feaScale,
    feaLoadCase,
    sensitivityLens,
    modalColorMode,
    modalScaleMode,
    showBedWarp,
    toolheadPunchIn,
    layerLimit,
    optObjective,
    gcodeText,
    baselineSpec,
    baselineLabel,
    baselineInputs,
  ]);

  // Flush pending auto-save synchronously if user refreshes immediately after an edit
  useEffect(() => {
    const flushAutoSave = () => {
      if (!hasHydratedRef.current || !persistedSnapshotRef.current) return;
      saveAutoSavedSession({
        ...persistedSnapshotRef.current,
        savedAt: new Date().toISOString(),
      });
    };
    window.addEventListener("pagehide", flushAutoSave);
    window.addEventListener("beforeunload", flushAutoSave);
    return () => {
      window.removeEventListener("pagehide", flushAutoSave);
      window.removeEventListener("beforeunload", flushAutoSave);
    };
  }, []);

  const handleOpenSavedBuilds = useCallback(() => {
    setSavedStatusMsg(null);
    setSavedStatusErr(null);
    setSavedBuilds(loadSavedBuilds());
    setSavedDrawerOpen(true);
  }, []);

  const handleSaveBuild = useCallback(
    (name: string, overwriteId?: string) => {
      const snapshot = persistedSnapshotRef.current;
      if (!snapshot) return;
      const res = upsertSavedBuild(name, snapshot, overwriteId);
      if (!res.ok || !res.data) {
        setSavedStatusErr(res.error || "Failed to save build");
        setSavedStatusMsg(null);
        return;
      }
      setSavedBuilds(res.data.builds);
      setActiveSavedBuildId(res.data.entry.id);
      setSavedStatusErr(null);
      setSavedStatusMsg(`Saved "${res.data.entry.name}"`);
    },
    []
  );

  const handleLoadSavedBuild = useCallback(
    async (entry: SavedBuildEntry) => {
      setSavedStatusErr(null);
      const ok = await applyPersistedSettings(entry.settings, {
        baselineName: entry.name,
        activeBuildId: entry.id,
        clearHash: true,
      });
      if (ok) {
        const autoRes = saveAutoSavedSession({
          ...entry.settings,
          savedAt: new Date().toISOString(),
        });
        if (autoRes.ok && autoRes.data) {
          setLastAutoSavedAt(autoRes.data);
        }
        setSavedDrawerOpen(false);
      } else {
        setSavedStatusErr(`Could not simulate saved build "${entry.name}".`);
      }
    },
    [applyPersistedSettings]
  );

  const handleDeleteSavedBuild = useCallback((id: string) => {
    const res = deleteSavedBuild(id);
    if (!res.ok || !res.data) {
      setSavedStatusErr(res.error || "Failed to delete build");
      return;
    }
    setSavedBuilds(res.data);
    setActiveSavedBuildId((prev) => (prev === id ? null : prev));
    setSavedStatusErr(null);
    setSavedStatusMsg("Deleted saved build");
  }, []);

  const handleExportSettingsJson = useCallback((name: string) => {
    const snapshot = persistedSnapshotRef.current;
    if (!snapshot) return;
    const jsonText = serializeSettingsFile(name, snapshot);
    const blob = new Blob([jsonText], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const slug =
      name
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "_")
        .replace(/^_|_$/g, "") || "printsim_settings";
    a.href = url;
    a.download = `${slug}_settings.json`;
    a.click();
    URL.revokeObjectURL(url);
    setSavedStatusErr(null);
    setSavedStatusMsg(`Exported "${slug}_settings.json"`);
  }, []);

  const handleImportSettingsFile = useCallback(
    async (file: File) => {
      setSavedStatusMsg(null);
      setSavedStatusErr(null);
      try {
        const text = await file.text();
        const ext = file.name.split(".").pop()?.toLowerCase() || "";
        if (ext === "yaml" || ext === "yml") {
          setSelectedPreset("");
          setActiveSavedBuildId(null);
          clearSpecHashIfPresent();
          const ok = await runSimulate({ yaml_text: text }, gcodeTextRef.current, undefined, {
            isBaselineReset: true,
            baselineName: file.name.replace(/\.(ya?ml)$/i, ""),
          });
          if (ok) {
            setSkippedUpgrades([]);
            setUpgradeTargets(createUpgradeTargets());
            setSavedDrawerOpen(false);
          } else {
            setSavedStatusErr(`Failed to parse or simulate YAML file "${file.name}".`);
          }
          return;
        }

        const parsed = parseSettingsFile(text);
        if (!parsed) {
          setSavedStatusErr(
            `Could not read "${file.name}". Expected a PrintSim .json settings file or .yaml printer spec.`
          );
          return;
        }
        const ok = await applyPersistedSettings(parsed.settings, {
          baselineName: parsed.name,
          activeBuildId: null,
          clearHash: true,
        });
        if (ok) {
          const autoRes = saveAutoSavedSession({
            ...parsed.settings,
            savedAt: new Date().toISOString(),
          });
          if (autoRes.ok && autoRes.data) {
            setLastAutoSavedAt(autoRes.data);
          }
          setSavedDrawerOpen(false);
        } else {
          setSavedStatusErr(`Imported file "${file.name}" failed simulation validation.`);
        }
      } catch (e) {
        setSavedStatusErr(e instanceof Error ? e.message : "Failed to import file");
      }
    },
    [applyPersistedSettings, clearSpecHashIfPresent, runSimulate]
  );

  const handleResetToStock = useCallback(async () => {
    clearAutoSavedSession();
    clearSpecHashIfPresent();
    setActiveSavedBuildId(null);
    setLastAutoSavedAt(null);
    setFilamentId("pla");
    filamentRef.current = "pla";
    setToolheadRelPos([0.5, 0.5, 0.5]);
    toolheadRelPosRef.current = [0.5, 0.5, 0.5];
    setPanelMeshN(3);
    panelMeshNRef.current = 3;
    setStockLengthMm(1000);
    stockLengthRef.current = 1000;
    setViewMode("assembly");
    viewModeRef.current = "assembly";
    setSelectedModeIdx(0);
    selectedModeIdxRef.current = 0;
    setModalScaleMode("impact");
    setShowBedWarp(false);
    setGcodeText("");
    gcodeTextRef.current = "";
    const defaultId =
      catalogRef.current?.presets.find((p) => p.id === "corexy_fixed_gantry_300")?.id ||
      catalogRef.current?.presets[0]?.id ||
      "corexy_fixed_gantry_300";
    await loadPreset(defaultId);
    setSavedDrawerOpen(false);
  }, [clearSpecHashIfPresent, loadPreset]);

  const runSimulateRef = useRef(runSimulate);
  runSimulateRef.current = runSimulate;

  // Re-sync when the viewport draws something different, so the backend's scene check stays current
  const [sceneRev, setSceneRev] = useState(0);
  useEffect(() => subscribeSceneState(() => setSceneRev((r) => r + 1)), []);

  // Live Studio Session Bridge: debounced state sync -> POST /api/studio/state
  // Active in local `printsim serve` sessions and whenever GitHub Pages is connected to a local server.
  useEffect(() => {
    if (IS_STATIC_PAGES && pagesEngineStatus.mode !== "local") return;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      if (cancelled) return;
      const payload: StudioStatePayload = {
        client_id: clientIdRef.current,
        active_preset_id: selectedPreset || null,
        view_mode: viewMode,
        selected_mode_idx: selectedModeIdx,
        fea_load_case: feaLoadCase,
        fea_scale: feaScale,
        sensitivity_lens: sensitivityLens,
        modal_color_mode: modalColorMode,
        toolhead_rel_pos: toolheadRelPos,
        filament_id: filamentId,
        inspected_part_id: inspectedPartId,
        spec,
        scene_state: getSceneState(),
      };
      setStudioSyncStatus((prev) => (prev === "offline" ? prev : "syncing"));
      fetch("/api/studio/state", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
        .then((res) => {
          if (!cancelled) {
            setStudioSyncStatus(res.ok ? "connected" : "offline");
          }
        })
        .catch(() => {
          if (!cancelled) {
            setStudioSyncStatus("offline");
          }
        });
    }, 200);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    selectedPreset,
    viewMode,
    selectedModeIdx,
    feaLoadCase,
    feaScale,
    sensitivityLens,
    modalColorMode,
    toolheadRelPos,
    filamentId,
    inspectedPartId,
    spec,
    sceneRev,
    pagesEngineStatus.mode,
  ]);

  // Live Studio Session Bridge: visibility-aware poll GET /api/studio/commands every 2000ms
  useEffect(() => {
    if (IS_STATIC_PAGES && pagesEngineStatus.mode !== "local") return;
    let active = true;
    let inFlight = false;
    let pollTimerId: number | null = null;
    const POLL_INTERVAL_MS = 2000;

    const clearPollTimer = () => {
      if (pollTimerId !== null) {
        window.clearTimeout(pollTimerId);
        pollTimerId = null;
      }
    };

    const scheduleNextPoll = () => {
      clearPollTimer();
      if (!active || document.hidden) return;
      pollTimerId = window.setTimeout(() => {
        pollTimerId = null;
        void pollCommands();
      }, POLL_INTERVAL_MS);
    };

    const handleStudioCommand = async (cmd: StudioCommand, hasMoreAfter: boolean) => {
      const clientId = clientIdRef.current;
      if (cmd.type === "update_state") {
        if (cmd.view_mode != null) {
          setViewMode(cmd.view_mode);
          viewModeRef.current = cmd.view_mode;
        }
        if (cmd.selected_mode_idx != null && Number.isFinite(cmd.selected_mode_idx)) {
          const idx = Math.max(0, Math.round(cmd.selected_mode_idx));
          setSelectedModeIdx(idx);
          selectedModeIdxRef.current = idx;
        }
        if (cmd.fea_load_case != null) {
          setFeaLoadCase(cmd.fea_load_case);
        }
        if (cmd.fea_scale != null && Number.isFinite(cmd.fea_scale)) {
          setFeaScale(cmd.fea_scale);
        }
        if (cmd.sensitivity_lens != null) {
          setSensitivityLens(cmd.sensitivity_lens);
        }
        if (cmd.modal_color_mode != null) {
          setModalColorMode(cmd.modal_color_mode);
        }

        let needsSim = false;
        let nextSpec = specRef.current;
        let nextFil = filamentRef.current;
        let nextPos = toolheadRelPosRef.current;

        if (cmd.filament_id != null) {
          setFilamentId(cmd.filament_id);
          filamentRef.current = cmd.filament_id;
          nextFil = cmd.filament_id;
          needsSim = true;
        }
        if (Array.isArray(cmd.toolhead_rel_pos) && cmd.toolhead_rel_pos.length === 3) {
          const clamped: [number, number, number] = [
            Math.max(0, Math.min(1, Number(cmd.toolhead_rel_pos[0].toFixed(3)))),
            Math.max(0, Math.min(1, Number(cmd.toolhead_rel_pos[1].toFixed(3)))),
            Math.max(0, Math.min(1, Number(cmd.toolhead_rel_pos[2].toFixed(3)))),
          ];
          setToolheadRelPos(clamped);
          toolheadRelPosRef.current = clamped;
          nextPos = clamped;
          needsSim = true;
        }
        if (cmd.spec != null) {
          setSpec(cmd.spec);
          specRef.current = cmd.spec;
          setOptMessage(null);
          nextSpec = cmd.spec;
          needsSim = true;
        }

        if (needsSim && nextSpec) {
          const changeLabel =
            cmd.spec != null
              ? `AI Agent: ${describeSpecDiff(simRef.current?.spec ?? null, cmd.spec, catalogRef.current)}`
              : "AI Agent State Sync";
          await runSimulateRef.current({ spec: nextSpec }, gcodeTextRef.current, nextFil, {
            changeLabel,
            toolheadRelPosOverride: nextPos,
          });
        }

        if (active && hasMoreAfter) {
          // Give React + Three.js a brief tick to commit scene changes before any follow-up capture
          await new Promise<void>((resolve) => window.setTimeout(resolve, 90));
        }
        return;
      }

      if (cmd.type === "capture_snapshot") {
        const frames = cmd.frames ?? 2;
        const delayMs = cmd.delay_ms ?? 420;
        let dataUrls: string[] = [];
        try {
          if (viewportCaptureRef.current) {
            dataUrls = await viewportCaptureRef.current(frames, delayMs);
          }
        } catch {
          dataUrls = [];
        }
        if (!active) return;
        const snapshotPayload: StudioSnapshotPayload = {
          command_id: cmd.id,
          client_id: clientId,
          view_mode: viewModeRef.current,
          selected_mode_idx: selectedModeIdxRef.current,
          frames_base64: dataUrls,
        };
        try {
          await fetch("/api/studio/snapshot", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(snapshotPayload),
          });
        } catch {
          // Fail silently on transient network interruption
        }
      }
    };

    const pollCommands = async () => {
      if (!active || inFlight || document.hidden) return;
      clearPollTimer();
      inFlight = true;
      try {
        const clientId = encodeURIComponent(clientIdRef.current);
        const res = await fetch(`/api/studio/commands?client_id=${clientId}`);
        if (!active) return;
        if (!res.ok) {
          setStudioSyncStatus("offline");
          return;
        }
        const data: StudioCommandsResponse = await res.json();
        if (!active) return;
        const commands = Array.isArray(data?.commands) ? data.commands : [];
        if (commands.length > 0) {
          setStudioSyncStatus("syncing");
          for (let i = 0; i < commands.length; i++) {
            if (!active) break;
            await handleStudioCommand(commands[i], i < commands.length - 1);
          }
        }
        if (active) {
          setStudioSyncStatus("connected");
        }
      } catch {
        if (active) {
          setStudioSyncStatus("offline");
        }
      } finally {
        inFlight = false;
        scheduleNextPoll();
      }
    };

    const onVisibilityChange = () => {
      if (!active) return;
      if (document.hidden) {
        clearPollTimer();
      } else {
        clearPollTimer();
        void pollCommands();
      }
    };

    document.addEventListener("visibilitychange", onVisibilityChange);
    if (!document.hidden) {
      void pollCommands();
    }

    return () => {
      active = false;
      clearPollTimer();
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [pagesEngineStatus.mode]);

  const handleSpecChange = useCallback(
    (next: PrinterSpecData, changeLabel?: string, printPayoff?: PrintUpgradePayoff) => {
      const label = changeLabel || describeSpecDiff(spec, next, catalog);
      const currentSim = simRef.current;
      clearDeepVerify();
      setOptMessage(null);
      if (printPayoff) {
        // Install the reviewed build and record its payoff together after the solve succeeds.
        void runSimulate({ spec: next }, gcodeText, undefined, { changeLabel: label, printPayoff });
        return;
      }
      setSpec(next);

      // Classify whether this edit only touches umbilical/CPAP conduit parameters:
      // - "conduit_only": pure routing/geometry fields (slack, entry wall/offset, suspension offset,
      //   CPAP support) that never change global FEA, modal, thermal, or BOM -> ~7 ms fast path.
      // - "conduit_with_physics": umbilical_support / type / mass / rubbing -> instant ~7 ms 3D
      //   conduit preview while full /api/simulate computes updated modal/shaper KPIs in parallel.
      const classifyConduitDiff = (
        prev: PrinterSpecData | null,
        candidate: PrinterSpecData
      ): "conduit_only" | "conduit_with_physics" | "full" => {
        if (!prev) return "full";
        const allTopKeys = new Set([...Object.keys(prev), ...Object.keys(candidate)]);
        for (const k of allTopKeys) {
          if (k === "toolhead") continue;
          if (
            JSON.stringify((prev as unknown as Record<string, unknown>)[k]) !==
            JSON.stringify((candidate as unknown as Record<string, unknown>)[k])
          ) {
            return "full";
          }
        }
        const pureFields = new Set([
          "umbilical_slack_mm",
          "umbilical_entry_wall",
          "umbilical_entry_offset_mm",
          "umbilical_suspension_offset_mm",
          "cpap_slack_mm",
          "cpap_entry_wall",
          "cpap_entry_offset_mm",
          "cpap_suspension_offset_mm",
          "cpap_support",
        ]);
        const physicsConduitFields = new Set([
          "umbilical_support",
          "umbilical_type",
          "umbilical_rubbing",
          "umbilical_mass_g",
        ]);
        const prevTh = prev.toolhead as unknown as Record<string, unknown>;
        const nextTh = candidate.toolhead as unknown as Record<string, unknown>;
        const thKeys = new Set([...Object.keys(prevTh), ...Object.keys(nextTh)]);
        let hasPhysicsConduitChange = false;
        let hasPureConduitChange = false;
        for (const k of thKeys) {
          if (JSON.stringify(prevTh[k]) === JSON.stringify(nextTh[k])) continue;
          if (k === "conduit_sim_mode") {
            const hasSupportOrRub =
              (prev.toolhead.umbilical_support ?? "none") !== "none" ||
              (candidate.toolhead.umbilical_support ?? "none") !== "none" ||
              (prev.toolhead.umbilical_rubbing ?? "none") !== "none" ||
              (candidate.toolhead.umbilical_rubbing ?? "none") !== "none";
            if (hasSupportOrRub) {
              hasPhysicsConduitChange = true;
            } else {
              hasPureConduitChange = true;
            }
          } else if (pureFields.has(k)) {
            hasPureConduitChange = true;
          } else if (physicsConduitFields.has(k)) {
            hasPhysicsConduitChange = true;
          } else {
            return "full";
          }
        }
        if (hasPhysicsConduitChange) return "conduit_with_physics";
        if (hasPureConduitChange) return "conduit_only";
        return "conduit_only";
      };

      const diffKind = currentSim ? classifyConduitDiff(currentSim.spec, next) : "full";
      if (diffKind === "conduit_only" && currentSim && !simInFlightRef.current) {
        const pending = runConduitsFast(next, currentSim, { changeLabel: label, mode: "commit" });
        const requestId = simReqIdRef.current;
        void pending.then((ok) => {
          if (!ok && requestId === simReqIdRef.current && !conduitAbortRef.current?.signal.aborted) {
            void runSimulate({ spec: next }, gcodeText, undefined, { changeLabel: label });
          }
        });
        return;
      }

      if (diffKind === "conduit_with_physics" && currentSim) {
        void runSimulate({ spec: next }, gcodeText, undefined, {
          changeLabel: label,
          historyBaseSim: currentSim,
          keepConduitPreview: true,
        });
        const pairedSimReqId = simReqIdRef.current;
        void runConduitsFast(next, currentSim, {
          changeLabel: label,
          mode: "preview",
          pairedSimReqId,
        });
        return;
      }

      void runSimulate({ spec: next }, gcodeText, undefined, { changeLabel: label });
    },
    [catalog, clearDeepVerify, gcodeText, runConduitsFast, runSimulate, spec]
  );

  const handleInspectBedWarp = useCallback(() => {
    setNarrowPane("view");
    setShowBedWarp(true);
    setViewMode("assembly");
  }, []);

  const handleFilamentChange = (nextFil: string) => {
    if (nextFil === filamentId) return;
    const prevName =
      catalog?.filaments.find((f) => f.id === filamentId)?.name || filamentId.toUpperCase();
    const nextName =
      catalog?.filaments.find((f) => f.id === nextFil)?.name || nextFil.toUpperCase();
    const label = `Filament: ${prevName} → ${nextName}`;
    setFilamentId(nextFil);
    if (spec) {
      void runSimulate({ spec }, gcodeText, nextFil, { changeLabel: label });
    }
  };

  const handleToolheadRelPosChange = (nextPos: [number, number, number], changeLabel?: string) => {
    const clamped: [number, number, number] = [
      Math.max(0, Math.min(1, Number(nextPos[0].toFixed(3)))),
      Math.max(0, Math.min(1, Number(nextPos[1].toFixed(3)))),
      Math.max(0, Math.min(1, Number(nextPos[2].toFixed(3)))),
    ];
    setToolheadRelPos(clamped);
    toolheadRelPosRef.current = clamped;
    if (spec) {
      const [bx, by, bz] = spec.kinematics.build_volume_mm;
      const mmLabel = `Nozzle: (${Math.round(clamped[0] * bx)}, ${Math.round(
        clamped[1] * by
      )}, ${Math.round(clamped[2] * bz)} mm)`;
      void runSimulate({ spec }, gcodeText, undefined, {
        changeLabel: changeLabel || mmLabel,
        toolheadRelPosOverride: clamped,
      });
    }
  };

  const handlePanelMeshNChange = (nextN: number) => {
    const clamped = Math.max(2, Math.min(8, Math.round(nextN)));
    if (clamped === panelMeshN) return;
    const prevN = panelMeshN;
    setPanelMeshN(clamped);
    panelMeshNRef.current = clamped;
    if (spec) {
      void runSimulate({ spec }, gcodeText, undefined, {
        changeLabel: `Panel Shell Mesh: ${prevN}×${prevN} → ${clamped}×${clamped}`,
        panelMeshNOverride: clamped,
      });
    }
  };

  const restoreInputs = useCallback((inputs: SimulationInputs) => {
    const { filamentId, toolheadRelPos, panelMeshN, gcodeText } = inputs;
    committedInputs.current = { filamentId, toolheadRelPos, panelMeshN, gcodeText };
    filamentRef.current = filamentId;
    toolheadRelPosRef.current = toolheadRelPos;
    panelMeshNRef.current = panelMeshN;
    gcodeTextRef.current = gcodeText;
    setFilamentId(filamentId);
    setToolheadRelPos(toolheadRelPos);
    setPanelMeshN(panelMeshN);
    setGcodeText(gcodeText);
  }, []);

  const handleUndo = useCallback((expected?: HistorySnapshot) => {
    if (history.length === 0) return;
    const last = history[history.length - 1];
    if (expected && (last !== expected || simInFlightRef.current || specRef.current !== simRef.current?.spec)) return;
    simReqIdRef.current += 1; // cancel any in-flight request
    simAbortRef.current?.abort();
    conduitAbortRef.current?.abort();
    simInFlightRef.current = false;
    clearDeepVerify();
    const nextHistory = history.slice(0, -1);
    setHistory(nextHistory);
    setSim(last.sim);
    setBom(last.bom);
    setSpec(last.spec);
    setYamlText(last.sim.yaml_text);
    restoreInputs(last);
    setLastChangeSummary(last.label);
    setLayerLimit(Math.max(0, last.sim.virtual_print.layer_count - 1));
    setOptMessage(null);
    setError(null);
    setLoading(false);
    setBomLoading(false);
  }, [clearDeepVerify, history, restoreInputs]);

  handleUndoRef.current = handleUndo;
  canUndoRef.current = history.length > 0;

  const handleResetToBaseline = useCallback(() => {
    if (!baselineSim || !baselineSpec) return;
    simReqIdRef.current += 1;
    simAbortRef.current?.abort();
    conduitAbortRef.current?.abort();
    simInFlightRef.current = false;
    clearDeepVerify();
    setHistory([]);
    setSim(baselineSim);
    setBom(baselineBom);
    setSpec(baselineSpec);
    setYamlText(baselineSim.yaml_text);
    restoreInputs(baselineInputs);
    setLastChangeSummary(null);
    setCompareMode("last");
    setLayerLimit(Math.max(0, baselineSim.virtual_print.layer_count - 1));
    setOptMessage(null);
    setError(null);
    setLoading(false);
    setBomLoading(false);
  }, [baselineBom, baselineInputs, baselineSim, baselineSpec, clearDeepVerify, restoreInputs]);

  const upgradeInputsCurrent = !loading && !viewingDeepSim && Boolean(
    sim && spec === sim.spec && sim.thermal.filament_id === filamentId
  );
  // All baseline buttons capture the same solved inputs and preserve Undo.
  // Changing the comparison reference is not an edit to the printer.
  const handleSetBaseline = useCallback((customLabel?: string) => {
    if (!sim || !spec || !upgradeInputsCurrent) return;
    const label =
      typeof customLabel === "string" && customLabel.trim()
        ? customLabel
        : `Pinned: ${spec.name}`;
    setBaselineSim(sim);
    setBaselineBom(bom);
    setBaselineSpec(spec);
    setBaselineInputs(committedInputs.current);
    setBaselineLabel(label);
    setBaselinePinned(true);
    if (pinTimerRef.current !== null) {
      window.clearTimeout(pinTimerRef.current);
    }
    pinTimerRef.current = window.setTimeout(() => {
      setBaselinePinned(false);
      pinTimerRef.current = null;
    }, 2000);
  }, [bom, sim, spec, upgradeInputsCurrent]);

  const handleInjectCustomBracket = useCallback(
    (override: CustomBracketOverrideData) => {
      if (!spec) return;
      const clone: PrinterSpecData = JSON.parse(JSON.stringify(spec));
      clone.gantry.custom_bracket_override = override;
      handleSpecChange(
        clone,
        `Custom CAD Bracket: ${override.label} (${Math.round(override.stiffness_n_per_mm)} N/mm)`
      );
    },
    [handleSpecChange, spec]
  );

  const handleOptimize = async () => {
    if (!spec) return;
    setOptimizing(true);
    setOptMessage(null);
    setError(null);
    try {
      const res = await fetch("/api/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ spec, iterations: 24, objective: optObjective }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(errBody.detail || "Optimization failed");
      }
      const data = await res.json();
      if (data.status === "unpriced" || data.best_spec == null) {
        setOptMessage(data.reason || "No ranked build is available.");
        return;
      }
      setOptMessage(
        `AI Search (${optObjective}): ${data.baseline_objective} → ${data.best_objective} (+${data.improvement_delta})`
      );
      await runSimulate({ spec: data.best_spec }, gcodeText, undefined, {
        changeLabel: `AI Optimize (${optObjective})`,
      });
    } catch (e) {
      if (!isAbortLikeError(e)) {
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      setOptimizing(false);
    }
  };

  const runParetoFrontier = useCallback(async () => {
    if (!spec) return;
    const reqId = ++paretoReqIdRef.current;
    setParetoOpen(true);
    setParetoLoading(true);
    setParetoError(null);
    try {
      const res = await fetch("/api/optimize/pareto", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          spec,
          population_size: 16,
          generations: 6,
          filament_id: filamentId,
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(errBody.detail || "Pareto frontier optimization failed");
      }
      const data: ParetoOptResponse = await res.json();
      if (reqId !== paretoReqIdRef.current) return;
      setParetoData(data);
    } catch (e) {
      if (reqId === paretoReqIdRef.current && !isAbortLikeError(e)) {
        setParetoError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      if (reqId === paretoReqIdRef.current) {
        setParetoLoading(false);
      }
    }
  }, [spec, filamentId]);

  const handleApplyParetoBuild = (point: ParetoPointData) => {
    if (!point.spec) return;
    setParetoOpen(false);
    handleSpecChange(point.spec, `Applied Pareto Build: ${point.label}`);
  };

  const runDeepVerify = useCallback(async (options?: { includePceSensitivity?: boolean; pceSamples?: number }) => {
    if (!spec) return;
    const reqId = ++deepVerifyReqIdRef.current;
    setDeepVerifyLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/verify/signoff", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          spec,
          filament_id: filamentRef.current,
          include_pce_sensitivity: Boolean(options?.includePceSensitivity),
          ...(options?.pceSamples ? { pce_samples: options.pceSamples } : {}),
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(errBody.detail || "Sign-Off Verification failed");
      }
      const data: DeepVerifyResponse = await res.json();
      if (reqId !== deepVerifyReqIdRef.current) return;
      setDeepVerifyResult(data);
      setViewingDeepSim(true);
    } catch (e) {
      if (reqId === deepVerifyReqIdRef.current && !isAbortLikeError(e)) {
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      if (reqId === deepVerifyReqIdRef.current) {
        setDeepVerifyLoading(false);
      }
    }
  }, [spec]);

  const handleInspectDeepFea = useCallback(() => {
    if (!deepVerifyResult) return;
    setViewingDeepSim(true);
    setViewMode("fea_stress");
  }, [deepVerifyResult]);

  const handleOpenToolheadPunchIn = useCallback(() => {
    setNarrowPane("view");
    setViewMode((prev) =>
      prev === "solid_part" || prev === "topology" || prev === "toolpath" ? "modal" : prev
    );
    setToolheadPunchIn((prev) => !prev);
  }, []);

  const displaySim: SimulationResponse | null =
    viewingDeepSim && deepVerifyResult
      ? {
          ...deepVerifyResult.deep_simulation,
          spec: deepVerifyResult.deep_simulation.spec ?? sim?.spec ?? (spec as PrinterSpecData),
          yaml_text: deepVerifyResult.deep_simulation.yaml_text ?? sim?.yaml_text ?? yamlText,
        }
      : sim;

  const printInputs = committedInputs.current;
  const printDisabled = !upgradeInputsCurrent
    ? "Run the current build in standard simulation view to preview print settings."
    : gcodeText !== printInputs.gcodeText
      ? "Run Print Sim to use the edited G-code."
      : null;
  const printPreview = usePrintPreview(viewMode === "toolpath" ? displaySim : null, printInputs, printDisabled);
  const appliedPrintNotice = upgradeInputsCurrent && prevSnapshot?.printPayoff
    ? <PrintUpgradePayoffCard payoff={prevSnapshot.printPayoff} onUndo={() => handleUndoRef.current(prevSnapshot)} />
    : null;

  // A belt run belongs to the spec it was run on; once the design changes it is kept for
  // reading but no longer drawn in 3D (its belt layout may not match the new geometry).
  const displaySpec = displaySim?.spec;
  const displaySpecKey = useMemo(() => (displaySpec ? JSON.stringify(displaySpec) : ""), [displaySpec]);
  const beltSimIsCurrent = Boolean(beltSimRun && beltSimRun.specKey === displaySpecKey);
  useEffect(() => {
    if (!beltSimIsCurrent) beltPlayback.pause();
  }, [beltSimIsCurrent, beltPlayback]);

  const handleExportDxf = async () => {
    if (!spec) return;
    setExportingDxf(true);
    setError(null);
    try {
      const res = await fetch("/api/export/dxf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ spec, part: "all_plates" }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(errBody.detail || "DXF plates export failed");
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      const slug =
        spec.name
          .toLowerCase()
          .replace(/[^a-z0-9]+/g, "_")
          .replace(/^_|_$/g, "") || "printer";
      a.href = url;
      a.download = `${slug}_plates.dxf`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setExportingDxf(false);
    }
  };

  const handleExportBomCsv = async () => {
    if (!spec) return;
    setError(null);
    try {
      const res = await fetch("/api/bom/csv", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ spec, stock_length_mm: stockLengthMm }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(errBody.detail || "BOM CSV export failed");
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${spec.name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}_bom.csv`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    return () => {
      if (shareTimerRef.current !== null) {
        window.clearTimeout(shareTimerRef.current);
      }
      if (pinTimerRef.current !== null) {
        window.clearTimeout(pinTimerRef.current);
      }
    };
  }, []);

  const handleShareLink = useCallback(async () => {
    if (!spec) return;
    const hash = encodeSpecToHash(spec);
    const url = buildShareUrl(spec);
    try {
      window.history.replaceState(null, "", hash);
    } catch {
      // Ignore history API errors in restricted contexts
    }

    let copied = false;
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(url);
        copied = true;
      }
    } catch {
      copied = false;
    }

    if (!copied) {
      try {
        const ta = document.createElement("textarea");
        ta.value = url;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.focus();
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        copied = true;
      } catch {
        copied = false;
      }
    }

    if (copied) {
      setShareCopied(true);
      if (shareTimerRef.current !== null) {
        window.clearTimeout(shareTimerRef.current);
      }
      shareTimerRef.current = window.setTimeout(() => {
        setShareCopied(false);
        shareTimerRef.current = null;
      }, 2200);
    }
  }, [spec]);

  const handleInspectModalMode = useCallback((modeIndex: number) => {
    setNarrowPane("view");
    setSelectedModeIdx(modeIndex);
    setViewMode("modal");
  }, []);

  useEffect(() => {
    if (!openMenu) return;
    const handleMouseDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (openMenu === "optimize" && optimizeMenuRef.current?.contains(target)) return;
      if (openMenu === "export" && exportMenuRef.current?.contains(target)) return;
      if (openMenu === "engine" && engineMenuRef.current?.contains(target)) return;
      setOpenMenu(null);
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpenMenu(null);
      }
    };
    document.addEventListener("mousedown", handleMouseDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handleMouseDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [openMenu]);

  const isOptimizeBusy = optimizing || paretoLoading || deepVerifyLoading;
  const optimizeTriggerLabel = optimizing
    ? "Optimizing…"
    : paretoLoading
      ? "Searching…"
      : deepVerifyLoading
        ? "Verifying…"
        : "Optimize ▾";
  const exportTriggerLabel = shareCopied
    ? "Copied Link ✓"
    : exportingStep
      ? "Exporting STEP…" // per-part bracket STEP download (Part FEA)
      : exportingDxf
        ? "Exporting DXF…"
        : "Export ▾";

  const handleToggleLeftSidebar = useCallback(() => {
    setLeftSidebarCollapsed((v) => !v);
  }, []);
  const handleToggleRightSidebar = useCallback(() => {
    setRightSidebarCollapsed((v) => !v);
  }, []);
  const handleJumpToGuidedStep = useCallback((stepIdx: number, target: "step" | "budget" | "parts" = "step") => {
    setGuidedStep(stepIdx);
    setLeftSidebarCollapsed(false);
    setNarrowPane("design");
    setGuidedFocus({ target });
  }, []);
  const handleShowLimits = useCallback(() => openResults("overview"), [openResults]);
  const handleOpenBeltSimTab = useCallback(() => {
    if (studioMode !== "engineer") handleStudioModeChange("engineer");
    openResults("belts");
  }, [studioMode, handleStudioModeChange, openResults]);
  const handleOpenShaperTab = useCallback(() => {
    if (studioMode === "guided") handleStudioModeChange("standard");
    openResults("shaper");
  }, [studioMode, handleStudioModeChange, openResults]);
  const handleShowMachine = useCallback(() => {
    setViewMode("assembly");
    setNarrowPane("view");
  }, []);
  const handleOpenRunLocal = useCallback(() => {
    setRunLocalModalOpen(true);
  }, []);
  const handleOpenCompareDrawer = useCallback(() => {
    setCompareDrawerOpen(true);
  }, []);
  const handleOpenSettingsSearch = useCallback(() => {
    setSettingsSearchOpen(true);
  }, []);
  const handleOpenBaseMachineChooser = useCallback(() => {
    setSetupDialog("printer");
  }, []);
  const closeSetupDialog = useCallback(() => {
    saveBaseMachineChosenPreference(true);
    setSetupDialog(null);
  }, []);
  const openKlipperImport = useCallback(() => setSetupDialog("import"), []);
  function openGcodeEditor(line?: number) {
    if (studioMode !== "engineer") handleStudioModeChange("engineer");
    setNarrowPane("design");
    setLeftSidebarCollapsed(false);
    setDesignTab("gcode");
    requestAnimationFrame(() => {
      const input = document.querySelector<HTMLTextAreaElement>("#dp-gcode");
      if (!input) return;
      input.focus();
      if (line == null) return;
      const range = sourceLineRange(input.value, line);
      if (!range) return;
      input.setSelectionRange(...range);
      const height = parseFloat(getComputedStyle(input).lineHeight);
      input.scrollTop = (line - 1) * height - input.clientHeight / 2;
      input.scrollLeft = 0;
    });
  }

  function followGuide(link: GuideLink, nextMode: StudioMode) {
    setGuideOpen(false);
    if (link === "gcode") return openGcodeEditor();
    if (nextMode !== studioMode) handleStudioModeChange(nextMode);
    switch (link) {
      case "printer": return handleOpenBaseMachineChooser();
      case "find": return handleOpenSettingsSearch();
      case "position": return handleMoveHead();
      case "compare": return handleOpenCompareDrawer();
      case "save": return handleOpenSavedBuilds();
      case "setup": return handleJumpToGuidedStep(0);
      case "frame": return handleJumpToGuidedStep(1);
      case "motion": return handleJumpToGuidedStep(2);
      case "toolhead": return handleJumpToGuidedStep(3);
      case "bedSetup": return handleJumpToGuidedStep(4);
      case "parts":
      case "budget": return handleJumpToGuidedStep(5, link);
      case "limits": return handleShowLimits();
      case "shaper":
      case "isolation":
      case "measured":
      case "belts":
      case "bed":
      case "bom": return openResults(link);
      case "vibration":
      case "flex":
      case "print":
        setNarrowPane("view");
        setShowBedWarp(false);
        if (link === "vibration") {
          const index = limitingModeIndex(sim);
          if (index >= 0) setSelectedModeIdx(index);
        }
        setViewMode(link === "vibration" ? "modal" : link === "flex" ? "fea_stress" : "toolpath");
        requestAnimationFrame(() => document.querySelector<HTMLButtonElement>(
          '.hud-view-modes [aria-pressed="true"]'
        )?.focus());
        return;
      default: {
        const unhandled: never = link;
        return unhandled;
      }
    }
  }
  const handleRevertSpecField = useCallback(
    (path: string, label: string) => {
      if (!spec || !baselineSpec) return;
      handleSpecChange(revertSpecField(spec, baselineSpec, path), `Reverted ${label}`);
    },
    [spec, baselineSpec, handleSpecChange]
  );

  return (
    <UpgradePrintSourceProvider gcodeText={gcodeText}>
    <UpgradePreferencesContext.Provider value={upgradePreferences}>
    <div className="app-shell">
      <TooltipLayer />
      <header className="topbar">
        <div className="brand">
          <span className="brand-badge">PrintSim v{__APP_VERSION__}</span>
          <span className="brand-subtitle">Multiphysics 3D Printer Studio</span>
          {IS_STATIC_PAGES ? (
            <div className="wasm-engine-menu-wrap" ref={engineMenuRef}>
              <button
                type="button"
                className={`wasm-engine-pill ${
                  pagesProgress
                    ? "booting"
                    : pagesEngineStatus.mode === "local"
                      ? "ready"
                      : pagesEngineStatus.state
                }`}
                aria-expanded={openMenu === "engine"}
                aria-haspopup="dialog"
                onClick={() => {
                  setEnginePopoverMsg(null);
                  setOpenMenu((prev) => (prev === "engine" ? null : "engine"));
                }}
                title={
                  pagesProgress
                    ? `${pagesProgress.label} (${Math.round((pagesProgress.step / Math.max(pagesProgress.total, 1)) * 100)}%) — click to manage or cancel`
                    : pagesEngineStatus.detail ||
                      "In-browser Python WebAssembly (Pyodide) multiphysics engine — click to configure or connect to a local server"
                }
              >
                <span className="wasm-engine-dot" aria-hidden="true" />
                <span>
                  {pagesProgress
                    ? `${Math.round((pagesProgress.step / Math.max(pagesProgress.total, 1)) * 100)}% · Working…`
                    : pagesEngineStatus.mode === "local"
                      ? "Local Engine ▾"
                      : pagesEngineStatus.state === "ready"
                        ? "Browser WASM ▾"
                        : pagesEngineStatus.state === "error"
                          ? "WASM Error ▾"
                          : "WASM Loading…"}
                </span>
              </button>
              {openMenu === "engine" && (
                <div
                  className="wasm-engine-popover"
                  role="dialog"
                  aria-label="Compute Engine Settings"
                >
                  <div className="wasm-engine-popover-header">
                    <span className="wasm-engine-popover-title">Compute Engine</span>
                    <span className="badge-pill">
                      {pagesEngineStatus.mode === "local" ? "Local Server" : "Browser WASM"}
                    </span>
                  </div>
                  <div className="wasm-engine-popover-detail">
                    {pagesEngineStatus.detail || "In-browser Pyodide 2-worker engine"}
                  </div>

                  {pagesProgress && (
                    <div className="wasm-engine-section">
                      <div className="wasm-engine-progress-head">
                        <span>{pagesProgress.label}</span>
                        <span className="wasm-engine-pct">
                          {Math.round(
                            (pagesProgress.step / Math.max(pagesProgress.total, 1)) * 100
                          )}
                          %
                        </span>
                      </div>
                      <progress
                        className="wasm-engine-progress"
                        value={pagesProgress.step}
                        max={Math.max(pagesProgress.total, 1)}
                      />
                      <div className="wasm-engine-actions">
                        <button
                          type="button"
                          className="btn"
                          onClick={() => {
                            cancelActiveHeavyJob();
                            setEnginePopoverMsg({ kind: "info", text: "Active job cancelled." });
                          }}
                        >
                          Cancel Job
                        </button>
                      </div>
                    </div>
                  )}

                  <div className="wasm-engine-section">
                    <div className="field-row">
                      <label htmlFor="engine-local-url">Local Server URL</label>
                      <input
                        id="engine-local-url"
                        type="url"
                        value={localUrlInput}
                        disabled={localConnectBusy || pagesEngineStatus.mode === "local"}
                        placeholder="http://127.0.0.1:8000"
                        onChange={(e) => setLocalUrlInput(e.target.value)}
                      />
                    </div>
                    <div className="wasm-engine-actions">
                      {pagesEngineStatus.mode === "local" ? (
                        <button
                          type="button"
                          className="btn"
                          onClick={() => {
                            disconnectLocalEngine();
                            setEnginePopoverMsg({
                              kind: "info",
                              text: "Disconnected. Switched back to Browser WASM.",
                            });
                          }}
                        >
                          Disconnect (Use WASM)
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="btn primary"
                          disabled={localConnectBusy}
                          onClick={async () => {
                            setLocalConnectBusy(true);
                            setEnginePopoverMsg(null);
                            const res = await connectLocalEngine(localUrlInput);
                            setLocalConnectBusy(false);
                            if (res.ok) {
                              setEnginePopoverMsg({
                                kind: "info",
                                text: `Connected to PrintSim${res.version ? ` v${res.version}` : ""} at ${res.url}`,
                              });
                            } else {
                              setEnginePopoverMsg({
                                kind: "error",
                                text: res.error || "Could not reach local PrintSim server.",
                              });
                            }
                          }}
                        >
                          {localConnectBusy ? "Connecting…" : "Connect to Local Server"}
                        </button>
                      )}
                    </div>
                    <div className="hint-line">
                      Run <code>uv run printsim serve</code> locally for 3–5× native speed, Curved
                      Tet10 FEA, OpenCASCADE STEP export, CLI sweeps &amp; AI MCP tools.
                    </div>
                    <div className="wasm-engine-actions">
                      <button
                        type="button"
                        className="btn"
                        onClick={() => {
                          setOpenMenu(null);
                          setRunLocalModalOpen(true);
                        }}
                      >
                        How to Install &amp; Run Locally…
                      </button>
                    </div>
                  </div>

                  <div className="wasm-engine-section">
                    <div className="wasm-engine-actions">
                      <button
                        type="button"
                        className="btn"
                        onClick={async () => {
                          await clearPagesCache();
                          setEnginePopoverMsg({
                            kind: "info",
                            text: "Cleared cached simulations and WASM bundle.",
                          });
                        }}
                      >
                        Clear Cache
                      </button>
                    </div>
                  </div>

                  {enginePopoverMsg && (
                    <div
                      className={`hint-line ${enginePopoverMsg.kind === "error" ? "danger" : ""}`}
                      role="status"
                    >
                      {enginePopoverMsg.text}
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : (
            <span
              className="agent-sync-pill"
              title="Live Studio Bridge active — AI agents can inspect & sync this session via PrintSim MCP/API"
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 6,
                padding: "3px 8px",
                borderRadius: 999,
                fontSize: 11,
                fontWeight: 500,
                letterSpacing: "0.02em",
                background:
                  studioSyncStatus === "offline"
                    ? "rgba(100, 116, 139, 0.16)"
                    : studioSyncStatus === "syncing"
                    ? "rgba(56, 189, 248, 0.14)"
                    : "rgba(34, 197, 94, 0.12)",
                border:
                  studioSyncStatus === "offline"
                    ? "1px solid rgba(100, 116, 139, 0.35)"
                    : studioSyncStatus === "syncing"
                    ? "1px solid rgba(56, 189, 248, 0.42)"
                    : "1px solid rgba(34, 197, 94, 0.34)",
                color:
                  studioSyncStatus === "offline"
                    ? "var(--muted)"
                    : studioSyncStatus === "syncing"
                    ? "var(--accent)"
                    : "#86efac",
                userSelect: "none",
              }}
            >
              <span
                style={{
                  width: 6,
                  height: 6,
                  borderRadius: "50%",
                  background:
                    studioSyncStatus === "offline"
                      ? "#64748b"
                      : studioSyncStatus === "syncing"
                      ? "#38bdf8"
                      : "#22c55e",
                  boxShadow:
                    studioSyncStatus === "offline"
                      ? "none"
                      : studioSyncStatus === "syncing"
                      ? "0 0 8px rgba(56, 189, 248, 0.9)"
                      : "0 0 6px rgba(34, 197, 94, 0.75)",
                  animation:
                    studioSyncStatus === "syncing"
                      ? "studioSyncPulse 0.85s ease-in-out infinite"
                      : "none",
                }}
              />
              <span>Agent Sync</span>
            </span>
          )}
          {!IS_STATIC_PAGES && localJobProgress && (
            <span
              className="local-job-pill"
              role="status"
              title={`${localJobProgress.label} (${Math.round(
                (localJobProgress.step / Math.max(localJobProgress.total, 1)) * 100
              )}%)`}
            >
              <span className="wasm-engine-dot" aria-hidden="true" />
              <span className="local-job-pill-pct">
                {Math.round(
                  (localJobProgress.step / Math.max(localJobProgress.total, 1)) * 100
                )}
                %
              </span>
              <span className="local-job-pill-label">{localJobProgress.label}</span>
              <button
                type="button"
                className="local-job-pill-cancel"
                aria-label={`Cancel ${localJobProgress.label}`}
                onClick={cancelActiveLocalJob}
              >
                Cancel
              </button>
            </span>
          )}
          {optMessage && (
            <span className="topbar-opt-msg" title={optMessage}>
              ✓ {optMessage}
            </span>
          )}
        </div>

        <div className="topbar-actions">
          {/* 0. Unified Workspace Mode Switcher */}
          <div className="topbar-mode-switch" role="group" aria-label="Workspace mode">
            {(
              [
                ["guided", "Guided", "Start with a goal, check your limits and compare parts"],
                ["standard", "Standard", "Edit the main components and check vibration in Shaper"],
                ["engineer", "Engineer", "Inspect detailed results, simulate CoreXY belts or use YAML and G-code"],
              ] as const
            ).map(([modeId, label, tip]) => (
              <button
                key={modeId}
                type="button"
                className={`topbar-mode-btn${studioMode === modeId ? " active" : ""}`}
                aria-pressed={studioMode === modeId}
                title={tip}
                onClick={() => handleStudioModeChange(modeId)}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            className="btn topbar-search-btn"
            onClick={() => setSettingsSearchOpen(true)}
            title="Find any printer setting (⌘K / Ctrl+K)"
            aria-keyshortcuts="Meta+k Control+k"
          >
            <span>Find</span>
            <kbd aria-hidden="true" className="topbar-kbd">⌘K</kbd>
          </button>

          <button type="button" className="btn topbar-guide-btn" aria-haspopup="dialog"
            title="Open the Studio guide for step-by-step help (?)"
            aria-keyshortcuts="?" onClick={() => openGuide()}>
            Guide
          </button>

          {history.length > 0 && (
            <button
              type="button"
              className="btn topbar-undo-btn"
              onClick={() => handleUndo()}
              title="Undo last printer change (⌘Z / Ctrl+Z)"
              aria-label="Undo last printer change"
            >
              ↶<span> Undo</span>
            </button>
          )}

          {/* 1. Optimize Popover Menu (Standard & Engineer) */}
          {studioMode !== "guided" && (
          <div className="topbar-menu-wrap" ref={optimizeMenuRef}>
            <button
              type="button"
              className={`btn topbar-menu-trigger ${openMenu === "optimize" ? "open" : ""} ${
                isOptimizeBusy ? "ai" : deepVerifyResult ? "deep-verify verified" : ""
              }`}
              disabled={!spec}
              aria-expanded={openMenu === "optimize"}
              aria-haspopup="menu"
              onClick={() => setOpenMenu((m) => (m === "optimize" ? null : "optimize"))}
              title="AI Optimize Design, Trade-Off Pareto Frontier, and Fine-Mesh Deep Verify"
            >
              {!isOptimizeBusy && deepVerifyResult && (
                <span className="topbar-verified-dot" aria-hidden="true" />
              )}
              <span>{optimizeTriggerLabel}</span>
            </button>
            {openMenu === "optimize" && (
              <div className="topbar-menu-popover" role="menu">
                <div className="topbar-menu-section">
                  <label className="topbar-menu-label" htmlFor="topbar-opt-objective">
                    AI Objective
                  </label>
                  <select
                    id="topbar-opt-objective"
                    value={optObjective}
                    onChange={(e) => setOptObjective(e.target.value as typeof optObjective)}
                    title="AI Optimization Objective"
                  >
                    <option value="balanced">AI: Balanced</option>
                    <option value="speed">AI: Max Speed</option>
                    <option value="rigidity">AI: Max Rigidity</option>
                    <option value="budget">AI: Budget/Light</option>
                  </select>
                </div>
                <div className="topbar-menu-divider" />
                <button
                  type="button"
                  role="menuitem"
                  className="topbar-menu-item ai"
                  disabled={optimizing || !spec}
                  onClick={() => {
                    setOpenMenu(null);
                    void handleOptimize();
                  }}
                >
                  <span className="topbar-menu-item-title">
                    {optimizing ? "Optimizing..." : "AI Optimize Design"}
                  </span>
                  <span className="topbar-menu-item-sub">
                    Optimize frame, gantry &amp; toolhead for objective
                  </span>
                </button>
                {studioMode === "engineer" && (
                  <>
                    <button
                      type="button"
                      role="menuitem"
                      className="topbar-menu-item pareto"
                      disabled={paretoLoading || !spec}
                      onClick={() => {
                        setOpenMenu(null);
                        void runParetoFrontier();
                      }}
                      title="Explore pymoo NSGA-II multi-goal Pareto trade-off frontier (Cost vs. Safe Accel vs. Stiffness)"
                    >
                      <span className="topbar-menu-item-title">
                        {paretoLoading ? "Searching Frontier..." : "Trade-Off Frontier (Pareto)"}
                      </span>
                      <span className="topbar-menu-item-sub">
                        NSGA-II Cost vs. Safe Accel vs. Stiffness
                      </span>
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      className={`topbar-menu-item deep-verify ${deepVerifyResult ? "verified" : ""}`}
                      disabled={deepVerifyLoading || !spec}
                      onClick={() => {
                        setOpenMenu(null);
                        void runDeepVerify();
                      }}
                      title="Run full Sign-Off Verification: fine-mesh 8×8/16×16 convergence, true multi-position 3D FEA workspace sweep, and 90% parametric uncertainty bands"
                    >
                      <span className="topbar-menu-item-title">
                        {deepVerifyLoading ? "Running Sign-Off..." : "Sign-Off Verify (Full FEA)"}
                      </span>
                      <span className="topbar-menu-item-sub">
                        {deepVerifyResult
                          ? `Verified ✓ — ${deepVerifyResult.verdict ? deepVerifyResult.verdict.toUpperCase() : "Fine mesh"} (${deepVerifyResult.total_fea_solves ?? 2} FEA solves)`
                          : "Fine mesh + 3D workspace sweep + 90% bands"}
                      </span>
                    </button>
                  </>
                )}
              </div>
            )}
          </div>
          )}

          {/* 2. Export Popover Menu (Standard & Engineer) */}
          {studioMode !== "guided" && (
          <div className="topbar-menu-wrap" ref={exportMenuRef}>
            <button
              type="button"
              className={`btn topbar-menu-trigger ${openMenu === "export" ? "open" : ""} ${
                shareCopied ? "share-copied" : ""
              }`}
              disabled={!spec}
              aria-expanded={openMenu === "export"}
              aria-haspopup="menu"
              onClick={() => setOpenMenu((m) => (m === "export" ? null : "export"))}
              title="Export DXF Plates, BOM CSV, or copy a shareable link"
            >
              <span>{exportTriggerLabel}</span>
            </button>
            {openMenu === "export" && (
              <div className="topbar-menu-popover" role="menu">
                {studioMode === "engineer" && (
                  <button
                    type="button"
                    role="menuitem"
                    className="topbar-menu-item"
                    disabled={!spec || exportingDxf}
                    onClick={() => {
                      setOpenMenu(null);
                      void handleExportDxf();
                    }}
                    title="Download 2D CNC/laser-cut DXF flat plates for frame panels, gussets, deck plates, Top CNC Halo Ring, and Front Portal / Header+Skirt plates"
                  >
                    <span className="topbar-menu-item-title">
                      {exportingDxf ? "Exporting DXF..." : "Export DXF Plates (.dxf)"}
                    </span>
                    <span className="topbar-menu-item-sub">2D CNC / laser-cut flat plates</span>
                  </button>
                )}
                <button
                  type="button"
                  role="menuitem"
                  className="topbar-menu-item"
                  disabled={!spec}
                  onClick={() => {
                    setOpenMenu(null);
                    void handleExportBomCsv();
                  }}
                >
                  <span className="topbar-menu-item-title">Export BOM CSV (.csv)</span>
                  <span className="topbar-menu-item-sub">Bill of materials &amp; cut list</span>
                </button>
                <div className="topbar-menu-divider" />
                <button
                  type="button"
                  role="menuitem"
                  className={`topbar-menu-item ${shareCopied ? "share-copied" : ""}`}
                  disabled={!spec}
                  onClick={() => {
                    setOpenMenu(null);
                    void handleShareLink();
                  }}
                  title="Copy shareable URL with this printer build encoded in the link hash"
                >
                  <span className="topbar-menu-item-title">
                    {shareCopied ? "Copied Link ✓" : "Copy Share Link (#spec=)"}
                  </span>
                  <span className="topbar-menu-item-sub">Encode full build in shareable URL</span>
                </button>
              </div>
            )}
          </div>
          )}

          {/* 3. Compact Compare Control */}
          <div className="topbar-compare-group">
            <button
              type="button"
              className={`btn topbar-compare-pin ${baselinePinned ? "share-copied" : ""}`}
              disabled={!upgradeInputsCurrent}
              onClick={() => handleSetBaseline()}
              title="Keep this build as the reference for Compare. This replaces the previous baseline."
            >
              {baselinePinned ? "Baseline set ✓" : "Set baseline"}
            </button>
            {baselineSim && sim && (
              <button
                type="button"
                className="btn compare-btn topbar-compare-open"
                onClick={() => setCompareDrawerOpen(true)}
                title={`Compare your current build with ${baselineLabel}. Use Compare parts to preview alternatives.`}
              >
                Compare
              </button>
            )}
          </div>

          {/* 4. Save / Load */}
          <button
            type="button"
            className="btn saved-builds-btn"
            onClick={handleOpenSavedBuilds}
            title="Save or retrieve named printer settings (active session also auto-saves on refresh)"
          >
            {savedBuilds.length > 0 ? `Save / Load (${savedBuilds.length})` : "Save / Load"}
          </button>

          {/* 5. Re-Simulate Primary Button (Standard & Engineer) */}
          {studioMode !== "guided" && (
            <button
              type="button"
              className="btn primary"
              disabled={loading || !spec}
              onClick={() =>
                spec && runSimulate({ spec }, gcodeText, undefined, { changeLabel: "Re-Simulated Design" })
              }
            >
              {loading ? "Solving..." : "Re-Simulate"}
            </button>
          )}

          {/* 6. GitHub Repository & Feedback */}
          <div className="topbar-support">
          <a
            href="https://github.com/Jumpybeetroot/PrintSim"
            target="_blank"
            rel="noopener noreferrer"
            className="topbar-github-pill"
            aria-label="PrintSim on GitHub (source code and feedback)"
            title="View PrintSim source code, issues & feedback on GitHub"
          >
            <svg
              className="topbar-github-icon"
              width="14"
              height="14"
              viewBox="0 0 24 24"
              fill="currentColor"
              aria-hidden="true"
            >
              <path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12" />
            </svg>
            <span>GitHub</span>
          </a>

          {/* 7. Support on Ko-fi */}
          <a
            href="https://ko-fi.com/jumpybeetroot"
            target="_blank"
            rel="noopener noreferrer"
            className="topbar-kofi-pill"
            aria-label="Support PrintSim on Ko-fi"
            title="Support PrintSim on Ko-fi"
          >
            <svg
              className="topbar-kofi-icon"
              width="14"
              height="14"
              viewBox="0 0 24 24"
              fill="currentColor"
              aria-hidden="true"
            >
              <path d="M23.881 8.948c-.773-4.085-4.859-4.593-4.859-4.593H.723c-.604 0-.679.798-.679.798s-.082 7.324-.022 11.822c.164 2.424 2.586 2.672 2.586 2.672s8.267-.023 11.966-.049c2.438-.426 2.683-2.566 2.658-3.734 4.352.24 7.422-2.831 6.649-6.916zm-11.062 3.511c-1.246 1.453-4.011 3.976-4.011 3.976s-.121.119-.31.023c-.076-.057-.108-.09-.108-.09-.443-.441-3.368-3.049-4.034-3.954-.709-.965-1.041-2.7-.091-3.71.951-1.01 3.005-1.086 4.363.407 0 0 1.565-1.782 3.468-.963 1.904.82 1.832 3.011.723 4.311zm6.173.478c-.928.116-1.682.028-1.682.028V7.284h1.77s1.971.551 1.971 2.638c0 1.913-.985 2.667-2.059 3.015z" />
            </svg>
            <span>Ko-fi</span>
          </a>
          </div>
        </div>
      </header>

      {IS_STATIC_PAGES && pagesEngineStatus.mode !== "local" && !localBannerDismissed && (
        <div className="pages-local-banner" role="region" aria-label="Run PrintSim locally">
          <div className="pages-local-banner-text">
            <span>
              <strong>Running in Browser (WebAssembly)</strong> — Install PrintSim locally for 3–5×
              native speed, Curved Tet10 FEA, OpenCASCADE STEP export, CLI sweeps &amp; AI MCP
              tools.
            </span>
          </div>
          <div className="pages-local-banner-actions">
            <button
              type="button"
              className="btn"
              onClick={() => setRunLocalModalOpen(true)}
            >
              Install &amp; Run Locally
            </button>
            <button
              type="button"
              className="pages-local-banner-dismiss"
              aria-label="Dismiss local install notice"
              title="Dismiss (always available under Browser WASM ▾)"
              onClick={() => {
                setLocalBannerDismissed(true);
                try {
                  localStorage.setItem("printsim:dismissLocalBanner", "1");
                } catch {
                  // ignore storage errors
                }
              }}
            >
              ×
            </button>
          </div>
        </div>
      )}

      {!compareDrawerOpen && appliedPrintNotice}
      <nav className="pane-switch" aria-label="Workspace pane">
        {(
          [
            ["design", "Design"],
            ["view", "3D View"],
            ["results", "Results"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            className={`pane-switch-btn ${narrowPane === id ? "active" : ""}`}
            aria-pressed={narrowPane === id}
            onClick={() => setNarrowPane(id)}
          >
            {label}
          </button>
        ))}
      </nav>

      <main
        className="workspace"
        data-pane={narrowPane}
        onClickCapture={(event) => {
          // Keep an open upgrade dialog and its review in the visible pane when the window narrows.
          const chooser = event.target instanceof Element && event.target.closest(".gw-upgrade");
          const sidebar = chooser && chooser.closest("aside.sidebar");
          if (sidebar) setNarrowPane(sidebar.classList.contains("right") ? "results" : "design");
        }}
        data-left-collapsed={leftSidebarCollapsed ? "true" : undefined}
        data-right-collapsed={rightSidebarCollapsed ? "true" : undefined}
      >
        {studioMode === "guided" ? (
          <Suspense fallback={<aside className="sidebar" aria-busy="true" />}>
            <GuidedWizardPanel
            focusRequest={guidedFocus}
            optimizerInputs={committedInputs.current}
            optimizerProgress={IS_STATIC_PAGES ? pagesProgress : localJobProgress}
            catalog={catalog}
            sim={displaySim}
            baselineSim={baselineSim}
            bom={bom}
            baselineBom={baselineBom}
            baselineLabel={baselineLabel}
            selectedPreset={selectedPreset}
            onSelectPreset={selectPreset}
            filamentId={filamentId}
            onFilamentChange={handleFilamentChange}
            spec={spec}
            onSpecChange={handleSpecChange}
            onPreviewSpec={previewSpecImpact}
            onOpenBaseMachineChooser={handleOpenBaseMachineChooser}
            onOpenKlipperImport={openKlipperImport}
            onShowLimits={handleShowLimits}
            onShowMachine={handleShowMachine}
            importedConfig={lastChangeSummary === "Imported Klipper printer.cfg"}
            onPinCurrentAsBaseline={handleSetBaseline}
            onOpenCompareDrawer={() => setCompareDrawerOpen(true)}
            onOpenSavedBuilds={handleOpenSavedBuilds}
            upgradeInputsCurrent={upgradeInputsCurrent}
            onCopyShareLink={() => {
              void handleShareLink();
            }}
            shareCopied={shareCopied}
            onStudioModeChange={handleStudioModeChange}
            loading={loading}
            step={guidedStep}
            onStepChange={setGuidedStep}
            goal={guidedGoal}
            onGoalChange={setGuidedGoal}
            specChanges={specChanges}
            onRevertSpecField={handleRevertSpecField}
            onResetAllToBaseline={handleResetToBaseline}
            onOpenSettingsSearch={handleOpenSettingsSearch}
          />
          </Suspense>
        ) : (
          <DesignPanel
            tab={designTab}
            onTabChange={setDesignTab}
            studioMode={studioMode}
            onStudioModeChange={handleStudioModeChange}
            specChanges={specChanges}
            baselineLabel={baselineLabel}
            onRevertSpecField={handleRevertSpecField}
            onResetAllToBaseline={handleResetToBaseline}
            onJumpToChange={handleJumpToSpecChange}
            onOpenSettingsSearch={handleOpenSettingsSearch}
            catalog={catalog}
            sim={sim}
            selectedPreset={selectedPreset}
            onSelectPreset={selectPreset}
            onOpenBaseMachineChooser={handleOpenBaseMachineChooser}
            filamentId={filamentId}
            onFilamentChange={handleFilamentChange}
            spec={spec}
            onSpecChange={handleSpecChange}
            savedBuildsCount={savedBuilds.length}
            lastAutoSavedAt={lastAutoSavedAt}
            onOpenSavedBuilds={handleOpenSavedBuilds}
            panelMeshN={panelMeshN}
            onPanelMeshNChange={handlePanelMeshNChange}
            yamlText={yamlText}
            onYamlChange={setYamlText}
            onSimulateYaml={() => runSimulate({ yaml_text: yamlText }, gcodeText)}
            gcodeText={gcodeText}
            onGcodeChange={setGcodeText}
            onRunGcode={async () => {
              if (!spec) return;
              const ok = await runSimulate({ spec }, gcodeText, undefined, { changeLabel: "Ran G-code Print Simulation" });
              if (!ok || gcodeTextRef.current !== gcodeText) return;
              setNarrowPane("view");
              setViewMode("toolpath");
              requestAnimationFrame(() => document.querySelector<HTMLButtonElement>(
                '.hud-view-modes [aria-pressed="true"]'
              )?.focus());
            }}
            onRunPartFea={runPartFea}
            onRunStlFea={runStlFea}
            onDownloadPartStep={handleDownloadPartStep}
            exportingStep={exportingStep}
            onRunTopoOpt={runTopoOpt}
            onDownloadTopoStl={downloadTopoStl}
            hasTopoResult={Boolean(topoResult)}
            topoLoading={topoLoading}
            loading={loading}
          />
        )}

        <PrinterViewport
          sim={displaySim}
          printPreview={printPreview.report}
          onOpenPrintSource={!printDisabled && gcodeText.trim() ? openGcodeEditor : undefined}
          modeControls={viewMode === "toolpath" && displaySim
            ? <PrintModeControls {...printPreview} sim={displaySim} onExplain={() => openGuide("print")} />
            : undefined}
          solidFea={solidFea}
          tetFea={tetFea}
          activeSolidEngine={activeSolidEngine}
          topoResult={topoResult}
          viewMode={viewMode}
          onViewModeChange={setViewMode}
          selectedModeIdx={selectedModeIdx}
          onSelectModeIdx={setSelectedModeIdx}
          feaScale={feaScale}
          onFeaScaleChange={setFeaScale}
          feaLoadCase={feaLoadCase}
          onFeaLoadCaseChange={setFeaLoadCase}
          layerLimit={layerLimit}
          onLayerLimitChange={setLayerLimit}
          showBedWarp={showBedWarp}
          onToggleBedWarp={setShowBedWarp}
          toolheadPunchIn={toolheadPunchIn}
          onToggleToolheadPunchIn={setToolheadPunchIn}
          sensitivityLens={sensitivityLens}
          onSensitivityLensChange={setSensitivityLens}
          modalColorMode={modalColorMode}
          onModalColorModeChange={setModalColorMode}
          modalScaleMode={modalScaleMode}
          onModalScaleModeChange={setModalScaleMode}
          onInspectedPartChange={setInspectedPartId}
          flexIsolation={flexIsolation}
          onFlexIsolationChange={setFlexIsolation}
          focusFlexRequest={focusFlexRequest}
          onRegisterCapture={handleRegisterCapture}
          beltSim={beltSimIsCurrent ? beltSimRun : null}
          beltPlayback={beltPlayback}
          onOpenBeltSimTab={handleOpenBeltSimTab}
          detailLevel={studioDetailLevel}
          onDetailLevelChange={handleDetailLevelChange}
          onEditPartSection={handleEditPartSection}
          leftSidebarCollapsed={leftSidebarCollapsed}
          rightSidebarCollapsed={rightSidebarCollapsed}
          onToggleLeftSidebar={handleToggleLeftSidebar}
          onToggleRightSidebar={handleToggleRightSidebar}
          onToggleFocus3d={handleToggleFocus3d}
          toolheadRelPos={toolheadRelPos}
          onToolheadRelPosChange={handleToolheadRelPosChange}
          onOpenShaperTab={handleOpenShaperTab}
        />

        <MetricsPanel
          sim={displaySim}
          detailLevel={studioDetailLevel}
          studioMode={studioMode}
          catalog={catalog}
          guidedGoal={guidedGoal}
          upgradeInputsCurrent={upgradeInputsCurrent}
          onJumpToGuidedStep={handleJumpToGuidedStep}
          focusRequest={resultsFocus}
          onOpenGuide={openGuide}
          onOpenGoalTool={(link) => followGuide(link, studioMode)}
          deepVerifyResult={deepVerifyResult}
          deepVerifyLoading={deepVerifyLoading}
          onRunPceSensitivity={() => void runDeepVerify({ includePceSensitivity: true, pceSamples: 32 })}
          viewingDeepSim={viewingDeepSim}
          onToggleViewingDeepSim={setViewingDeepSim}
          onInspectDeepFea={handleInspectDeepFea}
          onDismissDeepVerify={clearDeepVerify}
          baselineSim={baselineSim}
          baselineBom={baselineBom}
          baselineLabel={baselineLabel}
          prevSim={prevSim}
          prevBom={prevBom}
          lastChangeSummary={lastChangeSummary}
          compareMode={compareMode}
          onCompareModeChange={setCompareMode}
          canUndo={history.length > 0}
          onUndo={() => handleUndo()}
          onResetToBaseline={handleResetToBaseline}
          onSetBaseline={() => handleSetBaseline()}
          solidFea={solidFea}
          tetFea={tetFea}
          activeSolidEngine={activeSolidEngine}
          topoResult={topoResult}
          viewMode={viewMode}
          onViewModeChange={(mode) => {
            setNarrowPane("view");
            setViewMode(mode);
          }}
          onInspectModalMode={handleInspectModalMode}
          bom={bom}
          bomLoading={bomLoading}
          stockLengthMm={stockLengthMm}
          onStockLengthChange={handleStockLengthChange}
          onDownloadBomCsv={handleExportBomCsv}
          showBedWarp={showBedWarp}
          onInspectBedWarp={handleInspectBedWarp}
          toolheadPunchIn={toolheadPunchIn}
          onToggleToolheadPunchIn={handleOpenToolheadPunchIn}
          onApplyFittedSpec={handleSpecChange}
          onPreviewSpec={previewSpecImpact}
          onInjectCustomBracket={handleInjectCustomBracket}
          flexIsolation={flexIsolation}
          onIsolateFlexTarget={handleIsolateFlexTarget}
          error={error}
          beltSimRun={beltSimRun}
          beltSimIsCurrent={beltSimIsCurrent}
          beltSimLoading={beltSimLoading}
          beltSimError={beltSimError}
          onRunBeltSim={runBeltSim}
          onCancelBeltSim={cancelBeltSim}
          beltPlayback={beltPlayback}
          toolheadRelPos={toolheadRelPos}
          onToolheadRelPosChange={handleToolheadRelPosChange}
          specYaml={yamlText}
          onOpenRunLocal={handleOpenRunLocal}
          onOpenCompareDrawer={handleOpenCompareDrawer}
        />
      </main>

      {setupDialog === "printer" && (
        <Suspense fallback={null}>
          <BaseMachineModal
            open
            presets={catalog?.presets ?? []}
            error={error}
            selectedPreset={selectedPreset}
            onSelectPreset={selectPreset}
            onOpenKlipperImport={openKlipperImport}
            onClose={closeSetupDialog}
          />
        </Suspense>
      )}

      {setupDialog === "import" && (
        <Suspense fallback={null}>
          <KlipperImportModal
            open
            baseSpec={spec}
            onApplySpec={(next, label) => {
              if (studioMode === "guided") {
                setGuidedStep(0);
                setLeftSidebarCollapsed(false);
                setNarrowPane("design");
              }
              handleSpecChange(next, label);
            }}
            onClose={closeSetupDialog}
          />
        </Suspense>
      )}

      {IS_STATIC_PAGES && runLocalModalOpen && (
        <Suspense fallback={null}>
          <RunLocalModal
            open={runLocalModalOpen}
            onClose={() => setRunLocalModalOpen(false)}
            engineStatus={pagesEngineStatus}
            localUrlInput={localUrlInput}
            onLocalUrlInputChange={setLocalUrlInput}
          />
        </Suspense>
      )}

      {paretoOpen && (
        <Suspense fallback={null}>
          <ParetoModal
            open={paretoOpen}
            loading={paretoLoading}
            error={paretoError}
            data={paretoData}
            onClose={() => setParetoOpen(false)}
            onRerun={runParetoFrontier}
            onApply={handleApplyParetoBuild}
          />
        </Suspense>
      )}

      {compareDrawerOpen && (
        <Suspense fallback={null}>
          <BaselineCompareDrawer
            readingMemory={baselineReading}
            open={compareDrawerOpen}
            appliedPrintNotice={appliedPrintNotice}
            onClose={() => setCompareDrawerOpen(false)}
            baselineSim={baselineSim}
            baselineSpec={baselineSpec}
            baselineBom={baselineBom}
            baselineLabel={baselineLabel}
            currentSim={displaySim}
            comparisonInputs={committedInputs.current}
            jobProgress={IS_STATIC_PAGES ? pagesProgress : localJobProgress}
            currentSpec={spec}
            currentBom={bom}
            catalog={catalog}
            guidedGoal={guidedGoal}
            onPinCurrent={upgradeInputsCurrent ? handleSetBaseline : undefined}
            upgradeInputsCurrent={upgradeInputsCurrent}
            onPreviewSpec={previewSpecImpact}
            onApplySpec={handleSpecChange}
          />
        </Suspense>
      )}

      {savedDrawerOpen && (
        <Suspense fallback={null}>
          <SavedBuildsDrawer
            open={savedDrawerOpen}
            onClose={() => setSavedDrawerOpen(false)}
            currentSpec={spec}
            currentFilamentId={filamentId}
            currentGcodeLength={gcodeText.length}
            baselineGcodeLength={baselineSpec ? baselineInputs.gcodeText.length : 0}
            catalog={catalog}
            savedBuilds={savedBuilds}
            activeBuildId={activeSavedBuildId}
            lastAutoSavedAt={lastAutoSavedAt}
            statusMessage={savedStatusMsg}
            statusError={savedStatusErr}
            onSaveCurrent={handleSaveBuild}
            onLoadBuild={handleLoadSavedBuild}
            onDeleteBuild={handleDeleteSavedBuild}
            onExportSettingsJson={handleExportSettingsJson}
            onImportSettingsFile={handleImportSettingsFile}
            onResetToStock={handleResetToStock}
          />
        </Suspense>
      )}

      {guideOpen && (
        <Suspense fallback={null}>
          <StudioGuide topic={guideTopic} onTopic={setGuideTopic}
            mode={studioMode} sim={sim} current={upgradeInputsCurrent} bom={bomLoading ? null : bom}
            baseline={baselineSim ? baselineLabel : null}
            onGo={followGuide} onSelectSetting={handleSelectSearchResult} onClose={() => setGuideOpen(false)} />
        </Suspense>
      )}
      {settingsSearchOpen && (
        <Suspense fallback={null}>
          <SettingsSearchModal
            open={settingsSearchOpen}
            onClose={() => setSettingsSearchOpen(false)}
            studioMode={studioMode}
            onSelectResult={handleSelectSearchResult}
          />
        </Suspense>
      )}
    </div>
    </UpgradePreferencesContext.Provider>
    </UpgradePrintSourceProvider>
  );
}

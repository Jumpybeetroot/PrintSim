import { achievableAccelMmS2, buildCostUsd, formatUsd, inertialFlexUm, shaperResonanceHz } from "../utils/simMetrics";
import { ProblemUpgradeChooser } from "./ProblemUpgradeChooser";
import { SkippedUpgrades, useUpgradePreferences } from "./SkippedUpgrades";
import { formatAddedCost, type FixPreviewRunner } from "../utils/fixPreview";
import { PAIRED_METRICS, usePairedComparison } from "../utils/pairedComparison";
import { diffPrinterSpecs } from "../utils/specDiff";
import type { LocalJobProgress } from "../utils/localJobProgress";
import { CompareEvidence } from "./CompareEvidence";
import { MeasuredUpgrade, measurementSummary, type FrequencyComparison, type MeasurementPair,
  type SavedReading } from "./MeasuredUpgrade";
import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ARCH_LABELS,
  BELT_LABELS,
  BRACING_LABELS,
  FRONT_BRACE_LABELS,
  TOP_BRACE_LABELS,
  Z_DRIVE_LABELS,
  shaperDisplayName,
} from "../constants/printerLabels";
import {
  buildGuidedGoalHeadline,
  WIZARD_GOAL_LABELS,
  WizardGoal,
} from "../utils/guidedDiagnostics";
import {
  focusDialogOnOpen,
  restoreFocusSafely,
  stepLinearIndex,
  trapDialogTabKey,
} from "../utils/a11y";
import { extractComparePsdPoints } from "../utils/chartA11y";
import { bedTargetLabel } from "../utils/displayText";
import {
  formatAbUncertaintyVerdict,
  resolveBreakEvenBomQuote,
} from "../utils/compareInsights";
import {
  AxisShaperGraph,
  BomBreakEvenQuote,
  CatalogResponse,
  PairedAbUncertaintyReport,
  PrinterBOMResponse,
  PrinterSpecData,
  ApplyPrinterSpec,
  SimulationResponse,
  SimulationInputs,
} from "../types";

export interface BaselineCompareDrawerProps {
  readingMemory?: React.MutableRefObject<SavedReading | null>;
  open: boolean;
  appliedPrintNotice?: React.ReactNode;
  onClose: () => void;
  baselineSim: SimulationResponse | null;
  baselineSpec: PrinterSpecData | null;
  baselineBom: PrinterBOMResponse | null;
  baselineLabel: string;
  currentSim: SimulationResponse | null;
  currentSpec: PrinterSpecData | null;
  currentBom: PrinterBOMResponse | null;
  catalog: CatalogResponse | null;
  guidedGoal?: WizardGoal;
  comparisonInputs?: SimulationInputs;
  jobProgress?: LocalJobProgress | null;
  abUncertainty?: PairedAbUncertaintyReport | null;
  breakevenQuote?: BomBreakEvenQuote | null;
  onPinCurrent?: () => void;
  onPreviewSpec?: FixPreviewRunner;
  upgradeInputsCurrent?: boolean;
  onApplySpec?: ApplyPrinterSpec;
}

interface CompareMetricRow {
  id: string;
  label: string;
  unit: string;
  baseVal: number | null;
  curVal: number | null;
  baseText: string;
  curText: string;
  deltaText: string;
  deltaCls: "better" | "worse" | "same";
}

interface SpecDiffRow {
  field: string;
  before: string;
  after: string;
}

export const GOAL_PRIMARY_METRIC_ID: Record<WizardGoal, string> = {
  accel: "safe_accel",
  quality: "limiting_hz",
  flow: "max_flow",
  stiffness: "nozzle_flex",
  budget: "cost_per_hz",
};

/**
 * Returns a concise label for the active limiting subsystem of a simulation under the chosen goal,
 * so Compare can explicitly report whether a hardware edit shifted the bottleneck.
 */
export function describeLimitingSubsystem(
  sim: SimulationResponse,
  goal: WizardGoal
): string {
  const mod = sim.modal_fea;
  const ml = sim.motion_limits;
  const th = sim.thermal;
  const limAxis: "X" | "Y" =
    mod.limiting_modal_summary?.limiting_axis ??
    mod.accel_bottleneck?.limiting_axis ??
    (mod.shaper_x && mod.shaper_y
      ? mod.shaper_x.max_accel_mm_s2 <= mod.shaper_y.max_accel_mm_s2
        ? "X"
        : "Y"
      : "Y");

  if (goal === "flow") {
    if (th.target_exceeds_hotend_rating) return "Hotend Temperature Rating";
    if (th.target_temp_reachable === false) return "Hotend Heater Power";
    if (th.heat_creep_risk) return "Hotend Heat Creep";
    if (ml?.speed_limiting_factor === "motor_voltage" || ml?.speed_limiting_factor === "linear_motor_rating") {
      return "Motor Travel Speed";
    }
    return "Hotend Melt Zone";
  }

  if (goal === "stiffness") {
    const flexAxis =
      sim.static_fea.accel_deflection_y_um >= sim.static_fea.accel_deflection_x_um ? "Y" : "X";
    const shares = mod.limiting_modal_summary?.compliance_share_pct ?? mod.accel_bottleneck?.shares_pct;
    if (shares) {
      const top = (
        [
          ["Belt", shares.belt ?? 0],
          ["Frame", shares.frame ?? 0],
          ["Bracket", shares.bracket ?? 0],
          ["Motor", shares.motor ?? 0],
        ] as Array<[string, number]>
      ).sort((a, b) => b[1] - a[1])[0];
      if (top && top[1] >= 25) return `${flexAxis}-Axis ${top[0]} Compliance`;
    }
    return `${flexAxis}-Axis Structural Flex`;
  }

  const accelFactor = ml?.accel_limiting_factor ?? "shaper";
  if (accelFactor === "motor") return "Motor Torque";
  if (accelFactor === "belt") return "Belt Stiffness";
  return `${limAxis} Shaper`;
}

function shortCatalogName(
  id: string | null | undefined,
  items?: Array<{ id: string; name: string }>
): string {
  if (!id) return "—";
  const found = items?.find((it) => it.id === id);
  if (!found) return id;
  return found.name.replace(/\s*\([^)]*\)\s*/g, "").trim() || found.name;
}

const PANEL_SPACER_MODE_SHORT: Record<string, string> = {
  none: "Flush",
  soft_gasket: "Soft Gasket",
  continuous_strip: "Stiff Strip",
  bolt_standoffs: "Bolt Standoffs",
};

const PANEL_SPACER_MAT_SHORT: Record<string, string> = {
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

function formatPanelSummary(frame: PrinterSpecData["frame"]): string {
  const mounting = !frame.enclosed_panels ? "none" : frame.panel_mounting || "bolted_structural";
  if (!frame.enclosed_panels || mounting === "none") return "Open";
  const mat = frame.panel_material || "acrylic_pmma";
  const mnt = mounting === "clip_enclosure" ? "Clip-In" : "Bolted";
  const spacerMode = mounting === "bolted_structural" ? (frame.panel_spacer_mode ?? "none") : "none";
  if (spacerMode === "none") {
    return `${frame.panel_thickness_mm}mm ${mat.replace(/_/g, " ")} (${mnt})`;
  }
  const spLabel = PANEL_SPACER_MODE_SHORT[spacerMode] ?? spacerMode;
  const spMat =
    PANEL_SPACER_MAT_SHORT[frame.panel_spacer_material ?? ""] ??
    (frame.panel_spacer_material ? frame.panel_spacer_material.replace(/_/g, " ") : "");
  const spThick = frame.panel_spacer_thickness_mm ?? 3;
  const compSuffix =
    spacerMode === "soft_gasket"
      ? ` @ ${Math.round((frame.panel_gasket_compression ?? 0.5) * 100)}%`
      : "";
  const spDesc = spMat
    ? `${spThick}mm ${spMat} ${spLabel}${compSuffix}`
    : `${spThick}mm ${spLabel}${compSuffix}`;
  return `${frame.panel_thickness_mm}mm ${mat.replace(/_/g, " ")} (${mnt}, ${spDesc})`;
}

function collectSpecDiffs(
  base: PrinterSpecData | null,
  cur: PrinterSpecData | null,
  catalog: CatalogResponse | null
): SpecDiffRow[] {
  if (!base || !cur) return [];
  const diffs: SpecDiffRow[] = [];
  const push = (field: string, before: string, after: string) => {
    if (before !== after) diffs.push({ field, before, after });
  };

  if (base.architecture !== cur.architecture) {
    push(
      "Architecture",
      ARCH_LABELS[base.architecture] ?? base.architecture,
      ARCH_LABELS[cur.architecture] ?? cur.architecture
    );
  }
  if (
    base.frame.width_mm !== cur.frame.width_mm ||
    base.frame.depth_mm !== cur.frame.depth_mm ||
    base.frame.height_mm !== cur.frame.height_mm
  ) {
    push(
      "Frame Size",
      `${base.frame.width_mm}×${base.frame.depth_mm}×${base.frame.height_mm} mm`,
      `${cur.frame.width_mm}×${cur.frame.depth_mm}×${cur.frame.height_mm} mm`
    );
  }
  if (base.frame.profile !== cur.frame.profile) {
    push(
      "Frame Profile",
      shortCatalogName(base.frame.profile, catalog?.profiles),
      shortCatalogName(cur.frame.profile, catalog?.profiles)
    );
  }
  if ((base.frame.upright_profile || null) !== (cur.frame.upright_profile || null)) {
    push(
      "Corner Uprights",
      base.frame.upright_profile
        ? shortCatalogName(base.frame.upright_profile, catalog?.profiles)
        : "Same as Frame",
      cur.frame.upright_profile
        ? shortCatalogName(cur.frame.upright_profile, catalog?.profiles)
        : "Same as Frame"
    );
  }
  if (base.frame.material !== cur.frame.material) {
    push(
      "Frame Material",
      shortCatalogName(base.frame.material, catalog?.materials),
      shortCatalogName(cur.frame.material, catalog?.materials)
    );
  }
  if (base.frame.bracing !== cur.frame.bracing) {
    push(
      "Bracing",
      BRACING_LABELS[base.frame.bracing] ?? base.frame.bracing,
      BRACING_LABELS[cur.frame.bracing] ?? cur.frame.bracing
    );
  }
  if ((base.frame.extrusion_filling ?? "none") !== (cur.frame.extrusion_filling ?? "none")) {
    push(
      "Extrusion Fill",
      base.frame.extrusion_filling ?? "none",
      cur.frame.extrusion_filling ?? "none"
    );
  }
  if ((base.frame.corner_joint_type ?? "blind_joint") !== (cur.frame.corner_joint_type ?? "blind_joint")) {
    push(
      "Corner Joints",
      base.frame.corner_joint_type ?? "blind_joint",
      cur.frame.corner_joint_type ?? "blind_joint"
    );
  }
  if ((base.frame.feet_type ?? "rigid_bolted") !== (cur.frame.feet_type ?? "rigid_bolted")) {
    push(
      "Benchtop Feet",
      base.frame.feet_type ?? "rigid_bolted",
      cur.frame.feet_type ?? "rigid_bolted"
    );
  }
  if ((base.frame.bench_surface ?? "rigid") !== (cur.frame.bench_surface ?? "rigid")) {
    push(
      "Bench / Table Surface",
      base.frame.bench_surface ?? "rigid",
      cur.frame.bench_surface ?? "rigid"
    );
  }
  if (
    base.frame.enclosed_panels !== cur.frame.enclosed_panels ||
    base.frame.panel_mounting !== cur.frame.panel_mounting ||
    base.frame.panel_material !== cur.frame.panel_material ||
    base.frame.panel_thickness_mm !== cur.frame.panel_thickness_mm ||
    (base.frame.panel_spacer_mode ?? "none") !== (cur.frame.panel_spacer_mode ?? "none") ||
    (base.frame.panel_spacer_material ?? "") !== (cur.frame.panel_spacer_material ?? "") ||
    (base.frame.panel_spacer_thickness_mm ?? 3) !== (cur.frame.panel_spacer_thickness_mm ?? 3) ||
    (base.frame.panel_gasket_compression ?? 0.5) !== (cur.frame.panel_gasket_compression ?? 0.5)
  ) {
    push("Panels", formatPanelSummary(base.frame), formatPanelSummary(cur.frame));
  }
  if (Boolean(base.frame.bolt_panels_to_gantry ?? true) !== Boolean(cur.frame.bolt_panels_to_gantry ?? true)) {
    push(
      "Panel Bolts",
      (base.frame.bolt_panels_to_gantry ?? true) ? "Bolted to Gantry" : "Outer Frame Only",
      (cur.frame.bolt_panels_to_gantry ?? true) ? "Bolted to Gantry" : "Outer Frame Only"
    );
  }
  if (Boolean(base.frame.trident_backbone) !== Boolean(cur.frame.trident_backbone)) {
    push(
      "Trident Backbone",
      base.frame.trident_backbone ? "3mm Steel" : "Off",
      cur.frame.trident_backbone ? "3mm Steel" : "Off"
    );
  }
  const baseTopBrace = base.frame.top_brace ?? "none";
  const curTopBrace = cur.frame.top_brace ?? "none";
  if (baseTopBrace !== curTopBrace) {
    push(
      "Top Brace",
      TOP_BRACE_LABELS[baseTopBrace] ?? baseTopBrace,
      TOP_BRACE_LABELS[curTopBrace] ?? curTopBrace
    );
  }
  const baseFrontBrace = base.frame.front_brace ?? "none";
  const curFrontBrace = cur.frame.front_brace ?? "none";
  if (baseFrontBrace !== curFrontBrace) {
    push(
      "Front Brace",
      FRONT_BRACE_LABELS[baseFrontBrace] ?? baseFrontBrace,
      FRONT_BRACE_LABELS[curFrontBrace] ?? curFrontBrace
    );
  }
  if (Math.round(base.frame.chamber_temp_c ?? 25) !== Math.round(cur.frame.chamber_temp_c ?? 25)) {
    push(
      "Chamber Temp",
      `${Math.round(base.frame.chamber_temp_c ?? 25)}°C`,
      `${Math.round(cur.frame.chamber_temp_c ?? 25)}°C`
    );
  }
  if ((base.gantry.drive_mode ?? "2wd") !== (cur.gantry.drive_mode ?? "2wd")) {
    push(
      "Drive Mode",
      (base.gantry.drive_mode ?? "2wd").toUpperCase(),
      (cur.gantry.drive_mode ?? "2wd").toUpperCase()
    );
  }
  if (base.gantry.x_beam_profile !== cur.gantry.x_beam_profile) {
    push(
      "X Beam Profile",
      shortCatalogName(base.gantry.x_beam_profile, catalog?.profiles),
      shortCatalogName(cur.gantry.x_beam_profile, catalog?.profiles)
    );
  }
  if (base.gantry.x_beam_material !== cur.gantry.x_beam_material) {
    push(
      "X Beam Material",
      shortCatalogName(base.gantry.x_beam_material, catalog?.materials),
      shortCatalogName(cur.gantry.x_beam_material, catalog?.materials)
    );
  }
  if (base.gantry.x_rail_profile !== cur.gantry.x_rail_profile) {
    push("X Rail", base.gantry.x_rail_profile, cur.gantry.x_rail_profile);
  }
  if (base.gantry.y_rail_profile !== cur.gantry.y_rail_profile) {
    push("Y Rail", base.gantry.y_rail_profile, cur.gantry.y_rail_profile);
  }
  if ((base.gantry.x_rail_mount ?? "front") !== (cur.gantry.x_rail_mount ?? "front")) {
    push("X Rail Mount", base.gantry.x_rail_mount ?? "front", cur.gantry.x_rail_mount ?? "front");
  }
  if ((base.gantry.y_rail_mount ?? "top") !== (cur.gantry.y_rail_mount ?? "top")) {
    push("Y Rail Mount", base.gantry.y_rail_mount ?? "top", cur.gantry.y_rail_mount ?? "top");
  }
  if (base.gantry.belt.type !== cur.gantry.belt.type) {
    push(
      "Belt",
      BELT_LABELS[base.gantry.belt.type] ?? base.gantry.belt.type,
      BELT_LABELS[cur.gantry.belt.type] ?? cur.gantry.belt.type
    );
  }
  if (base.gantry.belt.core !== cur.gantry.belt.core) {
    push("Belt Core", base.gantry.belt.core, cur.gantry.belt.core);
  }
  if (base.gantry.belt.pretension_n !== cur.gantry.belt.pretension_n) {
    push("Belt Tension", `${base.gantry.belt.pretension_n} N`, `${cur.gantry.belt.pretension_n} N`);
  }
  if ((base.gantry.belt_routing ?? "stock_corexy") !== (cur.gantry.belt_routing ?? "stock_corexy")) {
    push("Belt Routing", base.gantry.belt_routing ?? "stock_corexy", cur.gantry.belt_routing ?? "stock_corexy");
  }
  if (Boolean(base.gantry.double_shear_pulleys) !== Boolean(cur.gantry.double_shear_pulleys)) {
    push(
      "Pulley Mounts",
      base.gantry.double_shear_pulleys ? "Double-Shear" : "Single-Shear",
      cur.gantry.double_shear_pulleys ? "Double-Shear" : "Single-Shear"
    );
  }
  if ((base.gantry.bracket_material ?? "abs_printed") !== (cur.gantry.bracket_material ?? "abs_printed")) {
    push(
      "Gantry Brackets",
      base.gantry.bracket_material ?? "abs_printed",
      cur.gantry.bracket_material ?? "abs_printed"
    );
  }
  const baseOv = base.gantry.custom_bracket_override ?? null;
  const curOv = cur.gantry.custom_bracket_override ?? null;
  if (
    (baseOv?.label ?? null) !== (curOv?.label ?? null) ||
    Math.round(baseOv?.stiffness_n_per_mm ?? -1) !== Math.round(curOv?.stiffness_n_per_mm ?? -1)
  ) {
    push(
      "Custom CAD Bracket",
      baseOv ? `${baseOv.label} (${Math.round(baseOv.stiffness_n_per_mm)} N/mm)` : "None",
      curOv ? `${curOv.label} (${Math.round(curOv.stiffness_n_per_mm)} N/mm)` : "None"
    );
  }
  if (Math.round(base.gantry.carriage_mass_g) !== Math.round(cur.gantry.carriage_mass_g)) {
    push(
      "XY-Joints Mass",
      `${Math.round(base.gantry.carriage_mass_g)} g`,
      `${Math.round(cur.gantry.carriage_mass_g)} g`
    );
  }
  if (base.kinematics.xy_stepper.name !== cur.kinematics.xy_stepper.name) {
    push(
      "XY Motor",
      base.kinematics.xy_stepper.name.split("(")[0].trim(),
      cur.kinematics.xy_stepper.name.split("(")[0].trim()
    );
  }
  if (base.kinematics.xy_stepper.supply_voltage_v !== cur.kinematics.xy_stepper.supply_voltage_v) {
    push(
      "Bus Voltage",
      `${base.kinematics.xy_stepper.supply_voltage_v} V`,
      `${cur.kinematics.xy_stepper.supply_voltage_v} V`
    );
  }
  const baseA = base.kinematics.xy_stepper.run_current_a ?? Math.min(base.kinematics.xy_stepper.rated_current_a, 1.2);
  const curA = cur.kinematics.xy_stepper.run_current_a ?? Math.min(cur.kinematics.xy_stepper.rated_current_a, 1.2);
  if (Math.abs(baseA - curA) >= 0.05) {
    push("Motor Current", `${baseA.toFixed(1)} A`, `${curA.toFixed(1)} A`);
  }
  if (base.kinematics.max_accel_mm_s2 !== cur.kinematics.max_accel_mm_s2) {
    push(
      "Target Accel",
      `${base.kinematics.max_accel_mm_s2.toLocaleString()} mm/s²`,
      `${cur.kinematics.max_accel_mm_s2.toLocaleString()} mm/s²`
    );
  }
  if (base.kinematics.input_shaper !== cur.kinematics.input_shaper) {
    push("Input Shaper", base.kinematics.input_shaper.toUpperCase(), cur.kinematics.input_shaper.toUpperCase());
  }
  if (base.toolhead.total_mass_g !== cur.toolhead.total_mass_g) {
    push("Toolhead Mass", `${base.toolhead.total_mass_g} g`, `${cur.toolhead.total_mass_g} g`);
  }
  if ((base.toolhead.mount_material ?? "abs_printed") !== (cur.toolhead.mount_material ?? "abs_printed")) {
    push(
      "Toolhead Mount",
      base.toolhead.mount_material ?? "abs_printed",
      cur.toolhead.mount_material ?? "abs_printed"
    );
  }
  if ((base.toolhead.z_probe_type ?? "static_eddy") !== (cur.toolhead.z_probe_type ?? "static_eddy")) {
    push(
      "Z-Probe",
      base.toolhead.z_probe_type ?? "static_eddy",
      cur.toolhead.z_probe_type ?? "static_eddy"
    );
  }
  if (base.toolhead.hotend.name !== cur.toolhead.hotend.name) {
    push("Hotend", base.toolhead.hotend.name, cur.toolhead.hotend.name);
  }
  const baseBottomBrace = base.toolhead.use_hotend_bottom_brace ?? true;
  const curBottomBrace = cur.toolhead.use_hotend_bottom_brace ?? true;
  if (baseBottomBrace !== curBottomBrace) {
    push("Hotend Bottom Brace", baseBottomBrace ? "Braced" : "Unbraced", curBottomBrace ? "Braced" : "Unbraced");
  }
  const baseShieldMode = base.toolhead.nozzle_shield_mode ?? "auto";
  const curShieldMode = cur.toolhead.nozzle_shield_mode ?? "auto";
  if (baseShieldMode !== curShieldMode) {
    const shieldLabel = (m: string) =>
      m === "microwaved" ? "Microwaved" : m === "stock" ? "Stock" : m === "none" ? "None" : "Auto";
    push("Nozzle Shield", shieldLabel(baseShieldMode), shieldLabel(curShieldMode));
  }
  const baseCadCms = base.use_cad_superelements ?? true;
  const curCadCms = cur.use_cad_superelements ?? true;
  if (baseCadCms !== curCadCms) {
    push("CAD Superelements (CMS)", baseCadCms ? "Active" : "Analytical", curCadCms ? "Active" : "Analytical");
  }
  if (base.bed.z_drive !== cur.bed.z_drive) {
    push(
      "Z Architecture",
      Z_DRIVE_LABELS[base.bed.z_drive] ?? base.bed.z_drive,
      Z_DRIVE_LABELS[cur.bed.z_drive] ?? cur.bed.z_drive
    );
  }
  if ((base.bed.mount_type ?? "kinematic_3pt") !== (cur.bed.mount_type ?? "kinematic_3pt")) {
    push("Bed Mount", base.bed.mount_type ?? "kinematic_3pt", cur.bed.mount_type ?? "kinematic_3pt");
  }
  if (base.bed.plate_thickness_mm !== cur.bed.plate_thickness_mm) {
    push("Bed Plate Thickness", `${base.bed.plate_thickness_mm} mm`, `${cur.bed.plate_thickness_mm} mm`);
  }
  if (base.bed.plate_material !== cur.bed.plate_material) {
    push(
      "Bed Plate Material",
      shortCatalogName(base.bed.plate_material, catalog?.materials),
      shortCatalogName(cur.bed.plate_material, catalog?.materials)
    );
  }
  if (base.bed.target_temp_c !== cur.bed.target_temp_c) {
    push("Bed Temp", bedTargetLabel(base.bed.target_temp_c), bedTargetLabel(cur.bed.target_temp_c));
  }

  // Some model settings are outside the curated hardware labels above.
  if (diffs.length === 0) {
    for (const change of diffPrinterSpecs(cur, base, catalog)) {
      push(change.label, change.fromText, change.toText);
    }
  }
  return diffs;
}

function getAxisGraph(sim: SimulationResponse | null, axis: "x" | "y"): AxisShaperGraph | null {
  if (!sim) return null;
  const fromGraphs = sim.modal_fea.shaper_graphs?.[axis];
  if (fromGraphs && Array.isArray(fromGraphs.freqs_hz) && fromGraphs.freqs_hz.length >= 2) {
    return fromGraphs;
  }
  const shaper = axis === "x" ? sim.modal_fea.shaper_x : sim.modal_fea.shaper_y;
  if (shaper?.klipper_graph && Array.isArray(shaper.klipper_graph.freqs_hz) && shaper.klipper_graph.freqs_hz.length >= 2) {
    return shaper.klipper_graph;
  }
  return null;
}

function buildRow(
  id: string,
  label: string,
  unit: string,
  baseVal: number | null,
  curVal: number | null,
  higherIsBetter: boolean,
  eps: number,
  formatVal: (v: number) => string,
  formatDelta: (d: number) => string
): CompareMetricRow {
  const delta = curVal == null || baseVal == null ? null : curVal - baseVal;
  let deltaCls: "better" | "worse" | "same" = "same";
  let deltaText = delta == null ? "—" : "0";
  if (delta != null && Math.abs(delta) >= eps) {
    const better = higherIsBetter ? delta > 0 : delta < 0;
    deltaCls = better ? "better" : "worse";
    deltaText = formatDelta(delta);
  }
  return {
    id,
    label,
    unit,
    baseVal,
    curVal,
    baseText: baseVal == null ? "Unknown" : formatVal(baseVal),
    curText: curVal == null ? "Unknown" : formatVal(curVal),
    deltaText,
    deltaCls,
  };
}

export const BaselineCompareDrawer: React.FC<BaselineCompareDrawerProps> = ({
  open,
  appliedPrintNotice,
  onClose,
  baselineSim,
  baselineSpec,
  baselineBom,
  baselineLabel,
  currentSim,
  currentSpec,
  currentBom,
  catalog,
  guidedGoal = "accel",
  abUncertainty,
  readingMemory,
  comparisonInputs,
  jobProgress,
  breakevenQuote,
  onPinCurrent,
  onApplySpec,
  onPreviewSpec,
  upgradeInputsCurrent = true,
}) => {
  const [psdAxis, setPsdAxis] = useState<"x" | "y">("x");
  const [activePsdIdx, setActivePsdIdx] = useState<number>(0);
  const [copiedMd, setCopiedMd] = useState<boolean>(false);
  const [showUnchanged, setShowUnchanged] = useState<boolean>(false);
  const copyTimerRef = useRef<number | null>(null);
  const drawerRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    setActivePsdIdx(0);
  }, [psdAxis]);

  useEffect(() => {
    if (!open) return;
    setShowUnchanged(false);
    setActivePsdIdx(0);
    previousFocusRef.current =
      typeof document !== "undefined" ? (document.activeElement as HTMLElement | null) : null;
    focusDialogOnOpen(drawerRef.current, closeBtnRef.current);

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onCloseRef.current();
        return;
      }
      trapDialogTabKey(e, drawerRef.current);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      const prev = previousFocusRef.current;
      previousFocusRef.current = null;
      restoreFocusSafely(prev);
    };
  }, [open]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current != null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  const metrics = useMemo<CompareMetricRow[]>(() => {
    if (!baselineSim || !currentSim) return [];

    const baseXHz = baselineSim.modal_fea.shaper_x?.effective_freq_hz ?? baselineSim.modal_fea.fundamental_freq_hz;
    const curXHz = currentSim.modal_fea.shaper_x?.effective_freq_hz ?? currentSim.modal_fea.fundamental_freq_hz;
    const baseYHz = baselineSim.modal_fea.shaper_y?.effective_freq_hz ?? baselineSim.modal_fea.fundamental_freq_hz;
    const curYHz = currentSim.modal_fea.shaper_y?.effective_freq_hz ?? currentSim.modal_fea.fundamental_freq_hz;

    const baseCost = buildCostUsd(baselineSim, baselineBom);
    const curCost = buildCostUsd(currentSim, currentBom);

    const baseAccel = achievableAccelMmS2(baselineSim);
    const curAccel = achievableAccelMmS2(currentSim);

    const baseInertialFlex = inertialFlexUm(baselineSim);
    const curInertialFlex = inertialFlexUm(currentSim);

    const baseLimHz = Math.max(1, shaperResonanceHz(baselineSim));
    const curLimHz = Math.max(1, shaperResonanceHz(currentSim));
    const baseCostPerHz = baseCost == null ? null : baseCost / baseLimHz;
    const curCostPerHz = curCost == null ? null : curCost / curLimHz;

    const sign = (d: number) => (d > 0 ? "+" : "");

    return [
      buildRow(
        "safe_accel",
        "Achievable Max Accel",
        "mm/s²",
        baseAccel,
        curAccel,
        true,
        25,
        (v) => `${Math.round(v).toLocaleString()} mm/s²`,
        (d) => `${sign(d)}${Math.round(d).toLocaleString()} mm/s²`
      ),
      buildRow(
        "limiting_hz",
        "Limiting Resonance",
        "Hz",
        baseLimHz,
        curLimHz,
        true,
        0.1,
        (v) => `${v.toFixed(1)} Hz`,
        (d) => `${sign(d)}${d.toFixed(1)} Hz`
      ),
      buildRow(
        "max_flow",
        "Max Volumetric Flow",
        "mm³/s",
        baselineSim.thermal.max_volumetric_flow_mm3_s,
        currentSim.thermal.max_volumetric_flow_mm3_s,
        true,
        0.1,
        (v) => `${v.toFixed(1)} mm³/s`,
        (d) => `${sign(d)}${d.toFixed(1)} mm³/s`
      ),
      buildRow(
        "nozzle_flex",
        "Inertial Nozzle Flex",
        "µm",
        baseInertialFlex,
        curInertialFlex,
        false,
        0.1,
        (v) => `${v.toFixed(1)} µm`,
        (d) => `${sign(d)}${d.toFixed(1)} µm`
      ),
      buildRow(
        "cost_per_hz",
        "Cost per Hz (Limiting Axis)",
        "$/Hz",
        baseCostPerHz,
        curCostPerHz,
        false,
        0.05,
        (v) => `$${v.toFixed(2)}/Hz`,
        (d) => `${d > 0 ? "+$" : "-$"}${Math.abs(d).toFixed(2)}/Hz`
      ),
      buildRow(
        "bom_cost",
        "BOM Cost",
        "$",
        baseCost,
        curCost,
        false,
        0.005,
        (v) => formatUsd(v, 2),
        () => formatAddedCost(baseCost, curCost)
      ),
      buildRow(
        "composite",
        "Composite Score",
        "/ 100",
        baselineSim.scores.composite,
        currentSim.scores.composite,
        true,
        0.1,
        (v) => v.toFixed(1),
        (d) => `${sign(d)}${d.toFixed(1)}`
      ),
      buildRow(
        "x_shaper_hz",
        "X Shaper Hz",
        "Hz",
        baseXHz,
        curXHz,
        true,
        0.1,
        (v) => `${v.toFixed(1)} Hz`,
        (d) => `${sign(d)}${d.toFixed(1)} Hz`
      ),
      buildRow(
        "y_shaper_hz",
        "Y Shaper Hz",
        "Hz",
        baseYHz,
        curYHz,
        true,
        0.1,
        (v) => `${v.toFixed(1)} Hz`,
        (d) => `${sign(d)}${d.toFixed(1)} Hz`
      ),
      buildRow(
        "gravity_sag",
        "Gravity Sag (Nozzle)",
        "µm",
        baselineSim.static_fea.gravity_sag_toolhead_um,
        currentSim.static_fea.gravity_sag_toolhead_um,
        false,
        0.1,
        (v) => `${v.toFixed(1)} µm`,
        (d) => `${sign(d)}${d.toFixed(1)} µm`
      ),
      buildRow(
        "x_moving_mass",
        "Moving X Mass",
        "g",
        baselineSim.geometry.mass_summary.x_moving_mass_g,
        currentSim.geometry.mass_summary.x_moving_mass_g,
        false,
        1,
        (v) => `${Math.round(v)} g`,
        (d) => `${sign(d)}${Math.round(d)} g`
      ),
      buildRow(
        "y_moving_mass",
        "Moving Y Mass",
        "g",
        baselineSim.geometry.mass_summary.y_moving_mass_g,
        currentSim.geometry.mass_summary.y_moving_mass_g,
        false,
        1,
        (v) => `${Math.round(v)} g`,
        (d) => `${sign(d)}${Math.round(d)} g`
      ),
      buildRow(
        "total_mass",
        "Total Printer Mass",
        "kg",
        baselineSim.geometry.mass_summary.total_mass_kg,
        currentSim.geometry.mass_summary.total_mass_kg,
        false,
        0.05,
        (v) => `${v.toFixed(2)} kg`,
        (d) => `${sign(d)}${d.toFixed(2)} kg`
      ),
    ];
  }, [baselineBom, baselineSim, currentBom, currentSim]);

  const specDiffs = useMemo(
    () => collectSpecDiffs(baselineSpec, currentSpec, catalog),
    [baselineSpec, currentSpec, catalog]
  );

  const { skipped } = useUpgradePreferences();
  const nextEditHeadline = useMemo(
    () => buildGuidedGoalHeadline(currentSim, currentSpec, catalog, guidedGoal, currentBom, skipped),
    [currentSim, currentSpec, catalog, guidedGoal, currentBom, skipped]
  );

  const breakEvenBom = useMemo(
    () =>
      resolveBreakEvenBomQuote(
        baselineBom,
        currentBom,
        baselineSim,
        currentSim,
        breakevenQuote ?? null
      ),
    [baselineBom, currentBom, baselineSim, currentSim, breakevenQuote]
  );

  const primaryMetricId = GOAL_PRIMARY_METRIC_ID[guidedGoal];
  const orderedMetrics = useMemo(() => {
    const primary = metrics.find((m) => m.id === primaryMetricId);
    if (!primary) return metrics;
    return [primary, ...metrics.filter((m) => m.id !== primaryMetricId)];
  }, [metrics, primaryMetricId]);

  const changedMetrics = useMemo(
    () => orderedMetrics.filter((m) => m.deltaCls !== "same"),
    [orderedMetrics]
  );
  const unchangedMetrics = useMemo(
    () => orderedMetrics.filter((m) => m.deltaCls === "same"),
    [orderedMetrics]
  );
  const isIdentical = specDiffs.length === 0 && changedMetrics.length === 0;

  const pairMetric = PAIRED_METRICS[guidedGoal];
  const pair = useMemo(() => open && baselineSpec && currentSpec && comparisonInputs && upgradeInputsCurrent
    ? { baseline: baselineSpec, candidate: currentSpec, inputs: comparisonInputs } : null,
    [open, baselineSpec, currentSpec, comparisonInputs, upgradeInputsCurrent]);
  const [adjustment, setAdjustment] = useState<{ pair: MeasurementPair; value: FrequencyComparison } | null>(null);
  const measured = adjustment?.pair === pair ? adjustment.value : null;
  const commonFits = (axis: "x" | "y") => {
    const names = (sim: SimulationResponse | null) => (getAxisGraph(sim, axis)?.candidates ?? [])
      .map((c) => c.name.toUpperCase().replace(/^KALICO_/, ""));
    const current = new Set(names(currentSim));
    return [...new Set(names(baselineSim))].filter((name) => current.has(name));
  };
  const study = usePairedComparison(baselineSpec, currentSpec,
    open && specDiffs.length > 0 && upgradeInputsCurrent ? comparisonInputs : undefined, guidedGoal);
  // Embedded reports are only for static views. Live studies belong to a specific pair of specs.
  const report = comparisonInputs ? study.report : abUncertainty ?? currentSim?.ab_uncertainty;
  const verdict = useMemo(() => upgradeInputsCurrent && report?.primary_metric === pairMetric?.id
    ? formatAbUncertaintyVerdict(report) : null, [report, pairMetric, upgradeInputsCurrent]);

  const baseGraph = useMemo(() => getAxisGraph(baselineSim, psdAxis), [baselineSim, psdAxis]);
  const curGraph = useMemo(() => getAxisGraph(currentSim, psdAxis), [currentSim, psdAxis]);

  const comparePsdSummary = useMemo(
    () =>
      extractComparePsdPoints(
        baseGraph,
        curGraph,
        `${psdAxis.toUpperCase()} axis`,
        baselineLabel,
        currentSpec?.name || currentSim?.printer_name || "Current"
      ),
    [baseGraph, curGraph, psdAxis, baselineLabel, currentSpec?.name, currentSim?.printer_name]
  );
  const safeComparePsdIdx =
    comparePsdSummary.points.length > 0
      ? Math.min(activePsdIdx, comparePsdSummary.points.length - 1)
      : 0;
  const activeComparePoint = comparePsdSummary.points[safeComparePsdIdx] ?? null;

  const psdSvg = useMemo(() => {
    if (!baseGraph && !curGraph) return null;
    const W = 520;
    const H = 175;
    const padL = 24;
    const padR = 16;
    const padT = 22;
    const padB = 24;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const allFreqs = [
      ...(baseGraph?.freqs_hz ?? []),
      ...(curGraph?.freqs_hz ?? []),
    ];
    const fMin = Math.min(5, ...(allFreqs.length ? [Math.min(...allFreqs)] : [5]));
    const fMax = Math.max(200, ...(allFreqs.length ? [Math.max(...allFreqs)] : [200]));
    const fSpan = Math.max(fMax - fMin, 1);

    const baseMax = Math.max(...(baseGraph?.raw_psd ?? [0]), 1e-9);
    const curMax = Math.max(...(curGraph?.raw_psd ?? [0]), 1e-9);
    const sharedMax = Math.max(baseMax, curMax, 1e-9);

    const xOf = (f: number) => padL + ((f - fMin) / fSpan) * plotW;
    const yOf = (v: number) => padT + plotH - (Math.max(0, v) / sharedMax) * plotH;

    const buildPath = (g: AxisShaperGraph | null): string => {
      if (!g) return "";
      const n = Math.min(g.freqs_hz.length, g.raw_psd.length);
      if (n < 2) return "";
      const pts: string[] = [];
      for (let i = 0; i < n; i++) {
        pts.push(`${i === 0 ? "M" : "L"}${xOf(g.freqs_hz[i]).toFixed(1)},${yOf(g.raw_psd[i]).toFixed(1)}`);
      }
      return pts.join(" ");
    };

    const basePath = buildPath(baseGraph);
    const curPath = buildPath(curGraph);
    let curArea = "";
    if (curGraph && curPath) {
      const n = Math.min(curGraph.freqs_hz.length, curGraph.raw_psd.length);
      curArea = `${curPath} L${xOf(curGraph.freqs_hz[n - 1]).toFixed(1)},${(padT + plotH).toFixed(1)} L${xOf(curGraph.freqs_hz[0]).toFixed(1)},${(padT + plotH).toFixed(1)} Z`;
    }

    const ticks = [20, 60, 100, 140, 180, 220].filter((t) => t >= fMin && t <= fMax);

    return {
      W,
      H,
      padL,
      padR,
      padT,
      padB,
      plotW,
      plotH,
      basePath,
      curPath,
      curArea,
      ticks,
      xOf,
      basePeakHz: baseGraph?.peak_freq_hz ?? null,
      curPeakHz: curGraph?.peak_freq_hz ?? null,
    };
  }, [baseGraph, curGraph]);

  const markdownReport = useMemo(() => {
    const curName = currentSpec?.name || currentSim?.printer_name || "Current Design";
    const lines: string[] = [
      `## PrintSim Trade Study: ${baselineLabel} vs. ${curName}`,
      ``,
      `| Metric | Pinned baseline | Current | Nominal delta |`,
      `| :--- | ---: | ---: | ---: |`,
      ...metrics.map((m) => `| ${m.label} | ${m.baseText} | ${m.curText} | **${m.deltaText}** |`),
      ``,
      `### Spec Changes`,
    ];
    if (specDiffs.length === 0) {
      lines.push(`- _No parameter changes from pinned baseline._`);
    } else {
      for (const d of specDiffs) {
        lines.push(`- **${d.field}**: ${d.before} → ${d.after}`);
      }
    }
    if (verdict && pairMetric) {
      lines.push("", `### ${pairMetric.label} · ${verdict.label}`,
        verdict.conditions, verdict.nominalText ?? "",
        `Current minus baseline, 90% prediction interval ${verdict.intervalText}`,
        [verdict.winProbText, verdict.sampleCount && `${verdict.sampleCount} paired samples`].filter(Boolean).join(" · "),
        verdict.caveat);
      if (study.measurement) {
        lines.push("", `### Baseline measurement · ${study.measurement.label}`,
          study.measurement.how_to_measure);
      }
    }
    if (measured) lines.push("", "### Measured upgrade estimate", ...measurementSummary(measured));
    return lines.join("\n");
  }, [baselineLabel, currentSim, currentSpec, metrics, specDiffs, pairMetric, verdict, study.measurement, measured]);

  const handleCopyMarkdown = async () => {
    let copied = false;
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(markdownReport);
        copied = true;
      }
    } catch {
      copied = false;
    }
    if (!copied) {
      try {
        const ta = document.createElement("textarea");
        ta.value = markdownReport;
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
      setCopiedMd(true);
      if (copyTimerRef.current != null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => {
        setCopiedMd(false);
        copyTimerRef.current = null;
      }, 2200);
    }
  };

  if (!open || !baselineSim || !currentSim) return null;

  const curName = currentSpec?.name || currentSim.printer_name;
  const xBaseHz = baselineSim.modal_fea.shaper_x?.effective_freq_hz ?? baselineSim.modal_fea.fundamental_freq_hz;
  const xCurHz = currentSim.modal_fea.shaper_x?.effective_freq_hz ?? currentSim.modal_fea.fundamental_freq_hz;
  const yBaseHz = baselineSim.modal_fea.shaper_y?.effective_freq_hz ?? baselineSim.modal_fea.fundamental_freq_hz;
  const yCurHz = currentSim.modal_fea.shaper_y?.effective_freq_hz ?? currentSim.modal_fea.fundamental_freq_hz;

  const baseLimiter = describeLimitingSubsystem(baselineSim, guidedGoal);
  const curLimiter = describeLimitingSubsystem(currentSim, guidedGoal);
  const limiterShifted = baseLimiter !== curLimiter;

  const goalMetric = orderedMetrics.find((m) => m.id === primaryMetricId) ?? orderedMetrics[0] ?? null;
  const goalPctChange =
    goalMetric &&
    goalMetric.baseVal != null &&
    goalMetric.curVal != null &&
    Math.abs(goalMetric.baseVal) > 1e-6
      ? ((goalMetric.curVal - goalMetric.baseVal) / Math.abs(goalMetric.baseVal)) * 100
      : null;
  const isSmallGoalDelta =
    goalPctChange != null && goalMetric?.deltaCls !== "same" && Math.abs(goalPctChange) < 5;

  const visibleMetricRows = showUnchanged ? orderedMetrics : isIdentical ? [] : changedMetrics;

  const psdSectionBody = psdSvg ? (
    <div className="compare-psd-card">
      <div className="compare-psd-legend">
        <span className="compare-legend-item">
          <span className="compare-swatch-dashed" />
          Baseline ({baseGraph ? shaperDisplayName(baseGraph.recommended_shaper) : "—"} ·{" "}
          {baseGraph ? `${baseGraph.peak_freq_hz.toFixed(1)} Hz` : "—"})
        </span>
        <span className="compare-legend-item">
          <span className="compare-swatch-solid" />
          Current ({curGraph ? shaperDisplayName(curGraph.recommended_shaper) : "—"} ·{" "}
          {curGraph ? `${curGraph.peak_freq_hz.toFixed(1)} Hz` : "—"})
        </span>
        {psdSvg.basePeakHz != null && psdSvg.curPeakHz != null && (
          <span
            className={`compare-delta-pill ${
              Math.abs(psdSvg.curPeakHz - psdSvg.basePeakHz) < 0.1
                ? "same"
                : psdSvg.curPeakHz > psdSvg.basePeakHz
                  ? "better"
                  : "worse"
            }`}
          >
            {psdSvg.curPeakHz - psdSvg.basePeakHz > 0 ? "+" : ""}
            {(psdSvg.curPeakHz - psdSvg.basePeakHz).toFixed(1)} Hz peak
          </span>
        )}
      </div>

      <div
        className="chart-a11y-focus-frame"
        tabIndex={0}
        role="group"
        aria-label={comparePsdSummary.summaryText}
        aria-describedby="compare-psd-live-readout"
        onKeyDown={(e) => {
          const next = stepLinearIndex(safeComparePsdIdx, e.key, comparePsdSummary.points.length);
          if (next != null) {
            e.preventDefault();
            setActivePsdIdx(next);
          }
        }}
      >
        <svg
          viewBox={`0 0 ${psdSvg.W} ${psdSvg.H}`}
          className="compare-psd-svg"
          role="img"
          aria-label={`Dual PSD overlay for ${psdAxis.toUpperCase()} axis`}
        >
          <defs>
            <linearGradient id="curPsdFillGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.28" />
              <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.02" />
            </linearGradient>
          </defs>

          {/* Horizontal grid */}
          {[0.25, 0.5, 0.75, 1.0].map((frac) => {
            const y = psdSvg.padT + psdSvg.plotH * (1 - frac);
            return (
              <line
                key={frac}
                x1={psdSvg.padL}
                x2={psdSvg.W - psdSvg.padR}
                y1={y}
                y2={y}
                stroke="rgba(148, 163, 184, 0.14)"
                strokeWidth={1}
              />
            );
          })}

          {/* Vertical frequency grid + labels */}
          {psdSvg.ticks.map((t) => {
            const x = psdSvg.xOf(t);
            return (
              <g key={t}>
                <line
                  x1={x}
                  x2={x}
                  y1={psdSvg.padT}
                  y2={psdSvg.padT + psdSvg.plotH}
                  stroke="rgba(148, 163, 184, 0.12)"
                  strokeWidth={1}
                />
                <text
                  x={x}
                  y={psdSvg.H - 6}
                  textAnchor="middle"
                  fontSize={10}
                  fill="#8b9bb4"
                >
                  {t} Hz
                </text>
              </g>
            );
          })}

          {/* Baseline axis bottom line */}
          <line
            x1={psdSvg.padL}
            x2={psdSvg.W - psdSvg.padR}
            y1={psdSvg.padT + psdSvg.plotH}
            y2={psdSvg.padT + psdSvg.plotH}
            stroke="rgba(148, 163, 184, 0.35)"
            strokeWidth={1}
          />

          {/* Current area fill */}
          {psdSvg.curArea && <path d={psdSvg.curArea} fill="url(#curPsdFillGrad)" />}

          {/* Baseline PSD curve (dashed amber) */}
          {psdSvg.basePath && (
            <path
              d={psdSvg.basePath}
              fill="none"
              stroke="#f59e0b"
              strokeWidth={1.9}
              strokeDasharray="5 3"
              opacity={0.9}
            />
          )}

          {/* Current PSD curve (solid cyan/emerald) */}
          {psdSvg.curPath && (
            <path
              d={psdSvg.curPath}
              fill="none"
              stroke="#22d3ee"
              strokeWidth={2.2}
            />
          )}

          {/* Peak markers */}
          {psdSvg.basePeakHz != null && (
            <line
              x1={psdSvg.xOf(psdSvg.basePeakHz)}
              x2={psdSvg.xOf(psdSvg.basePeakHz)}
              y1={psdSvg.padT}
              y2={psdSvg.padT + psdSvg.plotH}
              stroke="#f59e0b"
              strokeWidth={1}
              strokeDasharray="3 3"
              opacity={0.7}
            />
          )}
          {psdSvg.curPeakHz != null && (
            <line
              x1={psdSvg.xOf(psdSvg.curPeakHz)}
              x2={psdSvg.xOf(psdSvg.curPeakHz)}
              y1={psdSvg.padT}
              y2={psdSvg.padT + psdSvg.plotH}
              stroke="#34d399"
              strokeWidth={1.25}
              opacity={0.85}
            />
          )}

          {/* Active keyboard-inspected point highlight */}
          {activeComparePoint && (
            <g aria-hidden="true">
              <line
                x1={psdSvg.xOf(activeComparePoint.freqHz)}
                x2={psdSvg.xOf(activeComparePoint.freqHz)}
                y1={psdSvg.padT}
                y2={psdSvg.padT + psdSvg.plotH}
                stroke="#e2e8f0"
                strokeWidth={1.5}
                strokeDasharray="2 2"
                opacity={0.85}
              />
              <circle
                cx={psdSvg.xOf(activeComparePoint.freqHz)}
                cy={psdSvg.padT + 4}
                r={3.5}
                fill="#38bdf8"
                stroke="#0b1019"
                strokeWidth={1.2}
              />
            </g>
          )}
        </svg>
      </div>

      {activeComparePoint && (
        <div
          id="compare-psd-live-readout"
          className="chart-a11y-readout"
          aria-live="polite"
        >
          <div className="chart-a11y-readout-text">
            <strong>
              {safeComparePsdIdx + 1}/{comparePsdSummary.points.length} · {activeComparePoint.label}
            </strong>{" "}
            <span>{activeComparePoint.freqHz.toFixed(1)} Hz</span>
            {" · "}
            <span>
              Baseline {activeComparePoint.basePsdPct != null ? `${activeComparePoint.basePsdPct.toFixed(0)}%` : "—"} →{" "}
              Current {activeComparePoint.curPsdPct != null ? `${activeComparePoint.curPsdPct.toFixed(0)}%` : "—"}
            </span>
            {" · "}
            <span className="chart-a11y-readout-note">{activeComparePoint.limitNote}</span>
          </div>
          {comparePsdSummary.points.length > 1 && (
            <div className="chart-a11y-step-btns" role="group" aria-label="Step comparison spectrum peaks">
              <button
                type="button"
                className="chip-btn"
                onClick={() =>
                  setActivePsdIdx(
                    stepLinearIndex(safeComparePsdIdx, "ArrowLeft", comparePsdSummary.points.length) ?? 0
                  )
                }
                aria-label="Previous spectrum peak"
              >
                ← Prev
              </button>
              <button
                type="button"
                className="chip-btn"
                onClick={() =>
                  setActivePsdIdx(
                    stepLinearIndex(safeComparePsdIdx, "ArrowRight", comparePsdSummary.points.length) ?? 0
                  )
                }
                aria-label="Next spectrum peak"
              >
                Next →
              </button>
            </div>
          )}
        </div>
      )}

      {comparePsdSummary.points.length > 0 && (
        <details className="sub-accordion chart-a11y-details">
          <summary>
            <span>Spectrum peaks &amp; limits (table)</span>
            <span className="sub-accordion-tag">{comparePsdSummary.points.length} pts</span>
          </summary>
          <div className="chart-a11y-table-wrap">
            <table className="psd-table chart-a11y-table">
              <caption className="sr-only">{comparePsdSummary.summaryText}</caption>
              <thead>
                <tr>
                  <th scope="col">Feature</th>
                  <th scope="col" className="num">Freq (Hz)</th>
                  <th scope="col" className="num">Base (%)</th>
                  <th scope="col" className="num">Cur (%)</th>
                  <th scope="col">Active Limit / Shift</th>
                </tr>
              </thead>
              <tbody>
                {comparePsdSummary.points.map((pt, idx) => (
                  <tr
                    key={pt.id}
                    className={idx === safeComparePsdIdx ? "chart-a11y-row-active" : undefined}
                  >
                    <td>
                      <button
                        type="button"
                        className="chart-a11y-point-btn"
                        aria-pressed={idx === safeComparePsdIdx}
                        aria-label={pt.ariaDescription}
                        onClick={() => setActivePsdIdx(idx)}
                      >
                        {pt.label}
                      </button>
                    </td>
                    <td className="num">{pt.freqHz.toFixed(1)}</td>
                    <td className="num">{pt.basePsdPct != null ? `${pt.basePsdPct.toFixed(0)}%` : "—"}</td>
                    <td className="num">{pt.curPsdPct != null ? `${pt.curPsdPct.toFixed(0)}%` : "—"}</td>
                    <td>{pt.limitNote}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </div>
  ) : (
    <div className="hint-line">
      No Klipper PSD curves available for this comparison.
    </div>
  );

  return (
    <div
      className="compare-drawer-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={drawerRef}
        tabIndex={-1}
        className="compare-drawer"
        role="dialog"
        aria-modal="true"
        aria-label="Baseline Trade-Study Comparison"
      >
        <div className="compare-drawer-header">
          <div>
            <div className="compare-drawer-title">Trade-Study Compare</div>
            <div className="compare-drawer-sub">
              <span className="compare-chip-base">{baselineLabel}</span>
              <span className="compare-vs">vs.</span>
              <span className="compare-chip-cur">{curName}</span>
            </div>
          </div>
          <div className="compare-drawer-header-actions">
            {onPinCurrent && (
              <button
                type="button"
                className="btn"
                disabled={!upgradeInputsCurrent}
                onClick={onPinCurrent}
                title="Replace the comparison baseline with the current build"
              >
                Use current build as baseline
              </button>
            )}
            <button
              type="button"
              className={`btn ${copiedMd ? "share-copied" : "primary"}`}
              onClick={handleCopyMarkdown}
            >
              {copiedMd ? "Copied ✓" : "Copy Markdown Trade Study"}
            </button>
            <button
              ref={closeBtnRef}
              type="button"
              className="btn"
              onClick={onClose}
              aria-label="Close comparison drawer"
            >
              ✕
            </button>
          </div>
        </div>

        {appliedPrintNotice}
        <div className="compare-drawer-body">
          {/* Top Decision Verdict: Identical-state prompt OR goal-first delta summary */}
          {isIdentical ? (
            <div className="compare-section compare-verdict-card is-identical" data-compare-state="identical">
              <div className="compare-verdict-head">
                <span className="badge-pill">Identical to Baseline</span>
                <span className="badge-pill info">Goal: {WIZARD_GOAL_LABELS[guidedGoal]}</span>
              </div>
              <div className="compare-verdict-title">
                No changes from {baselineLabel} yet
              </div>
              <p className="compare-verdict-body">
                All {metrics.length} tracked performance &amp; cost metrics and spec parameters
                match identically (0 nominal delta).
              </p>
              <div className="compare-next-edit" data-upgrade-region>
                <div className="compare-next-edit-label">Suggested Next Edit</div>
                <p className="compare-next-edit-text">
                  {nextEditHeadline?.limiterHeadline ?? "Adjust a frame, motion, or hotend setting to compare builds."}
                </p>
                {onApplySpec && currentSpec && nextEditHeadline?.topFixProblem && (
                  <ProblemUpgradeChooser
                    problem={nextEditHeadline.topFixProblem}
                    sim={currentSim}
                    spec={currentSpec}
                    baseline={{ sim: baselineSim, bom: baselineBom, label: baselineLabel }}
                    catalog={catalog}
                    bom={currentBom}
                    goal={guidedGoal}
                    inputsCurrent={upgradeInputsCurrent}
                    onPreviewSpec={onPreviewSpec}
                    onApplySpec={onApplySpec}
                  />
                )}
                <div className="compare-next-edit-actions">
                  <SkippedUpgrades />
                  <button type="button" className="btn" onClick={onClose}>
                    Back to Editor
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="compare-section compare-verdict-card" data-compare-state="changed">
              <div className="compare-verdict-head">
                <span className="badge-pill info">Goal: {WIZARD_GOAL_LABELS[guidedGoal]}</span>
                {!verdict && goalMetric && (
                  <span className="badge-pill">
                    {goalMetric.deltaCls === "better"
                      ? isSmallGoalDelta ? "Small nominal gain" : "Nominal gain"
                      : goalMetric.deltaCls === "worse" ? "Nominal regression" : "No nominal change"}
                  </span>
                )}
              </div>

              {goalMetric && (
                <div className="compare-verdict-title">
                  {goalMetric.label} · pinned baseline {goalMetric.baseText} → current {goalMetric.curText}{" "}
                  <span className={`compare-delta ${verdict ? "" : goalMetric.deltaCls}`}>
                    ({goalMetric.deltaText}
                    {goalPctChange != null && Math.abs(goalPctChange) >= 0.5
                      ? `, ${goalPctChange > 0 ? "+" : ""}${goalPctChange.toFixed(1)}%`
                      : ""}
                    )
                  </span>
                </div>
              )}

              <div className="compare-verdict-meta">
                <div className="compare-verdict-row">
                  <span className="compare-verdict-key">Build cost change</span>
                  <strong className="compare-verdict-val">
                    {formatAddedCost(buildCostUsd(baselineSim, baselineBom), buildCostUsd(currentSim, currentBom))}
                  </strong>
                </div>
                <div className="compare-verdict-row">
                  <span className="compare-verdict-key">Driven by</span>
                  <span className="compare-verdict-val">
                    {specDiffs.length === 0
                      ? "Simulation or filament condition change"
                      : `${specDiffs.length} edit${specDiffs.length > 1 ? "s" : ""}: ${specDiffs
                          .slice(0, 3)
                          .map((d) => `${d.field} (${d.before} → ${d.after})`)
                          .join(" · ")}${specDiffs.length > 3 ? ` +${specDiffs.length - 3} more` : ""}`}
                  </span>
                </div>
                <div className="compare-verdict-row">
                  <span className="compare-verdict-key">Limiting subsystem</span>
                  <span className="compare-verdict-val">
                    {limiterShifted ? (
                      <>
                        <span className="badge-pill warn">Shifted</span>{" "}
                        {baseLimiter} → <strong>{curLimiter}</strong>
                      </>
                    ) : (
                      <>
                        <span className="badge-pill">Unchanged</span> Still{" "}
                        <strong>{curLimiter}</strong>
                      </>
                    )}
                  </span>
                </div>
              </div>

              <CompareEvidence
                goal={guidedGoal}
                study={study}
                verdict={verdict}
                ready={upgradeInputsCurrent}
                progress={jobProgress}
                conditionsOnly={specDiffs.length === 0}
              />
            </div>
          )}

          {pair && <MeasuredUpgrade pair={pair} memory={readingMemory} result={measured}
            onResult={(value) => setAdjustment(value ? { pair, value } : null)}
            fits={{ X: commonFits("x"), Y: commonFits("y") }} />}

          {/* Side-by-side KPI table (identical / unchanged rows collapsed by default) */}
          <div className="compare-section">
            <div className="section-title">
              <span>Performance &amp; Cost Comparison</span>
              <span className="sub-block-tag">
                {isIdentical
                  ? `All ${metrics.length} identical`
                  : `${changedMetrics.length} of ${metrics.length} changed`}
              </span>
            </div>

            {visibleMetricRows.length > 0 ? (
              <div className="compare-table-wrap">
                <table className="compare-table">
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>Baseline</th>
                      <th>Current</th>
                      <th>Nominal Delta</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleMetricRows.map((row) => (
                      <tr
                        key={row.id}
                        className={row.id === primaryMetricId ? "compare-row-goal" : undefined}
                      >
                        <td className="compare-metric-name">
                          {row.label}
                          {row.id === primaryMetricId && (
                            <span className="compare-goal-tag">Goal</span>
                          )}
                        </td>
                        <td className="compare-num muted">{row.baseText}</td>
                        <td className="compare-num strong">{row.curText}</td>
                        <td className={`compare-num compare-delta ${row.deltaCls}`}>
                          {row.deltaText}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="compare-empty-diff">
                {isIdentical
                  ? `${metrics.length} zero-delta rows collapsed while baseline and current match.`
                  : `None of the ${metrics.length} tracked metrics moved past display thresholds.`}
              </div>
            )}

            {unchangedMetrics.length > 0 && (
              <div className="compare-toggle-row">
                <button
                  type="button"
                  className="chip-btn"
                  aria-expanded={showUnchanged}
                  onClick={() => setShowUnchanged((v) => !v)}
                >
                  {showUnchanged
                    ? `Hide ${unchangedMetrics.length} unchanged row${unchangedMetrics.length === 1 ? "" : "s"}`
                    : isIdentical
                      ? `Show all ${metrics.length} identical rows`
                      : `Show ${unchangedMetrics.length} unchanged row${unchangedMetrics.length === 1 ? "" : "s"}`}
                </button>
              </div>
            )}

            {breakEvenBom && (
              <div
                className={`compare-breakeven-callout tone-${breakEvenBom.statusTone}`}
                data-breakeven-bom="present"
              >
                <div className="compare-breakeven-head">
                  <strong>Break-Even BOM Quote</strong>
                  <span className={`badge-pill ${breakEvenBom.statusTone}`}>
                    {breakEvenBom.headline}
                  </span>
                </div>
                <p className="compare-breakeven-detail">{breakEvenBom.detail}</p>
                {breakEvenBom.unpricedItems.length > 0 && (
                  <div className="compare-breakeven-items">
                    Unpriced hardware: {breakEvenBom.unpricedItems.join(", ")}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Dual-PSD Overlay SVG (collapsed by default when identical) */}
          {isIdentical ? (
            <details className="compare-section compare-collapse">
              <summary className="compare-collapse-summary">
                <span>Dual-PSD Resonance Overlay</span>
                <span className="sub-block-tag">Coincident curves</span>
              </summary>
              <div className="compare-collapse-body">
                <div className="compare-psd-tabs" role="group" aria-label="Spectrum axis">
                  <button
                    type="button"
                    className={`psd-axis-btn ${psdAxis === "x" ? "active" : ""}`}
                    aria-pressed={psdAxis === "x"}
                    onClick={() => setPsdAxis("x")}
                  >
                    X Axis{" "}
                    <span className="psd-axis-peak">
                      {xBaseHz.toFixed(0)}→{xCurHz.toFixed(0)} Hz
                    </span>
                  </button>
                  <button
                    type="button"
                    className={`psd-axis-btn ${psdAxis === "y" ? "active" : ""}`}
                    aria-pressed={psdAxis === "y"}
                    onClick={() => setPsdAxis("y")}
                  >
                    Y Axis{" "}
                    <span className="psd-axis-peak">
                      {yBaseHz.toFixed(0)}→{yCurHz.toFixed(0)} Hz
                    </span>
                  </button>
                </div>
                {psdSectionBody}
              </div>
            </details>
          ) : (
            <div className="compare-section">
              <div className="section-title">
                <span>Dual-PSD Resonance Overlay</span>
                <div className="compare-psd-tabs" role="group" aria-label="Spectrum axis">
                  <button
                    type="button"
                    className={`psd-axis-btn ${psdAxis === "x" ? "active" : ""}`}
                    aria-pressed={psdAxis === "x"}
                    onClick={() => setPsdAxis("x")}
                  >
                    X Axis{" "}
                    <span className="psd-axis-peak">
                      {xBaseHz.toFixed(0)}→{xCurHz.toFixed(0)} Hz
                    </span>
                  </button>
                  <button
                    type="button"
                    className={`psd-axis-btn ${psdAxis === "y" ? "active" : ""}`}
                    aria-pressed={psdAxis === "y"}
                    onClick={() => setPsdAxis("y")}
                  >
                    Y Axis{" "}
                    <span className="psd-axis-peak">
                      {yBaseHz.toFixed(0)}→{yCurHz.toFixed(0)} Hz
                    </span>
                  </button>
                </div>
              </div>
              {psdSectionBody}
            </div>
          )}

          {/* Exact Spec Diffs */}
          {!isIdentical && (
            <div className="compare-section">
              <div className="section-title">
                <span>Spec Differences</span>
                <span className="sub-block-tag">
                  {specDiffs.length === 0 ? "Condition change" : `${specDiffs.length} changed`}
                </span>
              </div>
              {specDiffs.length === 0 ? (
                <div className="compare-empty-diff">
                  No structural or hardware spec fields differ (delta reflects filament or
                  simulation condition changes).
                </div>
              ) : (
                <div className="compare-diff-list">
                  {specDiffs.map((d) => (
                    <div key={d.field} className="compare-diff-row">
                      <span className="compare-diff-field">{d.field}</span>
                      <span className="compare-diff-vals">
                        <span className="compare-diff-before">{d.before}</span>
                        <span className="compare-diff-arrow">→</span>
                        <span className="compare-diff-after">{d.after}</span>
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

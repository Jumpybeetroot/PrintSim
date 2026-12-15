import {
  BeltType,
  CatalogResponse,
  GantryHardwareKitItem,
  GantryHardwareKitType,
  PrinterBOMResponse,
  PrinterSpecData,
  SimulationResponse,
  ToolheadPresetItem,
} from "../types";
import { performanceTarget, targetMargin, type UpgradeTargetInputs } from "./upgradeTargets";
import { getBeltDefaults, shaperDisplayName } from "../constants/printerLabels";
import {
  applyGantryHardwareKit,
  FALLBACK_GANTRY_HARDWARE_KITS,
  resolveKitSettings,
} from "./kitPresets";
import { prettifySolverText } from "./displayText";
import { hasUpgradeSuggestion, remainingUpgradeProblems, type SkippedUpgrade } from "./skippedUpgrades";
import { inferAutoXBeamMaterial, isCarbonTubeMaterial } from "./beamMaterials";
import {
  achievableAccelMmS2,
  buildCostPerHz,
  buildCostUsd,
  displayHz,
  formatUsd,
  inertialFlex,
  limitingModeIndex,
  shaperResonanceHz,
} from "./simMetrics";
import { applyToolheadPreset } from "./toolheadPresets";
import { applyHotendPreset, compatibleHotendPresets, hotendMountNote, installedHotendId } from "./hotendPresets";

export type WizardGoal = "accel" | "quality" | "flow" | "stiffness" | "budget";

export const WIZARD_GOAL_LABELS: Record<WizardGoal, string> = {
  accel: "Higher Accel",
  quality: "Less Ringing",
  flow: "Higher Flow",
  stiffness: "Stiffer Frame",
  budget: "Best Value",
};

export type GuidedProblemSeverity = "critical" | "high" | "moderate";

export type GuidedInspectKind = "modal_mode" | "bed_warp" | "toolhead_punch_in";

export interface GuidedFixAction {
  id: string;
  label: string;
  impactHint: string;
  mountNote?: string;
  changeLabel: string;
  /** True for low-cost / free tuning or printed upgrades (boosted when goal === "budget"). */
  lowCost?: boolean;
  apply: (draft: PrinterSpecData) => void;
}

export interface GuidedProblem {
  id: string;
  severity: GuidedProblemSeverity;
  /** Priority score (higher = shown first), already weighted by the user's WizardGoal. */
  priority: number;
  category:
    | "collision"
    | "belt"
    | "frame"
    | "motor"
    | "bracket"
    | "toolhead"
    | "thermal"
    | "bed";
  title: string;
  metric: string;
  why: string;
  /** Guided Wizard step index (1=Frame, 2=Motion, 3=Head, 4=Bed). */
  step: number;
  stepLabel: string;
  fixes: GuidedFixAction[];
  noUpgradeReason?: string;
  inspect?: {
    kind: GuidedInspectKind;
    label: string;
    modeIdx?: number;
  };
}

function cloneSpec(spec: PrinterSpecData): PrinterSpecData {
  return JSON.parse(JSON.stringify(spec)) as PrinterSpecData;
}

/** Convenience helper to produce a mutated copy of PrinterSpecData for a fix. */
export function applyGuidedFix(
  spec: PrinterSpecData,
  fix: GuidedFixAction
): PrinterSpecData {
  const next = cloneSpec(spec);
  fix.apply(next);
  return next;
}

function isPrintedMaterial(mat: string | undefined | null): boolean {
  if (!mat) return true;
  const m = mat.toLowerCase();
  return (
    m.includes("printed") ||
    m.includes("abs") ||
    m.includes("asa") ||
    m.includes("pet") ||
    m.includes("pa12") ||
    m.includes("ppa") ||
    m.includes("pla")
  );
}

type BeltAxis = "X" | "Y" | null;

const GUIDED_BELT_WIDTHS: Partial<Record<BeltType, number>> = {
  gt2_6mm: 6,
  gt2_9mm: 9,
  gt2_10mm: 10,
};

/** Independent-axis printers may inherit the X belt on Y until an axis is edited. */
function editableBelt(draft: PrinterSpecData, axis: BeltAxis) {
  const gantry = draft.gantry;
  if (axis && !gantry.y_belt && (axis === "Y" || gantry.y_drive_kind !== "linear_motor")) {
    gantry.y_belt = { ...gantry.belt };
  }
  return axis === "Y" && gantry.y_belt ? gantry.y_belt : gantry.belt;
}

function setGuidedBelt(
  draft: PrinterSpecData,
  axis: BeltAxis,
  type: BeltType,
  catalog: CatalogResponse | null
) {
  const belt = editableBelt(draft, axis);
  const item = catalog?.belts?.find((entry) => entry.id === type);
  const defaults = getBeltDefaults(type);
  belt.type = type;
  belt.pitch_mm = item?.pitch_mm ?? defaults.pitch_mm;
  belt.core = item?.default_core ?? defaults.core;
  if (item?.max_working_tension_n != null) {
    belt.pretension_n = Math.min(belt.pretension_n, item.max_working_tension_n);
  }
}

function guidedBeltFixes(
  spec: PrinterSpecData,
  axis: BeltAxis,
  currentKit: GantryHardwareKitType,
  bracketTensionLimit: number | undefined,
  catalog: CatalogResponse | null
): GuidedFixAction[] {
  const gantry = spec.gantry;
  const belt = axis === "Y" ? gantry.y_belt ?? gantry.belt : gantry.belt;
  const currentWidth = GUIDED_BELT_WIDTHS[belt.type];
  const fixes: GuidedFixAction[] = [];
  const offersBelt = (type: BeltType) =>
    !catalog?.belts?.length || catalog.belts.some((entry) => entry.id === type);

  if (spec.architecture === "corexy" && currentWidth) {
    const kits = catalog?.gantry_hardware_kits?.length
      ? catalog.gantry_hardware_kits
      : FALLBACK_GANTRY_HARDWARE_KITS;
    // Prefer the installed drive mode and bracket material for goal ranking.
    const preference = (kit: GantryHardwareKitItem) =>
      Number(kit.drive_mode === gantry.drive_mode) * 2 +
      Number(kit.default_bracket_material === (gantry.bracket_material ?? "abs_printed"));
    for (const kit of [...kits].sort((a, b) => preference(b) - preference(a))) {
      const kitId = kit.id as GantryHardwareKitType;
      const settings = resolveKitSettings(kitId, kits);
      if (!settings?.belt_type || !settings.drive_mode) continue;
      if (gantry.drive_mode === "awd" && settings.drive_mode !== "awd") continue;
      // VzBot's 330 gantry is platform-specific. Only suggest its own drive conversion.
      if (currentKit.startsWith("vzbot_") !== kitId.startsWith("vzbot_")) continue;
      const isMonolith = kitId.startsWith("monolith_");
      const beltTypes: BeltType[] = [settings.belt_type];
      // The modeled wide Monolith pulley stack takes both 9 and 10 mm belts.
      if (isMonolith && settings.belt_type === "gt2_9mm") beltTypes.push("gt2_10mm");
      for (const type of beltTypes) {
        const width = GUIDED_BELT_WIDTHS[type];
        if (!width || !offersBelt(type) || width < currentWidth) continue;
        // At the existing belt width, only a drive conversion addresses the belt limiter.
        const addsMotors = gantry.drive_mode === "2wd" && settings.drive_mode === "awd";
        if (width === currentWidth && !addsMotors) continue;
        const label = `${kit.short_name} + ${width} mm 2GT belts`;
        fixes.push({
          id: `fix-gantry-${kitId}-${type}`,
          label,
          changeLabel: label,
          impactHint: kitId === currentKit && settings.drive_mode === gantry.drive_mode
            ? `Keep the current gantry and model ${width} mm belts with matching pulleys.`
            : `Model the ${kit.short_name} rail, pulley and ${settings.drive_mode.toUpperCase()} drive configuration.`,
          apply: (draft) => {
            if (kitId !== currentKit || settings.drive_mode !== draft.gantry.drive_mode) {
              applyGantryHardwareKit(draft, kitId, kits, catalog?.gantry_xy_joints);
            } else {
              draft.gantry.hardware_kit = kitId;
            }
            if (isMonolith && width >= 9 && draft.gantry.motor_shaft_layout === "standard_shaft") {
              draft.gantry.motor_shaft_layout = "long_shaft";
            }
            setGuidedBelt(draft, null, type, catalog);
          },
        });
      }
    }
  } else if (currentWidth) {
    for (const type of ["gt2_9mm", "gt2_10mm"] as const) {
      const width = GUIDED_BELT_WIDTHS[type]!;
      if (width <= currentWidth || !offersBelt(type)) continue;
      const label = `${width} mm 2GT ${axis ? axis + "-axis belt" : "belts"}`;
      fixes.push({
        id: `fix-belt-${width}mm`,
        label,
        changeLabel: label,
        impactHint: "Model a wider belt with matching pulley and idler clearances.",
        lowCost: true,
        apply: (draft) => setGuidedBelt(draft, axis, type, catalog),
      });
    }
  }

  const beltItem = catalog?.belts?.find((entry) => entry.id === belt.type);
  const narrow = belt.type === "gt2_6mm";
  const targetN = Math.min(
    narrow ? 24 : 50,
    beltItem?.max_working_tension_n ?? Infinity,
    bracketTensionLimit ?? Infinity
  );
  if (belt.pretension_n < (narrow ? 22 : 45) && targetN > belt.pretension_n) {
    const label = `Raise ${axis ? axis + "-axis belt" : "belt"} tension to ${targetN} N`;
    fixes.push({
      id: "fix-belt-tension",
      label,
      changeLabel: label,
      impactHint: "Adjust pretension on the installed belt.",
      lowCost: true,
      apply: (draft) => { editableBelt(draft, axis).pretension_n = targetN; },
    });
  }
  return fixes;
}

function usesCpapBlower(tp: ToolheadPresetItem): boolean {
  return Boolean(tp.cpap_blower_id && tp.cpap_blower_id !== "none");
}

/**
 * Ranks meaningfully lighter toolhead presets from the catalog,
 * preferring rail-mount compatibility and a diverse mix of drop-in direct-drive,
 * CPAP direct-drive, and (when appropriate) ultra-light Bowden options.
 */
function pickLighterToolheadPresets(
  spec: PrinterSpecData,
  catalog: CatalogResponse | null,
  goal: WizardGoal
): ToolheadPresetItem[] {
  const presets = catalog?.toolhead_presets ?? [];
  if (presets.length === 0) return [];

  const curMassG = spec.toolhead.total_mass_g;
  const curId = (spec.toolhead.preset_id ?? "").toLowerCase();
  const curName = (spec.toolhead.name ?? "").toLowerCase();
  const curRailMount = spec.gantry.dual_x_rails ? "dual_top_bottom" : spec.gantry.x_rail_mount ?? "front";
  const catalogHotends = new Set(catalog?.hotend_presets?.map((hotend) => hotend.id));

  const lighter = presets.filter(
    (tp) =>
      tp.preset_id.toLowerCase() !== curId &&
      tp.name.toLowerCase() !== curName &&
      tp.compatible_hotend_ids?.some((id) => catalogHotends.has(id)) &&
      tp.total_mass_g <= curMassG - 35
  );
  if (lighter.length === 0) return [];

  const railMatched = lighter.filter(
    (tp) => (tp.offset_datum_rail_mount ?? "front") === curRailMount
  );
  const pool = railMatched.length > 0 ? railMatched : lighter;

  const byMass = (a: ToolheadPresetItem, b: ToolheadPresetItem) =>
    a.total_mass_g - b.total_mass_g;

  const directOnboard = pool
    .filter((tp) => tp.extruder_type !== "bowden" && !usesCpapBlower(tp))
    .sort(byMass);
  const directCpap = pool
    .filter((tp) => tp.extruder_type !== "bowden" && usesCpapBlower(tp))
    .sort(byMass);
  const bowden = pool
    .filter((tp) => tp.extruder_type === "bowden")
    .sort(byMass);

  const picked: ToolheadPresetItem[] = [];
  const addUnique = (tp: ToolheadPresetItem | undefined) => {
    if (!tp) return;
    if (picked.some((p) => p.preset_id === tp.preset_id)) return;
    picked.push(tp);
  };

  if (goal === "budget") {
    const printedOnboard = directOnboard.filter((tp) => isPrintedMaterial(tp.mount_material));
    const printedCpap = directCpap.filter((tp) => isPrintedMaterial(tp.mount_material));
    addUnique(printedOnboard[0] ?? directOnboard[0]);
    addUnique(printedOnboard[1] ?? directOnboard[1]);
    addUnique(printedCpap[0] ?? directCpap[0]);
  } else {
    // 1. Lightest drop-in direct-drive (no CPAP required)
    addUnique(directOnboard[0]);
    // 2. Lightest direct-drive CPAP option
    addUnique(directCpap[0]);
    // 3. Third diverse pick: ultra-light Bowden for accel, or a second direct-drive option
    if (goal === "accel") {
      addUnique(bowden[0] ?? directOnboard[1] ?? directCpap[1]);
    } else {
      addUnique(directOnboard[1] ?? directCpap[1] ?? bowden[0]);
    }
  }

  // Keep the curated options first, then offer the remaining compatible presets.
  const fallbackOrder = [...directOnboard, ...directCpap, ...bowden];
  for (const tp of fallbackOrder) {
    addUnique(tp);
  }

  return picked;
}

function formatToolheadOptionHint(tp: ToolheadPresetItem, curMassG: number): string {
  const massG = Math.round(tp.total_mass_g);
  const savedG = Math.max(1, Math.round(curMassG - tp.total_mass_g));
  const tags: string[] = [
    tp.extruder_type === "bowden" ? "Bowden" : "Direct-drive",
  ];
  if (usesCpapBlower(tp)) tags.push("CPAP");
  tags.push(isPrintedMaterial(tp.mount_material) ? "Printed" : "Metal");
  return `${massG}g (−${savedG}g) · ${tags.join(" · ")}`;
}

function applyGoalPriority(
  basePriority: number,
  category: GuidedProblem["category"],
  goal: WizardGoal,
  hasLowCostFix: boolean
): number {
  if (goal === "accel") {
    if (category === "belt" || category === "motor" || category === "toolhead") {
      return basePriority * 1.25 + 25;
    }
  } else if (goal === "quality") {
    if (category === "frame" || category === "bracket" || category === "bed") {
      return basePriority * 1.25 + 30;
    }
  } else if (goal === "flow") {
    if (category === "thermal") return basePriority * 1.5 + 90;
    if (category === "motor") return basePriority * 1.15 + 10;
  } else if (goal === "stiffness") {
    if (category === "frame" || category === "bracket") {
      return basePriority * 1.3 + 60;
    }
    if (category === "belt") return basePriority * 1.15;
  } else if (goal === "budget") {
    if (hasLowCostFix) return basePriority * 1.35 + 75;
  }
  return basePriority;
}

/**
 * Automatically analyzes the current simulation result and printer spec to produce
 * a ranked, plain-English list of top problems and available upgrades for Guided Mode.
 */
export function buildGuidedProblems(
  sim: SimulationResponse | null,
  spec: PrinterSpecData | null,
  catalog: CatalogResponse | null,
  goal: WizardGoal
): GuidedProblem[] {
  if (!sim || !spec) return [];

  const problems: GuidedProblem[] = [];
  const isCoreXY = spec.architecture === "corexy";
  const isBoxFrame =
    spec.architecture === "corexy" || spec.architecture === "box_cartesian";
  const mod = sim.modal_fea;
  const lim = mod.limiting_modal_summary;
  const limitingIndex = limitingModeIndex(sim);
  const ml = sim.motion_limits;
  const th = sim.thermal;
  const ts = sim.thermal_structural;
  const bedFea = sim.bed_plate_fea;

  const limAxis = lim?.limiting_axis ?? "Y";
  const limAccel = Math.round(
    lim?.max_accel_mm_s2 ??
      ml?.shaper_max_accel_mm_s2 ??
      sim.kinematics.belt_max_accel_mm_s2 ??
      0
  );
  const limFreqHz = Math.round(lim?.effective_freq_hz ?? mod.fundamental_freq_hz ?? 0);
  const shares = lim?.compliance_share_pct ?? mod.accel_bottleneck?.shares_pct;
  const beltShare = Math.round(shares?.belt ?? 0);
  const frameShare = Math.round(shares?.frame ?? 0);
  const bracketShare = Math.round(shares?.bracket ?? 0);
  const motorShare = Math.round(shares?.motor ?? 0);

  // 1. Hardware collision (always top critical)
  if (sim.collision?.has_collision && sim.collision.issues.length > 0) {
    problems.push({
      id: "collision",
      severity: "critical",
      priority: 1000,
      category: "collision",
      title: "Hardware Clearance Collision",
      metric: `${sim.collision.issues.length} issue${sim.collision.issues.length > 1 ? "s" : ""}`,
      why: prettifySolverText(sim.collision.issues[0]),
      step: 1,
      stepLabel: "Adjust Frame →",
      fixes: [],
    });
  }

  // 2. Heat creep risk (critical thermal failure)
  if (th.heat_creep_risk) {
    const fixes: GuidedFixAction[] = [];
    if (spec.toolhead.hotend.heatsink_thermal_resistance_k_w > 1.8) {
      fixes.push({
        id: "fix-hotend-heatsink",
        label: "Improve Hotend Heatsink Cooling",
        impactHint: "Stronger cold-end cooling lowers cold-side temperature",
        changeLabel: "Quick Fix: Improved Hotend Heatsink Cooling",
        lowCost: true,
        apply: (d) => {
          d.toolhead.hotend.heatsink_thermal_resistance_k_w = Number(
            Math.max(1.5, d.toolhead.hotend.heatsink_thermal_resistance_k_w * 0.72).toFixed(2)
          );
        },
      });
    }
    problems.push({
      id: "heat_creep",
      severity: "critical",
      priority: 140,
      category: "thermal",
      title: "Heat Creep Risk",
      metric: `Cold side ${Math.round(th.cold_side_temp_c)}°C (Tg ${Math.round(th.glass_transition_c)}°C)`,
      why: `Cold-side temperature approaches ${th.filament_name} softening temperature, which can cause mid-print jams and clogs.`,
      step: 3,
      stepLabel: "Adjust Toolhead →",
      fixes,
    });
  }

  // 3. Printed brackets / X-beam softening in hot chamber (Tg warning)
  if (ts?.bracket_tg_warning || ts?.x_beam_tg_warning) {
    const fixes: GuidedFixAction[] = [];
    if (ts.bracket_tg_warning && isPrintedMaterial(spec.gantry.bracket_material)) {
      fixes.push({
        id: "fix-brackets-cnc",
        label: "Upgrade Gantry Brackets to CNC 6061",
        impactHint: "Eliminates chamber softening & boosts gantry stiffness",
        changeLabel: "Quick Fix: Gantry Brackets → CNC Aluminum 6061",
        apply: (d) => {
          d.gantry.bracket_material = "aluminum_6061_t6";
        },
      });
      if (spec.gantry.bracket_material !== "ppa_cf_printed") {
        fixes.push({
          id: "fix-brackets-ppacf",
          label: "Print Brackets in PPA-CF",
          impactHint: "High-temp engineering filament resists chamber heat",
          changeLabel: "Quick Fix: Gantry Brackets → PPA-CF",
          lowCost: true,
          apply: (d) => {
            d.gantry.bracket_material = "ppa_cf_printed";
          },
        });
      }
    }
    if (ts.x_beam_tg_warning) {
      fixes.push({
        id: "fix-xbeam-alu",
        label: "Switch X-Beam to Aluminum 2020",
        impactHint: "No glass-transition softening at high chamber temps",
        changeLabel: "Quick Fix: X-Beam → 2020 Aluminum",
        lowCost: true,
        apply: (d) => {
          d.gantry.x_beam_profile = "extrusion_2020";
          d.gantry.x_beam_material = "aluminum_6061_t6";
        },
      });
    }
    problems.push({
      id: "chamber_tg_softening",
      severity: "critical",
      priority: 130,
      category: "bracket",
      title: "Chamber Heat Softening Parts",
      metric: `${Math.round(ts.chamber_temp_c)}°C chamber · ${Math.round(ts.bracket_modulus_retention_pct)}% stiffness`,
      why: `At ${Math.round(ts.chamber_temp_c)}°C chamber temp, polymer gantry parts lose stiffness and creep under belt tension.`,
      step: 2,
      stepLabel: "Adjust Motion →",
      fixes,
    });
  }

  // 4. Belt stretch limiting shaper / acceleration
  const beltCause = lim?.top_overall_causes?.find((c) => c.category === "belt");
  const independentBelts = spec.architecture === "cartesian_bedslinger" || spec.architecture === "box_cartesian";
  const beltAxis = independentBelts ? limAxis : null;
  const limitingDrive = beltAxis === "X" ? spec.gantry.x_drive_kind : beltAxis === "Y" ? spec.gantry.y_drive_kind : "belt";
  if (limitingDrive !== "linear_motor" && (beltShare >= 30 || (beltCause && beltCause.share_pct >= 25))) {
    const effShare = Math.max(beltShare, Math.round(beltCause?.share_pct ?? 0));
    const belt = beltAxis === "Y" ? spec.gantry.y_belt ?? spec.gantry.belt : spec.gantry.belt;
    const requestedKit = spec.gantry.hardware_kit ?? "auto";
    const currentKit = requestedKit === "auto"
      ? (sim.geometry?.gantry_brackets?.hardware_kit as GantryHardwareKitType | undefined) ?? "auto"
      : requestedKit;
    const fixes = guidedBeltFixes(
      spec, beltAxis, currentKit, sim.geometry?.gantry_brackets?.creep_tension_limit_n, catalog
    );
    const sev: GuidedProblemSeverity = effShare >= 48 || limFreqHz < 45 ? "high" : "moderate";
    problems.push({
      id: "belt_stretch",
      severity: sev,
      priority: 65 + effShare * 0.7 + (limFreqHz < 50 ? 15 : 0),
      category: "belt",
      title: `Belt Stretch Limiting ${limAxis}-Axis`,
      metric: `${effShare}% of limit · ${limFreqHz} Hz`,
      why: `Your ${belt.type.replace("_", " ").toUpperCase()} belt path drives ${effShare}% of ${limAxis}-axis compliance, capping safe accel at ${limAccel.toLocaleString()} mm/s².`,
      step: 2,
      stepLabel: "Adjust Motion →",
      fixes,
      inspect:
        limitingIndex >= 0
          ? {
              kind: "modal_mode",
              label: "Animate Mode",
              modeIdx: limitingIndex,
            }
          : undefined,
    });
  }

  // 5. Frame & structural resonance flex
  const structCause = lim?.top_overall_causes?.find((c) => c.category === "structural");
  const staticFlexUm = sim.static_fea.combined_max_deflection_um;
  const frameIsLimiting =
    frameShare >= 22 ||
    (structCause && structCause.share_pct >= 20) ||
    staticFlexUm > 85;
  if (frameIsLimiting) {
    const effShare = Math.max(frameShare, Math.round(structCause?.share_pct ?? 0));
    const fixes: GuidedFixAction[] = [];

    const { frame } = spec;
    const hasBoltedPanels =
      frame.enclosed_panels && (frame.panel_mounting ?? "bolted_structural") === "bolted_structural";
    if (isBoxFrame) {
      const material = "aluminum_5052_sheet";
      const faces = (["rear", "left", "right", "top"] as const).filter(
        (face) => face !== "top" || frame.top_panel !== false
      );
      const installedSheets = faces.map((face) => {
        const override = frame.panel_overrides?.[face];
        const sideMaterial = face === "left" || face === "right" ? frame.side_panel_material : null;
        return {
          material: override?.material || sideMaterial || frame.panel_material,
          thicknessMm: override?.thickness_mm ?? frame.panel_thickness_mm ?? 3,
        };
      });
      for (const thicknessMm of [3, 4, 5]) {
        const matchesInstalled = hasBoltedPanels && installedSheets.every(
          (sheet) => sheet.material === material && sheet.thicknessMm === thicknessMm
        );
        if (matchesInstalled) continue;
        const label = `${thicknessMm} mm bolted 5052 aluminum panels`;
        fixes.push({
          id: `fix-bolted-panels-${thicknessMm}mm`,
          label,
          impactHint: `Fit ${thicknessMm} mm solid aluminum sheet to the sides, rear and any fitted top to brace the frame against racking.`,
          changeLabel: `Install ${label}`,
          apply: (d) => {
            d.frame.panel_mounting = "bolted_structural";
            d.frame.enclosed_panels = true;
            d.frame.panel_material = material;
            d.frame.panel_thickness_mm = thicknessMm;
            if (d.frame.side_panel_material) d.frame.side_panel_material = null;
            for (const face of faces) delete d.frame.panel_overrides?.[face];
            if (d.frame.top_panel == null) d.frame.top_panel = true;
          },
        });
      }
    }

    if (
      isBoxFrame &&
      (spec.frame.bracing === "none" || spec.frame.bracing === "cast_corner_brackets")
    ) {
      fixes.push({
        id: "fix-corner-braces",
        label: "Add CNC Corner Gussets",
        impactHint: "Stiffens frame joints against racking under high accel",
        changeLabel: "Quick Fix: Bracing → CNC Corner Gussets",
        lowCost: true,
        apply: (d) => {
          d.frame.bracing = "cnc_corner_gussets";
        },
      });
    } else if (
      isBoxFrame &&
      spec.frame.bracing === "cnc_corner_gussets"
    ) {
      fixes.push({
        id: "fix-diag-braces",
        label: "Add Flat-Bar Cross Bracing",
        impactHint: "Major boost to box-frame shear stiffness",
        changeLabel: "Quick Fix: Bracing → Gussets & Flat Bars",
        apply: (d) => {
          d.frame.bracing = "gussets_and_flat_bars";
        },
      });
    }

    if (
      (spec.frame.feet_type ?? "rubber_feet") === "rubber_feet"
    ) {
      fixes.push({
        id: "fix-rigid-feet",
        label: "Switch to Rigid / Bolted Feet",
        impactHint: "Stops whole-printer rocking on soft rubber feet",
        changeLabel: "Quick Fix: Feet → Rigid / Bolted",
        lowCost: true,
        apply: (d) => {
          d.frame.feet_type = "rigid_bolted";
        },
      });
    }

    if (spec.frame.profile === "extrusion_2020") {
      fixes.push({
        id: "fix-frame-3030",
        label: "Upgrade Frame to 3030 Extrusion",
        impactHint: "Over 3× higher bending stiffness than 2020",
        changeLabel: "Quick Fix: Frame Profile → 3030 Extrusion",
        apply: (d) => {
          d.frame.profile = "extrusion_3030";
          if (d.frame.upright_profile === "extrusion_3030") {
            d.frame.upright_profile = null;
          }
        },
      });
    }

    const sev: GuidedProblemSeverity =
      effShare >= 40 || staticFlexUm > 140 ? "high" : "moderate";
    problems.push({
      id: "frame_flex",
      severity: sev,
      priority: 58 + effShare * 0.75 + (staticFlexUm > 100 ? 12 : 0),
      category: "frame",
      title: "Frame & Structure Flexing",
      metric:
        effShare >= 15
          ? `${effShare}% of limit · ${Math.round(staticFlexUm)} µm flex`
          : `${Math.round(staticFlexUm)} µm static flex`,
      why:
        isBoxFrame && !hasBoltedPanels
          ? `The frame flexes ${Math.round(staticFlexUm)} µm under load. Bolted aluminum panels or corner bracing can reduce that flex.`
          : `Structural flex accounts for ${effShare}% of your ${limAxis}-axis limit (${limFreqHz} Hz), softening corners at high acceleration.`,
      step: 1,
      stepLabel: "Adjust Frame →",
      fixes,
      inspect:
        limitingIndex >= 0
          ? {
              kind: "modal_mode",
              label: "Animate Mode",
              modeIdx: limitingIndex,
            }
          : undefined,
    });
  }

  // 6. Gantry bracket / mount compliance
  if (
    bracketShare >= 18 ||
    (isPrintedMaterial(spec.gantry.bracket_material) && bracketShare >= 12)
  ) {
    const fixes: GuidedFixAction[] = [];
    if (isPrintedMaterial(spec.gantry.bracket_material)) {
      fixes.push({
        id: "fix-bracket-cnc-6061",
        label: "Upgrade to CNC Aluminum Mounts",
        impactHint: "Cuts bracket flex & pulley tilt under high belt tension",
        changeLabel: "Quick Fix: Gantry Mounts → CNC Aluminum 6061",
        apply: (d) => {
          d.gantry.bracket_material = "aluminum_6061_t6";
        },
      });
      if (spec.gantry.bracket_material === "abs_printed") {
        fixes.push({
          id: "fix-bracket-petcf",
          label: "Print Mounts in PET-CF15",
          impactHint: "~2.5× stiffer than ABS with minimal cost",
          changeLabel: "Quick Fix: Gantry Mounts → PET-CF15",
          lowCost: true,
          apply: (d) => {
            d.gantry.bracket_material = "pet_cf_printed";
          },
        });
      }
    }
    if (isPrintedMaterial(spec.toolhead.mount_material)) {
      fixes.push({
        id: "fix-th-mount-cnc",
        label: "Increase Toolhead Stiffness",
        impactHint: "Stiffer toolhead mount & body reduces nozzle whip on direction changes",
        changeLabel: "Quick Fix: Toolhead Stiffness → CNC Aluminum Mount",
        apply: (d) => {
          d.toolhead.mount_material = "aluminum_6061_t6";
          d.toolhead.carriage_mount_material = "aluminum_6061_t6";
        },
      });
    }

    if (fixes.length > 0) {
      problems.push({
        id: "bracket_compliance",
        severity: bracketShare >= 30 ? "high" : "moderate",
        priority: 52 + bracketShare * 0.85,
        category: "bracket",
        title: "Toolhead & Gantry Mount Stiffness",
        metric: `${bracketShare}% of ${limAxis}-axis limit`,
        why: `Compliant gantry brackets and toolhead mounts let pulleys and the nozzle deflect during rapid reversals, lowering input-shaper frequency.`,
        step: 2,
        stepLabel: "Adjust Motion →",
        fixes,
        inspect: {
          kind: "toolhead_punch_in",
          label: "Zoom Toolhead",
        },
      });
    }
  }

  // 7. Heavy toolhead / moving mass limiting X/Y resonance
  const xMassG = Math.round(sim.geometry.mass_summary.x_moving_mass_g);
  const thMassG = Math.round(spec.toolhead.total_mass_g);
  if (
    thMassG >= 360 ||
    (xMassG >= 550 && !isCarbonTubeMaterial(spec.gantry.x_beam_material))
  ) {
    const fixes: GuidedFixAction[] = [];
    if (thMassG >= 300) {
      const lighterToolheads = pickLighterToolheadPresets(spec, catalog, goal);
      for (const tp of lighterToolheads) {
        fixes.push({
          id: `fix-toolhead-${tp.preset_id}`,
          label: `Switch to ${tp.name}`,
          impactHint: formatToolheadOptionHint(tp, thMassG),
          changeLabel: `Quick Fix: Toolhead → ${tp.name}`,
          lowCost: isPrintedMaterial(tp.mount_material) && !usesCpapBlower(tp),
          apply: (d) => applyToolheadPreset(d, tp, catalog),
        });
      }
    }
    if (
      isCoreXY &&
      !isCarbonTubeMaterial(spec.gantry.x_beam_material) &&
      !ts?.x_beam_tg_warning
    ) {
      const cfBeam = catalog?.profiles?.find((p) => p.id.includes("cf_"));
      if (cfBeam) {
        fixes.push({
          id: `fix-cf-xbeam-${cfBeam.id}`,
          label: "Switch to Carbon Fiber X-Beam",
          impactHint: "Cuts Y-axis moving mass & boosts Y resonance",
          changeLabel: `Quick Fix: X-Beam → ${cfBeam.name}`,
          apply: (d) => {
            d.gantry.x_beam_profile = cfBeam.id;
            d.gantry.x_beam_material =
              inferAutoXBeamMaterial(cfBeam.id, d.gantry.x_beam_material) ??
              d.gantry.x_beam_material;
          },
        });
      }
    }

    if (fixes.length > 0) {
      problems.push({
        id: "heavy_toolhead",
        severity: thMassG >= 480 ? "high" : "moderate",
        priority: 48 + Math.min(35, (thMassG - 280) * 0.1),
        category: "toolhead",
        title: "Heavy Toolhead Limiting Resonance",
        metric: `${thMassG}g toolhead · ${xMassG}g X-axis`,
        why: `Your ${thMassG}g toolhead adds moving mass to the gantry. Switching to a lighter toolhead raises resonant frequency across belts, motors, and frame at the same time (f ∝ 1/√m).`,
        step: 3,
        stepLabel: "Compare Toolheads →",
        fixes,
        inspect: {
          kind: "toolhead_punch_in",
          label: "Zoom Toolhead",
        },
      });
    }
  }

  // 8. Hotend volumetric flow limiting print speed
  const flowSpeed = Math.round(th.max_linear_speed_02x04_mm_s);
  const flowIsLimiting = Number.isFinite(th.max_volumetric_flow_mm3_s) && (
    goal === "flow" ||
    th.max_volumetric_flow_mm3_s < 24 ||
    (ml?.speed_limiting_factor === "hotend_flow" && th.max_volumetric_flow_mm3_s < 30)
  );
  if (th.target_exceeds_hotend_rating || th.target_temp_reachable === false || flowIsLimiting) {
    const installed = installedHotendId(spec, catalog);
    const fixes: GuidedFixAction[] = compatibleHotendPresets(spec, catalog)
      .filter((hp) => hp.id !== installed && hp.max_temp_c >= th.target_temp_c)
      .map((hp): GuidedFixAction => {
        const label = hp.short_name || hp.name;
        const mountNote = hotendMountNote(spec, hp, catalog);
        return {
          id: `fix-hotend-${hp.id}`,
          label,
          mountNote,
          impactHint: [mountNote, `Preview ${label} with ${th.filament_name} at ${th.target_temp_c}°C.`].filter(Boolean).join(" "),
          changeLabel: `Hotend → ${label}`,
          apply: (draft) => applyHotendPreset(draft, hp, catalog),
        };
      });
    const noUpgradeReason = fixes.length
      ? undefined
      : `No compatible hotend replacement is listed for ${spec.toolhead.name} at ${th.target_temp_c}°C.`;
    if (th.target_exceeds_hotend_rating) {
      problems.push({
        id: "hotend_temperature_rating",
        severity: "critical",
        priority: 95,
        category: "thermal",
        title: "Hotend Temperature Rating Exceeded",
        metric: `${th.target_temp_c}°C target · ${th.hotend_max_temp_c}°C rating`,
        why: `Printing ${th.filament_name} at the requested temperature exceeds the installed hotend's rating. Select a filament with a lower printing temperature or a hotend rated for this target.`,
        step: 3,
        stepLabel: "View Hotends →",
        fixes,
        noUpgradeReason,
      });
    } else if (th.target_temp_reachable === false) {
      problems.push({
        id: "hotend_target_unreachable",
        severity: "critical",
        priority: 95,
        category: "thermal",
        title: "Hotend Cannot Reach Printing Temperature",
        metric: `${th.target_temp_c}°C target · ${spec.toolhead.hotend.heater_power_w} W heater`,
        why: `The installed hotend loses ${th.steady_heat_loss_w.toFixed(1)} W at the target temperature for ${th.filament_name}.`,
        step: 3,
        stepLabel: "View Hotends →",
        fixes,
        noUpgradeReason,
      });
    } else {
      problems.push({
        id: "hotend_flow_limit",
        severity: th.max_volumetric_flow_mm3_s < 16 ? "high" : "moderate",
        priority:
          th.max_volumetric_flow_mm3_s < 16
            ? 72
            : th.max_volumetric_flow_mm3_s < 22
              ? 56
              : 42,
        category: "thermal",
        title: "Hotend Flow Capacity",
        metric: `${th.max_volumetric_flow_mm3_s.toFixed(1)} mm³/s (${flowSpeed} mm/s)`,
        why: `The installed hotend can extrude ${th.filament_name} at ${flowSpeed} mm/s with a 0.2 mm layer and 0.4 mm line width.`,
        step: 3,
        stepLabel: "View Hotends →",
        fixes,
        noUpgradeReason,
      });
    }
  }

  // 9. Select the drive responsible for the reported limit before proposing hardware edits.
  if (ml) {
    const speedExceeded = ml.configured_max_velocity_mm_s > ml.motor_max_velocity_mm_s + 0.5;
    const accelLimited = ml.accel_limiting_factor === "motor";
    const speedLimited = speedExceeded || (!accelLimited && ml.speed_limiting_factor !== "hotend_flow");
    if (speedLimited || accelLimited || motorShare >= 22) {
      const kin = sim.kinematics;
      const independent = spec.architecture === "cartesian_bedslinger" || spec.architecture === "box_cartesian";
      const accelAxis = (kin.motor_max_accel_y_mm_s2 ?? Infinity) < (kin.motor_max_accel_x_mm_s2 ?? Infinity) ? "Y" : "X";
      const axis = independent ? (speedLimited ? kin.motor_velocity_limit_axis : accelLimited ? accelAxis : limAxis) : null;
      const axisLabel = axis ? `${axis}-axis` : "XY";
      const travelSource = kin.motor_velocity_limit_source ?? ml.motor_velocity_limit_source ?? ml.speed_limiting_factor;
      const stalled = speedLimited && travelSource === "linear_motor_thrust";
      const linear = speedLimited
        ? travelSource === "linear_motor_rating" || stalled
        : independent && (axis === "Y" ? spec.gantry.y_drive_kind : spec.gantry.x_drive_kind) === "linear_motor";
      const fixes: GuidedFixAction[] = [];
      const ceiling = speedLimited ? ml.motor_max_velocity_mm_s : ml.motor_max_accel_mm_s2;
      let title: string, metric: string, why: string;
      if (linear) {
        const unit = speedLimited ? "mm/s" : "mm/s²";
        title = speedLimited ? "Linear Motor Travel Speed" : "Linear Motor Thrust Limit";
        metric = `${axisLabel} · ${Math.round(ceiling).toLocaleString()} ${unit}`;
        why = speedLimited
          ? `The installed ${axisLabel} linear drive can sustain travel up to ${Math.round(ceiling)} mm/s.`
          : `Available mover thrust limits ${axisLabel} acceleration to ${Math.round(ceiling).toLocaleString()} mm/s².`;
        if (stalled) {
          title = "Linear Motor Cannot Sustain Travel";
          why = `The ${axisLabel} mover lacks the thrust needed to sustain motion. Check guideway drag, moving mass, and the mover's thrust ratings.`;
        }
        const setting = speedLimited ? "max_velocity_mm_s" : "max_accel_mm_s2";
        const safe = Math.floor(ceiling);
        if ((speedLimited || accelLimited) && safe > 0 && spec.kinematics[setting] > safe) {
          const label = `Set ${speedLimited ? "travel speed" : "acceleration"} to ${safe.toLocaleString()} ${unit}`;
          fixes.push({
            id: `fix-linear-${setting}`, label, changeLabel: label,
            impactHint: `Keep commanded motion within the ${axisLabel} drive limit`,
            lowCost: true,
            apply: (d) => { d.kinematics[setting] = safe; },
          });
        }
      } else {
        const yMotor = axis === "Y";
        const stepper = (yMotor && spec.kinematics.y_stepper) || spec.kinematics.xy_stepper;
        const editStepper = (d: PrinterSpecData) => {
          if (!yMotor) return d.kinematics.xy_stepper;
          return (d.kinematics.y_stepper ??= { ...d.kinematics.xy_stepper });
        };
        const busV = stepper.supply_voltage_v;
        title = speedLimited ? "Motor Voltage Speed Ceiling" : "Motor Torque Limiting Acceleration";
        metric = `${axisLabel} · ${busV}V`;
        why = speedLimited
          ? `At ${busV}V, the ${axisLabel} stepper limits travel speed to ${Math.round(ml.motor_max_velocity_mm_s)} mm/s.`
          : `The ${axisLabel} stepper limits acceleration to ${Math.round(ml.motor_max_accel_mm_s2).toLocaleString()} mm/s².`;
        if ((speedLimited || accelLimited) && busV < 48) {
          fixes.push({
            id: `fix-bus-48v-${axisLabel}`,
            label: `Upgrade ${axisLabel} Motor Bus to 48V`,
            impactHint: "More bus voltage supports higher stepper torque at speed",
            changeLabel: `Quick Fix: ${axisLabel} Stepper Bus → 48V`,
            apply: (d) => { editStepper(d).supply_voltage_v = 48; },
          });
        }
        const ratedA = stepper.rated_current_a;
        const runA = stepper.run_current_a ?? 1.0;
        if (!speedLimited && runA < ratedA * 0.78) {
          const nextA = Number(Math.min(ratedA * 0.85, runA + 0.4).toFixed(1));
          fixes.push({
            id: `fix-motor-current-${axisLabel}`,
            label: `Raise ${axisLabel} Run Current to ${nextA}A`,
            impactHint: "Adds torque headroom within the motor rating",
            changeLabel: `Quick Fix: ${axisLabel} Run Current → ${nextA}A`,
            lowCost: true,
            apply: (d) => { editStepper(d).run_current_a = nextA; },
          });
        }
      }
      if (!speedLimited && !accelLimited) {
        title = "Motor Compliance Limits Resonance";
        metric = `${motorShare}% of ${limAxis}-axis compliance`;
        why = `The motor contributes ${motorShare}% of the modeled drive compliance in the limiting mode.`;
      }
      if (linear || fixes.length > 0) {
        problems.push({
          id: "motor_ceiling", severity: stalled ? "critical" : accelLimited ? "high" : "moderate",
          priority: stalled ? 95 : accelLimited ? 78 : 54, category: "motor",
          title, metric, why, step: 2, stepLabel: "Adjust Motion →", fixes,
        });
      }
    }
  }

  // 10. Bed thermal warp / first-layer risk
  if (
    bedFea &&
    (bedFea.first_layer_risk === "critical" ||
      bedFea.first_layer_risk === "high" ||
      bedFea.total_flatness_error_um >= 120)
  ) {
    const fixes: GuidedFixAction[] = [];
    if (spec.bed.plate_thickness_mm < 8) {
      fixes.push({
        id: "fix-bed-8mm",
        label: "Upgrade to 8mm Cast Bed Plate",
        impactHint: "Cuts thermal bow and gravity sag for flatter first layers",
        changeLabel: "Quick Fix: Bed Plate → 8mm",
        apply: (d) => {
          d.bed.plate_thickness_mm = 8;
        },
      });
    } else if (spec.bed.plate_thickness_mm < 10) {
      fixes.push({
        id: "fix-bed-10mm",
        label: "Upgrade to 10mm Cast Bed Plate",
        impactHint: "Extra thermal mass and stiffness against taco warping",
        changeLabel: "Quick Fix: Bed Plate → 10mm",
        apply: (d) => {
          d.bed.plate_thickness_mm = 10;
        },
      });
    }
    if (spec.bed.mount_type === "rigid_4pt") {
      fixes.push({
        id: "fix-bed-kinematic",
        label: "Switch to Kinematic Bed Mounts",
        impactHint: "Lets bed expand freely without taco buckling",
        changeLabel: "Quick Fix: Bed Mount → Kinematic 3-Point",
        lowCost: true,
        apply: (d) => {
          d.bed.mount_type = "kinematic_3pt";
        },
      });
    }

    problems.push({
      id: "bed_flatness",
      severity:
        bedFea.first_layer_risk === "critical" || bedFea.first_layer_risk === "high"
          ? "high"
          : "moderate",
      priority: bedFea.first_layer_risk === "critical" ? 88 : 50,
      category: "bed",
      title: "Bed Thermal Warp & Flatness",
      metric: `${Math.round(bedFea.total_flatness_error_um)} µm error · ${bedFea.first_layer_risk} risk`,
      why:
        bedFea.taco_buckling_um > 30
          ? `Thermal expansion against rigid mounts creates ${Math.round(bedFea.taco_buckling_um)} µm of taco bowing at printing temp.`
          : `Bed flatness deviates by ${Math.round(bedFea.total_flatness_error_um)} µm across the plate, risking inconsistent first layers.`,
      step: 4,
      stepLabel: "Adjust Bed & Z →",
      fixes,
      inspect: {
        kind: "bed_warp",
        label: "View Bed Warp",
      },
    });
  }

  // Apply goal weighting & sort (critical always stays on top)
  return problems
    .map((p) => {
      const hasLowCost = p.fixes.some((f) => f.lowCost);
      const fixes =
        goal === "budget" && hasLowCost
          ? [...p.fixes].sort((a, b) => Number(Boolean(b.lowCost)) - Number(Boolean(a.lowCost)))
          : p.fixes;
      const priority =
        p.severity === "critical"
          ? p.priority + 500
          : applyGoalPriority(p.priority, p.category, goal, hasLowCost);
      return {
        ...p,
        fixes,
        priority,
      };
    })
    .sort((a, b) => b.priority - a.priority);
}

export interface GuidedGoalHeadline {
  goal: WizardGoal;
  goalLabel: string;
  /** Plain-English active limiting constraint for the selected goal. */
  limiterHeadline: string;
  /** Concise supporting physics detail for why this constraint dominates. */
  limiterDetail: string;
  /** Short badge text summarizing the active limiter. */
  limiterTag: string;
  limiterTone: "bad" | "warn" | "info" | "ok";
  targetCheck?: { text: string; meets: boolean | null };
  nextCheck: string;
  /** Highest-priority ranked problem for this goal (if any). */
  topProblem: GuidedProblem | null;
  /** Highest-ranked upgrade suggestion, including an explanation when no part fits. */
  topFixProblem: GuidedProblem | null;
  /** Ranked problems already computed for this goal. */
  problems: GuidedProblem[];
}

/**
 * Builds the above-the-fold Guided Mode headline: the active limiting constraint for the
 * user's selected goal and the problem whose upgrades can be explored.
 */
export function buildGuidedGoalHeadline(
  sim: SimulationResponse | null,
  spec: PrinterSpecData | null,
  catalog: CatalogResponse | null,
  goal: WizardGoal,
  bom: PrinterBOMResponse | null = null,
  skipped: SkippedUpgrade[] = [],
  targets?: UpgradeTargetInputs
): GuidedGoalHeadline | null {
  if (!sim || !spec) return null;

  const problems = buildGuidedProblems(sim, spec, catalog, goal);
  const topProblem = problems[0] ?? null;
  const critical = topProblem?.severity === "critical";
  const topFixProblem = remainingUpgradeProblems(problems, skipped)
    .find((p) => (!critical || p.id === topProblem.id) && hasUpgradeSuggestion(p)) ?? null;

  const mod = sim.modal_fea;
  const lim = mod.limiting_modal_summary;
  const ml = sim.motion_limits;
  const th = sim.thermal;
  const fea = sim.static_fea;
  const kin = sim.kinematics;

  const limAxis: "X" | "Y" =
    lim?.limiting_axis ??
    mod.accel_bottleneck?.limiting_axis ??
    (mod.shaper_x && mod.shaper_y
      ? mod.shaper_x.max_accel_mm_s2 <= mod.shaper_y.max_accel_mm_s2
        ? "X"
        : "Y"
      : "Y");
  const otherAxis: "X" | "Y" = limAxis === "X" ? "Y" : "X";
  const limShaper = limAxis === "X" ? mod.shaper_x : mod.shaper_y;
  const otherShaper = otherAxis === "X" ? mod.shaper_x : mod.shaper_y;
  const limShaperName = shaperDisplayName(
    lim?.recommended_shaper ?? limShaper?.recommended_shaper ?? "ZV"
  );
  const limEffHz = shaperResonanceHz(sim);
  const otherEffHz = otherShaper?.effective_freq_hz ?? null;
  const achievableAccel = achievableAccelMmS2(sim);
  const accelLimFactor = ml?.accel_limiting_factor ?? "shaper";
  const { axis: flexAxis, um: flexUm } = inertialFlex(sim);
  const curCost = buildCostUsd(sim, bom);

  const shares = lim?.compliance_share_pct ?? mod.accel_bottleneck?.shares_pct;
  const topShareEntry = shares
    ? (
        [
          ["belt", Math.round(shares.belt ?? 0)],
          ["frame", Math.round(shares.frame ?? 0)],
          ["bracket", Math.round(shares.bracket ?? 0)],
          ["motor", Math.round(shares.motor ?? 0)],
        ] as Array<[string, number]>
      ).sort((a, b) => b[1] - a[1])[0]
    : null;
  const sharePhrase =
    topShareEntry && topShareEntry[1] >= 20
      ? `${topShareEntry[1]}% ${topShareEntry[0]} compliance`
      : null;

  const goalLabel = WIZARD_GOAL_LABELS[goal];
  let limiterHeadline = "";
  let limiterDetail = "";
  let limiterTag = "";
  let limiterTone: GuidedGoalHeadline["limiterTone"] = "warn";

  // A target describes one capability. Never use a passing margin to mask a critical issue.
  const target = targets && !critical && (goal === "flow" || goal === "accel")
    ? performanceTarget(targets, goal === "flow") : null;
  const margin = target && targetMargin(sim, target);
  const targetCheck = target && margin ? {
    text: `${target.goal === "flow" ? "Required flow" : "Target"} ${target.text} · ${margin.text}`,
    meets: margin.meets,
  } : undefined;
  let nextCheck = "";

  // Critical collision always takes precedence regardless of goal
  if (topProblem?.id === "collision") {
    limiterHeadline = "Hardware clearance collision blocks this build";
    limiterDetail = topProblem.why;
    limiterTag = "Collision";
    limiterTone = "bad";
  } else if (critical && !(goal === "flow" && ["hotend_temperature_rating", "hotend_target_unreachable", "heat_creep"].includes(topProblem.id))) {
    limiterHeadline = topProblem.title;
    limiterDetail = `${topProblem.metric}. ${topProblem.why}`;
    limiterTag = "Critical";
    limiterTone = "bad";
  } else if (goal === "flow") {
    if (th.target_exceeds_hotend_rating) {
      limiterHeadline = `${th.target_temp_c}°C target exceeds the hotend's ${th.hotend_max_temp_c}°C rating`;
      limiterDetail = `The requested ${th.filament_name} operating point has no usable flow.`;
      limiterTag = "Hotend Rating";
      limiterTone = "bad";
    } else if (th.target_temp_reachable === false) {
      limiterHeadline = `Installed hotend cannot reach ${th.target_temp_c}°C target`;
      limiterDetail = `Steady heat loss is ${th.steady_heat_loss_w.toFixed(1)} W with a ${spec.toolhead.hotend.heater_power_w} W heater.`;
      limiterTag = "Heater Limit";
      limiterTone = "bad";
    } else if (th.heat_creep_risk) {
      limiterHeadline = `Heat creep risk limits reliable flow (${Math.round(th.cold_side_temp_c)}°C cold side)`;
      limiterDetail = `Cold-side temperature approaches ${th.filament_name} Tg (${Math.round(th.glass_transition_c)}°C).`;
      limiterTag = "Heat Creep";
      limiterTone = "bad";
    } else {
      const height = Number(targets?.layer_height_mm ?? 0.2);
      const width = Number(targets?.line_width_mm ?? 0.4);
      const flow = th.max_volumetric_flow_mm3_s;
      const flowSpeed = height > 0 && width > 0 ? Math.round(flow / (height * width)) : NaN;
      const validSpeed = Number.isFinite(flowSpeed);
      const capacityKnown = Number.isFinite(flow) && flow >= 0;
      limiterHeadline = capacityKnown
        ? `Modeled hotend flow is ${flow.toFixed(1)} mm³/s${validSpeed ? ` (${flowSpeed} mm/s)` : ""}`
        : "Hotend flow estimate unavailable";
      limiterDetail = validSpeed && capacityKnown
        ? `${th.filament_name} · ${height} mm layer × ${width} mm line${target ? ` at ${targets?.speed_mm_s} mm/s` : ""}.`
        : "Check the material, layer height and line width.";
      const requestedSpeed = Number(targets?.speed_mm_s);
      const configuredSpeed = spec.kinematics.max_velocity_mm_s;
      const motorSpeed = ml?.motor_max_velocity_mm_s;
      if (margin?.meets) {
        nextCheck = configuredSpeed < requestedSpeed
          ? `Flow is sufficient. Your configured speed is only ${configuredSpeed} mm/s.`
          : motorSpeed != null && motorSpeed < requestedSpeed
            ? `Flow is sufficient. Motor travel is limited to ${Math.round(motorSpeed)} mm/s.`
            : "Your hotend meets this flow target. Check motion limits or compare time on a real print.";
      } else if (margin?.meets === false) {
        nextCheck = "Try a lower speed or thinner layers, then compare hotends if needed.";
      } else if (validSpeed && capacityKnown) {
        nextCheck = "Enter a print speed to check whether this hotend can keep up.";
      }
      limiterTag = !capacityKnown ? "Unknown capacity" : margin?.meets ? "Flow target met"
        : margin?.meets === false ? "Flow shortfall" : "Hotend flow";
      limiterTone = margin?.meets ? "ok" : margin?.meets === false ? "warn" : "info";
    }
  } else if (goal === "stiffness") {
    const stiffness = flexAxis === "X" ? fea.toolhead_stiffness_x_n_per_mm
      : flexAxis === "Y" ? fea.toolhead_stiffness_y_n_per_mm : null;
    limiterHeadline = `${flexUm.toFixed(1)} µm of flex under ${flexAxis} acceleration`;
    limiterDetail = `Gravity sag is ${fea.gravity_sag_toolhead_um.toFixed(1)} µm.` +
      (stiffness != null ? ` Toolhead stiffness on ${flexAxis} is ${Math.round(stiffness)} N/mm.` : "");
    nextCheck = "Check the frame joints and beam settings against your build before comparing braces.";
    limiterTag = flexUm > 20 ? "High Flex" : "Stiffness Limit";
    limiterTone = flexUm > 25 ? "bad" : flexUm > 10 ? "warn" : "ok";
  } else if (goal === "quality") {
    limiterHeadline = `${limAxis} resonance at ${displayHz(limEffHz)} Hz sets corner ringing`;
    limiterDetail = `${limShaperName} shaper on ${limAxis}${otherEffHz != null ? ` (vs ${otherAxis} ${displayHz(otherEffHz)} Hz)` : ""} · inertial nozzle flex ${flexUm.toFixed(1)} µm${sharePhrase ? ` · ${sharePhrase}` : ""}.`;
    nextCheck = `Compare the modeled ${limAxis}-axis frequency with a measured resonance test before changing the shaper.`;
    limiterTag = `${limAxis} ${Math.round(limEffHz)} Hz`;
    limiterTone = limEffHz < 45 ? "warn" : "info";
  } else if (goal === "budget") {
    nextCheck = "Start with low-cost adjustments. Check purchase prices before applying an upgrade.";
    const costPerHz = buildCostPerHz(sim, bom);
    if (costPerHz != null && curCost != null) {
      limiterHeadline = `${formatUsd(costPerHz, 2)}/Hz for this build`;
      const divisor = limEffHz < 1 ? "1 Hz (minimum for this ratio)" : `${limEffHz.toFixed(2)} Hz on ${limAxis}`;
      limiterDetail = `${formatUsd(curCost, 2)} in parts ÷ ${divisor}. A lower cost per hertz is better when both builds meet your goal.`;
      limiterTag = `${Math.round(achievableAccel).toLocaleString()} mm/s²`;
      limiterTone = "info";
    } else {
      limiterHeadline = "Cost per hertz unavailable";
      limiterDetail = curCost == null
        ? "Some parts lack prices. Open the bill of materials to find the missing costs."
        : "This build has no usable resonance estimate. Check the simulation warnings.";
      limiterTag = curCost == null ? "Cost Unknown" : "Resonance Unknown";
      limiterTone = "warn";
    }
  } else {
    // Default: goal === "accel"
    const roundedAccel = Math.round(achievableAccel);
    if (accelLimFactor === "motor") {
      const independent =
        spec.architecture === "cartesian_bedslinger" || spec.architecture === "box_cartesian";
      const motorAxis = independent
        ? (kin.motor_max_accel_y_mm_s2 ?? Infinity) < (kin.motor_max_accel_x_mm_s2 ?? Infinity)
          ? "Y"
          : "X"
        : "XY";
      if (roundedAccel <= 0) {
        limiterHeadline = `${motorAxis} drive cannot sustain travel (0 mm/s²)`;
        limiterDetail = `Drive force is below guideway drag, so commanded acceleration is infeasible.`;
        limiterTag = "Drive Stalled";
        limiterTone = "bad";
      } else {
        limiterHeadline = `${motorAxis} motor torque limits acceleration to ${roundedAccel.toLocaleString()} mm/s²`;
        limiterDetail = ml
          ? `Shaper allows ${Math.round(ml.shaper_max_accel_mm_s2).toLocaleString()} mm/s², so motor torque/thrust is the active cap.`
          : `Motor torque caps acceleration below structural resonance.`;
        limiterTag = "Motor-Limited";
        limiterTone = "warn";
      }
    } else if (accelLimFactor === "belt") {
      limiterHeadline = `Belt stiffness limits acceleration to ${roundedAccel.toLocaleString()} mm/s²`;
      limiterDetail = ml
        ? `Belt load caps accel below the ${Math.round(ml.shaper_max_accel_mm_s2).toLocaleString()} mm/s² shaper limit.`
        : `Belt stretch is the active acceleration cap.`;
      limiterTag = "Belt-Limited";
      limiterTone = "bad";
    } else {
      limiterHeadline = `${limAxis} shaper limits acceleration to ${roundedAccel.toLocaleString()} mm/s²`;
      limiterDetail = `Modeled ${limAxis}-axis resonance is ${displayHz(limEffHz)} Hz (${limShaperName})${sharePhrase ? ` with ${sharePhrase}` : ""}.`;
      limiterTag = `${limAxis} Shaper-Limited`;
      limiterTone = roundedAccel < 6500 ? "warn" : "info";
    }
  }

  if (goal === "accel" && !critical) {
    const configured = spec.kinematics.max_accel_mm_s2;
    limiterDetail = `Configured ${configured.toLocaleString()} mm/s². ${limiterDetail}`;
    if (margin?.meets && target) {
      limiterTone = configured < target.value ? "warn" : "ok";
      limiterTag = configured < target.value ? "Configured below target" : "Model meets target";
      nextCheck = configured < target.value
        ? `The model has headroom, but your configuration is ${(target.value - configured).toLocaleString()} mm/s² below target. Check the firmware limit first.`
        : "The modeled acceleration meets your target. Check print time before changing parts.";
    } else {
      if (margin?.meets === false) limiterTone = "warn";
      nextCheck = accelLimFactor === "motor" ? "Check the drive current, voltage and motor model."
        : accelLimFactor === "belt" ? "Check belt width and tension."
        : `Check ${limAxis}-axis vibration and confirm the belt tension and toolhead mass.`;
    }
  }

  return {
    goal,
    goalLabel,
    targetCheck,
    nextCheck,
    limiterHeadline,
    limiterDetail,
    limiterTag,
    limiterTone,
    topProblem,
    topFixProblem: goal === "flow" && !critical && !Number.isFinite(th.max_volumetric_flow_mm3_s)
      ? null : topFixProblem,
    problems,
  };
}

/**
 * Returns the highest severity problem per Guided Wizard step (1..4)
 * so the left-hand stepper pills can show a clean indicator dot.
 */
export function mapStepProblemSeverity(
  problems: GuidedProblem[]
): Record<number, GuidedProblemSeverity> {
  const rank: Record<GuidedProblemSeverity, number> = {
    moderate: 1,
    high: 2,
    critical: 3,
  };
  const out: Record<number, GuidedProblemSeverity> = {};
  for (const p of problems) {
    const prev = out[p.step];
    if (!prev || rank[p.severity] > rank[prev]) {
      out[p.step] = p.severity;
    }
  }
  return out;
}

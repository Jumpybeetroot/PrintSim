import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ApplyPrinterSpec,
  BedMountType,
  BeltRoutingType,
  BeltType,
  BenchSurfaceType,
  BracketMaterialType,
  BracingType,
  CatalogResponse,
  ChamberHeaterType,
  CornerJointType,
  CpapBlowerType,
  ExtruderPresetType,
  ExtrusionFillingType,
  FrameBallastLocationType,
  FrameFeetType,
  FrontBraceType,
  GantryHardwareKitType,
  GantryXYJointType,
  IdlerAxialPreloadType,
  InputShaperType,
  PanelSpacerMode,
  PrinterBOMResponse,
  PrinterSpecData,
  ProfileItem,
  RailBlockType,
  RailPreloadType,
  RailQualityType,
  SimulationResponse,
  SuspensionLineType,
  ToolheadConstructionType,
  ToolheadMountMaterial,
  TopBraceType,
  UmbilicalType,
  XRailMountType,
  YRailMountType,
  ZLeadscrewType,
  ZProbeType,
  ZRailProfileType,
} from "../types";
import { GantryNumberControl } from "./GantryNumberControl";
import { AppliedUpgradeParts } from "./AppliedUpgradeParts";
import { ProblemUpgradeChooser } from "./ProblemUpgradeChooser";
import { SkippedUpgrades, useUpgradePreferences } from "./SkippedUpgrades";
import { GuidedCompareModal } from "./GuidedCompareModal";
import { GuidedWalkthroughModal } from "./GuidedWalkthroughModal";
import type { WalkthroughQuestionId } from "../utils/guidedWalkthrough";
import { hasUpgradeSuggestion, remainingUpgradeProblems } from "../utils/skippedUpgrades";
import type { FixPreviewRunner } from "../utils/fixPreview";
import { StudioMode } from "../utils/studioStorage";
import {
  BRACING_LABELS,
  CHAMBER_HEATER_LABELS,
  CPAP_BLOWER_LABELS,
  FRONT_BRACE_LABELS,
  TOP_BRACE_LABELS,
  Z_DRIVE_LABELS,
} from "../constants/printerLabels";
import {
  GUIDED_BALLAST_LOCATIONS,
  GUIDED_BED_MOUNTS,
  GUIDED_BED_PLATE_MATERIALS,
  GUIDED_BEDSLINGER_SIZE_PRESETS,
  GUIDED_BELT_ROUTINGS,
  GUIDED_BENCH_SURFACES,
  GUIDED_CORNER_JOINTS,
  GUIDED_EXTRUSION_FILLINGS,
  GUIDED_FEET_OPTIONS,
  GUIDED_FRAME_MATERIALS,
  GUIDED_GASKET_MATERIALS,
  GUIDED_IDLER_PRELOADS,
  GUIDED_MOUNT_MATERIALS,
  GUIDED_NOZZLE_MATERIALS,
  GUIDED_PANEL_MATERIALS,
  GUIDED_PANEL_SPACER_MODES,
  GUIDED_RAIL_BLOCKS,
  GUIDED_RAIL_PRELOADS,
  GUIDED_RAIL_QUALITIES,
  GUIDED_RIGID_SPACER_MATERIALS,
  GUIDED_SHAPERS,
  GUIDED_SUSPENSION_LINES,
  GUIDED_TOOLHEAD_CONSTRUCTIONS,
  GUIDED_TRIDENT_SIZE_PRESETS,
  GUIDED_UMBILICAL_TYPES,
  GUIDED_V24_SIZE_PRESETS,
  GUIDED_X_BEAM_MATERIALS,
  GUIDED_X_RAIL_MOUNTS,
  GUIDED_Y_RAIL_MOUNTS,
  GUIDED_Z_DRIVE_MECHANISMS,
  GUIDED_Z_PROBES,
  GUIDED_Z_RAIL_PROFILES,
  isExperimentalGuidedMotor,
  type GuidedFrameSizePreset,
} from "../constants/guidedOptions";
import { clearModelOverrideGroup } from "./ModelOverrideControl";
import {
  applyGantryHardwareKit,
  applyGantryXYJoints,
  syncDriveModeWithHardwareKit,
  syncZArchitectureDefaults,
} from "../utils/kitPresets";
import {
  buildGuidedProblems,
  mapStepProblemSeverity,
  WizardGoal,
} from "../utils/guidedDiagnostics";
import {
  listGuidedCompareCategories,
  summarizeCurrentMachine,
  type GuidedCompareCategoryId,
} from "../utils/guidedComparisons";
import { ModifiedChangesPopover } from "./ModifiedChangesPopover";
import { countChangesByGuidedStep, SpecChangeItem } from "../utils/specDiff";
import { inferAutoXBeamMaterial } from "../utils/beamMaterials";
import { achievableAccelMmS2, buildCostUsd, formatUsd } from "../utils/simMetrics";
import { applyToolheadExtruder, applyToolheadPreset } from "../utils/toolheadPresets";
import {
  applyHotendPreset,
  compatibleHotendPresets,
  hotendMountNote,
  installedHotendId,
  resolveHotendToolheadPreset,
} from "../utils/hotendPresets";

export interface GuidedWizardPanelProps {
  catalog: CatalogResponse | null;
  sim: SimulationResponse | null;
  baselineSim: SimulationResponse | null;
  bom: PrinterBOMResponse | null;
  baselineBom: PrinterBOMResponse | null;
  baselineLabel: string;
  selectedPreset: string;
  onSelectPreset?: (presetId: string) => void;
  filamentId: string;
  onFilamentChange: (id: string) => void;
  spec: PrinterSpecData | null;
  onSpecChange: ApplyPrinterSpec;
  onPreviewSpec?: FixPreviewRunner;
  onOpenBaseMachineChooser: () => void;
  onOpenKlipperImport?: () => void;
  onPinCurrentAsBaseline?: (customLabel?: string) => void;
  onOpenCompareDrawer: () => void;
  onOpenSavedBuilds: () => void;
  upgradeInputsCurrent: boolean;
  onCopyShareLink: () => void;
  shareCopied: boolean;
  onStudioModeChange: (mode: StudioMode) => void;
  loading: boolean;
  step?: number;
  onStepChange?: (step: number) => void;
  goal?: WizardGoal;
  onGoalChange?: (goal: WizardGoal) => void;
  specChanges?: SpecChangeItem[];
  onRevertSpecField?: (path: string, label: string) => void;
  onResetAllToBaseline?: () => void;
  onOpenSettingsSearch?: () => void;
}

const WIZARD_STEPS = [
  { id: 0, short: "1. Start", title: "Your Printer & Goal" },
  { id: 1, short: "2. Frame", title: "Frame & Panels" },
  { id: 2, short: "3. Motion", title: "Motion & Belts" },
  { id: 3, short: "4. Head", title: "Toolhead & Hotend" },
  { id: 4, short: "5. Bed", title: "Bed & Z-Axis" },
  { id: 5, short: "6. Simulate", title: "Simulate & Compare" },
] as const;

const GOAL_OPTIONS: Array<{ id: WizardGoal; label: string; hint: string }> = [
  { id: "accel", label: "Higher Accel", hint: "Push input-shaper safe acceleration" },
  { id: "quality", label: "Less Ringing", hint: "Cleaner corners & higher resonant frequencies" },
  { id: "flow", label: "Higher Flow", hint: "Compare hotend flow for your filament" },
  { id: "stiffness", label: "Stiffer Frame", hint: "Cut gantry & frame flex under load" },
  { id: "budget", label: "Best Value", hint: "Maximize performance per dollar" },
];

const NOZZLE_SIZES = [0.25, 0.4, 0.5, 0.6, 0.8, 1.0];
const BUS_VOLTAGE_PRESETS = [24, 36, 48, 56, 60];
const PULLEY_TEETH_OPTIONS = [16, 20, 24, 32];
const BED_THICKNESS_PRESETS = [6, 8, 10];
const PANEL_THICKNESS_CHOICES = [2, 3, 4, 5, 6, 8];

function cloneSpec(spec: PrinterSpecData): PrinterSpecData {
  return JSON.parse(JSON.stringify(spec)) as PrinterSpecData;
}

function inferProfileOuterDimsMm(profileId: string, profiles: ProfileItem[]): [number, number] {
  const found = profiles.find((p) => p.id === profileId);
  if (found && Number.isFinite(found.width_m) && found.width_m > 0 && Number.isFinite(found.height_m) && found.height_m > 0) {
    return [Math.round(found.width_m * 1000), Math.round(found.height_m * 1000)];
  }
  if (profileId.includes("4040")) return [40, 40];
  if (profileId.includes("3030")) return [30, 30];
  if (profileId.includes("2040")) return [20, 40];
  if (profileId.includes("1515")) return [15, 15];
  return [20, 20];
}

function formatDeltaPct(cur: number, base: number, higherIsBetter: boolean): {
  text: string;
  cls: string;
} {
  if (!Number.isFinite(cur) || !Number.isFinite(base) || Math.abs(base) < 1e-6) {
    return { text: "—", cls: "" };
  }
  const diff = cur - base;
  const pct = (diff / Math.abs(base)) * 100;
  if (Math.abs(pct) < 0.5) return { text: "Same", cls: "" };
  const improved = higherIsBetter ? diff > 0 : diff < 0;
  const sign = pct > 0 ? "+" : "";
  return { text: `${sign}${pct.toFixed(0)}%`, cls: improved ? "ok" : "bad" };
}

function formatCostDelta(cur: number, base: number): { text: string; cls: string } {
  if (!Number.isFinite(cur) || !Number.isFinite(base)) return { text: "—", cls: "" };
  const diff = Math.round(cur - base);
  if (Math.abs(diff) < 2) return { text: "$0", cls: "" };
  return {
    text: `${diff > 0 ? "+" : "-"}$${Math.abs(diff).toLocaleString()}`,
    cls: diff > 0 ? "warn" : "ok",
  };
}

export const GuidedWizardPanel: React.FC<GuidedWizardPanelProps> = ({
  catalog,
  sim,
  baselineSim,
  bom,
  baselineBom,
  baselineLabel,
  selectedPreset,
  onSelectPreset,
  filamentId,
  onFilamentChange,
  spec,
  onSpecChange,
  onPreviewSpec,
  onOpenBaseMachineChooser,
  onOpenKlipperImport,
  onPinCurrentAsBaseline,
  onOpenCompareDrawer,
  onOpenSavedBuilds,
  upgradeInputsCurrent,
  onCopyShareLink,
  shareCopied,
  onStudioModeChange,
  loading,
  step: controlledStep,
  onStepChange,
  goal: controlledGoal,
  onGoalChange,
  specChanges = [],
  onRevertSpecField,
  onResetAllToBaseline,
  onOpenSettingsSearch,
}) => {
  const [localStep, setLocalStep] = useState<number>(0);
  const [localGoal, setLocalGoal] = useState<WizardGoal>("accel");
  const [activeCompare, setActiveCompare] = useState<{
    categoryId: GuidedCompareCategoryId;
    openPrint?: boolean;
  } | null>(null);
  const [walkthrough, setWalkthrough] = useState<{
    open: boolean;
    initialQuestionId: WalkthroughQuestionId;
  }>({ open: false, initialQuestionId: "printer_family" });
  const autoOpenedRef = useRef(false);
  const [chamberExpanded, setChamberExpanded] = useState<boolean>(false);

  const step = controlledStep ?? localStep;
  const setStep = (next: number | ((prev: number) => number)) => {
    const resolved = typeof next === "function" ? next(step) : next;
    if (onStepChange) onStepChange(resolved);
    else setLocalStep(resolved);
  };

  // Auto-open the branching question walkthrough once per browser session on fresh Guided entry.
  useEffect(() => {
    if (autoOpenedRef.current || !catalog || !spec || !sim || step !== 0) return;
    autoOpenedRef.current = true;
    try {
      const key = "printsim_guided_walkthrough_seen_v1";
      if (window.sessionStorage.getItem(key)) return;
      window.sessionStorage.setItem(key, "1");
      setWalkthrough({ open: true, initialQuestionId: "printer_family" });
    } catch {
      // Ignore storage failures in restricted browser environments.
    }
  }, [catalog, spec, sim, step]);

  const questionIdForStep = (stepIdx: number): WalkthroughQuestionId => {
    if (stepIdx === 1) return "frame_profile";
    if (stepIdx === 2) return spec?.architecture === "corexy" ? "gantry_drive" : "belts_and_tension";
    if (stepIdx === 3) return "toolhead_choice";
    if (stepIdx === 4) return "bed_and_z";
    if (stepIdx === 5) return "simulate_next";
    return "printer_family";
  };

  const openWalkthrough = (qId?: WalkthroughQuestionId) => {
    setWalkthrough({ open: true, initialQuestionId: qId ?? questionIdForStep(step) });
  };
  const goal = controlledGoal ?? localGoal;
  const setGoal = (next: WizardGoal) => {
    if (onGoalChange) onGoalChange(next);
    else setLocalGoal(next);
  };

  const guidedProblems = useMemo(
    () => buildGuidedProblems(sim, spec, catalog, goal),
    [sim, spec, catalog, goal]
  );
  const stepSeverity = useMemo(
    () => mapStepProblemSeverity(guidedProblems),
    [guidedProblems]
  );
  const { skipped } = useUpgradePreferences();
  const reviewProblems = useMemo(
    () => remainingUpgradeProblems(guidedProblems, skipped),
    [guidedProblems, skipped]
  );

  const activePresetMeta = useMemo(
    () => catalog?.presets?.find((p) => p.id === selectedPreset) ?? null,
    [catalog, selectedPreset]
  );

  const stepChangeCounts = useMemo(
    () => countChangesByGuidedStep(specChanges),
    [specChanges]
  );

  const compareCategories = useMemo(
    () => (spec ? listGuidedCompareCategories(spec, catalog, goal) : []),
    [spec, catalog, goal]
  );

  const machineSummary = useMemo(
    () => (spec ? summarizeCurrentMachine(spec, catalog) : []),
    [spec, catalog]
  );

  if (!catalog || !spec) {
    return (
      <aside className="sidebar">
        <div className="sidebar-scroll">Loading printer studio…</div>
      </aside>
    );
  }

  const update = (mutator: (draft: PrinterSpecData) => void, changeLabel?: string) => {
    const next = cloneSpec(spec);
    mutator(next);
    onSpecChange(next, changeLabel);
  };

  const isCoreXY = spec.architecture === "corexy";
  const isBoxFrame = spec.architecture === "corexy" || spec.architecture === "box_cartesian";
  const isFlyingGantry = spec.bed.z_drive === "belted_quad_z";

  const profiles = catalog.profiles ?? [];
  const buildVol = spec.kinematics.build_volume_mm ?? [
    spec.frame.width_mm,
    spec.frame.depth_mm,
    spec.frame.height_mm,
  ];
  const bedSize = spec.bed.size_mm ?? [buildVol[0], buildVol[1]];

  const uprightProfileId = spec.frame.upright_profile || spec.frame.profile;
  const [uprightW, uprightD] = inferProfileOuterDimsMm(uprightProfileId, profiles);
  const extraUprightX = Math.max(0, 2 * (uprightW - 20));
  const extraUprightY = Math.max(0, 2 * (uprightD - 20));

  const sizePresets: GuidedFrameSizePreset[] | null = isBoxFrame
    ? (isFlyingGantry ? GUIDED_V24_SIZE_PRESETS : GUIDED_TRIDENT_SIZE_PRESETS).map((p) => ({
        ...p,
        frame: [p.frame[0] + extraUprightX, p.frame[1] + extraUprightY, p.frame[2]] as [
          number,
          number,
          number,
        ],
      }))
    : spec.architecture === "cartesian_bedslinger"
      ? GUIDED_BEDSLINGER_SIZE_PRESETS
      : null;

  const activeSizePresetId = sizePresets
    ? (sizePresets.find(
        (p) =>
          Math.round(spec.frame.width_mm) === p.frame[0] &&
          Math.round(spec.frame.depth_mm) === p.frame[1] &&
          Math.round(spec.frame.height_mm) === p.frame[2] &&
          Math.round(buildVol[0]) === p.build[0] &&
          Math.round(buildVol[1]) === p.build[1]
      )?.id ?? null)
    : null;

  const panelMounting: "none" | "clip_enclosure" | "bolted_structural" = !spec.frame.enclosed_panels
    ? "none"
    : spec.frame.panel_mounting || "bolted_structural";
  const hasPanels = panelMounting !== "none";
  const topPanelInstalled = spec.frame.top_panel !== false;
  const panelSpacerMode: PanelSpacerMode = spec.frame.panel_spacer_mode ?? "none";
  const panelSpacerMat =
    spec.frame.panel_spacer_material ||
    (panelSpacerMode === "soft_gasket"
      ? "epdm_foam_gasket"
      : panelSpacerMode === "bolt_standoffs"
        ? "aluminum_6061_t6"
        : "g10_fr4");
  const panelOverrides = spec.frame.panel_overrides ?? {};
  const mixedPanelsEnabled =
    Object.keys(panelOverrides).length > 0 || Boolean(spec.frame.side_panel_material);
  const resolvePanelFace = (face: "rear" | "left" | "right" | "top") => {
    const ov = panelOverrides[face];
    const mat =
      ov?.material ||
      ((face === "left" || face === "right") && spec.frame.side_panel_material) ||
      spec.frame.panel_material;
    const thick = ov?.thickness_mm ?? spec.frame.panel_thickness_mm;
    return { mat, thick };
  };

  const chamberTempC = Math.round(spec.frame.chamber_temp_c ?? 25);
  const chamberHeater: ChamberHeaterType = spec.frame.chamber_heater_id ?? "none";
  const isHeatedChamber = chamberExpanded || chamberTempC > 26 || chamberHeater !== "none";

  const frameProfiles = profiles.filter(
    (p) => p.shape === "extrusion" || p.id.includes("extrusion") || p.id.includes("tube")
  );
  const xBeamProfiles = profiles.filter(
    (p) =>
      p.id.includes("extrusion") ||
      p.id.includes("tube") ||
      p.id.includes("cf_") ||
      p.id.includes("beam") ||
      p.id === "unsupported_rail"
  );
  const railProfiles = profiles.filter((p) => p.id.includes("rail") || p.id.includes("rod"));
  const belts = catalog.belts ?? [];
  const steppers = (catalog.steppers ?? []).filter((s) => !isExperimentalGuidedMotor(s));
  const gantryKits = catalog.gantry_hardware_kits ?? [];
  const gantryWeightClasses = catalog.gantry_weight_classes ?? [];
  const gantryXyJoints = catalog.gantry_xy_joints ?? [];
  const currentKitId = spec.gantry.hardware_kit ?? "auto";
  const compatibleXyJoints = gantryXyJoints.filter(
    (j) => j.id === "kit" || j.compatible_kits.length === 0 || j.compatible_kits.includes(currentKitId)
  );
  const matchedWeightClass = gantryWeightClasses.find(
    (cls) => Math.abs(cls.carriage_mass_g - spec.gantry.carriage_mass_g) <= 6
  );

  const toolheadPresets = catalog.toolhead_presets ?? [];
  const installedHotend = installedHotendId(spec, catalog);
  const supportedHotends = compatibleHotendPresets(spec, catalog);
  const hotendAlternatives = supportedHotends.filter((hp) => hp.id !== installedHotend);
  const currentHotend = supportedHotends.find((hp) => hp.id === installedHotend);
  const xyStepper = spec.kinematics.xy_stepper;
  const ratedCurrentA = xyStepper.rated_current_a || 2.0;
  const runCurrentA = xyStepper.run_current_a ?? Math.min(ratedCurrentA, 1.2);
  const currentPctOfRated = Math.round((runCurrentA / Math.max(ratedCurrentA, 0.1)) * 100);
  const selectedStepperValue = (() => {
    if (xyStepper.preset_id && steppers.some((s) => s.preset_id === xyStepper.preset_id)) {
      return xyStepper.preset_id;
    }
    const byName = steppers.find(
      (s) => s.name.toLowerCase() === (xyStepper.name || "").toLowerCase()
    );
    return byName ? byName.preset_id : "__custom__";
  })();
  const selectedToolheadValue =
    resolveHotendToolheadPreset(spec, catalog)?.preset_id ?? spec.toolhead.preset_id ?? "custom";
  const cpapBlowerId: CpapBlowerType = spec.toolhead.cpap_blower_id ?? "none";
  const isCpapActive = cpapBlowerId !== "none";
  const currentZProbe: ZProbeType = spec.toolhead.z_probe_type ?? "static_eddy";
  const currentZProbeMeta = GUIDED_Z_PROBES.find((p) => p.id === currentZProbe);
  const currentBedMount: BedMountType = spec.bed.mount_type ?? "trident_3pt_standoffs";
  const currentBedMountMeta = GUIDED_BED_MOUNTS.find((m) => m.id === currentBedMount);
  const currentShaperId: InputShaperType = spec.kinematics.input_shaper ?? "auto";
  const isGuidedShaper = GUIDED_SHAPERS.some((s) => s.id === currentShaperId);
  const visibleZDrives = GUIDED_Z_DRIVE_MECHANISMS.filter(
    (z) =>
      z.kind === "auto" ||
      (isFlyingGantry ? z.kind === "belt" : z.kind === "screw") ||
      (spec.bed.z_leadscrew_type ?? "auto") === z.id
  );

  const curAccel = sim ? achievableAccelMmS2(sim) : 0;
  const baseAccel = baselineSim ? achievableAccelMmS2(baselineSim) : 0;
  const curFlow = sim?.thermal.max_volumetric_flow_mm3_s ?? 0;
  const baseFlow = baselineSim?.thermal.max_volumetric_flow_mm3_s ?? 0;
  const curScore = sim?.scores.composite ?? 0;
  const baseScore = baselineSim?.scores.composite ?? 0;
  const curCost = buildCostUsd(sim, bom);
  const knownSubtotal = bom?.known_subtotal_usd ?? sim?.bom_known_subtotal_usd;
  const baseCost = buildCostUsd(baselineSim, baselineBom);
  const costDelta = curCost != null && baseCost != null ? formatCostDelta(curCost, baseCost) : null;

  const canCompareLive = Boolean(sim && onPreviewSpec && upgradeInputsCurrent);
  const activeCompareCategory = activeCompare
    ? compareCategories.find((c) => c.id === activeCompare.categoryId) ?? null
    : null;
  const shouldOfferLockBaseline =
    specChanges.length > 0 &&
    Boolean(onPinCurrentAsBaseline) &&
    /^stock\b/i.test(baselineLabel || "Stock");

  const openCategoryCompare = (categoryId: GuidedCompareCategoryId, openPrint = false) => {
    if (!canCompareLive) return;
    setActiveCompare({ categoryId, openPrint });
  };

  const renderCompareLink = (categoryId: GuidedCompareCategoryId, label: string) => {
    if (!canCompareLive || !compareCategories.some((c) => c.id === categoryId)) return null;
    return (
      <button
        type="button"
        className="chip-btn gw-q-compare-link"
        onClick={() => openCategoryCompare(categoryId)}
      >
        {label}
      </button>
    );
  };

  const handleFinishSetupStep = () => {
    if (shouldOfferLockBaseline && onPinCurrentAsBaseline) {
      onPinCurrentAsBaseline("My Current Machine");
    }
    setStep(5);
  };

  const handleFitBedAndBuild = () => {
    const fw = Math.round(spec.frame.width_mm);
    const fd = Math.round(spec.frame.depth_mm);
    const fh = Math.round(spec.frame.height_mm);
    const isBedslinger = spec.architecture === "cartesian_bedslinger";
    const bx = Math.max(120, fw - (isBedslinger ? 110 + 2 * uprightW : 120 + 2 * uprightW));
    const by = Math.max(120, fd - (isBedslinger ? 170 : 120 + 2 * uprightD));
    const bz = Math.max(120, fh - (isBedslinger ? 200 : isFlyingGantry ? 180 : 250));
    update((d) => {
      d.kinematics.build_volume_mm = [bx, by, bz];
      d.bed.size_mm = [bx, by];
    }, `Fit Bed & Build to Frame → ${bx}×${by}×${bz} mm`);
  };

  return (
    <aside className="sidebar gw-sidebar">
      {/* Compact Two-Phase Stepper Header */}
      <div className="gw-header">
        <div className="gw-header-top">
          <span className="gw-eyebrow">
            {step < 5 ? "Step 1–5 · Your Machine" : "Step 6 · Simulate & Compare"}
          </span>
          <div className="gw-header-badges">
            {specChanges.length > 0 && onRevertSpecField && onResetAllToBaseline && (
              <ModifiedChangesPopover
                changes={specChanges}
                baselineLabel={baselineLabel}
                onRevertField={onRevertSpecField}
                onResetAll={onResetAllToBaseline}
                onJumpToChange={(c) => setStep(c.guidedStep)}
              />
            )}
            <span className="badge-pill">
              Step {step + 1} of {WIZARD_STEPS.length}
            </span>
          </div>
        </div>
        <button
          type="button"
          className="btn gw-launch-wt-btn"
          aria-haspopup="dialog"
          onClick={() => openWalkthrough()}
        >
          Interactive Question Walkthrough…
        </button>
        <nav className="gw-stepper" aria-label="Guided walkthrough steps">
          {WIZARD_STEPS.map((s) => {
            const isCurrent = s.id === step;
            const isDone = s.id < step;
            const sev = stepSeverity[s.id];
            const showDot = sev === "critical" || sev === "high";
            const modCount = stepChangeCounts[s.id] ?? 0;
            return (
              <button
                key={s.id}
                type="button"
                className={`gw-step-pill${isCurrent ? " active" : ""}${isDone ? " done" : ""}`}
                aria-current={isCurrent ? "step" : undefined}
                title={
                  showDot
                    ? `${s.title} — ${sev === "critical" ? "critical issue" : "top bottleneck"} detected${modCount > 0 ? ` · ${modCount} modified` : ""}`
                    : modCount > 0
                      ? `${s.title} · ${modCount} modified`
                      : s.title
                }
                onClick={() => setStep(s.id)}
              >
                <span>{s.short}</span>
                {showDot ? (
                  <span
                    className={`gw-step-dot ${sev === "critical" ? "bad" : "warn"}`}
                    aria-hidden="true"
                  />
                ) : modCount > 0 ? (
                  <span className="section-mod-dot" aria-hidden="true" />
                ) : null}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Step Body */}
      <div className="sidebar-scroll" key={step}>
        {/* STEP 1: START */}
        {step === 0 && (
          <div className="section-card">
            <div className="section-title">
              <span>1. Your Printer &amp; Goal</span>
            </div>
            <p className="gw-step-intro">
              Use the <strong>Interactive Question Walkthrough</strong> above to narrow down your
              printer one question at a time, or adjust settings directly below — then Step 6 lets
              you simulate and compare toolheads, panels, hotends, belts, and more.
            </p>

            <div className="gw-q-block">
              <div className="gw-q-prompt">Which printer is closest to yours?</div>
              <div className="gw-printer-box">
                <div className="gw-printer-box-info">
                  <div className="gw-printer-name">
                    {activePresetMeta?.short_name || activePresetMeta?.name || spec.name}
                  </div>
                  <div className="gw-printer-sub">
                    {Math.round(buildVol[0])}×{Math.round(buildVol[1])}×{Math.round(buildVol[2])} mm
                    {" · "}
                    {spec.architecture === "corexy"
                      ? `CoreXY (${spec.gantry.drive_mode.toUpperCase()})`
                      : spec.architecture.replace("_", " ")}
                  </div>
                </div>
                <button type="button" className="btn" onClick={onOpenBaseMachineChooser}>
                  Change Printer…
                </button>
              </div>
              {onOpenKlipperImport && (
                <button
                  type="button"
                  className="btn gw-klipper-btn"
                  onClick={onOpenKlipperImport}
                >
                  Have Klipper? Import printer.cfg…
                </button>
              )}
              <p className="gw-hint">
                Pick the closest base machine — we&apos;ll fine-tune your frame, panels, belts,
                toolhead, and bed in the next steps.
              </p>
            </div>

            <div className="gw-q-block">
              <div className="field-row">
                <label htmlFor="gw-filament">What filament do you print most?</label>
                <select
                  id="gw-filament"
                  value={filamentId}
                  onChange={(e) => onFilamentChange(e.target.value)}
                >
                  {(catalog.filaments ?? []).map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.name} ({f.print_temp_c}°C)
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="gw-q-block">
              <label id="gw-goal-label" className="gw-q-prompt">
                What do you care most about?
              </label>
              <div className="gw-goal-grid" role="group" aria-labelledby="gw-goal-label">
                {GOAL_OPTIONS.map((g) => (
                  <button
                    key={g.id}
                    type="button"
                    className={`gw-goal-chip${goal === g.id ? " active" : ""}`}
                    aria-pressed={goal === g.id}
                    title={g.hint}
                    onClick={() => setGoal(g.id)}
                  >
                    <span className="gw-goal-chip-title">{g.label}</span>
                    <span className="gw-goal-chip-sub">{g.hint}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="gw-q-block">
              <button
                type="button"
                className="btn gw-skip-sim-btn"
                onClick={() => setStep(5)}
              >
                This preset already matches my machine → Go to Simulate &amp; Compare
              </button>
            </div>
          </div>
        )}

        {/* STEP 2: FRAME, PANELS & CHAMBER */}
        {step === 1 && (
          <div className="section-card">
            <div className="section-title">
              <span>2. Frame, Panels &amp; Bench</span>
            </div>
            <p className="gw-hint">
              Answer a few quick questions about your frame structure, panels, chamber, and feet so
              PrintSim models your real chassis stiffness.
            </p>

            {/* Q1: Frame Size */}
            {sizePresets && (
              <div className="gw-q-block">
                <label id="gw-size-label" className="gw-q-prompt">
                  What size is your printer?
                </label>
                <div className="frame-size-presets" role="group" aria-labelledby="gw-size-label">
                  {sizePresets.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      className={`frame-size-pill${activeSizePresetId === preset.id ? " active" : ""}`}
                      aria-pressed={activeSizePresetId === preset.id}
                      title={`Frame ${preset.frame.join("×")} mm · Build ${preset.build.join("×")} mm`}
                      onClick={() =>
                        update((d) => {
                          d.frame.width_mm = preset.frame[0];
                          d.frame.depth_mm = preset.frame[1];
                          d.frame.height_mm = preset.frame[2];
                          d.kinematics.build_volume_mm = [...preset.build];
                          d.bed.size_mm = [...preset.bed];
                        }, `Printer Size → ${preset.label}`)
                      }
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>

                <details className="sub-accordion">
                  <summary>
                    <span>Custom dimensions</span>
                    <span className="sub-accordion-tag">
                      {Math.round(spec.frame.width_mm)}×{Math.round(spec.frame.depth_mm)}×
                      {Math.round(spec.frame.height_mm)} mm
                    </span>
                  </summary>
                  <div className="sub-accordion-body">
                    <div className="field-grid-3">
                      <div className="field-row">
                        <label htmlFor="gw-frame-w">Frame W (mm)</label>
                        <input
                          id="gw-frame-w"
                          type="number"
                          min={200}
                          max={1500}
                          step={10}
                          value={Math.round(spec.frame.width_mm)}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (Number.isFinite(v) && v >= 200 && v <= 1500) {
                              update((d) => {
                                d.frame.width_mm = Math.round(v);
                              }, `Frame Width → ${Math.round(v)} mm`);
                            }
                          }}
                        />
                      </div>
                      <div className="field-row">
                        <label htmlFor="gw-frame-d">Frame D (mm)</label>
                        <input
                          id="gw-frame-d"
                          type="number"
                          min={200}
                          max={1500}
                          step={10}
                          value={Math.round(spec.frame.depth_mm)}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (Number.isFinite(v) && v >= 200 && v <= 1500) {
                              update((d) => {
                                d.frame.depth_mm = Math.round(v);
                              }, `Frame Depth → ${Math.round(v)} mm`);
                            }
                          }}
                        />
                      </div>
                      <div className="field-row">
                        <label htmlFor="gw-frame-h">Frame H (mm)</label>
                        <input
                          id="gw-frame-h"
                          type="number"
                          min={200}
                          max={1500}
                          step={10}
                          value={Math.round(spec.frame.height_mm)}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (Number.isFinite(v) && v >= 200 && v <= 1500) {
                              update((d) => {
                                d.frame.height_mm = Math.round(v);
                              }, `Frame Height → ${Math.round(v)} mm`);
                            }
                          }}
                        />
                      </div>
                    </div>
                    <div className="field-grid-3">
                      <div className="field-row">
                        <label htmlFor="gw-build-x">Build X (mm)</label>
                        <input
                          id="gw-build-x"
                          type="number"
                          min={80}
                          max={1300}
                          step={10}
                          value={Math.round(buildVol[0])}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (Number.isFinite(v) && v >= 80 && v <= 1300) {
                              update((d) => {
                                d.kinematics.build_volume_mm = [Math.round(v), buildVol[1], buildVol[2]];
                              }, `Build X → ${Math.round(v)} mm`);
                            }
                          }}
                        />
                      </div>
                      <div className="field-row">
                        <label htmlFor="gw-build-y">Build Y (mm)</label>
                        <input
                          id="gw-build-y"
                          type="number"
                          min={80}
                          max={1300}
                          step={10}
                          value={Math.round(buildVol[1])}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (Number.isFinite(v) && v >= 80 && v <= 1300) {
                              update((d) => {
                                d.kinematics.build_volume_mm = [buildVol[0], Math.round(v), buildVol[2]];
                              }, `Build Y → ${Math.round(v)} mm`);
                            }
                          }}
                        />
                      </div>
                      <div className="field-row">
                        <label htmlFor="gw-build-z">Build Z (mm)</label>
                        <input
                          id="gw-build-z"
                          type="number"
                          min={80}
                          max={1300}
                          step={10}
                          value={Math.round(buildVol[2])}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (Number.isFinite(v) && v >= 80 && v <= 1300) {
                              update((d) => {
                                d.kinematics.build_volume_mm = [buildVol[0], buildVol[1], Math.round(v)];
                              }, `Build Z → ${Math.round(v)} mm`);
                            }
                          }}
                        />
                      </div>
                    </div>
                    <button type="button" className="chip-btn" onClick={handleFitBedAndBuild}>
                      Fit Bed &amp; Build to Frame ({Math.round(bedSize[0])}×{Math.round(bedSize[1])} mm)
                    </button>
                  </div>
                </details>
              </div>
            )}

            {/* Q2: What is your frame built from? */}
            <div className="gw-q-block">
              <div className="gw-q-header">
                <span className="gw-q-prompt">What is your frame built from?</span>
                {renderCompareLink("frame_bracing", "Compare frames")}
              </div>

              <div className="field-row">
                <label htmlFor="gw-frame-profile">Frame Extrusion / Profile</label>
                <select
                  id="gw-frame-profile"
                  value={spec.frame.profile}
                  onChange={(e) => {
                    const val = e.target.value;
                    const label = profiles.find((p) => p.id === val)?.name || val;
                    update((d) => {
                      d.frame.profile = val;
                      if (d.frame.upright_profile === val) d.frame.upright_profile = null;
                    }, `Frame Profile → ${label}`);
                  }}
                >
                  {frameProfiles.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </div>

              {isBoxFrame && (
                <div className="field-row">
                  <label htmlFor="gw-corner-uprights">
                    <span>Corner Uprights</span>
                    {spec.frame.upright_profile && spec.frame.upright_profile !== spec.frame.profile && (
                      <span className="badge-pill info">Mixed Frame</span>
                    )}
                  </label>
                  <select
                    id="gw-corner-uprights"
                    value={spec.frame.upright_profile ?? ""}
                    onChange={(e) => {
                      const raw = e.target.value;
                      const nextUpright = raw ? raw : null;
                      const nextLbl = nextUpright
                        ? profiles.find((p) => p.id === nextUpright)?.name || nextUpright
                        : "Same as Frame";
                      update((d) => {
                        d.frame.upright_profile = nextUpright;
                      }, `Corner Uprights → ${nextLbl}`);
                    }}
                  >
                    <option value="">
                      Same as Frame ({profiles.find((p) => p.id === spec.frame.profile)?.name || spec.frame.profile})
                    </option>
                    {frameProfiles.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              <div className="field-grid-2">
                <div className="field-row">
                  <label htmlFor="gw-frame-material">Frame Material</label>
                  <select
                    id="gw-frame-material"
                    value={spec.frame.material || "aluminum_6063_t5"}
                    onChange={(e) => {
                      const val = e.target.value;
                      const lbl = GUIDED_FRAME_MATERIALS.find((m) => m.id === val)?.label ?? val;
                      update((d) => {
                        d.frame.material = val;
                      }, `Frame Material → ${lbl}`);
                    }}
                  >
                    {GUIDED_FRAME_MATERIALS.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="field-row">
                  <label htmlFor="gw-corner-joint">Corner Joints</label>
                  <select
                    id="gw-corner-joint"
                    value={spec.frame.corner_joint_type ?? "blind_joint"}
                    onChange={(e) => {
                      const val = e.target.value as CornerJointType;
                      const lbl = GUIDED_CORNER_JOINTS.find((j) => j.id === val)?.label ?? val;
                      update((d) => {
                        d.frame.corner_joint_type = val;
                        clearModelOverrideGroup(d, "corner_joint");
                      }, `Corner Joints → ${lbl}`);
                    }}
                  >
                    {GUIDED_CORNER_JOINTS.map((j) => (
                      <option key={j.id} value={j.id}>
                        {j.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {isBoxFrame && (
                <div className="field-row">
                  <label htmlFor="gw-gantry-z-layout">Fixed vs Flying Gantry</label>
                  <select
                    id="gw-gantry-z-layout"
                    value={spec.bed.z_drive}
                    onChange={(e) => {
                      const val = e.target.value as PrinterSpecData["bed"]["z_drive"];
                      update((d) => {
                        syncZArchitectureDefaults(d, val);
                      }, `Gantry Layout → ${Z_DRIVE_LABELS[val] || val}`);
                    }}
                  >
                    {Object.entries(Z_DRIVE_LABELS).map(([k, lbl]) => (
                      <option key={k} value={k}>
                        {lbl}
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>

            {/* Q3: Frame Bracing */}
            <div className="gw-q-block">
              <div className="gw-q-prompt">Do you have frame bracing or stiffening plates?</div>
              <div className="field-row">
                <label htmlFor="gw-frame-bracing">Corner &amp; Diagonal Bracing</label>
                <select
                  id="gw-frame-bracing"
                  value={spec.frame.bracing}
                  onChange={(e) => {
                    const val = e.target.value as BracingType;
                    update((d) => {
                      d.frame.bracing = val;
                    }, `Frame Bracing → ${BRACING_LABELS[val] || val}`);
                  }}
                >
                  {(catalog.frame_bracing ?? []).length > 0
                    ? catalog.frame_bracing!.map((b) => (
                        <option key={b.id} value={b.id}>
                          {b.label}
                        </option>
                      ))
                    : Object.entries(BRACING_LABELS).map(([k, lbl]) => (
                        <option key={k} value={k}>
                          {lbl}
                        </option>
                      ))}
                </select>
              </div>

              {isBoxFrame && (
                <>
                  <div className="field-row">
                    <label htmlFor="gw-top-brace">Top Frame Brace (Open Center)</label>
                    <select
                      id="gw-top-brace"
                      value={spec.frame.top_brace ?? "none"}
                      onChange={(e) => {
                        const val = e.target.value as TopBraceType;
                        update((d) => {
                          d.frame.top_brace = val;
                        }, `Top Brace → ${TOP_BRACE_LABELS[val] || val}`);
                      }}
                    >
                      {Object.entries(TOP_BRACE_LABELS).map(([k, lbl]) => (
                        <option key={k} value={k}>
                          {lbl}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="field-row">
                    <label htmlFor="gw-front-brace">Front Frame Brace (Open Door)</label>
                    <select
                      id="gw-front-brace"
                      value={spec.frame.front_brace ?? "none"}
                      onChange={(e) => {
                        const val = e.target.value as FrontBraceType;
                        update((d) => {
                          d.frame.front_brace = val;
                        }, `Front Brace → ${FRONT_BRACE_LABELS[val] || val}`);
                      }}
                    >
                      {Object.entries(FRONT_BRACE_LABELS).map(([k, lbl]) => (
                        <option key={k} value={k}>
                          {lbl}
                        </option>
                      ))}
                    </select>
                  </div>

                  {!isFlyingGantry && (
                    <label className="checkbox-row">
                      <input
                        id="gw-trident-backbone"
                        type="checkbox"
                        checked={Boolean(spec.frame.trident_backbone)}
                        onChange={(e) => {
                          const checked = e.target.checked;
                          update((d) => {
                            d.frame.trident_backbone = checked;
                          }, `Trident Backbone → ${checked ? "Installed" : "Off"}`);
                        }}
                      />
                      <span>Trident Structural Backbone (3 mm Steel Plate)</span>
                    </label>
                  )}
                </>
              )}

              <details className="sub-accordion">
                <summary>
                  <span>Extrusion damping fill &amp; ballast</span>
                  <span className="sub-accordion-tag">
                    {(spec.frame.extrusion_filling ?? "none") === "none"
                      ? "Hollow"
                      : GUIDED_EXTRUSION_FILLINGS.find(
                          (f) => f.id === spec.frame.extrusion_filling
                        )?.label ?? spec.frame.extrusion_filling}
                  </span>
                </summary>
                <div className="sub-accordion-body">
                  <div className="field-row">
                    <label htmlFor="gw-extrusion-fill">Extrusion Cavity Fill</label>
                    <select
                      id="gw-extrusion-fill"
                      value={spec.frame.extrusion_filling ?? "none"}
                      onChange={(e) => {
                        const val = e.target.value as ExtrusionFillingType;
                        update((d) => {
                          d.frame.extrusion_filling = val;
                        }, `Extrusion Fill → ${val.replace(/_/g, " ")}`);
                      }}
                    >
                      {GUIDED_EXTRUSION_FILLINGS.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="field-grid-2">
                    <div className="field-row">
                      <label htmlFor="gw-ballast-kg">Frame Ballast (kg)</label>
                      <input
                        id="gw-ballast-kg"
                        type="number"
                        min={0}
                        max={200}
                        step={0.5}
                        value={spec.frame.ballast_mass_kg ?? 0}
                        onChange={(e) => {
                          const v = Math.max(0, Math.min(200, Number(e.target.value) || 0));
                          update((d) => {
                            d.frame.ballast_mass_kg = v;
                          }, `Frame Ballast → ${v} kg`);
                        }}
                      />
                    </div>
                    <div className="field-row">
                      <label htmlFor="gw-ballast-loc">Ballast Location</label>
                      <select
                        id="gw-ballast-loc"
                        value={spec.frame.ballast_location ?? "base"}
                        onChange={(e) => {
                          const val = e.target.value as FrameBallastLocationType;
                          update((d) => {
                            d.frame.ballast_location = val;
                          }, `Ballast Location → ${val}`);
                        }}
                      >
                        {GUIDED_BALLAST_LOCATIONS.map((b) => (
                          <option key={b.id} value={b.id}>
                            {b.label}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                </div>
              </details>
            </div>

            {/* Q4: Enclosure Panels (Conversational Q&A with Conditional Follow-ups) */}
            {isBoxFrame && (
              <div className="gw-q-block">
                <div className="gw-q-header">
                  <label id="gw-panels-q-label" className="gw-q-prompt">
                    Do you have enclosure panels?
                  </label>
                  {renderCompareLink("panels", "Compare panels")}
                </div>

                <div
                  className="gw-seg-row gw-seg-row-3"
                  role="group"
                  aria-labelledby="gw-panels-q-label"
                >
                  {(
                    [
                      { id: "none", label: "No (Open)" },
                      { id: "clip_enclosure", label: "Clip-In" },
                      { id: "bolted_structural", label: "Bolted" },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      className={`btn gw-seg-btn${panelMounting === opt.id ? " active" : ""}`}
                      aria-pressed={panelMounting === opt.id}
                      onClick={() =>
                        update((d) => {
                          d.frame.panel_mounting = opt.id;
                          d.frame.enclosed_panels = opt.id !== "none";
                          if (opt.id !== "none") {
                            if (!d.frame.panel_material) d.frame.panel_material = "acrylic_pmma";
                            if (!d.frame.panel_thickness_mm) d.frame.panel_thickness_mm = 3;
                            if (d.frame.top_panel == null) d.frame.top_panel = true;
                          }
                        }, `Enclosure Panels → ${opt.label}`)
                      }
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>

                {hasPanels && (
                  <div className="gw-followup">
                    {/* Follow-up 4a: Top panel? */}
                    <div className="field-row">
                      <label id="gw-top-panel-label">Does that include a top panel?</label>
                      <div
                        className="gw-seg-row"
                        role="group"
                        aria-labelledby="gw-top-panel-label"
                      >
                        <button
                          type="button"
                          className={`btn gw-seg-btn${topPanelInstalled ? " active" : ""}`}
                          aria-pressed={topPanelInstalled}
                          onClick={() =>
                            update((d) => {
                              d.frame.top_panel = true;
                            }, "Top Panel → Yes")
                          }
                        >
                          Yes, includes top
                        </button>
                        <button
                          type="button"
                          className={`btn gw-seg-btn${!topPanelInstalled ? " active" : ""}`}
                          aria-pressed={!topPanelInstalled}
                          onClick={() =>
                            update((d) => {
                              d.frame.top_panel = false;
                            }, "Top Panel → No (Open Top)")
                          }
                        >
                          No top panel
                        </button>
                      </div>
                    </div>

                    {/* Follow-up 4b: Material & thickness */}
                    {!mixedPanelsEnabled && (
                      <div className="field-grid-2 wide-first">
                        <div className="field-row">
                          <label htmlFor="gw-panel-material">Panel Material</label>
                          <select
                            id="gw-panel-material"
                            value={spec.frame.panel_material}
                            onChange={(e) => {
                              const val = e.target.value;
                              update((d) => {
                                d.frame.panel_material = val;
                              }, `Panel Material → ${val}`);
                            }}
                          >
                            {GUIDED_PANEL_MATERIALS.map((m) => (
                              <option key={m.id} value={m.id}>
                                {m.label}
                              </option>
                            ))}
                          </select>
                        </div>
                        <div className="field-row">
                          <label htmlFor="gw-panel-thickness">Thickness (mm)</label>
                          <select
                            id="gw-panel-thickness"
                            value={spec.frame.panel_thickness_mm}
                            onChange={(e) => {
                              const val = Number(e.target.value) || 3;
                              update((d) => {
                                d.frame.panel_thickness_mm = val;
                              }, `Panel Thickness → ${val} mm`);
                            }}
                          >
                            {(PANEL_THICKNESS_CHOICES.includes(spec.frame.panel_thickness_mm)
                              ? PANEL_THICKNESS_CHOICES
                              : [...PANEL_THICKNESS_CHOICES, spec.frame.panel_thickness_mm].sort(
                                  (a, b) => a - b
                                )
                            ).map((mm) => (
                              <option key={mm} value={mm}>
                                {mm} mm
                              </option>
                            ))}
                          </select>
                        </div>
                      </div>
                    )}

                    <label className="checkbox-row">
                      <input
                        id="gw-mixed-panels"
                        type="checkbox"
                        checked={mixedPanelsEnabled}
                        onChange={(e) => {
                          const enabled = e.target.checked;
                          update((d) => {
                            if (enabled) {
                              const rear = resolvePanelFace("rear");
                              const left = resolvePanelFace("left");
                              const right = resolvePanelFace("right");
                              const top = resolvePanelFace("top");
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
                          }, enabled ? "Panels → Mixed Materials per Wall" : "Panels → Uniform Material");
                        }}
                      />
                      <span>Different materials or thickness per wall?</span>
                    </label>

                    {mixedPanelsEnabled && (
                      <div className="sub-block">
                        {(
                          [
                            { face: "rear", label: "Rear Panel" },
                            { face: "left", label: "Left Panel" },
                            { face: "right", label: "Right Panel" },
                            ...(topPanelInstalled ? [{ face: "top" as const, label: "Top Panel" }] : []),
                          ] as ReadonlyArray<{ face: "rear" | "left" | "right" | "top"; label: string }>
                        ).map(({ face, label }) => {
                          const { mat, thick } = resolvePanelFace(face);
                          const choices = PANEL_THICKNESS_CHOICES.includes(thick)
                            ? PANEL_THICKNESS_CHOICES
                            : [...PANEL_THICKNESS_CHOICES, thick].sort((a, b) => a - b);
                          return (
                            <div key={face} className="field-grid-2 wide-first">
                              <div className="field-row">
                                <label htmlFor={`gw-panel-${face}-mat`}>{label}</label>
                                <select
                                  id={`gw-panel-${face}-mat`}
                                  value={mat}
                                  onChange={(e) => {
                                    const nextMat = e.target.value;
                                    update((d) => {
                                      const nextOv = { ...(d.frame.panel_overrides ?? {}) };
                                      for (const f of ["rear", "left", "right", "top"] as const) {
                                        const cur = resolvePanelFace(f);
                                        nextOv[f] = nextOv[f] ?? {
                                          material: cur.mat,
                                          thickness_mm: cur.thick,
                                        };
                                      }
                                      nextOv[face] = { ...nextOv[face], material: nextMat };
                                      d.frame.panel_overrides = nextOv;
                                      d.frame.side_panel_material = null;
                                      if (face === "rear") d.frame.panel_material = nextMat;
                                    }, `${label} → ${nextMat}`);
                                  }}
                                >
                                  {GUIDED_PANEL_MATERIALS.map((m) => (
                                    <option key={m.id} value={m.id}>
                                      {m.label}
                                    </option>
                                  ))}
                                </select>
                              </div>
                              <div className="field-row">
                                <label htmlFor={`gw-panel-${face}-thick`}>Thickness (mm)</label>
                                <select
                                  id={`gw-panel-${face}-thick`}
                                  value={thick}
                                  onChange={(e) => {
                                    const nextThick = Number(e.target.value);
                                    if (!Number.isFinite(nextThick) || nextThick <= 0) return;
                                    update((d) => {
                                      const nextOv = { ...(d.frame.panel_overrides ?? {}) };
                                      for (const f of ["rear", "left", "right", "top"] as const) {
                                        const cur = resolvePanelFace(f);
                                        nextOv[f] = nextOv[f] ?? {
                                          material: cur.mat,
                                          thickness_mm: cur.thick,
                                        };
                                      }
                                      nextOv[face] = { ...nextOv[face], thickness_mm: nextThick };
                                      d.frame.panel_overrides = nextOv;
                                      if (face === "rear") d.frame.panel_thickness_mm = nextThick;
                                    }, `${label} Thickness → ${nextThick} mm`);
                                  }}
                                >
                                  {choices.map((mm) => (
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

                    {/* Follow-up 4c: Bolted panel gasket/spacer & gantry bolting */}
                    {panelMounting === "bolted_structural" && (
                      <>
                        {!isFlyingGantry && (
                          <label className="checkbox-row">
                            <input
                              id="gw-bolt-to-gantry"
                              type="checkbox"
                              checked={spec.frame.bolt_panels_to_gantry ?? true}
                              onChange={(e) => {
                                const checked = e.target.checked;
                                update((d) => {
                                  d.frame.bolt_panels_to_gantry = checked;
                                }, `Panels Bolted to Gantry → ${checked ? "Yes" : "No"}`);
                              }}
                            />
                            <span>Side/rear panels bolted to gantry beams too</span>
                          </label>
                        )}

                        <div className="field-row">
                          <label htmlFor="gw-panel-spacer-mode">
                            Mounted flush or on gaskets / spacers?
                          </label>
                          <select
                            id="gw-panel-spacer-mode"
                            value={panelSpacerMode}
                            onChange={(e) => {
                              const mode = e.target.value as PanelSpacerMode;
                              update((d) => {
                                d.frame.panel_spacer_mode = mode;
                                if (mode === "soft_gasket") {
                                  d.frame.panel_spacer_material = "epdm_foam_gasket";
                                  d.frame.panel_spacer_thickness_mm = d.frame.panel_spacer_thickness_mm ?? 3;
                                  d.frame.panel_gasket_compression = d.frame.panel_gasket_compression ?? 0.5;
                                } else if (mode === "continuous_strip" || mode === "bolt_standoffs") {
                                  d.frame.panel_spacer_material =
                                    mode === "bolt_standoffs" ? "aluminum_6061_t6" : "g10_fr4";
                                  d.frame.panel_spacer_thickness_mm = d.frame.panel_spacer_thickness_mm ?? 3;
                                }
                              }, `Panel Mounting Spacer → ${mode.replace(/_/g, " ")}`);
                            }}
                          >
                            {GUIDED_PANEL_SPACER_MODES.map((m) => (
                              <option key={m.id} value={m.id}>
                                {m.label}
                              </option>
                            ))}
                          </select>
                        </div>

                        {panelSpacerMode !== "none" && (
                          <div className="field-grid-2 wide-first">
                            <div className="field-row">
                              <label htmlFor="gw-panel-spacer-mat">
                                {panelSpacerMode === "soft_gasket" ? "Gasket Material" : "Spacer Material"}
                              </label>
                              <select
                                id="gw-panel-spacer-mat"
                                value={panelSpacerMat}
                                onChange={(e) => {
                                  const val = e.target.value;
                                  update((d) => {
                                    d.frame.panel_spacer_material = val;
                                  }, `Panel Spacer Material → ${val}`);
                                }}
                              >
                                {(panelSpacerMode === "soft_gasket"
                                  ? GUIDED_GASKET_MATERIALS
                                  : GUIDED_RIGID_SPACER_MATERIALS
                                ).map((m) => (
                                  <option key={m.id} value={m.id}>
                                    {m.label}
                                  </option>
                                ))}
                              </select>
                            </div>
                            <div className="field-row">
                              <label htmlFor="gw-panel-spacer-thick">Thickness (mm)</label>
                              <input
                                id="gw-panel-spacer-thick"
                                type="number"
                                min={0.5}
                                max={15}
                                step={0.5}
                                value={spec.frame.panel_spacer_thickness_mm ?? 3}
                                onChange={(e) => {
                                  const v = Math.max(0.5, Math.min(15, Number(e.target.value) || 3));
                                  update((d) => {
                                    d.frame.panel_spacer_thickness_mm = v;
                                  }, `Panel Spacer Thickness → ${v} mm`);
                                }}
                              />
                            </div>
                          </div>
                        )}
                      </>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* Q5: Heated Chamber */}
            {isBoxFrame && (
              <div className="gw-q-block">
                <label id="gw-chamber-q-label" className="gw-q-prompt">
                  Do you print in a heated chamber?
                </label>
                <div className="gw-seg-row" role="group" aria-labelledby="gw-chamber-q-label">
                  <button
                    type="button"
                    className={`btn gw-seg-btn${!isHeatedChamber ? " active" : ""}`}
                    aria-pressed={!isHeatedChamber}
                    onClick={() => {
                      setChamberExpanded(false);
                      update((d) => {
                        d.frame.chamber_temp_c = 25;
                        d.frame.chamber_heater_id = "none";
                      }, "Chamber → Ambient (25°C)");
                    }}
                  >
                    Ambient (25°C)
                  </button>
                  <button
                    type="button"
                    className={`btn gw-seg-btn${isHeatedChamber ? " active" : ""}`}
                    aria-pressed={isHeatedChamber}
                    onClick={() => {
                      setChamberExpanded(true);
                      if (chamberTempC <= 26) {
                        update((d) => {
                          d.frame.chamber_temp_c = 55;
                        }, "Chamber Temp → 55°C");
                      }
                    }}
                  >
                    Warm / Heated Chamber
                  </button>
                </div>

                {isHeatedChamber && (
                  <div className="gw-followup field-grid-2">
                    <div className="field-row">
                      <label htmlFor="gw-chamber-temp">Chamber Temp (°C)</label>
                      <input
                        id="gw-chamber-temp"
                        type="number"
                        min={25}
                        max={85}
                        step={5}
                        value={chamberTempC}
                        onChange={(e) => {
                          const v = Math.max(25, Math.min(85, Number(e.target.value) || 55));
                          update((d) => {
                            d.frame.chamber_temp_c = v;
                          }, `Chamber Temp → ${v}°C`);
                        }}
                      />
                    </div>
                    <div className="field-row">
                      <label htmlFor="gw-chamber-heater">Chamber Heater</label>
                      <select
                        id="gw-chamber-heater"
                        value={chamberHeater}
                        onChange={(e) => {
                          const val = e.target.value as ChamberHeaterType;
                          update((d) => {
                            d.frame.chamber_heater_id = val;
                          }, `Chamber Heater → ${CHAMBER_HEATER_LABELS[val] || val}`);
                        }}
                      >
                        {Object.entries(CHAMBER_HEATER_LABELS).map(([k, lbl]) => (
                          <option key={k} value={k}>
                            {lbl}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Q6: Benchtop Feet */}
            <div className="gw-q-block">
              <div className="field-row">
                <label htmlFor="gw-feet-type" className="gw-q-prompt">
                  How does your printer sit on the bench?
                </label>
                <select
                  id="gw-feet-type"
                  value={spec.frame.feet_type ?? "rubber_feet"}
                  onChange={(e) => {
                    const val = e.target.value as FrameFeetType;
                    update((d) => {
                      d.frame.feet_type = val;
                      clearModelOverrideGroup(d, "frame_feet");
                    }, `Benchtop Feet → ${val.replace(/_/g, " ")}`);
                  }}
                >
                  {GUIDED_FEET_OPTIONS.map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.label}
                    </option>
                  ))}
                </select>
              </div>

              {spec.frame.feet_type !== "suspended_lines" && (
                <div className="gw-followup field-row">
                  <label htmlFor="gw-bench-surface">Workbench / Table Surface</label>
                  <select
                    id="gw-bench-surface"
                    value={spec.frame.bench_surface ?? "rigid"}
                    onChange={(e) => {
                      const val = e.target.value as BenchSurfaceType;
                      update((d) => {
                        d.frame.bench_surface = val;
                      }, `Bench Surface → ${val.replace(/_/g, " ")}`);
                    }}
                  >
                    {GUIDED_BENCH_SURFACES.map((b) => (
                      <option key={b.id} value={b.id}>
                        {b.label}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {spec.frame.feet_type === "suspended_lines" && (
                <div className="gw-followup field-grid-2 wide-first">
                  <div className="field-row">
                    <label htmlFor="gw-susp-line">Suspension Line</label>
                    <select
                      id="gw-susp-line"
                      value={spec.frame.suspension_line ?? "paracord_550"}
                      onChange={(e) => {
                        const val = e.target.value as SuspensionLineType;
                        update((d) => {
                          d.frame.suspension_line = val;
                        }, `Suspension Line → ${val}`);
                      }}
                    >
                      {GUIDED_SUSPENSION_LINES.map((s) => (
                        <option key={s.id} value={s.id}>
                          {s.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="field-row">
                    <label htmlFor="gw-susp-len">Length (mm)</label>
                    <input
                      id="gw-susp-len"
                      type="number"
                      min={50}
                      max={5000}
                      step={50}
                      value={Math.round(spec.frame.suspension_length_mm ?? 600)}
                      onChange={(e) => {
                        const v = Math.max(50, Math.min(5000, Number(e.target.value) || 600));
                        update((d) => {
                          d.frame.suspension_length_mm = v;
                        }, `Suspension Length → ${v} mm`);
                      }}
                    />
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* STEP 3: MOTION & BELTS */}
        {step === 2 && (
          <div className="section-card">
            <div className="section-title">
              <span>3. Motion, Gantry &amp; Drive</span>
            </div>
            <p className="gw-hint">
              Tell us about your gantry kit, belts, X-beam, linear rails, motors, and input shaper.
            </p>

            {/* Q1: Gantry Kit & Drive Mode */}
            {isCoreXY && (
              <div className="gw-q-block">
                <div className="gw-q-header">
                  <span className="gw-q-prompt">What gantry kit &amp; drive layout do you run?</span>
                  {renderCompareLink("gantry_belts", "Compare gantry")}
                </div>

                {gantryKits.length > 0 && (
                  <div className="field-row">
                    <label htmlFor="gw-gantry-kit">Gantry Hardware Kit</label>
                    <select
                      id="gw-gantry-kit"
                      value={spec.gantry.hardware_kit ?? "auto"}
                      onChange={(e) => {
                        const kitId = e.target.value as GantryHardwareKitType;
                        const kitMeta = gantryKits.find((k) => k.id === kitId);
                        update((d) => {
                          applyGantryHardwareKit(
                            d,
                            kitId,
                            catalog.gantry_hardware_kits,
                            catalog.gantry_xy_joints
                          );
                        }, `Gantry Kit → ${kitMeta?.short_name || kitMeta?.name || kitId}`);
                      }}
                    >
                      {gantryKits.map((k) => (
                        <option key={k.id} value={k.id}>
                          {k.name}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                <div className="field-row">
                  <label id="gw-drive-mode-label">2WD or AWD?</label>
                  <div className="gw-seg-row" role="group" aria-labelledby="gw-drive-mode-label">
                    {(["2wd", "awd"] as const).map((dm) => (
                      <button
                        key={dm}
                        type="button"
                        className={`btn gw-seg-btn${spec.gantry.drive_mode === dm ? " active" : ""}`}
                        aria-pressed={spec.gantry.drive_mode === dm}
                        onClick={() =>
                          update((d) => {
                            d.gantry.drive_mode = dm;
                            syncDriveModeWithHardwareKit(d, dm, catalog.gantry_hardware_kits);
                          }, `XY Drive → ${dm.toUpperCase()}`)
                        }
                      >
                        {dm === "2wd" ? "2WD (2 Motors)" : "AWD (4 Motors)"}
                      </button>
                    ))}
                  </div>
                </div>

                {compatibleXyJoints.length > 1 && (
                  <div className="field-row">
                    <label htmlFor="gw-xy-joints">XY-Joints</label>
                    <select
                      id="gw-xy-joints"
                      value={spec.gantry.xy_joints ?? "kit"}
                      onChange={(e) => {
                        const nextId = e.target.value as GantryXYJointType;
                        const meta = compatibleXyJoints.find((j) => j.id === nextId);
                        update((d) => {
                          const effectiveKit =
                            (d.gantry.hardware_kit && d.gantry.hardware_kit !== "auto"
                              ? d.gantry.hardware_kit
                              : sim?.geometry?.gantry_brackets?.hardware_kit) ?? "auto";
                          applyGantryXYJoints(
                            d,
                            nextId,
                            effectiveKit,
                            catalog.gantry_xy_joints,
                            catalog.gantry_hardware_kits
                          );
                        }, `XY-Joints → ${meta?.short_name || nextId}`);
                      }}
                    >
                      {compatibleXyJoints.map((j) => (
                        <option key={j.id} value={j.id}>
                          {j.name}
                        </option>
                      ))}
                    </select>
                  </div>
                )}
              </div>
            )}

            {/* Q2: Belts & Pulleys */}
            <div className="gw-q-block">
              <div className="gw-q-header">
                <span className="gw-q-prompt">What belts, pulleys &amp; tension are installed?</span>
                {!isCoreXY && renderCompareLink("gantry_belts", "Compare belts")}
              </div>

              <div className="field-row">
                <label htmlFor="gw-belt-type">Belt Width &amp; Type</label>
                <select
                  id="gw-belt-type"
                  value={spec.gantry.belt.type}
                  onChange={(e) => {
                    const val = e.target.value as BeltType;
                    const item = belts.find((b) => b.id === val);
                    update((d) => {
                      d.gantry.belt.type = val;
                      if (item) {
                        d.gantry.belt.pitch_mm = item.pitch_mm;
                        d.gantry.belt.core = item.default_core;
                        if (d.gantry.belt.pretension_n > item.max_working_tension_n) {
                          d.gantry.belt.pretension_n = Math.round(item.max_working_tension_n);
                        }
                        if (d.gantry.y_belt) {
                          d.gantry.y_belt.type = val;
                          d.gantry.y_belt.pitch_mm = item.pitch_mm;
                          d.gantry.y_belt.core = item.default_core;
                        }
                      }
                    }, `Belt → ${item?.label || val}`);
                  }}
                >
                  {belts.map((b) => (
                    <option key={b.id} value={b.id}>
                      {b.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-grid-2">
                <div className="field-row">
                  <label htmlFor="gw-belt-core">Belt Core</label>
                  <select
                    id="gw-belt-core"
                    value={spec.gantry.belt.core ?? "fiberglass"}
                    onChange={(e) => {
                      const val = e.target.value as "fiberglass" | "steel" | "aramid";
                      update((d) => {
                        d.gantry.belt.core = val;
                        if (d.gantry.y_belt) d.gantry.y_belt.core = val;
                      }, `Belt Core → ${val}`);
                    }}
                  >
                    <option value="fiberglass">Fiberglass (Standard Gates)</option>
                    <option value="steel">Steel Cord</option>
                    <option value="aramid">Aramid / Kevlar</option>
                  </select>
                </div>
                <div className="field-row">
                  <label htmlFor="gw-pulley-teeth">Drive Pulley</label>
                  <select
                    id="gw-pulley-teeth"
                    value={spec.gantry.belt.pulley_teeth ?? 20}
                    onChange={(e) => {
                      const teeth = Number(e.target.value) || 20;
                      update((d) => {
                        d.gantry.belt.pulley_teeth = teeth;
                        if (d.gantry.y_belt) d.gantry.y_belt.pulley_teeth = teeth;
                      }, `Drive Pulley → ${teeth}T`);
                    }}
                  >
                    {PULLEY_TEETH_OPTIONS.map((t) => (
                      <option key={t} value={t}>
                        {t}T
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="field-row">
                <label htmlFor="gw-belt-tension">
                  Belt Tension (N)
                  {sim?.modal_fea.belt_dynamics && (
                    <span className="tension-hz-pill">
                      ~{Math.round(sim.modal_fea.belt_dynamics.pluck_hz_150mm_installed)} Hz @ 150mm
                    </span>
                  )}
                </label>
                <GantryNumberControl
                  id="gw-belt-tension"
                  field="beltTension"
                  numberLabel="Belt Tension in Newtons"
                  value={spec.gantry.belt.pretension_n}
                  onCommit={(value) =>
                    update((d) => {
                      d.gantry.belt.pretension_n = value;
                    }, `Belt Tension → ${value} N`)
                  }
                />
              </div>

              <label className="checkbox-row">
                <input
                  id="gw-double-shear"
                  type="checkbox"
                  checked={Boolean(spec.gantry.double_shear_pulleys)}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    update((d) => {
                      d.gantry.double_shear_pulleys = checked;
                    }, `Double-Shear Pulleys → ${checked ? "On" : "Off"}`);
                  }}
                />
                <span>Double-Shear Pulley Mounts</span>
              </label>

              {isCoreXY && (
                <div className="field-grid-2">
                  <div className="field-row">
                    <label htmlFor="gw-belt-routing">Belt Routing</label>
                    <select
                      id="gw-belt-routing"
                      value={spec.gantry.belt_routing ?? "stock_corexy"}
                      onChange={(e) => {
                        const val = e.target.value as BeltRoutingType;
                        update((d) => {
                          d.gantry.belt_routing = val;
                          clearModelOverrideGroup(d, "belt_routing");
                        }, `Belt Routing → ${val.replace(/_/g, " ")}`);
                      }}
                    >
                      {GUIDED_BELT_ROUTINGS.map((r) => (
                        <option key={r.id} value={r.id}>
                          {r.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="field-row">
                    <label htmlFor="gw-idler-preload">Idler Preload</label>
                    <select
                      id="gw-idler-preload"
                      value={spec.gantry.idler_axial_preload ?? "auto"}
                      onChange={(e) => {
                        const val = e.target.value as IdlerAxialPreloadType;
                        update((d) => {
                          d.gantry.idler_axial_preload = val;
                        }, `Idler Preload → ${val}`);
                      }}
                    >
                      {GUIDED_IDLER_PRELOADS.map((ip) => (
                        <option key={ip.id} value={ip.id}>
                          {ip.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              )}
            </div>

            {/* Q3: X-Beam, Rails & Brackets */}
            <div className="gw-q-block">
              <div className="gw-q-header">
                <span className="gw-q-prompt">What X-beam, rails &amp; brackets do you have?</span>
                {renderCompareLink("xbeam_rails", "Compare beams")}
              </div>

              <div className="field-row">
                <label htmlFor="gw-x-beam">X-Axis Beam</label>
                <select
                  id="gw-x-beam"
                  value={spec.gantry.x_beam_profile}
                  onChange={(e) => {
                    const val = e.target.value;
                    const label = profiles.find((p) => p.id === val)?.name || val;
                    update((d) => {
                      d.gantry.x_beam_profile = val;
                      const autoMat = inferAutoXBeamMaterial(val, d.gantry.x_beam_material);
                      if (autoMat) d.gantry.x_beam_material = autoMat;
                    }, `X-Beam → ${label}`);
                  }}
                >
                  {xBeamProfiles.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-row">
                <label htmlFor="gw-x-beam-mat">X-Beam Material</label>
                <select
                  id="gw-x-beam-mat"
                  value={spec.gantry.x_beam_material}
                  onChange={(e) => {
                    const val = e.target.value;
                    const lbl = GUIDED_X_BEAM_MATERIALS.find((m) => m.id === val)?.label ?? val;
                    update((d) => {
                      d.gantry.x_beam_material = val;
                    }, `X-Beam Material → ${lbl}`);
                  }}
                >
                  {!GUIDED_X_BEAM_MATERIALS.some((m) => m.id === spec.gantry.x_beam_material) && (
                    <option value={spec.gantry.x_beam_material}>{spec.gantry.x_beam_material}</option>
                  )}
                  {GUIDED_X_BEAM_MATERIALS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-row">
                <label htmlFor="gw-bracket-material">Gantry Mounts &amp; Brackets</label>
                <select
                  id="gw-bracket-material"
                  value={spec.gantry.bracket_material ?? "abs_printed"}
                  onChange={(e) => {
                    const val = e.target.value as BracketMaterialType;
                    update((d) => {
                      d.gantry.bracket_material = val;
                      clearModelOverrideGroup(d, "gantry_bracket");
                    }, `Gantry Mount Material → ${val}`);
                  }}
                >
                  {GUIDED_MOUNT_MATERIALS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </div>

              {railProfiles.length > 0 && (
                <div className="field-grid-2">
                  <div className="field-row">
                    <label htmlFor="gw-x-rail">X Linear Rail</label>
                    <select
                      id="gw-x-rail"
                      value={spec.gantry.x_rail_profile}
                      onChange={(e) => {
                        const val = e.target.value;
                        const lbl = railProfiles.find((r) => r.id === val)?.name || val;
                        update((d) => {
                          d.gantry.x_rail_profile = val;
                        }, `X Rail → ${lbl}`);
                      }}
                    >
                      {railProfiles.map((r) => (
                        <option key={r.id} value={r.id}>
                          {r.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  {isCoreXY && (
                    <div className="field-row">
                      <label htmlFor="gw-y-rail">Y Linear Rail</label>
                      <select
                        id="gw-y-rail"
                        value={spec.gantry.y_rail_profile}
                        onChange={(e) => {
                          const val = e.target.value;
                          const lbl = railProfiles.find((r) => r.id === val)?.name || val;
                          update((d) => {
                            d.gantry.y_rail_profile = val;
                          }, `Y Rail → ${lbl}`);
                        }}
                      >
                        {railProfiles.map((r) => (
                          <option key={r.id} value={r.id}>
                            {r.name}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                </div>
              )}

              <div className="field-grid-2">
                <div className="field-row">
                  <label htmlFor="gw-x-rail-mount">X Rail Mount Face</label>
                  <select
                    id="gw-x-rail-mount"
                    value={spec.gantry.x_rail_mount ?? "front"}
                    onChange={(e) => {
                      const val = e.target.value as XRailMountType;
                      update((d) => {
                        d.gantry.x_rail_mount = val;
                        d.gantry.dual_x_rails = val === "dual_top_bottom";
                      }, `X Rail Mount → ${val}`);
                    }}
                  >
                    {GUIDED_X_RAIL_MOUNTS.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </div>
                {isCoreXY && (
                  <div className="field-row">
                    <label htmlFor="gw-y-rail-mount">Y Rail Mount Face</label>
                    <select
                      id="gw-y-rail-mount"
                      value={spec.gantry.y_rail_mount ?? "top"}
                      onChange={(e) => {
                        const val = e.target.value as YRailMountType;
                        update((d) => {
                          d.gantry.y_rail_mount = val;
                        }, `Y Rail Mount → ${val}`);
                      }}
                    >
                      {GUIDED_Y_RAIL_MOUNTS.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </div>
                )}
              </div>

              <label className="checkbox-row">
                <input
                  id="gw-dual-x-rails"
                  type="checkbox"
                  checked={Boolean(spec.gantry.dual_x_rails)}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    update((d) => {
                      d.gantry.dual_x_rails = checked;
                    }, `Dual X Rails → ${checked ? "ON" : "OFF"}`);
                  }}
                />
                <span>Dual X Linear Rails</span>
              </label>

              <details className="sub-accordion">
                <summary>
                  <span>Rail grade, preload &amp; carriage mass</span>
                  <span className="sub-accordion-tag">
                    {spec.gantry.rail_preload ?? "Z0"} · {Math.round(spec.gantry.carriage_mass_g)}g
                  </span>
                </summary>
                <div className="sub-accordion-body">
                  <div className="field-row">
                    <label htmlFor="gw-rail-quality">Rail Brand / Grade</label>
                    <select
                      id="gw-rail-quality"
                      value={spec.gantry.rail_quality ?? "hiwin_genuine"}
                      onChange={(e) => {
                        const val = e.target.value as RailQualityType;
                        update((d) => {
                          d.gantry.rail_quality = val;
                          clearModelOverrideGroup(d, "rail_quality");
                        }, `Rail Quality → ${val}`);
                      }}
                    >
                      {GUIDED_RAIL_QUALITIES.map((q) => (
                        <option key={q.id} value={q.id}>
                          {q.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="field-grid-2">
                    <div className="field-row">
                      <label htmlFor="gw-rail-preload">Rail Preload</label>
                      <select
                        id="gw-rail-preload"
                        value={spec.gantry.rail_preload ?? "Z0"}
                        onChange={(e) => {
                          const val = e.target.value as RailPreloadType;
                          update((d) => {
                            d.gantry.rail_preload = val;
                            clearModelOverrideGroup(d, "rail_preload");
                          }, `Rail Preload → ${val}`);
                        }}
                      >
                        {GUIDED_RAIL_PRELOADS.map((p) => (
                          <option key={p.id} value={p.id}>
                            {p.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field-row">
                      <label htmlFor="gw-rail-block">Carriage Block</label>
                      <select
                        id="gw-rail-block"
                        value={spec.gantry.rail_block_type ?? "H"}
                        onChange={(e) => {
                          const val = e.target.value as RailBlockType;
                          update((d) => {
                            d.gantry.rail_block_type = val;
                          }, `Carriage Block → ${val}`);
                        }}
                      >
                        {GUIDED_RAIL_BLOCKS.map((b) => (
                          <option key={b.id} value={b.id}>
                            {b.label}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  {gantryWeightClasses.length > 0 && (
                    <div className="field-row">
                      <label htmlFor="gw-weight-class">Y-Gantry Weight Class</label>
                      <select
                        id="gw-weight-class"
                        value={matchedWeightClass ? matchedWeightClass.id : "__custom__"}
                        onChange={(e) => {
                          const nextId = e.target.value;
                          if (nextId === "__custom__") return;
                          const cls = gantryWeightClasses.find((c) => c.id === nextId);
                          if (!cls) return;
                          update((d) => {
                            d.gantry.carriage_mass_g = cls.carriage_mass_g;
                            if (cls.suggested_bracket_material) {
                              d.gantry.bracket_material =
                                cls.suggested_bracket_material as BracketMaterialType;
                            }
                          }, `Gantry Weight Class → ${cls.short_name} (${Math.round(cls.carriage_mass_g)}g)`);
                        }}
                      >
                        {gantryWeightClasses.map((cls) => (
                          <option key={cls.id} value={cls.id}>
                            {cls.name}
                          </option>
                        ))}
                        {!matchedWeightClass && (
                          <option value="__custom__">
                            Custom ({Math.round(spec.gantry.carriage_mass_g)}g)
                          </option>
                        )}
                      </select>
                    </div>
                  )}

                  <div className="field-row">
                    <label htmlFor="gw-carriage-mass">XY-Joints &amp; Y-Carriages Mass (g)</label>
                    <GantryNumberControl
                      id="gw-carriage-mass"
                      field="carriageMass"
                      numberLabel="XY-Joints and Y-Carriages Mass in grams"
                      value={spec.gantry.carriage_mass_g}
                      onCommit={(value) =>
                        update((d) => {
                          d.gantry.carriage_mass_g = value;
                        }, `XY-Joints & Y-Carriages Mass → ${value} g`)
                      }
                    />
                  </div>
                </div>
              </details>
            </div>

            {/* Q4: Motors & Driver Power */}
            <div className="gw-q-block">
              <div className="gw-q-header">
                <span className="gw-q-prompt">What XY motors &amp; driver power do you run?</span>
                {renderCompareLink("motors_power", "Compare motors")}
              </div>

              <div className="field-row">
                <label htmlFor="gw-motor-model">XY Stepper Motor</label>
                <select
                  id="gw-motor-model"
                  value={selectedStepperValue}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    const chosen = steppers.find((s) => s.preset_id === nextId);
                    if (!chosen) return;
                    update((d) => {
                      d.kinematics.xy_stepper.preset_id = chosen.preset_id;
                      d.kinematics.xy_stepper.name = chosen.name;
                      d.kinematics.xy_stepper.holding_torque_nm = chosen.holding_torque_nm;
                      d.kinematics.xy_stepper.rated_current_a = chosen.rated_current_a;
                      d.kinematics.xy_stepper.torque_saturation_current_a =
                        chosen.torque_saturation_current_a;
                      d.kinematics.xy_stepper.run_current_a = chosen.run_current_a;
                      d.kinematics.xy_stepper.phase_resistance_ohm = chosen.phase_resistance_ohm;
                      d.kinematics.xy_stepper.inductance_mh = chosen.inductance_mh;
                      d.kinematics.xy_stepper.rotor_inertia_kg_m2 = chosen.rotor_inertia_kg_m2;
                      d.kinematics.xy_stepper.motor_mass_g = chosen.motor_mass_g;
                      d.kinematics.xy_stepper.steps_per_rev = chosen.steps_per_rev;
                      d.kinematics.xy_stepper.nema_size = chosen.nema_size ?? 17;
                      d.kinematics.xy_stepper.body_length_mm = chosen.body_length_mm ?? 48;
                      d.kinematics.xy_stepper.insulation_class = chosen.insulation_class ?? "B";
                      d.kinematics.xy_stepper.has_encoder = Boolean(chosen.has_encoder);
                    }, `XY Motor → ${chosen.name}`);
                  }}
                >
                  {selectedStepperValue === "__custom__" && (
                    <option value="__custom__">
                      {xyStepper.name} — {Math.round(xyStepper.motor_mass_g ?? 0)}g (Custom)
                    </option>
                  )}
                  {steppers.map((m) => (
                    <option key={m.preset_id} value={m.preset_id}>
                      {m.name} — {Math.round(m.motor_mass_g)}g
                    </option>
                  ))}
                </select>
                {Number.isFinite(xyStepper.holding_torque_nm) && Number.isFinite(xyStepper.inductance_mh) && (
                  <div className="motor-spec-strip">
                    <span>{xyStepper.holding_torque_nm.toFixed(2)} N·m</span>
                    <span>•</span>
                    <span>{xyStepper.inductance_mh.toFixed(2).replace(/0$/, "")} mH</span>
                    <span>•</span>
                    <span>{ratedCurrentA.toFixed(1)}A rated</span>
                    <span>•</span>
                    <span>{xyStepper.steps_per_rev === 400 ? "0.9°" : "1.8°"}</span>
                  </div>
                )}
              </div>

              <div className="field-row">
                <label htmlFor="gw-run-current">
                  <span>Drive Current (A)</span>
                  <span
                    className={`tension-hz-pill ${
                      currentPctOfRated > 100 ? "danger" : currentPctOfRated > 88 ? "warn" : ""
                    }`}
                  >
                    {currentPctOfRated}% of {ratedCurrentA.toFixed(1)}A
                  </span>
                </label>
                <GantryNumberControl
                  id="gw-run-current"
                  field="driveCurrent"
                  numberLabel="Drive Current in Amps"
                  value={runCurrentA}
                  onCommit={(value) =>
                    update((d) => {
                      d.kinematics.xy_stepper.run_current_a = value;
                    }, `Drive Current → ${value} A`)
                  }
                />
              </div>

              <div className="field-row">
                <label id="gw-bus-voltage-label">Driver Voltage (V)</label>
                <div
                  role="group"
                  aria-labelledby="gw-bus-voltage-label"
                  className="voltage-selector-row"
                >
                  <div className="voltage-preset-group">
                    {BUS_VOLTAGE_PRESETS.map((v) => (
                      <button
                        key={v}
                        type="button"
                        className={`voltage-pill-btn${
                          Math.abs(xyStepper.supply_voltage_v - v) < 0.5 ? " active" : ""
                        }`}
                        aria-pressed={Math.abs(xyStepper.supply_voltage_v - v) < 0.5}
                        onClick={() => {
                          if (Math.abs(xyStepper.supply_voltage_v - v) < 0.5) return;
                          update((d) => {
                            d.kinematics.xy_stepper.supply_voltage_v = v;
                          }, `Driver Voltage → ${v}V`);
                        }}
                      >
                        {v}V
                      </button>
                    ))}
                  </div>
                  <input
                    type="number"
                    aria-label="Driver Voltage in Volts"
                    className="tension-num-input"
                    min={12}
                    max={96}
                    step={1}
                    value={Math.round(xyStepper.supply_voltage_v)}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (!Number.isFinite(v) || v < 12 || v > 96) return;
                      update((d) => {
                        d.kinematics.xy_stepper.supply_voltage_v = v;
                      }, `Driver Voltage → ${v}V`);
                    }}
                  />
                </div>
              </div>
            </div>

            {/* Q5: Input Shaper */}
            <div className="gw-q-block">
              <div className="field-row">
                <label htmlFor="gw-input-shaper" className="gw-q-prompt">
                  What input shaper do you run?
                </label>
                <select
                  id="gw-input-shaper"
                  value={isGuidedShaper ? currentShaperId : "auto"}
                  onChange={(e) => {
                    const val = e.target.value as InputShaperType;
                    update((d) => {
                      d.kinematics.input_shaper = val;
                    }, `Input Shaper → ${val.toUpperCase()}`);
                  }}
                >
                  {GUIDED_SHAPERS.map((sh) => (
                    <option key={sh.id} value={sh.id}>
                      {sh.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>
        )}

        {/* STEP 4: TOOLHEAD & HOTEND */}
        {step === 3 && (
          <div className="section-card">
            <div className="section-title">
              <span>4. Toolhead &amp; Hotend</span>
            </div>
            <p className="gw-hint">
              Tell us which toolhead, extruder, cooling, bed probe, and hotend are on your X-axis.
            </p>

            {/* Q1: Toolhead */}
            <div className="gw-q-block">
              <div className="gw-q-header">
                <span className="gw-q-prompt">Which toolhead are you running?</span>
                {renderCompareLink("toolheads", "Compare toolheads")}
              </div>

              <div className="field-row">
                <label htmlFor="gw-toolhead-preset">Toolhead</label>
                <select
                  id="gw-toolhead-preset"
                  value={selectedToolheadValue}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    const chosen = toolheadPresets.find((tp) => tp.preset_id === nextId);
                    if (!chosen) return;
                    update((d) => {
                      applyToolheadPreset(d, chosen, catalog);
                    }, `Toolhead → ${chosen.name}`);
                  }}
                >
                  {!toolheadPresets.some((tp) => tp.preset_id === selectedToolheadValue) && (
                    <option value={selectedToolheadValue}>
                      {spec.toolhead.name} ({Math.round(spec.toolhead.total_mass_g)}g)
                    </option>
                  )}
                  {toolheadPresets.map((tp) => (
                    <option key={tp.preset_id} value={tp.preset_id}>
                      {tp.name} ({Math.round(tp.total_mass_g)}g)
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-row">
                <label htmlFor="gw-th-material">Toolhead Mount / Body Material</label>
                <select
                  id="gw-th-material"
                  value={spec.toolhead.mount_material ?? "abs_printed"}
                  onChange={(e) => {
                    const val = e.target.value as ToolheadMountMaterial;
                    update((d) => {
                      d.toolhead.mount_material = val;
                      d.toolhead.carriage_mount_material = val;
                      d.toolhead.body_material = val;
                      d.toolhead.hotend_mount_material = val;
                    }, `Toolhead Material → ${val}`);
                  }}
                >
                  {GUIDED_MOUNT_MATERIALS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-row">
                <label htmlFor="gw-th-construction">Toolhead Construction</label>
                <select
                  id="gw-th-construction"
                  value={spec.toolhead.body_construction ?? "compact_cage"}
                  onChange={(e) => {
                    const val = e.target.value as ToolheadConstructionType;
                    update((d) => {
                      d.toolhead.body_construction = val;
                      clearModelOverrideGroup(d, "toolhead_construction");
                    }, `Toolhead Construction → ${val.replace(/_/g, " ")}`);
                  }}
                >
                  {GUIDED_TOOLHEAD_CONSTRUCTIONS.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Q2: Extruder & Part Cooling */}
            <div className="gw-q-block">
              <div className="gw-q-prompt">What extruder &amp; part cooling do you use?</div>
              <div className="field-row">
                <label htmlFor="gw-extruder-preset">Extruder</label>
                <select
                  id="gw-extruder-preset"
                  value={spec.toolhead.extruder?.preset_id ?? "auto"}
                  onChange={(e) => {
                    const nextId = e.target.value as ExtruderPresetType;
                    const catItem = (catalog.extruders ?? []).find((x) => x.id === nextId);
                    update((d) => {
                      const preset = toolheadPresets.find((tp) => tp.preset_id === d.toolhead.preset_id);
                      applyToolheadExtruder(d, nextId, preset, catalog);
                    }, `Extruder → ${catItem?.short_name ?? nextId}`);
                  }}
                >
                  <option value="auto">
                    Toolhead Default ({sim?.geometry?.extruder?.short_name ?? "Auto"})
                  </option>
                  {(catalog.extruders ?? []).map((ex) => (
                    <option key={ex.id} value={ex.id}>
                      {ex.name} ({Math.round(ex.mass_g)}g)
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-row">
                <label id="gw-cooling-mode-label">Part Cooling Setup</label>
                <div className="gw-seg-row" role="group" aria-labelledby="gw-cooling-mode-label">
                  <button
                    type="button"
                    className={`btn gw-seg-btn${!isCpapActive ? " active" : ""}`}
                    aria-pressed={!isCpapActive}
                    onClick={() =>
                      update((d) => {
                        d.toolhead.cpap_blower_id = "none";
                        d.toolhead.shared_heatsink_cpap_duct = false;
                      }, "Part Cooling → Onboard Fans")
                    }
                  >
                    Onboard Fans
                  </button>
                  <button
                    type="button"
                    className={`btn gw-seg-btn${isCpapActive ? " active" : ""}`}
                    aria-pressed={isCpapActive}
                    onClick={() =>
                      update((d) => {
                        d.toolhead.cpap_blower_id =
                          d.toolhead.cpap_blower_id && d.toolhead.cpap_blower_id !== "none"
                            ? d.toolhead.cpap_blower_id
                            : "ws7040_24v";
                        d.toolhead.cpap_hose_id_mm = d.toolhead.cpap_hose_id_mm ?? 15;
                        d.toolhead.cpap_pwm_pct = d.toolhead.cpap_pwm_pct ?? 100;
                      }, "Part Cooling → Remote CPAP Blower")
                    }
                  >
                    Remote CPAP Blower
                  </button>
                </div>
              </div>

              {!isCpapActive ? (
                <div className="gw-followup field-row">
                  <label htmlFor="gw-part-cooling-cfm">Onboard Fan Airflow (CFM)</label>
                  <input
                    id="gw-part-cooling-cfm"
                    type="number"
                    min={1}
                    max={40}
                    step={0.5}
                    value={spec.toolhead.hotend.part_cooling_cfm ?? 10}
                    onChange={(e) => {
                      const v = Math.max(1, Math.min(40, Number(e.target.value) || 10));
                      update((d) => {
                        d.toolhead.hotend.part_cooling_cfm = v;
                      }, `Part Cooling → ${v} CFM`);
                    }}
                  />
                </div>
              ) : (
                <div className="gw-followup">
                  <div className="field-grid-2 wide-first">
                    <div className="field-row">
                      <label htmlFor="gw-cpap-blower">CPAP Blower</label>
                      <select
                        id="gw-cpap-blower"
                        value={cpapBlowerId}
                        onChange={(e) => {
                          const val = e.target.value as CpapBlowerType;
                          update((d) => {
                            d.toolhead.cpap_blower_id = val;
                          }, `CPAP Blower → ${CPAP_BLOWER_LABELS[val] || val}`);
                        }}
                      >
                        {(["ws7040_24v", "wm9290_24v", "wm7575_220vac"] as const).map((id) => (
                          <option key={id} value={id}>
                            {CPAP_BLOWER_LABELS[id]}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field-row">
                      <label htmlFor="gw-cpap-hose">Hose ID (mm)</label>
                      <select
                        id="gw-cpap-hose"
                        value={spec.toolhead.cpap_hose_id_mm ?? 15}
                        onChange={(e) => {
                          const mm = Number(e.target.value) || 15;
                          update((d) => {
                            d.toolhead.cpap_hose_id_mm = mm;
                          }, `CPAP Hose → ${mm} mm`);
                        }}
                      >
                        {[15, 16, 19, 22].map((mm) => (
                          <option key={mm} value={mm}>
                            {mm} mm
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                  <label className="checkbox-row">
                    <input
                      id="gw-cpap-shared-heatsink"
                      type="checkbox"
                      checked={Boolean(spec.toolhead.shared_heatsink_cpap_duct)}
                      onChange={(e) => {
                        const checked = e.target.checked;
                        update((d) => {
                          d.toolhead.shared_heatsink_cpap_duct = checked;
                        }, `Shared CPAP Heatsink Bleed → ${checked ? "Yes" : "No"}`);
                      }}
                    />
                    <span>Shared CPAP bleed cools hotend heatsink</span>
                  </label>
                </div>
              )}
            </div>

            {/* Q3: Bed Probe & Umbilical */}
            <div className="gw-q-block">
              <div className="gw-q-header">
                <span className="gw-q-prompt">What bed probe &amp; umbilical do you use?</span>
                {renderCompareLink("probes_mounts", "Compare probes")}
              </div>

              <div className="field-row">
                <label htmlFor="gw-z-probe">Z-Probe / Carriage Mount</label>
                <select
                  id="gw-z-probe"
                  value={currentZProbe}
                  onChange={(e) => {
                    const val = e.target.value as ZProbeType;
                    const lbl = GUIDED_Z_PROBES.find((p) => p.id === val)?.label ?? val;
                    update((d) => {
                      d.toolhead.z_probe_type = val;
                      clearModelOverrideGroup(d, "z_probe");
                    }, `Z-Probe → ${lbl}`);
                  }}
                >
                  {GUIDED_Z_PROBES.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
                {currentZProbeMeta && <p className="gw-hint">{currentZProbeMeta.hint}</p>}
              </div>

              <div className="field-row">
                <label htmlFor="gw-umbilical-type">Toolhead Wiring / Umbilical</label>
                <select
                  id="gw-umbilical-type"
                  value={spec.toolhead.umbilical_type ?? "standard"}
                  onChange={(e) => {
                    const val = e.target.value as UmbilicalType;
                    update((d) => {
                      d.toolhead.umbilical_type = val;
                    }, `Umbilical → ${val.replace(/_/g, " ")}`);
                  }}
                >
                  {GUIDED_UMBILICAL_TYPES.map((u) => (
                    <option key={u.id} value={u.id}>
                      {u.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Q4: Hotend, Nozzle & Heater (Preserves #gw-hotend-preset test contract) */}
            <div className="gw-q-block">
              <div className="gw-q-header">
                <span className="gw-q-prompt">What hotend &amp; nozzle are installed?</span>
                {renderCompareLink("hotends", "Compare hotends")}
              </div>

              <div className="field-row">
                <label htmlFor="gw-hotend-preset">Hotend</label>
                <select
                  id="gw-hotend-preset"
                  value={installedHotend ?? "__installed__"}
                  disabled={hotendAlternatives.length === 0}
                  aria-describedby={hotendAlternatives.length === 0 ? "gw-hotend-availability" : undefined}
                  onChange={(e) => {
                    const chosen = hotendAlternatives.find((hp) => hp.id === e.target.value);
                    if (!chosen) return;
                    update(
                      (draft) => applyHotendPreset(draft, chosen, catalog),
                      `Hotend → ${chosen.short_name || chosen.name}`
                    );
                  }}
                >
                  <option value={installedHotend ?? "__installed__"}>
                    {currentHotend?.short_name || spec.toolhead.hotend.name || "Custom hotend"} (installed
                    {currentHotend ? "" : ", fit unverified"})
                  </option>
                  {hotendAlternatives.map((hp) => {
                    const note = hotendMountNote(spec, hp, catalog);
                    return (
                      <option key={hp.id} value={hp.id}>
                        {hp.short_name || hp.name}
                        {note ? ` · ${note}` : ""}
                      </option>
                    );
                  })}
                </select>
              </div>
              {hotendAlternatives.length === 0 && (
                <p className="gw-hint" id="gw-hotend-availability">
                  No compatible hotend replacement is listed for {spec.toolhead.name}.
                </p>
              )}

              <div className="field-grid-2">
                <div className="field-row">
                  <label htmlFor="gw-nozzle-size">Nozzle (mm)</label>
                  <select
                    id="gw-nozzle-size"
                    value={spec.toolhead.hotend.nozzle_diameter_mm}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      update((d) => {
                        d.toolhead.hotend.nozzle_diameter_mm = val;
                      }, `Nozzle → ${val} mm`);
                    }}
                  >
                    {NOZZLE_SIZES.map((sz) => (
                      <option key={sz} value={sz}>
                        {sz} mm
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field-row">
                  <label htmlFor="gw-nozzle-mat">Nozzle Material</label>
                  <select
                    id="gw-nozzle-mat"
                    value={spec.toolhead.hotend.nozzle_material || "brass_c360"}
                    onChange={(e) => {
                      const val = e.target.value;
                      const lbl = GUIDED_NOZZLE_MATERIALS.find((m) => m.id === val)?.label ?? val;
                      update((d) => {
                        d.toolhead.hotend.nozzle_material = val;
                      }, `Nozzle Material → ${lbl}`);
                    }}
                  >
                    {GUIDED_NOZZLE_MATERIALS.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="field-row">
                <label htmlFor="gw-heater-w">Hotend Heater (W)</label>
                <input
                  id="gw-heater-w"
                  type="number"
                  min={25}
                  max={250}
                  step={5}
                  value={Math.round(spec.toolhead.hotend.heater_power_w)}
                  onChange={(e) => {
                    const val = Math.max(25, Math.min(250, Number(e.target.value) || 60));
                    update((d) => {
                      d.toolhead.hotend.heater_power_w = val;
                    }, `Heater → ${val}W`);
                  }}
                />
              </div>
            </div>
          </div>
        )}

        {/* STEP 5: BED & Z-AXIS */}
        {step === 4 && (
          <div className="section-card">
            <div className="section-title">
              <span>5. Bed &amp; Z-Axis</span>
            </div>
            <p className="gw-hint">
              Final machine setup step: confirm your Z-axis hardware, build plate, and bed mounting
              before we jump into simulations and comparisons.
            </p>

            {/* Q1: Z-Axis */}
            <div className="gw-q-block">
              <div className="gw-q-header">
                <span className="gw-q-prompt">How does your Z-axis move?</span>
                {renderCompareLink("bed_z", "Compare bed & Z")}
              </div>

              <div className="field-row">
                <label htmlFor="gw-z-drive">Z-Axis Architecture</label>
                <select
                  id="gw-z-drive"
                  value={spec.bed.z_drive}
                  onChange={(e) => {
                    const val = e.target.value as PrinterSpecData["bed"]["z_drive"];
                    update((d) => {
                      syncZArchitectureDefaults(d, val);
                    }, `Z-Drive → ${Z_DRIVE_LABELS[val] || val}`);
                  }}
                >
                  {Object.entries(Z_DRIVE_LABELS).map(([k, lbl]) => (
                    <option key={k} value={k}>
                      {lbl}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-row">
                <label htmlFor="gw-z-leadscrew">Z Drive Mechanism</label>
                <select
                  id="gw-z-leadscrew"
                  value={spec.bed.z_leadscrew_type ?? "auto"}
                  onChange={(e) => {
                    const val = e.target.value as ZLeadscrewType;
                    const lbl = GUIDED_Z_DRIVE_MECHANISMS.find((z) => z.id === val)?.label ?? val;
                    update((d) => {
                      d.bed.z_leadscrew_type = val;
                      clearModelOverrideGroup(d, "z_drive_mechanism");
                    }, `Z Drive Mechanism → ${lbl}`);
                  }}
                >
                  {visibleZDrives.map((z) => (
                    <option key={z.id} value={z.id}>
                      {z.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-row">
                <label htmlFor="gw-z-rail">Z Linear Rails / Guideway</label>
                <select
                  id="gw-z-rail"
                  value={spec.bed.z_rail_profile ?? "mgn12_rail"}
                  onChange={(e) => {
                    const val = e.target.value as ZRailProfileType;
                    const lbl = GUIDED_Z_RAIL_PROFILES.find((r) => r.id === val)?.label ?? val;
                    update((d) => {
                      d.bed.z_rail_profile = val;
                    }, `Z Rails → ${lbl}`);
                  }}
                >
                  {GUIDED_Z_RAIL_PROFILES.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Q2: Bed Plate */}
            <div className="gw-q-block">
              <div className="gw-q-prompt">What is your bed plate made of?</div>
              <div className="field-row">
                <label htmlFor="gw-bed-thickness">Bed Plate Thickness (mm)</label>
                <div className="voltage-selector-row">
                  <div className="voltage-preset-group" role="group" aria-label="Common bed thicknesses">
                    {BED_THICKNESS_PRESETS.map((mm) => (
                      <button
                        key={mm}
                        type="button"
                        className={`voltage-pill-btn${Math.abs(spec.bed.plate_thickness_mm - mm) < 0.25 ? " active" : ""}`}
                        aria-pressed={Math.abs(spec.bed.plate_thickness_mm - mm) < 0.25}
                        onClick={() =>
                          update((d) => {
                            d.bed.plate_thickness_mm = mm;
                          }, `Bed Thickness → ${mm} mm`)
                        }
                      >
                        {mm} mm
                      </button>
                    ))}
                  </div>
                  <input
                    id="gw-bed-thickness"
                    type="number"
                    className="tension-num-input"
                    min={2}
                    max={20}
                    step={1}
                    value={spec.bed.plate_thickness_mm}
                    onChange={(e) => {
                      const val = Math.max(2, Math.min(20, Number(e.target.value) || 8));
                      update((d) => {
                        d.bed.plate_thickness_mm = val;
                      }, `Bed Thickness → ${val} mm`);
                    }}
                  />
                </div>
              </div>

              <div className="field-row">
                <label htmlFor="gw-bed-material">Bed Plate Material</label>
                <select
                  id="gw-bed-material"
                  value={spec.bed.plate_material || "mic6_aluminum"}
                  onChange={(e) => {
                    const val = e.target.value;
                    const lbl = GUIDED_BED_PLATE_MATERIALS.find((m) => m.id === val)?.label ?? val;
                    update((d) => {
                      d.bed.plate_material = val;
                    }, `Bed Material → ${lbl}`);
                  }}
                >
                  {!GUIDED_BED_PLATE_MATERIALS.some((m) => m.id === spec.bed.plate_material) && (
                    <option value={spec.bed.plate_material}>{spec.bed.plate_material}</option>
                  )}
                  {GUIDED_BED_PLATE_MATERIALS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-grid-2">
                <div className="field-row">
                  <label htmlFor="gw-bed-temp">Bed Temp (°C)</label>
                  <input
                    id="gw-bed-temp"
                    type="number"
                    min={25}
                    max={130}
                    step={5}
                    value={Math.round(spec.bed.target_temp_c ?? 60)}
                    onChange={(e) => {
                      const v = Math.max(25, Math.min(130, Number(e.target.value) || 60));
                      update((d) => {
                        d.bed.target_temp_c = v;
                      }, `Bed Temp → ${v}°C`);
                    }}
                  />
                </div>
                <div className="field-row">
                  <label htmlFor="gw-bed-heater">Bed Heater (W)</label>
                  <input
                    id="gw-bed-heater"
                    type="number"
                    min={50}
                    max={3000}
                    step={50}
                    value={Math.round(spec.bed.heater_power_w ?? 600)}
                    onChange={(e) => {
                      const v = Math.max(50, Math.min(3000, Number(e.target.value) || 600));
                      update((d) => {
                        d.bed.heater_power_w = v;
                      }, `Bed Heater → ${v}W`);
                    }}
                  />
                </div>
              </div>
            </div>

            {/* Q3: Bed Mounting */}
            <div className="gw-q-block">
              <div className="field-row">
                <label htmlFor="gw-bed-mount" className="gw-q-prompt">
                  How is your bed plate mounted?
                </label>
                <select
                  id="gw-bed-mount"
                  value={currentBedMount}
                  onChange={(e) => {
                    const val = e.target.value as BedMountType;
                    const lbl = GUIDED_BED_MOUNTS.find((m) => m.id === val)?.label ?? val;
                    update((d) => {
                      d.bed.mount_type = val;
                      clearModelOverrideGroup(d, "bed_mount");
                    }, `Bed Mount → ${lbl}`);
                  }}
                >
                  {GUIDED_BED_MOUNTS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
                {currentBedMountMeta && <p className="gw-hint">{currentBedMountMeta.tacoNote}</p>}
              </div>
            </div>

            {shouldOfferLockBaseline && (
              <div className="gw-q-block">
                <p className="gw-hint">
                  Clicking <strong>Lock In &amp; Simulate →</strong> below pins this exact
                  configuration as <strong>My Current Machine</strong> so Step 6 compares every
                  toolhead, panel, and upgrade directly against your real printer.
                </p>
              </div>
            )}
          </div>
        )}

        {/* STEP 6: SIMULATE & COMPARE HUB + UPGRADE SUMMARY */}
        {step === 5 && (
          <div className="section-card">
            <div className="section-title">
              <span>6. What Do You Want to Simulate?</span>
              {loading && <span className="badge-pill info">Updating…</span>}
            </div>

            {/* Your Current Machine Snapshot */}
            <div className="gw-machine-summary">
              <div className="gw-machine-summary-head">
                <span className="gw-machine-summary-title">Your Current Machine</span>
                <span className="badge-pill">Baseline: {baselineLabel || "Stock"}</span>
              </div>
              <ul className="gw-machine-list">
                {machineSummary.map((item) => (
                  <li key={item.label}>
                    <button
                      type="button"
                      className="gw-machine-row-btn"
                      onClick={() => setStep(item.step)}
                      title={`Edit ${item.label} in Step ${item.step + 1}`}
                    >
                      <span className="gw-machine-row-label">{item.label}</span>
                      <span className="gw-machine-row-val">{item.value}</span>
                    </button>
                  </li>
                ))}
              </ul>
              {specChanges.length > 0 && onPinCurrentAsBaseline && (
                <div className="gw-machine-baseline-row">
                  <span className="gw-hint">
                    Customized from {baselineLabel || "Stock"} ({specChanges.length} changed).
                  </span>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={() => onPinCurrentAsBaseline("My Current Machine")}
                  >
                    Lock in as My Machine
                  </button>
                </div>
              )}
            </div>

            {/* Interactive "What do you want to simulate?" Category Cards */}
            <div className="sub-block">
              <div className="sub-block-title">Compare Upgrades &amp; What-Ifs</div>
              <p className="gw-hint">
                Pick any part of your printer to simulate multiple alternatives side by side against
                your current machine.
              </p>
              <div className="gw-sim-grid">
                {compareCategories.map((cat) => (
                  <button
                    key={cat.id}
                    type="button"
                    className="gw-sim-card"
                    disabled={!canCompareLive}
                    onClick={() => openCategoryCompare(cat.id)}
                  >
                    <div className="gw-sim-card-head">
                      <span className="gw-sim-card-title">{cat.title}</span>
                      <span className="badge-pill">{cat.optionCount}</span>
                    </div>
                    <span className="gw-sim-card-sub">{cat.subtitle}</span>
                    <span className="gw-sim-card-cur">Now: {cat.currentSummary}</span>
                  </button>
                ))}
              </div>
              {compareCategories.length > 0 && (
                <button
                  type="button"
                  className="btn gw-sim-print-btn"
                  disabled={!canCompareLive}
                  onClick={() =>
                    openCategoryCompare(
                      goal === "flow" && compareCategories.some((c) => c.id === "hotends")
                        ? "hotends"
                        : compareCategories.some((c) => c.id === "toolheads")
                          ? "toolheads"
                          : compareCategories[0].id,
                      true
                    )
                  }
                >
                  Simulate &amp; Time on a Real Print (G-code)…
                </button>
              )}
            </div>

            {/* Live Performance Summary vs Baseline */}
            <div className="sub-block">
              <div className="sub-block-title">Performance vs {baselineLabel || "Baseline"}</div>
              {sim && baselineSim ? (
                <div className="kpi-grid">
                  <div className="kpi-box">
                    <div className="kpi-label">Score</div>
                    <div className="kpi-val">{curScore.toFixed(1)}</div>
                    <span
                      className={`badge-pill ${formatDeltaPct(curScore, baseScore, true).cls}`}
                    >
                      {formatDeltaPct(curScore, baseScore, true).text} vs baseline
                    </span>
                  </div>
                  <div className="kpi-box">
                    <div className="kpi-label">Safe Accel</div>
                    <div className="kpi-val">
                      {Math.round(curAccel).toLocaleString()} mm/s²
                    </div>
                    <span
                      className={`badge-pill ${formatDeltaPct(curAccel, baseAccel, true).cls}`}
                    >
                      {formatDeltaPct(curAccel, baseAccel, true).text}
                    </span>
                  </div>
                  <div className="kpi-box">
                    <div className="kpi-label">Max Flow</div>
                    <div className="kpi-val">{curFlow.toFixed(1)} mm³/s</div>
                    <span
                      className={`badge-pill ${formatDeltaPct(curFlow, baseFlow, true).cls}`}
                    >
                      {formatDeltaPct(curFlow, baseFlow, true).text}
                    </span>
                  </div>
                  <div className="kpi-box">
                    <div className="kpi-label">BOM Cost</div>
                    <div className="kpi-val">{formatUsd(curCost)}</div>
                    {curCost == null && knownSubtotal != null && (
                      <span className="kpi-sub">Known subtotal {formatUsd(knownSubtotal, 2)}</span>
                    )}
                    {costDelta && <span className={`badge-pill ${costDelta.cls}`}>{costDelta.text}</span>}
                  </div>
                </div>
              ) : (
                <p className="gw-hint">Waiting for simulation results…</p>
              )}
            </div>

            {upgradeInputsCurrent && sim && baselineSim && (
              <AppliedUpgradeParts
                current={{ sim, bom }}
                baseline={{ sim: baselineSim, bom: baselineBom }}
                baselineLabel={baselineLabel}
                goal={goal}
                catalog={catalog}
              />
            )}

            {(reviewProblems.length > 0 || skipped.length > 0) && (
              <div className="sub-block" data-upgrade-region>
                <div className="sub-block-title">Top Diagnosed Bottlenecks</div>
                {reviewProblems.slice(0, 3).map((prob) => (
                  <div key={prob.id} className="gw-bottleneck-row">
                    <div className="gw-bottleneck-text">
                      <strong>{prob.title}</strong>
                      <span className="gw-bottleneck-pct">{prob.metric}</span>
                    </div>
                    {sim && hasUpgradeSuggestion(prob) && (
                      <ProblemUpgradeChooser
                        problem={prob}
                        sim={sim}
                        spec={spec}
                        baseline={
                          baselineSim
                            ? { sim: baselineSim, bom: baselineBom, label: baselineLabel }
                            : null
                        }
                        catalog={catalog}
                        bom={bom}
                        goal={goal}
                        inputsCurrent={upgradeInputsCurrent}
                        onPreviewSpec={onPreviewSpec}
                        onApplySpec={onSpecChange}
                      />
                    )}
                    <div className="gw-bottleneck-actions">
                      <button
                        type="button"
                        className="chip-btn"
                        onClick={() => setStep(prob.step)}
                      >
                        {prob.stepLabel}
                      </button>
                    </div>
                  </div>
                ))}
                <SkippedUpgrades />
              </div>
            )}

            <div className="sub-block">
              <div className="sub-block-title">Explore further</div>
              <div className="gw-review-actions">
                <button
                  type="button"
                  className="btn"
                  onClick={() => onStudioModeChange("standard")}
                >
                  Fine-tune in Standard Studio
                </button>
                <p className="gw-graduate-note">
                  Want belt tension curves, Klipper input-shaper graphs, or advanced drive tuning?
                  Standard Studio unlocks them while keeping your exact build.
                  {onOpenSettingsSearch && (
                    <>
                      {" "}
                      Or press <kbd className="topbar-kbd">⌘K</kbd> anytime to jump to any setting.
                    </>
                  )}
                </p>
                <button type="button" className="gw-escape-link" onClick={() => setStep(0)}>
                  Edit my machine from step 1
                </button>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Interactive Branching Question Walkthrough Popup */}
      {walkthrough.open && (
        <GuidedWalkthroughModal
          catalog={catalog}
          spec={spec}
          sim={sim}
          selectedPreset={selectedPreset}
          filamentId={filamentId}
          goal={goal}
          baselineLabel={baselineLabel}
          hasEditsFromBaseline={specChanges.length > 0}
          loading={loading}
          initialQuestionId={walkthrough.initialQuestionId}
          onSelectPreset={onSelectPreset}
          onOpenBaseMachineChooser={onOpenBaseMachineChooser}
          onOpenKlipperImport={onOpenKlipperImport}
          onFilamentChange={onFilamentChange}
          onSpecChange={onSpecChange}
          onPinCurrentAsBaseline={onPinCurrentAsBaseline}
          onLaunchCompare={(categoryId, openPrint) => {
            setWalkthrough((prev) => ({ ...prev, open: false }));
            setStep(5);
            if (canCompareLive) {
              setActiveCompare({ categoryId, openPrint });
            }
          }}
          onClose={() => setWalkthrough((prev) => ({ ...prev, open: false }))}
        />
      )}

      {/* On-demand Comparison Modal for any category */}
      {activeCompare && activeCompareCategory && sim && (
        <GuidedCompareModal
          category={activeCompareCategory}
          spec={spec}
          sim={sim}
          bom={bom}
          baseline={
            baselineSim
              ? { sim: baselineSim, bom: baselineBom, label: baselineLabel }
              : null
          }
          catalog={catalog}
          goal={goal}
          initialOpenPrint={activeCompare.openPrint}
          onPreviewSpec={onPreviewSpec}
          onApplySpec={onSpecChange}
          onClose={() => setActiveCompare(null)}
        />
      )}

      {/* Sticky Wizard Footer */}
      <div className="gw-footer">
        {step === WIZARD_STEPS.length - 1 ? (
          <>
            <button type="button" className="btn primary" onClick={onOpenSavedBuilds}>
              Save build
            </button>
            <button
              type="button"
              className="btn"
              disabled={!baselineSim || !upgradeInputsCurrent}
              onClick={onOpenCompareDrawer}
            >
              Compare
            </button>
            <button type="button" className="btn" onClick={onCopyShareLink}>
              {shareCopied ? "Copied ✓" : "Share link"}
            </button>
          </>
        ) : step === 4 ? (
          <>
            <button
              type="button"
              className="btn"
              onClick={() => setStep(3)}
            >
              ← Back
            </button>
            <button
              type="button"
              className="gw-escape-link"
              onClick={() => (shouldOfferLockBaseline ? setStep(5) : onStudioModeChange("standard"))}
              title={
                shouldOfferLockBaseline
                  ? "Skip pinning baseline and go straight to Simulate & Compare"
                  : "Exit Guided Mode and open Standard Studio"
              }
            >
              {shouldOfferLockBaseline ? "Keep Stock Baseline" : "Standard Studio"}
            </button>
            <button
              type="button"
              className="btn primary"
              onClick={handleFinishSetupStep}
            >
              {shouldOfferLockBaseline ? "Lock In & Simulate →" : "Next: Simulate →"}
            </button>
          </>
        ) : (
          <>
            <button
              type="button"
              className="btn"
              disabled={step === 0}
              onClick={() => setStep((s) => Math.max(0, s - 1))}
            >
              ← Back
            </button>
            <button
              type="button"
              className="gw-escape-link"
              onClick={() => onStudioModeChange("standard")}
              title="Exit Guided Mode and open Standard Studio"
            >
              Standard Studio
            </button>
            <button
              type="button"
              className="btn primary"
              onClick={() => setStep((s) => Math.min(WIZARD_STEPS.length - 1, s + 1))}
            >
              Next →
            </button>
          </>
        )}
      </div>
    </aside>
  );
};

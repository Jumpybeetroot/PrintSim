import React, { useEffect, useId, useMemo, useState } from "react";
import { bedTargetLabel } from "../utils/displayText";
import type {
  ApplyPrinterSpec,
  BedMountType,
  BeltType,
  BenchSurfaceType,
  BracketMaterialType,
  BracingType,
  CatalogResponse,
  ChamberHeaterType,
  CornerJointType,
  FrameFeetType,
  FrontBraceType,
  GantryHardwareKitType,
  InputShaperType,
  PanelSpacerMode,
  PrinterSpecData,
  RailPreloadType,
  SimulationResponse,
  SuspensionLineType,
  TopBraceType,
  ZLeadscrewType,
  ZProbeType,
} from "../types";
import {
  BRACING_LABELS,
  CHAMBER_HEATER_LABELS,
  FRONT_BRACE_LABELS,
  TOP_BRACE_LABELS,
} from "../constants/printerLabels";
import {
  GUIDED_BEDSLINGER_SIZE_PRESETS,
  GUIDED_BENCH_SURFACES,
  GUIDED_CORNER_JOINTS,
  GUIDED_FEET_OPTIONS,
  GUIDED_GASKET_MATERIALS,
  GUIDED_MOUNT_MATERIALS,
  GUIDED_NOZZLE_MATERIALS,
  GUIDED_PANEL_MATERIALS,
  GUIDED_PANEL_SPACER_MODES,
  GUIDED_RAIL_PRELOADS,
  GUIDED_RIGID_SPACER_MATERIALS,
  GUIDED_SHAPERS,
  GUIDED_SUSPENSION_LINES,
  GUIDED_TRIDENT_SIZE_PRESETS,
  GUIDED_V24_SIZE_PRESETS,
  GUIDED_Z_DRIVE_MECHANISMS,
  GUIDED_Z_PROBES,
  isExperimentalGuidedMotor,
  type GuidedFrameSizePreset,
} from "../constants/guidedOptions";
import {
  WALKTHROUGH_FAMILIES,
  computeWalkthroughQuestions,
  filterPresetsForFamily,
  inferWalkthroughFamily,
  narrowBedMountsForProbe,
  narrowGantryKitsForDrive,
  narrowToolheadPresets,
  type ToolheadCoolingFilter,
  type ToolheadExtruderFilter,
  type WalkthroughFamilyId,
  type WalkthroughQuestionId,
} from "../utils/guidedWalkthrough";
import {
  listGuidedCompareCategories,
  summarizeCurrentMachine,
  type GuidedCompareCategoryId,
} from "../utils/guidedComparisons";
import type { WizardGoal } from "../utils/guidedDiagnostics";
import {
  applyGantryHardwareKit,
  syncDriveModeWithHardwareKit,
} from "../utils/kitPresets";
import { applyToolheadPreset } from "../utils/toolheadPresets";
import {
  applyHotendPreset,
  compatibleHotendPresets,
  hotendMountNote,
  installedHotendId,
  resolveHotendToolheadPreset,
} from "../utils/hotendPresets";
import { inferAutoXBeamMaterial } from "../utils/beamMaterials";
import { achievableAccelMmS2, shaperResonanceHz } from "../utils/simMetrics";
import { clearModelOverrideGroup } from "./ModelOverrideControl";
import { GantryNumberControl } from "./GantryNumberControl";
import { GuidedGoalControls } from "./GuidedGoalControls";
import { UpgradeDialog } from "./UpgradeDialog";

export interface GuidedWalkthroughModalProps {
  catalog: CatalogResponse;
  spec: PrinterSpecData;
  sim: SimulationResponse | null;
  selectedPreset: string;
  filamentId: string;
  goal: WizardGoal;
  onGoalChange: (goal: WizardGoal) => void;
  inputsCurrent: boolean;
  onShowLimits: () => void;
  onShowMachine: () => void;
  baselineLabel: string;
  hasEditsFromBaseline: boolean;
  loading: boolean;
  initialQuestionId?: WalkthroughQuestionId;
  onSelectPreset?: (presetId: string) => Promise<boolean>;
  onOpenBaseMachineChooser: () => void;
  onOpenKlipperImport?: () => void;
  onFilamentChange: (id: string) => void;
  onSpecChange: ApplyPrinterSpec;
  onPinCurrentAsBaseline?: (customLabel?: string) => void;
  onLaunchCompare: (categoryId: GuidedCompareCategoryId, openPrint?: boolean) => void;
  onClose: () => void;
}

const PANEL_THICKNESS_PILLS = [2, 3, 4, 5, 6];
const VOLTAGE_PILLS = [24, 36, 48, 60];
const PULLEY_PILLS = [16, 20, 24];
const NOZZLE_PILLS = [0.25, 0.4, 0.5, 0.6, 0.8];
const BED_THICKNESS_PILLS = [6, 8, 10];
const BED_TEMP_PILLS = [undefined, 60, 80, 100, 110];
const CHAMBER_TEMP_PILLS = [25, 45, 55, 65, 75];

const PROBE_CARDS: Array<{ id: ZProbeType; label: string; tag: string; hint: string }> = [
  { id: "beacon_revh", label: "Beacon RevH", tag: "Static Eddy", hint: "Rigid fixed mount, zero carriage play." },
  { id: "cartographer_v3", label: "Cartographer v3", tag: "Static Eddy", hint: "Rigid fixed eddy probe with onboard ADXL." },
  { id: "klicky_inductive", label: "Klicky / Inductive", tag: "Fixed Carriage", hint: "Standard dockable or inductive Z probe." },
  { id: "cnc_tap", label: "CNC Voron Tap", tag: "Nozzle Probe", hint: "Sliding CNC Tap carriage (moderate flex)." },
  { id: "printed_tap", label: "Printed Voron Tap", tag: "Nozzle Probe", hint: "Printed Tap carriage (lower stiffness & CoG shift)." },
];

function cloneSpec(spec: PrinterSpecData): PrinterSpecData {
  return JSON.parse(JSON.stringify(spec)) as PrinterSpecData;
}

export const GuidedWalkthroughModal: React.FC<GuidedWalkthroughModalProps> = ({
  catalog,
  spec,
  sim,
  selectedPreset,
  filamentId,
  goal,
  onGoalChange,
  inputsCurrent,
  onShowLimits,
  onShowMachine,
  baselineLabel,
  hasEditsFromBaseline,
  loading,
  initialQuestionId = "printer_family",
  onSelectPreset,
  onOpenBaseMachineChooser,
  onOpenKlipperImport,
  onFilamentChange,
  onSpecChange,
  onPinCurrentAsBaseline,
  onLaunchCompare,
  onClose,
}) => {
  const [family, setFamily] = useState<WalkthroughFamilyId>(() =>
    inferWalkthroughFamily(spec, selectedPreset, catalog)
  );
  const [questionId, setQuestionId] = useState<WalkthroughQuestionId>(initialQuestionId);
  const [coolingFilter, setCoolingFilter] = useState<ToolheadCoolingFilter>("all");
  const [extruderFilter, setExtruderFilter] = useState<ToolheadExtruderFilter>("all");
  const [selecting, setSelecting] = useState(false);

  const motorSelectId = useId();
  const filamentSelectId = useId();
  const xRailSelectId = useId();
  const yRailSelectId = useId();
  const preloadSelectId = useId();
  const zMechSelectId = useId();
  const topBraceSelectId = useId();
  const frontBraceSelectId = useId();
  const spacerMatSelectId = useId();
  const spacerThickId = useId();
  const suspLineId = useId();
  const benchSurfId = useId();
  const suspLenId = useId();

  const questions = useMemo(() => computeWalkthroughQuestions(spec), [spec]);

  // If dynamic branching removes the active question (e.g. switching to Open Frame), keep index valid
  const currentIdx = useMemo(() => {
    const idx = questions.findIndex((q) => q.id === questionId);
    return idx >= 0 ? idx : Math.min(questions.length - 1, 0);
  }, [questions, questionId]);
  const currentQ = questions[currentIdx];

  useEffect(() => {
    if (!questions.some((q) => q.id === questionId) && questions[0]) {
      setQuestionId(questions[0].id);
    }
  }, [questions, questionId]);

  const update = (mutator: (draft: PrinterSpecData) => void, changeLabel?: string) => {
    const next = cloneSpec(spec);
    mutator(next);
    onSpecChange(next, changeLabel);
  };

  const isBoxFrame = spec.architecture === "corexy" || spec.architecture === "box_cartesian";
  const isCoreXY = spec.architecture === "corexy";
  const isFlyingGantry = spec.bed.z_drive === "belted_quad_z";
  const panelMounting: "none" | "clip_enclosure" | "bolted_structural" = !spec.frame.enclosed_panels
    ? "none"
    : spec.frame.panel_mounting || "bolted_structural";
  const topPanelInstalled = spec.frame.top_panel !== false;
  const panelSpacerMode: PanelSpacerMode = spec.frame.panel_spacer_mode ?? "none";
  const panelSpacerMat =
    spec.frame.panel_spacer_material ||
    (panelSpacerMode === "soft_gasket"
      ? "epdm_foam_gasket"
      : panelSpacerMode === "bolt_standoffs"
        ? "aluminum_6061_t6"
        : "g10_fr4");

  const familyPresets = useMemo(
    () => filterPresetsForFamily(catalog.presets ?? [], family),
    [catalog.presets, family]
  );

  const modelSelected = familyPresets.some((p) => p.id === selectedPreset);
  const needsModel = currentQ.id === "printer_model" && !modelSelected;

  const sizePresets: GuidedFrameSizePreset[] | null = isBoxFrame
    ? isFlyingGantry
      ? GUIDED_V24_SIZE_PRESETS
      : GUIDED_TRIDENT_SIZE_PRESETS
    : spec.architecture === "cartesian_bedslinger"
      ? GUIDED_BEDSLINGER_SIZE_PRESETS
      : null;

  const buildVol = spec.kinematics.build_volume_mm ?? [
    spec.frame.width_mm,
    spec.frame.depth_mm,
    spec.frame.height_mm,
  ];
  const activeSizeId = sizePresets
    ? (sizePresets.find(
        (p) => Math.round(buildVol[0]) === p.build[0] && Math.round(buildVol[1]) === p.build[1]
      )?.id ?? null)
    : null;

  const profiles = catalog.profiles ?? [];
  const railProfiles = profiles.filter((p) => p.id.includes("rail") || p.id.includes("rod"));
  const steppers = useMemo(
    () => (catalog.steppers ?? []).filter((s) => !isExperimentalGuidedMotor(s)),
    [catalog.steppers]
  );
  const xyStepper = spec.kinematics.xy_stepper;
  const ratedCurrentA = xyStepper.rated_current_a || 2.0;
  const runCurrentA = xyStepper.run_current_a ?? Math.min(ratedCurrentA, 1.2);

  const narrowedKits = useMemo(
    () => narrowGantryKitsForDrive(catalog.gantry_hardware_kits ?? [], spec.gantry.drive_mode),
    [catalog.gantry_hardware_kits, spec.gantry.drive_mode]
  );

  const currentRailMount = spec.gantry.dual_x_rails
    ? "dual_top_bottom"
    : spec.gantry.x_rail_mount ?? "front";
  const narrowedToolheads = useMemo(
    () =>
      narrowToolheadPresets(
        catalog.toolhead_presets ?? [],
        coolingFilter,
        extruderFilter,
        currentRailMount
      ),
    [catalog.toolhead_presets, coolingFilter, extruderFilter, currentRailMount]
  );
  const selectedToolheadId =
    resolveHotendToolheadPreset(spec, catalog)?.preset_id ?? spec.toolhead.preset_id ?? "";

  const compatibleHotends = useMemo(
    () => compatibleHotendPresets(spec, catalog),
    [spec, catalog]
  );
  const currentHotendId = installedHotendId(spec, catalog);

  const narrowedBedMounts = useMemo(
    () => narrowBedMountsForProbe(spec.toolhead.z_probe_type),
    [spec.toolhead.z_probe_type]
  );

  const visibleZDrives = useMemo(
    () =>
      GUIDED_Z_DRIVE_MECHANISMS.filter(
        (z) =>
          z.kind === "auto" ||
          (isFlyingGantry ? z.kind === "belt" : z.kind === "screw") ||
          (spec.bed.z_leadscrew_type ?? "auto") === z.id
      ),
    [isFlyingGantry, spec.bed.z_leadscrew_type]
  );

  const compareCategories = useMemo(
    () => listGuidedCompareCategories(spec, catalog, goal),
    [spec, catalog, goal]
  );
  const machineSummary = useMemo(
    () => summarizeCurrentMachine(spec, catalog),
    [spec, catalog]
  );

  const setupQuestions = questions.filter((q) => q.phase === "setup");
  const isLastSetupQuestion =
    currentQ.phase === "setup" && currentIdx === setupQuestions.length - 1;
  const shouldLockBaseline =
    Boolean(onPinCurrentAsBaseline) && hasEditsFromBaseline;

  const goToIndex = (nextIdx: number) => {
    const clamped = Math.max(0, Math.min(questions.length - 1, nextIdx));
    const target = questions[clamped];
    if (target) setQuestionId(target.id);
  };

  const handleAdvance = () => {
    goToIndex(currentIdx + 1);
  };

  const frameCardChoices = useMemo(() => {
    const isCompact = family === "compact" || spec.frame.profile === "extrusion_1515";
    const candidates: Array<{
      id: string;
      profile: string;
      upright: string | null;
      title: string;
      sub: string;
    }> = isCompact
      ? [
          { id: "1515", profile: "extrusion_1515", upright: null, title: "1515 Aluminum Extrusion", sub: "Standard Voron V0 / Monolith Zero compact frame" },
          { id: "2020", profile: "extrusion_2020", upright: null, title: "2020 Aluminum Extrusion", sub: "Upgraded rigid 2020 compact box frame" },
        ]
      : [
          { id: "2020", profile: "extrusion_2020", upright: null, title: "2020 Aluminum Extrusion", sub: "Standard Voron 2.4 / Trident / Monolith frame" },
          { id: "2020_4040", profile: "extrusion_2020", upright: "extrusion_4040", title: "2020 Frame + 4040 Uprights", sub: "DoomCube-style heavy corner uprights with 2020 rails" },
          { id: "3030", profile: "extrusion_3030", upright: null, title: "3030 Aluminum Extrusion", sub: "RatRig V-Core / heavy-duty 3030 frame" },
          { id: "4040", profile: "extrusion_4040", upright: null, title: "4040 Aluminum Extrusion", sub: "Ultra-stiff industrial 4040 extrusion cube" },
        ];
    return candidates.filter(
      (c) =>
        profiles.length === 0 ||
        (profiles.some((p) => p.id === c.profile) &&
          (!c.upright || profiles.some((p) => p.id === c.upright)))
    );
  }, [family, profiles, spec.frame.profile]);

  const xBeamCards = useMemo(() => {
    const items = [
      { id: "extrusion_2020", title: "2020 Aluminum Extrusion", sub: "Standard Voron X-gantry beam" },
      { id: "cnc_al_beam_20x20", title: "CNC Hollow Aluminum Beam", sub: "Lighter & stiffer machined 20×20 beam" },
      { id: "cf_tube_20x20x1_5", title: "Carbon Fiber 20×20×1.5 mm", sub: "Ultralight CF square tube for high Y Hz" },
      { id: "cf_tube_20x20x2", title: "Carbon Fiber 20×20×2.0 mm", sub: "Stiff thick-wall CF square tube" },
      { id: "ti_tube_20x20x1_2", title: "Titanium 20×20 Tube", sub: "Lightweight metal — zero chamber heat softening" },
    ];
    return profiles.length > 0
      ? items.filter((item) => profiles.some((p) => p.id === item.id))
      : items;
  }, [profiles]);

  const beltCards = useMemo(() => {
    const preferred: BeltType[] = ["gt2_6mm", "gt2_9mm", "gt2_10mm", "gt2_12mm", "3gt_9mm"];
    const catBelts = catalog.belts ?? [];
    if (catBelts.length === 0) {
      return [
        { id: "gt2_6mm" as BeltType, label: "6 mm 2GT", sub: "Standard Voron 2.4 / Trident belts" },
        { id: "gt2_9mm" as BeltType, label: "9 mm 2GT", sub: "+50% belt stiffness (Monolith / AWD)" },
        { id: "gt2_10mm" as BeltType, label: "10 mm 2GT", sub: "Wide Monolith high-stiffness belts" },
      ];
    }
    const picked = preferred
      .map((id) => catBelts.find((b) => b.id === id))
      .filter((b): b is NonNullable<typeof b> => Boolean(b));
    if (!picked.some((b) => b.id === spec.gantry.belt.type)) {
      const cur = catBelts.find((b) => b.id === spec.gantry.belt.type);
      if (cur) picked.unshift(cur);
    }
    return picked.map((b) => ({
      id: b.id,
      label: b.label,
      sub: `Up to ${Math.round(b.max_working_tension_n)} N working tension`,
    }));
  }, [catalog.belts, spec.gantry.belt.type]);

  const selectedStepperValue = (() => {
    if (xyStepper.preset_id && steppers.some((s) => s.preset_id === xyStepper.preset_id)) {
      return xyStepper.preset_id;
    }
    const byName = steppers.find(
      (s) => s.name.toLowerCase() === (xyStepper.name || "").toLowerCase()
    );
    return byName ? byName.preset_id : "__custom__";
  })();

  const currentShaper: InputShaperType = GUIDED_SHAPERS.some(
    (s) => s.id === (spec.kinematics.input_shaper ?? "auto")
  )
    ? (spec.kinematics.input_shaper ?? "auto")
    : "auto";

  const dialogTitle =
    currentQ.phase === "simulate"
      ? "Check your machine"
      : "Guided Printer Walkthrough";

  return (
    <UpgradeDialog title={dialogTitle} onClose={onClose}>
      {/* Dynamic Progress Header */}
      <div className="gw-wt-progress-bar">
        <div className="gw-wt-progress-meta">
          <span className="badge-pill info">
            {currentQ.phase === "simulate"
              ? "Review"
              : `Question ${currentIdx + 1} of ${setupQuestions.length}`}
          </span>
          <span className="gw-wt-progress-name" aria-live="polite">
            {currentQ.phase === "setup" ? currentQ.shortLabel : spec.name}
          </span>
          {currentQ.phase === "setup" && (
            <button
              type="button"
              className="gw-escape-link"
              disabled={selecting || needsModel}
              onClick={() => setQuestionId("simulate_next")}
            >
              Review now →
            </button>
          )}
        </div>
        <progress
          className="gw-wt-progress"
          value={currentIdx + 1}
          max={questions.length}
          aria-label="Walkthrough progress"
        />
        <nav className="gw-wt-crumbs" aria-label="Walkthrough questions">
          {questions.map((q, idx) => (
            <button
              key={q.id}
              type="button"
              className={`gw-wt-crumb${idx === currentIdx ? " active" : ""}`}
              disabled={selecting || (needsModel && idx > currentIdx)}
              aria-current={idx === currentIdx ? "step" : undefined}
              onClick={() => setQuestionId(q.id)}
            >
              {q.shortLabel}
            </button>
          ))}
        </nav>
      </div>

      {/* Main Question Body */}
      <div className="gw-wt-body" key={currentQ.id}>
        <h3 className="gw-wt-prompt">{currentQ.prompt}</h3>
        <p className="gw-wt-helper">{currentQ.helper}</p>

        {/* Q1: Printer Family */}
        {currentQ.id === "printer_family" && (
          <>
            <div className="gw-wt-cards">
              {WALKTHROUGH_FAMILIES.map((fam) => {
                const count = filterPresetsForFamily(catalog.presets ?? [], fam.id).length;
                const active = family === fam.id;
                return (
                  <button
                    key={fam.id}
                    type="button"
                    className={`gw-wt-card${active ? " active" : ""}`}
                    aria-pressed={active}
                    onClick={() => {
                      setFamily(fam.id);
                      setQuestionId("printer_model");
                    }}
                  >
                    <div className="gw-wt-card-head">
                      <span className="gw-wt-card-title">{fam.title}</span>
                      <span className="badge-pill">{count}</span>
                    </div>
                    <span className="gw-wt-card-sub">{fam.subtitle}</span>
                  </button>
                );
              })}
            </div>
            <div className="gw-wt-alt-actions">
              {onOpenKlipperImport && (
                <button
                  type="button"
                  className="btn"
                  onClick={() => {
                    onClose();
                    onOpenKlipperImport();
                  }}
                >
                  Have Klipper? Import printer.cfg…
                </button>
              )}
              <button
                type="button"
                className="btn"
                onClick={() => {
                  onClose();
                  onOpenBaseMachineChooser();
                }}
              >
                Browse all presets…
              </button>
            </div>
          </>
        )}

        {/* Q2: Narrowed Printer Model & Build Size */}
        {currentQ.id === "printer_model" && (
          <>
            <div className="gw-wt-cards">
              {familyPresets.map((preset) => {
                const active = preset.id === selectedPreset;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className={`gw-wt-card${active ? " active" : ""}`}
                    aria-pressed={active}
                    disabled={selecting}
                    onClick={async () => {
                      if (active || !onSelectPreset) return;
                      setSelecting(true);
                      try {
                        await onSelectPreset(preset.id);
                      } finally {
                        setSelecting(false);
                      }
                    }}
                  >
                    <div className="gw-wt-card-head">
                      <span className="gw-wt-card-title">{preset.short_name || preset.name}</span>
                      {preset.build_volume_mm && (
                        <span className="badge-pill">
                          {preset.build_volume_mm[0]}×{preset.build_volume_mm[1]} mm
                        </span>
                      )}
                    </div>
                    {preset.summary && <span className="gw-wt-card-sub">{preset.summary}</span>}
                  </button>
                );
              })}
            </div>

            {modelSelected && !selecting && sizePresets && (
              <div className="gw-wt-inline-group">
                <span className="gw-wt-sub-label">Build size class</span>
                <div className="gw-wt-pills" role="group" aria-label="Build size class">
                  {sizePresets.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      className={`chip-btn${activeSizeId === preset.id ? " active" : ""}`}
                      aria-pressed={activeSizeId === preset.id}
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
              </div>
            )}
          </>
        )}

        {/* Q3: Frame Profile & Corner Joints */}
        {currentQ.id === "frame_profile" && (
          <>
            <div className="gw-wt-cards">
              {frameCardChoices.map((fc) => {
                const active =
                  spec.frame.profile === fc.profile &&
                  (spec.frame.upright_profile || null) === fc.upright;
                return (
                  <button
                    key={fc.id}
                    type="button"
                    className={`gw-wt-card${active ? " active" : ""}`}
                    aria-pressed={active}
                    onClick={() =>
                      update((d) => {
                        d.frame.profile = fc.profile;
                        d.frame.upright_profile = fc.upright;
                      }, `Frame → ${fc.title}`)
                    }
                  >
                    <span className="gw-wt-card-title">{fc.title}</span>
                    <span className="gw-wt-card-sub">{fc.sub}</span>
                  </button>
                );
              })}
            </div>

            <div className="gw-wt-inline-group">
              <span className="gw-wt-sub-label">How are frame corners joined?</span>
              <div className="gw-wt-pills" role="group" aria-label="Corner joint type">
                {GUIDED_CORNER_JOINTS.map((j) => {
                  const active = (spec.frame.corner_joint_type ?? "blind_joint") === j.id;
                  return (
                    <button
                      key={j.id}
                      type="button"
                      className={`chip-btn${active ? " active" : ""}`}
                      aria-pressed={active}
                      onClick={() =>
                        update((d) => {
                          d.frame.corner_joint_type = j.id as CornerJointType;
                          clearModelOverrideGroup(d, "corner_joint");
                        }, `Corner Joints → ${j.label}`)
                      }
                    >
                      {j.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </>
        )}

        {/* Q4: Frame Bracing */}
        {currentQ.id === "frame_bracing" && (
          <>
            <div className="gw-wt-cards">
              {(
                [
                  { id: "none", title: "No Extra Bracing (Stock)", sub: "Bare corner joints only" },
                  { id: "corner_anchors_and_x_bars", title: "Corner Anchor Plates + 1-Bolt X-Bars", sub: "12 full-width anchor plates (120mm box) + local 25×4mm Al bar" },
                  { id: "big_corner_gussets_150", title: "16× Big 150mm Corner L-Gussets", sub: "Zero diagonals, 10-minute bolt-on into real T-slots" },
                  { id: "cast_corner_brackets", title: "Cast Corner Brackets", sub: "Standard die-cast aluminum corner brackets" },
                  { id: "cnc_corner_gussets", title: "CNC Corner Gussets", sub: "5–6 mm CNC 5-hole aluminum gussets" },
                  { id: "rear_and_side_flat_bars", title: "Rear + Side Flat-Bar X-Braces", sub: "Bolted 25×5 mm diagonal bars" },
                  { id: "gussets_and_flat_bars", title: "CNC Gussets + Flat-Bar X-Braces", sub: "Maximum bolted extrusion triangulation" },
                ] as Array<{ id: BracingType; title: string; sub: string }>
              ).map((b) => {
                const active = spec.frame.bracing === b.id;
                return (
                  <button
                    key={b.id}
                    type="button"
                    className={`gw-wt-card${active ? " active" : ""}`}
                    aria-pressed={active}
                    onClick={() =>
                      update((d) => {
                        d.frame.bracing = b.id;
                      }, `Frame Bracing → ${BRACING_LABELS[b.id]}`)
                    }
                  >
                    <span className="gw-wt-card-title">{b.title}</span>
                    <span className="gw-wt-card-sub">{b.sub}</span>
                  </button>
                );
              })}
            </div>

            {isBoxFrame && (
              <div className="gw-wt-inline-grid">
                <div className="field-row">
                  <label htmlFor={topBraceSelectId}>Top Frame Brace (Open Center)</label>
                  <select
                    id={topBraceSelectId}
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
                  <label htmlFor={frontBraceSelectId}>Front Frame Brace (Open Door)</label>
                  <select
                    id={frontBraceSelectId}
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
              </div>
            )}

            {isBoxFrame && !isFlyingGantry && (
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={Boolean(spec.frame.trident_backbone)}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    update((d) => {
                      d.frame.trident_backbone = checked;
                    }, `Trident Backbone → ${checked ? "Installed" : "Off"}`);
                  }}
                />
                <span>Trident Structural Backbone installed (3 mm steel lower plate)</span>
              </label>
            )}
          </>
        )}

        {/* Q5 (Box Frames Only): Do you have enclosure panels? */}
        {currentQ.id === "panels_presence" && (
          <div className="gw-wt-cards gw-wt-cards-stack">
            {(
              [
                {
                  id: "none",
                  title: "No — Open Frame (No Panels)",
                  badge: "Skips panel questions",
                  sub: "Bare extrusion frame with open sides and top.",
                },
                {
                  id: "clip_enclosure",
                  title: "Yes — Clip-In Enclosure Panels",
                  badge: "Thermal only",
                  sub: "Voron-style plastic panel clips; encloses heat without adding structural shear stiffness.",
                },
                {
                  id: "bolted_structural",
                  title: "Yes — Bolted Structural Panels",
                  badge: "Adds frame stiffness",
                  sub: "Panels bolted directly to the extrusions to brace the frame against racking.",
                },
              ] as const
            ).map((opt) => {
              const active = panelMounting === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  className={`gw-wt-card${active ? " active" : ""}`}
                  aria-pressed={active}
                  onClick={() => {
                    update((d) => {
                      d.frame.panel_mounting = opt.id;
                      d.frame.enclosed_panels = opt.id !== "none";
                      if (opt.id !== "none") {
                        if (!d.frame.panel_material) d.frame.panel_material = "acrylic_pmma";
                        if (!d.frame.panel_thickness_mm) d.frame.panel_thickness_mm = 3;
                        if (d.frame.top_panel == null) d.frame.top_panel = true;
                      }
                    }, `Enclosure Panels → ${opt.title}`);
                    setQuestionId(opt.id === "none" ? "chamber_and_feet" : "panels_details");
                  }}
                >
                  <div className="gw-wt-card-head">
                    <span className="gw-wt-card-title">{opt.title}</span>
                    <span className="badge-pill">{opt.badge}</span>
                  </div>
                  <span className="gw-wt-card-sub">{opt.sub}</span>
                </button>
              );
            })}
          </div>
        )}

        {/* Q6 (Only if panels != none): Top panel? + Material & Thickness */}
        {currentQ.id === "panels_details" && (
          <>
            <div className="gw-wt-inline-group">
              <span className="gw-wt-sub-label">Does that include a top panel?</span>
              <div className="gw-wt-cards">
                <button
                  type="button"
                  className={`gw-wt-card${topPanelInstalled ? " active" : ""}`}
                  aria-pressed={topPanelInstalled}
                  onClick={() =>
                    update((d) => {
                      d.frame.top_panel = true;
                    }, "Top Panel → Yes")
                  }
                >
                  <span className="gw-wt-card-title">Yes — Includes Top Panel</span>
                  <span className="gw-wt-card-sub">Closes the upper frame box &amp; holds chamber heat</span>
                </button>
                <button
                  type="button"
                  className={`gw-wt-card${!topPanelInstalled ? " active" : ""}`}
                  aria-pressed={!topPanelInstalled}
                  onClick={() =>
                    update((d) => {
                      d.frame.top_panel = false;
                    }, "Top Panel → No (Open Top)")
                  }
                >
                  <span className="gw-wt-card-title">No Top Panel (Open Top)</span>
                  <span className="gw-wt-card-sub">Side &amp; rear panels only, open top access</span>
                </button>
              </div>
            </div>

            <div className="gw-wt-inline-group">
              <span className="gw-wt-sub-label">Panel material</span>
              <div className="gw-wt-cards">
                {GUIDED_PANEL_MATERIALS.map((mat) => {
                  const active = spec.frame.panel_material === mat.id;
                  return (
                    <button
                      key={mat.id}
                      type="button"
                      className={`gw-wt-card${active ? " active" : ""}`}
                      aria-pressed={active}
                      onClick={() =>
                        update((d) => {
                          d.frame.panel_material = mat.id;
                          d.frame.side_panel_material = null;
                          d.frame.panel_overrides = {};
                        }, `Panel Material → ${mat.label}`)
                      }
                    >
                      <span className="gw-wt-card-title">{mat.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="gw-wt-inline-group">
              <span className="gw-wt-sub-label">Panel thickness</span>
              <div className="gw-wt-pills" role="group" aria-label="Panel thickness">
                {PANEL_THICKNESS_PILLS.map((mm) => (
                  <button
                    key={mm}
                    type="button"
                    className={`chip-btn${spec.frame.panel_thickness_mm === mm ? " active" : ""}`}
                    aria-pressed={spec.frame.panel_thickness_mm === mm}
                    onClick={() =>
                      update((d) => {
                        d.frame.panel_thickness_mm = mm;
                        d.frame.panel_overrides = {};
                      }, `Panel Thickness → ${mm} mm`)
                    }
                  >
                    {mm} mm
                  </button>
                ))}
              </div>
            </div>
          </>
        )}

        {/* Q7 (Only if bolted_structural): Flush vs Gaskets/Spacers & Gantry Bolting */}
        {currentQ.id === "panels_bolted_mount" && (
          <>
            <div className="gw-wt-cards">
              {GUIDED_PANEL_SPACER_MODES.map((m) => {
                const active = panelSpacerMode === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    className={`gw-wt-card${active ? " active" : ""}`}
                    aria-pressed={active}
                    onClick={() =>
                      update((d) => {
                        d.frame.panel_spacer_mode = m.id;
                        if (m.id === "soft_gasket") {
                          d.frame.panel_spacer_material = "epdm_foam_gasket";
                          d.frame.panel_spacer_thickness_mm = d.frame.panel_spacer_thickness_mm ?? 3;
                          d.frame.panel_gasket_compression = d.frame.panel_gasket_compression ?? 0.5;
                        } else if (m.id === "continuous_strip" || m.id === "bolt_standoffs") {
                          d.frame.panel_spacer_material =
                            m.id === "bolt_standoffs" ? "aluminum_6061_t6" : "g10_fr4";
                          d.frame.panel_spacer_thickness_mm = d.frame.panel_spacer_thickness_mm ?? 3;
                        }
                      }, `Panel Mounting → ${m.label}`)
                    }
                  >
                    <span className="gw-wt-card-title">{m.label}</span>
                  </button>
                );
              })}
            </div>

            {panelSpacerMode !== "none" && (
              <div className="gw-wt-inline-grid">
                <div className="field-row">
                  <label htmlFor={spacerMatSelectId}>
                    {panelSpacerMode === "soft_gasket" ? "Gasket Material" : "Spacer Material"}
                  </label>
                  <select
                    id={spacerMatSelectId}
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
                    ).map((mat) => (
                      <option key={mat.id} value={mat.id}>
                        {mat.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field-row">
                  <label htmlFor={spacerThickId}>Spacer Thickness (mm)</label>
                  <input
                    id={spacerThickId}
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

            {!isFlyingGantry && (
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={spec.frame.bolt_panels_to_gantry ?? true}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    update((d) => {
                      d.frame.bolt_panels_to_gantry = checked;
                    }, `Panels Bolted to Gantry → ${checked ? "Yes" : "No"}`);
                  }}
                />
                <span>Side and rear panels are also bolted directly to the gantry beams</span>
              </label>
            )}
          </>
        )}

        {/* Q8: Benchtop Feet & Chamber */}
        {currentQ.id === "chamber_and_feet" && (
          <>
            <div className="gw-wt-cards">
              {GUIDED_FEET_OPTIONS.map((ft) => {
                const active = (spec.frame.feet_type ?? "rubber_feet") === ft.id;
                return (
                  <button
                    key={ft.id}
                    type="button"
                    className={`gw-wt-card${active ? " active" : ""}`}
                    aria-pressed={active}
                    onClick={() =>
                      update((d) => {
                        d.frame.feet_type = ft.id as FrameFeetType;
                        clearModelOverrideGroup(d, "frame_feet");
                      }, `Benchtop Feet → ${ft.label}`)
                    }
                  >
                    <span className="gw-wt-card-title">{ft.label}</span>
                  </button>
                );
              })}
            </div>

            {spec.frame.feet_type !== "suspended_lines" && (
              <div className="field-row">
                <label htmlFor={benchSurfId}>Workbench / Table Surface</label>
                <select
                  id={benchSurfId}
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
              <div className="gw-wt-inline-grid">
                <div className="field-row">
                  <label htmlFor={suspLineId}>Suspension Line</label>
                  <select
                    id={suspLineId}
                    value={spec.frame.suspension_line ?? "paracord_550"}
                    onChange={(e) => {
                      const val = e.target.value as SuspensionLineType;
                      update((d) => {
                        d.frame.suspension_line = val;
                      }, `Suspension Line → ${val}`);
                    }}
                  >
                    {GUIDED_SUSPENSION_LINES.map((l) => (
                      <option key={l.id} value={l.id}>
                        {l.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field-row">
                  <label htmlFor={suspLenId}>Line Length (mm)</label>
                  <input
                    id={suspLenId}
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

            {isBoxFrame && panelMounting !== "none" && (
              <div className="gw-wt-inline-group">
                <span className="gw-wt-sub-label">Typical chamber temperature &amp; heater</span>
                <div className="gw-wt-pills" role="group" aria-label="Chamber temperature">
                  {CHAMBER_TEMP_PILLS.map((t) => {
                    const active = Math.abs((spec.frame.chamber_temp_c ?? 25) - t) <= 3;
                    return (
                      <button
                        key={t}
                        type="button"
                        className={`chip-btn${active ? " active" : ""}`}
                        aria-pressed={active}
                        onClick={() =>
                          update((d) => {
                            d.frame.chamber_temp_c = t;
                            if (t <= 25) d.frame.chamber_heater_id = "none";
                          }, `Chamber Temp → ${t}°C`)
                        }
                      >
                        {t === 25 ? "Ambient (25°C)" : `${t}°C`}
                      </button>
                    );
                  })}
                </div>
                {(spec.frame.chamber_temp_c ?? 25) > 25 && (
                  <div className="gw-wt-pills" role="group" aria-label="Chamber heater">
                    {(Object.entries(CHAMBER_HEATER_LABELS) as Array<[ChamberHeaterType, string]>).map(
                      ([id, lbl]) => (
                        <button
                          key={id}
                          type="button"
                          className={`chip-btn${(spec.frame.chamber_heater_id ?? "none") === id ? " active" : ""}`}
                          aria-pressed={(spec.frame.chamber_heater_id ?? "none") === id}
                          onClick={() =>
                            update((d) => {
                              d.frame.chamber_heater_id = id;
                            }, `Chamber Heater → ${lbl}`)
                          }
                        >
                          {lbl}
                        </button>
                      )
                    )}
                  </div>
                )}
              </div>
            )}
          </>
        )}

        {/* Q9 (CoreXY Only): 2WD vs AWD → Narrows Gantry Kits */}
        {currentQ.id === "gantry_drive" && isCoreXY && (
          <>
            <div className="gw-wt-cards">
              {(
                [
                  { id: "2wd", title: "2WD (2 XY Motors)", sub: "Standard CoreXY dual-motor layout" },
                  { id: "awd", title: "AWD (4 XY Motors)", sub: "Four-motor All-Wheel Drive cuts effective belt span in half" },
                ] as const
              ).map((dm) => {
                const active = spec.gantry.drive_mode === dm.id;
                return (
                  <button
                    key={dm.id}
                    type="button"
                    className={`gw-wt-card${active ? " active" : ""}`}
                    aria-pressed={active}
                    onClick={() =>
                      update((d) => {
                        d.gantry.drive_mode = dm.id;
                        syncDriveModeWithHardwareKit(d, dm.id, catalog.gantry_hardware_kits);
                      }, `XY Drive → ${dm.id.toUpperCase()}`)
                    }
                  >
                    <span className="gw-wt-card-title">{dm.title}</span>
                    <span className="gw-wt-card-sub">{dm.sub}</span>
                  </button>
                );
              })}
            </div>

            {narrowedKits.length > 0 && (
              <div className="gw-wt-inline-group">
                <span className="gw-wt-sub-label">
                  Matching {spec.gantry.drive_mode.toUpperCase()} gantry hardware kits
                </span>
                <div className="gw-wt-cards">
                  {narrowedKits.map((kit) => {
                    const active = (spec.gantry.hardware_kit ?? "auto") === kit.id;
                    return (
                      <button
                        key={kit.id}
                        type="button"
                        className={`gw-wt-card${active ? " active" : ""}`}
                        aria-pressed={active}
                        onClick={() =>
                          update((d) => {
                            applyGantryHardwareKit(
                              d,
                              kit.id as GantryHardwareKitType,
                              catalog.gantry_hardware_kits,
                              catalog.gantry_xy_joints
                            );
                          }, `Gantry Kit → ${kit.short_name || kit.name}`)
                        }
                      >
                        <span className="gw-wt-card-title">{kit.short_name || kit.name}</span>
                        {kit.description && <span className="gw-wt-card-sub">{kit.description}</span>}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </>
        )}

        {/* Q10: Belts, Pulleys & Tension */}
        {currentQ.id === "belts_and_tension" && (
          <>
            <div className="gw-wt-cards">
              {beltCards.map((b) => {
                const active = spec.gantry.belt.type === b.id;
                const catItem = (catalog.belts ?? []).find((item) => item.id === b.id);
                return (
                  <button
                    key={b.id}
                    type="button"
                    className={`gw-wt-card${active ? " active" : ""}`}
                    aria-pressed={active}
                    onClick={() =>
                      update((d) => {
                        d.gantry.belt.type = b.id;
                        if (catItem) {
                          d.gantry.belt.pitch_mm = catItem.pitch_mm;
                          d.gantry.belt.core = catItem.default_core;
                          if (d.gantry.belt.pretension_n > catItem.max_working_tension_n) {
                            d.gantry.belt.pretension_n = Math.round(catItem.max_working_tension_n);
                          }
                          if (d.gantry.y_belt) {
                            d.gantry.y_belt.type = b.id;
                            d.gantry.y_belt.pitch_mm = catItem.pitch_mm;
                            d.gantry.y_belt.core = catItem.default_core;
                          }
                        }
                      }, `Belt → ${b.label}`)
                    }
                  >
                    <span className="gw-wt-card-title">{b.label}</span>
                    <span className="gw-wt-card-sub">{b.sub}</span>
                  </button>
                );
              })}
            </div>

            <div className="gw-wt-inline-group">
              <div className="field-row">
                <label htmlFor="gw-wt-belt-tension">
                  <span>Belt Tension (N)</span>
                  {sim?.modal_fea.belt_dynamics && (
                    <span className="tension-hz-pill">
                      ~{Math.round(sim.modal_fea.belt_dynamics.pluck_hz_150mm_installed)} Hz @ 150mm
                    </span>
                  )}
                </label>
                <GantryNumberControl
                  id="gw-wt-belt-tension"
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
              <p className="gw-hint">Keep the current estimate if you haven’t measured tension. The frequency is a prediction.</p>
            </div>

            <div className="gw-wt-inline-group">
              <span className="gw-wt-sub-label">Drive pulley teeth &amp; pulley mounts</span>
              <div className="gw-wt-pills" role="group" aria-label="Drive pulley teeth">
                {PULLEY_PILLS.map((t) => (
                  <button
                    key={t}
                    type="button"
                    className={`chip-btn${(spec.gantry.belt.pulley_teeth ?? 20) === t ? " active" : ""}`}
                    aria-pressed={(spec.gantry.belt.pulley_teeth ?? 20) === t}
                    onClick={() =>
                      update((d) => {
                        d.gantry.belt.pulley_teeth = t;
                        if (d.gantry.y_belt) d.gantry.y_belt.pulley_teeth = t;
                      }, `Drive Pulley → ${t}T`)
                    }
                  >
                    {t}T
                  </button>
                ))}
                <button
                  type="button"
                  className={`chip-btn${spec.gantry.double_shear_pulleys ? " active" : ""}`}
                  aria-pressed={Boolean(spec.gantry.double_shear_pulleys)}
                  onClick={() =>
                    update((d) => {
                      d.gantry.double_shear_pulleys = !d.gantry.double_shear_pulleys;
                    }, `Double-Shear Pulleys → ${!spec.gantry.double_shear_pulleys ? "On" : "Off"}`)
                  }
                >
                  Double-Shear Pulleys
                </button>
              </div>
            </div>
          </>
        )}

        {/* Q11: X-Beam, Brackets & Linear Rails */}
        {currentQ.id === "xbeam_and_rails" && (
          <>
            <div className="gw-wt-inline-group">
              <span className="gw-wt-sub-label">X-axis beam</span>
              <div className="gw-wt-cards">
                {xBeamCards.map((xb) => {
                  const active = spec.gantry.x_beam_profile === xb.id;
                  return (
                    <button
                      key={xb.id}
                      type="button"
                      className={`gw-wt-card${active ? " active" : ""}`}
                      aria-pressed={active}
                      onClick={() =>
                        update((d) => {
                          d.gantry.x_beam_profile = xb.id;
                          const autoMat = inferAutoXBeamMaterial(xb.id, d.gantry.x_beam_material);
                          if (autoMat) d.gantry.x_beam_material = autoMat;
                        }, `X-Beam → ${xb.title}`)
                      }
                    >
                      <span className="gw-wt-card-title">{xb.title}</span>
                      <span className="gw-wt-card-sub">{xb.sub}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="gw-wt-inline-group">
              <span className="gw-wt-sub-label">Gantry mounts &amp; bracket material</span>
              <div className="gw-wt-pills" role="group" aria-label="Gantry bracket material">
                {GUIDED_MOUNT_MATERIALS.slice(0, 12).map((m) => {
                  const active = (spec.gantry.bracket_material ?? "abs_printed") === m.id;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      className={`chip-btn${active ? " active" : ""}`}
                      aria-pressed={active}
                      onClick={() =>
                        update((d) => {
                          d.gantry.bracket_material = m.id as BracketMaterialType;
                          clearModelOverrideGroup(d, "gantry_bracket");
                        }, `Gantry Mount Material → ${m.label}`)
                      }
                    >
                      {m.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {railProfiles.length > 0 && (
              <div className="gw-wt-inline-grid">
                <div className="field-row">
                  <label htmlFor={xRailSelectId}>X Linear Rail</label>
                  <select
                    id={xRailSelectId}
                    value={spec.gantry.x_rail_profile}
                    onChange={(e) => {
                      const val = e.target.value;
                      update((d) => {
                        d.gantry.x_rail_profile = val;
                      }, `X Rail → ${val}`);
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
                    <label htmlFor={yRailSelectId}>Y Linear Rail</label>
                    <select
                      id={yRailSelectId}
                      value={spec.gantry.y_rail_profile}
                      onChange={(e) => {
                        const val = e.target.value;
                        update((d) => {
                          d.gantry.y_rail_profile = val;
                        }, `Y Rail → ${val}`);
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
                <div className="field-row">
                  <label htmlFor={preloadSelectId}>Rail Preload</label>
                  <select
                    id={preloadSelectId}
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
              </div>
            )}
          </>
        )}

        {/* Q12: Standard Stepper Motors, Voltage & Input Shaper (Zero FOC/Kalico experimental) */}
        {currentQ.id === "motors_and_power" && (
          <>
            <div className="gw-wt-inline-group">
              <span className="gw-wt-sub-label">Stepper driver supply voltage</span>
              <div className="gw-wt-pills" role="group" aria-label="Driver supply voltage">
                {VOLTAGE_PILLS.map((v) => (
                  <button
                    key={v}
                    type="button"
                    className={`chip-btn${Math.abs(xyStepper.supply_voltage_v - v) < 0.5 ? " active" : ""}`}
                    aria-pressed={Math.abs(xyStepper.supply_voltage_v - v) < 0.5}
                    onClick={() =>
                      update((d) => {
                        d.kinematics.xy_stepper.supply_voltage_v = v;
                      }, `Driver Voltage → ${v}V`)
                    }
                  >
                    {v}V
                  </button>
                ))}
              </div>
            </div>

            <div className="field-row">
              <label htmlFor={motorSelectId}>XY Stepper Motor</label>
              <select
                id={motorSelectId}
                value={selectedStepperValue}
                onChange={(e) => {
                  const chosen = steppers.find((s) => s.preset_id === e.target.value);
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
                    d.kinematics.xy_stepper.has_encoder = false;
                  }, `XY Motor → ${chosen.name}`);
                }}
              >
                {selectedStepperValue === "__custom__" && (
                  <option value="__custom__">{xyStepper.name} (Current)</option>
                )}
                {steppers.map((m) => (
                  <option key={m.preset_id} value={m.preset_id}>
                    {m.name} — {Math.round(m.motor_mass_g)}g
                  </option>
                ))}
              </select>
            </div>

            <div className="field-row">
              <label htmlFor="gw-wt-run-current">
                Drive Current (A) · rated {ratedCurrentA.toFixed(1)} A
              </label>
              <GantryNumberControl
                id="gw-wt-run-current"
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

            <div className="gw-wt-inline-group">
              <span className="gw-wt-sub-label">Input shaper</span>
              <div className="gw-wt-pills" role="group" aria-label="Input shaper">
                {GUIDED_SHAPERS.map((sh) => (
                  <button
                    key={sh.id}
                    type="button"
                    className={`chip-btn${currentShaper === sh.id ? " active" : ""}`}
                    aria-pressed={currentShaper === sh.id}
                    onClick={() =>
                      update((d) => {
                        d.kinematics.input_shaper = sh.id;
                      }, `Input Shaper → ${sh.label}`)
                    }
                  >
                    {sh.label}
                  </button>
                ))}
              </div>
            </div>
          </>
        )}

        {/* Q13: Toolhead (Narrowed by Cooling & Extruder Filters) + Z-Probe */}
        {currentQ.id === "toolhead_choice" && (
          <>
            <div className="gw-wt-filter-row">
              <div className="gw-wt-pills" role="group" aria-label="Filter toolheads by cooling">
                {(
                  [
                    { id: "all", label: "All Cooling" },
                    { id: "onboard", label: "Onboard Fans" },
                    { id: "cpap", label: "Remote CPAP" },
                  ] as const
                ).map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    className={`chip-btn${coolingFilter === f.id ? " active" : ""}`}
                    aria-pressed={coolingFilter === f.id}
                    onClick={() => setCoolingFilter(f.id)}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
              <div className="gw-wt-pills" role="group" aria-label="Filter toolheads by extruder">
                {(
                  [
                    { id: "all", label: "Direct + Bowden" },
                    { id: "direct_drive", label: "Direct-Drive" },
                    { id: "bowden", label: "Bowden" },
                  ] as const
                ).map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    className={`chip-btn${extruderFilter === f.id ? " active" : ""}`}
                    aria-pressed={extruderFilter === f.id}
                    onClick={() => setExtruderFilter(f.id)}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="gw-wt-cards gw-wt-cards-scroll">
              {narrowedToolheads.map((tp) => {
                const active = tp.preset_id === selectedToolheadId;
                const usesCpap = Boolean(tp.cpap_blower_id && tp.cpap_blower_id !== "none");
                return (
                  <button
                    key={tp.preset_id}
                    type="button"
                    className={`gw-wt-card${active ? " active" : ""}`}
                    aria-pressed={active}
                    onClick={() =>
                      update((d) => {
                        applyToolheadPreset(d, tp, catalog);
                      }, `Toolhead → ${tp.name}`)
                    }
                  >
                    <div className="gw-wt-card-head">
                      <span className="gw-wt-card-title">{tp.name}</span>
                      <span className="badge-pill">{Math.round(tp.total_mass_g)}g</span>
                    </div>
                    <span className="gw-wt-card-sub">
                      {tp.extruder_type === "bowden" ? "Bowden" : "Direct-drive"} ·{" "}
                      {usesCpap ? "CPAP" : "Onboard fans"}
                    </span>
                  </button>
                );
              })}
              {narrowedToolheads.length === 0 && (
                <p className="gw-hint">No toolheads match both filters — try clearing a filter above.</p>
              )}
            </div>

            <div className="gw-wt-inline-group">
              <span className="gw-wt-sub-label">Bed probe / Z-probe</span>
              <div className="gw-wt-cards">
                {PROBE_CARDS.map((p) => {
                  const active = (spec.toolhead.z_probe_type ?? "static_eddy") === p.id;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      className={`gw-wt-card${active ? " active" : ""}`}
                      aria-pressed={active}
                      onClick={() =>
                        update((d) => {
                          d.toolhead.z_probe_type = p.id;
                          clearModelOverrideGroup(d, "z_probe");
                        }, `Z-Probe → ${p.label}`)
                      }
                    >
                      <div className="gw-wt-card-head">
                        <span className="gw-wt-card-title">{p.label}</span>
                        <span className="badge-pill">{p.tag}</span>
                      </div>
                      <span className="gw-wt-card-sub">{p.hint}</span>
                    </button>
                  );
                })}
              </div>
              {!PROBE_CARDS.some((p) => p.id === (spec.toolhead.z_probe_type ?? "static_eddy")) && (
                <p className="gw-hint">
                  Current:{" "}
                  {GUIDED_Z_PROBES.find((p) => p.id === spec.toolhead.z_probe_type)?.label ??
                    spec.toolhead.z_probe_type}
                </p>
              )}
            </div>
          </>
        )}

        {/* Q14: Narrowed Compatible Hotends, Nozzle & Filament */}
        {currentQ.id === "hotend_and_filament" && (
          <>
            {compatibleHotends.length > 0 ? (
              <div className="gw-wt-cards gw-wt-cards-scroll">
                {compatibleHotends.map((hp) => {
                  const active = hp.id === currentHotendId;
                  const note = hotendMountNote(spec, hp, catalog);
                  return (
                    <button
                      key={hp.id}
                      type="button"
                      className={`gw-wt-card${active ? " active" : ""}`}
                      aria-pressed={active}
                      onClick={() =>
                        update(
                          (d) => applyHotendPreset(d, hp, catalog),
                          `Hotend → ${hp.short_name || hp.name}`
                        )
                      }
                    >
                      <div className="gw-wt-card-head">
                        <span className="gw-wt-card-title">{hp.short_name || hp.name}</span>
                        <span className="badge-pill">{hp.heater_power_w}W</span>
                      </div>
                      <span className="gw-wt-card-sub">
                        {hp.melt_zone_length_mm} mm melt zone{note ? ` · ${note}` : ""}
                      </span>
                    </button>
                  );
                })}
              </div>
            ) : (
              <p className="gw-hint">
                Installed: <strong>{spec.toolhead.hotend.name}</strong> (no additional cataloged
                hotend swaps listed for {spec.toolhead.name}).
              </p>
            )}

            <div className="gw-wt-inline-group">
              <span className="gw-wt-sub-label">Nozzle diameter &amp; material</span>
              <div className="gw-wt-pills" role="group" aria-label="Nozzle diameter">
                {NOZZLE_PILLS.map((sz) => (
                  <button
                    key={sz}
                    type="button"
                    className={`chip-btn${Math.abs(spec.toolhead.hotend.nozzle_diameter_mm - sz) < 0.01 ? " active" : ""}`}
                    aria-pressed={Math.abs(spec.toolhead.hotend.nozzle_diameter_mm - sz) < 0.01}
                    onClick={() =>
                      update((d) => {
                        d.toolhead.hotend.nozzle_diameter_mm = sz;
                      }, `Nozzle → ${sz} mm`)
                    }
                  >
                    {sz} mm
                  </button>
                ))}
              </div>
              <div className="gw-wt-pills" role="group" aria-label="Nozzle material">
                {GUIDED_NOZZLE_MATERIALS.slice(0, 3).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    className={`chip-btn${(spec.toolhead.hotend.nozzle_material || "brass_c360") === m.id ? " active" : ""}`}
                    aria-pressed={(spec.toolhead.hotend.nozzle_material || "brass_c360") === m.id}
                    onClick={() =>
                      update((d) => {
                        d.toolhead.hotend.nozzle_material = m.id;
                      }, `Nozzle Material → ${m.label}`)
                    }
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="field-row">
              <label htmlFor={filamentSelectId}>Primary Filament</label>
              <select
                id={filamentSelectId}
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
          </>
        )}

        {/* Q15: Bed Plate, Temp, Narrowed Bed Mounts & Z Mechanism */}
        {currentQ.id === "bed_and_z" && (
          <>
            <div className="gw-wt-inline-grid">
              <div className="gw-wt-inline-group">
                <span className="gw-wt-sub-label">Bed plate thickness</span>
                <div className="gw-wt-pills" role="group" aria-label="Bed plate thickness">
                  {BED_THICKNESS_PILLS.map((mm) => (
                    <button
                      key={mm}
                      type="button"
                      className={`chip-btn${Math.abs(spec.bed.plate_thickness_mm - mm) < 0.25 ? " active" : ""}`}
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
              </div>
              <div className="gw-wt-inline-group">
                <span className="gw-wt-sub-label">Typical bed temperature</span>
                <div className="gw-wt-pills" role="group" aria-label="Bed temperature">
                  {BED_TEMP_PILLS.map((t) => (
                    <button
                      key={t ?? "auto"}
                      type="button"
                      className={`chip-btn${spec.bed.target_temp_c === t ? " active" : ""}`}
                      aria-pressed={spec.bed.target_temp_c === t}
                      onClick={() =>
                        update((d) => {
                          if (t === undefined) delete d.bed.target_temp_c;
                          else d.bed.target_temp_c = t;
                        }, `Bed Temp → ${bedTargetLabel(t)}`)
                      }
                    >
                      {bedTargetLabel(t)}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="gw-wt-inline-group">
              <span className="gw-wt-sub-label">
                Bed mounting style
                {(spec.toolhead.z_probe_type === "cnc_tap" ||
                  spec.toolhead.z_probe_type === "printed_tap") &&
                  " (Tap-rated mounts shown first)"}
              </span>
              <div className="gw-wt-cards gw-wt-cards-scroll">
                {narrowedBedMounts.map((bm) => {
                  const active = (spec.bed.mount_type ?? "trident_3pt_standoffs") === bm.id;
                  return (
                    <button
                      key={bm.id}
                      type="button"
                      className={`gw-wt-card${active ? " active" : ""}`}
                      aria-pressed={active}
                      onClick={() =>
                        update((d) => {
                          d.bed.mount_type = bm.id as BedMountType;
                          clearModelOverrideGroup(d, "bed_mount");
                        }, `Bed Mount → ${bm.label}`)
                      }
                    >
                      <div className="gw-wt-card-head">
                        <span className="gw-wt-card-title">{bm.label}</span>
                        {bm.incompatibleWithTap && (
                          <span className="badge-pill warn">Not Tap-rated</span>
                        )}
                      </div>
                      <span className="gw-wt-card-sub">{bm.tacoNote}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="field-row">
              <label htmlFor={zMechSelectId}>
                Z Drive Mechanism ({isFlyingGantry ? "Belted-Z" : "Leadscrew / Ballscrew"})
              </label>
              <select
                id={zMechSelectId}
                value={spec.bed.z_leadscrew_type ?? "auto"}
                onChange={(e) => {
                  const val = e.target.value as ZLeadscrewType;
                  update((d) => {
                    d.bed.z_leadscrew_type = val;
                    clearModelOverrideGroup(d, "z_drive_mechanism");
                  }, `Z Drive Mechanism → ${val}`);
                }}
              >
                {visibleZDrives.map((z) => (
                  <option key={z.id} value={z.id}>
                    {z.label}
                  </option>
                ))}
              </select>
            </div>
          </>
        )}

        {currentQ.id === "simulate_next" && (
          <>
            <GuidedGoalControls goal={goal} onChange={onGoalChange} configuredAccel={spec.kinematics.max_accel_mm_s2} />
            <div className="gw-machine-summary">
              <div className="gw-machine-summary-head">
                <strong>{spec.name}</strong>
                <span className="gw-hint">Compared with {baselineLabel || "Stock"}</span>
                {shouldLockBaseline && (
                  <button type="button" className="chip-btn" disabled={!inputsCurrent || selecting}
                    onClick={() => onPinCurrentAsBaseline?.("My Current Machine")}>
                    Use as comparison baseline
                  </button>
                )}
              </div>
              <ul className="gw-machine-list">
                {machineSummary.map((item) => (
                  <li key={item.label} className="gw-wt-summary-row">
                    <span className="gw-machine-row-label">{item.label}</span>
                    <span className="gw-machine-row-val">{item.value}</span>
                  </li>
                ))}
              </ul>
            </div>

            <details className="sub-accordion">
              <summary>Compare parts and print time</summary>
              <div className="gw-wt-cards">
                {compareCategories.map((cat) => (
                  <button
                    key={cat.id}
                    type="button"
                    className="gw-wt-card"
                    disabled={!sim || !inputsCurrent || selecting}
                    onClick={() => onLaunchCompare(cat.id, false)}
                  >
                    <div className="gw-wt-card-head">
                      <span className="gw-wt-card-title">{cat.title}</span>
                      <span className="badge-pill">{cat.optionCount}</span>
                    </div>
                    <span className="gw-wt-card-sub">{cat.subtitle}</span>
                    <span className="gw-sim-card-cur">Now: {cat.currentSummary}</span>
                  </button>
                ))}
              </div>

              {compareCategories.length > 0 && (
                <button
                  type="button"
                  className="btn gw-sim-print-btn"
                  disabled={!sim || !inputsCurrent || selecting}
                  onClick={() =>
                    onLaunchCompare(
                      compareCategories.some((c) => c.id === "toolheads")
                        ? "toolheads"
                        : compareCategories[0].id,
                      true
                    )
                  }
                >
                  Simulate &amp; Time Upgrades on a Real Print (G-code)…
                </button>
              )}
            </details>
          </>
        )}
      </div>

      {/* Live Telemetry Preview Bar */}
      {sim && (
        <div className="gw-wt-live-bar">
          <span>
            Live model · <strong>{Math.round(achievableAccelMmS2(sim)).toLocaleString()} mm/s²</strong>
          </span>
          <span>
            Resonance <strong>{shaperResonanceHz(sim).toFixed(1)} Hz</strong>
          </span>
          <span>
            Flow <strong>{sim.thermal.max_volumetric_flow_mm3_s.toFixed(1)} mm³/s</strong>
          </span>
          <span>
            Score <strong>{sim.scores.composite.toFixed(1)}</strong>
          </span>
          {(loading || selecting) && <span className="badge-pill info">Updating…</span>}
        </div>
      )}

      {/* Modal Footer Navigation */}
      <footer className="gw-wt-footer">
        <button
          type="button"
          className="btn"
          disabled={selecting || currentIdx === 0}
          onClick={() => goToIndex(currentIdx - 1)}
        >
          ← Back
        </button>

        {currentQ.id === "simulate_next" ? (
          <>
            <button type="button" className="btn" disabled={selecting || !inputsCurrent}
              onClick={() => { onClose(); onShowMachine(); }}>
              View in 3D
            </button>
            <button type="button" className="btn primary" disabled={selecting || !inputsCurrent}
              onClick={() => { onClose(); onShowLimits(); }}>
              See my limits
            </button>
          </>
        ) : (
          <>
            <button type="button" className="gw-escape-link" onClick={onClose}>Exit to sidebar</button>
            <button type="button" className="btn primary" disabled={selecting || loading || needsModel}
              onClick={handleAdvance}>
              {needsModel ? "Choose a model" : isLastSetupQuestion ? "Review machine →" : "Next →"}
            </button>
          </>
        )}
      </footer>
    </UpgradeDialog>
  );
};

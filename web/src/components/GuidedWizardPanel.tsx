import React, { useMemo, useState } from "react";
import {
  BeltType,
  BracketMaterialType,
  BracingType,
  CatalogResponse,
  FrameFeetType,
  GantryHardwareKitType,
  HotendMountStyle,
  PrinterBOMResponse,
  PrinterSpecData,
  SimulationResponse,
  ToolheadMountMaterial,
} from "../types";
import { StudioMode } from "../utils/studioStorage";
import {
  BRACING_LABELS,
  Z_DRIVE_LABELS,
} from "../constants/printerLabels";
import { clearModelOverrideGroup } from "./ModelOverrideControl";
import {
  applyGantryHardwareKit,
  syncDriveModeWithHardwareKit,
  syncZArchitectureDefaults,
} from "../utils/kitPresets";
import {
  applyGuidedFix,
  buildGuidedProblems,
  mapStepProblemSeverity,
  WizardGoal,
} from "../utils/guidedDiagnostics";
import { ModifiedChangesPopover } from "./ModifiedChangesPopover";
import { countChangesByGuidedStep, SpecChangeItem } from "../utils/specDiff";

export interface GuidedWizardPanelProps {
  catalog: CatalogResponse | null;
  sim: SimulationResponse | null;
  baselineSim: SimulationResponse | null;
  bom: PrinterBOMResponse | null;
  baselineBom: PrinterBOMResponse | null;
  baselineLabel: string;
  selectedPreset: string;
  filamentId: string;
  onFilamentChange: (id: string) => void;
  spec: PrinterSpecData | null;
  onSpecChange: (next: PrinterSpecData, changeLabel?: string) => void;
  onOpenBaseMachineChooser: () => void;
  onOpenCompareDrawer: () => void;
  onOpenSavedBuilds: () => void;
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
  { id: 1, short: "2. Frame", title: "Frame & Enclosure" },
  { id: 2, short: "3. Motion", title: "Motion & Belts" },
  { id: 3, short: "4. Head", title: "Toolhead & Hotend" },
  { id: 4, short: "5. Bed", title: "Bed & Z-Axis" },
  { id: 5, short: "6. Review", title: "Upgrade Summary" },
] as const;

const GOAL_OPTIONS: Array<{ id: WizardGoal; label: string; hint: string }> = [
  { id: "accel", label: "Higher Accel", hint: "Push input-shaper safe acceleration" },
  { id: "quality", label: "Less Ringing", hint: "Cleaner corners & higher resonant frequencies" },
  { id: "flow", label: "Higher Flow", hint: "Print faster without melt-zone limits" },
  { id: "stiffness", label: "Stiffer Frame", hint: "Cut gantry & frame flex under load" },
  { id: "budget", label: "Best Value", hint: "Maximize performance per dollar" },
];

const GUIDED_MOUNT_MATERIALS: Array<{ id: BracketMaterialType; label: string }> = [
  { id: "abs_printed", label: "Printed ABS / ASA" },
  { id: "pet_cf_printed", label: "Printed PET-CF15" },
  { id: "pa12_cf_printed", label: "Printed PA12-CF" },
  { id: "ppa_cf_printed", label: "Printed PPA-CF" },
  { id: "aluminum_6061_t6", label: "CNC Aluminum 6061" },
  { id: "aluminum_7075_t6", label: "CNC Aluminum 7075" },
  { id: "sheet_metal_steel", label: "Sheet Metal Steel" },
];

const GUIDED_PANEL_MATERIALS: Array<{ id: string; label: string }> = [
  { id: "acrylic_pmma", label: "Acrylic (PMMA)" },
  { id: "polycarbonate", label: "Polycarbonate" },
  { id: "acm_dibond", label: "ACM / Dibond" },
  { id: "aluminum_5052_sheet", label: "Aluminum 5052 Sheet" },
  { id: "carbon_fiber_plate", label: "Carbon Fiber 3K Plate" },
];

const GUIDED_FEET_OPTIONS: Array<{ id: FrameFeetType; label: string }> = [
  { id: "rubber_feet", label: "Rubber Feet (Stock)" },
  { id: "rigid_bolted", label: "Rigid / Bolted to Bench" },
  { id: "anti_vib_pads", label: "Anti-Vibration Pads" },
  { id: "paver_on_foam", label: "Concrete Paver on Foam" },
];

const NOZZLE_SIZES = [0.25, 0.4, 0.5, 0.6, 0.8, 1.0];
const BUS_VOLTAGE_PRESETS = [24, 36, 48, 56, 60];

function cloneSpec(spec: PrinterSpecData): PrinterSpecData {
  return JSON.parse(JSON.stringify(spec)) as PrinterSpecData;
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
  filamentId,
  onFilamentChange,
  spec,
  onSpecChange,
  onOpenBaseMachineChooser,
  onOpenCompareDrawer,
  onOpenSavedBuilds,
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
  const step = controlledStep ?? localStep;
  const setStep = (next: number | ((prev: number) => number)) => {
    const resolved = typeof next === "function" ? next(step) : next;
    if (onStepChange) onStepChange(resolved);
    else setLocalStep(resolved);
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

  const activePresetMeta = useMemo(
    () => catalog?.presets.find((p) => p.id === selectedPreset) ?? null,
    [catalog, selectedPreset]
  );

  const stepChangeCounts = useMemo(
    () => countChangesByGuidedStep(specChanges),
    [specChanges]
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

  const panelThicknessChoices = [2, 3, 4, 5, 6, 8];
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

  // Popular frame & x-beam profiles from catalog
  const frameProfiles = catalog.profiles.filter(
    (p) => p.shape === "extrusion" || p.id.includes("extrusion") || p.id.includes("tube")
  );
  const xBeamProfiles = catalog.profiles.filter(
    (p) =>
      p.id.includes("extrusion") ||
      p.id.includes("tube") ||
      p.id.includes("cf_") ||
      p.id.includes("beam")
  );
  const belts = catalog.belts ?? [];
  const steppers = catalog.steppers ?? [];
  const gantryKits = catalog.gantry_hardware_kits ?? [];
  const gantryWeightClasses = catalog.gantry_weight_classes ?? [];
  const railProfiles = catalog.profiles.filter(
    (p) => p.id.includes("rail") || p.id.includes("rod")
  );
  const matchedWeightClass = gantryWeightClasses.find(
    (cls) => Math.abs(cls.carriage_mass_g - spec.gantry.carriage_mass_g) <= 6
  );

  const toolheadPresets = catalog.toolhead_presets ?? [];
  const hotendPresets = catalog.hotend_presets ?? [];
  const xyStepper = spec.kinematics.xy_stepper;
  const ratedCurrentA = xyStepper.rated_current_a || 2.0;
  const runCurrentA = xyStepper.run_current_a ?? Math.min(ratedCurrentA, 1.2);
  const runCurrentMaxA = Number(Math.max(ratedCurrentA * 1.25, 3.0).toFixed(1));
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
  const selectedToolheadValue = (() => {
    if (spec.toolhead.preset_id && toolheadPresets.some((tp) => tp.preset_id === spec.toolhead.preset_id)) {
      return spec.toolhead.preset_id;
    }
    const byName = toolheadPresets.find(
      (tp) => tp.name.toLowerCase() === (spec.toolhead.name || "").toLowerCase()
    );
    return byName ? byName.preset_id : spec.toolhead.preset_id || "custom";
  })();
  const selectedHotendValue = (() => {
    if (spec.toolhead.hotend.preset_id && hotendPresets.some((hp) => hp.id === spec.toolhead.hotend.preset_id)) {
      return spec.toolhead.hotend.preset_id;
    }
    const byName = hotendPresets.find(
      (hp) => hp.name.toLowerCase() === (spec.toolhead.hotend.name || "").toLowerCase()
    );
    return byName ? byName.id : "__custom__";
  })();

  const curAccel = sim
    ? Math.min(
        sim.modal_fea.shaper_x?.max_accel_mm_s2 ?? sim.kinematics.belt_max_accel_mm_s2 ?? 0,
        sim.modal_fea.shaper_y?.max_accel_mm_s2 ?? sim.kinematics.belt_max_accel_mm_s2 ?? 0
      )
    : 0;
  const baseAccel = baselineSim
    ? Math.min(
        baselineSim.modal_fea.shaper_x?.max_accel_mm_s2 ??
          baselineSim.kinematics.belt_max_accel_mm_s2 ??
          0,
        baselineSim.modal_fea.shaper_y?.max_accel_mm_s2 ??
          baselineSim.kinematics.belt_max_accel_mm_s2 ??
          0
      )
    : 0;
  const curFlow = sim?.thermal.max_volumetric_flow_mm3_s ?? 0;
  const baseFlow = baselineSim?.thermal.max_volumetric_flow_mm3_s ?? 0;
  const curScore = sim?.scores.composite ?? 0;
  const baseScore = baselineSim?.scores.composite ?? 0;
  const curCost =
    bom?.total_cost_usd ??
    sim?.bom_total_cost_usd ??
    sim?.geometry.mass_summary.estimated_material_cost_usd ??
    0;
  const baseCost =
    baselineBom?.total_cost_usd ??
    baselineSim?.bom_total_cost_usd ??
    baselineSim?.geometry.mass_summary.estimated_material_cost_usd ??
    0;

  return (
    <aside className="sidebar gw-sidebar">
      {/* Compact Stepper Header */}
      <div className="gw-header">
        <div className="gw-header-top">
          <span className="gw-eyebrow">Guided Upgrade Mode</span>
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
        <nav className="gw-stepper" aria-label="Guided setup steps">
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
      <div className="sidebar-scroll">
        {/* STEP 1: START */}
        {step === 0 && (
          <div className="section-card">
            <div className="section-title">
              <span>1. Your Printer &amp; Goal</span>
            </div>
            <p className="gw-step-intro">
              Pick your starting printer and what you want to improve — we&apos;ll rank your
              highest-impact upgrades live on the right. Click any part in 3D to jump straight to
              it.
            </p>

            <div className="gw-printer-box">
              <div className="gw-printer-box-info">
                <div className="gw-printer-name">
                  {activePresetMeta?.short_name || activePresetMeta?.name || spec.name}
                </div>
                <div className="gw-printer-sub">
                  {Math.round(spec.kinematics.build_volume_mm[0])}×
                  {Math.round(spec.kinematics.build_volume_mm[1])}×
                  {Math.round(spec.kinematics.build_volume_mm[2])} mm ·{" "}
                  {spec.architecture === "corexy"
                    ? `CoreXY (${spec.gantry.drive_mode.toUpperCase()})`
                    : spec.architecture.replace("_", " ")}
                </div>
              </div>
              <button
                type="button"
                className="btn"
                onClick={onOpenBaseMachineChooser}
              >
                Change Printer…
              </button>
            </div>

            <p className="gw-hint">
              Your stock printer is automatically pinned as the baseline ({baselineLabel || "Stock"})
              so every upgrade you test shows live before/after gains on the right.
            </p>

            <div className="sub-block">
              <div className="field-row">
                <label htmlFor="gw-filament">Primary Filament</label>
                <select
                  id="gw-filament"
                  value={filamentId}
                  onChange={(e) => onFilamentChange(e.target.value)}
                >
                  {catalog.filaments.map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.name} ({f.print_temp_c}°C)
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="sub-block">
              <label id="gw-goal-label" className="sub-block-title">
                What do you want to improve?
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
          </div>
        )}

        {/* STEP 2: FRAME & ENCLOSURE */}
        {step === 1 && (
          <div className="section-card">
            <div className="section-title">
              <span>2. Frame &amp; Enclosure</span>
            </div>
            <p className="gw-hint">
              Stiffer frame profiles, bracing, and bolted structural panels reduce low-frequency
              frame sway and let input shaper run faster.
            </p>

            <div className="field-row">
              <label htmlFor="gw-frame-profile">Frame Extrusion / Profile</label>
              <select
                id="gw-frame-profile"
                value={spec.frame.profile}
                onChange={(e) => {
                  const val = e.target.value;
                  const label = catalog.profiles.find((p) => p.id === val)?.name || val;
                  update((d) => {
                    d.frame.profile = val;
                    if (d.frame.upright_profile === val) {
                      d.frame.upright_profile = null;
                    }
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

            {isBoxFrame && (() => {
              const currentUpright = spec.frame.upright_profile ?? "";
              const isMixedUpright = Boolean(currentUpright) && currentUpright !== spec.frame.profile;
              const frameProfName =
                catalog.profiles.find((p) => p.id === spec.frame.profile)?.name || spec.frame.profile;
              return (
                <div className="field-row">
                  <label htmlFor="gw-corner-uprights">
                    <span>Corner Uprights Only</span>
                    {isMixedUpright && <span className="badge-pill info">Mixed Frame</span>}
                  </label>
                  <select
                    id="gw-corner-uprights"
                    value={currentUpright}
                    onChange={(e) => {
                      const raw = e.target.value;
                      const nextUpright = raw ? raw : null;
                      const nextLbl = nextUpright
                        ? catalog.profiles.find((p) => p.id === nextUpright)?.name || nextUpright
                        : "Same as Frame";
                      update((d) => {
                        d.frame.upright_profile = nextUpright;
                      }, `Corner Uprights → ${nextLbl}`);
                    }}
                  >
                    <option value="">Same as Frame ({frameProfName})</option>
                    {frameProfiles.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </div>
              );
            })()}

            <div className="field-row">
              <label htmlFor="gw-frame-bracing">Frame Bracing</label>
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

            <div className="sub-block">
              <div className="sub-block-title">Enclosure Panels</div>
              <div className="field-row">
                <label htmlFor="gw-panel-mounting">Panel Mounting</label>
                <select
                  id="gw-panel-mounting"
                  value={spec.frame.panel_mounting}
                  onChange={(e) => {
                    const val = e.target.value as "none" | "clip_enclosure" | "bolted_structural";
                    update((d) => {
                      d.frame.panel_mounting = val;
                      d.frame.enclosed_panels = val !== "none";
                      if (val !== "none") {
                        if (!d.frame.panel_material) d.frame.panel_material = "acrylic_pmma";
                        if (!d.frame.panel_thickness_mm) d.frame.panel_thickness_mm = 3;
                        if (d.frame.top_panel == null) d.frame.top_panel = true;
                      }
                    }, `Enclosure Panels → ${val.replace("_", " ")}`);
                  }}
                >
                  <option value="none">Open Frame (No Panels)</option>
                  <option value="clip_enclosure">Clip-In Enclosure (Thermal Only)</option>
                  <option value="bolted_structural">Bolted Structural Panels (Adds Stiffness)</option>
                </select>
              </div>

              {spec.frame.panel_mounting !== "none" && (
                <>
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
                            }, `Panel Thickness → ${val}mm`);
                          }}
                        >
                          {(panelThicknessChoices.includes(spec.frame.panel_thickness_mm)
                            ? panelThicknessChoices
                            : [...panelThicknessChoices, spec.frame.panel_thickness_mm].sort(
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

                  {isBoxFrame && (
                    <label className="checkbox-row">
                      <input
                        id="gw-mixed-panels"
                        type="checkbox"
                        checked={mixedPanelsEnabled}
                        onChange={(e) => {
                          const enabled = e.target.checked;
                          update(
                            (d) => {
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
                            },
                            enabled
                              ? "Panels: Uniform → Mixed Panel Materials"
                              : "Panels: Mixed → Uniform Panel Material"
                          );
                        }}
                      />
                      <span>Mixed Panel Materials (per wall)</span>
                    </label>
                  )}

                  {mixedPanelsEnabled && (
                    <div className="sub-block">
                      {(
                        [
                          { face: "rear", label: "Rear Panel" },
                          { face: "left", label: "Left Panel" },
                          { face: "right", label: "Right Panel" },
                          { face: "top", label: "Top Panel" },
                        ] as const
                      ).map(({ face, label }) => {
                        const { mat, thick } = resolvePanelFace(face);
                        const choices = panelThicknessChoices.includes(thick)
                          ? panelThicknessChoices
                          : [...panelThicknessChoices, thick].sort((a, b) => a - b);
                        return (
                          <div key={face} className="field-grid-2 wide-first">
                            <div className="field-row">
                              <label htmlFor={`gw-panel-${face}-mat`}>{label}</label>
                              <select
                                id={`gw-panel-${face}-mat`}
                                value={mat}
                                onChange={(e) => {
                                  const nextMat = e.target.value;
                                  update(
                                    (d) => {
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
                                    },
                                    `${label} → ${nextMat}`
                                  );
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
                                  update(
                                    (d) => {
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
                                    },
                                    `${label} Thickness → ${nextThick}mm`
                                  );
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
                </>
              )}
            </div>
          </div>
        )}

        {/* STEP 3: MOTION & BELTS */}
        {step === 2 && (
          <div className="section-card">
            <div className="section-title">
              <span>3. Motion &amp; Belts</span>
            </div>
            <p className="gw-hint">
              On most CoreXY printers, belt stretch, gantry mounts, and X-beam mass are the #1
              limiters of input-shaper acceleration.
            </p>

            {isCoreXY && gantryKits.length > 0 && (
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

            {isCoreXY && (
              <div className="field-row">
                <label id="gw-drive-mode-label">XY Drive Layout</label>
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
            )}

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

            <div className="field-row">
              <label htmlFor="gw-belt-tension">
                Belt Tension (N)
                {sim?.modal_fea.belt_dynamics && (
                  <span className="tension-hz-pill">
                    ~{Math.round(sim.modal_fea.belt_dynamics.pluck_hz_150mm_installed)} Hz @ 150mm
                  </span>
                )}
              </label>
              <div className="slider-row">
                <input
                  id="gw-belt-tension"
                  type="range"
                  min={20}
                  max={180}
                  step={5}
                  value={Math.round(spec.gantry.belt.pretension_n)}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    update((d) => {
                      d.gantry.belt.pretension_n = val;
                    }, `Belt Tension → ${val} N`);
                  }}
                />
                <input
                  type="number"
                  aria-label="Belt Tension in Newtons"
                  className="tension-num-input"
                  min={15}
                  max={220}
                  step={5}
                  value={Math.round(spec.gantry.belt.pretension_n)}
                  onChange={(e) => {
                    const val = Math.max(15, Math.min(220, Number(e.target.value) || 40));
                    update((d) => {
                      d.gantry.belt.pretension_n = val;
                    }, `Belt Tension → ${val} N`);
                  }}
                />
              </div>
            </div>

            <div className="sub-block">
              <div className="sub-block-title">X-Gantry Hardware</div>
              <div className="field-row">
                <label htmlFor="gw-x-beam">X-Axis Beam</label>
                <select
                  id="gw-x-beam"
                  value={spec.gantry.x_beam_profile}
                  onChange={(e) => {
                    const val = e.target.value;
                    const label = catalog.profiles.find((p) => p.id === val)?.name || val;
                    update((d) => {
                      d.gantry.x_beam_profile = val;
                      if (val.includes("cf_") || val.includes("carbon")) {
                        d.gantry.x_beam_material = "carbon_fiber";
                      } else if (val.includes("ti_") || val.includes("titanium")) {
                        d.gantry.x_beam_material = "titanium_grade5";
                      } else if (val.includes("steel")) {
                        d.gantry.x_beam_material = "steel_4140";
                      } else if (
                        d.gantry.x_beam_material === "carbon_fiber" ||
                        d.gantry.x_beam_material === "titanium_grade5" ||
                        d.gantry.x_beam_material === "steel_4140"
                      ) {
                        d.gantry.x_beam_material = "aluminum_6061_t6";
                      }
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
                <div className="slider-row">
                  <input
                    id="gw-carriage-mass"
                    type="range"
                    min={60}
                    max={600}
                    step={5}
                    value={Math.max(60, Math.min(600, Math.round(spec.gantry.carriage_mass_g)))}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      update((d) => {
                        d.gantry.carriage_mass_g = val;
                      }, `XY-Joints & Y-Carriages Mass → ${val}g`);
                    }}
                  />
                  <input
                    type="number"
                    aria-label="XY-Joints and Y-Carriages Mass in grams"
                    className="tension-num-input"
                    min={40}
                    max={1000}
                    step={5}
                    value={Math.round(spec.gantry.carriage_mass_g)}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (!Number.isFinite(v) || v < 40 || v > 1000) return;
                      update((d) => {
                        d.gantry.carriage_mass_g = v;
                      }, `XY-Joints & Y-Carriages Mass → ${v}g`);
                    }}
                  />
                </div>
              </div>
            </div>

            <div className="sub-block">
              <div className="sub-block-title">Motors &amp; Driver Power</div>

              <div className="field-row">
                <label htmlFor="gw-motor-model">XY Stepper Motor</label>
                <select
                  id="gw-motor-model"
                  value={selectedStepperValue}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    const chosen = steppers.find((s) => s.preset_id === nextId);
                    if (!chosen) return;
                    const nextRunA = Number(chosen.run_current_a.toFixed(1));
                    update((d) => {
                      d.kinematics.xy_stepper.preset_id = chosen.preset_id;
                      d.kinematics.xy_stepper.name = chosen.name;
                      d.kinematics.xy_stepper.holding_torque_nm = chosen.holding_torque_nm;
                      d.kinematics.xy_stepper.rated_current_a = chosen.rated_current_a;
                      d.kinematics.xy_stepper.run_current_a = nextRunA;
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
                      {xyStepper.name} — {Math.round(xyStepper.motor_mass_g)}g (Custom)
                    </option>
                  )}
                  {steppers.map((m) => (
                    <option key={m.preset_id} value={m.preset_id}>
                      {m.name} — {Math.round(m.motor_mass_g)}g
                    </option>
                  ))}
                </select>
                <div className="motor-spec-strip">
                  <span>{xyStepper.holding_torque_nm.toFixed(2)} N·m</span>
                  <span>•</span>
                  <span>{xyStepper.inductance_mh.toFixed(2).replace(/0$/, "")} mH</span>
                  <span>•</span>
                  <span>{ratedCurrentA.toFixed(1)}A rated</span>
                  <span>•</span>
                  <span>{xyStepper.steps_per_rev === 400 ? "0.9°" : "1.8°"}</span>
                </div>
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
                <div className="slider-row">
                  <input
                    id="gw-run-current"
                    type="range"
                    min={0.4}
                    max={runCurrentMaxA}
                    step={0.1}
                    value={Math.max(0.4, Math.min(runCurrentMaxA, runCurrentA))}
                    onChange={(e) => {
                      const val = Number(Number(e.target.value).toFixed(1));
                      update((d) => {
                        d.kinematics.xy_stepper.run_current_a = val;
                      }, `Drive Current → ${val.toFixed(1)}A`);
                    }}
                  />
                  <input
                    type="number"
                    aria-label="Drive Current in Amps"
                    className="tension-num-input"
                    min={0.4}
                    max={runCurrentMaxA}
                    step={0.1}
                    value={Number(runCurrentA.toFixed(1))}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (!Number.isFinite(v) || v < 0.4 || v > runCurrentMaxA) return;
                      update((d) => {
                        d.kinematics.xy_stepper.run_current_a = Number(v.toFixed(1));
                      }, `Drive Current → ${v.toFixed(1)}A`);
                    }}
                  />
                </div>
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
          </div>
        )}

        {/* STEP 4: TOOLHEAD & HOTEND */}
        {step === 3 && (
          <div className="section-card">
            <div className="section-title">
              <span>4. Toolhead &amp; Hotend</span>
            </div>
            <p className="gw-hint">
              A lighter, stiffer toolhead raises your X/Y resonance frequencies, while a longer
              melt-zone hotend lifts your volumetric flow ceiling.
            </p>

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
                    d.toolhead.preset_id = chosen.preset_id;
                    d.toolhead.name = chosen.name;
                    d.toolhead.total_mass_g = chosen.total_mass_g;
                    d.toolhead.cog_offset_mm = [...chosen.cog_offset_mm];
                    d.toolhead.nozzle_offset_mm = [...chosen.nozzle_offset_mm];
                    d.toolhead.offset_datum_rail_mount = chosen.offset_datum_rail_mount ?? "front";
                    const bodyMat = chosen.body_material ?? chosen.mount_material;
                    d.toolhead.mount_material = chosen.mount_material;
                    d.toolhead.carriage_mount_material = bodyMat;
                    d.toolhead.body_material = bodyMat;
                    d.toolhead.hotend_mount_material = bodyMat;
                    if (chosen.body_construction != null) {
                      if (d.toolhead.body_construction !== chosen.body_construction) {
                        clearModelOverrideGroup(d, "toolhead_construction");
                      }
                      d.toolhead.body_construction = chosen.body_construction;
                    }
                    const nextProbe = chosen.z_probe_type ?? "static_eddy";
                    if ((d.toolhead.z_probe_type ?? "static_eddy") !== nextProbe) {
                      clearModelOverrideGroup(d, "z_probe");
                    }
                    d.toolhead.z_probe_type = nextProbe;
                    if (chosen.internal_stiffness_n_per_mm != null) {
                      d.toolhead.internal_stiffness_n_per_mm = chosen.internal_stiffness_n_per_mm;
                    }
                    if (d.toolhead.extruder) {
                      d.toolhead.extruder.preset_id = "auto";
                      d.toolhead.extruder.type = chosen.extruder_type ?? "direct_drive";
                      if (chosen.extruder_gear_ratio != null) {
                        d.toolhead.extruder.gear_ratio = chosen.extruder_gear_ratio;
                      }
                    }
                    if (chosen.envelope_mm != null && chosen.envelope_mm.length === 3) {
                      d.toolhead.envelope_mm = [...chosen.envelope_mm];
                    }
                    if (chosen.default_hotend_preset_id) {
                      const hp = catalog.hotend_presets?.find(
                        (h) => h.id === chosen.default_hotend_preset_id
                      );
                      if (hp && d.toolhead.hotend) {
                        d.toolhead.hotend.preset_id = hp.id;
                        d.toolhead.hotend.name = hp.name;
                        d.toolhead.hotend.mount_style = hp.mount_style as HotendMountStyle;
                        d.toolhead.hotend.mass_g = hp.mass_g;
                        d.toolhead.hotend.overall_length_mm = hp.overall_length_mm;
                        d.toolhead.hotend.heater_power_w = hp.heater_power_w;
                        d.toolhead.hotend.block_material = hp.block_material;
                        d.toolhead.hotend.block_mass_g = hp.block_mass_g;
                        d.toolhead.hotend.nozzle_material = hp.nozzle_material;
                        d.toolhead.hotend.melt_zone_length_mm = hp.melt_zone_length_mm;
                        d.toolhead.hotend.heatbreak_material = hp.heatbreak_material;
                        d.toolhead.hotend.heatbreak_length_mm = hp.heatbreak_length_mm;
                        d.toolhead.hotend.heatbreak_wall_mm = hp.heatbreak_wall_mm;
                        d.toolhead.hotend.heatbreak_id_mm = hp.heatbreak_id_mm;
                        d.toolhead.hotend.heatsink_thermal_resistance_k_w =
                          hp.heatsink_thermal_resistance_k_w;
                        d.toolhead.hotend.structural_stiffness_n_per_mm =
                          hp.structural_stiffness_n_per_mm;
                        d.toolhead.hotend.max_temp_c = hp.max_temp_c;
                      }
                    }
                    if (chosen.part_cooling_cfm != null && d.toolhead.hotend) {
                      d.toolhead.hotend.part_cooling_cfm = chosen.part_cooling_cfm;
                    }
                    d.toolhead.cpap_blower_id = chosen.cpap_blower_id ?? "none";
                    if (chosen.cpap_hose_id_mm != null) {
                      d.toolhead.cpap_hose_id_mm = chosen.cpap_hose_id_mm;
                    }
                    d.toolhead.shared_heatsink_cpap_duct = Boolean(
                      chosen.shared_heatsink_cpap_duct
                    );
                    if (chosen.belt_plane_z_offset_mm != null) {
                      d.toolhead.belt_plane_z_offset_mm = chosen.belt_plane_z_offset_mm;
                    }
                    d.toolhead.nozzle_shield_mode = "auto";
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
              <label htmlFor="gw-th-material">Toolhead Mount Material</label>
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

            <div className="sub-block">
              <div className="sub-block-title">Hotend &amp; Nozzle</div>
              <div className="field-row">
                <label htmlFor="gw-hotend-preset">Hotend</label>
                <select
                  id="gw-hotend-preset"
                  value={selectedHotendValue}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    const chosen = hotendPresets.find((hp) => hp.id === nextId);
                    if (!chosen) return;
                    update((d) => {
                      d.toolhead.hotend.preset_id = chosen.id;
                      d.toolhead.hotend.name = chosen.name;
                      d.toolhead.hotend.mass_g = chosen.mass_g ?? 45;
                      if (d.toolhead.hotend.mount_style !== chosen.mount_style) {
                        clearModelOverrideGroup(d, "hotend_clamp");
                      }
                      d.toolhead.hotend.mount_style = chosen.mount_style as HotendMountStyle;
                      d.toolhead.hotend.structural_stiffness_n_per_mm =
                        chosen.structural_stiffness_n_per_mm;
                      d.toolhead.hotend.overall_length_mm = chosen.overall_length_mm;
                      d.toolhead.hotend.heater_power_w = chosen.heater_power_w;
                      d.toolhead.hotend.block_material = chosen.block_material;
                      d.toolhead.hotend.block_mass_g = chosen.block_mass_g;
                      d.toolhead.hotend.nozzle_material = chosen.nozzle_material;
                      d.toolhead.hotend.melt_zone_length_mm = chosen.melt_zone_length_mm;
                      d.toolhead.hotend.heatbreak_material = chosen.heatbreak_material;
                      d.toolhead.hotend.heatbreak_length_mm = chosen.heatbreak_length_mm;
                      d.toolhead.hotend.heatbreak_wall_mm = chosen.heatbreak_wall_mm;
                      d.toolhead.hotend.heatbreak_id_mm = chosen.heatbreak_id_mm;
                      d.toolhead.hotend.heatsink_thermal_resistance_k_w =
                        chosen.heatsink_thermal_resistance_k_w;
                      d.toolhead.hotend.max_temp_c = chosen.max_temp_c;
                      d.toolhead.nozzle_shield_mode = "auto";
                    }, `Hotend → ${chosen.short_name || chosen.name}`);
                  }}
                >
                  {selectedHotendValue === "__custom__" && (
                    <option value="__custom__">{spec.toolhead.hotend.name || "Custom Hotend"}</option>
                  )}
                  {hotendPresets.map((hp) => (
                    <option key={hp.id} value={hp.id}>
                      {hp.short_name || hp.name} ({hp.heater_power_w}W)
                    </option>
                  ))}
                </select>
              </div>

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
                      }, `Nozzle → ${val}mm`);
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
                  <label htmlFor="gw-heater-w">Heater (W)</label>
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
          </div>
        )}

        {/* STEP 5: BED & Z-AXIS */}
        {step === 4 && (
          <div className="section-card">
            <div className="section-title">
              <span>5. Bed &amp; Z-Axis</span>
            </div>
            <p className="gw-hint">
              Bed thickness controls thermal warp and Z stiffness, while benchtop feet determine
              whether the whole printer rocks at high acceleration.
            </p>

            <div className="field-row">
              <label htmlFor="gw-z-drive">Z-Axis Drive</label>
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
              <label htmlFor="gw-bed-thickness">Bed Plate Thickness (mm)</label>
              <input
                id="gw-bed-thickness"
                type="number"
                min={2}
                max={20}
                step={1}
                value={spec.bed.plate_thickness_mm}
                onChange={(e) => {
                  const val = Math.max(2, Math.min(20, Number(e.target.value) || 8));
                  update((d) => {
                    d.bed.plate_thickness_mm = val;
                  }, `Bed Thickness → ${val}mm`);
                }}
              />
            </div>

            <div className="field-row">
              <label htmlFor="gw-feet-type">Benchtop Feet / Isolation</label>
              <select
                id="gw-feet-type"
                value={spec.frame.feet_type ?? "rubber_feet"}
                onChange={(e) => {
                  const val = e.target.value as FrameFeetType;
                  update((d) => {
                    d.frame.feet_type = val;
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
          </div>
        )}

        {/* STEP 6: REVIEW & NEXT STEPS */}
        {step === 5 && (
          <div className="section-card">
            <div className="section-title">
              <span>6. Upgrade Summary</span>
              {loading && <span className="badge-pill info">Updating…</span>}
            </div>

            {sim && baselineSim ? (
              <div className="kpi-grid">
                <div className="kpi-box">
                  <div className="kpi-label">Score</div>
                  <div className="kpi-val">{curScore.toFixed(0)}</div>
                  <span
                    className={`badge-pill ${formatDeltaPct(curScore, baseScore, true).cls}`}
                  >
                    {formatDeltaPct(curScore, baseScore, true).text} vs stock
                  </span>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Safe Accel</div>
                  <div className="kpi-val">
                    {Math.round(curAccel).toLocaleString()}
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
                  <div className="kpi-label">Est. Cost Delta</div>
                  <div className="kpi-val">${Math.round(curCost).toLocaleString()}</div>
                  <span className={`badge-pill ${formatCostDelta(curCost, baseCost).cls}`}>
                    {formatCostDelta(curCost, baseCost).text}
                  </span>
                </div>
              </div>
            ) : (
              <p className="gw-hint">Waiting for simulation results…</p>
            )}

            {guidedProblems.length > 0 && (
              <div className="sub-block">
                <div className="sub-block-title">Remaining Top Problems</div>
                {guidedProblems.slice(0, 3).map((prob) => {
                  const topFix = prob.fixes[0];
                  return (
                    <div key={prob.id} className="gw-bottleneck-row">
                      <div className="gw-bottleneck-text">
                        <strong>{prob.title}</strong>
                        <span className="gw-bottleneck-pct">{prob.metric}</span>
                      </div>
                      <div className="gw-bottleneck-actions">
                        {topFix && (
                          <button
                            type="button"
                            className="chip-btn active"
                            title={topFix.impactHint}
                            onClick={() =>
                              onSpecChange(applyGuidedFix(spec, topFix), topFix.changeLabel)
                            }
                          >
                            {topFix.label}
                          </button>
                        )}
                        <button
                          type="button"
                          className="chip-btn"
                          onClick={() => setStep(prob.step)}
                        >
                          {prob.stepLabel}
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            <div className="sub-block">
              <div className="sub-block-title">Next Steps</div>
              <div className="gw-review-actions">
                <button
                  type="button"
                  className="btn primary"
                  disabled={!baselineSim || !sim}
                  onClick={onOpenCompareDrawer}
                >
                  Compare Stock vs. Upgraded
                </button>
                <div className="gw-review-actions-row">
                  <button type="button" className="btn" onClick={onOpenSavedBuilds}>
                    Save Build
                  </button>
                  <button type="button" className="btn" onClick={onCopyShareLink}>
                    {shareCopied ? "Link Copied ✓" : "Share Link"}
                  </button>
                </div>
                <button
                  type="button"
                  className="btn"
                  onClick={() => onStudioModeChange("standard")}
                >
                  Fine-Tune in Standard Studio →
                </button>
                <p className="gw-graduate-note">
                  Want belt tension curves, Klipper input-shaper graphs, or Kalico FOC tuning?
                  Standard Studio unlocks them while keeping your exact build.
                  {onOpenSettingsSearch && (
                    <>
                      {" "}
                      Or press <kbd className="topbar-kbd">⌘K</kbd> anytime to jump to any setting.
                    </>
                  )}
                </p>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Sticky Wizard Footer */}
      <div className="gw-footer">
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
        {step < WIZARD_STEPS.length - 1 ? (
          <button
            type="button"
            className="btn primary"
            onClick={() => setStep((s) => Math.min(WIZARD_STEPS.length - 1, s + 1))}
          >
            Next →
          </button>
        ) : (
          <button
            type="button"
            className="btn primary"
            onClick={() => setStep(0)}
          >
            Start Over
          </button>
        )}
      </div>
    </aside>
  );
};

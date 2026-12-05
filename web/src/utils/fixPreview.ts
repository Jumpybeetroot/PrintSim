import { PrinterBOMResponse, PrinterSpecData, SimulationResponse } from "../types";
import type { GuidedProblem, WizardGoal } from "./guidedDiagnostics";
import {
  achievableAccelMmS2,
  buildCostUsd,
  formatUsd,
  inertialFlexUm,
  shaperResonanceHz,
} from "./simMetrics";

/** Result of a background "what-if" simulate for one candidate fix (never committed to history). */
export interface FixPreviewResult {
  sim: SimulationResponse;
  bom: PrinterBOMResponse | null;
}

/** Runs a candidate spec through the same engine as a real edit; null if aborted or failed. */
export type FixPreviewRunner = (
  candidate: PrinterSpecData,
  signal: AbortSignal,
  scope?: "hardware"
) => Promise<FixPreviewResult | null>;

export type FixDeltaTone = "good" | "bad" | "neutral";

export function upgradePreviewGoal(kind: GuidedProblem["category"] | "hotend", goal: WizardGoal): WizardGoal {
  if (kind === "hotend") return "flow";
  if (kind === "belt" && goal === "flow") return "accel";
  return goal;
}

type PhysicalGoal = Exclude<WizardGoal, "budget">;
const PHYSICAL_READINGS: Record<PhysicalGoal, (sim: SimulationResponse) => number> = {
  accel: achievableAccelMmS2,
  quality: shaperResonanceHz,
  stiffness: inertialFlexUm,
  flow: (sim) => sim.thermal.max_volumetric_flow_mm3_s,
};

// Small changes in secondary readings are below the useful resolution of the preview.
const SECONDARY_METRICS: ReadonlyArray<{ goal: PhysicalGoal; minChange: number }> = [
  { goal: "accel", minChange: 50 },
  { goal: "quality", minChange: 0.5 },
  { goal: "stiffness", minChange: 0.2 },
  { goal: "flow", minChange: 0.2 },
];

const GOAL_LABEL = {
  accel: "Achievable acceleration", quality: "Limiting resonance", flow: "Maximum flow",
  stiffness: "Inertial nozzle flex", budget: "Cost per Hz",
};
const GOAL_UNITS = { accel: "mm/s²", quality: "Hz", flow: "mm³/s", stiffness: "µm" };

function goalValue(sim: SimulationResponse, bom: PrinterBOMResponse | null, goal: WizardGoal) {
  if (goal !== "budget") return PHYSICAL_READINGS[goal](sim);
  const cost = buildCostUsd(sim, bom);
  return cost == null ? null : cost / Math.max(1, shaperResonanceHz(sim));
}

function goalPrecision(goal: WizardGoal) {
  if (goal === "budget") return 2;
  return goal === "accel" ? 0 : 1;
}

function formatGoalValue(value: number, goal: WizardGoal) {
  if (goal === "budget") return `${formatUsd(value, 2)}/Hz`;
  const digits = goalPrecision(goal);
  return `${value.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits })} ${GOAL_UNITS[goal]}`;
}

/** The primary reading in a Guided upgrade preview uses the same measure as Compare. */
export function guidedGoalReading(
  sim: SimulationResponse, bom: PrinterBOMResponse | null, goal: WizardGoal
): { label: string; text: string } {
  const value = goalValue(sim, bom, goal);
  return {
    label: GOAL_LABEL[goal],
    text: value == null || !Number.isFinite(value) ? "Unknown" : formatGoalValue(value, goal),
  };
}

function lowerGoalValueIsBetter(goal: WizardGoal) {
  return goal === "stiffness" || goal === "budget";
}

/** Positive when the goal improves at the precision displayed in Studio. */
export function guidedGoalGain(
  current: FixPreviewResult, preview: FixPreviewResult, goal: WizardGoal
): number | null {
  const before = goalValue(current.sim, current.bom, goal);
  const after = goalValue(preview.sim, preview.bom, goal);
  if (before == null || after == null || !Number.isFinite(before) || !Number.isFinite(after)) {
    return null;
  }
  // Subtract at the displayed precision so the change agrees with the two readings.
  const scale = 10 ** goalPrecision(goal);
  const delta = (Math.round(after * scale) - Math.round(before * scale)) / scale;
  return lowerGoalValueIsBetter(goal) ? -delta : delta;
}

export function guidedGoalDelta(
  current: FixPreviewResult, preview: FixPreviewResult, goal: WizardGoal
): {text: string; tone: FixDeltaTone} {
  const gain = guidedGoalGain(current, preview, goal);
  if (gain === null) return { text: "Unknown", tone: "neutral" };
  if (gain === 0) return { text: "No change", tone: "neutral" };
  const delta = lowerGoalValueIsBetter(goal) ? -gain : gain;
  return {
    text: `${delta > 0 ? "+" : "−"}${formatGoalValue(Math.abs(delta), goal)}`,
    tone: gain > 0 ? "good" : "bad",
  };
}

export function addedCostCents(before: number | null, after: number | null): number | null {
  if (before == null || after == null || !Number.isFinite(before) || !Number.isFinite(after)) return null;
  return Math.round(after * 100) - Math.round(before * 100);
}

export function formatAddedCost(before: number | null, after: number | null): string {
  const cents = addedCostCents(before, after);
  if (cents === null) return "Unknown";
  if (cents === 0) return "$0";
  const digits = cents % 100 ? 2 : 0;
  return `${cents > 0 ? "+" : "−"}${formatUsd(Math.abs(cents) / 100, digits)}`;
}

export function previewCostChange(
  sim: SimulationResponse, bom: PrinterBOMResponse | null, preview: FixPreviewResult
): string {
  const delta = formatAddedCost(buildCostUsd(sim, bom), buildCostUsd(preview.sim, preview.bom));
  if (delta === "Unknown") return "Cost change unknown";
  return delta === "$0" ? "No cost change" : `${delta} build cost`;
}

export function secondaryUpgradeReadings(current: FixPreviewResult, preview: FixPreviewResult, primary: WizardGoal) {
  const readings = SECONDARY_METRICS.flatMap(({ goal, minChange }) => {
    if (goal === primary) return [];
    const gain = guidedGoalGain(current, preview, goal);
    if (gain == null || Math.abs(gain) < minChange) return [];
    const before = guidedGoalReading(current.sim, current.bom, goal);
    const after = guidedGoalReading(preview.sim, preview.bom, goal);
    return [{ goal, label: before.label, before: before.text, after: after.text, worse: gain < 0 }];
  });
  return readings.sort((a, b) => Number(b.worse) - Number(a.worse)).slice(0, 3);
}

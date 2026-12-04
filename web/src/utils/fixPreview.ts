import { PrinterBOMResponse, PrinterSpecData, SimulationResponse } from "../types";
import type { WizardGoal } from "./guidedDiagnostics";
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
  signal: AbortSignal
) => Promise<FixPreviewResult | null>;

export type FixDeltaTone = "good" | "bad" | "neutral";

export interface FixDeltaChip {
  key: "accel" | "freq" | "flex" | "flow" | "cost";
  text: string;
  tone: FixDeltaTone;
}

interface MetricDef {
  key: FixDeltaChip["key"];
  value: (sim: SimulationResponse, bom: PrinterBOMResponse | null) => number | null;
  higherIsBetter: boolean;
  /** Changes smaller than this are noise and are not shown. */
  eps: number;
  format: (delta: number) => string;
}

const signed = (d: number, digits = 0) =>
  `${d > 0 ? "+" : d < 0 ? "−" : ""}${Math.abs(d).toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  })}`;

const METRICS: Record<FixDeltaChip["key"], MetricDef> = {
  accel: {
    key: "accel",
    value: (s) => achievableAccelMmS2(s),
    higherIsBetter: true,
    eps: 50,
    format: (d) => `${signed(Math.round(d / 50) * 50)} mm/s² accel`,
  },
  freq: {
    key: "freq",
    value: (s) => shaperResonanceHz(s),
    higherIsBetter: true,
    eps: 0.5,
    format: (d) => `${signed(d, Math.abs(d) < 10 ? 1 : 0)} Hz`,
  },
  flex: {
    key: "flex",
    value: (s) => inertialFlexUm(s),
    higherIsBetter: false,
    eps: 0.2,
    format: (d) => `${signed(d, 1)} µm flex`,
  },
  flow: {
    key: "flow",
    value: (s) => s.thermal.max_volumetric_flow_mm3_s,
    higherIsBetter: true,
    eps: 0.2,
    format: (d) => `${signed(d, 1)} mm³/s flow`,
  },
  cost: {
    key: "cost",
    value: (s, b) => buildCostUsd(s, b),
    higherIsBetter: false,
    eps: 1,
    format: (d) => `${d > 0 ? "+" : "−"}$${Math.round(Math.abs(d)).toLocaleString()}`,
  },
};

/** Which result leads for each goal; cost is always shown last when it changes. */
const GOAL_ORDER: Record<WizardGoal, Array<FixDeltaChip["key"]>> = {
  accel: ["accel", "freq", "flex", "flow"],
  quality: ["freq", "accel", "flex", "flow"],
  flow: ["flow", "accel", "freq", "flex"],
  stiffness: ["flex", "freq", "accel", "flow"],
  budget: ["accel", "freq", "flex", "flow"],
};

const GOAL_LABEL = {
  accel: "Achievable acceleration", quality: "Limiting resonance", flow: "Maximum flow",
  stiffness: "Inertial nozzle flex", budget: "Cost per Hz",
};
const GOAL_UNITS = { accel: "mm/s²", quality: "Hz", flow: "mm³/s", stiffness: "µm" };

function goalValue(sim: SimulationResponse, bom: PrinterBOMResponse | null, goal: WizardGoal) {
  if (goal !== "budget") return METRICS[GOAL_ORDER[goal][0]].value(sim, bom);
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
  const digits = Math.abs(cents) < 100 ? 2 : 0;
  return `${cents > 0 ? "+" : "−"}${formatUsd(Math.abs(cents) / 100, digits)}`;
}

export function previewCostChange(
  sim: SimulationResponse, bom: PrinterBOMResponse | null, preview: FixPreviewResult
): string {
  const delta = formatAddedCost(buildCostUsd(sim, bom), buildCostUsd(preview.sim, preview.bom));
  if (delta === "Unknown") return "Cost change unknown";
  return delta === "$0" ? "No cost change" : `${delta} build cost`;
}

export interface FixPreviewSummary {
  chips: FixDeltaChip[];
  /** True when nothing measurable changed (no chips at all). */
  noChange: boolean;
}

/**
 * Turns a background preview into at most three performance chips (goal metric first) plus
 * the cost change. Only real simulated differences are shown, never estimates.
 */
export function summarizeFixPreview(
  cur: SimulationResponse,
  curBom: PrinterBOMResponse | null,
  preview: FixPreviewResult,
  goal: WizardGoal
): FixPreviewSummary {
  const chipFor = (def: MetricDef, curB: PrinterBOMResponse | null, nextB: PrinterBOMResponse | null) => {
    const next = def.value(preview.sim, nextB);
    const baseline = def.value(cur, curB);
    if (next == null || baseline == null) return null;
    const delta = next - baseline;
    if (!Number.isFinite(delta) || Math.abs(delta) < def.eps) return null;
    const improved = def.higherIsBetter ? delta > 0 : delta < 0;
    const tone: FixDeltaTone = def.key === "cost" ? (improved ? "good" : "neutral") : improved ? "good" : "bad";
    return { key: def.key, text: def.format(delta), tone } satisfies FixDeltaChip;
  };

  const perf = GOAL_ORDER[goal]
    .map((k) => chipFor(METRICS[k], curBom, preview.bom))
    .filter((c): c is FixDeltaChip => c != null);
  // Keep the goal metric when it changed, then the next biggest movers, up to three.
  const chips = perf.slice(0, 3);
  const costChip = chipFor(METRICS.cost, curBom, preview.bom);
  if (costChip) chips.push(costChip);
  else if (goal === "budget" && (buildCostUsd(cur, curBom) == null || buildCostUsd(preview.sim, preview.bom) == null)) {
    chips.push({ key: "cost", text: "Cost unknown", tone: "neutral" });
  }
  return { chips, noChange: chips.length === 0 };
}

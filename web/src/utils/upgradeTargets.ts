import type { SimulationResponse } from "../types";
import { addedCostCents } from "./fixPreview";
import { achievableAccelMmS2, formatUsd } from "./simMetrics";

export interface UpgradeTargetInputs {
  speed_mm_s: string;
  layer_height_mm: string;
  line_width_mm: string;
  acceleration_mm_s2: string;
  max_added_cost_usd: string;
}

export function createUpgradeTargets(): UpgradeTargetInputs {
  return { speed_mm_s: "", layer_height_mm: "0.2", line_width_mm: "0.4", acceleration_mm_s2: "", max_added_cost_usd: "" };
}

function decimal(raw: string): number | null {
  if (!/^(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(raw.trim())) return null;
  const value = Number(raw);
  return Number.isFinite(value) ? value : null;
}

export function readUpgradeTargets(raw: unknown): UpgradeTargetInputs {
  const inputs = createUpgradeTargets();
  if (!raw || typeof raw !== "object") return inputs;
  for (const field of Object.keys(inputs) as Array<keyof UpgradeTargetInputs>) {
    const saved = (raw as Record<string, unknown>)[field];
    if (typeof saved !== "string" && typeof saved !== "number") continue;
    const text = String(saved).trim();
    const value = decimal(text);
    if (text === "" || (value !== null && (field === "max_added_cost_usd" || value > 0))) inputs[field] = text;
  }
  return inputs;
}

export interface UpgradeTarget {
  goal: "flow" | "accel";
  value: number;
  text: string;
}

export function performanceTarget(inputs: UpgradeTargetInputs, hotends: boolean): UpgradeTarget | null {
  let value: number | null;
  if (hotends) {
    const speed = decimal(inputs.speed_mm_s);
    const height = decimal(inputs.layer_height_mm);
    const width = decimal(inputs.line_width_mm);
    if (!speed || !height || !width) return null;
    value = speed * height * width;
  } else {
    value = decimal(inputs.acceleration_mm_s2);
  }
  if (!value || !Number.isFinite(value)) return null;
  const amount = value.toLocaleString(undefined, { maximumSignificantDigits: 8 });
  return { goal: hotends ? "flow" : "accel", value, text: `${amount} ${hotends ? "mm³/s" : "mm/s²"}` };
}

export function targetMargin(sim: SimulationResponse, target: UpgradeTarget): { text: string; meets: boolean | null } {
  const flow = target.goal === "flow";
  const capacity = flow ? sim.thermal?.max_volumetric_flow_mm3_s : achievableAccelMmS2(sim);
  if (capacity == null || !Number.isFinite(capacity) || capacity < 0) return { text: "Capacity unknown", meets: null };
  const delta = capacity - target.value;
  // A decimal flow target can accumulate floating-point error when multiplying the three inputs.
  const tolerance = 4 * Number.EPSILON * Math.max(target.value, capacity);
  if (Math.abs(delta) <= tolerance) {
    return { text: "Meets target exactly", meets: true };
  }
  const resolution = flow ? 0.1 : 1;
  const difference = Math.abs(delta);
  const amount = difference + tolerance < resolution ? `<${resolution}` : difference.toLocaleString(undefined, { maximumFractionDigits: flow ? 1 : 0 });
  return { text: `${amount} ${flow ? "mm³/s" : "mm/s²"} ${delta > 0 ? "headroom" : "short"}`, meets: delta > 0 };
}

export function budgetLimitCents(inputs: UpgradeTargetInputs): number | null {
  const usd = decimal(inputs.max_added_cost_usd);
  if (usd === null) return null;
  const scaled = usd * 100;
  const cents = Math.floor(scaled + Number.EPSILON * scaled);
  return Number.isSafeInteger(cents) ? cents : null;
}

export function budgetFeedback(before: number | null, after: number | null, limitCents: number): string {
  const added = addedCostCents(before, after);
  if (added === null) return "Price unknown";
  const cost = (cents: number) => formatUsd(cents / 100, cents % 100 ? 2 : 0);
  return added <= limitCents ? `Within ${cost(limitCents)} budget` : `${cost(added - limitCents)} over budget`;
}

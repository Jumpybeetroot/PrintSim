import type { PrintUpgradePayoff } from "../types";
import type { UpgradePrintSource } from "../components/UpgradePrintSource";
import type { UpgradePrintBuild, UpgradePrintResult, UpgradePrintRun } from "./upgradePrintRun";
import { addedCostCents, type FixPreviewResult } from "./fixPreview";
import { achievableAccelMmS2, buildCostUsd } from "./simMetrics";

export function printSourceName(source: UpgradePrintSource) {
  if (source.kind === "studio") return "Current Studio G-code";
  if (source.kind === "file") return source.file?.name ?? "G-code file";
  return "Built-in benchmark";
}

// Use the displayed before and after times so the saving agrees with both the table and the receipt.
export function printTimeSaved(before: number, after: number) {
  return (Math.round(before * 10) - Math.round(after * 10)) / 10;
}

export function formatPrintDuration(seconds: number) {
  const tenths = Math.round(seconds * 10);
  if (tenths < 600) return `${tenths / 10} s`;
  const hours = Math.floor(tenths / 36000);
  const minutes = Math.floor(tenths / 600) % 60;
  const rest = (tenths % 600) / 10;
  return [hours && `${hours} h`, minutes && `${minutes} min`, rest && `${rest} s`].filter(Boolean).join(" ");
}

export function printUpgradePayoff(
  run: UpgradePrintRun | null, source: UpgradePrintSource, current: UpgradePrintBuild | null,
  upgrade: UpgradePrintBuild | null,
): PrintUpgradePayoff | undefined {
  if (!run || run.source !== source || !current || !upgrade) return;
  // snapshot matches each build's exact motion limits as well as its option ID.
  const estimates = run.snapshot([current, upgrade]).result?.results;
  const before = estimates?.find((row) => row.id === current.id);
  const after = estimates?.find((row) => row.id === upgrade.id);
  if (!before || !after) return;
  return {
    upgradeLabel: upgrade.label, printName: printSourceName(source),
    before_time_s: before.time_s, after_time_s: after.time_s, added_cost_usd: upgrade.addedCostUsd,
  };
}

export function upgradePrintBuild(
  id: string, label: string, preview: FixPreviewResult, currentCost: number | null,
): UpgradePrintBuild | null {
  const { sim, bom } = preview;
  const kin = sim.spec.kinematics;
  const motorSpeed = sim.motion_limits?.motor_max_velocity_mm_s ?? sim.kinematics?.motor_max_velocity_mm_s;
  if (motorSpeed == null) return null;
  const speed = Math.min(kin.max_velocity_mm_s, motorSpeed);
  const accel = Math.min(kin.max_accel_mm_s2, achievableAccelMmS2(sim));
  const flow = sim.thermal.max_volumetric_flow_mm3_s;
  if (![speed, accel, flow].every((value) => Number.isFinite(value) && value > 0)) return null;
  const cost = addedCostCents(currentCost, buildCostUsd(sim, bom));
  return {
    id, label, addedCostUsd: cost === null ? null : cost / 100,
    max_flow_mm3_s: flow, max_speed_mm_s: speed, max_accel_mm_s2: accel,
    max_z_speed_mm_s: kin.max_z_velocity_mm_s, max_z_accel_mm_s2: kin.max_z_accel_mm_s2,
    square_corner_velocity_mm_s: kin.square_corner_velocity_mm_s,
    filament_diameter_mm: sim.spec.toolhead.extruder?.filament_diameter_mm,
  };
}

export async function compareUpgradePrint(
  gcodeText: string | null, builds: UpgradePrintBuild[], signal?: AbortSignal,
): Promise<UpgradePrintResult> {
  const response = await fetch("/api/upgrades/compare-print", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      gcode_text: gcodeText,
      builds: builds.map(({ label, addedCostUsd, ...limits }) => limits),
    }),
    signal,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === "string" ? error.detail : `Print comparison failed (HTTP ${response.status}).`);
  }
  return response.json();
}

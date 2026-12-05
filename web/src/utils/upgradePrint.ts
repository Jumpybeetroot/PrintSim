import type { UpgradePrintBuild, UpgradePrintResult } from "../components/UpgradePrintComparison";
import { addedCostCents, type FixPreviewResult } from "./fixPreview";
import { achievableAccelMmS2, buildCostUsd } from "./simMetrics";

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

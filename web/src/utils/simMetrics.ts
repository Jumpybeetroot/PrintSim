import { PrinterBOMResponse, SimulationResponse } from "../types";

/**
 * Headline KPI values shared by the Overview tiles, Change Impact and Guided fix previews,
 * so every place that says "resonance" or "accel" means the same number.
 */

/**
 * Shaper-relevant resonance: the effective frequency of the limiting axis (the one input
 * shaping and safe accel are set by). Falls back to the lower of the X/Y effective modes,
 * then to the whole-structure fundamental. The bare fundamental (f₁) can belong to a frame
 * or panel mode, so it can drop while both axes get faster; it is not used as the headline.
 */
export function shaperResonanceHz(sim: SimulationResponse): number {
  const mod = sim.modal_fea;
  const lim = mod.limiting_modal_summary?.effective_freq_hz;
  if (lim != null && Number.isFinite(lim) && lim > 0) return lim;
  const axes = [mod.shaper_x?.effective_freq_hz, mod.shaper_y?.effective_freq_hz].filter(
    (v): v is number => v != null && Number.isFinite(v) && v > 0
  );
  if (axes.length > 0) return Math.min(...axes);
  return mod.fundamental_freq_hz;
}

export function achievableAccelMmS2(sim: SimulationResponse): number {
  return sim.motion_limits?.achievable_max_accel_mm_s2 ?? sim.modal_fea.recommended_max_accel_mm_s2;
}

export function inertialFlexUm(sim: SimulationResponse): number {
  const fea = sim.static_fea;
  const fx = fea.structural_flex_x_um != null && fea.structural_flex_x_um > 0
    ? fea.structural_flex_x_um
    : fea.accel_deflection_x_um;
  const fy = fea.structural_flex_y_um != null && fea.structural_flex_y_um > 0
    ? fea.structural_flex_y_um
    : fea.accel_deflection_y_um;
  return Math.max(fx, fy);
}

export function buildCostUsd(sim?: SimulationResponse | null, bom?: PrinterBOMResponse | null): number | null {
  if (bom?.total_cost_usd !== undefined) return bom.total_cost_usd;
  return sim?.bom_total_cost_usd ?? null;
}

export function formatUsd(cost: number | null | undefined, digits = 0): string {
  return cost == null ? "Unknown" : `$${cost.toLocaleString(undefined, {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
  })}`;
}

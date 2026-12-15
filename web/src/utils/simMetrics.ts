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

/** Match the upgrade preview's rounding at ties such as 40.55 Hz. */
export function displayHz(value: number): string {
  return value.toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
}

/** Structural modes have display numbers which need not equal their array index + 1. */
export function limitingModeIndex(sim: SimulationResponse | null): number {
  const modes = sim?.modal_fea.modes;
  if (!modes?.length) return -1;
  const number = sim?.modal_fea.limiting_modal_summary?.primary_structural_mode_number;
  const byNumber = modes.findIndex((mode) => mode.mode_number === number);
  return byNumber >= 0 ? byNumber : modes.findIndex((mode) => mode.is_primary_limiting_mode);
}

/** Rank loads by structural flex. Net nozzle motion can be smaller when the
 * frame and toolhead bend in opposite directions. Older reports only have net motion. */
export function inertialFlex(sim: SimulationResponse) {
  const fea = sim.static_fea;
  const fx = fea.structural_flex_x_um != null && fea.structural_flex_x_um > 0
    ? fea.structural_flex_x_um
    : fea.accel_deflection_x_um;
  const fy = fea.structural_flex_y_um != null && fea.structural_flex_y_um > 0
    ? fea.structural_flex_y_um
    : fea.accel_deflection_y_um;
  const axis = fx === fy ? "X/Y" : fy > fx ? "Y" : "X";
  return { axis, um: Math.max(fx, fy), xUm: fx, yUm: fy } as const;
}

export function inertialFlexUm(sim: SimulationResponse): number {
  return inertialFlex(sim).um;
}

export function buildCostUsd(sim?: SimulationResponse | null, bom?: PrinterBOMResponse | null): number | null {
  if (bom?.total_cost_usd !== undefined) return bom.total_cost_usd;
  return sim?.bom_total_cost_usd ?? null;
}

/** Best Value uses the cost of the complete build and the limiting resonance. */
export function buildCostPerHz(sim: SimulationResponse, bom?: PrinterBOMResponse | null): number | null {
  const cost = buildCostUsd(sim, bom);
  const hz = shaperResonanceHz(sim);
  if (cost == null || !Number.isFinite(cost) || !Number.isFinite(hz) || hz <= 0) return null;
  return cost / Math.max(1, hz);
}

export function formatUsd(cost: number | null | undefined, digits = 0): string {
  return cost == null ? "Unknown" : `$${cost.toLocaleString(undefined, {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
  })}`;
}

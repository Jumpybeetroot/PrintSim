import type { ToolpathSegment, VirtualPrintReport } from "../types";

export type PrintChannel = "surface" | "flow" | "ringing" | "dimensions";
export const INSPECTION_TOLERANCES_UM = [20, 50, 100, 200] as const;

// A number is a physical magnitude in the channel's units. Named colors are
// reserved for discrete flags, unavailable values and unannotated paths.
export type PrintTone = "muted" | "accent" | "red" | "purple" | "amber" | number;
type Band = { from: number; to: number; tone: PrintTone; thick?: boolean };

export interface PrintTrace {
  move: ToolpathSegment;
  bands: Band[];
  cornerUm?: number;
}

export interface PrintMap {
  traces: PrintTrace[];
  peak?: { move: ToolpathSegment; fraction: number; value: number };
  scaleMax: number;
  toleranceUm: number;
  shownAboveTolerance: number;
  meanFlow: boolean;
  sampled: boolean;
  legacy: boolean;
}

/** Fractional intervals stay on the move even after API rounding of XYZ endpoints. */
export function mapPrintDefects(
  report: VirtualPrintReport,
  channel: PrintChannel,
  lastLayer: number,
  toleranceUm = 100
): PrintMap {
  const meanFlow = channel === "flow" && !report.segments.some(
    (move) => move.is_extrusion && move.peak_volumetric_flow_mm3_s != null
  );
  const result: PrintMap = {
    traces: [],
    scaleMax: (channel === "ringing" ? report.max_ringing_amplitude_um :
      channel === "dimensions" ? report.max_corner_smoothing_um :
        channel === "flow" && !meanFlow ? report.peak_volumetric_flow_mm3_s : 0) ?? 0,
    toleranceUm,
    shownAboveTolerance: 0,
    meanFlow,
    sampled: report.segments.length < report.total_moves,
    legacy: false,
  };
  for (const move of report.segments) {
    if (!move.is_extrusion) continue;
    const value = channel === "ringing" ? move.ringing_entry_um :
      channel === "dimensions" ? move.corner_smoothing_um :
        channel === "flow" ? (meanFlow ? move.volumetric_flow_mm3_s : move.peak_volumetric_flow_mm3_s) : undefined;
    // Keep one scale through layer changes, even for reports without job maxima.
    result.scaleMax = Math.max(result.scaleMax, value ?? 0);
    if (move.layer_index > lastLayer) continue;
    const [x, y, z] = move.start_mm;
    const [u, v, w] = move.end_mm;
    const length = Math.hypot(u - x, v - y, w - z);
    if (!(length > 0)) continue;
    const faults = move.defects ?? [move.defect];
    const trace: PrintTrace = { move, bands: [] };
    let peak = value ?? 0;
    let fraction = 0;
    if (channel !== "surface" && value == null) result.legacy = true;
    if (channel === "dimensions") {
      if (peak > 0) trace.cornerUm = peak;
      if (peak > toleranceUm) result.shownAboveTolerance++;
      trace.bands.push({ from: 0, to: 1, tone: "muted" });
    } else if (channel === "flow") {
      trace.bands.push({ from: 0, to: 1, tone: value ?? "muted" });
    } else if (channel === "ringing") {
      // The amplitude sample is at move entry. Only the visible distance is
      // spatially resolved along this move. Do not invent a linear decay.
      const span = move.ringing_visible_length_mm;
      if (span == null) result.legacy = true;
      const to = span == null ? (faults.includes("ringing") ? 1 : 0) :
        Math.min(1, Math.max(0, span / length));
      if (to > 0) trace.bands.push({ from: 0, to, tone: value ?? "amber", thick: true });
      if (to < 1) trace.bands.push({ from: to, to: 1, tone: value ?? "muted" });
    } else {
      const drive = faults.some((f) => ["step_skip", "belt_slip", "infeasible_motion"].includes(f));
      const base = drive ? "purple" : move.cooling_warning ? "accent" : "muted";
      const span = move.underextrusion_length_mm;
      const offset = move.underextrusion_start_mm;
      if (span == null || offset == null) result.legacy = true;
      const from = Math.min(1, Math.max(0, (offset ?? 0) / length));
      const to = span == null ? (faults.includes("underextrusion") ? 1 : 0) :
        Math.min(1, from + Math.max(0, span / length));
      if (from > 0) trace.bands.push({ from: 0, to: from, tone: base });
      if (to > from) {
        trace.bands.push({ from, to, tone: "red" });
        peak = span ?? 0;
        fraction = from;
      }
      if (to < 1) trace.bands.push({ from: to, to: 1, tone: base });
    }
    if (peak > (result.peak?.value ?? 0)) result.peak = { move, fraction, value: peak };
    result.traces.push(trace);
  }
  return result;
}

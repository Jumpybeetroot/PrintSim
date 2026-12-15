import { useEffect, useMemo, useRef, useState } from "react";
import type {
  PrinterSpecData, PrintPreviewMode, SimulationInputs, SimulationResponse, VirtualPrintReport,
} from "../types";
import { isAbortLikeError } from "./localJobProgress";

export const stressFields = [
  ["accel_mm_s2", "Acceleration", "mm/s²", 1_000_000],
  ["speed_mm_s", "Print speed", "mm/s", 5_000],
  ["flow_mm3_s", "Flow", "mm³/s", 1_000],
] as const;

export type StressDraft = Record<typeof stressFields[number][0], string>;
type Source = { spec: PrinterSpecData; inputs: SimulationInputs };

export const MIN_STRESS_TARGET = 0.01;

export function validTarget(value: string, max: number) {
  return Number(value) >= MIN_STRESS_TARGET && Number(value) <= max;
}

export function previewRequest({ spec, inputs }: Source, mode: PrintPreviewMode, draft?: StressDraft) {
  const request = {
    spec, mode, filament_id: inputs.filamentId,
    gcode_text: inputs.gcodeText.trim() ? inputs.gcodeText : null,
    toolhead_rel_pos: inputs.toolheadRelPos, position_ref: "nozzle", panel_mesh_n: inputs.panelMeshN,
  };
  if (mode !== "stress") return request;
  if (!draft || !stressFields.every(([key, , , max]) => validTarget(draft[key], max))) {
    return null;
  }
  return {
    ...request, accel_mm_s2: Number(draft.accel_mm_s2),
    speed_mm_s: Number(draft.speed_mm_s), flow_mm3_s: Number(draft.flow_mm3_s),
  };
}

type Request = NonNullable<ReturnType<typeof previewRequest>>;

// Old pre-baked simulations may omit the envelope. Ask the engine for a fresh
// preview in that case. A known stall, on the other hand, has no recommendation.
export function recommendedPreviewAccel(sim?: SimulationResponse | null): number | undefined {
  const limits = sim?.motion_limits;
  if (!limits) return undefined;
  const value = limits.achievable_max_accel_mm_s2;
  return !limits.is_stalled && Number.isFinite(value) && value > 0 ? value : 0;
}

export function matchesPreview(
  report: VirtualPrintReport | undefined, request: Request, recommendedAccel?: number,
): report is VirtualPrintReport {
  const limits = report?.limits;
  return !!report && limits?.mode === request.mode &&
    limits.source === (request.gcode_text ? "gcode" : "benchmark") &&
    (request.mode !== "configured" || limits.accel_mm_s2 === request.spec.kinematics.max_accel_mm_s2) &&
    (request.mode !== "recommended" || recommendedAccel === undefined || limits.accel_mm_s2 === recommendedAccel) &&
    (!("accel_mm_s2" in request) || (request.accel_mm_s2 === limits.accel_mm_s2 &&
      request.speed_mm_s === limits.speed_mm_s && request.flow_mm3_s === limits.flow_mm3_s)) &&
    [limits.accel_mm_s2, limits.speed_mm_s, limits.peak_accel_mm_s2,
      report.layer_count, report.peak_print_speed_mm_s, report.peak_volumetric_flow_mm3_s].every(Number.isFinite) &&
    (request.mode === "configured" ? limits.flow_mm3_s === null : Number.isFinite(limits.flow_mm3_s)) &&
    Array.isArray(report.segments);
}

export async function fetchPrintPreview(
  request: Request, signal: AbortSignal, recommendedAccel?: number,
): Promise<VirtualPrintReport> {
  const response = await fetch("/api/print/preview", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request), signal,
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : data?.detail?.[0]?.msg;
    throw new Error(detail || `Print preview failed (HTTP ${response.status}).`);
  }
  if (!matchesPreview(data?.virtual_print, request, recommendedAccel)) {
    const actual = data?.virtual_print?.limits;
    if (request.mode === "recommended" && recommendedAccel && actual?.mode === request.mode &&
      Number.isFinite(actual.accel_mm_s2) && actual.accel_mm_s2 !== recommendedAccel) {
      throw new Error(
        `The preview used ${actual.accel_mm_s2.toLocaleString("en-US")} mm/s². ` +
        `This build recommends ${recommendedAccel.toLocaleString("en-US")} mm/s². ` +
        "Check that Studio and the simulation engine are up to date, then retry.",
      );
    }
    throw new Error("Unexpected print preview. Check the engine version and run again.");
  }
  return data.virtual_print;
}

interface Selection {
  source: Source;
  mode: PrintPreviewMode;
  draft?: StressDraft;
}
interface Result {
  request: Request;
  report?: VirtualPrintReport;
  error?: string;
  cancelled?: boolean;
}
interface ModeReports {
  source: Source;
  configured?: VirtualPrintReport;
  recommended?: VirtualPrintReport;
}

/** Preview data stays out of the solved simulation, history and comparison metrics. */
export function usePrintPreview(sim: SimulationResponse | null, inputs: SimulationInputs, disabled: string | null) {
  const recommendedAccel = recommendedPreviewAccel(sim);
  const source = useMemo<Source | null>(() => sim && !disabled ? { spec: sim.spec, inputs } : null,
    [sim?.spec, sim?.virtual_print, recommendedAccel, inputs, disabled]);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [reports, setReports] = useState<ModeReports | null>(null);
  const active = selection?.source === source ? selection : null;
  const mode = active?.mode ?? "configured";
  const request = useMemo(() => source && previewRequest(source, mode, active?.draft), [source, mode, active]);
  // The dashboard cube can be capped at the configured acceleration even though
  // its mode is also "recommended". Short moves can peak below either cap.
  const previous = mode !== "stress" && reports?.source === source ? reports[mode] : undefined;
  const reuseDashboard = mode === "configured" || (mode === "recommended" && !!recommendedAccel);
  const cached = previous ?? (request && reuseDashboard && matchesPreview(sim?.virtual_print, request, recommendedAccel)
    ? sim.virtual_print : null);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => {
    if (!source || !request || cached) {
      if (!source) setReports(null);
      setResult(null);
      return;
    }
    const job = new AbortController();
    controller.current = job;
    fetchPrintPreview(request, job.signal, recommendedAccel).then(report => {
      if (job.signal.aborted) return;
      if (request.mode === "stress") {
        setResult({ request, report });
      } else {
        // Keep both sides of a comparison while this exact solve and job are open.
        setReports(last => ({ ...(last?.source === source ? last : {}), source, [request.mode]: report }));
      }
    }).catch(err => {
      if (!job.signal.aborted) setResult(isAbortLikeError(err) ? { request, cancelled: true } : {
        request, error: err instanceof Error ? err.message : "Print preview failed.",
      });
    });
    return () => {
      job.abort();
      if (controller.current === job) controller.current = null;
    };
  }, [source, request, cached, recommendedAccel]);

  // Invalidate the map before effects run when source, settings or mode change.
  const current = result?.request === request ? result : null;
  const report = cached ?? current?.report ?? null;
  const run = (next: PrintPreviewMode, draft?: StressDraft) => {
    if (source) setSelection({ source, mode: next, draft });
  };
  function cancel() {
    controller.current?.abort();
    if (request) setResult({ request, cancelled: true });
  }
  return {
    source, report, mode, draft: active?.draft, run, cancel, disabled,
    busy: !!request && !cached && !current, error: current?.error, cancelled: current?.cancelled,
  };
}

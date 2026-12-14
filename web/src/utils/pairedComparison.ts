import { useEffect, useMemo, useRef, useState } from "react";
import type {
  MeasurementRecommendation,
  NextMeasurementReport,
  PairedAbUncertaintyReport,
  PrinterSpecData,
  SimulationInputs,
} from "../types";
import type { WizardGoal } from "./guidedDiagnostics";
import { isAbortLikeError } from "./localJobProgress";

// The paired solver's lower X/Y frequency and combined deflection can differ
// from the nominal drawer's limiting-axis frequency and inertial-only flex.
export const PAIRED_METRICS = {
  accel: { id: "achievable_max_accel_mm_s2", label: "Achievable acceleration" },
  quality: { id: "min_axis_hz", label: "Lower X/Y resonance" },
  stiffness: { id: "combined_max_deflection_um", label: "Maximum combined deflection" },
  flow: null,
  budget: null,
} as const;

export function pairedRequest(
  baseline: PrinterSpecData,
  current: PrinterSpecData,
  inputs: SimulationInputs,
  goal: WizardGoal,
) {
  const metric = PAIRED_METRICS[goal];
  if (!metric) return null;
  return {
    baseline_spec: baseline,
    candidate_spec: current,
    primary_metric: metric.id,
    filament_id: inputs.filamentId,
    toolhead_rel_pos: inputs.toolheadRelPos,
    position_ref: "nozzle",
    panel_mesh_n: inputs.panelMeshN,
    include_model_discrepancy: true,
  };
}

type Request = NonNullable<ReturnType<typeof pairedRequest>>;

async function post(path: string, body: Request, signal: AbortSignal) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(typeof data?.detail === "string"
      ? data.detail : `Calculation failed (HTTP ${response.status}).`);
  }
  if (data?.primary_metric !== body.primary_metric) {
    throw new Error("The engine returned a different metric. Check the engine version and retry.");
  }
  return data;
}

export async function checkUncertainty(body: Request, signal: AbortSignal) {
  const report: PairedAbUncertaintyReport = await post("/api/compare-ab", body, signal);
  const primary = report.metrics?.[body.primary_metric];
  if (!primary || ![primary.lower, primary.median, primary.upper, primary.prob_candidate_beats_baseline]
    .every(Number.isFinite) || !["supported_gain", "supported_regression", "indistinguishable"].includes(report.verdict)) {
    throw new Error("The engine returned an incomplete comparison.");
  }
  return report;
}

export async function nextMeasurement(body: Request, signal: AbortSignal) {
  const report: NextMeasurementReport = await post("/api/next-measurement", body, signal);
  if (!Array.isArray(report.recommendations)) {
    throw new Error("The engine returned an incomplete measurement ranking.");
  }
  // The engine ranks by expected decision gain per effort. Do not promote an
  // inapplicable or zero-information test just because it's first in the list.
  return report.recommendations.find((r) => r.applicable && !r.already_measured &&
    (r.decision_flip_probability > 0 || r.variance_share_pct > 0)) ?? null;
}

interface Study {
  request: Request;
  busy?: "uncertainty" | "measurement";
  report?: PairedAbUncertaintyReport;
  measurement?: MeasurementRecommendation | null;
  error?: string;
}

export function usePairedComparison(
  baseline: PrinterSpecData | null,
  current: PrinterSpecData | null,
  inputs: SimulationInputs | undefined,
  goal: WizardGoal,
) {
  const request = useMemo(() => baseline && current && inputs
    ? pairedRequest(baseline, current, inputs, goal) : null, [baseline, current, inputs, goal]);
  const controller = useRef<AbortController | null>(null);
  const [study, setStudy] = useState<Study | null>(null);
  // Drop stale results during render, even before the old effect cleans up.
  const active = study?.request === request ? study : null;
  useEffect(() => () => {
    controller.current?.abort();
    controller.current = null;
  }, [request]);

  async function run() {
    if (!request || controller.current) return;
    const job = new AbortController();
    controller.current = job;
    const report = active?.report;
    setStudy({ request, report, busy: report ? "measurement" : "uncertainty" });
    try {
      const result = report
        ? { request, report, measurement: await nextMeasurement(request, job.signal) }
        : { request, report: await checkUncertainty(request, job.signal) };
      if (!job.signal.aborted) setStudy(result);
    } catch (error) {
      if (!job.signal.aborted) {
        setStudy({ request, report, error: isAbortLikeError(error) ? undefined :
          error instanceof Error ? error.message : "Calculation failed." });
      }
    } finally {
      if (controller.current === job) controller.current = null;
    }
  }
  function cancel() {
    controller.current?.abort();
    controller.current = null;
    if (request) setStudy({ request, report: active?.report });
  }
  return { ...active, canRun: Boolean(request), run, cancel };
}

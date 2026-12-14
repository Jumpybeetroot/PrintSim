import { useEffect, useMemo, useRef, useState } from "react";
import type { PairedAbMetricUncertainty, PrinterSpecData, SimulationInputs } from "../types";
import { isAbortLikeError } from "./localJobProgress";
import { PAIRED_METRICS } from "./pairedComparison";

export const OPTIMIZE_UPGRADES = "/api/upgrades/optimize";
export const UPGRADE_GOALS = {
  [PAIRED_METRICS.accel.id]: { label: "Raise acceleration", unit: "mm/s²" },
  [PAIRED_METRICS.quality.id]: { label: "Raise lower X/Y resonance", unit: "Hz" },
  [PAIRED_METRICS.stiffness.id]: { label: "Reduce combined deflection", unit: "µm" },
};
export type UpgradeGoal = keyof typeof UPGRADE_GOALS;

export interface UpgradeResults {
  primary_metric: UpgradeGoal;
  budget_usd: number;
  baseline: number;
  screened: number;
  packages: string[];
  exclusions: Record<string, number>;
  feasible: number;
  quick: boolean;
  nominal_gains: number;
  samples: number;
  keep_current: boolean;
  shortlisted: {
    changes: string[];
    spend_usd: number;
    purchases: {
      sku: string; name: string; specification: string; quantity: number;
      unit: string; price_basis: string; cost_usd: number;
    }[];
    spec: PrinterSpecData;
    metric: PairedAbMetricUncertainty;
    conservative_gain: number;
    supported: boolean;
  }[];
}

export function upgradeRequest(
  spec: PrinterSpecData, inputs: SimulationInputs, budget: string, goal: UpgradeGoal, quick = false,
) {
  if (!/^\d+(\.\d{0,2})?$/.test(budget) || !Number.isSafeInteger(Math.round(Number(budget) * 100))) return null;
  return {
    spec, budget_usd: Number(budget), primary_metric: goal, quick,
    filament_id: inputs.filamentId, toolhead_rel_pos: inputs.toolheadRelPos,
    position_ref: "nozzle", panel_mesh_n: inputs.panelMeshN,
  };
}

type Request = NonNullable<ReturnType<typeof upgradeRequest>>;

export async function rankUpgrades(request: Request, signal: AbortSignal): Promise<UpgradeResults> {
  const response = await fetch(OPTIMIZE_UPGRADES, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request), signal,
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : data?.detail?.[0]?.msg;
    throw new Error(detail || `Upgrade search failed (HTTP ${response.status}).`);
  }
  const results: UpgradeResults = data;
  if (results?.primary_metric !== request.primary_metric || results.budget_usd !== request.budget_usd ||
      results.quick !== request.quick || !Number.isFinite(results.baseline) || !Array.isArray(results.shortlisted) ||
      results.shortlisted.length !== (request.quick ? Math.min(2, results.feasible) : results.feasible) ||
      results.shortlisted.some(row => !row.spec || !row.purchases?.length || !(row.spend_usd > 0) ||
        row.spend_usd > request.budget_usd || ![row.metric?.lower, row.metric?.upper, row.metric?.candidate_nominal,
          row.conservative_gain].every(Number.isFinite) ||
        (row.supported && (row.metric.verdict !== "supported_gain" || row.conservative_gain <= 0)))) {
    throw new Error("The engine returned an incomplete or inconsistent upgrade ranking.");
  }
  return results;
}

interface Search {
  request: Request;
  busy?: boolean;
  results?: UpgradeResults;
  error?: string;
}

export function useUpgradeOptimizer(spec: PrinterSpecData, inputs: SimulationInputs, enabled: boolean) {
  const [budget, setBudget] = useState("200");
  const [goal, setGoal] = useState<UpgradeGoal>(PAIRED_METRICS.accel.id);
  const [quick, setQuick] = useState(false);
  const [search, setSearch] = useState<Search | null>(null);
  const controller = useRef<AbortController | null>(null);
  const request = useMemo(() => enabled ? upgradeRequest(spec, inputs, budget, goal, quick) : null,
    [spec, inputs, enabled, budget, goal, quick]);
  useEffect(() => () => {
    controller.current?.abort();
    controller.current = null;
  }, [request]);

  async function run() {
    if (!request || controller.current) return;
    const job = new AbortController();
    controller.current = job;
    setSearch({ request, busy: true });
    try {
      const results = await rankUpgrades(request, job.signal);
      if (!job.signal.aborted) setSearch({ request, results });
    } catch (err) {
      if (!job.signal.aborted) setSearch({ request, error: isAbortLikeError(err) ? undefined :
        err instanceof Error ? err.message : "Upgrade search failed." });
    } finally {
      if (controller.current === job) controller.current = null;
    }
  }

  function cancel() {
    controller.current?.abort();
    controller.current = null;
    setSearch(null);
  }

  // Invalidate the apply action during render, before aborting the previous job.
  const active = search?.request === request ? search : null;
  return { ...active, valid: !!request, budget, setBudget, goal, setGoal, quick, setQuick, run, cancel };
}

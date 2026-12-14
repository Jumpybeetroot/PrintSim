import {
  BomBreakEvenQuote,
  PairedAbMetricUncertainty,
  PairedAbUncertaintyReport,
  PairedAbVerdict,
  PrinterBOMResponse,
  SimulationResponse,
} from "../types";
import { buildCostUsd } from "./simMetrics";

export interface BreakEvenBomDisplay {
  side: "current" | "baseline" | "both";
  knownSubtotalUsd: number | null;
  comparatorTotalUsd: number | null;
  breakevenUnpricedBudgetUsd: number | null;
  breakevenUnitCostUsd: number | null;
  unpricedUnit: string | null;
  unpricedItems: string[];
  statusTone: "info" | "warn" | "bad";
  headline: string;
  detail: string;
}

export interface AbUncertaintyBadge {
  verdict: PairedAbVerdict;
  label: string;
  tone: "ok" | "warn" | "bad";
  nominalText: string | null;
  conditions: string;
  intervalText: string | null;
  winProbText: string | null;
  sampleCount: number | null;
  reason: string;
  caveat: string;
}

function fmtUsdExact(value: number): string {
  return `$${value.toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function extractUnpricedInfo(
  sim: SimulationResponse | null,
  bom: PrinterBOMResponse | null
): {
  totalCostUsd: number | null;
  knownSubtotalUsd: number | null;
  unpricedItems: string[];
  explicitBreakEvenUsd: number | null;
  explicitQuote: BomBreakEvenQuote | null;
} {
  const totalCostUsd = buildCostUsd(sim, bom);
  const unpricedItems =
    bom?.unpriced_items && bom.unpriced_items.length > 0
      ? bom.unpriced_items
      : sim?.bom_unpriced_items && sim.bom_unpriced_items.length > 0
        ? sim.bom_unpriced_items
        : [];
  const knownSubtotalUsd =
    typeof bom?.known_subtotal_usd === "number" && Number.isFinite(bom.known_subtotal_usd)
      ? bom.known_subtotal_usd
      : typeof sim?.bom_known_subtotal_usd === "number" && Number.isFinite(sim.bom_known_subtotal_usd)
        ? sim.bom_known_subtotal_usd
        : null;
  const explicitQuote = bom?.breakeven_quote ?? null;
  const rawExplicit =
    explicitQuote?.breakeven_unpriced_budget_usd ??
    bom?.breakeven_unpriced_budget_usd ??
    sim?.breakeven_unpriced_budget_usd ??
    null;
  const explicitBreakEvenUsd =
    typeof rawExplicit === "number" && Number.isFinite(rawExplicit) ? rawExplicit : null;
  return {
    totalCostUsd,
    knownSubtotalUsd,
    unpricedItems,
    explicitBreakEvenUsd,
    explicitQuote,
  };
}

/**
 * Resolves a break-even BOM quote summary whenever either build in a comparison
 * contains unpriced hardware items (or carries an explicit `breakeven_unpriced_budget_usd`).
 */
export function resolveBreakEvenBomQuote(
  baselineBom: PrinterBOMResponse | null,
  currentBom: PrinterBOMResponse | null,
  baselineSim: SimulationResponse | null,
  currentSim: SimulationResponse | null,
  breakevenQuoteOverride?: BomBreakEvenQuote | null
): BreakEvenBomDisplay | null {
  const base = extractUnpricedInfo(baselineSim, baselineBom);
  const cur = extractUnpricedInfo(currentSim, currentBom);

  const curIncomplete =
    cur.totalCostUsd === null &&
    (cur.unpricedItems.length > 0 || cur.explicitBreakEvenUsd !== null || Boolean(breakevenQuoteOverride));
  const baseIncomplete =
    base.totalCostUsd === null &&
    (base.unpricedItems.length > 0 || base.explicitBreakEvenUsd !== null);

  if (!curIncomplete && !baseIncomplete && !breakevenQuoteOverride) {
    return null;
  }

  // Prefer explicit override or current-build quote when current has unpriced items
  if (breakevenQuoteOverride || (curIncomplete && !baseIncomplete)) {
    const q = breakevenQuoteOverride ?? cur.explicitQuote;
    const items = q?.unpriced_items?.length ? q.unpriced_items : cur.unpricedItems;
    const knownSub = q?.known_subtotal_usd ?? cur.knownSubtotalUsd;
    const targetUsd = q?.target_total_cost_usd ?? base.totalCostUsd;
    const rawHeadroom =
      q?.raw_headroom_usd != null
        ? q.raw_headroom_usd
        : targetUsd !== null && knownSub !== null
          ? Number((targetUsd - knownSub).toFixed(2))
          : null;
    const beBudget =
      q?.breakeven_unpriced_budget_usd !== undefined
        ? q.breakeven_unpriced_budget_usd
        : cur.explicitBreakEvenUsd !== null
          ? cur.explicitBreakEvenUsd
          : rawHeadroom !== null && rawHeadroom >= 0
            ? rawHeadroom
            : null;
    const unitCost =
      typeof q?.breakeven_unit_cost_usd === "number" && Number.isFinite(q.breakeven_unit_cost_usd)
        ? q.breakeven_unit_cost_usd
        : null;
    const unit = q?.unpriced_unit ?? null;

    if (rawHeadroom !== null && rawHeadroom < 0 && beBudget === null) {
      const overBy = Math.abs(rawHeadroom);
      return {
        side: "current",
        knownSubtotalUsd: knownSub,
        comparatorTotalUsd: targetUsd,
        breakevenUnpricedBudgetUsd: null,
        breakevenUnitCostUsd: null,
        unpricedUnit: unit,
        unpricedItems: items,
        statusTone: "bad",
        headline: `Known subtotal already exceeds baseline by ${fmtUsdExact(overBy)}`,
        detail:
          q?.reason ||
          `Current known subtotal (${knownSub !== null ? fmtUsdExact(knownSub) : "Unknown"}) already exceeds the priced baseline (${targetUsd !== null ? fmtUsdExact(targetUsd) : "Unknown"}) before pricing ${items.length || "missing"} unpriced item${items.length === 1 ? "" : "s"}.`,
      };
    }

    if (beBudget !== null) {
      const unitSuffix =
        unitCost !== null && unit ? ` (${fmtUsdExact(unitCost)}/${unit})` : "";
      return {
        side: "current",
        knownSubtotalUsd: knownSub,
        comparatorTotalUsd: targetUsd,
        breakevenUnpricedBudgetUsd: beBudget,
        breakevenUnitCostUsd: unitCost,
        unpricedUnit: unit,
        unpricedItems: items,
        statusTone: "info",
        headline: `Break-even unpriced quote ≤ ${fmtUsdExact(beBudget)}${unitSuffix}`,
        detail:
          q?.reason ||
          `Current known subtotal is ${knownSub !== null ? fmtUsdExact(knownSub) : "Unknown"}${targetUsd !== null ? ` vs baseline ${fmtUsdExact(targetUsd)}` : ""}. Unpriced hardware must stay at or below ${fmtUsdExact(beBudget)} installed to match cost.`,
      };
    }

    return {
      side: "current",
      knownSubtotalUsd: knownSub,
      comparatorTotalUsd: targetUsd,
      breakevenUnpricedBudgetUsd: null,
      breakevenUnitCostUsd: null,
      unpricedUnit: unit,
      unpricedItems: items,
      statusTone: "warn",
      headline: `Current build has ${items.length} unpriced BOM item${items.length === 1 ? "" : "s"}`,
      detail: `Known subtotal is ${knownSub !== null ? fmtUsdExact(knownSub) : "Unknown"}. Cost delta is withheld until missing hardware is quoted.`,
    };
  }

  if (baseIncomplete && !curIncomplete) {
    const items = base.unpricedItems;
    const knownSub = base.knownSubtotalUsd;
    const targetUsd = cur.totalCostUsd;
    const rawHeadroom =
      targetUsd !== null && knownSub !== null ? Number((targetUsd - knownSub).toFixed(2)) : null;
    const beBudget =
      base.explicitBreakEvenUsd !== null
        ? base.explicitBreakEvenUsd
        : rawHeadroom !== null && rawHeadroom >= 0
          ? rawHeadroom
          : null;

    if (beBudget !== null) {
      return {
        side: "baseline",
        knownSubtotalUsd: knownSub,
        comparatorTotalUsd: targetUsd,
        breakevenUnpricedBudgetUsd: beBudget,
        breakevenUnitCostUsd: null,
        unpricedUnit: null,
        unpricedItems: items,
        statusTone: "info",
        headline: `Baseline break-even quote ≤ ${fmtUsdExact(beBudget)}`,
        detail: `Baseline known subtotal (${knownSub !== null ? fmtUsdExact(knownSub) : "Unknown"}) has ${fmtUsdExact(beBudget)} headroom before exceeding the current priced build (${targetUsd !== null ? fmtUsdExact(targetUsd) : "Unknown"}).`,
      };
    }

    return {
      side: "baseline",
      knownSubtotalUsd: knownSub,
      comparatorTotalUsd: targetUsd,
      breakevenUnpricedBudgetUsd: null,
      breakevenUnitCostUsd: null,
      unpricedUnit: null,
      unpricedItems: items,
      statusTone: "warn",
      headline: `Baseline has ${items.length} unpriced BOM item${items.length === 1 ? "" : "s"}`,
      detail: `Baseline known subtotal is ${knownSub !== null ? fmtUsdExact(knownSub) : "Unknown"}. Cost delta is withheld until missing hardware is quoted.`,
    };
  }

  // Both sides have unpriced items
  const allUnpriced = Array.from(new Set([...base.unpricedItems, ...cur.unpricedItems]));
  return {
    side: "both",
    knownSubtotalUsd: cur.knownSubtotalUsd,
    comparatorTotalUsd: base.knownSubtotalUsd,
    breakevenUnpricedBudgetUsd: null,
    breakevenUnitCostUsd: null,
    unpricedUnit: null,
    unpricedItems: allUnpriced,
    statusTone: "warn",
    headline: "Unpriced items in both builds",
    detail: `Cost delta and break-even budget cannot be resolved while both baseline (${base.knownSubtotalUsd !== null ? fmtUsdExact(base.knownSubtotalUsd) : "Unknown"}) and current (${cur.knownSubtotalUsd !== null ? fmtUsdExact(cur.knownSubtotalUsd) : "Unknown"}) have unpriced items.`,
  };
}

function formatUnitGlyph(unit: string | undefined): string {
  if (!unit) return "";
  if (unit === "mm/s^2") return "mm/s²";
  if (unit === "mm^3/s") return "mm³/s";
  if (unit === "um") return "µm";
  return unit;
}

function formatNumber(value: number, unit: string | undefined, signed = false): string {
  const sign = value > 0 && signed ? "+" : value < 0 ? "−" : "";
  const abs = Math.abs(value);
  const formatted = abs.toLocaleString(undefined, {
    maximumFractionDigits: unit === "mm/s^2" ? 0 : 2,
  });
  return `${sign}${formatted}`;
}

/**
 * Formats a paired A/B uncertainty payload (`ab_uncertainty`) into a badge and
 * concise 90% prediction interval summary for the Compare Drawer.
 */
export function formatAbUncertaintyVerdict(
  report: PairedAbUncertaintyReport | null | undefined
): AbUncertaintyBadge | null {
  if (!report) return null;

  const primary: PairedAbMetricUncertainty | undefined = report.metrics?.[report.primary_metric];
  if (!primary) return null;

  const verdict: PairedAbVerdict = report.verdict ?? primary?.verdict ?? "indistinguishable";
  const label =
    verdict === "supported_gain"
      ? "Supported Gain"
      : verdict === "supported_regression"
        ? "Supported Regression"
        : "Indistinguishable";
  const tone: "ok" | "warn" | "bad" =
    verdict === "supported_gain"
      ? "ok"
      : verdict === "supported_regression"
        ? "bad"
        : "warn";

  const { unit, baseline_nominal, candidate_nominal } = primary;
  const suffix = unit ? ` ${formatUnitGlyph(unit)}` : "";
  const signed = (value: number) => formatNumber(value, unit, true);
  const nominalText = baseline_nominal != null && candidate_nominal != null
    ? `Baseline ${formatNumber(baseline_nominal, unit)}${suffix} → current ${formatNumber(candidate_nominal, unit)}${suffix}`
    : null;
  const intervalText = `[${signed(primary.lower)}, ${signed(primary.upper)}]${suffix} (median ${signed(primary.median)}${suffix})`;
  const winProbText = typeof primary.prob_candidate_beats_baseline === "number"
    ? `P(current beats baseline) = ${Math.round(primary.prob_candidate_beats_baseline * 100)}%` : null;

  const sampleCount = typeof report.n === "number" && report.n > 0 ? report.n : null;
  const reason = verdict === "indistinguishable"
    ? "The estimated difference is too uncertain or too small to favor either build."
    : verdict === "supported_gain"
      ? "The full interval favors the current build."
      : "The full interval favors the baseline.";

  return {
    verdict,
    label,
    tone,
    nominalText,
    conditions: "Both builds use the current filament, nozzle position and mesh.",
    intervalText,
    winProbText,
    sampleCount,
    reason,
    caveat: "The 90% interval is a model estimate. Historical coverage varies by printer.",
  };
}

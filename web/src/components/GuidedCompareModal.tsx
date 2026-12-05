import React, { useEffect, useId, useMemo, useState } from "react";
import type {
  ApplyPrinterSpec,
  CatalogResponse,
  PrinterBOMResponse,
  PrinterSpecData,
  SimulationResponse,
} from "../types";
import {
  buildGuidedCompareOptions,
  type GuidedCompareCategoryMeta,
  type GuidedCompareOption,
} from "../utils/guidedComparisons";
import { WIZARD_GOAL_LABELS, type WizardGoal } from "../utils/guidedDiagnostics";
import {
  addedCostCents,
  formatAddedCost,
  guidedGoalDelta,
  guidedGoalGain,
  guidedGoalReading,
  secondaryUpgradeReadings,
  type FixPreviewResult,
  type FixPreviewRunner,
} from "../utils/fixPreview";
import {
  achievableAccelMmS2,
  buildCostUsd,
  formatUsd,
  inertialFlexUm,
  shaperResonanceHz,
} from "../utils/simMetrics";
import { diffPrinterSpecs } from "../utils/specDiff";
import { compareUpgradePrint, printUpgradePayoff, upgradePrintBuild } from "../utils/upgradePrint";
import { UpgradeDialog } from "./UpgradeDialog";
import { UpgradeComparison, type ComparisonBaseline } from "./UpgradeComparison";
import {
  UpgradePrintComparison,
  createUpgradePrintSession,
  startUpgradePrintSession,
} from "./UpgradePrintComparison";
import { useUpgradePrintSource } from "./UpgradePrintSource";

type RowStatus = "idle" | "queued" | "running" | "ready" | "failed";
type SortMode = "original" | "gain" | "cost";

interface SimRow {
  option: GuidedCompareOption;
  status: RowStatus;
  result?: FixPreviewResult;
}

export interface GuidedCompareModalProps {
  category: GuidedCompareCategoryMeta;
  spec: PrinterSpecData;
  sim: SimulationResponse;
  bom: PrinterBOMResponse | null;
  baseline: ComparisonBaseline | null;
  catalog: CatalogResponse | null;
  goal: WizardGoal;
  initialOpenPrint?: boolean;
  onPreviewSpec?: FixPreviewRunner;
  onApplySpec: ApplyPrinterSpec;
  onClose: () => void;
}

const METRIC_GOALS: WizardGoal[] = ["accel", "quality", "stiffness", "flow", "budget"];

function initRows(options: GuidedCompareOption[], autoRunAll: boolean): SimRow[] {
  const hasRecommended = options.some((o) => o.recommended);
  return options.map((option, idx) => ({
    option,
    status: autoRunAll || (hasRecommended ? option.recommended : idx < 6) ? "queued" : "idle",
  }));
}

export const GuidedCompareModal: React.FC<GuidedCompareModalProps> = ({
  category,
  spec,
  sim,
  bom,
  baseline,
  catalog,
  goal,
  initialOpenPrint = false,
  onPreviewSpec,
  onApplySpec,
  onClose,
}) => {
  const sortSelectId = useId();
  const filterInputId = useId();
  const metricGroupId = useId();

  const options = useMemo(
    () => buildGuidedCompareOptions(category.id, spec, catalog),
    [category.id, spec, catalog]
  );

  const [metricGoal, setMetricGoal] = useState<WizardGoal>(category.defaultGoal || goal);
  const [sort, setSort] = useState<SortMode>("original");
  const [improvementsOnly, setImprovementsOnly] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [expandedDiffId, setExpandedDiffId] = useState<string | null>(null);
  const [showSideBySide, setShowSideBySide] = useState(false);
  const [rows, setRows] = useState<SimRow[]>(() =>
    initRows(options, options.length <= 7)
  );

  const { source, studioSource } = useUpgradePrintSource();
  const [printSession] = useState(() => {
    const session = createUpgradePrintSession();
    if (initialOpenPrint) {
      const targetSource = source.kind === "file" && source.file ? source : studioSource ?? { kind: "benchmark" as const };
      startUpgradePrintSession(session, targetSource);
    }
    return session;
  });

  // Reset rows cleanly if category or source spec changes while open
  useEffect(() => {
    setRows(initRows(options, options.length <= 7));
    setSelectedIds([]);
    setShowSideBySide(false);
    setExpandedDiffId(null);
  }, [options]);

  // Sequential single-at-a-time preview runner (abort-safe)
  const activeJob = useMemo(
    () => rows.find((r) => r.status === "running") ?? rows.find((r) => r.status === "queued") ?? null,
    [rows]
  );
  const activeJobId = activeJob?.option.id ?? null;
  const activeJobCandidate = activeJob?.option.candidate ?? null;

  useEffect(() => {
    if (!onPreviewSpec || !activeJobId || !activeJobCandidate) return;
    const controller = new AbortController();
    const setRowState = (status: RowStatus, result?: FixPreviewResult) => {
      if (controller.signal.aborted) return;
      setRows((prev) =>
        prev.map((row) =>
          row.option.id === activeJobId && row.option.candidate === activeJobCandidate
            ? { ...row, status, result }
            : row
        )
      );
    };
    setRowState("running");
    void onPreviewSpec(activeJobCandidate, controller.signal, "hardware").then(
      (result) => (result ? setRowState("ready", result) : setRowState("failed")),
      () => setRowState("failed")
    );
    return () => controller.abort();
  }, [activeJobId, activeJobCandidate, onPreviewSpec]);

  const current: FixPreviewResult = useMemo(() => ({ sim, bom }), [sim, bom]);
  const currentCost = buildCostUsd(sim, bom);
  const currentMetric = guidedGoalReading(sim, bom, metricGoal);

  const idleCount = rows.filter((r) => r.status === "idle").length;
  const readyCount = rows.filter((r) => r.status === "ready").length;
  const pendingCount = rows.filter((r) => r.status === "queued" || r.status === "running").length;
  const failedCount = rows.filter((r) => r.status === "failed").length;

  const visibleRows = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const filtered = rows.filter((row) => {
      if (q) {
        const hay = `${row.option.label} ${row.option.note}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      if (improvementsOnly) {
        if (row.status !== "ready" || !row.result) return false;
        const gain = guidedGoalGain(current, row.result, metricGoal);
        if (gain == null || gain <= 0) return false;
      }
      return true;
    });

    if (sort === "original") return filtered;
    const ranked = filtered.map((row, idx) => {
      const result = row.status === "ready" ? row.result : undefined;
      let rank = Infinity;
      if (result) {
        if (sort === "gain") {
          const g = guidedGoalGain(current, result, metricGoal);
          rank = g != null ? -g : Infinity;
        } else if (sort === "cost") {
          const c = addedCostCents(currentCost, buildCostUsd(result.sim, result.bom));
          rank = c != null ? c : Infinity;
        }
      }
      return { row, rank, idx };
    });
    ranked.sort((a, b) => (a.rank === b.rank ? a.idx - b.idx : a.rank - b.rank));
    return ranked.map((entry) => entry.row);
  }, [rows, searchQuery, improvementsOnly, sort, current, metricGoal, currentCost]);

  // Print time builds for UpgradePrintComparison
  const currentPrintBuild = useMemo(
    () =>
      upgradePrintBuild(
        "current",
        category.isHotendList ? spec.toolhead.hotend.name : "Your current machine",
        current,
        currentCost
      ),
    [category.isHotendList, spec.toolhead.hotend.name, current, currentCost]
  );

  const printBuilds = useMemo(() => {
    const list = currentPrintBuild ? [currentPrintBuild] : [];
    for (const row of visibleRows) {
      if (row.status !== "ready" || !row.result) continue;
      const b = upgradePrintBuild(row.option.id, row.option.label, row.result, currentCost);
      if (currentPrintBuild && b) list.push(b);
    }
    return list;
  }, [currentPrintBuild, visibleRows, currentCost]);

  const queueSingle = (id: string) => {
    setRows((prev) =>
      prev.map((row) =>
        row.option.id === id && (row.status === "idle" || row.status === "failed")
          ? { ...row, status: "queued" }
          : row
      )
    );
  };

  const queueAllIdle = () => {
    setRows((prev) =>
      prev.map((row) => (row.status === "idle" ? { ...row, status: "queued" } : row))
    );
  };

  const applyRow = (row: SimRow) => {
    const run = printSession.run;
    const payoff =
      run && run.source === source && row.result
        ? printUpgradePayoff(
            run,
            source,
            upgradePrintBuild("current", "Your current machine", current, currentCost),
            upgradePrintBuild(row.option.id, row.option.label, row.result, currentCost)
          )
        : undefined;
    onApplySpec(row.option.candidate, row.option.changeLabel, payoff);
    onClose();
  };

  const validSelected = selectedIds.filter((id) =>
    rows.some((r) => r.option.id === id && r.status === "ready" && r.result)
  );
  const comparedRows = validSelected
    .map((id) => rows.find((r) => r.option.id === id) ?? null)
    .filter((r): r is SimRow => Boolean(r && r.result));

  const priceLabel = (result: FixPreviewResult) => {
    const label = formatAddedCost(currentCost, buildCostUsd(result.sim, result.bom));
    return label === "Unknown" ? "Price unknown" : label;
  };

  const canPickTwo = rows.length > 1;
  const colSpan = canPickTwo ? 5 : 4;

  return (
    <UpgradeDialog title={category.title} onClose={onClose}>
      {/* Current Machine Snapshot */}
      <div className="gw-options-summary">
        <div>
          <span>Your current machine · {category.currentSummary}</span>
          <strong>
            {currentMetric.label} · {currentMetric.text}
          </strong>
          <span className="gw-modal-current-stats">
            {Math.round(achievableAccelMmS2(sim)).toLocaleString()} mm/s² ·{" "}
            {shaperResonanceHz(sim).toFixed(1)} Hz · {inertialFlexUm(sim).toFixed(1)} µm flex ·{" "}
            {sim.thermal.max_volumetric_flow_mm3_s.toFixed(1)} mm³/s · {formatUsd(currentCost)}
          </span>
        </div>
        <span role="status">
          {readyCount} of {rows.length} simulated
          {pendingCount > 0 ? ` · ${pendingCount} running` : ""}
          {idleCount > 0 ? ` · ${idleCount} ready on demand` : ""}
        </span>
      </div>

      {/* Metric Goal Switcher */}
      <div className="gw-modal-metric-bar">
        <label id={metricGroupId} className="gw-modal-metric-label">
          Rank by
        </label>
        <div className="gw-modal-metric-pills" role="group" aria-labelledby={metricGroupId}>
          {METRIC_GOALS.map((g) => (
            <button
              key={g}
              type="button"
              className={`chip-btn${metricGoal === g ? " active" : ""}`}
              aria-pressed={metricGoal === g}
              onClick={() => setMetricGoal(g)}
            >
              {WIZARD_GOAL_LABELS[g]}
            </button>
          ))}
        </div>
      </div>

      {/* Optional Print-Time Comparison on any category */}
      <UpgradePrintComparison
        builds={printBuilds}
        comparePrint={compareUpgradePrint}
        session={printSession}
        hotends={Boolean(category.isHotendList)}
        pendingCount={pendingCount}
        unavailableCount={failedCount}
      />

      {/* Side-by-Side 2-Way Comparison Panel when user picks 2 options */}
      {showSideBySide && comparedRows.length === 2 && (
        <UpgradeComparison
          baseline={baseline}
          current={current}
          goal={metricGoal}
          failed={false}
          pinned={{
            label: comparedRows[0].option.label,
            result: comparedRows[0].result,
            onApply: () => applyRow(comparedRows[0]),
          }}
          selected={{
            label: comparedRows[1].option.label,
            result: comparedRows[1].result,
            onApply: () => applyRow(comparedRows[1]),
          }}
          onUnpin={() => {
            setShowSideBySide(false);
            setSelectedIds([]);
          }}
        />
      )}

      {/* Toolbar: Sort, Filter, Search, Simulate All, Compare 2 */}
      <div className="gw-options-controls">
        <label htmlFor={sortSelectId}>
          Sort by
          <select
            id={sortSelectId}
            value={sort}
            onChange={(e) => setSort(e.target.value as SortMode)}
          >
            <option value="original">Original order</option>
            <option value="gain">Highest performance gain</option>
            <option value="cost">Lowest added cost</option>
          </select>
        </label>

        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={improvementsOnly}
            onChange={(e) => setImprovementsOnly(e.target.checked)}
          />
          <span>Only improvements</span>
        </label>

        {rows.length > 6 && (
          <input
            id={filterInputId}
            type="search"
            className="gw-modal-search"
            aria-label={`Filter ${category.title}`}
            placeholder="Filter options…"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
        )}

        {idleCount > 0 && onPreviewSpec && (
          <button type="button" className="btn" onClick={queueAllIdle}>
            Simulate all (+{idleCount})
          </button>
        )}

        {canPickTwo && (
          <button
            type="button"
            className="btn gw-options-compare"
            disabled={validSelected.length !== 2}
            onClick={() => setShowSideBySide(true)}
          >
            Compare selected ({validSelected.length}/2)
          </button>
        )}
      </div>

      {/* Results Table */}
      <div className="gw-options-scroll">
        <table className="gw-options-table" aria-label={category.title}>
          <thead>
            <tr>
              {canPickTwo && (
                <th scope="col" className="gw-option-pick">
                  Pick
                </th>
              )}
              <th scope="col">Option</th>
              <th scope="col">Predicted {currentMetric.label.toLowerCase()}</th>
              <th scope="col">Added cost</th>
              <th scope="col">
                <span className="sr-only">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {visibleRows.length === 0 && (
              <tr>
                <td colSpan={colSpan} className="gw-option-state">
                  {pendingCount > 0
                    ? "Simulating options…"
                    : improvementsOnly
                      ? "No simulated improvements for this metric yet."
                      : "No matching options."}
                </td>
              </tr>
            )}
            {visibleRows.map((row) => {
              const result = row.status === "ready" ? row.result : undefined;
              const delta = result ? guidedGoalDelta(current, result, metricGoal) : null;
              const secondary = result
                ? secondaryUpgradeReadings(current, result, metricGoal).slice(0, 2)
                : [];
              const selected = validSelected.includes(row.option.id);
              const isExpanded = expandedDiffId === row.option.id;
              const changes = isExpanded
                ? diffPrinterSpecs(row.option.candidate, spec, catalog)
                : [];

              return (
                <React.Fragment key={row.option.id}>
                  <tr className={selected ? "gw-option-selected" : undefined}>
                    {canPickTwo && (
                      <td className="gw-option-pick">
                        {result && (
                          <label className="checkbox-row">
                            <input
                              type="checkbox"
                              aria-label={`Select ${row.option.label} for side-by-side comparison`}
                              checked={selected}
                              disabled={!selected && validSelected.length >= 2}
                              onChange={() =>
                                setSelectedIds((prev) =>
                                  selected
                                    ? prev.filter((id) => id !== row.option.id)
                                    : [...prev, row.option.id].slice(0, 2)
                                )
                              }
                            />
                          </label>
                        )}
                      </td>
                    )}
                    <th scope="row">
                      <strong>{row.option.label}</strong>
                      {row.option.note && (
                        <span className="gw-option-note">{row.option.note}</span>
                      )}
                    </th>
                    {result && delta ? (
                      <>
                        <td>
                          <strong>
                            {guidedGoalReading(result.sim, result.bom, metricGoal).text}
                          </strong>
                          <span className={`gw-option-change ${delta.tone}`}>
                            <span className="sr-only">Change from current build </span>
                            {delta.text}
                          </span>
                          {secondary.length > 0 && (
                            <span className="gw-modal-secondary">
                              {secondary.map((s) => `${s.label}: ${s.after}`).join(" · ")}
                            </span>
                          )}
                        </td>
                        <td>{priceLabel(result)}</td>
                      </>
                    ) : (
                      <td colSpan={2} className="gw-option-state">
                        {row.status === "idle"
                          ? "Not simulated yet"
                          : row.status === "queued"
                            ? "Queued"
                            : row.status === "running"
                              ? "Simulating…"
                              : "Simulation unavailable"}
                      </td>
                    )}
                    <td className="gw-option-action">
                      {row.status === "idle" && onPreviewSpec && (
                        <button
                          type="button"
                          className="btn"
                          aria-label={`Simulate ${row.option.label}`}
                          onClick={() => queueSingle(row.option.id)}
                        >
                          Simulate
                        </button>
                      )}
                      {row.status === "failed" && onPreviewSpec && (
                        <button
                          type="button"
                          className="btn"
                          aria-label={`Retry ${row.option.label}`}
                          onClick={() => queueSingle(row.option.id)}
                        >
                          Retry
                        </button>
                      )}
                      {result && (
                        <div className="gw-modal-row-btns">
                          <button
                            type="button"
                            className="btn primary"
                            aria-label={`Apply ${row.option.label}`}
                            onClick={() => applyRow(row)}
                          >
                            Apply
                          </button>
                          <button
                            type="button"
                            className="chip-btn"
                            aria-expanded={isExpanded}
                            aria-label={`Inspect changes for ${row.option.label}`}
                            onClick={() =>
                              setExpandedDiffId((prev) =>
                                prev === row.option.id ? null : row.option.id
                              )
                            }
                          >
                            {isExpanded ? "Hide" : "Details"}
                          </button>
                        </div>
                      )}
                    </td>
                  </tr>
                  {isExpanded && result && (
                    <tr className="gw-modal-diff-row">
                      <td colSpan={colSpan}>
                        <div className="gw-modal-diff">
                          <div className="gw-modal-diff-head">
                            <span>Settings changed ({changes.length})</span>
                            <span>
                              Accel {Math.round(achievableAccelMmS2(result.sim)).toLocaleString()}{" "}
                              mm/s² · Resonance {shaperResonanceHz(result.sim).toFixed(1)} Hz ·
                              Flex {inertialFlexUm(result.sim).toFixed(1)} µm · Flow{" "}
                              {result.sim.thermal.max_volumetric_flow_mm3_s.toFixed(1)} mm³/s
                            </span>
                          </div>
                          {changes.length > 0 && (
                            <dl className="gw-upgrade-changes">
                              {changes.map((c) => (
                                <div key={c.path}>
                                  <dt>{c.label}</dt>
                                  <dd>
                                    {c.fromText} → {c.toText}
                                  </dd>
                                </div>
                              ))}
                            </dl>
                          )}
                        </div>
                      </td>
                    </tr>
                  )}
                </React.Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
    </UpgradeDialog>
  );
};

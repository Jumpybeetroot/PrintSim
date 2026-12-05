import React, { useEffect, useId, useRef, useState } from "react";
import { UpgradeDialog } from "./UpgradeDialog";
import { UpgradePrintComparison, type UpgradePrintSession } from "./UpgradePrintComparison";
import { compareUpgradePrint, upgradePrintBuild } from "../utils/upgradePrint";
import { addedCostCents, formatAddedCost, guidedGoalDelta, guidedGoalGain, guidedGoalReading, type FixPreviewResult } from "../utils/fixPreview";
import type { WizardGoal } from "../utils/guidedDiagnostics";
import { buildCostUsd, formatUsd } from "../utils/simMetrics";
import { budgetLimitCents, createUpgradeTargets, performanceTarget, targetMargin, type UpgradeTargetInputs } from "../utils/upgradeTargets";

export type UpgradeOptionRow = {
  id: string;
  label: string;
  note: string;
  status: "queued" | "running" | "ready" | "failed";
  result?: FixPreviewResult;
};

type OptionSort = "original" | "gain" | "cost";

export interface UpgradeListView {
  sort: OptionSort;
  improvementsOnly: boolean;
  comparedIds: string[];
  scrollTop: number;
  focusId: string | null;
  printReviewIds?: string[];
}

export function createUpgradeListView(): UpgradeListView {
  return { sort: "original", improvementsOnly: false, comparedIds: [], scrollTop: 0, focusId: null };
}

export function visibleUpgradeOptions(
  rows: UpgradeOptionRow[], current: FixPreviewResult, goal: WizardGoal, sort: OptionSort, improvementsOnly: boolean,
  maxAddedCostCents: number | null = null,
) {
  if (sort === "original" && !improvementsOnly && maxAddedCostCents === null) return rows;
  const currentCost = buildCostUsd(current.sim, current.bom);
  const ranked = rows.flatMap((row) => {
    const result = row.status === "ready" ? row.result : undefined;
    const gain = result ? guidedGoalGain(current, result, goal) : null;
    if (improvementsOnly && (gain === null || gain <= 0)) return [];
    const cost = result ? addedCostCents(currentCost, buildCostUsd(result.sim, result.bom)) : null;
    if (maxAddedCostCents !== null && cost !== null && cost > maxAddedCostCents) return [];
    const rank = sort === "gain" && gain !== null ? -gain : sort === "cost" ? cost : null;
    return [{ row, rank: rank ?? Infinity }];
  });
  if (sort !== "original") ranked.sort((a, b) => a.rank === b.rank ? 0 : a.rank - b.rank);
  return ranked.map(({ row }) => row);
}

interface UpgradeOptionsDialogProps {
  title: string;
  hotends: boolean;
  current: FixPreviewResult;
  metricGoal: WizardGoal;
  rows: UpgradeOptionRow[];
  view: UpgradeListView;
  printSession?: UpgradePrintSession;
  targets?: UpgradeTargetInputs;
  onTargetsChange?: (inputs: UpgradeTargetInputs) => void;
  onViewChange: (view: UpgradeListView) => void;
  onCompare: (firstId: string, secondId: string) => void;
  onClose: () => void;
  onChoose: (id: string) => void;
  onSkip: (id: string, button: HTMLButtonElement) => void;
  onRetry: (id: string) => void;
}

export function UpgradeOptionsDialog({
  title, hotends, current, metricGoal, rows, view, onViewChange, onCompare, onClose, onChoose, onSkip, onRetry, targets, onTargetsChange, printSession,
}: UpgradeOptionsDialogProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const reviewRef = useRef<HTMLButtonElement>(null);
  const settingsSummaryId = useId();
  const openingView = useRef(view);
  const { sort, improvementsOnly } = view;
  const [localTargets, setLocalTargets] = useState(createUpgradeTargets);
  const inputs = targets ?? localTargets;
  const target = performanceTarget(inputs, hotends);
  const budget = budgetLimitCents(inputs);
  const currentMargin = target && targetMargin(current.sim, target);
  // UpgradeDialog opens the native modal in its mount effect, before this parent effect.
  useEffect(() => {
    const scroll = scrollRef.current;
    if (!scroll) return;
    scroll.scrollTop = openingView.current.scrollTop;
    const { focusId, printReviewIds } = openingView.current;
    if (focusId && printReviewIds) {
      const printReview = scroll.closest("dialog")?.querySelector<HTMLButtonElement>(`[data-print-review="${CSS.escape(focusId)}"]`);
      if (printReview) {
        printReview.focus();
        return;
      }
    }
    const button = reviewRef.current;
    if (!button) return;
    button.focus({ preventScroll: true });
    const viewport = scroll.getBoundingClientRect();
    const target = button.getBoundingClientRect();
    const top = viewport.top + (scroll.querySelector("thead")?.getBoundingClientRect().height ?? 0);
    if (target.top < top) scroll.scrollTop += target.top - top;
    else if (target.bottom > viewport.bottom) scroll.scrollTop += target.bottom - viewport.bottom;
  }, []);
  const currentMetric = guidedGoalReading(current.sim, current.bom, metricGoal);
  const currentCost = buildCostUsd(current.sim, current.bom);
  const finished = rows.filter((row) => row.status === "ready" || row.status === "failed").length;
  const visible = visibleUpgradeOptions(rows, current, metricGoal, sort, improvementsOnly, budget);
  const currentBuild = upgradePrintBuild("current", hotends ? current.sim.spec.toolhead.hotend.name : "Current build", current, currentCost);
  const printBuilds = currentBuild ? [currentBuild] : [];
  let unavailableCount = 0;
  for (const row of visible) {
    if (row.status === "queued" || row.status === "running") continue;
    const build = row.status === "ready" && row.result && upgradePrintBuild(row.id, row.label, row.result, currentCost);
    if (currentBuild && build) printBuilds.push(build);
    else unavailableCount++;
  }
  const overBudget = budget === null ? 0 : rows.filter(({ status, result }) => {
    if (status !== "ready" || !result) return false;
    const added = addedCostCents(currentCost, buildCostUsd(result.sim, result.bom));
    return added !== null && added > budget;
  }).length;
  const unconfirmed = improvementsOnly ? rows.filter((row) => row.status !== "ready") : [];
  const canPickTwo = rows.length > 1;
  const columnCount = canPickTwo ? 5 : 4;
  const comparedIds = view.comparedIds.filter((id) =>
    visible.some((row) => row.id === id && row.status === "ready" && row.result));

  function saveView(changes: Partial<UpgradeListView>) {
    onViewChange({ ...view, comparedIds, scrollTop: scrollRef.current?.scrollTop ?? view.scrollTop, ...changes });
  }

  function setFilter(checked: boolean) {
    const filtered = visibleUpgradeOptions(rows, current, metricGoal, sort, checked, budget);
    saveView({ improvementsOnly: checked, comparedIds: comparedIds.filter((id) => filtered.some((row) => row.id === id)) });
  }

  function setTargets(next: UpgradeTargetInputs) {
    const nextBudget = budgetLimitCents(next);
    if (budget !== nextBudget) {
      const filtered = visibleUpgradeOptions(rows, current, metricGoal, sort, improvementsOnly, nextBudget);
      saveView({ comparedIds: comparedIds.filter((id) => filtered.some((row) => row.id === id)) });
    }
    (onTargetsChange ?? setLocalTargets)(next);
  }

  function inputField(key: keyof UpgradeTargetInputs, label: string, placeholder?: string) {
    const value = inputs[key];
    const invalid = value !== "" && (key === "max_added_cost_usd" ? budget === null : !(Number(value) > 0));
    return <label>{label}
      <input type="number" min="0" step={key === "max_added_cost_usd" ? "0.01" : "any"} value={value}
        placeholder={placeholder} aria-invalid={invalid || undefined}
        onChange={(event) => setTargets({ ...inputs, [key]: event.target.value })} />
    </label>;
  }

  function clearTargetAndBudget() {
    const defaults = createUpgradeTargets();
    setTargets(hotends
      ? { ...inputs, speed_mm_s: defaults.speed_mm_s, layer_height_mm: defaults.layer_height_mm,
        line_width_mm: defaults.line_width_mm, max_added_cost_usd: "" }
      : { ...inputs, acceleration_mm_s2: "", max_added_cost_usd: "" });
  }

  function priceLabel(result: FixPreviewResult) {
    const label = formatAddedCost(currentCost, buildCostUsd(result.sim, result.bom));
    return label === "Unknown" ? "Price unknown" : label;
  }

  function renderRow(row: UpgradeOptionRow) {
    const result = row.status === "ready" ? row.result : undefined;
    const delta = result && guidedGoalDelta(current, result, metricGoal);
    const margin = result && target && targetMargin(result.sim, target);
    const selected = comparedIds.includes(row.id);
    return (
      <tr key={row.id} className={selected ? "gw-option-selected" : undefined}>
        {canPickTwo && <td className="gw-option-pick">{result && (
          <label className="checkbox-row">
            <input type="checkbox" aria-label={`Select ${row.label} for comparison`}
              checked={selected} disabled={!selected && comparedIds.length >= 2}
              onChange={() => saveView({ comparedIds: selected
                ? comparedIds.filter((id) => id !== row.id) : [...comparedIds, row.id] })} />
          </label>
        )}</td>}
        <th scope="row">
          <strong>{row.label}</strong>
          {row.note && <span className="gw-option-note">{row.note}</span>}
        </th>
        {result && delta ? (
          <>
            <td>
              <strong>{guidedGoalReading(result.sim, result.bom, metricGoal).text}</strong>
              <span className={`gw-option-change ${delta.tone}`}>
                <span className="sr-only">Change from current build </span>{delta.text}
              </span>
              {margin && <span className="gw-target-margin">
                {target?.goal !== metricGoal && "Acceleration · "}{margin.text}
              </span>}
            </td>
            <td>{priceLabel(result)}</td>
          </>
        ) : (
          <td colSpan={2} className="gw-option-state">
            {row.status === "queued" ? "Queued" : row.status === "running" ? "Calculating…" : "Preview unavailable"}
          </td>
        )}
        <td className="gw-option-action">
          {result && <button type="button" className="btn" aria-label={`Review ${row.label}`}
            ref={row.id === openingView.current.focusId ? reviewRef : undefined}
            onClick={() => { saveView({ focusId: row.id, printReviewIds: undefined }); onChoose(row.id); }}>Review</button>}
          {row.status === "failed" && <button type="button" className="btn" aria-label={`Retry ${row.label}`}
            onClick={() => onRetry(row.id)}>Retry</button>}
        </td>
      </tr>
    );
  }

  return (
    <UpgradeDialog title={title} onClose={() => { saveView({ focusId: null }); onClose(); }}>
      <div className="gw-options-summary">
        <div>
          <span>{hotends ? current.sim.spec.toolhead.hotend.name : "Current build"}</span>
          <strong>{currentMetric.label} · {currentMetric.text}</strong>
          {currentMargin && <span className="gw-target-margin">Current build · {currentMargin.text}</span>}
        </div>
        <span role="status">
          {improvementsOnly && `${visible.length} improvement${visible.length === 1 ? "" : "s"} · `}
          {finished} of {rows.length} checked
          {overBudget > 0 && ` · ${overBudget} over budget`}
        </span>
      </div>
      <UpgradePrintComparison builds={printBuilds} comparePrint={compareUpgradePrint} session={printSession} hotends={hotends}
        actions={{ review: (id, printReviewIds) => { saveView({ focusId: id, printReviewIds }); onChoose(id); }, skip: onSkip }}
        pendingCount={rows.length - finished} unavailableCount={unavailableCount} />
      <details className="gw-options-targets">
        <summary aria-label="Target and budget" aria-describedby={target || budget !== null ? settingsSummaryId : undefined}>Target and budget
          <span id={settingsSummaryId}>
            {target && ` · ${hotends ? "Flow" : "Acceleration"} target ${target.text}`}
            {budget !== null && ` · ${formatUsd(budget / 100, budget % 100 === 0 ? 0 : 2)} limit`}
          </span>
        </summary>
        <div className="gw-target-fields">
          {hotends ? <>
            {inputField("speed_mm_s", "Print speed (mm/s)")}
            {inputField("layer_height_mm", "Layer height (mm)")}
            {inputField("line_width_mm", "Line width (mm)")}
          </> : inputField("acceleration_mm_s2", "Acceleration target (mm/s²)")}
          {inputField("max_added_cost_usd", "Maximum added cost ($)", "No limit")}
          <button type="button" className="chip-btn" onClick={clearTargetAndBudget}>Clear target and budget</button>
        </div>
        {((hotends ? inputs.speed_mm_s : inputs.acceleration_mm_s2) !== "" && !target) && <p>
          {hotends ? "Use a positive print speed, layer height and line width." : "Use an acceleration above zero."}
        </p>}
        {inputs.max_added_cost_usd !== "" && budget === null && <p>Enter a budget of $0 or more, in dollars and cents.</p>}
      </details>
      <div className="gw-options-controls">
        <label>Sort by
          <select value={sort} onChange={(event) => saveView({ sort: event.target.value as OptionSort })}>
            <option value="original">Original order</option>
            <option value="gain">Highest performance gain</option>
            <option value="cost">Lowest added cost</option>
          </select>
        </label>
        <label className="checkbox-row"><input type="checkbox" checked={improvementsOnly}
          onChange={(event) => setFilter(event.target.checked)} />Only show improvements</label>
        {canPickTwo && <button type="button" className="btn gw-options-compare" disabled={comparedIds.length !== 2}
          onClick={() => { saveView({ focusId: comparedIds[1], printReviewIds: undefined }); onCompare(comparedIds[0], comparedIds[1]); }}>
          Compare selected ({comparedIds.length}/2)
        </button>}
      </div>
      <div className="gw-options-scroll" ref={scrollRef}>
        <table className="gw-options-table" aria-label={title}>
          <thead>
            <tr>
              {canPickTwo && <th scope="col" className="gw-option-pick">Select</th>}
              <th scope="col">{hotends ? "Hotend and mount" : "Upgrade"}</th>
              <th scope="col">Predicted {currentMetric.label.toLowerCase()}</th>
              <th scope="col">Added cost</th>
              <th scope="col"><span className="sr-only">Actions</span></th>
            </tr>
          </thead>
          <tbody>
            {visible.length === 0 && (
              <tr><td colSpan={columnCount} className="gw-option-state">
                {finished < rows.length ? "Checking previews…" : budget !== null
                  ? (improvementsOnly ? "No improvements within this budget." : "No options within this budget.")
                  : "No confirmed improvements for this goal."}
              </td></tr>
            )}
            {visible.map(renderRow)}
          </tbody>
          {unconfirmed.length > 0 && (
            <tbody>
              <tr><th scope="rowgroup" colSpan={columnCount} className="gw-options-unconfirmed">
                Unconfirmed previews ({unconfirmed.length})
              </th></tr>
              {unconfirmed.map(renderRow)}
            </tbody>
          )}
        </table>
      </div>
    </UpgradeDialog>
  );
}

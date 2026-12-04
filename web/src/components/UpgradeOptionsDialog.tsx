import React, { useEffect, useRef } from "react";
import { UpgradeDialog } from "./UpgradeDialog";
import { addedCostCents, formatAddedCost, guidedGoalDelta, guidedGoalGain, guidedGoalReading, type FixPreviewResult } from "../utils/fixPreview";
import type { WizardGoal } from "../utils/guidedDiagnostics";
import { buildCostUsd } from "../utils/simMetrics";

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
}

export function createUpgradeListView(): UpgradeListView {
  return { sort: "original", improvementsOnly: false, comparedIds: [], scrollTop: 0, focusId: null };
}

export function visibleUpgradeOptions(
  rows: UpgradeOptionRow[], current: FixPreviewResult, goal: WizardGoal, sort: OptionSort, improvementsOnly: boolean
) {
  if (sort === "original" && !improvementsOnly) return rows;
  const currentCost = buildCostUsd(current.sim, current.bom);
  const ranked = rows.flatMap((row) => {
    const result = row.status === "ready" ? row.result : undefined;
    const gain = result ? guidedGoalGain(current, result, goal) : null;
    if (improvementsOnly && (gain === null || gain <= 0)) return [];
    const cost = result ? addedCostCents(currentCost, buildCostUsd(result.sim, result.bom)) : null;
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
  onViewChange: (view: UpgradeListView) => void;
  onCompare: (firstId: string, secondId: string) => void;
  onClose: () => void;
  onChoose: (id: string) => void;
  onRetry: (id: string) => void;
}

export function UpgradeOptionsDialog({
  title, hotends, current, metricGoal, rows, view, onViewChange, onCompare, onClose, onChoose, onRetry,
}: UpgradeOptionsDialogProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const reviewRef = useRef<HTMLButtonElement>(null);
  const openingView = useRef(view);
  const { sort, improvementsOnly } = view;
  // UpgradeDialog opens the native modal in its mount effect, before this parent effect.
  useEffect(() => {
    const scroll = scrollRef.current;
    if (!scroll) return;
    scroll.scrollTop = openingView.current.scrollTop;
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
  const visible = visibleUpgradeOptions(rows, current, metricGoal, sort, improvementsOnly);
  const unconfirmed = improvementsOnly ? rows.filter((row) => row.status !== "ready") : [];
  const canPickTwo = rows.length > 1;
  const columnCount = canPickTwo ? 5 : 4;
  const comparedIds = view.comparedIds.filter((id) =>
    visible.some((row) => row.id === id && row.status === "ready" && row.result));

  function saveView(changes: Partial<UpgradeListView>) {
    onViewChange({ ...view, comparedIds, scrollTop: scrollRef.current?.scrollTop ?? view.scrollTop, ...changes });
  }

  function setFilter(checked: boolean) {
    const filtered = visibleUpgradeOptions(rows, current, metricGoal, sort, checked);
    saveView({ improvementsOnly: checked, comparedIds: comparedIds.filter((id) => filtered.some((row) => row.id === id)) });
  }

  function renderRow(row: UpgradeOptionRow) {
    const result = row.status === "ready" ? row.result : undefined;
    const delta = result && guidedGoalDelta(current, result, metricGoal);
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
            </td>
            <td>{formatAddedCost(currentCost, buildCostUsd(result.sim, result.bom))}</td>
          </>
        ) : (
          <td colSpan={2} className="gw-option-state">
            {row.status === "queued" ? "Queued" : row.status === "running" ? "Calculating…" : "Preview unavailable"}
          </td>
        )}
        <td className="gw-option-action">
          {result && <button type="button" className="btn" aria-label={`Review ${row.label}`}
            ref={row.id === openingView.current.focusId ? reviewRef : undefined}
            onClick={() => { saveView({ focusId: row.id }); onChoose(row.id); }}>Review</button>}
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
        </div>
        <span role="status">
          {improvementsOnly && `${visible.length} improvement${visible.length === 1 ? "" : "s"} · `}
          {finished} of {rows.length} checked
        </span>
      </div>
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
          onClick={() => { saveView({ focusId: comparedIds[1] }); onCompare(comparedIds[0], comparedIds[1]); }}>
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
                {finished < rows.length ? "Checking for improvements…" : "No confirmed improvements for this goal."}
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

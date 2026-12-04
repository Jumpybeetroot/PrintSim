import React, { useState } from "react";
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
  goal: WizardGoal;
  rows: UpgradeOptionRow[];
  onClose: () => void;
  onChoose: (id: string) => void;
  onRetry: (id: string) => void;
  onPreviewTogether?: () => void;
}

export function UpgradeOptionsDialog({
  title, hotends, current, goal, rows, onClose, onChoose, onRetry, onPreviewTogether,
}: UpgradeOptionsDialogProps) {
  const [sort, setSort] = useState<OptionSort>("original");
  const [improvementsOnly, setImprovementsOnly] = useState(false);
  const metricGoal = hotends ? "flow" : goal;
  const currentMetric = guidedGoalReading(current.sim, current.bom, metricGoal);
  const currentCost = buildCostUsd(current.sim, current.bom);
  const finished = rows.filter((row) => row.status === "ready" || row.status === "failed").length;
  const visible = visibleUpgradeOptions(rows, current, metricGoal, sort, improvementsOnly);
  const unconfirmed = improvementsOnly ? rows.filter((row) => row.status !== "ready") : [];

  function renderRow(row: UpgradeOptionRow) {
    const result = row.status === "ready" ? row.result : undefined;
    const delta = result && guidedGoalDelta(current, result, metricGoal);
    return (
      <tr key={row.id}>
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
            onClick={() => onChoose(row.id)}>Review</button>}
          {row.status === "failed" && <button type="button" className="btn" aria-label={`Retry ${row.label}`}
            onClick={() => onRetry(row.id)}>Retry</button>}
        </td>
      </tr>
    );
  }

  return (
    <UpgradeDialog title={title} onClose={onClose}>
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
          <select value={sort} onChange={(event) => setSort(event.target.value as OptionSort)}>
            <option value="original">Original order</option>
            <option value="gain">Highest performance gain</option>
            <option value="cost">Lowest added cost</option>
          </select>
        </label>
        <label className="checkbox-row"><input type="checkbox" checked={improvementsOnly}
          onChange={(event) => setImprovementsOnly(event.target.checked)} />Only show improvements</label>
        {onPreviewTogether && <button type="button" className="btn" aria-haspopup="dialog"
          aria-label="Preview gantry and hotend together" onClick={onPreviewTogether}>Preview together…</button>}
      </div>
      <div className="gw-options-scroll">
        <table className="gw-options-table" aria-label={title}>
          <thead>
            <tr>
              <th scope="col">{hotends ? "Hotend and mount" : "Upgrade"}</th>
              <th scope="col">Predicted {currentMetric.label.toLowerCase()}</th>
              <th scope="col">Added cost</th>
              <th scope="col"><span className="sr-only">Actions</span></th>
            </tr>
          </thead>
          <tbody>
            {visible.length === 0 && (
              <tr><td colSpan={4} className="gw-option-state">
                {finished < rows.length ? "Checking for improvements…" : "No confirmed improvements for this goal."}
              </td></tr>
            )}
            {visible.map(renderRow)}
          </tbody>
          {unconfirmed.length > 0 && (
            <tbody>
              <tr><th scope="rowgroup" colSpan={4} className="gw-options-unconfirmed">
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

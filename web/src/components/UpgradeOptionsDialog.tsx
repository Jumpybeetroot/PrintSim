import React, { useEffect, useId, useRef } from "react";
import { restoreFocusSafely, trapDialogTabKey } from "../utils/a11y";
import { formatAddedCost, guidedGoalDelta, guidedGoalReading, type FixPreviewResult } from "../utils/fixPreview";
import type { WizardGoal } from "../utils/guidedDiagnostics";
import { buildCostUsd } from "../utils/simMetrics";

export type UpgradeOptionRow = {
  id: string;
  label: string;
  note: string;
  status: "queued" | "running" | "ready" | "failed";
  result?: FixPreviewResult;
};

interface UpgradeOptionsDialogProps {
  title: string;
  hotends: boolean;
  current: FixPreviewResult;
  goal: WizardGoal;
  rows: UpgradeOptionRow[];
  onClose: () => void;
  onChoose: (id: string) => void;
  onRetry: (id: string) => void;
}

export function UpgradeOptionsDialog({
  title, hotends, current, goal, rows, onClose, onChoose, onRetry,
}: UpgradeOptionsDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const metricGoal = hotends ? "flow" : goal;
  const currentMetric = guidedGoalReading(current.sim, current.bom, metricGoal);
  const currentCost = buildCostUsd(current.sim, current.bom);
  const finished = rows.filter((row) => row.status === "ready" || row.status === "failed").length;

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    dialog.showModal();
    return () => {
      dialog.close();
      restoreFocusSafely(opener);
    };
  }, []);

  return (
    <dialog ref={dialogRef} className="gw-options-dialog" aria-labelledby={titleId}
      onCancel={(event) => { event.preventDefault(); onClose(); }}
      onKeyDown={(event) => {
        trapDialogTabKey(event.nativeEvent, dialogRef.current);
        event.stopPropagation();
      }}>
      <header className="gw-options-header">
        <h2 id={titleId}>{title}</h2>
        <button type="button" className="btn" onClick={onClose}>Close</button>
      </header>
      <div className="gw-options-summary">
        <div>
          <span>{hotends ? current.sim.spec.toolhead.hotend.name : "Current build"}</span>
          <strong>{currentMetric.label} · {currentMetric.text}</strong>
        </div>
        <span role="status">{finished} of {rows.length} checked</span>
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
            {rows.map((row) => {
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
            })}
          </tbody>
        </table>
      </div>
    </dialog>
  );
}

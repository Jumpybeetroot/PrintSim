import React, { useEffect, useId, useMemo, useState } from "react";
import type { PrinterSpecData } from "../types";
import { applyUpgradePair, type GuidedFixAction, type WizardGoal } from "../utils/guidedDiagnostics";
import { formatAddedCost, guidedGoalDelta, guidedGoalReading, type FixPreviewResult, type FixPreviewRunner } from "../utils/fixPreview";
import { buildCostUsd, formatUsd } from "../utils/simMetrics";
import { UpgradeDialog } from "./UpgradeDialog";

interface Props {
  spec: PrinterSpecData;
  current: FixPreviewResult;
  goal: WizardGoal;
  gantries: GuidedFixAction[];
  hotends: GuidedFixAction[];
  initialId?: string;
  runner: FixPreviewRunner;
  onClose: () => void;
  onApply: (candidate: PrinterSpecData, label: string) => void;
}

export function PairedUpgradeDialog({ spec, current, goal, gantries, hotends, initialId, runner, onClose, onApply }: Props) {
  const id = useId();
  const [gantryId, setGantryId] = useState(() => gantries.find((item) => item.id === initialId)?.id ?? "");
  const [hotendId, setHotendId] = useState(() => hotends.find((item) => item.id === initialId)?.id ?? "");
  const gantry = gantries.find((option) => option.id === gantryId);
  const hotend = hotends.find((option) => option.id === hotendId);
  const candidate = useMemo(() => gantry && hotend ? applyUpgradePair(spec, gantry, hotend) : null, [spec, gantry, hotend]);
  const [attempt, setAttempt] = useState(0);
  const [completed, setCompleted] = useState<{
    candidate: PrinterSpecData; attempt: number; result: FixPreviewResult | null;
  } | null>(null);
  useEffect(() => {
    if (!candidate) return;
    const controller = new AbortController();
    const finish = (result: FixPreviewResult | null) => {
      if (!controller.signal.aborted) setCompleted({ candidate, attempt, result });
    };
    void runner(candidate, controller.signal).then(finish, () => finish(null));
    return () => controller.abort();
  }, [candidate, runner, attempt]);

  const outcome = completed?.candidate === candidate && completed?.attempt === attempt ? completed : null;
  const result = outcome?.result;
  const goals = Array.from(new Set<WizardGoal>([goal, "accel", "flow"]));
  const cost = buildCostUsd(current.sim, current.bom);
  const combinedCost = result ? buildCostUsd(result.sim, result.bom) : null;
  return (
    <UpgradeDialog title="Preview upgrades together" onClose={onClose}>
      <div className="gw-pair-content">
        <div className="gw-pair-choices">
          <div>
            <label htmlFor={id + "-gantry"}>{spec.architecture === "corexy" ? "Gantry and belts" : "Belt upgrade"}</label>
            <select id={id + "-gantry"} value={gantryId} onChange={(e) => setGantryId(e.target.value)}>
              <option value="">Choose an upgrade…</option>
              {gantries.map((option) => <option key={option.id} value={option.id}>{option.label}</option>)}
            </select>
            {gantry && <p>{gantry.impactHint}</p>}
          </div>
          <div>
            <label htmlFor={id + "-hotend"}>Compatible hotend</label>
            <select id={id + "-hotend"} value={hotendId} onChange={(e) => setHotendId(e.target.value)}>
              <option value="">Choose a hotend…</option>
              {hotends.map((option) => <option key={option.id} value={option.id}>{option.label}</option>)}
            </select>
            {hotend && <p>{hotend.mountNote ?? hotend.impactHint}</p>}
          </div>
        </div>
        {candidate && !result && (
          <div className="gw-upgrade-actions" role="status">
            {outcome ? "Combined preview unavailable." : "Simulating both upgrades…"}
            {outcome && <button type="button" className="btn" onClick={() => setAttempt((n) => n + 1)}>Retry preview</button>}
          </div>
        )}
        {result && (
          <table className="gw-options-table gw-pair-table" aria-label="Combined upgrade results">
            <thead><tr><th scope="col">Metric</th><th scope="col">Current</th><th scope="col">Together</th><th scope="col">Change</th></tr></thead>
            <tbody>
              {goals.map((g) => {
                const metric = guidedGoalReading(current.sim, current.bom, g);
                const delta = guidedGoalDelta(current, result, g);
                return (
                  <tr key={g}>
                    <th scope="row">{metric.label}</th><td>{metric.text}</td>
                    <td>{guidedGoalReading(result.sim, result.bom, g).text}</td>
                    <td><span className={`gw-option-change ${delta.tone}`}>{delta.text}</span></td>
                  </tr>
                );
              })}
              <tr><th scope="row">Build cost</th><td>{formatUsd(cost)}</td><td>{formatUsd(combinedCost)}</td>
                <td>{formatAddedCost(cost, combinedCost)}</td></tr>
            </tbody>
          </table>
        )}
      </div>
      <footer className="gw-pair-footer">
        <button type="button" className="btn primary" disabled={!result}
          onClick={() => {
            if (candidate && gantry && hotend && result) onApply(candidate, `${gantry.label} + ${hotend.label}`);
          }}>Apply both to build</button>
      </footer>
    </UpgradeDialog>
  );
}

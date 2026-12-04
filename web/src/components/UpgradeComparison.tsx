import React from "react";
import { formatAddedCost, guidedGoalReading, secondaryUpgradeReadings, type FixPreviewResult } from "../utils/fixPreview";
import type { WizardGoal } from "../utils/guidedDiagnostics";
import { buildCostUsd, formatUsd } from "../utils/simMetrics";
import { budgetFeedback, targetMargin, type UpgradeTarget } from "../utils/upgradeTargets";
import { diffPrinterSpecs } from "../utils/specDiff";

export interface ComparisonBaseline extends FixPreviewResult {
  label: string;
}

interface ComparisonOption {
  label: string;
  result?: FixPreviewResult | null;
  alreadyApplied?: boolean;
  onApply: () => void;
  onSkip?: (button: HTMLButtonElement) => void;
}

interface ComparisonProps {
  current: FixPreviewResult;
  baseline?: ComparisonBaseline | null;
  pinned: ComparisonOption;
  selected: ComparisonOption | null;
  failed: boolean;
  goal: WizardGoal;
  target?: UpgradeTarget | null;
  maxAddedCostCents?: number | null;
  onUnpin: () => void;
}

function ReferenceReading({ label, sim, bom, goal }: ComparisonBaseline & { goal: WizardGoal }) {
  const cost = buildCostUsd(sim, bom);
  return (
    <div className="gw-compare-reference">
      <strong>{label}</strong>
      <span>{guidedGoalReading(sim, bom, goal).text} · {cost == null ? "Unknown cost" : `${formatUsd(cost)} total`}</span>
    </div>
  );
}

export function UpgradeComparison({ current, baseline, pinned, selected, failed, goal, target, maxAddedCostCents, onUnpin }: ComparisonProps) {
  const currentCost = buildCostUsd(current.sim, current.bom);
  const metric = guidedGoalReading(current.sim, current.bom, goal);
  const sameAsBaseline = baseline && (
    (baseline.sim.spec === current.sim.spec || diffPrinterSpecs(baseline.sim.spec, current.sim.spec).length === 0)
    && baseline.sim.thermal.filament_id === current.sim.thermal.filament_id
    && metric.text === guidedGoalReading(baseline.sim, baseline.bom, goal).text
    && currentCost === buildCostUsd(baseline.sim, baseline.bom)
  );
  const options = [pinned, selected];
  const tradeoffs = new Set(options.flatMap((option) => option?.result
    ? secondaryUpgradeReadings(current, option.result, goal).filter((reading) => reading.worse).map((reading) => reading.goal)
    : []));
  const projected = (option: ComparisonOption | null, metricGoal: WizardGoal) => {
    if (!option) return "—";
    if (!option.result) return failed ? "Unavailable" : "Calculating…";
    return guidedGoalReading(option.result.sim, option.result.bom, metricGoal).text;
  };
  return (
    <section className="gw-compare" aria-label="Compare upgrades">
      <div className="gw-compare-heading">
        <h4>Compare upgrades</h4>
        <button type="button" className="chip-btn" onClick={onUnpin} aria-label={`Unpin ${pinned.label}`}>Unpin</button>
      </div>
      {baseline && !sameAsBaseline && <ReferenceReading {...baseline} goal={goal} />}
      <ReferenceReading label={(sameAsBaseline && baseline?.label) || "Current build"} {...current} goal={goal} />
      <table className="gw-compare-table" aria-label="Predicted upgrade results">
        <thead>
          <tr>
            <td />
            <th scope="col"><span>Pinned</span>{pinned.label}</th>
            <th scope="col"><span>Compare with</span>{selected?.label ?? "Choose an upgrade…"}</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">{metric.label}</th>
            {options.map((option, i) => <td key={i} aria-live="polite">{projected(option, goal)}</td>)}
          </tr>
          {target && <tr>
            <th scope="row">
              {target.goal === "flow" ? "Flow target" : "Acceleration target"} · {target.text}
              <small>Current · {targetMargin(current.sim, target).text}</small>
            </th>
            {options.map((option, i) => <td key={i}>{option?.result ? targetMargin(option.result.sim, target).text : "—"}</td>)}
          </tr>}
          <tr>
            <th scope="row" title="Cost change from the current build">Added cost</th>
            {options.map((option, i) => {
              if (!option?.result) return <td key={i}>—</td>;
              const after = buildCostUsd(option.result.sim, option.result.bom);
              const budget = maxAddedCostCents == null ? null : budgetFeedback(currentCost, after, maxAddedCostCents);
              return <td key={i}>{budget === "Price unknown" ? budget : formatAddedCost(currentCost, after)}
                {budget && budget !== "Price unknown" && <span className="gw-option-note">{budget}</span>}
              </td>;
            })}
          </tr>
          {Array.from(tradeoffs, (key) => {
            const reading = guidedGoalReading(current.sim, current.bom, key);
            return <tr key={key}>
              <th scope="row">{reading.label}<small>Current {reading.text}</small></th>
              {options.map((option, i) => <td key={i}>{projected(option, key)}</td>)}
            </tr>;
          })}
          <tr>
            <td />
            {options.map((option, i) => <td key={i}>{option && (
              <div className="gw-upgrade-actions">
                <button type="button" className="btn" aria-label={`${option.alreadyApplied ? "Already applied" : "Apply to build"}: ${option.label}`}
                  disabled={!option.result || option.alreadyApplied} onClick={option.onApply}>{option.alreadyApplied ? "Already applied" : "Apply"}</button>
                {option.onSkip && <button type="button" className="chip-btn" aria-label={`Skip option: ${option.label}`}
                  onClick={(event) => option.onSkip?.(event.currentTarget)}>Skip</button>}
              </div>
            )}</td>)}
          </tr>
        </tbody>
      </table>
      {baseline && !sameAsBaseline && <p className="gw-goal-detail">Added cost is relative to your current build.</p>}
    </section>
  );
}

import React from "react";
import { addedCostCents, formatAddedCost } from "../utils/fixPreview";
import { formatUsd } from "../utils/simMetrics";
import type { PrintEstimate, UpgradePrintBuild, UpgradePrintResult } from "../utils/upgradePrintRun";

import { formatPrintDuration as duration, printTimeSaved } from "../utils/upgradePrint";

function pace(estimate: PrintEstimate) {
  const reasons = [];
  if (estimate.flow_limited) reasons.push("Hotend flow limits some moves");
  if (estimate.speed_limited) reasons.push("Machine speed limits some moves");
  if (estimate.accel_limited) reasons.push("Short moves are limited by machine acceleration");
  if (estimate.file_accel_limited) reasons.push("Short moves are limited by the G-code acceleration setting");
  return reasons.length ? reasons.join(". ") + "." : "Feed rates are set by the G-code.";
}

function payoff(label: string, saved: number, costCents: number | null) {
  const time = saved === 0 ? "takes the same time" :
    saved < 0 ? `takes ${duration(-saved)} longer` : `saves ${duration(saved)}`;
  if (costCents === null) return `${label} ${time}. Its added cost is unknown.`;
  if (costCents === 0) return saved === 0
    ? `${label} matches the current print time and build cost.`
    : `${label} ${time} at the same build cost.`;
  const cost = formatUsd(Math.abs(costCents) / 100, costCents % 100 ? 2 : 0);
  return costCents > 0
    ? `${label} ${time} for an added ${cost}.`
    : `${label} ${time} and lowers build cost by ${cost}.`;
}

export interface PrintResultActions {
  review: (id: string, rankedIds: string[]) => void;
  skip: (id: string, button: HTMLButtonElement) => void;
}

export function UpgradePrintResults({ builds, result, name, hotends, actions, pendingCount = 0, unavailableCount = 0 }: {
  builds: UpgradePrintBuild[];
  result: UpgradePrintResult;
  name: string;
  hotends?: boolean;
  actions?: PrintResultActions;
  pendingCount?: number;
  unavailableCount?: number;
}) {
  const estimates = new Map(result.results.map((row) => [row.id, row]));
  const current = builds[0];
  const baseline = current && estimates.get(current.id);
  if (!baseline) return null;
  const upgrades = builds.slice(1).flatMap((build) => {
    const estimate = estimates.get(build.id);
    if (!estimate) return [];
    return [{ build, estimate, saved: printTimeSaved(baseline.time_s, estimate.time_s), cost: addedCostCents(0, build.addedCostUsd) }];
  }).sort((a, b) => b.saved - a.saved || (a.cost === b.cost ? 0 : (a.cost ?? Infinity) - (b.cost ?? Infinity)));
  const best = upgrades[0];
  const rows = [{ build: current, estimate: baseline, saved: 0 }, ...upgrades];
  const peak = result.peak_requested_flow_mm3_s;
  const flow = (value: number) => `${Number(value.toFixed(2))} mm³/s`;
  const currentFlow = flow(current.max_flow_mm3_s);
  const atLimit = flow(peak) === currentFlow;
  const covered = peak > 0 && peak < current.max_flow_mm3_s && !atLimit;
  const leadWithFlow = hotends && covered && best && best.saved <= 0;
  let flowNote = `Your current hotend covers this print’s flow demand at ${currentFlow}.`;
  if (leadWithFlow) flowNote = `Its modeled capacity is ${currentFlow}.`;
  if (atLimit) flowNote = "That is right at the current hotend’s modeled flow limit.";
  else if (peak > current.max_flow_mm3_s) {
    flowNote = baseline.flow_limited
      ? `Your current hotend limits some moves to ${currentFlow}.`
      : `At the speeds this build reaches, every move stays within the current hotend’s ${currentFlow}.`;
  }
  const partial = pendingCount > 0 || unavailableCount > 0 || upgrades.length < builds.length - 1;
  const allTied = upgrades.length > 1 && upgrades.every(row => row.saved === 0);
  const tiedSummary = allTied && (best.cost == null || best.cost >= 0);
  return (
    <div className="gw-print-results">
      <p className="gw-print-payoff">
        {leadWithFlow && `${current.label} covers this print’s flow demand. `}
        {tiedSummary
          ? `The current build and ${partial ? "the" : "all"} ${upgrades.length} upgrades ${partial ? "with estimates" : "tested"} take ${duration(baseline.time_s)} on this print, rounded to 0.1 s.`
          : best ? payoff(best.build.label, best.saved, best.cost) : `Your current build takes an estimated ${duration(baseline.time_s)} on this print.`}
      </p>
      {!tiedSummary && best && best.saved <= 0 && upgrades.length > 1 &&
        <p>Your current build matches or beats {partial ? `the ${upgrades.length} upgrades with time estimates` : `all ${upgrades.length} compared upgrades`} on print time.</p>}
      <div className="gw-print-caption">
        <strong>{name}</strong><span>{result.move_count.toLocaleString()} moves</span>
      </div>
      <table className="gw-print-table" aria-label={`Estimated print times on ${name}`}>
        <thead><tr><th scope="col">Build</th><th scope="col">Time saved</th><th scope="col">Added cost</th><th scope="col">Est. time</th></tr></thead>
        <tbody>{rows.map(({ build, estimate, saved }) => (
          <tr key={build.id}>
            <th scope="row">{build.label}<small>{pace(estimate)}</small>
              {actions && build !== current && <div className="gw-print-row-actions">
                <button type="button" className="btn" data-print-review={build.id} aria-label={`Review ${build.label} for this print`}
                  onClick={() => actions.review(build.id, upgrades.map(({ build }) => build.id))}>Review</button>
                <button type="button" className="chip-btn" aria-label={`Skip ${build.label} upgrade`}
                  title="Restore this option in Skipped suggestions"
                  onClick={(event) => {
                    const button = event.currentTarget;
                    // Move focus before removing the row, following the displayed savings order.
                    const row = button.closest("tr");
                    const adjacent = row?.nextElementSibling ?? row?.previousElementSibling;
                    const next = adjacent?.querySelector<HTMLButtonElement>("[data-print-review]") ?? button.closest("details")?.querySelector("summary");
                    next?.focus();
                    actions.skip(build.id, button);
                  }}>Skip</button>
              </div>}
            </th>
            <td>{build === current ? "Baseline" : saved === 0 ? "Same time" : saved > 0 ? duration(saved) : `${duration(-saved)} longer`}</td>
            <td>{build === current ? "$0" : formatAddedCost(0, build.addedCostUsd)}</td>
            <td>{duration(estimate.time_s)}</td>
          </tr>
        ))}</tbody>
      </table>
      <p>{peak === 0 ? "The toolpath requests no deposition flow." : <>
        Peak requested flow is <strong>{flow(peak)}</strong>. {flowNote}
      </>}</p>
      <p className="gw-print-method">Times assume each build slows to stay within its flow and motion limits. They include programmed dwells and exclude heat-up, homing and printer macros.</p>
      {!!result.unmodeled_commands?.length && <p className="gw-print-warning">Skipped or approximated commands · {result.unmodeled_commands.join(", ")}</p>}
    </div>
  );
}

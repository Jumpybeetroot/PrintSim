import React from "react";
import type { ApplyPrinterSpec, PrinterSpecData, SimulationInputs } from "../types";
import { formatAbUncertaintyVerdict } from "../utils/compareInsights";
import { prettifySolverText } from "../utils/displayText";
import type { LocalJobProgress } from "../utils/localJobProgress";
import { diffPrinterSpecs } from "../utils/specDiff";
import {
  OPTIMIZE_UPGRADES, UPGRADE_GOALS, useUpgradeOptimizer, type UpgradeGoal, type UpgradeResults,
} from "../utils/upgradeOptimizer";
import "../styles/upgrade-optimizer.css";

const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

interface BuildProps {
  spec: PrinterSpecData;
  onApply: ApplyPrinterSpec;
}

export function RankedUpgrades({ results, spec, onApply }: BuildProps & { results: UpgradeResults }) {
  const { primary_metric: goal, shortlisted, screened, exclusions, keep_current: keep } = results;
  const value = (n: number) => `${number.format(n)} ${UPGRADE_GOALS[goal].unit}`;
  const partial = shortlisted.length < results.feasible;
  const [expanded, setExpanded] = React.useState(false);
  const visible = expanded ? shortlisted : shortlisted.slice(0, 2);
  return (
    <div className="upgrade-ranking">
      {partial && <span>
        Quick search checked the two highest nominal gains out of {results.feasible} viable combinations.
        Run a full search to compare the rest.
      </span>}
      <strong>{keep ? "Keep the current build · $0"
        : partial ? "Best supported upgrade in quick search" : "Best supported upgrade"}</strong>
      <span>Current build · {value(results.baseline)}</span>
      {keep && <span>{!screened ? "There are no compatible packages for this setup."
        : exclusions.over_budget === screened ? "Every combination exceeds the budget."
          : partial ? "Neither checked combination showed a clear improvement."
            : "No affordable combination showed a clear improvement in the search."}</span>}
      {visible.map((row, i) => {
        const badge = formatAbUncertaintyVerdict({
          primary_metric: goal, metrics: { [goal]: row.metric }, verdict: row.metric.verdict, n: results.samples,
        });
        const changes = diffPrinterSpecs(row.spec, spec);
        const name = row.changes.join(" + ");
        return (
          <div className="upgrade-option" key={name}>
            <strong>{i + 1}. {name} · {usd.format(row.spend_usd)}</strong>
            <div><span className={`badge-pill ${badge?.tone}`}>{badge?.label}</span></div>
            <span>Predicted with upgrade · {value(row.metric.candidate_nominal!)}</span>
            <span>90% interval for upgrade minus current</span>
            <strong>{badge?.intervalText}</strong>
            {row.supported && <span>
              Conservative {goal === "combined_max_deflection_um" ? "reduction" : "gain"} · {value(row.conservative_gain)}
            </span>}
            <details>
              <summary>Review parts and changes</summary>
              <ul>
                {row.purchases.map((item, idx) => (
                  <li key={idx}>
                    <strong>{usd.format(item.cost_usd)}</strong>{" "}
                    {number.format(item.quantity)} {item.unit} · {prettifySolverText(item.name)}
                    <span>{prettifySolverText(item.specification)} · {item.sku} · {item.price_basis}</span>
                  </li>
                ))}
                {changes.map(change => (
                  <li key={change.path}>
                    <strong>{change.label}</strong>
                    <span>{change.fromText} → {change.toText}</span>
                  </li>
                ))}
              </ul>
            </details>
            {!keep && row.supported && (
              <button type="button" className="btn" onClick={() => onApply(row.spec, `Upgrade · ${name}`)}
                aria-label={`Apply ${name} to current build`}>
                Apply to current build
              </button>
            )}
          </div>
        );
      })}
      {shortlisted.length > 2 && (
        <button type="button" className="chip-btn" aria-expanded={expanded}
          onClick={() => setExpanded(!expanded)}>
          {expanded ? "Show top two" : `Show all ${shortlisted.length} results`}
        </button>
      )}
      {screened > 0 && <details>
        <summary>{screened} screened · {shortlisted.length} checked for uncertainty</summary>
        <p>{results.packages.join(" · ")}</p>
        <p>
          {exclusions.over_budget ?? 0} over budget · {exclusions.unpriced ?? 0} missing prices ·{" "}
          {(exclusions.incompatible ?? 0) + (exclusions.infeasible ?? 0)} failed checks ·{" "}
          {results.feasible} viable, including {results.nominal_gains} with nominal gains.
        </p>
      </details>}
      {shortlisted.length > 0 && <span>
        Each estimate uses {results.samples} paired samples with the current filament, nozzle position and mesh.
        Historical coverage varies by printer. Verify fit and prices before buying.
      </span>}
    </div>
  );
}

export function UpgradeOptimizer({ spec, inputs, enabled, progress, onApply }: BuildProps & {
  inputs: SimulationInputs; enabled: boolean; progress?: LocalJobProgress | null;
}) {
  const reason = spec.architecture !== "corexy" || spec.frame.profile !== "extrusion_2020"
    ? "Budget search currently covers CoreXY printers with 2020 frames."
    : Object.values(spec.subsystem_isolation ?? {}).some(Boolean)
      ? "Disable subsystem isolation to rank hardware upgrades."
      : !enabled ? "Run the current build in standard simulation view to compare upgrades." : null;
  const search = useUpgradeOptimizer(spec, inputs, !reason);
  const job = progress?.path === OPTIMIZE_UPGRADES ? progress : null;
  return (
    <section className="sub-block upgrade-optimizer" aria-label="Upgrade optimizer" tabIndex={-1}>
      <div className="sub-block-title">Upgrade optimizer</div>
      {reason ? <p className="gw-hint">{reason}</p> : <>
        <p className="gw-hint">
          Try compatible combinations of bracing, panels, X beam and gantry.
          Replacement prices include new parts and exclude resale credit and labor.
        </p>
        <label>
          Budget (USD)
          <input type="number" inputMode="decimal" min="0" step="0.01"
            value={search.budget} onChange={event => search.setBudget(event.target.value)} />
        </label>
        <label>
          Goal
          <select value={search.goal} onChange={event => search.setGoal(event.target.value as UpgradeGoal)}>
            {Object.entries(UPGRADE_GOALS).map(([id, goal]) => (
              <option key={id} value={id}>{goal.label}</option>
            ))}
          </select>
        </label>
        <label>
          Uncertainty checks
          <select value={search.quick ? "quick" : "full"}
            onChange={event => search.setQuick(event.target.value === "quick")}>
            <option value="full">Full · all viable combinations</option>
            <option value="quick">Quick · top two nominal gains</option>
          </select>
        </label>
        {!search.valid && <span role="alert">Enter a nonnegative budget in whole cents.</span>}
        <button type="button" className="btn" disabled={!search.valid}
          onClick={search.busy ? search.cancel : search.run}>
          {search.busy ? "Cancel search" : search.error ? "Retry" : "Find upgrades"}
        </button>
        <div role="status">
          {search.busy && (job && job.total > 0
            ? `${job.label} · ${Math.round(100 * job.step / job.total)}%` : "Checking combinations…")}
          {search.results && (search.results.keep_current
            ? "No upgrade recommended from the checked options." : "Ranked by conservative gain.")}
        </div>
        {search.error && <span role="alert">{prettifySolverText(search.error)}</span>}
        {search.results && <RankedUpgrades spec={spec} results={search.results} onApply={onApply} />}
      </>}
    </section>
  );
}

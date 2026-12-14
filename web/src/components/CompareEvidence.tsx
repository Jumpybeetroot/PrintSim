import React from "react";
import type { AbUncertaintyBadge } from "../utils/compareInsights";
import { prettifySolverText, prettifyUnits } from "../utils/displayText";
import type { WizardGoal } from "../utils/guidedDiagnostics";
import type { LocalJobProgress } from "../utils/localJobProgress";
import { PAIRED_METRICS, type usePairedComparison } from "../utils/pairedComparison";

export function CompareEvidence({ goal, study, verdict, ready, progress, conditionsOnly }: {
  goal: WizardGoal;
  study: ReturnType<typeof usePairedComparison>;
  verdict: AbUncertaintyBadge | null;
  ready: boolean;
  conditionsOnly: boolean;
  progress?: LocalJobProgress | null;
}) {
  const metric = PAIRED_METRICS[goal];
  if (conditionsOnly) {
    return <p className="compare-repeatability-note">
      Only simulation conditions changed. Edit the printer to compare two builds under the same conditions.
    </p>;
  }
  if (!metric) {
    return <p className="compare-repeatability-note">
      Paired uncertainty is unavailable for {goal === "flow" ? "flow" : "cost per Hz"}.
      Choose an acceleration, quality or stiffness goal to check a motion or deflection estimate.
    </p>;
  }
  if (!ready) {
    return <p className="compare-repeatability-note">
      Run the current build in the standard simulation view before checking uncertainty.
    </p>;
  }

  const { busy, measurement, error } = study;
  const path = busy === "measurement" ? "/api/next-measurement" : "/api/compare-ab";
  const pct = progress?.path === path && progress.total > 0
    ? Math.round(100 * progress.step / progress.total) : null;
  return (
    <div className="compare-evidence">
      <div aria-live="polite" aria-atomic="true">
        {verdict ? (
          <div className={`compare-uncertainty-callout tone-${verdict.tone}`} data-ab-uncertainty="present">
            <div className="compare-uncertainty-head">
              <strong>{metric.label}</strong>
              <span className={`badge-pill ${verdict.tone}`} data-ab-verdict={verdict.verdict}>
                {verdict.label}
              </span>
            </div>
            <div>{verdict.conditions}</div>
            {verdict.nominalText && <strong>{verdict.nominalText}</strong>}
            <div>Paired 90% prediction interval · current minus baseline</div>
            <strong className="compare-uncertainty-interval">{verdict.intervalText}</strong>
            <div className="compare-uncertainty-head">
              {verdict.winProbText}
              {verdict.sampleCount && <span>· {verdict.sampleCount} paired samples</span>}
            </div>
            <p className="compare-uncertainty-reason">{verdict.reason}</p>
            <p className="compare-uncertainty-reason">{verdict.caveat}</p>
          </div>
        ) : (
          <p className="compare-repeatability-note">
            The nominal change above excludes uncertainty.
            {goal === "quality" && " Check the lower X/Y frequency, which can differ from the limiting axis."}
            {goal === "stiffness" && " Check combined deflection, including gravity. Lower is better."}
          </p>
        )}
        {measurement === null && (
          <p className="hint-line">The model found no useful measurement for this choice.</p>
        )}
        {measurement && (
          <div className="compare-evidence-measurement">
            <div>Measure on the baseline · about {measurement.estimated_minutes} min</div>
            <strong>{measurement.label}</strong>
            <div>{prettifyUnits(measurement.how_to_measure)}</div>
            <div>
              Estimated chance of changing the preferred build{" "}
              {(100 * measurement.decision_flip_probability).toFixed(1)}%
            </div>
          </div>
        )}
      </div>
      {busy && <div role="status">
        {busy === "uncertainty" ? "Solving paired samples…" : "Ranking baseline measurements…"}
        {pct !== null && ` ${pct}%`}
      </div>}
      {error && <div role="alert" className="compare-evidence-error">{prettifySolverText(error)}</div>}
      {study.canRun && measurement === undefined && (
        <div className="compare-evidence-actions">
          <button type="button" className="btn" onClick={busy ? study.cancel : study.run}>
            {busy ? "Cancel" : error ? "Retry" : verdict ? "Find next measurement" : "Check uncertainty"}
          </button>
          {!busy && <span>
            {verdict ? "Rank baseline tests by expected benefit per effort."
              : `${metric.label} · both builds use the current filament, nozzle position and mesh.`}
          </span>}
        </div>
      )}
    </div>
  );
}

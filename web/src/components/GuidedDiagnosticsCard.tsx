import React, { useMemo, useState } from "react";
import {
  CatalogResponse,
  PrinterSpecData,
  SimulationResponse,
} from "../types";
import {
  applyGuidedFix,
  buildGuidedProblems,
  GuidedFixAction,
  GuidedProblem,
  GuidedProblemSeverity,
  WIZARD_GOAL_LABELS,
  WizardGoal,
} from "../utils/guidedDiagnostics";

export interface GuidedDiagnosticsCardProps {
  sim: SimulationResponse;
  catalog: CatalogResponse | null;
  goal: WizardGoal;
  onApplySpec?: (next: PrinterSpecData, changeLabel?: string) => void;
  onJumpToStep?: (stepIdx: number) => void;
  onInspectModalMode?: (modeIdx: number) => void;
  onInspectBedWarp?: () => void;
  onToggleToolheadPunchIn?: () => void;
}

function severityMeta(sev: GuidedProblemSeverity): {
  label: string;
  pillCls: string;
  rowCls: string;
} {
  if (sev === "critical") {
    return { label: "Critical", pillCls: "bad", rowCls: "sev-critical" };
  }
  if (sev === "high") {
    return { label: "Top Limit", pillCls: "warn", rowCls: "sev-high" };
  }
  return { label: "Moderate", pillCls: "", rowCls: "sev-moderate" };
}

export const GuidedDiagnosticsCard: React.FC<GuidedDiagnosticsCardProps> = ({
  sim,
  catalog,
  goal,
  onApplySpec,
  onJumpToStep,
  onInspectModalMode,
  onInspectBedWarp,
  onToggleToolheadPunchIn,
}) => {
  const [showAll, setShowAll] = useState(false);

  const problems = useMemo(
    () => buildGuidedProblems(sim, sim.spec, catalog, goal),
    [sim, catalog, goal]
  );

  const visibleProblems = showAll ? problems : problems.slice(0, 3);
  const hiddenCount = Math.max(0, problems.length - visibleProblems.length);
  const hasCritical = problems.some((p) => p.severity === "critical");
  const hasHigh = problems.some((p) => p.severity === "high");

  const handleApplyFix = (fix: GuidedFixAction) => {
    if (!onApplySpec) return;
    const next = applyGuidedFix(sim.spec, fix);
    onApplySpec(next, fix.changeLabel);
  };

  const handleInspect = (problem: GuidedProblem) => {
    const insp = problem.inspect;
    if (!insp) return;
    if (insp.kind === "modal_mode" && onInspectModalMode && insp.modeIdx != null) {
      onInspectModalMode(insp.modeIdx);
    } else if (insp.kind === "bed_warp" && onInspectBedWarp) {
      onInspectBedWarp();
    } else if (insp.kind === "toolhead_punch_in" && onToggleToolheadPunchIn) {
      onToggleToolheadPunchIn();
    }
  };

  return (
    <div className="section-card gw-diag-card">
      <div className="section-title gw-diag-header">
        <span className="gw-diag-title-group">
          <span>Top Problems &amp; How to Fix</span>
          {problems.length > 0 && (
            <span
              className={`badge-pill ${hasCritical ? "bad" : hasHigh ? "warn" : ""}`}
            >
              {problems.length}
            </span>
          )}
        </span>
        <span
          className="badge-pill info"
          title="Problems are automatically ranked for your selected goal in Step 1"
        >
          Goal: {WIZARD_GOAL_LABELS[goal]}
        </span>
      </div>

      {problems.length === 0 ? (
        <div className="gw-diag-clear">
          <strong>Looking strong</strong> — no major structural, belt, motor, or thermal
          bottlenecks detected for this setup.
        </div>
      ) : (
        <>
          <p className="gw-diag-intro">
            Automatically ranked from your live physics simulation. Click a fix to test it
            instantly (you can always Undo above).
          </p>

          <div className="gw-diag-list">
            {visibleProblems.map((prob, idx) => {
              const sev = severityMeta(prob.severity);
              const canInspect = Boolean(
                prob.inspect &&
                  ((prob.inspect.kind === "modal_mode" && onInspectModalMode) ||
                    (prob.inspect.kind === "bed_warp" && onInspectBedWarp) ||
                    (prob.inspect.kind === "toolhead_punch_in" && onToggleToolheadPunchIn))
              );
              return (
                <div
                  key={prob.id}
                  className={`gw-diag-row ${sev.rowCls}${idx === 0 ? " is-top" : ""}`}
                >
                  <div className="gw-diag-row-head">
                    <span className="gw-diag-row-title-wrap">
                      <span className={`badge-pill ${sev.pillCls}`}>{sev.label}</span>
                      <strong className="gw-diag-row-title">{prob.title}</strong>
                    </span>
                    <span className="gw-diag-metric">{prob.metric}</span>
                  </div>

                  <p className="gw-diag-why">{prob.why}</p>

                  {prob.fixes.length > 0 && onApplySpec && (
                    <div className="gw-diag-fixes">
                      {prob.fixes.map((fix, fIdx) => (
                        <button
                          key={fix.id}
                          type="button"
                          className={`gw-fix-btn${idx === 0 && fIdx === 0 ? " is-recommended" : ""}`}
                          title={fix.impactHint}
                          onClick={() => handleApplyFix(fix)}
                        >
                          <span className="gw-fix-btn-label">{fix.label}</span>
                          <span className="gw-fix-btn-hint">{fix.impactHint}</span>
                        </button>
                      ))}
                    </div>
                  )}

                  <div className="gw-diag-row-footer">
                    {onJumpToStep && (
                      <button
                        type="button"
                        className="chip-btn"
                        title={`Open Step ${prob.step + 1} in the left-hand wizard to customize manually`}
                        onClick={() => onJumpToStep(prob.step)}
                      >
                        {prob.stepLabel}
                      </button>
                    )}
                    {canInspect && prob.inspect && (
                      <button
                        type="button"
                        className="chip-btn"
                        title="Highlight this issue directly in the 3D viewport"
                        onClick={() => handleInspect(prob)}
                      >
                        {prob.inspect.label}
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          {(hiddenCount > 0 || showAll) && problems.length > 3 && (
            <div className="gw-diag-more-row">
              <button
                type="button"
                className="impact-mini-btn"
                onClick={() => setShowAll((v) => !v)}
              >
                {showAll ? "Show Top 3 Only" : `Show ${hiddenCount} More`}
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
};

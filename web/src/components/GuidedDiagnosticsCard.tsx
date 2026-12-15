import React, { useMemo, useState } from "react";
import {
  CatalogResponse,
  PrinterBOMResponse,
  ApplyPrinterSpec,
  SimulationResponse,
} from "../types";
import type { FixPreviewRunner } from "../utils/fixPreview";
import type { GuideTopic } from "../utils/studioGuide";
import { ProblemUpgradeChooser } from "./ProblemUpgradeChooser";
import { SkippedUpgrades, useUpgradePreferences } from "./SkippedUpgrades";
import { hasUpgradeSuggestion, remainingUpgradeProblems } from "../utils/skippedUpgrades";
import {
  buildGuidedGoalHeadline,
  buildGuidedProblems,
  GuidedProblem,
  GuidedProblemSeverity,
  WIZARD_GOAL_LABELS,
  WizardGoal,
} from "../utils/guidedDiagnostics";

export interface GuidedDiagnosticsCardProps {
  sim: SimulationResponse;
  catalog: CatalogResponse | null;
  goal: WizardGoal;
  /** Live BOM for the current spec (null while it is being rebuilt). */
  bom?: PrinterBOMResponse | null;
  baseline?: React.ComponentProps<typeof ProblemUpgradeChooser>["baseline"];
  /** Problem ID already featured in GuidedGoalHero above the fold, to avoid repeating it. */
  skipProblemId?: string | null;
  onApplySpec?: ApplyPrinterSpec;
  /** Simulate the option the user selects. */
  onPreviewSpec?: FixPreviewRunner;
  inputsCurrent?: boolean;
  onJumpToStep?: (stepIdx: number) => void;
  onInspectModalMode?: (modeIdx: number) => void;
  onInspectBedWarp?: () => void;
  onToggleToolheadPunchIn?: () => void;
}

export interface GuidedGoalHeroProps {
  sim: SimulationResponse;
  catalog: CatalogResponse | null;
  goal: WizardGoal;
  bom?: PrinterBOMResponse | null;
  baseline?: React.ComponentProps<typeof ProblemUpgradeChooser>["baseline"];
  canUndo?: boolean;
  onUndo?: () => void;
  onApplySpec?: ApplyPrinterSpec;
  onPreviewSpec?: FixPreviewRunner;
  inputsCurrent?: boolean;
  onJumpToStep?: (stepIdx: number) => void;
  onInspectModalMode?: (modeIdx: number) => void;
  onInspectBedWarp?: () => void;
  onToggleToolheadPunchIn?: () => void;
  onOpenCompareDrawer?: () => void;
  onOpenGuide?: (topic: GuideTopic) => void;
  onOpenGoalTool?: (link: "flex" | "bom") => void;
}

const guideForGoal: Record<WizardGoal, GuideTopic> = {
  accel: "acceleration",
  quality: "vibration",
  stiffness: "flex",
  flow: "flow",
  budget: "budget",
};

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

export const GuidedGoalHero: React.FC<GuidedGoalHeroProps> = ({
  sim,
  catalog,
  goal,
  bom = null,
  baseline,
  canUndo = false,
  onUndo,
  onApplySpec,
  onPreviewSpec,
  inputsCurrent = true,
  onJumpToStep,
  onInspectModalMode,
  onInspectBedWarp,
  onToggleToolheadPunchIn,
  onOpenCompareDrawer,
  onOpenGuide,
  onOpenGoalTool,
}) => {
  const { skipped, targets } = useUpgradePreferences();
  const headline = useMemo(
    () => buildGuidedGoalHeadline(sim, sim.spec, catalog, goal, bom, skipped, targets),
    [sim, catalog, goal, bom, skipped, targets]
  );

  if (!headline) return null;

  const { topProblem, topFixProblem } = headline;
  const goalTool = goal === "stiffness" ? "flex" : goal === "budget" ? "bom" : null;
  const inspectTarget = topProblem?.inspect ?? topFixProblem?.inspect;
  const canInspect = Boolean(
    inspectTarget &&
      ((inspectTarget.kind === "modal_mode" && onInspectModalMode && inspectTarget.modeIdx != null) ||
        (inspectTarget.kind === "bed_warp" && onInspectBedWarp) ||
        (inspectTarget.kind === "toolhead_punch_in" && onToggleToolheadPunchIn))
  );

  const handleInspect = () => {
    if (!inspectTarget) return;
    if (inspectTarget.kind === "modal_mode" && onInspectModalMode && inspectTarget.modeIdx != null) {
      onInspectModalMode(inspectTarget.modeIdx);
    } else if (inspectTarget.kind === "bed_warp" && onInspectBedWarp) {
      onInspectBedWarp();
    } else if (inspectTarget.kind === "toolhead_punch_in" && onToggleToolheadPunchIn) {
      onToggleToolheadPunchIn();
    }
  };

  const handleScrollToMetrics = () => {
    const el = document.getElementById("guided-kpi-overview");
    el?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const stepTarget = topProblem ?? topFixProblem;
  if (!inputsCurrent) {
    return <div className="section-card gw-goal-hero" role="status">
      Waiting for a current simulation to check your limits.
    </div>;
  }

  return (
    <div className="section-card gw-goal-hero" data-guided-goal={goal} data-upgrade-region>
      <div className="section-title gw-diag-header">
        <span className="gw-diag-title-group">
          <span className="badge-pill info">Goal: {headline.goalLabel}</span>
          <span className={`badge-pill ${headline.limiterTone === "info" ? "" : headline.limiterTone}`}>
            {headline.limiterTag}
          </span>
        </span>
        {canUndo && onUndo && (
          <button
            type="button"
            className="chip-btn"
            onClick={onUndo}
            title="Undo the last printer change"
          >
            ↶ Undo
          </button>
        )}
      </div>

      <div className="gw-goal-reason" role="status" aria-atomic="true">
        <h3 className="gw-goal-headline" tabIndex={-1}>{headline.limiterHeadline}</h3>
        <p className="gw-goal-detail">{headline.limiterDetail}</p>
        {headline.targetCheck && (
          <strong className="gw-target-verdict">{headline.targetCheck.text}</strong>
        )}
        {headline.nextCheck && <p className="gw-goal-detail">{headline.nextCheck}</p>}
      </div>

      <div className="gw-goal-actions">
        {onOpenGuide && (
          <button type="button" className="chip-btn" aria-haspopup="dialog"
            onClick={() => onOpenGuide(guideForGoal[goal])}>
            {topProblem?.severity === "critical" ? "Explain goal" : "Explain result"}
          </button>
        )}
        {onJumpToStep && (
          <button type="button" className="chip-btn" onClick={() => onJumpToStep(0)}>
            Edit goal
          </button>
        )}
        {goalTool && onOpenGoalTool && topProblem?.severity !== "critical" ? (
          <button type="button" className="chip-btn" onClick={() => onOpenGoalTool(goalTool)}>
            {goalTool === "flex" ? "View flex" : "Bill of materials"}
          </button>
        ) : canInspect && inspectTarget ? (
          <button
            type="button"
            className="chip-btn"
            onClick={handleInspect}
            title="Inspect this limit in the 3D view"
          >
            {inspectTarget.kind === "modal_mode" ? "View vibration"
              : inspectTarget.kind === "bed_warp" ? "View bed warp" : "Inspect toolhead"}
          </button>
        ) : (
          <button
            type="button"
            className="chip-btn"
            onClick={handleScrollToMetrics}
            title="Jump to the full metric breakdown below"
          >
            View metrics
          </button>
        )}
        {onOpenCompareDrawer && (
          <button
            type="button"
            className="chip-btn"
            onClick={onOpenCompareDrawer}
            title="Compare the applied build with the reference you set"
          >
            Compare with baseline
          </button>
        )}
        {stepTarget && onJumpToStep && (
          <button
            type="button"
            className="chip-btn"
            onClick={() => onJumpToStep(stepTarget.step)}
            title="Review these machine settings"
          >
            {stepTarget.stepLabel}
          </button>
        )}
      </div>
      {topFixProblem && onApplySpec && (
        <ProblemUpgradeChooser
          key={topFixProblem.id} problem={topFixProblem} sim={sim} spec={sim.spec} bom={bom} goal={goal} catalog={catalog}
          baseline={baseline}
          optional={headline.targetCheck?.meets === true}
          inputsCurrent={inputsCurrent} onApplySpec={onApplySpec} onPreviewSpec={onPreviewSpec}
        />
      )}
      {skipped.length > 0 && !topFixProblem && <p className="gw-goal-detail">No more upgrade suggestions for this goal.</p>}
      <SkippedUpgrades />
    </div>
  );
};

export const GuidedDiagnosticsCard: React.FC<GuidedDiagnosticsCardProps> = ({
  sim,
  catalog,
  goal,
  bom = null,
  baseline,
  skipProblemId = null,
  onApplySpec,
  onPreviewSpec,
  inputsCurrent = true,
  onJumpToStep,
  onInspectModalMode,
  onInspectBedWarp,
  onToggleToolheadPunchIn,
}) => {
  const [showAll, setShowAll] = useState(false);
  const { skipped } = useUpgradePreferences();

  const allProblems = useMemo(
    () => buildGuidedProblems(sim, sim.spec, catalog, goal),
    [sim, catalog, goal]
  );
  const problems = useMemo(
    () => remainingUpgradeProblems(allProblems, skipped).filter((p) => p.id !== skipProblemId),
    [allProblems, skipProblemId, skipped]
  );

  const visibleProblems = showAll ? problems : problems.slice(0, 3);
  const hiddenCount = Math.max(0, problems.length - visibleProblems.length);
  const hasCritical = problems.some((p) => p.severity === "critical");
  const hasHigh = problems.some((p) => p.severity === "high");

  if ((skipProblemId || allProblems.length) && problems.length === 0) return null;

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
    <div className="section-card gw-diag-card" data-upgrade-region>
      <div className="section-title gw-diag-header">
        <span className="gw-diag-title-group">
          <span>{skipProblemId ? "More Bottlenecks & Fixes" : "Top Problems & How to Fix"}</span>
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
          title="Problems are ranked for the goal you chose in Setup"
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

                  {hasUpgradeSuggestion(prob) && onApplySpec && (
                    <ProblemUpgradeChooser
                      problem={prob} sim={sim} spec={sim.spec} bom={bom} goal={goal}
                      baseline={baseline}
                      catalog={catalog} inputsCurrent={inputsCurrent}
                      onApplySpec={onApplySpec} onPreviewSpec={onPreviewSpec}
                    />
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

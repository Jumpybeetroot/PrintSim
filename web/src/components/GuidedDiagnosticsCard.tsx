import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  CatalogResponse,
  PrinterBOMResponse,
  PrinterSpecData,
  SimulationResponse,
} from "../types";
import {
  FixPreviewResult,
  FixPreviewRunner,
  summarizeFixPreview,
  guidedGoalReading,
  previewCostChange,
} from "../utils/fixPreview";
import { diffPrinterSpecs } from "../utils/specDiff";
import { buildCostUsd, formatUsd } from "../utils/simMetrics";
import {
  applyGuidedFix,
  buildGuidedGoalHeadline,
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
  /** Live BOM for the current spec (null while it is being rebuilt). */
  bom?: PrinterBOMResponse | null;
  /** Problem ID already featured in GuidedGoalHero above the fold, to avoid repeating it. */
  skipProblemId?: string | null;
  onApplySpec?: (next: PrinterSpecData, changeLabel?: string) => void;
  /** Background what-if simulate; when given, each visible fix shows its real simulated result. */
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
  canUndo?: boolean;
  onUndo?: () => void;
  onApplySpec?: (next: PrinterSpecData, changeLabel?: string) => void;
  onPreviewSpec?: FixPreviewRunner;
  inputsCurrent?: boolean;
  onJumpToStep?: (stepIdx: number) => void;
  onInspectModalMode?: (modeIdx: number) => void;
  onInspectBedWarp?: () => void;
  onToggleToolheadPunchIn?: () => void;
  onOpenCompareDrawer?: () => void;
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

type FixPreviewState =
  | { status: "pending" }
  | { status: "done"; result: FixPreviewResult }
  | { status: "unchanged" }
  | { status: "unavailable" };

/**
 * Runs every visible fix through the engine in the background, one at a time, after the live
 * simulation settles. Results belong to one live `sim`: a new sim clears them, and any real
 * edit aborts the runs in flight (App's runSimulate), so previews never delay the user.
 */
function useFixPreviews(
  sim: SimulationResponse,
  fixes: GuidedFixAction[],
  runPreview: FixPreviewRunner | undefined,
  spec = sim.spec
): Record<string, FixPreviewState> {
  const [states, setStates] = useState<Record<string, FixPreviewState>>({});
  const cacheRef = useRef<{
    sim: SimulationResponse | null;
    spec: PrinterSpecData | null;
    runner?: FixPreviewRunner;
    done: Map<string, FixPreviewState>;
  }>({
    sim: null,
    spec: null,
    done: new Map(),
  });
  const fixKey = fixes.map((f) => f.id).join("|");

  useEffect(() => {
    if (!runPreview) return;
    if (cacheRef.current.sim !== sim || cacheRef.current.spec !== spec || cacheRef.current.runner !== runPreview) {
      cacheRef.current = { sim, spec, runner: runPreview, done: new Map() };
      setStates({});
    }
    const cache = cacheRef.current.done;
    const todo = fixes.filter((f) => !cache.has(f.id));
    if (todo.length === 0) return;

    const ctl = new AbortController();
    const timer = window.setTimeout(async () => {
      setStates((prev) => {
        const next = { ...prev };
        for (const f of todo) next[f.id] = { status: "pending" };
        return next;
      });
      const baseJson = JSON.stringify(spec);
      for (const fix of todo) {
        if (ctl.signal.aborted) return;
        const candidate = applyGuidedFix(spec, fix);
        let state: FixPreviewState;
        if (JSON.stringify(candidate) === baseJson) {
          state = { status: "unchanged" };
        } else {
          const result = await runPreview(candidate, ctl.signal);
          if (ctl.signal.aborted) return;
          state = result ? { status: "done", result } : { status: "unavailable" };
        }
        if (state.status !== "unavailable") cache.set(fix.id, state);
        setStates((prev) => ({ ...prev, [fix.id]: state }));
      }
    }, 400);
    return () => {
      window.clearTimeout(timer);
      ctl.abort();
      // Drop "pending" marks for runs that will not finish; finished ones stay cached.
      setStates((prev) => {
        const next: Record<string, FixPreviewState> = {};
        for (const [id, st] of Object.entries(prev)) if (st.status !== "pending") next[id] = st;
        return next;
      });
    };
    // Fix closures are derived from the active spec and catalog; use their IDs for list identity.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sim, spec, fixKey, runPreview]);

  return cacheRef.current.sim === sim && cacheRef.current.spec === spec && cacheRef.current.runner === runPreview ? states : {};
}

const FixPreviewLine: React.FC<{
  state: FixPreviewState | undefined;
  sim: SimulationResponse;
  bom: PrinterBOMResponse | null;
  goal: WizardGoal;
}> = ({ state, sim, bom, goal }) => {
  if (!state) return null;
  if (state.status === "pending" || state.status === "unavailable") {
    return (
      <span className="gw-fix-preview">
        <span className="gw-fix-preview-pending">{state.status === "pending" ? "Simulating result…" : "Simulation unavailable"}</span>
      </span>
    );
  }
  if (state.status === "unchanged") {
    return (
      <span className="gw-fix-preview">
        <span className="gw-fix-delta">Already applied</span>
      </span>
    );
  }
  const summary = summarizeFixPreview(sim, bom, state.result, goal);
  return (
    <span className="gw-fix-preview" title="Simulated result if you apply this fix">
      {summary.noChange ? (
        <span className="gw-fix-delta">No measurable change</span>
      ) : (
        summary.chips.map((c) => (
          <span key={c.key} className={`gw-fix-delta ${c.tone}`}>
            {c.text}
          </span>
        ))
      )}
    </span>
  );
};

interface UpgradeChoiceProps {
  fix: GuidedFixAction;
  inputsCurrent: boolean;
  sim: SimulationResponse;
  spec: PrinterSpecData;
  catalog: CatalogResponse | null;
  bom: PrinterBOMResponse | null;
  goal: WizardGoal;
  onApplySpec: NonNullable<GuidedGoalHeroProps["onApplySpec"]>;
}

function IncompletePrice({ label, result }: { label: string; result: FixPreviewResult }) {
  if (buildCostUsd(result.sim, result.bom) != null) return null;
  const subtotal = result.bom?.known_subtotal_usd ?? result.sim.bom_known_subtotal_usd;
  const unpriced = result.bom?.unpriced_items ?? result.sim.bom_unpriced_items;
  return (
    <p className="gw-goal-detail">
      {label} total unknown{(subtotal != null) && ` · Known subtotal ${formatUsd(subtotal, 2)}`}
      {unpriced && unpriced.length > 0 && ` · Missing prices for ${unpriced.join(", ")}`}
    </p>
  );
}

function UpgradeChoice({
  fix, sim, spec, catalog, bom, goal, inputsCurrent, onApplySpec, state, featured = false,
}: UpgradeChoiceProps & { state?: FixPreviewState; featured?: boolean }) {
  const [expanded, setExpanded] = useState(false);
  const detailId = React.useId();
  const changes = useMemo(
    () => expanded ? diffPrinterSpecs(applyGuidedFix(spec, fix), spec, catalog) : [],
    [expanded, spec, fix, catalog]
  );
  const preview = inputsCurrent && state?.status === "done" ? state.result : null;
  const current = guidedGoalReading(sim, bom, goal);
  let predicted = "Unavailable";
  if (preview) predicted = guidedGoalReading(preview.sim, preview.bom, goal).text;
  else if (inputsCurrent && state?.status === "pending") predicted = "Calculating…";
  else if (inputsCurrent && state?.status === "unchanged") predicted = current.text;
  return (
    <div className={featured ? "gw-upgrade featured" : "gw-upgrade"}>
      <strong className="gw-upgrade-title">{fix.label}</strong>
      {featured ? (
        <>
          <span className="gw-reading-label">{current.label}</span>
          <div className="gw-projection">
            <div><span>Current</span><strong>{current.text}</strong></div>
            <span aria-hidden="true">→</span>
            <div><span>Predicted</span><strong>{predicted}</strong></div>
          </div>
          {preview && <strong className="gw-upgrade-cost">{previewCostChange(sim, bom, preview)}</strong>}
        </>
      ) : (
        inputsCurrent && <FixPreviewLine state={state} sim={sim} bom={bom} goal={goal} />
      )}
      <button type="button" className={featured && !expanded ? "btn primary" : "btn"}
        aria-expanded={expanded} aria-controls={detailId} aria-label={`${expanded ? "Close preview" : "Preview upgrade"}: ${fix.label}`}
        onClick={() => setExpanded(!expanded)}>
        {expanded ? "Close preview" : "Preview upgrade"}
      </button>
      <div id={detailId} hidden={!expanded}>
        {expanded && (
          <div className="gw-upgrade-detail">
            <p className="gw-goal-detail">{fix.impactHint}</p>
            {changes.length > 0 ? (
              <dl className="gw-upgrade-changes">
                {changes.map(change => (
                  <div key={change.path}>
                    <dt>{change.label}</dt>
                    <dd>{change.fromText} → {change.toText}</dd>
                  </div>
                ))}
              </dl>
            ) : <span>Already applied</span>}
            {featured && inputsCurrent && <FixPreviewLine state={state} sim={sim} bom={bom} goal={goal} />}
            <IncompletePrice label="Current" result={{ sim, bom }} />
            {preview && <IncompletePrice label="Predicted" result={preview} />}
            {!inputsCurrent && <p className="gw-goal-detail">Applying requires a completed simulation of the current build.</p>}
            <button type="button" className="btn primary" disabled={!inputsCurrent || changes.length === 0}
              aria-label={`Apply to build: ${fix.label}`}
              onClick={() => {
                onApplySpec(applyGuidedFix(spec, fix), fix.changeLabel);
                setExpanded(false);
              }}>
              Apply to build
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

export function FeaturedUpgrade({ onPreviewSpec, ...props }: UpgradeChoiceProps & { onPreviewSpec?: FixPreviewRunner }) {
  const states = useFixPreviews(props.sim, [props.fix], props.inputsCurrent ? onPreviewSpec : undefined, props.spec);
  const state = states[props.fix.id] ?? (onPreviewSpec ? { status: "pending" } : undefined);
  return <UpgradeChoice key={props.fix.id} {...props} state={state} featured />;
}

export const GuidedGoalHero: React.FC<GuidedGoalHeroProps> = ({
  sim,
  catalog,
  goal,
  bom = null,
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
}) => {
  const headline = useMemo(
    () => buildGuidedGoalHeadline(sim, sim.spec, catalog, goal, bom),
    [sim, catalog, goal, bom]
  );

  if (!headline) return null;

  const { topProblem, topFixProblem, topFix } = headline;
  const inspectTarget = topFixProblem?.inspect ?? topProblem?.inspect;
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

  const stepTarget = topFixProblem ?? topProblem;
  const reason = (
    <div className="gw-goal-reason">
      <h3 className="gw-goal-headline">{headline.limiterHeadline}</h3>
      <p className="gw-goal-detail">{headline.limiterDetail}</p>
    </div>
  );
  const critical = topProblem?.severity === "critical";

  return (
    <div className="section-card gw-goal-hero" data-guided-goal={goal}>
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

      {critical && reason}
      {topFix && onApplySpec && (
        <FeaturedUpgrade
          fix={topFix} sim={sim} spec={sim.spec} bom={bom} goal={goal} catalog={catalog}
          inputsCurrent={inputsCurrent} onApplySpec={onApplySpec} onPreviewSpec={onPreviewSpec}
        />
      )}
      {!critical && reason}

      <div className="gw-goal-actions">
        {canInspect && inspectTarget ? (
          <button
            type="button"
            className="chip-btn"
            onClick={handleInspect}
            title="Inspect the physical evidence for this limit in the 3D viewport"
          >
            Evidence: {inspectTarget.label}
          </button>
        ) : (
          <button
            type="button"
            className="chip-btn"
            onClick={handleScrollToMetrics}
            title="Jump to the full metric breakdown below"
          >
            Evidence: Metrics ↓
          </button>
        )}
        {onOpenCompareDrawer && (
          <button
            type="button"
            className="chip-btn"
            onClick={onOpenCompareDrawer}
            title="Open the Trade-Study Compare drawer to inspect deltas and PSD spectra"
          >
            Compare with baseline
          </button>
        )}
        {stepTarget && onJumpToStep && (
          <button
            type="button"
            className="chip-btn"
            onClick={() => onJumpToStep(stepTarget.step)}
            title={`Open Step ${stepTarget.step + 1} in the left wizard`}
          >
            {stepTarget.stepLabel}
          </button>
        )}
      </div>
    </div>
  );
};

export const GuidedDiagnosticsCard: React.FC<GuidedDiagnosticsCardProps> = ({
  sim,
  catalog,
  goal,
  bom = null,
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

  const allProblems = useMemo(
    () => buildGuidedProblems(sim, sim.spec, catalog, goal),
    [sim, catalog, goal]
  );
  const problems = useMemo(
    () => (skipProblemId ? allProblems.filter((p) => p.id !== skipProblemId) : allProblems),
    [allProblems, skipProblemId]
  );

  const visibleProblems = showAll ? problems : problems.slice(0, 3);
  const hiddenCount = Math.max(0, problems.length - visibleProblems.length);
  const hasCritical = problems.some((p) => p.severity === "critical");
  const hasHigh = problems.some((p) => p.severity === "high");

  const fixPreviews = useFixPreviews(sim, visibleProblems.flatMap(p => p.fixes), inputsCurrent ? onPreviewSpec : undefined);

  if (skipProblemId && problems.length === 0) return null;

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
                      {prob.fixes.map(fix => (
                        <UpgradeChoice key={fix.id} fix={fix} sim={sim} spec={sim.spec}
                          bom={bom} goal={goal} catalog={catalog} state={fixPreviews[fix.id]}
                          inputsCurrent={inputsCurrent} onApplySpec={onApplySpec} />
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

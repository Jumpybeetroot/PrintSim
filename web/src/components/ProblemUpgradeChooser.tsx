import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import type { ApplyPrinterSpec, CatalogResponse, PrinterBOMResponse, PrinterSpecData, SimulationResponse } from "../types";
import { printUpgradePayoff, upgradePrintBuild } from "../utils/upgradePrint";
import { PrintUpgradePayoffCard } from "./PrintUpgradePayoffCard";
import { applyGuidedFix, type GuidedProblem, type WizardGoal } from "../utils/guidedDiagnostics";
import {
  guidedGoalDelta, guidedGoalReading, previewCostChange, secondaryUpgradeReadings, upgradePreviewGoal,
  type FixPreviewResult, type FixPreviewRunner,
} from "../utils/fixPreview";
import { buildCostUsd, formatUsd } from "../utils/simMetrics";
import { budgetFeedback, budgetLimitCents, performanceTarget, targetMargin, type UpgradeTarget } from "../utils/upgradeTargets";
import { diffPrinterSpecs } from "../utils/specDiff";
import { UpgradeComparison, type ComparisonBaseline } from "./UpgradeComparison";
import { createUpgradePrintSession, startUpgradePrintSession, type UpgradePrintSession } from "./UpgradePrintComparison";
import { useUpgradePrintSource, type UpgradePrintSource } from "./UpgradePrintSource";
import {
  createUpgradeListView, UpgradeOptionsDialog, visibleUpgradeOptions, type UpgradeListView, type UpgradeOptionRow,
} from "./UpgradeOptionsDialog";
import { useUpgradePreferences } from "./SkippedUpgrades";

const chooserLabels: Record<GuidedProblem["category"], string> = {
  belt: "Upgrade gantry + belts",
  bed: "Upgrade the bed",
  bracket: "Upgrade mounts and brackets",
  collision: "Resolve the collision",
  frame: "Upgrade the frame",
  motor: "Tune the drive system",
  thermal: "Upgrade the thermal system",
  toolhead: "Upgrade the toolhead",
};

interface ChooserProps {
  optional?: boolean;
  problem: GuidedProblem;
  sim: SimulationResponse;
  spec: PrinterSpecData;
  catalog: CatalogResponse | null;
  bom: PrinterBOMResponse | null;
  baseline?: ComparisonBaseline | null;
  goal: WizardGoal;
  inputsCurrent: boolean;
  onPreviewSpec?: FixPreviewRunner;
  onApplySpec: ApplyPrinterSpec;
}

interface Selection {
  source: PrinterSpecData;
  sourceSim: SimulationResponse;
  sourceCatalog: CatalogResponse | null;
  problemId: string;
  fixId: string;
  candidate: PrinterSpecData;
}

interface CompletedPreview {
  selection: Selection;
  runner: FixPreviewRunner;
  result: FixPreviewResult | null;
}

interface CandidateRow extends UpgradeOptionRow {
  candidate: PrinterSpecData;
}

interface ComparisonBatch {
  open: boolean;
  reviewing: boolean;
  printSession: UpgradePrintSession;
  view: UpgradeListView;
  spec: PrinterSpecData;
  sim: SimulationResponse;
  catalog: CatalogResponse | null;
  problemId: string;
  metricGoal: WizardGoal;
  runner: FixPreviewRunner;
  rows: CandidateRow[];
}

export function reviewableOptionIds(
  rows: UpgradeOptionRow[], current: FixPreviewResult, goal: WizardGoal, view: UpgradeListView,
  maxAddedCostCents: number | null = null, rankedIds?: string[]
) {
  const ready = visibleUpgradeOptions(rows, current, goal, view.sort, view.improvementsOnly, maxAddedCostCents)
    .filter((row) => row.status === "ready" && row.result)
    .map((row) => row.id);
  return rankedIds ? rankedIds.filter((id) => ready.includes(id)) : ready;
}

function useComparisonQueue(batch: ComparisonBatch | null, setBatch: React.Dispatch<React.SetStateAction<ComparisonBatch | null>>) {
  // One simulation at a time, including while the builder reads a finished preview.
  const next = batch?.rows.find((row) => row.status === "running") ?? batch?.rows.find((row) => row.status === "queued");
  const runner = batch?.runner;
  const id = next?.id;
  const candidate = next?.candidate;
  useEffect(() => {
    if (!runner || !id || !candidate) return;
    const controller = new AbortController();
    const update = (status: UpgradeOptionRow["status"], result?: FixPreviewResult) => {
      if (controller.signal.aborted) return;
      setBatch((prev) => prev && prev.runner === runner ? {
        ...prev,
        rows: prev.rows.map((row) => row.id === id && row.candidate === candidate ? { ...row, status, result } : row),
      } : prev);
    };
    update("running");
    void runner(candidate, controller.signal, "hardware").then(
      (result) => result ? update("ready", result) : update("failed"),
      () => update("failed"),
    );
    return () => controller.abort();
  }, [id, candidate, runner, setBatch]);
}

function IncompletePrice({ label, sim, bom }: { label: string } & FixPreviewResult) {
  if (buildCostUsd(sim, bom) != null) return null;
  const subtotal = bom?.known_subtotal_usd ?? sim.bom_known_subtotal_usd;
  const unpriced = bom?.unpriced_items ?? sim.bom_unpriced_items;
  return (
    <p className="gw-goal-detail">
      {label} total unknown{subtotal != null && ` · Known subtotal ${formatUsd(subtotal, 2)}`}
      {unpriced?.length ? ` · Missing prices for ${unpriced.join(", ")}` : ""}
    </p>
  );
}

export function SingleUpgradePreview({ sim, bom, goal, preview, failed, target, maxAddedCostCents }: FixPreviewResult & {
  goal: WizardGoal;
  preview?: FixPreviewResult | null;
  failed: boolean;
  target?: UpgradeTarget | null;
  maxAddedCostCents?: number | null;
}) {
  const current = guidedGoalReading(sim, bom, goal);
  const prediction = preview ? guidedGoalReading(preview.sim, preview.bom, goal).text : failed ? "Unavailable" : "Calculating…";
  const change = preview && guidedGoalDelta({ sim, bom }, preview, goal);
  const secondary = preview ? secondaryUpgradeReadings({ sim, bom }, preview, goal) : [];
  const budget = preview && maxAddedCostCents != null
    ? budgetFeedback(buildCostUsd(sim, bom), buildCostUsd(preview.sim, preview.bom), maxAddedCostCents) : null;
  return (
    <>
      <span className="gw-reading-label">{current.label}</span>
      <div className="gw-projection" aria-live="polite">
        <div><span>Current</span><strong>{current.text}</strong></div>
        <span aria-hidden="true">→</span>
        <div><span>Predicted</span><strong>{prediction}</strong></div>
      </div>
      {target && <div className="gw-compare-reference">
        <strong>{target.goal === "flow" ? "Flow target" : "Acceleration target"} · {target.text}</strong>
        <span>Current · {targetMargin(sim, target).text}</span>
        {preview && <span>Predicted · {targetMargin(preview.sim, target).text}</span>}
      </div>}
      {preview && (
        <>
          <div className="gw-preview-change">
            {change && change.text !== "Unknown" && <span className={`gw-fix-delta ${change.tone}`}>{change.text}</span>}
            <strong className="gw-upgrade-cost">
              {budget === "Price unknown" ? budget : previewCostChange(sim, bom, preview)}
              {budget && budget !== "Price unknown" && ` · ${budget}`}
            </strong>
          </div>
          {secondary.length > 0 && <dl className="gw-preview-effects">
            {secondary.map((reading) => <div key={reading.goal}>
              <dt>{reading.label}</dt>
              <dd>{reading.before} <span aria-hidden="true">→</span><span className="sr-only">to</span>{" "}
                <strong className={reading.worse ? "worse" : "better"}>{reading.after}</strong></dd>
            </div>)}
          </dl>}
          <IncompletePrice label="Current" sim={sim} bom={bom} />
          <IncompletePrice label="Predicted" {...preview} />
        </>
      )}
    </>
  );
}

export function ProblemUpgradeChooser({
  problem, sim, spec, catalog, bom, baseline, goal, inputsCurrent, onPreviewSpec, onApplySpec, optional = false,
}: ChooserProps) {
  const selectId = useId();
  const { setSkipped, targets, setTargets } = useUpgradePreferences();
  const { source, studioSource, selectSource } = useUpgradePrintSource();
  const activePrint = source.kind === "file" && source.file ? source : studioSource;
  const selectRef = useRef<HTMLSelectElement>(null);
  const previousRef = useRef<HTMLButtonElement>(null);
  const nextRef = useRef<HTMLButtonElement>(null);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [completed, setCompleted] = useState<CompletedPreview | null>(null);
  const [pin, setPin] = useState<CompletedPreview | null>(null);
  const [batch, setBatch] = useState<ComparisonBatch | null>(null);
  const hotendSuggestion = ["hotend_flow_limit", "hotend_target_unreachable", "hotend_temperature_rating"].includes(problem.id);
  const canCompareAll = hotendSuggestion || problem.category === "belt";
  const target = canCompareAll ? performanceTarget(targets, hotendSuggestion) : null;
  const maxAddedCostCents = canCompareAll ? budgetLimitCents(targets) : null;
  const metricGoal = upgradePreviewGoal(hotendSuggestion ? "hotend" : problem.category, goal);
  const currentBatch = inputsCurrent && batch?.spec === spec && batch.sim === sim &&
    batch.catalog === catalog && batch.problemId === problem.id && batch.metricGoal === metricGoal && batch.runner === onPreviewSpec &&
    batch.rows.length === problem.fixes.length && batch.rows.every((row, i) => row.id === problem.fixes[i].id) ? batch : null;
  const comparing = Boolean(currentBatch?.open);
  useComparisonQueue(currentBatch && (comparing || currentBatch.reviewing) ? currentBatch : null, setBatch);
  useEffect(() => {
    if (batch && !currentBatch) setBatch(null);
  }, [batch, currentBatch]);
  const currentFix = (entry?: Selection | null) => {
    if (!inputsCurrent || entry?.source !== spec || entry.sourceSim !== sim || entry.sourceCatalog !== catalog || entry.problemId !== problem.id) return;
    return problem.fixes.find((item) => item.id === entry.fixId);
  };
  const fix = currentFix(selection);
  const active = fix ? selection : null;
  const pinnedFix = currentFix(pin?.selection);
  const pinned = pinnedFix && pin?.result && pin.runner === onPreviewSpec ? pin : null;
  const pinnedAlreadyApplied = useMemo(() => Boolean(pinned && !diffPrinterSpecs(pinned.selection.candidate, spec, catalog).length),
    [pinned, spec, catalog]);
  useEffect(() => {
    if (selection && !fix) {
      setSelection(null);
      setCompleted(null);
    }
    if (pin && (!pinnedFix || problem.fixes.length < 2)) setPin(null);
  }, [selection, fix, pin, pinnedFix, problem.fixes.length]);
  const changes = useMemo(
    () => active ? diffPrinterSpecs(active.candidate, spec, catalog) : [],
    [active, spec, catalog]
  );
  const hasChanges = changes.length > 0;
  const outcome = completed && completed.selection === active && completed.runner === onPreviewSpec ? completed : null;

  useEffect(() => {
    if (!active || !hasChanges || !onPreviewSpec || comparing || outcome) return;
    const controller = new AbortController();
    const finish = (result: FixPreviewResult | null) => {
      if (!controller.signal.aborted) setCompleted({ selection: active, runner: onPreviewSpec, result });
    };
    void onPreviewSpec(active.candidate, controller.signal).then(finish, () => finish(null));
    return () => controller.abort();
  }, [active, hasChanges, onPreviewSpec, comparing, outcome]);

  const preview = outcome?.result;
  const failed = !onPreviewSpec || (outcome !== null && !preview);
  const comparisonLabel = hotendSuggestion ? "Compare all hotends" : spec.architecture === "corexy"
    ? "Compare all gantry and belt upgrades" : "Compare all belt upgrades";
  const openComparison = (print?: UpgradePrintSource) => {
    if (!inputsCurrent || !onPreviewSpec) return;
    const rows = problem.fixes.map((item): CandidateRow => {
      const previous = [outcome, pinned].find((entry) => entry?.selection.fixId === item.id && entry.result);
      const cached = currentBatch?.rows.find((row) => row.id === item.id);
      if (cached && (cached.result || !previous)) return cached;
      const candidate = previous?.selection.candidate ??
        (active?.fixId === item.id ? active.candidate : applyGuidedFix(spec, item));
      const result = previous?.result ??
        (diffPrinterSpecs(candidate, spec, catalog).length === 0 ? { sim, bom } : undefined);
      return {
        id: item.id, label: item.label, candidate, result, status: result ? "ready" : "queued",
        note: hotendSuggestion ? item.mountNote ?? "Mount details unavailable" : item.impactHint,
      };
    });
    const view = currentBatch?.view ?? createUpgradeListView();
    const reviewing = !print && Boolean(currentBatch?.reviewing);
    const printSession = currentBatch?.printSession ?? createUpgradePrintSession();
    if (print) {
      if (source !== print) selectSource(print);
      startUpgradePrintSession(printSession, print);
    }
    setBatch({
      open: true, reviewing,
      printSession,
      view: { ...view, focusId: reviewing ? active?.fixId ?? pinned?.selection.fixId ?? view.focusId : null },
      spec, sim, catalog, problemId: problem.id, metricGoal, runner: onPreviewSpec, rows,
    });
  };
  const reviewIds = currentBatch ? reviewableOptionIds(currentBatch.rows, { sim, bom }, metricGoal, currentBatch.view,
    maxAddedCostCents, currentBatch.reviewing && !currentBatch.open ? currentBatch.view.printReviewIds : undefined) : [];
  const reviewIndex = currentBatch?.reviewing && !pinned && active ? reviewIds.indexOf(active.fixId) : -1;
  const reviewOption = (id: string, pinnedId?: string) => {
    if (!currentBatch || !reviewIds.includes(id) || (pinnedId && (pinnedId === id || !reviewIds.includes(pinnedId)))) return;
    const cachedPreview = (fixId: string): CompletedPreview | null => {
      const row = currentBatch.rows.find((item) => item.id === fixId);
      if (!row?.result) return null;
      return {
        selection: { source: spec, sourceSim: sim, sourceCatalog: catalog, problemId: problem.id, fixId, candidate: row.candidate },
        runner: currentBatch.runner, result: row.result,
      };
    };
    const chosen = cachedPreview(id);
    const other = pinnedId ? cachedPreview(pinnedId) : null;
    if (!chosen || (pinnedId && !other)) return;
    setPin(other);
    setSelection(chosen.selection);
    setCompleted(chosen);
    setBatch((prev) => prev && { ...prev, open: false, reviewing: true, view: { ...prev.view, focusId: id } });
    if (currentBatch.open) requestAnimationFrame(() => selectRef.current?.focus());
  };
  const stepReview = (offset: number) => {
    const index = reviewIndex + offset;
    reviewOption(reviewIds[index]);
    // When the pressed control becomes disabled, retain keyboard focus in the navigation.
    if (index === 0 || index === reviewIds.length - 1) {
      requestAnimationFrame(() => (index === 0 ? nextRef : previousRef).current?.focus());
    }
  };

  const goalMet = optional || (problem.severity !== "critical" && target && targetMargin(sim, target).meets);
  const label = goalMet ? "Optional comparisons" : hotendSuggestion ? "Upgrade the hotend" : problem.category === "belt" && spec.architecture !== "corexy"
    ? "Tune the belt drive" : chooserLabels[problem.category];
  const skip = (button: HTMLButtonElement, option?: typeof fix) => {
    const region = button.closest("[data-upgrade-region]");
    const pane = region?.closest("aside, [role='dialog']");
    const lastPrintOption = option && currentBatch?.open && currentBatch.rows.length === 1;
    const entry = { problemId: problem.id, fixId: option?.id, label: option?.label ?? label };
    setSkipped((list) => list.some((item) => item.problemId === entry.problemId && item.fixId === entry.fixId)
      ? list : [...list, entry]);
    if (!option || option.id === fix?.id) {
      setSelection(null);
      setCompleted(null);
    }
    if (!option || pinnedFix?.id === option.id) setPin(null);
    if (option && currentBatch && currentBatch.rows.length > 1) {
      const neighbors = reviewIds.filter((id) => id !== option.id);
      const index = Math.max(0, Math.min(reviewIds.indexOf(option.id), neighbors.length - 1));
      setBatch((prev) => prev && prev.printSession === currentBatch.printSession ? {
        ...prev, rows: prev.rows.filter((row) => row.id !== option.id), open: prev.open || prev.reviewing, reviewing: false,
        view: { ...prev.view, focusId: neighbors[index] ?? null,
          comparedIds: prev.view.comparedIds.filter((id) => id !== option.id) },
      } : prev);
      if (currentBatch.open || currentBatch.reviewing) return;
    }
    requestAnimationFrame(() => {
      // The section itself can disappear when its final option is skipped.
      const localRegion = region?.isConnected ? region : null;
      const restore = lastPrintOption ? localRegion?.querySelector<HTMLElement>(".gw-skipped summary")
        ?? pane?.querySelector<HTMLElement>(".gw-skipped summary") : null;
      const next = restore ?? selectRef.current ?? localRegion?.querySelector<HTMLElement>(".gw-upgrade select, .gw-skipped summary");
      next?.focus();
    });
  };
  function payoffFor(choice: Selection) {
    const run = currentBatch?.printSession.run;
    if (!run || run.source !== source) return;
    const row = currentBatch.rows.find((item) => item.id === choice.fixId && item.candidate === choice.candidate);
    if (!row?.result) return;
    const cost = buildCostUsd(sim, bom);
    return printUpgradePayoff(run, source, upgradePrintBuild("current", "Current build", { sim, bom }, cost),
      upgradePrintBuild(row.id, row.label, row.result, cost));
  }
  const selectedPayoff = active && payoffFor(active);
  const apply = (choice: Selection, changeLabel: string) => {
    onApplySpec(choice.candidate, changeLabel, payoffFor(choice));
    setBatch(null);
    setSelection(null);
    setCompleted(null);
    setPin(null);
  };

  return (
    <div className="gw-upgrade">
      <div className="gw-upgrade-heading">
        {problem.fixes.length ? <label htmlFor={selectId} className="gw-upgrade-title">{label}</label>
          : <strong className="gw-upgrade-title">{label}</strong>}
        <button type="button" className="chip-btn" disabled={!inputsCurrent} aria-label={`Skip suggestion: ${label}`}
          onClick={(event) => skip(event.currentTarget)}>Skip suggestion</button>
      </div>
      {problem.fixes.length > 0 ? <div className="gw-upgrade-picker">
        <select
          id={selectId}
          ref={selectRef}
          value={active?.fixId ?? ""}
          disabled={!inputsCurrent}
          onChange={(event) => {
            const chosen = problem.fixes.find((item) => item.id === event.target.value);
            setBatch((prev) => prev && { ...prev, reviewing: false, view: { ...prev.view, focusId: null } });
            const cached = currentBatch?.rows.find((row) => row.id === chosen?.id && row.status === "ready");
            const choice = chosen ? {
              source: spec, sourceSim: sim, sourceCatalog: catalog, problemId: problem.id, fixId: chosen.id,
              candidate: cached?.candidate ?? applyGuidedFix(spec, chosen),
            } : null;
            setSelection(choice);
            setCompleted(choice && cached?.result && currentBatch ? {
              selection: choice, runner: currentBatch.runner, result: cached.result,
            } : null);
          }}
        >
          <option value="">{pinned ? "Choose another upgrade…" : goalMet ? "Compare alternatives…" : "Choose an upgrade…"}</option>
          {problem.fixes.map((item) => <option key={item.id} value={item.id} disabled={item.id === pinned?.selection.fixId}>
            {item.label}
          </option>)}
        </select>
        {canCompareAll && (
          <button type="button" className="btn" aria-label={currentBatch?.reviewing ? "Back to comparison" : comparisonLabel} aria-haspopup="dialog" disabled={!inputsCurrent || !onPreviewSpec}
            onClick={() => openComparison()}>{currentBatch?.reviewing ? "Back to comparison" : "Compare all"}</button>
        )}
        {canCompareAll && activePrint && (
          <button type="button" className="btn" aria-haspopup="dialog" disabled={!inputsCurrent || !onPreviewSpec}
            aria-label={`Compare on this print: ${label}`}
            onClick={() => openComparison(activePrint)}>Compare on this print</button>
        )}
      </div> : <p className="gw-goal-detail">{problem.noUpgradeReason}</p>}

      {currentBatch?.open && (
        <UpgradeOptionsDialog
          title={hotendSuggestion ? "Compare hotends" : spec.architecture === "corexy" ? "Compare gantry and belt upgrades" : "Compare belt upgrades"}
          hotends={hotendSuggestion} current={{ sim, bom }} metricGoal={metricGoal} rows={currentBatch.rows} view={currentBatch.view}
          targets={targets} onTargetsChange={setTargets}
          printSession={currentBatch.printSession}
          onViewChange={(view) => setBatch((prev) => prev && { ...prev, view })}
          onClose={() => {
            setBatch((prev) => prev && { ...prev, open: false });
            const row = currentBatch.rows.find((item) => item.candidate === active?.candidate && item.status === "ready");
            if (active && row?.result) setCompleted({ selection: active, runner: currentBatch.runner, result: row.result });
          }}
          onChoose={(id) => reviewOption(id)}
          onSkip={(id, button) => {
            const option = problem.fixes.find((item) => item.id === id);
            if (option) skip(button, option);
          }}
          onCompare={(first, second) => reviewOption(second, first)}
          onRetry={(id) => setBatch((prev) => prev && { ...prev, rows: prev.rows.map((row) =>
            row.id === id && row.status === "failed" ? { ...row, status: "queued" } : row) })}
        />
      )}
      {reviewIndex >= 0 && !comparing && (
        <nav className="gw-upgrade-actions" aria-label="Review comparison options">
          <button type="button" className="btn" ref={previousRef} disabled={reviewIndex === 0}
            onClick={() => stepReview(-1)}>Previous</button>
          <span className="gw-goal-detail" role="status">
            <span className="sr-only">{fix?.label}, </span>{reviewIndex + 1} of {reviewIds.length} ready
          </span>
          <button type="button" className="btn" ref={nextRef} disabled={reviewIndex === reviewIds.length - 1}
            onClick={() => stepReview(1)}>Next</button>
        </nav>
      )}

      {pinned && pinnedFix && (
        <>
          <UpgradeComparison baseline={baseline} current={{ sim, bom }} goal={metricGoal} failed={failed}
            target={target} maxAddedCostCents={maxAddedCostCents}
            pinned={{ label: pinnedFix.label, result: pinned.result, alreadyApplied: pinnedAlreadyApplied,
              onApply: () => apply(pinned.selection, pinnedFix.changeLabel),
              onSkip: (button) => skip(button, pinnedFix) }}
            selected={active && fix
              ? { label: fix.label, result: hasChanges ? preview : { sim, bom }, alreadyApplied: !hasChanges,
                onApply: () => apply(active, fix.changeLabel),
                onSkip: (button) => skip(button, fix) } : null}
            onUnpin={() => {
              setPin(null);
              selectRef.current?.focus();
            }}
          />
          <IncompletePrice label="Current" sim={sim} bom={bom} />
          {pinned.result && <IncompletePrice label={pinnedFix.label} {...pinned.result} />}
          {preview && fix && <IncompletePrice label={fix.label} {...preview} />}
        </>
      )}
      {active && fix && (
        <div className="gw-upgrade-detail">
          {!pinned && selectedPayoff && <PrintUpgradePayoffCard payoff={selectedPayoff} />}
          {hasChanges && !pinned && <SingleUpgradePreview sim={sim} bom={bom} goal={metricGoal} preview={preview}
            failed={failed} target={target} maxAddedCostCents={maxAddedCostCents} />}
          <p className="gw-goal-detail">{fix.impactHint}</p>
          {hasChanges ? (
            <>
              <details>
                <summary>{changes.length} {changes.length === 1 ? "setting" : "settings"} will change</summary>
                <dl className="gw-upgrade-changes">
                  {changes.map((change) => (
                    <div key={change.path}>
                      <dt>{change.label}</dt>
                      <dd>{change.fromText} → {change.toText}</dd>
                    </div>
                  ))}
                </dl>
              </details>
              {failed && onPreviewSpec && (
                <button type="button" className="btn" onClick={() => setSelection({ ...active })}>Retry preview</button>
              )}
              {!pinned && (
                <div className="gw-upgrade-actions">
                  <button type="button" className="btn primary" disabled={!preview}
                    aria-label={`Apply to build: ${fix.label}`} onClick={() => apply(active, fix.changeLabel)}>
                    Apply to build
                  </button>
                  {problem.fixes.length > 1 && (
                    <button type="button" className="btn" disabled={!preview}
                      title="Pin this upgrade and choose another to compare"
                      onClick={() => {
                        setPin(outcome);
                        setSelection(null);
                        setCompleted(null);
                        selectRef.current?.focus();
                      }}>Compare upgrades</button>
                  )}
                </div>
              )}
            </>
          ) : <p className="gw-goal-detail">Already applied</p>}
          {!pinned && (
            <button type="button" className="chip-btn" aria-label={`Skip option: ${fix.label}`}
              onClick={(event) => skip(event.currentTarget, fix)}>Skip this option</button>
          )}
        </div>
      )}
    </div>
  );
}

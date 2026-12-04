import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import type { CatalogResponse, PrinterBOMResponse, PrinterSpecData, SimulationResponse } from "../types";
import { applyGuidedFix, buildUpgradePairOptions, type GuidedProblem, type WizardGoal } from "../utils/guidedDiagnostics";
import {
  guidedGoalReading, previewCostChange, summarizeFixPreview,
  type FixPreviewResult, type FixPreviewRunner,
} from "../utils/fixPreview";
import { buildCostUsd, formatUsd } from "../utils/simMetrics";
import { diffPrinterSpecs } from "../utils/specDiff";
import { UpgradeComparison, type ComparisonBaseline } from "./UpgradeComparison";
import { UpgradeOptionsDialog, type UpgradeOptionRow } from "./UpgradeOptionsDialog";
import { PairedUpgradeDialog } from "./PairedUpgradeDialog";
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
  problem: GuidedProblem;
  sim: SimulationResponse;
  spec: PrinterSpecData;
  catalog: CatalogResponse | null;
  bom: PrinterBOMResponse | null;
  baseline?: ComparisonBaseline | null;
  goal: WizardGoal;
  inputsCurrent: boolean;
  onPreviewSpec?: FixPreviewRunner;
  onApplySpec: (next: PrinterSpecData, label: string) => void;
}

interface Selection {
  source: PrinterSpecData;
  sourceSim: SimulationResponse;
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
  spec: PrinterSpecData;
  sim: SimulationResponse;
  catalog: CatalogResponse | null;
  problemId: string;
  goal: WizardGoal;
  runner: FixPreviewRunner;
  rows: CandidateRow[];
}

function CompareAllPreviews({ batch, bom, hotends, paused, onPreviewTogether, onClose, onChoose }: {
  batch: ComparisonBatch;
  bom: PrinterBOMResponse | null;
  hotends: boolean;
  paused: boolean;
  onPreviewTogether?: () => void;
  onClose: (rows: CandidateRow[]) => void;
  onChoose: (row: CandidateRow, result: FixPreviewResult) => void;
}) {
  const [rows, setRows] = useState(batch.rows);
  // Finish the running option before starting another, even if an earlier row is retried.
  const next = rows.find((row) => row.status === "running") ?? rows.find((row) => row.status === "queued");
  const id = next?.id;
  const candidate = next?.candidate;
  useEffect(() => {
    if (!id || !candidate || paused) return;
    const controller = new AbortController();
    const update = (status: UpgradeOptionRow["status"], result?: FixPreviewResult) => {
      if (controller.signal.aborted) return;
      setRows((list) => list.map((row) => row.id === id ? { ...row, status, result } : row));
    };
    update("running");
    void batch.runner(candidate, controller.signal).then(
      (result) => result ? update("ready", result) : update("failed"),
      () => update("failed"),
    );
    return () => controller.abort();
  }, [id, candidate, batch.runner, paused]);

  const title = hotends ? "Compare hotends" : batch.spec.architecture === "corexy"
    ? "Compare gantry and belt upgrades" : "Compare belt upgrades";
  return (
    <UpgradeOptionsDialog title={title} hotends={hotends} current={{ sim: batch.sim, bom }} goal={batch.goal}
      rows={rows} onClose={() => onClose(rows)} onPreviewTogether={onPreviewTogether}
      onChoose={(choiceId) => {
        const row = rows.find((item) => item.id === choiceId);
        if (row?.status === "ready" && row.result) {
          onClose(rows);
          onChoose(row, row.result);
        }
      }}
      onRetry={(retryId) => setRows((list) => list.map((row) =>
        row.id === retryId && row.status === "failed" ? { ...row, status: "queued" } : row))}
    />
  );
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

function SingleUpgradePreview({ sim, bom, goal, preview, failed }: FixPreviewResult & {
  goal: WizardGoal;
  preview?: FixPreviewResult | null;
  failed: boolean;
}) {
  const current = guidedGoalReading(sim, bom, goal);
  const prediction = preview ? guidedGoalReading(preview.sim, preview.bom, goal).text : failed ? "Unavailable" : "Calculating…";
  return (
    <>
      <span className="gw-reading-label">{current.label}</span>
      <div className="gw-projection" aria-live="polite">
        <div><span>Current</span><strong>{current.text}</strong></div>
        <span aria-hidden="true">→</span>
        <div><span>Predicted</span><strong>{prediction}</strong></div>
      </div>
      {preview && (
        <>
          <strong className="gw-upgrade-cost">{previewCostChange(sim, bom, preview)}</strong>
          <div className="gw-fix-preview">
            {summarizeFixPreview(sim, bom, preview, goal).chips.filter((chip) => chip.key !== "cost").map((chip) => (
              <span key={chip.key} className={`gw-fix-delta ${chip.tone}`}>{chip.text}</span>
            ))}
          </div>
          <IncompletePrice label="Current" sim={sim} bom={bom} />
          <IncompletePrice label="Predicted" {...preview} />
        </>
      )}
    </>
  );
}

export function ProblemUpgradeChooser({
  problem, sim, spec, catalog, bom, baseline, goal, inputsCurrent, onPreviewSpec, onApplySpec,
}: ChooserProps) {
  const selectId = useId();
  const { skipped, setSkipped } = useUpgradePreferences();
  const selectRef = useRef<HTMLSelectElement>(null);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [completed, setCompleted] = useState<CompletedPreview | null>(null);
  const [pin, setPin] = useState<CompletedPreview | null>(null);
  const [batch, setBatch] = useState<ComparisonBatch | null>(null);
  const hotendSuggestion = problem.id === "hotend_flow_limit" || problem.id === "hotend_target_unreachable";
  const canCompareAll = hotendSuggestion || problem.category === "belt";
  const pairOptions = useMemo(() => {
    if (!canCompareAll || !inputsCurrent || !onPreviewSpec) return null;
    const choices = buildUpgradePairOptions(sim, spec, catalog, skipped);
    if (!choices.gantries.length || !choices.hotends.length) return null;
    return { ...choices, runner: onPreviewSpec, goal, problemId: problem.id };
  }, [canCompareAll, inputsCurrent, onPreviewSpec, sim, spec, catalog, skipped, goal, problem.id]);
  const [pair, setPair] = useState<{ source: NonNullable<typeof pairOptions>; initialId?: string } | null>(null);
  const currentPair = pair && pair.source === pairOptions ? pair : null;
  useEffect(() => {
    if (pair && !currentPair) setPair(null);
  }, [pair, currentPair]);
  const currentBatch = inputsCurrent && batch?.spec === spec && batch.sim === sim &&
    batch.catalog === catalog && batch.problemId === problem.id && batch.goal === goal && batch.runner === onPreviewSpec &&
    batch.rows.length === problem.fixes.length && batch.rows.every((row, i) => row.id === problem.fixes[i].id) ? batch : null;
  const comparing = Boolean(currentBatch?.open);
  useEffect(() => {
    if (batch && !currentBatch) setBatch(null);
  }, [batch, currentBatch]);
  const currentFix = (entry?: Selection | null) => {
    if (!inputsCurrent || entry?.source !== spec || entry.sourceSim !== sim || entry.problemId !== problem.id) return;
    return problem.fixes.find((item) => item.id === entry.fixId);
  };
  const fix = currentFix(selection);
  const active = fix ? selection : null;
  const pinnedFix = currentFix(pin?.selection);
  const pinned = pinnedFix && pin?.result && pin.runner === onPreviewSpec ? pin : null;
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
    if (!active || !hasChanges || !onPreviewSpec || comparing || currentPair || outcome) return;
    const controller = new AbortController();
    const finish = (result: FixPreviewResult | null) => {
      if (!controller.signal.aborted) setCompleted({ selection: active, runner: onPreviewSpec, result });
    };
    void onPreviewSpec(active.candidate, controller.signal).then(finish, () => finish(null));
    return () => controller.abort();
  }, [active, hasChanges, onPreviewSpec, comparing, currentPair, outcome]);

  const preview = outcome?.result;
  const failed = !onPreviewSpec || (outcome !== null && !preview);
  const openPair = pairOptions ? () => setPair({ source: pairOptions, initialId: fix?.id }) : undefined;
  const canPairSelection = fix && pairOptions &&
    (hotendSuggestion ? pairOptions.hotends : pairOptions.gantries).some((item) => item.id === fix.id);
  const comparisonLabel = hotendSuggestion ? "Compare all hotends" : spec.architecture === "corexy"
    ? "Compare all gantry and belt upgrades" : "Compare all belt upgrades";
  const openComparison = () => {
    if (!inputsCurrent || !onPreviewSpec) return;
    const rows = problem.fixes.map((item): CandidateRow => {
      const previous = [outcome, pinned].find((entry) => entry?.selection.fixId === item.id && entry.result);
      const cached = currentBatch?.rows.find((row) => row.id === item.id && row.status === "ready");
      const candidate = previous?.selection.candidate ?? cached?.candidate ??
        (active?.fixId === item.id ? active.candidate : applyGuidedFix(spec, item));
      const result = previous?.result ?? cached?.result ??
        (diffPrinterSpecs(candidate, spec, catalog).length === 0 ? { sim, bom } : undefined);
      return {
        id: item.id, label: item.label, candidate, result, status: result ? "ready" : "queued",
        note: hotendSuggestion ? item.mountNote ?? "Mount details unavailable" : item.impactHint,
      };
    });
    setBatch({ open: true, spec, sim, catalog, problemId: problem.id, goal, runner: onPreviewSpec, rows });
  };
  const label = hotendSuggestion ? "Upgrade the hotend" : problem.category === "belt" && spec.architecture !== "corexy"
    ? "Tune the belt drive" : chooserLabels[problem.category];
  const skip = (button: HTMLButtonElement, option?: typeof fix) => {
    const region = button.closest("[data-upgrade-region]");
    const entry = { problemId: problem.id, fixId: option?.id, label: option?.label ?? label };
    setSkipped((list) => list.some((item) => item.problemId === entry.problemId && item.fixId === entry.fixId)
      ? list : [...list, entry]);
    if (!option || option.id === fix?.id) {
      setSelection(null);
      setCompleted(null);
    }
    if (!option || pinnedFix?.id === option.id) setPin(null);
    requestAnimationFrame(() => {
      const next = selectRef.current ?? region?.querySelector<HTMLElement>(".gw-upgrade select, .gw-skipped summary");
      next?.focus();
    });
  };
  const apply = (candidate: PrinterSpecData, changeLabel: string) => {
    onApplySpec(candidate, changeLabel);
    setSelection(null);
    setCompleted(null);
    setPin(null);
    setPair(null);
    setBatch(null);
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
            const cached = currentBatch?.rows.find((row) => row.id === chosen?.id && row.status === "ready");
            const choice = chosen ? {
              source: spec, sourceSim: sim, problemId: problem.id, fixId: chosen.id,
              candidate: cached?.candidate ?? applyGuidedFix(spec, chosen),
            } : null;
            setSelection(choice);
            setCompleted(choice && cached?.result && currentBatch ? {
              selection: choice, runner: currentBatch.runner, result: cached.result,
            } : null);
          }}
        >
          <option value="">{pinned ? "Choose another upgrade…" : "Choose an upgrade…"}</option>
          {problem.fixes.map((item) => <option key={item.id} value={item.id} disabled={item.id === pinned?.selection.fixId}>
            {item.label}
          </option>)}
        </select>
        {canCompareAll && (
          <button type="button" className="btn" aria-label={comparisonLabel} aria-haspopup="dialog" disabled={!inputsCurrent || !onPreviewSpec}
            onClick={openComparison}>Compare all</button>
        )}
      </div> : <p className="gw-goal-detail">{problem.noUpgradeReason}</p>}

      {currentBatch?.open && (
        <CompareAllPreviews batch={currentBatch} bom={bom} hotends={hotendSuggestion}
          paused={Boolean(currentPair)} onPreviewTogether={openPair}
          onClose={(rows) => {
            setBatch({ ...currentBatch, open: false, rows });
            const reviewed = rows.find((row) => row.candidate === active?.candidate && row.status === "ready");
            if (active && reviewed?.result) {
              setCompleted({ selection: active, runner: currentBatch.runner, result: reviewed.result });
            }
          }}
          onChoose={(row, result) => {
            const choice = { source: spec, sourceSim: sim, problemId: problem.id, fixId: row.id, candidate: row.candidate };
            setSelection(choice);
            setCompleted({ selection: choice, runner: currentBatch.runner, result });
            setPin(null);
            requestAnimationFrame(() => selectRef.current?.focus());
          }}
        />
      )}

      {currentPair && (
        <PairedUpgradeDialog spec={spec} current={{ sim, bom }} goal={currentPair.source.goal}
          gantries={currentPair.source.gantries} hotends={currentPair.source.hotends} initialId={currentPair.initialId}
          runner={currentPair.source.runner} onClose={() => setPair(null)} onApply={apply} />
      )}

      {pinned && pinnedFix && (
        <>
          <UpgradeComparison baseline={baseline} current={{ sim, bom }} goal={goal} failed={failed}
            pinned={{ label: pinnedFix.label, result: pinned.result, onApply: () => apply(pinned.selection.candidate, pinnedFix.changeLabel),
              onSkip: (button) => skip(button, pinnedFix) }}
            selected={active && fix && hasChanges
              ? { label: fix.label, result: preview, onApply: () => apply(active.candidate, fix.changeLabel),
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
          <p className="gw-goal-detail">{fix.impactHint}</p>
          {hasChanges ? (
            <>
              {!pinned && <SingleUpgradePreview sim={sim} bom={bom} goal={goal} preview={preview} failed={failed} />}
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
                    aria-label={`Apply to build: ${fix.label}`} onClick={() => apply(active.candidate, fix.changeLabel)}>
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
                  {canPairSelection && <button type="button" className="btn" aria-haspopup="dialog"
                    aria-label="Preview gantry and hotend together" onClick={openPair}>Preview together…</button>}
                </div>
              )}
            </>
          ) : <p className="gw-goal-detail">Already applied</p>}
          {(!pinned || !hasChanges) && (
            <button type="button" className="chip-btn" aria-label={`Skip option: ${fix.label}`}
              onClick={(event) => skip(event.currentTarget, fix)}>Skip this option</button>
          )}
        </div>
      )}
    </div>
  );
}

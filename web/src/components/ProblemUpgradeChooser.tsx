import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import type { CatalogResponse, PrinterBOMResponse, PrinterSpecData, SimulationResponse } from "../types";
import { applyGuidedFix, type GuidedProblem, type WizardGoal } from "../utils/guidedDiagnostics";
import {
  guidedGoalReading, previewCostChange, summarizeFixPreview,
  type FixPreviewResult, type FixPreviewRunner,
} from "../utils/fixPreview";
import { buildCostUsd, formatUsd } from "../utils/simMetrics";
import { diffPrinterSpecs } from "../utils/specDiff";
import { UpgradeComparison, type ComparisonBaseline } from "./UpgradeComparison";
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
  const { setSkipped } = useUpgradePreferences();
  const selectRef = useRef<HTMLSelectElement>(null);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [completed, setCompleted] = useState<CompletedPreview | null>(null);
  const [pin, setPin] = useState<CompletedPreview | null>(null);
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

  useEffect(() => {
    if (!active || !hasChanges || !onPreviewSpec) return;
    const controller = new AbortController();
    const finish = (result: FixPreviewResult | null) => {
      if (!controller.signal.aborted) setCompleted({ selection: active, runner: onPreviewSpec, result });
    };
    void onPreviewSpec(active.candidate, controller.signal).then(finish, () => finish(null));
    return () => controller.abort();
  }, [active, hasChanges, onPreviewSpec]);

  const outcome = completed && completed.selection === active && completed.runner === onPreviewSpec ? completed : null;
  const preview = outcome?.result;
  const failed = !onPreviewSpec || (outcome !== null && !preview);
  const hotendSuggestion = problem.id === "hotend_flow_limit" || problem.id === "hotend_target_unreachable";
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
  const apply = (choice: Selection, changeLabel: string) => {
    onApplySpec(choice.candidate, changeLabel);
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
      {problem.fixes.length > 0 ? <select
        id={selectId}
        ref={selectRef}
        value={active?.fixId ?? ""}
        disabled={!inputsCurrent}
        onChange={(event) => {
          const chosen = problem.fixes.find((item) => item.id === event.target.value);
          setCompleted(null);
          setSelection(chosen ? {
            source: spec, sourceSim: sim, problemId: problem.id, fixId: chosen.id, candidate: applyGuidedFix(spec, chosen),
          } : null);
        }}
      >
        <option value="">{pinned ? "Choose another upgrade…" : "Choose an upgrade…"}</option>
        {problem.fixes.map((item) => <option key={item.id} value={item.id} disabled={item.id === pinned?.selection.fixId}>
          {item.label}
        </option>)}
      </select> : <p className="gw-goal-detail">{problem.noUpgradeReason}</p>}

      {pinned && pinnedFix && (
        <>
          <UpgradeComparison baseline={baseline} current={{ sim, bom }} goal={goal} failed={failed}
            pinned={{ label: pinnedFix.label, result: pinned.result, onApply: () => apply(pinned.selection, pinnedFix.changeLabel),
              onSkip: (button) => skip(button, pinnedFix) }}
            selected={active && fix && hasChanges
              ? { label: fix.label, result: preview, onApply: () => apply(active, fix.changeLabel),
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
          {(!pinned || !hasChanges) && (
            <button type="button" className="chip-btn" aria-label={`Skip option: ${fix.label}`}
              onClick={(event) => skip(event.currentTarget, fix)}>Skip this option</button>
          )}
        </div>
      )}
    </div>
  );
}

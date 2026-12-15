import React, { useEffect, useReducer, useState } from "react";
import { GCODE_FILE_TYPES } from "../utils/gcodeInput";
import { UpgradePrintRun, type ComparePrint, type UpgradePrintBuild } from "../utils/upgradePrintRun";
import { UpgradePrintResults, type PrintResultActions } from "./UpgradePrintResults";
import { useUpgradePrintSource, type UpgradePrintSource } from "./UpgradePrintSource";
import { printSourceName } from "../utils/upgradePrint";
import "../styles/upgrade-print.css";

export type { UpgradePrintBuild, UpgradePrintResult } from "../utils/upgradePrintRun";
export { UpgradePrintResults } from "./UpgradePrintResults";

export interface UpgradePrintSession {
  open: boolean;
  run: UpgradePrintRun | null;
}

export function createUpgradePrintSession(): UpgradePrintSession {
  return { open: false, run: null };
}

export function startUpgradePrintSession(session: UpgradePrintSession, source: UpgradePrintSource) {
  session.open = true;
  if (session.run?.source !== source) {
    session.run?.pause();
    session.run = new UpgradePrintRun(source);
  }
  return session;
}

export function UpgradePrintComparison({ builds, comparePrint, session, hotends, actions, pendingCount = 0, unavailableCount = 0 }: {
  builds: UpgradePrintBuild[];
  comparePrint: ComparePrint;
  session?: UpgradePrintSession;
  hotends?: boolean;
  actions?: PrintResultActions;
  pendingCount?: number;
  unavailableCount?: number;
}) {
  const [localSession] = useState(createUpgradePrintSession);
  const view = session ?? localSession;
  const { source, studioSource, selectSource } = useUpgradePrintSource();
  const [, redraw] = useReducer((revision: number) => revision + 1, 0);
  const run = view.run?.source === source ? view.run : null;
  const open = view.open;

  useEffect(() => () => run?.pause(), [run, open]);
  useEffect(() => {
    if (open) run?.sync(builds, comparePrint, redraw);
  });

  const state = run?.snapshot(builds);
  const result = state?.result;
  const remaining = pendingCount + (state?.pendingCount ?? 0);
  const unavailable = unavailableCount + (state?.failedCount ?? 0);
  const name = printSourceName(source);

  function changeSource(next: UpgradePrintSource) {
    view.run?.pause();
    view.run = null;
    selectSource(next);
    redraw();
  }

  function compare() {
    if (run) run.retry();
    else startUpgradePrintSession(view, source);
    redraw();
  }

  return (
    <details className="gw-print-comparison" open={open} onToggle={(event) => {
      if (view.open !== event.currentTarget.open) {
        view.open = event.currentTarget.open;
        redraw();
      }
    }}>
      <summary>Compare on a print</summary>
      <div className="gw-print-controls">
        <label>Print source
          <select value={source.kind} onChange={(event) => {
            if (event.target.value === "studio" && studioSource) changeSource(studioSource);
            else if (event.target.value === "file") changeSource({ kind: "file", file: null });
            else changeSource({ kind: "benchmark" });
          }}>
            {studioSource && <option value="studio">Current Studio G-code</option>}
            <option value="benchmark">Built-in benchmark</option>
            <option value="file">My G-code file</option>
          </select>
        </label>
        {source.kind === "file" && <label className="gw-print-file">G-code file
          <span className="gw-print-file-name">{source.file?.name ?? "Choose file…"}</span>
          <input className="sr-only" type="file" aria-label="G-code file" accept={GCODE_FILE_TYPES}
            onChange={(event) => changeSource({ kind: "file", file: event.target.files?.[0] ?? null })} />
        </label>}
        {(!run || state?.error) && <button className="btn primary" type="button"
          disabled={!builds.length || (source.kind === "file" && !source.file) || state?.running}
          onClick={compare}>{state?.error ? "Retry print comparison" : "Compare print"}</button>}
      </div>
      <p className="gw-print-method">{source.kind === "benchmark"
        ? "40 × 40 × 20 mm cube · 240 mm/s walls · 340 mm/s infill"
        : "Plain-text G-code · up to 8 MiB and 100,000 modeled moves"}</p>
      <div role="status" className="gw-print-status">
        {!builds.length ? "The current build needs confirmed motion and flow limits." :
          run && !result && !state?.error ? "Estimating the current build…" :
          result && remaining > 0 ? "More upgrade estimates are on the way…" : null}
        {unavailable > 0 && <span>{unavailable} {unavailable === 1 ? "option has" : "options have"} no confirmed print estimate.</span>}
        {result && <span className="sr-only">{result.results.length} {result.results.length === 1 ? "build estimated" : "builds estimated"}.</span>}
      </div>
      {state?.error && <p role="alert" className="gw-print-warning">{state.error}</p>}
      {result && <UpgradePrintResults builds={builds} result={result} name={name} hotends={hotends} actions={actions}
        pendingCount={remaining} unavailableCount={unavailable} />}
    </details>
  );
}

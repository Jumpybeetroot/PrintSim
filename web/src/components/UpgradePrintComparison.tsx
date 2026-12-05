import React, { useEffect, useRef, useState } from "react";
import { formatAddedCost } from "../utils/fixPreview";
import "../styles/upgrade-print.css";

export interface UpgradePrintBuild {
  id: string;
  label: string;
  addedCostUsd: number | null;
  max_flow_mm3_s: number;
  max_speed_mm_s: number;
  max_accel_mm_s2: number;
  max_z_speed_mm_s?: number;
  max_z_accel_mm_s2?: number;
  square_corner_velocity_mm_s?: number;
  filament_diameter_mm?: number;
}

interface PrintEstimate {
  id: string;
  time_s: number;
  flow_limited: boolean;
  speed_limited: boolean;
  accel_limited: boolean;
  file_accel_limited?: boolean;
}

export interface UpgradePrintResult {
  source: "benchmark" | "file";
  move_count: number;
  peak_requested_flow_mm3_s: number;
  unmodeled_commands?: string[];
  results: PrintEstimate[];
}

type ComparePrint = (gcodeText: string | null, builds: UpgradePrintBuild[], signal?: AbortSignal) => Promise<UpgradePrintResult>;

type Run = { key: string } & (
  | { status: "running" }
  | { status: "error"; message: string }
);

export interface UpgradePrintSession {
  open: boolean;
  source: UpgradePrintResult["source"];
  file: File | null;
  completed: { key: string; result: UpgradePrintResult } | null;
}

export function createUpgradePrintSession(): UpgradePrintSession {
  return { open: false, source: "benchmark", file: null, completed: null };
}

function duration(seconds: number) {
  if (seconds < 59.95) return `${Number(seconds.toFixed(1))} s`;
  const rounded = Math.round(seconds);
  const hours = Math.floor(rounded / 3600);
  const minutes = Math.floor(rounded / 60) % 60;
  const rest = rounded % 60;
  return [hours && `${hours} h`, minutes && `${minutes} min`, rest && `${rest} s`].filter(Boolean).join(" ");
}

function timeSaved(current: number, upgrade: number) {
  const saved = current - upgrade;
  if (Math.abs(saved) < 0.05) return "Same time";
  return saved > 0 ? duration(saved) : `${duration(-saved)} longer`;
}

function pace(estimate: PrintEstimate) {
  const reasons = [];
  if (estimate.flow_limited) reasons.push("Hotend flow limits some moves");
  if (estimate.speed_limited) reasons.push("Machine speed limits some moves");
  if (estimate.accel_limited) reasons.push("Short moves are limited by machine acceleration");
  if (estimate.file_accel_limited) reasons.push("Short moves are limited by the G-code acceleration setting");
  return reasons.length ? reasons.join(". ") + "." : "Feed rates are set by the G-code.";
}

export function UpgradePrintResults({ builds, result, name }: { builds: UpgradePrintBuild[]; result: UpgradePrintResult; name: string }) {
  const estimates = new Map(result.results.map((row) => [row.id, row]));
  const current = builds[0];
  const baseline = current && estimates.get(current.id);
  if (!baseline) return null;
  const peak = result.peak_requested_flow_mm3_s;
  const flow = (value: number) => `${Number(value.toFixed(2))} mm³/s`;
  const currentFlow = flow(current.max_flow_mm3_s);
  let flowNote = `Your current hotend covers this print’s flow demand at ${currentFlow}.`;
  if (flow(peak) === currentFlow) {
    flowNote = "That is right at the current hotend’s modeled flow limit.";
  } else if (peak > current.max_flow_mm3_s) {
    flowNote = baseline.flow_limited
      ? `Your current hotend limits some moves to ${currentFlow}.`
      : `At the speeds this build reaches, every move stays within the current hotend’s ${currentFlow}.`;
  }
  return (
    <div className="gw-print-results">
      <div className="gw-print-caption">
        <strong>{name}</strong><span>{result.move_count.toLocaleString()} moves</span>
      </div>
      <p>{peak === 0 ? "The toolpath requests no deposition flow." : <>
        Peak requested flow is <strong>{flow(peak)}</strong>. {flowNote}
      </>}</p>
      <table className="gw-print-table" aria-label={`Estimated print times on ${name}`}>
        <thead><tr><th scope="col">Build</th><th scope="col">Est. time</th><th scope="col">Time saved</th><th scope="col">Added cost</th></tr></thead>
        <tbody>{builds.map((build) => {
          const estimate = estimates.get(build.id);
          if (!estimate) return null;
          const isCurrent = build.id === current.id;
          return <tr key={build.id}>
            <th scope="row">{build.label}<small>{pace(estimate)}</small></th>
            <td>{duration(estimate.time_s)}</td>
            <td>{isCurrent ? "Baseline" : timeSaved(baseline.time_s, estimate.time_s)}</td>
            <td>{isCurrent ? "$0" : formatAddedCost(0, build.addedCostUsd)}</td>
          </tr>;
        })}</tbody>
      </table>
      <p className="gw-print-method">Times assume each build slows to stay within its flow and motion limits. They include programmed dwells and exclude heat-up, homing and printer macros.</p>
      {!!result.unmodeled_commands?.length && <p className="gw-print-warning">Skipped or approximated commands · {result.unmodeled_commands.join(", ")}</p>}
    </div>
  );
}

export function UpgradePrintComparison({ builds, comparePrint, session, pendingCount = 0, unavailableCount = 0 }: {
  builds: UpgradePrintBuild[];
  comparePrint: ComparePrint;
  session?: UpgradePrintSession;
  pendingCount?: number;
  unavailableCount?: number;
}) {
  const [view, setView] = useState(() => session ? { ...session } : createUpgradePrintSession());
  const [owner, setOwner] = useState(session);
  const [run, setRun] = useState<Run | null>(null);
  if (owner !== session) {
    setOwner(session);
    setView(session ? { ...session } : createUpgradePrintSession());
    setRun(null);
  }
  const { file, source } = view;
  const request = useRef<AbortController | null>(null);
  // Table sorting can change during a run. Only the baseline and set of modeled inputs affect the result.
  const key = JSON.stringify([builds[0]?.id, ...builds.map(({ label, addedCostUsd, ...limits }) => limits)
    .sort((a, b) => a.id.localeCompare(b.id))]);
  useEffect(() => {
    setRun(null);
    return () => request.current?.abort();
  }, [key, session]);
  const active = run?.key === key ? run : null;
  const result = view.completed?.key === key ? view.completed.result : null;
  const name = source === "benchmark" ? "Built-in benchmark" : file?.name ?? "G-code file";

  function updateView(update: Partial<UpgradePrintSession>) {
    if (session) Object.assign(session, update);
    setView((previous) => ({ ...previous, ...update }));
  }

  function changeSource(source: UpgradePrintResult["source"], file: File | null) {
    request.current?.abort();
    setRun(null);
    updateView({ source, file, completed: null });
  }

  async function compare() {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    updateView({ completed: null });
    setRun({ key, status: "running" });
    try {
      let text: string | null = null;
      if (source === "file") {
        if (!file || file.size === 0) throw new Error("Choose a G-code file containing print moves.");
        if (file.size > 8 * 1024 * 1024) throw new Error("Choose a G-code file of 8 MiB or less.");
        text = await file.text();
        if (controller.signal.aborted) return;
        if (!text.trim()) throw new Error("The file is empty. Choose a G-code file containing print moves.");
        if (text.includes("\u0000") || text.startsWith("GCDE")) throw new Error("Export the print as plain-text G-code to compare it.");
      }
      const result = await comparePrint(text, builds, controller.signal);
      if (!controller.signal.aborted) {
        updateView({ completed: { key, result } });
        setRun(null);
      }
    } catch (error) {
      if (!controller.signal.aborted) setRun({ key, status: "error", message: error instanceof Error ? error.message : "Could not estimate this print." });
    }
  }

  return (
    <details className="gw-print-comparison" open={view.open} onToggle={(event) => {
      const open = event.currentTarget.open;
      if (open !== view.open) updateView({ open });
    }}>
      <summary>Compare on a print</summary>
      <p>Run the current build and each upgrade on the same G-code and speed settings.</p>
      <div className="gw-print-controls">
        <label>Print source
          <select value={source} onChange={(event) => changeSource(event.target.value === "file" ? "file" : "benchmark", null)}>
            <option value="benchmark">Built-in benchmark</option>
            <option value="file">My G-code file</option>
          </select>
        </label>
        {source === "file" && <label className="gw-print-file">G-code file
          <span className="gw-print-file-name">{file?.name ?? "Choose file…"}</span>
          <input className="sr-only" type="file" aria-label="G-code file" accept=".gcode,.gco,.gc,.ngc"
            onChange={(event) => changeSource("file", event.target.files?.[0] ?? null)} />
        </label>}
        <button className="btn primary" type="button"
          disabled={builds.length < 2 || pendingCount > 0 || active?.status === "running" || (source === "file" && !file)}
          onClick={compare}>{active?.status === "running" ? "Estimating…" : "Compare print"}</button>
      </div>
      <p className="gw-print-method">{source === "benchmark"
        ? "40 × 40 × 20 mm cube · 240 mm/s walls · 340 mm/s infill"
        : "Plain-text G-code · up to 8 MiB and 100,000 modeled moves"}</p>
      <div role="status" className="gw-print-status">
        {pendingCount > 0 ? "Waiting for upgrade previews…" : builds.length < 2 ? "A current build and an upgrade with confirmed limits are needed." : null}
        {unavailableCount > 0 && <span>{unavailableCount} {unavailableCount === 1 ? "option has" : "options have"} no confirmed print estimate.</span>}
        {active?.status === "running" && "Estimating print times…"}
        {result && <span className="sr-only">Print comparison ready for {builds.length} builds.</span>}
        {!active && !result && (run || view.completed) && "The build options changed. Run the comparison again."}
      </div>
      {active?.status === "error" && <p role="alert" className="gw-print-warning">{active.message}</p>}
      {result && <UpgradePrintResults builds={builds} result={result} name={name} />}
    </details>
  );
}

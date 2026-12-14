import React, { useEffect, useRef, useState } from "react";
import type { PrinterSpecData, SimulationInputs } from "../types";

type Axis = "X" | "Y";

export interface MeasurementPair {
  baseline: PrinterSpecData;
  candidate: PrinterSpecData;
  inputs: SimulationInputs;
}

export interface SavedReading {
  baseline: PrinterSpecData;
  position: string;
  axis: Axis;
  observable: string;
  hz: number;
}

export interface FrequencyComparison {
  axis: Axis;
  observable: string;
  firmware: string;
  measured_baseline_hz: number;
  modeled_baseline_hz: number;
  modeled_candidate_hz: number;
  adjusted_candidate_hz: number;
  predicted_change_pct: number;
  caveat: string;
}

export function savedForPair(saved: SavedReading | null, pair: MeasurementPair) {
  return saved?.baseline === pair.baseline && saved.position === pair.inputs.toolheadRelPos.join(",")
    ? saved : null;
}

export function measurementSummary(result: FrequencyComparison) {
  const hz = (n: number) => n.toFixed(2) + " Hz";
  const change = result.predicted_change_pct;
  return [
    result.axis + " · " + (result.observable === "RAW" ? "Spectrum peak" : result.observable + " fit"),
    "Modeled " + hz(result.modeled_baseline_hz) + " → " + hz(result.modeled_candidate_hz)
      + " (" + (change > 0 ? "+" : "") + change.toFixed(1) + "%)",
    "Measured baseline " + hz(result.measured_baseline_hz) + " → adjusted estimate "
      + hz(result.adjusted_candidate_hz),
    result.caveat,
  ];
}

export async function requestMeasuredUpgrade(
  pair: MeasurementPair, axis: Axis, observable: string, reading: File | number, signal: AbortSignal,
): Promise<FrequencyComparison> {
  const value = typeof reading === "number" ? { measured_hz: reading } : { csv_text: await reading.text() };
  if ("csv_text" in value && !value.csv_text?.trim()) throw new Error("Choose a nonempty baseline CSV.");
  if (signal.aborted) throw new Error("Cancelled");
  const response = await fetch("/api/upgrades/measured", {
    method: "POST", signal, headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      baseline_spec: pair.baseline, candidate_spec: pair.candidate, axis, observable, ...value,
      toolhead_rel_pos: pair.inputs.toolheadRelPos, position_ref: "nozzle",
      panel_mesh_n: pair.inputs.panelMeshN, filament_id: pair.inputs.filamentId,
    }),
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const message = Array.isArray(data?.detail) ? data.detail[0]?.msg : data?.detail;
    throw new Error(typeof message === "string" ? message : "Could not read this measurement.");
  }
  if (data?.axis !== axis || data.observable !== observable || !Number.isFinite(data.predicted_change_pct) ||
      ![data.measured_baseline_hz, data.modeled_baseline_hz, data.modeled_candidate_hz, data.adjusted_candidate_hz]
        .every((v) => Number.isFinite(v) && v > 0)) {
    throw new Error("The calculation returned an incomplete or mismatched frequency.");
  }
  return data;
}

export function MeasuredUpgrade({ pair, memory, onResult, result, fits }: {
  pair: MeasurementPair;
  memory?: React.MutableRefObject<SavedReading | null>;
  result: FrequencyComparison | null;
  onResult: (value: FrequencyComparison | null) => void;
  fits: Record<Axis, string[]>;
}) {
  const initial = savedForPair(memory?.current ?? null, pair);
  const saved = initial && (initial.observable === "RAW" || fits[initial.axis].includes(initial.observable))
    ? initial : null;
  const [axis, setAxis] = useState<Axis>(saved?.axis ?? "X");
  const [observable, setObservable] = useState(saved?.observable ?? "RAW");
  const [source, setSource] = useState(saved ? "manual" : "csv");
  const [file, setFile] = useState<File | null>(null);
  const [frequency, setFrequency] = useState(saved ? String(saved.hz) : "");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const job = useRef<AbortController | null>(null);
  const fileInput = useRef<HTMLInputElement | null>(null);
  const previous = useRef(pair);
  useEffect(() => {
    const old = previous.current;
    previous.current = pair;
    setBusy(false);
    setError("");
    if (old.baseline !== pair.baseline ||
        old.inputs.toolheadRelPos.join(",") !== pair.inputs.toolheadRelPos.join(",")) {
      setFile(null);
      if (fileInput.current) fileInput.current.value = "";
      setFrequency("");
      setAxis("X");
      setObservable("RAW");
      setSource("csv");
      if (memory) memory.current = null;
    }
    return () => {
      job.current?.abort();
      job.current = null;
    };
  }, [pair, memory]);

  const reset = () => {
    job.current?.abort();
    job.current = null;
    setBusy(false);
    setError("");
    if (memory) memory.current = null;
    onResult(null);
  };
  const clear = () => {
    reset();
    setFrequency("");
    setFile(null);
    if (fileInput.current) fileInput.current.value = "";
  };
  const reading = source === "csv" ? file : Number(frequency);
  const ready = typeof reading === "number" ? Number.isFinite(reading) && reading > 0 : Boolean(reading);
  async function run() {
    if (!reading || !ready || job.current) return;
    const controller = new AbortController();
    job.current = controller;
    setBusy(true);
    setError("");
    try {
      const data = await requestMeasuredUpgrade(pair, axis, observable, reading, controller.signal);
      if (controller.signal.aborted) return;
      if (memory) memory.current = {
        baseline: pair.baseline, position: pair.inputs.toolheadRelPos.join(","),
        axis, observable, hz: data.measured_baseline_hz,
      };
      onResult(data);
    } catch (e) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : "Could not compare frequencies.");
    } finally {
      if (job.current === controller) {
        job.current = null;
        setBusy(false);
      }
    }
  }
  const summary = result && measurementSummary(result);
  return (
    <details className="compare-section measured-upgrade">
      <summary>Use a measured baseline{saved ? " · reading saved for this session" : ""}</summary>
      <div className="compare-evidence">
        <p>Use the pinned printer’s reading from the same sensor and nozzle position. Both simulations use the current test conditions.</p>
        <div className="measured-upgrade-fields">
          <label>Excited axis
            <select value={axis} onChange={(e) => {
              clear(); setAxis(e.target.value as Axis); setObservable("RAW");
            }}>
              <option>X</option><option>Y</option>
            </select>
          </label>
          <label>Frequency to compare
            <select value={observable} onChange={(e) => {
              reset(); setObservable(e.target.value); setFrequency("");
            }}>
              <option value="RAW">Spectrum peak</option>
              {fits[axis].map((fit) => <option key={fit} value={fit}>{fit} fit</option>)}
            </select>
          </label>
          <label>Measurement
            <select value={source} onChange={(e) => { clear(); setSource(e.target.value); }}>
              <option value="csv">Accelerometer CSV</option>
              <option value="manual">Enter Hz</option>
            </select>
          </label>
        </div>
        {source === "csv" ?
          <label>Raw ADXL or Klipper resonance CSV
            <input ref={fileInput} type="file" accept=".csv,text/csv" onChange={(e) => {
              reset(); setFile(e.target.files?.[0] ?? null);
            }} />
          </label> :
          <label>Baseline {observable === "RAW" ? "peak" : observable + " fit"} (Hz)
            <input type="number" min="0" step="any" value={frequency} onChange={(e) => {
              reset(); setFrequency(e.target.value);
            }} />
          </label>}
        <div className="compare-evidence-actions">
          <button type="button" className="btn" onClick={busy ? reset : run} disabled={!busy && !ready}>
            {busy ? "Cancel" : "Estimate frequency"}
          </button>
          {(saved || reading) && <button type="button" className="btn" onClick={clear}>Clear reading</button>}
        </div>
        <div aria-live="polite">
          {busy && "Solving both builds…"}
          {error && <div role="alert" className="compare-evidence-error">{error}</div>}
          {summary && <div className="compare-evidence">
            <strong>{summary[0]}</strong>
            <div>{summary[1]}</div>
            <strong>{summary[2]}</strong>
            <p className="compare-repeatability-note">{summary[3]} This only adjusts the displayed frequency estimate.</p>
          </div>}
        </div>
      </div>
    </details>
  );
}

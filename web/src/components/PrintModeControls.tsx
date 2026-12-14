import React, { useState } from "react";
import type { PrintPreviewMode, SimulationResponse } from "../types";
import { prettifySolverText } from "../utils/displayText";
import {
  MIN_STRESS_TARGET, previewRequest, stressFields, validTarget, type StressDraft, type usePrintPreview,
} from "../utils/printPreview";
import "../styles/printModes.css";

const modes = { configured: "Configured", recommended: "Recommended", stress: "Stress" };
const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

export function PrintModeControls({ sim, source, report, disabled, mode, draft: priorDraft,
  run, busy, cancel, cancelled, error }: ReturnType<typeof usePrintPreview> & { sim: SimulationResponse }) {
  const [stressOpen, setStressOpen] = useState(false);
  const [overrides, setOverrides] = useState<Partial<StressDraft>>({});
  const draft: StressDraft = {
    accel_mm_s2: String(sim.spec.kinematics.max_accel_mm_s2),
    speed_mm_s: String(sim.spec.kinematics.max_velocity_mm_s),
    flow_mm3_s: String(Number(sim.thermal.max_volumetric_flow_mm3_s.toFixed(2))),
    ...priorDraft,
    ...overrides,
  };
  const limits = report?.limits;
  const custom = !!source?.inputs.gcodeText.trim();
  const valid = source && !!previewRequest(source, "stress", draft);
  function choose(next: PrintPreviewMode) {
    if (next === "stress") {
      setStressOpen(!stressOpen);
    } else {
      setStressOpen(false);
      if (next !== mode || error || cancelled) run(next);
    }
  }

  return (
    <div className="print-mode-controls">
      <div role="group" aria-label="Print mode" className="print-mode-actions">
        {(Object.keys(modes) as PrintPreviewMode[]).map(key => (
          <button type="button" key={key}
            className={key === mode ? "hud-pill active" : "hud-pill"}
            aria-pressed={key === mode} disabled={!source || busy}
            aria-expanded={key === "stress" ? stressOpen : undefined}
            onClick={() => choose(key)}>{key === "stress" ? "Stress test" : modes[key]}</button>
        ))}
      </div>
      {disabled && <span>{disabled}</span>}
      {stressOpen && source && (
        <div className="print-mode-stress">
          {stressFields.map(([key, label, unit, max]) => (
            <label key={key}>{label} ({unit})
              <input type="number" min={MIN_STRESS_TARGET} max={max} step="any" inputMode="decimal"
                aria-invalid={!validTarget(draft[key], max)}
                value={draft[key]} onChange={event => setOverrides({ ...overrides, [key]: event.target.value })} />
            </label>
          ))}
          {!valid && <span role="alert">Each target must be at least {MIN_STRESS_TARGET}. Maximums are 1,000,000 mm/s², 5,000 mm/s and 1,000 mm³/s.</span>}
          <span className="print-map-note">
            Replace acceleration, speed and extrusion volume on print moves only.
            Short moves can fall below the targets.
          </span>
          <button type="button" className="btn" disabled={!valid}
            onClick={() => { setStressOpen(false); run("stress", draft); }}>Run stress preview</button>
        </div>
      )}
      {busy && <div className="print-map-row">
        <span role="status">Simulating {modes[mode]}…</span>
        <button type="button" className="hud-pill" onClick={cancel}>Cancel</button>
      </div>}
      {(error || cancelled) && <div className="print-map-row">
        {error ? <span role="alert" className="print-map-red">{prettifySolverText(error)}</span>
          : <span role="status">Preview cancelled.</span>}
        <button type="button" className="hud-pill" onClick={() => run(mode, priorDraft)}>Retry</button>
      </div>}
      {report && limits && <>
        <div aria-live="polite" className="print-mode-summary">
          <div className="print-map-row">
            <strong>{modes[mode]} · {custom ? "Custom G-code" : "Benchmark"}</strong>
            {report.underextrusion_segments > 0 &&
              <span className="print-map-red"
                title={`Peak demand ${number.format(report.peak_volumetric_flow_mm3_s)} mm³/s exceeds 103% of the modeled ${number.format(sim.thermal.max_volumetric_flow_mm3_s)} mm³/s capacity. Select Surface to see the affected paths.`}>
                {number.format(report.underextrusion_segments)} flow {report.underextrusion_segments === 1 ? "warning" : "warnings"}
              </span>}
          </div>
          <div>{mode === "stress" ? "Targets" : "Caps"} · {number.format(limits.accel_mm_s2)} mm/s²
            {" · "}{number.format(limits.speed_mm_s)} mm/s
            {" · "}{limits.flow_mm3_s == null ? "No flow cap" : `${number.format(limits.flow_mm3_s)} mm³/s`}</div>
          <div>Peaks · {number.format(limits.peak_accel_mm_s2)} mm/s²
            {" · "}{number.format(report.peak_print_speed_mm_s)} mm/s
            {" · "}{number.format(report.peak_volumetric_flow_mm3_s)} mm³/s</div>
        </div>
        <div className="print-map-note">
          {mode === "stress" ? "Travel keeps its limits. "
            : custom ? "Lower G-code commands still apply. " : ""}
          Preview only · Dashboard scores use {sim.virtual_print.limits ? modes[sim.virtual_print.limits.mode] : "the original job"}.
        </div>
      </>}
    </div>
  );
}

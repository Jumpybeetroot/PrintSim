import React, { useState } from "react";
import type { PrintPreviewMode, SimulationResponse } from "../types";
import { prettifySolverText } from "../utils/displayText";
import {
  MIN_STRESS_TARGET, previewRequest, recommendedPreviewAccel, stressFields, validTarget, type StressDraft, type usePrintPreview,
} from "../utils/printPreview";
import "../styles/printModes.css";

const modes = { configured: "Configured", recommended: "Recommended", stress: "Stress" };
const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const accelText = (value: number) => number.format(value) + " mm/s²";
const explanations = {
  configured: "Use Max Accel from your printer settings. No automatic flow cap.",
  recommended: "Use the achievable acceleration from Overview, even above Max Accel. Speed and flow limits still apply.",
  stress: "Set your own acceleration, speed and flow for print moves.",
};
const limiter = { shaper: "Shaper", motor: "Motor", belt: "Belt" };

function compareAccel(accel: number, configured: number) {
  if (accelText(accel) === accelText(configured)) return "Matches configured acceleration";
  const diff = accel - configured;
  return accelText(Math.abs(diff)) + (diff > 0 ? " above configured" : " below configured");
}

export function PrintModeControls({ sim, source, report, disabled, mode, draft: priorDraft, onExplain,
  run, busy, cancel, cancelled, error }: ReturnType<typeof usePrintPreview> & {
    sim: SimulationResponse;
    onExplain?: () => void;
  }) {
  const [stressOpen, setStressOpen] = useState(false);
  const [overrides, setOverrides] = useState<Partial<StressDraft>>({});
  const descriptionId = React.useId();
  const draft: StressDraft = {
    accel_mm_s2: String(sim.spec.kinematics.max_accel_mm_s2),
    speed_mm_s: String(sim.spec.kinematics.max_velocity_mm_s),
    flow_mm3_s: String(Number(sim.thermal.max_volumetric_flow_mm3_s.toFixed(2))),
    ...priorDraft,
    ...overrides,
  };
  const limits = report?.limits;
  const scored = sim.virtual_print.limits;
  const configured = sim.spec.kinematics.max_accel_mm_s2;
  const recommended = recommendedPreviewAccel(sim) ?? (mode === "recommended" ? limits?.accel_mm_s2 : undefined);
  const factor = sim.motion_limits?.accel_limiting_factor;
  const limitLabel = factor ? limiter[factor] + " limit" : "Model limit";
  const detail = {
    configured: accelText(configured),
    recommended: recommended === 0 ? "Unavailable" : recommended ? accelText(recommended) : "Run preview",
    stress: mode === "stress" && limits ? accelText(limits.accel_mm_s2) : "Set targets",
  };
  const custom = !!source?.inputs.gcodeText.trim();
  const valid = source && !!previewRequest(source, "stress", draft);
  function choose(next: PrintPreviewMode) {
    if (busy) return;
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
        {(Object.keys(modes) as PrintPreviewMode[]).map(key => {
          const label = key === "stress" ? "Stress test" : modes[key];
          return (
            <button type="button" key={key}
              className={key === mode ? "hud-pill active" : "hud-pill"}
              aria-label={label} aria-describedby={source ? descriptionId + key : undefined}
              aria-pressed={key === mode} aria-disabled={busy || undefined}
              disabled={!source || (key === "recommended" && recommended === 0)}
              aria-expanded={key === "stress" ? stressOpen : undefined}
              title={explanations[key]} onClick={() => choose(key)}>
              <span>{label}</span>
              {source && <span className="print-mode-value" id={descriptionId + key}>{detail[key]}</span>}
            </button>
          );
        })}
      </div>
      {disabled && <span>{disabled}</span>}
      {source && recommended === 0 && <span className="print-map-red">
        No recommended acceleration. {sim.motion_limits?.stall_reason || "Check the motion limits in Overview."}
      </span>}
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
            {report.total_time_s > 0 && report.quality_score_status !== "infeasible_motion" &&
              <span title="Estimated time for this preview. A higher acceleration can still take longer if print speeds are lower.">
                Est. {number.format(report.total_time_s)} s
              </span>}
            {report.underextrusion_segments > 0 &&
              <span className="print-map-red"
                title={`Peak demand ${number.format(report.peak_volumetric_flow_mm3_s)} mm³/s exceeds 103% of the modeled ${number.format(sim.thermal.max_volumetric_flow_mm3_s)} mm³/s capacity. Select Surface to see the affected paths.`}>
                {number.format(report.underextrusion_segments)} flow {report.underextrusion_segments === 1 ? "warning" : "warnings"}
              </span>}
          </div>
          {mode === "recommended" && <div className="print-mode-difference">
            {onExplain ? (
              <button type="button" aria-haspopup="dialog" onClick={onExplain}
                title="Why this acceleration? Compare the shaper, motor and belt limits for this build.">
                {limitLabel}
              </button>
            ) : limitLabel} · {compareAccel(limits.accel_mm_s2, configured)}
          </div>}
          <table className="print-mode-limits" aria-label="Preview limits and simulated peaks on print moves">
            <thead>
              <tr><td /><th scope="col">Acceleration</th><th scope="col">Speed</th><th scope="col">Flow</th></tr>
            </thead>
            <tbody>
              <tr title={mode === "recommended" && !custom
                ? "The cube uses separate wall and infill speeds. Its speed cap also allows for travel."
                : "Settings for this preview. Your printer settings and source file stay unchanged."}>
                <th scope="row">{mode === "stress" ? "Targets" : "Caps"}</th>
                <td>{accelText(limits.accel_mm_s2)}</td>
                <td>{number.format(limits.speed_mm_s)} mm/s</td>
                <td>{limits.flow_mm3_s == null ? "No flow cap" : `${number.format(limits.flow_mm3_s)} mm³/s`}</td>
              </tr>
              <tr title="Highest values reached on print moves. Short paths, Z limits and lower slicer commands can keep peaks below the caps.">
                <th scope="row">Peaks</th>
                <td>{accelText(limits.peak_accel_mm_s2)}</td>
                <td>{number.format(report.peak_print_speed_mm_s)} mm/s</td>
                <td>{number.format(report.peak_volumetric_flow_mm3_s)} mm³/s</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div className="print-map-note">
          {mode === "stress" ? "Travel keeps its limits. "
            : custom ? "Lower G-code commands still apply. " : ""}
          Preview only · {scored?.source === "benchmark"
            ? `Dashboard cube at ${accelText(scored.accel_mm_s2)}.`
            : scored?.source === "gcode" ? "Dashboard scores use Configured G-code." : "Dashboard unchanged."}
        </div>
      </>}
    </div>
  );
}

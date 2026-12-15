import React, { useId } from "react";
import { WIZARD_GOAL_LABELS, type WizardGoal } from "../utils/guidedDiagnostics";
import { performanceTarget, type UpgradeTargetInputs } from "../utils/upgradeTargets";
import { useUpgradePreferences } from "./SkippedUpgrades";

const goals: { id: WizardGoal; hint: string }[] = [
  { id: "accel", hint: "Check how quickly the printer can change speed. A target leaves the configured limit unchanged." },
  { id: "flow", hint: "Use your slicer settings to check how much plastic the hotend needs to melt each second." },
  { id: "quality", hint: "Find the axis most likely to leave ripples after corners. Inspect it in Vibration." },
  { id: "stiffness", hint: "Check how far the nozzle moves under acceleration. Less flex means a smaller position error." },
  { id: "budget", hint: "Check the cost per hertz of resonance. To set a spending limit, open Compare parts." },
];

export function PerformanceFields({ inputs, flow, onChange, placeholder }: {
  inputs: UpgradeTargetInputs;
  flow: boolean;
  onChange: (next: UpgradeTargetInputs) => void;
  placeholder?: string;
}) {
  function field(key: keyof UpgradeTargetInputs, label: string, hint?: string) {
    const value = inputs[key];
    const required = flow && key !== "speed_mm_s" && inputs.speed_mm_s !== "";
    return <label>{label}
      <input type="number" min="0" step="any" value={value} placeholder={hint}
        aria-invalid={((required || value !== "") && !(Number(value) > 0)) || undefined}
        onChange={(event) => onChange({ ...inputs, [key]: event.target.value })} />
    </label>;
  }
  return flow ? <>
    {field("speed_mm_s", "Print speed (mm/s)", placeholder)}
    {field("layer_height_mm", "Layer height (mm)")}
    {field("line_width_mm", "Line width (mm)")}
  </> : field("acceleration_mm_s2", "Acceleration target (mm/s²)", placeholder);
}

export function GuidedGoalControls({ goal, onChange, configuredAccel }: {
  goal: WizardGoal;
  onChange: (next: WizardGoal) => void;
  configuredAccel: number;
}) {
  const labelId = useId();
  const hintId = useId();
  const { targets, setTargets } = useUpgradePreferences();
  const flow = goal === "flow";
  const requested = flow ? targets.speed_mm_s : targets.acceleration_mm_s2;
  const target = performanceTarget(targets, flow);
  return (
    <div className="gw-goal-controls">
      <div id={labelId} className="gw-q-prompt">What do you want to improve?</div>
      <div className="gw-goal-grid" role="group" aria-labelledby={labelId}>
        {goals.map(({ id, hint }) => (
          <button key={id} type="button" title={goal === id ? undefined : hint} aria-pressed={goal === id}
            aria-describedby={goal === id ? hintId : undefined}
            className={`gw-goal-chip${goal === id ? " active" : ""}`} onClick={() => onChange(id)}>
            {WIZARD_GOAL_LABELS[id]}
          </button>
        ))}
      </div>
      <p className="gw-hint" id={hintId}>{goals.find(({ id }) => id === goal)?.hint}</p>
      {(flow || goal === "accel") && (
        <>
          <div className="gw-target-fields">
            <PerformanceFields flow={flow} inputs={targets} onChange={setTargets}
              placeholder="Optional" />
            {!flow && configuredAccel > 0 && (
              <button type="button" className="chip-btn"
                title="Copy the printer’s configured acceleration into the target field"
                onClick={() => setTargets({ ...targets, acceleration_mm_s2: String(configuredAccel) })}>
                Use configured {configuredAccel.toLocaleString()} mm/s²
              </button>
            )}
          </div>
          {flow && target && <span className="gw-hint" role="status">Required flow · {target.text}</span>}
          {requested !== "" && !target && (
            <p role="alert" className="gw-hint">
              {flow ? "Enter a positive speed, layer height and line width." : "Enter an acceleration above zero."}
            </p>
          )}
        </>
      )}
    </div>
  );
}

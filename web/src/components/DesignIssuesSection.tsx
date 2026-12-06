import React from "react";
import {
  CatalogResponse,
  MachineIssuesSpecData,
  PrinterSpecData,
  SimulationResponse,
  UmbilicalRubbingType,
} from "../types";

export interface DesignIssuesSectionProps {
  spec: PrinterSpecData;
  catalog: CatalogResponse | null;
  sim: SimulationResponse | null;
  showHints: boolean;
  update: (mutator: (draft: PrinterSpecData) => void, changeLabel?: string) => void;
}

const DEFAULT_ISSUES: Required<MachineIssuesSpecData> = {
  belt_tension_mismatch_pct: 0,
  umbilical_rubbing: "none",
  loose_toolhead_board: 0,
  tap_play_um: 0,
  loose_pulley_grub_screw: 0,
  gantry_racking_mm: 0,
  binding_rail_n: 0,
};

type NumIssueKey = Exclude<keyof MachineIssuesSpecData, "umbilical_rubbing">;

export const DesignIssuesSection: React.FC<DesignIssuesSectionProps> = ({
  spec,
  catalog,
  sim,
  showHints,
  update,
}) => {
  const [draftIssues, setDraftIssues] = React.useState<Partial<Record<NumIssueKey, number>>>({});
  const commitTimersRef = React.useRef<Partial<Record<NumIssueKey, number>>>({});

  React.useEffect(() => {
    setDraftIssues({});
  }, [spec.issues]);

  React.useEffect(() => {
    return () => {
      for (const timer of Object.values(commitTimersRef.current)) {
        if (timer !== undefined) window.clearTimeout(timer);
      }
      commitTimersRef.current = {};
    };
  }, []);

  const issues: Required<MachineIssuesSpecData> = {
    ...DEFAULT_ISSUES,
    ...(spec.issues ?? {}),
    ...draftIssues,
  };

  const effRubbing: UmbilicalRubbingType =
    issues.umbilical_rubbing !== "none"
      ? issues.umbilical_rubbing
      : (spec.toolhead.umbilical_rubbing ?? "none");

  const activeCount = [
    issues.belt_tension_mismatch_pct > 0,
    effRubbing !== "none",
    issues.loose_toolhead_board > 0,
    issues.tap_play_um > 0,
    issues.loose_pulley_grub_screw > 0,
    issues.gantry_racking_mm > 0,
    issues.binding_rail_n > 0,
  ].filter(Boolean).length;

  const activeSimIssues = sim?.shaketune_diagnostics?.active_issues ?? [];
  const hasCritical = activeSimIssues.some((it) => it.severity === "critical");

  const defById = React.useMemo(() => {
    const map: Record<string, { shaketune_symptoms?: string; fix_hint?: string }> = {};
    for (const d of catalog?.machine_issue_definitions ?? []) {
      map[d.id] = d;
    }
    return map;
  }, [catalog?.machine_issue_definitions]);

  const rubbingModes = catalog?.umbilical_rubbing_modes ?? [
    { id: "none" as UmbilicalRubbingType, name: "None (Clear Routing)", short_name: "None", friction_x_n: 0, friction_y_n: 0, stick_slip_noise_mm_s2: 0 },
    { id: "x_beam" as UmbilicalRubbingType, name: "Rubbing on 2020 X-Beam", short_name: "X-Beam Rub", friction_x_n: 0.34, friction_y_n: 0, stick_slip_noise_mm_s2: 860 },
    { id: "frame_panel" as UmbilicalRubbingType, name: "Rubbing on Rear / Side Panel", short_name: "Panel Rub", friction_x_n: 0.28, friction_y_n: 0.28, stick_slip_noise_mm_s2: 620 },
    { id: "gantry_belt" as UmbilicalRubbingType, name: "Rubbing on Moving XY Belt", short_name: "Belt Rub", friction_x_n: 0.55, friction_y_n: 0.5, stick_slip_noise_mm_s2: 1050 },
  ];

  const setNumIssue = (
    key: NumIssueKey,
    raw: number,
    min: number,
    max: number,
    label: string
  ) => {
    if (!Number.isFinite(raw)) return;
    const clamped = Math.max(min, Math.min(max, raw));
    setDraftIssues((prev) => ({ ...prev, [key]: clamped }));
    const existing = commitTimersRef.current[key];
    if (existing !== undefined) window.clearTimeout(existing);
    commitTimersRef.current[key] = window.setTimeout(() => {
      delete commitTimersRef.current[key];
      update((d) => {
        if (!d.issues) d.issues = { ...DEFAULT_ISSUES };
        d.issues[key] = clamped;
      }, label);
    }, 140);
  };

  const handleResetAll = () => {
    for (const timer of Object.values(commitTimersRef.current)) {
      if (timer !== undefined) window.clearTimeout(timer);
    }
    commitTimersRef.current = {};
    setDraftIssues({});
    update((d) => {
      d.issues = { ...DEFAULT_ISSUES };
      if (d.toolhead.umbilical_rubbing && d.toolhead.umbilical_rubbing !== "none") {
        d.toolhead.umbilical_rubbing = "none";
      }
    }, "Reset all mechanical issues");
  };

  return (
    <div className="section-card" data-design-section="issues">
      <div className="section-title">
        <span>Mechanical Issues / Faults</span>
        <span
          className={`badge-pill ${
            activeCount === 0 ? "" : hasCritical ? "bad" : "warn"
          }`}
          title="Number of active simulated mechanical or assembly faults"
        >
          {activeCount === 0 ? "0 active" : `${activeCount} active`}
        </span>
      </div>

      <details className="sub-accordion" open={activeCount > 0}>
        <summary>
          <span>Fault Simulator Controls</span>
          <span className="sub-accordion-tag">
            {activeCount === 0 ? "Clean machine" : "Faults injected"}
          </span>
        </summary>
        <div className="sub-accordion-body">
          <div className="issues-toolbar">
            <span className="issues-toolbar-note">
              Inject real-world assembly faults to compare Shake&amp;Tune symptoms.
            </span>
            <button
              type="button"
              className="btn issues-reset-btn"
              disabled={activeCount === 0}
              onClick={handleResetAll}
              title="Clear all simulated mechanical faults back to nominal values"
            >
              Reset all issues
            </button>
          </div>

          {/* 1. Belt Tension Mismatch */}
          <div className="field-row">
            <label
              htmlFor="di-belt-mismatch"
              title={
                defById.belt_tension_mismatch_pct?.shaketune_symptoms ??
                "CoreXY A/B belt tension imbalance; splits COMPARE_BELTS peaks and lowers similarity %"
              }
            >
              <span>Belt Tension Mismatch (%)</span>
              {issues.belt_tension_mismatch_pct > 0 && (
                <span
                  className={`sub-block-tag ${
                    issues.belt_tension_mismatch_pct >= 15 ? "bad" : "warn"
                  }`}
                >
                  A/B split
                </span>
              )}
            </label>
            <div className="slider-row">
              <input
                id="di-belt-mismatch"
                type="range"
                min={0}
                max={60}
                step={1}
                value={issues.belt_tension_mismatch_pct}
                onChange={(e) =>
                  setNumIssue(
                    "belt_tension_mismatch_pct",
                    Number(e.target.value),
                    0,
                    60,
                    `Belt Tension Mismatch: ${e.target.value}%`
                  )
                }
              />
              <input
                aria-label="Belt tension mismatch percentage"
                className="tension-num-input"
                type="number"
                min={0}
                max={60}
                step={1}
                value={issues.belt_tension_mismatch_pct}
                onChange={(e) =>
                  setNumIssue(
                    "belt_tension_mismatch_pct",
                    Number(e.target.value),
                    0,
                    60,
                    `Belt Tension Mismatch: ${e.target.value}%`
                  )
                }
              />
            </div>
          </div>

          {/* 2. Umbilical Rubbing */}
          <div className="field-row">
            <label
              htmlFor="di-umbilical-rubbing"
              title={
                defById.umbilical_rubbing?.shaketune_symptoms ??
                "High AXES_MAP motion noise (600–1050 mm/s²) while stationary noise stays low"
              }
            >
              <span>Umbilical Rubbing Contact</span>
              {effRubbing !== "none" && <span className="sub-block-tag bad">Contact</span>}
            </label>
            <select
              id="di-umbilical-rubbing"
              value={effRubbing}
              onChange={(e) => {
                const nextRub = e.target.value as UmbilicalRubbingType;
                update(
                  (d) => {
                    if (!d.issues) d.issues = { ...DEFAULT_ISSUES };
                    d.issues.umbilical_rubbing = nextRub;
                    if (nextRub === "none") {
                      d.toolhead.umbilical_rubbing = "none";
                    }
                  },
                  `Fault Umbilical Rubbing: ${nextRub}`
                );
              }}
            >
              {rubbingModes.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name}
                </option>
              ))}
            </select>
          </div>

          {/* 3. Loose Toolhead Board */}
          <div className="field-row">
            <label
              htmlFor="di-loose-board"
              title={
                defById.loose_toolhead_board?.shaketune_symptoms ??
                "Prominent 80–150 Hz sensor-only peak and elevated AXES_MAP angle error"
              }
            >
              <span>Loose Toolhead Board (0–1)</span>
              {issues.loose_toolhead_board > 0 && (
                <span
                  className={`sub-block-tag ${
                    issues.loose_toolhead_board >= 0.5 ? "bad" : "warn"
                  }`}
                >
                  Rattle
                </span>
              )}
            </label>
            <div className="slider-row">
              <input
                id="di-loose-board"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={issues.loose_toolhead_board}
                onChange={(e) =>
                  setNumIssue(
                    "loose_toolhead_board",
                    Number(e.target.value),
                    0,
                    1,
                    `Loose Toolhead Board: ${e.target.value}`
                  )
                }
              />
              <input
                aria-label="Loose toolhead board severity"
                className="tension-num-input"
                type="number"
                min={0}
                max={1}
                step={0.05}
                value={issues.loose_toolhead_board}
                onChange={(e) =>
                  setNumIssue(
                    "loose_toolhead_board",
                    Number(e.target.value),
                    0,
                    1,
                    `Loose Toolhead Board: ${e.target.value}`
                  )
                }
              />
            </div>
          </div>

          {/* 4. Tap / Carriage Play */}
          <div className="field-row">
            <label
              htmlFor="di-tap-play"
              title={
                defById.tap_play_um?.shaketune_symptoms ??
                "Softens carriage pitch/roll stiffness and amplifies 110–140 Hz Tap rattle"
              }
            >
              <span>Tap / Carriage Play (µm)</span>
              {issues.tap_play_um > 0 && (
                <span className={`sub-block-tag ${issues.tap_play_um >= 50 ? "bad" : "warn"}`}>
                  Play
                </span>
              )}
            </label>
            <div className="slider-row">
              <input
                id="di-tap-play"
                type="range"
                min={0}
                max={250}
                step={5}
                value={issues.tap_play_um}
                onChange={(e) =>
                  setNumIssue(
                    "tap_play_um",
                    Number(e.target.value),
                    0,
                    250,
                    `Tap Play: ${e.target.value} µm`
                  )
                }
              />
              <input
                aria-label="Tap or carriage play in micrometers"
                className="tension-num-input"
                type="number"
                min={0}
                max={250}
                step={5}
                value={issues.tap_play_um}
                onChange={(e) =>
                  setNumIssue(
                    "tap_play_um",
                    Number(e.target.value),
                    0,
                    250,
                    `Tap Play: ${e.target.value} µm`
                  )
                }
              />
            </div>
          </div>

          {/* 5. Loose Pulley Grub Screw */}
          <div className="field-row">
            <label
              htmlFor="di-loose-grub"
              title={
                defById.loose_pulley_grub_screw?.shaketune_symptoms ??
                "Severe COMPARE_BELTS MHI drop with unpaired slip peak and reversal clicks"
              }
            >
              <span>Loose Pulley Grub Screw (0–1)</span>
              {issues.loose_pulley_grub_screw > 0 && (
                <span
                  className={`sub-block-tag ${
                    issues.loose_pulley_grub_screw >= 0.35 ? "bad" : "warn"
                  }`}
                >
                  Backlash
                </span>
              )}
            </label>
            <div className="slider-row">
              <input
                id="di-loose-grub"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={issues.loose_pulley_grub_screw}
                onChange={(e) =>
                  setNumIssue(
                    "loose_pulley_grub_screw",
                    Number(e.target.value),
                    0,
                    1,
                    `Loose Pulley Grub Screw: ${e.target.value}`
                  )
                }
              />
              <input
                aria-label="Loose pulley grub screw severity"
                className="tension-num-input"
                type="number"
                min={0}
                max={1}
                step={0.05}
                value={issues.loose_pulley_grub_screw}
                onChange={(e) =>
                  setNumIssue(
                    "loose_pulley_grub_screw",
                    Number(e.target.value),
                    0,
                    1,
                    `Loose Pulley Grub Screw: ${e.target.value}`
                  )
                }
              />
            </div>
          </div>

          {/* 6. Gantry Racking */}
          <div className="field-row">
            <label
              htmlFor="di-gantry-racking"
              title={
                defById.gantry_racking_mm?.shaketune_symptoms ??
                "Out-of-square CoreXY gantry skew causing unequal A/B loading and Y binding"
              }
            >
              <span>Gantry Racking Skew (mm)</span>
              {issues.gantry_racking_mm > 0 && (
                <span
                  className={`sub-block-tag ${issues.gantry_racking_mm >= 3 ? "bad" : "warn"}`}
                >
                  Skew
                </span>
              )}
            </label>
            <div className="slider-row">
              <input
                id="di-gantry-racking"
                type="range"
                min={0}
                max={10}
                step={0.25}
                value={issues.gantry_racking_mm}
                onChange={(e) =>
                  setNumIssue(
                    "gantry_racking_mm",
                    Number(e.target.value),
                    0,
                    10,
                    `Gantry Racking: ${e.target.value} mm`
                  )
                }
              />
              <input
                aria-label="Gantry racking skew in millimeters"
                className="tension-num-input"
                type="number"
                min={0}
                max={10}
                step={0.25}
                value={issues.gantry_racking_mm}
                onChange={(e) =>
                  setNumIssue(
                    "gantry_racking_mm",
                    Number(e.target.value),
                    0,
                    10,
                    `Gantry Racking: ${e.target.value} mm`
                  )
                }
              />
            </div>
          </div>

          {/* 7. Binding Linear Rail */}
          <div className="field-row">
            <label
              htmlFor="di-binding-rail"
              title={
                defById.binding_rail_n?.shaketune_symptoms ??
                "Excess Coulomb drag force from a binding, dry, or misaligned linear rail"
              }
            >
              <span>Binding Linear Rail (N)</span>
              {issues.binding_rail_n > 0 && (
                <span className={`sub-block-tag ${issues.binding_rail_n >= 6 ? "bad" : "warn"}`}>
                  Drag
                </span>
              )}
            </label>
            <div className="slider-row">
              <input
                id="di-binding-rail"
                type="range"
                min={0}
                max={25}
                step={0.5}
                value={issues.binding_rail_n}
                onChange={(e) =>
                  setNumIssue(
                    "binding_rail_n",
                    Number(e.target.value),
                    0,
                    25,
                    `Binding Rail Drag: ${e.target.value} N`
                  )
                }
              />
              <input
                aria-label="Binding linear rail force in Newtons"
                className="tension-num-input"
                type="number"
                min={0}
                max={25}
                step={0.5}
                value={issues.binding_rail_n}
                onChange={(e) =>
                  setNumIssue(
                    "binding_rail_n",
                    Number(e.target.value),
                    0,
                    25,
                    `Binding Rail Drag: ${e.target.value} N`
                  )
                }
              />
            </div>
          </div>

          {showHints && activeSimIssues.length > 0 && (
            <div className="issues-active-list">
              {activeSimIssues.map((item) => (
                <div
                  key={item.id}
                  className={`diag-item ${item.severity === "critical" ? "bad" : "warn"}`}
                >
                  <div className="issues-active-head">
                    <strong>{item.label}</strong>
                    <span
                      className={`badge-pill ${item.severity === "critical" ? "bad" : "warn"}`}
                    >
                      {item.severity === "critical" ? "Critical" : "Warning"}
                    </span>
                  </div>
                  <div className="issues-active-text">{item.observed_effect}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      </details>
    </div>
  );
};

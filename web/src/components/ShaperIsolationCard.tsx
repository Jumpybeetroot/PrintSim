import React from "react";
import { PrinterSpecData, SubsystemIsolationSpecData } from "../types";

export type IsolationFlagKey = keyof Required<SubsystemIsolationSpecData>;

export interface SubsystemItem {
  key: IsolationFlagKey;
  shortId: string;
  label: string;
  shortLabel: string;
  detail: string;
}

export const ISOLATION_SUBSYSTEMS: readonly SubsystemItem[] = [
  {
    key: "rigid_frame",
    shortId: "frame",
    label: "Frame & Feet",
    shortLabel: "Frame",
    detail: "Frame extrusions, corner joints, panels, bracing, and benchtop feet.",
  },
  {
    key: "rigid_gantry",
    shortId: "gantry",
    label: "Gantry & Brackets",
    shortLabel: "Gantry",
    detail: "X-beam, Y-rails, carriages, XY joints, and gantry brackets (keeps moving mass real).",
  },
  {
    key: "rigid_belts",
    shortId: "belts",
    label: "Belts & Idlers",
    shortLabel: "Belts",
    detail: "Belt cord/tooth stretch, A/B tension mismatch, whip/slack, and belt accel cap.",
  },
  {
    key: "rigid_motors",
    shortId: "motors",
    label: "Motors & Drive",
    shortLabel: "Motors",
    detail: "Motor electromagnetic stiffness, reflected rotor inertia, and motor torque cap.",
  },
  {
    key: "rigid_toolhead",
    shortId: "toolhead",
    label: "Toolhead & Hotend",
    shortLabel: "Toolhead",
    detail: "Toolhead mount, hotend clamp, nozzle stem, PCB modes, and umbilical noise (keeps mass real).",
  },
  {
    key: "rigid_bed",
    shortId: "bed",
    label: "Bed & Z-Axis",
    shortLabel: "Bed",
    detail: "Bed support beams, bed mounts, and Z-drive / Z-guide compliance.",
  },
] as const;

interface FocusPreset {
  id: string;
  label: string;
  title: string;
  /** The one subsystem key kept active (false), or null for Full Machine (all active). */
  keepActiveKey: IsolationFlagKey | null;
}

const FOCUS_PRESETS: readonly FocusPreset[] = [
  {
    id: "full",
    label: "Full Machine",
    title: "All subsystems realistic (default)",
    keepActiveKey: null,
  },
  ...ISOLATION_SUBSYSTEMS.map((item) => ({
    id: item.shortId,
    label: `${item.shortLabel} only`,
    title: `Keep ${item.label} flexible and treat all other subsystems as rigid`,
    keepActiveKey: item.key,
  })),
];

export function normalizeIsolation(
  iso?: SubsystemIsolationSpecData | null
): Required<SubsystemIsolationSpecData> {
  return {
    rigid_frame: Boolean(iso?.rigid_frame),
    rigid_gantry: Boolean(iso?.rigid_gantry),
    rigid_belts: Boolean(iso?.rigid_belts),
    rigid_motors: Boolean(iso?.rigid_motors),
    rigid_toolhead: Boolean(iso?.rigid_toolhead),
    rigid_bed: Boolean(iso?.rigid_bed),
  };
}

export function activeRigidItems(
  iso?: SubsystemIsolationSpecData | null
): SubsystemItem[] {
  const norm = normalizeIsolation(iso);
  return ISOLATION_SUBSYSTEMS.filter((item) => norm[item.key]);
}

function buildCompactIsolation(
  next: Required<SubsystemIsolationSpecData>
): SubsystemIsolationSpecData | undefined {
  const out: SubsystemIsolationSpecData = {};
  let anyTrue = false;
  for (const item of ISOLATION_SUBSYSTEMS) {
    if (next[item.key]) {
      out[item.key] = true;
      anyTrue = true;
    }
  }
  return anyTrue ? out : undefined;
}

export interface ShaperIsolationCardProps {
  spec: PrinterSpecData;
  onApplySpec: (next: PrinterSpecData, changeLabel?: string) => void;
}

export const ShaperIsolationCard: React.FC<ShaperIsolationCardProps> = ({
  spec,
  onApplySpec,
}) => {
  const iso = normalizeIsolation(spec.subsystem_isolation);
  const rigidItems = ISOLATION_SUBSYSTEMS.filter((item) => iso[item.key]);
  const activeCount = ISOLATION_SUBSYSTEMS.length - rigidItems.length;
  const isAnyRigid = rigidItems.length > 0;

  const currentPresetId = (() => {
    if (!isAnyRigid) return "full";
    if (activeCount === 1) {
      const kept = ISOLATION_SUBSYSTEMS.find((item) => !iso[item.key]);
      if (kept) {
        const match = FOCUS_PRESETS.find((p) => p.keepActiveKey === kept.key);
        if (match) return match.id;
      }
    }
    return "custom";
  })();

  const applyIsolation = (
    next: Required<SubsystemIsolationSpecData>,
    label: string
  ) => {
    const compact = buildCompactIsolation(next);
    const nextSpec: PrinterSpecData = {
      ...spec,
      subsystem_isolation: compact ?? null,
    };
    onApplySpec(nextSpec, label);
  };

  const handlePreset = (preset: FocusPreset) => {
    const next = normalizeIsolation();
    if (preset.keepActiveKey) {
      for (const item of ISOLATION_SUBSYSTEMS) next[item.key] = item.key !== preset.keepActiveKey;
    }
    applyIsolation(next, `Shaper focus: ${preset.label}`);
  };

  const handleToggle = (item: SubsystemItem) => {
    const currentlyRigid = iso[item.key];
    // Prevent disabling the last remaining active subsystem
    if (!currentlyRigid && activeCount <= 1) return;
    const next: Required<SubsystemIsolationSpecData> = {
      ...iso,
      [item.key]: !currentlyRigid,
    };
    const action = !currentlyRigid ? "Rigidify" : "Re-enable";
    applyIsolation(next, `${action} ${item.shortLabel}`);
  };

  return (
    <section className={`section-card shaper-iso-card ${isAnyRigid ? "active" : ""}`}
      tabIndex={-1} aria-label="Shaper focus">
      <div className="section-title shaper-iso-header">
        <span>Shaper Focus / Subsystem Isolation</span>
        <span className="shaper-iso-header-right">
          {isAnyRigid ? (
            <>
              <span className="shaper-iso-badge">{rigidItems.length} rigid</span>
              <button
                type="button"
                className="shaper-iso-reset-btn"
                onClick={() => handlePreset(FOCUS_PRESETS[0])}
                title="Re-enable all subsystems for full realistic simulation"
              >
                Reset
              </button>
            </>
          ) : (
            <span className="shaper-iso-badge full">Full Machine</span>
          )}
        </span>
      </div>

      <p className="shaper-iso-hint">
        Choose one subsystem to keep flexible, or restore all six with <strong>Full Machine</strong>.
      </p>

      <div className="shaper-iso-presets" role="group" aria-label="Quick focus presets">
        {FOCUS_PRESETS.map((preset) => {
          const selected = currentPresetId === preset.id;
          return (
            <button
              key={preset.id}
              type="button"
              className={`shaper-iso-preset-btn ${selected ? "selected" : ""}`}
              aria-pressed={selected}
              onClick={() => handlePreset(preset)}
              title={preset.title}
            >
              {preset.label}
            </button>
          );
        })}
      </div>

      <p className="shaper-iso-hint">
        Switch individual parts between <strong>ON</strong> and <strong>RIGID</strong>. Moving mass stays the same.
      </p>
      <div className="shaper-iso-grid" role="group" aria-label="Active subsystems">
        {ISOLATION_SUBSYSTEMS.map((item) => {
          const isRigid = iso[item.key];
          const isLastActive = !isRigid && activeCount <= 1;
          return (
            <button
              key={item.key}
              type="button"
              className={`shaper-iso-chip ${isRigid ? "rigid" : "on"}`}
              aria-pressed={!isRigid}
              disabled={isLastActive}
              onClick={() => handleToggle(item)}
              title={
                isLastActive
                  ? `${item.label}: keep at least one subsystem active`
                  : `${item.detail} Click to ${isRigid ? "re-enable" : "turn off (make rigid)"}.`
              }
            >
              <span className="shaper-iso-chip-label">{item.label}</span>
              <span className="shaper-iso-chip-state">{isRigid ? "RIGID" : "ON"}</span>
            </button>
          );
        })}
      </div>
    </section>
  );
};

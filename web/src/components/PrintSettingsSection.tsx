import React from "react";
import {
  PrinterSpecData,
  PrintSettingsPresetType,
  PrintSettingsSpec,
} from "../types";

export type PrintProfileChoice = "asset_default" | PrintSettingsPresetType;

export interface PrintSettingsPresetDef {
  id: PrintProfileChoice;
  label: string;
  shortLabel: string;
  mode: "asset_default" | "custom";
  preset: PrintSettingsPresetType;
  walls: number;
  top_bottom_layers: number;
  infill_pct: number;
  line_width_mm: number;
  layer_height_mm: number;
}

export const DEFAULT_PRINT_SETTINGS: PrintSettingsSpec = {
  mode: "asset_default",
  preset: "voron_standard",
  walls: 4,
  top_bottom_layers: 5,
  infill_pct: 40,
  line_width_mm: 0.4,
  layer_height_mm: 0.2,
  part_overrides: {},
};

export const PRINT_SETTINGS_PRESETS: readonly PrintSettingsPresetDef[] = [
  {
    id: "asset_default",
    label: "Asset Default (Baked)",
    shortLabel: "Asset Default",
    mode: "asset_default",
    preset: "voron_standard",
    walls: 4,
    top_bottom_layers: 5,
    infill_pct: 40,
    line_width_mm: 0.4,
    layer_height_mm: 0.2,
  },
  {
    id: "voron_standard",
    label: "Voron Standard — 4w / 5tb / 40%",
    shortLabel: "4w / 5tb / 40%",
    mode: "custom",
    preset: "voron_standard",
    walls: 4,
    top_bottom_layers: 5,
    infill_pct: 40,
    line_width_mm: 0.4,
    layer_height_mm: 0.2,
  },
  {
    id: "lightweight",
    label: "Lightweight Moving — 3w / 4tb / 20%",
    shortLabel: "3w / 4tb / 20%",
    mode: "custom",
    preset: "lightweight",
    walls: 3,
    top_bottom_layers: 4,
    infill_pct: 20,
    line_width_mm: 0.4,
    layer_height_mm: 0.2,
  },
  {
    id: "structural",
    label: "Structural — 6w / 6tb / 40%",
    shortLabel: "6w / 6tb / 40%",
    mode: "custom",
    preset: "structural",
    walls: 6,
    top_bottom_layers: 6,
    infill_pct: 40,
    line_width_mm: 0.4,
    layer_height_mm: 0.2,
  },
  {
    id: "monolith_heavy",
    label: "Monolith Heavy — 8w / 8tb / 40%",
    shortLabel: "8w / 8tb / 40%",
    mode: "custom",
    preset: "monolith_heavy",
    walls: 8,
    top_bottom_layers: 8,
    infill_pct: 40,
    line_width_mm: 0.4,
    layer_height_mm: 0.2,
  },
  {
    id: "solid",
    label: "Solid 100% — 6w / 6tb / 100%",
    shortLabel: "6w / 6tb / 100%",
    mode: "custom",
    preset: "solid",
    walls: 6,
    top_bottom_layers: 6,
    infill_pct: 100,
    line_width_mm: 0.4,
    layer_height_mm: 0.2,
  },
  {
    id: "custom",
    label: "Custom",
    shortLabel: "Custom",
    mode: "custom",
    preset: "custom",
    walls: 4,
    top_bottom_layers: 5,
    infill_pct: 40,
    line_width_mm: 0.4,
    layer_height_mm: 0.2,
  },
] as const;

export function resolvePrintSettings(spec?: PrinterSpecData | null): PrintSettingsSpec {
  const raw = spec?.print_settings;
  if (!raw) {
    return { ...DEFAULT_PRINT_SETTINGS, part_overrides: {} };
  }
  return {
    mode: raw.mode === "custom" ? "custom" : "asset_default",
    preset: raw.preset ?? "voron_standard",
    walls: Number.isFinite(raw.walls) ? raw.walls : DEFAULT_PRINT_SETTINGS.walls,
    top_bottom_layers: Number.isFinite(raw.top_bottom_layers)
      ? raw.top_bottom_layers
      : DEFAULT_PRINT_SETTINGS.top_bottom_layers,
    infill_pct: Number.isFinite(raw.infill_pct)
      ? raw.infill_pct
      : DEFAULT_PRINT_SETTINGS.infill_pct,
    line_width_mm: Number.isFinite(raw.line_width_mm)
      ? raw.line_width_mm
      : DEFAULT_PRINT_SETTINGS.line_width_mm,
    layer_height_mm: Number.isFinite(raw.layer_height_mm)
      ? raw.layer_height_mm
      : DEFAULT_PRINT_SETTINGS.layer_height_mm,
    part_overrides: raw.part_overrides ? { ...raw.part_overrides } : {},
  };
}

export interface PrintSettingsSectionProps {
  spec: PrinterSpecData;
  showHints: boolean;
  update: (mutator: (draft: PrinterSpecData) => void, changeLabel?: string) => void;
}

export const PrintSettingsSection: React.FC<PrintSettingsSectionProps> = ({
  spec,
  showHints,
  update,
}) => {
  const ps = resolvePrintSettings(spec);
  const selectedProfile: PrintProfileChoice =
    ps.mode === "asset_default" ? "asset_default" : ps.preset;
  const overrideEntries = Object.entries(ps.part_overrides ?? {});
  const overrideCount = overrideEntries.length;
  const isCustomMode = ps.mode === "custom";

  const handleProfileChange = (nextChoice: PrintProfileChoice) => {
    const presetDef = PRINT_SETTINGS_PRESETS.find((p) => p.id === nextChoice);
    if (!presetDef) return;
    update((d) => {
      const prev = resolvePrintSettings(d);
      if (nextChoice === "asset_default") {
        d.print_settings = {
          ...prev,
          mode: "asset_default",
          preset: "voron_standard",
          walls: presetDef.walls,
          top_bottom_layers: presetDef.top_bottom_layers,
          infill_pct: presetDef.infill_pct,
          line_width_mm: presetDef.line_width_mm,
          layer_height_mm: presetDef.layer_height_mm,
        };
      } else if (nextChoice === "custom") {
        d.print_settings = {
          ...prev,
          mode: "custom",
          preset: "custom",
        };
      } else {
        d.print_settings = {
          ...prev,
          mode: "custom",
          preset: presetDef.preset,
          walls: presetDef.walls,
          top_bottom_layers: presetDef.top_bottom_layers,
          infill_pct: presetDef.infill_pct,
          line_width_mm: presetDef.line_width_mm,
          layer_height_mm: presetDef.layer_height_mm,
        };
      }
    }, `Print profile: ${presetDef.shortLabel}`);
  };

  const setNumericField = (
    key: "walls" | "top_bottom_layers" | "infill_pct" | "line_width_mm" | "layer_height_mm",
    raw: number,
    min: number,
    max: number,
    isInt: boolean,
    label: string
  ) => {
    if (!Number.isFinite(raw)) return;
    const clamped = Math.max(min, Math.min(max, isInt ? Math.round(raw) : raw));
    update((d) => {
      const prev = resolvePrintSettings(d);
      d.print_settings = {
        ...prev,
        mode: "custom",
        preset: "custom",
        [key]: clamped,
      };
    }, label);
  };

  const handleClearOverrides = () => {
    update((d) => {
      const prev = resolvePrintSettings(d);
      d.print_settings = {
        ...prev,
        part_overrides: {},
      };
    }, "Clear per-part print overrides");
  };

  const summaryBadge = isCustomMode
    ? `${ps.walls}w / ${ps.top_bottom_layers}tb / ${Math.round(ps.infill_pct)}%`
    : "Asset Default";

  const accordionTag =
    overrideCount > 0
      ? `${summaryBadge} · ${overrideCount} override${overrideCount === 1 ? "" : "s"}`
      : isCustomMode
        ? `${ps.line_width_mm.toFixed(2)}×${ps.layer_height_mm.toFixed(2)} mm`
        : "Baked default";

  return (
    <div className="section-card" data-design-section="print_settings">
      <div className="section-title">
        <span>Printed Parts &amp; Slicer Settings</span>
        <span
          className={`badge-pill ${isCustomMode || overrideCount > 0 ? "info" : ""}`}
          title="Simulated wall count, top/bottom layers, and infill for printed structural parts"
        >
          {summaryBadge}
        </span>
      </div>

      <details className="sub-accordion" open={isCustomMode || overrideCount > 0}>
        <summary>
          <span>Slicer &amp; Shell Profile</span>
          <span className="sub-accordion-tag">{accordionTag}</span>
        </summary>
        <div className="sub-accordion-body">
          <div className="field-row">
            <label
              htmlFor="dp-print-settings-preset"
              title="Choose Asset Default to use each CAD asset's baked shell/infill assumptions, or select a global slicer preset for all printed structural parts"
            >
              Print Profile
            </label>
            <select
              id="dp-print-settings-preset"
              value={selectedProfile}
              onChange={(e) => handleProfileChange(e.target.value as PrintProfileChoice)}
            >
              {PRINT_SETTINGS_PRESETS.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>

          {isCustomMode && (
            <>
              <div className="field-grid-3">
                <div className="field-row">
                  <label
                    htmlFor="dp-print-walls"
                    title="Number of perimeter walls on printed structural parts"
                  >
                    Walls (count)
                  </label>
                  <input
                    id="dp-print-walls"
                    type="number"
                    min={1}
                    max={20}
                    step={1}
                    value={ps.walls}
                    onChange={(e) =>
                      setNumericField("walls", Number(e.target.value), 1, 20, true, "Print walls")
                    }
                  />
                </div>
                <div className="field-row">
                  <label
                    htmlFor="dp-print-top-bottom"
                    title="Number of solid top and bottom shell layers"
                  >
                    Top/Bottom (layers)
                  </label>
                  <input
                    id="dp-print-top-bottom"
                    type="number"
                    min={1}
                    max={20}
                    step={1}
                    value={ps.top_bottom_layers}
                    onChange={(e) =>
                      setNumericField(
                        "top_bottom_layers",
                        Number(e.target.value),
                        1,
                        20,
                        true,
                        "Print top/bottom layers"
                      )
                    }
                  />
                </div>
                <div className="field-row">
                  <label
                    htmlFor="dp-print-infill"
                    title="Internal sparse infill percentage (0–100%)"
                  >
                    Infill (%)
                  </label>
                  <input
                    id="dp-print-infill"
                    type="number"
                    min={0}
                    max={100}
                    step={5}
                    value={ps.infill_pct}
                    onChange={(e) =>
                      setNumericField(
                        "infill_pct",
                        Number(e.target.value),
                        0,
                        100,
                        true,
                        "Print infill %"
                      )
                    }
                  />
                </div>
              </div>

              <div className="field-grid-2">
                <div className="field-row">
                  <label
                    htmlFor="dp-print-line-width"
                    title="Extrusion line width used for wall thickness calculation"
                  >
                    Line Width (mm)
                  </label>
                  <input
                    id="dp-print-line-width"
                    type="number"
                    min={0.2}
                    max={1.2}
                    step={0.02}
                    value={ps.line_width_mm}
                    onChange={(e) =>
                      setNumericField(
                        "line_width_mm",
                        Number(e.target.value),
                        0.2,
                        1.2,
                        false,
                        "Print line width"
                      )
                    }
                  />
                </div>
                <div className="field-row">
                  <label
                    htmlFor="dp-print-layer-height"
                    title="Layer height used for top/bottom shell thickness calculation"
                  >
                    Layer Height (mm)
                  </label>
                  <input
                    id="dp-print-layer-height"
                    type="number"
                    min={0.08}
                    max={0.6}
                    step={0.02}
                    value={ps.layer_height_mm}
                    onChange={(e) =>
                      setNumericField(
                        "layer_height_mm",
                        Number(e.target.value),
                        0.08,
                        0.6,
                        false,
                        "Print layer height"
                      )
                    }
                  />
                </div>
              </div>
            </>
          )}

          {overrideCount > 0 && (
            <div className="print-overrides-bar">
              <span
                className="badge-pill info"
                title="Active per-part slicer overrides applied from FEA recommendations"
              >
                {overrideCount} part override{overrideCount === 1 ? "" : "s"} active
              </span>
              <button
                type="button"
                className="btn print-rec-mini-btn"
                aria-label="Clear all per-part print setting overrides"
                onClick={handleClearOverrides}
              >
                Clear Overrides
              </button>
            </div>
          )}

          {showHints && (
            <div className="print-settings-note">
              Adjusts printed-part shell stiffness and mass in structural and modal FEA. Per-part
              FEA recommendations appear under Deep results.
            </div>
          )}
        </div>
      </details>
    </div>
  );
};

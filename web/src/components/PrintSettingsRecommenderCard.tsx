import React from "react";
import { humanizeId } from "../utils/displayText";
import {
  PartPrintOverrideSpec,
  PartPrintRecommendation,
  PrintSettingSnapshot,
  PrintSettingsRecommendations,
  PrintSettingsSpec,
} from "../types";

export interface PrintSettingsRecommenderCardProps {
  recommendations: PrintSettingsRecommendations;
  currentPrintSettings?: PrintSettingsSpec;
  onApplyPartOverride: (
    partId: string,
    override: PartPrintOverrideSpec,
    partLabel: string
  ) => void;
  onApplyAllRecommended: () => void;
  onResetToDefault: () => void;
  embedded?: boolean;
}

function formatSnapshot(s: PrintSettingSnapshot): string {
  return `${s.walls}w/${s.top_bottom_layers}tb/${Math.round(s.infill_pct)}%`;
}

function snapshotsEqual(
  a: Pick<PrintSettingSnapshot, "walls" | "top_bottom_layers" | "infill_pct">,
  b: Pick<PrintSettingSnapshot, "walls" | "top_bottom_layers" | "infill_pct">
): boolean {
  return (
    a.walls === b.walls &&
    a.top_bottom_layers === b.top_bottom_layers &&
    Math.round(a.infill_pct) === Math.round(b.infill_pct)
  );
}

function formatSignedHz(v: number): string {
  if (!Number.isFinite(v) || Math.abs(v) < 0.05) return "0.0";
  return `${v > 0 ? "+" : ""}${v.toFixed(1)}`;
}

function formatSignedMass(v: number): string {
  if (!Number.isFinite(v) || Math.abs(v) < 0.5) return "0";
  return `${v > 0 ? "+" : ""}${Math.round(v)}`;
}

function freqDeltaClass(v: number): string {
  if (v >= 0.1) return "tag-ok";
  if (v <= -0.1) return "tag-bad";
  return "";
}

function formatZoneLabel(zone: string): string {
  switch (zone) {
    case "toolhead":
      return "Toolhead";
    case "gantry":
      return "Gantry";
    case "carriage":
      return "Carriage";
    case "brace":
      return "Brace";
    default:
      return humanizeId(zone);
  }
}

function partToOverride(part: PartPrintRecommendation): PartPrintOverrideSpec {
  return {
    walls: part.recommended.walls,
    top_bottom_layers: part.recommended.top_bottom_layers,
    infill_pct: part.recommended.infill_pct,
    line_width_mm: part.recommended.line_width_mm,
    layer_height_mm: part.recommended.layer_height_mm,
  };
}

export const PrintSettingsRecommenderCard: React.FC<PrintSettingsRecommenderCardProps> = ({
  recommendations,
  currentPrintSettings,
  onApplyPartOverride,
  onApplyAllRecommended,
  onResetToDefault,
  embedded = false,
}) => {
  const { summary, parts, recommended_overrides } = recommendations;
  const activeOverrides = currentPrintSettings?.part_overrides ?? {};
  const activeOverrideCount = Object.keys(activeOverrides).length;
  const hasRecommendedOverrides = Object.keys(recommended_overrides ?? {}).length > 0;

  const isDefaultState =
    (!currentPrintSettings || currentPrintSettings.mode === "asset_default") &&
    activeOverrideCount === 0;

  const allApplied =
    hasRecommendedOverrides &&
    Object.entries(recommended_overrides).every(([pid, rec]) => {
      const cur = activeOverrides[pid];
      return cur != null && snapshotsEqual(cur, rec);
    });

  const content = (
    <div className="print-rec-body">
      <div className="print-rec-kpi-grid">
        <div className="kpi-box">
          <span className="kpi-label">Printed Parts</span>
          <span className="kpi-value">{summary.printed_part_count}</span>
          <span className="kpi-sub">
            {summary.changed_part_count} recommended change
            {summary.changed_part_count === 1 ? "" : "s"}
          </span>
        </div>
        <div className="kpi-box">
          <span className="kpi-label">Predicted ΔX</span>
          <span className={`kpi-value ${freqDeltaClass(summary.predicted_delta_freq_x_hz)}`}>
            {formatSignedHz(summary.predicted_delta_freq_x_hz)} Hz
          </span>
          <span className="kpi-sub">Input-shaper X</span>
        </div>
        <div className="kpi-box">
          <span className="kpi-label">Predicted ΔY</span>
          <span className={`kpi-value ${freqDeltaClass(summary.predicted_delta_freq_y_hz)}`}>
            {formatSignedHz(summary.predicted_delta_freq_y_hz)} Hz
          </span>
          <span className="kpi-sub">Input-shaper Y</span>
        </div>
        <div className="kpi-box">
          <span className="kpi-label">ΔMass</span>
          <span className="kpi-value">{formatSignedMass(summary.total_delta_mass_g)} g</span>
          <span className="kpi-sub">Net printed mass</span>
        </div>
      </div>

      <div className="print-rec-actions">
        <button
          type="button"
          className="btn primary print-rec-action-btn"
          aria-label="Apply all recommended per-part print settings"
          disabled={!hasRecommendedOverrides || allApplied}
          onClick={onApplyAllRecommended}
        >
          {allApplied ? "All Recommended Applied" : "Apply All Recommended"}
        </button>
        <button
          type="button"
          className="btn print-rec-action-btn"
          aria-label="Reset print settings to asset default"
          disabled={isDefaultState}
          onClick={onResetToDefault}
        >
          Reset to Default
        </button>
      </div>

      <div className="print-rec-list">
        {parts.map((part) => {
          const displayLabel = part.label || humanizeId(part.part_id);
          const changed = !snapshotsEqual(part.current, part.recommended);
          const appliedOverride = activeOverrides[part.part_id];
          const isApplied =
            (appliedOverride != null && snapshotsEqual(appliedOverride, part.recommended)) ||
            !changed;

          return (
            <div key={part.part_id} className="print-rec-row">
              <div className="print-rec-row-head">
                <div className="print-rec-part-title">
                  <span className="print-rec-part-name">{displayLabel}</span>
                  <span
                    className={`badge-pill ${part.is_moving ? "warn" : ""}`}
                    title={
                      part.is_moving
                        ? "Moving mass: extra walls add inertia to XY acceleration"
                        : "Stationary structural part: stiffness gains have no moving-mass penalty"
                    }
                  >
                    {formatZoneLabel(part.zone)} · {part.is_moving ? "Moving" : "Stationary"}
                  </span>
                </div>
                <button
                  type="button"
                  className="btn print-rec-mini-btn"
                  aria-label={`Apply recommended print settings for ${displayLabel}`}
                  disabled={isApplied}
                  onClick={() =>
                    onApplyPartOverride(part.part_id, partToOverride(part), displayLabel)
                  }
                >
                  {isApplied ? "Applied" : "Apply"}
                </button>
              </div>

              <div className="print-rec-meta">
                <span>
                  {part.material_name || humanizeId(part.material_id)} · E₃/E₁{" "}
                  {(part.e3_ratio * 100).toFixed(0)}%
                </span>
                <span className="print-rec-settings-diff">
                  {changed ? (
                    <>
                      <span>{formatSnapshot(part.current)}</span>
                      <span className="print-rec-arrow">→</span>
                      <span className="tag-ok">{formatSnapshot(part.recommended)}</span>
                    </>
                  ) : (
                    <span>{formatSnapshot(part.current)}</span>
                  )}
                </span>
              </div>

              <div className="print-rec-metrics">
                <span title="Strain energy share and kinetic energy share from modal/static FEA">
                  SE {part.strain_energy_pct.toFixed(1)}% · KE {part.kinetic_energy_pct.toFixed(1)}%
                </span>
                <span title="Predicted input-shaper frequency and mass change">
                  <span className={freqDeltaClass(part.predicted_delta_freq_x_hz)}>
                    ΔX {formatSignedHz(part.predicted_delta_freq_x_hz)}
                  </span>
                  {" / "}
                  <span className={freqDeltaClass(part.predicted_delta_freq_y_hz)}>
                    ΔY {formatSignedHz(part.predicted_delta_freq_y_hz)} Hz
                  </span>
                  {" · "}
                  <span>{formatSignedMass(part.delta_mass_g)} g</span>
                </span>
              </div>

              {part.rationale && <div className="print-rec-rationale">{part.rationale}</div>}
            </div>
          );
        })}
      </div>
    </div>
  );

  if (embedded) return content;

  return (
    <div className="section-card">
      <div className="section-title">
        <span>Printed Part Slicer Recommender</span>
        <span
          className={`badge-pill ${summary.changed_part_count > 0 ? "info" : "ok"}`}
          title="FEA-driven wall, top/bottom, and infill recommendations per printed part"
        >
          {summary.changed_part_count > 0
            ? `${summary.changed_part_count} of ${summary.printed_part_count} tunable`
            : `${summary.printed_part_count} optimal`}
        </span>
      </div>
      {content}
    </div>
  );
};

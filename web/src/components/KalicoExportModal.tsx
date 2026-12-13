import React, { useCallback, useEffect, useRef, useState } from "react";
import { LatestRequest, matchingResult } from "../utils/latestRequest";
import { KalicoStateShapeExportResult, PrinterSpecData } from "../types";
import {
  focusDialogOnOpen,
  restoreFocusSafely,
  trapDialogTabKey,
} from "../utils/a11y";

export interface KalicoExportModalProps {
  open: boolean;
  spec: PrinterSpecData;
  onClose: () => void;
}

const SHAPER_PROFILE_OPTIONS: Array<{ value: string; label: string }> = [
  { value: "auto", label: "Auto (smooth_flatness on AWD/FOC CoreXY, smooth_mzv otherwise)" },
  { value: "smooth_flatness", label: "smooth_flatness (Kalico inverse-model)" },
  { value: "smooth_mzv", label: "smooth_mzv (Kalico)" },
  { value: "smooth_zv", label: "smooth_zv (Kalico)" },
  { value: "smooth_ei", label: "smooth_ei (Kalico)" },
  { value: "mzv", label: "mzv (Classic)" },
  { value: "zv", label: "zv (Classic)" },
  { value: "ei", label: "ei (Classic)" },
];

export const KalicoExportModal: React.FC<KalicoExportModalProps> = ({
  open,
  spec,
  onClose,
}) => {
  const [shaperProfile, setShaperProfile] = useState<string>("auto");
  const [includeZSweep, setIncludeZSweep] = useState<boolean>(false);
  const [blendTimeS, setBlendTimeS] = useState<string>("0.020");
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [completed, setCompleted] = useState<{ key: string; data: KalicoStateShapeExportResult } | null>(null);
  const requestKey = JSON.stringify([spec, shaperProfile, includeZSweep, blendTimeS]);
  const result = matchingResult(completed, requestKey);
  const [copied, setCopied] = useState<boolean>(false);

  const dialogRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const openerRef = useRef<HTMLElement | null>(null);
  const requests = useRef(new LatestRequest()).current;

  useEffect(() => {
    if (!open) return;
    if (typeof document !== "undefined") {
      openerRef.current = document.activeElement as HTMLElement | null;
      focusDialogOnOpen(dialogRef.current, closeBtnRef.current);
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key === "Tab" && dialogRef.current) {
        trapDialogTabKey(e, dialogRef.current);
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      restoreFocusSafely(openerRef.current);
    };
  }, [open, onClose]);

  const runExport = useCallback(async () => {
    const controller = requests.start();
    setCompleted(null);

    const parsedBlend = Number(blendTimeS);
    if (!Number.isFinite(parsedBlend) || parsedBlend < 0.005 || parsedBlend > 0.2) {
      setLoading(false);
      setError("Enter a blend time from 0.005 to 0.2 seconds.");
      return;
    }

    setLoading(true);
    setError(null);
    setCopied(false);

    try {
      const resp = await fetch("/api/export-kalico", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          spec,
          shaper_profile: shaperProfile,
          include_z_sweep: includeZSweep,
          blend_time_s: parsedBlend,
        }),
        signal: controller.signal,
      });
      if (!resp.ok) {
        let detail = `Export failed (HTTP ${resp.status})`;
        try {
          const errBody = await resp.json();
          if (errBody?.detail) detail = String(errBody.detail);
        } catch {
          // ignore non-JSON error body
        }
        throw new Error(detail);
      }
      const data = (await resp.json()) as KalicoStateShapeExportResult;
      if (requests.current(controller)) {
        setCompleted({ key: requestKey, data });
      }
    } catch (err) {
      if (!requests.current(controller) || (err as Error)?.name === "AbortError") return;
      setError((err as Error)?.message || "Failed to export Kalico config.");
    } finally {
      if (requests.current(controller)) {
        setLoading(false);
      }
    }
  }, [spec, shaperProfile, includeZSweep, blendTimeS, requestKey, requests]);

  useEffect(() => {
    if (!open) {
      requests.clear();
      setCompleted(null);
      return;
    }
    void runExport();
    return () => {
      requests.clear();
    };
  }, [open, requests, runExport]);

  const handleCopy = async () => {
    if (!result?.config_text) return;
    try {
      await navigator.clipboard.writeText(result.config_text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      setError("Clipboard copy failed. Select the config text below and copy manually.");
    }
  };

  const handleDownload = () => {
    if (!result?.config_text) return;
    const safeName = (result.printer_name || spec.name || "printer")
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, "_")
      .replace(/^_+|_+$/g, "");
    const blob = new Blob([result.config_text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${safeName || "printer"}_kalico_shaping.cfg`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  if (!open) return null;

  const isBedslinger = (result?.architecture ?? spec.architecture ?? "")
    .toLowerCase()
    .includes("bedslinger");
  const isCoreXy = (result?.architecture ?? spec.architecture ?? "")
    .toLowerCase()
    .includes("corexy");
  const gridRows = result?.freq_x_grid_hz?.length ?? 0;
  const gridCols = result?.freq_x_grid_hz?.[0]?.length ?? 0;

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        tabIndex={-1}
        className="modal-card kalico-export-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="kalico-export-title"
      >
        <div className="modal-header">
          <div>
            <h2 id="kalico-export-title" className="modal-title">
              Export Kalico State- &amp; Shape-Aware Config
            </h2>
            <p className="base-kit-subtitle">
              Ready-to-paste <code>[input_shaper]</code>, <code>[belt_frequency_map]</code>, and{" "}
              <code>[shape_aware_shaping]</code> derived from 3D FEA for{" "}
              <strong>{spec.name}</strong>.
            </p>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="btn modal-close-btn"
            aria-label="Close Kalico config exporter"
            onClick={onClose}
          >
            ✕
          </button>
        </div>

        <div className="kalico-export-body">
          <div className="kalico-export-controls">
            <div className="kalico-export-field kalico-export-field-grow">
              <label htmlFor="kalico-shaper-profile">Shaper profile</label>
              <select
                id="kalico-shaper-profile"
                value={shaperProfile}
                onChange={(e) => setShaperProfile(e.target.value)}
                disabled={loading}
              >
                {SHAPER_PROFILE_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="kalico-export-field kalico-export-field-narrow">
              <label htmlFor="kalico-blend-time">Blend time (s)</label>
              <input
                id="kalico-blend-time"
                type="number"
                min={0.005}
                max={0.2}
                step={0.005}
                value={blendTimeS}
                onChange={(e) => setBlendTimeS(e.target.value)}
                disabled={loading}
              />
            </div>

            <label className="kalico-export-check" htmlFor="kalico-include-z-sweep">
              <input
                id="kalico-include-z-sweep"
                type="checkbox"
                checked={includeZSweep}
                onChange={(e) => setIncludeZSweep(e.target.checked)}
                disabled={loading}
              />
              <span>Include 3-height Z sweep</span>
            </label>
          </div>

          {error && <div className="diag-item bad">{error}</div>}

          {loading && !result && (
            <div className="kalico-export-loading">
              Solving 3D FEA spatial grid and generating Kalico config…
            </div>
          )}

          {result && (
            <>
              <div className="kalico-export-metrics">
                <div className="kalico-export-metric">
                  <span className="kpi-label">Ref X / Y</span>
                  <span className="kalico-export-metric-val">
                    {result.freq_x_hz.toFixed(1)} / {result.freq_y_hz.toFixed(1)} Hz
                  </span>
                  <span className="kalico-export-metric-sub">
                    {result.shaper_type_x}
                  </span>
                </div>

                <div className="kalico-export-metric">
                  <span className="kpi-label">Spatial Spread</span>
                  <span className="kalico-export-metric-val">
                    ±{result.spatial_spread_pct.toFixed(1)}%
                  </span>
                  <span className="kalico-export-metric-sub">
                    {gridCols}×{gridRows} XY grid
                    {result.z_points_mm ? ` · ${result.z_points_mm.length}-pt Z` : ""}
                  </span>
                </div>

                <div className="kalico-export-metric">
                  <span className="kpi-label">Cross-Coupling</span>
                  <span className="kalico-export-metric-val">
                    {isCoreXy
                      ? `${(result.corexy_cross_coupling_gain * 100).toFixed(1)}%`
                      : "N/A"}
                  </span>
                  <span className="kalico-export-metric-sub">
                    {isCoreXy
                      ? result.corexy_cross_coupling_gain > 0
                        ? "CoreXY off-diag active"
                        : "Below 4% threshold"
                      : result.architecture}
                  </span>
                </div>

                <div className="kalico-export-metric">
                  <span className="kpi-label">
                    {isBedslinger ? "Bed Y Mass" : "Secondary Modes"}
                  </span>
                  <span className="kalico-export-metric-val">
                    {isBedslinger && result.bed_mass_y_g !== null
                      ? `${result.bed_mass_y_g.toFixed(0)} g`
                      : result.secondary_mode_freq_x_hz || result.secondary_mode_freq_y_hz
                        ? `${result.secondary_mode_freq_x_hz ? `${result.secondary_mode_freq_x_hz.toFixed(0)}` : "—"} / ${result.secondary_mode_freq_y_hz ? `${result.secondary_mode_freq_y_hz.toFixed(0)}` : "—"} Hz`
                        : "None detected"}
                  </span>
                  <span className="kalico-export-metric-sub">
                    {isBedslinger
                      ? "mass_accel_scaling: True"
                      : result.secondary_mode_freq_x_hz || result.secondary_mode_freq_y_hz
                        ? "Tall-Z / dual-mode guard"
                        : "Single-mode dominant"}
                  </span>
                </div>
              </div>

              <div className="field-row">
                <label htmlFor="kalico-export-cfg-text">
                  Generated Kalico <code>printer.cfg</code> snippet
                </label>
                <textarea
                  id="kalico-export-cfg-text"
                  className="kalico-export-textarea"
                  rows={14}
                  readOnly
                  value={result.config_text}
                />
              </div>
            </>
          )}
        </div>

        <div className="modal-footer kalico-export-footer">
          <div className="kalico-export-footer-note">
            {loading ? "Updating…" : result ? "Paste into printer.cfg, then run BELT_STATE_CALIBRATE APPLY=1 SAVE=1." : "No current configuration."}
          </div>
          <div className="kalico-export-footer-actions">
            <button
              type="button"
              className="btn"
              onClick={handleCopy}
              disabled={!result || loading}
            >
              {copied ? "Copied ✓" : "Copy Config"}
            </button>
            <button
              type="button"
              className="btn primary"
              onClick={handleDownload}
              disabled={!result || loading}
            >
              Download .cfg
            </button>
            <button type="button" className="btn" onClick={onClose}>
              Close
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

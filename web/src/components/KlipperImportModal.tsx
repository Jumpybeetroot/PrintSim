import React, { useEffect, useMemo, useRef, useState } from "react";
import { PrinterSpecData } from "../types";
import {
  focusDialogOnOpen,
  restoreFocusSafely,
  trapDialogTabKey,
} from "../utils/a11y";
import { buildKlipperImportPreview } from "../utils/klipperImport";

export interface KlipperImportModalProps {
  open: boolean;
  baseSpec: PrinterSpecData | null;
  onApplySpec: (nextSpec: PrinterSpecData, changeLabel?: string) => void;
  onClose: () => void;
  initialConfigText?: string;
  initialMeasuredText?: string;
}

const SAMPLE_PRINTER_CFG = `[printer]
kinematics: corexy
max_velocity: 450
max_accel: 12000
square_corner_velocity: 5.0

[stepper_x]
rotation_distance: 40
position_max: 300

[stepper_y]
rotation_distance: 40
position_max: 300

[stepper_z]
position_max: 250

[tmc2209 stepper_x]
run_current: 1.4

[extruder]
nozzle_diameter: 0.4
filament_diameter: 1.75

[input_shaper]
shaper_type_x: mzv
shaper_freq_x: 56.4
shaper_type_y: ei
shaper_freq_y: 44.2
`;

export const KlipperImportModal: React.FC<KlipperImportModalProps> = ({
  open,
  baseSpec,
  onApplySpec,
  onClose,
  initialConfigText = "",
  initialMeasuredText = "",
}) => {
  const [configText, setConfigText] = useState<string>(initialConfigText);
  const [measuredText, setMeasuredText] = useState<string>(initialMeasuredText);
  const [fileName, setFileName] = useState<string | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);

  const dialogRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const openerRef = useRef<HTMLElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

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

  const preview = useMemo(() => {
    if (!baseSpec || !configText.trim()) return null;
    return buildKlipperImportPreview(configText, baseSpec, measuredText);
  }, [baseSpec, configText, measuredText]);

  const handleFileChange = async (file: File | null | undefined) => {
    if (!file) return;
    try {
      const text = await file.text();
      if (!text.trim()) {
        setFileError("Selected printer.cfg file is empty.");
        return;
      }
      setFileError(null);
      setFileName(file.name);
      setConfigText(text);
    } catch {
      setFileError("Failed to read printer.cfg file.");
    }
  };

  if (!open) return null;

  const changedCount = preview
    ? preview.extractedFields.filter((f) => f.changed).length
    : 0;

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
        className="modal-card klipper-import-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="klipper-import-title"
      >
        <div className="modal-header">
          <div>
            <h2 id="klipper-import-title" className="modal-title">
              Import Klipper printer.cfg
            </h2>
            <p className="base-kit-subtitle">
              Apply file settings to <strong>{baseSpec?.name ?? "your current printer"}</strong>.
              Missing hardware details keep their current values.
            </p>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="btn modal-close-btn"
            aria-label="Close Klipper config importer"
            onClick={onClose}
          >
            ✕
          </button>
        </div>

        <div className="klipper-import-body">
          <div className="klipper-import-toolbar">
            <div className="klipper-import-toolbar-left">
              <button
                type="button"
                className="btn"
                onClick={() => fileInputRef.current?.click()}
              >
                Choose printer.cfg…
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".cfg,.conf,.ini,.txt"
                aria-label="Upload Klipper printer.cfg file"
                className="sr-only"
                onChange={(e) => {
                  void handleFileChange(e.target.files?.[0]);
                  e.target.value = "";
                }}
              />
              <button
                type="button"
                className="btn"
                onClick={() => {
                  setFileError(null);
                  setFileName("sample_printer.cfg");
                  setConfigText(SAMPLE_PRINTER_CFG);
                }}
              >
                Load Sample Config
              </button>
              {fileName && <span className="badge-pill">{fileName}</span>}
            </div>
            {configText && (
              <button
                type="button"
                className="chip-btn"
                onClick={() => {
                  setConfigText("");
                  setMeasuredText("");
                  setFileName(null);
                  setFileError(null);
                }}
              >
                Clear
              </button>
            )}
          </div>

          {fileError && <div className="diag-item bad">{fileError}</div>}

          {preview && (
            <div className="gw-import-summary" role="status">
              <strong>{changedCount} changed · {preview.omittedFields.length} missing from file</strong>
              {preview.extractedFields.filter((field) => field.changed).map((field) => (
                <div key={field.fieldPath}>{field.label} · {field.before} → {field.after}</div>
              ))}
              {preview.omittedFields.length > 0 && (
                <p className="gw-hint">
                  Check {preview.omittedFields.map((field) => field.label.toLowerCase()).join(", ")}.
                </p>
              )}
            </div>
          )}

          <div className="field-row">
            <label htmlFor="klipper-cfg-textarea">Klipper printer.cfg contents</label>
            <textarea
              id="klipper-cfg-textarea"
              className="klipper-cfg-textarea"
              rows={preview ? 3 : 7}
              placeholder="Paste your Klipper printer.cfg here (including any #*# SAVE_CONFIG block)..."
              value={configText}
              onChange={(e) => setConfigText(e.target.value)}
            />
          </div>

          <details className="sub-accordion">
            <summary>
              <span>Measured SHAPER_CALIBRATE output (optional)</span>
              <span className="sub-accordion-tag">
                {preview?.measuredResonance.present ? "Measured loaded" : "Not provided"}
              </span>
            </summary>
            <div className="field-row klipper-measured-row">
              <label htmlFor="klipper-measured-textarea">
                Paste SHAPER_CALIBRATE console output (kept separate from [input_shaper])
              </label>
              <textarea
                id="klipper-measured-textarea"
                className="klipper-cfg-textarea"
                rows={3}
                placeholder="e.g. Recommended shaper_type_x = mzv, shaper_freq_x = 58.2"
                value={measuredText}
                onChange={(e) => setMeasuredText(e.target.value)}
              />
            </div>
          </details>

          {preview && (
            <>
              {preview.warnings.length > 0 && (
                <div className="diag-item warn">{preview.warnings.join(" ")}</div>
              )}

              {/* Configured vs Measured Shaper Separation */}
              <div className="sub-block klipper-shaper-split">
                <div className="sub-block-title">Configured vs. Measured Shaper Frequency</div>
                <div className="klipper-shaper-grid">
                  <div className="klipper-shaper-col" data-shaper-source="configured">
                    <div className="klipper-shaper-col-head">
                      <strong>Configured ([input_shaper])</strong>
                      <span className="badge-pill info" data-source="config_imported">From file</span>
                      <span className="badge-pill warn">Not Measured</span>
                    </div>
                    {preview.configuredShaper.present ? (
                      <div className="klipper-shaper-vals">
                        <div>
                          X:{" "}
                          {preview.configuredShaper.x
                            ? `${(preview.configuredShaper.x.shaperType ?? "—").toUpperCase()} @ ${
                                preview.configuredShaper.x.shaperFreqHz != null
                                  ? `${preview.configuredShaper.x.shaperFreqHz.toFixed(1)} Hz`
                                  : "—"
                              }`
                            : "Not set"}
                        </div>
                        <div>
                          Y:{" "}
                          {preview.configuredShaper.y
                            ? `${(preview.configuredShaper.y.shaperType ?? "—").toUpperCase()} @ ${
                                preview.configuredShaper.y.shaperFreqHz != null
                                  ? `${preview.configuredShaper.y.shaperFreqHz.toFixed(1)} Hz`
                                  : "—"
                              }`
                            : "Not set"}
                        </div>
                      </div>
                    ) : (
                      <div className="klipper-shaper-empty">
                        No [input_shaper] block found in printer.cfg.
                      </div>
                    )}
                    <div className="klipper-shaper-note">{preview.configuredShaper.note}</div>
                  </div>

                  <div className="klipper-shaper-col" data-shaper-source="measured">
                    <div className="klipper-shaper-col-head">
                      <strong>Measured (ADXL / SHAPER_CALIBRATE)</strong>
                      <span
                        className={`badge-pill ${
                          preview.measuredResonance.present ? "ok" : ""
                        }`}
                      >
                        {preview.measuredResonance.present ? "auto_fitted" : "No measurement"}
                      </span>
                    </div>
                    {preview.measuredResonance.present ? (
                      <div className="klipper-shaper-vals">
                        <div>
                          X:{" "}
                          {preview.measuredResonance.x
                            ? `${(preview.measuredResonance.x.recommendedShaper ?? "—").toUpperCase()} @ ${
                                preview.measuredResonance.x.recommendedFreqHz != null
                                  ? `${preview.measuredResonance.x.recommendedFreqHz.toFixed(1)} Hz`
                                  : "—"
                              }`
                            : "Not provided"}
                        </div>
                        <div>
                          Y:{" "}
                          {preview.measuredResonance.y
                            ? `${(preview.measuredResonance.y.recommendedShaper ?? "—").toUpperCase()} @ ${
                                preview.measuredResonance.y.recommendedFreqHz != null
                                  ? `${preview.measuredResonance.y.recommendedFreqHz.toFixed(1)} Hz`
                                  : "—"
                              }`
                            : "Not provided"}
                        </div>
                      </div>
                    ) : (
                      <div className="klipper-shaper-empty">
                        No measured resonance export provided. Configured frequencies are never
                        promoted to measured resonances.
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {/* Extracted Fields Table */}
              <div className="sub-block">
                <div className="klipper-section-head">
                  <span className="sub-block-title">Extracted Config Fields</span>
                  <span className="badge-pill info">
                    {preview.extractedFields.length} parsed · {changedCount} changed
                  </span>
                </div>
                {preview.extractedFields.length > 0 ? (
                  <div className="adxl-fit-table-wrap">
                    <table className="adxl-fit-table">
                      <thead>
                        <tr>
                          <th>Field</th>
                          <th>Source</th>
                          <th>Before → After</th>
                        </tr>
                      </thead>
                      <tbody>
                        {preview.extractedFields.map((field) => (
                          <tr key={field.fieldPath}>
                            <td>
                              <div className="adxl-fit-param">{field.label}</div>
                              {field.sourceSection && (
                                <div className="adxl-fit-reason">
                                  {field.sourceSection} {field.sourceKey}
                                </div>
                              )}
                            </td>
                            <td>
                              <span
                                className={`badge-pill ${
                                  field.provenance === "config_imported" ? "info" : ""
                                }`}
                              >
                                {field.provenance === "config_imported" ? "From file" : "Current build"}
                              </span>
                            </td>
                            <td className="adxl-fit-vals">
                              <span className="adxl-fit-before">{field.before}</span>
                              <span className="adxl-fit-arrow">→</span>
                              <span className="adxl-fit-after">{field.after}</span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div className="klipper-shaper-empty">
                    No mappable PrinterSpec fields detected in this config.
                  </div>
                )}
              </div>

              {/* Omitted Fields List */}
              {preview.omittedFields.length > 0 && (
                <details className="sub-accordion" open>
                  <summary>
                    <span>Missing from file</span>
                    <span className="sub-accordion-tag" data-source="kit_default">
                      {preview.omittedFields.length} to check
                    </span>
                  </summary>
                  <div className="klipper-omitted-list">
                    {preview.omittedFields.map((om) => (
                      <div key={om.fieldPath} className="klipper-omitted-row">
                        <div className="klipper-omitted-head">
                          <strong>{om.label}</strong>
                          <span className="badge-pill">{om.fieldPath === "measured_resonance" ? "No measurement" : "Current build"}</span>
                        </div>
                        <div className="klipper-omitted-reason">{om.reason}</div>
                      </div>
                    ))}
                  </div>
                </details>
              )}
            </>
          )}
        </div>

        <div className="base-kit-footer">
          <span className="base-kit-tip">
            {baseSpec?.name ?? "Your current printer"} · Only settings from the file will change.
          </span>
          <div className="klipper-footer-actions">
            <button type="button" className="btn" onClick={onClose}>
              Cancel
            </button>
            <button
              type="button"
              className="btn primary"
              disabled={!preview || preview.extractedFields.length === 0}
              onClick={() => {
                if (!preview) return;
                onApplySpec(preview.proposedSpec, "Imported Klipper printer.cfg");
                onClose();
              }}
            >
              Apply Imported Config
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

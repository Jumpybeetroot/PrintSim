import React from "react";
import type { VirtualPrintReport } from "../types";
import { INSPECTION_TOLERANCES_UM, type PrintChannel, type PrintMap } from "../utils/printDefects";
import "../styles/printDefects.css";

const channels = [
  ["ringing", "Ringing", "Vibration amplitude on entering each printed move"],
  ["dimensions", "Dimensions", "Estimated local dimensional error at corners"],
  ["flow", "Flow", "Volumetric flow demand on each printed move"],
  ["surface", "Surface", "Under-extrusion, cooling and drive risk"],
] as const;

const mm = (n?: number) => n == null ? "—" : n > 0 && n < 0.1 ? "<0.1 mm" : n.toFixed(1) + " mm";
const um = (n?: number) => n == null ? "—" : n > 0 && n < 0.1 ? "<0.1 µm" : Number(n.toFixed(1)) + " µm";
const flow = (n?: number) => n == null ? "—" : n > 0 && n < 0.1 ? "<0.1 mm³/s" : n.toFixed(1) + " mm³/s";

interface Props {
  modeControls?: React.ReactNode;
  report: VirtualPrintReport | null;
  map: PrintMap | null;
  channel: PrintChannel;
  layerLimit: number;
  flowCapacityMm3S?: number;
  onToleranceChange: (toleranceUm: number) => void;
  onChannelChange: (value: PrintChannel) => void;
  onLayerChange: (layer: number) => void;
  onFocus: () => void;
  onOpenSource?: (line: number) => void;
}

export function PrintDefectHud({
  modeControls, report, map, channel, layerLimit, flowCapacityMm3S,
  onToleranceChange, onChannelChange, onLayerChange, onFocus, onOpenSource,
}: Props) {
  // Keep the focused mode button mounted while replacing the map.
  if (!report || !map) {
    return <section className="hud-card print-map" aria-label="Print setup">{modeControls}</section>;
  }
  const lastLayer = Math.max(0, report.layer_count - 1);
  const layer = Math.min(lastLayer, layerLimit);
  const peak = map.peak;
  const sourceLine = peak?.move.source_line;
  const peakLabel = channel === "surface" ? "Longest flow excess" : channel === "flow" ? "Highest move" :
    channel === "ringing" ? "Peak oscillation" : "Max corner error";
  const scaleLabel = channel === "dimensions" ? "Corner offset" : channel === "ringing" ?
    "Entry amplitude" : map.meanFlow ? "Move mean" : "Move peak";
  const formatValue = channel === "surface" ? mm : channel === "flow" ? flow : um;
  const jobExceedances = report.corner_exceedances?.[String(map.toleranceUm)];
  const status = report.quality_score_status;
  if (!report.segments.length || !report.extrusion_moves) {
    return (
      <section className="hud-card print-map" aria-label="Predicted print defects">
        {modeControls}
        <div>No deposited path to show. Run a print with extrusion moves.</div>
      </section>
    );
  }
  return (
    <section className="hud-card print-map" aria-label="Predicted print defects">
      {modeControls}
      <div className="print-map-row">
        <div className="print-map-channels" role="group" aria-label="Defect channel">
          {channels.map(([key, label, title]) => (
            <button
              type="button"
              key={key}
              className={channel === key ? "hud-pill active" : "hud-pill"}
              aria-pressed={channel === key}
              onClick={() => onChannelChange(key)}
              title={title}
            >{label}</button>
          ))}
        </div>
        <button
          className="hud-pill print-map-fit"
          type="button"
          onClick={onFocus}
          disabled={!map.traces.length}
          title="Frame the visible print in the 3D view"
        >Fit print</button>
      </div>
      <div className="print-map-row">
        <label className="print-map-layers">
          Through layer {layer + 1} / {lastLayer + 1}
          <input
            type="range"
            min={0}
            max={lastLayer}
            value={layer}
            aria-valuetext={`Layer ${layer + 1} of ${lastLayer + 1}`}
            disabled={!lastLayer}
            onChange={(event) => onLayerChange(Number(event.target.value))}
          />
        </label>
      </div>
      {channel === "dimensions" && (
        <div className="print-map-row">
          <label className="print-map-limit">
            Tolerance
            <select
              aria-label="Corner inspection tolerance"
              value={map.toleranceUm}
              onChange={(event) => onToleranceChange(Number(event.target.value))}
              title="Inspection only. Changing the tolerance leaves the input shaper and print score unchanged."
            >
              {INSPECTION_TOLERANCES_UM.map((value) => (
                <option key={value} value={value}>{value} µm</option>
              ))}
            </select>
          </label>
          <strong aria-live="polite">
            {jobExceedances != null ? jobExceedances + " over in job" :
              map.legacy ? "Job count unavailable" : map.shownAboveTolerance + " over on screen"}
          </strong>
        </div>
      )}
      <div className="print-map-readout" aria-live="polite">
        {channel !== "surface" && map.scaleMax > 0 && (
          <div className="print-map-scale">
            <span>{scaleLabel}</span>
            <span>0</span>
            <span className="legend-gradient" aria-hidden="true" />
            <span>{formatValue(map.scaleMax)}</span>
          </div>
        )}
        {channel === "surface" ? (
          <>
            <div className="print-map-row">
              <span className="print-map-red">━ Under-extrusion</span>
              <span className="print-map-blue">━ Short layer</span>
              <span className="print-map-purple">━ Skip / slip</span>
            </div>
            <div>Job estimate · {mm(report.underextrusion_length_mm)} above flow capacity · {report.cooling_warning_layers} short layers</div>
          </>
        ) : channel === "ringing" ? (
          <>
            <div>
              <span>Thick line above {um(report.ringing_visible_threshold_um)}</span>
              {" · "}{mm(report.ringing_length_mm)} across job
            </div>
            <div>90% decay at mean speed · X {mm(report.x_ring_decay_90_mm)} · Y {mm(report.y_ring_decay_90_mm)}</div>
          </>
        ) : channel === "flow" ? (
          <div>Hotend capacity {flow(flowCapacityMm3S)} · Job peak {flow(report.peak_volumetric_flow_mm3_s)}</div>
        ) : (
          <>
            <div>Large squares exceed tolerance · Job peak {um(report.max_corner_smoothing_um)}</div>
            <div>Inspection only · Shaper limit {um(report.corner_smoothing_limit_um)}</div>
          </>
        )}
        {peak ? (
          <div className="print-map-row" aria-live="polite">
            <strong>■ {peakLabel} {formatValue(peak.value)}{layer < lastLayer && " in view"}
              {channel === "ringing" && <> · {mm(peak.move.ringing_visible_length_mm)} on move</>}
            </strong>
            <span>Layer {peak.move.layer_index + 1} ·{" "}
              {sourceLine == null ? `Move ${peak.move.index}` : onOpenSource && sourceLine > 0 ? (
                <button type="button" className="print-source-line" onClick={() => onOpenSource(sourceLine)}
                  title="Show this move in the Engineer G-code editor">
                  G-code line {sourceLine}
                </button>
              ) : `G-code line ${sourceLine}`}
            </span>
          </div>
        ) : !map.traces.length ? (
          <div>No sampled extrusion through this layer.</div>
        ) : !map.legacy && (
          <div>{channel === "surface" ? "No flow excess" : channel === "ringing" ? "Zero entry amplitude" :
            channel === "flow" ? "Zero flow" : "No corner offset"} on shown paths.</div>
        )}
      </div>
      <div className="print-map-note">
        Model estimate
        {map.sampled && <> · Sampled {report.segments.length} of {report.total_moves} moves</>}
        {report.toolpath_intervals_approximate && " · Approximate spans"}
        {map.legacy && " · Legacy flags only. Run again for distances."}
        {status === "partial_coverage" && " · Partial G-code coverage"}
        {status === "infeasible_motion" && <strong> · Motion infeasible. Commanded path only.</strong>}
        {!!report.out_of_bounds_issues.length && <strong> · Outside build volume</strong>}
      </div>
    </section>
  );
}

import React, { useEffect, useMemo, useRef, useState } from "react";
import type { ShakeTuneAxisSensorVsNozzle, ShakeTuneDiagnosticsData } from "../types";
import { humanizeId } from "../utils/displayText";

export interface ShakeTuneDiagnosticsCardProps {
  diagnostics: ShakeTuneDiagnosticsData;
  changed?: boolean;
}

function useContainerWidth(ref: React.RefObject<HTMLDivElement | null>, fallback = 316): number {
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const w = Math.floor(el.getBoundingClientRect().width);
      if (w >= 160) setWidth(w);
    };
    update();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return width;
}

function healthBandTone(band: string): "ok" | "warn" | "bad" {
  const b = (band || "").toLowerCase();
  if (b.includes("excellent") || b.includes("good") || b.includes("healthy")) return "ok";
  if (b.includes("fair") || b.includes("moderate") || b.includes("acceptable")) return "warn";
  return "bad";
}

function noiseStatusTone(status: string): "ok" | "warn" | "bad" {
  if (status === "fine") return "ok";
  if (status === "high") return "warn";
  return "bad";
}

function severityTone(sev: string): "bad" | "warn" | "info" {
  if (sev === "critical") return "bad";
  if (sev === "warning") return "warn";
  return "info";
}

function severityLabel(sev: string): string {
  if (sev === "critical") return "Critical";
  if (sev === "warning") return "Warning";
  return "Note";
}

function residualLabel(axis: ShakeTuneAxisSensorVsNozzle): string {
  if (axis.residual_spectrum_source === "unavailable") return "Residual unavailable";
  const label = axis.residual_spectrum_source === "sensor_proxy" ? "Sensor-estimated residual" : "Nozzle residual";
  return `${label} ${axis.nozzle_ringing_with_sensor_shaper_pct.toFixed(1)}%`;
}

export const ShakeTuneDiagnosticsCard: React.FC<ShakeTuneDiagnosticsCardProps> = ({
  diagnostics,
  changed,
}) => {
  const { compare_belts: belts, axes_map: axesMap, sensor_vs_nozzle: svn, active_issues: issues } =
    diagnostics;

  const chartWrapRef = useRef<HTMLDivElement | null>(null);
  const svgW = useContainerWidth(chartWrapRef, 316);
  const svgH = 148;
  const padL = 32;
  const padR = 10;
  const padT = 10;
  const padB = 24;
  const plotW = Math.max(80, svgW - padL - padR);
  const plotH = Math.max(40, svgH - padT - padB);

  const beltSvg = useMemo(() => {
    const freqs = belts.freqs_hz || [];
    const aVals = belts.belt_a_psd || [];
    const bVals = belts.belt_b_psd || [];
    if (!freqs.length || freqs.length !== aVals.length || freqs.length !== bVals.length) {
      return null;
    }
    const fMin = freqs[0];
    const fMax = Math.max(fMin + 10, freqs[freqs.length - 1]);
    let yMax = 1;
    for (let i = 0; i < freqs.length; i++) {
      if (aVals[i] > yMax) yMax = aVals[i];
      if (bVals[i] > yMax) yMax = bVals[i];
    }
    const xOf = (f: number) => padL + ((f - fMin) / (fMax - fMin)) * plotW;
    const yOf = (v: number) => padT + plotH - (Math.max(0, v) / yMax) * plotH;

    const pathOf = (vals: number[]) =>
      vals
        .map((v, i) => `${i === 0 ? "M" : "L"}${xOf(freqs[i]).toFixed(1)},${yOf(v).toFixed(1)}`)
        .join(" ");

    const xTicks: number[] = [];
    const step = fMax - fMin > 140 ? 40 : 25;
    for (let f = Math.ceil(fMin / step) * step; f <= fMax; f += step) {
      xTicks.push(f);
    }

    return {
      pathA: pathOf(aVals),
      pathB: pathOf(bVals),
      xTicks,
      xOf,
      yMax,
    };
  }, [belts.freqs_hz, belts.belt_a_psd, belts.belt_b_psd, plotW, plotH]);

  const statX = axesMap.stationary_noise_xyz_mm_s2?.[0] ?? 0;
  const statY = axesMap.stationary_noise_xyz_mm_s2?.[1] ?? 0;
  const statZ = axesMap.stationary_noise_xyz_mm_s2?.[2] ?? 0;
  const statMean = (statX + statY) / 2;
  const motionToStatRatio = statMean > 0.5 ? axesMap.motion_noise_mm_s2 / statMean : 1;

  const activeAdxlSource = svn.accelerometer_source ?? "auto";
  const adxlSourceLabel =
    activeAdxlSource === "probe_carto"
      ? "Cartographer ADXL"
      : activeAdxlSource === "probe_beacon"
        ? "Beacon Accel"
        : activeAdxlSource === "toolhead_board"
          ? humanizeId(svn.board_preset_id || "toolhead_board")
          : activeAdxlSource === "x_carriage"
            ? "X-Carriage ADXL"
            : activeAdxlSource === "bed"
              ? "Bed ADXL"
              : humanizeId(svn.board_preset_id || "nozzle");

  const hasBoardOrArtifact =
    (svn.board_preset_id && svn.board_preset_id !== "none") ||
    activeAdxlSource === "probe_carto" ||
    activeAdxlSource === "probe_beacon" ||
    activeAdxlSource === "x_carriage" ||
    svn.pcb_artifact_detected ||
    svn.x.shaper_pulled_by_pcb_peak ||
    svn.y.shaper_pulled_by_pcb_peak;

  return (
    <div className={`section-card ${changed ? "impact-card" : ""}`}>
      <div className="section-title">
        <span>Shake&amp;Tune Diagnostics</span>
        <span className={`badge-pill ${healthBandTone(belts.health_band)}`}>
          MHI {Math.round(belts.mechanical_health_index)} · {belts.health_band}
        </span>
      </div>

      {/* 1. COMPARE_BELTS */}
      <div className="sub-block st-first-block">
        <div className="sub-block-title">
          <span>COMPARE_BELTS (A vs B)</span>
          <span
            className={`sub-block-tag ${
              belts.similarity_pct >= 90 ? "ok" : belts.similarity_pct >= 75 ? "warn" : "bad"
            }`}
          >
            Similarity {belts.similarity_pct.toFixed(1)}%
          </span>
        </div>

        <div className="kpi-grid-3 st-kpi-row">
          <div className="kpi-box">
            <div className="kpi-label">Belt A</div>
            <div className="kpi-val">{belts.pluck_a_hz.toFixed(0)} Hz</div>
            <div className="kpi-sub">{belts.tension_a_n.toFixed(1)} N</div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Belt B</div>
            <div className="kpi-val">{belts.pluck_b_hz.toFixed(0)} Hz</div>
            <div className="kpi-sub">{belts.tension_b_n.toFixed(1)} N</div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Power Balance</div>
            <div className="kpi-val">{Math.round(belts.power_balance_figure * 100)}%</div>
            <div className="kpi-sub">{belts.n_paired_peaks} peak pairs</div>
          </div>
        </div>

        {beltSvg && (
          <div className="st-chart-wrap" ref={chartWrapRef}>
            <div className="psd-legend-row">
              <span className="psd-legend-item">
                <span className="psd-swatch st-belt-a" /> Belt A
              </span>
              <span className="psd-legend-item">
                <span className="psd-swatch st-belt-b" /> Belt B
              </span>
            </div>
            <svg
              className="st-compare-svg"
              viewBox={`0 0 ${svgW} ${svgH}`}
              role="img"
              aria-label={`Simulated COMPARE_BELTS Belt A vs Belt B PSD chart with ${belts.similarity_pct.toFixed(1)}% similarity`}
            >
              {[0.25, 0.5, 0.75, 1].map((frac) => {
                const y = padT + plotH * (1 - frac);
                return (
                  <line
                    key={frac}
                    className="st-grid-line"
                    x1={padL}
                    x2={padL + plotW}
                    y1={y}
                    y2={y}
                  />
                );
              })}
              <line
                className="st-axis-line"
                x1={padL}
                x2={padL + plotW}
                y1={padT + plotH}
                y2={padT + plotH}
              />
              <line
                className="st-axis-line"
                x1={padL}
                x2={padL}
                y1={padT}
                y2={padT + plotH}
              />
              <path className="st-curve-a" d={beltSvg.pathA} />
              <path className="st-curve-b" d={beltSvg.pathB} />
              {beltSvg.xTicks.map((f) => (
                <text
                  key={f}
                  className="st-axis-text"
                  x={beltSvg.xOf(f)}
                  y={svgH - 6}
                  textAnchor="middle"
                >
                  {f}
                </text>
              ))}
              <text className="st-axis-text" x={padL - 4} y={padT + 9} textAnchor="end">
                100
              </text>
              <text className="st-axis-text" x={padL - 4} y={padT + plotH} textAnchor="end">
                0
              </text>
            </svg>
          </div>
        )}

        {belts.paired_peaks && belts.paired_peaks.length > 0 && (
          <div className="st-peaks-list">
            {belts.paired_peaks.map((pk) => (
              <div key={pk.label} className="st-peak-row">
                <span className="st-peak-name" title={pk.source}>
                  {pk.label} · {pk.source}
                </span>
                <span className="st-peak-vals">
                  A {pk.freq_a_hz.toFixed(1)} / B {pk.freq_b_hz.toFixed(1)} Hz (Δ
                  {pk.delta_hz.toFixed(1)})
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 2. AXES_MAP Motion vs Stationary Noise */}
      <div className="sub-block">
        <div className="sub-block-title">
          <span>AXES_MAP Noise Floor</span>
          <span className={`sub-block-tag ${noiseStatusTone(axesMap.motion_noise_status)}`}>
            {axesMap.motion_noise_label}
          </span>
        </div>

        <div className="kpi-grid st-kpi-row">
          <div className="kpi-box">
            <div className="kpi-label">Motion Noise</div>
            <div className="kpi-val">{axesMap.motion_noise_mm_s2.toFixed(0)} mm/s²</div>
            <div className="kpi-sub">
              {motionToStatRatio.toFixed(1)}× stationary · X {axesMap.angle_error_x_deg.toFixed(1)}°
              / Y {axesMap.angle_error_y_deg.toFixed(1)}°
            </div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Stationary Floor</div>
            <div className="kpi-val">
              {statX.toFixed(0)} / {statY.toFixed(0)} mm/s²
            </div>
            <div className="kpi-sub">X / Y (Z {statZ.toFixed(0)} mm/s²)</div>
          </div>
        </div>

        {axesMap.noise_contributors && axesMap.noise_contributors.length > 0 && (
          <div className="st-contrib-list">
            {axesMap.noise_contributors.map((c, idx) => (
              <div key={`${c.source}-${idx}`} className="st-contrib-row">
                <span className="st-contrib-name" title={c.detail}>
                  {humanizeId(c.source.replace(":", " — "))}
                </span>
                <span className="st-contrib-val">+{c.noise_mm_s2.toFixed(0)} mm/s²</span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 3. Sensor (ADXL) vs Nozzle-Tip Summary */}
      {hasBoardOrArtifact && (
        <div className="sub-block">
          <div className="sub-block-title">
            <span>Sensor ({adxlSourceLabel}) vs Nozzle Tip</span>
            <span className={`sub-block-tag ${svn.pcb_artifact_detected ? "warn" : "ok"}`}>
              {svn.pcb_artifact_detected
                ? `PCB ${svn.board_resonance_hz?.toFixed(0) ?? "?"} Hz Peak`
                : svn.board_mount_type && activeAdxlSource === "toolhead_board"
                  ? `${adxlSourceLabel} · ${humanizeId(svn.board_mount_type)}`
                  : adxlSourceLabel}
            </span>
          </div>

          <div className="kpi-grid st-kpi-row">
            <div className="kpi-box">
              <div className="kpi-label">X Axis (Sensor → Nozzle)</div>
              <div className="kpi-val">
                {svn.x.sensor_shaper} → {svn.x.nozzle_shaper}
              </div>
              <div className="kpi-sub">
                {svn.x.sensor_shaper_freq_hz.toFixed(1)} → {svn.x.nozzle_shaper_freq_hz.toFixed(1)}{" "}
                Hz · {residualLabel(svn.x)}
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Y Axis (Sensor → Nozzle)</div>
              <div className="kpi-val">
                {svn.y.sensor_shaper} → {svn.y.nozzle_shaper}
              </div>
              <div className="kpi-sub">
                {svn.y.sensor_shaper_freq_hz.toFixed(1)} → {svn.y.nozzle_shaper_freq_hz.toFixed(1)}{" "}
                Hz · {residualLabel(svn.y)}
              </div>
            </div>
          </div>

          {(svn.x.shaper_pulled_by_pcb_peak || svn.y.shaper_pulled_by_pcb_peak) && (
            <div className="diag-item warn st-callout">
              <strong>Warning:</strong> Toolhead board ({humanizeId(svn.board_preset_id)} ·{" "}
              {humanizeId(svn.board_mount_style)}) injects a local PCB standoff peak that pulls the
              ADXL shaper recommendation away from true nozzle-tip dynamics.
            </div>
          )}
        </div>
      )}

      {/* 4. Active Mechanical Faults */}
      {issues && issues.length > 0 && (
        <div className="sub-block">
          <div className="sub-block-title">
            <span>Active Fault Symptoms</span>
            <span className="sub-block-tag bad">{issues.length} active</span>
          </div>
          <div className="st-issues-list">
            {issues.map((it) => (
              <div key={it.id} className={`diag-item ${severityTone(it.severity)}`}>
                <div className="issues-active-head">
                  <strong>
                    {severityLabel(it.severity)}: {it.label}
                  </strong>
                  <span className={`badge-pill ${severityTone(it.severity)}`}>
                    {typeof it.value === "number" ? `${it.value} ${it.unit}` : humanizeId(String(it.value))}
                  </span>
                </div>
                <div className="issues-active-text">{it.observed_effect}</div>
                {it.fix_hint && <div className="st-fix-hint">Fix: {it.fix_hint}</div>}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

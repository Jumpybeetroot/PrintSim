import React, { useEffect, useMemo, useState } from "react";
import { ReplayDiffHotspot, ReplayDiffResponse } from "../types";
import { virtualPrintViewportStore } from "../utils/silBenchApi";

interface Props {
  data: ReplayDiffResponse;
}

function fmt(val: number | undefined, digits = 2): string {
  if (val === undefined || !Number.isFinite(val)) return "—";
  return val.toFixed(digits);
}

function errorAt(times: number[], errors: number[], t: number): number | undefined {
  if (!times.length || t < times[0] || t > times[times.length - 1]) return undefined;
  const i = times.findIndex((time) => time >= t);
  if (i <= 0 || times[i] === t) return errors[i];
  const fraction = (t - times[i - 1]) / (times[i] - times[i - 1]);
  return errors[i - 1] + fraction * (errors[i] - errors[i - 1]);
}

export const SilTimeTravelDebugger: React.FC<Props> = ({ data }) => {
  const tlB = data.bundle_b.timeline;
  const tlA = data.bundle_a.timeline;
  const sampleCount = tlB?.sample_count ?? tlA?.sample_count ?? 0;

  const [sampleIdx, setSampleIdx] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);

  useEffect(() => {
    setSampleIdx(0);
    setPlaying(false);
  }, [data]);

  useEffect(() => {
    if (!playing || sampleCount <= 1) return;
    const id = window.setInterval(() => {
      setSampleIdx((prev) => {
        if (prev + 1 >= sampleCount) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 45);
    return () => window.clearInterval(id);
  }, [playing, sampleCount]);

  const clampedIdx = Math.min(Math.max(0, sampleIdx), Math.max(0, sampleCount - 1));
  const activeTl = tlB ?? tlA;

  const gcodeLines = useMemo(() => {
    const raw = data.bundle_b.gcode_text || data.bundle_a.gcode_text || "";
    return raw ? raw.split(/\r?\n/) : [];
  }, [data.bundle_a.gcode_text, data.bundle_b.gcode_text]);

  useEffect(() => {
    const pos = activeTl?.pos_actual_mm?.[clampedIdx];
    if (pos && pos.length >= 3) {
      virtualPrintViewportStore.setCursorPosMm([pos[0], pos[1], pos[2]]);
    }
    return () => {
      virtualPrintViewportStore.setCursorPosMm(null);
    };
  }, [activeTl, clampedIdx]);

  if (!activeTl || sampleCount === 0) {
    return (
      <div className="section-card">
        <div className="section-title">
          <span>Time-Travel Debugger</span>
          <span className="badge-pill">No timeline</span>
        </div>
        <p className="sil-subtitle">
          Run a replay diff with timelines enabled to scrub millisecond SIL telemetry.
        </p>
      </div>
    );
  }

  const tMs = (activeTl.t_s[clampedIdx] ?? 0) * 1000;
  const gcodeLineNum = activeTl.gcode_line[clampedIdx] ?? -1;
  const moveIdx = activeTl.move_idx[clampedIdx] ?? -1;
  const wireCmdIdx = activeTl.wire_cmd_idx[clampedIdx] ?? -1;
  const featIdx = activeTl.feature_type_idx[clampedIdx] ?? 0;
  const featureName = activeTl.feature_vocab[featIdx] ?? "default";

  const posCmd = activeTl.pos_cmd_mm[clampedIdx] ?? [0, 0, 0];
  const posAct = activeTl.pos_actual_mm[clampedIdx] ?? [0, 0, 0];
  const errUm = activeTl.err_um[clampedIdx] ?? 0;
  const unavailable = new Set(activeTl.unavailable_channels ?? []);
  const iqA = activeTl.iq_a[clampedIdx] ?? 0;
  const vBusV = activeTl.v_bus_v[clampedIdx] ?? 0;
  const beltMinN = activeTl.belt_min_t_n[clampedIdx] ?? 0;
  const flowMm3s = activeTl.flow_mm3_s[clampedIdx] ?? 0;
  const beadErrPct = activeTl.bead_err_pct[clampedIdx] ?? 0;

  const baseErrUm = tlA && tlB
    ? errorAt(tlA.t_s, tlA.err_um, tlB.t_s[clampedIdx])
    : undefined;

  const gcodeSnippet =
    gcodeLineNum > 0 && gcodeLineNum <= gcodeLines.length
      ? gcodeLines[gcodeLineNum - 1]
      : null;

  const jumpToHotspot = (ev: ReplayDiffHotspot) => {
    setPlaying(false);
    const targetS = ev.t_s;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < activeTl.t_s.length; i++) {
      const d = Math.abs(activeTl.t_s[i] - targetS);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    setSampleIdx(best);
  };

  const diff = data.diff;
  const deltaRmsErrUm =
    diff.overall_deltas?.delta_err_rms_um ??
    diff.overall_deltas?.delta_rms_err_um ??
    diff.overall_deltas?.rms_err_um ??
    0;
  const totalDurationS =
    activeTl.duration_s ??
    (activeTl.t_s.length > 1
      ? activeTl.t_s[activeTl.t_s.length - 1] - activeTl.t_s[0]
      : 0);
  const dRmsImproved = deltaRmsErrUm <= 0;
  const hotspots: ReplayDiffHotspot[] =
    diff.worst_error_timestamps?.length > 0
      ? diff.worst_error_timestamps
      : diff.worst_regression_timestamps ?? [];

  return (
    <div className="section-card">
      <div className="section-title">
        <span>SIL Time-Travel Debugger</span>
        <span className={`badge-pill ${dRmsImproved ? "ok" : "warn"}`}>
          {deltaRmsErrUm >= 0 ? "+" : ""}
          {deltaRmsErrUm.toFixed(1)} µm RMS
        </span>
      </div>

      <p className="sil-subtitle">
        Comparing <strong>{diff.label_a}</strong> vs{" "}
        <strong>{diff.label_b}</strong> ({sampleCount} ms samples ·{" "}
        {data.verification_a.passed && data.verification_b.passed
          ? "Digests verified"
          : "Digest mismatch"}
        )
      </p>

      <div className="field-row">
        <label htmlFor="sil-tt-scrubber">
          Time Cursor ({tMs.toFixed(1)} ms / {(totalDurationS * 1000).toFixed(1)} ms)
        </label>
        <input
          id="sil-tt-scrubber"
          type="range"
          min={0}
          max={Math.max(0, sampleCount - 1)}
          step={1}
          value={clampedIdx}
          onChange={(e) => {
            setPlaying(false);
            setSampleIdx(Number(e.target.value));
          }}
        />
      </div>

      <div className="sil-action-row">
        <button
          type="button"
          className="btn"
          onClick={() => setSampleIdx((i) => Math.max(0, i - 1))}
          disabled={clampedIdx <= 0}
          title="Step back one sample"
        >
          −1 Step
        </button>
        <button
          type="button"
          className="btn primary"
          onClick={() => setPlaying((p) => !p)}
          disabled={sampleCount <= 1}
          title="Play or pause millisecond telemetry replay"
        >
          {playing ? "Pause" : "Play"}
        </button>
        <button
          type="button"
          className="btn"
          onClick={() => setSampleIdx((i) => Math.min(sampleCount - 1, i + 1))}
          disabled={clampedIdx >= sampleCount - 1}
          title="Step forward one sample"
        >
          +1 Step
        </button>
      </div>

      <div className="sub-block">
        <div className="sub-block-title">Synchronized Frame State</div>
        <div className="kpi-grid-3">
          <div className="kpi-box">
            <span className="kpi-label">G-code Line</span>
            <span className="kpi-value">{gcodeLineNum > 0 ? `#${gcodeLineNum}` : "—"}</span>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">Move Segment</span>
            <span className="kpi-value">{moveIdx >= 0 ? `#${moveIdx}` : "—"}</span>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">Wire Packet</span>
            <span className="kpi-value">{wireCmdIdx >= 0 ? `#${wireCmdIdx}` : "—"}</span>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">
              Nozzle Error <span className="heading-unit">(µm)</span>
            </span>
            <span className="kpi-value">{fmt(errUm, 1)}</span>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">
              Bead Width Err <span className="heading-unit">(%)</span>
            </span>
            <span className="kpi-value">{unavailable.has("bead_err_pct") ? "—" : fmt(beadErrPct, 1)}</span>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">
              Motor I_q <span className="heading-unit">(A)</span>
            </span>
            <span className="kpi-value">{unavailable.has("iq_a") ? "—" : fmt(iqA, 2)}</span>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">
              Bus Voltage <span className="heading-unit">(V)</span>
            </span>
            <span className="kpi-value">{unavailable.has("v_bus_v") ? "—" : fmt(vBusV, 1)}</span>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">
              Min Belt Tension <span className="heading-unit">(N)</span>
            </span>
            <span className="kpi-value">{unavailable.has("belt_min_t_n") ? "—" : fmt(beltMinN, 1)}</span>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">
              Melt Flow <span className="heading-unit">(mm³/s)</span>
            </span>
            <span className="kpi-value">{fmt(flowMm3s, 1)}</span>
          </div>
        </div>

        <div className="sil-metrics-list">
          <div className="sil-metric-row">
            <span className="sil-metric-label">Feature</span>
            <span className="sil-metric-val">{featureName}</span>
          </div>
          <div className="sil-metric-row">
            <span className="sil-metric-label">Cmd XYZ (mm)</span>
            <span className="sil-metric-val">
              {fmt(posCmd[0], 2)}, {fmt(posCmd[1], 2)}, {fmt(posCmd[2], 2)}
            </span>
          </div>
          <div className="sil-metric-row">
            <span className="sil-metric-label">Actual XYZ (mm)</span>
            <span className="sil-metric-val">
              {fmt(posAct[0], 2)}, {fmt(posAct[1], 2)}, {fmt(posAct[2], 2)}
            </span>
          </div>
          {baseErrUm !== undefined && (
            <div className="sil-metric-row">
              <span className="sil-metric-label">Baseline vs Candidate Error</span>
              <span className="sil-metric-val">
                {fmt(baseErrUm, 1)} µm → {fmt(errUm, 1)} µm
              </span>
            </div>
          )}
        </div>

        {gcodeSnippet && (
          <pre className="sil-cli-cmd" aria-label="Active G-code line">
            {`L${gcodeLineNum}: ${gcodeSnippet}`}
          </pre>
        )}
      </div>

      {hotspots.length > 0 && (
        <div className="sub-block">
          <div className="sub-block-title">
            A/B Diff Hotspots ({hotspots.length})
          </div>
          <div className="sil-metrics-list">
            {hotspots.map((ev, idx) => (
              <div key={`${ev.t_s}-${idx}`} className="sil-metric-row">
                <button
                  type="button"
                  className="chip-btn"
                  onClick={() => jumpToHotspot(ev)}
                  title={`Jump scrubber to ${(ev.t_s * 1000).toFixed(1)} ms`}
                >
                  {(ev.t_s * 1000).toFixed(1)} ms{ev.gcode_line > 0 && ` · L${ev.gcode_line}`}
                </button>
                <span className={`badge-pill ${ev.regression ? "bad" : "ok"}`}>
                  {ev.delta_err_um >= 0 ? "+" : ""}
                  {ev.delta_err_um.toFixed(1)} µm ({ev.err_a_um.toFixed(0)}→
                  {ev.err_b_um.toFixed(0)})
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

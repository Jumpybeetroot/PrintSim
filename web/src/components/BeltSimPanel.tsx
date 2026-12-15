import React, { useEffect, useMemo, useState } from "react";
import {
  BeltPathsData,
  BeltSimResponse,
  BeltSimRun,
  BeltSimScenarioChoice,
  SimulationResponse,
  ViewMode,
} from "../types";
import { beltPulleyName } from "../utils/displayText";
import {
  getEngineMode,
  IS_STATIC_PAGES,
  PagesJobProgress,
  subscribePagesEngineStatus,
  subscribePagesProgress,
} from "../utils/pagesApiBridge";
import {
  BELT_EXAGGERATION_MAX,
  BELT_EXAGGERATION_MIN,
  BELT_PLAYBACK_SPEEDS,
  BeltPlaybackStore,
  lowerIndex,
  useBeltPlayback,
} from "../viewport/beltPlayback";
import { BELT_TENSION_SCALE_MAX } from "../viewport/colormaps";

/** Scenario choices offered in the Studio (the shaker and G-code runs are slow: CLI/API only). */
export const BELT_SIM_SCENARIOS: ReadonlyArray<{
  id: BeltSimScenarioChoice;
  label: string;
  title: string;
  scenario: "corner" | "line";
  axis: "x" | "y";
}> = [
  {
    id: "corner",
    label: "Corner",
    title: "A 40 mm move along +X, then 40 mm along +Y through Klipper's square-corner junction, then free ringing",
    scenario: "corner",
    axis: "x",
  },
  {
    id: "line_x",
    label: "Line X",
    title: "One 150 mm straight move along X: the belt runs through the pulleys and the spans change length",
    scenario: "line",
    axis: "x",
  },
  {
    id: "line_y",
    label: "Line Y",
    title: "One 150 mm straight move along Y: the gantry carries the XY joints with it",
    scenario: "line",
    axis: "y",
  },
];

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const fmt = (v: number | null | undefined, digits = 1): string =>
  v == null || !Number.isFinite(v) ? "–" : v.toFixed(digits);

/** Round up to 1, 2 or 5 x 10^k. */
function niceCeil(v: number): number {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const m = v / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}

/** Round an axis maximum up to a tidy value (finer than niceCeil so the plot is not half empty). */
function niceMax(v: number): number {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const m = v / p;
  const steps = [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10];
  return (steps.find((s) => m <= s + 1e-9) ?? 10) * p;
}

/** Evenly spaced round tick values from 0 to max (inclusive when it lands on a step). */
function niceTicks(max: number, target = 4): number[] {
  const step = niceCeil(max / target);
  const out: number[] = [];
  for (let v = 0; v <= max + step * 1e-6; v += step) out.push(Number(v.toFixed(6)));
  return out;
}

interface PulleyInfo {
  role: string;
  station: string;
}

function pulleyIndex(layout: BeltPathsData | undefined): Map<string, PulleyInfo> {
  const map = new Map<string, PulleyInfo>();
  for (const c of layout?.chains ?? []) {
    for (const p of c.pulleys) map.set(p.id, { role: p.role, station: p.station });
  }
  return map;
}

/** "A: clamp_r_A → xy_rf_A" -> "Right clamp → Right XY joint (front)". */
function spanDisplayName(label: string, pulleys: Map<string, PulleyInfo>): string {
  const body = label.includes(": ") ? label.slice(label.indexOf(": ") + 2) : label;
  const ends = body.split(/\s*→\s*/);
  if (ends.length !== 2) return body;
  const name = (id: string) => {
    const p = pulleys.get(id);
    return beltPulleyName(id, p?.role, p?.station);
  };
  return `${name(ends[0])} → ${name(ends[1])}`;
}

/** Min/max per bucket so peaks survive, mapped to SVG "x,y" pairs. */
function polylinePoints(
  ts: ArrayLike<number>,
  ys: ArrayLike<number>,
  toX: (t: number) => number,
  toY: (v: number) => number,
  buckets = 240
): string {
  const n = Math.min(ts.length, ys.length);
  const out: string[] = [];
  const push = (i: number) => out.push(`${toX(ts[i]).toFixed(1)},${toY(ys[i]).toFixed(1)}`);
  if (n <= buckets * 2) {
    for (let i = 0; i < n; i++) push(i);
    return out.join(" ");
  }
  const per = n / buckets;
  for (let b = 0; b < buckets; b++) {
    const i0 = Math.floor(b * per);
    const i1 = Math.min(n, Math.floor((b + 1) * per));
    let iMin = i0;
    let iMax = i0;
    for (let i = i0; i < i1; i++) {
      if (ys[i] < ys[iMin]) iMin = i;
      if (ys[i] > ys[iMax]) iMax = i;
    }
    if (iMin === iMax) push(iMin);
    else if (iMin < iMax) {
      push(iMin);
      push(iMax);
    } else {
      push(iMax);
      push(iMin);
    }
  }
  return out.join(" ");
}

// ---------------------------------------------------------------------------
// Chart frame
// ---------------------------------------------------------------------------

// The viewBox is sized to the chart's rendered width (one user unit = one CSS pixel), so the
// 11 px tick text stays at 11 px at every sidebar width.
const CH = 150;
const PAD_L = 34;
const PAD_R = 8;
const PAD_T = 8;
const PAD_B = 22;
const PLOT_H = CH - PAD_T - PAD_B;
const DEFAULT_CHART_W = 300;

/** Rendered width of an element (px), following resizes. */
function useElementWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = React.useRef<T>(null);
  const [w, setW] = useState<number>(DEFAULT_CHART_W);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => {
      const next = Math.round(el.clientWidth);
      if (next > 0) setW((prev) => (Math.abs(prev - next) >= 1 ? next : prev));
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, Math.max(w, 160)];
}

interface ChartAxes {
  w: number;
  plotW: number;
  xMax: number;
  yMax: number;
  toX: (t: number) => number;
  toY: (v: number) => number;
  xTicks: number[];
  yTicks: number[];
}

function makeAxes(width: number, xMax: number, yMaxRaw: number): ChartAxes {
  const yMax = niceMax(Math.max(yMaxRaw, 1e-6));
  const xm = Math.max(xMax, 1e-6);
  const plotW = width - PAD_L - PAD_R;
  return {
    w: width,
    plotW,
    xMax: xm,
    yMax,
    toX: (t: number) => Math.round((PAD_L + (Math.min(Math.max(t, 0), xm) / xm) * plotW) * 10) / 10,
    toY: (v: number) => Math.round((PAD_T + PLOT_H * (1 - Math.min(Math.max(v, 0), yMax) / yMax)) * 10) / 10,
    xTicks: niceTicks(xm, Math.max(2, Math.round(plotW / 70))),
    yTicks: niceTicks(yMax, 4),
  };
}

/** Pointer position -> chart time (ms) and value. */
function pointerToData(e: React.PointerEvent<SVGSVGElement>, axes: ChartAxes): { t: number; v: number } {
  const rect = e.currentTarget.getBoundingClientRect();
  const x = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * axes.w;
  const y = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * CH;
  const t = ((x - PAD_L) / axes.plotW) * axes.xMax;
  const v = (1 - (y - PAD_T) / PLOT_H) * axes.yMax;
  return { t: Math.min(Math.max(t, 0), axes.xMax), v };
}

const ChartGrid: React.FC<{ axes: ChartAxes; moveEndMs: number | null }> = ({ axes, moveEndMs }) => {
  const right = PAD_L + axes.plotW;
  const lastTick = axes.xTicks[axes.xTicks.length - 1];
  return (
    <>
      {axes.yTicks.map((v) => (
        <g key={`y-${v}`}>
          <line className="belt-chart-grid" x1={PAD_L} x2={right} y1={axes.toY(v)} y2={axes.toY(v)} />
          <text className="belt-chart-tick" x={PAD_L - 4} y={axes.toY(v) + 4} textAnchor="end">
            {v}
          </text>
        </g>
      ))}
      {axes.xTicks.map((t) => {
        const x = axes.toX(t);
        const isLast = t === lastTick;
        // The last tick carries the unit; keep it inside the frame when it sits at the right edge.
        const anchor = isLast && right - x < 24 ? "end" : "middle";
        return (
          <text key={`x-${t}`} className="belt-chart-tick" x={anchor === "end" ? right : x} y={CH - 6} textAnchor={anchor}>
            {isLast ? `${t} ms` : t}
          </text>
        );
      })}
      {moveEndMs != null && moveEndMs > 0 && moveEndMs < axes.xMax && (
        <line
          className="belt-chart-marker"
          x1={axes.toX(moveEndMs)}
          x2={axes.toX(moveEndMs)}
          y1={PAD_T}
          y2={PAD_T + PLOT_H}
        />
      )}
      <line className="belt-chart-axis" x1={PAD_L} x2={right} y1={PAD_T + PLOT_H} y2={PAD_T + PLOT_H} />
    </>
  );
};

/** The playback time as a vertical line; only this re-renders while playing. */
const ChartCursor: React.FC<{ playback: BeltPlaybackStore; axes: ChartAxes }> = ({ playback, axes }) => {
  const t = useBeltPlayback(playback, (s) => s.timeMs);
  const x = axes.toX(t);
  return <line className="belt-chart-cursor" x1={x} x2={x} y1={PAD_T - 2} y2={PAD_T + PLOT_H} />;
};

// ---------------------------------------------------------------------------
// Playback controls
// ---------------------------------------------------------------------------

const PlaybackScrubber: React.FC<{ playback: BeltPlaybackStore }> = ({ playback }) => {
  const t = useBeltPlayback(playback, (s) => s.timeMs);
  const dur = useBeltPlayback(playback, (s) => s.durationMs);
  return (
    <div className="field-row">
      <label htmlFor="bs-time">Time (ms)</label>
      <div className="tension-control-row">
        <input
          id="bs-time"
          type="range"
          min={0}
          max={Math.max(dur, 0.1)}
          step="any"
          value={t}
          aria-valuetext={`${t.toFixed(1)} ms of ${dur.toFixed(0)} ms`}
          onChange={(e) => {
            playback.pause();
            playback.setTime(Number(e.target.value));
          }}
        />
        <span className="belt-time-readout">
          {t.toFixed(1)} / {dur.toFixed(0)}
        </span>
      </div>
    </div>
  );
};

const LOG_EXAG_MAX = Math.log10(BELT_EXAGGERATION_MAX);

const ExaggerationControl: React.FC<{ playback: BeltPlaybackStore }> = ({ playback }) => {
  const exag = useBeltPlayback(playback, (s) => s.exaggeration);
  const [draft, setDraft] = useState<string>(String(Math.round(exag)));
  useEffect(() => setDraft(String(Math.round(exag))), [exag]);
  const commit = () => {
    const v = Number(draft);
    if (Number.isFinite(v) && v > 0) playback.setExaggeration(v);
    else setDraft(String(Math.round(exag)));
  };
  return (
    <div className="field-row">
      <label
        htmlFor="bs-exaggeration"
        title="Span flapping is a few hundred µm at most; it is multiplied by this factor in the 3D view so it can be seen. Tension colours and the toolhead position are not exaggerated."
      >
        Flap Exaggeration (×)
      </label>
      <div className="tension-control-row">
        <input
          id="bs-exaggeration"
          type="range"
          min={0}
          max={1000}
          step={1}
          value={Math.round((Math.log10(Math.max(exag, BELT_EXAGGERATION_MIN)) / LOG_EXAG_MAX) * 1000)}
          aria-valuetext={`${Math.round(exag)}×`}
          onChange={(e) => playback.setExaggeration(Math.pow(10, (Number(e.target.value) / 1000) * LOG_EXAG_MAX))}
        />
        <input
          type="number"
          className="tension-num-input"
          aria-label="Flap exaggeration (×)"
          min={BELT_EXAGGERATION_MIN}
          max={BELT_EXAGGERATION_MAX}
          step={1}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter") commit();
          }}
        />
      </div>
    </div>
  );
};

const PlaybackControls: React.FC<{
  playback: BeltPlaybackStore;
  viewMode: ViewMode;
  onViewModeChange: (m: ViewMode) => void;
  canShowInViewport: boolean;
}> = ({ playback, viewMode, onViewModeChange, canShowInViewport }) => {
  const playing = useBeltPlayback(playback, (s) => s.playing);
  const speed = useBeltPlayback(playback, (s) => s.speed);
  const showInViewport = useBeltPlayback(playback, (s) => s.showInViewport);
  return (
    <div className="sub-block">
      <div className="sub-block-title">
        <span>Playback</span>
      </div>
      <div className="belt-sim-row">
        <button
          type="button"
          className="btn belt-play-btn"
          onClick={() => (playing ? playback.pause() : playback.play())}
          title={playing ? "Pause the playback" : "Play the run in slow motion (it loops)"}
        >
          {playing ? "Pause" : "Play"}
        </button>
        <button
          type="button"
          className={`chip-btn ${showInViewport && canShowInViewport ? "active" : ""}`}
          aria-pressed={showInViewport && canShowInViewport}
          disabled={!canShowInViewport}
          onClick={() => {
            playback.setShowInViewport(!showInViewport);
            if (!showInViewport) onViewModeChange("assembly");
          }}
          title={
            canShowInViewport
              ? "Draw this run in the Assembly view: belts follow the simulated frames and are coloured by tension, the toolhead and gantry move"
              : "The design has changed since this run: run it again to show it in 3D"
          }
        >
          Show in 3D View
        </button>
      </div>
      <PlaybackScrubber playback={playback} />
      <div className="belt-sim-row">
        <label id="bs-speed-label">Speed</label>
        <div className="bottleneck-axis-tabs" role="group" aria-labelledby="bs-speed-label">
          {BELT_PLAYBACK_SPEEDS.map((opt) => (
            <button
              key={opt.label}
              type="button"
              className={`bottleneck-axis-btn ${speed === opt.value ? "active" : ""}`}
              aria-pressed={speed === opt.value}
              title={opt.title}
              onClick={() => playback.setSpeed(opt.value)}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>
      <ExaggerationControl playback={playback} />
      {showInViewport && canShowInViewport && viewMode !== "assembly" && (
        <div className="hint-line belt-sim-row">
          <span>The belts play back in the Assembly view.</span>
          <button type="button" className="chip-btn" onClick={() => onViewModeChange("assembly")}>
            Open Assembly View
          </button>
        </div>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// Charts
// ---------------------------------------------------------------------------

interface SpanRow {
  index: number;
  chain: string;
  plane: string;
  name: string;
  summary: BeltSimResponse["full"]["spans"][number];
}

const TensionChart: React.FC<{
  result: BeltSimResponse;
  rows: SpanRow[];
  playback: BeltPlaybackStore;
  selectedSpan: number | null;
}> = ({ result, rows, playback, selectedSpan }) => {
  const series = result.full_series;
  const [hover, setHover] = useState<{ span: number; t: number; v: number } | null>(null);
  const [wrapRef, width] = useElementWidth<HTMLDivElement>();
  const t0 = result.belt.pretension_n;
  const axes = useMemo(
    () =>
      makeAxes(
        width,
        result.trajectory.duration_ms,
        Math.max(result.full.max_span_tension_n, t0) * 1.08
      ),
    [result, t0, width]
  );
  const lines = useMemo(() => {
    if (!series) return [];
    return series.tension_n.map((ys) => polylinePoints(series.t_ms, ys, axes.toX, axes.toY));
  }, [series, axes]);
  if (!series) return null;
  const hot = hover?.span ?? selectedSpan;
  const hotRow = hot != null ? rows[hot] : undefined;

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const { t, v } = pointerToData(e, axes);
    const i = lowerIndex(series.t_ms, t);
    let best = 0;
    let bestD = Infinity;
    series.tension_n.forEach((ys, s) => {
      const d = Math.abs(ys[i] - v);
      if (d < bestD) {
        bestD = d;
        best = s;
      }
    });
    setHover({ span: best, t: series.t_ms[i], v: series.tension_n[best][i] });
  };

  return (
    <div className="psd-chart-wrap" ref={wrapRef}>
      <div className="psd-legend-row">
        <span className="psd-legend-item">
          <span className="psd-swatch belt-a" /> Belt A
        </span>
        <span className="psd-legend-item">
          <span className="psd-swatch belt-b" /> Belt B
        </span>
        <span className="psd-legend-item">
          <span className="psd-swatch belt-pretension" /> Pretension {fmt(t0, 1)} N
        </span>
      </div>
      <svg
        viewBox={`0 0 ${axes.w} ${CH}`}
        className="psd-svg belt-chart"
        role="img"
        aria-label={`Span tension against time for ${rows.length} belt spans, from ${fmt(
          result.full.min_span_tension_n,
          2
        )} to ${fmt(result.full.max_span_tension_n, 2)} N`}
        onPointerMove={onMove}
        onPointerLeave={() => setHover(null)}
        onPointerDown={(e) => {
          playback.pause();
          playback.setTime(pointerToData(e, axes).t);
        }}
      >
        <rect className="belt-chart-bg" x={0.5} y={0.5} width={axes.w - 1} height={CH - 1} rx={6} />
        <ChartGrid axes={axes} moveEndMs={result.trajectory.move_end_ms} />
        <line className="belt-chart-ref" x1={PAD_L} x2={PAD_L + axes.plotW} y1={axes.toY(t0)} y2={axes.toY(t0)} />
        {lines.map((pts, s) => {
          if (s === hot) return null; // drawn last, on top
          const plane = rows[s]?.plane === "B" ? "plane-b" : "plane-a";
          return (
            <polyline
              key={`ten-${s}`}
              className={`belt-chart-line ${plane} ${hot == null ? "" : "is-dim"}`}
              points={pts}
            />
          );
        })}
        {hot != null && lines[hot] && (
          <polyline
            className={`belt-chart-line ${rows[hot]?.plane === "B" ? "plane-b" : "plane-a"} is-hot`}
            points={lines[hot]}
          />
        )}
        <ChartCursor playback={playback} axes={axes} />
      </svg>
      <div className="belt-chart-readout" aria-live="polite">
        {hotRow ? (
          <>
            <strong>
              Belt {hotRow.chain} · {hotRow.name}
            </strong>
            {hover ? ` · ${fmt(hover.v, 2)} N at ${fmt(hover.t, 1)} ms` : ` · ${fmt(hotRow.summary.tension_min_n, 2)}–${fmt(hotRow.summary.tension_max_n, 2)} N`}
          </>
        ) : (
          "Point at a line to name its span; click the chart to jump the playback there."
        )}
      </div>
    </div>
  );
};

const ErrorChart: React.FC<{ result: BeltSimResponse; playback: BeltPlaybackStore }> = ({
  result,
  playback,
}) => {
  const full = result.full_series;
  const lump = result.lumped_series;
  const [wrapRef, width] = useElementWidth<HTMLDivElement>();
  const data = useMemo(() => {
    const mag = (e: [number, number][] | undefined) =>
      e ? Float64Array.from(e, (p) => Math.hypot(p[0], p[1])) : new Float64Array(0);
    const fullMag = mag(full?.error_xy_um);
    const lumpMag = mag(lump?.error_xy_um);
    const peak = Math.max(
      result.full.nozzle_error_peak_um,
      result.lumped?.nozzle_error_peak_um ?? 0,
      1
    );
    const axes = makeAxes(width, result.trajectory.duration_ms, peak * 1.08);
    return {
      axes,
      fullPts: full ? polylinePoints(full.t_ms, fullMag, axes.toX, axes.toY) : "",
      lumpPts: lump ? polylinePoints(lump.t_ms, lumpMag, axes.toX, axes.toY) : "",
    };
  }, [result, full, lump, width]);
  if (!full) return null;
  const { axes } = data;
  return (
    <div className="psd-chart-wrap" ref={wrapRef}>
      <div className="psd-legend-row">
        <span className="psd-legend-item">
          <span className="psd-swatch belt-full" /> Full belt
        </span>
        {lump && (
          <span className="psd-legend-item">
            <span className="psd-swatch belt-lumped" /> Lumped spring
          </span>
        )}
        <span className="psd-legend-item">
          <span className="psd-swatch belt-move-end" /> Move ends
        </span>
      </div>
      <svg
        viewBox={`0 0 ${axes.w} ${CH}`}
        className="psd-svg belt-chart"
        role="img"
        aria-label={`Nozzle error magnitude against time: full belt peak ${fmt(
          result.full.nozzle_error_peak_um,
          1
        )} µm${result.lumped ? `, lumped spring peak ${fmt(result.lumped.nozzle_error_peak_um, 1)} µm` : ""}`}
        onPointerDown={(e) => {
          playback.pause();
          playback.setTime(pointerToData(e, axes).t);
        }}
      >
        <rect className="belt-chart-bg" x={0.5} y={0.5} width={axes.w - 1} height={CH - 1} rx={6} />
        <ChartGrid axes={axes} moveEndMs={result.trajectory.move_end_ms} />
        {data.lumpPts && <polyline className="belt-chart-line lumped" points={data.lumpPts} />}
        <polyline className="belt-chart-line full" points={data.fullPts} />
        <ChartCursor playback={playback} axes={axes} />
      </svg>
    </div>
  );
};

// ---------------------------------------------------------------------------
// Span table
// ---------------------------------------------------------------------------

const SpanTable: React.FC<{
  rows: SpanRow[];
  selectedSpan: number | null;
  onSelectSpan: (s: number | null) => void;
}> = ({ rows, selectedSpan, onSelectSpan }) => {
  const groups: Array<{ chain: string; rows: SpanRow[] }> = [];
  for (const r of rows) {
    const last = groups[groups.length - 1];
    if (last && last.chain === r.chain) last.rows.push(r);
    else groups.push({ chain: r.chain, rows: [r] });
  }
  return (
    <div className="compare-table-wrap">
    <table className="psd-table belt-span-table">
      <thead>
        <tr>
          <th className="num">
            Length <span className="heading-unit">(mm)</span>
          </th>
          <th className="num">
            Tension <span className="heading-unit">(N)</span>
          </th>
          <th className="num">
            Slack <span className="heading-unit">(%)</span>
          </th>
          <th className="num" title="Largest sideways flapping at the middle of the span">
            Flap <span className="heading-unit">(µm)</span>
          </th>
          <th
            className="num"
            title="Main flapping frequency, from the ringing after the move (else the whole run); a dash means the span is too short or stiff to flap"
          >
            Rings At <span className="heading-unit">(Hz)</span>
          </th>
        </tr>
      </thead>
      {groups.map((g) => (
        <React.Fragment key={`grp-${g.chain}`}>
          <tbody>
            <tr className="belt-span-group">
              <th colSpan={5} scope="colgroup">
                Belt {g.chain}
              </th>
            </tr>
          </tbody>
          {/* One row group per span: its name heads the numbers below it */}
          {g.rows.map((r) => {
            const s = r.summary;
            const selected = selectedSpan === r.index;
            return (
              <tbody key={`span-${r.index}`} className={selected ? "selected" : undefined}>
                <tr className="belt-span-name">
                  <th colSpan={5} scope="rowgroup">
                    <button
                      type="button"
                      className="belt-span-btn"
                      aria-pressed={selected}
                      title="Highlight this span in the tension chart"
                      onClick={() => onSelectSpan(selected ? null : r.index)}
                    >
                      {r.name}
                    </button>
                  </th>
                </tr>
                <tr className="belt-span-vals">
                  <td className="num">{fmt(s.length_mm, 1)}</td>
                  <td className="num">
                    {fmt(s.tension_min_n, 1)}–{fmt(s.tension_max_n, 1)}
                  </td>
                  <td className={`num ${s.slack_pct > 0 ? "belt-cell-bad" : ""}`}>{fmt(s.slack_pct, 1)}</td>
                  <td className="num">{fmt(s.flap_peak_um, 0)}</td>
                  <td className="num">{s.flap_main_freq_hz == null ? "–" : fmt(s.flap_main_freq_hz, 0)}</td>
                </tr>
              </tbody>
            );
          })}
        </React.Fragment>
      ))}
    </table>
    </div>
  );
};

// ---------------------------------------------------------------------------
// Plain-English result interpretation
// ---------------------------------------------------------------------------

type BeltInterpTone = "ok" | "warn" | "bad" | "info";

interface BeltInterpItem {
  tone: BeltInterpTone;
  tag: string;
  text: string;
}

interface BeltInterpretation {
  overallTone: "ok" | "warn" | "bad";
  overallLabel: string;
  items: BeltInterpItem[];
}

function buildBeltInterpretation(
  result: BeltSimResponse,
  rows: SpanRow[],
  loopSpread: { max: number; parts: string } | null,
  recommendedAccelMmS2: number | null
): BeltInterpretation {
  const full = result.full;
  const t0 = Math.max(result.belt.pretension_n, 1e-6);
  const runAccel =
    result.trajectory.accel_mm_s2 != null ? Number(result.trajectory.accel_mm_s2) : null;
  const overRecAccel =
    runAccel != null &&
    recommendedAccelMmS2 != null &&
    recommendedAccelMmS2 > 0 &&
    runAccel > recommendedAccelMmS2 * 1.05;
  const items: BeltInterpItem[] = [];
  let worstRank = 0; // 0 = ok, 1 = warn, 2 = bad
  const bump = (t: "ok" | "warn" | "bad") => {
    const r = t === "bad" ? 2 : t === "warn" ? 1 : 0;
    if (r > worstRank) worstRank = r;
  };

  // 1. Tension & slack
  const slackRows = rows.filter((r) => r.summary.slack_pct > 0);
  const minRatio = full.min_span_tension_n / t0;
  if (full.any_slack || slackRows.length > 0) {
    bump("bad");
    const worstSlack = slackRows.reduce<SpanRow | null>(
      (acc, r) => (!acc || r.summary.slack_pct > acc.summary.slack_pct ? r : acc),
      null
    );
    const who = worstSlack
      ? ` (worst: ${worstSlack.name}, slack ${fmt(worstSlack.summary.slack_pct, 1)}% of the run)`
      : "";
    items.push({
      tone: "bad",
      tag: "Slack",
      text: `${Math.max(slackRows.length, 1)} span(s) lost all tension during this move${who}. On a real printer this risks tooth skipping, backlash on direction changes, and snap-back ringing — try raising belt pretension above ${fmt(t0, 0)} N, lowering acceleration, or using a wider belt.`,
    });
  } else if (minRatio < 0.25) {
    bump("warn");
    items.push({
      tone: "warn",
      tag: "Low Margin",
      text: `Lowest span tension dropped to ${fmt(full.min_span_tension_n, 1)} N (${Math.round(minRatio * 100)}% of your ${fmt(t0, 0)} N pretension). It did not go slack here, but higher acceleration could unload the belt.`,
    });
  } else {
    items.push({
      tone: "ok",
      tag: "Tension OK",
      text: `Every span stayed taut (${fmt(full.min_span_tension_n, 1)}–${fmt(full.max_span_tension_n, 1)} N around ${fmt(t0, 0)} N pretension) with good margin against tooth skip or backlash.`,
    });
  }

  // 2. Unshaped nozzle lag & ringing (calibrated for raw open-loop belt stretch, before Input Shaper)
  const moveErr = full.nozzle_error_peak_during_move_um;
  const ringPeak = full.ringing_peak_after_move_um;
  const ringRms = full.ringing_rms_after_move_um;
  const accelContext =
    overRecAccel && runAccel != null && recommendedAccelMmS2 != null
      ? ` This run used ${Math.round(runAccel).toLocaleString()} mm/s², which is above your recommended ${Math.round(recommendedAccelMmS2).toLocaleString()} mm/s².`
      : recommendedAccelMmS2 != null
        ? ` Because this simulation runs raw unshaped motion (no Klipper Input Shaper), staying under your ${Math.round(recommendedAccelMmS2).toLocaleString()} mm/s² recommended accel with Input Shaper enabled will damp out this ringing on real prints.`
        : " Because this simulation runs raw unshaped motion (no Klipper Input Shaper), enabling Input Shaper will damp out most of the post-move ringing on real prints.";

  if (ringPeak == null || ringRms == null) {
    const tone = moveErr > 600 ? "bad" : moveErr > 350 || overRecAccel ? "warn" : "ok";
    bump(tone);
    items.push({
      tone,
      tag: "Tracking",
      text: `Peak nozzle lag was ${fmt(moveErr, 1)} µm during motion. Post-move ringing requires samples after the toolhead stops.`,
    });
  } else if (moveErr > 600 || ringPeak > 250) {
    bump("bad");
    items.push({
      tone: "bad",
      tag: "Heavy Flex",
      text: `Very high raw belt deflection (${fmt(moveErr, 1)} µm lag during the move, ${fmt(ringPeak, 1)} µm peak / ${fmt(ringRms, 1)} µm RMS ringing after). Even with Input Shaper, elastic belt stretch this large can soften sharp corners — consider stiffer belts (9 mm / steel core), lighter moving mass, or lower acceleration.${overRecAccel && runAccel != null && recommendedAccelMmS2 != null ? ` (Simulated at ${Math.round(runAccel).toLocaleString()} mm/s² vs ${Math.round(recommendedAccelMmS2).toLocaleString()} mm/s² recommended.)` : ""}`,
    });
  } else if (moveErr > 350 || ringPeak > 150 || ringRms > 50 || overRecAccel) {
    bump("warn");
    items.push({
      tone: "warn",
      tag: "Unshaped Flex",
      text: `Noticeable raw belt stretch (${fmt(moveErr, 1)} µm lag while accelerating) and unshaped ringing (${fmt(ringPeak, 1)} µm peak, ${fmt(ringRms, 1)} µm RMS after the move).${accelContext}`,
    });
  } else if (moveErr > 150 || ringPeak > 60 || ringRms > 20) {
    items.push({
      tone: "ok",
      tag: "Normal Unshaped",
      text: `Typical elastic belt stretch for a CoreXY (${fmt(moveErr, 1)} µm lag during hard accel, ${fmt(ringPeak, 1)} µm peak / ${fmt(ringRms, 1)} µm RMS unshaped ringing).${accelContext}`,
    });
  } else {
    items.push({
      tone: "ok",
      tag: "Very Stiff",
      text: `Very tight raw belt tracking: ${fmt(moveErr, 1)} µm elastic lag during the move and only ${fmt(ringPeak, 1)} µm peak unshaped ringing (${fmt(ringRms, 1)} µm RMS) — crisp corners even before Input Shaper.`,
    });
  }

  // 3. Span flapping & full vs lumped comparison
  const worstFlap = rows.reduce<SpanRow | null>(
    (acc, r) => (!acc || r.summary.flap_peak_um > acc.summary.flap_peak_um ? r : acc),
    null
  );
  const delta = result.comparison?.nozzle_error_peak_delta_um;
  const fullPeak = Math.max(full.nozzle_error_peak_um, 1e-6);
  const flapNote =
    worstFlap && worstFlap.summary.flap_peak_um >= 150
      ? ` Most active span: ${worstFlap.name} (${fmt(worstFlap.summary.flap_peak_um, 0)} µm sideways flap${
          worstFlap.summary.flap_main_freq_hz != null
            ? ` at ${fmt(worstFlap.summary.flap_main_freq_hz, 0)} Hz`
            : ""
        }).`
      : "";
  if (worstFlap && worstFlap.summary.flap_peak_um >= 300) {
    bump("warn");
  }
  if (delta != null && delta > 3 && delta / fullPeak > 0.1) {
    bump("warn");
    items.push({
      tone: "warn",
      tag: "Span Effects",
      text: `Multi-span routing and sideways flapping add +${fmt(delta, 1)} µm of nozzle error on top of simple axial belt stretch (the dashed "lumped" curve).${flapNote}`,
    });
  } else if (delta != null) {
    items.push({
      tone: worstFlap && worstFlap.summary.flap_peak_um >= 300 ? "warn" : "info",
      tag: "Span Effects",
      text: `Full multi-span belt tracks within ${fmt(Math.abs(delta), 1)} µm of a simple single-spring ("lumped") belt — meaning straight belt stretch dominates over sideways span whipping.${flapNote}`,
    });
  } else if (flapNote) {
    items.push({
      tone: worstFlap && worstFlap.summary.flap_peak_um >= 300 ? "warn" : "info",
      tag: "Span Flapping",
      text: flapNote.trim(),
    });
  }

  // 4. Loop length geometry across bed
  if (loopSpread) {
    if (loopSpread.max > 0.25) {
      bump("bad");
      items.push({
        tone: "bad",
        tag: "Belt Path",
        text: `Total belt loop length shifts by ${fmt(loopSpread.max, 3)} mm across the bed — non-parallel belt segments are changing tension as the toolhead moves, which can cause uneven ringing or skew.`,
      });
    } else if (loopSpread.max > 0.05) {
      bump("warn");
      items.push({
        tone: "warn",
        tag: "Belt Path",
        text: `Belt loop length varies by ${fmt(loopSpread.max, 3)} mm across the bed — a small tension shift between corners, usually minor.`,
      });
    } else {
      items.push({
        tone: "ok",
        tag: "Belt Path",
        text: `Belt loop length stays virtually constant across the bed (${fmt(loopSpread.max, 3)} mm spread), so tension stays uniform everywhere.`,
      });
    }
  }

  const overallTone: "ok" | "warn" | "bad" =
    worstRank === 2 ? "bad" : worstRank === 1 ? "warn" : "ok";
  const overallLabel =
    overallTone === "bad" ? "Action Needed" : overallTone === "warn" ? "Watch" : "Healthy";
  return { overallTone, overallLabel, items };
}

// ---------------------------------------------------------------------------
// Card
// ---------------------------------------------------------------------------

interface Props {
  sim: SimulationResponse;
  run: BeltSimRun | null;
  /** The run was made on the design now shown (false once the spec changes) */
  isCurrent: boolean;
  loading: boolean;
  error: string | null;
  onRun: (
    choice: BeltSimScenarioChoice,
    spec: SimulationResponse["spec"],
    options?: { fastPreview?: boolean; enableYaw?: boolean }
  ) => void;
  onCancel?: () => void;
  playback: BeltPlaybackStore;
  viewMode: ViewMode;
  onViewModeChange: (m: ViewMode) => void;
}

export const BeltSimPanel: React.FC<Props> = ({
  sim,
  run,
  isCurrent,
  loading,
  error,
  onRun,
  onCancel,
  playback,
  viewMode,
  onViewModeChange,
}) => {
  const [choice, setChoice] = useState<BeltSimScenarioChoice>(run?.scenarioChoice ?? "corner");
  const [selectedSpan, setSelectedSpan] = useState<number | null>(null);
  const [isLocalEngine, setIsLocalEngine] = useState<boolean>(
    () => !IS_STATIC_PAGES || getEngineMode() === "local"
  );
  const [fastPreview, setFastPreview] = useState<boolean>(
    () => IS_STATIC_PAGES && getEngineMode() !== "local"
  );
  const [enableYaw, setEnableYaw] = useState<boolean>(false);
  const [progress, setProgress] = useState<PagesJobProgress | null>(null);
  const result = run?.result ?? null;
  useEffect(() => setSelectedSpan(null), [result]);

  useEffect(() => {
    if (!IS_STATIC_PAGES) return;
    const unsubStatus = subscribePagesEngineStatus((status) => {
      const local = status.mode === "local";
      setIsLocalEngine(local);
    });
    const unsubProg = subscribePagesProgress((p) => {
      setProgress(p && p.path === "/api/belt-sim" ? p : null);
    });
    return () => {
      unsubStatus();
      unsubProg();
    };
  }, []);

  const isCoreXY = sim.spec.architecture === "corexy";
  const unavailable = !isCoreXY
    ? "The belt drive simulation covers CoreXY printers only."
    : null;

  const rows: SpanRow[] = useMemo(() => {
    if (!result) return [];
    const pulleys = pulleyIndex(result.layout);
    const planeOf = new Map(result.layout.chains.map((c) => [c.chain_id, c.belt_plane]));
    return result.full.spans.map((s, i) => ({
      index: i,
      chain: s.chain,
      plane: planeOf.get(s.chain) ?? s.chain.slice(0, 1),
      name: spanDisplayName(s.label, pulleys),
      summary: s,
    }));
  }, [result]);

  const loopSpread = useMemo(() => {
    if (!result) return null;
    const entries = Object.entries(result.loop_length_across_bed_mm ?? {});
    if (entries.length === 0) return null;
    return {
      max: Math.max(...entries.map(([, v]) => v.spread_mm)),
      parts: entries.map(([k, v]) => `${k} ${fmt(v.spread_mm, 3)}`).join(" · "),
    };
  }, [result]);

  const traj = result?.trajectory;
  const runDescription = traj
    ? [
        BELT_SIM_SCENARIOS.find((s) => s.id === run?.scenarioChoice)?.label ?? traj.label,
        traj.speed_mm_s != null ? `${Math.round(Number(traj.speed_mm_s))} mm/s` : null,
        traj.accel_mm_s2 != null ? `${Math.round(Number(traj.accel_mm_s2)).toLocaleString()} mm/s²` : null,
        `${fmt(traj.duration_ms, 0)} ms simulated`,
      ]
        .filter(Boolean)
        .join(" · ")
    : null;

  const full = result?.full;
  const lumped = result?.lumped;
  const recommendedAccelMmS2 =
    sim.motion_limits?.achievable_max_accel_mm_s2 ?? sim.modal_fea.recommended_max_accel_mm_s2 ?? null;
  const interpretation = useMemo(
    () => (result ? buildBeltInterpretation(result, rows, loopSpread, recommendedAccelMmS2) : null),
    [result, rows, loopSpread, recommendedAccelMmS2]
  );

  return (
    <div className="section-card belt-sim-card">
      <div className="section-title">
        <span>Belt Drive Simulation</span>
        <span className="badge-pill" title="Time-domain run of every belt span along its real path">
          Time Domain
        </span>
      </div>
      <div className="belt-sim-note">
        Simulates a real move across every individual CoreXY belt span to check whether any belt
        goes slack, how much the nozzle lags or rings on corners, and which spans flap the most.
      </div>

      {unavailable ? (
        <div className="belt-sim-note">{unavailable}</div>
      ) : null}

      <div className="belt-sim-row">
        <label id="bs-scenario-label">Scenario</label>
        <div className="bottleneck-axis-tabs" role="group" aria-labelledby="bs-scenario-label">
          {BELT_SIM_SCENARIOS.map((s) => (
            <button
              key={s.id}
              type="button"
              className={`bottleneck-axis-btn ${choice === s.id ? "active" : ""}`}
              aria-pressed={choice === s.id}
              disabled={Boolean(unavailable) || loading}
              title={s.title}
              onClick={() => setChoice(s.id)}
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>
      <div className="belt-sim-row">
        <label id="bs-mode-label">Fidelity</label>
        <div className="bottleneck-axis-tabs" role="group" aria-labelledby="bs-mode-label">
          <button
            type="button"
            className={`bottleneck-axis-btn ${fastPreview ? "active" : ""}`}
            aria-pressed={fastPreview}
            disabled={Boolean(unavailable) || loading}
            title="Coarser timestep & truncated flap modes for fast in-browser feedback (~1–3 s)"
            onClick={() => setFastPreview(true)}
          >
            Fast Preview
          </button>
          <button
            type="button"
            className={`bottleneck-axis-btn ${!fastPreview ? "active" : ""}`}
            aria-pressed={!fastPreview}
            disabled={Boolean(unavailable) || loading}
            title="Full timestep and transverse flap modes (higher accuracy, slower in WASM)"
            onClick={() => setFastPreview(false)}
          >
            Full
          </button>
        </div>
      </div>
      <div className="belt-sim-row">
        <label id="bs-yaw-label">Beam Yaw</label>
        <div className="bottleneck-axis-tabs" role="group" aria-labelledby="bs-yaw-label">
          <button
            type="button"
            className={`bottleneck-axis-btn ${!enableYaw ? "active" : ""}`}
            aria-pressed={!enableYaw}
            disabled={Boolean(unavailable) || loading}
            title="Standard rigid-beam X/Y belt drive simulation"
            onClick={() => setEnableYaw(false)}
          >
            Off
          </button>
          <button
            type="button"
            className={`bottleneck-axis-btn ${enableYaw ? "active" : ""}`}
            aria-pressed={enableYaw}
            disabled={Boolean(unavailable) || loading}
            title="Enable beam-yaw DOF (θz) for off-center dynamic racking and A/B tension mismatch parallelogram skew"
            onClick={() => setEnableYaw(true)}
          >
            On (θz + Skew)
          </button>
        </div>
      </div>
      <div className="belt-sim-actions">
        <button
          type="button"
          className="btn primary"
          disabled={Boolean(unavailable) || loading}
          aria-busy={loading}
          onClick={() => onRun(choice, sim.spec, { fastPreview, enableYaw })}
          title={
            isLocalEngine
              ? "Runs on the local PrintSim server (~2–8 s)"
              : fastPreview
                ? "Runs in the browser WebAssembly worker (~1–3 s in Fast Preview)"
                : "Runs full time-domain integration in the browser WebAssembly worker"
          }
        >
          {loading
            ? progress
              ? `Running (${Math.round((progress.step / Math.max(progress.total, 1)) * 100)}%)…`
              : "Running Belt Simulation…"
            : "Run Belt Simulation"}
        </button>
        {loading && onCancel && (
          <button
            type="button"
            className="btn"
            onClick={onCancel}
            title="Abort the running belt drive simulation immediately"
          >
            Cancel
          </button>
        )}
      </div>
      {loading && progress && (
        <div className="belt-sim-meta">{progress.label}</div>
      )}
      {error && (
        <div className="hint-line danger" role="alert">
          {error}
        </div>
      )}

      {result && full && (
        <>
          {!isCurrent && (
            <div className="hint-line warn">
              This run is for an earlier version of the design. Run it again to update it.
            </div>
          )}
          {runDescription && <div className="belt-sim-meta">{runDescription}</div>}

          {interpretation && (
            <div className="sub-block">
              <div className="sub-block-title">
                <span>What These Results Mean</span>
                <span className={`badge-pill ${interpretation.overallTone}`}>
                  {interpretation.overallLabel}
                </span>
              </div>
              <div className="belt-interp-list">
                {interpretation.items.map((item, idx) => (
                  <div
                    key={`interp-${idx}`}
                    className={`diag-item ${item.tone === "info" ? "" : item.tone}`}
                  >
                    <span className="diag-sev">{item.tag}</span>
                    {item.text}
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="kpi-grid">
            <div className="kpi-box" title="Largest distance between the commanded and the simulated nozzle position while moving">
              <span className="kpi-label">Error During Move</span>
              <span className="kpi-value">{fmt(full.nozzle_error_peak_during_move_um, 1)} µm</span>
              {lumped && <span className="kpi-sub">Lumped {fmt(lumped.nozzle_error_peak_during_move_um, 1)} µm</span>}
            </div>
            <div className="kpi-box" title="Largest nozzle error once the move has ended (ringing)">
              <span className="kpi-label">Peak After Move</span>
              <span className="kpi-value">{fmt(full.ringing_peak_after_move_um, 1)} µm</span>
              {lumped && <span className="kpi-sub">Lumped {fmt(lumped.ringing_peak_after_move_um, 1)} µm</span>}
            </div>
            <div className="kpi-box" title="Root-mean-square nozzle error after the move">
              <span className="kpi-label">Ringing RMS</span>
              <span className="kpi-value">{fmt(full.ringing_rms_after_move_um, 1)} µm</span>
              {lumped && <span className="kpi-sub">Lumped {fmt(lumped.ringing_rms_after_move_um, 1)} µm</span>}
            </div>
            <div className="kpi-box" title="Lowest and highest tension of any span during the run">
              <span className="kpi-label">Span Tension</span>
              <span className="kpi-value">
                {fmt(full.min_span_tension_n, 1)}–{fmt(full.max_span_tension_n, 1)} N
              </span>
              <span className="kpi-sub">Pretension {fmt(result.belt.pretension_n, 1)} N</span>
            </div>
            <div className="kpi-box" title="Whether any span lost all its tension at some point">
              <span className="kpi-label">Slack</span>
              <span className={`kpi-value ${full.any_slack ? "belt-kpi-bad" : "belt-kpi-ok"}`}>
                {full.any_slack ? "Yes" : "No"}
              </span>
              <span className="kpi-sub">
                {full.any_slack
                  ? `${rows.filter((r) => r.summary.slack_pct > 0).length} span(s) went slack`
                  : `Lowest ${fmt(full.min_span_tension_n, 2)} N`}
              </span>
            </div>
            <div
              className="kpi-box"
              title="Change of each belt loop's length as the toolhead moves across the bed; an ideal CoreXY keeps it constant, any change alters the tension"
            >
              <span className="kpi-label">Loop Length Change</span>
              <span className="kpi-value">{loopSpread ? `${fmt(loopSpread.max, 3)} mm` : "–"}</span>
              {loopSpread && <span className="kpi-sub">{loopSpread.parts}</span>}
            </div>
            {(full.yaw_peak_mrad !== undefined || result.static_skew) && (
              <div
                className="kpi-box"
                title="Peak dynamic gantry beam yaw (θz) and predicted 100 mm square diagonal skew from A/B belt tension mismatch"
              >
                <span className="kpi-label">Beam Yaw / 100 mm Skew</span>
                <span className="kpi-value">
                  {full.yaw_peak_mrad !== undefined ? `${fmt(full.yaw_peak_mrad, 3)} mrad` : "–"}
                </span>
                <span className="kpi-sub">
                  {result.static_skew
                    ? `Static skew ${fmt(result.static_skew.diagonal_skew_mm, 3)} mm`
                    : full.predicted_100mm_diag_skew_mm !== undefined
                      ? `Skew ${fmt(full.predicted_100mm_diag_skew_mm, 3)} mm`
                      : "Matched A/B belts"}
                </span>
              </div>
            )}
          </div>

          <PlaybackControls
            playback={playback}
            viewMode={viewMode}
            onViewModeChange={onViewModeChange}
            canShowInViewport={isCurrent}
          />

          {result.full_series && (
            <div className="sub-block">
              <div className="sub-block-title">
                <span>
                  Span Tension <span className="heading-unit">(N)</span>
                </span>
              </div>
              <div className="belt-sim-note">
                Dashed line is resting pretension. Any line dropping to 0 N means that span went
                slack; wider swings mean heavier belt loading during acceleration.
              </div>
              <TensionChart
                result={result}
                rows={rows}
                playback={playback}
                selectedSpan={selectedSpan}
              />
            </div>
          )}

          {result.full_series && (
            <div className="sub-block">
              <div className="sub-block-title">
                <span>
                  Nozzle Error <span className="heading-unit">(µm)</span>
                </span>
                {result.comparison && (
                  <span
                    className="sub-block-tag"
                    title="Full belt minus lumped spring, peak nozzle error"
                  >
                    Peak {result.comparison.nozzle_error_peak_delta_um >= 0 ? "+" : ""}
                    {fmt(result.comparison.nozzle_error_peak_delta_um, 1)} µm vs lumped
                  </span>
                )}
              </div>
              <div className="belt-sim-note">
                Raw unshaped distance between commanded and actual nozzle position (before Klipper
                Input Shaper). Everything right of the vertical dashed line is post-move ringing.
              </div>
              <ErrorChart result={result} playback={playback} />
            </div>
          )}

          <details className="sub-accordion" open>
            <summary>
              <span>Spans</span>
              <span className="sub-accordion-tag">{rows.length} spans</span>
            </summary>
            <div className="sub-accordion-body">
              <div className="belt-sim-note">
                Click any span name to highlight it in the tension chart above. &ldquo;Rings
                At&rdquo; is that span&rsquo;s guitar-string flapping frequency.
              </div>
              <SpanTable rows={rows} selectedSpan={selectedSpan} onSelectSpan={setSelectedSpan} />
            </div>
          </details>
        </>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// Viewport HUD: time read-out and the tension colour legend
// ---------------------------------------------------------------------------

export const BeltPlaybackHud: React.FC<{ run: BeltSimRun; playback: BeltPlaybackStore }> = ({
  run,
  playback,
}) => {
  const t = useBeltPlayback(playback, (s) => s.timeMs);
  const exag = useBeltPlayback(playback, (s) => s.exaggeration);
  const shown = useBeltPlayback(playback, (s) => s.showInViewport && s.durationMs > 0);
  const t0 = run.result.belt.pretension_n;
  if (!shown) return null;
  return (
    <div className="hud-card belt-hud">
      <span className="badge-pill">Belt Simulation</span>
      <span className="belt-hud-time">{t.toFixed(1)} ms</span>
      <span className="belt-hud-legend" title={`Span tension: amber below the ${fmt(t0, 1)} N pretension, grey at it, blue above it; red means the span is slack`}>
        <span className="belt-slack-swatch" /> Slack
        <span>0 N</span>
        <span className="legend-gradient belt-tension" />
        <span>{fmt(t0 * BELT_TENSION_SCALE_MAX, 0)} N</span>
      </span>
      <span>Flap ×{Math.round(exag)}</span>
    </div>
  );
};

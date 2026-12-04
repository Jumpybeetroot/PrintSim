import { shaperDisplayName } from "../constants/printerLabels";
import type {
  AxisShaperGraph,
  KlipperShaperCandidate,
  SignoffWorkspaceFea,
} from "../types";

export interface SalientPsdPoint {
  id: string;
  label: string;
  kind: "peak" | "shaper" | "secondary";
  freqHz: number;
  rawPsdPct: number;
  shapedPsdPct: number;
  attenuationPct: number | null;
  limitNote: string;
  ariaDescription: string;
}

export interface SalientPsdSummary {
  axisLabel: string;
  points: SalientPsdPoint[];
  summaryText: string;
  primaryPeakHz: number;
  shaperLabel: string;
  shaperFreqHz: number;
  maxAccelMmS2: number;
  residualVibPct: number | null;
}

export interface ComparePsdPoint {
  id: string;
  label: string;
  kind: "baseline-peak" | "current-peak" | "shared-peak" | "secondary";
  freqHz: number;
  basePsdPct: number | null;
  curPsdPct: number | null;
  limitNote: string;
  ariaDescription: string;
}

export interface ComparePsdSummary {
  axisLabel: string;
  points: ComparePsdPoint[];
  peakDeltaHz: number | null;
  summaryText: string;
}

export interface WorkspaceHeatmapCell {
  id: string;
  row: number;
  col: number;
  xPct: number;
  yPct: number;
  minHz: number;
  freqXHz: number;
  freqYHz: number;
  safeAccelMmS2: number;
  deflectionUm: number;
  dropPct: number;
  status: "ok" | "warn" | "bad";
  isWorst: boolean;
  ariaLabel: string;
}

export interface WorkspaceZSweepCell {
  id: string;
  zPct: number;
  minHz: number;
  freqXHz: number;
  freqYHz: number;
  safeAccelMmS2: number;
  deflectionUm: number;
  dropPct: number;
  status: "ok" | "warn" | "bad";
  ariaLabel: string;
}

export interface WorkspaceHeatmapSummary {
  cells: WorkspaceHeatmapCell[];
  zCells: WorkspaceZSweepCell[];
  rows: number;
  cols: number;
  worstCellIndex: number;
  worstRegionText: string;
  summaryText: string;
}

function nearestIndex(freqs: number[], targetHz: number): number {
  if (freqs.length === 0) return -1;
  let bestIdx = 0;
  let bestDist = Math.abs(freqs[0] - targetHz);
  for (let i = 1; i < freqs.length; i++) {
    const d = Math.abs(freqs[i] - targetHz);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = i;
    }
  }
  return bestIdx;
}

function sampleSeriesPct(freqs: number[], values: number[], targetHz: number, maxVal: number): number {
  if (freqs.length === 0 || values.length === 0 || maxVal <= 0) return 0;
  const idx = nearestIndex(freqs, targetHz);
  if (idx < 0 || idx >= values.length) return 0;
  return Math.max(0, Math.min(100, (Math.max(0, values[idx]) / maxVal) * 100));
}

function findLocalMaxIndices(freqs: number[], values: number[], maxVal: number, maxCount: number): number[] {
  if (freqs.length < 3 || values.length < 3 || maxVal <= 0) return [];
  const candidates: Array<{ idx: number; val: number; hz: number }> = [];
  const minHeight = maxVal * 0.12;
  for (let i = 1; i < values.length - 1; i++) {
    const v = values[i];
    if (v >= minHeight && v >= values[i - 1] && v >= values[i + 1] && (v > values[i - 1] || v > values[i + 1])) {
      candidates.push({ idx: i, val: v, hz: freqs[i] });
    }
  }
  candidates.sort((a, b) => b.val - a.val);
  const picked: Array<{ idx: number; hz: number }> = [];
  for (const c of candidates) {
    if (picked.some((p) => Math.abs(p.hz - c.hz) < 6.0)) continue;
    picked.push({ idx: c.idx, hz: c.hz });
    if (picked.length >= maxCount) break;
  }
  return picked.map((p) => p.idx);
}

/**
 * Extracts salient resonance peaks and the active shaper limit from a Klipper AxisShaperGraph
 * so keyboard and screen-reader users can inspect the same features shown in the SVG PSD chart.
 */
export function extractSalientPsdPoints(
  graph: AxisShaperGraph,
  options?: {
    activeCandidate?: KlipperShaperCandidate | null;
    maxPeaks?: number;
    axisLabel?: string;
  }
): SalientPsdSummary {
  const freqs = graph.freqs_hz ?? [];
  const raw = graph.raw_psd ?? [];
  const shaped = graph.shaped_psd ?? [];
  const axisLabel = options?.axisLabel ?? `${graph.axis} axis`;
  const maxPeaks = options?.maxPeaks ?? 4;

  const activeCandidate =
    options?.activeCandidate ??
    graph.candidates?.find((c) => c.name === graph.recommended_shaper) ??
    null;

  const shaperName = activeCandidate?.name ?? graph.recommended_shaper;
  const shaperLabel = shaperDisplayName(shaperName);
  const shaperFreqHz = activeCandidate?.freq_hz ?? graph.recommended_freq_hz;
  const maxAccelMmS2 = activeCandidate?.max_accel_mm_s2 ?? graph.recommended_max_accel_mm_s2;
  const residualVibPct = activeCandidate ? activeCandidate.vibrations_pct : null;
  const attCurve = activeCandidate?.attenuation_curve ?? [];

  let maxRaw = 0;
  let globalPeakIdx = 0;
  for (let i = 0; i < raw.length; i++) {
    if (raw[i] > maxRaw) {
      maxRaw = raw[i];
      globalPeakIdx = i;
    }
  }
  const primaryPeakHz =
    Number.isFinite(graph.peak_freq_hz) && graph.peak_freq_hz > 0
      ? graph.peak_freq_hz
      : freqs[globalPeakIdx] ?? 0;

  const attAt = (hz: number): number | null => {
    if (attCurve.length === 0 || freqs.length === 0) return null;
    const idx = nearestIndex(freqs, hz);
    if (idx < 0 || idx >= attCurve.length) return null;
    return Math.max(0, Math.min(100, attCurve[idx] * 100));
  };

  const points: SalientPsdPoint[] = [];

  // 1. Primary peak
  const peakRawPct = sampleSeriesPct(freqs, raw, primaryPeakHz, maxRaw || 1);
  const peakShapedPct = sampleSeriesPct(freqs, shaped, primaryPeakHz, maxRaw || 1);
  const peakAttPct = attAt(primaryPeakHz);
  const shaperCoincident = Math.abs(shaperFreqHz - primaryPeakHz) < 1.5;
  const activeLimitStr = `Active limit: ${shaperLabel} @ ${shaperFreqHz.toFixed(1)} Hz · ≤ ${Math.round(maxAccelMmS2).toLocaleString()} mm/s²${
    residualVibPct != null ? ` · ${residualVibPct.toFixed(1)}% vib` : ""
  }`;

  points.push({
    id: `peak-primary-${primaryPeakHz.toFixed(1)}`,
    label: shaperCoincident ? `Primary peak & ${shaperLabel}` : "Primary peak",
    kind: "peak",
    freqHz: primaryPeakHz,
    rawPsdPct: peakRawPct,
    shapedPsdPct: peakShapedPct,
    attenuationPct: peakAttPct,
    limitNote: shaperCoincident ? activeLimitStr : `Dominant resonance · Shaped ${peakShapedPct.toFixed(0)}% of raw peak`,
    ariaDescription:
      `${shaperCoincident ? `Primary resonance peak and ${shaperLabel} shaper` : "Primary resonance peak"} at ${primaryPeakHz.toFixed(1)} Hz: ` +
      `raw PSD ${peakRawPct.toFixed(0)}%, shaped residual ${peakShapedPct.toFixed(0)}%` +
      (peakAttPct != null ? `, shaper attenuation ${peakAttPct.toFixed(0)}%` : "") +
      (shaperCoincident ? `. ${activeLimitStr}` : "."),
  });

  // 2. Active shaper marker when distinct from primary peak
  if (!shaperCoincident && Number.isFinite(shaperFreqHz) && shaperFreqHz > 0) {
    const sRawPct = sampleSeriesPct(freqs, raw, shaperFreqHz, maxRaw || 1);
    const sShapedPct = sampleSeriesPct(freqs, shaped, shaperFreqHz, maxRaw || 1);
    const sAttPct = attAt(shaperFreqHz);
    points.push({
      id: `shaper-${shaperName}-${shaperFreqHz.toFixed(1)}`,
      label: `Shaper (${shaperLabel})`,
      kind: "shaper",
      freqHz: shaperFreqHz,
      rawPsdPct: sRawPct,
      shapedPsdPct: sShapedPct,
      attenuationPct: sAttPct,
      limitNote: activeLimitStr,
      ariaDescription:
        `${shaperLabel} shaper target at ${shaperFreqHz.toFixed(1)} Hz: ` +
        `max accel ${Math.round(maxAccelMmS2).toLocaleString()} mm/s²` +
        (residualVibPct != null ? `, residual vibration ${residualVibPct.toFixed(1)}%` : "") +
        `, raw PSD ${sRawPct.toFixed(0)}%, shaped ${sShapedPct.toFixed(0)}%.`,
    });
  }

  // 3. Salient secondary local maxima
  const localPeakIndices = findLocalMaxIndices(freqs, raw, maxRaw, maxPeaks + 1);
  let secondaryNum = 1;
  for (const idx of localPeakIndices) {
    const hz = freqs[idx];
    if (points.some((p) => Math.abs(p.freqHz - hz) < 6.0)) continue;
    const rPct = sampleSeriesPct(freqs, raw, hz, maxRaw || 1);
    const shPct = sampleSeriesPct(freqs, shaped, hz, maxRaw || 1);
    const aPct = attAt(hz);
    const label = secondaryNum === 1 ? "Secondary peak" : `Secondary peak ${secondaryNum}`;
    secondaryNum += 1;
    points.push({
      id: `peak-sec-${hz.toFixed(1)}`,
      label,
      kind: "secondary",
      freqHz: hz,
      rawPsdPct: rPct,
      shapedPsdPct: shPct,
      attenuationPct: aPct,
      limitNote: `${rPct.toFixed(0)}% of peak · Shaped ${shPct.toFixed(0)}%`,
      ariaDescription:
        `${label} at ${hz.toFixed(1)} Hz: raw PSD ${rPct.toFixed(0)}% of primary peak, shaped residual ${shPct.toFixed(0)}%` +
        (aPct != null ? `, attenuation ${aPct.toFixed(0)}%` : "") +
        ".",
    });
    if (points.length >= maxPeaks + 1) break;
  }

  points.sort((a, b) => a.freqHz - b.freqHz);

  const summaryText =
    `${axisLabel} PSD spectrum: primary peak ${primaryPeakHz.toFixed(1)} Hz; ` +
    `${shaperLabel} @ ${shaperFreqHz.toFixed(1)} Hz, max accel ${Math.round(maxAccelMmS2).toLocaleString()} mm/s²` +
    (residualVibPct != null ? `, ${residualVibPct.toFixed(1)}% residual vibration` : "") +
    `. ${points.length} salient ${points.length === 1 ? "point" : "points"} available via arrow keys.`;

  return {
    axisLabel,
    points,
    summaryText,
    primaryPeakHz,
    shaperLabel,
    shaperFreqHz,
    maxAccelMmS2,
    residualVibPct,
  };
}

/**
 * Extracts salient baseline vs. current peaks for the Compare drawer's dual PSD overlay.
 */
export function extractComparePsdPoints(
  baseGraph: AxisShaperGraph | null,
  curGraph: AxisShaperGraph | null,
  axisLabel: string,
  baseLabel = "Baseline",
  curLabel = "Current"
): ComparePsdSummary {
  const bFreqs = baseGraph?.freqs_hz ?? [];
  const bRaw = baseGraph?.raw_psd ?? [];
  const cFreqs = curGraph?.freqs_hz ?? [];
  const cRaw = curGraph?.raw_psd ?? [];
  const maxB = bRaw.length > 0 ? Math.max(...bRaw) : 0;
  const maxC = cRaw.length > 0 ? Math.max(...cRaw) : 0;

  const basePeakHz = baseGraph?.peak_freq_hz ?? null;
  const curPeakHz = curGraph?.peak_freq_hz ?? null;
  const peakDeltaHz =
    basePeakHz != null && curPeakHz != null ? curPeakHz - basePeakHz : null;

  const points: ComparePsdPoint[] = [];

  const sampleB = (hz: number): number | null =>
    maxB > 0 && bFreqs.length > 0 ? sampleSeriesPct(bFreqs, bRaw, hz, maxB) : null;
  const sampleC = (hz: number): number | null =>
    maxC > 0 && cFreqs.length > 0 ? sampleSeriesPct(cFreqs, cRaw, hz, maxC) : null;

  const peaksCoincident =
    basePeakHz != null && curPeakHz != null && Math.abs(curPeakHz - basePeakHz) < 0.8;

  if (peaksCoincident && curPeakHz != null) {
    const bPct = sampleB(curPeakHz);
    const cPct = sampleC(curPeakHz);
    const curShaper = curGraph ? shaperDisplayName(curGraph.recommended_shaper) : "—";
    const curAccel = curGraph ? Math.round(curGraph.recommended_max_accel_mm_s2).toLocaleString() : "—";
    points.push({
      id: `cmp-shared-${curPeakHz.toFixed(1)}`,
      label: "Baseline & Current peak",
      kind: "shared-peak",
      freqHz: curPeakHz,
      basePsdPct: bPct,
      curPsdPct: cPct,
      limitNote: `${curShaper} · ≤ ${curAccel} mm/s² (0.0 Hz shift)`,
      ariaDescription:
        `Shared ${axisLabel} primary peak at ${curPeakHz.toFixed(1)} Hz: ` +
        `${baseLabel} ${bPct?.toFixed(0) ?? "—"}%, ${curLabel} ${cPct?.toFixed(0) ?? "—"}%. ` +
        `Recommended ${curShaper}, max accel ${curAccel} mm/s².`,
    });
  } else {
    if (basePeakHz != null && baseGraph) {
      const bPct = sampleB(basePeakHz);
      const cPct = sampleC(basePeakHz);
      const bShaper = shaperDisplayName(baseGraph.recommended_shaper);
      const bAccel = Math.round(baseGraph.recommended_max_accel_mm_s2).toLocaleString();
      points.push({
        id: `cmp-base-${basePeakHz.toFixed(1)}`,
        label: `${baseLabel} peak`,
        kind: "baseline-peak",
        freqHz: basePeakHz,
        basePsdPct: bPct,
        curPsdPct: cPct,
        limitNote: `${baseLabel}: ${bShaper} · ≤ ${bAccel} mm/s²`,
        ariaDescription:
          `${baseLabel} primary peak at ${basePeakHz.toFixed(1)} Hz: ` +
          `${baseLabel} ${bPct?.toFixed(0) ?? "—"}%, ${curLabel} ${cPct?.toFixed(0) ?? "—"}%. ` +
          `${baseLabel} limit ${bShaper}, max accel ${bAccel} mm/s².`,
      });
    }
    if (curPeakHz != null && curGraph) {
      const bPct = sampleB(curPeakHz);
      const cPct = sampleC(curPeakHz);
      const cShaper = shaperDisplayName(curGraph.recommended_shaper);
      const cAccel = Math.round(curGraph.recommended_max_accel_mm_s2).toLocaleString();
      const deltaStr =
        peakDeltaHz != null
          ? `${peakDeltaHz >= 0 ? "+" : ""}${peakDeltaHz.toFixed(1)} Hz vs ${baseLabel}`
          : "";
      points.push({
        id: `cmp-cur-${curPeakHz.toFixed(1)}`,
        label: `${curLabel} peak`,
        kind: "current-peak",
        freqHz: curPeakHz,
        basePsdPct: bPct,
        curPsdPct: cPct,
        limitNote: `${curLabel}: ${cShaper} · ≤ ${cAccel} mm/s²${deltaStr ? ` (${deltaStr})` : ""}`,
        ariaDescription:
          `${curLabel} primary peak at ${curPeakHz.toFixed(1)} Hz (${deltaStr || "primary"}): ` +
          `${curLabel} ${cPct?.toFixed(0) ?? "—"}%, ${baseLabel} ${bPct?.toFixed(0) ?? "—"}%. ` +
          `${curLabel} limit ${cShaper}, max accel ${cAccel} mm/s².`,
      });
    }
  }

  // Secondary peaks from current & baseline
  const secCandidates: number[] = [];
  for (const idx of findLocalMaxIndices(cFreqs, cRaw, maxC, 3)) {
    secCandidates.push(cFreqs[idx]);
  }
  for (const idx of findLocalMaxIndices(bFreqs, bRaw, maxB, 3)) {
    secCandidates.push(bFreqs[idx]);
  }
  let secCount = 1;
  for (const hz of secCandidates) {
    if (points.some((p) => Math.abs(p.freqHz - hz) < 6.0)) continue;
    const bPct = sampleB(hz);
    const cPct = sampleC(hz);
    const label = secCount === 1 ? "Secondary peak" : `Secondary peak ${secCount}`;
    secCount += 1;
    points.push({
      id: `cmp-sec-${hz.toFixed(1)}`,
      label,
      kind: "secondary",
      freqHz: hz,
      basePsdPct: bPct,
      curPsdPct: cPct,
      limitNote: `${baseLabel} ${bPct?.toFixed(0) ?? "—"}% → ${curLabel} ${cPct?.toFixed(0) ?? "—"}%`,
      ariaDescription:
        `${label} at ${hz.toFixed(1)} Hz: ${baseLabel} ${bPct?.toFixed(0) ?? "—"}%, ${curLabel} ${cPct?.toFixed(0) ?? "—"}%.`,
    });
    if (points.length >= 5) break;
  }

  points.sort((a, b) => a.freqHz - b.freqHz);

  const deltaDesc =
    peakDeltaHz == null
      ? ""
      : Math.abs(peakDeltaHz) < 0.1
        ? " (0.0 Hz shift)"
        : ` (${peakDeltaHz > 0 ? "+" : ""}${peakDeltaHz.toFixed(1)} Hz shift)`;

  const summaryText =
    `${axisLabel} dual PSD comparison: ${baseLabel} peak ${basePeakHz != null ? `${basePeakHz.toFixed(1)} Hz` : "—"} vs ` +
    `${curLabel} peak ${curPeakHz != null ? `${curPeakHz.toFixed(1)} Hz` : "—"}${deltaDesc}. ` +
    `${points.length} salient ${points.length === 1 ? "point" : "points"} navigable with arrow keys.`;

  return {
    axisLabel,
    points,
    peakDeltaHz,
    summaryText,
  };
}

/**
 * Builds keyboard-navigable cell metadata and plain-English worst-region text for
 * the Sign-Off 3D FEA Workspace heatmap.
 */
export function buildWorkspaceHeatmapSummary(ws: SignoffWorkspaceFea): WorkspaceHeatmapSummary {
  const centerHz = ws.center_min_axis_hz || 0;
  const pct = (rel: number) => Math.round(rel * 100);
  const statusOf = (hz: number): "ok" | "warn" | "bad" => {
    const drop = centerHz > 0 ? ((centerHz - hz) / centerHz) * 100 : 0;
    return drop <= 5 ? "ok" : drop <= 12 ? "warn" : "bad";
  };

  const rows = ws.min_axis_grid_hz?.length ?? 0;
  const cols = rows > 0 ? ws.min_axis_grid_hz[0]?.length ?? 0 : 0;
  const cells: WorkspaceHeatmapCell[] = [];

  let worstCellIndex = 0;
  let worstMinHz = Number.POSITIVE_INFINITY;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const minHz = ws.min_axis_grid_hz[r]?.[c] ?? 0;
      if (minHz < worstMinHz) {
        worstMinHz = minHz;
        worstCellIndex = cells.length;
      }
      const freqXHz = ws.freq_x_grid_hz[r]?.[c] ?? minHz;
      const freqYHz = ws.freq_y_grid_hz[r]?.[c] ?? minHz;
      const safeAccelMmS2 = ws.safe_accel_grid_mm_s2[r]?.[c] ?? 0;
      const deflectionUm = ws.deflection_grid_um?.[r]?.[c] ?? 0;
      const xPct = pct(ws.coords[c] ?? 0);
      const yPct = pct(ws.coords[r] ?? 0);
      const dropPct = centerHz > 0 ? ((centerHz - minHz) / centerHz) * 100 : 0;
      const status = statusOf(minHz);
      cells.push({
        id: `ws-${r}-${c}`,
        row: r,
        col: c,
        xPct,
        yPct,
        minHz,
        freqXHz,
        freqYHz,
        safeAccelMmS2,
        deflectionUm,
        dropPct,
        status,
        isWorst: false,
        ariaLabel: "",
      });
    }
  }

  for (let i = 0; i < cells.length; i++) {
    const cell = cells[i];
    cell.isWorst = cells.length > 0 && i === worstCellIndex;
    const dropText =
      cell.dropPct > 0.05
        ? `, −${cell.dropPct.toFixed(1)}% vs center`
        : cell.dropPct < -0.05
          ? `, +${Math.abs(cell.dropPct).toFixed(1)}% vs center`
          : ", matches center";
    cell.ariaLabel =
      `X ${cell.xPct}%, Y ${cell.yPct}%: min ${cell.minHz.toFixed(1)} Hz ` +
      `(X ${cell.freqXHz.toFixed(1)} Hz, Y ${cell.freqYHz.toFixed(1)} Hz), ` +
      `safe accel ${Math.round(cell.safeAccelMmS2).toLocaleString()} mm/s²` +
      (cell.deflectionUm > 0 ? `, flex ${cell.deflectionUm.toFixed(1)} µm` : "") +
      dropText +
      (cell.isWorst ? ", worst XY region" : "");
  }

  const zCells: WorkspaceZSweepCell[] = (ws.z_sweep ?? []).map((z) => {
    const zPct = pct(z.z_rel);
    const dropPct = centerHz > 0 ? ((centerHz - z.min_axis_hz) / centerHz) * 100 : 0;
    const status = statusOf(z.min_axis_hz);
    return {
      id: `ws-z-${zPct}`,
      zPct,
      minHz: z.min_axis_hz,
      freqXHz: z.shaper_x_hz,
      freqYHz: z.shaper_y_hz,
      safeAccelMmS2: z.safe_accel_mm_s2,
      deflectionUm: z.deflection_um,
      dropPct,
      status,
      ariaLabel:
        `Bed center Z ${zPct}%: min ${z.min_axis_hz.toFixed(1)} Hz ` +
        `(X ${z.shaper_x_hz.toFixed(1)} Hz, Y ${z.shaper_y_hz.toFixed(1)} Hz), ` +
        `safe accel ${Math.round(z.safe_accel_mm_s2).toLocaleString()} mm/s²` +
        (z.deflection_um > 0 ? `, flex ${z.deflection_um.toFixed(1)} µm` : ""),
    };
  });

  const [wx, wy, wz] = ws.worst_accel_pos ?? ws.worst_freq_pos ?? [0.5, 0.5, 0.5];
  const worstRegionText =
    `Worst workspace region: X ${pct(wx)}%, Y ${pct(wy)}%, Z ${pct(wz)}% — ` +
    `${ws.worst_case_min_axis_hz.toFixed(1)} Hz (−${ws.worst_freq_drop_pct.toFixed(1)}% vs center), ` +
    `safe accel ${Math.round(ws.worst_case_safe_accel_mm_s2).toLocaleString()} mm/s²` +
    (ws.worst_case_deflection_um > 0
      ? `, flex ${ws.worst_case_deflection_um.toFixed(1)} µm`
      : "") +
    ".";

  const summaryText =
    ws.xy_position_modeled === false
      ? `Z-only workspace sweep (${zCells.length} heights). ${worstRegionText}`
      : `${rows}×${cols} XY workspace heatmap plus ${zCells.length} Z heights. Center ${centerHz.toFixed(1)} Hz. ${worstRegionText}`;

  return {
    cells,
    zCells,
    rows,
    cols,
    worstCellIndex,
    worstRegionText,
    summaryText,
  };
}

import { useSyncExternalStore } from "react";
import type { BeltSimResponse } from "../types";

/**
 * Playback state of a loaded belt drive simulation, shared by the Belt Drive card (controls,
 * chart cursors) and the 3D viewport (belt shapes, toolhead offset).
 *
 * The time changes every animation frame while playing, so it lives in this small external
 * store rather than in React state: only the components that read the time re-render, and the
 * viewport updates its meshes from a subscription without re-rendering at all.
 */
export interface BeltPlaybackState {
  /** Simulated time shown (ms) */
  timeMs: number;
  /** Length of the loaded run (ms); 0 when nothing is loaded */
  durationMs: number;
  playing: boolean;
  /** Simulated time per real time: 0.01 plays one simulated second in 100 s */
  speed: number;
  /** Flap amplitude multiplier for the 3D belts */
  exaggeration: number;
  /** Draw the loaded run in the Assembly view (belts follow the frames, toolhead moves) */
  showInViewport: boolean;
}

export interface BeltPlaybackStore {
  getState(): BeltPlaybackState;
  subscribe(listener: () => void): () => void;
  /** A new run arrived: rewind, pause and show it in the viewport. */
  load(durationMs: number): void;
  /** No run any more (cleared or out of date). */
  unload(): void;
  setTime(ms: number): void;
  play(): void;
  pause(): void;
  setSpeed(speed: number): void;
  setExaggeration(factor: number): void;
  setShowInViewport(show: boolean): void;
  dispose(): void;
}

export const BELT_PLAYBACK_SPEEDS: ReadonlyArray<{ value: number; label: string; title: string }> = [
  { value: 0.01, label: "1/100×", title: "1 ms of simulated time takes 100 ms" },
  { value: 0.05, label: "1/20×", title: "1 ms of simulated time takes 20 ms" },
  { value: 0.2, label: "1/5×", title: "1 ms of simulated time takes 5 ms" },
];

export const BELT_EXAGGERATION_MIN = 1;
export const BELT_EXAGGERATION_MAX = 2000;
export const BELT_EXAGGERATION_DEFAULT = 200;
// Match modal animation cadence (~30 FPS) to avoid burning 60-120 Hz GPU/CPU on high-refresh displays.
const BELT_FRAME_INTERVAL_MS = 33;

export function createBeltPlaybackStore(): BeltPlaybackStore {
  let state: BeltPlaybackState = {
    timeMs: 0,
    durationMs: 0,
    playing: false,
    speed: 0.05,
    exaggeration: BELT_EXAGGERATION_DEFAULT,
    showInViewport: true,
  };
  const listeners = new Set<() => void>();
  let rafId: number | null = null;
  let lastTickMs: number | null = null;
  let lastEmitMs: number | null = null;

  const emit = () => {
    for (const l of listeners) l();
  };
  const update = (patch: Partial<BeltPlaybackState>) => {
    state = { ...state, ...patch };
    emit();
  };
  let visListenerAttached = false;
  const onVisibilityChange = () => {
    if (typeof document === "undefined") return;
    if (document.hidden) {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      lastTickMs = null;
      lastEmitMs = null;
    } else if (state.playing && state.durationMs > 0) {
      startLoop();
    }
  };
  const detachVisListener = () => {
    if (visListenerAttached && typeof document !== "undefined") {
      document.removeEventListener("visibilitychange", onVisibilityChange);
      visListenerAttached = false;
    }
  };
  const stopLoop = () => {
    if (rafId !== null) cancelAnimationFrame(rafId);
    rafId = null;
    lastTickMs = null;
    lastEmitMs = null;
    detachVisListener();
  };
  const tick = (nowMs: number) => {
    rafId = null;
    if (!state.playing || state.durationMs <= 0) {
      lastTickMs = null;
      lastEmitMs = null;
      detachVisListener();
      return;
    }
    if (typeof document !== "undefined" && document.hidden) {
      lastTickMs = null;
      lastEmitMs = null;
      return;
    }
    if (lastEmitMs !== null && nowMs - lastEmitMs < BELT_FRAME_INTERVAL_MS) {
      rafId = requestAnimationFrame(tick);
      return;
    }
    // Clamp the step so a hidden tab or a long frame does not jump the playback.
    const realDt = lastTickMs === null ? 0 : Math.min(Math.max(nowMs - lastTickMs, 0), 100);
    lastTickMs = nowMs;
    lastEmitMs = nowMs;
    let t = state.timeMs + realDt * state.speed;
    if (t > state.durationMs) t = 0; // loop, so the ringing after the move can be watched again
    update({ timeMs: t });
    rafId = requestAnimationFrame(tick);
  };
  const startLoop = () => {
    if (!visListenerAttached && typeof document !== "undefined") {
      document.addEventListener("visibilitychange", onVisibilityChange);
      visListenerAttached = true;
    }
    if (rafId !== null) return;
    if (typeof document !== "undefined" && document.hidden) return;
    lastTickMs = null;
    lastEmitMs = null;
    rafId = requestAnimationFrame(tick);
  };

  return {
    getState: () => state,
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    load(durationMs) {
      stopLoop();
      update({ durationMs: Math.max(durationMs, 0), timeMs: 0, playing: false, showInViewport: true });
    },
    unload() {
      stopLoop();
      update({ durationMs: 0, timeMs: 0, playing: false });
    },
    setTime(ms) {
      const t = Math.min(Math.max(Number.isFinite(ms) ? ms : 0, 0), state.durationMs);
      if (t !== state.timeMs) update({ timeMs: t });
    },
    play() {
      if (state.durationMs <= 0 || state.playing) return;
      const restart = state.timeMs >= state.durationMs;
      update({ playing: true, timeMs: restart ? 0 : state.timeMs });
      startLoop();
    },
    pause() {
      if (!state.playing) return;
      stopLoop();
      update({ playing: false });
    },
    setSpeed(speed) {
      if (speed > 0 && speed !== state.speed) update({ speed });
    },
    setExaggeration(factor) {
      const f = Math.min(Math.max(Number.isFinite(factor) ? factor : 1, BELT_EXAGGERATION_MIN), BELT_EXAGGERATION_MAX);
      if (f !== state.exaggeration) update({ exaggeration: f });
    },
    setShowInViewport(show) {
      if (show !== state.showInViewport) update({ showInViewport: show });
    },
    dispose() {
      // Stop the animation loop only: subscribers unsubscribe themselves (and React's strict-mode
      // remount re-subscribes to the same store).
      stopLoop();
      if (state.playing) update({ playing: false });
    },
  };
}

/** Read one value of the playback state; the component re-renders only when that value changes. */
export function useBeltPlayback<T>(store: BeltPlaybackStore, select: (s: BeltPlaybackState) => T): T {
  const get = () => select(store.getState());
  return useSyncExternalStore(store.subscribe, get, get);
}

// ---------------------------------------------------------------------------
// Frame sampling
// ---------------------------------------------------------------------------

/** One animation state, linearly interpolated between the two recorded frames around a time. */
export interface BeltFrameSample {
  timeMs: number;
  /** Toolhead offset from the result layout's reference position (mm) */
  offsetMm: [number, number];
  /** Span start / end points, [s*2 + 0|1] (mm) */
  spanStart: Float64Array;
  spanEnd: Float64Array;
  /** Flap shape amplitudes, [s*K + m] (µm) */
  modesUm: Float64Array;
  /** Number of flap shapes per span (K) */
  modeCount: number;
  /** Span tension, [s] (N) */
  tensionN: Float64Array;
}

/** Index of the last entry of an ascending array that is <= t (0 when t is before the start). */
export function lowerIndex(ts: ArrayLike<number>, t: number): number {
  let lo = 0;
  let hi = ts.length - 1;
  if (hi <= 0 || t <= ts[0]) return 0;
  if (t >= ts[hi]) return hi;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (ts[mid] <= t) lo = mid;
    else hi = mid;
  }
  return lo;
}

export function sampleBeltFrame(
  result: BeltSimResponse,
  timeMs: number,
  out?: BeltFrameSample
): BeltFrameSample | null {
  const fr = result.frames;
  if (!fr || fr.t_ms.length === 0) return null;
  const nS = result.spans.length;
  const k = fr.modes_um[0]?.[0]?.length ?? 0;
  const sample: BeltFrameSample =
    out && out.spanStart.length === nS * 2 && out.modeCount === k
      ? out
      : {
          timeMs: 0,
          offsetMm: [0, 0],
          spanStart: new Float64Array(nS * 2),
          spanEnd: new Float64Array(nS * 2),
          modesUm: new Float64Array(nS * k),
          modeCount: k,
          tensionN: new Float64Array(nS),
        };
  const i0 = lowerIndex(fr.t_ms, timeMs);
  const i1 = Math.min(i0 + 1, fr.t_ms.length - 1);
  const t0 = fr.t_ms[i0];
  const t1 = fr.t_ms[i1];
  const a = i1 > i0 && t1 > t0 ? Math.min(Math.max((timeMs - t0) / (t1 - t0), 0), 1) : 0;
  const b = 1 - a;
  sample.timeMs = timeMs;
  sample.offsetMm[0] = b * fr.offset_mm[i0][0] + a * fr.offset_mm[i1][0];
  sample.offsetMm[1] = b * fr.offset_mm[i0][1] + a * fr.offset_mm[i1][1];
  const s0 = fr.span_start_mm[i0];
  const s1 = fr.span_start_mm[i1];
  const e0 = fr.span_end_mm[i0];
  const e1 = fr.span_end_mm[i1];
  const m0 = fr.modes_um[i0];
  const m1 = fr.modes_um[i1];
  const tn0 = fr.tension_n[i0];
  const tn1 = fr.tension_n[i1];
  for (let s = 0; s < nS; s++) {
    sample.spanStart[2 * s] = b * s0[s][0] + a * s1[s][0];
    sample.spanStart[2 * s + 1] = b * s0[s][1] + a * s1[s][1];
    sample.spanEnd[2 * s] = b * e0[s][0] + a * e1[s][0];
    sample.spanEnd[2 * s + 1] = b * e0[s][1] + a * e1[s][1];
    for (let m = 0; m < k; m++) {
      sample.modesUm[s * k + m] = b * (m0[s]?.[m] ?? 0) + a * (m1[s]?.[m] ?? 0);
    }
    sample.tensionN[s] = b * tn0[s] + a * tn1[s];
  }
  return sample;
}

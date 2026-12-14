/**
 * Hybrid GitHub Pages API Bridge.
 *
 * Active ONLY when built with `VITE_STATIC_PAGES=true` (GitHub Pages deployment).
 * Local `printsim serve` and `npm run dev` builds bypass this module completely.
 *
 * Hybrid execution strategy:
 *   1. Instant (<1 s): Catalog, hardware GLB assets, preset specs, pre-baked preset
 *      simulations & BOMs, and default Hex8 solid FEA are served directly from static
 *      files under `${BASE_URL}pages-data/` and `${BASE_URL}api/assets/hardware/`.
 *   2. 2-Worker Pyodide Engine:
 *      - Worker #1 (interactive): fast routes (/api/simulate, /api/bom, /api/export/*, etc.)
 *      - Worker #2 (heavy, lazy-booted): long-running routes (/api/verify/deep,
 *        /api/verify/signoff, /api/optimize*, /api/belt-sim, /api/fea/topology-optimize*,
 *        /api/calibration/adxl/fit). Aborting a heavy job terminates Worker #2 immediately
 *        for instant cancellation without blocking interactive edits.
 *   3. Persistent Caching: Deterministic responses are cached in a bounded in-memory LRU
 *      mirrored to IndexedDB keyed by `pages-data/manifest.json` `build_hash`.
 *   4. Connect to Local Engine: Optional 1-click toggle to route all `/api/*` requests to
 *      a local `printsim serve` instance (`http://127.0.0.1:8000`), unlocking Tet10 FEA,
 *      B-Rep STEP export, native speed, and MCP Studio bridge.
 */

import {
  cancelActiveLocalJob,
  isTrackedHeavyApiPath,
  runTrackedLocalFetch,
} from "./localJobProgress";

export const IS_STATIC_PAGES = import.meta.env.VITE_STATIC_PAGES === "true";

export type PagesEngineState = "idle" | "booting" | "ready" | "error";
export type PagesEngineMode = "wasm" | "local";

export interface PagesEngineStatus {
  state: PagesEngineState;
  detail: string;
  mode: PagesEngineMode;
  localUrl: string | null;
}

export interface PagesJobProgress {
  id: number;
  path: string;
  step: number;
  total: number;
  label: string;
}

export interface LocalConnectResult {
  ok: boolean;
  url: string;
  version?: string;
  error?: string;
}

interface WorkerEnvelope {
  status: number;
  content_type?: string;
  headers?: Record<string, string>;
  body_text?: string;
  body_base64?: string;
}

const DEFAULT_LOCAL_URL = "http://127.0.0.1:8000";
const LS_LOCAL_URL_KEY = "printsim:localBackendUrl";
const LS_LOCAL_ENABLED_KEY = "printsim:useLocalBackend";
const IDB_NAME = "printsim-pages-cache-v1";
const IDB_STORE = "responses";
const IDB_MAX_ENTRIES = 48;
const IDB_MAX_PAYLOAD_CHARS = 8_000_000;

let wasmWorkerStatus: { state: PagesEngineState; detail: string } = {
  state: IS_STATIC_PAGES ? "booting" : "idle",
  detail: IS_STATIC_PAGES ? "Pre-baked presets instant · booting Python WASM…" : "",
};

let engineMode: PagesEngineMode = "wasm";
let activeLocalUrl: string | null = null;

let currentStatus: PagesEngineStatus = {
  state: wasmWorkerStatus.state,
  detail: wasmWorkerStatus.detail,
  mode: "wasm",
  localUrl: null,
};

let currentProgress: PagesJobProgress | null = null;

const statusListeners = new Set<(s: PagesEngineStatus) => void>();
const progressListeners = new Set<(p: PagesJobProgress | null) => void>();

// Hook set by installPagesApiBridge() so exported helpers can interact with live bridge state.
let bridgeActions: {
  origFetch: typeof window.fetch;
  clearMemoryCache: () => void;
  cancelActiveHeavy: () => void;
} | null = null;

export function getPagesEngineStatus(): PagesEngineStatus {
  return currentStatus;
}

export function subscribePagesEngineStatus(
  listener: (status: PagesEngineStatus) => void
): () => void {
  statusListeners.add(listener);
  listener(currentStatus);
  return () => {
    statusListeners.delete(listener);
  };
}

export function getPagesProgress(): PagesJobProgress | null {
  return currentProgress;
}

export function subscribePagesProgress(
  listener: (progress: PagesJobProgress | null) => void
): () => void {
  progressListeners.add(listener);
  listener(currentProgress);
  return () => {
    progressListeners.delete(listener);
  };
}

export function getEngineMode(): PagesEngineMode {
  return engineMode;
}

export function getLocalBackendUrl(): string {
  try {
    return localStorage.getItem(LS_LOCAL_URL_KEY) || DEFAULT_LOCAL_URL;
  } catch {
    return DEFAULT_LOCAL_URL;
  }
}

export function cancelActiveHeavyJob(): void {
  if (engineMode === "local") {
    cancelActiveLocalJob();
    return;
  }
  bridgeActions?.cancelActiveHeavy();
}

function emitStatus(): void {
  if (engineMode === "local" && activeLocalUrl) {
    currentStatus = {
      state: "ready",
      detail: `Connected to local PrintSim engine (${activeLocalUrl})`,
      mode: "local",
      localUrl: activeLocalUrl,
    };
  } else {
    currentStatus = {
      state: wasmWorkerStatus.state,
      detail: wasmWorkerStatus.detail,
      mode: "wasm",
      localUrl: null,
    };
  }
  statusListeners.forEach((fn) => fn(currentStatus));
}

function setWasmStatus(state: PagesEngineState, detail: string): void {
  wasmWorkerStatus = { state, detail };
  emitStatus();
}

function setProgress(next: PagesJobProgress | null): void {
  currentProgress = next;
  progressListeners.forEach((fn) => fn(next));
}

function normalizeLocalUrl(raw?: string): string {
  const trimmed = (raw ?? getLocalBackendUrl()).trim().replace(/\/+$/, "");
  if (!trimmed) return DEFAULT_LOCAL_URL;
  if (!/^https?:\/\//i.test(trimmed)) {
    return `http://${trimmed}`;
  }
  return trimmed;
}

export async function connectLocalEngine(rawUrl?: string): Promise<LocalConnectResult> {
  const url = normalizeLocalUrl(rawUrl);
  const fetchFn = bridgeActions?.origFetch ?? window.fetch.bind(window);
  const ctl = new AbortController();
  const timer = window.setTimeout(() => ctl.abort(), 4000);
  try {
    const res = await fetchFn(`${url}/api/health`, {
      method: "GET",
      signal: ctl.signal,
    });
    if (!res.ok) {
      return { ok: false, url, error: `Server responded HTTP ${res.status}` };
    }
    const data = await res.json().catch(() => ({}));
    engineMode = "local";
    activeLocalUrl = url;
    try {
      localStorage.setItem(LS_LOCAL_URL_KEY, url);
      localStorage.setItem(LS_LOCAL_ENABLED_KEY, "true");
    } catch {
      // ignore storage errors
    }
    emitStatus();
    return {
      ok: true,
      url,
      version: typeof data?.version === "string" ? data.version : undefined,
    };
  } catch (err) {
    const msg =
      err instanceof DOMException && err.name === "AbortError"
        ? "Timed out connecting to local engine"
        : err instanceof Error
        ? err.message
        : "Could not reach local engine";
    return { ok: false, url, error: msg };
  } finally {
    window.clearTimeout(timer);
  }
}

export function disconnectLocalEngine(): void {
  engineMode = "wasm";
  activeLocalUrl = null;
  try {
    localStorage.setItem(LS_LOCAL_ENABLED_KEY, "false");
  } catch {
    // ignore storage errors
  }
  emitStatus();
}

export async function clearPagesCache(): Promise<void> {
  bridgeActions?.clearMemoryCache();
  await idbClearAll();
  if (typeof caches !== "undefined") {
    try {
      const names = await caches.keys();
      await Promise.all(
        names
          .filter((n) => n.startsWith("printsim-"))
          .map((n) => caches.delete(n))
      );
    } catch {
      // ignore Cache Storage errors
    }
  }
}

function baseUrlPrefix(): string {
  const raw = import.meta.env.BASE_URL || "/";
  return raw.endsWith("/") ? raw : `${raw}/`;
}

function decodeBase64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

function envelopeToResponse(env: WorkerEnvelope): Response {
  const headers = new Headers(env.headers || {});
  if (env.content_type && !headers.has("Content-Type")) {
    headers.set("Content-Type", env.content_type);
  }
  if (env.body_base64 !== undefined) {
    const bytes = decodeBase64ToBytes(env.body_base64);
    const ab = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
    return new Response(ab, { status: env.status, headers });
  }
  return new Response(env.body_text ?? "", { status: env.status, headers });
}

function jsonResponse(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

/**
 * Deterministic, side-effect-free POST endpoints whose 200 responses may be replayed for a
 * byte-identical request body. The Python engine is seeded/deterministic for these routes.
 */
const CACHEABLE_POST_PATHS = new Set<string>([
  "/api/simulate",
  "/api/conduits",
  "/api/bom",
  "/api/recommend/motors",
  "/api/verify/deep",
  "/api/verify/signoff",
  "/api/fea/solid-part",
  "/api/superelement/bracket",
  "/api/belt-sim",
]);

/** Long-running endpoints routed to Worker #2 (heavy) so interactive edits stay responsive. */
const HEAVY_POST_PATHS = new Set<string>([
  "/api/print/preview",
  "/api/upgrades/measured",
  "/api/compare-ab",
  "/api/upgrades/optimize",
  "/api/next-measurement",
  "/api/upgrades/compare-print",
  "/api/verify/deep",
  "/api/verify/signoff",
  "/api/optimize",
  "/api/optimize/pareto",
  "/api/fea/topology-optimize",
  "/api/fea/topology-optimize/stl",
  "/api/calibration/adxl/fit",
  "/api/belt-sim",
]);

function defaultJobLabel(cleanPath: string): string {
  switch (cleanPath) {
    case "/api/print/preview":
      return "Simulating print preview…";
    case "/api/upgrades/measured":
      return "Comparing measured and modeled frequencies…";
    case "/api/compare-ab":
      return "Comparing builds under uncertainty…";
    case "/api/upgrades/optimize":
      return "Checking upgrade packages…";
    case "/api/next-measurement":
      return "Ranking baseline measurements…";
    case "/api/upgrades/compare-print":
      return "Comparing builds on this print…";
    case "/api/belt-sim":
      return "Running belt drive simulation…";
    case "/api/verify/deep":
      return "Running deep mesh verification…";
    case "/api/verify/signoff":
      return "Running sign-off verification…";
    case "/api/optimize":
      return "Optimizing printer design…";
    case "/api/optimize/pareto":
      return "Computing Pareto front…";
    case "/api/fea/topology-optimize":
    case "/api/fea/topology-optimize/stl":
      return "Running SIMP topology optimization…";
    case "/api/calibration/adxl/fit":
      return "Fitting model to ADXL data…";
    default:
      return "Running browser computation…";
  }
}

const RESPONSE_CACHE_MAX_ENTRIES = 12;
/** UTF-16 code units; ~2 bytes each worst case, keeping the RAM cache under ~24 MB. */
const RESPONSE_CACHE_MAX_CHARS = 12_000_000;
/** Terminate the idle second Pyodide worker after 60 s to release its ~150 MB WASM heap. */
const HEAVY_WORKER_IDLE_MS = 60_000;

/** Bounded LRU of live-engine JSON responses keyed by `METHOD path\nbody`. */
class ResponseLru {
  private entries = new Map<string, WorkerEnvelope>();
  private totalChars = 0;

  private static cost(key: string, env: WorkerEnvelope): number {
    return key.length + (env.body_text?.length ?? 0);
  }

  get(key: string): WorkerEnvelope | undefined {
    const hit = this.entries.get(key);
    if (hit) {
      // Refresh recency: Map iteration order is insertion order.
      this.entries.delete(key);
      this.entries.set(key, hit);
    }
    return hit;
  }

  set(key: string, env: WorkerEnvelope): void {
    const cost = ResponseLru.cost(key, env);
    if (cost > RESPONSE_CACHE_MAX_CHARS / 4) return;
    const prev = this.entries.get(key);
    if (prev) {
      this.totalChars -= ResponseLru.cost(key, prev);
      this.entries.delete(key);
    }
    this.entries.set(key, env);
    this.totalChars += cost;
    while (
      this.entries.size > RESPONSE_CACHE_MAX_ENTRIES ||
      this.totalChars > RESPONSE_CACHE_MAX_CHARS
    ) {
      const oldestKey = this.entries.keys().next().value as string | undefined;
      if (oldestKey === undefined) break;
      const oldest = this.entries.get(oldestKey);
      if (oldest) this.totalChars -= ResponseLru.cost(oldestKey, oldest);
      this.entries.delete(oldestKey);
    }
  }

  clear(): void {
    this.entries.clear();
    this.totalChars = 0;
  }
}

// ---------------------------------------------------------------------------
// Persistent IndexedDB mirror (keyed by buildHash)
// ---------------------------------------------------------------------------

interface IdbCacheRecord {
  key: string;
  buildHash: string;
  ts: number;
  envelope: WorkerEnvelope;
}

let idbPromise: Promise<IDBDatabase | null> | null = null;

function openCacheDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === "undefined") return Promise.resolve(null);
  if (idbPromise) return idbPromise;
  idbPromise = new Promise((resolve) => {
    try {
      const req = indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          const store = db.createObjectStore(IDB_STORE, { keyPath: "key" });
          store.createIndex("by_ts", "ts");
          store.createIndex("by_hash", "buildHash");
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return idbPromise;
}

/** Fast deterministic FNV-1a 64-bit pair hash for compact IndexedDB keys. */
function hashCacheKey(buildHash: string, rawKey: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < rawKey.length; i += 1) {
    const c = rawKey.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193);
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b);
  }
  return `${buildHash}:${rawKey.length}:${(h1 >>> 0).toString(36)}_${(h2 >>> 0).toString(36)}`;
}

async function idbGet(buildHash: string, rawKey: string): Promise<WorkerEnvelope | null> {
  if (!buildHash) return null;
  const db = await openCacheDb();
  if (!db) return null;
  const key = hashCacheKey(buildHash, rawKey);
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => {
        const rec = req.result as IdbCacheRecord | undefined;
        if (rec && rec.buildHash === buildHash && rec.envelope) {
          resolve(rec.envelope);
        } else {
          resolve(null);
        }
      };
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function idbSet(buildHash: string, rawKey: string, envelope: WorkerEnvelope): Promise<void> {
  if (!buildHash) return;
  if ((envelope.body_text?.length ?? 0) > IDB_MAX_PAYLOAD_CHARS) return;
  const db = await openCacheDb();
  if (!db) return;
  const key = hashCacheKey(buildHash, rawKey);
  try {
    const tx = db.transaction(IDB_STORE, "readwrite");
    const store = tx.objectStore(IDB_STORE);
    const rec: IdbCacheRecord = { key, buildHash, ts: Date.now(), envelope };
    store.put(rec);
    // Bound entry count lazily
    const countReq = store.count();
    countReq.onsuccess = () => {
      const overflow = countReq.result - IDB_MAX_ENTRIES;
      if (overflow <= 0) return;
      const idx = store.index("by_ts");
      let deleted = 0;
      const curReq = idx.openCursor();
      curReq.onsuccess = () => {
        const cursor = curReq.result;
        if (cursor && deleted < overflow) {
          cursor.delete();
          deleted += 1;
          cursor.continue();
        }
      };
    };
  } catch {
    // ignore quota / transaction errors
  }
}

async function idbPruneStaleHash(currentHash: string): Promise<void> {
  if (!currentHash) return;
  const db = await openCacheDb();
  if (!db) return;
  try {
    const tx = db.transaction(IDB_STORE, "readwrite");
    const store = tx.objectStore(IDB_STORE);
    const curReq = store.openCursor();
    curReq.onsuccess = () => {
      const cursor = curReq.result;
      if (!cursor) return;
      const rec = cursor.value as IdbCacheRecord;
      if (rec.buildHash !== currentHash) {
        cursor.delete();
      }
      cursor.continue();
    };
  } catch {
    // ignore
  }
}

async function idbClearAll(): Promise<void> {
  const db = await openCacheDb();
  if (!db) return;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

function abortError(): DOMException {
  return new DOMException("The operation was aborted.", "AbortError");
}

/** The payload in scripts/build_gh_pages_data.py is the only pre-solved pose. */
export function isDefaultSimulatePayload(parsed: Record<string, unknown>): boolean {
  if ((parsed.filament_id ?? "pla") !== "pla" || parsed.gcode_text) return false;
  if (parsed.position_ref !== "nozzle" || (parsed.include_toolpath_segments ?? true) !== true) return false;
  if (parsed.accel_override_mm_s2 != null) return false;
  if ((parsed.panel_mesh_n ?? 3) !== 3 || (parsed.bed_mesh_n ?? 8) !== 8) return false;
  const pos = parsed.toolhead_rel_pos ?? [0.5, 0.5, 0.5];
  return Array.isArray(pos) && pos.length === 3 && pos.every((v) => v === 0.5);
}

let installed = false;

export function installPagesApiBridge(): void {
  if (!IS_STATIC_PAGES || installed || typeof window === "undefined") {
    return;
  }
  installed = true;

  const origFetch = window.fetch.bind(window);
  const base = baseUrlPrefix();
  const pagesDataUrl = (rel: string) => `${base}pages-data/${rel}`;
  const pagesDataAbsBase = new URL(pagesDataUrl(""), window.location.href).href;
  const wasmZipAbsUrl = new URL(pagesDataUrl("printsim_wasm.zip"), window.location.href).href;

  // Canonical spec string -> presetId cache so untouched presets serve in <50ms
  const presetSpecToId = new Map<string, string>();
  const presetYamlToId = new Map<string, string>();

  let currentBuildHash = "";
  let nextReqId = 1;

  // Worker #1 (interactive) & Worker #2 (heavy)
  let interactiveWorker: Worker | null = null;
  let heavyWorker: Worker | null = null;

  interface PendingEntry {
    path: string;
    cacheKey: string | null;
    resolve: (env: WorkerEnvelope) => void;
    reject: (err: Error) => void;
    cleanupAbort: () => void;
    method: string;
    bodyJson: string | null;
  }

  const pendingInteractive = new Map<number, PendingEntry>();
  const pendingHeavy = new Map<number, PendingEntry>();
  let activeHeavyId: number | null = null;
  let heavyIdleTimer: number | null = null;

  const clearHeavyIdleTimer = () => {
    if (heavyIdleTimer !== null) {
      window.clearTimeout(heavyIdleTimer);
      heavyIdleTimer = null;
    }
  };
  const scheduleHeavyIdleCleanup = () => {
    clearHeavyIdleTimer();
    if (!heavyWorker || pendingHeavy.size > 0) return;
    heavyIdleTimer = window.setTimeout(() => {
      heavyIdleTimer = null;
      if (heavyWorker && pendingHeavy.size === 0) {
        heavyWorker.terminate();
        heavyWorker = null;
      }
    }, HEAVY_WORKER_IDLE_MS);
  };

  const responseCache = new ResponseLru();
  // Aborted interactive requests that were already executing still finish in Worker #1;
  // remember their cache key so the finished result is kept for an instant return.
  const abandonedCacheKeys = new Map<number, string>();

  const storeCache = (cacheKey: string, env: WorkerEnvelope) => {
    responseCache.set(cacheKey, env);
    if (currentBuildHash) {
      void idbSet(currentBuildHash, cacheKey, env);
    }
  };

  const spawnInteractiveWorker = (): Worker => {
    if (interactiveWorker) return interactiveWorker;
    const w = new Worker(new URL("../workers/pyodideWorker.ts", import.meta.url), {
      type: "module",
    });
    interactiveWorker = w;
    w.onmessage = (event: MessageEvent<any>) => {
      const msg = event.data;
      if (msg?.type === "status") {
        setWasmStatus(msg.state, msg.detail || "");
        return;
      }
      if (msg?.type === "response") {
        const entry = pendingInteractive.get(msg.id);
        if (entry) {
          pendingInteractive.delete(msg.id);
          entry.cleanupAbort();
          entry.resolve(msg.envelope);
          return;
        }
        const abandonedKey = abandonedCacheKeys.get(msg.id);
        if (abandonedKey !== undefined) {
          abandonedCacheKeys.delete(msg.id);
          const env = msg.envelope as WorkerEnvelope;
          if (env?.status === 200 && env.body_text !== undefined) {
            storeCache(abandonedKey, env);
          }
        }
        return;
      }
      if (msg?.type === "cancelled") {
        abandonedCacheKeys.delete(msg.id);
      }
    };
    w.onerror = (ev) => {
      const detail = ev.message || "Pyodide interactive worker crashed";
      setWasmStatus("error", detail);
      pendingInteractive.forEach((p) => {
        p.cleanupAbort();
        p.reject(new Error(detail));
      });
      pendingInteractive.clear();
      abandonedCacheKeys.clear();
      interactiveWorker = null;
    };
    w.postMessage({
      type: "init",
      wasmZipUrl: wasmZipAbsUrl,
      pagesDataBaseUrl: pagesDataAbsBase,
      buildHash: currentBuildHash,
      role: "interactive",
    });
    return w;
  };

  const spawnHeavyWorker = (): Worker => {
    clearHeavyIdleTimer();
    if (heavyWorker) return heavyWorker;
    const w = new Worker(new URL("../workers/pyodideWorker.ts", import.meta.url), {
      type: "module",
    });
    heavyWorker = w;
    w.onmessage = (event: MessageEvent<any>) => {
      const msg = event.data;
      if (msg?.type === "progress") {
        const entry = pendingHeavy.get(msg.id);
        if (entry) {
          activeHeavyId = msg.id;
          setProgress({
            id: msg.id,
            path: entry.path,
            step: Number(msg.step) || 0,
            total: Math.max(1, Number(msg.total) || 100),
            label: String(msg.label || defaultJobLabel(entry.path)),
          });
        }
        return;
      }
      if (msg?.type === "response") {
        const entry = pendingHeavy.get(msg.id);
        if (entry) {
          pendingHeavy.delete(msg.id);
          entry.cleanupAbort();
          if (activeHeavyId === msg.id) {
            activeHeavyId = null;
            setProgress(null);
          }
          entry.resolve(msg.envelope);
          scheduleHeavyIdleCleanup();
        }
        return;
      }
      if (msg?.type === "cancelled") {
        if (activeHeavyId === msg.id) {
          activeHeavyId = null;
          setProgress(null);
        }
        scheduleHeavyIdleCleanup();
      }
    };
    w.onerror = (ev) => {
      const detail = ev.message || "Pyodide heavy worker crashed";
      pendingHeavy.forEach((p) => {
        p.cleanupAbort();
        p.reject(new Error(detail));
      });
      pendingHeavy.clear();
      activeHeavyId = null;
      setProgress(null);
      heavyWorker = null;
    };
    w.postMessage({
      type: "init",
      wasmZipUrl: wasmZipAbsUrl,
      pagesDataBaseUrl: pagesDataAbsBase,
      buildHash: currentBuildHash,
      role: "heavy",
    });
    return w;
  };

  const terminateAndRespawnHeavy = (abortedId: number): void => {
    const aborted = pendingHeavy.get(abortedId);
    if (!aborted) return;
    pendingHeavy.delete(abortedId);
    aborted.cleanupAbort();

    // Terminate Worker #2 immediately so synchronous Python execution stops instantly!
    clearHeavyIdleTimer();
    if (heavyWorker) {
      heavyWorker.terminate();
      heavyWorker = null;
    }
    if (activeHeavyId === abortedId) {
      activeHeavyId = null;
    }
    setProgress(null);
    aborted.reject(abortError());

    // If other heavy jobs were queued behind the cancelled one, respawn Worker #2 and replay them.
    if (pendingHeavy.size > 0) {
      const fresh = spawnHeavyWorker();
      pendingHeavy.forEach((entry, reqId) => {
        fresh.postMessage({
          type: "request",
          id: reqId,
          method: entry.method,
          path: entry.path,
          bodyJson: entry.bodyJson,
        });
      });
    }
  };

  const cancelActiveHeavy = (): void => {
    if (activeHeavyId !== null && pendingHeavy.has(activeHeavyId)) {
      terminateAndRespawnHeavy(activeHeavyId);
      return;
    }
    const firstId = pendingHeavy.keys().next().value as number | undefined;
    if (firstId !== undefined) {
      terminateAndRespawnHeavy(firstId);
    }
  };

  bridgeActions = {
    origFetch,
    clearMemoryCache: () => responseCache.clear(),
    cancelActiveHeavy,
  };

  // Load manifest.json first (with a short timeout) so we have build_hash for Cache Storage & IDB,
  // then boot Worker #1 immediately.
  const manifestPromise = (async () => {
    const ctl = new AbortController();
    const timer = window.setTimeout(() => ctl.abort(), 1500);
    try {
      const res = await origFetch(pagesDataUrl("manifest.json"), {
        cache: "no-cache",
        signal: ctl.signal,
      });
      if (res.ok) {
        const data = await res.json();
        if (typeof data?.build_hash === "string") {
          currentBuildHash = data.build_hash;
          void idbPruneStaleHash(currentBuildHash);
        }
      }
    } catch {
      // ignore offline/timeout; proceed without build_hash
    } finally {
      window.clearTimeout(timer);
    }
  })();

  void manifestPromise.then(() => {
    spawnInteractiveWorker();
  });

  // Restore saved local-engine preference if user had connected previously.
  try {
    if (localStorage.getItem(LS_LOCAL_ENABLED_KEY) === "true") {
      void connectLocalEngine(getLocalBackendUrl());
    }
  } catch {
    // ignore storage errors
  }

  const callWorker = async (
    method: string,
    path: string,
    bodyJson: string | null,
    signal?: AbortSignal | null
  ): Promise<Response> => {
    if (signal?.aborted) {
      throw abortError();
    }

    const cleanPath = path.split("?", 1)[0].replace(/\/+$/, "");
    const cacheKey =
      method === "POST" && bodyJson !== null && CACHEABLE_POST_PATHS.has(cleanPath)
        ? `${method} ${cleanPath}\n${bodyJson}`
        : null;

    if (cacheKey) {
      const memHit = responseCache.get(cacheKey);
      if (memHit) return envelopeToResponse(memHit);
      await manifestPromise;
      const idbHit = await idbGet(currentBuildHash, cacheKey);
      if (idbHit) {
        responseCache.set(cacheKey, idbHit);
        return envelopeToResponse(idbHit);
      }
      if (signal?.aborted) {
        throw abortError();
      }
    } else {
      await manifestPromise;
      if (signal?.aborted) throw abortError();
    }

    const isHeavy = method === "POST" && HEAVY_POST_PATHS.has(cleanPath);
    const id = nextReqId++;

    if (isHeavy) {
      const w = spawnHeavyWorker();
      return new Promise<Response>((resolve, reject) => {
        const onAbort = () => {
          terminateAndRespawnHeavy(id);
        };
        const cleanupAbort = () => {
          signal?.removeEventListener("abort", onAbort);
        };
        pendingHeavy.set(id, {
          path: cleanPath,
          cacheKey,
          method,
          bodyJson,
          cleanupAbort,
          resolve: (env) => {
            if (cacheKey && env.status === 200 && env.body_text !== undefined) {
              storeCache(cacheKey, env);
            }
            resolve(envelopeToResponse(env));
          },
          reject,
        });
        signal?.addEventListener("abort", onAbort, { once: true });
        if (activeHeavyId === null) {
          activeHeavyId = id;
          setProgress({
            id,
            path: cleanPath,
            step: 0,
            total: 100,
            label: defaultJobLabel(cleanPath),
          });
        }
        w.postMessage({ type: "request", id, method, path, bodyJson });
      });
    }

    const w = spawnInteractiveWorker();
    return new Promise<Response>((resolve, reject) => {
      const onAbort = () => {
        if (!pendingInteractive.delete(id)) return;
        if (cacheKey) abandonedCacheKeys.set(id, cacheKey);
        w.postMessage({ type: "cancel", id });
        reject(abortError());
      };
      const cleanupAbort = () => {
        signal?.removeEventListener("abort", onAbort);
      };
      pendingInteractive.set(id, {
        path: cleanPath,
        cacheKey,
        method,
        bodyJson,
        cleanupAbort,
        resolve: (env) => {
          if (cacheKey && env.status === 200 && env.body_text !== undefined) {
            storeCache(cacheKey, env);
          }
          resolve(envelopeToResponse(env));
        },
        reject,
      });
      signal?.addEventListener("abort", onAbort, { once: true });
      w.postMessage({ type: "request", id, method, path, bodyJson });
    });
  };

  const extractPathname = (input: RequestInfo | URL): string | null => {
    try {
      const rawUrl =
        typeof input === "string"
          ? input
          : input instanceof URL
          ? input.href
          : input.url;
      if (rawUrl.startsWith("/api/")) return rawUrl;
      const parsed = new URL(rawUrl, window.location.href);
      if (parsed.origin === window.location.origin && parsed.pathname.startsWith("/api/")) {
        return `${parsed.pathname}${parsed.search}`;
      }
      return null;
    } catch {
      return null;
    }
  };

  const matchPrebakedPresetId = (parsed: Record<string, any>): string | null => {
    if (parsed.spec && typeof parsed.spec === "object") {
      const hit = presetSpecToId.get(JSON.stringify(parsed.spec));
      if (hit) return hit;
    }
    if (typeof parsed.yaml_text === "string" && parsed.yaml_text.trim()) {
      const hit = presetYamlToId.get(parsed.yaml_text.trim());
      if (hit) return hit;
    }
    return null;
  };

  window.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const apiPath = extractPathname(input);
    if (!apiPath) {
      return origFetch(input, init);
    }

    // 0. If connected to a local native PrintSim server, route all /api/* requests directly.
    if (engineMode === "local" && activeLocalUrl) {
      const targetUrl = `${activeLocalUrl}${apiPath}`;
      const cleanPathLocal = apiPath.split("?", 1)[0].replace(/\/+$/, "");
      const methodLocal = (
        init?.method ||
        (input instanceof Request ? input.method : "GET")
      ).toUpperCase();
      if (methodLocal === "POST" && isTrackedHeavyApiPath(cleanPathLocal)) {
        let effectiveInit = init;
        if (input instanceof Request && !init?.body) {
          const bodyText = await input.clone().text();
          effectiveInit = {
            method: methodLocal,
            headers: input.headers,
            body: bodyText,
            signal: init?.signal ?? input.signal,
            ...init,
          };
        }
        return runTrackedLocalFetch(
          origFetch,
          targetUrl,
          cleanPathLocal,
          effectiveInit,
          activeLocalUrl,
          setProgress
        );
      }
      if (input instanceof Request) {
        const forwarded = new Request(targetUrl, input);
        return origFetch(forwarded, init);
      }
      return origFetch(targetUrl, init);
    }

    const cleanPath = apiPath.split("?", 1)[0].replace(/\/+$/, "");
    const method = (
      init?.method ||
      (input instanceof Request ? input.method : "GET")
    ).toUpperCase();

    // 1. Static PBR hardware GLB meshes (Three.js GLTFLoader)
    if (method === "GET" && cleanPath.startsWith("/api/assets/hardware/") && cleanPath.endsWith("/visual.glb")) {
      const rel = cleanPath.replace(/^\/+/, "");
      return origFetch(`${base}${rel}`, init);
    }

    // 2. Live MCP Studio Session Bridge (no-op in static browser deployment)
    if (cleanPath.startsWith("/api/studio/")) {
      return jsonResponse({ ok: true, commands: [], runtime: "static-pages" });
    }

    // 3. Instant pre-baked catalog & hardware asset metadata
    if (method === "GET" && cleanPath === "/api/catalog") {
      return origFetch(pagesDataUrl("catalog.json"));
    }
    if (method === "GET" && cleanPath === "/api/assets/hardware") {
      return origFetch(pagesDataUrl("hardware_assets.json"));
    }
    if (method === "GET" && cleanPath.startsWith("/api/presets/")) {
      const presetId = cleanPath.slice("/api/presets/".length);
      const res = await origFetch(pagesDataUrl(`presets/${presetId}.json`));
      if (res.ok) {
        const text = await res.text();
        try {
          const data = JSON.parse(text);
          if (data?.spec) {
            presetSpecToId.set(JSON.stringify(data.spec), presetId);
          }
          if (typeof data?.yaml_text === "string") {
            presetYamlToId.set(data.yaml_text.trim(), presetId);
          }
        } catch {
          // ignore cache parse errors
        }
        return new Response(text, {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return res;
    }

    // Read JSON request body if present
    let bodyText: string | null = null;
    if (typeof init?.body === "string") {
      bodyText = init.body;
    } else if (input instanceof Request && method !== "GET" && method !== "HEAD") {
      bodyText = await input.clone().text();
    }

    // 4. Instant pre-baked startup Tet10 fallback -> Hex8 default bracket
    if (method === "POST" && (cleanPath === "/api/fea/tet-part" || cleanPath === "/api/fea/tet-step")) {
      return jsonResponse(
        {
          detail:
            "Curved Tet10 FEA (Gmsh + scikit-fem) requires a local PrintSim backend (`uv run printsim serve`); using in-browser QM6-3D Hex8 FEA.",
        },
        400
      );
    }
    if (method === "POST" && cleanPath === "/api/sil/run") {
      return jsonResponse(
        {
          detail:
            "Kalico SIL/FIL Virtual Bench requires a local PrintSim backend (`uv run printsim serve`) and a local Kalico checkout.",
        },
        501
      );
    }
    if (method === "POST" && cleanPath === "/api/fea/solid-part" && bodyText) {
      try {
        const parsed = JSON.parse(bodyText);
        if (
          (parsed.preset ?? "corner_gusset") === "corner_gusset" &&
          (parsed.material_id ?? "abs_printed") === "abs_printed" &&
          parsed.force_n == null &&
          parsed.fdm_anisotropic == null
        ) {
          const cached = await origFetch(pagesDataUrl("solid_part_default.json"));
          if (cached.ok) return cached;
        }
      } catch {
        // fall through to live worker
      }
    }

    // 5. Instant pre-baked simulation & BOM for unmodified built-in presets
    if (method === "POST" && cleanPath === "/api/simulate" && bodyText) {
      try {
        const parsed = JSON.parse(bodyText);
        if (isDefaultSimulatePayload(parsed)) {
          const presetId = matchPrebakedPresetId(parsed);
          if (presetId) {
            const cached = await origFetch(pagesDataUrl(`simulations/${presetId}.json`));
            if (cached.ok) return cached;
          }
        }
      } catch {
        // fall through to live worker
      }
    }
    if (method === "POST" && cleanPath === "/api/bom" && bodyText) {
      try {
        const parsed = JSON.parse(bodyText);
        const stock = parsed.stock_length_mm ?? 1000.0;
        const kerf = parsed.kerf_mm ?? 3.0;
        if (Math.abs(Number(stock) - 1000.0) < 1e-6 && Math.abs(Number(kerf) - 3.0) < 1e-6) {
          const presetId = matchPrebakedPresetId(parsed);
          if (presetId) {
            const cached = await origFetch(pagesDataUrl(`boms/${presetId}.json`));
            if (cached.ok) return cached;
          }
        }
      } catch {
        // fall through to live worker
      }
    }

    // 6. All live edits, optimizations, ADXL fits, FEA, belt-sim, and exports -> 2-Worker Pool
    const signal = init?.signal ?? (input instanceof Request ? input.signal : null);
    return callWorker(method, apiPath, bodyText, signal);
  };
}

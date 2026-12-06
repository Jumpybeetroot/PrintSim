/// <reference lib="webworker" />

/**
 * Background Pyodide WebAssembly worker for running PrintSim's full Python
 * multiphysics engine (NumPy, SciPy, Pydantic, PyYAML) directly in the browser
 * on GitHub Pages without a backend server.
 */

const PYODIDE_INDEX_URL = "https://cdn.jsdelivr.net/pyodide/v0.27.5/full/";
const PYODIDE_MJS_URL = `${PYODIDE_INDEX_URL}pyodide.mjs`;
const WASM_ZIP_CACHE_NAME = "printsim-wasm-bundle-v2";
const LEGACY_WASM_ZIP_CACHE_NAMES = ["printsim-wasm-bundle-v1"];

interface PyodideInstance {
  loadPackage(names: string | string[]): Promise<void>;
  pyimport(name: string): any;
  runPython(code: string): any;
  runPythonAsync(code: string): Promise<any>;
  globals: { set(key: string, value: unknown): void; get(key: string): any; delete(key: string): void };
}

type RequestMessage = {
  type: "request";
  id: number;
  method: string;
  path: string;
  bodyJson: string | null;
};

type InitMessage = {
  type: "init";
  wasmZipUrl: string;
  pagesDataBaseUrl?: string;
  buildHash?: string;
  role?: "interactive" | "heavy";
};

type WorkerInMessage = InitMessage | RequestMessage | { type: "cancel"; id: number };

let pyodide: PyodideInstance | null = null;
let dispatchFn: ((method: string, path: string, bodyJson: string | null) => any) | null = null;
let initPromise: Promise<void> | null = null;
const installedExtras = new Set<string>();
let cachedWasmZipUrl = "";
let cachedPagesDataBaseUrl = "";
let cachedBuildHash = "";
let activeRequestId: number | null = null;
// Serialize requests cleanly so concurrent /api/simulate + /api/bom calls never race.
// An explicit FIFO (instead of a promise chain) lets a "cancel" message drop a request that is
// still waiting, so superseded simulations from rapid edits never occupy the single Python thread.
const pendingRequests: RequestMessage[] = [];
let pumpScheduled = false;
let pumpRunning = false;

function postStatus(state: "booting" | "ready" | "error", detail: string): void {
  self.postMessage({ type: "status", state, detail });
}

function normalizeBaseUrl(url: string): string {
  if (!url) return "";
  return url.endsWith("/") ? url : `${url}/`;
}

function fetchSuperelementSync(category: string, assetId: string): Uint8Array | null {
  if (!cachedPagesDataBaseUrl) return null;
  try {
    const url = `${cachedPagesDataBaseUrl}assets/${encodeURIComponent(category)}/${encodeURIComponent(assetId)}/superelement.npz`;
    const xhr = new XMLHttpRequest();
    xhr.open("GET", url, false);
    xhr.responseType = "arraybuffer";
    xhr.send(null);
    if (xhr.status >= 200 && xhr.status < 300 && xhr.response) {
      return new Uint8Array(xhr.response as ArrayBuffer);
    }
    return null;
  } catch {
    return null;
  }
}

function emitProgress(step: number, total: number, label: string): void {
  if (activeRequestId === null) return;
  self.postMessage({
    type: "progress",
    id: activeRequestId,
    step,
    total,
    label,
  });
}

async function fetchWasmZipBytes(wasmZipUrl: string, buildHash: string): Promise<Uint8Array> {
  const cacheKeyUrl = buildHash
    ? `${wasmZipUrl}${wasmZipUrl.includes("?") ? "&" : "?"}h=${encodeURIComponent(buildHash)}`
    : wasmZipUrl;

  if (typeof caches !== "undefined" && buildHash) {
    try {
      // Remove legacy caches that could hold a stale zip fetched without the build-hash query param.
      void Promise.all(LEGACY_WASM_ZIP_CACHE_NAMES.map((name) => caches.delete(name))).catch(() => undefined);
      const cache = await caches.open(WASM_ZIP_CACHE_NAME);
      const cached = await cache.match(cacheKeyUrl);
      if (cached && cached.ok) {
        return new Uint8Array(await cached.arrayBuffer());
      }
      // Fetch using cacheKeyUrl (?h=<buildHash>) + no-cache so browser/CDN HTTP caches cannot
      // serve a pre-deploy printsim_wasm.zip and poison the new buildHash cache entry.
      const res = await fetch(cacheKeyUrl, { cache: "no-cache" });
      if (!res.ok) {
        throw new Error(`Failed to fetch PrintSim WASM bundle (${res.status})`);
      }
      const bytes = new Uint8Array(await res.clone().arrayBuffer());
      // Evict stale build hashes in the background, then store the new bundle.
      try {
        const keys = await cache.keys();
        await Promise.all(
          keys
            .filter((req) => req.url !== cacheKeyUrl)
            .map((req) => cache.delete(req))
        );
        await cache.put(cacheKeyUrl, res);
      } catch {
        // Ignore Cache Storage quota / privacy-mode errors.
      }
      return bytes;
    } catch {
      // Fall through to plain fetch if Cache Storage is unavailable.
    }
  }

  const zipRes = await fetch(cacheKeyUrl, { cache: "no-cache" });
  if (!zipRes.ok) {
    throw new Error(`Failed to fetch PrintSim WASM bundle (${zipRes.status})`);
  }
  return new Uint8Array(await zipRes.arrayBuffer());
}

async function ensureInitialized(
  wasmZipUrl: string,
  pagesDataBaseUrl: string,
  buildHash: string
): Promise<void> {
  if (pyodide && dispatchFn) return;
  if (initPromise) return initPromise;

  initPromise = (async () => {
    try {
      postStatus("booting", "Loading Python WebAssembly runtime…");
      // Start the PrintSim bundle download immediately so it overlaps the Pyodide runtime and
      // package downloads instead of waiting behind them.
      const zipBytesPromise: Promise<Uint8Array> = fetchWasmZipBytes(wasmZipUrl, buildHash);
      // Avoid an unhandled rejection if the runtime load fails first; the await below rethrows.
      zipBytesPromise.catch(() => undefined);

      const pyodideModule: any = await import(/* @vite-ignore */ PYODIDE_MJS_URL);
      const py: PyodideInstance = await pyodideModule.loadPyodide({
        indexURL: PYODIDE_INDEX_URL,
      });

      postStatus("booting", "Loading NumPy, SciPy & Pydantic…");
      // micropip is only needed for optional non-STL mesh imports (.obj/.3mf); it loads on demand
      // in ensureOptionalWheel() rather than on every engine boot.
      await py.loadPackage(["numpy", "scipy", "pydantic", "pyyaml"]);

      postStatus("booting", "Unpacking PrintSim solver engine…");
      const zipBytes = await zipBytesPromise;
      py.globals.set("_printsim_zip_bytes", zipBytes);
      py.globals.set("_printsim_fetch_se_js", fetchSuperelementSync);
      py.globals.set("_printsim_progress_js", emitProgress);

      await py.runPythonAsync(`
import io, json, os, sys, zipfile
_buf = io.BytesIO(bytes(_printsim_zip_bytes.to_py()))
os.makedirs("/printsim", exist_ok=True)
with zipfile.ZipFile(_buf, "r") as _zf:
    _zf.extractall("/printsim")
del _buf, _zf
if "/printsim" not in sys.path:
    sys.path.insert(0, "/printsim")
import printsim.wasm_dispatch as _wasm_dispatch

def _printsim_asset_fetcher(category, asset_id, npz_path):
    raw = _printsim_fetch_se_js(str(category), str(asset_id))
    if raw is None:
        return False
    data = bytes(raw.to_py()) if hasattr(raw, "to_py") else bytes(raw)
    if not data:
        return False
    target = os.path.join(
        "/printsim/printsim/assets/hardware",
        str(category),
        str(asset_id),
        "superelement.npz",
    )
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "wb") as _fh:
        _fh.write(data)
    npz_str = str(npz_path)
    if os.path.abspath(npz_str) != os.path.abspath(target):
        os.makedirs(os.path.dirname(npz_str), exist_ok=True)
        with open(npz_str, "wb") as _fh:
            _fh.write(data)
    return True

def _printsim_progress_cb(step, total, label):
    _printsim_progress_js(int(step), int(total), str(label))

_wasm_dispatch.configure_wasm_runtime(
    asset_fetcher=_printsim_asset_fetcher if ${pagesDataBaseUrl ? "True" : "False"} else None,
    progress_cb=_printsim_progress_cb,
)

def _printsim_dispatch_env(method, path, body_json):
    env = _wasm_dispatch.dispatch_api_request(method, path, body_json)
    hdrs = env.get("headers")
    return (
        int(env.get("status", 200)),
        str(env.get("content_type", "application/json")),
        json.dumps(hdrs) if hdrs else "",
        env.get("body_text"),
        env.get("body_base64"),
    )
`);
      py.globals.delete("_printsim_zip_bytes");

      dispatchFn = py.globals.get("_printsim_dispatch_env");
      pyodide = py;
      postStatus("ready", "Browser Python FEA engine ready");
    } catch (err) {
      initPromise = null;
      const msg = err instanceof Error ? err.message : String(err);
      postStatus("error", msg);
      throw err;
    }
  })();

  return initPromise;
}

async function ensureOptionalWheel(pkg: "trimesh"): Promise<void> {
  if (!pyodide || installedExtras.has(pkg)) return;
  postStatus("booting", `Loading ${pkg} for mesh import…`);
  await pyodide.loadPackage("micropip");
  await pyodide.runPythonAsync(`
import micropip
await micropip.install("${pkg}", deps=False)
`);
  installedExtras.add(pkg);
  postStatus("ready", "Browser Python FEA engine ready");
}

function requiredExtraForRequest(path: string, bodyJson: string | null): "trimesh" | null {
  const clean = path.split("?", 1)[0].replace(/\/+$/, "");
  // STL & DXF exports and STL voxelization run with zero extra wheels in pure NumPy/Python.
  // Only non-STL uploaded meshes (.obj / .3mf / .ply) still need trimesh.
  if (clean === "/api/fea/solid-stl" && bodyJson) {
    try {
      const parsed = JSON.parse(bodyJson);
      const ft = String(parsed?.file_type ?? "stl").trim().toLowerCase().replace(/^\./, "");
      if (ft && ft !== "stl") {
        return "trimesh";
      }
    } catch {
      // ignore parse errors; let Python report 422
    }
  }
  return null;
}

async function handleRequest(msg: RequestMessage): Promise<void> {
  activeRequestId = msg.id;
  try {
    if (!pyodide || !dispatchFn) {
      if (!cachedWasmZipUrl) {
        throw new Error("PrintSim browser worker not initialized");
      }
      await ensureInitialized(cachedWasmZipUrl, cachedPagesDataBaseUrl, cachedBuildHash);
    }
    const extra = requiredExtraForRequest(msg.path, msg.bodyJson);
    if (extra) {
      try {
        await ensureOptionalWheel(extra);
      } catch (wheelErr) {
        console.warn(`Optional Pyodide wheel '${extra}' failed:`, wheelErr);
      }
    }

    const envProxy = dispatchFn!(msg.method, msg.path, msg.bodyJson);
    let envelope: Record<string, unknown>;
    try {
      const status = Number(envProxy.get(0));
      const contentType = String(envProxy.get(1) || "application/json");
      const headersJson = String(envProxy.get(2) || "");
      const bodyText = envProxy.get(3);
      const bodyBase64 = envProxy.get(4);
      envelope = {
        status,
        content_type: contentType,
      };
      if (headersJson) {
        envelope.headers = JSON.parse(headersJson);
      }
      if (bodyText !== undefined && bodyText !== null) {
        envelope.body_text = String(bodyText);
      }
      if (bodyBase64 !== undefined && bodyBase64 !== null) {
        envelope.body_base64 = String(bodyBase64);
      }
    } finally {
      if (envProxy && typeof envProxy.destroy === "function") {
        envProxy.destroy();
      }
    }
    self.postMessage({
      type: "response",
      id: msg.id,
      envelope,
    });
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    self.postMessage({
      type: "response",
      id: msg.id,
      envelope: {
        status: 500,
        content_type: "application/json",
        body_text: JSON.stringify({ detail: `Browser engine error: ${detail}` }),
      },
    });
  } finally {
    activeRequestId = null;
  }
}

self.onmessage = (event: MessageEvent<WorkerInMessage>) => {
  const msg = event.data;
  if (msg.type === "init") {
    cachedWasmZipUrl = msg.wasmZipUrl;
    cachedPagesDataBaseUrl = normalizeBaseUrl(msg.pagesDataBaseUrl || "");
    cachedBuildHash = msg.buildHash || "";
    void ensureInitialized(cachedWasmZipUrl, cachedPagesDataBaseUrl, cachedBuildHash).catch(() => {
      // status already emitted
    });
    return;
  }

  if (msg.type === "request") {
    pendingRequests.push(msg);
    schedulePump();
    return;
  }

  if (msg.type === "cancel") {
    // Only requests that have not started can be dropped inside the worker: Python runs
    // synchronously, so an in-flight heavy job is cancelled by the bridge via worker.terminate().
    const idx = pendingRequests.findIndex((req) => req.id === msg.id);
    if (idx >= 0) {
      pendingRequests.splice(idx, 1);
      self.postMessage({ type: "cancelled", id: msg.id });
    }
  }
};

function schedulePump(): void {
  if (pumpScheduled || pumpRunning) return;
  pumpScheduled = true;
  // A macrotask hop (not a microtask) so "cancel" / newer "request" messages that arrived while
  // the previous request held the thread are delivered before the next request is picked.
  setTimeout(() => {
    pumpScheduled = false;
    void pumpOne();
  }, 0);
}

async function pumpOne(): Promise<void> {
  const next = pendingRequests.shift();
  if (!next) return;
  pumpRunning = true;
  try {
    await handleRequest(next);
  } finally {
    pumpRunning = false;
    if (pendingRequests.length > 0) {
      schedulePump();
    }
  }
}

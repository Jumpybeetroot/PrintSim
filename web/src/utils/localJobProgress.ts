/**
 * Live progress polling & cancellation for heavy jobs running on a local PrintSim FastAPI server.
 *
 * Works in both:
 *  - Standard local sessions (`printsim serve`, via `installLocalJobBridge()`), and
 *  - Hosted GitHub Pages Studio connected to a local engine (via `runTrackedLocalFetch()`).
 *
 * Attaches an `X-PrintSim-Job-Id` header to heavy POST routes, polls
 * `GET /api/jobs/{id}/progress` every 250 ms, and supports instant cancellation via both
 * `AbortController` and `POST /api/jobs/{id}/cancel` (stopping the server-side solver on its next
 * progress callback tick).
 */

export interface LocalJobProgress {
  id: number;
  path: string;
  step: number;
  total: number;
  label: string;
}

const HEAVY_JOB_LABELS: Record<string, string> = {
  "/api/compare-ab": "Comparing builds under uncertainty",
  "/api/upgrades/optimize": "Checking upgrade packages",
  "/api/next-measurement": "Ranking baseline measurements",
  "/api/verify/deep": "Deep FEA verification",
  "/api/verify/signoff": "Sign-Off verification",
  "/api/optimize": "AI design optimization",
  "/api/optimize/pareto": "Pareto optimization",
  "/api/calibration/adxl/fit": "ADXL auto-fit",
  "/api/belt-sim": "CoreXY belt drive simulation",
};

export function isTrackedHeavyApiPath(cleanPath: string): boolean {
  return cleanPath in HEAVY_JOB_LABELS;
}

export function isAbortLikeError(err: unknown): boolean {
  return err instanceof DOMException
    ? err.name === "AbortError"
    : err instanceof Error && err.name === "AbortError";
}

let currentLocalProgress: LocalJobProgress | null = null;
const progressListeners = new Set<(p: LocalJobProgress | null) => void>();

interface ActiveLocalJob {
  numId: number;
  jobId: string;
  controller: AbortController;
  cancelOnServer: () => void;
}

let nextNumId = 1;
let activeJob: ActiveLocalJob | null = null;
let localBridgeInstalled = false;

function emitLocalProgress(next: LocalJobProgress | null): void {
  currentLocalProgress = next;
  progressListeners.forEach((fn) => fn(next));
}

export function getLocalProgress(): LocalJobProgress | null {
  return currentLocalProgress;
}

export function subscribeLocalProgress(
  listener: (p: LocalJobProgress | null) => void
): () => void {
  progressListeners.add(listener);
  listener(currentLocalProgress);
  return () => {
    progressListeners.delete(listener);
  };
}

export function cancelActiveLocalJob(): void {
  const job = activeJob;
  if (!job) return;
  job.cancelOnServer();
  job.controller.abort();
}

function makeJobId(numId: number): string {
  const rand = Math.random().toString(36).slice(2, 10);
  return `job-${Date.now().toString(36)}-${numId}-${rand}`;
}

export async function runTrackedLocalFetch(
  origFetch: typeof window.fetch,
  targetUrl: string,
  cleanPath: string,
  init: RequestInit | undefined,
  baseOrigin: string,
  onProgress?: (p: LocalJobProgress | null) => void
): Promise<Response> {
  const numId = nextNumId++;
  const jobId = makeJobId(numId);
  const initialLabel = HEAVY_JOB_LABELS[cleanPath] || "Running calculation";
  const prefix = baseOrigin.replace(/\/+$/, "");

  const controller = new AbortController();
  const callerSignal = init?.signal;

  const cancelOnServer = () => {
    void origFetch(`${prefix}/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }).catch(() => undefined);
  };

  const onCallerAbort = () => {
    cancelOnServer();
    controller.abort();
  };

  if (callerSignal) {
    if (callerSignal.aborted) {
      return Promise.reject(new DOMException("The operation was aborted.", "AbortError"));
    }
    callerSignal.addEventListener("abort", onCallerAbort, { once: true });
  }

  const headers = new Headers(init?.headers || {});
  headers.set("X-PrintSim-Job-Id", jobId);

  const publish = (p: LocalJobProgress | null) => {
    emitLocalProgress(p);
    onProgress?.(p);
  };

  activeJob = { numId, jobId, controller, cancelOnServer };
  publish({ id: numId, path: cleanPath, step: 0, total: 100, label: initialLabel });

  let stopped = false;
  let pollInFlight = false;
  let lastStep = 0;
  let lastTotal = 100;
  let lastLabel = initialLabel;
  const pollTimer = window.setInterval(() => {
    if (stopped || pollInFlight) return;
    if (typeof document !== "undefined" && document.hidden) return;
    pollInFlight = true;
    void origFetch(`${prefix}/api/jobs/${encodeURIComponent(jobId)}/progress`, {
      method: "GET",
    })
      .then(async (res) => {
        if (!res.ok || stopped) return;
        const data = await res.json().catch(() => null);
        if (!data || !data.found || data.done || stopped) return;
        const nextStep = Number(data.step) || 0;
        const nextTotal = Math.max(Number(data.total) || 100, 1);
        const nextLabel = String(data.label || initialLabel);
        if (nextStep === lastStep && nextTotal === lastTotal && nextLabel === lastLabel) {
          return;
        }
        lastStep = nextStep;
        lastTotal = nextTotal;
        lastLabel = nextLabel;
        publish({
          id: numId,
          path: cleanPath,
          step: nextStep,
          total: nextTotal,
          label: nextLabel,
        });
      })
      .catch(() => undefined)
      .finally(() => {
        pollInFlight = false;
      });
  }, 400);

  try {
    const res = await origFetch(targetUrl, {
      ...init,
      headers,
      signal: controller.signal,
    });
    if (res.status === 499) {
      throw new DOMException("The operation was aborted.", "AbortError");
    }
    return res;
  } finally {
    stopped = true;
    window.clearInterval(pollTimer);
    callerSignal?.removeEventListener("abort", onCallerAbort);
    if (activeJob?.numId === numId) {
      activeJob = null;
      publish(null);
    }
  }
}

export function installLocalJobBridge(): void {
  if (
    import.meta.env.VITE_STATIC_PAGES === "true" ||
    localBridgeInstalled ||
    typeof window === "undefined"
  ) {
    return;
  }
  localBridgeInstalled = true;

  const origFetch = window.fetch.bind(window);
  window.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const method = (
      init?.method ||
      (input instanceof Request ? input.method : "GET")
    ).toUpperCase();
    if (method !== "POST") {
      return origFetch(input, init);
    }

    let rawUrl: string;
    if (typeof input === "string") rawUrl = input;
    else if (input instanceof URL) rawUrl = input.href;
    else rawUrl = input.url;

    let cleanPath: string | null = null;
    if (rawUrl.startsWith("/api/")) {
      cleanPath = rawUrl.split("?", 1)[0].replace(/\/+$/, "");
    } else {
      try {
        const parsed = new URL(rawUrl, window.location.href);
        if (parsed.origin === window.location.origin && parsed.pathname.startsWith("/api/")) {
          cleanPath = parsed.pathname.replace(/\/+$/, "");
        }
      } catch {
        cleanPath = null;
      }
    }

    if (!cleanPath || !isTrackedHeavyApiPath(cleanPath)) {
      return origFetch(input, init);
    }

    let effectiveInit = init;
    if (input instanceof Request && !init?.body) {
      const bodyText = await input.clone().text();
      effectiveInit = {
        method,
        headers: input.headers,
        body: bodyText,
        signal: init?.signal ?? input.signal,
        ...init,
      };
    }

    return runTrackedLocalFetch(origFetch, rawUrl, cleanPath, effectiveInit, "");
  };
}

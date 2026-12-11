import {
  CompareFirmwaresRequest,
  CompareFirmwaresResponse,
  ReplayDiffRequest,
  ReplayDiffResponse,
  SilBenchRequest,
  SilBenchResponse,
  VirtualPrintDefectChannel,
  VirtualPrinterRequest,
  VirtualPrinterResponse,
  VirtualPrintRequest,
  VirtualPrintResponse,
} from "../types";

async function postSilJson<TReq, TRes>(
  url: string,
  label: string,
  request: TReq,
  signal?: AbortSignal
): Promise<TRes> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal,
  });

  const text = await res.text();
  let payload: unknown = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = null;
    }
  }

  if (!res.ok) {
    const detail =
      payload && typeof payload === "object"
        ? (payload as { detail?: unknown; message?: unknown }).detail ??
          (payload as { message?: unknown }).message
        : null;
    const msg =
      typeof detail === "string" && detail.trim().length > 0
        ? detail.trim()
        : `${label} failed (HTTP ${res.status} ${res.statusText})`;
    throw new Error(msg);
  }

  if (!payload || typeof payload !== "object") {
    throw new Error(`${label} returned an empty or invalid JSON response.`);
  }

  return payload as TRes;
}

/**
 * Call the PrintSim FastAPI SIL/FIL Virtual Bench endpoint (`POST /api/sil/run`).
 * Requires a live local `printsim serve` backend with a local Kalico checkout.
 */
export async function runSilBench(
  request: SilBenchRequest,
  signal?: AbortSignal
): Promise<SilBenchResponse> {
  return postSilJson<SilBenchRequest, SilBenchResponse>(
    "/api/sil/run",
    "SIL Virtual Bench",
    request,
    signal
  );
}

/** Boot a live VirtualMCU + klippy.py session (`POST /api/sil/virtual-printer`). */
export async function runVirtualPrinterSession(
  request: VirtualPrinterRequest,
  signal?: AbortSignal
): Promise<VirtualPrinterResponse> {
  return postSilJson<VirtualPrinterRequest, VirtualPrinterResponse>(
    "/api/sil/virtual-printer",
    "Virtual Printer Session",
    request,
    signal
  );
}

/** Run multi-firmware A/B SIL comparison (`POST /api/sil/compare-firmwares`). */
export async function compareFirmwaresSil(
  request: CompareFirmwaresRequest,
  signal?: AbortSignal
): Promise<CompareFirmwaresResponse> {
  return postSilJson<CompareFirmwaresRequest, CompareFirmwaresResponse>(
    "/api/sil/compare-firmwares",
    "Firmware A/B Comparison",
    request,
    signal
  );
}

/** Sweep 3D deposited-bead geometry & metrology (`POST /api/sil/virtual-print`). */
export async function runVirtualPrint3d(
  request: VirtualPrintRequest,
  signal?: AbortSignal
): Promise<VirtualPrintResponse> {
  return postSilJson<VirtualPrintRequest, VirtualPrintResponse>(
    "/api/sil/virtual-print",
    "3D Virtual Print",
    request,
    signal
  );
}

/** Fetch or compute SIL replay bundle verification + A/B diff (`POST /api/sil/replay-diff`). */
export async function runSilReplayDiff(
  request: ReplayDiffRequest,
  signal?: AbortSignal
): Promise<ReplayDiffResponse> {
  return postSilJson<ReplayDiffRequest, ReplayDiffResponse>(
    "/api/sil/replay-diff",
    "SIL Replay Diff",
    request,
    signal
  );
}

export interface VirtualPrintViewportState {
  result: VirtualPrintResponse | null;
  channel: VirtualPrintDefectChannel;
  visible: boolean;
  cursorPosMm: [number, number, number] | null;
}

type Listener = () => void;

let vpState: VirtualPrintViewportState = {
  result: null,
  channel: "contour_error_um",
  visible: true,
  cursorPosMm: null,
};

const vpListeners = new Set<Listener>();

function emitVpState(): void {
  for (const listener of vpListeners) {
    listener();
  }
}

export const virtualPrintViewportStore = {
  subscribe(listener: Listener): () => void {
    vpListeners.add(listener);
    return () => {
      vpListeners.delete(listener);
    };
  },
  getSnapshot(): VirtualPrintViewportState {
    return vpState;
  },
  setVirtualPrint(result: VirtualPrintResponse | null, visible = true): void {
    vpState = { ...vpState, result, visible };
    emitVpState();
  },
  setChannel(channel: VirtualPrintDefectChannel): void {
    if (vpState.channel === channel) return;
    vpState = { ...vpState, channel };
    emitVpState();
  },
  setVisible(visible: boolean): void {
    if (vpState.visible === visible) return;
    vpState = { ...vpState, visible };
    emitVpState();
  },
  setCursorPosMm(cursorPosMm: [number, number, number] | null): void {
    vpState = { ...vpState, cursorPosMm };
    emitVpState();
  },
};

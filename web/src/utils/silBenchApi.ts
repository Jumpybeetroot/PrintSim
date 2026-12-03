import { SilBenchRequest, SilBenchResponse } from "../types";

/**
 * Call the PrintSim FastAPI SIL/FIL Virtual Bench endpoint (`POST /api/sil/run`).
 * Requires a live local `printsim serve` backend with a local Kalico checkout.
 */
export async function runSilBench(
  request: SilBenchRequest,
  signal?: AbortSignal
): Promise<SilBenchResponse> {
  const res = await fetch("/api/sil/run", {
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
        : `SIL Virtual Bench failed (HTTP ${res.status} ${res.statusText})`;
    throw new Error(msg);
  }

  if (!payload || typeof payload !== "object") {
    throw new Error("SIL Virtual Bench returned an empty or invalid JSON response.");
  }

  return payload as SilBenchResponse;
}

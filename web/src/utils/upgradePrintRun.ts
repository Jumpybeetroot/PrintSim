import type { UpgradePrintSource } from "../components/UpgradePrintSource";

export interface UpgradePrintBuild {
  id: string;
  label: string;
  addedCostUsd: number | null;
  max_flow_mm3_s: number;
  max_speed_mm_s: number;
  max_accel_mm_s2: number;
  max_z_speed_mm_s?: number;
  max_z_accel_mm_s2?: number;
  square_corner_velocity_mm_s?: number;
  filament_diameter_mm?: number;
}

export interface PrintEstimate {
  id: string;
  time_s: number;
  flow_limited: boolean;
  speed_limited: boolean;
  accel_limited: boolean;
  file_accel_limited?: boolean;
}

export interface UpgradePrintResult {
  source: "benchmark" | "file";
  move_count: number;
  peak_requested_flow_mm3_s: number;
  unmodeled_commands?: string[];
  results: PrintEstimate[];
}

export type ComparePrint = (text: string | null, builds: UpgradePrintBuild[], signal?: AbortSignal) => Promise<UpgradePrintResult>;

function buildKey(build: UpgradePrintBuild, diameter: number) {
  return JSON.stringify([build.id, build.max_flow_mm3_s, build.max_speed_mm_s, build.max_accel_mm_s2,
    build.max_z_speed_mm_s, build.max_z_accel_mm_s2, build.square_corner_velocity_mm_s, diameter]);
}

async function readPrint(source: UpgradePrintSource) {
  if (source.kind === "benchmark") return null;
  const maxBytes = 8 * 1024 * 1024;
  let text: string;
  if (source.kind === "studio") {
    text = source.text;
    if (new Blob([text]).size > maxBytes) throw new Error("Use Studio G-code of 8 MiB or less.");
  } else {
    if (!source.file || !source.file.size) throw new Error("Choose a G-code file containing print moves.");
    if (source.file.size > maxBytes) throw new Error("Choose a G-code file of 8 MiB or less.");
    text = await source.file.text();
  }
  if (!text.trim()) throw new Error("The selected print is empty. Use G-code containing print moves.");
  if (text.includes("\u0000") || text.startsWith("GCDE")) throw new Error("Use plain-text G-code to compare this print.");
  return text;
}

/** A single source and category. Completed rows survive review, reordering and filtering. */
export class UpgradePrintRun {
  private readonly estimates = new Map<string, { estimate: PrintEstimate; report: Omit<UpgradePrintResult, "results"> }>();
  private readonly failures = new Map<string, string>();
  private text?: Promise<string | null>;
  private work: { builds: UpgradePrintBuild[]; compare: ComparePrint; onChange: () => void } | null = null;
  private request: AbortController | null = null;

  constructor(readonly source: UpgradePrintSource) {}

  sync(builds: UpgradePrintBuild[], compare: ComparePrint, onChange: () => void) {
    this.work = { builds, compare, onChange };
    void this.advance();
  }

  pause() {
    this.work = null;
    this.request?.abort();
    this.request = null;
  }

  retry() {
    this.failures.clear();
    void this.advance();
  }

  snapshot(builds: UpgradePrintBuild[]) {
    const diameter = builds[0]?.filament_diameter_mm ?? 1.75;
    const keys = builds.map((build) => buildKey(build, diameter));
    const baseline = this.estimates.get(keys[0]);
    const results = keys.flatMap((key) => this.estimates.get(key)?.estimate ?? []);
    const failed = keys.filter((key) => this.failures.has(key));
    return {
      result: baseline ? { ...baseline.report, results } : null,
      pendingCount: keys.length - results.length - failed.length,
      failedCount: failed.length,
      error: this.failures.get(failed[0]) ?? null,
      running: this.request !== null,
    };
  }

  private async advance() {
    const work = this.work;
    if (this.request || !work?.builds.length) return;
    const current = work.builds[0];
    const diameter = current.filament_diameter_mm ?? 1.75;
    const currentKey = buildKey(current, diameter);
    // A baseline can be shown while the first upgrade simulation is still running.
    const eligible = this.estimates.has(currentKey) ? work.builds.slice(1) : [current];
    const batch = eligible.filter((build) => {
      const key = buildKey(build, diameter);
      return !this.estimates.has(key) && !this.failures.has(key);
    });
    if (!batch.length) return;

    const controller = new AbortController();
    this.request = controller;
    work.onChange();
    try {
      this.text ??= readPrint(this.source).catch((error) => {
        this.text = undefined;
        throw error;
      });
      const text = await this.text;
      if (controller.signal.aborted) return;
      // The model reads sliced filament diameter from the first build on every request.
      const payload = batch.map((build) => ({ ...build, filament_diameter_mm: diameter }));
      const { results, ...report } = await work.compare(text, payload, controller.signal);
      if (controller.signal.aborted) return;
      for (const build of batch) {
        const key = buildKey(build, diameter);
        const estimate = results.find(({ id }) => id === build.id);
        if (estimate) this.estimates.set(key, { estimate, report });
        else this.failures.set(key, `Missing print estimate for ${build.label}.`);
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        const message = error instanceof Error ? error.message : "Could not estimate this print.";
        for (const build of batch) this.failures.set(buildKey(build, diameter), message);
      }
    } finally {
      if (this.request === controller) {
        this.request = null;
        this.work?.onChange();
        void this.advance();
      }
    }
  }
}

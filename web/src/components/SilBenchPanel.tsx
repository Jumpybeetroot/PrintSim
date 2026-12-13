import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { LatestRequest } from "../utils/latestRequest";
import {
  CompareFirmwaresResponse,
  ReplayDiffResponse,
  SilBenchRequest,
  SilBenchResponse,
  SilScenarioResult,
  SimulationResponse,
  VirtualPrintDefectChannel,
  VirtualPrinterResponse,
  VirtualPrintResponse,
} from "../types";
import { humanizeId, prettifySolverText, prettifyUnits } from "../utils/displayText";
import {
  getEngineMode,
  IS_STATIC_PAGES,
  subscribePagesEngineStatus,
} from "../utils/pagesApiBridge";
import {
  compareFirmwaresSil,
  runSilBench,
  runSilReplayDiff,
  runVirtualPrint3d,
  runVirtualPrinterSession,
  virtualPrintViewportStore,
} from "../utils/silBenchApi";
import { SilTimeTravelDebugger } from "./SilTimeTravelDebugger";
import { VIRTUAL_PRINT_CHANNELS } from "./VirtualPrintViewportLayer";

type SilToolTab = "bench" | "virtual_mcu" | "compare_fw" | "virtual_print" | "time_travel";

const SIL_TOOL_TABS: ReadonlyArray<{ id: SilToolTab; label: string }> = [
  { id: "bench", label: "SIL Bench" },
  { id: "virtual_mcu", label: "Virtual MCU" },
  { id: "compare_fw", label: "Firmware A/B" },
  { id: "virtual_print", label: "3D Bead" },
  { id: "time_travel", label: "Time-Travel" },
];

const FIRMWARE_CHOICES: ReadonlyArray<{ id: string; label: string }> = [
  { id: "kalico", label: "Kalico" },
  { id: "klipper", label: "Klipper" },
  { id: "serval", label: "Serval" },
  { id: "marlin", label: "Marlin" },
  { id: "rrf", label: "RepRapFW" },
];

const BENCHMARK_CHOICES: ReadonlyArray<{ id: string; label: string }> = [
  { id: "benchy_bow", label: "Benchy Bow" },
  { id: "m3_m5_holes", label: "M3/M5 Holes" },
  { id: "arachne_thin_wall", label: "Arachne Thin Wall" },
  { id: "multi_island_seam", label: "Multi-Island Seam" },
  { id: "full_suite", label: "Full Suite" },
];

interface Props {
  sim: SimulationResponse;
  yamlText?: string;
  onOpenRunLocal?: () => void;
}

const LOCAL_SIL_CLI_CMD = `# Start local Studio server (auto-detects ../kalico, or set KALICO_REPO):
KALICO_REPO=/path/to/kalico uv run printsim serve --port 8000 --reload
# Or run headless from the CLI:
uv run printsim sil examples/corexy_voron_style.yaml --kalico /path/to/kalico`;

const FRAME_PROFILE_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: "", label: "Current printer spec" },
  { value: "extrusion_3030", label: "3030 Aluminum Extrusion" },
  { value: "extrusion_2020", label: "2020 Aluminum Extrusion" },
];

const UNIT_SUFFIXES: ReadonlyArray<[string, string]> = [
  ["_mm3_s", "mm³/s"],
  ["_mm_s2", "mm/s²"],
  ["_mm_s", "mm/s"],
  ["_mpa", "MPa"],
  ["_hz", "Hz"],
  ["_um", "µm"],
  ["_mm", "mm"],
  ["_ms", "ms"],
  ["_kg", "kg"],
  ["_pct", "%"],
  ["_db", "dB"],
  ["_c", "°C"],
  ["_w", "W"],
  ["_n", "N"],
  ["_g", "g"],
  ["_s", "s"],
];

function formatMetricKey(key: string): { label: string; unit: string | null } {
  const lower = key.toLowerCase();
  for (const [suffix, unit] of UNIT_SUFFIXES) {
    if (lower.endsWith(suffix) && key.length > suffix.length) {
      return {
        label: humanizeId(key.slice(0, -suffix.length)),
        unit,
      };
    }
  }
  return { label: humanizeId(key), unit: null };
}

function formatNumber(n: number): string {
  if (!Number.isFinite(n)) return "—";
  const abs = Math.abs(n);
  if (abs === 0) return "0";
  if (abs >= 1000) return Math.round(n).toLocaleString();
  if (abs >= 100) return n.toFixed(1);
  if (abs >= 1) return n.toFixed(2).replace(/\.?0+$/, "");
  if (abs >= 0.01) return n.toFixed(3).replace(/\.?0+$/, "");
  return n.toExponential(2);
}

function formatMetricValue(val: unknown, unit: string | null): string {
  if (val == null) return "—";
  if (typeof val === "boolean") return val ? "Yes" : "No";
  if (typeof val === "number") {
    const num = formatNumber(val);
    return unit ? `${num} ${unit}` : num;
  }
  if (typeof val === "string") {
    const clean = prettifyUnits(val);
    return unit && !clean.includes(unit) ? `${clean} ${unit}` : clean;
  }
  if (Array.isArray(val)) {
    if (val.length === 0) return "None";
    if (val.every((v) => typeof v === "number" || typeof v === "string")) {
      const preview = val
        .slice(0, 4)
        .map((v) => (typeof v === "number" ? formatNumber(v) : prettifyUnits(String(v))))
        .join(", ");
      return val.length > 4 ? `${preview} (+${val.length - 4})` : preview;
    }
    return `${val.length} items`;
  }
  if (typeof val === "object") {
    const keys = Object.keys(val as Record<string, unknown>);
    return `${keys.length} fields`;
  }
  return String(val);
}

function renderMetricEntries(metrics: Record<string, unknown>): Array<{
  key: string;
  label: string;
  value: string;
}> {
  const rows: Array<{ key: string; label: string; value: string }> = [];
  for (const [k, v] of Object.entries(metrics)) {
    if (v === undefined) continue;
    const { label, unit } = formatMetricKey(k);
    if (v && typeof v === "object" && !Array.isArray(v)) {
      const nested = Object.entries(v as Record<string, unknown>);
      if (nested.length > 0 && nested.length <= 6) {
        for (const [nk, nv] of nested) {
          const sub = formatMetricKey(nk);
          rows.push({
            key: `${k}.${nk}`,
            label: `${label} · ${sub.label}`,
            value: formatMetricValue(nv, sub.unit),
          });
        }
        continue;
      }
    }
    rows.push({
      key: k,
      label,
      value: formatMetricValue(v, unit),
    });
  }
  return rows;
}

function getSuiteMeta(suiteVal: unknown): {
  passed: boolean | null;
  summary: string | null;
  metrics: Record<string, unknown>;
} {
  if (!suiteVal || typeof suiteVal !== "object" || Array.isArray(suiteVal)) {
    return {
      passed: null,
      summary: suiteVal == null ? null : String(suiteVal),
      metrics: {},
    };
  }
  const obj = suiteVal as Record<string, unknown>;
  const passed = typeof obj.passed === "boolean" ? obj.passed : null;
  const summary =
    typeof obj.summary === "string" && obj.summary.trim().length > 0
      ? prettifySolverText(obj.summary)
      : null;

  const rest: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(obj)) {
    if (k === "passed" || k === "summary" || k === "name") continue;
    rest[k] = v;
  }
  return { passed, summary, metrics: rest };
}

export const SilBenchPanel: React.FC<Props> = ({
  sim,
  yamlText,
  onOpenRunLocal,
}) => {
  const [isLocalEngine, setIsLocalEngine] = useState<boolean>(
    () => !IS_STATIC_PAGES || getEngineMode() === "local"
  );
  const [activeTab, setActiveTab] = useState<SilToolTab>("bench");
  const [frameProfile, setFrameProfile] = useState<string>("");
  const [strict, setStrict] = useState(false);
  const [fociBackend, setFociBackend] = useState("auto");
  const [fwLive, setFwLive] = useState(false);
  const [advanced, setAdvanced] = useState<boolean>(false);
  const [monteCarloTrials, setMonteCarloTrials] = useState<number>(25);
  const [printerCfgText, setPrinterCfgText] = useState<string>("");
  const [gcodeText, setGcodeText] = useState<string>("");

  // Virtual MCU state
  const [vmcuGcode, setVmcuGcode] = useState<string>("G28\nPROBE_ACCURACY SAMPLES=3");
  const [vmcuProbeKind, setVmcuProbeKind] = useState<string>("probe_tap");
  const [vmcuTimeScale, setVmcuTimeScale] = useState<number>(2.0);
  const [vmcuResult, setVmcuResult] = useState<VirtualPrinterResponse | null>(null);

  // Multi-firmware A/B state
  const [selectedFirmwares, setSelectedFirmwares] = useState<string[]>([
    "kalico",
    "klipper",
    "marlin",
    "rrf",
  ]);
  const [fwBenchmark, setFwBenchmark] = useState<string>("benchy_bow");
  const [fwResult, setFwResult] = useState<CompareFirmwaresResponse | null>(null);

  // 3D Virtual Print state
  const [vpLayers, setVpLayers] = useState<number>(3);
  const [vpPaMode, setVpPaMode] = useState<"recipr" | "linear" | "none">("recipr");
  const [vpCpapLookahead, setVpCpapLookahead] = useState<boolean>(true);
  const [vpLiveKlippy, setVpLiveKlippy] = useState<boolean>(false);
  const [vpShaperType, setVpShaperType] = useState<string>("smooth_flatness");
  const [vpShapeAwareC2, setVpShapeAwareC2] = useState<boolean>(true);
  const [vpChannel, setVpChannel] = useState<VirtualPrintDefectChannel>("contour_error_um");
  const [vpResult, setVpResult] = useState<VirtualPrintResponse | null>(null);

  // Time-Travel Replay Diff state
  const [ttBaselineFw, setTtBaselineFw] = useState<string>("klipper");
  const [ttCandidateFw, setTtCandidateFw] = useState<string>("kalico");
  const [ttResult, setTtResult] = useState<ReplayDiffResponse | null>(null);

  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SilBenchResponse | null>(null);
  const [copiedCmd, setCopiedCmd] = useState<boolean>(false);

  const requests = useRef(new LatestRequest()).current;
  const cfgFileInputRef = useRef<HTMLInputElement | null>(null);
  const gcodeFileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!IS_STATIC_PAGES) return;
    return subscribePagesEngineStatus((status) => {
      setIsLocalEngine(status.mode === "local");
    });
  }, []);

  const activeSpecYaml = (yamlText && yamlText.trim()) || sim.yaml_text || undefined;
  const requestKey = JSON.stringify([
    activeSpecYaml, isLocalEngine, printerCfgText, gcodeText, frameProfile,
    advanced, strict, fociBackend, monteCarloTrials, vmcuGcode, vmcuProbeKind, vmcuTimeScale,
    selectedFirmwares, fwBenchmark, fwLive, vpLayers, vpPaMode, vpCpapLookahead,
    vpLiveKlippy, vpShaperType, vpShapeAwareC2, ttBaselineFw, ttCandidateFw,
  ]);

  // Invalidate before the new machine or settings are painted. The viewport
  // store outlives this tab, so release its overlay on unmount as well.
  useLayoutEffect(() => {
    setResult(null);
    setVmcuResult(null);
    setFwResult(null);
    setVpResult(null);
    setTtResult(null);
    setLoading(false);
    setError(null);
    return () => {
      requests.clear();
      virtualPrintViewportStore.setVirtualPrint(null, false);
    };
  }, [requestKey, requests]);

  const isStaticWasm = IS_STATIC_PAGES && !isLocalEngine;
  const hasCustomOverrides =
    printerCfgText.trim().length > 0 || gcodeText.trim().length > 0;

  const scenarioStats = useMemo(() => {
    if (!result) return null;
    const total = result.scenarios.length;
    const passed = result.scenarios.filter((s) => s.status === "pass").length;
    return { passed, total };
  }, [result]);

  const plantEntries = useMemo(() => {
    if (!result?.plant) return [];
    return Object.entries(result.plant).map(([key, value]) => {
      const { label, unit } = formatMetricKey(key);
      return {
        key,
        label,
        unit,
        formatted: formatNumber(value),
      };
    });
  }, [result]);

  const advancedEntries = useMemo(() => {
    if (!result?.advanced) return [];
    return Object.entries(result.advanced).map(([key, val]) => ({
      key,
      title: humanizeId(key),
      ...getSuiteMeta(val),
    }));
  }, [result]);

  const handleCopyCli = async () => {
    try {
      await navigator.clipboard.writeText(LOCAL_SIL_CLI_CMD);
      setCopiedCmd(true);
      window.setTimeout(() => setCopiedCmd(false), 1800);
    } catch {
      setError("Clipboard unavailable — select and copy the CLI command manually.");
    }
  };

  const handleRun = async () => {
    if (isStaticWasm || loading) return;

    const controller = requests.start();
    setResult(null);

    setLoading(true);
    setError(null);

    const payload: SilBenchRequest = {
      spec_yaml: activeSpecYaml,
      advanced,
      strict,
      foci_backend: fociBackend,
    };

    if (frameProfile) {
      payload.frame_profile = frameProfile;
    }
    if (printerCfgText.trim()) {
      payload.printer_cfg_text = printerCfgText;
    }
    if (gcodeText.trim()) {
      payload.gcode_text = gcodeText;
    }
    if (advanced && Number.isFinite(monteCarloTrials) && monteCarloTrials > 0) {
      payload.monte_carlo_trials = Math.round(monteCarloTrials);
    }

    try {
      const data = await runSilBench(payload, controller.signal);
      if (!requests.current(controller)) return;
      setResult(data);
    } catch (err) {
      if (!requests.current(controller)) return;
      if (err instanceof DOMException && err.name === "AbortError") {
        setError("SIL Virtual Bench run cancelled.");
      } else {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (requests.current(controller)) setLoading(false);
    }
  };

  const handleCancel = () => {
    requests.clear();
    setLoading(false);
    setError("Run cancelled.");
  };

  const handleUploadTextFile = async (
    event: React.ChangeEvent<HTMLInputElement>,
    setter: (text: string) => void
  ) => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      const content = await file.text();
      setter(content);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to read uploaded file.");
    } finally {
      event.target.value = "";
    }
  };

  const toggleFirmwareChoice = (fwId: string) => {
    setSelectedFirmwares((prev) => {
      if (prev.includes(fwId)) {
        return prev.length > 1 ? prev.filter((x) => x !== fwId) : prev;
      }
      return [...prev, fwId];
    });
  };

  const handleRunVirtualMcu = async () => {
    if (isStaticWasm || loading) return;
    const controller = requests.start();
    setVmcuResult(null);
    setLoading(true);
    setError(null);
    try {
      const data = await runVirtualPrinterSession(
        {
          spec_yaml: activeSpecYaml,
          printer_cfg_text: printerCfgText.trim() || undefined,
          gcode_commands: vmcuGcode,
          probe_kind: vmcuProbeKind,
          time_scale: vmcuTimeScale,
        },
        controller.signal
      );
      if (!requests.current(controller)) return;
      setVmcuResult(data);
    } catch (err) {
      if (!requests.current(controller)) return;
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (requests.current(controller)) setLoading(false);
    }
  };

  const handleCompareFirmwares = async () => {
    if (isStaticWasm || loading) return;
    const controller = requests.start();
    setFwResult(null);
    setLoading(true);
    setError(null);
    try {
      const data = await compareFirmwaresSil(
        {
          spec_yaml: activeSpecYaml,
          firmwares: selectedFirmwares,
          use_live_binary: fwLive && selectedFirmwares.includes("kalico"),
          benchmark_name: fwBenchmark,
          gcode_text: gcodeText.trim() || undefined,
        },
        controller.signal
      );
      if (!requests.current(controller)) return;
      setFwResult(data);
    } catch (err) {
      if (!requests.current(controller)) return;
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (requests.current(controller)) setLoading(false);
    }
  };

  const handleRunVirtualPrint = async () => {
    if (isStaticWasm || loading) return;
    const controller = requests.start();
    setVpResult(null);
    virtualPrintViewportStore.setVirtualPrint(null, false);
    setLoading(true);
    setError(null);
    try {
      const data = await runVirtualPrint3d(
        {
          spec_yaml: activeSpecYaml,
          layers: vpLayers,
          pa_mode: vpPaMode,
          use_cpap_lookahead: vpCpapLookahead,
          use_live_klippy: vpLiveKlippy,
          shaper_type: vpShaperType,
          enable_shape_aware: vpLiveKlippy && vpShapeAwareC2,
          corner_spline_tolerance_mm: vpLiveKlippy && vpShapeAwareC2 ? 0.015 : 0.0,
          mesh_encoding: "list",
          include_mesh: true,
        },
        controller.signal
      );
      if (!requests.current(controller)) return;
      setVpResult(data);
      virtualPrintViewportStore.setChannel(vpChannel);
      virtualPrintViewportStore.setVirtualPrint(data, true);
    } catch (err) {
      if (!requests.current(controller)) return;
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (requests.current(controller)) setLoading(false);
    }
  };

  const handleRunTimeTravel = async () => {
    if (isStaticWasm || loading) return;
    const controller = requests.start();
    setTtResult(null);
    setLoading(true);
    setError(null);
    try {
      const data = await runSilReplayDiff(
        {
          spec_yaml: activeSpecYaml,
          baseline_firmware: ttBaselineFw,
          candidate_firmware: ttCandidateFw,
          benchmark_name: fwBenchmark,
          gcode_text: gcodeText.trim() || undefined,
          sample_dt_ms: 2.0,
          top_k_events: 8,
          include_timelines: true,
        },
        controller.signal
      );
      if (!requests.current(controller)) return;
      setTtResult(data);
    } catch (err) {
      if (!requests.current(controller)) return;
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (requests.current(controller)) setLoading(false);
    }
  };

  const activeSpecProfileLabel = useMemo(() => {
    const id = sim.spec?.frame?.profile;
    if (!id) return "Current printer spec";
    return `Current spec (${humanizeId(id)})`;
  }, [sim.spec?.frame?.profile]);

  return (
    <div className="sil-bench-panel">
      <div className="section-card">
        <div className="section-title">
          <span>SIL Virtual Bench</span>
          {result ? (
            <span className={`badge-pill ${result.status === "pass" ? "ok" : "bad"}`}>
              {result.status.toUpperCase()}
            </span>
          ) : (
            <span className="badge-pill">
              {gcodeText.trim() ? 14 : 13} scenarios{advanced ? " + 5 suites" : ""}
            </span>
          )}
        </div>

        <p className="sil-subtitle">
          Run real Kalico firmware, live Virtual MCU calibrations, multi-firmware A/B bake-offs,
          3D deposited-bead metrology, and millisecond time-travel debugging for{" "}
          <strong>{sim.spec.name}</strong>.
        </p>

        <div className="sil-action-row" role="tablist" aria-label="SIL Bench Modes">
          {SIL_TOOL_TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={activeTab === tab.id}
              className={`chip-btn ${activeTab === tab.id ? "active" : ""}`}
              onClick={() => {
                setActiveTab(tab.id);
                setError(null);
              }}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {isStaticWasm && (
          <div className="diag-item warn sil-static-banner" role="status">
            <div className="sil-banner-head">
              <strong className="diag-sev">Local Backend Required</strong>
            </div>
            <p className="sil-banner-text">
              Browser WASM mode cannot spawn the local Kalico host process. Start the local{" "}
              <code>printsim serve</code> backend with a local Kalico checkout, then connect
              this tab or run headless via the CLI:
            </p>
            <pre className="sil-cli-cmd">{LOCAL_SIL_CLI_CMD}</pre>
            <div className="sil-banner-actions">
              <button
                type="button"
                className="btn"
                onClick={handleCopyCli}
                title="Copy local server and SIL CLI commands"
              >
                {copiedCmd ? "Copied" : "Copy CLI Command"}
              </button>
              {onOpenRunLocal && (
                <button
                  type="button"
                  className="btn"
                  onClick={onOpenRunLocal}
                  title="Open local engine connection settings"
                >
                  Connect Local Engine…
                </button>
              )}
            </div>
          </div>
        )}

        <div className="field-row">
          <label
            htmlFor="sil-frame-profile"
            title="Optionally override the frame extrusion profile for this SIL bench run"
          >
            Frame Profile
          </label>
          <select
            id="sil-frame-profile"
            value={frameProfile}
            onChange={(e) => setFrameProfile(e.target.value)}
            disabled={loading}
          >
            {FRAME_PROFILE_OPTIONS.map((opt) => (
              <option key={opt.value || "default"} value={opt.value}>
                {opt.value === "" ? activeSpecProfileLabel : opt.label}
              </option>
            ))}
          </select>
        </div>

        <p className="sil-subtitle">
          Studio uses the server’s Kalico checkout. Set <code>KALICO_REPO</code> before starting
          <code> printsim serve</code> to choose another checkout.
        </p>

        <label
          className="checkbox-row"
          title="Also run the 5 advanced multiphysics suites (Monte Carlo tolerance, thermal-structural drift, corner dynamics, pressure advance, belt slack)"
        >
          <input
            id="sil-advanced"
            type="checkbox"
            checked={advanced}
            onChange={(e) => setAdvanced(e.target.checked)}
            disabled={loading}
          />
          <span>Run 5 advanced multiphysics suites</span>
        </label>

        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={strict}
            disabled={loading}
            onChange={(e) => setStrict(e.target.checked)}
          />
          Require all requested backends
        </label>

        {activeTab === "bench" && (
          <div className="field-row">
            <label htmlFor="sil-foci-backend">FOCI parity backend</label>
            <select
              id="sil-foci-backend"
              value={fociBackend}
              onChange={(e) => setFociBackend(e.target.value)}
              disabled={loading}
            >
              <option value="auto">Auto (report fallback)</option>
              <option value="python">Python reference</option>
              <option value="rust">Require Rust FFI</option>
            </select>
          </div>
        )}

        {advanced && (
          <div className="field-row">
            <label
              htmlFor="sil-mc-trials"
              title="Number of Monte Carlo tolerance trials for the advanced multiphysics suite"
            >
              Monte Carlo Trials
            </label>
            <input
              id="sil-mc-trials"
              type="number"
              min={5}
              max={500}
              step={5}
              value={monteCarloTrials}
              onChange={(e) => setMonteCarloTrials(Number(e.target.value) || 25)}
              disabled={loading}
            />
          </div>
        )}

        <details className="sub-accordion">
          <summary>
            <span>Config &amp; G-code Overrides</span>
            <span className={`sub-accordion-tag ${hasCustomOverrides ? "info" : ""}`}>
              {hasCustomOverrides ? "Custom" : "Optional"}
            </span>
          </summary>
          <div className="sub-accordion-body">
            <div className="sil-action-row">
              <input
                ref={cfgFileInputRef}
                type="file"
                accept=".cfg,.conf,.txt"
                hidden
                onChange={(e) => handleUploadTextFile(e, setPrinterCfgText)}
              />
              <button
                type="button"
                className="btn"
                onClick={() => cfgFileInputRef.current?.click()}
                disabled={loading}
                title="Load a Klipper/Kalico printer.cfg file from disk"
              >
                Upload printer.cfg…
              </button>
              <input
                ref={gcodeFileInputRef}
                type="file"
                accept=".gcode,.gco,.g,.txt"
                hidden
                onChange={(e) => handleUploadTextFile(e, setGcodeText)}
              />
              <button
                type="button"
                className="btn"
                onClick={() => gcodeFileInputRef.current?.click()}
                disabled={loading}
                title="Load a sliced .gcode file from disk"
              >
                Upload .gcode…
              </button>
            </div>

            <div className="field-row">
              <label
                htmlFor="sil-printer-cfg"
                title="Optional Klipper/Kalico printer.cfg text to override the generated virtual bench config"
              >
                printer.cfg Override
              </label>
              <textarea
                id="sil-printer-cfg"
                className="sil-code-textarea"
                rows={5}
                value={printerCfgText}
                onChange={(e) => setPrinterCfgText(e.target.value)}
                placeholder="[printer]&#10;max_velocity: 500&#10;max_accel: 12000"
                disabled={loading}
              />
            </div>

            <div className="field-row">
              <label
                htmlFor="sil-gcode-text"
                title="Optional custom G-code program to execute on virtual Kalico"
              >
                G-code Override
              </label>
              <textarea
                id="sil-gcode-text"
                className="sil-code-textarea"
                rows={5}
                value={gcodeText}
                onChange={(e) => setGcodeText(e.target.value)}
                placeholder="G28&#10;G1 X150 Y150 F18000"
                disabled={loading}
              />
            </div>

            {hasCustomOverrides && (
              <button
                type="button"
                className="btn sil-clear-overrides-btn"
                onClick={() => {
                  setPrinterCfgText("");
                  setGcodeText("");
                }}
                disabled={loading}
              >
                Clear Overrides
              </button>
            )}
          </div>
        </details>

        {activeTab === "bench" && (
          <div className="sil-action-row">
            <button
              type="button"
              className="btn primary sil-run-btn"
              onClick={handleRun}
              disabled={isStaticWasm || loading}
              title={
                isStaticWasm
                  ? "Requires local printsim serve backend with a local Kalico checkout"
                  : "Execute Kalico SIL/FIL virtual bench via POST /api/sil/run"
              }
            >
              {loading ? "Running SIL Bench…" : "Run SIL Bench"}
            </button>

            {loading && (
              <button
                type="button"
                className="btn"
                onClick={handleCancel}
                title="Abort the running SIL bench request"
              >
                Cancel
              </button>
            )}

            {!loading && result && (
              <button
                type="button"
                className="btn"
                onClick={() => {
                  setResult(null);
                  setError(null);
                }}
                title="Clear SIL bench results"
              >
                Clear
              </button>
            )}
          </div>
        )}

        {activeTab === "virtual_mcu" && (
          <div className="sub-block">
            <div className="sub-block-title">Live Virtual MCU Calibration</div>
            <p className="sil-subtitle">
              Leave the configuration blank for a virtual printer. For a custom configuration,
              inline includes, remove SAVE_CONFIG and use <code>{"{serial}"}</code> for the main MCU
              and <code>{"{serial_tool}"}</code> for an MCU named tool.
            </p>
            <div className="field-row">
              <label htmlFor="sil-vmcu-probe">Probe Type</label>
              <select
                id="sil-vmcu-probe"
                value={vmcuProbeKind}
                onChange={(e) => setVmcuProbeKind(e.target.value)}
                disabled={loading}
              >
                <option value="probe_tap">Voron Tap (Nozzle)</option>
                <option value="probe_beacon">Beacon</option>
              </select>
            </div>
            <div className="field-row">
              <label htmlFor="sil-vmcu-scale">Clock Time Scale</label>
              <input
                id="sil-vmcu-scale"
                type="number"
                min={0.5}
                max={10}
                step={0.5}
                value={vmcuTimeScale}
                onChange={(e) => setVmcuTimeScale(Number(e.target.value) || 2.0)}
                disabled={loading}
              />
            </div>
            <div className="field-row">
              <label htmlFor="sil-vmcu-gcode">Calibration G-code</label>
              <textarea
                id="sil-vmcu-gcode"
                className="sil-code-textarea"
                rows={4}
                value={vmcuGcode}
                onChange={(e) => setVmcuGcode(e.target.value)}
                disabled={loading}
              />
            </div>
            <div className="sil-action-row">
              <button
                type="button"
                className="btn primary sil-run-btn"
                onClick={handleRunVirtualMcu}
                disabled={isStaticWasm || loading}
              >
                {loading ? "Booting Virtual MCU…" : "Run Live Calibration"}
              </button>
              {loading && (
                <button type="button" className="btn" onClick={handleCancel}>
                  Cancel
                </button>
              )}
            </div>
          </div>
        )}

        {activeTab === "compare_fw" && (
          <div className="sub-block">
            <div className="sub-block-title">Multi-Firmware A/B Bake-Off</div>
            <div className="sil-action-row" role="group" aria-label="Select firmwares">
              {FIRMWARE_CHOICES.map((fw) => (
                <button
                  key={fw.id}
                  type="button"
                  className={`chip-btn ${selectedFirmwares.includes(fw.id) ? "active" : ""}`}
                  onClick={() => toggleFirmwareChoice(fw.id)}
                  disabled={loading}
                >
                  {fw.label}
                </button>
              ))}
            </div>
            {selectedFirmwares.includes("kalico") && (
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={fwLive}
                  disabled={loading}
                  onChange={(e) => setFwLive(e.target.checked)}
                />
                Require live Kalico batch
              </label>
            )}
            <div className="field-row">
              <label htmlFor="sil-fw-benchmark">Canonical Benchmark</label>
              <select
                id="sil-fw-benchmark"
                value={fwBenchmark}
                onChange={(e) => setFwBenchmark(e.target.value)}
                disabled={loading}
              >
                {BENCHMARK_CHOICES.map((b) => (
                  <option key={b.id} value={b.id}>
                    {b.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="sil-action-row">
              <button
                type="button"
                className="btn primary sil-run-btn"
                onClick={handleCompareFirmwares}
                disabled={isStaticWasm || loading}
              >
                {loading ? "Comparing Firmwares…" : "Run Firmware A/B"}
              </button>
              {loading && (
                <button type="button" className="btn" onClick={handleCancel}>
                  Cancel
                </button>
              )}
            </div>
          </div>
        )}

        {activeTab === "virtual_print" && (
          <div className="sub-block">
            <div className="sub-block-title">3D Deposited-Bead Virtual Print</div>
            <div className="field-row">
              <label htmlFor="sil-vp-layers">Layers</label>
              <input
                id="sil-vp-layers"
                type="number"
                min={1}
                max={12}
                value={vpLayers}
                onChange={(e) => setVpLayers(Number(e.target.value) || 3)}
                disabled={loading}
              />
            </div>
            <div className="field-row">
              <label htmlFor="sil-vp-pa">Pressure Advance Model</label>
              <select
                id="sil-vp-pa"
                value={vpPaMode}
                onChange={(e) => setVpPaMode(e.target.value as "recipr" | "linear" | "none")}
                disabled={loading}
              >
                <option value="recipr">Reciprocal Nonlinear PA</option>
                <option value="linear">Linear PA</option>
                <option value="none">PA Disabled</option>
              </select>
            </div>
            <div className="field-row">
              <label htmlFor="sil-vp-channel">3D Viewport Defect Channel</label>
              <select
                id="sil-vp-channel"
                value={vpChannel}
                onChange={(e) => {
                  const ch = e.target.value as VirtualPrintDefectChannel;
                  setVpChannel(ch);
                  virtualPrintViewportStore.setChannel(ch);
                }}
              >
                {VIRTUAL_PRINT_CHANNELS.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.label} ({c.unit})
                  </option>
                ))}
              </select>
            </div>
            <label className="checkbox-row">
              <input
                id="sil-vp-cpap"
                type="checkbox"
                checked={vpCpapLookahead}
                onChange={(e) => setVpCpapLookahead(e.target.checked)}
                disabled={loading}
              />
              <span>Enable CPAP pre-spool lookahead</span>
            </label>
            <label className="checkbox-row">
              <input
                id="sil-vp-live-klippy"
                type="checkbox"
                checked={vpLiveKlippy}
                onChange={(e) => setVpLiveKlippy(e.target.checked)}
                disabled={loading}
              />
              <span>Run Live Kalico Firmware (klippy.py step stream)</span>
            </label>
            {vpLiveKlippy && (
              <>
                <div className="field-row">
                  <label htmlFor="sil-vp-shaper">Kalico Input Shaper</label>
                  <select
                    id="sil-vp-shaper"
                    value={vpShaperType}
                    onChange={(e) => setVpShaperType(e.target.value)}
                    disabled={loading}
                  >
                    <option value="smooth_flatness">smooth_flatness (Inverse-Model)</option>
                    <option value="smooth_mzv">smooth_mzv</option>
                    <option value="mzv">mzv (Stock)</option>
                  </select>
                </div>
                <label className="checkbox-row">
                  <input
                    id="sil-vp-shape-aware"
                    type="checkbox"
                    checked={vpShapeAwareC2}
                    onChange={(e) => setVpShapeAwareC2(e.target.checked)}
                    disabled={loading}
                  />
                  <span>Enable State+Shape &amp; C² Corner Spline (0.015 mm)</span>
                </label>
              </>
            )}
            <div className="sil-action-row">
              <button
                type="button"
                className="btn primary sil-run-btn"
                onClick={handleRunVirtualPrint}
                disabled={isStaticWasm || loading}
              >
                {loading ? "Sweeping 3D Beads…" : "Run 3D Virtual Print"}
              </button>
              {vpResult && (
                <button
                  type="button"
                  className="btn"
                  onClick={() => {
                    setVpResult(null);
                    virtualPrintViewportStore.setVirtualPrint(null, false);
                  }}
                >
                  Clear 3D
                </button>
              )}
            </div>
          </div>
        )}

        {activeTab === "time_travel" && (
          <div className="sub-block">
            <div className="sub-block-title">Millisecond Replay &amp; A/B Diff</div>
            <div className="field-row">
              <label htmlFor="sil-tt-base">Baseline Firmware</label>
              <select
                id="sil-tt-base"
                value={ttBaselineFw}
                onChange={(e) => setTtBaselineFw(e.target.value)}
                disabled={loading}
              >
                {FIRMWARE_CHOICES.map((fw) => (
                  <option key={fw.id} value={fw.id}>
                    {fw.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="field-row">
              <label htmlFor="sil-tt-cand">Candidate Firmware</label>
              <select
                id="sil-tt-cand"
                value={ttCandidateFw}
                onChange={(e) => setTtCandidateFw(e.target.value)}
                disabled={loading}
              >
                {FIRMWARE_CHOICES.map((fw) => (
                  <option key={fw.id} value={fw.id}>
                    {fw.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="sil-action-row">
              <button
                type="button"
                className="btn primary sil-run-btn"
                onClick={handleRunTimeTravel}
                disabled={isStaticWasm || loading}
              >
                {loading ? "Recording Replay Diff…" : "Generate Time-Travel Diff"}
              </button>
              {loading && (
                <button type="button" className="btn" onClick={handleCancel}>
                  Cancel
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      {error && (
        <div className="diag-item bad" role="alert">
          <strong className="diag-sev">Error:</strong> {error}
        </div>
      )}

      {activeTab === "virtual_mcu" && vmcuResult && (
        <div className="section-card">
          <div className="section-title">
            <span>Virtual MCU Calibration Result</span>
            <span className={`badge-pill ${vmcuResult.passed ? "ok" : "bad"}`}>
              {vmcuResult.passed ? "READY" : "FAULT"}
            </span>
          </div>
          <div className="sil-metrics-list">
            <div className="sil-metric-row">
              <span className="sil-metric-label">Probe Model</span>
              <span className="sil-metric-val">{humanizeId(vmcuResult.probe_kind)}</span>
            </div>
            <div className="sil-metric-row">
              <span className="sil-metric-label">MCU Clock</span>
              <span className="sil-metric-val">
                {(vmcuResult.mcu.clock_freq_hz / 1e6).toFixed(0)} MHz
              </span>
            </div>
            <div className="sil-metric-row">
              <span className="sil-metric-label">Protocol NAKs</span>
              <span className="sil-metric-val">{vmcuResult.mcu.naks_sent}</span>
            </div>
          </div>
          {vmcuResult.gcode_output.length > 0 && (
            <pre className="sil-cli-cmd" aria-label="Virtual MCU console output">
              {vmcuResult.gcode_output.join("\n")}
            </pre>
          )}
        </div>
      )}

      {activeTab === "compare_fw" && fwResult && (
        <div className="section-card">
          <div className="section-title">
            <span>Multi-Firmware A/B Scorecard</span>
            <span className="badge-pill">{fwResult.entries.length} firmwares</span>
          </div>
          <div className="sil-metrics-list">
            {fwResult.entries.map((entry) => (
              <div key={entry.adapter_name} className="sil-metric-row">
                <span className="sil-metric-label">
                  {entry.adapter_name} ({entry.shaper_applied}) · {humanizeId(entry.execution_mode)}
                  {entry.planner?.kalico_repo && <div>{entry.planner.kalico_repo}</div>}
                  {entry.planner?.max_jerk_mm_s3 != null && (
                    <div>Jerk {entry.planner.max_jerk_mm_s3} mm/s³ · Spline {entry.planner.corner_spline_tolerance_mm} mm</div>
                  )}
                </span>
                <span className="sil-metric-val">
                  {entry.rms_xy_err_um.toFixed(1)} µm · {entry.duration_s.toFixed(2)} s
                </span>
              </div>
            ))}
          </div>
          {fwResult.pairwise_deltas.length > 0 && (
            <div className="sub-block">
              <div className="sub-block-title">
                Pairwise Deltas vs {fwResult.baseline_name}
              </div>
              <div className="sil-metrics-list">
                {fwResult.pairwise_deltas.map((d) => (
                  <div key={d.candidate_name} className="sil-metric-row">
                    <span className="sil-metric-label">{d.candidate_name}</span>
                    <span
                      className={`badge-pill ${
                        d.pareto_verdict === "pareto_dominant"
                          ? "ok"
                          : d.pareto_verdict.includes("regressed") ||
                              d.pareto_verdict === "pareto_dominated"
                            ? "bad"
                            : "warn"
                      }`}
                    >
                      {d.delta_rms_xy_err_um >= 0 ? "+" : ""}
                      {d.delta_rms_xy_err_um.toFixed(1)} µm · {humanizeId(d.pareto_verdict)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {activeTab === "virtual_print" && vpResult && (
        <div className="section-card">
          <div className="section-title">
            <span>Virtual Print Metrology</span>
            <span className={`badge-pill ${vpResult.scorecard.passed ? "ok" : "bad"}`}>
              {vpResult.scorecard.passed ? "PASS" : "FAIL"}
            </span>
          </div>
          <div className="kpi-grid-3">
            <div className="kpi-box">
              <span className="kpi-label">
                OD Error <span className="heading-unit">(µm)</span>
              </span>
              <span className="kpi-value">
                {vpResult.scorecard.od_error_um.toFixed(1)}
              </span>
            </div>
            <div className="kpi-box">
              <span className="kpi-label">
                ID Hole Err <span className="heading-unit">(µm)</span>
              </span>
              <span className="kpi-value">
                {vpResult.scorecard.id_hole_error_um.toFixed(1)}
              </span>
            </div>
            <div className="kpi-box">
              <span className="kpi-label">
                Corner Round <span className="heading-unit">(µm)</span>
              </span>
              <span className="kpi-value">
                {vpResult.scorecard.corner_rounding_um.toFixed(1)}
              </span>
            </div>
            <div className="kpi-box">
              <span className="kpi-label">
                Ringing Decay <span className="heading-unit">(mm)</span>
              </span>
              <span className="kpi-value">
                {(vpResult.scorecard.ringing_decay_distance_mm ?? 0).toFixed(2)}
              </span>
            </div>
            <div className="kpi-box">
              <span className="kpi-label">
                VFA Peak <span className="heading-unit">(µm)</span>
              </span>
              <span className="kpi-value">
                {(vpResult.scorecard.vfa_peak_um ?? 0).toFixed(1)}
              </span>
            </div>
            <div className="kpi-box">
              <span className="kpi-label">
                Overhang Droop <span className="heading-unit">(µm)</span>
              </span>
              <span className="kpi-value">
                {(vpResult.scorecard.overhang_droop_max_um ?? 0).toFixed(1)}
              </span>
            </div>
          </div>
          <div className="sil-metrics-list">
            <div className="sil-metric-row">
              <span className="sil-metric-label">Z-Seam Scar</span>
              <span className="sil-metric-val">
                {(vpResult.scorecard.z_seam_scar_height_um ?? 0).toFixed(1)} µm
              </span>
            </div>
            <div className="sil-metric-row">
              <span className="sil-metric-label">Retraction Ooze</span>
              <span className="sil-metric-val">
                {(vpResult.scorecard.retraction_ooze_volume_mm3 ?? 0).toFixed(3)} mm³
              </span>
            </div>
            <div className="sil-metric-row">
              <span className="sil-metric-label">Bead Width P95 Error</span>
              <span className="sil-metric-val">
                {(vpResult.scorecard.bead_width_err_p95_pct ?? 0).toFixed(2)} %
              </span>
            </div>
          </div>
        </div>
      )}

      {activeTab === "time_travel" && ttResult && (
        <SilTimeTravelDebugger data={ttResult} />
      )}

      {activeTab === "bench" && result && (
        <>
          <div className="section-card">
            <div className="section-title">
              <span>Bench Summary</span>
              <span className={`badge-pill ${result.status === "pass" ? "ok" : "bad"}`}>
                {scenarioStats
                  ? `${scenarioStats.passed}/${scenarioStats.total} Passed`
                  : result.passed
                    ? "PASS"
                    : "FAIL"}
              </span>
            </div>

            {Object.entries(result.coverage).map(([key, item]) => item.reason && (
              <div key={key} className="diag-item bad">{humanizeId(key)} · {item.reason}</div>
            ))}
            <div className="sil-meta-rows">
              <div className="sil-meta-row">
                <span className="sil-meta-label">Printer</span>
                <span className="sil-meta-val" title={result.printer_name}>
                  {result.printer_name}
                </span>
              </div>
              <div className="sil-meta-row">
                <span className="sil-meta-label">Kalico Repo</span>
                <span className="sil-meta-val sil-mono" title={result.kalico_repo}>
                  {result.kalico_repo}
                </span>
              </div>
            </div>

            {plantEntries.length > 0 && (
              <div className="sub-block">
                <div className="sub-block-title">Multiphysics Plant Parameters</div>
                <div className="kpi-grid">
                  {plantEntries.map((item) => (
                    <div key={item.key} className="kpi-box">
                      <span className="kpi-label" title={item.key}>
                        {item.label}
                        {item.unit && (
                          <span className="heading-unit"> ({item.unit})</span>
                        )}
                      </span>
                      <span className="kpi-value">{item.formatted}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="section-card">
            <div className="section-title">
              <span>Core SIL Scenarios</span>
              {scenarioStats && (
                <span
                  className={`badge-pill ${
                    scenarioStats.passed === scenarioStats.total ? "ok" : "bad"
                  }`}
                >
                  {scenarioStats.passed}/{scenarioStats.total}
                </span>
              )}
            </div>

            <div className="sil-scenario-list">
              {result.scenarios.map((scenario: SilScenarioResult, idx: number) => {
                const metricRows = renderMetricEntries(scenario.metrics ?? {});
                return (
                  <details
                    key={`${scenario.name}-${idx}`}
                    className="sil-scenario-item"
                    open={scenario.status !== "pass"}
                  >
                    <summary className="sil-scenario-summary">
                      <div className="sil-scenario-head">
                        <span className="sil-scenario-name">
                          {humanizeId(scenario.name)}
                        </span>
                        <span
                          className={`badge-pill ${scenario.status === "pass" ? "ok" : "bad"}`}
                        >
                          {humanizeId(scenario.status)}
                        </span>
                      </div>
                      {scenario.summary && (
                        <div className="sil-scenario-desc">
                          {scenario.backend} · {prettifySolverText(scenario.summary)}
                        </div>
                      )}
                    </summary>

                    {metricRows.length > 0 && (
                      <div className="sil-metrics-list">
                        {metricRows.map((row) => (
                          <div key={row.key} className="sil-metric-row">
                            <span className="sil-metric-label">{row.label}</span>
                            <span className="sil-metric-val">{row.value}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </details>
                );
              })}
            </div>
          </div>

          {advancedEntries.length > 0 && (
            <div className="section-card">
              <div className="section-title">
                <span>Advanced Multiphysics Suites</span>
                <span className="badge-pill">{advancedEntries.length} suites</span>
              </div>

              {advancedEntries.map((suite) => {
                const metricRows = renderMetricEntries(suite.metrics);
                return (
                  <details
                    key={suite.key}
                    className="sub-accordion"
                    open={suite.passed === false}
                  >
                    <summary>
                      <span>{suite.title}</span>
                      {suite.passed !== null ? (
                        <span
                          className={`sub-accordion-tag ${
                            suite.passed ? "ok" : "bad"
                          }`}
                        >
                          {suite.passed ? "Pass" : "Fail"}
                        </span>
                      ) : (
                        <span className="sub-accordion-tag">
                          {metricRows.length} metrics
                        </span>
                      )}
                    </summary>
                    <div className="sub-accordion-body">
                      {suite.summary && (
                        <p className="sil-suite-summary">{suite.summary}</p>
                      )}
                      {metricRows.length > 0 && (
                        <div className="sil-metrics-list">
                          {metricRows.map((row) => (
                            <div key={row.key} className="sil-metric-row">
                              <span className="sil-metric-label">{row.label}</span>
                              <span className="sil-metric-val">{row.value}</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </details>
                );
              })}
            </div>
          )}
        </>
      )}
    </div>
  );
};

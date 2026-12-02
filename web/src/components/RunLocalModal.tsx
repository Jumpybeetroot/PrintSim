import React, { useEffect, useRef, useState } from "react";
import {
  connectLocalEngine,
  disconnectLocalEngine,
  LocalConnectResult,
  PagesEngineStatus,
} from "../utils/pagesApiBridge";

interface Props {
  open: boolean;
  onClose: () => void;
  engineStatus: PagesEngineStatus;
  localUrlInput: string;
  onLocalUrlInputChange: (val: string) => void;
}

const FULL_INSTALL_CMD = `git clone https://github.com/Jumpybeetroot/PrintSim.git
cd PrintSim
uv sync --extra all
uv run printsim serve --port 8000`;

const CORE_INSTALL_CMD = `git clone https://github.com/Jumpybeetroot/PrintSim.git
cd PrintSim
uv sync
uv run printsim serve --port 8000`;

export const RunLocalModal: React.FC<Props> = ({
  open,
  onClose,
  engineStatus,
  localUrlInput,
  onLocalUrlInputChange,
}) => {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const [installFlavor, setInstallFlavor] = useState<"full" | "core">("full");
  const [copied, setCopied] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [statusMsg, setStatusMsg] = useState<{ kind: "info" | "error"; text: string } | null>(null);

  useEffect(() => {
    if (!open) return;
    setStatusMsg(null);
    closeBtnRef.current?.focus();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const activeCmd = installFlavor === "full" ? FULL_INSTALL_CMD : CORE_INSTALL_CMD;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeCmd);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setStatusMsg({ kind: "error", text: "Clipboard unavailable — select and copy the commands above." });
    }
  };

  const handleConnect = async () => {
    setConnecting(true);
    setStatusMsg(null);
    const res: LocalConnectResult = await connectLocalEngine(localUrlInput);
    setConnecting(false);
    if (res.ok) {
      setStatusMsg({
        kind: "info",
        text: `Connected to PrintSim${res.version ? ` v${res.version}` : ""} at ${res.url}`,
      });
    } else {
      setStatusMsg({
        kind: "error",
        text: res.error || "Could not reach local PrintSim server. Is `printsim serve` running?",
      });
    }
  };

  return (
    <div
      className="confidence-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="run-local-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="run-local-modal-title"
      >
        <div className="run-local-header">
          <div>
            <div className="run-local-title-row">
              <h2 id="run-local-modal-title" className="run-local-title">
                Install &amp; Run PrintSim Locally
              </h2>
              <span className={`badge-pill ${engineStatus.mode === "local" ? "ok" : "info"}`}>
                {engineStatus.mode === "local" ? "Connected to Local Engine" : "Browser WASM Active"}
              </span>
            </div>
            <p className="run-local-subtitle">
              The hosted Studio runs PrintSim&apos;s Python solver in WebAssembly with zero setup.
              Install locally to unlock native speed, CAD/Tet10 extras, CLI batch sweeps, and AI agent tools —
              and optionally connect this web tab directly to your local server.
            </p>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="pareto-close-btn"
            onClick={onClose}
            aria-label="Close install locally dialog"
            title="Close (Esc)"
          >
            ×
          </button>
        </div>

        <div className="run-local-body">
          <div className="run-local-compare">
            <div className="run-local-col">
              <h3 className="run-local-col-title">Included in Browser (Zero Install)</h3>
              <ul className="run-local-list">
                <li>12-DOF 3D frame, panel &amp; modal FEA with Klipper / Kalico input shapers</li>
                <li>All 177 CAD-baked Monolith variants &amp; toolhead superelements on demand</li>
                <li>CoreXY time-domain Belt Drive Sim (Fast Preview &amp; Full)</li>
                <li>ADXL345 CSV overlay &amp; auto-fit, VFA &amp; ringing previews</li>
                <li>Hex8 Solid Part FEA, 3D SIMP topology optimization &amp; offline STL / DXF / BOM CSV exports</li>
              </ul>
            </div>
            <div className="run-local-col run-local-col-highlight">
              <h3 className="run-local-col-title">Unlocked by Running Locally</h3>
              <ul className="run-local-list">
                <li>
                  <strong>3–5× faster native solver</strong> — multi-core BLAS/LAPACK with no browser RAM cap
                </li>
                <li>
                  <strong>Curved Tet10 Continuum FEA</strong> (<code>gmsh</code> + <code>scikit-fem</code>) on brackets &amp; uploaded <code>.step</code> CAD
                </li>
                <li>
                  <strong>OpenCASCADE B-Rep STEP export</strong> (<code>build123d</code>) for full assemblies &amp; brackets
                </li>
                <li>
                  <strong>Native <code>pymoo</code> NSGA-II Pareto &amp; CLI tools</strong> — parallel <code>printsim sweep</code>, <code>diagnose</code>, <code>cad bake</code> &amp; <code>shaper-benchmark</code>
                </li>
                <li>
                  <strong>25-tool AI Agent MCP Server &amp; Live Studio Bridge</strong> for Claude Desktop, Cursor, Antigravity &amp; Gemini CLI
                </li>
              </ul>
            </div>
          </div>

          <div className="run-local-section">
            <div className="run-local-section-head">
              <h3 className="run-local-col-title">Quick Install &amp; Start</h3>
              <div className="run-local-flavor-tabs" role="tablist" aria-label="Install flavor">
                <button
                  type="button"
                  role="tab"
                  aria-selected={installFlavor === "full"}
                  className={`btn ${installFlavor === "full" ? "primary" : ""}`}
                  onClick={() => setInstallFlavor("full")}
                >
                  Full (with Tet10 + STEP)
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={installFlavor === "core"}
                  className={`btn ${installFlavor === "core" ? "primary" : ""}`}
                  onClick={() => setInstallFlavor("core")}
                >
                  Core Only (Faster Setup)
                </button>
              </div>
            </div>
            <div className="run-local-code-wrap">
              <pre className="run-local-code">
                <code>{activeCmd}</code>
              </pre>
              <button
                type="button"
                className="btn run-local-copy-btn"
                onClick={handleCopy}
                aria-label="Copy install commands"
              >
                {copied ? "Copied ✓" : "Copy"}
              </button>
            </div>
            <div className="hint-line">
              Requires Python 3.11+ and{" "}
              <a
                href="https://docs.astral.sh/uv/getting-started/installation/"
                target="_blank"
                rel="noopener noreferrer"
              >
                uv
              </a>
              . Once running, open <code>http://127.0.0.1:8000</code> directly — or connect this
              GitHub Pages tab below.
            </div>
          </div>

          <div className="run-local-section">
            <h3 className="run-local-col-title">Connect This Browser Tab to Your Local Server</h3>
            <div className="run-local-connect-row">
              <input
                id="run-local-url-input"
                type="url"
                aria-label="Local PrintSim server URL"
                value={localUrlInput}
                disabled={connecting || engineStatus.mode === "local"}
                placeholder="http://127.0.0.1:8000"
                onChange={(e) => onLocalUrlInputChange(e.target.value)}
              />
              {engineStatus.mode === "local" ? (
                <button
                  type="button"
                  className="btn"
                  onClick={() => {
                    disconnectLocalEngine();
                    setStatusMsg({ kind: "info", text: "Disconnected. Switched back to Browser WASM." });
                  }}
                >
                  Disconnect (Use WASM)
                </button>
              ) : (
                <button
                  type="button"
                  className="btn primary"
                  disabled={connecting}
                  onClick={handleConnect}
                >
                  {connecting ? "Connecting…" : "Connect"}
                </button>
              )}
            </div>
            {statusMsg && (
              <div
                className={`hint-line ${statusMsg.kind === "error" ? "danger" : ""}`}
                role="status"
              >
                {statusMsg.text}
              </div>
            )}
          </div>
        </div>

        <div className="run-local-footer">
          <div className="run-local-links">
            <a
              href="https://github.com/Jumpybeetroot/PrintSim#quickstart"
              target="_blank"
              rel="noopener noreferrer"
              className="btn"
            >
              GitHub Install Docs ↗
            </a>
            <a
              href="https://github.com/Jumpybeetroot/PrintSim/blob/main/docs/AI_AGENT_INTEGRATION.md"
              target="_blank"
              rel="noopener noreferrer"
              className="btn"
            >
              AI Agent / MCP Setup ↗
            </a>
          </div>
          <button type="button" className="btn" onClick={onClose}>
            Done
          </button>
        </div>
      </div>
    </div>
  );
};

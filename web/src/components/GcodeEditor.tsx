import React, { useEffect, useRef, useState } from "react";
import { GCODE_FILE_TYPES, practiceGcode, readGcodeFile } from "../utils/gcodeInput";
import { MAX_GCODE_CHARS } from "../utils/studioStorage";

interface Props {
  text: string;
  onChange: (text: string) => void;
  onRun?: () => void;
  loading: boolean;
}

interface Source {
  label: string;
  text: string;
}

export function GcodeEditor({ text, onChange, onRun, loading }: Props) {
  const [pending, setPending] = useState<Source | null>(null);
  const [loaded, setLoaded] = useState<Source | null>(null);
  const [error, setError] = useState("");
  const [reading, setReading] = useState(false);
  const request = useRef(0);
  const changed = Boolean(text.trim());
  const source = !changed ? "Built-in cube" : text === practiceGcode ? "Practice rectangle"
    : loaded?.text === text ? loaded.label : "Custom G-code";

  // Changing tabs or restoring another build must cancel an outstanding file read.
  useEffect(() => {
    setReading(false);
    setPending(null);
    setError("");
    return () => { request.current++; };
  }, [text]);

  function accept(next: Source) {
    setPending(null);
    setLoaded(next);
    onChange(next.text);
  }

  function offer(next: Source) {
    setError("");
    if (changed && next.text !== text) setPending(next);
    else accept(next);
  }

  async function openFile(file: File) {
    const id = ++request.current;
    setReading(true);
    setError("");
    try {
      const value = await readGcodeFile(file);
      if (request.current === id) offer({ label: file.name, text: value });
    } catch (err) {
      if (request.current === id) setError(err instanceof Error ? err.message : "Could not read G-code.");
    } finally {
      if (request.current === id) setReading(false);
    }
  }

  return (
    <section className="section-card gcode-editor" aria-label="Print simulation">
      <div className="section-title">
        <span>Print simulation</span>
        {onRun && (
          <button type="button" className="btn primary" disabled={loading || reading || Boolean(pending)}
            onClick={onRun} title="Simulate the current path and open the Print view">
            {loading ? "Solving…" : "Run Print Sim"}
          </button>
        )}
      </div>
      <p id="gcode-help">Open a plain-text file up to 8 MiB or paste slicer output below. Leave the editor blank for the built-in cube.</p>
      <div className="gcode-actions">
        <label className="btn">
          {reading ? "Reading…" : "Open file"}
          <input className="sr-only" type="file" accept={GCODE_FILE_TYPES} aria-label="Open file with G-code"
            disabled={reading || Boolean(pending)}
            onChange={(event) => {
              const file = event.currentTarget.files?.[0];
              event.currentTarget.value = "";
              if (file) void openFile(file);
            }} />
        </label>
        <button type="button" className="btn" disabled={reading || Boolean(pending) || text === practiceGcode}
          title="Load a two-layer rectangle to compare acceleration at the same print speed"
          onClick={() => offer({ label: "Practice rectangle", text: practiceGcode })}>Try example</button>
        {changed && (
          <button type="button" className="btn" disabled={reading || Boolean(pending)}
            onClick={() => offer({ label: "the built-in cube", text: "" })}>Use cube</button>
        )}
      </div>
      {pending && (
        <div className="gcode-actions">
          <p role="alert">Replace the editor contents with {pending.label}?</p>
          <button type="button" className="btn primary" onClick={() => accept(pending)}>Replace</button>
          <button type="button" className="btn" onClick={() => setPending(null)}>Cancel</button>
        </div>
      )}
      {error && <p role="alert">{error}</p>}
      <p role="status"><strong>{source}</strong>{changed && ` · ${text.length.toLocaleString()} characters`}</p>
      {text === practiceGcode && <p>Both layers use 120 mm/s. Acceleration rises from 3,000 to 7,500 mm/s². Use Dimensions to compare the corners.</p>}
      {text.length > MAX_GCODE_CHARS && (
        <p role="alert">Keep this file separately. Saved builds and settings omit G-code over {MAX_GCODE_CHARS.toLocaleString()} characters.</p>
      )}
      <textarea id="dp-gcode" aria-label="G-code input" aria-describedby="gcode-help" className="code-editor"
        placeholder="; Paste G-code here (G0/G1 moves)..." value={text} spellCheck={false} wrap="off"
        readOnly={reading || Boolean(pending)}
        onChange={(event) => { setLoaded(null); onChange(event.target.value); }} />
    </section>
  );
}

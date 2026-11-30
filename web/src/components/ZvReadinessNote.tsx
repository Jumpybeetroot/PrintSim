import React from "react";
import { ZvReadiness, ZvReadinessStatus } from "../types";
import { prettifyUnits } from "../utils/displayText";

const STATUS_TEXT: Record<ZvReadinessStatus, string> = {
  ready: "ZV-ready",
  close: "Close to ZV",
  not_ready: "Not ZV-ready",
  no_signal: "No signal",
};

/** Green when ZV is usable, amber when one fix may get there; otherwise neutral (MZV is fine). */
const STATUS_CLASS: Record<ZvReadinessStatus, string> = {
  ready: "ok",
  close: "warn",
  not_ready: "",
  no_signal: "",
};

const STATUS_PREFIX = /^(ZV-ready|Close to ZV|Not ZV-ready):\s*/;
const CFG_LINE = /(shaper_(?:type|freq)(?:_[xyz])?: [A-Za-z0-9_.]*[A-Za-z0-9_])/g;

/** Firmware note with its printer.cfg lines (`shaper_type_x: zv`) set as code. */
function renderFirmwareNote(text: string): React.ReactNode {
  return prettifyUnits(text)
    .split(CFG_LINE)
    .map((part, idx) => (idx % 2 === 1 ? <code key={idx}>{part}</code> : part));
}

interface Props {
  readiness: ZvReadiness;
  /** Heading, e.g. "X axis: ZV readiness". */
  heading: string;
  /** How many actions to show, most important first. */
  maxActions?: number;
}

/** One axis's ZV readiness: status, what costs ZV, what to try, and what the firmware does with it. */
export const ZvReadinessNote: React.FC<Props> = ({ readiness, heading, maxActions = 2 }) => {
  const status = readiness.status in STATUS_TEXT ? readiness.status : "no_signal";
  // The pill already says the status, so drop it from the start of the summary.
  const summary = prettifyUnits(readiness.summary ?? "").replace(STATUS_PREFIX, "");
  const actions = (readiness.actions ?? []).slice(0, Math.max(0, maxActions));
  const statusCls = STATUS_CLASS[status];

  return (
    <div className={`zv-ready-note ${statusCls}`} role="note" aria-label={heading}>
      <div className="zv-ready-head">
        <span>{heading}</span>
        <span className={`badge-pill ${statusCls}`}>{STATUS_TEXT[status]}</span>
      </div>
      {summary && <div className="zv-ready-summary">{summary}</div>}
      {actions.map((action, idx) => {
        const cause = prettifyUnits(action.cause ?? "");
        // The summary usually opens with the first cause; say it once.
        const showCause = cause !== "" && !summary.includes(cause);
        return (
          <div className="zv-ready-action" key={`${action.target}-${action.freq_hz ?? idx}`}>
            {showCause && <div>{cause}</div>}
            <div>
              <strong>Try:</strong> {prettifyUnits(action.try ?? "")}
            </div>
          </div>
        );
      })}
      {readiness.firmware_note && (
        <div className="zv-ready-firmware">{renderFirmwareNote(readiness.firmware_note)}</div>
      )}
    </div>
  );
};

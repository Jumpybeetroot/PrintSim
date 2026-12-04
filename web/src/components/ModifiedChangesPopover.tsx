import React, { useEffect, useRef, useState } from "react";
import { SpecChangeItem } from "../utils/specDiff";

export interface ModifiedChangesPopoverProps {
  changes: SpecChangeItem[];
  baselineLabel?: string;
  onRevertField: (path: string, label: string) => void;
  onResetAll: () => void;
  onJumpToChange?: (change: SpecChangeItem) => void;
}

export const ModifiedChangesPopover: React.FC<ModifiedChangesPopoverProps> = ({
  changes,
  baselineLabel = "Stock",
  onRevertField,
  onResetAll,
  onJumpToChange,
}) => {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onDocClick = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  useEffect(() => {
    if (changes.length === 0 && open) {
      setOpen(false);
    }
  }, [changes.length, open]);

  if (changes.length === 0) return null;

  return (
    <div className="modified-changes-wrap" ref={wrapRef}>
      <button
        type="button"
        className={`badge-pill info modified-changes-trigger ${open ? "open" : ""}`}
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={() => setOpen((v) => !v)}
        title={`View or revert ${changes.length} change${changes.length === 1 ? "" : "s"} vs ${baselineLabel}`}
      >
        <span className="modified-dot" aria-hidden="true" />
        <span>
          {changes.length} modified
        </span>
      </button>

      {open && (
        <div
          className="modified-changes-popover"
          role="dialog"
          aria-label="Modified settings compared to stock"
        >
          <div className="modified-changes-head">
            <span className="modified-changes-title">
              Changes vs {baselineLabel} ({changes.length})
            </span>
            <button
              type="button"
              className="btn modified-reset-all-btn"
              onClick={() => {
                onResetAll();
                setOpen(false);
              }}
              title={`Reset all ${changes.length} changes back to ${baselineLabel}`}
            >
              Reset all
            </button>
          </div>

          <div className="modified-changes-list">
            {changes.map((c) => (
              <div key={c.path} className="modified-change-row">
                <button
                  type="button"
                  className="modified-change-info"
                  onClick={() => {
                    onJumpToChange?.(c);
                    setOpen(false);
                  }}
                  title={`Jump to ${c.label}`}
                >
                  <span className="modified-change-label">{c.label}</span>
                  <span className="modified-change-vals">
                    <span className="modified-val-from">{c.fromText}</span>
                    <span aria-hidden="true"> → </span>
                    <span className="modified-val-to">{c.toText}</span>
                  </span>
                </button>
                <button
                  type="button"
                  className="btn modified-revert-btn"
                  onClick={() => onRevertField(c.path, c.label)}
                  title={`Revert ${c.label} back to ${c.fromText}`}
                >
                  Revert
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

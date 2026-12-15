import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  searchSettings,
  SettingsSearchResult,
} from "../utils/settingsSearch";
import { StudioMode } from "../utils/studioStorage";
import { restoreFocusSafely, trapDialogTabKey } from "../utils/a11y";

export interface SettingsSearchModalProps {
  open: boolean;
  onClose: () => void;
  studioMode: StudioMode;
  onSelectResult: (result: SettingsSearchResult) => void;
}

const MODE_LABEL: Record<StudioMode, string> = {
  guided: "Guided",
  standard: "Standard",
  engineer: "Engineer",
};

export const SettingsSearchModal: React.FC<SettingsSearchModalProps> = ({
  open,
  onClose,
  studioMode,
  onSelectResult,
}) => {
  const [query, setQuery] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const listId = React.useId();

  const results = useMemo(
    () => searchSettings(query, studioMode),
    [query, studioMode]
  );

  useEffect(() => {
    if (open) {
      const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      setQuery("");
      setActiveIdx(0);
      // The input mounts with the dialog, so focus it now: a timer here drops the first
      // characters typed right after ⌘K.
      inputRef.current?.focus();
      return () => { restoreFocusSafely(previous); };
    }
  }, [open]);

  useEffect(() => {
    setActiveIdx(0);
  }, [query]);

  useEffect(() => {
    listRef.current?.children[activeIdx]?.scrollIntoView({ block: "nearest" });
  }, [activeIdx, query]);

  if (!open) return null;

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.nativeEvent.isComposing) return;
    trapDialogTabKey(e.nativeEvent, e.currentTarget);
    if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    } else if (e.target !== inputRef.current) {
      return; // Let Enter on Close activate that button.
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setActiveIdx((i) => (results.length > 0 ? (i + 1) % results.length : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActiveIdx((i) =>
        results.length > 0 ? (i - 1 + results.length) % results.length : 0
      );
    } else if (e.key === "Enter" && results[activeIdx]) {
      e.preventDefault();
      onSelectResult(results[activeIdx]);
      onClose();
    }
  };

  return (
    <div
      className="modal-backdrop settings-search-backdrop"
      role="presentation"
      onClick={onClose}
    >
      <div
        className="settings-search-dialog"
        role="dialog"
        aria-modal="true"
        aria-label="Find a printer setting"
        onClick={(e) => e.stopPropagation()}
        onKeyDown={handleKeyDown}
      >
        <div className="settings-search-head">
          <input
            ref={inputRef}
            type="search"
            role="combobox"
            aria-controls={listId}
            aria-autocomplete="list"
            aria-expanded="true"
            aria-activedescendant={results[activeIdx] ? `${listId}-${activeIdx}` : undefined}
            className="settings-search-input"
            aria-label="Search printer settings"
            placeholder="Find any setting… (e.g. belt tension, nozzle, AWD, Voron Tap, shaper)"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <button
            type="button"
            className="btn settings-search-close"
            onClick={onClose}
            aria-label="Close settings search"
          >
            Esc
          </button>
        </div>

        <div ref={listRef} id={listId} className="settings-search-list" role="listbox" aria-label="Matching settings">
          {results.length === 0 ? (
            <div className="settings-search-empty">
              No matching settings for &ldquo;{query}&rdquo;. Try &ldquo;belt&rdquo;,
              &ldquo;motor&rdquo;, &ldquo;nozzle&rdquo;, &ldquo;enclosure&rdquo;, or
              &ldquo;shaper&rdquo;.
            </div>
          ) : (
            results.map((item, idx) => (
              <button
                key={item.id}
                id={`${listId}-${idx}`}
                tabIndex={-1}
                type="button"
                role="option"
                aria-selected={idx === activeIdx}
                className={`settings-search-row ${idx === activeIdx ? "active" : ""}`}
                onMouseMove={() => setActiveIdx(idx)}
                onClick={() => {
                  onSelectResult(item);
                  onClose();
                }}
              >
                <div className="settings-search-row-main">
                  <span className="settings-search-row-label">{item.label}</span>
                  <span className="settings-search-row-desc">{item.description}</span>
                </div>
                <div className="settings-search-row-tags">
                  <span className="badge-pill">{item.sectionLabel}</span>
                  {item.requiresModeUpgrade && (
                    <span
                      className="badge-pill info"
                      title={`Switches workspace to ${MODE_LABEL[item.minMode]} mode and jumps here`}
                    >
                      {MODE_LABEL[item.minMode]}
                    </span>
                  )}
                </div>
              </button>
            ))
          )}
        </div>

        <div className="settings-search-foot">
          <span>↑↓ navigate · Enter jump · Esc close</span>
          <span>Hidden settings automatically switch mode when selected</span>
        </div>
      </div>
    </div>
  );
};

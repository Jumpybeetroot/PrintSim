import React, { useEffect, useMemo, useRef, useState } from "react";
import studioGuideUrl from "../../../output/pdf/PrintSim-Studio-Guide.pdf?url";
import { ARCH_LABELS } from "../constants/printerLabels";
import { ModelStatus, PresetItem } from "../types";
import { focusDialogOnOpen, onTabListKeyDown, restoreFocusSafely, trapDialogTabKey } from "../utils/a11y";
import { prettifyUnits } from "../utils/displayText";

export interface BaseMachineModalProps {
  open: boolean;
  presets: PresetItem[];
  selectedPreset: string;
  onSelectPreset: (presetId: string) => Promise<boolean>;
  error?: string | null;
  onOpenKlipperImport?: () => void;
  onClose: () => void;
}

function printerSearchText(value: string) {
  return value.normalize("NFKC").toLowerCase()
    .replace(/(\d)\s*[×x]\s*(?=\d)/g, "$1 ")
    .replace(/[_-]+/g, " ");
}

/** Match the words users see in the chooser in any order, including sizes pasted from a spec. */
export function matchesPreset(preset: PresetItem, query: string) {
  const terms = printerSearchText(query).trim().split(/\s+/);
  const text = printerSearchText([
    preset.id, preset.name, preset.short_name, preset.description, preset.summary, preset.base_kit,
    ARCH_LABELS[preset.architecture], preset.build_volume_mm?.join(" "), ...(preset.highlights ?? []),
  ].filter(Boolean).join(" "));
  return terms.every((term) => text.includes(term));
}

type PrinterFamilyId =
  | "all"
  | "voron_24"
  | "voron_trident"
  | "monolith"
  | "vzbot_ratrig"
  | "compact"
  | "bedslinger_delta"
  | "generic";

const PRINTER_FAMILY_TABS: Array<{
  id: PrinterFamilyId;
  label: string;
}> = [
  { id: "all", label: "All Printers" },
  { id: "voron_24", label: "Voron 2.4" },
  { id: "voron_trident", label: "Voron Trident" },
  { id: "monolith", label: "Monolith" },
  { id: "vzbot_ratrig", label: "VzBoT & RatRig" },
  { id: "compact", label: "Compact (V0)" },
  { id: "bedslinger_delta", label: "Bedslinger & Delta" },
  { id: "generic", label: "Generic Baselines" },
];

const BASE_KIT_BADGE_LABELS: Record<string, string> = {
  siboor: "Siboor Kit",
  ldo: "LDO Kit",
  diy: "DIY",
  generic: "Generic",
};

function resolvePresetTier(p: PresetItem): ModelStatus {
  const raw = p.model_status || p.category;
  if (raw === "complete" || raw === "wip_specific" || raw === "generic_standin") {
    return raw;
  }
  return "generic_standin";
}

function resolvePrinterFamily(p: PresetItem): PrinterFamilyId {
  const haystack = `${p.id} ${p.name} ${p.short_name || ""}`.toLowerCase();
  const tier = resolvePresetTier(p);
  if (haystack.includes("monolith")) return "monolith";
  if (haystack.includes("v0") || haystack.includes("v02") || haystack.includes("120")) return "compact";
  if (haystack.includes("trident")) return "voron_trident";
  if (haystack.includes("24") || haystack.includes("2.4") || haystack.includes("doomcube")) {
    return "voron_24";
  }
  if (haystack.includes("vzbot") || haystack.includes("ratrig") || haystack.includes("vcore")) {
    return "vzbot_ratrig";
  }
  if (
    haystack.includes("bedslinger") ||
    haystack.includes("delta") ||
    haystack.includes("renocart") ||
    haystack.includes("flsun")
  ) {
    return "bedslinger_delta";
  }
  if (tier === "generic_standin") return "generic";
  return "generic";
}

interface PresetChoiceProps {
  preset: PresetItem;
  selected: boolean;
  current: boolean;
  disabled: boolean;
  onChoose: (id: string) => void;
}

function PresetChoice({ preset, selected, current, disabled, onChoose }: PresetChoiceProps) {
  const tier = resolvePresetTier(preset);
  const kit = preset.base_kit && BASE_KIT_BADGE_LABELS[preset.base_kit];
  const motion = ARCH_LABELS[preset.architecture] ?? preset.architecture;
  const highlights = preset.highlights ?? [];
  const signature = highlights.find((tag) => tag !== motion);
  const hardware = highlights.filter((tag) => tag !== signature && tag !== motion);

  return (
    <div className={`base-kit-option${selected ? " active" : ""}`}>
      <label className="base-kit-row">
        <input
          type="radio"
          name="base-printer"
          value={preset.id}
          checked={selected}
          disabled={disabled}
          onChange={() => onChoose(preset.id)}
        />
        <span className="base-kit-identity">
          <span className="base-kit-card-title">{preset.short_name || preset.name}</span>
          {signature && <span className="base-kit-signature">{signature}</span>}
          {current && <span className="badge-pill">Current preset</span>}
        </span>
        <span className="base-kit-measurements">
          <span>{motion}</span>
          {preset.build_volume_mm && (
            <span className="base-kit-volume">{preset.build_volume_mm.join(" × ")} mm</span>
          )}
        </span>
      </label>
      {selected && (
        <div className="base-kit-details">
          <span className="badge-pill-row">
            {kit && <span className="badge-pill">{kit}</span>}
            {tier === "complete" && (
              <span className="badge-pill ok" title="Full CAD-backed model with validated superelements">
                Full CAD
              </span>
            )}
            {tier === "wip_specific" && (
              <span className="badge-pill warn" title="Specific machine model under active CAD refinement">
                Work in progress
              </span>
            )}
          </span>
          {preset.description && <p>{prettifyUnits(preset.description)}</p>}
          {hardware.length > 0 && (
            <ul>{hardware.map((tag) => <li key={tag}>{tag}</li>)}</ul>
          )}
          {highlights.length === 0 && preset.summary && <p>{preset.summary}</p>}
          {preset.wip_notes && <p>{preset.wip_notes}</p>}
        </div>
      )}
    </div>
  );
}

export const BaseMachineModal: React.FC<BaseMachineModalProps> = ({ open, ...props }) =>
  open ? <PrinterChooser {...props} /> : null;

const PrinterChooser: React.FC<Omit<BaseMachineModalProps, "open">> = ({
  presets,
  selectedPreset,
  onSelectPreset,
  error,
  onOpenKlipperImport,
  onClose,
}) => {
  const [activeFamily, setActiveFamily] = useState<PrinterFamilyId>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [candidateId, setCandidateId] = useState(selectedPreset);
  const [pending, setPending] = useState(false);
  const searchRef = useRef<HTMLInputElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    focusDialogOnOpen(dialogRef.current, searchRef.current);
    return () => { restoreFocusSafely(opener); };
  }, []);

  const sortedPresets = useMemo(() => {
    const tierRank: Record<ModelStatus, number> = {
      complete: 0,
      wip_specific: 1,
      generic_standin: 2,
    };
    return [...presets].sort((a, b) => {
      const ra = tierRank[resolvePresetTier(a)];
      const rb = tierRank[resolvePresetTier(b)];
      if (ra !== rb) return ra - rb;
      return (a.short_name || a.name).localeCompare(b.short_name || b.name);
    });
  }, [presets]);

  const visibleFamilies = useMemo(
    () =>
      PRINTER_FAMILY_TABS.filter(
        (fam) =>
          fam.id === "all" ||
          sortedPresets.some((p) => resolvePrinterFamily(p) === fam.id)
      ),
    [sortedPresets]
  );

  const filteredPresets = useMemo(() => {
    return sortedPresets.filter((p) => {
      if (activeFamily !== "all" && resolvePrinterFamily(p) !== activeFamily) {
        return false;
      }
      return matchesPreset(p, searchQuery);
    });
  }, [sortedPresets, activeFamily, searchQuery]);

  const candidate = filteredPresets.find((preset) => preset.id === candidateId);
  const changingPrinter = candidate && candidate.id !== selectedPreset;
  const choose = async (then: () => void) => {
    if (!candidate || pending) return;
    if (!changingPrinter) {
      then();
      return;
    }
    setPending(true);
    const ok = await onSelectPreset(candidate.id);
    setPending(false);
    if (ok) then();
  };

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (!pending && e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        className="modal-card base-kit-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="base-kit-modal-title"
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            if (!pending) onClose();
          } else {
            trapDialogTabKey(e.nativeEvent, dialogRef.current);
          }
        }}
      >
        <div className="modal-header">
          <div>
            <h2 id="base-kit-modal-title" className="modal-title">
              Choose Your Printer
            </h2>
            <p className="base-kit-subtitle">
              Choose the closest kit. You can edit it later. For help, open Guide in the toolbar.{" "}
              <a href={studioGuideUrl} target="_blank" rel="noopener noreferrer"
                title="Open the illustrated Studio guide in a new tab">
                How to use Studio (PDF)
              </a>
            </p>
          </div>
          <button
            type="button"
            className="btn modal-close-btn"
            disabled={pending}
            aria-label="Close printer chooser"
            onClick={onClose}
          >
            ✕
          </button>
        </div>

        <div className="base-kit-choices" aria-busy={pending}>
          <div className="base-kit-search-row">
            <input
              ref={searchRef}
              type="search"
              disabled={pending}
              className="base-kit-search-input"
              aria-label="Filter printers"
              placeholder="Search by printer, hardware, or motion system"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
          </div>

          <div className="base-kit-tabs" role="tablist" aria-label="Printer families" onKeyDown={onTabListKeyDown}>
            {visibleFamilies.map((fam) => {
              const count =
                fam.id === "all"
                  ? sortedPresets.length
                  : sortedPresets.filter((p) => resolvePrinterFamily(p) === fam.id).length;
              const isActive = fam.id === activeFamily;
              return (
                <button
                  key={fam.id}
                  type="button"
                  role="tab"
                  disabled={pending}
                  id={`base-family-${fam.id}`}
                  aria-controls="base-kit-presets"
                  aria-selected={isActive}
                  tabIndex={isActive ? 0 : -1}
                  className={`base-kit-tab${isActive ? " active" : ""}`}
                  onClick={() => setActiveFamily(fam.id)}
                >
                  <span>{fam.label}</span>
                  <span className="badge-pill">{count}</span>
                </button>
              );
            })}
          </div>

          <div
            id="base-kit-presets"
            className="base-kit-list"
            role="tabpanel"
            aria-labelledby={`base-family-${activeFamily}`}
          >
            {filteredPresets.length === 0 ? (
              <div className="base-kit-empty" role="status">
                <p>No matching printers. For a custom build, choose a similar motion system and size, then edit the parts in Guided.</p>
                <button type="button" className="btn" onClick={() => {
                  setSearchQuery("");
                  setActiveFamily("all");
                  searchRef.current?.focus();
                }}>Show all printers</button>
              </div>
            ) : (
              <div role="radiogroup" aria-label="Printer presets">
                {filteredPresets.map((preset) => (
                  <PresetChoice
                    key={preset.id}
                    preset={preset}
                    selected={preset.id === candidateId}
                    current={preset.id === selectedPreset}
                    disabled={pending}
                    onChoose={setCandidateId}
                  />
                ))}
              </div>
            )}
          </div>
        </div>
        {pending && <div className="gw-hint" role="status">Loading {candidate?.short_name || candidate?.name}…</div>}
        {!pending && !candidate && filteredPresets.length > 0 && (
          <div className="gw-hint" role="status">Select a printer above to continue.</div>
        )}
        {!pending && error && <div role="alert" className="diag-item bad">{error}</div>}
        <div className="base-kit-footer">
          {onOpenKlipperImport && (
            <button
              type="button"
              className="btn"
              disabled={!candidate || pending}
              onClick={() => void choose(onOpenKlipperImport)}
              title="Import machine limits, steppers, and configured input shaper from a Klipper printer.cfg"
            >
              {changingPrinter ? "Use & import printer.cfg" : "Import printer.cfg"}
            </button>
          )}
          <div className="base-kit-footer-actions">
            <button type="button" className="btn" disabled={pending} onClick={onClose}>Cancel</button>
            <button
              type="button"
              className="btn primary"
              disabled={!candidate || pending}
              onClick={() => void choose(onClose)}
            >
              Use this printer
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

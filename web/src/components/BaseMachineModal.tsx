import React, { useEffect, useMemo, useState } from "react";
import { ModelStatus, PresetItem } from "../types";

export interface BaseMachineModalProps {
  open: boolean;
  presets: PresetItem[];
  selectedPreset: string;
  onSelectPreset: (presetId: string) => void;
  onOpenKlipperImport?: () => void;
  onClose: () => void;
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
  subtitle: string;
}> = [
  {
    id: "all",
    label: "All Printers",
    subtitle: "Pick the printer closest to yours — the stock build is automatically pinned so every upgrade shows before/after gains.",
  },
  {
    id: "voron_24",
    label: "Voron 2.4",
    subtitle: "Flying-gantry CoreXY kits & reinforced 2.4 builds (LDO, Siboor, DoomCube).",
  },
  {
    id: "voron_trident",
    label: "Voron Trident",
    subtitle: "Fixed-gantry 3-point bed CoreXY builds (LDO, Siboor AWD, DIY).",
  },
  {
    id: "monolith",
    label: "Monolith",
    subtitle: "Monolith AWD gantry, sheet-metal, and M0 builds.",
  },
  {
    id: "vzbot_ratrig",
    label: "VzBoT & RatRig",
    subtitle: "High-speed AWD & heavy-frame CoreXY platforms.",
  },
  {
    id: "compact",
    label: "Compact (V0)",
    subtitle: "Small-format high-acceleration CoreXY machines.",
  },
  {
    id: "bedslinger_delta",
    label: "Bedslinger & Delta",
    subtitle: "Cartesian bedslingers, box Cartesians, and Delta racers.",
  },
  {
    id: "generic",
    label: "Generic Baselines",
    subtitle: "Clean parametric starting points for designing a custom printer from scratch.",
  },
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

export const BaseMachineModal: React.FC<BaseMachineModalProps> = ({
  open,
  presets,
  selectedPreset,
  onSelectPreset,
  onOpenKlipperImport,
  onClose,
}) => {
  const [activeFamily, setActiveFamily] = useState<PrinterFamilyId>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");

  useEffect(() => {
    if (!open) return;
    setSearchQuery("");
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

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
    const q = searchQuery.trim().toLowerCase();
    return sortedPresets.filter((p) => {
      if (activeFamily !== "all" && resolvePrinterFamily(p) !== activeFamily) {
        return false;
      }
      if (!q) return true;
      const text = [
        p.id,
        p.name,
        p.short_name,
        p.description,
        p.summary,
        p.base_kit,
        ...(p.highlights || []),
      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();
      return text.includes(q);
    });
  }, [sortedPresets, activeFamily, searchQuery]);

  if (!open) return null;

  const currentFamilyMeta =
    visibleFamilies.find((f) => f.id === activeFamily) ?? PRINTER_FAMILY_TABS[0];

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="modal-card base-kit-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="base-kit-modal-title"
      >
        <div className="modal-header">
          <div>
            <h2 id="base-kit-modal-title" className="modal-title">
              Choose Your Printer
            </h2>
            <p className="base-kit-subtitle">
              Start from a real kit or community build to test upgrades, or pick a generic baseline
              to design a printer from scratch.
            </p>
          </div>
          <button
            type="button"
            className="btn modal-close-btn"
            aria-label="Close printer chooser"
            onClick={onClose}
          >
            ✕
          </button>
        </div>

        <div className="base-kit-search-row">
          <input
            type="search"
            className="base-kit-search-input"
            aria-label="Filter printers"
            placeholder="Search printers (e.g. Voron 2.4, Trident, AWD, VzBoT, LDO, Siboor…)"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
        </div>

        <div className="base-kit-tabs" role="tablist" aria-label="Printer families">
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
                aria-selected={isActive}
                className={`base-kit-tab${isActive ? " active" : ""}`}
                onClick={() => setActiveFamily(fam.id)}
              >
                <span>{fam.label}</span>
                <span className="badge-pill">{count}</span>
              </button>
            );
          })}
        </div>

        <div className="base-kit-tab-desc">{currentFamilyMeta.subtitle}</div>

        <div className="base-kit-grid" role="tabpanel">
          {filteredPresets.length === 0 ? (
            <div className="base-kit-empty">
              No printers match &ldquo;{searchQuery}&rdquo;. Try clearing the search or choosing
              &ldquo;All Printers&rdquo;.
            </div>
          ) : (
            filteredPresets.map((p) => {
              const isSelected = p.id === selectedPreset;
              const kitBadge = p.base_kit ? BASE_KIT_BADGE_LABELS[p.base_kit] : null;
              const tier = resolvePresetTier(p);
              return (
                <button
                  key={p.id}
                  type="button"
                  className={`base-kit-card${isSelected ? " active" : ""}`}
                  aria-pressed={isSelected}
                  onClick={() => {
                    onSelectPreset(p.id);
                    onClose();
                  }}
                >
                  <div className="base-kit-card-head">
                    <span className="base-kit-card-title">{p.short_name || p.name}</span>
                    <span className="badge-pill-row">
                      {kitBadge && kitBadge !== "Generic" && (
                        <span className="badge-pill">{kitBadge}</span>
                      )}
                      {tier === "complete" && (
                        <span
                          className="badge-pill ok"
                          title="Full CAD-backed model with validated superelements"
                        >
                          Full CAD
                        </span>
                      )}
                      {tier === "wip_specific" && (
                        <span
                          className="badge-pill warn"
                          title="Specific machine model still under active CAD refinement"
                        >
                          WIP
                        </span>
                      )}
                      {isSelected && <span className="badge-pill info">Active</span>}
                    </span>
                  </div>
                  {p.description && <p className="base-kit-card-desc">{p.description}</p>}
                  {p.highlights && p.highlights.length > 0 ? (
                    <div className="base-kit-tags">
                      {p.highlights.map((tag) => (
                        <span key={tag} className="base-kit-tag">
                          {tag}
                        </span>
                      ))}
                    </div>
                  ) : p.summary ? (
                    <div className="base-kit-summary">{p.summary}</div>
                  ) : null}
                </button>
              );
            })
          )}
        </div>

        <div className="base-kit-footer">
          <span className="base-kit-tip">
            Selecting a printer automatically pins the stock build as your baseline so every
            upgrade shows live before/after gains.
          </span>
          <div className="klipper-footer-actions">
            {onOpenKlipperImport && (
              <button
                type="button"
                className="btn"
                onClick={onOpenKlipperImport}
                title="Import machine limits, steppers, and configured input shaper from a Klipper printer.cfg"
              >
                Import printer.cfg
              </button>
            )}
            <button type="button" className="btn" onClick={onClose}>
              Keep Current Printer
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

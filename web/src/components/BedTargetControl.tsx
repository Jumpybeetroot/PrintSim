import React, { useEffect, useState } from "react";
import type { PrinterSpecData } from "../types";
import { bedTargetLabel } from "../utils/displayText";

interface Props {
  id: string;
  targetC?: number;
  filamentDefaultC?: number;
  showSlider?: boolean;
  update: (mutate: (draft: PrinterSpecData) => void, label: string) => void;
}

export function BedTargetControl({ id, targetC, filamentDefaultC, showSlider, update }: Props) {
  const [draft, setDraft] = useState<string | null>(null);
  useEffect(() => setDraft(null), [targetC, filamentDefaultC]);
  const value = draft ?? (targetC == null ? "" : String(targetC));
  const rangeC = value === "" ? filamentDefaultC : Number(value);
  const placeholder = filamentDefaultC == null ? "Filament default" : `Filament default (${filamentDefaultC} °C)`;

  function commit(raw: string) {
    const next = raw === "" ? undefined : Number(raw);
    setDraft(null);
    if (next === targetC || (next !== undefined && (!Number.isFinite(next) || next < 20 || next > 160))) return;
    update((printer) => {
      if (next === undefined) delete printer.bed.target_temp_c;
      else printer.bed.target_temp_c = next;
    }, `Bed temperature → ${bedTargetLabel(next)}`);
  }

  return (
    <div className="field-row">
      <label htmlFor={id}>Bed temperature (°C)</label>
      {showSlider && rangeC != null && (
        <input
          type="range" aria-label="Bed temperature slider" min={20} max={160} step={1}
          value={rangeC}
          onChange={(e) => setDraft(e.currentTarget.value)}
          onPointerUp={() => { if (draft !== null) commit(draft); }}
          onKeyUp={() => { if (draft !== null) commit(draft); }}
          onBlur={() => { if (draft !== null) commit(draft); }}
        />
      )}
      <input
        id={id} type="number" min={20} max={160} step="any" placeholder={placeholder}
        value={value}
        onChange={(e) => setDraft(e.currentTarget.value)}
        onBlur={() => { if (draft !== null) commit(draft); }}
        onKeyDown={(e) => {
          if (e.key === "Enter" && e.currentTarget.reportValidity()) e.currentTarget.blur();
          if (e.key === "Escape") setDraft(null);
        }}
      />
      {targetC != null && (
        <button type="button" className="chip-btn" onClick={() => commit("")}>Use filament default</button>
      )}
    </div>
  );
}

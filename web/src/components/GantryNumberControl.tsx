import React, { useEffect, useState } from "react";

// These bounds match BeltSpec, GantrySpec and StepperSpec in schema/printer.py.
const limits = {
  beltTension: { min: 0, max: 400, exclusiveMin: true, increment: 0.1 },
  carriageMass: { min: 20, max: 1200, exclusiveMin: false, increment: 1 },
  driveCurrent: { min: 0.1, max: 25, exclusiveMin: true, increment: 0.01 },
} as const;

interface GantryNumberControlProps {
  id: string;
  field: keyof typeof limits;
  numberLabel: string;
  value: number;
  onCommit: (value: number) => void;
}

/** The slider and exact entry share a draft. Commit once the interaction finishes. */
export function GantryNumberControl({ id, field, numberLabel, value, onCommit }: GantryNumberControlProps) {
  const [draft, setDraft] = useState<string | null>(null);
  useEffect(() => setDraft(null), [value]);
  const { min, max, exclusiveMin, increment } = limits[field];
  const number = draft === null || draft === "" ? NaN : Number(draft);
  const valid = Number.isFinite(number) && (exclusiveMin ? number > min : number >= min) && number <= max;
  const displayed = valid ? number : value;

  const commit = () => {
    if (valid && number !== value) onCommit(number);
    setDraft(null);
  };

  const editRange = (raw: number) => {
    // Pointer motion uses useful engineering increments. Exact entry retains imported precision.
    const snapped = Number((Math.round(raw / increment) * increment).toFixed(2));
    setDraft(String(Math.min(max, Math.max(exclusiveMin ? min + increment : min, snapped))));
  };

  return (
    <div className="tension-control-row">
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step="any"
        value={displayed}
        onChange={(event) => editRange(event.currentTarget.valueAsNumber)}
        onKeyDown={(event) => {
          const increases = event.key === "ArrowRight" || event.key === "ArrowUp";
          if (increases || event.key === "ArrowLeft" || event.key === "ArrowDown") {
            event.preventDefault();
            editRange(displayed + (increases ? increment : -increment));
          }
        }}
        onKeyUp={commit}
        onPointerUp={commit}
        onBlur={commit}
      />
      <input
        type="number"
        aria-label={numberLabel}
        className="tension-num-input"
        min={min}
        max={max}
        step="any"
        value={draft ?? value}
        onChange={(event) => setDraft(event.currentTarget.value)}
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            const input = event.currentTarget;
            input.setCustomValidity(valid || draft === null || draft === "" ? "" : `Enter a value ${exclusiveMin ? "greater than" : "at least"} ${min} and at most ${max}.`);
            if (input.reportValidity()) commit();
            input.setCustomValidity("");
          }
          if (event.key === "Escape") setDraft(null);
        }}
      />
    </div>
  );
}

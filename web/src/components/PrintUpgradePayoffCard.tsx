import React, { useEffect, useRef } from "react";
import type { PrintUpgradePayoff } from "../types";
import { formatAddedCost } from "../utils/fixPreview";
import { formatPrintDuration, printTimeSaved } from "../utils/upgradePrint";
import "../styles/print-payoff.css";

export function PrintUpgradePayoffCard({ payoff, onUndo }: {
  payoff: PrintUpgradePayoff; onUndo?: () => void;
}) {
  const saved = printTimeSaved(payoff.before_time_s, payoff.after_time_s);
  const undoRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    // The Apply button disappears when its review closes. Keep a keyboard user's place.
    if (document.activeElement === document.body) undoRef.current?.focus({ preventScroll: true });
  }, [payoff]);
  return (
    <section className={onUndo ? "print-payoff print-payoff-applied" : "print-payoff"}
      aria-label={onUndo ? "Applied print upgrade" : "Print estimate for this upgrade"}>
      <div role={onUndo ? "status" : undefined}>
        <strong>{onUndo ? `Applied ${payoff.upgradeLabel}` : "Estimated print time"}</strong>
        <span className="print-payoff-source">{payoff.printName}</span>
        <dl>
          <div><dt>Modeled before</dt><dd>{formatPrintDuration(payoff.before_time_s)}</dd></div>
          <div><dt>Modeled after</dt><dd>{formatPrintDuration(payoff.after_time_s)}</dd></div>
          <div><dt>{saved < 0 ? "Time added" : "Time saved"}</dt><dd>{formatPrintDuration(Math.abs(saved))}</dd></div>
          <div><dt>Added cost</dt><dd>{formatAddedCost(0, payoff.added_cost_usd)}</dd></div>
        </dl>
      </div>
      {onUndo && <button ref={undoRef} className="btn" type="button" aria-label={`Undo ${payoff.upgradeLabel} upgrade`} onClick={onUndo}>Undo</button>}
    </section>
  );
}

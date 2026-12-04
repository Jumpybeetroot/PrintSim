import React, { createContext, useContext } from "react";
import type { SkippedUpgrade } from "../utils/skippedUpgrades";
import { createUpgradeTargets, type UpgradeTargetInputs } from "../utils/upgradeTargets";

interface UpgradePreferences {
  skipped: SkippedUpgrade[];
  setSkipped: React.Dispatch<React.SetStateAction<SkippedUpgrade[]>>;
  targets: UpgradeTargetInputs;
  setTargets: React.Dispatch<React.SetStateAction<UpgradeTargetInputs>>;
}

export const UpgradePreferencesContext = createContext<UpgradePreferences>({
  skipped: [], setSkipped: () => {},
  targets: createUpgradeTargets(), setTargets: () => {},
});
export const useUpgradePreferences = () => useContext(UpgradePreferencesContext);

export function SkippedUpgrades() {
  const { skipped, setSkipped } = useUpgradePreferences();
  if (!skipped.length) return null;
  const restore = (button: HTMLButtonElement, entry: SkippedUpgrade) => {
    const region = button.closest("[data-upgrade-region]");
    setSkipped((list) => list.filter((item) => item !== entry));
    requestAnimationFrame(() => region?.querySelector<HTMLElement>(".gw-skipped summary, .gw-upgrade select")?.focus());
  };
  return (
    <details className="gw-skipped">
      <summary>Skipped suggestions ({skipped.length})</summary>
      <ul>
        {skipped.map((entry) => (
          <li key={JSON.stringify([entry.problemId, entry.fixId])}>
            <span>{entry.label}</span>
            <button type="button" className="chip-btn" aria-label={`Restore ${entry.label}`}
              onClick={(event) => restore(event.currentTarget, entry)}>Restore</button>
          </li>
        ))}
      </ul>
    </details>
  );
}

import React, { createContext, useContext, useMemo, useState } from "react";

export type StudioPrintSource = { kind: "studio"; text: string };
export type UpgradePrintSource =
  | StudioPrintSource
  | { kind: "file"; file: File | null }
  | { kind: "benchmark" };

const benchmark: UpgradePrintSource = { kind: "benchmark" };

interface PrintSourceChoice {
  source: UpgradePrintSource;
  studioSource: StudioPrintSource | null;
  selectSource: (source: UpgradePrintSource) => void;
}

const PrintSourceContext = createContext<PrintSourceChoice>({
  source: benchmark, studioSource: null, selectSource() {},
});

export function UpgradePrintSourceProvider({ gcodeText, children }: {
  gcodeText: string; children: React.ReactNode;
}) {
  const studioSource = useMemo<StudioPrintSource | null>(
    () => gcodeText.trim() ? { kind: "studio", text: gcodeText } : null, [gcodeText],
  );
  const [choice, setChoice] = useState<{ editor: StudioPrintSource | null; source: UpgradePrintSource } | null>(null);
  // Replacing or clearing the editor's print starts a fresh comparison source across all categories.
  if (choice && choice.editor !== studioSource) setChoice(null);
  const value = useMemo<PrintSourceChoice>(() => ({
    studioSource,
    source: (choice?.editor === studioSource ? choice.source : null) ?? studioSource ?? benchmark,
    selectSource: (source) => setChoice({ editor: studioSource, source }),
  }), [choice, studioSource]);
  return <PrintSourceContext.Provider value={value}>{children}</PrintSourceContext.Provider>;
}

export const useUpgradePrintSource = () => useContext(PrintSourceContext);

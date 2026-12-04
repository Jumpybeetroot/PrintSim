import type { GuidedProblem } from "./guidedDiagnostics";

export interface SkippedUpgrade {
  problemId: string;
  fixId?: string;
  label: string;
}

export function skippedUpgradeIds(skipped: SkippedUpgrade[]) {
  const groups = new Set(skipped.filter((entry) => !entry.fixId).map((entry) => entry.problemId));
  const options = new Set(skipped.map((entry) => entry.fixId).filter(Boolean));
  return { groups, options };
}

export function remainingUpgradeProblems(problems: GuidedProblem[], skipped: SkippedUpgrade[]) {
  if (!skipped.length) return problems;
  const { groups, options } = skippedUpgradeIds(skipped);
  return problems.flatMap((problem) => {
    const groupSkipped = groups.has(problem.id);
    const fixes = groupSkipped ? [] : problem.fixes.filter((fix) => !options.has(fix.id));
    if (!groupSkipped && fixes.length === problem.fixes.length) return [problem];
    if (!fixes.length && problem.severity !== "critical") return [];
    return [{ ...problem, fixes, noUpgradeReason: undefined }];
  });
}

export function hasUpgradeSuggestion(problem: GuidedProblem) {
  return problem.fixes.length > 0 || Boolean(problem.noUpgradeReason);
}

export function readSkippedUpgrades(raw: unknown): SkippedUpgrade[] {
  if (!Array.isArray(raw)) return [];
  return raw.flatMap((entry) =>
    entry && typeof entry.problemId === "string" && entry.problemId && typeof entry.label === "string" &&
    entry.label && (entry.fixId === undefined || typeof entry.fixId === "string" && entry.fixId)
      ? [{ problemId: entry.problemId, fixId: entry.fixId, label: entry.label }]
      : []
  );
}

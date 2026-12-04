import {
  AdxlCompetingFit,
  AdxlConfoundedPair,
  AdxlIdentifiabilityReport,
  AdxlIdentifiabilityStatus,
} from "../types";

const PARAM_LABELS: Record<string, string> = {
  "gantry.belt.pretension_n": "Belt Tension",
  "frame.corner_joint_type": "Corner Joint Stiffness",
  "gantry.rail_preload": "Rail Preload",
  "gantry.rail_quality": "Rail Quality",
  "toolhead.total_mass_g": "Toolhead Mass",
  "gantry.bracket_material": "Gantry Bracket Material",
};

const CORNER_JOINT_LABELS: Record<string, string> = {
  l_bracket: "L-Bracket",
  blind_joint: "Blind Joint",
  gusset_plate: "Gusset Plate",
  corner_cube: "Corner Cube",
};

const RAIL_QUALITY_LABELS: Record<string, string> = {
  budget_generic: "Budget Generic",
  midgrade_matched: "Midgrade Matched",
  hiwin_genuine: "Hiwin Genuine",
  precision_thk_nsk: "Precision THK/NSK",
};

export interface FormattedConfoundedPair {
  id: string;
  paramALabel: string;
  paramBLabel: string;
  correlationText: string;
  directionLabel: string;
  explanation: string;
}

export interface FormattedCompetingFit {
  rank: number;
  tensionText: string;
  jointLabel: string;
  railLabel: string;
  errorText: string;
  lossDeltaText: string;
  summary: string;
}

export interface AdxlIdentifiabilitySummary {
  status: AdxlIdentifiabilityStatus;
  badgeLabel: string;
  badgeTone: "ok" | "warn" | "bad";
  conditionNumberText: string | null;
  summary: string;
  identifiableLabels: string[];
  unidentifiableLabels: string[];
  confoundedPairs: FormattedConfoundedPair[];
  competingFits: FormattedCompetingFit[];
  nextMeasurement: {
    hasAction: boolean;
    title: string;
    rationale: string;
    suggestedAction: string;
    expectedSeparationMetric: string;
    targetLabels: string[];
  };
}

export function formatIdentifiabilityParamName(param: string): string {
  if (PARAM_LABELS[param]) return PARAM_LABELS[param];
  const last = param.split(".").pop() ?? param;
  return last
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function formatDirection(dir: AdxlConfoundedPair["tradeoff_direction"]): string {
  if (dir === "compensating") return "Compensating trade-off";
  if (dir === "co_varying") return "Co-varying";
  return "Ambiguous coupling";
}

function formatCompetingFit(fit: AdxlCompetingFit): FormattedCompetingFit {
  const jointLabel =
    CORNER_JOINT_LABELS[fit.corner_joint_type] ?? fit.corner_joint_type.replace(/_/g, " ");
  const qualLabel =
    RAIL_QUALITY_LABELS[fit.rail_quality] ?? fit.rail_quality.replace(/_/g, " ");
  return {
    rank: fit.rank,
    tensionText: `${fit.belt_tension_n.toFixed(1).replace(/\.0$/, "")} N`,
    jointLabel,
    railLabel: `${fit.rail_preload} · ${qualLabel}`,
    errorText: `${fit.mean_abs_error_pct.toFixed(1)}%`,
    lossDeltaText: fit.loss_delta <= 1e-6 ? "Best" : `+${fit.loss_delta.toFixed(3)}`,
    summary: fit.summary,
  };
}

/**
 * Formats a Rank 11 `AdxlIdentifiabilityReport` for display in `AdxlCalibrationPanel`.
 */
export function summarizeAdxlIdentifiability(
  report: AdxlIdentifiabilityReport | null | undefined
): AdxlIdentifiabilitySummary | null {
  if (!report) return null;

  const badgeLabel =
    report.overall_status === "identifiable"
      ? "Identifiable"
      : report.overall_status === "partially_confounded"
        ? "Partially Confounded"
        : "Confounded";
  const badgeTone: "ok" | "warn" | "bad" =
    report.overall_status === "identifiable"
      ? "ok"
      : report.overall_status === "partially_confounded"
        ? "warn"
        : "bad";

  const conditionNumberText =
    typeof report.condition_number === "number" && Number.isFinite(report.condition_number)
      ? report.condition_number >= 1000
        ? `κ = ${report.condition_number.toExponential(1)}`
        : `κ = ${report.condition_number.toFixed(1)}`
      : null;

  const identifiableLabels = (report.identifiable_parameters ?? []).map(
    formatIdentifiabilityParamName
  );
  const unidentifiableLabels = (report.unidentifiable_parameters ?? []).map(
    formatIdentifiabilityParamName
  );

  const confoundedPairs: FormattedConfoundedPair[] = (report.confounded_pairs ?? []).map((pair) => ({
    id: `${pair.param_a}::${pair.param_b}`,
    paramALabel: formatIdentifiabilityParamName(pair.param_a),
    paramBLabel: formatIdentifiabilityParamName(pair.param_b),
    correlationText: `r = ${pair.correlation >= 0 ? "+" : ""}${pair.correlation.toFixed(2)}`,
    directionLabel: formatDirection(pair.tradeoff_direction),
    explanation: pair.explanation,
  }));

  const competingFits = (report.competing_fits ?? []).map(formatCompetingFit);

  const rec = report.recommended_next_measurement;
  const nextMeasurement = {
    hasAction: Boolean(rec && rec.kind !== "none"),
    title: rec?.title || "No additional measurement needed",
    rationale: rec?.rationale || "",
    suggestedAction: rec?.suggested_action || "",
    expectedSeparationMetric: rec?.expected_separation_metric || "",
    targetLabels: (rec?.target_parameters ?? []).map(formatIdentifiabilityParamName),
  };

  return {
    status: report.overall_status,
    badgeLabel,
    badgeTone,
    conditionNumberText,
    summary: report.summary,
    identifiableLabels,
    unidentifiableLabels,
    confoundedPairs,
    competingFits,
    nextMeasurement,
  };
}

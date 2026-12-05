/**
 * Display-only text clean-up for strings that arrive from the solver or BOM with
 * ASCII units and raw identifiers. Never use these on values that are sent back.
 */

const ACRONYMS = new Set([
  "abs", "asa", "pla", "petg", "tpu", "pa", "pa12", "cf", "cnc", "awd", "mgn", "pom", "pc", "al", "foc",
]);

/** "abs_printed" -> "ABS printed", "aluminum_6061_t6" -> "aluminum 6061 T6". */
export function humanizeId(id: string): string {
  return id
    .split("_")
    .map((w) => (ACRONYMS.has(w.toLowerCase()) || /^[a-z]\d+$/i.test(w) ? w.toUpperCase() : w))
    .join(" ");
}

/** "mm^3/s" -> "mm³/s", "mm/s^2" -> "mm/s²". */
export function prettifyUnits(text: string): string {
  return text.replace(/\^2\b/g, "²").replace(/\^3\b/g, "³");
}

export function bedTargetLabel(targetC: number | undefined): string {
  return targetC == null ? "Filament default" : `${targetC} °C`;
}

/** Solver diagnostic -> readable sentence: proper unit glyphs, no quoted snake_case ids. */
export function prettifyDiagnostic(text: string): string {
  return prettifyUnits(text).replace(/'([a-z0-9]+(?:_[a-z0-9]+)+)'/g, (_, id: string) => humanizeId(id));
}

/**
 * Clean free-form solver prose (summaries, sub-cause notes) that may contain unquoted
 * snake_case identifiers (`mic6_aluminum`, `kinematic_3pt`), ASCII `um`, or `f1`.
 */
export function prettifySolverText(text: string): string {
  return prettifyDiagnostic(text)
    .replace(/(\d)\s*um\b/g, "$1 µm")
    .replace(/\bf1\b/g, "f₁")
    .replace(/\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b/g, (_, id: string) => humanizeId(id));
}

/**
 * Cut-list names arrive as "Role (Profile Name (20x20mm))". Split them so the role
 * is the row title and the profile is the subtitle.
 */
export function splitBomName(name: string, fallbackSub: string): { title: string; sub: string } {
  const i = name.indexOf(" (");
  if (i > 0 && name.endsWith(")")) {
    return { title: name.slice(0, i), sub: name.slice(i + 2, -1) };
  }
  return { title: name, sub: humanizeId(fallbackSub) };
}

const BELT_CORNER_NAMES: Record<string, string> = {
  fl: "front-left",
  fr: "front-right",
  rl: "rear-left",
  rr: "rear-right",
};

const capitalise = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);

/**
 * Belt pulley id + role + station (from `belt_paths`) -> readable name:
 * "clamp_r_A" -> "Right clamp", "xy_rf_A" -> "Right XY joint (front)",
 * "corner_fr_A" -> "Front-right idler", "drive_rr_A" -> "Rear-right motor".
 */
export function beltPulleyName(id: string, role?: string, station?: string): string {
  const base = id.replace(/_[AB]\d*$/, "");
  const corner = station ? BELT_CORNER_NAMES[station] : undefined;
  const sideOf = (c: string | undefined) => (c === "r" ? "right" : c === "l" ? "left" : "");
  if (role === "clamp" || base.startsWith("clamp_")) {
    const side = sideOf(base.split("_")[1]);
    return side ? `${capitalise(side)} clamp` : "Toolhead clamp";
  }
  if (role === "xy_joint_idler" || /^xy_[lr][fr]$/.test(base)) {
    const code = base.split("_")[1] ?? "";
    const side = sideOf(code[0]);
    const end = code[1] === "f" ? "front" : code[1] === "r" ? "rear" : "";
    return `${capitalise(side)} XY joint${end ? ` (${end})` : ""}`.trim();
  }
  if (role === "corner_idler" && corner) return `${capitalise(corner)} idler`;
  if (role === "drive" && corner) return `${capitalise(corner)} motor`;
  if (role === "guide_idler" && corner) return `${capitalise(corner)} guide idler`;
  return capitalise(humanizeId(base));
}

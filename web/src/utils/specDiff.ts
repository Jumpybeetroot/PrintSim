import { CatalogResponse, PrinterSpecData } from "../types";
import { humanizeId } from "./displayText";

export interface SpecChangeItem {
  /** Dot-separated path inside PrinterSpecData, e.g. "gantry.belt_type" */
  path: string;
  /** Human-readable setting name */
  label: string;
  /** Printer tab section ID ("frame" | "gantry" | "toolhead" | "hotend" | "bed" | "print_settings" | "issues" | "sim") */
  sectionId: string;
  /** Guided wizard step index (0-5) */
  guidedStep: number;
  /** Formatted baseline value */
  fromText: string;
  /** Formatted current value */
  toText: string;
}

interface FieldMeta {
  label: string;
  sectionId: string;
  guidedStep: number;
  unit?: string;
}

const KNOWN_FIELDS: Record<string, FieldMeta> = {
  "kinematics.shaketune_test_max_freq_hz": { label: "Shake&Tune sweep end", sectionId: "gantry", guidedStep: 2, unit: "Hz" },
  "kinematics.shaketune_fix_damping_bugs": { label: "Fix Shake&Tune damping bugs", sectionId: "gantry", guidedStep: 2 },
  "kinematics.shaper_accel_per_hz_mm_s2": { label: "Resonance-test acceleration per Hz", sectionId: "gantry", guidedStep: 2, unit: "mm/s²/Hz" },
  "kinematics.shaper_pulse_only": { label: "Pulse-only resonance test", sectionId: "gantry", guidedStep: 2 },
  "kinematics.shaper_axis_rms_velocity_mm_s": { label: "Resonance-test RMS speed", sectionId: "gantry", guidedStep: 2, unit: "mm/s" },
  // Frame
  "frame.width_mm": { label: "Frame Width", sectionId: "frame", guidedStep: 1, unit: "mm" },
  "frame.depth_mm": { label: "Frame Depth", sectionId: "frame", guidedStep: 1, unit: "mm" },
  "frame.height_mm": { label: "Frame Height", sectionId: "frame", guidedStep: 1, unit: "mm" },
  "frame.profile": { label: "Frame Extrusion", sectionId: "frame", guidedStep: 1 },
  "frame.upright_profile": { label: "Upright Profile", sectionId: "frame", guidedStep: 1 },
  "frame.material": { label: "Frame Material", sectionId: "frame", guidedStep: 1 },
  "frame.bracing": { label: "Frame Bracing", sectionId: "frame", guidedStep: 1 },
  "frame.top_brace": { label: "Top Frame Brace", sectionId: "frame", guidedStep: 1 },
  "frame.front_brace": { label: "Front Frame Brace", sectionId: "frame", guidedStep: 1 },
  "frame.corner_joint_type": { label: "Corner Joints", sectionId: "frame", guidedStep: 1 },
  "frame.feet_type": { label: "Frame Feet", sectionId: "frame", guidedStep: 1 },
  "frame.bench_surface": { label: "Bench / Table Surface", sectionId: "frame", guidedStep: 1 },
  "frame.suspension_line": { label: "Suspension Line", sectionId: "frame", guidedStep: 1 },
  "frame.suspension_length_mm": {
    label: "Suspension Line Length",
    sectionId: "frame",
    guidedStep: 1,
    unit: "mm",
  },
  "frame.ballast_mass_kg": { label: "Frame Ballast", sectionId: "frame", guidedStep: 1, unit: "kg" },
  "frame.ballast_location": { label: "Ballast Location", sectionId: "frame", guidedStep: 1 },
  "frame.enclosed_panels": { label: "Enclosure Panels", sectionId: "frame", guidedStep: 1 },
  "frame.panel_mounting": { label: "Panel Mounting", sectionId: "frame", guidedStep: 1 },
  "frame.panel_material": { label: "Panel Material", sectionId: "frame", guidedStep: 1 },
  "frame.panel_thickness_mm": { label: "Panel Thickness", sectionId: "frame", guidedStep: 1, unit: "mm" },
  "frame.top_panel": { label: "Top Panel", sectionId: "frame", guidedStep: 1 },
  "frame.panel_spacer_mode": { label: "Panel Mounting Spacer", sectionId: "frame", guidedStep: 1 },
  "frame.bolt_panels_to_gantry": { label: "Panels Bolted to Gantry", sectionId: "frame", guidedStep: 1 },
  "frame.trident_backbone": { label: "Trident Backbone", sectionId: "frame", guidedStep: 1 },
  "frame.extrusion_filling": { label: "Extrusion Fill", sectionId: "frame", guidedStep: 1 },
  "frame.chamber_temp_c": { label: "Chamber Temp", sectionId: "frame", guidedStep: 1, unit: "°C" },
  "frame.chamber_heater_id": { label: "Chamber Heater", sectionId: "frame", guidedStep: 1 },

  // Gantry / Motion
  "gantry.x_beam_profile": { label: "X Gantry Beam", sectionId: "gantry", guidedStep: 2 },
  "gantry.x_beam_material": { label: "X Beam Material", sectionId: "gantry", guidedStep: 2 },
  "gantry.y_rail_profile": { label: "Y Rail Profile", sectionId: "gantry", guidedStep: 2 },
  "gantry.x_rail_size": { label: "X Linear Rail", sectionId: "gantry", guidedStep: 2 },
  "gantry.y_rail_size": { label: "Y Linear Rail", sectionId: "gantry", guidedStep: 2 },
  "gantry.x_rail_preload": { label: "X Rail Preload", sectionId: "gantry", guidedStep: 2 },
  "gantry.y_rail_preload": { label: "Y Rail Preload", sectionId: "gantry", guidedStep: 2 },
  "gantry.drive_mode": { label: "Drive System (2WD / AWD)", sectionId: "gantry", guidedStep: 2 },
  "gantry.hardware_kit": { label: "Gantry Hardware Kit", sectionId: "gantry", guidedStep: 2 },
  "gantry.bracket_material": { label: "Gantry Mount Material", sectionId: "gantry", guidedStep: 2 },
  "gantry.belt_type": { label: "Belt Type", sectionId: "gantry", guidedStep: 2 },
  "gantry.belt_tension_n": { label: "Belt Tension", sectionId: "gantry", guidedStep: 2, unit: "N" },
  "gantry.pulley_teeth": { label: "Pulley Teeth", sectionId: "gantry", guidedStep: 2, unit: "T" },
  "gantry.motor_id": { label: "XY Stepper Motor", sectionId: "gantry", guidedStep: 2 },
  "gantry.bus_voltage_v": { label: "Motor Voltage", sectionId: "gantry", guidedStep: 2, unit: "V" },
  "gantry.motor_current_a": { label: "Motor Run Current", sectionId: "gantry", guidedStep: 2, unit: "A" },
  "gantry.driver_id": { label: "Motor Driver", sectionId: "gantry", guidedStep: 2 },
  "gantry.motor_control_mode": { label: "Motor Control (FOC / Open)", sectionId: "gantry", guidedStep: 2 },
  "gantry.shaper_type": { label: "Input Shaper", sectionId: "gantry", guidedStep: 2 },
  "gantry.idler_type": { label: "Idler Type", sectionId: "gantry", guidedStep: 2 },

  // Toolhead & Hotend
  "toolhead.preset_id": { label: "Toolhead Preset", sectionId: "toolhead", guidedStep: 3 },
  "toolhead.mount_material": { label: "Toolhead Mount Material", sectionId: "toolhead", guidedStep: 3 },
  "toolhead.extruder_id": { label: "Extruder", sectionId: "toolhead", guidedStep: 3 },
  "toolhead.mass_g": { label: "Toolhead Mass", sectionId: "toolhead", guidedStep: 3, unit: "g" },
  "toolhead.part_cooling_fan_id": { label: "Part Cooling", sectionId: "toolhead", guidedStep: 3 },
  "toolhead.probe_type": { label: "Bed Probe", sectionId: "toolhead", guidedStep: 3 },
  "hotend.preset_id": { label: "Hotend", sectionId: "hotend", guidedStep: 3 },
  "hotend.nozzle_diameter_mm": { label: "Nozzle Diameter", sectionId: "hotend", guidedStep: 3, unit: "mm" },
  "hotend.nozzle_material": { label: "Nozzle Material", sectionId: "hotend", guidedStep: 3 },
  "hotend.nozzle_type": { label: "Nozzle Core", sectionId: "hotend", guidedStep: 3 },
  "hotend.melt_channel_geometry": { label: "Melt Channel Bore", sectionId: "hotend", guidedStep: 3 },
  "hotend.silicone_sock": { label: "Block Insulation / Sock", sectionId: "hotend", guidedStep: 3 },
  "hotend.thermal_compound": { label: "Nozzle Thread Compound", sectionId: "hotend", guidedStep: 3 },
  "hotend.heater_power_w": { label: "Heater Power", sectionId: "hotend", guidedStep: 3, unit: "W" },
  "hotend.mount_style": { label: "Hotend Mount Style", sectionId: "hotend", guidedStep: 3 },

  // Bed & Z
  "bed.plate_thickness_mm": { label: "Bed Plate Thickness", sectionId: "bed", guidedStep: 4, unit: "mm" },
  "bed.plate_material": { label: "Bed Plate Material", sectionId: "bed", guidedStep: 4 },
  "bed.z_drive": { label: "Z-Axis Drive", sectionId: "bed", guidedStep: 4 },
  "bed.z_drive_type": { label: "Z-Axis Drive", sectionId: "bed", guidedStep: 4 },
  "bed.z_leadscrew_type": { label: "Z Drive Mechanism", sectionId: "bed", guidedStep: 4 },
  "bed.z_rail_profile": { label: "Z Linear Rail", sectionId: "bed", guidedStep: 4 },
  "bed.z_rail_size": { label: "Z Linear Rail", sectionId: "bed", guidedStep: 4 },
  "bed.target_temp_c": { label: "Bed Temperature", sectionId: "bed", guidedStep: 4, unit: "°C" },
  "bed.bed_temp_c": { label: "Bed Temperature", sectionId: "bed", guidedStep: 4, unit: "°C" },
  "bed.heater_power_w": { label: "Bed Heater Power", sectionId: "bed", guidedStep: 4, unit: "W" },
  "bed.mount_type": { label: "Bed Mounting", sectionId: "bed", guidedStep: 4 },
  "bed.mounting_style": { label: "Bed Mounting", sectionId: "bed", guidedStep: 4 },

  // Print Settings
  "print_settings.layer_height_mm": { label: "Layer Height", sectionId: "print_settings", guidedStep: 5, unit: "mm" },
  "print_settings.line_width_mm": { label: "Line Width", sectionId: "print_settings", guidedStep: 5, unit: "mm" },
  "print_settings.outer_wall_speed_mm_s": { label: "Outer Wall Speed", sectionId: "print_settings", guidedStep: 5, unit: "mm/s" },
  "print_settings.infill_speed_mm_s": { label: "Infill Speed", sectionId: "print_settings", guidedStep: 5, unit: "mm/s" },
  "print_settings.travel_speed_mm_s": { label: "Travel Speed", sectionId: "print_settings", guidedStep: 5, unit: "mm/s" },
  "print_settings.print_accel_mm_s2": { label: "Print Acceleration", sectionId: "print_settings", guidedStep: 5, unit: "mm/s²" },
};

const IGNORED_TOP_KEYS = new Set(["name", "description", "metadata"]);

function inferSectionFromPath(path: string): { sectionId: string; guidedStep: number } {
  const root = path.split(".")[0];
  if (root === "frame") return { sectionId: "frame", guidedStep: 1 };
  if (root === "gantry") return { sectionId: "gantry", guidedStep: 2 };
  if (root === "toolhead") return { sectionId: "toolhead", guidedStep: 3 };
  if (root === "hotend") return { sectionId: "hotend", guidedStep: 3 };
  if (root === "bed" || root === "z_axis") return { sectionId: "bed", guidedStep: 4 };
  if (root === "print_settings") return { sectionId: "print_settings", guidedStep: 5 };
  if (root === "faults" || root === "issues") return { sectionId: "issues", guidedStep: 5 };
  return { sectionId: "sim", guidedStep: 5 };
}

/** DSL unit suffixes (longest first) and the glyph shown after the value. */
const UNIT_SUFFIXES: Array<[string, string]> = [
  ["_mm3_s", "mm³/s"],
  ["_mm_s2", "mm/s²"],
  ["_mm_s", "mm/s"],
  ["_mpa", "MPa"],
  ["_deg", "°"],
  ["_pct", "%"],
  ["_hz", "Hz"],
  ["_um", "µm"],
  ["_mm", "mm"],
  ["_c", "°C"],
  ["_g", "g"],
  ["_n", "N"],
  ["_w", "W"],
  ["_a", "A"],
  ["_v", "V"],
];

/** Leaf keys too vague to stand alone ("Type" of what?): prefixed with their parent key. */
const GENERIC_LEAVES = new Set([
  "type",
  "id",
  "preset_id",
  "size",
  "material",
  "mode",
  "style",
  "profile",
  "model",
  "count",
  "enabled",
]);

function titleCase(text: string): string {
  return text.replace(/\b([a-z])/g, (m) => m.toUpperCase());
}

/** Readable label and unit for a path that has no KNOWN_FIELDS entry. */
function labelFromPath(path: string): { label: string; unit?: string } {
  const parts = path.split(".");
  let leaf = parts[parts.length - 1] ?? path;
  let unit: string | undefined;
  for (const [suffix, glyph] of UNIT_SUFFIXES) {
    if (leaf.endsWith(suffix) && leaf.length > suffix.length) {
      leaf = leaf.slice(0, -suffix.length);
      unit = glyph;
      break;
    }
  }
  let words = leaf;
  const parent = parts.length >= 3 ? parts[parts.length - 2] : undefined;
  if (parent && GENERIC_LEAVES.has(words)) words = `${parent}_${words === "preset_id" ? "preset" : words}`;
  return { label: titleCase(humanizeId(words)), unit };
}

/** Catalog id -> display name, keeping only ids whose name is the same in every list. */
function buildCatalogNames(catalog: CatalogResponse | null | undefined): Map<string, string> {
  const names = new Map<string, string>();
  const clashes = new Set<string>();
  if (!catalog) return names;
  for (const list of Object.values(catalog as unknown as Record<string, unknown>)) {
    if (!Array.isArray(list)) continue;
    for (const item of list) {
      if (!item || typeof item !== "object") continue;
      const { id, name } = item as { id?: unknown; name?: unknown };
      if (typeof id !== "string" || typeof name !== "string" || !name) continue;
      const prev = names.get(id);
      if (prev !== undefined && prev !== name) clashes.add(id);
      else names.set(id, name);
    }
  }
  for (const id of clashes) names.delete(id);
  return names;
}

function formatValue(val: unknown, unit?: string, names?: Map<string, string>): string {
  if (val === null || val === undefined || val === "") return "Default";
  if (typeof val === "boolean") return val ? "On" : "Off";
  if (typeof val === "number") {
    const rounded = Number.isInteger(val) ? String(val) : Number(val.toFixed(2)).toString();
    return unit ? `${rounded} ${unit}` : rounded;
  }
  if (typeof val === "string") {
    return names?.get(val) ?? titleCase(humanizeId(val));
  }
  if (Array.isArray(val)) {
    return val.map((item) => formatValue(item, undefined, names)).join(", ");
  }
  return "Custom";
}

function valuesEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a === "number" && typeof b === "number") {
    return Math.abs(a - b) < 1e-6;
  }
  if ((a === null || a === undefined) && (b === null || b === undefined)) {
    return true;
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((v, i) => valuesEqual(v, b[i]));
  }
  if (
    typeof a === "object" &&
    a !== null &&
    !Array.isArray(a) &&
    typeof b === "object" &&
    b !== null &&
    !Array.isArray(b)
  ) {
    const recA = a as Record<string, unknown>;
    const recB = b as Record<string, unknown>;
    const keysA = Object.keys(recA).filter((k) => recA[k] !== undefined);
    const keysB = Object.keys(recB).filter((k) => recB[k] !== undefined);
    if (keysA.length !== keysB.length) return false;
    return keysA.every((k) => Object.prototype.hasOwnProperty.call(recB, k) && valuesEqual(recA[k], recB[k]));
  }
  return false;
}

function walkDiff(
  cur: unknown,
  base: unknown,
  prefix: string,
  out: SpecChangeItem[],
  names: Map<string, string>
): void {
  if (valuesEqual(cur, base)) return;

  const isPlainObj = (v: unknown): v is Record<string, unknown> =>
    typeof v === "object" && v !== null && !Array.isArray(v);

  if (isPlainObj(cur) && isPlainObj(base)) {
    const keys = new Set([...Object.keys(cur), ...Object.keys(base)]);
    for (const k of keys) {
      if (!prefix && IGNORED_TOP_KEYS.has(k)) continue;
      const nextPath = prefix ? `${prefix}.${k}` : k;
      walkDiff(cur[k], base[k], nextPath, out, names);
    }
    return;
  }

  // Leaf or object/null transition
  const meta = KNOWN_FIELDS[prefix];
  const fallback = inferSectionFromPath(prefix);
  const derived = meta ? null : labelFromPath(prefix);
  const label = meta?.label ?? derived!.label;
  const unit = meta?.unit ?? derived?.unit;

  out.push({
    path: prefix,
    label,
    sectionId: meta?.sectionId ?? fallback.sectionId,
    guidedStep: meta?.guidedStep ?? fallback.guidedStep,
    fromText: formatValue(base, unit, names),
    toText: formatValue(cur, unit, names),
  });
}

/**
 * Returns a list of human-readable field differences between `current` and `baseline`.
 * With a catalog, hardware ids are shown by their catalog names.
 */
export function diffPrinterSpecs(
  current: PrinterSpecData | null,
  baseline: PrinterSpecData | null,
  catalog?: CatalogResponse | null
): SpecChangeItem[] {
  if (!current || !baseline) return [];
  const changes: SpecChangeItem[] = [];
  walkDiff(current, baseline, "", changes, buildCatalogNames(catalog));
  return changes;
}

/**
 * Returns a cloned PrinterSpecData with a single dot-path field reverted to its baseline value.
 */
export function revertSpecField(
  current: PrinterSpecData,
  baseline: PrinterSpecData,
  path: string
): PrinterSpecData {
  const next = JSON.parse(JSON.stringify(current)) as Record<string, unknown>;
  const parts = path.split(".");
  let baseCursor: unknown = baseline;
  for (const part of parts) {
    if (baseCursor && typeof baseCursor === "object" && part in (baseCursor as Record<string, unknown>)) {
      baseCursor = (baseCursor as Record<string, unknown>)[part];
    } else {
      baseCursor = undefined;
      break;
    }
  }

  let curCursor: Record<string, unknown> = next;
  for (let i = 0; i < parts.length - 1; i++) {
    const part = parts[i];
    if (!curCursor[part] || typeof curCursor[part] !== "object") {
      curCursor[part] = {};
    }
    curCursor = curCursor[part] as Record<string, unknown>;
  }

  const lastKey = parts[parts.length - 1];
  if (baseCursor === undefined) {
    delete curCursor[lastKey];
  } else {
    curCursor[lastKey] = JSON.parse(JSON.stringify(baseCursor));
  }
  return next as unknown as PrinterSpecData;
}

export function countChangesBySection(changes: SpecChangeItem[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const c of changes) {
    counts[c.sectionId] = (counts[c.sectionId] ?? 0) + 1;
  }
  return counts;
}

export function countChangesByGuidedStep(changes: SpecChangeItem[]): Record<number, number> {
  const counts: Record<number, number> = {};
  for (const c of changes) {
    counts[c.guidedStep] = (counts[c.guidedStep] ?? 0) + 1;
  }
  return counts;
}

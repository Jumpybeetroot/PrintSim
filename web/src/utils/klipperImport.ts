import { PrinterSpecData } from "../types";

export type KlipperFieldProvenance =
  | "config_imported"
  | "kit_default"
  | "auto_fitted"
  | "weighed"
  | "owner_entered";

export interface KlipperExtractedField {
  fieldPath: string;
  label: string;
  before: string;
  after: string;
  unit?: string;
  provenance: KlipperFieldProvenance;
  sourceSection: string | null;
  sourceKey: string | null;
  changed: boolean;
  appliedToSpec: boolean;
  note?: string;
}

export interface KlipperOmittedField {
  fieldPath: string;
  label: string;
  category: "config_absent" | "hardware_not_in_config" | "measurement_absent";
  fallbackProvenance: KlipperFieldProvenance;
  reason: string;
}

export interface ConfiguredAxisShaperPreview {
  axis: "x" | "y";
  shaperType: string | null;
  shaperFreqHz: number | null;
  dampingRatio: number | null;
  provenance: "config_imported";
  isMeasured: false;
}

export interface MeasuredAxisShaperPreview {
  axis: "x" | "y";
  recommendedShaper: string | null;
  recommendedFreqHz: number | null;
  provenance: "auto_fitted";
  isMeasured: true;
}

export interface KlipperImportPreview {
  baseSpecName: string;
  proposedSpec: PrinterSpecData;
  extractedFields: KlipperExtractedField[];
  configuredShaper: {
    present: boolean;
    provenance: "config_imported";
    isMeasured: false;
    x: ConfiguredAxisShaperPreview | null;
    y: ConfiguredAxisShaperPreview | null;
    note: string;
  };
  measuredResonance: {
    present: boolean;
    provenance: "auto_fitted";
    isMeasured: true;
    x: MeasuredAxisShaperPreview | null;
    y: MeasuredAxisShaperPreview | null;
  };
  omittedFields: KlipperOmittedField[];
  parsedSections: string[];
  warnings: string[];
}

const SAVE_CONFIG_BANNER_RE = /^\s*#\*#\s*<-+\s*SAVE_CONFIG\s*-+>\s*$/i;
const SECTION_RE = /^\s*\[([^\]]+)\]\s*$/;
const KV_RE = /^\s*([A-Za-z0-9_.-]+)\s*[:=]\s*(.*)$/;
const TMC_SECTION_RE = /^(tmc(?:2130|2208|2209|2240|2660|5160|4671))\s+(stepper_[xyz](?:\d+)?)$/i;

const KLIPPER_SHAPER_TO_PRINTSIM: Record<string, PrinterSpecData["kinematics"]["input_shaper"]> = {
  zv: "zv",
  mzv: "mzv",
  ei: "ei",
  "2hump_ei": "2hump_ei",
  "3hump_ei": "3hump_ei",
  zvdd: "zvdd",
  none: "none",
  smooth_zv: "kalico_smooth_zv",
  smooth_mzv: "kalico_smooth_mzv",
  smooth_ei: "kalico_smooth_ei",
  smooth_2hump_ei: "kalico_smooth_2hump_ei",
  smooth_zvd_ei: "kalico_smooth_zvd_ei",
  smooth_si: "kalico_smooth_si",
  smooth_flatness: "smooth_flatness",
  smooth_flatness_zvd: "smooth_flatness_zvd",
  smooth_flatness_ei: "smooth_flatness_ei",
};

const KLIPPER_ARCH_TO_PRINTSIM: Record<string, PrinterSpecData["architecture"]> = {
  corexy: "corexy",
  cartesian: "cartesian_bedslinger",
  corexz: "cartesian_bedslinger",
  delta: "delta",
};

const NON_CONFIG_HARDWARE_OMITTED: Array<{
  fieldPath: string;
  label: string;
  reason: string;
}> = [
  {
    fieldPath: "toolhead.total_mass_g",
    label: "Toolhead Mass",
    reason: "Physical toolhead mass is not stored in printer.cfg; weigh on a scale for 'weighed' provenance.",
  },
  {
    fieldPath: "gantry.belt.pretension_n",
    label: "Belt Pretension",
    reason: "Belt pretension is not stored in printer.cfg; measure via pluck frequency or tension gauge.",
  },
  {
    fieldPath: "gantry.belt.type",
    label: "Belt Width / Profile",
    reason: "Belt width/profile is not stored in printer.cfg; inherited from base preset.",
  },
  {
    fieldPath: "gantry.drive_mode",
    label: "Drive Mode (2WD / AWD)",
    reason: "Drive topology is not asserted from absent stepper sections; inherited from base preset.",
  },
  {
    fieldPath: "kinematics.xy_stepper.supply_voltage_v",
    label: "Motor Bus Supply Voltage",
    reason: "Motor bus voltage is not stored in printer.cfg; inherited from base preset.",
  },
  {
    fieldPath: "bed.mass_g",
    label: "Bed Mass",
    reason: "Physical bed mass is not stored in printer.cfg; inherited from base preset.",
  },
  {
    fieldPath: "frame.profile",
    label: "Frame Extrusion Profile",
    reason: "Frame extrusion profile is not stored in printer.cfg; inherited from base preset.",
  },
];

function stripInlineComment(raw: string): string {
  let out = raw;
  for (const marker of ["#", ";"]) {
    const idx = out.indexOf(marker);
    if (idx !== -1) out = out.slice(0, idx);
  }
  return out.trim();
}

function parseFloatStrict(raw: string | undefined): number | null {
  if (!raw) return null;
  const n = Number(raw.trim());
  return Number.isFinite(n) ? n : null;
}

/**
 * Parse Klipper `printer.cfg` text into normalized lowercase sections,
 * including `#*#` `SAVE_CONFIG` overrides at the bottom of the file.
 */
export function parseKlipperConfigSections(configText: string): {
  sections: Record<string, Record<string, string>>;
  sectionOrder: string[];
} {
  const sections: Record<string, Record<string, string>> = {};
  const sectionOrder: string[] = [];
  let currentSection: string | null = null;
  let inSaveConfig = false;

  const ensureSection = (sec: string) => {
    if (!sections[sec]) {
      sections[sec] = {};
      sectionOrder.push(sec);
    }
  };

  for (const rawLine of configText.split(/\r?\n/)) {
    let line = rawLine;
    if (SAVE_CONFIG_BANNER_RE.test(line)) {
      inSaveConfig = true;
      currentSection = null;
      continue;
    }
    if (inSaveConfig) {
      const trimmed = line.trim();
      if (!trimmed.startsWith("#*#")) continue;
      line = trimmed.slice(3).trim();
    } else {
      line = stripInlineComment(line);
    }
    if (!line) continue;

    const secMatch = SECTION_RE.exec(line);
    if (secMatch) {
      currentSection = secMatch[1].trim().replace(/\s+/g, " ").toLowerCase();
      ensureSection(currentSection);
      continue;
    }

    if (!currentSection) continue;
    const kvMatch = KV_RE.exec(line);
    if (!kvMatch) continue;
    const key = kvMatch[1].trim().toLowerCase();
    const val = kvMatch[2].trim();
    if (val !== "") {
      sections[currentSection][key] = val;
    }
  }

  return { sections, sectionOrder };
}

/**
 * Optional parser for Klipper `SHAPER_CALIBRATE` console output so measured
 * resonance frequencies stay strictly separate from `[input_shaper]` config values.
 */
export function parseMeasuredShaperConsole(text: string): {
  present: boolean;
  x: MeasuredAxisShaperPreview | null;
  y: MeasuredAxisShaperPreview | null;
} {
  if (!text.trim()) {
    return { present: false, x: null, y: null };
  }
  let x: MeasuredAxisShaperPreview | null = null;
  let y: MeasuredAxisShaperPreview | null = null;

  const recAxisRe =
    /Recommended\s+shaper_type_([xy])\s*=\s*([a-z0-9_]+)\s*,\s*shaper_freq_[xy]\s*=\s*(\d+(?:\.\d+)?)/gi;
  for (const m of text.matchAll(recAxisRe)) {
    const axis = m[1].toLowerCase() as "x" | "y";
    const entry: MeasuredAxisShaperPreview = {
      axis,
      recommendedShaper: m[2].toLowerCase(),
      recommendedFreqHz: Number(m[3]),
      provenance: "auto_fitted",
      isMeasured: true,
    };
    if (axis === "x") x = entry;
    else y = entry;
  }

  return {
    present: Boolean(x || y),
    x,
    y,
  };
}

function fmtNum(val: number | undefined | null, suffix = ""): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  const rounded = Number.isInteger(val) ? val.toLocaleString() : val.toFixed(2).replace(/\.?0+$/, "");
  return suffix ? `${rounded} ${suffix}` : rounded;
}

/**
 * Build a complete client-side Klipper `printer.cfg` import preview against
 * `baseSpec`, tagging every extracted field with `config_imported` vs `kit_default`,
 * separating configured `[input_shaper]` from measured resonance, and listing omitted fields.
 */
export function buildKlipperImportPreview(
  configText: string,
  baseSpec: PrinterSpecData,
  measuredConsoleText = ""
): KlipperImportPreview {
  const { sections, sectionOrder } = parseKlipperConfigSections(configText);
  const proposedSpec: PrinterSpecData = structuredClone(baseSpec);
  const extractedFields: KlipperExtractedField[] = [];
  const omittedFields: KlipperOmittedField[] = [];
  const warnings: string[] = [];

  const pushExtracted = (entry: KlipperExtractedField) => {
    extractedFields.push(entry);
  };

  const printerSec = sections["printer"] ?? {};

  // 1. Architecture
  const rawKin = printerSec["kinematics"]?.toLowerCase();
  if (rawKin) {
    const mappedArch = KLIPPER_ARCH_TO_PRINTSIM[rawKin];
    if (mappedArch) {
      const before = baseSpec.architecture;
      proposedSpec.architecture = mappedArch;
      pushExtracted({
        fieldPath: "architecture",
        label: "Architecture",
        before,
        after: mappedArch,
        provenance: "config_imported",
        sourceSection: "[printer]",
        sourceKey: "kinematics",
        changed: before !== mappedArch,
        appliedToSpec: true,
      });
    } else {
      warnings.push(`Unsupported Klipper kinematics "${rawKin}"; keeping base architecture "${baseSpec.architecture}".`);
    }
  } else {
    omittedFields.push({
      fieldPath: "architecture",
      label: "Architecture",
      category: "config_absent",
      fallbackProvenance: "kit_default",
      reason: "kinematics was not found in [printer]; keeping base preset architecture.",
    });
  }

  // 2. Motion limits ([printer])
  const maxVel = parseFloatStrict(printerSec["max_velocity"]);
  if (maxVel !== null && maxVel > 0) {
    const before = baseSpec.kinematics.max_velocity_mm_s;
    proposedSpec.kinematics.max_velocity_mm_s = maxVel;
    pushExtracted({
      fieldPath: "kinematics.max_velocity_mm_s",
      label: "Max Velocity",
      before: fmtNum(before, "mm/s"),
      after: fmtNum(maxVel, "mm/s"),
      unit: "mm/s",
      provenance: "config_imported",
      sourceSection: "[printer]",
      sourceKey: "max_velocity",
      changed: Math.abs(before - maxVel) > 1e-6,
      appliedToSpec: true,
    });
  } else {
    omittedFields.push({
      fieldPath: "kinematics.max_velocity_mm_s",
      label: "Max Velocity",
      category: "config_absent",
      fallbackProvenance: "kit_default",
      reason: "max_velocity not found in [printer]; keeping base preset value.",
    });
  }

  const maxAccel = parseFloatStrict(printerSec["max_accel"]);
  if (maxAccel !== null && maxAccel > 0) {
    const before = baseSpec.kinematics.max_accel_mm_s2;
    proposedSpec.kinematics.max_accel_mm_s2 = maxAccel;
    pushExtracted({
      fieldPath: "kinematics.max_accel_mm_s2",
      label: "Configured max acceleration",
      before: fmtNum(before, "mm/s²"),
      after: fmtNum(maxAccel, "mm/s²"),
      unit: "mm/s²",
      provenance: "config_imported",
      sourceSection: "[printer]",
      sourceKey: "max_accel",
      changed: Math.abs(before - maxAccel) > 1e-6,
      appliedToSpec: true,
    });
  } else {
    omittedFields.push({
      fieldPath: "kinematics.max_accel_mm_s2",
      label: "Configured max acceleration",
      category: "config_absent",
      fallbackProvenance: "kit_default",
      reason: "max_accel not found in [printer]; keeping base preset value.",
    });
  }

  const scv = parseFloatStrict(printerSec["square_corner_velocity"]);
  if (scv !== null && scv > 0) {
    const before = baseSpec.kinematics.square_corner_velocity_mm_s;
    proposedSpec.kinematics.square_corner_velocity_mm_s = scv;
    pushExtracted({
      fieldPath: "kinematics.square_corner_velocity_mm_s",
      label: "Square Corner Velocity",
      before: fmtNum(before, "mm/s"),
      after: fmtNum(scv, "mm/s"),
      unit: "mm/s",
      provenance: "config_imported",
      sourceSection: "[printer]",
      sourceKey: "square_corner_velocity",
      changed: Math.abs(before - scv) > 1e-6,
      appliedToSpec: true,
    });
  }

  // 3. Build volume from [stepper_x/y/z] position_max
  const sx = sections["stepper_x"] ?? {};
  const sy = sections["stepper_y"] ?? {};
  const sz = sections["stepper_z"] ?? {};
  const posMaxX = parseFloatStrict(sx["position_max"]);
  const posMaxY = parseFloatStrict(sy["position_max"]);
  const posMaxZ = parseFloatStrict(sz["position_max"]);
  if (posMaxX !== null || posMaxY !== null || posMaxZ !== null) {
    const prevVol = baseSpec.kinematics.build_volume_mm ?? [
      baseSpec.frame.width_mm,
      baseSpec.frame.depth_mm,
      baseSpec.frame.height_mm,
    ];
    const nextVol: [number, number, number] = [
      posMaxX ?? prevVol[0],
      posMaxY ?? prevVol[1],
      posMaxZ ?? prevVol[2],
    ];
    proposedSpec.kinematics.build_volume_mm = nextVol;
    pushExtracted({
      fieldPath: "kinematics.build_volume_mm",
      label: "Build Volume",
      before: `${Math.round(prevVol[0])}×${Math.round(prevVol[1])}×${Math.round(prevVol[2])} mm`,
      after: `${Math.round(nextVol[0])}×${Math.round(nextVol[1])}×${Math.round(nextVol[2])} mm`,
      unit: "mm",
      provenance: "config_imported",
      sourceSection: "[stepper_x/y/z]",
      sourceKey: "position_max",
      changed:
        prevVol[0] !== nextVol[0] || prevVol[1] !== nextVol[1] || prevVol[2] !== nextVol[2],
      appliedToSpec: true,
    });
  } else {
    omittedFields.push({
      fieldPath: "kinematics.build_volume_mm",
      label: "Build Volume",
      category: "config_absent",
      fallbackProvenance: "kit_default",
      reason: "position_max not found in [stepper_x/y/z]; keeping base preset build volume.",
    });
  }

  // 4. Pulley teeth from [stepper_x] rotation_distance (2mm pitch GT2)
  const rotDistX = parseFloatStrict(sx["rotation_distance"]);
  if (rotDistX !== null && rotDistX >= 24 && rotDistX <= 120) {
    const inferredTeeth = Math.round(rotDistX / 2);
    const before = baseSpec.gantry.belt.pulley_teeth;
    proposedSpec.gantry.belt.pulley_teeth = inferredTeeth;
    pushExtracted({
      fieldPath: "gantry.belt.pulley_teeth",
      label: "Pulley Teeth (2GT)",
      before: `${before}T`,
      after: `${inferredTeeth}T`,
      unit: "teeth",
      provenance: "config_imported",
      sourceSection: "[stepper_x]",
      sourceKey: "rotation_distance",
      changed: before !== inferredTeeth,
      appliedToSpec: true,
      note: `Inferred from rotation_distance = ${rotDistX} mm assuming 2 mm pitch.`,
    });
  }

  // 5. TMC XY run_current
  let xyCurrent: { value: number; section: string } | null = null;
  for (const secName of sectionOrder) {
    const m = TMC_SECTION_RE.exec(secName);
    if (!m) continue;
    const stepper = m[2].toLowerCase();
    if (stepper === "stepper_x" || stepper === "stepper_y") {
      const val = parseFloatStrict(sections[secName]["run_current"]);
      if (val !== null && val > 0) {
        xyCurrent = { value: val, section: `[${secName}]` };
        break;
      }
    }
  }
  if (xyCurrent) {
    const before =
      baseSpec.kinematics.xy_stepper.run_current_a ?? baseSpec.kinematics.xy_stepper.rated_current_a;
    proposedSpec.kinematics.xy_stepper.run_current_a = xyCurrent.value;
    pushExtracted({
      fieldPath: "kinematics.xy_stepper.run_current_a",
      label: "XY Motor Run Current",
      before: fmtNum(before, "A"),
      after: fmtNum(xyCurrent.value, "A"),
      unit: "A",
      provenance: "config_imported",
      sourceSection: xyCurrent.section,
      sourceKey: "run_current",
      changed: Math.abs(before - xyCurrent.value) > 1e-4,
      appliedToSpec: true,
    });
  } else {
    omittedFields.push({
      fieldPath: "kinematics.xy_stepper.run_current_a",
      label: "XY Motor Run Current",
      category: "config_absent",
      fallbackProvenance: "kit_default",
      reason: "No [tmc* stepper_x/y] run_current found; keeping base preset motor current.",
    });
  }

  // 6. Extruder nozzle_diameter & filament_diameter
  const extSec = sections["extruder"] ?? {};
  const nozzleDia = parseFloatStrict(extSec["nozzle_diameter"]);
  if (nozzleDia !== null && nozzleDia > 0) {
    const before = baseSpec.toolhead.hotend.nozzle_diameter_mm;
    proposedSpec.toolhead.hotend.nozzle_diameter_mm = nozzleDia;
    pushExtracted({
      fieldPath: "toolhead.hotend.nozzle_diameter_mm",
      label: "Nozzle Diameter",
      before: fmtNum(before, "mm"),
      after: fmtNum(nozzleDia, "mm"),
      unit: "mm",
      provenance: "config_imported",
      sourceSection: "[extruder]",
      sourceKey: "nozzle_diameter",
      changed: Math.abs(before - nozzleDia) > 1e-4,
      appliedToSpec: true,
    });
  }
  const filDia = parseFloatStrict(extSec["filament_diameter"]);
  if (filDia !== null && filDia > 0) {
    const before = baseSpec.toolhead.extruder.filament_diameter_mm;
    proposedSpec.toolhead.extruder.filament_diameter_mm = filDia;
    pushExtracted({
      fieldPath: "toolhead.extruder.filament_diameter_mm",
      label: "Filament Diameter",
      before: fmtNum(before, "mm"),
      after: fmtNum(filDia, "mm"),
      unit: "mm",
      provenance: "config_imported",
      sourceSection: "[extruder]",
      sourceKey: "filament_diameter",
      changed: Math.abs(before - filDia) > 1e-4,
      appliedToSpec: true,
    });
  }

  // 7. Configured [input_shaper] — strictly marked config_imported, isMeasured = false
  const isSec = sections["input_shaper"] ?? {};
  const shaperTypeShared = isSec["shaper_type"]?.toLowerCase() ?? null;
  const shaperTypeX = isSec["shaper_type_x"]?.toLowerCase() ?? shaperTypeShared;
  const shaperTypeY = isSec["shaper_type_y"]?.toLowerCase() ?? shaperTypeShared;
  const configuredFrequency = (axis: "x" | "y", type: string | null) => {
    const smoother = type === null || type.startsWith("smooth_");
    const shaper = isSec["shaper_freq_" + axis];
    return parseFloatStrict(smoother
      ? isSec["smoother_freq_" + axis] ?? shaper ?? isSec.smoother_freq ?? isSec.shaper_freq
      : shaper ?? isSec.shaper_freq);
  };
  const shaperFreqX = configuredFrequency("x", shaperTypeX);
  const shaperFreqY = configuredFrequency("y", shaperTypeY);
  const dampX = parseFloatStrict(isSec["damping_ratio_x"] ?? isSec.damping_ratio);
  const dampY = parseFloatStrict(isSec["damping_ratio_y"] ?? isSec.damping_ratio);

  const configuredX: ConfiguredAxisShaperPreview | null =
    shaperTypeX || shaperFreqX !== null
      ? {
          axis: "x",
          shaperType: shaperTypeX,
          shaperFreqHz: shaperFreqX,
          dampingRatio: dampX,
          provenance: "config_imported",
          isMeasured: false,
        }
      : null;
  const configuredY: ConfiguredAxisShaperPreview | null =
    shaperTypeY || shaperFreqY !== null
      ? {
          axis: "y",
          shaperType: shaperTypeY,
          shaperFreqHz: shaperFreqY,
          dampingRatio: dampY,
          provenance: "config_imported",
          isMeasured: false,
        }
      : null;

  const configuredPresent = Boolean(configuredX || configuredY);
  const chosenShaperRaw = shaperTypeY ?? shaperTypeX ?? shaperTypeShared;
  if (chosenShaperRaw && KLIPPER_SHAPER_TO_PRINTSIM[chosenShaperRaw]) {
    const mappedShaper = KLIPPER_SHAPER_TO_PRINTSIM[chosenShaperRaw];
    const before = baseSpec.kinematics.input_shaper;
    proposedSpec.kinematics.input_shaper = mappedShaper;
    pushExtracted({
      fieldPath: "kinematics.input_shaper",
      label: "Configured Input Shaper",
      before: before.toUpperCase(),
      after: mappedShaper.toUpperCase(),
      provenance: "config_imported",
      sourceSection: "[input_shaper]",
      sourceKey: isSec["shaper_type_y"]
        ? "shaper_type_y"
        : isSec["shaper_type_x"]
          ? "shaper_type_x"
          : "shaper_type",
      changed: before !== mappedShaper,
      appliedToSpec: true,
      note: "Configured shaper type from printer.cfg (not a measured resonance).",
    });
  }

  // 8. Measured resonance (only from explicit SHAPER_CALIBRATE console export)
  const measured = parseMeasuredShaperConsole(measuredConsoleText);
  if (!measured.present) {
    omittedFields.push({
      fieldPath: "measured_resonance",
      label: "Measured Resonance (ADXL / SHAPER_CALIBRATE)",
      category: "measurement_absent",
      fallbackProvenance: "kit_default",
      reason:
        "No measured resonance export provided. Configured [input_shaper] frequencies are NOT treated as measured peaks.",
    });
  }

  // 9. Hardware-evidence fields that printer.cfg never stores (kept as kit_default)
  for (const hw of NON_CONFIG_HARDWARE_OMITTED) {
    omittedFields.push({
      fieldPath: hw.fieldPath,
      label: hw.label,
      category: "hardware_not_in_config",
      fallbackProvenance: "kit_default",
      reason: hw.reason,
    });
  }

  if (sectionOrder.length === 0 && configText.trim().length > 0) {
    warnings.push("No [section] headers detected — paste a valid Klipper printer.cfg.");
  }

  return {
    baseSpecName: baseSpec.name,
    proposedSpec,
    extractedFields,
    configuredShaper: {
      present: configuredPresent,
      provenance: "config_imported",
      isMeasured: false,
      x: configuredX,
      y: configuredY,
      note: "Configured [input_shaper] values reflect what is saved in printer.cfg, not a direct accelerometer resonance measurement.",
    },
    measuredResonance: {
      present: measured.present,
      provenance: "auto_fitted",
      isMeasured: true,
      x: measured.x,
      y: measured.y,
    },
    omittedFields,
    parsedSections: sectionOrder,
    warnings,
  };
}

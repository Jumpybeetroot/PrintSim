import { StudioMode } from "./studioStorage";

export interface SettingsSearchItem {
  id: string;
  label: string;
  description: string;
  keywords: string[];
  sectionId: string;
  sectionLabel: string;
  guidedStep?: number;
  /** Mode needed by the full editor. Guided may expose a dedicated control directly. */
  minMode: StudioMode;
  /** Existing input or group label. Guided renders separate controls. */
  controlId?: string;
  guidedControlId?: string;
  /** Optional label text fragment to locate inside the section card */
  labelMatch?: string;
}

export interface SettingsSearchResult extends SettingsSearchItem {
  score: number;
  requiresModeUpgrade: boolean;
}

const MODE_RANK: Record<StudioMode, number> = {
  guided: 0,
  standard: 1,
  engineer: 2,
};

export const SETTINGS_SEARCH_INDEX: SettingsSearchItem[] = [
  // Frame
  {
    id: "frame-size",
    guidedControlId: "gw-frame-w",
    controlId: "df-width-mm-4",
    label: "Frame Dimensions (Width / Depth / Height)",
    description: "Build volume and overall frame footprint",
    keywords: ["size", "width", "depth", "height", "build volume", "300", "350", "250"],
    sectionId: "frame",
    sectionLabel: "Frame",
    guidedStep: 1,
    minMode: "guided",
    labelMatch: "Width",
  },
  {
    id: "frame-profile",
    guidedControlId: "gw-frame-profile",
    controlId: "df-frame-profile-10",
    label: "Frame Extrusion Profile",
    description: "2020, 3030, 4040 aluminum extrusions or steel tube",
    keywords: ["extrusion", "2020", "3030", "4040", "2040", "profile", "aluminum", "stiffness"],
    sectionId: "frame",
    sectionLabel: "Frame",
    guidedStep: 1,
    minMode: "guided",
    labelMatch: "Frame Profile",
  },
  {
    id: "frame-bracing",
    guidedControlId: "gw-frame-bracing",
    controlId: "df-bracing-14",
    label: "Frame Bracing & Gussets",
    description: "Corner gussets, diagonal braces, top/front bent-Al braces",
    keywords: ["brace", "bracing", "gusset", "diagonal", "top brace", "front brace", "corner", "bent"],
    sectionId: "frame",
    sectionLabel: "Frame",
    guidedStep: 1,
    minMode: "guided",
    labelMatch: "Bracing",
  },
  {
    id: "frame-panels",
    guidedControlId: "gw-panels-q-label",
    controlId: "df-panel-mounting-19",
    label: "Enclosure Panels & Mounting",
    description: "Panel materials, clip-in enclosures, and bolted aluminum panels",
    keywords: ["enclosure", "panel", "acrylic", "polycarbonate", "acm", "dibond", "aluminum", "aluminium", "bolted", "shear"],
    sectionId: "frame",
    sectionLabel: "Frame",
    guidedStep: 1,
    minMode: "guided",
    labelMatch: "Panel",
  },
  {
    id: "frame-feet",
    guidedControlId: "gw-feet-type",
    controlId: "df-benchtop-feet-23",
    label: "Frame Feet & Bench Isolation",
    description: "Rubber feet, bolted to bench, anti-vibration pads, paver on foam, suspended lines",
    keywords: [
      "feet",
      "rubber",
      "paver",
      "foam",
      "isolation",
      "bench",
      "bolted",
      "wobble",
      "hula",
      "suspended",
      "hanging",
      "paracord",
    ],
    sectionId: "frame",
    sectionLabel: "Frame",
    guidedStep: 1,
    minMode: "guided",
    labelMatch: "Feet",
  },
  {
    id: "frame-chamber",
    guidedControlId: "gw-chamber-q-label",
    controlId: "df-chamber-temp-c-22",
    label: "Chamber Temperature & Heater",
    description: "Active chamber heating and thermal soak temperature",
    keywords: ["chamber", "temp", "heater", "abs", "asa", "warp", "insulation"],
    sectionId: "frame",
    sectionLabel: "Frame",
    guidedStep: 1,
    minMode: "guided",
    labelMatch: "Chamber",
  },
  {
    id: "frame-fill",
    guidedControlId: "gw-extrusion-fill",
    controlId: "df-extrusion-cavity-filling-18",
    label: "Extrusion Damping Fill",
    description: "Sand, epoxy granite, or steel shot inside frame extrusions",
    keywords: ["sand", "epoxy", "granite", "fill", "damping", "ballast", "mass"],
    sectionId: "frame",
    sectionLabel: "Frame",
    guidedStep: 1,
    minMode: "engineer",
    labelMatch: "Fill",
  },

  // Gantry & Motion
  {
    id: "gantry-kit",
    label: "Gantry Hardware Kit",
    description: "Change the gantry package and its compatible parts",
    keywords: ["kit", "hardware", "monolith", "gantry"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    guidedStep: 2,
    minMode: "guided",
    guidedControlId: "gw-gantry-kit",
    controlId: "dp-gantry-hardware-kit",
  },
  {
    id: "gantry-acceleration",
    label: "Maximum acceleration (mm/s²)",
    description: "Configured acceleration limit in the model. The goal is set separately in Guided.",
    keywords: ["max accel", "acceleration", "configured", "mm/s2", "max_accel"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    minMode: "standard",
    controlId: "dp-max-accel-mm-s-11",
  },
  {
    id: "gantry-velocity",
    label: "Maximum velocity (mm/s)",
    description: "Configured speed limit for XY moves",
    keywords: ["speed", "max velocity", "mm/s", "max_velocity"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    minMode: "standard",
    controlId: "dp-max-vel-mm-s-10",
  },
  {
    id: "gantry-drive",
    guidedControlId: "gw-drive-mode-label",
    label: "Drive Mode (2WD vs AWD)",
    description: "2-motor CoreXY vs 4-motor All-Wheel Drive",
    keywords: ["awd", "2wd", "4wd", "monolith", "drive", "motors", "belt", "corexy"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    guidedStep: 2,
    minMode: "guided",
    labelMatch: "Drive",
  },
  {
    id: "gantry-belt-type",
    guidedControlId: "gw-belt-type",
    controlId: "dp-belt-type-4",
    label: "Belt Type & Width",
    description: "6 mm, 9 mm, 10 mm, 12 mm Gates 2GT, EPDM, steel-core",
    keywords: ["belt", "2gt", "gates", "6mm", "9mm", "10mm", "12mm", "epdm", "width", "stiffness"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    guidedStep: 2,
    minMode: "guided",
    labelMatch: "Belt Type",
  },
  {
    id: "gantry-belt-tension",
    guidedControlId: "gw-belt-tension",
    controlId: "dp-belt-tension-n-6",
    label: "Belt Tension (N / Hz)",
    description: "Belt preload tension and target pluck frequency",
    keywords: ["tension", "pluck", "hz", "110hz", "newton", "loose", "tight", "belt"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    guidedStep: 2,
    minMode: "guided",
    labelMatch: "Tension",
  },
  {
    id: "gantry-x-beam",
    guidedControlId: "gw-x-beam",
    controlId: "dp-x-beam-profile-2",
    label: "X Gantry Beam & Material",
    description: "2020 aluminum, hollow carbon tube, titanium, steel X beam",
    keywords: ["x beam", "gantry", "carbon", "tube", "titanium", "aluminum", "weight", "beam"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    guidedStep: 2,
    minMode: "guided",
    labelMatch: "X Beam",
  },
  {
    id: "gantry-rails",
    guidedControlId: "gw-x-rail",
    controlId: "dp-x-rail-profile-16",
    label: "Linear Rails (MGN9 / MGN12 / Preload)",
    description: "X and Y rail size, carriage block, and preload grade (Z0/Z1/Z2)",
    keywords: ["rail", "mgn9", "mgn12", "mgn15", "linear", "preload", "carriage", "hiwin"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    guidedStep: 2,
    minMode: "guided",
    labelMatch: "Rail",
  },
  {
    id: "gantry-motors",
    guidedControlId: "gw-motor-model",
    controlId: "dp-motor-model-7",
    label: "XY Stepper Motors & Voltage (24V / 48V)",
    description: "Motor model (LDO Speedy Power, Kraken, etc.), run current, bus voltage",
    keywords: ["motor", "stepper", "ldo", "24v", "48v", "voltage", "current", "tmc", "5160", "2209", "torque"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    guidedStep: 2,
    minMode: "guided",
    labelMatch: "Motor",
  },
  {
    id: "gantry-brackets",
    guidedControlId: "gw-bracket-material",
    controlId: "dp-gantry-brackets-preset",
    label: "Gantry Mount / Bracket Material",
    description: "Printed ABS, CF nylon, or CNC 6061/7075 aluminum gantry mounts",
    keywords: ["bracket", "mount", "cnc", "abs", "pa12", "cf", "aluminum", "printed", "flex"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    guidedStep: 2,
    minMode: "guided",
    labelMatch: "Bracket",
  },
  {
    id: "gantry-shaper",
    guidedControlId: "gw-input-shaper",
    controlId: "dp-input-shaper-12",
    label: "Input Shaper (ZV / MZV / EI)",
    description: "Standard Klipper input shapers (Auto, ZV, MZV, EI, 2HUMP_EI, 3HUMP_EI)",
    keywords: ["shaper", "input shaper", "zv", "mzv", "ei", "ringing"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    guidedStep: 2,
    minMode: "guided",
    labelMatch: "Shaper",
  },
  {
    id: "gantry-kalico-foc",
    label: "Kalico Smoothers, FOC & Resonance Test",
    description: "Experimental Kalico smooth_flatness, FOC servo / Ouroboros AWD sync, and Shake&Tune test settings",
    keywords: ["kalico", "foc", "ouroboros", "flatness", "tmc4671", "resonance test", "accel per hz", "pulse only", "rms speed", "shaketune"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    minMode: "standard",
    labelMatch: "Kalico / FOC",
  },
  {
    id: "gantry-pulleys",
    guidedControlId: "gw-pulley-teeth",
    label: "Pulley Teeth & Idlers",
    description: "16T / 20T / 24T drive pulleys and bearing stack idlers",
    keywords: ["pulley", "20t", "24t", "16t", "idler", "teeth", "bearing"],
    sectionId: "gantry",
    sectionLabel: "Gantry",
    guidedStep: 2,
    minMode: "guided",
    labelMatch: "Pulley",
  },

  // Toolhead & Hotend
  {
    id: "toolhead-preset",
    guidedControlId: "gw-toolhead-preset",
    controlId: "dp-toolhead-preset-35",
    label: "Toolhead Preset",
    description: "StealthBurner, Dragon Burner, XOL, Archetype, VzPrinthead, etc.",
    keywords: ["toolhead", "stealthburner", "dragon burner", "xol", "vz", "archetype", "a4t", "weight", "mass"],
    sectionId: "toolhead",
    sectionLabel: "Toolhead",
    guidedStep: 3,
    minMode: "guided",
    labelMatch: "Toolhead",
  },
  {
    id: "toolhead-extruder",
    guidedControlId: "gw-extruder-preset",
    controlId: "dp-extruder-preset",
    label: "Extruder (Direct / Bowden)",
    description: "Orbiter, Sherpa Mini, Galileo 2, WWG2, BFE Bowden, Vz-HextrudORT",
    keywords: ["extruder", "orbiter", "sherpa", "galileo", "bowden", "direct drive", "wwg2", "bfe", "filament"],
    sectionId: "toolhead",
    sectionLabel: "Toolhead",
    guidedStep: 3,
    minMode: "guided",
    labelMatch: "Extruder",
  },
  {
    id: "toolhead-cooling",
    guidedControlId: "gw-cooling-mode-label",
    controlId: "dp-cooling-fan-cfm-47",
    label: "Part Cooling Fan / CPAP",
    description: "Dual 5015, 4010, CPAP remote blower, overhang cooling capacity",
    keywords: ["fan", "cooling", "cpap", "5015", "4010", "blower", "overhang", "duct"],
    sectionId: "hotend",
    sectionLabel: "Hotend",
    guidedStep: 3,
    minMode: "guided",
    labelMatch: "Cooling",
  },
  {
    id: "toolhead-probe",
    guidedControlId: "gw-z-probe",
    controlId: "dp-z-probe-carriage-interface-36",
    label: "Bed Probe (Tap / Beacon / Cartographer / Inductive)",
    description: "Z probe type and carriage stiffness impact (e.g. Voron Tap flex)",
    keywords: ["probe", "tap", "voron tap", "beacon", "cartographer", "klicky", "inductive", "bltouch"],
    sectionId: "toolhead",
    sectionLabel: "Toolhead",
    guidedStep: 3,
    minMode: "guided",
    labelMatch: "Probe",
  },
  {
    id: "hotend-preset",
    guidedControlId: "gw-hotend-preset",
    controlId: "dp-hotend-preset-45",
    label: "Hotend Model",
    description: "Rapido, Dragon UHF, Goliath, Chube, Revo, Bambu, Phaetus",
    keywords: ["hotend", "rapido", "dragon", "goliath", "chube", "revo", "flow", "melt", "volumetric"],
    sectionId: "hotend",
    sectionLabel: "Hotend",
    guidedStep: 3,
    minMode: "guided",
    labelMatch: "Hotend",
  },
  {
    id: "hotend-nozzle",
    guidedControlId: "gw-nozzle-size",
    controlId: "dp-nozzle-dia-mm-46",
    label: "Nozzle Size & Material",
    description: "0.25–1.0 mm nozzle diameter, brass, CHT, hardened steel, tungsten",
    keywords: ["nozzle", "0.4", "0.6", "0.8", "cht", "brass", "hardened", "tungsten", "flow"],
    sectionId: "hotend",
    sectionLabel: "Hotend",
    guidedStep: 3,
    minMode: "guided",
    labelMatch: "Nozzle",
  },
  {
    id: "hotend-heater",
    guidedControlId: "gw-heater-w",
    controlId: "dp-heater-power-w-51",
    label: "Hotend Heater Power (W)",
    description: "Cartridge or ceramic heater wattage (40W–150W)",
    keywords: ["heater", "watt", "power", "ceramic", "cartridge", "thermal"],
    sectionId: "hotend",
    sectionLabel: "Hotend",
    guidedStep: 3,
    minMode: "engineer",
    labelMatch: "Heater",
  },

  // Bed & Z
  {
    id: "bed-z-drive",
    guidedControlId: "gw-z-drive",
    controlId: "db-field-9",
    label: "Z-Axis Architecture (QGL / 3-Point / Leadscrew / Belt)",
    description: "Flying gantry vs Trident 3-point vs cantilevered bed",
    keywords: ["z axis", "qgl", "trident", "leadscrew", "belt z", "flying gantry", "z drive"],
    sectionId: "bed",
    sectionLabel: "Bed",
    guidedStep: 4,
    minMode: "guided",
    labelMatch: "Z Drive",
  },
  {
    id: "bed-plate",
    guidedControlId: "gw-bed-thickness",
    controlId: "db-plate-thickness-mm-6",
    label: "Bed Plate Thickness & Material",
    description: "MIC-6 cast aluminum thickness, thermal taco warp, flatness",
    keywords: ["bed", "plate", "mic6", "cast", "thickness", "warp", "taco", "flatness", "aluminum"],
    sectionId: "bed",
    sectionLabel: "Bed",
    guidedStep: 4,
    minMode: "guided",
    labelMatch: "Plate",
  },
  {
    id: "bed-temp",
    guidedControlId: "gw-bed-temp",
    controlId: "db-bed-temp-c-1",
    label: "Bed Temperature & Heater",
    description: "Bed target temperature and AC/DC silicone heater wattage",
    keywords: ["bed temp", "bed heater", "silicone", "ac heater", "110c", "60c"],
    sectionId: "bed",
    sectionLabel: "Bed",
    guidedStep: 4,
    minMode: "guided",
    labelMatch: "Bed Temp",
  },

  // Print Settings
  {
    id: "print-settings",
    controlId: "dp-print-settings-preset",
    label: "Printed Parts & Slicer Settings",
    description: "Select a custom print profile to change structural walls, infill and layer height",
    keywords: ["print profile", "layer height", "wall", "infill", "shell", "print settings"],
    sectionId: "print_settings",
    sectionLabel: "Print",
    guidedStep: 5,
    minMode: "standard",
    labelMatch: "Layer Height",
  },

  // Engineer-only sections
  {
    id: "gcode-editor",
    label: "G-code editor",
    description: "Try an example or open a sliced file and simulate the print",
    keywords: ["gcode", "slicer", "file", "import", "preview"],
    sectionId: "gcode",
    sectionLabel: "G-code",
    minMode: "engineer",
  },
  {
    id: "faults-section",
    label: "Assembly Faults & Imperfections",
    description: "Inject loose bolts, uneven belt tension, frame skew, binding rails",
    keywords: ["fault", "loose", "skew", "binding", "diagnostic", "imperfection", "misalignment"],
    sectionId: "issues",
    sectionLabel: "Faults",
    minMode: "engineer",
  },
  {
    id: "move-head-position",
    label: "Move Head / Nozzle Position & Collision Check",
    description: "Jog the nozzle across X, Y, Z to check clearances, collisions, and input shaper by bed location",
    keywords: ["move", "head", "toolhead", "gantry", "nozzle", "position", "jog", "collision", "clearance", "corner", "shaper", "coordinates"],
    sectionId: "viewport_head_pos",
    sectionLabel: "3D View",
    minMode: "guided",
  },
  {
    id: "sim-settings",
    label: "Panel Shell Mesh (MITC4)",
    description: "Enclosure panel FEA shell mesh density (2×2 to 8×8 per bay)",
    keywords: ["mesh", "mitc4", "panel", "fea", "sim", "solver"],
    sectionId: "sim",
    sectionLabel: "Sim",
    minMode: "engineer",
  },
];

export function searchSettings(
  rawQuery: string,
  currentMode: StudioMode
): SettingsSearchResult[] {
  const q = rawQuery.trim().toLowerCase();
  const tokens = q.split(/\s+/).filter(Boolean);
  const currentRank = MODE_RANK[currentMode];

  const results: SettingsSearchResult[] = [];
  for (const item of SETTINGS_SEARCH_INDEX) {
    let score = 0;
    const minMode = currentMode === "guided" && item.guidedControlId ? "guided" : item.minMode;
    if (tokens.length === 0) {
      // Default suggestions prioritize items accessible in the current mode
      score = MODE_RANK[minMode] <= currentRank ? 10 : 4;
    } else {
      const labelLower = item.label.toLowerCase();
      const descLower = item.description.toLowerCase();
      const secLower = item.sectionLabel.toLowerCase();
      const kwJoined = item.keywords.join(" ").toLowerCase();

      let matchedAll = true;
      for (const tok of tokens) {
        if (labelLower.startsWith(tok)) {
          score += 40;
        } else if (labelLower.includes(tok)) {
          score += 25;
        } else if (item.keywords.some((k) => k.toLowerCase().startsWith(tok))) {
          score += 20;
        } else if (kwJoined.includes(tok)) {
          score += 14;
        } else if (secLower.includes(tok)) {
          score += 10;
        } else if (descLower.includes(tok)) {
          score += 6;
        } else {
          matchedAll = false;
          break;
        }
      }
      if (!matchedAll) continue;
    }

    const requiresModeUpgrade = MODE_RANK[minMode] > currentRank;
    if (!requiresModeUpgrade) {
      score += 5;
    }
    results.push({ ...item, minMode, score, requiresModeUpgrade });
  }

  results.sort((a, b) => b.score - a.score || a.label.localeCompare(b.label));
  return results.slice(0, 12);
}

/**
 * Finds the matching section/control in the Design panel, expands any collapsed
 * ancestor <details> accordions, scrolls into view, and pulses a highlight.
 */
export function jumpToSettingInDom(
  sectionId: string,
  labelMatch?: string,
  controlId?: string
): boolean {
  if (sectionId === "viewport_head_pos") {
    const trigger = document.querySelector<HTMLButtonElement>(
      '[data-head-pos-control="viewport"] > button'
    );
    if (!trigger) return false;
    if (trigger.getAttribute("aria-expanded") !== "true") {
      trigger.click();
    }
    trigger.focus({ preventScroll: true });
    trigger.classList.remove("search-target-pulse");
    void trigger.offsetWidth;
    trigger.classList.add("search-target-pulse");
    window.setTimeout(() => trigger.classList.remove("search-target-pulse"), 1600);
    return true;
  }

  const sectionEl = document.querySelector<HTMLElement>(
    `[data-design-section="${sectionId}"]`
  );
  if (!sectionEl) return false;

  if (controlId && jumpToControl(sectionEl, controlId)) return true;

  if (labelMatch) {
    const needle = labelMatch.toLowerCase();
    const labels = sectionEl.querySelectorAll<HTMLElement>("label, summary");
    const match = Array.from(labels).find((el) =>
      (el.textContent ?? "").toLowerCase().includes(needle)
    );
    if (match) return revealSetting(match);
  }
  return revealSetting(sectionEl);
}

/** Prefer the actual field to a partial text match, including inside closed disclosures. */
export function jumpToControl(scope: HTMLElement, id: string): boolean {
  const control = document.getElementById(id);
  if (!control || !scope.contains(control)) return false;
  return revealSetting(control);
}

function revealSetting(element: HTMLElement): boolean {
  const row = element.closest<HTMLElement>(".field-row, .slider-row") ?? element;
  for (let cursor: HTMLElement | null = element; cursor; cursor = cursor.parentElement) {
    if (cursor instanceof HTMLDetailsElement) cursor.open = true;
  }

  const target = element instanceof HTMLLabelElement
    ? element.control ?? (element.id && document.querySelector<HTMLElement>(`[aria-labelledby="${element.id}"]`))
    : element;
  const interactive = "select:enabled, input:enabled, button:enabled, textarea:enabled, summary";
  const focusable = target && (target.matches(interactive) ? target : target.querySelector<HTMLElement>(interactive));
  if (focusable) {
    focusable.focus({ preventScroll: true });
  } else {
    row.tabIndex = -1;
    row.focus({ preventScroll: true });
  }
  row.scrollIntoView({ block: "center" });
  row.classList.remove("search-target-pulse");
  void row.offsetWidth;
  row.classList.add("search-target-pulse");
  window.setTimeout(() => row.classList.remove("search-target-pulse"), 1600);
  return true;
}

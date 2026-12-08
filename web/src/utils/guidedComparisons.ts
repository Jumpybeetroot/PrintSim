import {
  BedMountType,
  BeltType,
  BracketMaterialType,
  BracingType,
  CatalogResponse,
  ExtrusionFillingType,
  FrameFeetType,
  FrontBraceType,
  GantryHardwareKitItem,
  GantryHardwareKitType,
  PrinterSpecData,
  RailPreloadType,
  RailQualityType,
  ToolheadPresetItem,
  TopBraceType,
  ZLeadscrewType,
  ZProbeType,
} from "../types";
import {
  BRACING_LABELS,
  FRONT_BRACE_LABELS,
  TOP_BRACE_LABELS,
  getBeltDefaults,
} from "../constants/printerLabels";
import {
  FALLBACK_GANTRY_HARDWARE_KITS,
  applyGantryHardwareKit,
  resolveKitSettings,
} from "./kitPresets";
import { applyToolheadPreset } from "./toolheadPresets";
import {
  applyHotendPreset,
  compatibleHotendPresets,
  hotendMountNote,
  installedHotendId,
} from "./hotendPresets";
import { inferAutoXBeamMaterial, isCarbonTubeMaterial } from "./beamMaterials";
import { clearModelOverrideGroup } from "../components/ModelOverrideControl";
import { isExperimentalGuidedMotor } from "../constants/guidedOptions";
import { diffPrinterSpecs } from "./specDiff";
import type { WizardGoal } from "./guidedDiagnostics";

export type GuidedCompareCategoryId =
  | "toolheads"
  | "panels"
  | "hotends"
  | "gantry_belts"
  | "frame_bracing"
  | "xbeam_rails"
  | "motors_power"
  | "probes_mounts"
  | "bed_z";

export interface GuidedCompareOption {
  id: string;
  label: string;
  note: string;
  changeLabel: string;
  /** Pre-queued immediately when opening the comparison modal; others simulate on click or "Simulate all". */
  recommended: boolean;
  candidate: PrinterSpecData;
}

export interface GuidedCompareCategoryMeta {
  id: GuidedCompareCategoryId;
  title: string;
  subtitle: string;
  currentSummary: string;
  optionCount: number;
  defaultGoal: WizardGoal;
  isHotendList?: boolean;
}

export interface MachineSummaryItem {
  label: string;
  value: string;
  step: number;
}

function cloneSpec(spec: PrinterSpecData): PrinterSpecData {
  return JSON.parse(JSON.stringify(spec)) as PrinterSpecData;
}

function isBoxFrame(spec: PrinterSpecData): boolean {
  return spec.architecture === "corexy" || spec.architecture === "box_cartesian";
}

function isPrintedMaterial(mat: string | undefined | null): boolean {
  if (!mat) return true;
  const m = mat.toLowerCase();
  return (
    m.includes("printed") ||
    m.includes("abs") ||
    m.includes("asa") ||
    m.includes("pet") ||
    m.includes("pa12") ||
    m.includes("ppa") ||
    m.includes("pps") ||
    m.includes("pla")
  );
}

function usesCpap(tp: ToolheadPresetItem): boolean {
  return Boolean(tp.cpap_blower_id && tp.cpap_blower_id !== "none");
}

const PANEL_MAT_SHORT: Record<string, string> = {
  acrylic_pmma: "Acrylic",
  polycarbonate: "Polycarbonate",
  acm_dibond: "ACM / Dibond",
  aluminum_5052_sheet: "Aluminum 5052",
  carbon_fiber_plate: "Carbon Fiber 3K",
};

const BRACKET_SHORT: Partial<Record<BracketMaterialType, string>> = {
  abs_printed: "Printed ABS/ASA",
  abs_gf_printed: "Printed ABS-GF25",
  pet_cf_printed: "Printed PET-CF15",
  pa12_cf_printed: "Printed PA12-CF",
  pc_pbt_gf_printed: "Printed PC-PBT-GF",
  ppa_cf_printed: "Printed PPA-CF",
  pps_cf_printed: "Printed PPS-CF",
  slm_aluminum: "SLM AlSi10Mg",
  slm_ti6al4v: "SLM Ti-6Al-4V",
  aluminum_5052_sheet: "Al 5052 Sheet",
  sheet_metal_steel: "Sheet Steel",
  aluminum_6061_t6: "CNC Al 6061",
  aluminum_7075_t6: "CNC Al 7075",
};

const PROBE_SHORT: Record<ZProbeType, string> = {
  static_eddy: "Static Eddy",
  cartographer_v3: "Cartographer v3",
  cartographer_flat: "Cartographer Flat",
  cartographer_low_profile: "Cartographer Low-Profile",
  beacon_revh: "Beacon RevH",
  beacon_low_profile: "Beacon Low-Profile",
  klicky_inductive: "Klicky / Inductive",
  cnc_tap: "CNC Voron Tap",
  printed_tap: "Printed Voron Tap",
};

const BED_MOUNT_SHORT: Partial<Record<BedMountType, string>> = {
  whopping_pochard_kinematic: "Whopping Pochard",
  captive_belleville_kinematic: "Captive Belleville",
  dual_leaf_ti_kinematic: "Dual-Leaf Ti Kinematic",
  craz_kinematic_ge5c: "Monolith Cra-Z GE5C",
  spherical_3pt_ratrig: "RatRig 3-Pt Spherical",
  cnc_kelvin_magnetic: "CNC Kelvin Magnetic",
  kinematic_3pt: "3-Pt Maxwell Kinematic",
  trident_3pt_standoffs: "Trident 3-Pt Bakelite",
  floating_4pt: "4-Pt Floating",
  rigid_4pt: "4-Pt Rigid",
  silicone_4pt: "4-Pt Silicone",
  silicone_4pt_clamped: "4-Pt Clamped Silicone",
  springs_3pt: "3-Pt Bed Springs",
  springs_4pt: "4-Pt Bed Springs",
};

const FEET_SHORT: Record<FrameFeetType, string> = {
  rigid_bolted: "Rigid Bolted",
  rubber_feet: "Rubber Feet",
  anti_vib_pads: "Anti-Vib Pads",
  hula_feet: "HULA Feet",
  sorbothane_50d: "Sorbothane 50D",
  paver_on_foam: "Paver on Foam",
  suspended_lines: "Suspended Lines",
};

export function describePanelsShort(spec: PrinterSpecData): string {
  const { frame } = spec;
  const mounting = !frame.enclosed_panels ? "none" : frame.panel_mounting || "bolted_structural";
  if (!frame.enclosed_panels || mounting === "none") return "Open frame";
  const mat = PANEL_MAT_SHORT[frame.panel_material] ?? frame.panel_material;
  const mountLbl = mounting === "clip_enclosure" ? "Clip-in" : "Bolted";
  const topLbl = frame.top_panel === false ? "no top" : "w/ top";
  const hasMixed = Object.keys(frame.panel_overrides ?? {}).length > 0 || Boolean(frame.side_panel_material);
  if (hasMixed) return `${mountLbl} mixed panels (${topLbl})`;
  return `${frame.panel_thickness_mm} mm ${mountLbl} ${mat} (${topLbl})`;
}

export function summarizeCurrentMachine(
  spec: PrinterSpecData,
  catalog: CatalogResponse | null
): MachineSummaryItem[] {
  const profileName =
    catalog?.profiles?.find((p) => p.id === spec.frame.profile)?.name ?? spec.frame.profile;
  const shortProfile = profileName.replace(/\s*\(.*\)$/, "");
  const beltLabel = spec.gantry.belt.type.replace(/^gt2_/i, "2GT ").replace(/_/g, " ");
  const feetLabel = FEET_SHORT[spec.frame.feet_type ?? "rubber_feet"] ?? "Rubber Feet";
  const probeLabel = PROBE_SHORT[spec.toolhead.z_probe_type ?? "static_eddy"] ?? "Static Eddy";
  const bedMountLabel =
    BED_MOUNT_SHORT[spec.bed.mount_type ?? "trident_3pt_standoffs"] ??
    spec.bed.mount_type ??
    "Standard";

  const bv = spec.kinematics.build_volume_mm;
  const sizeText = bv
    ? `${Math.round(bv[0])}×${Math.round(bv[1])}×${Math.round(bv[2])} mm`
    : `${Math.round(spec.frame.width_mm)}×${Math.round(spec.frame.depth_mm)}×${Math.round(spec.frame.height_mm)} mm`;

  const items: MachineSummaryItem[] = [
    {
      label: "Frame",
      value: `${sizeText} · ${shortProfile} · ${feetLabel}`,
      step: 1,
    },
  ];
  if (isBoxFrame(spec)) {
    items.push({
      label: "Panels",
      value: describePanelsShort(spec),
      step: 1,
    });
  }
  items.push(
    {
      label: "Motion",
      value: `${spec.architecture === "corexy" ? `${spec.gantry.drive_mode.toUpperCase()} · ` : ""}${beltLabel} @ ${Math.round(spec.gantry.belt.pretension_n)} N · ${Math.round(spec.kinematics.xy_stepper.supply_voltage_v)}V`,
      step: 2,
    },
    {
      label: "Toolhead",
      value: `${spec.toolhead.name} (${Math.round(spec.toolhead.total_mass_g)}g) · ${spec.toolhead.hotend.name} (${spec.toolhead.hotend.nozzle_diameter_mm} mm) · ${probeLabel}`,
      step: 3,
    },
    {
      label: "Bed & Z",
      value: `${spec.bed.plate_thickness_mm} mm plate · ${bedMountLabel}`,
      step: 4,
    }
  );
  return items;
}

function addCandidate(
  list: GuidedCompareOption[],
  spec: PrinterSpecData,
  catalog: CatalogResponse | null,
  id: string,
  label: string,
  note: string,
  changeLabel: string,
  recommended: boolean,
  mutator: (draft: PrinterSpecData) => void
): void {
  if (list.some((item) => item.id === id)) return;
  const candidate = cloneSpec(spec);
  mutator(candidate);
  if (diffPrinterSpecs(candidate, spec, catalog).length === 0) return;
  list.push({ id, label, note, changeLabel, recommended, candidate });
}

function setUniformPanels(
  draft: PrinterSpecData,
  mounting: "none" | "clip_enclosure" | "bolted_structural",
  material: string,
  thicknessMm: number,
  topPanel: boolean,
  spacerMode?: PrinterSpecData["frame"]["panel_spacer_mode"]
): void {
  draft.frame.panel_mounting = mounting;
  draft.frame.enclosed_panels = mounting !== "none";
  if (mounting !== "none") {
    draft.frame.panel_material = material;
    draft.frame.panel_thickness_mm = thicknessMm;
    draft.frame.top_panel = topPanel;
    draft.frame.side_panel_material = null;
    draft.frame.panel_overrides = {};
    if (spacerMode !== undefined) {
      draft.frame.panel_spacer_mode = spacerMode;
      if (spacerMode === "soft_gasket") {
        draft.frame.panel_spacer_material = draft.frame.panel_spacer_material || "epdm_foam_gasket";
        draft.frame.panel_spacer_thickness_mm = draft.frame.panel_spacer_thickness_mm ?? 3;
        draft.frame.panel_gasket_compression = draft.frame.panel_gasket_compression ?? 0.5;
      }
    }
  }
}

function buildToolheadOptions(
  spec: PrinterSpecData,
  catalog: CatalogResponse | null
): GuidedCompareOption[] {
  const presets = catalog?.toolhead_presets ?? [];
  const curId = (spec.toolhead.preset_id ?? "").toLowerCase();
  const curName = (spec.toolhead.name ?? "").toLowerCase();
  const curMassG = Math.round(spec.toolhead.total_mass_g);
  const curRailMount = spec.gantry.dual_x_rails
    ? "dual_top_bottom"
    : spec.gantry.x_rail_mount ?? "front";

  const others = presets.filter(
    (tp) => tp.preset_id.toLowerCase() !== curId && tp.name.toLowerCase() !== curName
  );
  // Rail-mount compatible presets first, then sorted lightest to heaviest
  const sorted = [...others].sort((a, b) => {
    const aMatch = (a.offset_datum_rail_mount ?? "front") === curRailMount ? 0 : 1;
    const bMatch = (b.offset_datum_rail_mount ?? "front") === curRailMount ? 0 : 1;
    if (aMatch !== bMatch) return aMatch - bMatch;
    return a.total_mass_g - b.total_mass_g;
  });

  // Pick a diverse recommended shortlist (up to 6) so initial simulation finishes fast
  const recIds = new Set<string>();
  const pickFirst = (pred: (tp: ToolheadPresetItem) => boolean, count: number) => {
    let added = 0;
    for (const tp of sorted) {
      if (added >= count || recIds.size >= 6) break;
      if (!recIds.has(tp.preset_id) && pred(tp)) {
        recIds.add(tp.preset_id);
        added++;
      }
    }
  };
  pickFirst((tp) => tp.extruder_type !== "bowden" && !usesCpap(tp) && isPrintedMaterial(tp.mount_material), 2);
  pickFirst((tp) => tp.extruder_type !== "bowden" && usesCpap(tp), 2);
  pickFirst((tp) => tp.extruder_type !== "bowden" && !isPrintedMaterial(tp.mount_material), 1);
  pickFirst((tp) => tp.extruder_type === "bowden", 1);
  for (const tp of sorted) {
    if (recIds.size >= 6) break;
    recIds.add(tp.preset_id);
  }

  const ordered = [
    ...sorted.filter((tp) => recIds.has(tp.preset_id)),
    ...sorted.filter((tp) => !recIds.has(tp.preset_id)),
  ];

  const options: GuidedCompareOption[] = [];
  for (const tp of ordered) {
    const diffG = Math.round(tp.total_mass_g - curMassG);
    const diffText = diffG === 0 ? "same mass" : `${diffG > 0 ? "+" : "−"}${Math.abs(diffG)} g`;
    const tags: string[] = [
      `${Math.round(tp.total_mass_g)} g (${diffText})`,
      tp.extruder_type === "bowden" ? "Bowden" : "Direct-drive",
    ];
    if (usesCpap(tp)) tags.push("CPAP");
    tags.push(isPrintedMaterial(tp.mount_material) ? "Printed" : "Metal");
    if ((tp.offset_datum_rail_mount ?? "front") !== curRailMount) {
      tags.push(`${tp.offset_datum_rail_mount ?? "front"}-mount rail`);
    }
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-th-${tp.preset_id}`,
      tp.name,
      tags.join(" · "),
      `Toolhead → ${tp.name}`,
      recIds.has(tp.preset_id),
      (draft) => applyToolheadPreset(draft, tp, catalog)
    );
  }
  return options;
}

function buildPanelOptions(
  spec: PrinterSpecData,
  catalog: CatalogResponse | null
): GuidedCompareOption[] {
  if (!isBoxFrame(spec)) return [];
  const options: GuidedCompareOption[] = [];
  const hasPanels = spec.frame.enclosed_panels && spec.frame.panel_mounting !== "none";
  const topNow = spec.frame.top_panel !== false;
  const boltedNow = hasPanels && spec.frame.panel_mounting === "bolted_structural";

  // 1. Direct top-panel toggle on current enclosure (answers "what does a top panel do?")
  if (hasPanels) {
    addCandidate(
      options,
      spec,
      catalog,
      topNow ? "cmp-panel-remove-top" : "cmp-panel-add-top",
      topNow ? "Keep Current Panels, Remove Top Panel" : "Keep Current Panels, Add Top Panel",
      topNow
        ? "Leaves side and rear panels as configured while opening the top"
        : "Adds a matching top panel to close the upper frame box",
      topNow ? "Top Panel → Removed" : "Top Panel → Installed",
      true,
      (draft) => {
        draft.frame.top_panel = !topNow;
      }
    );
  }

  // 2. Gasket vs flush toggle if currently bolted
  if (boltedNow) {
    const spacerMode = spec.frame.panel_spacer_mode ?? "none";
    if (spacerMode !== "none") {
      addCandidate(
        options,
        spec,
        catalog,
        "cmp-panel-flush",
        "Keep Current Panels, Mount Flush (Remove Gasket/Spacers)",
        "Bolts panels directly to frame extrusions for maximum shear coupling",
        "Panel Mounting → Flush to Frame",
        true,
        (draft) => {
          draft.frame.panel_spacer_mode = "none";
        }
      );
    } else {
      addCandidate(
        options,
        spec,
        catalog,
        "cmp-panel-gasket",
        "Keep Current Panels + 3 mm EPDM Foam Gasket",
        "Models compliant foam gasket strip between bolted panels and frame",
        "Panel Spacer → 3 mm EPDM Foam Gasket",
        false,
        (draft) => {
          draft.frame.panel_spacer_mode = "soft_gasket";
          draft.frame.panel_spacer_material = "epdm_foam_gasket";
          draft.frame.panel_spacer_thickness_mm = 3;
          draft.frame.panel_gasket_compression = 0.5;
        }
      );
    }
  }

  // 3. Full panel material & mounting packages
  const packages: Array<{
    id: string;
    label: string;
    note: string;
    mounting: "none" | "clip_enclosure" | "bolted_structural";
    material: string;
    thicknessMm: number;
    topPanel: boolean;
    recommended: boolean;
  }> = [
    {
      id: "cmp-panel-open",
      label: "Open Frame (No Panels)",
      note: "Unenclosed bare extrusion frame — lightest mass, zero panel shear bracing",
      mounting: "none",
      material: "acrylic_pmma",
      thicknessMm: 3,
      topPanel: false,
      recommended: true,
    },
    {
      id: "cmp-panel-clip-acrylic-3",
      label: "3 mm Clip-In Acrylic (With Top)",
      note: "Standard thermal enclosure clips — encloses heat without structural shear load",
      mounting: "clip_enclosure",
      material: "acrylic_pmma",
      thicknessMm: 3,
      topPanel: true,
      recommended: true,
    },
    {
      id: "cmp-panel-bolted-acrylic-3",
      label: "3 mm Bolted Acrylic (With Top)",
      note: "Hard-bolted cast PMMA shear panels on sides, rear, and top",
      mounting: "bolted_structural",
      material: "acrylic_pmma",
      thicknessMm: 3,
      topPanel: true,
      recommended: false,
    },
    {
      id: "cmp-panel-bolted-pc-3",
      label: "3 mm Bolted Polycarbonate (With Top)",
      note: "Tough high-temp polycarbonate panels bolted to frame extrusions",
      mounting: "bolted_structural",
      material: "polycarbonate",
      thicknessMm: 3,
      topPanel: true,
      recommended: false,
    },
    {
      id: "cmp-panel-bolted-acm-3",
      label: "3 mm Bolted ACM / Dibond (With Top)",
      note: "Aluminum-composite sandwich panels — light weight with high shear stiffness",
      mounting: "bolted_structural",
      material: "acm_dibond",
      thicknessMm: 3,
      topPanel: true,
      recommended: true,
    },
    {
      id: "cmp-panel-bolted-al-3",
      label: "3 mm Bolted Aluminum 5052 (With Top)",
      note: "Solid 3 mm 5052 aluminum sheet panels bolted flush on sides, rear, and top",
      mounting: "bolted_structural",
      material: "aluminum_5052_sheet",
      thicknessMm: 3,
      topPanel: true,
      recommended: true,
    },
    {
      id: "cmp-panel-bolted-al-4",
      label: "4 mm Bolted Aluminum 5052 (With Top)",
      note: "Heavy-duty 4 mm solid aluminum shear panels for maximum frame rigidity",
      mounting: "bolted_structural",
      material: "aluminum_5052_sheet",
      thicknessMm: 4,
      topPanel: true,
      recommended: true,
    },
    {
      id: "cmp-panel-bolted-al-4-notop",
      label: "4 mm Bolted Aluminum 5052 (No Top Panel)",
      note: "Bolted aluminum side and rear shear panels with open top access",
      mounting: "bolted_structural",
      material: "aluminum_5052_sheet",
      thicknessMm: 4,
      topPanel: false,
      recommended: true,
    },
    {
      id: "cmp-panel-bolted-al-5",
      label: "5 mm Bolted Aluminum 5052 (With Top)",
      note: "Ultra-stiff 5 mm aluminum sheet enclosure panels",
      mounting: "bolted_structural",
      material: "aluminum_5052_sheet",
      thicknessMm: 5,
      topPanel: true,
      recommended: false,
    },
    {
      id: "cmp-panel-bolted-cf-3",
      label: "3 mm Bolted Carbon Fiber 3K (With Top)",
      note: "Lightweight high-modulus carbon sheet panels bolted flush",
      mounting: "bolted_structural",
      material: "carbon_fiber_plate",
      thicknessMm: 3,
      topPanel: true,
      recommended: false,
    },
  ];

  for (const pkg of packages) {
    addCandidate(
      options,
      spec,
      catalog,
      pkg.id,
      pkg.label,
      pkg.note,
      `Panels → ${pkg.label}`,
      pkg.recommended,
      (draft) => setUniformPanels(draft, pkg.mounting, pkg.material, pkg.thicknessMm, pkg.topPanel, "none")
    );
  }
  return options;
}

function buildHotendOptions(
  spec: PrinterSpecData,
  catalog: CatalogResponse | null
): GuidedCompareOption[] {
  const options: GuidedCompareOption[] = [];
  const installed = installedHotendId(spec, catalog);
  const compatible = compatibleHotendPresets(spec, catalog).filter((hp) => hp.id !== installed);

  for (const [idx, hp] of compatible.entries()) {
    const mountNote = hotendMountNote(spec, hp, catalog);
    const noteParts = [
      `${hp.heater_power_w} W`,
      `${hp.melt_zone_length_mm} mm melt zone`,
      mountNote,
    ].filter(Boolean);
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-he-${hp.id}`,
      hp.name,
      noteParts.join(" · "),
      `Hotend → ${hp.short_name || hp.name}`,
      idx < 6,
      (draft) => applyHotendPreset(draft, hp, catalog)
    );
  }

  for (const nozzleMm of [0.4, 0.6, 0.8]) {
    if (Math.abs(spec.toolhead.hotend.nozzle_diameter_mm - nozzleMm) < 0.01) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-nozzle-${nozzleMm}`,
      `${nozzleMm} mm Nozzle (Current Hotend)`,
      `Swap nozzle bore from ${spec.toolhead.hotend.nozzle_diameter_mm} mm to ${nozzleMm} mm on ${spec.toolhead.hotend.name}`,
      `Nozzle → ${nozzleMm} mm`,
      compatible.length < 4,
      (draft) => {
        draft.toolhead.hotend.nozzle_diameter_mm = nozzleMm;
      }
    );
  }

  const nozzleMats: Array<{ id: string; label: string; note: string }> = [
    { id: "copper_c110", label: "Plated Copper C110 Nozzle", note: "Highest nozzle thermal conductivity for flow" },
    { id: "obxidian_copper_steel", label: "ObXidian Cu-Core Steel Nozzle", note: "Abrasion-resistant wear tip with high-conductivity copper core" },
    { id: "tungsten_carbide", label: "Tungsten Carbide Nozzle", note: "Abrasion-proof for CF/GF with near-brass thermal conductivity" },
    { id: "brass_c360", label: "Brass C360 Nozzle", note: "Standard thermal conductivity for non-abrasives" },
    { id: "hardened_steel", label: "Hardened Steel Nozzle", note: "Abrasion-resistant for CF/GF filaments (lower tip thermal conductivity)" },
  ];
  for (const nm of nozzleMats) {
    if (spec.toolhead.hotend.nozzle_material === nm.id) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-nozzle-mat-${nm.id}`,
      `${nm.label} (${spec.toolhead.hotend.nozzle_diameter_mm} mm)`,
      nm.note,
      `Nozzle Material → ${nm.label}`,
      false,
      (draft) => {
        draft.toolhead.hotend.nozzle_material = nm.id;
      }
    );
  }

  return options;
}

function buildGantryBeltOptions(
  spec: PrinterSpecData,
  catalog: CatalogResponse | null
): GuidedCompareOption[] {
  const options: GuidedCompareOption[] = [];
  const isCoreXY = spec.architecture === "corexy";
  const belts = catalog?.belts ?? [];
  const offersBelt = (id: BeltType) => belts.length === 0 || belts.some((b) => b.id === id);

  const setBelt = (draft: PrinterSpecData, type: BeltType) => {
    const item = belts.find((b) => b.id === type);
    const defs = getBeltDefaults(type);
    draft.gantry.belt.type = type;
    draft.gantry.belt.pitch_mm = item?.pitch_mm ?? defs.pitch_mm;
    draft.gantry.belt.core = item?.default_core ?? defs.core;
    if (item?.max_working_tension_n != null) {
      draft.gantry.belt.pretension_n = Math.min(
        draft.gantry.belt.pretension_n,
        Math.round(item.max_working_tension_n)
      );
    }
    if (draft.gantry.y_belt) {
      draft.gantry.y_belt.type = type;
      draft.gantry.y_belt.pitch_mm = draft.gantry.belt.pitch_mm;
      draft.gantry.y_belt.core = draft.gantry.belt.core;
    }
  };

  if (isCoreXY) {
    const kits: GantryHardwareKitItem[] = catalog?.gantry_hardware_kits?.length
      ? catalog.gantry_hardware_kits
      : FALLBACK_GANTRY_HARDWARE_KITS;
    const curKit = spec.gantry.hardware_kit ?? "auto";
    const curatedKits: Array<{ kitId: GantryHardwareKitType; belt: BeltType; recommended: boolean }> = [
      { kitId: "monolith_printed_2wd", belt: "gt2_9mm", recommended: true },
      { kitId: "monolith_printed_awd", belt: "gt2_9mm", recommended: true },
      { kitId: "monolith_ldo_cnc_2wd", belt: "gt2_9mm", recommended: true },
      { kitId: "monolith_ldo_cnc_awd", belt: "gt2_9mm", recommended: true },
      { kitId: "monolith_ldo_cnc_awd", belt: "gt2_10mm", recommended: true },
      { kitId: "monolith_sheet_awd", belt: "gt2_9mm", recommended: false },
      { kitId: "siboor_cnc_2wd", belt: "gt2_6mm", recommended: false },
      { kitId: "siboor_cnc_awd", belt: "gt2_9mm", recommended: true },
    ];
    for (const entry of curatedKits) {
      if (!offersBelt(entry.belt)) continue;
      const kitMeta = kits.find((k) => k.id === entry.kitId);
      const settings = resolveKitSettings(entry.kitId, kits);
      if (!kitMeta || !settings) continue;
      const width = entry.belt.match(/_(\d+)mm$/)?.[1] ?? "";
      const label = `${kitMeta.short_name} + ${width} mm 2GT`;
      addCandidate(
        options,
        spec,
        catalog,
        `cmp-kit-${entry.kitId}-${entry.belt}`,
        label,
        `${(settings.drive_mode ?? "2wd").toUpperCase()} · ${BRACKET_SHORT[settings.bracket_material ?? "abs_printed"] ?? settings.bracket_material} · ${width} mm belts`,
        `Gantry → ${label}`,
        entry.recommended,
        (draft) => {
          if (entry.kitId !== curKit || settings.drive_mode !== draft.gantry.drive_mode) {
            applyGantryHardwareKit(draft, entry.kitId, kits, catalog?.gantry_xy_joints);
          } else {
            draft.gantry.hardware_kit = entry.kitId;
          }
          setBelt(draft, entry.belt);
        }
      );
    }
  } else {
    for (const type of ["gt2_6mm", "gt2_9mm", "gt2_10mm"] as const) {
      if (!offersBelt(type) || spec.gantry.belt.type === type) continue;
      const width = type.match(/_(\d+)mm$/)?.[1] ?? "";
      addCandidate(
        options,
        spec,
        catalog,
        `cmp-belt-${type}`,
        `${width} mm 2GT Belts`,
        `Switch belt width to ${width} mm`,
        `Belt → ${width} mm 2GT`,
        true,
        (draft) => setBelt(draft, type)
      );
    }
  }

  // Belt tension tuning
  const is6mm = spec.gantry.belt.type === "gt2_6mm";
  const targetTension = is6mm ? 24 : 55;
  if (Math.abs(spec.gantry.belt.pretension_n - targetTension) >= 4) {
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-tension-${targetTension}`,
      `Tune Belt Tension to ${targetTension} N`,
      `Adjusts belt pretension from ${Math.round(spec.gantry.belt.pretension_n)} N to ${targetTension} N`,
      `Belt Tension → ${targetTension} N`,
      true,
      (draft) => {
        draft.gantry.belt.pretension_n = targetTension;
      }
    );
  }

  // Pulley teeth comparison
  for (const teeth of [16, 20, 24]) {
    if (spec.gantry.belt.pulley_teeth === teeth) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-pulley-${teeth}t`,
      `${teeth}T Drive Pulleys`,
      teeth > spec.gantry.belt.pulley_teeth
        ? "Higher top speed & voltage headroom, lower motor torque leverage"
        : "Higher motor torque leverage, lower max speed per RPM",
      `Drive Pulleys → ${teeth}T`,
      false,
      (draft) => {
        draft.gantry.belt.pulley_teeth = teeth;
        if (draft.gantry.y_belt) draft.gantry.y_belt.pulley_teeth = teeth;
      }
    );
  }

  // Double-shear pulleys
  if (!spec.gantry.double_shear_pulleys) {
    addCandidate(
      options,
      spec,
      catalog,
      "cmp-double-shear",
      "Add Double-Shear Pulley Mounts",
      "Supports both ends of pulley shafts to cut shaft tilt under high belt tension",
      "Double-Shear Pulleys → On",
      true,
      (draft) => {
        draft.gantry.double_shear_pulleys = true;
      }
    );
  }

  return options;
}

function buildFrameBracingOptions(
  spec: PrinterSpecData,
  catalog: CatalogResponse | null
): GuidedCompareOption[] {
  const options: GuidedCompareOption[] = [];
  const box = isBoxFrame(spec);
  const isFlying = spec.bed.z_drive === "belted_quad_z";

  const profiles = catalog?.profiles ?? [];
  for (const profId of ["extrusion_3030", "extrusion_4040"]) {
    const prof = profiles.find((p) => p.id === profId);
    if (!prof || spec.frame.profile === profId) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-frame-${profId}`,
      `Frame: ${prof.name}`,
      "Thicker frame extrusions raise global bending and racking stiffness",
      `Frame Profile → ${prof.name}`,
      profId === "extrusion_3030",
      (draft) => {
        draft.frame.profile = profId;
        if (draft.frame.upright_profile === profId) draft.frame.upright_profile = null;
      }
    );
  }

  if (box) {
    const bracings: Array<{ id: BracingType; rec: boolean; note: string }> = [
      { id: "corner_anchors_and_x_bars", rec: true, note: "12 full-width corner anchor plates (120×120mm box) + 6 local 1-bolt 25×4mm Al X-bars" },
      { id: "big_corner_gussets_150", rec: true, note: "16 identical 150mm 4mm Al L-gussets bolted inline to T-slots (zero diagonals)" },
      { id: "cnc_corner_gussets", rec: true, note: "5–6 mm CNC aluminum corner gussets at frame joints" },
      { id: "rear_and_side_flat_bars", rec: true, note: "Bolted 25×5 mm aluminum diagonal X-braces" },
      { id: "gussets_and_flat_bars", rec: true, note: "Corner gussets combined with rear & side diagonal flat bars" },
    ];
    for (const b of bracings) {
      if (spec.frame.bracing === b.id) continue;
      addCandidate(
        options,
        spec,
        catalog,
        `cmp-brace-${b.id}`,
        BRACING_LABELS[b.id],
        b.note,
        `Frame Bracing → ${BRACING_LABELS[b.id]}`,
        b.rec,
        (draft) => {
          draft.frame.bracing = b.id;
        }
      );
    }

    const topBraces: Array<{ id: TopBraceType; rec: boolean }> = [
      { id: "cnc_halo_ring", rec: true },
      { id: "bent_al_top_rim", rec: false },
    ];
    for (const tb of topBraces) {
      if ((spec.frame.top_brace ?? "none") === tb.id) continue;
      addCandidate(
        options,
        spec,
        catalog,
        `cmp-topbrace-${tb.id}`,
        `Top Brace: ${TOP_BRACE_LABELS[tb.id]}`,
        "Stiffens upper frame opening while keeping open top access",
        `Top Brace → ${TOP_BRACE_LABELS[tb.id]}`,
        tb.rec,
        (draft) => {
          draft.frame.top_brace = tb.id;
        }
      );
    }

    const frontBraces: Array<{ id: FrontBraceType; rec: boolean }> = [
      { id: "cnc_portal_frame", rec: false },
      { id: "bent_al_standoff_portal", rec: false },
    ];
    for (const fb of frontBraces) {
      if ((spec.frame.front_brace ?? "none") === fb.id) continue;
      addCandidate(
        options,
        spec,
        catalog,
        `cmp-frontbrace-${fb.id}`,
        `Front Brace: ${FRONT_BRACE_LABELS[fb.id]}`,
        "Stiffens open front door frame against lateral racking",
        `Front Brace → ${FRONT_BRACE_LABELS[fb.id]}`,
        fb.rec,
        (draft) => {
          draft.frame.front_brace = fb.id;
        }
      );
    }

    if (!isFlying && !spec.frame.trident_backbone) {
      addCandidate(
        options,
        spec,
        catalog,
        "cmp-trident-backbone",
        "Add Trident Backbone (3 mm Steel Plate)",
        "Unifies all 3 bottom Z-motor mounts across the lower frame",
        "Trident Backbone → Installed",
        true,
        (draft) => {
          draft.frame.trident_backbone = true;
        }
      );
    }
  }

  // Benchtop feet options
  const feetList: Array<{ id: FrameFeetType; label: string; note: string; rec: boolean }> = [
    { id: "rigid_bolted", label: "Feet: Rigid / Bolted to Bench", note: "Suppresses whole-frame rocking on the workbench", rec: true },
    { id: "rubber_feet", label: "Feet: Rubber / TPU Feet", note: "Standard compliant feet isolate bench noise", rec: false },
    { id: "hula_feet", label: "Feet: HULA Omnidirectional (F8-22M + TPU)", note: "High vertical stiffness resists tilt while decoupling lateral sway", rec: true },
    { id: "sorbothane_50d", label: "Feet: Sorbothane 50D Hemispheres", note: "Maximum viscoelastic loss (tan δ 0.57–0.65) and desk isolation", rec: true },
    { id: "paver_on_foam", label: "Feet: Concrete Paver on Foam", note: "Adds 18 kg inert base mass to resist rocking and desk noise", rec: true },
    { id: "suspended_lines", label: "Feet: Suspended From Overhead Lines", note: "Free-body pendulum recoil below shaper band", rec: false },
  ];
  for (const ft of feetList) {
    if ((spec.frame.feet_type ?? "rubber_feet") === ft.id) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-feet-${ft.id}`,
      ft.label,
      ft.note,
      `Benchtop Feet → ${FEET_SHORT[ft.id]}`,
      ft.rec,
      (draft) => {
        draft.frame.feet_type = ft.id;
        clearModelOverrideGroup(draft, "frame_feet");
      }
    );
  }

  // Extrusion damping fill
  const fills: Array<{ id: ExtrusionFillingType; label: string; note: string }> = [
    { id: "silica_sand", label: "Extrusion Fill: Kiln-Dried Silica Sand", note: "Low-cost granular damping inside extrusion cavities" },
    { id: "epoxy_granite", label: "Extrusion Fill: Epoxy Granite", note: "Bonded mineral casting adds damping and +10–16% beam stiffness" },
    { id: "uhpc_grout", label: "Extrusion Fill: UHPC Grout", note: "High-modulus bonded grout core with solid damping" },
  ];
  for (const fill of fills) {
    if ((spec.frame.extrusion_filling ?? "none") === fill.id) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-fill-${fill.id}`,
      fill.label,
      fill.note,
      `Extrusion Fill → ${fill.label.replace("Extrusion Fill: ", "")}`,
      false,
      (draft) => {
        draft.frame.extrusion_filling = fill.id;
      }
    );
  }

  return options;
}

function buildXBeamRailOptions(
  spec: PrinterSpecData,
  catalog: CatalogResponse | null
): GuidedCompareOption[] {
  const options: GuidedCompareOption[] = [];
  const profiles = catalog?.profiles ?? [];

  const beamIds = [
    "extrusion_2020",
    "cnc_al_beam_20x20",
    "cnc_al_truss_voron24_lw",
    "cf_tube_20x20x1_5",
    "cf_tube_20x20x2",
    "ti_tube_20x20x1_2",
  ];
  for (const bid of beamIds) {
    const prof = profiles.find((p) => p.id === bid);
    if (!prof || spec.gantry.x_beam_profile === bid) continue;
    const isCf = bid.startsWith("cf_");
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-xbeam-${bid}`,
      `X-Beam: ${prof.name}`,
      isCf
        ? "Cuts Y-axis moving mass for higher Y resonance"
        : bid.startsWith("ti_")
          ? "High-temp lightweight metal tube with zero Tg softening"
          : "Rigid aluminum X-gantry beam",
      `X-Beam → ${prof.name}`,
      bid === "cf_tube_20x20x2" || bid === "cf_tube_20x20x1_5" || bid === "cnc_al_beam_20x20" || bid === "extrusion_2020",
      (draft) => {
        draft.gantry.x_beam_profile = bid;
        const autoMat = inferAutoXBeamMaterial(bid, draft.gantry.x_beam_material);
        if (autoMat) draft.gantry.x_beam_material = autoMat;
      }
    );
  }

  // Fallback CF beam if catalog uses different CF profile IDs
  if (!isCarbonTubeMaterial(spec.gantry.x_beam_material) && !options.some((o) => o.id.includes("cf_"))) {
    const anyCf = profiles.find((p) => p.id.includes("cf_"));
    if (anyCf) {
      addCandidate(
        options,
        spec,
        catalog,
        `cmp-xbeam-${anyCf.id}`,
        `X-Beam: ${anyCf.name}`,
        "Lightweight carbon fiber X-beam cuts moving Y mass",
        `X-Beam → ${anyCf.name}`,
        true,
        (draft) => {
          draft.gantry.x_beam_profile = anyCf.id;
          const autoMat = inferAutoXBeamMaterial(anyCf.id, draft.gantry.x_beam_material);
          if (autoMat) draft.gantry.x_beam_material = autoMat;
        }
      );
    }
  }

  // X linear rail variants
  const railChoices = [
    { id: "mgn9_rail", label: "X Rail: MGN9H (Lighter)", note: "Lighter X-axis rail cuts moving Y mass" },
    { id: "mgn12_rail", label: "X Rail: MGN12H (Standard)", note: "Higher roll stiffness than MGN9H" },
    { id: "mgn12_hollow_rail", label: "X Rail: Hollow MGN12H", note: "MGN12H stiffness with ~32% lower rail mass" },
    { id: "mgn12_pocketed_rail", label: "X Rail: Pocketed MGN12H", note: "Lightweight pocketed steel MGN12H rail" },
  ];
  for (const rc of railChoices) {
    if (spec.gantry.x_rail_profile === rc.id) continue;
    if (profiles.length > 0 && !profiles.some((p) => p.id === rc.id)) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-xrail-${rc.id}`,
      rc.label,
      rc.note,
      `X Rail → ${rc.label.replace("X Rail: ", "")}`,
      rc.id === "mgn12_hollow_rail" || rc.id === "mgn9_rail",
      (draft) => {
        draft.gantry.x_rail_profile = rc.id;
      }
    );
  }

  // Dual X rails toggle
  addCandidate(
    options,
    spec,
    catalog,
    "cmp-dual-x-rails",
    spec.gantry.dual_x_rails ? "Single X Linear Rail" : "Dual X Linear Rails",
    spec.gantry.dual_x_rails
      ? "Removes second X rail to cut gantry moving mass"
      : "Adds top+bottom twin rails for high torsional stiffness",
    `Dual X Rails → ${spec.gantry.dual_x_rails ? "Off" : "On"}`,
    false,
    (draft) => {
      draft.gantry.dual_x_rails = !spec.gantry.dual_x_rails;
    }
  );

  // Rail quality & preload
  const qualities: Array<{ id: RailQualityType; label: string; note: string }> = [
    { id: "hiwin_genuine", label: "Rail Quality: Genuine HIWIN / PMI", note: "Consistent Hertzian ball contact stiffness" },
    { id: "precision_thk_nsk", label: "Rail Quality: Precision THK / NSK Grade P", note: "Peak carriage roll stiffness and tight raceways" },
  ];
  for (const rq of qualities) {
    if ((spec.gantry.rail_quality ?? "hiwin_genuine") === rq.id) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-rqual-${rq.id}`,
      rq.label,
      rq.note,
      `Rail Quality → ${rq.label.replace("Rail Quality: ", "")}`,
      false,
      (draft) => {
        draft.gantry.rail_quality = rq.id;
      }
    );
  }

  for (const preload of ["Z1", "ZA"] as RailPreloadType[]) {
    if ((spec.gantry.rail_preload ?? "Z0") === preload) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-preload-${preload}`,
      `Rail Preload: ${preload}`,
      preload === "Z1" ? "Light preload removes carriage play" : "Medium preload maximizes carriage roll stiffness",
      `Rail Preload → ${preload}`,
      preload === "Z1",
      (draft) => {
        draft.gantry.rail_preload = preload;
      }
    );
  }

  return options;
}

function buildMotorPowerOptions(
  spec: PrinterSpecData,
  catalog: CatalogResponse | null
): GuidedCompareOption[] {
  const options: GuidedCompareOption[] = [];
  const xy = spec.kinematics.xy_stepper;

  // Bus voltage upgrades
  for (const v of [24, 36, 48, 60]) {
    if (Math.abs(xy.supply_voltage_v - v) < 0.5) continue;
    if (v < xy.supply_voltage_v && v !== 24) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-volt-${v}v`,
      `Driver Supply: ${v}V`,
      v > xy.supply_voltage_v
        ? `Raises motor back-EMF ceiling from ${Math.round(xy.supply_voltage_v)}V to ${v}V for higher speed & torque`
        : "Standard 24V driver supply",
      `Driver Voltage → ${v}V`,
      v === 48 || v === 36,
      (draft) => {
        draft.kinematics.xy_stepper.supply_voltage_v = v;
      }
    );
  }

  // Safe run current boost
  const ratedA = xy.rated_current_a || 2.0;
  const runA = xy.run_current_a ?? Math.min(ratedA, 1.2);
  const targetA = Number(Math.min(ratedA * 0.85, Math.max(runA + 0.4, 1.8)).toFixed(1));
  if (targetA > runA + 0.15) {
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-curr-${targetA}`,
      `Raise Run Current to ${targetA} A`,
      `Boosts motor torque within 85% of ${ratedA.toFixed(1)} A rated current`,
      `Drive Current → ${targetA} A`,
      true,
      (draft) => {
        draft.kinematics.xy_stepper.run_current_a = targetA;
      }
    );
  }

  // Catalog stepper motor alternatives (standard steppers only — exclude experimental FOC / servo drives)
  const steppers = (catalog?.steppers ?? []).filter((s) => !isExperimentalGuidedMotor(s));
  const otherSteppers = steppers
    .filter((s) => s.preset_id !== xy.preset_id && s.name !== xy.name)
    .slice(0, 8);
  for (const [idx, m] of otherSteppers.entries()) {
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-motor-${m.preset_id}`,
      m.name,
      `${m.holding_torque_nm.toFixed(2)} N·m · ${m.inductance_mh.toFixed(2)} mH · ${m.rated_current_a.toFixed(1)} A · ${Math.round(m.motor_mass_g)} g`,
      `XY Motor → ${m.name}`,
      idx < 3,
      (draft) => {
        draft.kinematics.xy_stepper.preset_id = m.preset_id;
        draft.kinematics.xy_stepper.name = m.name;
        draft.kinematics.xy_stepper.holding_torque_nm = m.holding_torque_nm;
        draft.kinematics.xy_stepper.rated_current_a = m.rated_current_a;
        draft.kinematics.xy_stepper.torque_saturation_current_a = m.torque_saturation_current_a;
        draft.kinematics.xy_stepper.run_current_a = m.run_current_a;
        draft.kinematics.xy_stepper.phase_resistance_ohm = m.phase_resistance_ohm;
        draft.kinematics.xy_stepper.inductance_mh = m.inductance_mh;
        draft.kinematics.xy_stepper.rotor_inertia_kg_m2 = m.rotor_inertia_kg_m2;
        draft.kinematics.xy_stepper.motor_mass_g = m.motor_mass_g;
        draft.kinematics.xy_stepper.steps_per_rev = m.steps_per_rev;
        draft.kinematics.xy_stepper.nema_size = m.nema_size ?? 17;
        draft.kinematics.xy_stepper.body_length_mm = m.body_length_mm ?? 48;
        draft.kinematics.xy_stepper.insulation_class = m.insulation_class ?? "B";
        draft.kinematics.xy_stepper.has_encoder = Boolean(m.has_encoder);
      }
    );
  }

  return options;
}

function buildProbeMountOptions(
  spec: PrinterSpecData,
  catalog: CatalogResponse | null
): GuidedCompareOption[] {
  const options: GuidedCompareOption[] = [];
  const curProbe = spec.toolhead.z_probe_type ?? "static_eddy";

  const probes: Array<{ id: ZProbeType; label: string; note: string; rec: boolean }> = [
    { id: "beacon_revh", label: "Probe: Beacon RevH (Static Eddy)", note: "Rigid static mount with zero carriage play", rec: true },
    { id: "cartographer_v3", label: "Probe: Cartographer v3 (Static Eddy)", note: "Rigid static eddy probe with onboard ADXL", rec: true },
    { id: "klicky_inductive", label: "Probe: Klicky / Inductive", note: "Standard dockable or inductive probe with solid carriage", rec: false },
    { id: "cnc_tap", label: "Probe: CNC Voron Tap", note: "Nozzle probing with CNC sliding carriage (moderate stiffness penalty)", rec: true },
    { id: "printed_tap", label: "Probe: Printed Voron Tap", note: "Printed sliding Tap carriage (largest stiffness & CoG penalty)", rec: false },
  ];
  for (const pr of probes) {
    if (curProbe === pr.id) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-probe-${pr.id}`,
      pr.label,
      pr.note,
      `Z-Probe → ${PROBE_SHORT[pr.id]}`,
      pr.rec,
      (draft) => {
        draft.toolhead.z_probe_type = pr.id;
        clearModelOverrideGroup(draft, "z_probe");
      }
    );
  }

  // Gantry bracket materials
  const bracketMats: Array<{ id: BracketMaterialType; label: string; note: string; rec: boolean }> = [
    { id: "pet_cf_printed", label: "Gantry Mounts: Printed PET-CF15", note: "5.2 GPa · 182°C HDT · ~2.5× stiffer than ABS", rec: true },
    { id: "ppa_cf_printed", label: "Gantry Mounts: Printed PPA-CF", note: "11.8 GPa · 196°C HDT · top printed stiffness", rec: true },
    { id: "slm_aluminum", label: "Gantry Mounts: SLM AlSi10Mg", note: "68 GPa lightweight 3D-printed metal brackets", rec: false },
    { id: "aluminum_6061_t6", label: "Gantry Mounts: CNC Aluminum 6061", note: "68.9 GPa CNC billet mounts — eliminates creep and heat softening", rec: true },
    { id: "aluminum_7075_t6", label: "Gantry Mounts: CNC Aluminum 7075", note: "71.7 GPa highest-strength billet CNC mounts", rec: false },
  ];
  for (const bm of bracketMats) {
    if ((spec.gantry.bracket_material ?? "abs_printed") === bm.id) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-bracket-${bm.id}`,
      bm.label,
      bm.note,
      `Gantry Mounts → ${BRACKET_SHORT[bm.id] ?? bm.id}`,
      bm.rec,
      (draft) => {
        draft.gantry.bracket_material = bm.id;
        clearModelOverrideGroup(draft, "gantry_bracket");
      }
    );
  }

  // Toolhead mount material
  const thMats: Array<{ id: BracketMaterialType; label: string; note: string }> = [
    { id: "ppa_cf_printed", label: "Toolhead Body: Printed PPA-CF", note: "Stiffer high-temp printed toolhead chassis" },
    { id: "aluminum_6061_t6", label: "Toolhead Body: CNC Aluminum 6061", note: "Rigid aluminum toolhead mount cuts nozzle whip" },
  ];
  for (const tm of thMats) {
    if ((spec.toolhead.mount_material ?? "abs_printed") === tm.id) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-thmat-${tm.id}`,
      tm.label,
      tm.note,
      `Toolhead Material → ${BRACKET_SHORT[tm.id] ?? tm.id}`,
      false,
      (draft) => {
        draft.toolhead.mount_material = tm.id;
        draft.toolhead.carriage_mount_material = tm.id;
        draft.toolhead.body_material = tm.id;
        draft.toolhead.hotend_mount_material = tm.id;
      }
    );
  }

  return options;
}

function buildBedZOptions(
  spec: PrinterSpecData,
  catalog: CatalogResponse | null
): GuidedCompareOption[] {
  const options: GuidedCompareOption[] = [];

  for (const mm of [6, 8, 10]) {
    if (Math.abs(spec.bed.plate_thickness_mm - mm) < 0.25) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-bed-thick-${mm}`,
      `${mm} mm Bed Plate`,
      mm > spec.bed.plate_thickness_mm
        ? "Thicker cast plate reduces thermal bow & bed flex"
        : "Thinner plate saves bed mass & heat-up time",
      `Bed Plate Thickness → ${mm} mm`,
      true,
      (draft) => {
        draft.bed.plate_thickness_mm = mm;
      }
    );
  }

  const bedMounts: Array<{ id: BedMountType; label: string; note: string; rec: boolean }> = [
    { id: "whopping_pochard_kinematic", label: "Bed Mount: Whopping Pochard Kinematic", note: "Zero thermal taco + Tap-rated leaf-spring rigidity", rec: true },
    { id: "captive_belleville_kinematic", label: "Bed Mount: Captive Belleville Kinematic", note: "Ultra-stiff Tap-rated 3-pt kinematic V-grooves", rec: true },
    { id: "craz_kinematic_ge5c", label: "Bed Mount: Monolith Cra-Z GE5C", note: "2+2+2 double-wishbone GE5C bed suspension, zero taco", rec: false },
    { id: "trident_3pt_standoffs", label: "Bed Mount: Trident 3-Pt Bakelite", note: "Stock 3-point Bakelite thermal standoffs", rec: false },
    { id: "floating_4pt", label: "Bed Mount: 4-Pt Floating (Slotted)", note: "Stiff vertically with slotted thermal relief", rec: true },
    { id: "rigid_4pt", label: "Bed Mount: 4-Pt Rigid Spacers", note: "Maximum mechanical rigidity (high thermal taco above 80°C)", rec: false },
    { id: "silicone_4pt", label: "Bed Mount: 4-Pt Silicone Spacers", note: "Thermally decoupled elastomer spacers", rec: false },
  ];
  for (const bm of bedMounts) {
    if (spec.bed.mount_type === bm.id) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-bedmount-${bm.id}`,
      bm.label,
      bm.note,
      `Bed Mount → ${BED_MOUNT_SHORT[bm.id] ?? bm.id}`,
      bm.rec,
      (draft) => {
        draft.bed.mount_type = bm.id;
        clearModelOverrideGroup(draft, "bed_mount");
      }
    );
  }

  // Z-drive mechanism options matching current Z architecture
  const isBeltedQuad = spec.bed.z_drive === "belted_quad_z";
  const zMechs: Array<{ id: ZLeadscrewType; label: string; note: string; rec: boolean }> = isBeltedQuad
    ? [
        { id: "gt2_9mm_z_belt", label: "Z-Drive: GT2 9 mm Z-Belt", note: "+50% Z-belt stiffness vs 6 mm stock", rec: true },
        { id: "gt2_9mm_planetary_z", label: "Z-Drive: 9 mm Belted-Z (5:1 Planetary)", note: "High-thrust compact planetary belted Z", rec: false },
      ]
    : [
        { id: "tr8x4_wobblex", label: "Z-Drive: TR8×4 + WobbleX", note: "Decouples XY leadscrew wobble while staying self-locking", rec: true },
        { id: "sfu1204_bk10", label: "Z-Drive: SFU1204 C7 Ballscrew", note: "High axial stiffness & low backlash (8 µm)", rec: true },
      ];
  for (const zm of zMechs) {
    if ((spec.bed.z_leadscrew_type ?? "auto") === zm.id) continue;
    addCandidate(
      options,
      spec,
      catalog,
      `cmp-zmech-${zm.id}`,
      zm.label,
      zm.note,
      `Z-Drive Mechanism → ${zm.label.replace("Z-Drive: ", "")}`,
      zm.rec,
      (draft) => {
        draft.bed.z_leadscrew_type = zm.id;
        clearModelOverrideGroup(draft, "z_drive_mechanism");
      }
    );
  }

  return options;
}

export function buildGuidedCompareOptions(
  categoryId: GuidedCompareCategoryId,
  spec: PrinterSpecData,
  catalog: CatalogResponse | null
): GuidedCompareOption[] {
  switch (categoryId) {
    case "toolheads":
      return buildToolheadOptions(spec, catalog);
    case "panels":
      return buildPanelOptions(spec, catalog);
    case "hotends":
      return buildHotendOptions(spec, catalog);
    case "gantry_belts":
      return buildGantryBeltOptions(spec, catalog);
    case "frame_bracing":
      return buildFrameBracingOptions(spec, catalog);
    case "xbeam_rails":
      return buildXBeamRailOptions(spec, catalog);
    case "motors_power":
      return buildMotorPowerOptions(spec, catalog);
    case "probes_mounts":
      return buildProbeMountOptions(spec, catalog);
    case "bed_z":
      return buildBedZOptions(spec, catalog);
  }
}

export function listGuidedCompareCategories(
  spec: PrinterSpecData,
  catalog: CatalogResponse | null,
  goal: WizardGoal
): GuidedCompareCategoryMeta[] {
  const all: Array<{
    id: GuidedCompareCategoryId;
    title: string;
    subtitle: string;
    currentSummary: string;
    defaultGoal: WizardGoal;
    isHotendList?: boolean;
    visible: boolean;
  }> = [
    {
      id: "toolheads",
      title: "Compare Toolheads",
      subtitle: "Lighter printed, CPAP, metal & Bowden toolheads",
      currentSummary: `${spec.toolhead.name} (${Math.round(spec.toolhead.total_mass_g)}g)`,
      defaultGoal: goal === "flow" ? "accel" : goal,
      visible: (catalog?.toolhead_presets?.length ?? 0) > 1,
    },
    {
      id: "panels",
      title: "Compare Panels & Enclosure",
      subtitle: "Open vs clip-in vs bolted Acrylic, ACM, Aluminum & top panel",
      currentSummary: describePanelsShort(spec),
      defaultGoal: goal === "flow" ? "stiffness" : goal,
      visible: isBoxFrame(spec),
    },
    {
      id: "hotends",
      title: "Compare Hotends & Nozzles",
      subtitle: "Compatible hotends, nozzle sizes & materials for flow",
      currentSummary: `${spec.toolhead.hotend.name} · ${spec.toolhead.hotend.nozzle_diameter_mm} mm`,
      defaultGoal: "flow",
      isHotendList: true,
      visible: true,
    },
    {
      id: "gantry_belts",
      title: "Compare Gantry & Belts",
      subtitle: spec.architecture === "corexy" ? "2WD vs AWD, 6–10 mm belts, kits & pulleys" : "Belt widths, tension & pulleys",
      currentSummary: `${spec.architecture === "corexy" ? `${spec.gantry.drive_mode.toUpperCase()} · ` : ""}${spec.gantry.belt.type.replace(/^gt2_/i, "2GT ")} @ ${Math.round(spec.gantry.belt.pretension_n)} N`,
      defaultGoal: goal === "flow" ? "accel" : goal,
      visible: true,
    },
    {
      id: "frame_bracing",
      title: "Compare Frame, Bracing & Feet",
      subtitle: "3030/4040, gussets, flat bars, halo/portal, fill & feet",
      currentSummary: `${spec.frame.profile.replace(/^extrusion_/, "")} · ${FEET_SHORT[spec.frame.feet_type ?? "rubber_feet"] ?? "Feet"}`,
      defaultGoal: goal === "flow" ? "stiffness" : goal,
      visible: true,
    },
    {
      id: "xbeam_rails",
      title: "Compare X-Beam & Linear Rails",
      subtitle: "Aluminum vs Carbon/Ti beams, MGN9/12, hollow & preload",
      currentSummary: `${spec.gantry.x_beam_profile.replace(/^extrusion_/, "")} · ${spec.gantry.x_rail_profile.replace(/_rail$/, "").toUpperCase()}`,
      defaultGoal: goal === "flow" ? "accel" : goal,
      visible: true,
    },
    {
      id: "motors_power",
      title: "Compare Motors & Power",
      subtitle: "Stepper models, 24V vs 48V supply & run current",
      currentSummary: `${Math.round(spec.kinematics.xy_stepper.supply_voltage_v)}V · ${(spec.kinematics.xy_stepper.run_current_a ?? 1.2).toFixed(1)} A`,
      defaultGoal: goal === "flow" ? "accel" : goal,
      visible: true,
    },
    {
      id: "probes_mounts",
      title: "Compare Probes & Mounts",
      subtitle: "Tap vs Beacon/Cartographer & printed vs CF vs CNC mounts",
      currentSummary: `${PROBE_SHORT[spec.toolhead.z_probe_type ?? "static_eddy"] ?? "Probe"} · ${BRACKET_SHORT[spec.gantry.bracket_material ?? "abs_printed"] ?? "Mounts"}`,
      defaultGoal: goal === "flow" ? "quality" : goal,
      visible: true,
    },
    {
      id: "bed_z",
      title: "Compare Bed & Z-Axis",
      subtitle: "Plate thickness, kinematic mounts & Z-drive upgrades",
      currentSummary: `${spec.bed.plate_thickness_mm} mm · ${BED_MOUNT_SHORT[spec.bed.mount_type ?? "trident_3pt_standoffs"] ?? "Bed"}`,
      defaultGoal: goal === "flow" ? "stiffness" : goal,
      visible: true,
    },
  ];

  const categories: GuidedCompareCategoryMeta[] = [];
  for (const item of all) {
    if (!item.visible) continue;
    const opts = buildGuidedCompareOptions(item.id, spec, catalog);
    if (opts.length === 0) continue;
    categories.push({
      id: item.id,
      title: item.title,
      subtitle: item.subtitle,
      currentSummary: item.currentSummary,
      optionCount: opts.length,
      defaultGoal: item.defaultGoal,
      isHotendList: item.isHotendList,
    });
  }
  return categories;
}

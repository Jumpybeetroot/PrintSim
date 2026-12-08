import React, { useEffect, useRef, useState } from "react";
import { applyToolheadPreset, applyToolheadExtruder } from "../utils/toolheadPresets";
import { humanizeId } from "../utils/displayText";
import {
  AccelerometerSourceType,
  CadSuperelementSummary,
  CatalogResponse,
  ConduitEntryWallType,
  CpapSupportType,
  ExtruderPresetType,
  PrinterSpecData,
  SimulationResponse,
  ToolheadBoardMountStyle,
  ToolheadBoardMountType,
  ToolheadBoardPresetType,
  ToolheadConstructionCatalogItem,
  ToolheadConstructionType,
  ToolheadMountMaterial,
  ToolheadPresetItem,
  UmbilicalRubbingType,
  UmbilicalSupportType,
  UmbilicalType,
  ZProbeType,
} from "../types";
import {
  ModelOverrideControl,
  PresetAffectsStrip,
  clearModelOverrideGroup,
} from "./ModelOverrideControl";
import { DebouncedNumberInput } from "./DebouncedNumberInput";

export interface BakedHardwareAssetManifest {
  asset_id?: string;
  category?: string;
  name?: string;
  reference_material_id?: string;
  mass_kg?: number;
  com_mm?: [number, number, number];
  port0_mm?: [number, number, number];
  port1_mm?: [number, number, number];
  port_stiffness_n_per_mm?: { kx?: number; ky?: number; kz?: number };
  element_type?: string;
  num_elements?: number;
  cad_trust_pct?: number;
  visual_glb_url?: string;
}

export interface BakedHardwareAssetsResponse {
  hotends?: Record<string, BakedHardwareAssetManifest>;
  toolheads?: Record<string, BakedHardwareAssetManifest>;
  assemblies?: Record<string, BakedHardwareAssetManifest>;
  gantry_brackets?: Record<string, BakedHardwareAssetManifest>;
}

let bakedHardwareAssetsCache: BakedHardwareAssetsResponse | null = null;
let bakedHardwareAssetsPromise: Promise<BakedHardwareAssetsResponse> | null = null;

function fetchBakedHardwareAssets(): Promise<BakedHardwareAssetsResponse> {
  if (bakedHardwareAssetsCache) return Promise.resolve(bakedHardwareAssetsCache);
  if (!bakedHardwareAssetsPromise) {
    bakedHardwareAssetsPromise = fetch("/api/assets/hardware")
      .then((res) => (res.ok ? (res.json() as Promise<BakedHardwareAssetsResponse>) : {}))
      .then((data) => {
        bakedHardwareAssetsCache = data && typeof data === "object" ? data : {};
        return bakedHardwareAssetsCache;
      })
      .catch(() => {
        bakedHardwareAssetsPromise = null;
        return {};
      });
  }
  return bakedHardwareAssetsPromise;
}

export function useBakedHardwareAssets(): BakedHardwareAssetsResponse {
  const [assets, setAssets] = useState<BakedHardwareAssetsResponse>(
    () => bakedHardwareAssetsCache ?? {}
  );
  useEffect(() => {
    let active = true;
    fetchBakedHardwareAssets().then((data) => {
      if (active) setAssets(data);
    });
    return () => {
      active = false;
    };
  }, []);
  return assets;
}

export const fmtMassG = (g: number): string =>
  Math.abs(g - Math.round(g)) < 0.05 ? `${Math.round(g)}` : g.toFixed(1);

export const cadHarmonicTipStiffness = (se?: CadSuperelementSummary | null): number | null => {
  const kx = se?.port_stiffness_n_per_mm?.kx;
  const ky = se?.port_stiffness_n_per_mm?.ky;
  if (kx && ky && Number.isFinite(kx) && Number.isFinite(ky) && kx > 0 && ky > 0) {
    return 2 / (1 / kx + 1 / ky);
  }
  return null;
};

export const formatElemCount = (n?: number): string => {
  if (!Number.isFinite(n) || !n) return "—";
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : n.toLocaleString();
};

export const formatCadCmsTooltip = (se: CadSuperelementSummary): string => {
  const elemLabel = se.element_type ? se.element_type.toUpperCase() : "TET";
  const elems = Number.isFinite(se.num_elements) ? se.num_elements.toLocaleString() : "—";
  const kx = Number.isFinite(se.port_stiffness_n_per_mm?.kx)
    ? Math.round(se.port_stiffness_n_per_mm.kx).toLocaleString()
    : "—";
  const ky = Number.isFinite(se.port_stiffness_n_per_mm?.ky)
    ? Math.round(se.port_stiffness_n_per_mm.ky).toLocaleString()
    : "—";
  const kz = Number.isFinite(se.port_stiffness_n_per_mm?.kz)
    ? Math.round(se.port_stiffness_n_per_mm.kz).toLocaleString()
    : "—";
  const trust = se.cad_trust_pct != null ? ` · ${Math.round(se.cad_trust_pct)}% trust` : "";
  return `CAD CMS 3D Superelement: ${se.name} (${elems} ${elemLabel} elements · tip stiffness Kx ${kx} / Ky ${ky} / Kz ${kz} N/mm${trust})`;
};

const MOUNT_MATERIAL_OPTIONS: Array<{
  id: ToolheadMountMaterial;
  label: string;
  shortLabel: string;
}> = [
  { id: "abs_printed", label: "Printed ABS (2.1 GPa)", shortLabel: "Printed ABS" },
  { id: "abs_gf_printed", label: "Printed ABS-GF25 (3.75 GPa)", shortLabel: "Printed ABS-GF25" },
  { id: "pet_cf_printed", label: "Printed PET-CF15 (5.2 GPa)", shortLabel: "Printed PET-CF15" },
  { id: "pa12_cf_printed", label: "Printed PA12-CF (3.3 GPa)", shortLabel: "Printed PA12-CF" },
  { id: "pc_pbt_gf_printed", label: "Printed PC-PBT-GF (6.1 GPa)", shortLabel: "Printed PC-PBT-GF" },
  { id: "ppa_cf_printed", label: "Printed PPA-CF (10.8 GPa)", shortLabel: "Printed PPA-CF" },
  { id: "pps_cf_printed", label: "Printed PPS-CF (9.2 GPa)", shortLabel: "Printed PPS-CF" },
  { id: "slm_aluminum", label: "SLM AlSi10Mg (68 GPa)", shortLabel: "SLM AlSi10Mg" },
  { id: "slm_ti6al4v", label: "SLM Ti-6Al-4V Gr.5/23 (110 GPa)", shortLabel: "SLM Ti-6Al-4V" },
  { id: "slm_maraging_steel", label: "SLM MS1 Steel (180 GPa)", shortLabel: "SLM MS1" },
  { id: "slm_316l_steel", label: "SLM 316L Steel (185 GPa)", shortLabel: "SLM 316L" },
  { id: "slm_17_4ph_steel", label: "SLM 17-4PH H900 (190 GPa)", shortLabel: "SLM 17-4PH" },
  { id: "sheet_metal_steel", label: "Sheet Metal Steel (200 GPa)", shortLabel: "Sheet Metal Steel" },
  { id: "aluminum_6061_t6", label: "CNC Al 6061-T6 (68.9 GPa)", shortLabel: "CNC Al 6061" },
  { id: "aluminum_7075_t6", label: "CNC Al 7075-T6 (71.7 GPa)", shortLabel: "CNC Al 7075" },
];

const TOOLHEAD_PART_MATERIAL_OPTIONS: Array<{
  id: string;
  label: string;
  shortLabel: string;
}> = [
  { id: "abs_printed", label: "Printed ABS (2.1 GPa)", shortLabel: "ABS" },
  { id: "abs_gf_printed", label: "Printed ABS-GF25 (3.75 GPa)", shortLabel: "ABS-GF25" },
  { id: "pet_cf_printed", label: "Printed PET-CF15 (5.2 GPa)", shortLabel: "PET-CF" },
  { id: "pa12_cf_printed", label: "Printed PA12-CF (3.3 GPa)", shortLabel: "PA12-CF" },
  { id: "pc_pbt_gf_printed", label: "Printed PC-PBT-GF (6.1 GPa)", shortLabel: "PC-PBT-GF" },
  { id: "ppa_cf_printed", label: "Printed PPA-CF (10.8 GPa)", shortLabel: "PPA-CF" },
  { id: "pps_cf_printed", label: "Printed PPS-CF (9.2 GPa)", shortLabel: "PPS-CF" },
  { id: "carbon_fiber_plate", label: "3K Carbon Fiber Plate (58 GPa)", shortLabel: "3K CF Plate" },
  { id: "slm_aluminum", label: "SLM AlSi10Mg (68 GPa)", shortLabel: "SLM Al" },
  { id: "slm_ti6al4v", label: "SLM Ti-6Al-4V Gr.5/23 (110 GPa)", shortLabel: "SLM Ti64" },
  { id: "slm_maraging_steel", label: "SLM MS1 Steel (180 GPa)", shortLabel: "SLM MS1" },
  { id: "slm_316l_steel", label: "SLM 316L Steel (185 GPa)", shortLabel: "SLM 316L" },
  { id: "slm_17_4ph_steel", label: "SLM 17-4PH H900 (190 GPa)", shortLabel: "SLM 17-4PH" },
  { id: "sheet_metal_steel", label: "Sheet Metal Steel (200 GPa)", shortLabel: "Steel Sheet" },
  { id: "aluminum_6061_t6", label: "CNC Al 6061-T6 (68.9 GPa)", shortLabel: "CNC Al 6061" },
  { id: "aluminum_7075_t6", label: "CNC Al 7075-T6 (71.7 GPa)", shortLabel: "CNC Al 7075" },
  { id: "titanium_grade5", label: "CNC Ti-6Al-4V Gr.5 (113.8 GPa)", shortLabel: "CNC Ti64" },
];

const TOOLHEAD_CONSTRUCTION_OPTIONS: ToolheadConstructionCatalogItem[] = [
  {
    id: "multi_piece_clamshell",
    name: "Multi-Piece Clamshell (StealthBurner / Afterburner)",
    short_name: "Multi-Piece Clamshell",
    body_stiffness_base_n_per_mm: 420,
    torsion_mult: 0.72,
    mass_delta_g: 15,
    notes: "Stacked printed halves + separate shroud; extra bolted seams add compliance and mass.",
  },
  {
    id: "compact_cage",
    name: "Compact Open-Cage Box (XOL / Dragon Burner / A4T)",
    short_name: "Compact Cage",
    body_stiffness_base_n_per_mm: 680,
    torsion_mult: 1.0,
    mass_delta_g: 0,
    notes: "Single-piece boxed truss around the hotend; balanced stiffness-to-weight baseline.",
  },
  {
    id: "plate_sandwich_cf",
    name: "Plate Sandwich + Standoffs (Archetype / VzBot / EVA)",
    short_name: "Plate Sandwich",
    body_stiffness_base_n_per_mm: 950,
    torsion_mult: 1.18,
    mass_delta_g: -12,
    notes: "Front/rear structural plates tied with metal standoffs; high bending stiffness with low mass.",
  },
  {
    id: "extruder_as_chassis",
    name: "Integrated Extruder-as-Chassis (Direct-Bolted Core)",
    short_name: "Extruder-as-Chassis",
    body_stiffness_base_n_per_mm: 1250,
    torsion_mult: 1.32,
    mass_delta_g: -25,
    notes: "Direct-bolted extruder housing acts as the load path, eliminating redundant brackets and overhang.",
  },
  {
    id: "cnc_monoblock",
    name: "CNC Monoblock / Ribbed Billet Chassis",
    short_name: "CNC Monoblock",
    body_stiffness_base_n_per_mm: 2400,
    torsion_mult: 1.75,
    mass_delta_g: 18,
    notes: "One-piece machined ribbed chassis; eliminates inter-part joint slip for maximum tip rigidity.",
  },
  {
    id: "cantilever_bowden",
    name: "Minimalist Bowden / Remote-Drive Mount",
    short_name: "Bowden Mount",
    body_stiffness_base_n_per_mm: 520,
    torsion_mult: 0.85,
    mass_delta_g: -65,
    notes: "Minimalist hotend-only bracket with remote extruder; drastically cuts moving mass.",
  },
];

function inferToolheadConstruction(
  spec: PrinterSpecData,
  sim: SimulationResponse | null
): ToolheadConstructionType {
  if (spec.toolhead.body_construction) return spec.toolhead.body_construction;
  const simConstruction = sim?.geometry?.toolhead_structure?.body_construction;
  if (simConstruction) return simConstruction;
  if (spec.toolhead.extruder?.type === "bowden") return "cantilever_bowden";
  const pid = (spec.toolhead.preset_id || "").toLowerCase();
  if (pid.includes("stealthburner") || pid.includes("afterburner") || pid.includes("heavy_uhf")) {
    return "multi_piece_clamshell";
  }
  if (pid.includes("archetype") || pid.includes("vz") || pid.includes("eva")) {
    return "plate_sandwich_cf";
  }
  if (pid.includes("cnc")) {
    return "cnc_monoblock";
  }
  return "compact_cage";
}


const FALLBACK_Z_PROBE_PARAMS: Record<
  ZProbeType,
  { compliance_factor: number; cog_y_shift_mm: number }
> = {
  static_eddy: { compliance_factor: 1.0, cog_y_shift_mm: 0.0 },
  cartographer_v3: { compliance_factor: 1.0, cog_y_shift_mm: 0.0 },
  cartographer_flat: { compliance_factor: 1.0, cog_y_shift_mm: 0.0 },
  cartographer_low_profile: { compliance_factor: 1.0, cog_y_shift_mm: 0.0 },
  beacon_revh: { compliance_factor: 1.0, cog_y_shift_mm: 0.0 },
  beacon_low_profile: { compliance_factor: 1.0, cog_y_shift_mm: 0.0 },
  klicky_inductive: { compliance_factor: 0.98, cog_y_shift_mm: -1.5 },
  cnc_tap: { compliance_factor: 0.58, cog_y_shift_mm: -6.5 },
  printed_tap: { compliance_factor: 0.34, cog_y_shift_mm: -8.5 },
};


const FALLBACK_TOOLHEAD_PRESETS: ToolheadPresetItem[] = [
  {
    preset_id: "stealthburner",
    extruder_gear_ratio: 5,
    extruder_max_push_force_n: 60,
    name: "Voron StealthBurner + CW2",
    total_mass_g: 398,
    cog_offset_mm: [0, -42, 16],
    nozzle_offset_mm: [0, -52, -51],
    mount_material: "abs_printed",
    body_construction: "multi_piece_clamshell",
    internal_stiffness_n_per_mm: 350,
    z_probe_type: "static_eddy",
    default_hardware_summary:
      "Official Stealthburner_CW2.5 STEP (198 cm³ ABS ~158 g) + LDO-36STH20 (85 g) + BMG (26 g) + 5015/4010 fans (42 g) + HIWIN MGN12H carriage (54 g) + PCB/LEDs/hardware (~33 g) = 398 g on-rail excl. hotend (444 g w/ Dragon HF; CW2 motor pulls CoG to Z +16 mm).",
  },
  {
    preset_id: "stealthburner_tap",
    extruder_gear_ratio: 5,
    extruder_max_push_force_n: 60,
    name: "Voron StealthBurner + Printed Tap",
    total_mass_g: 438,
    cog_offset_mm: [0, -42, 14],
    nozzle_offset_mm: [0, -52, -51],
    mount_material: "abs_printed",
    body_construction: "multi_piece_clamshell",
    internal_stiffness_n_per_mm: 350,
    z_probe_type: "printed_tap",
    default_hardware_summary:
      "StealthBurner + CW2 with Printed Voron Tap carriage (+40 g net over stock X-carriage for 50 mm MGN9H rail/block, PCB & magnets; -8.5 mm additional Y shift applied by printed_tap) = 438 g on-rail excl. hotend (484 g w/ Dragon HF).",
  },
  {
    preset_id: "xol_compact",
    extruder_gear_ratio: 5,
    extruder_max_push_force_n: 60,
    name: "XOL 2 Compact Dual-4010",
    total_mass_g: 278,
    cog_offset_mm: [0, -36, 10],
    nozzle_offset_mm: [0, -47, -49.5],
    mount_material: "pa12_cf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 650,
    z_probe_type: "static_eddy",
    default_hardware_summary:
      "Official Xol Assembly STEP (60.4 cm³ ASA ~51 g) + Sherpa Mini w/ 36STH20 (115 g) + 2×4010 blowers & 2510 fan (36.4 g) + HIWIN MGN12H carriage (54 g) + EBB36/probe/hardware (~22 g) = 278 g on-rail excl. hotend (328 g w/ Rapido HF; ~274 g off-rail).",
  },
  {
    preset_id: "a4t_beacon",
    extruder_gear_ratio: 5,
    extruder_max_push_force_n: 60,
    envelope_mm: [70, 70, 73],
    name: "A4T + WW-BMG/WWG2 + Static Beacon",
    total_mass_g: 298,
    cog_offset_mm: [0, -37, 8],
    nozzle_offset_mm: [0, -47.35, -50],
    mount_material: "ppa_cf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 1150,
    z_probe_type: "static_eddy",
    default_hardware_summary:
      "Official A4T Cowling + HE Duct + Xol Carriage STEPs (71.8 cm³ ~60 g ASA) + WW-BMG/WWG2 (~134 g) + 2×4010 blowers & Delta 2510 (36.4 g) + HIWIN MGN12H carriage (54 g) + Beacon/LEDs/hardware (~13 g) = 298 g on-rail excl. hotend (344 g w/ Dragon HF; ~290 g off-rail).",
  },
  {
    preset_id: "dragon_burner",
    extruder_gear_ratio: 7.5,
    extruder_max_push_force_n: 92,
    name: "Dragon Burner V8 (Orbiter 2 + Dual-4010)",
    total_mass_g: 272,
    cog_offset_mm: [0, -37, 4.5],
    nozzle_offset_mm: [0, -43, -50],
    mount_material: "pa12_cf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 720,
    z_probe_type: "static_eddy",
    default_hardware_summary:
      "Official Dragon_Burner_v0.2_v8 STEP (27.7 cm³ core + ~18 cm³ MGN12H carriage = 37.5 g ABS) + Orbiter v2.0 (135 g) + 2×4010 blowers & 3010 fan (32 g) + HIWIN MGN12H carriage (54 g) + Beacon/hardware (~13.5 g) = 272 g on-rail excl. hotend (318 g w/ Dragon HF; ~264 g off-rail).",
  },
  {
    preset_id: "eva3",
    extruder_gear_ratio: 7.5,
    extruder_max_push_force_n: 92,
    name: "RatRig EVA 3 + Orbiter 2 + SuperPINDA",
    total_mass_g: 340,
    cog_offset_mm: [0, -7, 26],
    nozzle_offset_mm: [0, -28.65, -43.8],
    offset_datum_rail_mount: "top",
    mount_material: "pet_cf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 550,
    z_probe_type: "klicky_inductive",
    envelope_mm: [67.7, 140.2, 145.6],
    default_hardware_summary:
      "Official EVA 3 Onshape CAD (113.7 cm³ printed core = 95.5 g ASA/PET-CF) + Orbiter 2.0 (135 g) + 5015 blower (27 g) + HIWIN MGN12C top carriage (34 g) + fasteners & probe (28.5 g) = 320 g on-rail w/ MGN12C (340 g in the 54 g MGN12H convention) excl. hotend (370 g dressed w/ Rapido 2 HF).",
  },
  {
    preset_id: "archetype_cpap",
    extruder_gear_ratio: 5,
    extruder_max_push_force_n: 55,
    envelope_mm: [59.7, 93.9, 134.1],
    name: "Archetype Breakneck CPAP (Sherpa Micro)",
    total_mass_g: 248,
    cog_offset_mm: [0, -38.5, 12],
    nozzle_offset_mm: [0, -45, -57.5],
    mount_material: "ppa_cf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 950,
    z_probe_type: "static_eddy",
    cpap_blower_id: "ws7040_24v",
    cpap_hose_id_mm: 19,
    default_hardware_summary:
      "Official Archetype Public CAD STEP (Breakneck v24: 81.5 cm³ printed core/duct/rear-bar ~68.4 g) + Sherpa Micro (105 g) + 2510 heatsink fan (6.4 g) + HIWIN MGN12H carriage (54 g) + Beacon & hardware (~14.3 g) + remote 19 mm CPAP hose = 248 g on-rail excl. hotend (344 g w/ Goliath Air; nozzle Z -64 mm UHF / -74 mm Goliath).",
  },
  {
    preset_id: "monolith_toolhead_cpap",
    extruder_gear_ratio: 18.5,
    extruder_max_push_force_n: 72,
    envelope_mm: [52, 56, 78],
    name: "Monolith Toolhead (Belt-Coplanar CPAP + 37:2 Worm)",
    total_mass_g: 218,
    cog_offset_mm: [0, -28.0, -1.5],
    nozzle_offset_mm: [0, -34, -52],
    mount_material: "slm_aluminum",
    body_construction: "cnc_monoblock",
    internal_stiffness_n_per_mm: 2400,
    z_probe_type: "static_eddy",
    cpap_blower_id: "ws7040_24v",
    cpap_hose_id_mm: 15,
    shared_heatsink_cpap_duct: true,
    belt_plane_z_offset_mm: -1.5,
    default_hardware_summary:
      "BOM V0.20 + CloakedWayne ~750 g 300 mm comparison: SLM AlSi10Mg main body w/ CPAP ducts-as-heatsink (~45 g) + SLM airflow shield (~3 g) + SLM Ti hotend brace (~7 g) + SLM/milled Al belt clamp (6.6 g / 2.47 cm³) + 37:2 double-start worm w/ Bondtech plastic LGX/HGX gear & LDO-36STH17 (96 g; ~111 g w/ 20 mm integrated-worm stepper) + LDO MGN12H Z2 (48.3 g) + rear Beacon RevH Normal & hardware (~12 g) = 218 g on-rail excl. hotend (270 g dressed w/ 52 g HF3 45 mm Al-block hotend).",
  },
  {
    preset_id: "microwaved_bowden",
    extruder_gear_ratio: 5,
    extruder_max_push_force_n: 55,
    cpap_blower_id: "ws7040_24v",
    cpap_hose_id_mm: 15,
    name: "Microwaved Bowden SLM (CPAP + Beacon)",
    total_mass_g: 130,
    cog_offset_mm: [0, -23.8, -2],
    nozzle_offset_mm: [0, -32.8, -35.5],
    mount_material: "slm_aluminum",
    body_construction: "cnc_monoblock",
    internal_stiffness_n_per_mm: 5340,
    z_probe_type: "static_eddy",
    extruder_type: "bowden",
    default_hardware_summary:
      "Remote Bowden extruder (no onboard motor) — 130 g on-rail includes SLM 3D-printed AlSi10Mg body (43.4 g), SLM Ti-6Al-4V bottom brace & nozzle shield (2.9 g), LDO MGN12H carriage (48.3 g), Monolith SLM belt clamp (6.6 g Al / 19.7 g 316L SS), Beacon RevH & ECAS/fasteners (hotend added separately).",
  },
  {
    preset_id: "microwaved_bowden_chube",
    extruder_gear_ratio: 5,
    extruder_max_push_force_n: 55,
    cpap_blower_id: "ws7040_24v",
    cpap_hose_id_mm: 15,
    name: "Microwaved Bowden Chube V1 SLM (CPAP + Beacon)",
    total_mass_g: 135,
    cog_offset_mm: [0, -25.8, -3],
    nozzle_offset_mm: [0, -35.8, -38.5],
    mount_material: "slm_aluminum",
    body_material: "slm_aluminum",
    body_construction: "cnc_monoblock",
    internal_stiffness_n_per_mm: 2990,
    z_probe_type: "static_eddy",
    extruder_type: "bowden",
    default_hardware_summary:
      "Remote Bowden extruder (no onboard motor) — 135 g on-rail includes SLM 3D-printed AlSi10Mg Chube V1 body (~55.9 g), LDO MGN12H carriage (48.3 g), Monolith SLM belt clamp (6.6 g Al / 19.7 g 316L SS), Beacon RevH & ECAS/fasteners (hotend added separately).",
  },
  {
    preset_id: "el_fuego",
    extruder_gear_ratio: 5,
    extruder_max_push_force_n: 55,
    name: "El Fuego SLM (CPAP + Sherpa Micro + Beacon)",
    total_mass_g: 326,
    cog_offset_mm: [0, -25.7, 2],
    nozzle_offset_mm: [-0.3, -42.9, -63.7],
    mount_material: "slm_aluminum",
    body_material: "slm_aluminum",
    body_construction: "cnc_monoblock",
    internal_stiffness_n_per_mm: 1007,
    z_probe_type: "static_eddy",
    cpap_blower_id: "wm7575_220vac",
    cpap_hose_id_mm: 19,
    shared_heatsink_cpap_duct: true,
    extruder_type: "direct_drive",
    default_hardware_summary:
      "Designer's scale reading: KhaymKhaym weighed his finished El Fuego at 362 g (Fusion estimate 354 g; Monolith Discord, 2025-08-07) with the Agua Fuego SLM body, Burgo's metal SLM Sherpa Micro + NEMA14 pancake, Chube Air, Beacon and loose leads, and no rail block. 326 g on-rail excl. hotend = 362 - 79 g dressed Chube Air - ~5 g leads + 48.3 g LDO MGN12H carriage. The 94.2 g 3-part SLM CAD chassis (AlSi10Mg main body + Al belt plate + Ti extruder plate) leaves ~183 g for extruder, motor, Beacon and fasteners; a printed Sherpa Micro (~105 g w/ motor) is lighter. WM7575 CPAP (19 mm hose) w/ shared heatsink bleed. Hotend added separately; 3D mesh renders chassis only.",
  },
  {
    preset_id: "takeoff_wc",
    extruder_gear_ratio: 13.5,
    extruder_max_push_force_n: 68.6,
    name: "Takeoff v2.2 WC SLM (Dual 3628 + LGX Lite Pro + Beacon)",
    total_mass_g: 420,
    cog_offset_mm: [0, -38.7, 7.9],
    nozzle_offset_mm: [0, -42, -68],
    mount_material: "slm_aluminum",
    body_material: "slm_aluminum",
    body_construction: "cnc_monoblock",
    internal_stiffness_n_per_mm: 1588,
    z_probe_type: "static_eddy",
    extruder_type: "direct_drive",
    default_hardware_summary:
      "Open-source SLM AlSi10Mg Takeoff v2.2 Water-Cooled toolhead (Kizime123/Takeoff-Toolhead, mainbody by TurtleCrawler): 55.5 g WC mainbody + 11.4 g Top Plate A + 24.0 g SLM ducts + 2.4 g belt clamps + 2x Delta 3628 fans (64.4 g) + Bondtech LGX Lite Pro (187 g) + LDO MGN12H carriage (48.3 g) + Beacon RevH (8 g) + fasteners/water fittings (~19 g) = 420 g on-rail excl. hotend (Chube Conduction ~90 g added separately; Port 1 at [0, -19, -2] mm from MGN12H face).",
  },
  {
    preset_id: "vz_printhead_cnc",
    extruder_gear_ratio: 6,
    extruder_max_push_force_n: 80,
    envelope_mm: [71.6, 102.3, 128.2],
    name: "VzBot Vz-Printhead CNC 6061 (HextrudORT Low + CPAP + Beacon)",
    total_mass_g: 272,
    cog_offset_mm: [1.9, -10.3, 13.4],
    nozzle_offset_mm: [-0.1, -22.4, -54.2],
    offset_datum_rail_mount: "top",
    mount_material: "aluminum_6061_t6",
    body_construction: "plate_sandwich_cf",
    internal_stiffness_n_per_mm: 1200,
    z_probe_type: "static_eddy",
    cpap_blower_id: "ws7040_24v",
    cpap_hose_id_mm: 15,
    extruder_type: "direct_drive",
    default_hardware_summary:
      "Mellow CNC Vz-Printhead on the official v24 cage layout (3.0 mm CNC 6061 plates, 40.8 g structural CAD cage) + HextrudORT Low + Moons NEMA14 + CPAP + Beacon = 244 g on-rail with the MGN9H (272 g MGN12H-convention) excl. hotend.",
  },
  {
    preset_id: "vz_printhead_printed",
    extruder_gear_ratio: 6,
    extruder_max_push_force_n: 80,
    envelope_mm: [71.6, 102.3, 128.2],
    name: "VzBot Vz-Printhead Printed v24 (ABS/ASA, HextrudORT Low + CPAP + Beacon)",
    total_mass_g: 276,
    cog_offset_mm: [1.9, -10.3, 13.4],
    nozzle_offset_mm: [-0.1, -22.4, -54.2],
    offset_datum_rail_mount: "top",
    mount_material: "abs_printed",
    body_construction: "plate_sandwich_cf",
    internal_stiffness_n_per_mm: 450,
    z_probe_type: "static_eddy",
    cpap_blower_id: "ws7040_24v",
    cpap_hose_id_mm: 15,
    extruder_type: "direct_drive",
    default_hardware_summary:
      "Exact official printed v24 Vz-Printhead cage (27.4 g ABS/ASA at 4 walls / 40-50% infill) + aluminium standoffs + HextrudORT Low + Moons NEMA14 + CPAP + Beacon = 248 g on-rail with the MGN9H (276 g MGN12H-convention) excl. hotend.",
  },
  {
    preset_id: "trinity_1_6_dav",
    extruder_max_push_force_n: 60,
    name: "WV-Design Trinity 1.6 (Dragon Ace Volcano + Dual-3628)",
    total_mass_g: 382,
    cog_offset_mm: [0, -28.2, 3.6],
    nozzle_offset_mm: [0, -32.74, -81.0],
    mount_material: "ppa_cf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 1350,
    z_probe_type: "static_eddy",
    belt_plane_z_offset_mm: -0.3,
    cpap_blower_id: "none",
    extruder_type: "direct_drive",
    extruder_gear_ratio: 6.25,
    default_hotend_preset_id: "trianglelab_dragon_ace_volcano",
    part_cooling_cfm: 20,
    envelope_mm: [114.3, 62.9, 155],
    default_hardware_summary:
      "Official WV-Design Trinity 1.6-stable STEP (65.9 cm³ unibody + 24.4 cm³ ducts = 88.9 g ABS-GF/PPA-CF) + FYSETC CNC Sherpa Mini v3 (135 g, 6.25:1) + dual Delta 3628 12V PWM fans (64.4 g, ~20 CFM) + Delta 2510 HEF + Monolith SLM clamp + Beacon + HIWIN MGN12H = 382 g on-rail excl. hotend (373 g off-rail dressed w/ 45 g DAV; CoG dead between rail balls).",
  },
  {
    preset_id: "trinity_1_6_chube",
    extruder_max_push_force_n: 60,
    name: "WV-Design Trinity 1.6 (Chube Compact + Dual-3628)",
    total_mass_g: 394,
    cog_offset_mm: [0, -28.5, 1.8],
    nozzle_offset_mm: [0, -32.74, -81.18],
    mount_material: "ppa_cf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 1350,
    z_probe_type: "static_eddy",
    belt_plane_z_offset_mm: -0.3,
    cpap_blower_id: "none",
    extruder_type: "direct_drive",
    extruder_gear_ratio: 6.25,
    default_hotend_preset_id: "chube_compact",
    part_cooling_cfm: 20,
    envelope_mm: [119.2, 60.9, 155],
    default_hardware_summary:
      "Official WV-Design Trinity 1.6-stable Chube Compact STEP (78.1 cm³ unibody + 24.2 cm³ ducts = 100.7 g ABS-GF/PPA-CF) + FYSETC CNC Sherpa Mini v3 (135 g, 6.25:1) + dual Delta 3628 12V PWM fans (64.4 g, ~20 CFM) + Delta 2510 HEF + Monolith SLM clamp + Beacon + HIWIN MGN12H = 394 g on-rail excl. hotend (403 g off-rail dressed w/ 63 g Chube Compact).",
  },
  {
    preset_id: "p4t",
    extruder_max_push_force_n: 92,
    name: "P4T v1.4 Unibody (Dual-4010, Orbiter 2, PET-CF)",
    total_mass_g: 369,
    cog_offset_mm: [0, -21.4, 6.4],
    nozzle_offset_mm: [0, -32.64, -76.0],
    mount_material: "pet_cf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 1070,
    z_probe_type: "static_eddy",
    belt_plane_z_offset_mm: 0,
    cpap_blower_id: "none",
    extruder_type: "direct_drive",
    extruder_gear_ratio: 7.5,
    default_hotend_preset_id: "trianglelab_dragon_ace_volcano",
    envelope_mm: [71.6, 69.3, 147.1],
    default_hardware_summary:
      "Official MonkeyBonkey22/P4T v1.4 STEP (87.2 cm³ PET-CF unibody + 4.8 cm³ Orbiter 2 braces = 102.3 g printed + 1.1 g A4T fan inserts) + Monolith SLM Al belt clamp (6.6 g, up to 12 mm belts) + 10°-tilted Orbiter v2.0 (135 g, 7.5:1) + dual 4010 blowers (24 g) + rear 2510 HEF (6.4 g) + Beacon/Cartographer (3.5 g) + fasteners (35.7 g) + HIWIN MGN12H (54 g) = 369 g on-rail excl. hotend (414 g dressed w/ 45 g DAV; 432 g w/ 63 g Chube Compact on shared Z -76.0 mm datum).",
  },
  {
    preset_id: "rx_toolhead_v55",
    extruder_max_push_force_n: 75,
    name: "RX Toolhead V5.5 (5015 Blower, Bambu H2S/H2D, PA12-CF)",
    total_mass_g: 328,
    cog_offset_mm: [1.4, -38.1, 14.5],
    nozzle_offset_mm: [0.28, -57.42, -50.59],
    mount_material: "pa12_cf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 578,
    z_probe_type: "static_eddy",
    belt_plane_z_offset_mm: 0,
    cpap_blower_id: "none",
    extruder_type: "direct_drive",
    extruder_gear_ratio: 5.89,
    default_hotend_preset_id: "bambu_h2d_hotend",
    envelope_mm: [57.3, 93.2, 141.6],
    default_hardware_summary:
      "Official Raidy RX Toolhead V5.5 STEP (Printables #1779906): 137.4 cm³ printed PA12-CF/ABS chassis (~115 g) + Bambu H2S/A1 9:53 helical extruder & P1S/X1C motor (92 g) + single 5015 blower (24.5 g) + side 2510 HEF (6.4 g) + rear EBB36 (13 g) + Eddy/Beacon/Cartographer probe (5.5 g) + fasteners/magnets (17.6 g) + HIWIN MGN12H (54 g) = 328 g on-rail excl. hotend (scale-weighed 312 g off-rail dressed / 366 g on-rail dressed w/ 38 g Bambu H2D hotend).",
  },
  {
    preset_id: "uap_v6",
    extruder_max_push_force_n: 60,
    name: "UAP V6 CPAP (Smolboi, Sherpa 5:1 + SLM Clamp)",
    total_mass_g: 312,
    cog_offset_mm: [0, -28.0, 5.0],
    nozzle_offset_mm: [0, -41.34, -69.61],
    mount_material: "pet_cf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 1100,
    z_probe_type: "static_eddy",
    belt_plane_z_offset_mm: 0,
    cpap_blower_id: "ws7040_24v",
    cpap_hose_id_mm: 15,
    extruder_type: "direct_drive",
    extruder_gear_ratio: 5.0,
    default_hotend_preset_id: "trianglelab_chc_xl",
    envelope_mm: [55.6, 102.5, 147.3],
    default_hardware_summary:
      "Official Smolboi UAP-V6.step (Printables 1353685, UAP_V6_FDM_X): 95.37 cm³ printed PET-CF (~95-101 g across 7 parts) + Monolith SLM universal belt clamp (6.6 g Al, up to 10 mm belts) + integrated Sherpa fixed-idler 5:1 extruder w/ rear-mounted LDO-36STH20-1004 (105 g) + 2510 heatsink fan (6.4 g) + Beacon/Cartographer (3.5 g) + fasteners (~40 g) + MGN12H (54 g) = 312 g on-rail excl. hotend (360 g w/ 48 g Trianglelab CHC XL; 408 g w/ 96 g Goliath Air).",
  },
  {
    preset_id: "fiberstream_cpap",
    extruder_max_push_force_n: 60,
    name: "Fiberstream CPAP (RIDGA/BMG, ABS-GF25)",
    total_mass_g: 298,
    cog_offset_mm: [0, -25.0, 4.0],
    nozzle_offset_mm: [0, -41.39, -69.84],
    mount_material: "abs_gf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 920,
    z_probe_type: "static_eddy",
    belt_plane_z_offset_mm: 0,
    cpap_blower_id: "ws7040_24v",
    cpap_hose_id_mm: 18,
    extruder_type: "direct_drive",
    extruder_gear_ratio: 5.0,
    default_hotend_preset_id: "mellow_goliath_air",
    envelope_mm: [63.1, 90.9, 125.9],
    default_hardware_summary:
      "Official Dr. Rafi (Shamoon78) FIbre_Steam_RIDGA_Goliath_Mgn12_Cpap18.stp (remixed by Smolboi / Printables 1219174): 94.78 cm³ printed Qidi ABS-GF25 (87.2 g across 6 parts) + integrated RIDGA/BMG 5:1 extruder w/ rear-mounted LDO-36STH20-1004 (115 g) + 2510 heatsink fan (6.4 g) + Beacon/Cartographer (3.5 g) + fasteners/standoffs (31.9 g) + MGN12H (54 g) = 298 g on-rail excl. hotend (348 g w/ 50 g Peopoly Lancer Long; 394 g w/ 96 g Mellow Goliath Air).",
  },
  {
    preset_id: "dreadnaught_cpap",
    extruder_max_push_force_n: 92,
    name: "Dreadnaught Multicore CPAP v1 (Orbiter 2)",
    total_mass_g: 321,
    cog_offset_mm: [0, -20.6, 15.1],
    nozzle_offset_mm: [0, -25.05, -86.8],
    mount_material: "pet_cf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 1000,
    z_probe_type: "static_eddy",
    belt_plane_z_offset_mm: 0,
    cpap_blower_id: "ws7040_24v",
    cpap_hose_id_mm: 16,
    extruder_type: "direct_drive",
    extruder_gear_ratio: 7.5,
    default_hotend_preset_id: "chube_air",
    envelope_mm: [54.8, 68.5, 126.5],
    default_hardware_summary:
      "Official Dreadnaught Toolhead CPAP v1.02 STEP (74.9 cm³ printed core, Chube-length ducts, clamps and braces = 79.2 g annealed PET-CF) + 43 g CAD fasteners + Orbiter 2 (135 g, 7.5:1) + Delta 2510 HEF + Beacon + HIWIN MGN12H = 321 g on-rail excl. hotend (400 g w/ 79 g Chube Air). Underslung hotend 2.05 mm in front of the carriage face; 16 mm CPAP hose.",
  },
  {
    preset_id: "sheethead",
    extruder_max_push_force_n: 92,
    name: "Sheethead Sheet-Metal CPAP (Nicorn, Orbiter 2 + MGN12H)",
    total_mass_g: 295,
    cog_offset_mm: [0, -30.5, 17.0],
    nozzle_offset_mm: [0, -44.61, -55.7],
    mount_material: "aluminum_5052_sheet",
    body_construction: "plate_sandwich_cf",
    internal_stiffness_n_per_mm: 2200,
    z_probe_type: "static_eddy",
    belt_plane_z_offset_mm: 0,
    cpap_blower_id: "ws7040_24v",
    cpap_hose_id_mm: 15,
    extruder_type: "direct_drive",
    extruder_gear_ratio: 7.5,
    default_hotend_preset_id: "mellow_goliath_air",
    envelope_mm: [64.1, 94.5, 112.8],
    default_hardware_summary:
      "Official Nicorn Sheethead_VZDuct v1.step (Printables 1748827): 6 laser-cut Al 5052 plates (4 mm Top/Bottom/Carrier/2x Clamp + 2 mm Shim = 59.5 g) + 4x M3x5x27 standoffs (3.6 g) = 62.9 g Tet10 bolted structural chassis + ~10 g M3/M2.5 fasteners + 26 g printed VZDuct CPAP duct + 135 g Orbiter 2/2.5 + ~7 g probe/ADXL + 54 g MGN12H = 295 g on-rail excl. hotend (~350-360 g w/ Rapido UHF, Contender UHF, or Goliath Air).",
  },
  {
    preset_id: "sphinx_tlw",
    extruder_max_push_force_n: 60,
    name: "Sphinx tLW CPAP (Sherpa Mini, Micro Bowden)",
    total_mass_g: 369,
    cog_offset_mm: [0, -13.6, 5.4],
    nozzle_offset_mm: [0, -33, -84.49],
    mount_material: "pet_cf_printed",
    body_construction: "compact_cage",
    internal_stiffness_n_per_mm: 900,
    z_probe_type: "static_eddy",
    cpap_blower_id: "ws7040_24v",
    cpap_hose_id_mm: 15,
    shared_heatsink_cpap_duct: true,
    extruder_type: "direct_drive",
    extruder_gear_ratio: 5,
    default_hotend_preset_id: "mellow_goliath_air",
    envelope_mm: [65, 81.7, 140.2],
    default_hardware_summary:
      "Official Sphinx tLW STEP (Goliath main body; 166.4 cm³ printed = 166 g ABS-CF at the designer's slicer masses) + Sherpa Mini (115 g, 5:1) + HIWIN MGN12H + Beacon + ~30 g BOM fasteners = 369 g on-rail excl. hotend (454 g w/ Goliath Air). Body wraps the X beam; one-piece printed CMS (0.55x); nozzle datum Z -84.49 mm, 2.9 mm under the shared ducts. Modelled in PET-CF15 (nearest to ABS-CF's 5.2 GPa). Extruder CoM estimated.",
  },
  {
    preset_id: "heavy_uhf_long",
    extruder_gear_ratio: 5,
    extruder_max_push_force_n: 60,
    name: "Heavy Long-Nozzle UHF Toolhead",
    total_mass_g: 475,
    cog_offset_mm: [0, -44, -34],
    nozzle_offset_mm: [0, -46, -78],
    mount_material: "abs_printed",
    body_construction: "multi_piece_clamshell",
    internal_stiffness_n_per_mm: 250,
    z_probe_type: "static_eddy",
    default_hardware_summary:
      "Worst-case heavy direct-drive extruder, multi-blower UHF ABS shroud, long-nozzle drop spacer, MGN12H carriage (54 g) & static eddy probe = 475 g on-rail excl. hotend (hotend added separately).",
  },
];

function toolheadPartMatShort(id?: string | null): string {
  if (!id) return "ABS";
  return TOOLHEAD_PART_MATERIAL_OPTIONS.find((m) => m.id === id)?.shortLabel ?? id.replace(/_/g, " ");
}


const Z_PROBE_OPTIONS: Array<{
  id: ZProbeType;
  label: string;
  shortLabel: string;
  group: "eddy" | "general";
  onboardAccel?: string;
  hint: string;
}> = [
  {
    id: "static_eddy",
    label: "None / Generic Rigid Eddy Baseline",
    shortLabel: "Static Eddy",
    group: "general",
    hint: "Rigid direct-bolt carriage mount baseline — zero Tap sliding-rail compliance penalty.",
  },
  {
    id: "cartographer_v3",
    label: "Cartographer 3D v3/v4 (Standard · 5.5 g · ADXL345)",
    shortLabel: "Cartographer v3",
    group: "eddy",
    onboardAccel: "ADXL345",
    hint: "Cartographer 3D v3/v4 eddy-current probe (5.5 g) with vertical JST-PH header and onboard ADXL345 selectable for input shaping.",
  },
  {
    id: "cartographer_flat",
    label: "Cartographer 3D v3/v4 (Flat Pack · 4.8 g · ADXL345)",
    shortLabel: "Carto Flat Pack",
    group: "eddy",
    onboardAccel: "ADXL345",
    hint: "Ultra-thin single-PCB Cartographer 3D Flat Pack (4.8 g, 2.6 mm stack) with onboard ADXL345 for tight X-carriage clearance.",
  },
  {
    id: "cartographer_low_profile",
    label: "Cartographer 3D v4 (Low-Profile · 5.2 g · ADXL345)",
    shortLabel: "Carto Low-Profile",
    group: "eddy",
    onboardAccel: "ADXL345",
    hint: "Low-profile right-angle rear-exit Cartographer 3D v4 (5.2 g, 105 °C Survey Touch) with onboard ADXL345.",
  },
  {
    id: "beacon_revh",
    label: "Beacon3D Rev H (Normal · 3.3 g · Accel)",
    shortLabel: "Beacon Rev H",
    group: "eddy",
    onboardAccel: "ADXL345-class",
    hint: "Beacon3D Rev H eddy-current probe (3.3 g, top cable exit) with integrated accelerometer bolted behind the nozzle.",
  },
  {
    id: "beacon_low_profile",
    label: "Beacon3D Rev H (Low-Profile · 3.1 g · Accel)",
    shortLabel: "Beacon Low-Profile",
    group: "eddy",
    onboardAccel: "ADXL345-class",
    hint: "Low-profile Beacon3D Rev H (3.1 g, rear cable exit) with integrated accelerometer for compact toolheads.",
  },
  {
    id: "klicky_inductive",
    label: "Klicky / Inductive",
    shortLabel: "Klicky / Inductive",
    group: "general",
    hint: "Rigid carriage mount — avoids Tap's sliding-rail compliance penalty while keeping high nozzle resonance.",
  },
  {
    id: "cnc_tap",
    label: "CNC Voron Tap",
    shortLabel: "CNC Tap",
    group: "general",
    hint: "Nozzle-tap MGN9 sliding rail adds extra carriage compliance in the nozzle load path.",
  },
  {
    id: "printed_tap",
    label: "Printed Voron Tap (soft)",
    shortLabel: "Printed Tap",
    group: "general",
    hint: "Printed sliding-rail Tap adds soft compliance in the nozzle load path — sharp resonance drop vs a rigid Beacon/Cartographer mount.",
  },
];

export interface DesignToolheadSectionProps {
  spec: PrinterSpecData;
  catalog: CatalogResponse;
  sim: SimulationResponse | null;
  showHints: boolean;
  advancedMode: boolean;
  update: (mutator: (draft: PrinterSpecData) => void, changeLabel?: string) => void;
  updatePositiveNum: (
    raw: string,
    mutator: (draft: PrinterSpecData, val: number) => void,
    changeLabelBuilder: (val: number) => string
  ) => void;
  materialLabel: (id: string) => string;
}

export const DesignToolheadSection: React.FC<DesignToolheadSectionProps> = ({
  spec,
  catalog,
  sim,
  showHints,
  advancedMode,
  update,
  updatePositiveNum,
  materialLabel,
}) => {
  const bakedAssets = useBakedHardwareAssets();

  const [cogYDraft, setCogYDraft] = useState<number>(
    Math.round(Math.abs(spec.toolhead.cog_offset_mm?.[1] ?? 18))
  );
  const cogYTimerRef = useRef<number | null>(null);

  const [cogZDraft, setCogZDraft] = useState<number>(
    Math.round(Math.abs(spec.toolhead.cog_offset_mm?.[2] ?? 25))
  );
  const cogZTimerRef = useRef<number | null>(null);

  const [nozzleZDraft, setNozzleZDraft] = useState<number>(
    Math.round(Math.abs(spec.toolhead.nozzle_offset_mm?.[2] ?? 62))
  );
  const nozzleZTimerRef = useRef<number | null>(null);

  const [carriagePlateThickDraft, setCarriagePlateThickDraft] = useState<number>(
    Number((spec.toolhead.carriage_plate_thickness_mm ?? 5.0).toFixed(1))
  );
  const carriagePlateThickTimerRef = useRef<number | null>(null);

  const [bodyWallThickDraft, setBodyWallThickDraft] = useState<number>(
    Number((spec.toolhead.body_wall_thickness_mm ?? 4.0).toFixed(1))
  );
  const bodyWallThickTimerRef = useRef<number | null>(null);

  const [hotendMountThickDraft, setHotendMountThickDraft] = useState<number>(
    Number((spec.toolhead.hotend_mount_thickness_mm ?? 8.0).toFixed(1))
  );
  const hotendMountThickTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (spec.toolhead.cog_offset_mm) {
      setCogYDraft(Math.round(Math.abs(spec.toolhead.cog_offset_mm[1] ?? 18)));
      setCogZDraft(Math.round(Math.abs(spec.toolhead.cog_offset_mm[2] ?? 25)));
    }
  }, [spec.toolhead.cog_offset_mm?.[1], spec.toolhead.cog_offset_mm?.[2]]);

  useEffect(() => {
    if (spec.toolhead.nozzle_offset_mm) {
      setNozzleZDraft(Math.round(Math.abs(spec.toolhead.nozzle_offset_mm[2] ?? 62)));
    } else {
      setNozzleZDraft(62);
    }
  }, [spec.toolhead.nozzle_offset_mm?.[2]]);

  useEffect(() => {
    setCarriagePlateThickDraft(
      Number((spec.toolhead.carriage_plate_thickness_mm ?? 5.0).toFixed(1))
    );
  }, [spec.toolhead.carriage_plate_thickness_mm]);

  useEffect(() => {
    setBodyWallThickDraft(Number((spec.toolhead.body_wall_thickness_mm ?? 4.0).toFixed(1)));
  }, [spec.toolhead.body_wall_thickness_mm]);

  useEffect(() => {
    setHotendMountThickDraft(
      Number((spec.toolhead.hotend_mount_thickness_mm ?? 8.0).toFixed(1))
    );
  }, [spec.toolhead.hotend_mount_thickness_mm]);

  useEffect(() => {
    return () => {
      if (cogYTimerRef.current != null) window.clearTimeout(cogYTimerRef.current);
      if (cogZTimerRef.current != null) window.clearTimeout(cogZTimerRef.current);
      if (nozzleZTimerRef.current != null) window.clearTimeout(nozzleZTimerRef.current);
      if (carriagePlateThickTimerRef.current != null)
        window.clearTimeout(carriagePlateThickTimerRef.current);
      if (bodyWallThickTimerRef.current != null) window.clearTimeout(bodyWallThickTimerRef.current);
      if (hotendMountThickTimerRef.current != null)
        window.clearTimeout(hotendMountThickTimerRef.current);
    };
  }, []);

  const specCogYAbs = Math.round(Math.abs(spec.toolhead.cog_offset_mm?.[1] ?? 18));
  const specCogZAbs = Math.round(Math.abs(spec.toolhead.cog_offset_mm?.[2] ?? 25));
  const specNozzleZAbs = Math.round(Math.abs(spec.toolhead.nozzle_offset_mm?.[2] ?? 62));

  const commitCogY = (rawVal: number) => {
    const val = Math.max(0, Math.min(250, Math.round(rawVal)));
    if (cogYTimerRef.current != null) {
      window.clearTimeout(cogYTimerRef.current);
      cogYTimerRef.current = null;
    }
    if (val === specCogYAbs) return;
    update(
      (d) => {
        const cur = d.toolhead.cog_offset_mm || [0, -18, -25];
        d.toolhead.cog_offset_mm = [cur[0], val === 0 ? 0 : -val, cur[2]];
        d.toolhead.preset_id = "custom";
      },
      `CoG Forward Y: ${specCogYAbs}mm → ${val}mm`
    );
  };

  const handleCogYSliderChange = (nextVal: number) => {
    setCogYDraft(nextVal);
    if (cogYTimerRef.current != null) window.clearTimeout(cogYTimerRef.current);
    cogYTimerRef.current = window.setTimeout(() => commitCogY(nextVal), 220);
  };

  const commitCogZ = (rawVal: number) => {
    const val = Math.max(0, Math.min(250, Math.round(rawVal)));
    if (cogZTimerRef.current != null) {
      window.clearTimeout(cogZTimerRef.current);
      cogZTimerRef.current = null;
    }
    if (val === specCogZAbs) return;
    update(
      (d) => {
        const cur = d.toolhead.cog_offset_mm || [0, -18, -25];
        d.toolhead.cog_offset_mm = [cur[0], cur[1], val === 0 ? 0 : -val];
        d.toolhead.preset_id = "custom";
      },
      `CoG Drop Z: ${specCogZAbs}mm → ${val}mm`
    );
  };

  const handleCogZSliderChange = (nextVal: number) => {
    setCogZDraft(nextVal);
    if (cogZTimerRef.current != null) window.clearTimeout(cogZTimerRef.current);
    cogZTimerRef.current = window.setTimeout(() => commitCogZ(nextVal), 220);
  };

  const commitNozzleZ = (rawVal: number) => {
    const val = Math.max(0, Math.min(250, Math.round(rawVal)));
    if (nozzleZTimerRef.current != null) {
      window.clearTimeout(nozzleZTimerRef.current);
      nozzleZTimerRef.current = null;
    }
    if (val === specNozzleZAbs) return;
    update(
      (d) => {
        const cur = d.toolhead.nozzle_offset_mm || [0, -22, -62];
        d.toolhead.nozzle_offset_mm = [cur[0], cur[1], val === 0 ? 0 : -val];
        d.toolhead.preset_id = "custom";
      },
      `Nozzle Drop Z: ${specNozzleZAbs}mm → ${val}mm`
    );
  };

  const handleNozzleZSliderChange = (nextVal: number) => {
    setNozzleZDraft(nextVal);
    if (nozzleZTimerRef.current != null) window.clearTimeout(nozzleZTimerRef.current);
    nozzleZTimerRef.current = window.setTimeout(() => commitNozzleZ(nextVal), 220);
  };

  const specHotendMassG = Math.round(spec.toolhead.hotend.mass_g ?? 45);
  const assembledToolheadMassG = Math.round(
    sim?.geometry?.toolhead_structure?.assembled_toolhead_mass_g ??
      spec.toolhead.total_mass_g + specHotendMassG
  );

  const specCarriagePlateThickMm = Number(
    (spec.toolhead.carriage_plate_thickness_mm ?? 5.0).toFixed(1)
  );
  const commitCarriagePlateThick = (rawVal: number) => {
    const val = Math.max(2.0, Math.min(15.0, Math.round(rawVal * 2) / 2));
    if (carriagePlateThickTimerRef.current != null) {
      window.clearTimeout(carriagePlateThickTimerRef.current);
      carriagePlateThickTimerRef.current = null;
    }
    if (Math.abs(val - specCarriagePlateThickMm) < 0.05) return;
    update(
      (d) => {
        d.toolhead.carriage_plate_thickness_mm = val;
        d.toolhead.preset_id = "custom";
      },
      `X-Carriage Plate Thickness: ${specCarriagePlateThickMm.toFixed(1)}mm → ${val.toFixed(1)}mm`
    );
  };
  const handleCarriagePlateThickSliderChange = (nextVal: number) => {
    const rounded = Math.round(nextVal * 2) / 2;
    setCarriagePlateThickDraft(rounded);
    if (carriagePlateThickTimerRef.current != null) {
      window.clearTimeout(carriagePlateThickTimerRef.current);
    }
    carriagePlateThickTimerRef.current = window.setTimeout(
      () => commitCarriagePlateThick(rounded),
      220
    );
  };

  const specBodyWallThickMm = Number((spec.toolhead.body_wall_thickness_mm ?? 4.0).toFixed(1));
  const commitBodyWallThick = (rawVal: number) => {
    const val = Math.max(2.0, Math.min(12.0, Math.round(rawVal * 2) / 2));
    if (bodyWallThickTimerRef.current != null) {
      window.clearTimeout(bodyWallThickTimerRef.current);
      bodyWallThickTimerRef.current = null;
    }
    if (Math.abs(val - specBodyWallThickMm) < 0.05) return;
    update(
      (d) => {
        d.toolhead.body_wall_thickness_mm = val;
        d.toolhead.preset_id = "custom";
      },
      `Toolhead Body Wall: ${specBodyWallThickMm.toFixed(1)}mm → ${val.toFixed(1)}mm`
    );
  };
  const handleBodyWallThickSliderChange = (nextVal: number) => {
    const rounded = Math.round(nextVal * 2) / 2;
    setBodyWallThickDraft(rounded);
    if (bodyWallThickTimerRef.current != null) {
      window.clearTimeout(bodyWallThickTimerRef.current);
    }
    bodyWallThickTimerRef.current = window.setTimeout(() => commitBodyWallThick(rounded), 220);
  };

  const specHotendMountThickMm = Number(
    (spec.toolhead.hotend_mount_thickness_mm ?? 8.0).toFixed(1)
  );
  const commitHotendMountThick = (rawVal: number) => {
    const val = Math.max(3.0, Math.min(20.0, Math.round(rawVal * 2) / 2));
    if (hotendMountThickTimerRef.current != null) {
      window.clearTimeout(hotendMountThickTimerRef.current);
      hotendMountThickTimerRef.current = null;
    }
    if (Math.abs(val - specHotendMountThickMm) < 0.05) return;
    update(
      (d) => {
        d.toolhead.hotend_mount_thickness_mm = val;
        d.toolhead.preset_id = "custom";
      },
      `Hotend Mount Thickness: ${specHotendMountThickMm.toFixed(1)}mm → ${val.toFixed(1)}mm`
    );
  };
  const handleHotendMountThickSliderChange = (nextVal: number) => {
    const rounded = Math.round(nextVal * 2) / 2;
    setHotendMountThickDraft(rounded);
    if (hotendMountThickTimerRef.current != null) {
      window.clearTimeout(hotendMountThickTimerRef.current);
    }
    hotendMountThickTimerRef.current = window.setTimeout(
      () => commitHotendMountThick(rounded),
      220
    );
  };

  const currentZProbe: ZProbeType = spec.toolhead.z_probe_type ?? "static_eddy";
  const zProbeCatalogEntry = catalog.z_probes?.find((p) => p.id === currentZProbe);
  const zProbeOptionMeta =
    Z_PROBE_OPTIONS.find((o) => o.id === currentZProbe) ?? Z_PROBE_OPTIONS[0];

  const toolheadPresets: ToolheadPresetItem[] =
    catalog.toolhead_presets && catalog.toolhead_presets.length > 0
      ? catalog.toolhead_presets
      : FALLBACK_TOOLHEAD_PRESETS;
  const toolheadConstructions: ToolheadConstructionCatalogItem[] =
    catalog.toolhead_constructions && catalog.toolhead_constructions.length > 0
      ? catalog.toolhead_constructions
      : TOOLHEAD_CONSTRUCTION_OPTIONS;
  const currentBodyConstruction: ToolheadConstructionType = inferToolheadConstruction(spec, sim);
  const selectedBodyConstruction: ToolheadConstructionCatalogItem =
    toolheadConstructions.find((c) => c.id === currentBodyConstruction) ??
    TOOLHEAD_CONSTRUCTION_OPTIONS[1];
  const currentMountMaterial: ToolheadMountMaterial =
    spec.toolhead.mount_material ?? "abs_printed";
  const currentCarriageMountMat: string =
    spec.toolhead.carriage_mount_material || currentMountMaterial;
  const currentBodyMat: string =
    spec.toolhead.body_material || currentMountMaterial;
  const currentHotendMountMat: string =
    spec.toolhead.hotend_mount_material || currentBodyMat;

  const useCadSuperelements = spec.use_cad_superelements ?? true;
  const activeCadSuperelements =
    sim?.geometry?.toolhead_structure?.cad_superelements_active ?? [];
  const activeToolheadCadCms = useCadSuperelements
    ? activeCadSuperelements.find((se) => se.category.toLowerCase().includes("toolhead"))
    : undefined;

  const effectiveHotendMassG =
    sim?.geometry?.toolhead_structure?.hotend_mass_g ?? specHotendMassG;
  const effectiveBodyMassG =
    sim?.geometry?.toolhead_structure?.toolhead_body_mass_g ?? spec.toolhead.total_mass_g;
  const effectiveCogMm =
    sim?.geometry?.toolhead_structure?.effective_cog_offset_mm ?? spec.toolhead.cog_offset_mm;

  const toolheadPresetIds = new Set(toolheadPresets.map((tp) => tp.preset_id));
  const extraBakedToolheads = Object.entries(bakedAssets.toolheads ?? {}).filter(
    ([assetId]) => !toolheadPresetIds.has(assetId)
  );

  const matchedToolheadPreset = toolheadPresets.find(
    (tp) =>
      tp.preset_id === spec.toolhead.preset_id &&
      Math.abs(tp.total_mass_g - spec.toolhead.total_mass_g) < 0.5 &&
      Math.round(Math.abs(tp.cog_offset_mm[1])) === specCogYAbs &&
      Math.round(Math.abs(tp.cog_offset_mm[2])) === specCogZAbs &&
      Math.round(Math.abs(tp.nozzle_offset_mm[2])) === specNozzleZAbs &&
      (Boolean(activeToolheadCadCms) || tp.mount_material === currentMountMaterial) &&
      (tp.z_probe_type ?? "static_eddy") === currentZProbe &&
      (!tp.body_construction ||
        spec.toolhead.body_construction == null ||
        tp.body_construction === spec.toolhead.body_construction)
  );
  const matchedBakedToolheadId =
    !matchedToolheadPreset &&
    spec.toolhead.preset_id &&
    extraBakedToolheads.some(([assetId]) => assetId === spec.toolhead.preset_id)
      ? spec.toolhead.preset_id
      : null;
  const selectedToolheadPresetVal = matchedToolheadPreset
    ? matchedToolheadPreset.preset_id
    : matchedBakedToolheadId ?? "__custom__";

  return (
            <div className="section-card" data-design-section="toolhead">
              <div className="section-title">
                <span>Toolhead CoG, Nozzle &amp; Mount</span>
                <span className="section-title-pills">
                  {activeToolheadCadCms && (
                    <span
                      className="badge-pill info"
                      title={formatCadCmsTooltip(activeToolheadCadCms)}
                    >
                      CAD CMS
                    </span>
                  )}
                  <span
                    className="sub-block-tag tabular-nums"
                    title="Toolhead Mass (excl. hotend) + Hotend Weight"
                  >
                    {assembledToolheadMassG}g total
                  </span>
                </span>
              </div>

              {showHints && (
                <div className="hint-line">
                  We care about vibration AT THE NOZZLE TIP — lowering CoG &amp; nozzle drop and stiffening
                  the mount stops the X-beam from twisting like a lever arm during rapid Y reversals.
                </div>
              )}

              <div className="field-row">
                <label htmlFor="dp-toolhead-preset-35">Toolhead Preset</label>
                <select id="dp-toolhead-preset-35"
                  value={selectedToolheadPresetVal}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    const chosen = toolheadPresets.find((tp) => tp.preset_id === nextId);
                    if (!chosen) {
                      const baked = bakedAssets.toolheads?.[nextId];
                      if (!baked) return;
                      const prevName = spec.toolhead.name;
                      const bakedName = baked.name || humanizeId(nextId);
                      const bakedMassG = Math.max(10, Math.round((baked.mass_kg ?? 0.1) * 1000));
                      update(
                        (d) => {
                          d.toolhead.preset_id = nextId;
                          d.toolhead.name = bakedName;
                          d.toolhead.total_mass_g = bakedMassG;
                          if (baked.com_mm && baked.com_mm.length === 3) {
                            d.toolhead.cog_offset_mm = [
                              baked.com_mm[0],
                              baked.com_mm[1],
                              baked.com_mm[2],
                            ];
                          }
                          if (baked.reference_material_id) {
                            d.toolhead.carriage_mount_material = baked.reference_material_id;
                            d.toolhead.body_material = baked.reference_material_id;
                            d.toolhead.hotend_mount_material = baked.reference_material_id;
                            if (
                              MOUNT_MATERIAL_OPTIONS.some(
                                (o) => o.id === baked.reference_material_id
                              )
                            ) {
                              d.toolhead.mount_material =
                                baked.reference_material_id as ToolheadMountMaterial;
                            }
                          }
                          d.toolhead.nozzle_shield_mode = "auto";
                          d.use_cad_superelements = true;
                        },
                        `Toolhead Preset: ${prevName} → ${bakedName}`
                      );
                      return;
                    }
                    const prevName = spec.toolhead.name;
                    update(
                      (d) => applyToolheadPreset(d, chosen, catalog),
                      `Toolhead Preset: ${prevName} → ${chosen.name}`
                    );
                  }}
                >
                  {selectedToolheadPresetVal === "__custom__" && (
                    <optgroup label="Generic Stand-Ins">
                      <option value="__custom__">
                        {spec.toolhead.name || "Custom Toolhead"} (Generic)
                      </option>
                    </optgroup>
                  )}
                  {(
                    [
                      ["complete", "Complete Models"],
                      ["wip_specific", "WIP Specific Models"],
                      ["generic_standin", "Generic Stand-Ins"],
                    ] as const
                  ).map(([statusKey, groupLabel]) => {
                    const groupItems = toolheadPresets.filter(
                      (tp) => (tp.model_status ?? "complete") === statusKey
                    );
                    if (groupItems.length === 0) return null;
                    return (
                      <optgroup key={statusKey} label={groupLabel}>
                        {groupItems.map((tp) => {
                          const isSelectedTh = tp.preset_id === spec.toolhead.preset_id;
                          const displayMassG = isSelectedTh
                            ? fmtMassG(effectiveBodyMassG)
                            : String(tp.total_mass_g);
                          return (
                            <option key={tp.preset_id} value={tp.preset_id}>
                              {tp.name} ({displayMassG}g)
                            </option>
                          );
                        })}
                      </optgroup>
                    );
                  })}
                  {extraBakedToolheads.length > 0 && (
                    <optgroup label="Baked CAD Assets">
                      {extraBakedToolheads.map(([assetId, manifest]) => {
                        const isSelectedTh = assetId === spec.toolhead.preset_id;
                        const massG = Math.round((manifest.mass_kg ?? 0.1) * 1000);
                        const displayMassG = isSelectedTh
                          ? fmtMassG(effectiveBodyMassG)
                          : String(massG);
                        const label = manifest.name || humanizeId(assetId);
                        return (
                          <option key={assetId} value={assetId}>
                            {label} ({displayMassG}g)
                          </option>
                        );
                      })}
                    </optgroup>
                  )}
                </select>
                <div className="field">
                  <label htmlFor="dp-extruder-preset">Extruder &amp; Stepper</label>
                  <select
                    id="dp-extruder-preset"
                    value={spec.toolhead.extruder?.preset_id ?? "auto"}
                    title="Direct-drive extruder + NEMA14 pancake stepper mounted on top of toolhead (provides exact rear motor face for EBB36 / Nitehawk-36 board standoffs & umbilical tie)"
                    onChange={(e) => {
                      const nextId = e.target.value as ExtruderPresetType;
                      const catItem = (catalog?.extruders ?? []).find((x) => x.id === nextId);
                      update(
                        (d) => {
                          const preset = toolheadPresets.find((tp) => tp.preset_id === d.toolhead.preset_id);
                          applyToolheadExtruder(d, nextId, preset, catalog);
                        },
                        `Extruder: ${catItem?.short_name ?? nextId}`
                      );
                    }}
                  >
                    <option value="auto">
                      Auto ({sim?.geometry?.extruder?.short_name ?? "Toolhead Default"})
                    </option>
                    {(catalog?.extruders ?? [
                      { id: "sherpa_mini", name: "Annex Sherpa Mini (LDO-36STH20)", mass_g: 115 },
                      { id: "sherpa_micro", name: "Annex Sherpa Micro (LDO-36STH17)", mass_g: 105 },
                      { id: "orbiter_v2", name: "LDO Orbiter v2.0 (7.5:1 Planetary)", mass_g: 135 },
                      { id: "galileo_2_g2sa", name: "Galileo 2 Standalone (G2SA 9:1)", mass_g: 145 },
                      { id: "vz_hextrudort_cnc", name: "VzBoT Vz-HextrudORT Low Plus CNC", mass_g: 143 },
                      { id: "lgx_lite_v2", name: "Bondtech LGX Lite V2", mass_g: 147 },
                      { id: "cw2_integrated", name: "Voron Clockwork 2 (Integrated)", mass_g: 140 },
                      { id: "monolith_worm_integrated", name: "Monolith 37:2 Double-Start Worm (Integrated)", mass_g: 96 },
                      { id: "bambu_h2s_integrated", name: "Bambu Lab H2S / A1 Helical Extruder (Integrated)", mass_g: 92 },
                      { id: "bowden_remote", name: "Remote Bowden Extruder", mass_g: 0 },
                    ]).map((ext) => (
                      <option key={ext.id} value={ext.id}>
                        {ext.name} ({ext.mass_g}g)
                      </option>
                    ))}
                  </select>
                </div>
                {(() => {
                  const presetMeta =
                    matchedToolheadPreset ??
                    toolheadPresets.find((tp) => tp.preset_id === spec.toolhead.preset_id);
                  if (!presetMeta?.default_hardware_summary && !presetMeta?.wip_notes) return null;
                  return (
                    <>
                      {presetMeta.wip_notes && (
                        <div className="hint-line">
                          <strong>
                            {presetMeta.model_status === "wip_specific" ? "WIP:" : "Stand-In:"}
                          </strong>{" "}
                          {presetMeta.wip_notes}
                        </div>
                      )}
                      {presetMeta.default_hardware_summary && (
                        <div className="hint-line">
                          <strong>Included by default:</strong>{" "}
                          {presetMeta.default_hardware_summary}
                        </div>
                      )}
                    </>
                  );
                })()}
                <PresetAffectsStrip
                  visible={advancedMode}
                  items={[
                    { label: "Mass", value: `${fmtMassG(effectiveBodyMassG)} g` },
                    {
                      label: "CoG",
                      value: `(${Math.round(effectiveCogMm?.[0] ?? 0)}, ${Math.round(effectiveCogMm?.[1] ?? -18)}, ${Math.round(effectiveCogMm?.[2] ?? -25)}) mm`,
                    },
                    {
                      label: "Nozzle Z",
                      value: `${Math.round(spec.toolhead.nozzle_offset_mm?.[2] ?? -62)} mm`,
                    },
                    { label: "", value: toolheadPartMatShort(currentMountMaterial) },
                    { label: "", value: selectedBodyConstruction.short_name },
                    { label: "", value: zProbeOptionMeta.shortLabel },
                  ]}
                  suffix="(editable below)"
                />
              </div>

              {(() => {
                const activeThPresetId = (spec.toolhead.preset_id || "").toLowerCase().trim();
                const probeMountMeta =
                  catalog.probe_mounts?.find(
                    (pm) => pm.toolhead_preset_id.toLowerCase() === activeThPresetId
                  ) ?? null;
                const geomProbeMount = sim?.geometry?.probe_mount ?? null;
                const isEddyProbe =
                  currentZProbe === "cartographer_v3" ||
                  currentZProbe === "cartographer_flat" ||
                  currentZProbe === "cartographer_low_profile" ||
                  currentZProbe === "beacon_revh" ||
                  currentZProbe === "beacon_low_profile";
                const isProbeCompatible = (probeId: ZProbeType): boolean => {
                  const isEddy =
                    probeId === "cartographer_v3" ||
                    probeId === "cartographer_flat" ||
                    probeId === "cartographer_low_profile" ||
                    probeId === "beacon_revh" ||
                    probeId === "beacon_low_profile";
                  if (!isEddy) return true;
                  if (probeMountMeta?.compatible_probes && probeMountMeta.compatible_probes.length > 0) {
                    return probeMountMeta.compatible_probes.includes(probeId);
                  }
                  const catItem = catalog.z_probes?.find((p) => p.id === probeId);
                  if (catItem?.compatible_toolheads && activeThPresetId && activeThPresetId !== "custom") {
                    return catItem.compatible_toolheads.includes(activeThPresetId);
                  }
                  return true;
                };
                const currentCompatible =
                  geomProbeMount?.compatible ?? isProbeCompatible(currentZProbe);
                const probeBadgeTone =
                  currentZProbe === "printed_tap" || currentZProbe === "cnc_tap" || !currentCompatible
                    ? "warn"
                    : isEddyProbe
                      ? "info"
                      : "";
                const probeBadgeText = !currentCompatible
                  ? "Check Mount"
                  : isEddyProbe
                    ? `${zProbeOptionMeta.shortLabel} · ADXL`
                    : zProbeOptionMeta.shortLabel;

                return (
                  <div className="field-row">
                    <label htmlFor="dp-z-probe-carriage-interface-36">
                      <span>Probe / Eddy-Current Mount</span>
                      <span className={`sub-block-tag ${probeBadgeTone}`}>
                        {probeBadgeText}
                      </span>
                    </label>
                    <select
                      id="dp-z-probe-carriage-interface-36"
                      value={currentZProbe}
                      onChange={(e) => {
                        const nextVal = e.target.value as ZProbeType;
                        const prevLbl =
                          Z_PROBE_OPTIONS.find((o) => o.id === currentZProbe)?.shortLabel ??
                          currentZProbe;
                        const nextLbl =
                          Z_PROBE_OPTIONS.find((o) => o.id === nextVal)?.shortLabel ?? nextVal;
                        const hadOv = Boolean(
                          spec.model_overrides?.z_probe &&
                            Object.values(spec.model_overrides.z_probe).some((v) => v != null)
                        );
                        update(
                          (d) => {
                            d.toolhead.z_probe_type = nextVal;
                            clearModelOverrideGroup(d, "z_probe");
                          },
                          `Z-Probe: ${prevLbl} → ${nextLbl}${hadOv ? " (override reset)" : ""}`
                        );
                      }}
                    >
                      <optgroup label="Eddy-Current Probes (Onboard ADXL)">
                        {Z_PROBE_OPTIONS.filter((o) => o.group === "eddy").map((opt) => {
                          const catItem = catalog.z_probes?.find((p) => p.id === opt.id);
                          const compat = isProbeCompatible(opt.id);
                          return (
                            <option key={opt.id} value={opt.id}>
                              {catItem?.name ?? opt.label}
                              {!compat ? " (Check mount fit)" : ""}
                            </option>
                          );
                        })}
                      </optgroup>
                      <optgroup label="Carriage & General Z-Probes">
                        {Z_PROBE_OPTIONS.filter((o) => o.group === "general").map((opt) => {
                          const catItem = catalog.z_probes?.find((p) => p.id === opt.id);
                          return (
                            <option key={opt.id} value={opt.id}>
                              {catItem?.name ?? opt.label}
                            </option>
                          );
                        })}
                      </optgroup>
                    </select>
                    {isEddyProbe && (geomProbeMount || probeMountMeta) && (
                      <div className={`hint-line ${currentCompatible ? "" : "warn"}`}>
                        {geomProbeMount?.mount_name || probeMountMeta?.name} ·{" "}
                        {geomProbeMount
                          ? `+${geomProbeMount.total_added_mass_g.toFixed(1)} g (${geomProbeMount.probe_mass_g.toFixed(1)} g probe + ${geomProbeMount.mount_mass_g.toFixed(1)} g mount) · Y +${geomProbeMount.y_offset_from_nozzle_mm.toFixed(1)} mm`
                          : `Y +${(probeMountMeta?.y_offset_from_nozzle_mm ?? 23).toFixed(1)} mm`}
                        {!currentCompatible && " · Verify mount clearance for this toolhead."}
                      </div>
                    )}
                    {showHints && (
                      <div
                        className={`hint-line ${
                          currentZProbe === "printed_tap" || currentZProbe === "cnc_tap" ? "warn" : ""
                        }`}
                      >
                        {zProbeCatalogEntry?.notes || zProbeOptionMeta.hint}
                      </div>
                    )}
                    {(() => {
                      const fb = FALLBACK_Z_PROBE_PARAMS[currentZProbe];
                      return (
                    <ModelOverrideControl
                      visible={advancedMode}
                      idPrefix="ov-z-probe"
                      title="Z-Probe Interface"
                      group="z_probe"
                      spec={spec}
                      sim={sim}
                      update={update}
                      fields={[
                        {
                          key: "compliance_factor",
                          label: "Stiffness Factor",
                          unit: "×",
                          min: 0.1,
                          max: 2.0,
                          step: 0.02,
                          decimals: 2,
                          fallbackBaseline:
                            zProbeCatalogEntry?.compliance_factor ?? fb.compliance_factor,
                          tooltip: "Carriage-to-toolhead interface stiffness multiplier (1.0 = rigid bolt, <1 = sliding Tap compliance)",
                        },
                        {
                          key: "cog_y_shift_mm",
                          label: "CoG Y Shift",
                          unit: "mm",
                          min: -50,
                          max: 50,
                          step: 0.5,
                          decimals: 1,
                          fallbackBaseline: zProbeCatalogEntry?.cog_y_shift_mm ?? fb.cog_y_shift_mm,
                          tooltip: "Additional forward Y center-of-gravity shift from probe mounting hardware",
                        },
                      ]}
                    />
                  );
                })()}
                  </div>
                );
              })()}

              <details
                className="sub-accordion"
                key={advancedMode ? "dt-geom-eng" : "dt-geom-std"}
                open={advancedMode || undefined}
              >
                <summary>
                  <span>Custom Mass &amp; Nozzle Geometry</span>
                  <span className="sub-accordion-tag">
                    {assembledToolheadMassG} g total · {nozzleZDraft} mm drop
                  </span>
                </summary>
                <div className="sub-accordion-body">
              <div className="field-row">
                <label htmlFor="dp-toolhead-mass-excl-hotend-g-37">
                  <span>Toolhead Mass, excl. Hotend (g)</span>
                  <span
                    className="sub-block-tag"
                    style={{ color: "var(--accent)", fontVariantNumeric: "tabular-nums" }}
                    title="Assembled toolhead weight: Toolhead Mass + Hotend Weight"
                  >
                    + Hotend = {assembledToolheadMassG}g
                  </span>
                </label>
                <input id="dp-toolhead-mass-excl-hotend-g-37"
                  type="number"
                  min={50}
                  max={1200}
                  step={5}
                  value={spec.toolhead.total_mass_g}
                  onChange={(e) =>
                    updatePositiveNum(
                      e.target.value,
                      (d, v) => {
                        d.toolhead.total_mass_g = v;
                        d.toolhead.preset_id = "custom";
                      },
                      (v) => `Toolhead Mass: ${spec.toolhead.total_mass_g}g → ${v}g`
                    )
                  }
                />
                {showHints && (
                  <div className="hint-line">
                    Weight of body, extruder, fans &amp; probe WITHOUT hotend — Hotend Weight (
                    {fmtMassG(effectiveHotendMassG)}g) is added separately below.
                  </div>
                )}
              </div>

              <div className="slider-row">
                <label htmlFor="dp-nozzle-drop-z-mm-38">
                  <span>Nozzle Drop Z (mm)</span>
                  <span className="tension-readout">
                    <strong style={{ color: "#fbbf24" }}>{nozzleZDraft} mm</strong>
                    <span className="kpi-sub">
                      {nozzleZDraft === 0 ? "· centered on X-beam" : "lever arm"}
                    </span>
                  </span>
                </label>
                <div className="tension-control-row">
                  <input id="dp-nozzle-drop-z-mm-38"
                    type="range"
                    min={0}
                    max={120}
                    step={1}
                    value={Math.max(0, Math.min(120, nozzleZDraft))}
                    onChange={(e) => handleNozzleZSliderChange(Number(e.target.value))}
                    onPointerUp={() => commitNozzleZ(nozzleZDraft)}
                    onKeyUp={() => commitNozzleZ(nozzleZDraft)}
                  />
                  <input aria-label="Nozzle Drop Z (mm) value"
                    type="number"
                    className="tension-num-input"
                    min={0}
                    max={250}
                    step={1}
                    value={nozzleZDraft}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (!Number.isFinite(v)) return;
                      setNozzleZDraft(v);
                      if (v >= 0 && v <= 250) commitNozzleZ(v);
                    }}
                    onBlur={() => {
                      const clamped = Math.max(0, Math.min(250, Math.round(nozzleZDraft)));
                      setNozzleZDraft(clamped);
                      commitNozzleZ(clamped);
                    }}
                  />
                </div>
              </div>
                </div>
              </details>

              {activeToolheadCadCms ? (
                <div className="cad-driven-card">
                  <div className="cad-driven-header">
                    <span className="cad-driven-title">CAD-Modeled Toolhead Structure</span>
                    <span className="cad-driven-pills">
                      <span
                        className="badge-pill info"
                        title={formatCadCmsTooltip(activeToolheadCadCms)}
                      >
                        CAD CMS
                      </span>
                      <span className="sub-block-tag tabular-nums">
                        {formatElemCount(activeToolheadCadCms.num_elements)}{" "}
                        {activeToolheadCadCms.element_type || "Tet4"}
                      </span>
                    </span>
                  </div>

                  <div className="cad-driven-grid">
                    {(() => {
                      const nozzleBodyK =
                        sim?.static_fea?.toolhead_flex_breakdown?.body_stiffness_n_per_mm ??
                        sim?.geometry?.toolhead_structure?.stage_stiffnesses_n_per_mm?.body_n_per_mm;
                      const portKx = activeToolheadCadCms.port_stiffness_n_per_mm?.kx;
                      const portKy = activeToolheadCadCms.port_stiffness_n_per_mm?.ky;
                      const portKz = activeToolheadCadCms.port_stiffness_n_per_mm?.kz;
                      const portDetail =
                        Number.isFinite(portKx) && Number.isFinite(portKy)
                          ? `Nozzle-tip projected CAD chassis stiffness (harmonic XY bending). Raw Port-0→Port-1 flange stiffness: Kx ${Math.round(portKx!).toLocaleString()} / Ky ${Math.round(portKy!).toLocaleString()}${Number.isFinite(portKz) ? ` / Kz ${Math.round(portKz!).toLocaleString()}` : ""} N/mm.`
                          : formatCadCmsTooltip(activeToolheadCadCms);
                      return (
                        <div className="cad-driven-stat" title={portDetail}>
                          <span className="cad-driven-stat-label">Chassis @ Nozzle</span>
                          <span className="cad-driven-stat-value tabular-nums">
                            {nozzleBodyK != null && Number.isFinite(nozzleBodyK) && nozzleBodyK > 0
                              ? `${Math.round(nozzleBodyK).toLocaleString()} N/mm`
                              : Number.isFinite(portKx) && Number.isFinite(portKy)
                                ? `${Math.round(portKx!).toLocaleString()} / ${Math.round(portKy!).toLocaleString()} N/mm`
                                : "—"}
                          </span>
                        </div>
                      );
                    })()}
                    <div className="cad-driven-stat">
                      <span className="cad-driven-stat-label">CoG Offset</span>
                      <span className="cad-driven-stat-value">
                        {Math.abs(effectiveCogMm[0]) >= 0.05
                          ? `X ${effectiveCogMm[0] >= 0 ? "+" : ""}${effectiveCogMm[0].toFixed(1)} · `
                          : ""}
                        Y {effectiveCogMm[1] >= 0 ? "+" : ""}
                        {effectiveCogMm[1].toFixed(1)} · Z{" "}
                        {effectiveCogMm[2] >= 0 ? "+" : ""}
                        {effectiveCogMm[2].toFixed(1)} mm
                      </span>
                    </div>
                    <div className="cad-driven-stat">
                      <span className="cad-driven-stat-label">Nozzle Drop</span>
                      <span className="cad-driven-stat-value">{specNozzleZAbs} mm</span>
                    </div>
                    <div className="cad-driven-stat">
                      <span className="cad-driven-stat-label">Body Mass</span>
                      <span className="cad-driven-stat-value">
                        {fmtMassG(effectiveBodyMassG)} g
                      </span>
                    </div>
                  </div>

                  {Boolean(sim?.geometry?.toolhead_structure?.cad_split_carriage_compatible) && (
                    <div className="field-row">
                      <label htmlFor="dp-cad-carriage-material">X-Carriage Mount</label>
                      {(() => {
                        const isMetalCarriage = !currentCarriageMountMat.endsWith("_printed");
                        const printedFallbackMat = currentBodyMat.endsWith("_printed")
                          ? currentBodyMat
                          : "abs_printed";
                        return (
                          <div className="pill-toggle-row" role="group" aria-label="X-Carriage type">
                            <button
                              type="button"
                              className={`pill-toggle-btn ${!isMetalCarriage ? "active" : ""}`}
                              aria-pressed={!isMetalCarriage}
                              onClick={() => {
                                if (!isMetalCarriage) return;
                                update(
                                  (d) => {
                                    d.toolhead.carriage_mount_material = printedFallbackMat;
                                  },
                                  `X-Carriage Mount: CNC → Printed (${toolheadPartMatShort(printedFallbackMat)})`
                                );
                              }}
                            >
                              Printed
                            </button>
                            <button
                              type="button"
                              className={`pill-toggle-btn ${isMetalCarriage ? "active" : ""}`}
                              aria-pressed={isMetalCarriage}
                              onClick={() => {
                                if (isMetalCarriage) return;
                                update(
                                  (d) => {
                                    d.toolhead.carriage_mount_material = "aluminum_6061_t6";
                                  },
                                  "X-Carriage Mount: Printed → CNC 6061-T6"
                                );
                              }}
                            >
                              CNC Metal
                            </button>
                          </div>
                        );
                      })()}
                      <select
                        id="dp-cad-carriage-material"
                        value={currentCarriageMountMat}
                        onChange={(e) => {
                          const nextMat = e.target.value;
                          update(
                            (d) => {
                              d.toolhead.carriage_mount_material = nextMat;
                            },
                            `X-Carriage Mount: ${toolheadPartMatShort(currentCarriageMountMat)} → ${toolheadPartMatShort(nextMat)}`
                          );
                        }}
                      >
                        {!TOOLHEAD_PART_MATERIAL_OPTIONS.some(
                          (opt) => opt.id === currentCarriageMountMat
                        ) && (
                          <option value={currentCarriageMountMat}>
                            {materialLabel(currentCarriageMountMat)}
                          </option>
                        )}
                        {TOOLHEAD_PART_MATERIAL_OPTIONS.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                      {(() => {
                        const th = sim?.geometry?.toolhead_structure;
                        const basis = th?.carriage_mount_mass_basis;
                        if (!th || !basis || basis === "printed_as_weighed") return null;
                        const delta = th.carriage_mount_mass_delta_g ?? 0;
                        const text =
                          basis === "cnc_carriage_swapped"
                            ? `CNC carriage ${fmtMassG(th.cnc_carriage_mass_g ?? 0)} g replaces the printed one (${fmtMassG(
                                th.printed_carriage_mass_g ?? 0
                              )} g): toolhead mass ${delta >= 0 ? "+" : "−"}${fmtMassG(Math.abs(delta))} g.`
                            : basis === "mass_entered_by_hand"
                              ? "Toolhead mass was entered by hand, so it is left as entered. Add or subtract the carriage difference yourself."
                              : basis === "printed_carriage_mass_unknown"
                                ? "This toolhead's CAD does not separate its printed carriage, so its mass is unchanged. Adjust the toolhead mass if you know the difference."
                                : "The CNC carriage is not modelled on this rail mount, so the toolhead mass is unchanged.";
                        return <div className="hint-line">{text}</div>;
                      })()}
                    </div>
                  )}

                  <div className="field-row">
                    <label htmlFor="dp-cad-toolhead-material">
                      {sim?.geometry?.toolhead_structure?.cad_split_carriage_compatible
                        ? "Body / Chassis Material"
                        : "Chassis Material"}
                    </label>
                    <select
                      id="dp-cad-toolhead-material"
                      value={currentBodyMat}
                      onChange={(e) => {
                        const nextMat = e.target.value;
                        const isSplitCarriage = Boolean(
                          sim?.geometry?.toolhead_structure?.cad_split_carriage_compatible
                        );
                        const keepSeparateCarriage =
                          isSplitCarriage && currentCarriageMountMat !== currentBodyMat;
                        update(
                          (d) => {
                            d.toolhead.body_material = nextMat;
                            if (!keepSeparateCarriage) {
                              d.toolhead.carriage_mount_material = nextMat;
                            }
                            d.toolhead.hotend_mount_material = nextMat;
                            if (MOUNT_MATERIAL_OPTIONS.some((o) => o.id === nextMat)) {
                              d.toolhead.mount_material = nextMat as ToolheadMountMaterial;
                            }
                          },
                          `CAD Toolhead Material: ${toolheadPartMatShort(currentBodyMat)} → ${toolheadPartMatShort(nextMat)}`
                        );
                      }}
                    >
                      {!TOOLHEAD_PART_MATERIAL_OPTIONS.some((opt) => opt.id === currentBodyMat) && (
                        <option value={currentBodyMat}>{materialLabel(currentBodyMat)}</option>
                      )}
                      {TOOLHEAD_PART_MATERIAL_OPTIONS.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <p className="cad-driven-note">
                    Chassis stiffness &amp; load path come directly from the baked 3D CAD
                    superelement; simulated mass &amp; CoG include the preset&apos;s dressed hardware
                    (extruder, carriage &amp; probe, excl. hotend) even when the 3D mesh renders only
                    the structural chassis. Switch preset to Custom (or toggle CAD Superelements off
                    in Advanced Mode) to use generic structure sliders.
                  </p>
                </div>
              ) : advancedMode ? (
                <details className="sub-accordion">
                  <summary>
                    <span>Toolhead Structure &amp; CoG Offsets</span>
                    <span className="sub-accordion-tag">
                      {selectedBodyConstruction.short_name} · {toolheadPartMatShort(currentBodyMat)}
                    </span>
                  </summary>
                  <div className="sub-accordion-body">
                  {showHints && (
                    <div className="hint-line">
                      Choose the structural architecture and tune material &amp; section thickness per
                      stage — stiffness updates directly while weight stays strictly what you enter
                      above.
                    </div>
                  )}

                  {/* 0. Body Construction / Architecture */}
                  <div
                    className="field-row"
                    style={{
                      marginBottom: 8,
                      paddingBottom: 8,
                      borderBottom: "1px dashed rgba(255, 255, 255, 0.08)",
                    }}
                  >
                    <label htmlFor="dp-body-construction-architecture-39">
                      <span>Body Construction / Architecture</span>
                      <span className="sub-block-tag" style={{ color: "var(--accent)" }}>
                        {selectedBodyConstruction.short_name}
                      </span>
                    </label>
                    <select id="dp-body-construction-architecture-39"
                      value={currentBodyConstruction}
                      onChange={(e) => {
                        const nextVal = e.target.value as ToolheadConstructionType;
                        const prevShort = selectedBodyConstruction.short_name;
                        const nextItem =
                          toolheadConstructions.find((c) => c.id === nextVal) ??
                          selectedBodyConstruction;
                        const hadOv = Boolean(
                          spec.model_overrides?.toolhead_construction &&
                            Object.values(spec.model_overrides.toolhead_construction).some((v) => v != null)
                        );
                        update(
                          (d) => {
                            d.toolhead.body_construction = nextVal;
                            d.toolhead.preset_id = "custom";
                            clearModelOverrideGroup(d, "toolhead_construction");
                          },
                          `Toolhead Construction: ${prevShort} → ${nextItem.short_name}${hadOv ? " (override reset)" : ""}`
                        );
                      }}
                    >
                      {toolheadConstructions.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.name}
                        </option>
                      ))}
                    </select>
                    {showHints && selectedBodyConstruction.notes && (
                      <div
                        style={{
                          marginTop: 5,
                          fontSize: 11,
                          lineHeight: 1.35,
                          color: "var(--muted)",
                        }}
                      >
                        {selectedBodyConstruction.notes}
                      </div>
                    )}
                    <ModelOverrideControl
                      visible={advancedMode}
                      idPrefix="ov-toolhead-construction"
                      title="Body Construction"
                      group="toolhead_construction"
                      spec={spec}
                      sim={sim}
                      update={update}
                      fields={[
                        {
                          key: "body_stiffness_base_n_per_mm",
                          label: "Body Stiffness",
                          unit: "N/mm",
                          min: 50,
                          max: 20000,
                          step: 25,
                          decimals: 0,
                          fallbackBaseline: selectedBodyConstruction.body_stiffness_base_n_per_mm,
                          tooltip: "Baseline toolhead housing bending stiffness before material/wall scaling",
                        },
                        {
                          key: "torsion_mult",
                          label: "Torsion Mult",
                          unit: "×",
                          min: 0.2,
                          max: 4.0,
                          step: 0.05,
                          decimals: 2,
                          fallbackBaseline: selectedBodyConstruction.torsion_mult,
                          tooltip: "Torsional rigidity multiplier for multi-seam vs monoblock body geometry",
                        },
                      ]}
                    />
                  </div>

                  {/* 1. X-Carriage Backplate */}
                  <div className="field-row" style={{ marginBottom: 6 }}>
                    <label htmlFor="dp-x-carriage-backplate-40">
                      <span>X-Carriage Backplate</span>
                      <span
                        className="sub-block-tag"
                        style={{ fontVariantNumeric: "tabular-nums" }}
                      >
                        {carriagePlateThickDraft.toFixed(1)} mm
                      </span>
                    </label>
                    <select id="dp-x-carriage-backplate-40"
                      value={currentCarriageMountMat}
                      onChange={(e) => {
                        const nextMat = e.target.value;
                        update(
                          (d) => {
                            d.toolhead.carriage_mount_material = nextMat;
                            if (MOUNT_MATERIAL_OPTIONS.some((o) => o.id === nextMat)) {
                              d.toolhead.mount_material = nextMat as ToolheadMountMaterial;
                            }
                            d.toolhead.preset_id = "custom";
                          },
                          `X-Carriage Backplate: ${toolheadPartMatShort(currentCarriageMountMat)} → ${toolheadPartMatShort(nextMat)}`
                        );
                      }}
                    >
                      {TOOLHEAD_PART_MATERIAL_OPTIONS.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                    <div
                      className="tension-control-row"
                      style={{ marginTop: 4, alignItems: "center", gap: 6 }}
                    >
                      <span style={{ fontSize: 11, color: "var(--muted)", whiteSpace: "nowrap" }}>
                        Plate
                      </span>
                      <input aria-label="X-Carriage Backplate thickness (mm)"
                        type="range"
                        min={2.0}
                        max={15.0}
                        step={0.5}
                        value={carriagePlateThickDraft}
                        onChange={(e) => handleCarriagePlateThickSliderChange(Number(e.target.value))}
                        onPointerUp={() => commitCarriagePlateThick(carriagePlateThickDraft)}
                        onKeyUp={() => commitCarriagePlateThick(carriagePlateThickDraft)}
                      />
                    </div>
                  </div>

                  {/* 2. Toolhead / Extruder Body */}
                  <div className="field-row" style={{ marginBottom: 6 }}>
                    <label htmlFor="dp-toolhead-extruder-body-41">
                      <span>Toolhead / Extruder Body</span>
                      <span
                        className="sub-block-tag"
                        style={{ fontVariantNumeric: "tabular-nums" }}
                      >
                        {bodyWallThickDraft.toFixed(1)} mm
                      </span>
                    </label>
                    <select id="dp-toolhead-extruder-body-41"
                      value={currentBodyMat}
                      onChange={(e) => {
                        const nextMat = e.target.value;
                        update(
                          (d) => {
                            d.toolhead.body_material = nextMat;
                            d.toolhead.preset_id = "custom";
                          },
                          `Toolhead Body: ${toolheadPartMatShort(currentBodyMat)} → ${toolheadPartMatShort(nextMat)}`
                        );
                      }}
                    >
                      {TOOLHEAD_PART_MATERIAL_OPTIONS.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                    <div
                      className="tension-control-row"
                      style={{ marginTop: 4, alignItems: "center", gap: 6 }}
                    >
                      <span style={{ fontSize: 11, color: "var(--muted)", whiteSpace: "nowrap" }}>
                        Wall
                      </span>
                      <input aria-label="Toolhead / Extruder Body wall thickness (mm)"
                        type="range"
                        min={2.0}
                        max={12.0}
                        step={0.5}
                        value={bodyWallThickDraft}
                        onChange={(e) => handleBodyWallThickSliderChange(Number(e.target.value))}
                        onPointerUp={() => commitBodyWallThick(bodyWallThickDraft)}
                        onKeyUp={() => commitBodyWallThick(bodyWallThickDraft)}
                      />
                    </div>
                  </div>

                  {/* 3. Hotend Mount / Clamp */}
                  <div className="field-row" style={{ marginBottom: 6 }}>
                    <label htmlFor="dp-hotend-mount-clamp-42">
                      <span>Hotend Mount / Clamp</span>
                      <span
                        className="sub-block-tag"
                        style={{ fontVariantNumeric: "tabular-nums" }}
                      >
                        {hotendMountThickDraft.toFixed(1)} mm
                      </span>
                    </label>
                    <select id="dp-hotend-mount-clamp-42"
                      value={currentHotendMountMat}
                      onChange={(e) => {
                        const nextMat = e.target.value;
                        update(
                          (d) => {
                            d.toolhead.hotend_mount_material = nextMat;
                            d.toolhead.preset_id = "custom";
                          },
                          `Hotend Clamp: ${toolheadPartMatShort(currentHotendMountMat)} → ${toolheadPartMatShort(nextMat)}`
                        );
                      }}
                    >
                      {TOOLHEAD_PART_MATERIAL_OPTIONS.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                    <div
                      className="tension-control-row"
                      style={{ marginTop: 4, alignItems: "center", gap: 6 }}
                    >
                      <span style={{ fontSize: 11, color: "var(--muted)", whiteSpace: "nowrap" }}>
                        Clamp
                      </span>
                      <input aria-label="Hotend Mount / Clamp thickness (mm)"
                        type="range"
                        min={3.0}
                        max={20.0}
                        step={0.5}
                        value={hotendMountThickDraft}
                        onChange={(e) => handleHotendMountThickSliderChange(Number(e.target.value))}
                        onPointerUp={() => commitHotendMountThick(hotendMountThickDraft)}
                        onKeyUp={() => commitHotendMountThick(hotendMountThickDraft)}
                      />
                    </div>
                  </div>

                  <div className="slider-row">
                    <label htmlFor="dp-cog-forward-y-mm-43">
                      <span>CoG Forward Y (mm)</span>
                      <span className="tension-readout">
                        <strong>{cogYDraft} mm</strong>
                        <span className="kpi-sub">
                          {cogYDraft === 0 ? "· centered on X-beam" : "in front of X-beam"}
                        </span>
                      </span>
                    </label>
                    <div className="tension-control-row">
                      <input id="dp-cog-forward-y-mm-43"
                        type="range"
                        min={0}
                        max={80}
                        step={1}
                        value={Math.max(0, Math.min(80, cogYDraft))}
                        onChange={(e) => handleCogYSliderChange(Number(e.target.value))}
                        onPointerUp={() => commitCogY(cogYDraft)}
                        onKeyUp={() => commitCogY(cogYDraft)}
                      />
                      <input aria-label="CoG Forward Y (mm) value"
                        type="number"
                        className="tension-num-input"
                        min={0}
                        max={250}
                        step={1}
                        value={cogYDraft}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          if (!Number.isFinite(v)) return;
                          setCogYDraft(v);
                          if (v >= 0 && v <= 250) commitCogY(v);
                        }}
                        onBlur={() => {
                          const clamped = Math.max(0, Math.min(250, Math.round(cogYDraft)));
                          setCogYDraft(clamped);
                          commitCogY(clamped);
                        }}
                      />
                    </div>
                  </div>

                  <div className="slider-row">
                    <label htmlFor="dp-cog-drop-z-mm-44">
                      <span>CoG Drop Z (mm)</span>
                      <span className="tension-readout">
                        <strong>{cogZDraft} mm</strong>
                        <span className="kpi-sub">
                          {cogZDraft === 0 ? "· centered on X-beam" : "below X-beam"}
                        </span>
                      </span>
                    </label>
                    <div className="tension-control-row">
                      <input id="dp-cog-drop-z-mm-44"
                        type="range"
                        min={0}
                        max={100}
                        step={1}
                        value={Math.max(0, Math.min(100, cogZDraft))}
                        onChange={(e) => handleCogZSliderChange(Number(e.target.value))}
                        onPointerUp={() => commitCogZ(cogZDraft)}
                        onKeyUp={() => commitCogZ(cogZDraft)}
                      />
                      <input aria-label="CoG Drop Z (mm) value"
                        type="number"
                        className="tension-num-input"
                        min={0}
                        max={250}
                        step={1}
                        value={cogZDraft}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          if (!Number.isFinite(v)) return;
                          setCogZDraft(v);
                          if (v >= 0 && v <= 250) commitCogZ(v);
                        }}
                        onBlur={() => {
                          const clamped = Math.max(0, Math.min(250, Math.round(cogZDraft)));
                          setCogZDraft(clamped);
                          commitCogZ(clamped);
                        }}
                      />
                    </div>
                  </div>

                  <div className="field-row">
                    <label htmlFor="dp-belt-plane-z-offset-mm">
                      <span>Belt-Plane Z Offset (mm)</span>
                      <span className="sub-block-tag">
                        {(spec.toolhead.belt_plane_z_offset_mm ?? 0) === 0
                          ? "Coplanar (0 mm)"
                          : `${(spec.toolhead.belt_plane_z_offset_mm ?? 0) > 0 ? "+" : ""}${spec.toolhead.belt_plane_z_offset_mm} mm`}
                      </span>
                    </label>
                    <input
                      id="dp-belt-plane-z-offset-mm"
                      type="number"
                      min={-40}
                      max={40}
                      step={0.5}
                      value={spec.toolhead.belt_plane_z_offset_mm ?? 0}
                      title="Vertical Z offset between belt drive plane and X-rail / toolhead CoG (0 mm = belt-coplanar like Monolith Toolhead, minimizing X-accel roll coupling)"
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        if (!Number.isFinite(v)) return;
                        const clamped = Math.max(-40, Math.min(40, v));
                        const prev = spec.toolhead.belt_plane_z_offset_mm ?? 0;
                        if (clamped === prev) return;
                        update(
                          (d) => {
                            d.toolhead.belt_plane_z_offset_mm = clamped;
                          },
                          `Belt-Plane Z Offset: ${prev} → ${clamped} mm`
                        );
                      }}
                    />
                    {showHints && (
                      <div className="hint-line">
                        Aligning the belt plane with toolhead CoG (≈ 0 mm) minimizes X-axis roll torque
                        and resonance splitting.
                      </div>
                    )}
                  </div>
                </div>
                </details>
              ) : null}

              {/* Toolhead Board / ADXL & Umbilical Routing (Engineer mode) */}
              {advancedMode && (
              <div className="sub-block">
                <div className="sub-block-title">
                  <span>Toolhead Board, ADXL &amp; Umbilical</span>
                  {(() => {
                    const boardPreset = spec.toolhead.toolhead_board?.preset_id ?? "none";
                    const svn = sim?.shaketune_diagnostics?.sensor_vs_nozzle;
                    const geomUmb = sim?.geometry?.umbilical;
                    const effRub =
                      spec.issues?.umbilical_rubbing && spec.issues.umbilical_rubbing !== "none"
                        ? spec.issues.umbilical_rubbing
                        : (spec.toolhead.umbilical_rubbing ?? "none");
                    const detRub = geomUmb?.detected_rubbing_mode ?? "none";
                    if (effRub !== "none") {
                      return <span className="sub-block-tag bad">Rubbing: {humanizeId(effRub)}</span>;
                    }
                    if (detRub !== "none") {
                      return <span className="sub-block-tag warn">Contact: {humanizeId(detRub)}</span>;
                    }
                    if (boardPreset !== "none" && svn?.board_resonance_hz) {
                      return (
                        <span
                          className={`sub-block-tag ${svn.pcb_artifact_detected ? "warn" : ""}`}
                          title="Estimated local PCB / ADXL standoff resonance frequency"
                        >
                          PCB {svn.board_resonance_hz.toFixed(0)} Hz
                        </span>
                      );
                    }
                    return (
                      <span className="sub-block-tag">
                        {boardPreset === "none" ? "No PCB" : humanizeId(boardPreset)}
                      </span>
                    );
                  })()}
                </div>

                {(() => {
                  const activeThPresetId = (spec.toolhead.preset_id || "").toLowerCase().trim();
                  const boardCatalog = catalog?.toolhead_boards ?? [
                    {
                      id: "none" as ToolheadBoardPresetType,
                      name: "None (Direct Wired / Ideal Sensor)",
                      short_name: "None",
                      mass_g: 0,
                      cog_offset_mm: [0, 0, 0] as [number, number, number],
                      sensor_offset_mm: [0, 0, 0] as [number, number, number],
                      default_mount_type: "auto" as ToolheadBoardMountType,
                      mount_style: "rigid_cnc" as ToolheadBoardMountStyle,
                      mount_stiffness_n_per_mm: 500,
                      sensor_angle_error_deg: 0,
                      stationary_noise_mm_s2: 20,
                    },
                    {
                      id: "nitehawk_sb" as ToolheadBoardPresetType,
                      name: "LDO Nitehawk-SB (USB + ADXL345)",
                      short_name: "Nitehawk-SB",
                      mass_g: 18,
                      cog_offset_mm: [0, -34, 24] as [number, number, number],
                      sensor_offset_mm: [0, -35, 28] as [number, number, number],
                      default_mount_type: "sb_cowl_internal" as ToolheadBoardMountType,
                      compatible_mount_types: ["sb_cowl_internal", "cnc_mount"] as ToolheadBoardMountType[],
                      compatible_toolheads: ["stealthburner", "stealthburner_tap"],
                      mount_style: "printed_standoffs" as ToolheadBoardMountStyle,
                      mount_stiffness_n_per_mm: 65,
                      sensor_angle_error_deg: 1.5,
                      stationary_noise_mm_s2: 24,
                    },
                    {
                      id: "nitehawk_36" as ToolheadBoardPresetType,
                      name: "LDO Nitehawk-36 (NEMA14 USB + ADXL345)",
                      short_name: "Nitehawk-36",
                      mass_g: 14,
                      cog_offset_mm: [0, -28, 34] as [number, number, number],
                      sensor_offset_mm: [0, -29, 36] as [number, number, number],
                      default_mount_type: "rear_nema14_standoff" as ToolheadBoardMountType,
                      compatible_mount_types: ["rear_nema14_standoff", "top_bracket", "cnc_mount"] as ToolheadBoardMountType[],
                      mount_style: "printed_standoffs" as ToolheadBoardMountStyle,
                      mount_stiffness_n_per_mm: 95,
                      sensor_angle_error_deg: 1.2,
                      stationary_noise_mm_s2: 22,
                    },
                    {
                      id: "ebb36" as ToolheadBoardPresetType,
                      name: "BTT EBB36 CAN (NEMA14 + ADXL345)",
                      short_name: "EBB36",
                      mass_g: 13,
                      cog_offset_mm: [0, -28, 34] as [number, number, number],
                      sensor_offset_mm: [0, -29, 36] as [number, number, number],
                      default_mount_type: "rear_nema14_standoff" as ToolheadBoardMountType,
                      compatible_mount_types: ["rear_nema14_standoff", "top_bracket", "cnc_mount"] as ToolheadBoardMountType[],
                      mount_style: "printed_standoffs" as ToolheadBoardMountStyle,
                      mount_stiffness_n_per_mm: 105,
                      sensor_angle_error_deg: 1.2,
                      stationary_noise_mm_s2: 22,
                    },
                    {
                      id: "ebb42" as ToolheadBoardPresetType,
                      name: "BTT EBB42 CAN (NEMA17 + ADXL345)",
                      short_name: "EBB42",
                      mass_g: 17,
                      cog_offset_mm: [0, -30, 32] as [number, number, number],
                      sensor_offset_mm: [0, -31, 35] as [number, number, number],
                      default_mount_type: "rear_nema17_standoff" as ToolheadBoardMountType,
                      compatible_mount_types: ["rear_nema17_standoff", "top_bracket", "cnc_mount"] as ToolheadBoardMountType[],
                      mount_style: "printed_standoffs" as ToolheadBoardMountStyle,
                      mount_stiffness_n_per_mm: 90,
                      sensor_angle_error_deg: 1.4,
                      stationary_noise_mm_s2: 23,
                    },
                    {
                      id: "sb2209_can" as ToolheadBoardPresetType,
                      name: "BTT SB2209 / SB2240 CAN (StealthBurner)",
                      short_name: "SB2209 CAN",
                      mass_g: 22,
                      cog_offset_mm: [0, -35, 22] as [number, number, number],
                      sensor_offset_mm: [0, -36, 26] as [number, number, number],
                      default_mount_type: "sb_cowl_internal" as ToolheadBoardMountType,
                      compatible_mount_types: ["sb_cowl_internal", "cnc_mount"] as ToolheadBoardMountType[],
                      compatible_toolheads: ["stealthburner", "stealthburner_tap"],
                      mount_style: "printed_standoffs" as ToolheadBoardMountStyle,
                      mount_stiffness_n_per_mm: 60,
                      sensor_angle_error_deg: 1.8,
                      stationary_noise_mm_s2: 25,
                    },
                    {
                      id: "fly_sht36_v3" as ToolheadBoardPresetType,
                      name: "Mellow Fly-SHT36 v3 (NEMA14 CAN/USB + LIS2DW)",
                      short_name: "Fly-SHT36 v3",
                      mass_g: 10,
                      cog_offset_mm: [0, -28, 34] as [number, number, number],
                      sensor_offset_mm: [0, -29, 36] as [number, number, number],
                      default_mount_type: "rear_nema14_standoff" as ToolheadBoardMountType,
                      compatible_mount_types: ["rear_nema14_standoff", "top_bracket", "cnc_mount"] as ToolheadBoardMountType[],
                      mount_style: "printed_standoffs" as ToolheadBoardMountStyle,
                      mount_stiffness_n_per_mm: 112,
                      sensor_angle_error_deg: 1.1,
                      stationary_noise_mm_s2: 20,
                    },
                    {
                      id: "nozzle_adxl" as ToolheadBoardPresetType,
                      name: "Nozzle-Mounted ADXL345 (Rigid Reference)",
                      short_name: "Nozzle ADXL",
                      mass_g: 4,
                      cog_offset_mm: [0, -48, -42] as [number, number, number],
                      sensor_offset_mm: [0, -48, -42] as [number, number, number],
                      default_mount_type: "cnc_mount" as ToolheadBoardMountType,
                      mount_style: "rigid_cnc" as ToolheadBoardMountStyle,
                      mount_stiffness_n_per_mm: 1200,
                      sensor_angle_error_deg: 0.4,
                      stationary_noise_mm_s2: 18,
                    },
                  ];
                  const boardMountTypes = catalog?.toolhead_board_mount_types ?? [
                    {
                      id: "rear_nema14_standoff" as ToolheadBoardMountType,
                      name: "Rear NEMA14 36mm Standoff Bracket + PUG",
                      short_name: "Rear NEMA14 Standoff",
                      mass_g: 7.2,
                      mount_stiffness_n_per_mm: 82,
                      compatible_boards: ["nitehawk_36", "ebb36", "fly_sht36_v3"],
                    },
                    {
                      id: "rear_nema17_standoff" as ToolheadBoardMountType,
                      name: "Rear NEMA17 42mm Standoff Bracket + PUG",
                      short_name: "Rear NEMA17 Standoff",
                      mass_g: 9.5,
                      mount_stiffness_n_per_mm: 98,
                      compatible_boards: ["ebb42"],
                    },
                    {
                      id: "sb_cowl_internal" as ToolheadBoardMountType,
                      name: "StealthBurner Internal CW2 PCB Standoff Mount",
                      short_name: "SB Cowl Internal",
                      mass_g: 11.5,
                      mount_stiffness_n_per_mm: 44,
                      compatible_boards: ["nitehawk_sb", "sb2209_can"],
                    },
                    {
                      id: "top_bracket" as ToolheadBoardMountType,
                      name: "Top-of-Carriage Printed PCB Bracket",
                      short_name: "Top Bracket",
                      mass_g: 8.0,
                      mount_stiffness_n_per_mm: 58,
                      compatible_boards: ["nitehawk_36", "ebb36", "fly_sht36_v3", "ebb42", "nozzle_adxl"],
                    },
                    {
                      id: "cnc_mount" as ToolheadBoardMountType,
                      name: "CNC 6061-T6 Billet Toolboard Mount",
                      short_name: "CNC Billet Mount",
                      mass_g: 14.0,
                      mount_stiffness_n_per_mm: 240,
                      compatible_boards: ["nitehawk_sb", "nitehawk_36", "ebb36", "ebb42", "sb2209_can", "fly_sht36_v3", "nozzle_adxl"],
                    },
                  ];
                  const accelSources = catalog?.accelerometer_sources ?? [
                    { id: "auto" as AccelerometerSourceType, name: "Auto (Active Board → Probe ADXL → Nozzle)", short_name: "Auto", datum_kind: "auto" },
                    { id: "toolhead_board" as AccelerometerSourceType, name: "Toolhead Board Onboard ADXL / LIS2DW", short_name: "Toolhead Board", datum_kind: "toolhead_board" },
                    { id: "probe_carto" as AccelerometerSourceType, name: "Cartographer 3D Onboard ADXL345", short_name: "Cartographer ADXL", datum_kind: "probe" },
                    { id: "probe_beacon" as AccelerometerSourceType, name: "Beacon Rev H Onboard Accelerometer", short_name: "Beacon Accel", datum_kind: "probe" },
                    { id: "nozzle" as AccelerometerSourceType, name: "Nozzle-Mounted ADXL345 (True Tip Datum)", short_name: "Nozzle Tip", datum_kind: "nozzle" },
                    { id: "x_carriage" as AccelerometerSourceType, name: "X-Carriage Mounted ADXL345", short_name: "X-Carriage", datum_kind: "x_carriage" },
                    { id: "bed" as AccelerometerSourceType, name: "Heated Bed Mounted ADXL345 (Y-Axis Bedslinger)", short_name: "Bed", datum_kind: "bed" },
                  ];
                  const mountStyles = catalog?.toolhead_board_mount_styles ?? [
                    { id: "rigid_cnc" as ToolheadBoardMountStyle, name: "Rigid CNC / Metal Standoffs", short_name: "Rigid CNC", stiffness_mult: 1.0 },
                    { id: "printed_standoffs" as ToolheadBoardMountStyle, name: "Printed ABS/ASA Standoffs", short_name: "Printed Standoffs", stiffness_mult: 0.45 },
                    { id: "flexible_clip" as ToolheadBoardMountStyle, name: "Flexible / Snap-Fit Clip", short_name: "Flex Clip", stiffness_mult: 0.2 },
                    { id: "loose_screw" as ToolheadBoardMountStyle, name: "Loose Mounting Screw / Stripped Insert", short_name: "Loose Screw", stiffness_mult: 0.08 },
                  ];
                  const umbilicalTypes = catalog?.umbilical_types ?? [
                    { id: "none" as UmbilicalType, name: "None (0 g)", short_name: "None", mass_g: 0 },
                    { id: "can_umbilical" as UmbilicalType, name: "CAN Bus Umbilical (20 g)", short_name: "CAN Umbilical", mass_g: 20 },
                    { id: "usb_umbilical" as UmbilicalType, name: "USB Toolboard Umbilical (28 g)", short_name: "USB Umbilical", mass_g: 28 },
                    { id: "cpap_15mm" as UmbilicalType, name: "15 mm HT CPAP Hose + Umbilical (38 g)", short_name: "15mm CPAP", mass_g: 38 },
                    { id: "standard" as UmbilicalType, name: "Standard Wire Loom (40 g)", short_name: "Standard Loom", mass_g: 40 },
                    { id: "cpap_18mm" as UmbilicalType, name: "18 mm CPAP Hose + Umbilical (55 g)", short_name: "18mm CPAP", mass_g: 55 },
                    { id: "water_cooled" as UmbilicalType, name: "Water-Cooled Silicone Lines + CAN (58 g)", short_name: "Water-Cooled", mass_g: 58 },
                    { id: "custom" as UmbilicalType, name: "Custom Umbilical Mass", short_name: "Custom", mass_g: 40 },
                  ];
                  const umbilicalSupports = catalog?.umbilical_supports ?? [
                    { id: "none" as UmbilicalSupportType, name: "None (Unsupported Loop)", short_name: "None", mass_delta_g: 0 },
                    { id: "nitinol_wire" as UmbilicalSupportType, name: "Nitinol Support Wire (+4 g)", short_name: "Nitinol Wire", mass_delta_g: 4 },
                    { id: "piano_wire" as UmbilicalSupportType, name: "Spring Steel Piano Wire (+5 g)", short_name: "Piano Wire", mass_delta_g: 5 },
                    { id: "pug" as UmbilicalSupportType, name: "PUG Umbilical Gland (+3 g)", short_name: "PUG Gland", mass_delta_g: 3 },
                    { id: "pg7_gland" as UmbilicalSupportType, name: "PG7 Cable Gland (+6 g)", short_name: "PG7 Gland", mass_delta_g: 6 },
                  ];
                  const rubbingModes = catalog?.umbilical_rubbing_modes ?? [
                    { id: "none" as UmbilicalRubbingType, name: "None (Clear Routing)", short_name: "None", friction_x_n: 0, friction_y_n: 0, stick_slip_noise_mm_s2: 0 },
                    { id: "x_beam" as UmbilicalRubbingType, name: "Rubbing on 2020 X-Beam", short_name: "X-Beam Rub", friction_x_n: 0.34, friction_y_n: 0, stick_slip_noise_mm_s2: 860 },
                    { id: "frame_panel" as UmbilicalRubbingType, name: "Rubbing on Rear / Side Panel", short_name: "Panel Rub", friction_x_n: 0.28, friction_y_n: 0.28, stick_slip_noise_mm_s2: 620 },
                    { id: "gantry_belt" as UmbilicalRubbingType, name: "Rubbing on Moving XY Belt", short_name: "Belt Rub", friction_x_n: 0.55, friction_y_n: 0.5, stick_slip_noise_mm_s2: 1050 },
                  ];
                  const entryWalls = catalog?.conduit_entry_walls ?? [
                    { id: "auto" as ConduitEntryWallType, name: "Auto (Architecture Default)", short_name: "Auto" },
                    { id: "rear_center" as ConduitEntryWallType, name: "Rear Wall — Upper Center", short_name: "Rear Center" },
                    { id: "rear_left" as ConduitEntryWallType, name: "Rear Wall — Upper Left", short_name: "Rear Left" },
                    { id: "rear_right" as ConduitEntryWallType, name: "Rear Wall — Upper Right", short_name: "Rear Right" },
                    { id: "top_center" as ConduitEntryWallType, name: "Top Panel — Center Overhead", short_name: "Top Center" },
                    { id: "top_rear" as ConduitEntryWallType, name: "Top Panel — Rear Edge", short_name: "Top Rear" },
                    { id: "left_side" as ConduitEntryWallType, name: "Left Side Panel — Upper Rear", short_name: "Left Side" },
                    { id: "right_side" as ConduitEntryWallType, name: "Right Side Panel — Upper Rear", short_name: "Right Side" },
                    { id: "rear_bottom" as ConduitEntryWallType, name: "Rear Wall — Lower Bay", short_name: "Rear Bottom" },
                  ];

                  const currentBoard = spec.toolhead.toolhead_board ?? { preset_id: "none" as ToolheadBoardPresetType };
                  const currentBoardId = currentBoard.preset_id ?? "none";
                  const currentBoardMeta = boardCatalog.find((b) => b.id === currentBoardId);
                  const currentMountType: ToolheadBoardMountType =
                    currentBoard.mount_type ?? "auto";
                  const currentMountStyle = currentBoard.mount_style ?? currentBoardMeta?.mount_style ?? "rigid_cnc";
                  const geomBoardMount = sim?.geometry?.board_mount ?? null;
                  const geomUmb = sim?.geometry?.umbilical ?? null;

                  const currentAdxlConfigured: AccelerometerSourceType =
                    spec.toolhead.accelerometer_source ?? "auto";
                  const isCartoProbe =
                    currentZProbe === "cartographer_v3" ||
                    currentZProbe === "cartographer_flat" ||
                    currentZProbe === "cartographer_low_profile";
                  const isBeaconProbe =
                    currentZProbe === "beacon_revh" ||
                    currentZProbe === "beacon_low_profile";
                  const resolvedAdxlSource: string =
                    sim?.geometry?.accelerometer_source?.resolved ??
                    (currentAdxlConfigured !== "auto"
                      ? currentAdxlConfigured
                      : currentBoardId !== "none"
                        ? "toolhead_board"
                        : isCartoProbe
                          ? "probe_carto"
                          : isBeaconProbe
                            ? "probe_beacon"
                            : "nozzle");
                  const resolvedAdxlMeta = accelSources.find((a) => a.id === resolvedAdxlSource);
                  const isHighlightedAdxl =
                    resolvedAdxlSource === "probe_carto" ||
                    resolvedAdxlSource === "probe_beacon" ||
                    resolvedAdxlSource === "toolhead_board";
                  const adxlMismatchWarn =
                    (currentAdxlConfigured === "probe_carto" && !isCartoProbe)
                      ? "Cartographer 3D probe is not currently selected above — using generic Carto datum."
                      : (currentAdxlConfigured === "probe_beacon" && !isBeaconProbe)
                        ? "Beacon Rev H probe is not currently selected above — using generic Beacon datum."
                        : (currentAdxlConfigured === "toolhead_board" && currentBoardId === "none")
                          ? "No toolhead board is selected below — select a board to model PCB standoff resonance."
                          : null;

                  const currentConduitMode = spec.toolhead.conduit_sim_mode ?? "simple";
                  const isSimpleConduit = currentConduitMode === "simple";
                  const currentUmbType: UmbilicalType = spec.toolhead.umbilical_type ?? "standard";
                  const currentUmbMeta = umbilicalTypes.find((u) => u.id === currentUmbType);
                  const currentUmbSupport: UmbilicalSupportType = spec.toolhead.umbilical_support ?? "none";
                  const currentSupportMeta = umbilicalSupports.find((s) => s.id === currentUmbSupport);
                  const currentUmbMassG =
                    (spec.toolhead.umbilical_mass_g ?? currentUmbMeta?.mass_g ?? 40) +
                    (isSimpleConduit ? 0 : (currentSupportMeta?.mass_delta_g ?? 0));
                  const currentRub: UmbilicalRubbingType = spec.toolhead.umbilical_rubbing ?? "none";
                  const cpapBlowerActive = Boolean(
                    spec.toolhead.cpap_blower_id && spec.toolhead.cpap_blower_id !== "none"
                  );
                  const cpapHoseIdMm = spec.toolhead.cpap_hose_id_mm ?? 15;
                  const cpapDragMassG = cpapBlowerActive
                    ? Math.round(18 * Math.pow(Math.max(cpapHoseIdMm, 5) / 15, 3.15))
                    : 0;

                  return (
                    <>
                      <div className="field-row">
                        <label htmlFor="dp-adxl-source">
                          <span>Accelerometer (ADXL) Source</span>
                          <span
                            className={`sub-block-tag ${
                              adxlMismatchWarn ? "warn" : isHighlightedAdxl ? "info" : ""
                            }`}
                            title="Active accelerometer datum driving Input Shaper PSD and Sensor vs Nozzle divergence"
                          >
                            {resolvedAdxlMeta?.short_name ?? humanizeId(resolvedAdxlSource)}
                          </span>
                        </label>
                        <select
                          id="dp-adxl-source"
                          value={currentAdxlConfigured}
                          title="Choose which physical accelerometer records the input-shaper sweep (updates Sensor vs Nozzle PSD & Shaper view)"
                          onChange={(e) => {
                            const nextSrc = e.target.value as AccelerometerSourceType;
                            const meta = accelSources.find((a) => a.id === nextSrc);
                            update(
                              (d) => {
                                d.toolhead.accelerometer_source = nextSrc;
                              },
                              `Accelerometer Source: ${meta?.short_name ?? nextSrc}`
                            );
                          }}
                        >
                          {accelSources.map((src) => {
                            const isFitted =
                              (src.id === "probe_carto" && isCartoProbe) ||
                              (src.id === "probe_beacon" && isBeaconProbe) ||
                              (src.id === "toolhead_board" && currentBoardId !== "none");
                            return (
                              <option key={src.id} value={src.id}>
                                {src.name}
                                {isFitted ? " ✓ Fitted" : ""}
                              </option>
                            );
                          })}
                        </select>
                        {adxlMismatchWarn && (
                          <div className="hint-line warn">{adxlMismatchWarn}</div>
                        )}
                        {!adxlMismatchWarn && showHints && resolvedAdxlMeta?.notes && (
                          <div className="hint-line">{resolvedAdxlMeta.notes}</div>
                        )}
                      </div>

                      <div className="field-row">
                        <label htmlFor="dp-toolhead-board-preset">
                          <span>Toolhead Board / PCB</span>
                          {currentBoardId !== "none" && (
                            <span
                              className={`sub-block-tag ${
                                geomBoardMount?.compatible === false ? "warn" : ""
                              }`}
                            >
                              {Math.round(currentBoard.mass_g ?? currentBoardMeta?.mass_g ?? 0)} g
                              {geomBoardMount && geomBoardMount.mount_added_mass_g > 0
                                ? ` + ${geomBoardMount.mount_added_mass_g.toFixed(0)} g mount`
                                : ""}
                            </span>
                          )}
                        </label>
                        <select
                          id="dp-toolhead-board-preset"
                          value={currentBoardId}
                          title="Toolhead PCB & onboard ADXL345 mount; models PCB standoff resonance peaks and sensor-vs-nozzle divergence"
                          onChange={(e) => {
                            const nextId = e.target.value as ToolheadBoardPresetType;
                            const cat = boardCatalog.find((b) => b.id === nextId);
                            update(
                              (d) => {
                                if (nextId === "none" || !cat) {
                                  d.toolhead.toolhead_board = {
                                    preset_id: "none",
                                    mass_g: 0,
                                    cog_offset_mm: [0, 0, 0],
                                    sensor_offset_mm: [0, 0, 0],
                                    mount_type: "auto",
                                    mount_style: "rigid_cnc",
                                    mount_stiffness_n_per_mm: 500,
                                    sensor_angle_error_deg: 0,
                                    stationary_noise_mm_s2: 20,
                                  };
                                } else {
                                  d.toolhead.toolhead_board = {
                                    preset_id: nextId,
                                    mass_g: cat.mass_g,
                                    cog_offset_mm: [...cat.cog_offset_mm] as [number, number, number],
                                    sensor_offset_mm: [...cat.sensor_offset_mm] as [number, number, number],
                                    mount_type: cat.default_mount_type ?? "auto",
                                    mount_style: cat.mount_style,
                                    mount_stiffness_n_per_mm: cat.mount_stiffness_n_per_mm,
                                    sensor_angle_error_deg: cat.sensor_angle_error_deg,
                                    stationary_noise_mm_s2: cat.stationary_noise_mm_s2,
                                  };
                                }
                              },
                              `Toolhead Board: ${cat?.short_name ?? nextId}`
                            );
                          }}
                        >
                          {boardCatalog
                            .filter(
                              (b) =>
                                b.id === "none" ||
                                b.id === "board_36" ||
                                b.id === "board_42" ||
                                b.id === currentBoardId
                            )
                            .map((b) => (
                              <option key={b.id} value={b.id}>
                                {b.id === "none"
                                  ? "None (No Toolhead Board)"
                                  : b.id === "board_36"
                                    ? "36 mm Generic Board (NEMA14 · 14 g)"
                                    : b.id === "board_42"
                                      ? "42 mm Generic Board (NEMA17 · 19 g)"
                                      : `${b.name} (Legacy)`}
                              </option>
                            ))}
                        </select>
                      </div>

                      {currentBoardId !== "none" && (
                        <>
                          <div className="field-row">
                            <label htmlFor="dp-toolhead-board-mount-type">
                              <span>Physical Board Mount</span>
                              <span
                                className={`sub-block-tag ${
                                  geomBoardMount?.mount_compatible === false ? "warn" : ""
                                }`}
                              >
                                {boardMountTypes.find(
                                  (m) => m.id === (geomBoardMount?.mount_type ?? currentMountType)
                                )?.short_name ?? humanizeId(geomBoardMount?.mount_type ?? currentMountType)}
                              </span>
                            </label>
                            <select
                              id="dp-toolhead-board-mount-type"
                              value={currentMountType}
                              title="Physical mounting bracket and PUG strain-relief geometry for the toolhead PCB"
                              onChange={(e) => {
                                const nextMt = e.target.value as ToolheadBoardMountType;
                                const mtMeta = boardMountTypes.find((m) => m.id === nextMt);
                                update(
                                  (d) => {
                                    if (!d.toolhead.toolhead_board) {
                                      d.toolhead.toolhead_board = { preset_id: currentBoardId };
                                    }
                                    d.toolhead.toolhead_board.mount_type = nextMt;
                                  },
                                  `Board Mount Type: ${mtMeta?.short_name ?? humanizeId(nextMt)}`
                                );
                              }}
                            >
                              <option value="auto">
                                Auto (
                                {boardMountTypes.find(
                                  (m) => m.id === (currentBoardMeta?.default_mount_type ?? "rear_nema14_standoff")
                                )?.short_name ?? "Default"}
                                )
                              </option>
                              {boardMountTypes.map((mt) => {
                                const compatBoard =
                                  !mt.compatible_boards || mt.compatible_boards.includes(currentBoardId);
                                const compatTh =
                                  !mt.compatible_toolheads ||
                                  !activeThPresetId ||
                                  activeThPresetId === "custom" ||
                                  mt.compatible_toolheads.includes(activeThPresetId);
                                return (
                                  <option key={mt.id} value={mt.id}>
                                    {mt.name} ({mt.mass_g.toFixed(1)} g)
                                    {!compatBoard || !compatTh ? " (Check fit)" : ""}
                                  </option>
                                );
                              })}
                            </select>
                            {geomBoardMount?.compatibility_warnings &&
                              geomBoardMount.compatibility_warnings.length > 0 && (
                                <div className="hint-line warn">
                                  {geomBoardMount.compatibility_warnings.join(" ")}
                                </div>
                              )}
                          </div>

                          <div className="field-row">
                            <label htmlFor="dp-toolhead-board-mount">
                              <span>Standoff Mount (Printed vs Metal)</span>
                              <span
                                className={`sub-block-tag ${
                                  currentMountStyle === "loose_screw"
                                    ? "bad"
                                    : currentMountStyle === "flexible_clip"
                                      ? "warn"
                                      : ""
                                }`}
                              >
                                {currentMountStyle === "rigid_cnc"
                                  ? "Metal Standoffs"
                                  : currentMountStyle === "printed_standoffs"
                                    ? "Printed Standoffs"
                                    : mountStyles.find((m) => m.id === currentMountStyle)?.short_name ??
                                      humanizeId(currentMountStyle)}
                                {sim?.toolhead_accessories_fea?.toolhead_board?.fundamental_freq_hz
                                  ? ` · ${Math.round(sim.toolhead_accessories_fea.toolhead_board.fundamental_freq_hz)} Hz`
                                  : ""}
                              </span>
                            </label>
                            <select
                              id="dp-toolhead-board-mount"
                              value={currentMountStyle}
                              title="Printed ABS/ASA standoffs vs machined metal hex standoffs (modeled in 3D multi-standoff FEA)"
                              onChange={(e) => {
                                const nextStyle = e.target.value as ToolheadBoardMountStyle;
                                update(
                                  (d) => {
                                    if (!d.toolhead.toolhead_board) {
                                      d.toolhead.toolhead_board = { preset_id: currentBoardId };
                                    }
                                    d.toolhead.toolhead_board.mount_style = nextStyle;
                                  },
                                  `Standoff Mount: ${nextStyle === "rigid_cnc" ? "Metal Standoffs" : nextStyle === "printed_standoffs" ? "Printed Standoffs" : humanizeId(nextStyle)}`
                                );
                              }}
                            >
                              <option value="printed_standoffs">Printed Standoffs (ABS/ASA)</option>
                              <option value="rigid_cnc">Metal Hex Standoffs (Brass / CNC)</option>
                              <option value="flexible_clip">Flexible Printed Clip (Low Stiffness)</option>
                              <option value="loose_screw">Loose Standoff Screw (Fault)</option>
                            </select>
                          </div>
                        </>
                      )}

                      <div className="field-row">
                        <div className="field-label" id="dp-conduit-mode-label">
                          <span>Cable &amp; CPAP Mode</span>
                          <span className={`sub-block-tag ${isSimpleConduit ? "" : "info"}`}>
                            {isSimpleConduit ? "Simple" : "3D Routing"}
                          </span>
                        </div>
                        <div
                          className="pill-toggle-row"
                          role="group"
                          aria-labelledby="dp-conduit-mode-label"
                        >
                          <button
                            type="button"
                            className={`pill-toggle-btn ${isSimpleConduit ? "active" : ""}`}
                            aria-pressed={isSimpleConduit}
                            title="Simulate moving drag mass & lumped cable whip only — hides 3D routing, slack, and suspension settings"
                            onClick={() => {
                              if (isSimpleConduit) return;
                              update(
                                (d) => {
                                  d.toolhead.conduit_sim_mode = "simple";
                                  d.toolhead.umbilical_support = "none";
                                  d.toolhead.cpap_support = "none";
                                  d.toolhead.umbilical_rubbing = "none";
                                },
                                "Cable & CPAP Mode: Simple (Mass & Drag)"
                              );
                            }}
                          >
                            Simple (Mass &amp; Drag)
                          </button>
                          <button
                            type="button"
                            className={`pill-toggle-btn ${!isSimpleConduit ? "active" : ""}`}
                            aria-pressed={!isSimpleConduit}
                            title="Full 3D cable & CPAP hose routing with entry walls, slack, overhead suspension, clearances, and 25-node FEA"
                            onClick={() => {
                              if (!isSimpleConduit) return;
                              update(
                                (d) => {
                                  d.toolhead.conduit_sim_mode = "detailed";
                                },
                                "Cable & CPAP Mode: 3D Routing"
                              );
                            }}
                          >
                            3D Routing
                          </button>
                        </div>
                      </div>

                      <div className={isSimpleConduit ? "field-grid-2" : undefined}>
                        <div className="field-row">
                          <label htmlFor="dp-umbilical-type">
                            <span>{isSimpleConduit ? "Umbilical / Hose" : "Umbilical Routing"}</span>
                            {!isSimpleConduit && (
                              <span className="sub-block-tag">{Math.round(currentUmbMassG)} g</span>
                            )}
                          </label>
                          <select
                            id="dp-umbilical-type"
                            value={currentUmbType}
                            title="Toolhead wiring/hose architecture governing moving umbilical mass and cable whip"
                            onChange={(e) => {
                              const nextType = e.target.value as UmbilicalType;
                              const meta = umbilicalTypes.find((u) => u.id === nextType);
                              update(
                                (d) => {
                                  d.toolhead.umbilical_type = nextType;
                                  if (nextType !== "custom") {
                                    d.toolhead.umbilical_mass_g = meta?.mass_g ?? 40;
                                  } else if (d.toolhead.umbilical_mass_g == null) {
                                    d.toolhead.umbilical_mass_g = 40;
                                  }
                                },
                                `Umbilical Routing: ${meta?.short_name ?? nextType}`
                              );
                            }}
                          >
                            {umbilicalTypes.map((u) => (
                              <option key={u.id} value={u.id}>
                                {u.name}
                              </option>
                            ))}
                          </select>
                        </div>

                        {isSimpleConduit && (
                          <div className="field-row">
                            <label htmlFor="dp-umbilical-mass-g">Drag Mass (g)</label>
                            <DebouncedNumberInput
                              id="dp-umbilical-mass-g"
                              min={0}
                              max={250}
                              step={1}
                              value={spec.toolhead.umbilical_mass_g ?? currentUmbMeta?.mass_g ?? 40}
                              title="Total moving drag mass of umbilical harness / CPAP hose carried by the toolhead (g)"
                              onCommit={(clamped) => {
                                update(
                                  (d) => {
                                    d.toolhead.umbilical_mass_g = clamped;
                                    d.toolhead.umbilical_type = "custom";
                                  },
                                  `Umbilical Drag Mass: ${clamped} g`
                                );
                              }}
                            />
                          </div>
                        )}
                      </div>

                      {isSimpleConduit && (
                        <div className="hint-line">
                          Simulates {Math.round(currentUmbMassG)} g moving drag mass &amp; lumped cable whip
                          {cpapBlowerActive ? ` (CPAP Ø${cpapHoseIdMm} mm hose ~${cpapDragMassG} g ref)` : ""}.
                          Switch to 3D Routing for slack, entry walls, or suspension hardware.
                        </div>
                      )}

                      {!isSimpleConduit && (
                        <>
                      <div className="field-grid-2">
                        <div className="field-row">
                          <label htmlFor="dp-umbilical-support">Support / Suspension</label>
                          <select
                            id="dp-umbilical-support"
                            value={currentUmbSupport}
                            title="Strain relief (PUG / PG7), spring-wire spine (Nitinol / Piano wire), or overhead suspension (Badge Retractor / Bungee / Flex Boom)"
                            onChange={(e) => {
                              const nextSup = e.target.value as UmbilicalSupportType;
                              update(
                                (d) => {
                                  d.toolhead.umbilical_support = nextSup;
                                },
                                `Umbilical Support: ${humanizeId(nextSup)}`
                              );
                            }}
                          >
                            {umbilicalSupports.map((s) => (
                              <option key={s.id} value={s.id}>
                                {s.short_name}
                              </option>
                            ))}
                          </select>
                        </div>

                        <div className="field-row">
                          <label htmlFor="dp-umbilical-mass-g">Drag Mass (g)</label>
                          <DebouncedNumberInput
                            id="dp-umbilical-mass-g"
                            min={0}
                            max={250}
                            step={1}
                            value={spec.toolhead.umbilical_mass_g ?? currentUmbMeta?.mass_g ?? 40}
                            title="Base moving mass of umbilical harness or CPAP hose (g)"
                            onCommit={(clamped) => {
                              update(
                                (d) => {
                                  d.toolhead.umbilical_mass_g = clamped;
                                  d.toolhead.umbilical_type = "custom";
                                },
                                `Umbilical Drag Mass: ${clamped} g`
                              );
                            }}
                          />
                        </div>
                      </div>

                      {(currentUmbSupport === "badge_retractor" ||
                        currentUmbSupport === "bungee_cord" ||
                        currentUmbSupport === "flex_boom") && (
                        <div className="field-grid-3">
                          {(["X", "Y", "Z"] as const).map((axis, axisIdx) => {
                            const off = spec.toolhead.umbilical_suspension_offset_mm ?? [0, 0, 0];
                            return (
                              <div className="field-row" key={axis}>
                                <label htmlFor={`dp-umb-susp-off-${axis.toLowerCase()}`}>
                                  Mount {axis} (mm)
                                </label>
                                <DebouncedNumberInput
                                  id={`dp-umb-susp-off-${axis.toLowerCase()}`}
                                  min={-600}
                                  max={600}
                                  step={5}
                                  value={off[axisIdx]}
                                  title={`Fine ${axis} shift (mm) of the ${humanizeId(currentUmbSupport)} mount point (can extend outside the bare frame for tall toppers)`}
                                  onCommit={(clamped) => {
                                    update(
                                      (d) => {
                                        const cur: [number, number, number] = d.toolhead.umbilical_suspension_offset_mm
                                          ? [...d.toolhead.umbilical_suspension_offset_mm]
                                          : [0, 0, 0];
                                        cur[axisIdx] = clamped;
                                        d.toolhead.umbilical_suspension_offset_mm =
                                          cur[0] === 0 && cur[1] === 0 && cur[2] === 0 ? null : cur;
                                      },
                                      `Suspension Mount ${axis}: ${clamped} mm`
                                    );
                                  }}
                                />
                              </div>
                            );
                          })}
                        </div>
                      )}

                      {geomUmb?.active && (
                        <div
                          className={`hint-line ${
                            geomUmb.contact_warnings && geomUmb.contact_warnings.length > 0
                              ? "warn"
                              : ""
                          }`}
                        >
                          {geomUmb.contact_warnings && geomUmb.contact_warnings.length > 0
                            ? geomUmb.contact_warnings[0]
                            : `Arc ${Math.round(geomUmb.arc_length_mm)} mm · Min R ${
                                geomUmb.min_bend_radius_mm != null
                                  ? `${geomUmb.min_bend_radius_mm.toFixed(0)} mm`
                                  : "—"
                              } · Clear ${geomUmb.clearances_mm.min_overall.toFixed(0)} mm`}
                          {sim?.toolhead_accessories_fea?.umbilical?.active && (
                            <>
                              {" · FEA "}
                              {sim.toolhead_accessories_fea.umbilical.fundamental_whip_hz?.toFixed(1) ?? "—"} Hz ·{" "}
                              {sim.toolhead_accessories_fea.umbilical.peak_stress_mpa?.toFixed(2) ?? "0"} MPa ·{" "}
                              Pull {sim.toolhead_accessories_fea.umbilical.toolhead_reaction_force_n?.toFixed(2) ?? "0"} N
                            </>
                          )}
                        </div>
                      )}

                      {geomUmb?.active && (
                        <>
                          <div className="field-grid-2">
                            <div className="field-row">
                              <label htmlFor="dp-umbilical-entry-wall">
                                <span>Umbilical Frame Entry</span>
                                <span className="sub-block-tag">
                                  {entryWalls.find((w) => w.id === (spec.toolhead.umbilical_entry_wall ?? "auto"))?.short_name ?? "Auto"}
                                </span>
                              </label>
                              <select
                                id="dp-umbilical-entry-wall"
                                value={spec.toolhead.umbilical_entry_wall ?? "auto"}
                                title="Choose which frame wall or enclosure panel the umbilical cable enters through"
                                onChange={(e) => {
                                  const nextWall = e.target.value as ConduitEntryWallType;
                                  const meta = entryWalls.find((w) => w.id === nextWall);
                                  update(
                                    (d) => {
                                      d.toolhead.umbilical_entry_wall = nextWall;
                                    },
                                    `Umbilical Entry: ${meta?.short_name ?? nextWall}`
                                  );
                                }}
                              >
                                {entryWalls.map((w) => (
                                  <option key={w.id} value={w.id}>
                                    {w.name}
                                  </option>
                                ))}
                              </select>
                            </div>

                            <div className="field-row">
                              <label htmlFor="dp-umbilical-slack-mm">Extra Slack (mm)</label>
                              <DebouncedNumberInput
                                id="dp-umbilical-slack-mm"
                                min={-60}
                                max={250}
                                step={10}
                                value={spec.toolhead.umbilical_slack_mm ?? 0}
                                title="Extra umbilical cable slack fed inside the chamber so the toolhead reaches front corners (mm; 0 = auto)"
                                onCommit={(clamped) => {
                                  update(
                                    (d) => {
                                      d.toolhead.umbilical_slack_mm = clamped;
                                    },
                                    `Umbilical Extra Slack: ${clamped} mm`
                                  );
                                }}
                              />
                            </div>
                          </div>

                          <div className="field-grid-3">
                            {(["X", "Y", "Z"] as const).map((axis, axisIdx) => {
                              const off = spec.toolhead.umbilical_entry_offset_mm ?? [0, 0, 0];
                              return (
                                <div className="field-row" key={axis}>
                                  <label htmlFor={`dp-umb-entry-off-${axis.toLowerCase()}`}>
                                    Entry {axis} (mm)
                                  </label>
                                  <DebouncedNumberInput
                                    id={`dp-umb-entry-off-${axis.toLowerCase()}`}
                                    min={-600}
                                    max={600}
                                    step={5}
                                    value={off[axisIdx]}
                                    title={`Fine ${axis} shift (mm) of the umbilical entry point (can extend outside the bare frame for tall toppers / external mounts)`}
                                    onCommit={(clamped) => {
                                      update(
                                        (d) => {
                                          const cur: [number, number, number] = d.toolhead.umbilical_entry_offset_mm
                                            ? [...d.toolhead.umbilical_entry_offset_mm]
                                            : [0, 0, 0];
                                          cur[axisIdx] = clamped;
                                          d.toolhead.umbilical_entry_offset_mm =
                                            cur[0] === 0 && cur[1] === 0 && cur[2] === 0 ? null : cur;
                                        },
                                        `Umbilical Entry ${axis} Offset: ${clamped} mm`
                                      );
                                    }}
                                  />
                                </div>
                              );
                            })}
                          </div>
                        </>
                      )}

                      {sim?.geometry?.cpap_hose?.active && (() => {
                        const cpapSupports = catalog?.cpap_supports ?? [
                          { id: "none" as CpapSupportType, name: "Free / Unsupported Hose", short_name: "Free Hose" },
                          { id: "coroute_umbilical" as CpapSupportType, name: "Clipped to Umbilical (Co-Routed Spine)", short_name: "Clip to Umbilical" },
                          { id: "badge_retractor" as CpapSupportType, name: "Keychain Badge Retractor Suspension", short_name: "Badge Retractor" },
                          { id: "bungee_cord" as CpapSupportType, name: "Overhead Bungee / Shock-Cord Suspension", short_name: "Bungee Suspension" },
                          { id: "flex_boom" as CpapSupportType, name: "Flexible Whip Boom (Fiberglass / CF Rod)", short_name: "Flex Whip Boom" },
                        ];
                        const currentCpapSupport: CpapSupportType = spec.toolhead.cpap_support ?? "none";
                        return (
                        <>
                          <div className="field-row">
                            <label htmlFor="dp-cpap-support-th">
                              <span>CPAP Hose Support</span>
                              <span className="sub-block-tag info">
                                {cpapSupports.find((s) => s.id === currentCpapSupport)?.short_name ?? "Free Hose"}
                              </span>
                            </label>
                            <select
                              id="dp-cpap-support-th"
                              value={currentCpapSupport}
                              title="Leave CPAP hose free/unconstrained or attach a support system (clip to umbilical, badge retractor, bungee, or flex boom)"
                              onChange={(e) => {
                                const nextSup = e.target.value as CpapSupportType;
                                const meta = cpapSupports.find((s) => s.id === nextSup);
                                update(
                                  (d) => {
                                    d.toolhead.cpap_support = nextSup;
                                  },
                                  `CPAP Support: ${meta?.short_name ?? humanizeId(nextSup)}`
                                );
                              }}
                            >
                              {cpapSupports.map((s) => (
                                <option key={s.id} value={s.id}>
                                  {s.name}
                                </option>
                              ))}
                            </select>
                          </div>

                          {(currentCpapSupport === "badge_retractor" ||
                            currentCpapSupport === "bungee_cord" ||
                            currentCpapSupport === "flex_boom") && (
                            <div className="field-grid-3">
                              {(["X", "Y", "Z"] as const).map((axis, axisIdx) => {
                                const off = spec.toolhead.cpap_suspension_offset_mm ?? [0, 0, 0];
                                return (
                                  <div className="field-row" key={axis}>
                                    <label htmlFor={`dp-cpap-susp-off-${axis.toLowerCase()}`}>
                                      CPAP Mount {axis} (mm)
                                    </label>
                                    <DebouncedNumberInput
                                      id={`dp-cpap-susp-off-${axis.toLowerCase()}`}
                                      min={-600}
                                      max={600}
                                      step={5}
                                      value={off[axisIdx]}
                                      title={`Fine ${axis} shift (mm) of the CPAP ${humanizeId(currentCpapSupport)} mount point (can extend outside the bare frame for tall toppers)`}
                                      onCommit={(clamped) => {
                                        update(
                                          (d) => {
                                            const cur: [number, number, number] = d.toolhead.cpap_suspension_offset_mm
                                              ? [...d.toolhead.cpap_suspension_offset_mm]
                                              : [0, 0, 0];
                                            cur[axisIdx] = clamped;
                                            d.toolhead.cpap_suspension_offset_mm =
                                              cur[0] === 0 && cur[1] === 0 && cur[2] === 0 ? null : cur;
                                          },
                                          `CPAP Suspension Mount ${axis}: ${clamped} mm`
                                        );
                                      }}
                                    />
                                  </div>
                                );
                              })}
                            </div>
                          )}

                          <div className="field-grid-2">
                            <div className="field-row">
                              <label htmlFor="dp-cpap-entry-wall-th">
                                <span>CPAP Hose Frame Entry</span>
                                <span className="sub-block-tag info">
                                  {entryWalls.find((w) => w.id === (spec.toolhead.cpap_entry_wall ?? "auto"))?.short_name ?? "Auto"}
                                </span>
                              </label>
                              <select
                                id="dp-cpap-entry-wall-th"
                                value={spec.toolhead.cpap_entry_wall ?? "auto"}
                                title="Choose which frame wall or enclosure panel the CPAP hose enters through"
                                onChange={(e) => {
                                  const nextWall = e.target.value as ConduitEntryWallType;
                                  const meta = entryWalls.find((w) => w.id === nextWall);
                                  update(
                                    (d) => {
                                      d.toolhead.cpap_entry_wall = nextWall;
                                    },
                                    `CPAP Entry: ${meta?.short_name ?? nextWall}`
                                  );
                                }}
                              >
                                {entryWalls.map((w) => (
                                  <option key={w.id} value={w.id}>
                                    {w.name}
                                  </option>
                                ))}
                              </select>
                            </div>

                            <div className="field-row">
                              <label htmlFor="dp-cpap-slack-mm-th">CPAP Slack (mm)</label>
                              <DebouncedNumberInput
                                id="dp-cpap-slack-mm-th"
                                min={-60}
                                max={250}
                                step={10}
                                value={spec.toolhead.cpap_slack_mm ?? 0}
                                title="Extra CPAP hose slack fed inside the chamber so the toolhead reaches front corners (mm; 0 = auto)"
                                onCommit={(clamped) => {
                                  update(
                                    (d) => {
                                      d.toolhead.cpap_slack_mm = clamped;
                                    },
                                    `CPAP Extra Slack: ${clamped} mm`
                                  );
                                }}
                              />
                            </div>
                          </div>

                          <div className="field-grid-3">
                            {(["X", "Y", "Z"] as const).map((axis, axisIdx) => {
                              const off = spec.toolhead.cpap_entry_offset_mm ?? [0, 0, 0];
                              return (
                                <div className="field-row" key={axis}>
                                  <label htmlFor={`dp-cpap-entry-off-${axis.toLowerCase()}`}>
                                    CPAP {axis} (mm)
                                  </label>
                                  <DebouncedNumberInput
                                    id={`dp-cpap-entry-off-${axis.toLowerCase()}`}
                                    min={-600}
                                    max={600}
                                    step={5}
                                    value={off[axisIdx]}
                                    title={`Fine ${axis} shift (mm) of the CPAP hose entry point (can extend outside the bare frame for tall toppers / external mounts)`}
                                    onCommit={(clamped) => {
                                      update(
                                        (d) => {
                                          const cur: [number, number, number] = d.toolhead.cpap_entry_offset_mm
                                            ? [...d.toolhead.cpap_entry_offset_mm]
                                            : [0, 0, 0];
                                          cur[axisIdx] = clamped;
                                          d.toolhead.cpap_entry_offset_mm =
                                            cur[0] === 0 && cur[1] === 0 && cur[2] === 0 ? null : cur;
                                        },
                                        `CPAP Entry ${axis} Offset: ${clamped} mm`
                                      );
                                    }}
                                  />
                                </div>
                              );
                            })}
                          </div>
                        </>
                        );
                      })()}

                      <div className="field-row">
                        <label htmlFor="dp-umbilical-rubbing">
                          <span>Umbilical Rubbing Contact</span>
                          {currentRub !== "none" && (
                            <span className="sub-block-tag bad">Noise</span>
                          )}
                        </label>
                        <select
                          id="dp-umbilical-rubbing"
                          value={currentRub}
                          title="Simulate braided umbilical rubbing on the X-beam, enclosure panel, or gantry belt"
                          onChange={(e) => {
                            const nextRub = e.target.value as UmbilicalRubbingType;
                            update(
                              (d) => {
                                d.toolhead.umbilical_rubbing = nextRub;
                              },
                              `Umbilical Rubbing: ${humanizeId(nextRub)}`
                            );
                          }}
                        >
                          {rubbingModes.map((r) => (
                            <option key={r.id} value={r.id}>
                              {r.name}
                            </option>
                          ))}
                        </select>
                        {showHints && (
                          <div className="hint-line">
                            Umbilical drag across a 2020 X-beam or belt raises AXES_MAP motion noise
                            to 600–1050 mm/s² while stationary noise stays ~25 mm/s².
                          </div>
                        )}
                      </div>
                        </>
                      )}
                    </>
                  );
                })()}
              </div>
              )}
            </div>

  );
};

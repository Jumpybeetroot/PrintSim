import {
  AwdSyncMode,
  BracingType,
  FrontBraceType,
  InputShaperType,
  PrinterSpecData,
  ShaperFirmwareType,
  TopBraceType,
} from "../types";

export const BRACING_LABELS: Record<BracingType, string> = {
  none: "None (Open Frame)",
  cast_corner_brackets: "Cast Al Corner Brackets (HBLFSN5/6/8 — CAD)",
  cnc_corner_gussets: "CNC Al 5-Hole Corner Gussets (5–6mm — CAD)",
  rear_flat_bar_x: "Bolted Rear Flat-Bar X-Brace (25×5mm Al)",
  side_flat_bar_x: "Bolted Side Flat-Bar X-Braces (25×5mm Al)",
  rear_and_side_flat_bars: "Bolted Rear + Side Flat-Bar X-Braces (25×5mm)",
  gussets_and_flat_bars: "CNC Corner Gussets + Rear/Side Flat-Bar X-Braces",
  corner_anchors_and_x_bars: "Corner Anchor Plates + 1-Bolt X-Bars (Tiny Box + Local Bar)",
  big_corner_gussets_150: "16× Big 150mm Corner L-Gussets (4mm Al, Zero Diagonals)",
};

const LEGACY_BRACING_MAP: Record<string, BracingType> = {
  corner_gussets: "cnc_corner_gussets",
  top_cross: "cnc_corner_gussets",
  rear_cross: "rear_flat_bar_x",
  side_cross: "side_flat_bar_x",
  rear_and_sides: "rear_and_side_flat_bars",
  full_truss: "gussets_and_flat_bars",
};

export function normalizeBracingType(raw: string | undefined | null): BracingType {
  if (!raw) return "none";
  const k = raw.trim().toLowerCase();
  if (k in BRACING_LABELS) return k as BracingType;
  return LEGACY_BRACING_MAP[k] ?? "none";
}

export const TOP_BRACE_LABELS: Record<TopBraceType, string> = {
  none: "None (Open Top)",
  cnc_halo_ring: "CNC Halo Ring (5mm Al, 50mm flange)",
  bent_al_top_rim: "Bent Al 5052 Flanged Top Rim (2.5mm, Lid Collar)",
  rear_v_and_front_corners: "Rear-V + Front Corners (25×5mm Bar)",
  corner_45_bars: "4× Top Corner 45° Bars (25×5mm)",
};

export const FRONT_BRACE_LABELS: Record<FrontBraceType, string> = {
  none: "None (Open Front Door)",
  cnc_portal_frame: "CNC Portal Frame (5mm Al, 55mm border)",
  header_and_skirt: "Upper Header + Lower Skirt (5mm Al)",
  bent_al_standoff_portal: "Bent Al 5052 10mm-Standoff Mid-Split U-Portal (3mm, Unbroken AWD)",
  corner_45_bars: "4× Front Corner 45° Bars (25×5mm)",
};

export const ARCH_LABELS: Record<PrinterSpecData["architecture"], string> = {
  corexy: "CoreXY",
  box_cartesian: "Box Cartesian",
  cartesian_bedslinger: "Cartesian Bedslinger",
  delta: "Delta",
};

export const Z_DRIVE_LABELS: Record<string, string> = {
  leadscrew_triple: "Fixed Gantry (Trident)",
  belted_quad_z: "Flying Gantry (Voron 2.4)",
  leadscrew_dual: "Fixed Gantry (Dual-Z)",
  leadscrew_dual_belt_sync: "Fixed Gantry (Belt-Synced Dual-Z)",
  leadscrew_single: "Fixed Gantry (Single-Z)",
};

export const BELT_LABELS: Record<PrinterSpecData["gantry"]["belt"]["type"], string> = {
  gt2_6mm: "GT2 6mm",
  gt2_9mm: "GT2 9mm",
  gt3_9mm: "GT3 (2MGT) 9mm",
  gt2_10mm: "GT2 10mm (Monolith)",
  gt3_10mm: "GT3 (2MGT) 10mm",
  gt2_12mm: "GT2 12mm",
  gt2_15mm: "GT2 15mm",
  gt2_dual_9mm: "Dual 2GT 9mm (18mm)",
  "3gt_9mm": "Gates 3GT 9mm",
  "3gt_12mm": "Gates 3GT 12mm",
  "3gt_15mm": "Gates 3GT 15mm",
  at3_10mm: "AT3 10mm Steel/TPU",
  at3_16mm: "AT3 16mm Steel/TPU",
  at3_gen3_16mm: "AT3 Gen III 16mm",
  htd3m_15mm: "HTD 3M 15mm Steel/TPU",
  at5_16mm: "AT5 16mm Heavy Steel",
  steel_band_10mm: "301 SS Steel Band 10×0.051mm",
  steel_band_12mm: "301 SS Steel Band 12×0.076mm",
  capstan_ss_7x19_0_8mm: "304 SS Wire Rope 0.8mm (7×19)",
  capstan_ss_7x19_1_2mm: "304 SS Wire Rope 1.2mm (7×19)",
  capstan_tungsten_0_6mm: "Tungsten Cable 0.61mm (7×19)",
  capstan_tungsten_0_9mm: "Tungsten Cable 0.91mm (7×19)",
  capstan_tungsten_1_2mm: "Tungsten Cable 1.2mm (7×49)",
  capstan_dyneema_sk99_1_0mm: "Dyneema SK99 Braid 1.0mm",
  capstan_dyneema_dm20_1_2mm: "Dyneema DM20 Zero-Creep 1.2mm",
  capstan_vectran_1_0mm: "Vectran LCP Braid 1.0mm",
};

export const CHAMBER_HEATER_LABELS: Record<string, string> = {
  none: "None (Passive)",
  monolith_100w_ptc: "Monolith 100W 24V PTC",
  qidi_plus4_400w_ptc: "Qidi Plus 4 400W AC PTC",
  monolith_500w_ptc: "Monolith 500W AC PTC",
};

export const CPAP_BLOWER_LABELS: Record<string, string> = {
  none: "Onboard Fans",
  ws7040_24v: "WS7040 24V (5.8 dm³/s)",
  wm9290_24v: "WM9290 24V (9.2 dm³/s)",
  wm7575_220vac: "WM7575 220VAC (11.6 dm³/s)",
};

export const SHAPER_LABELS: Record<InputShaperType, string> = {
  auto: "Auto (Klipper)",
  none: "None",
  zv: "ZV",
  mzv: "MZV",
  ei: "EI",
  "2hump_ei": "2HUMP_EI",
  "3hump_ei": "3HUMP_EI",
  zvdd: "ZVDD",
  smooth_zv: "SMOOTH_ZV (sin² approx.)",
  smooth_ei: "SMOOTH_EI (sin² approx.)",
  smooth_flatness: "SMOOTH_FLATNESS (Kalico, single zero)",
  smooth_flatness_zvd: "SMOOTH_FLATNESS_ZVD (Kalico, double zero)",
  smooth_flatness_ei: "SMOOTH_FLATNESS_EI (Kalico, split zeros)",
  kalico_smooth_zv: "smooth_zv (Kalico)",
  kalico_smooth_mzv: "smooth_mzv (Kalico)",
  kalico_smooth_ei: "smooth_ei (Kalico)",
  kalico_smooth_2hump_ei: "smooth_2hump_ei (Kalico)",
  kalico_smooth_zvd_ei: "smooth_zvd_ei (Kalico)",
  kalico_smooth_si: "smooth_si (Kalico)",
};

/**
 * Kalico's polynomial smoothers: the backend's shaper name -> Kalico's own name, which is also the
 * `shaper_type` to write in its config. The `KALICO_` prefix keeps them apart from PrintSim's own
 * `SMOOTH_ZV` / `SMOOTH_EI` approximations.
 */
export const KALICO_SMOOTHER_NAMES: Record<string, string> = {
  KALICO_SMOOTH_ZV: "smooth_zv",
  KALICO_SMOOTH_MZV: "smooth_mzv",
  KALICO_SMOOTH_EI: "smooth_ei",
  KALICO_SMOOTH_2HUMP_EI: "smooth_2hump_ei",
  KALICO_SMOOTH_ZVD_EI: "smooth_zvd_ei",
  KALICO_SMOOTH_SI: "smooth_si",
};

/** The `shaper_type` to write in printer.cfg for a backend shaper name (`MZV` -> `mzv`). */
export function shaperConfigName(name: string | null | undefined): string {
  const key = String(name ?? "").trim().toUpperCase();
  return KALICO_SMOOTHER_NAMES[key] ?? key.toLowerCase();
}

/** A backend shaper name as shown: Kalico's smoothers by Kalico's own name, the others unchanged. */
export function shaperDisplayName(name: string | null | undefined): string {
  const raw = String(name ?? "");
  return KALICO_SMOOTHER_NAMES[raw.trim().toUpperCase()] ?? raw;
}

export const SHAPER_FIRMWARE_LABELS: Record<ShaperFirmwareType, string> = {
  klipper: "Klipper (Nov 2025 on)",
  klipper_legacy: "Klipper (before Nov 2025)",
  kalico: "Kalico",
};

/** Label for a firmware rule name from the backend; unknown names fall back to the raw value. */
export function shaperFirmwareLabel(firmware: string | null | undefined): string {
  const key = (firmware ?? "klipper") as ShaperFirmwareType;
  return SHAPER_FIRMWARE_LABELS[key] ?? String(firmware);
}

export const AWD_SYNC_LABELS: Record<AwdSyncMode, string> = {
  none: "Off (Independent)",
  torque_mirror: "Stage 1: Torque Mirror",
  position_equalizer: "Stage 2: Position + Equalizer",
};

export function isCapstanBeltType(beltType: string | undefined | null): boolean {
  const b = beltType ?? "";
  return b.startsWith("steel_band_") || b.startsWith("capstan_");
}

export function getBeltDefaults(
  beltType: PrinterSpecData["gantry"]["belt"]["type"]
): { pitch_mm: number; core: PrinterSpecData["gantry"]["belt"]["core"] } {
  if (beltType.startsWith("gt2_") || beltType.startsWith("gt3_")) {
    return { pitch_mm: 2.0, core: "fiberglass" };
  }
  if (beltType.startsWith("3gt_")) {
    return { pitch_mm: 3.0, core: "fiberglass" };
  }
  if (beltType.startsWith("steel_band_") || beltType.startsWith("capstan_ss_")) {
    return { pitch_mm: 2.0, core: "steel" };
  }
  if (beltType.startsWith("capstan_tungsten_")) {
    return { pitch_mm: 2.0, core: "tungsten" };
  }
  if (beltType.startsWith("capstan_dyneema_")) {
    return { pitch_mm: 2.0, core: "uhmwpe" };
  }
  if (beltType.startsWith("capstan_vectran_")) {
    return { pitch_mm: 2.0, core: "vectran" };
  }
  if (beltType.startsWith("at5_")) {
    return { pitch_mm: 5.0, core: "steel" };
  }
  // at3_* and htd3m_*
  return { pitch_mm: 3.0, core: "steel" };
}

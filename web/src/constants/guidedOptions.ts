import type {
  BedMountType,
  BeltRoutingType,
  BenchSurfaceType,
  BracketMaterialType,
  CornerJointType,
  ExtrusionFillingType,
  FrameBallastLocationType,
  FrameFeetType,
  IdlerAxialPreloadType,
  InputShaperType,
  PanelSpacerMode,
  RailBlockType,
  RailPreloadType,
  RailQualityType,
  StepperCatalogItem,
  SuspensionLineType,
  ToolheadConstructionType,
  UmbilicalType,
  XRailMountType,
  YRailMountType,
  ZLeadscrewType,
  ZProbeType,
  ZRailProfileType,
} from "../types";

export interface GuidedFrameSizePreset {
  id: string;
  label: string;
  frame: [number, number, number];
  build: [number, number, number];
  bed: [number, number];
}

export const GUIDED_V24_SIZE_PRESETS: GuidedFrameSizePreset[] = [
  { id: "250", label: "250 mm", frame: [410, 410, 430], build: [250, 250, 250], bed: [250, 250] },
  { id: "300", label: "300 mm", frame: [460, 460, 480], build: [300, 300, 300], bed: [300, 300] },
  { id: "350", label: "350 mm", frame: [510, 510, 530], build: [350, 350, 350], bed: [350, 350] },
  { id: "400", label: "400 mm", frame: [560, 560, 580], build: [400, 400, 400], bed: [400, 400] },
];

export const GUIDED_TRIDENT_SIZE_PRESETS: GuidedFrameSizePreset[] = [
  { id: "120", label: "Zero 120", frame: [230, 230, 300], build: [120, 120, 120], bed: [120, 120] },
  { id: "250", label: "250 mm", frame: [410, 410, 500], build: [250, 250, 250], bed: [250, 250] },
  { id: "300", label: "300 mm", frame: [460, 460, 500], build: [300, 300, 250], bed: [300, 300] },
  { id: "350", label: "350 mm", frame: [510, 510, 500], build: [350, 350, 250], bed: [350, 350] },
  { id: "400", label: "400 mm", frame: [560, 560, 550], build: [400, 400, 300], bed: [400, 400] },
];

export const GUIDED_BEDSLINGER_SIZE_PRESETS: GuidedFrameSizePreset[] = [
  { id: "250", label: "250 mm", frame: [400, 420, 460], build: [250, 250, 260], bed: [250, 250] },
  { id: "300", label: "300 mm", frame: [450, 470, 500], build: [300, 300, 300], bed: [300, 300] },
  { id: "350", label: "350 mm", frame: [500, 520, 550], build: [350, 350, 350], bed: [350, 350] },
  { id: "400", label: "400 mm", frame: [550, 570, 600], build: [400, 400, 400], bed: [400, 400] },
];

export const GUIDED_FRAME_MATERIALS: Array<{ id: string; label: string }> = [
  { id: "aluminum_6063_t5", label: "Aluminum 6063-T5 (Standard Extrusion)" },
  { id: "aluminum_6061_t6", label: "Aluminum 6061-T6" },
  { id: "aluminum_7075_t6", label: "Aluminum 7075-T6" },
  { id: "steel_4140", label: "4140 Alloy Steel" },
  { id: "stainless_304", label: "304 Stainless Steel" },
  { id: "titanium_grade5", label: "Titanium Grade 5" },
];

export const GUIDED_CORNER_JOINTS: Array<{ id: CornerJointType; label: string }> = [
  { id: "blind_joint", label: "Blind Joint (T-Slot, Standard Voron)" },
  { id: "l_bracket", label: "L-Bracket (Die-Cast Corner)" },
  { id: "gusset_plate", label: "Gusset Plate" },
  { id: "corner_cube", label: "3-Way Corner Cube" },
  { id: "rigid", label: "Welded / Ideal Rigid" },
];

export const GUIDED_PANEL_MATERIALS: Array<{ id: string; label: string }> = [
  { id: "acrylic_pmma", label: "Acrylic (PMMA)" },
  { id: "polycarbonate", label: "Polycarbonate (PC)" },
  { id: "acm_dibond", label: "ACM / Dibond" },
  { id: "aluminum_5052_sheet", label: "Aluminum 5052 Sheet" },
  { id: "carbon_fiber_plate", label: "Carbon Fiber 3K Plate" },
];

export const GUIDED_PANEL_SPACER_MODES: Array<{ id: PanelSpacerMode; label: string }> = [
  { id: "none", label: "Flush (Direct to Extrusion)" },
  { id: "soft_gasket", label: "Soft Foam Gasket Strip" },
  { id: "continuous_strip", label: "Stiff Continuous Strip" },
  { id: "bolt_standoffs", label: "Bolt Standoffs / Washers" },
];

export const GUIDED_GASKET_MATERIALS: Array<{ id: string; label: string; maxCompPct: number }> = [
  { id: "epdm_foam_gasket", label: "Closed-Cell EPDM Foam", maxCompPct: 65 },
  { id: "pu_foam_gasket", label: "PU Foam Tape", maxCompPct: 75 },
  { id: "silicone_gasket", label: "Solid Silicone (60A)", maxCompPct: 35 },
  { id: "rubberized_cork_gasket", label: "Rubberized Cork", maxCompPct: 40 },
];

export const GUIDED_RIGID_SPACER_MATERIALS: Array<{ id: string; label: string }> = [
  { id: "aluminum_6061_t6", label: "Aluminum 6061-T6" },
  { id: "g10_fr4", label: "G10 / FR4 Fiberglass" },
  { id: "sheet_metal_steel", label: "Steel" },
  { id: "brass_c360", label: "Brass C360" },
  { id: "acetal_pom", label: "Acetal / Delrin (POM)" },
  { id: "abs_printed", label: "Printed ABS / ASA" },
  { id: "pa12_cf_printed", label: "Printed PA12-CF15" },
];

export const GUIDED_EXTRUSION_FILLINGS: Array<{ id: ExtrusionFillingType; label: string }> = [
  { id: "none", label: "Hollow (Unfilled)" },
  { id: "pu_foam", label: "Expanding PU Acoustic Foam" },
  { id: "silica_sand", label: "Kiln-Dried Silica Sand" },
  { id: "lead_shot", label: "Fine Lead Shot (#8–#9)" },
  { id: "epoxy_granite", label: "Epoxy Granite (Bonded)" },
  { id: "uhpc_grout", label: "UHPC / CSA Grout (Bonded)" },
];

export const GUIDED_BALLAST_LOCATIONS: Array<{ id: FrameBallastLocationType; label: string }> = [
  { id: "base", label: "Base (Bottom Corners)" },
  { id: "top", label: "Top (Top Corners)" },
  { id: "distributed", label: "Distributed (All Corners)" },
];

export const GUIDED_FEET_OPTIONS: Array<{ id: FrameFeetType; label: string }> = [
  { id: "rubber_feet", label: "Rubber / TPU Feet (Stock)" },
  { id: "rigid_bolted", label: "Rigid / Bolted to Bench" },
  { id: "hula_feet", label: "HULA Omnidirectional Feet (F8-22M + TPU)" },
  { id: "sorbothane_50d", label: "Sorbothane 50D Hemispheres (High-Loss)" },
  { id: "anti_vib_pads", label: "Soft Anti-Vibration Pads (Generic)" },
  { id: "paver_on_foam", label: "Concrete Paver on Foam (18 kg)" },
  { id: "suspended_lines", label: "Suspended From Overhead Lines" },
];

export const GUIDED_BENCH_SURFACES: Array<{ id: BenchSurfaceType; label: string }> = [
  { id: "rigid", label: "Idealized Rigid Ground" },
  { id: "concrete_granite", label: "Concrete Floor / Granite Slab" },
  { id: "heavy_workbench", label: "Heavy Shop Workbench (Timber / Steel)" },
  { id: "wood_desk", label: "Standard Wood Desk (IKEA Karlby / Office)" },
  { id: "light_table", label: "Lightweight Hollow Table (IKEA Lack / Folding)" },
];

export const GUIDED_SUSPENSION_LINES: Array<{ id: SuspensionLineType; label: string }> = [
  { id: "paracord_550", label: "550 Paracord (Nylon, 4 mm)" },
  { id: "uhmwpe_braid_200lb", label: "UHMWPE / Dyneema Braid (200 lb)" },
  { id: "nylon_mono_100lb", label: "Nylon Monofilament (100 lb)" },
  { id: "steel_cable_1_5mm", label: "Stainless Wire Rope (1.5 mm)" },
  { id: "bungee_cord_6mm", label: "Bungee Shock Cord (6 mm)" },
];

export const GUIDED_MOUNT_MATERIALS: Array<{ id: BracketMaterialType; label: string }> = [
  { id: "abs_printed", label: "Printed ABS / ASA" },
  { id: "abs_gf_printed", label: "Printed ABS-GF25" },
  { id: "pet_cf_printed", label: "Printed PET-CF15" },
  { id: "pa12_cf_printed", label: "Printed PA12-CF" },
  { id: "pc_pbt_gf_printed", label: "Printed PC-PBT-GF" },
  { id: "ppa_cf_printed", label: "Printed PPA-CF" },
  { id: "pps_cf_printed", label: "Printed PPS-CF" },
  { id: "slm_aluminum", label: "SLM Aluminum AlSi10Mg" },
  { id: "slm_ti6al4v", label: "SLM Titanium Ti-6Al-4V" },
  { id: "aluminum_5052_sheet", label: "Laser-Cut Al 5052 Sheet" },
  { id: "sheet_metal_steel", label: "Sheet Metal Steel" },
  { id: "aluminum_6061_t6", label: "CNC Aluminum 6061" },
  { id: "aluminum_7075_t6", label: "CNC Aluminum 7075" },
];

export const GUIDED_X_BEAM_MATERIALS: Array<{ id: string; label: string }> = [
  { id: "aluminum_6063_t5", label: "Aluminum 6063-T5" },
  { id: "aluminum_6061_t6", label: "Aluminum 6061-T6" },
  { id: "aluminum_7075_t6", label: "Aluminum 7075-T6" },
  { id: "carbon_fiber_3k_twill", label: "Carbon Fiber 3K Twill" },
  { id: "carbon_fiber_tube", label: "Carbon Fiber Tube (Standard)" },
  { id: "carbon_fiber_high_tg", label: "Carbon Fiber High-Tg" },
  { id: "carbon_fiber_torsional_45", label: "Carbon Fiber ±45° Torsional" },
  { id: "carbon_fiber_m40j_hm", label: "Carbon Fiber M40J High-Modulus" },
  { id: "titanium_grade5", label: "Titanium Grade 5" },
  { id: "steel_4140", label: "4140 Steel" },
];

export const GUIDED_X_RAIL_MOUNTS: Array<{ id: XRailMountType; label: string }> = [
  { id: "front", label: "Front Face (-Y, Voron Standard)" },
  { id: "top", label: "Top Face (+Z)" },
  { id: "bottom", label: "Bottom Face (-Z, Under-Slung)" },
  { id: "dual_top_bottom", label: "Dual Top + Bottom (±Z)" },
];

export const GUIDED_Y_RAIL_MOUNTS: Array<{ id: YRailMountType; label: string }> = [
  { id: "top", label: "Top Face (+Z)" },
  { id: "inner", label: "Inner Side (±X, Monolith/VzBot)" },
  { id: "bottom", label: "Bottom Face (-Z)" },
];

export const GUIDED_RAIL_QUALITIES: Array<{ id: RailQualityType; label: string }> = [
  { id: "budget_generic", label: "Budget / Generic Clone" },
  { id: "midgrade_matched", label: "Matched 3D-Printer Grade (LDO / HoneyBadger)" },
  { id: "hiwin_genuine", label: "Genuine HIWIN / PMI" },
  { id: "precision_thk_nsk", label: "Precision Ground (THK / NSK Grade P)" },
];

export const GUIDED_RAIL_PRELOADS: Array<{ id: RailPreloadType; label: string }> = [
  { id: "ZF", label: "ZF (Clearance)" },
  { id: "Z0", label: "Z0 (Very Light)" },
  { id: "Z1", label: "Z1 (Light Preload)" },
  { id: "ZA", label: "ZA (Medium Preload)" },
  { id: "ZB", label: "ZB (Heavy Preload)" },
];

export const GUIDED_RAIL_BLOCKS: Array<{ id: RailBlockType; label: string }> = [
  { id: "H", label: "H (Long Block)" },
  { id: "C", label: "C (Short Compact Block)" },
];

export const GUIDED_BELT_ROUTINGS: Array<{ id: BeltRoutingType; label: string }> = [
  { id: "stock_corexy", label: "Stock CoreXY Path" },
  { id: "monolith_short", label: "Monolith Short-Span Path" },
];

export const GUIDED_IDLER_PRELOADS: Array<{ id: IdlerAxialPreloadType; label: string }> = [
  { id: "auto", label: "Auto (Match Gantry Kit)" },
  { id: "none", label: "Standard (No Disc Spring)" },
  { id: "disc_spring_m5", label: "M5 Belleville Disc Spring Preload" },
];

export const GUIDED_SHAPERS: Array<{ id: InputShaperType; label: string }> = [
  { id: "auto", label: "Auto (Recommended)" },
  { id: "zv", label: "ZV" },
  { id: "mzv", label: "MZV" },
  { id: "ei", label: "EI" },
  { id: "2hump_ei", label: "2HUMP_EI" },
  { id: "3hump_ei", label: "3HUMP_EI" },
  { id: "none", label: "None (Off)" },
];

/** Exclude experimental FOC / Ouroboros / 3-phase servo motors from Guided Mode pickers and recommendations. */
export function isExperimentalGuidedMotor(motor: StepperCatalogItem): boolean {
  if (motor.has_encoder || motor.motor_phases === 3) return true;
  return /\b(foc|ouroboros|servo)\b/i.test(`${motor.preset_id} ${motor.name}`);
}

export const GUIDED_TOOLHEAD_CONSTRUCTIONS: Array<{ id: ToolheadConstructionType; label: string }> = [
  { id: "multi_piece_clamshell", label: "Multi-Piece Clamshell (StealthBurner)" },
  { id: "compact_cage", label: "Compact Open-Cage (XOL / A4T / Dragon Burner)" },
  { id: "plate_sandwich_cf", label: "Plate Sandwich + Standoffs (VzBot / EVA)" },
  { id: "extruder_as_chassis", label: "Integrated Extruder-as-Chassis" },
  { id: "cnc_monoblock", label: "CNC / SLM Monoblock Chassis" },
  { id: "cantilever_bowden", label: "Minimalist Bowden Mount" },
];

export const GUIDED_Z_PROBES: Array<{ id: ZProbeType; label: string; hint: string }> = [
  { id: "beacon_revh", label: "Beacon RevH (Static Eddy)", hint: "Zero carriage play; onboard accelerometer." },
  { id: "beacon_low_profile", label: "Beacon Low-Profile (Static Eddy)", hint: "Compact static eddy probe." },
  { id: "cartographer_v3", label: "Cartographer v3 (Static Eddy)", hint: "Zero carriage play; onboard ADXL345." },
  { id: "cartographer_flat", label: "Cartographer Flat Pack", hint: "Low-clearance static eddy probe." },
  { id: "static_eddy", label: "Generic Static Eddy / No Moving Carriage", hint: "Rigid fixed carriage with no Tap slide." },
  { id: "klicky_inductive", label: "Klicky / Inductive Probe", hint: "Rigid fixed carriage; dockable or inductive probe." },
  { id: "cnc_tap", label: "CNC Voron Tap (Nozzle Probe)", hint: "Sliding CNC Tap carriage adds moderate pitch compliance." },
  { id: "printed_tap", label: "Printed Voron Tap (Nozzle Probe)", hint: "Printed Tap carriage reduces toolhead stiffness & shifts CoG." },
];

export const GUIDED_UMBILICAL_TYPES: Array<{ id: UmbilicalType; label: string }> = [
  { id: "standard", label: "Standard Drag Chain / Loom" },
  { id: "can_umbilical", label: "CAN-Bus Umbilical" },
  { id: "usb_umbilical", label: "USB Umbilical" },
  { id: "cpap_15mm", label: "15 mm CPAP + Umbilical" },
  { id: "cpap_18mm", label: "18–19 mm CPAP + Umbilical" },
  { id: "water_cooled", label: "Water-Cooled Silicone Lines + CAN" },
  { id: "none", label: "Minimal / Unmodeled" },
];

export const GUIDED_NOZZLE_MATERIALS: Array<{ id: string; label: string }> = [
  { id: "brass_c360", label: "Brass (C360)" },
  { id: "copper_c110", label: "Plated Copper (C110)" },
  { id: "obxidian_copper_steel", label: "ObXidian (Cu-Core Steel)" },
  { id: "tungsten_carbide", label: "Tungsten Carbide (WC-Co)" },
  { id: "hardened_steel", label: "Hardened Steel" },
  { id: "stainless_304", label: "Stainless Steel (304)" },
  { id: "titanium_grade5", label: "Titanium Gr.5" },
];

export const GUIDED_BED_PLATE_MATERIALS: Array<{ id: string; label: string }> = [
  { id: "mic6_aluminum", label: "MIC-6 Cast Aluminum" },
  { id: "atp5_aluminum", label: "ATP-5 Cast Aluminum" },
  { id: "aluminum_6061_t6", label: "Aluminum 6061-T6" },
  { id: "aluminum_7075_t6", label: "Aluminum 7075-T6" },
  { id: "carbon_fiber_plate", label: "Carbon Fiber 3K Plate" },
  { id: "steel_4140", label: "4140 Alloy Steel" },
];

export const GUIDED_BED_MOUNTS: Array<{
  id: BedMountType;
  label: string;
  tapRated: boolean;
  tacoNote: string;
}> = [
  { id: "whopping_pochard_kinematic", label: "Whopping Pochard Leaf-Spring Kinematic", tapRated: true, tacoNote: "Zero thermal taco · Tap-rated" },
  { id: "captive_belleville_kinematic", label: "Captive Belleville 3-Pt Kinematic", tapRated: true, tacoNote: "Zero thermal taco · Ultra-stiff Tap-rated" },
  { id: "dual_leaf_ti_kinematic", label: "Dual-Leaf Ti Kinematic", tapRated: true, tacoNote: "Zero thermal taco · Tap-rated" },
  { id: "craz_kinematic_ge5c", label: "Monolith Cra-Z 2+2+2 GE5C", tapRated: true, tacoNote: "Zero thermal taco · Tap-rated" },
  { id: "spherical_3pt_ratrig", label: "RatRig 3-Pt Spherical Pivot Kinematic", tapRated: true, tacoNote: "Near-zero thermal taco · Tap-rated" },
  { id: "cnc_kelvin_magnetic", label: "CNC Magnetic Kelvin Kinematic", tapRated: false, tacoNote: "Zero thermal taco · Not Tap-rated" },
  { id: "kinematic_3pt", label: "3-Pt Maxwell Kinematic", tapRated: false, tacoNote: "Zero thermal taco · Not Tap-rated" },
  { id: "trident_3pt_standoffs", label: "Trident 3-Pt Bakelite Standoffs", tapRated: true, tacoNote: "Slotted thermal relief · Tap-rated" },
  { id: "floating_4pt", label: "4-Pt Floating (1 Fixed + 3 Slotted)", tapRated: true, tacoNote: "Slotted thermal relief · Tap-rated" },
  { id: "rigid_4pt", label: "4-Pt Rigid Hard Spacers", tapRated: true, tacoNote: "High thermal taco risk above 80°C" },
  { id: "silicone_4pt", label: "4-Pt Silicone Spacers", tapRated: false, tacoNote: "Compliant thermal relief · Not Tap-rated" },
  { id: "silicone_4pt_clamped", label: "4-Pt Clamped Silicone (VzBot)", tapRated: false, tacoNote: "Torqued through-bolt silicone" },
  { id: "springs_3pt", label: "3-Pt Bed Springs (Voron V0)", tapRated: false, tacoNote: "Compliant springs" },
  { id: "springs_4pt", label: "4-Pt Bed Springs (Yellow)", tapRated: false, tacoNote: "Soft leveling springs" },
];

export const GUIDED_Z_RAIL_PROFILES: Array<{ id: ZRailProfileType; label: string }> = [
  { id: "mgn12_rail", label: "MGN12H Linear Rail" },
  { id: "mgn9_rail", label: "MGN9H Linear Rail" },
  { id: "mgn7_rail", label: "MGN7H Linear Rail" },
  { id: "steel_rod_12mm", label: "12 mm Smooth Steel Rods" },
  { id: "steel_rod_10mm", label: "10 mm Smooth Steel Rods" },
  { id: "steel_rod_8mm", label: "8 mm Smooth Steel Rods" },
  { id: "none", label: "None (Leadscrew Guided)" },
];

export const GUIDED_Z_DRIVE_MECHANISMS: Array<{
  id: ZLeadscrewType;
  label: string;
  kind: "auto" | "screw" | "belt";
}> = [
  { id: "auto", label: "Auto (Match Z Architecture)", kind: "auto" },
  { id: "tr8x4_pom", label: "TR8×4 Leadscrew + POM Nut", kind: "screw" },
  { id: "tr8x4_wobblex", label: "TR8×4 + WobbleX Decoupler", kind: "screw" },
  { id: "tr8x8_pom", label: "TR8×8 Leadscrew + POM Nut", kind: "screw" },
  { id: "tr8x8_brass", label: "TR8×8 + Brass Nut", kind: "screw" },
  { id: "sfu1204_bk10", label: "SFU1204 C7 Ballscrew + BK10", kind: "screw" },
  { id: "sfu1204_wobblex", label: "SFU1204 Ballscrew + WobbleX", kind: "screw" },
  { id: "sfu1605_fk12", label: "SFU1605 Heavy Ballscrew", kind: "screw" },
  { id: "gt2_6mm_z_belt", label: "GT2 6 mm Z-Belt", kind: "belt" },
  { id: "gt2_9mm_z_belt", label: "GT2 9 mm Z-Belt", kind: "belt" },
  { id: "gt2_9mm_planetary_z", label: "9 mm Belted-Z (5:1 Planetary)", kind: "belt" },
  { id: "gt2_9mm_worm_z", label: "9 mm Belted-Z (20:1 Self-Locking Worm)", kind: "belt" },
  { id: "kevinakasam_belted_z", label: "KevinAkaSam Belted-Z (80:16)", kind: "belt" },
];

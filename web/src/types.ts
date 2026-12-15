export interface MaterialItem {
  id: string;
  name: string;
  youngs_modulus_pa: number;
  density_kg_m3: number;
  yield_strength_pa: number;
  color_hex: string;
  is_slm_metal?: boolean;
  e3_ratio?: number;
  z_strength_ratio?: number;
  bolted_joint_stiffness_factor?: number;
  surface_roughness_ra_um?: number | null;
  porosity_pct?: number;
}

export interface ProfileItem {
  id: string;
  name: string;
  shape: string;
  width_m: number;
  height_m: number;
  model_status?: ModelStatus;
  model_status_label?: string;
  wip_notes?: string;
  experimental?: boolean;
}

export type ModelStatus = "complete" | "wip_specific" | "generic_standin";

export interface PresetItem {
  id: string;
  name: string;
  short_name?: string;
  architecture: PrinterSpecData["architecture"];
  build_volume_mm?: [number, number, number];
  base_kit?: "siboor" | "ldo" | "diy" | "generic" | string;
  category?: ModelStatus | string;
  category_label?: string;
  model_status?: ModelStatus;
  model_status_label?: string;
  wip_notes?: string;
  hardware_kit?: string;
  summary?: string;
  highlights?: string[];
  description: string;
}

export interface FilamentItem {
  id: string;
  name: string;
  print_temp_c: number;
  bed_temp_c: number;
  glass_transition_c: number;
}

export interface PartPresetItem {
  id: string;
  name: string;
}

export interface StepperCatalogItem {
  preset_id: string;
  name: string;
  holding_torque_nm: number;
  rated_current_a: number;
  torque_saturation_current_a?: number | null;
  run_current_a: number;
  phase_resistance_ohm: number;
  inductance_mh: number;
  rotor_inertia_kg_m2: number;
  motor_mass_g: number;
  steps_per_rev: number;
  pole_pairs_override?: number | null;
  motor_phases?: 2 | 3;
  default_supply_voltage_v?: number | null;
  nema_size?: number;
  body_length_mm?: number;
  insulation_class?: "B" | "F" | "H";
  has_encoder?: boolean;
  unit_cost_usd?: number;
}

export type ExtrusionFillingType =
  | "none"
  | "pu_foam"
  | "silica_sand"
  | "lead_shot"
  | "epoxy_granite"
  | "uhpc_grout";

export type BracketMaterialType =
  | "abs_printed"
  | "abs_gf_printed"
  | "pet_cf_printed"
  | "pa12_cf_printed"
  | "pc_pbt_gf_printed"
  | "ppa_cf_printed"
  | "pps_cf_printed"
  | "slm_aluminum"
  | "slm_ti6al4v"
  | "slm_maraging_steel"
  | "slm_316l_steel"
  | "slm_17_4ph_steel"
  | "sheet_metal_steel"
  | "aluminum_5052_sheet"
  | "aluminum_6061_t6"
  | "aluminum_7075_t6";

export type GantryHardwareKitType =
  | "auto"
  | "voron_stock_printed"
  | "ldo_voron_kit"
  | "siboor_cnc_awd"
  | "siboor_cnc_2wd"
  | "monolith_ldo_cnc_awd"
  | "monolith_ldo_cnc_2wd"
  | "monolith_printed_awd"
  | "monolith_printed_2wd"
  | "monolith_sheet_awd"
  | "monolith_sheet_2wd"
  | "vzbot_330_awd"
  | "vzbot_330_2wd"
  | "procedural";

export type GantryXYJointType =
  | "kit"
  | "dderg_milled_mgn9h_ti"
  | "dderg_milled_mgn9h_ldo_shaft"
  | "slm_ti_organic_mgn9h"
  | "apex_f1_al_mono_mgn9h"
  | "apex_f1_ti_mono_mgn9h"
  | "apex_f1_al_split_mgn9h"
  | "apex_f1_ti_split_mgn9h"
  | "apex_f1_unibody_simp_al_mgn9h"
  | "apex_f1_unibody_gen_al_mgn9h";

export interface GantryXYJointSettings {
  y_rail_profile?: string;
  rail_block_type?: RailBlockType;
  carriage_mass_g?: number;
  x_beam_profile?: string;
  x_beam_material?: string;
}

/** Aftermarket XY-joints that replace a gantry kit's own (masses per pair). */
export interface GantryXYJointItem {
  id: GantryXYJointType | string;
  name: string;
  short_name: string;
  description?: string;
  compatible_kits: string[];
  joint_mass_g?: number;
  y_carriage_block_mass_g?: number;
  pair_mass_g?: number;
  x_beam_fastener_mass_g?: number;
  dressed_pair_mass_g?: number;
  mass_saving_vs_kit_mgn9h_pair_g?: number;
  settings?: GantryXYJointSettings | null;
  stiffness_model?: string;
  verification?: string;
  printdb_id?: string | null;
  source?: string;
  notes?: string;
  experimental?: boolean;
  experimental_note?: string;
}

export interface GantryHardwareKitSettings {
  drive_mode?: "2wd" | "awd";
  belt_routing?: BeltRoutingType;
  bracket_material?: BracketMaterialType;
  double_shear_pulleys?: boolean;
  x_rail_profile?: string;
  y_rail_profile?: string;
  x_rail_mount?: XRailMountType;
  y_rail_mount?: YRailMountType;
  rail_block_type?: RailBlockType;
  belt_type?: BeltType;
  belt_pretension_n?: number;
  carriage_mass_g?: number;
  idler_axial_preload?: IdlerAxialPreloadType;
  z_joint_material_flying?: ZJointMaterialType;
  sibling_2wd_kit?: GantryHardwareKitType;
  sibling_awd_kit?: GantryHardwareKitType;
}

export interface GantryHardwareKitItem {
  id: GantryHardwareKitType | string;
  name: string;
  short_name: string;
  description?: string;
  default_bracket_material?: string;
  drive_mode?: string;
  kit_settings?: GantryHardwareKitSettings | null;
  model_status?: ModelStatus;
  model_status_label?: string;
  wip_notes?: string;
}

export interface CadGantryStationAsset {
  asset_id: string;
  visual_glb_url: string;
  mass_g?: number;
  stiffness_n_per_mm?: number | null;
  port0_mm?: [number, number, number];
  port1_mm?: [number, number, number];
}

export type ChamberHeaterType = "none" | "monolith_100w_ptc" | "qidi_plus4_400w_ptc" | "monolith_500w_ptc";

export type CpapBlowerType = "none" | "ws7040_24v" | "wm9290_24v" | "wm7575_220vac";

export type StepperThermalGasketType = "none" | "ptfe_2mm";

export type IdlerAxialPreloadType = "auto" | "none" | "disc_spring_m5";

export type ZJointType = "single" | "double";

export type ZJointMaterialType = "printed" | "hybrid" | "slm" | "milled";

export type MotorMountProtrusionType = "full_travel" | "no_protrusion";

export type MotorShaftLayoutType = "long_shaft" | "standard_shaft";

export type ToolheadMountMaterial = BracketMaterialType;

export type ToolheadConstructionType =
  | "multi_piece_clamshell"
  | "compact_cage"
  | "plate_sandwich_cf"
  | "extruder_as_chassis"
  | "cnc_monoblock"
  | "cantilever_bowden";

export type XRailMountType = "front" | "top" | "bottom" | "dual_top_bottom";

export type YRailMountType = "top" | "inner" | "bottom";

export type CornerJointType =
  | "rigid"
  | "l_bracket"
  | "blind_joint"
  | "gusset_plate"
  | "corner_cube";

export type RailPreloadType = "ZF" | "Z0" | "Z1" | "ZA" | "ZB";

export type RailQualityType =
  | "budget_generic"
  | "midgrade_matched"
  | "hiwin_genuine"
  | "precision_thk_nsk";

export type RailBlockType = "C" | "H";

export type RailBackerMaterialType = "none" | "steel_4140" | "titanium_grade5";

export type CFRailMountingType = "auto" | "single_wall_bare" | "two_wall_clamped_inserts" | "metal_inserts";

export type BearingClearanceClass = "C2" | "CN" | "C3";

export type BedMountType =
  | "kinematic_3pt"
  | "cnc_kelvin_magnetic"
  | "captive_belleville_kinematic"
  | "dual_leaf_ti_kinematic"
  | "spherical_3pt_ratrig"
  | "craz_kinematic_ge5c"
  | "trident_3pt_standoffs"
  | "whopping_pochard_kinematic"
  | "rigid_4pt"
  | "floating_4pt"
  | "silicone_4pt"
  | "silicone_4pt_clamped"
  | "springs_3pt"
  | "springs_4pt";

export type FrameFeetType =
  | "rigid_bolted"
  | "rubber_feet"
  | "anti_vib_pads"
  | "hula_feet"
  | "sorbothane_50d"
  | "paver_on_foam"
  | "suspended_lines";

export type BenchSurfaceType =
  | "rigid"
  | "concrete_granite"
  | "heavy_workbench"
  | "wood_desk"
  | "light_table";

export interface BenchSurfaceCatalogItem {
  id: BenchSurfaceType;
  name: string;
  short_name: string;
  k_axial_n_per_mm: number;
  k_lateral_n_per_mm: number;
  effective_mass_kg: number;
  loss_factor: number;
  radiation_gain_db: number;
  notes?: string;
}

export type SuspensionLineType =
  | "paracord_550"
  | "uhmwpe_braid_200lb"
  | "nylon_mono_100lb"
  | "steel_cable_1_5mm"
  | "bungee_cord_6mm";

export type FrameBallastLocationType = "base" | "top" | "distributed";

export interface SuspensionLineCatalogItem {
  id: SuspensionLineType | string;
  name: string;
  short_name: string;
  stiffness_ea_n: number;
  break_strength_n: number;
  design_factor: number;
  loss_factor: number;
  notes?: string;
}

export interface MountRigidBodyMode {
  frequency_hz: number;
  kind: string;
  source?: "feet" | "bench" | "coupled" | string;
  label: string;
  mount_strain_share_pct: number;
  damping_ratio?: number;
  in_shaper_band: boolean;
  adxl_peak_ratio_x: number;
  adxl_peak_ratio_y: number;
}

export interface MountStabilityMargins {
  per_foot_load_n: number;
  load_min_n: number | null;
  load_max_n: number | null;
  load_window_status: "optimal" | "underloaded" | "overloaded" | "unbounded" | string;
  preload_stiffness_scale: number;
  preload_loss_scale: number;
  foot_temp_c: number;
  eval_accel_mm_s2: number;
  peak_inertial_force_n: number;
  peak_foot_shear_n: number;
  static_friction_limit_n: number | null;
  slip_safety_factor: number | null;
  walking_risk: boolean;
  peak_recoil_stroke_mm: number;
  max_lateral_stroke_mm: number | null;
  stroke_limit_risk: boolean;
  tipping_safety_factor: number | null;
  tipping_risk: boolean;
}

export interface MountAxisDynamics {
  moving_mass_kg: number;
  reduced_moving_mass_kg: number;
  frame_recoil_ratio: number;
  frame_recoil_um_per_mm: number;
  recoil_freq_gain_pct: number;
  retained_mount_compliance_um_per_n: number;
  coupled_damping_delta?: number;
  mount_energy_share_pct?: number;
}

export interface MountingDynamics {
  feet_type: FrameFeetType;
  bench_surface?: BenchSurfaceType;
  bench_surface_name?: string;
  mount_damping_ratio: number;
  mount_loss_factor?: number;
  isolator_loss_factor_at_drive_hz?: number;
  force_transmissibility_x?: number;
  force_transmissibility_y?: number;
  band_transmissibility_rms?: number;
  structure_borne_isolation_db?: number;
  estimated_table_noise_delta_db?: number;
  total_mass_kg: number;
  ballast_mass_kg: number;
  ballast_location: FrameBallastLocationType;
  rigid_body_modes: MountRigidBodyMode[];
  lowest_sway_hz: number | null;
  stability?: MountStabilityMargins;
  x: MountAxisDynamics;
  y: MountAxisDynamics;
  notes: string[];
  suspension?: {
    line: string;
    line_length_mm: number;
    line_count: number;
    line_tension_n: number;
    line_break_strength_n: number;
    safety_factor: number;
    design_factor: number;
    static_stretch_mm: number;
    pendulum_hz_analytic: number;
    swing_resonant_line_length_mm: number;
  };
}

export interface BeltDynamics {
  installed_pretension_n: number;
  operating_pretension_n: number;
  thermal_tension_delta_n: number;
  pretension_set_temp_c: number | null;
  pluck_hz_150mm_installed: number;
  pluck_hz_150mm_operating: number;
  tension_mismatch_pct: number;
  coupling_kappa: number;
  tension_a_n?: number;
  tension_b_n?: number;
  pluck_hz_150mm_a?: number;
  pluck_hz_150mm_b?: number;
  effective_coupling?: number;
  coupled_x_hz?: number;
  coupled_y_hz?: number;
  cross_peak_in_x?: number;
  cross_peak_in_y?: number;
}

export type TopBraceType =
  | "none"
  | "cnc_halo_ring"
  | "bent_al_top_rim"
  | "rear_v_and_front_corners"
  | "corner_45_bars";

export type FrontBraceType =
  | "none"
  | "cnc_portal_frame"
  | "header_and_skirt"
  | "bent_al_standoff_portal"
  | "corner_45_bars";

export interface BraceCatalogItem {
  id: string;
  label: string;
  short_label: string;
  kind: string;
  thickness_mm: number;
  description: string;
  cost_usd: number;
}

export type ZProbeType =
  | "static_eddy"
  | "cartographer_v3"
  | "cartographer_flat"
  | "cartographer_low_profile"
  | "beacon_revh"
  | "beacon_low_profile"
  | "klicky_inductive"
  | "cnc_tap"
  | "printed_tap";

export type AccelerometerSourceType =
  | "auto"
  | "toolhead_board"
  | "probe_carto"
  | "probe_beacon"
  | "nozzle"
  | "x_carriage"
  | "bed";

export type BeltRoutingType = "stock_corexy" | "monolith_short";

export type BeltType =
  | "gt2_6mm"
  | "gt2_9mm"
  | "gt3_9mm"
  | "gt2_10mm"
  | "gt3_10mm"
  | "gt2_12mm"
  | "gt2_15mm"
  | "gt2_dual_9mm"
  | "3gt_9mm"
  | "3gt_12mm"
  | "3gt_15mm"
  | "at3_10mm"
  | "at3_16mm"
  | "at3_gen3_16mm"
  | "htd3m_15mm"
  | "at5_16mm"
  | "steel_band_10mm"
  | "steel_band_12mm"
  | "capstan_ss_7x19_0_8mm"
  | "capstan_ss_7x19_1_2mm"
  | "capstan_tungsten_0_6mm"
  | "capstan_tungsten_0_9mm"
  | "capstan_tungsten_1_2mm"
  | "capstan_dyneema_sk99_1_0mm"
  | "capstan_dyneema_dm20_1_2mm"
  | "capstan_vectran_1_0mm";

export type BeltCoreType = "fiberglass" | "steel" | "aramid" | "tungsten" | "uhmwpe" | "vectran";
export type CapstanTerminationType = "clamped_pinned" | "friction_wrap";
export type CapstanDrumMaterialType = "aluminum_7075" | "aluminum_6061" | "steel_4140" | "pet_cf_printed";
export type CapstanGrooveStyleType = "helical_grooved" | "smooth_crowned" | "v_groove";

export interface CapstanDriveSpecData {
  drum_diameter_mm?: number | null;
  termination?: CapstanTerminationType;
  wrap_turns?: number;
  drum_material?: CapstanDrumMaterialType;
  groove_style?: CapstanGrooveStyleType;
  drum_friction_coeff?: number | null;
  lead_distance_mm?: number | null;
  translating_drum?: boolean;
  reducer_enabled?: boolean;
  input_pinion_diameter_mm?: number;
  output_drum_diameter_mm?: number;
  stage1_cable_type?: BeltType;
  stage1_pretension_n?: number;
  stage1_center_distance_mm?: number;
  stage1_wrap_turns?: number;
  stage1_dual_cable?: boolean;
  stage1_efficiency?: number | null;
}

export type BeltValidationTier = "proven" | "experimental" | "theoretical";

export interface BeltCatalogItem {
  id: BeltType;
  label: string;
  profile_family: string;
  pitch_mm: number;
  width_mm: number;
  hardware_width_mm: number;
  default_core: BeltCoreType;
  body_material: "epdm" | "tpu" | "steel_band" | "wire_rope" | "fiber_braid";
  ea_default_core_n: number;
  linear_mass_kg_m: number;
  max_working_tension_n: number;
  tooth_shear_k_n_per_m_mm: number;
  min_pulley_teeth: number;
  min_back_idler_mm: number;
  max_temp_c: number;
  cost_usd_per_m: number;
  validation_tier: BeltValidationTier;
  theoretical_summary: string;
  practical_issues: string[];
}

export type ZRailProfileType =
  | "mgn12_rail"
  | "mgn9_rail"
  | "mgn7_rail"
  | "steel_rod_8mm"
  | "steel_rod_10mm"
  | "steel_rod_12mm"
  | "none";

export type ZLeadscrewType =
  | "auto"
  | "tr8x4_pom"
  | "tr8x4_wobblex"
  | "tr8x8_pom"
  | "tr8x8_brass"
  | "sfu1204_bk10"
  | "sfu1204_wobblex"
  | "sfu1605_fk12"
  | "gt2_6mm_z_belt"
  | "gt2_9mm_z_belt"
  | "gt2_9mm_planetary_z"
  | "gt2_9mm_worm_z"
  | "kevinakasam_belted_z";

export type HotendMountStyle =
  | "groove_mount"
  | "rigid_4bolt_m3"
  | "dragon_4bolt_m25"
  | "chube_6bolt_m3_18pcd";

export type AdjointLens = "print_impact" | "compliance" | "modal" | "mass";

export type SubsystemKey = "toolhead" | "gantry" | "frame" | "bed";

export type DriveType = "open_loop_stepper" | "closed_loop_stepper" | "foc_servo";

export type InputShaperType =
  | "auto"
  | "none"
  | "zv"
  | "mzv"
  | "ei"
  | "2hump_ei"
  | "3hump_ei"
  | "zvdd"
  | "smooth_zv"
  | "smooth_ei"
  | "smooth_flatness"
  | "smooth_flatness_zvd"
  | "smooth_flatness_ei"
  | "kalico_smooth_zv"
  | "kalico_smooth_mzv"
  | "kalico_smooth_ei"
  | "kalico_smooth_2hump_ei"
  | "kalico_smooth_zvd_ei"
  | "kalico_smooth_si";

/** Whose SHAPER_CALIBRATE automatic shaper pick is reproduced (`kinematics.shaper_firmware`). */
export type ShaperFirmwareType = "klipper" | "klipper_legacy" | "kalico";
export type BeltFreqBedSpreadSource = "fixed" | "workspace" | "belt_span" | "larger";
export type FocFeedforwardSource = "internal" | "host_table";

/** One flag on a usable-acceleration figure (second-mode share, FOC feedforward, motor limit). */
export interface KalicoUsableAccelFlag {
  id: "second_mode_share" | "foc_internal_ff" | "foc_host_table" | "motor_accel_limit" | "belt_slack" | string;
  text: string;
  freq_hz?: number;
  label?: string;
  share?: number;
  position?: string;
}

export type KalicoUsableAccelLimit = "rounding" | "ringing" | "anchor" | "drive";
export type KalicoExpectedSetBy = "whole_chain" | "fine_detail" | "drive";

/** One step in the per-axis stock -> current -> potential acceleration ladder. */
export interface KalicoGainLadderRung {
  id:
    | "stock_baseline"
    | "current_config"
    | "with_host_table"
    | "with_host_table_and_map"
    | "with_belt_freq_map"
    | string;
  label: string;
  accel_mm_s2: number;
  gain: number;
  delta_vs_stock_mm_s2: number;
  delta_vs_stock_pct: number;
  is_current: boolean;
  requires: string[];
  verification: string;
  expected_set_by?: KalicoExpectedSetBy;
  limiting_factor?: KalicoUsableAccelLimit;
  best_window_belt_periods?: number | null;
  note?: string;
}

/** Fine-detail figure: interpolated from Kalico's tables, or Kalico's path check run on this machine. */
export interface KalicoFineDetail {
  gain: number;
  method: "interpolated" | "path_check";
  /** Inputs held at the nearest table entry (interpolated only). */
  held: string[];
  note: string;
  corner_gain?: number | null;
  worst_path?: string | null;
  holds?: Record<string, number> | null;
  speed_mm_s?: number;
}

/** Corner, whole-chain, fine-detail and expected figures of one kernel choice. */
export interface KalicoUsableAccelFigures {
  usable_accel_predicted_mm_s2: number;
  gain_predicted: number;
  usable_accel_whole_chain_mm_s2: number;
  gain_whole_chain: number;
  usable_accel_fine_detail_mm_s2: number;
  gain_fine_detail: number;
  usable_accel_expected_mm_s2: number;
  gain_expected: number;
  expected_set_by: KalicoExpectedSetBy;
  best_window_belt_periods: number | null;
  limiting_factor: KalicoUsableAccelLimit;
  fine_detail: KalicoFineDetail;
}

export type KalicoUsableAccelNoMap = KalicoUsableAccelFigures;

/** Kalico's two-mode share of a second mode at the nozzle, at one bed position. */
export interface SecondModeNozzle {
  verification: string;
  axis_freq_hz: number;
  axis_damping_ratio: number;
  found: boolean;
  freq_hz: number | null;
  freq_ratio?: number;
  label: string | null;
  source?: string;
  damping_ratio?: number;
  /** Share of the nozzle's motion through the second mode (signed; negative = other side of the rocking axis). */
  share: number;
  share_of_mode?: number;
  read_from?: "peak_heights" | "mode";
  separate_peak?: boolean;
  shoulder_share?: number | null;
  /** Second peak height as % of the main one, accelerometer at nozzle height. */
  peak_height_pct?: {
    divided: number | null;
    divided_freq_hz: number | null;
    not_divided: number | null;
    not_divided_freq_hz: number | null;
  };
  dip_hz?: number | null;
  strongest?: { freq_hz: number; freq_ratio: number; damping_ratio: number; label: string; share: number } | null;
  fe_modes_up_to_hz?: number;
  searched_to_hz?: number;
  covers_window?: boolean;
}

/** Axis-frequency shift of a belt tensioned cold (22 C) and run hot. */
export interface BeltHeatCheck {
  verification: string;
  set_temp_c: number;
  cold_tension_n: number;
  belt_compliance_share_pct: number;
  rows: Array<{
    temp_c: number;
    model: { tension_n: number; tension_ratio: number; freq_shift_pct: number };
    pluck_reference: { tension_n: number; tension_ratio: number; freq_shift_pct: number };
  }>;
  low_tension: Array<{ tension_ratio: number; tension_n: number; freq_shift_pct: number | null }>;
  freq_per_tension_exponent: number | null;
  map_residual_pct: number;
  cold_map_within_residual_hot: { model: boolean; pluck_reference: boolean };
  worst_shift_pct: number;
  note: string;
}

/** Another mode the toolhead sees when an axis rings, relative to the axis mode. */
export interface AxisModeRow {
  freq_hz: number;
  freq_ratio?: number;
  label: string;
  source: "structure" | "drive" | "belt_mismatch" | "gantry_belts" | string;
  /** Peak toolhead acceleration in the axis direction, as a fraction of the axis mode's. */
  toolhead_share: number;
  nozzle_share: number;
}

export interface AxisModesAtPosition {
  axis_freq_hz: number;
  modes: AxisModeRow[];
  racking: {
    freq_hz: number;
    freq_ratio: number;
    toolhead_share: number;
    within_50pct: boolean;
    toolhead_offset_mm: number;
  } | null;
  verdict: { passes: boolean; worst_mode: AxisModeRow | null; rule: string };
  second_mode_nozzle?: SecondModeNozzle;
}

/** Modes by bed position and CoreXY gantry racking (simulated, not hardware-verified). */
export interface AxisModesByPosition {
  verification: string;
  positions: Array<{
    position: "centre" | "x_left" | "x_right" | string;
    u_rel: number;
    v_rel: number;
    x: AxisModesAtPosition | null;
    y: AxisModesAtPosition | null;
  }>;
  racking_grid: Record<"x" | "y", Array<{
    u_rel: number;
    v_rel: number;
    axis_freq_hz: number | null;
    racking_freq_hz: number | null;
    racking_freq_ratio: number;
    racking_toolhead_share: number;
  }>>;
  racking_notes: Record<"x" | "y", string>;
  belt_ab_stiffness_scale: [number, number];
}

/** Usable acceleration of Kalico's belt-stretch compensation on one axis (simulated, not hardware-verified). */
export interface KalicoUsableAccelAxis extends KalicoUsableAccelFigures {
  axis: "X" | "Y";
  verification: string;
  belt_freq_hz: number;
  damping_ratio: number;
  stock_shaper: string;
  stock_max_accel_mm_s2: number;
  selected_shaper?: string;
  selected_max_accel_mm_s2?: number;
  anchor: {
    kernel: string;
    kernel_freq_hz: number;
    stock_shaper?: string;
    accel_mm_s2: number;
    ring_allowance_um: number;
  };
  bed_spread_pct: number;
  bed_spread_source: BeltFreqBedSpreadSource;
  workspace_spread_pct: number | null;
  belt_freq_map: boolean;
  map_residual_spread_pct: number | null;
  freq_error_pct: number;
  large_deflection_shift_pct: number | null;
  potential_accel_mm_s2?: number;
  potential_gain?: number;
  potential_unlocked?: boolean;
  limiting_reason?: string;
  next_unlock?: string | null;
  gain_ladder?: KalicoGainLadderRung[];
  window_mode: "auto" | "fixed";
  motor_accel_factor: number;
  no_map: KalicoUsableAccelNoMap;
  /** The same figures at Kalico's default ±5% bed spread. */
  kalico_default_spread: KalicoUsableAccelFigures & {
    bed_spread_pct: number;
    freq_error_pct: number;
    large_deflection_shift_pct: number | null;
    motor_accel_factor: number;
    no_map: KalicoUsableAccelNoMap;
  };
  /** Belt frequency shift between the resonance test and a move at the usable acceleration. */
  large_deflection: {
    shift_pct: number;
    pretension_n: number;
    test_accel_mm_s2: number;
    test_tension_swing_n: number;
    accel_mm_s2: number;
    tension_swing_n: number;
    belt_compliance_share_pct: number;
    branch_goes_slack: boolean;
  } | null;
  second_mode: {
    passes: boolean;
    failing_positions: string[];
    worst_mode: (AxisModeRow & { position?: string }) | null;
    by_position: Record<string, { passes: boolean; worst_mode: AxisModeRow | null }>;
    rule: string;
  };
  /** The second mode that sets the fine-detail figure (largest share over the bed positions). */
  second_mode_fine_detail: {
    freq_hz: number;
    freq_ratio: number;
    share: number;
    damping_ratio: number;
    label: string;
    basis: "nearest" | "strongest";
    position: string;
  } | null;
  single_mode_drive_follows: {
    usable_accel_predicted_mm_s2: number;
    usable_accel_whole_chain_mm_s2: number;
    gain_predicted: number;
    gain_whole_chain: number;
    best_window_belt_periods: number | null;
    limiting_factor: KalicoUsableAccelLimit;
    motor_accel_factor: number;
  };
  belt_heat?: BeltHeatCheck | null;
  flags: KalicoUsableAccelFlag[];
}

export interface KalicoUsableAccelReport {
  verification: string;
  note: string;
  inputs: Record<string, unknown>;
  drive_follows_command: boolean;
  whole_chain_gain_share: number;
  basis?: string;
  fine_detail_method?: "interpolated" | "path_check";
  x: KalicoUsableAccelAxis | null;
  y: KalicoUsableAccelAxis | null;
}

export type AwdSyncMode = "none" | "torque_mirror" | "position_equalizer";

export interface BedMountCatalogItem {
  id: BedMountType;
  name: string;
  short_name: string;
  mount_points?: number;
  k_axial_n_per_mm?: number;
  k_lateral_n_per_mm?: number;
  k_restraint_thermal_n_per_m?: number;
  damping_delta?: number;
  standoff_height_mm?: number;
  cost_usd?: number;
  notes?: string;
  model_status?: ModelStatus;
  model_status_label?: string;
  wip_notes?: string;
}

export interface FrameFeetCatalogItem {
  id: FrameFeetType;
  name: string;
  short_name: string;
  k_axial_n_per_mm?: number;
  k_lateral_n_per_mm?: number;
  loss_factor?: number;
  mount_damping_ratio?: number;
  damping_delta?: number;
  base_mass_kg?: number;
  notes?: string;
}

export interface RailMountOption<T extends string = string> {
  id: T;
  name: string;
  short_name: string;
  notes: string;
}

export interface ExtrusionFillingInfo {
  id: ExtrusionFillingType;
  name: string;
  short_name: string;
  density_kg_m3: number;
  youngs_modulus_pa: number;
  bonded: boolean;
  damping_boost: number;
  cost_per_kg_usd: number;
  color_hex: string;
  notes: string;
}

export interface GantryBracketInfo {
  id: BracketMaterialType;
  name: string;
  short_name: string;
  youngs_modulus_gpa: number;
  hdt_c: number;
  creep_tension_limit_n: number;
  cnc_machined: boolean;
  manufacturing_process?: "fdm" | "slm" | "sheet_metal" | "cnc";
  kit_cost_usd: number;
  carriage_mass_delta_g: number;
  color_hex: string;
}

export interface GantryWeightClassItem {
  id: string;
  name: string;
  short_name: string;
  carriage_mass_g: number;
  suggested_bracket_material: string;
  notes: string;
}

export interface ZProbeCatalogItem {
  id: ZProbeType;
  name: string;
  short_name: string;
  probe_family?: string;
  variant?: string;
  asset_id?: string | null;
  added_mass_g?: number;
  probe_mass_g?: number;
  compliance_factor?: number;
  cog_y_shift_mm?: number;
  onboard_accel?: string | null;
  adxl_source_id?: AccelerometerSourceType | null;
  compatible_toolheads?: string[];
  nozzle_recess_z_mm?: number;
  mounting_hole_spacing_mm?: number;
  interface?: string;
  max_temp_c?: number;
  notes?: string;
  model_status?: ModelStatus;
  model_status_label?: string;
  wip_notes?: string;
}

export interface ProbeMountCatalogItem {
  toolhead_preset_id: string;
  mount_asset_id?: string | null;
  name: string;
  y_offset_from_nozzle_mm: number;
  nozzle_recess_z_mm: number;
  mount_mass_g: number;
  mount_stiffness_n_per_mm: number;
  is_integrated_chassis?: boolean;
  is_polymer?: boolean;
  compatible_probes?: ZProbeType[];
  notes?: string;
}

export interface AccelerometerSourceCatalogItem {
  id: AccelerometerSourceType;
  name: string;
  short_name: string;
  datum_kind: string;
  notes?: string;
}

export interface BeltRoutingCatalogItem {
  id: BeltRoutingType;
  name: string;
  short_name: string;
  span_factor?: number;
  idler_stiffness_factor?: number;
  notes?: string;
}

export interface ToolheadConstructionCatalogItem {
  id: ToolheadConstructionType;
  name: string;
  short_name: string;
  body_stiffness_base_n_per_mm: number;
  torsion_mult: number;
  mass_delta_g?: number;
  notes: string;
}

export interface ToolheadPresetItem {
  preset_id: string;
  name: string;
  total_mass_g: number;
  cog_offset_mm: [number, number, number];
  nozzle_offset_mm: [number, number, number];
  mount_material: ToolheadMountMaterial;
  body_material?: string;
  body_construction?: ToolheadConstructionType | null;
  internal_stiffness_n_per_mm?: number;
  z_probe_type?: ZProbeType;
  extruder_type?: "direct_drive" | "bowden";
  extruder_gear_ratio?: number;
  extruder_max_push_force_n?: number;
  default_hotend_preset_id?: string;
  compatible_hotend_ids?: string[];
  hotend_mount_notes?: Record<string, string>;
  hotend_nozzle_shifts_mm?: Record<string, number>;
  part_cooling_cfm?: number;
  envelope_mm?: [number, number, number];
  cpap_blower_id?: CpapBlowerType;
  cpap_hose_id_mm?: number;
  shared_heatsink_cpap_duct?: boolean;
  belt_plane_z_offset_mm?: number;
  offset_datum_rail_mount?: "front" | "top";
  default_hardware_summary?: string;
  model_status?: ModelStatus;
  model_status_label?: string;
  wip_notes?: string;
}

export type ToolheadPresetData = ToolheadPresetItem;

export type NozzleInternalType = "standard" | "cht" | "revo_hf" | "hf_core";
export type NozzleStyleType = "v6" | "volcano" | "revo" | "bambu" | "fin";
export type MeltChannelGeometryType = "straight_bore" | "hf3_cloverleaf" | "flat_slot";
export type HotendHeaterType =
  | "cartridge"
  | "ceramic_ring"
  | "revo_heatercore"
  | "cartridge_supervolcano"
  | "triple_cartridge";
export type SiliconeSockType = "silicone_sock" | "ti_shield" | "none";
export type ThermalCompoundType = "boron_nitride" | "dry";

export interface HotendPresetItem {
  id: string;
  name: string;
  short_name?: string;
  mount_style: string;
  mass_g?: number;
  overall_length_mm: number;
  heater_power_w: number;
  block_material: string;
  block_mass_g: number;
  nozzle_material: string;
  melt_zone_length_mm: number;
  heatbreak_material: string;
  heatbreak_length_mm: number;
  heatbreak_wall_mm: number;
  heatbreak_id_mm: number;
  heatsink_thermal_resistance_k_w: number;
  structural_stiffness_n_per_mm: number;
  max_temp_c: number;
  nozzle_style?: NozzleStyleType;
  melt_channel_geometry?: MeltChannelGeometryType;
  heater_type?: HotendHeaterType;
  silicone_sock?: SiliconeSockType;
  thermal_compound?: ThermalCompoundType;
  cost_usd?: number;
  notes?: string;
  model_status?: ModelStatus;
  model_status_label?: string;
  wip_notes?: string;
}

export interface ZDriveMechanismItem {
  id: string;
  name: string;
  kind: "leadscrew" | "ballscrew" | "belt";
  lead_mm?: number;
  diameter_mm?: number;
  k_nut_n_per_um?: number;
  k_thrust_n_per_um?: number;
  k_drive_n_per_um_per_corner?: number | null;
  backlash_um?: number;
  wobble_decoupled?: boolean;
  self_locking?: boolean;
  unpowered_drop_risk?: boolean;
  gear_ratio?: number;
  cost_per_axis_usd?: number;
  notes?: string;
  model_status?: ModelStatus;
  model_status_label?: string;
  wip_notes?: string;
}

export interface ZRailProfileItem {
  id: string;
  name: string;
  mass_kg_per_m?: number;
  model_status?: ModelStatus;
  model_status_label?: string;
  wip_notes?: string;
}

export interface CornerJointCatalogItem {
  id: CornerJointType;
  name?: string;
  k_t_n_per_mm: number;
  k_r_inplane_nm_rad: number;
  k_r_torsion_nm_rad: number;
  damping_delta: number;
}

export interface RailPreloadCatalogItem {
  id: RailPreloadType;
  name?: string;
  preload_fraction: number;
}

export interface BearingClearanceCatalogItem {
  id: BearingClearanceClass;
  name?: string;
  radial_play_um: number;
}

export interface HotendMountStyleCatalogItem {
  id: HotendMountStyle;
  name?: string;
  clamp_stiffness_base_n_per_mm: number;
}

/** Kalico / FOC feature status from the catalog: whether the firmware has it, and what it buys. */
export interface KalicoFeatureStatusItem {
  id: string;
  label: string;
  built: boolean;
  note: string;
}

export interface CatalogResponse {
  materials: MaterialItem[];
  kalico_features?: KalicoFeatureStatusItem[];
  profiles: ProfileItem[];
  filaments: FilamentItem[];
  part_presets: PartPresetItem[];
  presets: PresetItem[];
  steppers?: StepperCatalogItem[];
  toolhead_presets?: ToolheadPresetItem[];
  toolhead_boards?: ToolheadBoardCatalogItem[];
  extruders?: ExtruderCatalogItem[];
  toolhead_board_mount_types?: ToolheadBoardMountTypeItem[];
  toolhead_board_mount_styles?: ToolheadBoardMountStyleItem[];
  accelerometer_sources?: AccelerometerSourceCatalogItem[];
  probe_mounts?: ProbeMountCatalogItem[];
  umbilical_types?: UmbilicalTypeCatalogItem[];
  umbilical_supports?: UmbilicalSupportCatalogItem[];
  cpap_supports?: CpapSupportCatalogItem[];
  conduit_entry_walls?: ConduitEntryWallCatalogItem[];
  umbilical_rubbing_modes?: UmbilicalRubbingCatalogItem[];
  machine_issue_definitions?: MachineIssueDefinitionItem[];
  toolhead_constructions?: ToolheadConstructionCatalogItem[];
  extrusion_fillings?: ExtrusionFillingInfo[];
  gantry_brackets?: GantryBracketInfo[];
  gantry_hardware_kits?: GantryHardwareKitItem[];
  gantry_weight_classes?: GantryWeightClassItem[];
  gantry_xy_joints?: GantryXYJointItem[];
  x_rail_mounts?: RailMountOption<XRailMountType>[];
  y_rail_mounts?: RailMountOption<YRailMountType>[];
  bed_mounts?: BedMountCatalogItem[];
  frame_feet?: FrameFeetCatalogItem[];
  bench_surfaces?: BenchSurfaceCatalogItem[];
  suspension_lines?: SuspensionLineCatalogItem[];
  z_probes?: ZProbeCatalogItem[];
  belts?: BeltCatalogItem[];
  belt_routings?: BeltRoutingCatalogItem[];
  hotend_presets?: HotendPresetItem[];
  z_drive_mechanisms?: ZDriveMechanismItem[];
  z_rail_profiles?: ZRailProfileItem[];
  frame_bracing?: Array<{
    id: string;
    label: string;
    short_label: string;
    kind: string;
    cad_asset_family: string | null;
    material_id?: string;
    thickness_mm?: number;
    pack_box_mm?: [number, number, number];
    shipping_tier?: string;
    physics_model: string;
    description: string;
    cost_usd: number;
  }>;
  top_braces?: BraceCatalogItem[];
  front_braces?: BraceCatalogItem[];
  corner_joints?: CornerJointCatalogItem[];
  rail_preloads?: RailPreloadCatalogItem[];
  bearing_clearances?: BearingClearanceCatalogItem[];
  hotend_mount_styles?: HotendMountStyleCatalogItem[];
  rail_qualities?: Array<{
    id: RailQualityType;
    name: string;
    short_name: string;
    stiffness_mult: number;
    drag_mult: number;
    cost_mult: number;
    notes: string;
  }>;
}

export type CatalogData = CatalogResponse;

export interface SolidVoxelData {
  center_mm: [number, number, number];
  disp_mm: [number, number, number];
  von_mises_mpa: number;
  fixed: boolean;
  loaded: boolean;
}

export interface SolidFEAResponse {
  part_name: string;
  material_id: string;
  is_fdm_anisotropic: boolean;
  voxel_size_mm: number;
  num_elements: number;
  num_nodes: number;
  num_dofs: number;
  mass_g: number;
  applied_force_n: [number, number, number];
  max_displacement_um: number;
  stiffness_n_per_mm: number;
  max_von_mises_mpa: number;
  max_z_tensile_mpa: number;
  yield_strength_mpa: number;
  z_layer_strength_mpa: number;
  safety_factor: number;
  failure_mode: string;
  realized_wall_thickness_mm?: number;
  voxels: SolidVoxelData[];
}

export interface TetSurfaceMeshData {
  vertices_mm: [number, number, number][];
  triangles: [number, number, number][];
  displacements_mm: [number, number, number][];
  von_mises_mpa: number[];
  fixed_mask: boolean[];
  loaded_mask: boolean[];
}

export interface TetFEAResponse {
  backend: string;
  element_type: string;
  part_name: string;
  material_id: string;
  is_fdm_anisotropic: boolean;
  mesh_size_mm: number;
  num_vertices: number;
  num_elements: number;
  num_dofs: number;
  mass_g: number;
  volume_mm3: number;
  applied_force_n: [number, number, number];
  max_displacement_um: number;
  stiffness_n_per_mm: number;
  max_von_mises_mpa: number;
  max_z_tensile_mpa: number;
  yield_strength_mpa: number;
  z_layer_strength_mpa: number;
  safety_factor: number;
  failure_mode: string;
  realized_wall_thickness_mm?: number;
  surface_mesh: TetSurfaceMeshData;
}

export interface BracketDesignResponse {
  bracket_type: string;
  params_mm: {
    arm_length_mm: number;
    height_mm: number;
    wall_thickness_mm: number;
    rib_thickness_mm: number;
    bolt_hole_mm: number;
    fillet_mm: number;
  };
  realized_wall_thickness_mm?: number;
  material_id: string;
  engine: string;
  mass_g: number;
  volume_cm3: number;
  max_displacement_um: number;
  stiffness_n_per_mm: number;
  specific_stiffness_n_per_mm_per_g: number;
  max_von_mises_mpa: number;
  safety_factor: number;
  failure_mode: string;
  fdm_anisotropic: boolean;
  num_elements: number;
  num_dofs: number;
  exported_stl_path?: string | null;
  exported_step_path?: string | null;
}

export type SolidFeaEngine = "tet10" | "hex8";

export interface TopologyHistoryPoint {
  iteration: number;
  compliance_mj: number;
  volume_fraction: number;
  mass_g: number;
  max_change: number;
}

export interface TopologyVoxelData {
  center_mm: [number, number, number];
  disp_mm: [number, number, number];
  von_mises_mpa: number;
  density: number;
  kept: boolean;
  fixed: boolean;
  loaded: boolean;
}

export interface TopologyOptResponse {
  part_name: string;
  material_id: string;
  is_fdm_anisotropic: boolean;
  voxel_size_mm: number;
  target_volume_fraction: number;
  achieved_volume_fraction: number;
  penalization: number;
  filter_radius_voxels: number;
  iterations_run: number;
  baseline_elements: number;
  optimized_elements: number;
  baseline_mass_g: number;
  optimized_mass_g: number;
  mass_reduction_pct: number;
  baseline_compliance_mj: number;
  optimized_compliance_mj: number;
  baseline_stiffness_n_per_mm: number;
  optimized_stiffness_n_per_mm: number;
  specific_stiffness_gain_pct: number;
  max_displacement_um: number;
  max_von_mises_mpa: number;
  safety_factor: number;
  failure_mode: string;
  applied_force_n: [number, number, number];
  history: TopologyHistoryPoint[];
  voxels: TopologyVoxelData[];
}

export interface TopoOptRequestParams {
  preset: string;
  materialId: string;
  forceN: [number, number, number];
  targetVolumeFraction: number;
  iterations: number;
  preserveBoundaries: boolean;
  fdmAnisotropic: boolean;
}

export interface CutListItem {
  part_code: string;
  name: string;
  profile_id: string;
  material_id: string;
  role: string;
  length_mm: number;
  quantity: number;
  total_length_mm: number;
  unit_mass_g: number;
  total_mass_g: number;
  unit_cost_usd: number;
  total_cost_usd: number;
  notes: string;
}

export interface BOMLineItem {
  sku: string;
  category: string;
  name: string;
  specification: string;
  quantity: number;
  unit: string;
  unit_cost_usd: number | null;
  total_cost_usd: number | null;
  total_mass_g: number;
  price_basis?: "estimate" | "retail" | "included" | "specified" | "unpriced";
  retail_price?: {
    vendor: string;
    url: string;
    checked_on: string;
    product: string;
    listing_price_usd: number;
    listing_quantity: number;
    complete: boolean;
    notes: string;
  } | null;
}

export interface StockNestingSummary {
  profile_id: string;
  material_id: string;
  stock_length_mm: number;
  bars_required: number;
  used_length_mm: number;
  waste_length_mm: number;
  waste_pct: number;
  bar_cuts_mm: number[][];
}

export interface BomBreakEvenQuote {
  basis?: string;
  target_total_cost_usd?: number | null;
  known_subtotal_usd?: number;
  unpriced_items?: string[];
  unpriced_total_quantity?: number;
  unpriced_unit?: string | null;
  breakeven_unpriced_budget_usd: number | null;
  breakeven_unit_cost_usd?: number | null;
  raw_headroom_usd?: number | null;
  meets_target_if_priced?: boolean | null;
  decision?: string;
  reason?: string;
}

export interface PrinterBOMResponse {
  printer_name: string;
  architecture: string;
  cut_list: CutListItem[];
  stock_nesting: StockNestingSummary[];
  items: BOMLineItem[];
  category_costs_usd: Record<string, number | null>;
  total_cost_usd: number | null;
  known_subtotal_usd?: number;
  unpriced_items?: string[];
  breakeven_unpriced_budget_usd?: number | null;
  breakeven_quote?: BomBreakEvenQuote | null;
  total_mass_kg: number;
  total_fasteners: number;
  total_belt_length_m: number;
  total_extrusion_length_m: number;
}

export interface CustomBracketOverrideData {
  label: string;
  stiffness_n_per_mm: number;
  mass_delta_g: number;
  source: string;
}

export interface ModelOverridesData {
  corner_joint?: {
    k_t_n_per_mm?: number | null;
    k_r_inplane_nm_rad?: number | null;
    k_r_torsion_nm_rad?: number | null;
    damping_delta?: number | null;
  } | null;
  extrusion_filling?: {
    density_kg_m3?: number | null;
    youngs_modulus_gpa?: number | null;
    bonded?: boolean | null;
    damping_boost?: number | null;
  } | null;
  frame_feet?: {
    k_axial_n_per_mm?: number | null;
    k_lateral_n_per_mm?: number | null;
    loss_factor?: number | null;
    damping_delta?: number | null;
    base_mass_kg?: number | null;
  } | null;
  belt?: {
    stiffness_ea_n?: number | null;
    tooth_shear_k_n_per_m_mm?: number | null;
    linear_mass_g_per_m?: number | null;
    max_working_tension_n?: number | null;
  } | null;
  gantry_bracket?: {
    stiffness_n_per_mm?: number | null;
    carriage_mass_delta_g?: number | null;
    creep_tension_limit_n?: number | null;
    damping_delta?: number | null;
  } | null;
  rail_preload?: {
    preload_fraction?: number | null;
  } | null;
  rail_quality?: {
    stiffness_mult?: number | null;
    drag_mult?: number | null;
  } | null;
  belt_routing?: {
    span_factor?: number | null;
    idler_stiffness_factor?: number | null;
  } | null;
  bearing_clearance?: {
    radial_play_um?: number | null;
  } | null;
  z_probe?: {
    compliance_factor?: number | null;
    cog_y_shift_mm?: number | null;
  } | null;
  toolhead_construction?: {
    body_stiffness_base_n_per_mm?: number | null;
    torsion_mult?: number | null;
  } | null;
  hotend_clamp?: {
    clamp_stiffness_base_n_per_mm?: number | null;
  } | null;
  bed_mount?: {
    k_axial_n_per_mm?: number | null;
    k_lateral_n_per_mm?: number | null;
    k_restraint_thermal_n_per_mm?: number | null;
    damping_delta?: number | null;
    standoff_height_mm?: number | null;
  } | null;
  z_drive_mechanism?: {
    k_nut_n_per_um?: number | null;
    k_thrust_n_per_um?: number | null;
    k_drive_n_per_um_per_corner?: number | null;
    backlash_um?: number | null;
  } | null;
}

export type ModelOverrideGroupKey = keyof ModelOverridesData;

export interface EffectiveParamGroup {
  baseline: Record<string, number | boolean>;
  effective: Record<string, number | boolean>;
  overridden_fields: string[];
}

export type EffectiveModelParamsData = Partial<Record<ModelOverrideGroupKey, EffectiveParamGroup>>;

export type ConfidenceTier = "exact" | "calibrated" | "estimate" | "heuristic";

export interface ModelConfidenceOptionItem {
  id: string;
  label: string;
  trust_pct: number;
  tier: ConfidenceTier;
  active: boolean;
  summary_values: string;
  basis: string;
  caveat: string;
}

export interface ModelConfidenceEntry {
  id: string;
  subsystem: "frame" | "gantry" | "toolhead" | "hotend" | "bed" | "solver";
  subsystem_label: string;
  name: string;
  active_selection: string;
  active_values: string;
  trust_pct: number;
  tier: ConfidenceTier;
  override_group?: ModelOverrideGroupKey | null;
  overridden: boolean;
  basis: string;
  caveat: string;
  options_breakdown?: ModelConfidenceOptionItem[];
  cad_superelement_active?: boolean;
  cad_superelement_id?: string | null;
  cad_trust_pct?: number | null;
}

export interface ModelConfidenceReport {
  disclaimer_title: string;
  disclaimer_body: string;
  overall_trust_pct: number;
  entries: ModelConfidenceEntry[];
}

export type BracingType =
  | "none"
  | "cast_corner_brackets"
  | "cnc_corner_gussets"
  | "rear_flat_bar_x"
  | "side_flat_bar_x"
  | "rear_and_side_flat_bars"
  | "gussets_and_flat_bars"
  | "corner_anchors_and_x_bars"
  | "big_corner_gussets_150";

export type PanelSpacerMode =
  | "none"
  | "soft_gasket"
  | "continuous_strip"
  | "bolt_standoffs";

export interface PrinterSpecData {
  name: string;
  description: string;
  architecture: "corexy" | "box_cartesian" | "cartesian_bedslinger" | "delta";
  frame: {
    width_mm: number;
    depth_mm: number;
    height_mm: number;
    profile: string;
    upright_profile?: string | null;
    material: string;
    bracing: BracingType;
    brace_profile: string;
    brace_material: string;
    enclosed_panels: boolean;
    panel_mounting: "none" | "clip_enclosure" | "bolted_structural";
    panel_material: string;
    panel_thickness_mm: number;
    panel_spacer_mode?: PanelSpacerMode;
    panel_spacer_material?: string;
    panel_spacer_thickness_mm?: number;
    panel_gasket_compression?: number;
    top_panel?: boolean;
    bolt_panels_to_gantry?: boolean;
    gantry_top_clearance_mm?: number;
    gantry_on_top_frame?: boolean;
    side_panel_material?: string | null;
    panel_overrides?: Partial<
      Record<
        "rear" | "left" | "right" | "top",
        {
          material?: string | null;
          thickness_mm?: number | null;
          mounting?: "none" | "clip_enclosure" | "bolted_structural" | null;
        }
      >
    >;
    trident_backbone?: boolean;
    top_brace?: TopBraceType;
    front_brace?: FrontBraceType;
    extrusion_filling?: ExtrusionFillingType;
    corner_joint_type?: CornerJointType;
    feet_type?: FrameFeetType;
    bench_surface?: BenchSurfaceType;
    suspension_line?: SuspensionLineType;
    suspension_length_mm?: number;
    ballast_mass_kg?: number;
    ballast_location?: FrameBallastLocationType;
    chamber_temp_c?: number;
    chamber_heater_id?: ChamberHeaterType;
    chamber_insulation_mm?: number;
    rear_bottom_extrusion?: boolean;
  };
  gantry: {
    x_beam_profile: string;
    x_beam_material: string;
    x_rail_profile: string;
    y_rail_profile: string;
    rail_material: string;
    x_rail_mount?: XRailMountType;
    y_rail_mount?: YRailMountType;
    dual_x_rails: boolean;
    rail_preload?: RailPreloadType;
    x_rail_preload?: RailPreloadType | null;
    y_rail_preload?: RailPreloadType | null;
    z_rail_preload?: RailPreloadType | null;
    rail_quality?: RailQualityType;
    rail_block_type?: RailBlockType;
    rail_bolt_pitch_mm?: number;
    rail_backer_material?: RailBackerMaterialType;
    rail_backer_thickness_mm?: number;
    cf_rail_mounting?: CFRailMountingType;
    drive_mode: "2wd" | "awd";
    x_drive_kind?: "belt" | "linear_motor";
    y_drive_kind?: "belt" | "linear_motor";
    linear_motor?: {
      unit_cost_usd?: number | null;
      preset_id?: string;
      name?: string;
      peak_force_n?: number;
      continuous_force_n?: number;
      mover_mass_g?: number;
      stator_mass_g?: number;
      max_velocity_mm_s?: number;
      servo_stiffness_n_per_mm?: number;
      max_ambient_c?: number;
      max_coil_temp_c?: number;
    };
    belt_routing?: BeltRoutingType;
    double_shear_pulleys: boolean;
    bracket_material?: BracketMaterialType;
    hardware_kit?: GantryHardwareKitType;
    xy_joints?: GantryXYJointType;
    custom_bracket_override?: CustomBracketOverrideData | null;
    carriage_mass_g: number;
    stepper_thermal_gasket?: StepperThermalGasketType;
    idler_axial_preload?: IdlerAxialPreloadType;
    smart_idler_encoder?: boolean;
    awd_diff_encoder_telemetry?: boolean;
    load_cell_tensioner?: boolean;
    linear_axis_encoders?: boolean;
    z_joint_type?: ZJointType;
    z_joint_material?: ZJointMaterialType;
    motor_mount_protrusion?: MotorMountProtrusionType;
    motor_shaft_layout?: MotorShaftLayoutType;
    belt: {
      type: BeltType;
      core: BeltCoreType;
      pulley_teeth: number;
      pitch_mm: number;
      pretension_n: number;
      pretension_set_temp_c?: number | null;
      tension_mismatch_pct?: number;
      wrap_angle_deg?: number;
      idler_shaft_diameter_mm?: number;
      back_idler_diameter_mm?: number | null;
      bearing_clearance_class?: BearingClearanceClass;
    };
    y_belt?: {
      type: BeltType;
      core: BeltCoreType;
      pulley_teeth: number;
      pitch_mm: number;
      pretension_n: number;
      pretension_set_temp_c?: number | null;
      tension_mismatch_pct?: number;
      wrap_angle_deg?: number;
      idler_shaft_diameter_mm?: number;
      back_idler_diameter_mm?: number | null;
      bearing_clearance_class?: BearingClearanceClass;
    } | null;
    capstan?: CapstanDriveSpecData;
  };
  kinematics: {
    build_volume_mm: [number, number, number];
    max_velocity_mm_s: number;
    max_accel_mm_s2: number;
    max_z_velocity_mm_s: number;
    max_z_accel_mm_s2: number;
    square_corner_velocity_mm_s: number;
    input_shaper: InputShaperType;
    shaper_firmware?: ShaperFirmwareType;
    shaper_accel_per_hz_mm_s2?: number | null;
    shaketune_test_max_freq_hz?: number | null;
    shaketune_fix_damping_bugs?: boolean;
    shaper_pulse_only?: boolean;
    shaper_axis_rms_velocity_mm_s?: number | null;
    drive_type?: DriveType;
    servo_vel_bw_hz?: number;
    servo_pos_bw_hz?: number;
    servo_vel_integrator?: boolean;
    notch_filter_hz?: number | null;
    lpv_workspace_scheduling?: boolean;
    awd_sync_mode?: AwdSyncMode;
    awd_equalizer_bw_hz?: number;
    notch_depth_db?: number;
    notch_q?: number;
    pin_rotor_ff?: boolean;
    toolhead_imu_active_damping?: boolean;
    mode_space_torque_ff?: boolean;
    /** Kalico [belt_frequency_map] present (belt-stretch compensation inputs). */
    belt_freq_map?: boolean;
    /** Belt-frequency error the map leaves (± %). */
    belt_freq_map_residual_spread_pct?: number;
    belt_freq_bed_spread?: BeltFreqBedSpreadSource;
    /** Fixed belt-frequency spread of an unmapped bed (± %). */
    belt_freq_bed_spread_pct?: number;
    /** smooth_flatness window in belt periods (0.30–1.50), or "auto". */
    smoother_window_belt_periods?: number | "auto";
    foc_ff_source?: FocFeedforwardSource;
    smoother_max_motor_accel_factor?: number;
    delta_arm_length_mm: number;
    delta_radius_mm: number;
    xy_stepper: {
      preset_id?: string;
      name: string;
      holding_torque_nm: number;
      rated_current_a: number;
      torque_saturation_current_a?: number | null;
      run_current_a?: number;
      phase_resistance_ohm?: number;
      inductance_mh: number;
      supply_voltage_v: number;
      rotor_inertia_kg_m2: number;
      motor_mass_g: number;
      steps_per_rev: number;
      pole_pairs_override?: number | null;
      motor_phases?: 2 | 3;
      default_supply_voltage_v?: number | null;
      nema_size?: number;
      body_length_mm?: number;
      insulation_class?: "B" | "F" | "H";
      has_encoder?: boolean;
    };
    y_stepper?: {
      preset_id?: string;
      name: string;
      holding_torque_nm: number;
      rated_current_a: number;
      torque_saturation_current_a?: number | null;
      run_current_a?: number;
      phase_resistance_ohm?: number;
      inductance_mh: number;
      supply_voltage_v: number;
      rotor_inertia_kg_m2: number;
      motor_mass_g: number;
      steps_per_rev?: number;
      pole_pairs_override?: number | null;
      motor_phases?: 2 | 3;
      default_supply_voltage_v?: number | null;
      nema_size?: number;
      body_length_mm?: number;
      insulation_class?: "B" | "F" | "H";
      has_encoder?: boolean;
    } | null;
  };
  toolhead: {
    preset_id?: string;
    name: string;
    total_mass_g: number;
    cog_offset_mm: [number, number, number];
    nozzle_offset_mm?: [number, number, number];
    offset_datum_rail_mount?: "front" | "top";
    mount_material?: ToolheadMountMaterial;
    body_construction?: ToolheadConstructionType | null;
    carriage_mount_material?: string | null;
    body_material?: string | null;
    hotend_mount_material?: string | null;
    carriage_plate_thickness_mm?: number;
    body_wall_thickness_mm?: number;
    hotend_mount_thickness_mm?: number;
    internal_stiffness_n_per_mm?: number;
    z_probe_type?: ZProbeType;
    accelerometer_source?: AccelerometerSourceType;
    use_hotend_bottom_brace?: boolean;
    nozzle_shield_mode?: "auto" | "stock" | "microwaved" | "none";
    cpap_blower_id?: CpapBlowerType;
    cpap_hose_id_mm?: number;
    cpap_pwm_pct?: number;
    shared_heatsink_cpap_duct?: boolean;
    cpap_entry_wall?: ConduitEntryWallType;
    cpap_entry_offset_mm?: [number, number, number] | null;
    cpap_slack_mm?: number;
    cpap_support?: CpapSupportType;
    cpap_suspension_offset_mm?: [number, number, number] | null;
    belt_plane_z_offset_mm?: number;
    umbilical_type?: UmbilicalType;
    umbilical_mass_g?: number | null;
    umbilical_support?: UmbilicalSupportType;
    umbilical_attach_offset_mm?: [number, number, number] | null;
    umbilical_whip_stiffness_n_per_m?: number | null;
    umbilical_whip_damping_ratio?: number | null;
    umbilical_rubbing?: UmbilicalRubbingType;
    umbilical_entry_wall?: ConduitEntryWallType;
    umbilical_entry_offset_mm?: [number, number, number] | null;
    umbilical_slack_mm?: number;
    umbilical_suspension_offset_mm?: [number, number, number] | null;
    conduit_sim_mode?: ConduitSimModeType;
    toolhead_board?: ToolheadBoardSpecData | null;
    tmd_mass_g?: number;
    tmd_target?: "belt_mode" | "second_mode";
    envelope_mm: [number, number, number];
    hotend: {
      preset_id?: string | null;
      name: string;
      mass_g?: number;
      mount_style?: HotendMountStyle;
      structural_stiffness_n_per_mm?: number;
      overall_length_mm?: number;
      heater_power_w: number;
      block_material: string;
      block_mass_g: number;
      nozzle_material: string;
      nozzle_diameter_mm: number;
      nozzle_type?: NozzleInternalType;
      nozzle_style?: NozzleStyleType;
      melt_channel_geometry?: MeltChannelGeometryType;
      heater_type?: HotendHeaterType;
      silicone_sock?: SiliconeSockType;
      thermal_compound?: ThermalCompoundType;
      nozzle_cone_half_angle_deg?: number;
      nozzle_land_length_mm?: number | null;
      melt_zone_length_mm: number;
      heatbreak_material: string;
      heatbreak_length_mm: number;
      heatbreak_wall_mm: number;
      heatbreak_id_mm: number;
      heatsink_thermal_resistance_k_w: number;
      part_cooling_cfm: number;
      max_temp_c: number;
      ambient_temp_c: number;
    };
    extruder: {
      preset_id?: ExtruderPresetType;
      type: "direct_drive" | "bowden";
      gear_ratio: number;
      max_push_force_n: number;
      filament_diameter_mm: number;
      filament_path_length_mm?: number;
      bowden_tube_length_mm?: number;
      bowden_tube_id_mm?: number;
    };
  };
  bed: {
    size_mm: [number, number];
    plate_material: string;
    plate_thickness_mm: number;
    heater_power_w: number;
    mass_g: number;
    z_drive:
      | "leadscrew_triple"
      | "belted_quad_z"
      | "leadscrew_dual"
      | "leadscrew_dual_belt_sync"
      | "leadscrew_single";
    z_rail_profile?: ZRailProfileType;
    z_leadscrew_type?: ZLeadscrewType;
    target_temp_c?: number;
    mount_type?: BedMountType;
  };
  issues?: MachineIssuesSpecData | null;
  model_overrides?: ModelOverridesData | null;
  subsystem_isolation?: SubsystemIsolationSpecData | null;
  use_cad_superelements?: boolean;
  print_settings?: PrintSettingsSpec;
}

export interface SubsystemIsolationSpecData {
  rigid_frame?: boolean;
  rigid_gantry?: boolean;
  rigid_belts?: boolean;
  rigid_motors?: boolean;
  rigid_toolhead?: boolean;
  rigid_bed?: boolean;
}

export type PrintSettingsPresetType =
  | "voron_standard"
  | "lightweight"
  | "structural"
  | "monolith_heavy"
  | "solid"
  | "custom";

export interface PartPrintOverrideSpec {
  walls: number;
  top_bottom_layers: number;
  infill_pct: number;
  line_width_mm?: number | null;
  layer_height_mm?: number | null;
}

export interface PrintSettingsSpec {
  mode: "asset_default" | "custom";
  preset: PrintSettingsPresetType;
  walls: number;
  top_bottom_layers: number;
  infill_pct: number;
  line_width_mm: number;
  layer_height_mm: number;
  part_overrides?: Record<string, PartPrintOverrideSpec>;
}

export interface PrintSettingSnapshot {
  walls: number;
  top_bottom_layers: number;
  infill_pct: number;
  line_width_mm: number;
  layer_height_mm: number;
}

export interface PartPrintRecommendation {
  part_id: string;
  label: string;
  zone: "toolhead" | "gantry" | "carriage" | "brace" | string;
  material_id: string;
  material_name: string;
  is_moving: boolean;
  characteristic_thickness_mm: number;
  current: PrintSettingSnapshot;
  recommended: PrintSettingSnapshot;
  strain_energy_pct: number;
  kinetic_energy_pct: number;
  peak_stress_mpa: number;
  safety_factor: number;
  e3_ratio: number;
  delta_mass_g: number;
  delta_stiffness_pct: number;
  predicted_delta_freq_x_hz: number;
  predicted_delta_freq_y_hz: number;
  rationale: string;
}

export interface PrintSettingsRecommendations {
  enabled: boolean;
  objective: string;
  summary: {
    printed_part_count: number;
    changed_part_count: number;
    total_delta_mass_g: number;
    predicted_delta_freq_x_hz: number;
    predicted_delta_freq_y_hz: number;
  };
  parts: PartPrintRecommendation[];
  recommended_overrides: Record<string, PartPrintOverrideSpec>;
}

export interface GeometryNode {
  id: string;
  position_mm: [number, number, number];
  fixed: boolean;
  lumped_mass_g: number;
  role: string;
}

export interface GeometryMember {
  id: string;
  start_id: string;
  end_id: string;
  start_mm: [number, number, number];
  end_mm: [number, number, number];
  profile: string;
  width_mm: number;
  height_mm: number;
  shape: string;
  material: string;
  color_hex: string;
  role: string;
  mass_g: number;
}

export interface ShellPanelGeometryData {
  id: string;
  bay: string;
  node_ids: [string, string, string, string];
  thickness_mm: number;
  material_id?: string;
  normal_vec?: [number, number, number];
}

export interface ShellPanelStressData {
  id: string;
  bay: string;
  node_ids: [string, string, string, string];
  von_mises_mpa: number;
  governing_accel_xy?: [number, number] | null;
}

export interface PanelSpacerElementData {
  id: string;
  bay: string;
  frame_node_id: string;
  shell_node_id: string;
  normal_vec: [number, number, number];
  t_eff_mm: number;
  width_mm: number;
  standoff_od_mm: number;
  mode: PanelSpacerMode;
}

export interface PanelSpacerStressData {
  spring_id: string;
  bay: string;
  frame_node_id: string;
  shell_node_id: string;
  mode: PanelSpacerMode;
  von_mises_mpa: number;
  shear_stress_mpa: number;
  normal_stress_mpa: number;
  shear_slip_um: number;
  normal_deflection_um: number;
  safety_factor: number;
}

export interface DeepVerifySummary {
  fundamental_freq_hz: number;
  recommended_max_accel_mm_s2: number;
  combined_max_deflection_um: number;
  panel_drum_freq_hz: number;
  panel_max_von_mises_mpa: number;
  num_shell_elements: number;
  bed_flatness_error_um?: number;
  bed_first_mode_hz?: number;
  solve_time_ms: number;
}

export interface SignoffCheckItem {
  id: string;
  title: string;
  status: "pass" | "caution" | "fail";
  value: string;
  detail: string;
}

export interface SignoffConfidenceBand {
  nominal: number;
  p05: number;
  p95: number;
  ci90_half_width: number;
  ci90_pct: number;
}

export interface SignoffUncertaintyDriver {
  group_id: string;
  label: string;
  trust_pct: number;
  tier: string;
  overridden: boolean;
  sigma_param_pct: number;
  delta_freq_hz: number;
  delta_accel_mm_s2: number;
  delta_deflection_um: number;
  variance_share_pct: number;
  /** Share of nozzle-bed flex variance (variance_share_pct is the resonance share). */
  deflection_variance_share_pct?: number;
  how_to_tighten: string;
}

export interface SignoffWorkspaceFea {
  grid_n: number;
  coords: number[];
  /** False for architectures whose model ignores XY (delta): the grid repeats the centre solve. */
  xy_position_modeled?: boolean;
  num_fea_solves: number;
  solve_time_ms: number;
  freq_x_grid_hz: number[][];
  freq_y_grid_hz: number[][];
  min_axis_grid_hz: number[][];
  safe_accel_grid_mm_s2: number[][];
  deflection_grid_um: number[][];
  z_sweep: Array<{
    z_rel: number;
    shaper_x_hz: number;
    shaper_y_hz: number;
    min_axis_hz: number;
    safe_accel_mm_s2: number;
    deflection_um: number;
  }>;
  /** Softest XY cell re-solved at the Z extremes (empty when that cell is the centre). */
  worst_xy_z_sweep?: Array<{
    u_rel: number;
    v_rel: number;
    z_rel: number;
    shaper_x_hz: number;
    shaper_y_hz: number;
    min_axis_hz: number;
    safe_accel_mm_s2: number;
    deflection_um: number;
  }>;
  center_min_axis_hz: number;
  center_safe_accel_mm_s2: number;
  worst_case_min_axis_hz: number;
  worst_case_safe_accel_mm_s2: number;
  worst_case_deflection_um: number;
  worst_freq_pos: [number, number, number];
  worst_accel_pos: [number, number, number];
  worst_deflection_pos: [number, number, number];
  worst_freq_drop_pct: number;
  worst_accel_drop_pct: number;
  spatial_spread_pct: number;
}

export interface SignoffUncertaintyReport {
  overall_trust_pct: number;
  num_groups_perturbed: number;
  /** Labels of uncertain groups a max_uncertainty_groups cap left unperturbed. */
  skipped_groups?: string[];
  /** What the parametric band does and does not propagate. */
  coverage_note?: string;
  num_fea_solves: number;
  solve_time_ms: number;
  bands: {
    shaper_x_hz: SignoffConfidenceBand;
    shaper_y_hz: SignoffConfidenceBand;
    min_axis_hz: SignoffConfidenceBand;
    fundamental_freq_hz: SignoffConfidenceBand;
    recommended_max_accel_mm_s2: SignoffConfidenceBand;
    combined_max_deflection_um: SignoffConfidenceBand;
  };
  drivers: SignoffUncertaintyDriver[];
}

export interface DeepVerifyResponse {
  fast_mesh_n: number;
  deep_mesh_n: number;
  fast_bed_mesh_n?: number;
  deep_bed_mesh_n?: number;
  fast_summary: DeepVerifySummary;
  deep_summary: DeepVerifySummary;
  convergence: {
    freq_diff_pct: number;
    deflection_diff_pct: number;
    accel_diff_pct: number;
    converged: boolean;
  };
  deep_simulation: SimulationResponse;
  // Sign-Off Verification superset fields (present from /api/verify/signoff)
  verdict?: "pass" | "caution" | "fail";
  checks?: SignoffCheckItem[];
  total_solve_time_ms?: number;
  total_fea_solves?: number;
  workspace_fea?: SignoffWorkspaceFea;
  uncertainty?: SignoffUncertaintyReport;
  pce_sensitivity?: {
    status: string;
    method?: string;
    max_degree?: number;
    n_samples: number;
    num_fea_solves: number;
    solve_time_ms: number;
    metrics: Record<
      string,
      {
        q2_loo: number;
        total_interaction_share: number;
        ranked_sobol: Array<{
          group_id: string;
          label: string;
          sobol_first: number;
          sobol_total: number;
          sobol_interaction: number;
        }>;
        sobol_pairwise?: Array<{ pair: [string, string]; sobol_ij: number }>;
      }
    >;
  };
}

export interface ModeCauseItem {
  id: string;
  label: string;
  subsystem: SubsystemKey | "drive";
  kind: "stiffness" | "mass";
  share_pct: number;
  est_hz_gain: number;
  detail: string;
}

export interface ToolheadPartModalData {
  id: string;
  name: string;
  stage: string;
  is_structural: boolean;
  source: "cad_3d_recovery" | "stage_fea";
  modal_flex_pct: number;
  kinetic_share_pct: number;
  rel_flex_norm: number;
  disp_norm: number;
}

export interface ToolheadPartStaticData {
  id: string;
  name: string;
  stage: string;
  is_structural: boolean;
  source: "cad_3d_recovery" | "stage_fea";
  material: string;
  mass_g: number;
  stiffness_n_per_mm: number | null;
  compliance_share_pct: number;
  toolhead_share_pct: number;
  local_flex_um: number;
  total_disp_um: number;
  twist_mrad: number;
  stress_mpa: number | null;
  yield_mpa: number | null;
  why_it_hurts: string;
  action_hint: string;
}

export interface ModeShapeData {
  mode_number: number;
  frequency_hz: number;
  dominant_axis: string;
  excited_axis?: string;
  mode_label?: string;
  what_is_shaking?: string;
  how_to_fix?: string;
  severity?: "critical" | "moderate" | "stiff";
  subsystem_share_pct?: {
    toolhead: number;
    gantry: number;
    frame: number;
    bed: number;
  };
  nozzle_whip_ratio?: number;
  toolhead_flop_pct?: number;
  relative_nozzle_bed_amp?: number;
  print_impact_score?: number;
  print_impact_level?: "critical" | "high" | "moderate" | "low";
  dominant_problem_area?: SubsystemKey;
  top_causes?: ModeCauseItem[];
  limiting_axis_share_pct?: number;
  x_axis_share_pct?: number;
  y_axis_share_pct?: number;
  is_limiting_axis_mode?: boolean;
  is_primary_limiting_mode?: boolean;
  toolhead_participation_xyz: [number, number, number];
  nodal_vectors: Record<string, [number, number, number]>;
  nodal_rotations?: Record<string, [number, number, number]>;
  toolhead_part_flex?: ToolheadPartModalData[];
  toolhead_mode_fields?: Record<string, CadIntraPartFieldData>;
  mode_part_fields?: Record<string, IntraPartField>;
  span_modes?: ModeBeltSpanData[];
}

export interface ModeBeltSpanData {
  span_index: number;
  chain_id: string;
  local_span_index: number;
  belt_plane: string;
  branch_id: string;
  span_kind: string;
  f1_hz: number;
  resonance_ratio: number;
  harmonic_amps_norm: number[];
  harmonic_z_amps_norm?: number[];
  harmonic_phases_rad?: number[];
  peak_transverse_amp: number;
  axial_strain_norm: number;
  tension_participation: number;
}

export interface BeltSpanModeSummary {
  span_index: number;
  chain_id: string;
  local_span_index: number;
  belt_plane: string;
  branch_id: string;
  span_kind: string;
  label: string;
  start_pulley_id: string;
  end_pulley_id: string;
  start_mm: [number, number];
  end_mm: [number, number];
  z_mm: number;
  normal_xy: [number, number];
  length_mm: number;
  tension_n: number;
  wave_speed_m_s: number;
  transverse_freqs_hz: number[];
  fundamental_transverse_hz: number;
  first_axial_freq_hz: number;
  coupled_shaper_x_proximity: number;
  coupled_shaper_y_proximity: number;
  near_axis_resonance: boolean;
}

export interface BeltSpanModesData {
  drive_mode: string;
  routing: string;
  pretension_a_n: number;
  pretension_b_n: number;
  linear_mass_g_m: number;
  bending_stiffness_nm2: number;
  damping_ratio: number;
  lowest_span_freq_hz: number;
  lowest_span_label: string;
  spans: BeltSpanModeSummary[];
}

export interface BeltSpanStaticCaseData {
  tension_n: number;
  delta_tension_n: number;
  strain_pct: number;
  stress_mpa: number;
  utilization: number;
  safety_factor: number;
  is_slack: boolean;
}

export interface BeltSpanStaticTensionEntry {
  span_index: number;
  chain_id: string;
  local_span_index: number;
  belt_plane: string;
  branch_id: string;
  span_kind: string;
  label: string;
  start_pulley_id: string;
  end_pulley_id: string;
  length_mm: number;
  pretension_n: number;
  cases: Record<FeaLoadCase, BeltSpanStaticCaseData>;
}

export interface BeltSpanTensionsData {
  drive_mode: string;
  routing: string;
  pretension_a_n: number;
  pretension_b_n: number;
  max_working_tension_n: number;
  ea_a_n: number;
  ea_b_n: number;
  max_tension_n: number;
  min_tension_n: number;
  any_slack: boolean;
  max_utilization: number;
  spans: BeltSpanStaticTensionEntry[];
}

export type ModeShape = ModeShapeData;

export interface IntraPartSubpartInfo {
  name: string;
  label?: string;
  strain_energy_pct?: number;
  max_stress_mpa?: number;
  max_flex_um?: number;
  mean_stress_mpa?: number;
  point_count?: number;
}

export interface IntraPartField {
  source: string;
  asset_id?: string;
  label?: string;
  node_ids?: string[];
  points_mm: [number, number, number][];
  flex_um?: number[];
  stress_mpa?: number[];
  max_flex_um?: number;
  max_stress_mpa?: number;
  flex_norm?: number[];
  strain_norm?: number[];
  subpart_idx?: number[];
  subparts?: Array<string | IntraPartSubpartInfo>;
}

export type CadIntraPartFieldData = IntraPartField;

export interface AccelBottleneckShares {
  frame: number;
  belt: number;
  motor: number;
  bracket: number;
}

export interface BeltSubBreakdownData {
  k_belt_cord_n_per_mm: number;
  k_tooth_mesh_n_per_mm: number;
  k_idler_shaft_n_per_mm: number;
  k_belt_total_n_per_mm: number;
  belt_cord_share_pct: number;
  tooth_mesh_share_pct: number;
  idler_shaft_share_pct: number;
}

export interface OverallLimitingCauseItem {
  id: string;
  label: string;
  category: "belt" | "motor" | "bracket" | "structural" | "mass";
  subsystem: SubsystemKey | "drive";
  share_pct: number;
  est_hz_gain: number;
  est_accel_gain_mm_s2: number;
  detail: string;
}

export interface LimitingMovingMassInfo {
  axis: "X" | "Y";
  mass_g: number;
  label: string;
  est_hz_gain_25pct_lighter: number;
}

export interface LimitingModalSummaryData {
  limiting_axis: "X" | "Y";
  other_axis: "X" | "Y";
  effective_freq_hz: number;
  other_axis_effective_freq_hz: number;
  recommended_shaper: string;
  max_accel_mm_s2: number;
  other_axis_max_accel_mm_s2: number;
  limiting_kind: "structural" | "belt" | "motor" | "bracket";
  limiting_kind_label: string;
  headline: string;
  belt_included_note: string;
  structural_freq_hz: number;
  belt_freq_hz: number;
  motor_freq_hz: number;
  bracket_freq_hz: number;
  drive_freq_hz: number;
  nozzle_whip_amp_ratio?: number;
  primary_structural_mode_number: number;
  primary_structural_mode_label: string;
  primary_structural_mode_freq_hz: number;
  primary_structural_mode_share_pct: number;
  compliance_share_pct: AccelBottleneckShares;
  belt_sub_breakdown?: BeltSubBreakdownData;
  top_overall_causes: OverallLimitingCauseItem[];
  moving_mass_info?: LimitingMovingMassInfo;
}

export interface AccelBottleneckData {
  limiting_axis: "X" | "Y";
  primary_source: "frame" | "belt" | "motor" | "bracket";
  primary_label: string;
  primary_share_pct: number;
  shares_pct: AccelBottleneckShares;
  x_shares_pct: AccelBottleneckShares;
  y_shares_pct: AccelBottleneckShares;
  recommendation: string;
}

export interface ShaperData {
  axis: string;
  effective_freq_hz: number;
  structural_freq_hz: number;
  belt_freq_hz: number;
  motor_freq_hz?: number;
  bracket_freq_hz?: number;
  drive_freq_hz?: number;
  primary_bottleneck?: string;
  compliance_share_pct?: AccelBottleneckShares;
  recommended_shaper: string;
  max_accel_mm_s2: number;
  estimated_ringing_ratio: number;
  klipper_graph?: AxisShaperGraph;
}

export type ShaperRecommendationData = ShaperData;

export interface KlipperShaperCandidate {
  name: string; // "ZV" | "MZV" | "EI" | "2HUMP_EI" | "3HUMP_EI"
  freq_hz: number;
  vibrations_pct: number;
  smoothing: number;
  max_accel_mm_s2: number;
  score: number;
  attenuation_curve: number[];
}

export interface StepResponseData {
  time_ms: number[];
  unshaped: number[];
  shaped: number[];
  overshoot_unshaped_pct: number;
  overshoot_shaped_pct: number;
  settle_time_unshaped_ms: number;
  settle_time_shaped_ms: number;
}

export interface AxisShaperGraph {
  axis: "X" | "Y";
  freqs_hz: number[];
  raw_psd: number[];
  shaped_psd: number[];
  peak_freq_hz: number;
  damping_ratio: number;
  shaper_damping_ratio?: number;
  recommended_shaper: string;
  recommended_freq_hz: number;
  recommended_max_accel_mm_s2: number;
  candidates: KlipperShaperCandidate[];
  step_response?: StepResponseData;
  /** Set when the automatic choice was near one of Klipper's selection thresholds. */
  close_call?: ShaperCloseCall | null;
  /** Firmware whose automatic pick `recommended_shaper` reproduces. */
  shaper_firmware?: string;
  /** How clean this axis's graph is for ZV, and what to try. */
  zv_readiness?: ZvReadiness | null;
}

/** The comparison that came closest to changing Klipper's shaper choice on one axis. */
export interface ShaperCloseCall {
  selected_shaper: string;
  selected_max_accel_mm_s2: number;
  other_shaper: string;
  other_freq_hz: number;
  other_max_accel_mm_s2: number;
  other_vibrations_pct: number;
  /** "displaced": the other shaper was leading and lost; "held_off": it fell short of taking over. */
  relation: "displaced" | "held_off";
  margin_pct: number;
  /** "score": the score / smoothing rule; "zv_vibration": current Klipper hands ZV over when another shaper leaves 10 % less vibration. */
  test?: "score" | "zv_vibration";
}

export type ZvReadinessStatus = "ready" | "close" | "not_ready" | "no_signal";

export interface ZvReadinessPick {
  shaper: string;
  freq_hz: number;
  vibrations_pct: number;
  max_accel_mm_s2: number;
}

export interface ZvReadinessShaperFit {
  freq_hz: number;
  vibrations_pct: number;
  max_accel_mm_s2: number;
}

export interface ZvReadinessMainPeak {
  freq_hz: number;
  damping_ratio: number;
  damping_limit: number;
  too_wide: boolean;
  zv_leftover_share_pct: number;
}

export interface ZvReadinessPeak {
  freq_hz: number;
  height_pct: number;
  freq_ratio: number;
  kind: "near" | "zv_weak_band" | "low" | "high";
  zv_leftover_share_pct: number;
  zv_wins_without?: boolean;
  mzv_margin_without_pct?: number | null;
  /** Simulated graphs only: the unresolved upper mode the model draws (not a particular part). */
  stand_in?: boolean;
}

export interface ZvReadinessAction {
  target: string;
  freq_hz: number | null;
  share_pct: number | null;
  cause: string;
  try: string;
}

/** What stands between one axis's resonance graph and ZV (`printsim.fea.shaper_readiness`). */
export interface ZvReadiness {
  status: ZvReadinessStatus;
  summary: string;
  firmware: string;
  /** What this firmware does with the result. Absent when there is no signal. */
  firmware_note?: string;
  legacy_pick?: string | null;
  firmware_pick?: ZvReadinessPick | null;
  zv?: ZvReadinessShaperFit | null;
  mzv?: ZvReadinessShaperFit | null;
  accel_gain_pct?: number | null;
  mzv_margin_pct?: number | null;
  main_peak?: ZvReadinessMainPeak | null;
  peaks?: ZvReadinessPeak[];
  only_main_peak?: { zv_wins: boolean; mzv_margin_pct: number | null } | null;
  floor_share_pct?: number | null;
  /** Ordered, most important first. Absent when there is no signal. */
  actions?: ZvReadinessAction[];
}

export interface ParetoPointData {
  id: string;
  label: string;
  changes: string[];
  total_cost_usd: number | null;
  known_subtotal_usd?: number;
  safe_max_accel_mm_s2: number;
  nozzle_deflection_um: number;
  fundamental_freq_hz: number;
  max_flow_mm3_s: number;
  total_mass_kg: number;
  composite_score: number;
  feasible?: boolean;
  failed_constraints?: string[];
  spec?: PrinterSpecData;
}

export interface ParetoOptResponse {
  backend: string;
  evaluations: number;
  population_size: number;
  generations: number;
  baseline: ParetoPointData;
  pareto_front: ParetoPointData[];
  unpriced_feasible_count?: number;
}

export interface ToolpathSegment {
  index: number;
  layer_index: number;
  source_line?: number | null;
  start_mm: [number, number, number];
  end_mm: [number, number, number];
  is_extrusion: boolean;
  peak_speed_mm_s: number;
  volumetric_flow_mm3_s: number;
  peak_volumetric_flow_mm3_s?: number;
  ringing_severity: number;
  ringing_entry_um?: number;
  ringing_visible_length_mm?: number;
  underextrusion_start_mm?: number;
  underextrusion_length_mm?: number;
  cooling_warning?: boolean;
  corner_smoothing_um?: number;
  defects?: string[];
  defect:
    | "ok"
    | "travel"
    | "ringing"
    | "smoothing"
    | "underextrusion"
    | "step_skip"
    | "belt_slip"
    | "infeasible_motion"
    | "cooling";
}

export interface GeometryExtrusionFillingData {
  id: string;
  name: string;
  short_name: string;
  bonded: boolean;
  added_mass_kg: number;
  damping_ratio: number;
  color_hex: string;
  notes: string;
}

export interface GeometryGantryBracketsData {
  material_id: string;
  name: string;
  short_name: string;
  youngs_modulus_gpa: number;
  hdt_c: number;
  creep_tension_limit_n: number;
  cnc_machined: boolean;
  kit_cost_usd: number;
  carriage_mass_delta_g: number;
  color_hex: string;
  hardware_kit?: string;
  hardware_kit_requested?: string;
  hardware_kit_label?: string;
  xy_joints?: string;
  xy_joints_requested?: string;
  xy_joints_label?: string;
  xy_joints_stiffness_model?: string;
  xy_joints_dressed_pair_mass_g?: number | null;
  cad_backed?: boolean;
  cad_xy_fea_active?: boolean;
  cad_stiffness_n_per_mm?: number | null;
  cad_assets?: Record<string, CadGantryStationAsset>;
}

export interface GeometryLinearRailsData {
  x_rail_profile: string;
  y_rail_profile: string;
  rail_material: string;
  x_rail_mount: XRailMountType;
  y_rail_mount: YRailMountType;
  dual_x_rails: boolean;
  rail_quality?: RailQualityType;
  x_rail_width_mm: number;
  x_rail_height_mm: number;
  y_rail_width_mm: number;
  y_rail_height_mm: number;
  x_beam_span_mm?: number | null;
  rear_gantry_bar?: {
    end_inset_mm: number;
    y_offset_mm: number;
    length_mm: number;
  } | null;
  x_beam_ei_y_boost_pct: number;
  x_beam_ei_z_boost_pct: number;
  x_beam_gj_boost_pct?: number;
  x_rail_newmark_gamma?: number;
  cf_rail_mounting?: string;
  x_beam_insert_mass_g?: number;
  y_rail_ei_x_boost_pct: number;
  total_rail_mass_g: number;
  x_carriage_block_mass_g?: number;
  x_carriage_block_delta_g?: number;
  x_carriage_k_rad_n_per_um?: number;
  x_carriage_k_rx_nm_rad?: number;
  x_carriage_k_ry_nm_rad?: number;
  y_carriage_block_mass_g?: number;
  y_carriage_block_delta_g?: number;
  y_carriage_k_rx_nm_rad?: number;
}

export interface ZRailGeometryData {
  id: string;
  start_mm: [number, number, number];
  end_mm: [number, number, number];
  profile_id: string;
  carriage_z_mm: number;
  normal: [number, number, number];
  start_node_id?: string | null;
  end_node_id?: string | null;
  carriage_node_id?: string | null;
}

export interface ZLeadscrewGeometryData {
  id: string;
  kind: "leadscrew" | "ballscrew" | "belt";
  mechanism_id: string;
  start_mm: [number, number, number];
  end_mm: [number, number, number];
  nut_z_mm: number;
  motor_pos_mm: [number, number, number];
  diameter_mm: number;
  start_node_id?: string | null;
  end_node_id?: string | null;
  nut_node_id?: string | null;
}

export interface ToolheadStageStiffnessesData {
  rail_carriage_n_per_mm?: number;
  backplate_only_n_per_mm?: number;
  carriage_mount_n_per_mm?: number;
  body_n_per_mm?: number;
  hotend_clamp_n_per_mm?: number;
  hotend_total_n_per_mm?: number;
  combined_toolhead_n_per_mm?: number;
}

export interface CadSuperelementSummary {
  id: string;
  category: string;
  asset_id: string;
  name: string;
  element_type: string;
  num_elements: number;
  port_stiffness_n_per_mm: { kx: number; ky: number; kz: number };
  port0_mm?: [number, number, number] | null;
  port1_mm?: [number, number, number] | null;
  visual_url?: string | null;
  cad_trust_pct?: number;
}

export interface ToolheadStructureGeometryData {
  body_construction?: ToolheadConstructionType | null;
  construction_mass_delta_g?: number;
  carriage_mount_material: string;
  body_material: string;
  hotend_mount_material: string;
  carriage_plate_thickness_mm?: number;
  body_wall_thickness_mm?: number;
  hotend_mount_thickness_mm?: number;
  thickness_mass_delta_g?: number;
  /** Mass a metal X-carriage mount adds to (or takes from) the weighed toolhead; 0 when not applied. */
  carriage_mount_mass_delta_g?: number;
  carriage_mount_mass_basis?:
    | "printed_as_weighed"
    | "cnc_carriage_swapped"
    | "mass_entered_by_hand"
    | "printed_carriage_mass_unknown"
    | "cnc_carriage_not_modelled";
  printed_carriage_mass_g?: number | null;
  cnc_carriage_mass_g?: number | null;
  hotend_mass_g?: number;
  toolhead_body_mass_g?: number;
  assembled_toolhead_mass_g?: number;
  effective_cog_offset_mm?: [number, number, number];
  accessory_mass_delta_g?: number;
  nozzle_shield_mode?: "stock" | "microwaved" | "none";
  nozzle_shield_options?: Array<"stock" | "microwaved" | "none">;
  hotend_preset_id: string | null;
  hotend_mount_style: string;
  hotend_stiffness_n_per_mm: number;
  hotend_overall_length_mm: number;
  stage_stiffnesses_n_per_mm?: ToolheadStageStiffnessesData;
  use_cad_superelements?: boolean;
  use_hotend_bottom_brace?: boolean;
  cad_hotend_brace_available?: boolean;
  cad_toolhead_self_contained?: boolean;
  cad_split_carriage_compatible?: boolean;
  cad_hotend_self_contained?: boolean;
  cad_hotend_braced?: boolean;
  cad_superelements_active?: CadSuperelementSummary[];
  hotend_visual_glb_url?: string | null;
  toolhead_visual_glb_url?: string | null;
  carriage_mount_visual_glb_url?: string | null;
  /** Drawing datums of the CAD toolhead, from its asset manifest (no per-toolhead literals in the Studio). */
  toolhead_visual_ports_mm?: {
    port0_mm: [number, number, number];
    port1_mm: [number, number, number];
    /** Toolheads that re-seat the hotend so the nozzle lands on a fixed datum (StealthBurner). */
    hotend_seat?: { nozzle_datum_z_mm: number; port1_z_max_mm?: number } | null;
    /** Yaw to apply to the standalone hotend GLB for this toolhead (deg about CAD Z). */
    hotend_yaw_deg?: number;
  } | null;
  /** Where the backend expects the CAD toolhead and nozzle to be drawn (mm from the X-beam axis node). */
  visual_placement?: {
    toolhead_asset_id: string;
    x_rail_mount: string;
    port0_from_xbeam_axis_mm: [number, number, number];
    port1_cad_mm: [number, number, number];
    port1_mm: [number, number, number];
    hotend_mount_from_xbeam_axis_mm: [number, number, number];
    hotend_drop_mm: number;
    hotend_yaw_deg: number;
    drawn_nozzle_from_xbeam_axis_mm: [number, number, number];
    solved_nozzle_from_xbeam_axis_mm: [number, number, number];
    drawn_minus_solved_nozzle_mm: [number, number, number];
  } | null;
  /** Onboard cooling fan layout & Steiner inertia summary from the toolhead manifest. */
  cooling_fans?: {
    active: boolean;
    source?: string;
    asset_id?: string | null;
    count: number;
    total_mass_g: number;
    part_cooling_mass_g?: number;
    heatsink_mass_g?: number;
    inertia_about_cog_kg_cm2?: [number, number, number];
    items: Array<{
      id: string;
      name: string;
      role: string;
      form_factor: string;
      printdb_id?: string | null;
      mass_g: number;
      size_mm?: number;
      pos_asset_mm: [number, number, number];
      beam_offset_mm: [number, number, number];
      mount_stiffness_n_per_mm: number;
      is_polymer_mount: boolean;
      mesh_names: string[];
      inertia_about_cog_kg_cm2?: [number, number, number];
    }>;
  } | null;
}

export interface ToolheadFlexSubCause {
  id: string;
  label: string;
  share_pct?: number;
  stiffness_n_per_mm?: number | null;
  severity?: "critical" | "high" | "moderate" | "low" | string;
  detail?: string;
  action_hint?: string;
}

export interface ToolheadFlexBreakdownData {
  rail_and_xbeam_pct: number;
  carriage_and_body_pct: number;
  hotend_and_nozzle_pct: number;
  effective_tip_stiffness_n_per_mm: number;
  hotend_stiffness_n_per_mm: number;
  carriage_mount_stiffness_n_per_mm: number;
  dominant_flex_source:
    | "rail_xbeam"
    | "carriage_body"
    | "rail_carriage"
    | "toolhead_body"
    | "hotend_nozzle";
  rail_carriage_pct?: number;
  toolhead_body_pct?: number;
  rail_carriage_stiffness_n_per_mm?: number;
  body_stiffness_n_per_mm?: number;
  effective_cog_offset_mm?: [number, number, number];
  nozzle_drop_mm?: number;
  assembled_mass_g?: number;
  sub_causes?: ToolheadFlexSubCause[];
}

export interface GeometryMassSummaryData {
  frame_mass_kg: number;
  total_mass_kg: number;
  x_moving_mass_g: number;
  y_moving_mass_g: number;
  x_beam_mass_g?: number;
  x_rail_mass_g?: number;
  x_backer_mass_g?: number;
  y_carriage_joints_mass_g?: number;
  estimated_material_cost_usd: number;
}

export interface GeometryData {
  architecture: string;
  drive_mode?: "2wd" | "awd";
  double_shear_pulleys?: boolean;
  extrusion_filling?: GeometryExtrusionFillingData;
  gantry_brackets?: GeometryGantryBracketsData;
  linear_rails?: GeometryLinearRailsData;
  panels?: {
    enabled: boolean;
    mounting: string;
    material_id: string;
    material_name: string;
    thickness_mm: number;
    color_hex: string;
    faces?: Partial<
      Record<
        "rear" | "left" | "right" | "top",
        {
          material_id: string;
          material_name: string;
          thickness_mm: number;
          color_hex: string;
        }
      >
    >;
    top_panel?: boolean;
    bolted_to_gantry?: boolean;
    is_flying_gantry?: boolean;
    effective_shear_gt_kn_mm?: number;
    buckling_factor?: number;
    areal_mass_kg_m2?: number;
    total_panel_mass_kg?: number;
    spacer_mode?: PanelSpacerMode;
    spacer_material_id?: string;
    spacer_material_name?: string;
    spacer_color_hex?: string;
    spacer_nominal_mm?: number;
    spacer_effective_mm?: number;
    spacer_compression?: number;
    spacer_mass_g?: number;
    spacer_standoff_od_mm?: number;
    spacer_bolt_pitch_mm?: number;
  };
  gantry_top_clearance_mm?: number;
  trident_backbone?: {
    enabled: boolean;
    active: boolean;
    material_name: string;
    thickness_mm: number;
    mass_kg: number;
    cost_usd: number;
    z_thrust_boost_factor: number;
    notes: string;
  };
  top_brace?: {
    id: string;
    active: boolean;
    label: string;
    material_name: string;
    thickness_mm: number;
    flange_width_mm: number;
    cutout_w_mm: number;
    cutout_d_mm: number;
    mass_kg: number;
    cost_usd: number;
  };
  front_brace?: {
    id: string;
    active: boolean;
    label: string;
    material_name: string;
    thickness_mm: number;
    flange_width_mm: number;
    header_height_mm: number;
    skirt_height_mm: number;
    cutout_w_mm: number;
    cutout_h_mm: number;
    mass_kg: number;
    cost_usd: number;
  };
  frame_dims_mm: [number, number, number];
  frame_outer_dims_mm?: [number, number, number];
  build_volume_mm: [number, number, number];
  build_origin_mm: [number, number, number];
  bed_size_mm: [number, number];
  bed_center_mm: [number, number, number];
  bed_node_id?: string;
  bed_frame_node_id?: string;
  bed_mount_type?: BedMountType;
  bed_z_drive?: string;
  bed_subframe_style?: string;
  feet_type?: FrameFeetType;
  bench_surface?: BenchSurfaceType;
  suspension?: {
    line: string;
    length_mm: number;
    line_tension_n: number;
    lines: { anchor_mm: [number, number, number]; attach_mm: [number, number, number]; attach_node_id: string; anchor_node_id: string }[];
  } | null;
  ballast_mass_kg?: number;
  ballast_location?: FrameBallastLocationType;
  bed_support_points_mm?: [number, number, number][];
  bed_mount_points_mm?: [number, number, number][];
  bed_subframe_z_mm?: number;
  bed_mount_anchor_nodes?: string[];
  z_rails?: ZRailGeometryData[];
  z_leadscrews?: ZLeadscrewGeometryData[];
  accelerometer_source?: {
    configured: AccelerometerSourceType | string;
    resolved: AccelerometerSourceType | string;
  };
  probe_mount?: GeometryProbeMountData | null;
  extruder?: GeometryExtruderData | null;
  board_mount?: GeometryBoardMountData | null;
  umbilical?: GeometryUmbilicalData | null;
  cpap_hose?: GeometryCpapHoseData | null;
  toolhead_structure?: ToolheadStructureGeometryData;
  frame_bracing?: {
    type: string;
    active: boolean;
    cad_count: number;
    cad_asset_id: string | null;
    cad_asset_name?: string;
    unit_mass_g?: number;
    unit_cost_usd?: number;
    element_type?: string;
    num_elements?: number;
    kr_inplane_nm_rad?: number;
    kr_torsion_nm_rad?: number;
    corner_kr_inplane_nm_rad?: number;
    corner_kr_torsion_nm_rad?: number;
    cad_mass_kg: number;
    flat_bar_mass_kg: number;
    shell_mass_kg?: number;
    total_mass_kg: number;
    cost_usd: number;
    brace_bolts?: Array<{
      id: string;
      kind: "tslot" | "pivot" | "center";
      position_mm: [number, number, number];
      normal_vec: [number, number, number];
    }>;
    visuals: Array<{
      id: string;
      kind: string;
      asset_id: string;
      visual_glb_url: string;
      origin_m: [number, number, number];
      basis_x: [number, number, number];
      basis_y: [number, number, number];
      basis_z: [number, number, number];
      node_a: string;
      node_b: string;
    }>;
  };
  x_beam_visual?: {
    asset_id: string;
    visual_glb_url: string;
    length_mm: number;
  } | null;
  x_rail_visual?: {
    asset_id: string;
    visual_glb_url: string;
    length_mm: number;
  } | null;
  y_rail_visual?: {
    asset_id: string;
    visual_glb_url: string;
    length_mm: number;
  } | null;
  z_rail_visual?: {
    asset_id: string;
    visual_glb_url: string;
    length_mm: number;
  } | null;
  carriage_visuals?: {
    x?: { asset_id: string; visual_glb_url: string; port1_z_mm: number } | null;
    y?: { asset_id: string; visual_glb_url: string; port1_z_mm: number } | null;
    z?: { asset_id: string; visual_glb_url: string; port1_z_mm: number } | null;
  } | null;
  toolhead_node_id: string;
  nozzle_node_id?: string;
  toolhead_cog_node_id?: string;
  /** Rail-height node where the toolhead body leaves the carriage mount (`toolhead_chassis`, else the CoG node) */
  toolhead_junction_node_id?: string;
  cog_offset_mm?: [number, number, number];
  nozzle_offset_mm?: [number, number, number];
  nozzle_offset_actual_mm?: [number, number, number];
  toolhead_rel_pos?: [number, number, number];
  position_ref?: "gantry" | "nozzle" | string;
  nozzle_bed_pos_mm?: [number, number, number];
  gantry_xy_mm?: [number, number] | null;
  gantry_xy_requested_mm?: [number, number] | null;
  nozzle_world_mm?: [number, number, number] | null;
  mount_material?: string;
  toolhead_envelope_mm: [number, number, number];
  nodes: GeometryNode[];
  members: GeometryMember[];
  panel_mesh_n?: number;
  shell_panels?: ShellPanelGeometryData[];
  panel_spacer_elements?: PanelSpacerElementData[];
  mass_summary: GeometryMassSummaryData;
  /** Exact CoreXY belt path in the machine frame (null for other architectures). */
  belt_paths?: BeltPathsData | null;
}

// ---------------------------------------------------------------------------
// CoreXY belt paths (`belt_paths_to_dict`, src/printsim/geometry/belt_path.py)
// ---------------------------------------------------------------------------

export interface BeltPathPulleyData {
  id: string;
  role: string;
  station: string;
  /** What the pulley rides on: the frame, the gantry (moves in Y) or the toolhead (moves in X and Y). */
  body: "fixed" | "gantry" | "toolhead";
  center_mm: [number, number];
  radius_mm: number;
  /** +1 counter-clockwise, -1 clockwise, 0 clamp */
  winding: number;
  belt_contact: string;
}

export interface BeltPathSpanData {
  branch_id: string;
  start_mm: [number, number];
  end_mm: [number, number];
  length_mm: number;
}

export interface BeltPathArcData {
  pulley_id: string;
  center_mm: [number, number];
  radius_mm: number;
  start_rad: number;
  /** Signed sweep; the sign is the pulley's winding. */
  sweep_rad: number;
}

export interface BeltPathChainData {
  /** "A" | "B" for 2WD loops, "A1".."B2" for AWD branches */
  chain_id: string;
  belt_plane: string;
  z_mm: number;
  terminal_drive: boolean;
  pulleys: BeltPathPulleyData[];
  spans: BeltPathSpanData[];
  arcs: BeltPathArcData[];
  path_length_mm: number;
}

export interface CapstanVisualData {
  media_kind: "epdm" | "tpu" | "steel_band" | "wire_rope" | "fiber_braid";
  core: string;
  cable_diameter_mm: number;
  band_width_mm: number;
  drum_diameter_mm: number;
  active_drum_length_mm: number;
  wrap_turns: number;
  groove_style: string;
  reducer_enabled: boolean;
  reducer_ratio: number;
  input_pinion_diameter_mm: number;
  output_drum_diameter_mm: number;
}

export interface BeltPathsData {
  routing: string;
  drive_mode: string;
  ref_toolhead_xy_mm: [number, number];
  chains: BeltPathChainData[];
  capstan_visual?: CapstanVisualData | null;
}

// ---------------------------------------------------------------------------
// Time-domain belt drive simulation (`POST /api/belt-sim`, src/printsim/fea/belt_drive_sim.py)
// ---------------------------------------------------------------------------

export type BeltSimScenario = "corner" | "line" | "shaker" | "gcode";

export interface BeltSimSpanSummary {
  label: string;
  chain: string;
  branch: string;
  length_mm: number;
  tension_min_n: number;
  tension_max_n: number;
  tension_mean_n: number;
  slack_pct: number;
  flap_shapes: number;
  flap_peak_um: number;
  flap_main_freq_hz: number | null;
  flap_f1_at_rest_hz: number | null;
}

export interface BeltSimRunSummary {
  mode: "full" | "lumped";
  nozzle_error_peak_um: number;
  nozzle_error_peak_during_move_um: number;
  ringing_peak_after_move_um: number | null;
  ringing_rms_after_move_um: number | null;
  min_span_tension_n: number;
  max_span_tension_n: number;
  any_slack: boolean;
  spans: BeltSimSpanSummary[];
  yaw_peak_mrad?: number;
  yaw_steady_mrad?: number;
  predicted_100mm_diag_skew_mm?: number;
}

export interface BeltSimResponse {
  scenario: BeltSimScenario;
  trajectory: {
    label: string;
    duration_ms: number;
    move_end_ms: number | null;
    speed_mm_s?: number;
    accel_mm_s2?: number;
    leg_mm?: number;
    [key: string]: string | number | boolean | null | undefined;
  };
  belt: {
    pretension_n: number;
    linear_mass_g_m: number;
    ea_at_pretension_n: number;
    bending_stiffness_nm2: number;
    damping_ratio: number;
  };
  motor: { stiffness_nm_rad: number; damping_nms_rad: number };
  layout: BeltPathsData;
  loop_length_across_bed_mm: Record<string, { min_mm: number; max_mm: number; spread_mm: number }>;
  /** Model spans in model order (S of them); `frames` and `full_series` index spans in this order. */
  spans: Array<{
    label: string;
    chain: string;
    branch: string;
    length_mm: number;
    z_mm: number;
    flap_shapes: number;
  }>;
  full: BeltSimRunSummary;
  lumped?: BeltSimRunSummary;
  comparison?: { nozzle_error_peak_delta_um: number; ringing_rms_delta_um: number | null };
  yaw_enabled?: boolean;
  static_skew?: {
    tension_mismatch_pct: number;
    racking_torque_nm: number;
    k_yaw_mechanical_nm_rad: number;
    k_yaw_with_belts_nm_rad: number;
    skew_angle_mrad: number;
    square_size_mm: number;
    diagonal_skew_mm: number;
  };
  full_series?: {
    t_ms: number[];
    cmd_xy_mm: [number, number][];
    xy_mm: [number, number][];
    error_xy_um: [number, number][];
    /** [S][n] */
    tension_n: number[][];
    /** [S][n] */
    flap_mid_um: number[][];
    yaw_mrad?: number[];
  };
  lumped_series?: { t_ms: number[]; error_xy_um: [number, number][] };
  frames?: {
    t_ms: number[];
    /** Toolhead offset from the layout's reference position (mm); the gantry moves by the Y part only. */
    offset_mm: [number, number][];
    /** [F][S][2] */
    span_start_mm: [number, number][][];
    /** [F][S][2] */
    span_end_mm: [number, number][][];
    /** [F][S][K] flap shape amplitudes (µm) */
    modes_um: number[][][];
    /** [F][S] */
    tension_n: number[][];
  };
  runtime_s: { full: number; lumped?: number };
  dt_us: number;
}

/** UI scenario choices (the slow shaker and G-code scenarios are CLI/API only). */
export type BeltSimScenarioChoice = "corner" | "line_x" | "line_y";

/** A belt simulation result as the Studio keeps it: the response plus what it was run for. */
export interface BeltSimRun {
  result: BeltSimResponse;
  scenarioChoice: BeltSimScenarioChoice;
  /** JSON of the spec it was run on, to tell when the design has changed since. */
  specKey: string;
}

export interface SuperelementStaticMetrics {
  id: string;
  part_group_id: string;
  mass_g: number;
  flex_xy_um: number;
  flex_x_um: number;
  flex_y_um: number;
  flex_gravity_um: number;
  twist_xy_mrad: number;
  twist_x_mrad: number;
  twist_y_mrad: number;
  twist_gravity_mrad: number;
  force_xy_n: number;
  force_x_n: number;
  force_y_n: number;
  force_gravity_n: number;
  moment_xy_nm: number;
  moment_x_nm: number;
  moment_y_nm: number;
  moment_gravity_nm: number;
}

export interface StaticFeaData {
  gravity_sag_toolhead_um: number;
  accel_deflection_x_um: number;
  accel_deflection_y_um: number;
  structural_flex_x_um?: number;
  structural_flex_y_um?: number;
  combined_max_deflection_um: number;
  nozzle_absolute_deflection_um?: number;
  bed_deflection_um?: number;
  beam_center_deflection_um?: number;
  nozzle_twist_amplification_pct?: number;
  nozzle_twist_angle_mrad?: number;
  toolhead_stiffness_x_n_per_mm: number;
  toolhead_stiffness_y_n_per_mm: number;
  toolhead_stiffness_z_n_per_mm: number;
  toolhead_flex_breakdown?: ToolheadFlexBreakdownData;
  toolhead_parts?: ToolheadPartStaticData[];
  toolhead_part_fields?: Record<string, CadIntraPartFieldData>;
  part_fields?: Record<string, IntraPartField>;
  max_von_mises_mpa: number;
  panel_max_von_mises_mpa?: number;
  peak_stress_part_label?: string;
  top_flex_explanation?: string;
  min_safety_factor: number;
  peak_inertial_force_x_n: number;
  peak_inertial_force_y_n: number;
  nodal_displacements_mm: Record<string, [number, number, number]>;
  nodal_displacements_x_mm?: Record<string, [number, number, number]>;
  nodal_displacements_y_mm?: Record<string, [number, number, number]>;
  nodal_displacements_xy_mm?: Record<string, [number, number, number]>;
  /** Node rotation vectors [rx, ry, rz] (mrad, backend axes) for the same load cases as the displacement maps */
  nodal_rotations_mrad?: Record<string, [number, number, number]>;
  nodal_rotations_x_mrad?: Record<string, [number, number, number]>;
  nodal_rotations_y_mrad?: Record<string, [number, number, number]>;
  nodal_rotations_xy_mrad?: Record<string, [number, number, number]>;
  shell_panel_stresses?: ShellPanelStressData[];
  spacer_max_stress_mpa?: number;
  spacer_max_shear_um?: number;
  spacer_strain_energy_pct?: number;
  panel_spacer_stresses?: PanelSpacerStressData[];
  superelement_metrics?: Record<string, SuperelementStaticMetrics>;
  member_stresses: Array<{
    member_id: string;
    role: string;
    axial_force_n: number;
    max_bending_moment_nm: number;
    von_mises_mpa: number;
    yield_mpa: number;
    safety_factor: number;
    utilization: number;
    governing_accel_xy?: [number, number] | null;
  }>;
  belt_span_tensions?: BeltSpanTensionsData | null;
}

export type StaticFEAResult = StaticFeaData;

export interface AdxlNozzleAxisDiagnostic {
  carriage_peak_hz: number;
  nozzle_peak_hz: number;
  nozzle_to_carriage_ratio: number;
  carriage_recommended_shaper: string;
  carriage_recommended_freq_hz: number;
  carriage_max_accel_mm_s2: number;
  nozzle_recommended_shaper: string;
  nozzle_recommended_freq_hz: number;
  nozzle_max_accel_mm_s2: number;
  carriage_raw_psd: number[];
  nozzle_damping_ratio?: number;
  nozzle_raw_psd?: number[];
  sensor_secondary_peak_hz?: number | null;
  has_significant_divergence: boolean;
}

export interface ModalFeaData {
  fundamental_freq_hz: number;
  nozzle_pitch_twist_freq_hz?: number;
  panel_drum_freq_hz?: number;
  frame_damping_ratio?: number;
  recommended_max_accel_mm_s2: number;
  worst_print_mode_number?: number;
  accel_bottleneck?: AccelBottleneckData;
  limiting_modal_summary?: LimitingModalSummaryData;
  shaper_x: ShaperData | null;
  shaper_y: ShaperData | null;
  shaper_graphs?: { x: AxisShaperGraph; y: AxisShaperGraph };
  mounting_dynamics?: MountingDynamics | null;
  belt_dynamics?: BeltDynamics | null;
  belt_span_modes?: BeltSpanModesData | null;
  adxl_vs_nozzle_diagnostic?: {
    x: AdxlNozzleAxisDiagnostic;
    y: AdxlNozzleAxisDiagnostic;
    accelerometer_source?: AccelerometerSourceType | string;
    board_preset_id?: string;
    board_mount_type?: ToolheadBoardMountType | string | null;
    board_resonance_hz?: number | null;
    pcb_artifact_detected?: boolean;
  };
  modes: ModeShapeData[];
}

export type MotorVelocityLimitSource = "motor_voltage" | "linear_motor_rating" | "linear_motor_thrust";

export interface KinematicsData {
  architecture: string;
  drive_mode?: string;
  drive_type?: DriveType;
  xy_motor_count?: number;
  build_volume_liters: number;
  frame_volume_liters: number;
  packaging_efficiency_pct: number;
  max_motor_rpm: number;
  available_torque_at_vmax_nm: number;
  required_torque_x_nm: number;
  required_torque_y_nm: number;
  torque_safety_margin: number;
  max_safe_accel_motor_mm_s2: number;
  step_skip_risk: boolean;
  belt_peak_tension_n: number;
  belt_slip_risk: boolean;
  belt_center_slack_load_share?: number;
  belt_worst_slack_load_share?: number;
  belt_min_slack_tension_n?: number;
  belt_teeth_in_mesh?: number;
  belt_span_unloading_risk?: boolean;
  belt_tooth_jump_risk?: boolean;
  foc_uncompensated_vel_lag_um?: number | null;
  foc_vel_ff_accel_lag_um?: number | null;
  capstan?: {
    active: boolean;
    is_capstan_media: boolean;
    reducer_enabled: boolean;
    reduction_ratio: number;
    effective_motor_radius_mm: number;
    drive_drum_effective_diam_mm: number;
    drive_efficiency_pct: number;
    extra_motor_inertia_g_cm2: number;
    traction_safety_margin: number;
    traction_slip_risk: boolean;
    clamp_residual_tension_n: number;
    backlash_um: number;
    drum?: {
      drum_root_diam_mm: number;
      effective_diam_mm: number;
      cable_diam_mm: number;
      groove_pitch_mm: number;
      axial_travel_mm: number;
      active_drum_length_mm: number;
      lead_distance_mm: number;
      fleet_angle_deg: number;
      fleet_angle_limit_deg: number;
      fleet_angle_risk: boolean;
      mu_eff: number;
      wrap_turns: number;
      termination: string;
      wrap_stiffness_n_per_mm: number;
      traction_slip_force_n: number;
      clamp_relief_ratio: number;
      d_over_d_ratio: number;
      min_d_over_d_ratio: number;
      outer_wire_bending_stress_mpa: number;
      bend_fatigue_risk: boolean;
      drum_mass_g: number;
      drum_inertia_g_cm2: number;
      plastic_drum_creep_risk: boolean;
    };
    reducer?: {
      reduction_ratio: number;
      input_pinion_diam_mm: number;
      output_drum_diam_mm: number;
      stage1_cable_type: string;
      stage1_cable_diam_mm: number;
      stage1_ea_n: number;
      stage1_pretension_n: number;
      stage1_free_span_mm: number;
      stage1_wrap_turns: number;
      stage1_mu_eff: number;
      stage1_dual_cable: boolean;
      efficiency_pct: number;
      torsional_stiffness_nm_per_rad: number;
      linear_stiffness_n_per_mm: number;
      pinion_inertia_g_cm2: number;
      output_drum_inertia_g_cm2: number;
      extra_motor_inertia_g_cm2: number;
      assembly_mass_g: number;
      stage1_slip_force_n: number;
      stage1_required_force_n: number;
      stage1_traction_margin: number;
      stage1_slip_risk: boolean;
      stage1_unloading_risk: boolean;
      stage1_pinion_d_over_d: number;
      stage1_min_d_over_d: number;
      stage1_outer_wire_stress_mpa: number;
      stage1_pinion_fatigue_risk: boolean;
      backlash_um: number;
    };
  } | null;
  belt_pluck_freq_150mm_hz?: number;
  belt_max_working_tension_n?: number;
  belt_overtension_risk?: boolean;
  shaft_bending_risk?: boolean;
  frame_belt_preload_n?: number;
  motor_run_current_a?: number;
  motor_rms_current_a?: number;
  motor_winding_axis?: "X" | "Y" | "XY" | null;
  motor_rated_current_a?: number;
  motor_insulation_class?: string;
  motor_stiffness_n_per_mm?: number;
  belt_stiffness_n_per_mm?: number;
  bracket_material?: string;
  bracket_stiffness_n_per_mm?: number;
  bracket_creep_risk?: boolean;
  custom_bracket_active?: boolean;
  custom_bracket_label?: string;
  drive_stiffness_n_per_mm?: number;
  motor_voltage_efficiency_pct?: number;
  motor_heat_w_each?: number;
  motor_est_temp_c?: number;
  motor_max_winding_temp_c?: number;
  motor_thermal_risk?: boolean;
  motor_overcurrent_risk?: boolean;
  tooth_mesh_stiffness_n_per_mm?: number;
  idler_shaft_stiffness_n_per_mm?: number;
  idler_shaft_deflection_um?: number;
  bearing_play_um?: number;
  bracket_modulus_retention_pct?: number;
  belt_routing?: BeltRoutingType;
  steel_core_fatigue_risk?: boolean;
  belt_bend_fatigue_risk?: boolean;
  belt_creep_risk?: boolean;
  belt_min_pulley_teeth?: number;
  belt_min_back_idler_mm?: number;
  belt_back_idler_mm?: number;
  belt_body_material?: string;
  belt_thermal_retention_pct?: number;
  belt_label?: string;
  belt_validation_tier?: BeltValidationTier;
  belt_theoretical_summary?: string;
  belt_practical_issues?: string[];
  pulley_circumference_mm?: number;
  vfa_belt_tooth_speed_range_mm_s?: number[];
  motor_max_accel_x_mm_s2?: number;
  motor_max_accel_y_mm_s2?: number;
  motor_max_accel_mm_s2?: number;
  belt_max_accel_mm_s2?: number;
  belt_max_accel_x_mm_s2?: number | null;
  belt_max_accel_y_mm_s2?: number | null;
  motor_max_velocity_mm_s?: number;
  motor_velocity_limit_axis?: "X" | "Y" | null;
  motor_velocity_limit_source?: MotorVelocityLimitSource;
  required_thrust_x_n?: number;
  required_thrust_y_n?: number;
  shaper_l1_accel_factor?: number;
  rail_friction_x_n?: number;
  rail_friction_y_n?: number;
  delta_workspace_valid: boolean;
}

export interface MotionLimitsData {
  shaper_max_accel_mm_s2: number;
  stock_shaper_max_accel_mm_s2?: number;
  motor_max_accel_mm_s2: number;
  belt_max_accel_mm_s2: number;
  achievable_max_accel_mm_s2: number;
  stock_achievable_max_accel_mm_s2?: number;
  accel_limiting_factor: "motor" | "shaper" | "belt";
  is_stalled?: boolean;
  stall_reason?: string | null;
  motor_max_velocity_mm_s: number;
  flow_max_velocity_mm_s: number;
  configured_max_velocity_mm_s: number;
  configured_max_accel_mm_s2: number;
  speed_limiting_factor: MotorVelocityLimitSource | "hotend_flow";
  motor_velocity_limit_axis?: "X" | "Y" | null;
  motor_velocity_limit_source?: MotorVelocityLimitSource;
  shaper_l1_accel_factor: number;
  kalico_stretch_applied?: boolean;
  kalico_stretch_disclaimer?: string | null;
  idealized_subsystems?: string[];
}

export interface ThermalStructuralReport {
  chamber_temp_c: number;
  delta_t_k: number;
  gantry_bimetallic_bow_um: number;
  gantry_backer_reduction_pct: number;
  gantry_bow_direction?: "toward_rail" | "away_from_rail" | "neutral" | string;
  bed_target_temp_c: number;
  bed_mount_type: string;
  bed_gradient_bow_um: number;
  bed_buckling_taco_um: number;
  frame_z_drift_um: number;
  bracket_modulus_retention_pct: number;
  bracket_tg_warning: boolean;
  x_beam_modulus_retention_pct?: number;
  x_beam_shear_retention_pct?: number;
  x_beam_tg_warning?: boolean;
  x_beam_has_tg?: boolean;
  total_thermal_z_error_um: number;
  rail_newmark_gamma: number;
  rail_carriage_roll_nm_per_rad: number;
  rail_carriage_radial_n_per_um: number;
  motor_mount_temp_c?: number;
  bearing_temp_c?: number;
  bearing_cte_clearance_um?: number;
  bearing_cte_pressfit_warning?: boolean;
  toolhead_belt_cog_z_offset_mm?: number;
  toolhead_nozzle_y_lever_mm?: number;
  toolhead_x_roll_warning?: boolean;
}

export interface ChamberCpapReport {
  chamber_heater_id: string;
  chamber_heater_power_w: number;
  chamber_insulation_mm: number;
  enclosure_ua_w_per_k: number;
  chamber_steady_temp_c: number;
  chamber_heatup_time_60c_s: number | null;
  cpap_blower_id: string;
  cpap_hose_id_mm: number;
  cpap_pwm_pct: number;
  cpap_effective_pwm_pct: number;
  cpap_hose_flow_factor: number;
  cpap_delivered_dm3_s: number;
  cpap_delivered_cfm: number;
  cpap_exhaust_temp_rise_c: number;
  cpap_outlet_air_temp_c: number;
  cpap_hose_moving_mass_g: number;
  kalico_shared_duct_active: boolean;
  cpap_cooling_notes: string[];
}

export interface WorkspaceFRFData {
  grid_n: number;
  u_coords: number[];
  v_coords: number[];
  freq_x_grid_hz: number[][];
  freq_y_grid_hz: number[][];
  min_axis_freq_grid_hz: number[][];
  xy_cross_coupling_grid_pct: number[][];
  center_freq_hz: number;
  min_freq_hz: number;
  max_freq_hz: number;
  worst_corner_drop_pct: number;
  is_spatial_spread_pct?: number;
  max_cross_coupling_pct: number;
  reflected_rotor_mass_g: number;
  drive_type: string;
  midband_instability_risk: boolean;
  foc_stability_risk?: boolean;
  foc_min_phase_margin_deg?: number | null;
  foc_min_gain_margin_db?: number | null;
}

export interface ZigzagTraceData {
  ideal_x_mm: number[];
  ideal_y_mm: number[];
  actual_x_mm: number[];
  actual_y_mm: number[];
  unshaped_x_mm: number[];
  unshaped_y_mm: number[];
  perp_error_um: number[];
}

export interface TimeDomainMetrologyData {
  corner_rounding_um: number;
  corner_overshoot_um: number;
  ringing_peak_to_peak_um: number;
  ringing_unshaped_um: number;
  ringing_reduction_pct: number;
  ringing_decay_mm: number;
  printed_path_error_um?: number;
  shaper_path_smoothing_um?: number;
  cross_track_error_um?: number;
  along_track_lag_um?: number;
  corner_trace: {
    ideal_x_mm: number[];
    ideal_y_mm: number[];
    actual_x_mm: number[];
    actual_y_mm: number[];
    unshaped_x_mm: number[];
    unshaped_y_mm: number[];
    shaped_cmd_x_mm?: number[];
    shaped_cmd_y_mm?: number[];
    wall_dist_mm?: number[];
    wall_dev_unshaped_um?: number[];
    wall_dev_shaped_um?: number[];
  };
  zigzag_path_error_um?: number;
  zigzag_shaper_smoothing_um?: number;
  zigzag_residual_ringing_um?: number;
  zigzag_unshaped_ringing_um?: number;
  zigzag_trace?: ZigzagTraceData;
  ballbar_radius_mm: number;
  ballbar_speed_mm_s: number;
  circularity_gxy_um: number;
  mean_radial_lag_um: number;
  quadrant_glitch_um: number;
  ballbar_angles_deg: number[];
  ballbar_radial_error_um: number[];
}

export interface RCSAData {
  sensor_peak_freq_hz: number;
  nozzle_tip_peak_freq_hz: number;
  nozzle_to_sensor_amp_ratio: number;
  hotend_bending_stiffness_n_per_mm: number;
  whip_risk: boolean;
  warning_message: string;
}

export interface SensitivityEntryData {
  hz_per_100g: number;
  hz_per_usd: number;
  stiffness_sens_hz: number;
  mass_sens_hz: number;
  compliance_share_pct: number;
  heat_score: number;
  heat_score_compliance?: number;
  heat_score_modal?: number;
  heat_score_mass?: number;
}

export interface LumpedMassSensitivityData {
  heat_score?: number;
  heat_score_compliance?: number;
  heat_score_modal?: number;
  heat_score_mass?: number;
  hz_per_100g: number;
  mass_sens_hz: number;
}

export interface SubsystemBreakdownEntry {
  id: string;
  label: string;
  compliance_share_pct: number;
  modal_stiff_hz: number;
  modal_mass_hz: number;
  severity: "critical" | "high" | "moderate" | "low";
}

export interface SensitivityStiffenTarget {
  id: string;
  role: string;
  label?: string;
  why_it_hurts?: string;
  est_hz_gain?: number;
  hz_per_usd: number;
  compliance_share_pct: number;
  action_hint: string;
}

export interface SensitivityLightenTarget {
  id: string;
  role: string;
  label?: string;
  why_it_hurts?: string;
  hz_gain_per_100g_saved?: number;
  hz_per_100g: number;
  mass_sens_hz: number;
  action_hint: string;
}

export interface SensitivityData {
  summary_diagnosis?: string;
  member_sensitivities: Record<string, SensitivityEntryData>;
  panel_bay_sensitivities: Record<string, SensitivityEntryData>;
  lumped_mass_sensitivities?: Record<string, LumpedMassSensitivityData>;
  subsystem_breakdown?: Record<SubsystemKey, SubsystemBreakdownEntry>;
  primary_problem_subsystem?: SubsystemKey;
  top_stiffen_targets: SensitivityStiffenTarget[];
  top_lighten_targets: SensitivityLightenTarget[];
  part_group_sensitivities?: Record<string, SensitivityStiffenTarget>;
}

export interface BedPlateFeaData {
  grid_nx: number;
  grid_ny: number;
  grid_x_rel: number[];
  grid_y_rel: number[];
  mount_points_rel: [number, number][];
  z_gravity_um: number[];
  z_thermal_um: number[];
  z_total_um: number[];
  mode1_shape_z: number[];
  gravity_sag_um: number;
  thermal_peak_to_valley_um: number;
  taco_buckling_um: number;
  total_flatness_error_um: number;
  mount_settlement_um?: number;
  rigid_tilt_um?: number;
  plate_flatness_um?: number;
  probe_center_deflection_um: number;
  probe_corner_deflection_um: number;
  plate_first_mode_hz: number;
  plate_first_mode_type: "elastic_drum" | "mount_bounce" | "cantilever_flap";
  plate_modes_hz: number[];
  mesh_bed_leveling_required: boolean;
  first_layer_risk: "low" | "moderate" | "high" | "critical";
  summary: string;
}

export interface WeightShaperGainItem {
  id: string;
  label: string;
  current_mass_g: number;
  example_cut_g: number;
  hz_per_100g: number;
  est_hz_gain: number;
  est_accel_gain_mm_s2: number;
  affects_axis: "X" | "Y" | "XY";
  note: string;
}

export interface WeightShaperGainsSummary {
  limiting_axis: "X" | "Y";
  limiting_shaper_hz: number;
  limiting_max_accel_mm_s2: number;
  limiting_moving_mass_g: number;
  total_potential_cut_g: number;
  total_potential_hz_gain: number;
  total_potential_accel_gain_mm_s2: number;
  items: WeightShaperGainItem[];
}

export type PrintPreviewMode = "configured" | "recommended" | "stress";

export interface PrintPreviewLimits {
  mode: PrintPreviewMode;
  source: "benchmark" | "gcode";
  accel_mm_s2: number;
  speed_mm_s: number;
  flow_mm3_s: number | null;
  peak_accel_mm_s2: number;
}

export interface VirtualPrintReport {
  limits?: PrintPreviewLimits | null;
  total_time_s: number;
  quality_score_status?: string;
  toolpath_intervals_approximate?: boolean;
  total_moves: number;
  extrusion_moves: number;
  layer_count: number;
  filament_used_mm: number;
  filament_used_g: number;
  avg_print_speed_mm_s: number;
  peak_print_speed_mm_s: number;
  peak_volumetric_flow_mm3_s: number;
  max_ringing_severity: number;
  max_ringing_amplitude_um?: number;
  ringing_length_mm?: number;
  ringing_visible_threshold_um?: number;
  x_ring_decay_90_mm?: number;
  y_ring_decay_90_mm?: number;
  corner_smoothing_limit_um?: number;
  corner_exceedances?: Record<string, number>;
  underextrusion_length_mm?: number;
  max_corner_smoothing_um?: number;
  underextrusion_segments: number;
  ringing_segments: number;
  smoothing_segments?: number;
  step_skip_segments: number;
  belt_slip_segments?: number;
  cooling_warning_layers: number;
  out_of_bounds_issues: string[];
  print_quality_score: number;
  segments: ToolpathSegment[];
}

export interface PoseClearanceData {
  has_pose_collision: boolean;
  min_clearance_mm: number;
  clearances_mm: Record<string, number>;
  issues: string[];
  nozzle_bed_mm: [number, number, number];
  nozzle_world_mm: [number, number, number];
  nozzle_offset_mm: [number, number, number];
  gantry_xy_mm: [number, number];
  gantry_xy_requested_mm: [number, number];
  gantry_clamped_mm: number;
}

export interface SimulationResponse {
  printer_name: string;
  architecture: string;
  spec: PrinterSpecData;
  yaml_text: string;
  scores: {
    structural: number;
    dynamics: number;
    thermal: number;
    print_quality: number;
    efficiency: number;
    composite: number;
  };
  diagnostics: string[];
  geometry: GeometryData;
  collision: {
    has_collision: boolean;
    clearance_x_mm: number;
    clearance_y_mm: number;
    clearance_z_mm: number;
    issues: string[];
    pose_clearance?: PoseClearanceData | null;
  };
  static_fea: StaticFeaData;
  modal_fea: ModalFeaData;
  kinematics: KinematicsData;
  motion_limits?: MotionLimitsData;
  bom_total_cost_usd?: number | null;
  bom_known_subtotal_usd?: number;
  bom_unpriced_items?: string[];
  breakeven_unpriced_budget_usd?: number | null;
  bom_total_mass_kg?: number;
  ab_uncertainty?: PairedAbUncertaintyReport | null;
  thermal_structural?: ThermalStructuralReport;
  bed_plate_fea?: BedPlateFeaData | null;
  workspace_frf?: WorkspaceFRFData;
  time_domain_metrology?: TimeDomainMetrologyData;
  rcsa?: RCSAData;
  sensitivity?: SensitivityData;
  weight_shaper_gains?: WeightShaperGainsSummary;
  thermal: {
    filament_id: string;
    filament_name: string;
    glass_transition_c: number;
    target_temp_c: number;
    hotend_max_temp_c?: number;
    target_exceeds_hotend_rating?: boolean;
    heatup_time_215c_s: number | null;
    target_temp_reachable?: boolean;
    heatup_status?: "reached" | "timeout" | "unreachable";
    bed_heatup_time_100c_s: number | null;
    bed_heatup_status?: "reached" | "timeout" | "unreachable";
    bed_target_temp_c?: number;
    bed_filament_target_temp_c?: number;
    steady_heat_loss_w: number;
    printing_heat_loss_w?: number;
    heatbreak_thermal_resistance_k_w: number;
    cold_side_temp_c: number;
    heat_creep_risk: boolean;
    max_volumetric_flow_mm3_s: number;
    flow_limiting_factor: string;
    nozzle_type?: string;
    melt_exit_temp_c?: number;
    melt_exit_core_temp_c?: number;
    nozzle_tip_temp_c?: number;
    melt_quality_flow_limit_mm3_s?: number;
    extruder_force_flow_limit_mm3_s?: number;
    heater_power_flow_limit_mm3_s?: number;
    heater_duty_at_max_flow_pct?: number;
    transient_burst_flow_mm3_s?: number;
    air_gap_length_mm?: number;
    extrusion_efficiency_at_max_pct?: number;
    melt_channel_geometry?: string;
    nozzle_style?: string;
    silicone_sock?: string;
    heater_type?: string;
    max_linear_speed_02x04_mm_s: number;
    extruder_pressure_margin: number;
    max_overhang_deg: number;
    bridge_sag_40mm_mm: number;
    heatup_curve: Array<{ time_s: number; temp_c: number }>;
    axial_profile: Array<{ z_mm: number; temp_c: number; zone: string }>;
    push_force_curve?: Array<{
      flow_mm3_s: number;
      push_force_n: number;
      pressure_mpa: number;
      melt_exit_temp_c?: number;
      melt_exit_core_temp_c?: number;
      nozzle_tip_temp_c?: number;
      air_gap_mm?: number;
      heater_duty_pct?: number;
      extrusion_efficiency_pct?: number;
      viscous_heating_k?: number;
    }>;
    chamber_cpap?: ChamberCpapReport;
  };
  virtual_print: VirtualPrintReport;
  pressure_advance?: PressureAdvanceReport | null;
  effective_model_params?: EffectiveModelParamsData;
  model_confidence?: ModelConfidenceReport;
  /** Kalico belt-stretch compensation per axis; null without the advanced analysis. */
  kalico_usable_accel?: KalicoUsableAccelReport | null;
  /** Other modes by bed position and gantry racking; null without the advanced analysis. */
  axis_modes_by_position?: AxisModesByPosition | null;
  /** Simulated Shake&Tune diagnostics: COMPARE_BELTS, AXES_MAP, sensor vs nozzle, and active issues. */
  shaketune_diagnostics?: ShakeTuneDiagnosticsData | null;
  /** FEA-driven part-by-part printed-part slicer recommendations. */
  print_settings_recommendations?: PrintSettingsRecommendations | null;
  toolhead_accessories_fea?: ToolheadAccessoriesFEAData | null;
}

export type ToolheadBoardPresetType =
  | "none"
  | "board_36"
  | "board_42"
  | "nitehawk_sb"
  | "nitehawk_36"
  | "ebb36"
  | "ebb42"
  | "sb2209_can"
  | "fly_sht36_v3"
  | "nozzle_adxl";

export type ToolheadBoardMountType =
  | "auto"
  | "rear_nema14_standoff"
  | "rear_nema17_standoff"
  | "sb_cowl_internal"
  | "top_bracket"
  | "cnc_mount";

export type ToolheadBoardMountStyle =
  | "rigid_cnc"
  | "printed_standoffs"
  | "flexible_clip"
  | "loose_screw";

export type UmbilicalType =
  | "none"
  | "standard"
  | "usb_umbilical"
  | "can_umbilical"
  | "cpap_15mm"
  | "cpap_18mm"
  | "water_cooled"
  | "custom";

export type UmbilicalSupportType =
  | "none"
  | "nitinol_wire"
  | "piano_wire"
  | "pug"
  | "pg7_gland"
  | "badge_retractor"
  | "bungee_cord"
  | "flex_boom";

export type CpapSupportType =
  | "none"
  | "coroute_umbilical"
  | "badge_retractor"
  | "bungee_cord"
  | "flex_boom";

export interface CpapSupportCatalogItem {
  id: CpapSupportType;
  name: string;
  short_name: string;
  moving_mass_factor?: number;
  whip_stiffness_delta_n_per_m?: number;
  whip_damping_factor?: number;
  suspension_kind?: "badge_retractor" | "bungee_cord" | "flex_boom";
  notes?: string;
}

export type UmbilicalRubbingType =
  | "none"
  | "x_beam"
  | "frame_panel"
  | "gantry_belt";

export type ConduitEntryWallType =
  | "auto"
  | "rear_center"
  | "rear_left"
  | "rear_right"
  | "top_center"
  | "top_rear"
  | "left_side"
  | "right_side"
  | "rear_bottom";

export type ConduitSimModeType = "simple" | "detailed";

export interface ConduitEntryWallCatalogItem {
  id: ConduitEntryWallType;
  name: string;
  short_name: string;
  notes?: string;
}

export interface ToolheadBoardSpecData {
  preset_id: ToolheadBoardPresetType;
  mass_g?: number;
  cog_offset_mm?: [number, number, number];
  sensor_offset_mm?: [number, number, number];
  mount_type?: ToolheadBoardMountType;
  mount_style?: ToolheadBoardMountStyle;
  mount_stiffness_n_per_mm?: number;
  sensor_angle_error_deg?: number;
  stationary_noise_mm_s2?: number;
}

export interface MachineIssuesSpecData {
  belt_tension_mismatch_pct?: number;
  umbilical_rubbing?: UmbilicalRubbingType;
  loose_toolhead_board?: number;
  tap_play_um?: number;
  loose_pulley_grub_screw?: number;
  gantry_racking_mm?: number;
  binding_rail_n?: number;
}

export interface ToolheadBoardCatalogItem {
  id: ToolheadBoardPresetType;
  name: string;
  short_name: string;
  asset_id?: string | null;
  mass_g: number;
  cog_offset_mm: [number, number, number];
  sensor_offset_mm: [number, number, number];
  default_mount_type?: ToolheadBoardMountType;
  compatible_mount_types?: ToolheadBoardMountType[];
  compatible_toolheads?: string[];
  mount_style: ToolheadBoardMountStyle;
  mount_stiffness_n_per_mm: number;
  sensor_angle_error_deg: number;
  stationary_noise_mm_s2: number;
  notes?: string;
}

export interface ToolheadBoardMountTypeItem {
  id: ToolheadBoardMountType;
  name: string;
  short_name: string;
  asset_id?: string | null;
  mass_g: number;
  mount_stiffness_n_per_mm: number;
  is_polymer?: boolean;
  damping_ratio?: number;
  compatible_boards?: string[];
  compatible_toolheads?: string[];
  notes?: string;
}

export interface GeometryProbeMountData {
  probe_id: ZProbeType | string;
  probe_family: string;
  is_eddy_variant: boolean;
  onboard_accel?: string | null;
  adxl_source_id?: AccelerometerSourceType | null;
  probe_asset_id?: string | null;
  probe_visual_glb_url?: string | null;
  mount_asset_id?: string | null;
  mount_visual_glb_url?: string | null;
  mount_name?: string;
  is_integrated_chassis?: boolean;
  is_polymer_mount?: boolean;
  compatible?: boolean;
  probe_mass_g: number;
  mount_mass_g: number;
  total_added_mass_g: number;
  mount_stiffness_n_per_mm: number;
  y_offset_from_nozzle_mm: number;
  nozzle_recess_z_mm: number;
  mount_base_offset_mm: [number, number, number];
  probe_mount_offset_mm: [number, number, number];
  coil_offset_mm: [number, number, number];
  adxl_offset_mm: [number, number, number];
  adxl_rel_nozzle_mm: [number, number, number];
  connector_exit_offset_mm: [number, number, number];
}

export interface GeometryBoardMountData {
  active: boolean;
  preset_id: ToolheadBoardPresetType | string;
  mount_type_configured: ToolheadBoardMountType | string;
  mount_type: ToolheadBoardMountType | string;
  mount_style: ToolheadBoardMountStyle | string;
  board_asset_id?: string | null;
  board_visual_glb_url?: string | null;
  mount_asset_id?: string | null;
  mount_visual_glb_url?: string | null;
  board_compatible?: boolean;
  mount_compatible?: boolean;
  compatible?: boolean;
  compatibility_warnings?: string[];
  mount_mass_g: number;
  mount_added_mass_g: number;
  mount_stiffness_n_per_mm: number;
  is_polymer_mount?: boolean;
  mount_base_offset_mm: [number, number, number];
  mount_yaw_deg?: number;
  board_offset_mm: [number, number, number];
  adxl_offset_mm: [number, number, number];
  umbilical_exit_offset_mm: [number, number, number];
  strain_relief_offset_mm: [number, number, number];
}

export type ExtruderPresetType =
  | "auto"
  | "sherpa_mini"
  | "sherpa_micro"
  | "orbiter_v2"
  | "galileo_2_g2sa"
  | "vz_hextrudort_cnc"
  | "lgx_lite_v2"
  | "cw2_integrated"
  | "monolith_worm_integrated"
  | "bambu_h2s_integrated"
  | "bowden_remote";

export interface ExtruderCatalogItem {
  id: ExtruderPresetType | string;
  name: string;
  short_name: string;
  asset_id?: string | null;
  printdb_id?: string | null;
  motor_id?: string | null;
  mass_g: number;
  gear_ratio: number;
  max_push_force_n: number;
  notes?: string;
}

export interface GeometryExtruderData {
  active: boolean;
  preset_id: ExtruderPresetType | string;
  configured_preset_id: ExtruderPresetType | string;
  name: string;
  short_name: string;
  asset_id?: string | null;
  visual_glb_url?: string | null;
  has_integrated_extruder_mesh: boolean;
  mass_g: number;
  gear_ratio: number;
  motor_id?: string | null;
  extruder_base_offset_mm: [number, number, number];
  stepper_rear_face_offset_mm?: [number, number, number] | null;
  filament_inlet_offset_mm: [number, number, number];
  umbilical_tie_offset_mm: [number, number, number];
}

export interface GeometryUmbilicalData {
  active: boolean;
  type: UmbilicalType | string;
  support: UmbilicalSupportType | string;
  gland_kind?: "pug" | "pg7_gland" | null;
  sheath_kind: string;
  connection_style?: string;
  connection_label?: string;
  corouted_with_cpap?: boolean;
  coroute_side_sign?: number;
  clip_points_mm?: [number, number, number][];
  clip_fracs?: number[];
  suspension?: {
    active: boolean;
    kind: "badge_retractor" | "bungee_cord" | "flex_boom" | string;
    label: string;
    frame_anchor_mm: [number, number, number];
    cable_clip_mm: [number, number, number];
    cable_clip_frac: number;
    tension_n: number;
    spring_stiffness_n_per_m: number;
    cord_length_mm: number;
    boom_points_mm?: [number, number, number][];
  } | null;
  strain_relief_stiffness_n_per_mm?: number;
  outer_diameter_mm: number;
  sheath_ei_nm2: number;
  effective_mass_g: number;
  anchors_mm?: {
    toolhead_exit_mm: [number, number, number];
    strain_relief_mm: [number, number, number];
    frame_entry_mm: [number, number, number];
    frame_entry_normal?: [number, number, number];
    entry_wall?: ConduitEntryWallType | string;
  } | null;
  path_points_mm: [number, number, number][];
  arc_length_mm: number;
  min_bend_radius_mm: number | null;
  min_recommended_bend_radius_mm: number;
  apex_z_mm: number | null;
  min_z_mm: number | null;
  fundamental_whip_hz: number | null;
  clearances_mm: {
    x_beam: number;
    rear_panel: number;
    top_panel: number;
    side_panel: number;
    gantry_belt: number;
    min_overall: number;
  };
  detected_rubbing_mode: UmbilicalRubbingType | string;
  configured_rubbing_mode: UmbilicalRubbingType | string;
  rubbing?: UmbilicalRubbingType | string;
  contact_warnings: string[];
}

export interface GeometryCpapHoseData {
  active: boolean;
  support?: CpapSupportType | string;
  is_free?: boolean;
  suspension?: {
    active: boolean;
    kind: "badge_retractor" | "bungee_cord" | "flex_boom" | string;
    label: string;
    frame_anchor_mm: [number, number, number];
    hose_clip_mm: [number, number, number];
    hose_clip_frac: number;
    tension_n: number;
    spring_stiffness_n_per_m: number;
    cord_length_mm: number;
    boom_points_mm?: [number, number, number][];
  } | null;
  blower_id: string;
  blower_name?: string | null;
  collar_style?: string | null;
  collar_label?: string | null;
  collar_stiffness_n_per_mm?: number;
  hose_id_mm: number;
  outer_diameter_mm: number;
  hose_ei_nm2: number;
  linear_mass_kg_m: number;
  effective_mass_g: number;
  anchors_mm?: {
    toolhead_inlet_mm: [number, number, number];
    frame_entry_mm: [number, number, number];
    frame_entry_normal?: [number, number, number];
    entry_wall?: ConduitEntryWallType | string;
    inlet_launch_dir: [number, number, number];
  } | null;
  path_points_mm: [number, number, number][];
  arc_length_mm: number;
  min_bend_radius_mm: number | null;
  min_recommended_bend_radius_mm: number;
  apex_z_mm: number | null;
  min_z_mm: number | null;
  fundamental_whip_hz: number | null;
  clearances_mm: {
    x_beam: number;
    rear_panel: number;
    top_panel: number;
    side_panel: number;
    gantry_belt: number;
    min_overall: number;
  };
  contact_warnings: string[];
}

export interface FlexibleConduitFEAData {
  active: boolean;
  n_nodes?: number;
  rest_points_mm?: [number, number, number][];
  static_disp_x_mm?: [number, number, number][];
  static_disp_y_mm?: [number, number, number][];
  static_disp_gravity_mm?: [number, number, number][];
  segment_stress_mpa?: number[];
  peak_stress_mpa?: number;
  yield_stress_mpa?: number;
  safety_factor?: number;
  max_deflection_mm?: number;
  toolhead_reaction_force_n?: number;
  toolhead_reaction_torque_nmm?: number;
  whip_modes_hz?: number[];
  fundamental_whip_hz?: number | null;
  fundamental_mode_vectors?: [number, number, number][];
  modal_path_vectors?: [number, number, number][][];
}

export interface CantileverAccessoryFEAData {
  active: boolean;
  label?: string;
  fundamental_freq_hz?: number;
  mode_freqs_hz?: number[];
  damping_ratio?: number;
  mount_stiffness_n_per_mm?: number;
  peak_stress_mpa?: number;
  yield_stress_mpa?: number;
  safety_factor?: number;
  static_disp_mount_um?: [number, number, number];
  static_disp_body_um?: [number, number, number];
  static_rot_body_mrad?: [number, number, number];
  static_rel_body_um?: number;
  static_rel_tip_um?: number;
  static_tip_z_error_um?: number;
  peak_transmissibility?: number;
  modal_mount_disp?: [number, number, number][];
  modal_mount_rot?: [number, number, number][];
  modal_body_disp?: [number, number, number][];
  modal_body_rot?: [number, number, number][];
}

export interface CoolingFanFEAData extends CantileverAccessoryFEAData {
  id: string;
  name: string;
  role: string;
  form_factor: string;
  printdb_id?: string | null;
  mass_g: number;
  pos_asset_mm?: [number, number, number];
  beam_offset_mm?: [number, number, number];
  inertia_about_cog_kg_cm2?: [number, number, number];
  mesh_names?: string[];
}

export interface CoolingFansFEASummary {
  active: boolean;
  count: number;
  total_mass_g: number;
  lowest_freq_hz?: number | null;
  max_static_rel_um?: number;
  peak_stress_mpa?: number;
  min_safety_factor?: number;
  max_transmissibility?: number;
  inertia_about_cog_kg_cm2?: [number, number, number];
  items: CoolingFanFEAData[];
}

export interface ToolheadAccessoriesFEAData {
  toolhead_board?: CantileverAccessoryFEAData;
  eddy_probe?: CantileverAccessoryFEAData;
  umbilical?: FlexibleConduitFEAData;
  cpap_hose?: FlexibleConduitFEAData;
  cooling_fans?: CoolingFansFEASummary;
}

export interface ToolheadBoardMountStyleItem {
  id: ToolheadBoardMountStyle;
  name: string;
  short_name: string;
  stiffness_mult: number;
  damping_ratio?: number;
  notes?: string;
}

export interface UmbilicalTypeCatalogItem {
  id: UmbilicalType;
  name: string;
  short_name: string;
  mass_g: number;
  whip_stiffness_n_per_m?: number;
  whip_damping_ratio?: number;
  notes?: string;
}

export interface UmbilicalSupportCatalogItem {
  id: UmbilicalSupportType;
  name: string;
  short_name: string;
  mass_delta_g: number;
  whip_stiffness_delta_n_per_m?: number;
  whip_damping_delta?: number;
  notes?: string;
}

export interface UmbilicalRubbingCatalogItem {
  id: UmbilicalRubbingType;
  name: string;
  short_name: string;
  friction_x_n: number;
  friction_y_n: number;
  stick_slip_noise_mm_s2: number;
  notes?: string;
}

export interface MachineIssueDefinitionItem {
  id: keyof MachineIssuesSpecData;
  label: string;
  unit: string;
  kind: "float" | "enum";
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  default: number | string;
  shaketune_symptoms: string;
  fix_hint: string;
}

export interface ShakeTunePairedPeak {
  label: string;
  source: string;
  freq_a_hz: number;
  freq_b_hz: number;
  delta_hz: number;
  amp_a?: number;
  amp_b?: number;
}

export interface ShakeTuneCompareBeltsData {
  architecture: string;
  freqs_hz: number[];
  belt_a_psd: number[];
  belt_b_psd: number[];
  similarity_pct: number;
  power_balance_figure: number;
  mechanical_health_index: number;
  health_band: string;
  paired_peaks: ShakeTunePairedPeak[];
  tension_a_n: number;
  tension_b_n: number;
  pluck_a_hz: number;
  pluck_b_hz: number;
  n_paired_peaks: number;
}

export interface ShakeTuneAxesMapContributor {
  source: string;
  noise_mm_s2: number;
  detail: string;
}

export interface ShakeTuneAxesMapData {
  stationary_noise_xyz_mm_s2: [number, number, number];
  motion_noise_mm_s2: number;
  motion_noise_status: "fine" | "high" | "too_high" | string;
  motion_noise_label: string;
  angle_error_x_deg: number;
  angle_error_y_deg: number;
  noise_contributors: ShakeTuneAxesMapContributor[];
}

export interface ShakeTuneAxisSensorVsNozzle {
  sensor_peak_hz: number;
  sensor_secondary_peak_hz: number | null;
  sensor_shaper: string;
  sensor_shaper_freq_hz: number;
  sensor_max_accel_mm_s2: number;
  nozzle_peak_hz: number;
  nozzle_shaper: string;
  nozzle_shaper_freq_hz: number;
  nozzle_max_accel_mm_s2: number;
  nozzle_ringing_with_sensor_shaper_pct: number;
  residual_spectrum_source?: "nozzle" | "sensor_proxy" | "unavailable";
  shaper_pulled_by_pcb_peak: boolean;
}

export interface ShakeTuneSensorVsNozzleData {
  accelerometer_source?: AccelerometerSourceType | string;
  accelerometer_source_configured?: AccelerometerSourceType | string;
  board_preset_id: string;
  board_mount_type?: ToolheadBoardMountType | string | null;
  board_mount_style: string;
  board_resonance_hz: number | null;
  effective_mount_stiffness_n_per_mm: number | null;
  pcb_artifact_detected: boolean;
  rcsa_whip_ratio: number | null;
  x: ShakeTuneAxisSensorVsNozzle;
  y: ShakeTuneAxisSensorVsNozzle;
}

export interface ShakeTuneActiveIssue {
  id: string;
  label: string;
  severity: "critical" | "warning" | "info" | string;
  value: number | string;
  unit: string;
  observed_effect: string;
  shaketune_symptoms: string;
  fix_hint: string;
}

export interface ShakeTuneDiagnosticsData {
  compare_belts: ShakeTuneCompareBeltsData;
  axes_map: ShakeTuneAxesMapData;
  sensor_vs_nozzle: ShakeTuneSensorVsNozzleData;
  active_issues: ShakeTuneActiveIssue[];
  symptom_summary: string[];
}

export interface PressureAdvanceCurvePoint {
  flow_mm3_s: number;
  filament_speed_mm_s: number;
  advance_mm: number;
  pressure_advance_s: number;
}

export interface PressureAdvanceReport {
  filament_id: string;
  extruder_type: "direct_drive" | "bowden" | string;
  reference_flow_mm3_s: number;
  reference_filament_speed_mm_s: number;
  push_force_at_reference_n: number;
  pressure_advance_s: number;
  pressure_advance_tangent_s: number;
  system_compliance_um_per_n: number;
  filament_column_compliance_um_per_n: number;
  bowden_tube_compliance_um_per_n: number;
  melt_compliance_um_per_n: number;
  system_stiffness_n_per_mm: number;
  melt_bulk_modulus_mpa: number;
  melt_bulk_modulus_source: string;
  stored_filament_compression_mm: number;
  ooze_volume_mm3: number;
  depressurization_time_s: number;
  bowden_slack_mm: number;
  min_retraction_mm: number;
  reference_accel_mm_s2: number;
  pa_extruder_velocity_spike_mm_s: number;
  column_buckling_load_n: number;
  straight_column_valid: boolean;
  advance_curve: PressureAdvanceCurvePoint[];
  warnings: string[];
}

export type ViewMode =
  | "assembly"
  | "fea_stress"
  | "modal"
  | "belts"
  | "sensitivity"
  | "toolpath"
  | "solid_part"
  | "topology";

export type FeaLoadCase = "xy" | "x" | "y" | "gravity";

export type CompareMode = "last" | "baseline";

export type ModalColorMode = "relative" | "global";

export type ModalScaleMode = "impact" | "shape";

export interface StudioStatePayload {
  client_id: string;
  active_preset_id: string | null;
  view_mode: ViewMode;
  selected_mode_idx: number;
  fea_load_case: FeaLoadCase;
  fea_scale: number;
  sensitivity_lens: string;
  modal_color_mode: string;
  toolhead_rel_pos: [number, number, number];
  filament_id: string;
  inspected_part_id: string | null;
  spec: PrinterSpecData | null;
  /** What the viewport drew (web/src/viewport/sceneState.ts); the backend checks it against the model */
  scene_state?: unknown;
}

export interface StudioCaptureSnapshotCommand {
  id: string;
  type: "capture_snapshot";
  frames?: number;
  delay_ms?: number;
}

export interface StudioUpdateStateCommand {
  id: string;
  type: "update_state";
  spec?: PrinterSpecData | null;
  view_mode?: ViewMode | null;
  selected_mode_idx?: number | null;
  fea_load_case?: FeaLoadCase | null;
  fea_scale?: number | null;
  toolhead_rel_pos?: [number, number, number] | null;
  filament_id?: string | null;
  sensitivity_lens?: AdjointLens | null;
  modal_color_mode?: ModalColorMode | null;
}

export type StudioCommand = StudioCaptureSnapshotCommand | StudioUpdateStateCommand;

export interface StudioCommandsResponse {
  commands: StudioCommand[];
}

export interface StudioSnapshotPayload {
  command_id: string;
  client_id: string;
  view_mode: ViewMode;
  selected_mode_idx: number;
  frames_base64: string[];
}

export interface PrintUpgradePayoff {
  upgradeLabel: string;
  printName: string;
  before_time_s: number;
  after_time_s: number;
  added_cost_usd: number | null;
}

export type ApplyPrinterSpec = (spec: PrinterSpecData, changeLabel?: string, printPayoff?: PrintUpgradePayoff) => void;

export interface SimulationInputs {
  filamentId: string;
  toolheadRelPos: [number, number, number];
  panelMeshN: number;
  gcodeText: string;
}

export interface HistorySnapshot extends SimulationInputs {
  sim: SimulationResponse;
  bom: PrinterBOMResponse | null;
  spec: PrinterSpecData;
  label: string | null;
  /** Estimate for the upgrade that advanced the build from this snapshot. */
  printPayoff?: PrintUpgradePayoff;
}

export interface AdxlAxisCalibrationData {
  axis: "X" | "Y";
  source_format: "klipper_psd_csv" | "raw_accel_csv";
  freqs_hz: number[];
  measured_psd_norm: number[];
  simulated_psd_norm: number[];
  measured_peak_hz: number;
  simulated_peak_hz: number;
  peak_delta_hz: number;
  peak_error_pct: number;
  measured_damping_ratio: number;
  simulated_damping_ratio: number;
  measured_shaper: string;
  measured_shaper_freq_hz: number;
  measured_max_accel_mm_s2: number;
  simulated_shaper: string;
  simulated_shaper_freq_hz: number;
  simulated_max_accel_mm_s2: number;
  spectral_correlation: number;
  spectral_frac?: number;
  spectral_band_nrmse?: number;
  frac_band_hz?: [number, number];
  sample_count: number;
  diagnostics: string[];
  /** ZV readiness of the measured graph, read from the CSV the way SHAPER_CALIBRATE reads it. */
  zv_readiness?: ZvReadiness | null;
  /** Column SHAPER_CALIBRATE fits ("psd_xyz", "psd_x+psd_y+psd_z", or "sum of accelerometer axes"). */
  measured_psd_column?: string;
  /** True when the PSD was divided by frequency here; false when the CSV already was. */
  measured_psd_divided_by_frequency?: boolean;
}

export interface AdxlCalibrationResponse {
  printer_name: string;
  axes: Partial<Record<"X" | "Y", AdxlAxisCalibrationData>>;
  overall_summary: string;
  recommended_adjustments: string[];
}

export interface AdxlFitChange {
  field: string;
  label: string;
  before: string | number | boolean | null;
  after: string | number | boolean | null;
  reason: string;
}

export type PairedAbVerdict = "supported_gain" | "supported_regression" | "indistinguishable";

export interface PairedAbMetricUncertainty {
  metric?: string;
  unit?: string;
  higher_is_better?: boolean;
  nominal_delta?: number;
  baseline_nominal?: number;
  candidate_nominal?: number;
  lower: number;
  median: number;
  upper: number;
  interval_width?: number;
  prob_candidate_beats_baseline: number;
  prob_baseline_beats_candidate?: number;
  prob_tie?: number;
  verdict: PairedAbVerdict;
}

export interface PairedAbUncertaintyReport {
  primary_metric: string;
  verdict: PairedAbVerdict;
  verdict_reason?: string;
  is_identical?: boolean;
  n?: number;
  metrics?: Record<string, PairedAbMetricUncertainty>;
}

export interface MeasurementRecommendation {
  label: string;
  how_to_measure: string;
  estimated_minutes: number;
  decision_flip_probability: number;
  variance_share_pct: number;
  applicable: boolean;
  already_measured: boolean;
}

export interface NextMeasurementReport {
  primary_metric: string;
  recommendations: MeasurementRecommendation[];
}

export type AdxlIdentifiabilityStatus = "identifiable" | "partially_confounded" | "confounded";

export interface AdxlParameterProfile {
  parameter: string;
  label: string;
  status: "identifiable" | "weakly_identifiable" | "non_identifiable" | "fixed";
  best_value: number | string;
  plausible_values: Array<number | string>;
  plausible_range?: [number, number] | null;
  normalized_span?: number;
  local_sensitivity_pct_per_step?: number;
}

export interface AdxlConfoundedPair {
  param_a: string;
  param_b: string;
  correlation: number;
  tradeoff_direction: "compensating" | "co_varying" | "ambiguous";
  explanation: string;
  max_cross_span?: number;
}

export interface AdxlCompetingFit {
  rank: number;
  belt_tension_n: number;
  corner_joint_type: string;
  rail_preload: string;
  rail_quality: string;
  data_loss: number;
  loss_delta: number;
  mean_abs_error_pct: number;
  axis_peak_hz: Record<string, number>;
  summary: string;
}

export interface AdxlNextMeasurementRecommendation {
  kind:
    | "none"
    | "second_workspace_position"
    | "toolhead_mass_delta"
    | "static_deflection_check"
    | "belt_pluck_tension"
    | "hardware_inspection";
  title: string;
  rationale: string;
  target_parameters: string[];
  expected_separation_metric: string;
  suggested_action: string;
}

export interface AdxlIdentifiabilityReport {
  overall_status: AdxlIdentifiabilityStatus;
  objective_tolerance: number;
  best_data_loss: number;
  condition_number: number | null;
  fixed_params?: Record<string, number | string>;
  identifiable_parameters: string[];
  unidentifiable_parameters: string[];
  parameter_profiles?: Record<string, AdxlParameterProfile>;
  confounded_pairs: AdxlConfoundedPair[];
  competing_fits: AdxlCompetingFit[];
  recommended_next_measurement: AdxlNextMeasurementRecommendation;
  summary: string;
}

export interface AdxlFitResponse {
  printer_name: string;
  before_mean_abs_error_pct: number;
  after_mean_abs_error_pct: number;
  before_axes: Partial<Record<"X" | "Y", AdxlAxisCalibrationData>>;
  after_axes: Partial<Record<"X" | "Y", AdxlAxisCalibrationData>>;
  fitted_spec: PrinterSpecData;
  changes: AdxlFitChange[];
  summary: string;
  identifiability?: AdxlIdentifiabilityReport | null;
}

export interface SilBenchRequest {
  foci_backend?: string;
  strict?: boolean;
  spec_yaml?: string;
  spec_path?: string;
  kalico_repo?: string;
  frame_profile?: string;
  gcode_text?: string;
  printer_cfg_text?: string;
  advanced?: boolean;
  monte_carlo_trials?: number;
}

export interface SilScenarioResult {
  status: "pass" | "fail" | "skipped" | "degraded";
  backend: string;
  reason?: string | null;
  name: string;
  passed: boolean;
  summary: string;
  metrics: Record<string, unknown>;
}

export interface SilBenchResponse {
  status: "pass" | "fail" | "degraded";
  coverage: Record<string, { status: string; reason?: string }>;
  printer_name: string;
  kalico_repo: string;
  passed: boolean;
  plant: Record<string, number>;
  scenarios: SilScenarioResult[];
  advanced?: Record<string, unknown>;
}

export interface KalicoStateShapeExportResult {
  printer_name: string;
  architecture: string;
  shaper_type_x: string;
  shaper_type_y: string;
  freq_x_hz: number;
  freq_y_hz: number;
  damping_ratio_x: number;
  damping_ratio_y: number;
  x_points_mm: number[];
  y_points_mm: number[];
  freq_x_grid_hz: number[][];
  freq_y_grid_hz: number[][];
  z_points_mm: number[] | null;
  z_freq_scale_x: number[] | null;
  z_freq_scale_y: number[] | null;
  spatial_spread_pct: number;
  corexy_cross_coupling_gain: number;
  bed_mass_y_g: number | null;
  secondary_mode_freq_x_hz: number | null;
  secondary_mode_freq_y_hz: number | null;
  config_text: string;
}

export interface VirtualPrinterRequest {
  spec_yaml?: string;
  spec_path?: string;
  kalico_repo?: string;
  printer_cfg_text?: string;
  gcode_commands?: string;
  probe_kind?: string;
  time_scale?: number;
  ready_timeout_s?: number;
}

export interface VirtualPrinterResponse {
  passed: boolean;
  printer_name: string;
  kalico_repo: string;
  probe_kind: string;
  time_scale: number;
  gcode_commands: string;
  gcode_output: string[];
  status: Record<string, unknown>;
  mcu: {
    clock_freq_hz: number;
    naks_sent: number;
    uds_path: string | null;
  };
}

export interface CompareFirmwaresRequest {
  use_live_binary?: boolean;
  spec_yaml?: string;
  spec_path?: string;
  firmwares?: string[];
  benchmark_name?: string;
  gcode_text?: string;
  baseline_name?: string;
  shaper_type_override?: string;
  kalico_repo?: string;
  enable_kalico_postprocess?: boolean;
  include_bed_fea?: boolean;
}

export interface FirmwareBenchmarkEntry {
  planner?: {
    kalico_repo?: string | null;
    max_jerk_mm_s3?: number;
    corner_spline_tolerance_mm?: number;
  };
  adapter_name: string;
  firmware_family: string;
  execution_mode: string;
  shaper_applied: string;
  duration_s: number;
  rms_xy_err_um: number;
  max_xy_err_um: number;
  worst_geom_err_um: number;
  ringing_tail_um: number;
  rms_z_err_um: number;
  max_z_err_um: number;
  pa_corner_blob_mm3: number;
  motor_saturation_pct: number;
  missed_step_detected: boolean;
}

export interface FirmwarePairwiseDelta {
  baseline_name: string;
  candidate_name: string;
  delta_duration_ms: number;
  delta_duration_pct: number;
  delta_rms_xy_err_um: number;
  delta_worst_geom_err_um: number;
  delta_rms_z_err_um: number;
  pareto_verdict: string;
}

export interface CompareFirmwaresResponse {
  printer_name: string;
  architecture: string;
  benchmark_name: string;
  baseline_name: string;
  entries: FirmwareBenchmarkEntry[];
  pairwise_deltas: FirmwarePairwiseDelta[];
  markdown?: string;
}

export type VirtualPrintDefectChannel =
  | "contour_error_um"
  | "bead_width_err_pct"
  | "ringing_um"
  | "vfa_um"
  | "thermal_droop_um";

export interface VirtualPrintRequest {
  spec_yaml?: string;
  spec_path?: string;
  layers?: number;
  layer_height_mm?: number;
  line_width_mm?: number;
  feed_mm_s?: number;
  od_square_mm?: number;
  id_hole_diameter_mm?: number;
  pa_mode?: "recipr" | "linear" | "none";
  use_cpap_lookahead?: boolean;
  use_live_klippy?: boolean;
  kalico_repo?: string;
  shaper_type?: string;
  damping_ratio?: number;
  corner_spline_tolerance_mm?: number;
  enable_shape_aware?: boolean;
  plant_mode?: "auto" | "foc" | "open_loop_stepper";
  enable_foc_host_table_ff?: boolean;
  mesh_encoding?: "list" | "base64";
  include_mesh?: boolean;
}

export interface VirtualPrintAttributeBuffer {
  itemSize: number;
  dtype: string;
  encoding: "list" | "base64";
  array?: number[];
  data?: string;
}

export interface VirtualPrintThreeJsMesh {
  format: string;
  units: Record<string, string>;
  metadata: {
    vertex_count: number;
    triangle_count: number;
    layer_count: number;
    bead_segment_count: number;
    bounds_min_mm: [number, number, number];
    bounds_max_mm: [number, number, number];
    channel_ranges: Record<string, { min: number; max: number; abs_p95: number }>;
  };
  index: VirtualPrintAttributeBuffer;
  attributes: {
    position: VirtualPrintAttributeBuffer;
    normal: VirtualPrintAttributeBuffer;
    layer_index: VirtualPrintAttributeBuffer;
    contour_error_um: VirtualPrintAttributeBuffer;
    bead_width_err_pct: VirtualPrintAttributeBuffer;
    ringing_um: VirtualPrintAttributeBuffer;
    vfa_um: VirtualPrintAttributeBuffer;
    thermal_droop_um: VirtualPrintAttributeBuffer;
  };
}

export interface VirtualPrintScorecard {
  passed: boolean;
  od_error_um: number;
  id_hole_error_um: number;
  corner_overshoot_um: number;
  corner_rounding_um: number;
  ringing_decay_distance_mm: number;
  ringing_peak_um: number;
  vfa_peak_um: number;
  vfa_dominant_pitch_mm: number;
  z_seam_scar_height_um: number;
  overhang_droop_max_um: number;
  retraction_ooze_volume_mm3: number;
  bead_width_err_p95_pct: number;
  overall_score_pct?: number;
  gates?: Array<{
    name: string;
    metric_key: string;
    value: number;
    limit: number;
    unit: string;
    passed: boolean;
  }>;
}

export interface VirtualPrintResponse {
  printer_name: string;
  source: string;
  scorecard: VirtualPrintScorecard;
  layer_summaries: Array<{
    layer_idx: number;
    z_mm: number;
    bead_length_mm: number;
    mean_width_mm: number;
    max_contour_error_um: number;
    max_thermal_droop_um: number;
  }>;
  bed_size_mm?: [number, number];
  mesh?: VirtualPrintThreeJsMesh;
  wire_summary?: {
    sim_duration_s: number;
    missed_steps: number;
    peak_iq_a: number;
    peak_vq_v: number;
    wire_commands: number;
  };
}

export interface ReplayTimelineData {
  unavailable_channels?: string[];
  sample_count: number;
  duration_s: number;
  dt_ms: number;
  feature_vocab: string[];
  t_s: number[];
  gcode_line: number[];
  feature_type_idx: number[];
  move_idx: number[];
  wire_cmd_idx: number[];
  pos_cmd_mm: number[][];
  pos_actual_mm: number[][];
  err_um: number[];
  iq_a: number[];
  v_bus_v: number[];
  belt_min_t_n: number[];
  flow_mm3_s: number[];
  bead_err_pct: number[];
}

export interface ReplayBundleData {
  schema_version: string;
  label: string;
  digests: {
    spec_digest: string | null;
    printer_cfg_digest: string | null;
    gcode_digest: string | null;
    fault_schedule_digest: string;
    timeline_digest: string;
    bundle_digest: string;
  };
  gcode_text: string | null;
  summary_metrics: Record<string, unknown>;
  timeline?: ReplayTimelineData;
}

export interface ReplayDiffHotspot {
  t_s: number;
  feature_type: string;
  gcode_line: number;
  move_idx: number;
  wire_cmd_idx: number;
  pos_cmd_mm: [number, number, number];
  err_a_um: number;
  err_b_um: number;
  delta_err_um: number;
  bead_err_a_pct: number;
  bead_err_b_pct: number;
  delta_bead_err_pct: number;
  iq_a_a: number;
  iq_b_a: number;
  belt_min_t_a_n: number;
  belt_min_t_b_n: number;
  regression: boolean;
}

export interface ReplayDiffRequest {
  spec_yaml?: string;
  spec_path?: string;
  bundle_a?: Record<string, unknown>;
  bundle_b?: Record<string, unknown>;
  baseline_firmware?: string;
  candidate_firmware?: string;
  benchmark_name?: string;
  gcode_text?: string;
  sample_dt_ms?: number;
  top_k_events?: number;
  include_timelines?: boolean;
}

export interface ReplayDiffResponse {
  bundle_a: ReplayBundleData;
  bundle_b: ReplayBundleData;
  verification_a: { passed: boolean; bundle_digest: string; checks?: Record<string, boolean> };
  verification_b: { passed: boolean; bundle_digest: string; checks?: Record<string, boolean> };
  diff: {
    schema_version: string;
    label_a: string;
    label_b: string;
    bundle_digest_a: string;
    bundle_digest_b: string;
    aligned_sample_count: number;
    overall_deltas: Record<string, number>;
    worst_error_timestamps: ReplayDiffHotspot[];
    worst_regression_timestamps: ReplayDiffHotspot[];
    worst_improvement_timestamps: ReplayDiffHotspot[];
    improved_features: string[];
    regressed_features: string[];
  };
}

import {
  CatalogResponse,
  ExtruderPresetType,
  HotendMountStyle,
  PrinterSpecData,
  ToolheadPresetItem,
} from "../types";
import { clearModelOverrideGroup } from "../components/ModelOverrideControl";

/** Apply the same drive data the backend uses to resolve the physical extruder. */
export function applyToolheadExtruder(
  draft: PrinterSpecData,
  id: ExtruderPresetType,
  toolhead: ToolheadPresetItem | undefined,
  catalog: CatalogResponse | null
): void {
  const auto = id === "auto";
  const hardware = catalog?.extruders?.find((item) => item.id === id);
  draft.toolhead.extruder = {
    ...draft.toolhead.extruder,
    filament_diameter_mm: draft.toolhead.extruder?.filament_diameter_mm ?? 1.75,
    preset_id: id,
    type: auto ? (toolhead?.extruder_type ?? "direct_drive") : id === "bowden_remote" ? "bowden" : "direct_drive",
    gear_ratio: (auto ? toolhead?.extruder_gear_ratio : hardware?.gear_ratio) ?? 5,
    max_push_force_n: (auto ? toolhead?.extruder_max_push_force_n : hardware?.max_push_force_n) ?? 55,
  };
}

/**
 * Applies a catalog ToolheadPresetItem onto a mutable PrinterSpecData draft,
 * keeping Guided Wizard selection and Guided quick-fix swaps in lockstep.
 */
export function applyToolheadPreset(
  draft: PrinterSpecData,
  chosen: ToolheadPresetItem,
  catalog: CatalogResponse | null
): void {
  draft.toolhead.preset_id = chosen.preset_id;
  draft.toolhead.name = chosen.name;
  draft.toolhead.total_mass_g = chosen.total_mass_g;
  draft.toolhead.cog_offset_mm = [...chosen.cog_offset_mm];
  draft.toolhead.nozzle_offset_mm = [...chosen.nozzle_offset_mm];
  draft.toolhead.offset_datum_rail_mount = chosen.offset_datum_rail_mount ?? "front";

  const bodyMat = chosen.body_material ?? chosen.mount_material;
  draft.toolhead.mount_material = chosen.mount_material;
  draft.toolhead.carriage_mount_material = bodyMat;
  draft.toolhead.body_material = bodyMat;
  draft.toolhead.hotend_mount_material = bodyMat;

  if (chosen.body_construction != null) {
    if (draft.toolhead.body_construction !== chosen.body_construction) {
      clearModelOverrideGroup(draft, "toolhead_construction");
    }
    draft.toolhead.body_construction = chosen.body_construction;
  }

  const nextProbe = chosen.z_probe_type ?? "static_eddy";
  if ((draft.toolhead.z_probe_type ?? "static_eddy") !== nextProbe) {
    clearModelOverrideGroup(draft, "z_probe");
  }
  draft.toolhead.z_probe_type = nextProbe;

  if (chosen.internal_stiffness_n_per_mm != null) {
    draft.toolhead.internal_stiffness_n_per_mm = chosen.internal_stiffness_n_per_mm;
  }

  applyToolheadExtruder(draft, "auto", chosen, catalog);
  draft.toolhead.envelope_mm = [...(chosen.envelope_mm ?? [68, 74, 95])];

  if (chosen.default_hotend_preset_id) {
    const hp = catalog?.hotend_presets?.find(
      (h) => h.id === chosen.default_hotend_preset_id
    );
    if (hp && draft.toolhead.hotend) {
      draft.toolhead.hotend.preset_id = hp.id;
      draft.toolhead.hotend.name = hp.name;
      draft.toolhead.hotend.mount_style = hp.mount_style as HotendMountStyle;
      draft.toolhead.hotend.mass_g = hp.mass_g;
      draft.toolhead.hotend.overall_length_mm = hp.overall_length_mm;
      draft.toolhead.hotend.heater_power_w = hp.heater_power_w;
      draft.toolhead.hotend.block_material = hp.block_material;
      draft.toolhead.hotend.block_mass_g = hp.block_mass_g;
      draft.toolhead.hotend.nozzle_material = hp.nozzle_material;
      draft.toolhead.hotend.melt_zone_length_mm = hp.melt_zone_length_mm;
      draft.toolhead.hotend.heatbreak_material = hp.heatbreak_material;
      draft.toolhead.hotend.heatbreak_length_mm = hp.heatbreak_length_mm;
      draft.toolhead.hotend.heatbreak_wall_mm = hp.heatbreak_wall_mm;
      draft.toolhead.hotend.heatbreak_id_mm = hp.heatbreak_id_mm;
      draft.toolhead.hotend.heatsink_thermal_resistance_k_w =
        hp.heatsink_thermal_resistance_k_w;
      draft.toolhead.hotend.structural_stiffness_n_per_mm =
        hp.structural_stiffness_n_per_mm;
      draft.toolhead.hotend.max_temp_c = hp.max_temp_c;
    }
  }

  if (chosen.part_cooling_cfm != null && draft.toolhead.hotend) {
    draft.toolhead.hotend.part_cooling_cfm = chosen.part_cooling_cfm;
  }

  draft.toolhead.cpap_blower_id = chosen.cpap_blower_id ?? "none";
  draft.toolhead.cpap_hose_id_mm = chosen.cpap_hose_id_mm ?? 15;
  draft.toolhead.shared_heatsink_cpap_duct = Boolean(
    chosen.shared_heatsink_cpap_duct
  );

  draft.toolhead.belt_plane_z_offset_mm = chosen.belt_plane_z_offset_mm ?? 0;
  draft.toolhead.nozzle_shield_mode = "auto";
}

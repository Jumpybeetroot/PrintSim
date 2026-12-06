import type { CatalogResponse, HotendMountStyle, HotendPresetItem, PrinterSpecData } from "../types";
import { clearModelOverrideGroup } from "../components/ModelOverrideControl";

export function resolveHotendToolheadPreset(spec: PrinterSpecData, catalog: CatalogResponse | null) {
  const { preset_id, name } = spec.toolhead;
  if (preset_id) return catalog?.toolhead_presets?.find((item) => item.preset_id === preset_id);
  const legacyName = name?.trim().toLowerCase();
  return catalog?.toolhead_presets?.find((item) =>
    item.name.toLowerCase() === legacyName || item.preset_id === legacyName
  );
}

export function installedHotendId(spec: PrinterSpecData, catalog: CatalogResponse | null): string | undefined {
  const hotend = spec.toolhead.hotend;
  if (hotend?.preset_id) return hotend.preset_id;
  const name = hotend?.name?.trim().toLowerCase();
  if (!name) return undefined;
  return catalog?.hotend_presets?.find((item) =>
    item.name.toLowerCase() === name || item.short_name?.toLowerCase() === name
  )?.id;
}

export function compatibleHotendPresets(spec: PrinterSpecData, catalog: CatalogResponse | null): HotendPresetItem[] {
  const ids = resolveHotendToolheadPreset(spec, catalog)?.compatible_hotend_ids ?? [];
  const presets = catalog?.hotend_presets ?? [];
  return ids.flatMap((id) => presets.find((item) => item.id === id) ?? []);
}

export function hotendMountNote(
  spec: PrinterSpecData, chosen: HotendPresetItem, catalog: CatalogResponse | null
): string | undefined {
  return resolveHotendToolheadPreset(spec, catalog)?.hotend_mount_notes?.[chosen.id];
}

/** The body mass is separate from the hotend in PrintSim's moving assembly. */
export function applyHotendPreset(
  draft: PrinterSpecData,
  chosen: HotendPresetItem,
  catalog: CatalogResponse | null,
  newToolhead = false
): void {
  const current = draft.toolhead.hotend;
  const toolhead = resolveHotendToolheadPreset(draft, catalog);
  const installedId = installedHotendId(draft, catalog);
  const shifts = toolhead?.hotend_nozzle_shifts_mm;
  if (shifts) {
    const previousId = newToolhead ? undefined : installedId;
    const delta = (shifts[chosen.id] ?? 0) - (previousId ? shifts[previousId] ?? 0 : 0);
    const offset = draft.toolhead.nozzle_offset_mm ?? toolhead?.nozzle_offset_mm;
    if (delta && offset) draft.toolhead.nozzle_offset_mm = [offset[0], offset[1], offset[2] + delta];
  }
  if (newToolhead || current.mount_style !== chosen.mount_style) clearModelOverrideGroup(draft, "hotend_clamp");
  draft.toolhead.nozzle_shield_mode = "auto";
  if (newToolhead && installedId === chosen.id) {
    current.preset_id = chosen.id;
    return;
  }
  Object.assign(current, {
    preset_id: chosen.id,
    name: chosen.name,
    mount_style: chosen.mount_style as HotendMountStyle,
    mass_g: chosen.mass_g ?? 45,
    overall_length_mm: chosen.overall_length_mm,
    structural_stiffness_n_per_mm: chosen.structural_stiffness_n_per_mm,
    melt_zone_length_mm: chosen.melt_zone_length_mm,
    heater_power_w: chosen.heater_power_w,
    block_material: chosen.block_material,
    block_mass_g: chosen.block_mass_g,
    nozzle_material: chosen.nozzle_material,
    heatbreak_material: chosen.heatbreak_material,
    heatbreak_length_mm: chosen.heatbreak_length_mm,
    heatbreak_wall_mm: chosen.heatbreak_wall_mm,
    heatbreak_id_mm: chosen.heatbreak_id_mm,
    heatsink_thermal_resistance_k_w: chosen.heatsink_thermal_resistance_k_w,
    max_temp_c: chosen.max_temp_c,
    ...(chosen.nozzle_style ? { nozzle_style: chosen.nozzle_style } : {}),
    ...(chosen.melt_channel_geometry ? { melt_channel_geometry: chosen.melt_channel_geometry } : {}),
    ...(chosen.heater_type ? { heater_type: chosen.heater_type } : {}),
    ...(chosen.silicone_sock ? { silicone_sock: chosen.silicone_sock } : {}),
    ...(chosen.thermal_compound ? { thermal_compound: chosen.thermal_compound } : {}),
  });
}

from printsim.hotend_compatibility import (
    apply_hotend_preset,
    compatible_hotend_ids,
    compatible_hotend_ids_for_toolhead,
    installed_hotend_id,
)
from printsim.presets import annotate_toolhead_presets
from printsim.schema.printer import HOTEND_CATALOG, TOOLHEAD_PRESETS, HotendSpec, PrinterSpec


def test_catalog_exposes_the_same_named_mounts_as_the_engine():
    for head in annotate_toolhead_presets(TOOLHEAD_PRESETS):
        ids = compatible_hotend_ids_for_toolhead(head["preset_id"])
        assert list(ids) == head["compatible_hotend_ids"] == list(head["hotend_mount_notes"])
        assert all(pid in HOTEND_CATALOG and head["hotend_mount_notes"][pid] for pid in ids)
        assert set(head["hotend_nozzle_shifts_mm"]).issubset(ids)

    sb = compatible_hotend_ids_for_toolhead("stealthburner")
    assert {"phaetus_dragon_hf", "phaetus_rapido_2_hf", "e3d_revo_voron"} <= set(sb)
    assert "phaetus_dragon_uhf" not in sb
    assert "phaetus_rapido_2_uhf" not in sb
    assert compatible_hotend_ids_for_toolhead("trinity_1_6_chube") == ("chube_compact",)
    assert compatible_hotend_ids_for_toolhead("trinity_1_6_dav") == ("trianglelab_dragon_ace_volcano",)
    assert not compatible_hotend_ids_for_toolhead("custom")


def test_legacy_names_resolve_without_overriding_explicit_custom_ids():
    spec = PrinterSpec.model_validate({"toolhead": {
        "name": TOOLHEAD_PRESETS["xol_compact"]["name"], "hotend": {"name": "  revo voron  "}
    }})
    assert compatible_hotend_ids(spec) == compatible_hotend_ids_for_toolhead("xol_compact")
    assert installed_hotend_id(spec) == "e3d_revo_voron"
    assert compatible_hotend_ids(PrinterSpec.model_validate_json(spec.model_dump_json())) == compatible_hotend_ids(spec)
    unknown = PrinterSpec.model_validate({"toolhead": {"name": "Homemade clamp"}})
    assert not compatible_hotend_ids(PrinterSpec.model_validate_json(unknown.model_dump_json()))
    spec.toolhead.preset_id = "custom"
    assert not compatible_hotend_ids(spec)
    spec.toolhead.hotend.preset_id = "custom"
    assert installed_hotend_id(spec) == "custom"


def test_complete_hotend_swap_preserves_build_settings_and_rebases_long_cowl():
    spec = PrinterSpec.model_validate({"toolhead": {
        **TOOLHEAD_PRESETS["xol_compact"],
        "hotend": {"preset_id": "e3d_revo_voron", "nozzle_diameter_mm": 0.6,
                   "part_cooling_cfm": 7.5, "ambient_temp_c": 36}
    }})
    spec.toolhead.nozzle_shield_mode = "none"
    spec.model_overrides.hotend_clamp.clamp_stiffness_base_n_per_mm = 999
    offset = spec.toolhead.nozzle_offset_mm
    apply_hotend_preset(spec, "phaetus_rapido_2_uhf")
    assert spec.toolhead.hotend == HotendSpec(
        preset_id="phaetus_rapido_2_uhf", nozzle_diameter_mm=0.6, part_cooling_cfm=7.5, ambient_temp_c=36
    )
    assert spec.toolhead.total_mass_g == TOOLHEAD_PRESETS["xol_compact"]["total_mass_g"]
    assert spec.toolhead.nozzle_shield_mode == "auto"
    assert spec.model_overrides.hotend_clamp.clamp_stiffness_base_n_per_mm is None
    assert spec.toolhead.nozzle_offset_mm == (*offset[:2], offset[2] - 8.5)
    apply_hotend_preset(spec, "phaetus_rapido_2_uhf")
    assert spec.toolhead.nozzle_offset_mm[2] == offset[2] - 8.5
    apply_hotend_preset(spec, "e3d_revo_voron")
    assert spec.toolhead.nozzle_offset_mm == offset


def test_reusing_installed_hotend_in_a_new_head_keeps_tuning_and_fits_its_mount():
    spec = PrinterSpec.model_validate({"toolhead": {
        **TOOLHEAD_PRESETS["a4t_beacon"],
        "hotend": {"preset_id": "phaetus_rapido_2_uhf", "heater_power_w": 111}
    }})
    apply_hotend_preset(spec, "phaetus_rapido_2_uhf", new_toolhead=True)
    assert spec.toolhead.hotend.heater_power_w == 111
    assert spec.toolhead.nozzle_offset_mm[2] == -58.0

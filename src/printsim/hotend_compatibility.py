"""Catalog hotends with documented mounts for each Studio toolhead preset."""

from __future__ import annotations

from printsim.schema.overrides import HotendClampOverride
from printsim.schema.printer import HOTEND_CATALOG, HotendSpec, PrinterSpec

# Voron publishes a distinct printhead for each of these. Its Rapido v2 mount
# is specifically the HF version. Printed Tap changes the carriage, not the printhead.
# https://github.com/VoronDesign/Voron-Stealthburner/tree/main/STLs/Stealthburner/Printheads
_STEALTHBURNER = {
    "phaetus_dragon_hf": "Print or source the StealthBurner Dragon printhead and remove the hotend’s groove adapter.",
    "e3d_revo_voron": "Print or source the StealthBurner Revo Voron printhead.",
    "e3d_v6_groove": "Print or source the StealthBurner V6 / Revo Six groove-mount printhead.",
    "phaetus_rapido_2_hf": "Print or source the StealthBurner Rapido v2 HF printhead.",
    "chube_compact": "Print or source the StealthBurner Chube Compact printhead.",
}

# Named mounts are required even when two hotends share a bolt pattern.
# The order gives the preferred fit when a whole head needs a replacement. Source for single-fit
# assemblies is PrintDB data/assemblies/toolheads/ and each preset's CAD BOM.
TOOLHEAD_HOTEND_MOUNTS: dict[str, dict[str, str]] = {
    "stealthburner": _STEALTHBURNER,
    "stealthburner_tap": _STEALTHBURNER,
    # https://github.com/Armchair-Heavy-Industries/Xol-Toolhead/blob/main/docs/printing.md
    "xol_compact": {
        "phaetus_rapido_2_hf": "Use the Xol Rapido v2 HF fan mount and standard-length probe module.",
        "phaetus_dragon_hf": "Use the Xol Dragon SF/HF fan mount and standard-length probe module.",
        "e3d_revo_voron": "Use the Xol Revo Voron fan mount and standard-length probe module.",
        "phaetus_rapido_2_uhf": "Use the Xol Rapido v2 UHF fan mount and UHF-length probe module.",
        "phaetus_dragon_uhf": "Use the Xol Dragon UHF fan mount and UHF-length probe module.",
        "trianglelab_dragon_ace_volcano": "Use the Xol Dragon UHF fan mount, UHF-length probe module and supplied 3 mm spacer for the extended Volcano.",
    },
    # https://github.com/Armchair-Heavy-Industries/A4T and its linked configurator.
    # examples/doomcube_4040.yaml includes the Rapido 2 UHF build with the taller cowl.
    "a4t_beacon": {
        # The standard Dragon HF needs an additional ZS-MZE-HF. The bare
        # catalog Dragon HF does not model that extension.
        "chube_compact": "Use the A4T Chube Compact cowl and hotend duct.",
        "e3d_revo_voron": "Use the A4T Revo Voron cowl and hotend duct.",
        "phaetus_rapido_2_uhf": "Use the A4T Rapido UHF cowl and matching hotend duct.",
        "phaetus_dragon_uhf": "Use the A4T Dragon UHF cowl and matching hotend duct.",
        "trianglelab_dragon_ace_volcano": "Use the A4T Dragon Ace Volcano + MZE UHF cowl and hotend duct.",
    },
    # https://github.com/chirpy2605/voron/blob/main/V0/Dragon_Burner/README.md
    "dragon_burner": {
        "phaetus_dragon_hf": "Use the Dragon Burner Dragon SF/HF hotend mount.",
        "e3d_revo_voron": "Use the Dragon Burner Revo Voron mount.",
        "e3d_v6_groove": "Use the Dragon Burner E3D V6 groove mount.",
        "chube_compact": "Use the Dragon Burner Chube Compact mount.",
    },
    # https://main.eva-3d.page/heat_insert/hotend/revo_voron/
    "eva3": {
        "phaetus_rapido_2_hf": "Use the EVA 3 Rapido heat insert.",
        "e3d_revo_voron": "Use the EVA 3 Revo Voron heat insert.",
    },
    # docs/CAD_AND_FEA_PITFALLS.md §7C, examples/voron_monolith_awd.yaml and
    # PrintDB ahi-archetype-cpap-goliath-air. This preset has the long Breakneck duct.
    "archetype_cpap": {
        "mellow_goliath_air": "Use the Goliath mount with the long Breakneck duct.",
        "chube_conduction": "Use the Chube mount with the long Breakneck duct.",
    },
    "monolith_toolhead_cpap": {"monolith_50mm_hf": "Use the Monolith HF3 hotend brace."},
    "microwaved_bowden": {"tricorn_long": "Use the Tricorn V2 Microwaved body."},
    "microwaved_bowden_chube": {"chube_conduction": "Use the Chube V1 Microwaved body."},
    # PrintDB khaymkhaym-el-fuego-chube and khaymkhaym-el-fuego-agua-burgo-sherpa-micro-chube-air.
    "el_fuego": {
        "chube_air": "Use the Chube mounting holes on the El Fuego center plate.",
        "chube_conduction": "Use the Chube conduction mount on the El Fuego center plate.",
        "tricorn_long": "Use the Tricorn bolt pattern on the El Fuego center plate.",
    },
    "vz_printhead_cnc": {"mellow_goliath_air": "Use the Vz-Printhead Goliath adapter and air shroud."},
    "vz_printhead_printed": {"mellow_goliath_air": "Use the printed v24 Goliath adapter and air shroud."},
    # These are distinct unibodies even though their carriage and toolhead family match.
    "trinity_1_6_dav": {"trianglelab_dragon_ace_volcano": "Use the Trinity DAV 1.6 unibody."},
    "trinity_1_6_chube": {"chube_compact": "Use the Trinity Chube 1.6 unibody."},
    # Only the Chube/Tricore assembly from the v1.02 CAD is represented by this preset.
    "dreadnaught_cpap": {
        "chube_air": "Use the Dreadnaught Chube/Tricore body.",
        "tricorn_long": "Use the Dreadnaught Chube/Tricore body.",
    },
    # PrintDB sphinx-tlw-sherpa-mini-tricorn (BOM and compatible_with relationships).
    "sphinx_tlw": {
        "mellow_goliath_air": "Use the Sphinx Goliath / CHC XL main body.",
        "tricorn_long": "Use the Sphinx Tricorn main body.",
        "trianglelab_dragon_ace_volcano": "Use the Sphinx Dragon Ace Volcano main body.",
    },
    # Kizime123/Takeoff-Toolhead v2.2 WC SLM mainbody (Chube Conduction).
    "takeoff_wc": {
        "chube_conduction": "Use the Takeoff v2.2 WC SLM Chube Conduction mainbody.",
    },
    # Nicorn Sheethead_VZDuct v1.step (Printables 1748827, Goliath Air default).
    "sheethead": {
        "mellow_goliath_air": "Use the Sheethead Goliath Air clamp plates.",
        "trianglelab_chc_xl": "Use the Sheethead Goliath / CHC XL clamp plates.",
    },
    # Smolboi UAP V6 (Printables 1353685, FDM X-carriage + Monolith SLM belt clamp).
    "uap_v6": {
        "trianglelab_chc_xl": "Use the UAP V6 Goliath / CHC XL hotend mount.",
        "mellow_goliath_air": "Use the UAP V6 Goliath / CHC XL hotend mount.",
    },
    # Dr. Rafi (Shamoon78) / Smolboi Fiberstream CPAP (RIDGA/BMG, Goliath/Lancer duct).
    "fiberstream_cpap": {
        "mellow_goliath_air": "Use the Fiberstream Goliath Air hotend mount.",
        "peopoly_lancer_long": "Use the Fiberstream Lancer Long adapter mount.",
        "trianglelab_chc_xl": "Use the Fiberstream Goliath / CHC XL hotend mount.",
    },
    # MonkeyBonkey22/P4T v1.4 (one-piece dual-4010 unibody; DAV and Chube Compact share Z = -76.0 mm nozzle datum).
    "p4t": {
        "trianglelab_dragon_ace_volcano": "Use the P4T Dragon Ace Volcano unibody with 4x M2.5x40 SHCS and M2.5 washers.",
        "chube_compact": "Use the P4T Chube Compact unibody with 4x M3x50 SHCS and M3 washers.",
    },
    # Raidy RX Toolhead V5.5 (Printables #1779906, Bambu H2D / A1 / X1C hotend mounts on shared Z = -50.59 mm datum).
    "rx_toolhead_v55": {
        "bambu_h2d_hotend": "Use the RX V5.5 H2D Right Heating Assembly main body (recommended; supports H2D Standard and High-Flow nozzles).",
        "bambu_x1_hotend": "Use the RX V5.5 printed adapter mount for old-style Bambu Lab X1C / P1S hotends.",
    },
}

# Most interchangeable mounts place the tip at one datum. These two longer
# body/cowl variants explicitly move it: PrintDB ahi-xol-2-sherpa-mini-rapido
# (assembly guide CAD) and examples/doomcube_4040.yaml (A4T UHF).
_LONG_BODY_NOZZLE_SHIFT_MM = {
    "xol_compact": -8.5,
    "a4t_beacon": -8.0,
}
_LONG_BODY_HOTENDS = ("phaetus_dragon_uhf", "phaetus_rapido_2_uhf", "trianglelab_dragon_ace_volcano")


def nozzle_shifts_mm(toolhead_id: str) -> dict[str, float]:
    shift = _LONG_BODY_NOZZLE_SHIFT_MM.get(toolhead_id)
    return {} if shift is None else {pid: shift for pid in _LONG_BODY_HOTENDS}


def compatible_hotend_ids_for_toolhead(toolhead_id: str) -> tuple[str, ...]:
    """Return named catalog fits; custom and unverified toolheads have none."""
    return tuple(TOOLHEAD_HOTEND_MOUNTS.get(toolhead_id, ()))


def installed_toolhead_id(spec: PrinterSpec) -> str:
    return spec.toolhead.preset_id


def compatible_hotend_ids(spec: PrinterSpec) -> tuple[str, ...]:
    return compatible_hotend_ids_for_toolhead(installed_toolhead_id(spec))


def installed_hotend_id(spec: PrinterSpec) -> str | None:
    hotend = spec.toolhead.hotend
    if hotend.preset_id:
        return hotend.preset_id
    name = hotend.name.strip().casefold()
    return next((pid for pid, item in HOTEND_CATALOG.items()
                 if name in (item["name"].casefold(), item["short_name"].casefold())), None)


def apply_hotend_preset(spec: PrinterSpec, hotend_id: str, *, new_toolhead: bool = False) -> None:
    """Install catalog hardware while retaining the nozzle diameter, fan and ambient settings."""
    current = spec.toolhead.hotend
    preset = HOTEND_CATALOG[hotend_id]
    shifts = nozzle_shifts_mm(installed_toolhead_id(spec))
    installed_id = installed_hotend_id(spec)
    previous_id = None if new_toolhead else installed_id
    delta = shifts.get(hotend_id, 0.0) - shifts.get(previous_id, 0.0)
    if delta:
        x, y, z = spec.toolhead.nozzle_offset_mm
        spec.toolhead.nozzle_offset_mm = (x, y, z + delta)
    if new_toolhead or current.mount_style != preset["mount_style"]:
        spec.model_overrides.hotend_clamp = HotendClampOverride()
    spec.toolhead.nozzle_shield_mode = "auto"
    if new_toolhead and installed_id == hotend_id:
        # A legacy name-only hotend can now keep both its identity and its tuning.
        if not current.preset_id:
            spec.toolhead.hotend = current.model_copy(update={"preset_id": hotend_id})
        return
    spec.toolhead.hotend = HotendSpec(
        preset_id=hotend_id,
        nozzle_diameter_mm=current.nozzle_diameter_mm,
        nozzle_type=current.nozzle_type,
        ambient_temp_c=current.ambient_temp_c,
        part_cooling_cfm=current.part_cooling_cfm,
    )

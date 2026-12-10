"""Toolhead accessories, 3-stage link compliance, and CAD superelements extracted from ``builder.py``."""

from __future__ import annotations

import dataclasses

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from printsim.schema import (
    HOTEND_CATALOG,
    PROFILE_CATALOG,
    TOOLHEAD_CONSTRUCTION_CATALOG,
    TOOLHEAD_EXTRUDER_MOUNT_CATALOG,
    TOOLHEAD_PRESETS,
    PrinterSpec,
    ProfileSpec,
    ToolheadSpec,
    get_material,
    get_profile,
    resolve_hotend_clamp,
    resolve_rail_quality,
    resolve_toolhead_construction,
    resolve_z_probe,
)

if TYPE_CHECKING:
    from printsim.geometry.builder import (
        AssemblyModel,
        AttachedSuperelement,
        FastenerSpring,
        StructuralMember,
        StructuralNode,
    )


# Exact CAD-derived hardware accessory masses (g) & CoG offsets relative to nozzle tip (mm)
# Measured from watertight B-Rep/mesh solids in mbt_tricorn_v2.step & tricorn_hotends.step:
#   - Microwaved Ti bottom brace (0.31 g Ti-6Al-4V) + 3x M3 SS screws (1.35 g) = 1.67 g @ [0.00, +9.79, +18.00] mm from nozzle tip
#   - Microwaved optional SLM Ti nozzle shield (0.82 g Ti-6Al-4V) + 1x M3 SS screw (0.45 g) = 1.27 g @ [+3.91, -2.71, +11.23] mm from nozzle tip
#   - Stock Tricorn SLM Ti nozzle bucket shield (602.3 mm^3 Ti-6Al-4V) = 2.67 g @ [0.00, +0.47, +8.14] mm from nozzle tip
_MBT_TI_BRACE_MASS_G = 1.67
_MBT_TI_BRACE_REL_NOZ_MM = np.array([0.0, 9.79, 18.0], dtype=float)
_MBT_SHIELD_MASS_G = 1.27
_MBT_SHIELD_REL_NOZ_MM = np.array([3.91, -2.71, 11.23], dtype=float)
_TRICORN_STOCK_SHIELD_MASS_G = 2.67
_TRICORN_STOCK_SHIELD_REL_NOZ_MM = np.array([0.0, 0.47, 8.14], dtype=float)


CNC_X_CARRIAGE_ASSET = ("gantry_brackets", "siboor_cnc_x_carriage")
# Retail price of a lightweight CNC X-carriage for Voron-pattern toolheads, late 2026: USD 26.99 to
# 31.99 across the West3D and Fabreeko listings of the Vitalii3D carriage (listed at about 20 g).
CNC_X_CARRIAGE_COST_USD = 30.0
# Carriage bolt face from the X-beam centreline on the reference mounting the preset offsets are
# quoted on (TOOLHEAD_PRESETS note in schema/printer.py): front MGN12H, or top MGN9H.
_BOLT_FACE_FROM_BEAM_AXIS_MM = {"front": (0.0, -23.0, 0.0), "top": (0.0, 0.0, 20.0)}


def cnc_x_carriage_is_modelled(spec: PrinterSpec) -> bool:
    """True when a metal X-carriage mount means the CNC X-carriage asset replaces the printed one.

    The same condition decides the carriage stage stiffness (``_inject_cad_toolhead_superelements``)
    and the mesh the Studio draws, so mass, stiffness and picture change together.
    """
    return bool(
        spec.architecture in ("corexy", "box_cartesian", "cartesian")
        and spec.gantry.effective_x_rail_mount == "front"
        and not bool(get_material(spec.toolhead.effective_carriage_mount_material).is_printed_polymer)
        and _has_cad_asset(*CNC_X_CARRIAGE_ASSET)
    )


def resolve_carriage_mount_mass_swap(spec: PrinterSpec) -> dict[str, Any]:
    """Mass and first moment a metal X-carriage mount changes, against the toolhead as weighed.

    A preset's ``total_mass_g`` is the toolhead weighed with its own printed X-carriage. Choosing a
    metal carriage mount swaps that carriage for the CNC one, so the printed carriage bodies come
    out (their masses and centres are the ``carriage_mount_subparts`` of the toolhead's explicit
    CAD asset) and the CNC carriage goes in (the asset's CAD mass, scaled by density for a metal
    other than its 6061). The moment is about the X-beam centreline, as ``cog_offset_mm`` is.

    Nothing changes, and ``basis`` says why, when the mount is printed (another filament for the
    same part is within a gram or two of the weighed one, and its infill is not known), when the
    CNC carriage is not the one modelled on this mount, when the toolhead mass is not its
    preset's (a hand-entered mass is the user's own weighing), or when the toolhead's CAD does not
    separate its carriage bodies (the printed mass to take out is then unknown).
    """
    out: dict[str, Any] = {
        "delta_g": 0.0,
        "moment_delta_g_mm": np.zeros(3, dtype=float),
        "printed_carriage_mass_g": None,
        "cnc_carriage_mass_g": None,
        "basis": "printed_as_weighed",
    }
    car_mat = get_material(spec.toolhead.effective_carriage_mount_material)
    printed = toolhead_printed_carriage(spec)
    if printed is not None:
        out["printed_carriage_mass_g"] = float(printed["mass_g"])
    if bool(car_mat.is_printed_polymer):
        return out
    # Not tied to ``use_cad_superelements``: that switch picks how stiffness is modelled, and the
    # parts on the machine weigh the same either way.
    if not cnc_x_carriage_is_modelled(spec):
        out["basis"] = "cnc_carriage_not_modelled"
        return out
    # Only a preset's own weighed mass is known to include the printed carriage. A mass the user
    # typed in is their toolhead as they weighed it, perhaps already with a metal carriage, and is
    # never changed behind their back.
    from printsim.schema.printer import TOOLHEAD_PRESETS

    preset = TOOLHEAD_PRESETS.get((spec.toolhead.preset_id or "").lower().strip())
    if preset is None or abs(float(spec.toolhead.total_mass_g) - float(preset["total_mass_g"])) > 0.05:
        out["basis"] = "mass_entered_by_hand"
        return out
    if printed is None:
        out["basis"] = "printed_carriage_mass_unknown"
        return out
    cnc_part = cnc_x_carriage_part(spec)
    if cnc_part is None:
        out["basis"] = "cnc_carriage_not_modelled"
        return out
    bodies = printed["bodies"]
    cnc_g, cnc_com = float(cnc_part["mass_g"]), np.asarray(cnc_part["com_mm"], dtype=float)

    face = np.asarray(
        _BOLT_FACE_FROM_BEAM_AXIS_MM.get(str(getattr(spec.toolhead, "offset_datum_rail_mount", "front")), (0.0, -23.0, 0.0)),
        dtype=float,
    )
    printed_g = 0.0
    moment = cnc_g * (face + cnc_com)
    for body in bodies:
        m_g = float(body["mass_g"])
        printed_g += m_g
        moment -= m_g * (face + np.asarray(body.get("com_mm") or (0.0, 0.0, 0.0), dtype=float))
    out.update(
        delta_g=cnc_g - printed_g,
        moment_delta_g_mm=moment,
        printed_carriage_mass_g=printed_g,
        cnc_carriage_mass_g=cnc_g,
        basis="cnc_carriage_swapped",
    )
    return out


def s_has_mass(subpart: dict[str, Any]) -> bool:
    try:
        return float(subpart.get("mass_g")) > 0.0
    except (TypeError, ValueError):
        return False


def toolhead_printed_carriage(spec: PrinterSpec) -> dict[str, Any] | None:
    """The toolhead's own printed X-carriage bodies, when its explicit CAD names them.

    ``{"mass_g", "bodies"}`` with each body's ``mass_g`` and ``com_mm`` (asset frame, carriage bolt
    face at the origin), or None when the CAD does not separate them.
    """
    try:
        from printsim.cad_assets.registry import get_hardware_asset_manifest
    except ImportError:
        return None
    th_pid = (spec.toolhead.preset_id or "").lower().strip()
    asset_id = resolve_toolhead_cad_asset_id(th_pid, z_probe_type=getattr(spec.toolhead, "z_probe_type", None))
    manifest = (get_hardware_asset_manifest("toolheads", asset_id) or {}) if asset_id else {}
    stand_in = str(manifest.get("structural_asset_id") or "")
    if stand_in:
        manifest = get_hardware_asset_manifest("toolheads", stand_in) or {}
    names = [str(n) for n in (manifest.get("carriage_mount_subparts") or [])]
    subparts = {str(s.get("id")): s for s in (manifest.get("subparts") or []) if isinstance(s, dict)}
    bodies = [subparts[n] for n in names if n in subparts and s_has_mass(subparts[n])]
    if not names or len(bodies) != len(names):
        return None
    return {"mass_g": sum(float(b["mass_g"]) for b in bodies), "bodies": bodies}


def cnc_x_carriage_part(spec: PrinterSpec) -> dict[str, Any] | None:
    """The CNC X-carriage in the chosen metal: ``{"mass_g", "com_mm"}`` from the asset's CAD mass,
    scaled by density from its 6061. None when the asset has no mass to scale."""
    try:
        from printsim.cad_assets.registry import get_hardware_asset_manifest
    except ImportError:
        return None
    cnc = get_hardware_asset_manifest(*CNC_X_CARRIAGE_ASSET) or {}
    ref_density = float(cnc.get("reference_density_kg_m3") or 0.0)
    if float(cnc.get("mass_kg") or 0.0) <= 0.0 or ref_density <= 0.0:
        return None
    car_mat = get_material(spec.toolhead.effective_carriage_mount_material)
    return {
        "mass_g": float(cnc["mass_kg"]) * 1e3 * float(car_mat.density_kg_m3) / ref_density,
        "com_mm": tuple(float(v) for v in (cnc.get("com_mm") or (0.0, 0.0, 0.0))),
    }


def x_carriage_bom_part(spec: PrinterSpec) -> dict[str, Any] | None:
    """The X-carriage as a bill-of-materials line, following the carriage mount choice.

    A metal mount where the CNC X-carriage is the part modelled lists that carriage (CAD mass in
    the chosen metal, retail price). Otherwise the toolhead's own printed carriage is listed when
    its CAD names the bodies (their weighed-in mass, at the filament's price per kilogram). None
    when neither is known, so the BOM never carries a guessed carriage.
    """
    car_mat = get_material(spec.toolhead.effective_carriage_mount_material)
    printed = toolhead_printed_carriage(spec)
    if cnc_x_carriage_is_modelled(spec):
        cnc = cnc_x_carriage_part(spec)
        if cnc is not None:
            return {
                "sku": "TH-XCAR-CNC",
                "name": f"CNC X-Carriage ({car_mat.name})",
                "specification": (
                    "Lightweight CNC X-carriage for the front MGN12 block"
                    + (f"; replaces the toolhead's printed carriage ({printed['mass_g']:.1f} g)" if printed else "")
                ),
                "mass_g": float(cnc["mass_g"]),
                "cost_usd": CNC_X_CARRIAGE_COST_USD,
            }
    if printed is not None and bool(car_mat.is_printed_polymer):
        n = len(printed["bodies"])
        return {
            "sku": "TH-XCAR-PRINTED",
            "name": f"Printed X-Carriage ({car_mat.name})",
            "specification": f"{n} printed part{'s' if n != 1 else ''} of the toolhead's own X-carriage",
            "mass_g": float(printed["mass_g"]),
            "cost_usd": float(printed["mass_g"]) * 1e-3 * float(car_mat.cost_per_kg_usd),
        }
    return None


def _safe_asset_manifest(category: str, asset_id: str | None) -> dict[str, Any] | None:
    """Load a baked hardware asset manifest safely (Pyodide & missing-asset safe)."""
    if not asset_id:
        return None
    try:
        from printsim.cad_assets.registry import get_hardware_asset_manifest

        return get_hardware_asset_manifest(category, asset_id)
    except Exception:
        return None


def resolve_toolhead_fans(spec: PrinterSpec) -> dict[str, Any]:
    """Resolve onboard toolhead cooling fans (part cooling & heatsink) from manifest metadata.

    Reads the ``"fans"`` array from the resolved toolhead's ``manifest.json`` (with a Pyodide-safe
    procedural fallback for unbaked toolheads), converts each fan's Port-0 CAD coordinates into
    X-beam centerline offsets (mm), filters out onboard fans when remote CPAP / shared heatsink
    CPAP bleed is active, and computes each fan's parallel-axis rotational inertia contribution
    about ``toolhead_cog``.
    """
    th = spec.toolhead
    th_pid = (th.preset_id or "").lower().strip()
    asset_id = resolve_toolhead_cad_asset_id(th_pid, z_probe_type=getattr(th, "z_probe_type", None))
    manifest = _safe_asset_manifest("toolheads", asset_id) if asset_id else None

    cpap_active = str(getattr(th, "cpap_blower_id", "none") or "none").lower().strip() != "none"
    shared_he_cpap = bool(getattr(th, "shared_heatsink_cpap_duct", False)) and cpap_active

    _, bolt_face_m = x_carriage_mount_points_m(spec)
    bolt_face_mm = bolt_face_m * 1e3
    cog_m, _ = toolhead_offsets_on_actual_mount_m(spec)
    cog_mm = cog_m * 1e3

    raw_fans: list[dict[str, Any]]
    source = "manifest"
    if manifest is not None and isinstance(manifest.get("fans"), list):
        raw_fans = [dict(f) for f in manifest["fans"] if isinstance(f, dict)]
    else:
        source = "procedural"
        raw_fans = []
        # Procedural fallback relative to carriage bolt face
        cog_rel_face = cog_mm - bolt_face_mm
        if not cpap_active and float(getattr(th.hotend, "part_cooling_cfm", 0.0) or 0.0) > 0.0:
            if spec.architecture == "delta":
                # Axisymmetric 3-blower delta effector ring preserves exact C3 / X-Y isotropy (Ixx == Iyy)
                r_ring = 26.0
                for k in range(3):
                    ang = math.radians(k * 120.0)
                    cx, cy = r_ring * math.cos(ang), r_ring * math.sin(ang)
                    raw_fans.append(
                        {
                            "id": f"part_cooling_ring_{k + 1}",
                            "name": f"4010 Delta Effector Blower #{k + 1}",
                            "role": "part_cooling",
                            "form_factor": "4010_blower",
                            "printdb_id": "components/fans/gdstime-gda4010-24v-dual-ball",
                            "mass_g": 12.0,
                            "size_mm": 40.0,
                            "pos_mm": [float(cog_rel_face[0]) + cx, float(cog_rel_face[1]) + cy, float(cog_rel_face[2]) - 8.0],
                            "mount_base_mm": [float(cog_rel_face[0]) + 0.65 * cx, float(cog_rel_face[1]) + 0.65 * cy, float(cog_rel_face[2]) - 8.0],
                            "mount_stiffness_n_per_mm": 115.0,
                            "is_polymer_mount": True,
                            "mesh_names": [],
                        }
                    )
            else:
                n_blowers = 2 if float(th.hotend.part_cooling_cfm) >= 10.0 else 1
                if n_blowers == 2:
                    for side_lbl, sx in (("left", -1.0), ("right", 1.0)):
                        raw_fans.append(
                            {
                                "id": f"part_cooling_{side_lbl}",
                                "name": f"5015 Radial Blower ({side_lbl.title()})",
                                "role": "part_cooling",
                                "form_factor": "5015_blower",
                                "printdb_id": None,
                                "mass_g": 27.0,
                                "size_mm": 50.0,
                                "pos_mm": [sx * 28.0, float(cog_rel_face[1]) - 6.0, float(cog_rel_face[2]) - 10.0],
                                "mount_base_mm": [sx * 20.0, float(cog_rel_face[1]) - 6.0, float(cog_rel_face[2]) - 10.0],
                                "mount_stiffness_n_per_mm": 100.0,
                                "is_polymer_mount": True,
                                "mesh_names": [],
                            }
                        )
                else:
                    raw_fans.append(
                        {
                            "id": "part_cooling_5015",
                            "name": "5015 Radial Part Cooling Blower",
                            "role": "part_cooling",
                            "form_factor": "5015_blower",
                            "printdb_id": None,
                            "mass_g": 27.0,
                            "size_mm": 50.0,
                            "pos_mm": [0.0, float(cog_rel_face[1]) - 12.0, float(cog_rel_face[2]) + 15.0],
                            "mount_base_mm": [0.0, float(cog_rel_face[1]) - 4.0, float(cog_rel_face[2]) + 15.0],
                            "mount_stiffness_n_per_mm": 100.0,
                            "is_polymer_mount": True,
                            "mesh_names": [],
                        }
                    )
        if not shared_he_cpap:
            he_y_off = 0.0 if spec.architecture == "delta" else -16.0
            he_base_y_off = 0.0 if spec.architecture == "delta" else -8.0
            raw_fans.append(
                {
                    "id": "heatsink_fan",
                    "name": "2510 Axial Hotend Heatsink Fan" if cpap_active else "4010 Axial Hotend Heatsink Fan",
                    "role": "heatsink",
                    "form_factor": "2510_axial" if cpap_active else "4010_axial",
                    "printdb_id": (
                        "components/fans/delta-asb02505sha-ay6b"
                        if cpap_active
                        else "components/fans/sunon-mf40102v1-1000u-a99"
                    ),
                    "mass_g": 6.4 if cpap_active else 15.0,
                    "size_mm": 25.0 if cpap_active else 40.0,
                    "pos_mm": [float(cog_rel_face[0]), float(cog_rel_face[1]) + he_y_off, float(cog_rel_face[2]) - 12.0],
                    "mount_base_mm": [float(cog_rel_face[0]), float(cog_rel_face[1]) + he_base_y_off, float(cog_rel_face[2]) - 12.0],
                    "mount_stiffness_n_per_mm": 130.0,
                    "is_polymer_mount": True,
                    "mesh_names": [],
                }
            )

    # Apply runtime CPAP overrides (e.g., if user switches an onboard-fan toolhead to CPAP)
    items: list[dict[str, Any]] = []
    ixx_fans = 0.0
    iyy_fans = 0.0
    izz_fans = 0.0
    for f in raw_fans:
        role = str(f.get("role", "part_cooling")).lower().strip()
        if cpap_active and role == "part_cooling":
            continue
        if shared_he_cpap and role == "heatsink":
            continue
        mass_g = max(float(f.get("mass_g", 0.0) or 0.0), 0.0)
        if mass_g <= 0.0:
            continue
        size_mm = max(float(f.get("size_mm", 30.0) or 30.0), 15.0)
        pos_asset = np.asarray(f.get("pos_mm", [0.0, -30.0, -10.0]), dtype=float)
        base_asset = np.asarray(f.get("mount_base_mm", pos_asset), dtype=float)
        beam_pos = bolt_face_mm + pos_asset
        beam_base = bolt_face_mm + base_asset

        # Parallel-axis (Steiner) rotational inertia about toolhead_cog [kg*m^2]
        m_kg = mass_g * 1e-3
        r_loc_m = (size_mm * 1e-3) / math.sqrt(12.0)
        i_loc = m_kg * (r_loc_m**2)
        d_m = (beam_pos - cog_mm) * 1e-3
        dx, dy, dz = float(d_m[0]), float(d_m[1]), float(d_m[2])
        ixx_i = i_loc + m_kg * (dy * dy + dz * dz)
        iyy_i = i_loc + m_kg * (dx * dx + dz * dz)
        izz_i = i_loc + m_kg * (dx * dx + dy * dy)
        ixx_fans += ixx_i
        iyy_fans += iyy_i
        izz_fans += izz_i

        items.append(
            {
                "id": str(f.get("id", f"fan_{len(items)}")),
                "name": str(f.get("name", "Cooling Fan")),
                "role": role,
                "form_factor": str(f.get("form_factor", "4010_blower")),
                "printdb_id": f.get("printdb_id"),
                "mass_g": round(mass_g, 2),
                "size_mm": round(size_mm, 1),
                "pos_asset_mm": [round(float(v), 2) for v in pos_asset],
                "mount_base_asset_mm": [round(float(v), 2) for v in base_asset],
                "beam_offset_mm": [round(float(v), 2) for v in beam_pos],
                "mount_base_beam_offset_mm": [round(float(v), 2) for v in beam_base],
                "cog_rel_mm": [round(float(v), 2) for v in (beam_pos - cog_mm)],
                "mount_stiffness_n_per_mm": round(float(f.get("mount_stiffness_n_per_mm", 125.0)), 1),
                "is_polymer_mount": bool(f.get("is_polymer_mount", True)),
                "mesh_names": [str(n) for n in (f.get("mesh_names") or [])],
                "inertia_about_cog_kg_cm2": [
                    round(ixx_i * 1e4, 4),
                    round(iyy_i * 1e4, 4),
                    round(izz_i * 1e4, 4),
                ],
            }
        )

    total_mass_g = round(sum(it["mass_g"] for it in items), 2)
    part_mass_g = round(sum(it["mass_g"] for it in items if it["role"] == "part_cooling"), 2)
    he_mass_g = round(sum(it["mass_g"] for it in items if it["role"] == "heatsink"), 2)
    return {
        "active": len(items) > 0,
        "source": source,
        "asset_id": asset_id,
        "count": len(items),
        "total_mass_g": total_mass_g,
        "part_cooling_mass_g": part_mass_g,
        "heatsink_mass_g": he_mass_g,
        "inertia_about_cog_kg_m2": [ixx_fans, iyy_fans, izz_fans],
        "inertia_about_cog_kg_cm2": [
            round(ixx_fans * 1e4, 4),
            round(iyy_fans * 1e4, 4),
            round(izz_fans * 1e4, 4),
        ],
        "items": items,
    }


def effective_extruder_id(toolhead: ToolheadSpec) -> str:
    """Resolve the installed extruder from the explicit selection or toolhead default."""
    if toolhead.extruder.preset_id not in ("auto", "", None):
        return toolhead.extruder.preset_id
    if toolhead.extruder.type == "bowden":
        return "bowden_remote"
    mount = TOOLHEAD_EXTRUDER_MOUNT_CATALOG.get(
        (toolhead.preset_id or "").lower().strip(), TOOLHEAD_EXTRUDER_MOUNT_CATALOG["default"]
    )
    return str(mount["default_extruder_id"])


def resolve_probe_and_board_mounts(spec: PrinterSpec) -> dict[str, Any]:
    """Resolve physical eddy-current probe & toolhead board mount datums, masses, and compatibility.

    Loads exact 3D port coordinates (``adxl_sensor``, ``coil_center``, ``umbilical_exit``,
    ``umbilical_strain_relief``) and masses from baked asset manifests under
    ``src/printsim/assets/hardware/{probes,toolhead_boards,mounts}/`` with Pyodide-safe fallbacks.
    All offset vectors are expressed relative to the X-beam centerline ``[dx, dy, dz]`` (mm).
    """
    from printsim.schema.printer import (
        EXTRUDER_CATALOG,
        PROBE_MOUNT_CATALOG,
        TOOLHEAD_BOARD_CATALOG,
        TOOLHEAD_BOARD_MOUNT_TYPE_CATALOG,
        Z_PROBE_CATALOG,
    )

    th = spec.toolhead
    th_pid = (th.preset_id or "").lower().strip()
    probe_dy_mm = float(resolve_z_probe(spec)["cog_y_shift_mm"])
    noz_mm = np.array(th.nozzle_offset_mm, dtype=float) + np.array([0.0, probe_dy_mm, 0.0], dtype=float)
    cog_mm = np.array(th.cog_offset_mm, dtype=float) + np.array([0.0, probe_dy_mm, 0.0], dtype=float)

    # --- 1. Eddy-current probe & per-toolhead probe mount ---
    probe_id = str(th.z_probe_type)
    p_cat = Z_PROBE_CATALOG.get(probe_id, Z_PROBE_CATALOG["static_eddy"])
    is_eddy_variant = probe_id in (
        "cartographer_v3",
        "cartographer_flat",
        "cartographer_low_profile",
        "beacon_revh",
        "beacon_low_profile",
    )
    pm_cat = PROBE_MOUNT_CATALOG.get(
        th_pid,
        {
            "toolhead_preset_id": th_pid or "custom",
            "mount_asset_id": None,
            "name": "Generic Lower Eddy-Probe Bracket",
            "y_offset_from_nozzle_mm": 23.0,
            "nozzle_recess_z_mm": 2.8,
            "mount_mass_g": 7.0,
            "mount_stiffness_n_per_mm": 150.0,
            "is_integrated_chassis": False,
            "is_polymer": True,
            "port0_mm": [0.0, 0.0, 0.0],
            "port1_mm": [0.0, 5.5, -22.0],
            "compatible_probes": [
                "cartographer_v3",
                "cartographer_flat",
                "cartographer_low_profile",
                "beacon_revh",
                "beacon_low_profile",
            ],
        },
    )

    probe_asset_id = p_cat.get("asset_id")
    probe_man = _safe_asset_manifest("probes", probe_asset_id) if probe_asset_id else None
    pm_asset_id = pm_cat.get("mount_asset_id") if is_eddy_variant else None
    pm_man = _safe_asset_manifest("mounts", pm_asset_id) if pm_asset_id else None

    probe_ports = (probe_man or {}).get("ports") or {}
    y_off_nozzle = float(
        (pm_man or {}).get("y_offset_from_nozzle_mm", pm_cat["y_offset_from_nozzle_mm"])
    )
    z_recess = float(
        (probe_man or {}).get("nozzle_recess_z_mm", p_cat.get("nozzle_recess_z_mm", 2.8))
    )
    coil_local = np.array(
        probe_ports.get("coil_center", p_cat.get("coil_local_offset_mm", [0.0, -14.5, -1.6])),
        dtype=float,
    )
    adxl_local = np.array(
        probe_ports.get("adxl_sensor", p_cat.get("adxl_local_offset_mm", [4.0, -2.5, 0.45])),
        dtype=float,
    )
    conn_local = np.array(
        probe_ports.get("connector_exit", p_cat.get("connector_exit_local_mm", [0.0, 2.0, 5.0])),
        dtype=float,
    )
    # Coil center sits behind the nozzle (+Y) and slightly above nozzle tip (+Z recess)
    coil_mm = noz_mm + np.array([0.0, y_off_nozzle, z_recess], dtype=float)
    probe_mount_mm = coil_mm - coil_local
    probe_adxl_mm = probe_mount_mm + adxl_local
    probe_conn_mm = probe_mount_mm + conn_local
    probe_adxl_rel_noz_mm = probe_adxl_mm - noz_mm

    pm_port1 = np.array(
        (pm_man or {}).get("port1_mm", pm_cat.get("port1_mm", [0.0, 5.5, -22.0])),
        dtype=float,
    )
    probe_mount_base_mm = probe_mount_mm - pm_port1

    if is_eddy_variant:
        probe_mass_g = (
            float(probe_man["mass_kg"]) * 1000.0
            if probe_man and probe_man.get("mass_kg") is not None
            else float(p_cat.get("probe_mass_g", p_cat.get("added_mass_g", 0.0)))
        )
        mount_mass_g = (
            float(pm_man["mass_kg"]) * 1000.0
            if pm_man and pm_man.get("mass_kg") is not None
            else float(pm_cat.get("mount_mass_g", 0.0))
        )
    else:
        probe_mass_g = 0.0
        mount_mass_g = 0.0

    probe_compatible = (
        not is_eddy_variant
        or (
            th_pid in (p_cat.get("compatible_toolheads") or ())
            or th_pid == ""
            or th_pid not in PROBE_MOUNT_CATALOG
        )
    )
    if is_eddy_variant and th_pid in PROBE_MOUNT_CATALOG:
        probe_compatible = probe_id in (pm_cat.get("compatible_probes") or ())

    probe_info: dict[str, Any] = {
        "probe_id": probe_id,
        "probe_family": str(p_cat.get("probe_family", "generic_eddy")),
        "is_eddy_variant": is_eddy_variant,
        "onboard_accel": p_cat.get("onboard_accel"),
        "adxl_source_id": p_cat.get("adxl_source_id"),
        "probe_asset_id": probe_asset_id,
        "probe_visual_glb_url": (probe_man or {}).get("visual_url") or (probe_man or {}).get("visual_glb_url"),
        "mount_asset_id": pm_asset_id,
        "mount_visual_glb_url": (pm_man or {}).get("visual_url") or (pm_man or {}).get("visual_glb_url"),
        "mount_name": str(pm_cat.get("name", "")),
        "is_integrated_chassis": bool(pm_cat.get("is_integrated_chassis", False)),
        "is_polymer_mount": bool(pm_cat.get("is_polymer", True)),
        "compatible": bool(probe_compatible),
        "probe_mass_g": round(probe_mass_g, 2),
        "mount_mass_g": round(mount_mass_g, 2),
        "total_added_mass_g": round(probe_mass_g + mount_mass_g, 2),
        "mount_stiffness_n_per_mm": float(pm_cat.get("mount_stiffness_n_per_mm", 150.0)),
        "y_offset_from_nozzle_mm": round(y_off_nozzle, 2),
        "nozzle_recess_z_mm": round(z_recess, 2),
        "mount_base_offset_mm": [round(float(v), 2) for v in probe_mount_base_mm],
        "probe_mount_offset_mm": [round(float(v), 2) for v in probe_mount_mm],
        "coil_offset_mm": [round(float(v), 2) for v in coil_mm],
        "adxl_offset_mm": [round(float(v), 2) for v in probe_adxl_mm],
        "adxl_rel_nozzle_mm": [round(float(v), 2) for v in probe_adxl_rel_noz_mm],
        "connector_exit_offset_mm": [round(float(v), 2) for v in probe_conn_mm],
    }

    # --- 1b. Direct-drive extruder + NEMA14 stepper placement & rear motor face datum ---
    ext_cfg_id = str(getattr(th.extruder, "preset_id", "auto") or "auto")
    th_ext_mount = TOOLHEAD_EXTRUDER_MOUNT_CATALOG.get(
        th_pid, TOOLHEAD_EXTRUDER_MOUNT_CATALOG["default"]
    )
    default_ext_id = str(th_ext_mount["default_extruder_id"])
    eff_ext_id = effective_extruder_id(th)

    ext_cat = EXTRUDER_CATALOG.get(eff_ext_id, EXTRUDER_CATALOG["sherpa_mini"])
    has_integrated_ext = bool(th_ext_mount.get("has_integrated_extruder_mesh", False))
    # Only render external extruder GLB when toolhead GLB doesn't already bake the same extruder
    render_external_ext = (
        eff_ext_id not in ("bowden_remote", "cw2_integrated", "monolith_worm_integrated", "bambu_h2s_integrated")
        and (not has_integrated_ext or eff_ext_id != default_ext_id)
    )
    ext_asset_id = ext_cat.get("asset_id") if render_external_ext else None
    ext_man = _safe_asset_manifest("extruders", ext_asset_id) if ext_asset_id else None
    ext_ports = (ext_man or {}).get("ports") or {}

    try:
        _, bolt_face_m = x_carriage_mount_points_m(spec)
        p0_xbeam_mm = np.asarray(bolt_face_m, dtype=float) * 1000.0
    except Exception:
        p0_xbeam_mm = np.array([0.0, -20.0, 0.0], dtype=float)

    mount_pad_local = np.asarray(th_ext_mount["mount_pad_from_port0_mm"], dtype=float)
    ext_base_mm = p0_xbeam_mm + mount_pad_local

    if eff_ext_id == "bowden_remote":
        stepper_rear_mm: np.ndarray | None = None
        filament_inlet_mm = ext_base_mm + np.array([0.0, 0.0, 10.0], dtype=float)
        ext_umb_tie_mm = ext_base_mm + np.array([10.0, 4.0, 12.0], dtype=float)
    elif has_integrated_ext and not render_external_ext and th_ext_mount.get("integrated_stepper_rear_from_port0_mm") is not None:
        stepper_rear_mm = p0_xbeam_mm + np.asarray(
            th_ext_mount["integrated_stepper_rear_from_port0_mm"], dtype=float
        )
        filament_inlet_mm = ext_base_mm + np.array([0.0, 0.0, 45.0], dtype=float)
        if th_ext_mount.get("integrated_umbilical_tie_from_port0_mm") is not None:
            ext_umb_tie_mm = p0_xbeam_mm + np.asarray(
                th_ext_mount["integrated_umbilical_tie_from_port0_mm"], dtype=float
            )
        else:
            ext_umb_tie_mm = stepper_rear_mm + np.array([0.0, 0.0, 18.0], dtype=float)
    else:
        sr_local = np.asarray(
            ext_ports.get(
                "stepper_rear_face",
                ext_cat.get("stepper_rear_face_local_mm") or [0.0, 28.0, 22.0],
            ),
            dtype=float,
        )
        fi_local = np.asarray(
            ext_ports.get(
                "filament_inlet",
                ext_cat.get("filament_inlet_local_mm") or [0.0, -1.0, 37.5],
            ),
            dtype=float,
        )
        ut_local = np.asarray(
            ext_ports.get(
                "umbilical_tie",
                ext_cat.get("umbilical_tie_local_mm") or [0.0, 33.0, 40.0],
            ),
            dtype=float,
        )
        stepper_rear_mm = ext_base_mm + sr_local
        filament_inlet_mm = ext_base_mm + fi_local
        ext_umb_tie_mm = ext_base_mm + ut_local

    extruder_info: dict[str, Any] = {
        "active": eff_ext_id != "bowden_remote",
        "preset_id": eff_ext_id,
        "configured_preset_id": ext_cfg_id,
        "name": str(ext_cat["name"]),
        "short_name": str(ext_cat["short_name"]),
        "asset_id": ext_asset_id,
        "visual_glb_url": (ext_man or {}).get("visual_url") or (ext_man or {}).get("visual_glb_url"),
        "has_integrated_extruder_mesh": bool(has_integrated_ext and not render_external_ext),
        "mass_g": float(ext_cat.get("mass_g", 115.0)),
        "gear_ratio": float(ext_cat.get("gear_ratio", 5.0)),
        "motor_id": ext_cat.get("motor_id"),
        "extruder_base_offset_mm": [round(float(v), 2) for v in ext_base_mm],
        "stepper_rear_face_offset_mm": (
            [round(float(v), 2) for v in stepper_rear_mm] if stepper_rear_mm is not None else None
        ),
        "filament_inlet_offset_mm": [round(float(v), 2) for v in filament_inlet_mm],
        "umbilical_tie_offset_mm": [round(float(v), 2) for v in ext_umb_tie_mm],
    }

    # --- 2. Toolhead board & physical mount bracket ---
    board = th.toolhead_board
    b_pid = str(board.preset_id)
    b_cat = TOOLHEAD_BOARD_CATALOG.get(b_pid, TOOLHEAD_BOARD_CATALOG["none"])
    eff_mt = board.resolved_mount_type
    mt_cat = TOOLHEAD_BOARD_MOUNT_TYPE_CATALOG.get(eff_mt)

    board_asset_id = b_cat.get("asset_id") if board.is_active else None
    board_man = _safe_asset_manifest("toolhead_boards", board_asset_id) if board_asset_id else None
    is_42_board = b_pid in ("board_42", "ebb42") or eff_mt == "rear_nema17_standoff"
    standoff_size_mm = 42 if is_42_board else 36
    is_metal_standoff = board.mount_style == "rigid_cnc" or eff_mt == "cnc_mount"
    custom_bm_asset = th_ext_mount.get("default_board_mount_asset_id")
    use_custom_printed_mount = bool(
        board.is_active
        and custom_bm_asset
        and eff_mt == "rear_nema14_standoff"
        and (board.mount_type == "auto" or not is_metal_standoff)
    )
    if use_custom_printed_mount:
        bm_asset_id = str(custom_bm_asset)
    elif board.is_active and b_pid in ("board_36", "board_42"):
        bm_asset_id = f"standoff_{standoff_size_mm}_{'metal' if is_metal_standoff else 'printed'}"
    elif board.is_active and is_metal_standoff and eff_mt in ("rear_nema14_standoff", "rear_nema17_standoff", "cnc_mount"):
        bm_asset_id = f"standoff_{standoff_size_mm}_metal"
    else:
        bm_asset_id = (mt_cat or {}).get("asset_id") if (board.is_active and mt_cat is not None) else None
    bm_man = _safe_asset_manifest("mounts", bm_asset_id) if bm_asset_id else None

    b_ports = (board_man or {}).get("ports") or {}
    bm_ports = (bm_man or {}).get("ports") or {}

    def _rot_z_mm(vec: np.ndarray, deg: float) -> np.ndarray:
        if abs(deg) <= 1e-3:
            return vec
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        return np.array([vec[0] * c - vec[1] * s, vec[0] * s + vec[1] * c, vec[2]], dtype=float)

    mount_yaw_deg = (
        float(th_ext_mount.get("integrated_stepper_yaw_deg", 0.0))
        if (has_integrated_ext and not render_external_ext and stepper_rear_mm is not None)
        else 0.0
    )

    b_adxl_local = _rot_z_mm(
        np.array(
            b_ports.get("adxl_sensor", b_cat.get("adxl_local_offset_mm", [0.0, 0.0, 0.0])),
            dtype=float,
        ),
        mount_yaw_deg,
    )
    b_umb_local = _rot_z_mm(
        np.array(
            b_ports.get("umbilical_exit", b_cat.get("umbilical_exit_local_mm", [0.0, 5.0, 18.0])),
            dtype=float,
        ),
        mount_yaw_deg,
    )
    bm_board_off = _rot_z_mm(
        np.array(
            bm_ports.get("board_mount", (mt_cat or {}).get("board_offset_from_base_mm", [0.0, 6.0, 0.0])),
            dtype=float,
        ),
        mount_yaw_deg,
    )
    bm_relief_local = _rot_z_mm(
        np.array(
            bm_ports.get(
                "umbilical_strain_relief",
                (mt_cat or {}).get("strain_relief_local_mm", [0.0, 5.0, 28.0]),
            ),
            dtype=float,
        ),
        mount_yaw_deg,
    )

    compat_warnings: list[str] = []
    board_compat = True
    mount_compat = True
    if board.is_active:
        compat_th = b_cat.get("compatible_toolheads") or ()
        if th_pid and compat_th and th_pid not in compat_th:
            board_compat = False
            compat_warnings.append(
                f"Toolhead board '{b_pid}' is not natively patterned for toolhead '{th_pid}'."
            )
        if mt_cat is not None:
            if b_pid != "none" and b_pid not in (mt_cat.get("compatible_boards") or ()):
                mount_compat = False
                compat_warnings.append(
                    f"Board mount '{eff_mt}' bolt pattern does not match board '{b_pid}'."
                )
            mt_th = mt_cat.get("compatible_toolheads") or ()
            if th_pid and mt_th and th_pid not in mt_th:
                mount_compat = False
                compat_warnings.append(
                    f"Board mount '{eff_mt}' is not natively designed for toolhead '{th_pid}'."
                )

    bowden_board_mount_mm: np.ndarray | None = None
    if th_ext_mount.get("bowden_board_mount_from_port0_mm") is not None:
        bowden_board_mount_mm = p0_xbeam_mm + np.asarray(
            th_ext_mount["bowden_board_mount_from_port0_mm"], dtype=float
        )

    if board.is_active and mt_cat is not None:
        cat_default_cog = np.asarray(b_cat.get("cog_offset_mm", [0.0, -18.0, 36.0]), dtype=float)
        cur_cog_arr = np.asarray(board.cog_offset_mm, dtype=float)
        is_custom_manual_cog = (
            board.mount_type == "auto"
            and b_pid not in ("board_36", "board_42")
            and float(np.linalg.norm(cur_cog_arr)) > 1.0
            and float(np.linalg.norm(cur_cog_arr - cat_default_cog)) > 1.0
        )
        if is_custom_manual_cog:
            # Preserve explicit user-edited cog_offset_mm & sensor_offset_mm on mount_type='auto'
            board_mount_face_mm = cur_cog_arr
            mount_base_mm = board_mount_face_mm - bm_board_off
            board_adxl_mm = np.array(board.sensor_offset_mm, dtype=float)
            bm_added_mass_g = 0.0
        else:
            # Bolt flush onto stepper rear face (or rear chassis pad on Bowden toolheads)
            base_def = np.array(mt_cat.get("default_attach_offset_mm", [0.0, -24.0, 26.0]), dtype=float)
            anchor_mm = stepper_rear_mm if stepper_rear_mm is not None else bowden_board_mount_mm
            if eff_mt in ("rear_nema14_standoff", "rear_nema17_standoff", "cnc_mount") and anchor_mm is not None:
                mount_base_mm = anchor_mm.copy()
            elif eff_mt == "sb_cowl_internal":
                if anchor_mm is not None:
                    mount_base_mm = anchor_mm.copy()
                else:
                    mount_base_mm = np.array([0.0, min(float(cog_mm[1]) + 8.0, -26.0), max(float(cog_mm[2]) + 8.0, 22.0)], dtype=float)
            elif eff_mt == "top_bracket":
                if anchor_mm is not None:
                    mount_base_mm = anchor_mm + np.array([0.0, 0.0, 10.0], dtype=float)
                else:
                    mount_base_mm = np.array([0.0, min(float(cog_mm[1]) + 16.0, -16.0), max(float(cog_mm[2]) + 26.0, 36.0)], dtype=float)
            elif anchor_mm is not None:
                mount_base_mm = anchor_mm.copy()
            else:
                mount_base_mm = np.array(
                    [
                        0.0,
                        min(float(cog_mm[1]) + 14.0, float(base_def[1])),
                        max(float(cog_mm[2]) + 14.0, float(base_def[2])),
                    ],
                    dtype=float,
                )
            board_mount_face_mm = mount_base_mm + bm_board_off
            board_adxl_mm = board_mount_face_mm + b_adxl_local
            # Only add bracket mass delta when user explicitly selects a physical mount_type != 'auto' (or generic 36/42 board)
            if board.mount_type == "auto" and b_pid not in ("board_36", "board_42"):
                bm_added_mass_g = 0.0
            else:
                bm_added_mass_g = (
                    float(bm_man["mass_kg"]) * 1000.0
                    if bm_man and bm_man.get("mass_kg") is not None
                    else float(mt_cat.get("mass_g", 0.0))
                )
        if bm_ports.get("umbilical_exit") is not None and not is_custom_manual_cog:
            bm_umb_exit_local = _rot_z_mm(np.array(bm_ports["umbilical_exit"], dtype=float), mount_yaw_deg)
            board_umb_exit_mm = mount_base_mm + bm_umb_exit_local
        else:
            board_umb_exit_mm = board_mount_face_mm + b_umb_local
        strain_relief_mm = mount_base_mm + bm_relief_local
        # StealthBurner CW2 has an integrated tall rear cable-door strain-relief tower (sb_body_168);
        # route the umbilical from the board/CW2 exit flush up to the tower tip so it attaches cleanly.
        if th_pid in ("stealthburner", "stealthburner_tap") and not is_custom_manual_cog:
            strain_relief_mm = ext_umb_tie_mm.copy()
            if float(strain_relief_mm[2] - board_umb_exit_mm[2]) < 12.0 or float(
                np.linalg.norm(strain_relief_mm[:2] - board_umb_exit_mm[:2])
            ) > 10.0:
                board_umb_exit_mm = strain_relief_mm + np.array([0.6, -2.0, -28.5], dtype=float)
        bm_catalog_mass_g = (
            float(bm_man["mass_kg"]) * 1000.0
            if bm_man and bm_man.get("mass_kg") is not None
            else float(mt_cat.get("mass_g", 0.0))
        )
    else:
        mount_base_mm = np.array([0.0, -20.0, max(24.0, float(cog_mm[2]) + 16.0)], dtype=float)
        board_mount_face_mm = mount_base_mm.copy()
        board_adxl_mm = np.array(board.sensor_offset_mm, dtype=float) if board.is_active else noz_mm.copy()
        board_umb_exit_mm = np.array([0.0, -18.0, max(26.0, float(cog_mm[2]) + 18.0)], dtype=float)
        strain_relief_mm = board_umb_exit_mm + np.array([0.0, 6.0, 22.0], dtype=float)
        bm_added_mass_g = 0.0
        bm_catalog_mass_g = 0.0

    board_info: dict[str, Any] = {
        "active": bool(board.is_active),
        "preset_id": b_pid,
        "mount_type_configured": str(board.mount_type),
        "mount_type": eff_mt,
        "mount_style": str(board.mount_style),
        "board_asset_id": board_asset_id,
        "board_visual_glb_url": (board_man or {}).get("visual_url") or (board_man or {}).get("visual_glb_url"),
        "mount_asset_id": bm_asset_id,
        "mount_visual_glb_url": (bm_man or {}).get("visual_url") or (bm_man or {}).get("visual_glb_url"),
        "board_compatible": bool(board_compat),
        "mount_compatible": bool(mount_compat),
        "compatible": bool(board_compat and mount_compat),
        "compatibility_warnings": compat_warnings,
        "mount_mass_g": round(bm_catalog_mass_g, 2),
        "mount_added_mass_g": round(bm_added_mass_g, 2),
        "mount_stiffness_n_per_mm": (
            float(mt_cat["mount_stiffness_n_per_mm"]) if mt_cat is not None else float(board.mount_stiffness_n_per_mm)
        ),
        "is_polymer_mount": bool(not is_metal_standoff and (mt_cat or {}).get("is_polymer", True)),
        "standoff_size_mm": standoff_size_mm,
        "standoff_count": 4 if standoff_size_mm == 42 else 2,
        "standoff_length_mm": float((bm_man or {}).get("standoff_length_mm", 10.0)),
        "standoff_material": "metal" if is_metal_standoff else "printed",
        "mount_base_offset_mm": [round(float(v), 2) for v in mount_base_mm],
        "mount_yaw_deg": round(mount_yaw_deg, 2),
        "board_offset_mm": [round(float(v), 2) for v in board_mount_face_mm],
        "adxl_offset_mm": [round(float(v), 2) for v in board_adxl_mm],
        "umbilical_exit_offset_mm": [round(float(v), 2) for v in board_umb_exit_mm],
        "strain_relief_offset_mm": [round(float(v), 2) for v in strain_relief_mm],
    }

    return {
        "probe": probe_info,
        "extruder": extruder_info,
        "board_mount": board_info,
        "accelerometer_source_configured": str(th.accelerometer_source),
        "accelerometer_source_resolved": str(th.resolved_accelerometer_source),
    }


def resolve_toolhead_hardware_accessories(spec: PrinterSpec) -> dict[str, Any]:
    """Resolve what changes the weighed toolhead's mass and CoG: optional CAD accessories (Ti bottom
    brace, nozzle shield) and a metal X-carriage mount (``resolve_carriage_mount_mass_swap``)."""
    th_pid = (spec.toolhead.preset_id or "").lower().strip()
    he_pid = (spec.toolhead.hotend.preset_id or "").lower().strip()
    is_mbt = th_pid == "microwaved_bowden"
    is_tricorn = he_pid.startswith("tricorn_")
    mbt_brace_compatible = is_mbt and he_pid == "tricorn_long"
    trinity_brace_compatible = (
        (th_pid == "trinity_1_6_dav" and he_pid == "trianglelab_dragon_ace_volcano")
        or (th_pid == "trinity_1_6_chube" and he_pid == "chube_compact")
    )
    brace_compatible = mbt_brace_compatible or trinity_brace_compatible
    shield_compatible = is_mbt and (is_tricorn or not he_pid)

    use_brace = bool(getattr(spec.toolhead, "use_hotend_bottom_brace", True))
    raw_shield = str(getattr(spec.toolhead, "nozzle_shield_mode", "auto") or "auto").lower().strip()

    options: list[str] = []
    if is_mbt and is_tricorn:
        options = ["microwaved", "stock", "none"]
    elif is_tricorn:
        options = ["stock", "none"]
    elif shield_compatible:
        options = ["microwaved", "none"]

    if not options:
        resolved_shield = "none" if (is_mbt and he_pid and not is_tricorn) else "stock"
    elif raw_shield == "auto":
        resolved_shield = "microwaved" if shield_compatible else "stock"
    elif raw_shield in options:
        resolved_shield = raw_shield
    else:
        resolved_shield = options[0]

    base_body_g = float(spec.toolhead.total_mass_g)
    base_hotend_g = float(spec.toolhead.hotend.mass_g)
    base_total_g = max(base_body_g + base_hotend_g, 1.0)
    base_cog_mm = np.array(spec.toolhead.cog_offset_mm, dtype=float)
    noz_mm = np.array(spec.toolhead.nozzle_offset_mm, dtype=float)

    body_delta_g = 0.0
    hotend_delta_g = 0.0
    moment_delta_g_mm = np.zeros(3, dtype=float)

    # Microwaved dressed preset baseline (130 g) includes its Ti bottom brace (1.67 g) and optional Ti shield (1.27 g).
    # Only include the Ti bottom brace toggle delta when paired with the matching 66 mm Tricorn Long envelope.
    # (Trinity's unibody heatsink/shell brace is integral to the main printed chassis — 0 g mass delta.)
    if mbt_brace_compatible and not use_brace:
        body_delta_g -= _MBT_TI_BRACE_MASS_G
        moment_delta_g_mm -= _MBT_TI_BRACE_MASS_G * (noz_mm + _MBT_TI_BRACE_REL_NOZ_MM)

    if shield_compatible and resolved_shield != "microwaved":
        body_delta_g -= _MBT_SHIELD_MASS_G
        moment_delta_g_mm -= _MBT_SHIELD_MASS_G * (noz_mm + _MBT_SHIELD_REL_NOZ_MM)

    # Stock Tricorn catalog baseline (62 g Long / 52 g Short) includes the stock Ti bucket shield (2.67 g).
    if is_tricorn and resolved_shield != "stock":
        hotend_delta_g -= _TRICORN_STOCK_SHIELD_MASS_G
        moment_delta_g_mm -= _TRICORN_STOCK_SHIELD_MASS_G * (noz_mm + _TRICORN_STOCK_SHIELD_REL_NOZ_MM)

    accessory_body_delta_g = body_delta_g
    carriage_swap = resolve_carriage_mount_mass_swap(spec)
    body_delta_g += float(carriage_swap["delta_g"])
    moment_delta_g_mm += carriage_swap["moment_delta_g_mm"]

    # Toolhead PCB / onboard ADXL board mass & CoG shift (exact no-op when preset_id == "none" and mass_g == 0)
    pb_mounts = resolve_probe_and_board_mounts(spec)
    probe_info = pb_mounts["probe"]
    board_info = pb_mounts["board_mount"]

    if probe_info["is_eddy_variant"] and float(probe_info["total_added_mass_g"]) > 0.0:
        p_add_g = float(probe_info["total_added_mass_g"])
        body_delta_g += p_add_g
        moment_delta_g_mm += p_add_g * np.array(probe_info["probe_mount_offset_mm"], dtype=float)

    board = spec.toolhead.toolhead_board
    board_mass_g = float(board.mass_g) if board.is_active else 0.0
    if board_mass_g > 0.0:
        body_delta_g += board_mass_g
        moment_delta_g_mm += board_mass_g * np.array(board_info["board_offset_mm"], dtype=float)
    bm_added_g = float(board_info["mount_added_mass_g"])
    if bm_added_g > 0.0:
        body_delta_g += bm_added_g
        moment_delta_g_mm += bm_added_g * np.array(board_info["mount_base_offset_mm"], dtype=float)

    # Bolt-on Tuned Mass Damper (TMD) absorber mass on carriage/toolhead (exact no-op when 0)
    tmd_g = max(0.0, float(getattr(spec.toolhead, "tmd_mass_g", 0.0) or 0.0))
    if tmd_g > 0.0:
        body_delta_g += tmd_g
        # Mounted compactly near carriage / toolhead upper face
        moment_delta_g_mm += tmd_g * np.array((0.0, -18.0, 12.0), dtype=float)

    # Linear axis encoder X-rail readhead mass (+20 g on carriage, exact no-op when False)
    lin_enc_x_g = 20.0 if bool(getattr(spec.gantry, "linear_axis_encoders", False)) else 0.0
    if lin_enc_x_g > 0.0:
        body_delta_g += lin_enc_x_g
        moment_delta_g_mm += lin_enc_x_g * np.array((0.0, -10.0, 0.0), dtype=float)

    # Umbilical upper CoG shift when an explicit attach offset, USB umbilical, or support spine is configured
    umb_attach = spec.toolhead.umbilical_attach_offset_mm
    umb_support = spec.toolhead.umbilical_support
    umb_type = spec.toolhead.umbilical_type
    umb_shift_active = (
        umb_attach is not None
        or umb_support != "none"
        or umb_type == "usb_umbilical"
    )
    eff_body_g = max(base_body_g + body_delta_g, 10.0)
    # Scale printed toolhead shell/body mass portion when non-default runtime print_settings apply.
    ps_spec = getattr(spec, "print_settings", None)
    if ps_spec is not None and not ps_spec.is_default_noop:
        body_mat_ps = get_material(spec.toolhead.effective_body_material)
        if bool(body_mat_ps.is_printed_polymer):
            th_pid_ps = getattr(spec.toolhead, "preset_id", None)
            ps_th = ps_spec.resolve_for_part(th_pid_ps, "toolhead_chassis", "toolhead")
            if ps_th is not None:
                from printsim.fea.print_structure import (
                    VORON_DEFAULT_PRINT_SETTINGS,
                    print_settings_scale_factors,
                )

                _, ps_m = print_settings_scale_factors(ps_th, VORON_DEFAULT_PRINT_SETTINGS, 0.006)
                # Structural printed polymer shell is ~35% of dressed toolhead body mass (rest is motor/fans/carriage/hardware).
                printed_shell_g = eff_body_g * 0.35
                eff_body_g = max(eff_body_g + printed_shell_g * (ps_m - 1.0), 10.0)
    eff_hotend_g = max(base_hotend_g + hotend_delta_g, 5.0)
    eff_total_g = eff_body_g + eff_hotend_g
    eff_cog_mm = (base_total_g * base_cog_mm + moment_delta_g_mm) / max(eff_total_g, 1.0)
    if umb_shift_active:
        umb_g = float(spec.toolhead.effective_umbilical_mass_g)
        if umb_g > 0.0:
            if umb_attach is not None:
                attach_mm = np.array(umb_attach, dtype=float)
            elif board.is_active and board.mount_type != "auto":
                attach_mm = np.array(board_info["strain_relief_offset_mm"], dtype=float)
            else:
                attach_mm = np.array((0.0, -24.0, 48.0), dtype=float)
            # Half the moving umbilical bundle acts dynamically at the upper toolhead gland/strain relief
            m_umb_eff = 0.5 * umb_g
            eff_cog_mm = (eff_total_g * eff_cog_mm + m_umb_eff * attach_mm) / (eff_total_g + m_umb_eff)

    return {
        "use_hotend_bottom_brace": bool(use_brace and brace_compatible),
        "nozzle_shield_mode": resolved_shield,
        "nozzle_shield_options": options,
        "body_delta_g": round(body_delta_g, 2),
        "hotend_delta_g": round(hotend_delta_g, 2),
        "accessory_mass_delta_g": round(accessory_body_delta_g + hotend_delta_g, 2),
        "carriage_mount_mass_delta_g": round(float(carriage_swap["delta_g"]), 2),
        "carriage_mount_mass_basis": str(carriage_swap["basis"]),
        "printed_carriage_mass_g": (
            None if carriage_swap["printed_carriage_mass_g"] is None
            else round(float(carriage_swap["printed_carriage_mass_g"]), 2)
        ),
        "cnc_carriage_mass_g": (
            None if carriage_swap["cnc_carriage_mass_g"] is None
            else round(float(carriage_swap["cnc_carriage_mass_g"]), 2)
        ),
        "probe_mount": probe_info,
        "extruder": pb_mounts["extruder"],
        "board_mount": board_info,
        "accelerometer_source_configured": pb_mounts["accelerometer_source_configured"],
        "accelerometer_source_resolved": pb_mounts["accelerometer_source_resolved"],
        "effective_body_mass_g": eff_body_g,
        "effective_hotend_mass_g": eff_hotend_g,
        "effective_total_mass_g": eff_total_g,
        "effective_cog_offset_mm": (
            float(eff_cog_mm[0]),
            float(eff_cog_mm[1]),
            float(eff_cog_mm[2]),
        ),
    }


def _effective_toolhead_mass_kg(spec: PrinterSpec) -> float:
    """Return effective assembled toolhead mass (kg), including CAD accessories & X-carriage block delta."""
    from printsim.geometry import builder as _b

    acc = resolve_toolhead_hardware_accessories(spec)
    _, block_delta_g = _b.x_carriage_block_mass_delta_g(spec)
    return max((float(acc["effective_total_mass_g"]) + block_delta_g) * 1e-3, 0.03)


def compute_toolhead_link_props(
    spec: PrinterSpec,
    l_mount_m: float,
    l_stem_m: float,
) -> dict[str, float]:
    """Compute decoupled 3-stage series stiffness properties for carriage plate, body, and hotend.

    Stage 1 (``carriage_mount_material`` + rail carriage + Z-probe): rail Hertzian roll/pitch
    compliance in series with carriage backplate stiffness.
    Stage 2 (``body_material`` + ``internal_stiffness_n_per_mm``): toolhead housing flexure.
    Stage 3 (``hotend_mount_material`` + ``hotend.mount_style`` + ``hotend.structural_stiffness_n_per_mm``):
    hotend clamp in series with heatbreak/hotend neck cantilever stiffness.
    """
    probe_cfg = resolve_z_probe(spec)
    probe_comp = float(probe_cfg["compliance_factor"])
    probe_base_comp = max(float(probe_cfg["baseline_compliance_factor"]), 1e-6)
    probe_type = (getattr(spec.toolhead, "z_probe_type", None) or "static_eddy").lower().strip()
    is_sliding_tap = probe_type in ("printed_tap", "cnc_tap")
    # For rigid/docked probes, apply any mild catalog or user-override scalar to the carriage mount;
    # for sliding-rail Tap probes, model the internal vertical MGN9H/MGN7H rail + magnetic seat in series
    # instead of smearing a heuristic knockdown across the toolhead body and hotend clamp.
    non_tap_probe_comp = 1.0 if is_sliding_tap else probe_comp
    chamber_c = spec.frame.chamber_temp_c

    car_mat = get_material(spec.toolhead.effective_carriage_mount_material)
    body_mat = get_material(spec.toolhead.effective_body_material)
    hm_mat = get_material(spec.toolhead.effective_hotend_mount_material)

    e_car = (
        car_mat.effective_modulus_pa(chamber_c)
        * float(car_mat.bolted_joint_stiffness_factor)
        * non_tap_probe_comp
    )
    e_body = body_mat.effective_modulus_pa(chamber_c) * non_tap_probe_comp
    e_hm = (
        hm_mat.effective_modulus_pa(chamber_c)
        * float(hm_mat.bolted_joint_stiffness_factor)
        * non_tap_probe_comp
    )
    ps_spec = getattr(spec, "print_settings", None)
    if ps_spec is not None and not ps_spec.is_default_noop:
        from printsim.fea.print_structure import (
            VORON_DEFAULT_PRINT_SETTINGS,
            print_settings_scale_factors,
        )

        th_pid_ps = getattr(spec.toolhead, "preset_id", None)
        if bool(body_mat.is_printed_polymer):
            ps_b = ps_spec.resolve_for_part(th_pid_ps, "toolhead_chassis", "toolhead")
            if ps_b is not None:
                pk_b, _ = print_settings_scale_factors(ps_b, VORON_DEFAULT_PRINT_SETTINGS, 0.006)
                e_body *= pk_b
        if bool(car_mat.is_printed_polymer):
            ps_c = ps_spec.resolve_for_part("x_carriage", "carriage_backplate", "carriage", "toolhead")
            if ps_c is not None:
                pk_c, _ = print_settings_scale_factors(ps_c, VORON_DEFAULT_PRINT_SETTINGS, 0.008)
                e_car *= pk_c
        if bool(hm_mat.is_printed_polymer):
            ps_h = ps_spec.resolve_for_part("hotend_clamp", "toolhead_chassis", "toolhead")
            if ps_h is not None:
                pk_h, _ = print_settings_scale_factors(ps_h, VORON_DEFAULT_PRINT_SETTINGS, 0.006)
                e_hm *= pk_h
    body_retention = body_mat.modulus_retention_at_temp(chamber_c)

    cog_x_mm, cog_y_mm, _ = spec.toolhead.cog_offset_mm
    noz_z_drop_m = max(abs(float(spec.toolhead.nozzle_offset_mm[2])) * 1e-3, 0.030)
    is_axisymmetric = (
        spec.architecture == "delta"
        and abs(float(cog_x_mm)) < 1e-4
        and abs(float(cog_y_mm)) < 1e-4
    )

    # Stage 1: Linear rail carriage Hertzian stiffness + carriage mount backplate
    if spec.architecture != "delta":
        from printsim.fea.components import (
            dual_rail_steiner_efficiency,
            hertzian_rail_carriage_stiffness,
        )

        rail_qual = resolve_rail_quality(spec)
        car = hertzian_rail_carriage_stiffness(
            spec.gantry.x_rail_profile,
            preload=spec.gantry.effective_x_rail_preload,
            block_type=spec.gantry.rail_block_type,
            rail_quality=spec.gantry.rail_quality,
            preload_fraction_override=spec.model_overrides.rail_preload.preload_fraction,
            stiffness_mult_override=rail_qual["stiffness_mult"],
            drag_mult_override=rail_qual["drag_mult"],
        )
        is_dual = spec.gantry.effective_dual_x_rails
        car_mult = 2.0 if is_dual else 1.0
        cf_mount = spec.gantry.effective_cf_rail_mounting
        if is_dual:
            x_beam_h = get_profile(spec.gantry.x_beam_profile).height_m
            x_rail_prof_opt = PROFILE_CATALOG.get(spec.gantry.x_rail_profile)
            x_rail_h = x_rail_prof_opt.height_m if x_rail_prof_opt is not None else 0.015
            z_track = 0.5 * (x_beam_h + x_rail_h)
            eta_steiner = dual_rail_steiner_efficiency(spec.gantry.x_beam_profile, cf_mount)
            k_rx_car = 2.0 * car["k_rx_nm_rad"] + eta_steiner * 2.0 * car["k_yy_n_m"] * (z_track**2)
        else:
            k_rx_car = car["k_rx_nm_rad"]
        k_ry_car = car["k_ry_nm_rad"] * car_mult
        k_rz_car = car["k_rz_nm_rad"] * car_mult
        k_rad_car = 0.5 * (car["k_yy_n_m"] + car["k_zz_n_m"]) * car_mult

        x_beam_prof = get_profile(spec.gantry.x_beam_profile)
        x_rail_prof_opt = PROFILE_CATALOG.get(spec.gantry.x_rail_profile)
        w_rail_m = x_rail_prof_opt.width_m if x_rail_prof_opt is not None else 0.012
        if spec.gantry.rail_block_type == "H":
            l_block_m = 0.0299 if "mgn9" in spec.gantry.x_rail_profile else 0.0324
        else:
            l_block_m = 0.022

        if cf_mount != "none":
            # 3D orthotropic/isotropic Tet10 FEA calibrated rail-seat shell/wall stiffness on hollow tubes:
            # - Radial push-in: full-width compression contact (62.9 N/um on CF 1.8 mm MGN12H; 104 N/um Ti 1.2; 204 N/um Al 2.0)
            # - Single-wall bare roll: unilateral compression-only lift-off (1580 Nm/rad on CF 1.8 mm vs 3483 bilateral;
            #   partial thread-preload retention 2100 Nm/rad base on metal tubes)
            # - Two-wall printed PET-CF inserts: uses pet_cf_printed thermal retention (even inside metal tubes!)
            #   with 3D Tet10-calibrated roll core (k_wall + k_core -> 11.9 kNm/rad Ti 1.2, 15.2 kNm/rad Al 2.0)
            # - Machined Al 6061 metal inserts: temperature-invariant 68.9 GPa internal nut-bar/blocks
            x_beam_mat = get_material(spec.gantry.x_beam_material)
            t_wall_m = max(
                float(
                    x_beam_prof.wall_thickness_m
                    if x_beam_prof.wall_thickness_m is not None
                    else 2.0e-3
                ),
                0.8e-3,
            )
            b_face_m = max(x_beam_prof.width_m - 2.0 * t_wall_m, 0.004)
            e_axial_t = x_beam_mat.effective_modulus_pa(chamber_c)
            r_g_cf = x_beam_mat.shear_modulus_retention_at_temp(chamber_c)
            is_cf_beam = (
                spec.gantry.x_beam_profile.startswith("cf_")
                or spec.gantry.x_beam_material.startswith("carbon_fiber")
            )
            e_trans_pa = (
                max(0.25 * e_axial_t, 14.0e9 * r_g_cf) if is_cf_beam else e_axial_t
            )
            l_eff_m = l_block_m + b_face_m
            b_eff_m = max(b_face_m - 0.68 * w_rail_m, 0.30 * b_face_m)

            k_wall_rad_1 = (
                62.9e6
                * (e_trans_pa / 21.78e9)
                * ((t_wall_m / 0.0018) ** 1.75)
                * (l_eff_m / 0.0488)
                * ((0.00824 / b_eff_m) ** 2.15)
            )
            k_wall_roll_base = 1580.0 if is_cf_beam else 2100.0
            k_wall_roll_1 = (
                k_wall_roll_base
                * (e_trans_pa / 21.78e9)
                * ((t_wall_m / 0.0018) ** 1.40)
                * (l_eff_m / 0.0488)
                * ((0.00824 / b_eff_m) ** 2.20)
            )
            k_wall_pitch_1 = 10.8 * k_wall_roll_1

            if cf_mount == "metal_inserts":
                # Machined 6061-T6 aluminum internal nut-bar / blocks (temperature-invariant)
                k_core_rad = 0.45 * 68.9e9 * (w_rail_m * l_block_m) / (0.95 * b_face_m)
                k_seat_rad = (k_core_rad + k_wall_rad_1) * car_mult
                k_rad_car = (k_rad_car * k_seat_rad) / max(k_rad_car + k_seat_rad, 1e-9)
                if not is_dual:
                    k_seat_roll_metal = k_wall_roll_1 + 36000.0 * ((w_rail_m / 0.012) ** 2)
                    k_rx_car = (k_rx_car * k_seat_roll_metal) / max(k_rx_car + k_seat_roll_metal, 1e-9)
            elif cf_mount == "two_wall_clamped_inserts":
                # 100%-infill annealed PET-CF core (E~5.5 GPa) + front-to-back M3 clamping
                pet_cf_ret = get_material("pet_cf_printed").modulus_retention_at_temp(chamber_c)
                insert_ret = min(pet_cf_ret, r_g_cf) if is_cf_beam else pet_cf_ret
                e_core_pa = 5.5e9 * max(0.35, insert_ret)
                k_core_rad = e_core_pa * (w_rail_m * l_block_m) / (0.95 * b_face_m)
                k_seat_rad = (k_core_rad + k_wall_rad_1) * car_mult
                k_rad_car = (k_rad_car * k_seat_rad) / max(k_rad_car + k_seat_rad, 1e-9)
                if not is_dual:
                    k_core_roll = 7200.0 * ((w_rail_m / 0.012) ** 2) * max(0.35, insert_ret)
                    k_seat_roll_2w = k_wall_roll_1 + k_core_roll
                    k_rx_car = (k_rx_car * k_seat_roll_2w) / max(k_rx_car + k_seat_roll_2w, 1e-9)
            else:
                # Single-wall bare: unsupported thin wall oil-cans under radial, unilateral roll & pitch loads
                k_seat_rad = k_wall_rad_1 * car_mult
                k_rad_car = (k_rad_car * k_seat_rad) / max(k_rad_car + k_seat_rad, 1e-9)
                if not is_dual:
                    k_rx_car = (k_rx_car * k_wall_roll_1) / max(k_rx_car + k_wall_roll_1, 1e-9)
                k_seat_pitch = k_wall_pitch_1 * car_mult
                k_ry_car = (k_ry_car * k_seat_pitch) / max(k_ry_car + k_seat_pitch, 1e-9)
        elif x_beam_prof.shape == "extrusion":
            # 3D Tet10 FEA calibrated HFS5-2020 T-slot shoulder seat compliance:
            # 271.7 N/um MGN12H & 183.2 N/um MGN9H radial; 8170 / 4980 Nm/rad single-rail lip roll;
            # 82.4 / 42.5 kNm/rad pitch (dual_top_bottom roll uses 3D-calibrated eta_steiner directly).
            l_scale = (l_block_m / 0.0324) ** 0.50
            k_seat_rad_ext = 270.0e6 * ((w_rail_m / 0.012) ** 1.35) * l_scale * car_mult
            k_rad_car = (k_rad_car * k_seat_rad_ext) / max(k_rad_car + k_seat_rad_ext, 1e-9)
            if not is_dual:
                # Isolate local T-slot shoulder lip flex (excluding half-beam torsion already in FEM)
                k_seat_roll_ext = 24000.0 * ((w_rail_m / 0.012) ** 1.70) * l_scale
                k_rx_car = (k_rx_car * k_seat_roll_ext) / max(k_rx_car + k_seat_roll_ext, 1e-9)
            k_seat_pitch_ext = 82400.0 * ((w_rail_m / 0.012) ** 2.20) * l_scale * car_mult
            k_ry_car = (k_ry_car * k_seat_pitch_ext) / max(k_ry_car + k_seat_pitch_ext, 1e-9)
    else:
        k_rx_car = k_ry_car = k_rz_car = 2500.0
        k_rad_car = 2.0e8

    r_car = float(spec.toolhead.carriage_plate_thickness_mm) / 5.0
    car_ratio = max(e_car / 2.1e9, 0.04)
    k_plate_t = 2.4e6 * car_ratio * r_car
    k_plate_rot_y = 1160.0 * car_ratio * (r_car**2.4)
    k_plate_rot_z = k_plate_rot_y if is_axisymmetric else 4500.0 * car_ratio * (r_car**2.4)

    tap_stiff = None
    tap_play_um = float(getattr(spec.issues, "tap_play_um", 0.0))
    if is_sliding_tap:
        from printsim.fea.components import tap_sliding_rail_stiffness

        tap_stiff = tap_sliding_rail_stiffness(
            probe_type,
            chamber_temp_c=chamber_c,
            rail_quality=spec.gantry.rail_quality,
            compliance_scale=probe_comp / probe_base_comp,
            play_um=tap_play_um,
        )
    if tap_stiff is not None:
        k_tap_t = 0.5 * (tap_stiff["k_x_n_m"] + tap_stiff["k_y_n_m"])
        k_plate_t = 1.0 / (1.0 / max(k_plate_t, 1.0) + 1.0 / max(k_tap_t, 1.0))
        k_plate_rot_y = 1.0 / (
            1.0 / max(k_plate_rot_y, 1.0) + 1.0 / max(tap_stiff["k_rx_nm_rad"], 1.0)
        )
        k_plate_rot_z = 1.0 / (
            1.0 / max(k_plate_rot_z, 1.0) + 1.0 / max(tap_stiff["k_ry_nm_rad"], 1.0)
        )
    elif tap_play_um > 0.0:
        # Carriage/rail play issue on a non-Tap carriage softens Stage 1 carriage seat
        play_scale = 1.0 / (1.0 + (tap_play_um / 45.0) ** 1.2)
        k_plate_t *= play_scale
        k_plate_rot_y *= play_scale
        k_plate_rot_z *= play_scale

    k_car_t = 1.0 / (1.0 / max(k_rad_car, 1.0) + 1.0 / max(k_plate_t, 1.0))
    k_car_rot_y = 1.0 / (1.0 / max(k_rx_car, 1.0) + 1.0 / max(k_plate_rot_y, 1.0))
    k_car_rot_z = 1.0 / (
        1.0 / max(0.5 * (k_ry_car + k_rz_car), 1.0) + 1.0 / max(k_plate_rot_z, 1.0)
    )
    k_car_rot_tor = 1.0 / (1.0 / max(k_rz_car, 1.0) + 1.0 / max(k_plate_rot_z, 1.0))
    k_r_car_eff = 3.0 / (1.0 / k_car_rot_y + 2.0 / k_car_rot_z)

    k_rail_carriage_n_m = 1.0 / (
        1.0 / max(k_rad_car, 1.0) + (noz_z_drop_m**2) / max(k_rx_car, 1.0)
    )
    k_backplate_only_n_m = 1.0 / (
        1.0 / max(k_plate_t, 1.0) + (noz_z_drop_m**2) / max(k_plate_rot_y, 1.0)
    )
    k_carriage_plate_n_m = 1.0 / (
        1.0 / max(k_car_t, 1.0) + (noz_z_drop_m**2) / max(k_car_rot_y, 1.0)
    )

    # Stage 2: Toolhead body housing (body_construction architecture OR legacy internal_stiffness)
    r_body = float(spec.toolhead.body_wall_thickness_mm) / 4.0
    body_ratio = max(e_body / 2.1e9, 0.04)
    th_cfg = resolve_toolhead_construction(spec)
    torsion_mult = float(th_cfg["torsion_mult"])
    bc = spec.toolhead.body_construction
    if bc is not None and bc in TOOLHEAD_CONSTRUCTION_CATALOG:
        k_body_n_m = (
            (float(th_cfg["body_stiffness_base_n_per_mm"]) * 1e3)
            * (body_ratio**0.72)
            * (r_body**1.35)
        )
    else:
        # C-04: Linear Stage 2 body/housing stiffness directly from internal_stiffness_n_per_mm (no < 350 power-law distortion)
        k_raw = max(float(th_cfg["body_stiffness_base_n_per_mm"]), 10.0)
        k_body_n_m = (k_raw * 1e3) * (body_ratio**0.55) * (r_body**1.35)
    k_body_rot_y = k_body_n_m * (0.091**2)
    k_body_rot_z = k_body_rot_y if is_axisymmetric else (3.3 * k_body_rot_y)

    # Combine Stage 1 & Stage 2 cleanly in series once (zero double-knockdown)
    k_stage12_t = 1.0 / (1.0 / max(k_car_t, 1.0) + 1.0 / max(k_body_n_m, 1.0))
    k_stage12_rot_y = 1.0 / (1.0 / max(k_car_rot_y, 1.0) + 1.0 / max(k_body_rot_y, 1.0))
    k_stage12_rot_z = 1.0 / (1.0 / max(k_car_rot_z, 1.0) + 1.0 / max(k_body_rot_z, 1.0))
    k_stage12_rot_tor = 1.0 / (1.0 / max(k_car_rot_tor, 1.0) + 1.0 / max(k_body_rot_z, 1.0))

    # Zero-cog fallback spring must stay strictly stiffer than infinitesimal cog > 0 beam
    k_plate_t_0 = 5000.0 * k_body_n_m * (car_ratio**0.35)
    k_t_spring = (
        (10.0 * k_rad_car * k_plate_t_0) / max(10.0 * k_rad_car + k_plate_t_0, 1e-9)
    ) * non_tap_probe_comp
    if tap_stiff is not None:
        # A sliding-rail Tap is its rail and seat in series, as in Stage 1 above, not a flat factor
        k_t_spring = 1.0 / (1.0 / max(k_t_spring, 1.0) + 1.0 / max(k_tap_t, 1.0))
    k_r_spring = 1.35 * max(k_stage12_rot_y, k_stage12_rot_z)

    e_mount_eff = math.sqrt(max(e_car, 1.0e5) * max(e_body, 1.0e5))
    nu_mount = 0.5 * (car_mat.poisson_ratio + body_mat.poisson_ratio)
    g_mount = e_mount_eff / (2.0 * (1.0 + nu_mount))

    l_m = max(float(l_mount_m), 1e-4)
    ei_y_raw = 62.0 * (k_body_n_m / 450.0e3)
    ei_z_raw = ei_y_raw if is_axisymmetric else (2.60 * ei_y_raw)
    gj_raw = ei_y_raw * (0.65 if is_axisymmetric else 0.85) * torsion_mult

    ei_y_eff = ei_y_raw * k_stage12_rot_y / max(k_stage12_rot_y + ei_y_raw / l_m, 1e-9)
    ei_z_eff = ei_z_raw * k_stage12_rot_z / max(k_stage12_rot_z + ei_z_raw / l_m, 1e-9)
    gj_eff = gj_raw * k_stage12_rot_tor / max(k_stage12_rot_tor + gj_raw / l_m, 1e-9)

    iy_mount = ei_y_eff / max(e_mount_eff, 1e5)
    iz_mount = ei_z_eff / max(e_mount_eff, 1e5)
    j_mount = gj_eff / max(g_mount, 1e5)
    area_mount = min(2.2e-4, 5.0e8 * l_m / max(e_mount_eff, 1e6))

    # Stage 3: Hotend clamp compliance + physical hotend structural stiffness
    clamp_cfg = resolve_hotend_clamp(spec)
    r_hm = float(spec.toolhead.hotend_mount_thickness_mm) / 8.0
    hm_ratio = max(e_hm / 2.1e9, 0.04)
    k_hotend_clamp_n_m = (
        (float(clamp_cfg["clamp_stiffness_base_n_per_mm"]) * 1e3)
        * (hm_ratio**0.45)
        * (r_hm**1.8)
    )

    k_hotend_unit_n_m = float(spec.toolhead.hotend.structural_stiffness_n_per_mm) * 1e3
    if spec.toolhead.hotend.preset_id is None:
        hb_mat_custom = get_material(spec.toolhead.hotend.heatbreak_material)
        hb_wall = max(float(spec.toolhead.hotend.heatbreak_wall_mm), 0.10)
        hb_scale = ((hb_mat_custom.youngs_modulus_pa / 110.0e9) ** 0.35) * (
            (hb_wall / 0.25) ** 0.30
        )
        k_hotend_unit_n_m *= float(np.clip(hb_scale, 0.55, 1.85))

    k_hotend_total_n_m = 1.0 / (
        1.0 / max(k_hotend_clamp_n_m, 1.0) + 1.0 / max(k_hotend_unit_n_m, 1.0)
    )

    hb_mat = get_material(spec.toolhead.hotend.heatbreak_material)
    e_stem = hb_mat.youngs_modulus_pa
    l_s = max(float(l_stem_m), 1e-4)
    k_stem_eff = k_hotend_total_n_m
    i_stem = float(np.clip(k_stem_eff * (l_s**3) / (3.0 * e_stem), 1e-15, 1e-4))
    j_stem = max(1.3 * i_stem, 1e-15)
    area_stem = min(1.2e-4, 5.0e8 * l_s / max(e_stem, 1e6))

    k_combined_tip_n_m = 1.0 / (
        1.0 / max(k_carriage_plate_n_m, 1.0)
        + 1.0 / max(k_body_n_m, 1.0)
        + 1.0 / max(k_hotend_total_n_m, 1.0)
    )

    return {
        "e_mount_eff": e_mount_eff,
        "g_mount": g_mount,
        "k_int_n_m": k_body_n_m,
        "k_rot_th": k_body_rot_y,
        "k_body_rot_y": k_body_rot_y,
        "k_body_rot_z": k_body_rot_z,
        "ei_y_raw": ei_y_raw,
        "ei_z_raw": ei_z_raw,
        "gj_raw": gj_raw,
        "k_t_spring": k_t_spring,
        "k_r_spring": k_r_spring,
        "area_mount": area_mount,
        "iy_mount": iy_mount,
        "iz_mount": iz_mount,
        "j_mount": j_mount,
        "e_stem": e_stem,
        "k_stem_eff": k_stem_eff,
        "area_stem": area_stem,
        "i_stem": i_stem,
        "j_stem": j_stem,
        "k_rail_carriage_n_per_mm": k_rail_carriage_n_m * 1e-3,
        "k_backplate_only_n_per_mm": k_backplate_only_n_m * 1e-3,
        "k_carriage_plate_n_per_mm": k_carriage_plate_n_m * 1e-3,
        "k_body_n_per_mm": k_body_n_m * 1e-3,
        "k_hotend_clamp_n_per_mm": k_hotend_clamp_n_m * 1e-3,
        "k_hotend_total_n_per_mm": k_hotend_total_n_m * 1e-3,
        "k_combined_toolhead_n_per_mm": k_combined_tip_n_m * 1e-3,
        "k_car_t": k_car_t,
        "k_car_rot_y": k_car_rot_y,
        "k_car_rot_z": k_car_rot_z,
        "k_car_rot_tor": k_car_rot_tor,
        "k_rad_car": k_rad_car,
        "k_rx_car": k_rx_car,
        "k_ry_car": k_ry_car,
        "k_rz_car": k_rz_car,
        "probe_comp": probe_comp,
        "non_tap_probe_comp": non_tap_probe_comp,
        "tap_stiff": tap_stiff,
    }


def _skew_3x3(vec: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=float,
    )


def _has_cad_asset(category: str, asset_id: str | None) -> bool:
    if not asset_id:
        return False
    try:
        from printsim.cad_assets.registry import has_hardware_asset
    except ImportError:
        return False
    return bool(has_hardware_asset(category, asset_id))


def _load_cad_superelement(
    category: str,
    asset_id: str | None,
    *,
    material_id: str | None = None,
    chamber_temp_c: float = 25.0,
    stiffness_mult: float = 1.0,
    print_settings=None,
    characteristic_thickness_m: float | None = None,
    subpart_print_settings: dict | None = None,
    use_braced_port: bool = False,
):
    if not asset_id:
        return None
    try:
        from printsim.cad_assets.registry import load_superelement
    except ImportError:
        return None
    extra_kw: dict[str, Any] = {}
    if print_settings is not None:
        extra_kw["print_settings"] = print_settings
    if characteristic_thickness_m is not None:
        extra_kw["characteristic_thickness_m"] = characteristic_thickness_m
    if subpart_print_settings is not None:
        extra_kw["subpart_print_settings"] = subpart_print_settings
    if use_braced_port:
        extra_kw["use_braced_port"] = True
    try:
        return load_superelement(
            category,
            asset_id,
            material_id=material_id,
            chamber_temp_c=chamber_temp_c,
            stiffness_mult=stiffness_mult,
            **extra_kw,
        )
    except TypeError:
        if "use_braced_port" in extra_kw:
            extra_kw.pop("use_braced_port")
            return load_superelement(
                category,
                asset_id,
                material_id=material_id,
                chamber_temp_c=chamber_temp_c,
                stiffness_mult=stiffness_mult,
                **extra_kw,
            )
        raise


def _invert_6x6_spd(mat: np.ndarray) -> np.ndarray:
    m_sym = 0.5 * (np.asarray(mat, dtype=float) + np.asarray(mat, dtype=float).T)
    diag_m = np.maximum(np.diag(m_sym), 1e-18)
    s = 1.0 / np.sqrt(diag_m)
    m_scaled = (s[:, None] * m_sym) * s[None, :]
    try:
        inv_scaled = np.linalg.inv(m_scaled)
    except np.linalg.LinAlgError:
        inv_scaled = np.linalg.pinv(m_scaled, rcond=1e-10)
    inv_m = (s[:, None] * inv_scaled) * s[None, :]
    return 0.5 * (inv_m + inv_m.T)


def _series_combine_superelement_kbb(
    K_bb: np.ndarray,
    C_series_6x6: np.ndarray,
    dp_asm_m: np.ndarray,
    c_cad_scale_diag: np.ndarray | None = None,
    dp_cad_m: np.ndarray | None = None,
    c_cad_pre_scale_diag: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine 12x12 CAD boundary stiffness in series with 6x6 mount/clamp compliance.

    When ``dp_cad_m`` is provided (e.g. a CAD toolhead whose Port 1 hotend pocket sits at a
    different offset from Port 0 than the global assembly's ``toolhead_cog`` node), rigidly
    shifts ``C_cad`` from ``dp_cad_m`` to ``dp_asm_m`` via ``T_shift @ C_cad @ T_shift.T`` so
    lateral-to-pitch cross-coupling has the exact physical sign and shear center at ``dp_asm_m``.
    Optional ``c_cad_pre_scale_diag`` applies a congruence compliance scaling on ``C_cad``
    before shifting (e.g., dual-point braced pitch/roll stiffening across a boxed chassis).

    Returns ``(K_12_eff, K_11_eff, C_eff)`` with exact 6 rigid-body zero modes at ``dp_asm_m``.
    """
    K_11 = 0.5 * (K_bb[6:12, 6:12] + K_bb[6:12, 6:12].T)
    C_cad = _invert_6x6_spd(K_11)
    if c_cad_pre_scale_diag is not None:
        s_pre = np.sqrt(np.asarray(c_cad_pre_scale_diag, dtype=float).reshape(6))
        C_cad = (s_pre[:, None] * C_cad) * s_pre[None, :]
        C_cad = 0.5 * (C_cad + C_cad.T)
    if dp_cad_m is not None:
        dr_shift = np.asarray(dp_asm_m, dtype=float) - np.asarray(dp_cad_m, dtype=float)
        if float(np.linalg.norm(dr_shift)) > 1e-9:
            T_shift = np.eye(6, dtype=float)
            T_shift[:3, 3:6] = -_skew_3x3(dr_shift)
            C_cad = T_shift @ C_cad @ T_shift.T
            C_cad = 0.5 * (C_cad + C_cad.T)
    if c_cad_scale_diag is not None:
        s_vec = np.sqrt(np.asarray(c_cad_scale_diag, dtype=float).reshape(6))
        C_cad = (s_vec[:, None] * C_cad) * s_vec[None, :]
        C_cad = 0.5 * (C_cad + C_cad.T)
    C_eff = 0.5 * ((C_cad + C_series_6x6) + (C_cad + C_series_6x6).T)
    K_11_eff = _invert_6x6_spd(C_eff)

    T_01 = np.eye(6, dtype=float)
    T_01[:3, 3:6] = -_skew_3x3(dp_asm_m)
    B = np.hstack([-T_01, np.eye(6, dtype=float)])
    K_12_eff = B.T @ K_11_eff @ B
    K_12_eff = 0.5 * (K_12_eff + K_12_eff.T)
    return K_12_eff, K_11_eff, C_eff


# Pre-exact-cutout catalog defaults so legacy YAMLs load unscaled CAD hotend superelements
_LEGACY_PRE_FEA_HOTEND_STIFFNESS: dict[str, tuple[float, ...]] = {
    "tricorn_long": (1100.0,),
    "tricorn_short": (1650.0,),
    "chube_air": (2600.0, 2250.0),
    "chube_compact": (2200.0, 2600.0),
    "chube_conduction": (3600.0, 5670.0),
}


def reweight_subpart_compliance(
    subpart_k_bb: np.ndarray,
    stiffness_scales: np.ndarray,
    dp_cad_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Change the modulus of some bodies of a two-port superelement from its per-body stiffness shares.

    ``subpart_k_bb`` (P, 12, 12) are the bodies' shares of the boundary stiffness (they sum to it),
    ``stiffness_scales`` (P,) the factor by which each body's modulus changes, ``dp_cad_m`` the vector
    from Port 0 to Port 1. With Port 0 held, ``C = K11^-1`` and a load ``f`` at Port 1 stores
    ``1/2 f^T (C K11_p C) f`` in body ``p``, so ``C_p = C K11_p C`` are compliance shares that sum to
    ``C``. Keeping the internal force distribution and scaling body ``p`` by ``s_p`` gives

        C' = sum_p C_p / s_p

    This is exact when the scaled bodies carry the whole load in series with the rest (a carriage
    between the rail block and the body) and otherwise a lower bound on the new stiffness: forces
    that would move into a stiffened body are left where they were (minimum complementary energy).

    Returns ``(K_bb', subpart_k_bb')`` with the bodies' new shares summing to ``K_bb'``.
    """
    k_parts = np.asarray(subpart_k_bb, dtype=float)
    scales = np.maximum(np.asarray(stiffness_scales, dtype=float).reshape(-1), 1e-9)
    k11_parts = 0.5 * (k_parts[:, 6:12, 6:12] + np.transpose(k_parts[:, 6:12, 6:12], (0, 2, 1)))
    C = _invert_6x6_spd(k11_parts.sum(axis=0))
    c_parts_new = np.einsum("ij,pjk,kl->pil", C, k11_parts, C) / scales[:, None, None]
    C_new = c_parts_new.sum(axis=0)
    K11_new = _invert_6x6_spd(0.5 * (C_new + C_new.T))

    T_01 = np.eye(6, dtype=float)
    T_01[:3, 3:6] = -_skew_3x3(np.asarray(dp_cad_m, dtype=float))
    B = np.hstack([-T_01, np.eye(6, dtype=float)])
    k11_parts_new = np.einsum("ij,pjk,kl->pil", K11_new, c_parts_new, K11_new)
    k_parts_new = np.einsum("ji,pjk,kl->pil", B, k11_parts_new, B)
    k_parts_new = 0.5 * (k_parts_new + np.transpose(k_parts_new, (0, 2, 1)))
    return k_parts_new.sum(axis=0), k_parts_new


_TOOLHEAD_CAD_ASSET_ALIASES: dict[str, str] = {}

# Rigid tie between the X-beam axis node and the carriage block-centre node: two orders of
# magnitude above the Hertzian carriage translation stiffness and four above its roll/pitch
# stiffness (~1e4-1e5 N*m/rad), so the tie itself contributes < 0.01 % of the chain compliance.
_CARRIAGE_TIE_K_N_M = 1.0e10
_CARRIAGE_TIE_K_ROT_NM_RAD = 1.0e9


def resolve_toolhead_cad_asset_id(
    preset_id: str | None,
    z_probe_type: str | None = None,
) -> str:
    """Resolve toolhead preset ID (and active Z-probe) to its baked CAD asset ID."""
    pid = (preset_id or "").lower().strip()
    probe = (z_probe_type or "").lower().strip()
    if pid == "stealthburner" and probe in ("printed_tap", "cnc_tap"):
        if _has_cad_asset("toolheads", "stealthburner_tap"):
            return "stealthburner_tap"
    return _TOOLHEAD_CAD_ASSET_ALIASES.get(pid, pid)


def is_split_carriage_cad_manifest(manifest: dict[str, Any] | None) -> bool:
    """Return True if a baked CAD toolhead has a distinct bolted X-carriage mount.

    Multi-piece FDM or bolted-cage toolheads (StealthBurner, Dragon Burner, XOL, A4T,
    Archetype, Vz-Printhead) bolt onto a separate X-carriage that users commonly upgrade
    to CNC 6061-T6 aluminum independently of the toolhead body. Monolithic unibody
    toolheads (Trinity 1.6, Microwaved Bowden, El Fuego) bolt directly to the MGN block.
    """
    if not isinstance(manifest, dict):
        return False
    if str(manifest.get("joint_model") or "") == "explicit":
        # An explicit-joint asset says which of its bodies are the X-carriage; one without such
        # bodies (Trinity, Dreadnaught, Microwaved Bowden) bolts straight onto the rail block.
        return bool(manifest.get("carriage_mount_subparts"))
    if bool(manifest.get("is_unibody", False)):
        return False
    return bool(manifest.get("is_fdm_anisotropic", False)) or bool(
        manifest.get("multi_piece_bolted", False)
    )


def _inject_cad_toolhead_superelements(model: AssemblyModel) -> None:
    """Replace heuristic toolhead/hotend links with baked CAD superelements when enabled & available."""
    from printsim.geometry import builder as _b

    spec = model.spec
    if not getattr(spec, "use_cad_superelements", True):
        return

    nmap = model.node_map
    base_id = model.toolhead_mount_base_node_id
    cog_id = model.toolhead_cog_node_id
    noz_id = model.nozzle_node_id
    if base_id not in nmap or cog_id not in nmap or noz_id not in nmap:
        return

    # For top-heavy direct-drive toolheads (cog_z > 0, noz_z < 0), _attach_toolhead_cog_and_nozzle
    # introduces a rail-height T-branch junction node ("toolhead_chassis") so the hotend hangs
    # from the lower chassis rather than from the elevated extruder CoG.
    junction_id = "toolhead_chassis" if "toolhead_chassis" in nmap else cog_id
    p_base = nmap[base_id].position_m
    p_junc = nmap[junction_id].position_m
    p_noz = nmap[noz_id].position_m
    l_mount_m = 0.0 if junction_id == base_id else float(np.linalg.norm(p_junc - p_base))
    l_stem_m = 0.0 if noz_id == junction_id else float(np.linalg.norm(p_noz - p_junc))
    props = compute_toolhead_link_props(spec, l_mount_m=l_mount_m, l_stem_m=l_stem_m)
    chamber_c = float(spec.frame.chamber_temp_c)
    updated_stage = False
    asset_th = None

    # 1. Self-contained Toolhead CAD Superelement (includes backplate + body + hotend mount;
    #    replaces heuristic toolhead_mount beam and places ONLY Hertzian MGN rail carriage contact in series)
    th_pid = (spec.toolhead.preset_id or "").lower().strip()
    th_asset_id = resolve_toolhead_cad_asset_id(
        th_pid, z_probe_type=getattr(spec.toolhead, "z_probe_type", None)
    )
    # An asset may name another asset whose superelement stands in for its own structure (manifest
    # "structural_asset_id"): the Tap variant of the StealthBurner has no CAD for its two printed
    # carriage parts, so it takes the StealthBurner's bodies and screws and differs from it only by
    # the Tap's rail-and-seat stage added below. Visual mesh and datums stay the asset's own.
    th_struct_asset_id = th_asset_id
    if th_asset_id:
        try:
            from printsim.cad_assets.registry import get_hardware_asset_manifest

            stand_in = str((get_hardware_asset_manifest("toolheads", th_asset_id) or {}).get("structural_asset_id") or "")
        except ImportError:
            stand_in = ""
        if stand_in and _has_cad_asset("toolheads", stand_in):
            th_struct_asset_id = stand_in
    he_pid = (spec.toolhead.hotend.preset_id or "").lower().strip()
    combo_id = f"{th_asset_id}__{he_pid}" if (th_asset_id and he_pid) else ""
    use_bottom_brace = bool(getattr(spec.toolhead, "use_hotend_bottom_brace", True))
    will_use_braced_combo = bool(
        combo_id
        and use_bottom_brace
        and noz_id != junction_id
        and any(m.id == "nozzle_stem" for m in model.members)
        and _has_cad_asset("assemblies", combo_id)
    )
    if (
        th_asset_id
        and junction_id != base_id
        and any(m.id == "toolhead_mount" for m in model.members)
    ):
        # Guard: ToolheadSpec() defaults preset_id="stealthburner" even for legacy/synthetic
        # configs with cog_z <= 0 (e.g. generic -25 mm CoG or heavy UHF overrides). Real
        # StealthBurner + Clockwork 2 direct-drive assemblies have their extruder CoG above
        # the X-rail (cog_z > 0), so only attach the StealthBurner CAD SE when cog_z > 0.
        th_geom_matches_preset = not (
            th_asset_id in ("stealthburner", "stealthburner_tap")
            and float(spec.toolhead.cog_offset_mm[2]) <= 0.0
        )

        probe_comp = float(props.get("probe_comp", 1.0))
        tap_stiff = props.get("tap_stiff")
        tc_ov = spec.model_overrides.toolhead_construction
        bc_mult = 1.0
        torsion_ratio = 1.0
        if tc_ov.body_stiffness_base_n_per_mm is not None or tc_ov.torsion_mult is not None:
            tc_cfg = resolve_toolhead_construction(spec)
            if tc_ov.body_stiffness_base_n_per_mm is not None:
                bc_mult = float(tc_ov.body_stiffness_base_n_per_mm) / max(
                    float(tc_cfg["baseline_body_stiffness_base_n_per_mm"]), 1e-6
                )
            if tc_ov.torsion_mult is not None:
                torsion_ratio = float(tc_ov.torsion_mult) / max(
                    float(tc_cfg["baseline_torsion_mult"]), 1e-6
                )

        # When a sliding-rail Tap probe is active, insert its physical 6-DOF internal rail +
        # magnetic kinematic seat compliance in series at Port 0 instead of scaling the whole
        # toolhead body stiffness by a flat heuristic factor.
        th_stiff_mult = max(bc_mult * (1.0 if tap_stiff is not None else probe_comp), 1e-4)
        if th_geom_matches_preset:
            ps_spec = getattr(spec, "print_settings", None)
            th_ps = (
                ps_spec.resolve_for_part(th_struct_asset_id, th_asset_id, "toolhead_chassis", "toolhead")
                if ps_spec is not None and not ps_spec.is_default_noop
                else None
            )
            th_sp_ps = (
                ps_spec.resolve_subpart_overrides("cad_th_")
                if ps_spec is not None and ps_spec.part_overrides
                else None
            )
            asset_th = _load_cad_superelement(
                "toolheads",
                th_struct_asset_id,
                material_id=spec.toolhead.effective_body_material,
                chamber_temp_c=chamber_c,
                stiffness_mult=th_stiff_mult,
                print_settings=th_ps,
                subpart_print_settings=th_sp_ps,
                use_braced_port=will_use_braced_combo,
            )
        if asset_th is not None:
            # Multi-piece FDM-printed toolhead assemblies (e.g. Voron StealthBurner + CW2.5)
            # are voxel-bonded from separate bolted STEP halves:
            # - Printed polymers (< 25 GPa): 0.55x (40%-gyroid infill + layer-line anisotropy)
            #   * 0.58x (multi-piece M3 heat-set clamshell seam compliance) = 0.32x.
            # - CNC/SLM metals (>= 25 GPa): drop the FDM infill penalty but retain the 0.58x
            #   multi-piece bolted clamshell seam compliance (not a welded one-piece monoblock).
            eff_body_mat = get_material(spec.toolhead.effective_body_material)
            # Monolithic printed unibody toolheads (e.g. WV-Design Trinity 1.6, is_unibody=True) have
            # zero split-clamshell seam and no separate X-carriage: apply ONLY the 0.55x FDM
            # infill/layer-line anisotropy knockdown for printed polymers (< 25 GPa) and 1.0x for
            # CNC/SLM metal upgrades.
            # Split-carriage CAD toolheads (StealthBurner, Dragon Burner, XOL, A4T, Archetype,
            # Vz-Printhead) bolt onto a distinct X-carriage (Port 0) in series with the forward
            # toolhead body (Port 1). Model them as 35% X-carriage / 65% body compliance in series
            # so upgrading the X-carriage alone (e.g. CNC 6061-T6 carriage + printed body) stiffens
            # the carriage root without eliminating printed body compliance, while reducing
            # identically to the uniform-material factor whenever carriage == body.
            is_unibody_manifest = bool(asset_th.manifest.get("is_unibody", False))
            eff_body_construction = getattr(spec.toolhead, "body_construction", None)
            if eff_body_construction is None and th_pid:
                from printsim.schema.printer import TOOLHEAD_PRESETS

                eff_body_construction = (TOOLHEAD_PRESETS.get(th_pid) or {}).get("body_construction")
            is_compact_onepiece_body = (
                eff_body_construction == "compact_cage"
                and not bool(asset_th.manifest.get("multi_piece_bolted", False))
            )
            is_split_carriage = is_split_carriage_cad_manifest(asset_th.manifest)
            # An asset baked by cad_assets.explicit_assembly already models its print structure,
            # bolts and contact faces, so none of the scalar corrections below apply to it.
            has_explicit_joints = str(asset_th.manifest.get("joint_model") or "") == "explicit"
            # A fused asset baked with its print structure (manifest "print_structure": skin, infill
            # and build direction per element, cad_assets.baker) already carries the 0.55x infill and
            # layer-direction loss, so a printed body keeps only the bolted-seam factor (0.58x on a
            # multi-piece body, none on a compact one-piece one), the same as a metal body.
            has_print_structure = bool(asset_th.manifest.get("print_structure"))
            polymer_onepiece_mult = 1.0 if has_print_structure else 0.55
            polymer_multipiece_mult = 0.58 if has_print_structure else 0.32
            if not has_explicit_joints and (
                is_split_carriage
                or (is_unibody_manifest and bool(asset_th.manifest.get("is_fdm_anisotropic", False)))
            ):
                if is_unibody_manifest:
                    clamshell_mult = (
                        polymer_onepiece_mult if float(eff_body_mat.youngs_modulus_pa) < 25e9 else 1.0
                    )
                else:
                    if is_compact_onepiece_body:
                        body_clamshell_mult = (
                            polymer_onepiece_mult if float(eff_body_mat.youngs_modulus_pa) < 25e9 else 1.0
                        )
                    else:
                        body_clamshell_mult = (
                            polymer_multipiece_mult if float(eff_body_mat.youngs_modulus_pa) < 25e9 else 0.58
                        )
                    car_mat_id = spec.toolhead.effective_carriage_mount_material
                    body_mat_id = spec.toolhead.effective_body_material
                    if car_mat_id != body_mat_id:
                        eff_car_mat = get_material(car_mat_id)
                        e_body_eff = max(
                            float(eff_body_mat.youngs_modulus_pa)
                            * eff_body_mat.modulus_retention_at_temp(chamber_c),
                            1e6,
                        )
                        e_car_eff = max(
                            float(eff_car_mat.youngs_modulus_pa)
                            * eff_car_mat.modulus_retention_at_temp(chamber_c),
                            1e6,
                        )
                        car_clamshell_mult = (
                            polymer_multipiece_mult if float(eff_car_mat.youngs_modulus_pa) < 25e9 else 0.58
                        )
                        # Series split: 35% X-carriage root compliance + 65% forward body/clamshell
                        # compliance (CW2 + hotend mount), expressed relative to asset_th.K_bb
                        # (already scaled to e_body_eff).
                        s_car_rel = (e_car_eff / e_body_eff) * car_clamshell_mult
                        s_body_rel = body_clamshell_mult
                        clamshell_mult = 1.0 / (0.35 / max(s_car_rel, 1e-6) + 0.65 / max(s_body_rel, 1e-6))
                    else:
                        clamshell_mult = body_clamshell_mult
                if abs(clamshell_mult - 1.0) > 1e-6:
                    asset_th.K_bb = asset_th.K_bb * clamshell_mult
                    asset_th.K_cb = asset_th.K_cb * clamshell_mult
                    asset_th.stiffness_scale_applied = (
                        float(getattr(asset_th, "stiffness_scale_applied", 1.0)) * clamshell_mult
                    )
            # Explicit-joint asset with a separate X-carriage material (CNC carriage under a printed
            # body): the loader has scaled the whole superelement to the body material, so re-weight
            # the carriage bodies' compliance shares by E_carriage / E_body. No fixed 35 % / 65 %
            # split: the shares are the asset's own load path.
            if has_explicit_joints:
                car_parts = {str(n) for n in (asset_th.manifest.get("carriage_mount_subparts") or [])}
                rec_th = getattr(asset_th, "subpart_recovery", None)
                car_mat_id = spec.toolhead.effective_carriage_mount_material
                body_mat_id = spec.toolhead.effective_body_material
                if (
                    car_parts
                    and rec_th is not None
                    and car_mat_id != body_mat_id
                    and asset_th.port_coords_m is not None
                    and len(asset_th.port_coords_m) >= 2
                ):
                    e_body_eff = max(float(eff_body_mat.effective_modulus_pa(chamber_c)), 1e6)
                    e_car_eff = max(float(get_material(car_mat_id).effective_modulus_pa(chamber_c)), 1e6)
                    scales = np.array(
                        [e_car_eff / e_body_eff if str(n) in car_parts else 1.0 for n in rec_th.names],
                        dtype=float,
                    )
                    k_bb_before = np.asarray(asset_th.K_bb, dtype=float)
                    k_bb_new, k_parts_new = reweight_subpart_compliance(
                        rec_th.K_bb, scales, asset_th.port_coords_m[1] - asset_th.port_coords_m[0]
                    )
                    asset_th.K_bb = k_bb_new
                    asset_th.subpart_recovery = dataclasses.replace(rec_th, K_bb=k_parts_new)
                    asset_th.stiffness_scale_applied = float(
                        getattr(asset_th, "stiffness_scale_applied", 1.0)
                    ) * float(np.trace(k_bb_new[6:9, 6:9]) / max(np.trace(k_bb_before[6:9, 6:9]), 1e-12))
            dp_asm_th = p_junc - p_base
            # Only Hertzian MGN linear rail carriage ball-raceway compliance in series
            # (do NOT double-count generic Stage 1 backplate compliance on self-contained CAD toolheads).
            C_rail_0 = np.diag(
                [
                    1.0 / max(float(props["k_rad_car"]), 1.0),
                    1.0 / max(float(props["k_rad_car"]), 1.0),
                    1.0 / max(float(props["k_rad_car"]), 1.0),
                    1.0 / max(float(props["k_rx_car"]), 1.0),
                    1.0 / max(0.5 * (float(props["k_ry_car"]) + float(props["k_rz_car"])), 1.0),
                    1.0 / max(float(props["k_rz_car"]), 1.0),
                ]
            )
            T_01_th = np.eye(6, dtype=float)
            T_01_th[:3, 3:6] = -_skew_3x3(dp_asm_th)
            C_rail_1 = T_01_th @ C_rail_0 @ T_01_th.T
            if isinstance(tap_stiff, dict):
                C_tap_0 = np.diag(
                    [
                        1.0 / max(float(tap_stiff["k_x_n_m"]), 1.0),
                        1.0 / max(float(tap_stiff["k_y_n_m"]), 1.0),
                        1.0 / max(float(tap_stiff["k_z_n_m"]), 1.0),
                        1.0 / max(float(tap_stiff["k_rx_nm_rad"]), 1.0),
                        1.0 / max(float(tap_stiff["k_ry_nm_rad"]), 1.0),
                        1.0 / max(float(tap_stiff["k_rz_nm_rad"]), 1.0),
                    ]
                )
                C_tap_1 = T_01_th @ C_tap_0 @ T_01_th.T
                C_root_1 = C_rail_1 + C_tap_1
            else:
                C_tap_1 = None
                C_root_1 = C_rail_1

            c_scale = (
                np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0 / max(torsion_ratio, 1e-3)], dtype=float)
                if abs(torsion_ratio - 1.0) > 1e-6
                else None
            )
            dp_cad_th = (
                asset_th.port_coords_m[1] - asset_th.port_coords_m[0]
                if asset_th.port_coords_m is not None and len(asset_th.port_coords_m) >= 2
                else None
            )
            # When a self-contained CAD toolhead's Port 1 sits high above the rail/CoG
            # (e.g., Microwaved hotend top ring at Z = +30.5 mm vs CoG at -1.6 mm), Port 1's
            # local rotational compliance reflects the thin hotend-pocket collar lip (already
            # accounted for in Stage 3 hotend_clamp), not the bulk monoblock chassis stiffness.
            # Keep bulk toolhead_mount stiffness invariant to hotend brace toggles so removing
            # a hotend brace increases hotend whip rather than softening the whole toolhead body!
            has_elevated_hotend_port = (
                not has_explicit_joints
                and dp_cad_th is not None
                and float(dp_cad_th[2] - dp_asm_th[2]) > 0.015
            )
            c_pre_scale = (
                np.array([1.0, 1.0, 1.0, 1.0 / 3.2, 1.0 / 3.2, 1.0], dtype=float)
                if has_elevated_hotend_port
                else None
            )
            K_12_eff_th, _, C_eff_th = _series_combine_superelement_kbb(
                asset_th.K_bb,
                C_root_1,
                dp_asm_th,
                c_cad_scale_diag=c_scale,
                dp_cad_m=dp_cad_th,
                c_cad_pre_scale_diag=c_pre_scale,
            )
            C_body_only = 0.5 * ((C_eff_th - C_rail_1) + (C_eff_th - C_rail_1).T)
            dr_cog_noz = p_noz - p_junc
            P_noz = np.hstack([np.eye(3, dtype=float), -_skew_3x3(dr_cog_noz)])
            C_body_noz = P_noz @ C_body_only @ P_noz.T
            k_body_x = 1.0 / max(float(C_body_noz[0, 0]), 1e-12)
            k_body_y = 1.0 / max(float(C_body_noz[1, 1]), 1e-12)
            k_body_n_m = 2.0 / (1.0 / k_body_x + 1.0 / k_body_y)
            model.toolhead_stage_stiffnesses_n_per_mm["carriage_mount_n_per_mm"] = float(
                props["k_rail_carriage_n_per_mm"]
            )
            bp_cad_k_n_mm = 0.0
            if is_split_carriage and cnc_x_carriage_is_modelled(spec):
                ps_spec_car = getattr(spec, "print_settings", None)
                car_ps = (
                    ps_spec_car.resolve_for_part("siboor_cnc_x_carriage", "x_carriage", "carriage_backplate", "carriage")
                    if ps_spec_car is not None and not ps_spec_car.is_default_noop
                    else None
                )
                asset_car = _load_cad_superelement(
                    "gantry_brackets",
                    "siboor_cnc_x_carriage",
                    material_id=spec.toolhead.effective_carriage_mount_material,
                    chamber_temp_c=chamber_c,
                    print_settings=car_ps,
                )
                if asset_car is not None:
                    ps_car = asset_car.manifest.get("port_stiffness_n_per_mm") or {}
                    car_scale_k = float(getattr(asset_car, "stiffness_scale_applied", 1.0))
                    kx_c = float(ps_car.get("kx", 0.0)) * car_scale_k
                    ky_c = float(ps_car.get("ky", 0.0)) * car_scale_k
                    if kx_c > 1e-6 and ky_c > 1e-6:
                        bp_cad_k_n_mm = 2.0 / (1.0 / kx_c + 1.0 / ky_c)
            model.toolhead_stage_stiffnesses_n_per_mm["backplate_only_n_per_mm"] = bp_cad_k_n_mm
            model.toolhead_stage_stiffnesses_n_per_mm["body_n_per_mm"] = k_body_n_m * 1e-3
            if C_tap_1 is not None:
                C_tap_noz = P_noz @ (0.5 * (C_tap_1 + C_tap_1.T)) @ P_noz.T
                k_tap_x = 1.0 / max(float(C_tap_noz[0, 0]), 1e-12)
                k_tap_y = 1.0 / max(float(C_tap_noz[1, 1]), 1e-12)
                k_tap_n_m = 2.0 / (1.0 / k_tap_x + 1.0 / k_tap_y)
                C_body_no_tap = 0.5 * ((C_eff_th - C_root_1) + (C_eff_th - C_root_1).T)
                C_body_no_tap_noz = P_noz @ C_body_no_tap @ P_noz.T
                k_bnt_x = 1.0 / max(float(C_body_no_tap_noz[0, 0]), 1e-12)
                k_bnt_y = 1.0 / max(float(C_body_no_tap_noz[1, 1]), 1e-12)
                k_bnt_n_m = 2.0 / (1.0 / k_bnt_x + 1.0 / k_bnt_y)
                model.toolhead_stage_stiffnesses_n_per_mm["tap_mechanism_n_per_mm"] = k_tap_n_m * 1e-3
                model.toolhead_stage_stiffnesses_n_per_mm["body_without_tap_n_per_mm"] = k_bnt_n_m * 1e-3
            updated_stage = True

            model.members = [m for m in model.members if m.id != "toolhead_mount"]
            th_mass_scale = float(getattr(asset_th, "mass_scale_applied", 1.0))
            th_stiff_scale = float(getattr(asset_th, "stiffness_scale_applied", 1.0))
            th_mass_ref = (
                float(asset_th.manifest.get("mass_kg", float(spec.toolhead.total_mass_g) * 1e-3))
                * th_mass_scale
            )
            th_manifest = dict(asset_th.manifest)
            if not bool(th_manifest.get("is_multi_material", False)):
                if isinstance(th_manifest.get("port_stiffness_n_per_mm"), dict) and abs(th_stiff_scale - 1.0) > 1e-6:
                    th_manifest["port_stiffness_n_per_mm"] = {
                        k: round(float(v) * th_stiff_scale, 3)
                        for k, v in th_manifest["port_stiffness_n_per_mm"].items()
                    }
                if abs(th_mass_scale - 1.0) > 1e-6:
                    th_manifest["mass_kg"] = round(th_mass_ref, 6)
            th_manifest["_baseline_k11_trace"] = float(np.trace(K_12_eff_th[6:9, 6:9]))
            if th_struct_asset_id != th_asset_id:
                th_manifest["structural_asset_id"] = th_struct_asset_id
            model.superelements.append(
                _b.AttachedSuperelement(
                    id="toolhead_mount",
                    category="toolheads",
                    asset_id=th_asset_id,
                    port_node_ids=(base_id, junction_id),
                    K_cb=K_12_eff_th,
                    M_cb=None,
                    port_coords_cad_m=None,
                    n_internal_modes=0,
                    part_group_id="toolhead_mount",
                    part_group_label="Toolhead & Nozzle Mount",
                    role="toolhead",
                    mass_kg=th_mass_ref,
                    fixed_interface_freqs_hz=list(asset_th.fixed_interface_freqs_hz),
                    manifest=th_manifest,
                    visual_glb_url=f"/api/assets/hardware/toolheads/{th_asset_id}/visual.glb",
                    cad_trust_pct=int(asset_th.manifest.get("cad_trust_pct", 90)),
                    subpart_recovery=getattr(asset_th, "subpart_recovery", None),
                )
            )

    # 2. Hotend CAD Superelement (replaces heuristic nozzle_stem beam, keeps Stage 3 clamp in series;
    #    prefers a coupled toolhead+hotend assembly superelement when available for braced toolheads)
    if (
        he_pid
        and noz_id != junction_id
        and any(m.id == "nozzle_stem" for m in model.members)
    ):
        he = spec.toolhead.hotend
        cat_he = HOTEND_CATALOG.get(he_pid)
        he_stiff_mult = 1.0
        if cat_he is not None:
            cat_k = float(cat_he["structural_stiffness_n_per_mm"])
            he_k = float(he.structural_stiffness_n_per_mm)
            legacy_ks = _LEGACY_PRE_FEA_HOTEND_STIFFNESS.get(he_pid, ())
            is_catalog_default = (cat_k > 0.0 and abs(he_k - cat_k) / cat_k <= 1e-4) or any(
                abs(he_k - lk) / lk <= 1e-4 for lk in legacy_ks
            )
            if cat_k > 0.0 and not is_catalog_default:
                he_stiff_mult = max(he_k / cat_k, 1e-3)

        asset_he = None
        se_category = "hotends"
        se_asset_id = he_pid
        is_braced_combo = False
        if combo_id and use_bottom_brace:
            ps_spec_he = getattr(spec, "print_settings", None)
            combo_ps = (
                ps_spec_he.resolve_for_part(combo_id, "toolhead")
                if ps_spec_he is not None and not ps_spec_he.is_default_noop
                else None
            )
            asset_he = _load_cad_superelement(
                "assemblies",
                combo_id,
                material_id=None,
                chamber_temp_c=chamber_c,
                stiffness_mult=he_stiff_mult,
                print_settings=combo_ps,
            )
            if asset_he is not None:
                se_category = "assemblies"
                se_asset_id = combo_id
                is_braced_combo = True
        if asset_he is None:
            asset_he = _load_cad_superelement(
                "hotends",
                he_pid,
                material_id=None,
                chamber_temp_c=chamber_c,
                stiffness_mult=he_stiff_mult,
            )

        if asset_he is not None:
            dp_asm_he = p_noz - p_junc
            dp_cad_he = asset_he.port_coords_m[1] - asset_he.port_coords_m[0]
            l_eff_he = max(
                float(np.linalg.norm(dp_cad_he)),
                float(np.linalg.norm(dp_asm_he)),
                0.040,
            )
            k_clamp_t = max(float(props["k_hotend_clamp_n_per_mm"]) * 1e3, 1.0)
            if (
                asset_th is not None
                and not bool(asset_th.manifest.get("is_multi_material", False))
                and spec.toolhead.hotend_mount_material is None
                and spec.toolhead.body_material is not None
            ):
                hm_mat_eff = get_material(spec.toolhead.effective_body_material)
                # Same factor as the lumped Stage 3 (e_hm): 1.0 for a sliding-rail Tap, whose rail and
                # seat are a series stage at Port 0 and must not also soften the hotend clamp.
                hm_ratio_eff = max(
                    (hm_mat_eff.effective_modulus_pa(chamber_c) * float(props.get("non_tap_probe_comp", 1.0)))
                    / 2.1e9,
                    0.04,
                )
                clamp_cfg = resolve_hotend_clamp(spec)
                r_hm = float(spec.toolhead.hotend_mount_thickness_mm) / 8.0
                k_clamp_t = max(
                    (float(clamp_cfg["clamp_stiffness_base_n_per_mm"]) * 1e3)
                    * (hm_ratio_eff**0.45)
                    * (r_hm**1.8),
                    1.0,
                )
                model.toolhead_stage_stiffnesses_n_per_mm["hotend_clamp_n_per_mm"] = (
                    k_clamp_t * 1e-3
                )
            if is_braced_combo:
                # Dual-point top 4xM3 crown + lower 3xM3 Ti brace parallel clamping into metal/SLM body
                body_mat_eff = get_material(spec.toolhead.effective_body_material)
                e_body_eff = float(body_mat_eff.effective_modulus_pa(chamber_c))
                is_metal_toolhead = (
                    not bool(body_mat_eff.is_printed_polymer)
                    and e_body_eff >= 40.0e9
                )
                if (
                    is_metal_toolhead
                    and spec.model_overrides.hotend_clamp.clamp_stiffness_base_n_per_mm is None
                ):
                    e_al6061 = float(get_material("aluminum_6061_t6").youngs_modulus_pa)
                    k_clamp_eff_n_mm = max(k_clamp_t * 1e-3, 8000.0) * (
                        e_body_eff / max(e_al6061, 1.0)
                    )
                    k_clamp_t = max(k_clamp_eff_n_mm * 1e3, 1.0)
                    model.toolhead_stage_stiffnesses_n_per_mm["hotend_clamp_n_per_mm"] = (
                        k_clamp_t * 1e-3
                    )
            k_clamp_r = max(k_clamp_t * (l_eff_he**2), 50.0)
            C_clamp = np.diag(
                [
                    1.0 / k_clamp_t,
                    1.0 / k_clamp_t,
                    1.0 / (4.0 * k_clamp_t),
                    1.0 / k_clamp_r,
                    1.0 / k_clamp_r,
                    1.0 / k_clamp_r,
                ]
            )
            # An explicit-joint toolhead asset (cad_assets.explicit_assembly) ends at a rigid hotend
            # body and already contains the hotend screws, their contact patches and the seat under
            # them. Adding the lumped clamp in series would count those joints twice, so omit it when
            # the toolhead SE already models every active hotend screw (unbraced top screws, or braced
            # variant that also includes the lower brace screws). A braced combo whose toolhead asset
            # does NOT have a braced-port variant keeps the lumped brace clamp contribution.
            th_has_explicit_joints = (
                asset_th is not None
                and str(asset_th.manifest.get("joint_model") or "") == "explicit"
            )
            th_braced_port_active = bool(getattr(asset_th, "braced_port_active", False))
            if th_has_explicit_joints and (not is_braced_combo or th_braced_port_active):
                C_clamp = np.zeros((6, 6), dtype=float)
                model.toolhead_stage_stiffnesses_n_per_mm["hotend_clamp_n_per_mm"] = 0.0
            K_12_eff_he, _, C_eff_he = _series_combine_superelement_kbb(
                asset_he.K_bb, C_clamp, dp_asm_he
            )
            k_he_x = 1.0 / max(float(C_eff_he[0, 0]), 1e-12)
            k_he_y = 1.0 / max(float(C_eff_he[1, 1]), 1e-12)
            k_he_tot_n_mm = (2.0 / (1.0 / k_he_x + 1.0 / k_he_y)) * 1e-3
            model.toolhead_stage_stiffnesses_n_per_mm["hotend_total_n_per_mm"] = k_he_tot_n_mm
            updated_stage = True

            model.members = [m for m in model.members if m.id != "nozzle_stem"]
            he_mass_scale = float(getattr(asset_he, "mass_scale_applied", 1.0))
            he_mass_ref = (
                float(asset_he.manifest.get("mass_kg", float(he.mass_g) * 1e-3))
                * he_mass_scale
            )
            he_manifest = dict(asset_he.manifest)
            he_eff_scale = float(getattr(asset_he, "stiffness_scale_applied", he_stiff_mult))
            if (
                isinstance(he_manifest.get("port_stiffness_n_per_mm"), dict)
                and abs(he_eff_scale - 1.0) > 1e-6
            ):
                he_manifest["port_stiffness_n_per_mm"] = {
                    k: round(float(v) * he_eff_scale, 3)
                    for k, v in he_manifest["port_stiffness_n_per_mm"].items()
                }
            se_visual_url = (
                f"/api/assets/hardware/{se_category}/{se_asset_id}/visual.glb"
                if asset_he.visual_glb_path is not None
                else f"/api/assets/hardware/hotends/{he_pid}/visual.glb"
            )
            model.superelements.append(
                _b.AttachedSuperelement(
                    id="nozzle_stem",
                    category=se_category,
                    asset_id=se_asset_id,
                    port_node_ids=(junction_id, noz_id),
                    K_cb=K_12_eff_he,
                    M_cb=None,
                    port_coords_cad_m=None,
                    n_internal_modes=0,
                    part_group_id="toolhead_mount",
                    part_group_label="Toolhead & Nozzle Mount",
                    role="toolhead",
                    mass_kg=he_mass_ref,
                    fixed_interface_freqs_hz=list(asset_he.fixed_interface_freqs_hz),
                    manifest=he_manifest,
                    visual_glb_url=se_visual_url,
                    cad_trust_pct=int(asset_he.manifest.get("cad_trust_pct", 92)),
                    subpart_recovery=getattr(asset_he, "subpart_recovery", None),
                )
            )

    if updated_stage:
        st_map = model.toolhead_stage_stiffnesses_n_per_mm
        st_map["combined_toolhead_n_per_mm"] = 1.0 / (
            1.0 / max(float(st_map.get("carriage_mount_n_per_mm", 1e9)), 1e-6)
            + 1.0 / max(float(st_map.get("body_n_per_mm", 1e9)), 1e-6)
            + 1.0 / max(float(st_map.get("hotend_total_n_per_mm", 1e9)), 1e-6)
        )


# HIWIN carriage (H, H1) in m: assembly height H (rail mounting face -> carriage bolt face) and
# block-to-mounting-face clearance H1. The block body spans H1..H, so its centre is (H + H1) / 2
# above the rail mounting face (HIWIN MG / HG series catalogue dimension tables).
_CARRIAGE_H_H1_M: dict[str, tuple[float, float]] = {
    "mgn7": (0.008, 0.0015),
    "mgn9": (0.010, 0.002),
    "mgn12": (0.013, 0.003),
    "mgn15": (0.016, 0.004),
    "hgh15": (0.024, 0.0043),
}

# Reference mounting cog_offset_mm / nozzle_offset_mm are quoted on, as the carriage bolt-face
# position measured from the X-beam centreline (m): 20 mm beam + front MGN12H (H = 13 mm), or
# 20 mm beam + top MGN9H (H = 10 mm). Mirrored in cad_assets/contracts.PORT0_FROM_XBEAM_AXIS_MM.
TOOLHEAD_OFFSET_REFERENCE_FACE_M: dict[str, tuple[float, float, float]] = {
    "front": (0.0, -0.023, 0.0),
    "top": (0.0, 0.0, 0.020),
}


def _x_rail_mount_normal(x_mount: str) -> np.ndarray | None:
    """Outward normal of the X-rail mounting face; ``None`` when a carriage pair straddles the beam."""
    if x_mount == "top":
        return np.array([0.0, 0.0, 1.0])
    if x_mount == "bottom":
        return np.array([0.0, 0.0, -1.0])
    if x_mount == "dual_top_bottom":
        return None
    return np.array([0.0, -1.0, 0.0])


def x_carriage_mount_points_m(spec: PrinterSpec, x_mount: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(block_centre, bolt_face)`` of the X carriage as vectors (m) from the X-beam centreline.

    ``block_centre`` is the centre of the carriage block body, the point the lumped
    carriage-mount chain (Hertzian roll/pitch + backplate + body) is rooted at; ``bolt_face`` is
    the face the toolhead bolts to. Both are zero for Delta effectors and for ``dual_top_bottom``
    rails. On an unsupported bare rail the rail is the beam, so the distances are measured from
    the rail's own centreline.
    """
    zero = np.zeros(3, dtype=float)
    if spec.architecture == "delta":
        return zero, zero.copy()
    normal = _x_rail_mount_normal(x_mount or spec.gantry.effective_x_rail_mount)
    if normal is None:
        return zero, zero.copy()
    rail_id = spec.gantry.x_rail_profile.lower().strip()
    family = next((k for k in _CARRIAGE_H_H1_M if rail_id.startswith(k)), "mgn12")
    assembly_h, clearance_h = _CARRIAGE_H_H1_M[family]
    centre_h = 0.5 * (assembly_h + clearance_h)
    if spec.gantry.x_beam_profile == "unsupported_rail":
        rail_prof = PROFILE_CATALOG.get(spec.gantry.x_rail_profile)
        half = -0.5 * float(rail_prof.height_m if rail_prof is not None else 0.008)
    else:
        beam = get_profile(spec.gantry.x_beam_profile)
        half = 0.5 * float(beam.height_m if abs(float(normal[2])) > 0.5 else beam.width_m)
    return normal * (half + centre_h), normal * (half + assembly_h)


def x_carriage_pivot_offset_m(spec: PrinterSpec) -> np.ndarray:
    """Vector (m) from the X-beam centreline to the centre of the X-carriage block.

    The toolhead chain hangs off a ``toolhead_carriage`` node at this offset, rigidly tied to
    the beam-axis ``toolhead`` node that ``cog_offset_mm`` / ``nozzle_offset_mm`` are measured from.
    The block centre (not the raceway line 3 mm closer to the beam on an MGN12) is used because
    the lumped mount chain is calibrated with its root there, and its bending compliance scales
    with the cube of the root-to-CoG distance.
    """
    return x_carriage_mount_points_m(spec)[0]


def toolhead_offsets_on_actual_mount_m(spec: PrinterSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cog, nozzle)`` offsets (m) from the X-beam centreline on this printer's X carriage.

    ``cog_offset_mm`` / ``nozzle_offset_mm`` are quoted from the X-beam centreline on the reference
    mounting (``TOOLHEAD_OFFSET_REFERENCE_FACE_M``). A toolhead is bolted to its carriage, not to
    the beam, so on other hardware it moves with the carriage:

    1. Same rail mount as the datum, different beam depth or rail size: translate by the
       difference in bolt-face position.
    2. Different rail mount from the datum: additionally carry the toolhead with the carriage
       block to the actual mounting face, after the legacy adapter tweak (a top or bottom
       carriage tucks the toolhead a few mm closer to the beam).
    """
    acc = resolve_toolhead_hardware_accessories(spec)
    cog = np.array(acc["effective_cog_offset_mm"], dtype=float) * 1e-3
    noz = np.array(spec.toolhead.nozzle_offset_mm, dtype=float) * 1e-3
    if spec.architecture == "delta":
        return cog, noz

    x_mount = spec.gantry.effective_x_rail_mount
    datum = getattr(spec.toolhead, "offset_datum_rail_mount", "front")
    pivot_datum, face_datum = x_carriage_mount_points_m(spec, datum)
    hw_shift = face_datum - np.array(TOOLHEAD_OFFSET_REFERENCE_FACE_M[datum], dtype=float)
    cog = cog + hw_shift
    noz = noz + hw_shift
    if x_mount == datum:
        return cog, noz

    # Adapter tweaks are defined on carriage-relative offsets
    rel = [cog - pivot_datum, noz - pivot_datum]
    if datum == "top":
        # Undo the top-mount tuck first, then apply the actual mount's
        for off in rel:
            if off[1] < 0.0:
                off[1] -= 0.006
            elif off[1] > 0.0:
                off[1] += 0.006
            if abs(off[2]) > 1e-12:
                off[2] += 0.006
    if x_mount == "top":
        for off in rel:
            if off[1] < 0.0:
                off[1] = min(0.0, off[1] + 0.006)
            elif off[1] > 0.0:
                off[1] = max(0.0, off[1] - 0.006)
            if abs(off[2]) > 1e-12:
                off[2] -= 0.006
    elif x_mount == "bottom":
        for off in rel:
            if off[1] < 0.0:
                off[1] = min(0.0, off[1] + 0.005)
            elif off[1] > 0.0:
                off[1] = max(0.0, off[1] - 0.005)
        if rel[0][2] < 0.0:
            rel[0][2] = min(0.0, rel[0][2] + 0.012)
        if rel[1][2] < 0.0:
            rel[1][2] = min(-0.010, rel[1][2] + 0.012)
    pivot_actual = x_carriage_mount_points_m(spec, x_mount)[0]
    return rel[0] + pivot_actual, rel[1] + pivot_actual


def resolve_nozzle_offset_m(spec: PrinterSpec) -> np.ndarray:
    """Return the exact ``(dx, dy, dz)`` offset (m) from the X-beam / effector node to ``nozzle_tip``.

    Includes both rail-mount adaptation (``toolhead_offsets_on_actual_mount_m``) and any Z-probe
    forward Y-shift (e.g., Voron Tap carriage spacer) so positioning logic matches
    ``_attach_toolhead_cog_and_nozzle`` to the micrometer.
    """
    _, noz_off = toolhead_offsets_on_actual_mount_m(spec)
    noz = np.array(noz_off, dtype=float)
    if spec.architecture != "delta":
        probe_cfg = resolve_z_probe(spec)
        noz[1] += float(probe_cfg["cog_y_shift_mm"]) * 1e-3
    return noz


def toolhead_visual_placement(spec: PrinterSpec) -> dict[str, object] | None:
    """Where the Studio draws a CAD toolhead and its hotend, as vectors (mm) from the X-beam axis node.

    The viewport seats CAD Port 0 on the carriage bolt face, puts the hotend's top flange at
    Port 1 and hangs the hotend straight down. Publishing those datums here keeps the drawing
    data-driven (no per-toolhead literals in the Studio) and lets ``printsim check`` compare the
    drawn nozzle with the nozzle node the solvers use (``drawn_minus_solved_nozzle_mm``).

    ``None`` when there is no CAD toolhead visual, or when it is not bolted to a front or top
    carriage face (Delta effectors, bottom and dual rails use the procedural layout).
    """
    if spec.architecture == "delta":
        return None
    x_mount = spec.gantry.effective_x_rail_mount
    if x_mount not in ("front", "top"):
        return None
    try:
        from printsim.cad_assets.registry import get_hardware_asset_manifest
    except ImportError:
        return None

    asset_id = resolve_toolhead_cad_asset_id(
        (spec.toolhead.preset_id or "").lower().strip(),
        z_probe_type=getattr(spec.toolhead, "z_probe_type", None),
    )
    manifest = get_hardware_asset_manifest("toolheads", asset_id) if asset_id else None
    if not manifest:
        return None
    p0, p1 = manifest.get("port0_mm"), manifest.get("port1_mm")
    if not (isinstance(p0, list) and isinstance(p1, list) and len(p0) == 3 and len(p1) == 3):
        return None
    port1 = np.array(p1, dtype=float) - np.array(p0, dtype=float)

    hotend_id = (spec.toolhead.hotend.preset_id or "").lower().strip()
    hotend_manifest = get_hardware_asset_manifest("hotends", hotend_id) if hotend_id else None
    hp0, hp1 = (hotend_manifest or {}).get("port0_mm"), (hotend_manifest or {}).get("port1_mm")
    if isinstance(hp0, list) and isinstance(hp1, list) and len(hp0) == 3 and len(hp1) == 3:
        hotend_drop_mm = float(hp0[2]) - float(hp1[2])
        hotend_drop_source = "cad_port1"
    else:
        hotend_drop_mm = float(spec.toolhead.hotend.overall_length_mm)
        hotend_drop_source = "overall_length_mm"

    # Toolheads that re-seat the hotend so the nozzle lands on a fixed datum (StealthBurner's
    # swappable printed mounts): Port 1 Z follows the hotend length up to a hard stop.
    seat = manifest.get("hotend_seat")
    if isinstance(seat, dict) and "nozzle_datum_z_mm" in seat:
        port1[2] = min(
            float(seat.get("port1_z_max_mm", float("inf"))),
            float(seat["nozzle_datum_z_mm"]) + hotend_drop_mm,
        )

    yaw_rules = manifest.get("standalone_hotend_yaw_deg")
    hotend_yaw_deg = 0.0
    if isinstance(yaw_rules, dict):
        hotend_yaw_deg = next(
            (float(deg) for prefix, deg in yaw_rules.items() if hotend_id.startswith(str(prefix))), 0.0
        )

    port0 = x_carriage_mount_points_m(spec, x_mount)[1] * 1e3
    hotend_mount = port0 + port1
    drawn_nozzle = hotend_mount - np.array([0.0, 0.0, hotend_drop_mm])
    _, solved_nozzle_m = toolhead_offsets_on_actual_mount_m(spec)
    solved_nozzle = solved_nozzle_m * 1e3 + np.array([0.0, float(resolve_z_probe(spec)["cog_y_shift_mm"]), 0.0])

    def _r(vec: np.ndarray) -> list[float]:
        return [round(float(v), 3) for v in vec]

    return {
        "toolhead_asset_id": asset_id,
        "x_rail_mount": x_mount,
        "port0_from_xbeam_axis_mm": _r(port0),
        "port1_cad_mm": [round(float(a) - float(b), 3) for a, b in zip(p1, p0)],
        "port1_mm": _r(port1),
        "hotend_seat": seat if isinstance(seat, dict) else None,
        "hotend_mount_from_xbeam_axis_mm": _r(hotend_mount),
        "hotend_drop_mm": round(hotend_drop_mm, 3),
        "hotend_drop_source": hotend_drop_source,
        "hotend_yaw_deg": hotend_yaw_deg,
        "drawn_nozzle_from_xbeam_axis_mm": _r(drawn_nozzle),
        "solved_nozzle_from_xbeam_axis_mm": _r(solved_nozzle),
        "drawn_minus_solved_nozzle_mm": _r(drawn_nozzle - solved_nozzle),
    }


# Y distance (mm) from each origin toolhead offsets used to be authored from to the X-beam
# centreline, on the reference front mounting (docs/CAD_AND_FEA_PITFALLS.md §6A).
_LEGACY_OFFSET_ORIGINS_MM: dict[str, float] = {
    "the carriage centre": 18.0,
    "the carriage bolt face": 23.0,
    "the rail raceway": 15.3,
}


def legacy_toolhead_offset_hint(spec: PrinterSpec) -> str | None:
    """Explain a spec whose toolhead offsets look measured from the carriage, else ``None``.

    Offsets are measured from the X-beam centreline since 2026-11-28. A build saved before that
    (Studio autosave, a hand-written YAML) keeps carriage-referenced numbers, which silently put
    the toolhead 15-23 mm too close to the beam. Detected two ways on a front-carriage datum:
    the nozzle sits behind or inside the carriage bolt face, or it misses the preset's CAD hotend
    axis by exactly one of the legacy origin shifts.
    """
    if spec.architecture == "delta" or getattr(spec.toolhead, "offset_datum_rail_mount", "front") != "front":
        return None
    face_y_mm = 1e3 * float(TOOLHEAD_OFFSET_REFERENCE_FACE_M["front"][1])
    probe_dy_mm = float(resolve_z_probe(spec)["cog_y_shift_mm"])
    noz_y_mm = float(spec.toolhead.nozzle_offset_mm[1]) + probe_dy_mm
    fix = (
        "Offsets are measured from the X-beam centreline (carriage bolt face at Y = -23 mm on a "
        "20 mm beam + front MGN12H): re-select the toolhead preset, or shift cog_offset_mm and "
        "nozzle_offset_mm in Y by the amount stated."
    )
    asset_id = resolve_toolhead_cad_asset_id(
        (spec.toolhead.preset_id or ""), z_probe_type=getattr(spec.toolhead, "z_probe_type", None)
    )
    manifest = None
    if asset_id:
        try:
            from printsim.cad_assets.registry import get_hardware_asset_manifest

            manifest = get_hardware_asset_manifest("toolheads", asset_id)
        except ImportError:
            manifest = None
    p0, p1 = (manifest or {}).get("port0_mm"), (manifest or {}).get("port1_mm")
    if isinstance(p0, list) and isinstance(p1, list) and len(p0) == 3 and len(p1) == 3:
        gap_mm = noz_y_mm - (face_y_mm + float(p1[1]) - float(p0[1]))  # > 0: nozzle too close to the beam
        for origin, shift_mm in _LEGACY_OFFSET_ORIGINS_MM.items():
            if abs(gap_mm - shift_mm) <= 1.5:
                return (
                    f"Toolhead offsets look measured from {origin}: the nozzle is {gap_mm:.1f} mm closer to "
                    f"the X beam than the '{asset_id}' CAD hotend axis (needs {-shift_mm:+.1f} mm in Y). {fix}"
                )
        return None
    if noz_y_mm > face_y_mm - 5.0:
        return (
            f"Toolhead nozzle offset Y = {noz_y_mm:.1f} mm puts the nozzle inside or behind the X carriage "
            f"(bolt face at Y = {face_y_mm:.0f} mm), so the offsets look measured from the carriage "
            f"(needs about -18 mm in Y). {fix}"
        )
    return None


def _attach_toolhead_cog_and_nozzle(
    nodes: list[StructuralNode],
    members: list[StructuralMember],
    spec: PrinterSpec,
    base_node_id: str = "toolhead",
    fastener_springs: list[FastenerSpring] | None = None,
) -> dict[str, float]:
    """Attach explicit 6-DOF toolhead_cog and nozzle_tip nodes via carriage mount & hotend stem."""
    from printsim.geometry import builder as _b

    nmap = {n.id: n for n in nodes}
    if base_node_id not in nmap:
        return {}

    base_node = nmap[base_node_id]
    base_pos = base_node.position_m
    acc = resolve_toolhead_hardware_accessories(spec)
    block_total_g, block_delta_g = _b.x_carriage_block_mass_delta_g(spec)
    toolhead_kg = max((float(acc["effective_total_mass_g"]) + block_delta_g) * 1e-3, 0.03)
    hotend_kg = float(acc["effective_hotend_mass_g"]) * 1e-3
    probe_cfg = resolve_z_probe(spec)
    cog_y_shift_m = float(probe_cfg["cog_y_shift_mm"]) * 1e-3

    # Linear carriage block stays on X-beam centerline; Rayleigh-equivalent lower cantilevered hotend mass (~28% of hotend mass) sits at nozzle tip
    nozzle_lumped_kg = max(0.010, min(0.28 * hotend_kg, max(toolhead_kg - 0.06, 0.015)))
    desired_base_kg = 0.04 if spec.architecture == "delta" else (block_total_g * 1e-3)
    max_base_kg = max(toolhead_kg - nozzle_lumped_kg - 0.02, 0.005)
    base_lumped_kg = min(desired_base_kg, max_base_kg)
    cog_lumped_kg = max(toolhead_kg - base_lumped_kg - nozzle_lumped_kg, 0.02)

    # Carriage pivot: the toolhead chain (and the carriage block mass) hangs off the carriage
    # block centre, rigidly tied to the beam-axis node the offsets are measured from.
    pivot_off = x_carriage_pivot_offset_m(spec)
    beam_pos = base_pos
    if fastener_springs is not None and float(np.linalg.norm(pivot_off)) > 1e-6:
        mount_base_id = "toolhead_carriage"
        base_pos = beam_pos + pivot_off
        base_node.lumped_mass_kg = 0.0  # carriage block mass moves to the carriage node
        nodes.append(
            _b.StructuralNode(
                id=mount_base_id,
                position_m=base_pos,
                lumped_mass_kg=base_lumped_kg,
                role="toolhead",
            )
        )
        fastener_springs.append(
            _b.FastenerSpring(
                id="toolhead_carriage_tie",
                bay="toolhead",
                shell_node_id=base_node_id,
                frame_node_id=mount_base_id,
                k_shear_n_m=_CARRIAGE_TIE_K_N_M,
                k_normal_n_m=_CARRIAGE_TIE_K_N_M,
                k_rot_nm_rad=_CARRIAGE_TIE_K_ROT_NM_RAD,
                normal_vec=(0.0, 0.0, 1.0),
                offset_m=tuple(float(v) for v in pivot_off),
                k_diag_6dof=(_CARRIAGE_TIE_K_N_M,) * 3 + (_CARRIAGE_TIE_K_ROT_NM_RAD,) * 3,
                offset_frame_m=(0.0, 0.0, 0.0),
            )
        )
    else:
        mount_base_id = base_node_id
        base_node.lumped_mass_kg = base_lumped_kg

    cog_offset, nozzle_offset = toolhead_offsets_on_actual_mount_m(spec)

    if abs(cog_y_shift_m) > 0.0:
        cog_offset[1] += cog_y_shift_m
        nozzle_offset[1] += cog_y_shift_m

    cog_norm = float(np.linalg.norm(beam_pos + cog_offset - base_pos))
    is_zero_cog = cog_norm < 1e-4
    cog_pos = base_pos.copy() if is_zero_cog else (beam_pos + cog_offset)

    nozzle_pos = beam_pos + nozzle_offset

    # For top-heavy direct-drive toolheads (CoG ABOVE rail Z while nozzle hangs BELOW rail Z),
    # a 2-beam series chain (base -> +Z cog -> -Z nozzle) forms an unphysical C-shaped hairpin
    # that stretches nozzle_stem by +cog_z and levers upper-extruder flex backwards onto the nozzle.
    # Insert a rail-height T-branch junction ("toolhead_chassis") so toolhead_mount carries rail->chassis,
    # nozzle_stem hangs from rail-level chassis->nozzle, and toolhead_mount_upper carries chassis->cog.
    use_t_branch = (
        not is_zero_cog
        and float(cog_pos[2] - base_pos[2]) > 1e-4
        and float(nozzle_pos[2] - base_pos[2]) < -1e-4
    )
    if use_t_branch:
        chassis_pos = np.array([cog_pos[0], cog_pos[1], base_pos[2]], dtype=float)
        chassis_xy_norm = float(np.linalg.norm(chassis_pos - base_pos))
        is_zero_mount = chassis_xy_norm < 1e-4
        if is_zero_mount:
            chassis_pos = base_pos.copy()
        junc_id = "toolhead_chassis"
        junc_pos = chassis_pos
        nodes.append(
            _b.StructuralNode(
                id=junc_id,
                position_m=chassis_pos,
                lumped_mass_kg=0.0,
                role="toolhead",
            )
        )
    else:
        is_zero_mount = is_zero_cog
        junc_id = "toolhead_cog"
        junc_pos = cog_pos

    stem_vec = nozzle_pos - junc_pos
    stem_len = float(np.linalg.norm(stem_vec))
    is_zero_stem = stem_len < 1e-4
    if is_zero_stem:
        nozzle_pos = junc_pos.copy()

    nodes.append(
        _b.StructuralNode(
            id="toolhead_cog",
            position_m=cog_pos,
            lumped_mass_kg=cog_lumped_kg,
            role="cog",
        )
    )
    nodes.append(
        _b.StructuralNode(
            id="nozzle_tip",
            position_m=nozzle_pos,
            lumped_mass_kg=nozzle_lumped_kg,
            role="nozzle",
        )
    )

    l_mount_m = 0.0 if is_zero_mount else float(np.linalg.norm(junc_pos - base_pos))
    l_stem_m = 0.0 if is_zero_stem else stem_len
    props = compute_toolhead_link_props(spec, l_mount_m=l_mount_m, l_stem_m=l_stem_m)

    base_mount_mat = get_material(spec.toolhead.effective_carriage_mount_material)
    mount_mat = base_mount_mat.model_copy(
        update={
            "youngs_modulus_pa": props["e_mount_eff"],
            "shear_modulus_pa": props["g_mount"],
            "density_kg_m3": 1e-3,
            "cost_per_kg_usd": 0.0,
        }
    )

    if is_zero_mount and fastener_springs is not None:
        fastener_springs.append(
            _b.FastenerSpring(
                id="toolhead_cog_spring",
                bay="toolhead",
                shell_node_id=mount_base_id,
                frame_node_id=junc_id,
                k_shear_n_m=props["k_t_spring"],
                k_normal_n_m=props["k_t_spring"],
                k_rot_nm_rad=props["k_r_spring"],
                normal_vec=(0.0, 0.0, 1.0),
                offset_m=(0.0, 0.0, 0.0),
            )
        )
    else:
        mount_prof = ProfileSpec.model_construct(
            id="toolhead_mount_profile",
            name=(
                f"Toolhead Carriage+Body ({spec.toolhead.effective_carriage_mount_material}/"
                f"{spec.toolhead.effective_body_material})"
            ),
            shape="solid_bar",
            width_m=0.026,
            height_m=0.018,
            area_m2=props["area_mount"],
            iy_m4=props["iy_mount"],
            iz_m4=props["iz_mount"],
            j_m4=props["j_mount"],
        )
        members.append(
            _b.StructuralMember(
                id="toolhead_mount",
                start_id=mount_base_id,
                end_id=junc_id,
                profile=mount_prof,
                material=mount_mat,
                role="toolhead",
            )
        )

    if use_t_branch:
        # Upper extruder arm (toolhead_chassis -> toolhead_cog) sits above the carriage mount:
        # size its section against its own vertical span l_upper_m and Stage-2 body housing
        # stiffness (never horizontal l_mount_m, which shrinks toward zero on wrap-around
        # toolheads like P4T/Dreadnaught, and never double-counting Stage-1 rail/Tap/backplate).
        l_upper_m = max(float(np.linalg.norm(cog_pos - junc_pos)), 1e-4)
        upper_stiff_mult = 4.0
        k_up_rot_y = upper_stiff_mult * float(props["k_body_rot_y"])
        k_up_rot_z = upper_stiff_mult * float(props["k_body_rot_z"])
        ei_y_raw_u = upper_stiff_mult * float(props["ei_y_raw"])
        ei_z_raw_u = upper_stiff_mult * float(props["ei_z_raw"])
        gj_raw_u = upper_stiff_mult * float(props["gj_raw"])
        ei_y_up = ei_y_raw_u * k_up_rot_y / max(k_up_rot_y + ei_y_raw_u / l_upper_m, 1e-9)
        ei_z_up = ei_z_raw_u * k_up_rot_z / max(k_up_rot_z + ei_z_raw_u / l_upper_m, 1e-9)
        gj_up = gj_raw_u * k_up_rot_z / max(k_up_rot_z + gj_raw_u / l_upper_m, 1e-9)
        e_up = max(float(props["e_mount_eff"]), 1e5)
        g_up = max(float(props["g_mount"]), 1e5)
        area_up = min(2.2e-4, 5.0e8 * l_upper_m / max(e_up, 1e6))
        upper_prof = ProfileSpec.model_construct(
            id="toolhead_mount_profile",
            name=(
                f"Toolhead Upper Extruder Arm ({spec.toolhead.effective_body_material})"
            ),
            shape="solid_bar",
            width_m=0.026,
            height_m=0.018,
            area_m2=area_up,
            iy_m4=ei_y_up / e_up,
            iz_m4=ei_z_up / e_up,
            j_m4=gj_up / g_up,
        )
        members.append(
            _b.StructuralMember(
                id="toolhead_mount_upper",
                start_id=junc_id,
                end_id="toolhead_cog",
                profile=upper_prof,
                material=mount_mat,
                role="toolhead",
            )
        )

    if is_zero_stem and fastener_springs is not None:
        fastener_springs.append(
            _b.FastenerSpring(
                id="nozzle_stem_spring",
                bay="toolhead",
                shell_node_id=junc_id,
                frame_node_id="nozzle_tip",
                k_shear_n_m=props["k_stem_eff"],
                k_normal_n_m=props["k_stem_eff"],
                k_rot_nm_rad=max(props["k_rot_th"] * 1.5, 500.0),
                normal_vec=(0.0, 0.0, 1.0),
                offset_m=(0.0, 0.0, 0.0),
            )
        )
    else:
        hb_mat = get_material(spec.toolhead.hotend.heatbreak_material)
        stem_mat = hb_mat.model_copy(
            update={
                "youngs_modulus_pa": props["e_stem"],
                "density_kg_m3": 1e-3,
                "cost_per_kg_usd": 0.0,
            }
        )
        stem_prof = ProfileSpec.model_construct(
            id="nozzle_stem_profile",
            name=f"Hotend Nozzle Stem ({spec.toolhead.hotend.mount_style})",
            shape="rod",
            width_m=0.012,
            height_m=0.012,
            area_m2=props["area_stem"],
            iy_m4=props["i_stem"],
            iz_m4=props["i_stem"],
            j_m4=props["j_stem"],
        )
        members.append(
            _b.StructuralMember(
                id="nozzle_stem",
                start_id=junc_id,
                end_id="nozzle_tip",
                profile=stem_prof,
                material=stem_mat,
                role="toolhead",
            )
        )

    return {
        "rail_carriage_n_per_mm": props["k_rail_carriage_n_per_mm"],
        "backplate_only_n_per_mm": props["k_backplate_only_n_per_mm"],
        "carriage_mount_n_per_mm": props["k_carriage_plate_n_per_mm"],
        "body_n_per_mm": props["k_body_n_per_mm"],
        "hotend_clamp_n_per_mm": props["k_hotend_clamp_n_per_mm"],
        "hotend_total_n_per_mm": props["k_hotend_total_n_per_mm"],
        "combined_toolhead_n_per_mm": props["k_combined_toolhead_n_per_mm"],
    }

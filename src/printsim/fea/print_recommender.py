"""FEA-driven part-by-part FDM print-settings recommender (strict SI internals, Pyodide-safe).

Uses Rayleigh quotient modal sensitivity on the governing X & Y modes together with the
sandwich skin + gyroid infill mechanics in :mod:`printsim.fea.print_structure` to recommend
per-part wall counts, top/bottom layer counts, and gyroid infill percentages:

* High-strain stationary printed parts (motor mounts, front idlers, Z-joints, braces) ->
  higher walls & infill to maximize stiffness with zero moving-mass penalty.
* Low-strain moving printed parts (fan shrouds, cowlings, lightly loaded covers) ->
  lighter walls & infill to shed moving mass and raise resonance frequency.
* High-strain moving printed parts (toolhead chassis, printed X-carriage, printed XY-joints) ->
  balanced wall-heavy / moderate-infill sections where outer skins carry bending efficiently.
* Carbon-fiber / low-``e3_ratio`` filaments -> enforce stricter interlayer safety factor
  margins when peak stress is significant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from printsim.fea.print_structure import (
    VORON_DEFAULT_PRINT_SETTINGS,
    PrintSettings,
    print_settings_scale_factors,
)
from printsim.schema import PrinterSpec, get_material

_WALL_GRID: tuple[int, ...] = (2, 3, 4, 5, 6, 8)
_TB_GRID: tuple[int, ...] = (3, 4, 5, 6, 8)
_INFILL_GRID: tuple[float, ...] = (15.0, 25.0, 40.0, 60.0, 80.0, 100.0)

_SHROUD_KEYWORDS: tuple[str, ...] = (
    "shroud",
    "duct",
    "cowling",
    "cover",
    "fan",
    "faceplate",
    "visor",
)


@dataclass
class _PrintedPartCandidate:
    part_id: str
    label: str
    zone: str  # "toolhead" | "gantry" | "carriage" | "brace"
    material_id: str
    material_name: str
    is_moving: bool
    affects_x: bool
    affects_y: bool
    characteristic_thickness_m: float
    mass_kg: float
    strain_energy_share_x: float  # 0..1 fraction of governing X-mode strain energy
    strain_energy_share_y: float  # 0..1 fraction of governing Y-mode strain energy
    kinetic_energy_share_x: float  # 0..1 fraction of governing X-mode kinetic energy
    kinetic_energy_share_y: float  # 0..1 fraction of governing Y-mode kinetic energy
    peak_stress_pa: float
    e3_ratio: float
    yield_eff_pa: float
    current_ps: PrintSettings


def _settings_to_dict(ps: PrintSettings) -> dict[str, Any]:
    return {
        "walls": int(ps.walls),
        "top_bottom_layers": int(ps.top_bottom_layers),
        "infill_pct": round(float(ps.infill_fraction) * 100.0, 1),
        "line_width_mm": round(float(ps.line_width_m) * 1e3, 3),
        "layer_height_mm": round(float(ps.layer_height_m) * 1e3, 3),
    }


def _resolve_current_ps(spec: PrinterSpec, *keys: str | None) -> PrintSettings:
    ps_spec = getattr(spec, "print_settings", None)
    if ps_spec is None:
        return VORON_DEFAULT_PRINT_SETTINGS
    resolved = ps_spec.resolve_for_part(*keys)
    if resolved is not None:
        return resolved
    return VORON_DEFAULT_PRINT_SETTINGS


def _effective_yield_pa(material_id: str, chamber_temp_c: float) -> tuple[float, float, str]:
    """Return ``(yield_eff_pa, e3_ratio, material_name)`` with temp & Z-anisotropy derating."""
    mat = get_material(material_id)
    e3 = float(np.clip(getattr(mat, "e3_ratio", 0.70), 0.20, 1.0))
    temp_ret = float(np.clip(mat.modulus_retention_at_temp(chamber_temp_c), 0.25, 1.0))
    # Interlayer Z-bond strength knockdown tracks e3_ratio for FDM polymers
    z_aniso_margin = 0.50 + 0.50 * e3 if bool(mat.is_printed_polymer) else 1.0
    yield_eff_pa = max(float(mat.yield_strength_pa) * temp_ret * z_aniso_margin, 1.0e6)
    return yield_eff_pa, e3, str(mat.name)


def _is_printed_polymer(material_id: str | None) -> bool:
    if not material_id:
        return False
    try:
        return bool(get_material(str(material_id)).is_printed_polymer)
    except KeyError:
        return False


def _extract_governing_modes(modal_d: dict[str, Any]) -> tuple[float, float, dict[str, Any] | None, dict[str, Any] | None]:
    """Return ``(f_x_hz, f_y_hz, mode_x_dict, mode_y_dict)`` from modal report dict."""
    shaper_x = modal_d.get("shaper_x") or {}
    shaper_y = modal_d.get("shaper_y") or {}
    f_fund = float(modal_d.get("fundamental_freq_hz") or 50.0)
    f_x_hz = float(shaper_x.get("effective_freq_hz") or modal_d.get("primary_x_freq_hz") or f_fund)
    f_y_hz = float(shaper_y.get("effective_freq_hz") or modal_d.get("primary_y_freq_hz") or f_fund)

    modes = modal_d.get("modes") or []
    mode_x: dict[str, Any] | None = None
    mode_y: dict[str, Any] | None = None
    best_x = -1.0
    best_y = -1.0
    for m in modes:
        if not isinstance(m, dict):
            continue
        px = float(m.get("axis_x_participation", 0.0) or 0.0)
        py = float(m.get("axis_y_participation", 0.0) or 0.0)
        if px > best_x:
            best_x = px
            mode_x = m
        if py > best_y:
            best_y = py
            mode_y = m
    return max(f_x_hz, 5.0), max(f_y_hz, 5.0), mode_x, mode_y


def _index_modal_toolhead_parts(
    modal_d: dict[str, Any], mode_dict: dict[str, Any] | None
) -> dict[str, dict[str, Any]]:
    raw = None
    if isinstance(mode_dict, dict) and mode_dict.get("toolhead_parts"):
        raw = mode_dict.get("toolhead_parts")
    elif modal_d.get("toolhead_parts"):
        raw = modal_d.get("toolhead_parts")
    out: dict[str, dict[str, Any]] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("id"):
                out[str(item["id"])] = item
    return out


def _collect_printed_parts(
    spec: PrinterSpec,
    report: dict[str, Any],
    assembly: Any | None = None,
) -> tuple[list[_PrintedPartCandidate], float, float]:
    """Extract all printed polymer parts/subparts and their FEA/modal energy shares."""
    static_d = report.get("static_fea") or {}
    modal_d = report.get("modal_fea") or report.get("modal") or {}
    sens_d = report.get("sensitivity") or {}
    kin_d = report.get("kinematics") or {}

    f_x_hz, f_y_hz, mode_x, mode_y = _extract_governing_modes(modal_d)
    chamber_c = float(spec.frame.chamber_temp_c)

    # Moving mass estimates (kg) for kinetic energy participation fallback
    m_x_moving_kg = max(
        float(kin_d.get("x_moving_mass_kg") or (float(spec.toolhead.total_mass_g) * 1e-3)),
        0.08,
    )
    m_y_moving_kg = max(
        float(kin_d.get("y_moving_mass_kg") or (m_x_moving_kg + 0.55)),
        m_x_moving_kg,
    )

    pg_sens: dict[str, Any] = sens_d.get("part_group_sensitivities") or {}
    th_parts_static: list[dict[str, Any]] = list(static_d.get("toolhead_parts") or [])
    th_parts_mx = _index_modal_toolhead_parts(modal_d, mode_x)
    th_parts_my = _index_modal_toolhead_parts(modal_d, mode_y)

    # Map CAD toolhead subpart names -> material_id if assembly superelement is available
    cad_th_subpart_mats: dict[str, str] = {}
    if assembly is not None:
        for se in getattr(assembly, "superelements", ()) or ():
            if str(getattr(se, "id", "")) == "toolhead_mount":
                rec = getattr(se, "subpart_recovery", None)
                if rec is not None:
                    for sp_n, sp_m in zip(rec.names, rec.materials):
                        if sp_m:
                            cad_th_subpart_mats[f"cad_th_{sp_n}"] = str(sp_m)
                break

    th_flex = static_d.get("toolhead_flex_breakdown") or {}
    th_total_comp_frac = float(
        th_flex.get("carriage_and_body_pct", 0.0) or 0.0
    ) / 100.0
    th_pg = pg_sens.get("toolhead_mount") or {}
    if th_total_comp_frac <= 1e-6 and th_pg.get("compliance_share_pct") is not None:
        th_total_comp_frac = float(th_pg["compliance_share_pct"]) / 100.0

    body_mat_id = spec.toolhead.effective_body_material
    car_mat_id = spec.toolhead.effective_carriage_mount_material
    hm_mat_id = spec.toolhead.effective_hotend_mount_material
    bkt_mat_id = spec.gantry.bracket_material

    candidates: list[_PrintedPartCandidate] = []
    seen_ids: set[str] = set()

    # 1. Toolhead printed parts / CAD subparts
    has_toolhead_entry = False
    for p in th_parts_static:
        if not isinstance(p, dict):
            continue
        pid = str(p.get("id") or "")
        if not pid or pid in seen_ids:
            continue
        stage = str(p.get("stage") or "")
        name_l = str(p.get("name") or pid).lower()

        # Skip strictly non-printed hardware stages
        if pid in ("rail_carriage", "hotend_neck", "heater_nozzle", "hotend_brace", "extruder_upper"):
            continue
        if pid.startswith("cad_he_"):
            continue

        # Determine material_id for this toolhead part
        if pid in cad_th_subpart_mats:
            mat_id = cad_th_subpart_mats[pid]
            if not _is_printed_polymer(mat_id):
                # If single-material asset was overridden by spec body_material, check body_mat_id
                if _is_printed_polymer(body_mat_id) and str(p.get("material") or "") == get_material(body_mat_id).name:
                    mat_id = body_mat_id
                else:
                    continue
        elif pid == "carriage_backplate" or stage == "backplate":
            mat_id = car_mat_id
        elif pid == "hotend_clamp" or stage == "hotend_clamp":
            mat_id = hm_mat_id
        else:
            mat_id = body_mat_id

        if not _is_printed_polymer(mat_id):
            continue

        is_shroud = (
            stage in ("cooling_shroud", "shroud", "non_structural")
            or not bool(p.get("is_structural", True))
            or any(kw in name_l for kw in _SHROUD_KEYWORDS)
        )
        zone = "carriage" if (pid == "carriage_backplate" or stage == "backplate") else "toolhead"
        char_t_m = 0.004 if is_shroud else (0.008 if zone == "carriage" else 0.006)
        mass_kg = max(float(p.get("mass_g") or 25.0) * 1e-3, 0.003)

        # Strain energy share (fraction of total system modal strain energy)
        comp_pct = float(p.get("compliance_share_pct") or 0.0)
        mx_item = th_parts_mx.get(pid) or {}
        my_item = th_parts_my.get(pid) or {}
        u_mx = float(mx_item.get("strain_energy_pct") or 0.0) / 100.0
        u_my = float(my_item.get("strain_energy_pct") or 0.0) / 100.0
        if u_mx > 0.0 and th_total_comp_frac > 0.0:
            u_share_x = min(0.85, u_mx * max(th_total_comp_frac, 0.08))
        else:
            u_share_x = float(np.clip(comp_pct / 100.0, 0.0, 0.85))
        if u_my > 0.0 and th_total_comp_frac > 0.0:
            u_share_y = min(0.85, u_my * max(th_total_comp_frac, 0.08))
        else:
            u_share_y = u_share_x
        if is_shroud:
            u_share_x = min(u_share_x, 0.005)
            u_share_y = min(u_share_y, 0.005)

        # Kinetic energy share for moving toolhead part
        t_share_x = float(np.clip(mass_kg / m_x_moving_kg, 0.002, 0.65))
        t_share_y = float(np.clip(mass_kg / m_y_moving_kg, 0.001, 0.45))
        if mx_item.get("kinetic_energy_pct") is not None:
            k_mx = float(mx_item["kinetic_energy_pct"]) / 100.0
            if k_mx > 0.0:
                t_share_x = float(np.clip(0.5 * t_share_x + 0.5 * k_mx, 0.002, 0.65))
        if my_item.get("kinetic_energy_pct") is not None:
            k_my = float(my_item["kinetic_energy_pct"]) / 100.0
            if k_my > 0.0:
                t_share_y = float(np.clip(0.5 * t_share_y + 0.5 * k_my * (m_x_moving_kg / m_y_moving_kg), 0.001, 0.45))

        stress_mpa = float(p.get("stress_mpa") or 0.0)
        if stress_mpa <= 0.0 and not is_shroud:
            stress_mpa = max(0.5, float(static_d.get("max_von_mises_mpa") or 4.0) * 0.25)

        yield_eff_pa, e3, mat_name = _effective_yield_pa(mat_id, chamber_c)
        cur_ps = _resolve_current_ps(
            spec,
            pid,
            "x_carriage" if zone == "carriage" else "toolhead_chassis",
            zone,
            "toolhead",
        )
        candidates.append(
            _PrintedPartCandidate(
                part_id=pid,
                label=str(p.get("name") or pid),
                zone=zone,
                material_id=mat_id,
                material_name=mat_name,
                is_moving=True,
                affects_x=True,
                affects_y=True,
                characteristic_thickness_m=char_t_m,
                mass_kg=mass_kg,
                strain_energy_share_x=u_share_x,
                strain_energy_share_y=u_share_y,
                kinetic_energy_share_x=t_share_x,
                kinetic_energy_share_y=t_share_y,
                peak_stress_pa=max(stress_mpa, 0.0) * 1e6,
                e3_ratio=e3,
                yield_eff_pa=yield_eff_pa,
                current_ps=cur_ps,
            )
        )
        seen_ids.add(pid)
        has_toolhead_entry = True

    # Fallback toolhead chassis if no toolhead_parts were present in report
    if not has_toolhead_entry and _is_printed_polymer(body_mat_id):
        yield_eff_pa, e3, mat_name = _effective_yield_pa(body_mat_id, chamber_c)
        mass_kg = max(float(spec.toolhead.total_mass_g) * 0.30 * 1e-3, 0.025)
        u_share = float(np.clip(th_total_comp_frac, 0.02, 0.65))
        candidates.append(
            _PrintedPartCandidate(
                part_id="toolhead_chassis",
                label=f"{spec.toolhead.name or 'Toolhead'} Printed Chassis",
                zone="toolhead",
                material_id=body_mat_id,
                material_name=mat_name,
                is_moving=True,
                affects_x=True,
                affects_y=True,
                characteristic_thickness_m=0.006,
                mass_kg=mass_kg,
                strain_energy_share_x=u_share,
                strain_energy_share_y=u_share,
                kinetic_energy_share_x=float(np.clip(mass_kg / m_x_moving_kg, 0.02, 0.50)),
                kinetic_energy_share_y=float(np.clip(mass_kg / m_y_moving_kg, 0.01, 0.35)),
                peak_stress_pa=max(float(static_d.get("max_von_mises_mpa") or 4.0) * 0.35, 1.0) * 1e6,
                e3_ratio=e3,
                yield_eff_pa=yield_eff_pa,
                current_ps=_resolve_current_ps(spec, "toolhead_chassis", "toolhead"),
            )
        )
        seen_ids.add("toolhead_chassis")

    # 2. Printed X-carriage if not already represented by carriage_backplate
    if "carriage_backplate" not in seen_ids and "x_carriage" not in seen_ids and _is_printed_polymer(car_mat_id):
        yield_eff_pa, e3, mat_name = _effective_yield_pa(car_mat_id, chamber_c)
        mass_kg = 0.028
        u_car = float(np.clip(th_total_comp_frac * 0.35, 0.015, 0.40))
        candidates.append(
            _PrintedPartCandidate(
                part_id="x_carriage",
                label="Printed X-Carriage Mount",
                zone="carriage",
                material_id=car_mat_id,
                material_name=mat_name,
                is_moving=True,
                affects_x=True,
                affects_y=True,
                characteristic_thickness_m=0.008,
                mass_kg=mass_kg,
                strain_energy_share_x=u_car,
                strain_energy_share_y=u_car,
                kinetic_energy_share_x=float(np.clip(mass_kg / m_x_moving_kg, 0.01, 0.30)),
                kinetic_energy_share_y=float(np.clip(mass_kg / m_y_moving_kg, 0.005, 0.20)),
                peak_stress_pa=max(float(static_d.get("max_von_mises_mpa") or 4.0) * 0.40, 1.5) * 1e6,
                e3_ratio=e3,
                yield_eff_pa=yield_eff_pa,
                current_ps=_resolve_current_ps(spec, "x_carriage", "carriage"),
            )
        )
        seen_ids.add("x_carriage")

    # 3. Printed gantry brackets (stationary motor/idler mounts + moving XY joints + Z joints)
    if _is_printed_polymer(bkt_mat_id):
        yield_eff_pa, e3, mat_name = _effective_yield_pa(bkt_mat_id, chamber_c)
        belt_t_n = float(getattr(spec.gantry.belt, "pretension_n", 45.0) or 45.0)
        # Approximate belt-load bearing stress on printed motor/idler mounts (~10 mm boss, ~2x belt tension)
        bkt_stress_mpa = max(2.5, (2.0 * belt_t_n) / (10.0 * 6.0))

        # 3a. Stationary corner motor mounts & front idlers
        gb_sens = pg_sens.get("gantry_brackets") or {}
        gb_comp = float(gb_sens.get("compliance_share_pct") or 0.0) / 100.0
        if gb_comp <= 1e-4:
            # Even when sensitivity wasn't computed, stationary motor/idler mounts carry belt compliance
            gb_comp = 0.08
        gb_mass_kg = max(float(gb_sens.get("mass_kg") or 0.22), 0.06)
        candidates.append(
            _PrintedPartCandidate(
                part_id="gantry_brackets",
                label="Gantry Motor & Idler Mounts",
                zone="gantry",
                material_id=bkt_mat_id,
                material_name=mat_name,
                is_moving=False,
                affects_x=True,
                affects_y=True,
                characteristic_thickness_m=0.010,
                mass_kg=gb_mass_kg,
                strain_energy_share_x=float(np.clip(gb_comp, 0.01, 0.60)),
                strain_energy_share_y=float(np.clip(gb_comp, 0.01, 0.60)),
                kinetic_energy_share_x=0.0,
                kinetic_energy_share_y=0.0,
                peak_stress_pa=bkt_stress_mpa * 1e6,
                e3_ratio=e3,
                yield_eff_pa=yield_eff_pa,
                current_ps=_resolve_current_ps(spec, "gantry_brackets", "gantry"),
            )
        )
        seen_ids.add("gantry_brackets")

        # 3b. Moving CoreXY XY-joint brackets
        if spec.architecture == "corexy":
            xy_sens = pg_sens.get("xy_joints") or {}
            xy_comp = float(xy_sens.get("compliance_share_pct") or 0.0) / 100.0
            if xy_comp <= 1e-4:
                xy_comp = 0.06
            xy_mass_kg = max(float(xy_sens.get("mass_kg") or 0.09), 0.03)
            candidates.append(
                _PrintedPartCandidate(
                    part_id="xy_joints",
                    label="CoreXY XY-Joint Brackets (L/R)",
                    zone="gantry",
                    material_id=bkt_mat_id,
                    material_name=mat_name,
                    is_moving=True,
                    affects_x=False,
                    affects_y=True,
                    characteristic_thickness_m=0.010,
                    mass_kg=xy_mass_kg,
                    strain_energy_share_x=float(np.clip(xy_comp * 0.35, 0.005, 0.40)),
                    strain_energy_share_y=float(np.clip(xy_comp, 0.01, 0.50)),
                    kinetic_energy_share_x=0.0,
                    kinetic_energy_share_y=float(np.clip(xy_mass_kg / m_y_moving_kg, 0.02, 0.35)),
                    peak_stress_pa=(bkt_stress_mpa * 0.90) * 1e6,
                    e3_ratio=e3,
                    yield_eff_pa=yield_eff_pa,
                    current_ps=_resolve_current_ps(spec, "xy_joints", "gantry_brackets", "gantry"),
                )
            )
            seen_ids.add("xy_joints")

    # 3c. Flying-gantry Z-joints when printed
    if spec.is_flying_gantry and str(spec.gantry.z_joint_material) == "printed":
        zj_mat_id = bkt_mat_id if _is_printed_polymer(bkt_mat_id) else "abs_printed"
        yield_eff_pa, e3, mat_name = _effective_yield_pa(zj_mat_id, chamber_c)
        zj_sens = pg_sens.get("z_gantry_joints") or {}
        zj_comp = float(zj_sens.get("compliance_share_pct") or 0.0) / 100.0
        if zj_comp <= 1e-4:
            zj_comp = 0.04
        zj_mass_kg = max(float(zj_sens.get("mass_kg") or 0.10), 0.04)
        candidates.append(
            _PrintedPartCandidate(
                part_id="z_gantry_joints",
                label="Flying-Gantry Z-Joint Brackets",
                zone="gantry",
                material_id=zj_mat_id,
                material_name=mat_name,
                is_moving=False,
                affects_x=True,
                affects_y=True,
                characteristic_thickness_m=0.009,
                mass_kg=zj_mass_kg,
                strain_energy_share_x=float(np.clip(zj_comp, 0.005, 0.40)),
                strain_energy_share_y=float(np.clip(zj_comp, 0.005, 0.40)),
                kinetic_energy_share_x=0.0,
                kinetic_energy_share_y=0.0,
                peak_stress_pa=3.5e6,
                e3_ratio=e3,
                yield_eff_pa=yield_eff_pa,
                current_ps=_resolve_current_ps(spec, "z_gantry_joints", "gantry_brackets", "gantry"),
            )
        )
        seen_ids.add("z_gantry_joints")

    # 4. Printed frame/gantry braces (if any brace superelement uses a printed polymer)
    if assembly is not None:
        for se in getattr(assembly, "superelements", ()) or ():
            if str(getattr(se, "category", "")) != "frame_braces":
                continue
            man = getattr(se, "manifest", None) or {}
            ref_mat = str(man.get("reference_material_id") or "")
            if not _is_printed_polymer(ref_mat):
                continue
            bid = str(getattr(se, "part_group_id", "") or "braces")
            if bid in seen_ids:
                continue
            yield_eff_pa, e3, mat_name = _effective_yield_pa(ref_mat, chamber_c)
            b_sens = pg_sens.get(bid) or {}
            b_comp = float(b_sens.get("compliance_share_pct") or 3.0) / 100.0
            b_mass_kg = max(float(getattr(se, "mass_kg", 0.08) or 0.08), 0.02)
            candidates.append(
                _PrintedPartCandidate(
                    part_id=bid,
                    label=str(getattr(se, "part_group_label", "") or "Printed Frame Braces"),
                    zone="brace",
                    material_id=ref_mat,
                    material_name=mat_name,
                    is_moving=False,
                    affects_x=True,
                    affects_y=True,
                    characteristic_thickness_m=0.012,
                    mass_kg=b_mass_kg,
                    strain_energy_share_x=float(np.clip(b_comp, 0.005, 0.40)),
                    strain_energy_share_y=float(np.clip(b_comp, 0.005, 0.40)),
                    kinetic_energy_share_x=0.0,
                    kinetic_energy_share_y=0.0,
                    peak_stress_pa=2.0e6,
                    e3_ratio=e3,
                    yield_eff_pa=yield_eff_pa,
                    current_ps=_resolve_current_ps(spec, bid, "braces", "brace"),
                )
            )
            seen_ids.add(bid)

    return candidates, f_x_hz, f_y_hz


def _optimize_single_part(
    part: _PrintedPartCandidate,
    f_x_hz: float,
    f_y_hz: float,
) -> tuple[PrintSettings, float, float, float, float, float, str]:
    """Grid-search slicer settings for one printed part using Rayleigh quotient sensitivity.

    Returns ``(best_ps, delta_mass_g, delta_stiff_pct, df_x_hz, df_y_hz, sf_best, rationale)``.
    """
    cur = part.current_ps
    char_t = part.characteristic_thickness_m

    # Minimum required structural safety factor: stricter for low-e3_ratio CF filaments under load
    stress_mpa = part.peak_stress_pa * 1e-6
    sf_min = 2.0
    min_walls_cf = 2
    if part.e3_ratio < 0.65 and stress_mpa >= 1.0:
        sf_min = 2.0 + 1.5 * (0.65 - part.e3_ratio)
        if stress_mpa >= 2.5:
            min_walls_cf = 4 if part.e3_ratio <= 0.50 else 3

    # Weight the lower-frequency (limiting) axis slightly more strongly
    w_x = 0.60 if f_x_hz <= f_y_hz else 0.40
    w_y = 1.0 - w_x

    def _eval_candidate(cand: PrintSettings) -> tuple[float, float, float, float, float, float, bool]:
        ps_k, ps_m = print_settings_scale_factors(cand, cur, char_t)
        dk_k = ps_k - 1.0
        dm_m = ps_m - 1.0

        df_x = f_x_hz * 0.5 * (part.strain_energy_share_x * dk_k - part.kinetic_energy_share_x * dm_m)
        df_y = f_y_hz * 0.5 * (part.strain_energy_share_y * dk_k - part.kinetic_energy_share_y * dm_m)
        df_comb = w_x * df_x + w_y * df_y

        eff_stress_pa = part.peak_stress_pa / max(ps_k, 0.15)
        sf = (
            min(part.yield_eff_pa / eff_stress_pa, 99.9)
            if eff_stress_pa > 1e-3
            else 99.9
        )
        feasible = (sf >= sf_min) and (cand.walls >= min_walls_cf)

        # Modest print-time / filament tie-breaker: prefer outer walls over excessive infill
        infill_pct = cand.infill_fraction * 100.0
        cost_pen_hz = (
            0.03 * max(0.0, (cand.walls - 2) / 6.0)
            + 0.10 * (max(0.0, (infill_pct - 15.0) / 85.0) ** 1.4)
            + 0.02 * max(0.0, (cand.top_bottom_layers - 3) / 5.0)
        )
        score = df_comb - cost_pen_hz
        return score, ps_k, ps_m, df_x, df_y, sf, feasible

    cur_score, _, _, _, _, cur_sf, cur_feasible = _eval_candidate(cur)

    best_ps = cur
    best_tuple = (cur_score, 1.0, 1.0, 0.0, 0.0, cur_sf, cur_feasible)

    # Fallback tracker in case no candidate satisfies sf_min (pick highest SF)
    fallback_ps = cur
    fallback_tuple = best_tuple

    for w in _WALL_GRID:
        for tb in _TB_GRID:
            if tb < w - 1 or tb > w + 2:
                continue
            for inf in _INFILL_GRID:
                # Realistic FDM coupling: solid/heavy infill always pairs with thick outer walls
                if inf >= 99.0 and w < 6:
                    continue
                if inf >= 80.0 and w < 5:
                    continue
                if inf >= 60.0 and w < 4:
                    continue
                cand = PrintSettings(
                    walls=w,
                    top_bottom_layers=tb,
                    infill_fraction=inf / 100.0,
                    line_width_m=cur.line_width_m,
                    layer_height_m=cur.layer_height_m,
                )
                ev = _eval_candidate(cand)
                if ev[5] > fallback_tuple[5] or (
                    abs(ev[5] - fallback_tuple[5]) < 1e-6 and ev[0] > fallback_tuple[0]
                ):
                    fallback_ps = cand
                    fallback_tuple = ev
                if not ev[6]:
                    continue
                if not best_tuple[6] or ev[0] > best_tuple[0]:
                    best_ps = cand
                    best_tuple = ev

    if not best_tuple[6]:
        best_ps = fallback_ps
        best_tuple = fallback_tuple

    # Hysteresis: keep current settings if improvement is negligible and current is already safe
    if cur_feasible and best_ps != cur and (best_tuple[0] - cur_score) < 0.03:
        best_ps = cur
        best_tuple = (cur_score, 1.0, 1.0, 0.0, 0.0, cur_sf, cur_feasible)

    _, ps_k, ps_m, df_x, df_y, sf_best, _ = best_tuple
    delta_mass_g = part.mass_kg * (ps_m - 1.0) * 1e3
    delta_stiff_pct = (ps_k - 1.0) * 100.0

    # Build concise engineering rationale
    u_max_pct = max(part.strain_energy_share_x, part.strain_energy_share_y) * 100.0
    t_max_pct = max(part.kinetic_energy_share_x, part.kinetic_energy_share_y) * 100.0
    if best_ps == cur:
        rationale = (
            f"Current {cur.walls}w/{cur.top_bottom_layers}tb/{cur.infill_fraction*100:.0f}% is already "
            f"near-optimal (SF {sf_best:.1f}x, strain {u_max_pct:.1f}%)."
        )
    elif not part.is_moving:
        rationale = (
            f"Stationary load-bearing part ({u_max_pct:.1f}% strain energy, 0% moving mass): "
            f"increase to {best_ps.walls}w/{best_ps.top_bottom_layers}tb/{best_ps.infill_fraction*100:.0f}% "
            f"for {delta_stiff_pct:+.1f}% stiffness."
        )
    elif delta_mass_g < -0.5:
        rationale = (
            f"Moving low-strain part ({u_max_pct:.1f}% strain vs {t_max_pct:.1f}% kinetic share): "
            f"lighten to {best_ps.walls}w/{best_ps.top_bottom_layers}tb/{best_ps.infill_fraction*100:.0f}% "
            f"to save {abs(delta_mass_g):.1f} g (SF {sf_best:.1f}x)."
        )
    else:
        cf_note = (
            f" Respects anisotropic e3={part.e3_ratio:.2f} (SF {sf_best:.1f}x)."
            if part.e3_ratio < 0.65
            else f" (SF {sf_best:.1f}x)."
        )
        rationale = (
            f"High-strain moving part ({u_max_pct:.1f}% strain energy): "
            f"use {best_ps.walls}w/{best_ps.top_bottom_layers}tb/{best_ps.infill_fraction*100:.0f}% "
            f"for {delta_stiff_pct:+.1f}% stiffness vs {delta_mass_g:+.1f} g.{cf_note}"
        )

    return best_ps, delta_mass_g, delta_stiff_pct, df_x, df_y, sf_best, rationale


def recommend_print_settings(
    spec: PrinterSpec,
    report: dict[str, Any],
    assembly: Any | None = None,
) -> dict[str, Any]:
    """Recommend per-part FDM walls, top/bottom layers, and gyroid infill from FEA results.

    Accepts ``report`` as a dict (``SimulationReport.to_dict()`` or partial dict with
    ``static_fea`` / ``modal_fea`` / ``sensitivity`` keys). Pure NumPy/Python, Pyodide-safe.
    """
    candidates, f_x_hz, f_y_hz = _collect_printed_parts(spec, report, assembly=assembly)

    parts_out: list[dict[str, Any]] = []
    rec_overrides: dict[str, dict[str, Any]] = {}
    total_delta_mass_g = 0.0
    total_df_x_hz = 0.0
    total_df_y_hz = 0.0
    changed_count = 0

    for part in candidates:
        best_ps, dm_g, dk_pct, df_x, df_y, sf_best, rationale = _optimize_single_part(
            part, f_x_hz, f_y_hz
        )
        cur_dict = _settings_to_dict(part.current_ps)
        rec_dict = _settings_to_dict(best_ps)
        changed = (
            rec_dict["walls"] != cur_dict["walls"]
            or rec_dict["top_bottom_layers"] != cur_dict["top_bottom_layers"]
            or abs(rec_dict["infill_pct"] - cur_dict["infill_pct"]) > 0.1
        )
        if changed:
            changed_count += 1
        rec_overrides[part.part_id] = {
            "walls": int(best_ps.walls),
            "top_bottom_layers": int(best_ps.top_bottom_layers),
            "infill_pct": round(float(best_ps.infill_fraction) * 100.0, 1),
        }
        total_delta_mass_g += dm_g
        total_df_x_hz += df_x
        total_df_y_hz += df_y

        u_pct = max(part.strain_energy_share_x, part.strain_energy_share_y) * 100.0
        t_pct = max(part.kinetic_energy_share_x, part.kinetic_energy_share_y) * 100.0 if part.is_moving else 0.0

        parts_out.append(
            {
                "part_id": part.part_id,
                "label": part.label,
                "zone": part.zone,
                "material_id": part.material_id,
                "material_name": part.material_name,
                "is_moving": bool(part.is_moving),
                "characteristic_thickness_mm": round(part.characteristic_thickness_m * 1e3, 2),
                "current": cur_dict,
                "recommended": rec_dict,
                "strain_energy_pct": round(u_pct, 2),
                "kinetic_energy_pct": round(t_pct, 2),
                "peak_stress_mpa": round(part.peak_stress_pa * 1e-6, 3),
                "safety_factor": round(sf_best, 2),
                "e3_ratio": round(part.e3_ratio, 3),
                "delta_mass_g": round(dm_g, 2),
                "delta_stiffness_pct": round(dk_pct, 2),
                "predicted_delta_freq_x_hz": round(df_x, 3),
                "predicted_delta_freq_y_hz": round(df_y, 3),
                "rationale": rationale,
            }
        )

    return {
        "enabled": True,
        "objective": "max_resonance_hz",
        "summary": {
            "printed_part_count": len(parts_out),
            "changed_part_count": changed_count,
            "total_delta_mass_g": round(total_delta_mass_g, 2),
            "predicted_delta_freq_x_hz": round(total_df_x_hz, 3),
            "predicted_delta_freq_y_hz": round(total_df_y_hz, 3),
        },
        "parts": parts_out,
        "recommended_overrides": rec_overrides,
    }


__all__ = ["recommend_print_settings"]

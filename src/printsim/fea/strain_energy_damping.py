"""Modal damping from strain-energy shares and measured component loss factors.

Modal strain energy (MSE) method: a mode's loss factor is the strain-energy-weighted mean of the
loss factors of the parts that deform in it,

    eta_mode = sum_e eta_e * U_e / sum_e U_e,        U_e = phi_e^T K_e phi_e,        zeta = eta / 2

Every ``eta_e`` here comes from a measurement recorded in PrintDB (``references/.../*damping*``,
``*loss-factor*``), never from a tuned number. Where PrintDB holds no measurement for a part
(bolted joints, panels, most filled polymers, steel), the part contributes **nothing** and its
strain-energy share is reported as uncovered. The result is therefore the damping *accounted for*
by measured sources, with a low/high range, not a prediction of the total: it sits alongside the
calibrated ``frame_damping_ratio`` and does not replace it.

Basis tiers reported per contributor:
  ``measured``      value used inside the conditions it was measured in
  ``extrapolated``  measured value used outside its tested frequency, temperature, size or section
  ``none``          no measurement in PrintDB; contributes zero

All solver math is SI. Element matrices are read from the shared ``GlobalSystem`` and never
modified. No optional or Pyodide-stripped dependency is imported (WASM-safe).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from printsim.fea.beam3d import beam_rotation_matrix, transformation_12x12

if TYPE_CHECKING:
    from printsim.fea.beam3d import GlobalSystem
    from printsim.geometry.builder import AssemblyModel

REF_ALUMINIUM = "references/materials_mechanics/aluminium-thermoelastic-zener-damping"
REF_POLYMER = "references/materials_mechanics/fdm-polymer-dma-loss-factor"
REF_CFRP = "references/materials_mechanics/cfrp-laminate-flexural-loss-factor"
REF_GUIDE = "references/dynamics/linear-ball-guide-damping-ratio"
REF_ELASTOMER = "references/dynamics/elastomer-loss-factor-frequency-temperature"
REF_JOINT = "references/dynamics/bolted-joint-microslip-damping"

BASIS_MEASURED = "measured"
BASIS_EXTRAPOLATED = "extrapolated"
BASIS_NONE = "none"

# Local 12-DOF beam ordering: (u, v, w, th_x, th_y, th_z) at each end.
_AXIAL_DOFS = (0, 6)
_TORSION_DOFS = (3, 9)
_BEND_XY_DOFS = (1, 5, 7, 11)  # v, th_z: bending about local z, strain gradient across width (local y)
_BEND_XZ_DOFS = (2, 4, 8, 10)  # w, th_y: bending about local y, strain gradient across height (local z)

_PANEL_BAYS = frozenset(
    {"left", "right", "rear", "top", "front", "bottom", "backbone", "top_brace", "front_brace", "frame_bracing"}
)


def _const(record_id: str, key: str, default: float) -> float:
    """PrintDB reference constant with the same value baked in as the offline/WASM fallback."""
    from printsim.schema.printdb_bridge import get_reference_constant

    return float(get_reference_constant(record_id, key, default))


@lru_cache(maxsize=1)
def damping_constants() -> dict[str, float]:
    """Measured loss-factor constants (dimensionless unless suffixed), sourced from PrintDB."""
    c = _const
    return {
        # Aluminium away from the thermoelastic peak (NASA TM-104626, Chapter 1; order of magnitude)
        "al_bending_floor": c(REF_ALUMINIUM, "al_alloy_transverse_loss_factor_floor_ratio", 3.0e-5),
        "al_axial_torsion_low": c(REF_ALUMINIUM, "al_alloy_longitudinal_torsional_loss_factor_min_ratio", 1.0e-4),
        "al_axial_torsion_high": c(REF_ALUMINIUM, "al_alloy_longitudinal_torsional_loss_factor_max_ratio", 1.0e-3),
        # FDM polymers, DMA at 1-3 Hz and 20-40 C (Struz et al. 2024; He, Ning & Khan 2023)
        "abs_low": c(REF_POLYMER, "abs_fdm_tan_delta_1hz_min_ratio", 0.0114),
        "abs_high": c(REF_POLYMER, "abs_fdm_tan_delta_3hz_20_40c_max_ratio", 0.065),
        "abs_plateau_c": c(REF_POLYMER, "abs_fdm_tan_delta_plateau_limit_c", 40.0),
        "pla": c(REF_POLYMER, "pla_fdm_tan_delta_3hz_20_40c_ratio", 0.03),
        "pla_plateau_c": c(REF_POLYMER, "pla_fdm_tan_delta_plateau_limit_c", 40.0),
        "petg": c(REF_POLYMER, "petg_fdm_tan_delta_3hz_20_40c_ratio", 0.02),
        "petg_plateau_c": c(REF_POLYMER, "petg_fdm_tan_delta_plateau_limit_c", 45.0),
        "asa": c(REF_POLYMER, "asa_fdm_tan_delta_3hz_20_40c_ratio", 0.03),
        "asa_plateau_c": c(REF_POLYMER, "asa_fdm_tan_delta_plateau_limit_c", 60.0),
        "pa_low": c(REF_POLYMER, "pa_fdm_tan_delta_3hz_20_40c_min_ratio", 0.05),
        "pa_high": c(REF_POLYMER, "pa_fdm_tan_delta_3hz_20_40c_max_ratio", 0.075),
        "pa_plateau_c": c(REF_POLYMER, "pa_fdm_tan_delta_plateau_limit_c", 40.0),
        # Unidirectional carbon/epoxy laminate beams in air (Crane & Gillespie, DTRC SME-89-59)
        "cfrp_low": c(REF_CFRP, "cfrp_ud_0deg_loss_factor_60p5hz_min_ratio", 0.00170),
        "cfrp_ud_high": c(REF_CFRP, "cfrp_ud_0deg_loss_factor_209hz_max_ratio", 0.00283),
        "cfrp_woven_high": c(REF_CFRP, "cfrp_ud_90deg_loss_factor_25hz_max_ratio", 0.0118),
        # Dry ball-guide carriage damping ratio (Imai & Noguchi 2021); loss factor = 2 * zeta
        "guide_zeta_low": c(REF_GUIDE, "ball_guide_dry_damping_ratio_min_ratio", 0.003),
        "guide_zeta_high": c(REF_GUIDE, "ball_guide_dry_damping_ratio_max_ratio", 0.0155),
        # Sorbothane Shore 00 50, Data Sheet 101, 5-50 Hz
        "sorbothane_50d_low": c(REF_ELASTOMER, "sorbothane_50d_tan_delta_5hz_ratio", 0.57),
        "sorbothane_50d_high": c(REF_ELASTOMER, "sorbothane_50d_tan_delta_50hz_ratio", 0.65),
    }


def zener_loss_factor(
    freq_hz: float,
    thickness_m: float,
    *,
    youngs_modulus_pa: float,
    thermal_expansion_1_k: float,
    density_kg_m3: float,
    specific_heat_j_kgk: float,
    thermal_conductivity_w_mk: float,
    temperature_c: float = 22.0,
) -> float:
    """Zener thermoelastic loss factor of a solid section bending across ``thickness_m``.

    ``eta = Delta * r / (1 + r^2)`` with ``r = f / f_Z``, relaxation strength
    ``Delta = alpha^2 E T / (rho c_p)`` and peak frequency ``f_Z = pi k / (2 rho c_p h^2)``
    (Granick & Stern, NASA TN D-2893 Eq. 3; Leidecker, NASA TM-104626 Appendix C).
    """
    if freq_hz <= 0.0 or thickness_m <= 0.0:
        return 0.0
    rho_cp = density_kg_m3 * specific_heat_j_kgk
    temp_k = temperature_c + 273.15
    strength = thermal_expansion_1_k**2 * youngs_modulus_pa * temp_k / rho_cp
    f_zener_hz = math.pi * thermal_conductivity_w_mk / (2.0 * rho_cp * thickness_m**2)
    ratio = freq_hz / f_zener_hz
    return float(strength * ratio / (1.0 + ratio * ratio))


@dataclass(frozen=True)
class DampingSource:
    """Where a part's loss factor comes from."""

    class_id: str
    label: str
    basis: str
    reference_id: str = ""
    note: str = ""


EtaFn = Callable[[float], "tuple[float, float]"]


@dataclass
class _EnergyPart:
    """One strain-energy part of an element with a single loss-factor source."""

    local_idx: np.ndarray | None  # indices into the (transformed) element vector; None = whole element
    k_sub: np.ndarray | None  # stiffness sub-block for ``local_idx``; None = whole element
    source: DampingSource
    eta_fn: EtaFn


@dataclass
class _ElementModel:
    dofs: np.ndarray
    ke: np.ndarray
    transform: np.ndarray | None  # global -> local element transform (beams); None otherwise
    parts: list[_EnergyPart]


def _fixed(low: float, high: float) -> EtaFn:
    lo, hi = float(low), float(high)
    return lambda _freq_hz: (lo, hi)


_NO_ETA: EtaFn = _fixed(0.0, 0.0)


def _none_source(class_id: str, label: str, note: str = "", reference_id: str = "") -> DampingSource:
    return DampingSource(class_id, label, BASIS_NONE, reference_id, note)


def _material_family(material: Any) -> str:
    mid = str(getattr(material, "id", "")).lower()
    if mid.startswith("carbon_fiber"):
        return "cfrp"
    if getattr(material, "is_slm_metal", False) or mid.startswith("slm_"):
        return "other"
    if "acm" in mid or "dibond" in mid:
        return "other"
    if "aluminum" in mid or "aluminium" in mid:
        return "aluminium"
    if getattr(material, "is_printed_polymer", False):
        return "printed_polymer"
    return "other"


def _polymer_source(material: Any, chamber_temp_c: float, k: dict[str, float]) -> tuple[DampingSource, EtaFn]:
    """Loss-factor source for an FDM-printed polymer, or an uncovered source when PrintDB has no DMA."""
    mid = str(getattr(material, "id", "")).lower()
    name = str(getattr(material, "name", mid))
    filled = any(tag in mid for tag in ("_cf", "_gf", "cf_", "gf_"))
    table = (
        ("abs", "abs_low", "abs_high", "abs_plateau_c"),
        ("asa", "asa", "asa", "asa_plateau_c"),
        ("petg", "petg", "petg", "petg_plateau_c"),
        ("pla", "pla", "pla", "pla_plateau_c"),
        ("pa", "pa_low", "pa_high", "pa_plateau_c"),
    )
    if not filled:
        for prefix, low_key, high_key, plateau_key in table:
            if mid.startswith(prefix + "_") or mid == prefix:
                note = "DMA at 1-3 Hz and 20-40 C, used at the mode frequency"
                if chamber_temp_c > k[plateau_key]:
                    note += f"; chamber {chamber_temp_c:.0f} C is above the {k[plateau_key]:.0f} C limit of the flat region"
                source = DampingSource(
                    f"printed_{prefix}", f"Printed {prefix.upper()} parts", BASIS_EXTRAPOLATED, REF_POLYMER, note
                )
                return source, _fixed(k[low_key], k[high_key])
    return (
        _none_source(
            f"printed_no_data_{mid}", f"{name} (no measured loss factor)", "no DMA of printed specimens in PrintDB", REF_POLYMER
        ),
        _NO_ETA,
    )


def _zener_eta_fn(material: Any, thickness_m: float, chamber_temp_c: float, floor: float) -> EtaFn:
    # The builder hands members effective materials (near-zero density for massless links, raised
    # density to carry rail mass). Thermoelastic loss needs the real alloy, so read the catalog entry.
    from printsim.schema.materials import MATERIAL_CATALOG

    material = MATERIAL_CATALOG.get(str(getattr(material, "id", "")), material)
    kwargs = dict(
        youngs_modulus_pa=float(material.youngs_modulus_pa),
        thermal_expansion_1_k=float(material.thermal_expansion_1_k),
        density_kg_m3=float(material.density_kg_m3),
        specific_heat_j_kgk=float(material.specific_heat_j_kgk),
        thermal_conductivity_w_mk=float(material.thermal_conductivity_w_mk),
        temperature_c=float(chamber_temp_c),
    )

    def eta(freq_hz: float) -> tuple[float, float]:
        val = max(floor, zener_loss_factor(freq_hz, thickness_m, **kwargs))
        return val, val

    return eta


def _member_model(
    member: Any, dofs: list[int], ke: np.ndarray, p0: np.ndarray, p1: np.ndarray, chamber_temp_c: float, k: dict[str, float]
) -> _ElementModel:
    r_mat, _length = beam_rotation_matrix(p0, p1)
    t_mat = transformation_12x12(r_mat)
    k_loc = t_mat @ ke @ t_mat.T
    groups = {
        "axial": np.array(_AXIAL_DOFS),
        "torsion": np.array(_TORSION_DOFS),
        "bend_xy": np.array(_BEND_XY_DOFS),
        "bend_xz": np.array(_BEND_XZ_DOFS),
    }
    family = _material_family(member.material)
    name = str(getattr(member.material, "name", member.material.id))
    sources: dict[str, tuple[DampingSource, EtaFn]] = {}

    if family == "aluminium":
        hollow = str(getattr(member.profile, "shape", "extrusion")) in ("extrusion", "tube", "rail")
        basis = BASIS_EXTRAPOLATED if hollow else BASIS_MEASURED
        note = "Zener thermoelastic model across the section depth"
        if hollow:
            note += "; validated on solid strips, not on hollow extrusion"
        bend_src = DampingSource("aluminium_bending", "Aluminium members, bending", basis, REF_ALUMINIUM, note)
        at_src = DampingSource(
            "aluminium_axial_torsion",
            "Aluminium members, axial and torsion",
            BASIS_EXTRAPOLATED,
            REF_ALUMINIUM,
            "order-of-magnitude range for aluminium alloys, conditions not stated in the source",
        )
        floor = k["al_bending_floor"]
        sources["bend_xy"] = (bend_src, _zener_eta_fn(member.material, float(member.profile.width_m), chamber_temp_c, floor))
        sources["bend_xz"] = (bend_src, _zener_eta_fn(member.material, float(member.profile.height_m), chamber_temp_c, floor))
        at_fn = _fixed(k["al_axial_torsion_low"], k["al_axial_torsion_high"])
        sources["axial"] = (at_src, at_fn)
        sources["torsion"] = (at_src, at_fn)
    elif family == "cfrp":
        mid = str(member.material.id).lower()
        woven = any(tag in mid for tag in ("twill", "plate", "45", "woven"))
        high = k["cfrp_woven_high"] if woven else k["cfrp_ud_high"]
        src = DampingSource(
            "cfrp_bending_axial",
            "Carbon fibre members, bending and axial",
            BASIS_EXTRAPOLATED,
            REF_CFRP,
            "flat laminate beams in air; layup of the tube is not known, so the range spans "
            + ("0 and 90 degree plies" if woven else "0 degree plies"),
        )
        fn = _fixed(k["cfrp_low"], high)
        for g in ("axial", "bend_xy", "bend_xz"):
            sources[g] = (src, fn)
        sources["torsion"] = (
            _none_source("cfrp_torsion", "Carbon fibre members, torsion", "no torsion damping data in PrintDB", REF_CFRP),
            _NO_ETA,
        )
    elif family == "printed_polymer":
        pair = _polymer_source(member.material, chamber_temp_c, k)
        for g in groups:
            sources[g] = pair
    else:
        pair = (
            _none_source(f"member_no_data_{member.material.id}", f"{name} members (no measured loss factor)"),
            _NO_ETA,
        )
        for g in groups:
            sources[g] = pair

    parts = [
        _EnergyPart(idx, np.ascontiguousarray(k_loc[np.ix_(idx, idx)]), sources[g][0], sources[g][1])
        for g, idx in groups.items()
    ]
    return _ElementModel(np.asarray(dofs, dtype=int), ke, t_mat, parts)


def _single(dofs: Any, ke: np.ndarray, source: DampingSource, eta_fn: EtaFn) -> _ElementModel:
    return _ElementModel(np.asarray(dofs, dtype=int), ke, None, [_EnergyPart(None, None, source, eta_fn)])


def _shell_source(shell: Any, chamber_temp_c: float, k: dict[str, float]) -> tuple[DampingSource, EtaFn]:
    family = _material_family(shell.material)
    name = str(getattr(shell.material, "name", shell.material.id))
    if family == "aluminium":
        zener = _zener_eta_fn(shell.material, float(shell.thickness_m), chamber_temp_c, k["al_bending_floor"])
        floor = k["al_bending_floor"]
        src = DampingSource(
            "aluminium_panel",
            "Aluminium panels",
            BASIS_EXTRAPOLATED,
            REF_ALUMINIUM,
            "low = non-bending floor, high = Zener value as if all panel strain were bending",
        )
        return src, (lambda freq_hz: (floor, zener(freq_hz)[1]))
    if family == "cfrp":
        src = DampingSource(
            "cfrp_panel", "Carbon fibre panels", BASIS_EXTRAPOLATED, REF_CFRP, "laminate beam data spanning 0 and 90 degree plies"
        )
        return src, _fixed(k["cfrp_low"], k["cfrp_woven_high"])
    return _none_source(f"panel_no_data_{shell.material.id}", f"{name} panels (no measured loss factor)"), _NO_ETA


def _spring_source(spring: Any, feet_type: str, k: dict[str, float]) -> tuple[DampingSource, EtaFn]:
    bay = str(spring.bay)
    sid = str(spring.id)
    if bay == "y_carriage" or "bearing" in sid:
        src = DampingSource(
            "linear_guide_contact",
            "Linear rail carriage contacts",
            BASIS_EXTRAPOLATED,
            REF_GUIDE,
            "dry size 25 ball guide and test rig; no grease and no miniature guide was measured",
        )
        return src, _fixed(2.0 * k["guide_zeta_low"], 2.0 * k["guide_zeta_high"])
    if bay == "feet":
        if "sorbothane" in feet_type.lower():
            src = DampingSource(
                "feet_sorbothane",
                "Sorbothane feet",
                BASIS_EXTRAPOLATED,
                REF_ELASTOMER,
                "Shore 00 50 at 5-50 Hz; temperature and strain not stated by the maker",
            )
            return src, _fixed(k["sorbothane_50d_low"], k["sorbothane_50d_high"])
        return (
            _none_source("feet_no_data", "Feet and mounts (no measured loss factor)", "no measured curve for this foot compound", REF_ELASTOMER),
            _NO_ETA,
        )
    if bay == "rigid_tie":
        return _none_source("rigid_tie", "Rigid ties"), _NO_ETA
    if bay.split("_")[0] in _PANEL_BAYS or bay in _PANEL_BAYS:
        return (
            _none_source("panel_fasteners", "Panel and brace fasteners (no per-joint data)", "bolted-joint loss per joint is not measured", REF_JOINT),
            _NO_ETA,
        )
    if bay in ("bed_mount", "bed_z_drive", "z_guide"):
        return _none_source("bed_supports", "Bed mounts, Z drive and Z guides (no measured loss factor)"), _NO_ETA
    return (
        _none_source("bolted_joints", "Bolted joints (no per-joint data)", "bolted-joint loss per joint is not measured", REF_JOINT),
        _NO_ETA,
    )


def _superelement_source(se: Any, chamber_temp_c: float, k: dict[str, float]) -> tuple[DampingSource, EtaFn]:
    from printsim.schema.materials import MATERIAL_CATALOG

    manifest = getattr(se, "manifest", None) or {}
    label = str(getattr(se, "part_group_label", "") or getattr(se, "id", "CAD part"))
    mat_id = str(manifest.get("reference_material_id") or "")
    material = MATERIAL_CATALOG.get(mat_id)
    if material is None or manifest.get("is_multi_material") or _material_family(material) != "printed_polymer":
        return (
            _none_source(f"cad_no_data_{getattr(se, 'part_group_id', 'part')}", f"{label} (no measured loss factor)", "multi-material or unmeasured material"),
            _NO_ETA,
        )
    source, eta_fn = _polymer_source(material, chamber_temp_c, k)
    if source.basis == BASIS_NONE:
        return source, eta_fn
    note = source.note + "; screws and joints inside the CAD part are counted at the polymer value"
    return DampingSource(source.class_id, source.label, source.basis, source.reference_id, note), eta_fn


def build_damping_element_models(
    assembly: "AssemblyModel", system: "GlobalSystem", chamber_temp_c: float | None = None
) -> list[_ElementModel]:
    """Classify every stiffness element of ``assembly`` once, for reuse across all modes."""
    k = damping_constants()
    if chamber_temp_c is None:
        chamber_temp_c = float(getattr(assembly.spec.frame, "chamber_temp_c", 25.0))
    feet_type = str(getattr(assembly.spec.frame, "feet_type", ""))
    models: list[_ElementModel] = []

    for member, (dofs, ke, _me, _length) in zip(assembly.members, system.member_blocks):
        i0 = dofs[0] // 6
        i1 = dofs[6] // 6
        models.append(
            _member_model(member, dofs, ke, assembly.nodes[i0].position_m, assembly.nodes[i1].position_m, chamber_temp_c, k)
        )
    for shell, (dofs, ke, _me) in zip(assembly.shell_elements, system.shell_blocks):
        models.append(_single(dofs, ke, *_shell_source(shell, chamber_temp_c, k)))
    for spring, (dofs, ke) in zip(assembly.fastener_springs, system.spring_blocks):
        models.append(_single(dofs, ke, *_spring_source(spring, feet_type, k)))
    for se, (dofs, ke, _me) in zip(getattr(assembly, "superelements", ()), system.superelement_blocks):
        models.append(_single(dofs, ke, *_superelement_source(se, chamber_temp_c, k)))
    return models


def mode_damping_budget(full_vec: np.ndarray, freq_hz: float, models: list[_ElementModel]) -> dict[str, Any]:
    """Strain-energy-weighted damping of one mode from measured loss factors.

    Returns the damping accounted for (low/high), the strain-energy share behind each basis tier,
    and the per-source contributors sorted by their high-side contribution.
    """
    classes: dict[str, dict[str, Any]] = {}
    u_total = 0.0

    def add(source: DampingSource, energy: float, eta_fn: EtaFn) -> None:
        if energy <= 0.0:
            return
        low, high = eta_fn(freq_hz)
        entry = classes.get(source.class_id)
        if entry is None:
            entry = classes[source.class_id] = {"source": source, "energy": 0.0, "low": 0.0, "high": 0.0}
        entry["energy"] += energy
        entry["low"] += low * energy
        entry["high"] += high * energy

    for model in models:
        u_e = full_vec[model.dofs]
        total = float(u_e @ model.ke @ u_e)
        if total <= 0.0:
            continue
        u_total += total
        if model.transform is None:
            part = model.parts[0]
            add(part.source, total, part.eta_fn)
            continue
        u_loc = model.transform @ u_e
        energies = [max(0.0, float(u_loc[p.local_idx] @ p.k_sub @ u_loc[p.local_idx])) for p in model.parts]
        e_sum = sum(energies)
        if e_sum <= 0.0:
            continue
        # The four beam blocks are uncoupled in the local frame, so e_sum == total up to round-off;
        # rescale so the parts always add up to the element energy exactly.
        scale = total / e_sum
        for part, energy in zip(model.parts, energies):
            add(part.source, energy * scale, part.eta_fn)

    if u_total <= 0.0:
        return {
            "accounted_damping_ratio_low": 0.0,
            "accounted_damping_ratio_high": 0.0,
            "accounted_loss_factor_low": 0.0,
            "accounted_loss_factor_high": 0.0,
            "measured_strain_share_pct": 0.0,
            "extrapolated_strain_share_pct": 0.0,
            "uncovered_strain_share_pct": 0.0,
            "contributors": [],
        }

    eta_low = sum(e["low"] for e in classes.values()) / u_total
    eta_high = sum(e["high"] for e in classes.values()) / u_total
    shares = {BASIS_MEASURED: 0.0, BASIS_EXTRAPOLATED: 0.0, BASIS_NONE: 0.0}
    contributors: list[dict[str, Any]] = []
    for entry in classes.values():
        source: DampingSource = entry["source"]
        energy = float(entry["energy"])
        share = energy / u_total
        shares[source.basis] += share
        if share < 1.0e-9:  # floating-point residue of a part that does not deform in this mode
            continue
        contributors.append(
            {
                "id": source.class_id,
                "label": source.label,
                "basis": source.basis,
                "strain_share_pct": round(100.0 * share, 2),
                "loss_factor_low": round(entry["low"] / energy, 6),
                "loss_factor_high": round(entry["high"] / energy, 6),
                "damping_ratio_low": round(0.5 * entry["low"] / u_total, 6),
                "damping_ratio_high": round(0.5 * entry["high"] / u_total, 6),
                "reference_id": source.reference_id,
                "note": source.note,
            }
        )
    contributors.sort(key=lambda row: (-row["damping_ratio_high"], -row["strain_share_pct"], row["id"]))
    return {
        "accounted_damping_ratio_low": round(0.5 * eta_low, 6),
        "accounted_damping_ratio_high": round(0.5 * eta_high, 6),
        "accounted_loss_factor_low": round(eta_low, 6),
        "accounted_loss_factor_high": round(eta_high, 6),
        "measured_strain_share_pct": round(100.0 * shares[BASIS_MEASURED], 2),
        "extrapolated_strain_share_pct": round(100.0 * shares[BASIS_EXTRAPOLATED], 2),
        "uncovered_strain_share_pct": round(100.0 * shares[BASIS_NONE], 2),
        "contributors": contributors,
    }


def summarize_against_calibrated(
    budget: dict[str, Any], *, mode_number: int, frequency_hz: float, calibrated_frame_damping_ratio: float
) -> dict[str, Any]:
    """Wrap one mode's budget with the calibrated frame damping it is compared against."""
    cal = max(float(calibrated_frame_damping_ratio), 1e-12)
    return {
        "method": "modal strain energy with PrintDB measured loss factors",
        "mode_number": int(mode_number),
        "frequency_hz": round(float(frequency_hz), 2),
        **budget,
        "calibrated_frame_damping_ratio": round(float(calibrated_frame_damping_ratio), 4),
        "accounted_share_of_calibrated_low_pct": round(100.0 * budget["accounted_damping_ratio_low"] / cal, 1),
        "accounted_share_of_calibrated_high_pct": round(100.0 * budget["accounted_damping_ratio_high"] / cal, 1),
        "note": (
            "Damping accounted for by measured loss factors only. Parts with no measurement in PrintDB "
            "contribute zero, so this is not a prediction of total damping; shaper results still use "
            "the calibrated frame damping ratio."
        ),
    }

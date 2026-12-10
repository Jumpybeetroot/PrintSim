"""Panel mechanics, MITC4 enclosure shells, Trident backbone, and top/front braces extracted from ``builder.py``."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from printsim.schema import (
    FRONT_BRACE_CATALOG,
    TOP_BRACE_CATALOG,
    MaterialSpec,
    PrinterSpec,
    ProfileSpec,
    get_material,
    get_profile,
)

if TYPE_CHECKING:
    from printsim.geometry.builder import (
        FastenerSpring,
        ShellPanelElement,
        StructuralMember,
        StructuralNode,
    )


def panel_bolt_clamp_factors(
    pmat: MaterialSpec,
    chamber_temp_c: float = 25.0,
) -> tuple[float, float]:
    """Return ``(preload_eff, shear_eff)`` for an M5 bolted panel-to-extrusion interface.

    - ``preload_eff``: sustained axial clamping efficiency (governs out-of-plane VDI 2230 flange
      rotation and spacer contact): 1.0 for solid metal-on-metal friction lock (3-5 N·m M5 torque),
      0.80 for rigid thermoset CF plates, 0.20 * core_ret(T) for unpotted ACM / Dibond (soft LDPE
      core crushes above ~0.6 N·m and relaxes preload in heated chambers), and 0.22 * E_ret(T) for
      thermoplastic sheets (PMMA / PC torqued lightly to avoid crazing and thermal buckling).
    - ``shear_eff``: effective in-plane Huth shear transfer factor combining preload loss with
      clearance-hole micro-slip and unpotted sandwich skin-to-skin core shear lag (1.0 for
      slip-critical solid metal, 0.80 for CF, 0.028 * core_ret(T) for unpotted ACM, and
      0.044 * E_ret(T) for PMMA/PC in oversized thermal-expansion clearance holes).
    """
    sec = pmat.sandwich
    if sec is not None:
        core_ret = sec.core_modulus_retention_at_temp(chamber_temp_c)
        preload_eff = 0.20 * core_ret
        shear_eff = preload_eff * 0.14
        return preload_eff, shear_eff
    if pmat.youngs_modulus_pa < 10.0e9:
        mod_ret = pmat.modulus_retention_at_temp(chamber_temp_c)
        preload_eff = 0.22 * mod_ret
        shear_eff = preload_eff * 0.20
        return preload_eff, shear_eff
    if pmat.id == "carbon_fiber_plate":
        mod_ret = pmat.modulus_retention_at_temp(chamber_temp_c)
        eff = 0.80 * mod_ret
        return eff, eff
    return 1.0, 1.0


def panel_mechanical_properties(
    pmat: MaterialSpec,
    thickness_m: float,
    bay_w_m: float,
    bay_h_m: float,
    mounting: str,
    bolted_to_gantry: bool = False,
    chamber_temp_c: float = 25.0,
) -> dict[str, float]:
    """Compute panel shear, flexural, Timoshenko buckling, Huth joint, and areal mass properties (SI).

    - Sandwich sheets (``pmat.sandwich`` set, e.g. ACM / Dibond: 0.3 mm Al skins on an LDPE
      core, 3A Composites DIBOND data sheet) take in-plane shear, plate rigidity, Allen core
      shear ``S = G_c(T) d^2 / t_c`` and areal mass from ``SandwichPanelSection`` at the actual
      sheet thickness, with a Timoshenko core-shear knockdown on flexural rigidity.
    - Homogeneous solid sheets use isotropic thin-plate theory with temperature-dependent
      ``E(T)`` / ``G(T)`` (``D = E(T) t^3 / (12 (1-nu^2))``).
    - Applies Timoshenko shear-buckling / oil-canning knockdown ``psi_buckle in [0.22, 1.0]``.
    - Models perimeter bolted fastener shear stiffness via the Huth-Schwarmann (1986) single-shear
      bolted joint formula (M5 fasteners on ~85 mm pitch into 2020/3030 T-slot flange) with
      material-specific bearing thickness, preload clamping efficiency, and clearance-hole /
      core-shear-lag knockdown via :func:`panel_bolt_clamp_factors`.
    """
    t = max(float(thickness_m), 1e-4)
    sec = pmat.sandwich
    is_acm = sec is not None
    is_polymer = pmat.youngs_modulus_pa < 10.0e9
    is_composite = pmat.id == "carbon_fiber_plate"

    b_min = max(min(float(bay_w_m), float(bay_h_m)), 0.04)
    b_max = max(max(float(bay_w_m), float(bay_h_m)), b_min)

    if sec is not None:
        gt_0 = sec.in_plane_shear_stiffness_n_m(t)
        d_bend = sec.bending_rigidity_nm(t)
        s_core = (
            sec.transverse_shear_stiffness_n_m(t, chamber_temp_c)
            if sec.core_thickness_m(t) > 1e-6
            else 1e12
        )
        # Sandwich Timoshenko flexural rigidity including soft core shear deformation
        flexural_d = 1.0 / (
            1.0 / max(d_bend, 1e-9) + ((math.pi / b_min) ** 2) / max(s_core, 1e-9)
        )
        areal_mass = sec.areal_mass_kg_m2(t)
        # Unpotted sandwich bolts bear primarily on the single thin skin against the extrusion
        t_bear = sec.skin_t_m(t)
        e_bear = sec.skin_modulus_pa
    else:
        e_eff = pmat.effective_modulus_pa(chamber_temp_c)
        g_eff = pmat.effective_shear_modulus_at_temp_pa(chamber_temp_c)
        gt_0 = g_eff * t
        flexural_d = (e_eff * (t**3)) / (12.0 * (1.0 - pmat.poisson_ratio**2))
        areal_mass = pmat.density_kg_m3 * t
        t_bear = t
        e_bear = e_eff

    k_s = 5.34 + 4.0 * ((b_min / b_max) ** 2)
    n_xy_cr = k_s * (math.pi**2) * flexural_d / (b_min**2)
    # Thin-plate initial-imperfection & oil-canning knockdown (~18 kN/m transition: preserves
    # thin 1.5-2 mm sheet oil-canning without heavily penalizing rigid 3-5 mm Al plates)
    n_xy_ref = 18_000.0
    psi_buckle = 0.22 + 0.78 * (n_xy_cr / (n_xy_cr + n_xy_ref))

    h_eff = max(float(bay_h_m), 0.04)
    w_eff = max(float(bay_w_m), 0.04)
    k_sheet = psi_buckle * gt_0 * (w_eff / h_eff)

    if mounting == "clip_enclosure":
        # Perimeter twist-clips + closed-cell EPDM foam gasket shear coupling (replaces uncoupled soft spring)
        k_mount = 220_000.0
        eta_comp = 0.0
    elif mounting == "bolted_structural":
        # Huth-Schwarmann (1986) single-shear M5 bolted fastener flexibility
        d_bolt = 0.005
        e_bolt = 200.0e9
        t_ext = 0.0022  # 2020/3030 aluminum extrusion T-slot flange thickness
        e_ext = 69.0e9
        a_huth = 2.0 / 3.0
        b_huth = 3.0 if (not is_acm and not is_polymer and not is_composite) else 4.2
        # Clamp Huth bolt-bending lever thickness to ~1.5*t_ext so thick clamped plates (>= 4 mm Al)
        # saturate monotonically at the extrusion T-slot flange stiffness instead of rolling over.
        t_lever = min(t_bear, 1.5 * t_ext)
        c_bolt = (
            (((t_lever + t_ext) / (2.0 * d_bolt)) ** a_huth)
            * b_huth
            * (
                1.0 / (t_bear * e_bear)
                + 1.0 / (t_ext * e_ext)
                + 1.0 / (2.0 * t_bear * e_bolt)
                + 1.0 / (2.0 * t_ext * e_bolt)
            )
        )
        k_bolt = 1.0 / max(c_bolt, 1e-12)

        # Clamping preload & in-plane clearance-hole / core-shear-lag transfer efficiency
        preload_eff, shear_eff = panel_bolt_clamp_factors(pmat, chamber_temp_c)

        # M5 bolts at ~85 mm pitch along loaded edge; top & bottom rows act in series (N_edge / 2)
        n_edge = max(3.0, round(w_eff / 0.085) + 1.0)
        n_eff = (n_edge * 0.5) * (1.35 if bolted_to_gantry else 1.0)
        k_mount = n_eff * k_bolt * shear_eff
        eta_comp = 0.55 * preload_eff * psi_buckle
    else:
        k_mount = 0.0
        eta_comp = 0.0

    if k_mount <= 0.0:
        k_panel_eff = 0.0
        gt_eff = 0.0
        eta_mount = 0.0
    else:
        k_panel_eff = (k_sheet * k_mount) / max(k_sheet + k_mount, 1e-9)
        gt_eff = k_panel_eff * (h_eff / w_eff)
        eta_mount = k_panel_eff / max(k_sheet, 1e-9)

    return {
        "gt_0_n_m": gt_0,
        "gt_eff_n_m": gt_eff,
        "k_sheet_n_m": k_sheet,
        "k_mount_n_m": k_mount,
        "k_panel_eff_n_m": k_panel_eff,
        "flexural_d_nm": flexural_d,
        "psi_buckle": psi_buckle,
        "eta_mount": eta_mount,
        "eta_comp": eta_comp,
        "t_bear_m": t_bear,
        "e_bear_pa": e_bear,
        "areal_mass_kg_m2": areal_mass,
    }


def bolted_flange_rot_stiffness_per_m(
    flexural_d_nm: float,
    panel_t_m: float,
    frame_width_m: float,
    clamp_eff: float,
    bolt_pitch_m: float = 0.085,
) -> float:
    """Compute semi-rigid bolted extrusion-flange edge rotational stiffness (N*m / (rad * m)).

    Models a structural panel bolted along a single-row T-slot extrusion centerline (M5 bolts at
    ``bolt_pitch_m`` pitch on face width ``frame_width_m``) as two physical compliances in series:

    1. **VDI 2230 bolt + T-slot lip prying stiffness**: M5 steel bolt + 2.2 mm Al 6063 T-slot lip
       normal stiffness (``k_n_bolt ≈ 35 MN/m`` per bolt) acting at effective flange fulcrum lever
       arm ``e_eff = 0.35 * frame_width_m`` from the T-slot centerline.
    2. **Discrete-bolt VDI 2230 pressure-cone plate-edge stiffness**: along a single-row bolted
       edge at pitch ``p``, only the VDI 2230 clamped pressure cone ``d_cone = d_w + t`` (M5 DIN 125
       washer ``d_w = 10 mm``) actively resists edge lift-off (duty fraction ``alpha = d_cone / p``),
       yielding ``k_rot_plate = rot_eff * alpha * (1.5 * D / p)``.

    Rotational clamping requires both axial bolt preload and non-crushing face contact, so soft
    polymer thermal-clearance holes (``clamp_eff = 0.30``) and unpotted ACM soft LDPE cores
    (``clamp_eff = 0.22``) scale as ``clamp_eff**2``, whereas solid metal-on-metal bolted plates
    (``clamp_eff = 1.0``) achieve realistic semi-rigid clamping (naturally bounded in the global
    3D FEM by the extrusion beam's own finite Saint-Venant torsional stiffness ``G * J``).
    """
    rot_eff = max(float(clamp_eff), 0.0) ** 2
    if rot_eff <= 1e-6:
        return 0.2
    pitch = max(float(bolt_pitch_m), 0.025)
    d_cone = 0.010 + max(float(panel_t_m), 0.0)  # M5 DIN 125 washer OD + VDI 2230 cone spread
    cone_frac = min(1.0, d_cone / pitch)
    e_eff = 0.35 * max(float(frame_width_m), 0.015)
    k_n_bolt = 3.5e7  # N/m per M5 bolt + 2020/3030 T-slot lip in series
    k_rot_bolt = rot_eff * (k_n_bolt / pitch) * (e_eff * e_eff)
    k_rot_plate = rot_eff * cone_frac * (1.5 * max(float(flexural_d_nm), 1e-6) / pitch)
    return 1.0 / (1.0 / max(k_rot_bolt, 1e-6) + 1.0 / max(k_rot_plate, 1e-6))


def _panel_shear_params(spec: PrinterSpec) -> tuple[bool, str, MaterialSpec, float]:
    """Return (active, mounting, panel_material, thickness_m)."""
    pmat = get_material(spec.frame.panel_material)
    mounting = spec.frame.panel_mounting
    thickness_m = spec.frame.panel_thickness_mm * 1e-3
    if not spec.frame.has_any_active_panel:
        return False, "none", pmat, thickness_m
    if mounting == "none" and spec.frame.has_any_bolted_panel:
        mounting = "bolted_structural"
    return True, mounting, pmat, thickness_m


def _make_panel_virtual_material(pmat: MaterialSpec) -> MaterialSpec:
    """Create a virtually massless, zero-cost stiffness copy for equivalent shear struts."""
    return pmat.model_copy(update={"density_kg_m3": 1e-3, "cost_per_kg_usd": 0.0})


def _add_shear_panel_bay(
    members: list[StructuralMember],
    node_map: dict[str, StructuralNode],
    bay: str,
    bl_id: str,
    br_id: str,
    tl_id: str,
    tr_id: str,
    pmat: MaterialSpec,
    thickness_m: float,
    mounting: str,
    bolted_to_gantry: bool = False,
    wall_height_m: float | None = None,
    chamber_temp_c: float = 25.0,
) -> tuple[float, float, dict[str, float]]:
    """Model a rectangular shear panel via massless equivalent X-pair diagonal truss struts.

    Uses ``A_eq = (gt_eff * L_d^3) / (2 * E * b * h)`` with a virtually massless material
    copy (0.000 kg phantom mass) and lumps the exact physical panel mass
    ``b * h * areal_mass_kg_m2`` onto the corner nodes (0.35 bottom / 0.15 top on
    vertical walls matching Rayleigh base-anchored modal mass, 0.25 each on top lid).
    """
    from printsim.geometry import builder as _b

    b = float(np.linalg.norm(node_map[br_id].position_m - node_map[bl_id].position_m))
    h = float(np.linalg.norm(node_map[tl_id].position_m - node_map[bl_id].position_m))
    if b <= 1e-6 or h <= 1e-6:
        props = panel_mechanical_properties(
            pmat,
            thickness_m,
            max(b, 0.04),
            max(h, 0.04),
            mounting,
            bolted_to_gantry=bolted_to_gantry,
            chamber_temp_c=chamber_temp_c,
        )
        return 0.0, 0.0, props

    prop_h = wall_height_m if (wall_height_m is not None and wall_height_m > h) else h
    props = panel_mechanical_properties(
        pmat,
        thickness_m,
        b,
        prop_h,
        mounting,
        bolted_to_gantry=bolted_to_gantry,
        chamber_temp_c=chamber_temp_c,
    )
    virtual_mat = _make_panel_virtual_material(pmat)
    diag_len = math.hypot(b, h)
    a_eq = max(
        (props["gt_eff_n_m"] * (diag_len**3)) / (2.0 * virtual_mat.youngs_modulus_pa * b * h),
        1e-10,
    )

    prof = ProfileSpec.model_construct(
        id=f"panel_shear_{bay}",
        name=f"Equivalent Shear Panel ({bay}, {thickness_m * 1e3:.1f}mm {pmat.id})",
        shape="plate",
        width_m=max(thickness_m, 0.002),
        height_m=max(thickness_m, 0.004),
        area_m2=a_eq,
        iy_m4=1e-11,
        iz_m4=1e-11,
        j_m4=1e-11,
    )
    members.append(
        _b.StructuralMember(
            id=f"panel_shear_{bay}_1",
            start_id=bl_id,
            end_id=tr_id,
            profile=prof,
            material=virtual_mat,
            role="brace",
            is_truss=True,
        )
    )
    members.append(
        _b.StructuralMember(
            id=f"panel_shear_{bay}_2",
            start_id=br_id,
            end_id=tl_id,
            profile=prof,
            material=virtual_mat,
            role="brace",
            is_truss=True,
        )
    )

    actual_panel_mass = b * h * props["areal_mass_kg_m2"]
    if bay == "top":
        for nid in (bl_id, br_id, tl_id, tr_id):
            node_map[nid].lumped_mass_kg += 0.25 * actual_panel_mass
    else:
        for nid in (bl_id, br_id):
            node_map[nid].lumped_mass_kg += 0.35 * actual_panel_mass
        for nid in (tl_id, tr_id):
            node_map[nid].lumped_mass_kg += 0.15 * actual_panel_mass

    return a_eq, actual_panel_mass, props


def _split_member_at_node(
    members: list[StructuralMember],
    member_idx: int,
    split_node_id: str,
    frac: float,
) -> None:
    """Split ``members[member_idx]`` into two collinear segments at ``split_node_id``."""
    from printsim.geometry import builder as _b

    orig = members[member_idx]
    f_clamped = max(1e-4, min(1.0 - 1e-4, float(frac)))
    seg_a = _b.StructuralMember(
        id=orig.id,
        start_id=orig.start_id,
        end_id=split_node_id,
        profile=orig.profile,
        material=orig.material,
        role=orig.role,
        is_truss=orig.is_truss,
        fill_mass_kg=orig.fill_mass_kg * f_clamped,
        rail_mass_kg=orig.rail_mass_kg * f_clamped,
        backer_mass_kg=orig.backer_mass_kg * f_clamped,
        backer_material_id=orig.backer_material_id,
        insert_mass_kg=orig.insert_mass_kg * f_clamped,
    )
    suffix = 1
    existing_ids = {m.id for m in members}
    seg_b_id = f"{orig.id}__s{suffix}"
    while seg_b_id in existing_ids:
        suffix += 1
        seg_b_id = f"{orig.id}__s{suffix}"
    seg_b = _b.StructuralMember(
        id=seg_b_id,
        start_id=split_node_id,
        end_id=orig.end_id,
        profile=orig.profile,
        material=orig.material,
        role=orig.role,
        is_truss=orig.is_truss,
        fill_mass_kg=orig.fill_mass_kg * (1.0 - f_clamped),
        rail_mass_kg=orig.rail_mass_kg * (1.0 - f_clamped),
        backer_mass_kg=orig.backer_mass_kg * (1.0 - f_clamped),
        backer_material_id=orig.backer_material_id,
        insert_mass_kg=orig.insert_mass_kg * (1.0 - f_clamped),
    )
    members[member_idx] = seg_a
    members.insert(member_idx + 1, seg_b)


def _find_or_split_frame_node(
    nodes: list[StructuralNode],
    nmap: dict[str, StructuralNode],
    members: list[StructuralMember],
    p_target: np.ndarray,
    snap_tol_m: float = 5e-4,
    allow_gantry: bool = True,
    allow_rear_z: bool = False,
) -> str:
    """Locate an existing structural frame/rail node near ``p_target`` or split the spanning beam."""
    from printsim.geometry import builder as _b

    excluded_roles = {"panel", "backbone", "toolhead", "cog", "nozzle", "bed"}
    excluded_ids = {
        "y_car_l",
        "y_car_r",
        "x_beam_l",
        "x_beam_r",
        "pulley_fl",
        "pulley_fr",
        "pulley_rl",
        "pulley_rr",
        "z_joint_mid_fl",
        "z_joint_mid_fr",
        "z_joint_mid_rl",
        "z_joint_mid_rr",
    }
    if not allow_gantry:
        excluded_roles.add("gantry")
    best_id: str | None = None
    best_dist = snap_tol_m
    for n in nodes:
        if n.role in excluded_roles or n.id in excluded_ids:
            continue
        if n.id == "z_col_bed_r" and not allow_rear_z:
            continue
        dist = float(np.linalg.norm(n.position_m - p_target))
        if dist < best_dist:
            best_dist = dist
            best_id = n.id
    if best_id is not None:
        return best_id

    min_seg_m = max(snap_tol_m, 4e-3)
    for idx, m in enumerate(members):
        is_allowed_rear_z = allow_rear_z and m.id.startswith("bed_rear_z_")
        if m.role not in ("frame", "rail", "tower") and not is_allowed_rear_z:
            continue
        p0 = nmap[m.start_id].position_m
        p1 = nmap[m.end_id].position_m
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 1e-6:
            continue
        u = vec / length
        proj = float(np.dot(p_target - p0, u))
        if -snap_tol_m <= proj <= length + snap_tol_m:
            perp = float(np.linalg.norm((p_target - p0) - proj * u))
            if perp < snap_tol_m:
                # Reuse an existing endpoint node if splitting would create a <4 mm sliver beam
                # (which spikes K_ff condition number when gantry/bed nodes land near panel splits).
                if proj <= min_seg_m:
                    cand = nmap[m.start_id]
                    if cand.role not in excluded_roles and cand.id not in excluded_ids and (allow_rear_z or cand.id != "z_col_bed_r"):
                        return m.start_id
                if proj >= length - min_seg_m:
                    cand = nmap[m.end_id]
                    if cand.role not in excluded_roles and cand.id not in excluded_ids and (allow_rear_z or cand.id != "z_col_bed_r"):
                        return m.end_id
                if snap_tol_m < proj < length - snap_tol_m:
                    split_id = f"fsplit_{len(nodes)}"
                    while split_id in nmap:
                        split_id = f"fsplit_{len(nodes)}_{idx}"
                    node = _b.StructuralNode(
                        id=split_id,
                        position_m=(p0 + proj * u).copy(),
                        role="frame",
                    )
                    nodes.append(node)
                    nmap[split_id] = node
                    _split_member_at_node(members, idx, split_id, proj / length)
                    return split_id

    # Fallback: closest frame/rail node
    non_panel = [
        n
        for n in nodes
        if n.role not in excluded_roles
        and n.id not in excluded_ids
        and (allow_rear_z or n.id != "z_col_bed_r")
    ]
    return min(non_panel, key=lambda n: float(np.linalg.norm(n.position_m - p_target))).id


def _add_corexy_shell_panels(
    spec: PrinterSpec,
    nodes: list[StructuralNode],
    nmap: dict[str, StructuralNode],
    members: list[StructuralMember],
    pmat: MaterialSpec,
    panel_t_m: float,
    mounting: str,
    bolted_to_gantry: bool,
    panel_mesh_n: int,
) -> tuple[
    list[ShellPanelElement],
    list[FastenerSpring],
    float,
    dict[str, float] | None,
    dict[str, Any] | None,
]:
    """Generate MITC4 shell grids + Huth CBUSH fastener springs for CoreXY enclosure bays."""
    from printsim.geometry import builder as _b

    h = float(np.linalg.norm(nmap["t_fl"].position_m - nmap["b_fl"].position_m))
    frame_prof = get_profile(spec.frame.profile)
    spacer_mode = spec.frame.effective_panel_spacer_mode
    spacer_mat = get_material(spec.frame.panel_spacer_material) if spacer_mode != "none" else None
    total_spacer_mass_kg = 0.0
    rep_spacer_res: dict[str, Any] | None = None

    chamber_temp_c = float(spec.frame.chamber_temp_c)

    def _panel_material_terms(
        mat: MaterialSpec,
        t_m: float,
    ) -> tuple[float, float | None, float | None, MaterialSpec, float, float | None]:
        """Return (e_mem_base, d_bend_base, g_trans_base, shell_material, preload_eff, surface_e) for one sheet."""
        preload_eff, _ = panel_bolt_clamp_factors(mat, chamber_temp_c)
        sec = mat.sandwich
        if sec is not None:
            return (
                sec.membrane_stiffness_n_m(t_m),
                sec.bending_rigidity_nm(t_m),
                max(sec.transverse_shear_stiffness_n_m(t_m, chamber_temp_c), 1e3),
                mat.model_copy(
                    update={
                        "poisson_ratio": sec.skin_poisson_ratio,
                        "yield_strength_pa": sec.skin_yield_strength_pa,
                    }
                ),
                preload_eff,
                # Stresses are recovered in the skins (the core carries no in-plane stress)
                sec.skin_modulus_pa,
            )
        e_eff = mat.effective_modulus_pa(chamber_temp_c)
        if abs(e_eff - mat.youngs_modulus_pa) > 1e-3 * mat.youngs_modulus_pa:
            g_eff = mat.effective_shear_modulus_at_temp_pa(chamber_temp_c)
            shell_mat = mat.model_copy(
                update={
                    "youngs_modulus_pa": e_eff,
                    "shear_modulus_pa": g_eff,
                }
            )
        else:
            shell_mat = mat
        return e_eff * t_m, None, None, shell_mat, preload_eff, None

    mat_terms_cache: dict[
        tuple[str, float], tuple[float, float | None, float | None, MaterialSpec, float, float | None]
    ] = {}

    bay_list: list[tuple[str, str, str, str, str, tuple[float, float, float], float | None]] = []
    for wall, b0, b1, g0, g1, t0, t1, n_tup in (
        ("rear", "b_rl", "b_rr", "g_rl", "g_rr", "t_rl", "t_rr", (0.0, 1.0, 0.0)),
        ("left", "b_fl", "b_rl", "g_fl", "g_rl", "t_fl", "t_rl", (-1.0, 0.0, 0.0)),
        ("right", "b_fr", "b_rr", "g_fr", "g_rr", "t_fr", "t_rr", (1.0, 0.0, 0.0)),
    ):
        if bolted_to_gantry and spec.frame.effective_panel_mounting(wall) == "bolted_structural":
            bay_list.append((f"{wall}_low", b0, b1, g0, g1, n_tup, h))
            bay_list.append((f"{wall}_top", g0, g1, t0, t1, n_tup, h))
        else:
            bay_list.append((wall, b0, b1, t0, t1, n_tup, None))
    if spec.frame.top_panel:
        bay_list.append(("top", "t_fl", "t_fr", "t_rl", "t_rr", (0.0, 0.0, 1.0), None))
    bays = tuple(bay_list)

    mesh_n = max(2, int(panel_mesh_n))

    shell_elements: list[_b.ShellPanelElement] = []
    fastener_springs: list[_b.FastenerSpring] = []
    total_panel_mass_kg = 0.0
    rep_panel_props: dict[str, float] | None = None
    # Share shell nodes across *_low / *_top seam so bolted-to-gantry side & rear walls
    # behave as continuous one-piece sheets (preserving C1 out-of-plane bending continuity).
    seam_nodes: dict[tuple[str, int], str] = {}
    seam_springs: dict[tuple[str, int], _b.FastenerSpring] = {}
    # Active bay perimeter edges for continuous_strip composite flange stiffening (applied post-split)
    strip_bay_edges: list[tuple[tuple[np.ndarray, np.ndarray], np.ndarray, float, float]] = []

    for bay, bl_id, br_id, tl_id, tr_id, n_tup, wall_h in bays:
        p00 = nmap[bl_id].position_m
        p10 = nmap[br_id].position_m
        p01 = nmap[tl_id].position_m
        p11 = nmap[tr_id].position_m
        bw = float(np.linalg.norm(p10 - p00))
        bh = float(np.linalg.norm(p01 - p00))
        if bw <= 1e-6 or bh <= 1e-6:
            continue

        is_split_wall = wall_h is not None
        bay_mounting = spec.frame.effective_panel_mounting(bay)
        if bay_mounting == "none":
            continue
        bay_mat_id, bay_thick_mm = spec.frame.effective_panel_spec(bay)
        bay_pmat = get_material(bay_mat_id)
        bay_t_m = bay_thick_mm * 1e-3
        bay_d_c = 0.5 * frame_prof.width_m + 0.5 * bay_t_m
        terms_key = (bay_pmat.id, round(bay_t_m, 6))
        if terms_key not in mat_terms_cache:
            mat_terms_cache[terms_key] = _panel_material_terms(bay_pmat, bay_t_m)
        e_mem_base, d_bend_base, g_trans_base, panel_mat_shell, clamp_eff, surface_e = mat_terms_cache[
            terms_key
        ]
        wall_base = bay[:-4] if bay.endswith("_low") or bay.endswith("_top") else ""
        is_low_wall = bay.endswith("_low")
        is_top_wall = bay.endswith("_top")
        prop_h = wall_h if (wall_h is not None and wall_h > bh) else bh
        props = panel_mechanical_properties(
            bay_pmat,
            bay_t_m,
            bw,
            prop_h,
            bay_mounting,
            bolted_to_gantry=is_split_wall,
            chamber_temp_c=chamber_temp_c,
        )
        total_panel_mass_kg += bw * bh * props["areal_mass_kg_m2"]
        if rep_panel_props is None and bay in ("rear_low", "rear"):
            rep_panel_props = props

        e_mem_eff = e_mem_base * props["psi_buckle"]
        t_eff_m = 0.0
        spacer_mass_per_m_kg = 0.0
        # Loss-factor routing:
        # - clip_enclosure leaves loss_factor_override=None -> modal_damping classifies as
        #   "panel_fastener" (closed-cell EPDM foam tape + ABS twist-clips, eta = 0.30).
        # - bolted_structural flush (spacer_mode="none") leaves loss_factor_override=None ->
        #   modal_damping classifies as "panel_bolted_flush" (preloaded M5 flange microslip, eta = 0.13).
        # - bolted_structural with spacers/gaskets carries sp_mech["loss_factor_override"]
        #   (series-blended rigid spacer/interface < 0.22, or viscoelastic soft gasket 0.22-0.34).
        loss_factor_override: float | None = None
        if bay_mounting == "clip_enclosure":
            from printsim.fea.shell_mitc4 import clip_gasket_stiffness_per_m

            gasket = clip_gasket_stiffness_per_m(
                frame_width_m=frame_prof.width_m,
                chamber_temp_c=float(spec.frame.chamber_temp_c),
            )
            k_shear_per_m = gasket["k_shear_per_m"]
            k_normal_per_m = gasket["k_normal_per_m"]
            k_rot_per_m = gasket["k_rot_per_m"]
        else:
            n_edge_w = max(3.0, round(bw / 0.085) + 1.0)
            gantry_mult = 1.35 if is_split_wall else 1.0
            k_mount_edge = n_edge_w * (props["k_mount_n_m"] / (0.5 * n_edge_w * gantry_mult))
            k_shear_per_m = k_mount_edge / max(bw, 0.04)
            # Series cap by M5 bolt + 2020/3030 T-slot lip axial stiffness (35 MN/m per bolt / 85 mm pitch)
            k_n_bolt_lip_per_m = 3.5e7 / 0.085
            k_normal_per_m = 1.0 / (1.0 / max(1.0e6, 2.0 * k_shear_per_m) + 1.0 / k_n_bolt_lip_per_m)
            k_rot_per_m = bolted_flange_rot_stiffness_per_m(
                flexural_d_nm=props["flexural_d_nm"],
                panel_t_m=bay_t_m,
                frame_width_m=frame_prof.width_m,
                clamp_eff=clamp_eff,
            )
            if spacer_mode != "none" and spacer_mat is not None:
                from printsim.fea.shell_mitc4 import bolted_panel_spacer_mechanics

                sp_mech = bolted_panel_spacer_mechanics(
                    spacer_mode=spacer_mode,
                    spacer_mat=spacer_mat,
                    spacer_thickness_m=float(spec.frame.panel_spacer_thickness_mm) * 1e-3,
                    gasket_compression=float(spec.frame.panel_gasket_compression),
                    frame_width_m=frame_prof.width_m,
                    panel_t_m=bay_t_m,
                    panel_flexural_d_nm=props["flexural_d_nm"],
                    panel_clamp_eff=clamp_eff,
                    k_shear_flush_per_m=k_shear_per_m,
                    k_normal_flush_per_m=k_normal_per_m,
                    k_rot_flush_per_m=k_rot_per_m,
                    chamber_temp_c=float(spec.frame.chamber_temp_c),
                )
                k_shear_per_m = float(sp_mech["k_shear_per_m"])
                k_normal_per_m = float(sp_mech["k_normal_per_m"])
                k_rot_per_m = float(sp_mech["k_rot_per_m"])
                t_eff_m = float(sp_mech["t_eff_m"])
                spacer_mass_per_m_kg = float(sp_mech["mass_per_m_kg"])
                loss_factor_override = (
                    float(sp_mech["loss_factor_override"])
                    if sp_mech["loss_factor_override"] is not None
                    else None
                )
                bay_d_c = 0.5 * frame_prof.width_m + t_eff_m + 0.5 * bay_t_m
                if rep_spacer_res is None:
                    rep_spacer_res = sp_mech

        has_rear_z_col = (
            bay_mounting != "clip_enclosure"
            and bay in ("rear", "rear_low", "rear_top")
            and spec.bed.z_drive in ("leadscrew_triple", "leadscrew_single")
            and "b_rear_mid" in nmap
            and "g_rear_mid" in nmap
            and "z_col_bed_r" in nmap
        )
        # Ensure rear bays with a rear-center vertical Z-column (Trident / single-Z)
        # have an exact centerline grid column (xi = 0.5) so the rear panel contacts
        # b_rear_mid -> bed_rear_z_bot -> z_col_bed_r -> bed_rear_z_top -> g_rear_mid
        # without unphysical out-of-plane pass-through in modal/static views.
        # Keep ny_g uniform (identical to left/right bays) so corner columns share
        # exact split nodes with zero stub segments or extra vertical DOFs.
        nx_g = (mesh_n if mesh_n % 2 == 0 else mesh_n + 1) if has_rear_z_col else mesh_n
        ny_g = mesh_n if bh > 0.12 else max(1, mesh_n // 2)
        rear_z_top_z: float | None = (
            float(nmap["g_rear_mid"].position_m[2])
            if (has_rear_z_col and bay in ("rear_low", "rear"))
            else None
        )
        nvec = np.asarray(n_tup, dtype=float)
        off_nominal = bay_d_c * nvec
        mid_i = nx_g // 2

        grid = np.empty((ny_g + 1, nx_g + 1), dtype=object)
        for j in range(ny_g + 1):
            eta = j / ny_g
            ds_vert = (bh / ny_g) * (0.5 if j in (0, ny_g) else 1.0)
            for i in range(nx_g + 1):
                if is_top_wall and j == 0 and (wall_base, i) in seam_nodes:
                    # Stitch top sub-bay seamlessly onto lower sub-bay's gantry-level shell nodes
                    sid = seam_nodes[(wall_base, i)]
                    grid[j, i] = sid
                    if i in (0, nx_g) and (wall_base, i) in seam_springs:
                        # Add upper vertical column tributary length to the shared corner bolt
                        ds_col_top = 0.5 * (bh / ny_g)
                        sp_existing = seam_springs[(wall_base, i)]
                        sp_existing.k_shear_n_m += k_shear_per_m * ds_col_top
                        sp_existing.k_normal_n_m += k_normal_per_m * ds_col_top
                        sp_existing.k_rot_nm_rad += k_rot_per_m * ds_col_top
                        sp_existing.tributary_length_m += ds_col_top
                        if spacer_mass_per_m_kg > 0.0:
                            dm_sp = spacer_mass_per_m_kg * ds_col_top
                            nmap[sp_existing.frame_node_id].lumped_mass_kg += dm_sp
                            total_spacer_mass_kg += dm_sp
                    continue

                xi = i / nx_g
                p_frame = (
                    (1.0 - xi) * (1.0 - eta) * p00
                    + xi * (1.0 - eta) * p10
                    + xi * eta * p11
                    + (1.0 - xi) * eta * p01
                )
                p_shell = p_frame + off_nominal
                sid = f"pan_{bay}_{j}_{i}"
                node = _b.StructuralNode(id=sid, position_m=p_shell, role="panel")
                nodes.append(node)
                nmap[sid] = node
                grid[j, i] = sid
                if is_low_wall and j == ny_g:
                    seam_nodes[(wall_base, i)] = sid

                is_perim = i in (0, nx_g) or j in (0, ny_g)
                on_rear_z_interior = (
                    not is_perim
                    and has_rear_z_col
                    and bay in ("rear_low", "rear")
                    and i == mid_i
                    and rear_z_top_z is not None
                    and float(p_frame[2]) <= rear_z_top_z + 1e-3
                )
                if is_perim:
                    fid = _find_or_split_frame_node(
                        nodes, nmap, members, p_frame, allow_gantry=bolted_to_gantry
                    )
                    ds = 0.0
                    if j in (0, ny_g):
                        ds += (bw / nx_g) * (0.5 if i in (0, nx_g) else 1.0)
                    if i in (0, nx_g):
                        ds += ds_vert
                    actual_off = p_shell - nmap[fid].position_m
                    sp = _b.FastenerSpring(
                        id=f"cbush_{bay}_{j}_{i}",
                        bay=bay,
                        shell_node_id=sid,
                        frame_node_id=fid,
                        k_shear_n_m=k_shear_per_m * ds,
                        k_normal_n_m=k_normal_per_m * ds,
                        k_rot_nm_rad=k_rot_per_m * ds,
                        normal_vec=n_tup,
                        offset_m=(
                            float(actual_off[0]),
                            float(actual_off[1]),
                            float(actual_off[2]),
                        ),
                        loss_factor_override=loss_factor_override,
                        tributary_length_m=ds,
                    )
                    fastener_springs.append(sp)
                    if spacer_mass_per_m_kg > 0.0:
                        dm_sp = spacer_mass_per_m_kg * ds
                        nmap[fid].lumped_mass_kg += dm_sp
                        total_spacer_mass_kg += dm_sp
                    if is_low_wall and j == ny_g:
                        seam_springs[(wall_base, i)] = sp
                elif on_rear_z_interior and t_eff_m < 0.5e-3:
                    # Rear panel rests flush against the outer face of the rear-center
                    # vertical 2020 Z-extrusion (bed_rear_z_bot / z_col_bed_r / bed_rear_z_top):
                    # enforce out-of-plane normal contact (zero pass-through in Y) without
                    # adding artificial in-plane shear bolts that do not exist down the center.
                    fid = _find_or_split_frame_node(
                        nodes,
                        nmap,
                        members,
                        p_frame,
                        allow_gantry=bolted_to_gantry,
                        allow_rear_z=True,
                    )
                    actual_off = p_shell - nmap[fid].position_m
                    k_contact_n_m = max(k_normal_per_m * ds_vert, 5.0e6)
                    fastener_springs.append(
                        _b.FastenerSpring(
                            id=f"cbush_{bay}_{j}_{i}",
                            bay=bay,
                            shell_node_id=sid,
                            frame_node_id=fid,
                            k_shear_n_m=0.0,
                            k_normal_n_m=k_contact_n_m,
                            k_rot_nm_rad=0.0,
                            normal_vec=n_tup,
                            offset_m=(
                                float(actual_off[0]),
                                float(actual_off[1]),
                                float(actual_off[2]),
                            ),
                            loss_factor_override=loss_factor_override,
                        )
                    )

        for j in range(ny_g):
            for i in range(nx_g):
                n0 = str(grid[j, i])
                n1 = str(grid[j, i + 1])
                n2 = str(grid[j + 1, i + 1])
                n3 = str(grid[j + 1, i])
                c3 = np.array([nmap[nid].position_m for nid in (n0, n1, n2, n3)])
                if float(np.dot(np.cross(c3[2] - c3[0], c3[3] - c3[1]), nvec)) < 0.0:
                    nids = (n0, n3, n2, n1)
                else:
                    nids = (n0, n1, n2, n3)
                shell_elements.append(
                    _b.ShellPanelElement(
                        id=f"shell_{bay}_{j}_{i}",
                        bay=bay,
                        node_ids=nids,
                        material=panel_mat_shell,
                        thickness_m=bay_t_m,
                        areal_mass_kg_m2=props["areal_mass_kg_m2"],
                        d_bend_nm=d_bend_base,
                        g_transverse_h_n_m=g_trans_base,
                        e_mem_h_n_m=e_mem_eff,
                        normal_vec=n_tup,
                        surface_modulus_pa=surface_e,
                    )
                )

        if (
            bay_mounting == "bolted_structural"
            and spacer_mode == "continuous_strip"
            and spacer_mat is not None
            and spacer_mat.youngs_modulus_pa >= 2.0e9
            and t_eff_m > 0.0
        ):
            for e0, e1 in ((p00, p10), (p01, p11), (p00, p01), (p10, p11)):
                strip_bay_edges.append(((e0, e1), nvec, clamp_eff, t_eff_m))

    # Conservative Newmark partial-composite parallel-axis flange stiffening for rigid continuous strips
    if strip_bay_edges and spacer_mat is not None:
        frame_w = frame_prof.width_m
        w_strip = max(0.008, min(0.75 * frame_w, 0.020))
        e_strip = spacer_mat.effective_modulus_pa(float(spec.frame.chamber_temp_c))
        stiffened_member_faces: set[tuple[str, int]] = set()

        def _pt_on_seg(pt: np.ndarray, a: np.ndarray, b: np.ndarray, tol: float = 2e-3) -> bool:
            ab = b - a
            seg_l = float(np.linalg.norm(ab))
            if seg_l < 1e-9:
                return False
            u_dir = ab / seg_l
            proj = float(np.dot(pt - a, u_dir))
            if proj < -tol or proj > seg_l + tol:
                return False
            return float(np.linalg.norm((pt - a) - proj * u_dir)) <= tol

        for (e0, e1), nvec_b, clamp_b, t_strip in strip_bay_edges:
            face_axis = int(np.argmax(np.abs(nvec_b)))
            a_s = w_strip * t_strip
            i_s = w_strip * (t_strip**3) / 12.0
            d_s = 0.5 * frame_w + 0.5 * t_strip
            gamma_strip = 0.30 * clamp_b
            for m in members:
                if m.is_truss or m.role not in ("frame", "rail"):
                    continue
                if m.id.startswith(("bed_", "z_leadscrew", "z_rail", "z_rod")):
                    continue
                key = (m.id, face_axis)
                if key in stiffened_member_faces:
                    continue
                mp0 = nmap[m.start_id].position_m
                mp1 = nmap[m.end_id].position_m
                if not (_pt_on_seg(mp0, e0, e1) and _pt_on_seg(mp1, e0, e1)):
                    continue
                stiffened_member_faces.add(key)
                ey, ez = _b._member_local_axes(mp0, mp1)
                cy = float(np.dot(nvec_b, ey)) ** 2
                cz = float(np.dot(nvec_b, ez)) ** 2
                e_ratio = e_strip / max(m.material.youngs_modulus_pa, 1e6)
                d_i_out = gamma_strip * e_ratio * (a_s * (d_s**2) + i_s)
                d_a = gamma_strip * e_ratio * a_s
                a_old = m.profile.area_m2
                a_new = a_old + d_a
                m.profile = m.profile.model_copy(
                    update={
                        "area_m2": a_new,
                        "iy_m4": m.profile.iy_m4 + cz * d_i_out,
                        "iz_m4": m.profile.iz_m4 + cy * d_i_out,
                    }
                )
                if a_new > a_old:
                    m.material = m.material.model_copy(
                        update={"density_kg_m3": m.material.density_kg_m3 * (a_old / a_new)}
                    )

    panel_spacer_summary: dict[str, Any] | None = None
    if spacer_mode != "none" and spacer_mat is not None and rep_spacer_res is not None:
        panel_spacer_summary = {
            "spacer_mode": spacer_mode,
            "spacer_material_id": spacer_mat.id,
            "spacer_material_name": spacer_mat.name,
            "spacer_color_hex": spacer_mat.color_hex,
            "spacer_nominal_mm": round(float(spec.frame.panel_spacer_thickness_mm), 3),
            "spacer_effective_mm": round(float(rep_spacer_res["t_eff_m"]) * 1e3, 3),
            "spacer_compression": (
                round(float(rep_spacer_res["comp_eff"]), 3)
                if spacer_mode == "soft_gasket"
                else 0.0
            ),
            "spacer_mass_g": round(total_spacer_mass_kg * 1e3, 2),
            "spacer_standoff_od_mm": 10.0,
            "spacer_bolt_pitch_mm": 85.0,
            "k_shear_per_m": float(rep_spacer_res["k_shear_per_m"]),
            "k_normal_per_m": float(rep_spacer_res["k_normal_per_m"]),
            "k_rot_per_m": float(rep_spacer_res["k_rot_per_m"]),
            "loss_factor_override": rep_spacer_res["loss_factor_override"],
            "has_perimeter_air_gap": bool(rep_spacer_res["has_perimeter_air_gap"]),
        }

    return shell_elements, fastener_springs, total_panel_mass_kg, rep_panel_props, panel_spacer_summary


def trident_backbone_dimensions_mm(spec: PrinterSpec) -> dict[str, float]:
    """Compute Clee Trident Backbone perimeter flange & open central cutout dimensions (mm)."""
    fw = max(float(spec.frame.width_mm), 120.0)
    fd = max(float(spec.frame.depth_mm), 120.0)
    min_dim = min(fw, fd)
    flange = min(80.0, max(min(55.0, 0.30 * min_dim), min_dim * 0.24))
    cutout_w = max(min(80.0, 0.30 * fw), fw - 2.0 * flange)
    cutout_d = max(min(80.0, 0.30 * fd), fd - 2.0 * flange - 20.0)
    recess = min(20.0, max(0.0, fd - 2.0 * flange - cutout_d))
    return {
        "width_mm": fw,
        "depth_mm": fd,
        "thickness_mm": 3.18,
        "flange_width_mm": flange,
        "cutout_w_mm": cutout_w,
        "cutout_d_mm": cutout_d,
        "rear_recess_mm": recess,
    }


def _trident_backbone_cost_usd(spec: PrinterSpec) -> float:
    """West3D retail price for Clee's 3.18 mm (1/8") powder-coated mild-steel Trident Backbone."""
    max_xy_mm = max(
        float(spec.kinematics.build_volume_mm[0]),
        float(spec.kinematics.build_volume_mm[1]),
    )
    if max_xy_mm <= 275.0:
        return 44.99
    if max_xy_mm <= 325.0:
        return 49.99
    return 54.99


def _add_trident_backbone(
    spec: PrinterSpec,
    nodes: list[StructuralNode],
    nmap: dict[str, StructuralNode],
    members: list[StructuralMember],
) -> tuple[list[ShellPanelElement], list[FastenerSpring], float, float]:
    """Add Clee Trident Backbone: 3.18 mm mild-steel open-perimeter MITC4 ring & rear Z-wing stiffener."""
    from printsim.geometry import builder as _b

    w = spec.frame.width_mm * 1e-3
    d = spec.frame.depth_mm * 1e-3
    dims = trident_backbone_dimensions_mm(spec)
    flange_m = dims["flange_width_mm"] * 1e-3
    cutout_w_m = dims["cutout_w_mm"] * 1e-3
    cutout_d_m = dims["cutout_d_mm"] * 1e-3

    t_bb = 0.00318
    e_steel = 205.0e9
    nu_steel = 0.29
    rho_steel = 7850.0
    fill_factor = 0.94
    membrane_eff = 0.92

    ring_area_m2 = max(w * d - cutout_w_m * cutout_d_m, 1e-4)
    areal_mass = fill_factor * rho_steel * t_bb
    e_mem_eff = membrane_eff * e_steel * t_bb
    backbone_mass_kg = ring_area_m2 * areal_mass
    backbone_cost_usd = _trident_backbone_cost_usd(spec)

    bb_mat = MaterialSpec(
        id="mild_steel_powdercoated",
        name='3.18mm (1/8") Powder-Coated Mild Steel (Clee)',
        youngs_modulus_pa=e_steel,
        poisson_ratio=nu_steel,
        density_kg_m3=rho_steel,
        yield_strength_pa=250.0e6,
        thermal_conductivity_w_mk=50.0,
        specific_heat_j_kgk=490.0,
        thermal_expansion_1_k=12.0e-6,
        damping_ratio=0.012,
        cost_per_kg_usd=backbone_cost_usd / max(backbone_mass_kg, 0.5),
        color_hex="#232830",
    )

    frame_prof = get_profile(spec.frame.profile)
    d_c = 0.5 * frame_prof.height_m + 0.5 * t_bb
    n_tup = (0.0, 0.0, -1.0)
    nvec = np.asarray(n_tup, dtype=float)
    off_nominal = d_c * nvec

    # Stiffen lower perimeter extrusions (especially rear Z-motor wing) via Newmark partial-composite
    # 3.18 mm mild-steel bottom flange without adding duplicate mass (mass lives on MITC4 shell).
    from printsim.fea.components import newmark_rail_composite_gamma

    g_steel = bb_mat.effective_shear_modulus_pa
    for m in members:
        if not m.id.startswith("base_"):
            continue
        is_rear = m.id.startswith("base_rear")
        is_x_span = is_rear or m.id.startswith("base_front")
        span_m = max(w if is_x_span else d, 0.10)
        w_flange = 0.085 if is_rear else 0.030
        pitch_m = 0.045 if is_rear else 0.055
        a_flange = t_bb * w_flange
        eta_bb = newmark_rail_composite_gamma(
            e_rail_pa=e_steel,
            a_rail_m2=a_flange,
            e_beam_pa=m.material.youngs_modulus_pa,
            a_beam_m2=m.profile.area_m2,
            bolt_pitch_m=pitch_m,
            l_eff_m=span_m,
            substrate_kind="extrusion",
        )
        n_e = e_steel / max(m.material.youngs_modulus_pa, 1e6)
        n_g_ratio = g_steel / max(m.material.effective_shear_modulus_pa, 1e6)
        a_ext = m.profile.area_m2
        n_a = n_e * a_flange
        i_par = eta_bb * ((a_ext * n_a) / max(a_ext + n_a, 1e-12)) * (d_c**2)
        i_loc = n_e * (w_flange * (t_bb**3) / 12.0)
        j_flange = n_g_ratio * (w_flange * (t_bb**3) / 3.0) + (
            0.50 * i_par if is_rear else 0.20 * i_par
        )
        ey, ez = _b._member_local_axes(nmap[m.start_id].position_m, nmap[m.end_id].position_m)
        cy = float(np.dot(nvec, ey)) ** 2
        cz = float(np.dot(nvec, ez)) ** 2
        d_iy = cz * (i_loc + i_par)
        d_iz = cy * (i_loc + i_par)
        m.profile = m.profile.model_copy(
            update={
                "iy_m4": m.profile.iy_m4 + d_iy,
                "iz_m4": m.profile.iz_m4 + d_iz,
                "j_m4": m.profile.j_m4 + j_flange,
            }
        )

    # Bolted M5 steel-to-extrusion Huth CBUSH fastener springs around bottom perimeter
    props = panel_mechanical_properties(bb_mat, t_bb, w, d, "bolted_structural")
    n_edge_w = max(3.0, round(w / 0.085) + 1.0)
    k_mount_edge = n_edge_w * (props["k_mount_n_m"] / (0.5 * n_edge_w))
    k_shear_per_m = k_mount_edge / max(w, 0.04)
    k_normal_per_m = max(1.0e6, 2.0 * k_shear_per_m)
    k_rot_per_m = bolted_flange_rot_stiffness_per_m(
        flexural_d_nm=props["flexural_d_nm"],
        panel_t_m=t_bb,
        frame_width_m=get_profile(spec.frame.profile).width_m,
        clamp_eff=1.0,
    )

    p00 = nmap["b_fl"].position_m
    p10 = nmap["b_fr"].position_m
    p01 = nmap["b_rl"].position_m
    p11 = nmap["b_rr"].position_m
    bw = float(np.linalg.norm(p10 - p00))
    bh = float(np.linalg.norm(p01 - p00))

    # Open-center 4x4 perimeter ring aligned to real ~80 mm flanges (skipping 4 center quads & center node)
    # Use frame centerline spans (bw, bh) for parametric interpolation across [p00..p11] while
    # preserving outer physical flange & cutout dimensions in trident_backbone_dimensions_mm().
    cutout_w_cl_m = min(cutout_w_m, max(bw - 0.04, 0.20 * bw))
    cutout_d_cl_m = min(cutout_d_m, max(bh - 0.04, 0.20 * bh))
    x_cut0_m = 0.5 * (bw - cutout_w_cl_m)
    x_cut1_m = 0.5 * (bw + cutout_w_cl_m)
    y_cut0_m = min(flange_m, 0.5 * (bh - cutout_d_cl_m))
    y_cut1_m = y_cut0_m + cutout_d_cl_m

    u1 = max(0.05, min(0.45, x_cut0_m / max(bw, 1e-6)))
    u3 = min(0.95, max(0.55, x_cut1_m / max(bw, 1e-6)))
    u_stops = (0.0, u1, 0.5, u3, 1.0)

    v1 = max(0.05, min(0.45, y_cut0_m / max(bh, 1e-6)))
    v3 = min(0.95, max(v1 + 0.10, y_cut1_m / max(bh, 1e-6)))
    v2 = 0.5 if (v1 + 0.05 < 0.5 < v3 - 0.05) else 0.5 * (v1 + v3)
    v_stops = (0.0, v1, v2, v3, 1.0)

    nx_g = len(u_stops) - 1  # 4
    ny_g = len(v_stops) - 1  # 4
    xs_m = [u * bw for u in u_stops]
    ys_m = [v * bh for v in v_stops]

    grid = np.empty((ny_g + 1, nx_g + 1), dtype=object)
    shell_elements: list[_b.ShellPanelElement] = []
    fastener_springs: list[_b.FastenerSpring] = []
    for j in range(ny_g + 1):
        eta = v_stops[j]
        for i in range(nx_g + 1):
            if i == 2 and j == 2:
                # Center point lies inside open central cutout; omit to avoid an unattached orphan node
                continue
            xi = u_stops[i]
            p_frame = (
                (1.0 - xi) * (1.0 - eta) * p00
                + xi * (1.0 - eta) * p10
                + xi * eta * p11
                + (1.0 - xi) * eta * p01
            )
            p_shell = p_frame + off_nominal
            sid = f"pan_backbone_{j}_{i}"
            node = _b.StructuralNode(id=sid, position_m=p_shell, role="backbone")
            nodes.append(node)
            nmap[sid] = node
            grid[j, i] = sid

            if i in (0, nx_g) or j in (0, ny_g):
                fid = _find_or_split_frame_node(
                    nodes, nmap, members, p_frame, allow_gantry=False
                )
                ds = 0.0
                if j in (0, ny_g):
                    if i > 0:
                        ds += 0.5 * (xs_m[i] - xs_m[i - 1])
                    if i < nx_g:
                        ds += 0.5 * (xs_m[i + 1] - xs_m[i])
                if i in (0, nx_g):
                    if j > 0:
                        ds += 0.5 * (ys_m[j] - ys_m[j - 1])
                    if j < ny_g:
                        ds += 0.5 * (ys_m[j + 1] - ys_m[j])
                actual_off = p_shell - nmap[fid].position_m
                fastener_springs.append(
                    _b.FastenerSpring(
                        id=f"cbush_backbone_{j}_{i}",
                        bay="backbone",
                        shell_node_id=sid,
                        frame_node_id=fid,
                        k_shear_n_m=k_shear_per_m * ds,
                        k_normal_n_m=k_normal_per_m * ds,
                        k_rot_nm_rad=k_rot_per_m * ds,
                        normal_vec=n_tup,
                        offset_m=(
                            float(actual_off[0]),
                            float(actual_off[1]),
                            float(actual_off[2]),
                        ),
                    )
                )

    for j in range(ny_g):
        for i in range(nx_g):
            if i not in (0, nx_g - 1) and j not in (0, ny_g - 1):
                continue
            n0 = str(grid[j, i])
            n1 = str(grid[j, i + 1])
            n2 = str(grid[j + 1, i + 1])
            n3 = str(grid[j + 1, i])
            c3 = np.array([nmap[nid].position_m for nid in (n0, n1, n2, n3)])
            if float(np.dot(np.cross(c3[2] - c3[0], c3[3] - c3[1]), nvec)) < 0.0:
                nids = (n0, n3, n2, n1)
            else:
                nids = (n0, n1, n2, n3)
            shell_elements.append(
                _b.ShellPanelElement(
                    id=f"shell_backbone_{j}_{i}",
                    bay="backbone",
                    node_ids=nids,
                    material=bb_mat,
                    thickness_m=t_bb,
                    areal_mass_kg_m2=areal_mass,
                    e_mem_h_n_m=e_mem_eff,
                    normal_vec=n_tup,
                )
            )

    return shell_elements, fastener_springs, backbone_mass_kg, backbone_cost_usd


def top_brace_dimensions_mm(spec: PrinterSpec, variant: str | None = None) -> dict[str, float]:
    """Compute open-center CoreXY top brace plate or flat-bar dimensions (mm)."""
    fw = max(float(spec.frame.width_mm), 120.0)
    fd = max(float(spec.frame.depth_mm), 120.0)
    min_dim = min(fw, fd)
    mode = spec.frame.top_brace if variant is None else variant
    if mode == "cnc_halo_ring":
        flange = min(50.0, 0.28 * min_dim)
        cutout_w = max(40.0, fw - 2.0 * flange)
        cutout_d = max(40.0, fd - 2.0 * flange)
        fillet = min(20.0, 0.25 * min(cutout_w, cutout_d))
        return {
            "width_mm": fw,
            "depth_mm": fd,
            "thickness_mm": 5.0,
            "flange_width_mm": flange,
            "cutout_w_mm": cutout_w,
            "cutout_d_mm": cutout_d,
            "fillet_radius_mm": fillet,
            "arm_length_mm": 0.0,
        }
    if mode == "bent_al_top_rim":
        flange = min(35.0, 0.22 * min_dim)
        cutout_w = max(40.0, fw - 2.0 * flange)
        cutout_d = max(40.0, fd - 2.0 * flange)
        return {
            "width_mm": fw,
            "depth_mm": fd,
            "thickness_mm": 2.5,
            "flange_width_mm": flange,
            "lip_depth_mm": 25.0,
            "cutout_w_mm": cutout_w,
            "cutout_d_mm": cutout_d,
            "fillet_radius_mm": 0.0,
            "arm_length_mm": 0.0,
        }
    if mode in ("rear_v_and_front_corners", "corner_45_bars"):
        arm_mm = min(130.0, 0.28 * min_dim)
        bar_w = 25.0
        return {
            "width_mm": fw,
            "depth_mm": fd,
            "thickness_mm": 5.0,
            "flange_width_mm": bar_w,
            "cutout_w_mm": max(40.0, fw - 2.0 * bar_w),
            "cutout_d_mm": max(40.0, fd - 2.0 * bar_w),
            "fillet_radius_mm": 0.0,
            "arm_length_mm": arm_mm,
        }
    return {
        "width_mm": fw,
        "depth_mm": fd,
        "thickness_mm": 0.0,
        "flange_width_mm": 0.0,
        "cutout_w_mm": fw,
        "cutout_d_mm": fd,
        "fillet_radius_mm": 0.0,
        "arm_length_mm": 0.0,
    }


def front_brace_dimensions_mm(spec: PrinterSpec, variant: str | None = None) -> dict[str, float]:
    """Compute open-door CoreXY front brace plate or flat-bar dimensions (mm)."""
    fw = max(float(spec.frame.width_mm), 120.0)
    fh = max(float(spec.frame.height_mm), 120.0)
    min_dim = min(fw, fh)
    mode = spec.frame.front_brace if variant is None else variant
    try:
        ext_w = float(get_profile(spec.frame.effective_upright_profile).width_m) * 1000.0
    except KeyError:
        ext_w = 20.0

    if mode == "cnc_portal_frame":
        border = min(55.0, 0.28 * min_dim)
        cutout_w = max(40.0, fw - 2.0 * border)
        cutout_h = max(40.0, fh - 2.0 * border)
        fillet = min(20.0, 0.25 * min(cutout_w, cutout_h))
        return {
            "width_mm": fw,
            "height_mm": fh,
            "thickness_mm": 5.0,
            "flange_width_mm": border,
            "header_height_mm": 0.0,
            "skirt_height_mm": 0.0,
            "cutout_w_mm": cutout_w,
            "cutout_h_mm": cutout_h,
            "fillet_radius_mm": fillet,
            "arm_length_mm": 0.0,
        }
    if mode == "header_and_skirt":
        top_clear_mm = min(float(spec.frame.gantry_top_clearance_mm), max(fh - 160.0, 25.0))
        z_gantry_mm = max(80.0, fh - top_clear_mm)
        header_h = max(20.0, fh - z_gantry_mm)
        skirt_h = min(90.0, 0.25 * z_gantry_mm)
        cutout_w = max(40.0, fw - 2.0 * ext_w)
        cutout_h = max(40.0, z_gantry_mm - skirt_h)
        return {
            "width_mm": fw,
            "height_mm": fh,
            "thickness_mm": 5.0,
            "flange_width_mm": ext_w,
            "header_height_mm": header_h,
            "skirt_height_mm": skirt_h,
            "cutout_w_mm": cutout_w,
            "cutout_h_mm": cutout_h,
            "fillet_radius_mm": 0.0,
            "arm_length_mm": 0.0,
        }
    if mode == "bent_al_standoff_portal":
        top_clear_mm = min(float(spec.frame.gantry_top_clearance_mm), max(fh - 160.0, 25.0))
        z_gantry_mm = max(80.0, fh - top_clear_mm)
        header_h = max(40.0, fh - z_gantry_mm)
        skirt_h = min(80.0, 0.22 * z_gantry_mm)
        standoff_mm = 10.0
        shroud_front = max(ext_w + 10.0, 30.0)
        shroud_side = max(ext_w + 15.0, 35.0) + standoff_mm
        lip_depth = 20.0
        cutout_w = max(40.0, fw - 2.0 * shroud_front)
        cutout_h = max(40.0, z_gantry_mm - skirt_h)
        haunch_mm = min(65.0, 0.22 * cutout_h, 0.18 * cutout_w)
        return {
            "width_mm": fw,
            "height_mm": fh,
            "thickness_mm": 3.0,
            "flange_width_mm": shroud_front,
            "return_flange_mm": shroud_side,
            "standoff_mm": standoff_mm,
            "lip_depth_mm": lip_depth,
            "haunch_mm": haunch_mm,
            "header_height_mm": header_h,
            "skirt_height_mm": skirt_h,
            "cutout_w_mm": cutout_w,
            "cutout_h_mm": cutout_h,
            "fillet_radius_mm": 0.0,
            "arm_length_mm": 0.0,
        }
    if mode == "corner_45_bars":
        arm_mm = min(120.0, 0.26 * min_dim)
        bar_w = 25.0
        return {
            "width_mm": fw,
            "height_mm": fh,
            "thickness_mm": 5.0,
            "flange_width_mm": bar_w,
            "header_height_mm": 0.0,
            "skirt_height_mm": 0.0,
            "cutout_w_mm": max(40.0, fw - 2.0 * bar_w),
            "cutout_h_mm": max(40.0, fh - 2.0 * bar_w),
            "fillet_radius_mm": 0.0,
            "arm_length_mm": arm_mm,
        }
    return {
        "width_mm": fw,
        "height_mm": fh,
        "thickness_mm": 0.0,
        "flange_width_mm": 0.0,
        "header_height_mm": 0.0,
        "skirt_height_mm": 0.0,
        "cutout_w_mm": fw,
        "cutout_h_mm": fh,
        "fillet_radius_mm": 0.0,
        "arm_length_mm": 0.0,
    }


def _point_to_segment_dist_m(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    len_sq = float(np.dot(ab, ab))
    if len_sq < 1e-12:
        return float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float(np.dot(pt - a, ab) / len_sq)))
    proj = a + t * ab
    return float(np.linalg.norm(pt - proj))


def _add_open_ring_shell_plate(
    *,
    bay: str,
    node_prefix: str,
    shell_prefix: str,
    cbush_prefix: str,
    p00: np.ndarray,
    p10: np.ndarray,
    p01: np.ndarray,
    p11: np.ndarray,
    cutout_w_m: float,
    cutout_h_m: float,
    n_tup: tuple[float, float, float],
    d_c: float,
    t_plate_m: float,
    mat: MaterialSpec,
    areal_mass: float,
    e_mem_eff: float,
    k_shear_per_m: float,
    k_normal_per_m: float,
    k_rot_per_m: float,
    nodes: list[StructuralNode],
    nmap: dict[str, StructuralNode],
    members: list[StructuralMember],
    allow_gantry: bool,
    edge_subdiv: int = 2,
) -> tuple[list[ShellPanelElement], list[FastenerSpring], float]:
    """Generate an open-center MITC4 ring (perimeter strips around cutout) + perimeter CBUSH springs."""
    from printsim.geometry import builder as _b

    bw = float(np.linalg.norm(p10 - p00))
    bh = float(np.linalg.norm(p01 - p00))
    x_cut0_m = 0.5 * (bw - cutout_w_m)
    x_cut1_m = 0.5 * (bw + cutout_w_m)
    y_cut0_m = 0.5 * (bh - cutout_h_m)
    y_cut1_m = 0.5 * (bh + cutout_h_m)

    u1 = max(0.05, min(0.45, x_cut0_m / max(bw, 1e-6)))
    u3 = min(0.95, max(0.55, x_cut1_m / max(bw, 1e-6)))
    n_mid = max(2, min(int(edge_subdiv), 6))
    u_stops = (
        0.0,
        u1,
        *(u1 + (u3 - u1) * k / n_mid for k in range(1, n_mid)),
        u3,
        1.0,
    )

    v1 = max(0.05, min(0.45, y_cut0_m / max(bh, 1e-6)))
    v3 = min(0.95, max(0.55, y_cut1_m / max(bh, 1e-6)))
    v_stops = (
        0.0,
        v1,
        *(v1 + (v3 - v1) * k / n_mid for k in range(1, n_mid)),
        v3,
        1.0,
    )

    nx_g = len(u_stops) - 1  # n_mid + 2
    ny_g = len(v_stops) - 1  # n_mid + 2
    xs_m = [u * bw for u in u_stops]
    ys_m = [v * bh for v in v_stops]
    nvec = np.asarray(n_tup, dtype=float)
    off_nominal = d_c * nvec

    grid = np.empty((ny_g + 1, nx_g + 1), dtype=object)
    shells: list[_b.ShellPanelElement] = []
    springs: list[_b.FastenerSpring] = []
    for j in range(ny_g + 1):
        eta = v_stops[j]
        for i in range(nx_g + 1):
            if 1 < i < nx_g - 1 and 1 < j < ny_g - 1:
                continue
            xi = u_stops[i]
            p_frame = (
                (1.0 - xi) * (1.0 - eta) * p00
                + xi * (1.0 - eta) * p10
                + xi * eta * p11
                + (1.0 - xi) * eta * p01
            )
            p_shell = p_frame + off_nominal
            sid = f"{node_prefix}_{j}_{i}"
            node = _b.StructuralNode(id=sid, position_m=p_shell, role="panel")
            nodes.append(node)
            nmap[sid] = node
            grid[j, i] = sid

            if i in (0, nx_g) or j in (0, ny_g):
                fid = _find_or_split_frame_node(
                    nodes, nmap, members, p_frame, allow_gantry=allow_gantry
                )
                ds = 0.0
                if j in (0, ny_g):
                    if i > 0:
                        ds += 0.5 * (xs_m[i] - xs_m[i - 1])
                    if i < nx_g:
                        ds += 0.5 * (xs_m[i + 1] - xs_m[i])
                if i in (0, nx_g):
                    if j > 0:
                        ds += 0.5 * (ys_m[j] - ys_m[j - 1])
                    if j < ny_g:
                        ds += 0.5 * (ys_m[j + 1] - ys_m[j])
                actual_off = p_shell - nmap[fid].position_m
                springs.append(
                    _b.FastenerSpring(
                        id=f"{cbush_prefix}_{j}_{i}",
                        bay=bay,
                        shell_node_id=sid,
                        frame_node_id=fid,
                        k_shear_n_m=k_shear_per_m * ds,
                        k_normal_n_m=k_normal_per_m * ds,
                        k_rot_nm_rad=k_rot_per_m * ds,
                        normal_vec=n_tup,
                        offset_m=(
                            float(actual_off[0]),
                            float(actual_off[1]),
                            float(actual_off[2]),
                        ),
                    )
                )

    for j in range(ny_g):
        for i in range(nx_g):
            if i not in (0, nx_g - 1) and j not in (0, ny_g - 1):
                continue
            n0 = str(grid[j, i])
            n1 = str(grid[j, i + 1])
            n2 = str(grid[j + 1, i + 1])
            n3 = str(grid[j + 1, i])
            c3 = np.array([nmap[nid].position_m for nid in (n0, n1, n2, n3)])
            if float(np.dot(np.cross(c3[2] - c3[0], c3[3] - c3[1]), nvec)) < 0.0:
                nids = (n0, n3, n2, n1)
            else:
                nids = (n0, n1, n2, n3)
            shells.append(
                _b.ShellPanelElement(
                    id=f"{shell_prefix}_{j}_{i}",
                    bay=bay,
                    node_ids=nids,
                    material=mat,
                    thickness_m=t_plate_m,
                    areal_mass_kg_m2=areal_mass,
                    e_mem_h_n_m=e_mem_eff,
                    normal_vec=n_tup,
                )
            )

    actual_area_m2 = max(bw * bh * (1.0 - (u3 - u1) * (v3 - v1)), 1e-4)
    return shells, springs, actual_area_m2 * areal_mass


def _add_flat_bar_brace_kit(
    *,
    id_prefix: str,
    endpoints_m: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    nodes: list[StructuralNode],
    nmap: dict[str, StructuralNode],
    members: list[StructuralMember],
    allow_gantry: bool,
) -> float:
    """Attach 25x5 mm Al 6061-T6 flat-bar brace beams directly into frame nodes/rails."""
    from printsim.geometry import builder as _b

    bar_prof = get_profile("al_flat_bar_25x5")
    bar_mat = get_material("aluminum_6061_t6")
    total_mass_kg = 0.0
    for idx, (p0_tup, p1_tup) in enumerate(endpoints_m):
        p0 = np.asarray(p0_tup, dtype=float)
        p1 = np.asarray(p1_tup, dtype=float)
        n0 = _find_or_split_frame_node(nodes, nmap, members, p0, allow_gantry=allow_gantry)
        n1 = _find_or_split_frame_node(nodes, nmap, members, p1, allow_gantry=allow_gantry)
        if n0 == n1:
            continue
        mem = _b.StructuralMember(
            id=f"{id_prefix}_{idx}",
            start_id=n0,
            end_id=n1,
            profile=bar_prof,
            material=bar_mat,
            role="brace",
            is_truss=False,
        )
        members.append(mem)
        total_mass_kg += mem.mass_kg(nmap)
    return total_mass_kg


def _add_top_and_front_braces(
    *,
    spec: PrinterSpec,
    nodes: list[StructuralNode],
    nmap: dict[str, StructuralNode],
    members: list[StructuralMember],
    panel_mesh_n: int,
) -> dict[str, Any]:
    """Build CoreXY non-blocking open-center Top Braces and open-door Front Braces."""
    from printsim.geometry import builder as _b

    w = float(np.linalg.norm(nmap["t_fr"].position_m - nmap["t_fl"].position_m))
    d = float(np.linalg.norm(nmap["t_rl"].position_m - nmap["t_fl"].position_m))
    h = float(np.linalg.norm(nmap["t_fl"].position_m - nmap["b_fl"].position_m))
    allow_gantry = not spec.is_flying_gantry

    shells: list[_b.ShellPanelElement] = []
    springs: list[_b.FastenerSpring] = []
    top_mode = spec.frame.top_brace
    front_mode = spec.frame.front_brace

    al5052 = get_material("aluminum_5052_sheet")
    t_plate = 0.005
    areal_mass_5052 = al5052.density_kg_m3 * t_plate
    frame_prof = get_profile(spec.frame.profile)

    def _plate_coupling_params(
        span_w_m: float,
        span_h_m: float,
        mat: Any = al5052,
        thick_m: float = t_plate,
        bolt_pitch_m: float = 0.045,
    ) -> tuple[float, float, float, float]:
        props = panel_mechanical_properties(mat, thick_m, span_w_m, span_h_m, "bolted_structural")
        n_edge_w = max(3.0, round(span_w_m / 0.085) + 1.0)
        k_mount_edge = n_edge_w * (props["k_mount_n_m"] / (0.5 * n_edge_w))
        k_shear_per_m = k_mount_edge / max(span_w_m, 0.04)
        k_normal_per_m = max(1.0e6, 2.0 * k_shear_per_m)
        # Dense bolted pitch across the full extrusion face
        k_rot_per_m = bolted_flange_rot_stiffness_per_m(
            flexural_d_nm=props["flexural_d_nm"],
            panel_t_m=thick_m,
            frame_width_m=frame_prof.width_m,
            clamp_eff=1.0,
            bolt_pitch_m=bolt_pitch_m,
        )
        e_mem_eff = 0.92 * mat.youngs_modulus_pa * thick_m
        return e_mem_eff, k_shear_per_m, k_normal_per_m, k_rot_per_m

    def _close_tslot_torsion(prefixes: tuple[str, ...]) -> None:
        """Add Bredt-Batho closed-T-slot torsional rigidity when a 5 mm CNC plate bridges an extrusion face."""
        for m in members:
            if m.role == "frame" and m.id.startswith(prefixes):
                w_f = m.profile.width_m
                j_cell = 0.0235 * (w_f**4)
                m.profile = m.profile.model_copy(update={"j_m4": m.profile.j_m4 + j_cell})

    # 1. Open-center Top Brace
    top_mass_kg = 0.0
    top_cost_usd = 0.0
    top_active = top_mode != "none"
    top_is_shell = False
    if top_active:
        top_entry = TOP_BRACE_CATALOG.get(top_mode, TOP_BRACE_CATALOG["none"])
        top_cost_usd = float(top_entry.get("cost_usd", 0.0))
        if top_mode == "cnc_halo_ring":
            _close_tslot_torsion(("top_",))
            dims_t = top_brace_dimensions_mm(spec, variant="cnc_halo_ring")
            e_mem_eff, k_shear_per_m, k_normal_per_m, k_rot_per_m = _plate_coupling_params(w, d)
            d_c = 0.5 * frame_prof.height_m + 0.5 * t_plate
            t_shells, t_springs, top_mass_kg = _add_open_ring_shell_plate(
                bay="top_brace",
                node_prefix="pan_top_brace",
                shell_prefix="shell_top_brace",
                cbush_prefix="cbush_top_brace",
                p00=nmap["t_fl"].position_m,
                p10=nmap["t_fr"].position_m,
                p01=nmap["t_rl"].position_m,
                p11=nmap["t_rr"].position_m,
                cutout_w_m=dims_t["cutout_w_mm"] * 1e-3,
                cutout_h_m=dims_t["cutout_d_mm"] * 1e-3,
                n_tup=(0.0, 0.0, 1.0),
                d_c=d_c,
                t_plate_m=t_plate,
                mat=al5052,
                areal_mass=areal_mass_5052,
                e_mem_eff=e_mem_eff,
                k_shear_per_m=k_shear_per_m,
                k_normal_per_m=k_normal_per_m,
                k_rot_per_m=k_rot_per_m,
                nodes=nodes,
                nmap=nmap,
                members=members,
                allow_gantry=allow_gantry,
                edge_subdiv=panel_mesh_n,
            )
            shells.extend(t_shells)
            springs.extend(t_springs)
            top_is_shell = True
        elif top_mode == "bent_al_top_rim":
            # Lightweight 2.5 mm Al 5052-H32 L-bent open-center top perimeter rim (35 mm top flange +
            # 25 mm 90-deg downward outer lip wrapping all 4 top extrusions; doubles as lid/top-hat collar).
            _close_tslot_torsion(("top_",))
            dims_t = top_brace_dimensions_mm(spec, variant="bent_al_top_rim")
            t_rim = dims_t["thickness_mm"] * 1e-3
            areal_mass_rim = al5052.density_kg_m3 * t_rim
            e_mem_r, k_sh_r, k_n_r, k_rot_r = _plate_coupling_params(
                w, d, mat=al5052, thick_m=t_rim, bolt_pitch_m=0.060
            )
            d_c_rim = 0.5 * frame_prof.height_m + 0.5 * t_rim
            t_shells, t_springs, ring_mass_kg = _add_open_ring_shell_plate(
                bay="top_brace",
                node_prefix="pan_top_rim",
                shell_prefix="shell_top_rim",
                cbush_prefix="cbush_top_rim",
                p00=nmap["t_fl"].position_m,
                p10=nmap["t_fr"].position_m,
                p01=nmap["t_rl"].position_m,
                p11=nmap["t_rr"].position_m,
                cutout_w_m=dims_t["cutout_w_mm"] * 1e-3,
                cutout_h_m=dims_t["cutout_d_mm"] * 1e-3,
                n_tup=(0.0, 0.0, 1.0),
                d_c=d_c_rim,
                t_plate_m=t_rim,
                mat=al5052,
                areal_mass=areal_mass_rim,
                e_mem_eff=e_mem_r,
                k_shear_per_m=k_sh_r,
                k_normal_per_m=k_n_r,
                k_rot_per_m=k_rot_r,
                nodes=nodes,
                nmap=nmap,
                members=members,
                allow_gantry=allow_gantry,
                edge_subdiv=panel_mesh_n,
            )
            shells.extend(t_shells)
            springs.extend(t_springs)

            # Add 90-deg downward outer lip (25 mm drop) along all 4 outer perimeter edges sharing ring outer nodes
            lip_drop_m = dims_t["lip_depth_mm"] * 1e-3
            n_sub = max(2, int(panel_mesh_n))
            # Collect the 4 outer perimeter edges from the horizontal top ring nodes by coordinate
            outer_ring_nodes = [
                n for n in nodes if n.id.startswith("pan_top_rim_")
            ]
            lip_area_m2 = 0.0
            for edge_tag, axis_idx, target_val, n_out in (
                ("front", 1, 0.0, (0.0, -1.0, 0.0)),
                ("rear", 1, d, (0.0, 1.0, 0.0)),
                ("left", 0, 0.0, (-1.0, 0.0, 0.0)),
                ("right", 0, w, (1.0, 0.0, 0.0)),
            ):
                sort_idx = 0 if axis_idx == 1 else 1
                edge_nodes = sorted(
                    [n for n in outer_ring_nodes if abs(float(n.position_m[axis_idx]) - target_val) < 1e-4],
                    key=lambda n: float(n.position_m[sort_idx]),
                )
                if len(edge_nodes) < 2:
                    continue
                bot_ids: list[str] = []
                for idx_e, en in enumerate(edge_nodes):
                    pos_bot = en.position_m.copy()
                    pos_bot[2] -= lip_drop_m
                    bn_id = f"pan_top_rim_lip_{edge_tag}_{idx_e}"
                    bn = _b.StructuralNode(id=bn_id, position_m=pos_bot, role="panel")
                    nodes.append(bn)
                    nmap[bn_id] = bn
                    bot_ids.append(bn_id)
                for idx_e in range(len(edge_nodes) - 1):
                    n0, n1 = edge_nodes[idx_e].id, edge_nodes[idx_e + 1].id
                    n2, n3 = bot_ids[idx_e + 1], bot_ids[idx_e]
                    c3 = np.array([nmap[nid].position_m for nid in (n0, n1, n2, n3)])
                    cross = np.cross(c3[2] - c3[0], c3[3] - c3[1])
                    lip_area_m2 += 0.5 * float(np.linalg.norm(cross))
                    nids = (n0, n3, n2, n1) if float(np.dot(cross, np.asarray(n_out))) < 0.0 else (n0, n1, n2, n3)
                    shells.append(
                        _b.ShellPanelElement(
                            id=f"shell_top_rim_lip_{edge_tag}_{idx_e}",
                            bay="top_brace",
                            node_ids=nids,
                            material=al5052,
                            thickness_m=t_rim,
                            areal_mass_kg_m2=areal_mass_rim,
                            e_mem_h_n_m=e_mem_r,
                            normal_vec=n_out,
                        )
                    )
            top_mass_kg = ring_mass_kg + lip_area_m2 * areal_mass_rim
            top_is_shell = True
        elif top_mode == "rear_v_and_front_corners":
            l_arm = min(0.130, 0.28 * min(w, d))
            top_mass_kg = _add_flat_bar_brace_kit(
                id_prefix="brace_top_open",
                endpoints_m=[
                    ((0.5 * w, d, h), (0.0, 0.5 * d, h)),
                    ((0.5 * w, d, h), (w, 0.5 * d, h)),
                    ((l_arm, 0.0, h), (0.0, l_arm, h)),
                    ((w - l_arm, 0.0, h), (w, l_arm, h)),
                ],
                nodes=nodes,
                nmap=nmap,
                members=members,
                allow_gantry=allow_gantry,
            )
        elif top_mode == "corner_45_bars":
            l_arm = min(0.130, 0.28 * min(w, d))
            top_mass_kg = _add_flat_bar_brace_kit(
                id_prefix="brace_top_open",
                endpoints_m=[
                    ((l_arm, 0.0, h), (0.0, l_arm, h)),
                    ((w - l_arm, 0.0, h), (w, l_arm, h)),
                    ((l_arm, d, h), (0.0, d - l_arm, h)),
                    ((w - l_arm, d, h), (w, d - l_arm, h)),
                ],
                nodes=nodes,
                nmap=nmap,
                members=members,
                allow_gantry=allow_gantry,
            )

    # 2. Open-door Front Brace
    front_mass_kg = 0.0
    front_cost_usd = 0.0
    front_active = front_mode != "none"
    front_is_shell = False
    if front_active:
        front_entry = FRONT_BRACE_CATALOG.get(front_mode, FRONT_BRACE_CATALOG["none"])
        front_cost_usd = float(front_entry.get("cost_usd", 0.0))
        if front_mode == "cnc_portal_frame":
            _close_tslot_torsion(("top_front", "base_front", "col_fl", "col_fr"))
            dims_f = front_brace_dimensions_mm(spec, variant="cnc_portal_frame")
            e_mem_eff, k_shear_per_m, k_normal_per_m, k_rot_per_m = _plate_coupling_params(w, h)
            d_c = 0.5 * frame_prof.width_m + 0.5 * t_plate
            f_shells, f_springs, front_mass_kg = _add_open_ring_shell_plate(
                bay="front_brace",
                node_prefix="pan_front_brace",
                shell_prefix="shell_front_brace",
                cbush_prefix="cbush_front_brace",
                p00=nmap["b_fl"].position_m,
                p10=nmap["b_fr"].position_m,
                p01=nmap["t_fl"].position_m,
                p11=nmap["t_fr"].position_m,
                cutout_w_m=dims_f["cutout_w_mm"] * 1e-3,
                cutout_h_m=dims_f["cutout_h_mm"] * 1e-3,
                n_tup=(0.0, -1.0, 0.0),
                d_c=d_c,
                t_plate_m=t_plate,
                mat=al5052,
                areal_mass=areal_mass_5052,
                e_mem_eff=e_mem_eff,
                k_shear_per_m=k_shear_per_m,
                k_normal_per_m=k_normal_per_m,
                k_rot_per_m=k_rot_per_m,
                nodes=nodes,
                nmap=nmap,
                members=members,
                allow_gantry=allow_gantry,
                edge_subdiv=panel_mesh_n,
            )
            shells.extend(f_shells)
            springs.extend(f_springs)
            front_is_shell = True
        elif front_mode == "header_and_skirt":
            _close_tslot_torsion(("top_front", "base_front"))
            dims_f = front_brace_dimensions_mm(spec, variant="header_and_skirt")
            hdr_h_m = dims_f["header_height_mm"] * 1e-3
            skr_h_m = dims_f["skirt_height_mm"] * 1e-3
            e_mem_eff, k_shear_per_m, k_normal_per_m, k_rot_per_m = _plate_coupling_params(w, h)
            d_c = 0.5 * frame_prof.width_m + 0.5 * t_plate
            n_tup = (0.0, -1.0, 0.0)
            nvec = np.asarray(n_tup, dtype=float)
            off_nominal = d_c * nvec

            p_bfl = nmap["b_fl"].position_m
            p_bfr = nmap["b_fr"].position_m
            p_tfl = nmap["t_fl"].position_m
            p_tfr = nmap["t_fr"].position_m
            front_rails = (
                (p_bfl, p_bfr),
                (p_tfl, p_tfr),
                (p_bfl, p_tfl),
                (p_bfr, p_tfr),
            )
            nx_strip = max(4, panel_mesh_n)

            def _build_front_strip(
                *,
                node_prefix: str,
                shell_prefix: str,
                cbush_prefix: str,
                z0_m: float,
                z1_m: float,
                is_header: bool,
            ) -> float:
                bh = max(z1_m - z0_m, 1e-4)
                ny_strip = 1 if bh < 0.075 else 2
                p00 = np.array([0.0, 0.0, z0_m], dtype=float)
                p10 = np.array([w, 0.0, z0_m], dtype=float)
                p01 = np.array([0.0, 0.0, z1_m], dtype=float)
                p11 = np.array([w, 0.0, z1_m], dtype=float)

                grid = np.empty((ny_strip + 1, nx_strip + 1), dtype=object)
                for j in range(ny_strip + 1):
                    eta = j / ny_strip
                    for i in range(nx_strip + 1):
                        xi = i / nx_strip
                        p_frame = (
                            (1.0 - xi) * (1.0 - eta) * p00
                            + xi * (1.0 - eta) * p10
                            + xi * eta * p11
                            + (1.0 - xi) * eta * p01
                        )
                        p_shell = p_frame + off_nominal
                        sid = f"{node_prefix}_{j}_{i}"
                        node = _b.StructuralNode(id=sid, position_m=p_shell, role="panel")
                        nodes.append(node)
                        nmap[sid] = node
                        grid[j, i] = sid

                        is_perim = i in (0, nx_strip) or j in (0, ny_strip)
                        if is_perim:
                            rail_dist = min(
                                _point_to_segment_dist_m(p_frame, ra, rb) for ra, rb in front_rails
                            )
                            if rail_dist <= 0.005:
                                fid = _find_or_split_frame_node(
                                    nodes, nmap, members, p_frame, allow_gantry=allow_gantry
                                )
                                ds = 0.0
                                attached_horiz = (j == ny_strip) if is_header else (j == 0)
                                if attached_horiz:
                                    ds += (w / nx_strip) * (0.5 if i in (0, nx_strip) else 1.0)
                                if i in (0, nx_strip):
                                    ds += (bh / ny_strip) * (0.5 if j in (0, ny_strip) else 1.0)
                                actual_off = p_shell - nmap[fid].position_m
                                springs.append(
                                    _b.FastenerSpring(
                                        id=f"{cbush_prefix}_{j}_{i}",
                                        bay="front_brace",
                                        shell_node_id=sid,
                                        frame_node_id=fid,
                                        k_shear_n_m=k_shear_per_m * ds,
                                        k_normal_n_m=k_normal_per_m * ds,
                                        k_rot_nm_rad=k_rot_per_m * ds,
                                        normal_vec=n_tup,
                                        offset_m=(
                                            float(actual_off[0]),
                                            float(actual_off[1]),
                                            float(actual_off[2]),
                                        ),
                                    )
                                )

                for j in range(ny_strip):
                    for i in range(nx_strip):
                        n0 = str(grid[j, i])
                        n1 = str(grid[j, i + 1])
                        n2 = str(grid[j + 1, i + 1])
                        n3 = str(grid[j + 1, i])
                        c3 = np.array([nmap[nid].position_m for nid in (n0, n1, n2, n3)])
                        if float(np.dot(np.cross(c3[2] - c3[0], c3[3] - c3[1]), nvec)) < 0.0:
                            nids = (n0, n3, n2, n1)
                        else:
                            nids = (n0, n1, n2, n3)
                        shells.append(
                            _b.ShellPanelElement(
                                id=f"{shell_prefix}_{j}_{i}",
                                bay="front_brace",
                                node_ids=nids,
                                material=al5052,
                                thickness_m=t_plate,
                                areal_mass_kg_m2=areal_mass_5052,
                                e_mem_h_n_m=e_mem_eff,
                                normal_vec=n_tup,
                            )
                        )
                return w * bh * areal_mass_5052

            hdr_mass = _build_front_strip(
                node_prefix="pan_front_hdr",
                shell_prefix="shell_front_hdr",
                cbush_prefix="cbush_front_hdr",
                z0_m=h - hdr_h_m,
                z1_m=h,
                is_header=True,
            )
            skr_mass = _build_front_strip(
                node_prefix="pan_front_skr",
                shell_prefix="shell_front_skr",
                cbush_prefix="cbush_front_skr",
                z0_m=0.0,
                z1_m=skr_h_m,
                is_header=False,
            )
            front_mass_kg = hdr_mass + skr_mass
            front_is_shell = True
        elif front_mode == "bent_al_standoff_portal":
            # 2-piece press-brake bent 3.0 mm Al 5052-H32 10 mm-standoff mid-split U-portal:
            # monolithic upper & lower U-halves spliced at M=0 mid-column, 10 mm deeper side shrouds
            # clearing protruding Monolith AWD front motors in one unbroken flat plane, 45° upper/lower
            # haunches, and continuous 20 mm inward door-jamb flange.
            _close_tslot_torsion(("top_front", "base_front", "col_fl", "col_fr"))
            mat_bent = al5052
            dims_f = front_brace_dimensions_mm(spec, variant="bent_al_standoff_portal")
            t_b = dims_f["thickness_mm"] * 1e-3
            areal_mass_b = mat_bent.density_kg_m3 * t_b
            hdr_h_m = min(dims_f["header_height_mm"] * 1e-3, 0.45 * h)
            skr_h_m = min(dims_f["skirt_height_mm"] * 1e-3, 0.30 * h)
            shroud_front_m = dims_f["flange_width_mm"] * 1e-3
            shroud_side_m = dims_f["return_flange_mm"] * 1e-3
            standoff_m = dims_f.get("standoff_mm", 0.0) * 1e-3
            bridge_m = 0.0
            lip_m = dims_f["lip_depth_mm"] * 1e-3
            haunch_m = dims_f["haunch_mm"] * 1e-3
            pocket_w_m = 0.0
            pocket_h_m = 0.0
            use_motor_pockets = False
            use_mid_splice = True
            use_door_jamb = True
            use_top_hood = False

            e_mem_b, k_sh_b, k_n_b, k_rot_b = _plate_coupling_params(
                w, h, mat=mat_bent, thick_m=t_b, bolt_pitch_m=0.060
            )
            ext_w_m = frame_prof.width_m
            panel_t_eff = (
                spec.frame.panel_thickness_mm * 1e-3
                if (spec.frame.enclosed_panels and spec.frame.panel_mounting != "none")
                else 0.0
            )
            d_c_front = 0.5 * ext_w_m + 0.5 * t_b
            d_c_side = 0.5 * ext_w_m + panel_t_eff + 0.5 * t_b
            y_front = -(d_c_front + standoff_m)
            y_bridge = y_front - bridge_m
            y_side_back = y_front + shroud_side_m
            x_side_l = -d_c_side
            x_side_r = w + d_c_side
            x_in_l = (
                0.5 * ext_w_m
                if (use_motor_pockets or bridge_m > 0.0)
                else min(0.22 * w, max(0.5 * ext_w_m, shroud_front_m - 0.5 * ext_w_m))
            )
            x_in_r = w - x_in_l

            z_skr = min(skr_h_m, 0.32 * h)
            z_hdr = max(h - hdr_h_m, z_skr + 0.04)
            z_pocket_top = min(h - 0.022, z_hdr + pocket_h_m) if use_motor_pockets else z_hdr
            door_h = z_hdr - z_skr
            hn = min(haunch_m, 0.28 * door_h, 0.20 * (x_in_r - x_in_l))
            use_haunch = hn >= 0.015 and door_h > 2.4 * hn + 0.02
            use_top_haunch = use_haunch and not use_motor_pockets

            z_mid = round(0.5 * (z_skr + z_hdr), 6)
            z_pts_raw = [0.0, z_skr, z_hdr, h, z_mid]
            if z_skr > 0.085:
                z_pts_raw.append(0.5 * z_skr)
            if use_motor_pockets and (z_pocket_top > z_hdr + 0.01) and (h - z_pocket_top > 0.01):
                z_pts_raw.append(z_pocket_top)
            elif (h - z_hdr) > 0.085:
                z_pts_raw.append(0.5 * (z_hdr + h))
            if use_haunch:
                z_pts_raw.append(z_skr + hn)
                if use_top_haunch:
                    z_pts_raw.append(z_hdr - hn)
            z_stations = sorted({round(z, 6) for z in z_pts_raw})

            bent_area_m2 = 0.0

            def _add_bent_quad(
                qid: str,
                n0: str,
                n1: str,
                n2: str,
                n3: str,
                n_tup: tuple[float, float, float],
            ) -> None:
                nonlocal bent_area_m2
                nvec = np.asarray(n_tup, dtype=float)
                c3 = np.array([nmap[nid].position_m for nid in (n0, n1, n2, n3)])
                cross = np.cross(c3[2] - c3[0], c3[3] - c3[1])
                bent_area_m2 += 0.5 * float(np.linalg.norm(cross))
                if float(np.dot(cross, nvec)) < 0.0:
                    nids = (n0, n3, n2, n1)
                else:
                    nids = (n0, n1, n2, n3)
                shells.append(
                    _b.ShellPanelElement(
                        id=qid,
                        bay="front_brace",
                        node_ids=nids,
                        material=mat_bent,
                        thickness_m=t_b,
                        areal_mass_kg_m2=areal_mass_b,
                        e_mem_h_n_m=e_mem_b,
                        normal_vec=n_tup,
                    )
                )

            def _add_node(nid: str, pos: tuple[float, float, float]) -> str:
                node = _b.StructuralNode(id=nid, position_m=np.array(pos, dtype=float), role="panel")
                nodes.append(node)
                nmap[nid] = node
                return nid

            def _attach_cbush(
                cid: str,
                sid: str,
                p_frame: np.ndarray,
                ds: float,
                n_tup: tuple[float, float, float],
            ) -> None:
                fid = _find_or_split_frame_node(
                    nodes, nmap, members, p_frame, allow_gantry=allow_gantry
                )
                actual_off = nmap[sid].position_m - nmap[fid].position_m
                springs.append(
                    _b.FastenerSpring(
                        id=cid,
                        bay="front_brace",
                        shell_node_id=sid,
                        frame_node_id=fid,
                        k_shear_n_m=k_sh_b * ds,
                        k_normal_n_m=k_n_b * ds,
                        k_rot_nm_rad=k_rot_b * ds,
                        normal_vec=n_tup,
                        offset_m=(float(actual_off[0]), float(actual_off[1]), float(actual_off[2])),
                    )
                )

            def _attach_splice(
                cid: str, n_a: str, n_b: str, ds: float, n_tup: tuple[float, float, float]
            ) -> None:
                springs.append(
                    _b.FastenerSpring(
                        id=cid,
                        bay="front_brace",
                        shell_node_id=n_a,
                        frame_node_id=n_b,
                        k_shear_n_m=0.65 * k_sh_b * ds,
                        k_normal_n_m=0.65 * k_n_b * ds,
                        k_rot_nm_rad=0.45 * k_rot_b * ds,
                        normal_vec=n_tup,
                        offset_m=(0.0, 0.0, 0.0),
                    )
                )

            # 1) Left & Right 90-deg folded corner L-shrouds sharing vertical bend-line nodes c_k
            shroud_inner: dict[tuple[str, float], str] = {}
            shroud_corner: dict[tuple[str, float], str] = {}
            shroud_side_back: dict[tuple[str, float], str] = {}
            for side, x_c, x_in, x_fr, side_n in (
                ("l", x_side_l, x_in_l, 0.0, (-1.0, 0.0, 0.0)),
                ("r", x_side_r, x_in_r, w, (1.0, 0.0, 0.0)),
            ):
                c_ids: list[str] = []
                f_ids: list[str] = []
                s_ids: list[str] = []
                jamb_map: dict[int, str] = {}
                for k, zk in enumerate(z_stations):
                    cid_n = _add_node(f"pan_front_shroud_{side}_c_{k}", (x_c, y_front, zk))
                    fid_n = _add_node(f"pan_front_shroud_{side}_f_{k}", (x_in, y_front, zk))
                    sid_n = _add_node(f"pan_front_shroud_{side}_s_{k}", (x_c, y_side_back, zk))
                    c_ids.append(cid_n)
                    f_ids.append(fid_n)
                    s_ids.append(sid_n)
                    shroud_inner[(side, zk)] = fid_n
                    shroud_corner[(side, zk)] = cid_n
                    shroud_side_back[(side, zk)] = sid_n

                    in_door = (zk >= round(z_skr, 6) - 1e-6) and (zk <= round(z_hdr, 6) + 1e-6)
                    if use_door_jamb and in_door:
                        jamb_map[k] = _add_node(
                            f"pan_front_shroud_{side}_j_{k}", (x_in, y_front + lip_m, zk)
                        )

                    ds_z = 0.0
                    if k > 0:
                        ds_z += 0.5 * (z_stations[k] - z_stations[k - 1])
                    if k < len(z_stations) - 1:
                        ds_z += 0.5 * (z_stations[k + 1] - z_stations[k])
                    p_col = np.array([x_fr, 0.0, zk], dtype=float)
                    _attach_cbush(f"cbush_front_shroud_{side}_f_{k}", cid_n, p_col, ds_z, (0.0, -1.0, 0.0))
                    _attach_cbush(f"cbush_front_shroud_{side}_s_{k}", sid_n, p_col, ds_z, side_n)

                c_ids_hi = list(c_ids)
                f_ids_hi = list(f_ids)
                s_ids_hi = list(s_ids)
                jamb_map_hi = dict(jamb_map)
                mid_k = z_stations.index(z_mid) if use_mid_splice else -1
                if mid_k > 0:
                    c_ids_hi[mid_k] = _add_node(f"pan_front_shroud_{side}_c_midhi", (x_c, y_front, z_mid))
                    f_ids_hi[mid_k] = _add_node(f"pan_front_shroud_{side}_f_midhi", (x_in, y_front, z_mid))
                    s_ids_hi[mid_k] = _add_node(f"pan_front_shroud_{side}_s_midhi", (x_c, y_side_back, z_mid))
                    _attach_splice(f"cbush_front_mid_{side}_c", c_ids[mid_k], c_ids_hi[mid_k], 0.030, (0.0, -1.0, 0.0))
                    _attach_splice(f"cbush_front_mid_{side}_f", f_ids[mid_k], f_ids_hi[mid_k], 0.030, (0.0, -1.0, 0.0))
                    _attach_splice(f"cbush_front_mid_{side}_s", s_ids[mid_k], s_ids_hi[mid_k], 0.030, side_n)
                    if mid_k in jamb_map:
                        jamb_map_hi[mid_k] = _add_node(
                            f"pan_front_shroud_{side}_j_midhi", (x_in, y_front + lip_m, z_mid)
                        )
                        _attach_splice(f"cbush_front_mid_{side}_j", jamb_map[mid_k], jamb_map_hi[mid_k], 0.020, side_n)

                for k in range(len(z_stations) - 1):
                    z0, z1 = z_stations[k], z_stations[k + 1]
                    is_mid_seg = (z0 >= round(z_skr, 6) - 1e-6) and (z1 <= round(z_hdr, 6) + 1e-6)
                    use_hi = mid_k > 0 and (k >= mid_k)
                    cc = c_ids_hi if use_hi else c_ids
                    ff = f_ids_hi if use_hi else f_ids
                    ss = s_ids_hi if use_hi else s_ids
                    jm = jamb_map_hi if use_hi else jamb_map
                    _add_bent_quad(
                        f"shell_front_shroud_{side}_f_{k}",
                        cc[k],
                        ff[k],
                        ff[k + 1],
                        cc[k + 1],
                        (0.0, -1.0, 0.0),
                    )
                    _add_bent_quad(
                        f"shell_front_shroud_{side}_s_{k}",
                        ss[k],
                        cc[k],
                        cc[k + 1],
                        ss[k + 1],
                        side_n,
                    )
                    if use_door_jamb and is_mid_seg and (k in jm) and ((k + 1) in jm):
                        j_norm = (1.0, 0.0, 0.0) if side == "l" else (-1.0, 0.0, 0.0)
                        _add_bent_quad(
                            f"shell_front_shroud_{side}_j_{k}",
                            ff[k],
                            jm[k],
                            jm[k + 1],
                            ff[k + 1],
                            j_norm,
                        )

            # 2) Upper Header (flat, 10mm standoff, or 22mm forward-stepped Z-bridge) & Lower Skirt
            if use_motor_pockets:
                x_hdr_in = [x_in_l, x_in_l + pocket_w_m, 0.5 * (x_in_l + x_in_r), x_in_r - pocket_w_m, x_in_r]
            elif use_haunch:
                x_hdr_in = [x_in_l, x_in_l + hn, 0.5 * (x_in_l + x_in_r), x_in_r - hn, x_in_r]
            else:
                x_hdr_in = [x_in_l + (x_in_r - x_in_l) * i / 4.0 for i in range(5)]

            if use_haunch:
                x_skr_in = [x_in_l, x_in_l + hn, 0.5 * (x_in_l + x_in_r), x_in_r - hn, x_in_r]
            else:
                x_skr_in = [x_in_l + (x_in_r - x_in_l) * i / 4.0 for i in range(5)]

            z_hdr_band = [z for z in z_stations if z >= round(z_hdr, 6) - 1e-9]
            z_skr_band = [z for z in z_stations if z <= round(z_skr, 6) + 1e-9]

            # Build Upper Header
            nx_h = len(x_hdr_in)
            hdr_grid: list[list[str | None]] = []
            hdr_y = y_bridge if bridge_m > 0.0 else y_front
            skip_pkt = use_motor_pockets and len(z_hdr_band) >= 3
            for j, zj in enumerate(z_hdr_band):
                row_h: list[str | None] = []
                for i, xi in enumerate(x_hdr_in):
                    if skip_pkt and j == 0 and i in (0, nx_h - 1):
                        row_h.append(None)
                        continue
                    if bridge_m > 0.0:
                        nid = _add_node(f"pan_front_shdr_{j}_{i}", (xi, hdr_y, zj))
                    elif i == 0:
                        nid = shroud_inner[("l", zj)]
                    elif i == nx_h - 1:
                        nid = shroud_inner[("r", zj)]
                    else:
                        nid = _add_node(f"pan_front_shdr_{j}_{i}", (xi, hdr_y, zj))
                        if j == len(z_hdr_band) - 1:
                            ds_x = 0.5 * (x_hdr_in[i] - x_hdr_in[i - 1]) + 0.5 * (x_hdr_in[i + 1] - x_hdr_in[i])
                            _attach_cbush(
                                f"cbush_front_shdr_{i}",
                                nid,
                                np.array([xi, 0.0, zj], dtype=float),
                                ds_x,
                                (0.0, -1.0, 0.0),
                            )
                    row_h.append(nid)
                hdr_grid.append(row_h)

            for j in range(len(z_hdr_band) - 1):
                for i in range(nx_h - 1):
                    if skip_pkt and j == 0 and i in (0, nx_h - 2):
                        continue
                    n0, n1, n2, n3 = hdr_grid[j][i], hdr_grid[j][i + 1], hdr_grid[j + 1][i + 1], hdr_grid[j + 1][i]
                    if n0 and n1 and n2 and n3:
                        _add_bent_quad(f"shell_front_shdr_{j}_{i}", n0, n1, n2, n3, (0.0, -1.0, 0.0))

            if bridge_m > 0.0:
                for j in range(len(z_hdr_band) - 1):
                    zj0, zj1 = z_hdr_band[j], z_hdr_band[j + 1]
                    _add_bent_quad(
                        f"shell_front_br_step_l_{j}",
                        shroud_inner[("l", zj0)],
                        hdr_grid[j][0],
                        hdr_grid[j + 1][0],
                        shroud_inner[("l", zj1)],
                        (-1.0, 0.0, 0.0),
                    )
                    _add_bent_quad(
                        f"shell_front_br_step_r_{j}",
                        hdr_grid[j][-1],
                        shroud_inner[("r", zj0)],
                        shroud_inner[("r", zj1)],
                        hdr_grid[j + 1][-1],
                        (1.0, 0.0, 0.0),
                    )
                top_step_rear: list[str] = []
                for i, xi in enumerate(x_hdr_in):
                    if i == 0:
                        rn = shroud_inner[("l", z_hdr_band[-1])]
                    elif i == nx_h - 1:
                        rn = shroud_inner[("r", z_hdr_band[-1])]
                    else:
                        rn = _add_node(f"pan_front_br_top_rear_{i}", (xi, y_front, h))
                        ds_x = 0.5 * (x_hdr_in[i] - x_hdr_in[i - 1]) + 0.5 * (x_hdr_in[i + 1] - x_hdr_in[i])
                        _attach_cbush(
                            f"cbush_front_br_top_{i}",
                            rn,
                            np.array([xi, 0.0, h], dtype=float),
                            ds_x,
                            (0.0, -1.0, 0.0),
                        )
                    top_step_rear.append(rn)
                for i in range(nx_h - 1):
                    _add_bent_quad(
                        f"shell_front_br_top_step_{i}",
                        hdr_grid[-1][i],
                        hdr_grid[-1][i + 1],
                        top_step_rear[i + 1],
                        top_step_rear[i],
                        (0.0, 0.0, 1.0),
                    )
            else:
                top_step_rear = [nid or "" for nid in hdr_grid[-1]]

            lip_i_start = 1 if skip_pkt else 0
            lip_i_end = (nx_h - 2) if skip_pkt else (nx_h - 1)
            hdr_lip_nodes: dict[int, str] = {}
            for i in range(lip_i_start, lip_i_end + 1):
                hdr_lip_nodes[i] = _add_node(
                    f"pan_front_shdr_lip_{i}", (x_hdr_in[i], y_front + lip_m, z_hdr_band[0])
                )
            for i in range(lip_i_start, lip_i_end):
                e0, e1 = hdr_grid[0][i], hdr_grid[0][i + 1]
                if e0 and e1:
                    _add_bent_quad(
                        f"shell_front_shdr_lip_{i}",
                        e0,
                        e1,
                        hdr_lip_nodes[i + 1],
                        hdr_lip_nodes[i],
                        (0.0, 0.0, -1.0),
                    )
            hdr_bot_edge = [nid or "" for nid in hdr_grid[0]]

            # Optional 3D Closed-Box Corner Hood (top return flange bolted to top_front + rear closing web)
            if use_top_hood:
                z_top_flange = h + 0.5 * ext_w_m + 0.5 * t_b
                y_hood_back = 0.5 * ext_w_m + 0.015
                hood_x = [x_side_l] + x_hdr_in + [x_side_r]
                hood_front_n = [shroud_corner[("l", h)]] + top_step_rear + [shroud_corner[("r", h)]]
                hood_back_n: list[str] = []
                for idx, xi in enumerate(hood_x):
                    bn = _add_node(f"pan_front_hood_back_{idx}", (xi, y_hood_back, z_top_flange))
                    hood_back_n.append(bn)
                    ds_x = 0.0
                    if idx > 0:
                        ds_x += 0.5 * (hood_x[idx] - hood_x[idx - 1])
                    if idx < len(hood_x) - 1:
                        ds_x += 0.5 * (hood_x[idx + 1] - hood_x[idx])
                    x_fr_clamp = min(max(xi, 0.0), w)
                    _attach_cbush(
                        f"cbush_front_hood_top_{idx}",
                        bn,
                        np.array([x_fr_clamp, 0.0, h], dtype=float),
                        ds_x,
                        (0.0, 0.0, 1.0),
                    )
                for idx in range(len(hood_x) - 1):
                    _add_bent_quad(
                        f"shell_front_hood_top_{idx}",
                        hood_front_n[idx],
                        hood_front_n[idx + 1],
                        hood_back_n[idx + 1],
                        hood_back_n[idx],
                        (0.0, 0.0, 1.0),
                    )
                _add_bent_quad(
                    "shell_front_hood_side_l",
                    shroud_side_back[("l", h)],
                    shroud_corner[("l", h)],
                    hood_back_n[0],
                    _add_node("pan_front_hood_side_l_b", (x_side_l, y_side_back, z_top_flange)),
                    (-1.0, 0.0, 0.0),
                )
                _add_bent_quad(
                    "shell_front_hood_side_r",
                    shroud_corner[("r", h)],
                    shroud_side_back[("r", h)],
                    _add_node("pan_front_hood_side_r_b", (x_side_r, y_side_back, z_top_flange)),
                    hood_back_n[-1],
                    (1.0, 0.0, 0.0),
                )
                if not skip_pkt:
                    for i in range(lip_i_start, lip_i_end):
                        _add_bent_quad(
                            f"shell_front_box_back_{i}",
                            hdr_lip_nodes[i],
                            hdr_lip_nodes[i + 1],
                            hood_back_n[i + 2],
                            hood_back_n[i + 1],
                            (0.0, 1.0, 0.0),
                        )

            # Build Lower Skirt
            nx_s = len(x_skr_in)
            skr_grid: list[list[str]] = []
            for j, zj in enumerate(z_skr_band):
                row_s: list[str] = []
                for i, xi in enumerate(x_skr_in):
                    if i == 0:
                        nid = shroud_inner[("l", zj)]
                    elif i == nx_s - 1:
                        nid = shroud_inner[("r", zj)]
                    else:
                        nid = _add_node(f"pan_front_sskr_{j}_{i}", (xi, y_front, zj))
                        if j == 0:
                            ds_x = 0.5 * (x_skr_in[i] - x_skr_in[i - 1]) + 0.5 * (x_skr_in[i + 1] - x_skr_in[i])
                            _attach_cbush(
                                f"cbush_front_sskr_{i}",
                                nid,
                                np.array([xi, 0.0, zj], dtype=float),
                                ds_x,
                                (0.0, -1.0, 0.0),
                            )
                    row_s.append(nid)
                skr_grid.append(row_s)

            for j in range(len(z_skr_band) - 1):
                for i in range(nx_s - 1):
                    _add_bent_quad(
                        f"shell_front_sskr_{j}_{i}",
                        skr_grid[j][i],
                        skr_grid[j][i + 1],
                        skr_grid[j + 1][i + 1],
                        skr_grid[j + 1][i],
                        (0.0, -1.0, 0.0),
                    )
            skr_lip_nodes: list[str] = [
                _add_node(f"pan_front_sskr_lip_{i}", (x_skr_in[i], y_front + lip_m, z_skr_band[-1]))
                for i in range(nx_s)
            ]
            for i in range(nx_s - 1):
                _add_bent_quad(
                    f"shell_front_sskr_lip_{i}",
                    skr_grid[-1][i],
                    skr_grid[-1][i + 1],
                    skr_lip_nodes[i + 1],
                    skr_lip_nodes[i],
                    (0.0, 0.0, 1.0),
                )
            skr_top_edge = list(skr_grid[-1])

            # 3) 45-deg haunched corner gusset webs (bottom always; top when AWD motor pockets aren't active)
            if use_haunch:
                z_sk_hi = round(z_skr + hn, 6)
                hbl = _add_node("pan_front_haunch_bl", (x_in_l + 0.62 * hn, y_front, z_skr + 0.62 * hn))
                _add_bent_quad(
                    "shell_front_haunch_bl",
                    shroud_inner[("l", round(z_skr, 6))],
                    skr_top_edge[1],
                    hbl,
                    shroud_inner[("l", z_sk_hi)],
                    (0.0, -1.0, 0.0),
                )
                hbr = _add_node("pan_front_haunch_br", (x_in_r - 0.62 * hn, y_front, z_skr + 0.62 * hn))
                _add_bent_quad(
                    "shell_front_haunch_br",
                    shroud_inner[("r", round(z_skr, 6))],
                    shroud_inner[("r", z_sk_hi)],
                    hbr,
                    skr_top_edge[-2],
                    (0.0, -1.0, 0.0),
                )
                if use_top_haunch:
                    z_hd_lo = round(z_hdr - hn, 6)
                    htl = _add_node("pan_front_haunch_tl", (x_in_l + 0.62 * hn, y_front, z_hdr - 0.62 * hn))
                    _add_bent_quad(
                        "shell_front_haunch_tl",
                        shroud_inner[("l", round(z_hdr, 6))],
                        shroud_inner[("l", z_hd_lo)],
                        htl,
                        hdr_bot_edge[1],
                        (0.0, -1.0, 0.0),
                    )
                    htr = _add_node("pan_front_haunch_tr", (x_in_r - 0.62 * hn, y_front, z_hdr - 0.62 * hn))
                    _add_bent_quad(
                        "shell_front_haunch_tr",
                        shroud_inner[("r", round(z_hdr, 6))],
                        hdr_bot_edge[-2],
                        htr,
                        shroud_inner[("r", z_hd_lo)],
                        (0.0, -1.0, 0.0),
                    )

            front_mass_kg = bent_area_m2 * areal_mass_b
            front_is_shell = True
        elif front_mode == "corner_45_bars":
            l_arm = min(0.120, 0.26 * min(w, h))
            front_mass_kg = _add_flat_bar_brace_kit(
                id_prefix="brace_front_open",
                endpoints_m=[
                    ((l_arm, 0.0, 0.0), (0.0, 0.0, l_arm)),
                    ((w - l_arm, 0.0, 0.0), (w, 0.0, l_arm)),
                    ((l_arm, 0.0, h), (0.0, 0.0, h - l_arm)),
                    ((w - l_arm, 0.0, h), (w, 0.0, h - l_arm)),
                ],
                nodes=nodes,
                nmap=nmap,
                members=members,
                allow_gantry=allow_gantry,
            )

    return {
        "shells": shells,
        "springs": springs,
        "top_brace_mass_kg": top_mass_kg,
        "top_brace_cost_usd": top_cost_usd,
        "top_brace_active": top_active,
        "top_brace_is_shell": top_is_shell,
        "front_brace_mass_kg": front_mass_kg,
        "front_brace_cost_usd": front_cost_usd,
        "front_brace_active": front_active,
        "front_brace_is_shell": front_is_shell,
    }

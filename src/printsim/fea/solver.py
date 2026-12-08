"""Static 3D Finite Element Analysis solver for gravity and peak acceleration loads."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu, spsolve

from printsim.fea.beam3d import (
    GlobalSystem,
    apply_inertia_relief,
    register_shared_global_system,
    shared_global_system,
    element_internal_force_envelope,
)
from printsim.fea.shell_mitc4 import mitc4_shell_von_mises_mpa
from printsim.fea.toolhead_parts import (
    compute_printer_part_fields,
    compute_static_toolhead_parts,
    compute_toolhead_part_fields,
    hotend_stiffness_advice,
)
from printsim.geometry.builder import (
    AssemblyModel,
    StructuralMember,
    resolve_toolhead_hardware_accessories,
)
from printsim.schema import get_material, get_profile

_PANEL_SPACER_BAYS: frozenset[str] = frozenset(
    {
        "rear",
        "rear_low",
        "rear_top",
        "left",
        "left_low",
        "left_top",
        "right",
        "right_low",
        "right_top",
        "top",
    }
)


def _is_pseudo_profile_member(member: StructuralMember) -> bool:
    """Return True for stiffness-calibrated virtual links whose M*c/I is not physical stress."""
    if member.material.density_kg_m3 < 1.0:
        return True
    if member.id in ("toolhead_mount", "toolhead_mount_upper", "nozzle_stem"):
        return True
    if member.id.startswith(("car_link_", "eff_link_", "panel_shear_")):
        return True
    if member.profile.id in (
        "toolhead_mount_profile",
        "nozzle_stem_profile",
        "delta_rigid_link_profile",
    ):
        return True
    return member.role == "bed" and member.profile.id.startswith("bed_")


def classify_part_group(member_id: str, role: str = "") -> tuple[str, str]:
    """Map internal split member/bay IDs to clean physical ``(group_id, label)`` pairs."""
    mid = member_id.strip()
    if mid.startswith(("col_fl", "col_fr")):
        return "front_frame_columns", "Front Frame Columns"
    if mid.startswith(("col_rl", "col_rr")):
        return "rear_frame_columns", "Rear Frame Columns"
    if mid.startswith("col_"):
        return "frame_columns", "Frame Vertical Columns"
    if mid.startswith("z_col_"):
        return "z_gantry_uprights", "Z-Axis Gantry Uprights"
    if mid.startswith("z_joint"):
        return "z_gantry_joints", "Z-Axis Gantry Joints"
    if mid.startswith("tower_") or role == "tower":
        return "delta_towers", "Delta Vertical Towers"
    if mid.startswith("arm_"):
        return "delta_arms", "Delta Diagonal Arms"
    if mid.startswith(("x_gantry", "x_beam")):
        return "x_gantry_beam", "Moving X-Gantry Beam"
    if mid.startswith(("y_rail", "gantry_y")):
        return "y_axis_rail_beams", "Y-Axis Rail Beams"
    if mid.startswith(("toolhead_mount", "nozzle_stem")):
        return "toolhead_mount", "Toolhead & Nozzle Mount"
    if mid.startswith(("bed_", "z_bed", "z_rod_brg_")):
        return "bed_support", "Bed Support & Z Arms"
    if mid.startswith("panel_shear_"):
        if "left" in mid or "right" in mid:
            return "side_panels", "Left & Right Enclosure Panels"
        if "rear" in mid:
            return "rear_panel", "Rear Enclosure Panel"
        if "top" in mid:
            return "top_panel", "Top Enclosure Panel"
        return "enclosure_panels", "Enclosure Shear Panels"
    if mid.startswith(("brace_", "diag_", "bay_flatpack_", "flatpack_")):
        return "frame_bracing", "Frame Diagonal Bracing"
    if mid.startswith(("bay_left", "bay_right")):
        return "side_panels", "Left & Right Enclosure Panels"
    if mid.startswith("bay_rear"):
        return "rear_panel", "Rear Enclosure Panel"
    if mid.startswith(("bay_top_brace", "top_brace")):
        return "top_brace", "Top Open-Center Brace"
    if mid.startswith(("bay_front_brace", "front_brace")):
        return "front_brace", "Front Open-Door Brace"
    if mid.startswith("bay_top"):
        return "top_panel", "Top Enclosure Panel"
    if mid.startswith(("bay_backbone", "backbone")):
        return "trident_backbone", "Clee Trident Backbone Plate"
    if mid.startswith(
        ("top_", "bot_", "base_", "g_front", "g_rear", "g_left", "g_right", "gantry_rear_bar", "portal_top")
    ):
        return "frame_perimeter_beams", "Frame Perimeter Beams"

    if role == "rail":
        return "y_axis_rail_beams", "Y-Axis Rail Beams"
    if role == "gantry":
        return "x_gantry_beam", "Moving X-Gantry Beam"
    if role == "brace":
        return "frame_bracing", "Frame Diagonal Bracing"
    if role == "bed":
        return "bed_support", "Bed Support & Z Arms"
    if role == "toolhead":
        return "toolhead_mount", "Toolhead & Nozzle Mount"
    if role == "panel" or mid.startswith("bay_"):
        return "enclosure_panels", "Enclosure Panels"
    if role == "frame":
        return "frame_perimeter_beams", "Frame Perimeter Beams"
    return mid, mid.replace("_", " ").title()


@dataclass
class MemberStressResult:
    member_id: str
    role: str
    axial_force_n: float
    max_bending_moment_nm: float
    von_mises_mpa: float
    yield_mpa: float
    safety_factor: float
    utilization: float  # von_mises / yield
    governing_accel_xy: tuple[float, float] | None = None


@dataclass
class ShellStressResult:
    id: str
    bay: str
    node_ids: tuple[str, str, str, str]
    von_mises_mpa: float
    governing_accel_xy: tuple[float, float] | None = None


@dataclass
class PanelSpacerStressResult:
    """Recovered FEA stress, shear slip, normal deflection & safety factor for one panel spacer CBUSH."""

    spring_id: str
    bay: str
    frame_node_id: str
    shell_node_id: str
    mode: str
    von_mises_mpa: float
    shear_stress_mpa: float
    normal_stress_mpa: float
    shear_slip_um: float
    normal_deflection_um: float
    safety_factor: float


@dataclass
class StaticFEAResult:
    """Results from multi-case static FEA (gravity, peak X accel, peak Y accel, combined)."""

    gravity_sag_toolhead_um: float
    accel_deflection_x_um: float
    accel_deflection_y_um: float
    combined_max_deflection_um: float
    toolhead_stiffness_x_n_per_mm: float
    toolhead_stiffness_y_n_per_mm: float
    toolhead_stiffness_z_n_per_mm: float
    max_von_mises_mpa: float
    min_safety_factor: float
    peak_inertial_force_x_n: float
    peak_inertial_force_y_n: float
    structural_flex_x_um: float = 0.0
    structural_flex_y_um: float = 0.0
    beam_center_deflection_um: float = 0.0
    nozzle_twist_amplification_pct: float = 0.0
    nozzle_twist_angle_mrad: float = 0.0
    nozzle_absolute_deflection_um: float = 0.0
    bed_deflection_um: float = 0.0
    panel_max_von_mises_mpa: float = 0.0
    nodal_displacements_mm: dict[str, list[float]] = field(default_factory=dict)
    nodal_displacements_x_mm: dict[str, list[float]] = field(default_factory=dict)
    nodal_displacements_y_mm: dict[str, list[float]] = field(default_factory=dict)
    nodal_displacements_xy_mm: dict[str, list[float]] = field(default_factory=dict)
    # Node rotation vectors [rx, ry, rz] (mrad, right-hand rule about +X/+Y/+Z) for the same four
    # load cases as the displacement maps above. The Studio uses them to roll the X-carriage block
    # and the toolhead bolted to it as one body instead of guessing an angle from two node positions.
    nodal_rotations_mrad: dict[str, list[float]] = field(default_factory=dict)
    nodal_rotations_x_mrad: dict[str, list[float]] = field(default_factory=dict)
    nodal_rotations_y_mrad: dict[str, list[float]] = field(default_factory=dict)
    nodal_rotations_xy_mrad: dict[str, list[float]] = field(default_factory=dict)
    member_stresses: list[MemberStressResult] = field(default_factory=list)
    shell_panel_stresses: list[ShellStressResult] = field(default_factory=list)
    spacer_max_stress_mpa: float = 0.0
    spacer_max_shear_um: float = 0.0
    spacer_strain_energy_pct: float = 0.0
    panel_spacer_stresses: list[PanelSpacerStressResult] = field(default_factory=list)
    superelement_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    peak_stress_part_label: str = ""
    top_flex_explanation: str = ""
    toolhead_flex_breakdown: dict[str, Any] = field(default_factory=dict)
    toolhead_parts: list[dict[str, Any]] = field(default_factory=list)
    toolhead_part_fields: dict[str, dict[str, Any]] = field(default_factory=dict)
    part_fields: dict[str, dict[str, Any]] = field(default_factory=dict)
    belt_span_tensions: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        return {
            "gravity_sag_toolhead_um": round(self.gravity_sag_toolhead_um, 2),
            "accel_deflection_x_um": round(self.accel_deflection_x_um, 2),
            "accel_deflection_y_um": round(self.accel_deflection_y_um, 2),
            "structural_flex_x_um": round(
                self.structural_flex_x_um if self.structural_flex_x_um > 0.0 else self.accel_deflection_x_um,
                2,
            ),
            "structural_flex_y_um": round(
                self.structural_flex_y_um if self.structural_flex_y_um > 0.0 else self.accel_deflection_y_um,
                2,
            ),
            "combined_max_deflection_um": round(self.combined_max_deflection_um, 2),
            "nozzle_absolute_deflection_um": round(self.nozzle_absolute_deflection_um, 2),
            "bed_deflection_um": round(self.bed_deflection_um, 2),
            "beam_center_deflection_um": round(self.beam_center_deflection_um, 2),
            "nozzle_twist_amplification_pct": round(self.nozzle_twist_amplification_pct, 1),
            "nozzle_twist_angle_mrad": round(self.nozzle_twist_angle_mrad, 3),
            "toolhead_stiffness_x_n_per_mm": round(self.toolhead_stiffness_x_n_per_mm, 2),
            "toolhead_stiffness_y_n_per_mm": round(self.toolhead_stiffness_y_n_per_mm, 2),
            "toolhead_stiffness_z_n_per_mm": round(self.toolhead_stiffness_z_n_per_mm, 2),
            "max_von_mises_mpa": round(self.max_von_mises_mpa, 3),
            "panel_max_von_mises_mpa": round(self.panel_max_von_mises_mpa, 3),
            "min_safety_factor": round(min(self.min_safety_factor, 999.0), 2),
            "peak_inertial_force_x_n": round(self.peak_inertial_force_x_n, 2),
            "peak_inertial_force_y_n": round(self.peak_inertial_force_y_n, 2),
            "peak_stress_part_label": self.peak_stress_part_label,
            "top_flex_explanation": self.top_flex_explanation,
            "toolhead_flex_breakdown": self.toolhead_flex_breakdown,
            "toolhead_parts": self.toolhead_parts,
            "toolhead_part_fields": self.toolhead_part_fields,
            "part_fields": self.part_fields,
            "nodal_displacements_mm": self.nodal_displacements_mm,
            "nodal_displacements_x_mm": self.nodal_displacements_x_mm,
            "nodal_displacements_y_mm": self.nodal_displacements_y_mm,
            "nodal_displacements_xy_mm": self.nodal_displacements_xy_mm,
            "nodal_rotations_mrad": self.nodal_rotations_mrad,
            "nodal_rotations_x_mrad": self.nodal_rotations_x_mrad,
            "nodal_rotations_y_mrad": self.nodal_rotations_y_mrad,
            "nodal_rotations_xy_mrad": self.nodal_rotations_xy_mrad,
            "member_stresses": [
                {
                    "member_id": ms.member_id,
                    "role": ms.role,
                    "axial_force_n": round(ms.axial_force_n, 2),
                    "max_bending_moment_nm": round(ms.max_bending_moment_nm, 3),
                    "von_mises_mpa": round(ms.von_mises_mpa, 3),
                    "yield_mpa": round(ms.yield_mpa, 1),
                    "safety_factor": round(min(ms.safety_factor, 999.0), 2),
                    "utilization": round(ms.utilization, 4),
                    "governing_accel_xy": list(ms.governing_accel_xy) if ms.governing_accel_xy else None,
                }
                for ms in self.member_stresses
            ],
            "shell_panel_stresses": [
                {
                    "id": s.id,
                    "bay": s.bay,
                    "node_ids": list(s.node_ids),
                    "von_mises_mpa": round(s.von_mises_mpa, 3),
                    "governing_accel_xy": list(s.governing_accel_xy) if s.governing_accel_xy else None,
                }
                for s in self.shell_panel_stresses
            ],
            "spacer_max_stress_mpa": round(self.spacer_max_stress_mpa, 4),
            "spacer_max_shear_um": round(self.spacer_max_shear_um, 3),
            "spacer_strain_energy_pct": round(self.spacer_strain_energy_pct, 3),
            "panel_spacer_stresses": [
                {
                    "spring_id": ps.spring_id,
                    "bay": ps.bay,
                    "frame_node_id": ps.frame_node_id,
                    "shell_node_id": ps.shell_node_id,
                    "mode": ps.mode,
                    "von_mises_mpa": round(ps.von_mises_mpa, 4),
                    "shear_stress_mpa": round(ps.shear_stress_mpa, 4),
                    "normal_stress_mpa": round(ps.normal_stress_mpa, 4),
                    "shear_slip_um": round(ps.shear_slip_um, 3),
                    "normal_deflection_um": round(ps.normal_deflection_um, 3),
                    "safety_factor": round(min(ps.safety_factor, 999.0), 2),
                }
                for ps in self.panel_spacer_stresses
            ],
            "superelement_metrics": self.superelement_metrics,
            "belt_span_tensions": self.belt_span_tensions,
        }


def shared_factorized_solver(system: GlobalSystem):
    """Return the factorized static solver for ``system``, building it at most once."""
    return system.cached(
        "factorized_solver",
        lambda: _build_factorized_solver(system.K, system.free_dofs, system=system),
    )


def _build_factorized_solver(
    K: np.ndarray,
    free_dofs: list[int],
    system: GlobalSystem | None = None,
):
    """Pre-factor K_ff once for fast multi-loadcase static solves.

    When ``system`` is given, the symmetrized ``K_ff`` and its SuperLU factorization are taken
    from (and stored in) the shared :class:`GlobalSystem` cache.
    """
    n_dof = K.shape[0]
    if not free_dofs:
        return lambda F: np.zeros(n_dof, dtype=float)
    if system is not None:
        K_ff = system.reduced_stiffness()
    else:
        K_ff = 0.5 * (K[np.ix_(free_dofs, free_dofs)] + K[np.ix_(free_dofs, free_dofs)].T)

    if len(free_dofs) > 250:
        try:
            lu = system.reduced_stiffness_lu() if system is not None else splu(csc_matrix(K_ff))

            def _solve_sparse(F: np.ndarray) -> np.ndarray:
                u = np.zeros(n_dof, dtype=float)
                u[free_dofs] = lu.solve(F[free_dofs])
                return u

            return _solve_sparse
        except RuntimeError:
            if system is not None:
                system.store("stiffness_regularized", True)
            reg = 1e-6 * max(float(np.max(np.diag(K_ff))), 1.0)
            lu = splu(csc_matrix(K_ff + reg * np.eye(len(free_dofs))))

            def _solve_sparse_reg(F: np.ndarray) -> np.ndarray:
                u = np.zeros(n_dof, dtype=float)
                u[free_dofs] = lu.solve(F[free_dofs])
                return u

            return _solve_sparse_reg

    try:
        c_fac = cho_factor(K_ff, check_finite=False)

        def _solve_chol(F: np.ndarray) -> np.ndarray:
            u = np.zeros(n_dof, dtype=float)
            u[free_dofs] = cho_solve(c_fac, F[free_dofs], check_finite=False)
            return u

        return _solve_chol
    except np.linalg.LinAlgError:
        if system is not None:
            system.store("stiffness_regularized", True)
        reg = 1e-6 * max(float(np.max(np.diag(K_ff))), 1.0)
        K_reg = K_ff + reg * np.eye(len(free_dofs))

        def _solve_reg(F: np.ndarray) -> np.ndarray:
            u = np.zeros(n_dof, dtype=float)
            u[free_dofs] = solve(K_reg, F[free_dofs])
            return u

        return _solve_reg


def _solve_linear_system(K: np.ndarray, F: np.ndarray, free_dofs: list[int]) -> np.ndarray:
    u = np.zeros(K.shape[0], dtype=float)
    if not free_dofs:
        return u
    K_ff = K[np.ix_(free_dofs, free_dofs)]
    F_f = F[free_dofs]
    if len(free_dofs) > 250:
        try:
            u[free_dofs] = spsolve(csc_matrix(K_ff), F_f)
            return u
        except RuntimeError:
            pass
    # Small Tikhonov regularization only if near-singular (e.g., unconstrained custom truss)
    try:
        u_f = solve(K_ff, F_f, assume_a="pos")
    except np.linalg.LinAlgError:
        reg = 1e-6 * np.max(np.diag(K_ff))
        u_f = solve(K_ff + reg * np.eye(len(free_dofs)), F_f)
    u[free_dofs] = u_f
    return u


def build_inertial_load_vectors(
    assembly: AssemblyModel,
    node_idx: dict[str, int],
    n_dof: int,
    accel_m_s2: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Build peak X and Y inertial load vectors with physical CoG/nozzle mass splitting.

    Matches ``modal.py``'s ``m_cog_lumped / (m_cog_lumped + m_noz_lumped)`` partition so the
    cantilevered nozzle/hotend mass loads ``nozzle_stem`` in both static FEA and adjoint sensitivities.
    """
    th_idx = node_idx[assembly.toolhead_node_id]
    cog_id = (
        assembly.toolhead_cog_node_id
        if assembly.toolhead_cog_node_id in node_idx
        else assembly.toolhead_node_id
    )
    noz_id = (
        assembly.nozzle_node_id
        if assembly.nozzle_node_id in node_idx
        else assembly.toolhead_node_id
    )
    cog_idx = node_idx[cog_id]
    noz_idx = node_idx[noz_id]
    has_explicit_cog = cog_idx != th_idx
    bed_idx = node_idx.get(assembly.bed_node_id) if assembly.bed_node_id else None

    m_cog_lumped = max(float(assembly.nodes[cog_idx].lumped_mass_kg), 0.0)
    m_noz_lumped = (
        max(float(assembly.nodes[noz_idx].lumped_mass_kg), 0.0)
        if noz_idx != cog_idx
        else 0.0
    )
    if noz_idx != cog_idx and (m_cog_lumped + m_noz_lumped) > 1e-9:
        noz_inertia_frac = m_noz_lumped / (m_cog_lumped + m_noz_lumped)
        cog_inertia_frac = 1.0 - noz_inertia_frac
    else:
        noz_inertia_frac = 0.0
        cog_inertia_frac = 1.0

    cog_z_m = assembly.spec.toolhead.cog_offset_mm[2] * 1e-3
    f_inertial_x = assembly.x_moving_mass_kg * accel_m_s2
    f_inertial_y = assembly.y_moving_mass_kg * accel_m_s2

    F_x = np.zeros(n_dof, dtype=float)
    F_x[6 * cog_idx + 0] = f_inertial_x * cog_inertia_frac
    if noz_inertia_frac > 0.0:
        F_x[6 * noz_idx + 0] += f_inertial_x * noz_inertia_frac
    if not has_explicit_cog:
        F_x[6 * th_idx + 4] = f_inertial_x * cog_inertia_frac * cog_z_m

    F_y = np.zeros(n_dof, dtype=float)
    if assembly.spec.architecture == "cartesian_bedslinger":
        if bed_idx is not None:
            F_y[6 * bed_idx + 1] = -f_inertial_y
    elif assembly.spec.architecture == "delta":
        F_y[6 * cog_idx + 1] = f_inertial_y * cog_inertia_frac
        if noz_inertia_frac > 0.0:
            F_y[6 * noz_idx + 1] += f_inertial_y * noz_inertia_frac
        if not has_explicit_cog:
            F_y[6 * th_idx + 3] = -f_inertial_y * cog_inertia_frac * cog_z_m
    else:
        th_share = min(
            1.0,
            max(0.0, assembly.toolhead_moving_mass_kg / max(assembly.y_moving_mass_kg, 1e-6)),
        )
        other_gantry = [
            gid
            for gid in assembly.gantry_node_ids
            if gid != assembly.toolhead_node_id and gid in node_idx
        ]
        if other_gantry:
            F_y[6 * cog_idx + 1] = f_inertial_y * th_share * cog_inertia_frac
            if noz_inertia_frac > 0.0:
                F_y[6 * noz_idx + 1] += f_inertial_y * th_share * noz_inertia_frac
            if not has_explicit_cog:
                F_y[6 * th_idx + 3] = -f_inertial_y * th_share * cog_inertia_frac * cog_z_m
            rem = f_inertial_y * (1.0 - th_share) / len(other_gantry)
            for gid in other_gantry:
                F_y[6 * node_idx[gid] + 1] += rem
        else:
            F_y[6 * cog_idx + 1] = f_inertial_y * cog_inertia_frac
            if noz_inertia_frac > 0.0:
                F_y[6 * noz_idx + 1] += f_inertial_y * noz_inertia_frac
            if not has_explicit_cog:
                F_y[6 * th_idx + 3] = -f_inertial_y * cog_inertia_frac * cog_z_m

    return F_x, F_y, f_inertial_x, f_inertial_y


def solve_static_fea(
    assembly: AssemblyModel,
    accel_mm_s2: float | None = None,
    system: GlobalSystem | None = None,
    part_fields: bool = True,
) -> StaticFEAResult:
    """Run static 3D frame FEA under gravity and peak toolhead acceleration loads.

    Pass a pre-assembled ``system`` (``assemble_global_system(assembly)``) to share the global
    matrices and ``K_ff`` factorization with the modal and sensitivity solvers.
    ``part_fields=False`` skips the per-part 3D flex/stress fields (``part_fields`` and
    ``toolhead_part_fields`` stay empty): for callers that only read scalar results.
    """
    if system is None:
        system = shared_global_system(assembly)
    else:
        register_shared_global_system(assembly, system)
    K, _, F_grav, node_idx, free_dofs = system.as_tuple()
    n_dof = K.shape[0]
    th_idx = node_idx[assembly.toolhead_node_id]
    th_dof = 6 * th_idx
    cog_id = (
        assembly.toolhead_cog_node_id
        if assembly.toolhead_cog_node_id in node_idx
        else assembly.toolhead_node_id
    )
    noz_id = (
        assembly.nozzle_node_id
        if assembly.nozzle_node_id in node_idx
        else assembly.toolhead_node_id
    )
    cog_idx = node_idx[cog_id]
    cog_dof = 6 * cog_idx
    noz_idx = node_idx[noz_id]
    noz_dof = 6 * noz_idx
    has_explicit_cog = cog_idx != th_idx
    bed_idx = node_idx.get(assembly.bed_node_id) if assembly.bed_node_id else None
    has_bed = bed_idx is not None
    bed_dof = 6 * bed_idx if bed_idx is not None else -1
    feet_springs = [sp for sp in assembly.fastener_springs if sp.bay == "feet"]
    has_feet = bool(feet_springs)

    nmap_fea = assembly.node_map
    r_th = nmap_fea[assembly.toolhead_node_id].position_m
    r_cog = nmap_fea[cog_id].position_m
    junc_id = "toolhead_chassis" if "toolhead_chassis" in node_idx else cog_id
    junc_dof = 6 * node_idx[junc_id]
    r_junc = nmap_fea[junc_id].position_m
    r_noz = nmap_fea[noz_id].position_m
    r_bed = (
        nmap_fea[assembly.bed_node_id].position_m
        if has_bed and assembly.bed_node_id
        else np.zeros(3, dtype=float)
    )
    dr_noz_bed = r_noz - r_bed
    dr_th_bed = r_th - r_bed

    def _bed_wp_disp(u_vec: np.ndarray, dr: np.ndarray) -> np.ndarray:
        if not has_bed:
            return np.zeros(3, dtype=float)
        u_b = u_vec[bed_dof : bed_dof + 3]
        if has_feet:
            return u_b + np.cross(u_vec[bed_dof + 3 : bed_dof + 6], dr)
        return u_b

    def _rel_disp_vec(u_vec: np.ndarray) -> np.ndarray:
        u_noz = u_vec[noz_dof : noz_dof + 3]
        if has_bed:
            return u_noz - _bed_wp_disp(u_vec, dr_noz_bed)
        return u_noz

    def _non_cancelling_flex_um(u_vec: np.ndarray) -> float:
        """Stage-decomposed inertial flex (um) preventing static frame-vs-toolhead sign cancellation.

        Equals ``||_rel_disp_vec(u_vec)|| * 1e6`` identically whenever frame/carriage sway and
        nozzle-overhang pitch act in the same direction, while preventing top-heavy toolheads
        (e.g. StealthBurner/EVA3 pitching opposite to +Y frame sway) from rewarding a flexier frame.
        """
        if noz_dof == th_dof:
            return float(np.linalg.norm(_rel_disp_vec(u_vec))) * 1e6
        u_th = u_vec[th_dof : th_dof + 3]
        u_noz = u_vec[noz_dof : noz_dof + 3]
        d_fg = u_th - _bed_wp_disp(u_vec, dr_th_bed)
        d_th = u_noz - u_th
        if has_bed and has_feet:
            d_th = d_th - np.cross(u_vec[bed_dof + 3 : bed_dof + 6], r_noz - r_th)
        return float(np.linalg.norm(np.abs(d_fg) + np.abs(d_th))) * 1e6

    accel_m_s2 = (
        accel_mm_s2 if accel_mm_s2 is not None else assembly.spec.kinematics.max_accel_mm_s2
    ) * 1e-3

    solve_rhs = shared_factorized_solver(system)

    # 1. Gravity sag case (nozzle relative to bed)
    u_grav = solve_rhs(F_grav)
    grav_sag_um = abs(float(_rel_disp_vec(u_grav)[2])) * 1e6

    # 2. Unit load compliance probing across structural loop (+1 N nozzle / -1 N bed in X, Y, Z)
    def _probe_stiffness(axis: int) -> tuple[float, tuple[float, float, float]]:
        f_unit = np.zeros(n_dof, dtype=float)
        f_unit[noz_dof + axis] = 1.0
        if has_bed:
            f_unit[bed_dof + axis] = -1.0
            if has_feet:
                # _bed_wp_disp reads translation at the nozzle work point. A unit
                # reaction there exerts both force and moment at the bed node.
                f_unit[bed_dof + 3 : bed_dof + 6] = np.cross(dr_noz_bed, f_unit[bed_dof : bed_dof + 3])
        u_unit = solve_rhs(f_unit)
        u_wp_noz = _bed_wp_disp(u_unit, dr_noz_bed)
        u_th = u_unit[th_dof : th_dof + 3]
        th_th = u_unit[th_dof + 3 : th_dof + 6]
        u_junc = u_unit[junc_dof : junc_dof + 3]
        th_junc = u_unit[junc_dof + 3 : junc_dof + 6]
        u_noz = u_unit[noz_dof : noz_dof + 3]

        p_th_at_noz = u_th + np.cross(th_th, r_noz - r_th)
        p_junc_at_noz = u_junc + np.cross(th_junc, r_noz - r_junc)

        d1 = max(0.0, float((p_th_at_noz - u_wp_noz)[axis]))
        d2 = max(0.0, float((p_junc_at_noz - p_th_at_noz)[axis]))
        d3 = max(0.0, float((u_noz - p_junc_at_noz)[axis]))
        rel_disp = float((u_noz - u_wp_noz)[axis])
        disp_mm = abs(rel_disp) * 1e3
        return 1.0 / max(disp_mm, 1e-9), (d1, d2, d3)

    stiff_x, (c1_x, c2_x, c3_x) = _probe_stiffness(0)
    stiff_y, (c1_y, c2_y, c3_y) = _probe_stiffness(1)
    stiff_z, _ = _probe_stiffness(2)

    c1_xy = c1_x + c1_y
    c2_xy = c2_x + c2_y
    c3_xy = c3_x + c3_y
    c_xy_tot = max(c1_xy + c2_xy + c3_xy, 1e-18)
    pct_rail = 100.0 * c1_xy / c_xy_tot
    pct_car = 100.0 * c2_xy / c_xy_tot
    pct_hot = 100.0 * c3_xy / c_xy_tot
    dom_flex_source = max(
        (("rail_xbeam", pct_rail), ("carriage_body", pct_car), ("hotend_nozzle", pct_hot)),
        key=lambda item: item[1],
    )[0]
    stage_stiff = assembly.toolhead_stage_stiffnesses_n_per_mm
    has_superelements = any(
        se.category in ("toolheads", "hotends", "assemblies")
        for se in getattr(assembly, "superelements", ())
    )
    hotend_k_fallback = (
        (2.0 / max(c3_xy, 1e-12)) * 1e-3
        if (has_superelements and c3_xy > 1e-12)
        else assembly.spec.toolhead.hotend.structural_stiffness_n_per_mm
    )
    body_k_fallback = (
        (2.0 / max(c2_xy, 1e-12)) * 1e-3
        if (has_superelements and c2_xy > 1e-12)
        else 0.0
    )
    hotend_k_val = float(stage_stiff.get("hotend_total_n_per_mm", hotend_k_fallback))
    body_k_val = float(stage_stiff.get("body_n_per_mm", body_k_fallback))
    car_mount_k_val = float(stage_stiff.get("carriage_mount_n_per_mm", 0.0))
    rail_car_k_val = float(stage_stiff.get("rail_carriage_n_per_mm", car_mount_k_val))
    backplate_k_val = float(stage_stiff.get("backplate_only_n_per_mm", 0.0))

    pct_rail_r = round(pct_rail, 2)
    pct_car_r = round(pct_car, 2)
    pct_hot_r = round(100.0 - pct_rail_r - pct_car_r, 2)

    c_rail_car = (1.0 / rail_car_k_val) if rail_car_k_val > 1e-9 else 0.0
    c_backplate = (1.0 / backplate_k_val) if backplate_k_val > 1e-9 else 0.0
    c_body_s = (1.0 / body_k_val) if body_k_val > 1e-9 else 0.0
    c_stage12_sum = c_rail_car + c_backplate + c_body_s
    rail_car_frac = (
        min(1.0, max(0.0, c_rail_car / c_stage12_sum))
        if (c_stage12_sum > 1e-18 and c_rail_car > 0.0)
        else 0.0
    )
    rail_carriage_pct = round(pct_car_r * rail_car_frac, 2)
    toolhead_body_pct = round(pct_car_r - rail_carriage_pct, 2)

    acc = resolve_toolhead_hardware_accessories(assembly.spec)
    eff_cog_mm = [round(float(v), 2) for v in acc["effective_cog_offset_mm"]]
    nozzle_drop_mm = round(abs(float(assembly.spec.toolhead.nozzle_offset_mm[2])), 1)
    assembled_mass_g = round(float(acc["effective_total_mass_g"]), 1)

    spec_th = assembly.spec.toolhead
    spec_gan = assembly.spec.gantry
    is_delta_arch = assembly.spec.architecture == "delta"
    has_th_se = any(se.id == "toolhead_mount" for se in getattr(assembly, "superelements", ()))
    # Stage stiffnesses shown beside the shares are the ones the solve REALISED, so the four stages
    # combine in series to the tip stiffness. The catalogue stage values (`stage_stiff`) are
    # reference numbers at a fixed lever; the beam chain built from them is 1.5-2.2x stiffer on a
    # compact lumped toolhead, which let delta_racer report a machine stiffer than its own stages.
    # `stage_stiff` still decides how the carriage+body compliance splits between rail and body.
    def _realised_k_n_per_mm(c_xy: float) -> float | None:
        return (2.0 / c_xy) * 1e-3 if c_xy > 1e-9 * c_xy_tot else None

    k_tip_n_per_mm = (2.0 / max(c_xy_tot, 1e-12)) * 1e-3
    k_xbeam_real = _realised_k_n_per_mm(c1_xy)
    k_rail_car_real = _realised_k_n_per_mm(c2_xy * rail_car_frac)
    k_body_real = _realised_k_n_per_mm(c2_xy * (1.0 - rail_car_frac))
    k_hotend_real = _realised_k_n_per_mm(c3_xy)
    k_xbeam_val = round(k_xbeam_real, 1) if k_xbeam_real is not None else None
    k_rail_car_disp = round(k_rail_car_real, 1) if k_rail_car_real is not None else None
    k_body_stage_disp = round(k_body_real, 1) if k_body_real is not None else None
    k_hotend_disp = round(k_hotend_real, 1) if k_hotend_real is not None else None

    elastic_sub_causes: list[dict[str, Any]] = [
        {
            "id": "x_beam",
            "label": "Delta Arms & Towers" if is_delta_arch else "X-Beam & Frame Loop",
            "share_pct": pct_rail_r,
            "stiffness_n_per_mm": k_xbeam_val,
            "detail": (
                f"{k_xbeam_val:,.0f} N/mm · {spec_gan.x_beam_profile} ({spec_gan.x_beam_material})"
                if k_xbeam_val is not None
                else f"{spec_gan.x_beam_profile} ({spec_gan.x_beam_material})"
            ),
            "action_hint": (
                "Stiffen X-beam profile, use torsional ±45° CF / Al extrusion, or add rail backer."
                if pct_rail_r >= 20.0
                else "Gantry & frame loop flex is well controlled."
            ),
        },
        {
            "id": "rail_carriage",
            "label": "Effector Joint" if is_delta_arch else "Linear Rail Carriage (Hertzian)",
            "share_pct": rail_carriage_pct,
            "stiffness_n_per_mm": k_rail_car_disp,
            "detail": (
                (
                    f"{k_rail_car_disp:,.0f} N/mm · {spec_gan.x_rail_profile} "
                    f"{spec_gan.rail_block_type}-block ({spec_gan.effective_x_rail_preload}, {spec_gan.rail_quality})"
                )
                if (not is_delta_arch and k_rail_car_disp is not None)
                else (
                    f"{k_rail_car_disp:,.0f} N/mm · Delta effector joint"
                    if k_rail_car_disp is not None
                    else "Linear carriage ball-raceway contact"
                )
            ),
            "action_hint": (
                "Increase rail preload (ZA/ZB), use an H-block, precision grade, or dual X rails."
                if rail_carriage_pct >= 15.0
                else "Linear rail carriage contact is already stiff."
            ),
        },
        {
            "id": "toolhead_body",
            "label": "Toolhead Chassis (CAD)" if has_th_se else "Toolhead Body & Backplate",
            "share_pct": toolhead_body_pct,
            "stiffness_n_per_mm": k_body_stage_disp,
            "detail": (
                f"{k_body_stage_disp:,.0f} N/mm · {spec_th.effective_body_material}"
                if k_body_stage_disp is not None
                else str(spec_th.effective_body_material)
            ),
            "action_hint": (
                "Upgrade body/backplate to CNC Aluminum or SLM Ti, or increase wall/plate thickness."
                if toolhead_body_pct >= 15.0
                else "Toolhead chassis & backplate flex is minor."
            ),
        },
        {
            "id": "hotend_nozzle",
            "label": "Hotend & Nozzle Neck",
            "share_pct": pct_hot_r,
            "stiffness_n_per_mm": k_hotend_disp,
            "detail": (
                f"{k_hotend_disp:,.0f} N/mm · {spec_th.hotend.name}"
                if k_hotend_disp is not None
                else str(spec_th.hotend.name)
            ),
            "action_hint": (
                hotend_stiffness_advice(assembly.spec)
                if pct_hot_r >= 15.0
                else "Hotend & nozzle neck is stiff."
            ),
        },
    ]
    elastic_sub_causes.sort(key=lambda item: float(item["share_pct"]), reverse=True)
    sub_causes = elastic_sub_causes + [
        {
            "id": "cog_mass",
            "label": "Toolhead Mass, CoG & Nozzle Drop",
            "share_pct": 0.0,
            "stiffness_n_per_mm": None,
            "detail": (
                f"{assembled_mass_g:.1f} g assembled · "
                f"CoG ({eff_cog_mm[0]:+.1f}, {eff_cog_mm[1]:+.1f}, {eff_cog_mm[2]:+.1f}) mm · "
                f"Nozzle drop {nozzle_drop_mm:.1f} mm"
            ),
            "action_hint": (
                "Shorten nozzle drop, tuck CoG closer to the rail, or shed mass to cut pitch torque."
                if (assembled_mass_g > 220.0 or abs(eff_cog_mm[1]) > 15.0 or nozzle_drop_mm > 50.0)
                else "Compact low-overhang packaging keeps inertial pitch torque low."
            ),
        }
    ]

    toolhead_flex_breakdown: dict[str, Any] = {
        "rail_and_xbeam_pct": pct_rail_r,
        "carriage_and_body_pct": pct_car_r,
        "hotend_and_nozzle_pct": pct_hot_r,
        "rail_carriage_pct": rail_carriage_pct,
        "toolhead_body_pct": toolhead_body_pct,
        "effective_tip_stiffness_n_per_mm": round(k_tip_n_per_mm, 2),
        # Realised by the solve (see above); a stage with no measurable share keeps its catalogue value.
        # `carriage_mount_stiffness_n_per_mm` stays the catalogue Stage 1 value (rail carriage +
        # backplate at the reference lever): it has no share of its own to be realised against.
        "hotend_stiffness_n_per_mm": round(k_hotend_real if k_hotend_real is not None else hotend_k_val, 2),
        "carriage_mount_stiffness_n_per_mm": round(car_mount_k_val, 2),
        "rail_carriage_stiffness_n_per_mm": round(
            k_rail_car_real if k_rail_car_real is not None else rail_car_k_val, 2
        ),
        "body_stiffness_n_per_mm": round(k_body_real if k_body_real is not None else body_k_val, 2),
        "dominant_flex_source": dom_flex_source,
        "effective_cog_offset_mm": eff_cog_mm,
        "nozzle_drop_mm": nozzle_drop_mm,
        "assembled_mass_g": assembled_mass_g,
        "sub_causes": sub_causes,
    }

    # 3. Peak inertial loads applied across toolhead_cog and nozzle_tip (+ gantry / moving bed)
    F_x, F_y, f_inertial_x, f_inertial_y = build_inertial_load_vectors(
        assembly, node_idx, n_dof, accel_m_s2
    )
    if has_feet and assembly.spec.frame.feet_type == "suspended_lines":
        # Overhead suspension lines attach at the top corners next to the gantry; a raw static
        # solve exits 100% of the shear through the top lines without loading the frame columns.
        # Balance F_x / F_y with exact d'Alembert inertia relief so the frame reacts as a free body.
        F_x_solve = np.zeros(n_dof, dtype=float)
        F_y_solve = np.zeros(n_dof, dtype=float)
        F_x_solve[free_dofs] = apply_inertia_relief(assembly, system, F_x[free_dofs])
        F_y_solve[free_dofs] = apply_inertia_relief(assembly, system, F_y[free_dofs])
    else:
        F_x_solve = F_x
        F_y_solve = F_y
    u_x = solve_rhs(F_x_solve)
    defl_x_um = float(np.linalg.norm(_rel_disp_vec(u_x))) * 1e6
    struct_flex_x_um = _non_cancelling_flex_um(u_x)
    u_y = solve_rhs(F_y_solve)
    defl_y_um = float(np.linalg.norm(_rel_disp_vec(u_y))) * 1e6
    struct_flex_y_um = _non_cancelling_flex_um(u_y)

    # 4. Belt-induced frame preload (true CoreXY belt routing: self-equilibrating, sum F = 0, sum M = 0)
    # Neither 2WD nor AWD CoreXY runs a belt across the open front door (g_fl <-> g_fr).
    # Belt spans run along: rear bar (g_rl <-> g_rr), left/right Y rails (g_fl <-> y_car_l <-> g_rl),
    # and the moving X gantry beam (y_car_l <-> y_car_r), with equal forward/backward Y tensions
    # cancelling to 0 net Y force on y_car_l / y_car_r.
    F_belt = np.zeros(n_dof, dtype=float)
    if assembly.spec.architecture == "corexy":
        from printsim.fea.components import belt_operating_pretension_n

        t0 = belt_operating_pretension_n(assembly.spec)
        mismatch_frac = float(assembly.spec.effective_belt_tension_mismatch_pct) * 0.01
        delta_t = t0 * mismatch_frac
        # Stacked CoreXY A/B belt planes (vertical separation dz_belt = belt_width + 3 mm flange gap,
        # fore/aft XY-joint idler-boss offset dy_idler = 14 mm). Even at equal A/B tension T0, the
        # upper/lower Y-belt spans create a self-equilibrating twisting moment Mx = +-T0 * dz_belt
        # on the left/right XY-joints; A/B tension mismatch adds pitch My and yaw racking Mz.
        dz_belt = (float(assembly.spec.gantry.belt.width_mm) + 3.0) * 1e-3
        dy_idler = 0.014
        mx_stack = t0 * dz_belt
        my_mismatch = 0.5 * delta_t * dz_belt
        mz_mismatch = delta_t * dy_idler

        # Apply belt tension at the physical CAD pulley/motor shaft nodes (pulley_*) when present
        # so the 3D CAD motor mounts & front idlers bend/twist under belt preload while transmitting
        # the exact self-equilibrating load into the frame corners g_*.
        belt_loads = [
            ("pulley_rl" if "pulley_rl" in node_idx else "g_rl", +2.0 * t0, -2.0 * t0, 0.0, 0.0, 0.0),
            ("pulley_rr" if "pulley_rr" in node_idx else "g_rr", -2.0 * t0, -2.0 * t0, 0.0, 0.0, 0.0),
            ("pulley_fl" if "pulley_fl" in node_idx else "g_fl", 0.0, +2.0 * t0, 0.0, 0.0, 0.0),
            ("pulley_fr" if "pulley_fr" in node_idx else "g_fr", 0.0, +2.0 * t0, 0.0, 0.0, 0.0),
        ]
        # Split XY-joint idler belt preload & eccentric stacked-belt moments 50/50 across y_car_* and
        # x_beam_* when x_beam_* is present so both the XY-joint body and Y-carriage bearing flex.
        if "x_beam_l" in node_idx and "x_beam_r" in node_idx:
            belt_loads.extend(
                [
                    ("y_car_l", +t0, 0.0, +0.5 * mx_stack, +0.5 * my_mismatch, +0.5 * mz_mismatch),
                    ("x_beam_l", +t0, 0.0, +0.5 * mx_stack, +0.5 * my_mismatch, +0.5 * mz_mismatch),
                    ("y_car_r", -t0, 0.0, -0.5 * mx_stack, -0.5 * my_mismatch, -0.5 * mz_mismatch),
                    ("x_beam_r", -t0, 0.0, -0.5 * mx_stack, -0.5 * my_mismatch, -0.5 * mz_mismatch),
                ]
            )
        else:
            belt_loads.extend(
                [
                    ("y_car_l", +2.0 * t0, 0.0, +mx_stack, +my_mismatch, +mz_mismatch),
                    ("y_car_r", -2.0 * t0, 0.0, -mx_stack, -my_mismatch, -mz_mismatch),
                ]
            )
        for nid, fx, fy, mx, my, mz in belt_loads:
            if nid in node_idx:
                bi = 6 * node_idx[nid]
                F_belt[bi + 0] += fx
                F_belt[bi + 1] += fy
                F_belt[bi + 3] += mx
                F_belt[bi + 4] += my
                F_belt[bi + 5] += mz
    elif assembly.spec.architecture == "box_cartesian":
        # Box Cartesian: two independent straight Y side loops (g_fl <-> g_rl, g_fr <-> g_rr)
        # plus one straight X loop compressing the X gantry beam (y_car_l <-> y_car_r).
        # Self-equilibrating with zero CoreXY stacked-plane twist moment.
        from printsim.fea.components import belt_operating_pretension_n

        t0_x = (
            0.0
            if assembly.spec.gantry.x_drive_kind == "linear_motor"
            else belt_operating_pretension_n(assembly.spec, axis="X")
        )
        t0_y = (
            0.0
            if assembly.spec.gantry.y_drive_kind == "linear_motor"
            else belt_operating_pretension_n(assembly.spec, axis="Y")
        )
        for nid, fx, fy in (
            ("g_fl", 0.0, +2.0 * t0_y),
            ("g_rl", 0.0, -2.0 * t0_y),
            ("g_fr", 0.0, +2.0 * t0_y),
            ("g_rr", 0.0, -2.0 * t0_y),
            ("y_car_l", +2.0 * t0_x, 0.0),
            ("y_car_r", -2.0 * t0_x, 0.0),
        ):
            if nid in node_idx:
                bi = 6 * node_idx[nid]
                F_belt[bi + 0] += fx
                F_belt[bi + 1] += fy
    u_belt = solve_rhs(F_belt)

    # 5. Combined worst-case envelope (gravity + belt preload + peak unit-circle XY acceleration)
    s_diag = math.sqrt(0.5)
    accel_dirs = (
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (s_diag, s_diag),
        (s_diag, -s_diag),
        (-s_diag, s_diag),
        (-s_diag, -s_diag),
    )
    u_base = u_grav + u_belt
    u_comb = u_base + u_x
    best_peak = -1.0
    u_xy_comb = u_x.copy()
    best_xy_peak = -1.0
    combined_cases = np.empty((n_dof, len(accel_dirs)))
    for case, (sx, sy) in enumerate(accel_dirs):
        cand_xy = sx * u_x + sy * u_y
        cand = u_base + cand_xy
        combined_cases[:, case] = cand
        peak = float(np.linalg.norm(_rel_disp_vec(cand)))
        if peak > best_peak:
            best_peak = peak
            u_comb = cand
        xy_peak = float(np.linalg.norm(_rel_disp_vec(cand_xy)))
        if xy_peak > best_xy_peak:
            best_xy_peak = xy_peak
            u_xy_comb = cand_xy

    def _to_disp_map(u_vec: np.ndarray) -> dict[str, list[float]]:
        return {
            node.id: [round(float(v) * 1e3, 6) for v in u_vec[6 * i : 6 * i + 3]]
            for i, node in enumerate(assembly.nodes)
        }

    nodal_disp_mm = _to_disp_map(u_comb)
    nodal_disp_x_mm = _to_disp_map(u_x)
    nodal_disp_y_mm = _to_disp_map(u_y)
    nodal_disp_xy_mm = _to_disp_map(u_xy_comb)

    def _to_rot_map(u_vec: np.ndarray) -> dict[str, list[float]]:
        return {
            node.id: [round(float(v) * 1e3, 6) for v in u_vec[6 * i + 3 : 6 * i + 6]]
            for i, node in enumerate(assembly.nodes)
        }

    nodal_rot_mrad = _to_rot_map(u_comb)
    nodal_rot_x_mrad = _to_rot_map(u_x)
    nodal_rot_y_mrad = _to_rot_map(u_y)
    nodal_rot_xy_mrad = _to_rot_map(u_xy_comb)

    combined_nozzle_um = float(np.linalg.norm(_rel_disp_vec(u_comb))) * 1e6
    u_th_rel = u_comb[th_dof : th_dof + 3] - (
        _bed_wp_disp(u_comb, dr_th_bed) if has_bed else 0.0
    )
    beam_center_um = float(np.linalg.norm(u_th_rel)) * 1e6
    nozzle_twist_amp_pct = ((combined_nozzle_um / max(beam_center_um, 1e-6)) - 1.0) * 100.0
    nozzle_twist_angle_mrad = float(np.hypot(u_comb[noz_dof + 3], u_comb[noz_dof + 4])) * 1e3
    nozzle_abs_um = float(np.linalg.norm(u_comb[noz_dof : noz_dof + 3])) * 1e6
    if has_bed and has_feet:
        feet_idx_list = sorted(
            {node_idx[sp.frame_node_id] for sp in feet_springs if sp.frame_node_id in node_idx}
        )
        u_bed_raw = u_comb[bed_dof : bed_dof + 3]
        if len(feet_idx_list) >= 3:
            p_feet = np.array([assembly.nodes[fi].position_m for fi in feet_idx_list], dtype=float)
            p_mean = np.mean(p_feet, axis=0)
            u_feet = np.array([u_comb[6 * fi : 6 * fi + 3] for fi in feet_idx_list], dtype=float)
            a_rows = []
            b_rows = []
            for dp, uv in zip(p_feet - p_mean, u_feet):
                dx, dy, dz = float(dp[0]), float(dp[1]), float(dp[2])
                c_mat = np.array(
                    [[0.0, dz, -dy], [-dz, 0.0, dx], [dy, -dx, 0.0]],
                    dtype=float,
                )
                a_rows.append(np.hstack([np.eye(3, dtype=float), c_mat]))
                b_rows.append(uv)
            a_ls = np.vstack(a_rows)
            b_ls = np.concatenate(b_rows)
            rig_x, _, _, _ = np.linalg.lstsq(a_ls, b_ls, rcond=None)
            u_bed_rigid = rig_x[:3] + np.cross(rig_x[3:], r_bed - p_mean)
            bed_defl_um = float(np.linalg.norm(u_bed_raw - u_bed_rigid)) * 1e6
        elif feet_idx_list:
            u_feet_mean = np.mean(
                [u_comb[6 * fi : 6 * fi + 3] for fi in feet_idx_list], axis=0
            )
            bed_defl_um = float(np.linalg.norm(u_bed_raw - u_feet_mean)) * 1e6
        else:
            bed_defl_um = float(np.linalg.norm(u_bed_raw)) * 1e6
    else:
        bed_defl_um = float(np.linalg.norm(u_comb[bed_dof : bed_dof + 3])) * 1e6 if has_bed else 0.0

    # Element stress recovery (exclude stiffness-calibrated pseudo-profile virtual links from envelope)
    member_stresses: list[MemberStressResult] = []
    real_member_stresses: list[MemberStressResult] = []
    max_vm = 0.0
    min_sf = float("inf")
    for member, (dofs, *_) in zip(assembly.members, system.member_blocks):
        i0 = node_idx[member.start_id]
        i1 = node_idx[member.end_id]
        p0 = assembly.nodes[i0].position_m
        p1 = assembly.nodes[i1].position_m
        case, res = element_internal_force_envelope(
            member, p0, p1, combined_cases[dofs], include_gravity=True
        )
        yield_mpa = member.material.yield_strength_pa * 1e-6
        util = res["von_mises_mpa"] / max(yield_mpa, 1e-6)
        ms = MemberStressResult(
            member_id=member.id,
            role=member.role,
            axial_force_n=res["axial_force_n"],
            max_bending_moment_nm=res["max_bending_moment_nm"],
            von_mises_mpa=res["von_mises_mpa"],
            yield_mpa=yield_mpa,
            safety_factor=res["safety_factor"],
            utilization=util,
            governing_accel_xy=accel_dirs[case],
        )
        member_stresses.append(ms)
        if not _is_pseudo_profile_member(member):
            real_member_stresses.append(ms)
            max_vm = max(max_vm, res["von_mises_mpa"])
            min_sf = min(min_sf, res["safety_factor"])

    # 2D MITC4 Shell panel stress recovery
    shell_panel_stresses: list[ShellStressResult] = []
    panel_max_vm = 0.0
    for shell, (dofs, *_) in zip(assembly.shell_elements, system.shell_blocks):
        n_indices = [node_idx[nid] for nid in shell.node_ids]
        coords = np.array([assembly.nodes[ni].position_m for ni in n_indices], dtype=float)
        stresses_mpa = mitc4_shell_von_mises_mpa(
            coords_3d=coords,
            u_elem_global=combined_cases[dofs],
            e_pa=shell.material.youngs_modulus_pa,
            nu=shell.material.poisson_ratio,
            thickness_m=shell.thickness_m,
            d_bend_nm=shell.d_bend_nm,
            e_mem_h_n_m=shell.e_mem_h_n_m,
            surface_modulus_pa=getattr(shell, "surface_modulus_pa", None),
        )
        case = int(np.argmax(stresses_mpa))
        vm_mpa = float(stresses_mpa[case])
        panel_max_vm = max(panel_max_vm, vm_mpa)
        yield_mpa = shell.material.yield_strength_pa * 1e-6
        max_vm = max(max_vm, vm_mpa)
        if vm_mpa > 1e-6:
            min_sf = min(min_sf, yield_mpa / vm_mpa)
        shell_panel_stresses.append(
            ShellStressResult(
                id=shell.id,
                bay=shell.bay,
                node_ids=shell.node_ids,
                von_mises_mpa=vm_mpa,
                governing_accel_xy=accel_dirs[case],
            )
        )

    # Frame-to-panel spacer / gasket / standoff per-element FEA stress, shear slip & strain energy recovery
    panel_spacer_stresses: list[PanelSpacerStressResult] = []
    spacer_max_stress_mpa = 0.0
    spacer_max_shear_um = 0.0
    spacer_strain_energy_pct = 0.0
    spacer_mode = assembly.spec.frame.effective_panel_spacer_mode
    if spacer_mode != "none":
        spacer_mat = get_material(assembly.spec.frame.panel_spacer_material)
        spacer_yield_pa = max(float(spacer_mat.yield_strength_pa), 1.0)
        frame_w_m = get_profile(assembly.spec.frame.profile).width_m
        w_strip_m = max(0.008, min(0.75 * frame_w_m, 0.020))
        t_eff_m = (
            float(assembly.panel_spacer_summary["spacer_effective_mm"]) * 1e-3
            if assembly.panel_spacer_summary is not None
            else float(assembly.spec.frame.panel_spacer_thickness_mm) * 1e-3
        )
        t_eff_m = max(t_eff_m, 1e-4)
        d_od = 0.010
        d_id = 0.0052
        a_so = 0.25 * math.pi * (d_od**2 - d_id**2)
        i_so = (math.pi / 64.0) * (d_od**4 - d_id**4)

        spacer_spring_indices: list[int] = []
        for sp_i, sp in enumerate(assembly.fastener_springs):
            if not (
                sp.id.startswith("cbush_") and sp.k_shear_n_m > 0.0 and sp.bay in _PANEL_SPACER_BAYS
                and assembly.spec.frame.effective_panel_mounting(sp.bay) == "bolted_structural"
            ):
                continue
            spacer_spring_indices.append(sp_i)
            i_s = node_idx[sp.shell_node_id]
            i_f = node_idx[sp.frame_node_id]
            nvec = np.asarray(sp.normal_vec, dtype=float)
            n_norm = float(np.linalg.norm(nvec))
            if n_norm > 1e-12:
                nvec = nvec / n_norm
            r_off = np.asarray(sp.offset_m, dtype=float)
            ds = float(sp.tributary_length_m) if sp.tributary_length_m > 1e-6 else 0.085

            best_vm_pa = -1.0
            best_tau_pa = 0.0
            best_sig_n_pa = 0.0
            best_du_s = 0.0
            best_du_n = 0.0
            for u_vec in (u_x, u_y):
                u_s = u_vec[6 * i_s : 6 * i_s + 3]
                u_f = u_vec[6 * i_f : 6 * i_f + 3]
                th_f = u_vec[6 * i_f + 3 : 6 * i_f + 6]
                du = u_s - (u_f + np.cross(th_f, r_off))
                du_n_signed = float(np.dot(du, nvec))
                du_n = abs(du_n_signed)
                du_s = float(np.linalg.norm(du - du_n_signed * nvec))
                f_s = sp.k_shear_n_m * du_s
                f_n = sp.k_normal_n_m * du_n
                if spacer_mode == "bolt_standoffs":
                    n_so = max(1.0, ds / 0.085)
                    f_s_so = f_s / n_so
                    f_n_so = f_n / n_so
                    sig_b_pa = (f_s_so * t_eff_m * 0.5) * (0.5 * d_od) / i_so
                    sig_a_pa = f_n_so / a_so
                    tau_pa = 2.0 * f_s_so / a_so
                    sig_n_pa = sig_a_pa + sig_b_pa
                    vm_pa = math.sqrt((sig_a_pa + sig_b_pa) ** 2 + 3.0 * (tau_pa**2))
                else:
                    area_sp = max(w_strip_m * ds, 1e-6)
                    tau_pa = f_s / area_sp
                    sig_n_pa = f_n / area_sp
                    vm_pa = math.sqrt((sig_n_pa**2) + 3.0 * (tau_pa**2))
                if vm_pa > best_vm_pa:
                    best_vm_pa = vm_pa
                    best_tau_pa = tau_pa
                    best_sig_n_pa = sig_n_pa
                    best_du_s = du_s
                    best_du_n = du_n

            vm_mpa = max(best_vm_pa, 0.0) * 1e-6
            sf_sp = min(999.0, spacer_yield_pa / max(best_vm_pa, 1.0))
            shear_slip_um = best_du_s * 1e6
            norm_defl_um = best_du_n * 1e6
            spacer_max_stress_mpa = max(spacer_max_stress_mpa, vm_mpa)
            spacer_max_shear_um = max(spacer_max_shear_um, shear_slip_um)
            panel_spacer_stresses.append(
                PanelSpacerStressResult(
                    spring_id=sp.id,
                    bay=sp.bay,
                    frame_node_id=sp.frame_node_id,
                    shell_node_id=sp.shell_node_id,
                    mode=spacer_mode,
                    von_mises_mpa=vm_mpa,
                    shear_stress_mpa=best_tau_pa * 1e-6,
                    normal_stress_mpa=best_sig_n_pa * 1e-6,
                    shear_slip_um=shear_slip_um,
                    normal_deflection_um=norm_defl_um,
                    safety_factor=sf_sp,
                )
            )

        if spacer_spring_indices:
            for u_vec, f_vec in ((u_x, F_x), (u_y, F_y)):
                e_tot = 0.5 * float(f_vec @ u_vec)
                if e_tot <= 1e-18:
                    continue
                e_sp = 0.0
                for sp_i in spacer_spring_indices:
                    dofs_sp, k_sp = system.spring_blocks[sp_i]
                    u_sp = u_vec[dofs_sp]
                    e_sp += 0.5 * float(u_sp @ k_sp @ u_sp)
                spacer_strain_energy_pct = max(spacer_strain_energy_pct, 100.0 * e_sp / e_tot)

    # 2-port Craig-Bampton superelement elastic flex, twist & transmitted load recovery per load case
    superelement_metrics: dict[str, dict[str, Any]] = {}
    se_cases = (
        ("xy", u_xy_comb),
        ("x", u_x),
        ("y", u_y),
        ("gravity", u_comb),
    )
    for se_i, se in enumerate(getattr(assembly, "superelements", ())):
        if len(se.port_node_ids) != 2:
            continue
        p0_id, p1_id = se.port_node_ids[0], se.port_node_ids[1]
        if p0_id not in node_idx or p1_id not in node_idx:
            continue
        i0 = node_idx[p0_id]
        i1 = node_idx[p1_id]
        p0 = np.asarray(assembly.nodes[i0].position_m, dtype=float)
        p1 = np.asarray(assembly.nodes[i1].position_m, dtype=float)
        dp = p1 - p0
        dofs_se, Ke_se, _ = system.superelement_blocks[se_i]
        entry: dict[str, Any] = {
            "id": se.id,
            "part_group_id": getattr(se, "part_group_id", "") or "",
            "mass_g": round(float(getattr(se, "mass_kg", 0.0)) * 1e3, 1),
        }
        for case_key, u_vec in se_cases:
            u0 = u_vec[6 * i0 : 6 * i0 + 3]
            th0 = u_vec[6 * i0 + 3 : 6 * i0 + 6]
            u1 = u_vec[6 * i1 : 6 * i1 + 3]
            th1 = u_vec[6 * i1 + 3 : 6 * i1 + 6]
            du_el = u1 - (u0 + np.cross(th0, dp))
            dth_el = th1 - th0
            f_se = Ke_se @ u_vec[dofs_se]
            entry[f"flex_{case_key}_um"] = round(float(np.linalg.norm(du_el)) * 1e6, 2)
            entry[f"twist_{case_key}_mrad"] = round(float(np.linalg.norm(dth_el)) * 1e3, 3)
            entry[f"force_{case_key}_n"] = round(float(np.linalg.norm(f_se[6:9])), 2)
            entry[f"moment_{case_key}_nm"] = round(float(np.linalg.norm(f_se[9:12])), 3)
        superelement_metrics[se.id] = entry

    if not real_member_stresses and not shell_panel_stresses and member_stresses:
        # Fallback if a minimal synthetic assembly contains only virtual members
        max_vm = max(m.von_mises_mpa for m in member_stresses)
        min_sf = min(m.safety_factor for m in member_stresses)
        peak_member = max(member_stresses, key=lambda m: m.von_mises_mpa, default=None)
    else:
        peak_member = max(real_member_stresses, key=lambda m: m.von_mises_mpa, default=None)

    resolved_sf = min_sf if np.isfinite(min_sf) else 999.0
    sf_disp = min(resolved_sf, 999.0)

    peak_shell = max(shell_panel_stresses, key=lambda s: s.von_mises_mpa, default=None)
    if peak_shell is not None and (
        peak_member is None or peak_shell.von_mises_mpa > peak_member.von_mises_mpa
    ):
        bay_base = (
            peak_shell.bay
            if peak_shell.bay in ("top_brace", "front_brace", "backbone")
            else peak_shell.bay.split("_")[0]
        )
        _, peak_stress_label = classify_part_group(f"bay_{bay_base}", "panel")
    elif peak_member is not None:
        _, peak_stress_label = classify_part_group(peak_member.member_id, peak_member.role)
    else:
        peak_stress_label = "Frame Structure"

    if max(defl_x_um, defl_y_um) >= grav_sag_um:
        top_flex_explanation = (
            f"Under horizontal XY print acceleration, the nozzle flexes {defl_x_um:.1f} µm (X) / "
            f"{defl_y_um:.1f} µm (Y) relative to the bed vs {grav_sag_um:.1f} µm gravity sag "
            f"(peak stress in {peak_stress_label}: {max_vm:.1f} MPa, SF {sf_disp:.0f}×)."
        )
    else:
        top_flex_explanation = (
            f"Static gravity sag is {grav_sag_um:.1f} µm while XY print acceleration adds "
            f"{defl_x_um:.1f} µm (X) / {defl_y_um:.1f} µm (Y) nozzle-to-bed flex "
            f"(peak stress in {peak_stress_label}: {max_vm:.1f} MPa, SF {sf_disp:.0f}×)."
        )
    if nozzle_twist_amp_pct > 25.0:
        top_flex_explanation += (
            f" Toolhead pitch adds +{nozzle_twist_amp_pct:.0f}% lever-arm twist at the nozzle tip."
        )

    member_stress_map = {m.member_id: m for m in member_stresses}
    toolhead_parts = compute_static_toolhead_parts(
        assembly=assembly,
        node_idx=node_idx,
        u_peak_vec=u_xy_comb,
        toolhead_flex_breakdown=toolhead_flex_breakdown,
        member_stress_map=member_stress_map,
    )
    printer_part_fields: dict[str, dict[str, Any]] = (
        compute_printer_part_fields(
            assembly=assembly,
            node_idx=node_idx,
            u_vec=u_xy_comb,
            u_bed_vec=u_comb,
            normalized=False,
        )
        if part_fields
        else {}
    )
    toolhead_part_fields = {
        k: v for k, v in printer_part_fields.items() if k in ("toolhead_mount", "nozzle_stem")
    }

    belt_span_tensions: dict[str, Any] | None = None
    if assembly.spec.architecture == "corexy":
        from printsim.fea.belt_drive_sim import compute_corexy_static_belt_span_tensions

        belt_span_tensions = compute_corexy_static_belt_span_tensions(
            assembly,
            u_grav=u_grav,
            u_x=u_x,
            u_y=u_y,
            u_xy=u_xy_comb,
            f_inertial_x_n=f_inertial_x,
            f_inertial_y_n=f_inertial_y,
            system=system,
        )

    return StaticFEAResult(
        gravity_sag_toolhead_um=grav_sag_um,
        accel_deflection_x_um=defl_x_um,
        accel_deflection_y_um=defl_y_um,
        structural_flex_x_um=struct_flex_x_um,
        structural_flex_y_um=struct_flex_y_um,
        combined_max_deflection_um=combined_nozzle_um,
        beam_center_deflection_um=beam_center_um,
        nozzle_twist_amplification_pct=nozzle_twist_amp_pct,
        nozzle_twist_angle_mrad=nozzle_twist_angle_mrad,
        nozzle_absolute_deflection_um=nozzle_abs_um,
        bed_deflection_um=bed_defl_um,
        panel_max_von_mises_mpa=panel_max_vm,
        toolhead_stiffness_x_n_per_mm=stiff_x,
        toolhead_stiffness_y_n_per_mm=stiff_y,
        toolhead_stiffness_z_n_per_mm=stiff_z,
        max_von_mises_mpa=max_vm,
        min_safety_factor=resolved_sf,
        peak_inertial_force_x_n=f_inertial_x,
        peak_inertial_force_y_n=f_inertial_y,
        nodal_displacements_mm=nodal_disp_mm,
        nodal_displacements_x_mm=nodal_disp_x_mm,
        nodal_displacements_y_mm=nodal_disp_y_mm,
        nodal_displacements_xy_mm=nodal_disp_xy_mm,
        nodal_rotations_mrad=nodal_rot_mrad,
        nodal_rotations_x_mrad=nodal_rot_x_mrad,
        nodal_rotations_y_mrad=nodal_rot_y_mrad,
        nodal_rotations_xy_mrad=nodal_rot_xy_mrad,
        member_stresses=member_stresses,
        shell_panel_stresses=shell_panel_stresses,
        spacer_max_stress_mpa=spacer_max_stress_mpa,
        spacer_max_shear_um=spacer_max_shear_um,
        spacer_strain_energy_pct=spacer_strain_energy_pct,
        panel_spacer_stresses=panel_spacer_stresses,
        superelement_metrics=superelement_metrics,
        peak_stress_part_label=peak_stress_label,
        top_flex_explanation=top_flex_explanation,
        toolhead_flex_breakdown=toolhead_flex_breakdown,
        toolhead_parts=toolhead_parts,
        toolhead_part_fields=toolhead_part_fields,
        part_fields=printer_part_fields,
        belt_span_tensions=belt_span_tensions,
    )

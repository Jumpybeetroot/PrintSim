"""Analytical benchmark and physical sanity tests for the 3D Euler-Bernoulli FEA solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import eigh, solve

from printsim.fea import assemble_global_matrices, solve_modal_fea, solve_static_fea
from printsim.geometry import AssemblyModel, StructuralMember, StructuralNode, build_assembly
from printsim.schema import PrinterSpec, get_material, get_profile


_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_solid_requires_a_face_connected_path_to_the_fixture() -> None:
    from printsim.fea.solid_fem import solve_solid_voxel_fea

    grid = np.ones((3, 2, 2), dtype=bool)
    grid[1] = False
    with pytest.raises(ValueError, match="fixed face"):
        solve_solid_voxel_fea(grid, 5, force_n=(50, 0, 0))

    # Joining two blocks at a single edge cannot carry a bending couple.
    hinged = np.zeros((2, 2, 1), dtype=bool)
    hinged[0, 0] = hinged[1, 1] = True
    with pytest.raises(ValueError, match="fixed face"):
        solve_solid_voxel_fea(hinged, 5, force_n=(0, 0, 50))

    # Two fully clamped parallel bars each carry half the end load.
    bars = np.ones((3, 3, 1), dtype=bool)
    bars[:, 1] = False
    pair = solve_solid_voxel_fea(bars, 5, force_n=(50, 0, 0))
    single = solve_solid_voxel_fea(bars[:, :1], 5, force_n=(25, 0, 0))
    assert pair.max_displacement_um == pytest.approx(single.max_displacement_um)
    assert pair.stiffness_n_per_mm == pytest.approx(2 * single.stiffness_n_per_mm)

    # Unloaded, isolated material can contribute mass without changing the loaded bar's response.
    island = np.zeros((3, 4, 1), dtype=bool)
    island[:, 0] = True
    island[1, 3] = True
    with_island = solve_solid_voxel_fea(island, 5, force_n=(25, 0, 0))
    assert with_island.mass_g > single.mass_g
    assert with_island.stiffness_n_per_mm == pytest.approx(single.stiffness_n_per_mm)


def test_stock_bedslinger_strength_envelopes_all_acceleration_directions() -> None:
    from printsim.fea.beam3d import assemble_global_system, element_internal_forces
    from printsim.fea.solver import build_inertial_load_vectors, shared_factorized_solver

    spec = PrinterSpec.from_yaml(_EXAMPLES / "cartesian_bedslinger.yaml")
    assembly = build_assembly(spec)
    system = assemble_global_system(assembly)
    fea = solve_static_fea(assembly, system=system, part_fields=False)
    fx, fy, _, _ = build_inertial_load_vectors(
        assembly, system.node_idx, len(system.F_grav), spec.kinematics.max_accel_mm_s2 * 1e-3
    )
    solve_rhs = shared_factorized_solver(system)
    member, (dofs, *_) = next(
        (m, block) for m, block in zip(assembly.members, system.member_blocks) if m.id == "x_gantry_r"
    )
    expected = {}
    for angle in range(0, 360, 45):
        x, y = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        u = solve_rhs(system.F_grav + fx * x + fy * y)
        expected[angle] = element_internal_forces(
            member, assembly.node_map[member.start_id].position_m, assembly.node_map[member.end_id].position_m,
            u[dofs], include_gravity=True,
        )
    worst_angle = max(expected, key=lambda a: expected[a]["von_mises_mpa"])
    worst = expected[worst_angle]
    reported = next(m for m in fea.member_stresses if m.member_id == member.id)
    assert reported.von_mises_mpa == pytest.approx(worst["von_mises_mpa"], rel=1e-7)
    assert fea.min_safety_factor <= worst["safety_factor"] * (1.0 + 1e-7)
    assert reported.governing_accel_xy == pytest.approx(
        (math.cos(math.radians(worst_angle)), math.sin(math.radians(worst_angle))), abs=1e-12
    )


def test_panel_strength_reports_each_shells_governing_direction() -> None:
    from printsim.fea.shell_mitc4 import mitc4_shell_von_mises_mpa

    assembly = build_assembly(PrinterSpec.from_yaml(_EXAMPLES / "corexy_fixed_gantry_300.yaml"))
    report = solve_static_fea(assembly, part_fields=False)
    preload = solve_static_fea(assembly, accel_mm_s2=0, part_fields=False)
    directions = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in range(0, 360, 45)]
    for shell, recovered in zip(assembly.shell_elements, report.shell_panel_stresses, strict=True):
        # Evaluate the public, single-case shell operator on the reported six-DOF fields.
        def element_field(displacements, rotations):
            return 1e-3 * np.concatenate([displacements[n] + rotations[n] for n in shell.node_ids])

        base = element_field(preload.nodal_displacements_mm, preload.nodal_rotations_mrad)
        ux = element_field(report.nodal_displacements_x_mm, report.nodal_rotations_x_mrad)
        uy = element_field(report.nodal_displacements_y_mm, report.nodal_rotations_y_mrad)
        field = np.array([assembly.node_map[n].position_m for n in shell.node_ids])
        stress = [
            mitc4_shell_von_mises_mpa(
                field, base + sx * ux + sy * uy, shell.material.youngs_modulus_pa,
                shell.material.poisson_ratio, shell.thickness_m, shell.d_bend_nm,
                shell.e_mem_h_n_m, shell.surface_modulus_pa,
            )
            for sx, sy in directions
        ]
        chosen = int(np.argmin(np.linalg.norm(np.array(directions) - recovered.governing_accel_xy, axis=1)))
        # Each public field is rounded to 1e-9 m or rad.
        assert recovered.von_mises_mpa == pytest.approx(max(stress), abs=1e-4)
        assert stress[chosen] == pytest.approx(max(stress), abs=1e-4)


@pytest.mark.parametrize("rel_pos", [(0.5, 0.5, 0.5), (0.0, 0.0, 0.95)])
def test_bench_nozzle_stiffness_equals_work_conjugate_compliance(rel_pos) -> None:
    from printsim.fea.beam3d import assemble_global_system
    from printsim.fea.solver import shared_factorized_solver

    spec = PrinterSpec.from_yaml(_EXAMPLES / "cartesian_bedslinger.yaml")
    spec.frame.bench_surface = "wood_desk"
    asm = build_assembly(spec, toolhead_rel_pos=rel_pos)
    system = assemble_global_system(asm)
    fea = solve_static_fea(asm, system=system, part_fields=False)
    solve_rhs = shared_factorized_solver(system)
    bed = system.node_idx[asm.bed_node_id] * 6
    nozzle = system.node_idx[asm.nozzle_node_id] * 6
    arm = asm.node_map[asm.nozzle_node_id].position_m - asm.node_map[asm.bed_node_id].position_m
    for axis, direction in enumerate(np.eye(3)):
        load = np.zeros(len(system.F_grav))
        load[nozzle + axis] = 1.0
        load[bed + axis] = -1.0
        load[bed + 3 : bed + 6] = -np.cross(arm, direction)
        result = getattr(fea, f"toolhead_stiffness_{'xyz'[axis]}_n_per_mm")
        assert result == pytest.approx(1e-3 / (load @ solve_rhs(load)), rel=1e-8)


def test_bench_connections_and_mass_pass_the_assembly_invariants() -> None:
    from printsim.engine.invariants import check_structure_invariants

    spec = PrinterSpec.from_yaml(_EXAMPLES / "corexy_fixed_gantry_300.yaml")
    spec.frame.bench_surface = "wood_desk"
    asm = build_assembly(spec)
    checks = {c.check: c for c in check_structure_invariants(spec, "desk", assembly=asm)}
    for name in ("elements_rigid_body_invariant", "mass_isotropic_and_conserved"):
        assert checks[name].status == "pass", checks[name].measured
    assert checks["mass_isotropic_and_conserved"].measured["mass_x_y_z_kg"] == pytest.approx(
        [asm.total_mass_kg + 18.0] * 3
    )


def test_only_bolted_faces_report_spacer_stresses() -> None:
    from printsim.schema.printer import PanelFaceOverride

    spec = PrinterSpec.from_yaml(_EXAMPLES / "corexy_fixed_gantry_300.yaml")
    spec.frame.panel_mounting = "clip_enclosure"
    spec.frame.panel_spacer_mode = "bolt_standoffs"
    spec.frame.panel_overrides = {"rear": PanelFaceOverride(mounting="bolted_structural")}
    report = solve_static_fea(build_assembly(spec), part_fields=False)
    assert {s.bay for s in report.panel_spacer_stresses} == {"rear_low", "rear_top"}


def _cantilever_assembly(n_elems: int = 8, length_m: float = 0.5) -> AssemblyModel:
    mat = get_material("aluminum_6063_t5")
    prof = get_profile("extrusion_2040")  # Asymmetric Iy != Iz to test both bending planes!
    nodes = [
        StructuralNode(
            id=f"n{i}",
            position_m=np.array([length_m * i / n_elems, 0.0, 0.0]),
            fixed=(i == 0),
            role="toolhead" if i == n_elems else "frame",
        )
        for i in range(n_elems + 1)
    ]
    members = [
        StructuralMember(
            id=f"m{i}",
            start_id=f"n{i}",
            end_id=f"n{i + 1}",
            profile=prof,
            material=mat,
        )
        for i in range(n_elems)
    ]
    return AssemblyModel(spec=PrinterSpec(), nodes=nodes, members=members, toolhead_node_id=f"n{n_elems}")


def test_cantilever_exact_static_deflection_both_planes() -> None:
    """Verify FEA tip deflection matches exact analytical PL^3 / (3 E I) in both Y and Z."""
    L = 0.5
    P = 25.0  # Newtons
    asm = _cantilever_assembly(n_elems=6, length_m=L)
    mat = get_material("aluminum_6063_t5")
    prof = get_profile("extrusion_2040")

    K, _, _, node_idx, free_dofs = assemble_global_matrices(asm)
    tip = node_idx["n6"]

    # Local Z = Global Z (uses Iy)
    F_z = np.zeros(K.shape[0])
    F_z[6 * tip + 2] = -P
    u_z = np.zeros(K.shape[0])
    u_z[free_dofs] = solve(K[np.ix_(free_dofs, free_dofs)], F_z[free_dofs])
    exact_z = P * (L**3) / (3.0 * mat.youngs_modulus_pa * prof.iy_m4)
    assert abs(u_z[6 * tip + 2]) == pytest.approx(exact_z, rel=1e-4)

    # Local Y = Global Y (uses Iz)
    F_y = np.zeros(K.shape[0])
    F_y[6 * tip + 1] = P
    u_y = np.zeros(K.shape[0])
    u_y[free_dofs] = solve(K[np.ix_(free_dofs, free_dofs)], F_y[free_dofs])
    exact_y = P * (L**3) / (3.0 * mat.youngs_modulus_pa * prof.iz_m4)
    assert abs(u_y[6 * tip + 1]) == pytest.approx(exact_y, rel=1e-4)


def test_cantilever_exact_fundamental_frequency() -> None:
    """Verify consistent-mass modal FEA matches Euler-Bernoulli cantilever f1 formula."""
    L = 0.5
    asm = _cantilever_assembly(n_elems=8, length_m=L)
    mat = get_material("aluminum_6063_t5")
    prof = get_profile("extrusion_2040")

    K, M, _, _, free_dofs = assemble_global_matrices(asm)
    eigvals, _ = eigh(K[np.ix_(free_dofs, free_dofs)], M[np.ix_(free_dofs, free_dofs)], subset_by_index=[0, 0])
    f1_fea = math.sqrt(float(eigvals[0])) / (2.0 * math.pi)

    # Lowest bending mode uses min(Iy, Iz)
    i_min = min(prof.iy_m4, prof.iz_m4)
    beta1_l = 1.87510407
    f1_exact = (beta1_l**2 / (2.0 * math.pi * L**2)) * math.sqrt(
        (mat.youngs_modulus_pa * i_min) / (mat.density_kg_m3 * prof.area_m2)
    )
    assert f1_fea == pytest.approx(f1_exact, rel=0.005)


def test_bracing_increases_corexy_stiffness_and_resonance() -> None:
    """Adding full_truss bracing must increase natural frequency and reduce deflection."""
    spec_bare = PrinterSpec(architecture="corexy")
    spec_bare.frame.bracing = "none"
    spec_bare.frame.enclosed_panels = False

    spec_braced = spec_bare.model_copy(deep=True)
    spec_braced.frame.bracing = "full_truss"

    asm_bare = build_assembly(spec_bare)
    asm_braced = build_assembly(spec_braced)

    fea_bare = solve_static_fea(asm_bare)
    fea_braced = solve_static_fea(asm_braced)
    mod_bare = solve_modal_fea(asm_bare)
    mod_braced = solve_modal_fea(asm_braced)

    assert mod_braced.fundamental_freq_hz > mod_bare.fundamental_freq_hz * 1.15
    assert fea_braced.combined_max_deflection_um < fea_bare.combined_max_deflection_um


def test_corexy_static_belt_span_tensions_equilibrium_and_slack() -> None:
    """StaticFEAResult.belt_span_tensions satisfies force equilibrium, strain law, and no-push clamp."""
    from pathlib import Path

    examples = Path(__file__).resolve().parents[1] / "examples"
    for name in ("voron_trident_300.yaml", "voron_monolith_awd.yaml"):
        spec = PrinterSpec.from_yaml(examples / name)
        asm = build_assembly(spec)
        fea = solve_static_fea(asm)
        bst = fea.belt_span_tensions
        assert bst is not None
        assert len(bst["spans"]) >= 12
        by_branch = {}
        for sp in bst["spans"]:
            by_branch[sp["branch_id"]] = sp

        # X-axis force equilibrium on the toolhead: sum(|dT_b|) over active branches == peak X inertial force
        dt_x_a1 = by_branch["A1"]["cases"]["x"]["delta_tension_n"]
        dt_x_a2 = by_branch["A2"]["cases"]["x"]["delta_tension_n"]
        dt_x_b1 = by_branch["B1"]["cases"]["x"]["delta_tension_n"]
        dt_x_b2 = by_branch["B2"]["cases"]["x"]["delta_tension_n"]
        net_x = (dt_x_a2 + dt_x_b1) - (dt_x_a1 + dt_x_b2)
        assert abs(net_x) == pytest.approx(fea.peak_inertial_force_x_n, rel=2e-2)

        # Axial strain matches T / EA and serialization includes belt_span_tensions
        sp0 = bst["spans"][0]
        t_xy = sp0["cases"]["xy"]["tension_n"]
        assert sp0["cases"]["xy"]["strain_pct"] == pytest.approx(100.0 * t_xy / bst["ea_a_n"], rel=2e-3)
        assert fea.to_dict()["belt_span_tensions"]["max_tension_n"] >= bst["pretension_a_n"]

    # Very low pretension under high acceleration clips cleanly at 0 N and flags slack
    slack_spec = PrinterSpec.from_yaml(examples / "voron_monolith_awd.yaml")
    slack_spec.gantry.belt.pretension_n = 2.0
    slack_spec.kinematics.max_accel_mm_s2 = 25000.0
    slack_fea = solve_static_fea(build_assembly(slack_spec))
    assert slack_fea.belt_span_tensions is not None
    assert slack_fea.belt_span_tensions["min_tension_n"] == 0.0
    assert slack_fea.belt_span_tensions["any_slack"] is True

    # Non-CoreXY returns None cleanly
    bed_spec = PrinterSpec.from_yaml(examples / "cartesian_bedslinger.yaml")
    assert solve_static_fea(build_assembly(bed_spec)).belt_span_tensions is None

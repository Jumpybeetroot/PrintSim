"""FE structure stiffness between the belt pulleys (fea/drive_frame_path.py) in the drive chain."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from printsim.fea import beam3d
from printsim.fea.beam3d import assemble_global_system, register_shared_global_system
from printsim.fea.drive_frame_path import (
    compliance_under_load,
    corexy_belt_path_load_vector,
    corexy_belt_path_stiffness_n_m,
    corexy_branch_elongation_per_travel,
    nodal_load_vector,
    pair_closing_stiffness_n_m,
)
from printsim.geometry import build_assembly
from printsim.geometry.builder import AssemblyModel, StructuralMember, StructuralNode
from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m
from printsim.schema import PrinterSpec, get_material, get_profile
from printsim.schema.overrides import _material_bracket_stiffness_n_m

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
L_BAR = 0.4
MAT = "aluminum_6061_t6"
PROF = "extrusion_2020"


def _bar(n_elems: int = 4) -> AssemblyModel:
    """Straight 2020 bar along X, clamped at the rear-corner end (g_rl) and free at g_fl."""
    mat, prof = get_material(MAT), get_profile(PROF)
    ids = ["g_rl"] + [f"n{i}" for i in range(1, n_elems)] + ["g_fl"]
    nodes = [
        StructuralNode(id=nid, position_m=np.array([L_BAR * i / n_elems, 0.0, 0.0]), fixed=(i == 0))
        for i, nid in enumerate(ids)
    ]
    members = [
        StructuralMember(id=f"m{i}", start_id=ids[i], end_id=ids[i + 1], profile=prof, material=mat)
        for i in range(n_elems)
    ]
    return AssemblyModel(spec=PrinterSpec(), nodes=nodes, members=members, toolhead_node_id="g_fl")


def _closed_form_eccentric_bar(e_m: float) -> float:
    """Closing stiffness of the bar under equal and opposite forces along a line offset e from its axis.

    Axial L/(EA) plus the uniform moment F*e bending it: rotation F e L/(E I) at offset e, so
    c = L/(EA) + e^2 L/(E I) (Euler-Bernoulli, no shear under a uniform moment).
    """
    mat, prof = get_material(MAT), get_profile(PROF)
    e_mod = mat.youngs_modulus_pa
    return 1.0 / (L_BAR / (e_mod * prof.area_m2) + e_m**2 * L_BAR / (e_mod * prof.iy_m4))


def test_pair_closing_on_the_axis_is_ea_over_l() -> None:
    asm = _bar()
    k = pair_closing_stiffness_n_m(asm, "g_rl", "g_fl", system=assemble_global_system(asm))
    assert k == pytest.approx(_closed_form_eccentric_bar(0.0), rel=1e-9)


@pytest.mark.parametrize("e_m", [0.005, 0.015, 0.03])
def test_belt_span_offset_from_the_beam_matches_closed_form(e_m: float) -> None:
    """A belt span between two pulleys sitting e above a beam: the belt-path load vector (rigid arm to
    the beam nodes) gives axial plus eccentric bending compliance exactly."""
    asm = _bar()
    system = assemble_global_system(asm)
    p_r, p_f = (0.0, 0.0, e_m), (L_BAR, 0.0, e_m)
    seg = SimpleNamespace(start_id="drive_rl", end_id="corner_fl", direction_unit=(1.0, 0.0, 0.0))
    graph = SimpleNamespace(
        pulleys={
            "drive_rl": SimpleNamespace(station="rl", position_m=p_r),
            "corner_fl": SimpleNamespace(station="fl", position_m=p_f),
        },
        branches={"A1": SimpleNamespace(segments=(seg,))},
    )
    f = corexy_belt_path_load_vector(asm, system, graph, {"A1": 1.0})
    c, _ = compliance_under_load(system, f)
    assert 1.0 / c == pytest.approx(_closed_form_eccentric_bar(e_m), rel=1e-9)
    # bending dominates quickly: an offset of a few mm already halves the axial stiffness
    assert 1.0 / c < _closed_form_eccentric_bar(0.0)


def _drive_inputs(asm: AssemblyModel, axis: str):
    det = compute_drive_stiffness_details_n_per_m(asm, axis)
    graph = det["belt_graph_3d"]
    tensions = det["k_structure_detail"]["branch_tension_per_n"]
    # recover each branch stiffness share from the tensions (dT_b ∝ s_b k_b)
    k_b = {b: abs(t) for b, t in tensions.items()}
    return det, graph, tensions, k_b


@pytest.mark.parametrize("example", ["voron_monolith_awd.yaml", "corexy_voron_style.yaml"])
@pytest.mark.parametrize("axis", ["X", "Y"])
def test_belt_loads_are_self_equilibrated_and_carry_the_unit_carriage_force(example: str, axis: str) -> None:
    asm = build_assembly(PrinterSpec.from_yaml(EXAMPLES / example))
    system = assemble_global_system(asm)
    _, graph, tensions, _ = _drive_inputs(asm, axis)
    # sum_b s_b dT_b = 1 N: the branches together hold the unit force on the carriage
    s = {b: corexy_branch_elongation_per_travel(graph, b, axis) for b in tensions}
    assert all(abs(abs(v) - 1.0) < 1e-6 for v in s.values()), s
    assert sum(s[b] * tensions[b] for b in tensions) == pytest.approx(1.0, rel=1e-12)
    f = corexy_belt_path_load_vector(asm, system, graph, tensions)
    pos = np.array([n.position_m for n in asm.nodes])
    forces = f[: 6 * len(asm.nodes)].reshape(-1, 6)
    assert np.allclose(forces[:, :3].sum(axis=0), 0.0, atol=1e-12)
    moment = forces[:, 3:].sum(axis=0) + np.cross(pos, forces[:, :3]).sum(axis=0)
    assert np.allclose(moment, 0.0, atol=1e-12)


def test_removing_a_frame_member_lowers_the_belt_path_stiffness() -> None:
    asm = build_assembly(PrinterSpec.from_yaml(EXAMPLES / "voron_monolith_awd.yaml"))
    _, graph, _, k_b = _drive_inputs(asm, "X")
    k_full = float(corexy_belt_path_stiffness_n_m(asm, graph, k_b, "X")["k_n_m"])
    cut = dataclasses.replace(asm, members=[m for m in asm.members if m.id != "gantry_rear_bar_l"])
    assert len(cut.members) == len(asm.members) - 1
    k_cut = float(corexy_belt_path_stiffness_n_m(cut, graph, k_b, "X")["k_n_m"])
    assert k_cut < 0.98 * k_full
    # and a stiffer bracket material in the CAD corner stations raises it (the brackets are inside K)
    spec = PrinterSpec.from_yaml(EXAMPLES / "voron_monolith_awd.yaml")
    spec.gantry.bracket_material = "slm_maraging_steel"
    stiff = build_assembly(spec)
    _, g2, _, kb2 = _drive_inputs(stiff, "X")
    assert float(corexy_belt_path_stiffness_n_m(stiff, g2, kb2, "X")["k_n_m"]) > k_full


@pytest.mark.parametrize("example", sorted(p.name for p in EXAMPLES.glob("*.yaml")))
def test_no_bracket_ceiling_in_the_drive_chain(example: str) -> None:
    """CoreXY with CAD corner stations: the structure term is the FE belt path itself. Bedslinger and
    delta: the lumped material bracket term, with no 8 MN/m ceiling in series."""
    spec = PrinterSpec.from_yaml(EXAMPLES / example)
    asm = build_assembly(spec)
    for axis in ("X", "Y"):
        det = compute_drive_stiffness_details_n_per_m(asm, axis)
        if spec.architecture == "corexy":
            assert det["k_structure_source"] == "fe_belt_path"
            assert det["k_bracket_n_m"] == det["k_structure_detail"]["k_fe_belt_path_n_m"]
        else:
            assert det["k_structure_source"] == "material_bracket"
            assert det["k_bracket_n_m"] == pytest.approx(_material_bracket_stiffness_n_m(spec), rel=1e-12)


def test_drive_chain_reuses_the_shared_fe_system(monkeypatch: pytest.MonkeyPatch) -> None:
    asm = build_assembly(PrinterSpec.from_yaml(EXAMPLES / "voron_monolith_awd.yaml"))
    system = assemble_global_system(asm)
    register_shared_global_system(asm, system)

    def _no_reassembly(*_a, **_k):
        raise AssertionError("drive chain re-assembled the global FE system")

    monkeypatch.setattr(beam3d, "assemble_global_system", _no_reassembly)
    det = compute_drive_stiffness_details_n_per_m(asm, "Y")
    assert det["k_bracket_n_m"] > 0.0
    assert system.peek("k_ff_lu") is not None


def test_bracket_override_scales_the_structure_term_by_its_ratio_to_the_default() -> None:
    from printsim.schema.overrides import _cad_gantry_bracket_stiffness_n_m

    spec = PrinterSpec.from_yaml(EXAMPLES / "voron_monolith_awd.yaml")
    k_base = compute_drive_stiffness_details_n_per_m(build_assembly(spec), "X")["k_bracket_n_m"]
    k_default, _ = _cad_gantry_bracket_stiffness_n_m(spec, spec.resolve_effective_gantry_hardware_kit())
    for scale in (1.0, 2.0):
        s2 = spec.model_copy(deep=True)
        s2.model_overrides.gantry_bracket.stiffness_n_per_mm = scale * k_default * 1e-3
        det = compute_drive_stiffness_details_n_per_m(build_assembly(s2), "X")
        assert det["k_structure_source"] == "override"
        assert det["k_bracket_n_m"] == pytest.approx(scale * k_base, rel=1e-9)


def test_nodal_load_vector_rigid_arm() -> None:
    asm = _bar(1)
    f = nodal_load_vector(asm, 12, {"g_rl": 0, "g_fl": 1}, [("g_fl", np.array([L_BAR, 0.0, 0.01]), np.array([-2.0, 0.0, 0.0]))])
    assert f[6:9] == pytest.approx([-2.0, 0.0, 0.0])
    assert f[9:12] == pytest.approx([0.0, -0.02, 0.0])

"""Static FEA node rotations shipped to the Studio (`static_fea.nodal_rotations_*_mrad`).

The static view rolls the X-carriage block and the toolhead bolted to it from these rotations
(docs/CAD_AND_FEA_PITFALLS.md, Pitfall 4C-3), so they must be the solver's own rotation DOFs with
the right sign and unit, not something derived from node positions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from printsim.fea import solve_static_fea
from printsim.geometry import build_assembly
from printsim.schema import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
CASES = ("", "_x", "_y", "_xy")


def _solve(spec: PrinterSpec):
    assembly = build_assembly(spec)
    return assembly, solve_static_fea(assembly)


@pytest.fixture(scope="module")
def monolith():
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    return _solve(spec)


def test_every_load_case_ships_a_rotation_for_every_node(monolith) -> None:
    assembly, st = monolith
    node_ids = {n.id for n in assembly.nodes}
    payload = st.to_dict()
    for case in CASES:
        disp = payload[f"nodal_displacements{case}_mm"]
        rot = payload[f"nodal_rotations{case}_mrad"]
        assert set(rot) == set(disp) == node_ids
        assert all(len(v) == 3 and all(np.isfinite(v)) for v in rot.values())
    # Y acceleration tips the toolhead about the rail (X) axis by a resolvable amount
    assert abs(payload["nodal_rotations_y_mrad"][assembly.toolhead_cog_node_id][0]) > 1e-3


def test_rotation_reproduces_the_rigid_carriage_offset(monolith) -> None:
    """Rigid-link kinematics, u_b - u_a = theta_a x r_ab: the X-carriage block centre is tied
    rigidly to the beam-axis `toolhead` node, so its displacement must follow from the shipped
    rotation of that node. This pins the rotation's sign, axis order and mrad unit."""
    assembly, st = monolith
    base_id = assembly.toolhead_mount_base_node_id
    th_id = assembly.toolhead_node_id
    if base_id == th_id:
        pytest.skip("this build has no separate X-carriage node")
    pos = {n.id: np.asarray(n.position_m, dtype=float) for n in assembly.nodes}
    r_mm = (pos[base_id] - pos[th_id]) * 1e3
    assert np.linalg.norm(r_mm) > 5.0
    payload = st.to_dict()
    checked = 0
    for case in ("_y", "_x", ""):
        disp = payload[f"nodal_displacements{case}_mm"]
        theta_rad = np.asarray(payload[f"nodal_rotations{case}_mrad"][th_id]) * 1e-3
        expected_mm = np.cross(theta_rad, r_mm)
        got_mm = np.asarray(disp[base_id]) - np.asarray(disp[th_id])
        scale = max(float(np.linalg.norm(expected_mm)), 1e-6)
        assert np.linalg.norm(got_mm - expected_mm) < 0.05 * scale + 2e-6, (case, got_mm, expected_mm)
        checked += float(np.linalg.norm(expected_mm)) > 1e-5
    assert checked >= 1  # at least one case twists the beam enough to make the check meaningful


def test_junction_roll_changes_monotonically_with_rail_preload() -> None:
    """Monotonic sanity check: the rotation between the beam and the toolhead junction contains
    the rail-carriage roll, so stepping the preload from clearance (ZF) up to medium (ZA) must
    move it steadily in one direction, and by a measurable amount."""

    def junction_roll_mrad(preload: str) -> float:
        spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
        spec.gantry.rail_preload = preload
        asm, res = _solve(spec)
        rot = res.nodal_rotations_y_mrad
        return float(rot[asm.toolhead_junction_node_id][0] - rot[asm.toolhead_node_id][0])

    rolls = [junction_roll_mrad(p) for p in ("ZF", "Z0", "Z1", "ZA")]
    steps = np.diff(rolls)
    assert np.all(steps > 0) or np.all(steps < 0), rolls
    assert abs(rolls[-1] - rolls[0]) > 5e-3, rolls


def test_geometry_names_the_toolhead_junction_node(monolith) -> None:
    assembly, _ = monolith
    geom = assembly.to_geometry_dict()
    junction = geom["toolhead_junction_node_id"]
    assert junction == assembly.toolhead_junction_node_id
    assert junction in {n["id"] for n in geom["nodes"]}
    # Delta effectors and legacy builds have no T-branch junction: fall back to the CoG node
    delta = build_assembly(PrinterSpec.from_yaml(EXAMPLES_DIR / "delta_racer.yaml"))
    assert delta.toolhead_junction_node_id in {n.id for n in delta.nodes}

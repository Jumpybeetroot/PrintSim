"""Structure compliance along the belt path: the FE stiffness between the belt pulleys.

A belt branch is a string between the carriage clamp and the drive pulley, wrapped over idlers.
A tension change ``dT`` in it pulls every node it touches toward its neighbours on the path:
``dT * (u_in + u_out)`` at an idler, ``dT * u`` at the clamp and at the drive pulley, where ``u``
are the unit vectors along the straight spans away from the node. The forces of one branch sum to
zero in force and moment (a straight string between two points), so the load set of the whole
drive is self-equilibrated: it does not depend on the supports, the feet, or rigid-body motion.

For a unit force on the carriage along an axis, branch ``b`` takes ``dT_b = s_b k_b / sum(k s^2)``
(``s_b`` the branch's elongation per unit carriage travel, from the path geometry; ``k_b`` its
drive-chain stiffness). With ``f`` the resulting nodal load vector, the structure under it deforms
by ``u = K^-1 f`` and by reciprocity the carriage moves an extra ``f . u`` (each branch shortens by
``g_b . u`` as its pulleys close in). So the structure term of the drive chain is

    c_struct_path = f^T K^-1 f,     k_struct_path = 1 / c_struct_path

which is in series with the belt subsystem and the motor. It contains every structural part the
belt loads pass through between the pulleys and the carriage: the corner motor mounts and idler
brackets (Craig-Bampton superelements between ``g_*`` and ``pulley_*``), the frame members and
panels between the corners, the Y-rail travel lock where the FE model holds the gantry, the XY
joints and the X beam.

Load points map onto FE nodes with a rigid arm (force plus ``r x F``): corner-station pulleys to
``pulley_{tag}`` (``g_{tag}`` when no CAD corner station is fitted), XY-joint idlers to the nearer
port of their XY-joint body (``y_car_*`` or ``x_beam_*``), the clamps to the carriage block
(``AssemblyModel.toolhead_mount_base_node_id``).

The solve reuses the shared ``GlobalSystem`` (``K_ff`` SuperLU factorization) that
``evaluate_printer`` builds; each call is one back-substitution.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from printsim.fea.beam3d import GlobalSystem
    from printsim.geometry._builder_gantry import CoreXYBeltGraph3D
    from printsim.geometry.builder import AssemblyModel


def _corner_node_id(node_ids: dict[str, int], tag: str) -> str | None:
    for nid in (f"pulley_{tag}", f"g_{tag}"):
        if nid in node_ids:
            return nid
    return None


def corexy_belt_load_node_map(
    assembly: AssemblyModel,
    graph: CoreXYBeltGraph3D,
    node_ids: dict[str, int],
) -> dict[str, str]:
    """Map every belt-graph station (pulley, idler, clamp) to the FE node that carries its load."""
    pos = {n.id: np.asarray(n.position_m, dtype=float) for n in assembly.nodes}
    clamp_node = assembly.toolhead_mount_base_node_id
    if clamp_node not in node_ids:
        clamp_node = assembly.toolhead_node_id
    out: dict[str, str] = {}
    for pid, p in graph.pulleys.items():
        st = p.station
        if st == "toolhead":
            out[pid] = clamp_node
        elif st in ("xy_l", "xy_r"):
            side = st[-1]
            cands = [c for c in (f"y_car_{side}", f"x_beam_{side}") if c in node_ids]
            if not cands:
                cands = [clamp_node]
            xyz = np.asarray(p.position_m, dtype=float)
            out[pid] = min(cands, key=lambda c: float(np.linalg.norm(pos[c] - xyz)))
        else:
            nid = _corner_node_id(node_ids, st)
            if nid is None:
                raise KeyError(f"no FE node for belt station {st!r}")
            out[pid] = nid
    return out


def branch_unit_tension_loads(
    graph: CoreXYBeltGraph3D, branch_id: str
) -> dict[str, np.ndarray]:
    """Force (N) on each node of one branch from a unit tension rise, keyed by belt-graph node id."""
    br = graph.branches[branch_id]
    loads: dict[str, np.ndarray] = {}
    for seg in br.segments:
        u = np.asarray(seg.direction_unit, dtype=float)
        # the span pulls its start toward its end and its end toward its start
        loads[seg.start_id] = loads.get(seg.start_id, np.zeros(3)) + u
        loads[seg.end_id] = loads.get(seg.end_id, np.zeros(3)) - u
    return loads


def corexy_branch_elongation_per_travel(
    graph: CoreXYBeltGraph3D, branch_id: str, axis: str
) -> float:
    """Branch elongation per unit carriage travel along ``axis`` (dimensionless).

    The clamps move with the toolhead (X and Y); the XY-joint idlers move with the gantry (Y only).
    A node moving by ``d`` lengthens its branch by ``-g . d`` (``g`` its unit-tension load).
    """
    e = np.array([1.0, 0.0, 0.0]) if axis.upper() == "X" else np.array([0.0, 1.0, 0.0])
    s = 0.0
    for nid, g in branch_unit_tension_loads(graph, branch_id).items():
        st = graph.pulleys[nid].station
        if st == "toolhead":
            d = e
        elif st in ("xy_l", "xy_r"):
            d = np.array([0.0, e[1], 0.0])
        else:
            continue
        s -= float(g @ d)
    return s


def corexy_unit_force_branch_tensions(
    graph: CoreXYBeltGraph3D,
    branch_stiffness_n_m: dict[str, float],
    axis: str,
) -> dict[str, float]:
    """Tension change (N) in each branch per newton on the carriage along ``axis``."""
    s = {b: corexy_branch_elongation_per_travel(graph, b, axis) for b in branch_stiffness_n_m}
    k_axis = sum(branch_stiffness_n_m[b] * s[b] ** 2 for b in s)
    if k_axis <= 0.0:
        return {b: 0.0 for b in s}
    return {b: branch_stiffness_n_m[b] * s[b] / k_axis for b in s}


def nodal_load_vector(
    assembly: AssemblyModel,
    n_dof: int,
    node_ids: dict[str, int],
    point_loads: list[tuple[str, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Global load vector from ``(fe_node_id, point_m, force_n)`` triples (rigid arm, force + r x F)."""
    pos = {n.id: np.asarray(n.position_m, dtype=float) for n in assembly.nodes}
    f = np.zeros(n_dof, dtype=float)
    for nid, p, force in point_loads:
        i = 6 * node_ids[nid]
        r = np.asarray(p, dtype=float) - pos[nid]
        f[i : i + 3] += force
        f[i + 3 : i + 6] += np.cross(r, force)
    return f


def compliance_under_load(system: GlobalSystem, f: np.ndarray) -> tuple[float, np.ndarray]:
    """Return ``(f^T K^-1 f, u)`` on the free DOFs of ``system`` (``u`` full length)."""
    free = np.asarray(system.free_dofs, dtype=int)
    f_free = f[free]
    try:
        u_free = system.reduced_stiffness_lu().solve(f_free)
    except RuntimeError:
        u_free = np.linalg.lstsq(system.reduced_stiffness(), f_free, rcond=None)[0]
    u = np.zeros_like(f)
    u[free] = u_free
    return float(f_free @ u_free), u


def corexy_belt_path_load_vector(
    assembly: AssemblyModel,
    system: GlobalSystem,
    graph: CoreXYBeltGraph3D,
    branch_tensions_n: dict[str, float],
) -> np.ndarray:
    """Self-equilibrated nodal load vector of the belt branch tensions ``branch_tensions_n``."""
    node_ids = system.node_idx
    fe_of = corexy_belt_load_node_map(assembly, graph, node_ids)
    point_loads: list[tuple[str, np.ndarray, np.ndarray]] = []
    for bid, dt in branch_tensions_n.items():
        if dt == 0.0:
            continue
        for nid, g in branch_unit_tension_loads(graph, bid).items():
            point_loads.append((fe_of[nid], np.asarray(graph.pulleys[nid].position_m), dt * g))
    return nodal_load_vector(assembly, int(system.K.shape[0]), node_ids, point_loads)


def corexy_branch_flexibility(
    assembly: AssemblyModel,
    system: GlobalSystem,
    graph: CoreXYBeltGraph3D,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Branch-space flexibility ``G[b, c] = f_b^T K^-1 f_c`` (m/N) of unit tensions in branches b, c.

    The structure term for any tension set is then ``T^T G T``, so the drive chain's many calls
    (per axis, per belt state) cost one 4x4 product after the first.
    """
    bids = tuple(sorted(graph.branches))
    cols = [corexy_belt_path_load_vector(assembly, system, graph, {b: 1.0}) for b in bids]
    free = np.asarray(system.free_dofs, dtype=int)
    f_free = np.stack([c[free] for c in cols], axis=1)
    try:
        u_free = system.reduced_stiffness_lu().solve(f_free)
    except RuntimeError:
        u_free = np.linalg.lstsq(system.reduced_stiffness(), f_free, rcond=None)[0]
    g = f_free.T @ u_free
    return bids, 0.5 * (g + g.T)


def assembly_belt_graph(assembly: AssemblyModel) -> CoreXYBeltGraph3D:
    """The belt routing graph at the toolhead position the FE model was built at."""
    from printsim.geometry._builder_gantry import build_corexy_belt_routing_graph_3d

    return build_corexy_belt_routing_graph_3d(assembly, include_stock_comparison=False)


def corexy_belt_path_stiffness_n_m(
    assembly: AssemblyModel,
    graph: CoreXYBeltGraph3D,
    branch_stiffness_n_m: dict[str, float],
    axis: str,
    system: GlobalSystem | None = None,
) -> dict[str, object]:
    """FE structure stiffness (N/m) seen by the carriage through the belt branches along ``axis``.

    The branch tensions come from ``graph`` (the toolhead position of the call); the load points
    are taken from the graph at the position the FE model was built at, since that is where its
    gantry nodes are (the corner pulleys do not move; the gantry-side loads only translate with it).
    Returns ``k_n_m`` plus the branch tensions per newton and the FE node each station loads.
    """
    from printsim.fea.beam3d import shared_global_system

    if system is None:
        system = shared_global_system(assembly)
    tensions = corexy_unit_force_branch_tensions(graph, branch_stiffness_n_m, axis)
    fe_graph = system.cached(("belt_path", "graph"), lambda: assembly_belt_graph(assembly))
    bids, g = system.cached(
        ("belt_path", "branch_flexibility"),
        lambda: corexy_branch_flexibility(assembly, system, fe_graph),
    )
    t = np.array([tensions.get(b, 0.0) for b in bids], dtype=float)
    c = float(t @ g @ t)
    return {
        "k_n_m": 1.0 / max(c, 1e-15),
        "branch_tension_per_n": tensions,
        "load_nodes": system.cached(
            ("belt_path", "load_nodes"),
            lambda: corexy_belt_load_node_map(assembly, fe_graph, system.node_idx),
        ),
    }


def pair_closing_stiffness_n_m(
    assembly: AssemblyModel,
    node_a: str,
    node_b: str,
    system: GlobalSystem | None = None,
) -> float:
    """Stiffness (N/m) between two FE nodes under equal and opposite forces along the line joining them."""
    from printsim.fea.beam3d import shared_global_system

    if system is None:
        system = shared_global_system(assembly)
    pos = {n.id: np.asarray(n.position_m, dtype=float) for n in assembly.nodes}
    d = pos[node_b] - pos[node_a]
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    f = nodal_load_vector(
        assembly,
        int(system.K.shape[0]),
        system.node_idx,
        [(node_a, pos[node_a], d), (node_b, pos[node_b], -d)],
    )
    c, _ = compliance_under_load(system, f)
    return 1.0 / max(c, 1e-15)

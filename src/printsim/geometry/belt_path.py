"""Exact CoreXY belt path: pulleys as circles, straight tangent spans and wrap arcs (strict SI).

The routing graph (:func:`printsim.geometry._builder_gantry.build_corexy_belt_routing_graph_3d`)
describes each belt branch as a polyline through tangent-line intersection points. That is
enough for span lengths, but not for a belt that wraps real pulleys. This module turns the same
graph into circles and recomputes the exact path:

- **Corner idlers that reverse the belt (deflection >= 175 deg) and drive pulleys** sit on their
  station shaft coordinates (:func:`_resolve_corexy_corner_pulley_coords_m`, CAD or parametric).
- **Every other idler** (XY-joint, 90 deg corner, rear guide, S-wrap) is the circle tangent to both
  of its polyline segments: centre on the inside of the turn at ``r / cos(phi / 2)`` from the
  vertex, ``phi`` the deflection angle. That keeps the graph's tangent lines exact.
- **Radii** are the cord-line radii the graph already carries (pitch radius on toothed pulleys,
  smooth radius plus back-to-cord distance on back-side idlers).
- **Winding** ``+1`` means the belt turns left round the pulley (centre on the left of the travel
  direction), ``-1`` right; clamps are points with winding ``0``.

A 2WD loop is one open chain clamp -> ... -> drive -> ... -> clamp (branch 1, then branch 2
reversed). An AWD branch is a chain clamp -> ... -> drive that ends on the drive pulley; the belt
beyond it (towards the other motor of the loop) is held by both motors and not traced, as in the
existing drive-stiffness model.

Bodies: clamps ride on the toolhead (moves X and Y), XY-joint idlers on the gantry (moves Y), all
other pulleys are fixed. Moving the carriage translates those circles; the exact tangents and arcs
are recomputed from scratch at every position.

Known limit: the rear drive unit's S-wrap and guide idlers come from the graph's schematic points,
so the path there is a consistent stand-in rather than the exact kit geometry. Those spans are a
few mm to ~30 mm long.

This module imports only ``math`` and NumPy (Pyodide-safe).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from printsim.geometry._builder_gantry import CoreXYBeltGraph3D
    from printsim.geometry.builder import AssemblyModel

BODY_FIXED = "fixed"
BODY_GANTRY = "gantry"
BODY_TOOLHEAD = "toolhead"

_REVERSAL_DEG = 175.0


@dataclass(frozen=True)
class BeltPulley2D:
    """One pulley, idler or clamp on a belt chain, in its belt plane."""

    id: str
    role: str  # "drive" | "corner_idler" | "xy_joint_idler" | "guide_idler" | "clamp"
    station: str
    body: str  # "fixed" | "gantry" | "toolhead"
    center_m: tuple[float, float]  # at the layout's reference carriage position
    radius_m: float  # cord-line radius; 0 at a clamp
    winding: int  # +1 belt turns left (CCW), -1 right (CW), 0 at a clamp
    belt_contact: str  # "teeth" | "back" | "none"
    shaft_architecture: str
    z_overhang_extra_m: float

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "role": self.role,
            "station": self.station,
            "body": self.body,
            "center_mm": [round(v * 1e3, 3) for v in self.center_m],
            "radius_mm": round(self.radius_m * 1e3, 3),
            "winding": self.winding,
            "belt_contact": self.belt_contact,
        }


@dataclass(frozen=True)
class BeltChain2D:
    """An ordered chain of pulleys one belt runs over, clamp first."""

    chain_id: str  # "A" / "B" (2WD loop) or "A1".."B2" (AWD branch)
    belt_plane: str  # "A" (upper) | "B" (lower)
    z_m: float
    pulleys: tuple[BeltPulley2D, ...]
    span_branch_ids: tuple[str, ...]  # graph branch id of each span (len = n_pulleys - 1)
    terminal_drive: bool  # AWD: the chain ends on a drive whose far side is not traced

    @property
    def n_spans(self) -> int:
        return len(self.pulleys) - 1


@dataclass(frozen=True)
class CoreXYBeltLayout:
    """All belt chains of a CoreXY machine at a reference carriage position."""

    routing: str
    drive_mode: str  # "2wd" | "awd"
    ref_toolhead_xy_m: tuple[float, float]
    chains: tuple[BeltChain2D, ...]
    z_upper_plane_m: float
    z_lower_plane_m: float


@dataclass(frozen=True)
class ChainGeometry:
    """Exact path of one chain with the toolhead offset by ``(dx, dy)`` from the reference."""

    centers_m: np.ndarray  # (n_pulleys, 2)
    span_start_m: np.ndarray  # (n_spans, 2) departure tangent point
    span_end_m: np.ndarray  # (n_spans, 2) arrival tangent point
    span_length_m: np.ndarray  # (n_spans,) straight length
    span_dir: np.ndarray  # (n_spans, 2) unit travel direction
    arrival_angle_rad: np.ndarray  # (n_pulleys,) NaN where there is no arriving span
    departure_angle_rad: np.ndarray  # (n_pulleys,) NaN where there is no departing span
    wrap_rad: np.ndarray  # (n_pulleys,) arc swept between arrival and departure (0 at the ends)
    radii_m: np.ndarray  # (n_pulleys,) cord-line radius

    @property
    def path_length_m(self) -> float:
        """Straight spans plus every wrap arc."""
        return float(np.sum(self.span_length_m) + np.sum(self.radii_m * self.wrap_rad))


def _rot90(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]], dtype=float)


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def tangent_between_circles(
    c1: np.ndarray, r1: float, w1: int, c2: np.ndarray, r2: float, w2: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Directed tangent from circle 1 to circle 2 for the given windings.

    Returns ``(t1, t2, u, length)``: departure point on circle 1, arrival point on circle 2, unit
    travel direction and straight length. With ``n`` the left normal of ``u``, both centres satisfy
    ``(c - t) . n = w r`` (centre on the side the belt turns towards). Points are circles with
    ``r = 0``.
    """
    d_vec = np.asarray(c2, dtype=float) - np.asarray(c1, dtype=float)
    d = float(math.hypot(d_vec[0], d_vec[1]))
    delta = float(w2) * float(r2) - float(w1) * float(r1)
    l_sq = d * d - delta * delta
    if d <= 1e-12 or l_sq <= 1e-18:
        raise ValueError("belt tangent does not exist: pulleys overlap for this winding")
    length = math.sqrt(l_sq)
    d_hat = d_vec / d
    u = (length * d_hat - delta * _rot90(d_hat)) / d
    n = _rot90(u)
    t1 = np.asarray(c1, dtype=float) - float(w1) * float(r1) * n
    t2 = np.asarray(c2, dtype=float) - float(w2) * float(r2) * n
    return t1, t2, u, length


def _wrap_2pi(a: float) -> float:
    return a % (2.0 * math.pi)


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _body_for_role(role: str) -> str:
    if role == "clamp":
        return BODY_TOOLHEAD
    if role == "xy_joint_idler":
        return BODY_GANTRY
    return BODY_FIXED


def _chain_from_vertices(
    chain_id: str,
    plane: str,
    z_m: float,
    nodes: list,
    span_branch_ids: list[str],
    shaft_xy: dict[str, np.ndarray],
    terminal_drive: bool,
) -> BeltChain2D:
    """Turn ordered graph nodes into circles (see the module docstring for the rules)."""
    pts = [np.asarray(nd.position_m[:2], dtype=float) for nd in nodes]
    n = len(nodes)
    pulleys: list[BeltPulley2D] = []
    for i, nd in enumerate(nodes):
        role = str(nd.role)
        radius = float(getattr(nd, "cord_radius_m", 0.0) or nd.pulley_radius_m)
        if role == "clamp" or radius <= 0.0:
            center, wind, radius = pts[i], 0, 0.0
        else:
            a = pts[i] - pts[i - 1] if i > 0 else None
            b = pts[i + 1] - pts[i] if i < n - 1 else None
            a = a / max(float(np.linalg.norm(a)), 1e-12) if a is not None else None
            b = b / max(float(np.linalg.norm(b)), 1e-12) if b is not None else None
            defl = (
                math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))
                if a is not None and b is not None
                else 180.0
            )
            use_shaft = role == "drive" or defl >= _REVERSAL_DEG
            if use_shaft and str(nd.station) in shaft_xy:
                center = shaft_xy[str(nd.station)].copy()
                ref_dir = a if a is not None else -b  # type: ignore[operator]
                side = _cross(ref_dir, center - pts[i])
                wind = 1 if side >= 0.0 else -1
            elif a is not None and b is not None and defl > 1e-3:
                wind = 1 if _cross(a, b) >= 0.0 else -1
                inward = b - a
                inward = inward / max(float(np.linalg.norm(inward)), 1e-12)
                center = pts[i] + inward * (radius / max(math.cos(math.radians(defl) * 0.5), 1e-6))
            else:
                # Straight pass (no turn): the belt only grazes it; keep it as a point.
                center, wind, radius = pts[i], 0, 0.0
        pulleys.append(
            BeltPulley2D(
                id=str(nd.id),
                role=role,
                station=str(nd.station),
                body=_body_for_role(role),
                center_m=(float(center[0]), float(center[1])),
                radius_m=float(radius),
                winding=int(wind),
                belt_contact=str(getattr(nd, "belt_contact", "teeth")),
                shaft_architecture=str(nd.shaft_architecture),
                z_overhang_extra_m=float(nd.z_overhang_extra_m),
            )
        )
    # The rear drive unit's S-wrap idlers are schematic points in the graph (10 mm either side of
    # the motor at its centre height): as circles they give impossible wraps or overlap the motor
    # pulley. Leave them out: they only add wrap on the motor, and the drive's tooth-mesh
    # compliance comes from the drive-stiffness model at the spec wrap angle. Rear guide idlers
    # stay, since they keep the moving Y-runs parallel to the rails when the motor is inset.
    keep = [not (p.role == "guide_idler" and "swrap" in p.id) for p in pulleys]
    kept_idx = [i for i in range(n) if keep[i]]
    # A span keeps the branch id of the first original span leaving its upstream pulley.
    span_ids_kept = [span_branch_ids[a] for a in kept_idx[:-1]]
    pulleys_kept = [pulleys[i] for i in kept_idx]
    # An interior drive turns the belt from its upstream to its downstream neighbour.
    for k in range(1, len(pulleys_kept) - 1):
        p = pulleys_kept[k]
        if p.role != "drive":
            continue
        c0 = np.asarray(pulleys_kept[k - 1].center_m)
        c1 = np.asarray(p.center_m)
        c2 = np.asarray(pulleys_kept[k + 1].center_m)
        wind = 1 if _cross(c1 - c0, c2 - c1) >= 0.0 else -1
        pulleys_kept[k] = BeltPulley2D(**{**p.__dict__, "winding": wind})
    return BeltChain2D(
        chain_id=chain_id,
        belt_plane=plane,
        z_m=float(z_m),
        pulleys=tuple(pulleys_kept),
        span_branch_ids=tuple(span_ids_kept),
        terminal_drive=bool(terminal_drive),
    )


def corexy_belt_layout(
    assembly: AssemblyModel, graph: CoreXYBeltGraph3D | None = None
) -> CoreXYBeltLayout:
    """Build the exact belt chains of a CoreXY assembly at its toolhead position."""
    from printsim.geometry._builder_gantry import (
        _resolve_corexy_corner_pulley_coords_m,
        build_corexy_belt_routing_graph_3d,
    )

    if assembly.spec.architecture != "corexy":
        raise ValueError("corexy_belt_layout needs a CoreXY spec")
    g = graph if graph is not None else build_corexy_belt_routing_graph_3d(
        assembly, include_stock_comparison=False
    )
    corners, _ = _resolve_corexy_corner_pulley_coords_m(assembly, routing=g.routing)
    shaft_xy = {k: np.asarray(v[:2], dtype=float) for k, v in corners.items()}
    pul = g.pulleys
    br = g.branches
    chains: list[BeltChain2D] = []
    plane_z = {"A": g.z_upper_plane_m, "B": g.z_lower_plane_m}

    if g.drive_mode == "awd":
        for bid in ("A1", "A2", "B1", "B2"):
            b = br[bid]
            nodes = [pul[nid] for nid in b.node_ids]
            chains.append(
                _chain_from_vertices(
                    bid, b.belt_plane, plane_z[b.belt_plane], nodes,
                    [bid] * (len(nodes) - 1), shaft_xy, terminal_drive=True,
                )
            )
    else:
        for loop, (b1_id, b2_id) in (("A", ("A1", "A2")), ("B", ("B1", "B2"))):
            b1, b2 = br[b1_id], br[b2_id]
            ids = list(b1.node_ids) + list(reversed(b2.node_ids[:-1]))
            nodes = [pul[nid] for nid in ids]
            n1 = len(b1.node_ids) - 1
            span_ids = [b1_id] * n1 + [b2_id] * (len(ids) - 1 - n1)
            chains.append(
                _chain_from_vertices(
                    loop, b1.belt_plane, plane_z[b1.belt_plane], nodes, span_ids, shaft_xy,
                    terminal_drive=False,
                )
            )

    clamp = pul.get("clamp_r_A") or next(p for p in pul.values() if p.role == "clamp")
    x_th = float(clamp.position_m[0]) - 0.006
    y_th = float(clamp.position_m[1])
    return CoreXYBeltLayout(
        routing=g.routing,
        drive_mode=g.drive_mode,
        ref_toolhead_xy_m=(x_th, y_th),
        chains=tuple(chains),
        z_upper_plane_m=float(g.z_upper_plane_m),
        z_lower_plane_m=float(g.z_lower_plane_m),
    )


def chain_centers_m(chain: BeltChain2D, dx_m: float = 0.0, dy_m: float = 0.0) -> np.ndarray:
    """Pulley centres with the toolhead moved by ``(dx, dy)`` and the gantry by ``dy``."""
    out = np.empty((len(chain.pulleys), 2), dtype=float)
    for i, p in enumerate(chain.pulleys):
        cx, cy = p.center_m
        if p.body == BODY_TOOLHEAD:
            cx, cy = cx + dx_m, cy + dy_m
        elif p.body == BODY_GANTRY:
            cy = cy + dy_m
        out[i] = (cx, cy)
    return out


def evaluate_chain(chain: BeltChain2D, dx_m: float = 0.0, dy_m: float = 0.0) -> ChainGeometry:
    """Exact tangent spans and wrap arcs of ``chain`` at the given toolhead offset."""
    centers = chain_centers_m(chain, dx_m, dy_m)
    n = len(chain.pulleys)
    ns = n - 1
    s0 = np.zeros((ns, 2))
    s1 = np.zeros((ns, 2))
    lengths = np.zeros(ns)
    dirs = np.zeros((ns, 2))
    arr = np.full(n, np.nan)
    dep = np.full(n, np.nan)
    radii = np.array([p.radius_m for p in chain.pulleys], dtype=float)
    for s in range(ns):
        p0, p1 = chain.pulleys[s], chain.pulleys[s + 1]
        t1, t2, u, length = tangent_between_circles(
            centers[s], p0.radius_m, p0.winding, centers[s + 1], p1.radius_m, p1.winding
        )
        s0[s], s1[s], dirs[s], lengths[s] = t1, t2, u, length
        if p0.radius_m > 0.0:
            dep[s] = math.atan2(t1[1] - centers[s][1], t1[0] - centers[s][0])
        if p1.radius_m > 0.0:
            arr[s + 1] = math.atan2(t2[1] - centers[s + 1][1], t2[0] - centers[s + 1][0])
    wrap = np.zeros(n)
    for i, p in enumerate(chain.pulleys):
        if p.radius_m > 0.0 and np.isfinite(arr[i]) and np.isfinite(dep[i]):
            wrap[i] = _wrap_2pi(p.winding * (dep[i] - arr[i]))
    geo = ChainGeometry(
        centers_m=centers,
        span_start_m=s0,
        span_end_m=s1,
        span_length_m=lengths,
        span_dir=dirs,
        arrival_angle_rad=arr,
        departure_angle_rad=dep,
        wrap_rad=wrap,
        radii_m=radii,
    )
    return geo


def chain_reference_angles(chain: BeltChain2D, geo: ChainGeometry) -> np.ndarray:
    """Fixed reference angle on each pulley: mid-arc at ``geo`` (arrival angle on a terminal drive)."""
    ref = np.zeros(len(chain.pulleys))
    for i, p in enumerate(chain.pulleys):
        if p.radius_m <= 0.0:
            continue
        a, d = geo.arrival_angle_rad[i], geo.departure_angle_rad[i]
        if np.isfinite(a) and np.isfinite(d):
            ref[i] = a + p.winding * 0.5 * geo.wrap_rad[i]
        elif np.isfinite(a):
            ref[i] = a
        else:
            ref[i] = d
    return ref


def chain_span_path_lengths_m(
    chain: BeltChain2D, geo: ChainGeometry, ref_angles: np.ndarray
) -> np.ndarray:
    """Belt path length assigned to each span: reference point to reference point.

    Each span owns the arc on its upstream pulley from the reference angle to its departure
    point, the straight tangent, and the arc on its downstream pulley from its arrival point to
    that pulley's reference angle (signed, so it may go negative if a tangent point rotates past
    the reference). A reference point is fixed to the non-rotating pulley frame, so the belt
    material crossing it moves at the pulley's surface speed; summed over the chain these lengths
    give the clamp-to-clamp (or clamp-to-drive-reference) path length.
    """
    out = geo.span_length_m.copy()
    for s in range(chain.n_spans):
        p0, p1 = chain.pulleys[s], chain.pulleys[s + 1]
        if p0.radius_m > 0.0:
            out[s] += p0.radius_m * _wrap_pi(p0.winding * (geo.departure_angle_rad[s] - ref_angles[s]))
        if p1.radius_m > 0.0:
            out[s] += p1.radius_m * _wrap_pi(p1.winding * (ref_angles[s + 1] - geo.arrival_angle_rad[s + 1]))
    return out


def chain_path_length_m(chain: BeltChain2D, dx_m: float = 0.0, dy_m: float = 0.0) -> float:
    """Clamp-to-clamp belt path length (spans plus wraps); clamp-to-drive-arrival on an AWD branch."""
    return evaluate_chain(chain, dx_m, dy_m).path_length_m


def loop_length_variation_mm(
    assembly: AssemblyModel, layout: CoreXYBeltLayout | None = None, n_grid: int = 5
) -> dict[str, dict[str, float]]:
    """Belt path length of every chain over an ``n_grid x n_grid`` grid of toolhead positions.

    An ideal CoreXY keeps each 2WD loop's clamp-to-clamp length constant; any spread here
    changes the belt tension as the carriage moves.
    """
    lay = layout if layout is not None else corexy_belt_layout(assembly)
    bx, by, _ = [float(v) * 1e-3 for v in assembly.spec.kinematics.build_volume_mm]
    rel = getattr(assembly, "toolhead_rel_pos", (0.5, 0.5, 0.5))
    u0, v0 = float(rel[0]), float(rel[1])
    us = np.linspace(0.05, 0.95, max(n_grid, 2))
    # A 2WD chain is a whole clamp-to-clamp loop. AWD chains are single branches: a loop is the
    # sum of the two branches in one belt plane (the motor-to-motor run is fixed).
    groups: dict[str, list[BeltChain2D]] = {}
    for ch in lay.chains:
        groups.setdefault(ch.belt_plane if ch.terminal_drive else ch.chain_id, []).append(ch)
    out: dict[str, dict[str, float]] = {}
    for key, chs in groups.items():
        vals = [
            sum(chain_path_length_m(ch, (u - u0) * bx, (v - v0) * by) for ch in chs)
            for u in us
            for v in us
        ]
        out[key] = {
            "min_mm": round(min(vals) * 1e3, 4),
            "max_mm": round(max(vals) * 1e3, 4),
            "spread_mm": round((max(vals) - min(vals)) * 1e3, 4),
        }
    return out


def belt_paths_to_dict(layout: CoreXYBeltLayout, dx_m: float = 0.0, dy_m: float = 0.0) -> dict:
    """Studio geometry payload: per chain its plane height, pulleys, spans and arcs (mm, rad)."""
    chains_out = []
    for ch in layout.chains:
        geo = evaluate_chain(ch, dx_m, dy_m)
        arcs = []
        for i, p in enumerate(ch.pulleys):
            if p.radius_m <= 0.0 or not (
                np.isfinite(geo.arrival_angle_rad[i]) and np.isfinite(geo.departure_angle_rad[i])
            ):
                continue
            arcs.append(
                {
                    "pulley_id": p.id,
                    "center_mm": [round(float(v) * 1e3, 3) for v in geo.centers_m[i]],
                    "radius_mm": round(p.radius_m * 1e3, 3),
                    "start_rad": round(float(geo.arrival_angle_rad[i]), 5),
                    "sweep_rad": round(float(p.winding * geo.wrap_rad[i]), 5),
                }
            )
        chains_out.append(
            {
                "chain_id": ch.chain_id,
                "belt_plane": ch.belt_plane,
                "z_mm": round(ch.z_m * 1e3, 3),
                "terminal_drive": ch.terminal_drive,
                "pulleys": [p.to_dict() for p in ch.pulleys],
                "spans": [
                    {
                        "branch_id": ch.span_branch_ids[s],
                        "start_mm": [round(float(v) * 1e3, 3) for v in geo.span_start_m[s]],
                        "end_mm": [round(float(v) * 1e3, 3) for v in geo.span_end_m[s]],
                        "length_mm": round(float(geo.span_length_m[s]) * 1e3, 3),
                    }
                    for s in range(ch.n_spans)
                ],
                "arcs": arcs,
                "path_length_mm": round(geo.path_length_m * 1e3, 3),
            }
        )
    return {
        "routing": layout.routing,
        "drive_mode": layout.drive_mode,
        "ref_toolhead_xy_mm": [round(v * 1e3, 3) for v in layout.ref_toolhead_xy_m],
        "chains": chains_out,
    }

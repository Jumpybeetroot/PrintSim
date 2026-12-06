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

A 2WD or AWD loop is one continuous open-ended chain ``clamp -> ... -> drive -> ... -> clamp``:
- 2WD: branch 1, then branch 2 reversed around the single shared rear drive pulley.
- AWD: branch 1 (clamp to rear drive), then the rear + outer-Y return branch (rear drive ->
  rear corner idler -> front drive), then branch 2 reversed (front drive -> XY joint -> clamp).
  Both front and rear drive motors sit on the chain so return-span tension coupling and wrap
  angles are modeled directly.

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
from typing import TYPE_CHECKING, Any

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
            # AWD rear corner return idler flanked by two corner drives: its polyline vertex sits
            # at the exact outer-Y / rear-return tangent intersection, so shift directly inward by
            # (+/-r, -r) rather than using the front drive's inboard active tangent as direction.
            is_awd_return_corner = (
                role == "corner_idler"
                and 0 < i < n - 1
                and str(nodes[i - 1].role) == "drive"
                and str(nodes[i + 1].role) == "drive"
            )
            if is_awd_return_corner:
                wind = 1 if plane == "A" else -1
                sx = 1.0 if wind > 0 else -1.0
                center = np.array([pts[i][0] + sx * radius, pts[i][1] - radius], dtype=float)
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


_MIRROR_STATION: dict[str, str] = {
    "fl": "fr",
    "fr": "fl",
    "rl": "rr",
    "rr": "rl",
    "xy_l": "xy_r",
    "xy_r": "xy_l",
    "toolhead": "toolhead",
}

_MIRROR_BRANCH: dict[str, str] = {
    "A1": "B1",
    "A2": "B2",
    "A_ret": "B_ret",
    "B1": "A1",
    "B2": "A2",
    "B_ret": "A_ret",
}


def _mirror_pulley_id(pid: str) -> str:
    """Mirror a Belt A pulley ID left<->right into its Belt B counterpart."""
    tokens = pid.split("_")
    swaps = {
        "l": "r",
        "r": "l",
        "fl": "fr",
        "fr": "fl",
        "rl": "rr",
        "rr": "rl",
        "lf": "rf",
        "rf": "lf",
        "lr": "rr",
        "A": "B",
        "B": "A",
    }
    # Preserve `xy_rr_A` -> `xy_lr_B` and `xy_lr_A` -> `xy_rr_B` unambiguously
    if pid.startswith("xy_lr_"):
        return "xy_rr_" + ("B" if pid.endswith("_A") else "A")
    if pid.startswith("xy_rr_"):
        return "xy_lr_" + ("B" if pid.endswith("_A") else "A")
    return "_".join(swaps.get(tok, tok) for tok in tokens)


def _mirror_chain_x(
    chain: BeltChain2D,
    frame_w_m: float,
    z_m: float,
    *,
    x_th_m: float | None = None,
) -> BeltChain2D:
    """Exact left-right mirror of a Belt A chain across ``x = frame_w_m / 2`` into Belt B.

    Toolhead clamps mirror about ``x_th_m`` (not ``frame_w_m / 2``) so both belt chains
    terminate at the real toolhead X coordinate even when the carriage is off-center.
    """
    mirrored_pulleys = tuple(
        BeltPulley2D(
            id=_mirror_pulley_id(p.id),
            role=p.role,
            station=_MIRROR_STATION.get(p.station, p.station),
            body=p.body,
            center_m=(
                float((2.0 * x_th_m - p.center_m[0]) if (p.body == BODY_TOOLHEAD and x_th_m is not None) else (frame_w_m - p.center_m[0])),
                float(p.center_m[1]),
            ),
            radius_m=float(p.radius_m),
            winding=-int(p.winding),
            belt_contact=p.belt_contact,
            shaft_architecture=p.shaft_architecture,
            z_overhang_extra_m=float(p.z_overhang_extra_m),
        )
        for p in chain.pulleys
    )
    mirrored_branches = tuple(_MIRROR_BRANCH.get(b, b) for b in chain.span_branch_ids)
    return BeltChain2D(
        chain_id="B",
        belt_plane="B",
        z_m=float(z_m),
        pulleys=mirrored_pulleys,
        span_branch_ids=mirrored_branches,
        terminal_drive=chain.terminal_drive,
    )


def _cad_station_pulleys_world_m(
    assembly: AssemblyModel,
) -> dict[str, list[dict[str, object]]]:
    """Read manifest ``pulleys`` datums for each resolved CAD gantry bracket in world meters.

    Returns ``station_key -> list[{role, plane, contact, x_m, y_m, z_m, pitch_r_m, outer_r_m}]``
    for ``fl``, ``fr``, ``rl``, ``rr``, ``xy_l``, ``xy_r``.  Pure registry JSON lookup (Pyodide-safe).
    """
    from printsim.geometry._builder_gantry import (
        _resolve_cad_corner_mount_assets,
        _resolve_cad_xy_joint_assets,
    )

    spec = assembly.spec
    nodes = {n.id: n.position_m for n in assembly.nodes} if isinstance(assembly.nodes, list) else {
        k: v.position_m for k, v in assembly.nodes.items()
    }
    out: dict[str, list[dict[str, object]]] = {}

    def _add_station(key: str, asset: object | None, candidate_nids: tuple[str, ...]) -> None:
        if asset is None:
            return
        man = getattr(asset, "manifest", None) or {}
        plist = man.get("pulleys")
        if not plist:
            return
        orig = next((nodes[nid] for nid in candidate_nids if nid in nodes), None)
        if orig is None:
            return
        ox, oy, oz = float(orig[0]), float(orig[1]), float(orig[2])
        entries: list[dict[str, object]] = []
        for p in plist:
            xyz = p.get("xyz_mm", [0.0, 0.0, 0.0])
            entries.append(
                {
                    "id": str(p.get("id", "")),
                    "role": str(p.get("role", "idler")),
                    "plane": str(p.get("plane", "upper")),
                    "contact": "teeth" if str(p.get("contact", "toothed")) == "toothed" else "back",
                    "x_m": ox + float(xyz[0]) * 1e-3,
                    "y_m": oy + float(xyz[1]) * 1e-3,
                    "z_m": oz + float(xyz[2]) * 1e-3,
                    "z_rel_m": float(xyz[2]) * 1e-3,
                    "pitch_r_m": float(p.get("pitch_r_mm", 6.366)) * 1e-3,
                    "outer_r_m": float(p.get("outer_r_mm", 6.10)) * 1e-3,
                }
            )
        out[key] = entries

    corners = _resolve_cad_corner_mount_assets(spec)
    _add_station("fl", corners.get("fl"), ("g_fl", "gantry_fl"))
    _add_station("fr", corners.get("fr"), ("g_fr", "gantry_fr"))
    _add_station("rl", corners.get("rl"), ("g_rl", "gantry_rl"))
    _add_station("rr", corners.get("rr"), ("g_rr", "gantry_rr"))

    xy_pair = _resolve_cad_xy_joint_assets(spec)
    if xy_pair is not None:
        _add_station("xy_l", xy_pair[0], ("y_rail_car_l", "y_car_l"))
        _add_station("xy_r", xy_pair[1], ("y_rail_car_r", "y_car_r"))
    return out


def _make_pulley(
    pid: str,
    role: str,
    station: str,
    xy_m: tuple[float, float],
    radius_m: float,
    winding: int,
    belt_contact: str,
    shaft_arch: str,
    z_overhang_extra_m: float = 0.0,
) -> BeltPulley2D:
    return BeltPulley2D(
        id=pid,
        role=role,
        station=station,
        body=_body_for_role(role),
        center_m=(float(xy_m[0]), float(xy_m[1])),
        radius_m=float(radius_m),
        winding=int(winding),
        belt_contact=belt_contact,
        shaft_architecture=shaft_arch,
        z_overhang_extra_m=float(z_overhang_extra_m),
    )


def corexy_belt_layout(
    assembly: AssemblyModel, graph: CoreXYBeltGraph3D | None = None
) -> CoreXYBeltLayout:
    """Build the exact belt chains of a CoreXY assembly at its toolhead position.

    Uses the true physical 3D corner pulley shafts (``pulley_fl``..``pulley_rr`` when baked
    CAD brackets are fitted, with zero 45 mm shortfall) and real kit pulley topologies:

    - **Belt A (Upper plane)** routes Front-Right (``fr``) <-> Rear-Left (``rl``);
    - **Belt B (Lower plane)** is the exact mirror Front-Left (``fl``) <-> Rear-Right (``rr``),
      matching Voron 2.4 / Trident / Monolith AWD / VzBot CAD pulley Z-planes. For CAD kits
      whose baked brackets invert that stack (``monolith_2wd``, ``siboor_awd``), the drawn Z
      heights follow the physical CAD pulley slots.
    - Moving X-spans stay strictly horizontal and moving Y-spans stay strictly vertical so the
      clamp-to-clamp loop length is invariant across the entire build volume.
    """
    from printsim.fea.belt_micromechanics import belt_back_to_cord_m
    from printsim.geometry._builder_gantry import (
        _resolve_corexy_corner_pulley_coords_m,
        build_corexy_belt_routing_graph_3d,
    )
    from printsim.geometry.builder import corexy_frame_centerlines_m
    from printsim.schema import get_profile

    spec = assembly.spec
    if spec.architecture != "corexy":
        raise ValueError("corexy_belt_layout needs a CoreXY spec")

    g = graph if graph is not None else build_corexy_belt_routing_graph_3d(
        assembly, include_stock_comparison=False
    )
    corners, uses_cad = _resolve_corexy_corner_pulley_coords_m(
        assembly, routing=g.routing, preserve_cad_coords=True
    )
    p_fl, p_fr, p_rl, p_rr = corners["fl"], corners["fr"], corners["rl"], corners["rr"]

    w, d, _ = corexy_frame_centerlines_m(spec)
    bx, by, _ = [float(v) * 1e-3 for v in spec.kinematics.build_volume_mm]
    rel = getattr(assembly, "toolhead_rel_pos", (0.5, 0.5, 0.5))
    u = float(min(max(rel[0], 0.05), 0.95))
    v = float(min(max(rel[1], 0.05), 0.95))
    orig_x = 0.5 * (w - bx)
    orig_y = 0.5 * (d - by)
    nodes_map = (
        {n.id: n.position_m for n in assembly.nodes}
        if isinstance(assembly.nodes, list)
        else {k: val.position_m for k, val in assembly.nodes.items()}
    )
    # Anchor X-beam / XY-joint belt layout to the exact solved assembly carriage nodes
    # (never naive orig_y + v*by, which ignores front/rear travel margins & nozzle offsets).
    x_th = float(nodes_map["toolhead"][0]) if "toolhead" in nodes_map else (orig_x + u * bx)
    if "y_rail_car_l" in nodes_map:
        y_th = float(nodes_map["y_rail_car_l"][1])
    elif "y_car_l" in nodes_map:
        y_th = float(nodes_map["y_car_l"][1])
    else:
        y_th = orig_y + v * by
    x_clamp = 0.006

    belt = spec.gantry.belt
    cap = spec.gantry.capstan
    if belt.is_capstan_media and cap.drum_diameter_mm is not None:
        d_c_mm = float(belt.cable_diameter_mm or belt.band_thickness_mm or 0.051)
        r_p = 0.5 * (float(cap.drum_diameter_mm) + d_c_mm) * 1e-3
    else:
        r_p = float(belt.pitch_radius_m)
    r_back_idler = 0.5 * float(belt.effective_back_idler_diameter_mm) * 1e-3
    btc = float(
        belt_back_to_cord_m(
            str(belt.catalog_entry.get("profile_family", "2gt")), core=belt.core
        )
    )
    r_back_cord = r_back_idler + btc
    # Standard 695/F695 smooth idler bearing has 13.0 mm OD (r = 6.5 mm) in Voron & Monolith CAD
    r_695_cord = max(0.0065, r_back_idler) + btc

    is_awd = g.drive_mode == "awd"
    hw_kit = str(g.hardware_kit or "")
    routing = str(g.routing)
    dz_belt = float(g.dz_belt_planes_m)
    cad_pulleys = _cad_station_pulleys_world_m(assembly) if uses_cad else {}
    has_full_cad_pulleys = all(k in cad_pulleys for k in ("fl", "fr", "rl", "rr", "xy_l", "xy_r"))

    motor_arch = "motor_double_shear" if spec.gantry.double_shear_pulleys else "motor_single_shear"
    if routing == "monolith_short":
        idler_arch = "live_shaft"
        guide_arch = "live_shaft"
    elif spec.gantry.double_shear_pulleys:
        idler_arch = "double_shear_bolt"
        guide_arch = "double_shear_bolt"
    else:
        idler_arch = "double_shear_bolt"
        guide_arch = "single_shear_bolt"

    if motor_arch == "motor_single_shear":
        z_ex_motor = 0.5 * dz_belt if routing == "monolith_short" else dz_belt
    elif motor_arch == "motor_double_shear" and routing == "stock_corexy":
        z_ex_motor = 0.5 * dz_belt
    else:
        z_ex_motor = 0.0
    z_ex_idler = 0.0 if idler_arch == "live_shaft" else 0.5 * dz_belt

    if spec.gantry.x_beam_profile == "unsupported_rail":
        x_beam_half_y = 0.006
    else:
        x_beam_half_y = 0.5 * float(get_profile(spec.gantry.x_beam_profile).width_m)

    # Default upper/lower Z planes from graph; CAD kit builders below override with exact
    # physical CAD pulley Z groove heights from each bracket manifest.
    z_gantry = float(nodes_map["g_fl"][2]) if "g_fl" in nodes_map else float(g.z_gantry_m)
    swap_visual_z = uses_cad and (
        (not is_awd and (hw_kit.startswith("monolith_") or hw_kit.startswith("vzbot_")))
        or (is_awd and (hw_kit.startswith("siboor_") or hw_kit.startswith("vzbot_")))
    )
    z_a = float(g.z_lower_plane_m if swap_visual_z else g.z_upper_plane_m)
    z_b = float(g.z_upper_plane_m if swap_visual_z else g.z_lower_plane_m)

    def _pick(
        station: str,
        *,
        plane: str | None = None,
        role: str | None = None,
        contact: str | None = None,
        sort_key: object = None,
    ) -> list[dict[str, object]]:
        items = list(cad_pulleys.get(station, ()))
        if plane is not None:
            items = [p for p in items if p["plane"] == plane]
        if role is not None:
            items = [p for p in items if p["role"] == role]
        if contact is not None:
            items = [p for p in items if p["contact"] == contact]
        if callable(sort_key):
            items.sort(key=sort_key)
        return items

    def _cad_r(p: dict[str, object]) -> float:
        # Honor non-standard user pulley teeth/diameter when spec overrides 20T GT2,
        # otherwise use the exact CAD pulley/bearing cord radius.
        if p["contact"] == "teeth":
            return r_p if abs(r_p - 0.0063662) > 5e-4 else float(p["pitch_r_m"])
        return max(float(p["outer_r_m"]), r_back_idler if r_back_idler > 0.007 else 0.0) + btc

    def _cad_plane_z(plane: str, fallback: float) -> float:
        zs = [
            float(p["z_m"])
            for st in ("fl", "fr", "rl", "rr", "xy_l", "xy_r")
            for p in cad_pulleys.get(st, ())
            if p["plane"] == plane
        ]
        if not zs:
            return fallback
        return float(np.median(zs))

    y_front_max = max(float(p_fl[1]), float(p_fr[1]))
    y_rear_min = min(float(p_rl[1]), float(p_rr[1]))
    # Guard against tiny custom frames where CAD offsets would collide across full Y travel
    y_travel_lo = y_th - (v - 0.05) * by

    pulleys_a: list[BeltPulley2D] = []
    span_ids_a: list[str] = []

    def _first(items: list[dict[str, object]]) -> dict[str, object] | None:
        return items[0] if items else None

    if is_awd:
        # ------------------------------------------------------------------
        # AWD CoreXY: Belt A = Front-Right (fr) <-> Rear-Left (rl)
        #             Belt B = Front-Left  (fl) <-> Rear-Right (rr)
        # ------------------------------------------------------------------
        monolith_awd_ok = False
        if has_full_cad_pulleys and hw_kit.startswith("monolith_"):
            fr_drv = _first(_pick("fr", plane="upper", role="drive"))
            fr_gds = _pick("fr", plane="upper", role="idler")
            rr_cor = _first(_pick("rr", plane="upper", role="idler") or _pick("rr", plane="upper", contact="teeth"))
            rl_drv = _first(_pick("rl", plane="upper", role="drive"))
            rl_gds = _pick("rl", plane="upper", role="idler")
            xy_rf = _first(_pick("xy_r", plane="upper"))
            xy_lr = _first(_pick("xy_l", plane="upper"))
            monolith_awd_ok = all(p is not None for p in (fr_drv, rr_cor, rl_drv, xy_rf, xy_lr))

        siboor_awd_ok = False
        if not monolith_awd_ok and has_full_cad_pulleys and hw_kit.startswith("siboor_"):
            fr_drv = _first(_pick("fr", plane="lower", role="drive"))
            fr_idlers = _pick("fr", plane="lower", role="idler")
            rr_cor = _first(_pick("rr", plane="lower", role="idler"))
            rl_drv = _first(_pick("rl", plane="lower", role="drive"))
            rl_idlers = _pick("rl", plane="lower", role="idler")
            xy_rf = _first(_pick("xy_r", plane="lower"))
            xy_lr = _first(_pick("xy_l", plane="lower"))
            siboor_awd_ok = (
                all(p is not None for p in (fr_drv, rr_cor, rl_drv, xy_rf, xy_lr))
                and len(fr_idlers) >= 3
                and len(rl_idlers) >= 2
            )

        vzbot_awd_ok = False
        if not monolith_awd_ok and not siboor_awd_ok and has_full_cad_pulleys and hw_kit.startswith("vzbot_"):
            fr_drv = _first(_pick("fr", plane="lower", role="drive"))
            fr_gd = _first(_pick("fr", plane="lower", role="idler"))
            fl_cor = _first(_pick("fl", plane="lower", role="idler"))
            rl_drv = _first(_pick("rl", plane="lower", role="drive"))
            xy_rf = _first(_pick("xy_r", plane="lower"))
            xy_lr = _first(_pick("xy_l", plane="lower"))
            vzbot_awd_ok = all(p is not None for p in (fr_drv, fr_gd, fl_cor, rl_drv, xy_rf, xy_lr))

        if monolith_awd_ok:
            # Exact Monolith AWD CAD (LDO CNC, Printed 6/9mm, Sheet 6/9mm, FT/NP):
            # Belt A sits on Upper (+Z) plane: fr(U) + rr_corner(U) + rl(U) + xy_r_front(U) + xy_l_rear(U)
            assert fr_drv is not None and rr_cor is not None and rl_drv is not None and xy_rf is not None and xy_lr is not None
            z_a = _cad_plane_z("upper", z_gantry + 0.0065)
            z_b = _cad_plane_z("lower", z_gantry - 0.0065)

            r_xy_lr = _cad_r(xy_lr)
            r_xy_rf = _cad_r(xy_rf)
            r_fr_d = _cad_r(fr_drv)
            r_rl_d = _cad_r(rl_drv)
            r_rr_c = _cad_r(rr_cor)
            # Common X-span tangent line: xy_lr sits above it (+r), xy_rf sits below it (-r)
            y_belt_x = 0.5 * ((float(xy_lr["y_m"]) - r_xy_lr) + (float(xy_rf["y_m"]) + r_xy_rf))
            can_fg = bool(fr_gds) and (
                math.hypot(float(fr_gds[0]["x_m"]) - float(fr_drv["x_m"]), float(fr_gds[0]["y_m"]) - float(fr_drv["y_m"]))
                > (_cad_r(fr_gds[0]) + r_fr_d + 0.0005)
                and float(xy_rf["y_m"]) > (float(fr_gds[0]["y_m"]) + _cad_r(fr_gds[0]) + r_xy_rf + 0.001)
            )
            if not can_fg:
                # Without the front guide idler, xy_rf_A is placed parametrically at y_belt_x - r_xy_rf;
                # align y_belt_x strictly with xy_lr's lower tangent so the X-span stays horizontal
                # (zero kinematic loop-length variation across X) for oversized pulleys & capstan drums.
                y_belt_x = float(xy_lr["y_m"]) - r_xy_lr
            can_rg = bool(rl_gds) and (
                math.hypot(float(rl_gds[0]["x_m"]) - float(rl_drv["x_m"]), float(rl_gds[0]["y_m"]) - float(rl_drv["y_m"]))
                > (_cad_r(rl_gds[0]) + r_rl_d + 0.0005)
                and (float(rr_cor["x_m"]) - float(rl_gds[0]["x_m"])) > (r_rr_c + _cad_r(rl_gds[0]) + 0.015)
            )

            pulleys_a.append(
                _make_pulley("clamp_r_A", "clamp", "toolhead", (x_th + x_clamp, y_belt_x), 0.0, 0, "none", "clamp")
            )
            if can_fg:
                fg = fr_gds[0]
                pulleys_a.append(
                    _make_pulley("xy_rf_A", "xy_joint_idler", "xy_r", (float(xy_rf["x_m"]), float(xy_rf["y_m"])), r_xy_rf, -1, str(xy_rf["contact"]), idler_arch, z_ex_idler)
                )
                pulleys_a.append(
                    _make_pulley("front_guide_r_A", "guide_idler", "fr", (float(fg["x_m"]), float(fg["y_m"])), _cad_r(fg), -1, str(fg["contact"]), guide_arch, z_ex_idler)
                )
                span_ids_a.extend(["A2", "A2", "A2"])
            else:
                pulleys_a.append(
                    _make_pulley("xy_rf_A", "xy_joint_idler", "xy_r", (float(fr_drv["x_m"]) - r_fr_d - r_xy_rf, y_belt_x - r_xy_rf), r_xy_rf, -1, str(xy_rf["contact"]), idler_arch, z_ex_idler)
                )
                span_ids_a.extend(["A2", "A2"])

            pulleys_a.append(
                _make_pulley("drive_fr_A", "drive", "fr", (float(fr_drv["x_m"]), float(fr_drv["y_m"])), r_fr_d, +1, "teeth", motor_arch, z_ex_motor)
            )
            pulleys_a.append(
                _make_pulley("corner_rr_A", "corner_idler", "rr", (float(rr_cor["x_m"]), float(rr_cor["y_m"])), r_rr_c, +1, str(rr_cor["contact"]), idler_arch, z_ex_idler)
            )
            if can_rg:
                rg = rl_gds[0]
                pulleys_a.append(
                    _make_pulley("rear_guide_l_A", "guide_idler", "rl", (float(rg["x_m"]), float(rg["y_m"])), _cad_r(rg), -1, str(rg["contact"]), guide_arch, z_ex_idler)
                )
                span_ids_a.extend(["A_ret", "A_ret", "A_ret"])
            else:
                span_ids_a.extend(["A_ret", "A_ret"])

            pulleys_a.append(
                _make_pulley("drive_rl_A", "drive", "rl", (float(rl_drv["x_m"]), float(rl_drv["y_m"])), r_rl_d, +1, "teeth", motor_arch, z_ex_motor)
            )
            pulleys_a.append(
                _make_pulley("xy_lr_A", "xy_joint_idler", "xy_l", (float(xy_lr["x_m"]), float(xy_lr["y_m"])), r_xy_lr, +1, str(xy_lr["contact"]), idler_arch, z_ex_idler)
            )
            pulleys_a.append(
                _make_pulley("clamp_l_A", "clamp", "toolhead", (x_th - x_clamp, y_belt_x), 0.0, 0, "none", "clamp")
            )
            span_ids_a.extend(["A1", "A1"])

        elif siboor_awd_ok:
            # Exact Siboor CNC AWD (Voron Trident / 2.4):
            # Belt A sits on Lower (-7.0 mm) plane: fr(L, 1 drive + 3 idlers) + rr_corner(L) + rl(L, 1 drive + 2 idlers)
            # Belt B sits on Upper (+7.0 mm) plane (exact mirror).
            # Every -1 pulley is toothed (xy_rf, drive_fr, drive_rl), every +1 pulley is smooth 695!
            assert fr_drv is not None and rr_cor is not None and rl_drv is not None and xy_rf is not None and xy_lr is not None
            # Sort front-right 3 idlers: top_in (max y), bot_in (min y, min x), bot_out (min y, max x)
            fg_top = max(fr_idlers, key=lambda p: float(p["y_m"]))
            fr_bot = [p for p in fr_idlers if p is not fg_top]
            fg_bot_in = min(fr_bot, key=lambda p: float(p["x_m"]))
            fg_bot_out = max(fr_bot, key=lambda p: float(p["x_m"]))
            rg_top = max(rl_idlers, key=lambda p: float(p["y_m"]))
            rg_bot = min(rl_idlers, key=lambda p: float(p["y_m"]))
            z_a = _cad_plane_z("lower", z_gantry - 0.0070)
            z_b = _cad_plane_z("upper", z_gantry + 0.0070)

            r_xy_rf = _cad_r(xy_rf)
            r_xy_lr = _cad_r(xy_lr)
            # On Siboor AWD lower plane, xy_rf (front 20T) sits below X-span (+r), xy_lr (rear 695) sits above (-r)
            y_belt_x = 0.5 * ((float(xy_rf["y_m"]) + r_xy_rf) + (float(xy_lr["y_m"]) - r_xy_lr))

            pulleys_a = [
                _make_pulley("clamp_r_A", "clamp", "toolhead", (x_th + x_clamp, y_belt_x), 0.0, 0, "none", "clamp"),
                _make_pulley("xy_rf_A", "xy_joint_idler", "xy_r", (float(xy_rf["x_m"]), float(xy_rf["y_m"])), r_xy_rf, -1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("drive_fr_A", "drive", "fr", (float(fr_drv["x_m"]), float(fr_drv["y_m"])), _cad_r(fr_drv), -1, "teeth", motor_arch, z_ex_motor),
                _make_pulley("fg_top_r_A", "guide_idler", "fr", (float(fg_top["x_m"]), float(fg_top["y_m"])), _cad_r(fg_top), +1, "back", guide_arch, z_ex_idler),
                _make_pulley("fg_bot_in_r_A", "guide_idler", "fr", (float(fg_bot_in["x_m"]), float(fg_bot_in["y_m"])), _cad_r(fg_bot_in), +1, "back", guide_arch, z_ex_idler),
                _make_pulley("fg_bot_out_r_A", "guide_idler", "fr", (float(fg_bot_out["x_m"]), float(fg_bot_out["y_m"])), _cad_r(fg_bot_out), +1, "back", guide_arch, z_ex_idler),
                _make_pulley("corner_rr_A", "corner_idler", "rr", (float(rr_cor["x_m"]), float(rr_cor["y_m"])), _cad_r(rr_cor), +1, "back", idler_arch, z_ex_idler),
                _make_pulley("rg_top_l_A", "guide_idler", "rl", (float(rg_top["x_m"]), float(rg_top["y_m"])), _cad_r(rg_top), +1, "back", guide_arch, z_ex_idler),
                _make_pulley("drive_rl_A", "drive", "rl", (float(rl_drv["x_m"]), float(rl_drv["y_m"])), _cad_r(rl_drv), -1, "teeth", motor_arch, z_ex_motor),
                _make_pulley("rg_bot_l_A", "guide_idler", "rl", (float(rg_bot["x_m"]), float(rg_bot["y_m"])), _cad_r(rg_bot), +1, "back", guide_arch, z_ex_idler),
                _make_pulley("xy_lr_A", "xy_joint_idler", "xy_l", (float(xy_lr["x_m"]), float(xy_lr["y_m"])), r_xy_lr, +1, "back", idler_arch, z_ex_idler),
                _make_pulley("clamp_l_A", "clamp", "toolhead", (x_th - x_clamp, y_belt_x), 0.0, 0, "none", "clamp"),
            ]
            span_ids_a = ["A2", "A2", "A_ret", "A_ret", "A_ret", "A_ret", "A_ret", "A_ret", "A1", "A1", "A1"]

        elif vzbot_awd_ok:
            # Exact VzBot 330 AWD CAD: front return span + split-side XY-joint pulleys
            # Belt A sits on Lower (-4.75 mm) plane:
            #   clamp_front -> xy_rf (front of X-beam) -> drive_fr -> front_guide_r -> [FRONT RETURN]
            #   -> corner_fl -> drive_rl (180 deg) -> xy_lr (rear of X-beam) -> clamp_rear
            assert fr_drv is not None and fr_gd is not None and fl_cor is not None and rl_drv is not None and xy_rf is not None and xy_lr is not None
            z_a = _cad_plane_z("lower", z_gantry - 0.00475)
            z_b = _cad_plane_z("upper", z_gantry + 0.00475)

            r_xy_rf = _cad_r(xy_rf)
            r_xy_lr = _cad_r(xy_lr)
            y_clamp_front = float(xy_rf["y_m"]) + r_xy_rf
            y_clamp_rear = float(xy_lr["y_m"]) - r_xy_lr

            pulleys_a = [
                _make_pulley("clamp_r_A", "clamp", "toolhead", (x_th + x_clamp, y_clamp_front), 0.0, 0, "none", "clamp"),
                _make_pulley("xy_rf_A", "xy_joint_idler", "xy_r", (float(xy_rf["x_m"]), float(xy_rf["y_m"])), r_xy_rf, -1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("drive_fr_A", "drive", "fr", (float(fr_drv["x_m"]), float(fr_drv["y_m"])), _cad_r(fr_drv), -1, "teeth", motor_arch, z_ex_motor),
                _make_pulley("front_guide_r_A", "guide_idler", "fr", (float(fr_gd["x_m"]), float(fr_gd["y_m"])), _cad_r(fr_gd), +1, "back", guide_arch, z_ex_idler),
                _make_pulley("corner_fl_A", "corner_idler", "fl", (float(fl_cor["x_m"]), float(fl_cor["y_m"])), _cad_r(fl_cor), -1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("drive_rl_A", "drive", "rl", (float(rl_drv["x_m"]), float(rl_drv["y_m"])), _cad_r(rl_drv), -1, "teeth", motor_arch, z_ex_motor),
                _make_pulley("xy_lr_A", "xy_joint_idler", "xy_l", (float(xy_lr["x_m"]), float(xy_lr["y_m"])), r_xy_lr, +1, "back", idler_arch, z_ex_idler),
                _make_pulley("clamp_l_A", "clamp", "toolhead", (x_th - x_clamp, y_clamp_rear), 0.0, 0, "none", "clamp"),
            ]
            span_ids_a = ["A2", "A2", "A_ret", "A_ret", "A_ret", "A1", "A1"]

        else:
            # Procedural / non-CAD AWD fallback: wrap cleanly onto corner shafts.
            y_belt_x = float(
                np.clip(
                    y_th - (x_beam_half_y + 0.012),
                    y_front_max + r_p + 0.015,
                    y_rear_min - r_p - 0.015,
                )
            )
            same_x_corner = abs(float(p_rr[0]) - float(p_fr[0])) < 2.2 * r_p
            y_corner_rr = float(p_rr[1]) - (0.020 if same_x_corner else 0.0)
            y_corner_rr = max(y_corner_rr, float(p_fr[1]) + 2.5 * r_p)

            pulleys_a = [
                _make_pulley("clamp_r_A", "clamp", "toolhead", (x_th + x_clamp, y_belt_x), 0.0, 0, "none", "clamp"),
                _make_pulley("xy_rf_A", "xy_joint_idler", "xy_r", (float(p_fr[0]) - 2.0 * r_p, y_belt_x - r_p), r_p, -1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("drive_fr_A", "drive", "fr", (float(p_fr[0]), float(p_fr[1])), r_p, +1, "teeth", motor_arch, z_ex_motor),
                _make_pulley("corner_rr_A", "corner_idler", "rr", (float(p_fr[0]), y_corner_rr), r_p, +1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("drive_rl_A", "drive", "rl", (float(p_rl[0]), float(p_rl[1])), r_p, +1, "teeth", motor_arch, z_ex_motor),
                _make_pulley("xy_lr_A", "xy_joint_idler", "xy_l", (float(p_rl[0]), y_belt_x + r_p), r_p, +1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("clamp_l_A", "clamp", "toolhead", (x_th - x_clamp, y_belt_x), 0.0, 0, "none", "clamp"),
            ]
            span_ids_a = ["A2", "A2", "A_ret", "A_ret", "A1", "A1"]
    else:
        # ------------------------------------------------------------------
        # 2WD CoreXY: Belt A = Right-Front -> Rear-Right A-drive -> Rear-Left -> Left-Rear
        # ------------------------------------------------------------------
        voron_2wd_ok = False
        if has_full_cad_pulleys and (hw_kit.startswith("voron_stock") or hw_kit == "ldo_voron_kit"):
            fr_cor = _first(_pick("fr", plane="upper"))
            rr_drv = _first(_pick("rr", plane="upper", role="drive"))
            rr_idlers = _pick("rr", plane="upper", role="idler")
            rl_idlers = _pick("rl", plane="upper", role="idler")
            xy_rf = _first(_pick("xy_r", plane="upper"))
            xy_lr = _first(_pick("xy_l", plane="upper"))
            voron_2wd_ok = (
                all(p is not None for p in (fr_cor, rr_drv, xy_rf, xy_lr))
                and len(rr_idlers) >= 2
                and len(rl_idlers) >= 2
            )

        siboor_2wd_ok = False
        if not voron_2wd_ok and has_full_cad_pulleys and hw_kit.startswith("siboor_"):
            fr_cor = _first(_pick("fr", plane="upper"))
            rr_drv = _first(_pick("rr", plane="upper", role="drive"))
            rr_idlers = _pick("rr", plane="upper", role="idler")
            rl_cor = _first(_pick("rl", plane="upper", role="idler"))
            xy_rf = _first(_pick("xy_r", plane="upper"))
            xy_lr = _first(_pick("xy_l", plane="upper"))
            siboor_2wd_ok = (
                all(p is not None for p in (fr_cor, rr_drv, rl_cor, xy_rf, xy_lr))
                and len(rr_idlers) >= 2
            )

        monolith_2wd_ok = False
        if not voron_2wd_ok and not siboor_2wd_ok and has_full_cad_pulleys and hw_kit.startswith("monolith_"):
            fr_20t = _first(_pick("fr", plane="lower", contact="teeth"))
            fr_695 = _first(_pick("fr", plane="lower", contact="back"))
            rr_drv = _first(_pick("rr", plane="lower", role="drive"))
            rr_gd = _first(_pick("rr", plane="lower", role="idler"))
            rl_cor = _first(_pick("rl", plane="lower", role="idler") or _pick("rl", plane="lower", contact="teeth"))
            xy_rf = _first(_pick("xy_r", plane="lower"))
            xy_lr = _first(_pick("xy_l", plane="lower"))
            monolith_2wd_ok = all(p is not None for p in (fr_20t, fr_695, rr_drv, rr_gd, rl_cor, xy_rf, xy_lr))

        vzbot_2wd_ok = False
        if not voron_2wd_ok and not siboor_2wd_ok and not monolith_2wd_ok and has_full_cad_pulleys and hw_kit.startswith("vzbot_"):
            fr_cor = _first(_pick("fr", plane="lower"))
            fl_cor = _first(_pick("fl", plane="lower"))
            rl_drv = _first(_pick("rl", plane="lower", role="drive"))
            xy_rf = _first(_pick("xy_r", plane="lower"))
            xy_lr = _first(_pick("xy_l", plane="lower"))
            vzbot_2wd_ok = all(p is not None for p in (fr_cor, fl_cor, rl_drv, xy_rf, xy_lr))

        if voron_2wd_ok:
            # Exact Voron Stock / LDO 2WD CAD from manifest pulleys (Upper +5.0 mm = Belt A)
            assert fr_cor is not None and rr_drv is not None and xy_rf is not None and xy_lr is not None
            rg1_r = min(rr_idlers, key=lambda p: float(p["y_m"]))  # (w-19, d-28.5)
            rg2_r = max(rr_idlers, key=lambda p: float(p["y_m"]))  # (w-53, d+2.5)
            rg1_l = min(rl_idlers, key=lambda p: float(p["y_m"]))  # (19, d-28.5)
            rg2_l = max(rl_idlers, key=lambda p: float(p["y_m"]))  # (53, d+2.5)
            z_a = _cad_plane_z("upper", z_gantry + 0.0050)
            z_b = _cad_plane_z("lower", z_gantry - 0.0050)

            r_xy_rf = _cad_r(xy_rf)
            r_xy_lr = _cad_r(xy_lr)
            y_belt_x = 0.5 * ((float(xy_rf["y_m"]) + r_xy_rf) + (float(xy_lr["y_m"]) - r_xy_lr))

            pulleys_a = [
                _make_pulley("clamp_r_A", "clamp", "toolhead", (x_th + x_clamp, y_belt_x), 0.0, 0, "none", "clamp"),
                _make_pulley("xy_rf_A", "xy_joint_idler", "xy_r", (float(xy_rf["x_m"]), float(xy_rf["y_m"])), r_xy_rf, -1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("corner_fr_A", "corner_idler", "fr", (float(fr_cor["x_m"]), float(fr_cor["y_m"])), _cad_r(fr_cor), +1, "back", idler_arch, z_ex_idler),
                _make_pulley("rear_guide_r_A", "guide_idler", "rr", (float(rg1_r["x_m"]), float(rg1_r["y_m"])), _cad_r(rg1_r), +1, "back", guide_arch, z_ex_idler),
                _make_pulley("drive_rr_A", "drive", "rr", (float(rr_drv["x_m"]), float(rr_drv["y_m"])), _cad_r(rr_drv), -1, "teeth", motor_arch, z_ex_motor),
                _make_pulley("rear_outer_r_A", "guide_idler", "rr", (float(rg2_r["x_m"]), float(rg2_r["y_m"])), _cad_r(rg2_r), +1, "back", guide_arch, z_ex_idler),
                _make_pulley("rear_outer_l_A", "guide_idler", "rl", (float(rg2_l["x_m"]), float(rg2_l["y_m"])), _cad_r(rg2_l), +1, "back", guide_arch, z_ex_idler),
                _make_pulley("corner_rl_A", "corner_idler", "rl", (float(rg1_l["x_m"]), float(rg1_l["y_m"])), _cad_r(rg1_l), +1, "back", idler_arch, z_ex_idler),
                _make_pulley("xy_lr_A", "xy_joint_idler", "xy_l", (float(xy_lr["x_m"]), float(xy_lr["y_m"])), r_xy_lr, +1, "back", idler_arch, z_ex_idler),
                _make_pulley("clamp_l_A", "clamp", "toolhead", (x_th - x_clamp, y_belt_x), 0.0, 0, "none", "clamp"),
            ]
            span_ids_a = ["A1", "A1", "A1", "A1", "A2", "A2", "A2", "A2", "A2"]

        elif siboor_2wd_ok:
            # Exact Siboor CNC 2WD CAD (Upper +7.0 mm = Belt A):
            assert fr_cor is not None and rr_drv is not None and rl_cor is not None and xy_rf is not None and xy_lr is not None
            rg_bot = min(rr_idlers, key=lambda p: float(p["y_m"]))
            rg_top = max(rr_idlers, key=lambda p: float(p["y_m"]))
            z_a = _cad_plane_z("upper", z_gantry + 0.0070)
            z_b = _cad_plane_z("lower", z_gantry - 0.0070)

            r_xy_rf = _cad_r(xy_rf)
            r_xy_lr = _cad_r(xy_lr)
            y_belt_x = 0.5 * ((float(xy_rf["y_m"]) + r_xy_rf) + (float(xy_lr["y_m"]) - r_xy_lr))

            pulleys_a = [
                _make_pulley("clamp_r_A", "clamp", "toolhead", (x_th + x_clamp, y_belt_x), 0.0, 0, "none", "clamp"),
                _make_pulley("xy_rf_A", "xy_joint_idler", "xy_r", (float(xy_rf["x_m"]), float(xy_rf["y_m"])), r_xy_rf, -1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("corner_fr_A", "corner_idler", "fr", (float(fr_cor["x_m"]), float(fr_cor["y_m"])), _cad_r(fr_cor), +1, "back", idler_arch, z_ex_idler),
                _make_pulley("rg_bot_r_A", "guide_idler", "rr", (float(rg_bot["x_m"]), float(rg_bot["y_m"])), _cad_r(rg_bot), +1, "back", guide_arch, z_ex_idler),
                _make_pulley("drive_rr_A", "drive", "rr", (float(rr_drv["x_m"]), float(rr_drv["y_m"])), _cad_r(rr_drv), -1, "teeth", motor_arch, z_ex_motor),
                _make_pulley("rg_top_r_A", "guide_idler", "rr", (float(rg_top["x_m"]), float(rg_top["y_m"])), _cad_r(rg_top), +1, "back", guide_arch, z_ex_idler),
                _make_pulley("corner_rl_A", "corner_idler", "rl", (float(rl_cor["x_m"]), float(rl_cor["y_m"])), _cad_r(rl_cor), +1, "back", idler_arch, z_ex_idler),
                _make_pulley("xy_lr_A", "xy_joint_idler", "xy_l", (float(xy_lr["x_m"]), float(xy_lr["y_m"])), r_xy_lr, +1, "back", idler_arch, z_ex_idler),
                _make_pulley("clamp_l_A", "clamp", "toolhead", (x_th - x_clamp, y_belt_x), 0.0, 0, "none", "clamp"),
            ]
            span_ids_a = ["A1", "A1", "A1", "A1", "A2", "A2", "A2", "A2"]

        elif monolith_2wd_ok:
            # Exact Monolith 2WD CAD (Lower -6.5/-5.0 mm = Belt A on fr + rr drive + rl corner):
            assert fr_20t is not None and fr_695 is not None and rr_drv is not None and rr_gd is not None and rl_cor is not None and xy_rf is not None and xy_lr is not None
            z_a = _cad_plane_z("lower", z_gantry - 0.0065)
            z_b = _cad_plane_z("upper", z_gantry + 0.0065)

            r_xy_rf = _cad_r(xy_rf)
            r_xy_lr = _cad_r(xy_lr)
            y_belt_x = 0.5 * ((float(xy_lr["y_m"]) - r_xy_lr) + (float(xy_rf["y_m"]) + r_xy_rf))

            pulleys_a = [
                _make_pulley("clamp_r_A", "clamp", "toolhead", (x_th + x_clamp, y_belt_x), 0.0, 0, "none", "clamp"),
                _make_pulley("xy_rf_A", "xy_joint_idler", "xy_r", (float(xy_rf["x_m"]), float(xy_rf["y_m"])), r_xy_rf, -1, "back", idler_arch, z_ex_idler),
                _make_pulley("corner_fr_A", "corner_idler", "fr", (float(fr_20t["x_m"]), float(fr_20t["y_m"])), _cad_r(fr_20t), +1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("front_guide_r_A", "guide_idler", "fr", (float(fr_695["x_m"]), float(fr_695["y_m"])), _cad_r(fr_695), -1, "back", guide_arch, z_ex_idler),
                _make_pulley("drive_rr_A", "drive", "rr", (float(rr_drv["x_m"]), float(rr_drv["y_m"])), _cad_r(rr_drv), +1, "teeth", motor_arch, z_ex_motor),
                _make_pulley("rear_guide_r_A", "guide_idler", "rr", (float(rr_gd["x_m"]), float(rr_gd["y_m"])), _cad_r(rr_gd), -1, "back", guide_arch, z_ex_idler),
                _make_pulley("corner_rl_A", "corner_idler", "rl", (float(rl_cor["x_m"]), float(rl_cor["y_m"])), _cad_r(rl_cor), +1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("xy_lr_A", "xy_joint_idler", "xy_l", (float(xy_lr["x_m"]), float(xy_lr["y_m"])), r_xy_lr, +1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("clamp_l_A", "clamp", "toolhead", (x_th - x_clamp, y_belt_x), 0.0, 0, "none", "clamp"),
            ]
            span_ids_a = ["A1", "A1", "A1", "A1", "A2", "A2", "A2", "A2"]

        elif vzbot_2wd_ok:
            # Exact VzBot 330 2WD CAD (front return + split-side XY-joint pulleys):
            assert fr_cor is not None and fl_cor is not None and rl_drv is not None and xy_rf is not None and xy_lr is not None
            z_a = _cad_plane_z("lower", z_gantry - 0.00475)
            z_b = _cad_plane_z("upper", z_gantry + 0.00475)

            r_xy_rf = _cad_r(xy_rf)
            r_xy_lr = _cad_r(xy_lr)
            y_clamp_front = float(xy_rf["y_m"]) + r_xy_rf
            y_clamp_rear = float(xy_lr["y_m"]) - r_xy_lr

            pulleys_a = [
                _make_pulley("clamp_r_A", "clamp", "toolhead", (x_th + x_clamp, y_clamp_front), 0.0, 0, "none", "clamp"),
                _make_pulley("xy_rf_A", "xy_joint_idler", "xy_r", (float(xy_rf["x_m"]), float(xy_rf["y_m"])), r_xy_rf, -1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("corner_fr_A", "corner_idler", "fr", (float(fr_cor["x_m"]), float(fr_cor["y_m"])), _cad_r(fr_cor), -1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("corner_fl_A", "corner_idler", "fl", (float(fl_cor["x_m"]), float(fl_cor["y_m"])), _cad_r(fl_cor), -1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("drive_rl_A", "drive", "rl", (float(rl_drv["x_m"]), float(rl_drv["y_m"])), _cad_r(rl_drv), -1, "teeth", motor_arch, z_ex_motor),
                _make_pulley("xy_lr_A", "xy_joint_idler", "xy_l", (float(xy_lr["x_m"]), float(xy_lr["y_m"])), r_xy_lr, +1, "back", idler_arch, z_ex_idler),
                _make_pulley("clamp_l_A", "clamp", "toolhead", (x_th - x_clamp, y_clamp_rear), 0.0, 0, "none", "clamp"),
            ]
            span_ids_a = ["A1", "A1", "A1", "A1", "A2", "A2"]

        else:
            # Procedural / non-CAD 2WD fallback
            y_belt_x = float(
                np.clip(
                    y_th - (x_beam_half_y + 0.012),
                    y_front_max + r_p + 0.015,
                    y_rear_min - r_p - 0.015,
                )
            )
            pulleys_a = [
                _make_pulley("clamp_r_A", "clamp", "toolhead", (x_th + x_clamp, y_belt_x), 0.0, 0, "none", "clamp"),
                _make_pulley("xy_rf_A", "xy_joint_idler", "xy_r", (float(p_fr[0]) - 2.0 * r_p, y_belt_x - r_p), r_p, -1, "teeth", idler_arch, z_ex_idler),
                _make_pulley("corner_fr_A", "corner_idler", "fr", (float(p_fr[0]), float(p_fr[1])), r_p, +1, "teeth", idler_arch, z_ex_idler),
            ]
            span_ids_a = ["A1", "A1"]
            need_rg = abs(float(p_rr[0]) - float(p_fr[0])) > 0.002 and (float(p_rr[1]) - 0.015) > (float(p_fr[1]) + 2.5 * r_p)
            if need_rg:
                rg_xy = (float(p_fr[0]), float(p_rr[1]) - 0.015)
                if math.hypot(rg_xy[0] - float(p_rr[0]), rg_xy[1] - float(p_rr[1])) > (r_p + r_back_cord + 0.001):
                    pulleys_a.append(
                        _make_pulley("rear_guide_r_A", "guide_idler", "rr", rg_xy, r_back_cord, +1, "back", guide_arch, z_ex_idler)
                    )
                    span_ids_a.append("A1")
            pulleys_a.append(
                _make_pulley("drive_rr_A", "drive", "rr", (float(p_rr[0]), float(p_rr[1])), r_p, +1, "teeth", motor_arch, z_ex_motor)
            )
            span_ids_a.append("A1")
            x_corner_rl = float(p_fl[0])
            y_corner_rl = float(p_rl[1]) - (0.020 if abs(float(p_rl[0]) - x_corner_rl) < 2.2 * r_p else 0.0)
            y_corner_rl = max(y_corner_rl, float(p_fl[1]) + 2.5 * r_p)
            pulleys_a.extend(
                [
                    _make_pulley("corner_rl_A", "corner_idler", "rl", (x_corner_rl, y_corner_rl), r_p, +1, "teeth", idler_arch, z_ex_idler),
                    _make_pulley("xy_lr_A", "xy_joint_idler", "xy_l", (x_corner_rl, y_belt_x + r_p), r_p, +1, "teeth", idler_arch, z_ex_idler),
                    _make_pulley("clamp_l_A", "clamp", "toolhead", (x_th - x_clamp, y_belt_x), 0.0, 0, "none", "clamp"),
                ]
            )
            span_ids_a.extend(["A2", "A2", "A2"])

    chain_a = BeltChain2D(
        chain_id="A",
        belt_plane="A",
        z_m=z_a,
        pulleys=tuple(pulleys_a),
        span_branch_ids=tuple(span_ids_a),
        terminal_drive=False,
    )
    chain_b = _mirror_chain_x(chain_a, w, z_b, x_th_m=x_th)

    return CoreXYBeltLayout(
        routing=g.routing,
        drive_mode=g.drive_mode,
        ref_toolhead_xy_m=(x_th, y_th),
        chains=(chain_a, chain_b),
        z_upper_plane_m=max(z_a, z_b),
        z_lower_plane_m=min(z_a, z_b),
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
    """Belt path length of every chain over an ``n_grid x n_grid`` grid of reachable toolhead positions.

    An ideal CoreXY keeps each loop's clamp-to-clamp length constant; any spread here
    changes the belt tension as the carriage moves.  Grid offsets are clamped to the
    physically collision-free travel box between fixed corner pulleys and XY-joint pulleys.
    """
    lay = layout if layout is not None else corexy_belt_layout(assembly)
    bx, by, _ = [float(v) * 1e-3 for v in assembly.spec.kinematics.build_volume_mm]
    rel = getattr(assembly, "toolhead_rel_pos", (0.5, 0.5, 0.5))
    u0, v0 = float(rel[0]), float(rel[1])
    us = np.linspace(0.05, 0.95, max(n_grid, 2))
    # Compute physical collision-free (dx, dy) travel envelope from the chain pulleys themselves
    dx_lo, dx_hi = -1e9, 1e9
    dy_lo, dy_hi = -1e9, 1e9
    margin = 0.002
    for ch in lay.chains:
        # Clamp X bounds against XY-joint idlers
        x_th_pts = [p.center_m[0] for p in ch.pulleys if p.body == BODY_TOOLHEAD]
        x_g_left = [p.center_m[0] + p.radius_m for p in ch.pulleys if p.body == BODY_GANTRY and p.center_m[0] < lay.ref_toolhead_xy_m[0]]
        x_g_right = [p.center_m[0] - p.radius_m for p in ch.pulleys if p.body == BODY_GANTRY and p.center_m[0] > lay.ref_toolhead_xy_m[0]]
        if x_th_pts and x_g_left:
            dx_lo = max(dx_lo, max(x_g_left) + margin - min(x_th_pts))
        if x_th_pts and x_g_right:
            dx_hi = min(dx_hi, min(x_g_right) - margin - max(x_th_pts))
        # Gantry Y bounds against adjacent fixed front/rear pulleys
        for s in range(ch.n_spans):
            p0, p1 = ch.pulleys[s], ch.pulleys[s + 1]
            if p0.body == BODY_GANTRY and p1.body == BODY_FIXED:
                g_p, f_p = p0, p1
            elif p1.body == BODY_GANTRY and p0.body == BODY_FIXED:
                g_p, f_p = p1, p0
            else:
                continue
            sep = g_p.radius_m + f_p.radius_m + margin
            if f_p.center_m[1] < g_p.center_m[1]:
                dy_lo = max(dy_lo, (f_p.center_m[1] + sep) - g_p.center_m[1])
            else:
                dy_hi = min(dy_hi, (f_p.center_m[1] - sep) - g_p.center_m[1])

    dxs = [float(np.clip((u - u0) * bx, dx_lo, dx_hi)) for u in us]
    dys = [float(np.clip((v - v0) * by, dy_lo, dy_hi)) for v in us]

    # A 2WD chain is a whole clamp-to-clamp loop. AWD chains are single branches: a loop is the
    # sum of the two branches in one belt plane (the motor-to-motor run is fixed).
    groups: dict[str, list[BeltChain2D]] = {}
    for ch in lay.chains:
        groups.setdefault(ch.belt_plane if ch.terminal_drive else ch.chain_id, []).append(ch)
    out: dict[str, dict[str, float]] = {}
    for key, chs in groups.items():
        vals = [
            sum(chain_path_length_m(ch, dx, dy) for ch in chs)
            for dx in dxs
            for dy in dys
        ]
        out[key] = {
            "min_mm": round(min(vals) * 1e3, 4),
            "max_mm": round(max(vals) * 1e3, 4),
            "spread_mm": round((max(vals) - min(vals)) * 1e3, 4),
        }
    return out


def classify_belt_span_kind(
    chain: BeltChain2D, span_idx: int, direction_xy: np.ndarray
) -> str:
    """Classify a belt span as ``x_span``, ``y_active``, ``rear_return``, ``outer_y_return``, or ``guide_span``."""
    p0 = chain.pulleys[span_idx]
    p1 = chain.pulleys[span_idx + 1]
    bid = chain.span_branch_ids[span_idx]
    is_x_dom = abs(float(direction_xy[0])) >= abs(float(direction_xy[1]))
    if p0.role == "clamp" or p1.role == "clamp":
        return "x_span"
    if p0.role == "guide_idler" or p1.role == "guide_idler":
        if p0.role == "drive" or p1.role == "drive":
            return "guide_span"
    if bid.endswith("_ret"):
        return "rear_return" if is_x_dom else "outer_y_return"
    if p0.body == BODY_FIXED and p1.body == BODY_FIXED:
        return "rear_return" if is_x_dom else "outer_y_return"
    return "x_span" if is_x_dom else "y_active"


def belt_paths_to_dict(
    layout: CoreXYBeltLayout,
    dx_m: float = 0.0,
    dy_m: float = 0.0,
    *,
    spec: Any | None = None,
) -> dict:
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
                        "span_kind": classify_belt_span_kind(ch, s, geo.span_dir[s]),
                        "start_pulley_id": ch.pulleys[s].id,
                        "end_pulley_id": ch.pulleys[s + 1].id,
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
    out: dict[str, Any] = {
        "routing": layout.routing,
        "drive_mode": layout.drive_mode,
        "ref_toolhead_xy_mm": [round(v * 1e3, 3) for v in layout.ref_toolhead_xy_m],
        "chains": chains_out,
    }
    if spec is not None:
        belt = spec.gantry.belt
        cap = spec.gantry.capstan
        if belt.is_capstan_media or cap.reducer_enabled:
            from printsim.fea.capstan import evaluate_capstan_drive_for_spec

            cap_s = evaluate_capstan_drive_for_spec(spec, "X")
            out["capstan_visual"] = {
                "media_kind": str(belt.body_material),
                "core": str(belt.core),
                "cable_diameter_mm": round(float(belt.cable_diameter_mm or belt.band_thickness_mm or 1.0), 3),
                "band_width_mm": round(float(belt.width_mm), 2),
                "drum_diameter_mm": round(
                    float(cap_s.drum.drum_root_diam_m * 1e3)
                    if cap_s is not None and cap_s.drum is not None
                    else float(belt.pitch_diameter_mm),
                    2,
                ),
                "active_drum_length_mm": round(
                    float(cap_s.drum.active_drum_length_m * 1e3)
                    if cap_s is not None and cap_s.drum is not None
                    else float(belt.hardware_width_mm) + 4.0,
                    1,
                ),
                "wrap_turns": round(float(cap.wrap_turns), 2),
                "groove_style": str(cap.groove_style),
                "reducer_enabled": bool(cap.reducer_enabled),
                "reducer_ratio": round(float(cap_s.reduction_ratio), 3) if cap_s is not None else 1.0,
                "input_pinion_diameter_mm": round(float(cap.input_pinion_diameter_mm), 2),
                "output_drum_diameter_mm": round(float(cap.output_drum_diameter_mm), 2),
            }
    return out

"""Shared machinery for baking machined-metal gantry kit stations as explicit bolted assemblies.

A CNC gantry station (XY joint, corner motor mount, front idler, Z joint) is several machined
aluminium bodies (top and bottom plates, a spine, tensioner blocks) held together, and onto the
rail carriage, frame extrusion, X beam or motor, by the screws in the CAD. The kit recipes
(``bake_monolith_awd_explicit.py`` and the others) describe each station; this module turns that
description into the inputs of ``printsim.cad_assets.explicit_assembly``:

* every machined body is meshed on its own, fully dense and isotropic (no skin, infill or layer
  direction), with a machined-face roughness;
* every screw is read from the CAD solid; a screw through a body into the next one, or into a
  mating body, gets a contact patch per interface and a steel shank
  (``printsim.fea.bolted_joint``);
* a spacer or standoff that a screw clamps between two plates is a tube beam in series with its
  two contact patches;
* a bearing pressed into a plate that carries a port's shaft is a radial seat on that port;
* the two ports are the mating bodies (rail carriage, frame extrusion, X beam, motor), rigid.

Inputs, all stated, none fitted to a machine (``docs/CAD_AND_FEA_PITFALLS.md`` §1I.6):

``MACHINED_AL_RMS_ROUGHNESS_M``
    Milled 6061 faces. Milling gives Ra 0.8-6.3 um, 1.6 um being the usual finish for a mating
    face (ISO 1302 N7; Machinery's Handbook surface-texture chart for milling). Rq = 1.25 Ra for a
    Gaussian height distribution, so Ra 1.6 um is 2.0 um rms. The mating rail carriage, extrusion
    or motor face keeps ``JointInputs.metal_roughness_m`` (1.6 um rms).
``TORQUE_NM_BY_D_MM``
    Tightening torque per screw size for ISO 4762 socket screws, property class 8.8 at
    mu = 0.12: M3 1.3, M4 3.0, M5 5.9 N*m (Zimmer Group, "Tightening torques for mounting screws
    (ISO 4014, ISO 4017, ISO 4762)", https://www.zimmer-group.com/en/td, read 2026-11-28; the same
    class-8.8 values within 0.2 N*m are tabulated by Beckhoff from VDI 2230 at mu = 0.10). Class
    8.8 rather than the 12.9 the screws are made in, because they go into tapped 6061 or into
    drop-in T-nuts in 6063 extrusion, where VDI 2230 Part 1 limits the torque by the internal
    thread's shear strength rather than by the bolt. None of the kit makers publishes a torque
    (LDO Monolith manuals V2/VT batch 1 and batch 2+, read 2026-11-28: "tighten" only).
    Preload = torque / (0.2 d): M3 2170 N, M5 5900 N.
``RIGID_SEAT_K_N_PER_M``
    A bearing seat is rigid here (1e10 N/m, about a hundred times the bracket's own stiffness at
    the shaft) because the shaft's bending and the F695/695 bearings' Hertzian radial stiffness
    are already in the drive-train model (``kinematics/solvers.py``,
    ``compute_per_idler_stiffness_n_m`` and ``idler_shaft_and_bearing_stiffness``).

Why the mating bodies are rigid, and what that leaves out (step 3 of the task, written down so
the next reader does not have to rediscover it):

* Rail carriage (MGN9H/MGN12H block, hardened steel, E = 200 GPa, against 6061 at 69 GPa and a
  block as thick as the plates): rigid is a good approximation for the block body. The ball
  contacts and rail are a separate 6-DOF Hertzian spring in the builder (``fea/components.py``,
  ``y_car_*`` to ``y_rail_car_*``), so they are neither repeated nor lost.
* Motor (NEMA17 can, steel/aluminium housing, its pilot boss in the plate) and shaft: rigid,
  for the reason given under ``RIGID_SEAT_K_N_PER_M``.
* Frame extrusion and X beam (hollow 6063 2020, about as stiff as the bracket): held rigid as a
  body, but a screw that threads into one through a T-nut (``PortDef.tslot``) joins it through the
  slot's local stiffness, computed from the HFS5-2020 section by ``printsim.fea.tslot_joint`` (Tet10
  unit cell: lip tops inside the screw's pressure cone and lip undersides over the T-nut held as one
  body, the section's own beam stiffness removed by a second solve with the whole slice rigid). Per
  M5 drop-in T-nut and a 7.5 mm clamped zone that is about 138 kN/mm along the screw, 115 kN/mm
  across the slot, 774 kN/mm along the extrusion and 8-9 kN*m/rad in rocking, against about
  5800 kN/mm for the screw's contact patch, so the slot lips are the soft part of these joints. The
  extrusion's global bending and torsion stay with the builder's beam elements. The builder's
  XY-joint seam compliances (``fea/components.py::xy_joint_bolted_seam_compliances``, applied in
  ``geometry/_builder_gantry.py::_assemble_xy_joint_with_bolted_seams``) lump the same interface and
  count it twice for an explicit asset.
* CF tube X beam (VzBot): rigid, which overstates the tube wall under the clamp screws; a station
  with such a mate does not get ``"mate_joint_model": "tslot_fe"``.
* A station whose every mate is a T-slot joint or adequately rigid (``PortDef.mate_rigid_adequate``)
  is marked ``"mate_joint_model": "tslot_fe"``. The drive chain's unsourced bracket ceiling still
  applies (``schema/overrides.py``): it stands in for the frame between the pulleys, which the
  drive chain leaves out.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import re
from pathlib import Path
import sys
import time
from typing import Callable

import numpy as np

from printsim.cad_assets.explicit_assembly import (
    BoltSpec,
    BoreSeat,
    JointInputs,
    PrintedBody,
    RigidPort,
    SpacerSpec,
    bolt_from_vertices,
    build_explicit_assembly,
    write_explicit_bundle,
)
from printsim.cad_assets.registry import ASSETS_ROOT
from printsim.fea.print_structure import PrintSettings
from printsim.schema.materials import get_material

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_toolheads_cal02 import _shape_to_trimesh, _walk_named_solids  # noqa: E402

SOLID_METAL = PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0)
MACHINED_AL_RA_M = 1.6e-6
MACHINED_AL_RMS_ROUGHNESS_M = 1.25 * MACHINED_AL_RA_M  # 2.0 um rms (Gaussian Rq = 1.25 Ra)
TORQUE_NM_BY_D_MM = {3.0: 1.3, 4.0: 3.0, 5.0: 5.9}
RIGID_SEAT_K_N_PER_M = 1.0e10
# Mesh sizes from a convergence check on the Monolith AWD stations (port stiffness at 2.5 / 1.8 /
# 1.3 mm): the 7.5 mm XY-joint spine needs 1.3 mm (kx 50.7 / 34.5 / 31.1 kN/mm), the 10 mm corner
# plates are within 4 % at 1.8 mm (kx 198 / 189 / 196 kN/mm).
DEFAULT_MESH_MM = 1.8
THIN_PART_MESH_MM = 1.3
CATEGORY = "gantry_brackets"
TSLOT_LIP_MESH_MM = 0.5  # unit-cell lip mesh: 0.7 -> 0.5 mm moves every term by <= 3 %
SHAFT_RADIUS_MM = 3.0  # a 5 mm motor or idler shaft, with tessellation margin
BOSS_RADIUS_MM = 12.0  # NEMA17 pilot boss, 22 mm diameter, with margin

Box = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


def kit_joint_inputs() -> JointInputs:
    return JointInputs(torque_nm_by_d_mm=dict(TORQUE_NM_BY_D_MM))


@dataclass
class PortDef:
    """A mating body. ``boxes_mm`` in the asset frame; ``from_solids`` adds the bounding boxes of
    CAD solids whose path contains any of those fragments (a motor can and shaft, a rail block)."""

    vp_mm: tuple[float, float, float]
    boxes_mm: list[Box] = field(default_factory=list)
    from_solids: tuple[str, ...] = ()
    # A shaft on this port along this axis through vp: bearings on it become radial seats
    shaft_axis: tuple[float, float, float] | None = None
    label: str = ""
    # A live idler pin held only by its bearings: the seats also hold it along its axis (the
    # F695 flanges shoulder on the plates) and about it (the pulley node is the shaft centre in
    # the frame model; the pulley's spin is a belt-path freedom of the drive-train model, so the
    # structural model locks it, as it does for a motor shaft through the motor's screws).
    seats_hold_axial_and_spin: bool = False
    # Point on the shaft axis when the port datum (kept for placement) is not on the shaft
    shaft_point_mm: tuple[float, float, float] | None = None
    # Bores of the bodies that carry this port's shafts directly (no bearing in the CAD):
    # (centre_mm, axis, radius_mm, half_length_mm) each; they hold radially, and along and about
    # the axis when ``seats_hold_axial_and_spin``
    bore_seats: list = field(default_factory=list)
    # The port is 2020 T-slot extrusion (frame member or X beam): a screw threading into it through
    # a T-nut joins it through the slot's local stiffness (``printsim.fea.tslot_joint``), not rigidly.
    # The T-nut's length is read from T-nut solids in the CAD where there are any; this is the value
    # used where the CAD draws none.
    tslot: bool = False
    tnut_length_mm_if_not_in_cad: float = 13.0
    # Rigid is an adequate model of this mate: a hardened-steel rail carriage (its ball contacts are
    # the builder's Hertzian rail spring), or a motor or idler axle (shaft bending and bearings are in
    # the drive-train model). False for an extrusion without ``tslot``, a CF tube, a gantry corner.
    mate_rigid_adequate: bool = False
    # A screw counts as threading into this port only when its tip is this far inside it
    # (``RigidPort.min_thread_engagement_mm``). None keeps ``Station.tip_port_margin_mm``.
    min_thread_engagement_mm: float | None = None


# What a CAD solid is, for ``Station.classify``
BODY, SCREW, SPACER, BEARING, WASHER, SKIP = "body", "screw", "spacer", "bearing", "washer", "skip"
NUT = "nut"  # a hex nut on a through bolt; only read when ``Station.through_bolt_nuts`` is set


@dataclass
class Station:
    asset_id: str
    step: Path
    to_asset: Callable[[np.ndarray], np.ndarray]
    is_body: Callable[[str], bool]
    port0: PortDef
    port1: PortDef
    material_id: str = "aluminum_6061_t6"
    path_filter: Callable[[str], bool] = lambda path: True
    mesh_mm: float = DEFAULT_MESH_MM
    body_name: Callable[[str], str] = lambda leaf: leaf
    notes: str = ""
    # (path, solid) pairs to read instead of walking ``step`` (a sub-assembly of a larger STEP)
    solids: Callable[[], list] | None = None
    # leaf -> BODY / SCREW / SPACER / BEARING / WASHER / SKIP, or None for the default name rules
    classify: Callable[[str], str | None] | None = None
    # a rigid port a screw passes through between two clamped bodies (an idler post) gets contacts
    ports_between_bodies: bool = False
    # how far beyond a port's volume a screw tip may end and still count as threading into it
    tip_port_margin_mm: float = 0.5
    # surface nodes within this of a port's volume touch it; True: one voxel, as between bodies
    # (a CAD that draws clearance pockets around a mate); False keeps 0.3 mm
    port_touch_by_voxel: bool = False
    # where the T-nut length used when the CAD draws none comes from (stated in the manifest)
    tnut_source_if_not_in_cad: str = ""
    # leaf -> nominal screw diameter (mm) when the CAD models threads (the measured shank then
    # reads the thread, not the size); None measures it
    nominal_d_mm: Callable[[str], float | None] | None = None
    # "tet4": voxel mesh of linear tetrahedra. "tet10": body-fitted quadratic tetrahedra from the CAD
    # solids, for thin-walled plates (a wall of one to three linear elements is far too stiff in
    # bending; ``printsim.fea.tet10``). ``mesh_mm`` is then the largest element edge.
    element: str = "tet4"
    # Read hex nuts (kind NUT: ``classify``, or a leaf name with "nut" that is not a T-nut) and seat
    # them on the through bolt they sit on, so the plate under the nut is clamped as locally as the
    # plate under the head (``explicit_assembly.clamp_cone_radius_mm``). Off by default: a station
    # baked without it keeps its numbers.
    through_bolt_nuts: bool = False
    # leaf, body mesh (asset frame, mm) -> PrintedBody field overrides (material_id, build_dir,
    # settings, surface_roughness_m, mesh_size_mm), or None to leave the solid out. None (the default)
    # keeps every body machined ``material_id`` metal. Used where one station mixes printed, sheet and
    # sintered parts (``bake_monolith_gantry_variants.py``).
    body_spec: Callable[[str, object], dict | None] | None = None
    # bodies -> ``BondedPatch`` list: faces where two bodies touch with no screw through them (a
    # sheet-metal tab in its slot). None (the default) ties bodies only at the screws.
    bonded_patches: Callable[[list], list] | None = None
    # ``build_explicit_assembly(max_anchor_nodes=...)``; None keeps every node of every anchor
    max_anchor_nodes: int | None = None


@dataclass
class PreMeshed:
    """A solid already tessellated (mm), for CAD read once and cached (the 409 MB VzBot STEP)."""

    mesh: object  # trimesh.Trimesh
    volume: float


def _tess(solid, deflection: float):
    if isinstance(solid, PreMeshed):
        return solid.mesh.copy()
    return _shape_to_trimesh(solid, deflection=deflection)


def _leaf(path: str) -> str:
    return path.rsplit("/", 1)[-1]


_HEX_NUT = re.compile(r"(^|[^a-z])(hex|lock|jam|nyloc|nylock|flange)?nuts?($|[^a-z])")


def _is_hex_nut(leaf: str) -> bool:
    """A leaf named as a nut ("M5 Nut", "Ti_M5_Nut", "M5 locknut"), not a T-nut or other slot nut."""
    lo = leaf.lower().replace("_", " ").replace("-", " ")
    if any(k in lo for k in ("t nut", "tnut", "hammer", "roll in", "slot", "spring nut", "insert")):
        return False
    return bool(_HEX_NUT.search(lo))


def _is_screw(leaf: str) -> bool:
    lo = leaf.lower()
    if "set_screw" in lo or "set screw" in lo or "grub" in lo:
        return False
    return any(k in lo for k in ("shcs", "fhcs", "bhcs", "screw", "bolt", "螺丝", "螺钉"))


def _is_clamped_spacer(leaf: str) -> bool:
    lo = leaf.lower()
    return ("spacer" in lo or "standoff" in lo) and "m3" in lo


def _is_bearing(leaf: str) -> bool:
    lo = leaf.lower()
    return "bearing" in lo or "695" in lo or "轴承" in lo


def _bbox(v: np.ndarray, pad: float = 0.0) -> Box:
    lo, hi = v.min(axis=0) - pad, v.max(axis=0) + pad
    return tuple((float(lo[i]), float(hi[i])) for i in range(3))  # type: ignore[return-value]


def _spacer_preload_d_mm(leaf: str) -> float:
    """Screw size that clamps a spacer, from its name ("M5xD8x25_spacer" -> 5); M3 otherwise."""
    m = re.match(r"^m(\d+(?:\.\d+)?)x", leaf.strip().lower())
    return float(m.group(1)) if m else 3.0


def _spacer_from_vertices(name: str, v: np.ndarray, material_id: str, volume_mm3: float,
                          preload_d_mm: float = 3.0) -> SpacerSpec | None:
    c = v.mean(axis=0)
    _, _, vt = np.linalg.svd(v - c, full_matrices=False)
    axis = vt[0]
    s = (v - c) @ axis
    radial = np.linalg.norm((v - c) - np.outer(s, axis), axis=1)
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 3.0:
        return None
    at_ends = (s < lo + 0.3) | (s > hi - 0.3)
    id_ = 2.0 * float(radial[at_ends].min()) if at_ends.any() else 0.0
    # Outside diameter of the tube with the solid's volume over its length (a hex or knurled
    # standoff, or one with threaded ends and a solid middle, gets its mean section)
    od = float(np.sqrt(4.0 * volume_mm3 / (np.pi * (hi - lo)) + id_**2))
    mass = float(get_material(material_id).density_kg_m3) * volume_mm3 * 1e-9
    return SpacerSpec(
        name=name, end_a_mm=tuple(float(x) for x in c + lo * axis), end_b_mm=tuple(float(x) for x in c + hi * axis),
        od_mm=round(od, 2), id_mm=round(id_, 2), material_id=material_id, preload_d_mm=preload_d_mm, mass_kg=mass,
        surface_roughness_m=MACHINED_AL_RMS_ROUGHNESS_M,
    )


def _default_kind(st: Station, leaf: str) -> str:
    if st.is_body(leaf):
        return BODY
    if _is_clamped_spacer(leaf):
        return SPACER
    if _is_bearing(leaf):
        return BEARING
    if _is_screw(leaf):
        return SCREW
    if st.through_bolt_nuts and _is_hex_nut(leaf):
        return NUT
    return SKIP


def _washer_from_vertices(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray] | None:
    """(centre, axis, outside diameter, vertices) of a flat or cup washer."""
    c = v.mean(axis=0)
    _, _, vt = np.linalg.svd(v - c, full_matrices=False)
    axis = vt[2]  # thinnest direction
    s = (v - c) @ axis
    radial = np.linalg.norm((v - c) - np.outer(s, axis), axis=1)
    if float(s.max() - s.min()) <= 0.2:
        return None
    return c, axis, 2.0 * float(radial.max()), v


def _seat_nuts(bolts: list[BoltSpec], nuts: list[np.ndarray]) -> list[BoltSpec]:
    """Give each through bolt the nut that sits on its axis: bearing face and across-flats size.

    A nut is taken when its centre is within 0.6 mm of the bolt axis and all of it lies beyond the
    under-head seat. Its bearing face is its face nearest the head; its bearing diameter is the
    width across flats, read from the widest radius (the corners) times cos 30 deg.
    """
    out = []
    for b in bolts:
        head, tip = np.asarray(b.head_mm, dtype=float), np.asarray(b.tip_mm, dtype=float)
        ax = (tip - head) / max(float(np.linalg.norm(tip - head)), 1e-9)
        for nv in nuts:
            c = nv.mean(axis=0)
            if np.linalg.norm((c - head) - ((c - head) @ ax) * ax) > 0.6:
                continue
            d = nv - head[None, :]
            along = d @ ax
            if along.min() < 1.0:
                continue
            radial = np.linalg.norm(d - np.outer(along, ax), axis=1)
            seat = head + float(along.min()) * ax
            b = replace(b, name=b.name + "+nut", nut_seat_mm=tuple(float(x) for x in seat),
                        nut_bearing_d_mm=round(2.0 * float(radial.max()) * float(np.cos(np.pi / 6.0)), 2))
            break
        out.append(b)
    return out


def _seat_washers(bolts: list[BoltSpec], washers: list) -> list[BoltSpec]:
    """A washer under a screw head moves the bearing face to the washer's underside and widens it.

    A cup washer (the head sits inside it) overlaps the head, so a washer is taken when it is
    coaxial with the screw and reaches from the head to within 1 mm below the under-head point.
    """
    out = []
    for b in bolts:
        head, tip = np.asarray(b.head_mm), np.asarray(b.tip_mm)
        ax = (tip - head) / max(float(np.linalg.norm(tip - head)), 1e-9)
        for c, w_ax, od, wv in washers:
            off = (c - head) - ((c - head) @ ax) * ax
            if np.linalg.norm(off) > 0.6 or abs(abs(float(w_ax @ ax)) - 1.0) > 0.05:
                continue
            s = (wv - head) @ ax
            if s.min() > 0.3 or not (0.0 <= s.max() <= 1.0 + 3.0):
                continue
            head = head + float(s.max()) * ax  # the washer's face on the clamped body
            b = BoltSpec(b.name + "+washer", tuple(float(x) for x in head), b.tip_mm, b.d_mm, round(od, 2))
            break
        out.append(b)
    return out


def collect(st: Station, body_roughness_m: float = MACHINED_AL_RMS_ROUGHNESS_M):
    """Read bodies, screws, spacers, ports and bearing seats of one station from its STEP."""
    import build123d as b3d

    if st.solids is not None:
        pairs = st.solids()
    else:
        if not st.step.exists():
            raise FileNotFoundError(f"Missing STEP: {st.step} (symlink the main checkout's cad_sources/)")
        pairs = _walk_named_solids(b3d.import_step(str(st.step)))
    bodies: list[PrintedBody] = []
    bolts: list[BoltSpec] = []
    spacers: list[SpacerSpec] = []
    washers: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    nuts: list[np.ndarray] = []
    bearings: list[tuple[str, np.ndarray]] = []
    port_boxes: dict[int, list[Box]] = {0: list(st.port0.boxes_mm), 1: list(st.port1.boxes_mm)}
    names_seen: dict[str, int] = {}
    tnut_lengths: list[float] = []
    for path, solid in pairs:
        if not st.path_filter(path):
            continue
        leaf = _leaf(path)
        if "t-nut" in leaf.lower() or "t_nut" in leaf.lower():
            v_tn = np.asarray(_tess(solid, 0.3).vertices, dtype=float)
            if len(v_tn):
                tnut_lengths.append(float(np.ptp(v_tn, axis=0).max()))
        kind = (st.classify(leaf) if st.classify else None) or _default_kind(st, leaf)
        for k, pdef in ((0, st.port0), (1, st.port1)):
            if pdef.from_solids and any(f.lower() in path.lower() for f in pdef.from_solids):
                v = st.to_asset(np.asarray(_tess(solid, 0.3).vertices, dtype=float))
                if len(v) and pdef.shaft_axis is not None:
                    # a motor exported as one solid: its can and its shaft are separate volumes, so the
                    # shaft passing through the plates does not make the plates part of the motor
                    ax = np.asarray(pdef.shaft_axis, dtype=float) / np.linalg.norm(pdef.shaft_axis)
                    sp = np.asarray(pdef.shaft_point_mm or pdef.vp_mm, dtype=float)
                    d = v - sp[None, :]
                    r = np.linalg.norm(d - np.outer(d @ ax, ax), axis=1)
                    # shaft, pilot boss (NEMA17: 22 mm), can: a box around the can alone would take in
                    # the plate pocket the boss sits in
                    bands = (r <= SHAFT_RADIUS_MM, (r > SHAFT_RADIUS_MM) & (r <= BOSS_RADIUS_MM), r > BOSS_RADIUS_MM)
                    for part in (v[b] for b in bands):
                        if len(part) >= 4:
                            port_boxes[k].append(_bbox(part))
                elif len(v):
                    port_boxes[k].append(_bbox(v))
                break
        else:
            if kind == SKIP:
                continue
            if kind == BODY:
                mesh = _tess(solid, 0.1)
                mesh.vertices = st.to_asset(np.asarray(mesh.vertices, dtype=float))
                if mesh.volume < 0:
                    mesh.invert()
                base = st.body_name(leaf)
                n = names_seen.get(base, 0)
                names_seen[base] = n + 1
                name = base if n == 0 else f"{base}_{n + 1}"
                body = PrintedBody(name, mesh, st.material_id, (0.0, 0.0, 1.0), SOLID_METAL,
                                   surface_roughness_m=body_roughness_m,
                                   solid=None if isinstance(solid, PreMeshed) else solid,
                                   solid_to_asset=st.to_asset)
                if st.body_spec is not None:
                    ov = st.body_spec(leaf, mesh)
                    if ov is None:
                        names_seen[base] -= 1
                        continue
                    body = replace(body, **ov)
                bodies.append(body)
                continue
            if float(solid.volume) > 2000.0:
                continue
            if kind == SPACER:
                v = st.to_asset(np.asarray(_tess(solid, 0.03).vertices, dtype=float))
                sp = _spacer_from_vertices(f"{leaf[:28]}@{np.round(v.mean(axis=0), 0).astype(int).tolist()}", v,
                                           st.material_id, float(solid.volume), _spacer_preload_d_mm(leaf))
                if sp is not None:
                    spacers.append(sp)
                continue
            if kind == NUT:
                if st.through_bolt_nuts:
                    nuts.append(st.to_asset(np.asarray(_tess(solid, 0.05).vertices, dtype=float)))
                continue
            if kind == WASHER:
                w = _washer_from_vertices(st.to_asset(np.asarray(_tess(solid, 0.05).vertices, dtype=float)))
                if w is not None:
                    washers.append(w)
                continue
            if kind == BEARING:
                v = st.to_asset(np.asarray(_tess(solid, 0.1).vertices, dtype=float))
                bearings.append((leaf, v))
                continue
            if kind == SCREW:
                v = st.to_asset(np.asarray(_tess(solid, 0.05).vertices, dtype=float))
                if len(v) < 8:
                    continue
                bolt = bolt_from_vertices(f"{leaf[:24]}@{np.round(v.mean(axis=0), 0).astype(int).tolist()}", v)
                d_nom = st.nominal_d_mm(leaf) if (bolt is not None and st.nominal_d_mm) else None
                if d_nom:
                    bolt = BoltSpec(bolt.name, bolt.head_mm, bolt.tip_mm, float(d_nom), bolt.bearing_d_mm)
                # M3 and up: the kits' M2 screws hold switches, not the bracket
                if bolt is not None and 2.5 <= bolt.d_mm <= 6.5:
                    bolts.append(bolt)
    bolts = _seat_washers(bolts, washers)
    bolts = _seat_nuts(bolts, nuts)
    ports = []
    for k, pdef in ((0, st.port0), (1, st.port1)):
        boxes = port_boxes[k]
        if not boxes:
            raise RuntimeError(f"{st.asset_id}: port{k} has no volume")
        ports.append(RigidPort(f"port{k}", tuple(pdef.vp_mm), boxes[0], tuple(boxes[1:]),
                               min_thread_engagement_mm=pdef.min_thread_engagement_mm))
    seats: list[BoreSeat] = []
    for k, pdef in ((0, st.port0), (1, st.port1)):
        if pdef.shaft_axis is None:
            continue
        ax = np.asarray(pdef.shaft_axis, dtype=float)
        ax /= np.linalg.norm(ax)
        p = np.asarray(pdef.shaft_point_mm or pdef.vp_mm, dtype=float)
        for leaf, v in bearings:
            c = 0.5 * (v.min(axis=0) + v.max(axis=0))
            off = (c - p) - ((c - p) @ ax) * ax
            if float(np.linalg.norm(off)) > 1.5:
                continue
            span = (v - c) @ ax
            radial = np.linalg.norm((v - c) - np.outer(span, ax), axis=1)
            # seat on the bearing's outside diameter (the body side), over its width
            seats.append(BoreSeat(
                name=f"{leaf[:20]}@{np.round(c, 0).astype(int).tolist()}", port=f"port{k}",
                centre_mm=tuple(float(x) for x in c), axis=tuple(float(x) for x in ax),
                radius_mm=float(np.percentile(radial, 90)), half_length_mm=0.5 * float(span.max() - span.min()) + 0.3,
                k_radial_n_per_m=RIGID_SEAT_K_N_PER_M,
                k_axial_n_per_m=RIGID_SEAT_K_N_PER_M if pdef.seats_hold_axial_and_spin else 0.0,
                k_twist_nm_per_rad=RIGID_SEAT_K_N_PER_M * 1e-4 if pdef.seats_hold_axial_and_spin else 0.0,
            ))
    for k, pdef in ((0, st.port0), (1, st.port1)):
        for i, (c, ax, r, hl) in enumerate(pdef.bore_seats):
            seats.append(BoreSeat(
                name=f"bore{i}@{np.round(c, 0).astype(int).tolist()}", port=f"port{k}",
                centre_mm=tuple(float(x) for x in c), axis=tuple(float(x) for x in ax),
                radius_mm=float(r), half_length_mm=float(hl), k_radial_n_per_m=RIGID_SEAT_K_N_PER_M,
                k_axial_n_per_m=RIGID_SEAT_K_N_PER_M if pdef.seats_hold_axial_and_spin else 0.0,
                k_twist_nm_per_rad=RIGID_SEAT_K_N_PER_M * 1e-4 if pdef.seats_hold_axial_and_spin else 0.0,
            ))
    st._tnut_lengths_mm = tnut_lengths  # read by bake()
    return bodies, bolts, ports, seats, spacers


def _tslot_port_joint(port: RigidPort, tnut_half_length_mm: float):
    """``f(cone_radius_mm, axis, point_mm) -> 6x6`` for ``build_explicit_assembly(port_joints=...)``."""
    from printsim.fea.tslot_joint import tslot_joint_stiffness_isolated

    def k6(cone_radius_mm: float, axis: np.ndarray, point_mm: np.ndarray) -> np.ndarray:
        # the extrusion the screw is in: the port volume nearest the clamp point; its axis is its long side
        p = np.asarray(point_mm, dtype=float)

        def dist(box):
            lo = np.array([b[0] for b in box])
            hi = np.array([b[1] for b in box])
            return float(np.linalg.norm(np.maximum(0.0, np.maximum(lo - p, p - hi))))

        box = min(port.boxes_mm, key=dist)
        ext = np.array([b[1] - b[0] for b in box])
        x_axis = np.eye(3)[int(np.argmax(ext))]
        z_axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
        x_axis = x_axis - (x_axis @ z_axis) * z_axis
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        # the clamped zone on the slot face cannot be wider than the 20 mm face
        r = float(np.clip(round(2.0 * min(cone_radius_mm, 10.0)) / 2.0, 3.5, 10.0))
        res = tslot_joint_stiffness_isolated(r, round(2.0 * tnut_half_length_mm) / 2.0, h_lip_mm=TSLOT_LIP_MESH_MM,
                                             cache_dir=str(REPO_ROOT / ".cache" / "tslot_joint"))
        R = np.column_stack([x_axis, y_axis, z_axis])
        T = np.zeros((6, 6))
        T[:3, :3] = R
        T[3:, 3:] = R
        return T @ res.k_local @ T.T

    return k6


def bake(st: Station, out_root: Path | None = None, joint: JointInputs | None = None,
         body_roughness_m: float = MACHINED_AL_RMS_ROUGHNESS_M, mesh_mm: float | None = None,
         element: str | None = None, base_manifest: dict | Callable[[], dict] | None = None,
         visual_glb: Path | None = None) -> dict:
    """Bake one station into ``<out_root>/gantry_brackets/<asset_id>`` (default: the tracked asset).

    ``element`` overrides ``Station.element`` (``"tet4"`` or ``"tet10"``). ``base_manifest`` and
    ``visual_glb`` stand in for the tracked asset's manifest and visual (a station baked for the
    first time has neither).
    """
    t0 = time.perf_counter()
    root = Path(out_root) if out_root is not None else ASSETS_ROOT
    bodies, bolts, ports, seats, spacers = collect(st, body_roughness_m)
    joint = joint or kit_joint_inputs()
    tnut = getattr(st, "_tnut_lengths_mm", [])
    port_joints = {}
    tslot_info = {}
    for k, pdef in ((0, st.port0), (1, st.port1)):
        if not pdef.tslot:
            continue
        length = float(np.median(tnut)) if tnut else pdef.tnut_length_mm_if_not_in_cad
        port_joints[f"port{k}"] = _tslot_port_joint(ports[k], 0.5 * length)
        tslot_info[f"port{k}"] = {
            "tnut_length_mm": round(length, 2),
            "tnut_length_source": "T-nut solids in the CAD" if tnut else (st.tnut_source_if_not_in_cad or "stated input"),
            "model": "printsim.fea.tslot_joint (HFS5-2020 Tet10 unit cell, local slot compliance)",
            "lip_mesh_mm": TSLOT_LIP_MESH_MM,
        }
    bonded = st.bonded_patches(bodies) if st.bonded_patches is not None else None
    res = build_explicit_assembly(
        bodies, bolts, ports, mesh_size_mm=mesh_mm or st.mesh_mm, joint=joint, n_modes=6, name=st.asset_id,
        bonded=bonded or None, max_anchor_nodes=st.max_anchor_nodes,
        seats=seats, spacers=spacers, ports_between_bodies=st.ports_between_bodies,
        tip_port_margin_mm=st.tip_port_margin_mm,
        port_touch_tol_mm=float(np.clip((mesh_mm or st.mesh_mm) * 0.62, 0.75, 3.20)) if st.port_touch_by_voxel else None,
        port_joints=port_joints or None,
        element=element or st.element,
    )
    tracked = ASSETS_ROOT / CATEGORY / st.asset_id
    if base_manifest is not None:
        base = dict(base_manifest() if callable(base_manifest) else base_manifest)
    else:
        base = json.loads((tracked / "manifest.json").read_text(encoding="utf-8"))
    base.pop("stiffness_note", None)
    base.pop("mate_joint_model", None)
    if tslot_info:
        res.report["tslot_joints"] = tslot_info
        # every mate of the station is either a rigid steel part or a T-slot joint modelled here
        mates_modelled = all(p.tslot or p.mate_rigid_adequate for p in (st.port0, st.port1))
        if mates_modelled:
            base["mate_joint_model"] = "tslot_fe"
    res.report["mates"] = {
        "port0": st.port0.label, "port1": st.port1.label,
        "treatment": "rigid bodies; see cad_recipes/_gantry_kit_explicit.py for what that covers and leaves out",
    }
    res.report["inputs"]["body_roughness_rms_um"] = round(body_roughness_m * 1e6, 3)
    res.report["inputs"]["rigid_seat_k_n_per_mm"] = RIGID_SEAT_K_N_PER_M * 1e-3
    if st.notes:
        res.report["notes"] = st.notes
    manifest = write_explicit_bundle(res, root / CATEGORY / st.asset_id, base,
                                     visual_glb if visual_glb is not None else tracked / "visual.glb")
    print_report(st.asset_id, res.report, manifest, time.perf_counter() - t0)
    return manifest


def print_report(asset_id: str, report: dict, manifest: dict, seconds: float) -> None:
    print(f"== {asset_id}")
    for name, b in report["bodies"].items():
        print(f"  {name:18s} elems={b['elements']:6d} mass={b['printed_mass_g']:6.1f} g")
    if report["floating_bodies_excluded_from_stiffness"]:
        print("  not tied in by any bolt:", report["floating_bodies_excluded_from_stiffness"])
    for j in report["joints"]:
        if "skipped" in j:
            print(f"  . {j['bolt'][:44]:44s} skipped: {j['skipped']}")
            continue
        made = [f"{c['between'][0]}|{c['between'][1]}" for c in j["contacts"] if "k_normal_n_per_mm" in c]
        shank = j.get("shank") or {}
        print(f"  - {j['bolt'][:44]:44s} M{j.get('nominal_d_mm', j['d_mm']):g} F={j['preload_n']:.0f} N "
              f"contacts={made} shank={shank.get('from')}->{shank.get('to')}")
    for s in report.get("bore_seats", []):
        print(f"  o seat {s}")
    for s in report.get("spacers", []):
        print(f"  = spacer {s}")
    print(f"  k_t={manifest['port_stiffness_n_per_mm']}")
    print(f"  k_r={manifest['port_rot_stiffness_nm_per_rad']}")
    print(f"  mass={manifest['mass_kg'] * 1e3:.1f} g | rigid_max={manifest['rigid_body_max_freq_hz']} Hz | {seconds:.0f} s")


def port_screw_counts(manifest: dict) -> dict[str, int]:
    """How many screws reach each port with a contact patch (for tests and reports)."""
    out = {"port0": 0, "port1": 0}
    for j in manifest["explicit_joint_report"]["joints"]:
        for c in j.get("contacts", []):
            if "k_normal_n_per_mm" not in c:
                continue
            for p in out:
                if p in c["between"]:
                    out[p] += 1
    return out

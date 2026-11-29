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
* Frame extrusion and X beam (hollow 6063 2020, about as stiff as the bracket): the contact
  patch is still right, but a rigid box overstates the extrusion's local compliance under the
  T-nuts (slot-lip bending and the T-nut's own bearing). The builder models those beams with
  beam elements, which carry global bending and torsion but no slot-lip deformation. The
  builder's XY-joint seam compliances (``fea/components.py::xy_joint_bolted_seam_compliances``,
  applied in ``geometry/_builder_gantry.py::_assemble_xy_joint_with_bolted_seams``) do contain
  an extrusion-side term (``e_base1 = E_xbeam``, ``t_base1 = 6 mm``), but lumped with the
  bracket-side and surface terms that this bake now models; keeping it for an explicit asset
  counts the interface twice. No factor is added here for the slot lips; it is reported as a
  modelling gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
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


def _leaf(path: str) -> str:
    return path.rsplit("/", 1)[-1]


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


def _spacer_from_vertices(name: str, v: np.ndarray, material_id: str, volume_mm3: float) -> SpacerSpec | None:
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
        od_mm=round(od, 2), id_mm=round(id_, 2), material_id=material_id, preload_d_mm=3.0, mass_kg=mass,
        surface_roughness_m=MACHINED_AL_RMS_ROUGHNESS_M,
    )


def collect(st: Station, body_roughness_m: float = MACHINED_AL_RMS_ROUGHNESS_M):
    """Read bodies, screws, spacers, ports and bearing seats of one station from its STEP."""
    import build123d as b3d

    if not st.step.exists():
        raise FileNotFoundError(f"Missing STEP: {st.step} (symlink the main checkout's cad_sources/)")
    root = b3d.import_step(str(st.step))
    bodies: list[PrintedBody] = []
    bolts: list[BoltSpec] = []
    spacers: list[SpacerSpec] = []
    bearings: list[tuple[str, np.ndarray]] = []
    port_boxes: dict[int, list[Box]] = {0: list(st.port0.boxes_mm), 1: list(st.port1.boxes_mm)}
    names_seen: dict[str, int] = {}
    for path, solid in _walk_named_solids(root):
        if not st.path_filter(path):
            continue
        leaf = _leaf(path)
        for k, pdef in ((0, st.port0), (1, st.port1)):
            if pdef.from_solids and any(f.lower() in path.lower() for f in pdef.from_solids):
                v = st.to_asset(np.asarray(_shape_to_trimesh(solid, deflection=0.3).vertices, dtype=float))
                if len(v):
                    port_boxes[k].append(_bbox(v))
                break
        else:
            if st.is_body(leaf):
                mesh = _shape_to_trimesh(solid, deflection=0.1)
                mesh.vertices = st.to_asset(np.asarray(mesh.vertices, dtype=float))
                if mesh.volume < 0:
                    mesh.invert()
                base = st.body_name(leaf)
                n = names_seen.get(base, 0)
                names_seen[base] = n + 1
                name = base if n == 0 else f"{base}_{n + 1}"
                bodies.append(PrintedBody(name, mesh, st.material_id, (0.0, 0.0, 1.0), SOLID_METAL,
                                          surface_roughness_m=body_roughness_m))
                continue
            if float(solid.volume) > 2000.0:
                continue
            if _is_clamped_spacer(leaf):
                v = st.to_asset(np.asarray(_shape_to_trimesh(solid, deflection=0.03).vertices, dtype=float))
                sp = _spacer_from_vertices(f"{leaf[:28]}@{np.round(v.mean(axis=0), 0).astype(int).tolist()}", v,
                                           st.material_id, float(solid.volume))
                if sp is not None:
                    spacers.append(sp)
                continue
            if _is_bearing(leaf):
                v = st.to_asset(np.asarray(_shape_to_trimesh(solid, deflection=0.1).vertices, dtype=float))
                bearings.append((leaf, v))
                continue
            if _is_screw(leaf):
                v = st.to_asset(np.asarray(_shape_to_trimesh(solid, deflection=0.05).vertices, dtype=float))
                if len(v) < 8:
                    continue
                bolt = bolt_from_vertices(f"{leaf[:24]}@{np.round(v.mean(axis=0), 0).astype(int).tolist()}", v)
                if bolt is not None and 2.0 <= bolt.d_mm <= 6.5:
                    bolts.append(bolt)
    ports = []
    for k, pdef in ((0, st.port0), (1, st.port1)):
        boxes = port_boxes[k]
        if not boxes:
            raise RuntimeError(f"{st.asset_id}: port{k} has no volume")
        ports.append(RigidPort(f"port{k}", tuple(pdef.vp_mm), boxes[0], tuple(boxes[1:])))
    seats: list[BoreSeat] = []
    for k, pdef in ((0, st.port0), (1, st.port1)):
        if pdef.shaft_axis is None:
            continue
        ax = np.asarray(pdef.shaft_axis, dtype=float)
        ax /= np.linalg.norm(ax)
        p = np.asarray(pdef.vp_mm, dtype=float)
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
    return bodies, bolts, ports, seats, spacers


def bake(st: Station, out_root: Path | None = None, joint: JointInputs | None = None,
         body_roughness_m: float = MACHINED_AL_RMS_ROUGHNESS_M, mesh_mm: float | None = None) -> dict:
    """Bake one station into ``<out_root>/gantry_brackets/<asset_id>`` (default: the tracked asset)."""
    t0 = time.perf_counter()
    root = Path(out_root) if out_root is not None else ASSETS_ROOT
    bodies, bolts, ports, seats, spacers = collect(st, body_roughness_m)
    joint = joint or kit_joint_inputs()
    res = build_explicit_assembly(
        bodies, bolts, ports, mesh_size_mm=mesh_mm or st.mesh_mm, joint=joint, n_modes=6, name=st.asset_id,
        seats=seats, spacers=spacers,
    )
    tracked = ASSETS_ROOT / CATEGORY / st.asset_id
    base = json.loads((tracked / "manifest.json").read_text(encoding="utf-8"))
    base.pop("stiffness_note", None)
    res.report["mates"] = {
        "port0": st.port0.label, "port1": st.port1.label,
        "treatment": "rigid bodies; see cad_recipes/_gantry_kit_explicit.py for what that covers and leaves out",
    }
    res.report["inputs"]["body_roughness_rms_um"] = round(body_roughness_m * 1e6, 3)
    res.report["inputs"]["rigid_seat_k_n_per_mm"] = RIGID_SEAT_K_N_PER_M * 1e-3
    if st.notes:
        res.report["notes"] = st.notes
    manifest = write_explicit_bundle(res, root / CATEGORY / st.asset_id, base, tracked / "visual.glb")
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

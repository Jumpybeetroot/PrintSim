"""Shared reader and baker for the printed Voron gantry and Z parts as explicit bolted assemblies.

Used by ``bake_voron_xy_joint_explicit.py``, ``bake_voron_ab_drive_explicit.py``,
``bake_trident_z_mount_explicit.py`` and ``bake_voron_24_z_joint_explicit.py``. Each of those
lists its printed bodies, its two rigid ports and the screws to leave out; this module reads them
from the official Voron STEP assemblies, finds each body's print orientation and bakes the
two-port superelement with ``printsim.cad_assets.explicit_assembly`` (pitfalls §1I).

What is modelled, per station:

* every printed body meshed on its own, ABS, with Voron's print settings: solid skin within
  ``walls x line width`` of a side face or ``top/bottom layers x layer height`` of an up- or
  down-facing one, open-cell infill deeper in, and the filament's layer-direction weakness turned
  to that body's build direction;
* the build direction read from Voron's own STL of that part. The STLs in the Voron repositories
  are laid out in print orientation (the face that goes on the bed at Z = 0), so registering the
  STL onto the assembled STEP body gives the direction the part was printed in, not a guess;
* every screw in the station's STEP sub-assembly, as a contact patch between each pair of
  clamped bodies plus a steel shank (preload from torque, rough-contact normal stiffness,
  Mindlin tangential ratio, 30 degree pressure cone);
* the steel idler stacks (F695 bearings, 1 mm M5 spacers, GT2 idlers) that an M5 shaft screw
  clamps between two printed bodies, as solid steel bodies with machined faces;
* the mating metal the station bolts to (frame extrusions, X beam, rail carriage, motor) as the
  two rigid ports, at the same ``port0_mm`` / ``port1_mm`` datums as the fused bake, so the
  builder places the asset exactly where it did.

Not modelled, by the method's scope: contact outside the clamped zone of a screw (a beam end
pressed into a pocket, a part resting on a face without a screw through it).

Print settings, from the Voron Design printing guidelines (docs.vorondesign.com, "Print Settings",
as published for the Voron 2.4 and Trident; quoted from the documentation, not re-read in this
session): layer height 0.2 mm, extrusion width forced 0.4 mm, 4 walls, 5 solid top and bottom
layers, 40 % infill (grid, gyroid, honeycomb, triangle or cubic). PrintDB's
``assemblies/gantries/voron-stock-abs-xy-joints-pair`` records the same 4 walls / 40 % / 0.2 mm.
The infill pattern is not modelled; all of the listed ones are bending-dominated open cells, for
which the Gibson-Ashby law with exponent 2 is used. None of these is adjusted to a measurement.

The STEP files are large (185 MB Trident, 241 MB Voron 2.4). The solids of each station are kept in
``.cache/voron_gantry/<asset>.pkl`` (gitignored) after the first read, keyed on the STEP's size and
modification time; delete the folder to force a fresh read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Callable

import numpy as np

from printsim.cad_assets.explicit_assembly import (
    METAL_SURFACE_ROUGHNESS_M,
    BoltSpec,
    JointInputs,
    PrintedBody,
    RigidPort,
    bodies_along_bolt,
    bolt_from_vertices,
    build_explicit_assembly,
    write_explicit_bundle,
)
from printsim.cad_assets.registry import ASSETS_ROOT, clear_asset_cache
from printsim.fea.print_structure import PrintSettings

REPO = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO / ".cache" / "voron_gantry"
CAD_SOURCES = REPO / "cad_sources"
STEP_FILES = {
    "trident": CAD_SOURCES / "voron_trident" / "extracted" / "trident_assembly.step",
    "v24": CAD_SOURCES / "voron_24" / "extracted" / "Voron_2.4r2_Assembly.step",
}
STL_ROOTS = {
    "trident": CAD_SOURCES / "voron_trident" / "stls_repo" / "STLs",
    "v24": CAD_SOURCES / "voron_24" / "stls_repo" / "STLs",
}
SOURCE_URLS = {
    "trident": "https://github.com/VoronDesign/Voron-Trident",
    "v24": "https://github.com/VoronDesign/Voron-2",
}

# Station sub-assembly and the shift that puts its datum at the asset origin (same values as the
# fused bake in scripts/bake_voron_kits.py, so ports and visuals stay where they were).
STATIONS: dict[str, tuple[str, list[str], tuple[float, float, float]]] = {
    "voron_stock_rear_left": ("trident", ["Gantry", "B/A_Drives", "B_Drive"], (390.0, -390.0, 160.0)),
    "voron_stock_rear_right": ("trident", ["Gantry", "B/A_Drives", "A_Drive"], (0.0, -390.0, 160.0)),
    "voron_stock_front_left": ("trident", ["Gantry", "Front_Idler_B"], (390.0, 0.0, 160.0)),
    "voron_stock_front_right": ("trident", ["Gantry", "Front_Idler_A"], (0.0, 0.0, 160.0)),
    "voron_stock_xy_left": ("trident", ["Gantry", "X_Axis", "XY_Joint_-_Left"], (390.0, -211.0, 160.0)),
    "voron_stock_xy_right": ("trident", ["Gantry", "X_Axis", "XY_Joint_-_Right"], (0.0, -211.0, 160.0)),
    "voron_trident_z_mount_left": ("trident", ["Z_Assembly", "Z_Motors", "Z_Stepper_Left"], (390.0, 0.0, 510.0)),
    "voron_trident_z_mount_right": ("trident", ["Z_Assembly", "Z_Motors", "Z_Stepper_Right"], (0.0, 0.0, 510.0)),
    "voron_trident_z_mount_rear": ("trident", ["Z_Assembly", "Z_Motors", "Z_Stepper_Rear"], (195.0, -390.0, 510.0)),
    "voron_trident_bed_arm_left": ("trident", ["Z_Assembly", "Z_Left"], (390.0, 0.0, 243.3)),
    "voron_trident_bed_arm_right": ("trident", ["Z_Assembly", "Z_Right"], (0.0, 0.0, 243.3)),
    "voron_trident_bed_arm_rear": ("trident", ["Z_Assembly", "Z_Rear"], (195.0, -390.0, 243.3)),
    "voron_24_z_drive_left": ("v24", ["Z_Assembly", "Z_Belt_Drive_A__1_"], (68.0, 28.0, 48.1)),
    "voron_24_z_drive_right": ("v24", ["Z_Assembly", "Z_Belt_Drive_B__1_"], (-322.0, 28.0, 48.1)),
    "voron_24_z_joint": ("v24", ["Gantry", "Z_Joints", "Z_Joint__1_"], (68.0, 28.0, -78.0)),
}

MATERIAL_ID = "abs_printed"
STEEL_ID = "steel_4140"
VORON_PRINT_SETTINGS = PrintSettings(
    walls=4, top_bottom_layers=5, infill_fraction=0.40, line_width_m=0.40e-3, layer_height_m=0.20e-3
)
SOLID_STEEL = PrintSettings(walls=1000, top_bottom_layers=1000, infill_fraction=1.0)
DEFAULT_MESH_MM = 2.0
# A screw threads into a port (T-nut, carriage, motor) only if its tip is this far inside it. Every
# such screw in these stations engages 2-5 mm; an M5 idler screw that ends flush with the motor
# face (into a heat-set insert in the printed part) must not count.
MIN_THREAD_ENGAGEMENT_MM = 1.0

Box = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]

# Leaf-name tests (lower case). Screws are matched on the leaf, never on a parent folder (§1F).
_SCREW_KEYS = ("shcs", "bhcs", "fhcs", "screw")
_NOT_A_SCREW = ("nut", "heat_set", "insert", "washer", "t-nut", "spacer", "shim", "standoff")
_STACK_KEYS = ("f695", "625", "spacer", "shim", "idler", "bearing")


# ---------------------------------------------------------------------------
# Reading the STEP
# ---------------------------------------------------------------------------


def _step_key(step: Path) -> str:
    st = step.stat()
    return f"{step.name}:{st.st_size}:{int(st.st_mtime)}"


def _read_step_stations(kind: str, wanted: list[str]) -> None:
    """Read one STEP and cache the solids of the requested stations (plus nearby solids)."""
    import build123d as b3d

    sys.path.insert(0, str(REPO / "scripts"))
    from bake_voron_kits import _find_step_node, _walk_named_solids

    step = STEP_FILES[kind]
    t0 = time.perf_counter()
    print(f"  reading {step.name} (minutes) ...", flush=True)
    root = b3d.import_step(str(step))
    every = _walk_named_solids(root, "", None)
    boxes = []
    for _, s in every:
        bb = s.bounding_box()
        boxes.append(np.array([bb.min.X, bb.min.Y, bb.min.Z, bb.max.X, bb.max.Y, bb.max.Z]))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for aid in wanted:
        _, parts, shift = STATIONS[aid]
        node, loc = _find_step_node(root, parts)
        sh = b3d.Location(shift)
        items = [(p, b3d.Solid(s.moved(sh).wrapped)) for p, s in _walk_named_solids(node, "", loc)]
        lo = np.min([[s.bounding_box().min.X, s.bounding_box().min.Y, s.bounding_box().min.Z] for _, s in items], axis=0) - 5.0
        hi = np.max([[s.bounding_box().max.X, s.bounding_box().max.Y, s.bounding_box().max.Z] for _, s in items], axis=0) + 5.0
        prefix = "/".join(parts)
        neigh = [
            (p, b3d.Solid(s.moved(sh).wrapped))
            for (p, s), b in zip(every, boxes)
            if prefix not in p and np.all(b[3:] + shift >= lo) and np.all(b[:3] + shift <= hi)
        ]
        with open(CACHE_DIR / f"{aid}.pkl", "wb") as fh:
            pickle.dump({"step_key": _step_key(step), "items": items, "neighbours": neigh}, fh)
    print(f"  read {step.name} in {time.perf_counter() - t0:.0f} s", flush=True)


def load_station(asset_id: str) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]]]:
    """``(items, neighbours)`` of a station in the asset frame: its own solids and the solids near it."""
    kind = STATIONS[asset_id][0]
    path = CACHE_DIR / f"{asset_id}.pkl"
    data = None
    if path.is_file():
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        if data.get("step_key") != _step_key(STEP_FILES[kind]):
            data = None
    if data is None:
        _read_step_stations(kind, [a for a, v in STATIONS.items() if v[0] == kind])
        with open(path, "rb") as fh:
            data = pickle.load(fh)
    return data["items"], data["neighbours"]


def leaf(path: str) -> str:
    return path.lower().split("/")[-1]


def to_mesh(solid: Any, deflection: float = 0.3) -> Any:
    sys.path.insert(0, str(REPO / "scripts"))
    from bake_voron_kits import _shape_to_trimesh

    return _shape_to_trimesh(solid, deflection=deflection)


def bbox(solids: list[Any], pad_mm: float = 0.0) -> Box:
    lo = np.min([[s.bounding_box().min.X, s.bounding_box().min.Y, s.bounding_box().min.Z] for s in solids], axis=0)
    hi = np.max([[s.bounding_box().max.X, s.bounding_box().max.Y, s.bounding_box().max.Z] for s in solids], axis=0)
    return tuple((float(a) - pad_mm, float(b) + pad_mm) for a, b in zip(lo, hi))  # type: ignore[return-value]


def clip_box(box: Box, limits: Box) -> Box:
    return tuple((max(a, la), min(b, lb)) for (a, b), (la, lb) in zip(box, limits))  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Print orientation from Voron's print-oriented STLs
# ---------------------------------------------------------------------------


def _surface_points(mesh_mm: Any, n: int, seed: int) -> np.ndarray:
    import trimesh

    pts, _ = trimesh.sample.sample_surface(mesh_mm, n, seed=seed)
    return np.asarray(pts, dtype=float)


def _kabsch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def register_rigid(a_pts: np.ndarray, b_pts: np.ndarray, iters: int = 60) -> tuple[np.ndarray, np.ndarray, float]:
    """Proper rotation ``R`` and shift ``t`` with ``R a + t ~ b`` (principal axes, then point-to-point ICP).

    Every one of the 24 proper axis assignments of the principal frames is tried, so a part whose
    principal moments are close cannot lock onto the wrong one. Returns ``(R, t, mean distance)``.
    """
    import itertools

    from scipy.spatial import cKDTree

    tree = cKDTree(b_pts)
    ca, cb = a_pts.mean(axis=0), b_pts.mean(axis=0)
    _, Va = np.linalg.eigh(np.cov((a_pts - ca).T))
    _, Vb = np.linalg.eigh(np.cov((b_pts - cb).T))
    best = (np.eye(3), cb - ca, np.inf)
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            P = np.zeros((3, 3))
            for i, j in enumerate(perm):
                P[j, i] = signs[i]
            R = Vb @ P @ Va.T
            if np.linalg.det(R) < 0.0:
                continue
            t = cb - R @ ca
            for _ in range(iters):
                moved = a_pts @ R.T + t
                _, idx = tree.query(moved)
                R, t = _kabsch(a_pts, b_pts[idx])
            dist, _ = tree.query(a_pts @ R.T + t)
            err = float(np.mean(dist))
            if err < best[2]:
                best = (R, t, err)
    return best


def build_dir_from_stl(mesh_mm: Any, stl_path: Path) -> tuple[tuple[float, float, float], dict[str, Any]]:
    """Build direction of an assembled body, from the STL Voron publishes in print orientation.

    The STL is registered onto the body (principal axes, then ICP); the STL's +Z, the direction
    away from the print bed, is mapped back into the asset frame. Returns the unit direction and
    the registration residual (mean and 95th-percentile surface distance, mm) so a bad match shows.
    """
    import trimesh

    from scipy.spatial import cKDTree

    stl = trimesh.load(str(stl_path), force="mesh")
    if float(np.ptp(stl.vertices[:, 2])) <= 0.0:
        raise ValueError(f"{stl_path.name}: empty STL")
    a = _surface_points(mesh_mm, 4000, 1)
    b = _surface_points(stl, 12000, 2)
    R, t, _ = register_rigid(a, b)
    check = _surface_points(mesh_mm, 6000, 3) @ R.T + t
    dist, _ = cKDTree(_surface_points(stl, 40000, 4)).query(check)
    d = R.T @ np.array([0.0, 0.0, 1.0])
    d = d / float(np.linalg.norm(d))
    # snap to a frame axis when the part sits square on the bed (within 2 degrees)
    k = int(np.argmax(np.abs(d)))
    if abs(d[k]) > math.cos(math.radians(2.0)):
        sign = 1.0 if d[k] > 0 else -1.0
        d = np.zeros(3)
        d[k] = sign  # the sign says which face was on the bed; the print structure uses (n . b)^2
    stats = {
        "stl": str(stl_path.relative_to(CAD_SOURCES)),
        "registration_mean_mm": round(float(np.mean(dist)), 3),
        "registration_p95_mm": round(float(np.percentile(dist, 95)), 3),
        "stl_volume_mm3": round(float(abs(stl.volume)), 0),
        "step_volume_mm3": round(float(abs(mesh_mm.volume)), 0),
    }
    return (float(d[0]), float(d[1]), float(d[2])), stats


# ---------------------------------------------------------------------------
# Screws and steel stacks
# ---------------------------------------------------------------------------


def is_screw(leaf_name: str) -> bool:
    return any(k in leaf_name for k in _SCREW_KEYS) and not any(k in leaf_name for k in _NOT_A_SCREW)


def read_bolts(items: list[tuple[str, Any]], skip: Callable[[str], bool] = lambda p: False) -> list[BoltSpec]:
    """Every screw of the station, geometry from finely tessellated vertices."""
    bolts: list[BoltSpec] = []
    for path, solid in items:
        lf = leaf(path)
        if skip(path.lower()) or not is_screw(lf):
            continue
        verts = np.asarray(to_mesh(solid, deflection=0.05).vertices, dtype=float)
        centre = np.round(verts.mean(axis=0), 0).astype(int).tolist()
        bolt = bolt_from_vertices(f"{lf[:22]}@{centre}", verts)
        if bolt is not None and 1.5 <= bolt.d_mm <= 5.5:
            bolts.append(bolt)
    return bolts


def steel_stacks(items: list[tuple[str, Any]], bolts: list[BoltSpec]) -> list[PrintedBody]:
    """Steel idler stacks clamped by a shaft screw: one solid steel body per screw that has one."""
    import trimesh

    # The Voron STEPs draw a generic and a Gates GT2 idler in the same place (alternatives): keep
    # the Gates one, as two overlapping solids would not mesh as one body.
    parts = [
        (p, s)
        for p, s in items
        if any(k in leaf(p) for k in _STACK_KEYS) and not is_screw(leaf(p)) and not leaf(p).startswith("gt2_20t_idler__")
    ]
    out: list[PrintedBody] = []
    used: set[int] = set()
    for b in bolts:
        head, tip = np.asarray(b.head_mm), np.asarray(b.tip_mm)
        axis = (tip - head) / max(float(np.linalg.norm(tip - head)), 1e-9)
        members = []
        for i, (p, s) in enumerate(parts):
            if i in used:
                continue
            cc = s.center()
            c = np.array([cc.X, cc.Y, cc.Z], dtype=float)
            r = c - head
            radial = float(np.linalg.norm(r - (r @ axis) * axis))
            s_ax = float(r @ axis)
            if radial < 1.0 and -1.0 <= s_ax <= float(np.linalg.norm(tip - head)) + 1.0:
                members.append(i)
        if not members:
            continue
        used.update(members)
        mesh = trimesh.util.concatenate([to_mesh(parts[i][1], deflection=0.2) for i in members])
        out.append(
            PrintedBody(
                f"steel_stack@{np.round(head[:2], 0).astype(int).tolist()}",
                mesh,
                STEEL_ID,
                tuple(float(v) for v in axis),
                SOLID_STEEL,
                surface_roughness_m=METAL_SURFACE_ROUGHNESS_M,
            )
        )
    return out


def drop_unseated_screws(bolts: list[BoltSpec], bodies: list[PrintedBody], tol_mm: float = 1.0) -> tuple[list[BoltSpec], list[str]]:
    """Leave out a screw whose head bears on nothing that is modelled (an alternative part's screw)."""
    from scipy.spatial import cKDTree

    trees = [cKDTree(_surface_points(body.mesh_mm, max(20000, int(body.mesh_mm.area / 0.25)), 5)) for body in bodies]
    kept, dropped = [], []
    for b in bolts:
        # points on the head's bearing ring, half-way between the shank and the head's rim
        head, tip = np.asarray(b.head_mm), np.asarray(b.tip_mm)
        axis = (tip - head) / max(float(np.linalg.norm(tip - head)), 1e-9)
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(axis, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        r = 0.25 * (b.d_mm + b.bearing_d_mm)
        ang = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
        ring = head[None, :] + r * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)
        d = min(float(np.median(t.query(ring)[0])) for t in trees)
        (kept if d <= tol_mm else dropped).append(b)
    return kept, [b.name for b in bolts if b not in kept]


# ---------------------------------------------------------------------------
# Baking
# ---------------------------------------------------------------------------


@dataclass
class StationBake:
    """Inputs of one station's bake, as read from the CAD by a family recipe."""

    asset_id: str
    bodies: list[PrintedBody]
    bolts: list[BoltSpec]
    ports: list[RigidPort]
    print_orientation: dict[str, Any] = field(default_factory=dict)
    dropped_screws: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def printed_body(name: str, solid: Any, kind: str, stl_rel: str) -> tuple[PrintedBody, dict[str, Any]]:
    mesh = to_mesh(solid, deflection=0.3)
    d, stats = build_dir_from_stl(mesh, STL_ROOTS[kind] / stl_rel)
    stats["build_dir"] = [round(v, 4) for v in d]
    return PrintedBody(name, mesh, MATERIAL_ID, d, VORON_PRINT_SETTINGS), stats


def screws_per_port(report: dict[str, Any], port_names: tuple[str, ...] = ("port0", "port1")) -> dict[str, int]:
    """Number of screws with a contact patch against each rigid port (from the joint report)."""
    out = {p: 0 for p in port_names}
    for j in report.get("joints", []):
        hit = set()
        for c in j.get("contacts", []):
            if "k_normal_n_per_mm" in c:
                hit.update(n for n in c["between"] if n in out)
        for p in hit:
            out[p] += 1
    return out


def bake_station(
    sb: StationBake,
    out_root: Path | None = None,
    mesh_size_mm: float = DEFAULT_MESH_MM,
    joint: JointInputs | None = None,
    recipe: str = "",
) -> dict[str, Any]:
    """Bake one station into ``<out_root>/gantry_brackets/<asset_id>`` (the repo's by default)."""
    t0 = time.perf_counter()
    root = Path(out_root) if out_root is not None else ASSETS_ROOT
    res = build_explicit_assembly(sb.bodies, sb.bolts, sb.ports, mesh_size_mm=mesh_size_mm, joint=joint, name=sb.asset_id)
    tracked = ASSETS_ROOT / "gantry_brackets" / sb.asset_id
    base = json.loads((tracked / "manifest.json").read_text(encoding="utf-8"))
    base.pop("polymer_knockdown_applied", None)
    base["print_settings"] = {
        "source": "Voron Design printing guidelines (4 walls, 5 top/bottom, 40 % infill, 0.4 mm forced width, 0.2 mm layers)",
        "walls": VORON_PRINT_SETTINGS.walls,
        "top_bottom_layers": VORON_PRINT_SETTINGS.top_bottom_layers,
        "infill_fraction": VORON_PRINT_SETTINGS.infill_fraction,
        "line_width_mm": round(VORON_PRINT_SETTINGS.line_width_m * 1e3, 3),
        "layer_height_mm": round(VORON_PRINT_SETTINGS.layer_height_m * 1e3, 3),
    }
    base["print_orientation"] = sb.print_orientation
    base["explicit_recipe"] = recipe
    if sb.dropped_screws:
        base["screws_left_out"] = sb.dropped_screws
    res.report["screws_per_port"] = screws_per_port(res.report)
    manifest = write_explicit_bundle(res, root / "gantry_brackets" / sb.asset_id, base, tracked / "visual.glb")
    clear_asset_cache()
    _print_report(sb, res.report, manifest, time.perf_counter() - t0)
    return manifest


def _print_report(sb: StationBake, report: dict, manifest: dict, seconds: float) -> None:
    print(f"== gantry_brackets/{sb.asset_id}")
    for name, b in report["bodies"].items():
        o = sb.print_orientation.get(name, {})
        extra = f" build={o.get('build_dir')} reg={o.get('registration_mean_mm')} mm" if o else ""
        print(
            f"  {name:28s} elems={b['elements']:6d} skin={b['skin_volume_fraction']:.2f} "
            f"mass={b['printed_mass_g']:6.1f} g (solid {b['solid_mass_g']:.1f} g){extra}"
        )
    if report["floating_bodies_excluded_from_stiffness"]:
        print("  not tied in by any screw:", report["floating_bodies_excluded_from_stiffness"])
    for j in report["joints"]:
        if "skipped" in j:
            print(f"  - {j['bolt'][:40]:40s} SKIPPED: {j['skipped']}")
            continue
        made = [f"{c['between'][0]}|{c['between'][1]}" for c in j["contacts"] if "k_normal_n_per_mm" in c]
        shank = j.get("shank") or {}
        print(f"  - {j['bolt'][:40]:40s} d={j['d_mm']:.2f} contacts={made} shank={shank.get('from')}->{shank.get('to')}")
    if sb.dropped_screws:
        print("  screws left out (head on an unmodelled part):", sb.dropped_screws)
    print(f"  screws per port: {report['screws_per_port']}")
    print(f"  k_t={manifest['port_stiffness_n_per_mm']}")
    print(f"  k_r={manifest['port_rot_stiffness_nm_per_rad']}")
    print(
        f"  mass={manifest['mass_kg'] * 1e3:.1f} g | rigid_max={manifest['rigid_body_max_freq_hz']} Hz | {seconds:.0f} s",
        flush=True,
    )


def port(name: str, vp_mm: tuple[float, float, float], boxes: list[Box], mesh_size_mm: float) -> RigidPort:
    """A rigid port made of one or more boxes, with mesh-independent contact tolerance."""
    from printsim.cad_assets.explicit_assembly import voxel_contact_tolerance_mm

    boxes = [b for b in boxes if all(hi > lo for lo, hi in b)]
    return RigidPort(
        name,
        vp_mm,
        boxes[0],
        tuple(boxes[1:]),
        contact_tol_mm=voxel_contact_tolerance_mm(mesh_size_mm),
        min_thread_engagement_mm=MIN_THREAD_ENGAGEMENT_MM,
    )


def copy_alias(src_id: str, alias_id: str, out_root: Path | None = None) -> None:
    """Legacy alias assets (``voron_trident_z_mount`` = left) get the left station's bake."""
    import shutil

    root = Path(out_root) if out_root is not None else ASSETS_ROOT
    src = root / "gantry_brackets" / src_id
    dst = root / "gantry_brackets" / alias_id
    tracked_alias = ASSETS_ROOT / "gantry_brackets" / alias_id
    alias_manifest = json.loads((tracked_alias / "manifest.json").read_text(encoding="utf-8"))
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "superelement.npz", dst / "superelement.npz")
    m = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    m["asset_id"] = alias_id
    m["name"] = alias_manifest.get("name", m.get("name"))
    m["alias_of"] = src_id
    (dst / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    if not (dst / "visual.glb").is_file():
        shutil.copyfile(tracked_alias / "visual.glb", dst / "visual.glb")
    clear_asset_cache()


def add_common_args(ap: Any) -> None:
    ap.add_argument("--out-dir", type=Path, default=None, help="hardware assets root (default: the repo's)")
    ap.add_argument("--mesh-mm", type=float, default=DEFAULT_MESH_MM)
    ap.add_argument("--torque-nm", type=float, default=JointInputs().torque_nm_per_m3)
    ap.add_argument("--roughness-um", type=float, default=JointInputs().printed_roughness_m * 1e6)
    ap.add_argument("--only", type=str, default="", help="comma list of asset ids to bake (default: the family)")


def joint_from_args(args: Any) -> JointInputs:
    return JointInputs(torque_nm_per_m3=args.torque_nm, printed_roughness_m=args.roughness_um * 1e-6)


def check_bolts_reach(bolts: list[BoltSpec], bodies: list[PrintedBody]) -> list[str]:
    """Names of screws that pass through no modelled body (diagnostic only)."""
    from scipy.spatial import cKDTree

    from printsim.cad_assets.explicit_assembly import _surface_samples_mm

    surfaces = {}
    for b in bodies:
        surf = _surface_samples_mm(b.mesh_mm)
        surfaces[b.name] = (cKDTree(surf), surf)
    return [b.name for b in bolts if not bodies_along_bolt(b, surfaces)]

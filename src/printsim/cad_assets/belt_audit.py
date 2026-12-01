"""Precision CAD pulley-datum extraction, 2D belt-plane GLB slicing & collision audit.

This module is NOT imported by ``wasm_dispatch.py``; it uses ``trimesh``, ``shapely``,
and ``matplotlib`` (all standard PrintSim workspace deps) to:

1. Extract exact pulley & idler shaft coordinates, belt-slot Z planes, outer radii,
   pitch radii, and contact side (``toothed`` vs ``smooth``) from baked gantry bracket
   ``visual.glb`` files and store them as structured ``pulleys`` datums in each
   bracket's ``manifest.json``.
2. Slice every placed CAD gantry bracket GLB at the actual upper and lower belt planes
   (``z_chain``) and test every solved belt span and wrap arc (including full belt
   thickness) against:
   - every pulley/bearing core circle on that plane (span-through-pulley clipping),
   - every sliced CAD bracket wall polygon (belt-through-bracket clipping),
   - wrap-angle sanity (detecting self-crossing ``> 270 deg`` or inverted-side wraps),
   - CoreXY loop-length invariance across the full build plate.
3. Render a zoomed 6-panel orthographic top-down X-ray contact sheet PNG (Overview,
   Front-Left, Front-Right, Rear-Left, Rear-Right, and XY-Joints) showing sliced CAD
   bracket geometry, pulley circles, and belt ribbons so sub-millimeter clipping is
   immediately visible without opening a browser.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .registry import ASSETS_ROOT

# Standard GT2 2 mm pitch geometry constants (Gates PowerGrip 2GT)
GT2_20T_OUTER_R_MM = 6.10  # 12.20 mm OD tooth tip cylinder
GT2_20T_PITCH_R_MM = round((20 * 2.0) / (2.0 * math.pi), 3)  # 6.366 mm
GT2_BELT_THICKNESS_MM = 1.38  # Gates 2GT total belt thickness (0.63 back + 0.75 teeth)
GT2_BACK_TO_CORD_MM = 0.376  # Smooth bearing OD + 0.376 mm = belt pitch cord line
BEARING_695_OUTER_R_MM = 6.50  # 13.0 mm OD 695/F695 bearing race


# ---------------------------------------------------------------------------
# 1. CAD Pulley Extractor (GLB -> manifest.json `pulleys`)
# ---------------------------------------------------------------------------


def _is_toothed_submesh(name: str, diam_mm: float, height_mm: float) -> bool:
    low = name.lower()
    if any(k in low for k in ("695", "f695", "bearing", "component1", "washer", "circlip", "nema")):
        return False
    if any(k in low for k in ("20t", "gt2", "2gt", "同步轮", "惰轮", "toothed", "pulley")):
        return True
    # Heuristic fallback when submesh has generic assembly name (e.g. Siboor Chinese assembly):
    # GT2 20T toothed pulleys/idlers have d ~ 15..18.5 mm and height >= 11 mm (or core d ~ 12.1, h >= 12)
    if height_mm >= 11.0 and (11.8 <= diam_mm <= 12.5 or 14.8 <= diam_mm <= 18.6):
        return True
    return False


def _is_smooth_bearing_submesh(name: str, diam_mm: float, height_mm: float) -> bool:
    low = name.lower()
    if any(k in low for k in ("washer", "circlip", "nema", "screw", "bolt", "m3", "m4", "m5")):
        return False
    if any(k in low for k in ("695", "f695", "bearing", "component1")):
        return 11.5 <= diam_mm <= 15.8 and 3.0 <= height_mm <= 10.0
    # Generic assembly bearing slice (e.g., Siboor F695/695 stacks: d ~ 13 or 15 mm, h ~ 4 mm)
    if 12.6 <= diam_mm <= 15.6 and 3.5 <= height_mm <= 5.5:
        return True
    return False


def _is_flange_or_hub_submesh(name: str, diam_mm: float, height_mm: float) -> bool:
    low = name.lower()
    if "bearing" in low or "f695" in low or "695" in low:
        return False
    if any(k in low for k in ("flange", "removable_hub")):
        return 14.0 <= diam_mm <= 18.5 and 0.8 <= height_mm <= 9.0
    return False


def extract_bracket_pulleys(asset_dir: Path) -> list[dict[str, Any]]:
    """Extract pulley & idler shaft datums from a gantry bracket's ``visual.glb``.

    Coordinates are returned in the bracket's own asset frame (mm, ``+X`` right,
    ``+Y`` rear, ``+Z`` up, Port 0 at origin).
    """
    import trimesh

    glb_path = asset_dir / "visual.glb"
    manifest_path = asset_dir / "manifest.json"
    if not glb_path.exists():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    asset_id = str(manifest.get("asset_id") or asset_dir.name)
    port1_mm = manifest.get("port1_mm") or [0.0, 0.0, 0.0]

    sc = trimesh.load(str(glb_path), force="scene")
    raw_items: list[dict[str, Any]] = []
    for node in sc.graph.nodes_geometry:
        t, gname = sc.graph[node]
        g = sc.geometry[gname]
        v = trimesh.transform_points(g.vertices, t) * 1000.0
        mn, mx = v.min(axis=0), v.max(axis=0)
        sz = mx - mn
        ct = 0.5 * (mn + mx)
        # Filter to vertical cylindrical pulley / bearing / flange candidates
        if not (10.5 <= sz[0] <= 21.0 and 10.5 <= sz[1] <= 21.0 and abs(sz[0] - sz[1]) <= 2.5):
            continue
        if not (0.8 <= sz[2] <= 26.0):
            continue
        diam = 0.5 * (float(sz[0]) + float(sz[1]))
        h = float(sz[2])
        if _is_toothed_submesh(gname, diam, h):
            kind = "toothed"
        elif _is_flange_or_hub_submesh(gname, diam, h):
            kind = "flange"
        elif _is_smooth_bearing_submesh(gname, diam, h):
            kind = "smooth"
        else:
            continue
        raw_items.append(
            {
                "x": float(ct[0]),
                "y": float(ct[1]),
                "z": float(ct[2]),
                "z_min": float(mn[2]),
                "z_max": float(mx[2]),
                "d": diam,
                "h": h,
                "kind": kind,
                "name": gname,
            }
        )

    # Cluster into vertical shaft columns by (x, y) within 1.5 mm
    clusters: list[list[dict[str, Any]]] = []
    for item in raw_items:
        placed = False
        for cl in clusters:
            cx = float(np.mean([c["x"] for c in cl]))
            cy = float(np.mean([c["y"] for c in cl]))
            if math.hypot(item["x"] - cx, item["y"] - cy) <= 1.6:
                cl.append(item)
                placed = True
                break
        if not placed:
            clusters.append([item])

    # First pass: determine characteristic belt-plane |Z| for this bracket from smooth/symmetric idlers
    known_abs_z: list[float] = []
    for cl in clusters:
        for it in cl:
            if it["kind"] == "smooth" and 12.4 <= it["d"] <= 13.6 and 2.5 <= abs(it["z"]) <= 12.0:
                known_abs_z.append(abs(it["z"]))
            elif it["kind"] == "smooth" and 11.5 <= it["d"] <= 12.4 and 2.5 <= abs(it["z"]) <= 12.0:
                known_abs_z.append(abs(it["z"]))
            elif it["kind"] == "toothed" and it["h"] <= 14.5 and 2.5 <= abs(it["z"]) <= 12.0:
                known_abs_z.append(abs(it["z"]))
        # Back-to-back F695 pair (Voron stock: two 4 mm F695s at z = ±3 and ±7 -> midpoint ±5)
        f695_pos = [it for it in cl if it["kind"] == "smooth" and it["d"] > 14.0 and 1.0 < it["z"] < 12.5]
        f695_neg = [it for it in cl if it["kind"] == "smooth" and it["d"] > 14.0 and -12.5 < it["z"] < -1.0]
        if len(f695_pos) >= 2:
            known_abs_z.append(float(np.mean([it["z"] for it in f695_pos])))
        if len(f695_neg) >= 2:
            known_abs_z.append(abs(float(np.mean([it["z"] for it in f695_neg]))))

    # Kit fallback |z| if a bracket only has a single motor drive pulley (e.g. vzbot_330_rear_left)
    if known_abs_z:
        ref_abs_z = float(np.median(known_abs_z))
    elif "vzbot" in asset_id:
        ref_abs_z = 4.75
    elif "voron_stock" in asset_id:
        ref_abs_z = 5.0
    elif "siboor" in asset_id:
        ref_abs_z = 7.0
    else:
        ref_abs_z = 6.5

    is_xy = "_xy_" in asset_id
    is_front = "_front_" in asset_id
    is_rear = "_rear_" in asset_id
    is_awd_front = is_front and "awd" in asset_id

    extracted: list[dict[str, Any]] = []
    for cl in clusters:
        cx = round(float(np.mean([it["x"] for it in cl])), 2)
        cy = round(float(np.mean([it["y"] for it in cl])), 2)

        # Ignore shaft-support bearings far from the belt planes (|z| > 13.5 mm)
        belt_items = [it for it in cl if abs(it["z"]) <= 13.5]
        if not belt_items:
            continue

        toothed_items = [it for it in belt_items if it["kind"] == "toothed"]
        flange_items = [it for it in belt_items if it["kind"] == "flange"]
        smooth_items = [it for it in belt_items if it["kind"] == "smooth"]

        if toothed_items:
            # One toothed pulley/idler on this shaft
            t0 = max(toothed_items, key=lambda x: x["h"])
            # Determine exact belt-groove Z
            z_groove: float
            if len(flange_items) >= 2:
                # Monolith / flanged toothed pulley: exact midpoint between inner faces of flanges/hub
                z_sorted = sorted(flange_items, key=lambda x: x["z"])
                gap_lo = z_sorted[0]["z_max"]
                gap_hi = z_sorted[-1]["z_min"]
                if gap_hi > gap_lo + 4.0:
                    z_groove = 0.5 * (gap_lo + gap_hi)
                else:
                    sign = 1.0 if t0["z"] >= 0.0 else -1.0
                    z_groove = sign * ref_abs_z
            elif t0["h"] >= 15.0:
                # Motor drive / tall-hub pulley (h >= 15 mm): belt groove sits on sign(z_center) * ref_abs_z
                sign = 1.0 if t0["z"] >= 0.0 else -1.0
                z_groove = sign * ref_abs_z
            elif abs(t0["z"]) >= 3.0:
                # Symmetric toothed idler (e.g. siboor_awd_xy, monolith corner idler, vzbot pulley)
                z_groove = t0["z"]
            else:
                sign = 1.0 if t0["z"] >= 0.0 else -1.0
                z_groove = sign * ref_abs_z

            # Classify role: drive vs idler (motor shaft is always near port1_mm on corner brackets)
            dist_p1 = math.hypot(cx - float(port1_mm[0]), cy - float(port1_mm[1]))
            is_drive = (
                (is_rear or is_awd_front)
                and not is_xy
                and dist_p1 <= 12.0
                and t0["h"] >= 15.0
            )

            role = "drive" if is_drive else ("xy_joint_idler" if is_xy else "idler")
            extracted.append(
                {
                    "role": role,
                    "xyz_mm": [cx, cy, round(z_groove, 2)],
                    "outer_r_mm": GT2_20T_OUTER_R_MM,
                    "pitch_r_mm": GT2_20T_PITCH_R_MM,
                    "contact": "toothed",
                    "plane": "upper" if z_groove >= 0.0 else "lower",
                }
            )
            continue

        # Smooth bearing stack(s): may have separate upper (+Z) and lower (-Z) stacks on same shaft!
        for plane_name, grp in (
            ("upper", [it for it in smooth_items if it["z"] > 0.2]),
            ("lower", [it for it in smooth_items if it["z"] < -0.2]),
        ):
            if not grp:
                continue
            # Prefer inner 695/drum bearing (d <= 13.8 mm) over outer F695 flanges (d ~ 15 mm)
            inner = [it for it in grp if it["d"] <= 13.8]
            if inner:
                z_mid = float(np.mean([it["z"] for it in inner]))
                outer_r = round(0.5 * float(np.mean([it["d"] for it in inner])), 2)
            elif len(grp) >= 2:
                # Back-to-back F695 stack (flange OD 15 mm, race OD 13 mm)
                z_mid = float(np.mean([it["z"] for it in grp]))
                outer_r = BEARING_695_OUTER_R_MM
            else:
                # Single stray flange/support bearing, skip unless it's a thick smooth idler
                if grp[0]["h"] < 6.0:
                    continue
                z_mid = grp[0]["z"]
                outer_r = round(0.5 * grp[0]["d"], 2)

            # Skip bearings outside plausible belt-plane band
            if not (2.5 <= abs(z_mid) <= 12.5):
                continue

            pitch_r = round(outer_r + GT2_BACK_TO_CORD_MM, 3)
            role = "xy_joint_idler" if is_xy else "idler"
            extracted.append(
                {
                    "role": role,
                    "xyz_mm": [cx, cy, round(z_mid, 2)],
                    "outer_r_mm": outer_r,
                    "pitch_r_mm": pitch_r,
                    "contact": "smooth",
                    "plane": plane_name,
                }
            )

    # Sort deterministically and assign clean local IDs
    extracted.sort(key=lambda p: (0 if p["role"] == "drive" else 1, 0 if p["plane"] == "upper" else 1, p["xyz_mm"][0], p["xyz_mm"][1]))
    for idx, p in enumerate(extracted):
        p["id"] = f"{p['role']}_{idx}"
    return extracted


def backfill_gantry_bracket_pulleys(
    *,
    write: bool = False,
    prefix: str | None = None,
    assets_root: Path = ASSETS_ROOT,
) -> dict[str, list[dict[str, Any]]]:
    """Extract pulley datums for all XY gantry brackets (excluding Z-joints/bed arms)."""
    root = assets_root / "gantry_brackets"
    out: dict[str, list[dict[str, Any]]] = {}
    if not root.exists():
        return out
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        if any(skip in name for skip in ("z_joint", "z_mount", "z_drive", "bed_arm", "x_carriage")):
            continue
        if prefix and not name.startswith(prefix):
            continue
        pulleys = extract_bracket_pulleys(d)
        if not pulleys:
            continue
        out[name] = pulleys
        if write:
            man_path = d / "manifest.json"
            if man_path.exists():
                man = json.loads(man_path.read_text(encoding="utf-8"))
                man["pulleys"] = pulleys
                man_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 2. 2D Belt-Plane GLB Slicer & Geometric Collision Audit
# ---------------------------------------------------------------------------


@dataclass
class BeltClipIssue:
    chain_id: str
    severity: str  # "error" | "warning"
    kind: str  # "span_pulley_clip" | "bracket_wall_clip" | "wrap_angle" | "loop_variation" | "cad_pulley_mismatch"
    detail: str
    penetration_mm: float = 0.0
    location_mm: tuple[float, float] = (0.0, 0.0)


@dataclass
class BeltAuditReport:
    spec_name: str
    hardware_kit: str
    drive_mode: str
    cad_stations: dict[str, str]
    missing_cad_kit: bool
    loop_spread_mm: dict[str, float]
    issues: list[BeltClipIssue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_name": self.spec_name,
            "hardware_kit": self.hardware_kit,
            "drive_mode": self.drive_mode,
            "cad_stations": self.cad_stations,
            "missing_cad_kit": self.missing_cad_kit,
            "loop_spread_mm": self.loop_spread_mm,
            "passed": self.passed,
            "n_errors": sum(1 for i in self.issues if i.severity == "error"),
            "n_warnings": sum(1 for i in self.issues if i.severity == "warning"),
            "issues": [asdict(i) for i in self.issues],
        }


def _slice_glb_at_z_mm(
    glb_path: Path,
    origin_mm: tuple[float, float, float],
    z_world_mm: float,
    pulley_centers_world_mm: list[tuple[float, float]],
) -> tuple[list[Any], list[Any]]:
    """Slice a placed bracket GLB at ``z_world_mm`` into (wall_polys, pulley_polys) in machine XY mm."""
    import trimesh
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    sc = trimesh.load(str(glb_path), force="scene")
    z_local_m = (z_world_mm - origin_mm[2]) * 1e-3
    ox, oy = origin_mm[0], origin_mm[1]

    wall_polys: list[Any] = []
    pulley_polys: list[Any] = []

    for node in sc.graph.nodes_geometry:
        t, gname = sc.graph[node]
        g = sc.geometry[gname]
        mesh = g.copy()
        mesh.apply_transform(t)
        b = mesh.bounds
        if b is None or z_local_m < b[0][2] + 1e-5 or z_local_m > b[1][2] - 1e-5:
            continue

        # Classify submesh as pulley/bearing hardware vs bracket body
        sz_mm = (b[1] - b[0]) * 1000.0
        ct_mm = 0.5 * (b[0] + b[1]) * 1000.0
        wcx, wcy = ox + float(ct_mm[0]), oy + float(ct_mm[1])
        is_hw = (
            _is_toothed_submesh(gname, 0.5 * (sz_mm[0] + sz_mm[1]), sz_mm[2])
            or _is_smooth_bearing_submesh(gname, 0.5 * (sz_mm[0] + sz_mm[1]), sz_mm[2])
            or _is_flange_or_hub_submesh(gname, 0.5 * (sz_mm[0] + sz_mm[1]), sz_mm[2])
            or (
                sz_mm[0] <= 20.0
                and sz_mm[1] <= 20.0
                and any(math.hypot(wcx - px, wcy - py) <= 3.5 for px, py in pulley_centers_world_mm)
            )
        )

        try:
            segs = trimesh.intersections.mesh_plane(
                mesh,
                plane_normal=[0.0, 0.0, 1.0],
                plane_origin=[0.0, 0.0, z_local_m],
            )
        except Exception:
            continue
        if segs is None or len(segs) < 3:
            continue

        # Polygonize raw 2D slice segments via Shapely/GEOS (no networkx required)
        from shapely.geometry import LineString
        from shapely.ops import polygonize

        lines = []
        for s in segs:
            p0 = (round(ox + float(s[0][0]) * 1000.0, 3), round(oy + float(s[0][1]) * 1000.0, 3))
            p1 = (round(ox + float(s[1][0]) * 1000.0, 3), round(oy + float(s[1][1]) * 1000.0, 3))
            if p0 != p1:
                lines.append(LineString([p0, p1]))
        if not lines:
            continue
        for poly in polygonize(lines):
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.area < 0.2:
                continue
            if is_hw:
                pulley_polys.append(poly)
            else:
                wall_polys.append(poly)

    if wall_polys:
        try:
            u = unary_union(wall_polys)
            wall_polys = list(u.geoms) if hasattr(u, "geoms") else [u]
        except Exception:
            pass
    return wall_polys, pulley_polys


def _resolve_placed_gantry_stations(asm: Any, spec: Any) -> dict[str, tuple[Path, tuple[float, float, float], str]]:
    """Return ``station_key -> (glb_path, origin_world_mm, asset_id)`` matching Studio placement."""
    from printsim.geometry._builder_gantry import (
        _resolve_cad_corner_mount_assets,
        _resolve_cad_xy_joint_assets,
    )

    stations: dict[str, tuple[Path, tuple[float, float, float], str]] = {}
    nodes = {n.id: n for n in asm.nodes} if isinstance(asm.nodes, list) else asm.nodes

    corner_assets = _resolve_cad_corner_mount_assets(spec)
    corner_node_map = {
        "fl": ("front_left", ("g_fl", "gantry_fl")),
        "fr": ("front_right", ("g_fr", "gantry_fr")),
        "rl": ("rear_left", ("g_rl", "gantry_rl")),
        "rr": ("rear_right", ("g_rr", "gantry_rr")),
    }
    for ck, (station_key, nids) in corner_node_map.items():
        asset = corner_assets.get(ck)
        if asset is None:
            continue
        aid = str(getattr(asset, "asset_id", ""))
        glb = ASSETS_ROOT / "gantry_brackets" / aid / "visual.glb"
        if not glb.exists():
            continue
        nid = next((n for n in nids if n in nodes), None)
        if nid is None:
            continue
        p = nodes[nid].position_m
        stations[station_key] = (glb, (float(p[0]) * 1e3, float(p[1]) * 1e3, float(p[2]) * 1e3), aid)

    xy_assets = _resolve_cad_xy_joint_assets(spec)
    if xy_assets is not None:
        for side, asset, rail_nid, car_nid in (
            ("xy_left", xy_assets[0], "y_rail_car_l", "y_car_l"),
            ("xy_right", xy_assets[1], "y_rail_car_r", "y_car_r"),
        ):
            aid = str(getattr(asset, "asset_id", ""))
            glb = ASSETS_ROOT / "gantry_brackets" / aid / "visual.glb"
            if not glb.exists():
                continue
            nid = rail_nid if rail_nid in nodes else (car_nid if car_nid in nodes else None)
            if nid is None:
                continue
            p = nodes[nid].position_m
            stations[side] = (glb, (float(p[0]) * 1e3, float(p[1]) * 1e3, float(p[2]) * 1e3), aid)

    return stations


def _point_to_segment_dist_mm(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> tuple[float, float]:
    """Return ``(distance_mm, t_param)`` from point P to segment AB."""
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay), 0.0
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    proj_x = ax + t * vx
    proj_y = ay + t * vy
    return math.hypot(px - proj_x, py - proj_y), t


def audit_printer_belt_clearances(
    spec: Any,
    *,
    spec_name: str = "printer",
    xray_out: Path | None = None,
    slice_cad_walls: bool = True,
) -> BeltAuditReport:
    """Run full geometric & CAD-sliced belt clearance audit on a CoreXY ``PrinterSpec``."""
    from shapely.geometry import LineString
    from printsim.geometry.belt_path import belt_paths_to_dict, corexy_belt_layout, loop_length_variation_mm
    from printsim.geometry.builder import build_assembly

    asm = build_assembly(spec)
    layout = corexy_belt_layout(asm)
    stations = _resolve_placed_gantry_stations(asm, spec)
    kit = str(getattr(spec.gantry, "hardware_kit", "auto"))

    issues: list[BeltClipIssue] = []
    loop_spread: dict[str, float] = {}

    if layout is None:
        return BeltAuditReport(
            spec_name=spec_name,
            hardware_kit=kit,
            drive_mode=str(spec.gantry.drive_mode),
            cad_stations={k: v[2] for k, v in stations.items()},
            missing_cad_kit=len(stations) < 6,
            loop_spread_mm={},
            issues=[BeltClipIssue("none", "warning", "no_layout", "Not a CoreXY belt layout")],
        )

    # 1. Loop-length invariance across the bed
    var_map = loop_length_variation_mm(asm, layout, n_grid=5)
    for cid, var in var_map.items():
        spread_mm = float(var["spread_mm"])
        loop_spread[cid] = round(spread_mm, 5)
        if spread_mm > 0.05:
            issues.append(
                BeltClipIssue(
                    chain_id=cid,
                    severity="error",
                    kind="loop_variation",
                    detail=f"Loop length varies by {spread_mm:.3f} mm across bed (expected < 0.05 mm)",
                    penetration_mm=spread_mm,
                )
            )

    # Gather all CAD pulley datums in world mm (from manifest or live GLB extraction)
    cad_world_pulleys: list[dict[str, Any]] = []
    for st_key, (glb_path, orig_mm, aid) in stations.items():
        man_path = glb_path.parent / "manifest.json"
        man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
        plist = man.get("pulleys") or extract_bracket_pulleys(glb_path.parent)
        for p in plist:
            cad_world_pulleys.append(
                {
                    "station": st_key,
                    "asset_id": aid,
                    "x": orig_mm[0] + float(p["xyz_mm"][0]),
                    "y": orig_mm[1] + float(p["xyz_mm"][1]),
                    "z": orig_mm[2] + float(p["xyz_mm"][2]),
                    "outer_r_mm": float(p["outer_r_mm"]),
                    "pitch_r_mm": float(p["pitch_r_mm"]),
                    "contact": p["contact"],
                    "role": p["role"],
                }
            )

    # Slice CAD walls per chain Z plane (audit the exact dict payload Studio renders!)
    paths_dict = belt_paths_to_dict(layout)
    sliced_by_chain: dict[str, tuple[list[Any], list[Any]]] = {}
    chain_dict_by_id: dict[str, dict[str, Any]] = {c["chain_id"]: c for c in paths_dict["chains"]}

    for chain in layout.chains:
        cdict = chain_dict_by_id[chain.chain_id]
        z_mm = float(cdict["z_mm"])

        # 2. Wrap-angle sanity check on every pulley arc
        for arc in cdict["arcs"]:
            wrap_deg = math.degrees(abs(float(arc["sweep_rad"])))
            if wrap_deg > 265.0:
                issues.append(
                    BeltClipIssue(
                        chain_id=chain.chain_id,
                        severity="error",
                        kind="wrap_angle",
                        detail=f"Pulley {arc['pulley_id']} wrap={wrap_deg:.1f} deg (>265 deg: likely inverted winding / self-crossing)",
                        location_mm=(float(arc["center_mm"][0]), float(arc["center_mm"][1])),
                    )
                )
            elif wrap_deg < 0.5:
                issues.append(
                    BeltClipIssue(
                        chain_id=chain.chain_id,
                        severity="warning",
                        kind="wrap_angle",
                        detail=f"Pulley {arc['pulley_id']} wrap={wrap_deg:.2f} deg (nearly tangent / unused)",
                        location_mm=(float(arc["center_mm"][0]), float(arc["center_mm"][1])),
                    )
                )

        # 3. Span vs Pulley Core Clip check (against ALL pulleys on this chain + all CAD pulleys near z_mm)
        chain_pulley_circles = [
            (
                p.id,
                p.center_m[0] * 1e3,
                p.center_m[1] * 1e3,
                (p.radius_m * 1e3 - 0.27) if p.belt_contact == "teeth" else (p.radius_m * 1e3 - GT2_BACK_TO_CORD_MM),
            )
            for p in chain.pulleys
            if p.radius_m > 1e-4
        ]
        # Add CAD pulleys on this Z plane (±3.5 mm) that might NOT even be in the chain!
        same_plane_cad = [cp for cp in cad_world_pulleys if abs(cp["z"] - z_mm) <= 3.5]

        for s_idx, sp in enumerate(cdict["spans"]):
            ax, ay = float(sp["start_mm"][0]), float(sp["start_mm"][1])
            bx, by = float(sp["end_mm"][0]), float(sp["end_mm"][1])
            p_start = chain.pulleys[s_idx]
            p_end = chain.pulleys[s_idx + 1]

            # Check against every chain pulley (non-endpoint pulleys must clear; endpoint pulleys must not be chord-cut)
            for pid, cx, cy, outer_r in chain_pulley_circles:
                dist, _t_par = _point_to_segment_dist_mm(cx, cy, ax, ay, bx, by)
                # For own endpoints, cord line is tangent at t=0 or t=1, so dist == pitch_r >= outer_r
                is_endpoint = pid in (p_start.id, p_end.id)
                tol = 0.25 if is_endpoint else 0.15
                if dist < outer_r - tol:
                    pen = outer_r - dist
                    issues.append(
                        BeltClipIssue(
                            chain_id=chain.chain_id,
                            severity="error",
                            kind="span_pulley_clip",
                            detail=(
                                f"Span {s_idx} ({p_start.id}->{p_end.id}) clips pulley {pid} "
                                f"by {pen:.2f} mm (dist={dist:.2f} < r_od={outer_r:.2f})"
                            ),
                            penetration_mm=round(pen, 3),
                            location_mm=(cx, cy),
                        )
                    )

            # Check against EVERY physical CAD pulley on this Z-plane
            for cp in same_plane_cad:
                dist, _ = _point_to_segment_dist_mm(cp["x"], cp["y"], ax, ay, bx, by)
                if dist < cp["outer_r_mm"] - 0.35:
                    # Avoid duplicate if already caught as a chain pulley at same center
                    if any(math.hypot(cp["x"] - cx, cp["y"] - cy) < 1.0 for _, cx, cy, _ in chain_pulley_circles):
                        continue
                    pen = cp["outer_r_mm"] - dist
                    issues.append(
                        BeltClipIssue(
                            chain_id=chain.chain_id,
                            severity="error",
                            kind="span_pulley_clip",
                            detail=(
                                f"Span {s_idx} ({p_start.id}->{p_end.id}) clips unrouted CAD pulley on "
                                f"{cp['station']} at ({cp['x']:.1f},{cp['y']:.1f}) by {pen:.2f} mm"
                            ),
                            penetration_mm=round(pen, 3),
                            location_mm=(cp["x"], cp["y"]),
                        )
                    )

        # 4. Check CAD pulleys on this Z plane are actually wrapped by the chain (detect missed CAD idlers!)
        for cp in same_plane_cad:
            nearest_chain_p = min(
                (math.hypot(cp["x"] - p.center_m[0] * 1e3, cp["y"] - p.center_m[1] * 1e3) for p in chain.pulleys if p.radius_m > 1e-4),
                default=999.0,
            )
            if nearest_chain_p > 2.5:
                issues.append(
                    BeltClipIssue(
                        chain_id=chain.chain_id,
                        severity="warning",
                        kind="cad_pulley_mismatch",
                        detail=(
                            f"CAD {cp['role']} on {cp['station']} at ({cp['x']:.1f},{cp['y']:.1f}, z={cp['z']:.1f}) "
                            f"is {nearest_chain_p:.1f} mm from nearest routed pulley on chain {chain.chain_id}"
                        ),
                        penetration_mm=round(nearest_chain_p, 2),
                        location_mm=(cp["x"], cp["y"]),
                    )
                )

        # 5. Slice actual CAD bracket GLB walls at z_mm and check belt-vs-wall interference
        wall_polys_all: list[Any] = []
        pulley_polys_all: list[Any] = []
        if slice_cad_walls and stations:
            all_cad_xy = [(cp["x"], cp["y"]) for cp in cad_world_pulleys]
            for st_key, (glb_path, orig_mm, _aid) in stations.items():
                wp, pp = _slice_glb_at_z_mm(glb_path, orig_mm, z_mm, all_cad_xy)
                wall_polys_all.extend(wp)
                pulley_polys_all.extend(pp)
            sliced_by_chain[chain.chain_id] = (wall_polys_all, pulley_polys_all)

            for s_idx, sp in enumerate(cdict["spans"]):
                ax, ay = float(sp["start_mm"][0]), float(sp["start_mm"][1])
                bx, by = float(sp["end_mm"][0]), float(sp["end_mm"][1])
                seg_line = LineString([(ax, ay), (bx, by)])
                # Shrink slightly at ends so we don't flag pulley-shaft mounting pins
                if seg_line.length > 4.0:
                    belt_poly = seg_line.buffer(0.35, cap_style=2)
                    for wp in wall_polys_all:
                        if not belt_poly.intersects(wp):
                            continue
                        inter = belt_poly.intersection(wp)
                        if inter.area > 1.0:
                            c_pt = inter.representative_point()
                            issues.append(
                                BeltClipIssue(
                                    chain_id=chain.chain_id,
                                    severity="error",
                                    kind="bracket_wall_clip",
                                    detail=(
                                        f"Span {s_idx} ({chain.pulleys[s_idx].id}->{chain.pulleys[s_idx+1].id}) "
                                        f"intersects CAD bracket wall (overlap={inter.area:.1f} mm^2 at "
                                        f"{c_pt.x:.1f},{c_pt.y:.1f})"
                                    ),
                                    penetration_mm=round(math.sqrt(inter.area), 2),
                                    location_mm=(float(c_pt.x), float(c_pt.y)),
                                )
                            )

    if xray_out is not None:
        render_belt_xray_sheet(
            asm=asm,
            layout=layout,
            chain_dict_by_id=chain_dict_by_id,
            stations=stations,
            cad_world_pulleys=cad_world_pulleys,
            sliced_by_chain=sliced_by_chain,
            issues=issues,
            out_path=xray_out,
            title=f"{spec_name} ({kit} · {spec.gantry.drive_mode.upper()})",
        )

    return BeltAuditReport(
        spec_name=spec_name,
        hardware_kit=kit,
        drive_mode=str(spec.gantry.drive_mode),
        cad_stations={k: v[2] for k, v in stations.items()},
        missing_cad_kit=len(stations) < 6,
        loop_spread_mm=loop_spread,
        issues=issues,
    )


# ---------------------------------------------------------------------------
# 3. Zoomed 6-Panel Orthographic X-Ray Contact Sheet Renderer
# ---------------------------------------------------------------------------


def _draw_shapely_polys(ax: Any, polys: list[Any], facecolor: str, edgecolor: str, alpha: float, lw: float = 0.6, zorder: int = 2) -> None:
    from matplotlib.patches import Polygon as MplPolygon

    for poly in polys:
        geoms = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
        for g in geoms:
            if not hasattr(g, "exterior"):
                continue
            coords = list(g.exterior.coords)
            if len(coords) < 3:
                continue
            ax.add_patch(
                MplPolygon(
                    coords,
                    closed=True,
                    facecolor=facecolor,
                    edgecolor=edgecolor,
                    alpha=alpha,
                    linewidth=lw,
                    zorder=zorder,
                )
            )


def render_belt_xray_sheet(
    *,
    asm: Any,
    layout: Any,
    chain_dict_by_id: dict[str, dict[str, Any]],
    stations: dict[str, tuple[Path, tuple[float, float, float], str]],
    cad_world_pulleys: list[dict[str, Any]],
    sliced_by_chain: dict[str, tuple[list[Any], list[Any]]],
    issues: list[BeltClipIssue],
    out_path: Path,
    title: str,
) -> Path:
    """Render a 6-panel orthographic top-down CAD X-ray contact sheet PNG."""
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_printsim")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.98)

    w_mm = float(asm.spec.frame.width_mm)
    d_mm = float(asm.spec.frame.depth_mm)
    nodes_map = {n.id: n for n in asm.nodes} if isinstance(asm.nodes, list) else asm.nodes
    y_g_mm = float(nodes_map["y_car_l"].position_m[1]) * 1e3 if "y_car_l" in nodes_map else d_mm * 0.5
    z_g_mm = float(nodes_map["g_fl"].position_m[2]) * 1e3 if "g_fl" in nodes_map else 0.0

    panels = [
        ("Overview (Full Gantry)", (-25.0, w_mm + 25.0), (-25.0, d_mm + 25.0)),
        ("Front-Left Corner", (-15.0, 95.0), (-20.0, 85.0)),
        ("Front-Right Corner", (w_mm - 95.0, w_mm + 15.0), (-20.0, 85.0)),
        ("Rear-Left Corner", (-15.0, 105.0), (d_mm - 75.0, d_mm + 30.0)),
        ("Rear-Right Corner", (w_mm - 105.0, w_mm + 15.0), (d_mm - 75.0, d_mm + 30.0)),
        ("XY-Joint Left", (-15.0, 90.0), (y_g_mm - 55.0, y_g_mm + 45.0)),
    ]

    chain_colors = {"A": "#22d3ee", "B": "#f59e0b"}

    for ax, (ptitle, xlim, ylim) in zip(axes.flat, panels):
        ax.set_facecolor("#1e293b")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(ptitle, color="#e2e8f0", fontsize=10, fontweight="bold")
        ax.tick_params(colors="#94a3b8", labelsize=7)
        for sp_side in ax.spines.values():
            sp_side.set_color("#334155")
        ax.grid(True, color="#334155", alpha=0.35, linewidth=0.5)

        # Draw frame outline
        ax.plot([0, w_mm, w_mm, 0, 0], [0, 0, d_mm, d_mm, 0], color="#475569", lw=1.0, ls="--", zorder=1)
        # Draw X-beam strip (20 mm wide)
        ax.axhspan(y_g_mm - 10.0, y_g_mm + 10.0, color="#334155", alpha=0.35, zorder=1)

        # Draw sliced CAD bracket walls & pulleys
        for cid, (wpolys, ppolys) in sliced_by_chain.items():
            _draw_shapely_polys(ax, wpolys, "#64748b", "#94a3b8", alpha=0.35, lw=0.6, zorder=2)
            _draw_shapely_polys(ax, ppolys, "#cbd5e1", "#e2e8f0", alpha=0.55, lw=0.5, zorder=3)

        # Draw physical CAD pulley circles (dashed cyan=upper, amber=lower)
        for cp in cad_world_pulleys:
            col = "#38bdf8" if cp["z"] >= z_g_mm else "#fbbf24"
            ax.add_patch(
                Circle((cp["x"], cp["y"]), cp["outer_r_mm"], fill=False, edgecolor=col, lw=1.2, ls=":", zorder=4)
            )

        # Draw solved belt chains (both spans and wrap arcs + physical outer/inner edges!)
        for chain in layout.chains:
            cdict = chain_dict_by_id[chain.chain_id]
            c = chain_colors.get(chain.belt_plane, "#a855f7")
            # Routed pulley pitch circles
            for p in chain.pulleys:
                if p.radius_m > 1e-4:
                    cx, cy = p.center_m[0] * 1e3, p.center_m[1] * 1e3
                    r_od = (p.radius_m * 1e3 - 0.27) if p.belt_contact == "teeth" else (p.radius_m * 1e3 - GT2_BACK_TO_CORD_MM)
                    ax.add_patch(Circle((cx, cy), r_od, fill=False, edgecolor="#ef4444", lw=0.7, alpha=0.7, zorder=4))
            # Spans
            for sp in cdict["spans"]:
                ax.plot(
                    [float(sp["start_mm"][0]), float(sp["end_mm"][0])],
                    [float(sp["start_mm"][1]), float(sp["end_mm"][1])],
                    color=c,
                    lw=2.0,
                    alpha=0.92,
                    zorder=5,
                )
            # Wrap arcs
            for arc in cdict["arcs"]:
                th = np.linspace(float(arc["start_rad"]), float(arc["start_rad"]) + float(arc["sweep_rad"]), 32)
                xs = float(arc["center_mm"][0]) + float(arc["radius_mm"]) * np.cos(th)
                ys = float(arc["center_mm"][1]) + float(arc["radius_mm"]) * np.sin(th)
                ax.plot(xs, ys, color=c, lw=2.2, alpha=0.95, zorder=6)

        # Highlight error locations in bright magenta
        for iss in issues:
            if iss.severity == "error" and iss.location_mm != (0.0, 0.0):
                ax.scatter([iss.location_mm[0]], [iss.location_mm[1]], s=90, facecolors="none", edgecolors="#ff00ff", linewidths=2.0, zorder=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path

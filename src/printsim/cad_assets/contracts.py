"""Orientation, datum & preset contracts for baked CAD hardware assets (``printsim check``).

``verify_baked_asset()`` (``recipes.py``) proves a bundle's *matrices* are healthy (symmetric,
SPD, six rigid-body modes).  It cannot tell whether the part is the right way up, in the right
units, or whether the preset that drives the FEA agrees with the CAD it is drawn from.  The
checks here cover that gap, and every one of them is discovered from the registry, so a newly
baked asset is covered without anyone writing a test for it.

Frames (all mm, ``+X`` right, ``-Y`` front toward the build plate, ``+Z`` up):

* **Asset frame** – ``manifest.json`` datums (``port0_mm``, ``port1_mm``, ``com_mm``) and
  ``visual.glb`` (stored in metres, same axes).  Port 0 is the mounting interface.
* **Hotends / braced assemblies** – Port 0 at the origin on the mounting flange, Port 1 the
  nozzle tip straight down the ``-Z`` axis.
* **Toolheads** – Port 0 at the origin on the carriage bolt face, Port 1 the hotend mount.
* **Preset frame** – ``TOOLHEAD_PRESETS`` ``cog_offset_mm`` / ``nozzle_offset_mm`` are measured
  from the **X-beam centreline** (``ToolheadSpec`` field descriptions; it is where the builder
  puts the ``toolhead`` base node), on the reference mounting in ``PORT0_FROM_XBEAM_AXIS_MM``.
  A manifest may override the Port 0 position with ``port0_from_xbeam_axis_mm``.

Known failures that predate the gate live in ``contract_waivers.yaml`` beside this module.  A
waiver whose check now passes is itself a failure (ratchet), so the list can only shrink.

This module imports ``trimesh`` lazily and is NOT reachable from ``wasm_dispatch.py``.
"""

from __future__ import annotations

import re

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .registry import ASSETS_ROOT

WAIVERS_PATH: Path = Path(__file__).resolve().parent / "contract_waivers.yaml"

_PITFALLS = "docs/CAD_AND_FEA_PITFALLS.md"

# A hotend axis closer than this to the carriage bolt face cannot be real: the smallest baked
# hotend is 8 mm in radius and shipped toolheads seat it 9.7-37 mm in front of the face.
MIN_NOZZLE_CLEARANCE_FROM_FACE_MM = 5.0
# Exception: a toolhead whose CAD hotend seat (Port 1) is below the carriage block AND whose CAD
# hotend axis is itself closer to the face than that hangs the hotend under the rail (Dreadnaught:
# 2.05 mm in front of the face, 20.8 mm below the block centre). An MGN12H block is 27 mm wide
# across the rail. Every other toolhead keeps the 5 mm rule.
CARRIAGE_BLOCK_HALF_WIDTH_MM = 13.5
# The reference mounting's X beam is 20 mm deep (see `port0_from_xbeam_axis_mm`), so its rear face is
# 33 mm behind a front carriage's bolt face. A toolhead whose visual mesh reaches past that face wraps
# the beam (Sphinx tLW: extruder plate over the beam, CPAP duct behind it, mesh to 55 mm behind the
# face), and its printed centre of mass can then sit behind the bolt face (Sphinx: 12.7 mm).
REFERENCE_XBEAM_DEPTH_MM = 20.0
# Smallest baked hotend radius: a toolhead body encloses its hotend, so it reaches at least this far
# in front of the hotend axis.
MIN_HOTEND_RADIUS_MM = 8.0


def port0_from_xbeam_axis_mm() -> dict[str, tuple[float, float, float]]:
    """Port 0 (carriage bolt face) from the X-beam centreline on the reference mounting (mm).

    Single-sourced from the builder (``TOOLHEAD_OFFSET_REFERENCE_FACE_M``), which places the
    FEA nodes from the same reference: a 20 mm X beam (half = 10 mm) plus the HIWIN carriage
    assembly height H.
      front: MGN12H, H = 13 mm -> bolt face 23 mm in front of the beam axis, level with it
      top:   MGN9H,  H = 10 mm -> bolt face 20 mm above the beam axis (VzBot Vz-Printhead)
    """
    from printsim.geometry._builder_toolhead import TOOLHEAD_OFFSET_REFERENCE_FACE_M

    return {k: tuple(1000.0 * float(c) for c in v) for k, v in TOOLHEAD_OFFSET_REFERENCE_FACE_M.items()}

# Thresholds.  Each was set from the spread measured across the shipped registry (104 assets,
# 2026-11-28) with margin, so a correct asset passes and a mis-oriented one cannot.
GLB_EXTENT_RANGE_MM = (3.0, 700.0)  # largest shipped asset 380 mm; a mm-as-m GLB is 1000x out
DATUM_BBOX_MARGIN_MM = 2.0  # every shipped port / CoM is inside its visual bbox (0.0 mm out)
PORT_ORIGIN_TOL_MM = 0.05
MIN_PORT_SEPARATION_MM = 2.0
HOTEND_LATERAL_TOL_MM = 1.0  # shipped hotends: 0.0 mm
HOTEND_MIN_LENGTH_MM = 25.0  # shortest shipped 45.5 mm
HOTEND_TIP_TOL_MM = 1.5  # nozzle tip (Port 1) vs lowest point of the visual mesh
HOTEND_COM_LATERAL_TOL_MM = 5.0  # shipped max 1.5 mm
HOTEND_COM_ABOVE_FLANGE_MM = 10.0
TOOLHEAD_SYMMETRY_TOL_MM = 5.0  # shipped max: eva3 Port 1 X = 4.0 mm
PRESET_NOZZLE_XY_TOL_MM = 1.5
PRESET_HOTEND_LENGTH_MARGIN_MM = 2.0
MIRROR_PORT_TOL_MM = 1.0  # shipped pairs mirror exactly
MIRROR_BBOX_TOL_MM = 6.0  # docs/CAD_AND_FEA_PITFALLS.md §1F: L/R mirror symmetry <= 6 mm
MIRROR_MASS_TOL_FRAC = 0.02
MIRROR_STIFFNESS_TOL_FRAC = 0.10  # 19 of 21 shipped pairs agree within 8 %; the other 2 are waived
# A pair whose CAD is not a mirror inside (halves flipped in Z relative to the motor) declares it
# (``mirror_partner_differences.internal_flip_z``) and is held to this instead (the user's decision,
# 2026-12-01: still catches a missing screw).
MIRROR_STIFFNESS_DECLARED_TOL_FRAC = 0.15

_HOTEND_LIKE = ("hotends", "assemblies")


@dataclass
class ContractCheck:
    """One contract evaluated against one target (an asset, an L/R pair or a preset)."""

    check: str
    target: str
    status: str  # "pass" | "fail" | "waived" | "skip"
    measured: Any
    expected: str
    detail: str = ""
    reference: str = ""
    waiver_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContractReport:
    """Gate verdict: fails on any unwaived failure and on any waiver that no longer applies."""

    passed: bool
    checks: list[ContractCheck]
    stale_waivers: list[dict[str, Any]] = field(default_factory=list)

    @property
    def failures(self) -> list[ContractCheck]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def waived(self) -> list[ContractCheck]:
        return [c for c in self.checks if c.status == "waived"]

    def counts(self) -> dict[str, int]:
        out = {"pass": 0, "fail": 0, "waived": 0, "skip": 0}
        for c in self.checks:
            out[c.status] = out.get(c.status, 0) + 1
        out["stale_waivers"] = len(self.stale_waivers)
        return out

    def to_dict(self, include_passing: bool = False) -> dict[str, Any]:
        shown = self.checks if include_passing else [c for c in self.checks if c.status != "pass"]
        return {
            "passed": self.passed,
            "counts": self.counts(),
            "targets": len({c.target for c in self.checks}),
            "stale_waivers": self.stale_waivers,
            "checks": [c.to_dict() for c in shown],
        }


# ---------------------------------------------------------------------------
# Low-level readers (independent of the registry cache so a custom root works)
# ---------------------------------------------------------------------------


def _vec3(value: Any) -> np.ndarray | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    try:
        arr = np.array([float(v) for v in value], dtype=float)
    except (TypeError, ValueError):
        return None
    return arr if bool(np.all(np.isfinite(arr))) else None


def _round(vec: Iterable[float] | None, nd: int = 2) -> list[float] | None:
    return None if vec is None else [round(float(v), nd) for v in vec]


def read_manifest(category: str, asset_id: str, assets_root: Path | None = None) -> dict[str, Any] | None:
    path = (assets_root or ASSETS_ROOT) / category / asset_id / "manifest.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


_BOUNDS_CACHE: dict[tuple[str, int, int], np.ndarray | None] = {}


def visual_bounds_mm(category: str, asset_id: str, assets_root: Path | None = None) -> np.ndarray | None:
    """Axis-aligned bounds ``[[xmin, ymin, zmin], [xmax, ymax, zmax]]`` of ``visual.glb`` in mm."""
    adir = (assets_root or ASSETS_ROOT) / category / asset_id
    manifest = read_manifest(category, asset_id, assets_root) or {}
    glb = adir / str(manifest.get("visual_glb") or "visual.glb")
    if not glb.is_file():
        return None
    stat = glb.stat()
    key = (str(glb), stat.st_mtime_ns, stat.st_size)
    if key not in _BOUNDS_CACHE:
        import trimesh

        try:
            scene = trimesh.load(glb, force="scene")
            raw = scene.bounds
            _BOUNDS_CACHE[key] = None if raw is None else np.asarray(raw, dtype=float) * 1000.0
        except Exception:  # unreadable GLB is reported as a failed check, not a crash
            _BOUNDS_CACHE[key] = None
    cached = _BOUNDS_CACHE[key]
    return None if cached is None else cached.copy()


def visual_submeshes_mm(category: str, asset_id: str, assets_root: Path | None = None) -> list[dict[str, Any]]:
    """Per sub-mesh bounds of ``visual.glb`` in mm: ``[{"name", "min_mm", "max_mm"}, ...]``.

    A review sheet shows that the mesh extends past a port; this says which named part does, so
    "the port is short" can be told apart from "the visual carries extra geometry".
    """
    adir = (assets_root or ASSETS_ROOT) / category / asset_id
    manifest = read_manifest(category, asset_id, assets_root) or {}
    glb = adir / str(manifest.get("visual_glb") or "visual.glb")
    if not glb.is_file():
        return []
    import trimesh

    scene = trimesh.load(glb, force="scene")
    out: list[dict[str, Any]] = []
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        mesh = scene.geometry[geom_name].copy()
        mesh.apply_transform(transform)
        bounds = np.asarray(mesh.bounds, dtype=float) * 1000.0
        out.append({"name": str(node), "min_mm": _round(bounds[0]), "max_mm": _round(bounds[1])})
    out.sort(key=lambda part: part["min_mm"][2])
    return out


def list_asset_targets(assets_root: Path | None = None) -> list[tuple[str, str]]:
    """Every ``(category, asset_id)`` directory under the assets root that carries a manifest."""
    root = assets_root or ASSETS_ROOT
    out: list[tuple[str, str]] = []
    if not root.is_dir():
        return out
    for cat_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for adir in sorted(p for p in cat_dir.iterdir() if p.is_dir()):
            if (adir / "manifest.json").is_file():
                out.append((cat_dir.name, adir.name))
    return out


def _toolhead_presets() -> dict[str, dict]:
    from printsim.schema.printer import TOOLHEAD_PRESETS

    return TOOLHEAD_PRESETS


def _toolhead_datum(asset_id: str, manifest: dict[str, Any]) -> str:
    """Rail mount the toolhead's offsets are measured on: ``"front"`` (default) or ``"top"``."""
    declared = str(manifest.get("x_rail_mount") or "").strip().lower()
    if declared in ("front", "top"):
        return declared
    preset = _toolhead_presets().get(asset_id) or {}
    return str(preset.get("offset_datum_rail_mount") or "front")


# ---------------------------------------------------------------------------
# Per-asset contracts
# ---------------------------------------------------------------------------


def check_asset_contracts(
    category: str, asset_id: str, assets_root: Path | None = None
) -> list[ContractCheck]:
    """Geometric contracts for one baked asset.  Needs only ``manifest.json`` + ``visual.glb``."""
    target = f"{category}/{asset_id}"
    checks: list[ContractCheck] = []

    def rec(name: str, ok: bool, measured: Any, expected: str, detail: str = "", ref: str = "") -> None:
        checks.append(
            ContractCheck(
                check=name,
                target=target,
                status="pass" if ok else "fail",
                measured=measured,
                expected=expected,
                detail=detail,
                reference=ref,
            )
        )

    manifest = read_manifest(category, asset_id, assets_root)
    if manifest is None:
        rec("manifest_present", False, None, "manifest.json exists", str((assets_root or ASSETS_ROOT) / target))
        return checks

    rec(
        "manifest_identity",
        manifest.get("category") == category and manifest.get("asset_id") == asset_id,
        {"category": manifest.get("category"), "asset_id": manifest.get("asset_id")},
        f"manifest category/asset_id == {target}",
        "A copied bundle keeps the old id and silently shadows the asset it was copied from.",
    )

    has_se = ((assets_root or ASSETS_ROOT) / category / asset_id / "superelement.npz").is_file()
    p0, p1, com = _vec3(manifest.get("port0_mm")), _vec3(manifest.get("port1_mm")), _vec3(manifest.get("com_mm"))
    mass_kg = manifest.get("mass_kg")

    if has_se:
        mass_ok = isinstance(mass_kg, (int, float)) and math.isfinite(float(mass_kg)) and float(mass_kg) > 0.0
        rec(
            "manifest_datums_finite",
            p0 is not None and p1 is not None and com is not None and mass_ok,
            {"port0_mm": manifest.get("port0_mm"), "port1_mm": manifest.get("port1_mm"),
             "com_mm": manifest.get("com_mm"), "mass_kg": mass_kg},
            "port0_mm, port1_mm, com_mm finite 3-vectors and mass_kg > 0",
        )

    bounds = visual_bounds_mm(category, asset_id, assets_root)
    if bounds is None:
        rec("visual_glb_readable", False, None, "visual.glb loads with non-empty bounds")
        return checks

    extent = float(np.max(bounds[1] - bounds[0]))
    rec(
        "glb_units_mm_scale",
        GLB_EXTENT_RANGE_MM[0] <= extent <= GLB_EXTENT_RANGE_MM[1],
        round(extent, 2),
        f"largest visual extent within {GLB_EXTENT_RANGE_MM[0]:g}-{GLB_EXTENT_RANGE_MM[1]:g} mm",
        "visual.glb must be stored in metres; an extent 1000x out means it was exported in mm.",
    )

    datums = {k: v for k, v in (("port0_mm", p0), ("port1_mm", p1), ("com_mm", com)) if v is not None}
    if datums:
        outside = {
            k: round(float(np.max(np.maximum(bounds[0] - v, v - bounds[1]))), 2) for k, v in datums.items()
        }
        rec(
            "datums_inside_visual_bbox",
            all(d <= DATUM_BBOX_MARGIN_MM for d in outside.values()),
            {"outside_by_mm": outside, "bbox_min_mm": _round(bounds[0], 1), "bbox_max_mm": _round(bounds[1], 1)},
            f"ports and centre of mass within the visual bbox (+{DATUM_BBOX_MARGIN_MM:g} mm)",
            "The FEA mesh and the drawn mesh disagree on frame, axis order or units.",
            f"{_PITFALLS} §4A",
        )

    if p0 is not None and p1 is not None:
        sep = float(np.linalg.norm(p1 - p0))
        rec("ports_distinct", sep >= MIN_PORT_SEPARATION_MM, round(sep, 2),
            f"|port1 - port0| >= {MIN_PORT_SEPARATION_MM:g} mm", ref=f"{_PITFALLS} §1G")

    if category in _HOTEND_LIKE and p0 is not None and p1 is not None:
        rec("hotend_port0_at_origin", float(np.linalg.norm(p0)) <= PORT_ORIGIN_TOL_MM, _round(p0),
            "Port 0 (mounting flange) at the origin")
        lateral = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        rec(
            "hotend_axis_points_down",
            lateral <= HOTEND_LATERAL_TOL_MM and float(p1[2] - p0[2]) <= -HOTEND_MIN_LENGTH_MM,
            {"port1_mm": _round(p1), "lateral_mm": round(lateral, 2)},
            f"Port 1 straight down -Z: lateral <= {HOTEND_LATERAL_TOL_MM:g} mm, "
            f"dz <= -{HOTEND_MIN_LENGTH_MM:g} mm",
            "Nozzle tip is not below the flange: the hotend is upside down or lying on its side.",
            f"{_PITFALLS} §2A",
        )
        tip_gap = float(p1[2] - bounds[0][2])
        rec(
            "hotend_nozzle_is_lowest_point",
            abs(tip_gap) <= HOTEND_TIP_TOL_MM,
            {"port1_z_mm": round(float(p1[2]), 2), "visual_min_z_mm": round(float(bounds[0][2]), 2),
             "gap_mm": round(tip_gap, 2)},
            f"Port 1 Z within {HOTEND_TIP_TOL_MM:g} mm of the lowest point of visual.glb",
            "Port 1 is meant to be the nozzle tip; the drawn hotend ends somewhere else.",
            f"{_PITFALLS} §2A",
        )
        if com is not None:
            com_lat = float(math.hypot(com[0], com[1]))
            rec(
                "hotend_com_between_ports",
                com_lat <= HOTEND_COM_LATERAL_TOL_MM
                and float(p1[2]) <= float(com[2]) <= HOTEND_COM_ABOVE_FLANGE_MM,
                _round(com),
                f"centre of mass on the axis (<= {HOTEND_COM_LATERAL_TOL_MM:g} mm) between nozzle and flange",
            )

    if category == "toolheads" and p0 is not None and p1 is not None:
        datum = _toolhead_datum(asset_id, manifest)
        rec("toolhead_port0_at_origin", float(np.linalg.norm(p0)) <= PORT_ORIGIN_TOL_MM, _round(p0),
            "Port 0 (carriage bolt face) at the origin", ref=f"{_PITFALLS} §4A")
        rec(
            "toolhead_nozzle_in_front",
            float(p1[1]) < 0.0,
            {"port1_y_mm": round(float(p1[1]), 2)},
            "Port 1 (hotend mount) at -Y, in front of the carriage",
            "The hotend mount is behind the rail: the toolhead is rotated 180 deg about Z.",
            f"{_PITFALLS} §1D",
        )
        if datum == "front" and com is not None:
            # A body normally hangs in front of the carriage. The one physical exception is read
            # from the CAD, never from a flag: a body that wraps the X beam. It must still hold its
            # hotend in front of the carriage and enclose it, and its centre of mass must stay in
            # front of the beam's rear face. A conventional toolhead turned 180 deg about Z has its
            # hotend seat behind the carriage, so it never qualifies.
            beam_rear_y = -float(port0_from_xbeam_axis_mm()["front"][1]) + 0.5 * REFERENCE_XBEAM_DEPTH_MM
            wraps_beam = (
                float(p1[1]) < 0.0
                and float(bounds[1][1]) >= beam_rear_y
                and float(bounds[0][1]) <= float(p1[1]) - MIN_HOTEND_RADIUS_MM
            )
            measured = {"com_y_mm": round(float(com[1]), 2)}
            if wraps_beam and float(com[1]) >= 0.0:
                measured["visual_bbox_y_mm"] = [round(float(bounds[0][1]), 2), round(float(bounds[1][1]), 2)]
                measured["beam_rear_face_y_mm"] = round(beam_rear_y, 2)
            rec(
                "toolhead_body_in_front",
                float(com[1]) < 0.0 or (wraps_beam and float(com[1]) < beam_rear_y),
                measured,
                "chassis centre of mass at -Y for a front-carriage toolhead, or in front of the X beam's "
                f"rear face (Y < {beam_rear_y:g} mm) for a body whose mesh wraps the beam with its hotend in front",
                ref=f"{_PITFALLS} §3C, §6B",
            )
        offsets = {
            "port1_x_mm": round(float(p1[0]), 2),
            "visual_bbox_center_x_mm": round(float(0.5 * (bounds[0][0] + bounds[1][0])), 2),
        }
        if com is not None:
            offsets["com_x_mm"] = round(float(com[0]), 2)
        rec(
            "toolhead_lateral_symmetry",
            all(abs(v) <= TOOLHEAD_SYMMETRY_TOL_MM for v in offsets.values()),
            offsets,
            f"Port 1, centre of mass and visual bbox centred on X within {TOOLHEAD_SYMMETRY_TOL_MM:g} mm",
            "A toolhead rotated 90 deg about Z puts its long front-back axis along X.",
        )

    return checks


# ---------------------------------------------------------------------------
# Left / right mirror pairs
# ---------------------------------------------------------------------------


def _mirror_x(vec: np.ndarray) -> np.ndarray:
    return np.array([-vec[0], vec[1], vec[2]], dtype=float)


_SIDE_TOKEN = re.compile(r"_(left|right)(?=_|$)")


def side_partner_id(asset_id: str) -> tuple[str, str] | None:
    """``(side, partner id)`` of a ``_left`` / ``_right`` station, the side token anywhere in the id
    (``monolith_sheet_rear_left_vt_9mm_long_ft`` <-> ``..._rear_right_vt_9mm_long_ft``); None if it has none."""
    hits = list(_SIDE_TOKEN.finditer(asset_id))
    if not hits:
        return None
    m = hits[-1]
    side = m.group(1)
    other = "right" if side == "left" else "left"
    return side, asset_id[: m.start()] + "_" + other + asset_id[m.end():]


def check_mirror_pairs(assets_root: Path | None = None) -> list[ContractCheck]:
    """``_left`` / ``_right`` stations must exist as pairs and mirror each other about X.

    The side may sit anywhere in the id (the Monolith variants carry their configuration after it).
    """
    targets = list_asset_targets(assets_root)
    ids = {(c, a) for c, a in targets}
    checks: list[ContractCheck] = []
    ref = f"{_PITFALLS} §1F"

    for cat, aid in targets:
        sp = side_partner_id(aid)
        if sp is not None and (cat, sp[1]) not in ids:
            checks.append(ContractCheck(
                "mirror_pair_complete", f"{cat}/{aid}", "fail", None,
                f"partner {sp[1]} exists", reference=ref))

    for cat, aid in targets:
        sp = side_partner_id(aid)
        if sp is None or sp[0] != "left":
            continue
        rid = sp[1]
        if (cat, rid) not in ids:
            continue
        m_side = list(_SIDE_TOKEN.finditer(aid))[-1]
        target = f"{cat}/{aid[: m_side.start()]}_left|right{aid[m_side.end():]}"
        ml, mr = read_manifest(cat, aid, assets_root) or {}, read_manifest(cat, rid, assets_root) or {}

        def rec(name: str, ok: bool, measured: Any, expected: str) -> None:
            checks.append(ContractCheck(name, target, "pass" if ok else "fail", measured, expected, reference=ref))

        port_dev: dict[str, float] = {}
        for key in ("port0_mm", "port1_mm"):
            a, b = _vec3(ml.get(key)), _vec3(mr.get(key))
            if a is not None and b is not None:
                port_dev[key] = round(float(np.max(np.abs(_mirror_x(a) - b))), 2)
        if port_dev:
            rec("mirror_pair_ports_mirrored", all(d <= MIRROR_PORT_TOL_MM for d in port_dev.values()),
                {"max_deviation_mm": port_dev}, f"right ports == left ports mirrored in X (<= {MIRROR_PORT_TOL_MM:g} mm)")

        # Differences the published CAD has and the manifests declare (``mirror_partner_differences``,
        # written from the CAD by the bake): a motor flipped in Z (crazy-ivan steppers), bodies one
        # side has and the other has not. Everything else is compared as for any pair.
        dl, dr = ml.get("mirror_partner_differences") or {}, mr.get("mirror_partner_differences") or {}
        flip_z = bool(dl.get("flip_z")) and bool(dr.get("flip_z"))
        bl, br = visual_bounds_mm(cat, aid, assets_root), visual_bounds_mm(cat, rid, assets_root)
        if bl is not None and br is not None:
            if flip_z:
                mirrored = np.array([[-bl[1][0], bl[0][1], -bl[1][2]], [-bl[0][0], bl[1][1], -bl[0][2]]])
            else:
                mirrored = np.array([[-bl[1][0], bl[0][1], bl[0][2]], [-bl[0][0], bl[1][1], bl[1][2]]])
            dev = round(float(np.max(np.abs(mirrored - br))), 2)
            rec("mirror_pair_bbox_mirrored", dev <= MIRROR_BBOX_TOL_MM, {"max_deviation_mm": dev, "flip_z_declared": flip_z},
                f"right visual bbox == left bbox mirrored in X{' and Z (declared)' if flip_z else ''} "
                f"(<= {MIRROR_BBOX_TOL_MM:g} mm)")

        ma, mb = ml.get("mass_kg"), mr.get("mass_kg")
        if isinstance(ma, (int, float)) and isinstance(mb, (int, float)) and max(ma, mb) > 0:
            xa = sum(float(e.get("mass_g", 0.0)) for e in dl.get("extra_bodies") or []) * 1e-3
            xb = sum(float(e.get("mass_g", 0.0)) for e in dr.get("extra_bodies") or []) * 1e-3
            a_, b_ = float(ma) - xa, float(mb) - xb
            frac = abs(a_ - b_) / max(a_, b_) if max(a_, b_) > 0.0 else 1.0
            rec("mirror_pair_mass_matches", frac <= MIRROR_MASS_TOL_FRAC,
                {"difference_pct": round(100.0 * frac, 2), "declared_extra_g": [round(1e3 * xa, 2), round(1e3 * xb, 2)]},
                f"mass within {100.0 * MIRROR_MASS_TOL_FRAC:g} %, after declared extra bodies")

        ka, kb = ml.get("port_stiffness_n_per_mm") or {}, mr.get("port_stiffness_n_per_mm") or {}
        k_dev = {
            ax: round(100.0 * abs(float(ka[ax]) - float(kb[ax])) / max(float(ka[ax]), float(kb[ax])), 2)
            for ax in ("kx", "ky", "kz")
            if ax in ka and ax in kb and max(float(ka[ax]), float(kb[ax])) > 0.0
        }
        if k_dev:
            inner = bool(dl.get("internal_flip_z")) and bool(dr.get("internal_flip_z"))
            tol = MIRROR_STIFFNESS_DECLARED_TOL_FRAC if inner else MIRROR_STIFFNESS_TOL_FRAC
            rec("mirror_pair_stiffness_matches",
                all(d <= 100.0 * tol for d in k_dev.values()),
                {"difference_pct": k_dev, "internal_flip_z_declared": inner},
                f"kx, ky, kz within {100.0 * tol:g} %{' (internal Z flip declared)' if inner else ''}")

    return checks


# ---------------------------------------------------------------------------
# Toolhead presets vs their CAD
# ---------------------------------------------------------------------------


def _hotend_length_range_mm(assets_root: Path | None = None) -> tuple[float, float] | None:
    lengths = []
    for cat, aid in list_asset_targets(assets_root):
        if cat != "hotends":
            continue
        man = read_manifest(cat, aid, assets_root) or {}
        p0, p1 = _vec3(man.get("port0_mm")), _vec3(man.get("port1_mm"))
        if p0 is not None and p1 is not None and float(p0[2] - p1[2]) > 0.0:
            lengths.append(float(p0[2] - p1[2]))
    return (min(lengths), max(lengths)) if lengths else None


def check_toolhead_preset_contracts(assets_root: Path | None = None) -> list[ContractCheck]:
    """Each ``TOOLHEAD_PRESETS`` entry must agree with the CAD asset it resolves to."""
    from printsim.geometry._builder_toolhead import resolve_toolhead_cad_asset_id
    from printsim.schema.printer import Z_PROBE_CATALOG

    presets = _toolhead_presets()
    ref_faces = port0_from_xbeam_axis_mm()
    assets = {a for c, a in list_asset_targets(assets_root) if c == "toolheads"}
    hotend_range = _hotend_length_range_mm(assets_root)
    checks: list[ContractCheck] = []

    for aid in sorted(assets - set(presets)):
        checks.append(ContractCheck(
            "toolhead_asset_has_preset", f"toolheads/{aid}", "fail", None,
            "a TOOLHEAD_PRESETS entry with this id",
            "A baked toolhead no preset resolves to is never loaded by the builder.",
            "src/printsim/schema/printer.py TOOLHEAD_PRESETS"))

    for pid, preset in presets.items():
        target = f"presets/toolheads/{pid}"

        def rec(name: str, ok: bool, measured: Any, expected: str, detail: str = "", ref: str = "") -> None:
            checks.append(ContractCheck(name, target, "pass" if ok else "fail", measured, expected, detail, ref))

        noz, cog = _vec3(preset.get("nozzle_offset_mm")), _vec3(preset.get("cog_offset_mm"))
        if noz is None or cog is None:
            rec("preset_offsets_finite", False,
                {"nozzle_offset_mm": preset.get("nozzle_offset_mm"), "cog_offset_mm": preset.get("cog_offset_mm")},
                "finite 3-vectors")
            continue

        rec("preset_nozzle_below_and_in_front", float(noz[2]) < 0.0 and float(noz[1]) <= 0.0, _round(noz),
            "nozzle_offset_mm has Z < 0 (below the rail) and Y <= 0 (front)", ref=f"{_PITFALLS} §3C")
        rec("preset_lateral_symmetry",
            abs(float(noz[0])) <= TOOLHEAD_SYMMETRY_TOL_MM and abs(float(cog[0])) <= TOOLHEAD_SYMMETRY_TOL_MM,
            {"nozzle_x_mm": round(float(noz[0]), 2), "cog_x_mm": round(float(cog[0]), 2)},
            f"nozzle and centre of gravity within {TOOLHEAD_SYMMETRY_TOL_MM:g} mm of X = 0")

        asset_id = resolve_toolhead_cad_asset_id(pid, z_probe_type=preset.get("z_probe_type"))
        manifest = read_manifest("toolheads", asset_id, assets_root) if asset_id else None

        # With offsets measured from the X-beam centreline, a front-carriage nozzle must clear the
        # carriage bolt face. Numbers authored from the carriage itself fail here. The one physical
        # exception is read from the CAD, never from a flag: a hotend seat below the carriage block
        # whose own axis is within that distance of the face. That hotend passes under the rail, and
        # `preset_nozzle_xy_matches_cad_port1` below still pins its nozzle to the CAD hotend axis.
        if str(preset.get("offset_datum_rail_mount") or "front") == "front":
            face_y = float(ref_faces["front"][1])
            clearance = face_y - float(noz[1])
            seat_p0, seat_p1 = _vec3((manifest or {}).get("port0_mm")), _vec3((manifest or {}).get("port1_mm"))
            seat_drop = float(seat_p0[2] - seat_p1[2]) if seat_p0 is not None and seat_p1 is not None else None
            cad_axis_clearance = (
                float(seat_p0[1] - seat_p1[1]) if seat_p0 is not None and seat_p1 is not None else None
            )
            underslung = (
                seat_drop is not None
                and cad_axis_clearance is not None
                and seat_drop >= CARRIAGE_BLOCK_HALF_WIDTH_MM
                and cad_axis_clearance < MIN_NOZZLE_CLEARANCE_FROM_FACE_MM
            )
            measured = {"nozzle_y_mm": round(float(noz[1]), 2), "carriage_face_y_mm": face_y,
                        "clearance_mm": round(clearance, 2)}
            if underslung:
                measured["cad_hotend_seat_below_block_centre_mm"] = round(float(seat_drop), 2)
                measured["cad_hotend_axis_in_front_of_face_mm"] = round(float(cad_axis_clearance), 2)
            rec("preset_nozzle_clears_carriage_face",
                clearance >= MIN_NOZZLE_CLEARANCE_FROM_FACE_MM or underslung,
                measured,
                f"nozzle at least {MIN_NOZZLE_CLEARANCE_FROM_FACE_MM:g} mm in front of the carriage bolt face "
                f"(Y <= {face_y - MIN_NOZZLE_CLEARANCE_FROM_FACE_MM:g} mm), or an underslung CAD hotend seat "
                f"(Port 1 at least {CARRIAGE_BLOCK_HALF_WIDTH_MM:g} mm below Port 0 and less than "
                f"{MIN_NOZZLE_CLEARANCE_FROM_FACE_MM:g} mm in front of it)",
                "The nozzle is inside or behind the carriage: the offsets were probably measured from the "
                "carriage, not from the X-beam centreline.", f"{_PITFALLS} §6A")

        if manifest is None:
            checks.append(ContractCheck(
                "preset_cad_link", target, "skip", None, "CAD asset to cross-check against",
                "No baked CAD asset; this preset uses the procedural toolhead model."))
            continue

        p0, p1 = _vec3(manifest.get("port0_mm")), _vec3(manifest.get("port1_mm"))
        mass_kg = manifest.get("mass_kg")
        if isinstance(mass_kg, (int, float)):
            cad_g = 1000.0 * float(mass_kg)
            rec("preset_mass_exceeds_cad_chassis", float(preset.get("total_mass_g", 0.0)) >= cad_g,
                {"preset_total_mass_g": preset.get("total_mass_g"), "cad_chassis_mass_g": round(cad_g, 1)},
                "preset on-rail mass >= mass of the bare CAD chassis it contains", ref=f"{_PITFALLS} §3C")
        if p0 is None or p1 is None:
            continue

        # Port 0 expressed in the preset frame (origin on the X-beam centreline)
        datum = _toolhead_datum(asset_id, manifest)
        declared_p0 = _vec3(manifest.get("port0_from_xbeam_axis_mm"))
        port0_in_preset = declared_p0 if declared_p0 is not None else np.array(ref_faces.get(datum, ref_faces["front"]))
        hotend_mount = port0_in_preset + (p1 - p0)
        probe = Z_PROBE_CATALOG.get(str(preset.get("z_probe_type") or ""), {})
        noz_eff = noz + np.array([0.0, float(probe.get("cog_y_shift_mm", 0.0)), 0.0])

        xy_err = float(math.hypot(noz_eff[0] - hotend_mount[0], noz_eff[1] - hotend_mount[1]))
        rec(
            "preset_nozzle_xy_matches_cad_port1",
            xy_err <= PRESET_NOZZLE_XY_TOL_MM,
            {"preset_nozzle_xy_mm": _round(noz_eff[:2]), "cad_hotend_axis_xy_mm": _round(hotend_mount[:2]),
             "error_mm": round(xy_err, 2),
             "preset_shift_needed_mm": _round(hotend_mount[:2] - noz_eff[:2]), "datum": datum},
            f"preset nozzle XY on the CAD hotend axis (Port 1) within {PRESET_NOZZLE_XY_TOL_MM:g} mm",
            "Hotends hang straight down from Port 1, so the FEA nozzle node and the drawn nozzle "
            "should share X and Y. Either the preset offset or the Port 1 datum is wrong.",
            f"{_PITFALLS} §3C, §4A",
        )
        seat = manifest.get("hotend_seat")
        if isinstance(seat, dict) and "nozzle_datum_z_mm" in seat:
            datum_z = float(port0_in_preset[2]) + float(seat["nozzle_datum_z_mm"])
            rec(
                "preset_nozzle_z_matches_hotend_seat",
                abs(float(noz[2]) - datum_z) <= PRESET_HOTEND_LENGTH_MARGIN_MM,
                {"preset_nozzle_z_mm": round(float(noz[2]), 2), "cad_nozzle_datum_z_mm": round(datum_z, 2)},
                f"preset nozzle Z within {PRESET_HOTEND_LENGTH_MARGIN_MM:g} mm of the manifest's hotend-seat nozzle datum",
                "This toolhead re-seats every hotend so the nozzle lands on one datum; the preset must use it.",
                f"{_PITFALLS} §4E",
            )
        if hotend_range is not None:
            implied = float(hotend_mount[2] - noz_eff[2])
            lo = hotend_range[0] - PRESET_HOTEND_LENGTH_MARGIN_MM
            hi = hotend_range[1] + PRESET_HOTEND_LENGTH_MARGIN_MM
            rec(
                "preset_nozzle_z_implies_real_hotend",
                lo <= implied <= hi,
                {"implied_hotend_length_mm": round(implied, 2), "preset_nozzle_z_mm": round(float(noz[2]), 2),
                 "cad_port1_z_mm": round(float(p1[2]), 2)},
                f"Port 1 Z minus preset nozzle Z within the baked hotend lengths ({lo:.1f}-{hi:.1f} mm)",
                "The drop from the hotend mount to the preset nozzle is not the length of any real hotend.",
                f"{_PITFALLS} §2A",
            )

    return checks


HOTEND_MASS_TOL_FRAC = 0.30  # baked hotends run -25 % to +20 % of the catalog mass; one is +74 %


def check_hotend_catalog_contracts(assets_root: Path | None = None) -> list[ContractCheck]:
    """A baked hotend's mass must be in the neighbourhood of the mass the catalog gives it.

    The baked mesh leaves out the fan, heater cartridge and wiring and may simplify the block,
    so the two are not expected to be equal, but a hotend 74 % heavier than its datasheet was
    meshed from the wrong solids or with the wrong material.
    """
    from printsim.schema.printer import HOTEND_CATALOG

    checks: list[ContractCheck] = []
    for cat, aid in list_asset_targets(assets_root):
        if cat != "hotends":
            continue
        manifest = read_manifest(cat, aid, assets_root) or {}
        catalog_g = (HOTEND_CATALOG.get(aid) or {}).get("mass_g")
        baked_kg = manifest.get("mass_kg")
        if not isinstance(catalog_g, (int, float)) or not isinstance(baked_kg, (int, float)) or catalog_g <= 0:
            continue
        ratio = 1000.0 * float(baked_kg) / float(catalog_g)
        checks.append(ContractCheck(
            "hotend_mass_near_catalog", f"{cat}/{aid}",
            "pass" if abs(ratio - 1.0) <= HOTEND_MASS_TOL_FRAC else "fail",
            {"baked_mass_g": round(1000.0 * float(baked_kg), 1), "catalog_mass_g": float(catalog_g),
             "difference_pct": round(100.0 * (ratio - 1.0), 1)},
            f"baked mass within {100.0 * HOTEND_MASS_TOL_FRAC:g} % of HOTEND_CATALOG mass_g",
            "The mesh was built from the wrong solids or materials, or the catalog mass is wrong.",
            "src/printsim/schema/printer.py HOTEND_CATALOG"))
    return checks


# ---------------------------------------------------------------------------
# Waivers & gate
# ---------------------------------------------------------------------------


def load_waivers(path: Path | None = None) -> list[dict[str, Any]]:
    """Read ``contract_waivers.yaml``: a list of ``{check, target, reason, status, added}``."""
    p = path or WAIVERS_PATH
    if not p.is_file():
        return []
    import yaml

    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    waivers = data.get("waivers") or []
    for w in waivers:
        if not (isinstance(w, dict) and w.get("check") and w.get("target") and str(w.get("reason") or "").strip()):
            raise ValueError(f"Invalid waiver in {p}: each needs check, target and a non-empty reason: {w!r}")
    return list(waivers)


def _matrix_health_checks(targets: list[tuple[str, str]], assets_root: Path | None) -> list[ContractCheck]:
    from .recipes import verify_baked_asset

    root = assets_root or ASSETS_ROOT
    out: list[ContractCheck] = []
    for cat, aid in targets:
        if not (root / cat / aid / "superelement.npz").is_file():
            continue
        rep = verify_baked_asset(cat, aid, assets_root=assets_root)
        failed = [c["name"] for c in rep.checks if not c["passed"]]
        out.append(ContractCheck(
            "matrix_health", f"{cat}/{aid}", "pass" if rep.passed else "fail",
            {"failed": failed} if failed else None,
            "verify_baked_asset(): symmetric SPD matrices, 6 rigid-body modes < 0.05 Hz, GLB budget",
            rep.summary, f"{_PITFALLS} pre-finish checklist"))
    return out


def run_contract_gate(
    targets: Iterable[str] | None = None,
    category: str | None = None,
    assets_root: Path | None = None,
    waivers_path: Path | None = None,
    include_matrix_health: bool = True,
    include_assets: bool = True,
    extra_checks: Iterable[ContractCheck] | None = None,
    extra_scope_complete: bool = False,
) -> ContractReport:
    """Run every contract and return one verdict.

    ``targets`` are ``"category/asset_id"`` strings; omit them (and ``category``) to check the
    whole registry.  Registry-wide checks (L/R pairs, presets) always run on a full pass, and on
    a filtered pass only their results that touch the selected assets are kept.

    ``extra_checks`` are checks computed elsewhere (the physics invariants of
    ``engine/invariants.py``, targets ``specs/<name>``) that share this verdict and the waiver
    file; ``extra_scope_complete`` says they cover every shipped example, so a waiver for a spec
    that was not evaluated is stale. ``include_assets=False`` skips the asset registry.
    """
    all_targets = list_asset_targets(assets_root) if include_assets else []
    wanted = {t.strip().strip("/") for t in targets} if targets else None
    selected = [
        (c, a)
        for c, a in all_targets
        if (wanted is None or f"{c}/{a}" in wanted) and (category is None or c == category)
    ]
    full_pass = include_assets and wanted is None and category is None
    checks: list[ContractCheck] = []

    if wanted:
        for missing in sorted(wanted - {f"{c}/{a}" for c, a in all_targets}):
            checks.append(ContractCheck("manifest_present", missing, "fail", None, "asset exists in the registry"))

    for cat, aid in selected:
        checks.extend(check_asset_contracts(cat, aid, assets_root))
    if include_matrix_health:
        checks.extend(_matrix_health_checks(selected, assets_root))

    selected_ids = {f"{c}/{a}" for c, a in selected}

    def touches_selection(target: str) -> bool:
        if full_pass:
            return True
        if target.startswith("presets/toolheads/"):
            return f"toolheads/{target.rsplit('/', 1)[1]}" in selected_ids
        if target.endswith("_left|right"):
            stem = target[: -len("_left|right")]
            return f"{stem}_left" in selected_ids or f"{stem}_right" in selected_ids
        return target in selected_ids

    if include_assets:
        checks.extend(c for c in check_mirror_pairs(assets_root) if touches_selection(c.target))
        checks.extend(c for c in check_toolhead_preset_contracts(assets_root) if touches_selection(c.target))
        checks.extend(c for c in check_hotend_catalog_contracts(assets_root) if touches_selection(c.target))
    checks.extend(extra_checks or ())

    waivers = load_waivers(waivers_path)
    by_key = {(str(w["check"]), str(w["target"])): w for w in waivers}
    used: set[tuple[str, str]] = set()
    for c in checks:
        w = by_key.get((c.check, c.target))
        if w is not None and c.status == "fail":
            c.status = "waived"
            c.waiver_reason = str(w["reason"]).strip()
            used.add((c.check, c.target))

    evaluated_targets = {c.target for c in checks}

    def in_scope(target: str) -> bool:
        # A waiver is judged only when its target was evaluated, or its whole domain was
        return target in evaluated_targets or (extra_scope_complete if target.startswith("specs/") else full_pass)

    stale = [
        {"check": k[0], "target": k[1],
         "why": "the check now passes; delete this waiver" if k[1] in evaluated_targets
         else "the target no longer exists; delete this waiver"}
        for k in by_key
        if k not in used and in_scope(k[1])
    ]

    passed = not any(c.status == "fail" for c in checks) and not stale
    return ContractReport(passed=passed, checks=checks, stale_waivers=stale)

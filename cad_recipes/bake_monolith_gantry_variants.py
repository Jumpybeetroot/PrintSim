#!/usr/bin/env python3
"""Bake every Monolith Gantry station variant (printed, sheet metal, LDO milled) as explicit bolted assemblies.

Sources, read as published (nothing redrawn):

* ``cad_sources/monolith_gantry`` - https://github.com/Monolith3D/Monolith_Gantry (CC BY-NC-SA 4.0),
  ``CAD/<station>/*.step``: printed and sheet-metal XY joints, front and rear motor mounts, front
  motorless (2WD idler) mounts and V2 Z joints, one STEP per configuration. ``STLs/`` gives each
  printed part in its print orientation. ``FAQ.md`` gives the print settings.
* ``cad_sources/ldo_monolith/repo`` - https://github.com/Monolith3D/LDO_Monolith_Gantry_Kits, the same
  stations milled in 6061 (``LDO_*``) plus the LDO Hybrid / Milled / SLM V2 Z joints.

Every STEP sits in the 250 mm Trident frame: Y extrusions on X = +-195 mm, front and rear X
extrusions near Y = -+195 mm, the X beam on Y = 23.5 mm, everything on Z = 0 at the belt plane.
The file name is the configuration, and becomes the asset id:

    XY_<side>/<Mat>_<2WD|AWD>_<6|9>mm               monolith_<mat>_<drive>_xy_<side>_<belt>
    Front_<side>/<Mat>_2WD_<V2|VT>_<belt>           monolith_<mat>_2wd_front_<side>_<frame>_<belt>
    Front_<side>/<Mat>_AWD_<V2|VT>_<belt>_<0|1>_<FT|NP>
                                                    monolith_<mat>_awd_front_<side>_<frame>_<belt>_<layout>_<prot>
    Rear_<side>/<Mat>_<V2|VT>_<belt>_<0|1>_<FT|NP>  monolith_<mat>_rear_<side>_<frame>_<belt>_<layout>_<prot>
    Z_joint/<Zmat>_V2_<belt>[_<A|B>]_<S|D>_<FT|NP>  monolith_<zmat>_z_joint_<belt>_<s|d>_<prot>

``<mat>`` printed / sheet / ldo; ``<zmat>`` printed / hybrid / slm / ldo_hybrid / ldo_milled / ldo_slm.
``<layout>`` ``long`` (file ``_0``: long-shaft S45R stepper on top, shaft carried in double shear
below) or ``std`` (file ``_1``, 6 mm belts only: a standard-shaft stepper hung under the mount,
"crazy ivan"). ``<prot>`` ``ft`` (Full Travel: mounts 4 mm outside the frame) or ``np`` (No
Protrusion). Z joints ``A`` and ``B`` are the same part mirrored for the two sides of the gantry; only
``A`` is baked. The existing LDO assets (``monolith_awd_*``, ``monolith_2wd_*``,
``monolith_v24_z_joint``, baked by ``bake_monolith_awd_explicit.py`` / ``bake_monolith_2wd_explicit.py``)
are not touched, and the LDO files they duplicate are skipped: both LDO XY joints, the Trident
Full-Travel front and rear mounts (the user's Onshape AWD 300 puts the same plates in the same place:
motor shaft 32.5 / 7.5 mm from the corner against 7.0 mm FT and 11.0 mm NP) and the 2WD Trident front.

Asset frames, as the LDO stations: XY joints with the Y extrusion centreline on X = 0 and the X beam
on Y = 0 (inboard +X on the left joint, -X on the right); corner mounts with the frame corner (Y and
X extrusion centrelines) at the origin; Z joints with the Z column centreline at the origin.

Ports, read from the CAD of each file:

    XY joint      port0 = MGN9H Y carriage (rigid steel; its balls are the builder's rail spring)
                  port1 = X beam, a 2020 section from the joint face it butts against outward, its
                          screws threading into T-nuts (T-slot joint, ``printsim.fea.tslot_joint``)
    corner mount  port0 = the frame extrusions the CAD puts T-nuts in (each 2020 section centred on
                          its T-nuts' slot line: the Y extrusion, and the front or rear X extrusion
                          where the mount clamps one), T-slot joints
                  port1 = NEMA17 can and shaft (motor mounts), or the pin of the toothed idler
                          (motorless 2WD front mounts), with the F695 seats on it
    Z joint       port0 = MGN9H Z carriage(s) (one, or two for a double joint)
                  port1 = the gantry corner under the joint, from the joint's seat face(s)

Bodies:

* printed parts (``Printed_*``, the hybrid Z joint's printed shell, the NP / FT spacers): ABS
  (``abs_printed``, the first material the Monolith FAQ lists; the Studio rescales to the material a
  build is printed in), with the Monolith FAQ's print settings, 8 walls, 8 top/bottom layers, 40 %
  infill. The FAQ gives no line width or layer height; 0.4 mm and 0.2 mm (the Voron defaults the
  Monolith is printed with) are assumed. Build direction: the published STL of that part, which is
  laid out in print orientation, registered onto the assembled body
  (``voron_gantry_explicit_common.build_dir_from_stl``).
* sheet-metal plates and spacers (``Sheet_metal_*``): 5052-H32 aluminium sheet (``aluminum_5052_sheet``),
  the alloy laser-cutting services stock by default in the 3-3.2 mm and 4.7-5 mm gauges the DXF names
  give; 6061-T6 and 7075-T6 are the other common choices and the Studio rescales to them. Meshed
  with body-fitted quadratic tetrahedra (``element="tet10"``): a 3 mm plate is far too stiff in
  bending with linear ones (``docs/CAD_AND_FEA_PITFALLS.md`` §1L). Face roughness: the machined
  value of ``_gantry_kit_explicit`` (2.0 um rms); rolled sheet is smoother, so the contact patches
  are, if anything, slightly soft.
* LDO parts (``V??-???``): 6061-T6, machined faces, as ``bake_monolith_awd_explicit.py``.
* SLM Z joints: AlSi10Mg (``slm_aluminum``) with as-built faces (12.5 um rms, the input of
  ``bake_microwaved_bowden_explicit.py``).

Added: the four frame screws of the sheet-metal and LDO V2 front mounts. On a V2 gantry those screws pass
through the Z joint and the Z-joint STEP draws them; the front-mount STEP draws only their T-nuts
(``add_missing_frame_screws``; the user's decision, recorded in each manifest).

Left out: idler and pulley stacks (pins, pulleys, shims, the small printed idler spacers), Z belt
clamps and clips (they hold the Z belt, not the joint), endstops. Each is a load path into the
station that the drive-train model already carries, or none.

    uv run python cad_recipes/bake_monolith_gantry_variants.py --list [--match REGEX]
    uv run python cad_recipes/bake_monolith_gantry_variants.py --only ID[,ID] [--out-dir DIR] [--mesh-mm MM]
    uv run python cad_recipes/bake_monolith_gantry_variants.py --match REGEX --skip-baked
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _gantry_kit_explicit import (  # noqa: E402
    BEARING,
    BODY,
    MACHINED_AL_RMS_ROUGHNESS_M,
    NUT,
    REPO_ROOT,
    SCREW,
    SKIP,
    SPACER,
    WASHER,
    PortDef,
    Station,
    _tess,
    bake,
)
from bake_toolheads_cal02 import _walk_named_solids  # noqa: E402

from printsim.cad_assets.explicit_assembly import JointInputs  # noqa: E402
from printsim.cad_assets.registry import ASSETS_ROOT  # noqa: E402
from printsim.fea.print_structure import PrintSettings  # noqa: E402

CAD_SOURCES = REPO_ROOT / "cad_sources"
MONOLITH = CAD_SOURCES / "monolith_gantry"
LDO = CAD_SOURCES / "ldo_monolith" / "repo"
MONOLITH_URL = "https://github.com/Monolith3D/Monolith_Gantry"
LDO_URL = "https://github.com/Monolith3D/LDO_Monolith_Gantry_Kits"
LICENSE = "CC BY-NC-SA 4.0"
CATEGORY = "gantry_brackets"
RECIPE = "cad_recipes/bake_monolith_gantry_variants.py"

FRAME_HALF_MM = 195.0  # 250 mm Trident: extrusion centrelines at +-195 mm
X_BEAM_Y_MM = 23.5  # X beam centreline in the XY-joint STEPs
EXT_HALF_MM = 10.0
TNUT_BOX_MARGIN_MM = 12.0  # an extrusion's rigid box runs this far beyond its outermost T-nut
X_BEAM_BOX_MM = 60.0

PRINTED_MATERIAL_ID = "abs_printed"
SHEET_MATERIAL_ID = "aluminum_5052_sheet"
LDO_MATERIAL_ID = "aluminum_6061_t6"
SLM_MATERIAL_ID = "slm_aluminum"
SLM_AS_BUILT_ROUGHNESS_M = 12.5e-6  # as bake_microwaved_bowden_explicit.py
MONOLITH_PRINT_SETTINGS = PrintSettings(
    walls=8, top_bottom_layers=8, infill_fraction=0.40, line_width_m=0.40e-3, layer_height_m=0.20e-3
)
PRINT_SETTINGS_SOURCE = (
    "Monolith Gantry FAQ 'What print settings should I use?': 8 walls, 8 top/bottom layers, 40 % infill; "
    "0.4 mm line width and 0.2 mm layers assumed (not stated)"
)
PRINTED_MESH_MM = 2.0
SHEET_MESH_MM = 3.2  # Tet10 largest edge: 3.2 -> 2.8 mm moved the sheet XY joint <= 1.5 % (translation), <= 2.1 % (rotation)
METAL_MESH_MM = 1.8
SHEET_MESH_PER_THICKNESS = True
SHEET_MESH_MAX_MM = 5.0
# Nodes kept per anchor on the Tet10 sheet stations (``build_explicit_assembly(max_anchor_nodes=)``).
# None: every node, as in every other tracked asset (a 24-node cap softened the sheet XY joint 4-9 %);
# meshing each plate at its own thickness is what keeps the 5 mm motor-mount plates under 12 GB.
MAX_ANCHOR_NODES = None

_LDO_PART = re.compile(r"^V[A-Z0-9]{2}-[A-Z]{3}")
SIDE_SIGN = {"left": +1.0, "right": -1.0}


# ---------------------------------------------------------------------------
# Variants from file names
# ---------------------------------------------------------------------------


@dataclass
class Variant:
    asset_id: str
    step: Path
    station: str  # xy | front | rear | z_joint
    material: str  # printed | sheet | ldo | hybrid | slm | ldo_hybrid | ldo_milled | ldo_slm
    side: str = ""  # left | right ("" for the Z joint)
    drive: str = ""  # 2wd | awd
    frame: str = ""  # v2 | vt
    belt_mm: int = 9
    layout: str = ""  # long | std
    protrusion: str = ""  # ft | np
    z_carriages: str = ""  # single | double
    source_url: str = ""
    source_root: Path = field(default=MONOLITH)

    @property
    def side_sign(self) -> float:
        return SIDE_SIGN.get(self.side, 1.0)

    def describe(self) -> dict:
        return {k: v for k, v in {
            "station": self.station, "material": self.material, "side": self.side, "drive": self.drive,
            "frame": self.frame, "belt_mm": self.belt_mm, "motor_layout": self.layout,
            "protrusion": self.protrusion, "z_carriages": self.z_carriages,
        }.items() if v not in ("", None)}


_MAT = {"Printed": "printed", "Sheet_metal": "sheet", "LDO": "ldo"}
_ZMAT = {"Printed": "printed", "Hybrid": "hybrid", "SLM": "slm", "LDO_Hybrid": "ldo_hybrid",
         "LDO_Milled": "ldo_milled", "LDO_SLM": "ldo_slm"}
_LAYOUT = {"0": "long", "1": "std"}


def _commit(root: Path) -> str:
    head = root / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref:"):
            ref_path = root / ".git" / ref.split(" ", 1)[1]
            if ref_path.exists():
                return ref_path.read_text().strip()
            packed = (root / ".git" / "packed-refs").read_text().splitlines()
            name = ref.split(" ", 1)[1]
            return next(line.split()[0] for line in packed if line.endswith(name))
        return ref
    except (OSError, StopIteration):
        return "main"


def parse_variant(step: Path, root: Path) -> Variant | None:
    folder, stem = step.parent.name, step.stem
    is_ldo = root == LDO
    url_base = LDO_URL if is_ldo else MONOLITH_URL
    url = f"{url_base}/blob/{_commit(root)}/{step.relative_to(root).as_posix()}"
    m = re.fullmatch(r"XY_(left|right)", folder)
    if m:
        side = m.group(1)
        mm = re.fullmatch(r"(Printed|Sheet_metal|LDO)_(2WD|AWD)_(6|9)mm", stem)
        if not mm:
            return None
        mat, drive, belt = _MAT[mm.group(1)], mm.group(2).lower(), int(mm.group(3))
        if mat == "ldo":
            # the LDO AWD and 2WD joints are the same three parts: baked as monolith_awd_xy_* (Onshape)
            # and monolith_2wd_xy_* (this file) by bake_monolith_awd/2wd_explicit.py
            return None
        return Variant(f"monolith_{mat}_{drive}_xy_{side}_{belt}mm", step, "xy", mat, side, drive, belt_mm=belt,
                       source_url=url, source_root=root)
    m = re.fullmatch(r"(Front|Rear)_(left|right)", folder)
    if m:
        kind, side = m.group(1).lower(), m.group(2)
        if kind == "front":
            mm = re.fullmatch(r"(Printed|Sheet_metal|LDO)_2WD_(V2|VT)_(6|9)mm", stem)
            if mm:
                mat, frame, belt = _MAT[mm.group(1)], mm.group(2).lower(), int(mm.group(3))
                if mat == "ldo" and frame == "vt":
                    return None  # baked as monolith_2wd_front_* by bake_monolith_2wd_explicit.py
                return Variant(f"monolith_{mat}_2wd_front_{side}_{frame}_{belt}mm", step, "front", mat, side, "2wd",
                               frame, belt, source_url=url, source_root=root)
            mm = re.fullmatch(r"(Printed|Sheet_metal|LDO)_AWD_(V2|VT)_(6|9)mm_([01])_(FT|NP)", stem)
            if not mm:
                return None
            mat, frame, belt = _MAT[mm.group(1)], mm.group(2).lower(), int(mm.group(3))
            layout, prot = _LAYOUT[mm.group(4)], mm.group(5).lower()
            if mat == "ldo" and frame == "vt" and prot == "ft":
                return None  # the same plates in the same place as monolith_awd_front_* (Onshape AWD 300)
            return Variant(f"monolith_{mat}_awd_front_{side}_{frame}_{belt}mm_{layout}_{prot}", step, "front", mat,
                           side, "awd", frame, belt, layout, prot, source_url=url, source_root=root)
        mm = re.fullmatch(r"(Printed|Sheet_metal|LDO)_(V2|VT)_(6|9)mm_([01])_(FT|NP)", stem)
        if not mm:
            return None
        mat, frame, belt = _MAT[mm.group(1)], mm.group(2).lower(), int(mm.group(3))
        layout, prot = _LAYOUT[mm.group(4)], mm.group(5).lower()
        if mat == "ldo" and frame == "vt" and prot == "ft":
            return None  # the same plates in the same place as monolith_awd_rear_* (Onshape AWD 300)
        return Variant(f"monolith_{mat}_rear_{side}_{frame}_{belt}mm_{layout}_{prot}", step, "rear", mat, side, "",
                       frame, belt, layout, prot, source_url=url, source_root=root)
    if folder == "Z_joint":
        mm = re.fullmatch(r"(Printed|Hybrid|SLM|LDO_Hybrid|LDO_Milled|LDO_SLM)_V2_(6|9)mm(?:_([AB]))?_([SD])_(FT|NP)",
                          stem)
        if not mm or mm.group(3) == "B":
            return None
        zmat, belt, sd, prot = _ZMAT[mm.group(1)], int(mm.group(2)), mm.group(4), mm.group(5).lower()
        if zmat == "ldo_milled" and belt == 9 and sd == "S" and prot == "ft":
            return None  # baked as monolith_v24_z_joint by bake_monolith_awd_explicit.py
        return Variant(f"monolith_{zmat}_z_joint_{belt}mm_{sd.lower()}_{prot}", step, "z_joint", zmat, frame="v2",
                       belt_mm=belt, protrusion=prot, z_carriages="single" if sd == "S" else "double",
                       source_url=url, source_root=root)
    return None


def all_variants() -> list[Variant]:
    out: list[Variant] = []
    for root in (MONOLITH, LDO):
        cad = root / "CAD"
        if not cad.is_dir():
            continue
        for step in sorted(cad.glob("*/*.step")):
            v = parse_variant(step, root)
            if v is not None:
                out.append(v)
    seen: dict[str, Path] = {}
    for v in out:
        if v.asset_id in seen:
            raise RuntimeError(f"{v.asset_id}: from both {seen[v.asset_id]} and {v.step}")
        seen[v.asset_id] = v.step
    return out


# ---------------------------------------------------------------------------
# Geometry read from the CAD (asset frame, mm)
# ---------------------------------------------------------------------------


def shift_for(v: Variant) -> tuple[float, float, float]:
    s = v.side_sign
    if v.station == "xy":
        return (FRAME_HALF_MM * s, -X_BEAM_Y_MM, 0.0)
    if v.station == "front":
        return (FRAME_HALF_MM * s, FRAME_HALF_MM, 0.0)
    if v.station == "rear":
        return (FRAME_HALF_MM * s, -FRAME_HALF_MM, 0.0)
    return (-FRAME_HALF_MM, FRAME_HALF_MM, 0.0)  # Z joint: front-right column in the STEP


def _leaf(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def _verts(solid, shift: np.ndarray, deflection: float = 0.3) -> np.ndarray:
    v = np.asarray(_tess(solid, deflection).vertices, dtype=float)
    return v + shift[None, :] if len(v) else v


def _bbox(v: np.ndarray) -> tuple[tuple[float, float], ...]:
    lo, hi = v.min(axis=0), v.max(axis=0)
    return tuple((float(lo[i]), float(hi[i])) for i in range(3))


def _is_tnut(leaf: str) -> bool:
    lo = leaf.lower()
    return "t-nut" in lo or "t_nut" in lo


def _is_printed_leaf(leaf: str) -> bool:
    lo = leaf.lower()
    return (lo.startswith("printed_") or lo.startswith("hybrid_v2_z_joint") or "np_spacer" in lo
            or "spacer_ft" in lo or lo.startswith("ldo_9mm_vt_np_spacer") or lo.startswith("ldo_v2_ft_spacer"))


def _is_hybrid_insert(leaf: str) -> bool:
    """The metal tube a hybrid Z joint's M5 screw clamps to the gantry, inside the printed shell's bore.

    The screw clamps the tube, not the shell; the shell is located on the tube. So the tube is a meshed
    body (bonded to the shell around the bore, ``find_bonded_patches``), not a spacer between two bodies.
    Named "M5xD8x25_spacer" (9 mm), "M5xD8x30_spacer" (6 mm), "M5x30mm_spacer__8mm_OD" (LDO): an 8 mm M5
    tube 20 mm or longer (shorter M5 spacers are idler-stack or tensioner spacers).
    """
    lo = leaf.lower()
    m = re.match(r"^m5x(?:d8x(\d+)|(\d+)mm)_spacer", lo)
    if not m:
        return False
    if m.group(2) and "8mm_od" not in lo:
        return False
    return float(m.group(1) or m.group(2)) >= 20.0


def _left_out(leaf: str) -> bool:
    """Parts that are not the station's structure (idler stacks, belt clamps, endstops)."""
    lo = leaf.lower()
    return (lo == "printed_spacer" or "belt_clamp" in lo or "belt_clip" in lo or "endstop" in lo
            or "pulley" in lo or "shim" in lo or "spring" in lo or "collar" in lo or "toothed" in lo
            or "set_screw" in lo or "cable" in lo)


def classify(leaf: str) -> str | None:
    lo = leaf.lower()
    if _is_tnut(leaf) or _left_out(leaf):
        return SKIP
    if lo.startswith(("printed_", "sheet_metal_", "slm_v2_z_joint", "hybrid_v2_z_joint")) or _is_printed_leaf(leaf):
        return BODY
    if _LDO_PART.match(leaf):
        return BODY
    if _is_hybrid_insert(leaf):
        return BODY
    if "washer" in lo:
        return WASHER
    if ("spacer" in lo or "standoff" in lo) and re.search(r"(^|_)m\d", lo):
        # "M3xD6x30_spacer", "M3x30mm_standoff", "Custom_M3x30_standoff", "M5x7_spacer__8mm_OD": length last
        m = re.search(r"(?:^|_)m\d+(?:\.\d+)?x(?:d\d+(?:\.\d+)?x)?(\d+(?:\.\d+)?)", lo)
        if m and float(m.group(1)) < 8.0:
            return SKIP  # a short spacer in an idler stack, on a pin rather than a clamping screw
        return SPACER
    if "bearing" in lo or "695" in lo:
        return BEARING
    if "threaded_insert" in lo:
        return SKIP  # the screw's thread engagement in the printed part is the contact model's
    if any(k in lo for k in ("shcs", "bhcs", "fhcs", "screw", "bolt")):
        return SCREW
    if "hex_nut" in lo or lo.endswith("_nut") or lo == "nut":
        return NUT
    return SKIP


def extrusion_boxes_from_tnuts(pairs, shift: np.ndarray, exclude_x_beam: bool = False):
    """2020 sections the CAD bolts into: one per slot line its T-nuts sit on (axis-aligned, Z = 0)."""
    lines: dict[tuple[str, float], list[np.ndarray]] = {}
    for path, solid in pairs:
        if not _is_tnut(_leaf(path)):
            continue
        v = _verts(solid, shift)
        if not len(v):
            continue
        c = 0.5 * (v.min(axis=0) + v.max(axis=0))
        if abs(float(c[2])) < 3.0:
            # a side-slot T-nut (centre at the belt plane, z ~ 0): the M4 one that holds a belt clamp.
            # The mounts clamp the frame through the top and bottom slots (centres at |z| ~ 6.45 mm);
            # counting a side slot drew a second, phantom 2020 box 6.45 mm off the real one.
            continue
        ext = np.ptp(v, axis=0)
        axis = "y" if ext[1] >= ext[0] else "x"  # a T-nut is longest along its slot
        cross = float(c[0] if axis == "y" else c[1])
        key = (axis, round(cross))
        if exclude_x_beam and axis == "x" and abs(cross) < 6.0:
            continue
        lines.setdefault(key, []).append(c)
    boxes = []
    for (axis, _), cs in sorted(lines.items()):
        cs = np.array(cs)
        if axis == "y":
            xc = float(np.median(cs[:, 0]))
            ys = (float(cs[:, 1].min()) - TNUT_BOX_MARGIN_MM, float(cs[:, 1].max()) + TNUT_BOX_MARGIN_MM)
            boxes.append(((xc - EXT_HALF_MM, xc + EXT_HALF_MM), ys, (-EXT_HALF_MM, EXT_HALF_MM)))
        else:
            yc = float(np.median(cs[:, 1]))
            xs = (float(cs[:, 0].min()) - TNUT_BOX_MARGIN_MM, float(cs[:, 0].max()) + TNUT_BOX_MARGIN_MM)
            boxes.append((xs, (yc - EXT_HALF_MM, yc + EXT_HALF_MM), (-EXT_HALF_MM, EXT_HALF_MM)))
    return boxes, sorted(lines)


def _clip_off_bodies(box, body_verts: np.ndarray, axis: int, toward_positive: bool):
    """Shorten an extrusion box along ``axis`` so no body vertex is inside it (a body butts on its end)."""
    lo = np.array([b[0] for b in box])
    hi = np.array([b[1] for b in box])
    inside = np.all((body_verts > lo + 0.3) & (body_verts < hi - 0.3), axis=1)
    if not inside.any():
        return box
    vals = body_verts[inside, axis]
    b = [list(x) for x in box]
    if toward_positive:
        b[axis][0] = float(vals.max())
    else:
        b[axis][1] = float(vals.min())
    if b[axis][1] - b[axis][0] < 5.0:
        raise RuntimeError(f"extrusion box {box} is filled by bodies")
    return tuple(tuple(x) for x in b)



# ---------------------------------------------------------------------------
# Tab-and-slot faces
# ---------------------------------------------------------------------------

TAB_SAMPLE_MM = 0.4  # surface sampling pitch for finding touching faces
TAB_TOUCH_MM = 0.15  # a sample this close to the other body's surface touches it
TAB_MIN_POINTS = 12


def _thin_axis(mesh) -> np.ndarray:
    ext = np.ptp(np.asarray(mesh.vertices), axis=0)
    e = np.zeros(3)
    e[int(np.argmin(ext))] = 1.0
    return e


def _samples(mesh, pitch_mm: float, seed: int):
    import trimesh

    n = int(min(400000, max(2000, float(mesh.area) / pitch_mm**2)))
    pts, fid = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts, dtype=float), np.asarray(mesh.face_normals[fid], dtype=float)


def _bond_candidate(name: str) -> bool:
    """Bodies whose touching faces are joints the screws do not make: a sheet-metal plate (its tabs sit
    in slots) or a hybrid Z joint's metal tube (the printed shell is located on it).

    Printed and machined bodies are joined at their screws only, as every other explicit asset: a
    tie on their other touching faces (a block resting in a pocket, a housing against a wall) is
    contact the method leaves out (``docs/CAD_AND_FEA_PITFALLS.md`` §1I), and on mirrored left/right
    stations the sampled faces came out uneven (12 vs 14 ties, up to 11 % apart; §1M item 5).
    """
    base = name.lower()
    return base.startswith("sheet_metal_") or _is_hybrid_insert(name)


def find_bonded_patches(bodies) -> list:
    """Faces two bodies touch on that are not a stacked (clamped) face: tab walls, tab ends, edges.

    Only pairs with a sheet-metal plate or a hybrid tube in them (``_bond_candidate``). A sample of
    body A's surface touches body B where it is within ``TAB_TOUCH_MM`` of B's surface. It is a
    stacked face, which the screws already join as a clamped contact, when B's surface normal there
    runs along the thin direction of both plates. Every other touching sample belongs to a tab or
    edge face; those are grouped by normal direction and by distance into patches.
    """
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    from printsim.cad_assets.explicit_assembly import BondedPatch

    out = []
    meshes = {b.name: b.mesh_mm for b in bodies}
    names = list(meshes)
    if not any(_bond_candidate(n) for n in names):
        return out
    dense = {n: _samples(meshes[n], TAB_SAMPLE_MM * 0.5, 11) for n in names}
    trees = {n: cKDTree(dense[n][0]) for n in names}
    for i, na in enumerate(names):
        for nb in names[i + 1:]:
            if not (_bond_candidate(na) or _bond_candidate(nb)):
                continue
            ma, mb = meshes[na], meshes[nb]
            lo = np.maximum(ma.bounds[0], mb.bounds[0]) - 0.5
            hi = np.minimum(ma.bounds[1], mb.bounds[1]) + 0.5
            if np.any(lo > hi):
                continue
            pa, _ = _samples(ma, TAB_SAMPLE_MM, 7)
            d, idx = trees[nb].query(pa)
            near = d <= TAB_TOUCH_MM
            if near.sum() < TAB_MIN_POINTS:
                continue
            pts, nrm = pa[near], dense[nb][1][idx[near]]
            ta, tb = _thin_axis(ma), _thin_axis(mb)
            stacked = (np.abs(nrm @ ta) > 0.9) & (np.abs(nrm @ tb) > 0.9)
            pts, nrm = pts[~stacked], nrm[~stacked]
            if len(pts) < TAB_MIN_POINTS:
                continue
            # group: same face direction (within ~25 deg) and within 1.5 mm of each other
            pairs = cKDTree(pts).query_pairs(1.5 * TAB_SAMPLE_MM * 2.0, output_type="ndarray")
            if len(pairs):
                same = np.einsum("ij,ij->i", nrm[pairs[:, 0]], nrm[pairs[:, 1]]) > 0.9
                pairs = pairs[same]
            from scipy.sparse import coo_matrix

            g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])) if len(pairs) else ([], ([], [])),
                           shape=(len(pts), len(pts)))
            n_comp, lab = connected_components(g, directed=False)
            for k in range(n_comp):
                sel = lab == k
                if sel.sum() < TAB_MIN_POINTS:
                    continue
                c = pts[sel].mean(axis=0)
                nv = nrm[sel].mean(axis=0)
                nv = nv / max(float(np.linalg.norm(nv)), 1e-9)
                dv = pts[sel] - c
                radial = np.linalg.norm(dv - np.outer(dv @ nv, nv), axis=1)
                out.append(BondedPatch(
                    name=f"{na[:20]}|{nb[:20]}@{np.round(c, 0).astype(int).tolist()}",
                    body_a=na, body_b=nb, centre_mm=tuple(float(x) for x in c),
                    normal=tuple(float(x) for x in nv), radius_mm=float(radial.max()) + 0.6,
                ))
    return out

# ---------------------------------------------------------------------------
# Stations
# ---------------------------------------------------------------------------


@dataclass
class Built:
    station: Station
    element: str
    mesh_mm: float
    reference_material_id: str
    materials: set[str]
    print_orientation: dict
    port0_mm: tuple[float, float, float]
    port1_mm: tuple[float, float, float]
    notes: list[str]
    added_screws: list = field(default_factory=list)


def _body_material(v: Variant, leaf: str) -> str:
    lo = leaf.lower()
    if _is_printed_leaf(leaf):
        return PRINTED_MATERIAL_ID
    if lo.startswith("sheet_metal_"):
        return SHEET_MATERIAL_ID
    if lo.startswith("slm_"):
        return SLM_MATERIAL_ID
    if _LDO_PART.match(leaf):
        return SLM_MATERIAL_ID if v.material == "ldo_slm" else LDO_MATERIAL_ID
    if _is_hybrid_insert(leaf):
        return LDO_MATERIAL_ID  # aluminium standoff tube (the BOM does not name the alloy; 6061 assumed)
    raise RuntimeError(f"{v.asset_id}: no material for body {leaf!r}")


def _stl_index() -> dict[str, Path]:
    idx: dict[str, Path] = {}
    for root in (MONOLITH / "STLs", LDO / "STLs"):
        if root.is_dir():
            for p in root.rglob("*.stl"):
                idx.setdefault(p.stem.lower(), p)
    return idx


def make_body_spec(v: Variant, orient: dict, materials: set[str], notes: list[str]):
    from voron_gantry_explicit_common import build_dir_from_stl

    stls = _stl_index()

    def spec(leaf: str, mesh) -> dict | None:
        mat = _body_material(v, leaf)
        materials.add(mat)
        if mat == PRINTED_MATERIAL_ID:
            stl = stls.get(leaf.lower())
            if stl is None:
                d, stats = (0.0, 0.0, 1.0), {"stl": None, "build_dir_source": "no STL published; flat on Z assumed"}
                notes.append(f"{leaf}: no STL, build direction +Z assumed")
            else:
                d, stats = build_dir_from_stl(mesh, stl)
                stats["stl"] = stl.relative_to(CAD_SOURCES).as_posix()
                # a near-round part (the double-shear housing) registers with an in-plane twist that
                # leaves its build direction unchanged; a wrong part or face would be far worse
                if stats["registration_mean_mm"] > 0.6 or stats["registration_p95_mm"] > 2.0:
                    raise RuntimeError(f"{v.asset_id}: {leaf} does not register onto {stl.name} "
                                       f"(mean {stats['registration_mean_mm']} mm, p95 {stats['registration_p95_mm']} mm)")
            stats["build_dir"] = [round(x, 4) for x in d]
            key = leaf
            n = 2
            while key in orient:
                key = f"{leaf}_{n}"
                n += 1
            orient[key] = stats
            return {"material_id": mat, "build_dir": d, "settings": MONOLITH_PRINT_SETTINGS,
                    "surface_roughness_m": None}
        rough = SLM_AS_BUILT_ROUGHNESS_M if mat == SLM_MATERIAL_ID else MACHINED_AL_RMS_ROUGHNESS_M
        out = {"material_id": mat, "surface_roughness_m": rough}
        if _is_hybrid_insert(leaf):
            out["mesh_size_mm"] = 1.0  # 8 / 5 mm tube: a 1.5 mm wall the station's 2 mm voxels lose a third of
        if mat == SHEET_MATERIAL_ID and SHEET_MESH_PER_THICKNESS:
            # a plate meshed at about its own thickness: one quadratic element through it, which
            # docs/CAD_AND_FEA_PITFALLS.md §1L shows is within 6 % of the closed form in bending
            t = float(np.ptp(np.asarray(mesh.vertices), axis=0).min())
            out["mesh_size_mm"] = float(np.clip(t, SHEET_MESH_MM, SHEET_MESH_MAX_MM))
        return out

    return spec


def _rename(pairs, match, new_name: str):
    """Give the solids ``match(path, solid)`` picks a path the port selectors can find."""
    return [(f"{path.rsplit('/', 1)[0]}/{new_name}" if match(path, s) else path, s) for path, s in pairs]



# On a V2 (flying) gantry the front corners carry the Z joints, and the screws that hold a front mount
# to the frame Y extrusion pass through the Z joint first: the Z-joint STEPs draw them (LDO hybrid:
# M5x40 LP SHCS from above, M5x10 LP SHCS from below, on the plate's slotted holes), the sheet-metal and
# LDO front-mount STEPs draw only the four T-nuts. The user chose (2026-11-30) to add them to the mount
# station as the same maker's Trident front STEP draws its own frame screws, head on the mount plate:
# the clamp on the mount is the same, the Z joint above it is its own station. 4.2 mm from the T-nut's
# -Y end, which in the V2 files is the centre of the plate's slotted hole; each added screw must lie in
# a plate hole or the bake stops.
ADDED_SCREWS = {
    # LDO Trident front (VT9-FLA/FLB): M5x10 LP SHCS, under-head on the 3.5 mm counterbore floor
    "ldo": {"name": "M5x10_LP_SHCS_added_frame_screw", "head_r": 4.25, "shank_r": 2.5, "under_head_abs_z": 15.0,
            "head_top_abs_z": 18.5, "tip_abs_z": 5.0, "washer": None},
    # sheet Trident front: M5x16 BHCS on an M5 washer (10 mm OD, 1 mm) on the plate (9 mm stack; shorter on 6 mm)
    "sheet": {"name": "M5_BHCS_added_frame_screw", "head_r": 4.75, "shank_r": 2.5, "under_head_abs_z": 21.0,
              "head_top_abs_z": 23.75, "tip_abs_z": 5.0, "washer": {"r_out": 5.0, "r_in": 2.65, "z": (20.0, 21.0)}},
}
HOLE_FROM_TNUT_END_MM = 4.2


def _plate_hole_spans(pairs, shift):
    """(x, y_lo, y_hi) of each vertical M5 clearance hole or slot (r 2.4-2.95 mm) in the bodies over the Y extrusion."""
    import build123d as b3d

    ends: dict[tuple[float, int], list[float]] = {}
    for path, sol in pairs:
        if classify(_leaf(path)) != BODY:
            continue
        for f in sol.faces():
            if f.geom_type != b3d.GeomType.CYLINDER:
                continue
            try:
                r = float(f.radius)
            except Exception:
                continue
            bb = f.bounding_box()
            if not (2.4 < r < 2.95) or (bb.max.X - bb.min.X) > 2 * r + 0.2:
                continue
            cx, cy = 0.5 * (bb.min.X + bb.max.X) + shift[0], 0.5 * (bb.min.Y + bb.max.Y) + shift[1]
            if abs(cx) > 8.0:
                continue
            zs = int(np.sign(0.5 * (bb.min.Z + bb.max.Z)))
            ends.setdefault((round(cx, 1), zs), []).append(cy)
    spans = []
    for (cx, zs), ys in ends.items():
        ys = sorted(ys)
        i = 0
        while i < len(ys):
            lo = hi = ys[i]
            while i + 1 < len(ys) and ys[i + 1] - hi < 4.0:  # the two round ends of one slot
                i += 1
                hi = ys[i]
            spans.append((cx, zs, lo - 0.3, hi + 0.3))
            i += 1
    return spans


def add_missing_frame_screws(v: Variant, pairs, notes: list[str]) -> list[dict]:
    """Screws on the Y-extrusion T-nuts of a sheet-metal or LDO V2 front mount (see ``ADDED_SCREWS``)."""
    import build123d as b3d

    if not (v.material in ADDED_SCREWS and v.station == "front" and v.frame == "v2"):
        return []
    shift = np.asarray(shift_for(v), dtype=float)
    if any(_leaf(p).lower().startswith("m5x") and classify(_leaf(p)) == SCREW for p, _ in pairs):
        return []  # the CAD has its frame screws
    spans = _plate_hole_spans(pairs, shift)
    # dense surface samples of the bodies (mesh vertices sit only on edges, not on a plate's flat face)
    import trimesh

    samples = []
    for pth, sol in pairs:
        if classify(_leaf(pth)) != BODY:
            continue
        m = _tess(sol, 0.1)
        pts, _ = trimesh.sample.sample_surface(m, int(min(400000, max(5000, 25.0 * float(m.area)))), seed=5)
        samples.append(np.asarray(pts, dtype=float) + shift[None, :])
    body_v = np.vstack(samples)
    added = []
    a = ADDED_SCREWS[v.material]
    for path, sol in list(pairs):
        leaf = _leaf(path)
        if not (_is_tnut(leaf) and leaf.lower().startswith("m5")):
            continue
        tv = _verts(sol, shift)
        lo, hi = tv.min(axis=0), tv.max(axis=0)
        if (hi[1] - lo[1]) < (hi[0] - lo[0]) or abs(0.5 * (lo[0] + hi[0])) > 3.0:
            continue  # not in the Y extrusion's top or bottom slot
        x, y = 0.5 * (lo[0] + hi[0]), lo[1] + HOLE_FROM_TNUT_END_MM
        zs = 1.0 if 0.5 * (lo[2] + hi[2]) > 0 else -1.0
        if not any(abs(cx - x) < 1.0 and int(z) == int(zs) and y0 <= y <= y1 for cx, z, y0, y1 in spans):
            raise RuntimeError(f"{v.asset_id}: a screw added on the T-nut at y={y:.2f} falls in no plate hole")
        # the head seats on the outermost body face under its bearing annulus (a plate's top, or the
        # floor of its counterbore), on the washer when the template has one
        d = body_v[:, :2] - np.array([x, y])[None, :]
        rr = np.hypot(d[:, 0], d[:, 1])
        ring = (rr > a["shank_r"] + 0.4) & (rr < a["head_r"] - 0.2) & (body_v[:, 2] * zs > 0)
        if not ring.any():
            raise RuntimeError(f"{v.asset_id}: no plate face under the screw head added at y={y:.2f}")
        z_face = float(np.max(body_v[ring, 2] * zs))
        washer_t = (a["washer"]["z"][1] - a["washer"]["z"][0]) if a["washer"] else 0.0
        under_head_abs = z_face + washer_t
        z_tip, z_uh = zs * a["tip_abs_z"], zs * under_head_abs
        z_top = zs * (under_head_abs + (a["head_top_abs_z"] - a["under_head_abs_z"]))
        shank = b3d.Pos(x - shift[0], y - shift[1], 0.5 * (z_tip + z_uh) - shift[2]) * b3d.Cylinder(
            a["shank_r"], abs(z_uh - z_tip))
        head = b3d.Pos(x - shift[0], y - shift[1], 0.5 * (z_uh + z_top) - shift[2]) * b3d.Cylinder(
            a["head_r"], abs(z_top - z_uh))
        solid = shank.fuse(head)
        pairs.append((f"{path.rsplit('/', 1)[0]}/{a['name']}", solid))
        if a["washer"]:
            w = a["washer"]
            z0, z1 = zs * z_face, zs * (z_face + washer_t)
            ring = b3d.Pos(x - shift[0], y - shift[1], 0.5 * (z0 + z1) - shift[2]) * (
                b3d.Cylinder(w["r_out"], abs(z1 - z0)) - b3d.Cylinder(w["r_in"], abs(z1 - z0)))
            pairs.append((f"{path.rsplit('/', 1)[0]}/M5_washer_added_frame_screw", ring))
        added.append({"name": a["name"], "x_mm": round(float(x), 2), "y_mm": round(float(y), 2),
                      "under_head_z_mm": z_uh, "tip_z_mm": z_tip})
    if added:
        notes.append(f"{len(added)} {a['name'].split('_added')[0]} added on the frame T-nuts (the Z-joint STEP draws "
                     "these screws, the front-mount STEP only the T-nuts)")
    return added


def build_station(v: Variant, pairs) -> Built:
    shift = np.asarray(shift_for(v), dtype=float)
    s = v.side_sign
    notes: list[str] = []
    added_screws = add_missing_frame_screws(v, pairs, notes)
    orient: dict = {}
    materials: set[str] = set()
    body_verts = [
        _verts(sol, shift, 0.3) for path, sol in pairs if classify(_leaf(path)) == BODY
    ]
    body_v = np.vstack([b for b in body_verts if len(b)]) if body_verts else np.zeros((0, 3))

    def to_asset(x):
        return np.asarray(x, dtype=float) + shift[None, :]

    if v.station == "xy":
        mgn = [_verts(sol, shift) for path, sol in pairs if "mgn9h" in path.lower()]
        mv = np.vstack(mgn)
        c = 0.5 * (mv.min(axis=0) + mv.max(axis=0))
        port0_mm = (round(float(c[0]), 2), round(float(c[1]), 2), 0.0)
        tn = [0.5 * (_verts(sol, shift).min(axis=0) + _verts(sol, shift).max(axis=0))
              for path, sol in pairs if _is_tnut(_leaf(path))]
        tn = np.array([t for t in tn if abs(t[1]) < 6.0])
        if not len(tn):
            raise RuntimeError(f"{v.asset_id}: no X-beam T-nuts")
        x_in = float(tn[:, 0].min()) if s > 0 else float(tn[:, 0].max())
        beam = ((x_in - 25.0, x_in + X_BEAM_BOX_MM) if s > 0 else (x_in - X_BEAM_BOX_MM, x_in + 25.0),
                (-EXT_HALF_MM, EXT_HALF_MM), (-EXT_HALF_MM, EXT_HALF_MM))
        beam = _clip_off_bodies(beam, body_v, 0, toward_positive=s > 0)
        notes.append(f"X beam butts on the joint at x = {beam[0][0] if s > 0 else beam[0][1]:.2f} mm")
        port1_mm = (45.0 * s, 0.0, 0.0)
        p0 = PortDef(port0_mm, from_solids=("MGN9H",), label="MGN9H Y-rail carriage (steel)", mate_rigid_adequate=True)
        p1 = PortDef(port1_mm, boxes_mm=[beam], label="X beam (2020 extrusion end)", tslot=True)
    elif v.station in ("front", "rear"):
        boxes, lines = extrusion_boxes_from_tnuts(pairs, shift)
        if not boxes:
            raise RuntimeError(f"{v.asset_id}: no frame T-nuts")
        notes.append("frame extrusions from T-nut slot lines: " + ", ".join(f"{a}@{c:+.0f}" for a, c in lines))
        port0_mm = (0.0, 0.0, 0.0)
        p0 = PortDef(port0_mm, boxes_mm=boxes, tslot=True,
                     label="frame extrusions the mount bolts into (" + ", ".join(
                         ("Y" if a == "y" else ("front X" if c < 0 else "rear X")) + " 2020" for a, c in lines) + ")")
        stepper = [(path, sol) for path, sol in pairs if "stepper_shaft" in path.lower()]
        if stepper:
            sv = _verts(stepper[0][1], shift)
            cx, cy = 0.5 * (sv[:, 0].min() + sv[:, 0].max()), 0.5 * (sv[:, 1].min() + sv[:, 1].max())
            port1_mm = (round(float(cx), 2), round(float(cy), 2), 0.0)
            # a bearing-retainer screw whose tip stops 0.3 mm short of the stator is not a motor
            # screw: the motor screws (M3x45 into the can) engage several mm (asset review 2026-11-30)
            p1 = PortDef(port1_mm, from_solids=("Stepper", "NEMA17"), shaft_axis=(0.0, 0.0, 1.0),
                         mate_rigid_adequate=True, min_thread_engagement_mm=MOTOR_THREAD_ENGAGEMENT_MM,
                         label="NEMA17 can + shaft (rigid; shaft bending and bearings are in the drive-train model)")
        else:
            # motorless 2WD front mount: the pin the toothed idler turns on
            hub = [_verts(sol, shift) for path, sol in pairs if "pulley" in path.lower()]
            if not hub:
                raise RuntimeError(f"{v.asset_id}: neither a stepper nor an idler pulley")
            hv = np.vstack(hub)
            hc = 0.5 * (hv.min(axis=0) + hv.max(axis=0))

            def is_idler_pin(path, sol):
                lo = _leaf(path).lower()
                if not ("pin" in lo or "standoff" in lo):
                    return False
                pv = _verts(sol, shift)
                pc = 0.5 * (pv.min(axis=0) + pv.max(axis=0))
                return float(np.hypot(pc[0] - hc[0], pc[1] - hc[1])) < 1.0

            pairs[:] = _rename(pairs, is_idler_pin, "IDLER_PORT_PIN")
            if not any(_leaf(p) == "IDLER_PORT_PIN" for p, _ in pairs):
                raise RuntimeError(f"{v.asset_id}: no pin under the idler at {hc[:2]}")
            port1_mm = (round(float(hc[0]), 2), round(float(hc[1]), 2), 0.0)
            p1 = PortDef(port1_mm, from_solids=("IDLER_PORT_PIN",), shaft_axis=(0.0, 0.0, 1.0),
                         seats_hold_axial_and_spin=True, mate_rigid_adequate=True,
                         label="toothed idler pin in its F695 seats (rigid; pin bending and bearings are in the "
                               "drive-train model)")
    else:  # Z joint
        mgn = [_verts(sol, shift) for path, sol in pairs if "mgn9h" in path.lower()]
        mv = np.vstack(mgn)
        face_y = float(mv[:, 1].min())  # carriage bolt face (the joint side; the column is at y < face)
        joint = [_verts(sol, shift) for path, sol in pairs
                 if classify(_leaf(path)) == BODY]
        jv = np.vstack(joint)
        upper = [j for j in joint if j[:, 2].mean() > 0]
        lower = [j for j in joint if j[:, 2].mean() < 0]
        z_top = min(float(j[:, 2].min()) for j in upper) if upper else 20.0
        z_bot = max(float(j[:, 2].max()) for j in lower) if lower else -20.0
        xs = (float(jv[:, 0].min()), float(jv[:, 0].max()))
        y_lo = float(mv[:, 1].max())
        ys = (y_lo + 0.5, float(jv[:, 1].max()))
        corner = (xs, ys, (z_bot, z_top))
        zc = 0.5 * (mv[:, 2].min() + mv[:, 2].max())
        port0_mm = (0.0, round(float(mv[:, 1].max()), 2), round(float(zc), 2))
        port1_mm = (0.0, round(0.5 * (ys[0] + ys[1]), 2), round(z_top, 2))
        notes.append(f"gantry corner under the joint: z {z_bot:.1f}..{z_top:.1f} mm; carriage face y {face_y:.1f}")
        p0 = PortDef(port0_mm, from_solids=("MGN9H",),
                     label=f"MGN9H Z-rail carriage{'s' if v.z_carriages == 'double' else ''} (steel)",
                     mate_rigid_adequate=True)
        p1 = PortDef(port1_mm, boxes_mm=[corner], label="gantry corner under the joint (rigid)")

    has_sheet = any(_leaf(p).lower().startswith("sheet_metal_") for p, _ in pairs)
    element = "tet10" if has_sheet else "tet4"
    if v.material in ("printed", "hybrid"):
        mesh_mm = PRINTED_MESH_MM
    elif has_sheet:
        mesh_mm = SHEET_MESH_MM
    else:
        mesh_mm = METAL_MESH_MM
    st = Station(
        asset_id=v.asset_id,
        step=v.step,
        to_asset=to_asset,
        is_body=lambda leaf: classify(leaf) == BODY,
        port0=p0,
        port1=p1,
        material_id=LDO_MATERIAL_ID,
        mesh_mm=mesh_mm,
        solids=lambda: pairs,
        classify=classify,
        through_bolt_nuts=True,
        tnut_source_if_not_in_cad="M5 drop-in T-nut, 13 mm (none drawn)",
        element=element,
        notes="; ".join(notes),
        max_anchor_nodes=MAX_ANCHOR_NODES if element == "tet10" else None,
    )
    st.body_spec = make_body_spec(v, orient, materials, notes)
    st.bonded_patches = find_bonded_patches
    ref = {"printed": PRINTED_MATERIAL_ID, "hybrid": PRINTED_MATERIAL_ID, "sheet": SHEET_MATERIAL_ID,
           "slm": SLM_MATERIAL_ID, "ldo_slm": SLM_MATERIAL_ID}.get(v.material, LDO_MATERIAL_ID)
    return Built(st, element, mesh_mm, ref, materials, orient, port0_mm, port1_mm, notes, added_screws)


# ---------------------------------------------------------------------------
# Visual and manifest
# ---------------------------------------------------------------------------

# 12k triangles a station (the user's choice, 2026-11-30): 177 stations at the LDO stations' 24k came to
# 171 MB of visual meshes against a 63 MB repository. Only the drawn mesh; the FE model is the CAD's.
VISUAL_MAX_TRIANGLES = 12000

COLORS = {
    "printed": ("#22262e", 0.0, 0.7),
    "sheet": ("#c9d1dc", 0.85, 0.35),
    "ldo": ("#2d3440", 0.85, 0.4),
    "slm": ("#a9b2bf", 0.8, 0.55),
    "steel": ("#9ca8b8", 0.9, 0.3),
    "motor": ("#1b202a", 0.6, 0.5),
    "pulley": ("#cfd7e2", 0.9, 0.3),
}


def _visual_style(leaf: str) -> tuple[str, float, float]:
    lo = leaf.lower()
    if _is_printed_leaf(leaf) or "belt_clamp" in lo:
        return COLORS["printed"]
    if lo.startswith("sheet_metal_"):
        return COLORS["sheet"]
    if lo.startswith("slm_"):
        return COLORS["slm"]
    if _LDO_PART.match(leaf):
        return COLORS["ldo"]
    if "stator" in lo or "stepper" in lo:
        return COLORS["motor"]
    if "pulley" in lo or "toothed" in lo or "flange" in lo:
        return COLORS["pulley"]
    return COLORS["steel"]


def write_visual(v: Variant, pairs, out_glb: Path) -> tuple[int, int]:
    from printsim.cad_assets.baker import VisualPart, build_visual_glb

    shift = np.asarray(shift_for(v), dtype=float)
    parts = []
    for path, sol in pairs:
        leaf = _leaf(path)
        lo = path.lower()
        if _is_tnut(leaf) or "mgn9h" in lo or "mgn12h" in lo:
            continue
        tm = _tess(sol, 0.25)
        if len(tm.faces) == 0:
            continue
        tm = tm.copy()
        tm.vertices = np.asarray(tm.vertices, dtype=float) + shift[None, :]
        col, met, rough = _visual_style(leaf)
        parts.append(VisualPart(tm, leaf[:28], col, metallic=met, roughness=rough))
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    return build_visual_glb(parts, out_glb, max_total_triangles=VISUAL_MAX_TRIANGLES)


def _title(v: Variant) -> str:
    mat = {"printed": "Printed", "sheet": "Sheet-Metal", "ldo": "LDO CNC 6061", "hybrid": "Hybrid",
           "slm": "SLM", "ldo_hybrid": "LDO Hybrid", "ldo_milled": "LDO Milled", "ldo_slm": "LDO SLM"}[v.material]
    belt = f"{v.belt_mm}mm"
    if v.station == "xy":
        return f"Monolith {mat} XY-Joint {v.side.title()} ({v.drive.upper()} {belt})"
    if v.station == "front":
        what = "Motor Mount" if v.drive == "awd" else "Motorless Mount"
        extra = f" {v.layout}-shaft {v.protrusion.upper()}" if v.drive == "awd" else ""
        return f"Monolith {mat} Front-{v.side.title()} {what} ({v.frame.upper()} {v.drive.upper()} {belt}{extra})"
    if v.station == "rear":
        return (f"Monolith {mat} Rear-{v.side.title()} Motor Mount ({v.frame.upper()} {belt} {v.layout}-shaft "
                f"{v.protrusion.upper()})")
    return f"Monolith {mat} V2 Z-Joint ({belt} {v.z_carriages} {v.protrusion.upper()})"


def base_manifest(v: Variant, b: Built, vis: tuple[int, int]) -> dict:
    from printsim.schema.materials import get_material

    ref = get_material(b.reference_material_id)
    multi = len(b.materials) > 1
    digest = hashlib.sha256(v.step.read_bytes()).hexdigest()
    return {
        "schema_version": 1,
        "category": CATEGORY,
        "asset_id": v.asset_id,
        "name": _title(v),
        "source_cad": v.step.name,
        "source_url": v.source_url,
        "source_license": LICENSE,
        "reference_material_id": b.reference_material_id,
        "reference_youngs_modulus_pa": float(ref.youngs_modulus_pa),
        "reference_density_kg_m3": float(ref.density_kg_m3),
        "is_multi_material": multi,
        "is_fdm_anisotropic": PRINTED_MATERIAL_ID in b.materials,
        "port0_mm": [float(x) for x in b.port0_mm],
        "port1_mm": [float(x) for x in b.port1_mm],
        "visual_glb": "visual.glb",
        "visual_triangles": int(vis[0]),
        "visual_bytes": int(vis[1]),
        "cad_trust_pct": CAD_TRUST_PCT.get(v.material, 90),
        "source_hash": hashlib.sha256(json.dumps(
            {"step_sha256": digest, "recipe": RECIPE, "element": b.element, "mesh_mm": b.mesh_mm}, sort_keys=True
        ).encode()).hexdigest(),
        "monolith_variant": v.describe(),
        **({"screws_added_not_in_cad": {
            "screws": b.added_screws,
            "why": ("on a V2 gantry the front mount is held to the Y extrusion by screws that pass through the Z "
                    "joint first; the Z-joint STEP draws them and this front-mount STEP only their four T-nuts. "
                    "Added as the same maker's Trident front STEP draws its frame screws, head on the mount plate, "
                    "at the plate's slotted holes; the user's decision, 2026-11-30"),
        }} if b.added_screws else {}),
        "body_materials": sorted(b.materials),
        "explicit_recipe": RECIPE,
        **({"print_settings": {
            "source": PRINT_SETTINGS_SOURCE,
            "walls": MONOLITH_PRINT_SETTINGS.walls,
            "top_bottom_layers": MONOLITH_PRINT_SETTINGS.top_bottom_layers,
            "infill_fraction": MONOLITH_PRINT_SETTINGS.infill_fraction,
            "line_width_mm": round(MONOLITH_PRINT_SETTINGS.line_width_m * 1e3, 3),
            "layer_height_mm": round(MONOLITH_PRINT_SETTINGS.layer_height_m * 1e3, 3),
        }, "print_orientation": b.print_orientation} if PRINTED_MATERIAL_ID in b.materials else {}),
    }


# Published CAD, explicit bolted bake: as the printed Voron stations (88) for printed parts; sheet metal and
# hybrid lower (85) because their tab / bore ties are bonded, an upper bound; machined and sintered 90.
CAD_TRUST_PCT = {"printed": 88, "sheet": 85, "hybrid": 85, "ldo_hybrid": 85, "ldo": 90, "ldo_milled": 90,
                 "slm": 90, "ldo_slm": 90}
MINOR_MATERIAL_MASS_FRACTION = 0.05
MOTOR_THREAD_ENGAGEMENT_MM = 1.0


def settle_multi_material(manifest: dict) -> bool:
    """Treat a station as one material when its reference material is >= 95 % of the body mass.

    The registry rescales a single-material superelement by E(chosen) / E(reference) and leaves a
    multi-material one alone, so two 0.8 g printed NP spacers on a 157 g sheet-metal mount would
    otherwise switch off the user's sheet-grade choice. The minor bodies are rescaled with the rest
    (they carry under 5 % of the mass) and are listed in the manifest. Returns True if it changed.
    """
    subs = manifest.get("subparts") or []
    ref = manifest.get("reference_material_id")
    total = sum(float(sp.get("mass_g", 0.0)) for sp in subs)
    if not manifest.get("is_multi_material") or total <= 0:
        return False
    minor = [sp for sp in subs if sp.get("material_id") not in (ref, None)]
    minor_g = sum(float(sp.get("mass_g", 0.0)) for sp in minor)
    if minor_g / total >= MINOR_MATERIAL_MASS_FRACTION:
        return False
    manifest["is_multi_material"] = False
    manifest["minor_bodies_scaled_with_reference"] = {
        "bodies": sorted({str(sp.get("name") or sp.get("id")) for sp in minor}),
        "mass_g": round(minor_g, 2),
        "mass_fraction": round(minor_g / total, 4),
    }
    return True


CRAZY_IVAN_SOURCE = (
    "Monolith3D/Monolith_Gantry FAQ.md, 'What are long-shaft stepper motors?': for 6 mm belts regular "
    "steppers work in crazy ivan mode (up on one side, down on the other)"
)


# A pair "internally flipped in Z" (the user's decision, 2026-12-01): the bodies that carry at least this
# share of the station's mass sit at mirrored heights on the two sides (the two belts run at different
# levels), while the motor stays on the same side. The structure is then not a mirror, and the mirror
# check compares stiffness at 15 % instead of 10 % (a missing screw still shows).
INTERNAL_FLIP_MASS_FRACTION = 0.5
# Mesh checks run on a declared pair, written into its declaration
INTERNAL_FLIP_MESH_CHECKS = {
    "monolith_printed_rear_{}_v2_6mm_long_ft": "kz 10.3 % apart at the 2.0 mm bake mesh, 10.9 % at 1.6 mm (same parts and masses)",
    "monolith_printed_rear_{}_v2_6mm_long_np": ("kz 10.4 % apart at the 2.0 mm bake mesh; the Full Travel sibling gives "
                                                "10.9 % at 1.6 mm (same parts and masses)"),
}


def _flipped_mass_fraction(man_a: dict, man_b: dict) -> float:
    """Share of body mass whose centre sits at the negated height on the partner (and is not on z = 0)."""
    def bodies(m):
        out = {}
        for sp in m.get("subparts") or []:
            if str(sp.get("name", "")).lower() == "bolted joints" or "com_mm" not in sp:
                continue
            out.setdefault(_base_name(sp["name"]), []).append((float(sp["mass_g"]), float(sp["com_mm"][2])))
        return out

    ba, bb = bodies(man_a), bodies(man_b)
    tot = flipped = 0.0
    for nm, items in ba.items():
        tot += sum(m for m, _ in items)
        if nm not in bb:
            continue
        for (m, za), (_, zb) in zip(sorted(items), sorted(bb[nm])):
            if abs(za) > 1.0 and abs(za + zb) < 0.5 and abs(za - zb) > 2.0:
                flipped += m
    return flipped / tot if tot > 0 else 0.0


def _base_name(name: str) -> str:
    """A body's name with its copy number and its side removed (``..._left_a`` and ``..._right_a`` match)."""
    n = re.sub(r"(_\d+)$", "", str(name).strip().lower().replace(" ", "_"))
    n = re.sub(r"^(v[a-z0-9]{2}-[a-z])[lr]([a-z])$", r"\1s\2", n)  # LDO codes: V29-FLA / V29-FRA
    return re.sub(r"(^|_)(left|right)(?=_|$)", r"\1side", n)


def declare_mirror_differences(root: Path | None = None, only: set[str] | None = None) -> list[str]:
    """Write ``mirror_partner_differences`` on left/right stations whose published CAD differs.

    Read from the baked pair, which is the CAD: the standard-shaft 6 mm stations put the motor on
    top on one side and underneath on the other (the Monolith FAQ's "crazy ivan"), so the pair
    mirrors in X with a flip in Z; a body present in one side's STEP and not the other's (the 2 mm
    sheet spacer under the right motor of the 6 mm long-shaft sheet rears) is declared with its mass.
    ``printsim.cad_assets.contracts.check_mirror_pairs`` honours exactly these and compares the rest.
    Returns the ids it wrote.
    """
    from printsim.cad_assets.contracts import side_partner_id, visual_bounds_mm

    root = Path(root) if root is not None else ASSETS_ROOT
    written = []
    by_id = {v.asset_id: v for v in all_variants()}
    for aid, v in sorted(by_id.items()):
        sp = side_partner_id(aid)
        if sp is None or sp[0] != "left" or sp[1] not in by_id:
            continue
        rid = sp[1]
        if only is not None and aid not in only and rid not in only:
            continue
        paths = {a: root / CATEGORY / a / "manifest.json" for a in (aid, rid)}
        if not all(pth.exists() for pth in paths.values()):
            continue
        mans = {a: json.loads(pth.read_text(encoding="utf-8")) for a, pth in paths.items()}
        decl = {a: {} for a in (aid, rid)}
        bl = visual_bounds_mm(CATEGORY, aid, root)
        br = visual_bounds_mm(CATEGORY, rid, root)
        if v.layout == "std" and bl is not None and br is not None:
            # left z-range == right z-range flipped (the motor stands up on one side, hangs on the other)
            if abs(float(bl[0][2]) + float(br[1][2])) < 1.0 and abs(float(bl[1][2]) + float(br[0][2])) < 1.0:
                for a in (aid, rid):
                    decl[a]["flip_z"] = True
                    decl[a]["flip_z_reason"] = ("standard-shaft steppers in crazy-ivan layout: the motor is on top "
                                                "on one side and underneath on the other")
                    decl[a]["flip_z_source"] = CRAZY_IVAN_SOURCE + f"; stator position in {by_id[a].step.name}"
        if not decl[aid].get("flip_z"):
            frac = _flipped_mass_fraction(mans[aid], mans[rid])
            if frac >= INTERNAL_FLIP_MASS_FRACTION:
                for a in (aid, rid):
                    decl[a]["internal_flip_z"] = True
                    decl[a]["internal_flip_z_reason"] = (
                        f"{frac:.0%} of the body mass (the printed or machined halves and the tensioner) sits at mirrored "
                        "heights on the two sides, the two belts running at different levels, while the motor stays on "
                        "the same side: the structure is not a mirror, so stiffness is compared at 15 %")
                    decl[a]["internal_flip_z_source"] = (f"body heights in {by_id[aid].step.name} (left) and "
                                                         f"{by_id[rid].step.name} (right), Monolith3D CAD")
                    tmpl = next((t for t in INTERNAL_FLIP_MESH_CHECKS if t.format("left") == aid), None)
                    if tmpl:
                        decl[a]["internal_flip_z_mesh_check"] = INTERNAL_FLIP_MESH_CHECKS[tmpl]
        names = {a: {} for a in (aid, rid)}
        for a in (aid, rid):
            for sp_ in mans[a].get("subparts") or []:
                if sp_.get("id") == "bolted_joints" or str(sp_.get("name", "")).lower() == "bolted joints":
                    continue
                names[a].setdefault(_base_name(sp_.get("name") or sp_.get("id")), []).append(float(sp_.get("mass_g", 0.0)))
        for a, b in ((aid, rid), (rid, aid)):
            extra = []
            for nm, masses in names[a].items():
                n_extra = len(masses) - len(names[b].get(nm, []))
                if n_extra > 0:
                    extra += [{"name": nm, "mass_g": round(m, 2)} for m in sorted(masses)[-n_extra:]]
            if extra:
                decl[a]["extra_bodies"] = extra
                decl[a]["extra_bodies_source"] = (f"present in {by_id[a].step.name} and not in "
                                                  f"{by_id[b].step.name} ({by_id[a].source_url.split('/blob/')[0]})")
        for a in (aid, rid):
            man = mans[a]
            if decl[a]:
                man["mirror_partner_differences"] = decl[a]
            elif "mirror_partner_differences" in man:
                del man["mirror_partner_differences"]
            else:
                continue
            paths[a].write_text(json.dumps(man, indent=2), encoding="utf-8")
            written.append(a)
    return written


def bake_variant(v: Variant, out_root: Path | None = None, mesh_mm: float | None = None,
                 element: str | None = None, max_anchor_nodes: int | None = None) -> dict:
    import build123d as b3d

    t0 = time.perf_counter()
    pairs = list(_walk_named_solids(b3d.import_step(str(v.step))))
    b = build_station(v, pairs)
    if max_anchor_nodes is not None:
        b.station.max_anchor_nodes = max_anchor_nodes if max_anchor_nodes > 0 else None
    root = Path(out_root) if out_root is not None else ASSETS_ROOT
    asset_dir = root / CATEGORY / v.asset_id
    asset_dir.mkdir(parents=True, exist_ok=True)
    glb = asset_dir / "visual.glb"
    vis = write_visual(v, pairs, glb)
    # body_spec fills the materials and print orientation while bake() reads the bodies, so the
    # manifest is built after that (bake() calls it)
    # Screws into printed parts are torqued as the printed Voron stations' (M3 0.6 N*m into a heat-set
    # insert, the same thread stress for other sizes: ``JointInputs``); into metal, the kit torques.
    joint = JointInputs() if v.material in ("printed", "hybrid") else None
    manifest = bake(b.station, out_root, joint=joint, mesh_mm=mesh_mm or b.mesh_mm, element=element or b.element,
                    base_manifest=lambda: base_manifest(v, b, vis), visual_glb=glb)
    changed = settle_multi_material(manifest)
    if b.notes:
        manifest.setdefault("explicit_joint_report", {}).setdefault("notes_variant", b.notes)
    if b.notes or changed:
        (asset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"   {v.asset_id}: {time.perf_counter() - t0:.0f} s total", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--match", type=str, default="", help="regex on asset ids")
    ap.add_argument("--only", type=str, default="", help="comma list of asset ids")
    ap.add_argument("--out-dir", type=Path, default=None, help="hardware assets root (default: the repo's)")
    ap.add_argument("--mesh-mm", type=float, default=None)
    ap.add_argument("--element", choices=("tet4", "tet10"), default=None)
    ap.add_argument("--skip-baked", action="store_true", help="skip ids that already have a superelement.npz")
    ap.add_argument("--declare-mirror-differences", action="store_true",
                    help="only write the left/right differences the CAD shows (declare_mirror_differences)")
    ap.add_argument("--sheet-max-mesh-mm", type=float, default=None,
                    help="largest Tet10 edge on a thick sheet plate (default SHEET_MESH_MAX_MM; needs --out-dir)")
    ap.add_argument("--max-anchor-nodes", type=int, default=None,
                    help="override the Tet10 anchor node cap (0: no cap; comparison bakes need --out-dir)")
    args = ap.parse_args()
    if (args.max_anchor_nodes is not None or args.mesh_mm is not None or args.element
            or args.sheet_max_mesh_mm is not None) and args.out_dir is None:
        ap.error("comparison options need --out-dir so the tracked asset is not overwritten")
    if args.sheet_max_mesh_mm is not None:
        global SHEET_MESH_MAX_MM
        SHEET_MESH_MAX_MM = float(args.sheet_max_mesh_mm)
    if args.declare_mirror_differences:
        ids = declare_mirror_differences(args.out_dir)
        print(f"declared on {len(ids)} stations: {ids}")
        return
    vs = all_variants()
    if args.only:
        want = set(args.only.split(","))
        missing = want - {v.asset_id for v in vs}
        if missing:
            ap.error(f"unknown ids: {sorted(missing)}")
        vs = [v for v in vs if v.asset_id in want]
    if args.match:
        vs = [v for v in vs if re.search(args.match, v.asset_id)]
    if args.list:
        for v in vs:
            print(f"{v.asset_id:58s} {v.step.relative_to(CAD_SOURCES)}")
        print(f"{len(vs)} stations")
        return
    root = Path(args.out_dir) if args.out_dir else ASSETS_ROOT
    for v in vs:
        if args.skip_baked and (root / CATEGORY / v.asset_id / "superelement.npz").exists():
            continue
        bake_variant(v, args.out_dir, mesh_mm=args.mesh_mm, element=args.element,
                     max_anchor_nodes=args.max_anchor_nodes)
    # a re-baked side rewrote its manifest: declare the pair's CAD differences again
    declare_mirror_differences(args.out_dir, only={v.asset_id for v in vs})


if __name__ == "__main__":
    main()

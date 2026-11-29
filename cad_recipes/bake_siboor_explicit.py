#!/usr/bin/env python3
"""Structural bake of the Siboor / GKD CNC Trident gantry kits (AWD and 2WD) as explicit bolted assemblies.

Source: https://github.com/GKD-Team/Voron-Trident-CNC-Gantry, ``Voron-Trident-CNC-Gantry v1.stp``
(cad_sources/siboor/gkd_cnc/). One STEP holds both kits as top-level groups, SolidWorks Y-up,
read here with Rx(+90 deg) to PrintSim Z-up and the shifts ``scripts/bake_voron_kits.py`` used
(left stations x < 195 mm, right stations shifted by -390 mm), so the port datums and visual
meshes of the existing assets do not move.

    siboor_{awd,2wd}_xy_left/right     group AWD-X / 2WD-X: Y滑车 bottom (10.7 cm3) and top (7.4 cm3)
                                       plates, MGN9H Y carriage, X beam (HFS5-2020-330)
    siboor_awd_front_left/right        group AWD前电机座【B版本】: two plates, AB电机盖 motor cover, motor
    siboor_{awd,2wd}_rear_left/right   group AWD-AB / 2WD-AB: A/B电机座 plates and column, AB电机滑块
                                       motor slider, AB电机盖 motor cover, motor
    siboor_2wd_front_left/right        group 2WD前惰轮: A/B前惰轮 plates, idler post

Reading the CAD:

* Every 2WD solid and the AWD front group are named (Chinese part names). The AWD-X and AWD-AB
  groups are exported without names; each of their solids is named here by the named solid of the
  same volume elsewhere in the same STEP (to 0.02 %; ``_name_by_volume``). Four AWD solids have no
  named twin and are listed in ``_ALIASES``.
* The AWD-AB export fuses each rear motor mount's two plates and their 4 x 8 mm column into one
  solid. Its surface matches the 2WD-AB group's three named bodies of that part mirrored in Z
  (same bounding box; surface-to-surface distance median 0.17 mm, 95th percentile 0.36 mm), so
  the AWD rear stations take those three bodies, mirrored, instead of meshing a welded block.
* The frame extrusions the corners clamp are in the STEP (group Gantry_Extrusions: two
  HFS5-2020-370 Y members, one HFS5-2020-240 rear X member); there is no front X member, as in
  the Monolith kit.

What each port is:

    XY joint     port0 = MGN9H Y carriage (4x M3x8 SHCS)        port1 = X beam (M5x14 BHCS into T-nuts)
    motor corner port0 = frame extrusions (M5x12 BHCS)          port1 = motor can + shaft, and the F695
                                                                        that carries the shaft in the cover
    2WD idler    port0 = frame Y extrusion (M5x12 BHCS)         port1 = the idler's bearing post, clamped
                                                                        between the plates by its M3x40

Inputs and the rigid-mate reasoning: ``cad_recipes/_gantry_kit_explicit.py``. The posts and
hollow columns (非标轴承柱, 非标惰轮柱, 非标空心柱) are taken as 6061 like the plates (neither the
STEP nor the Siboor BOM gives their material). The aluminium M3 washers (M3铝合金垫圈) under the
M3x40 heads widen those screws' bearing face to the washer's 9.9 mm.

    uv run python cad_recipes/bake_siboor_explicit.py [--only siboor_awd_xy_left] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _gantry_kit_explicit import (  # noqa: E402
    BEARING,
    BODY,
    MACHINED_AL_RMS_ROUGHNESS_M,
    REPO_ROOT,
    SCREW,
    SKIP,
    SPACER,
    THIN_PART_MESH_MM,
    WASHER,
    PortDef,
    Station,
    bake,
)
from bake_toolheads_cal02 import _walk_named_solids  # noqa: E402

STEP = REPO_ROOT / "cad_sources" / "siboor" / "gkd_cnc" / "Voron-Trident-CNC-Gantry v1.stp"
# Unnamed AWD solids with no named twin of the same volume (mm^3, to 0.1)
_ALIASES = {
    4326.1: "MGN9H",  # AWD-X export of the Y carriage block with its end caps in one solid
    2598.7: "同步轮2GT-9-20T",  # drive pulley (another bore than the named 2548.8 one)
    1074.0: "惰轮2GT-9-20T",  # idler pulley on the XY joint
    440.8: "unidentified_hw",  # one small part on the right rear motor mount, outside the plates
}
_FUSED_REAR = {48930.9: ("2WD-AB电机座-装配", "B电机座"), 48667.2: ("2WD-AB电机座-装配", "A电机座")}
# The STEP draws no T-nuts (the Siboor BOM lists "M5 Post-install T-nut" without a size); the LDO
# drop-in M5 2020 T-nut of the Monolith STEP, 13 mm long, is taken. A stated input.
TNUT_SOURCE = "stated: Siboor STEP has no T-nuts (BOM: M5 post-install T-nut); LDO drop-in M5 2020 T-nut, 13 mm, from the Monolith STEP"
_BODY = re.compile(r"(滑车-[左右]|电机座|电机滑块|电机盖(-带缺口)?|前惰轮|电机座【B版本】-[左右])$")


@lru_cache(maxsize=1)
def _root():
    import build123d as b3d

    if not STEP.exists():
        raise FileNotFoundError(f"Missing STEP: {STEP} (symlink the main checkout's cad_sources/)")
    return b3d.import_step(str(STEP))


@lru_cache(maxsize=1)
def _named_volumes() -> dict[float, str]:
    out: dict[float, str] = {}
    for ch in _root().children:
        for path, solid in _walk_named_solids(ch):
            leaf = path.rsplit("/", 1)[-1]
            if leaf and not leaf.endswith("装配"):
                out.setdefault(round(float(solid.volume), 1), leaf)
    return out


def _name_by_volume(volume: float) -> str:
    v = round(float(volume), 1)
    if v in _ALIASES:
        return _ALIASES[v]
    named = _named_volumes()
    best = min(named, key=lambda w: abs(w - v))
    if abs(best - v) <= max(0.15, 2e-4 * v):
        return named[best]
    return f"unnamed_{v:.1f}"


def classify(leaf: str) -> str | None:
    if leaf.endswith("装配") or leaf.startswith(("unnamed_", "unidentified")):
        return SKIP
    if _BODY.search(leaf):
        return BODY
    if "导轨" in leaf or "同步轮" in leaf or "惰轮2GT" in leaf:
        return SKIP  # rails (the Y rail is not this station's mate) and pulleys
    if any(k in leaf for k in ("空心柱", "轴承柱", "惰轮柱")):
        return SPACER
    if "轴承" in leaf:
        return BEARING
    if "垫圈" in leaf:
        return WASHER
    if re.match(r"^M\d+(\.\d+)?x\d+", leaf):
        return SCREW
    return SKIP


def _rot(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])


def _transform(shift_x: float, shift_y: float):
    s = np.array([shift_x, shift_y, 0.0])
    return lambda v: _rot(v) + s[None, :]


def _centre_x(solid) -> float:
    bb = solid.bounding_box()
    return 0.5 * (bb.min.X + bb.max.X)


def _group_solids(group: str, left: bool, with_extrusions: bool = False):
    """(path, solid) of one side of a group; unnamed solids named by volume, fused rear plates replaced."""
    import build123d as b3d

    def gen():
        by = {ch.label: ch for ch in _root().children}
        out = []
        for path, solid in _walk_named_solids(by[group]):
            bb = solid.bounding_box()
            spans_both = bb.max.X - bb.min.X > 200.0  # the X beam and X rail (300-330 mm) run across both joints
            if not spans_both and (_centre_x(solid) < 195.0) != left:
                continue
            leaf = path.rsplit("/", 1)[-1]
            vol = round(float(solid.volume), 1)
            if vol in _FUSED_REAR:
                src_group, part = _FUSED_REAR[vol]
                for p2, s2 in _walk_named_solids(by[src_group]):
                    if p2.rsplit("/", 1)[-1] == part:
                        out.append((f"{group}/{part}", s2.mirror(b3d.Plane.XZ)))  # Z-up mirror = raw Y mirror
                continue
            if not leaf or leaf.endswith("装配"):
                leaf = _name_by_volume(solid.volume)
                if not left:  # the twin found may be the left-hand part of the same volume
                    leaf = leaf.replace("-左", "-右")
            out.append((f"{group}/{leaf}", solid))
        if with_extrusions:
            for path, solid in _walk_named_solids(by["Gantry_Extrusions"]):
                bb = solid.bounding_box()
                if (bb.min.X < 195.0) if left else (bb.max.X >= 195.0):
                    out.append((path, solid))
        return out

    return gen


def _xy(asset_id: str, group: str, left: bool) -> Station:
    sgn = 1.0 if left else -1.0
    return Station(
        asset_id=asset_id, step=STEP, to_asset=_transform(0.0 if left else -390.0, -183.6),
        is_body=lambda leaf: False, classify=classify, tnut_source_if_not_in_cad=TNUT_SOURCE, solids=_group_solids(group, left),
        port0=PortDef((0.0, -14.0, -14.0), from_solids=("MGN9H",), label="MGN9H Y-rail carriage (steel)", mate_rigid_adequate=True),
        port1=PortDef((32.0 * sgn, 0.0, 0.0), from_solids=("HFS5",), label="X beam (HFS5-2020-330 extrusion)", tslot=True),
        mesh_mm=THIN_PART_MESH_MM,
    )


def _motor_corner(asset_id: str, group: str, left: bool, shift_y: float, port1_mm, shaft_xy) -> Station:
    sgn = 1.0 if left else -1.0
    return Station(
        asset_id=asset_id, step=STEP, to_asset=_transform(0.0 if left else -390.0, shift_y),
        is_body=lambda leaf: False, classify=classify, tnut_source_if_not_in_cad=TNUT_SOURCE, solids=_group_solids(group, left, with_extrusions=True),
        port0=PortDef((0.0, 0.0, 0.0), from_solids=("HFS5",), label="frame extrusions (HFS5-2020 Y and rear X)", tslot=True),
        port1=PortDef((port1_mm[0] * sgn, port1_mm[1], 0.0), from_solids=("4248电机",), shaft_axis=(0.0, 0.0, 1.0), mate_rigid_adequate=True,
                      shaft_point_mm=(shaft_xy[0] * sgn, shaft_xy[1], 0.0),
                      label="motor can + shaft (rigid; shaft bending and bearings are in the drive-train model)"),
    )


def _idler(asset_id: str, left: bool) -> Station:
    sgn = 1.0 if left else -1.0
    return Station(
        asset_id=asset_id, step=STEP, to_asset=_transform(0.0 if left else -390.0, 10.0),
        is_body=lambda leaf: False, classify=classify, tnut_source_if_not_in_cad=TNUT_SOURCE, solids=_group_solids("2WD前惰轮-装配", left, with_extrusions=True),
        port0=PortDef((0.0, 18.0, 0.0), from_solids=("HFS5",), label="frame Y extrusion (HFS5-2020-370)", tslot=True),
        port1=PortDef((18.0 * sgn, 12.0, 0.0), from_solids=("非标轴承柱",), mate_rigid_adequate=True,
                      label="idler bearing post, clamped between the plates (rigid; post bending and bearings are in the drive-train model)"),
        ports_between_bodies=True,
    )


# pulley centres from the CAD (the port datums the builder places the pulley node at are kept)
STATIONS: dict[str, Station] = {}
for _side, _left in (("left", True), ("right", False)):
    STATIONS[f"siboor_awd_xy_{_side}"] = _xy(f"siboor_awd_xy_{_side}", "AWD-X组件-装配", _left)
    STATIONS[f"siboor_2wd_xy_{_side}"] = _xy(f"siboor_2wd_xy_{_side}", "2WD-X组件-装配", _left)
    STATIONS[f"siboor_awd_front_{_side}"] = _motor_corner(f"siboor_awd_front_{_side}", "AWD前电机座【B版本】-装配", _left,
                                                          10.0, (34.0, 18.0), (32.3, 13.0))
    STATIONS[f"siboor_awd_rear_{_side}"] = _motor_corner(f"siboor_awd_rear_{_side}", "AWD-AB电机座-装配", _left,
                                                         -380.0, (55.0, -16.0), (46.5, -15.0))
    STATIONS[f"siboor_2wd_rear_{_side}"] = _motor_corner(f"siboor_2wd_rear_{_side}", "2WD-AB电机座-装配", _left,
                                                         -380.0, (55.0, -16.0), (46.5, -15.0))
    STATIONS[f"siboor_2wd_front_{_side}"] = _idler(f"siboor_2wd_front_{_side}", _left)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", type=str, default="", help="comma list of asset ids (default: all)")
    ap.add_argument("--out-dir", type=Path, default=None, help="hardware assets root (default: the repo's)")
    ap.add_argument("--mesh-mm", type=float, default=None)
    ap.add_argument("--body-roughness-um", type=float, default=MACHINED_AL_RMS_ROUGHNESS_M * 1e6)
    args = ap.parse_args()
    if abs(args.body_roughness_um * 1e-6 - MACHINED_AL_RMS_ROUGHNESS_M) > 1e-12 and args.out_dir is None:
        ap.error("comparison options need --out-dir so the tracked asset is not overwritten")
    ids = [s for s in args.only.split(",") if s] or list(STATIONS)
    for aid in ids:
        bake(STATIONS[aid], args.out_dir, body_roughness_m=args.body_roughness_um * 1e-6, mesh_mm=args.mesh_mm)


if __name__ == "__main__":
    main()

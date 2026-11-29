#!/usr/bin/env python3
"""Structural bake of the VzBot 330 gantry kit (AWD and 2WD stations) as explicit bolted assemblies.

Source: official VzBoT3D/VzBoT-Vz330 full-printer CAD ``Vz-330_v1.2.zip / Vz-330_WEB v2.step``
(https://github.com/VzBoT3D/VzBoT-Vz330/tree/master/CAD/Full%20Printer). The 409 MB STEP is read
once by ``scripts/bake_vzbot_kit.py`` into a tessellated cache (``.cache/vzbot/vz_parts.pkl``,
world mm, 0.35 mm chord deviation; pass ``--parts`` to point at it). The v1.2 CAD draws the
printed gantry; the Mellow CNC 6061 kit shares its envelope, and ``scripts/bake_vzbot_kit.py``
already baked these stations from it at 6061. Here every body of that envelope is meshed on its
own as fully dense 6061, and the screws of the CAD join them. Origins (frame-corner or Y-carriage
datums) and port datums are the existing assets' (``part_recipe.json`` ``origin_cad_mm``).

    vzbot_330_xy_left/right         gantry_bottom + gantry_top, clamping the 20x20 CF tube end (the right
                                    joint is the left one mirrored in X, see ``_mirrored``)
    vzbot_330_rear_left/right       X_motor_mount_part_A + part_B (top) + tensioner Motor_plate
    vzbot_330_awd_front_left/right  PulleyMount top + bottom, second motor below
    vzbot_330_2wd_front_left/right  PulleyMount top + bottom, two stacked 20T idlers (right = left mirrored)

What each port is:

    XY joint     port0 = MGN12H Y carriage block (4x M3x10 SHCS through the pad)
                 port1 = CF tube end with its tube_end plug, rigid (2x M3x30 SHCS pass vertically
                         through top, tube and bottom into nuts)
    motor corner port0 = frame top-ring extrusions (M4 BHCS/FHCS into T-nuts; the boxes of
                         ``scripts/bake_vzbot_kit.py::_frame_contact_boxes``)
                 port1 = NEMA17 can and shaft (the M3 screws into its face)
    2WD idler    port0 = frame extrusions as above
                 port1 = the two idlers on their shoulder bolts, each bolt seated in a bore of
                         both plates (radially, along and about its axis, as the Monolith 2WD
                         idler pin; axle bending and bearings are in the drive-train model)

The CAD draws clearance pockets around the CF tube and the frame, so a face counts as touching a
mate within one voxel of it, as between two bodies (``Station.port_touch_by_voxel``). Screw sizes
come from the CAD labels (these screws carry modelled threads, so the measured shank
reads small); the shoulder bolts are M4 (their M4 nuts are in the CAD).

Not modelled as clamped columns: the idler stacks on the XY joints' two M5x30 axles and on the
AWD front shoulder bolts (bearing inner rings and shims, not a part of their own in the CAD);
there the plates are tied by the screw shanks only, which understates the plates' coupling at
those axles. Inputs and the rigid-mate reasoning: ``cad_recipes/_gantry_kit_explicit.py``.

    uv run python cad_recipes/bake_vzbot_330_explicit.py [--parts PKL] [--only vzbot_330_xy_left] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import pickle
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _gantry_kit_explicit import (  # noqa: E402
    BEARING,
    BODY,
    MACHINED_AL_RMS_ROUGHNESS_M,
    REPO_ROOT,
    SCREW,
    SKIP,
    THIN_PART_MESH_MM,
    WASHER,
    PortDef,
    PreMeshed,
    Station,
    bake,
)
from printsim.cad_assets.registry import ASSETS_ROOT  # noqa: E402

GANTRY = "Vz-330_WEB_v2/gantry_2WD_+_AWD/"
PARTS_PKL = REPO_ROOT / ".cache" / "vzbot" / "vz_parts.pkl"
MAIN_CHECKOUT_PKL = Path("/Users/jumpybeetroot/Projects/printsim/.cache/vzbot/vz_parts.pkl")
_parts_path: list[Path] = []


@lru_cache(maxsize=1)
def _parts() -> list[dict]:
    for p in [*_parts_path, PARTS_PKL, MAIN_CHECKOUT_PKL]:
        if p.is_file():
            with p.open("rb") as fh:
                return pickle.load(fh)
    raise FileNotFoundError("VzBot part cache not found: run scripts/bake_vzbot_kit.py --step ... or pass --parts")


def _origin(asset_id: str) -> np.ndarray:
    rec = json.loads((ASSETS_ROOT / "gantry_brackets" / asset_id / "part_recipe.json").read_text(encoding="utf-8"))
    return np.asarray(rec["origin_cad_mm"], dtype=float)


def _manifest_ports(asset_id: str):
    m = json.loads((ASSETS_ROOT / "gantry_brackets" / asset_id / "manifest.json").read_text(encoding="utf-8"))
    return tuple(m["port0_mm"]), tuple(m["port1_mm"])


def classify(leaf: str) -> str | None:
    lo = leaf.lower()
    if lo.startswith(("pulleymount", "gantry_bottom", "gantry_top", "x_motor_mount_part", "motor_plate")):
        return BODY
    if "washer" in lo:
        return WASHER
    if "nut" in lo or "set_screw" in lo or "knob" in lo or "cap_" in lo or "stop" in lo:
        return SKIP
    if "bearing" in lo:
        return BEARING
    if re.match(r"^m\d", lo) or any(k in lo for k in ("screw", "bolt", "button_head", "flathead", "30mm_m3")):
        return SCREW
    return SKIP


def _solids(prefixes: tuple[str, ...], x_side: float | None = None):
    def gen():
        import trimesh

        out = []
        for p in _parts():
            if not p["path"].startswith(prefixes):
                continue
            v = p["v"].astype(np.float64)
            spans_both = float(np.ptp(v[:, 0])) > 200.0  # the CF tube runs across both joints
            if x_side is not None and not spans_both and float(np.sign(0.5 * (v[:, 0].min() + v[:, 0].max()))) != x_side:
                continue
            mesh = trimesh.Trimesh(vertices=v, faces=p["f"], process=False)
            # one CAD label holds a slash ("M3_8/6mm_", an M3 x 8 SHCS); keep it one path segment
            path = p["path"].replace("M3_8/6mm_", "M3_8-6mm_")
            out.append((path, PreMeshed(mesh, float(p["vol_mm3"] or abs(mesh.volume)))))
        return out

    return gen


def nominal_d_mm(leaf: str) -> float | None:
    """Screw size from the CAD label: these STEP screws carry modelled threads, so the measured
    shank is the thread's mean radius, not the nominal size. The shoulder bolts are M4 (their M4
    nuts are in the CAD)."""
    lo = leaf.lower()
    if "shoulder_bolt" in lo:
        return 4.0
    m = re.match(r"^m(\d+)[_x]", lo) or re.search(r"_m(\d+)\b", lo)
    return float(m.group(1)) if m else None


def _frame_boxes(sgn: float, end: str):
    from bake_vzbot_kit import _frame_contact_boxes  # type: ignore[import-not-found]

    return [tuple(tuple(map(float, ax)) for ax in box) for box in _frame_contact_boxes(sgn, end)]


def _shaft_xy(prefix: str, origin: np.ndarray) -> tuple[float, float]:
    shaft = [p for p in _parts() if p["path"].startswith(prefix) and "nema17" in p["path"].lower()
             and float(np.ptp(p["v"][:, 2])) > 50.0][0]
    v = shaft["v"]
    return (0.5 * (float(v[:, 0].min()) + float(v[:, 0].max())) - origin[0],
            0.5 * (float(v[:, 1].min()) + float(v[:, 1].max())) - origin[1])


def _shifted(origin: np.ndarray):
    return lambda v: np.asarray(v, dtype=float) - origin[None, :]


def _xy(side: str, sgn: float, sub: str, block: str) -> Station:
    aid = f"vzbot_330_xy_{side}"
    origin = _origin(aid)
    p0, p1 = _manifest_ports(aid)
    return Station(
        asset_id=aid, step=PARTS_PKL, to_asset=_shifted(origin), is_body=lambda leaf: False, classify=classify, nominal_d_mm=nominal_d_mm, tip_port_margin_mm=0.0, port_touch_by_voxel=True,
        solids=_solids((GANTRY + sub, GANTRY + block, GANTRY + "CF_square_tube/tube_end", GANTRY + "CF_square_tube/CF_tube"), sgn),
        port0=PortDef(p0, from_solids=(block,), label="MGN12H Y-rail carriage (steel)", mate_rigid_adequate=True),
        port1=PortDef(p1, from_solids=("CF_tube_440mm", "tube_end"), label="20x20x1 CF tube end with its tube_end plug (rigid)"),
        ports_between_bodies=True, mesh_mm=THIN_PART_MESH_MM,
    )


def _mirrored(left: Station, left_id: str, right_origin: np.ndarray):
    """The left station's solids mirrored in X into the right station's frame.

    Used where the CAD's two sides hold the same parts but the voxel mesh lands on the grid
    differently: the XY joints (gantry_bottom 11032.7 / 11045.2 mm3, gantry_top 4701.2 mm3 both;
    the thin top part filled 10.5 / 11.6 g) and the 2WD idlers (15284.4 / 15284.4 and 17805.2 /
    17796.5 mm3; the shoulder-bolt bores took 117 / 110 and 73 / 93 nodes, 9 % apart in kx).
    """
    left_origin = _origin(left_id)

    def gen():
        out = []
        for path, pm in left.solids():
            m = pm.mesh.copy()
            v = np.asarray(m.vertices, dtype=float) - left_origin[None, :]
            v[:, 0] *= -1.0
            m.vertices = v + right_origin[None, :]
            m.faces = m.faces[:, ::-1]
            out.append((path, PreMeshed(m, pm.volume)))
        return out

    return gen


def _rear(side: str, sgn: float, sub: str) -> Station:
    aid = f"vzbot_330_rear_{side}"
    origin = _origin(aid)
    prefix = f"{GANTRY}Motormounts_with_tensioners_v41/{sub}"
    p0, p1 = _manifest_ports(aid)
    sx, sy = _shaft_xy(prefix, origin)
    return Station(
        asset_id=aid, step=PARTS_PKL, to_asset=_shifted(origin), is_body=lambda leaf: False, classify=classify, nominal_d_mm=nominal_d_mm, tip_port_margin_mm=0.0, port_touch_by_voxel=True,
        solids=_solids((prefix,)),
        port0=PortDef(p0, boxes_mm=_frame_boxes(sgn, "rear"), label="frame top-ring extrusions", tslot=True),
        port1=PortDef(p1, from_solids=("NEMA17",), shaft_axis=(0.0, 0.0, 1.0), mate_rigid_adequate=True, shaft_point_mm=(sx, sy, 0.0),
                      label="NEMA17 can + shaft (rigid; shaft bending and bearings are in the drive-train model)"),
    )


def _awd_front(side: str, sgn: float, sub: str) -> Station:
    aid = f"vzbot_330_awd_front_{side}"
    origin = _origin(aid)
    prefix = f"{GANTRY}AWD_Front_idlers_motormounts_v12/VZ330_AWD_Idlers/motormounts/{sub}"
    p0, p1 = _manifest_ports(aid)
    sx, sy = _shaft_xy(prefix, origin)
    return Station(
        asset_id=aid, step=PARTS_PKL, to_asset=_shifted(origin), is_body=lambda leaf: False, classify=classify, nominal_d_mm=nominal_d_mm, tip_port_margin_mm=0.0, port_touch_by_voxel=True,
        solids=_solids((prefix,)),
        port0=PortDef(p0, boxes_mm=_frame_boxes(sgn, "front"), label="frame top-ring extrusions", tslot=True),
        port1=PortDef(p1, from_solids=("NEMA17",), shaft_axis=(0.0, 0.0, 1.0), mate_rigid_adequate=True, shaft_point_mm=(sx, sy, 0.0),
                      label="second NEMA17 can + shaft (rigid; shaft bending and bearings are in the drive-train model)"),
    )


def _2wd_front(side: str, sgn: float, sub: str) -> Station:
    """Two 20T idlers on shoulder bolts through both plates. The bolts are the port (the idler
    axles, as the D5 pin of the Monolith 2WD idler): each sits in a bore of the top and of the
    bottom plate, which hold it radially, along and about its axis."""
    aid = f"vzbot_330_2wd_front_{side}"
    origin = _origin(aid)
    p0, p1 = _manifest_ports(aid)
    prefix = GANTRY + sub
    sel = [p for p in _parts() if p["path"].startswith(prefix)]
    plates = [p for p in sel if p["path"].rsplit("/", 1)[-1].lower().startswith("pulleymount")]
    seats = []
    for b in (p for p in sel if "shoulder_bolt" in p["path"].lower()):
        v = b["v"].astype(float) - origin[None, :]
        cx, cy = 0.5 * (v[:, 0].min() + v[:, 0].max()), 0.5 * (v[:, 1].min() + v[:, 1].max())
        r_shoulder = 2.5  # 5 mm shoulder
        for pl in plates:
            z = pl["v"][:, 2].astype(float) - origin[2]
            z0, z1 = float(z.min()), float(z.max())
            seats.append(((cx, cy, 0.5 * (z0 + z1)), (0.0, 0.0, 1.0), r_shoulder, 0.5 * (z1 - z0)))
    return Station(
        asset_id=aid, step=PARTS_PKL, to_asset=_shifted(origin), is_body=lambda leaf: False, classify=classify, nominal_d_mm=nominal_d_mm, tip_port_margin_mm=0.0, port_touch_by_voxel=True,
        solids=_solids((prefix,)),
        port0=PortDef(p0, boxes_mm=_frame_boxes(sgn, "front"), label="frame top-ring extrusions", tslot=True),
        port1=PortDef(p1, from_solids=("shoulder_bolt", "Idler_Pulley"), bore_seats=seats, seats_hold_axial_and_spin=True, mate_rigid_adequate=True,
                      label="two 20T idlers on shoulder bolts, seated in both plates (rigid; axle bending and bearings are in the drive-train model)"),
    )


STATIONS: dict[str, Station] = {}


def _build() -> None:
    if STATIONS:
        return
    for side, sgn in (("left", -1.0), ("right", 1.0)):
        STATIONS[f"vzbot_330_xy_{side}"] = _xy(side, sgn, "Y_gantry_printed_-_TS_v50" if sgn < 0 else "Y_gantry_printed_-_ST_v7",
                                               "Y_sliding_block_left" if sgn < 0 else "Y_sliding_block_right")
        if sgn > 0:
            right = STATIONS["vzbot_330_xy_right"]
            right.solids = _mirrored(STATIONS["vzbot_330_xy_left"], "vzbot_330_xy_left", _origin("vzbot_330_xy_right"))
            right.port0.from_solids = ("Y_sliding_block_left",)  # the mirrored left block
        STATIONS[f"vzbot_330_rear_{side}"] = _rear(side, sgn, "Motor_Mount_Left" if sgn < 0 else "Motor_Mount_right")
        STATIONS[f"vzbot_330_awd_front_{side}"] = _awd_front(side, sgn, "AWD_idler_left" if sgn < 0 else "AWD_idler_right")
        STATIONS[f"vzbot_330_2wd_front_{side}"] = _2wd_front(side, sgn, "2WD_Front_Idlers_mounts_Left" if sgn < 0
                                                             else "2WD_Front_Idlers_mounts_right")
        if sgn > 0:
            left, right = STATIONS["vzbot_330_2wd_front_left"], STATIONS["vzbot_330_2wd_front_right"]
            right.solids = _mirrored(left, "vzbot_330_2wd_front_left", _origin("vzbot_330_2wd_front_right"))
            right.port1.bore_seats = [((-c[0], c[1], c[2]), ax, r, hl) for c, ax, r, hl in left.port1.bore_seats]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--parts", type=Path, default=None, help="tessellated VzBot part cache (.pkl)")
    ap.add_argument("--only", type=str, default="", help="comma list of asset ids (default: all)")
    ap.add_argument("--out-dir", type=Path, default=None, help="hardware assets root (default: the repo's)")
    ap.add_argument("--mesh-mm", type=float, default=None)
    ap.add_argument("--body-roughness-um", type=float, default=MACHINED_AL_RMS_ROUGHNESS_M * 1e6)
    args = ap.parse_args()
    if args.parts is not None:
        _parts_path.append(args.parts)
    if abs(args.body_roughness_um * 1e-6 - MACHINED_AL_RMS_ROUGHNESS_M) > 1e-12 and args.out_dir is None:
        ap.error("comparison options need --out-dir so the tracked asset is not overwritten")
    _build()
    ids = [s for s in args.only.split(",") if s] or list(STATIONS)
    for aid in ids:
        bake(STATIONS[aid], args.out_dir, body_roughness_m=args.body_roughness_um * 1e-6, mesh_mm=args.mesh_mm)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Zero-LLM CAD audit for toolhead boards, umbilical strain reliefs, and CPAP inlets.

Usage:
    uv run python scripts/audit_toolhead_conduits.py xol_compact
    uv run python scripts/audit_toolhead_conduits.py --all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from printsim.fea.components import compute_cpap_hose_routing, compute_umbilical_routing
from printsim.geometry._builder_toolhead import (
    resolve_probe_and_board_mounts,
    x_carriage_mount_points_m,
)
from printsim.schema.printer import (
    TOOLHEAD_CPAP_INLET_CATALOG,
    TOOLHEAD_EXTRUDER_MOUNT_CATALOG,
    TOOLHEAD_PRESETS,
    PrinterSpec,
    ToolheadBoardSpec,
)

ROOT = Path(__file__).resolve().parents[1]
TOOLHEAD_ASSETS_DIR = ROOT / "src" / "printsim" / "assets" / "hardware" / "toolheads"

SUBMESH_KEYWORDS = (
    "motor",
    "stepper",
    "nema",
    "ext",
    "sherpa",
    "orbiter",
    "cw2",
    "cpap",
    "duct",
    "inlet",
    "hose",
    "tube",
    "pcb",
    "board",
    "ebb",
    "nitehawk",
    "pug",
    "umb",
    "bracket",
    "mount",
    "body_166",
    "body_168",
    "body_170",
)


def audit_toolhead(pid: str, base_spec: PrinterSpec, verbose: bool = False) -> list[str]:
    issues: list[str] = []
    if pid not in TOOLHEAD_PRESETS:
        return [f"Unknown toolhead preset '{pid}'"]

    preset = TOOLHEAD_PRESETS[pid]
    spec = base_spec.model_copy(deep=True)
    spec.toolhead.preset_id = pid
    spec.toolhead.nozzle_offset_mm = tuple(preset["nozzle_offset_mm"])
    spec.toolhead.cog_offset_mm = tuple(preset["cog_offset_mm"])
    spec.toolhead.total_mass_g = float(preset["total_mass_g"])
    spec.toolhead.umbilical_type = "standard"
    spec.toolhead.umbilical_support = "none"
    spec.toolhead.conduit_sim_mode = "detailed"

    is_native_cpap = bool(TOOLHEAD_CPAP_INLET_CATALOG.get(pid, {}).get("is_native_cpap", False))
    spec.toolhead.cpap_blower_id = "ws7040_24v"

    _, bolt_face_m = x_carriage_mount_points_m(spec)
    p0_xb = np.asarray(bolt_face_m, dtype=float) * 1000.0
    th_world = np.array([230.0, 230.0, 380.0], dtype=float)

    # 1. Check catalogs
    if pid not in TOOLHEAD_EXTRUDER_MOUNT_CATALOG:
        issues.append("missing TOOLHEAD_EXTRUDER_MOUNT_CATALOG entry")
    if pid not in TOOLHEAD_CPAP_INLET_CATALOG:
        issues.append("missing TOOLHEAD_CPAP_INLET_CATALOG entry")
    elif "inlet_from_port0_mm" not in TOOLHEAD_CPAP_INLET_CATALOG[pid]:
        issues.append("CPAP catalog missing port0-relative inlet_from_port0_mm")

    # 2. Check CPAP active vs native flag
    cpap = compute_cpap_hose_routing(spec, th_world)
    if cpap["active"] != is_native_cpap:
        issues.append(f"CPAP active={cpap['active']} != is_native_cpap={is_native_cpap}")

    # 3. Check board mount on default ('auto') with ebb36
    spec.toolhead.toolhead_board = ToolheadBoardSpec(preset_id="ebb36", mount_type="auto")
    pb_brd = resolve_probe_and_board_mounts(spec)
    ext = pb_brd["extruder"]
    bm = pb_brd["board_mount"]
    if ext["stepper_rear_face_offset_mm"] is not None:
        if bm["mount_base_offset_mm"] != ext["stepper_rear_face_offset_mm"]:
            issues.append(
                f"board mount_base {bm['mount_base_offset_mm']} != stepper_rear {ext['stepper_rear_face_offset_mm']}"
            )
    elif bm["mount_base_offset_mm"][1] < -5.0:
        issues.append(f"bowden board buried in chassis: mount_base={bm['mount_base_offset_mm']}")

    # 4. Check umbilical routing without board (default toolhead cable)
    spec_nobrd = spec.model_copy(deep=True)
    spec_nobrd.toolhead.toolhead_board = ToolheadBoardSpec(preset_id="none")
    pb_none = resolve_probe_and_board_mounts(spec_nobrd)
    umb_exit_in = (
        tuple(pb_none["extruder"]["umbilical_tie_offset_mm"])
        if pb_none["extruder"]["active"] and pb_none["extruder"].get("umbilical_tie_offset_mm")
        else None
    )
    umb = compute_umbilical_routing(
        spec_nobrd,
        th_world,
        toolhead_exit_rel_mm=umb_exit_in,
        cpap_routing=cpap if cpap["active"] else None,
    )
    if not umb["active"] or umb["arc_length_mm"] < 80.0:
        issues.append(f"umbilical inactive or degenerate arc ({umb.get('arc_length_mm')} mm)")

    # 5. Inspect baked GLB bounds & key submeshes relative to Port 0
    glb_path = TOOLHEAD_ASSETS_DIR / pid / "visual.glb"
    man_path = TOOLHEAD_ASSETS_DIR / pid / "manifest.json"
    bbox_str = "no-glb"
    submesh_lines: list[str] = []
    if glb_path.exists() and man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        p0_cad = np.asarray(man.get("port0_mm", [0.0, 0.0, 0.0]), dtype=float)
        sc = trimesh.load(str(glb_path))
        scale = 1000.0 if float(np.max(np.abs(sc.bounds))) < 2.0 else 1.0
        bmin = sc.bounds[0] * scale - p0_cad
        bmax = sc.bounds[1] * scale - p0_cad
        bbox_str = (
            f"X[{bmin[0]:5.1f},{bmax[0]:5.1f}] "
            f"Y[{bmin[1]:5.1f},{bmax[1]:5.1f}] "
            f"Z[{bmin[2]:5.1f},{bmax[2]:5.1f}]"
        )
        if verbose and isinstance(sc, trimesh.Scene):
            for name, geom in sc.geometry.items():
                nl = name.lower()
                if any(k in nl for k in SUBMESH_KEYWORDS):
                    v = geom.vertices * scale - p0_cad
                    smin, smax = v.min(axis=0), v.max(axis=0)
                    top_v = v[v[:, 2] >= smax[2] - 4.0]
                    submesh_lines.append(
                        f"    {name:30s} | p0: X[{smin[0]:5.1f},{smax[0]:5.1f}] "
                        f"Y[{smin[1]:5.1f},{smax[1]:5.1f}] Z[{smin[2]:5.1f},{smax[2]:5.1f}] "
                        f"| top=({top_v[:,0].mean():5.1f},{top_v[:,1].mean():5.1f},{smax[2]:5.1f})"
                    )

    u_exit_p0 = (np.asarray(umb["anchors_mm"]["toolhead_exit_mm"]) - th_world - p0_xb).round(1).tolist()
    u_rel_p0 = (np.asarray(umb["anchors_mm"]["strain_relief_mm"]) - th_world - p0_xb).round(1).tolist()
    brd_p0 = (np.asarray(bm["board_offset_mm"]) - p0_xb).round(1).tolist()
    cpap_p0 = (
        (np.asarray(cpap["anchors_mm"]["toolhead_inlet_mm"]) - th_world - p0_xb).round(1).tolist()
        if cpap["active"]
        else None
    )

    status = "PASS" if not issues else f"WARN ({len(issues)})"
    print(f"[{status:8s}] {pid:24s} | p0 GLB: {bbox_str}")
    print(
        f"           ext={ext['preset_id']:17s} integ={str(ext['has_integrated_extruder_mesh']):5s} "
        f"| brd_p0={brd_p0} | umb_exit_p0={u_exit_p0} -> relief_p0={u_rel_p0} | cpap_p0={cpap_p0}"
    )
    for line in submesh_lines:
        print(line)
    for iss in issues:
        print(f"           !! {iss}")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit toolhead board, umbilical, and CPAP CAD fitment.")
    parser.add_argument("presets", nargs="*", help="Toolhead preset IDs to audit (e.g. xol_compact)")
    parser.add_argument("--all", action="store_true", help="Audit all toolhead presets")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print key CAD submesh bounds")
    args = parser.parse_args()

    targets = list(TOOLHEAD_PRESETS.keys()) if args.all or not args.presets else list(args.presets)
    base_spec = PrinterSpec.from_yaml(ROOT / "examples" / "corexy_voron_style.yaml")

    total_issues = 0
    for pid in targets:
        total_issues += len(audit_toolhead(pid, base_spec, verbose=args.verbose or len(targets) == 1))
    print(f"\nSummary: audited {len(targets)} toolhead(s), {total_issues} issue(s).")
    return 1 if total_issues else 0


if __name__ == "__main__":
    raise SystemExit(main())

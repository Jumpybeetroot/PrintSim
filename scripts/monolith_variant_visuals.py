#!/usr/bin/env python3
"""Rewrite the visual meshes of the Monolith variant stations without re-running their FE bake.

Reads each station's STEP, adds the V2 front mounts' frame screws as the bake does, and writes
``visual.glb`` at ``bake_monolith_gantry_variants.VISUAL_MAX_TRIANGLES``; updates only the manifest's
``visual_triangles`` / ``visual_bytes``. ``superelement.npz`` and every stiffness, mass and port value
stay as baked.

    uv run python scripts/monolith_variant_visuals.py [--match REGEX]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "cad_recipes"))


def main() -> None:
    import build123d as b3d

    import bake_monolith_gantry_variants as B
    from printsim.cad_assets.registry import ASSETS_ROOT

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--match", default="")
    args = ap.parse_args()
    for v in B.all_variants():
        if args.match and not re.search(args.match, v.asset_id):
            continue
        d = ASSETS_ROOT / "gantry_brackets" / v.asset_id
        man_p = d / "manifest.json"
        if not man_p.exists():
            print(f"{v.asset_id}: not baked, skipped", flush=True)
            continue
        pairs = list(B._walk_named_solids(b3d.import_step(str(v.step))))
        B.add_missing_frame_screws(v, pairs, [])
        tris, nbytes = B.write_visual(v, pairs, d / "visual.glb")
        man = json.loads(man_p.read_text())
        man["visual_triangles"], man["visual_bytes"] = int(tris), int(nbytes)
        man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
        print(f"{v.asset_id}: {tris} triangles, {nbytes / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()

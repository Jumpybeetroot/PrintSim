# Workflow: Add or Change a CAD Hardware Asset

Follow this when you bake a new toolhead, hotend, gantry bracket, carriage or brace, re-bake an
existing one, or edit a port datum or a `TOOLHEAD_PRESETS` entry. It is written for any agent
(Claude Code, Antigravity) and for people. Every step ends in a command whose exit code or
output tells you whether you may continue. Do not skip ahead on a failure and do not ask the
user to look at something a command can check.

Background and the reasons behind each rule: `docs/CAD_AND_FEA_PITFALLS.md` (§1–§2 baking,
§4E viewport placement, §6 asset contracts, §6A offset convention, §7 physics invariants).

## Conventions you must know first

- **Axes, everywhere:** `+X` right, `−Y` front (toward the build plate), `+Z` up. Millimetres in
  manifests and presets, metres in `visual.glb`.
- **Hotends and braced assemblies:** Port 0 at the origin on the top mounting flange. Port 1 is
  the nozzle tip, straight down `−Z`, and the lowest point of the mesh.
- **Toolheads:** Port 0 at the origin on the carriage bolt face. Port 1 is the hotend seat, on
  the `−Y` side. The body is symmetric about `X = 0`.
- **Left/right stations:** bake `*_left` and `*_right` as a pair that mirrors about `X`.
- **Preset offsets** (`cog_offset_mm`, `nozzle_offset_mm`): measured from the **X-beam
  centreline** on the reference mounting, a 20 mm beam with a front MGN12H, whose bolt face is at
  `(0, −23, 0)`. For a front-carriage toolhead:
  `nozzle_offset_mm = (0, −23, 0) + port1_mm + (0, 0, −hotend length)`.
  A top-carriage toolhead (`offset_datum_rail_mount: top`) uses a bolt face at `(0, 0, +20)`.
- **No per-asset code in the Studio.** Placement data goes in the asset's `manifest.json`
  (`port0_mm`, `port1_mm`, optional `hotend_seat`, optional `standalone_hotend_yaw_deg`). Never
  add an asset id or a coordinate to `web/src/components/PrinterViewport.tsx`.

## Steps

### 1. Inspect the source CAD

```bash
uv run printsim cad inspect path/to/source.step
```

Check the solid and shell counts (a zero-thickness "integration" shell bakes wrong), the
bounding box in millimetres, and the suggested port faces. Stop if the part is in the wrong
units or is a keep-out envelope rather than real geometry (§1B, §1E).

When the source CAD lives in **Onshape**, inspect it directly via the `onshape` MCP server before
exporting: use `onshape_get_document_summary` + `onshape_get_assembly` (4×4 instance transforms),
`onshape_eval_featurescript` (`qGeometry(..., GeometryType.CYLINDER)` + `evCylinder` on Part
Studios to pull exact pulley/bearing shaft axes and radii), `onshape_clearance`, and
`onshape_shaded_view` (orthographic top/front/side PNGs to `/tmp/...`) for ground-truth visual
reference, then export with `uv run printsim cad fetch-onshape --kind assemblies|partstudios`.

### 2. Bake

```bash
uv run printsim cad bake cad_recipes/<asset>.yaml
```

Exits 1 if matrix QA or an orientation, unit or datum contract fails, and prints which one.
Exit code 86 with `printsim memory cap: stopped ...` means the solve outgrew the memory cap (half of
RAM by default, `PRINTSIM_MEMORY_CAP_GB`): use a coarser mesh, not a higher cap. Run one bake or
mesh-convergence run at a time; parallel bakes of fine meshes have crashed the machine
(`docs/CAD_AND_FEA_PITFALLS.md` §1K).
Fix the recipe (transform, port selectors) and bake again. Prefer a recipe in `cad_recipes/` over
an ad-hoc script; if you must script it, the script has to write the same manifest keys. A printed
assembly of several loose solids is the usual reason to script it: the recipe path fails with
`Gmsh multi-region generated 0 Tet4 elements` (§6B); copy `cad_recipes/bake_sphinx.py`.

For a printed toolhead whose bodies are screwed together, prefer the explicit bolted-assembly
bake over a fused body with a knockdown factor (§1I): copy `cad_recipes/bake_dreadnaught_explicit.py`,
give each printed body its build direction and the designer's print settings, and let it read the
screws from the CAD. Its report must show at least one screw reaching each port, with a contact
(`contacts=[...]`) as well as a shank, and list any body no screw reaches. Check each body's printed
mass against its CAD mass (a part with a thin web can lose half of itself to the mesher) and the
hotend screw count against the hotend's bolt pattern (§1I items 9-11). If the CAD has no screws for
a joint that exists, stop: do not add a connection the CAD does not show. Such a toolhead stays a fused
body, but bake it with its print structure: give the `MaterialRegion` `print_settings` and one
`PrintedPart` per printed solid with its build direction (copy `bake_dragon_burner` in
`cad_recipes/bake_toolheads_cal02.py`); the builder then applies no infill factor to it. A part you
reconstruct because the CAD lacks it (a carriage plate) must stay out of the rail block, the rail
and every CAD part: intersect it with them in the bake and fail on any overlap. For thin-walled machined or
sheet-metal bodies (walls of 1-3 mm) bake with `element="tet10"`, at two mesh sizes, one bake at a time: the
default linear elements are more than twice too stiff across such a wall (§1L). Never adjust its inputs (roughness, torque, infill law, print settings) to move
a result toward a measured machine; measurements are a check after the fact.

### 3. Gate the asset

```bash
uv run printsim check <category>/<asset_id>
```

Must exit 0 with nothing new under "Waived". The table below maps each failing check to its
cause.

### 4. Look at the review sheet

```bash
uv run printsim cad preview --asset <category>/<asset_id> -o /tmp/<asset_id>_sheet.png
```

Open the PNG. It shows front, side, top and isometric views with Port 0 (green), Port 1 (red),
the centre of mass (blue), the asset frame's zero lines and front/up labels, and one line saying
what a correct asset of that category looks like. Compare the image with that line. Needs
`matplotlib` (`uv sync --extra opt` or `--extra sections` installs it).

### 5. Wire it up

- **Toolhead:** add or update the `TOOLHEAD_PRESETS` entry in `src/printsim/schema/printer.py`
  using the formula above, then make the same change in `FALLBACK_TOOLHEAD_PRESETS` in
  `web/src/components/DesignToolheadSection.tsx` (a test compares the two).
- **Toolhead that re-seats the hotend on one nozzle height** (StealthBurner, Archetype, EVA 3:
  one printed mount per hotend, shared ducts): add
  `"hotend_seat": {"nozzle_datum_z_mm": …, "port1_z_max_mm": …}` to its manifest and use the
  datum as the preset's nozzle Z. Put the same entry in the bake's `part_recipe` when the asset
  has a bake script. A re-bake keeps a rule that is only in the manifest, and a `part_recipe`
  value wins over it. Measure the datum on a hotend solid in the STEP when there is one. Look for
  surface-only sub-assemblies too: `root.solids()` does not return them (the EVA 3 hotend).
- **Hotend that must be turned to face a toolhead feature:** add
  `"standalone_hotend_yaw_deg": {"<hotend id prefix>": 180.0}` to the *toolhead's* manifest.
- **Hotend:** add the catalog entry; new datasheet values go to PrintDB (`AGENTS.md` §2).
- **CoreXY gantry brackets (`gantry_brackets/*_front_*`, `*_rear_*`, `*_xy_*`):**
  - Confirm `pulleys` datums (`id`, `role`, `xyz_mm`, `outer_r_mm`, `pitch_r_mm`, `contact`, `plane`)
    are present in `manifest.json` (auto-extracted during bake, or refresh with
    `uv run printsim cad extract-pulleys --prefix <kit> --write`).
  - Run the 2D belt-plane GLB cross-section collision gate and inspect the zoomed 6-panel
    orthographic X-ray contact sheet PNG:
    ```bash
    uv run printsim cad check-belts examples/<printer>.yaml --xray-out /tmp/belt_xray_<kit>.png
    ```
    Must exit 0 (zero pulley core clips, zero bracket-wall clips, valid wrap angles, and
    `< 0.05 mm` loop-length spread across the bed). Open the X-ray PNG to verify every corner and
    XY-joint before moving to Studio (`docs/CAD_AND_FEA_PITFALLS.md` §8).

### 6. Gate everything

```bash
uv run printsim check --physics
```

Runs every asset, every preset and the physics invariants on every example (about 20 s). Must
exit 0. If you added an example spec, `uv run printsim check path/to/spec.yaml` checks it alone.

### 7. Check what the Studio draws

With `uv run printsim serve --reload` running and a Studio tab open on a printer that uses the
asset, in Assembly view:

```bash
uv run printsim studio-state --json
```

`scene_check.status` must be `pass`. `fail` names the datum that is off and by how much;
`not_applicable` means the asset is not a CAD toolhead on a front or top carriage, or the view is
exploded. Switch to the FEA view as well: there the check is that the toolhead's bolt face stays on
the carriage block (`carriage_bolt_face_gap_mm`). If you cannot open a browser tab, say so in your report instead of claiming this step.

### 8. Tests and accuracy

```bash
uv run pytest tests/test_asset_contracts.py tests/test_toolhead_carriage_pivot.py tests/test_physics_invariants.py -q --tb=short
uv run pytest -n auto -q --tb=short
uv run printsim shaper-benchmark --compare data/touchstones/shaper_baseline.json --max-regression-pp 0.3
```

The last command exits 1 if accuracy against the measured machines fell more than 0.3 points
behind the tracked baseline. Do not refresh a baseline with `--save` to make it pass; report the
regression.

### 9. Independent review

Hand the asset to the `asset-reviewer` agent (`docs/workflows/review-cad-asset.md`). Give it only
the asset id. Do not tell it what you expect it to find. Its verdict goes in your report as
written, including a FAIL.

### 10. Report

State, with the command output: the gate verdict, the scene check result or that you could not
run it, the benchmark delta, the reviewer's verdict, and anything you waived and why.

## When a check fails

| Check | Usual cause | Fix |
|---|---|---|
| `manifest_identity` | Bundle copied from another asset | Re-bake; never copy a bundle folder |
| `glb_units_mm_scale` | GLB exported in mm | Export in metres (the baker does this) |
| `datums_inside_visual_bbox` | Visual and FEA meshes in different frames or axis orders | Apply the same recipe transform to both |
| `hotend_axis_points_down` | Hotend upside down or on its side | Fix the recipe rotation so the nozzle is at `−Z` |
| `hotend_nozzle_is_lowest_point` | Port 1 picked on the heater block, or a visual part (sock, shield) drawn past the nozzle | `uv run printsim cad parts <category>/<asset_id>` shows which; select the nozzle tip face for Port 1, or trim the visual part |
| `hotend_mass_near_catalog` | Wrong solids or material in the bake, or a wrong catalog mass | Compare the manifest `subparts` masses with the real components |
| `toolhead_nozzle_in_front`, `toolhead_body_in_front` | Toolhead rotated 180° about Z | Rotate the recipe transform |
| `toolhead_body_in_front` alone, on a body that wraps the X beam | Port 1 is behind the face, or the visual mesh stops short of the beam's rear face (33 mm behind the bolt face) | Check Port 1 and that the visual holds every printed part; a real wrap-around body passes without a waiver (§6B) |
| `toolhead_lateral_symmetry` | Toolhead rotated 90° about Z, or origin off the centre plane | Fix rotation or origin |
| `mirror_pair_*` | Right station is a copy of the left, or port selections differ | Bake each side from its own CAD in assembled coordinates |
| `matrix_health` | Port patches overlap or are rank deficient | Select disjoint planar bolt pads (§1G) |
| `preset_nozzle_xy_matches_cad_port1` | Preset measured from the carriage, not the X-beam centreline | Recompute with the formula above |
| `preset_nozzle_clears_carriage_face` | Same, on a preset with no CAD | Shift by the distance from its origin to the beam axis. An underslung hotend (CAD Port 1 at least 13.5 mm below Port 0 and less than 5 mm in front of it) passes on its own; if it fails, Port 1 is not on the hotend seat |
| `preset_nozzle_z_matches_hotend_seat` | Preset ignores the toolhead's fixed nozzle datum | Use the manifest's datum |
| `preset_nozzle_z_implies_real_hotend` | Port 1 above the real hotend seat, or preset nozzle too low | Check Port 1 against the STEP |
| `drawn_nozzle_matches_solved_nozzle` | Studio and solver disagree on where the nozzle is | Fix whichever of preset, Port 1 or hotend length is wrong |
| `elements_rigid_body_invariant` | A spring or superelement between separated nodes without rigid arms | §4C-2 |
| `stiffness_positive_definite` | Floating node or mechanism | Connect or constrain it |
| stale waiver | You fixed something that was waived | Delete that entry from `contract_waivers.yaml` |

## Waivers

`src/printsim/cad_assets/contract_waivers.yaml` exists for failures that predate the gate and for
mismatches a person has accepted. Do not add one to get your asset through. If a check is wrong
for a legitimate asset, stop and tell the user: the check needs fixing, not waiving.

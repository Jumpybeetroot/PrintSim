# Workflow: Independent Review of a CAD Hardware Asset

You are reviewing an asset someone else baked. You are given an asset as `category/asset_id` and
nothing else. Form your own view from the artifacts; do not ask what the author expected.

Review only. Do not edit files, re-bake, change presets or add waivers.

## 1. Collect the evidence yourself

```bash
uv run printsim check <category>/<asset_id> --json --all
uv run printsim cad preview --asset <category>/<asset_id> -o /tmp/review_<asset_id>.png
uv run printsim cad parts <category>/<asset_id> --json
cat src/printsim/assets/hardware/<category>/<asset_id>/manifest.json
```

`--all` makes the gate list passed checks too; without it only failed and waived ones appear.
`cad parts` lists each named sub-mesh with its extents and how far it reaches below Port 1 or
above Port 0.

Open the PNG and look at it. If the preview cannot be rendered (it needs `matplotlib`), say so
and review from the gate output and manifest only; do not describe an image you did not see.

## 2. Judge the image against the convention

Axes: `+X` right, `−Y` front, `+Z` up. The yellow dotted lines are the asset frame's zero lines.
Markers: green P0, red P1, blue CoG. When two datums are within a few millimetres their labels
overprint in one view; read them from another. The sheet is drawn from a decimated preview
mesh, so the header dimensions can differ from the gate's bounding box by a millimetre or two.
That is not a frame error; the gate's numbers are the exact ones.

**Hotends and braced assemblies**
- Green P0 on the dotted cross, on the top mounting flange.
- Red P1 directly below P0, at the very bottom of the mesh. If mesh continues below P1,
  something is wrong, and `cad parts` says what: if the nozzle sub-mesh itself reaches below
  P1, the port is short of the tip (an FEA defect); if the nozzle ends at P1 and another part
  (sock, shield, fan duct) reaches further, the visual carries extra geometry (a drawing defect).
  Report which.
- Blue CoG within a few millimetres of the axis between them (the gate allows 5 mm; an offset
  heater block legitimately pulls it a millimetre or two off).
- In the top view the three markers coincide for a hotend, so read P0 from the front and side
  views.
- It looks like a hotend standing upright: heatsink at the top, nozzle at the bottom.

**Toolheads**
- Green P0 on the dotted cross, on a flat face that would bolt to the carriage.
- In the side view the red P1, the blue CoG and the bulk of the body (gears, fans, faceplate)
  are to the left of the vertical dotted line (the front, `−Y`). Carriage wrap, belt wings and
  a rear board mount may reach up to about 40 mm to the right of it; shipped front-hanging
  toolheads range from 6 to 40 mm.
- The one exception is a body that wraps the X beam (Sphinx tLW: extruder plate over the beam,
  CPAP duct behind it). Accept the CoG and part of the body to the right of the line only if you
  see all of this yourself: P1 is still left of the line; the body reaches in front of P1 and
  encloses it; the mesh reaches at least 33 mm right of the line (the rear face of a 20 mm beam
  behind a front MGN12H); between the bolt face and that rear part there is an empty channel,
  about 27 mm tall behind the face for the carriage block and 20 mm tall for the beam, with the
  body passing over and under it; and the CoG is left of 33 mm. The side view shows the channel
  when it runs the full width; if it does not, cut a section of `visual.glb`. A body that is
  solid behind the line, or whose CoG is right of 33 mm, is a rotated or mis-framed toolhead,
  not a wrap-around one. When the exception applies, the gate's `toolhead_body_in_front` entry
  lists `visual_bbox_y_mm` and `beam_rear_face_y_mm`; quote them.
- In the front view the body is symmetric about the vertical dotted line.
- The fan ducts are at the bottom; the extruder or motor at the top. A toolhead asset contains
  no hotend, so no nozzle is drawn.
- P1 is the hotend's top seat, not the nozzle tip: expect it inside the body, above the duct
  outlets, on the centre plane, where a hotend would bolt in. Not in mid-air and not on an outer
  wall. The sheet cannot always settle this; `cad parts` gives the extents of the mount plate
  and the parts around it.

**Gantry brackets, Z stations, carriages**
- P0 and P1 lie on two distinct bolted faces of the part.
- For a `*_left` or `*_right` station, render its partner too and confirm the two are mirror
  images about `X`, not copies.

**Any asset**
- Dimensions in the header are plausible in millimetres for that kind of part.
- No part of the mesh is obviously missing, doubled or detached.

## 3. Cross-check the numbers

- The gate must report no unwaived failure for this asset. A waived failure is still a finding:
  quote its reason and its `status`. A waiver marked `untriaged` on something section 2 covers
  is a FAIL, not a pass with a footnote.
- `mass_kg` agrees with the mass the project declares for the part: for a hotend, `mass_g` in
  `HOTEND_CATALOG` (`src/printsim/schema/printer.py`); for a toolhead, the bare CAD chassis must
  weigh less than the preset's `total_mass_g`. Per-subpart masses are in the manifest's
  `subparts`; a single subpart far heavier than the real component points at a wrong material or
  a solid meshed where the real part is hollow.
- For a toolhead, the preset's nozzle sits on the CAD hotend axis: the asset-targeted gate run
  above already includes the target `presets/toolheads/<id>`, and with `--all` it lists
  `preset_nozzle_xy_matches_cad_port1` there.

## 4. Report

Reply with exactly this structure:

```
VERDICT: PASS | FAIL | CANNOT REVIEW
Asset: <category>/<asset_id>
Gate: <passed, failed and waived checks, verbatim ids; waived ones with their status>
Image: <what you saw in each view that bears on orientation, or "not rendered: <why>">
Findings:
- <each problem: what, where in which view or which number, and how large>
Not checked: <anything you could not verify>
```

Say FAIL if anything in section 2 or 3 is wrong, even if the gate passed: the gate cannot see
everything. Say CANNOT REVIEW rather than PASS if you could not look at the image.

# Toolhead Board, Umbilical & CPAP Fitment Playbook

Use this playbook whenever auditing, adding, or fixing a toolhead's **extruder/board mount**, **umbilical cable & strain relief**, or **CPAP hose inlet** in PrintSim.

---

## 1. Fast Automated 5-Step Procedure (Per Toolhead)

### Step 1 — Run the Zero-LLM CAD Conduit Audit
Inspect the toolhead's baked GLB submeshes and catalog datums in Port-0 coordinates first (takes ~2 s, zero guessing):

```bash
uv run python scripts/audit_toolhead_conduits.py <toolhead_preset_id> --verbose
# Or check all 18 toolheads at once:
uv run python scripts/audit_toolhead_conduits.py --all
```

Record the exact **Port-0–relative** coordinates (`mm`) from the GLB submeshes:
- **Extruder mount pad / integrated stepper rear face**: `mount_pad_from_port0_mm` or `integrated_stepper_rear_from_port0_mm` (or `bowden_board_mount_from_port0_mm` for remote-Bowden toolheads). For side-facing integrated NEMA14 motors (e.g., Archetype Breakneck Sherpa Micro facing `-X`), also set `"integrated_stepper_yaw_deg": 90.0` so `resolve_probe_and_board_mounts()` and `PrinterViewport.tsx` rotate the board/standoff mount flush onto the actual motor face.
- **Integrated extruder check**: If the toolhead GLB already includes an extruder/motor mesh (e.g. `cw2_motor`, `xol_motor`, `arch_motor`, `eva3_extruder`, `vz_printhead` `component25`), set `"has_integrated_extruder_mesh": True` in `TOOLHEAD_EXTRUDER_MOUNT_CATALOG` so an external extruder GLB is never double-rendered.
- **Umbilical gland & strain-relief tower**: Measure both the cable exit/gland center (`p_exit`) and the top of the strain-relief post/tower (`p_relief`).
  - **Exact tangent clearance rule**: For an `8 mm` OD umbilical (`4 mm` radius) sitting in front of a vertical strain-relief tower whose front face is at `Y_tower`:
    - Set `Y_cable = Y_tower - 2.7 .. 3.0 mm` (so the cable kisses the tower cleanly with `0 mm` gap and `0 mm` clipping).
    - Seat `Z_exit` **2–3 mm inside** the cable gland/housing top so the bottom of the cable never floats.
- **CPAP inlet**:
  - If the toolhead is **NOT** a native CPAP toolhead, keep `"is_native_cpap": False` in `TOOLHEAD_CPAP_INLET_CATALOG` — `compute_cpap_hose_routing()` automatically keeps CPAP inactive on known non-CPAP toolheads, and `DesignToolheadSection.tsx` resets `cpap_blower_id = "none"` when switching presets.
  - If it **IS** a native CPAP toolhead, measure the circular duct/spout opening center directly from the baked GLB and store it as `inlet_from_port0_mm` (never hardcoded X-beam coordinates, so top-rail and front-rail builds stay locked to the port).

### Step 2 — Update Catalog Datums (Backend Single Source of Truth)
Update only the relevant catalog entries — never hardcode per-toolhead coordinates in `PrinterViewport.tsx`:
- `TOOLHEAD_EXTRUDER_MOUNT_CATALOG` in `src/printsim/schema/printer.py`
- `TOOLHEAD_UMBILICAL_CONNECTION_CATALOG` in `src/printsim/schema/printer.py`
- `TOOLHEAD_CPAP_INLET_CATALOG` in `src/printsim/schema/printer.py`
- Any special integrated strain-relief drop offset in `compute_umbilical_routing()` (`src/printsim/fea/components.py`) and `resolve_probe_and_board_mounts()` (`src/printsim/geometry/_builder_toolhead.py`).

### Step 3 — Push to Live Studio & Visually Verify Across Views
Push the toolhead to the connected live Studio tab and inspect **both** static and animated modes:

1. Push toolhead via `update_live_studio(overrides={"toolhead.preset_id": "<preset_id>"})`.
2. Check **Assembly** view (rest pose): confirm zero gaps, zero clipping on board, extruder, zip-ties/gland, strain relief, and CPAP collar.
3. Check **FEA Stress (with Motion Amp)** AND **Modal** view using a **2-frame capture** (`capture_studio_viewport(frames=2, delay_ms=280)`):
   - Confirm the cable, zip-ties/straps, gland, strain-relief tower, and CPAP collar **all move as one rigid unit** with the elastically flexing toolhead body (`deformBodyMesh`).
   - Confirm zero inside-out tube shading, zero faceted bends, and zero floating/drifting rings.
4. Test with a toolhead board enabled (`ebb36`, `nitehawk_36`, or `nitehawk_sb` for StealthBurner) and with `umbilical_entry_wall` / `cpap_entry_wall` moved (e.g. `rear_center`, `top_rear`, `left_side`).

### Step 4 — Verify Tests & Build
```bash
uv run pytest tests/test_toolhead_board_and_issues.py tests/test_wasm_dispatch.py -q --tb=short
npm run build --prefix web          # only when web/ files changed
uv run printsim check               # CAD asset contract gate
```

---

## 2. Hard-Won 3D Viewport & Physics Invariants (Never Regress)

1. **Pin animated conduits to `bodyPinAnchor`, NOT `cogGroup`**:
   In `PrinterViewport.tsx`, `cogGroup` (`modalCogMarker`) only gets the Stage 1 rail-bearing tilt (`tmpRailQuat`), while `cadToolhead` inside it is deformed per-vertex by `deformBodyMesh()` (`tmpCollarWorldPos` / `tmpCollarWorldQuat`). All animated umbilical cables, zip-tie straps, CPAP hoses, and CPAP collars MUST pin to `bodyPinAnchor` (`stateRef.current.modalBodyAnchor`), which tracks `tmpCollarWorldPos` / `tmpCollarWorldQuat` 1:1 every frame.
2. **Keep `softBodyCable.ts` outward tube winding (`-Math.cos(ang)`)**:
   Three.js `TubeGeometry` constructs rings with `-Math.cos(v) * N + Math.sin(v) * B`. Using `+Math.cos` inverts triangle winding so front faces are back-face culled (rendering only the inside back wall and creating a view-angle-dependent clipping illusion). Always update the `normal` attribute alongside `position`.
3. **Pass undeformed `restCurvePtsForPin` to `createSoftBodyCable`**:
   Never pass already-statically-deformed `curvePts` into `createSoftBodyCable`, or static FEA deflection gets baked in twice.
4. **Keep `tieRings` in world space on the live Catmull-Rom centerline**:
   `umbMesh`, `suspClipRingMesh`, and `tieGrp` all live in the same world-space `group`. In `stepSoftBodyCable`, `tieRings` update directly from the live Catmull-Rom centerline (zero `worldToLocal` drift, zero bow mismatch between the 25-node live spline and static spline).
5. **Lock rigid strain-relief nodes completely (`w0 = 0`)**:
   When `rigidPinOffsets` is active (`hasRigidPin`), Verlet integration (`freeStartIdx`), distance weights (`w0 = 0`), and bending loops (`bendStartIdx`) MUST start at `mastEndIdx + 1` so the clamped section along the strain-relief post never drifts off the tower.
6. **Cap gravity sag on overhead entries (`top_center` / `top_rear`)**:
   When routing upward to a top-panel bulkhead, keep `eff_sag_mm <= 8 mm` and Hermite tangent scales in `0.46–0.74 × chord` to prevent mid-span S-dip plateaus and exit kinks.
7. **Outside-frame entry points (tall toppers / external mounts)**:
   `resolve_conduit_frame_entry()` allows `X/Y` up to `±500 mm` outside the bare frame and `Z` up to `fh + 600 mm` (UI inputs `±600 mm`), and `compute_cpap_hose_routing()` / `compute_umbilical_routing()` automatically lift ceiling clamps and suppress spurious panel-rub warnings on panels the user intentionally routed beyond.
8. **Integrated CAD strain-relief cantilever flex**:
   Any integrated strain-relief post (`||strain_relief_mm - toolhead_exit_mm|| >= 10 mm`) without a separate board-mount flex mast automatically captures sparse post vertices along `[toolhead_exit_mm → strain_relief_mm]` (`additive: true` in `softBodyCable.ts`) so the printed post bends elastically as an Euler-Bernoulli cantilever on top of `deformBodyMesh` when pulled by the umbilical in Modal, FEA Stress (Motion Amp), and static FEA Stress views.
9. **Keep `activeBoardObj` at identity rest rotation (`mount_yaw_deg` on inner child group)**:
   For side-facing integrated extruders (e.g., Archetype Breakneck Sherpa Micro with `integrated_stepper_yaw_deg = 90.0`), apply `mount_yaw_deg` to an inner child group inside `boardWrap`/`boardGrp` while keeping `activeBoardObj` unrotated. Otherwise `localToWorld` double-rotates world-space `pinLocalOffset`, `mastNodeOffsets`, `rigidPinOffsets`, and `thGland` by another `90°` during animation.
10. **CPAP hose is free by default unless `cpap_support` is set**:
    `toolhead.cpap_support` defaults to `"none"` (free unconstrained hose: no forced umbilical spine clips, relaxed gravity drape, softened `freeMode` XPBD soft-body sway). Co-routing (`coroute_umbilical`) or overhead suspension (`badge_retractor`, `bungee_cord`, `flex_boom` with movable `cpap_suspension_offset_mm`) activates only when selected.

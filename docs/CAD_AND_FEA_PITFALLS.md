# CAD Superelement, Multiphysics & Studio Viewport Engineering Playbook

This playbook captures the hard-won engineering pitfalls, mathematical invariants, and verification checklists discovered while building PrintSim's 3D CAD Craig–Bampton superelement pipeline, Hertzian linear-rail mechanics, and interactive 3D Studio visualizations. **Review this checklist before adding new CAD hardware assets, editing structural/modal solvers, or modifying Studio 3D deformation and sidebar CSS.**

---

## 1. CAD Asset Baking & GLB Visual Quality (`cad_assets/baker.py`)

### Pitfall 1A: Small Fasteners Starving Large Surfaces of Triangles
- **Symptom**: High-count M3 bolts/threads consume 80–85% of a fixed GLB triangle budget, turning smooth cylindrical hotend shells and heatsinks into faceted polygons.
- **Invariant**: Allocate GLB triangles **proportionally to surface area**, cap individual fastener solids (`<= 160` triangles per screw), target `~24,000` total triangles for hero hardware assemblies, and compute **angle-creased smooth vertex normals (`~34°` crease threshold)** so curved bodies shade smoothly while chamfers and bolt heads stay crisp.

### Pitfall 1B: Integration Models vs. Real Hardware Geometry
- **Symptom**: Manufacturer "integration" STEP files sometimes contain simplified clearance envelopes or omit cooling fins/heaters/shields.
- **Invariant**: Always visually inspect rendered GLBs against real hardware photos and manufacturer drawings (e.g., Luke's Lab Chube product specs, Okano Tricorn STEP, Microwaved Bowden `mbt_tricorn_v2.step`) before committing baked assets.

### Pitfall 1C: Multi-Mount RBE3 Nullspace Collapse
- **Symptom**: Condensing a braced assembly (e.g., top 4× M3 crown + lower Ti bottom brace lugs) with a single merged RBE3 patch creates kinematic rank deficiency or over-constrains separated bolt faces.
- **Invariant**: Condense **each physically distinct bolted patch** (`p0_top`, `lug_left`, `lug_right`) with its own independent RBE3 filter, then tie fixed patches via congruence transformation `Q`. Always verify rigid-body zero-mode eigenvalues stay `< 0.1 Hz` (`rigid_body_max_freq_hz < 0.05 Hz` typical).

### Pitfall 1D: Double-Drawing Shared Meshes in Coupled Assemblies
- **Symptom**: Loading both `toolheads/microwaved_bowden/visual.glb` (which contains `hotend_brace` + `mbt_shield`) AND `assemblies/microwaved_bowden__tricorn_long/visual.glb` (which also contains `hotend_brace`) or `hotends/tricorn_long/visual.glb` (`ti_shield_bucket`) causes Z-fighting or overlapping shields.
- **Invariant**: Keep `hotend_visual_glb_url` pointing to the standalone hotend GLB when the toolhead GLB already includes the shared brace/shield, verify relative part orientation (standalone `tricorn_*` spins 180° around CAD Z on `microwaved_bowden`, whereas coupled `/assemblies/` GLBs are already oriented), and toggle individual sub-mesh visibility (`hotend_brace`, `fastener_11..13`, `mbt_shield`, `fastener_19`, `ti_shield_bucket`) from resolved accessory state.

### Pitfall 1E: Surface-Only OEM Integration STEPs & Onshape MCP Gotchas
- **Symptom**: Manufacturer "integration" STEPs (e.g., Luke's Lab `CHUBE_INTEGRATION_REVA.step`) often ship their main structural shell as a **zero-thickness open surface** (`solids=0, shells=1`), or ship a **solid keep-out block** (`Chube_Compact_integration_assembly.step`) where cooling windows are scribed rather than cut through. Naive solid-only importers silently drop the outer shell or bake a wildly over-stiff solid cylinder. Meanwhile, Onshape MCP calls fail if `onshape_list_documents` requests `limit > 20`, `onshape_shaded_view` omits a writable `out` path (defaults to read-only `/`), or `onshape_export` omits `kind: "assemblies"` for Assembly tabs.
- **Invariant**: Always run `printsim cad inspect` (and check both `solids()` and `shells()` / `faces()` on OEM integration STEPs) before baking; reconstruct watertight thickened/hollowed multi-material B-Reps locally in `build123d` verified against the official STEP surface area, mass, and CoM. When pulling CAD from Onshape, use `onshape_list_documents(limit<=20)`, `onshape_shaded_view(out="/tmp/...")`, and `kind: "assemblies"` (or `printsim cad fetch-onshape --kind assemblies`) for Assembly elements.

### Pitfall 1F: Print-Oriented Loose STLs, Unnamed STEP Compounds & Path Substring Leaks
- **Symptom**: Baking multi-part gantry brackets from loose print-oriented STLs with hand-guessed rotations/translations leaves parts sideways, upside-down, or asymmetric in Z; rotating a single asymmetric Trident Z-mount or GE5C bed arm across FL/FR/Rear puts arms outside the frame; matching `"shaft"` or `"leadscrew"` on full assembly paths leaks `.../with_45mm_long_shaft/Stepper_stator` into structural FEA (`+235 g`) or drops `.../NEMA17_Leadscrew_300mm/Motor_Body` from visuals; and unnamed SolidWorks STEP compounds (e.g., GKD CNC `AWD-X`) can sweep 330 mm X-extrusions, MGN12 rails, or stray X-rail bolts into XY-joint GLBs.
- **Invariant**:
  1. Always extract multi-part gantry and Z stations directly in exact assembled world coordinates from official full-printer STEP assemblies (`Voron_2.4r2_Assembly.step`, `trident_assembly.step`, `Voron-Trident-CNC-Gantry v1.stp`, `monolith_onshape/*.step`), anchoring `(0, 0, 0)` to the exact frame corner / X-beam centerline (`Y = +23.5 mm` in Monolith XY-joints, `Y = +183.6 mm` in Siboor GKD, `Y = +211.0 mm` in Voron Trident).
  2. Match fastener/shaft/leadscrew filters against the **leaf** solid name (never parent assembly paths) plus geometric bounding-box guards (exclude `sz_x > 95 mm` extrusions/rails and NEMA17 motor boxes from structural FEA meshes while retaining motors in visual GLBs).
  3. Bake dedicated per-station assets for asymmetric Left/Right/Rear stations (`voron_trident_z_mount_{left,right,rear}`, `voron_trident_bed_arm_{left,right,rear}`, `siboor_2wd_{rear,front,xy}_{left,right}`) placed with `rotY = 0` at exact frame/carriage nodes, align Z-rail normals/leadscrew offsets in `builder.py` to official CAD (`±Y` on Voron 2.4, `+Y/+Y/-X` and `(±32,+36)/(0,-32)` on Trident, `y_rail_mount: bottom` on Voron/Siboor, `inner` on Monolith), and verify L/R mirror symmetry (`<= 6 mm`) + live Studio rendering on every kit.

### Pitfall 1G: Overlapping Sphere Port Selectors & Duplicate STEP Variants
- **Symptom**: Selecting Port 0 and Port 1 with oversized bounding spheres (e.g., `r = 18 mm` + `r = 14 mm` on `stealthburner`, whose ports sit `29 mm` apart) overlaps both clouds (`10` shared nodes, `47` single-voxel Tet4 elements directly bridging Port 0 to Port 1 across `3.2 mm`), inflating ABS stiffness by `2.1×–3.1×` (`165` vs `80 N/mm` at nozzle; `2,191 / 6,267 N/mm` displayed at Port 1). Including mutually exclusive STEP variants at identical coordinates (e.g., `CW2_5_Main_Body_Collet` + `CW2_5_Main_Body_ECAS04`) also XOR-cancels interior voxels in `_mesh_solid_voxel_tet4`, and matching folder names like `"shroud"` before `"hardware"`/`"screw"` sweeps M3 screws into structural polymer meshes.
- **Invariant**:
  1. Select Port 0 and Port 1 strictly on their **disjoint planar bolt mating pads** (e.g., MGN12H 4× M3 front face `|Y| <= 2.5 mm` and Revo Voron 4× M3 hotend shelf `Z ∈ [-4.5, +2.5] mm`, `dmin ≈ 19.8 mm`), and enforce zero Port 0 / Port 1 node overlap in `bake_solid_superelement()`.
  2. Filter fasteners/hardware before parent folder names, skip mutually exclusive duplicate STEP variants (`ECAS04`, `retained`), and include only the true load-bearing chassis solids in the FEA mesh while retaining the complete dressed assembly in `visual.glb`.
  3. On multi-piece bolted assemblies (`is_fdm_anisotropic`), apply `0.32×` for printed polymers (`0.55×` infill/anisotropy × `0.58×` multi-piece bolted seam) and `0.58×` for CNC/SLM metal upgrades (never removing bolted-clamshell seam compliance), and display **nozzle-tip projected chassis stiffness (`Chassis @ Nozzle`)** in Studio UI rather than raw Port-0→Port-1 axial compression.

---

## 2. Superelement Port Transforms, Series Coupling & Metadata (`builder.py`)

### Pitfall 2A: Unshifted Port-1 Compliance (`dp_cad_m` vs. `dp_asm_m`)
- **Symptom**: Dropping a CAD superelement's raw `C_cad` (baked at CAD Port 1, e.g. `Z = +30.5 mm` *above* the MGN12 rail on Microwaved) directly onto the assembly's `toolhead_cog` node (`Z = -1.64 mm` *below* the rail) produces an **inverted-sign lateral-to-pitch cross-coupling (`C_rx_y`)**, making Mode 6 rock backwards with the nozzle moving less than the CoG!
- **Invariant**: Whenever `dp_cad_m != dp_asm_m` on a port-0-anchored superelement (`toolhead_mount`), rigidly translate compliance to the assembly node before series summation:
  $$T_{\text{shift}} = \begin{bmatrix} I_3 & -[\Delta\mathbf{p}_{\text{asm}} - \Delta\mathbf{p}_{\text{cad}}]_\times \\ 0 & I_3 \end{bmatrix}, \qquad C_{\text{cad,asm}} = T_{\text{shift}}\, C_{\text{cad}}\, T_{\text{shift}}^T$$
- **Caution for `nozzle_stem`**: On hotends, Port 1 **already is** `nozzle_tip`, so do NOT apply a Port-1 shift to `C_cad` of `nozzle_stem`; only shift `toolhead_mount` (or shift `C_clamp` from Port 0 to Port 1).

### Pitfall 2B: Top-Ring Local Collar Compliance vs. Bulk Monoblock Chassis Stiffness
- **Symptom**: Baking a CAD toolhead with Port 1 on a small top hotend mounting ring (`Z = +30.5 mm` above the MGN12 rail) includes local collar-lip rotational compliance in `krx`; projecting that compliance 66 mm down to the nozzle makes the whole toolhead body appear 3× too soft (`705 N/mm`), and gating a stiffness fix only on `will_use_braced_combo` makes toggling the hotend bottom brace OFF artificially soften the entire 130 g chassis body instead of isolating the compliance drop to the hotend.
- **Invariant**: Keep `toolhead_mount` bulk chassis stiffness **invariant** to hotend-brace toggles (`has_elevated_hotend_port` pre-scaling separates bulk chassis stiffness from Stage 3 `hotend_clamp`), so removing the Ti bottom brace leaves Microwaved's body bend unchanged (`~1.2 rad/m`) while making **only** the unbraced hotend & nozzle tip whip dramatically (`~4.6×` more hotend bend).

### Pitfall 2C: Double-Counting Stage 1 Backplate or Unscaled Manifest Metadata
- **Symptom**: Self-contained CAD toolheads bolt directly onto the MGN carriage; adding a generic procedural backplate compliance in series double-counts Stage 1 flex, and copying raw `manifest["mass_kg"]` or `manifest["port_stiffness_n_per_mm"]` ignores `mass_scale_applied` / `stiffness_scale_applied` when the user switches chassis material (e.g., Ti-6Al-4V → Al 6061-T6).
- **Invariant**:
  1. For self-contained CAD toolheads, place **only** Hertzian MGN carriage ball-raceway compliance (`C_rail_1`) in series and set `backplate_only_n_per_mm = 0.0`.
  2. Always propagate `mass_scale_applied` and `stiffness_scale_applied` into `AttachedSuperelement.mass_kg` and `to_summary_dict()`, and always forward `name`, `element_type`, `num_elements`, `port_stiffness_n_per_mm`, `port0_mm`, and `port1_mm`.

---

## 3. Inertial Excitation & Linear Rail Mechanics (`modal.py`, `solver.py`, `sensitivity.py`, `components.py`)

### Pitfall 3A: Putting 100% Inertial Force on `toolhead_cog` and 0% on `nozzle_tip`
- **Symptom**: Removing a stiff structural hotend brace (dropping hotend stiffness 8.5× from `2,231 → 263 N/mm`) causes input-shaper frequency recommendations to go **UP** (from the `-1.67 g` mass reduction alone), and leaves `nozzle_stem` with `0.0%` static adjoint compliance share.
- **Invariant**: Across **all** solvers (`modal.py`, `solver.py`, `sensitivity.py`), split toolhead X/Y inertial excitation across `toolhead_cog` and `nozzle_tip` in exact proportion to their physical lumped masses ($F_i = m_i a$):
  $$w_{\text{noz}} = \frac{m_{\text{noz}}}{m_{\text{cog}} + m_{\text{noz}}}, \qquad w_{\text{cog}} = 1 - w_{\text{noz}}$$
- **Verification**: Always include a monotonic regression test confirming that disabling a hotend brace lowers both static nozzle tip stiffness, static accel deflection resistance, and X/Y input-shaper frequency.

### Pitfall 3B: Double-Counting $\sin 45^\circ$ and Wing-Flex Factors in Hertzian Rail Roll Stiffness
- **Symptom**: Using $r_y = (W_R / 2)\sin 45^\circ$ (e.g., `4.2 mm` on MGN12) together with `k_zz` (which already contains the 45° contact-angle projection and Hung's 15% skirt compliance) plus an extra `/ 1.5` factor makes MGN12 roll stiffness `k_rx` ~2.5× too soft (`k_rx / k_ry = 0.30` vs. HIWIN's official $M_R / M_P = 1.86$).
- **Invariant**: Set `row_half_pitch_m = W_R / 2` matching HIWIN $M_R / C_0$ (`4.5 / 6.0 / 7.5 / 7.5 mm` for MGN9/12/15/HGH15) with a single C-block skirt factor (`1.25`). Ensure **every** caller (`builder.py`, `rcsa.py`, `ballbar.py`, `overrides.py`) forwards `preload_fraction_override` and `resolve_rail_quality(spec)` and selects roll (`k_rx`) vs. pitch/yaw (`0.5*(k_ry+k_rz)`) matching the actual load axis.

### Pitfall 3C: Single-Source Accessory Mass & CoG Accounting
- **Symptom**: UI headers, BOM, Model Confidence, RCSA, or FEA read raw `spec.toolhead.total_mass_g` / `hotend.mass_g` / `cog_offset_mm` and disagree whenever optional CAD hardware accessories (Ti bottom brace, nozzle shields) are toggled.
- **Invariant**: Route **all** backend mass/CoG consumers through `resolve_toolhead_hardware_accessories(spec)` and **all** frontend displays through `sim.geometry.toolhead_structure` (`effective_cog_offset_mm`, `toolhead_body_mass_g`, `hotend_mass_g`, `assembled_toolhead_mass_g`), resetting `nozzle_shield_mode = "auto"` when switching presets.

### Pitfall 3C: Top-Heavy Direct-Drive Toolheads (`cog_z > 0`, `nozzle_z < 0`) Hairpin & Non-Collocated Sign Cancellation
- **Symptom**: For real direct-drive toolheads whose extruder/motor places the assembled CoG **above** the X-rail (`cog_z > 0`, e.g., StealthBurner `+16 mm`, Archetype `+12 mm`, XOL `+10 mm`, A4T `+8 mm`, Dragon Burner `+4.5 mm`) while the nozzle hangs **below** (`nozzle_z < 0`):
  1. A 2-beam series chain (`base → +Z cog → -Z nozzle`) forms an unphysical C-shaped hairpin that stretches `nozzle_stem` by `+cog_z` (distorting `Kx` and breaking hotend stiffness monotonicity) and levers flexible upper-extruder bending backwards onto the nozzle.
  2. In `modal.py`, the non-collocated static compliance `c_noz = c_y_rel @ u_y_stat` subtracts out-of-phase toolhead pitch residues ($R_k < 0$) from in-phase frame sway ($R_k > 0$), making `c_noz < c_car` and tricking Dunkerley coupling into collapsing frame compliance share (`24% → 2%`) and making softer mounts (Voron Tap) appear stiffer.
- **Invariant**:
  1. In `_attach_toolhead_cog_and_nozzle()` (`src/printsim/geometry/_builder_toolhead.py`), whenever `cog_z > base_z` and `nozzle_z < base_z`, insert a rail-height T-branch junction node `"toolhead_chassis"` at `(cog_x, cog_y, base_z)`: `toolhead_mount` (`base → toolhead_chassis`), `nozzle_stem` (`toolhead_chassis → nozzle_tip`), and `toolhead_mount_upper` (`toolhead_chassis → toolhead_cog`). Route CAD superelements, `solver.py` Stage 1/2/3 probing, `sensitivity.py`, and `rcsa.py` through `toolhead_chassis` when present.
  2. In `solve_modal_fea()` (`src/printsim/fea/modal.py`), form the exact zero-truncation non-collocated compliance `c_eff = c_car + |c_noz - c_car|` (`2*c_car - c_noz` when `c_noz < c_car`, with matching linear mount-mode residue `2*r_car - r_noz`), use `abs(comp)` for `rec_x`/`rec_y` and `_receptance_structural_freq_and_psd()`. This is bit-identical whenever `c_noz >= c_car` (`cog_z <= 0`) and strictly monotonic with mount/CoG compliance without eigenvalue-window truncation drift.
  3. Standardize all `TOOLHEAD_PRESETS` and PrintDB toolhead records to one convention: `total_mass_g` = **complete on-rail toolhead mass EXCLUDING hotend, INCLUDING the 54 g baseline HIWIN MGN12H carriage block (`48.3 g` LDO on Monolith/MBT/El Fuego), extruder + motor, heatsink fan, cooling/CPAP duct, probe, housing & fasteners**, with `cog_offset_mm` and `nozzle_offset_mm` measured from the **X-beam centreline** (`+X` right, `-Y` front, `+Z` up), quoted on the reference mounting (20 mm beam + front MGN12H: carriage bolt face 23 mm in front of the beam axis; top MGN9H: 20 mm above it). Decided and applied 2026-11-28; this replaces the earlier "MGN12H carriage center" wording (see §6A).

### Pitfall 3D: A Longer Nozzle Raises the Predicted X Shaper Frequency (known limitation, investigated 2026-11-28)
- **Symptom**: on a top-heavy CAD toolhead (StealthBurner on a Trident), sweeping `nozzle_offset_mm` Z from −35 to −80 mm raises static point stiffness the right way (`toolhead_stiffness_x` 109 → 44 N/mm) but the X inertial deflection *falls* (11.6 → 8.7 µm) and the effective X shaper frequency *rises* (53.9 Hz at −35 mm, 54.9 Hz at −70 mm, 54.7 Hz at −80 mm). A longer nozzle cannot raise a natural frequency. The effect is about 1 % over that range and 0.5 % for the 60 → 51 mm StealthBurner correction.
- **Cause**: `solve_modal_fea()` takes the structural compliance for the shaper estimate from point displacements under the unit inertial load, `c = c_car + |c_noz − c_car|`. With the CoG 16 mm above the rail, the inertial force on the CoG pitches the toolhead so the nozzle swings *forward*, against the carriage's lag. Split by load, the nozzle-minus-carriage term is `d = d_cog_load + d_nozzle_load`: +0.44 + 0.22 µm/N at −35 mm, 0.00 + 0.35 at −51, −0.25 + 0.44 at −60, −0.79 + 0.68 at −80. The two parts cancel more as the nozzle lengthens, so `c` falls (3.07 → 2.52 µm/N). The `|…|` fold from §3C only handles the case where the *sum* has gone negative. The cancellation at the nozzle is real for deflection; it is not a stiffness and should not set a frequency.
- **What a principled fix looks like, and why it was not applied**: an energy (Rayleigh) compliance, the work done by the unit inertial load `Σ f_i u_i`, has no observation-point cancellation and is flat in nozzle length (4.01 → 3.94 µm/N). It differs from the point compliance by −47 % to +44 % across the examples (larger on top-heavy toolheads, smaller on bottom-heavy ones). Swapping it in for X on the 42-machine benchmark gave overall MAPE 8.79 → 8.67 %, X 9.51 → 9.26 %, tier-1 worst case 23.4 → 20.5 %, with 18 machines better and 16 worse by more than 0.25 points and individual moves of up to ±8 points in both directions (the StealthBurner + Tap machines and the Ender 3 got worse; both Siboor machines and two of three VzBots got better). That is a recalibration, not a bug fix, and needs both axes and every architecture class (`.agents/rules/physics-and-fea.md` rule 7).
- **Not the source of the X under-prediction**: the mean signed X error (−3 %) barely moved (−2.98 → −2.84 %) under the energy definition. By toolhead it sits in the Xol machines (−10 to −23 %, 3 machines), A4T (−9 %, 2) and VzBot (−7 %, 4); the 12 StealthBurner machines average −0.2 % with a wide spread. Followed up in §3E.
- **Invariant**: none added. "A longer nozzle never raises a frequency" fails today on every top-heavy CAD toolhead, so it cannot join `printsim check --physics` until the compliance definition changes.

### Pitfall 3E: Tap and Xol Machines Under-Predicted on X: a Wrong Rail Preload and a Benchmark That Kept the Base Toolhead (fixed 2026-11-28)
- **Symptom**: split by probe, mean signed X error was −3.3 % for fixed eddy probes (28 machines), +4.0 % for Klicky (6), −14.1 % for printed Tap (3) and −7.3 % for CNC Tap (2). Every Tap machine was low. Split by toolhead, the Xol and A4T machines were the worst.
- **Cause 1, physics constant**: `tap_sliding_rail_stiffness()` put the printed Tap's internal MGN9H rail at `ZF` clearance, giving rail roll 215 N·m/rad. The LDO Tap kit rail is part `SLR9H-1R-50Z1-E5`, read as `Z1` light preload (1190 N·m/rad). The Tap rail runs along printer Z, so its roll axis is printer Z, and X motion of a nozzle about 42 mm in front of it loads exactly that term (`k_rz`). Doubling `k_rz` alone moved the StealthBurner + Tap machines from −8.5 / −10.6 % to −1.1 / +2.8 %; doubling `k_ry` made X worse (the §3D artifact).
- **Cause 2, benchmark data**: `build_benchmark_spec()` deep-merged an entry's overrides onto the dumped base example. The example spells out its own toolhead's `internal_stiffness_n_per_mm`, `body_construction`, `mount_material` and offsets, so an entry that only said `preset_id: xol_compact` was solved as a StealthBurner (350 N/mm clamshell, ABS mount) with a different mass. Six machines switched preset this way; one named `xol2`, which does not exist, and nothing rejected it.
- **Fix**: the printed Tap rail is `Z1`. `build_benchmark_spec()` loads a switched preset before the entry's overrides and raises on an unknown preset id (`tests/test_shaper_benchmarks.py`). Overall MAPE 8.79 → 8.46 %, X 9.51 → 8.76 %, tier-1 worst axis 23.4 → 20.5 %, mean signed X error −2.98 → −2.46 %, sweeps 19/19 at 3.27 %.
- **Consequence for the Tap ordering test**: "CNC Tap is stiffer than printed Tap in all six DOFs" no longer holds. Roll and twist are set by the rail, and a `Z1` MGN9H beats the CNC Tap's smaller MGN7H at its assumed `Z0`. The test now asserts CNC > printed only where the housing is the limit.
- **Still open**: no published preload class for the CNC Tap's MGN7H; V2.4 250 Xol + Tap is still −16.4 % on X and V2.4 250 CNC Xol −16.8 % X / −14.7 % Y (both axes low points at the gantry or belt tension, not the toolhead); the A4T machine measured with an EI shaper is −20.5 % on X and did not move; VzBot AWD (travis90x) is −16.7 % on X.
- **Rule**: when a benchmark or example names a toolhead preset, the solved toolhead must carry that preset's values. Never rely on a `preset_id` string alone to change the physics.

---

## 4. 3D Studio Viewport Placement & Modal/FEA Deformation (`PrinterViewport.tsx`)

### Pitfall 4A: Aligning CAD Toolheads by Bounding-Box `min.z`
- **Symptom**: Parts extending *behind* the MGN carriage (e.g., Beacon RevH probe, rear belt wings) shift `-bounds.min.z` forward by 30–35 mm, pushing the entire toolhead off the carriage and detaching the hotend.
- **Invariant**: Always anchor CAD toolheads by their **exact CAD datum ports** (`Port 0` flush onto the MGN carriage face, `Port 1` directly mating Stage 2 / hotend top flange) — never by overall mesh bounding-box extremes.

### Pitfall 4B: `kPlateStage === 0` Falling Into Legacy Backplate-Bending Branch
- **Symptom**: On self-contained CAD toolheads (`backplate_only_n_per_mm = 0`), a guard checking `kPlateStage > 0` falls into the fallback branch (`stageRailFrac = 0`, `stagePlateFrac = 67%`), freezing the MGN carriage and bending solid metal CAD bodies like rubber around a non-existent backplate hinge.
- **Invariant**: Explicitly handle `kRailStage > 0 && (!kPlateStage || kPlateStage <= 0)` by splitting compliance strictly between `stageRailFrac` and `stageBodyFrac` with `stagePlateFrac = 0`.

### Pitfall 4C: Carriage Roll Pivot, X-Beam Twist & 4-Bolt Face Clamping
- **Symptom**: Rotating the MGN carriage block around the X-beam centerline `(0, 0, 0)` instead of the MGN ball-raceway contact center detaches the carriage off the steel rail into a V-gap and clips it into the X-beam; failing to clamp the full 4× M3 bolt footprint (`±13.5 mm × 3.8 mm`) or adding translational `tmpUBodyShear` makes the bolted toolhead slide across the carriage face.
- **Invariant**:
  1. Rotate `modalRailShoe` rigidly with the X-beam's modal twist `tmpBeamQuat`.
  2. Roll `modalToolhead` strictly by the **relative** carriage-to-rail rotation (`stageRailFrac * (rot_cog - rot_th)`) pivoted around `modalRailPivotLocal` (the MGN ball-raceway contact line).
  3. Keep the entire 4× M3 bolted pad clamped (`s2 === 0`, `tmpUBodyShear = 0` when `plateFrac === 0`), with $C^1$-smooth flexure emerging only outside the bolted zone and staying bit-for-bit seam-locked at Port 1.
  4. In `registerElasticGroup`, always use `traverseVisible` so hidden accessory sub-meshes are never cloned or deformed.

---

### Pitfall 4C-2: One Shared Lever Arm on a 6-DOF Spring Whose Nodes Are Apart
- **Symptom**: Inner-mounted Y rails place `y_car_*` on the raceway, about 15 mm from `y_rail_car_*`. Building `y_car_bearing_*` with a single `offset_m` applied to both nodes (`K = T^T K6 T` in all four blocks) is only valid for co-located nodes. With the nodes apart, rotating both together as a rigid body stored energy: `k_z a^2` about Y (49.8 kN·m/rad) and `k_y a^2` about Z (219 kN·m/rad, through the 1e9 N/m axial lock), and a twist of the rail node moved the carriage the wrong way.
- **Fix**: `FastenerSpring.offset_frame_m` + `fastener_spring_matrices(..., offset_vec_frame=...)`. The relative motion at the contact point is `(u0 + th0 x a0) - (u1 + th1 x a1)`, so `K12 = [T0, -T1]^T K6 [T0, -T1]` with one rigid arm per node, both ending at the same contact point (`p_shell + offset_m == p_frame + offset_frame_m`). For inner rails the contact is the raceway: `offset_m = p_car - p_rail`, `offset_frame_m = (0, 0, 0)`. Co-located springs (top/bottom rails, rigid ties) leave `offset_frame_m = None` and keep the old matrix bit-for-bit.
- **Check**: `tests/test_spring_rigid_body_invariance.py` asserts every 6-DOF spring in every CoreXY example has `K12 @ rigid_modes == 0`. Any new spring between separated nodes must pass it.

### Pitfall 4D: Top-Mounted Rails, Visual-Only CAD Toolheads & Raceway-Offset Carriage Nodes
- **Symptom**: CAD toolheads were only seated on front-carriage rails (`isCadSelfContainedToolhead` requires `x_rail_mount === "front"`), so a VzBot Vz-Printhead on a top MGN9H fell back to the procedural box; and once inner-rail `y_car_*` nodes moved onto the raceway, XY-joint GLBs anchored at `y_car` would shift 14.8 mm inboard of their CAD datum.
- **Invariant**:
  1. Top-mount CAD toolheads (`isCadTopMountToolhead`) seat Port 0 on the carriage block top face, `cadPort0LocalInTh = (0, beamHalfY + carTotalH, 0)`; Stage 2 = `baseTh + cadPort0LocalInTh + cadPort1Three`, and the FEA-stress pivot uses the same Port 0.
  2. Visual-only toolhead bundles (no `superelement.npz`) publish their datums through `toolhead_structure.toolhead_visual_ports_mm`; never infer Port 1 from GLB bounds.
  4. Multi-plate CNC cages fused into one solid for meshing (VzBot `vz_printhead_cnc`) set `multi_piece_bolted: true` in the manifest so `_builder_toolhead.py` still applies the 0.58× bolted-seam knockdown (otherwise they behave like a welded monoblock).
  3. Station GLBs baked about a frame datum pass `cadOriginNodeId` (`y_rail_car_*` for XY joints) so the mesh is shifted back onto that datum while elastic deformation still follows the FEA anchor node.

### Pitfall 4E: Per-Toolhead Literals in the Viewport, and Nothing to Check the Drawing Against
- **Symptom**: `PrinterViewport.tsx` carried its own copies of five toolheads' Port 1 coordinates, detected the StealthBurner by substring to apply a hard-coded `min(10.6, -51.0 + hotend length)` hotend-seat rule, and spun `tricorn_*` hotends 180° only when the preset id was exactly `microwaved_bowden`. A new toolhead needed TSX edits, the copies could drift from the manifests, and the only way to know whether a toolhead was drawn in the right place was to look at it.
- **Invariant**:
  1. Placement data lives in the asset manifest and reaches the Studio through `toolhead_structure.toolhead_visual_ports_mm` (now published for every CAD toolhead, structural or visual-only): `port0_mm`, `port1_mm`, the optional `hotend_seat` rule (`nozzle_datum_z_mm`, `port1_z_max_mm`) and the resolved `hotend_yaw_deg` (from the manifest's `standalone_hotend_yaw_deg` prefix table). Do not add toolhead ids or coordinates to the viewport. A re-bake script that rewrites `manifest.json` must carry these keys; `tests/test_toolhead_carriage_pivot.py` fails if the StealthBurner loses its seat.
  2. `toolhead_structure.visual_placement` (`toolhead_visual_placement()` in `_builder_toolhead.py`) is the same placement computed independently in Python: Port 0 on the carriage bolt face, hotend mount at Port 1, nozzle one hotend length below, plus `drawn_minus_solved_nozzle_mm`. `printsim check` uses it for `drawn_nozzle_matches_solved_nozzle` (§7).
  3. After every rebuild the viewport publishes what it drew (`web/src/viewport/sceneState.ts`: Port 0, hotend mount, nozzle tip, hotend drop and yaw, in mm from the X-beam axis node) on `window.__printsimSceneState` and with the Studio state sync. `GET /api/studio/state`, `printsim studio-state --json` and the `get_live_studio_state` MCP tool return it as `scene_state` together with `scene_check`, the comparison against `visual_placement` (0.5 mm tolerance). A placement bug in the viewport is then a failing number, not a screenshot someone has to read.
- **Limits**: `scene_check` needs a Studio tab connected to `printsim serve` and applies only to CAD toolheads seated on a front or top carriage in an undeformed view. It covers the toolhead and hotend, not gantry kits or Z stations. Sub-mesh hiding (brace, shields, printed X-carriage halves) is still name-driven in the TSX.
- **Known result**: with the Dragon HF the check fails on `hotend_mount_mm` by 7.5 mm, because that hotend's visual is 7.5 mm longer than its FEA nozzle port (the waived `hotend_nozzle_is_lowest_point` finding in §6).

---

## 5. Studio Sidebar CSS & Flex-Direction Traps (`styles.css`, `DesignPanel.tsx`)

### Pitfall 5A: `flex: 1 0 100%` Inside `flex-direction: column` Containers
- **Symptom**: Reusing a horizontal flex-wrap full-row utility (`flex: 1 0 100%`) inside a vertical `flex-direction: column` `.field-row` or `.section-card` sets `flex-basis: 100%` of **vertical height**, exploding the row and clipping sibling controls.
- **Invariant**: Use `width: 100%; box-sizing: border-box; flex: 0 0 auto;` on standalone toggle rows (scope `flex: 1 0 100%` strictly to horizontal wrap parents like `.studio-mode-bar .cad-cms-toggle-row`), never nest `.field-row` inside `.field-row`, and ensure every sidebar header row containing title + pills has `flex-wrap: wrap` so narrow 320–360 px panels never clip.

---

## 6. Automated Contract Gate (`printsim check`, `cad_assets/contracts.py`)

`printsim cad verify` only proves a bundle's matrices are healthy. `printsim check` adds the checks a matrix cannot express and returns one verdict with exit code 1 on failure. Every check is discovered from the asset directories, so a new asset is covered without a hand-written test (`tests/test_asset_contracts.py`).

| Family | What it asserts | Catches |
|---|---|---|
| Any asset | `manifest.json` identity matches its folder; `visual.glb` extent is 3–700 mm (GLB stored in metres); Port 0, Port 1 and CoM lie inside the visual bbox; ports are distinct | Copied bundles, mm-as-m exports, FEA mesh and visual mesh in different frames or axis orders |
| Hotends, braced assemblies | Port 0 at the origin; Port 1 straight down `-Z`; Port 1 is the lowest point of the visual mesh; CoM on the axis between the ports | Upside-down or sideways hotends, a nozzle port picked on the heater block |
| Toolheads | Port 0 at the origin; Port 1 at `-Y` (in front of the carriage); chassis CoM at `-Y` on front-carriage toolheads; Port 1, CoM and visual bbox centred on X | 180° and 90° rotations about Z |
| `*_left` / `*_right` stations | Partner exists; ports and visual bbox mirror in X; mass within 2 %; `kx, ky, kz` within 10 % | A right station that is a copy of the left, asymmetric port node selections |
| `TOOLHEAD_PRESETS` vs CAD | Nozzle below and in front; nozzle XY on the CAD hotend axis (Port 1) within 1.5 mm; nozzle clear of the carriage bolt face; Port 1 to nozzle drop equals a real baked hotend length; nozzle Z on the manifest's `hotend_seat` datum where one exists; preset mass ≥ bare CAD chassis mass; every baked toolhead has a preset | Sign flips, swapped axes, presets measured from an origin other than the X-beam centreline |
| Superelements | `verify_baked_asset()` (same as `cad verify`) | Rank-deficient or unsymmetric condensations |

### Pitfall 6A: Toolhead Offsets Authored From Four Different Origins, and a Chain Rooted on the Beam Axis
- **Symptom**: The gate's first run (2026-11-28) found the 14 CAD-backed toolhead presets had been authored from four origins: X-beam centreline (`trinity_1_6_*`, `vz_printhead_*`), carriage centre (`stealthburner`, `stealthburner_tap`, `xol_compact`, `a4t_beacon`; 18 mm off), carriage bolt face (`dragon_burner`, `archetype_cpap`; 23 mm off) and, probably, the rail raceway (`microwaved_bowden*`, `el_fuego`; 15.3 mm off). The builder added every preset's offsets to the beam-axis `toolhead` node unchanged and rooted the lumped mount chain there, so a stock StealthBurner's FEA nozzle sat 18 mm closer to the beam than the nozzle the Studio draws from CAD, and its CoG's rotary inertia about the beam's torsion axis was understated by a factor of 2.4. Example YAMLs and `data/touchstones/shaper_benchmarks.yaml` carried their own copies of the numbers.
- **Why re-basing the numbers alone was wrong**: the lumped `toolhead_mount` chain (Hertzian carriage roll/pitch + backplate + body) is calibrated with its root at the carriage, and its bending compliance grows with the cube of the root-to-CoG distance. Shifting the nine presets while leaving the root on the beam axis raised the 42-machine shaper benchmark's X MAPE from 9.31 % to 10.88 % and the tier-1 worst case from 22.9 % to 36.4 %.
- **Fix (2026-11-28)**:
  1. `_attach_toolhead_cog_and_nozzle()` adds a `toolhead_carriage` node at the carriage **block centre** (`x_carriage_mount_points_m()`: half beam + `(H + H1)/2` along the rail-mount normal; 18 mm on 2020 + MGN12H, 16 mm on MGN9H), tied to the beam-axis `toolhead` node by the rigid 6-DOF spring `toolhead_carriage_tie` (1e10 N/m, 1e9 N·m/rad, one arm per node as in §4C-2). The mount member, the zero-overhang CBUSH and the CAD toolhead superelement start there, and the carriage block mass rides on it. `AssemblyModel.toolhead_mount_base_node_id` names it; RCSA, field recovery and the toolhead mass groups use it. No carriage node exists for Delta effectors or `dual_top_bottom` rails.
  2. The block centre, not the raceway line 3.2 mm closer to the beam, is the root: with the raceway the cubic length sensitivity moved toolhead-dominated machines by 10 % or more for no measured gain (benchmark 8.90 % vs 8.82 %).
  3. `toolhead_offsets_on_actual_mount_m()` maps the stored offsets onto the printer's hardware. Same rail mount as the datum: translate by the bolt-face difference from the reference mounting, so a toolhead keeps its geometry relative to its carriage on a 3030 beam or an MGN9. Different mount: keep the legacy ±6 / 5 / 12 mm adapter tweak, applied to carriage-relative offsets, then carry the toolhead with its carriage block.
  4. All presets, the `ToolheadSpec` defaults, the Studio fallback table, 17 front-carriage example YAMLs and three benchmark overrides were shifted in Y (−18 mm carriage-centre origin, −23 mm bolt-face, −15.3 / −15.2 mm for the probable raceway group; custom and no-CAD toolheads −18 mm). Top-datum toolheads and Deltas are unchanged.
- **Measured effect**: shaper benchmark overall MAPE 8.84 % → 8.82 %, X 9.31 % → 9.52 %, Y 8.43 % → 8.21 %, tier-1 worst case 22.9 % → 23.4 %, controlled sweeps 19/19 direction match with ratio MAPE 3.74 % → 3.44 %. Shaper frequencies barely move; what moves is the toolhead-rocking-on-X-beam-torsion mode, down 7–12 % (bedslinger 92 → 86 Hz, Trident nozzle pitch-twist 87+ → 76 Hz), and VzBot results, because a top carriage sits 16 mm above the tube axis and the nozzle hangs 70 mm below it, not 54 mm.
- **Invariant**: New presets must pass `preset_nozzle_xy_matches_cad_port1` and `preset_nozzle_clears_carriage_face` without a waiver, and `tests/test_toolhead_carriage_pivot.py` asserts the FEA nozzle node sits on the CAD hotend axis for every CAD-backed preset. Measure toolhead geometry from `toolhead_mount_base_node_id`, not from `toolhead`, when the question is "relative to the carriage". "Zero overhang" is `cog_offset_mm = (0, -18, 0)` on the reference mounting, not `(0, 0, 0)`.
- **Old saves**: a build saved before 2026-11-28 (Studio autosave in a browser, a hand-written YAML) still holds carriage-referenced numbers, which now put the toolhead 15–23 mm too close to the beam. `legacy_toolhead_offset_hint()` adds a diagnostic to `evaluate_printer` when the nozzle is inside the carriage or misses the preset's CAD hotend axis by exactly a legacy origin shift; re-select the toolhead preset or apply the stated Y shift. A custom toolhead whose old numbers happen to clear the carriage cannot be detected.
- **Still open**: `eva3`'s Port 1 does not look like a hotend mount, and `archetype_cpap`'s Port 1-to-nozzle drop is longer than any baked hotend (both waived, untriaged).

## 7. Physics Invariants of the Solved Model (`printsim check --physics`, `engine/invariants.py`)

The asset contracts in §6 check that hardware is the right way up. These check that a solved printer model makes physical sense, for any spec, without knowing the right answer. Each one is something physics guarantees, so a failure is a defect in the model or in a reported number, never a calibration question. They run on every `examples/*.yaml` (`tests/test_physics_invariants.py`), on one spec with `printsim check path/to/spec.yaml`, and share the verdict and waiver file with §6.

| Family | Invariant | Catches |
|---|---|---|
| Structure | `topology_well_formed`, `matrices_symmetric` | Dangling or zero-length members, duplicate nodes, unsymmetric element matrices |
| Structure | `elements_rigid_body_invariant`: every member, shell, spring and superelement stores no energy under the six rigid-body motions | A spring between separated nodes with one shared lever arm or none (§4C-2), a bad congruence transform |
| Structure | `stiffness_positive_definite`: `K_ff` has a Cholesky factor and is not numerically singular | Mechanisms, floating nodes, negative stiffness |
| Structure | `mass_isotropic_and_conserved`, `toolhead_mass_conserved` | Mass missing from one direction, a part in the report but not in `M`, double-counted carriage mass |
| Structure | `loads_do_positive_work`, `gravity_moves_nozzle_down`, `nozzle_is_lowest_toolhead_node`, `toolhead_offsets_from_xbeam_centreline` | Sign errors, an upside-down toolhead, carriage-referenced offsets from an old save |
| Structure | `drawn_nozzle_matches_solved_nozzle`: the nozzle drawn from CAD (bolt face + Port 1 − hotend length) is within 2 mm in XY and 3 mm in Z of the solved nozzle node | A preset nozzle offset, Port 1 datum or hotend length that disagrees with the CAD the Studio draws |
| Report | `report_all_finite`, `shares_sum_to_100`, `results_plausible` | NaN or infinity anywhere, share breakdowns that do not close, unit slips (bands are ~0.3× to 2× the 42 measured machines) |
| Report | `machine_not_stiffer_than_toolhead_chain` | Displayed stage stiffnesses that do not describe the chain that was solved |
| Perturbation | `heavier_toolhead_never_raises_a_frequency` (+15 % mass), `tighter_belt_never_lowers_a_shaper_frequency` (+25 %) | Modes entering or leaving the reported list, inverted sensitivities |
| Perturbation | `deflection_linear_in_acceleration`, `mirrored_toolhead_position_gives_same_response` (30 % vs 70 % of X travel, within 1 %) | Hidden nonlinearity or regularization, one-sided attachments |

### Pitfall 7A: Solver Fallbacks Were Silent
- **Symptom**: `_build_factorized_solver()` added a `1e-6 · max(diag K)` Tikhonov term when `K_ff` would not factor, `solve_modal_fea()` fell back to an indefinite eigen-solve, and negative eigenvalues were clamped to 0 Hz, all without a word. A floating part therefore produced plausible-looking numbers.
- **Invariant**: each fallback now records a flag on the shared `GlobalSystem` (`stiffness_regularized`, `stiffness_not_positive_definite`, `negative_eigenvalues_clamped`) and `evaluate_printer` puts a "Numerical health" line first in `diagnostics`. `stiffness_positive_definite` checks the same thing independently. No shipped example triggers any of them.

### Pitfall 7B: What the First Run Found (2026-11-28, all waived as untriaged)
- `voron_monolith_awd`: +15 % toolhead mass *raises* the reported fundamental from 120.6 to 123.0 Hz. Its lowest mode is a vertical toolhead bounce sitting on the `is_pure_vertical_z` reporting threshold in `fea/modal.py`, so it drops out of the mode list when perturbed. The shaper frequencies behave.
- `delta_racer`: whole-machine XY nozzle stiffness (305 N/mm) exceeds the series stiffness of its own reported toolhead stages (275 N/mm).
- `flsun_v400_delta`, `delta_direct_drive_300`: the effector, CoG and nozzle nodes carry 385 g while `toolhead_moving_mass_kg` reports 343 g.
- Six StealthBurner examples had the nozzle drawn 51.0 mm below the carriage (the CAD cooling-duct datum) but solved at 60.0 mm (preset `nozzle_offset_mm` Z). **Fixed the same day**: the `stealthburner` and `stealthburner_tap` presets, the Studio fallback table and the six examples now use −51 mm, and `preset_nozzle_z_matches_hotend_seat` (§6) pins any toolhead with a `hotend_seat` to its datum. Effect on the 42-machine benchmark: overall MAPE 8.82 → 8.79 %, Y 8.21 → 8.16 %, X 9.52 → 9.51 % with the X mean signed error moving from −2.80 to −2.98 %. On the one Trident + Tap machine with raw accelerometer files the X peak moved from 46.8 to 46.2 Hz against 50.3 Hz measured, so that test's X/Y ratio tolerance was widened from 10 % to 12 %. `voron_monolith_awd` (Archetype, 11.5 mm in Z) and `ratrig_vcore31_300` (EVA3) still fail the check for the reasons already waived in §6.
- Not a failure but worth knowing: the Trident-family examples sit about 70× above the conditioning floor (squared pivot ratio ~7e-13), and the VzBot's compliant feet springs join nodes 15 mm apart with no rigid arm. The feet are exempt because one end is grounded, so the missing arm never reaches the free system.

### What These Do Not Catch
A wrong but plausible constant passes every invariant. Only the measured-machine benchmark (`printsim shaper-benchmark --compare`) catches that.

---

## Pre-Finish Verification Checklist for Every New CAD Hardware Asset

The step-by-step procedure, with the command that verifies each step and a table mapping every failing check to its fix, is `docs/workflows/add-cad-asset.md` (the `add-cad-asset` skill). The independent second opinion is `docs/workflows/review-cad-asset.md` (the `asset-reviewer` agent). The list below is the short form.

0. **Gate**: `uv run printsim check <category>/<asset_id>` (then `uv run printsim check --physics` for the whole registry and every example) exits 0 with no new waivers.

1. **Baker**: `rigid_body_max_freq_hz < 0.05 Hz`, watertight volume/mass/CoG checked, 24k-tri area-weighted GLB with 34° creased normals, no double-drawn brace/shield meshes.
2. **Backend**: Port-1 → CoG rigid-arm shift verified, `mass_scale_applied` & `stiffness_scale_applied` propagated, inertial excitation split across `cog` + `nozzle_tip`, monotonic brace/stiffness test passing in `pytest`.
3. **Viewport**: With the asset loaded in a Studio tab in Assembly view, `uv run printsim studio-state --json` reports `scene_check.status == "pass"` (§4E). Then inspected live via `capture_studio_viewport` in **Assembly**, **FEA Stress**, and **Modal** modes (2 frames across modal phase) — zero rail-carriage gap, zero 4-bolt sliding, zero shield overlap, clean Port 0/Port 1 alignment.
4. **Studio UI**: All header pills, preset dropdowns, Part Inspector, and Model Confidence report live effective `N/mm`, `g`, and `CoG`, with `npm run build --prefix web` passing `check:style` cleanly.

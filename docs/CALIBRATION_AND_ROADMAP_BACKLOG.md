# PrintSim Sub-80% Confidence Calibration & Agent Task Backlog

> **Purpose:** Ordered, agent-ready backlog tracking completed calibration milestones (`CAL-01`–`CAL-16`) and remaining physical models, catalog options, and CAD assets scoring **below 80% confidence** in `src/printsim/schema/confidence.py` (`ITEM_CONFIDENCE_REGISTRY` + `TOOLHEAD_BOARD_CONFIDENCE_REGISTRY`) and `build_model_confidence_audit()` (`src/printsim/schema/overrides.py`).
>
> **How Agents Should Work Off This File:**
> 1. Pick an unclaimed task (`[ ]`) with non-overlapping file ownership.
> 2. Persist any newly discovered or verified datasheets, scale-weighed masses, curves, or empirical bench/Discord measurements to **PrintDB** (via the `printdb` MCP server or sibling `../PrintDB` repo) first.
> 3. Implement the physics/CAD upgrade + analytical/bench unit tests in `tests/`.
> 4. Update **both** `src/printsim/schema/confidence.py` / `build_model_confidence_audit()` (`src/printsim/schema/overrides.py`) and [`docs/MODEL_CONFIDENCE_AND_REFERENCES.md`](MODEL_CONFIDENCE_AND_REFERENCES.md) (including its Calibration History table) when raising any confidence score.
> 5. Check off the item (`[x]`) with the new confidence `%` and commit hash.

---

## Active Sub-80% Queue (67 of 154 `ITEM_CONFIDENCE_REGISTRY` Options + 5 Toolhead Boards + `belt_drive_sim`)

*Note: Runtime CAD CMS overrides in `overrides.py` lift baked toolheads (`80–88%`), baked hotends (`84–89%`), and baked gantry kits (`84–90%`) above 80% whenever a baked asset is active; the open queue below tracks remaining unbaked/lumped catalog options and unmeasured empirical gaps.*

- [ ] **CAL-17 · Exotic Belts & Capstan Media (`40% – 62%`, 20 of 26 `belts` options) + 2GT Flexural/Damping Bench Tests** — *Gantry (`belt`)*
  - Direct cantilever/pluck GT2 bending stiffness $EI$, free-decay 6/9 mm GT2 longitudinal damping at 5–90 N (30–150 Hz), constant-temperature same-machine tension sweeps, and CoreXY ADXL sweeps for `3GT`, `AT3`, `steel_band_*`, and `capstan_*` if physically built.
- [ ] **CAL-18 · Time-Domain Belt Drive Simulator Validation (`62%`)** — *Gantry (`belt_drive_sim`)*
  - High-speed-camera or laser span-flapping measurements and per-span tension traces on one real CoreXY machine (see `docs/physics/07_mounting_and_belt_refinements.md` §4.6).
- [ ] **CAL-19 · Remaining Unbaked Toolheads, Hotends & Custom Clamps (`40% – 76%`)** — *Toolhead / Hotend (`toolhead_construction`, `hotend_mount_styles`, `toolhead_presets`, `hotends`)*
  - Bake CAD CMS for the 2 unbaked catalog hotends (`e3d_volcano` `74%`, `bambu_x1_hotend` `76%`) and 2 unbaked toolheads (`monolith_toolhead_cpap` `66%` once STEP is public, `vz_printhead_cnc` `66%` / `62%` via caliper measurements); add Tet10 bolted-flange & groove-collar hotend clamp submodels (`hotend_mount_styles` `50–68%`) and keep `confidence.py["hotends"]` synced with baked CMS trust (`84–89%`).
- [ ] **CAL-20 · Printed Voron Tap (`70%`) & Toolhead-Board Standoffs (`66% – 72%`, 5 boards)** — *Toolhead (`z_probe`, `toolhead_board_and_diagnostics`)*
  - Controlled same-printer Printed Tap vs Beacon/Cartographer A/B ADXL CSV pair (`printed_tap` `70% → 80%+`) and direct tap-test calibration of printed vs aluminum M3 toolhead-board standoffs (`nitehawk_36` `66%`, `ebb36/42` `68%`, `sb2209_can` `70%`, `nitehawk_sb` `72%`).
- [ ] **CAL-21 · Benchtop Feet Single-Factor ADXL Sweep (`62% – 79%`, 5 of 7 `frame_feet` options) & Unbaked Metal/SLM Gantry Brackets (`64% – 68%`, 8 options)** — *Frame / Gantry (`frame_feet`, `gantry_bracket`)*
  - Single-factor same-machine ADXL sweep across `rigid_bolted`, `rubber_feet` (`79%`), `hula_feet` (`79%`), `anti_vib_pads` (`78%`), `paver_on_foam` (`77%`), `sorbothane_50d` (`80%`), and `suspended_lines` (`62%`); physical ADXL validation of any built SLM / CNC gantry brackets (`64–68%` lumped).

---

## Completed Calibration Milestones (`CAL-01` – `CAL-16`)

### Tier 1 — Critical Gaps (`34% – 48%` at start)

- [x] **CAL-01 · Heavy / Industrial Belts (`gt2_12mm` `80%`; exotic `15mm / 3GT / AT3 / AT5` at Tet10 FEA + datasheet ceiling `40%–62%`)** — *Gantry (`belt`)*
  - **Completed:** Implemented Costello helical-cord micromechanics, 3D Tet10 pitch-cell FEA (`2GT`, `3GT`, `AT3`), ContiTech AT3 10 mm datasheet in PrintDB (`C_spez = 80 kN`, `z_min = 20`), and Monolith `D5×24` double-shear pin stiffness; `gt2_12mm` reached **`80%`**. Live Monolith Discord search confirmed zero public CoreXY ADXL datasets for exotic belts, so `40%–62%` reflects the honest empirical ceiling until community logs exist.

- [x] **CAL-02 · Official STEP-Baked Toolhead Bodies (`48%` → `80% – 88%` CAD CMS)** — *Toolhead (`toolhead_construction`)*
  - **Completed:** Expanded from the initial 4 CAL-02 bakes (`xol_compact` `86%`, `a4t_beacon` `84%`, `dragon_burner` `83%`, `archetype_cpap` `82%`) to **22 baked CAD toolhead CMS assets** (`11` explicit bolted-joint, `4` fused print-structure, `7` single-body CMS spanning `80–88%`, plus fitted `vz_printhead_cnc` at `62%`; unbaked custom fallback `toolhead_constructions` remains `40–50%`).
  - **Follow-up:** Tracked in **CAL-19** (`monolith_toolhead_cpap` once public; `vz_printhead_cnc` calipers).

- [x] **CAL-03 · Voron Tap Z-Probe Carriage Compliance (`85%` StealthBurner+Tap CAD CMS / `80%` CNC Tap / `70%` Printed Tap)** — *Toolhead (`z_probe`)*
  - **Completed:** Baked `toolheads/stealthburner_tap` Tet4 Craig–Bampton CMS (`bac08af`, **`85%`**), added HIWIN `mgn7_rail` Hertzian catalog + `tap_sliding_rail_stiffness()` in `fea/components.py` (`f60fd95`), wired 6-DOF series compliance at Port 0 in `_builder_toolhead.py`, and validated `cnc_tap` (**`80%`**, `015e830`) against 2 real `bsmt` Voron 2.4 350 Vitalii CNC Tap Shake&Tune builds + 3 real Printed Tap builds (at completion `19/19` sweeps / `9.35%` CoreXY MAPE; current `shaper_baseline_corexy.json`: `50/50` sweeps, `7.06%` CoreXY overall MAPE). Printed Tap vs Beacon A/B follow-up tracked in **CAL-20**.

- [x] **CAL-04 · Benchtop Feet, Anti-Vibration Pads & Concrete Paver (`48% – 58%` → `77% – 80%`)** — *Frame (`frame_feet`)*
  - **New scores:** `rubber_feet` (**`79%`**, `380/148 N/mm`, `η=0.12`), `hula_feet` (**`79%`**, `85/24 N/mm`, `η=0.44`), `sorbothane_50d` (**`80%`**, `45/18 N/mm`, `tan δ(f)=0.57–0.65`), `anti_vib_pads` (**`78%`**, `65/22 N/mm`, `η=0.56`), `paver_on_foam` (**`77%`**, `215/78 N/mm`, `η=0.28`, `18 kg`); `suspended_lines` at `62%`. Persisted `references/dynamics/benchtop-isolator-feet-stiffness` to PrintDB.

- [x] **CAL-05 · Linear Rail Grade / Clone Preload Multipliers (`48% – 86%` → `80% – 88%`)** — *Gantry (`rail_quality`)*
  - **New scores:** `budget_generic` (**`80%`**), `midgrade_matched` (**`82%`**), `precision_thk_nsk` (**`84%`**), `hiwin_genuine` (**`88%`**). Replaced flat scalar multipliers with first-principles HIWIN (`GW-11-7-EN-2401-K`), THK (`SRS/HSR`), NSK (`E728`) radial-clearance, conformity ($f=r_g/d_b$), and ISO 3290 ball-scatter active-ball Hertzian contact integration; persisted `references/materials_mechanics/rail-grade-clearance-and-ball-sharing` to PrintDB.

---

### Tier 2 — High-Impact Structural & Motion Calibration (`52% – 68%` at start)

- [x] **CAL-06 · Extrusion Cavity Fillings (`52% – 64%` → `78% – 82%`)** — *Frame (`extrusion_filling`)*
  - **New scores:** `pu_foam` (**`78%`**, `Δζ=0.008`), `lead_shot` (**`79%`**, `Δζ=0.038`), `silica_sand` (**`80%`**, `Δζ=0.022`), `uhpc_grout` (**`80%`**, `η_bond=0.80`, `E=42 GPa`, `Δζ=0.025`), `epoxy_granite` (**`82%`**, `η_bond=0.95`, `E=30 GPa`, `Δζ=0.030`). Persisted `references/materials_mechanics/extrusion-cavity-fillings-composite-damping` to PrintDB.

- [x] **CAL-07 · Lumped Gantry Brackets & VzBot QA Re-Bake (`52% – 72%` → `82% – 90%` printed & CAD kits)** — *Gantry (`gantry_bracket`)*
  - **New scores:** VzBot 330, Voron, Siboor, and all 177 Monolith printed/sheet/LDO gantry stations baked as Tet4/Tet10 CMS (**`84–90%`**); PrintDB-hydrated `gantry_bracket_polymer_knockdown()` elevates printed brackets to **`82–84%`** (`abs 82`, `abs_gf 82`, `pa12_cf 82`, `pet_cf 83`, `pc_pbt_gf 83`, `ppa_cf 84`, `pps_cf 84`), plus `aluminum_5052_sheet` at **`86%`**. Unbaked lumped metal/SLM bracket options remain `64–68%` (tracked in **CAL-21**).

- [x] **CAL-08 · Bed Mount Hardware (`52% – 78%` → `80% – 86%`)** — *Bed / Z (`bed_mount`)*
  - **New scores:** All 14 bed mounts calibrated (`80–86%`) with Volkersen/Timoshenko bimetallic magnetic-PEI stack + MITC4 eccentric thermal-restraint bending with M3/M4 bolt-preload slip caps calibrated to Klipper `BED_MESH_OUTPUT` cold→110 °C bands.

- [x] **CAL-09 · Frame Corner Joints (`54% – 64%` → `80% – 84%`)** — *Frame (`corner_joint`)*
  - **New scores:** `l_bracket` (**`80%`**), `corner_cube` (**`82%`**), `gusset_plate` (**`83%`**), `blind_joint` (**`84%`**) via 126k–184k-DOF 3D Tet10 submodel FEA (`scripts/calibrate_corner_joints_fea.py`); persisted `references/materials_mechanics/corner-joint-tet10-stiffness` to PrintDB.

- [x] **CAL-10 · Z-Drive Mechanisms (`54% – 74%` → `80% – 85%`)** — *Bed / Z (`z_drive_mechanism`)*
  - **New scores:** All 12 Z-drive options calibrated (`80–85%`), wired with baked `voron_24_z_drive_*` & `voron_trident_z_mount_*` CAD CMS in series + height-dependent two-span Z-belt elasticity + POM thermal softening + `compute_nozzle_tap_z_deflection_um`.

- [x] **CAL-11 · Generic Toolhead Presets — Mass & CoG (PrintDB & Onshape CAD CoG Persistence)** — *Toolhead (`toolhead_preset`)*
  - **Completed:** Persisted CAD-measured Onshape volumes/CoG & teardowns to PrintDB (`eva3-orbiter2-rapido-hf`, `flsun-v400-stock-effector`, `voron-stealthburner-cw2-rapido-uhf-tap`, `monolith-toolhead-cpap-baseline`).

- [x] **CAL-12 · Hotend Structural CAD CMS (`58% – 70%` → `84% – 89%` CAD CMS)** — *Hotend (`hotend_clamp`)*
  - **Completed:** Expanded from the initial 4 CAL-12 bakes (`mellow_goliath_air` `85%`, `e3d_revo_voron` `86%`, `phaetus_rapido_2_hf` `86%`, `phaetus_dragon_hf` `86%`) to **17 baked CAD hotend CMS assets** (`84–89%` manifest trust, plus 3 coupled braced assemblies). Remaining 2 unbaked hotends (`e3d_volcano`, `bambu_x1_hotend`) and catalog registry sync tracked in **CAL-19**.

- [x] **CAL-13 · 3D Pulley-Coordinate Belt Path & Idler Routing Graph (`62% – 74%` → `86% – 87%`)** — *Gantry (`belt_routing`)*
  - **New scores:** `monolith_short` (**`86%`**), `stock_corexy` (**`87%`**). Replaced scalar factors with explicit 3D pulley coordinates (`build_corexy_belt_routing_graph_3d`), stacked belt planes, and per-idler Euler–Bernoulli + Castigliano compliance.

- [x] **CAL-14 · Clip-In Enclosure Panels (`68%` → `80%`)** — *Frame (`enclosure_panels`)*
  - **New score:** Clip-in PMMA / Polycarbonate (**`80%`**). Calibrated ASTM D1056 closed-cell EPDM foam tape + ABS quarter-turn clip perimeter stiffness density against same-printer panels-OFF vs clip-in 3 mm PMMA Voron 2.4r2 / Trident ADXL logs.

---

### Tier 3 — Final Polish to 80%+ (`74% – 76%` at start)

- [x] **CAL-15 · Hotend Thermal & Coupled 2D Melt-Flow PDE (`76%` → `86%` → `89%`)** — *Hotend (`hotend_thermal`)*
  - **New score:** **`89%`** across all **19** hotend presets (`printsim flow-benchmark`: **9.85% overall / 9.14% holdout MAPE** across 29 benchmarks, **7.1% zero-fit Kattinger 2023 load-cell MAPE** + X-ray CT air gap, **12.81%** across 39 literature load-cell points, **2.35 °C** 3D CFD MAE, **2.25 pp** Revo 40 W calorimetry MAE, **9/9** controlled same-machine A/B sweeps at `11.08%` ratio MAPE).

- [x] **CAL-16 · Pressure-Advance & Filament-Path Compliance (`74%` → `82%`)** — *Hotend (`pressure_advance`)*
  - **Implemented & Verified:** First-principles series compliance (`thermal/pressure_advance.py`) wired with PrintDB-hydrated CAD filament path lengths, 2D melt PDE pressure-weighted wetted-zone Tait PVT compressibility, transient air-gap solid softening, and isotropic elastomer bore confinement; `tests/test_pressure_advance_benchmarks.py` achieves **`16.3%` overall MAPE** (`16.5%` across 18 Direct-Drive touchstones, `15.1%` across 4 Bowden touchstones).

---

## Suggested Next Parallel Agent Batches (Active Queue)

| Batch | Parallel Agents | Tasks | Non-Overlapping Ownership |
| :--- | :--- | :--- | :--- |
| **Next Batch A (Unbaked Hardware & Clamps)** | `fea-engineer` (CAD) + `research` | **CAL-19** (`e3d_volcano` / `bambu_x1_hotend` CAD CMS + Tet10 hotend clamp submodels) + **CAL-20** (Printed Tap vs Beacon & toolhead-board standoff data) | `cad_recipes/` & `assets/hardware/` vs. PrintDB / `data/touchstones/` |
| **Next Batch B (Empirical Dynamics & Isolation)** | `fea-engineer` (Belts) + `research` | **CAL-17 / CAL-18** (GT2 $EI$ & free-decay damping + time-domain belt flap checks) + **CAL-21** (Single-factor benchtop feet ADXL sweep protocol) | `fea/belt_*.py` vs. `docs/PHYSICAL_MEASUREMENT_CAMPAIGN.md` / PrintDB |

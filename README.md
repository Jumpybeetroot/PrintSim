# PrintSim — Multiphysics 3D Printer Simulator

[![Live Web Studio](https://img.shields.io/badge/Launch%203D%20Web%20Studio-0a78bd?style=for-the-badge&logo=githubpages&logoColor=white)](https://jumpybeetroot.github.io/PrintSim/)
[![Support on Ko-fi](https://img.shields.io/badge/Support%20on%20Ko--fi-FF5E5B?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/jumpybeetroot)

**PrintSim** is an open-source 3D printer structural, modal, kinematic, and thermal simulator with an interactive 3D Web Studio, CLI, Python SDK, and 25-tool MCP server for AI agents. Try it directly in your browser at **[jumpybeetroot.github.io/PrintSim](https://jumpybeetroot.github.io/PrintSim/)** (pre-baked presets + an in-browser Pyodide WebAssembly solver, zero install), or run locally for native Gmsh Tet10 meshing, OpenCASCADE STEP export, and the MCP server.

![PrintSim 3D Web Studio — LDO Voron Trident Rev D 300 Modal Analysis](docs/images/studio_hero.jpg)

### What You Can Try in Your Browser (Zero Install)

- **Compare CAD-Backed Printer Kits**: Switch between **Voron 2.4r2 / Trident / 0.2**, **Monolith AWD/2WD** (printed, laser-cut 5052/6061/7075 sheet metal, or LDO CNC), **Siboor CNC**, **LDO Rev D**, and **VzBoT 330 AWD** builds backed by Craig–Bampton superelements condensed from `.STEP` assemblies.
- **Full Monolith Gantry Options**: Compare 2WD vs. AWD, 6 mm vs. 9/10 mm belts, Voron 2.4 vs. Trident mounts, Full Travel vs. No Protrusion layouts, and printed / hybrid / SLM / CNC Z-joints — all **177 CAD-baked Monolith variants** load on demand in both the browser Studio and local server.
- **Interactive 3D FEA, Modal & Motion Amplification**: Inspect static deflection, stress heatmaps, X/Y resonance mode shapes, motion amplification, and soft-body umbilical/CPAP hose routing in Three.js as you swap extrusions, rails, brackets, panel spacers/gaskets, belts, motors, toolheads, extruders, probes, and toolhead boards.
- **Runtime Print Settings, Issues & Shake&Tune Diagnostics**: Tune per-part wall count/infill/layer height with an automated FEA slicer recommender, simulate common build issues (loose belts, rubbing umbilicals, Tap play, flexible accelerometer mounts), and inspect simulated `COMPARE_BELTS` / `AXES_MAP` diagnostics alongside Error Sources trails.
- **Klipper ADXL345 CSV Overlay & Auto-Fit**: Drop in real Klipper `resonances_x.csv` / `resonances_y.csv` logs to compare measured vs. simulated PSD curves and fit belt pretension and joint compliance to your machine.
- **Ringing, Corner & VFA Previews**: Inspect synthetic wall-ringing/VFA previews (draggable Unshaped vs. Shaped curtain) and simulated 90° corner / Zig-Zag metrology driven by the modeled shaper response.
- **Time-Domain CoreXY Belt Drive Simulation**: Run per-span tension, transverse flapping, and nozzle-error simulations from the dedicated **Belts** results tab (visible in all detail modes, or via the **Belts** 3D view HUD) directly in the browser (with a `Fast Preview` / `Full` fidelity switch, live progress, instant Cancel, and plain-English result explanations) or on the local server.
- **Shareable `#spec=` Builds & Zero-Dep Exports**: Share any configuration via a compressed `#spec=` URL, copy Klipper `printer.cfg` snippets, and export portable Studio settings JSON, full-printer & topology-optimized STLs, 2D DXF panel plates, and cut-list BOM CSVs offline in the browser with zero extra wheels (OpenCASCADE B-Rep STEP export and Gmsh Tet10 meshing are available via the local server, CLI, or MCP — and you can connect the hosted Web Studio to your local `printsim serve` in 1 click).

## Accuracy, Scope & Limitations

> [!NOTE]
> **Active Calibration — Treat Predictions as Engineering Estimates, Not Guarantees**
>
> - **Input-shaper accuracy.** Across 65 benchmark entries and 118 measured axes, mean absolute frequency error is **6.83%**. Of those axes, **84** are within 10% and **112** are within 20%. All **35** controlled comparisons predict the measured direction, with **4.83%** mean frequency-ratio error. The regression gate compares matching measurements across revisions. [Verification and coverage](docs/CODE_AND_MATH_REVIEW_2026-12-05.md#repair-verification)
> - **Well-grounded subsystems**: 12-DOF 3D beam/frame FEA, MITC4 bolted enclosure panels (with optional gaskets/spacers/strips), CAD-baked linear-elastic Craig–Bampton superelements (`275` CMS bundles + `40` visual-only GLBs = `315` baked assets), analytic FK/IK, and upstream Klipper input-shaper math.
> - **Lumped or simplified subsystems**: Bolted-joint seam compliance, joint/belt-cord/motor damping (modal damping is otherwise computed from cited part loss factors by strain energy, `fea/modal_damping.py`), belt dynamic stiffening, chamber thermal coupling, and part-cooling/overhang estimates use calibrated lumped or empirical models (not nonlinear contact FEA or 3D CFD). All structural solves assume linear elasticity and small deflections.
> - **Inspect confidence & uncertainty**: Click **WIP · Model Trust?** in the Studio header to see the 0–100% confidence rating and citations behind every active parameter, or run `printsim signoff` (`run_signoff_verification`) for 3-level mesh convergence order/GCI (explicitly flagging non-monotone or modal-crossing sequences as `unresolved`), adaptive workspace mode-crossing scans, 90% parametric uncertainty bands, correlated paired A/B uncertainty with calibrated model-form discrepancy (`compare_designs_with_uncertainty`), and decision-driven next-measurement Value of Information ranking (`printsim.engine.voi`).
>
> **Contribute or Request Additions:** Share real Klipper `resonances_*.csv` logs via our **[ADXL Calibration Form](https://github.com/Jumpybeetroot/PrintSim/issues/new?template=adxl_calibration.yml)**, or submit printers, kits, toolheads, CAD files, and features via **[Request Hardware / CAD](https://github.com/Jumpybeetroot/PrintSim/issues/new?template=hardware_request.yml)** or **[Request a Feature](https://github.com/Jumpybeetroot/PrintSim/issues/new?template=feature_request.yml)** (or browse all forms at **[New Issue](https://github.com/Jumpybeetroot/PrintSim/issues/new/choose)**).

## What's New in v0.9.0

<details>
<summary><strong>Expand v0.9.0 highlights (25-tool MCP, 315 CAD assets / 275 CMS superelements, toolhead accessories FEA &amp; Shake&amp;Tune sim, panel spacers, print settings recommender, Formbot V0.2 &amp; VzBot 330 AWD…)</strong></summary>

- **Toolhead Accessories FEA, Baked Probes/Boards/Extruders & Shake&Tune Diagnostics (`fea/toolhead_accessories_fea.py`, `fea/diagnostics_sim.py`, `spec.issues`)**: Added baked CAD assets for 6 extruders (`galileo_2_g2sa`, `lgx_lite_v2`, `orbiter_v2`, `sherpa_micro`, `sherpa_mini`, `vz_hextrudort_cnc`), 5 eddy-current probes (Cartographer v3 & Beacon RevH variants), 8 toolhead boards (`btt_ebb36/42`, `btt_sb2209_rp2040`, `ldo_nitehawk_36/sb`, `mellow_fly_sht36_v3`, generics), and 13 mounts/standoffs. Coupled 3D beam + joint-spring substructures model PCB/probe/Tap sensor resonances, 3D elastica umbilical & CPAP hose whip/clearances, 6-DOF sensor-datum projection (`toolhead.accelerometer_source`), and simulated `COMPARE_BELTS` / `AXES_MAP` / issue diagnostics in both FastAPI and Pyodide WASM.
- **Configurable Umbilical/CPAP Entry Points, Reach Slack, Movable Suspensions & 3D PUG/PG7 Glands (`fea/components.py`, `web/src/viewport/softBodyCable.ts`)**: Relocate umbilical and CPAP bulkhead entries across 9 wall presets (`auto`, `rear_*`, `top_*`, `left/right_side`) with ±600 mm X/Y/Z offsets that extend outside the bare frame for tall toppers and external mounts; tune reach slack (`umbilical_slack_mm`, `cpap_slack_mm`) with gravity-hanging catenary vs. spine-supported routing; reposition overhead suspension anchors (`umbilical_suspension_offset_mm` for badge retractor, bungee cord, and flex boom) with active gravity-overcoming tether pull and mid-span inertia offload that improves Klipper input-shaper performance; render coaxial 3D PUG & PG7 cable glands at both toolhead and bulkhead ends; and deform integrated CAD strain-relief towers elastically as Euler–Bernoulli cantilevers under cable pull in FEA Stress and Modal views. Added `scripts/audit_toolhead_conduits.py` and `docs/workflows/audit-toolhead-conduits.md` for zero-LLM datum auditing across all 18 toolheads.
- **Runtime Print Settings & FEA Part-by-Part Slicer Recommender (`print_settings`, `fea/print_recommender.py`)**: Live wall-count, infill, layer-height, and build-direction scaling on printed CAD superelements via sandwich-skin + gyroid-infill section ratios, paired with Rayleigh-quotient modal sensitivity recommendations and one-click Apply / Apply-All in the Studio.
- **Panel Spacers & Gaskets (`frame.panel_spacer_mode`, `fea/shell_mitc4.py`)**: Models frame-to-panel soft gaskets (EPDM/PU foam, 60A silicone, rubberized cork with Gent–Lindley confinement & viscoelastic damping), discrete 10 mm OD bolt standoffs, and continuous structural strips (Al/G10/steel/brass/POM/printed) with Newmark partial-composite flange stiffening.
- **Formbot Voron 0.2 120 (`examples/formbot_voron_v02_120.yaml`), Rear Gantry Bar Clearance & Belt X-Ray Audit (`cad_assets/belt_audit.py`)**: Added the Formbot Voron 0.2 120 preset + real Shake&Tune A/B accelerometer-mount benchmark (nozzle vs. front printed mount), physical rear gantry bar cut-length/Y-offset clearance (`corexy_rear_gantry_bar_geometry_mm`), AWD full clamp-to-clamp return spans, and `printsim cad check-belts <spec.yaml> --xray-out /tmp/belt_xray.png`.
- **Contract Gate, Physics Invariants & Shared Agent Workflows (`printsim check`, `docs/workflows/`)**: Added a single pass/fail gate (`printsim check` / `printsim check --physics`) verifying orientation, units, port datums, L/R mirror pairs, and toolhead preset offsets across all baked CAD assets (`src/printsim/cad_assets/contract_waivers.yaml`) plus rigid-body invariance, SPD stiffness, mass conservation, perturbation monotonicity, and series stage-stiffness checks on all example specs (`2,956 passed, 0 failed, 2 waived, 2 skipped, 0 stale waivers across 463 targets`). Added `printsim cad preview --asset`, `printsim cad parts`, `printsim studio-state --json` (`scene_check`), `printsim shaper-benchmark --max-regression-pp`, and shared `docs/workflows/` procedures (`add-cad-asset` skill and read-only `asset-reviewer` agent).
- **28-Tool AI Agent MCP Server, Klipper/Kalico & Serval SIL/FIL Bench & Live Studio Bridge (`printsim.mcp_server`, `printsim.sil`)**: Stdio JSON-RPC 2.0 MCP server (`printsim mcp`) for **Claude Desktop**, **Cursor**, **Antigravity / Windsurf**, and **Gemini CLI**, with **28 tools** including `run_kalico_sil` (13-scenario SIL/FIL virtual bench coupling PrintSim's 25 kHz multiphysics plant to real `klippy.py` batch replay + `wire_to_plant` FOC/open-loop stepper replay, nonlinear per-span belt & yaw-racking bridge (`belt_sil_bridge`), compiled `chelper`/`kin_extruder.c`, closed-loop `ControlMPC`, binary `msgproto` wire replay, compiled `tmc4671_sync.c` C-ISR, and Rust `FOCI.rs` FIL parity), **`evaluate_serval_trajectory` & `compare_serval_trajectories`** (planner-agnostic Serval `dderg/kalico` Rust cubic-polynomial/JSONL/CSV ingestion, $C^0/C^1/C^2$ continuity audit, coupled 2D open-loop stepper & closed-loop FOC plants with missed-step detection, `shaped_corner` claimed-vs-actual geometric auditor, `mode_inverse` `df ∈ [-6%, +6%]` + bed-corner mistuning stress sweep, follower-axis PA audit, 5-feature fine-detail torture suite with 5-panel SVG overlay report, 4-printer regression fleet, `printsim sil-serval`, and `POST /api/sil/serval`), `belt_sim`, `check_kalico_fine_detail`, `shaper_zv_readiness`, `run_signoff_verification`, `calibrate_adxl_csv`, `analyze_sensitivity_hotspots`, `condense_bracket_superelement`, `run_deep_frame_verify`, `export_printer_dxf`, `mutate_and_compare_printer`, `design_and_test_bracket`, and live Studio tools (`get_live_studio_state`, `update_live_studio`, `capture_studio_viewport`). See **[docs/KLIPPER_KALICO_SIL_AGENT_GUIDE.md](docs/KLIPPER_KALICO_SIL_AGENT_GUIDE.md)** (2-minute setup for Klipper/Kalico devs & agents), **[docs/SERVAL_SIL_DEV_GUIDE.md](docs/SERVAL_SIL_DEV_GUIDE.md)** (Serval Rust motion-planner SIL guide & drop-in Rust JSONL dumper), **[docs/AI_AGENT_INTEGRATION.md](docs/AI_AGENT_INTEGRATION.md)**, and [`examples/agent_discovery_loop.py`](examples/agent_discovery_loop.py).
- **Shaper Firmware & ZV Readiness (`kinematics.shaper_firmware`, `printsim shaper-readiness`)**: Pick whose automatic shaper choice to reproduce: current Klipper (almost never ZV since November 2025), Klipper before that change, or Kalico (its polynomial smoothers such as `smooth_mzv` first, as Kalico's `SHAPER_CALIBRATE` does). EI, 2HUMP_EI and 3HUMP_EI are fitted as that firmware defines them (`kinematics.shaper_ei_defs`: the damping polynomials Klipper adopted in September 2025, or the earlier closed forms for older builds). Each axis says what stands between its graph and ZV, which peak costs it most, and what to try, for simulated graphs and for your own `resonances_*.csv`. Set `kinematics.shaper_max_smoothing_mm` when your `[resonance_tester]` sets `max_smoothing`: the fits then stop where the firmware's do.
- **Klipper ADXL345 CSV Overlay & Auto-Fit (`printsim calibrate-adxl --fit`)**: Compare real Klipper `resonances_*.csv` / raw ADXL345 accelerometer logs (read as `SHAPER_CALIBRATE` reads them: `psd_xyz` divided by frequency) against simulated PSD curves, fit belt pretension and rail/joint compliance parameters to match your machine, and inspect parameter-identifiability diagnostics (`competing_fits`, `confounded_pairs`, `fixed_params`, and `recommended_next_measurement`).
- **Industrial Belt Catalog with Explicit Caveats (`BELT_CATALOG`, 17 belts)**: Covers `GT2` (6–15 mm & dual 9 mm), `3GT`, `AT3` / `AT3 Gen3`, `HTD 3M`, `AT5`, and monolithic **301 Full-Hard stainless-steel bands** (`steel_band_10mm` / `12mm`) with datasheet tensile stiffness, pulley-tooth & bend-fatigue ($D/t \ge 500$) checks, chamber-temperature modulus retention, and **Validated / Theoretical / Experimental** tiers.
- **VzBot 330 AWD Build (`examples/vzbot_330_awd.yaml`, `gantry.hardware_kit: vzbot_330_awd`)**: Built from the official VzBoT3D BOM, `Vz-330_v1.2` STEP, and Klipper config — 530×500×570 mm frame with `2040` uprights, gantry-on-top-frame topology (`frame.gantry_on_top_frame`), 3 mm Al rear + polycarbonate sides (`frame.side_panel_material`), CAD-baked Tet4 Craig–Bampton rear motor mounts, AWD/2WD front mounts and XY joints, 20×20×1 CF tube with top MGN9H, 6 mm GT2 at 22 N (~171 Hz/150 mm), 4× LDO 2804AC @ 48 V, CAD-measured `vz_printhead_cnc` / `vz_printhead_printed` toolheads, 8 mm cast bed on bolted silicone spacers, and belt-synced dual TR8x8 Z. Simulates X `96.8 Hz` / Y `67.7 Hz` MZV with the CNC head, inside the cited community Klipper band (X 75–118, Y 47–80 Hz).
- **Aftermarket XY-Joints on the Monolith Gantry (`gantry.xy_joints`, `GANTRY_XY_JOINT_CATALOG`)**: dderg's milled aluminium XY-joints are selectable under **XY-Joints** in the Studio Gantry section (and via `PrinterSpec.apply_gantry_xy_joints`) whenever a Monolith × LDO CNC kit is active, in two scale-weighed builds: hollow Ti live-shafts (142.2 g dressed pair) or the kit's LDO steel live-shafts (148.8 g). Picking one switches the Y carriages to MGN9H and sets the carriage mass; 2WD ↔ AWD kit swaps keep them. Mass is measured (CloakedWayne, 0.1 g scale; PrintDB-backed), stiffness is not: the kit joint's CAD superelement is kept as a stand-in and the result says so.
- **3-Tier Model Maturity Classification & Coordinated Gantry Upgrade Sync (`src/printsim/presets.py`, `BaseMachineModal.tsx`)**: Machines and hardware catalogs are grouped into **Complete Models** (CAD-backed Siboor/LDO/DIY Voron Trident & 2.4r2, Monolith × LDO AWD, VzBot 330 AWD), **WIP Specific Models** (RatRig V-Core 3.1, Monolith Zero M0, Monolith Sheet-Metal v2, CW Fixed Gantry, DoomCube 4040, FLSUN V400 Delta, each with explicit `wip_notes`), and **Generic Stand-Ins** (parametric CoreXY, Bedslinger, and Delta baselines).
- **Kalico / Closed-Loop FOC Features, Calibrated Against Kalico's Own Simulator (`fea/kalico_features.py`, `docs/physics/02_modal_adjoint_shaper.md` §4.3)**: `kinematics.input_shaper` takes Kalico's three inverse-model smoothers (`smooth_flatness` single zero, `smooth_flatness_zvd` double zero, `smooth_flatness_ei` split zeros). Every shaper is scored on the kernel sent to the motor, and the inverse-model ones on their worst case over Kalico's default ±5% belt-frequency spread across the bed (±12.3% until 2026-12-02), which reproduces Kalico's calibrator (`smooth_flatness_zvd` about three quarters of MZV's acceleration for roughly half the ringing; single-zero `smooth_flatness` rings a little over tolerance and is derated by about a fifth). On that motor-side score they reduce ringing and do not raise acceleration. **Usable acceleration with belt-stretch compensation (`fea/kalico_usable_accel.py`, `fea/gantry_racking.py`)**: beside the unchanged stock figure, every full evaluation reports per axis what `smooth_flatness` at its best window could reach scored on the toolhead side (Kalico `usable_accel.py`, anchored to `smooth_mzv` at the stock recommendation): a corner figure (an upper estimate), a whole-chain figure (0.85 of the corner gain, as Kalico's whole-chain corner simulation held), a fine-detail figure (Kalico's `--paths` check of short segments, notches, staircases and small circles, interpolated from Kalico's tables by bed spread, map error and second-mode share, or run on the machine with `printsim evaluate --fine-detail` / MCP `check_kalico_fine_detail`) and the expected figure, the smaller of whole chain and fine detail, with which one sets it; window, limiting factor, motor acceleration factor and flags, at PrintSim's own workspace frequency spread and at Kalico's default ±5%. Inputs: `kinematics.belt_freq_map`, `belt_freq_map_residual_spread_pct`, `belt_freq_bed_spread(_pct)`, `smoother_window_belt_periods`, `foc_ff_source`, `smoother_max_motor_accel_factor`. On Kalico's default ±5% bed, stretch compensation gives about 1.25x on fine detail without a belt-frequency map, 1.4-1.6x with one good to ±3% and 1.9-2.0x at ±2%; a second peak carrying 30% of the nozzle's motion caps it at about 1.1-1.4x (50%: about 1.1x). On a ±12.3% bed it gives nothing without a map and the map buys more. That share comes from PrintSim's own modal result at bed centre and both X edges (Kalico's two-mode form, read from the two peak heights, with the predicted second-peak height an owner can compare with their own resonance graph), and a heat check reports the frequency shift of a belt tensioned cold and run at 60 °C and 85 °C; FOC with the MCU's own feedforward is a 0.8x penalty. The map's error includes the belt's large-deflection stiffness shift, and a second mode within 35% and above 15% of the axis mode's peak toolhead acceleration, at bed centre or either X edge (`axis_modes_by_position`, with a CoreXY gantry-racking model), is still reported as Kalico's earlier amplitude rule, which no longer caps the axis. CoreXY A/B belt tension mismatch now reaches the workspace map's X/Y coupling and the racking model (0% reproduces earlier numbers exactly). The TMC4671 `BIQUAD_T` notch and toolhead IMU damping do not change the recommended acceleration. Features the firmware does not have (bed-map LPV scheduling, rotor recoil cancellation, mode-space feedforward, IMU damping) are bounded and labelled **not built** in diagnostics, `/api/catalog` `kalico_features` and the Studio. FOC results depend on `kinematics.servo_pos_bw_hz` (25 Hz assumed until measured) and do not include servo tracking error. The coupled servo model (workspace map, ballbar) closes the TMC4671 cascade around each rotor through the current loop, with the `BIQUAD_T` notch in the loop when set (it costs belt-mode damping, as in Kalico's simulator); `servo_vel_bw_hz` defaults to the driver's 450 Hz auto-tune bandwidth, which puts the FOC AWD Y belt mode at ζ ≈ 0.11 (Kalico's simulator 0.13; the former 120 Hz default over-damped it to 0.40). **Simulation only, not hardware-verified.** Kalico's `scripts/sim_awd_corexy.py --machines` reads PrintSim specs and `printsim evaluate --json`; the keys it uses are pinned by `tests/test_kalico_recalibration.py`.
- **Chamber Thermal, CPAP Blower/Hose & Thermal-Mechanical Coupling (`printsim.thermal.chamber`, `fea/components.py`)**: Lumped thermal models for `100W`/`500W` PTC chamber heaters + `10/20 mm` PIR insulation, `WS7040`/`WM9290`/`WM7575` CPAP blowers (`15/18 mm` Darcy–Weisbach hose loss, exhaust heating, Kalico shared-duct min-PWM), stepper self-heating (drive-aware: run-current copper loss for open/closed-loop drivers, load-based for FOC) + `2 mm` PTFE mount isolation, and `F695`-in-Al CTE press-fit clearance warnings.
- **CAD-Backed Craig–Bampton Hardware Superelements (`printsim.cad_assets`, `use_cad_superelements`)**: Offline baking (`printsim cad bake` / `printsim list-assets`) via Gmsh Tet4/Tet10 + `scikit-fem` + VPT/RBE3 Craig–Bampton CMS into compact `superelement.npz` matrices + decimated `visual.glb` meshes. Includes **315 baked CAD assets** (**275 Craig–Bampton superelements** + 40 visual-only GLBs: 226 gantry/Z brackets, 16 toolheads, 14 hotends, 13 mounts/standoffs, 11 X-beams/rails, 8 toolhead boards, 7 carriages, 6 extruders, 6 frame braces, 5 eddy probes, 3 coupled assemblies) with `< 1 ms` runtime stiffness injection and 3D in-part displacement/stress recovery.
- **Transparent Lumped-Model Overrides & Model Confidence Audit (`model_overrides`, `model_confidence`)**: All 14 lumped catalog models expose their baseline & effective parameters (`effective_model_params`), support direct per-parameter overrides via `PrinterSpec.model_overrides` and the Studio **Advanced Mode** toggle, and report per-parameter confidence scores and citations in **WIP · Model Trust?**.
- **Shaper Focus / Subsystem Isolation (`subsystem_isolation`)**: Idealize (make rigid) any combination of `frame`, `gantry`, `belts`, `motors`, `toolhead`, or `bed` while preserving real moving masses—either via 1-click focus presets (**Frame**, **Gantry**, **Belts**, **Motors**, **Toolhead**) or individual toggles in the Studio **Shaper** tab, YAML, or CLI `--override subsystem_isolation.rigid_*=true`—so you can isolate and optimize one subsystem without others capping your shaper or achievable acceleration score.

</details>

## Core Capabilities

- **Parametric Assembly DSL, Klipper Import & OpenCASCADE STEP CAD (`printsim.schema`, `printsim.geometry.cad_b3d`)**: Declarative YAML/JSON/Python schema covering CoreXY, Cartesian Bedslinger, Delta, and custom node-and-member trusses, backed by datasheet materials and profiles — plus a provenance-tracked Klipper `printer.cfg` importer (`klipper_import.py`, separating configured vs. measured shaper frequencies and listing omitted fields), reproducible study `RunManifest` fingerprinting (`engine/manifest.py`), robust Pareto shortlist ranking under shared operating uncertainty (`engine/pareto.py`), fast-planner vs. SIL timing/junction cross-checking (`sil/planner_crosscheck.py`), and optional **`build123d` (OpenCASCADE B-Rep) STEP export** for full printer assemblies and parametric brackets with fillets, M5/M3 bolt holes, and NEMA17 patterns.
- **3D Frame FEA, Conformal Tet10 FEA, QM6-3D Hex8 FEA & SIMP Topology Optimization (`printsim.fea`)**:
  - 12-DOF 3D Euler–Bernoulli frame FEM (with Timoshenko transverse shear for high-$E/G$ composite tubes), consistent beam self-weight fixed-end moments, per-node bed rotary inertia, and QM6 MITC4 bolted shell panels (`_ALPHA_DRILL = 1e-3`).
  - **Conformal 3D Tetrahedral Continuum FEA (`tet_fem.py`)** via **Gmsh + scikit-fem** (`Tet10 P2` / `Tet4 P1`) with surface vertex stress recovery, isotropic metals & transversely isotropic FDM Z-layer properties, and ParaView `.vtu` export.
  - **Wilson–Taylor QM6-3D Solid Hex8 FEA (`solid_fem.py`)**, feature-aligned rectilinear bracket meshing (`bracket_designer.py` / `superelement.py`, with verified usable frequency-band & residual audits for Craig–Bampton reductions), and **3D SIMP Topology Optimization (`topology.py`)** with watertight STL export.
  - Coupled modal + 2-DOF drive eigenproblem (stepper rotor inertia + moving carriage/belt inertia, mount-mode receptance coupling for compliant feet, frame ballast, and suspended mounts; hot-chamber belt tension rise, CoreXY A/B tension-mismatch coupling, static parallelogram skew `compute_static_gantry_skew`, and opt-in gantry yaw DOF `enable_yaw` in `belt_drive_sim.py`), upstream Klipper multi-damping input shaper calibration (`ZV`, `ZVD`, `MZV`, `EI`, `2HUMP_EI`, `3HUMP_EI`), broadband spectral FRAC + band NRMSE (`adxl_calibration.py`), per-DOF Modal Assurance Fit (MAF) alongside MAC (`signoff.py`), and opt-in sparse Legendre PCE Sobol global sensitivity (`engine/pce_sensitivity.py`, `printsim signoff --pce-sensitivity`).
- **Manufacturable Cut-List, Stock Nesting & BOM (`printsim.geometry.bom`)**: Merges split structural members into physical cut lengths (including net butt-joint lengths), runs 1D stock bar nesting (`1000mm`/`2000mm` bars + saw kerf & scrap `%`), estimates belt/rail/smooth-rod/motor/bracket/filling/panel/fastener counts and costs, computes exact break-even quote thresholds for unpriced components (`breakeven_unpriced_budget_usd`) with noise-guarded cost-per-gain ratios, and exports to **JSON, CSV, or Markdown**.
- **Kinematics & Clearance (`printsim.kinematics`)**: CoreXY, Cartesian, and Delta analytic FK/IK + Delta Jacobian torque/RPM/workspace & tower-height checks, **24-motor NEMA 17/23 stepper & 3-phase SVPWM BLDC/AC servo catalog** (including 48 V Leadshine ELVM4010 and 310 VDC Delta ECMA 100 W / 400 W low-pole-pair servos) with pull-out torque-speed curves, torque-balance max velocity, and hot-copper TCR winding thermal equilibrium (Class B/F/H), decomposed static/dynamic belt `EA` with position-dependent free-span lengths, 2WD/AWD worst-direction accel limits, and tight-side overtension / slack-side slip checks.
- **Hotend FVM Thermal, Multi-Filament Rheology & Pressure Advance (`printsim.thermal`)**: 40-node 1D Finite-Volume axial temperature solver $T(z)$ honoring `chamber_temp_c`, **6-filament database** (`PLA`, `PETG`, `ABS`, `ASA`, `PA12-CF`, `TPU 95A`) with Cross-WLF shear-thinning viscosity & $T_g$ heat-creep thresholds, calibrated filament-path compliance & pressure-advance solver (`pressure_advance.py`, CAL-16: PrintDB per-polymer Tait PVT melt compressibility, Hertz–Mindlin drive-gear & stepper compliance, Lubinski–Mitchell guide bowing, Bowden capstan friction, chamber thermal softening, Klipper `K`, nonlinear advance curve, ooze volume, retraction floor, Euler buckling check, and extrusion transient), transient heat-up curves with explicit `reached`/`timeout`/`unreachable` reachability contracts for both hotend and heated bed, and lumped overhang/bridging cooling estimates.
- **G-code Lookahead, Time-Domain Metrology & Virtual Print (`printsim.gcode`)**: Parses Marlin/Klipper/OrcaSlicer G-code including compact syntax (`G1X100E3F600`), `G2`/`G3` arcs, `G4` dwells, `M204 T`, `M220`/`M221` speed/flow overrides, `SET_VELOCITY_LIMIT`, and E-only retracts with source line tracking and a structured command-coverage report; computes lookahead trapezoidal motion timings, enforces a unified physically achievable motion envelope (propagating stalled/zero-accel axes across `evaluate`, `signoff`, and virtual print), propagates transient extrusion/pressure-advance history across moves and evaluates per-segment drive torque/speed margin along actual path speeds and XY directions, scores print quality via discretization-invariant physical quantities (affected deposited length/volume, overload duration, worst local excursion) with independent simultaneous fault totals (`ok`, `ringing` in µm, `smoothing`, `underextrusion`, `step_skip`, `belt_slip`, `infeasible_motion`), preserves brief faults and extrema in subsampled toolpaths, and runs coupled ZOH time-domain metrology (`ballbar.py`) for **90° corners**, **Zig-Zag S-curves**, and **virtual ISO 230-4 circular ballbars**.
- **Verification, Benchmarking & Shared Agent Workflows (`printsim check`, `printsim shaper-benchmark`, `docs/workflows/`)**:
  - **Contract & Physics Invariant Gate (`printsim check` / `printsim check --physics`)**: Pass/fail gate validating every baked CAD asset and toolhead preset (orientation, units, port datums, L/R mirror pairs, preset offsets vs. CAD; tracked waivers in `src/printsim/cad_assets/contract_waivers.yaml` with 0 stale waivers allowed) plus FEA physics invariants (rigid-body invariance, SPD stiffness, mass conservation, perturbation monotonicity, and series stage-stiffness consistency) across all example specs (`2,956 passed, 0 failed, 2 waived, 2 skipped, 0 stale waivers across 463 targets`).
  - **Real-machine shaper regression gate.** Pass `--compare BASELINE --max-regression-pp 0.3` to compare frequency error on common machine, axis, shaper and measured-frequency combinations. The report lists added axes, changed targets and lost coverage. It also checks paired gold-standard rows, individual gold fits and controlled A/B sweep directions. Each benchmark entry records its measurement source and firmware. Of 116 named axes, 71 match under their recorded selection rule. The report scores all 116 under current Klipper, legacy Klipper and Kalico as well. It includes 77 recorded recommendations. The synthesized spectrum includes an upper mode at 1.4× the main peak, calibrated on Shake&Tune legends and raw CSVs. The damping comparison models the firmware Welch window, the end of the pulse test and the reported bandwidth estimator. Damping on 50 measured axes has **28.05%** mean absolute error and **−14.95%** mean signed error. [Benchmark criteria](docs/GOLD_STANDARD_MACHINES.md) · [Latest verification](docs/CODE_AND_MATH_REVIEW_2026-12-05.md#repair-verification)
  - **Studio Viewport Scene Check & Shared Agent Workflows**: `printsim studio-state --json` (`scene_check`) verifies that the 3D Web Studio draws the toolhead at the backend's Port 0, hotend mount, and nozzle tip datums (and, in the static FEA view, that the toolhead stays on its rail carriage, which now rolls by the solver's own node rotations, `static_fea.nodal_rotations_*_mrad`); `docs/workflows/add-cad-asset.md` (`add-cad-asset` skill) and `docs/workflows/review-cad-asset.md` (`asset-reviewer` read-only reviewer agent) provide identical shared procedures across Antigravity and Claude Code.
- **Interactive 3D Web Studio (`web/`)**: React + Three.js studio surfacing inertial nozzle flex vs. gravity sag, plane-removed bed plate flatness + tilt/settlement, dynamic belt tension breakdowns, live 3D modes (Assembly, Frame FEA heatmap, Animated Modal Vibration with Motion Amplification & Toolhead Focus/Explode, Adjoint Sensitivity, Virtual Print toolpath scrubber, **Curved Tet10 / QM6-3D Hex8 Solid Part FEA** with `.step`/`.stl` upload, and **3D SIMP Topology Optimization**), **Time-Domain Belt Drive Sim**, **Shake&Tune Diagnostics & Error Sources Trail**, **Runtime Print Settings & FEA Slicer Recommender**, **Klipper ADXL345 CSV Overlay & Auto-Fit**, **Klipper PSD & Step-Response (with `±5 Hz` peak-width envelope, Ghost Snapshot, Speed VFA harmonic markers, and Carriage ADXL vs. Nozzle-Tip comparison)**, **Synthetic Wall Surface Texture Preview** (draggable Unshaped vs. Shaped curtain), **90° Corner & Zig-Zag S-Curve Metrology**, **Pareto Trade-Off Frontier (`Flex @ 10k`)** charts, **BOM & Cut-List inspector**, **one-click Klipper `printer.cfg` copy**, **`#spec=` shareable build URLs**, and Studio downloads for DXF plates, BOM CSV, settings JSON, and topology-optimized bracket STL (bracket STEP and full-printer STL/STEP exports are local server/CLI/API/MCP only).

## Quickstart

### 1. CLI (Headless & AI Agent Workflows)

```bash
# Run full multiphysics evaluation on a preset (optionally specifying filament)
uv run printsim evaluate examples/voron_trident_300.yaml --filament abs
uv run printsim evaluate examples/flsun_v400_delta.yaml

# Compare & auto-fit a printer spec against real Klipper ADXL345 CSV resonance measurements
uv run printsim calibrate-adxl examples/voron_trident_300.yaml --x-csv resonances_x.csv --y-csv resonances_y.csv --fit

# What keeps a resonance graph from ZV, and what to fix first (CSV or simulated spec)
uv run printsim shaper-readiness resonances_x.csv resonances_y.csv --firmware klipper
uv run printsim shaper-readiness --spec examples/voron_trident_300.yaml

# Separate in-place belt stiffness from the rest of the drive: print the measurement plan, then fit
# the resonance measured at 3+ toolhead positions (u, v = fraction of X / Y travel)
uv run printsim belt-identify examples/voron_trident_300.yaml --axis X
uv run printsim belt-identify examples/voron_trident_300.yaml --axis X -p 0.5,0.1,66.0 -p 0.5,0.5,68.5 -p 0.5,0.9,74.0

# Simulate the belts in time along their real CoreXY path: tension in every span, span flapping and
# nozzle error on a 90 deg corner (also: line, shaker, gcode --gcode file.gcode), full vs lumped belt
uv run printsim belt-sim examples/corexy_voron_style.yaml --scenario corner

# Run pymoo NSGA-II multi-objective Pareto optimization (Cost vs Safe Accel vs Nozzle Flex)
uv run printsim pareto examples/voron_trident_300.yaml --pop 16 --gen 6

# Run native 25-tool stdio MCP server for Claude Desktop, Cursor, Antigravity & Gemini CLI
uv run printsim mcp

# Run autonomous 2-stage AI agent discovery & parametric bracket FEA demo
uv run python examples/agent_discovery_loop.py

# Run 3D Solid Hex8 FEA on a bracket preset or custom STL file
uv run printsim solid-fea --preset xy_motor_mount --material pa12_cf_printed
uv run printsim solid-fea --stl my_bracket.stl --material abs_printed --fx 80 --fz -40

# Run 3D SIMP topology optimization on a bracket & export watertight STL
uv run printsim topo-opt --preset corner_gusset --volume-fraction 0.45 --material pa12_cf_printed --out opt_gusset.stl

# Generate manufacturable cut-list, stock bar nesting & full hardware BOM
uv run printsim bom examples/voron_trident_300.yaml --csv trident_bom.csv
# A linear drive quote in gantry.linear_motor.unit_cost_usd covers one mover and stator pair.
# Without a quote, the BOM reports the known subtotal and lists the items awaiting prices.

# Machine-readable JSON output for AI agents (add --manifest to include a reproducible RunManifest)
uv run printsim evaluate examples/corexy_voron_style.yaml --json --no-segments --manifest

# Paired A/B uncertainty comparison, next-measurement VoI, Klipper config import & planner cross-check
uv run printsim compare-ab examples/voron_trident_300.yaml examples/voron_trident_300_awd.yaml --json
uv run printsim next-measurement examples/voron_trident_300.yaml examples/voron_trident_300_awd.yaml --json
uv run printsim import-klipper printer.cfg --base voron_trident_300 --json
uv run printsim planner-crosscheck examples/voron_trident_300.yaml --json

# Physical measurement campaign protocol & frozen validation coupon generator
# See docs/PHYSICAL_MEASUREMENT_CAMPAIGN.md
uv run python scripts/gen_validation_coupon.py --out /tmp/validation_coupon.gcode

# PrintDB Integration (optional install for shared hardware datasheets & physics constants)
uv pip install "git+https://github.com/Jumpybeetroot/PrintDB.git"

# Run evolutionary AI design optimization
uv run printsim optimize examples/cartesian_bedslinger.yaml --iterations 30 --objective rigidity --out optimized.yaml

# Export a 3D STL mesh, OpenCASCADE STEP CAD assembly, or 2D CNC/laser DXF plate kit
# (full-printer STL/STEP are CLI / API / MCP only; the Studio Export menu offers DXF plates, BOM CSV and share links)
uv run printsim export-stl examples/hyper_corexy_carbon.yaml --out hyper_corexy.stl
uv run printsim export-step examples/voron_monolith_awd.yaml --out monolith_awd.step
uv run printsim export-step --preset xy_motor_mount --out xy_motor_mount.step
uv run printsim export-dxf examples/voron_trident_300.yaml --part all_plates --out trident_plates.dxf

# Run conformal 3D Tet10 FEA (Gmsh + scikit-fem) on a B-Rep bracket or STEP file
uv run printsim tet-fea --preset xy_motor_mount --material pa12_cf_printed --vtu motor_mount.vtu

# List pre-baked CAD Craig-Bampton hardware superelements & run the zero-LLM local CAD pipeline
uv run printsim list-assets
uv run printsim cad inspect path/to/part.step
uv run printsim cad bake cad_recipes/my_part.yaml --fast   # cached Tet4 + 2x2 preview PNG + QA gate
uv run printsim cad verify                                 # verify all baked assets against QA invariants
uv run printsim check                                      # pass/fail gate: orientation, units, datums, L/R pairs, presets vs CAD (waivers in contract_waivers.yaml)
uv run printsim check --physics                            # + physics invariants on every example spec (rigid-body, SPD, mass, perturbation checks)
uv run printsim check examples/corexy_voron_style.yaml     # physics invariants for one spec
uv run printsim cad preview --asset toolheads/stealthburner -o sheet.png   # review sheet: ports, CoG, datum lines, expected orientation
uv run printsim cad parts toolheads/stealthburner          # list visual.glb sub-meshes, extents, and Port 0 / Port 1 overshoot
uv run printsim cad check-belts examples/voron_monolith_awd.yaml --xray-out /tmp/belt_xray.png   # 6-panel orthographic belt/pulley clearance X-ray
uv run printsim studio-state --json                        # live Studio state + `scene_check` (browser-drawn toolhead vs. backend datums)
uv run printsim cad fetch-onshape "https://cad.onshape.com/documents/<did>/w/<wid>/e/<eid>" --out cad_sources/part.step
uv run printsim cad fetch-onshape "https://cad.onshape.com/documents/<did>/w/<wid>/e/<eid>" --kind assemblies --out cad_sources/asm.step

# Zero-LLM diagnostics, A/B comparisons, real-machine shaper benchmarks & parallel SQLite-cached sweeps
uv run printsim diagnose examples/corexy_voron_style.yaml
uv run printsim compare examples/corexy_voron_style.yaml -O frame.bracing=gussets_and_flat_bars
uv run printsim shaper-benchmark --compare data/touchstones/shaper_baseline.json --max-regression-pp 0.3
uv run printsim shaper-benchmark --gold-audit                 # what each machine lacks to be gold standard
uv run printsim parse-shaper-output pasted.txt                # Klipper/Kalico output -> every fitted shaper as YAML
uv run printsim belt-rig-fit belt_rig.csv --ea-static-n 16900 # Two-length bench rig -> pure EA_dyn, tan(delta), C_clamp
uv run printsim mass-delta-stiffness 56.0 53.5 50.0           # +50 g bolted mass shift -> true k_eff & m_eff (or --base-csv/--added-csv for 4s Welch)
uv run printsim sweep sweeps/example_parametric_sweep.yaml --workers 4

# Kalico & Serval SIL/FIL virtual bench (open-loop stepper & FOC plants, cubic-poly continuity, 5-feature torture suite)
uv run printsim sil docs/dual_ouroboros_reference_spec.yaml --kalico ../kalico --report-html /tmp/sil_report.html
uv run printsim sil-serval examples/voron_monolith_awd.yaml --torture-suite --report-html /tmp/serval_torture.html
uv run printsim sil-serval examples/voron_monolith_awd.yaml --fleet
```

### 2. AI Agent & MCP Plug-and-Play Setup

Connect PrintSim directly to **Claude Desktop**, **Cursor**, **Antigravity / Windsurf**, **Gemini CLI**, or **LangGraph / OpenAI Agents** — see **[docs/AI_AGENT_INTEGRATION.md](docs/AI_AGENT_INTEGRATION.md)** for copy-paste config JSONs, MCP tool schemas, REST endpoints, zero-LLM local CLI workflows, and example engineering prompts.

### 3. Launch the Interactive 3D Web Studio

- **Zero-install Browser Studio (GitHub Pages)**: Open **[https://jumpybeetroot.github.io/PrintSim/](https://jumpybeetroot.github.io/PrintSim/)**. Built-in presets, 3D hardware GLB meshes, and BOMs load immediately from static pre-baked bundles while PrintSim's Python engine (`numpy`, `scipy`, `pydantic`, `pyyaml`) boots in a **2-worker Pyodide WebAssembly pool** (an interactive worker for instant slider edits + a dedicated heavy worker for Belt Sim, Deep/Sign-off Verify, Pareto/AI Optimize, SIMP Topology Opt, and ADXL auto-fit with live progress and instant cancel). Hardware Craig–Bampton `.npz` superelements (including all 177 Monolith variants) fetch on demand and persist in browser Cache Storage / Service Worker + IndexedDB, STL/DXF exports run offline with zero extra wheels, and the topbar **Browser WASM** pill lets you connect to a local `printsim serve` (`http://127.0.0.1:8000`) in 1 click to unlock native speed, Gmsh Tet10, and OpenCASCADE STEP export.
- **Local Studio (full native Gmsh Tet10, OpenCASCADE STEP, Kalico SIL/FIL & MCP Live Bridge)**:

```bash
# Build frontend once (if not already built)
cd web && npm install && npm run build && cd ..

# Start FastAPI backend + Web 3D Studio on http://127.0.0.1:8000 (with Python hot-reload)
uv run printsim serve --port 8000 --reload

# If using the Kalico SIL/FIL Virtual Bench with a Kalico checkout outside ../kalico:
KALICO_REPO=/absolute/path/to/kalico uv run printsim serve --port 8000 --reload
```

> **Note for Kalico SIL/FIL Virtual Bench users:** PrintSim auto-detects a Kalico/Klipper checkout from `KALICO_REPO` (or `PRINTSIM_KALICO_REPO`) and falls back to a sibling `../kalico` directory next to `printsim/`. Start `uv run printsim serve --port 8000 --reload` from a regular local terminal (rather than a workspace-sandboxed AI agent shell) so the backend has OS read permission to your sibling `kalico/` checkout; otherwise `/api/sil/run` will fail with `[Errno 1] Operation not permitted`. See [docs/KLIPPER_KALICO_SIL_AGENT_GUIDE.md](docs/KLIPPER_KALICO_SIL_AGENT_GUIDE.md) for full SIL setup.

For frontend hot-reload development, run `uv run printsim serve --port 8000 --reload` in one terminal and `cd web && npm run dev` in another (proxies `/api` to port 8000).

Changing the studio UI? Follow [docs/STUDIO_STYLE_GUIDE.md](docs/STUDIO_STYLE_GUIDE.md). `npm run build` runs a style check (`npm run check:style`) before compiling and fails on raw colours, off-scale sizes and unlabelled controls.

### 4. Run the Physics Verification Suite

```bash
uv run pytest -n auto -q --tb=short
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for architecture details, [docs/CODEBASE_MAP.md](docs/CODEBASE_MAP.md) for the auto-generated symbol/line-range map, [docs/MODEL_CONFIDENCE_AND_REFERENCES.md](docs/MODEL_CONFIDENCE_AND_REFERENCES.md) for the full 0–100% physics confidence ledger & engineering references, and [docs/monolith_discord_benchmarks.md](docs/monolith_discord_benchmarks.md) for empirical CoreXY input-shaper calibration benchmarks.

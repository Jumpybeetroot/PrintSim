# PrintSim AI Agent Integration Guide (v0.9)

PrintSim exposes a zero-setup **Model Context Protocol (MCP)** stdio server (`printsim mcp`), a **FastAPI REST API** (`printsim serve`), and a **Python SDK** so external AI agents (**Claude Desktop**, **Cursor**, **Antigravity / Windsurf**, **Gemini CLI**, **OpenAI / LangGraph**, and autonomous Python loops) can inspect catalogs, mutate printer YAML specs, batch-compare upgrades, design parametric brackets, run Hex8/Tet10 FEA, export printable STL/STEP CAD, and run end-to-end **Klipper/Kalico & Serval SIL/FIL motion & firmware verification** (see **[KLIPPER_KALICO_SIL_AGENT_GUIDE.md](KLIPPER_KALICO_SIL_AGENT_GUIDE.md)** and **[SERVAL_SIL_DEV_GUIDE.md](SERVAL_SIL_DEV_GUIDE.md)**).

---

For Kalico controller changes use the [local paired firmware lab](KLIPPER_KALICO_SIL_AGENT_GUIDE.md#paired-kalico-firmware-lab). Retain the baseline JSON separately, compare like workloads and inspect both the unshaped and emitted-pulse errors. Report any skipped coverage and distinguish simulated feedback from machine measurements.

Use [firmware-research](firmware_research.md) when comparing designs or testing predicted print quality. Preserve `summary.json` and the experiment database separately from the next output directory. Quote `passed`, `accepted`, violations, seed, workload coverage and replay IDs. A stock pass alone says nothing about which design to use. Export any disputed case with `firmware-replay`.

Use `--challenger tracking --challenges` for a [fixed comparison](firmware_research.md#five-parallel-studies). Report raw acceptance separately from any postprocessed timing or material results.

For a [friction study](firmware_research.md#friction-and-extrusion), compare both `extrusion` scores on each recorded path before attributing a print result to motion. Report the individual budget failures even when the average improves.

In [adaptive runs](firmware_research.md#adaptive-drag-campaign), check for fresh post-switch estimates and changed knots. Report observation coverage and latency separately from movement accuracy.

Use [independent payload controls](firmware_research.md#acceleration-and-payload-campaign) before attributing an estimated force during acceleration to rail resistance. Report the new validation paths separately.

Read the [six-design validation matrix](firmware_research.md#motion-preview-and-pressure-timing) after checking the frozen candidate. Compare a single E schedule across controllers, then compare schedules within one trace.

For [contour comparisons](firmware_research.md#contour-constrained-preview), keep peak and RMS path regressions separate from changes in tracking RMS and deposition cost.

In [load-change tests](firmware_research.md#rapid-withdrawal-after-a-load-change), report the number of runs that reached the target while moving alongside paired settling times. Use the full archive for timing.

Prefer [precision experiments](KLIPPER_KALICO_SIL_AGENT_GUIDE.md#precision-experiments) for firmware comparisons. Check `advanced.ff_table_policy`, both boards’ learned signs, the DC energy residual, geometric error and the workload digest. Inspect `optimization.validation_jobs` individually when using the validation suite. A passing reference with no better candidate is not an improvement. Preserve the measurements and leave physical settings unchanged.

Use the [advanced lab](KLIPPER_KALICO_SIL_AGENT_GUIDE.md#coupled-dq-drive-frame-temperature-and-packet-timing) for controlled firmware experiments. Keep the validation path independent of training. Report trial constraints, thermal assumptions, transport settings and validation results before interpreting a proposed gain change.

## Measurement and upgrade workflows

Use [`printsim compare-measured` or `POST /api/upgrades/measured`](MEASURED_UPGRADES.md) with an original measurement on a declared axis and observable. Use [`POST /api/upgrades/optimize`](UPGRADE_OPTIMIZER.md) to rank priced hardware combinations within a USD budget. Preserve the scope of quick results. In [virtual print reports](PRINT_DEFECTS.md), separate local smoothing displacement and flow warnings from measured finished dimensions.

Use [`POST /api/print/preview`](PRINT_DEFECTS.md#data-and-limits) for isolated `configured` (default), `recommended` and `stress` runs with the same printer and optional G-code. For a feasible build, `recommended` uses `motion_limits.achievable_max_accel_mm_s2` even above the configured acceleration. Quote `virtual_print.limits.accel_mm_s2` and `peak_accel_mm_s2` separately, with mode and source. `/api/simulate` scores the reference cube at the lower of configured and achievable acceleration, or the original Configured file. Changing the inspection tolerance leaves both scores and simulations untouched.

## 1. Plug-and-Play MCP Server Setup

All MCP clients talk to PrintSim over line-delimited JSON-RPC 2.0 on `stdin`/`stdout` via:

```bash
uv --directory /absolute/path/to/printsim run printsim mcp
```

Replace `/absolute/path/to/printsim` with your local clone path (for example, `/Users/you/Projects/printsim`).

### Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or `%APPDATA%\Claude\claude_desktop_config.json` (Windows):

```json
{
  "mcpServers": {
    "printsim": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/printsim", "run", "printsim", "mcp"]
    }
  }
}
```

### Cursor

Add to `.cursor/mcp.json` (project-level) or `~/.cursor/mcp.json` (global):

```json
{
  "mcpServers": {
    "printsim": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/printsim", "run", "printsim", "mcp"]
    }
  }
}
```

### Antigravity / Windsurf

Add to `~/.gemini/antigravity/mcp_config.json` (Antigravity) or `~/.codeium/windsurf/mcp_config.json` (Windsurf):

```json
{
  "mcpServers": {
    "printsim": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/printsim", "run", "printsim", "mcp"]
    }
  }
}
```

### Gemini CLI

Add to `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "printsim": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/printsim", "run", "printsim", "mcp"],
      "trust": true
    }
  }
}
```

---

## 2. MCP Tool Reference (33 of 33 Tools Documented)

| # | Tool Name | Key Inputs | When to Use |
| :--- | :--- | :--- | :--- |
| 1 | `list_catalog` | `{}` | First step in any agent session: lists all `materials` (43), `profiles` (41), `filaments` (6), `steppers` (35), `toolhead_presets` (24), `hotend_presets` (19), `extrusion_fillings`, `gantry_brackets` (16), `gantry_hardware_kits` (14), `gantry_xy_joints` (10), `bed_mounts` (14), `frame_feet` (7), `bench_surfaces` (5), `suspension_lines` (5), `z_drive_mechanisms` (12), `z_rail_profiles` (7), `drive_types`, `x_rail_mounts`, `y_rail_mounts`, `input_shapers` (19), `kalico_features` (13), `part_presets`, `presets` (30), `presets_by_status`, `default_presets`, and `test_benchmark_presets`. |
| 2 | `get_preset_yaml` | `preset_id` | Fetch a ready-to-simulate printer YAML baseline (e.g., `voron_trident_300`, `voron_monolith_awd`, `corexy_voron_style`, `cartesian_bedslinger`, `delta_racer`, `hyper_corexy_carbon`). |
| 3 | `evaluate_printer_yaml` | `yaml_text`, `filament_id?`, `gcode_text?`, `toolhead_rel_pos?`, `panel_mesh_n?`, `bed_mesh_n?`, `accel_override_mm_s2?` | Full multiphysics simulation (3D frame FEA + nozzle-tip lever twist, modal resonance + Klipper ADXL345 shaper, belt/stepper dynamics, FVM hotend thermal, `pressure_advance` filament-path compliance / Klipper `K` / ooze / retraction floor / buckling report, virtual G-code print). Use `toolhead_rel_pos` (e.g., `[0.5, 0.5, 0.05]` vs `[0.5, 0.5, 0.95]`) to probe bed/gantry Z-height sensitivity. |
| 4 | `mutate_and_compare_printer` | `yaml_text`, `candidates`, `rank_by?`, `filament_id?`, `toolhead_rel_pos?` | Batch-evaluate multiple design hypotheses in one call using dot-path overrides (e.g., `frame.extrusion_filling`, `gantry.bracket_material`, `gantry.x_rail_mount`, `toolhead.cog_offset_mm`, `frame.custom_members`). Returns baseline, ranked candidates with exact deltas (`delta_score`, `delta_freq_hz`, `delta_accel_mm_s2`, `delta_deflection_um`, `delta_cost_usd`), and `best_yaml`. |
| 5 | `optimize_printer_yaml` | `yaml_text`, `objective?`, `iterations?` | Run single-objective evolutionary search (`balanced`, `speed`, `rigidity`, `budget`) across frame profiles, bracing, gantry beams, belts, and hotend specs. |
| 6 | `optimize_printer_pareto` | `yaml_text`, `population_size?`, `generations?`, `filament_id?` | Run `pymoo` NSGA-II multi-objective optimization trading off Build Cost (`$`), Safe Max Acceleration (`mm/s^2`), and Nozzle-Tip Deflection (`um`). |
| 7 | `generate_printer_bom` | `yaml_text`, `stock_length_mm?` | Generate manufacturable extrusion cut-lists, 1D stock bar nesting plans, fastener/belt/motor/panel BOM, and total build cost (`$`). |
| 8 | `design_and_test_bracket` | `bracket_type?`, `arm_length_mm?`, `height_mm?`, `wall_thickness_mm?`, `rib_thickness_mm?`, `bolt_hole_mm?`, `fillet_mm?`, `material_id?`, `force_n?`, `fdm_anisotropic?`, `engine?`, `output_stl_path?`, `output_step_path?` | Parametric bracket designer (`corner_gusset`, `motor_mount`, `xy_joint_l_bracket`) with fast ~0.1s Hex8 voxel FEA or conformal `build123d` + Gmsh `tet10` FEA, plus direct watertight STL and OpenCASCADE STEP CAD export. |
| 9 | `run_solid_part_fea` | `preset?` or `stl_path?`, `material_id?`, `fixed_face?`, `load_face?`, `force_n?`, `fdm_anisotropic?` | Run 3D Hex8 continuum FEA (with optional FDM Z-layer anisotropy) on a built-in part preset or an existing local `.stl`/`.obj` file. |
| 10 | `run_tet_part_fea` | `preset?` or `step_path?`, `material_id?`, `order?`, `fixed_face?`, `load_face?`, `force_n?`, `fdm_anisotropic?` | Run high-accuracy curved `Tet10` (`order=2`) or `Tet4` (`order=1`) FEA via Gmsh + `scikit-fem` on a built-in B-Rep preset or a local `.step` CAD file. |
| 11 | `optimize_part_topology` | `preset?`, `material_id?`, `target_volume_fraction?`, `iterations?`, `force_n?`, `preserve_boundaries?`, `output_stl_path?` | Run 3D SIMP topology optimization to carve weight out of a bracket/mount while preserving stiffness and boundary faces, with optional watertight STL export. |
| 12 | `export_printer_stl` | `yaml_text`, `output_path` | Export a 3D solid STL/OBJ/GLB assembly mesh of the full printer. |
| 13 | `export_printer_step` | `yaml_text`, `output_path` | Export an exact OpenCASCADE ISO-10303-21 B-Rep STEP CAD assembly (via `build123d`) for FreeCAD/Fusion 360/SolidWorks. |
| 14 | `export_printer_dxf` | `yaml_spec`, `output_path`, `part?` | Export 2D CNC/laser-cut DXF drawings (`all_plates`, `panels`, `gussets`, `motor_plates`, `bed_plate`) with exact M5/M3/NEMA17 cutouts. |
| 15 | `run_deep_frame_verify` | `yaml_text`, `filament_id?`, `deep_mesh_n?`, `deep_bed_mesh_n?`, `toolhead_rel_pos?` | Compare fast vs fine MITC4 shell & bed-plate mesh convergence (`verify_printer_deep`) for frame deflection, stress, and modal stability. |
| 16 | `run_signoff_verification` | `yaml_text`, `filament_id?`, `deep_mesh_n?`, `deep_bed_mesh_n?`, `workspace_grid_n?`, `include_z_extremes?`, `include_pce_sensitivity?`, `pce_samples?`, `pce_degree?` | Final check before recommending a design: fine-mesh convergence, real multi-position workspace FEA (worst-case resonance and safe accel with their positions), 90% parametric uncertainty bands with ranked drivers (lumped stiffness + toolhead mass; a lower bound on total error), optional sparse Legendre PCE global sensitivity ($S_i, S_{Ti}, S_{ij}$ via OMP + analytical LOO), and five pass/caution/fail readiness gates. Returns `verdict`, `checks`, `workspace_fea`, `uncertainty`, and optional `pce_sensitivity`; see `docs/PHYSICS_AND_MATH.md` § Sign-Off Verification for the gate limits. |
| 17 | `analyze_sensitivity_hotspots` | `yaml_text`, `filament_id?`, `toolhead_rel_pos?` | Compute static adjoint and Fox–Kapoor modal eigenvalue sensitivities per structural member, shell panel, and joint to identify highest-ROI stiffening hotspots. |
| 18 | `condense_bracket_superelement` | `bracket_type?`, `material_id?`, `arm_length_mm?`, `height_mm?`, `wall_thickness_mm?`, `rib_thickness_mm?`, `rib_count?`, `bolt_boss_thickness_mm?`, `bolt_hole_mm?`, `fillet_mm?`, `n_modes?`, `fdm_anisotropic?`, `interface_mode?` | Condense a parametric 3D bracket into a 12×12 Craig–Bampton superelement (with usable frequency-band audit) for fast injection into the full-printer FEA assembly. |
| 19 | `shaper_zv_readiness` | `csv_text`, `axis?`, `shaper_firmware?`, `shaper_ei_defs?`, `scv_mm_s?`, `max_smoothing_mm?` | Read one axis's resonances CSV (or raw ADXL log) the way SHAPER_CALIBRATE does. Returns the shaper that firmware recommends and `zv_readiness`: what stands between the graph and ZV (each peak's share of ZV's leftover vibration, whether ZV wins without it, main-peak width against ZV's limit) and ordered causes and fixes. |
| 20 | `calibrate_adxl_csv` | `yaml_spec`, `axis_x_csv?`, `axis_y_csv?`, `max_freq_hz?`, `fit_parameters?` | Compare measured resonances CSVs (or raw ADXL logs) with the simulated graphs: peak, damping ratio, overlay correlation, both shaper picks, `zv_readiness`, and root-cause diagnostics. With `fit_parameters=true` it also fits belt tension and the rail/corner knobs and returns `fitted_spec`. The measured side is read the way SHAPER_CALIBRATE reads it (see below). |
| 21 | `check_kalico_fine_detail` | `yaml_text`, `speed_mm_s?` | Run Kalico's fine-detail path check (reimplemented `sim_awd_corexy.py --paths`) on a printer for the usable-acceleration figures of belt-stretch compensation instead of the interpolated tables: per axis stock, corner, whole-chain, fine-detail and expected usable acceleration (with what sets it), at PrintSim's own bed spread and Kalico's ±5% / ±12.3%, with and without the map, and the second mode's share at the nozzle by bed position. About half a minute. Simulated, not hardware-verified. |
| 22 | `run_virtual_printer_session` | `spec_yaml?` or `spec_path?`, `gcode_commands?` (multiline string), `kalico_repo?`, `printer_cfg_text?`, `probe_kind?`, `time_scale?` | Boot a live closed-loop Virtual MCU (`klippy.py` over UDS) against PrintSim's 3D plant (`G28`, `QGL`, `PROBE`, `BED_MESH_CALIBRATE`, `PID`/`ControlMPC`/runaway, `ADXL345`/`SHAPER_CALIBRATE`, TMC2209 UART/sensorless homing). |
| 23 | `compare_firmwares_sil` | `spec_yaml?` or `spec_path?`, `gcode_text?`, `benchmark_name?`, `firmwares?`, `baseline_name?`, `shaper_type_override?`, `use_live_binary?`, `allow_live_fallback?`, `enable_postprocess?`, `kalico_repo?` | Run side-by-side multi-firmware SIL A/B comparisons (Kalico, Klipper, Serval, Marlin, RepRapFirmware) on the shared 3D multiphysics plant, including live binary `klippy.py` step-stream mode (`use_live_binary=true`). |
| 24 | `run_virtual_print_metrology` | `spec_yaml?` or `spec_path?`, `layers?`, `layer_height_mm?`, `line_width_mm?`, `feed_mm_s?`, `pa_mode?` (`recipr`, `power_law`, `linear`, or `none`), `use_live_klippy?`, `plant_mode?`, `enable_foc_host_table_ff?`, `use_cpap_lookahead?`, `kalico_repo?`, `shaper_type?`, `enable_shape_aware?`, `corner_spline_tolerance_mm?`, `include_mesh?`, `export_stl_path?`, `export_ply_path?` | Generate and measure a virtual calibration coupon with 3D bead/ringing/thermal metrology. Optionally export the bead mesh (STL/PLY). |
| 25 | `inspect_sil_replay_bundle` | `bundle_path?`, `bundle_b_path?`, `spec_path?`, `baseline_firmware?`, `candidate_firmware?`, `top_k_events?` | Inspect recorded telemetry or generate and diff two deterministic SIL replay bundles. |
| 26 | `belt_sim` | `yaml_text`, `scenario?` (`corner` \| `line` \| `shaker` \| `gcode`), `axis?`, `gcode_text?`, `speed_mm_s?`, `accel_mm_s2?`, `shaper?`, `shaper_freq_hz?`, `include_series?`, `enable_yaw?` | CoreXY only. Time-domain belt drive simulation along the exact belt path: tension of every span over the move (min / max / mean, slack %), each free span's flapping (peak, ringing frequency, frequency at rest), nozzle error during and after the move (for the full belt and for today's lumped one-spring-per-branch belt), loop-length change across the bed, and optional gantry beam-yaw DOF (`enable_yaw=true`) reporting dynamic racking (`yaw_peak_mrad`) and static A/B mismatch parallelogram skew (`static_skew`). Rigid frame. Same as `printsim belt-sim` and `POST /api/belt-sim`. |
| 27 | `run_kalico_sil` | `spec_yaml?` or `spec_path?`, `kalico_repo?`, `frame_profile?`, `gcode_text?`, `printer_cfg_text?`, `advanced?`, `monte_carlo_trials?`, `wire_plant?`, `plant_mode?` (`foc` \| `open_loop_stepper`), `nonlinear_belt?`, `foci_backend?`, `strict?`, `whatif?` | Run PrintSim's Kalico Software/Firmware-in-the-Loop (SIL/FIL) virtual bench coupling a printer's 25 kHz multiphysics plant to a local Kalico checkout's real Python host extras and compiled `src/tmc4671_sync.c` C-ISR. Returns `printer_name`, `kalico_repo`, `passed`, `plant`, `scenarios`, optional `advanced` (5 suites), optional `wire_plant` (real `klippy.py` `queue_step`/`PWM`/`FF` wire replay into FOC or open-loop stepper plant), and optional `nonlinear_belt_sil` (`belt_drive_sim.py` + yaw-racking comparison). Same contract as `POST /api/sil/run` and `printsim sil`. |
| 28 | `evaluate_serval_trajectory` | `spec_path?`, `trajectory_path?`, `drive_type?` (`open_loop_stepper` \| `foc_closed_loop`), `bowden_length_mm?`, `fleet?` | Evaluate a Serval (`dderg/kalico`) or planner-agnostic piecewise-cubic `.json`/`.jsonl`, sampled `.csv`, or `.npz` trajectory on PrintSim's coupled 2D open-loop stepper or closed-loop FOC plant. Audits $C^0/C^1/C^2$ continuity, `shaped_corner` claimed-vs-actual geometric error, `mode_inverse` `df ∈ [-6%, +6%]` + bed-corner mistuning, missed steps, and follower-axis PA saturation. Same contract as `POST /api/sil/serval` and `printsim sil-serval`. |
| 29 | `compare_serval_trajectories` | `baseline_path`, `candidate_path`, `spec_path?`, `drive_type?`, `report_html_path?` | Run an A/B Pareto diff between two trajectories on the coupled 2D stepper/FOC plant, returning `delta_duration_ms`, `delta_worst_geom_err_um`, `delta_mistuned_err_um`, `pareto_verdict`, and an optional self-contained dark HTML/SVG overlay report. |
| 30 | `export_kalico_state_shape` | `yaml_text`, `shaper_profile?`, `planner_profile?` (`c2_spline` \| `global_c2` \| `trapezoidal`), `include_z_sweep?`, `blend_time_s?` | Export a ready-to-paste Kalico state- & shape-aware shaping `printer.cfg` block (`[input_shaper]`, `[belt_frequency_map]`, `[shape_aware_shaping]`, `[gcode_arcs]` with `shaper_pre_expand: True`) from PrintSim's 3D FEA model, including bed-center-anchored 5×5 XY grid, optional 3-height Z sweep, CoreXY off-diagonal cross-coupling gain, secondary modes, and bedslinger Y moving mass. Same contract as `POST /api/export-kalico` and `printsim export-kalico`. |
| 31 | `get_live_studio_state` | `include_yaml?` | Read the currently open 3D Web Studio session state (active spec, view mode, metrics, and `scene_check` datum verification) from the local `printsim serve` bridge. |
| 32 | `update_live_studio` | `yaml_text?`, `overrides?`, `view_mode?`, `selected_mode_idx?`, `fea_load_case?`, `fea_scale?`, `toolhead_rel_pos?`, `filament_id?` | Push live configuration edits, dot-path overrides, or 3D viewport mode/camera/animation state changes directly into the connected browser Studio tab. |
| 33 | `capture_studio_viewport` | `frames?`, `delay_ms?`, `timeout_s?` | Request 1 or more PNG screenshots directly from the connected Three.js Web Studio viewport for visual inspection of assembly fitment, FEA heatmaps, or animated modal shapes. |

---

For budget searches, check `total_cost_usd` in the BOM. A null value means at least one part lacks a price. `known_subtotal_usd` sums the priced lines, and `unpriced_items` lists the missing SKUs. For an independent linear axis, `gantry.linear_motor.unit_cost_usd` is the price of one mover and stator pair. A supplied zero is a known price. Cost-based Pareto results include `unpriced_feasible_count` for physically feasible designs omitted from ranking. A single-objective budget search with missing quotes returns `status="unpriced"` and a null `best_spec`.

PrintSim's [retail price catalog](../src/printsim/schema/retail_prices.json) is an offline USD snapshot of vendor listings. BOM JSON and CSV report each line's `price_basis`. A retail line uses a matched listing, an estimate uses a budget allowance, and a specified line uses a price from the printer spec. An included line is priced as part of another BOM line. Some listings cover only part of an assembly. The BOM shows the listing as a reference and uses at least that amount in its estimate. Per-piece and per-meter prices prorate packs and cut lengths. Totals exclude shipping, duties, sales tax, and checkout pack rounding.

To refresh a listing, match the exact hardware variant and record its vendor URL, USD price, quantity in BOM units, and checked date. For instance, a 100 mm belt listing has a quantity of `0.1` because the BOM prices belts by the meter. Refresh verification with `uv run pytest tests/test_bom.py tests/test_bom_breakeven.py tests/test_run_manifest.py tests/test_wasm_dispatch.py -q`.

## 3. Ready-to-Use AI Agent Workflow Prompts

### Prompt A: Discover the Stiffest Sub-\$1,200 300mm CoreXY
> "Use `list_catalog` and `get_preset_yaml` (`voron_trident_300`). Run `mutate_and_compare_printer` with `rank_by='stiffness'` testing 5 targeted upgrades: (1) `bolted_structural` 4mm `aluminum_5052_sheet` panels, (2) `epoxy_granite` extrusion filling, (3) `ppa_cf_printed` gantry brackets, (4) `bottom` X-rail + `inner` Y-rail mounts, and (5) `extrusion_3030` frame. Then run `generate_printer_bom` on the best sub-\$1,200 combination and report the exact cost, frequency, and nozzle deflection."

### Prompt B: Design and FEA-Verify a Lightweight PPA-CF Corner Gusset Bracket
> "Using `design_and_test_bracket`, sweep `corner_gusset` geometries in `ppa_cf_printed` under `force_n=[60, 0, 0]` varying `wall_thickness_mm` (`3.5` to `8.0`) and `rib_thickness_mm` (`0` to `8.0`) with the fast `hex8` engine to maximize `specific_stiffness_n_per_mm_per_g` while keeping `safety_factor >= 5.0`. Then verify the winning dimensions with `engine='tet10'` and export both `.stl` and `.step` files."

### Prompt C: Compare Front vs Bottom X-Rail Mounting & Extrusion Fillings
> "Load `corexy_voron_style` via `get_preset_yaml`. Use `mutate_and_compare_printer` to compare `gantry.x_rail_mount` (`front`, `top`, `bottom`, `dual_top_bottom`) combined with `frame.extrusion_filling` (`none`, `silica_sand`, `epoxy_granite`, `uhpc_grout`). Also run `evaluate_printer_yaml` at `toolhead_rel_pos=[0.5, 0.5, 0.05]` vs `[0.5, 0.5, 0.95]` on the top candidate."

---

## 4. HTTP REST API (FastAPI Server)

Start the local HTTP server (also serves the Three.js Web Studio):

```bash
uv run printsim serve --host 127.0.0.1 --port 8000
```

All **53** FastAPI endpoints (`src/printsim/api/server.py`) and their Pyodide WebAssembly browser parity (`src/printsim/wasm_dispatch.py`):

| Method & Path | WASM? | Purpose |
| :--- | :---: | :--- |
| `GET /api/health` | Yes | Backend / Pyodide worker health & optional capability check (`cad`, `tetfea`, `pymoo`, `kalico_repo`) |
| `GET /api/catalog` | Yes | Full materials, profiles, steppers, toolheads, hotends, fillings, brackets, kits, rail mounts & presets (`acm_dibond` carries `sandwich` skin/core section data) |
| `GET /api/presets/{preset_id}` | Yes | Preset JSON spec + `yaml_text` |
| `GET /api/assets/hardware` | Yes | Baked CAD hardware asset index (`?full=true` includes internal `explicit_joint_report`); `GET /api/assets/hardware/{category}/{asset_id}/visual.glb` (FastAPI/static pages) serves PBR GLBs |
| `POST /api/simulate` | Yes | Full multiphysics simulation (`yaml_text` or `spec`, `filament_id`, `toolhead_rel_pos`). Set `record_studio_session: false` for what-if runs to preserve live Studio state |
| `POST /api/conduits` | Yes | Fast incremental 3D elastica umbilical/CPAP routing & conduit FEA recompute (`recompute_conduits_fast`) |
| `POST /api/print/preview` | Yes | Separate Configured / Recommended / Stress virtual print preview (`engine/print_preview.py`) without altering the main scorecard |
| `POST /api/compare-ab` | Yes | Paired A/B uncertainty interval & verdict (`baseline_spec`, `candidate_spec`, `primary_metric`, `n_samples=24`, `position_ref` default `gantry`; Studio passes `nozzle`) |
| `POST /api/next-measurement` | Yes | Rank baseline measurements by expected decision gain per effort (VoI; `position_ref` default `gantry`) |
| `POST /api/upgrades/measured` | Yes | Project one measured resonance frequency (CSV or Hz) across a baseline→candidate swap (`engine/measured_upgrade.py`) |
| `POST /api/upgrades/optimize` | Yes | Enumerate & rank budgeted upgrade packages on supported 2020 CoreXY builds (`engine/upgrade_optimizer.py`) |
| `POST /api/upgrades/compare-print` | Yes | Compare one fixed benchmark (`gcode_text: null`) or sliced G-code across `builds` using lower of configured & achievable motion limits |
| `POST /api/import-klipper` | Yes | Parse Klipper `printer.cfg` with provenance tags (`config_imported` vs `kit_default`) and separate configured vs measured shapers |
| `POST /api/manifest` | Yes | Generate reproducible study `RunManifest` fingerprint (`engine/manifest.py`) |
| `POST /api/verify/deep` | Yes | Fast vs fine MITC4 shell & bed-plate mesh convergence verification (`verify_printer_deep`) |
| `POST /api/verify/signoff` | Yes | Full 5-gate sign-off verification (3-level mesh convergence, workspace sweep, 90% uncertainty, optional PCE Sobol sensitivity) |
| `POST /api/optimize` | Yes | Single-objective evolutionary optimizer (`balanced`, `speed`, `rigidity`, `budget`) |
| `POST /api/optimize/pareto` | Yes | `pymoo` NSGA-II (or pure-NumPy fallback) Cost vs Safe Accel vs Nozzle Deflection Pareto frontier (WASM also exposes internal `POST /api/internal/eval-pareto-batch`) |
| `POST /api/recommend/motors` | Yes | Rank compatible XY stepper/servo motors & supply voltages for the active build (`engine/motor_recommender.py`) |
| `POST /api/vfa-sweep` | Yes | Speed-swept VFA ripple & microstep phase-correction analysis (`fea/mechatronics.py`) |
| `POST /api/belt-sim` | Yes | Time-domain CoreXY per-span belt tension, flapping & nozzle-error simulator (`fea/belt_drive_sim.py`) |
| `POST /api/bom`, `POST /api/bom/csv` | Yes | JSON or CSV manufacturable cut-list, 1D stock nesting, fasteners, and retail-priced BOM |
| `POST /api/fea/solid-part`, `POST /api/fea/solid-stl` | Yes | 3D Hex8 FEA on built-in bracket presets or base64 `.stl`/`.obj` uploads |
| `POST /api/superelement/bracket`, `POST /api/brackets/inject-evaluate` | Yes | Condense a parametric bracket to a 12×12 Craig–Bampton superelement and inject/re-evaluate it in a full printer |
| `POST /api/fea/topology-optimize`, `.../stl` | Yes | 3D SIMP topology optimization (JSON density field or watertight binary STL) |
| `POST /api/fea/tet-part`, `POST /api/fea/tet-step` | Native only | Gmsh + `scikit-fem` curved `Tet10`/`Tet4` FEA on B-Rep presets or `.step` uploads (WASM returns HTTP 400 stub) |
| `POST /api/calibration/adxl`, `.../fit` | Yes | Measured-vs-simulated ADXL CSV comparison & inverse parameter auto-fit with identifiability diagnostics |
| `POST /api/shaper/readiness` | Yes | Firmware shaper pick and ZV readiness for one measured axis (`csv_text`, `axis`, `shaper_firmware`, `shaper_ei_defs`, `scv_mm_s`, `max_smoothing_mm?`) |
| `POST /api/export-kalico` | Yes | Export 3D FEA Kalico state/shape `printer.cfg` block incl. `[gcode_arcs]` |
| `POST /api/export/stl`, `POST /api/export/dxf` | Yes | Full printer STL mesh and 2D CNC/laser DXF plate kit export (pure-NumPy/Python in WASM) |
| `POST /api/export/step`, `POST /api/export/part-step` | Native only | OpenCASCADE ISO-10303-21 B-Rep STEP export for full printer or parametric bracket (WASM returns HTTP 400 stub) |
| `POST /api/sil/run` | Native only | Kalico SIL/FIL virtual bench (`spec_yaml`/`spec_path`, `frame_profile?`, `gcode_text?`, `printer_cfg_text?`, `advanced?`, `monte_carlo_trials?`, `wire_plant?`, `plant_mode?`, `nonlinear_belt?`, `foci_backend?`, `strict?`, `whatif?`) using `KALICO_REPO` or sibling `../kalico` |
| `POST /api/sil/serval` | Native only | Planner-agnostic Serval SIL trajectory evaluator & A/B comparator (`trajectory_json`/`trajectory_csv`, `baseline_json`/`baseline_csv`, `drive_type`, `bowden_length_mm`, `fleet`) returning continuity, `shaped_corner`, mistuning, follower-PA audits & `xy_overlay` |
| `POST /api/sil/virtual-printer` | Native only | Live virtual boards (`gcode_commands`, optional `printer_cfg_text` with `{serial}` / `{serial_NAME}` placeholders) |
| `POST /api/sil/compare-firmwares` | Native only | Multi-firmware SIL A/B comparison across Kalico, Klipper, Serval, Marlin, and RepRapFirmware |
| `POST /api/sil/virtual-print` | Native only | 3D Virtual Print metrology & base64 Three.js mesh (`use_live_klippy`, `pa_mode` [`recipr`/`linear`/`none`], `plant_mode`, `enable_foc_host_table_ff`, `layers`, `layer_height_mm`, `line_width_mm`, `feed_mm_s`, `od_square_mm`, `id_hole_diameter_mm`, `use_cpap_lookahead`, `shaper_type`, `damping_ratio`, `corner_spline_tolerance_mm`, `enable_shape_aware`, `mesh_encoding`, `include_mesh`) |
| `POST /api/sil/replay-diff` | Native only | Deterministic SIL Replay Bundle diff & time-travel telemetry for Studio `SilTimeTravelDebugger` |
| `GET/POST /api/studio/state`, `GET /api/studio/commands`, `POST /api/studio/command`, `POST /api/studio/snapshot` | Native only | Live MCP ↔ 3D Web Studio bidirectional bridge (state sync, queued UI commands, viewport PNG capture) |
| `GET /api/jobs/{job_id}/progress`, `POST /api/jobs/{job_id}/cancel` | Native only | Live progress polling & cancellation (`X-PrintSim-Job-Id`, HTTP 499 on cancel) across heavy FastAPI jobs |

*Summary of Pyodide WASM parity (`src/printsim/wasm_dispatch.py`): **36** routes execute directly in the browser worker (including the internal batch evaluator `POST /api/internal/eval-pareto-batch`), **4** native CAD/Gmsh routes return explicit HTTP 400 stubs, and **14** local-server/SIL/Studio/job routes require `printsim serve`.*

### CLI Command Index (52 Top-Level Commands + `cad` & `kb` Groups)

To repeat a Studio **Move Head** reading, pass the same millimeter coordinates to `evaluate` or `manifest`. For the [Trident walkthrough](USER_GUIDE.md#repeat-the-test-from-the-command-line), use `uv run printsim evaluate examples/ldo_voron_trident_revd_300.yaml --filament pla --nozzle-mm 150 150 125 --json --no-segments --manifest`. The equivalent API inputs are `position_ref="nozzle"` and `toolhead_rel_pos=[0.5, 0.5, 0.5]`. Without the CLI option, the reference is the gantry. Check `collision.pose_clearance` before interpreting an off-center result.

Run `uv run printsim --help` (or `printsim <cmd> --help`) for full flags:
- **Core Simulation, Comparison & Optimization:** `evaluate`, `diagnose`, `compare`, `compare-ab`, `compare-measured`, `next-measurement`, `optimize`, `pareto`, `recommend-motors`, `sweep`, `manifest`, `verify`, `signoff`, `bom`, `import-klipper`, `serve`, `mcp`, `studio-state`.
- **Resonance, Shapers & Belts:** `calibrate-adxl`, `shaper-readiness`, `shaper-benchmark`, `shaper-freeze`, `shaper-score`, `parse-shaper-output`, `belt-sim`, `belt-identify`, `belt-rig-fit`, `mass-delta-stiffness`, `flow-benchmark`.
- **Solid FEA, Topology & Exports:** `solid-fea`, `tet-fea`, `topo-opt`, `export-stl`, `export-step`, `export-dxf`, `export-kalico`, `list-assets`, `bake-asset`, `check`.
- **Kalico / Serval SIL & Paired Firmware Lab:** `sil`, `sil-serval`, `sil-compare-fw`, `sil-replay`, `virtual-printer`, `virtual-print`, `calibrate-from-kalico`, `firmware-lab`, `firmware-research`, `firmware-attribution`, `firmware-diagnose`, `firmware-replay`.
- **CAD Pipeline Group (`printsim cad ...`, 8 subcommands):** `inspect`, `bake`, `verify`, `preview`, `parts`, `fetch-onshape`, `extract-pulleys`, `check-belts`.
- **Touchstone Knowledge Base Group (`printsim kb ...`, 11 subcommands):** `seed`, `ingest`, `search`, `stats`, `gaps`, `review`, `approve`, `forget`, `calibrate`, `discord-scan`, `sync-public`.

---

## 5. Python SDK, LangGraph & OpenAI Function Calling

### Direct Python Discovery Loop

Run the included two-stage autonomous discovery script:

```bash
uv run python examples/agent_discovery_loop.py
```

Or embed PrintSim's MCP tool dispatcher directly in any **OpenAI Agents SDK** or **LangGraph** tool wrapper:

```python
from printsim.mcp_server import TOOLS_SCHEMA, dispatch_tool

# 1. Expose PrintSim tools directly to OpenAI / LangGraph / Anthropic function-calling
openai_tools = [
    {
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t["description"],
            "parameters": t["inputSchema"],
        },
    }
    for t in TOOLS_SCHEMA
]

# 2. Execute any model tool call in-process with zero subprocess overhead
preset = dispatch_tool("get_preset_yaml", {"preset_id": "voron_trident_300"})
comparison = dispatch_tool(
    "mutate_and_compare_printer",
    {
        "yaml_text": preset["yaml_text"],
        "rank_by": "stiffness",
        "candidates": [
            {"name": "Bottom X-Rail", "overrides": {"gantry.x_rail_mount": "bottom"}},
            {
                "name": "PPA-CF + Epoxy Granite",
                "overrides": {
                    "frame.extrusion_filling": "epoxy_granite",
                    "gantry.bracket_material": "ppa_cf_printed",
                },
            },
        ],
    },
)
print(comparison["best_candidate_name"])
```

### Direct Python Physics API

```python
from printsim.engine import evaluate_printer, optimize_pareto_front
from printsim.fea.bracket_designer import design_and_evaluate_bracket
from printsim.schema import PrinterSpec

spec = PrinterSpec.from_yaml("examples/voron_trident_300.yaml")
report = evaluate_printer(spec, filament_id="abs", toolhead_rel_pos=(0.5, 0.5, 0.5))
print(report.scores.to_dict())

bracket = design_and_evaluate_bracket(
    bracket_type="corner_gusset",
    arm_length_mm=40.0,
    wall_thickness_mm=5.0,
    rib_thickness_mm=6.0,
    material_id="ppa_cf_printed",
    engine="hex8",
)
print(bracket["stiffness_n_per_mm"], bracket["specific_stiffness_n_per_mm_per_g"])
```

**Toolhead mass and a metal X-carriage.** `toolhead.carriage_mount_material` set to a metal swaps the
printed X-carriage for the CNC one in mass as well as stiffness, when the toolhead still has its
preset's `total_mass_g` and its CAD separates the carriage bodies. Read
`geometry.toolhead_structure.carriage_mount_mass_delta_g` (g, signed) and
`carriage_mount_mass_basis` (`cnc_carriage_swapped`, `printed_as_weighed`, `mass_entered_by_hand`,
`printed_carriage_mass_unknown`, `cnc_carriage_not_modelled`) to see whether it was applied. A
`total_mass_g` you set yourself is never changed.

**Reading the recommended acceleration.** `modal_fea.recommended_max_accel_mm_s2` is the lower of the
two axes' limits, and each axis's limit belongs to the shaper type Klipper's selection rule picks.
That rule is a hard either/or, so compare designs on `shaper_graphs.{x,y}.recommended_freq_hz` (or the
same shaper's `max_accel_mm_s2` in `candidates`) before reading a change in the headline number as
better or worse. `shaper_graphs.{x,y}.close_call` is set when the choice was within 15 % of a
threshold; it names the other shaper, its `other_max_accel_mm_s2` and `other_vibrations_pct`, whether
it was `"displaced"` or `"held_off"`, and the `margin_pct`:

```python
call = report.to_dict()["modal_fea"]["shaper_graphs"]["y"]["close_call"]
if call:
    print(call["selected_shaper"], call["selected_max_accel_mm_s2"], "vs", call["other_shaper"], call["other_max_accel_mm_s2"])
```

**Which firmware's pick.** `kinematics.shaper_firmware` selects whose automatic choice is reproduced:
- `"klipper"` (default): Klipper since commit c339bb0c (on master 2025-11-21). It hands ZV's recommendation to any shaper that leaves 10 % less vibration, so it almost never recommends ZV.
- `"klipper_legacy"`: Klipper before that change.
- `"kalico"`: Kalico main's own list: its six polynomial smoothers first, then MZV / EI / 2HUMP_EI (Kalico's EI definitions), no plain ZV. On a clean peak it recommends `KALICO_SMOOTH_MZV`, which Kalico's config calls `smooth_mzv` (`kalico_config_shaper_name`). An explicit `shaper_names` list is Kalico's whole pool, as `SHAPER_CALIBRATE SHAPERS=...` is. This is Kalico from 2026-11-02 on; before that Kalico ran Klipper's legacy calibration, so for an older Kalico install use `"klipper_legacy"` (the shaper benchmark does this for Kalico rows dated earlier).

**Which EI.** EI, 2HUMP_EI and 3HUMP_EI changed separately from the pick rule, so `kinematics.shaper_ei_defs` says which definition the firmware build had:
- `"auto"` (default): the rule's own. `klipper` and `kalico` fit the damping polynomials; `klipper_legacy` fits the closed forms, as Klipper v0.13.0 and earlier releases do.
- `"closed_form"`: Klipper before 2025-09-22 (5da026a337), Kalico before 2026-11-02.
- `"polynomial_missing_comma"`: Klipper 2025-09-22 to 2026-03-31, Kalico 2026-11-02 to 2026-11-18. A typo in 3HUMP_EI's table drops the cubic term of every 3HUMP_EI pulse.
- `"polynomial"`: Klipper since 0d1445a723 (2026-03-31), Kalico since 2026-11-18.

The fits differ by several Hz: the polynomial EI sits about 1.22x MZV's frequency on a clean peak (closed form 1.20x), 2HUMP_EI 1.56x (1.50x) and 3HUMP_EI 1.98x (1.80x). A run's own fit/MZV ratios therefore show which definition it ran. The virtual print's ringing and corner smoothing, the time-domain corner and ballbar metrology and the VFA sweep simulate the chosen shaper (recommended or hand-picked) with the same definition. `printsim shaper-readiness --ei-defs`, `POST /api/shaper/readiness` and the `shaper_zv_readiness` tool take the same values.

`shaper_graphs.{x,y}.shaper_firmware` echoes the rule and `shaper_graphs.{x,y}.shaper_ei_defs` the definition used. A close call's `test` is `"score"` (the 20 % / 5 % + 10 % rule) or `"zv_vibration"` (the ZV hand-over).

**The firmware's `max_smoothing`.** `kinematics.shaper_max_smoothing_mm` (default `null`, at least 0.05) is `[resonance_tester] max_smoothing` / `SHAPER_CALIBRATE MAX_SMOOTHING=`, under every rule. Each shaper's fit then walks the firmware's 0.2 Hz grid from the top down and, at the first frequency whose smoothing exceeds the limit, takes the least-vibration frequency above it, as Klipper and Kalico do. Any limit that binds replaces the usual score-based frequency choice, so set it only to the machine's real value. `shaper_graphs.{x,y}.max_smoothing_mm` echoes it, and is absent when unset. `shaper_zv_readiness` and `POST /api/shaper/readiness` take the same limit as `max_smoothing_mm`; the ADXL calibration report uses the spec's. ZV readiness ignores it. Shaper benchmark rows record a run's value as `firmware.max_smoothing_mm`, only when the source shows it.

**ZV readiness.** `shaper_graphs.{x,y}.zv_readiness` (and each axis of the ADXL calibration report, measured from the CSV) says how clean the graph is for ZV:
- `status` (`ready` / `close` / `not_ready`), `summary`, and the ZV and MZV fits with `accel_gain_pct`;
- `main_peak` (damping ratio against `damping_limit`);
- `peaks`, each with `kind` and `zv_leftover_share_pct`, and `zv_wins_without` when a refit with that peak flattened was run. On a simulated graph, the unresolved upper mode the model draws at 1.4× the main frequency has `stand_in: true`; it stands for the toolhead-side ringing measured graphs show, not a particular part ([`physics/02_modal_adjoint_shaper.md` §4.6](physics/02_modal_adjoint_shaper.md));
- ordered `actions` (`cause`, `try`), and a `firmware_note` saying what the chosen firmware does with it.

The verdict uses Klipper's rule from before November 2025, the one under which cleaning the graph alone earns ZV. Under the other two, a ready graph means ZV can be set by hand. From a shell: `uv run printsim shaper-readiness resonances_x.csv --firmware klipper`, or `--spec printer.yaml` for simulated graphs.

**How measured CSVs are read.** `calibrate_adxl_csv`, `shaper_zv_readiness` and their REST routes read a CSV the way Klipper's `calibrate_shaper.py` does. They take `psd_xyz` (all three sensor axes, so a rotated sensor still works) and divide it by frequency, using Kalico's low-frequency roll-off when `kinematics.shaper_firmware` is `kalico`. The division is skipped when the file has shaper columns, meaning SHAPER_CALIBRATE output, which is saved after that step. The band is 5–200 Hz. Every measured number in the ADXL report comes from that one PSD: peak, damping ratio, overlay, shaper pick, ZV readiness and the fit loss. So `measured_shaper` equals what `shaper_zv_readiness` returns for the same file and firmware. Each axis also reports `measured_psd_column` (`psd_xyz`, `psd_x+psd_y+psd_z`, or `sum of accelerometer axes` for a raw log) and `measured_psd_divided_by_frequency`. Before 2026-11-30 the report used the axis column (`psd_x` / `psd_y`) without the division; see `docs/physics/02_modal_adjoint_shaper.md` §4.4 for how results moved.

---

### Mounting, Ballast & Belt Tension Fields

| Field | Values | Effect |
| :--- | :--- | :--- |
| `frame.feet_type` | `rigid_bolted`, `rubber_feet`, `anti_vib_pads`, `paver_on_foam`, `suspended_lines` | Mount under (or above) the frame |
| `frame.suspension_line`, `frame.suspension_length_mm` | catalog `suspension_lines`; 50–5000 mm | Line material and free length when suspended |
| `frame.ballast_mass_kg`, `frame.ballast_location` | 0–200 kg; `base`, `top`, `distributed` | Dead weight on the frame corners |
| `gantry.belt.pretension_set_temp_c` | °C or null | Temperature at which `pretension_n` was set; null = already the operating tension |
| `gantry.belt.tension_mismatch_pct` | 0–80 % | CoreXY A/B belt tension difference |

### Kalico / Closed-Loop FOC Fields (simulation only, not hardware-verified)

Calibrated against Kalico's own simulator and shaper calibrator (2026-11-30); see
[`physics/02_modal_adjoint_shaper.md` §4.3](physics/02_modal_adjoint_shaper.md). `list_catalog` and
`/api/catalog` return `kalico_features: [{id, label, built, note}]`, which says which of these exist
in the Kalico firmware. Do not present a result that uses a `built: false` feature as something the
machine can run.

**Usable acceleration with belt-stretch compensation** ([§4.3.1](physics/02_modal_adjoint_shaper.md)).
`printsim evaluate --json`, `/api/simulate` and `evaluate_printer_yaml` return `kalico_usable_accel`
(`summary.kalico_usable_accel` on the MCP tool; `kalico_usable_accel` per candidate in
`mutate_and_compare_printer`): per axis `stock_shaper` / `stock_max_accel_mm_s2` (anchored to the
true stock auto baseline, kept distinct from `selected_shaper` / `selected_max_accel_mm_s2`),
`usable_accel_predicted_mm_s2` (Kalico's corner rule, an upper estimate), `usable_accel_whole_chain_mm_s2`
(0.85 of its gain), `usable_accel_fine_detail_mm_s2` (Kalico's fine-detail path check; `fine_detail.method`
says `interpolated` from Kalico's tables or `path_check` run on this machine, `fine_detail.held` which
inputs were outside the tables), `usable_accel_expected_mm_s2` (the smaller of whole chain and fine
detail, `expected_set_by`), `gain_*`, `potential_accel_mm_s2` / `potential_gain` / `potential_unlocked`,
`limiting_reason`, `next_unlock`, `gain_ladder` (ordered scenario steps on the axis's own bed spread),
`best_window_belt_periods`, `limiting_factor` (`rounding`,
`ringing`, `anchor`, `drive`), `motor_accel_factor`, `bed_spread_pct`, `freq_error_pct`,
`large_deflection`, `second_mode_fine_detail` (the second mode whose share of the nozzle's motion sets
the fine-detail figure: frequency, ratio, share, position), `belt_heat` (axis-frequency shift of a belt
tensioned at 22 °C and run at 60 / 85 °C, PrintSim's tension model and a community pluck measurement,
shift at low tension, whether a cold map stays within its residual hot), `second_mode` (Kalico's
earlier amplitude rule, reported only), `kalico_default_spread` (the same at Kalico's default ±5%), `no_map`,
`single_mode_drive_follows` and `flags`; every block carries `verification: "simulated, not
hardware-verified"`. `printsim diagnose --json` has the compact form, `printsim compare` six metric
rows (`kalico_usable_accel_{x,y}_{predicted,expected,fine_detail}_mm_s2`). `axis_modes_by_position`
lists, per axis at bed centre and both X edges, the other modes within 50% of the axis mode with their
peak toolhead acceleration relative to it, the earlier verdict, `second_mode_nozzle` (Kalico's two-mode
share at the nozzle of the nearest axis-excited mode above the belt mode within 2.2x, read from the two
peak heights, with the predicted second-peak height in a resonance graph divided and not divided by
frequency, for an accelerometer at nozzle height) and (CoreXY) the gantry racking mode over the
workspace grid. Only the advanced analysis computes them (`include_advanced_analysis=False` returns
`null`). The fine-detail figure is interpolated unless asked for: `printsim evaluate --fine-detail
[--fine-detail-speed 300]` or the MCP tool `check_kalico_fine_detail` (`yaml_text`, `speed_mm_s?`,
about half a minute) run the check. Quote "expected" with what sets it, and say it is simulated.
Safe wording: stretch compensation gives nothing without a belt-frequency map, about 1.4-1.5x with one
good to ±5%, about 2x at ±3%, and a second peak carrying 30% or more of the nozzle's motion caps it at
about 1.5-1.9x.

| Field | Values | Effect |
| :--- | :--- | :--- |
| `kinematics.drive_type` | `open_loop_stepper` (default), `closed_loop_stepper`, `foc_servo` | FOC results depend on `servo_pos_bw_hz`; the recommended acceleration is the shaper smoothing budget and does not include servo tracking error |
| `kinematics.servo_vel_bw_hz` | 20-500 Hz (default 450) | Velocity-loop bandwidth, sized on rotor + load inertia as the TMC4671 auto-tune does (andrewmcgr/tmc-4671 `velocity_bandwidth` default 450 Hz; Kalico's simulator sits at an equivalent 370-530 Hz). Sets how firmly the servo holds the rotor, so the coupled belt-mode damping and the FOC workspace spread: Monolith AWD Y ζ 0.11 at 450 Hz, 0.40 at 120 Hz |
| `kinematics.notch_filter_hz` | 15-300 Hz or unset | TMC4671 `BIQUAD_T` notch on the torque target, inside the velocity loop of the coupled model: it lowers the belt-mode damping (Kalico's simulator 0.13 → 0.07) and does not change the recommended acceleration |
| `kinematics.servo_pos_bw_hz` | 5-150 Hz (default 25) | Position-loop bandwidth, an assumption until measured. In Kalico's simulator it moves usable acceleration more than the smoother does (25 / 50 / 100 Hz: `smooth_mzv` 21,000 / 42,500 / 70,000 mm/s², `smooth_flatness_zvd` 62,500 / 42,500 / 24,500) |
| `kinematics.belt_freq_map`, `belt_freq_map_residual_spread_pct` | `true` / `false`; 0-50 (± %, default 3) | Built (`[belt_frequency_map]`). Scales single-zero `smooth_flatness`'s stretch term to the map residual (narrowing its frequency-spread derate in the stock shaper path as well as driving `kalico_usable_accel`, where it sees the map's error plus the large-deflection shift instead of the whole bed's); fixed-kernel `smooth_flatness_zvd` / `_ei` and `auto` stock shapers are unchanged |
| `kinematics.belt_freq_bed_spread`, `belt_freq_bed_spread_pct` | `workspace` (default), `fixed`, `larger`; 0-50 (± %, default 5, Kalico's default; 12.3 until 2026-12-02) | Belt-frequency error of an unmapped bed for the usable-acceleration figures: PrintSim's workspace map, a fixed value, or the larger. The figures at Kalico's default ±5% are always reported as `kalico_default_spread` |
| `kinematics.smoother_window_belt_periods` | `auto` (default) or 0.30-1.50 | `smooth_flatness` window. `auto` scans 0.35-1.30 for the best window within `smoother_max_motor_accel_factor` (default 2.0) |
| `kinematics.foc_ff_source` | `internal` (default), `host_table` | FOC feedforward. With `internal` the drive does not follow a compensating kernel: the usable figure is a 0.8x penalty. `host_table` (AWD and 2WD) follows it; never run on a board |
| `kinematics.input_shaper` | `smooth_flatness`, `smooth_flatness_zvd`, `smooth_flatness_ei` (plus the stock ids) | Kalico inverse-model smoothers, never auto-selected. Scored on the motor side (the recommendation) they reduce ringing and do not raise acceleration; the usable-acceleration figures score `smooth_flatness` on the toolhead side. `_zvd` / `_ei` are robust (about 0.76 / 0.81 of MZV's acceleration fitted over the default ±5% bed spread, 0.64 / 0.69 over ±12.3%). Single-zero `smooth_flatness` rings about 6% over ±5% and is derated to about four fifths (to about a third over ±12.3%). Motor acceleration overhead 1.169 / 1.127 / 1.087 (`motion_limits.shaper_l1_accel_factor`) |
| `kinematics.notch_filter_hz`, `notch_depth_db`, `notch_q` | Hz or null; 3-30 dB; 0.5-8 | TMC4671 `BIQUAD_T` notch. Built. A loop-stability device: no effect on recommended acceleration or the nozzle response; only its phase lag is checked |
| `kinematics.awd_sync_mode`, `awd_equalizer_bw_hz` | `none`, `torque_mirror`, `position_equalizer`; 0.5-15 Hz | Built, four-motor builds only |
| `kinematics.lpv_workspace_scheduling` | `true` / `false` | **Not built.** Shrinks the belt-frequency spread to 15%: restores single-zero `smooth_flatness` to about ZV level, about +25% on the robust kernels (still below MZV) |
| `kinematics.pin_rotor_ff` | `true` / `false` | Built (simulation only, not hardware-verified: `host_table` `ff_table_recoil_gain` + zero-SPI in-ISR `tmc4671_sync_config_recoil`). Rotor recoil cancellation: motor stiffness ×2.0, about +10% acceleration, bounded by removing the motor's compliance share (at most about +11% frequency, +23% acceleration) |
| `kinematics.mode_space_torque_ff` | `true` / `false` | Built (simulation only, not hardware-verified: `[belt_frequency_map]` `corexy_cross_coupling_gain` + `kin_shaper.c` `input_shaper_set_cross_map` + `[tmc4671_sync]` `mode_space_ff`). Cross-coupling and ballbar figures only |
| `kinematics.toolhead_imu_active_damping` | `true` / `false` | **Not built.** +0.07 damping ratio on the PSD graph and ballbar; no effect on recommended acceleration |

### Frame Topology & Panel Fields (VzBot-style builds)

| Field | Values | Effect |
| :--- | :--- | :--- |
| `frame.gantry_on_top_frame` | `true` / `false` (fixed-gantry CoreXY only) | Y rails bolt to the top-ring Y extrusions: the gantry plane is the top ring, no separate gantry ring or stub columns; `gantry_top_clearance_mm` is ignored and Z clearance uses the explicit bed/nozzle stack |
| `frame.side_panel_material` | material id or null | Left/right panel sheet when it differs from `panel_material` (e.g. 3 mm Al rear + polycarbonate sides) |
| `gantry.hardware_kit` | `monolith_printed_awd`, `monolith_printed_2wd`, `monolith_sheet_awd`, `monolith_sheet_2wd`, `monolith_ldo_cnc_awd`, `monolith_ldo_cnc_2wd` (plus Voron, Siboor CNC, and VzBot kits — **14** total in `GANTRY_HARDWARE_KIT_CATALOG`) | Printed, laser-cut aluminium sheet-metal, and LDO CNC Monolith Gantries, every published variant baked; the station follows belt width (6 or 9/10 mm), frame (V2 when `bed.z_drive: belted_quad_z`, else Trident), `gantry.motor_mount_protrusion`, `gantry.motor_shaft_layout` and the Z-joint fields. `PrinterSpec.resolve_gantry_kit_stations()` returns the asset ids. Sheet grade = `gantry.bracket_material` (`aluminum_5052_sheet` default, `aluminum_6061_t6`, `aluminum_7075_t6`) |
| `gantry.motor_mount_protrusion` | `full_travel` (default), `no_protrusion` | Monolith FT (mounts 4 mm outside the frame, full travel) or NP (inside the stock frame and panels); applies to every Monolith kit, LDO included |
| `gantry.motor_shaft_layout` | `long_shaft` (default), `standard_shaft` | Monolith 6 mm-belt stepper layout: long-shaft steppers on top in double shear, or standard-shaft steppers hung under the mounts. 9/10 mm belts always use long shafts |
| `gantry.carriage_mass_g` on a printed / sheet Monolith kit | 9 mm joints: 254.5 (printed) / 242.0 (sheet); 6 mm joints: 224.0 / 189.6 | The kit sets the 9 mm value; with 6 mm belts set the 6 mm one by hand (dressed pairs 198.5 / 228.0 and 168.0 / 175.6 g with MGN9H blocks, `scripts/monolith_xy_pair_mass.py`) |
| `gantry.hardware_kit` | `vzbot_330_awd`, `vzbot_330_2wd` (+ Voron/Siboor/Monolith kits) | CAD-baked VzBot rear motor mounts, front AWD/2WD mounts and XY joints, plus kit settings (MGN9H top X, inner MGN12H Y, 6 mm GT2 at 22 N) |
| `gantry.xy_joints` | `kit` (default), `dderg_milled_mgn9h_ti`, `dderg_milled_mgn9h_ldo_shaft`, plus **Highly Experimental (unbuilt generated SLM concepts)**: `slm_ti_organic_mgn9h`, `apex_f1_al_mono_mgn9h`, `apex_f1_ti_mono_mgn9h`, `apex_f1_al_split_mgn9h`, `apex_f1_ti_split_mgn9h`, `apex_f1_unibody_simp_al_mgn9h`, `apex_f1_unibody_gen_al_mgn9h` | Aftermarket XY-joints fitted in place of the kit's own; Monolith × LDO CNC kits only. `PrinterSpec.apply_gantry_xy_joints(id)` also sets `gantry.y_rail_profile: mgn9_rail`, `gantry.carriage_mass_g` (and for unibody options `x_beam_profile` + `x_beam_material: slm_aluminum`); when patching a spec by hand copy all keys from `/api/catalog` `gantry_xy_joints[].settings`. For dderg (`stiffness_model: kit_stand_in`), stiffness stays the kit joint's (stand-in); all seven generated SLM/Apex F1 options (`experimental: true`, `stiffness_model: baked_cad`) are **Highly Experimental unbuilt concepts** (never physically manufactured or ADXL-tested) whose `xy_left`/`xy_right` switch to dedicated baked explicit bolted-contact Craig–Bampton superelements and emit `HIGHLY EXPERIMENTAL` caveats in diagnostics and model-confidence audits. Options named without their rails and mass are flagged. On a kit that cannot take it the option resolves to `kit` (`geometry.gantry_brackets.xy_joints`) |
| `geometry.toolhead_structure.toolhead_visual_ports_mm` | `{port0_mm, port1_mm}` or null | Datums of visual-only CAD toolheads (e.g. `vz_printhead_cnc`); structural CAD toolheads report ports through `cad_superelements_active` |
| `toolhead.offset_datum_rail_mount` | `front` (default), `top` | X-rail mounting the CoG / nozzle offsets were measured on; the builder's top/bottom-mount datum shift is skipped when it matches `gantry.x_rail_mount` |
| `toolhead.preset_id` | **24 presets** in `TOOLHEAD_PRESETS` (22 CAD-baked, including `vz_printhead_cnc`, `vz_printhead_printed`, `trinity_1_6_dav`, `trinity_1_6_chube`, `p4t`, `rx_toolhead_v55`, `dreadnaught_cpap`, `sphinx_tlw`, `takeoff_wc`, `sheethead`, `uap_v6`, `fiberstream_cpap`, plus StealthBurner/XOL/A4T/Dragon Burner/Archetype/EVA 3/El Fuego/Microwaved Bowden) | CNC 6061 / printed v24 Vz-Printhead (top MGN9H, 340 / 344 g dressed), WV-Design Trinity 1.6 monolithic unibody dual-3628 toolheads, MonkeyBonkey P4T v1.4 unibody dual-4010, Raidy RX Toolhead V5.5 (Bambu H2S/H2D), Dreadnaught Multicore CPAP v1, Sphinx tLW CPAP, Takeoff v2.2 WC SLM (`takeoff_wc`, 420 g on-rail), Nicorn Sheethead sheet-metal CPAP (`sheethead`, 295 g on-rail, Tet10 bolted), Smolboi UAP V6 CPAP (`uap_v6`, 312 g on-rail), and Fiberstream CPAP (`fiberstream_cpap`, 298 g on-rail); query `list_catalog` for full masses, CoGs, and compatible hotends |
| `gantry.x_rail_bolt_pitch_mm`, `gantry.y_rail_bolt_pitch_mm` | mm or null | Spacing of the rail screws actually installed (VzBot 80 / 50 mm); null = `rail_bolt_pitch_mm` |

Reference build: `examples/vzbot_330_awd.yaml` (official VzBoT3D BOM + `Vz-330_v1.2` STEP), also a Studio base machine (`/api/catalog` preset `vzbot_330_awd`, DIY / Self-Sourced Build group).

`modal_fea.mounting_dynamics` (null on a rigidly bolted frame) lists the whole-printer rigid-body
modes, frame recoil per axis and, when suspended, line tension and safety factor.
`modal_fea.belt_dynamics` reports installed and operating tension, pluck frequency on a 150 mm
span, and the A/B coupling and cross-axis peaks.
`static_fea.toolhead_flex_breakdown` stage stiffnesses (`rail_carriage_stiffness_n_per_mm`,
`body_stiffness_n_per_mm`, `hotend_stiffness_n_per_mm`, and `sub_causes[].stiffness_n_per_mm`)
report the stiffness **realised by the FEA solve**, so the four compliance stages combine in series
to `effective_tip_stiffness_n_per_mm`. Catalogue reference stage stiffnesses stay in
`geometry.toolhead_structure.stage_stiffnesses_n_per_mm` (and `carriage_mount_stiffness_n_per_mm`
remains the catalogue Stage 1 value). In Python, `ModalResult.raw_eigen_freqs_hz` holds the
unfiltered ascending eigenfrequency spectrum (used by `engine/invariants.py`), and is not
serialised in `to_dict()` / JSON payloads.

`printsim belt-identify <spec> --axis X|Y [--point u,v,freq_hz ...] [--json]` separates the belt's
in-place stiffness from the rest of the drive chain using the axis resonance measured at three or
more toolhead positions (`fea/belt_identification.py`); without `--point` it returns the
measurement plan and the model's predicted frequency at each position. Belt branch lengths in
`evaluate_printer` follow `toolhead_rel_pos`.

## 6. Hybrid Onshape CAD + Local `build123d` Workflow

PrintSim agents can pair the **Onshape MCP server** (full cloud CAD REST access when connected) with local **`build123d` + `gmsh` + `scikit-fem`** (`printsim cad`) for an end-to-end CAD-to-FEA pipeline.

### What Agents Can Do with Onshape MCP
When the `onshape` MCP server is connected and authenticated (verify with `onshape_auth_status`):
- **Discover & triage CAD documents:** Search the user's library and public community Onshape documents (`onshape_list_documents`, `onshape_search_documents`), inspect every workspace/tab (`onshape_get_document_summary`), render server-side shaded previews (`onshape_shaded_view`), and query mass properties, BOMs, measurements, and clearances (`onshape_get_bom`, `onshape_assembly_mass_properties`, `onshape_measure`, `onshape_clearance`).
- **Configure & export STEP/STL/3MF:** Flip parametric Onshape Variables and Configurations (`onshape_get_variables`, `onshape_set_variable`, `onshape_get_configuration`, `onshape_encode_configuration`) and export both **Part Studios** and **Assemblies** straight into `cad_sources/` (`onshape_export` with `kind: "partstudios"` or `kind: "assemblies"`, `format: "STEP"`).
- **Author & modify human-editable CAD:** Create or edit Part Studios, Feature Studios / FeatureScript, sketches, extrudes, revolves, fillets, booleans, assemblies, mates, and drawings directly in the user's Onshape workspace when the user wants a live interactive CAD document they can orbit, tweak, and share in their browser.

### When to Use Onshape vs. Local `build123d`

| Task | Best Tool | Why |
| :--- | :--- | :--- |
| Finding, configuring & exporting user/community assemblies (Monolith, Voron, toolheads, hotends) | **Onshape MCP** (`onshape_export` / `onshape_set_variable`) or `printsim cad fetch-onshape --kind assemblies` | Native Onshape Configurations/Variables, BOM/mass/clearance checks, and visual triage (`onshape_shaded_view`) before downloading large STEPs. |
| Designing human-editable brackets/mounts the user wants to inspect or tweak in CAD | **Onshape MCP** (FeatureScript / Variables / Part Studios) | Produces a live browser-editable, versioned Onshape document instead of a script-only part. |
| Preparing OEM "integration" STEPs for FEA (thickening surface-only shells, hollowing keep-out blocks, cleaning micro-overlaps) | **Local `build123d`** (`cad_recipes/*.yaml` + `printsim cad bake`) | Runs in ~1–2 s locally, stays version-controlled, and feeds straight into conformal `gmsh` Tet4/Tet10 + `scikit-fem` Craig–Bampton condensation. |
| Automated parametric geometry/FEA optimization sweeps (10–100+ variants) | **Local `build123d` + `printsim sweep`** | Orders of magnitude faster than cloud API round-trips, with SHA-256 mesh caching in `.cache/cad_fea/`. |

### Practical Onshape MCP & CLI Notes
- **`onshape_list_documents`:** Keep `limit <= 20` (Onshape's API rejects `limit > 20` with HTTP 400).
- **`onshape_shaded_view`:** Always pass an explicit writable `out` path (e.g., `/tmp/onshape_preview.png`), because the server's default output path can hit a read-only root directory.
- **Assemblies vs. Part Studios:** Pass `kind: "assemblies"` on `onshape_export` / `onshape_shaded_view` (or `--kind assemblies` on `printsim cad fetch-onshape`) when targeting an Assembly tab.
- **Units:** Onshape MCP tool parameters use **inches and degrees**; exported STEP files preserve exact physical geometry and are read in **mm** by `build123d` / `printsim cad`.
- **Memory cap on large solves:** Any FE solve of 50,000+ unknowns (CAD bakes, Tet FEA, solid voxel FEA) stops itself with exit code 86 and a `printsim memory cap: stopped ...` message once the process passes half of physical RAM (`PRINTSIM_MEMORY_CAP_GB` overrides; `0` turns it off), or once the machine is nearly out of memory while it holds over 2 GB. Run one heavy bake at a time across every agent session, and check memory, not CPU load, before calling a machine free (`docs/CAD_AND_FEA_PITFALLS.md` §1K).
- **Sandboxed agent sessions vs. host CLI:** Inside a sandboxed shell, `printsim cad fetch-onshape` cannot read `~/.onshape-mcp` or macOS Keychain unless `ONSHAPE_ACCESS_KEY`/`ONSHAPE_SECRET_KEY` are exported — use the MCP tool `onshape_export` directly instead. Outside the sandbox (user terminal), `printsim cad fetch-onshape` automatically resolves env vars, `~/.onshape-mcp/credentials.json`, or macOS Keychain.

---

## 7. Empirical Touchstone KB (Curated Records, Re-Seeding & Retraction)

The local SQLite + FTS5 touchstone KB (`data/touchstones/printsim_kb.db`, `printsim.kb`) holds verified real-machine measurements (builds with shaper results, component weights, material/belt tests, troubleshooting cases) used by `printsim kb calibrate` and `printsim kb gaps`.

- **Search before measuring or researching again**: `uv run printsim kb search "<query>"`.
- **Curated records state their data outright**: a JSON-list or JSONL record passed to `uv run printsim kb ingest <file> --auto-approve` may carry a `records` object. Those rows are inserted exactly as given (the regex extractor is skipped for that record) and stay linked to the record's `url`:
  ```json
  [{"author": "agent note", "url": "<source link>",
    "content": "79 g with heater and thermistor, read from the scale photo.",
    "records": {"component_weights": [{"category": "hotend", "component_name": "Chube Air", "mass_g": 79.0, "details": "with heater + thermistor"}]}}]
  ```
  Tables and fields: `component_weights` (`category`, `component_name`, `mass_g`, `details`), `builds` (`build_name`, `architecture`, `printer_model`, `frame_profile`, `frame_size_mm`, `panel_spec`, `drive_mode`, `belt_width_mm`, `belt_core`, `belt_pluck_hz`, `motors`, `voltage_v`, `toolhead`, `hotend`, `x_shaper_type`, `x_shaper_hz`, `x_max_accel`, `y_shaper_type`, `y_shaper_hz`, `y_max_accel`, `x_moving_mass_g`, `y_moving_mass_g`, `preset_hint`, `notes`), `material_tests` (`material_name`, `modulus_gpa`, `hdt_c`, `creep_limit_n`, `belt_pluck_hz`, `shaper_hz`, `test_notes`), `troubleshooting_cases` (`printer_class`, `symptom`, `measured_signature`, `root_cause`, `verified_fix`). Unknown tables/fields are ignored; a row without its name, or a weight without a positive `mass_g`, is dropped. A record with an empty `"records": {}` yields no structured rows at all, which is how a note or a verbatim quote keeps numbers it merely mentions from being extracted.
- **Klipper shaper CSVs**: `kb ingest` reads any `.csv` with `freq` and `psd` columns through `parse_klipper_shaper_csv` (`printsim.kb.extract`). It finds the dominant peak and up to four secondary peaks (each at least 15 % of the dominant one, 5 Hz apart) on the PSD SHAPER_CALIBRATE fits, read by `load_shaper_fit_psd` exactly as the ADXL report reads it (see "How measured CSVs are read" in §5): `psd_xyz` in the 5–200 Hz band, divided by frequency for TEST_RESONANCES `resonances_*.csv` and read as stored when the header has shaper columns (`mzv(..)`, or current Klipper's `shapers:`). It also returns the fitted shaper columns, the axis (from the filename, else the larger of `psd_x` / `psd_y`), `psd_column` and `psd_divided_by_frequency`. Without fitted shaper columns the build row's `x_shaper_hz` / `y_shaper_hz` is the dominant peak, which `kb calibrate` then treats as the measured value. Before 2026-11-30 the peaks were found on `psd_xyz` as stored, so a `resonances_*.csv` could peak on a higher mode: the Achilles Trident Y capture gave 51.8 Hz (the X mode carried in `psd_xyz`) where Klipper's graph peaks at 37.7 Hz. To re-extract CSVs ingested before then, `kb forget` each of their raw items (`uv run printsim kb search "Shaper CSV"` lists them) and ingest the files again: a plain re-ingest adds the new rows beside the old ones.
- **Re-seeding replaces, it does not accumulate**: `uv run printsim kb seed` re-reads `docs/*benchmark*.md` / `docs/*touchstone*.md`. When a doc has been edited, its earlier snapshot and every row derived from it are removed (`stale_snapshots_removed` in the summary), so a corrected value replaces the old one instead of sitting beside it.
- **Retract a wrong entry**: `uv run printsim kb forget <raw_item_id>` removes one raw item together with every structured record derived from it.

---

## 8. Zero-LLM Local CAD & FEA Batch CLI Workflow (Token-Efficient Mode)

For repeatable printer sweeps, omit `bed.target_temp_c` to select the active filament's target, or supply a numeric temperature to request it explicitly. Solver schema 1.1 preserves this distinction in manifests and cache keys. Version 1.0 bundles replay their recorded numeric target. The sweep's `minimum_cruise_ratio` applies to virtual print timing. [Replay and sweep verification](CODE_AND_MATH_REVIEW_2026-12-05.md#repair-verification)

To avoid burning LLM turns on interactive STEP geometry probing, Gmsh re-meshing, or multi-case 3D FEA calibration loops, offload heavy CAD and sweep work to PrintSim's local cached CLIs and feed only the compact Markdown/JSON summaries back to the agent:

```bash
# 1. Inspect any STEP/STL in 1 command (solids, bbox, faces, bolt holes, overlaps, port hints)
uv run printsim cad inspect cad_sources/my_hotend.step

# 2. Bake a declarative YAML recipe with SHA-256 mesh caching + 2x2 preview PNG + QA gate
uv run printsim cad bake cad_recipes/my_hotend.yaml --fast   # exits 1 if QA or an orientation/unit contract fails
uv run printsim cad verify

# 2b. One pass/fail verdict for every baked asset and toolhead preset (orientation, units, port datums,
#     L/R mirror pairs, preset offsets vs CAD). Exit code 1 on any unwaived failure or stale waiver.
uv run printsim check                                        # whole registry
uv run printsim check toolheads/my_toolhead hotends/my_hotend --json   # just what you touched

# 2c. Physics invariants of a solved model: rigid-body invariance of every element, positive-definite
#     stiffness, mass conservation, finite and plausible results, and perturbation checks (more mass never
#     raises a frequency, more belt tension never lowers one, linear in acceleration, mirror symmetry).
uv run printsim check my_printer.yaml --json                 # one spec
uv run printsim check --physics                              # asset registry + every shipped example (~20 s)

# 2d. Did the Studio draw the toolhead where the model says it is? With a Studio tab open (Assembly view)
#     the viewport reports Port 0, hotend mount and nozzle tip; `scene_check` compares them with the
#     backend's `toolhead_structure.visual_placement` (0.5 mm). Also returned by the `get_live_studio_state`
#     MCP tool and `GET /api/studio/state`. In the FEA view (deformed pose) the check is instead that the
#     toolhead's bolt face is still drawn on the carriage block (`carriage_bolt_face_gap_mm` <= 0.5 mm).
uv run printsim studio-state --json                          # -> scene_state, scene_check.status pass|fail|not_applicable

# 2e. Standard review image & sub-mesh extent table for a baked asset: four views with Port 0 / Port 1 /
#     CoG markers, zero lines, front/up labels and expected orientation (needs matplotlib), plus per-submesh
#     bounding boxes and Port 0 / Port 1 overshoot to settle what extends past a datum.
uv run printsim cad preview --asset toolheads/my_toolhead -o /tmp/my_toolhead_sheet.png
uv run printsim cad parts toolheads/my_toolhead --json

# 2f. Full paired coverage and a 0.3 percentage-point maximum MAPE increase.
# Use summary.by_cohort, summary.by_architecture and the physical_machines count.
# New or revised observations require independent baseline review. For new printers
# see docs/PHYSICAL_MEASUREMENT_CAMPAIGN.md for shaper-freeze and shaper-score.
uv run printsim shaper-benchmark --compare data/touchstones/shaper_baseline.json --max-regression-pp 0.3 --require-complete

# 2g. Adding real-machine shaper data: paste the owner's SHAPER_CALIBRATE console text or graph legend
#     into a file and turn it into every fitted shaper + the recommendation; then see what the row still
#     lacks to be gold standard (checklist and owner request template: docs/GOLD_STANDARD_MACHINES.md).
uv run printsim parse-shaper-output pasted.txt --axis y
uv run printsim shaper-benchmark --gold-audit
```

The full procedure for adding or changing a CAD asset is `docs/workflows/add-cad-asset.md` (skill `add-cad-asset`, available to Claude Code and Antigravity through identical pointers), and the independent review is `docs/workflows/review-cad-asset.md` (agent `asset-reviewer`).

```bash

# 3. Export STEP directly from an existing Onshape Part Studio or Assembly
#    (uses ONSHAPE_ACCESS_KEY/SECRET_KEY env vars or ~/.onshape-mcp / macOS Keychain)
uv run printsim cad fetch-onshape "https://cad.onshape.com/documents/<did>/w/<wid>/e/<eid>" --out cad_sources/part.step
uv run printsim cad fetch-onshape "https://cad.onshape.com/documents/<did>/w/<wid>/e/<eid>" --kind assemblies --out cad_sources/asm.step

# 4. Run compact physics diagnostics, A/B override deltas, and parallel SQLite-cached sweeps
uv run printsim diagnose examples/corexy_voron_style.yaml
uv run printsim compare examples/corexy_voron_style.yaml -O frame.bracing=full_truss
uv run printsim sweep sweeps/example_parametric_sweep.yaml --workers 4

# 5. Calibrate a PrintSim digital twin from real Kalico telemetry (TEST_RESONANCES / SHAPER_CALIBRATE CSVs,
#    CORNER_RING_TEST / BELT_STRETCH_CALIBRATE JSON/logs, and tmc4671_iq_logger CSVs) -> calibrated YAML + Kalico cfg
uv run printsim calibrate-from-kalico examples/voron_monolith_awd.yaml \
    --res-x res_x.csv --res-y res_y.csv --ring-log ring.json --iq-log iq.csv \
    --out-spec calibrated.yaml --out-kalico-cfg awd_calibrated.cfg --report fit_report.md --json

# 6. Export a ready-to-paste Kalico State+Shape configuration directly from PrintSim's 3D FEA
#    (bed-center-anchored [input_shaper], 5x5 XY + optional 3-height Z [belt_frequency_map],
#    CoreXY cross-coupling, secondary mode, bedslinger bed_mass_y_g, and [shape_aware_shaping]).
#    Also exposed via POST /api/export-kalico, Pyodide WASM dispatch, MCP tool
#    `export_kalico_state_shape`, and the Studio Shaper tab "Export Kalico Config" modal.
uv run printsim export-kalico docs/dual_ouroboros_reference_spec.yaml \
    --shaper-profile auto --include-z --out kalico_state_shape.cfg
```

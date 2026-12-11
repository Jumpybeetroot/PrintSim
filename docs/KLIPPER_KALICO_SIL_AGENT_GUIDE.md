# Using PrintSim to Test Klipper & Kalico Motion / Firmware Changes (Human & AI Agent Guide)

**PrintSim** includes a full **Software-in-the-Loop (SIL) & Firmware-in-the-Loop (FIL)** virtual test bench (`src/printsim/sil/`) that couples a 25 kHz multiphysics CoreXY/FOC/belt/extrusion/thermal printer plant directly to **your actual Klipper or Kalico checkout** — including:

- Real `klippy.py` batch-mode host replay (`limited_corexy`, `input_shaper`, `printer.cfg`, multi-MCU, decoded binary `msgproto` wire packets) **and** live closed-loop multi-MCU **Virtual MCU** (`src/printsim/sil/virtual_mcu.py`, `virtual_peripherals.py`) over Unix domain sockets (`G28`, `QGL`, `PROBE`, `BED_MESH_CALIBRATE`, `PID`/`ControlMPC` + `power_law` PA + `[cpap_lookahead]` + thermal runaway, `ADXL345`/`SHAPER_CALIBRATE`/`BELT_RING_TRIM_SAMPLE`, TMC2209 UART & sensorless homing, 3-MCU Dual-Ouroboros TMC4671 AWD + `ff_source: host_table` + `awd_commission`, and hybrid live `klippy.py` ↔ compiled C-core `kalico.elf` via `c_core_mcus`)
- Real compiled **MCU C-core FIL** (`kalico/src/simulator/` + `src/printsim/sil/mcu_c_fil.py`) running authentic Klipper/Kalico `stepcompress` / `sched.c` / `stepper.c` / `trsync.c` C firmware in-the-loop
- 3D multiphysics plant & multi-firmware adapters (`src/printsim/sil/plant_3d.py`, `firmware_adapter.py`) for cross-firmware A/B comparison (Kalico, Klipper, Marlin, RepRapFirmware)
- 3D Virtual Print metrology & deterministic time-travel **Replay Bundles** (`src/printsim/sil/virtual_print_3d.py`, `replay_bundle.py`)
- Real host-compiled Kalico/Klipper C `chelper` (`integrate.c`, `trapq.c`, `kin_shaper.c`, `kin_extruder.c`)
- Real closed-loop `ControlMPC` (`klippy/extras/control_mpc.py`)
- Real compiled C-ISR firmware (`src/tmc4671_sync.c`) + binary `msgproto` host-to-MCU wire replay + Rust `FOCI.rs` FIL parity
- 5 advanced multiphysics suites (Digital Twin VFA tower, nonlinear belt slack/tooth-jump, dual-board USB jitter, Monte Carlo tolerance envelopes, 60-min chamber heat-soak), a 10,698-move print soak + 48 V regen analyzer, a 5-fault hardware-saving safety matrix, and an ARM STM32H723 build/TIM6 cycle audit.

This guide is designed so **any Klipper/Kalico developer or AI coding agent** (Antigravity, Claude Code, Cursor, Codex, Gemini CLI) can clone PrintSim and start testing motion, shaper, extruder, MPC, or MCU changes in under 2 minutes.

> **Developing on Serval (`dderg/kalico`)?** See the dedicated [Serval Rust Motion Planner SIL Guide](SERVAL_SIL_DEV_GUIDE.md) (`printsim sil-serval`, piecewise-cubic JSON/CSV ingestion, open-loop stepper plant, `shaped_corner` auditor, `mode_inverse` mistuning sweep, and A/B Pareto diff reports).

---

## 1. Quickstart (2-Minute Setup)

### Prerequisites
- Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/)
- `gcc` or Apple Clang (`cc` / `gcc` in `PATH`) for host-compiling `chelper` and C-ISR shared libraries
- A local checkout of **Klipper** or **Kalico** (default sibling path: `../kalico`)

### Clone & Install Side-by-Side

```bash
# Place PrintSim alongside your Klipper/Kalico repo
git clone https://github.com/Jumpybeetroot/PrintSim.git printsim
cd printsim
uv sync

# (Recommended for full klippy.py batch-mode replay)
# Ensure your Klipper/Kalico checkout has a Python venv with cffi + greenlet:
cd ../kalico
uv venv .venv && uv pip install --python .venv/bin/python cffi greenlet pyserial jinja2 numpy
cd ../printsim
```

### Verify Everything Works (One Command)

```bash
# Run the full 13-scenario SIL/FIL virtual bench + Motion-Planner A/B Pareto Gate + 4-printer fleet:
uv run printsim sil docs/dual_ouroboros_reference_spec.yaml \
  --kalico /absolute/path/to/kalico \
  --planner-ab \
  --planner-fleet \
  --planner-ab-html /tmp/planner_ab_report.html

# Or include the 5 advanced multiphysics suites + 3-case hardware what-if matrix:
uv run printsim sil docs/dual_ouroboros_reference_spec.yaml \
  --kalico /absolute/path/to/kalico \
  --advanced \
  --whatif \
  --report-html /tmp/sil_report.html \
  --digital-twin-html /tmp/vfa_tower.html
```

To test **your own `printer.cfg` and sliced `.gcode`** through the real `klippy.py` host and 2D CoreXY plant:

```bash
uv run printsim sil docs/dual_ouroboros_reference_spec.yaml \
  --kalico /absolute/path/to/kalico \
  --printer-cfg /path/to/your/printer.cfg \
  --gcode /path/to/your/part.gcode
```

To use the interactive **Web Studio SIL Virtual Bench** UI:

```bash
# Run from a regular local terminal (so the server can read ../kalico or $KALICO_REPO):
uv run printsim serve --port 8000 --reload

# Or point to a Kalico/Klipper checkout anywhere on disk:
KALICO_REPO=/absolute/path/to/kalico uv run printsim serve --port 8000 --reload
# Open http://127.0.0.1:8000 and select the "SIL" tab in the results panel
```

PrintSim resolves the Kalico/Klipper checkout automatically in this order:
1. Explicit `--kalico` flag / `kalico_repo` field in the SIL Bench UI or MCP tool call
2. `KALICO_REPO` (or `PRINTSIM_KALICO_REPO`) environment variable
3. Sibling `../kalico` directory next to your `printsim/` repository root

---

## 2. Connecting PrintSim to AI Coding Agents (MCP Server)

PrintSim ships a **33-tool stdio MCP server** (`printsim mcp`), including `run_kalico_sil`, `run_virtual_printer_session`, `compare_firmwares_sil`, `run_virtual_print_metrology`, `inspect_sil_replay_bundle`, `evaluate_serval_trajectory`, `compare_serval_trajectories`, `evaluate_printer_yaml`, `check_kalico_fine_detail`, `calibrate_adxl_csv`, `shaper_zv_readiness`, and `belt_sim`.

Add this to your agent's MCP config (**Antigravity**, **Claude Code / Desktop**, **Cursor**, **Windsurf**, or **Gemini CLI**):

```json
{
  "mcpServers": {
    "printsim": {
      "command": "uv",
      "args": [
        "--directory",
        "/absolute/path/to/printsim",
        "run",
        "printsim",
        "mcp"
      ]
    }
  }
}
```

### Key MCP Tools for Klipper / Kalico Dev
| MCP Tool | What It Does |
| :--- | :--- |
| `run_kalico_sil` | Runs PrintSim's 13-scenario SIL/FIL virtual bench (plus optional `advanced=true`, custom `printer_cfg_text`, and custom `gcode_text`) against your local Kalico checkout and returns structured pass/fail JSON. |
| `run_virtual_printer_session` | Boots a live closed-loop Virtual MCU (`klippy.py` over UDS) against PrintSim's 3D plant (`G28`, `QGL`, `BED_MESH_CALIBRATE`, `PID`/`ControlMPC`, `SHAPER_CALIBRATE`, TMC2209 UART/sensorless homing; CLI `printsim virtual-printer`). |
| `compare_firmwares_sil` | Runs side-by-side multi-firmware SIL A/B comparisons (Kalico, Klipper, Marlin, RepRapFirmware) on the shared 3D plant (CLI `printsim sil-compare-fw`). |
| `run_virtual_print_metrology` | Runs a 3D virtual print simulation with layer-by-layer geometric, bead-width, ringing, and thermal metrology and emits a deterministic Replay Bundle (CLI `printsim virtual-print`). |
| `inspect_sil_replay_bundle` | Loads and inspects a recorded SIL Replay Bundle for deterministic time-travel debugging and Studio playback (CLI `printsim sil-replay`). |
| `check_kalico_fine_detail` | Scores input smoothers on Kalico's 5 fine-detail torture features (`square 20 mm`, `45°`, `notch 1 mm`, `staircase 0.5 mm`, `circle r 1.5 mm`). |
| `evaluate_printer_yaml` | Full 3D FEA + modal + belt + thermal + shaper evaluation on any printer YAML spec (`examples/*.yaml` or custom). |
| `calibrate_adxl_csv` | Parses real Klipper `resonances_x/y.csv` logs and fits belt pretension & joint compliance so PrintSim matches your physical printer. |
| `belt_sim` | Time-domain CoreXY per-span belt tension, flapping, and nozzle contour-error simulation. |

---

## 3. Copy-Paste Agent Instructions for Your Klipper / Kalico Repo

Drop the snippet below into your Klipper or Kalico repository's **`AGENTS.md`** or **`CLAUDE.md`** so every coding agent automatically verifies motion/firmware changes in PrintSim before declaring a task done:

```markdown
## Pre-Hardware Motion & Firmware Verification (PrintSim SIL/FIL)

Whenever you modify input shapers/smoothers (`shaper_defs.py`, `kin_shaper.c`,
`integrate.c`, `trapq.c`), kinematics (`limited_corexy.py`, `toolhead.py`),
extruder PA (`kin_extruder.c`), MPC (`control_mpc.py`), `feature_accel.py`,
`cpap_lookahead.py`, `belt_frequency_map.py`, or TMC4671 sync firmware
(`tmc4671_sync.py`, `tmc4671_ff_table.py`, `src/tmc4671_sync.c`):

1. Run PrintSim's 13-scenario SIL/FIL virtual bench via the `run_kalico_sil` MCP
   tool (pointing `kalico_repo` at this checkout) OR via CLI:
   `uv --directory /path/to/printsim run printsim sil docs/dual_ouroboros_reference_spec.yaml --kalico $(pwd)`
2. Confirm **13/13 PASS** (including `klippy.py` batch replay, compiled C
   `chelper` / `kin_extruder.c`, closed-loop `ControlMPC`, `msgproto` wire
   replay, and `tmc4671_sync.c` C-ISR underrun ramp-down).
3. If modifying `src/tmc4671_sync.c` or safety guards, also run:
   `uv --directory /path/to/printsim run pytest tests/test_sil_safety_faults.py tests/test_sil_stm32_build.py -q`
```

---

## 4. Which PrintSim SIL Module to Run for Each Kind of Change

| Area You Edited in Klipper / Kalico | Exact Command / Python API | What Gets Verified |
| :--- | :--- | :--- |
| **Smoothers / Shapers / `chelper`** (`shaper_defs.py`, `integrate.c`, `trapq.c`, `kin_shaper.c`) | `uv run pytest tests/test_sil_chelper.py tests/test_sil.py -q` | Exact C-level smoother convolution, `df ∈ [-5%, +5%]` ringing, 2D contour error, and 2nd frame-mode torture test. |
| **Motion-Planner A/B, Curve JD, Box Envelope, Zero-Stop Crossfade, Workstreams 4B/4D, Track 5A/5C, $C^2$ Corner-Spline / S-Curve, State+Shape & Lagged MPC** | `uv run pytest tests/test_sil_planner_ab.py tests/test_kalico_full_sim_wiring.py -q` or `printsim sil ... --planner-ab --planner-fleet` | Boots real `klippy.py` A/B on a **10-job slicer torture corpus** (mixed curves/arcs/diagonals, Arachne thin-wall + `max_extrude_flow`, bed-mesh Z-slope, 22-switch `shaper_blend_time` crossfade, **Workstream 4B** `blended_retract_ramp_seams` 8-island G10/G0/G11 strict 0.4 mm nozzle `ramp` + bed-bounds-safe `spiral` Z-hop, **Workstream 4D** `high_speed_taper_asymmetric_brake` 950 mm/s `accel_taper_*` + `decel_accel_ratio`/`max_decel`, **Track 5A** `shaped_corner_precision_pareto`, **Track 5C** `track5c_arc_pre_expand_holes`, **$C^2$ Corner-Spline & Global $C^2$ S-Curve** `scurve_c2_corner_spline_pareto` verifying faster cycle time, lower FF-FOC contour error, lower 65 Hz frame rocking, lower viscoelastic PA bead-width RMS, exact `0.0 mm` E conservation, and zero missed steps on both 48 V FOC and low-freq 2WD open-loop steppers, and **State+Shape Full Stack** `state_shape_full_stack_pareto` verifying `time_scale_shapers: True` + `corexy_cross_coupling_gain` + `[shape_aware_shaping]` + `smooth_dual_flatness` against PrintSim's spatially-varying 3D FEA belt plant), audits real `stepcompress` wire packets, 2nd structural frame-rocking mode, viscoelastic melt-zone extrusion bead uniformity, nonlinear per-span belt slack + yaw racking, 4-printer open-loop stepper/FOC fleet under `±5%` mistuning, and lagged-hotend `ControlMPC` `filament_lookahead_time`. |
| **`printer.cfg`, `limited_corexy`, planner, multi-MCU & 3D FEA Export** | `uv run pytest tests/test_sil_klippy_batch.py tests/test_sil_production_cfg.py tests/test_sil_wire_to_plant.py tests/test_export_kalico.py -q` | Boots real `klippy.py` in batch mode against `docs/dual_ouroboros_day1_printer.cfg`, `docs/dual_ouroboros_full_stack_printer.cfg`, and `export_kalico_state_shape_config()` (`planner_profile="c2_spline"|"global_c2"|"trapezoidal"`), validates every config option, decodes binary `queue_step` / `queue_step_hp` / `queue_pwm_out` / `tmc4671_sync_queue_ff` wire packets, and replays them into the FOC (with optional 2nd frame mode, spatially-varying 3D FEA belt stiffness, CoreXY cross-coupling, and viscoelastic melt-zone bead audit) or open-loop stepper physical plant (`printsim sil ... --wire-plant --plant-mode foc\|open_loop_stepper`). |
| **Nonlinear Per-Span Belt & `[belt_frequency_map]` SIL** | `uv run pytest tests/test_sil_belt_bridge.py -q` | Couples SIL trajectories to `fea/belt_drive_sim.py` & `fea/gantry_racking.py` (per-span slack, flapping, yaw racking, corner-vs-center stiffness sweep; `printsim sil ... --nonlinear-belt`). |
| **Extruder PA (`kin_extruder.c`) & `ControlMPC`** | `uv run pytest tests/test_sil_extruder_mpc.py -q` | Compiles real `kin_extruder.c` (`linear`/`tanh`/`recipr`) and steps real `ControlMPC` closed-loop against a physical hotend ODE. |
| **TMC4671 `host_table`, Track 3A/3B (`pin_rotor_ff`, `mode_space_ff`) & `src/tmc4671_sync.c` C-ISR** | `uv run pytest tests/test_sil_tmc_wire_replay.py tests/test_sil_dual_board.py tests/test_sil_track3_pin_rotor_mode_space.py -q` | Encodes real `msgproto` packets (including `tmc4671_sync_config_recoil`), dispatches into compiled `tmc4671_sync.c`, tests dual-board USB jitter (`0.5–4.0 ms`), 6-tick safe underrun ramp-down, and verifies CoreXY mode-space decoupling cuts Corner FL pure-Y parasitic X crosstalk by `> 80%` and corner ballbar circularity by `> 35%` on the nonlinear per-span belt plant. |
| **Safety Interlocks & First-Power-On Faults** | `uv run pytest tests/test_sil_safety_faults.py -q` | Inverted encoder, unplugged encoder, single-motor phase loss, mid-move USB unplug, and thermistor open/short under `ControlMPC`. |
| **Long-Print Motor Heat, 48 V Regen & 10k-Move Soak** | `uv run pytest tests/test_sil_print_soak.py -q` | 60-min `60 °C` chamber motor winding temp, 48 V bus regen voltage spike vs. capacitance, and 10,698-move streaming soak. |
| **STM32H723 C99 Strict Build, SRAM & TIM6 Cycle Budget** | `uv run pytest tests/test_sil_stm32_build.py -q` | `-std=gnu99 -Wall -Wextra -Werror`, `struct tmc4671_sync_s` DTCM footprint (`1,072 B` ARM32 / `1,088 B` LP64, `0.82%` of 128 KB DTCM), 25 kHz TIM6 CPU %, and ARM `arm-none-eabi-gcc` build when installed. |
| **Rust `FOCI.rs` (`ouroboros-fw`) Backend Parity** | `uv run pytest tests/test_sil_foci_fil.py -q` | 12-byte PWL contract, `foci-trace` USB codec, C-vs-FOCI tracking & underrun parity, and Katapult rollback equivalence. |
| **Live Virtual MCU & Hybrid C-Core FIL (Closed-Loop UDS `klippy.py`)** | `uv run pytest tests/test_sil_virtual_mcu.py -q` or `printsim virtual-printer` | Live `klippy.py` closed-loop G28/QGL/probe/bed_mesh, PID/ControlMPC/`power_law` PA/`[cpap_lookahead]`/thermal runaway, ADXL345/SHAPER_CALIBRATE/`BELT_RING_TRIM_SAMPLE`, TMC2209 UART/sensorless homing, 3-MCU Dual-Ouroboros TMC4671 AWD full stack, live `klippy.py` directly driving two compiled C-core `kalico.elf` MCUs (`c_core_mcus`) including all 8 verbatim `example-awd-ouroboros.cfg` `AWD_STAGE_*` macros + real C `TIM6` following-error & torque-divergence hardware E-stops, and full-slicer stack live soak (`[bed_mesh]` + `[feature_accel]` + `[firmware_retraction]` + `[gcode_arcs]` + `[shape_aware_shaping]` + `C^2` spline + `ControlMPC` + `SAVE/RESTORE_GCODE_STATE`). |
| **Compiled MCU C-Core FIL (`kalico/src/simulator/`)** | `uv run pytest tests/test_sil_mcu_c_fil.py -q` | Compiles and drives authentic Klipper/Kalico C firmware (`sched.c`, `stepper.c`, `trsync.c`) in-the-loop against PrintSim. |
| **3D Multiphysics Plant & Multi-Firmware Adapters** | `uv run pytest tests/test_sil_plant_3d_and_adapters.py -q` or `printsim sil-compare-fw [--live-binary]` | 3D coupled kinematics/belt/thermal plant and cross-firmware adapter parity (Kalico live-binary `klippy.py` step-stream + State+Shape/C²/adaptive arcs, Klipper, Serval, Marlin, RRF). |
| **3D Virtual Print Metrology & Time-Travel Replay Bundles** | `uv run pytest tests/test_sil_virtual_print_3d.py tests/test_sil_platform_wiring.py -q` or `printsim virtual-print [--live-klippy]` / `printsim sil-replay` | 3D extruded-bead metrology (synthetic coupon or real `klippy.py` binary step-stream via `run_live_klippy_virtual_print_3d()` with physical shear-thinning viscoelastic melt ODE, exact retraction-backlash conservation, dynamic `power_law`/`recipr` PA calibration, and 50k–80k mm/s² 48V FOC `PlannedLoad` `host_table` FF), deterministic Replay Bundles, `/api/sil/*` endpoints, MCP tools, and Studio `SilTimeTravelDebugger` / `VirtualPrintViewportLayer`. |
| **Hardware-Free Phase 0A/0B What-If Envelope** | `uv run printsim sil docs/dual_ouroboros_reference_spec.yaml --whatif` | Synthesizes Best / Nominal / Worst-Case Klipper ADXL CSVs & 5-point belt maps and tests each reality end-to-end. |

### Testing Against a Different Printer
Swap `docs/dual_ouroboros_reference_spec.yaml` for any preset in `examples/` (e.g. `examples/corexy_voron_style.yaml`, `examples/vzbot_330_awd.yaml`, `examples/siboor_trident_cnc_awd.yaml`) or export your own printer YAML from the Web Studio.

---

## 5. GitHub Actions CI Integration

Two ready-to-run workflows live in `.github/workflows/`:
- **[`.github/workflows/sil-bench.yml`](../.github/workflows/sil-bench.yml)** — `workflow_dispatch` with an optional `kalico_ref` input to run PrintSim's full SIL test suite against any Kalico branch or PR.
- **[`.github/workflows/stm32-firmware-check.yml`](../.github/workflows/stm32-firmware-check.yml)** — installs `gcc-arm-none-eabi` on Ubuntu and cross-compiles Kalico's real STM32H723 (`CONFIG_MACH_STM32H7=y`) `tmc4671_sync.o`, reporting exact ARM Cortex-M7 flash/SRAM usage via `arm-none-eabi-size`.

---

## 6. Troubleshooting & Platform Notes

- **macOS (`klippy/chelper/c_helper.so`):** Upstream Klipper/Kalico's `chelper/__init__.py` passes Linux/GCC-only flags (`-fwhole-program`) and includes `<sys/prctl.h>`. PrintSim's [`klippy_batch.py`](../src/printsim/sil/klippy_batch.py) automatically pre-compiles `c_helper.so` on macOS using Apple Clang + a clean temporary `<sys/prctl.h>` shim — zero edits to your Klipper/Kalico repo required.
- **Sandboxed AI Agents & Local Server (`[Errno 1] Operation not permitted` reading `../kalico`):** Many AI coding agent sandboxes restrict child processes to the active `printsim/` workspace directory. If `uv run printsim serve --reload` is launched inside such a sandbox, the Studio UI will load normally at `http://127.0.0.1:8000` for all PrintSim-only features, but clicking **Run SIL Bench** will fail with `[Errno 1] Operation not permitted` when the backend tries to import `klippy/extras/tmc4671_ff_table.py` from `../kalico`. To run the Kalico SIL Virtual Bench locally, either start `uv run printsim serve --port 8000 --reload` directly in your own local terminal (outside the agent sandbox) or add your `kalico/` checkout to the sandbox's allowed read directories. All PrintSim SIL tests catch `OSError` cleanly and skip Kalico-coupled tests gracefully when a sibling checkout isn't readable.
- **Upstream Klipper vs. Kalico:** Full `klippy.py` batch replay (`klippy_batch.py`), `kin_extruder.c` linear PA, and PrintSim's 2D multiphysics plant work with **both** upstream Klipper and Kalico; Kalico-specific scenarios (`smooth_convex_kv`, `recipr` PA, `ControlMPC`, `[feature_accel]`, `[cpap_lookahead]`, `tmc4671_sync.c`) require a Kalico checkout containing those modules.

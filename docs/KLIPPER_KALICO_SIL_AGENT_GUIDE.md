# Using PrintSim to Test Klipper & Kalico Motion / Firmware Changes (Human & AI Agent Guide)

**PrintSim** includes a full **Software-in-the-Loop (SIL) & Firmware-in-the-Loop (FIL)** virtual test bench (`src/printsim/sil/`) that couples a 25 kHz multiphysics CoreXY/FOC/belt/extrusion/thermal printer plant directly to **your actual Klipper or Kalico checkout** — including:

- Real `klippy.py` batch-mode host replay (`limited_corexy`, `input_shaper`, `printer.cfg`, multi-MCU, decoded binary `msgproto` wire packets) **and** live closed-loop multi-MCU **Virtual MCU** (`src/printsim/sil/virtual_mcu.py`, `virtual_peripherals.py`) over Unix domain sockets (`G28`, `QGL`, `PROBE`, `BED_MESH_CALIBRATE`, `PID`/`ControlMPC` + `power_law` PA + `[cpap_lookahead]` + thermal runaway, `ADXL345`/`SHAPER_CALIBRATE`/`BELT_RING_TRIM_SAMPLE`, TMC2209 UART & sensorless homing, 3-MCU Dual-Ouroboros TMC4671 AWD + `ff_source: host_table` + `awd_commission`, and hybrid live `klippy.py` ↔ compiled C-core `kalico.elf` via `c_core_mcus`)
- Real compiled **MCU C-core FIL** (`kalico/src/simulator/` + `src/printsim/sil/mcu_c_fil.py`) running authentic Klipper/Kalico `stepcompress` / `sched.c` / `stepper.c` / `trsync.c` C firmware in-the-loop
- 3D multiphysics plant & multi-firmware adapters (`src/printsim/sil/plant_3d.py`, `firmware_adapter.py`) for cross-firmware A/B comparison (Kalico, Klipper, Serval, Marlin, RepRapFirmware)
- 3D Virtual Print metrology & deterministic time-travel **Replay Bundles** (`src/printsim/sil/virtual_print_3d.py`, `replay_bundle.py`)
- Real host-compiled Kalico/Klipper C `chelper` (`integrate.c`, `trapq.c`, `kin_shaper.c`, `kin_extruder.c`)
- Real closed-loop `ControlMPC` (`klippy/extras/control_mpc.py`)
- Real compiled C-ISR firmware (`src/tmc4671_sync.c`) + binary `msgproto` host-to-MCU wire replay + Rust `FOCI.rs` FIL parity
- 5 advanced multiphysics suites (Digital Twin VFA tower, nonlinear belt slack/tooth-jump, dual-board USB jitter, Monte Carlo tolerance envelopes, 60-min chamber heat-soak), a 10,698-move print soak + 48 V regen analyzer, a 5-fault hardware-saving safety matrix, and an ARM STM32H723 build/TIM6 cycle audit.

This guide is designed so **any Klipper/Kalico developer or AI coding agent** (Antigravity, Claude Code, Cursor, Codex, Gemini CLI) can clone PrintSim and start testing motion, shaper, extruder, MPC, or MCU changes in under 2 minutes.

> **Developing on Serval (`dderg/kalico`)?** See the dedicated [Serval Rust Motion Planner SIL Guide](SERVAL_SIL_DEV_GUIDE.md) (`printsim sil-serval`, piecewise-cubic JSON/CSV ingestion, open-loop stepper plant, `shaped_corner` auditor, `mode_inverse` mistuning sweep, and A/B Pareto diff reports).

---

## Paired Kalico firmware lab

As of December 13, the host feedforward table and the replay plant use the
same [modal losses with explicit rail friction](physics/02_modal_adjoint_shaper.md#13-carriage-losses-during-the-shaker-sweep).
Both already apply rail drag as a force. Rebuild both plans before comparing
controllers across this change. Older plans include an extra damping term
from the shaker's estimate of that force.

The paired GitHub Actions workflow is manual until the Kalico capture plugin and companion tests are published together. Select a compatible Kalico commit when starting it.

For automated screening, use the [controller research workflow](firmware_research.md). `uv run printsim firmware-research --kalico ../kalico --trials 2 --stress 0 --jobs 2 --out reports/smoke` checks one challenger through the complete selection process. Use `--gcode part.gcode --all-windows` to evaluate a selected sliced job in independent windows. Keep the database and report together.

Use the [five parallel studies](firmware_research.md#five-parallel-studies) to isolate controller settings, expand validation, or rescore timing and pressure from full traces. Always preserve the original acceptance result.

Use [the drag sweep and synchronized extrusion](firmware_research.md#friction-and-extrusion) to separate controller behavior from filament timing. Freeze the two designs before revealing the five extra validation jobs.

The [adaptive drag comparison](firmware_research.md#adaptive-drag-campaign) requires Kalico’s rail observer and both drag fixtures. The paired lab simulates the telemetry link. It supplies no hardware sampling guarantee.

The [acceleration study](firmware_research.md#acceleration-and-payload-campaign) adds three validation prints. Pair `--challenger accel_drag` with `--accel-paths --payload-sweep --drag-sweep` and check both moving masses at nominal drag.

Use [the motion study](firmware_research.md#motion-preview-and-pressure-timing) with the matching Kalico checkout. Add `--commands` to the audit to regenerate each submitted velocity word before transport.

Use [the contour study](firmware_research.md#contour-constrained-preview) with the paired Kalico print fixtures. Keep the replay database beside the summary for the optional `--peaks` report.

Run [the transition sweep](firmware_research.md#rapid-withdrawal-after-a-load-change) with both matching checkouts. Compare each switch to a fixed load with the same starting resistance and use the Kalico audit for all six switch cases.

Use this local command for experiments that need the feedback from one set of four motors to affect two compiled MCU instances. Keep a sibling Kalico checkout with the simulator target, Python environment and `klippy/extras/firmware_lab_capture.py`. PrintSim defaults to `docs/dual_ouroboros_reference_spec.yaml`. All examples run from PrintSim.

```sh
uv run printsim firmware-lab --kalico ../kalico --stress 8 --verify-repeat \
  --save-json reports/lab.json --html reports/lab.html
uv run printsim firmware-lab --kalico ../kalico --stress 8 --shaper sweep \
  --save-json reports/kernels.json --html reports/kernels.html

# Re-run after editing Kalico. Keep the baseline file separate.
uv run printsim firmware-lab --kalico ../kalico --stress 8 --baseline reports/lab.json \
  --save-json reports/candidate.json --html reports/candidate.html
```

### Trace the controller

* `firmware_capture.py` executes the generated limited CoreXY fixture with the selected checkout's real Klippy. In addition to the compressed packets it collects `KLAB0001` clocked shaped A/B and nominal XY samples before compression. Both leader streams share one time origin. The first edge normally occurs at 10 ms. Extra dwell and slow, substep motion can delay it. The capture includes nominal motion and the shaped tail beyond the last edge.
* `firmware_inputs.py` samples that trace with the sibling's `FFTableGenerator`. It derives gains and clamps from the selected machine and Kalico helpers. A separate H723 blocking-time estimate rejects over-budget rates before simulation. The default is 1 kHz, 500 Hz is also supported and 2 kHz exceeds the current position-equalizer table budget.
* `firmware_board.py` maps the source OIDs onto two compiled Kalico simulator processes, replays the relative step intervals and delivers table entries after mode qualification. One symmetric table serves both motors on each belt. The harness approximates dispatch with a ten-tick lookahead.
* `firmware_lab.py` merges GPIO and SPI events by clock. Both boards see the same pre-interrupt plant snapshot. Firmware actually receives the quantized encoder and signed torque request, and its register writes affect later motion. The [four-rotor model](physics/03_kinematics_mechatronics_components.md#paired-corexy-feedback) tracks energy balance and electrical limits. SPI and STEP hashes, status counters and complete sampled traces are in the JSON.
* Open the HTML locally to inspect positions, current, encoder errors, trim and feedforward on a shared timeline. STEP error compares the simulated nozzle against emitted pulses. Nominal error compares against unshaped XY at the same time, including lag and smoothing. Peak current is the maximum over internal motor steps. The plots sample less frequently at the controller rate.

### Design an experiment

The built-in XY job has corners, a reversal and diagonal moves. Use `--gcode path.gcode` for up to ten seconds of XY motion after `SET_KINEMATIC_POSITION X=50 Y=50 Z=5`. Use space-separated G0/G1 X/Y/F, G21, G90/G91, G4 P and M400. Initial stationary time is topped up to 25 ms to capture the centered shaper window. Input and executed text hashes are recorded. Use `--cases nominal,feedback_only` for short jobs without enough motion to exercise fault recovery.

The default six cases include nominal tracking, feedback alone, a 0.2 A equivalent load on the A leader, a gap in one table and ±20,000-count follower encoder faults on A and B respectively. The gap requires an observed six-tick ramp, one underrun and recovery. Each injected encoder fault requires a following-error shutdown on that board in that tick. PrintSim stops the peer for cleanup. This does not test host shutdown propagation.

`--stress N` adds up to 64 stratified combinations of X and Y stiffness (90–110%), rail drag (70–130%) and usable voltage (92–100%). Feedforward stays fixed at the nominal calibration. These assumed ranges probe sensitivity, with no statistical confidence claim. Save the seed, which defaults to 4671. `--verify-repeat` repeats Klippy capture for each shaper, compares decoded commands, continuous motion and generated tables, then replays on new MCU processes and plant state. Raw wire hashes remain available for provenance because packet framing can differ between equivalent captures.

`--shaper sweep` recaptures six kernels under matched conditions and compares nominal plus stress cases. Each column reports its own worst value. Flatness kernels take locked-rotor frequencies and axis damping. The remaining active kernels use coupled frequencies and their configured defaults. Every trace aligns to its own first STEP. Use the nominal reference for each trace when comparing kernels.

### Interpret the exit status

A complete passing run exits 0. A failed scenario, non-repeatable result or regression exits 1 and retains the requested reports. Invalid inputs, an incompatible baseline or an interrupted run exit 2. Comparisons require matching machines, jobs, clocks and fault schedules. They flag longer or shorter traces and increases above `--error-budget-um` or `--current-budget-a`, both zero by default. Try `--bandwidth-hz 0` against the reference to exercise the comparison under load. Digests detect accidental changes in saved results. Keep the JSON with the exact code revision and any local changes.

The lab cannot establish actual H723 execution time, USB timing, bus contention, driver behavior, thermal performance or physical operating margins. Use the existing strict SIL gate, planner fleet, transport and production-config tests alongside this bench.

### Coupled d/q drive, frame, temperature and packet timing

```sh
uv run printsim firmware-lab --kalico ../kalico --advanced --stress 8 --verify-repeat \
  --save-json reports/advanced.json --html reports/advanced.html
uv run printsim firmware-lab --kalico ../kalico --advanced --cases nominal \
  --ambient-c 45 --initial-c 85 --html reports/hot.html
uv run printsim firmware-lab --kalico ../kalico --soak-minutes 60 --ambient-c 45 \
  --save-json reports/duty.json --html reports/duty.html
uv run printsim firmware-lab --kalico ../kalico --optimize --stress 4 --verify-repeat \
  --save-json reports/tuning.json --html reports/tuning.html
```

The advanced lab uses the same real host, STEP and TIM6 paths. It adds non-salient d/q mechanics for two-phase motors, reciprocally coupled frame deflection, copper heating and clocked command delivery. The [solver notes](physics/03_kinematics_mechatronics_components.md#advanced-paired-motor-and-frame-model) explain the assumptions. Keep separate baselines for each machine, physics and transport configuration.

* `--rigid-frame` and `--ideal-transport` isolate subsystem effects. With no inferred modal participation, the report identifies a rigid result.
* `--field-weakening KNEE_MM_S,FULL_MM_S,MAX_MA` enables the actual Kalico field-weakening command and negative d-axis offset in the simulator. It defaults off. The feedback-only case disables the offsets. Both vector current headroom and bus saturation are checked.
* `--latency-us`, `--jitter-us` and `--stall-us` control a synthetic scheduler. Per-board uniform jitter uses the campaign seed. The default is 250 ± 125 µs before scheduling. Quantized service reserves one half of every 125 µs interval per board. Encoded message size plus 13 bytes of overhead consumes time at 12 Mbit/s. A shared stall starts at 40 ms and repeats after each 100 ms of service. STEP lookahead is 20 ms, initially limited by the first edge, normally at 10 ms. Feedforward uses the existing ten-tick horizon. Packet injection uses actual simulated MCU clocks. `--cases nominal --stall-us 12000` intentionally tests a failure. Late FF knots reach the firmware, while a stale STEP aborts before delivery. Physical USB arbitration, controller FIFOs, diagnostic traffic and retries are outside the model.
* `--initial-c` sets the winding and case temperatures, defaulting to `--ambient-c`. `--winding-limit-c` can reduce the preset-based test ceiling. Use `--soak-minutes 1..240` on a closed XY trajectory for a minute-by-minute projection. Each checkpoint resets mechanical and controller state and carries forward all eight motor temperatures. Within each minute the measured mean-square vector current drives continuous thermal integration with copper resistance feedback. The job includes its settling time. The two endpoint motion traces and all thermal checkpoints are saved.
* `--optimize` uses the advanced lab. The search tries ±2 Hz equalizer bandwidth, ±0.025 velocity gain and ±0.20 table recoil gain about the starting point, then halves these steps about the best passing point. Use `--bandwidth-hz`, `--velocity-gain`, `--recoil-gain` to set a reference. Each trial gets fresh Kalico equalizer settings and host tables from the same training motion. Each metric is its worst value across nominal, biased and one or two perturbed runs. The cost weights the ratios to the reference by 40% RMS STEP error, 30% peak nominal error, 15% peak STEP error, 10% copper loss and 5% peak current. The report includes the tested Pareto set.
* The best eligible point is checked on separate motion (`--validation-gcode` or a built-in zigzag) with seed + 1 and at least one fresh machine variation. The original and candidate face the same validation inputs. Any per-case error or peak current rise over the specified budgets, any controller failure or failure to improve validation cost prevents a recommendation. With `--verify-repeat`, training and validation replays are repeated. The tool never edits firmware or a printer configuration. Run the complete advanced fault campaign with the selected gains before assessing the tradeoffs.

In the HTML use **Signals** to switch between motion, d/q, frame and temperatures, and delivery on the same time cursor. A scheduled arrival time includes slot waiting and serialization. The winding trace is per motor. Peak current is the maximum d/q vector magnitude across all internal substeps. Time-domain deviations remain simulation estimates.

### Precision experiments

```sh
uv run printsim firmware-lab --kalico ../kalico --precision --verify-repeat --stress 8 \
  --save-json reports/precision.json --html reports/precision.html
uv run printsim firmware-lab --kalico ../kalico --precision --optimize --validate-suite \
  --verify-repeat --stress 2 --save-json reports/jobs.json --html reports/jobs.html
```

`--precision` enables advanced physics, `--metrology`, `--dynamic-bus` and Kalico's host table policy with `--ff-polarity auto`. Each component can also be requested separately. The original test bench and plain `--advanced` keep their fixed sign, 4-tick gap, 4-tick guard and 1-count threshold. Do not reuse baselines across model or policy changes.

* **Sign and loss.** Kalico currently uses 16 ticks of allowed interpolation, 8 disagreements and 16 counts of target movement. The fixture expects a positive learned sign. Compare the first observed nonzero offsets against `--ff-polarity same` for this simulated direction. Auto sign cannot learn from a table with no velocity. The fault removes a contiguous set of 17 timestamps under current host defaults or 10 under the bench policy. It checks the exact drop count, six-tick ramp, zero interval, one underrun and immediate reapplication. A short or sparse trajectory may require a reduced case list.
* **Geometry.** Inspect the closest point pair at the largest contour error in the HTML. Departure projects executed XY onto the plan. Miss projects the plan onto executed XY. The main trace shows the maximum in each pre-IRQ interval. The local slider steps through simultaneous positions at 0.125 ms. JSON includes a full measurement hash, numeric peak window and both projected coordinates. The unshaped planner output can include planner edits. The metric excludes extrusion and material behavior.
* **Supply.** Use `--bus-capacitance-uf`, `--source-resistance-ohm` and `--source-limit-a` to vary the 4,700 µF, 0.10 Ω, 10 A test assumptions. The shunt is off unless `--brake-ohm` is specified. Its threshold is nominal plus 4.5 V unless set with `--brake-threshold-v`. Use `--bus-limit-v` for an explicit upper bound. At or above that voltage the recorded run fails. An infeasible energy step aborts with a collapse diagnostic. See the [model equations](physics/03_kinematics_mechatronics_components.md#shared-dc-link-and-contour-metrology).
* **Budgets.** With metrology, compare peak and RMS contour error plus the 8 kHz simultaneous peak against `--error-budget-um` in addition to the original metrics. The weighted cost uses peak contour 25%, RMS contour 10%, RMS STEP 20%, peak STEP 10%, nominal peaks at controller and observer rates 10% each, copper loss 10% and peak current 5%. Thermal comparisons verify `duty_sha256`, times and intermediate controller metrics. Each checkpoint starts a fresh supply and controller with accumulated motor temperatures.
* **Validation.** `--optimize --validate-suite` trains once. The selected point must meet the individual budgets and improve the cost on each of a primary job, octagon and reversal, with seeds incremented by 1, 2 and 3. Override the first with `--validation-gcode`. Pulse digests and ordered relative XY vertices on a 1 nm grid detect repeated paths, including translation, feed or dwell changes and collinear subdivisions. The displayed validation cost is the largest job ratio. `optimization.validation_jobs` retains the separate captures, source and setup, results, link configuration and seeds. No candidate is deployed.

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
uv venv .venv && uv pip install --python .venv/bin/python cffi greenlet pyserial python-can jinja2 numpy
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

### Local firmware and virtual connections

Use a trusted checkout and trusted configuration files. Studio uses the checkout selected on the server. Browser access to SIL is limited to loopback origins and the hosted PrintSim Studio. The local CLI and MCP tools also accept an explicit checkout.

1. Explicit CLI `--kalico` flag or MCP `kalico_repo` argument, when supplied
2. `KALICO_REPO` (or `PRINTSIM_KALICO_REPO`) environment variable
3. Sibling `../kalico` directory next to your `printsim/` repository root

For live Virtual MCU sessions, start with the generated configuration. Custom configurations must inline includes, omit SAVE_CONFIG and use `serial: {serial}` in `[mcu]` and `serial: {serial_tool}` in `[mcu tool]` (substitute each board name). Physical ports and CAN connections are rejected before startup. Use `probe_tap` or `probe_beacon` for `[probe]`. BLTouch needs a dedicated `[bltouch]` section. The optional `--uds` link requires an unused path.

Replay schema 1.1 binds the label, firmware metadata and summary metrics to the bundle digest. Verification recomputes metrics from the timeline. Record older bundles again to verify provenance. Comparisons require overlapping timelines and a unique baseline. A failed wire command check excludes that run from rankings.

---

### Reading a firmware comparison

Live virtual prints select the plant from the spec’s drive type unless you set an explicit override. Virtual MCU sessions support Cartesian and CoreXY kinematics. A Delta session or a live single-tool comparison requesting another tool returns an error. Use the 3D trajectory simulator for Delta motion.

Replay flow comes from the change in deposited mass over each sample interval. The planner supplies source lines when it can map them. Studio displays a dash for missing telemetry and the bundle lists these fields under `unavailable_channels`. Check this list before reading raw arrays, where older clients expect fixed shapes.

Calling `verify_replay_bundle` alone checks archive integrity. Supply `replay_fn` for an independent run. Inspect `replayed` and `exact_match` separately from the tolerance-based `passed` result.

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
| `compare_firmwares_sil` | Runs side-by-side multi-firmware SIL A/B comparisons (Kalico, Klipper, Serval, Marlin, RepRapFirmware) on the shared 3D plant, including live binary `klippy.py` mode (`use_live_binary=true`, `enable_postprocess=true`, `kalico_repo`; CLI `printsim sil-compare-fw --live-binary`). |
| `run_virtual_print_metrology` | Generates a calibration coupon using `spec_path` or `spec_yaml`. Select `pa_mode` (`recipr`, `power_law`, `linear`, or `none`; `power_law` requires `use_live_klippy=true` and is CLI/MCP-only — `POST /api/sil/virtual-print` currently accepts `recipr`, `linear`, or `none`), `use_live_klippy`, and `plant_mode`. Use `export_stl_path` or `export_ply_path` for mesh output. |
| `inspect_sil_replay_bundle` | Loads and inspects a recorded SIL Replay Bundle for deterministic time-travel debugging and Studio playback (CLI `printsim sil-replay`). |
| `export_kalico_state_shape` | Exports a 3D FEA-derived Kalico state- & shape-aware `printer.cfg` block (`[input_shaper]`, `[belt_frequency_map]`, `[shape_aware_shaping]`, `[gcode_arcs]`; CLI `printsim export-kalico`, `POST /api/export-kalico`). |
| `evaluate_serval_trajectory` / `compare_serval_trajectories` | Evaluates or A/B-compares Serval / planner-agnostic trajectories on coupled 2D stepper/FOC plants (CLI `printsim sil-serval`, `POST /api/sil/serval`; see [Serval Guide](SERVAL_SIL_DEV_GUIDE.md)). |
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
| **`printer.cfg`, `limited_corexy`, planner, multi-MCU & 3D FEA Export** | `uv run pytest tests/test_sil_klippy_batch.py tests/test_sil_production_cfg.py tests/test_sil_wire_to_plant.py tests/test_export_kalico.py -q` | Boots real `klippy.py` in batch mode against `docs/dual_ouroboros_day1_printer.cfg`, `docs/dual_ouroboros_full_stack_printer.cfg`, and `export_kalico_state_shape_config()` (`planner_profile="c2_spline"|"global_c2"|"trapezoidal"`, auto-emitting `[gcode_arcs]` `shaper_pre_expand: True` and exposed via `POST /api/export-kalico` with `yaml_text`/`spec`/`spec_path`), validates every config option, decodes binary `queue_step` / `queue_step_hp` / `queue_pwm_out` / `tmc4671_sync_queue_ff` wire packets with per-OID 64-bit peripheral clock unwrapping (zero wrap cascade on long lookahead `M106`/CPAP prints), and replays them into the FOC (with optional 2nd frame mode, spatially-varying 3D FEA belt stiffness, CoreXY cross-coupling, and viscoelastic melt-zone bead audit) or open-loop stepper physical plant (`printsim sil ... --wire-plant --plant-mode foc\|open_loop_stepper`). |
| **Nonlinear Per-Span Belt & `[belt_frequency_map]` SIL** | `uv run pytest tests/test_sil_belt_bridge.py -q` | Couples SIL trajectories to `fea/belt_drive_sim.py` & `fea/gantry_racking.py` (per-span slack, flapping, yaw racking, corner-vs-center stiffness sweep; `printsim sil ... --nonlinear-belt`). |
| **Extruder PA (`kin_extruder.c`) & `ControlMPC`** | `uv run pytest tests/test_sil_extruder_mpc.py -q` | Compiles real `kin_extruder.c` (`linear`/`tanh`/`recipr`) and steps real `ControlMPC` closed-loop against a physical hotend ODE. |
| **TMC4671 `host_table`, Track 3A/3B (`pin_rotor_ff`, `mode_space_ff`) & `src/tmc4671_sync.c` C-ISR** | `uv run pytest tests/test_sil_tmc_wire_replay.py tests/test_sil_dual_board.py tests/test_sil_track3_pin_rotor_mode_space.py -q` | Encodes real `msgproto` packets (including `tmc4671_sync_config_recoil`), dispatches into compiled `tmc4671_sync.c`, tests dual-board USB jitter (`0.5–4.0 ms`), 6-tick safe underrun ramp-down, and verifies CoreXY mode-space decoupling cuts Corner FL pure-Y parasitic X crosstalk by `> 80%` and corner ballbar circularity by `> 35%` on the nonlinear per-span belt plant. |
| **Safety Interlocks & First-Power-On Faults** | `uv run pytest tests/test_sil_safety_faults.py -q` | Inverted encoder, unplugged encoder, single-motor phase loss, mid-move USB unplug, and thermistor open/short under `ControlMPC`. |
| **Long-Print Motor Heat, 48 V Regen & 10k-Move Soak** | `uv run pytest tests/test_sil_print_soak.py -q` | 60-min `60 °C` chamber motor winding temp, 48 V bus regen voltage spike vs. capacitance, and 10,698-move streaming soak. |
| **STM32H723 C99 Strict Build, SRAM & TIM6 Cycle Budget** | `uv run pytest tests/test_sil_stm32_build.py -q` | `-std=gnu99 -Wall -Wextra -Werror`, `struct tmc4671_sync_s` DTCM footprint (`1,072 B` ARM32 / `1,088 B` LP64, `0.82%` of 128 KB DTCM), 1 kHz TIM6 utilization estimate including blocking transfers at 4.0625 MHz SPI on a 520 MHz H723, and ARM `arm-none-eabi-gcc` build when installed. |
| **Rust `FOCI.rs` (`ouroboros-fw`) Backend Parity** | `uv run pytest tests/test_sil_foci_fil.py -q` | 12-byte PWL contract, `foci-trace` USB codec, C-vs-FOCI tracking & underrun parity, and Katapult rollback equivalence. |
| **Live Virtual MCU & Hybrid C-Core FIL (Closed-Loop UDS `klippy.py`)** | `uv run pytest tests/test_sil_virtual_mcu.py -q` or `printsim virtual-printer` | Live `klippy.py` closed-loop G28/QGL/probe/bed_mesh, PID/ControlMPC/`power_law` PA/`[cpap_lookahead]`/thermal runaway, ADXL345/SHAPER_CALIBRATE/`BELT_RING_TRIM_SAMPLE`, TMC2209 UART/sensorless homing, 3-MCU Dual-Ouroboros TMC4671 AWD full stack, live `klippy.py` directly driving two compiled C-core `kalico.elf` MCUs (`c_core_mcus`) across Mode 0 (`torque_mirror`), Mode 1 (`position_equalizer`), and Mode 2 (`feedforward` dual-CQ + Field Weakening), all 8 verbatim `example-awd-ouroboros.cfg` `AWD_STAGE_*` macros + real C `TIM6` following-error & torque-divergence hardware E-stops, `[tmc4671_rls_drift]` `auto_trim` + `[tmc4671_crash_guard]` live collision pause/recovery + `status_interlock` `STATUS_MASK` homing preservation, and full-slicer stack live soak (`[bed_mesh]` + `[feature_accel]` + `[firmware_retraction]` + `[gcode_arcs]` + `[shape_aware_shaping]` + `C^2` spline + `ControlMPC` + `SAVE/RESTORE_GCODE_STATE`). |
| **Compiled MCU C-Core FIL (`kalico/src/simulator/`)** | `uv run pytest tests/test_sil_mcu_c_fil.py -q` | Compiles and drives authentic Klipper/Kalico C firmware (`sched.c`, `stepper.c`, `trsync.c`) in-the-loop against PrintSim. |
| **3D Multiphysics Plant & Multi-Firmware Adapters** | `uv run pytest tests/test_sil_plant_3d_and_adapters.py -q` or `printsim sil-compare-fw [--live-binary]` | 3D coupled kinematics/belt/thermal plant and cross-firmware adapter parity (Kalico live-binary `klippy.py` step-stream + State+Shape/C²/adaptive arcs, Klipper, Serval, Marlin, RRF). |
| **3D Virtual Print Metrology & Time-Travel Replay Bundles** | `uv run pytest tests/test_sil_virtual_print_3d.py tests/test_sil_platform_wiring.py -q` or `printsim virtual-print [--live-klippy --foc-ff]` / `printsim sil-replay` | 3D extruded-bead metrology (synthetic coupon or real `klippy.py` binary step-stream via `run_live_klippy_virtual_print_3d()` with `plant_mode="auto"|"foc"|"open_loop_stepper"|"stepper"`, physical shear-thinning viscoelastic melt ODE, exact retraction-backlash conservation, `G28` Z-homing layer anchoring, dynamic `power_law`/`recipr` PA calibration, and exact 4-motor CoreXY `0.25×` 50k–80k mm/s² 48V FOC `PlannedLoad` `host_table` FF passing 13/13 gates), deterministic Replay Bundles, `/api/sil/*` endpoints, MCP tools, and Studio `SilTimeTravelDebugger` / `VirtualPrintViewportLayer`. |
| **Hardware-Free Phase 0A/0B What-If Envelope** | `uv run printsim sil docs/dual_ouroboros_reference_spec.yaml --whatif` | Synthesizes Best / Nominal / Worst-Case Klipper ADXL CSVs & 5-point belt maps and tests each reality end-to-end. |

### Testing Against a Different Printer
Swap `docs/dual_ouroboros_reference_spec.yaml` for any preset in `examples/` (e.g. `examples/corexy_voron_style.yaml`, `examples/vzbot_330_awd.yaml`, `examples/siboor_trident_cnc_awd.yaml`) or export your own printer YAML from the Web Studio.

---

## 5. GitHub Actions CI Integration

Four ready-to-run SIL/firmware workflows live in `.github/workflows/`:
- **[`.github/workflows/sil-bench.yml`](../.github/workflows/sil-bench.yml)** — `workflow_dispatch` with optional `kalico_repo` and `kalico_ref` inputs to run PrintSim's full SIL test suite against any Kalico repository, branch, or PR.
- **[`.github/workflows/stm32-firmware-check.yml`](../.github/workflows/stm32-firmware-check.yml)** — installs `gcc-arm-none-eabi` on Ubuntu and cross-compiles Kalico's real STM32H723 (`CONFIG_MACH_STM32H7=y`) `tmc4671_sync.o`, reporting exact ARM Cortex-M7 flash/SRAM usage via `arm-none-eabi-size`.
- **[`.github/workflows/serval-sil-bench.yml`](../.github/workflows/serval-sil-bench.yml)** — runs automatically on SIL PRs and via `workflow_dispatch` to execute the 9 Serval/SIL test suites and upload an HTML/SVG smoke report.
- **[`.github/workflows/paired-sil.yml`](../.github/workflows/paired-sil.yml)** — manual `workflow_dispatch` workflow for reproducible paired `firmware-lab` campaigns against a pinned Kalico revision.

*(HTTP endpoints for local Studio / automation: `POST /api/sil/run`, `/api/sil/serval`, `/api/sil/virtual-printer`, `/api/sil/compare-firmwares`, `/api/sil/virtual-print`, `/api/sil/replay-diff`, and `/api/export-kalico`; see [`AI_AGENT_INTEGRATION.md`](AI_AGENT_INTEGRATION.md#4-http-rest-api-fastapi-server).)*

---

## 6. Troubleshooting & Platform Notes

- **macOS (`klippy/chelper/c_helper.so`):** Upstream Klipper/Kalico's `chelper/__init__.py` passes Linux/GCC-only flags (`-fwhole-program`) and includes `<sys/prctl.h>`. PrintSim's [`klippy_batch.py`](../src/printsim/sil/klippy_batch.py) automatically pre-compiles `c_helper.so` on macOS using Apple Clang + a clean temporary `<sys/prctl.h>` shim — zero edits to your Klipper/Kalico repo required.
- **Sandboxed AI Agents & Local Server (`[Errno 1] Operation not permitted` reading `../kalico`):** Many AI coding agent sandboxes restrict child processes to the active `printsim/` workspace directory. If `uv run printsim serve --reload` is launched inside such a sandbox, the Studio UI will load normally at `http://127.0.0.1:8000` for all PrintSim-only features, but clicking **Run SIL Bench** will fail with `[Errno 1] Operation not permitted` when the backend tries to import `klippy/extras/tmc4671_ff_table.py` from `../kalico`. To run the Kalico SIL Virtual Bench locally, either start `uv run printsim serve --port 8000 --reload` directly in your own local terminal (outside the agent sandbox) or add your `kalico/` checkout to the sandbox's allowed read directories. All PrintSim SIL tests catch `OSError` cleanly and skip Kalico-coupled tests gracefully when a sibling checkout isn't readable.
- **Upstream Klipper vs. Kalico:** Full `klippy.py` batch replay (`klippy_batch.py`), `kin_extruder.c` linear PA, and PrintSim's 2D multiphysics plant work with **both** upstream Klipper and Kalico; Kalico-specific scenarios (`smooth_convex_kv`, `recipr` PA, `ControlMPC`, `[feature_accel]`, `[cpap_lookahead]`, `tmc4671_sync.c`) require a Kalico checkout containing those modules.


## Reproducible paired runs

Run `python3 scripts/run_printsim_sil_gate.py --strict --foci-backend python --fleet --json-out /tmp/bench.json` in the sibling Kalico checkout to require the compiled C ISR and deliberately compare it with the Python FOCI reference. With `--foci-backend rust`, point `PRINTSIM_FOCI_REPO` at a Rust checkout containing the `foci-fil` crate and install Cargo. A missing native backend then fails the request. Auto mode labels Python substitution as degraded. Strict runs reject degraded coverage.

The paired CI jobs resolve both repositories to immutable revisions at startup and pin PrintDB. A manual run accepts an exact counterpart commit SHA. Private sibling repositories need read access via the optional `PAIRED_SIL_READ_TOKEN` Actions secret. The jobs exercise Kalico offline first, then verify PrintDB hydration in both environments. Their artifacts include revisions, dependency lists, separate test records and the planner report. Accelerated wall-clock tests run separately.

`printsim sil --gcode` keeps the reference control and adds a required Klippy replay of the supplied text. The JSON includes input, dictionary and per-board wire hashes. Generated configurations support belt-driven CoreXY, Cartesian bedslingers and box Cartesian machines with synthetic dictionaries and the supplied travel and drive geometry. Supply a standalone printer config for other board layouts. A 3D print using `--foc-ff` applies modeled feedforward outside the host queue.

`sil-compare-fw --live-binary` requires the real Kalico host. For troubleshooting, `--allow-live-fallback` records the error and excludes the emulated replacement from rankings. Zero jerk and zero spline tolerance disable those features. The native parser defaults to Kalico motion modes. Pass `dialect="marlin"` to retain independent print and travel acceleration overrides.


## Interpreting results

- **Time bases.** The 25 kHz motor integration grid is independent of the default 1 kHz TIM6 sync loop. The timing model counts wire occupancy, address pauses, software work and a margin. Verify timing on the board before relying on it. The A/B corpus reports its integration interval as `corpus_dt_s`. Keep the default 40 µs for precision comparisons. The separate 5 kHz fleet screen checks broad behavior. Coarse sampling can change peak errors and reverse a sub-micron result.
- **Decoded commands.** Identify a feedforward stream by board, sync OID and motor. Convert wire RPM using the corresponding rotation distance. When there is no velocity table, the drive holds the mean velocity of each reconstructed interval so compressed pulses between samples count toward displacement. The q-axis winding model applies bus and current limits before computing motor force. Inspect both command validity and electrical feasibility. This approximation omits field weakening and full d/q dynamics.
- **Logger verification.** Scenario 4 polls at 50 Hz and compares signed current registers with the simulated plant. Its motion source is the paired Kalico checkout's compiled `trapq_sample_at` evaluator. It requires both positive and negative cruise samples. The separate offline analyzer reads a higher-rate synthetic trace to resolve cogging.
- **Feedback.** See `LiveKlippySession.provenance` for each virtual board. The live transport, compiled C tests and 3D replay cover different paths. `lockstep_belt.run_lockstep_belt_fil` exercises a single host-compiled MCU with a synthetic move and table. The emitted step edges and signed ISR register writes drive a modeled belt. It returns encoder and current samples on the same clock for underrun, bias and fault tests. It does not exercise USB scheduling, real SPI timing or a whole machine. 3D planned-load feedforward bypasses the host queue.
- **Model exchange.** Version 1 of the axis model carries the mass basis and locked-shaft stiffness in N/m. Use the derived locked-rotor frequency for a dynamic rotor plant and inverse-model smoothing. Preserve the coupled modal frequency for other shaper fits. Keep RMS and peak motor quantities separate. Kalico rejects unversioned bridge data. The signoff interval propagates signed central differences through each applicable acceleration cap using 8,192 correlated draws. This estimates local sensitivity, without a claim of hardware accuracy.

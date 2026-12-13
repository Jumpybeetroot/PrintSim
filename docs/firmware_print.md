# Slicer motion and material replay

The paired firmware lab can use a sliced job as the source of its XY workload. Kalico plans the projected XY moves. Both native simulator boards consume the captured STEP commands and drive a modeled CoreXY plant. The material pass uses each run’s nominal clock and simulated nozzle path. Z, extrusion, heater and fan behavior are estimates from the file and the printer spec. No printer, serial device or slicer macro is involved.

## Try a job

Run the following in a PrintSim environment with the paired Kalico checkout. The built-in `mixed` job includes a perimeter seam, retract and prime cycles, a variable-width wall, a full circle, zigzag infill and a bridge on the next layer. Use `seam`, `thin_wall`, `curve` or `infill` to isolate a workload.

```python
from pathlib import Path

from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil.firmware_inputs import prepare_lab
from printsim.sil.firmware_lab import Experiment, replay_case
from printsim.sil.firmware_print import fixture_gcode, iter_print_windows, score_print

spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
repo = Path("../kalico").resolve()
job = fixture_gcode("mixed")
# For slicer output use job = Path("part.gcode").read_text(encoding="utf-8")
for w in iter_print_windows(job, spec=spec, max_seconds=4):
    inputs = prepare_lab(spec, repo, w.xy_gcode)
    run = replay_case(inputs, Experiment("nominal"))
    if not run["passed"]:
        raise RuntimeError(run["reason"])
    score = score_print(w, run["samples"])
    print(w.metadata["window_index"], score["metrics"])
```

A minimal single-nozzle job for the same API follows. Fan speed affects cooling on the bridge. Change `M106 S255` to `M107` to compare.

```gcode
G21
G90
M83
M109 S220
G0 X40 Y40 Z0.2 F9000
;TYPE:External perimeter
G1 X50 E0.374 F2400
G1 E-0.4 F1800
G0 X40 Y41 Z0.4 F9000
G1 E0.4 F1800
M106 S255
;TYPE:Bridge
G1 X50 E0.374 F2400
M400
```

## What enters Kalico

* The source is read as data. The batch input contains a generated starting position, a 25 ms initial wait, absolute XY and feed rates, timed waits, and a final synchronization. No user-provided extended command reaches the host.
* The PrintSim modal parser tracks millimetre G0/G1, XY G2/G3 chords, G90/G91, M82/M83, G92, G28 coordinate resets, G4 waits and explicit E-only retractions. G91 also makes E relative in Kalico. Arc E is distributed across chords. M220/M221 adjust speed and filament length. G28 resets the selected coordinates in the parser. A discontinuous reset after motion is rejected.
* `M104` and `M109` positive targets, `M106`/`M107` for fan 0, `SET_PRESSURE_ADVANCE ADVANCE=`, `SET_PRINT_FEATURE`, `;TYPE:` and `;FEATURE:` supply material metadata. Initial assumptions are a preheated nozzle at 220 °C, fan off, zero pressure advance and a stationary machine at the origin. Filament and hotend parameters come from the spec. The examples use 1.75 mm filament.
* Inch mode, non-XY arc planes, extra tools, volumetric E, firmware retract/unretract, IDEX and explicit kinematic teleports are unsupported. Expand firmware retractions and positioning macros into explicit motions before use. Other excluded commands such as start macros, acceleration changes, heater waits and machine-specific controls may affect a real job. Check `metadata.job.ignored_commands` and `metadata.warnings`. Source M400 commands are replaced by one flush at the end of each replay.
* E-only and Z-only moves are converted to waits using their requested feed. Stationary moves have a 2.5 ms minimum so the 1 kHz trace resolves them. XYZ moves use the XY projection of the requested speed. The scorer associates a layer with each new printing height and ignores non-depositing Z hops. This convention suits planar parts. Continuous Z ramps can produce many inferred layers.

## Coverage and boundary conditions

`prepare_print` selects just the first window. `iter_print_windows` parses the whole source, then yields ordered independent replays. An optional one-based `start_line` retains prior modal, retraction and layer state. Windows track original line ranges and SHA-256 hashes of source and generated XY. A long segment may straddle two windows on the same source line. The window index distinguishes those pieces. A travel-only window has no print percentage.

The estimate `max_seconds` may be 0.1–8 seconds. The splitter preserves all motion, split filament and stationary waits. A tail with insufficient XY is attached to the preceding replay. The real planner applies its own speed and acceleration limits. The short lab bounds still apply, including 64 KiB, 2048 lines, 10 seconds and at least one physical STEP. Unsplittable long dwells, motion outside the bed, inadequate sampling and truncated replays produce errors. With the default `score_print`, controller, planner, pressure and thermal histories restart at each window. The material tracker restores outstanding retraction debt. A seam at a window boundary can be artificial. Use the same source, spec and partition when comparing candidates.

## Synchronize filament timing to shaped motion

The optional `shaped_mm` argument changes when the material model receives each depositing move’s E. It leaves Kalico, the native boards and the motion replay unchanged. The default remains nominal XY timing. Both `score_print` and `score_print_window` accept this argument.

Use the captured continuous A/B positions on the existing replay clock. In the first example, after obtaining `inputs` and a successful `run`, construct the shaped XY reference as follows.

```python
import numpy as np
from printsim.sil.firmware_inputs import read_plan

times, channels = read_plan(inputs.motion, inputs.clock_hz)
ticks = np.arange(1, inputs.ticks + 1) * inputs.period
a, b = [np.interp(ticks, times, c) for c in channels[:2]]
shaped_mm = np.column_stack(((a + b) / 2, (a - b) / 2))
score = score_print(w, run["samples"], shaped_mm=shaped_mm)
print(score["extrusion"])
```

Each row is a relative XY pair in millimetres at a pre-interrupt tick. The scheduler adds the zero-time origin internally. It uses the nominal source intervals, captured shaped XY distance, existing pressure advance and pressure-model parameters. The measured nozzle path and bead quality never enter the schedule.

For each eligible leg, normalized cumulative shaped distance `u` becomes `u + k u (1 − u)`. The taper preserves both endpoints. Its coefficient is the smaller of 0.30 and four times the residual pressure lead divided by leg duration. Residual lead is the model’s tangent time constant less the slicer PA, clipped to 0–4 ms. This is a taper setting. It does not measure nozzle latency. A single blend toward nominal timing limits each tick’s speed change to 30% of the original leg peak and limits cumulative E displacement to 8% of leg E. The peak also respects the reference hotend flow capacity unless the original schedule already exceeded it, in which case no further peak increase is allowed.

Each source leg conserves signed E. Travel, retract, prime, dwell and moves with outstanding retraction debt keep their original timing. Existing pressure advance still runs after scheduling. The rate limits apply to the model input before PA. No extruder stepper torque or acceleration constraints are simulated here.

`extrusion.schedule_sha256` covers per-leg source lines, time boundaries and signed filament increments. `shaped_sha256` separately identifies the supplied XY array. Compare `nominal_peak_deposition_rate_mm_s` and `peak_deposition_rate_mm_s` alongside modeled nozzle outflow `metrics.peak_flow_mm3_s`, which includes pressure effects. The all-move `peak_e_rate_mm_s` may be set by a retract. A lower width cost can require faster filament feed.


## Carry material between adjacent windows

`score_print_window` is an optional second pass over the full-resolution samples. It carries signed filament compression, hotend temperature, fan duty and whether a bead was open at the boundary. Each call returns a score and a frozen `MaterialState`. Keep one state per trial and scenario. Only the current trace and one state per stream need to stay in memory.

```python
from dataclasses import asdict
import json
from printsim.sil.firmware_print import MaterialState, score_print_window

state = None
for w, samples in recorded_windows:  # ordered (PrintWindow, full run["samples"]) pairs
    score, state = score_print_window(w, samples, previous=state)
    print(score["boundary"], score["cumulative"])
    checkpoint = json.dumps(asdict(state), allow_nan=False)

# To resume, use this state with the next window from the same selection.
restored = MaterialState(**json.loads(checkpoint))
```

Use the original slicer text, printer spec, starting line and window duration. A stream starts at index 1. Each subsequent window must follow its predecessor in index, source line order, XYZ position and outstanding retraction debt. A long line can appear in consecutive windows. A repeated or missing window raises an error. Confirm the final `state.window_index` equals `state.window_count` before reporting a complete selection.

Saved research runs can be rescored without recompiling the simulator. The diagnostics reader checks the summary, database, printer, source projection, trial and scenario coverage. It reads full traces from SQLite. The downsampled dashboard points omit control ticks and cannot replace those traces.

```python
from printsim.sil.firmware_diagnostics import diagnose

result = diagnose(
    "summary.json", "experiments.sqlite3",
    gcode=Path("part.gcode").read_text(encoding="utf-8"), spec=spec,
)
for row in result["material"]:
    print(row["trial"], row["case"], row["job"], row["cumulative"])
```

The material clock includes extrusion, travel, retractions, primes and source dwells. It skips synthetic pre-roll and settling. `boundary` reports those excluded durations and the active interval in milliseconds. Its endpoint pressure closes out the velocity-dependent pressure advance preload. The next interval establishes its own preload immediately. A segment’s last flowing pressure can therefore differ from the boundary pressure.

The initial compression is the negative of any outstanding retraction at the first selected command. Later windows use the previous physical compression directly. Retraction debt still controls the intended bead volume. Subtracting it again from the physical state would double-count pullback. The cumulative check uses signed source E, including primes and retractions, independently of the pressure solver.

```text
signed_input_mm3 = deposited_mm3 + ooze_mm3 + stored_volume_mm3
stored_volume_mm3 = filament_area_mm2 × (final_compression_mm − initial_compression_mm)
```

`cumulative.print_error_pct` uses accumulated cost and target volume. The original independent scores and saved records stay unchanged. Both passes use independently planned XY windows. XY velocity, controller state, belt motion, the contraction centroid and the bridge shape restart at each boundary. Material continuation cannot reconstruct a continuous mechanical print. Pressure and cooling are model estimates. A score change shows sensitivity to the boundary assumption and does not establish print quality on hardware.

`MaterialState.material_sha256` identifies the resolved pressure and thermal inputs. A changed calibration or missing fingerprint requires a new replay from the first window. Older recordings may still supply XY traces for [diagnostics](firmware_research.md#friction-and-extrusion) if their independent scores reproduce exactly.


## Reading a score

The scorer aligns cumulative nominal XY distance to sampled planner time between stationary anchors. Each source move’s E increment follows that clock. PrintSim’s pressure tracker integrates command, preload, compression and outflow. Retraction debt is repaid before assigning positive filament to a target bead. Outflow off the printed path counts as ooze. The volume balance checks signed filament supply against deposition, ooze and change in stored volume. The hotend model supplies a reference flow limit at the first depositing temperature. Excess flow is diagnostic and does not clamp extrusion. A lumped heater-power balance and first-order fan response feed PrintSim’s thermal contraction, curl and bridge sag model. Neither heater soak time nor closed-loop extruder electronics are replayed.

For each depositing segment the bead width is outflow volume divided by layer height and measured XY path length. The target uses intended volume and ideal length. `segments` contains absolute XYZ endpoints in millimetres for the nominal path and cooled modeled bead, width, height, deposition, source line, layer, timing and process signals. The full sampled path contributes to the mean 3D distance to the intended line segment, including sag between the endpoints.

`print_error_pct` is a relative cost. Lower is better. Each depositing segment contributes its target volume times the sum of absolute width error and mean placement distance, both divided by target width. Add ooze volume and divide by total target volume, then multiply by 100. This score can exceed 100. It estimates differences between matched runs and has no calibrated pass threshold. It does not predict a fraction of rejected parts. Short windows with an initially unpressurized nozzle can have large width errors. Inspect the separate pressure, excess flow, droop and volume balance metrics before attributing the result to motion control.

To aggregate independent windows, sum `print_error_cost_mm3` and target volumes before dividing. Include any travel-window ooze. Never average percentages across windows of different size.

The focused regression suite is `uv run pytest -q tests/test_firmware_print.py tests/test_firmware_material.py tests/test_firmware_extrusion.py`. The paired test requires Kalico’s batch plugin and native simulator toolchain.

# PrintSim project review · December 11, 2026

**Repair status.** All 19 findings have corresponding changes in the working tree. See [repair verification](#repair-verification) for the results and remaining limits. The original observations, line references and release recommendation below describe the reviewed revision.

**Original recommendation.** Hold the release. A sweep can include raw G-code after the caller opts out. A travel-only job earns a perfect print score, and changing a dimensional target changes what the simulator reports as measured. The measured-machine and hotend regression checks passed. Those checks exercise different properties from these failures.

**Scope.** I found 19 issues across the Python solvers and SDK, G-code, software-in-the-loop simulation, API, CLI, MCP, Studio, tests and packaging. Findings 1–11 are high priority because they affect disclosure, geometry, numerical results or the integrity of a comparison. Findings 12–18 cover narrower scenarios and test reliability. Finding 19 concerns distribution. Each finding includes an observed result and a proposed regression check.

I began on `main` at `d831ebd` and finished at `d586bd12dcf37143637aaca5b61561b6864f3f64`, 14 commits ahead of the local `origin/main` reference. All eight files committed during the review matched the inspected copies by checksum. I marked behavior specific to the latest changes with **d586bd1**. Live checks used the sibling Kalico checkout at `5e8c80de` with local edits. The review adds no implementation, baseline or waiver changes.

This was a risk-based review with source inspection, local experiments and the project verification gates. I did not collect new physical measurements, test the public deployment or exercise every printer and firmware combination. Run the Python examples independently from the checkout root in the project’s development environment. The live print example also requires Kalico.

## High priority

### 1. A cached sweep can put private G-code back into a report

[engine/sweep.py](../src/printsim/engine/sweep.py#L525) · [engine/manifest.py](../src/printsim/engine/manifest.py#L233)

Run a one-case sweep twice with the same SQLite cache, base spec and G-code. Set `bundle_gcode` and `bundle_spec` to true on the first run, then false on the second. I found the original synthetic G-code marker and bundled spec in the second `results.json`. The computation key correctly ignores packaging preferences, but the cache hit returns the entire previous manifest. This can expose a toolpath when someone shares a report they intended to redact.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import yaml
from printsim.engine.sweep import run_sweep

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    source = "G1 X17 F3000 ; private-test-sentinel"
    for bundle in (True, False):
        config = dict(base_spec="examples/cartesian_bedslinger.yaml",
                      gcode_text=source, bundle_gcode=bundle, bundle_spec=bundle)
        path = root / "sweep.yaml"
        path.write_text(yaml.safe_dump(config))
        out = root / str(bundle)
        run = run_sweep(path, cache_db=root / "cache.sqlite", workers=1, out_dir=out)
        print(bundle, run.cache_hits, source in (out / "results.json").read_text(),
              bool(run.cases[0].manifest.get("bundled_spec")))
```

**Fix and test.** Cache numerical results separately. Always serialize the current manifest on a cache hit. Exercise both opt-in orders with the same cache and assert presence or absence in the output file. Until fixed, use a fresh cache or disable caching before sharing a redacted sweep.

### 2. A live print with no deposited material passes all 13 checks

[sil/virtual_print_3d.py](../src/printsim/sil/virtual_print_3d.py#L1812) · [gate calculation](../src/printsim/sil/virtual_print_3d.py#L1895)

I sent `G90`, `G0 X40 F6000`, `G0 Y10` to `run_live_klippy_virtual_print_3d` on `voron_monolith_awd`. Klippy completed, the mesh contained **zero triangles**, and metrology returned **100/100**, `passed=True` and no failed gates. A synthetic wire trace with zero extrusion did the same. Empty runs and absent features contribute zero error and receive full credit.

```python
from printsim.presets import load_preset_by_id
from printsim.sil.virtual_print_3d import run_live_klippy_virtual_print_3d

spec = load_preset_by_id("voron_monolith_awd")
result, wire = run_live_klippy_virtual_print_3d(spec, gcode_text="G90\nG0 X40 F6000\nG0 Y10")
print(wire.klippy_batch_passed, result.mesh.triangle_count,
      result.scorecard.passed, result.scorecard.overall_score_pct)
```

**Fix and test.** Require a positive deposited volume and measurable geometry for a print verdict. Treat absent optional features as unscored, and explicitly fail a missing required coupon feature. Cover travel-only, retraction-only, a missing hole and a valid coupon.

### 3. Changing the requested dimensions changes the “measurement” of an identical mesh

[sil/virtual_print_3d.py](../src/printsim/sil/virtual_print_3d.py#L1229)

I generated one single-layer calibration coupon, then changed only its nominal dimensions. Both mesh position arrays were identical. The formulas add the simulated deviation from the commanded path to the requested nominal size. A path generated for the wrong dimensions can therefore appear accurate.

| Requested width / hole diameter | Reported width / hole diameter | Reported errors |
| --- | --- | --- |
| 24 / 10 mm | 23.982 / 9.961 mm | −18.4 / −39.0 µm |
| 34 / 6 mm | 33.982 / 5.961 mm | −18.4 / −39.0 µm |

```python
import numpy as np
from printsim.sil.virtual_print_3d import (
    build_virtual_print_3d_from_trajectory, generate_calibration_coupon_trajectory,
)

path = generate_calibration_coupon_trajectory(layers=1)
meshes = []
for outside, hole in [(24, 10), (34, 6)]:
    path.nominal_od_mm, path.nominal_id_hole_mm = outside, hole
    result = build_virtual_print_3d_from_trajectory(path)
    meshes.append(result.mesh.positions.copy())
    card = result.scorecard
    print(card.od_measured_mm, card.id_hole_measured_mm)
print(np.array_equal(*meshes))
```

**Fix and test.** Compute measured dimensions solely from deposited geometry. Compare them to the supplied CAD targets. Report path-following deviation as a separate quantity. Varying the targets alone must leave measured dimensions unchanged.

### 4. A coordinate reset hides a move outside the build volume

[gcode/parser.py](../src/printsim/gcode/parser.py#L292) · [sil/firmware_adapter.py](../src/printsim/sil/firmware_adapter.py#L464) · [bounds check](../src/printsim/gcode/simulator.py#L877)

On the 220 mm bedslinger, these commands finish at physical X = 230 mm.

```gcode
G90
G1 X210 F6000
G92 X0
G1 X20
```

The parser reports zero unresolved lines and restarts the second segment at physical X = 0. The evaluator returns no bounds issue. The equivalent direct move to X = 230 produces the expected warning. Both parsers overwrite physical position when the logical origin changes.

**Fix and test.** Maintain independent machine coordinates and logical offsets. Verify physical continuity, bounds and sampled position for absolute, relative, partial-axis and E-only resets. Compare to an equivalent path without resets.

### 5. Static Studio can return a simulation for a different position

[Studio request](../web/src/App.tsx#L1510) · [prebake](../scripts/build_gh_pages_data.py#L149) · [cache predicate](../web/src/utils/pagesApiBridge.ts#L941) · [dispatcher](../src/printsim/wasm_dispatch.py#L446)

Studio asks for `position_ref="nozzle"`. The Pages bake omits that field and defaults to `gantry`. The browser accepts the cached result for either reference. I replayed both payloads through the dispatcher on the unmodified `voron_trident_300`, with the same 50% position, mesh and PLA.

| Reference | Nozzle world Y | Fundamental frequency |
| --- | ---: | ---: |
| Gantry, as baked | 157 mm | 38.59 Hz |
| Nozzle, as requested | 209 mm | 39.18 Hz |

For `voron_monolith_awd` the difference was 45 mm and 122.68 versus 125.00 Hz. A first edit can change both the intended parameter and the pose. The deployed Pages site was not used for this comparison.

**Fix and test.** Bake the same request Studio sends. Include the reference and segment-output flag in cache matching. Compare each baked response against a fresh dispatcher result, including nozzle coordinates and frequency. Carry the reference through [manifest replay](../src/printsim/engine/manifest.py#L469) as well.

### 6. The shared finite-element cache misses an in-place mass change

[fea/beam3d.py](../src/printsim/fea/beam3d.py#L520) · [fea/modal.py](../src/printsim/fea/modal.py#L3408)

On a fresh `cartesian_bedslinger` assembly, I called `solve_modal_fea(a, modes_only=True)`, added 0.100 kg to `a.node_map[a.toolhead_cog_node_id].lumped_mass_kg`, and solved again. The shared system returned the old **85.875 Hz**. Supplying `system=assemble_global_system(a)` gave **76.723 Hz**. The fingerprint checks list identities, counts and isolation flags. Mutable node properties do not participate. This affects SDK users reusing an assembly for design changes. The ordinary evaluator builds a fresh assembly.

```python
from printsim.fea import solve_modal_fea, assemble_global_system
from printsim.geometry.builder import build_assembly
from printsim.presets import load_preset_by_id

assembly = build_assembly(load_preset_by_id("cartesian_bedslinger"))
def frequency(**kwargs):
    return solve_modal_fea(assembly, modes_only=True, **kwargs).fundamental_freq_hz

print(frequency())
assembly.node_map[assembly.toolhead_cog_node_id].lumped_mass_kg += 0.100
print(frequency(), frequency(system=assemble_global_system(assembly)))
```

**Fix and test.** Establish an immutable assembly boundary or invalidate the system on physical changes. Check mass, support, position and stiffness edits against fresh assembly while preserving the one-assembly-per-evaluation performance test.

### 7. The replay debugger reports fabricated extrusion and source locations

[API](../src/printsim/api/server.py#L2309) · [CLI](../src/printsim/cli.py#L4692) · [MCP](../src/printsim/mcp_server.py#L2542) · [debugger](../web/src/components/SilTimeTravelDebugger.tsx#L73)

I posted two travel moves, `G0 X40 F6000` and `G0 Y10`, to `/api/sil/replay-diff` with the bedslinger. The baseline labeled all 279 samples `outer_wall`, reported up to **9 mm³/s** flow with no E motion and assigned move indices through 278. The API assigns line numbers by spreading them evenly over the job duration. MCP fills flow with 12 mm³/s, current with 1.2 A and belt tension with 42 N. These fields reach the comparison as telemetry.

**Fix and test.** Use one replay builder for all interfaces. Propagate move, feature and source-line identity from the planner. Derive deposition from the extrusion model, mark unavailable channels explicitly and exclude them from comparisons. Test a long travel followed by a short print with blank lines and comments.

### 8. Replay verification accepts changed inputs and a doubled timeline

[sil/replay_bundle.py](../src/printsim/sil/replay_bundle.py#L1366) · [re-execution checks](../src/printsim/sil/replay_bundle.py#L1412)

I independently changed the serialized top-level seed from 42 to 123 and the embedded manifest filament from PLA to ABS. Each modified bundle still returned `digest_ok=True`, `passed=True` and `exact_match=True`. Verification reuses the saved seed and manifest digest from the digest block. It skips reconciliation with those two live fields. An independent expected seed can catch a changed top-level value. Separately, a replay callback returned a freshly built bundle with twice the timestamps and otherwise identical samples. Verification returned `exact_match=False` but **passed**, with zero reported channel differences.

```python
from copy import deepcopy
from fastapi.testclient import TestClient
from printsim.api.server import create_app
from printsim.sil.replay_bundle import (
    SILReplayBundle, build_replay_bundle, verify_replay_bundle,
)
from printsim.presets import load_preset_by_id

gcode = "G0 X40 F6000\nG0 Y10"
payload = dict(spec_path="examples/cartesian_bedslinger.yaml", gcode_text=gcode)
data = TestClient(create_app()).post("/api/sil/replay-diff", json=payload).json()
raw = data["bundle_a"]
print(max(raw["timeline"]["flow_mm3_s"]))
for field in ("plant_seed", "filament"):
    edited = deepcopy(raw)
    if field == "plant_seed":
        edited["plant_seed"] = 123
    else:
        edited["run_manifest"]["filament_id"] = "abs"
    verdict = verify_replay_bundle(SILReplayBundle.from_dict(edited))
    print(field, verdict.digest_ok, verdict.passed, verdict.exact_match)

original = SILReplayBundle.from_dict(raw)
retimed = deepcopy(original.timeline)
retimed.t_s *= 2
spec = load_preset_by_id("cartesian_bedslinger")
other = build_replay_bundle(retimed, spec=spec, gcode_text=gcode)
verdict = verify_replay_bundle(original, replay_fn=lambda _: other)
print(verdict.passed, verdict.exact_match, verdict.mismatches)
```

**Fix and test.** Recompute the manifest digest, reconcile duplicated fields, and verify time, event indices and feature identity before toleranced signal comparisons. Distinguish archive consistency from a successful re-execution. Include altered-seed, altered-filament, retimed and unchanged controls.

### 9. The live simulator can substitute different printer hardware

[Drive selection](../src/printsim/sil/virtual_print_3d.py#L2951) · [extruder lookup](../src/printsim/sil/virtual_print_3d.py#L2836) · [heater lookup](../src/printsim/sil/virtual_peripherals.py#L1404) · [schema](../src/printsim/schema/printer.py#L9171)

Four checks exposed problems mapping the printer spec to the live simulator.

- A one-layer live run on `monolith_awd_servo_48v_300` selected `open_loop_stepper` despite `kinematics.drive_type=foc_servo`. Auto detection checks a driver field absent from the schema and the printer name. The [CLI](../src/printsim/cli.py#L4473), [API](../src/printsim/api/server.py#L463) and [MCP](../src/printsim/mcp_server.py#L2404) override auto with `foc` by default, including for ordinary steppers.
- `VirtualPrinterPlant.from_printer_spec` turned the 40 W bedslinger, 50 W Delta and 120 W Monolith hotends into **80 W** heaters. The field lives on `spec.toolhead.hotend`.
- For `delta_racer`, the same plant factory chooses CoreXY. The [virtual-printer API](../src/printsim/api/server.py#L2156) generates a Cartesian config and the [MCU binder](../src/printsim/sil/virtual_mcu.py#L2295) overwrites the plant accordingly. This finding concerns virtual printer sessions specifically. The separate 3D trajectory simulator has Delta logic.
- **d586bd1** · Capturing the generated Klippy configuration before replay, I changed `delta_racer` from 150 to 950 mm of Bowden tube. Both reciprocal pressure-advance fits produced `nonlinear_offset=0.3389`. The lookup misses both `spec.toolhead.extruder` and `bowden_tube_length_mm`, so the calibration uses a 65 mm direct-drive default.

**Fix and test.** Resolve hardware once from typed spec fields and use it in every entry point. Make explicit overrides win. Check drive selection with renamed machines, exact heater powers and a monotonic response to tube length. Test that a Delta session gets Delta kinematics or a clear unsupported-architecture error.

### 10. Identically labeled firmware comparisons can run different shapers

[Adapter shaping](../src/printsim/sil/firmware_adapter.py#L692) · [live selection](../src/printsim/sil/firmware_adapter.py#L1155) · [reported selection](../src/printsim/sil/firmware_adapter.py#L1316) · [API adapter list](../src/printsim/api/server.py#L2242)

On a two-leg path, emulated `mzv`, `zvd`, `smooth_flatness_zvd` and an invalid key yielded identical sampled X arrays while reporting the requested names. The API override `none` left Marlin running `zv`. **d586bd1** · A successful live Kalico run reported `shaper_applied="none"` but its trajectory metadata identified `smooth_flatness`, matching the generated configuration. This invalidates a shaped versus unshaped comparison.

**Fix and test.** Validate each adapter’s supported methods, honor disabled shaping, and report the effective method. Reject unsupported choices or expose a clearly labeled fallback. Test actual trajectories and emitted firmware settings as well as result labels.

### 11. Feedforward updates the motion but keeps the old error report

**d586bd1** · [Second plant run](../src/printsim/sil/virtual_print_3d.py#L3032) · [original metric calculation](../src/printsim/sil/wire_to_plant.py#L2361)

For the 48 V servo Monolith, I ran one layer at 300 mm/s and 50,000 mm/s² with `plant_mode="foc"`. With host-table feedforward disabled, the returned positions agreed with the wire summary. Enabling it replaced the actual positions and electrical peaks while retaining the original tracking and contour errors.

| Feedforward | Peak from XY samples | Reported peak | RMS from XY samples | Reported RMS |
| --- | ---: | ---: | ---: | ---: |
| Off | 331.77 µm | 331.77 µm | 73.69 µm | 73.69 µm |
| On | 149.20 µm | 331.77 µm | 30.57 µm | 73.69 µm |

```python
import numpy as np
from printsim.presets import load_preset_by_id
from printsim.sil.virtual_print_3d import run_live_klippy_virtual_print_3d

spec = load_preset_by_id("monolith_awd_servo_48v_300")
for enabled in (False, True):
    _, wire = run_live_klippy_virtual_print_3d(
        spec, layers=1, feed_mm_s=300, max_accel_mm_s2=50000,
        plant_mode="foc", enable_foc_host_table_ff=enabled,
    )
    lag = 1000 * np.hypot(wire.x_act_mm - wire.x_cmd_mm, wire.y_act_mm - wire.y_cmd_mm)
    print(enabled, lag.max(), wire.peak_tracking_lag_um,
          np.sqrt(np.mean(lag ** 2)), wire.rms_tracking_lag_um)
```

**Fix and test.** Build both results through the same metric calculation. Recompute every dependent array, summary and verdict from the final motion. Require `tracking_lag_um` to equal `1000 * hypot(x_act_mm - x_cmd_mm, y_act_mm - y_cmd_mm)` for both paths. Include feedforward state in the recorded settings.

## Medium priority

### 12. Live firmware comparison silently drops tool changes

**d586bd1** · [sil/firmware_adapter.py](../src/printsim/sil/firmware_adapter.py#L1239) · [trajectory tool indices](../src/printsim/sil/firmware_adapter.py#L1290)

I inserted `T1` between two extrusion moves on `voron_monolith_awd`. Both live runs reported success, 9,896 steps, 66 packets and 0.8006 s, with every tool index equal to zero. The adapter deletes tool-selection commands, then supplies an all-zero array to the multi-tool plant.

**Fix and test.** Keep redundant `T0` support on single-tool configurations. Reject unavailable tools or explicitly select a compatible emulation. A supported `T1` job must preserve the switch and its timing.

### 13. The firmware comparison parser loses dwell time and changes extrusion

[3D parser](../src/printsim/sil/firmware_adapter.py#L397) · [standard parser](../src/printsim/gcode/parser.py#L198)

Adding `G4 P5000` between `G1 X10 F600` and `G1 X20` left the emulated Klipper duration at **2.02022 s**. The 3D parser omits the dwell. Without M82 or M83, `G1 X10 E1 F600` followed by `G1 X20 E2` consumes 2 mm in the standard parser and 3 mm in the adapter. Explicit M82 and M83 agree across both parsers. This confounds an A/B test using the same source file.

**Fix and test.** Share modal coordinate, extrusion and dwell handling. Retain firmware-specific features as annotations. Compare elapsed time, final E and stop boundaries for an identical input corpus. Flag unsupported commands that affect timing or material.

### 14. Short non-extruding gaps turn into continuous beads

**d586bd1** · [Gap bridging](../src/printsim/sil/virtual_print_3d.py#L2320) · [nominal flow](../src/printsim/sil/virtual_print_3d.py#L2430)

I supplied a 5 kHz straight wire trace at 100 mm/s. E advanced at 4 mm/s except between 100 and 150 ms, leaving a deliberate 5 mm gap with no retraction. The entire interior became print motion with a nominal 9 mm³/s flow. The resulting mesh contained 78 vertices between X = 11 and 14 mm. The pressure-advance heuristic bridges any sufficiently short moving gap. Residual nozzle ooze may occur, but it does not establish a commanded bead. The latest change increased the gap thresholds from 40 to 120 ms and from 4.5 to 6 mm.

**Fix and test.** Preserve nominal travel boundaries from the original motion. Use pressure state to estimate actual ooze separately. Test a true gap and a pressure-relief interval at a continuous corner.

### 15. Studio Undo restores the result but leaves the new controls in place

[History creation](../web/src/App.tsx#L1539) · [Undo and baseline reset](../web/src/App.tsx#L2915) · [snapshot type](../web/src/types.ts#L4722)

In the built Studio on LDO Voron Trident Rev D (300), I moved from Center to Front-L and selected Undo after the solve. Sag changed from **27.6 to 8.8 to 27.6 µm**, but Front-L remained selected and X/Y still read **0, 0** instead of **150, 150 mm**. The next edit reads those stale controls. Mesh resolution and G-code are also absent from the snapshot.

**Fix and test.** Restore the committed request inputs, refs and result together, including for baseline reset. Assert that a subsequent unrelated edit resubmits the recovered position, mesh, filament and G-code.

### 16. Finite-jerk timing ignores the requested minimum cruise ratio

[gcode/simulator.py](../src/printsim/gcode/simulator.py#L919) · [trajectory timing](../src/printsim/gcode/trajectory.py#L133)

For `G90`, `M83`, `G1 X10 E1 F12000` on the bedslinger, raising `minimum_cruise_ratio` from 0 to 0.9 increased trapezoidal duration from 94.44 to 163.98 ms. With `max_jerk_mm_s3=20000000`, both evaluations returned **94.67 ms**. Only the trapezoidal branch receives the setting.

**Fix and test.** Respect the requested cruise fraction in the finite-jerk peak-speed solve, or reject the unsupported combination. Test cruise distance and total duration for a short move.

### 17. The optimizer can report a different score from the design it returns

[Search](../src/printsim/engine/optimizer.py#L327) · [final evaluation](../src/printsim/engine/optimizer.py#L396) · [Pareto scoring](../src/printsim/engine/pareto.py#L686)

A balanced one-iteration search with seed 42 on `voron_trident_300` returned **74.18** as the best objective and **74.26** when scoring the returned report. Search uses a 2×2 panel mesh with advanced analysis off, then recomputes the winner under different settings while keeping the coarse score. The decision is more consequential for Kalico. On `monolith_awd_servo_48v_300`, the Pareto evaluator reports **51,600 mm/s²**, while the advanced evaluator at the same mesh reports **74,098 mm/s²** including simulated compensation. Both acceleration values are model estimates.

**Fix and test.** Label screening estimates separately. Re-evaluate the baseline and shortlisted designs under the same final settings before publishing the winner and gain. Test that the returned score and delta can be reproduced from the returned design and the stated settings.

### 18. The Kalico export test still expects the old pressure-advance key

[Failing assertion](../tests/test_kalico_full_sim_wiring.py#L192) · [config generator](../src/printsim/sil/klippy_batch.py#L462) · [CI sharding](../.github/workflows/ci.yml#L53)

The test expects `pressure_advance_power_exponent: 0.7200`. The generator writes `power_law_exponent: 0.7200`, which matches the key read by the local Kalico parser in `klippy/kinematics/extruder.py` at line 235. This unconditional test also fails in isolation. Its current expectation would reward an incompatible export.

```sh
uv run --no-sync pytest tests/test_kalico_full_sim_wiring.py::test_export_kalico_planner_profiles_and_klippy_batch_full_cfg -q --tb=short
```

**Fix and test.** Update the expectation and check `linearization_velocity` in the same test. Where Kalico is available, have it parse a generated config and check the effective values.

## Lower priority

### 19. The wheel lacks the resources needed for the source checkout experience

[Wheel contents](../pyproject.toml#L62) · [preset discovery](../src/printsim/presets.py#L830) · [Studio mount](../src/printsim/api/server.py#L2777)

I built the wheel offline, unpacked it outside the repository and imported it using the existing environment’s dependencies. It contained 340 GLBs and 298 NPZ files, but no example YAML presets, `index.html` or shaper baseline. `load_presets()` returned 0 entries compared with 30 in the checkout. FastAPI returned 200 for `/api/catalog` with no presets and 404 for both `/api/presets/cartesian_bedslinger` and `/`.

**Fix and test.** The documented source-checkout workflow still works. If the wheel should offer the same experience, package the resources, resolve them through package-relative lookups and smoke-test the installed command outside the checkout. If the wheel is for SDK use only, document which commands require a checkout and explain missing resources when invoked.

## Repair sequence

1. **Protect exported data and print decisions.** Fix the sweep cache first, then add the empty-print, dimension-invariance and coordinate-reset tests. Address the stale export test independently so the suite can detect new regressions.
2. **Make comparisons reproducible.** Share one definition of the simulation request between Studio, the Pages bake and replay. Use the same typed hardware mapping and effective firmware settings in every interface. Build replay channels once, with explicit handling for unavailable observations.
3. **Validate the final state.** Calculate scores from the final motion, design or assembly. Compare edited and cached runs with fresh solves. Check that Undo restores every input that can affect the next solve. Follow with packaging and documentation checks.

## Original verification

I used the existing Python 3.11.15 environment with `uv run --no-sync`, eight pytest workers and single-threaded BLAS. The calibrated baselines and CAD waivers were left intact.

| Check | Observed result |
| --- | --- |
| Full pytest run at `d586bd1` with local sockets | 3,187 passed, one failed, five skipped, three expected failures and eight warnings in 382.51 seconds. Finding 18 was the only failure. |
| Studio | Style check, 55 of 55 tests, TypeScript and Vite passed. The production build warned about the main and Three.js chunks at 1,513 and 623 kB minified. |
| Studio interaction | Verified finding 15 in a local production build. The scene check passed with a maximum gap of 0.004 mm against a 0.5 mm tolerance. |
| CAD, presets and example physics | 3,187 checks passed across 493 targets. Zero failures, two waived, two skipped and no stale waivers. The waivers cover the Dragon HF nozzle and Dragon Ace Volcano mass. |
| Input shaping | Passed. Mean absolute percentage error (MAPE) on 84 matched axes improved from 8.01% to 7.03%. There were 71 new axes, seven changed targets and zero removals. |
| CoreXY subset | Passed. Paired MAPE improved from 6.61% to 6.38% on 78 matched axes. Overall MAPE was 6.50% across 156 axes. |
| Calibration coverage | Across 91 entries and 162 axes, frequency MAPE was 6.83%. All 50 controlled comparisons had the correct direction, with 4.02% ratio MAPE. Damping MAPE was 22.36% across 90 axes and has no regression gate. |
| Hotend flow | Passed with unchanged baseline metrics. Flow MAPE was 9.8% overall and 9.1% on 21 holdouts. Force curve MAPE was 12.8%. All nine sweep directions matched. |
| Wheel | Built successfully. The outside-checkout smoke test reproduced finding 19. |

**Interpreting the shaper result.** Frequency predictions improved on the baseline comparison. The [firmware-specific recommendation breakdown](../src/printsim/cli.py#L2795) shows an exact shaper-type match on 64 of 121 recorded recommendations (52.9%). A frequency match alone gives limited evidence for selecting a particular shaper. Report these two outcomes separately when comparing firmware.

**Test environment.** An earlier sandboxed run had 3,174 passes and 12 failures. Eleven failures involved local Klippy sockets. All eleven passed on the final full run. The [thermal PID test](../tests/test_sil_virtual_mcu.py#L674) timed out at 60 seconds with three workers and passed alone in 56.15 seconds. The export assertion in finding 18 reproduced independently. Retry counts are separate from the full run above.

**Coverage limits.** The five skips included Exudyn, the STM32 build prerequisites and three inapplicable Delta carriage cases. The three expected failures covered belt-tension sensitivity and two FLSUN V400 checks with about 27.1% X error against a ±20% band. The test client issued Starlette deprecation warnings. The verification used local dependencies and firmware, so CI on Linux and hardware-in-the-loop results remain unverified.

**Documentation.** The [README accuracy section](../README.md#L26) quotes 65 entries, 118 axes and 35 controlled comparisons. Its inventory lists 315 baked assets with 275 superelements. The current tree has 340 hardware manifests and 298 NPZs. The [MCP quickstart](../README.md#L106) says 25 tools while [the server](../src/printsim/mcp_server.py#L176) declares 33. Link each release’s figures to its revision or generate the current counts during the release checks.

### Commands

```sh
export PYTEST_XDIST_AUTO_NUM_WORKERS=8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --no-sync pytest -n auto -q --tb=short -ra
npm run build --prefix web
uv run --no-sync printsim check --physics
uv run --no-sync printsim shaper-benchmark --compare data/touchstones/shaper_baseline.json --max-regression-pp 0.3
uv run --no-sync printsim shaper-benchmark --arch corexy --compare data/touchstones/shaper_baseline_corexy.json --max-regression-pp 0.3
uv run --no-sync printsim flow-benchmark --compare data/touchstones/hotend_flow_baseline.json
uv build --wheel --offline --out-dir "$(mktemp -d)"
```

The Studio check used `uv run --no-sync printsim serve --reload --port 8531` in a temporary session, followed by `uv run --no-sync printsim studio-state --json` with the same session directory. The temporary server was stopped after verification.

## Repair verification

The changes build on `d586bd1` and preserve the concurrent CLI, MCP, live timing and motor-torque edits. The [regression tests](../tests/test_simulation_integrity.py), [live coupon checks](../tests/test_sil_virtual_print_3d.py) and [Studio tests](../web/scripts/spec-edits.test.mjs) cover the repairs. No benchmark baselines or CAD waivers changed.

| Findings | What changed and how to check it |
| --- | --- |
| 1 | Sweep exports rebuild the manifest using the current request. The cache stores numerical dependencies. Both orders of the G-code and spec inclusion flags passed. Re-export any older reports before sharing them. Existing files and cache rows were left in place. |
| 2–3, 14 | Dimensions come from deposited walls and holes. Absent optional features are unscored. A missing required feature fails. The original live travel job completed in Klippy and failed metrology with zero triangles, zero score and `missing_deposition`. The 5 mm gap stayed empty. The test also covers signed relief on a continuous corner. With no nominal path the wire importer conservatively preserves motor gaps. |
| 4, 13, 16 | Both parsers preserve the machine position across coordinate resets. The comparison planner preserves source lines, absolute E and dwell time. Tests cover physical travel beyond X = 220 mm, a five-second stop and finite-jerk cruise distance. |
| 5, 15 | The bake, cache and run manifest distinguish nozzle and gantry coordinates. Fresh dispatcher results matched all 30 baked presets on position, frequency and toolpath segments. The Trident now uses Y = 209 mm and 39.18 Hz. Studio restores pose, mesh, filament and G-code with a committed result or baseline. Undo restored Center, both 150 mm sliders and 27.6 µm sag after the 8.8 µm Front-L solve. The maximum scene gap was 0.004 mm. |
| 6 | The shared finite-element system compares physical assembly inputs before reuse. Mass, coordinate and constraint edits invalidate it. The updated modal result and stiffness matrix matched fresh assemblies. |
| 7–8 | API, CLI and MCP share a replay builder. Travel has zero deposited flow. Missing telemetry is identified in the archive and excluded from summaries and serialized comparisons. Altering the seed, manifest or clock fails verification. A 2,263-sample CLI archive verified with `replayed=false` and `exact_match=false`. An independent rerun is required to establish exact agreement. |
| 9–12 | The live adapters honor drive, heater, filament path, shaper and tool settings. The Monolith servo and stepper presets ran on their respective plants. Serval only keeps inverse filtering on an unshaped path when explicitly selected. A live Kalico run with shaping disabled reported `none` in both outputs. Unsupported Delta virtual MCU sessions and nonzero tool changes on the single-tool live adapter return explicit errors. Thermal-only MCU sessions accept `kinematics: none`. Feedforward metrics are recomputed from the corrected motion. |
| 17–18 | The optimizer scores the baseline and up to three shortlisted designs at the final resolution. Pareto values are marked as screening estimates that exclude firmware compensation. The Kalico test checks the actual power law and linearization keys. |
| 19 | The wheel carries examples, public benchmarks and the native frontend when built first. Both a direct wheel and a wheel built from a source distribution loaded 30 presets outside the checkout. [The CI smoke test](../scripts/check_installed_studio.py) exercises the installed API, Studio and a CLI replay using its default printer. |

### Live feedforward comparison

The concurrent 48 V test now uses reciprocal pressure advance, checks a 30 µm hole tolerance and compares final-layer contour error. The two-layer coupon was simulated on `monolith_awd_servo_48v_300`. The following values are in µm, shown with feedforward off → on.

| Acceleration | Peak tracking lag | Final-layer peak contour error | Absolute hole error | Corner overshoot |
| --- | ---: | ---: | ---: | ---: |
| 50,000 mm/s² | 337.99 → 44.80 | 73.54 → 18.07 | 5.11 → 23.04 | 74.13 → 71.41 |
| 80,000 mm/s² | 398.38 → 49.23 | 91.58 → 17.22 | 1.55 → 21.32 | 93.62 → 57.85 |

The corrected runs passed all 13 gates. Hole accuracy worsened at both accelerations, and the improvement in contour error exceeds the improvement in corner overshoot. The measurements do not support a 15 µm hole limit or a 70% reduction in corner overshoot for these conditions.

### Final checks

- **Python** — The eight-worker run of `uv run --no-sync pytest -n auto -q -p no:cacheprovider --durations=0 --tb=short -ra` completed in 404.25 s with 3,202 passed, five skipped, three expected failures and eight warnings. The skips and expected failures are listed under original verification. After correcting the Serval prefilter default, all 44 focused adapter, integration and integrity tests passed. The HTTP comparison honored disabled shaping and a five-second dwell on all five adapters, and rejected invalid shapers on each one.
- **Studio** — `npm run build --prefix web` passed style checks, 57 tests, TypeScript and Vite. Vite still reports large main and Three.js chunks. The interactive check used the same printer and steps as finding 15, plus `printsim studio-state --json`. The Pages data was regenerated with `uv run --no-sync python scripts/build_gh_pages_data.py` locally.
- **CAD and physics** — `printsim check --physics` passed 3,187 checks across 493 targets. Two checks were waived, two skipped and no waivers stale.
- **Accuracy** — The comparison commands above passed. Paired frequency MAPE improved from 8.01% to 7.03% overall and from 6.61% to 6.38% on CoreXY. All 50 controlled directions matched. The flow benchmark had zero metric changes. Frequency accuracy, damping and shaper selection remain separate measurements.
- **Packaging** — `uv build --offline` and `uv build --wheel --offline` succeeded. The isolated installation used the existing local Python dependencies. The wheel omits the Pages caches and private database.

**Changes during verification.** The full suite collected its tests before a concurrent dual-queue MCU test arrived and before the 48 V feedforward comparison changed. The revised print test passed both acceleration cases separately. In `tests/test_sil_virtual_mcu.py`, the new configuration now uses Kalico’s `leader` and `follower` options. Its status check verifies the configured field-weakening speeds. The test passed, reported `Stepper too far in past` on one repeat and passed two further isolated runs. This is still a timing risk. If it recurs, capture host and C-core timestamps around the first late step in `test_live_ccore_mode2_feedforward_dual_cq_and_field_weakening`. The test remains enabled.

The timing table was refreshed with `scripts/ci_shard.py --update` using the parallel run and the additional MCU test duration. All six shard tests passed. The codebase map was refreshed with `scripts/gen_codebase_map.py`.

The first repair run found that a thermal-only MCU was rejected and that a shared CPU took 26.19 ms on the 25 ms belt check. The thermal configuration now has an explicit no-motion path. The belt check passed alone. Parallel workers use the repository’s shared timing budgets for this test and the live PID wait. The standalone limits remain 25 ms and 60 seconds. The public site, Linux CI and physical hardware were outside this local verification.

### December 13 verification

The Studio build passed 64 tests. The installed wheel passed `scripts/check_installed_studio.py` outside the checkout. The physics contract check passed 3,187 checks with the existing two waivers and two skips. The measured shaper comparison passed at the 0.3 percentage point regression limit.

The live session safety tests, CI shard checks and workflow tests passed together (35 tests). Another 97 tests passed across the firmware API, simulation integrity, replay, export, adapter, Serval and WASM suites. Three real-time checks previously passed and then failed on repeated macOS runs. Reproduce with a compatible local Kalico checkout and `uv run pytest tests/test_sil_virtual_mcu.py -k 'dual_ouroboros_3mcu or control_mpc_power_law or ccore_mode2' -v --tb=short`. Investigate the X homing timeout, PID temperature drop below 3 °C and feed-forward underruns before drawing conclusions from those scenarios. The local PrintDB parity gate separately reported eight unpromoted records in the sibling checkout.

A follow-up reproduced the GitHub CLI help failure with `TERM=xterm-256color GITHUB_ACTIONS=true FORCE_COLOR=1`. The help test now reads the rendered option names. The five canonical slicer jobs check unchanged G-code when the optional Kalico postprocessor is absent and check feature transitions, extrusion conservation and applicable arc fitting when it is installed. The two targeted tests produced 11 passes with Kalico, and six passes plus five integration skips in a standalone environment.

### December 13 follow-up on upgrades, print inspection and test isolation

[Measured comparisons](MEASURED_UPGRADES.md), [budget search](UPGRADE_OPTIMIZER.md) and the [layer inspection tools](PRINT_DEFECTS.md) now run in Studio. The [Voron study](VORON_24_ACCURACY.md) found insufficient evidence for a global adjustment. The next measurement is a weighed head and documented belt preload on a fresh printer with a Y sweep at both the head and carriage.

`tests/conftest.py` orders live tests last and uses a shared or exclusive POSIX lock around each local xdist test. An initial run caught a source change during firmware replay while edits were in progress. Once those edits stopped, 104 focused tests passed including that replay. The final uninterrupted `uv run --no-sync pytest -n auto -q --tb=short -p no:cacheprovider --durations=0` finished in 16m 34s with 3,822 passes, five skips, three expected failures and zero failures. All 15 live firmware cases passed. The local full-run times include different background loads, so comparing wall times cannot isolate the effect of the scheduling change.

The PrintDB test now checks community provenance for required mappings and every populated catalog ID. It also checks that a private dependency fails, while permitting unrelated local records. No private files were published. `printsim check --physics` passed 3,187 checks with two waivers and two skips. The strict shaper comparison passed with 7.44% frequency error. `npm run build --prefix web` passed 78 tests, style and TypeScript. Checked the Print and Compare views at 1440 and 375 CSS pixels, applied the combined upgrade in an isolated browser session, and verified `printsim studio-state --json` reported a passing scene.

### December 13 print preview verification

The [Print view](PRINT_DEFECTS.md) now starts at configured limits. `src/printsim/gcode/print_modes.py` applies the selected profile before lookahead. The original design comparison still scores the Recommended cube or the Configured file. On the LDO Trident Rev D with PLA, 959 corners exceeded 100 µm on the Configured cube and 59 on Recommended. Changing the tolerance to 200 µm reported zero in both cases. These are simulated local offsets.

`uv run --no-sync pytest -n auto -q --tb=short -p no:cacheprovider` passed 3,829 tests with five skips and three expected failures. All seven tests in `tests/test_print_preview.py` also passed separately. `npm run build --prefix web` passed 85 tests, style and TypeScript. The browser check covered 1440 and 375 CSS pixels. After switching between all three modes on a four-wall G-code file, Configured restored its original 900 mm/s², 100 mm/s and 19.24 mm³/s with unchanged source text. `printsim studio-state --json` reported a passing scene. The physics check passed 3,187 checks with two waivers and two skips. The strict shaper comparison passed across 173 paired axes.

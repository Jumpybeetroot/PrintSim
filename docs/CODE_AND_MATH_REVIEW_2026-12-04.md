# PrintSim code and math review — agent handoff

Reviewed `30cb418` on 2026-12-04. The review reproduced twelve defects. Five affect which designs or motion commands PrintSim presents as feasible. The review also recorded two failing tests from a single software-in-the-loop (SIL) scenario. The original reproductions and verification baseline follow below. See [repair verification](#repair-verification) for the corrected behavior.

## Assignment

Reproduce the findings against your checkout, beginning with P1. For each fix, add a regression test that exercises the reported behavior and use the numerical checks below where applicable. Follow the repository’s [engineering and verification rules](../AGENTS.md). File paths are relative to the repository root and line numbers refer to the reviewed revision.

The reproductions use two shipped specifications. Load them with `PrinterSpec.from_yaml(...)`: [bedslinger](../examples/cartesian_bedslinger.yaml) and [Renocart](../examples/box_cartesian_renocart.yaml). Apply each case to a fresh spec. For drivetrain checks, apply overrides before calling `build_assembly(spec)`.

## P1 — design recommendations and motion limits

### 1. The Pareto optimizer recommends colliding designs

**Where.** `src/printsim/engine/pareto.py:735–736`, `_extract_pareto_front`. An empty feasible pool falls back to every candidate. Final points omit the constraint flags.

**Reproduce.** Set the bedslinger’s `kinematics.build_volume_mm` to `(560, 560, 560)`. Run `evaluate_pareto_batch(spec, [[0] * 12])`, then pass the result to `finalize_pareto_from_evaluations(spec, records)`. Both the baseline and the candidate fail the collision constraint. The returned frontier labels them “Best Budget” and “Fastest Safe Accel.”

**Acceptance.** An all-infeasible search yields no feasible recommendations. If the interface offers rejected alternatives, retain their failed constraints and identify them as infeasible. A mixed pool should still rank its feasible candidates.

### 2. Linear-servo stiffness is 1,000 times too high

**Where.** `src/printsim/kinematics/solvers.py:771`, linear-axis branch of `_compute_drive_stiffness_details_n_per_m`.

**Reproduce.** Set Renocart’s `gantry.y_drive_kind` to `linear_motor` and inspect `compute_drive_stiffness_details_n_per_m(assembly, "Y")`. Two movers rated at 1,500 N/mm each give `k_motor_axis_n_m = 3,000,000,000`. The correct value is **3,000,000 N/m**. Including the bracket in series gives **2.79 MN/m** for this example, while the solver returns **38.74 MN/m**.

**Acceptance.** Convert N/mm to N/m with a factor of 1,000. Check the absolute motor stiffness with one and two movers, and check `k_drive = 1 / (1/k_motor + 1/k_bracket)`. The existing test in `tests/test_box_cartesian.py` compares the linear and belted drives without checking the conversion.

### 3. The bedslinger Y acceleration limit ignores its motor

**Where.** `src/printsim/kinematics/solvers.py:1463–1488`, bedslinger branch of `analyze_kinematics`. The Y calculation uses the primary motor’s available torque, rotor inertia, and pulley radius.

**Reproduce.** Give the bedslinger an explicit `kinematics.y_stepper` copied from `xy_stepper`. Reduce only its `holding_torque_nm` from 0.42 to 0.042. Both runs report **14,148 mm/s²** for `motor_max_accel_y_mm_s2` and **3.22×** for the machine torque margin.

**Acceptance.** Calculate each axis with its effective motor and belt. A weaker Y motor should lower Y acceleration and can become the limiting axis. The X acceleration should be identical in this comparison. Cover the shared-motor-specification fallback as well.

### 4. Linear drives get a rotary stepper’s speed ceiling

**Where.** `src/printsim/kinematics/solvers.py:1547`, call to `_compute_motor_max_velocity_mm_s` in `analyze_kinematics`.

**Reproduce.** Set both Renocart drive kinds to `linear_motor`. Set `gantry.linear_motor.max_velocity_mm_s` first to 250, then to 5,800. Both runs report **2,524 mm/s** for `motor_max_velocity_mm_s`. The first exceeds the installed movers’ rating by a factor of ten.

**Acceptance.** Derive the ceiling from each axis’s installed drive. Check both the fully linear configuration and a hybrid with one rotary axis. The machine ceiling must respect the limiting axis.

### 5. Mixed XYZ moves can exceed both Z limits

**Where.** `src/printsim/gcode/trajectory.py:54–59`, `plan_moves`. Z limits apply only when the absolute Z direction cosine exceeds 0.9.

**Reproduce.** Plan `G1 X100 Z100 F6000` using the bedslinger’s kinematics. Project the planned speed and acceleration onto Z. The results are **70.71 mm/s** and **3,181.98 mm/s²** against configured limits of **15 mm/s** and **150 mm/s²**.

**Acceptance.** For a unit path direction with nonzero Z component, bound scalar speed by `v_z_max / abs(dir_z)` and acceleration by `a_z_max / abs(dir_z)`, alongside the other applicable limits. Test pure XY, pure Z, and a diagonal.

## P2 — structural, thermal, and toolpath results

### 6. Beam stress recovery drops the distributed gravity load

**Where.** `src/printsim/fea/beam3d.py:775`, `element_internal_forces`. Assembly adds the consistent gravity load vector. Recovery computes only `K_local @ u_local`.

**Reproduce.** Use the fixture in `tests/test_fea.py` to build a single horizontal 0.5 m cantilever. Solve for displacement under its own weight and recover the root bending moment. The code returns **0.822 N·m**. For uniform weight per length `w`, equilibrium gives `w L² / 2`, or **0.986 N·m**.

**Acceptance.** Account for the element’s equivalent nodal load in force recovery for cases containing gravity. Check the root moment and zero free-end moment. Keep a pure tip-load case to verify the load-case distinction.

### 7. Segment-average flow hides peak underextrusion

**Where.** `src/printsim/gcode/simulator.py:377`, `simulate_gcode`. Segment volume divided by elapsed time feeds both the reported peak and the overload check.

**Reproduce.** Run the bedslinger virtual print with the following two lines.

```gcode
M204 S1000
G1 X10 E1 F12000
```

The triangular move takes 0.2 s and reaches 100 mm/s. With 1.75 mm filament, the segment average is **12.03 mm³/s** and the instantaneous peak is **24.05 mm³/s**. The example hotend’s modeled limit is **16.79 mm³/s**. The report gives 12.03 as the peak and counts zero underextrusion segments.

**Acceptance.** For proportional extrusion along a linear move, derive peak flow from `extruded_volume / path_length × peak_path_speed`. The peak metric and overload check should detect this crossing. Preserve any separately defined segment-average metric.

### 8. A hotend that cannot reach its target reports sustainable flow

**Where.** `src/printsim/thermal/hotend.py:861` and `:901`, `simulate_hotend_thermal`. The transient uses a 300 s default time and the melt-power calculation floors available power at 1 W.

**Reproduce.** Set the bedslinger hotend’s `heater_power_w` to 6 and evaluate PLA at 215 °C. Modeled steady heat loss at target is **10.10 W**. The heat-up trace peaks at **98.2 °C** during the simulated interval, yet the report gives **300 s** to target and **1.94 mm³/s** sustainable flow.

**Acceptance.** Report zero sustainable flow and an unreachable target when steady losses exceed available power. Distinguish this case from a heater that can eventually reach target but takes longer than the transient window. Carry the status through serialization and consumers of the heat-up time.

### 9. Bed-only heating can drive the chamber above the bed setpoint

**Where.** `src/printsim/thermal/chamber.py:332–352`, `simulate_chamber_and_cpap`. The bed term uses its temperature difference from the room. It continues supplying heat until chamber air is 15 °C above the bed.

**Reproduce.** On the bedslinger, enable `frame.enclosed_panels` and `frame.top_panel`, set `frame.chamber_insulation_mm = 50`, and set both `frame.chamber_heater_id` and `toolhead.cpap_blower_id` to `none`. Set `bed.size_mm = (330, 330)` and `bed.target_temp_c = 70`. At the default 22 °C room temperature the solver predicts a **73.72 °C** chamber.

**Acceptance.** Use the instantaneous bed-to-air temperature difference for bed heat transfer. Heat input from the bed must vanish when the temperatures are equal. With the bed as the sole source and a cooler room, chamber equilibrium must stay at or below the bed temperature.

### 10. A slow segment overruns the trajectory time cap

**Where.** `src/printsim/gcode/trajectory.py:174–181`, `sample_trajectory`. The stop check runs after adding the entire segment.

**Reproduce.** Call `gcode_trajectory("G1 X100 F600", kin, max_duration_s=1.5, dt_s=0.001, settle_s=0)` using the bedslinger kinematics. The trajectory runs for **10.003 s** and ends at **100 mm**.

**Acceptance.** End the motion window at 1.5 s and sample the correct position on the active segment, approximately 15 mm in this case. Keep any requested settling interval separate. This bounds the motion sent on to the belt simulation.

### 11. Single-axis homing resets the other coordinates

**Where.** `src/printsim/gcode/parser.py:68–69`, `parse_gcode`.

**Reproduce.** Parse `G1 X30 Y40 Z20`, `G28 X`, and `G1 X10` as three lines. The last move starts at `(0, 0, 0)`. Under this parser’s zero-home convention its start should be **(0, 40, 20) mm**.

**Acceptance.** Recognize bare axis letters as homing selectors and preserve the unselected coordinates. Cover a single axis, a pair of axes, and bare `G28` for all axes.

## P3 — Studio change tracking

### 12. Unchanged custom geometry appears in the modified-fields list

**Where.** `web/src/utils/specDiff.ts:206–217`, `valuesEqual`. Array recursion reaches object elements whose equality depends on reference identity.

**Reproduce.** Create a baseline with `frame.custom_nodes = [{id: "n1", position_mm: [10, 10, 10]}]`. Compare a deep clone with the baseline via `diffPrinterSpecs`. The UI reports a “Custom Nodes” change with “Custom” on both sides. Revert `frame.custom_nodes` with `revertSpecField` and compare again. The change persists.

**Acceptance.** A structurally identical clone yields zero differences. Editing one coordinate produces a difference, and reverting the field clears it.

## Verification baseline

| Check at the reviewed revision | Recorded result |
| --- | --- |
| `uv run pytest -n auto -q --tb=short` with four workers | 2,587 passed, 2 failed, 5 skipped, 3 expected failures |
| `uv run printsim check --physics` | 2,831 passed, 0 failed, 2 waived, 2 skipped across 451 targets |
| `npm run build --prefix web` | Passed |

Both pytest failures came from the same planted-fault bench using the local sibling Kalico checkout. The bench estimated **2.78 N** for **2.00 N** of injected friction, outside the ±0.55 N tolerance. It also measured an absolute AWD current difference of **59.5 mA**, below the **60 mA** minimum. The cogging check passed. The acceptance checks are in `src/printsim/sil/runner.py:491–494`. The evidence establishes a recovery mismatch but does not identify whether the plant, estimator, or their integration caused it.

To reproduce those two failures together:

```sh
uv run pytest -q --tb=short \
  tests/test_sil.py::test_sil_full_virtual_bench_passes_all_six_scenarios \
  tests/test_sil_2d.py::test_sil_html_report_generation
```

For the engineering fixes, run the focused regressions first, then the three baseline checks above. For physics, FEA, or catalog changes, also run the repository’s shaper accuracy gate:

```sh
uv run printsim shaper-benchmark --compare data/touchstones/shaper_baseline.json --max-regression-pp 0.3
```

## Repair verification

| Reviewed area | Verified behavior |
| --- | --- |
| Design feasibility | Pareto searches exclude collisions, slipping belts, zero acceleration, zero sustainable motion and zero flow. The baseline and saved worker results carry the same rejection reasons. A mixed-pool test gives the rejected design better values for all three objectives. |
| Independent drives | The installed X and Y drives determine acceleration, speed, drag and winding warnings. Linear mover mass enters the assembly and moving load. A 1 N Y belt prevents a recommendation. A linear mover with insufficient continuous force can accelerate briefly while its sustainable speed is zero. |
| Beam recovery | The gravity-loaded cantilever recovers the root moment `wL²/2` and zero free-end moment. The simply supported beam recovers zero end moments and the midspan maximum `wL²/8`. A pure tip load recovers `PL`. |
| Thermal | At 6 W, the example hotend reports an unreachable target, zero sustainable flow and no pressure-advance setting. The chamber retains its original 11 W/(m²·K) bed coefficient and uses the instantaneous bed-to-air temperature difference. The enclosed 330 mm bed example settles at 50.26 °C with its bed at 70 °C and room at 22 °C. |
| G-code and belt response | Diagonal moves respect projected Z limits. Segment flow retains its mean, while peak flow and overload checks use the fastest point including braking moves. Packed homing selectors preserve unselected axes. When a time cap ends during a move, tracking error remains available and post-move ringing is unavailable. |
| Studio | Guided and manual toolhead selection apply the catalog's extruder, collision envelope and cooling hardware. The Microwaved presets select a WS7040 24 V blower for the 15 mm inlet. Studio identifies the limiting drive, explains rejected Pareto searches, and clears custom-node changes after a revert. |
| Kalico telemetry | On the simulated 120 mm moves, the production logger matched all 65 polls and 130 motor samples at 50 Hz. Reading queued endpoints yielded zero cruise-speed samples. Independently, the offline analyzer using synchronized motion at 862 Hz recovered 2.19 N of the planted 2.00 N and identified the expected direction of motor-current imbalance. The bench exercises simulated hardware. |

Physics regressions are in [the review reproductions](../tests/test_review_regressions_2026_12_04.py), [independent-axis tests](../tests/test_cartesian_axis_drive_limits.py), [chamber tests](../tests/test_chamber_cpap_thermal.py) and [belt-drive integration tests](../tests/test_belt_drive_sim.py).

The [Studio edit tests](../web/scripts/spec-edits.test.mjs) run as part of `npm run build --prefix web`. The [Kalico tests](../tests/test_sil.py) load the collector and analyzer from the local sibling Kalico checkout.

### Manufacturing BOM and budget ranking

The original fully linear Renocart BOM listed four XY rotary steppers for $56 and 3.42 m of belt. It now lists one X and two Y mover–stator pairs, with zero XY belt. Their quantities and masses remain available when the price is unknown. The CLI, CSV, Markdown, and JSON expose the subtotal of priced items. Setting a test quote of $150 per pair adds exactly $450 to that subtotal.

The local TL-7230 reference supplies no motor price. The user chose to leave its default price unknown. Supply a quote in `gantry.linear_motor.unit_cost_usd` to include that build in cost-based rankings. The efficiency score reports packaging and mass when the cost component is unavailable. [Manufacturing BOM](../src/printsim/geometry/bom.py) · [Agent-facing pricing contract](AI_AGENT_INTEGRATION.md)

For the fully linear Renocart, priced parts total $1,479.55. With the illustrative $150 per pair, the total becomes $1,929.55 and both budget searches can rank the build. A supplied zero is a known price. The browser data build and the simulation report agree on the known subtotal, grand total and unpriced items for all 24 shipped presets.

### Final checks

| Check | Result |
| --- | --- |
| Full parallel pytest suite | 2,647 passed, 5 skipped, 3 expected failures in 289.47 s on four workers. Four workers reported the same Starlette test-client deprecation warning. |
| `printsim check --physics` | 2,831 passed across 451 targets, with 2 existing waivers, 2 skips and zero failures. |
| Shaper accuracy | Mean absolute percentage error was 8.41% across 91 axes and 7.15% across the 85 CoreXY axes. The increases of 0.02 and 0.03 percentage points were within the 0.3-point limit. |
| Monolith M0 belt routing | Zero errors and zero warnings. The six-panel belt routing image was inspected. |
| Kalico software-in-the-loop bench | All 13 simulated scenarios passed. The production logger and the offline force analyzer were checked separately. |
| Studio | The production build passed its style, preset regression and TypeScript checks. The live Studio passed the carriage bolt face check available in the deformed view. |

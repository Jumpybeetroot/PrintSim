# Controller research with two compiled Kalico boards

Use this offline workflow to find firmware changes worth investigating. Each job runs the paired Klippy batch host, replays its STEP packets through two native Kalico simulator processes and closes feedback through four modeled motors on a shared CoreXY machine. A screen never edits firmware or deploys a controller. Start with the [paired setup](KLIPPER_KALICO_SIL_AGENT_GUIDE.md#paired-kalico-firmware-lab) and a sibling Kalico checkout. Run these examples from PrintSim.

## First comparison

```sh
uv run printsim firmware-research --kalico ../kalico --trials 2 --stress 0 \
  --fixture thin_wall --jobs 2 --out reports/smoke
uv run printsim firmware-research --kalico ../kalico --trials 14 --stress 3 \
  --jobs 4 --verify-repeat --out reports/screen
```

Open `dashboard.html` in the output directory. Choose a row in the ranking, inspect its matched reference, rotate the schematic and scrub through the motion. Select a print job for bead layers and a fault case for the affected motor. `summary.json` contains the same decisions and a decimated preview. `experiments.sqlite3` stores each full 1 ms trace, print segments, controller settings, board telemetry, input hashes and metrology details. The 8 kHz observer retains its digest and peak neighborhood. A full 25 kHz switching waveform is outside this model.

Copy the full replay ID from the report to export one recording without repeating the simulation.

```sh
uv run printsim firmware-replay --database reports/screen/experiments.sqlite3 \
  --run "$replay_id" --html reports/trace.html --save-json reports/trace.json
```

After changing the firmware, use a new output directory and compare the same reference workload. A change in machine, source job, conditions, trial count, budgets, sampling window, seed or fitted input requires a fresh baseline. The source code and firmware build may change.

```sh
uv run printsim firmware-research --kalico ../kalico --trials 14 --stress 3 \
  --jobs 4 --out reports/recheck --baseline reports/screen/summary.json \
  --database reports/screen/experiments.sqlite3
```

A passing reference returns 0. A failed reference or a baseline regression returns 1. Add `--require-improvement` to return 1 when the challenger is rejected too. Invalid inputs and incomplete experiments return 2. Never reuse a stale report from an earlier attempt after an error. Inspect `passed`, `accepted` and `reasons` separately. A reference can pass even when every trial regresses.

## Contour-constrained preview

This experiment asks how much tracking improvement survives when the predictor also aims for sharp tips. It compares stock Kalico (`t00`), the previous preview (`t01`) and the new `contour_drag` preset (`t02`). All three replay the same captured XY steps, including fault cases. The predictor runs only in PrintSim. No live command, motion planner or firmware default changes.

Run the following from Kalico with PrintSim beside it.

```sh
sim=../printsim/.venv/bin/printsim
py=../printsim/.venv/bin/python
out=reports/contour
"$sim" firmware-research --kalico . --out "$out" --jobs 6 \
  --contour-study --pressure-extrusion --drag-timings --payload-sweep \
  --accel-paths --drag-paths --transition-paths --holdouts --challenges \
  --stress 3 --robustness 1
"$sim" firmware-diagnose --summary "$out/summary.json" --out "$out"
"$py" test/verify_printsim_drag.py "$out/summary.json" --commands
"$py" test/printsim_motion_report.py "$out/summary.json" --peaks --out "$out/index.html"
```

The study fixes the three designs. Omit `--motion-study`, `--challenger` and `--trials`. For a two-design comparison on the standard paths alone use `--challenger contour_drag`. Training selects one challenger before validation and faults. The original per-case budgets apply. A passing stock replay or a better mean score alone cannot qualify the preset.

The two predictors share a drag estimator, delayed feedback, belt constraints and extrusion policy. At a reversal the missing distance to the tip can lie entirely along the travel direction. Preview normally discards this component. Contour inspects the nominal path 5 ms to either side of each knot and retains up to 18% of that signed distance as the turn tightens. It also changes the normal share from 25% to 30% and extends the untouched startup interval from 10 to 19 ms per belt. This constraint applies to the target. Pressure-aware extrusion still applies only to the challengers. Compare the same E column for a motion-only comparison.

The extra validation prints live in `test/fixtures/firmware_lab/`. The oblique hairpins in `contour_needles.gcode` change axis and return length. The three faceted arcs in `contour_crescents.gcode` alternate radius and direction. These are offline inputs. Keep them separate from the training shuttle in PrintSim's `tests/test_firmware_tracking.py`.

Use **Peak contour** to see how far each run strays from, or falls short of, the nominal path. Select a cell to inspect each design’s worst point at a common spatial scale. The orange line joins the query point to the nearest location on the opposite path within ±15 ms. The 8 kHz traces show ±4 ms around the peak, so the other endpoint can fall outside the plotted time interval. The center and peak time can change across designs. The report checks replay checksums, trace identity, query time, direction and gap against the recorded score. Omit `--peaks` when only the summaries are available.

For the independent repeat, replace the study options after `--jobs 6` with `--contour-study --pressure-extrusion --stress 0 --seed 18203 --robustness 6 --verify-repeat --gcode test/fixtures/firmware_lab/asymmetric_ribs.gcode`. Use a separate output folder and give the same `--gcode` to the diagnostics and command audit. Each seed pairs fixed and switching loads for the same sensor and transport draw. The six draws span 1–6 ms feedback delay.

### Contour study results, 11 December 2026

**Keep stock.** Training chose contour for all three comparisons. In the main 1,362-replay run it exceeded two training limits and 11 validation limits. All 844 shared stock and preview recordings from the earlier six-design study matched exactly, including trace digests, machine identities, metrics, observer data and extrusion comparisons. The last two print jobs were new. All 32 of their validation cases cleared every limit with contour.

| Design | Mean tracking RMS (µm) | Mean peak contour (µm) | Mean contour RMS (µm) | Cases exceeding either contour limit | Cases exceeding any limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 24.443 | 62.064 | 10.689 | 0 / 416 | 0 / 416 |
| Preview | 23.036 | 60.229 | 9.695 | 124 / 416 | 126 / 416 |
| Contour | 23.221 | 54.321 | 8.931 | 6 / 416 | 11 / 416 |

Contour lowered tracking RMS against stock in 413 of 416 comparisons. Mean tracking error fell 5.00% and mean peak contour error fell 12.48%. Peak current matched stock in every case. Of the 124 preview contour regressions, 119 cleared both contour limits. One additional midpoint falling-load restart exceeded stock by 0.111 µm. The worst peak regression fell from 16.700 µm on a reversal to 0.740 µm on an arc. On the original 384 conditions alone, contour exceeded 11 individual limits compared with preview’s 142.

Three peak failures were departures on the restart path around 291.6–291.8 ms. The arc missed its nominal location at 114.75 ms. Two mixed-print cases increased contour RMS. The other five misses were tracking RMS on the bowtie and stair paths (up to 0.0271 µm) and print cost on two drag lanes (up to 0.105 percentage points). Both drag-lane losses persist when comparing identical pressure schedules. Training missed thin-wall print cost under stress and contour RMS on a late rising load. Next, isolate lateral departure after a stop and missed curvature under falling drag on new training paths. Reserve fresh prints for validation.

The independent 369-replay repeat with seed 18203 reproduced its captures and replays. All 91 validation cases cleared every limit for contour. Training still exceeded the thin-wall print cost by 0.0251 percentage points on the sixth switching draw. The 45-replay CI comparison with the curve fixture cleared its simulation gates. Across these three archives the command audit reproduced 1,156,750 submitted velocity words from 747,200 observer ticks. It checked 500 adaptive and 250 stock switch pairs. These results describe this simulated plant only.

## Motion preview and pressure timing

Compare six fixed designs with the same Kalico captures, planner, simulated loads and fault scenarios. Run from the sibling Kalico checkout with both environments installed. This is a development experiment. It creates no live firmware commands or printer configuration.

```sh
sim=../printsim/.venv/bin/printsim
py=../printsim/.venv/bin/python
out=reports/motion
"$sim" firmware-research --kalico . --out "$out" --jobs 6 \
  --motion-study --pressure-extrusion --drag-timings --payload-sweep \
  --accel-paths --drag-paths --transition-paths --holdouts --challenges \
  --stress 3 --robustness 1
"$sim" firmware-diagnose --summary "$out/summary.json" --out "$out"
"$py" test/verify_printsim_drag.py "$out/summary.json" --commands
```

| Trial | Controller | Change from preceding experiment |
| --- | --- | --- |
| t00 | `stock` | Kalico reference with nominal extrusion |
| t01 | `transition_drag` | Earlier tracking predictor with rapid return to neutral |
| t02 | `variable_drag` | Scale the return rate by force disagreement and dispersion |
| t03 | `planned_drag` | Reduce the rate near a turn, speed change or stop |
| t04 | `preview_drag` | Start again from t01 and replace the predictor and tracking gains |
| t05 | `combined_drag` | Use the t03 return rule with the t04 predictor |

Training freezes one challenger before validation. All designs still run every validation and fault job. Use `validation` for the frozen choice and `validations` for the five diagnostic comparisons. Comparing the other arms after seeing holdouts does not qualify a new winner. The original zero regression budgets remain in force.

The XY preview uses four substeps per sync tick and solves jointly for both belt velocities. It approximates the step command by continuous shaped coordinates. The variable rule can accelerate withdrawal only after all existing contradiction, payload and impulse checks. It subtracts a dispersion allowance from the recent signed force disagreement, then smoothly increases the return limit from 0.01 to 0.04 per ms between 30% and 50% of nominal force. A veto leaves the normal observer in control. The planned variant reads up to 40 ms of nominal XY starting 10 ms beyond the delayed observation's delivery time. Neither variant can use the injected change time or end load.

PrintSim scores nominal E, shaped E and pressure-aware E on each recorded XY trace. Stock uses nominal E. All five alternatives use pressure-aware E. Compare the columns within one row to isolate the extrusion effect, or compare the same column across controllers. The pressure model uses completed speed intervals, estimated compression and configured pressure advance. It can shift at most 8% of a depositing move's filament within that move. The extrusion score is a modeled cost. Motion and material remain coupled in one direction only.

Use `--motion-study` without `--challenger` or `--trials`. The optional `--pressure-extrusion` flag implies `--sync-extrusion`. With both off the usual nominal schedule applies to every design. See [the predictor and pressure equations](firmware_control.md#joint-belt-preview).

### Independent replay checks

Generate a compact heat map with `"$py" test/printsim_motion_report.py "$out/summary.json" --out "$out/index.html"`. Pass multiple summary paths to switch archives in the same report. The default audit regenerates each observer from archived 1 ms sensor frames, checks metadata and compares load changes with matched constant loads before the delayed response. With `--commands` it also regenerates the Klippy plan and table banks from original inputs, checks capture and setup identities and independently hashes submitted velocity words. It accounts for both boards, startup qualification, queue horizon, gaps, disabled feedforward and early shutdown. A match establishes the simulated submission stream. Delivery and application are separate measurements. Check the full board and timing diagnostics for them.

For a separate disturbance study use the reserved rib path. The six draws cover every feedback delay from 1 to 6 ms per stage. The fixed and switching members of each draw share one sensor calibration, current noise, mechanical tolerances and transport. Count both when checking individual limits and group them as one draw for uncertainty estimates. These are synthetic sensitivity ranges.

```sh
part=test/fixtures/firmware_lab/asymmetric_ribs.gcode
out=reports/motion-ribs
"$sim" firmware-research --kalico . --motion-study --pressure-extrusion \
  --robustness 6 --seed 92507 --stress 0 --jobs 4 --gcode "$part" --out "$out"
"$sim" firmware-diagnose --summary "$out/summary.json" --gcode "$part" --out "$out"
"$py" test/verify_printsim_drag.py "$out/summary.json" --commands --gcode "$part"
```

For a four-window pressure continuity check use `layered.gcode` from the same directory with `--all-windows --window-seconds 0.75 --verify-repeat`, omit robustness and use the default seed. Give the diagnostics and command audit the same source file. The material model carries pressure, heat and stored volume across windows while each window starts a new motion replay.

### Motion study results, 11 December 2026

**Keep stock.** The main comparison ran 2,532 replays on the Dual Ouroboros model with seed 4671. Each design saw 24 validation jobs under 16 conditions. Training selected variable withdrawal, which missed nine training limits and 69 validation limits. All 36 deliberately disturbed runs met their expected fault outcomes.

| Design | Mean tracking RMS (µm) | Mean peak contour (µm) | Runs over budget out of 384 | Individual limits missed |
| --- | ---: | ---: | ---: | ---: |
| Stock | 24.737 | 60.997 | 0 | 0 |
| Rapid withdrawal | 23.955 | 50.367 | 62 | 63 |
| Variable withdrawal | 23.960 | 50.392 | 68 | 69 |
| Planned withdrawal | 23.965 | 50.403 | 69 | 70 |
| Preview | 23.413 | 58.837 | 106 | 142 |
| Combined | 23.420 | 58.859 | 105 | 142 |

Preview lowered tracking RMS in all 384 comparisons. Its 142 misses comprised 101 peak contour, 39 contour RMS and two print costs. The worst peak contour increase was 16.70 µm on the early rising reversal. All 740 overlapping stock and rapid-withdrawal motion traces reproduced exactly, including the earlier nominal and shaped extrusion columns wherever present. On the 336 previously tested conditions, preview with pressure timing cleared 60 of the 61 misses shared by the two previous observers. The falling midpoint arc pair still missed peak contour. Against the previous rapid-withdrawal and shaped-E comparison it introduced 124 new misses. The 48 randomized conditions are separate.

Across 144 full-range transitions, rapid, variable, planned, preview and combined were stable immediately before the change and regained stability in motion on 117, 115, 113, 118 and 112 runs respectively. On the 112 common successes their median settling times were 56, 64, 67, 56 and 68 ms. No alternative triggered rapid withdrawal on a fixed load. In 120 separate partial-load replays, variable withdrawal reduced rapid returns from eight to two per 16 changes. Median settling rose from 43 to 52.5 ms. The motion gate alone produced no further gain there.

Pressure timing reduced the modeled print cost against shaped E on 144 of 160 validation traces per design. On rapid withdrawal the mean reduction was 0.0674 percentage points. All 16 increases came from the switchback print. Peak flow rose on 112 traces by up to 0.01834 mm³/s with no increase in excess volume. On the separate 96-replay layered repeat, continuous material cost went from 43.114% for stock to 42.568% for rapid withdrawal with pressure timing. This narrower comparison cleared its simulation criteria.

The 582-replay disturbance study used seed 92507. All six designs cleared all 13 conditions on the reserved rib path. Combined still missed 36 contour limits across the wider 65 validation pairs. A 30-replay training comparison held either the gains or the solver fixed. The previous rapid-withdrawal mean peak contour of 57.31 µm rose to 58.41 µm changing only the solver, 63.66 µm changing only gains and 65.15 µm with both. Next, isolate normal and tangential gains on training reversals and constrain contour error before ranking RMS. Use fresh paths for any new claim.

Across the four six-design archives including the 162-replay CI comparison, the independent command audit reproduced 2,527,720 submitted velocity words and 1,674,960 observer ticks. All 1,155 observed switch pairs and 231 stock switch pairs passed the timing check. These checks cover the simulated host, boards and plant. No printer was tested.

## Rapid withdrawal after a load change

Use `transition_drag` to test withdrawing a stale correction faster. See the [withdrawal rule](firmware_control.md#withdrawal-rule). The controller only sees the same delayed encoder and current stream as `accel_drag`. Kalico estimates the rail force and PrintSim applies the scale to unsent velocity knots. All other planning, startup, current and queue limits remain active. No host module is registered on a real printer.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for model in tracking accel_drag transition_drag; do
  dest="reports/transition-drag-2026-12-11/$model"
  uv run printsim firmware-research --kalico ../kalico --challenger "$model" \
    --drag-timings --transition-paths --challenges --holdouts --drag-paths \
    --accel-paths --payload-sweep --sync-extrusion --stress 3 --jobs 4 \
    --verify-repeat --out "$dest"
  uv run printsim firmware-diagnose --summary "$dest/summary.json" --out "$dest"
  if [ "$model" != tracking ]; then
    uv run python ../kalico/test/verify_printsim_drag.py "$dest/summary.json"
  fi
done
```

* `--drag-timings` includes constant 70% and 130% drag controls plus both directions at 30%, 50% and 70% of the reference job's nominal duration. The common clock includes any leading wait. The midpoint retains its existing name. The added cases end in `_30` and `_70`. The original `--drag-steps` runs the midpoint only. Each timing has a separate limit. Risk and bootstrap calculations group the three timings within each direction to avoid treating them as three independent machines.
* `--transition-paths` adds the two validation prints `transition_weave.gcode` and `transition_orbit.gcode`. Both were checked on stock before testing either observer. Each campaign runs two controllers on two training and 24 validation jobs under 14 conditions, plus six fault replays per design. This yields 740 rows per campaign including 144 validation switches per controller. Keep prior paths as regression data.
* `diagnostics.json` includes `timing[].drag_response` for successful switches with matched fixed controls. The switch takes effect after `change_ms`. For each controller, compare the live table scale and the velocity offsets read from actual simulated register writes to the corresponding constant-load history. `first_scale_delta_ms` and `first_velocity_delta_ms` are measured from the switch. The latter is the first sampled difference in the board output, including queueing and interpolation.
* `estimate_ms` and `table_settled_ms` are the first of ten consecutive 1 ms samples within 0.10 N of the new load. A null value means the recording never met that test. `prelocked` accepts any qualifying span before the change. `locked_at_change` requires the final ten samples through the change. `settled_in_motion` requires all ten samples before or at the final STEP-derived XY change. Compare paired medians only where both runs qualified and include coverage over all switches. An estimate that settles while the board drains the queue need not improve the printed path.
* The archive audit checks observer selection, nominal calibration across conditions, sample hashes, the full observer history, detection counters and switch ticks. It checks live fields against constant controls through the switch and both delayed ticks of observer output and velocity offsets. A retrospective contour projection may depend on later geometry. Keep the firmware fingerprint stable while a study runs.

### Rapid withdrawal results, 11 December 2026

**Keep the existing printer defaults.** Seed 4671 produced 2,220 campaign replays with the same reference, motion and extrusion schedules. The new controller independently repeated every capture and board run. All 984 overlapping baseline rows from the preceding experiment reproduced on machine, trace and metrics. Reconstructing the observers from archived sensors matched all 474,228 ticks and all 312 switch controls including training. The deliberate table gap is a distinct recovery test. It removes 17 timestamps after each design’s strongest active command, at tick 107 for stock and 124 for the challengers. Both boards passed their expected checks.

| Validation measure | Acceleration-aware | Rapid withdrawal |
| --- | ---: | ---: |
| Stable immediately before and again during motion | 107/144 | 117/144 |
| Median first board offset change, 107 common successes | 39 ms | 36 ms |
| Median stable table settling, same 107 | 78 ms | 56 ms |
| Mean RMS tracking error over all 144 changes | 23.899 µm | 23.855 µm |
| Mean RMS tracking error over the 12 new path changes | 19.615 µm | 19.576 µm |
| Missed validation limits against stock | 68 | 62 |

The median of paired settling-time reductions was 21 ms. Of the 107 common successes, 105 settled sooner and two tied. Rapid withdrawal fired on 142 full-range changes. The two midpoint mixed-print runs did not trigger. None of the 192 constant-load histories changed, and all 72 nominal or payload-only runs kept the velocity commands untouched. RMS tracking improved on 122 switches, tied on two and regressed on 20. Ten of 12 switches on the reserved weave and orbit improved. The largest increase against the prior controller was 0.114 µm on the late rising comb.

Seven existing validation misses cleared. One new miss on the late rising fan exceeded stock by 0.008 µm. The new controller missed 11 training limits and 62 validation limits, including 52 RMS tracking, six print cost, three peak contour and one peak current. The mixed print exceeded its total deposition budget at nominal load, both payloads, and rising drag at 50% and 70%. The two-tick telemetry delay and calibrated currents remain simulator assumptions.

A separate 60-replay study at 37% and 63% included smaller steps and constant controls. All four returns from 70% or 130% to nominal and four changes between 80% and 120% triggered rapid withdrawal. Settling improved by 10–17 ms in those eight cases, but RMS tracking worsened in five. Starting from nominal and switching between 90% and 110% left the old response intact. Next, test whether remaining planned motion and estimated change magnitude can gate withdrawal without using the hidden step time. Reserve fresh paths for that decision.

Local verification passed 247 paired Kalico tests including the separate wall-clock test, 3,682 PrintSim tests with five skips and three known expected failures, the 210-replay paired CI step and the shaper baseline. Exudyn and the ARM toolchain were unavailable. Three delta carriage tests were inapplicable. After a display-only wording change, all four report tests and browser checks at 320, 390 and 1,366 px passed.

## Acceleration and payload campaign

Compare `accel_drag` with the steady-motion estimator `adaptive_drag` and the fixed nominal `tracking` predictor. All three share directional weights, motion planner and synchronized extrusion. Each uses the same stock baseline with nominal extrusion. The two estimators use the same three frozen velocity tables. Real printer configuration, torque commands, SPI and MCU logic stay unchanged.

```sh
for model in tracking adaptive_drag accel_drag; do
  uv run printsim firmware-research --kalico ../kalico --challenger "$model" \
    --challenges --holdouts --drag-sweep --drag-steps --drag-paths \
    --payload-sweep --accel-paths --sync-extrusion --stress 3 --jobs 4 \
    --verify-repeat --out "reports/acceleration/$model"
  uv run printsim firmware-diagnose --summary "reports/acceleration/$model/summary.json" \
    --out "reports/acceleration/$model"
done
```

* `--accel-paths` adds three independently scored validation prints from Kalico's `test/fixtures/firmware_lab/accel_*.gcode`. Switchbacks, a rosette and alternating speed ramps were reserved for this experiment. Treat the older jobs as regression data. Some informed development.
* `--payload-sweep` changes XY moving masses by ±10% at nominal drag. Scaling both natural frequency and damping ratio by the inverse square root of the mass ratio preserves spring stiffness and viscous damping. The controller retains nominal masses, frequencies and drag calibration.
* Per controller there are two training jobs and 22 validation jobs under ten conditions plus six fault runs. The stock and challenger together yield 492 recordings. The three new jobs account for 30 of the 220 validation pairs. Device trace time includes leading waits.
* Compare `dynamic_windows`, `ambiguity_ticks`, `last_live_ms` and `adjusted_knots` alongside RMS error. Only new velocity submissions can change. An apparent force during a payload test need not cause an intervention. A null live estimate can coexist with a non-null last estimate. See the [observer derivation](firmware_control.md#estimating-drag-during-acceleration) and [telemetry assumptions](firmware_control.md#adaptive-rail-drag).

Use `uv run python ../kalico/test/verify_printsim_drag.py reports/acceleration/accel_drag/summary.json` to reproduce the local Kalico estimator from the stored 1 ms measurements. Supply `--database PATH` for a separate archive. Include both drag flags to verify the step against a constant-load control. PrintSim fingerprints Kalico’s `scripts/` directory as part of every MCU build. Keep that tree fixed during a campaign.

### Acceleration results, 11 December 2026

Seed 4671 produced 1,476 replays. All 696 overlapping results from the previous steady and fixed campaigns matched on machine, trace and metrics. The acceleration campaign independently repeated host capture and board execution. Both observers reproduced from 308,228 recorded ticks. All 96 switched histories including training agreed with constant-load controls on live fields up to the switch and on observer outputs through the two-tick delay.

| Validation measure | Steady motion | Acceleration |
| --- | ---: | ---: |
| Runs with an estimate | 143/220 | 220/220 |
| First estimate, median over observed runs | 92 ms | 44 ms |
| Replay time with an estimate on the three new prints | 25.6% | 92.8% |
| Both load settings reached within 0.10 N for ten consecutive ticks | 10/44 | 42/44 |
| Mean RMS position error across 220 pairs | 24.167 µm | 24.111 µm |
| Mean RMS position error on 30 new pairs | 21.189 µm | 21.084 µm |

The new setting reached the second load in a median 78 ms on the 42 two-sided successes. On short turns the new observer changed 194 commands for rising drag and 191 for falling drag. The previous one changed none. Neither observer changed commands on the 44 payload-only or 22 nominal validation runs. For constant loads, mean absolute force error over live ticks averaged 0.019 N for the new observer versus 0.011 N for steady motion, weighting each observed run equally. Coverage differs.

**Keep stock.** Compared with steady motion, 107 pairs improved, 66 tied and 47 regressed. On the new paths the counts were 16, nine and five. Stock averaged 24.807 µm and the fixed predictor 24.246 µm. The new controller missed eight training and 45 validation limits, including 36 RMS position, five print cost, two peak contour, one RMS contour and one peak current. The mixed print exceeded its total budget on nominal, both payloads and rising drag. With the same motion, synchronized extrusion lowered modeled cost on all 80 print cases.

The fixed predictor shared 38 of those 45 misses. All seven additional misses involved a load step. In 20 of the 21 switches that raised RMS error versus the fixed predictor, the biggest contribution came between the step and the first stable setting. Split the sum of squared error differences by phase and divide each part by the sample count and the sum of the two RMS errors. This adds exactly to the paired RMS difference. The settling time describes the table setting, before queued commands finish.

The local paired workflow passed 224 Kalico tests plus the separately timed virtual-clock test and 112 replays including all three new paths. PrintSim passed 3,671 tests, with five skips and three known expected failures. The shaper baseline, physics checks and responsive report checks passed. Next, test whether short-term evidence of a change can bring the target toward nominal sooner while preserving the payload veto. Reserve new geometries and vary switch timing before making any tuning decision.

## Adaptive drag campaign

From PrintSim, use both matching checkouts with the estimator and fixtures present. Keep the builds fixed. Use one database per design.

```sh
for model in tracking friction adaptive_drag; do
  uv run printsim firmware-research --kalico ../kalico --challenger "$model" \
    --drag-sweep --drag-steps --drag-paths --challenges --holdouts \
    --sync-extrusion --stress 3 --jobs 4 --verify-repeat --out "reports/rail/$model"
  uv run printsim firmware-diagnose --summary "reports/rail/$model/summary.json" \
    --out "reports/rail/$model"
done
```

The [adaptive estimator](firmware_control.md#adaptive-rail-drag) reads delayed simulated currents and encoders while motion is running. Compare it directly with `tracking` to isolate the effect of adapting the friction assumption. Stock uses nominal extrusion in the example, while all three challengers use shaped extrusion. For a motion-only comparison of print cost read the same E column for every design.

* `--drag-steps` adds a 0.70× to 1.30× change and its reverse. The switch occurs at half the nominal end time from replay zero, rounded down to a sync boundary, before the next integration interval. Leading waits count. For custom jobs, confirm that motion spans the switch. The controller never receives the switch time or the simulated force.
* `--drag-paths` adds `drag_lanes.gcode` and `drag_turns.gcode` from Kalico’s `test/fixtures/firmware_lab`. Each is a separate held-out job with its own cost limit. Short turns may provide no usable speed plateau. The unprimed short fixture is sensitive to pressure buildup.
* Each campaign contains two training and 19 validation jobs on eight machine cases plus six disturbances per design, or 348 rows. Keep the training square’s fault results distinct from the thin-wall fault tests that deliberately activate corrections first.
* In `dashboard.html`, compare a validation row and its reference. Scrub the observer estimate and effective scale. Check counts of submitted and changed knots. In the full replay, verify causality by comparing every sample through the switch with a run that kept the starting drag constant. A null estimate or a previous accepted value alone supplies no evidence of response to the new load.

### Adaptive results, 11 December 2026

For seed 4671, the three campaigns completed 1,044 replays. The adaptive campaign also repeated its host captures and board simulations independently. The earlier 480 overlapping fixed-controller results reproduced exactly. Across 152 matched validation pairs, mean RMS tracking error was 25.275 µm for stock, 24.739 µm for tracking, 24.775 µm for fixed friction and 24.640 µm for adaptive drag. Relative to tracking, adaptation improved 55 pairs, left 81 unchanged and worsened 16. Only 71 runs changed any knot.

On the long lanes the estimate followed both load changes within 46 ms and the effective table setting within 88 ms. These times mark the first of ten consecutive 1 ms readings within 0.10 N of the new load. Of 38 switches, 12 reached that tolerance before the change and ten tracked both loads. The short-turn job left all 492 knots untouched in both directions. Across all 38 switches, eight runs improved RMS over tracking, 12 regressed and 18 tied. Do not extrapolate the lane result to other jobs.

**Keep the stock settings.** Mean peak contour error fell from 62.650 to 50.754 µm, but adaptive drag missed 32 tracking RMS limits, two print-cost limits, one contour RMS limit and one peak-current limit. The mixed print exceeded its aggregate budget on nominal drag. All 174 adaptive histories reproduced from archived sensor data across 105,142 ticks. Every live field matched the constant-load control through each switch. Eight retrospective contour readings at the boundary differed by less than 0.062 µm because the reverse projection in `firmware_observer.PathObserver.finish` uses later geometry.

The paired Kalico checks passed 202 tests plus the separately timed virtual-clock test. PrintSim passed 3,658 tests with five skips and three known expected failures. The 46 focused tests included the three additional active fault cases. The shaper baseline, local 66-row CI campaign, and responsive dashboard checks passed. Next, test a shorter estimator window against false corrections on acceleration transients. Reserve fresh geometry for evaluation.

## Friction and extrusion

Run from the PrintSim checkout with Kalico alongside it. Compare the two predictors on the same host build, source jobs, seed and machine variants. Keep each database in a separate directory.

```sh
for model in tracking friction; do
  uv run printsim firmware-research --kalico ../kalico --out "reports/$model" \
    --challenger "$model" --challenges --holdouts --sync-extrusion \
    --drag-sweep --stress 3 --jobs 4 --verify-repeat
  uv run printsim firmware-diagnose --summary "reports/$model/summary.json" \
    --out "reports/$model"
done
```

* **Controller.** The [friction predictor](firmware_control.md#rail-friction-and-reversals) estimates carriage speed during reversals. Its drag model and directional weights differ from `tracking`. Compare the two presets as complete designs. The controller has no access to the simulated machine’s actual drag.
* **Machines and jobs.** `--drag-sweep` adds 0.70× and 1.30× rail resistance with all other nominal inputs fixed. `--holdouts` adds [three motion jobs and two deposition jobs](firmware_holdouts.md) only after training. Each command above evaluates 2 training and 17 validation jobs on 6 machines, plus 6 fault tests per design. This gives 240 rows before repeat verification. Once you use these jobs to change the design, retain them for regression and reserve fresh geometry for blind evaluation.
* **Filament.** `--sync-extrusion` projects the captured, shaped A/B plan to XY at the replay ticks. The [material model](firmware_print.md#synchronize-filament-timing-to-shaped-motion) evaluates nominal and synchronized E against the same observed nozzle samples. Neither schedule feeds back into Kalico. The reference retains nominal E and the challenger scores synchronized E. Without this option both designs score nominal E.
* **Evidence.** In `dashboard.html` select a print and inspect **Extrusion timing**. Subtract `row.extrusion.nominal.print_error_pct` from `row.extrusion.shaped.print_error_pct` to isolate timing in percentage points. Compare both designs at nominal E to isolate motion. The selected scores include both changes. The two extra deposition jobs each face the per-job limits and stay separate from the requested part’s volume-weighted budget. Review `accepted` and `reasons` even if mean contour error falls.

For a multi-window print, add `--gcode PATH --all-windows --window-seconds 0.75` to capture and pass the same `--gcode PATH` to diagnosis. Only material history continues across windows. Replay keys, workers and saved material state check the resolved pressure curve, flow limit and thermal properties as well as the printer configuration. When calibration changes, start at the first window. For older captures without this fingerprint the diagnostics first require an exact match to the archived independent material scores.

## Five parallel studies

Keep the checkouts fixed while capturing and replaying. Give each running campaign its own output directory. Two developers can prepare a controller and a motion corpus independently. Lock both before revealing results. The factorial experiment uses earlier development jobs. Timing and material analyses can start from older archives while either campaign runs.

```sh
uv run printsim firmware-attribution --kalico ../kalico --out reports/effects \
  --stress 3 --jobs 5 --verify-repeat
uv run printsim firmware-research --kalico ../kalico --out reports/tracking \
  --challenger tracking --challenges --stress 3 --jobs 4 --verify-repeat
uv run printsim firmware-diagnose --summary reports/tracking/summary.json --out reports/timing
uv run printsim firmware-diagnose --summary reports/part/summary.json --out reports/material \
  --gcode ../kalico/test/fixtures/firmware_lab/layered.gcode
```

1. **Isolate the controller settings.** Open `effects/attribution.html`. Each of six jobs uses all eight subsets of the combined controller's three factors. Delay changes the table timing by −0.4 ms. Prediction uses the combined eight-tick horizon and both penalties. Coupling includes the mode-space and position terms together with their temperature setting. The standalone predictive preset has different settings. Keep the captured pulses, nominal trajectory and machine fixed within each group. A failed treatment invalidates the group. A mismatched input invalidates the experiment.
2. **Test a fixed design.** `--challenger tracking` compares exactly two designs with identical shapers. The [tracking predictor](firmware_control.md) uses only the planned motion. Open `tracking/dashboard.html` and check the training decision, validation by job, budgets and disturbances. As with the search, `passed` describes the reference, and `accepted` describes the challenger.
3. **Expand the test motions.** `--challenges` adds [seven motion families](firmware_challenges.md) to validation. With the settings above there are 28 new matched comparisons and 124 controller replays overall. Keep the original training set unchanged. Reserve fresh geometry for future blind evaluation once these results inform development.
4. **Continue material state.** First generate `reports/part` with the [slicer example](#slicer-coverage). Supply the same file and, for a custom printer, the same `--spec`. Each trial and machine has its own [pressure, heater and fan history](firmware_print.md). The table compares cumulative cost with independent resets. The original XY and controller restarts remain. A complete selection requires `--all-windows` at capture.
5. **Measure tracking lag.** `firmware-diagnose` reads the summary and its neighboring SQLite database. Use `--database` for a separate archive. It also accepts `attribution.json` for timing analysis. It checks the summary, full samples and metrics, skips deliberate faults and leaves failed recordings without a fit. The diagnostics never change controller selection.

### Reading the evidence

In `attribution.json`, each isolated effect is the cost of a single setting minus stock. The interaction remainder is the combined change minus the sum of the three isolated effects. A factor's contribution is the mean change when it joins the settings that precede it in each of the six possible orders (Shapley value). The three contributions already include interactions and sum to combined minus stock. Negative values reduce the cost. Print error differences are percentage points. These figures describe the exact simulated settings and workload.

In `diagnostics.html`, the fitted lag minimizes the sum of squared XY distances from the emitted STEP path to the linearly interpolated simulated nozzle path. Each of the eight one-tick intervals within ±4 ticks has a closed-form least-squares minimum clipped to that interval. All candidates and the raw measurement omit the same four ticks at each end. A positive lag means a later nozzle sample matches the current command. Mechanical phase and shape changes can both influence the fit. A star flags a boundary solution. Stationary trajectories have no fitted lag. The along and across columns project the original error onto the centered STEP tangent and normal only when the tangent exists. The JSON reports the percentage reduction in **mean square** error. All screening decisions retain their original timestamps.

### Paired regression record, 11 December 2026

The five-study commands above used the Dual Ouroboros reference and seed 4671. With three stress draws and zero budgets the frozen tracking design scored 0.935793 on validation. It reduced peak contour error in 48 of 48 comparisons and RMS STEP error in 38. The ten RMS losses clustered on `stress_01` and the mixed-print score worsened on all four machines. Keep stock. On the comb, diagonal handoff and mixed job, restoring nominal rail friction reversed the latter two RMS losses. Next, vary drag independently of stiffness and use separate geometry for further blind evaluation.

For paired file capture use a Kalico checkout with the `serialqueue_exit` debug-file drain. A two-layer virtual print once ended after one layer under contention. The Kalico regression `test/test_serialqueue_capture.py` now holds the clock still until close, verifies every framed packet and checks live disconnect separately. Replaying both studies with the rebuilt host reproduced all 316 trace hashes and metrics. The strict fleet gate and all 14 precision comparisons passed. `pytest -n auto --dist=worksteal -q --tb=short` passed 3,620 tests with five skips and three known expected failures. Skips covered optional Exudyn, the ARM cross-compiler and three inapplicable delta carriage tests.

### Friction and timing results, 11 December 2026

For the [friction and extrusion study](#friction-and-extrusion) with seed 4671, each of the two 240-row campaigns reproduced its stock data. The earlier tracking study matched all 124 overlapping trace hashes. Friction reduced mean peak contour error from 61.37 µm for stock to 50.98 µm, compared with 50.38 µm for tracking. It beat tracking on RMS STEP error in 16 of 17 low-drag jobs and one of 17 high-drag jobs. At low drag it beat stock in only three. Keep stock. The friction preset missed 29 RMS STEP, one RMS contour and five print-cost limits on validation.

On the same friction traces, shaped E reduced modeled print cost by a mean 0.202 percentage points over 18 comparisons. The peak feed increase within a move reached 30%. The two schedules preserved signed filament within 10⁻¹² mm per move. With four windows of `layered.gcode` at 0.75 s and continuous material state, the combined change reduced cost from 43.114% to 42.859%. These are simulation sensitivities.

A regression test in `tests/test_firmware_sync_study.py` reproduced six stale cache hits after changing the flow limit by 1%. Including resolved properties in the key gives zero stale hits and preserves six unchanged hits. The original 512 primary and 50 CI rows reproduced on fresh databases. The full development suite passed 3,645 tests with five skips and three expected failures. After the cache change the 110 related tests passed and `shaper-benchmark --compare data/touchstones/shaper_baseline.json --max-regression-pp 0.3` passed.

A separate 24-run training comparison varied the predictor and weights independently. Drag estimation alone lowered RMS on both low-drag paths and raised it on both high-drag paths. On the high-drag wall it added 0.3435 µm against a combined loss of 0.3447 µm. The new directional weights alone raised RMS on all six training cases. Next, test drag estimation from past simulated drive measurements against known synthetic drag on training paths. Keep the true plant parameters hidden from the estimator and reserve fresh geometry for validation.

## Experiment design

* The first six designs use the [feedforward presets](firmware_control.md) with smooth MZV. Stock is the existing Kalico table generator with a 2 Hz equalizer and unity velocity and recoil gains. The span trial supplies separate motor queues and measures follower status independently. The predictive trials compute a bounded preview on the known plan. They have no access to future plant observations.
* Trials seven and eight compare smooth flatness and MZV. Nine and ten exercise the real Kalico frequency-map time scaling with the printer's workspace FEA grid on smooth MZV. The latter require both axis grids. Beyond ten, independent stratified samples cover 0.5–5 Hz, 0.965–1.035 velocity gain and 0.75–1.25 recoil gain around randomly selected preset and shaper pairs. The upper limit is 128 designs.
* Each design trains on a square with a diagonal and a deposition fixture. A thin-wall holdout changes the training print to a curve. One challenger is frozen before the oblique path, uneven chamfers, hard reversals, shrinking zigzag and slicer windows. The reference and challenger then face feedback-only, load bias, queue loss and recovery, two independent following-error trips and a five-sample encoder freeze. The existing MCU gate and headroom checks remain active.
* First prefer designs passing every training constraint, then choose the lowest cost and break ties by trial ID. If all physically successful designs exceed budgets, take the lowest-cost one to validation for diagnosis and keep it ineligible. The Pareto flag compares worst ratios for each cost component among physically successful designs. It does not imply eligibility.
* Every case compares the candidate with the reference on the same job and synthetic machine. Use the [precision weights](KLIPPER_KALICO_SIL_AGENT_GUIDE.md#precision-experiments) on relative error, loss and current. For a measured deposition window, motion and energy receive 70% and the modeled material cost receives 30%. A travel-only window has no percentage score. Tiny denominators use absolute floors of 0.01 µm, 0.001 A, 0.000001 J or 0.01 percentage points. A tie scores 1.
* Average jobs per machine. The reported score weights the machine mean 75% and the worst machine 25%. With at least three machine cases, 1,000 seeded bootstrap draws resample whole machines including the nominal one. The 2.5%–97.5% interval describes sensitivity to this synthetic sample. It is especially coarse for small samples and gives no hardware confidence level or correction for searching many designs.
* Require a lower training and validation score, a lower score on **each** validation job, an upper interval below 1 when available, and passing fault checks. Default per-case budgets for peak and RMS tracking and contour errors, nominal peaks, current and material cost are zero. The flags `--error-budget-um`, `--current-budget-a` and `--print-budget-pct` allow explicit increases. The last is in percentage points. An aggregate deposition check also includes travel ooze. The baseline comparison checks stock by job, case, duration and metric even when the selected challenger changes.

## Physics and identification

The [sampled drive](physics/firmware_drive.md) models encoder quantization, periodic sensor error, phase alignment, noisy ADC readings, velocity estimation, anti-windup and stator voltage hold at 25 kHz. It shares the two-phase winding, dynamic DC bus and frame solver with the precision bench. [Span mechanics](physics/firmware_mechanics.md) add spatial compliance, unequal ends, backlash, unloading, creep and pulley eccentricity. Electrical and mechanical energy checks and slack checks can fail a replay. These are reduced physical models. Actual TMC4671 fixed-point internals, analog electronics, tooth jumps and cycle-accurate MCU execution remain outside the experiment.

Use `--stress N` for up to 64 extra machine cases per job. The existing stratified stiffness, friction and voltage draws cover 0.90–1.10, 0.70–1.30 and 0.92–1.00 times nominal respectively. Independent synthetic perturbations include axis mass (0.95–1.10), resistance (0.95–1.05), pretension (0.85–1.15), damping (0.8–1.2), 0–5 µm backlash, 1–8 µm runout, 23–45 °C ambient, 0–20 °C initial excess, ±2° phase offset, ±5 mA bias, 0.2–2 mA RMS noise and 0–650 µs periodic stalls. The same case index shares the machine across all jobs in a stage. Validation uses a distinct seed. The firmware tables are frozen before applying the plant perturbations.

An optional `--ringdown-csv` accepts simultaneous free-decay displacements with a header of `time_s,x_um,y_um` and 96–250,000 uniformly spaced samples. Use locked-rotor, single-mode measurements. The first 70% fit an offset plus exponentially decaying sine and cosine terms by variable projection. The fitted angular frequency and decay rate combine to give natural frequency and damping ratio. The final 30% must match the original phase and offset without refitting. Both normalized RMS errors must stay within 4% of the training peak-to-peak amplitude. The fit rejects invalid clocks, insufficient cycles, boundary solutions and unsupported damping. It replaces only the simulated base locked-rotor modes and damping. No identified material data, gains or confidence scores are written to the printer or PrintDB.

## Slicer coverage

```sh
uv run printsim firmware-research --kalico ../kalico --out reports/part \
  --trials 1 --stress 0 --jobs 2 --window-seconds 0.75 --all-windows \
  --gcode ../kalico/test/fixtures/firmware_lab/layered.gcode
```

See [slicer support and material scoring](firmware_print.md) for supported instructions. Without a file use `--fixture mixed`, `seam`, `thin_wall`, `curve` or `infill`. The file is parsed as data. Only reconstructed XY and timing commands enter Klippy. Inspect `workload.jobs[].window` for skipped commands, source lines and window coverage. The default scores the first bounded window. `--start-line` selects a region after parsing earlier modal state. Each window starts from rest with fresh controller, pressure and thermal state, including when `--all-windows` is set. The `deposition` section sums volume and error across the selected windows. This estimates the effects of motion on width and placement, without claiming continuous full-print dynamics or calibrated dimensional accuracy.

## Reproducibility and resources

The coordinator captures motion once per job and shaper, bounds pending work to twice the worker count and writes SQLite transactions in deterministic order. Each spawned worker starts fresh MCU processes. Keep BLAS threads at one for many workers. SQLite uses WAL and compressed JSON. Retain the database locally with the part data and wait for the writer to close before copying it. Large jobs can generate large reports and databases. The preview retains up to 160 points per replay plus segments.

The key covers the Kalico host, simulator source, compiled binary and dictionary, spec, motion, control tables, solver settings and disturbances. A changed input causes a miss. Reuse `--database` to resume. `--fresh` bypasses reads and checks existing records for divergence. `--verify-repeat` compares separate Klippy captures, then runs two independent pairs of boards for every case. USB block framing may differ while ordered commands and motion must agree. The manifest and compressed payload have integrity checks. These checks detect accidental changes and do not authenticate reports from unknown authors.

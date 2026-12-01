# Gold-Standard Benchmark Machines

PrintSim's input-shaper benchmark (`data/touchstones/shaper_benchmarks.yaml`, run with
`uv run printsim shaper-benchmark`) compares predicted shaper frequencies with real machines.
A **gold-standard machine** is one we are sure of: its hardware is measured, not guessed, and we
have the firmware's full shaper output, not one number.

## Why one number is not enough

One accelerometer run gives a different frequency for every shaper. CloakedWayne's EPDM belt
run on the Monolith 300 testbed reads Y ZV 113.8 Hz, MZV 118.4 Hz and EI 141.2 Hz from the same
graph. A frequency without its shaper type can be 20 % or more off from what it is compared with.

Three more things change what a recorded number means:

- **A printer.cfg is not a measurement.** `[input_shaper]` holds what the owner typed in. That may
  be a hand-picked shaper, a tweaked frequency, or a run from before the last hardware change.
  The 22 printer.cfg axes in the suite score 9.2 % error against 6.3 % for Discord reports.
- **The firmware changed its rule.** Klipper commit c339bb0c (authored 2025-10-19, on master 2025-11-21) changed how each
  shaper's frequency is fitted and which shaper is recommended. PrintSim models both
  (`kinematics.shaper_firmware`: `klipper_legacy`, `klipper`) and evaluates a row under the one
  that made its pick when the row says so. Kalico since its 2026-11-02 rework (bleeding-edge-v2,
  94d2a103 .. 7ffe179f) fits a different list (smooth shapers plus MZV, EI and 2HUMP_EI; no plain ZV or
  3HUMP_EI). Before that Kalico's `shaper_calibrate.py` was Klipper's legacy code line for line
  (fb200af0, 2026-10-05), so an earlier Kalico run is evaluated as `klipper_legacy`
  (`kalico_pre_2026_11`). The firmware and the run date say which rule made the measured pick.
  They also say which definition of EI, 2HUMP_EI and 3HUMP_EI it fitted (`kinematics.shaper_ei_defs`:
  Klipper's closed forms until 2025-09-22, then damping polynomials). A run on an older build than
  its date records `firmware.shaper_ei_defs`, read off its own fit/MZV ratios (manifest header).
- **Hardware defaults hide guesses.** A row that does not state the toolhead mass, belt tension or
  motor current inherits the base example's values, which may not be the real machine's.

## The checklist

`uv run printsim shaper-benchmark --gold-audit` prints what each row still lacks. A row that sets
`gold: true` and fails any item is an error. The checklist:

1. **Evidence is the firmware's own output**: `raw_csv`, `klipper_graph`, `klipper_console` or
   `shaketune_graph`. Not `discord_report`, `printer_cfg` or `community_consensus`.
2. **Firmware and run date**: `firmware: {name: klipper|kalico, run_date: YYYY-MM-DD}`.
   Add `version` when known, and `pick_rule: pre_2025_10|post_2025_10` when a Klipper run after
   2025-11-21 (c339bb0c on master) is known to be on one rule, or `pick_rule: pre_2026_11` for a
   Kalico run after 2026-11-02 still on the older code. If the owner edited `MAX_SHAPER_FREQ` in
   `shaper_calibrate.py` (stock 150 Hz), record it as `max_shaper_freq_hz`: fits pinned at that
   ceiling (149.8 Hz on a stock install) are the ceiling, not a measurement, and are not scored.
   If the run set `[resonance_tester] max_smoothing` or `SHAPER_CALIBRATE MAX_SMOOTHING=`, record it as
   `max_smoothing_mm`, but only when the source shows the value: it changes every fit (`kinematics.shaper_max_smoothing_mm`).
   A Shake&Tune run can add `tool: shaketune`.
3. **Every fitted shaper and the recommended one**, per measured axis: `x_fits` with every
   shaper the firmware fits (Klipper and Kalico before 2026-11-02: ZV, MZV, EI, 2HUMP_EI, 3HUMP_EI;
   Kalico since: SMOOTH_ZV, SMOOTH_MZV, SMOOTH_EI, SMOOTH_2HUMP_EI, SMOOTH_ZVD_EI, SMOOTH_SI, MZV, EI,
   2HUMP_EI) and `x_recommended`. A later Kalico row is evaluated under `shaper_firmware: kalico`, which fits the same
   nine, so each is scored against PrintSim's own fit of it. `x_freq_hz` / `x_shaper` stay the headline pair and must equal
   one of the fits.
4. **How the hardware was known**: `hardware_evidence` with a short note for `toolhead_mass`,
   `belt_tension`, `xy_motors`, `drive_mode` and `accelerometer` ("weighed 412 g on a scale",
   "20 lbf on a gauge", "110 Hz pluck on a 150 mm span", "ADXL345 on the toolhead board").
5. **Measured values stated in the row's own overrides**, even when the base example already has
   the same value: `toolhead.total_mass_g`, `gantry.belt.pretension_n`,
   `kinematics.xy_stepper.run_current_a` and, for CoreXY, `gantry.drive_mode`.

Optional but useful: `x_peak_hz` and `x_damping_ratio` (raw PSD peak, or Shake&Tune's w0), which
compare the physics without any shaper fitting in between. Damping is the least checked part of the
model, so record it whenever the output shows it, with `damping_estimator` saying how it was read:
`shaketune` for the Shake&Tune legend (the default on Shake&Tune rows), `half_power` for a value
`printsim calibrate-adxl` reports from a raw CSV (the default otherwise). A raw CSV is the best
source: it gives the half-power value, the peak and every shaper fit at once. Record where the test
stopped (`firmware.test_max_freq_hz`, the run's `FREQ_END` or `[resonance_tester] max_freq`) when it
was not the firmware's default: a peak within 10 % of an unknown end is shown but not compared.

## Getting the numbers into the file

Paste the console output or the graph legend lines into a text file, then:

```bash
uv run printsim parse-shaper-output pasted.txt
```

It prints the `measured:` block with every fit and the recommended shaper. Graph legends have no
axis header, so add `--axis x` or `--axis y`. A `calibration_data_*.csv` from SHAPER_CALIBRATE
works too (its header carries each fitted frequency, without vibrations or smoothing).

Raw CSVs stay local in `data/touchstones/adxl_csvs/` (untracked).

## What gold rows are scored on

- The headline number, as on every row (`summary.gold.overall_mape_pct`).
- Every fitted shaper against PrintSim's fit for the same shaper (`summary.gold.fit_mape_pct`,
  and per shaper in `fit_mape_by_shaper_pct`). Fits at the firmware's frequency ceiling are
  skipped and counted in `fits_capped_skipped`.
- The raw peak, when recorded (`summary.gold.peak_mape_pct`).
- Recommended-shaper agreement, split by the firmware rule (`summary.gold.type_agreement`). Rows
  whose rule is known (`klipper_pre_2025_10`, `klipper_post_2025_10`, `kalico_pre_2026_11`, `kalico`) are evaluated under
  that rule (`PICK_RULE_SHAPER_FIRMWARE`), so those groups compare like with like; read a mismatch
  in the other groups as a firmware difference first.
- Shake&Tune rows are in their firmware's group (the row's `measurement_tool` says `shaketune`).
  Shake&Tune calls the installed firmware's `find_best_shaper` and prints that pick next to its
  own, so record the firmware's line as `x_recommended`, which depends on the version:
  - v2 and v3: "Recommended performance shaper", or "best shaper" when there is one line;
  - v4: "Recommended low vibrations shaper", or the only line;
  - v5 and later: "For low vibrations" or "Best shaper".
  The other line is Shake&Tune's own pick (`klippain-shaketune` source:
  `K-ShakeTune/scripts/graph_shaper.py` to v3, `shaper_graph_creator.py` in v4, and
  `computations/shaper_computation.py` from v5). `parse-shaper-output` reads all three. A two-line
  legend without a version string, which is printed only from a git install, is left unset.
- Over all rows (`summary.type_agreement_all_rows`): every axis with a named type, compared on
  its recommendation when recorded and otherwise on the shaper it records (which the owner may
  have chosen). The comparison is made under each row's own rule (`own_rule`) and under each
  firmware rule for every axis (`by_firmware`, refitted with `refit_axis_shapers`).

`--max-regression-pp` gates the gold MAPE and the gold all-fit MAPE on their own (when the gold
set is the same size as in the baseline), so a few trusted machines cannot get worse while the
larger, less certain set gets better.

## What to ask a machine owner for

Copy this into a message:

> Could you share your input shaper results for PrintSim's benchmark? What helps most:
>
> 1. The shaper graph images for X and Y, or the console text from `SHAPER_CALIBRATE`
>    (every "Fitted shaper ..." and, on Kalico, "Fitted smoother ..." line, and the "Recommended ..."
   line). The raw
>    `calibration_data_*.csv` / `resonances_*.csv` files are even better if you still have them.
> 2. Klipper or Kalico, and the date of the run (the version string from Mainsail/Fluidd's
>    machine page if you have it).
> 3. Toolhead mass as weighed on a scale, with what was on it (hotend, extruder, probe,
>    board, fans, cable chain or umbilical).
> 4. Belts: brand, width, and how you set the tension (gauge reading, or pluck frequency and
>    the span length).
> 5. XY motors (model), run current and supply voltage, and whether it is AWD or 2WD.
> 6. Where the accelerometer sits (toolhead board, Beacon/Cartographer, separate ADXL) and
>    whether the run used Shake&Tune.
> 7. Frame size, gantry (X beam and rails), and anything changed since the run.

Ask for the graph or console text even when the owner already gave the recommended shaper in a
sentence: the other fits and the firmware's pick are what make the row gold.

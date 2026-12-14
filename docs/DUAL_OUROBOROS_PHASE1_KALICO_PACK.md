# Dual-Ouroboros Trident 300 AWD — Phase 0 Hardware Runbook & Phase 1 Zero-Risk Kalico Pack

> **Date:** 2026-12-02 · **Status:** Ready for Hardware Bring-Up (Stock Kalico + `andrewmcgr/tmc-4671`, Zero MCU Firmware Edits)  
> **Parent Plan:** [DUAL_OUROBOROS_MODULAR_BUILD_PLAN.md](DUAL_OUROBOROS_MODULAR_BUILD_PLAN.md)  
> **Physics & FOC Reference:** [DUAL_OUROBOROS_HOST_TABLE_SPEC.md](DUAL_OUROBOROS_HOST_TABLE_SPEC.md) · [dual_ouroboros_reference_spec.yaml](dual_ouroboros_reference_spec.yaml)  
> **Isolation Guarantee:** Every upgrade in this pack runs on stock Kalico + `andrewmcgr/tmc-4671` and reverts in **1 config line** with zero MCU reflashing. Always keep your golden printable `printer.cfg` backed up (`cp printer.cfg printer.cfg.golden`) before applying any section.

---

## Table of Contents

1. [Part 1 — Phase 0A/0B Hardware Ground-Truth Runbook](#part-1--phase-0a0b-hardware-ground-truth-runbook)
   - [0A. Bed vs. Beacon Rev H ADXL Comparison (`73.9 Hz` Frame Racking Check)](#0a-bed-vs-beacon-rev-h-adxl-comparison-739-hz-frame-racking-check)
   - [0B-1. 3×3 vs. 5×5 `BELT_STRETCH_CALIBRATE MAP=1` Repeatability Run](#0b-1-33-vs-55-belt_stretch_calibrate-map1-repeatability-run)
   - [0B-2. 2-Week `BELT_FREQUENCY_CHECK` Drift Log & Macro](#0b-2-2-week-belt_frequency_check-drift-log--macro)
2. [Part 2 — Phase 1A/1B + Phase 2A Ready-to-Paste `printer.cfg` Diffs](#part-2--phase-1a1b--phase-2a-ready-to-paste-printercfg-diffs)
   - [1A. `limited_corexy` Asymmetric XY Acceleration Limits](#1a-limited_corexy-asymmetric-xy-acceleration-limits)
   - [1B-1. Kalico `MPC` Heater Control (Tricorn Long 120 W, 75 mm³/s)](#1b-1-kalico-mpc-heater-control-tricorn-long-120-w-75-mm3s)
   - [1B-2. Kalico Nonlinear Bowden PA (`recipr` / `tanh` + `time_offset`)](#1b-2-kalico-nonlinear-bowden-pa-recipr--tanh--time_offset)
   - [2A. Impedance-Matched TMC4671 Velocity/Position PID (`140–180 Hz` on Stock `1,000-line` Encoders)](#2a-impedance-matched-tmc4671-velocityposition-pid-140180-hz-on-stock-1000-line-encoders)
3. [Part 3 — Phase 1C Prototype: Standalone `[cpap_lookahead]` Kalico Extra](#part-3--phase-1c-prototype-standalone-cpap_lookahead-kalico-extra)

---

# Part 1 — Phase 0A/0B Hardware Ground-Truth Runbook

> **Why run Phase 0 first:** On the **2026-12-02 (`2020` / `9 mm @ 65 N`)** baseline build (prior to the 2026-12-03 `extrusion_3030` + `gt2_10mm @ 80 N` update in `docs/dual_ouroboros_reference_spec.yaml`), PrintSim predicts a `73.9 Hz` open-front-portal frame racking mode on `2020` extrusions and a `±5%` workspace belt spread (`±6.4%` belt-only). Measuring these three things on your real Trident 300 AWD takes ~1.5 hours + passive logging, costs `$0`, and replaces every assumed constant in PrintSim and Kalico with real hardware truth.

---

## 0A. Bed vs. Beacon Rev H ADXL Comparison (`73.9 Hz` Frame Racking Check)

### Goal
Determine whether the simulated `73.9 Hz` `2020` open-front-portal racking mode actually excites relative nozzle-to-bed motion, or if the frame moves rigidly with the bed (or is stiffer than modelled).

### Hardware Setup
1. **Toolhead sensor:** Built-in **Beacon Rev H** accelerometer (`accel_chip: beacon`, 0 g added mass, rated to `100 °C`).
2. **Bed/Frame reference sensor:** Rigidly bolt or clamp a spare `ADXL345` / `LIS2DW` (e.g. USB-C ADXL) directly to the center of the `8 mm` MIC6 build plate (aligned with printer X/Y axes, Z up). Do **not** use double-sided foam tape (it creates a ~60–90 Hz spring mode of its own); use a rigid clamp or M3 bolt into a bed fixture.

### Temporary `printer.cfg` Snippet (Revert: comment out `[adxl345 bed_accel]`)
```ini
[adxl345 bed_accel]
cs_pin: bed_adxl:gpio1          # Replace with your USB ADXL MCU pin/bus
spi_bus: spi0a
axes_map: x, y, z               # Verify orientation with ACCELEROMETER_QUERY

[resonance_tester]
accel_chip: beacon              # Default toolhead sensor
probe_points:
    150, 150, 40                # Bed center, realistic print Z height
min_freq: 15
max_freq: 250                   # Capture both 73.9 Hz portal mode and 204-216 Hz 2nd mode
accel_per_hz: 75
hz_per_sec: 1.0
```

### Exact Kalico G-Code Sequence
Run at room temp (`~25 °C` chamber) first, then optionally repeat after a `60 °C` bed heat-soak:

```gcode
; 1. Home and verify both accelerometers respond cleanly
G28
Z_TILT_ADJUST
G0 X150 Y150 Z40 F18000
ACCELEROMETER_QUERY CHIP=beacon
ACCELEROMETER_QUERY CHIP="adxl345 bed_accel"
MEASURE_AXES_NOISE CHIP=beacon
MEASURE_AXES_NOISE CHIP="adxl345 bed_accel"

; 2. Sweep Y axis (where the 73.9 Hz open-front-portal mode appears) on BOTH chips
TEST_RESONANCES AXIS=Y CHIPS=beacon NAME=p0a_y_beacon
TEST_RESONANCES AXIS=Y CHIPS="adxl345 bed_accel" NAME=p0a_y_bed

; 3. Sweep X axis on BOTH chips (for completeness & X-beam/frame coupling check)
TEST_RESONANCES AXIS=X CHIPS=beacon NAME=p0a_x_beacon
TEST_RESONANCES AXIS=X CHIPS="adxl345 bed_accel" NAME=p0a_x_bed
```

*(Note: If your Kalico build supports simultaneous dual-chip capture via `CHIPS=beacon,"adxl345 bed_accel"`, running both in one sweep ensures identical excitation; otherwise running them back-to-back at the exact same `(150, 150, 40)` coordinate with identical `accel_per_hz` is directly comparable.)*

### Host Analysis Commands (SSH into Raspberry Pi / Host)
```bash
~/klipper/scripts/calibrate_shaper.py /tmp/resonances_y_p0a_y_beacon.csv -o /tmp/p0a_y_beacon.png
~/klipper/scripts/calibrate_shaper.py /tmp/resonances_y_p0a_y_bed.csv    -o /tmp/p0a_y_bed.png
~/klipper/scripts/calibrate_shaper.py /tmp/resonances_x_p0a_x_beacon.csv -o /tmp/p0a_x_beacon.png
~/klipper/scripts/calibrate_shaper.py /tmp/resonances_x_p0a_x_bed.csv    -o /tmp/p0a_x_bed.png
```

### Go / No-Go Decision Table (`73.9 Hz` Frame Mode)

| Observed Y PSD (`50–95 Hz` Band) | Physical Meaning | Action |
| :--- | :--- | :--- |
| **Beacon peak < 5% of main `~111 Hz` Y belt peak** (even if bed shows small frame shake) | Portal mode does not reach the nozzle-to-bed gap | **PASS — Keep `2020` frame as-is.** Proceed straight to Phases 1–3. |
| **Beacon & Bed show a matched peak `5–15%`** of main Y belt peak | Moderate portal coupling; degrades `>50k` corners slightly | **WARN — Add `front_brace: cnc_portal_frame`** (low-cost) before Phase 3B `host_table`. |
| **Beacon shows a strong `60–85 Hz` peak `> 15–25%`** of main Y belt peak (matching PrintSim's `73.9 Hz` / 25% share) | Open-front `2020` portal racking dominates ringing | **ACTION REQUIRED — Install CNC front portal brace or upgrade frame to `3030`** before chasing `>50k Y` (two-mode `host_table` costs 4× corner rounding on `2020`; see `DUAL_OUROBOROS_HOST_TABLE_SPEC.md` §7). |

---

## 0B-1. 3×3 vs. 5×5 `BELT_STRETCH_CALIBRATE MAP=1` Repeatability Run

### Goal
Directly measure **(1) true bed frequency spread**, **(2) 3×3 bilinear interpolation error** at the 16 intermediate 5×5 points, and **(3) run-to-run repeatability**, replacing PrintSim's unsourced `1.5% / 2.0% / 1.2%` residual caps.

> **Prerequisite:** Uses `BELT_STRETCH_CALIBRATE MAP=1` (`klippy/extras/belt_ring_test.py` on the local Kalico `feat/awd-equalizer-and-flatness` branch) with `accel_chip: beacon`. If you are currently on upstream stock Kalico without `belt_ring_test.py`, substitute `SHAPER_CALIBRATE` / `TEST_RESONANCES` at the 9 points (`(30, 150, 270) × (30, 150, 270)`) and 25 points (`(30, 90, 150, 210, 270)²`) using the same log structure.

### Exact Kalico G-Code Sequence
Keep chamber temperature constant (`~25 °C` cold, bed off) for all 4 runs so thermal drift does not contaminate repeatability:

```gcode
; === Run 1 of 3: 3x3 Grid ===
G28
Z_TILT_ADJUST
BELT_STRETCH_CALIBRATE MAP=1 GRID=3x3
; -> Copy console output / saved [belt_frequency_map] to log as run1_3x3

; === Run 2 of 3: 3x3 Grid (force full re-home between runs!) ===
G28
Z_TILT_ADJUST
BELT_STRETCH_CALIBRATE MAP=1 GRID=3x3
; -> Save output as run2_3x3

; === Run 3 of 3: 3x3 Grid (force full re-home between runs!) ===
G28
Z_TILT_ADJUST
BELT_STRETCH_CALIBRATE MAP=1 GRID=3x3
; -> Save output as run3_3x3

; === Run 4: 5x5 Ground-Truth Grid ===
G28
Z_TILT_ADJUST
BELT_STRETCH_CALIBRATE MAP=1 GRID=5x5
; -> Save output as run4_5x5
```

### Data Reduction Formulas & Results Sheet

1. **True Bed Spread:**
   $$\text{spread}_{\%} = \frac{f_{\max} - f_{\min}}{f_{\max} + f_{\min}} \times 100\%$$
2. **Run-to-Run Repeatability ($\sigma_{\text{rep}}$):** RMS of point-wise standard deviations across `run1_3x3`, `run2_3x3`, `run3_3x3`, divided by mean $f$ (quote both RMS and max).
3. **3×3 Interpolation Error ($\varepsilon_{\text{interp}}$):** Evaluate bilinear interpolation of the mean `3x3` grid at the **16 intermediate points** of `run4_5x5`; take max and RMS relative error.
4. **Total Map Residual:**
   $$\varepsilon_{\text{total}} = \sqrt{\varepsilon_{\text{interp}}^2 + \sigma_{\text{rep}}^2}$$

| Metric | X Axis (Measured) | Y Axis (Measured) | PrintSim Reference (`belt_span`) |
| :--- | :---: | :---: | :---: |
| Center frequency $f_{\text{center}}$ (Hz) | `___ Hz` | `___ Hz` | `172.5 Hz` / `111.2 Hz` |
| Bed spread $(f_{\max}-f_{\min})/(f_{\max}+f_{\min})$ | `±___ %` | `±___ %` | `±5.0 %` / `±5.2 %` |
| 3×3 run-to-run repeatability (RMS / max) | `___ / ___ %` | `___ / ___ %` | *(unmeasured)* |
| 3×3 vs. 5×5 interpolation error (RMS / max) | `___ / ___ %` | `___ / ___ %` | `1.4% / 2.3%` |
| **Total 3×3 RSS Residual** | **`___ %`** | **`___ %`** | *(assumed 2.0–3.0%)* |

**Exit Gate:**
- If **bed spread < ±2.5%**, a static center shaper/smoother already captures most of the bed; `[belt_frequency_map]` is low priority.
- If **3×3 RSS residual ≤ 2.0%**, Phase 2C's 5-point physics-shaped map will easily stay inside the `±2.0%` band (`60–80k Y` theoretical ceiling).

---

## 0B-2. 2-Week `BELT_FREQUENCY_CHECK` Drift Log & Macro

### Goal
Track cold-start vs. heat-soaked (`60–110 °C` bed / `45–65 °C` chamber) belt frequency drift over 14 days to decide whether belt creep justifies the `$18` load-cell tensioner or Phase 5C online $I_q$ RLS auto-trim.

### Ready-to-Paste Logging Macro (`printer.cfg` or `macros.cfg`)
Call `LOG_BELT_DRIFT` manually before your first cold print of the day and after a 30-minute heat-soak (or drop it into `PRINT_START` right after `Z_TILT_ADJUST`):

```ini
[gcode_macro LOG_BELT_DRIFT]
description: Run BELT_FREQUENCY_CHECK and emit a timestamped CSV line to console/klippy.log
gcode:
    {% set chamber_t = printer["temperature_sensor chamber"].temperature|default(0.0)|round(1) if "temperature_sensor chamber" in printer else 0.0 %}
    {% set bed_t = printer.heater_bed.temperature|round(1) %}
    {% set state = params.STATE|default("cold" if bed_t < 40 else "heatsoak") %}
    M118 BELT_DRIFT_START state={state} bed_c={bed_t} chamber_c={chamber_t}
    BELT_FREQUENCY_CHECK
    M118 BELT_DRIFT_END
```

*(If running upstream stock Kalico without `BELT_FREQUENCY_CHECK`, replace `BELT_FREQUENCY_CHECK` with `TEST_RESONANCES AXIS=Y FREQ_START=80 FREQ_END=140 NAME=drift_y` for a 60-second spot check.)*

### 2-Week Log Table (Extract from `klippy.log` via `grep "BELT_DRIFT\|belt_frequency"` )

| Date | State (`cold` / `heatsoak`) | Bed (°C) | Chamber (°C) | $f_x$ (Hz) | $f_y$ (Hz) | $\Delta f_x$ (%) | $\Delta f_y$ (%) | Print Hours | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Day 1` | `cold` (baseline) | `25` | `25` | `___` | `___` | `0.0%` | `0.0%` | `0 h` | Fresh tension check |
| `Day 1` | `heatsoak` (30 min) | `105` | `55` | `___` | `___` | `___` | `___` | `0 h` | Thermal shift check |
| `Day 4` | `cold` | `25` | `25` | `___` | `___` | `___` | `___` | `___ h` | |
| `Day 7` | `heatsoak` | `105` | `55` | `___` | `___` | `___` | `___` | `___ h` | |
| `Day 14` | `cold` | `25` | `25` | `___` | `___` | `___` | `___` | `___ h` | |

**Exit Gate:**
- **Drift stays within `±1.5%` (cold + hot):** Skip the `$18` load-cell tensioner; a static 5-point map (Phase 2C) is sufficient.
- **Drift reaches `-2%` to `-6%` (creep or thermal sag):** Keep the `-1%` conservative frequency bias (`DUAL_OUROBOROS_HOST_TABLE_SPEC.md` §5.2) and schedule Phase 5C shadow-mode $I_q$ RLS tracking.

---

# Part 2 — Phase 1A/1B + Phase 2A Ready-to-Paste `printer.cfg` Diffs

> Every block below is derived directly from `docs/dual_ouroboros_reference_spec.yaml`, `src/printsim/thermal/pressure_advance.py`, and `docs/DUAL_OUROBOROS_HOST_TABLE_SPEC.md` §8 & §11.3, and is **1-line revertible**.

---

## 1A. `limited_corexy` Asymmetric XY Acceleration Limits

### Engineering Rationale
On the Trident 300 AWD with a `130 g` Microwaved Bowden SLM toolhead + Carbonara CF X-beam (`m_x = 203.6 g`, `f_x = 172.5 Hz`) vs. the full Y gantry (`m_y = 716.7 g`, `f_y = 111.2 Hz`), X is **2.3× stiffer in acceleration** than Y:
- **Day-1 Stock MZV safe ceiling:** **`93,000 mm/s²` X / `40,000 mm/s²` Y** (PrintSim as-built baseline: `92.8–98.3k X` / `39.3–41.8k Y`).
- **Post-Map / Smooth-Shaper ceiling (Phases 2–3):** **`140,000 mm/s²` X / `52,000–61,000 mm/s²` Y**.
- Standard `kinematics: corexy` forces X down to Y's `40k` limit on every X-dominant wall, infill, and travel move. Kalico's `limited_corexy` lets X run at full stiffness while capping Y safely.

### Ready-to-Paste `printer.cfg` Diff
```diff
 [printer]
-kinematics: corexy
+kinematics: limited_corexy
 max_velocity: 800
-max_accel: 40000
+max_accel: 40000               # Global fallback & diagonal ceiling reference
+max_x_accel: 93000             # Day-1 stock MZV safe (raise to 140000 after Phase 2/3)
+max_y_accel: 40000             # Day-1 stock MZV safe (39-42k guaranteed; raise after Phase 2/3)
 max_z_velocity: 15
 max_z_accel: 200
 square_corner_velocity: 5.0
```

- **Slicer Note (OrcaSlicer / SuperSlicer):** Set machine limits to `X = 93000`, `Y = 40000` (or let Kalico clamp per-move), and keep outer-wall accel at `15,000–25,000 mm/s²` until Nonlinear PA (1B-2) is tuned.
- **1-Line Revert:** Change `kinematics: limited_corexy` back to `kinematics: corexy` (and comment out `max_x_accel` / `max_y_accel`).

---

## 1B-1. Kalico `MPC` Heater Control (Tricorn Long 120 W, 75 mm³/s)

### Engineering Rationale
The **Tricorn Long** (`3 × 40 W = 120 W` heaters, `31.4 g` C110 copper block, `53.5 mm` melt zone, `~75–80 mm³/s` max flow) pushes `~25–35 W` of instantaneous cold-filament melt power at `60–75 mm³/s`. Standard PID reacts only *after* thermistor temperature drops `5–10 °C`; Kalico `MPC` feeds forward both filament mass-flow power ($\dot{m} c_p \Delta T$) and part-cooling fan heat loss proactively.

### Ready-to-Paste `printer.cfg` Diff
```diff
 [extruder]
-control: pid
-pid_kp: ...
-pid_ki: ...
-pid_kd: ...
+control: mpc
+heater_power: 120.0            # Tricorn Long 3x 40 W nameplate
+cooling_fan: fan               # Links CPAP part-cooling fan to MPC feedforward
+# ambient_temp_sensor: temperature_sensor chamber   # Uncomment if chamber thermistor exists
+filament_diameter: 1.75
+filament_density: 1.24         # Default PLA (overridden per-filament via MPC_SET)
+filament_heat_capacity: 1.8    # Default PLA J/(g*K)
```

### Calibration Sequence & Expected Tricorn Long Values
Run **once** at mid-bed with the CPAP blower connected (use `FAN_BREAKPOINTS=5` because CPAP airflow scales nonlinearly with PWM):

```gcode
G28
G0 X150 Y150 Z50 F18000
MPC_CALIBRATE HEATER=extruder TARGET=220 FAN_BREAKPOINTS=5
SAVE_CONFIG
```

- **Physical Sanity Check on `SAVE_CONFIG` Output:**
  - `block_heat_capacity`: Expect **`~16–22 J/K`** (`31.4 g` copper C110 block alone = `12.1 J/K`, plus 3× cartridges, nozzle, and fasteners). If `< 10` or `> 35 J/K`, check `heater_power` wiring (confirm all 3× 40 W cartridges are firing!).
  - `ambient_transfer`: Expect **`~0.15–0.35 W/K`** at `0%` fan (heatsink thermal resistance is `2.4 K/W` → `0.42 W/K` upper bound across the inverted Ti heatbreak).
  - `fan_ambient_transfer`: Should increase monotonically across the 5 CPAP breakpoints.

### Per-Filament OrcaSlicer / SuperSlicer Start G-Code (`MPC_SET`)
```gcode
; PLA:
MPC_SET HEATER=extruder FILAMENT_DENSITY=1.24 FILAMENT_HEAT_CAPACITY=1.8

; ABS:
MPC_SET HEATER=extruder FILAMENT_DENSITY=1.05 FILAMENT_HEAT_CAPACITY=1.8

; ASA:
MPC_SET HEATER=extruder FILAMENT_DENSITY=1.07 FILAMENT_HEAT_CAPACITY=1.8

; PETG:
MPC_SET HEATER=extruder FILAMENT_DENSITY=1.27 FILAMENT_HEAT_CAPACITY=1.7
```

- **1-Line Revert:** Change `control: mpc` back to `control: pid` (your saved `pid_kp/ki/kd` block remains in `SAVE_CONFIG` or comments).

---

## 1B-2. Kalico Nonlinear Bowden PA (`recipr` / `tanh` + `time_offset`)

### First-Principles Derivation (`src/printsim/thermal/pressure_advance.py`)
Running `simulate_pressure_advance()` on `docs/dual_ouroboros_reference_spec.yaml` (`500 mm` PTFE `2.0 mm` ID Bowden tube + `50 mm` extruder path + `53.5 mm` Tricorn Long melt zone, `180°` bend) yields:

| Filament (@ Temp) | $Q_{\max}$ (mm³/s) | Total Compliance $C$ (µm/N) | Breakdown: Fil / Tube / Melt (µm/N) | Linear PA @ `30 mm³/s` (`secant` / `tangent`) | Bowden Slack (mm) | Stored Comp. @ `30 mm³/s` (mm) | Min Retraction Floor (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PLA** (`220 °C`) | `79.9` | **`183.8`** | `65.3` / `106.1` / `12.3` | `0.228 s` / `0.176 s` | `0.785` | `2.84` | `3.62` |
| **ABS** (`260 °C`) | `79.5` | **`228.1`** | `108.9` / `106.1` / `13.1` | `0.319 s` / `0.241 s` | `0.785` | `3.98` | `4.77` |
| **PETG** (`245 °C`) | `66.2` | **`227.8`** | `108.9` / `106.1` / `12.9` | `0.346 s` / `0.318 s` | `0.785` | `4.32` | `5.10` |

> **Why Nonlinear PA is mandatory on this Bowden build:** Because melt viscosity shear-thins, PLA's effective linear PA drops from **`0.478 s`** at `4 mm³/s` (seams/overhangs) to **`0.217 s`** at `40 mm³/s` (fast walls) — a **2.2× swing**. A single linear PA value either blobs seams or starves fast corners.

### Fitted Kalico `recipr` and `tanh` Starting Parameters
Kalico's `bleeding-edge-v2` advance models (`PrintDB: references/dynamics/nonlinear-pressure-advance-kalico`):
- **`recipr` (recommended by Kalico for independent low/high-speed tuning):** $A(v) = a_{\text{lin}}\,v + \frac{b\,v}{v + v_l}$
- **`tanh`:** $A(v) = a_{\text{lin}}\,v + b\,\tanh(v / v_l)$

> **Critical Bowden Extruder-Skip Guard (`v_l = 2.5 mm/s`):** Fitting the PrintSim curve unconstrained yields `v_l ≈ 0.5–1.0 mm/s`, which drives low-speed slope $A'(0) = a_{\text{lin}} + b/v_l$ to `0.73–2.19 s` — multiplying extruder acceleration demand by `4–8×` and skipping extruder steps at `40k–93k mm/s²`! Following Kalico's Bowden guideline, we constrain **`linearization_velocity = 2.5 mm/s`** and start **`pressure_advance_smooth_time = 0.030 s`** (raising to `0.040 s` if the extruder clicks on `40k+` corners). Note also that PrintSim's compliance is a **physical lower bound** (it excludes helical tube buckling and gear-tooth indentation), so real tuned `linear_advance` / `nonlinear_offset` may land `10–25%` higher.

| Filament (@ Temp) | Model | `linear_advance` ($a_{\text{lin}}$, s) | `nonlinear_offset` ($b$, mm) | `linearization_velocity` ($v_l$, mm/s) | Low-Speed Slope $A'(0)$ (s) | `smooth_time` (s) | `time_offset` (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PLA (`220 °C`)** | **`recipr`** *(rec.)* | **`0.170`** | **`1.09`** | **`2.5`** | `0.605` | `0.030` | `0.002` |
| **PLA (`220 °C`)** | `tanh` | `0.182` | `0.72` | `2.5` | `0.469` | `0.030` | `0.002` |
| **ABS (`260 °C`)** | **`recipr`** *(rec.)* | **`0.223`** | **`1.79`** | **`2.5`** | `0.937` | `0.035` | `0.002` |
| **ABS (`260 °C`)** | `tanh` | `0.244` | `1.17` | `2.5` | `0.711` | `0.035` | `0.002` |
| **PETG (`245 °C`)** | **`recipr`** *(rec.)* | **`0.274`** | **`1.40`** | **`2.5`** | `0.834` | `0.035` | `0.002` |
| **PETG (`245 °C`)** | `tanh` | `0.293` | `0.90` | `2.5` | `0.653` | `0.035` | `0.002` |

### Ready-to-Paste `printer.cfg` Diff (PLA Baseline)
```diff
 [extruder]
-pressure_advance: 0.220
-pressure_advance_smooth_time: 0.040
+pressure_advance_model: recipr         # Recommended by Kalico (or: tanh | linear)
+linear_advance: 0.170                  # High-speed slope a_lin (s) — PLA @ 220C start
+nonlinear_offset: 1.09                 # Saturating offset b (mm) — PLA @ 220C start
+linearization_velocity: 2.5            # Bowden-safe velocity scale v_l (mm/s)
+pressure_advance_smooth_time: 0.030    # Raise to 0.040 if extruder skips at 40k+ accel
+pressure_advance_time_offset: 0.002    # Tune last (+0.001..+0.004 s) for Bowden transport lag
```

### Per-Filament Slicer Start G-Code (`SET_PRESSURE_ADVANCE`)
```gcode
; PLA (220 C):
SET_PRESSURE_ADVANCE MODEL=recipr ADVANCE=0.170 OFFSET=1.09 VELOCITY=2.5 SMOOTH_TIME=0.030 TIME_OFFSET=0.002

; ABS (260 C):
SET_PRESSURE_ADVANCE MODEL=recipr ADVANCE=0.223 OFFSET=1.79 VELOCITY=2.5 SMOOTH_TIME=0.035 TIME_OFFSET=0.002

; PETG (245 C):
SET_PRESSURE_ADVANCE MODEL=recipr ADVANCE=0.274 OFFSET=1.40 VELOCITY=2.5 SMOOTH_TIME=0.035 TIME_OFFSET=0.002
```

- **Tuning Order:** (1) Dial `ADVANCE` (`a_lin`) on a fast `250–350 mm/s` corner tower, (2) dial `OFFSET` (`b`) on slow `30–60 mm/s` seams/overhangs, (3) dial `TIME_OFFSET` (`0.000 → 0.004 s` in `0.5 ms` steps) last to remove any residual asymmetric corner bulge/gap.
- **1-Line Revert:** Set `pressure_advance_model: linear` (and restore `pressure_advance: 0.220`).

---

## 2A. Impedance-Matched TMC4671 Velocity/Position PID (`140–180 Hz` on Stock `1,000-line` Encoders)

### Engineering Rationale (`DUAL_OUROBOROS_HOST_TABLE_SPEC.md` §8 & §11.3)
Your stock Ouroboros `ENCSTP` motors (`J_r = 8.2e-6 kg·m²`, `20T` pulley `r = 6.3662 mm`, `m_rot = 4 J_r / r² = 809.3 g`, `1,000-line / 4,000 counts/rev = 10.0 µm/cnt`) have a near-ideal `1.13:1` rotor-to-gantry inertia ratio against the `716.7 g` Y gantry (`Z_{0,y} = m_y \omega_y = 501 N·s/m`).

Cranking the TMC4671 velocity loop to `450–1,200 Hz` turns the motor into a rigid wall that reflects belt waves ($\zeta_{\text{eff}} \approx 0.05$) and amplifies `1,000-line` encoder quantization buzz. Tuning the velocity loop to **`140–180 Hz` (rotor-referenced)** matches the belt's characteristic wave impedance ($B_{\text{servo}} \approx 1.4\text{–}1.8 \times Z_{0,y}$), turning all 4 rotors into **passive, zero-mass electronic dampers** ($\zeta_{\text{eff}} \approx 0.16\text{–}0.20$) while cutting quantization ripple to `~206 mA` @ `160 Hz`.

> **Critical Inertia-Basis Conversion for `andrewmcgr/tmc-4671` (`TMC_TUNE_MOTION_PID`):**
> `andrewmcgr/tmc-4671`'s `_calc_velocity_pid` scales velocity P by **total inertia** $J_{\text{tot}} = J_r + J_L$, whereas `DUAL_OUROBOROS_HOST_TABLE_SPEC.md` §8 quotes $f_{\text{BW,vel}}$ on **rotor-only** inertia $J_r$. On 4× AWD Y (`m_y = 716.7 g`), reflected load inertia per motor is $J_L = (m_y / 4) r^2 = 7.26\times 10^{-6}\text{ kg}\cdot\text{m}^2$, so $J_{\text{tot}} / J_r = \mathbf{1.89}$.
> - If you run `TMC_TUNE_MOTION_PID` with **rotor-only inertia (`J_LOAD=0`)**, pass **`VELOCITY_BANDWIDTH=160`** (`140–180 Hz`).
> - If you run `TMC_TUNE_MOTION_PID` with **full reflected load inertia (`J_LOAD` set)**, divide by `1.89` and pass **`VELOCITY_BANDWIDTH=85`** (`74–95 Hz`) so you hit the **exact same physical damping** ($B_{\text{motor}} = 203\text{ N}\cdot\text{s/m}$, $B_{\text{total}} = 814\text{ N}\cdot\text{s/m} = 1.62 Z_{0,y}$)!

### Target Tuning Table (4× AWD Ouroboros `ENCSTP`, Stock `1,000-line` Encoders)

| Operating Point | Rotor-Ref $f_{\text{BW,vel}}$ | Total-Inertia-Ref $f_{\text{BW,vel}}$ | Position BW $f_{\text{BW,pos}}$ ($f_v/3.5$) | Total $B_{\text{servo}}$ ($/ Z_{0,y}$) | Per-Motor $K_v$ (mN·m·s/rad) | Sim. Ring (`0% / -5%`) | Sim. Quant. Buzz `|dIq|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Conservative / Quietest | `140 Hz` | `74 Hz` | `40 Hz` | `712 N·s/m` (`1.42×`) | `7.21` | `~3.8 / 3.2 µm` | `~175 mA` |
| **Sweet Spot (Recommended)** | **`160 Hz`** | **`85 Hz`** | **`46 Hz`** | **`814 N·s/m` (`1.62×`)** | **`8.24`** | **`2.46 / 1.44 µm`** | **`206 mA`** |
| Stiffer (Pre-`host_table` Tracking) | `180 Hz` | `95 Hz` | `51 Hz` | `915 N·s/m` (`1.83×`) | `9.27` | `~1.7 / 1.1 µm` | `~240 mA` |

### Step-by-Step Bring-Up on Stock Kalico + `andrewmcgr/tmc-4671`
1. **Record your current golden gains first:** Run `DUMP_TMC STEPPER=stepper_x` (and `y`, `x1`, `y1`) and save `foc_pid_velocity_p/i` and `foc_pid_position_p/i` into a comment block in `printer.cfg`.
2. **Verify no velocity LPF is active** (use TMC4671's hardware edge-period velocity meter; a `< 1 kHz` LPF adds `265 µs` phase lag and ruins damping):
   ```ini
   [tmc4671 stepper_x]          # Repeat identically for stepper_y, stepper_x1, stepper_y1
   foc_abn_decoder_ppr: 4000    # Stock Ouroboros ENCSTP: 1,000-line x 4 quadrature
   current_scale_ma_lsb: 1.272  # Ouroboros current sense scaling
   biquad_torque_frequency: 1200
   biquad_velocity_frequency: 0 # MANDATORY: 0 = bypass velocity LPF (avoid phase lag)
   biquad_position_frequency: 0
   ```
3. **Compute & stage impedance-matched gains via `TMC_TUNE_MOTION_PID`** (start at the `180 Hz` / `51 Hz` point on stock Kalico pre-`host_table` to keep tracking crisp, then test `160 Hz` / `46 Hz`):
   ```gcode
   ; Rotor-only inertia basis (if driver uses J_motor only):
   TMC_TUNE_MOTION_PID STEPPER=stepper_x  VELOCITY_BANDWIDTH=160 POSITION_BANDWIDTH=46
   TMC_TUNE_MOTION_PID STEPPER=stepper_y  VELOCITY_BANDWIDTH=160 POSITION_BANDWIDTH=46
   TMC_TUNE_MOTION_PID STEPPER=stepper_x1 VELOCITY_BANDWIDTH=160 POSITION_BANDWIDTH=46
   TMC_TUNE_MOTION_PID STEPPER=stepper_y1 VELOCITY_BANDWIDTH=160 POSITION_BANDWIDTH=46
   ; (If your tmc4671.py config includes load inertia J_load, use VELOCITY_BANDWIDTH=85 instead.)
   ```
4. **Verify on hardware:**
   - Listen at standstill: audible `1,000-line` FOC whine should be noticeably quieter than `450 Hz` defaults.
   - Run `TEST_RESONANCES AXIS=Y CHIPS=beacon NAME=p2a_160hz_y` — verify the `~111 Hz` Y belt peak widens and drops in amplitude (higher $\zeta_{\text{eff}}$) with no new low-frequency wobble.
   - Run a small `20 mm` ringing/corner test at `40k Y / 93k X`: confirm zero motor following-error faults. (On stock Kalico *before* Phase 3B `host_table`, keep a modest `foc_pid_velocity_i` / `foc_pid_position_i` as computed by `TMC_TUNE_MOTION_PID` so static/steady-state tracking stays tight; zeroing integrators waits until `host_table` `0x65`/`0x67` is active.)
5. **1-Line Revert:** Restore your commented golden `foc_pid_velocity_p/i` and `foc_pid_position_p/i` lines in `[tmc4671 stepper_*]` and `FIRMWARE_RESTART`.

---

# Part 3 — Phase 1C Prototype: Standalone `[cpap_lookahead]` Kalico Extra

## Design & Klipper/Kalico Motion-Queue Contract

### Problem
High-pressure CPAP blowers (e.g., WS7040 / 7040 brushless ESCs + `19 mm` hose) take **`~150–250 ms`** to spin up from idle (`0%` or `20%`) to full bridge/overhang pressure (`80–100%`). At `300–500 mm/s`, a `200 ms` delay means the nozzle travels **`60–100 mm`** *past* the start of an overhang or bridge before full cooling arrives.

### Why This Needs Zero Core Klipper C Edits
In stock Klipper/Kalico, `M106 S<0..255>` calls `fan.set_speed_from_command(value)`, which registers a callback via `toolhead.register_lookahead_callback(cb)`. When the lookahead queue flushes a move batch, Klipper invokes `cb(print_time)` with `print_time` typically **`0.25–0.50 s` ahead of the live MCU clock** (`mcu.estimated_print_time(reactor.monotonic())`).

`[cpap_lookahead]` intercepts `M106` / `M107` in pure host Python and schedules `fan.set_speed(t_sched, value)` at:
$$t_{\text{sched}} = \min\!\Big(t_{\text{cmd}},\; \max\!\big(t_{\text{now}} + \Delta t_{\text{margin}},\; t_{\text{last\_pwm}} + \Delta t_{\text{min\_step}},\; t_{\text{cmd}} - \Delta t_{\text{lead}}\big)\Big)$$

### Safety Invariants Guaranteed by Design
1. **Strict Monotonicity:** Never schedules a PWM update earlier than `last_pwm_time + min_step_time` (prevents `mcu_pwm` non-monotonic clock errors on rapid consecutive `M106` commands).
2. **No `Timer too close`:** Never schedules earlier than `mcu.estimated_print_time(now) + min_mcu_margin` (`25 ms` default).
3. **Asymmetric Lead Times:** Separate `spinup_lead_time` (`0.200 s` default) and `spindown_lead_time` (`0.050 s` default) because ESC coast-down dynamics differ from impeller spin-up.
4. **1-Line Revert / Runtime Toggle:** Commenting out `[cpap_lookahead]` removes the extra completely; at runtime, `SET_CPAP_LOOKAHEAD ENABLE=0` delegates directly to stock `M106` / `M107`.

---

## Drop-In Host Extra: `klippy/extras/cpap_lookahead.py`

Save this file to `~/klipper/klippy/extras/cpap_lookahead.py` (no C recompilation or MCU flash required; just `RESTART`):

```python
# Standalone CPAP fan lookahead pre-ramp extra for Kalico / Klipper
#
# Intercepts M106/M107 and pre-schedules part-cooling fan updates ahead of
# the commanded motion print_time using the host lookahead buffer (~250-500 ms).
# Zero edits to core Klipper C or MCU firmware; 1-line config toggle to disable.
#
# Config example (printer.cfg):
#   [cpap_lookahead]
#   fan: fan
#   spinup_lead_time: 0.200
#   spindown_lead_time: 0.050
#   min_mcu_margin: 0.025
#   min_step_time: 0.015
#   enabled: True

import logging


class CpapLookahead:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.reactor = self.printer.get_reactor()
        self.gcode = self.printer.lookup_object("gcode")

        self.fan_name = config.get("fan", "fan")
        self.spinup_lead_time = config.getfloat(
            "spinup_lead_time", 0.200, minval=0.0, maxval=0.500
        )
        self.spindown_lead_time = config.getfloat(
            "spindown_lead_time", 0.050, minval=0.0, maxval=0.500
        )
        self.min_mcu_margin = config.getfloat(
            "min_mcu_margin", 0.025, minval=0.005, maxval=0.100
        )
        self.min_step_time = config.getfloat(
            "min_step_time", 0.015, minval=0.005, maxval=0.100
        )
        self.enabled = config.getboolean("enabled", True)

        self.toolhead = None
        self.fan_obj = None
        self.fan = None
        self.mcu = None

        self._prev_m106 = None
        self._prev_m107 = None
        self._last_sched_time = 0.0
        self._last_speed = 0.0

        # Telemetry for QUERY_CPAP_LOOKAHEAD
        self._updates_total = 0
        self._updates_clamped = 0
        self._last_requested_lead_ms = 0.0
        self._last_achieved_lead_ms = 0.0

        self.printer.register_event_handler(
            "klippy:connect", self._handle_connect
        )
        self.gcode.register_command(
            "SET_CPAP_LOOKAHEAD",
            self.cmd_SET_CPAP_LOOKAHEAD,
            desc="Enable/disable or tune CPAP fan lookahead lead times",
        )
        self.gcode.register_command(
            "QUERY_CPAP_LOOKAHEAD",
            self.cmd_QUERY_CPAP_LOOKAHEAD,
            desc="Report CPAP lookahead status and achieved lead-time telemetry",
        )

    def _handle_connect(self):
        self.toolhead = self.printer.lookup_object("toolhead")
        self.fan_obj = self.printer.lookup_object(self.fan_name)
        # PrinterFan wraps the inner Fan helper at .fan
        self.fan = getattr(self.fan_obj, "fan", self.fan_obj)
        self.mcu = self.fan.mcu_fan.get_mcu()

        # Wrap existing M106 / M107 handlers cleanly (preserving stock fallback)
        self._prev_m106 = self.gcode.register_command("M106", None)
        self.gcode.register_command("M106", self.cmd_M106)
        self._prev_m107 = self.gcode.register_command("M107", None)
        self.gcode.register_command("M107", self.cmd_M107)
        logging.info(
            "cpap_lookahead: attached to '%s' (spinup=%.0fms, spindown=%.0fms)",
            self.fan_name,
            self.spinup_lead_time * 1000.0,
            self.spindown_lead_time * 1000.0,
        )

    def _schedule_fan_speed(self, value):
        value = max(0.0, min(1.0, float(value)))

        def _lookahead_cb(print_time):
            now_pt = self.mcu.estimated_print_time(self.reactor.monotonic())
            # Respect both our own last scheduled time and Fan's internal last_fan_time
            fan_last = getattr(self.fan, "last_fan_time", 0.0)
            earliest = max(
                now_pt + self.min_mcu_margin,
                self._last_sched_time + self.min_step_time,
                fan_last + self.min_step_time,
            )

            lead = (
                self.spinup_lead_time
                if value > self._last_speed
                else self.spindown_lead_time
            )
            desired = print_time - lead
            t_sched = max(earliest, desired)
            # Never push a fan change later than commanded unless earliest forces it
            if desired <= print_time:
                t_sched = min(t_sched, max(print_time, earliest))

            self._updates_total += 1
            if t_sched > desired + 1e-4:
                self._updates_clamped += 1
            self._last_requested_lead_ms = lead * 1000.0
            self._last_achieved_lead_ms = max(0.0, (print_time - t_sched) * 1000.0)

            self._last_sched_time = t_sched
            self._last_speed = value
            self.fan.set_speed(t_sched, value)

        self.toolhead.register_lookahead_callback(_lookahead_cb)

    def cmd_M106(self, gcmd):
        # Only intercept the primary fan (P0 or omitted); pass other P-indices through
        if (not self.enabled) or (gcmd.get_int("P", 0) != 0):
            if self._prev_m106 is not None:
                self._prev_m106(gcmd)
            return
        value = gcmd.get_float("S", 255.0, minval=0.0) / 255.0
        self._schedule_fan_speed(value)

    def cmd_M107(self, gcmd):
        if (not self.enabled) or (gcmd.get_int("P", 0) != 0):
            if self._prev_m107 is not None:
                self._prev_m107(gcmd)
            return
        self._schedule_fan_speed(0.0)

    def cmd_SET_CPAP_LOOKAHEAD(self, gcmd):
        if gcmd.get_int("ENABLE", None) is not None:
            self.enabled = bool(gcmd.get_int("ENABLE"))
        if gcmd.get_float("SPINUP_LEAD", None) is not None:
            self.spinup_lead_time = gcmd.get_float(
                "SPINUP_LEAD", minval=0.0, maxval=0.500
            )
        if gcmd.get_float("SPINDOWN_LEAD", None) is not None:
            self.spindown_lead_time = gcmd.get_float(
                "SPINDOWN_LEAD", minval=0.0, maxval=0.500
            )
        gcmd.respond_info(
            "cpap_lookahead: enabled=%s spinup=%.0fms spindown=%.0fms"
            % (
                self.enabled,
                self.spinup_lead_time * 1000.0,
                self.spindown_lead_time * 1000.0,
            )
        )

    def cmd_QUERY_CPAP_LOOKAHEAD(self, gcmd):
        gcmd.respond_info(
            "cpap_lookahead: enabled=%s updates=%d clamped=%d "
            "last_req=%.1fms last_achieved=%.1fms"
            % (
                self.enabled,
                self._updates_total,
                self._updates_clamped,
                self._last_requested_lead_ms,
                self._last_achieved_lead_ms,
            )
        )

    def get_status(self, eventtime):
        return {
            "enabled": self.enabled,
            "spinup_lead_time": self.spinup_lead_time,
            "spindown_lead_time": self.spindown_lead_time,
            "updates_total": self._updates_total,
            "updates_clamped": self._updates_clamped,
            "last_achieved_lead_ms": round(self._last_achieved_lead_ms, 1),
        }


def load_config(config):
    return CpapLookahead(config)
```

### Ready-to-Paste `printer.cfg` Section (1-Line Toggle)
```ini
[cpap_lookahead]
fan: fan
spinup_lead_time: 0.200        # 200 ms CPAP ESC + impeller spin-up pre-ramp
spindown_lead_time: 0.050      # 50 ms spin-down lead
min_mcu_margin: 0.025          # Safety margin above live MCU clock
min_step_time: 0.015           # Minimum spacing between consecutive PWM writes
enabled: True
```

### Bench Verification Procedure (5 Minutes, Cold Hotend)
1. **Dry-run motion + fan ramp check:**
   ```gcode
   G28
   G0 X50 Y150 Z50 F18000
   M106 S51                    ; 20% idle keep-alive
   G4 P1000
   G1 X250 F18000              ; 667 ms move -> fills lookahead buffer
   M106 S255                   ; Should trigger ~200 ms BEFORE X=250!
   G1 X50 F18000
   M106 S51
   G4 P500
   QUERY_CPAP_LOOKAHEAD
   ```
2. **Pass Criteria:**
   - `QUERY_CPAP_LOOKAHEAD` reports `last_achieved=200.0ms` (or `>= 180 ms` during continuous printing) and `clamped=0` on normal bridge transitions, with zero `Timer too close` MCU faults.
   - Visually/audibly confirm the CPAP blower ramps up just *before* the toolhead reaches `X=250` rather than after.
3. **1-Line Revert:** Run `SET_CPAP_LOOKAHEAD ENABLE=0` mid-session, or comment out `[cpap_lookahead]` in `printer.cfg` and `RESTART`.

---

# Part 4 — Phases 2B / 3A / 4A / 4B / 4D / 5A / 5B: Ready-to-Paste Kalico Config & OrcaSlicer Pack

All modules below are already implemented and tested in the sibling Kalico repository (`../kalico`, branch `feat/awd-equalizer-and-flatness`). Enable them **one layer at a time** — every block reverts cleanly in 1 line.

## 4.1 Phase 2B — Convex High-Damping Asymmetric Smoother (`shaper_defs.py` + `convex_smoother.py`)
1. **Drop-in runtime presets (zero SciPy required at runtime):**
   - **Pre-`host_table` (host-only, `0.90 T` NN, unlocks `~60k Y` at `160–180 Hz` FOC):**
     ```ini
     [input_shaper]
     shaper_type_y: smooth_convex
     shaper_freq_y: 114.6
     damping_ratio_y: 0.18
     ```
   - **With `host_table` + `belt_inverse_mode: kelvin_voigt` (`0.55 T` NN or `0.65 T` signed, unlocks `~80k Y`):**
     ```ini
     [input_shaper]
     shaper_type_y: smooth_convex_kv          # or: smooth_convex_kv_signed
     shaper_freq_y: 114.6
     damping_ratio_y: 0.18
     ```
2. **Offline custom ADXL/FRF fit (optional):**
   ```bash
   python3 klippy/extras/convex_smoother.py \
     --mode kv_nn --freq 114.6 --damping 0.18 \
     --frf-csv /tmp/resonances_y_p2a_160hz_y.csv
   ```
   *(Prints a ready-to-paste `shaper_type_y: smoother` + `smooth_time_y` + `coeffs_y` block; no hard `216 Hz` notch by default.)*

## 4.2 Phases 3A + 4A + 4B — `host_table` Feedforward Toggles (`[tmc4671_sync]`)
Add these 3 independent 1-line toggles to your `[tmc4671_sync ...]` sections once Phase 3B `host_table` is live:
```ini
[tmc4671_sync belt_a]              # Repeat for belt_b
ff_source: host_table
belt_inverse_mode: kelvin_voigt    # Phase 3A: kelvin_voigt | ground_damped | off
awd_span_weighting: True           # Phase 4A: True | False (auto-infers bed bounds from kin.rails)
rail_friction_ff_n: 2.0            # Phase 4B: 0.0 to disable (start at 0.0 until Phase 5A measures real drag)
rail_friction_v0_mm_s: 5.0
```

## 4.3 Phase 4D — Feature-Aware Dynamic Accel (`[feature_accel]` + OrcaSlicer)
Keeps outer walls at `30–40k Y` (eliminating `500 mm` Bowden PA saturation from §6.2) while letting infill and travels run at `80k Y / 140k X`:
```ini
[feature_accel]
enabled: True
enable_shaper_switching: False     # Set True only after testing travel ZV cleanly
outer_wall_max_x_accel: 90000
outer_wall_max_y_accel: 35000      # Bowden PA sweet spot
inner_wall_max_x_accel: 110000
inner_wall_max_y_accel: 50000
top_surface_max_x_accel: 90000
top_surface_max_y_accel: 35000
sparse_infill_max_x_accel: 140000
sparse_infill_max_y_accel: 80000
solid_infill_max_x_accel: 120000
solid_infill_max_y_accel: 65000
travel_max_x_accel: 140000
travel_max_y_accel: 80000
# Optional (only when enable_shaper_switching: True):
# travel_shaper_type_y: zv
```
**OrcaSlicer → Printer Settings → Machine G-code → `Change extrusion role G-code`:**
```gcode
SET_PRINT_FEATURE FEATURE="[extrusion_role]"
```

## 4.4 Phases 5A + 5B — Read-Only Shadow Telemetry & Crash Guard (Zero Closed-Loop Risk)
Enable on Day 1 of bench bring-up — strictly read-only (`action: log`), zero write/pause authority:
```ini
[tmc4671_iq_logger]
enabled: True
max_samples: 60000
rotation_distance: 40.0

[tmc4671_crash_guard]
enabled: True
action: log                        # Shadow mode first! Promote to 'pause' only after multi-print soak logs
threshold_ma: 1200.0
duration_ms: 25.0
homing_grace_s: 0.15
```
**First-Print Diagnostic Workflow:**
```gcode
IQ_LOGGER_START
; ... run 20 mm test cube or speed benchy ...
IQ_LOGGER_STOP FILE=/tmp/iq_run1.csv
IQ_LOGGER_ANALYZE
CRASH_GUARD_STATUS
```
*(Or offline: `python3 klippy/extras/tmc4671_iq_logger.py /tmp/iq_run1.csv` — reports real `recommended_rail_friction_ff_n`, `(x, y)` rail drag hotspots, Phase 4C `50×/rev` cogging `GO/NO_GO`, and AWD differential `Iq` imbalance.)*

---

## Quick Rollback Reference

| Module | Instant 1-Line Revert |
| :--- | :--- |
| **Phase 0A Bed ADXL** | Comment out `[adxl345 bed_accel]` |
| **Phase 1A `limited_corexy`** | `kinematics: corexy` (comment out `max_x_accel` / `max_y_accel`) |
| **Phase 1B-1 Kalico `MPC`** | `control: pid` |
| **Phase 1B-2 Nonlinear PA** | `pressure_advance_model: linear` |
| **Phase 1C `[cpap_lookahead]`** | Comment out `[cpap_lookahead]` (or `SET_CPAP_LOOKAHEAD ENABLE=0`) |
| **Phase 2A `160 Hz` FOC PID** | Restore golden `foc_pid_velocity_p/i` & `foc_pid_position_p/i` |
| **Phase 2B `smooth_convex*`** | `shaper_type_y: smooth_mzv` |
| **Phase 3A `belt_inverse_mode`** | `belt_inverse_mode: ground_damped` (or `off`) |
| **Phase 4A `awd_span_weighting`** | `awd_span_weighting: False` |
| **Phase 4B `rail_friction_ff_n`** | `rail_friction_ff_n: 0.0` |
| **Phase 4D `[feature_accel]`** | Comment out `[feature_accel]` (or `FEATURE_ACCEL_DISABLE`) |
| **Phase 5A `[tmc4671_iq_logger]`** | Comment out `[tmc4671_iq_logger]` |
| **Phase 5B `[tmc4671_crash_guard]`** | Comment out `[tmc4671_crash_guard]` (or `CRASH_GUARD_DISABLE`) |

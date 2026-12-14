# Dual-Ouroboros + Kalico / FOCI / Serval — Modular, Fail-Safe Build Plan

> **Date:** 2026-12-02 · **Status:** Engineering Execution Plan (Companion to [DUAL_OUROBOROS_BELT_COUNTER_ROADMAP.md](DUAL_OUROBOROS_BELT_COUNTER_ROADMAP.md) & [DUAL_OUROBOROS_HOST_TABLE_SPEC.md](DUAL_OUROBOROS_HOST_TABLE_SPEC.md))  
> **Reference Printer Spec:** [dual_ouroboros_reference_spec.yaml](dual_ouroboros_reference_spec.yaml)  
> **Design Goal:** Order every upgrade by **ROI (Gain ÷ Effort)** while keeping each layer **independently toggleable and swappable**. If *any* module disappoints or misbehaves on real hardware, flipping **one config toggle** (or reverting one isolated module) cleanly drops you back to the previous working layer — never leaving the whole stack busted.

---

## 1. The Four Isolation Rules (Zero-Cascade Architecture)

Before touching any firmware, enforce four hard architectural boundaries:

1. **Always Keep a Golden Printable Baseline:** Keep stock Kalico + `andrewmcgr/tmc-4671` (proven on Ouroboros) as a tagged, untouched fallback branch and `printer.cfg` profile (`~39–42k Y / ~93–98k X` day-1 guaranteed). Never develop directly on your only bootable profile.
2. **Every Module Owns One Clean Contract:**
   - **Planner ↔ Shaper/Smoother:** Standard polynomial/FIR kernel table (so you can swap `smooth_mzv`, `smooth_flatness`, or a Convex High-Damping Smoother with 1 config line — zero planner changes).
   - **Host ↔ MCU (`host_table`):** Tiny 12-byte PWL knot contract `[dt_us, pos, vel_ff, iq_ff, flags]`. The host doesn't care whether the STM32H723 runs **C Klipper** or **Rust FOCI** — and disabling `host_table` falls straight back to `queue_step`.
   - **Feedforward Composition (`0x65`):** Every torque FF term is strictly additive (`iq_ff = iq_inertia + iq_span + iq_fric + iq_cogging`), each multiplied by an independent `0.0 / 1.0` enable flag.
3. **Measure Before Building:** Every medium/large lift is gated behind a cheap **PrintSim bake-off** or **hardware ADXL/ring measurement** so you never spend 2 weeks building a layer your machine doesn't need.
4. **Shadow Mode Before Closed Loop:** Any telemetry-driven feature (crash guard, online $I_q$ belt-creep RLS) ships in **log-only shadow mode** first and only gets write/pause authority after passing multi-print soak logs.

---

## 2. Ecosystem Prior Art Incorporated (Dec 2026 Survey)

- **Kalico (upstream + local `feat/awd-equalizer-and-flatness`):** Already ships `limited_corexy`, `MPC` heater control, Nonlinear PA (`tanh`/`recipr` + `time_offset`), `smooth_shapers`, `[belt_frequency_map]`, and `awd_equalizer`.
- **Serval (`github.com/dderg/kalico`):** Rust streaming motion fork of Kalico with **solid** $G^2$ clothoid `corner_deviation` (predicting corner miss *after* X/Y shapers via `rust/geometry/src/shaped_corner.rs`), cubic polynomial streaming (no `stepcompress`), generalized follower-axis Nonlinear PA, and composable `mode_inverse`. Key empirical finding: `dderg` implemented and **removed** `max_jerk` limiting (cost print time vs. a `~2 ms` `smooth_bell`). Gaps your work fills: no per-axis XY accel limits yet, fixed-frequency ground-damped `mode_inverse`, no TMC4671/AWD `host_table`.
- **FOCI (`foci.rs`, `github.com/foci-rs/foci`):** Open-source (MIT/Apache-2.0) Rust/RTIC Klipper/Kalico-compatible MCU firmware for TMC4671 boards (`ouroboros-fw` STM32H723ZG scaffold + `openffboard-fw` live on test rig), automated electrical/encoder commissioning, **`foci-trace` high-rate USB telemetry**, and `foci-tune` web tuner. Currently uses `queue_step` (no `host_table` `0x65`/`0x67` FF or cogging LUT yet); treated as a clean swappable MCU backend once `ouroboros-fw` production-v1 pins are verified.
- **Prunt / RRF `M970.3` / Marlin `FT_MOTION` / Prusa & Bambu:** Converged on fixed-time / direct coil-current streams (`host_table` already puts Ouroboros here), per-motor harmonic VFA cancellation (closed-loop TMC4671 `Iq` cogging LUT), and 0 g static 2D XY accuracy calibration plates (Bambu H2 Vision Encoder).

---

## 3. Modular Architecture & Blast-Radius Map

```mermaid
flowchart TD
    B0["Phase 0: Golden Baseline + Hardware Measurements"]

    subgraph T1["Track 1: Zero-Risk Stock Kalico (No MCU Changes)"]
        P1A["1A: limited_corexy (140k+ X / 50k+ Y)"]
        P1B["1B: Kalico MPC Heater + Nonlinear Bowden PA"]
        P1C["1C: CPAP Spin-Up Lookahead (Standalone Extra)"]
    end

    subgraph T2["Track 2: Host-Only Math and Kernels (1-Line Swap)"]
        P2A["2A: 5-Pt Physics-Shaped Belt Map"]
        P2B["2B: Convex High-Damping + Asymmetric Smoother"]
        P2C["2C: 1-Pole Causal Kelvin-Voigt Stretch Filter"]
    end

    subgraph T3["Track 3: TMC4671 MCU and FOC Drive (Swappable FW)"]
        P3A["3A: Impedance-Matched Vel BW 140-180 Hz (Config Only)"]
        P3B["3B: host_table 12-Byte PWL Bring-Up (C or Rust FOCI)"]
        P3C["3C: Optional FOCI.rs ouroboros-fw Migration"]
    end

    subgraph T4["Track 4: Additive host_table FF and Telemetry"]
        P4A["4A: Span-Weighted AWD tau_FF (x,y)"]
        P4B["4B: Rail Friction FF + Cogging/VFA LUT"]
        P4C["4C: Shadow-Mode Iq Crash Guard + Online RLS Drift"]
    end

    subgraph T5["Track 5: Optional Planner Upgrade (Gate on Bake-Off)"]
        P5A["5A: PrintSim Bake-Off (Convex Smoother vs Serval Clothoids)"]
        P5B["5B: Serval Clothoid corner_deviation OR Port shaped_corner"]
        P5C["5C: 2D A/B Belt-Space Shaping + Circle Pre-Expansion"]
    end

    B0 --> P1A
    B0 --> P1B
    B0 --> P1C
    B0 --> P2A
    B0 --> P3A
    B0 --> P5A

    P3A --> P3B
    P3C -. "Swappable MCU backend" .-> P3B
    P2A --> P2C
    P2B --> P3B
    P2C --> P3B

    P3B --> P4A
    P3B --> P4B
    P3B --> P4C
    P3C -. "foci-trace USB stream" .-> P4C

    P5A --> P5B
    P5B --> P5C
```

---

## 4. Phased Build Order (Exact Sequence, Gates & Fallbacks)

### Phase 0 — Zero-Code Hardware Ground-Truth & PrintSim Bake-Off *(1–2 days, \$0)*
- **0A. Frame Racking Reality Check (Hardware, 15 min):** Compare a bed-mounted ADXL against the toolhead/Beacon Rev H accelerometer to verify whether the simulated `73.9 Hz` `2020` open-front-portal mode reaches the nozzle.
- **0B. Real Bed Spread & Drift Check (Hardware, 1 hr + 1-week passive log):** Run `BELT_STRETCH_CALIBRATE MAP=1` on 3×3 and 5×5 grids (3 repeats) + daily `BELT_FREQUENCY_CHECK` logs across cold/heat-soaked prints.
- **0C. PrintSim Simulation Bake-Off (Software, 1–2 hrs):** Coupled 25 kHz TMC4671 + 2D CoreXY + Bowden PA comparison of **(i)** Baseline `KV 0.60 T` vs. **(ii)** Convex High-Damping Asymmetric Smoother (`2B`) vs. **(iii)** Serval-style post-shaper clothoid `corner_deviation` (`6A`) on `dual_ouroboros_reference_spec.yaml` (`3030` + stock `1,000-line` encoders).
- **Blast Radius:** Zero.
- **Exit Gate:** Real bed spread (`±X%`), frame mode verdict, and quantitative Go/No-Go on Phase 2B vs. Phase 6A.

### Phase 1 — Stock Kalico "Free Wins" & Thermal/Extrusion Foundation *(2–4 days, Zero MCU Risk)*
Runs on **proven stock Kalico + `andrewmcgr/tmc-4671`**, independent of `host_table`, FOCI, or Serval:
- **1A. Enable `limited_corexy` (`max_x_accel`, `max_y_accel`):** Unlocks `140k+ X` while keeping Y safe at `39–42k`. *Revert: `kinematics: corexy`.*
- **1B. Enable Kalico `MPC` Heater + Nonlinear Bowden PA (`tanh`/`recipr` + `time_offset`):** Eliminates `5–10 °C` Tricorn `75 mm³/s` melt dips and Bowden shear-thinning corner blobs. *Revert: `control: pid` / `linear` PA.*
- **1C. CPAP Spin-Up Lookahead (Standalone Kalico Extra):** Pre-schedules `M106` changes `~200 ms` ahead from the lookahead queue. *Revert: comment out `[cpap_lookahead]`.*

### Phase 2 — Impedance-Matched FOC Damping + Host-Only Smoother Upgrades *(3–5 days, Zero MCU Firmware Edits)*
- **2A. Tune TMC4671 Velocity Loop (`140–180 Hz` on stock `1,000-line` encoders):** Passive electronic rotor damping ($\zeta_{\text{eff}} \approx 0.16\text{–}0.20$) + lower quantization buzz. *Revert: restore `velocity_p` / `position_p`.*
- **2B. Convex-Optimized High-Damping ($\zeta \approx 0.18$) + Asymmetric (`-6% / +3%`) Smoother:** Host Python LP/SOCP script reading real ADXL FRF + $\zeta_{\text{eff}}$ and outputting a standard polynomial/FIR kernel (short window, protects against soft-belt creep, cheaply notches `216 Hz` 2nd mode). *Revert: `shaper_type_y: smooth_mzv`.*
- **2C. 5-Point Physics-Shaped Belt Map Generator:** Offline calibration helper fitting 4 compliance terms to 4 corners + center (`5×` faster than 25-point grid) writing standard `[belt_frequency_map]`. *Revert: paste back 5×5 grid.*

### Phase 3 — Dual-Ouroboros `host_table` Bring-Up + Kelvin-Voigt Inverse *(1–2 weeks, 1-Flag Fallback)*
- **3A. 1-Pole Causal Kelvin-Voigt Stretch Filter (Host):** Replaces ground-damped `smooth_flatness` stretch term ($\frac{2\zeta}{\omega_n}\dot{u} + u = a_L/\omega_n^2$), eliminating `+92 µm` shift and `4.6×` 45° shear. *Revert: `belt_inverse_mode: ground_damped | off`.*
- **3B. `host_table` 1–2 kHz Linear / Adaptive PWL on Ouroboros (STM32H723):** Keep `queue_step` intact alongside `host_table`; enforce safe empty-buffer ramp-down (zero `0x65`, hold `0x6B`, arrest via `160 Hz` velocity loop); verify `< 50 µs` inter-board USB clock sync. *Revert: `foc_ff_source: internal`.*
- **3C. Parallel / Optional Track — `FOCI.rs` (`ouroboros-fw`) Backend:** Swappable MCU backend once production-v1 pins are verified. Gives Rust/RTIC firmware, auto commissioning, `foci-tune`, and **`foci-trace`** USB streaming — with 30-second Katapult rollback to C Klipper.

### Phase 4 — Independent Additive `host_table` Feedforwards *(1–3 days each, Pick in Any Order)*
- **4A. Span-Weighted AWD `tau_FF(x, y)`** (`awd_span_weighting: true/false`) — `8×` less edge PID fight, `3.6×` less edge ringing.
- **4B. Rail Friction FF (`F_fric * tanh(v/v0)`)** (`rail_friction_ff_n: 0.0`) — erases circle quadrant glitches.
- **4C. Per-Motor Cogging & BEMF Harmonic LUT** (`cogging_lut_enable: true/false`) — closed-loop Phase Stepping in 25 kHz ISR to erase motor VFAs.
- **4D. Feature-Aware Dynamic Accel & Minimum-Time ZV Travels** — `100–140k Y` travels/infill + `10–15 µm` outer walls via slicer feature tags.

### Phase 5 — Telemetry, Crash Guard & Self-Calibration *(Always Shadow-Mode First)*
- **5A. Read-Only `Iq_meas − Iq_FF` Logger & Rail-Wear Map** (via `foci-trace` or bulk sensor).
- **5B. Live Nozzle-Strike Crash Guard** (`action: log` → soak → `action: pause`).
- **5C. Online $I_q$ Batch RLS Belt-Creep Auto-Trim** (shadow-mode vs. `BELT_FREQUENCY_CHECK`, gated by `±1.5%` deadband and `±8%` clamp).

### Phase 6 — Motion Planner Endgame *(Strictly Conditional on Phase 0C Bake-Off + Phase 4)*
- **6A. Serval Integration (`dderg/kalico`):** Either port `shaped_corner.rs` post-shaper corner budgeting + extruder-torque lookahead into Kalico (M), OR run Serval on a separate SD/worktree + add KV `mode_inverse`, `[belt_frequency_map]`, per-axis XY limits, and `host_table` bridge (L).
- **6B. 2D Belt-Space (A/B) Flatness + Small-Circle Curvature Pre-Expansion.**
- **6C. Optional 0 g Static 2D XY Accuracy Map** (Bambu Vision-Encoder style fiducial plate LUT).

---

## 5. Failure-Isolation Matrix

| If This Layer Fails / Underperforms | Instant 1-Action Rollback | What Still Keeps Working 100% |
|---|---|---|
| **FOCI.rs (`ouroboros-fw`)** isn't stable yet | Keep C Klipper + `andrewmcgr/tmc-4671` via Katapult | Everything in Phases 1–4 (+ Phase 5 via bulk-sensor stream) |
| **`host_table` USB streaming** hits clock skew/jitter | Set `foc_ff_source: internal` | `limited_corexy`, MPC, Nonlinear PA, CPAP lookahead, `160 Hz` FOC damping, Convex Smoother |
| **Convex High-Damping Smoother (2B)** rings on hardware | Set `shaper_type_y: smooth_mzv` | `host_table`, KV inverse, AWD span FF, all Phase 1 & 4 upgrades |
| **1-Pole KV Filter (3A)** has unexpected phase error | Set `belt_inverse_mode: off` | `host_table` inertia + span FF, `160 Hz` damping, stock/convex smoother |
| **Online $I_q$ RLS Auto-Trim (5C)** chases encoder buzz | Set `auto_trim: false` | Static 5-point physics belt map + read-only AWD tension & crash guard |
| **Cogging LUT (4C)** or **Friction FF (4B)** mis-calibrates | Set gain to `0.0` | Entire motion, smoother, and `host_table` stack untouched |
| **Serval (6A)** breaks a Klipper macro/plugin | Swap back to Kalico SD/branch | Full Kalico + Dual-Ouroboros stack from Phases 1–5 |

---

## 6. Phase 0C Simulation Bake-Off Results *(Simulated, Not Hardware-Verified)*

> **Verification Label:** **All numbers in §6 are simulated, not hardware-verified.**  
> **Machine Baseline (2026-12-02 `3030 + 9 mm @ 65 N` snapshot):** [dual_ouroboros_reference_spec.yaml](dual_ouroboros_reference_spec.yaml) with `frame.profile: extrusion_3030` and `9 mm` FG GT2 @ `65 N` (on 2026-12-03 the checked-in YAML was further updated to `gt2_10mm @ 80 N`). Live modal/kinematic extraction on that snapshot: `Y = 114.59 Hz`, $\zeta_y = 0.0657$, $m_y = 712.4\text{ g}$, stock MZV `41,800 mm/s²` @ `112.8 Hz`; `X = 180.63 Hz`, $\zeta_x = 0.1042$, $m_x = 203.6\text{ g}$, stock MZV `98,300 mm/s²`; `4×` Ouroboros `ENCSTP` $m_{\text{rot}} = 809.3\text{ g}$, `R = 1.2 Ω`, `L = 1.6 mH`, `3.54 A peak`, `44.2 V` usable bus; stock `1,000-line / 4,000-count` encoders = `10 µm/cnt`; `160–180 Hz` impedance-matched TMC4671 FOC; `2 kHz` linear `host_table`; `2.0 N` MGN9H Coulomb friction; `15 mA RMS` ADC noise; real `216 Hz / 8.3%` 2nd Y mode.

### 6.1 Head-to-Head 2D CoreXY Bake-Off: Baseline vs. Phase 2B Convex Smoother vs. Phase 6A Serval Clothoid

Evaluated at `300 mm/s` across all 5 fine-detail features (`square 20 mm`, `45° acute corner`, `notch 1 mm in a wall`, `staircase 0.5 mm`, `circle r 1.5 mm, 3 laps`) over belt frequency error `df ∈ {-5%, -3%, 0%, +3%, +5%}` (worst-case geometric error `max(stray, missed)` in `µm`, plus total path execution time in `ms` across all 5 features):

| Strategy (`180 Hz` FOC unless noted, `1,000-line`, `2.0 N` fric, `216 Hz / 8.3%`) | `Sq 20` (µm) | `45°` (µm) | `Notch 1` (µm) | `Stair 0.5` (µm) | `Circ 1.5` (µm) | **Worst `[-5..+5%]`** | **Total Time** (`Sq` / `Notch`) | Peak `Iq` / `Vq` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Stock `MZV` @ `41.8k`** *(anchor, no KV)* | `45.0` | `42.4` | `47.0` | `47.5` | `35.4` | **`47.5 µm`** | `1,045.5 ms` (`294.7` / `144.5`) | `0.79 A` / `20.9 V` |
| **1A. Baseline `KV 0.60 T` (`-1%`) @ `60k`** | `37.1` | `32.1` | `34.8` | `30.4` | `22.7` | `37.1 µm` | `991.5 ms` (`286.2` / `135.3`) | `1.12 A` / `21.2 V` |
| **1B. Baseline `KV 0.65 T` (`-1%`) @ `60k`** | `36.0` | `33.0` | `34.9` | `30.5` | `23.6` | `36.0 µm` | `991.5 ms` (`286.2` / `135.3`) | `1.06 A` / `20.6 V` |
| **1C. Baseline `KV 0.60 T` (`-1%`) @ `80k`** | `44.7` | `38.7` | `43.0` | `33.8` | `22.7` | `44.7 µm` | **`956.1 ms`** (`281.3` / `129.5`) | `1.03 A` / `20.4 V` |
| **1D. Baseline `KV 0.65 T` (`-1%`) @ `80k`** | `50.4` | `41.2` | `46.5` | `35.2` | `23.5` | `50.4 µm` | `956.1 ms` (`281.3` / `129.5`) | `1.01 A` / `20.8 V` |
| **1E. Baseline `KV 0.60 T` (`-1%`) @ `80k` (`160 Hz` FOC)** | `45.5` | `40.7` | `43.1` | `37.4` | `26.8` | `45.5 µm` | `956.1 ms` (`281.3` / `129.5`) | `1.01 A` / `19.4 V` |
| **2A. `2B-HostOnly` `0.90 T` (no KV) @ `60k`** | **`26.9`** | **`26.9`** | `36.8` | `39.1` | `21.5` | **`39.1 µm`** | `991.5 ms` (`286.2` / `135.3`) | `1.00 A` / `20.5 V` |
| **2B. `2B-Convex-KV` `0.55 T` NN (`-1.5%`) @ `60k`** | **`30.7`** | **`26.0`** | **`33.1`** | **`29.2`** | **`19.1`** | **`33.1 µm`** | `991.5 ms` (`286.2` / `135.3`) | `1.15 A` / `22.8 V` |
| **2C. `2B-Convex-KV` `0.55 T` NN (`-1.5%`) @ `80k`** | `41.7` | `34.0` | `39.5` | `33.9` | `20.3` | `41.7 µm` | **`956.1 ms`** (`281.3` / `129.5`) | `1.41 A` / `22.6 V` |
| **2D. `2B-Convex-KV` `0.65 T` SG (`-1.5%`) @ `80k`** | `41.3` | **`28.7`** | **`37.3`** | `36.7` | **`20.0`** | **`41.3 µm`** | **`956.1 ms`** (`281.3` / `129.5`) | `1.21 A` / `22.4 V` |
| **2E. `2B-Convex-KV` `0.65 T` Hard `216 Hz` Notch @ `80k`** | `54.6` | `42.5` | `51.5` | `49.9` | `32.7` | `54.6 µm` *(worse)* | `956.1 ms` (`281.3` / `129.5`) | `1.63 A` / `22.6 V` |
| **3A. `6A-Clothoid(20 µm)` + `KV 0.60 T` @ `80k`** | **`25.0`** | **`25.2`** | **`22.7`** | **`21.0`** | `27.6` | **`27.6 µm`** | `1,159.6 ms` (`303.0` / `168.3`) | `1.01 A` / `20.5 V` |
| **3B. `6A-Clothoid(25 µm)` + `KV 0.60 T` @ `80k`** | **`24.8`** | `26.5` | **`21.7`** | **`21.4`** | `32.1` | `32.1 µm` | `1,111.7 ms` (`298.8` / `162.1`) | `1.01 A` / `21.1 V` |
| **3C. `6A-Clothoid(35 µm)` + `KV 0.60 T` @ `100k`** | `28.8` | `29.6` | `24.4` | **`21.0`** | `36.3` | `36.3 µm` | `1,036.0 ms` (`291.9` / `152.8`) | `1.06 A` / `21.3 V` |
| **4. Combo `2B(0.55 T)` + `6A(30 µm)` @ `100k`** | `32.2` | `29.4` | **`21.9`** | `28.5` | `40.3` | `40.3 µm` | **`963.5 ms`** (`285.6` / `142.8`) | `1.34 A` / `23.3 V` |

#### Detailed `df` Sweep (`notch 1 mm`, `80k` vs. `41.8k` MZV) & Phase 4B Friction-FF Synergy

| Strategy (`notch 1 mm in a wall`, `180 Hz` FOC, `1,000-line`) | `df = -5%` | `df = -3%` | `df = 0%` | `df = +3%` | `df = +5%` | Soft Creep `[-6..-3%]` (all 5 feats) | Worst `[-5..+5%]` (all 5 feats) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock MZV @ 41.8k` (no FF) | `37.6 µm` | `41.1 µm` | `43.7 µm` | `44.2 µm` | `47.0 µm` | — | `47.5 µm` |
| `Baseline KV 0.60 T (-1%) @ 80k` (no fric FF) | `25.8 µm` | `25.6 µm` | `34.9 µm` | `38.9 µm` | `43.0 µm` | `28.5 µm` | `44.7 µm` |
| `2B-Convex-KV 0.65 T SG (-1.5%) @ 80k` (no fric FF) | **`17.7 µm`** | **`20.7 µm`** | `26.2 µm` | `32.1 µm` | `37.3 µm` | **`22.8 µm`** (`-20%`) | **`41.3 µm`** |
| `Baseline KV 0.60 T (-1%) @ 80k` **`+ Phase 4B Fric FF`** | `14.7 µm` | `21.8 µm` | `27.2 µm` | `30.7 µm` | `36.7 µm` | `22.9 µm` | `42.4 µm` |
| **`2B-Convex-KV 0.55 T NN (-1.5%) @ 80k` `+ Phase 4B Fric FF`** | **`14.1 µm`** | **`17.2 µm`** | **`21.0 µm`** | **`26.8 µm`** | **`33.2 µm`** | **`20.8 µm`** | **`34.7 µm`** |
| **`2B-Convex-KV 0.65 T SG (-1.5%) @ 80k` `+ Phase 4B Fric FF`** | **`13.9 µm`** | **`16.5 µm`** | **`20.4 µm`** | **`25.6 µm`** | **`31.2 µm`** | `25.6 µm` | **`32.9 µm`** (`-22%`) |
| `6A-Clothoid(25 µm) + KV 0.60 T @ 80k` (`a_c = 24k`) | `22.2 µm` | `22.8 µm` | `24.6 µm` | **`19.5 µm`** | **`21.7 µm`** | — | `32.1 µm` *(+16% time)* |

**Key Physics Findings from the Bake-Off:**
1. **Why Phase 2B Wins on Speed-Adjusted Accuracy:** Synthesizing a $C^2$ polynomial kernel via exact time-domain minimax LP directly on the coupled `180 Hz` FOC + KV belt plant shrinks the smoother's 2nd moment $\mu_2$ by **2–4×** (`0.20–0.38 ms²` vs. baseline sextic `0.78–0.91 ms²`) at **zero time penalty** (`956.1 ms @ 80k`) and safe electrical headroom (`1.21–1.41 A` = `34–40%` of `3.54 A`, `22.4–22.8 V` = `51%` of `44.2 V`). Even **without `host_table`/KV** (`2B-HostOnly 0.90 T`), exploiting impedance-matched `180 Hz` FOC damping reaches **`60k` (`1.44×` stock MZV) at `39.1 µm` (`< 47.5 µm` MZV)**. With `host_table` + Phase 4B friction FF (`2.0 N`), Phase 2B cuts `80k` worst-case error **`42.4 → 32.9 µm` (`-22%`)** and soft-belt creep error `[-6%, -3%]` by **`20–31%`**.
2. **Do NOT Force a Hard `216 Hz` Notch on `3030`:** On `extrusion_3030`, the `216 Hz / 8.3%` 2nd Y mode contributes only `~3.6 µm` at `80k`. Forcing a hard spectral null (`|W(216 Hz)| = 0.006`, row `2E`) inside `0.65 T` inflates $\mu_2$ `5×` (`0.38 → 2.06 ms²`) and makes worst-case error **32% worse** (`41.3 → 54.6 µm`). Let the smooth bell's natural roll-off handle `216 Hz`.
3. **Why Phase 6A Is a Precision Tool, Not a Speed Unlock:** Because `KV 0.60 T` + `180 Hz` FOC + Phase 2B already hold all 5 fine-detail features inside the stock MZV anchor (`32.9–41.3 < 47.5 µm`) at `80k`, Serval-style $G^2$ clothoid `corner_deviation` does **not** run faster at matched `35–41 µm` accuracy (`1,017–1,042 ms` vs. `956.1 ms`, `+6–9%` slower due to local corner throttling `a_c = 24–47k`). Its real value is **guaranteed sub-`25 µm` metrology-grade outer-wall corners** (`21.7–25.2 µm` on `square 20 mm`, `notch 1 mm`, `45°`, `staircase 0.5 mm`, at `+12–21%` time on corner-dense paths) — or combining `2B + 6A` (`963.5 ms` @ `100k` straight accel with `21.9 µm` on `notch 1 mm`).
4. **Unmodeled `2.0 N` Rail Friction Masks ~`8–10 µm` of Static Lag:** Adding Phase 4B `2.0 N` Coulomb friction FF (`use_friction_ff`) removes `8–10 µm` of inward corner sag across `df = 0..+5%` and unlocks the full `22%` Phase 2B advantage at `80k`.
5. **`160 Hz` vs. `180 Hz` FOC:** Dropping velocity BW to `160 Hz` (for quieter stock `1,000-line` encoder operation) adds only `0.8–3.8 µm` at `80k` (`44.7 → 45.5 µm` on baseline `0.60 T`), confirming `160–180 Hz` as a flat sweet spot.

---

### 6.2 Phase 1B Quantification: Bowden Nonlinear PA Lag & Extruder Demand (`50k–80k Y`)

Evaluated directly with `src/printsim/thermal/pressure_advance.py` on `dual_ouroboros_reference_spec.yaml` (`Tricorn Long`, `0.4 mm` nozzle, `75.3 mm³/s` PLA @ `215 °C`, `75.7 mm³/s` ABS @ `255 °C`, `0.45 × 0.20 mm` bead, realistic high-torque geared Bowden cap `e_vmax = 150 mm/s`, `e_amax = 10,000 mm/s²`):

#### Filament-Path Compliance & Nonlinear Shear-Thinning PA Curve

| Extruder Configuration | Total Compliance $C$ (`Fil` / `PTFE` / `Melt`) | `PA @ 4 mm³/s` | `PA @ 12 mm³/s` (secant / tan) | `PA @ 49 mm³/s` | `PA @ 75 mm³/s` | Bend Slack |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`500 mm` Bowden (spec, PLA 215 °C)** | **`183.7 µm/N`** (`65.3` / `106.1` / `12.2`) | `0.550 s` | `0.353 s` / `0.205 s` | **`0.241 s`** *(2.28× drop)* | `0.323 s` *(Graetz rise)* | `0.785 mm` |
| **`500 mm` Bowden (spec, ABS 255 °C)** | **`228.0 µm/N`** (`108.9` / `106.1` / `13.0`) | `0.834 s` | `0.507 s` / `0.273 s` | **`0.332 s`** *(2.51× drop)* | `0.399 s` | `0.785 mm` |
| `300 mm` Short Bowden (PLA 215 °C) | `117.5 µm/N` (`41.6` / `63.7` / `12.2`) | `0.351 s` | `0.226 s` / `0.131 s` | `0.154 s` | `0.206 s` | `0.785 mm` |
| `50 mm` Direct Drive (PLA 215 °C) | **`18.2 µm/N`** (`5.9` / `0.0` / `12.2`) | `0.054 s` | `0.035 s` / `0.020 s` | `0.024 s` | `0.032 s` | `0.000 mm` |

#### `90°` Corner Transient Demand & Blob/Gap Error (`PLA 215 °C`, `SCV = 5 mm/s`)

| Config & Print Speed | Y Accel | Uncapped `E_pk` (raw / `sm20`) | `E_acc` Demand (`sm20`) | Net Corner Blob: No PA | Linear PA (`@12`) | **Nonlinear PA (`sm20`, capped)** | Nonlinear PA (`sm10`, uncapped) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`500 mm` Bowden @ `300 mm/s` (`27 mm³/s`)** | `41.8k` | `1,111` / `147 mm/s` | `53,401 mm/s²` | `0.18 mm³` | `0.56 mm³` | **`0.38 mm³`** (`-32%` vs Lin) | `0.01 mm³` |
| **`500 mm` Bowden @ `300 mm/s` (`27 mm³/s`)** | `50.0k` | `1,326` / `134 mm/s` | `53,386 mm/s²` | `0.15 mm³` | `0.49 mm³` | **`0.32 mm³`** (`-35%` vs Lin) | `0.01 mm³` |
| **`500 mm` Bowden @ `300 mm/s` (`27 mm³/s`)** | `60.0k` | `1,489` / `116 mm/s` | `52,967 mm/s²` | `0.13 mm³` | `0.43 mm³` | **`0.26 mm³`** (`-40%` vs Lin) | `0.01 mm³` |
| **`500 mm` Bowden @ `300 mm/s` (`27 mm³/s`)** | `80.0k` | **`1,920`** / `90 mm/s` | `52,726 mm/s²` | `0.10 mm³` | `0.36 mm³` | **`0.17 mm³`** (`-53%` vs Lin) | `0.01 mm³` |
| **`500 mm` Bowden @ `500 mm/s` (`45 mm³/s`)** | `60.0k` | `1,562` / **`261 mm/s`** | **`84,560 mm/s²`** | `0.36 mm³` | `0.63 mm³` | `0.49 mm³` *(saturated)* | `0.01 mm³` |
| `300 mm` Short Bowden @ `300 mm/s` | `60.0k` | `952` / `77 mm/s` | `33,885 mm/s²` | `0.13 mm³` | `0.49 mm³` | **`0.17 mm³`** (`-65%` vs Lin) | `0.01 mm³` |
| `50 mm` Direct Drive @ `300 mm/s` | `80.0k` | `191` / **`18 mm/s`** | **`5,243 mm/s²`** | `0.08 mm³` | `0.05 mm³` | **`0.02 mm³`** *(never saturates)* | `0.01 mm³` |

**Critical Phase 1B Takeaway:** On a `500 mm` Bowden tube (`183.7 µm/N` — `58%` PTFE stretch, `10.1×` Direct Drive), Kalico Nonlinear PA (`tanh`/`recipr`) is **mandatory** (cuts linear shear-thinning over-advance blobs by `32–53%`). **However, above `50–60k Y` the Bowden extruder's acceleration saturation (`53–85k mm/s²` demand vs. `~10k mm/s²` hardware limit) and `20 ms` PA `smooth_time` (longer than the `7.4 ms` corner ramp at `80k`) dwarf `5–10 µm` of belt ringing by `> 20×` on outer walls.** Shortening the Bowden path (`500 → 300 mm`, stiffer `1.9 mm ID` PTFE) and keeping outer walls at `25–40k Y` while running `80k+` infill/travels (Phase 4D) directly resolves this — or switching to Direct Drive (`5.2k mm/s²` extruder demand, zero saturation).

---

### 6.3 Phase 1A Quantification: Real Print-Time Gain from `limited_corexy`

Simulated with exact Klipper/Kalico lookahead (`SCV = 5.0 mm/s`, `minimum_cruise_ratio = 0.5`, Tricorn Long `75.3 mm³/s` volumetric flow cap, Kalico `limited_corexy` ellipse bound `1 / hypot(dx/a_x, dy/a_y)` with box bound in parentheses):

| Benchmark Workload (`300–650 mm/s` print, `800 mm/s` travel) | Stock Sym `41.8k` (Accel % of time) | **`1A: 140k X / 41.8k Y`** *(Day-1 free)* | Sym `60k` | **`1A+3: 140k X / 60k Y`** | Sym `80k` | **`1A+3: 140k X / 80k Y`** | **`1A+3: 180k X / 80k Y`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Torture Cube (`40 mm`, X-infill)** *(66% X / 23% Y / 11% Diag)* | `103.6 s` (`30.8%`) | **`97.0 s` (`-6.3%`)** | `97.9 s` (`-5.5%`) | `94.2 s` (`-9.1%`) | `94.5 s` (`-8.8%`) | `92.3 s` (`-10.9%`) | **`91.7 s` (`-11.5%`)** |
| **2. Mixed Functional Part (`60×40 mm`, 45° infill, holes, notches)** *(24/15/60%)* | `156.4 s` (`36.2%`) | **`143.4 s` (`-8.3%`, box `-8.9%`)** | `145.6 s` (`-6.9%`) | `137.4 s` (`-12.2%`) | `138.8 s` (`-11.2%`) | `133.7 s` (`-14.5%`) | **`132.3 s` (`-15.4%`)** |
| **3. Fine-Detail Gyroid + Gears (`0.8–2.5 mm` segs)** *(49/2/49%)* | `221.4 s` (`62.5%`) | **`175.4 s` (`-20.8%`, box `-23.4%`)** | `190.0 s` (`-14.2%`) | `158.7 s` (`-28.3%`) | `168.8 s` (`-23.8%`) | `148.7 s` (`-32.8%`) | **`142.8 s` (`-35.5%`, box `-38.2%`)** |
| **4. Large Flat Plate (`200 mm`, 0/90 raster)** *(50/50/0%, flow-limited)* | `218.9 s` (`12.3%`) | `213.1 s` (`-2.6%`) | `214.2 s` (`-2.1%`) | `210.8 s` (`-3.7%`) | `211.4 s` (`-3.5%`) | `209.4 s` (`-4.4%`) | `208.7 s` (`-4.7%`) |

**Takeaway:** A single Day-1 config line (`limited_corexy` at `140k X / 41.8k Y`) beats symmetric `60k` on **every** workload (`-6.3%` to `-20.8%` print time). Raising Y to `60–80k` via Phase 2B/3 adds another `3–12%` on top (`-9.1%` to `-35.5%` cumulative), with the largest payoff on short-segment gyroid/detail parts and diminishing returns on large flow-limited plates.

---

### 6.4 Final Phase 0C Go / No-Go Recommendation

| Upgrade Track | Verdict | Rationale (Simulated, Not Hardware-Verified) |
| :--- | :---: | :--- |
| **Phase 1A (`limited_corexy` `140k+ X`)** | **IMMEDIATE GO** | `-6.3%` to `-20.8%` real print-time gain on Day 1 for 1 config line; outperforms symmetric `60k` everywhere. |
| **Phase 1B (Kalico Nonlinear PA + Short Bowden / Outer-Wall Accel Split)** | **IMMEDIATE GO** | Cuts `500 mm` Bowden corner blobs `32–53%`, AND exposes extruder accel saturation (`53–85k mm/s²` demand) as the #1 wall-quality bottleneck above `50–60k Y` — shorten Bowden tube (`500 → 300 mm` if possible) and pair with Phase 4D feature-aware accel. |
| **Phase 2B (Convex High-Damping Asymmetric Smoother — No Hard `216 Hz` Notch)** | **GO (Primary Track)** | **Highest ROI kernel upgrade.** Drops into Kalico's standard polynomial smoother contract with zero planner risk: achieves `60k` (`39.1 µm < 47.5 µm` MZV) *without* `host_table`, and with `host_table` + KV + Phase 4B friction FF cuts `80k` worst-case error **`-22%` (`42.4 → 32.9 µm`)** and soft-belt `-6%` creep error **`-20% to -31%`** at **zero print-time penalty** and `< 40%` current / `51%` bus voltage. Skip hard `216 Hz` notching on `3030`. |
| **Phase 4B (`2.0 N` Rail Friction FF)** | **PROMOTE TO EARLY PHASE 4 GO** | Removes `8–10 µm` of unmodeled static corner sag on `square 20 mm` / `notch 1 mm` and unlocks the full `22%` Phase 2B advantage at `80k`. |
| **Phase 6A (Serval $G^2$ Clothoid `corner_deviation`)** | **NO-GO for Speed / CONDITIONAL DEFER (Phase 6 Only)** | **Do not adopt to chase higher Y speed:** at matched `35–41 µm` accuracy, local corner throttling makes it `+6–9%` *slower* than Phase 2B @ `80k` while carrying large planner/fork blast radius. **Revisit strictly in Phase 6** only if (a) you specifically want **sub-`25 µm` metrology-grade outer-wall corners** (`21.7–25.2 µm` via `2B + 6A` combo), or (b) you want Serval's **extruder-accel lookahead** to protect the `500 mm` Bowden extruder automatically on corners. |

---

## 7. Implementation Status & Next-Session Handoff (Milestone Snapshot: 2026-12-02)

### Completed at 2026-12-02 Milestone
- [x] **Phase 0C — PrintSim Simulation Bake-Off (§6 above):** Complete (`docs/DUAL_OUROBOROS_MODULAR_BUILD_PLAN.md` §6; PrintSim `tests/test_kalico_usable_accel.py`: `43 passed, 1 skipped`). Settled Go/No-Go: **Phase 2B (Convex High-Damping Asymmetric Smoother, no hard `216 Hz` notch) = Primary GO**, **Phase 4B (`2.0 N` Rail Friction FF) = Promoted GO**, **Phase 6A (Serval clothoids) = Deferred to Phase 6**.
- [x] **Phase 0A/0B + Phase 1A/1B/2A Hardware Runbook & Config Pack:** Complete ([DUAL_OUROBOROS_PHASE1_KALICO_PACK.md](DUAL_OUROBOROS_PHASE1_KALICO_PACK.md)) — bed-vs-Beacon ADXL check, 3×3 vs. 5×5 `BELT_STRETCH_CALIBRATE`, 2-week `BELT_FREQUENCY_CHECK`, 1-line-revertible `limited_corexy` / `MPC` / Nonlinear Bowden PA / `140–180 Hz` TMC4671 PID configs.
- [x] **Phase 1C — Kalico `[cpap_lookahead]` Host Extra (Code + Tests):** Implemented in `../kalico/klippy/extras/cpap_lookahead.py` + `test/test_cpap_lookahead.py` (standalone, 1-line toggle, zero MCU edits).
- [x] **Phase 2B — Convex High-Damping ($\zeta_{\text{eff}} \approx 0.18$) + Asymmetric (`-6% / +3%`) Smoother (Code + Tests):** Implemented offline HiGHS LP/SOCP generator + CLI in `../kalico/klippy/extras/convex_smoother.py`, registered 3 pure-Python runtime presets (`smooth_convex`, `smooth_convex_kv`, `smooth_convex_kv_signed`) in `klippy/extras/shaper_defs.py` (no hard `216 Hz` notch by default, 1-line revert to `smooth_mzv`), + 13 unit/C-engine tests in `test/test_convex_smoother.py` (**`60 passed`** across `test_convex_smoother.py`, `test_smooth_flatness.py`, `test_usable_accel.py`, `test_belt_stretch_tools.py`, and `test_belt_ring_test.py`).
- [x] **Phase 2C — Kalico 5-Point Physics-Shaped Belt Map Fitter (Code + Tests):** Implemented in `../kalico/klippy/extras/belt_frequency_map.py` & `belt_ring_test.py` + `test/test_belt_frequency_map.py` & `test/test_belt_ring_test.py` (**`50 passed`** across `test_cpap_lookahead.py`, `test_belt_frequency_map.py`, and `test_belt_ring_test.py` via Kalico `.venv/bin/pytest --noconftest`).
- [x] **Phase 3A + 4A + 4B — `host_table` Feedforward Toggles (Code + Tests):** Implemented `belt_inverse_mode: ground_damped | kelvin_voigt | off` (exact ZOH 1-pole causal KV stretch filter with tick-grid `u_dot`/`u_ddot` differentiation), `awd_span_weighting: true | false` (complementary front/rear `w_i(x, y)` load-torque split), and `rail_friction_ff_n: 0.0` (`F_fric * tanh(v / v0)` additive `0x65` FF) in `../kalico/klippy/extras/tmc4671_ff_table.py` + `[tmc4671_sync]` config wiring in `klippy/extras/tmc4671_sync.py` + 16 host unit tests in `test/test_tmc4671_ff_table_phases.py` (end-to-end 25 kHz FOC sim verified: `2.51 µm` ring @ `50k`, `15.27 µm` worst-case @ `80k`, `2.5×` less edge PID fight).
- [x] **Phase 3B (Host-Compiled C-ISR Hardening) — `host_table` Empty-Buffer Safe Ramp-Down (`src/tmc4671_sync.c` + Tests):** Audited and hardened mid-move USB underrun in both `TMC_SYNC_MODE_FEEDFORWARD` and `TMC_SYNC_MODE_POSITION_EQUALIZER` to ramp `0x65` torque FF and `0x67` velocity FF monotonically to `0` over `TMC_SYNC_FF_UNDERRUN_RAMP_TICKS = 6` ticks (zero wire-protocol changes; immediate 1-tick zero preserved for fault/mode-drop exits; strict C99 `-Wall -Wextra -Werror` with and without `CONFIG_MACH_STM32H7`; `sim_awd_corexy.py --faults` 6/6 PASS).
- [x] **Phase 4C — Per-Motor Cogging & BEMF Harmonic LUT (Code + Tests):** Added `CoggingHarmonicLUT` + `parse_cogging_harmonics` in `../kalico/klippy/extras/tmc4671_ff_table.py`, wired `cogging_lut_enable` / `cogging_lut_gain` / `cogging_lut_harmonics` / `cogging_lut_follower_harmonics` in `tmc4671_sync.py` (accepting `tmc4671_iq_logger` output directly; bit-for-bit identical when disabled), + `test/test_tmc4671_cogging_lut.py` (verified in SIL: `41.5 → 17.0 mA` PID RMS, `2.44×` reduction).
- [x] **Phase 4D — Feature-Aware Dynamic Accel & Opt-In Travel ZV Shaper (Code + Tests):** Standalone `[feature_accel]` extra in `../kalico/klippy/extras/feature_accel.py` + `test/test_feature_accel.py` (`9 passed`) — Orca/Prusa/SuperSlicer/Cura tag normalization, `limited_corexy` X/Y accel overrides, hardware ceiling clamping, opt-in travel/infill ZV shaper switching with exact baseline smoother restore.
- [x] **Phase 5A — Read-Only `Iq_meas − Iq_FF` Residual Logger & Diagnostic CLI (Code + Tests):** Standalone shadow-mode `[tmc4671_iq_logger]` extra in `../kalico/klippy/extras/tmc4671_iq_logger.py` + `test/test_tmc4671_iq_logger.py` (`10 passed`) — zero write/pause authority, pure-Python rail Coulomb friction fit (`rail_friction_ff_n`), `(x, y)` drag hotspot map, 1×/2×/4×/50×/rev cogging harmonic Phase 4C Go/No-Go, and AWD differential `Iq` imbalance.
- [x] **Phase 5B — Shadow-Mode Nozzle-Strike Crash Guard (Code + Tests):** Standalone `[tmc4671_crash_guard]` extra in `../kalico/klippy/extras/tmc4671_crash_guard.py` + `test/test_tmc4671_crash_guard.py` (`10 passed`) — defaults strictly to `action: log` (shadow mode), sustained `|Iq_meas − Iq_FF| >= 1200 mA` for `>= 25 ms` debounce, homing + idle suppression, optional `pause` / `emergency_stop` after soak-testing.
- [x] **Phase 5C — Shadow-Mode Online `Iq` RLS Belt-Creep Estimator (Code + Tests):** Standalone `[tmc4671_rls_drift]` extra in `../kalico/klippy/extras/tmc4671_rls_drift.py` + `test/test_tmc4671_rls_drift.py` (`12 passed`) — pure-Python 3-parameter RLS (`[df_frac, fric_ma, bias_ma]`, `auto_trim: False` default, `±1.5%` deadband, `±8.0%` clamp; verified in SIL: `-4.97%` recovered for planted `-5.0%`).
- [x] **PrintSim Kalico SIL/FIL Virtual Bench (`src/printsim/sil/`):** 13-scenario end-to-end virtual bench + 5 advanced multiphysics suites (`86 passed` at the 2026-12-02 milestone). **Post-Dec-2 expansions** added live closed-loop UDS **Virtual MCU** (`virtual_mcu.py`, `printsim virtual-printer`), compiled **MCU C-core FIL** (`mcu_c_fil.py`), 3D multi-firmware adapters (`plant_3d.py`, `firmware_adapter.py`, `printsim sil-compare-fw`), 3D **Virtual Print & Replay Bundles** (`virtual_print_3d.py`, `replay_bundle.py`, `printsim virtual-print`, `printsim sil-replay`), 10-job **Planner A/B Pareto Gate** (`planner_ab_bench.py`), **Serval SIL** (`serval_bench.py`, `printsim sil-serval`), and paired **Firmware Lab / Research** (`firmware_lab.py`, `firmware_research.py`, `printsim firmware-lab`, `printsim firmware-research`) — see [`KLIPPER_KALICO_SIL_AGENT_GUIDE.md`](KLIPPER_KALICO_SIL_AGENT_GUIDE.md), [`SERVAL_SIL_DEV_GUIDE.md`](SERVAL_SIL_DEV_GUIDE.md), and [`firmware_research.md`](firmware_research.md).

### Ready for Hardware Bench Bring-Up
All Phases `1C`, `2B`, `2C`, `3A`, `3B (C-ISR)`, `4A`, `4B`, `4C`, `4D`, `5A`, `5B`, and `5C` are implemented, unit-tested (**`282 passed`** in Kalico), and verified end-to-end in PrintSim's 13-scenario SIL/FIL virtual bench (**13/13 PASS**).

### Simulated Phase 0A/0B Hardware Reality Matrix (`printsim sil --whatif`)
> **Verification Label:** **Simulated (not hardware-verified).** Generated by [synthetic_hw.py](../src/printsim/sil/synthetic_hw.py) synthesizing Klipper ADXL PSD CSVs (`parse_adxl_csv`), 5-point belt maps, Kalico `smooth_convex_kv` + KV inverse, Phase 5C `BeltDriftRLS`, and real `klippy.py` batch-mode config checks across 3 plausible physical outcomes:

| Hardware Reality | ADXL Peak Y / Frame | Spread / Creep | 60k Wall Err | 80k Wall Err | 100k Wall Err | Safe Y Accel | RLS Creep Fit | `klippy` Batch | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **best_stiff_3030** (`3030` + bolted panels) | `117.0` / `216.0 Hz` | `±3%` / `-2%` | `16.3 µm` | `21.3 µm` | `23.8 µm` | **`100k`** | `-1.97%` | `PASS` | GO @ 100k Y (`smooth_convex_kv` + KV + 5-pt map) |
| **nominal_2020_portal** (`2020` open-front portal) | `114.5` / `73.9 Hz` | `±5%` / `-4%` | `42.7 µm` | `46.9 µm` | `48.4 µm` | **`45k`** | `-3.97%` | `PASS` | Cap outer walls 35–45k Y; stiffen frame/joints + enable RLS auto-trim |
| **worst_loose_creep** (loose joints + high creep) | `62.0` / `62.0 Hz` | `±8%` / `-6%` | `69.9 µm` | `75.7 µm` | `80.1 µm` | **`45k`** | `-5.97%` | `PASS` | Cap outer walls 35–45k Y; stiffen frame/joints + enable RLS auto-trim |



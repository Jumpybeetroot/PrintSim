# Dual-Ouroboros FOC & Belt-Counter Hardware/Software Roadmap

> **Purpose:** Self-contained engineering summary and agent handoff document covering stepper selection for a 4-channel **Dual-Ouroboros (TMC4671 48 V FOC)** machine, belt-stretch & toolhead tracking methods, PrintSim-simulated print-quality acceleration targets, and the PrintSim codebase hooks added so any future agent can resume immediately.
>
> **Date:** 2026-12-02 · **Status:** Simulated in PrintSim (physics + Kalico `kalico_usable_accel.py`). **Every acceleration and frequency figure in this document is a simulation output; none has been measured on hardware.** Read §6 (Known Gaps) before quoting the upgrade figures.

---

## 1. Reference Target Machine (Live Studio Spec Snapshot)

**Reference spec: [`docs/dual_ouroboros_reference_spec.yaml`](dual_ouroboros_reference_spec.yaml)** (`Siboor Voron Trident June CNC AWD (300)`). **Snapshot note:** Sections 1, 4, 7, and 8 below were simulated on the **2026-12-02 pre-reinforcement snapshot** of that file (`extrusion_2020` frame, `gt2_9mm` belts @ `65 N`); on 2026-12-03 `docs/dual_ouroboros_reference_spec.yaml` was updated to the reinforced `extrusion_3030` + `gt2_10mm` @ `80 N` build recommended in §8.3. Every §1, §4 and §7 number below reflects the 2026-12-02 snapshot (`2020` / `9 mm @ 65 N`), re-run after PrintSim's bed-spread default moved to ±5% (§4 Bed-Spread Sensitivity). (Studio's own panel evaluated slightly differently, e.g. a 73.2 Hz fundamental and 172.37 Hz X.)

| Subsystem | Configuration |
| :--- | :--- |
| **Architecture & Frame** | 300 mm AWD CoreXY · 460 × 460 × 500 mm 2020 Al 6063-T5 · **5.0 mm bolted structural Al 5052 panels** |
| **Gantry** | `monolith_ldo_cnc_awd` (Al 6061-T6 brackets) · `cf_tube_20x20_carbonara` CF X-beam · Double-shear 20T pulleys |
| **Rails** | X: MGN12H (front) · Y: MGN9H (inner) · ZA preload |
| **Belts** | **GT2 9 mm fiberglass** @ 65 N pretension (20T pulleys) |
| **Motors & Drives** | **4× Isik's Tech Ouroboros** (`ENCSTP`, 48 mm, 1.8°, 1000 PPR optical encoder, 2.5 A, 1.2 Ω, 1.6 mH, 0.55 N·m, Class B) on **Dual Ouroboros 48 V FOC** (`drive_type: foc_servo`, `foc_ff_source: internal`, no belt map) |
| **Toolhead & Hotend** | **Microwaved Bowden SLM (CPAP + Beacon)** — **130 g**, Al 6061-T6 mount (`internal_k = 5340 N/mm`) · **Tricorn Long 120 W** (75.3 mm³/s max flow) |

### Baseline Performance (Stock MZV, Internal FOC FF, No Map)
Re-run from the reference spec on 2026-12-02 (`evaluate_printer`, bed centre): fundamental 73.87 Hz, X 172.47 Hz / 89,700 mm/s², Y 111.21 Hz / 39,300 mm/s², compliance shares as below.
- **X-Axis:** `172.5 Hz` · **89,700 mm/s²** stock MZV · Compliance share: `motor 36.6%`, `belt 34.1%`, `frame 26.8%`, `bracket 2.5%` · **No 2nd-mode pitch-whip cap** (130 g CNC SLM toolhead is already stiff).
- **Y-Axis (Bottleneck):** `111.2 Hz` · **39,300 mm/s²** stock MZV · Compliance share: **`belt 64.3%`**, `motor 21.4%`, `frame 10.3%`, `bracket 4.0%`.
- **Motor & Thermal Headroom:** Motor accel limits **278.6k X / 185.3k Y mm/s²**, top speed **1,358 mm/s**, hotend flow **75.3 mm³/s** — neither motors nor hotend are limiting.
- **Low structural mode (`73.9 Hz` global fundamental / `78.5 Hz` X structural):** Mode 1 is **whole-frame X racking** (`73.87 Hz`, `area=frame`), well below the X drive/belt mode (`201.56 Hz`) and the X shaper frequency (`172.5 Hz`).
  - **Hypothesis, not verified:** the model weights the drive mode more heavily in the nozzle-to-bed response, so the racking mode does not set `shaper_x`.
  - **Why it is not settled:** the frame's reaction force comes from the whole X moving mass (toolhead plus X carriage), not only the 130 g toolhead, and a `26.8%` frame compliance share on X is not small.
  - **Hardware check:** compare a bed-mounted and a toolhead-mounted ADXL. If a ~74 Hz peak appears between nozzle and bed, the X shaper and acceleration figures here are optimistic. *(In PrintSim, adding `front_brace: cnc_portal_frame` (`108.4 Hz`) or `top_brace: cnc_halo_ring` (`100.5 Hz`) on 2020, or upgrading `frame.profile` to `extrusion_3030` (`111.2 Hz` fundamental, `116.0 Hz` Y belt mode), eliminates this open-front-portal racking mode; see §8.3.)*

---

## 2. Stepper Selection for Dual Ouroboros (48 V TMC4671 FOC)

Each **Ouroboros** board provides 2× TMC4671 FOC channels, requiring an **incremental ABZ encoder** on every motor shaft: high-resolution optical (1000–4000 PPR), or a magnetic encoder used through its ABZ output. The TMC4671 Klipper plugin lists ABZ/AB and digital Hall encoders only, not SPI magnetic encoders. Integrated FOC servos (e.g., JMC iHSV57, WD DRIVE STP-42-47-60) have built-in drivers and do **not** pair with Ouroboros.

> **Board ratings (verified HTTP 200 on `docs.isiks.tech/ouroboros/` 2026-12-02):** **24–48 V DC** input, up to **15 A peak per motor (30 A total)**, STM32H723 MCU (USB-C), 2× TMC4671 controllers (stepper or BLDC), optical (ABZ) / Hall / analog encoder inputs, 2× endstop inputs + STATUS outputs for sensorless homing, built-in brake resistors, MOSFET temperature sensors, CNC-milled anodized heatsink, and CAN/UART/SPI/GPIO expansion header. Every NEMA 17 motor below is limited by its own winding rating, not the board's peak current.
> - **Still not published:** continuous per-channel RMS current rating (not listed on the overview or wiring pages).
> - **Encoders:** Isik's Tech's wiring page explicitly recommends **AB or ABZ optical encoders** ("Hall effect encoders are known to not work as well"); the `andrewmcgr/tmc-4671` Klipper plugin (beta) lists ABZ/AB incremental and digital Hall encoders.
> - **Current setting:** in that plugin, `run_current` is total **peak** current, at most 1.4× the motor's rated current.

### PrintSim 48 V FOC AWD Comparison (300 mm Monolith AWD, 20T Pulleys)

> **Different machine from §1.** This table was evaluated on **`examples/voron_monolith_awd.yaml`** (with `drive_type: foc_servo`, `supply_voltage_v: 48.0`, `20T` pulleys), not on the §1 Trident. Its motor-limit and usable-accel figures are therefore **not comparable** with §1 (for example, the Ouroboros row reads 94.6k / 27.7k here versus 185.3k / 39.3k on the §1 machine). Use it to rank motors against each other on that reference AWD spec.

| Tier | Motor (`STEPPER_CATALOG`) | Specs (Class / $T$ / $I$ / $R$ / $L$) | Encoder | Motor-Lim Accel | Shaper Usable Accel | Max Speed (48 V) | Est. Winding Temp / Class Limit (25 °C amb) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Best Electricals (DIY Enc)** | **Excit3D Max** (`excit3d_max`) | **Class H** · 0.56 N·m · 4.0 A · **0.45 Ω · 0.6 mH** | Needs rear-shaft + enc | 117.6k | 29.3k | **2,135 mm/s** | 88 / 180 °C |
| **Best Turnkey Drop-In** | **Isik's Tech Ouroboros** (`isik_ouroboros`) | Class B · 0.55 N·m · 2.5 A · 1.20 Ω · 1.6 mH | **Factory 1000 PPR optical** | 94.6k | 27.7k | 1,358 mm/s | 66 / 130 °C |
| **Best Heavy-Gantry Torque** | **Kraken Motor V2** (`kraken_motor_v2`, 60 mm body) | **Class H** · **0.80 N·m** · 3.0 A · 1.00 Ω · 1.6 mH | Needs rear-shaft + enc | 112.2k | 29.9k | 1,121 mm/s | 81 / 180 °C |
| **High-Speed Runner-Up** | **LDO 42STH48-2804AH** (`ldo_2804ah`) | **Class H** · 0.42 N·m · 2.8 A · 0.70 Ω · **0.6 mH** | Needs rear-shaft + enc | 70.0k | 26.3k | **1,992 mm/s** | 54 / 180 °C |
| **Balanced DIY + Enc** | **LDO 42STH48-2504AH** (`ldo_2504ah`) | **Class H** · 0.55 N·m · 2.5 A · 1.20 Ω · 1.5 mH | Needs rear-shaft + enc | 103.7k | 28.3k | 1,358 mm/s | 78 / 180 °C |
| **Factory High-Res (Slower)** | **Nanotec SC4118L1804-ENO05K** (`nanotec_sc4118l1804_eno05k`) | Class B · 0.50 N·m · 1.8 A · 1.75 Ω · 3.3 mH | **Factory 4000 CPR optical** | 60.8k | 27.2k | 1,074 mm/s | 67 / 130 °C |

### FOC Motor Rules
- **Prefer 1.8° (50 pole pairs) over 0.9° (100 pole pairs):** Half the electrical frequency at a given RPM, higher torque, and half the electrical commutation error from encoder runout.
- **Keep 20T pulleys:** Optimal balance of EM stiffness, resolution, and speed across `16T–36T` sweeps.
- **Encoder resolution matters:** Low-res/eccentric encoders inject velocity-quantization torque noise ("FOC honk"), forcing lower velocity-loop bandwidth. Use $\ge 1000\text{ PPR}$ (4000 CPR) optical ABZ encoders, or a low-INL magnetic encoder through its ABZ output (SPI magnetic encoders are not among the TMC4671 plugin's listed encoder types).

---

## 3. Toolhead Location & Belt-Stretch Tracking Methods

1. **Why motor-shaft rotary encoders cannot be replaced by axis linear encoders:**
   - A 1.8° stepper has 50 electrical cycles/rev. A 20T GT2 pulley moves 40 mm/rev, so one electrical cycle is 0.8 mm of belt and **0.08 mm of belt stretch is 36° electrical error**. Under 20–30k mm/s² accel, belt stretch (0.05–0.25 mm) would corrupt FOC commutation (`PHI_E`) if the angle came from an axis scale. Commutation + inner current/velocity loops **must** stay collocated on the motor shafts.
2. **AWD Differential Encoder Telemetry (0 extra hardware on Dual Ouroboros):**
   - On 4-motor AWD FOC, both ends of each belt loop already have rotary encoders and TMC4671 torque current ($K_t I_q$).
   - **What it actually observes:** both motors on a loop are position-servoed to the same command, so the Front-vs-Rear angle difference measures the stretch of the belt span **between the two motors** plus each controller's tracking error. It does **not** directly observe the toolhead-side spans or toolhead position. The torque-share signal ($I_q$ front vs. rear) is the more direct measure of tension imbalance, creep and skip.
   - **Modelling status (updated 2026-12-02):** Split into its own `gantry.awd_diff_encoder_telemetry` flag (separate from `gantry.smart_idler_encoder`) with **0% assumed map-residual credit** until hardware logs (§7 idea 1 or 4) establish a measured value. (Step 2 / Step 4 in §4 below retain the earlier exploratory ±1.5% scenario for comparison; see "How each step is set".)
3. **Smart Idler Encoder Pod (for 2WD / Open-Loop printers, ~\$24):**
   - Swaps the two stationary front frame idlers (opposite the rear motors) for rotating 5 mm shafts + toothed 20T idlers + diametric magnets + MT6825/AS5048A PCBs. Gives 2WD/TMC5160 printers opposite-end belt-stretch & skip telemetry at 0 g moving mass. *(Not needed on 4-motor AWD FOC.)*
4. **Instrumented Load-Cell Belt Tensioner (~\$18, 0 g moving mass):**
   - Two 10 kg strain gauges + HX711/ADS1220 on the front idler tensioner blocks. Equalizes A/B tension to $\le 1\%$ (eliminating split double-peaks) and tracks creep/thermal drift.
   - **Modelling caveat:** PrintSim also caps the belt-map residual at 2.0% when this is fitted. Equalizing static A/B tension is a different effect from predicting how belt frequency varies across the bed; the mechanism behind that 2.0% cap is not yet established.
5. **Toolhead IMU + Motor Encoder Fusion (~0–5 g):**
   - Fusing low-frequency motor encoders with a high-rate toolhead IMU (ADXL345 / LIS2DW / ICM-42688P, sampled at 1–3.2 kHz) separates dynamic belt stretch from gantry whip and enables pre-print chirp FRF sweeps or future 4 kHz active damping.
6. **1–5 µm Linear Axis Encoders (~\$140, +20 g readhead/axis):**
   - Viable for **dual-loop outer position trim** ($\le \pm 1.2\%$ map error, removes belt pitch/eccentricity error) on **decoupled Cartesian / Box Cartesian FOC** (1:1 motor-to-axis). On **CoreXY**, the fixed transform $A = X + Y$, $B = X - Y$ lets each motor run its own outer loop from transformed scale readings, so a custom MIMO controller is not strictly required; PrintSim still credits CoreXY scales only as a calibration/telemetry layer ($\le \pm 2.0\%$).
   - **Bandwidth limit (either architecture):** an outer loop closed through the belt must stay well below the belt mode (111 Hz on Y here), so linear scales correct slow errors (stretch, pitch, eccentricity) but cannot remove ringing. Treat them as an accuracy upgrade, not an acceleration one (§7, idea 10).
7. **Bolt-On Den Hartog Tuned Mass Damper (TMD, ~\$8):**
   - 20–45 g brass/tungsten slug on a 3D-printed TPU flexure. Great for **killing a 2nd-mode pitch-whip cap** on printed toolheads (e.g., Monolith X with printed Archetype), **but hurts ultra-light stiff CNC toolheads** (like the 130 g Microwaved SLM) due to the mass penalty.
   - **Modelling caveat:** the added damping uses the Den Hartog peak-equivalent relation $\Delta\zeta = 0.5\sqrt{\mu/(2+\mu)}$ times a flat 0.70 tuning efficiency. A passive TMD is tuned to one frequency, while the CoreXY Y belt mode shifts across the bed; position-dependent detuning is not modelled.

---

## 4. Print-Quality-Preserving Upgrade Ladder (Target Machine, Simulated)

All expected accel figures maintain the **same corner-rounding and fine-detail ringing budget** as the **39.3k Y / 89.7k X** stock MZV baseline (under Step 1's FOC settings the budget comes from their own stock MZV, 39.2k Y / 91.1k X; see "Stock" under FOC settings below). The steps are **separate scenarios, not cumulative**: Step 3 does not include Step 2's sensors, and Step 5 builds on Step 2 (9 mm belts), not on Step 4.

| Upgrade Step | Y Accel (Bottleneck) | X Accel | Gain on Y vs. Stock | Certainty & Notes |
| :--- | :---: | :---: | :---: | :--- |
| **0. Current Baseline (Stock MZV, 9 mm)** | **39,300 mm/s²** | **89,700 mm/s²** | — | **Simulated baseline** (reproduced from the live Studio on 2026-12-02; not hardware-measured). `foc_ff_source=internal` caps Kalico stretch-comp kernels at ~0.7–0.9× of smooth_mzv |
| **1. Kalico Software Only** *(Host Table + Map + AWD Eq 2 Hz)* | **42.5k – 48.4k** *(±5% to ±3% map)* | **118.0k – 133.9k** | **+8% to +23%** | **Medium** — zero hardware, but `host_table` has been compiled for host test builds only and never run on a board; the belt map was tested as a library, not in a live Klipper. Strongly depends on the assumed bed spread (see below). The spec runs `servo_pos_bw_hz: 25`; the model gives the same Y (48.3k) at 50 Hz, so it does not enforce the earlier "≥ 50 Hz" requirement |
| **2. + AWD Diff Telemetry (0% credit) + Load-Cell (\$18, ±2.0%)** | **56,056 mm/s²** *(59,702 @ manual ±1.5%)* | **162,340 mm/s²** *(186,755 @ ±1.5%)* | **+43%** *(+52% @ ±1.5%)* | **Exploratory** — `awd_diff_encoder_telemetry` gives **0% assumed map credit** on current code; the gain comes entirely from `load_cell_tensioner`'s unsourced 2.0% cap (§6). Manual 1.5% shown in italics for comparison |
| **3. 12 mm Fiberglass GT2 (85 N) ± Kalico Map (±3%)** | **46.5k** stock / **57.1k** mapped | **96.6k** stock / **146.5k** mapped | **+18% stock / +45% mapped** | **High (stock) / Medium (mapped)** — the stock figure is pure mechanical belt stiffness and needs no new firmware; the mapped figure carries Step 1's firmware caveat |
| **4. 12 mm GT2 + AWD Diff Telemetry + Load-Cell (±2.0%)** | **66,452 mm/s²** *(70,459 @ manual ±1.5%)* | **178,740 mm/s²** *(203,565 @ ±1.5%)* | **+69%** *(+79% @ ±1.5%)* | **Exploratory** — same unsourced 2.0% load-cell cap as Step 2; likely ceiling before PA lag & cooling dominate |
| **5. [Next-Wave FW] Step 2 + `pin_rotor_ff` (unbuilt)** | **62,179 mm/s²** *(65,643 @ ±1.5%, 9 mm)* | **187,721 mm/s²** *(215,508 @ ±1.5%)* | **+58%** (+10.9% over Step 2) | **Exploratory** — software-only recoil cancellation (not yet built in Kalico); half its theoretical bound is credited |

**How each step is set** (all re-run from the reference spec on 2026-12-02 on current code; usable acceleration is `kalico_usable_accel.{x,y}.usable_accel_expected_mm_s2`, stock is `modal_fea.shaper_{x,y}.max_accel_mm_s2`):
- **Step 1** (= Studio "Built preset 1"): `kinematics.foc_ff_source: host_table`, `belt_freq_map: true`, `smoother_window_belt_periods: auto`, `awd_sync_mode: position_equalizer`, `awd_equalizer_bw_hz: 2.0`; `belt_freq_map_residual_spread_pct` 3 or 5.
- **Step 2:** Step 1 + `gantry.awd_diff_encoder_telemetry: true` (0% map credit) + `gantry.load_cell_tensioner: true` (caps map residual at ±2.0% → **56,056 Y / 162,340 X**). Setting `belt_freq_map_residual_spread_pct: 1.5` manually (simulating a measured 1.5% map without `smart_idler_encoder`'s 0.5× NL scale) gives **59,702 Y / 186,755 X**.
- **Step 3:** `gantry.belt.type: gt2_12mm`, `pretension_n: 85`, with or without Step 1.
- **Step 4:** Step 3 + Step 2's flags (**66,452 Y / 178,740 X** at ±2.0%; **70,459 Y / 203,565 X** at manual ±1.5%). **Step 5:** Step 2 + `kinematics.pin_rotor_ff: true` (**62,179 Y / 187,721 X** at ±2.0%; **65,643 Y / 215,508 X** at manual ±1.5%).
- **Re-run after the ±5% sync (2026-12-02):** every Y figure and every stock figure is unchanged.
  - In every step, Y with a map is set by the whole-chain figure, which sits below the fine-detail one (Step 1: 48,412 against 57,193, limited by corner rounding). The sync did not change the whole-chain figure on this spec.
  - In every step, X with a map is set by the fine-detail figure (Step 1: 133,917 against a whole-chain 145,851). That figure is now read from Kalico's ±5% tables as well as its ±12.3% ones, and X's ±4.0% workspace spread sits nearest the ±5% table.
  - So X figures with a map fell by 0.8% to 2.4% (most by 2.3–2.4%), and rose by 3% to 6% for Steps 2, 4 and 5.
- **"Stock" under FOC settings:** Step 1's settings shift the stock shaper slightly (Y 112.5 Hz / 39,200, X 175.8 Hz / 91,100). The "stock" columns of the §7 lever table (46.6k Y / 99.3k X for 12 mm belts) and the 63.8k steel-core figure in What to Skip use those settings; the as-built stock figures (39,300 / 89,700 here, 46,500 / 96,600 for 12 mm belts, 62,500 Y for steel core) do not.

### Bed-Spread Sensitivity (Affects Steps 1–5)

Usable acceleration with a map depends on how much the belt frequency varies across an unmapped bed (the "bed spread", `kinematics.belt_freq_bed_spread`). The reference spec uses `workspace`, which takes it from PrintSim's workspace frequency map: ±4.0% X / ±4.4% Y. That map is a structural-frequency heuristic, not a belt model (§7 idea 5). Re-running Step 1 with other spreads:

| Bed spread used | Source | Step 1 Y (±5% → ±3% map) | Step 1 X (±5% → ±3% map) |
| :--- | :--- | :---: | :---: |
| ±4.04% X / ±4.37% Y | `workspace` (spec default, 5×5 structural heuristic) | 42,454 → 48,412 | 117,974 → 133,917 |
| **±4.97% X / ±5.17% Y** | **`belt_span` (PrintSim 11×11 drive-stiffness grid; 21×21 gives 4.97/5.18%, 5×5 under-reads to 4.61/4.81% because the stiffest point sits at `u ≈ 0.23, v ≈ 0.95`)** | **40,807 → 51,195** | **102,305 → 135,830** |
| ±5% | `fixed`, PrintSim's `belt_freq_bed_spread_pct` default since 2026-12-02 (Kalico's local branch: 2026-11-30) | 40,729 → 50,568 | 101,941 → 135,830 |
| ±12.3% | `fixed`, the default until 2026-12-02 | 54,762 → 76,048 | 101,941 → 145,851 |

With the new ±5% default, a ±2% map gives Step 1 58,800 Y / 173,300 X. On X, the ±3% map figure climbs from 135,830 at ±5% and 138,199 at ±5.2% to 145,851 at ±6.4%, and stays there at ±12.3%: 145,851 is X's whole-chain figure, which caps the fine-detail one.

- A ±5% map adds almost nothing at any of these spreads except the old ±12.3%, so Step 1's lower bound is effectively "no map":
  - With the `workspace` spread (4.4% on Y) the map is wider than the bed spread, and at the new ±5% default it is the same width. Either way it is treated as not used.
  - On the `belt_span` spread (5.17% on Y, 11×11 grid) it is used, but is only slightly narrower than the bed spread.
  - Those lower bounds (40.7k–42.5k Y) sit 4–8% above stock. Almost all of that gain comes from the rest of Step 1, not from the map.
- A wider assumed spread raises the mapped figures, because the stock-MZV ringing budget the map is compared against is then looser. The ±3% map result swings from 48.4k (`workspace`) through 50.6k (new ±5% default) and 51.2k (`belt_span` 11×11) to 76.0k (old ±12.3% default) on Y depending on this one assumption. The new ±5% default and the `belt_span` model now agree to within 1.3%.
- **Default changed to ±5% (resolved 2026-12-02):** the old ±12.3% `fixed` default came from a belt-only estimate with shorter fixed runs and was described as a corner-to-centre shift, while the workspace spread is $(f_{max} - f_{min}) / (f_{max} + f_{min})$. On this spec, the belt-span model's corner-to-centre rise of +9.5–9.9% (full drive) to +12.5% (belt alone) is only ±5.0–6.4% in that form (§7 idea 5). Kalico moved its defaults to ±5% on 2026-11-30, on the local `feat/awd-equalizer-and-flatness` branch (710e9bb6). Its basis is PrintSim's belt-branch model for a generic 300 mm CoreXY: about ±3.5% AWD open-loop, ±4.4% AWD FOC with the rotor held, ±5.5% belt only and ±2% 2WD. That ±5.5% belt-only figure is for a different machine from this spec's ±6.4%. PrintSim followed on 2026-12-02 (`belt_freq_bed_spread_pct` 12.3 → 5.0, audit B-31). No measured bed map backs either figure.
- §7 idea 1's 5×5 measurement also measures the real bed spread, which settles this.

### What to Skip on This Specific Machine
Compared against the Step 1 mapped figures (134k X / 48.4k Y):
- **Skip Bolt-On TMD:** a 25 g TMD tuned to the belt mode (`tmd_target: belt_mode`) on this 130 g CNC toolhead drops accel (`X: 134k → 101k`, `Y: 48.4k → 41.2k`). Tuned to the second mode (`second_mode`, the target this spec sets; the schema default is `belt_mode`), the penalty is smaller (`X: 134k → 125k`, `Y: 48.4k → 46.3k`) but still a loss.
- **Skip MGN9 → MGN12 on Y:** Extra Y carriage block mass drops Y accel (`48.4k → 44.4k`).
- **Avoid 9 mm Steel-Core GT2 on 20T pulleys:** High simulated stiffness (`62.5k` stock as built, `63.8k` under Step 1's FOC settings, `76.8k` mapped), but steel cords fatigue-fracture on tight 20T bend radii (requires 30T–36T pulleys).

### Recommended Realistic Targets
- **Keep 9 mm belts:** **42,500–48,400 mm/s² on Y** (118k–134k on X) with `host_table` + `[belt_frequency_map]` + `AWD Equalizer (2 Hz)` (Step 1), on the spec's `workspace` bed spread; 40,800–51,200 on the `belt_span` (11×11) spread and 40,700–50,600 on the new ±5% default (see Bed-Spread Sensitivity). Adding the \$18 load-cell tensioner simulates to **56.1k Y** (Step 2, ±2.0% cap; **59.7k Y** at manual ±1.5%), but both figures are exploratory.
- **Upgrade to 12 mm fiberglass belts (85 N):** **~46,500 mm/s² on Y simulated on stock MZV** (no new firmware), **~57,100 mm/s² on Y** with the Kalico belt map (Step 3), and **66.5k Y** with the load-cell cap (**70.5k Y** at manual ±1.5%; Step 4, exploratory).

---

## 5. PrintSim Implementation Map (For Future Agents)

All bolt-on belt-counter upgrades are implemented as first-class fields, physics models, BOM items, tests, and Studio UI controls:

### Schema Fields (`src/printsim/schema/printer.py`)
- `gantry.smart_idler_encoder: bool = False` — Smart Idler pod for **2WD/open-loop** builds only (exploratory 1.5% map cap, 0.5× large-deflection scale; ignored on 4-motor AWD FOC).
- `gantry.awd_diff_encoder_telemetry: bool = False` — Separate software-only flag for **4-motor AWD FOC** (\$0 hardware, 0 g moving mass, **0% assumed map-residual credit** until measured).
- `gantry.load_cell_tensioner: bool = False` — Caps `PrinterSpec.effective_belt_tension_mismatch_pct` at `<= 1.0%` and caps map residual at `<= 2.0%`.
- `gantry.linear_axis_encoders: bool = False` — Adds +20 g moving readhead mass per axis (45 g/axis total kit in BOM); caps map residual at `<= 1.2%` (Cartesian/Box Cartesian FOC) or `<= 2.0%` (CoreXY).
- `toolhead.tmd_mass_g: float = 0.0` & `toolhead.tmd_target: Literal["belt_mode", "second_mode"] = "belt_mode"` — Den Hartog TMD absorber mass and target mode.
- `kinematics.belt_freq_bed_spread`: now includes `"belt_span"` (lazily evaluates `compute_drive_stiffness_details_n_per_m` on an 11×11 grid only when `"belt_span"` is selected — zero overhead on default `workspace`/`fixed` evaluations — reporting `belt_span_spread_pct`).

### Physics, Mass, BOM & UI Files
- **Constants & Den Hartog helper:** `src/printsim/fea/kalico_features.py` (`SMART_IDLER_MAP_RESIDUAL_CAP_PCT = 1.5`, `SMART_IDLER_LARGE_DEFLECTION_SCALE = 0.5`, `LOAD_CELL_TENSIONER_MAP_RESIDUAL_CAP_PCT = 2.0`, `LINEAR_ENCODER_CARTESIAN_FOC_MAP_RESIDUAL_CAP_PCT = 1.2`, `LINEAR_ENCODER_COREXY_MAP_RESIDUAL_CAP_PCT = 2.0`, `TMD_DEN_HARTOG_TUNE_EFFICIENCY = 0.70`, `tmd_den_hartog_delta_zeta()`). **None of these constants has a cited source yet.**
- **Modal damping (`belt_mode` TMD):** `src/printsim/fea/modal.py` (`delta_zeta_tmd`).
- **Kalico usable accel (`map_residual_spread`, `large_deflection_shift`, `second_mode` TMD attenuation, diagnostic flags):** `src/printsim/fea/kalico_usable_accel.py`.
- **Moving mass wiring:** `src/printsim/geometry/_builder_toolhead.py` (TMD mass + X linear readhead), `src/printsim/geometry/builder.py` (Y linear readhead + Box Cartesian 1-motor X smart idler).
- **BOM:** `src/printsim/geometry/bom.py` (`GNT-SMART-IDLER-ENC`, `GNT-LOADCELL-TENS`, `GNT-LIN-ENC-XY`, `TH-TMD-FLEXURE`). `GNT-LIN-ENC-XY` lists 45 g/axis total kit weight (20 g moving readhead added to FEA moving mass + ~25 g stationary rail scale & brackets).
- **Web Studio UI:** `web/src/components/DesignGantrySection.tsx` (**Design → Gantry → Kalico / FOC & Belt-Counter Upgrades**), `web/src/types.ts`, `web/src/styles/panels.css`.
- **Docs & Tests:** `docs/PHYSICS_AND_MATH.md`, `tests/test_belt_counter_upgrades.py`.

### Quick Verification Commands for Resuming Agents
```bash
# Verify bolt-on upgrade physics, WASM safety, and Kalico usable-accel suite
uv run pytest tests/test_belt_counter_upgrades.py tests/test_wasm_dispatch.py tests/test_kalico_usable_accel.py -q --tb=short

# Real-machine shaper regression check (required after physics edits)
uv run printsim shaper-benchmark --compare data/touchstones/shaper_baseline.json --max-regression-pp 0.3

# Rebuild & style-check Web Studio
npm run build --prefix web

# Reproduce the §1 baseline from the saved reference spec
uv run printsim evaluate docs/dual_ouroboros_reference_spec.yaml

# Inspect the user's live Studio spec at any time (one shared slot: the last Studio tab to sync wins)
uv run printsim studio-state --json
```

### Suggested Next Engineering Milestones
Ordered to match §7: measure first, then build only what the measurements justify.

1. **Measure first (§7 ideas 1–3, \$0):** measure the belt-map residual (`BELT_STRETCH_CALIBRATE MAP=1`, 3×3 vs. 5×5 plus repeats), log belt-frequency drift (`BELT_FREQUENCY_CHECK`) for 1–2 weeks, and run `CORNER_RING_TEST` with the toolhead accelerometer. Replace the assumed 1.5% / 2.0% / 1.2% residual caps in `kalico_features.py` with the measured values.
2. **Firmware (`kalico`):** Run `foc_ff_source: host_table` on an actual Ouroboros / STM32H723 board (it has only been compiled for host test builds so far) and validate `smooth_flatness` + `[belt_frequency_map]` corner & fine-detail tracking against PrintSim's 48.4k Y prediction.
3. **Firmware (`kalico`):** Build a streamed TMC4671 torque-current capture during moves, then **online belt-stiffness identification** from the gap between measured and feed-forward torque (§7 idea 4). This replaces the earlier plan to prototype AWD Differential Encoder Telemetry from front-vs-rear encoder angles (§3.2).
4. **Hardware (only if milestone 1 justifies it):** build the **\$18 Load-Cell Front Idler Tensioner** (2× 10 kg strain gauge + ADS1220 over CAN/USB) only if the measured drift exceeds the active shaper's robust band, and measure whether it changes the belt-map residual at all.
5. **Firmware (`kalico`, next-wave):** Prototype **`pin_rotor_ff`** (rotor recoil cancellation). Its theoretical bound is about +11% frequency / +23% accel (removing the motor's whole compliance share); PrintSim credits half of that, which is the +10.9% accel of Step 5 over Step 2 (56,056 → 62,179 Y; +9.9% at manual ±1.5%).

---

## 6. Known Gaps & Open Questions

- **Unsourced constants drive the biggest gains.** Steps 2 and 4 rest on the 1.5% / 2.0% / 1.2% map-residual caps and the 0.5 large-deflection scale in `kalico_features.py`. Until these are measured (§5 milestone 1, §7 ideas 1 and 4), treat those steps as exploratory. They are now logged as exploratory in `docs/MODEL_CONFIDENCE_AND_REFERENCES.md` and `build_model_confidence_audit()` (`src/printsim/schema/overrides.py`).
- **AWD differential telemetry split (resolved 2026-12-02):** `gantry.awd_diff_encoder_telemetry` is now separate from `gantry.smart_idler_encoder` and gives **0% map-residual credit** until measured.
- **Load-cell → map-residual link** (§3.4) has no stated mechanism.
- **TMD detuning across the bed** (§3.7) is not modelled.
- **Kalico FOC feed-forward is local only.** A public beta Klipper plugin for the TMC4671 exists (`andrewmcgr/tmc-4671`, which already has an Ouroboros current-sense setting). The `host_table` feed-forward and belt map exist only in the local Kalico branch; upstream Kalico `main` had no TMC4671 driver module when the PrintDB FOC reference was written (`PrintDB/data/references/electromechanical/foc-closed-loop-stepper-servo-control.md`).
- **Board continuous current rating still unpublished** (§2): 24–48 V DC, 15 A peak/motor (30 A total), STM32H723, CNC heatsink, MOSFET temp sensors, and brake resistors are now **HTTP 200 verified** from `https://docs.isiks.tech/ouroboros/`; only continuous per-channel RMS current is still unpublished.
- **Ouroboros motor PrintDB source (resolved 2026-12-02):** `PrintDB/data/components/motors/isik-tech-ouroboros-encstp.yaml` now points to the **HTTP 200 verified** lowercase URL `https://docs.isiks.tech/ouroboros/Ouroboros-Stepper.pdf` (with `shaft_length_mm: 45.0`), validated with `printdb_validate` (0 errors, 0 warnings). *(Uncommitted in the shared PrintDB folder.)*
- **Reference spec saved (resolved 2026-12-02):** `docs/dual_ouroboros_reference_spec.yaml`. All §1, §4, §7 and §8 figures re-run from it and match. The earlier §1 vs. §7 "stock" mismatch was a labelling issue, not spec drift: the §7 table's stock columns include Step 1's FOC settings (§4, "How each step is set").
- **Workspace map vs. belt-span bed spread (resolved in code 2026-12-02; hardware measurement still open):** PrintSim and Kalico now both default to ±5% (§4), and PrintSim now also exposes `belt_freq_bed_spread: belt_span` + `belt_span_spread_pct` (11×11 drive-stiffness grid from `compute_drive_stiffness_details_n_per_m`, computed lazily only when `"belt_span"` is selected). No measured bed map backs any spread yet (§7 idea 1).

---

## 7. Improvement Ideas (Researched 2026-12-02)

Ranked by value for cost. Tier 1 turns the exploratory ladder steps into measured ones with tools that already exist; nothing in this section is built or measured yet.

### Tier 1 — Measure Instead of Assume (\$0, existing tools)

1. **Measure the belt-map residual directly.** The local Kalico branch (`feat/awd-equalizer-and-flatness`) already ships `BELT_STRETCH_CALIBRATE MAP=1` (`klippy/extras/belt_ring_test.py`), which finds the belt frequency at each bed position by nulling the ringing (sharper than reading a resonance peak). Procedure:
   - Run it on a 3×3 grid and on a 5×5 grid. The error of the 3×3 map at the 16 extra 5×5 points is the interpolation residual.
   - Repeat the 3×3 run 3× (re-homing between runs) for run-to-run repeatability.
   - Residual ≈ RSS of the two. This single number replaces the unsourced 1.5% / 2.0% / 1.2% caps (§6) and decides whether Steps 2 and 4 are real. Record it in PrintDB and in `kalico_features.py`.
   - The 5×5 grid also gives the real bed spread, $(f_{max} - f_{min}) / (f_{max} + f_{min})$, which every mapped figure depends on (§4 Bed-Spread Sensitivity).
2. **Measure drift before building the load-cell tensioner.** `BELT_FREQUENCY_CHECK` (`klippy/extras/belt_frequency_check.py`) already compares the belt peak with a stored reference and with the band the active shaper absorbs. Log it before each print for 1–2 weeks across cold starts and heat-soaked chambers. If drift stays inside the shaper's robust band, skip the \$18 load-cell. Note that once well-tensioned (≥50 N), pretension barely changes axial belt stiffness ($k = EA/L$ is set by the cords), though at low tension the slack branch can unload completely under acceleration and stop contributing stiffness. PrintSim tracks slack-branch tension (dynamic tension split in `kinematics/solvers.py`); the ~15–25 N range where this starts is an estimate, and tooth-seating effects are neither modelled nor sourced. So a load cell balances A/B tension and catches creep rather than raising the nominal belt frequency.
3. **Use the Beacon's own accelerometer.** Beacon Rev H has a built-in high-temperature accelerometer (measurement to 100 °C) that Klipper can use for shaper calibration. If this machine's Beacon is a Rev H, the §3.5 toolhead IMU costs 0 g, and it can record the ring tests above. Then run `CORNER_RING_TEST` at the Step 1 accelerations to check the 48.4k Y prediction on hardware.

### Tier 2 — Software (\$0 Hardware, Real Firmware Work)

4. **Online belt-stiffness identification from torque current** (replaces AWD Differential Encoder Telemetry, §3.2). The host feedforward table (`tmc4671_ff_table.py`) already predicts motor torque from a two-mass model; the gap between that prediction and the measured TMC4671 torque current carries the real belt force. A recursive least-squares fit with a forgetting factor can track belt stiffness per bed position during ordinary prints, auto-update `[belt_frequency_map]`, and flag creep or skips. Published precedent: RLS identification of tooth-belt drives whose resonances shift with cart position (IEEE 6910904), online dual-inertia stiffness identification (Energies 2024), and commercial drives (Mitsubishi MR-JE, Panasonic A6) that identify inertia online. **Blocker:** Kalico can read `PID_TORQUE_FLUX_ACTUAL` through `DUMP_TMC` but has no streamed capture during moves; a bulk-sensor-style capture is the first piece to build. *(Coupled 25 kHz TMC4671 simulation completed 2026-12-02 — see [DUAL_OUROBOROS_HOST_TABLE_SPEC.md](DUAL_OUROBOROS_HOST_TABLE_SPEC.md) §9.2–§9.3: 20–60 move batch RLS reliably tracks `> 1.5%` drift down to a `±0.8–1.5%` floor under `15 mA` ADC noise + `2.0 N` friction + uncalibrated cogging, while AWD motor-to-motor differential $I_q$ gives clean `18–37 mA` A/B tension and `293 mA` front/rear span DC diagnostics.)*
5. **Physics-shaped belt map.** `[belt_frequency_map]` interpolates linearly between grid points. PrintSim already computes each free belt span's length versus position (`compute_drive_stiffness_details_n_per_m`).
   - **Idea:** fit 2–3 parameters of that span-length model (belt $EA$ scale, effective moving mass) to the measured points instead of interpolating linearly. It should need fewer measurements and be more accurate near the corners. Closest precedent: Edoimioya, Chou & Okwudire's delta-printer work, which combines a few measured frequency responses with analytic rigid-body dynamics and runs up to 23× faster than a full position-dependent model. *(Simulated 5-point fit — 4 corners + center — on PrintSim's 3D stiffness grid cuts worst-case cold error from `9.49%` to `1.24%` in 1/5th the probe time; see [DUAL_OUROBOROS_HOST_TABLE_SPEC.md](DUAL_OUROBOROS_HOST_TABLE_SPEC.md) §9.1.)*
   - **Earlier simulated check withdrawn (corrected 2026-12-02):** an earlier version cited a 3×3 vs. 5×5 check on PrintSim's `workspace_frf` grid (X 78.2–84.8 Hz, Y 121.3–132.5 Hz: bilinear 1.77% / 2.09% max error; a quadratic fit 7× better on X but worse on Y, 2.41% max). That grid is not a belt-frequency map. `compute_workspace_frf_map` (`fea/mechatronics.py`) starts from each axis's *structural* frequency (78 Hz on X, the frame mode, not the 172 Hz X belt mode) and varies it with hand-set factors (`4u(1−u)` scaled by 0.22 / 0.14 / 0.08, plus a $v^{1.5}$ rear-portal term when the frame has no rear bottom extrusion). The quadratic fit's win on X is built into that formula, and Y's misfit may come from the rear-portal term rather than belt span lengths, so the check says nothing yet about this idea.
   - **Span-model check (run 2026-12-02 on the reference spec):** drive stiffness from `compute_drive_stiffness_details_n_per_m` on a 21×21 grid (bed positions 5–95%), converted to frequency as $f \propto \sqrt{k}$ at constant moving mass. That is a quasi-static approximation that ignores coupled modes.

     | Quantity | Full drive (belt + motor + bracket), X / Y | Belt alone |
     | :--- | :---: | :---: |
     | Bed spread, $(f_{max} - f_{min}) / (f_{max} + f_{min})$ | ±5.0% / ±5.2% | ±6.4% |
     | Corner vs. centre (lowest at centre) | +9.5% / +9.9% | +12.5% |
     | 3×3 bilinear map error, max / RMS | 2.3% / 1.4% | 3.3% / 2.0% |
     | 5×5 bilinear map error, max / RMS | 1.3% / 0.6% | 1.7% / 0.9% |
     | 6-term quadratic through the 3×3 points, max / RMS | 2.9% / 1.2% | 3.7% / 1.6% |

     So on a 3×3 grid, interpolation alone uses up to 2.3% of a ±3% budget before any measurement noise or drift; 5×5 roughly halves it, and a plain quadratic is worse than bilinear. A span-model fit reproduces this simulated field exactly by construction, so only hardware (idea 1) can show how much it actually beats a denser bilinear grid.
6. **Virtual toolhead encoder.** A Kalman observer on motor encoder + torque current + the two-mass model estimates toolhead (load-side) position with motor-side sensors only; this is well studied for two-mass drives (EKF load-state estimation, Szabat/Wróbel; motor-sensor-only observers, Vittek et al.). Use it for telemetry and ringing prediction first, not inside the control loop.

### Tier 3 — Mechanical (Highest Certainty: Belts Are 64% of Y Compliance)

7. **Mechanical lever sweep on the Trident CNC AWD 300 (re-run 2026-12-02 from `docs/dual_ouroboros_reference_spec.yaml`, Kalico Step 1 ±3% map, `workspace` bed spread; "Y Freq" and "Stock MZV" include Step 1's FOC settings; X Kalico column re-run after the ±5% sync):**

| Mechanical Lever | Y Freq | Y Stock MZV | Y Kalico (±3% Map) | X Stock MZV | X Kalico (±3% Map) | Max Speed (48 V) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Reference (9 mm FG, 20T, Ouroboros)** | 112.5 Hz | 39,200 | 48,412 | 91,100 | 133,917 | 1,358 mm/s |
| **1. 10 mm Fiberglass GT2 (72 N)** | 116.3 Hz | 42,100 (+7%) | 51,783 | 94,600 | 139,251 | 1,358 mm/s |
| **2. 12 mm Fiberglass GT2 (85 N)** | 122.6 Hz | **46,600 (+19%)** | **57,132** | 99,300 | 146,468 | 1,358 mm/s |
| **3. 15 mm Fiberglass GT2 (100 N)** | 132.9 Hz | **54,900 (+40%)** | **67,307** | 105,400 | 155,887 | 1,358 mm/s |
| **4. Lighten Y Carriages (−50 g)** | 115.9 Hz | 41,700 (+6%) | 51,374 | 91,100 | 133,917 | 1,358 mm/s |
| **5. Lighten Y Carriages (−100 g)** | 119.6 Hz | **44,500 (+13%)** | **54,913** | 91,100 | 133,917 | 1,358 mm/s |
| **6. 4× Kraken V2 (0.80 N·m + enc)** | 113.7 Hz | 40,200 (+3%) | 49,325 | 92,400 | 135,828 | 1,121 mm/s |
| **7. 4× Excit3D Max (4.0 A 0.6 mH + enc)** | 112.2 Hz | 39,100 (0%) | 48,210 | 90,400 | 132,978 | **2,136 mm/s (+57%)** |
| **8. Combo: 12 mm FG + −50 g Y + Excit3D Max** | **125.7 Hz** | **49,100 (+25%)** | **60,344** | 97,900 | 144,402 | **2,136 mm/s** |

   *(Belt width is by far the #1 mechanical lever, followed by cutting Y carriage/XY-joint mass. Swapping to Excit3D Max doesn't move shaper accel, but unlocks +57% top speed and Class H 180 °C thermal margin.)*

   - **Reference row vs. §1:** row 0 (112.5 Hz, 39,200 Y, 91,100 X) differs from the as-built §1 baseline (111.2 Hz, 39,300 Y, 89,700 X) because this table's stock columns include Step 1's FOC settings. All rows re-run from the reference spec and match.
   - **As-built stock (no FOC settings):** 10 mm 42,000 Y / 92,600 X; 12 mm 46,500 / 96,600; 15 mm 54,300 / 101,900; −50 g 41,800 Y; −100 g 44,500 Y; Kraken 40,300 / 91,000; Excit3D Max 39,100 / 88,900; combo 48,800 / 95,300.
   - **Feasibility:** wider belts are not drop-in. 10, 12 and 15 mm belts need matching pulleys and idlers, and 72–100 N pretension raises motor-shaft and bearing loads; check both before relying on rows 1–3. The spec's `carriage_mass_g` is 214 g for both Y carriages together, so −50 g is a 23% cut and −100 g a 47% cut, which is unlikely on CNC AWD brackets.
8. **Frame racking mode (73.9 Hz).** First confirm with the bed-mounted vs. toolhead ADXL check (§1) whether it reaches the nozzle. If it does, software compensation is precedented: Okwudire's group compensated H-frame racking with filtered B-splines (43% better part shape accuracy).

### Corrections and Downgrades to Existing Ideas

9. **Board current is not the limit.** Verified directly from `https://docs.isiks.tech/ouroboros/` (HTTP 200 on 2026-12-02): **24–48 V DC** input, up to **15 A peak per motor (30 A total)**, STM32H723, CNC heatsink, MOSFET temp sensors, and built-in brake resistors (§2). Continuous per-channel RMS current rating is still not published.
10. **Linear encoders are an accuracy upgrade, not an acceleration one.** CoreXY's $A = X + Y$, $B = X - Y$ is a fixed linear map, so each motor can get its own outer loop from transformed scale readings; a custom MIMO controller is not strictly needed (§3.6 updated). The binding limit is different: an outer loop closed through the belt must stay well below the belt mode (111 Hz on Y), so it corrects slow errors (stretch, pitch, eccentricity) but cannot remove ringing.
11. **Park accelerometer-feedback active damping and the bolt-on TMD for this machine — use impedance-matched TMC4671 velocity damping instead.** Acceleration-feedback damping is proven on belt-driven systems (belt-driven camera, gimbal mirror), but it needs a ~4 kHz loop with under ~0.78 ms delay that a Beacon over USB/CAN cannot provide, and PrintSim already finds no gain in recommended acceleration. The TMD costs acceleration on this 130 g toolhead (§4). However, coupled 25 kHz FOC simulation ([DUAL_OUROBOROS_HOST_TABLE_SPEC.md](DUAL_OUROBOROS_HOST_TABLE_SPEC.md) §8) shows that once `host_table` carries motion torque via `0x65`/`0x67`, tuning the TMC4671's own native velocity loop to match belt impedance (`140–220 Hz` on Y, $B_{\text{servo}} \approx 1.4\text{–}2.2 \times m_y \omega_y$) passively **triples effective belt damping** ($\zeta = 0.065 \to 0.16\text{–}0.20$) across `±8%` detuning with zero external sensors and zero added mass.

**PrintSim follow-ups (done 2026-12-02):** split `gantry.awd_diff_encoder_telemetry` from `gantry.smart_idler_encoder` with **0% assumed map-residual credit** until measured, added `belt_freq_bed_spread: belt_span` + `belt_span_spread_pct` from `compute_drive_stiffness_details_n_per_m`, and guarded `large_deflection_shift()` against linear-motor axes.

### Sources
- Ouroboros board & stepper (HTTP 200 verified 2026-12-02): [Isik's Tech Ouroboros Overview](https://docs.isiks.tech/ouroboros/), [Mount & Wiring](https://docs.isiks.tech/ouroboros/wiring/), [Encoder Stepper Calibration](https://docs.isiks.tech/ouroboros/stepper-calibration/), [Ouroboros-Stepper.pdf (ENCSTP Datasheet)](https://docs.isiks.tech/ouroboros/Ouroboros-Stepper.pdf), [andrewmcgr/tmc-4671 (Klipper plugin, beta; encoder types and peak `run_current`)](https://github.com/andrewmcgr/tmc-4671), [xbst/Ouroboros-CAD](https://github.com/xbst/Ouroboros-CAD), [West3D listing](https://west3d.com/products/ouroboros-tmc4671-stepper-servo-controller), [DREMC listing](https://store.dremc.com.au/products/ouroboros-tmc4671-stepper-servo-controller-by-isiks-tech)
- Beacon accelerometer: [docs.beacon3d.com/accel](https://docs.beacon3d.com/accel/), [docs.beacon3d.com/revh](https://docs.beacon3d.com/revh/)
- Position-dependent compensation: [Edoimioya, Chou & Okwudire, delta printer with position-varying dynamics (arXiv 2209.06791)](https://arxiv.org/abs/2209.06791v1), [H-frame racking compensation with filtered B-splines (arXiv 2105.09878)](https://ar5iv.arxiv.org/html/2105.09878)
- Online identification and observers: [Recursive identification of linear tooth belt-drive system (IEEE 6910904)](https://ieeexplore.ieee.org/document/6910904), [Online identification of dual-inertia servo parameters (Energies)](https://www.mdpi.com/1996-1073/18/1/79), [Two-mass drive load estimation (Springer)](https://link.springer.com/10.1007/s44245-024-00036-9), [EKF state estimation for two-mass drives (Bull. Pol. Acad. Sci.)](https://journals.pan.pl//Content/111724/PDF/(54-3)315.pdf)
- Dual-loop and CoreXY: [Dual-loop servo control (Motion Control Tips)](https://www.motioncontroltips.com/what-is-dual-loop-control-for-servo-systems-and-when-is-it-used), [Duet3D forum: CoreXY with linear encoders](https://forum.duet3d.com/post/103206)
- Belt tension: [Belt tensioning by frequency (JLCMC)](https://jlcmc.com/blog/belt-tensioning), [Timing-belt tension sensing patent US 9506825](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9506825)
- Acceleration-feedback damping: [Belt-driven camera with MEMS accelerometer (Padova)](https://automatica.dei.unipd.it/old/tl_files/utenti/angelocenedese/PAPERS/ifacvibration.pdf), [Belt-driven mirror active damper patent US 6137254](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6137254)

---

## 8. Theoretical Frontier Sweeps (Re-Run 2026-12-02 on Merged ±5% Kalico Tables & 11×11 `belt_span`)

All sweeps below start from [`docs/dual_ouroboros_reference_spec.yaml`](dual_ouroboros_reference_spec.yaml) with Step 1 Kalico settings (`foc_ff_source: host_table`, `belt_freq_map: true`, `awd_sync_mode: position_equalizer` @ 2.0 Hz) and PrintSim's 11×11 **`belt_freq_bed_spread: belt_span`** model. **All numbers are simulated upper bounds, not hardware-verified** (and ignore extruder PA lag, part cooling, and servo tracking ceilings). Note that `kalico_usable_accel` reports **shaper/toolhead-side** usable acceleration only; actual machine acceleration is capped by **`min(shaper, motor_max_accel)`** (`motion_limits`), so both are shown side by side below.

### 8.1 Architecture Comparison at 300 mm (5 mm Al Panels, 130 g SLM, 48 V FOC)

| Architecture Variant | Global Fund. | X Shaper Stock / Exp *(Motor Lim)* | Y Shaper Stock / Exp *(Motor Lim)* | Y Tension Swing (Slack?) |
| :--- | :---: | :---: | :---: | :---: |
| **AWD CoreXY — 9 mm FG** *(±3% `belt_span` map)* | 73.9 Hz | 91,100 / **135,830** *(278.6k)* | 39,200 / **51,195** *(185.3k)* | 9.6 / 65 N *(ok)* |
| **Box Cartesian 300** *(4Y 12 mm + 2X 9 mm, 2× 220 g 17HS13-1504S X motors, ±3%)* | 74.4 Hz | 54,300 / 85,577 *(130.9k)* | 38,500 / 53,592 *(137.4k)* | 39.9 / 65 N *(ok)* |
| **Box Cartesian 300** *(+ ±1.0% map + `pin_rotor_ff`)* | 74.4 Hz | 78,200 / 164,298 *(**130.9k cap!**)* | 45,800 / 42,228 *(137.4k)* | **68.1 / 65 N (SLACK!)** |
| **Hybrid BoxCart: Linear-Motor Y + Belt X** *(WD DRIVE TL-7230, 34 N peak)* | 72.4 Hz | 54,300 / 85,577 *(130.9k)* | 136,200 / 192,723 *(**29.2k cap!**)* | None *(linear motor)* |
| **Full Linear-Motor BoxCart (Zero Belts)** *(WD DRIVE TL-7230, 34 N peak)* | 70.7 Hz | 136,200 / 197,490 *(**48.8k cap!**)* | 136,200 / 194,085 *(**19.1k cap!**)* | None *(linear motor)* |

- **Takeaway:** At 300 mm with a 130 g toolhead, **AWD CoreXY beats both belt-driven and TL-7230 linear-motor Box Cartesian**:
  - On belt-driven Box Cartesian, mounting 2× 220 g X motors (+440 g) onto the moving Y gantry quadruples Y belt tension swing (`9.6 N → 39.9 N`) and hits slack-branch unloading once pushed.
  - On linear-motor Box Cartesian with the **WD DRIVE TL-7230 (`34 N` peak)**, the shaper ceiling jumps to `> 190k`, **but motor thrust caps real acceleration at only `19.1k Y / 48.8k X` (`29.2k Y` hybrid)** — far below AWD CoreXY! Exploiting that shaper ceiling requires a much higher-thrust industrial linear motor (`~150–250 N` peak), not a 34 N tubular motor.

### 8.2 Theoretical Belt-Limit Ceiling on 300 mm AWD CoreXY (Exploratory)

Assuming **both** an aggressive **±1.0% real-world map residual** (e.g., physics-shaped belt map + online TMC4671 $I_q$ RLS tracking) **and** unbuilt **`pin_rotor_ff`** (rotor recoil cancellation, crediting half the motor compliance):

| Belt Width (AWD CoreXY + ±1.0% Map + `pin_rotor_ff`) | Y Freq | Y Shaper Stock / Exp *(Motor Lim)* | X Shaper Stock / Exp *(Motor Lim)* | Y Tension Swing |
| :--- | :---: | :---: | :---: | :---: |
| **9 mm Fiberglass (65 N)** | 117.8 Hz | 43,300 / **73,523** *(185.3k)* | 107,700 / **209,261** *(278.6k)* | 14.2 / 65 N *(ok)* |
| **12 mm Fiberglass (85 N)** | 130.1 Hz | 52,900 / **89,242** *(185.3k)* | 122,600 / **243,361** *(278.6k)* | 17.3 / 85 N *(ok)* |
| **15 mm Fiberglass (100 N)** | 143.4 Hz | 64,500 / **107,328** *(185.3k)* | 136,700 / 279,962 *(**278.6k cap!**)* | 20.9 / 100 N *(ok)* |

- **Takeaway:** On a 300 mm AWD CoreXY with a 130 g toolhead, **belt slack-branch unloading is not the bottleneck even at 74k–107k mm/s² Y** (and X hits the Ouroboros stepper's `278.6k` motor ceiling right at 15 mm). The theoretical ceiling is governed by map residual accuracy, motor compliance (`pin_rotor_ff`), and second structural modes.

### 8.3 Eliminating the 73.9 Hz X Whole-Frame Racking Mode (Simulated)

*(The reference spec already sets `feet_type: rigid_bolted` and `trident_backbone: true`. Tested across PrintSim's actual frame-bracing schema options on Step 1 + 11×11 `belt_span` ±3% map:)*

| Frame Modification (on Reference Spec, Step 1 `belt_span` ±3% Map) | Global Fund. | X Stock / Expected | Y Freq · Stock / Expected |
| :--- | :---: | :---: | :---: |
| **Baseline (`2020` extrusions + 5 mm Al 5052 panels)** | 73.9 Hz | 91,100 / 135,830 | 112.5 Hz · 39,200 / 51,195 |
| **`bracing: gussets_and_flat_bars`** | 71.6 Hz | 91,400 / 136,277 | 112.5 Hz · 39,200 / 50,607 |
| **`front_brace: header_and_skirt`** | 77.9 Hz | 92,400 / 137,676 | 112.5 Hz · 39,200 / 50,607 |
| **`front_brace: corner_45_bars`** | 88.9 Hz | 92,200 / 137,378 | 112.5 Hz · 39,200 / 50,607 |
| **`top_brace: cnc_halo_ring`** *(keeps `2020`)* | **100.5 Hz (+36%)** | 94,100 / 140,115 | 112.5 Hz · 39,200 / 50,529 |
| **`front_brace: cnc_portal_frame`** *(keeps `2020`)* | **108.4 Hz (+47%)** | 94,300 / 140,318 | 112.5 Hz · 39,200 / 50,646 |
| **`frame.profile: extrusion_3030`** *(keep 5 mm Al panels)* | **111.2 Hz (+50%)** | **100,400 / 148,893** | **116.0 Hz** · **41,700 / 52,500** |

- **Takeaway:** Because the open front face has no structural panel, the 73.9 Hz mode is driven by **in-plane bending of the 2020 front-portal extrusions**. **`extrusion_3030` is NOT the only fix** — on a `2020` frame, `front_brace: cnc_portal_frame` (`108.4 Hz`) and `top_brace: cnc_halo_ring` (`100.5 Hz`) also push the racking mode above `100 Hz`. Upgrading to **`extrusion_3030`** goes further by stiffening global X/Y frame compliance too (`111.2 Hz` fundamental, lifting the Y belt mode to **`116.0 Hz`** and adding +10% X / +6% Y stock acceleration). *(Still simulated; bed-vs-toolhead ADXL measurement on hardware remains the test for whether this mode reaches the nozzle.)*

---

## 9. Coupled `host_table` + TMC4671 Closed-Loop Deep-Dive (Added 2026-12-02)

Full 13-experiment simulation tables, derivations, and MCU/register implementation specs are documented in **[DUAL_OUROBOROS_HOST_TABLE_SPEC.md](DUAL_OUROBOROS_HOST_TABLE_SPEC.md)** *(all results simulated, not hardware-verified)*. Key architectural conclusions for the firmware & hardware design:

- **1 kHz waveform & 48 V electrical margin:** On a `50k mm/s²` Y ramp (`0.60 T`), the motor smoothly leads the gantry by **`+100.8 µm`** with a double-humped `5 ms` windup pre-kick, requiring only **`0.78–0.84 A peak`** (`24%` of Ouroboros `ENCSTP`'s `3.54 A` rating) and `20.1 V` at `800 mm/s`. Even at `100k mm/s²` and `1,000 mm/s`, current peaks at **`1.60 A` (`45%`)** and voltage at **`25.3 V` (`57%` of usable 48 V bus)**.
- **Use a Kelvin-Voigt 1-pole stretch filter (not ground-damped polynomial `smooth_flatness`):** Ground-damped `smooth_flatness` leaves an uncancelled `+2ζ/ω_n` time advance (`+92.4 µm` cruise shift at `500 mm/s`) on real internally damped belts, shearing asymmetric X/Y `45°` corners to `51.1 µm` vs. **`11.1 µm`** with the exact causal KV stretch filter $\frac{2\zeta}{\omega_n}\dot{u} + u = \frac{a_L}{\omega_n^2}$.
- **Piecewise-linear interpolation & clock sync are mandatory:** `1 kHz` ZOH (staircase) causes `226 µm` motor error and `1.29 A` PID thrashing; **Adaptive PWL** (`1.0 µm / 10 mA` tol) runs in **`42.5 KB/s` peak** across all 4 AWD motors and uses **`2.4 KB` SRAM** (`0.4%` of STM32H723). Keep inter-board clock skew `< 50 µs` and use TMC4671's hardware velocity meter (avoid `< 1 kHz` velocity LPFs). Stock Ouroboros `ENCSTP` **`1,000-line` (`4,000` counts/rev = `10.0 µm/cnt`)** encoders **do NOT cap usable acceleration** when velocity BW is kept at `140–180 Hz`, though they have ~4× higher quantization buzz (`~206 mA` @ `160 Hz` vs. `53 mA` on an optional `4,096-line / 16,384-count` upgrade) and require ~4× more moves (`~80–150`) for online $I_q$ frequency averaging.
- **Span-Weighted AWD `tau_FF(x, y)` (free software win):** Weighting front vs. rear motor torque feedforward by instantaneous span stiffness ($75/25$ at `Y = 25 mm`) cuts edge PID fighting **8×** (`193 → 23 mA`) and ringing **3.6×** (`7.50 → 2.08 µm` at `80k`). Optional **Active Differential Pre-Stretch** (`x_mr ≠ x_mf`) adds `+12–18 N` of edge slack margin up to `170k`.
- **Impedance-matched TMC4671 velocity PID (`140–180 Hz` stock encoders / `160–220 Hz` upgraded):** With `host_table` carrying motion torque, avoiding over-stiff `500–1,200 Hz` PID tuning and matching $B_{\text{servo}} = m_{\text{rot}} \cdot 2\pi f_{\text{BW}} \approx (1.4\text{–}2.2)\,m_y \omega_y$ **triples effective belt damping** ($\zeta = 0.065 \to 0.16\text{–}0.20$) symmetrically across `±8%` detuning, holding the 15 ms ghosting tail to `0.1–0.4 µm` with zero external sensors.
- **2020 two-mode software vs. fixing the frame (`cnc_portal_frame` / `3030`):** A two-mode `host_table` cuts `2020` frame (`73.9 Hz`) ringing **22×** (`66.7 → 3.0 µm`), but pays a **4× corner-rounding penalty** (`115 µm` vs. `28.6 µm`) and jumps to `19.1 µm` on `-5%` frame drift. Fixing the frame (`front_brace: cnc_portal_frame` → `108.4 Hz`, or `extrusion_3030` → `111.2 Hz` / `116.0 Hz` Y belt) pushes the real 2nd Y mode at the nozzle up to `204–216 Hz` at only `6–8%` share.
- **5-Point Physics-Shaped Map + deadbanded Online $I_q$ Trim:** 5 ADXL points (4 corners + center) cut worst-case bed error from `9.49% → 1.24%`. Batch RLS on `Iq_actual − Iq_FF` pulls `±6%` creep back to `±0.8–1.5%` (apply a `±1.5%` deadband), and DC AWD differential $I_q$ gives immediate Belt A/B tension (`18–37 mA`) and front/rear span (`293 mA`) health monitoring.
- **Updated Forecast — Fixed Frame + `9 mm` Belts + Stock `1,000-line` Encoders ([DUAL_OUROBOROS_HOST_TABLE_SPEC.md](DUAL_OUROBOROS_HOST_TABLE_SPEC.md) §11):**
  - **Day-1 stock MZV:** `39.3k Y / 92.8k X` (`2020 + cnc_portal_frame`) or `41.8k Y / 98.3k X` (`extrusion_3030`).
  - **PrintSim Kalico `host_table` + map (`belt_span` 11×11):** `50.6–61.8k Y / 140–183k X` (`cnc_portal_frame`) or **`52.5–63.9k Y / 149–197k X`** (`3030`, across `±3%` to `±1.5%` maps).
  - **Coupled 25 kHz 2D CoreXY ceiling (`3030`, real `216 Hz / 8.3%` 2nd mode, stock `1,000-line` encoders, `180 Hz` FOC):** **`60k` (`±3%` map) → `80k` (`±2%` 5-pt map) → `85k+` (`±1.5%` map)** — no bolt-on belt-counter hardware needed.
